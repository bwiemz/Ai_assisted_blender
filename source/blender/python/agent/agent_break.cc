/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup pyagent
 *
 * How something shattered falls apart, for `agent.breaking`: a Bullet world of its own, apart from
 * the scene's. Pieces still joined to each other are one rigid body, a chunk. What a piece takes
 * in a contact is weighed against its joints; where it is more, the piece comes off and the chunk
 * falls into the parts still joined. Chunks with a piece that is fixed stand still, for as long as
 * their joints carry the weight on them.
 */

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <memory>

#include "BLI_array.hh"
#include "BLI_index_range.hh"
#include "BLI_map.hh"
#include "BLI_math_base.hh"
#include "BLI_offset_indices.hh"
#include "BLI_rand.hh"
#include "BLI_set.hh"
#include "BLI_span.hh"
#include "BLI_vector.hh"

#ifdef WITH_BULLET
#  include "BulletCollision/CollisionDispatch/btCompoundCollisionAlgorithm.h"
#  include "BulletCollision/CollisionDispatch/btCompoundCompoundCollisionAlgorithm.h"
#  include "LinearMath/btConvexHullComputer.h"
#  include "btBulletDynamicsCommon.h"
#endif

#include "agent_py_module.hh"
#include "agent_py_util.hh"

namespace blender::agent {

#ifdef WITH_BULLET

struct Bond {
  int a;
  int b;
  /** The impulse (N s) it takes to break it in a contact. */
  double strength;
  /** The weight (N) it carries. */
  double hold;
};

/** A piece that comes off at a time of its own, and how it moves then. */
struct BreakEvent {
  double time;
  int piece;
  btVector3 velocity;
  btVector3 spin;
};

struct StaticMesh {
  Span<double> points;
  Span<int> tris;
};

struct Mover {
  Span<double> points;
  /** `frames * 16`, row by row. */
  Span<double> matrices;
};

struct BreakInput {
  /** Per hull: its points, relative to the centre of its piece. */
  Span<double> hull_points;
  Array<int> hull_offsets;
  Span<int> hull_piece;
  /** Per piece. */
  Span<double> centers;
  Span<double> masses;
  Span<double> frictions;
  Span<double> bounces;
  /** What it takes to tear a piece off what it stands on or hangs from; 0: it is not fixed. */
  Span<double> anchors;
  Vector<Bond> bonds;
  Vector<BreakEvent> events;
  Vector<StaticMesh> statics;
  Vector<Mover> movers;
  bool has_floor = false;
  double floor = 0.0;
  btVector3 velocity;
  btVector3 spin;
  btVector3 gravity;
  int frames;
  int substeps;
  double fps;
  uint32_t seed;
};

/** A piece that came off: when, how hard it was hit, and where. */
struct BreakRecord {
  double time;
  double piece;
  double impulse;
  double point[3];
};

/** Pieces whose hulls lie in each other as they stand, such as the two halves of a hook. */
using PairSet = Set<uint64_t>;

static uint64_t pair_key(const int a, const int b)
{
  return (uint64_t(std::min(a, b)) << 32) | uint64_t(std::max(a, b));
}

/* Bullet's hook for the shapes within compounds is one function for the whole program, and has no
 * argument for who asks. Other threads, such as one that runs a scene's rigid bodies, see a null
 * pointer here and are not touched. */
static thread_local const PairSet *t_apart = nullptr;

static bool shapes_collide(const btCollisionShape *a, const btCollisionShape *b)
{
  if (t_apart == nullptr || t_apart->is_empty() || a->getUserIndex() < 0 || b->getUserIndex() < 0) {
    return true;
  }
  return !t_apart->contains(pair_key(a->getUserIndex(), b->getUserIndex()));
}

class BreakDispatcher : public btCollisionDispatcher {
 public:
  using btCollisionDispatcher::btCollisionDispatcher;

  bool needsCollision(const btCollisionObject *a, const btCollisionObject *b) override
  {
    if (!btCollisionDispatcher::needsCollision(a, b)) {
      return false;
    }
    return shapes_collide(a->getCollisionShape(), b->getCollisionShape());
  }
};

/**
 * Bullet keeps its tree in an order that follows addresses in memory, and of several things that
 * are equally near in the way of a fast piece takes the first. Here they are always told in the
 * order in which they were added, or the same break would end another way each time.
 */
class SteadyBroadphase : public btDbvtBroadphase {
 public:
  void rayTest(const btVector3 &from,
               const btVector3 &to,
               btBroadphaseRayCallback &callback,
               const btVector3 &low,
               const btVector3 &high) override
  {
    struct Gather : btBroadphaseRayCallback {
      Vector<const btBroadphaseProxy *> found;
      bool process(const btBroadphaseProxy *proxy) override
      {
        found.append(proxy);
        return true;
      }
    } gather;
    gather.m_rayDirectionInverse = callback.m_rayDirectionInverse;
    std::copy_n(callback.m_signs, 3, gather.m_signs);
    gather.m_lambda_max = callback.m_lambda_max;
    btDbvtBroadphase::rayTest(from, to, gather, low, high);
    std::sort(gather.found.begin(),
              gather.found.end(),
              [](const btBroadphaseProxy *a, const btBroadphaseProxy *b) {
                return a->m_uniqueId < b->m_uniqueId;
              });
    for (const btBroadphaseProxy *proxy : gather.found) {
      callback.process(proxy);
    }
  }
};

/**
 * For what is so fast that it would be through a thing within a step, Bullet makes a contact ahead
 * of time. Which shape of a compound that is with it leaves open: the contact then says whatever
 * was in memory there, and the blow would go to any piece. Here it is found again and noted.
 */
class BreakWorld : public btDiscreteDynamicsWorld {
 public:
  using btDiscreteDynamicsWorld::btDiscreteDynamicsWorld;

 protected:
  void createPredictiveContacts(const btScalar seconds) override
  {
    btDiscreteDynamicsWorld::createPredictiveContacts(seconds);
    for (const int i : IndexRange(m_predictiveManifolds.size())) {
      btPersistentManifold *manifold = m_predictiveManifolds[i];
      const int child = child_ahead(
          *btRigidBody::upcast(manifold->getBody0()), *manifold->getBody1(), seconds);
      for (const int k : IndexRange(manifold->getNumContacts())) {
        btManifoldPoint &point = manifold->getContactPoint(k);
        point.m_partId0 = point.m_partId1 = point.m_index0 = -1;
        point.m_index1 = child;
      }
    }
  }

 private:
  /** The shape of \a other that \a fast meets first, on the way Bullet looked along; or -1. */
  int child_ahead(const btRigidBody &fast, const btCollisionObject &other, const btScalar seconds)
  {
    struct First : public ClosestConvexResultCallback {
      using ClosestConvexResultCallback::ClosestConvexResultCallback;
      double allowed = 0.0;
      int child = -1;

      btScalar addSingleResult(LocalConvexResult &result, const bool in_world) override
      {
        if (result.m_hitNormalLocal.dot(m_convexToWorld - m_convexFromWorld) >= -allowed) {
          return 1.0;
        }
        child = result.m_localShapeInfo ? result.m_localShapeInfo->m_triangleIndex : -1;
        return ClosestConvexResultCallback::addSingleResult(result, in_world);
      }
    };
    if (!other.getCollisionShape()->isCompound()) {
      return -1;
    }
    const btTransform from = fast.getWorldTransform();
    btTransform to = from;
    to.setOrigin(from.getOrigin() + fast.getLinearVelocity() * seconds);
    First first(from.getOrigin(), to.getOrigin());
    first.allowed = getDispatchInfo().m_allowedCcdPenetration;
    btSphereShape ball(fast.getCcdSweptSphereRadius());
    objectQuerySingle(&ball,
                      from,
                      to,
                      const_cast<btCollisionObject *>(&other),
                      other.getCollisionShape(),
                      other.getWorldTransform(),
                      first,
                      first.allowed);
    return first.child;
  }
};

class MoverState : public btMotionState {
 public:
  btTransform transform = btTransform::getIdentity();

  void getWorldTransform(btTransform &r_transform) const override
  {
    r_transform = transform;
  }
  void setWorldTransform(const btTransform & /*transform*/) override {}
};

/** Pieces that move as one. */
struct Chunk {
  Vector<int> pieces;
  /** Bullet's body frame is at the centre of mass, along the main axes: each piece in it. */
  Vector<btTransform> local;
  std::unique_ptr<btCompoundShape> compound;
  std::unique_ptr<btRigidBody> body;
  bool held = false;
  /** For how many frames it has hardly moved. */
  int calm = 0;
  /** Up to where it was last seen to pass through nothing. */
  btVector3 clear = btVector3(0, 0, 0);
  /** Before the step that is being taken. */
  btVector3 velocity = btVector3(0, 0, 0);
  btVector3 spin = btVector3(0, 0, 0);
};

enum {
  GROUP_STILL = 1,
  GROUP_LOOSE = 2,
  GROUP_MOVER = 4,
};

class Breaker {
  const BreakInput &in_;
  double dt_;

  btDefaultCollisionConfiguration configuration_;
  BreakDispatcher dispatcher_;
  SteadyBroadphase broadphase_;
  btSequentialImpulseConstraintSolver solver_;
  BreakWorld world_;

  Array<std::unique_ptr<btConvexHullShape>> hulls_;
  Array<double> hull_volumes_;
  /** Per piece: its hulls, how large it is across, and half of its thinnest side. */
  Array<Vector<int, 1>> piece_hulls_;
  Array<double> sizes_;
  Array<double> halves_;

  Vector<std::unique_ptr<btTriangleIndexVertexArray>> mesh_arrays_;
  Vector<std::unique_ptr<btCollisionShape>> still_shapes_;
  Vector<std::unique_ptr<btRigidBody>> still_bodies_;
  Vector<std::unique_ptr<MoverState>> mover_states_;

  Vector<std::unique_ptr<Chunk>> chunks_;
  Array<int> chunk_of_;
  Array<int> slot_of_;
  Array<bool> anchored_;
  Array<bool> bond_whole_;
  Array<Vector<int, 8>> bonds_of_;
  /** How much of what it can carry each piece carried when all was whole. */
  Array<double> usual_load_;
  PairSet apart_;
  RandomNumberGenerator rng_;

  Array<int> freed_;
  Vector<BreakRecord> records_;

 public:
  Breaker(const BreakInput &in)
      : in_(in),
        dt_(1.0 / (in.fps * in.substeps)),
        dispatcher_(&configuration_),
        world_(&dispatcher_, &broadphase_, &solver_, &configuration_),
        rng_(in.seed),
        freed_(in.masses.size(), -1)
  {
    world_.setGravity(in.gravity);
    /* As with `SteadyBroadphase`: the same order each time. */
    world_.getDispatchInfo().m_deterministicOverlappingPairs = true;
    broadphase_.m_cupdates = 100;
    btContactSolverInfo &info = world_.getSolverInfo();
    info.m_numIterations = 12;
    /* Push things out of each other without giving them speed for it. */
    info.m_splitImpulse = 1;
    info.m_splitImpulsePenetrationThreshold = 0.0;
    info.m_erp2 = 0.08;
    make_hulls();
    make_surroundings();
    make_joints();
    find_overlaps();
  }

  ~Breaker()
  {
    for (std::unique_ptr<Chunk> &chunk : chunks_) {
      if (chunk) {
        world_.removeRigidBody(chunk->body.get());
      }
    }
    for (std::unique_ptr<btRigidBody> &body : still_bodies_) {
      world_.removeRigidBody(body.get());
    }
    if (t_apart == &apart_) {
      t_apart = nullptr;
    }
  }

  void run(MutableSpan<double> r_transforms)
  {
    t_apart = &apart_;
    gCompoundChildShapePairCallback = shapes_collide;
    gCompoundCompoundChildShapePairCallback = shapes_collide;
    const int pieces_num = int(in_.masses.size());
    int event = 0;
    for (const int frame : IndexRange(in_.frames)) {
      record(r_transforms.slice(int64_t(frame) * pieces_num * 7, int64_t(pieces_num) * 7));
      if (frame + 1 == in_.frames) {
        break;
      }
      release_overlaps();
      const int steps = this->steps_for_frame();
      dt_ = 1.0 / (in_.fps * steps);
      for (const int step : IndexRange(steps)) {
        const double time = frame / in_.fps + step * dt_;
        Vector<int> broken;
        Map<int, BreakEvent> pushed;
        while (event < in_.events.size() && in_.events[event].time <= time + 0.5 * dt_) {
          const BreakEvent &one = in_.events[event++];
          broken.append(one.piece);
          pushed.add_overwrite(one.piece, one);
          records_.append({time, double(one.piece), 0.0, {0.0, 0.0, 0.0}});
        }
        remember_velocities();
        if (!broken.is_empty()) {
          break_off(broken, pushed, frame, true);
        }
        move_movers(frame, double(step + 1) / steps);
        world_.stepSimulation(dt_, 0);
        keep_out();
        strain(time + dt_, frame + 1);
        if (step % std::max(1, steps / 3) == 0) {
          give_way(frame + 1);
        }
      }
      settle();
    }
    t_apart = nullptr;
  }

  Span<int> freed() const
  {
    return freed_;
  }

  Span<BreakRecord> records() const
  {
    return records_;
  }

 private:
  void make_hulls()
  {
    const int hulls_num = int(in_.hull_piece.size());
    hulls_.reinitialize(hulls_num);
    hull_volumes_.reinitialize(hulls_num);
    piece_hulls_ = Array<Vector<int, 1>>(in_.masses.size());
    sizes_ = Array<double>(in_.masses.size(), 0.0);
    halves_ = Array<double>(in_.masses.size(), 0.0);
    const OffsetIndices<int> offsets(in_.hull_offsets);
    for (const int i : IndexRange(hulls_num)) {
      const Span<double> points = in_.hull_points.slice(offsets[i].start() * 3, offsets[i].size() * 3);
      btVector3 low(DBL_MAX, DBL_MAX, DBL_MAX), high = -low;
      for (const int64_t p : offsets[i].index_range()) {
        const btVector3 co(points[p * 3], points[p * 3 + 1], points[p * 3 + 2]);
        low.setMin(co);
        high.setMax(co);
      }
      const btVector3 side = high - low;
      const double least = std::max(double(side[side.minAxis()]), 1e-5);
      /* Bullet keeps shapes a margin apart. Taken off the hull first, so that pieces beside each
       * other just do not touch. */
      const double margin = std::min(0.04 * least, 0.004);
      btConvexHullComputer computer;
      const double shrunk = computer.compute(
          points.data(), sizeof(double) * 3, int(points.size() / 3), 1.15 * margin, 0.2);
      auto hull = std::make_unique<btConvexHullShape>();
      if (shrunk >= 0.0 && computer.vertices.size() >= 4) {
        for (int v = 0; v < computer.vertices.size(); v++) {
          hull->addPoint(computer.vertices[v], false);
        }
      }
      else {
        for (int64_t p = 0; p < points.size(); p += 3) {
          hull->addPoint(btVector3(points[p], points[p + 1], points[p + 2]) * 0.98, false);
        }
      }
      hull->setMargin(shrunk > 0.0 ? std::min(margin, shrunk) : 0.1 * margin);
      hull->recalcLocalAabb();
      const int piece = in_.hull_piece[i];
      hull->setUserIndex(piece);
      hulls_[i] = std::move(hull);
      hull_volumes_[i] = std::max(double(side.x() * side.y() * side.z()), 1e-12);
      piece_hulls_[piece].append(i);
      sizes_[piece] = std::max(sizes_[piece], double(side.length()));
      halves_[piece] = std::max(halves_[piece], 0.5 * least);
    }
  }

  void add_still(std::unique_ptr<btCollisionShape> shape)
  {
    shape->setUserIndex(-1);
    btRigidBody::btRigidBodyConstructionInfo info(0.0, nullptr, shape.get());
    info.m_friction = 0.8;
    info.m_restitution = 0.5;
    auto body = std::make_unique<btRigidBody>(info);
    body->setUserIndex(-1);
    world_.addRigidBody(body.get(), GROUP_STILL, GROUP_LOOSE);
    still_shapes_.append(std::move(shape));
    still_bodies_.append(std::move(body));
  }

  void make_surroundings()
  {
    if (in_.has_floor) {
      auto plane = std::make_unique<btStaticPlaneShape>(btVector3(0, 0, 1), in_.floor);
      plane->setMargin(0.0005);
      add_still(std::move(plane));
    }
    for (const StaticMesh &mesh : in_.statics) {
      auto array = std::make_unique<btTriangleIndexVertexArray>(
          int(mesh.tris.size() / 3),
          const_cast<int *>(mesh.tris.data()),
          int(sizeof(int) * 3),
          int(mesh.points.size() / 3),
          const_cast<double *>(mesh.points.data()),
          int(sizeof(double) * 3));
      auto shape = std::make_unique<btBvhTriangleMeshShape>(array.get(), true);
      shape->setMargin(0.0005);
      mesh_arrays_.append(std::move(array));
      add_still(std::move(shape));
    }
    for (const Mover &mover : in_.movers) {
      auto hull = std::make_unique<btConvexHullShape>();
      btConvexHullComputer computer;
      computer.compute(mover.points.data(), sizeof(double) * 3, int(mover.points.size() / 3), 0.0, 0.0);
      for (int v = 0; v < computer.vertices.size(); v++) {
        hull->addPoint(computer.vertices[v], false);
      }
      hull->setMargin(0.001);
      hull->recalcLocalAabb();
      hull->setUserIndex(-1);
      auto state = std::make_unique<MoverState>();
      state->transform = mover_transform(mover, 0, 0.0);
      btRigidBody::btRigidBodyConstructionInfo info(0.0, state.get(), hull.get());
      info.m_friction = 0.6;
      auto body = std::make_unique<btRigidBody>(info);
      body->setCollisionFlags(body->getCollisionFlags() | btCollisionObject::CF_KINEMATIC_OBJECT);
      body->setActivationState(DISABLE_DEACTIVATION);
      body->setUserIndex(-2);
      world_.addRigidBody(body.get(), GROUP_MOVER, GROUP_LOOSE | GROUP_STILL);
      still_shapes_.append(std::move(hull));
      mover_states_.append(std::move(state));
      still_bodies_.append(std::move(body));
    }
  }

  static btTransform mover_transform(const Mover &mover, const int frame, const double t)
  {
    const auto at = [&](const int i) {
      const Span<double> m = mover.matrices.slice(int64_t(i) * 16, 16);
      return btTransform(btMatrix3x3(m[0], m[1], m[2], m[4], m[5], m[6], m[8], m[9], m[10]),
                         btVector3(m[3], m[7], m[11]));
    };
    const int last = int(mover.matrices.size() / 16) - 1;
    const btTransform from = at(std::min(frame, last));
    const btTransform to = at(std::min(frame + 1, last));
    return btTransform(from.getRotation().slerp(to.getRotation(), t),
                       from.getOrigin().lerp(to.getOrigin(), t));
  }

  void move_movers(const int frame, const double t)
  {
    for (const int i : in_.movers.index_range()) {
      mover_states_[i]->transform = mover_transform(in_.movers[i], frame, t);
    }
  }

  void make_joints()
  {
    const int pieces_num = int(in_.masses.size());
    chunk_of_ = Array<int>(pieces_num, -1);
    slot_of_ = Array<int>(pieces_num, -1);
    anchored_ = Array<bool>(pieces_num, false);
    bonds_of_ = Array<Vector<int, 8>>(pieces_num);
    bond_whole_ = Array<bool>(in_.bonds.size(), true);
    usual_load_ = Array<double>(pieces_num, 0.0);
    for (const int i : in_.bonds.index_range()) {
      bonds_of_[in_.bonds[i].a].append(i);
      bonds_of_[in_.bonds[i].b].append(i);
    }
    Array<int> all(pieces_num);
    Array<btTransform> places(pieces_num);
    for (const int i : IndexRange(pieces_num)) {
      all[i] = i;
      anchored_[i] = in_.anchors[i] > 0.0;
      places[i] = btTransform(
          btQuaternion::getIdentity(),
          btVector3(in_.centers[i * 3], in_.centers[i * 3 + 1], in_.centers[i * 3 + 2]));
    }
    for (const Vector<int> &part : parts_of(all)) {
      Chunk &chunk = make_chunk(part, places, is_anchored(part));
      if (!chunk.held) {
        chunk.body->setLinearVelocity(in_.velocity);
        chunk.body->setAngularVelocity(in_.spin);
        for (const int piece : part) {
          freed_[piece] = 0;
        }
      }
      else {
        const Map<int, double> loads = loads_of(chunk);
        for (const auto &[piece, load] : loads.items()) {
          usual_load_[piece] = load;
        }
      }
    }
  }

  bool is_anchored(const Span<int> pieces) const
  {
    return std::any_of(pieces.begin(), pieces.end(), [&](const int i) { return anchored_[i]; });
  }

  /** \a pieces in the parts that are joined to each other. */
  Vector<Vector<int>> parts_of(const Span<int> pieces) const
  {
    Set<int> left;
    for (const int piece : pieces) {
      left.add(piece);
    }
    Vector<Vector<int>> parts;
    for (const int first : pieces) {
      if (!left.remove(first)) {
        continue;
      }
      Vector<int> part = {first};
      for (int64_t i = 0; i < part.size(); i++) {
        for (const int bond : bonds_of_[part[i]]) {
          if (bond_whole_[bond]) {
            const int other = other_end(bond, part[i]);
            if (left.remove(other)) {
              part.append(other);
            }
          }
        }
      }
      parts.append(std::move(part));
    }
    return parts;
  }

  int other_end(const int bond, const int piece) const
  {
    return in_.bonds[bond].a == piece ? in_.bonds[bond].b : in_.bonds[bond].a;
  }

  /** Make one body of \a pieces, each at its place in the world (\a places, by piece). */
  Chunk &make_chunk(const Span<int> pieces, const Span<btTransform> places, const bool held)
  {
    auto chunk = std::make_unique<Chunk>();
    chunk->pieces = pieces;
    chunk->held = held;
    double mass = 0.0;
    double friction = 0.0;
    double bounce = 0.0;
    double size = 0.0;
    int hulls_num = 0;
    for (const int piece : pieces) {
      mass += in_.masses[piece];
      friction += in_.frictions[piece] * in_.masses[piece];
      bounce += in_.bounces[piece] * in_.masses[piece];
      size = std::max(size, sizes_[piece]);
      hulls_num += int(piece_hulls_[piece].size());
    }
    btTransform frame = places[pieces.first()];
    btVector3 inertia(0, 0, 0);
    btCollisionShape *shape;
    if (hulls_num == 1) {
      shape = hulls_[piece_hulls_[pieces.first()].first()].get();
      shape->calculateLocalInertia(mass, inertia);
    }
    else {
      btCompoundShape loose(false);
      btAlignedObjectArray<btScalar> masses;
      for (const int piece : pieces) {
        double volume = 0.0;
        for (const int hull : piece_hulls_[piece]) {
          volume += hull_volumes_[hull];
        }
        for (const int hull : piece_hulls_[piece]) {
          /* The inertia of a hull is taken about its origin, and so is that of a piece. */
          loose.addChildShape(places[piece], hulls_[hull].get());
          masses.push_back(in_.masses[piece] * hull_volumes_[hull] / volume);
        }
      }
      loose.calculatePrincipalAxisTransform(&masses[0], frame, inertia);
      chunk->compound = std::make_unique<btCompoundShape>(true, hulls_num);
      const btTransform back = frame.inverse();
      for (const int piece : pieces) {
        for (const int hull : piece_hulls_[piece]) {
          chunk->compound->addChildShape(back * places[piece], hulls_[hull].get());
        }
      }
      chunk->compound->setUserIndex(-1);
      shape = chunk->compound.get();
    }
    const btTransform back = frame.inverse();
    for (const int i : pieces.index_range()) {
      chunk->local.append(back * places[pieces[i]]);
      chunk_of_[pieces[i]] = int(chunks_.size());
      slot_of_[pieces[i]] = i;
    }
    /* A shard as thin as glass would spin faster than the steps can follow. */
    const double most = inertia[inertia.maxAxis()];
    inertia.setMax(btVector3(most, most, most) * 0.12);
    btRigidBody::btRigidBodyConstructionInfo info(
        held ? 0.0 : mass, nullptr, shape, held ? btVector3(0, 0, 0) : inertia);
    info.m_startWorldTransform = frame;
    info.m_friction = friction / mass;
    info.m_restitution = bounce / mass;
    info.m_linearDamping = 0.02;
    info.m_angularDamping = 0.2;
    info.m_linearSleepingThreshold = std::clamp(0.4 * size, 0.02, 0.25);
    info.m_angularSleepingThreshold = 0.5;
    chunk->body = std::make_unique<btRigidBody>(info);
    chunk->body->setUserIndex(int(chunks_.size()));
    chunk->clear = frame.getOrigin();
    if (!held && hulls_num == 1) {
      const double half = halves_[chunk->pieces.first()];
      chunk->body->setCcdMotionThreshold(half);
      chunk->body->setCcdSweptSphereRadius(0.4 * half);
    }
    world_.addRigidBody(chunk->body.get(),
                        held ? GROUP_STILL : GROUP_LOOSE,
                        held ? GROUP_LOOSE | GROUP_MOVER : GROUP_STILL | GROUP_LOOSE | GROUP_MOVER);
    chunks_.append(std::move(chunk));
    return *chunks_.last();
  }

  btTransform place_of(const int piece) const
  {
    const Chunk &chunk = *chunks_[chunk_of_[piece]];
    return chunk.body->getWorldTransform() * chunk.local[slot_of_[piece]];
  }

  /** The hulls are simpler than the pieces: note which of them lie in each other as it stands. */
  void find_overlaps()
  {
    btDefaultCollisionConfiguration configuration;
    btCollisionDispatcher dispatcher(&configuration);
    btDbvtBroadphase broadphase;
    btCollisionWorld world(&dispatcher, &broadphase, &configuration);
    Array<btCollisionObject> objects(hulls_.size());
    for (const int i : hulls_.index_range()) {
      const int piece = in_.hull_piece[i];
      objects[i].setCollisionShape(hulls_[i].get());
      objects[i].setWorldTransform(btTransform(
          btQuaternion::getIdentity(),
          btVector3(
              in_.centers[piece * 3], in_.centers[piece * 3 + 1], in_.centers[piece * 3 + 2])));
      objects[i].setUserIndex(piece);
      world.addCollisionObject(&objects[i]);
    }
    world.performDiscreteCollisionDetection();
    for (const int i : IndexRange(dispatcher.getNumManifolds())) {
      const btPersistentManifold *manifold = dispatcher.getManifoldByIndexInternal(i);
      const int a = manifold->getBody0()->getUserIndex();
      const int b = manifold->getBody1()->getUserIndex();
      const double enough = 0.002 * std::min(sizes_[a], sizes_[b]);
      for (const int k : IndexRange(manifold->getNumContacts())) {
        if (a != b && manifold->getContactPoint(k).getDistance() < -enough) {
          apart_.add(pair_key(a, b));
          break;
        }
      }
    }
    for (btCollisionObject &object : objects) {
      world.removeCollisionObject(&object);
    }
  }

  /** Such pairs collide as others do once they have moved apart. */
  void release_overlaps()
  {
    if (apart_.is_empty()) {
      return;
    }
    Vector<uint64_t> done;
    for (const uint64_t key : apart_) {
      const int a = int(key >> 32);
      const int b = int(key & 0xffffffff);
      if (chunk_of_[a] == chunk_of_[b]) {
        continue;
      }
      const btVector3 before(in_.centers[b * 3] - in_.centers[a * 3],
                             in_.centers[b * 3 + 1] - in_.centers[a * 3 + 1],
                             in_.centers[b * 3 + 2] - in_.centers[a * 3 + 2]);
      const btTransform at = place_of(a);
      const btVector3 now = at.getBasis().transpose() * (place_of(b).getOrigin() - at.getOrigin());
      if ((now - before).length() > 0.3 * std::min(sizes_[a], sizes_[b])) {
        done.append(key);
      }
    }
    for (const uint64_t key : done) {
      apart_.remove(key);
    }
  }

  void record(MutableSpan<double> r_frame) const
  {
    for (const int piece : in_.masses.index_range()) {
      const btTransform place = place_of(piece);
      const btQuaternion turn = place.getRotation();
      MutableSpan<double> out = r_frame.slice(int64_t(piece) * 7, 7);
      out[0] = place.getOrigin().x();
      out[1] = place.getOrigin().y();
      out[2] = place.getOrigin().z();
      out[3] = turn.w();
      out[4] = turn.x();
      out[5] = turn.y();
      out[6] = turn.z();
    }
  }

  void remember_velocities()
  {
    for (std::unique_ptr<Chunk> &chunk : chunks_) {
      if (chunk && !chunk->held) {
        chunk->velocity = chunk->body->getLinearVelocity();
        chunk->spin = chunk->body->getAngularVelocity();
      }
    }
  }

  /** All the steps that were asked for while something is fast for its size, else half of them. */
  int steps_for_frame() const
  {
    const int least = (in_.substeps + 1) / 2;
    double most = in_.movers.is_empty() ? 0.0 : double(in_.substeps);
    for (const std::unique_ptr<Chunk> &chunk : chunks_) {
      if (chunk && !chunk->held && chunk->body->isActive()) {
        const double way = chunk->body->getLinearVelocity().length() / in_.fps;
        most = std::max(most, way / (0.15 * sizes_[chunk->pieces.first()]));
      }
    }
    return int(std::clamp(std::ceil(most), double(least), double(in_.substeps)));
  }

  /**
   * Take the last trembling out of what has come to lie. A heap sleeps only when all of it is
   * still, and until then costs as much as when it fell.
   */
  void settle()
  {
    for (std::unique_ptr<Chunk> &chunk : chunks_) {
      if (!chunk || chunk->held || !chunk->body->isActive()) {
        continue;
      }
      btRigidBody &body = *chunk->body;
      const double slow = 2.0 * body.getLinearSleepingThreshold();
      const bool calm = body.getLinearVelocity().length() < slow &&
                        body.getAngularVelocity().length() < 1.0;
      chunk->calm = calm ? chunk->calm + 1 : 0;
      /* Longer than anything hangs at the top of its flight. */
      if (chunk->calm > 0.2 * in_.fps) {
        body.setLinearVelocity(body.getLinearVelocity() * 0.6);
        body.setAngularVelocity(body.getAngularVelocity() * 0.6);
      }
    }
  }

  /**
   * Bullet pushes a piece out of a surface at the side that is nearer, which for one that is
   * pressed far into it is the far side: a thin floor would let it through. The middle of a piece
   * never passes what stands around.
   */
  void keep_out()
  {
    struct Around : btCollisionWorld::ClosestRayResultCallback {
      using ClosestRayResultCallback::ClosestRayResultCallback;
      bool needsCollision(btBroadphaseProxy *proxy) const override
      {
        const auto *object = static_cast<const btCollisionObject *>(proxy->m_clientObject);
        return object->getUserIndex() == -1 && object->isStaticObject();
      }
    };
    for (std::unique_ptr<Chunk> &chunk : chunks_) {
      if (!chunk || chunk->held || !chunk->body->isActive()) {
        continue;
      }
      btRigidBody &body = *chunk->body;
      const btVector3 now = body.getWorldTransform().getOrigin();
      const double half = halves_[chunk->pieces.first()];
      if ((now - chunk->clear).length() < 0.25 * half) {
        continue;
      }
      Around hit(chunk->clear, now);
      world_.rayTest(chunk->clear, now, hit);
      if (hit.hasHit() && hit.m_hitNormalWorld.length2() > 0.0) {
        btVector3 out = hit.m_hitNormalWorld.normalized();
        if (out.dot(now - chunk->clear) > 0.0) {
          out = -out;
        }
        btTransform place = body.getWorldTransform();
        place.setOrigin(hit.m_hitPointWorld + out * half);
        body.setWorldTransform(place);
        body.setInterpolationWorldTransform(place);
        const btVector3 velocity = body.getLinearVelocity();
        body.setLinearVelocity(velocity - out * std::min(double(velocity.dot(out)), 0.0));
        body.setAngularVelocity(body.getAngularVelocity() * 0.5);
        chunk->clear = place.getOrigin();
      }
      else {
        chunk->clear = now;
      }
    }
  }

  double resistance(const int piece) const
  {
    double sum = anchored_[piece] ? in_.anchors[piece] : 0.0;
    for (const int bond : bonds_of_[piece]) {
      if (bond_whole_[bond]) {
        sum += in_.bonds[bond].strength;
      }
    }
    return sum;
  }

  /** Break off what was hit harder in the last step than its joints take. */
  void strain(const double time, const int frame)
  {
    struct Hit {
      double impulse = 0.0;
      btVector3 point = btVector3(0, 0, 0);
    };
    Map<int, Hit> hits;
    for (const int i : IndexRange(dispatcher_.getNumManifolds())) {
      const btPersistentManifold *manifold = dispatcher_.getManifoldByIndexInternal(i);
      const btCollisionObject *bodies[2] = {manifold->getBody0(), manifold->getBody1()};
      for (const int side : IndexRange(2)) {
        const int index = bodies[side]->getUserIndex();
        if (index < 0) {
          continue;
        }
        const Chunk &chunk = *chunks_[index];
        if (!chunk.held && chunk.pieces.size() == 1) {
          continue;
        }
        const bool driven = chunk.held && bodies[1 - side]->getUserIndex() == -2;
        for (const int k : IndexRange(manifold->getNumContacts())) {
          const btManifoldPoint &point = manifold->getContactPoint(k);
          double impulse = point.getAppliedImpulse();
          if (driven) {
            /* Neither gives way to the other, so Bullet finds no force: what moves goes on. */
            impulse = point.getDistance() < 0.0 ? 1e30 : 0.0;
          }
          if (impulse <= 0.0) {
            continue;
          }
          int piece = chunk.pieces.first();
          if (chunk.compound) {
            const int child = side == 0 ? point.m_index0 : point.m_index1;
            if (child < 0 || child >= chunk.compound->getNumChildShapes()) {
              continue;
            }
            piece = chunk.compound->getChildShape(child)->getUserIndex();
          }
          Hit &hit = hits.lookup_or_add_default(piece);
          if (impulse > hit.impulse) {
            hit.point = point.getPositionWorldOnA();
          }
          hit.impulse += impulse;
        }
      }
    }
    if (hits.is_empty()) {
      return;
    }
    /* What is left of a blow after it broke a piece off goes on to those beside it. */
    Vector<int> order;
    for (const int piece : hits.keys()) {
      order.append(piece);
    }
    std::sort(order.begin(), order.end());
    Map<int, double> taken;
    Vector<std::pair<int, double>> queue;
    for (const int piece : order) {
      queue.append({piece, hits.lookup(piece).impulse});
    }
    Vector<int> broken;
    Set<int> gone;
    for (int64_t i = 0; i < queue.size(); i++) {
      const auto [piece, impulse] = queue[i];
      if (gone.contains(piece)) {
        continue;
      }
      double &sum = taken.lookup_or_add(piece, 0.0);
      sum += impulse;
      const double enough = resistance(piece);
      if (sum <= enough) {
        continue;
      }
      gone.add(piece);
      broken.append(piece);
      if (const Hit *hit = hits.lookup_ptr(piece)) {
        records_.append({time,
                         double(piece),
                         std::min(hit->impulse, 1e29),
                         {hit->point.x(), hit->point.y(), hit->point.z()}});
      }
      if (sum >= 1e29) {
        continue;
      }
      double beside = 0.0;
      for (const int bond : bonds_of_[piece]) {
        beside += bond_whole_[bond] ? in_.bonds[bond].strength : 0.0;
      }
      const double rest = 0.6 * (sum - enough);
      for (const int bond : bonds_of_[piece]) {
        if (bond_whole_[bond] && !gone.contains(other_end(bond, piece))) {
          queue.append({other_end(bond, piece), rest * in_.bonds[bond].strength / beside});
        }
      }
    }
    if (!broken.is_empty()) {
      break_off(broken, {}, frame, false);
    }
  }

  /**
   * Take \a broken off their chunks. \a planned: at a time that was asked for, before the step;
   * otherwise by a blow in the step that was just taken.
   */
  void break_off(const Span<int> broken,
                 const Map<int, BreakEvent> &pushed,
                 const int frame,
                 const bool planned)
  {
    Set<int> off;
    for (const int piece : broken) {
      off.add(piece);
      anchored_[piece] = false;
    }
    Vector<int> touched;
    for (const int piece : broken) {
      for (const int bond : bonds_of_[piece]) {
        if (!bond_whole_[bond]) {
          continue;
        }
        /* Some of what comes off together stays together: pieces are not all of a size. */
        const bool stays = off.contains(other_end(bond, piece)) && rng_.get_double() < 0.12;
        bond_whole_[bond] = stays;
      }
      touched.append_non_duplicates(chunk_of_[piece]);
    }
    for (const int index : touched) {
      split(index, off, pushed, frame, planned);
    }
  }

  /** Make new chunks of what is still joined in one. */
  void split(const int index,
             const Set<int> &off,
             const Map<int, BreakEvent> &pushed,
             const int frame,
             const bool planned)
  {
    std::unique_ptr<Chunk> old = std::move(chunks_[index]);
    const btTransform at = old->body->getWorldTransform();
    const btVector3 after = old->body->getLinearVelocity();
    const btVector3 after_spin = old->body->getAngularVelocity();
    const Vector<int> pieces = old->pieces;
    Array<btTransform> places(in_.masses.size());
    for (const int i : pieces.index_range()) {
      places[pieces[i]] = at * old->local[i];
    }
    world_.removeRigidBody(old->body.get());
    for (const Vector<int> &part : parts_of(pieces)) {
      Chunk &chunk = make_chunk(part, places, old->held && is_anchored(part));
      if (chunk.held) {
        continue;
      }
      btVector3 velocity = old->velocity;
      btVector3 spin = old->spin;
      if (!planned && !old->held) {
        /* The blow stopped the whole chunk. What did not break goes on as before it, to be stopped
         * by a contact of its own. */
        const double kept = off.contains(part.first()) ? 0.3 : 0.98;
        velocity = after.lerp(velocity, kept);
        spin = after_spin.lerp(spin, kept);
      }
      velocity += spin.cross(chunk.body->getWorldTransform().getOrigin() - at.getOrigin());
      double mass = 0.0;
      btVector3 push(0, 0, 0), turn(0, 0, 0);
      for (const int piece : part) {
        mass += in_.masses[piece];
        if (const BreakEvent *event = pushed.lookup_ptr(piece)) {
          push += event->velocity * in_.masses[piece];
          turn += event->spin * in_.masses[piece];
        }
        if (freed_[piece] < 0) {
          freed_[piece] = frame;
        }
      }
      chunk.body->setLinearVelocity(velocity + push / mass);
      chunk.body->setAngularVelocity(spin + turn / mass);
      chunk.velocity = chunk.body->getLinearVelocity();
      chunk.spin = chunk.body->getAngularVelocity();
      chunk.body->activate(true);
    }
    /* Whatever lay on it falls. */
    if (old->held) {
      for (std::unique_ptr<Chunk> &chunk : chunks_) {
        if (chunk && !chunk->held) {
          chunk->body->activate(true);
        }
      }
    }
  }

  /**
   * How much each piece that stands carries, as a part of what its joints toward the ground can:
   * weight goes from piece to piece the shortest way to one that is fixed.
   */
  Map<int, double> loads_of(const Chunk &chunk) const
  {
    Map<int, int> steps;
    Vector<int> order;
    for (const int piece : chunk.pieces) {
      if (anchored_[piece]) {
        steps.add(piece, 0);
        order.append(piece);
      }
    }
    for (int64_t i = 0; i < order.size(); i++) {
      const int step = steps.lookup(order[i]);
      for (const int bond : bonds_of_[order[i]]) {
        if (bond_whole_[bond] && steps.add(other_end(bond, order[i]), step + 1)) {
          order.append(other_end(bond, order[i]));
        }
      }
    }
    const double pull = in_.gravity.length();
    Map<int, double> weights;
    Map<int, btVector3> moments;
    for (const int piece : order) {
      const double weight = in_.masses[piece] * pull;
      weights.add(piece, weight);
      moments.add(piece, center(piece) * weight);
    }
    Map<int, double> loads;
    for (int64_t i = order.size() - 1; i >= 0; i--) {
      const int piece = order[i];
      const int step = steps.lookup(piece);
      if (step == 0) {
        loads.add(piece, 0.0);
        continue;
      }
      double hold = 0.0;
      btVector3 foot(0, 0, 0);
      for (const int bond : bonds_of_[piece]) {
        if (bond_whole_[bond] && steps.lookup(other_end(bond, piece)) < step) {
          hold += in_.bonds[bond].hold;
          foot += (center(piece) + center(other_end(bond, piece))) * 0.5 * in_.bonds[bond].hold;
        }
      }
      const double weight = weights.lookup(piece);
      const btVector3 moment = moments.lookup(piece);
      if (hold <= 0.0) {
        loads.add(piece, DBL_MAX);
        continue;
      }
      btVector3 arm = moment / weight - foot / hold;
      arm.setZ(0.0);
      const double lever = 1.0 + 4.0 * arm.length() / std::max(sizes_[piece], 1e-6);
      loads.add(piece, weight * lever / hold);
      for (const int bond : bonds_of_[piece]) {
        const int other = other_end(bond, piece);
        if (bond_whole_[bond] && steps.lookup(other) < step) {
          const double share = in_.bonds[bond].hold / hold;
          weights.lookup(other) += weight * share;
          moments.lookup(other) += moment * share;
        }
      }
    }
    return loads;
  }

  btVector3 center(const int piece) const
  {
    return btVector3(in_.centers[piece * 3], in_.centers[piece * 3 + 1], in_.centers[piece * 3 + 2]);
  }

  /** Let go of what stands on too little since something broke. */
  void give_way(const int frame)
  {
    Vector<int> weak;
    for (const std::unique_ptr<Chunk> &chunk : chunks_) {
      if (!chunk || !chunk->held) {
        continue;
      }
      const Map<int, double> loads = loads_of(*chunk);
      for (const auto &[piece, load] : loads.items()) {
        if (load > std::max(1.0, 1.4 * usual_load_[piece])) {
          weak.append(piece);
        }
      }
    }
    if (weak.is_empty()) {
      return;
    }
    std::sort(weak.begin(), weak.end());
    /* Not the piece comes off, only what it hangs from: the rest falls in one. */
    Vector<int> touched;
    for (const int piece : weak) {
      for (const int bond : bonds_of_[piece]) {
        const int other = other_end(bond, piece);
        if (bond_whole_[bond] && !std::binary_search(weak.begin(), weak.end(), other) &&
            center(other).z() <= center(piece).z() + 0.25 * sizes_[piece])
        {
          bond_whole_[bond] = false;
          touched.append_non_duplicates(chunk_of_[piece]);
        }
      }
    }
    for (const int index : touched) {
      split(index, {}, {}, frame, true);
    }
  }
};

#endif /* WITH_BULLET */

PyDoc_STRVAR(
    /* Wrap. */
    py_rigid_break_doc,
    ".. function:: rigid_break(hull_points, hull_offsets, hull_piece, centers, masses, frictions, "
    "bounces, anchors, bonds, bond_values, events, statics, movers, *, frames, fps, substeps, "
    "gravity, velocity, spin, floor, seed)\n"
    "\n"
    "   How pieces that are joined to each other fall apart. Lengths are metres, masses\n"
    "   kilograms, and all buffers float64 unless it is said otherwise.\n"
    "\n"
    "   :arg hull_points: The corners of convex hulls, 3 values each, from their piece's centre.\n"
    "   :arg hull_offsets: int32, each hull's first corner, and the corners' number last.\n"
    "   :arg hull_piece: int32, the piece each hull belongs to; every piece needs one.\n"
    "   :arg centers: 3 values per piece: its centre of mass, where it stands.\n"
    "   :arg masses, frictions, bounces: One value per piece.\n"
    "   :arg anchors: Per piece the impulse (N s) that tears it off what it is fixed to; 0 for\n"
    "      pieces that are not fixed.\n"
    "   :arg bonds: int32, the two pieces of each joint.\n"
    "   :arg bond_values: 2 values per joint: the impulse (N s) that breaks it, and the weight\n"
    "      (N) it carries.\n"
    "   :arg events: 8 values per piece that comes off by itself: its time in seconds, the piece,\n"
    "      its velocity (3) and its spin (3, radians a second).\n"
    "   :arg statics: What stands around: ``(points, tris)`` with tris int32.\n"
    "   :arg movers: What moves through, unstoppable: ``(points, matrices)``: the corners of its\n"
    "      hull, and 16 values per frame, row by row, without scale.\n"
    "   :arg velocity, spin: How whatever is not fixed moves at first.\n"
    "   :arg floor: The height of level ground everywhere, or None.\n"
    "   :return: ``(transforms, freed, breaks)``: float64, 7 values per frame and piece: the\n"
    "      place of its centre and its rotation (w, x, y, z) from how it stood; int32 per piece\n"
    "      the frame it came loose, 0 for what nothing held, -1 for never; and float64, 6 values\n"
    "      per piece that broke off:\n"
    "      time, piece, impulse, and where it was hit.\n"
    "   :rtype: tuple[bytes, bytes, bytes]\n");
static PyObject *py_rigid_break(PyObject * /*self*/, PyObject *args, PyObject *kw)
{
#ifndef WITH_BULLET
  UNUSED_VARS(args, kw);
  PyErr_SetString(PyExc_RuntimeError, "this Blender was built without Bullet");
  return nullptr;
#else
  PyObject *py_points, *py_offsets, *py_hull_piece, *py_centers, *py_masses, *py_frictions,
      *py_bounces, *py_anchors, *py_bonds, *py_bond_values, *py_events, *py_statics, *py_movers;
  int frames, substeps, seed;
  double fps;
  double gravity[3], velocity[3], spin[3];
  PyObject *py_floor;
  static const char *kwlist[] = {
      "hull_points", "hull_offsets", "hull_piece", "centers", "masses",   "frictions", "bounces",
      "anchors",     "bonds",        "bond_values", "events", "statics",  "movers",    "frames",
      "fps",         "substeps",     "gravity",    "velocity", "spin",    "floor",     "seed",
      nullptr};
  if (!PyArg_ParseTupleAndKeywords(args,
                                   kw,
                                   "OOOOOOOOOOOO!O!$idi(ddd)(ddd)(ddd)Oi:rigid_break",
                                   const_cast<char **>(kwlist),
                                   &py_points,
                                   &py_offsets,
                                   &py_hull_piece,
                                   &py_centers,
                                   &py_masses,
                                   &py_frictions,
                                   &py_bounces,
                                   &py_anchors,
                                   &py_bonds,
                                   &py_bond_values,
                                   &py_events,
                                   &PyList_Type,
                                   &py_statics,
                                   &PyList_Type,
                                   &py_movers,
                                   &frames,
                                   &fps,
                                   &substeps,
                                   &gravity[0],
                                   &gravity[1],
                                   &gravity[2],
                                   &velocity[0],
                                   &velocity[1],
                                   &velocity[2],
                                   &spin[0],
                                   &spin[1],
                                   &spin[2],
                                   &py_floor,
                                   &seed))
  {
    return nullptr;
  }
  if (frames < 1 || substeps < 1 || !(fps > 0.0) || !std::isfinite(fps)) {
    return value_error("frames, substeps and fps must be above 0");
  }
  PyBuf points_buf, offsets_buf, hull_piece_buf, centers_buf, masses_buf, frictions_buf,
      bounces_buf, anchors_buf, bonds_buf, bond_values_buf, events_buf;
  if (!masses_buf.acquire(py_masses, 'd', 1, "masses")) {
    return nullptr;
  }
  const int64_t pieces_num = masses_buf.size();
  if (!points_buf.acquire(py_points, 'd', 12, "hull_points") ||
      !offsets_buf.acquire(py_offsets, 'i', 2, "hull_offsets") ||
      !hull_piece_buf.acquire(py_hull_piece, 'i', pieces_num, "hull_piece") ||
      !centers_buf.acquire(py_centers, 'd', pieces_num * 3, "centers") ||
      !frictions_buf.acquire(py_frictions, 'd', pieces_num, "frictions") ||
      !bounces_buf.acquire(py_bounces, 'd', pieces_num, "bounces") ||
      !anchors_buf.acquire(py_anchors, 'd', pieces_num, "anchors") ||
      !bonds_buf.acquire(py_bonds, 'i', -1, "bonds") ||
      !bond_values_buf.acquire(py_bond_values, 'd', bonds_buf.size(), "bond_values") ||
      !events_buf.acquire(py_events, 'd', -1, "events"))
  {
    return nullptr;
  }
  const auto is_finite = [](const PyBuf &buf) {
    const Span<double> values = buf.span<double>();
    return std::all_of(values.begin(), values.end(), [](const double v) { return std::isfinite(v); });
  };
  if (!is_finite(points_buf) || !is_finite(centers_buf) || !is_finite(events_buf) ||
      !is_finite(bond_values_buf) || !is_finite(frictions_buf) || !is_finite(bounces_buf) ||
      !is_finite(anchors_buf))
  {
    return value_error("every number must be finite");
  }
  const Span<double> masses = masses_buf.span<double>();
  if (std::any_of(masses.begin(), masses.end(), [](const double m) {
        return !(m > 0.0) || !std::isfinite(m);
      }))
  {
    return value_error("masses must all be above 0");
  }
  const auto is_piece = [&](const double value) {
    return value >= 0.0 && value < double(pieces_num);
  };

  BreakInput in;
  in.hull_points = points_buf.span<double>();
  in.hull_offsets = offsets_buf.span<int>();
  in.hull_piece = hull_piece_buf.span<int>();
  if (in.hull_offsets.size() != in.hull_piece.size() + 1 || in.hull_offsets.first() != 0 ||
      int64_t(in.hull_offsets.last()) * 3 != in.hull_points.size())
  {
    return value_error("hull_offsets must go from 0 to the number of corners, one more than hulls");
  }
  Array<bool> has_hull(pieces_num, false);
  for (const int64_t i : in.hull_piece.index_range()) {
    if (in.hull_offsets[i + 1] - in.hull_offsets[i] < 4) {
      return value_error("hull %lld has fewer than 4 corners", (long long)i);
    }
    if (!is_piece(in.hull_piece[i])) {
      return value_error("hull %lld is of piece %d of %lld",
                         (long long)i,
                         in.hull_piece[i],
                         (long long)pieces_num);
    }
    has_hull[in.hull_piece[i]] = true;
  }
  if (has_hull.as_span().contains(false)) {
    return value_error("every piece needs a hull");
  }
  in.centers = centers_buf.span<double>();
  in.masses = masses;
  in.frictions = frictions_buf.span<double>();
  in.bounces = bounces_buf.span<double>();
  in.anchors = anchors_buf.span<double>();
  const Span<int> bonds = bonds_buf.span<int>();
  const Span<double> bond_values = bond_values_buf.span<double>();
  for (int64_t i = 0; i + 1 < bonds.size(); i += 2) {
    if (!is_piece(bonds[i]) || !is_piece(bonds[i + 1]) || bonds[i] == bonds[i + 1]) {
      return value_error("joint %lld is between %d and %d", (long long)(i / 2), bonds[i], bonds[i + 1]);
    }
    in.bonds.append({bonds[i], bonds[i + 1], bond_values[i], bond_values[i + 1]});
  }
  const Span<double> events = events_buf.span<double>();
  if (events.size() % 8 != 0) {
    return value_error("events: expected 8 values each, got %lld", (long long)events.size());
  }
  /* The first one first. Their order is sorted, not they: MSVC's `stable_sort` refuses types with
   * an alignment as large as that of `btVector3`. */
  Array<int64_t> order(events.size() / 8);
  for (const int64_t i : order.index_range()) {
    if (!is_piece(events[i * 8 + 1])) {
      return value_error("event %lld is of piece %g", (long long)i, events[i * 8 + 1]);
    }
    order[i] = i;
  }
  std::stable_sort(order.begin(), order.end(), [&](const int64_t a, const int64_t b) {
    return events[a * 8] < events[b * 8];
  });
  for (const int64_t i : order) {
    const Span<double> e = events.slice(i * 8, 8);
    in.events.append(
        {e[0], int(e[1]), btVector3(e[2], e[3], e[4]), btVector3(e[5], e[6], e[7])});
  }

  Vector<std::unique_ptr<PyBuf>> held;
  const auto next = [&](PyObject *value, const char kind, const int64_t least, const char *name) {
    held.append(std::make_unique<PyBuf>());
    return held.last()->acquire(value, kind, least, name) ? held.last().get() : nullptr;
  };
  for (const Py_ssize_t i : IndexRange(PyList_GET_SIZE(py_statics))) {
    PyObject *py_co, *py_tris;
    if (!PyArg_ParseTuple(PyList_GET_ITEM(py_statics, i), "OO:statics", &py_co, &py_tris)) {
      return nullptr;
    }
    const PyBuf *co = next(py_co, 'd', 9, "statics' points");
    const PyBuf *tris = co ? next(py_tris, 'i', 3, "statics' tris") : nullptr;
    if (tris == nullptr) {
      return nullptr;
    }
    const Span<int> corners = tris->span<int>();
    if (corners.size() % 3 != 0 || std::any_of(corners.begin(), corners.end(), [&](const int v) {
          return v < 0 || int64_t(v) * 3 + 2 >= co->size();
        }))
    {
      return value_error("statics %lld: a triangle has a vertex that is not there", (long long)i);
    }
    if (!is_finite(*co)) {
      return value_error("every number must be finite");
    }
    in.statics.append({co->span<double>(), corners});
  }
  for (const Py_ssize_t i : IndexRange(PyList_GET_SIZE(py_movers))) {
    PyObject *py_co, *py_matrices;
    if (!PyArg_ParseTuple(PyList_GET_ITEM(py_movers, i), "OO:movers", &py_co, &py_matrices)) {
      return nullptr;
    }
    const PyBuf *co = next(py_co, 'd', 12, "movers' points");
    const PyBuf *matrices = co ? next(py_matrices, 'd', int64_t(frames) * 16, "movers' matrices") :
                                 nullptr;
    if (matrices == nullptr) {
      return nullptr;
    }
    if (!is_finite(*co) || !is_finite(*matrices)) {
      return value_error("every number must be finite");
    }
    in.movers.append({co->span<double>(), matrices->span<double>()});
  }
  if (py_floor != Py_None) {
    in.has_floor = true;
    in.floor = PyFloat_AsDouble(py_floor);
    if (PyErr_Occurred()) {
      return nullptr;
    }
  }
  in.gravity = btVector3(gravity[0], gravity[1], gravity[2]);
  in.velocity = btVector3(velocity[0], velocity[1], velocity[2]);
  in.spin = btVector3(spin[0], spin[1], spin[2]);
  in.frames = frames;
  in.substeps = substeps;
  in.fps = fps;
  in.seed = uint32_t(seed);

  Array<double> transforms(int64_t(frames) * pieces_num * 7);
  Array<int> freed;
  Vector<BreakRecord> records;
  Py_BEGIN_ALLOW_THREADS;
  {
    Breaker breaker(in);
    breaker.run(transforms);
    freed = breaker.freed();
    records = breaker.records();
  }
  Py_END_ALLOW_THREADS;
  PyObject *py_transforms = bytes_from(transforms.as_span());
  PyObject *py_freed = bytes_from(freed.as_span());
  PyObject *py_records = bytes_from(records.as_span());
  if (py_transforms == nullptr || py_freed == nullptr || py_records == nullptr) {
    Py_XDECREF(py_transforms);
    Py_XDECREF(py_freed);
    Py_XDECREF(py_records);
    return nullptr;
  }
  return Py_BuildValue("(NNN)", py_transforms, py_freed, py_records);
#endif
}

#ifdef __GNUC__
#  pragma GCC diagnostic push
#  pragma GCC diagnostic ignored "-Wcast-function-type"
#endif

PyMethodDef break_methods[] = {
    {"rigid_break", (PyCFunction)py_rigid_break, METH_VARARGS | METH_KEYWORDS, py_rigid_break_doc},
    {nullptr, nullptr, 0, nullptr},
};

#ifdef __GNUC__
#  pragma GCC diagnostic pop
#endif

}  // namespace blender::agent
