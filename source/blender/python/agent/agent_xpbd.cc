/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup pyagent
 *
 * A small-step XPBD particle solver (Macklin et al. 2019, "Small Steps in Physics Simulation"):
 * one constraint iteration per substep, many substeps per step. It has:
 * - distance constraints, for stretch and (between the wing vertices of neighbouring triangles)
 *   bending;
 * - attachment pairs, whose rest length shrinks over a number of steps, for sewing seams;
 * - pins;
 * - collisions with triangle meshes, static or moving, with friction;
 * - particle contacts with a radius per particle and friction, for self-collision and grains;
 * - volume constraints on closed triangle meshes, for soft bodies under pressure.
 *
 * A callback can read the positions after every step, for caching frames.
 *
 * Two-particle constraints are graph-coloured so that each colour runs in parallel with no two
 * constraints sharing a particle, which keeps runs deterministic. It backs `agent.garment` and
 * `agent.sim`.
 */

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <limits>
#include <memory>
#include <new>

#include "BLI_array.hh"
#include "BLI_function_ref.hh"
#include "BLI_kdopbvh.hh"
#include "BLI_math_geom.hh"
#include "BLI_math_vector.hh"
#include "BLI_task.hh"
#include "BLI_vector.hh"

#include "agent_py_module.hh"
#include "agent_py_util.hh"

namespace blender::agent {

/* -------------------------------------------------------------------- */
/** \name Solver
 * \{ */

static constexpr int64_t MAX_PARTICLES = int64_t(1) << 26;
static constexpr int MAX_SUBSTEPS = 1000;
static constexpr int MAX_CONTACT_ITERATIONS = 16;
/** Passes at most that push apart particles overlapping when a run starts. */
static constexpr int PRESTABILIZE_ITERATIONS = 16;
static constexpr int64_t MAX_WORK = int64_t(1) << 40;
/** Over-relaxation of averaged particle contacts. */
static constexpr float CONTACT_RELAXATION = 1.5f;
/** Colours available to the parallel solve; constraints that find none run serially. */
static constexpr int PARALLEL_COLORS = 64;

enum class Kind : uint8_t { Edge, Bend, Attach };

struct Distance {
  int a, b;
  float rest;
  float compliance;
  Kind kind;
};

/** Keeps the volume enclosed by a closed triangle mesh at its rest value. */
struct Volume {
  Array<int3> tris;
  /** The particles the triangles use, each once. */
  Array<int> verts;
  float rest;
  float compliance;
};

struct Collider {
  Array<float3> start;
  /** Positions at the last step; empty for a static collider. */
  Array<float3> end;
  Array<int3> tris;
  /** This step's positions at its start and end (the same array content for a static one). */
  Array<float3> from, to;
  std::unique_ptr<BVHTree, BVHTreeDeleter> tree;
  /** Largest distance a collider vertex moves in one substep. */
  float motion = 0.0f;

  bool moving() const
  {
    return !end.is_empty();
  }
};

struct Settings {
  float3 gravity;
  float dt;
  int substeps;
  int64_t steps;
  float damping;
  float friction;
  /** Largest particle radius (0: no contacts). */
  float max_radius;
  float contact_friction;
  /** Times the particle contacts are solved each substep. */
  int contact_iterations;
  int attach_ramp;
};

struct Report {
  float max_edge_strain = 0.0f;
  float mean_edge_strain = 0.0f;
  float max_attach_gap = 0.0f;
  float min_collider_distance = std::numeric_limits<float>::infinity();
  int64_t penetrations = 0;
  int colors = 0;
  int64_t steps = 0;
  Vector<float> volumes;
};

/** Where on a triangle (at substep time `t`) a point is nearest, for the BVH search. */
struct NearestData {
  const Collider *collider;
  float t;
};

static float3 lerp3(const float3 &a, const float3 &b, const float t)
{
  return a + (b - a) * t;
}

static void tri_at(const Collider &c, const int tri, const float t, float3 r_co[3])
{
  const int3 &v = c.tris[tri];
  for (int k = 0; k < 3; k++) {
    r_co[k] = lerp3(c.from[v[k]], c.to[v[k]], t);
  }
}

static void nearest_on_tri(void *userdata,
                           const int index,
                           const float co[3],
                           BVHTreeNearest *nearest)
{
  const NearestData &data = *static_cast<const NearestData *>(userdata);
  float3 tri[3];
  tri_at(*data.collider, index, data.t, tri);
  float3 closest;
  closest_on_tri_to_point_v3(closest, co, tri[0], tri[1], tri[2]);
  const float dist_sq = math::distance_squared(closest, float3(co));
  if (dist_sq < nearest->dist_sq) {
    nearest->index = index;
    nearest->dist_sq = dist_sq;
    copy_v3_v3(nearest->co, closest);
    const float3 normal = math::normalize(math::cross(tri[1] - tri[0], tri[2] - tri[0]));
    copy_v3_v3(nearest->no, normal);
  }
}

/** Barycentric weights of \a p (on the triangle's plane) in triangle \a tri. */
static float3 barycentric(const float3 tri[3], const float3 &p)
{
  float3 w;
  interp_weights_tri_v3(w, tri[0], tri[1], tri[2], p);
  return w;
}

static void build_tree(Collider &c)
{
  const bool moving = c.moving();
  BVHTree *tree = BLI_bvhtree_new(int(c.tris.size()), 0.0f, 4, 6);
  for (const int64_t i : c.tris.index_range()) {
    float co[6][3];
    for (int k = 0; k < 3; k++) {
      copy_v3_v3(co[k], c.from[c.tris[i][k]]);
      copy_v3_v3(co[k + 3], c.to[c.tris[i][k]]);
    }
    BLI_bvhtree_insert(tree, int(i), co[0], moving ? 6 : 3);
  }
  BLI_bvhtree_balance(tree);
  c.tree.reset(tree);
}

/** Sets the colliders' positions for step \a step of \a steps and rebuilds moving ones' trees. */
static void colliders_for_step(MutableSpan<Collider> colliders,
                               const int64_t step,
                               const int64_t steps,
                               const int substeps)
{
  for (Collider &c : colliders) {
    if (!c.moving()) {
      if (!c.tree) {
        c.from = c.start;
        c.to = c.start;
        build_tree(c);
      }
      continue;
    }
    const float t0 = float(step) / float(steps);
    const float t1 = float(step + 1) / float(steps);
    float motion = 0.0f;
    for (const int64_t v : c.start.index_range()) {
      c.from[v] = lerp3(c.start[v], c.end[v], t0);
      c.to[v] = lerp3(c.start[v], c.end[v], t1);
      motion = std::max(motion, math::distance(c.from[v], c.to[v]));
    }
    c.motion = motion / float(substeps);
    build_tree(c);
  }
}

/**
 * Greedy colouring: no two constraints of one colour share a particle. Returns the constraint
 * order grouped by colour and each colour's offset into it; the last group (colour
 * #PARALLEL_COLORS) holds the constraints that found no free colour and runs serially.
 */
static int color_constraints(const Span<Distance> constraints,
                             const int64_t particles,
                             Array<int> &r_order,
                             Array<int> &r_offsets)
{
  Array<uint64_t> used(particles, 0);
  Array<int> color(constraints.size());
  Array<int> counts(PARALLEL_COLORS + 1, 0);
  for (const int64_t i : constraints.index_range()) {
    const Distance &d = constraints[i];
    const uint64_t taken = used[d.a] | used[d.b];
    int c = PARALLEL_COLORS;
    if (taken != ~uint64_t(0)) {
      c = std::countr_zero(~taken);
      used[d.a] |= uint64_t(1) << c;
      used[d.b] |= uint64_t(1) << c;
    }
    color[i] = c;
    counts[c]++;
  }
  r_offsets = Array<int>(PARALLEL_COLORS + 2, 0);
  for (int c = 0; c <= PARALLEL_COLORS; c++) {
    r_offsets[c + 1] = r_offsets[c] + counts[c];
  }
  Array<int> fill(r_offsets.as_span().drop_back(1));
  r_order = Array<int>(constraints.size());
  for (const int64_t i : constraints.index_range()) {
    r_order[fill[color[i]]++] = int(i);
  }
  int used_colors = 0;
  for (int c = 0; c <= PARALLEL_COLORS; c++) {
    used_colors += counts[c] > 0;
  }
  return used_colors;
}

/** Each particle's neighbours up to two constraint hops away, sorted: they never contact. */
static void two_ring(const Span<Distance> constraints,
                     const int64_t particles,
                     Array<int64_t> &r_offsets,
                     Array<int> &r_ring)
{
  Array<Vector<int>> one(particles);
  for (const Distance &d : constraints) {
    one[d.a].append(d.b);
    one[d.b].append(d.a);
  }
  Array<Vector<int>> two(particles);
  threading::parallel_for(IndexRange(particles), 1024, [&](const IndexRange range) {
    for (const int64_t i : range) {
      Vector<int> &ring = two[i];
      for (const int j : one[i]) {
        ring.append(j);
        ring.extend(one[j].as_span());
      }
      std::sort(ring.begin(), ring.end());
      ring.resize(std::unique(ring.begin(), ring.end()) - ring.begin());
    }
  });
  r_offsets = Array<int64_t>(particles + 1, 0);
  for (const int64_t i : IndexRange(particles)) {
    r_offsets[i + 1] = r_offsets[i] + two[i].size();
  }
  r_ring = Array<int>(r_offsets.last());
  for (const int64_t i : IndexRange(particles)) {
    std::copy(two[i].begin(), two[i].end(), r_ring.begin() + r_offsets[i]);
  }
}

static uint64_t cell_hash(const int3 &cell)
{
  return (uint64_t(uint32_t(cell.x)) * 73856093u) ^ (uint64_t(uint32_t(cell.y)) * 19349663u) ^
         (uint64_t(uint32_t(cell.z)) * 83492791u);
}

/** The particles sorted into a hashed grid of cells, kept between calls so they allocate nothing.
 */
struct ContactGrid {
  Array<int3> cells;
  Array<int> keys;
  /** Where each bucket's particles start in the arrays below. */
  Array<int> start;
  Array<int> fill;
  /** The particles by bucket and their positions and radii, next to each other in memory. */
  Array<int> sorted;
  Array<float3> x;
  Array<float> radius;
  Array<float3> delta;

  ContactGrid(const int64_t n) : cells(n), keys(n), sorted(n), x(n), radius(n), delta(n)
  {
    int64_t table = n > 0 ? 1 : 0;
    while (table < 2 * n) {
      table *= 2;
    }
    start = Array<int>(table + 1);
    fill = Array<int>(table);
  }
};

/**
 * Pushes apart particles closer than the sum of their radii, except constraint neighbours, and
 * applies friction to their relative sliding (Jacobi: each particle sums its own corrections,
 * then all move at once, so the result does not depend on thread timing). Particles of radius 0
 * take no part.
 */
static void solve_contacts(MutableSpan<float3> x,
                           const Span<float3> prev,
                           const Span<float> w,
                           const Span<float> radius,
                           const Settings &s,
                           const Span<int64_t> ring_offsets,
                           const Span<int> ring,
                           ContactGrid &grid)
{
  const int64_t n = x.size();
  const float cell = 2.0f * s.max_radius;
  const float inv_cell = 1.0f / cell;
  const uint64_t mask = uint64_t(grid.fill.size() - 1);
  MutableSpan<int3> cells = grid.cells;
  MutableSpan<int> start = grid.start;
  MutableSpan<float3> delta = grid.delta;
  threading::parallel_for(IndexRange(n), 4096, [&](const IndexRange range) {
    for (const int64_t i : range) {
      cells[i] = int3(math::floor(x[i] * inv_cell));
      grid.keys[i] = int(cell_hash(cells[i]) & mask);
    }
  });
  start.fill(0);
  for (const int key : grid.keys) {
    start[key + 1]++;
  }
  for (const int64_t k : grid.fill.index_range()) {
    start[k + 1] += start[k];
  }
  grid.fill.as_mutable_span().copy_from(start.drop_back(1));
  for (const int64_t i : IndexRange(n)) {
    const int slot = grid.fill[grid.keys[i]]++;
    grid.sorted[slot] = int(i);
    grid.x[slot] = x[i];
    grid.radius[slot] = radius[i];
  }
  /* In the order of the grid, so that the particles of a cell use the same buckets. */
  threading::parallel_for(IndexRange(n), 256, [&](const IndexRange range) {
    int buckets[27];
    int num_buckets = 0;
    int3 buckets_cell(0);
    bool has_buckets = false;
    for (const int64_t at : range) {
      const int i = grid.sorted[at];
      delta[i] = float3(0.0f);
      if (w[i] == 0.0f || radius[i] == 0.0f) {
        continue;
      }
      int count = 0;
      if (!has_buckets || buckets_cell != cells[i]) {
        buckets_cell = cells[i];
        has_buckets = true;
        num_buckets = 0;
        for (int dz = -1; dz <= 1; dz++) {
          for (int dy = -1; dy <= 1; dy++) {
            for (int dx = -1; dx <= 1; dx++) {
              const int bucket = int(cell_hash(buckets_cell + int3(dx, dy, dz)) & mask);
              if (start[bucket] != start[bucket + 1]) {
                buckets[num_buckets++] = bucket;
              }
            }
          }
        }
        std::sort(buckets, buckets + num_buckets);
        num_buckets = int(std::unique(buckets, buckets + num_buckets) - buckets);
      }
      const Span<int> excluded = ring.slice(ring_offsets[i],
                                            ring_offsets[i + 1] - ring_offsets[i]);
      float3 sum(0.0f);
      for (int b = 0; b < num_buckets; b++) {
        for (int slot = start[buckets[b]]; slot < start[buckets[b] + 1]; slot++) {
          const float3 d = x[i] - grid.x[slot];
          const float dist_sq = math::length_squared(d);
          const float reach = radius[i] + grid.radius[slot];
          if (dist_sq >= reach * reach) {
            continue;
          }
          const int j = grid.sorted[slot];
          if (j == i || radius[j] == 0.0f) {
            continue;
          }
          const int3 diff = cells[j] - cells[i];
          if (std::abs(diff.x) > 1 || std::abs(diff.y) > 1 || std::abs(diff.z) > 1) {
            continue; /* Another cell that hashed to the same bucket. */
          }
          if (std::binary_search(excluded.begin(), excluded.end(), j)) {
            continue;
          }
          float dist;
          float3 normal;
          if (dist_sq < 1e-20f) {
            /* Coincident: no direction to push along. Take one from the pair's indices (a
             * golden-angle point on the sphere), opposite for the two, so they separate the
             * same way every run. */
            const int64_t lo = std::min<int64_t>(i, j), hi = std::max<int64_t>(i, j);
            const float k = float((lo * 7919 + hi) % 1024) + 0.5f;
            const float z = 1.0f - 2.0f * k / 1024.0f;
            const float r = std::sqrt(std::max(0.0f, 1.0f - z * z));
            const float phi = k * 2.39996323f;
            const float3 dir(r * std::cos(phi), r * std::sin(phi), z);
            dist = 0.0f;
            normal = i < j ? dir : -dir;
          }
          else {
            dist = std::sqrt(dist_sq);
            normal = d / dist;
          }
          const float depth = reach - dist;
          const float share = w[i] / (w[i] + w[j]);
          sum += normal * (depth * share);
          if (s.contact_friction > 0.0f) {
            /* Undo relative sliding this substep, up to friction times the push. */
            const float3 rel = (x[i] - prev[i]) - (x[j] - prev[j]);
            const float3 tangential = rel - normal * math::dot(rel, normal);
            const float slide = math::length(tangential);
            const float stop = s.contact_friction * depth;
            if (slide > 1e-12f) {
              sum -= (slide <= stop ? tangential : tangential * (stop / slide)) * share;
            }
          }
          count++;
        }
      }
      if (count > 0) {
        /* Averaged, so stacked contacts do not overshoot, but over-relaxed (successive
         * over-relaxation, as in Macklin et al. 2014) so piles converge in few substeps. */
        delta[i] = sum * std::min(1.0f, CONTACT_RELAXATION / float(count));
      }
    }
  });
  threading::parallel_for(IndexRange(n), 4096, [&](const IndexRange range) {
    for (const int64_t i : range) {
      x[i] += delta[i];
    }
  });
}

static void solve_distance(const Distance &d,
                           MutableSpan<float3> x,
                           const Span<float> w,
                           const float inv_h2)
{
  const float wsum = w[d.a] + w[d.b];
  const float alpha = d.compliance * inv_h2;
  if (wsum + alpha <= 0.0f) {
    return;
  }
  const float3 diff = x[d.a] - x[d.b];
  const float len = math::length(diff);
  if (len < 1e-12f) {
    return;
  }
  const float c = len - d.rest;
  const float lambda = -c / (wsum + alpha);
  const float3 n = diff / len;
  x[d.a] += n * (lambda * w[d.a]);
  x[d.b] -= n * (lambda * w[d.b]);
}

/**
 * One XPBD projection of a volume constraint: C = V - rest, where V sums the signed tetrahedra
 * from an origin to each triangle (exact for a closed mesh, whatever the origin). \a grad is
 * scratch, one per particle.
 */
static float solve_volume(const Volume &vol,
                          MutableSpan<float3> x,
                          const Span<float> w,
                          const float inv_h2,
                          MutableSpan<float3> grad)
{
  /* Measured about a vertex of the mesh, for precision far from the world origin. */
  const float3 origin = x[vol.verts[0]];
  double six_volume = 0.0;
  for (const int v : vol.verts) {
    grad[v] = float3(0.0f);
  }
  for (const int3 &tri : vol.tris) {
    const float3 a = x[tri[0]] - origin, b = x[tri[1]] - origin, c = x[tri[2]] - origin;
    six_volume += double(math::dot(math::cross(a, b), c));
    grad[tri[0]] += math::cross(b, c);
    grad[tri[1]] += math::cross(c, a);
    grad[tri[2]] += math::cross(a, b);
  }
  const float volume = float(six_volume / 6.0);
  double denominator = double(vol.compliance) * double(inv_h2);
  for (const int v : vol.verts) {
    grad[v] /= 6.0f;
    denominator += double(w[v]) * double(math::length_squared(grad[v]));
  }
  if (denominator <= 1e-30) {
    return volume;
  }
  const float lambda = float(-(double(volume) - double(vol.rest)) / denominator);
  for (const int v : vol.verts) {
    x[v] += grad[v] * (lambda * w[v]);
  }
  return volume;
}

static float measure_volume(const Volume &vol, const Span<float3> x)
{
  const float3 origin = x[vol.verts[0]];
  double six_volume = 0.0;
  for (const int3 &tri : vol.tris) {
    six_volume += double(
        math::dot(math::cross(x[tri[0]] - origin, x[tri[1]] - origin), x[tri[2]] - origin));
  }
  return float(six_volume / 6.0);
}

/** Pushes particle \a i out of the colliders and applies friction against their motion. */
static void solve_collisions(const int64_t i,
                             MutableSpan<float3> x,
                             const Span<float3> prev,
                             const Span<Collider> colliders,
                             const Settings &s,
                             const float skin,
                             const float t)
{
  for (const Collider &c : colliders) {
    if (c.tris.is_empty()) {
      continue;
    }
    const float reach = skin + math::distance(x[i], prev[i]) + c.motion + 1e-6f;
    NearestData data{&c, t};
    BVHTreeNearest nearest;
    nearest.index = -1;
    nearest.dist_sq = reach * reach;
    BLI_bvhtree_find_nearest(c.tree.get(), x[i], &nearest, nearest_on_tri, &data);
    if (nearest.index == -1) {
      continue;
    }
    const float3 surface(nearest.co);
    const float3 normal(nearest.no);
    const float3 offset = x[i] - surface;
    const float along = math::dot(offset, normal);
    const float dist = std::sqrt(nearest.dist_sq);
    float depth;
    float3 push_dir;
    if (along >= 0.0f) {
      if (dist >= skin) {
        continue;
      }
      /* Outside but within the skin: push straight away from the nearest point, which is
       * smooth around edges and corners. */
      push_dir = dist > 1e-12f ? offset / dist : normal;
      depth = skin - dist;
    }
    else {
      push_dir = normal;
      depth = skin - along;
    }
    x[i] += push_dir * depth;
    if (s.friction <= 0.0f) {
      continue;
    }
    float3 surface_motion(0.0f);
    if (c.moving()) {
      float3 tri[3];
      tri_at(c, nearest.index, t, tri);
      const float3 bary = barycentric(tri, surface);
      const int3 &v = c.tris[nearest.index];
      for (int k = 0; k < 3; k++) {
        surface_motion += (c.to[v[k]] - c.from[v[k]]) * (bary[k] / float(s.substeps));
      }
    }
    const float3 rel = (x[i] - prev[i]) - surface_motion;
    const float3 tangential = rel - push_dir * math::dot(rel, push_dir);
    const float slide = math::length(tangential);
    if (slide < 1e-12f) {
      continue;
    }
    const float stop = s.friction * depth;
    x[i] -= slide <= stop ? tangential : tangential * (stop / slide);
  }
}

static float signed_collider_distance(const float3 &co, const Span<Collider> colliders)
{
  float best = std::numeric_limits<float>::infinity();
  for (const Collider &c : colliders) {
    if (c.tris.is_empty()) {
      continue;
    }
    NearestData data{&c, 1.0f};
    BVHTreeNearest nearest;
    nearest.index = -1;
    nearest.dist_sq = std::numeric_limits<float>::max();
    BLI_bvhtree_find_nearest(c.tree.get(), co, &nearest, nearest_on_tri, &data);
    if (nearest.index == -1) {
      continue;
    }
    const float dist = std::sqrt(nearest.dist_sq);
    const float along = math::dot(co - float3(nearest.co), float3(nearest.no));
    const float signed_dist = along < 0.0f ? -dist : dist;
    if (std::abs(signed_dist) < std::abs(best)) {
      best = signed_dist;
    }
  }
  return best;
}

/**
 * Runs the steps. \a on_step, when set, is called after each step with the number of steps
 * done; when it returns false the run stops there.
 */
static Report solve(MutableSpan<float3> x,
                    MutableSpan<float3> v,
                    Span<float> w,
                    const Span<float> radius,
                    const Span<float> skin,
                    MutableSpan<Distance> constraints,
                    const Span<float> attach_target,
                    const Span<Volume> volumes,
                    MutableSpan<Collider> colliders,
                    const Settings &s,
                    const FunctionRef<bool(int64_t)> on_step)
{
  Report report;
  const int64_t n = x.size();
  Array<int> order, offsets;
  report.colors = color_constraints(constraints, n, order, offsets);
  Array<int64_t> ring_offsets;
  Array<int> ring;
  const bool contacts = s.max_radius > 0.0f;
  if (contacts) {
    two_ring(constraints, n, ring_offsets, ring);
  }

  /* Attachments start at their current length and shrink to their target over the ramp. */
  Array<float> attach_start(constraints.size(), 0.0f);
  for (const int64_t c : constraints.index_range()) {
    if (constraints[c].kind == Kind::Attach) {
      attach_start[c] = math::distance(x[constraints[c].a], x[constraints[c].b]);
    }
  }

  const float h = s.dt / float(s.substeps);
  const float inv_h2 = 1.0f / (h * h);
  const float keep = std::max(0.0f, 1.0f - s.damping * h);
  Array<float3> prev(n);
  ContactGrid grid(contacts ? n : 0);
  Array<float3> grad(volumes.is_empty() ? 0 : n);

  if (contacts) {
    /* Pre-stabilisation (Macklin et al. 2014): particles that overlap when the run starts are
     * pushed apart before the first step, which gives them no velocity. Solved within a substep,
     * a deep overlap would become a velocity that throws the particles apart. */
    Settings still = s;
    still.contact_friction = 0.0f; /* Friction reads the previous positions: there are none. */
    for (int k = 0; k < PRESTABILIZE_ITERATIONS; k++) {
      solve_contacts(x, x, w, radius, still, ring_offsets, ring, grid);
      float largest = 0.0f;
      for (const float3 &d : grid.delta) {
        largest = std::max(largest, math::length_squared(d));
      }
      if (std::sqrt(largest) <= 1e-3f * s.max_radius) {
        break;
      }
    }
  }

  for (int64_t step = 0; step < s.steps; step++) {
    colliders_for_step(colliders, step, s.steps, s.substeps);
    const float ramp = s.attach_ramp > 0 ? std::min(1.0f, float(step + 1) / float(s.attach_ramp)) :
                                           1.0f;
    for (const int64_t c : constraints.index_range()) {
      if (constraints[c].kind == Kind::Attach) {
        constraints[c].rest = attach_start[c] + (attach_target[c] - attach_start[c]) * ramp;
      }
    }
    for (int sub = 0; sub < s.substeps; sub++) {
      const float t = float(sub + 1) / float(s.substeps);
      threading::parallel_for(IndexRange(n), 4096, [&](const IndexRange range) {
        for (const int64_t i : range) {
          prev[i] = x[i];
          if (w[i] > 0.0f) {
            v[i] += s.gravity * h;
            x[i] += v[i] * h;
          }
        }
      });
      for (int color = 0; color < PARALLEL_COLORS; color++) {
        const IndexRange group(offsets[color], offsets[color + 1] - offsets[color]);
        threading::parallel_for(group, 1024, [&](const IndexRange range) {
          for (const int64_t k : range) {
            solve_distance(constraints[order[k]], x, w, inv_h2);
          }
        });
      }
      for (int k = offsets[PARALLEL_COLORS]; k < offsets[PARALLEL_COLORS + 1]; k++) {
        solve_distance(constraints[order[k]], x, w, inv_h2);
      }
      for (const Volume &vol : volumes) {
        solve_volume(vol, x, w, inv_h2, grad);
      }
      for (int k = 0; contacts && k < s.contact_iterations; k++) {
        solve_contacts(x, prev, w, radius, s, ring_offsets, ring, grid);
      }
      if (!colliders.is_empty()) {
        threading::parallel_for(IndexRange(n), 256, [&](const IndexRange range) {
          for (const int64_t i : range) {
            if (w[i] > 0.0f) {
              solve_collisions(i, x, prev, colliders, s, skin[i], t);
            }
          }
        });
      }
      threading::parallel_for(IndexRange(n), 4096, [&](const IndexRange range) {
        for (const int64_t i : range) {
          v[i] = w[i] > 0.0f ? (x[i] - prev[i]) * (keep / h) : float3(0.0f);
        }
      });
    }
    report.steps = step + 1;
    if (on_step && !on_step(step + 1)) {
      break;
    }
  }

  /* Report. */
  if (s.steps == 0) {
    colliders_for_step(colliders, 0, 1, s.substeps);
  }
  double strain_sum = 0.0;
  int64_t edges = 0;
  for (const Distance &d : constraints) {
    const float len = math::distance(x[d.a], x[d.b]);
    if (d.kind == Kind::Edge && d.rest > 1e-12f) {
      const float strain = std::abs(len / d.rest - 1.0f);
      report.max_edge_strain = std::max(report.max_edge_strain, strain);
      strain_sum += strain;
      edges++;
    }
    else if (d.kind == Kind::Attach) {
      report.max_attach_gap = std::max(report.max_attach_gap, len - d.rest);
    }
  }
  report.mean_edge_strain = edges ? float(strain_sum / double(edges)) : 0.0f;
  for (const Volume &vol : volumes) {
    report.volumes.append(measure_volume(vol, x));
  }
  if (!colliders.is_empty()) {
    Array<float> dist(n);
    threading::parallel_for(IndexRange(n), 256, [&](const IndexRange range) {
      for (const int64_t i : range) {
        dist[i] = signed_collider_distance(x[i], colliders);
      }
    });
    for (const int64_t i : IndexRange(n)) {
      report.min_collider_distance = std::min(report.min_collider_distance, dist[i]);
      report.penetrations += dist[i] < -1e-5f;
    }
  }
  return report;
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Python
 * \{ */

/** An optional buffer argument (None or absent gives an empty buffer). */
static bool optional_buf(
    PyObject *obj, PyBuf &buf, const char kind, const char *name, const bool writable = false)
{
  if (obj == nullptr || obj == Py_None) {
    return true;
  }
  return buf.acquire(obj, kind, -1, name, writable);
}

static bool check_indices(const Span<int> indices, const int64_t n, const char *name)
{
  for (const int64_t k : indices.index_range()) {
    if (indices[k] < 0 || indices[k] >= n) {
      value_error("%s: index %d (at %lld) is out of range for %lld particles",
                  name,
                  indices[k],
                  (long long)k,
                  (long long)n);
      return false;
    }
  }
  return true;
}

static bool check_finite(const Span<float> values, const char *name)
{
  for (const float value : values) {
    if (!std::isfinite(value)) {
      value_error("%s: every value must be finite, found %g", name, value);
      return false;
    }
  }
  return true;
}

static bool check_non_negative(const Span<float> values, const char *name)
{
  for (const float value : values) {
    if (!(value >= 0.0f) || !std::isfinite(value)) {
      value_error("%s: every value must be finite and not negative, found %g", name, value);
      return false;
    }
  }
  return true;
}

/**
 * Appends one kind of two-particle constraint from a pair buffer, its rest lengths (or the
 * current distances when \a rest is empty) and its compliance (one value, or one per pair).
 */
static bool add_pairs(const PyBuf &pairs_buf,
                      const PyBuf &rest_buf,
                      const Span<float> compliance,
                      const Kind kind,
                      const char *name,
                      const Span<float3> x,
                      Vector<Distance> &r_constraints)
{
  const Span<int> pairs = pairs_buf.span<int>();
  if (pairs.size() % 2 != 0) {
    value_error("%s: expected index pairs, got %lld values", name, (long long)pairs.size());
    return false;
  }
  const int64_t count = pairs.size() / 2;
  if (!check_indices(pairs, x.size(), name)) {
    return false;
  }
  const Span<float> rest = rest_buf.span<float>();
  if (!rest.is_empty() && rest.size() != count) {
    value_error("%s rest lengths: expected %lld values, got %lld",
                name,
                (long long)count,
                (long long)rest.size());
    return false;
  }
  if (!check_non_negative(rest, name)) {
    return false;
  }
  if (compliance.size() != 1 && compliance.size() != count) {
    value_error("%s compliance: expected 1 or %lld values, got %lld",
                name,
                (long long)count,
                (long long)compliance.size());
    return false;
  }
  for (const int64_t k : IndexRange(count)) {
    const int a = pairs[2 * k], b = pairs[2 * k + 1];
    if (a == b) {
      value_error("%s: pair %lld joins particle %d to itself", name, (long long)k, a);
      return false;
    }
    Distance d;
    d.a = a;
    d.b = b;
    d.rest = rest.is_empty() ? math::distance(x[a], x[b]) : rest[k];
    d.compliance = compliance.size() == 1 ? compliance[0] : compliance[k];
    d.kind = kind;
    r_constraints.append(d);
  }
  return true;
}

/** A collider: `(positions, tris)` or `(positions, tris, end_positions)`. */
static bool collider_from_py(PyObject *item, const int64_t index, Collider &r_collider)
{
  if (!PyTuple_Check(item) || (PyTuple_GET_SIZE(item) != 2 && PyTuple_GET_SIZE(item) != 3)) {
    PyErr_Format(PyExc_TypeError,
                 "colliders[%lld]: expected a tuple (positions, tris[, end_positions])",
                 (long long)index);
    return false;
  }
  PyBuf pos, tris, end;
  if (!pos.acquire(PyTuple_GET_ITEM(item, 0), 'f', -1, "collider positions") ||
      !tris.acquire(PyTuple_GET_ITEM(item, 1), 'i', -1, "collider tris"))
  {
    return false;
  }
  if (PyTuple_GET_SIZE(item) == 3 && PyTuple_GET_ITEM(item, 2) != Py_None &&
      !end.acquire(PyTuple_GET_ITEM(item, 2), 'f', -1, "collider end_positions"))
  {
    return false;
  }
  if (pos.size() % 3 != 0 || tris.size() % 3 != 0) {
    value_error("colliders[%lld]: positions and tris must hold whole triples", (long long)index);
    return false;
  }
  if (!check_finite(pos.span<float>(), "collider positions") ||
      !check_finite(end.span<float>(), "collider end_positions"))
  {
    return false;
  }
  const int64_t verts = pos.size() / 3;
  if (end.size() != 0 && end.size() != pos.size()) {
    value_error("colliders[%lld]: end_positions must match positions (%lld values, got %lld)",
                (long long)index,
                (long long)pos.size(),
                (long long)end.size());
    return false;
  }
  const Span<int> tri_span = tris.span<int>();
  for (const int t : tri_span) {
    if (t < 0 || t >= verts) {
      value_error("colliders[%lld]: triangle index %d out of range for %lld vertices",
                  (long long)index,
                  t,
                  (long long)verts);
      return false;
    }
  }
  const Span<float3> pos_span(reinterpret_cast<const float3 *>(pos.span<float>().data()), verts);
  r_collider.start = Array<float3>(pos_span);
  r_collider.from = Array<float3>(verts);
  r_collider.to = Array<float3>(verts);
  if (end.size() != 0) {
    r_collider.end = Array<float3>(
        Span<float3>(reinterpret_cast<const float3 *>(end.span<float>().data()), verts));
  }
  r_collider.tris = Array<int3>(
      Span<int3>(reinterpret_cast<const int3 *>(tri_span.data()), tri_span.size() / 3));
  return true;
}

/** A volume constraint: `(tris, rest_volume, compliance)`. */
static bool volume_from_py(PyObject *item, const int64_t index, const int64_t n, Volume &r_volume)
{
  if (!PyTuple_Check(item) || PyTuple_GET_SIZE(item) != 3) {
    PyErr_Format(PyExc_TypeError,
                 "volumes[%lld]: expected a tuple (tris, rest_volume, compliance)",
                 (long long)index);
    return false;
  }
  PyBuf tris;
  if (!tris.acquire(PyTuple_GET_ITEM(item, 0), 'i', -1, "volume tris")) {
    return false;
  }
  const double rest = PyFloat_AsDouble(PyTuple_GET_ITEM(item, 1));
  const double compliance = PyFloat_AsDouble(PyTuple_GET_ITEM(item, 2));
  if (PyErr_Occurred()) {
    return false;
  }
  if (!std::isfinite(rest) || !(compliance >= 0.0) || !std::isfinite(compliance)) {
    value_error(
        "volumes[%lld]: the rest volume must be finite and the compliance finite and "
        "not negative (got %g, %g)",
        (long long)index,
        rest,
        compliance);
    return false;
  }
  const Span<int> tri_span = tris.span<int>();
  if (tri_span.is_empty() || tri_span.size() % 3 != 0) {
    value_error("volumes[%lld]: tris must hold one or more whole triples", (long long)index);
    return false;
  }
  if (!check_indices(tri_span, n, "volume tris")) {
    return false;
  }
  r_volume.tris = Array<int3>(
      Span<int3>(reinterpret_cast<const int3 *>(tri_span.data()), tri_span.size() / 3));
  Vector<int> verts(tri_span);
  std::sort(verts.begin(), verts.end());
  verts.resize(std::unique(verts.begin(), verts.end()) - verts.begin());
  r_volume.verts = Array<int>(verts.as_span());
  r_volume.rest = float(rest);
  r_volume.compliance = float(compliance);
  return true;
}

PyDoc_STRVAR(
    /* Wrap. */
    py_xpbd_solve_doc,
    ".. function:: xpbd_solve(positions, inv_mass, *, edges=None, edge_rest=None, "
    "edge_compliance=None, bends=None, bend_rest=None, bend_compliance=0.0, attach=None, "
    "attach_rest=None, attach_compliance=0.0, attach_ramp=0, pins=None, pin_targets=None, "
    "colliders=(), thickness=0.005, friction=0.3, self_radius=0.0, gravity=(0, 0, -9.81), "
    "dt=1/60, substeps=10, steps=60, damping=0.01, velocities=None, radius=None, "
    "contact_friction=0.0, volumes=(), frames_out=None, contact_iterations=1)\n"
    "\n"
    "   Steps a particle system with small-step XPBD: ``steps`` steps of ``dt`` seconds, each\n"
    "   ``substeps`` substeps of one constraint iteration. ``positions`` is updated in place.\n"
    "\n"
    "   Distances are in the positions' units (metres for `agent`); compliance is the inverse\n"
    "   stiffness in those units per newton (0 is rigid).\n"
    "\n"
    "   :arg positions: Writable float32 buffer, 3 per particle, world space.\n"
    "   :arg inv_mass: float32 per particle: 1 / mass, 0 for a particle that does not move.\n"
    "   :arg edges: int32 pairs: stretch constraints.\n"
    "   :arg edge_rest: float32 per edge (default: the current lengths).\n"
    "   :arg edge_compliance: float32, one value or one per edge (default 0).\n"
    "   :arg bends: int32 pairs, usually the two wing vertices of each interior edge: bending\n"
    "      constraints.\n"
    "   :arg bend_rest: float32 per bend (default: the current lengths).\n"
    "   :arg bend_compliance: One value, or float32 with one per bend (default 0).\n"
    "   :arg attach: int32 pairs pulled to ``attach_rest`` (default 0): seams being sewn.\n"
    "   :arg attach_ramp: Steps over which an attachment's rest length shrinks from its "
    "starting\n"
    "      length to its target (0: at once).\n"
    "   :arg pins: int32 particles held still (their inverse mass becomes 0).\n"
    "   :arg pin_targets: float32, 3 per pin: where pins are moved before the run.\n"
    "   :arg colliders: Sequence of ``(positions, tris)`` or ``(positions, tris, "
    "end_positions)``:\n"
    "      float32 vertex positions in world space, int32 triangles wound outwards, and for a\n"
    "      moving collider its positions at the last step (linear in between).\n"
    "   :arg thickness: How far particles are kept outside colliders: one value, or float32 "
    "with one\n"
    "      per particle.\n"
    "   :arg friction: Coulomb friction against colliders (0 slides freely).\n"
    "   :arg self_radius: Particles closer than twice this are pushed apart (0: off). "
    "Particles\n"
    "      within two constraint hops of each other are not tested.\n"
    "   :arg radius: float32 per particle, instead of ``self_radius``: particles closer than "
    "the\n"
    "      sum of their radii are pushed apart (those of radius 0 take no part).\n"
    "   :arg contact_friction: Coulomb friction between touching particles.\n"
    "   :arg contact_iterations: Times contacts are solved each substep: more keeps deep piles "
    "from\n"
    "      sinking into each other.\n"
    "   :arg volumes: Sequence of ``(tris, rest_volume, compliance)``: int32 triangles of a "
    "closed\n"
    "      mesh, wound outwards, whose enclosed volume is held at ``rest_volume``.\n"
    "   :arg frames_out: Called as ``frames_out(steps_done, positions)`` after every step, "
    "with\n"
    "      ``positions`` already updated; an exception it raises stops the run and is "
    "raised.\n"
    "   :arg damping: Velocity lost per second, as a share.\n"
    "   :arg velocities: Writable float32 buffer, 3 per particle: the starting velocities, "
    "and\n"
    "      the final ones on return (default: start at rest).\n"
    "   :return: ``steps`` (run), ``seconds``, ``colors`` (parallel constraint groups),\n"
    "      ``max_edge_strain`` and ``mean_edge_strain`` (abs(length / rest - 1) over the "
    "edges),\n"
    "      ``max_attach_gap`` (largest attachment length over its target),\n"
    "      ``min_collider_distance`` (signed: negative inside a collider) and "
    "``penetrations``\n"
    "      (particles inside a collider) and ``volumes`` (each volume constraint's final "
    "volume).\n"
    "   :rtype: dict\n");
static PyObject *py_xpbd_solve(PyObject * /*self*/, PyObject *args, PyObject *kw)
{
  PyObject *py_positions = nullptr, *py_inv_mass = nullptr;
  PyObject *py_edges = nullptr, *py_edge_rest = nullptr, *py_edge_compliance = nullptr;
  PyObject *py_bends = nullptr, *py_bend_rest = nullptr, *py_bend_compliance = nullptr;
  PyObject *py_attach = nullptr, *py_attach_rest = nullptr;
  PyObject *py_pins = nullptr, *py_pin_targets = nullptr, *py_colliders = nullptr;
  PyObject *py_gravity = nullptr, *py_velocities = nullptr;
  PyObject *py_radius = nullptr, *py_volumes = nullptr, *py_frames_out = nullptr;
  double contact_friction = 0.0;
  double attach_compliance = 0.0;
  int attach_ramp = 0;
  PyObject *py_thickness = nullptr;
  double friction = 0.3, self_radius = 0.0;
  int contact_iterations = 1;
  double dt = 1.0 / 60.0, damping = 0.01;
  int substeps = 10, steps = 60;
  static const char *kwlist[] = {"positions",
                                 "inv_mass",
                                 "edges",
                                 "edge_rest",
                                 "edge_compliance",
                                 "bends",
                                 "bend_rest",
                                 "bend_compliance",
                                 "attach",
                                 "attach_rest",
                                 "attach_compliance",
                                 "attach_ramp",
                                 "pins",
                                 "pin_targets",
                                 "colliders",
                                 "thickness",
                                 "friction",
                                 "self_radius",
                                 "gravity",
                                 "dt",
                                 "substeps",
                                 "steps",
                                 "damping",
                                 "velocities",
                                 "radius",
                                 "contact_friction",
                                 "volumes",
                                 "frames_out",
                                 "contact_iterations",
                                 nullptr};
  if (!PyArg_ParseTupleAndKeywords(args,
                                   kw,
                                   "OO|$OOOOOOOOdiOOOOddOdiidOOdOOi:xpbd_solve",
                                   const_cast<char **>(kwlist),
                                   &py_positions,
                                   &py_inv_mass,
                                   &py_edges,
                                   &py_edge_rest,
                                   &py_edge_compliance,
                                   &py_bends,
                                   &py_bend_rest,
                                   &py_bend_compliance,
                                   &py_attach,
                                   &py_attach_rest,
                                   &attach_compliance,
                                   &attach_ramp,
                                   &py_pins,
                                   &py_pin_targets,
                                   &py_colliders,
                                   &py_thickness,
                                   &friction,
                                   &self_radius,
                                   &py_gravity,
                                   &dt,
                                   &substeps,
                                   &steps,
                                   &damping,
                                   &py_velocities,
                                   &py_radius,
                                   &contact_friction,
                                   &py_volumes,
                                   &py_frames_out,
                                   &contact_iterations))
  {
    return nullptr;
  }

  PyBuf positions_buf, inv_mass_buf;
  if (!positions_buf.acquire(py_positions, 'f', 3, "positions", true) ||
      !inv_mass_buf.acquire(py_inv_mass, 'f', 1, "inv_mass"))
  {
    return nullptr;
  }
  if (positions_buf.size() % 3 != 0) {
    return value_error("positions: expected 3 values per particle, got %lld",
                       (long long)positions_buf.size());
  }
  const int64_t n = positions_buf.size() / 3;
  if (n > MAX_PARTICLES) {
    return value_error("at most %lld particles, not %lld", (long long)MAX_PARTICLES, (long long)n);
  }
  if (inv_mass_buf.size() != n) {
    return value_error("inv_mass: expected %lld values (one per particle), got %lld",
                       (long long)n,
                       (long long)inv_mass_buf.size());
  }
  if (!check_non_negative(inv_mass_buf.span<float>(), "inv_mass")) {
    return nullptr;
  }
  MutableSpan<float3> x(reinterpret_cast<float3 *>(positions_buf.mutable_span<float>().data()), n);
  for (const float3 &co : x) {
    if (!std::isfinite(co.x) || !std::isfinite(co.y) || !std::isfinite(co.z)) {
      return value_error("positions: every value must be finite");
    }
  }

  if (substeps < 1 || substeps > MAX_SUBSTEPS) {
    return value_error("substeps must be between 1 and %d, not %d", MAX_SUBSTEPS, substeps);
  }
  if (steps < 0) {
    return value_error("steps must not be negative, not %d", steps);
  }
  /* Checked as the solver will hold them (float): 1e-50 is positive but its float is not. */
  if (!(float(dt) > 0.0f) || !std::isfinite(float(dt))) {
    return value_error("dt must be positive and finite, not %g", dt);
  }
  for (const auto &[value, name] : {std::pair{attach_compliance, "attach_compliance"},
                                    std::pair{friction, "friction"},
                                    std::pair{self_radius, "self_radius"},
                                    std::pair{contact_friction, "contact_friction"},
                                    std::pair{damping, "damping"}})
  {
    if (!(value >= 0.0) || !std::isfinite(float(value))) {
      return value_error("%s must be finite and not negative, not %g", name, value);
    }
  }
  if (attach_ramp < 0) {
    return value_error("attach_ramp must not be negative, not %d", attach_ramp);
  }
  if (contact_iterations < 1 || contact_iterations > MAX_CONTACT_ITERATIONS) {
    return value_error("contact_iterations must be between 1 and %d, not %d",
                       MAX_CONTACT_ITERATIONS,
                       contact_iterations);
  }
  if (py_frames_out == Py_None) {
    py_frames_out = nullptr;
  }
  if (py_frames_out != nullptr && !PyCallable_Check(py_frames_out)) {
    PyErr_SetString(PyExc_TypeError, "frames_out must be callable");
    return nullptr;
  }

  PyBuf edges_buf, edge_rest_buf, edge_comp_buf, bends_buf, bend_rest_buf, bend_comp_buf;
  PyBuf attach_buf, attach_rest_buf, pins_buf, pin_targets_buf, velocities_buf, radius_buf;
  if (!optional_buf(py_radius, radius_buf, 'f', "radius") ||
      !optional_buf(py_edges, edges_buf, 'i', "edges") ||
      !optional_buf(py_edge_rest, edge_rest_buf, 'f', "edge_rest") ||
      !optional_buf(py_edge_compliance, edge_comp_buf, 'f', "edge_compliance") ||
      !optional_buf(py_bends, bends_buf, 'i', "bends") ||
      !optional_buf(py_bend_rest, bend_rest_buf, 'f', "bend_rest") ||
      !optional_buf(py_attach, attach_buf, 'i', "attach") ||
      !optional_buf(py_attach_rest, attach_rest_buf, 'f', "attach_rest") ||
      !optional_buf(py_pins, pins_buf, 'i', "pins") ||
      !optional_buf(py_pin_targets, pin_targets_buf, 'f', "pin_targets") ||
      !optional_buf(py_velocities, velocities_buf, 'f', "velocities", true))
  {
    return nullptr;
  }
  if (!check_non_negative(edge_comp_buf.span<float>(), "edge_compliance")) {
    return nullptr;
  }
  /* bend_compliance: one number, or a buffer of one per bend. */
  float bend_c = 0.0f;
  if (py_bend_compliance != nullptr && py_bend_compliance != Py_None) {
    if (PyFloat_Check(py_bend_compliance) || PyLong_Check(py_bend_compliance)) {
      bend_c = float(PyFloat_AsDouble(py_bend_compliance));
      if (PyErr_Occurred()) {
        return nullptr;
      }
    }
    else if (!bend_comp_buf.acquire(py_bend_compliance, 'f', -1, "bend_compliance")) {
      return nullptr;
    }
  }
  if (!check_non_negative(bend_comp_buf.size() ? bend_comp_buf.span<float>() :
                                                 Span<float>(&bend_c, 1),
                          "bend_compliance"))
  {
    return nullptr;
  }

  float3 gravity(0.0f, 0.0f, -9.81f);
  if (py_gravity != nullptr && py_gravity != Py_None &&
      !float3_from_py(py_gravity, "gravity", gravity))
  {
    return nullptr;
  }
  if (!check_finite(Span<float>(&gravity.x, 3), "gravity")) {
    return nullptr;
  }

  Vector<Distance> constraints;
  const float zero = 0.0f;
  const Span<float> edge_compliance = edge_comp_buf.size() ? edge_comp_buf.span<float>() :
                                                             Span<float>(&zero, 1);
  const float attach_c = float(attach_compliance);
  const Span<float> bend_compliance = bend_comp_buf.size() ? bend_comp_buf.span<float>() :
                                                             Span<float>(&bend_c, 1);
  if (!add_pairs(edges_buf, edge_rest_buf, edge_compliance, Kind::Edge, "edges", x, constraints) ||
      !add_pairs(bends_buf, bend_rest_buf, bend_compliance, Kind::Bend, "bends", x, constraints))
  {
    return nullptr;
  }
  /* Attachments: their rest is where they end up; they start at their current length. */
  const int64_t attach_first = constraints.size();
  {
    PyBuf no_rest;
    if (!add_pairs(attach_buf,
                   no_rest,
                   Span<float>(&attach_c, 1),
                   Kind::Attach,
                   "attach",
                   x,
                   constraints))
    {
      return nullptr;
    }
  }
  const int64_t attach_count = constraints.size() - attach_first;
  const Span<float> attach_rest = attach_rest_buf.span<float>();
  if (!attach_rest.is_empty() && attach_rest.size() != attach_count) {
    return value_error("attach_rest: expected %lld values (one per pair), got %lld",
                       (long long)attach_count,
                       (long long)attach_rest.size());
  }
  if (!check_non_negative(attach_rest, "attach_rest")) {
    return nullptr;
  }
  Array<float> attach_target(constraints.size(), 0.0f);
  for (const int64_t k : IndexRange(attach_count)) {
    attach_target[attach_first + k] = attach_rest.is_empty() ? 0.0f : attach_rest[k];
  }

  const bool radius_given = py_radius != nullptr && py_radius != Py_None;
  if (radius_given) {
    if (self_radius > 0.0) {
      return value_error("give radius or self_radius, not both");
    }
    if (radius_buf.size() != n) {
      return value_error("radius: expected %lld values (one per particle), got %lld",
                         (long long)n,
                         (long long)radius_buf.size());
    }
    if (!check_non_negative(radius_buf.span<float>(), "radius")) {
      return nullptr;
    }
  }
  const Array<float> radius = radius_given ? Array<float>(radius_buf.span<float>()) :
                                             Array<float>(n, float(self_radius));

  /* thickness: one number, or a buffer of one per particle. */
  Array<float> skin(n, 0.005f);
  if (py_thickness != nullptr && py_thickness != Py_None) {
    if (PyFloat_Check(py_thickness) || PyLong_Check(py_thickness)) {
      const double value = PyFloat_AsDouble(py_thickness);
      if (PyErr_Occurred()) {
        return nullptr;
      }
      if (!(value >= 0.0) || !std::isfinite(value)) {
        return value_error("thickness must be finite and not negative, not %g", value);
      }
      skin.fill(float(value));
    }
    else {
      PyBuf thickness_buf;
      if (!thickness_buf.acquire(py_thickness, 'f', -1, "thickness")) {
        return nullptr;
      }
      if (thickness_buf.size() != n) {
        return value_error(
            "thickness: expected one number or %lld values (one per particle), "
            "got %lld",
            (long long)n,
            (long long)thickness_buf.size());
      }
      if (!check_non_negative(thickness_buf.span<float>(), "thickness")) {
        return nullptr;
      }
      skin = Array<float>(thickness_buf.span<float>());
    }
  }
  const float max_radius = radius.is_empty() ? 0.0f :
                                               *std::max_element(radius.begin(), radius.end());

  Vector<Volume> volumes;
  int64_t volume_tris = 0;
  if (py_volumes != nullptr && py_volumes != Py_None) {
    PyObject *seq = PySequence_Fast(py_volumes, "volumes must be a sequence");
    if (seq == nullptr) {
      return nullptr;
    }
    const Py_ssize_t count = PySequence_Fast_GET_SIZE(seq);
    volumes.resize(count);
    for (Py_ssize_t k = 0; k < count; k++) {
      if (!volume_from_py(PySequence_Fast_GET_ITEM(seq, k), k, n, volumes[k])) {
        Py_DECREF(seq);
        return nullptr;
      }
      volume_tris += volumes[k].tris.size();
    }
    Py_DECREF(seq);
  }

  Array<float> w(inv_mass_buf.span<float>());
  const Span<int> pins = pins_buf.span<int>();
  if (!check_indices(pins, n, "pins")) {
    return nullptr;
  }
  const Span<float> pin_targets = pin_targets_buf.span<float>();
  if (!pin_targets.is_empty() && pin_targets.size() != pins.size() * 3) {
    return value_error("pin_targets: expected 3 values per pin (%lld), got %lld",
                       (long long)(pins.size() * 3),
                       (long long)pin_targets.size());
  }
  if (!check_finite(pin_targets, "pin_targets")) {
    return nullptr;
  }

  Array<float3> v_local;
  MutableSpan<float3> v;
  if (velocities_buf.size() != 0) {
    if (velocities_buf.size() != 3 * n) {
      return value_error("velocities: expected %lld values (3 per particle), got %lld",
                         (long long)(3 * n),
                         (long long)velocities_buf.size());
    }
    if (!check_finite(velocities_buf.span<float>(), "velocities")) {
      return nullptr;
    }
    v = MutableSpan<float3>(
        reinterpret_cast<float3 *>(velocities_buf.mutable_span<float>().data()), n);
  }
  else {
    v_local = Array<float3>(n, float3(0.0f));
    v = v_local;
  }

  Vector<Collider> colliders;
  if (py_colliders != nullptr && py_colliders != Py_None) {
    PyObject *seq = PySequence_Fast(py_colliders, "colliders must be a sequence");
    if (seq == nullptr) {
      return nullptr;
    }
    const Py_ssize_t count = PySequence_Fast_GET_SIZE(seq);
    colliders.resize(count);
    for (Py_ssize_t k = 0; k < count; k++) {
      if (!collider_from_py(PySequence_Fast_GET_ITEM(seq, k), k, colliders[k])) {
        Py_DECREF(seq);
        return nullptr;
      }
    }
    Py_DECREF(seq);
  }

  const int64_t work = int64_t(steps) * substeps * (n + constraints.size() + volume_tris);
  if (work > MAX_WORK) {
    return value_error("steps * substeps * (particles + constraints) is too large (%lld)",
                       (long long)work);
  }

  /* Everything is valid: only now write to the caller's positions. */
  for (const int64_t k : pins.index_range()) {
    w[pins[k]] = 0.0f;
    if (!pin_targets.is_empty()) {
      x[pins[k]] = float3(pin_targets.slice(3 * k, 3).data());
    }
  }

  Settings settings;
  settings.gravity = gravity;
  settings.dt = float(dt);
  settings.substeps = substeps;
  settings.steps = steps;
  settings.damping = float(damping);
  settings.friction = float(friction);
  settings.max_radius = max_radius;
  settings.contact_friction = float(contact_friction);
  settings.contact_iterations = contact_iterations;
  settings.attach_ramp = attach_ramp;

  Report report;
  bool out_of_memory = false;
  bool callback_failed = false;
  const auto t0 = std::chrono::steady_clock::now();
  PyThreadState *thread_state = PyEval_SaveThread();
  /* Takes the GIL back only for the callback. */
  auto call_frames_out = [&](const int64_t done) -> bool {
    PyEval_RestoreThread(thread_state);
    PyObject *result = PyObject_CallFunction(py_frames_out, "LO", (long long)done, py_positions);
    Py_XDECREF(result);
    callback_failed = result == nullptr;
    thread_state = PyEval_SaveThread();
    return !callback_failed;
  };
  /* An exception must not cross back into Python without the GIL. */
  try {
    report = solve(x,
                   v,
                   w,
                   radius,
                   skin,
                   constraints,
                   attach_target,
                   volumes,
                   colliders,
                   settings,
                   py_frames_out ? FunctionRef<bool(int64_t)>(call_frames_out) : nullptr);
  }
  catch (const std::bad_alloc &) {
    out_of_memory = true;
  }
  PyEval_RestoreThread(thread_state);
  if (callback_failed) {
    return nullptr;
  }
  if (out_of_memory) {
    return PyErr_NoMemory();
  }
  const double seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

  PyObject *volume_list = PyList_New(Py_ssize_t(report.volumes.size()));
  if (volume_list == nullptr) {
    return nullptr;
  }
  for (const int64_t k : report.volumes.index_range()) {
    PyObject *value = PyFloat_FromDouble(double(report.volumes[k]));
    if (value == nullptr) {
      Py_DECREF(volume_list);
      return nullptr;
    }
    PyList_SET_ITEM(volume_list, Py_ssize_t(k), value);
  }
  return Py_BuildValue("{s:L,s:d,s:i,s:d,s:d,s:d,s:d,s:L,s:N}",
                       "steps",
                       (long long)report.steps,
                       "seconds",
                       seconds,
                       "colors",
                       report.colors,
                       "max_edge_strain",
                       double(report.max_edge_strain),
                       "mean_edge_strain",
                       double(report.mean_edge_strain),
                       "max_attach_gap",
                       double(report.max_attach_gap),
                       "min_collider_distance",
                       double(report.min_collider_distance),
                       "penetrations",
                       (long long)report.penetrations,
                       "volumes",
                       volume_list);
}

#ifdef __GNUC__
#  pragma GCC diagnostic push
#  pragma GCC diagnostic ignored "-Wcast-function-type"
#endif

PyMethodDef xpbd_methods[] = {
    {"xpbd_solve", (PyCFunction)py_xpbd_solve, METH_VARARGS | METH_KEYWORDS, py_xpbd_solve_doc},
    {nullptr, nullptr, 0, nullptr},
};

#ifdef __GNUC__
#  pragma GCC diagnostic pop
#endif

/** \} */

}  // namespace blender::agent
