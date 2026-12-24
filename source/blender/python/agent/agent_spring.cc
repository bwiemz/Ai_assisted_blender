/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup pyagent
 *
 * The VRM spring-bone algorithm for `agent.rig.simulate_springs`. The body's motion (each chain's
 * parent bone and the colliders, per step) is sampled first; springs never move the body, so the
 * chains are independent of each other and each one runs through all its steps on one thread.
 */

#include <algorithm>
#include <cmath>
#include <cstdint>

#include "BLI_array.hh"
#include "BLI_index_range.hh"
#include "BLI_math_matrix.hh"
#include "BLI_math_quaternion.hh"
#include "BLI_math_vector.hh"
#include "BLI_offset_indices.hh"
#include "BLI_span.hh"
#include "BLI_task.hh"

#include "agent_py_module.hh"
#include "agent_py_util.hh"

namespace blender::agent {

using double_quat = math::QuaternionBase<double>;

struct SpringCapsule {
  double3 head;
  double3 tail;
  double radius;
};

struct SpringSettings {
  double stiffness;
  double drag;
  double hit_radius;
  /** Gravity's direction in armature space times its power. */
  double3 gravity;
};

struct SpringInput {
  int frames;
  double dt;
  double3 external;
  /** `frames * chains`: the matrix of the bone each chain hangs from, in armature space. */
  Span<double4x4> parents;
  /** `frames * colliders`. */
  Span<SpringCapsule> colliders;
  OffsetIndices<int> chains;
  Span<SpringSettings> settings;
  /** Per joint: its rest matrix in its parent's rest space. */
  Span<double4x4> relative;
  /** Per joint: the direction of its tail in its own rest space, and its length. */
  Span<double3> axes;
  Span<double> lengths;
};

struct SpringReport {
  double penetration = 0.0;
  double angle = 0.0;
};

static double3 closest_on_segment(const double3 &p, const double3 &a, const double3 &b)
{
  const double3 axis = b - a;
  const double length_sq = math::length_squared(axis);
  const double t = length_sq < 1e-18 ? 0.0 :
                                       std::clamp(math::dot(p - a, axis) / length_sq, 0.0, 1.0);
  return a + axis * t;
}

static double3 direction_or(const double3 &v, const double3 &fallback)
{
  const double length = math::length(v);
  return length > 1e-12 ? v / length : fallback;
}

/**
 * The point nearest \a tail that is \a length from \a head and \a reach from \a center (on the
 * circle where the two spheres cut), or, if they do not cut, the tail pushed straight out of the
 * second and put back at its length.
 */
static double3 out_of_sphere(const double3 &head,
                             const double length,
                             const double3 &tail,
                             const double3 &center,
                             const double reach,
                             const double3 &fallback)
{
  const double3 axis = center - head;
  const double distance = math::length(axis);
  if (distance < 1e-12 || distance >= length + reach || distance <= std::abs(length - reach)) {
    const double3 pushed = center + direction_or(tail - center, fallback) * reach;
    return head + direction_or(pushed - head, fallback) * length;
  }
  const double3 u = axis / distance;
  const double along = (distance * distance + length * length - reach * reach) / (2.0 * distance);
  const double radius = std::sqrt(std::max(length * length - along * along, 0.0));
  double3 side = (tail - head) - u * math::dot(tail - head, u);
  if (math::length(side) < 1e-12) {
    side = fallback - u * math::dot(fallback, u);
  }
  if (math::length(side) < 1e-12) {
    side = math::cross(u, std::abs(u.x) < 0.9 ? double3(1, 0, 0) : double3(0, 1, 0));
  }
  return head + u * along + math::normalize(side) * radius;
}

/** Keep the bone's length and its tail out of the colliders. */
static double3 constrain(const double3 &head,
                         const double3 &tail_free,
                         const double length,
                         const double3 &rest_dir,
                         const double hit_radius,
                         const Span<SpringCapsule> colliders)
{
  double3 tail = head + direction_or(tail_free - head, rest_dir) * length;
  /* A capsule's closest point moves as the tail does: a few rounds settle it. */
  for ([[maybe_unused]] const int round : IndexRange(4)) {
    bool moved = false;
    for (const SpringCapsule &capsule : colliders) {
      const double3 closest = closest_on_segment(tail, capsule.head, capsule.tail);
      const double reach = capsule.radius + hit_radius;
      if (math::distance(tail, closest) < reach - 1e-9) {
        tail = out_of_sphere(head, length, tail, closest, reach, rest_dir);
        moved = true;
      }
    }
    if (!moved) {
      break;
    }
  }
  return tail;
}

/** The shortest rotation that turns unit vector \a from onto unit vector \a to. */
static double_quat rotation_between(const double3 &from, const double3 &to)
{
  const double w = 1.0 + math::dot(from, to);
  if (w < 1e-12) {
    /* Opposite: half a turn about any axis across them. */
    const double3 axis = math::normalize(
        math::cross(from, std::abs(from.x) < 0.9 ? double3(1, 0, 0) : double3(0, 1, 0)));
    return double_quat(0.0, axis.x, axis.y, axis.z);
  }
  const double3 v = math::cross(from, to);
  return math::normalize(double_quat(w, v.x, v.y, v.z));
}

static double_quat rotation_of(const double4x4 &matrix)
{
  return math::normalize(math::to_quaternion(math::normalize(double3x3(matrix))));
}

static SpringReport simulate_chain(const SpringInput &in,
                                   const int chain,
                                   MutableSpan<double4> r_rotations,
                                   double3 &r_tip)
{
  const IndexRange joints = in.chains[chain];
  const SpringSettings &settings = in.settings[chain];
  const int64_t chains_num = in.chains.size();
  const int64_t colliders_num = in.colliders.size() / in.frames;
  const int64_t joints_num = in.axes.size();
  const double3 push = settings.gravity * in.dt + in.external;

  SpringReport report;
  Array<double3> current(joints.size());
  Array<double3> previous(joints.size());
  for (const int64_t frame_i : IndexRange(in.frames)) {
    const Span<SpringCapsule> colliders = in.colliders.slice(frame_i * colliders_num,
                                                             colliders_num);
    double4x4 frame = in.parents[frame_i * chains_num + chain] * in.relative[joints.first()];
    for (const int64_t i : joints.index_range()) {
      const int64_t joint = joints[i];
      const double length = in.lengths[joint];
      const double3 head = frame.location();
      const double_quat rest_rotation = rotation_of(frame);
      const double3 rest_dir = math::transform_point(rest_rotation, in.axes[joint]);
      if (frame_i == 0) {
        current[i] = previous[i] = head + rest_dir * length;
      }
      const double3 inertia = (current[i] - previous[i]) * (1.0 - settings.drag);
      const double3 tail = constrain(head,
                                     current[i] + inertia +
                                         rest_dir * (settings.stiffness * in.dt) + push,
                                     length,
                                     rest_dir,
                                     settings.hit_radius,
                                     colliders);
      for (const SpringCapsule &capsule : colliders) {
        const double3 closest = closest_on_segment(tail, capsule.head, capsule.tail);
        report.penetration = std::max(report.penetration,
                                      capsule.radius + settings.hit_radius -
                                          math::distance(tail, closest));
      }
      previous[i] = current[i];
      current[i] = tail;

      const double3 direction = (tail - head) / length;
      const double_quat turn = rotation_between(rest_dir, direction);
      /* `atan2` rather than `acos` of the dot product, which loses small angles to rounding. */
      report.angle = std::max(report.angle,
                              std::atan2(math::length(math::cross(rest_dir, direction)),
                                         math::dot(rest_dir, direction)));
      const double_quat posed_rotation = turn * rest_rotation;
      const double_quat local = math::conjugate(rest_rotation) * posed_rotation;
      r_rotations[frame_i * joints_num + joint] = double4(local.w, local.x, local.y, local.z);
      if (i + 1 < joints.size()) {
        const double4x4 posed = math::from_loc_rot<double4x4>(head, posed_rotation);
        frame = posed * in.relative[joint + 1];
      }
    }
  }
  r_tip = current.last();
  return report;
}

/** Matrices given as 16 values each in row-major order (`numpy.array(matrix)`). */
static Array<double4x4> read_matrices(const Span<double> values)
{
  Array<double4x4> result(values.size() / 16);
  threading::parallel_for(result.index_range(), 1024, [&](const IndexRange range) {
    for (const int64_t i : range) {
      for (const int row : IndexRange(4)) {
        for (const int col : IndexRange(4)) {
          result[i][col][row] = values[i * 16 + row * 4 + col];
        }
      }
    }
  });
  return result;
}

PyDoc_STRVAR(
    /* Wrap. */
    py_spring_simulate_doc,
    ".. function:: spring_simulate(parents, colliders, chain_sizes, settings, relative, axes, "
    "lengths, external, *, frames, dt)\n"
    "\n"
    "   Run spring-bone chains through ``frames`` steps with the VRM spring-bone algorithm, in\n"
    "   armature space. All buffers but ``chain_sizes`` are float64; matrices are 16 values,\n"
    "   row by row.\n"
    "\n"
    "   :arg parents: ``frames * chains`` matrices: the bone each chain hangs from, per step.\n"
    "   :arg colliders: ``frames * colliders * 7`` values: each capsule's head, tail and radius.\n"
    "   :arg chain_sizes: int32, the number of simulated joints of each chain (at least 1).\n"
    "   :arg settings: ``chains * 6`` values: stiffness, drag, hit radius, gravity (3).\n"
    "   :arg relative: One matrix per joint: its rest matrix in its parent's rest space.\n"
    "   :arg axes: 3 values per joint: its tail's direction in its own rest space (unit length).\n"
    "   :arg lengths: Each joint's length (above 0).\n"
    "   :arg external: A displacement added at every step.\n"
    "   :return: ``(rotations, tips, penetration, angle)``: ``frames * joints * 4`` float64\n"
    "      values (w, x, y, z), each joint's rotation from its rest pose in its own space;\n"
    "      ``chains * 3`` values, the last joints' tails after the last step; the deepest any\n"
    "      tail lay in a collider; the largest angle from rest, in radians.\n"
    "   :rtype: tuple[bytes, bytes, float, float]\n");
static PyObject *py_spring_simulate(PyObject * /*self*/, PyObject *args, PyObject *kw)
{
  PyObject *py_parents, *py_colliders, *py_sizes, *py_settings, *py_relative, *py_axes,
      *py_lengths;
  double external[3];
  int frames = 0;
  double dt = 0.0;
  static const char *kwlist[] = {"parents",
                                 "colliders",
                                 "chain_sizes",
                                 "settings",
                                 "relative",
                                 "axes",
                                 "lengths",
                                 "external",
                                 "frames",
                                 "dt",
                                 nullptr};
  if (!PyArg_ParseTupleAndKeywords(args,
                                   kw,
                                   "OOOOOOO(ddd)$id:spring_simulate",
                                   const_cast<char **>(kwlist),
                                   &py_parents,
                                   &py_colliders,
                                   &py_sizes,
                                   &py_settings,
                                   &py_relative,
                                   &py_axes,
                                   &py_lengths,
                                   &external[0],
                                   &external[1],
                                   &external[2],
                                   &frames,
                                   &dt))
  {
    return nullptr;
  }
  PyBuf parents_buf, colliders_buf, sizes_buf, settings_buf, relative_buf, axes_buf, lengths_buf;
  if (!sizes_buf.acquire(py_sizes, 'i', 1, "chain_sizes")) {
    return nullptr;
  }
  if (frames < 1 || !(dt > 0.0) || !std::isfinite(dt)) {
    return value_error("frames must be at least 1 and dt above 0, got %d and %g", frames, dt);
  }
  const Span<int> sizes = sizes_buf.span<int>();
  const int64_t chains_num = sizes.size();
  Array<int> offsets(chains_num + 1);
  int64_t joints_num = 0;
  for (const int64_t i : sizes.index_range()) {
    if (sizes[i] < 1) {
      return value_error("chain %lld has %d joints", (long long)i, sizes[i]);
    }
    offsets[i] = int(joints_num);
    joints_num += sizes[i];
  }
  offsets.last() = int(joints_num);

  if (!parents_buf.acquire(py_parents, 'd', frames * chains_num * 16, "parents") ||
      !colliders_buf.acquire(py_colliders, 'd', -1, "colliders") ||
      !settings_buf.acquire(py_settings, 'd', chains_num * 6, "settings") ||
      !relative_buf.acquire(py_relative, 'd', joints_num * 16, "relative") ||
      !axes_buf.acquire(py_axes, 'd', joints_num * 3, "axes") ||
      !lengths_buf.acquire(py_lengths, 'd', joints_num, "lengths"))
  {
    return nullptr;
  }
  if (colliders_buf.size() % (int64_t(frames) * 7) != 0) {
    return value_error("colliders: expected frames x colliders x 7 values, got %lld",
                       (long long)colliders_buf.size());
  }
  const Span<double> lengths = lengths_buf.span<double>().take_front(joints_num);
  if (std::any_of(lengths.begin(), lengths.end(), [](const double v) { return !(v > 0.0); })) {
    return value_error("lengths must all be above 0");
  }

  Array<double4> rotations(frames * joints_num);
  Array<double3> tips(chains_num);
  Array<SpringReport> reports(chains_num);
  Py_BEGIN_ALLOW_THREADS;
  const Array<double4x4> parents = read_matrices(
      parents_buf.span<double>().take_front(frames * chains_num * 16));
  const Array<double4x4> relative = read_matrices(
      relative_buf.span<double>().take_front(joints_num * 16));
  SpringInput in;
  in.frames = frames;
  in.dt = dt;
  in.external = double3(external);
  in.parents = parents;
  in.colliders = colliders_buf.span<double>().cast<SpringCapsule>();
  in.chains = OffsetIndices<int>(offsets);
  in.settings = settings_buf.span<double>().take_front(chains_num * 6).cast<SpringSettings>();
  in.relative = relative;
  in.axes = axes_buf.span<double>().take_front(joints_num * 3).cast<double3>();
  in.lengths = lengths;
  threading::parallel_for(IndexRange(chains_num), 4, [&](const IndexRange range) {
    for (const int64_t chain : range) {
      reports[chain] = simulate_chain(in, int(chain), rotations, tips[chain]);
    }
  });
  Py_END_ALLOW_THREADS;

  SpringReport worst;
  for (const SpringReport &report : reports) {
    worst.penetration = std::max(worst.penetration, report.penetration);
    worst.angle = std::max(worst.angle, report.angle);
  }
  PyObject *py_rotations = bytes_from(rotations.as_span());
  PyObject *py_tips = bytes_from(tips.as_span());
  if (py_rotations == nullptr || py_tips == nullptr) {
    Py_XDECREF(py_rotations);
    Py_XDECREF(py_tips);
    return nullptr;
  }
  return Py_BuildValue("(NNdd)", py_rotations, py_tips, worst.penetration, worst.angle);
}

#ifdef __GNUC__
#  pragma GCC diagnostic push
#  pragma GCC diagnostic ignored "-Wcast-function-type"
#endif

PyMethodDef spring_methods[] = {
    {"spring_simulate",
     (PyCFunction)py_spring_simulate,
     METH_VARARGS | METH_KEYWORDS,
     py_spring_simulate_doc},
    {nullptr, nullptr, 0, nullptr},
};

#ifdef __GNUC__
#  pragma GCC diagnostic pop
#endif

}  // namespace blender::agent
