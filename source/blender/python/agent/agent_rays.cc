/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup pyagent
 *
 * Ray casts against triangles (see the header). The tree is split where the surface area
 * heuristic says rays do the least work (binned, Wald 2007), the triangle test is the watertight
 * one of `isect_ray_tri_watertight_v3` (Woop, Benthin and Wald 2013), and box tests allow for
 * their rounding (Ize 2013), so no ray slips through a closed surface.
 */

#include <algorithm>
#include <bit>
#include <cfloat>
#include <cmath>
#include <limits>

#include "BLI_math_vector.hh"
#include "BLI_simd.hh"
#include "BLI_task.hh"
#include "BLI_vector.hh"

#include "agent_rays.hh"

namespace blender::agent {

/* -------------------------------------------------------------------- */
/** \name Four floats at once
 * \{ */

#if BLI_HAVE_SSE2

using F4 = __m128;

static F4 splat(const float v)
{
  return _mm_set1_ps(v);
}
static F4 load(const float *v)
{
  return _mm_load_ps(v);
}
static void store(float *r, const F4 v)
{
  _mm_store_ps(r, v);
}
static F4 add(const F4 a, const F4 b)
{
  return _mm_add_ps(a, b);
}
static F4 sub(const F4 a, const F4 b)
{
  return _mm_sub_ps(a, b);
}
static F4 mul(const F4 a, const F4 b)
{
  return _mm_mul_ps(a, b);
}
static F4 div(const F4 a, const F4 b)
{
  return _mm_div_ps(a, b);
}
static F4 min(const F4 a, const F4 b)
{
  return _mm_min_ps(a, b);
}
static F4 max(const F4 a, const F4 b)
{
  return _mm_max_ps(a, b);
}
/** One bit per lane where `a <= b`; 0 for NaN. */
static int less_equal(const F4 a, const F4 b)
{
  return _mm_movemask_ps(_mm_cmple_ps(a, b));
}
static int less(const F4 a, const F4 b)
{
  return _mm_movemask_ps(_mm_cmplt_ps(a, b));
}

#else

struct alignas(16) F4 {
  float v[4];
};

template<typename Fn> static F4 each(const F4 &a, const F4 &b, const Fn &fn)
{
  return {{fn(a.v[0], b.v[0]), fn(a.v[1], b.v[1]), fn(a.v[2], b.v[2]), fn(a.v[3], b.v[3])}};
}
static F4 splat(const float v)
{
  return {{v, v, v, v}};
}
static F4 load(const float *v)
{
  return {{v[0], v[1], v[2], v[3]}};
}
static void store(float *r, const F4 &v)
{
  std::copy_n(v.v, 4, r);
}
static F4 add(const F4 &a, const F4 &b)
{
  return each(a, b, [](const float x, const float y) { return x + y; });
}
static F4 sub(const F4 &a, const F4 &b)
{
  return each(a, b, [](const float x, const float y) { return x - y; });
}
static F4 mul(const F4 &a, const F4 &b)
{
  return each(a, b, [](const float x, const float y) { return x * y; });
}
static F4 div(const F4 &a, const F4 &b)
{
  return each(a, b, [](const float x, const float y) { return x / y; });
}
static F4 min(const F4 &a, const F4 &b)
{
  return each(a, b, [](const float x, const float y) { return x < y ? x : y; });
}
static F4 max(const F4 &a, const F4 &b)
{
  return each(a, b, [](const float x, const float y) { return x > y ? x : y; });
}
static int less_equal(const F4 &a, const F4 &b)
{
  int bits = 0;
  for (int i = 0; i < 4; i++) {
    bits |= int(a.v[i] <= b.v[i]) << i;
  }
  return bits;
}
static int less(const F4 &a, const F4 &b)
{
  int bits = 0;
  for (int i = 0; i < 4; i++) {
    bits |= int(a.v[i] < b.v[i]) << i;
  }
  return bits;
}

#endif

/** \} */

/* -------------------------------------------------------------------- */
/** \name Building
 * \{ */

static constexpr int BINS = 16;
static constexpr int LEAF_SIZE = 4;
/** Below this many levels every split halves the triangles, which bounds the tree's depth. */
static constexpr int FREE_DEPTH = 40;
/** Subtrees of up to this many triangles are built by one thread. */
static constexpr int64_t TASK_SIZE = 8192;
/** Three left behind per level: FREE_DEPTH levels of two splits, then halving 2^31 triangles. */
static constexpr int STACK_SIZE = 3 * (FREE_DEPTH + 32);

struct Box {
  float3 low = float3(FLT_MAX);
  float3 high = float3(-FLT_MAX);

  void add(const Box &other)
  {
    low = math::min(low, other.low);
    high = math::max(high, other.high);
  }
  float half_area() const
  {
    const float3 d = high - low;
    return d.x < 0.0f ? 0.0f : d.x * d.y + d.y * d.z + d.z * d.x;
  }
};

struct Bin {
  Box box;
  int count = 0;
};
struct Bins {
  Bin bins[3][BINS];
};

/** A run of the triangles being sorted, its box, and how deep in the tree it is. */
struct Part {
  IndexRange range;
  Box box;
};

struct Builder {
  /** Per triangle: its box, whose `low + high` is where it is binned. */
  Span<Box> boxes;
  /** The triangles, brought into the leaves' order. */
  MutableSpan<int> order;
  /** The triangles' corners. */
  Span<float3> positions;
  Span<int> corner_verts;
  Span<int3> tris;

  Box bounds_of(const IndexRange range) const
  {
    return threading::parallel_reduce(
        range,
        TASK_SIZE,
        Box(),
        [&](const IndexRange part, Box box) {
          for (const int64_t i : part) {
            box.add(boxes[order[i]]);
          }
          return box;
        },
        [](Box a, const Box &b) {
          a.add(b);
          return a;
        });
  }

  /** Split \a part in two where rays are expected to test the fewest groups of triangles. */
  void split(const Part &part, const bool halve, Part &r_first, Part &r_second) const
  {
    const IndexRange range = part.range;
    int64_t first = 0;
    if (!halve) {
      const Box middles = threading::parallel_reduce(
          range,
          TASK_SIZE,
          Box(),
          [&](const IndexRange sub, Box box) {
            for (const int64_t i : sub) {
              const Box &b = boxes[order[i]];
              const float3 middle = b.low * 0.5f + b.high * 0.5f;
              box.low = math::min(box.low, middle);
              box.high = math::max(box.high, middle);
            }
            return box;
          },
          [](Box a, const Box &b) {
            a.add(b);
            return a;
          });
      const float3 size = middles.high - middles.low;
      float3 scale;
      for (int k = 0; k < 3; k++) {
        const float s = float(BINS) / size[k];
        scale[k] = std::isfinite(s) ? s : 0.0f;
      }
      auto bin_of = [&](const Box &b, const int axis) {
        const float middle = b.low[axis] * 0.5f + b.high[axis] * 0.5f;
        return std::clamp(int((middle - middles.low[axis]) * scale[axis]), 0, BINS - 1);
      };
      const Bins bins = threading::parallel_reduce(
          range,
          TASK_SIZE,
          Bins(),
          [&](const IndexRange sub, Bins found) {
            for (const int64_t i : sub) {
              const Box &b = boxes[order[i]];
              for (int axis = 0; axis < 3; axis++) {
                Bin &bin = found.bins[axis][bin_of(b, axis)];
                bin.box.add(b);
                bin.count++;
              }
            }
            return found;
          },
          [](Bins a, const Bins &b) {
            for (int axis = 0; axis < 3; axis++) {
              for (int i = 0; i < BINS; i++) {
                a.bins[axis][i].box.add(b.bins[axis][i].box);
                a.bins[axis][i].count += b.bins[axis][i].count;
              }
            }
            return a;
          });
      auto cost = [](const Bin &bin) {
        return double(bin.box.half_area()) *
               double((int64_t(bin.count) + LEAF_SIZE - 1) / LEAF_SIZE);
      };
      double best = std::numeric_limits<double>::infinity();
      int best_axis = -1, best_bin = 0;
      for (int axis = 0; axis < 3; axis++) {
        if (scale[axis] == 0.0f) {
          continue;
        }
        double after[BINS];
        Bin right;
        for (int i = BINS - 1; i > 0; i--) {
          right.box.add(bins.bins[axis][i].box);
          right.count += bins.bins[axis][i].count;
          after[i] = right.count ? cost(right) : std::numeric_limits<double>::infinity();
        }
        Bin left;
        for (int i = 1; i < BINS; i++) {
          left.box.add(bins.bins[axis][i - 1].box);
          left.count += bins.bins[axis][i - 1].count;
          const double total = left.count ? cost(left) + after[i] :
                                            std::numeric_limits<double>::infinity();
          if (total < best) {
            best = total;
            best_axis = axis;
            best_bin = i;
          }
        }
      }
      if (best_axis != -1) {
        int *begin = order.data() + range.first();
        first = std::partition(
                    begin,
                    begin + range.size(),
                    [&](const int tri) { return bin_of(boxes[tri], best_axis) < best_bin; }) -
                begin;
      }
    }
    if (first == 0 || first == range.size()) {
      first = range.size() / 2; /* All in one place, or too deep. */
    }
    r_first.range = range.take_front(first);
    r_second.range = range.drop_front(first);
    r_first.box = bounds_of(r_first.range);
    r_second.box = bounds_of(r_second.range);
  }

  /** Split \a part into two to four children. */
  int split_wide(const Part &part, const int depth, Part r_children[4]) const
  {
    r_children[0] = part;
    int count = 1;
    while (count < 4) {
      int widest = -1;
      float area = -1.0f;
      for (int i = 0; i < count; i++) {
        if (r_children[i].range.size() > LEAF_SIZE && r_children[i].box.half_area() > area) {
          area = r_children[i].box.half_area();
          widest = i;
        }
      }
      if (widest == -1) {
        break;
      }
      const Part parent = r_children[widest];
      split(parent, depth >= FREE_DEPTH, r_children[widest], r_children[count]);
      count++;
    }
    return count;
  }

  RayTree::Leaf leaf(const IndexRange range) const
  {
    RayTree::Leaf result;
    std::fill_n(&result.corner[0][0][0], 36, std::numeric_limits<float>::quiet_NaN());
    std::fill_n(result.tri, 4, -1);
    for (const int64_t i : range.index_range()) {
      const int tri = order[range[i]];
      for (int c = 0; c < 3; c++) {
        const float3 &p = positions[corner_verts[tris[tri][c]]];
        for (int axis = 0; axis < 3; axis++) {
          result.corner[c][axis][i] = p[axis];
        }
      }
      result.tri[i] = tri;
    }
    return result;
  }
};

static void set_child(RayTree::Node &node, const int i, const Box &box, const int child)
{
  for (int axis = 0; axis < 3; axis++) {
    node.bounds[0][axis][i] = box.low[axis];
    node.bounds[1][axis][i] = box.high[axis];
  }
  node.child[i] = child;
}

/** A subtree with its own numbering of nodes and leaves. */
struct Subtree {
  Vector<RayTree::Node> nodes;
  Vector<RayTree::Leaf> leaves;
};

/** A subtree left for later, under child \a child of node \a node. */
struct Later {
  int node, child, depth;
  Part part;
};

/** Add \a part's node; children over \a grain triangles are recursed into, others go to \a later
 * (if any). */
static int build_node(
    const Builder &builder, const Part &part, const int depth, Subtree &tree, Vector<Later> *later)
{
  const int index = int(tree.nodes.append_and_get_index({}));
  Part children[4];
  const int count = builder.split_wide(part, depth, children);
  RayTree::Node node;
  for (int i = 0; i < 4; i++) {
    if (i >= count) {
      Box inside_out;
      inside_out.low = float3(std::numeric_limits<float>::infinity());
      inside_out.high = -inside_out.low;
      set_child(node, i, inside_out, 0);
      continue;
    }
    int child = 0;
    if (children[i].range.size() <= LEAF_SIZE) {
      child = ~int(tree.leaves.append_and_get_index(builder.leaf(children[i].range)));
    }
    else if (later != nullptr && children[i].range.size() <= TASK_SIZE) {
      later->append({index, i, depth + 1, children[i]});
    }
    else {
      child = build_node(builder, children[i], depth + 1, tree, later);
    }
    set_child(node, i, children[i].box, child);
  }
  tree.nodes[index] = node;
  return index;
}

RayTree::RayTree(const Span<float3> positions, const Span<int> corner_verts, const Span<int3> tris)
{
  Array<Box> boxes(tris.size());
  threading::parallel_for(tris.index_range(), 4096, [&](const IndexRange range) {
    for (const int64_t tri : range) {
      Box box;
      bool finite = true;
      for (int c = 0; c < 3; c++) {
        const float3 &p = positions[corner_verts[tris[tri][c]]];
        finite &= std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z);
        box.low = math::min(box.low, p);
        box.high = math::max(box.high, p);
      }
      boxes[tri] = finite ? box : Box();
    }
  });
  Vector<int> order;
  order.reserve(tris.size());
  for (const int64_t tri : tris.index_range()) {
    if (boxes[tri].low.x <= boxes[tri].high.x) {
      order.append(int(tri));
    }
  }
  if (order.is_empty()) {
    return;
  }

  Builder builder{boxes, order, positions, corner_verts, tris};
  Part whole{order.index_range(), builder.bounds_of(order.index_range())};
  Subtree top;
  Vector<Later> later;
  low_ = whole.box.low;
  high_ = whole.box.high;
  build_node(builder, whole, 0, top, &later);
  Array<Subtree> below(later.size());
  threading::parallel_for(later.index_range(), 1, [&](const IndexRange range) {
    for (const int64_t i : range) {
      build_node(builder, later[i].part, later[i].depth, below[i], nullptr);
    }
  });

  Array<int> node_starts(later.size() + 1), leaf_starts(later.size() + 1);
  node_starts[0] = int(top.nodes.size());
  leaf_starts[0] = int(top.leaves.size());
  for (const int64_t i : later.index_range()) {
    node_starts[i + 1] = node_starts[i] + int(below[i].nodes.size());
    leaf_starts[i + 1] = leaf_starts[i] + int(below[i].leaves.size());
    top.nodes[later[i].node].child[later[i].child] = node_starts[i];
  }
  nodes_.reinitialize(node_starts.last());
  leaves_.reinitialize(leaf_starts.last());
  std::copy(top.nodes.begin(), top.nodes.end(), nodes_.begin());
  std::copy(top.leaves.begin(), top.leaves.end(), leaves_.begin());
  threading::parallel_for(later.index_range(), 1, [&](const IndexRange range) {
    for (const int64_t i : range) {
      for (const int64_t n : below[i].nodes.index_range()) {
        Node node = below[i].nodes[n];
        for (int &child : node.child) {
          child = child < 0 ? child - leaf_starts[i] : child + node_starts[i];
        }
        nodes_[node_starts[i] + n] = node;
      }
      std::copy(below[i].leaves.begin(), below[i].leaves.end(), &leaves_[leaf_starts[i]]);
    }
  });
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Casting
 * \{ */

struct Ray {
  F4 origin[3];
  /* For boxes: one over the direction, finite, and which side of a box is entered first. */
  F4 inverse[3];
  int near_side[3];
  /* How much farther than its bounds each box reaches, in distance along the ray. */
  F4 margin[3];
  /* For triangles: the axis along which the ray mostly goes last, and the shear along it. */
  int axes[3];
  F4 shear[3];

  Ray(const float3 &from, const float3 &direction, const float3 &low, const float3 &high)
  {
    int z = std::abs(direction.x) > std::abs(direction.y) ? 0 : 1;
    if (std::abs(direction.z) >= std::abs(direction[z])) {
      z = 2;
    }
    axes[0] = (z + 1) % 3;
    axes[1] = (z + 2) % 3;
    axes[2] = z;
    if (direction[z] < 0.0f) {
      std::swap(axes[0], axes[1]);
    }
    const float along = 1.0f / direction[z];
    shear[0] = splat(direction[axes[0]] * along);
    shear[1] = splat(direction[axes[1]] * along);
    shear[2] = splat(along);
    /* The triangle test rounds in proportion to how far away the triangle is, and a ray it lets
     * hit an edge must not miss the box; nor must one that runs along a box's side. */
    const float3 reach = math::max(math::abs(low - from), math::abs(high - from));
    const float slack = 4.0f * FLT_EPSILON * std::max({reach.x, reach.y, reach.z, 1e-12f});
    for (int k = 0; k < 3; k++) {
      constexpr float least = 1e-20f;
      const float d = std::abs(direction[k]) < least ? std::copysign(least, direction[k]) :
                                                       direction[k];
      origin[k] = splat(from[k]);
      inverse[k] = splat(1.0f / d);
      near_side[k] = d < 0.0f ? 1 : 0;
      margin[k] = splat(slack / std::abs(d));
    }
  }
};

/** Which children's boxes the ray enters by \a reach, one bit each, and where (at least 0). */
BLI_INLINE int hit_boxes(const Ray &ray, const RayTree::Node &node, const float reach, F4 &r_enter)
{
  F4 enter = splat(0.0f);
  F4 leave = splat(reach);
  for (int k = 0; k < 3; k++) {
    const F4 near_plane = load(node.bounds[ray.near_side[k]][k]);
    const F4 far_plane = load(node.bounds[1 - ray.near_side[k]][k]);
    enter = max(sub(mul(sub(near_plane, ray.origin[k]), ray.inverse[k]), ray.margin[k]), enter);
    leave = min(add(mul(sub(far_plane, ray.origin[k]), ray.inverse[k]), ray.margin[k]), leave);
  }
  r_enter = enter;
  /* Each of the two is off by up to 1.5 units in the last place. */
  return less_equal(enter, mul(leave, splat(1.0f + 4.0f * FLT_EPSILON)));
}

/** Which triangles the ray meets from 0 to under \a reach, one bit each, and how far along. */
BLI_INLINE int hit_triangles(const Ray &ray,
                             const RayTree::Leaf &leaf,
                             const float reach,
                             F4 &r_distance)
{
  F4 x[3], y[3], z[3];
  for (int c = 0; c < 3; c++) {
    const F4 px = sub(load(leaf.corner[c][ray.axes[0]]), ray.origin[ray.axes[0]]);
    const F4 py = sub(load(leaf.corner[c][ray.axes[1]]), ray.origin[ray.axes[1]]);
    z[c] = sub(load(leaf.corner[c][ray.axes[2]]), ray.origin[ray.axes[2]]);
    x[c] = sub(px, mul(ray.shear[0], z[c]));
    y[c] = sub(py, mul(ray.shear[1], z[c]));
  }
  const F4 u = sub(mul(x[2], y[1]), mul(y[2], x[1]));
  const F4 v = sub(mul(x[0], y[2]), mul(y[0], x[2]));
  const F4 w = sub(mul(x[1], y[0]), mul(y[1], x[0]));
  const F4 zero = splat(0.0f);
  const int sides = less_equal(zero, min(min(u, v), w)) | less_equal(max(max(u, v), w), zero);
  if (sides == 0) {
    return 0;
  }
  /* A flat triangle (or one seen edge on) gives 0 / 0: NaN, which no comparison below passes. */
  const F4 det = add(add(u, v), w);
  const F4 along = mul(add(add(mul(u, z[0]), mul(v, z[1])), mul(w, z[2])), ray.shear[2]);
  r_distance = div(along, det);
  return sides & less_equal(zero, r_distance) & less(r_distance, splat(reach));
}

/** Shorten \a r_hit to the closest triangle of \a leaf before it; whether there is one. */
static bool closer_in_leaf(const Ray &ray, const RayTree::Leaf &leaf, RayHit &r_hit)
{
  F4 found;
  int bits = hit_triangles(ray, leaf, r_hit.distance, found);
  if (bits == 0) {
    return false;
  }
  alignas(16) float distances[4];
  store(distances, found);
  for (; bits != 0; bits &= bits - 1) {
    const int i = std::countr_zero(uint32_t(bits));
    if (distances[i] < r_hit.distance) {
      r_hit = {leaf.tri[i], distances[i]};
    }
  }
  return true;
}

bool RayTree::blocked(const float3 &origin,
                      const float3 &direction,
                      const float reach,
                      int &r_leaf) const
{
  if (nodes_.is_empty()) {
    return false;
  }
  const Ray ray(origin, direction, low_, high_);
  if (r_leaf >= 0) {
    F4 distance;
    if (hit_triangles(ray, leaves_[r_leaf], reach, distance)) {
      return true;
    }
  }
  int stack[STACK_SIZE];
  int size = 0;
  int at = 0;
  while (true) {
    const Node &node = nodes_[at];
    F4 enter;
    int bits = hit_boxes(ray, node, reach, enter);
    int next = -1;
    while (bits != 0) {
      const int i = std::countr_zero(uint32_t(bits));
      bits &= bits - 1;
      const int child = node.child[i];
      if (child < 0) {
        F4 distance;
        if (hit_triangles(ray, leaves_[~child], reach, distance)) {
          r_leaf = ~child;
          return true;
        }
      }
      else {
        if (next != -1) {
          stack[size++] = next;
        }
        next = child;
      }
    }
    if (next != -1) {
      at = next;
    }
    else if (size > 0) {
      at = stack[--size];
    }
    else {
      return false;
    }
  }
}

bool RayTree::closest(const float3 &origin,
                      const float3 &direction,
                      const float reach,
                      RayHit &r_hit) const
{
  r_hit = {-1, reach};
  int leaf = -1;
  if (!nodes_.is_empty()) {
    this->search(Ray(origin, direction, low_, high_), r_hit, leaf);
  }
  return r_hit.tri != -1;
}

float RayTree::distance(const float3 &origin,
                        const float3 &direction,
                        const float reach,
                        int &r_leaf) const
{
  RayHit hit = {-1, reach};
  if (!nodes_.is_empty()) {
    const Ray ray(origin, direction, low_, high_);
    if (r_leaf >= 0 && !closer_in_leaf(ray, leaves_[r_leaf], hit)) {
      r_leaf = -1;
    }
    this->search(ray, hit, r_leaf);
  }
  return hit.distance;
}

void RayTree::search(const Ray &ray, RayHit &r_hit, int &r_leaf) const
{
  struct Entry {
    int child;
    float enter;
  };
  Entry stack[STACK_SIZE + 4];
  int size = 0;
  int at = 0;
  while (true) {
    if (at < 0) {
      if (closer_in_leaf(ray, leaves_[~at], r_hit)) {
        r_leaf = ~at;
      }
    }
    else {
      const Node &node = nodes_[at];
      F4 enter;
      int bits = hit_boxes(ray, node, r_hit.distance, enter);
      if (bits != 0) {
        /* The nearest child next, the others left on the stack with the nearest on top (of two as
         * near, the later one). Nearly always there are one or two: the general sort's branches,
         * which a processor cannot foresee, would take longer than testing the boxes. */
        const int i = std::countr_zero(uint32_t(bits));
        bits &= bits - 1;
        if (bits == 0) {
          at = node.child[i];
          continue;
        }
        alignas(16) float enters[4];
        store(enters, enter);
        const int k = std::countr_zero(uint32_t(bits));
        bits &= bits - 1;
        const bool in_order = enters[i] < enters[k];
        const int near = in_order ? i : k, far = in_order ? k : i;
        if (bits == 0) {
          stack[size++] = {node.child[far], enters[far]};
          at = node.child[near];
          continue;
        }
        const int base = size;
        stack[size++] = {node.child[far], enters[far]};
        stack[size++] = {node.child[near], enters[near]};
        for (; bits != 0; bits &= bits - 1) {
          const int n = std::countr_zero(uint32_t(bits));
          int place = size++;
          for (; place > base && stack[place - 1].enter < enters[n]; place--) {
            stack[place] = stack[place - 1];
          }
          stack[place] = {node.child[n], enters[n]};
        }
        at = stack[--size].child;
        continue;
      }
    }
    /* What was left behind before the closest hit so far. */
    const float limit = r_hit.distance * (1.0f + 4.0f * FLT_EPSILON);
    do {
      if (size == 0) {
        return;
      }
      size--;
    } while (stack[size].enter > limit);
    at = stack[size].child;
  }
}

/** \} */

}  // namespace blender::agent
