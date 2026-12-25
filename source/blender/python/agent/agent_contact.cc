/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup pyagent
 *
 * How separate objects sit against each other (`agent.contact`): the exact gap between the
 * triangles of two objects, how deep one sinks into the other, faces lying in one plane, how much
 * of their surfaces lies against each other, and how far an object can fall until it lands.
 * Distances are between triangles, not only their corners:
 * two crossed beams touch where neither has a vertex.
 */

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>

#include "BLI_array.hh"
#include "BLI_function_ref.hh"
#include "BLI_index_range.hh"
#include "BLI_map.hh"
#include "BLI_math_vector.hh"
#include "BLI_math_vector_types.hh"
#include "BLI_ordered_edge.hh"
#include "BLI_span.hh"
#include "BLI_task.hh"
#include "BLI_vector.hh"

#include "agent_py_module.hh"
#include "agent_py_util.hh"

namespace blender::agent {

constexpr double infinity = std::numeric_limits<double>::infinity();

/* -------------------------------------------------------------------- */
/** \name Triangles
 * \{ */

using Triangle = std::array<double3, 3>;

static double3 closest_on_triangle(const double3 &p, const Triangle &t)
{
  /* Ericson, Real-Time Collision Detection, 5.1.5. */
  const double3 ab = t[1] - t[0], ac = t[2] - t[0], ap = p - t[0];
  const double d1 = math::dot(ab, ap), d2 = math::dot(ac, ap);
  if (d1 <= 0.0 && d2 <= 0.0) {
    return t[0];
  }
  const double3 bp = p - t[1];
  const double d3 = math::dot(ab, bp), d4 = math::dot(ac, bp);
  if (d3 >= 0.0 && d4 <= d3) {
    return t[1];
  }
  const double vc = d1 * d4 - d3 * d2;
  if (vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 && d1 - d3 > 0.0) {
    return t[0] + ab * (d1 / (d1 - d3));
  }
  const double3 cp = p - t[2];
  const double d5 = math::dot(ab, cp), d6 = math::dot(ac, cp);
  if (d6 >= 0.0 && d5 <= d6) {
    return t[2];
  }
  const double vb = d5 * d2 - d1 * d6;
  if (vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 && d2 - d6 > 0.0) {
    return t[0] + ac * (d2 / (d2 - d6));
  }
  const double va = d3 * d6 - d5 * d4;
  if (va <= 0.0 && d4 - d3 >= 0.0 && d5 - d6 >= 0.0 && (d4 - d3) + (d5 - d6) > 0.0) {
    return t[1] + (t[2] - t[1]) * ((d4 - d3) / ((d4 - d3) + (d5 - d6)));
  }
  const double sum = va + vb + vc;
  if (sum == 0.0) {
    return t[0]; /* No area: its corners and edges are measured too. */
  }
  return t[0] + ab * (vb / sum) + ac * (vc / sum);
}

/** The closest points of the segments a0-a1 and b0-b1. */
static void closest_on_segments(const double3 &a0,
                                const double3 &a1,
                                const double3 &b0,
                                const double3 &b1,
                                double3 &r_a,
                                double3 &r_b)
{
  /* Ericson, 5.1.9. */
  const double3 u = a1 - a0, v = b1 - b0, w = a0 - b0;
  const double uu = math::dot(u, u), vv = math::dot(v, v), vw = math::dot(v, w);
  double s = 0.0, t = 0.0;
  if (uu > 0.0) {
    const double uw = math::dot(u, w);
    if (vv > 0.0) {
      const double uv = math::dot(u, v);
      const double denominator = uu * vv - uv * uv;
      s = denominator > 1e-14 * uu * vv ? std::clamp((uv * vw - uw * vv) / denominator, 0.0, 1.0) :
                                          0.0;
      t = (uv * s + vw) / vv;
      if (t < 0.0) {
        t = 0.0;
        s = std::clamp(-uw / uu, 0.0, 1.0);
      }
      else if (t > 1.0) {
        t = 1.0;
        s = std::clamp((uv - uw) / uu, 0.0, 1.0);
      }
    }
    else {
      s = std::clamp(-uw / uu, 0.0, 1.0);
    }
  }
  else if (vv > 0.0) {
    t = std::clamp(vw / vv, 0.0, 1.0);
  }
  r_a = a0 + u * s;
  r_b = b0 + v * t;
}

/** Where the segment p-q crosses the triangle; false where it does not, or runs in its plane. */
static bool segment_crosses(const double3 &p, const double3 &q, const Triangle &t, double3 &r_at)
{
  const double3 normal = math::cross(t[1] - t[0], t[2] - t[0]);
  const double dp = math::dot(p - t[0], normal), dq = math::dot(q - t[0], normal);
  if (dp == dq || (dp > 0.0 && dq > 0.0) || (dp < 0.0 && dq < 0.0)) {
    return false;
  }
  const double3 at = p + (q - p) * (dp / (dp - dq));
  for (const int i : IndexRange(3)) {
    if (math::dot(math::cross(t[(i + 1) % 3] - t[i], at - t[i]), normal) < 0.0) {
      return false;
    }
  }
  r_at = at;
  return true;
}

struct Closest {
  double distance_sq = infinity;
  double3 on_a = double3(0.0);
  double3 on_b = double3(0.0);

  void take(const double3 &a, const double3 &b)
  {
    const double found = math::distance_squared(a, b);
    if (found < distance_sq) {
      distance_sq = found;
      on_a = a;
      on_b = b;
    }
  }
};

static bool triangles_cross(const Triangle &a, const Triangle &b, double3 &r_at)
{
  for (const int i : IndexRange(3)) {
    if (segment_crosses(a[i], a[(i + 1) % 3], b, r_at) ||
        segment_crosses(b[i], b[(i + 1) % 3], a, r_at))
    {
      return true;
    }
  }
  return false;
}

static void closest_of_triangles(const Triangle &a, const Triangle &b, Closest &closest)
{
  double3 at;
  if (triangles_cross(a, b, at)) {
    closest.take(at, at);
    return;
  }
  for (const int i : IndexRange(3)) {
    closest.take(a[i], closest_on_triangle(a[i], b));
    closest.take(closest_on_triangle(b[i], a), b[i]);
    for (const int j : IndexRange(3)) {
      double3 on_a, on_b;
      closest_on_segments(a[i], a[(i + 1) % 3], b[j], b[(j + 1) % 3], on_a, on_b);
      closest.take(on_a, on_b);
    }
  }
}

/** The area two triangles share in \a a's plane, and the middle of it. */
static double shared_area(const Triangle &a, const Triangle &b, double3 &r_middle)
{
  const double3 normal = math::normalize(math::cross(a[1] - a[0], a[2] - a[0]));
  /* Clip b by a's sides. */
  Vector<double3, 9> polygon = {b[0], b[1], b[2]};
  for (const int i : IndexRange(3)) {
    const double3 inward = math::cross(normal, a[(i + 1) % 3] - a[i]);
    Vector<double3, 9> kept;
    for (const int64_t k : polygon.index_range()) {
      const double3 &here = polygon[k], &next = polygon[(k + 1) % polygon.size()];
      const double d0 = math::dot(here - a[i], inward), d1 = math::dot(next - a[i], inward);
      if (d0 >= 0.0) {
        kept.append(here);
      }
      if ((d0 > 0.0 && d1 < 0.0) || (d0 < 0.0 && d1 > 0.0)) {
        kept.append(here + (next - here) * (d0 / (d0 - d1)));
      }
    }
    polygon = std::move(kept);
    if (polygon.size() < 3) {
      return 0.0;
    }
  }
  double3 twice(0.0);
  r_middle = double3(0.0);
  for (const int64_t k : polygon.index_range()) {
    twice += math::cross(polygon[k] - polygon[0], polygon[(k + 1) % polygon.size()] - polygon[0]);
    r_middle += polygon[k];
  }
  r_middle /= double(polygon.size());
  return 0.5 * math::length(twice);
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Tree of one object's triangles
 * \{ */

struct Box {
  double3 min = double3(infinity);
  double3 max = double3(-infinity);

  void add(const double3 &p)
  {
    min = math::min(min, p);
    max = math::max(max, p);
  }
  double distance_sq(const Box &other) const
  {
    return math::length_squared(
        math::max(double3(0.0), math::max(min - other.max, other.min - max)));
  }
  double distance_sq(const double3 &p) const
  {
    return math::length_squared(math::max(double3(0.0), math::max(min - p, p - max)));
  }
  double extent() const
  {
    const double3 size = max - min;
    return std::max({size.x, size.y, size.z});
  }
};

struct Node {
  Box box;
  /** A leaf's triangles in #Tree::order, or no size and the first of two children in `start`. */
  int start = 0;
  int size = 0;
};

class Tree {
  static constexpr int LEAF_SIZE = 4;
  Array<int> order_;
  Vector<Node> nodes_;

 public:
  Span<float3> positions;
  /** Indices into #positions. */
  Span<int3> tris;
  /** The vertices of the object. */
  IndexRange verts;
  /** Every edge has a face on both sides, turned the same way: it has an inside. */
  bool closed = false;

  Triangle triangle(const int tri) const
  {
    return {double3(positions[tris[tri].x]),
            double3(positions[tris[tri].y]),
            double3(positions[tris[tri].z])};
  }
  bool is_empty() const
  {
    return tris.is_empty();
  }
  const Node &root() const
  {
    return nodes_.first();
  }
  const Node &child(const Node &node, const int side) const
  {
    return nodes_[node.start + side];
  }
  Span<int> leaf(const Node &node) const
  {
    return order_.as_span().slice(node.start, node.size);
  }

  void build()
  {
    if (tris.is_empty()) {
      return;
    }
    order_.reinitialize(tris.size());
    Array<float3> middles(tris.size());
    for (const int64_t i : tris.index_range()) {
      order_[i] = int(i);
      middles[i] = positions[tris[i].x] + positions[tris[i].y] + positions[tris[i].z];
    }
    nodes_.reserve(tris.size());
    nodes_.append({});
    this->split(0, order_.index_range(), middles);
    closed = this->is_closed();
  }

 private:
  void split(const int index, const IndexRange range, const Span<float3> middles)
  {
    Box box, spread;
    for (const int tri : order_.as_span().slice(range)) {
      for (const double3 &corner : this->triangle(tri)) {
        box.add(corner);
      }
      spread.add(double3(middles[tri]));
    }
    nodes_[index].box = box;
    const double3 size = spread.max - spread.min;
    if (range.size() <= LEAF_SIZE || spread.extent() <= 0.0) {
      nodes_[index].start = int(range.start());
      nodes_[index].size = int(range.size());
      return;
    }
    const int axis = size.x >= size.y && size.x >= size.z ? 0 : (size.y >= size.z ? 1 : 2);
    const int64_t half = range.size() / 2;
    int *first = order_.data() + range.start();
    std::nth_element(first, first + half, first + range.size(), [&](const int a, const int b) {
      return middles[a][axis] < middles[b][axis];
    });
    const int children = int(nodes_.size());
    nodes_[index].start = children;
    nodes_[index].size = 0;
    nodes_.append({});
    nodes_.append({});
    this->split(children, range.take_front(half), middles);
    this->split(children + 1, range.drop_front(half), middles);
  }

  bool is_closed() const
  {
    /* Each edge's uses one way less its uses the other way, and how often it is used. */
    Map<OrderedEdge, int2> edges;
    edges.reserve(tris.size() * 3 / 2);
    for (const int3 &tri : tris) {
      for (const int i : IndexRange(3)) {
        const int a = tri[i], b = tri[(i + 1) % 3];
        int2 &use = edges.lookup_or_add(OrderedEdge(a, b), int2(0));
        use += int2(a < b ? 1 : -1, 1);
      }
    }
    for (const int2 &use : edges.values()) {
      if (use.x != 0) {
        return false;
      }
    }
    return true;
  }
};

/**
 * Visit the nodes of two trees together. \a enter: whether two nodes are worth visiting; \a
 * leaves: called with the triangles of two leaves; \a nearer: how near two nodes are, the nearest
 * visited first.
 */
template<typename Enter, typename Leaves, typename Nearer>
static void visit_pairs(const Tree &a,
                        const Tree &b,
                        const Node &node_a,
                        const Node &node_b,
                        const Enter &enter,
                        const Leaves &leaves,
                        const Nearer &nearer)
{
  if (!enter(node_a.box, node_b.box)) {
    return;
  }
  const bool leaf_a = node_a.size > 0, leaf_b = node_b.size > 0;
  if (leaf_a && leaf_b) {
    leaves(a.leaf(node_a), b.leaf(node_b));
    return;
  }
  if (leaf_b || (!leaf_a && node_a.box.extent() >= node_b.box.extent())) {
    const Node *first = &a.child(node_a, 0), *second = &a.child(node_a, 1);
    if (nearer(second->box, node_b.box) < nearer(first->box, node_b.box)) {
      std::swap(first, second);
    }
    visit_pairs(a, b, *first, node_b, enter, leaves, nearer);
    visit_pairs(a, b, *second, node_b, enter, leaves, nearer);
  }
  else {
    const Node *first = &b.child(node_b, 0), *second = &b.child(node_b, 1);
    if (nearer(node_a.box, second->box) < nearer(node_a.box, first->box)) {
      std::swap(first, second);
    }
    visit_pairs(a, b, node_a, *first, enter, leaves, nearer);
    visit_pairs(a, b, node_a, *second, enter, leaves, nearer);
  }
}

static double box_distance(const Box &a, const Box &b)
{
  return a.distance_sq(b);
}

/** The point of the tree nearest to \a p, if nearer than \a r_distance_sq. */
static void nearest(const Tree &tree,
                    const Node &node,
                    const double3 &p,
                    double &r_distance_sq,
                    double3 &r_at,
                    int &r_tri)
{
  if (node.box.distance_sq(p) >= r_distance_sq) {
    return;
  }
  if (node.size > 0) {
    for (const int tri : tree.leaf(node)) {
      const double3 at = closest_on_triangle(p, tree.triangle(tri));
      const double found = math::distance_squared(p, at);
      if (found < r_distance_sq) {
        r_distance_sq = found;
        r_at = at;
        r_tri = tri;
      }
    }
    return;
  }
  const Node *first = &tree.child(node, 0), *second = &tree.child(node, 1);
  if (second->box.distance_sq(p) < first->box.distance_sq(p)) {
    std::swap(first, second);
  }
  nearest(tree, *first, p, r_distance_sq, r_at, r_tri);
  nearest(tree, *second, p, r_distance_sq, r_at, r_tri);
}

/** The faces a ray from \a p along \a to leaves through, less those it enters through. */
static int winding(const Tree &tree, const Node &node, const double3 &p, const double3 &to)
{
  /* Does the segment p-to meet the box? */
  double near = 0.0, far = 1.0;
  const double3 way = to - p;
  for (const int axis : IndexRange(3)) {
    const double t0 = (node.box.min[axis] - p[axis]) / way[axis];
    const double t1 = (node.box.max[axis] - p[axis]) / way[axis];
    near = std::max(near, std::min(t0, t1));
    far = std::min(far, std::max(t0, t1));
  }
  if (near > far) {
    return 0;
  }
  if (node.size == 0) {
    return winding(tree, tree.child(node, 0), p, to) + winding(tree, tree.child(node, 1), p, to);
  }
  int count = 0;
  for (const int tri : tree.leaf(node)) {
    const Triangle t = tree.triangle(tri);
    double3 at;
    if (segment_crosses(p, to, t, at)) {
      count += math::dot(math::cross(t[1] - t[0], t[2] - t[0]), way) > 0.0 ? 1 : -1;
    }
  }
  return count;
}

/** How much of the way from \a p to \a to lies before the first surface past its start. */
static double free_way(const Tree &tree, const double3 &p, const double3 &to, const double start)
{
  double part = 1.0;
  const double way_sq = math::distance_squared(p, to);
  const auto visit = [&](const auto &self, const Node &node) -> void {
    if (node.size == 0) {
      self(self, tree.child(node, 0));
      self(self, tree.child(node, 1));
      return;
    }
    for (const int tri : tree.leaf(node)) {
      double3 at;
      if (segment_crosses(p, to, tree.triangle(tri), at)) {
        const double found = std::sqrt(math::distance_squared(p, at) / way_sq);
        if (found > start) {
          part = std::min(part, found);
        }
      }
    }
  };
  visit(visit, tree.root());
  return part;
}

/** Whether \a p is inside the closed \a tree, on the word of two rays (one can graze an edge). */
static bool is_inside(const Tree &tree, const double3 &p)
{
  const Box &box = tree.root().box;
  if (box.distance_sq(p) > 0.0) {
    return false;
  }
  const double reach = 4.0 * math::length(box.max - box.min) + 1e-6;
  const double3 one = math::normalize(double3(0.5773, 0.1931, 0.7934));
  const double3 other = math::normalize(double3(-0.2117, 0.8513, -0.4801));
  return winding(tree, tree.root(), p, p + one * reach) != 0 &&
         winding(tree, tree.root(), p, p + other * reach) != 0;
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name How two objects sit against each other
 * \{ */

struct Deepest {
  double depth = 0.0;
  double3 at = double3(0.0);

  void take(const double found, const double3 &p)
  {
    if (found > depth) {
      depth = found;
      at = p;
    }
  }
  static Deepest of(const Deepest &a, const Deepest &b)
  {
    return a.depth >= b.depth ? a : b;
  }
};

/**
 * How deep \a a reaches into \a b: over its vertices, and points on its triangles in \a crossing
 * (a beam through a wall has no vertex inside it). Into an open surface, which has no inside: how
 * far \a a comes through it, on the side where it comes less far.
 */
static Deepest depth_into(const Tree &a, const Tree &b, const Span<int> crossing)
{
  Vector<double3> samples;
  for (const int tri : crossing) {
    const Triangle t = a.triangle(tri);
    constexpr int steps = 4;
    for (const int i : IndexRange(steps + 1)) {
      for (const int j : IndexRange(steps + 1 - i)) {
        if ((i == 0) + (j == 0) + (i + j == steps) < 2) { /* The corners are vertices. */
          const double u = double(i) / steps, v = double(j) / steps;
          samples.append(t[0] * (1.0 - u - v) + t[1] * u + t[2] * v);
        }
      }
    }
  }
  const int64_t verts_num = a.verts.size();
  const auto point = [&](const int64_t i) {
    return i < verts_num ? double3(a.positions[a.verts[i]]) : samples[i - verts_num];
  };
  const auto over_points = [&](const auto &measure) {
    using Result = std::array<Deepest, 2>;
    return threading::parallel_reduce(
        IndexRange(verts_num + samples.size()),
        256,
        Result{},
        [&](const IndexRange range, Result result) {
          for (const int64_t i : range) {
            measure(point(i), result);
          }
          return result;
        },
        [](const Result &x, const Result &y) {
          return Result{Deepest::of(x[0], y[0]), Deepest::of(x[1], y[1])};
        });
  };
  if (b.closed) {
    return over_points([&](const double3 &p, std::array<Deepest, 2> &result) {
      if (is_inside(b, p)) {
        double distance_sq = infinity;
        double3 at;
        int tri;
        nearest(b, b.root(), p, distance_sq, at, tri);
        result[0].take(std::sqrt(distance_sq), p);
      }
    })[0];
  }
  if (crossing.is_empty()) {
    return {};
  }
  const std::array<Deepest, 2> sides = over_points(
      [&](const double3 &p, std::array<Deepest, 2> &result) {
        double distance_sq = infinity;
        double3 at;
        int tri = -1;
        nearest(b, b.root(), p, distance_sq, at, tri);
        if (tri < 0 || distance_sq == 0.0) {
          return;
        }
        const Triangle t = b.triangle(tri);
        const double distance = std::sqrt(distance_sq);
        const double height = math::dot(p - at,
                                        math::normalize(math::cross(t[1] - t[0], t[2] - t[0])));
        if (std::abs(height) < 0.5 * distance) {
          return; /* Beside the surface, past its border: not through it. */
        }
        result[height > 0.0 ? 0 : 1].take(distance, p);
      });
  return sides[0].depth < sides[1].depth ? sides[0] : sides[1];
}

struct Contact {
  int a;
  int b;
  /** Between the nearest points; 0 when the surfaces cross. */
  double gap = infinity;
  double3 gap_at = double3(0.0);
  Deepest deepest;
  /** 1: a is within b without crossing its surface; 2: b within a. */
  int within = 0;
  double coplanar_area = 0.0;
  double3 coplanar_at = double3(0.0);
};

static void measure(
    const Tree &a, const Tree &b, const double reach, const double tolerance, Contact &r)
{
  Closest closest;
  closest.distance_sq = reach * reach * (1.0 + 1e-9) + 1e-30;
  visit_pairs(
      a,
      b,
      a.root(),
      b.root(),
      [&](const Box &x, const Box &y) { return x.distance_sq(y) < closest.distance_sq; },
      [&](const Span<int> tris_a, const Span<int> tris_b) {
        for (const int i : tris_a) {
          for (const int j : tris_b) {
            closest_of_triangles(a.triangle(i), b.triangle(j), closest);
          }
        }
      },
      box_distance);
  if (closest.distance_sq <= reach * reach) {
    r.gap = std::sqrt(closest.distance_sq);
    r.gap_at = (closest.on_a + closest.on_b) * 0.5;
  }

  Vector<int> crossing_a, crossing_b;
  Deepest shared;
  if (r.gap <= tolerance) {
    constexpr double cos_same = 0.99996192306; /* Half a degree. */
    double3 weighted(0.0), widest_at(0.0), widest_normal(0.0);
    double widest = 0.0;
    visit_pairs(
        a,
        b,
        a.root(),
        b.root(),
        [&](const Box &x, const Box &y) { return x.distance_sq(y) <= tolerance * tolerance; },
        [&](const Span<int> tris_a, const Span<int> tris_b) {
          for (const int i : tris_a) {
            const Triangle ta = a.triangle(i);
            const double3 na = math::normalize(math::cross(ta[1] - ta[0], ta[2] - ta[0]));
            for (const int j : tris_b) {
              const Triangle tb = b.triangle(j);
              double3 at;
              if (triangles_cross(ta, tb, at)) {
                crossing_a.append(i);
                crossing_b.append(j);
              }
              /* Faces turned the same way in one plane flicker; back to back, neither shows. */
              const double3 nb = math::normalize(math::cross(tb[1] - tb[0], tb[2] - tb[0]));
              if (math::dot(na, nb) > cos_same &&
                  std::all_of(tb.begin(), tb.end(), [&](const double3 &p) {
                    return std::abs(math::dot(p - ta[0], na)) <= tolerance;
                  }))
              {
                double3 middle;
                const double area = shared_area(ta, tb, middle);
                r.coplanar_area += area;
                weighted += middle * area;
                if (area > widest) {
                  widest = area;
                  widest_at = middle;
                  widest_normal = na;
                }
              }
            }
          }
        },
        [](const Box & /*x*/, const Box & /*y*/) { return 0.0; });
    if (r.coplanar_area > 0.0) {
      r.coplanar_at = weighted / r.coplanar_area;
    }
    if (widest > 0.0 && a.closed && b.closed) {
      /* Behind a face they share, both are solid. All corners of two copies in one place lie on
       * each other's surface, so measure from halfway to where the nearer one ends. */
      const Box &box = a.root().box;
      const double length = 2.0 * math::length(box.max - box.min);
      const double3 to = widest_at - widest_normal * length;
      const double start = 2.0 * tolerance / length;
      const double part = std::min(free_way(a, widest_at, to, start),
                                   free_way(b, widest_at, to, start));
      const double3 middle = widest_at - widest_normal * (0.5 * part * length);
      if (part < 1.0 && is_inside(a, middle) && is_inside(b, middle)) {
        double distance_sq = infinity;
        double3 at;
        int tri;
        nearest(a, a.root(), middle, distance_sq, at, tri);
        nearest(b, b.root(), middle, distance_sq, at, tri);
        shared.take(std::sqrt(distance_sq), middle);
      }
    }
    for (Vector<int> *crossing : {&crossing_a, &crossing_b}) {
      std::sort(crossing->begin(), crossing->end());
      crossing->resize(std::unique(crossing->begin(), crossing->end()) - crossing->begin());
    }
  }
  const Deepest a_in_b = depth_into(a, b, crossing_a), b_in_a = depth_into(b, a, crossing_b);
  r.deepest = Deepest::of(shared, Deepest::of(a_in_b, b_in_a));
  if (crossing_a.is_empty() && r.gap > tolerance && r.deepest.depth > tolerance) {
    r.within = a_in_b.depth >= b_in_a.depth ? 1 : 2;
  }
}

/**
 * The pairs of objects, the lower index first, whose boxes are no further apart than
 * `reach_of(a, b)`; below 0: they are left out. `most_of(a)`: the most that is for any b.
 */
static Vector<int2> near_pairs(const Span<Tree> trees,
                               const FunctionRef<double(int)> most_of,
                               const FunctionRef<double(int, int)> reach_of)
{
  /* Swept along X, so a city of objects does not test every one against every other. */
  Vector<int> order;
  for (const int64_t i : trees.index_range()) {
    if (!trees[i].is_empty()) {
      order.append(int(i));
    }
  }
  std::sort(order.begin(), order.end(), [&](const int a, const int b) {
    return trees[a].root().box.min.x < trees[b].root().box.min.x;
  });
  Vector<int2> pairs;
  for (const int64_t i : order.index_range()) {
    const Box &box = trees[order[i]].root().box;
    const double farthest = box.max.x + most_of(order[i]);
    for (const int other : order.as_span().drop_front(i + 1)) {
      const Box &other_box = trees[other].root().box;
      if (other_box.min.x > farthest) {
        break;
      }
      const double reach = reach_of(order[i], other);
      if (reach >= 0.0 && box.distance_sq(other_box) <= reach * reach) {
        pairs.append({std::min(order[i], other), std::max(order[i], other)});
      }
    }
  }
  return pairs;
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name What lies against each other
 * \{ */

struct Joint {
  /** Of faces that look at each other. */
  double facing = 0.0;
  /** Of the surface of one that is within the other, for whichever that is less. */
  double sunk = 0.0;
  double3 at = double3(0.0);
  /** From the first to the second. */
  double3 normal = double3(0.0);
};

/** The area of \a a's triangles whose middle is within \a b. */
static double area_within(const Tree &a, const Tree &b, double3 &r_weighted)
{
  double area = 0.0;
  const Box &box = b.root().box;
  for (const int64_t i : a.tris.index_range()) {
    const Triangle t = a.triangle(int(i));
    const double3 middle = (t[0] + t[1] + t[2]) / 3.0;
    if (box.distance_sq(middle) == 0.0 && is_inside(b, middle)) {
      const double part = 0.5 * math::length(math::cross(t[1] - t[0], t[2] - t[0]));
      area += part;
      r_weighted += middle * part;
    }
  }
  return area;
}

static Joint joint_of(const Tree &a, const Tree &b, const double reach)
{
  constexpr double cos_facing = -0.9;
  Joint joint;
  double3 weighted(0.0);
  bool cross = false;
  visit_pairs(
      a,
      b,
      a.root(),
      b.root(),
      [&](const Box &x, const Box &y) { return x.distance_sq(y) <= reach * reach; },
      [&](const Span<int> tris_a, const Span<int> tris_b) {
        for (const int i : tris_a) {
          const Triangle ta = a.triangle(i);
          const double3 na = math::normalize(math::cross(ta[1] - ta[0], ta[2] - ta[0]));
          for (const int j : tris_b) {
            const Triangle tb = b.triangle(j);
            const double3 nb = math::normalize(math::cross(tb[1] - tb[0], tb[2] - tb[0]));
            if (math::dot(na, nb) < cos_facing) {
              double3 middle;
              const double area = shared_area(ta, tb, middle);
              /* In the middle of what they share, not at corners far from it. */
              if (area > 0.0 && std::abs(math::dot(middle - ta[0], na)) <= reach) {
                joint.facing += area;
                joint.normal += na * area;
                weighted += middle * area;
              }
            }
            else if (!cross) {
              double3 at;
              cross = triangles_cross(ta, tb, at);
            }
          }
        }
      },
      [](const Box & /*x*/, const Box & /*y*/) { return 0.0; });
  if (joint.facing > 0.0) {
    joint.at = weighted / joint.facing;
  }
  if (joint.facing == 0.0 || cross) {
    double3 at_a(0.0), at_b(0.0);
    const double a_in_b = b.closed ? area_within(a, b, at_a) : 0.0;
    const double b_in_a = a.closed ? area_within(b, a, at_b) : 0.0;
    /* The smaller thing is the one that is in the other. */
    const bool first = a_in_b > 0.0 && (b_in_a == 0.0 || a_in_b < b_in_a);
    joint.sunk = first ? a_in_b : b_in_a;
    if (joint.sunk > joint.facing) {
      joint.at = (first ? at_a : at_b) / joint.sunk;
      joint.normal = (b.root().box.min + b.root().box.max) -
                     (a.root().box.min + a.root().box.max);
    }
  }
  joint.normal = math::normalize(joint.normal);
  return joint;
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Python
 * \{ */

/** The objects' triangles as trees, from buffers; false with an exception set otherwise. */
struct Objects {
  PyBuf positions, tris, vert_offsets, tri_offsets;
  Array<Tree> trees;

  bool acquire(PyObject *py_positions,
               PyObject *py_tris,
               PyObject *py_vert_offsets,
               PyObject *py_tri_offsets)
  {
    if (!positions.acquire(py_positions, 'f', -1, "positions") ||
        !tris.acquire(py_tris, 'i', -1, "tris") ||
        !vert_offsets.acquire(py_vert_offsets, 'i', 1, "vert_offsets") ||
        !tri_offsets.acquire(py_tri_offsets, 'i', vert_offsets.size(), "tri_offsets"))
    {
      return false;
    }
    if (positions.size() % 3 != 0 || tris.size() % 3 != 0) {
      value_error("positions and tris: expected 3 values each, got %lld and %lld",
                  (long long)positions.size(),
                  (long long)tris.size());
      return false;
    }
    const Span<float3> all_positions = positions.span<float>().cast<float3>();
    const Span<int3> all_tris = tris.span<int>().cast<int3>();
    const int64_t objects_num = vert_offsets.size() - 1;
    for (const auto &[offsets, total, name] :
         {std::make_tuple(vert_offsets.span<int>(), all_positions.size(), "vert_offsets"),
          std::make_tuple(tri_offsets.span<int>(), all_tris.size(), "tri_offsets")})
    {
      if (offsets.size() != objects_num + 1 || offsets.first() != 0 || offsets.last() != total ||
          !std::is_sorted(offsets.begin(), offsets.end()))
      {
        value_error("%s must rise from 0 to %lld", name, (long long)total);
        return false;
      }
    }
    trees.reinitialize(objects_num);
    for (const int64_t i : trees.index_range()) {
      const auto range = [&](const PyBuf &offsets) {
        return IndexRange::from_begin_end(offsets.span<int>()[i], offsets.span<int>()[i + 1]);
      };
      trees[i].positions = all_positions;
      trees[i].verts = range(vert_offsets);
      trees[i].tris = all_tris.slice(range(tri_offsets));
      for (const int3 &tri : trees[i].tris) {
        for (const int k : IndexRange(3)) {
          if (!trees[i].verts.contains(tri[k])) {
            value_error("tris: object %lld has no vertex %d", (long long)i, tri[k]);
            return false;
          }
        }
      }
    }
    if (std::any_of(all_positions.begin(), all_positions.end(), [](const float3 &p) {
          return !(std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z));
        }))
    {
      value_error("positions must be finite");
      return false;
    }
    return true;
  }

  void build()
  {
    threading::parallel_for(trees.index_range(), 1, [&](const IndexRange range) {
      for (const int64_t i : range) {
        trees[i].build();
      }
    });
  }
};

PyDoc_STRVAR(
    /* Wrap. */
    py_contact_pairs_doc,
    ".. function:: contact_pairs(positions, tris, vert_offsets, tri_offsets, reaches, checked, "
    "tolerance)\n"
    "\n"
    "   How objects near each other sit against each other, measured between their triangles.\n"
    "\n"
    "   :arg positions: float32, 3 per vertex of every object, one object after another.\n"
    "   :arg tris: int32, 3 vertex indices (of all vertices) per triangle.\n"
    "   :arg vert_offsets: int32, each object's first vertex, and the vertices' number last.\n"
    "   :arg tri_offsets: int32, the same for triangles.\n"
    "   :arg reaches: float64 per object: two objects further apart than the smaller of theirs\n"
    "      are left out.\n"
    "   :arg checked: uint8 per object: only pairs with one of these nonzero.\n"
    "   :arg tolerance: What counts as touching.\n"
    "   :return: ``(pairs, values)``: int32, 2 object indices per pair; and float64, 13 per "
    "pair:\n"
    "      gap (0 where the surfaces cross), its place (3), depth (0: none), its place (3),\n"
    "      1 when the first object is within the second and 2 the other way round, the area of\n"
    "      faces turned the same way in one plane, and its place (3).\n"
    "   :rtype: tuple[bytes, bytes]\n");
static PyObject *py_contact_pairs(PyObject * /*self*/, PyObject *args)
{
  PyObject *py_positions, *py_tris, *py_vert_offsets, *py_tri_offsets, *py_reaches, *py_checked;
  double tolerance;
  if (!PyArg_ParseTuple(args,
                        "OOOOOOd:contact_pairs",
                        &py_positions,
                        &py_tris,
                        &py_vert_offsets,
                        &py_tri_offsets,
                        &py_reaches,
                        &py_checked,
                        &tolerance))
  {
    return nullptr;
  }
  if (!(tolerance >= 0.0 && std::isfinite(tolerance))) {
    return value_error("tolerance must be at least 0, got %g", tolerance);
  }
  Objects objects;
  PyBuf reaches_buf, checked_buf;
  if (!objects.acquire(py_positions, py_tris, py_vert_offsets, py_tri_offsets) ||
      !reaches_buf.acquire(py_reaches, 'd', objects.trees.size(), "reaches") ||
      !checked_buf.acquire(py_checked, 'B', objects.trees.size(), "checked"))
  {
    return nullptr;
  }
  const Span<double> reaches = reaches_buf.span<double>();
  const Span<uint8_t> checked = checked_buf.span<uint8_t>();
  if (std::any_of(reaches.begin(), reaches.end(), [](const double r) { return !(r >= 0.0); })) {
    return value_error("reaches must be at least 0");
  }

  Vector<Contact> contacts;
  Py_BEGIN_ALLOW_THREADS;
  objects.build();
  const Span<Tree> trees = objects.trees;
  const Vector<int2> found = near_pairs(
      trees,
      [&](const int a) { return std::max(tolerance, reaches[a]); },
      [&](const int a, const int b) {
        return checked[a] || checked[b] ? std::max(tolerance, std::min(reaches[a], reaches[b])) :
                                          -1.0;
      });
  for (const int2 &pair : found) {
    Contact contact;
    contact.a = pair.x;
    contact.b = pair.y;
    contacts.append(contact);
  }
  threading::parallel_for(contacts.index_range(), 1, [&](const IndexRange range) {
    for (const int64_t i : range) {
      Contact &contact = contacts[i];
      const double reach = std::max(tolerance, std::min(reaches[contact.a], reaches[contact.b]));
      measure(trees[contact.a], trees[contact.b], reach, tolerance, contact);
    }
  });
  contacts.remove_if([](const Contact &contact) {
    return contact.gap == infinity && contact.deepest.depth == 0.0;
  });
  std::sort(contacts.begin(), contacts.end(), [](const Contact &x, const Contact &y) {
    return x.a != y.a ? x.a < y.a : x.b < y.b;
  });
  Py_END_ALLOW_THREADS;

  Vector<int> pairs;
  Vector<double> values;
  for (const Contact &c : contacts) {
    pairs.extend({c.a, c.b});
    values.append(c.gap);
    values.extend({c.gap_at.x, c.gap_at.y, c.gap_at.z});
    values.append(c.deepest.depth);
    values.extend({c.deepest.at.x, c.deepest.at.y, c.deepest.at.z});
    values.extend({double(c.within), c.coplanar_area});
    values.extend({c.coplanar_at.x, c.coplanar_at.y, c.coplanar_at.z});
  }
  PyObject *py_pairs = bytes_from(pairs.as_span());
  PyObject *py_values = bytes_from(values.as_span());
  if (py_pairs == nullptr || py_values == nullptr) {
    Py_XDECREF(py_pairs);
    Py_XDECREF(py_values);
    return nullptr;
  }
  return Py_BuildValue("(NN)", py_pairs, py_values);
}

struct Fall {
  double distance = infinity;
  double3 at = double3(0.0);

  void take(const double height, const double3 &lands, const double allowed)
  {
    if (height >= -allowed && height < distance) {
      distance = height;
      at = lands;
    }
  }
};

/** The height of the triangle's plane under or over \a p; false beside the triangle. */
static bool height_at(const Triangle &t, const double3 &p, double &r_z)
{
  const double2 a = double2(t[1].x, t[1].y) - double2(t[0].x, t[0].y);
  const double2 b = double2(t[2].x, t[2].y) - double2(t[0].x, t[0].y);
  const double2 q = double2(p.x, p.y) - double2(t[0].x, t[0].y);
  const double area = a.x * b.y - a.y * b.x;
  if (area == 0.0) {
    return false; /* On edge: its edges are tried too. */
  }
  const double u = (q.x * b.y - q.y * b.x) / area, v = (a.x * q.y - a.y * q.x) / area;
  if (u < 0.0 || v < 0.0 || u + v > 1.0) {
    return false;
  }
  r_z = t[0].z + (t[1].z - t[0].z) * u + (t[2].z - t[0].z) * v;
  return true;
}

/** How far \a a can sink along Z until it meets \a b, which it may be in by \a allowed now. */
static void fall_of_triangles(const Triangle &a, const Triangle &b, const double allowed, Fall &r)
{
  double z;
  for (const int i : IndexRange(3)) {
    if (height_at(b, a[i], z)) {
      r.take(a[i].z - z, double3(a[i].x, a[i].y, z), allowed);
    }
    if (height_at(a, b[i], z)) {
      r.take(z - b[i].z, b[i], allowed);
    }
    for (const int j : IndexRange(3)) {
      const double3 &a0 = a[i], &a1 = a[(i + 1) % 3], &b0 = b[j], &b1 = b[(j + 1) % 3];
      const double2 u(a1.x - a0.x, a1.y - a0.y), v(b1.x - b0.x, b1.y - b0.y);
      const double2 w(b0.x - a0.x, b0.y - a0.y);
      const double cross = u.x * v.y - u.y * v.x;
      if (cross == 0.0) {
        continue;
      }
      const double s = (w.x * v.y - w.y * v.x) / cross, t = (w.x * u.y - w.y * u.x) / cross;
      if (s >= 0.0 && s <= 1.0 && t >= 0.0 && t <= 1.0) {
        const double3 lands = b0 + (b1 - b0) * t;
        r.take(a0.z + (a1.z - a0.z) * s - lands.z, lands, allowed);
      }
    }
  }
}

PyDoc_STRVAR(
    /* Wrap. */
    py_fall_distances_doc,
    ".. function:: fall_distances(positions, tris, vert_offsets, tri_offsets, groups, allowed)\n"
    "\n"
    "   How far groups of objects can move down Z until they land on what is not in their group.\n"
    "   The first four arguments are as for :func:`contact_pairs`.\n"
    "\n"
    "   :arg groups: int32 per object: the group it moves with (0, 1, ...), or -1.\n"
    "   :arg allowed: How deep an object may be in a surface now and still land on it (deeper, "
    "it\n"
    "      is taken to be under that surface).\n"
    "   :return: float64, 5 per group: the distance (inf: nothing is below), the index of the\n"
    "      object it lands on (-1: none), and where (3).\n"
    "   :rtype: bytes\n");
static PyObject *py_fall_distances(PyObject * /*self*/, PyObject *args)
{
  PyObject *py_positions, *py_tris, *py_vert_offsets, *py_tri_offsets, *py_groups;
  double allowed;
  if (!PyArg_ParseTuple(args,
                        "OOOOOd:fall_distances",
                        &py_positions,
                        &py_tris,
                        &py_vert_offsets,
                        &py_tri_offsets,
                        &py_groups,
                        &allowed))
  {
    return nullptr;
  }
  Objects objects;
  PyBuf groups_buf;
  if (!objects.acquire(py_positions, py_tris, py_vert_offsets, py_tri_offsets) ||
      !groups_buf.acquire(py_groups, 'i', objects.trees.size(), "groups"))
  {
    return nullptr;
  }
  if (!(allowed >= 0.0)) {
    return value_error("allowed must be at least 0, got %g", allowed);
  }
  const Span<int> groups = groups_buf.span<int>().take_front(objects.trees.size());
  const int groups_num = groups.is_empty() ?
                             0 :
                             std::max(0, 1 + *std::max_element(groups.begin(), groups.end()));
  if (groups_num > objects.trees.size()) {
    return value_error("groups must count from 0, got %d", groups_num - 1);
  }
  Array<Fall> falls(groups_num);
  Array<int> landed(groups_num, -1);
  Py_BEGIN_ALLOW_THREADS;
  objects.build();
  const Span<Tree> trees = objects.trees;
  Array<Vector<int>> members(groups_num);
  for (const int64_t i : groups.index_range()) {
    if (groups[i] >= 0 && !trees[i].is_empty()) {
      members[groups[i]].append(int(i));
    }
  }
  threading::parallel_for(falls.index_range(), 1, [&](const IndexRange range) {
    for (const int64_t group : range) {
      Fall &fall = falls[group];
      for (const int mover : members[group]) {
        for (const int64_t other : trees.index_range()) {
          if (groups[other] == group || trees[other].is_empty()) {
            continue;
          }
          const double before = fall.distance;
          visit_pairs(
              trees[mover],
              trees[other],
              trees[mover].root(),
              trees[other].root(),
              [&](const Box &x, const Box &y) {
                return x.min.x <= y.max.x && y.min.x <= x.max.x && x.min.y <= y.max.y &&
                       y.min.y <= x.max.y && x.max.z - y.min.z >= -allowed &&
                       x.min.z - y.max.z < fall.distance;
              },
              [&](const Span<int> tris_a, const Span<int> tris_b) {
                for (const int j : tris_a) {
                  for (const int k : tris_b) {
                    fall_of_triangles(
                        trees[mover].triangle(j), trees[other].triangle(k), allowed, fall);
                  }
                }
              },
              [](const Box &x, const Box &y) { return x.min.z - y.max.z; });
          if (fall.distance < before) {
            landed[group] = int(other);
          }
        }
      }
    }
  });
  Py_END_ALLOW_THREADS;
  Vector<double> values;
  for (const int64_t group : falls.index_range()) {
    const Fall &fall = falls[group];
    values.extend({fall.distance, double(landed[group]), fall.at.x, fall.at.y, fall.at.z});
  }
  return bytes_from(values.as_span());
}

PyDoc_STRVAR(
    /* Wrap. */
    py_joint_areas_doc,
    ".. function:: joint_areas(positions, tris, vert_offsets, tri_offsets, reaches)\n"
    "\n"
    "   How much of the objects' surfaces lies against each other.\n"
    "\n"
    "   :arg positions, tris, vert_offsets, tri_offsets: See ``contact_pairs``.\n"
    "   :arg reaches: float64 per object: two objects lie against each other where they are no\n"
    "      further apart than the larger of theirs.\n"
    "   :return: ``(pairs, values)``: int32, 2 object indices per pair with any; and float64, 8\n"
    "      per pair: the area of faces that look at each other, the area of the one that is\n"
    "      within the other, the middle of the larger of these (3), and the way from the first\n"
    "      to the second there (3).\n"
    "   :rtype: tuple[bytes, bytes]\n");
static PyObject *py_joint_areas(PyObject * /*self*/, PyObject *args)
{
  PyObject *py_positions, *py_tris, *py_vert_offsets, *py_tri_offsets, *py_reaches;
  if (!PyArg_ParseTuple(args,
                        "OOOOO:joint_areas",
                        &py_positions,
                        &py_tris,
                        &py_vert_offsets,
                        &py_tri_offsets,
                        &py_reaches))
  {
    return nullptr;
  }
  Objects objects;
  PyBuf reaches_buf;
  if (!objects.acquire(py_positions, py_tris, py_vert_offsets, py_tri_offsets) ||
      !reaches_buf.acquire(py_reaches, 'd', objects.trees.size(), "reaches"))
  {
    return nullptr;
  }
  const Span<double> reaches = reaches_buf.span<double>();
  if (std::any_of(reaches.begin(), reaches.end(), [](const double r) {
        return !(r >= 0.0 && std::isfinite(r));
      }))
  {
    return value_error("reaches must be at least 0");
  }
  Vector<int2> found;
  Array<Joint> joints;
  Py_BEGIN_ALLOW_THREADS;
  objects.build();
  const Span<Tree> trees = objects.trees;
  const double most = reaches.is_empty() ? 0.0 : *std::max_element(reaches.begin(), reaches.end());
  const auto reach_of = [&](const int a, const int b) { return std::max(reaches[a], reaches[b]); };
  found = near_pairs(trees, [&](const int /*a*/) { return most; }, reach_of);
  std::sort(found.begin(), found.end(), [](const int2 &x, const int2 &y) {
    return x.x != y.x ? x.x < y.x : x.y < y.y;
  });
  joints.reinitialize(found.size());
  threading::parallel_for(found.index_range(), 4, [&](const IndexRange range) {
    for (const int64_t i : range) {
      const int2 pair = found[i];
      joints[i] = joint_of(trees[pair.x], trees[pair.y], reach_of(pair.x, pair.y));
    }
  });
  Py_END_ALLOW_THREADS;

  Vector<int> pairs;
  Vector<double> values;
  for (const int64_t i : found.index_range()) {
    const Joint &joint = joints[i];
    if (joint.facing > 0.0 || joint.sunk > 0.0) {
      pairs.extend({found[i].x, found[i].y});
      values.extend({joint.facing, joint.sunk});
      values.extend({joint.at.x, joint.at.y, joint.at.z});
      values.extend({joint.normal.x, joint.normal.y, joint.normal.z});
    }
  }
  PyObject *py_pairs = bytes_from(pairs.as_span());
  PyObject *py_values = bytes_from(values.as_span());
  if (py_pairs == nullptr || py_values == nullptr) {
    Py_XDECREF(py_pairs);
    Py_XDECREF(py_values);
    return nullptr;
  }
  return Py_BuildValue("(NN)", py_pairs, py_values);
}

/** \} */

PyMethodDef contact_methods[] = {
    {"contact_pairs", py_contact_pairs, METH_VARARGS, py_contact_pairs_doc},
    {"joint_areas", py_joint_areas, METH_VARARGS, py_joint_areas_doc},
    {"fall_distances", py_fall_distances, METH_VARARGS, py_fall_distances_doc},
    {nullptr, nullptr, 0, nullptr},
};

}  // namespace blender::agent
