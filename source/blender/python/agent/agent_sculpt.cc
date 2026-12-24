/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup pyagent
 *
 * `_agent.sculpt_stroke()`: sculpt brushes applied along a stroke without a window, a paint mode
 * or a PBVH. A stroke edits the mesh positions or one shape key's data, in object space. Edits to
 * a key carry over to the keys relative to it, and edits to the basis key also to the mesh
 * positions, the way sculpt mode keeps them in step.
 *
 * Per stroke: positions and vertex normals are captured, a KD-tree over the starting positions
 * finds candidate vertices for each dab (queried a little beyond the radius, distances then
 * measured on the current positions) and a BVH snaps dab centres to the starting surface.
 *
 * With `use_index` the stroke runs on the mesh's persistent index (agent_sculpt_index.hh)
 * instead, for dense meshes: only the leaves a dab reaches are read, and each leaf's vertices get
 * their starting position, normal and per-stroke state the first time a dab gathers them. The
 * results are the same: the starting surface, normals and gathering rules are reproduced.
 */

#include <algorithm>
#include <cmath>
#include <cstring>
#include <optional>
#include <string>

#include "BLI_array.hh"
#include "BLI_index_mask.hh"
#include "BLI_kdopbvh.hh"
#include "BLI_bit_vector.hh"
#include "BLI_kdtree_new.hh"
#include "BLI_listbase.hh"
#include "BLI_math_base.hh"
#include "BLI_math_geom_c.hh"
#include "BLI_math_vector.hh"
#include "BLI_math_vector_c.hh"
#include "BLI_string.hh"
#include "BLI_task.hh"
#include "BLI_utildefines.hh"
#include "BLI_vector.hh"
#include "BLI_virtual_array.hh"

#include "BKE_attribute.hh"
#include "BKE_bvhutils.hh"
#include "BKE_key.hh"
#include "BKE_mesh.hh"
#include "BKE_mesh_mapping.hh"

#include "DEG_depsgraph.hh"

#include "DNA_key_types.h"
#include "DNA_mesh_types.h"

#include "agent_py_module.hh"
#include "agent_py_util.hh"
#include "agent_sculpt_index.hh"

namespace blender::agent {

/* -------------------------------------------------------------------- */
/** \name Settings
 * \{ */

enum class Brush : int8_t {
  Draw,
  Clay,
  ClayStrips,
  Inflate,
  Crease,
  Pinch,
  Smooth,
  Flatten,
  Fill,
  Scrape,
  Grab,
  SnakeHook,
  Layer,
  Mask,
};

enum class Falloff : int8_t { Smooth, Sphere, Root, Sharp, Linear, Constant };

template<typename T> struct Named {
  const char *name;
  T value;
};

static constexpr Named<Brush> BRUSHES[] = {
    {"DRAW", Brush::Draw},
    {"CLAY", Brush::Clay},
    {"CLAY_STRIPS", Brush::ClayStrips},
    {"INFLATE", Brush::Inflate},
    {"CREASE", Brush::Crease},
    {"PINCH", Brush::Pinch},
    {"SMOOTH", Brush::Smooth},
    {"FLATTEN", Brush::Flatten},
    {"FILL", Brush::Fill},
    {"SCRAPE", Brush::Scrape},
    {"GRAB", Brush::Grab},
    {"SNAKE_HOOK", Brush::SnakeHook},
    {"LAYER", Brush::Layer},
    {"MASK", Brush::Mask},
};

static constexpr Named<Falloff> FALLOFFS[] = {
    {"SMOOTH", Falloff::Smooth},
    {"SPHERE", Falloff::Sphere},
    {"ROOT", Falloff::Root},
    {"SHARP", Falloff::Sharp},
    {"LINEAR", Falloff::Linear},
    {"CONSTANT", Falloff::Constant},
};

template<typename T, size_t N>
static std::optional<T> lookup(const Named<T> (&table)[N], const char *name)
{
  for (const Named<T> &item : table) {
    if (std::strcmp(item.name, name) == 0) {
      return item.value;
    }
  }
  return std::nullopt;
}

template<typename T, size_t N> static std::string names_of(const Named<T> (&table)[N])
{
  std::string result;
  for (const Named<T> &item : table) {
    result += result.empty() ? "" : ", ";
    result += item.name;
  }
  return result;
}

/** Height of the CLAY target plane above the area centre, as a fraction of the radius. */
static constexpr float CLAY_PLANE_OFFSET = 0.15f;
/** LAYER: highest displacement in one stroke, as a fraction of `strength * radius`. */
static constexpr float LAYER_HEIGHT = 0.2f;
/** PINCH / CREASE: fraction of the distance to the centre covered per dab at full strength. */
static constexpr float PINCH_RATE = 0.25f;
/** Upper bound on dabs per stroke (times symmetry passes), against runaway spacing. */
static constexpr int64_t MAX_DABS = 100000;

struct StrokeSettings {
  Brush brush;
  Falloff falloff;
  float radius;
  float strength;
  float spacing;
  float normal_radius;
  bool front_faces_only;
  bool use_mask;
  bool invert;
  /** Bit 0: X, bit 1: Y, bit 2: Z (object space). */
  int symmetry;
};

static float falloff_value(const Falloff falloff, const float t)
{
  if (!(t < 1.0f)) {
    return 0.0f;
  }
  const float x = std::max(t, 0.0f);
  switch (falloff) {
    case Falloff::Smooth:
      return 1.0f - x * x * (3.0f - 2.0f * x);
    case Falloff::Sphere:
      return std::sqrt(1.0f - x * x);
    case Falloff::Root:
      return 1.0f - std::sqrt(x);
    case Falloff::Sharp:
      return (1.0f - x) * (1.0f - x);
    case Falloff::Linear:
      return 1.0f - x;
    case Falloff::Constant:
      return 1.0f;
  }
  return 0.0f;
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Stroke resampling
 * \{ */

struct Dab {
  float3 center;
  float pressure;
  /** Direction of travel (zero for a single-point stroke). */
  float3 direction;
};

static float stroke_length(const Span<float3> points)
{
  float length = 0.0f;
  for (int i = 0; i + 1 < points.size(); i++) {
    length += math::distance(points[i], points[i + 1]);
  }
  return length;
}

/**
 * Dabs every \a step along the polyline, starting at its first point. With \a include_end the
 * last point gets a dab too (brushes that follow the stroke must end exactly there).
 */
static Vector<Dab> resample(const Span<float3> points,
                            const Span<float> pressure,
                            const float step,
                            const bool include_end)
{
  auto pressure_at = [&](const int i) { return pressure.is_empty() ? 1.0f : pressure[i]; };
  float3 direction(0.0f);
  for (int i = 0; i + 1 < points.size(); i++) {
    if (math::distance(points[i], points[i + 1]) > 0.0f) {
      direction = math::normalize(points[i + 1] - points[i]);
      break;
    }
  }
  Vector<Dab> dabs;
  dabs.append({points[0], pressure_at(0), direction});
  /* Tolerance so a stroke whose length is a multiple of the step ends on a dab. */
  const float tolerance = step * 1e-4f;
  float since_last = 0.0f;
  for (int i = 0; i + 1 < points.size(); i++) {
    const float3 a = points[i], b = points[i + 1];
    const float length = math::distance(a, b);
    if (length <= 0.0f) {
      continue;
    }
    direction = (b - a) / length;
    float last = -since_last;
    for (int k = 1;; k++) {
      const float s = k * step - since_last;
      if (s > length + tolerance) {
        break;
      }
      const float f = std::min(s / length, 1.0f);
      dabs.append({math::interpolate(a, b, f),
                   math::interpolate(pressure_at(i), pressure_at(i + 1), f),
                   direction});
      last = s;
    }
    since_last = length - last;
  }
  if (include_end && points.size() > 1 &&
      math::distance(dabs.last().center, points.last()) > tolerance)
  {
    dabs.append({points.last(), pressure_at(int(points.size()) - 1), direction});
  }
  return dabs;
}

static float3 mirror(const float3 &v, const int pass)
{
  return {(pass & 1) ? -v.x : v.x, (pass & 2) ? -v.y : v.y, (pass & 4) ? -v.z : v.z};
}

/** The symmetry passes: the stroke itself first, then each mirror combination enabled. */
static Vector<int> symmetry_passes(const int symmetry)
{
  Vector<int> passes;
  for (int pass = 0; pass < 8; pass++) {
    if ((pass & ~symmetry) == 0) {
      passes.append(pass);
    }
  }
  return passes;
}

/**
 * Strength factor for a dab whose mirrored copies overlap it: one over the summed overlap of the
 * passes, as Blender's "symmetry feathering" does. A dab on the mirror plane is applied once per
 * pass at the same place; without this it would act twice as strongly there.
 */
static float symmetry_feather(const float3 &center, const Span<int> passes, const float radius)
{
  float overlap = 0.0f;
  for (const int pass : passes) {
    const float distance = math::distance(center, mirror(center, pass));
    overlap += std::max(0.0f, (2.0f * radius - distance) / (2.0f * radius));
  }
  return overlap > 0.0f ? 1.0f / overlap : 1.0f;
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Brushes
 * \{ */

/**
 * A stroke on the persistent index. Each vertex a dab gathers gets a slot (`SculptIndex::slot`)
 * in this snapshot, a leaf's vertices at a time, before any dab can move it: what the whole-mesh
 * path keeps for every vertex, kept here for the vertices the stroke reaches.
 */
struct IndexedSurface {
  SculptIndex &index;
  OffsetIndices<int> faces;
  Span<int> corner_verts;
  /** For vertex normals (empty when the brush needs none). */
  GroupedSpan<int> vert_to_face;
  /** The mesh's triangles, from before the stroke, for n-gons (empty without n-gons). */
  Span<int3> corner_tris;
  /**
   * Where quads choose their diagonal, as `Mesh::corner_tris` did before the stroke: the mesh
   * positions when a shape key is sculpted; empty when the mesh positions are (the snapshot).
   */
  Span<float3> split_positions;
  bool need_normals = false;
  /** MASK: the mask being painted, whose starting values are kept. */
  Span<float> mask_source;

  /* By slot. */
  Vector<int> verts;
  Vector<float3> start;
  Vector<float3> normal;
  Vector<float> layer_height;
  Vector<float> mask_start;
  Vector<int> seen;

  /** The leaves snapshotted, and their slots. */
  BitVector<> leaf_done;
  Vector<int> leaves;
  Vector<IndexRange> leaf_slots;
  /** Reused by each dab. */
  Vector<int> dab_leaves;
};

struct StrokeData {
  const StrokeSettings &settings;
  /** The positions being sculpted (mesh positions or a key block's data). */
  MutableSpan<float3> positions;
  /** Whole-mesh path: the positions when the stroke started. */
  Span<float3> start;
  /** Whole-mesh path: vertex normals of the starting positions. */
  Span<float3> normals;
  /** `.sculpt_mask`, empty when absent or not used. */
  Span<float> mask;
  /** The mask being painted by the MASK brush. */
  MutableSpan<float> mask_write;
  /** Whole-mesh path: over the starting positions. */
  const KDTreeNew<float3> *kdtree;
  /** Whole-mesh path: for snapping dab centres; null for brushes that follow the stroke. */
  const bke::BVHTreeFromMesh *bvh;
  GroupedSpan<int> vert_to_edge;
  Span<int2> edges;
  /** Whole-mesh path, LAYER: displacement reached so far by each vertex. */
  MutableSpan<float> layer_height;
  float sign;
  /** The indexed path's snapshot; null on the whole-mesh path. */
  IndexedSurface *indexed;
};

/** Where \a v was when the stroke started. */
static float3 start_of(const StrokeData &d, const int v)
{
  if (d.indexed != nullptr) {
    const int slot = d.indexed->index.slot[v];
    /* Without a slot no dab has gathered the vertex, so none has moved it. */
    return slot >= 0 ? d.indexed->start[slot] : d.positions[v];
  }
  return d.start[v];
}

/** The starting normal of a gathered vertex. */
static const float3 &normal_of(const StrokeData &d, const int v)
{
  return d.indexed != nullptr ? d.indexed->normal[d.indexed->index.slot[v]] : d.normals[v];
}

/** LAYER: the displacement a gathered vertex has reached. */
static float &layer_height_of(const StrokeData &d, const int v)
{
  return d.indexed != nullptr ? d.indexed->layer_height[d.indexed->index.slot[v]] :
                                d.layer_height[v];
}

/** Buffers reused from dab to dab. */
struct Scratch {
  Vector<int> verts;
  Vector<float> dist;
  Vector<float3> translations;
  Array<int> seen;
  int seen_id = 0;
};

static float3 snap_to_surface(const bke::BVHTreeFromMesh &bvh, const float3 &co)
{
  BVHTreeNearest nearest;
  nearest.index = -1;
  nearest.dist_sq = std::numeric_limits<float>::max();
  BLI_bvhtree_find_nearest(
      bvh.tree, co, &nearest, bvh.nearest_callback, const_cast<bke::BVHTreeFromMesh *>(&bvh));
  return nearest.index == -1 ? co : float3(nearest.co);
}

/* -------------------------------------------------------------------- */
/** \name The indexed path's snapshot and surface
 * \{ */

/** Give \a v a slot, unless it has one: where it is now is where the stroke found it. */
static void snapshot_vert(const StrokeData &d, const int v)
{
  IndexedSurface &s = *d.indexed;
  int &slot = s.index.slot[v];
  if (slot >= 0) {
    return;
  }
  slot = int(s.verts.size());
  s.verts.append(v);
  s.start.append(d.positions[v]);
  s.layer_height.append(0.0f);
  s.seen.append(0);
  if (!s.mask_source.is_empty()) {
    s.mask_start.append(s.mask_source[v]);
  }
}

/** A face's normal over the starting positions, as `bke::mesh::normals_calc_faces` gives it. */
static float3 start_face_normal(const StrokeData &d, const Span<int> face_verts)
{
  /* Newell's method, as `normal_calc_ngon`. */
  float3 normal(0.0f);
  float3 prev = start_of(d, face_verts.last());
  for (const int vert : face_verts) {
    const float3 curr = start_of(d, vert);
    add_newell_cross_v3_v3v3(normal, prev, curr);
    prev = curr;
  }
  if (normalize_v3(normal) == 0.0f) {
    normal[2] = 1.0f;
  }
  return normal;
}

/** A vertex normal over the starting positions, as `bke::mesh::normals_calc_verts` gives it. */
static float3 start_vert_normal(const StrokeData &d, const int v)
{
  const IndexedSurface &s = *d.indexed;
  const float3 position = start_of(d, v);
  const Span<int> vert_faces = s.vert_to_face[v];
  if (vert_faces.is_empty()) {
    return math::normalize(position);
  }
  float3 normal(0.0f);
  for (const int face : vert_faces) {
    const int2 adjacent = bke::mesh::face_find_adjacent_verts(s.faces[face], s.corner_verts, v);
    const float3 dir_prev = math::normalize(start_of(d, adjacent[0]) - position);
    const float3 dir_next = math::normalize(start_of(d, adjacent[1]) - position);
    const float factor = math::safe_acos_approx(math::dot(dir_prev, dir_next));
    normal += start_face_normal(d, s.corner_verts.slice(s.faces[face])) * factor;
  }
  return math::normalize(normal);
}

/** Normals for the slots in \a slots, once all of them exist. */
static void snapshot_normals(const StrokeData &d, const IndexRange slots)
{
  IndexedSurface &s = *d.indexed;
  if (!s.need_normals || slots.is_empty()) {
    return;
  }
  s.normal.resize(s.verts.size());
  threading::parallel_for(slots, 256, [&](const IndexRange range) {
    for (const int64_t slot : range) {
      s.normal[slot] = start_vert_normal(d, s.verts[slot]);
    }
  });
}

/** The indexed path's #gather: leaves near the sphere, then their vertices in it. */
static void gather_indexed(const StrokeData &d,
                           const float3 &center,
                           const float radius,
                           Scratch &tmp)
{
  IndexedSurface &s = *d.indexed;
  const Span<bke::pbvh::MeshNode> nodes = s.index.nodes();
  s.dab_leaves.clear();
  s.index.foreach_leaf_in_sphere(
      center, radius, [&](const int leaf) { s.dab_leaves.append(leaf); });
  const int64_t first_new = s.verts.size();
  for (const int leaf : s.dab_leaves) {
    if (s.leaf_done[leaf]) {
      continue;
    }
    s.leaf_done[leaf].set();
    const int64_t first = s.verts.size();
    for (const int v : nodes[leaf].verts()) {
      snapshot_vert(d, v);
    }
    s.leaves.append(leaf);
    s.leaf_slots.append(IndexRange::from_begin_end(first, s.verts.size()));
  }
  /* As `KDTreeNew::foreach_in_radius` tests its points. */
  const float radius_sq = radius * radius;
  tmp.verts.clear();
  for (const int leaf : s.dab_leaves) {
    for (const int v : nodes[leaf].verts()) {
      if (math::distance_squared(center, start_of(d, v)) <= radius_sq) {
        tmp.verts.append(v);
      }
    }
  }
  for (const int v : s.index.loose_verts) {
    if (math::distance_squared(center, start_of(d, v)) <= radius_sq) {
      snapshot_vert(d, v);
      tmp.verts.append(v);
    }
  }
  snapshot_normals(d, IndexRange::from_begin_end(first_new, s.verts.size()));
}

/** The indexed path's #snap_to_surface: the nearest point of the starting surface. */
static float3 snap_indexed(const StrokeData &d, const float3 &co)
{
  const IndexedSurface &s = *d.indexed;
  const Span<bke::pbvh::MeshNode> nodes = s.index.nodes();
  float best_sq = std::numeric_limits<float>::max();
  float3 best = co;
  /* As the corner triangle BVH's nearest-point callback. */
  auto try_tri = [&](const int c0, const int c1, const int c2) {
    const float3 a = start_of(d, s.corner_verts[c0]);
    const float3 b = start_of(d, s.corner_verts[c1]);
    const float3 c = start_of(d, s.corner_verts[c2]);
    float3 nearest;
    closest_on_tri_to_point_v3(nearest, co, a, b, c);
    const float dist_sq = len_squared_v3v3(co, nearest);
    if (dist_sq < best_sq) {
      best_sq = dist_sq;
      best = nearest;
    }
  };
  auto split_position = [&](const int corner) {
    const int vert = s.corner_verts[corner];
    return s.split_positions.is_empty() ? start_of(d, vert) : s.split_positions[vert];
  };
  s.index.foreach_leaf_nearest(co, [&](const int leaf, const float /*best*/) {
    for (const int face : nodes[leaf].faces()) {
      const IndexRange corners = s.faces[face];
      const int f = int(corners.start());
      switch (corners.size()) {
        case 3:
          try_tri(f, f + 1, f + 2);
          break;
        case 4:
          /* As `mesh_calc_tessellation_for_face_impl` splits a quad. */
          if (is_quad_flip_v3_first_third_fast(split_position(f),
                                               split_position(f + 1),
                                               split_position(f + 2),
                                               split_position(f + 3)))
          {
            try_tri(f, f + 1, f + 3);
            try_tri(f + 1, f + 2, f + 3);
          }
          else {
            try_tri(f, f + 1, f + 2);
            try_tri(f, f + 2, f + 3);
          }
          break;
        default:
          for (const int3 &tri :
               s.corner_tris.slice(bke::mesh::face_triangles_range(s.faces, face)))
          {
            try_tri(tri[0], tri[1], tri[2]);
          }
          break;
      }
    }
    return best_sq;
  });
  return best;
}

/** \} */

/** Vertices whose starting position lies within \a radius of \a center, in index order. */
static void gather(const StrokeData &d, const float3 &center, const float radius, Scratch &tmp)
{
  if (d.indexed != nullptr) {
    gather_indexed(d, center, radius, tmp);
  }
  else {
    tmp.verts.clear();
    d.kdtree->foreach_in_radius(center, radius, [&](const int index, const float /*dist_sq*/) {
      tmp.verts.append(index);
    });
  }
  /* Sorted so sums do not depend on the tree's layout. */
  std::sort(tmp.verts.begin(), tmp.verts.end());
}

static float3 snap(const StrokeData &d, const float3 &co)
{
  return d.indexed != nullptr ? snap_indexed(d, co) : snap_to_surface(*d.bvh, co);
}

/** Distances of the gathered vertices to \a center, from where they are now or (for brushes
 * that pick their vertices once, like GRAB) from where the stroke found them. */
static void measure(const StrokeData &d,
                    const float3 &center,
                    Scratch &tmp,
                    const bool from_start = false)
{
  tmp.dist.resize(tmp.verts.size());
  threading::parallel_for(tmp.verts.index_range(), 2048, [&](const IndexRange range) {
    for (const int64_t k : range) {
      const int v = tmp.verts[k];
      tmp.dist[k] = math::distance(from_start ? start_of(d, v) : d.positions[v], center);
    }
  });
}

struct Plane {
  float3 center;
  float3 normal;
};

/**
 * Falloff-weighted average position and normal of the vertices within
 * `radius * normal_radius` (falling back to the full radius).
 */
static std::optional<Plane> area_plane(const StrokeData &d, const Scratch &tmp)
{
  const StrokeSettings &s = d.settings;
  for (const float scale : {s.normal_radius, 1.0f}) {
    const float r = s.radius * scale;
    float3 normal(0.0f), center(0.0f);
    float weight_sum = 0.0f;
    for (const int64_t k : tmp.verts.index_range()) {
      const float w = falloff_value(s.falloff, tmp.dist[k] / r);
      if (w <= 0.0f) {
        continue;
      }
      const int v = tmp.verts[k];
      normal += normal_of(d, v) * w;
      center += d.positions[v] * w;
      weight_sum += w;
    }
    if (weight_sum > 0.0f && math::length_squared(normal) > 1e-20f) {
      return Plane{center / weight_sum, math::normalize(normal)};
    }
  }
  return std::nullopt;
}

/** Mask, front-face test and falloff for one vertex at normalized distance \a t. */
static float vertex_factor(const StrokeData &d,
                           const int v,
                           const float t,
                           const std::optional<Plane> &plane)
{
  float f = falloff_value(d.settings.falloff, t);
  if (f <= 0.0f) {
    return 0.0f;
  }
  if (d.settings.front_faces_only && plane && math::dot(normal_of(d, v), plane->normal) <= 0.0f)
  {
    return 0.0f;
  }
  if (!d.mask.is_empty()) {
    f *= 1.0f - std::clamp(d.mask[v], 0.0f, 1.0f);
  }
  return f;
}

static float3 any_perpendicular(const float3 &n)
{
  const float3 axis = std::abs(n.x) < 0.9f ? float3(1.0f, 0.0f, 0.0f) : float3(0.0f, 1.0f, 0.0f);
  return math::normalize(math::cross(n, axis));
}

static float3 neighbor_average(const StrokeData &d, const int v)
{
  const Span<int> edges = d.vert_to_edge[v];
  if (edges.is_empty()) {
    return d.positions[v];
  }
  float3 sum(0.0f);
  for (const int e : edges) {
    const int2 edge = d.edges[e];
    sum += d.positions[edge[0] == v ? edge[1] : edge[0]];
  }
  return sum / float(edges.size());
}

static void apply_translations(const StrokeData &d, const Scratch &tmp)
{
  threading::parallel_for(tmp.verts.index_range(), 2048, [&](const IndexRange range) {
    for (const int64_t k : range) {
      d.positions[tmp.verts[k]] += tmp.translations[k];
    }
  });
}

/** One dab of a brush that works in place (everything except GRAB, SNAKE_HOOK and MASK). */
static void dab_in_place(StrokeData &d,
                         const float3 &center,
                         const float pressure,
                         const float3 &direction,
                         Scratch &tmp)
{
  const StrokeSettings &s = d.settings;
  const float r = s.radius;
  const bool strips = s.brush == Brush::ClayStrips;
  gather(d, center, r * (strips ? 1.5f : 1.25f), tmp);
  if (tmp.verts.is_empty()) {
    return;
  }
  measure(d, center, tmp);
  const std::optional<Plane> plane = area_plane(d, tmp);
  if (!plane) {
    return;
  }
  const float3 n = plane->normal;

  /* CLAY_STRIPS: a square footprint aligned with the stroke. */
  float3 x_axis = direction - n * math::dot(direction, n);
  x_axis = math::length_squared(x_axis) > 1e-12f ? math::normalize(x_axis) : any_perpendicular(n);
  const float3 y_axis = math::cross(n, x_axis);

  const float amount = s.strength * pressure;
  const float step = amount * r * s.spacing;
  const float sign = d.sign;
  const float3 clay_point = plane->center + n * (sign * r * CLAY_PLANE_OFFSET);
  const bool fill_mode = (s.brush == Brush::Fill) != s.invert;
  const float layer_cap = s.strength * r * LAYER_HEIGHT * pressure;

  tmp.translations.resize(tmp.verts.size());
  threading::parallel_for(tmp.verts.index_range(), 1024, [&](const IndexRange range) {
    for (const int64_t k : range) {
      const int v = tmp.verts[k];
      const float3 &co = d.positions[v];
      float t = tmp.dist[k] / r;
      if (strips) {
        const float3 local = co - center;
        t = std::max(std::abs(math::dot(local, x_axis)), std::abs(math::dot(local, y_axis))) / r;
      }
      const float f = vertex_factor(d, v, t, plane);
      float3 offset(0.0f);
      if (f > 0.0f) {
        const float3 to_center = co - center;
        const float3 tangential = to_center - n * math::dot(to_center, n);
        const float pinch = std::min(1.0f, PINCH_RATE * amount * f);
        switch (s.brush) {
          case Brush::Draw:
            offset = n * (sign * step * f);
            break;
          case Brush::Inflate:
            offset = normal_of(d, v) * (sign * step * f);
            break;
          case Brush::Clay:
          case Brush::ClayStrips: {
            /* Build up towards a plane just above the surface, never past it. */
            const float below = -math::dot(co - clay_point, n) * sign;
            if (below > 0.0f) {
              offset = n * (sign * std::min(below, step * f));
            }
            break;
          }
          case Brush::Crease:
            offset = n * (sign * step * f) - tangential * pinch;
            break;
          case Brush::Pinch:
            offset = tangential * (-sign * pinch);
            break;
          case Brush::Smooth:
            offset = (neighbor_average(d, v) - co) * (sign * std::min(1.0f, amount * f));
            break;
          case Brush::Flatten:
            offset = n * (-math::dot(co - plane->center, n) * sign * std::min(1.0f, amount * f));
            break;
          case Brush::Fill:
          case Brush::Scrape: {
            const float height = math::dot(co - plane->center, n);
            if (fill_mode ? height < 0.0f : height > 0.0f) {
              offset = n * (-height * std::min(1.0f, amount * f));
            }
            break;
          }
          case Brush::Layer: {
            float &reached = layer_height_of(d, v);
            const float target = std::min(layer_cap * f, reached + step * f);
            if (target > reached) {
              offset = normal_of(d, v) * (sign * (target - reached));
              reached = target;
            }
            break;
          }
          case Brush::Grab:
          case Brush::SnakeHook:
          case Brush::Mask:
            break;
        }
      }
      tmp.translations[k] = offset;
    }
  });
  apply_translations(d, tmp);
}

static void dab_mask(StrokeData &d, const float3 &center, const float pressure, Scratch &tmp)
{
  const StrokeSettings &s = d.settings;
  gather(d, center, s.radius * 1.25f, tmp);
  if (tmp.verts.is_empty()) {
    return;
  }
  measure(d, center, tmp);
  const std::optional<Plane> plane = s.front_faces_only ? area_plane(d, tmp) : std::nullopt;
  const float amount = s.strength * pressure * d.sign;
  threading::parallel_for(tmp.verts.index_range(), 2048, [&](const IndexRange range) {
    for (const int64_t k : range) {
      const int v = tmp.verts[k];
      float f = falloff_value(s.falloff, tmp.dist[k] / s.radius);
      if (f > 0.0f && s.front_faces_only && plane &&
          math::dot(normal_of(d, v), plane->normal) <= 0.0f)
      {
        f = 0.0f;
      }
      if (f > 0.0f) {
        d.mask_write[v] = std::clamp(d.mask_write[v] + amount * f, 0.0f, 1.0f);
      }
    }
  });
}

/** GRAB: the vertices around \a first move by \a delta, weighted by the falloff. */
static void grab(
    StrokeData &d, const float3 &first, const float3 &delta, const float pressure, Scratch &tmp)
{
  const StrokeSettings &s = d.settings;
  gather(d, first, s.radius * 1.25f, tmp);
  if (tmp.verts.is_empty()) {
    return;
  }
  /* Each symmetry pass grabs what was under its brush when the stroke started, so passes that
   * overlap add up as their feathered strengths intend. */
  measure(d, first, tmp, true);
  const std::optional<Plane> plane = s.front_faces_only ? area_plane(d, tmp) : std::nullopt;
  const float amount = s.strength * pressure;
  tmp.translations.resize(tmp.verts.size());
  threading::parallel_for(tmp.verts.index_range(), 2048, [&](const IndexRange range) {
    for (const int64_t k : range) {
      const float f = vertex_factor(d, tmp.verts[k], tmp.dist[k] / s.radius, plane);
      tmp.translations[k] = delta * std::min(1.0f, amount * f);
    }
  });
  apply_translations(d, tmp);
}

/**
 * SNAKE_HOOK: the vertices around \a from follow the brush to \a to. Vertices dragged along on
 * earlier steps (\a hooked) stay candidates although they left their starting neighborhood.
 */
static void snake_hook(StrokeData &d,
                       const float3 &from,
                       const float3 &to,
                       const float pressure,
                       Vector<int> &hooked,
                       Scratch &tmp)
{
  const StrokeSettings &s = d.settings;
  gather(d, from, s.radius * 1.25f, tmp);
  /* Every vertex here was gathered, so on the indexed path has a slot. */
  auto seen = [&](const int v) -> int & {
    return d.indexed != nullptr ? d.indexed->seen[d.indexed->index.slot[v]] : tmp.seen[v];
  };
  tmp.seen_id++;
  for (const int v : tmp.verts) {
    seen(v) = tmp.seen_id;
  }
  for (const int v : hooked) {
    if (seen(v) != tmp.seen_id) {
      seen(v) = tmp.seen_id;
      tmp.verts.append(v);
    }
  }
  if (tmp.verts.is_empty()) {
    return;
  }
  std::sort(tmp.verts.begin(), tmp.verts.end());
  measure(d, from, tmp);
  const std::optional<Plane> plane = s.front_faces_only ? area_plane(d, tmp) : std::nullopt;
  const float amount = s.strength * pressure;
  const float3 delta = to - from;
  tmp.translations.resize(tmp.verts.size());
  threading::parallel_for(tmp.verts.index_range(), 2048, [&](const IndexRange range) {
    for (const int64_t k : range) {
      const float f = vertex_factor(d, tmp.verts[k], tmp.dist[k] / s.radius, plane);
      tmp.translations[k] = delta * std::min(1.0f, amount * f);
    }
  });
  hooked.clear();
  for (const int64_t k : tmp.verts.index_range()) {
    if (math::length_squared(tmp.translations[k]) > 0.0f) {
      hooked.append(tmp.verts[k]);
    }
  }
  apply_translations(d, tmp);
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Stroke
 * \{ */

struct StrokeInput {
  StrokeSettings settings;
  Array<float3> points;
  Array<float> pressure;
};

struct StrokeTargets {
  /** Sculpted in place. */
  MutableSpan<float3> positions;
  /** Whether those are the mesh positions (not a shape key's data). */
  bool mesh_positions = true;
  /** Receive the same translations: the mesh positions under the basis key, dependent keys. */
  Vector<MutableSpan<float3>> followers;
  Span<float> mask;
  MutableSpan<float> mask_write;
};

struct StrokeResult {
  int64_t dabs = 0;
  int64_t verts_moved = 0;
  float max_displacement = 0.0f;
};

/** Run the dabs of \a dabs on \a d. */
static void run_dabs(StrokeData &d,
                     const StrokeInput &input,
                     const Span<Dab> dabs,
                     const int verts_num,
                     Scratch &tmp)
{
  const StrokeSettings &s = input.settings;
  const Vector<int> passes = symmetry_passes(s.symmetry);
  /* LAYER raises toward a fixed height, so overlapping passes do not add up. */
  auto feather = [&](const float3 &center) {
    return s.brush == Brush::Layer ? 1.0f : symmetry_feather(center, passes, s.radius);
  };

  if (s.brush == Brush::Grab) {
    const float3 delta = input.points.last() - input.points.first();
    const float pressure = (input.pressure.is_empty() ? 1.0f : input.pressure.first()) *
                           feather(input.points.first());
    for (const int pass : passes) {
      grab(d, mirror(input.points.first(), pass), mirror(delta, pass), pressure, tmp);
    }
  }
  else if (s.brush == Brush::SnakeHook) {
    if (d.indexed == nullptr) {
      tmp.seen.reinitialize(verts_num);
      tmp.seen.fill(0);
    }
    Array<Vector<int>> hooked(8);
    for (int i = 1; i < dabs.size(); i++) {
      const float pressure = dabs[i].pressure * feather(dabs[i].center);
      for (const int pass : passes) {
        snake_hook(d,
                   mirror(dabs[i - 1].center, pass),
                   mirror(dabs[i].center, pass),
                   pressure,
                   hooked[pass],
                   tmp);
      }
    }
  }
  else {
    for (const Dab &dab : dabs) {
      const float pressure = dab.pressure * feather(dab.center);
      for (const int pass : passes) {
        const float3 center = snap(d, mirror(dab.center, pass));
        if (s.brush == Brush::Mask) {
          dab_mask(d, center, pressure, tmp);
        }
        else {
          dab_in_place(d, center, pressure, mirror(dab.direction, pass), tmp);
        }
      }
    }
  }
}

/** The whole-mesh path: every vertex is captured, and searched with a KD-tree and a BVH. */
static StrokeResult run_stroke(const Mesh &mesh, const StrokeInput &input, StrokeTargets &targets)
{
  const StrokeSettings &s = input.settings;
  const bool follows_stroke = ELEM(s.brush, Brush::Grab, Brush::SnakeHook);
  const Vector<Dab> dabs = resample(
      input.points, input.pressure, s.radius * s.spacing, follows_stroke);

  const Array<float3> start(targets.positions.as_span());
  const OffsetIndices<int> faces = mesh.faces();
  const Span<int> corner_verts = mesh.corner_verts();

  Array<float3> normals;
  if (!follows_stroke || s.front_faces_only) {
    Array<float3> face_normals(faces.size());
    bke::mesh::normals_calc_faces(start, faces, corner_verts, face_normals);
    normals.reinitialize(start.size());
    bke::mesh::normals_calc_verts(
        start, faces, corner_verts, mesh.vert_to_face_map(), face_normals, normals);
  }

  const KDTreeNew<float3> kdtree(start.as_span());

  std::optional<bke::BVHTreeFromMesh> bvh;
  if (!follows_stroke) {
    bvh.emplace(bke::bvhtree_from_mesh_corner_tris_ex(
        start, faces, corner_verts, mesh.corner_tris(), IndexMask(faces.size())));
  }

  Array<int> edge_offsets, edge_indices;
  GroupedSpan<int> vert_to_edge;
  if (s.brush == Brush::Smooth) {
    vert_to_edge = bke::mesh::build_vert_to_edge_map(
        mesh.edges(), mesh.verts_num, edge_offsets, edge_indices);
  }
  Array<float> layer_height(s.brush == Brush::Layer ? mesh.verts_num : 0, 0.0f);
  const Array<float> mask_start = s.brush == Brush::Mask ?
                                      Array<float>(targets.mask_write.as_span()) :
                                      Array<float>();

  StrokeData d{s,
               targets.positions,
               start,
               normals,
               targets.mask,
               targets.mask_write,
               &kdtree,
               bvh ? &*bvh : nullptr,
               vert_to_edge,
               mesh.edges(),
               layer_height,
               s.invert ? -1.0f : 1.0f,
               nullptr};
  Scratch tmp;
  run_dabs(d, input, dabs, mesh.verts_num, tmp);

  StrokeResult result;
  result.dabs = dabs.size();
  if (s.brush == Brush::Mask) {
    for (const int64_t v : mask_start.index_range()) {
      const float change = std::abs(targets.mask_write[v] - mask_start[v]);
      if (change > 0.0f) {
        result.verts_moved++;
        result.max_displacement = std::max(result.max_displacement, change);
      }
    }
    return result;
  }
  for (const int64_t v : start.index_range()) {
    const float3 delta = targets.positions[v] - start[v];
    if (delta == float3(0.0f)) {
      continue;
    }
    result.verts_moved++;
    result.max_displacement = std::max(result.max_displacement, math::length(delta));
    for (MutableSpan<float3> follower : targets.followers) {
      follower[v] += delta;
    }
  }
  return result;
}

/**
 * The indexed path: the same stroke, reading only the leaves of \a index the dabs reach. The
 * caller holds the index's mutex and has made its bounds describe `targets.positions`.
 */
static StrokeResult run_stroke_indexed(const Mesh &mesh,
                                       const StrokeInput &input,
                                       StrokeTargets &targets,
                                       SculptIndex &index)
{
  const StrokeSettings &s = input.settings;
  const bool follows_stroke = ELEM(s.brush, Brush::Grab, Brush::SnakeHook);
  const Vector<Dab> dabs = resample(
      input.points, input.pressure, s.radius * s.spacing, follows_stroke);

  IndexedSurface surface{index};
  surface.faces = mesh.faces();
  surface.corner_verts = mesh.corner_verts();
  surface.need_normals = !follows_stroke || s.front_faces_only;
  if (surface.need_normals) {
    surface.vert_to_face = mesh.vert_to_face_map();
  }
  if (index.has_ngons && !follows_stroke) {
    /* Before any dab: tessellated from the positions the stroke starts from. */
    surface.corner_tris = mesh.corner_tris();
  }
  if (!targets.mesh_positions) {
    surface.split_positions = mesh.vert_positions();
  }
  if (s.brush == Brush::Mask) {
    surface.mask_source = targets.mask_write;
  }
  surface.leaf_done.resize(index.nodes().size(), false);

  StrokeData d{s,
               targets.positions,
               {},
               {},
               targets.mask,
               targets.mask_write,
               nullptr,
               nullptr,
               s.brush == Brush::Smooth ? index.vert_to_edge(mesh) : GroupedSpan<int>(),
               mesh.edges(),
               {},
               s.invert ? -1.0f : 1.0f,
               &surface};
  Scratch tmp;
  run_dabs(d, input, dabs, mesh.verts_num, tmp);

  StrokeResult result;
  result.dabs = dabs.size();
  Vector<int> moved_leaves;
  Vector<int> moved_verts;
  if (s.brush == Brush::Mask) {
    for (const int64_t slot : surface.verts.index_range()) {
      const float change = std::abs(targets.mask_write[surface.verts[slot]] -
                                    surface.mask_start[slot]);
      if (change > 0.0f) {
        result.verts_moved++;
        result.max_displacement = std::max(result.max_displacement, change);
      }
    }
  }
  else {
    for (const int64_t slot : surface.verts.index_range()) {
      const int v = surface.verts[slot];
      const float3 delta = targets.positions[v] - surface.start[slot];
      if (delta == float3(0.0f)) {
        continue;
      }
      result.verts_moved++;
      result.max_displacement = std::max(result.max_displacement, math::length(delta));
      moved_verts.append(v);
      for (MutableSpan<float3> follower : targets.followers) {
        follower[v] += delta;
      }
    }
    for (const int64_t i : surface.leaves.index_range()) {
      for (const int64_t slot : surface.leaf_slots[i]) {
        if (targets.positions[surface.verts[slot]] != surface.start[slot]) {
          moved_leaves.append(surface.leaves[i]);
          break;
        }
      }
    }
  }
  for (const int v : surface.verts) {
    index.slot[v] = -1;
  }
  if (!moved_verts.is_empty()) {
    index.update_after_edit(targets.positions, moved_leaves, moved_verts);
  }
  return result;
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Python entry point
 * \{ */

static bool finite_positive(const float v)
{
  return std::isfinite(v) && v > 0.0f;
}

static bool finite3(const float3 &v)
{
  return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

static std::optional<int> parse_symmetry(const char *text)
{
  int symmetry = 0;
  for (const char *c = text; *c; c++) {
    switch (*c) {
      case 'X':
      case 'x':
        symmetry |= 1;
        break;
      case 'Y':
      case 'y':
        symmetry |= 2;
        break;
      case 'Z':
      case 'z':
        symmetry |= 4;
        break;
      default:
        return std::nullopt;
    }
  }
  return symmetry;
}

PyDoc_STRVAR(
    /* Wrap. */
    py_sculpt_stroke_doc,
    ".. function:: sculpt_stroke(mesh, brush, points, radius, strength, *, pressure=None, "
    "falloff='SMOOTH', spacing=0.2, symmetry='', normal_radius=0.5, front_faces_only=False, "
    "use_mask=True, layer_key=None, invert=False, use_index=False)\n"
    "\n"
    "   Apply a sculpt brush along a stroke, in object space.\n"
    "\n"
    "   :arg mesh: The mesh to sculpt (not in edit mode).\n"
    "   :type mesh: :class:`bpy.types.Mesh`\n"
    "   :arg brush: DRAW, CLAY, CLAY_STRIPS, INFLATE, CREASE, PINCH, SMOOTH, FLATTEN, FILL, "
    "SCRAPE, GRAB, SNAKE_HOOK, LAYER or MASK.\n"
    "   :arg points: Stroke points, float32 buffer of N*3 (object space). GRAB uses the first "
    "and last point only.\n"
    "   :arg radius: Brush radius (object space).\n"
    "   :arg strength: 0..10; the additive brushes move ``strength * pressure * falloff * radius "
    "* spacing`` per dab.\n"
    "   :arg pressure: Optional float32 buffer, one value per point.\n"
    "   :arg falloff: SMOOTH, SPHERE, ROOT, SHARP, LINEAR or CONSTANT.\n"
    "   :arg spacing: Dab spacing as a fraction of the radius (0.01..4).\n"
    "   :arg symmetry: Any of 'X', 'Y', 'Z' (object axes), e.g. 'X' or 'XY'.\n"
    "   :arg normal_radius: Fraction of the radius sampled for the brush normal.\n"
    "   :arg front_faces_only: Skip vertices facing away from the brush normal.\n"
    "   :arg use_mask: Respect the ``.sculpt_mask`` attribute.\n"
    "   :arg layer_key: Shape key to sculpt; None sculpts the basis key when the mesh has keys, "
    "else the positions.\n"
    "   :arg invert: Reverse the brush direction.\n"
    "   :arg use_index: Run on the mesh's persistent index (built on first use, kept between "
    "calls): for dense meshes, where a stroke then reads only what it reaches. Same results.\n"
    "   :return: {'dabs', 'verts_moved', 'max_displacement'} (MASK: vertices whose mask changed "
    "and the largest change).\n"
    "   :rtype: dict\n");
static PyObject *py_sculpt_stroke(PyObject * /*self*/, PyObject *args, PyObject *kw)
{
  PyObject *py_mesh, *py_points, *py_pressure = Py_None;
  const char *brush_name, *falloff_name = "SMOOTH", *symmetry_text = "", *layer_key = nullptr;
  float radius, strength, spacing = 0.2f, normal_radius = 0.5f;
  int front_faces_only = 0, use_mask = 1, invert = 0, use_index = 0;
  static const char *kwlist[] = {"mesh",
                                 "brush",
                                 "points",
                                 "radius",
                                 "strength",
                                 "pressure",
                                 "falloff",
                                 "spacing",
                                 "symmetry",
                                 "normal_radius",
                                 "front_faces_only",
                                 "use_mask",
                                 "layer_key",
                                 "invert",
                                 "use_index",
                                 nullptr};
  if (!PyArg_ParseTupleAndKeywords(args,
                                   kw,
                                   "OsOff|$Osfsfppzpp:sculpt_stroke",
                                   const_cast<char **>(kwlist),
                                   &py_mesh,
                                   &brush_name,
                                   &py_points,
                                   &radius,
                                   &strength,
                                   &py_pressure,
                                   &falloff_name,
                                   &spacing,
                                   &symmetry_text,
                                   &normal_radius,
                                   &front_faces_only,
                                   &use_mask,
                                   &layer_key,
                                   &invert,
                                   &use_index))
  {
    return nullptr;
  }
  Mesh *mesh = mesh_from_py(py_mesh, "mesh");
  if (mesh == nullptr) {
    return nullptr;
  }

  StrokeInput input;
  StrokeSettings &s = input.settings;
  const std::optional<Brush> brush = lookup(BRUSHES, brush_name);
  if (!brush) {
    return value_error("unknown brush '%s'; brushes: %s", brush_name, names_of(BRUSHES).c_str());
  }
  const std::optional<Falloff> falloff = lookup(FALLOFFS, falloff_name);
  if (!falloff) {
    return value_error(
        "unknown falloff '%s'; falloffs: %s", falloff_name, names_of(FALLOFFS).c_str());
  }
  const std::optional<int> symmetry = parse_symmetry(symmetry_text);
  if (!symmetry) {
    return value_error("symmetry '%s' must only contain X, Y and Z", symmetry_text);
  }
  if (!finite_positive(radius)) {
    return value_error("radius must be a positive number");
  }
  if (!std::isfinite(strength) || strength < 0.0f || strength > 10.0f) {
    return value_error("strength must be between 0 and 10");
  }
  if (!std::isfinite(spacing) || spacing < 0.01f || spacing > 4.0f) {
    return value_error("spacing must be between 0.01 and 4 (a fraction of the radius)");
  }
  if (!finite_positive(normal_radius) || normal_radius > 2.0f) {
    return value_error("normal_radius must be in (0, 2]");
  }
  s = {*brush,
       *falloff,
       radius,
       strength,
       spacing,
       normal_radius,
       bool(front_faces_only),
       bool(use_mask),
       bool(invert),
       *symmetry};

  if (mesh->faces_num == 0) {
    return value_error("mesh '%s' has no faces: sculpting needs a surface", mesh->id.name + 2);
  }

  {
    PyBuf points;
    if (!points.acquire(py_points, 'f', 3, "points")) {
      return nullptr;
    }
    if (points.size() % 3 != 0) {
      return value_error("points: expected a multiple of 3 floats, got %lld",
                         (long long)points.size());
    }
    const Span<float> values = points.span<float>();
    input.points.reinitialize(values.size() / 3);
    for (const int64_t i : input.points.index_range()) {
      input.points[i] = float3(values[i * 3], values[i * 3 + 1], values[i * 3 + 2]);
      if (!finite3(input.points[i])) {
        return value_error("points: point %lld is not finite", (long long)i);
      }
    }
  }
  if (py_pressure != Py_None) {
    PyBuf pressure;
    if (!pressure.acquire(py_pressure, 'f', input.points.size(), "pressure")) {
      return nullptr;
    }
    if (pressure.size() != input.points.size()) {
      return value_error("pressure: expected %lld values (one per point), got %lld",
                         (long long)input.points.size(),
                         (long long)pressure.size());
    }
    input.pressure = Array<float>(pressure.span<float>());
    for (const float p : input.pressure) {
      if (!std::isfinite(p) || p < 0.0f) {
        return value_error("pressure: values must be finite and not negative");
      }
    }
  }
  /* In double, and written so NaN and infinity fail: a float-to-int conversion out of range
   * would wrap and let a stroke of unbounded dabs through. */
  const double step = double(radius) * double(spacing);
  if (!(step > 1e-30)) {
    return value_error("radius * spacing is too small to space dabs");
  }
  const double estimated_dabs = (double(stroke_length(input.points)) / step + 2.0) *
                                double(symmetry_passes(s.symmetry).size());
  if (!(estimated_dabs <= double(MAX_DABS))) {
    /* `PyErr_Format` has no floating-point conversions. */
    char count[32];
    SNPRINTF(count, "%.3g", estimated_dabs);
    return value_error("stroke needs %s dabs (limit %lld): raise spacing or shorten it",
                       count,
                       (long long)MAX_DABS);
  }

  /* Where the stroke writes. The MASK brush reads the mesh positions and writes the mask. */
  StrokeTargets targets;
  SculptTarget target;
  if (s.brush == Brush::Mask) {
    targets.positions = {const_cast<float3 *>(mesh->vert_positions().data()), mesh->verts_num};
  }
  else {
    if (!sculpt_target(*mesh, layer_key, true, target)) {
      return nullptr;
    }
    targets.positions = target.positions;
    targets.mesh_positions = target.key == nullptr;
    targets.followers = target.followers;
  }

  bke::MutableAttributeAccessor attributes = mesh->attributes_for_write();
  bke::SpanAttributeWriter<float> mask_writer;
  std::optional<VArraySpan<float>> mask_read;
  if (s.brush == Brush::Mask) {
    mask_writer = attributes.lookup_or_add_for_write_span<float>(".sculpt_mask",
                                                                 bke::AttrDomain::Point);
    if (!mask_writer) {
      return value_error("the mesh's '.sculpt_mask' attribute is not a float point attribute");
    }
    targets.mask_write = mask_writer.span;
  }
  else if (s.use_mask) {
    const VArray<float> mask = *attributes.lookup<float>(".sculpt_mask", bke::AttrDomain::Point);
    if (mask) {
      mask_read.emplace(mask);
      targets.mask = *mask_read;
    }
  }

  /* Found or built with the GIL held (the cache is not locked); kept alive while in use. Any
   * stroke lets go of indexes whose mesh is gone or was rebuilt. */
  sculpt_index_prune();
  const std::shared_ptr<SculptIndex> index = use_index ? sculpt_index_ensure(*mesh) : nullptr;
  StrokeResult result;
  Py_BEGIN_ALLOW_THREADS;
  if (index != nullptr) {
    /* Released before the GIL is taken back: nothing holding it waits for the GIL. */
    std::lock_guard lock(index->mutex);
    index->ensure_source(targets.positions, target.name);
    result = run_stroke_indexed(*mesh, input, targets, *index);
  }
  else {
    result = run_stroke(*mesh, input, targets);
  }
  Py_END_ALLOW_THREADS;

  if (s.brush == Brush::Mask) {
    mask_writer.finish();
    DEG_id_tag_update(&mesh->id, ID_RECALC_GEOMETRY | ID_RECALC_SYNC_TO_EVAL);
  }
  else {
    sculpt_target_tag(*mesh, target);
  }

  return Py_BuildValue("{s:L,s:L,s:d}",
                       "dabs",
                       (long long)result.dabs,
                       "verts_moved",
                       (long long)result.verts_moved,
                       "max_displacement",
                       double(result.max_displacement));
}

#ifdef __GNUC__
#  pragma GCC diagnostic push
#  pragma GCC diagnostic ignored "-Wcast-function-type"
#endif

PyMethodDef sculpt_methods[] = {
    {"sculpt_stroke",
     (PyCFunction)py_sculpt_stroke,
     METH_VARARGS | METH_KEYWORDS,
     py_sculpt_stroke_doc},
    {nullptr, nullptr, 0, nullptr},
};

#ifdef __GNUC__
#  pragma GCC diagnostic pop
#endif

/** \} */

}  // namespace blender::agent
