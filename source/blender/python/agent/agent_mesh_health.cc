/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup pyagent
 *
 * `_agent.mesh_health()`: one structured report of everything that makes a mesh unfit for
 * production (n-gons, poles, non-manifold and inconsistently wound edges, self-intersections,
 * UV overlaps / flips / density). All measurements are in the mesh's object space.
 */

#include <algorithm>
#include <cmath>
#include <memory>
#include <mutex>
#include <optional>

#include "MEM_guardedalloc.h"

#include "BLI_array.hh"
#include "BLI_bounds_types.hh"
#include "BLI_disjoint_set.hh"
#include "BLI_enumerable_thread_specific.hh"
#include "BLI_kdopbvh.hh"
#include "BLI_map.hh"
#include "BLI_math_geom_c.hh"
#include "BLI_math_matrix.hh"
#include "BLI_math_matrix_types.hh"
#include "BLI_math_vector.hh"
#include "BLI_ranked_bit_span.hh"
#include "BLI_task.hh"
#include "BLI_vector.hh"
#include "BLI_virtual_array.hh"

#include "BKE_attribute.hh"
#include "BKE_mesh.hh"
#include "BKE_mesh_mapping.hh"
#include "BKE_paint_bvh.hh"

#include "DNA_mesh_types.h"

#include "agent_py_module.hh"
#include "agent_py_util.hh"
#include "agent_sculpt_index.hh"
#include "agent_uv_raster.hh"

namespace blender::agent {

/* -------------------------------------------------------------------- */
/** \name Python dict helpers
 * \{ */

/** Set \a key to \a value in \a dict, stealing the reference. Returns false on error. */
static bool dict_steal(PyObject *dict, const char *key, PyObject *value)
{
  if (value == nullptr) {
    return false;
  }
  const int err = PyDict_SetItemString(dict, key, value);
  Py_DECREF(value);
  return err == 0;
}

static bool dict_int(PyObject *dict, const char *key, const int64_t value)
{
  return dict_steal(dict, key, PyLong_FromLongLong(value));
}

static bool dict_float(PyObject *dict, const char *key, const double value)
{
  return dict_steal(dict, key, PyFloat_FromDouble(value));
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Topology
 * \{ */

struct TopologyReport {
  int64_t tris = 0, quads = 0, ngons = 0;
  int64_t poles3 = 0, poles5 = 0, poles6 = 0;
  int64_t boundary_edges = 0, non_manifold_edges = 0, wire_edges = 0;
  int64_t loose_verts = 0, degenerate_faces = 0, inconsistent_winding_edges = 0;
  int64_t islands = 0;
};

static TopologyReport topology_report(const Mesh &mesh)
{
  TopologyReport r;
  const Span<float3> positions = mesh.vert_positions();
  const Span<int2> edges = mesh.edges();
  const OffsetIndices<int> faces = mesh.faces();
  const Span<int> corner_verts = mesh.corner_verts();
  const Span<int> corner_edges = mesh.corner_edges();

  for (const int face : faces.index_range()) {
    const int size = faces[face].size();
    (size == 3 ? r.tris : (size == 4 ? r.quads : r.ngons))++;
  }

  /* Degenerate faces: a repeated vertex or (almost) no area. */
  r.degenerate_faces = threading::parallel_reduce(
      faces.index_range(),
      4096,
      int64_t(0),
      [&](const IndexRange range, int64_t count) {
        for (const int face : range) {
          const Span<int> verts = corner_verts.slice(faces[face]);
          bool degenerate = bke::mesh::face_area_calc(positions, verts) < 1e-12f;
          for (int i = 0; i < verts.size() && !degenerate; i++) {
            for (int j = i + 1; j < verts.size(); j++) {
              if (verts[i] == verts[j]) {
                degenerate = true;
                break;
              }
            }
          }
          count += degenerate;
        }
        return count;
      },
      std::plus<>());

  /* Edge classification from the corners using each edge. */
  Array<int> edge_offsets, edge_indices;
  const GroupedSpan<int> edge_to_corner = bke::mesh::build_edge_to_corner_map(
      corner_edges, mesh.edges_num, edge_offsets, edge_indices);
  Array<bool> vert_on_open_edge(mesh.verts_num, false);
  Array<int> vert_valence(mesh.verts_num, 0);
  for (const int edge : edges.index_range()) {
    const int2 verts = edges[edge];
    vert_valence[verts[0]]++;
    vert_valence[verts[1]]++;
    const Span<int> corners = edge_to_corner[edge];
    if (corners.size() == 0) {
      r.wire_edges++;
    }
    else if (corners.size() == 1) {
      r.boundary_edges++;
    }
    else if (corners.size() > 2) {
      r.non_manifold_edges++;
    }
    else if (corner_verts[corners[0]] == corner_verts[corners[1]]) {
      /* Both faces walk this edge in the same direction: their normals disagree. */
      r.inconsistent_winding_edges++;
    }
    if (corners.size() != 2) {
      vert_on_open_edge[verts[0]] = true;
      vert_on_open_edge[verts[1]] = true;
    }
  }

  /* Vertices used by faces but not by edges cannot exist in a valid mesh; count truly loose. */
  Array<bool> vert_used(mesh.verts_num, false);
  for (const int2 edge : edges) {
    vert_used[edge[0]] = vert_used[edge[1]] = true;
  }
  for (const int vert : IndexRange(mesh.verts_num)) {
    if (!vert_used[vert]) {
      r.loose_verts++;
      continue;
    }
    if (vert_on_open_edge[vert]) {
      continue; /* Valence on borders and non-manifold fans is not a pole. */
    }
    const int valence = vert_valence[vert];
    if (valence == 3) {
      r.poles3++;
    }
    else if (valence == 5) {
      r.poles5++;
    }
    else if (valence >= 6) {
      r.poles6++;
    }
  }

  DisjointSet<int> islands(mesh.verts_num);
  for (const int2 edge : edges) {
    islands.join(edge[0], edge[1]);
  }
  for (const int vert : IndexRange(mesh.verts_num)) {
    r.islands += islands.find_root(vert) == vert;
  }
  return r;
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Self-intersections
 * \{ */

struct SelfIsectData {
  Span<float3> positions;
  Span<int> corner_verts;
  Span<int3> tris;
  Span<int> tri_faces;
};

static bool self_isect_cb(void *userdata, const int index_a, const int index_b, int /*thread*/)
{
  const SelfIsectData &data = *static_cast<const SelfIsectData *>(userdata);
  if (data.tri_faces[index_a] == data.tri_faces[index_b]) {
    return false;
  }
  const int3 ta = data.tris[index_a];
  const int3 tb = data.tris[index_b];
  int va[3], vb[3];
  for (int i = 0; i < 3; i++) {
    va[i] = data.corner_verts[ta[i]];
    vb[i] = data.corner_verts[tb[i]];
  }
  for (int i = 0; i < 3; i++) {
    for (int j = 0; j < 3; j++) {
      if (va[i] == vb[j]) {
        return false; /* Neighbours touch by construction. */
      }
    }
  }
  float i1[3], i2[3];
  return isect_tri_tri_v3(data.positions[va[0]],
                          data.positions[va[1]],
                          data.positions[va[2]],
                          data.positions[vb[0]],
                          data.positions[vb[1]],
                          data.positions[vb[2]],
                          i1,
                          i2);
}

/**
 * A BVH over \a tris (indices into the corner triangles): boxes as `Mesh::bvh_corner_tris` makes
 * them, but eight children per node, which made the overlap a quarter faster than two at 25M
 * faces. The pairs found do not depend on the branching.
 */
static BVHTree *tri_tree(const SelfIsectData &data, const Span<int> tris)
{
  BVHTree *tree = BLI_bvhtree_new(int(tris.size()), 0.0f, 8, 6);
  for (const int tri : tris) {
    float co[3][3];
    for (int k = 0; k < 3; k++) {
      copy_v3_v3(co[k], data.positions[data.corner_verts[data.tris[tri][k]]]);
    }
    BLI_bvhtree_insert(tree, tri, co[0], 3);
  }
  BLI_bvhtree_balance(tree);
  return tree;
}

/** Whether the box of corner triangle \a tri overlaps \a box (touching counts). */
static bool tri_overlaps(const SelfIsectData &data, const int tri, const Bounds<float3> &box)
{
  Bounds<float3> b(data.positions[data.corner_verts[data.tris[tri][0]]]);
  for (int k = 1; k < 3; k++) {
    math::min_max(data.positions[data.corner_verts[data.tris[tri][k]]], b.min, b.max);
  }
  return !(b.min.x > box.max.x || b.min.y > box.max.y || b.min.z > box.max.z ||
           b.max.x < box.min.x || b.max.y < box.min.y || b.max.z < box.min.z);
}

/**
 * Unique intersecting face pairs (sorted), up to the full count.
 *
 * Found leaf by leaf over a paint BVH, the sculpt index's when \a index is given (its mutex is
 * taken) and otherwise one built for the call: each leaf's triangles get a BVH of their own,
 * overlapped with itself and with the triangles of every later leaf whose bounds overlap it that
 * reach into it. A triangle's box lies inside its leaf's bounds, so every pair of triangles whose
 * boxes overlap is tested once, as with one BVH over the whole mesh; but the leaves spread over
 * every thread, and only a leaf's trees are held at a time instead of a tree of the whole mesh
 * (7 GB at 25M faces).
 */
static Vector<int2> self_intersections(const Mesh &mesh, const std::shared_ptr<SculptIndex> &index)
{
  if (mesh.faces_num == 0) {
    return {};
  }
  const Span<float3> positions = mesh.vert_positions();
  std::unique_lock<std::mutex> lock;
  std::optional<bke::pbvh::Tree> own_tree;
  Span<bke::pbvh::MeshNode> nodes;
  if (index) {
    lock = std::unique_lock<std::mutex>(index->mutex);
    index->ensure_source(positions, "");
    nodes = index->nodes();
  }
  else {
    own_tree.emplace(bke::pbvh::Tree::from_mesh(mesh));
    nodes = own_tree->nodes<bke::pbvh::MeshNode>();
  }
  const OffsetIndices<int> faces = mesh.faces();
  const SelfIsectData data{
      positions, mesh.corner_verts(), mesh.corner_tris(), mesh.corner_tri_faces()};
  const Vector<int> leaves = pbvh_leaves(nodes);

  threading::EnumerableThreadSpecific<Vector<int2>> found;
  threading::parallel_for(leaves.index_range(), 1, [&](const IndexRange range) {
    Vector<int2> &pairs = found.local();
    Vector<int> tris, others;
    const auto collect = [&](BVHTreeOverlap *overlap, const uint overlap_num) {
      for (const uint i : IndexRange(overlap_num)) {
        const int a = data.tri_faces[overlap[i].indexA];
        const int b = data.tri_faces[overlap[i].indexB];
        pairs.append(a < b ? int2(a, b) : int2(b, a));
      }
      MEM_SAFE_DELETE(overlap);
    };
    for (const int leaf : leaves.as_span().slice(range)) {
      const Bounds<float3> &bounds = nodes[leaf].bounds_;
      tris.clear();
      for (const int face : nodes[leaf].faces()) {
        for (const int tri : bke::mesh::face_triangles_range(faces, face)) {
          tris.append(tri);
        }
      }
      BVHTree *tree = tri_tree(data, tris);
      uint overlap_num = 0;
      BVHTreeOverlap *overlap = BLI_bvhtree_overlap_ex(tree,
                                                       tree,
                                                       &overlap_num,
                                                       self_isect_cb,
                                                       const_cast<SelfIsectData *>(&data),
                                                       0,
                                                       BVH_OVERLAP_RETURN_PAIRS |
                                                           BVH_OVERLAP_SELF);
      collect(overlap, overlap_num);
      foreach_leaf_in_box(nodes, bounds, [&](const int other) {
        if (other <= leaf) {
          return; /* Each pair of leaves once, and the leaf itself above. */
        }
        others.clear();
        for (const int face : nodes[other].faces()) {
          for (const int tri : bke::mesh::face_triangles_range(faces, face)) {
            if (tri_overlaps(data, tri, bounds)) {
              others.append(tri);
            }
          }
        }
        if (others.is_empty()) {
          return;
        }
        BVHTree *other_tree = tri_tree(data, others);
        uint other_num = 0;
        BVHTreeOverlap *other_overlap = BLI_bvhtree_overlap_ex(tree,
                                                               other_tree,
                                                               &other_num,
                                                               self_isect_cb,
                                                               const_cast<SelfIsectData *>(&data),
                                                               0,
                                                               BVH_OVERLAP_RETURN_PAIRS);
        collect(other_overlap, other_num);
        BLI_bvhtree_free(other_tree);
      });
      BLI_bvhtree_free(tree);
    }
  });

  Vector<int2> result;
  for (const Vector<int2> &pairs : found) {
    result.extend(pairs);
  }
  std::sort(result.begin(), result.end(), [](const int2 &x, const int2 &y) {
    return x[0] != y[0] ? x[0] < y[0] : x[1] < y[1];
  });
  result.resize(std::unique(result.begin(), result.end()) - result.begin());
  return result;
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name UV checks
 * \{ */

struct UVReport {
  int64_t islands = 0, flipped = 0, overlapping = 0, out_of_bounds = 0, zero_area = 0;
  bool has_density = false;
  double density_min = 0, density_max = 0, density_mean = 0, density_stdev = 0;
  double distortion_mean = 0, distortion_max = 0;
};

static float signed_uv_area(const Span<float2> uvs)
{
  float area = 0.0f;
  for (const int i : uvs.index_range()) {
    const float2 &a = uvs[i];
    const float2 &b = uvs[(i + 1) % uvs.size()];
    area += a.x * b.y - b.x * a.y;
  }
  return area * 0.5f;
}

struct UVOverlapData {
  Span<int3> tris;
  Span<int> tri_faces;
  /* Three per triangle, in double precision: the shrink moves a corner of a small triangle by
   * less than a float step near 1 (2e-8 for one 3e-4 across), which would leave its neighbors
   * touching. */
  Span<double2> shrunk;
  Span<bool> skip_tri;
};

/** Twice the signed area of `p`, `q`, `r`: positive when they turn counter-clockwise. */
static double orient(const double2 &p, const double2 &q, const double2 &r)
{
  return (q.x - p.x) * (r.y - p.y) - (q.y - p.y) * (r.x - p.x);
}

/**
 * Whether the triangles `a` and `b` share a point (touching counts). By the separating axis
 * theorem they do not when one's edge has all of the other's corners strictly outside it. A
 * triangle with no area covers nothing.
 */
static bool triangles_meet(const double2 *a, const double2 *b)
{
  const double area_a = orient(a[0], a[1], a[2]);
  const double area_b = orient(b[0], b[1], b[2]);
  if (area_a == 0.0 || area_b == 0.0) {
    return false;
  }
  auto separates = [](const double2 *tri, const double area, const double2 *other) {
    for (int i = 0; i < 3; i++) {
      const double2 &p = tri[i];
      const double2 &q = tri[(i + 1) % 3];
      if (orient(p, q, other[0]) * area < 0.0 && orient(p, q, other[1]) * area < 0.0 &&
          orient(p, q, other[2]) * area < 0.0)
      {
        return true;
      }
    }
    return false;
  };
  return !separates(a, area_a, b) && !separates(b, area_b, a);
}

static bool uv_overlap_cb(void *userdata, const int index_a, const int index_b, int /*thread*/)
{
  const UVOverlapData &data = *static_cast<const UVOverlapData *>(userdata);
  if (data.tri_faces[index_a] == data.tri_faces[index_b] || data.skip_tri[index_a] ||
      data.skip_tri[index_b])
  {
    return false;
  }
  return triangles_meet(&data.shrunk[index_a * 3], &data.shrunk[index_b * 3]);
}

/**
 * UV island of every face, numbered 0, 1, ... in order of each island's first face: faces are
 * joined across edges whose two UV pairs coincide (within 1e-5), whatever the winding.
 */
static Array<int> uv_island_ids(const Mesh &mesh, const Span<float2> uvs)
{
  const OffsetIndices<int> faces = mesh.faces();
  const Span<int> corner_verts = mesh.corner_verts();
  const Span<int> corner_edges = mesh.corner_edges();
  const RankedBitSpan corner_to_face = mesh.corner_to_face_map();
  constexpr float uv_eps = 1e-5f;
  Array<int> edge_offsets, edge_indices;
  const GroupedSpan<int> edge_to_corner = bke::mesh::build_edge_to_corner_map(
      corner_edges, mesh.edges_num, edge_offsets, edge_indices);
  auto next = [&](const int corner) {
    const IndexRange face = faces[corner_to_face.rank(corner)];
    return corner + 1 < face.one_after_last() ? corner + 1 : int(face.first());
  };
  DisjointSet<int> islands(faces.size());
  for (const int edge : IndexRange(mesh.edges_num)) {
    const Span<int> corners = edge_to_corner[edge];
    for (int i = 1; i < corners.size(); i++) {
      const int c1 = corners[0], c2 = corners[i];
      const int n1 = next(c1), n2 = next(c2);
      /* Match corners by vertex, whatever the winding. */
      const bool same_dir = corner_verts[c1] == corner_verts[c2];
      const float2 &a0 = uvs[c1], &a1 = uvs[n1];
      const float2 &b0 = same_dir ? uvs[c2] : uvs[n2];
      const float2 &b1 = same_dir ? uvs[n2] : uvs[c2];
      if (math::distance(a0, b0) < uv_eps && math::distance(a1, b1) < uv_eps) {
        islands.join(corner_to_face.rank(c1), corner_to_face.rank(c2));
      }
    }
  }
  Array<int> ids(faces.size());
  Map<int, int> numbers;
  for (const int face : faces.index_range()) {
    ids[face] = numbers.lookup_or_add(islands.find_root(face), numbers.size());
  }
  return ids;
}

Array<float> uv_face_priority(const Mesh &mesh, const Span<float2> uvs)
{
  const OffsetIndices<int> faces = mesh.faces();
  const Array<int> island_ids = uv_island_ids(mesh, uvs);
  const int islands = island_ids.is_empty() ?
                          0 :
                          *std::max_element(island_ids.begin(), island_ids.end()) + 1;
  Array<float> priority(faces.size());
  threading::parallel_for(faces.index_range(), 4096, [&](const IndexRange range) {
    for (const int face : range) {
      const bool mirrored = signed_uv_area(uvs.slice(faces[face])) < 0.0f;
      priority[face] = -float(island_ids[face] + (mirrored ? islands : 0));
    }
  });
  return priority;
}

/**
 * \param matrix: The space texel density and distortion are measured in, from the mesh's (null for
 * the mesh's own).
 */
static UVReport uv_report(const Mesh &mesh,
                          const Span<float2> uvs,
                          const int texture_size,
                          const float4x4 *matrix)
{
  UVReport r;
  const Span<float3> positions = mesh.vert_positions();
  const OffsetIndices<int> faces = mesh.faces();
  const Span<int> corner_verts = mesh.corner_verts();

  /* Per-face areas. */
  Array<float> uv_area(faces.size()), area_3d(faces.size());
  /* How a face's area vector changes with `matrix`: by its cofactors. */
  float3x3 cofactors = float3x3::identity();
  if (matrix) {
    const float3 x = matrix->x_axis(), y = matrix->y_axis(), z = matrix->z_axis();
    cofactors = float3x3(math::cross(y, z), math::cross(z, x), math::cross(x, y));
  }
  threading::parallel_for(faces.index_range(), 4096, [&](const IndexRange range) {
    for (const int face : range) {
      uv_area[face] = signed_uv_area(uvs.slice(faces[face]));
      const Span<int> verts = corner_verts.slice(faces[face]);
      area_3d[face] = bke::mesh::face_area_calc(positions, verts);
      if (matrix) {
        area_3d[face] *= math::length(cofactors * bke::mesh::face_normal_calc(positions, verts));
      }
    }
  });

  double uv_total = 0.0, area_total = 0.0;
  for (const int face : faces.index_range()) {
    const float a = std::abs(uv_area[face]);
    if (a < 1e-12f) {
      r.zero_area++;
    }
    else if (uv_area[face] < 0.0f) {
      r.flipped++;
    }
    for (const float2 &uv : uvs.slice(faces[face])) {
      if (uv.x < -1e-6f || uv.y < -1e-6f || uv.x > 1.0f + 1e-6f || uv.y > 1.0f + 1e-6f) {
        r.out_of_bounds++;
        break;
      }
    }
    uv_total += a;
    area_total += area_3d[face];
  }

  const Array<int> island_ids = uv_island_ids(mesh, uvs);
  r.islands = island_ids.is_empty() ? 0 :
                                      *std::max_element(island_ids.begin(), island_ids.end()) + 1;

  /* Overlaps: UV triangles shrunk slightly towards their centroid, so shared edges never count. */
  const Span<int3> tris = mesh.corner_tris();
  const Span<int> tri_faces = mesh.corner_tri_faces();
  if (!tris.is_empty()) {
    Array<double2> shrunk(tris.size() * 3);
    Array<bool> skip_tri(tris.size());
    threading::parallel_for(tris.index_range(), 4096, [&](const IndexRange range) {
      for (const int64_t tri : range) {
        const double2 c = (double2(uvs[tris[tri][0]]) + double2(uvs[tris[tri][1]]) +
                           double2(uvs[tris[tri][2]])) /
                          3.0;
        for (int i = 0; i < 3; i++) {
          shrunk[tri * 3 + i] = c + (double2(uvs[tris[tri][i]]) - c) * (1.0 - 1e-4);
        }
        skip_tri[tri] = std::abs(uv_area[tri_faces[tri]]) < 1e-12f;
      }
    });
    BVHTree *tree = BLI_bvhtree_new(int(tris.size()), 0.0f, 8, 6);
    for (const int tri : tris.index_range()) {
      float co[3][3];
      for (int i = 0; i < 3; i++) {
        co[i][0] = float(shrunk[tri * 3 + i].x);
        co[i][1] = float(shrunk[tri * 3 + i].y);
        co[i][2] = 0.0f;
      }
      BLI_bvhtree_insert(tree, tri, co[0], 3);
    }
    BLI_bvhtree_balance(tree);
    UVOverlapData data{tris, tri_faces, shrunk, skip_tri};
    uint overlap_num = 0;
    BVHTreeOverlap *overlap = BLI_bvhtree_overlap_self(tree, &overlap_num, uv_overlap_cb, &data);
    Array<bool> overlapping(faces.size(), false);
    for (const uint i : IndexRange(overlap_num)) {
      overlapping[tri_faces[overlap[i].indexA]] = true;
      overlapping[tri_faces[overlap[i].indexB]] = true;
    }
    MEM_SAFE_DELETE(overlap);
    BLI_bvhtree_free(tree);
    r.overlapping = std::count(overlapping.begin(), overlapping.end(), true);
  }

  /* Texel density (px per unit) and area distortion, both weighted by 3D area. */
  const double global_ratio = area_total > 0.0 ? uv_total / area_total : 0.0;
  double weight = 0.0, sum = 0.0, sum_sq = 0.0, dist_sum = 0.0;
  bool first = true;
  for (const int face : faces.index_range()) {
    const double a3 = area_3d[face];
    const double au = std::abs(uv_area[face]);
    if (a3 < 1e-12 || au < 1e-12 || global_ratio <= 0.0) {
      continue;
    }
    const double distortion = std::abs(std::log2((au / a3) / global_ratio));
    r.distortion_max = std::max(r.distortion_max, distortion);
    dist_sum += distortion * a3;
    if (texture_size > 0) {
      const double density = std::sqrt(au / a3) * texture_size;
      r.density_min = first ? density : std::min(r.density_min, density);
      r.density_max = first ? density : std::max(r.density_max, density);
      first = false;
      sum += density * a3;
      sum_sq += density * density * a3;
    }
    weight += a3;
  }
  if (weight > 0.0) {
    r.distortion_mean = dist_sum / weight;
    if (texture_size > 0) {
      r.has_density = true;
      r.density_mean = sum / weight;
      r.density_stdev = std::sqrt(
          std::max(0.0, sum_sq / weight - r.density_mean * r.density_mean));
    }
  }
  return r;
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Python entry point
 * \{ */

PyDoc_STRVAR(
    /* Wrap. */
    py_mesh_health_doc,
    ".. function:: mesh_health(mesh, uv_map=None, texture_size=0, self_intersections=True, "
    "max_pairs=1000, matrix=None)\n"
    "\n"
    "   Report topology and UV problems of a mesh (object space).\n"
    "\n"
    "   :arg mesh: The mesh to inspect (use an evaluated mesh to include modifiers).\n"
    "   :type mesh: :class:`bpy.types.Mesh`\n"
    "   :arg uv_map: UV map to check, None to skip UV checks.\n"
    "   :arg texture_size: Texture size in pixels for texel density, 0 to skip density.\n"
    "   :arg self_intersections: Test faces against each other (BVH accelerated).\n"
    "   :arg max_pairs: Maximum number of intersecting face pairs listed in ``sample``.\n"
    "   :arg matrix: Object to world (16 floats row-major or a 4x4 matrix), to measure texel "
    "density and\n"
    "      area distortion there; None measures them in object space.\n"
    "   :return: dict with keys verts, edges, faces, tris, quads, ngons, poles {'3','5','6+'}, "
    "boundary_edges, non_manifold_edges, wire_edges, loose_verts, degenerate_faces, "
    "inconsistent_winding_edges, islands, self_intersections {'pairs', 'sample'} | None, uv.\n"
    "   :rtype: dict\n");
static PyObject *py_mesh_health(PyObject * /*self*/, PyObject *args, PyObject *kw)
{
  PyObject *py_mesh = nullptr;
  const char *uv_map = nullptr;
  int texture_size = 0;
  int check_self = 1;
  int max_pairs = 1000;
  PyObject *py_matrix = Py_None;
  static const char *kwlist[] = {
      "mesh", "uv_map", "texture_size", "self_intersections", "max_pairs", "matrix", nullptr};
  if (!PyArg_ParseTupleAndKeywords(args,
                                   kw,
                                   "O|zipiO:mesh_health",
                                   const_cast<char **>(kwlist),
                                   &py_mesh,
                                   &uv_map,
                                   &texture_size,
                                   &check_self,
                                   &max_pairs,
                                   &py_matrix))
  {
    return nullptr;
  }
  float4x4 matrix;
  if (py_matrix != Py_None && !matrix_from_py(py_matrix, "matrix", matrix)) {
    return nullptr;
  }
  const Mesh *mesh = mesh_from_py(py_mesh, "mesh");
  if (mesh == nullptr) {
    return nullptr;
  }
  if (texture_size < 0 || max_pairs < 0) {
    return value_error("texture_size and max_pairs must not be negative");
  }

  std::optional<VArraySpan<float2>> uvs;
  if (uv_map != nullptr) {
    const bke::AttributeAccessor attributes = mesh->attributes();
    const VArray<float2> uv_varray = *attributes.lookup<float2>(uv_map, bke::AttrDomain::Corner);
    if (!uv_varray) {
      return value_error("mesh '%s' has no UV map named '%s'", mesh->id.name + 2, uv_map);
    }
    uvs.emplace(uv_varray);
  }

  /* All heavy work happens without the GIL. */
  TopologyReport topo;
  Vector<int2> pairs;
  UVReport uv;
  /* A dense mesh an agent sculpts has an index already: its tree saves building one. */
  const std::shared_ptr<SculptIndex> index = check_self ? sculpt_index_find(*mesh) : nullptr;
  Py_BEGIN_ALLOW_THREADS;
  /* Side by side: much of the topology and UV reports runs on one thread. */
  threading::parallel_invoke(
      mesh->faces_num > 4096,
      [&]() { topo = topology_report(*mesh); },
      [&]() {
        if (uvs) {
          uv = uv_report(*mesh, *uvs, texture_size, py_matrix != Py_None ? &matrix : nullptr);
        }
      },
      [&]() {
        if (check_self) {
          pairs = self_intersections(*mesh, index);
        }
      });
  Py_END_ALLOW_THREADS;

  PyObject *result = PyDict_New();
  PyObject *poles = PyDict_New();
  bool ok = dict_int(result, "verts", mesh->verts_num) &&
            dict_int(result, "edges", mesh->edges_num) &&
            dict_int(result, "faces", mesh->faces_num) && dict_int(result, "tris", topo.tris) &&
            dict_int(result, "quads", topo.quads) && dict_int(result, "ngons", topo.ngons) &&
            dict_int(poles, "3", topo.poles3) && dict_int(poles, "5", topo.poles5) &&
            dict_int(poles, "6+", topo.poles6) &&
            PyDict_SetItemString(result, "poles", poles) == 0 &&
            dict_int(result, "boundary_edges", topo.boundary_edges) &&
            dict_int(result, "non_manifold_edges", topo.non_manifold_edges) &&
            dict_int(result, "wire_edges", topo.wire_edges) &&
            dict_int(result, "loose_verts", topo.loose_verts) &&
            dict_int(result, "degenerate_faces", topo.degenerate_faces) &&
            dict_int(result, "inconsistent_winding_edges", topo.inconsistent_winding_edges) &&
            dict_int(result, "islands", topo.islands);
  Py_DECREF(poles);

  if (ok) {
    if (check_self) {
      PyObject *isect = PyDict_New();
      const int64_t sample_num = std::min<int64_t>(pairs.size(), max_pairs);
      PyObject *sample = PyList_New(sample_num);
      for (const int64_t i : IndexRange(sample_num)) {
        PyList_SET_ITEM(sample, i, Py_BuildValue("[ii]", pairs[i][0], pairs[i][1]));
      }
      ok = dict_int(isect, "pairs", pairs.size()) && dict_steal(isect, "sample", sample) &&
           dict_steal(result, "self_intersections", isect);
    }
    else {
      ok = PyDict_SetItemString(result, "self_intersections", Py_None) == 0;
    }
  }

  if (ok) {
    if (uvs) {
      PyObject *py_uv = PyDict_New();
      ok = dict_steal(py_uv, "map", PyUnicode_FromString(uv_map)) &&
           dict_int(py_uv, "islands", uv.islands) &&
           dict_int(py_uv, "flipped_faces", uv.flipped) &&
           dict_int(py_uv, "overlapping_faces", uv.overlapping) &&
           dict_int(py_uv, "out_of_bounds_faces", uv.out_of_bounds) &&
           dict_int(py_uv, "zero_area_faces", uv.zero_area);
      if (ok && uv.has_density) {
        PyObject *density = PyDict_New();
        ok = dict_float(density, "min", uv.density_min) &&
             dict_float(density, "max", uv.density_max) &&
             dict_float(density, "mean", uv.density_mean) &&
             dict_float(density, "stdev", uv.density_stdev) &&
             dict_steal(py_uv, "texel_density", density);
      }
      else if (ok) {
        ok = PyDict_SetItemString(py_uv, "texel_density", Py_None) == 0;
      }
      if (ok) {
        PyObject *distortion = PyDict_New();
        ok = dict_float(distortion, "mean", uv.distortion_mean) &&
             dict_float(distortion, "max", uv.distortion_max) &&
             dict_steal(py_uv, "area_distortion", distortion);
      }
      ok = ok && dict_steal(result, "uv", py_uv);
    }
    else {
      ok = PyDict_SetItemString(result, "uv", Py_None) == 0;
    }
  }

  if (!ok) {
    Py_DECREF(result);
    return nullptr;
  }
  return result;
}

PyDoc_STRVAR(
    /* Wrap. */
    py_uv_islands_doc,
    ".. function:: uv_islands(mesh, uv_map)\n"
    "\n"
    "   The UV island of every face, as in ``mesh_health``: faces joined across edges whose UVs\n"
    "   coincide, numbered 0, 1, ... in order of each island's first face.\n"
    "\n"
    "   :arg mesh: The mesh.\n"
    "   :type mesh: :class:`bpy.types.Mesh`\n"
    "   :arg uv_map: The UV map's name.\n"
    "   :type uv_map: str\n"
    "   :return: One int32 per face.\n"
    "   :rtype: bytes\n");
static PyObject *py_uv_islands(PyObject * /*self*/, PyObject *args, PyObject *kw)
{
  PyObject *py_mesh = nullptr;
  const char *uv_map = nullptr;
  static const char *kwlist[] = {"mesh", "uv_map", nullptr};
  if (!PyArg_ParseTupleAndKeywords(
          args, kw, "Os:uv_islands", const_cast<char **>(kwlist), &py_mesh, &uv_map))
  {
    return nullptr;
  }
  const Mesh *mesh = mesh_from_py(py_mesh, "mesh");
  if (mesh == nullptr) {
    return nullptr;
  }
  const VArray<float2> uv_varray = *mesh->attributes().lookup<float2>(uv_map,
                                                                      bke::AttrDomain::Corner);
  if (!uv_varray) {
    return value_error("mesh '%s' has no UV map named '%s'", mesh->id.name + 2, uv_map);
  }
  const VArraySpan<float2> uvs(uv_varray);
  Array<int> ids;
  Py_BEGIN_ALLOW_THREADS;
  ids = uv_island_ids(*mesh, uvs);
  Py_END_ALLOW_THREADS;
  return bytes_from(ids.as_span());
}

PyDoc_STRVAR(
    /* Wrap. */
    py_uv_face_priority_doc,
    ".. function:: uv_face_priority(mesh, uv_map)\n"
    "\n"
    "   Which face a texel under several goes to in ``bake_mesh_maps``, as ``face_priority`` of\n"
    "   ``uv_rasterize`` takes it: a face that is not mirrored in UV before one that is, then "
    "the\n"
    "   face of the first UV island.\n"
    "\n"
    "   :arg mesh: The mesh.\n"
    "   :type mesh: :class:`bpy.types.Mesh`\n"
    "   :arg uv_map: The UV map's name.\n"
    "   :type uv_map: str\n"
    "   :return: One float32 per face, the highest first in line.\n"
    "   :rtype: bytes\n");
static PyObject *py_uv_face_priority(PyObject * /*self*/, PyObject *args, PyObject *kw)
{
  PyObject *py_mesh = nullptr;
  const char *uv_map = nullptr;
  static const char *kwlist[] = {"mesh", "uv_map", nullptr};
  if (!PyArg_ParseTupleAndKeywords(
          args, kw, "Os:uv_face_priority", const_cast<char **>(kwlist), &py_mesh, &uv_map))
  {
    return nullptr;
  }
  const Mesh *mesh = mesh_from_py(py_mesh, "mesh");
  if (mesh == nullptr) {
    return nullptr;
  }
  const VArray<float2> uv_varray = *mesh->attributes().lookup<float2>(uv_map,
                                                                      bke::AttrDomain::Corner);
  if (!uv_varray) {
    return value_error("mesh '%s' has no UV map named '%s'", mesh->id.name + 2, uv_map);
  }
  const VArraySpan<float2> uvs(uv_varray);
  Array<float> priority;
  Py_BEGIN_ALLOW_THREADS;
  priority = uv_face_priority(*mesh, uvs);
  Py_END_ALLOW_THREADS;
  return bytes_from(priority.as_span());
}

#ifdef __GNUC__
#  pragma GCC diagnostic push
#  pragma GCC diagnostic ignored "-Wcast-function-type"
#endif

PyMethodDef mesh_health_methods[] = {
    {"mesh_health", (PyCFunction)py_mesh_health, METH_VARARGS | METH_KEYWORDS, py_mesh_health_doc},
    {"uv_islands", (PyCFunction)py_uv_islands, METH_VARARGS | METH_KEYWORDS, py_uv_islands_doc},
    {"uv_face_priority",
     (PyCFunction)py_uv_face_priority,
     METH_VARARGS | METH_KEYWORDS,
     py_uv_face_priority_doc},
    {nullptr, nullptr, 0, nullptr},
};

#ifdef __GNUC__
#  pragma GCC diagnostic pop
#endif

/** \} */

}  // namespace blender::agent
