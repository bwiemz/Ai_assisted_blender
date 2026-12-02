/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup pyagent
 *
 * Geodesic voxel binding (after Dionne & de Lasa, "Geodesic Voxel Binding for Production
 * Character Meshes", SCA 2013): skin weights from distances measured *inside* the character's
 * volume, so a bone never reaches a vertex through empty space (an arm does not pull the side
 * of the chest it hangs next to; a leg does not pull the other leg).
 *
 * The mesh's surface is voxelized, the outside flood-filled from the grid's border, and
 * everything else (surface and inside) is solid. Game meshes are seldom closed (a body without
 * its head, open sleeves, a separate jacket), and the flood pours through any hole, so a voxel it
 * reached is solid again where the surface's winding number puts it inside (#seal_holes). Each
 * bone's distance field over the solid
 * voxels comes from Dijkstra on the 26-neighbourhood, started on the voxels the bone passes
 * through. A vertex's distance to a bone is the field at its voxel plus its offset from the
 * voxel's centre; weights fall off as an inverse power of it.
 */

#include <algorithm>
#include <cmath>
#include <limits>
#include <queue>
#include <utility>

#include "BLI_array.hh"
#include "BLI_math_vector.hh"
#include "BLI_math_vector_types.hh"
#include "BLI_task.hh"
#include "BLI_vector.hh"

#include "BKE_mesh.hh"

#include "DNA_mesh_types.h"

#include "agent_py_module.hh"
#include "agent_py_util.hh"

namespace blender::agent {

/* -------------------------------------------------------------------- */
/** \name Voxel grid
 * \{ */

static constexpr float INF = std::numeric_limits<float>::infinity();

/** Voxel states while building the grid. */
enum : uint8_t { EMPTY = 0, SURFACE = 1, OUTSIDE = 2 };

struct Grid {
  int3 dims;
  float3 origin;
  float h;

  int64_t size() const
  {
    return int64_t(dims.x) * dims.y * dims.z;
  }
  int64_t index(const int3 &c) const
  {
    return (int64_t(c.z) * dims.y + c.y) * dims.x + c.x;
  }
  int3 coords(const int64_t i) const
  {
    return int3(int(i % dims.x), int((i / dims.x) % dims.y), int(i / (int64_t(dims.x) * dims.y)));
  }
  bool contains(const int3 &c) const
  {
    return c.x >= 0 && c.y >= 0 && c.z >= 0 && c.x < dims.x && c.y < dims.y && c.z < dims.z;
  }
  int3 cell(const float3 &p) const
  {
    const float3 f = (p - origin) / h;
    return int3(std::clamp(int(std::floor(f.x)), 0, dims.x - 1),
                std::clamp(int(std::floor(f.y)), 0, dims.y - 1),
                std::clamp(int(std::floor(f.z)), 0, dims.z - 1));
  }
  float3 centre(const int3 &c) const
  {
    return origin + (float3(c) + float3(0.5f)) * h;
  }
};

/** Whether triangle (v0, v1, v2) overlaps the axis-aligned cube of half-size \a half centred at
 * the origin (separating axis test; Akenine-Moller, "Fast 3D Triangle-Box Overlap Testing"). */
static bool tri_box_overlap(const float3 &v0, const float3 &v1, const float3 &v2, const float half)
{
  const auto separated = [&](const float3 &axis) {
    const float p0 = math::dot(v0, axis), p1 = math::dot(v1, axis), p2 = math::dot(v2, axis);
    const float r = half * (std::abs(axis.x) + std::abs(axis.y) + std::abs(axis.z));
    return std::min({p0, p1, p2}) > r || std::max({p0, p1, p2}) < -r;
  };
  for (int k = 0; k < 3; k++) {
    if (std::min({v0[k], v1[k], v2[k]}) > half || std::max({v0[k], v1[k], v2[k]}) < -half) {
      return false;
    }
  }
  const float3 edges[3] = {v1 - v0, v2 - v1, v0 - v2};
  const float3 units[3] = {float3(1, 0, 0), float3(0, 1, 0), float3(0, 0, 1)};
  for (const float3 &e : edges) {
    for (const float3 &u : units) {
      if (separated(math::cross(u, e))) {
        return false;
      }
    }
  }
  return !separated(math::cross(edges[0], edges[1]));
}

/**
 * Make solid again the voxels the outside flood reached through holes in the surface, but that
 * the surface's winding number puts inside. Along each axis, lines through the voxel centres
 * count signed crossings (+1 entering a triangle's front, -1 leaving it) from either end of the
 * grid: six estimates of each voxel's winding number. A voxel with a winding of at least 1 in
 * four of them is inside. A closed surface agrees with the flood everywhere; a hole misleads only
 * the estimates whose lines pass through it. Signed counts keep nested shells (clothes over skin)
 * inside, where a parity count would not.
 *
 * \return How many voxels it made solid.
 */
static int64_t seal_holes(const Grid &grid,
                          const Span<float3> positions,
                          const Span<int3> tris,
                          MutableSpan<uint8_t> state)
{
  Array<uint8_t> votes(grid.size(), 0);
  Array<int> crossings(grid.size());
  /* Lines just off the voxel centres, so that none runs exactly through a vertex or an edge. */
  const float nudge[2] = {0.00137f * grid.h, 0.00291f * grid.h};
  for (const int a : IndexRange(3)) {
    const int b = (a + 1) % 3, c = (a + 2) % 3;
    const int3 &dims = grid.dims;
    auto voxel = [&](const int i, const int j, const int k) {
      int3 cell;
      cell[a] = i;
      cell[b] = j;
      cell[c] = k;
      return grid.index(cell);
    };
    auto first_line = [&](const float lo, const int axis, const float shift) {
      return std::max(0, int(std::ceil((lo - grid.origin[axis] - shift) / grid.h - 0.5f)));
    };
    auto last_line = [&](const float hi, const int axis, const float shift) {
      return std::min(dims[axis] - 1,
                      int(std::floor((hi - grid.origin[axis] - shift) / grid.h - 0.5f)));
    };
    crossings.fill(0);
    Array<int> totals(int64_t(dims[b]) * dims[c], 0);
    for (const int3 &tri : tris) {
      const float3 &p0 = positions[tri[0]], &p1 = positions[tri[1]], &p2 = positions[tri[2]];
      /* The normal's component along a (twice the triangle's signed area seen along a). */
      const float normal_a = (p1[b] - p0[b]) * (p2[c] - p0[c]) - (p1[c] - p0[c]) * (p2[b] - p0[b]);
      if (normal_a == 0.0f) {
        continue; /* Edge-on: no line along a crosses it. */
      }
      const int sign = normal_a < 0.0f ? 1 : -1; /* A line along +a enters through the front. */
      const int j0 = first_line(std::min({p0[b], p1[b], p2[b]}), b, nudge[0]);
      const int j1 = last_line(std::max({p0[b], p1[b], p2[b]}), b, nudge[0]);
      const int k0 = first_line(std::min({p0[c], p1[c], p2[c]}), c, nudge[1]);
      const int k1 = last_line(std::max({p0[c], p1[c], p2[c]}), c, nudge[1]);
      for (int j = j0; j <= j1; j++) {
        const float qb = grid.origin[b] + (float(j) + 0.5f) * grid.h + nudge[0];
        for (int k = k0; k <= k1; k++) {
          const float qc = grid.origin[c] + (float(k) + 0.5f) * grid.h + nudge[1];
          /* Barycentric weights (times normal_a) of the line's point in the projection. */
          const float w0 = (p1[b] - qb) * (p2[c] - qc) - (p1[c] - qc) * (p2[b] - qb);
          const float w1 = (p2[b] - qb) * (p0[c] - qc) - (p2[c] - qc) * (p0[b] - qb);
          const float w2 = (p0[b] - qb) * (p1[c] - qc) - (p0[c] - qc) * (p1[b] - qb);
          const bool hit = normal_a > 0.0f ? (w0 >= 0.0f && w1 >= 0.0f && w2 >= 0.0f) :
                                             (w0 <= 0.0f && w1 <= 0.0f && w2 <= 0.0f);
          if (!hit) {
            continue;
          }
          const float t = (w0 * p0[a] + w1 * p1[a] + w2 * p2[a]) / normal_a;
          /* The first voxel whose centre lies past the crossing. */
          const int i = int(std::floor((t - grid.origin[a]) / grid.h - 0.5f)) + 1;
          totals[int64_t(j) * dims[c] + k] += sign;
          if (i < dims[a]) {
            crossings[voxel(std::max(i, 0), j, k)] += sign;
          }
        }
      }
    }
    threading::parallel_for(IndexRange(dims[b]), 8, [&](const IndexRange range) {
      for (const int j : range) {
        for (int k = 0; k < dims[c]; k++) {
          const int total = totals[int64_t(j) * dims[c] + k];
          int forward = 0;
          for (int i = 0; i < dims[a]; i++) {
            const int64_t index = voxel(i, j, k);
            forward += crossings[index];
            const int backward = forward - total; /* Crossings past the centre, seen from +a. */
            votes[index] += uint8_t(int(forward >= 1) + int(backward >= 1));
          }
        }
      }
    });
  }
  int64_t sealed = 0;
  for (const int64_t i : IndexRange(grid.size())) {
    if (state[i] == OUTSIDE && votes[i] >= 4) {
      state[i] = EMPTY;
      sealed++;
    }
  }
  return sealed;
}

/**
 * Mark the voxels the triangles touch as #SURFACE, flood the outside from the border, and seal
 * the holes the flood came through (#seal_holes).
 *
 * \return How many voxels sealing made solid.
 */
static int64_t voxelize(const Grid &grid,
                        const Span<float3> positions,
                        const Span<int3> tris,
                        MutableSpan<uint8_t> state)
{
  const float half = 0.5f * grid.h * (1.0f + 1e-4f);
  for (const int3 &tri : tris) {
    const float3 &a = positions[tri[0]], &b = positions[tri[1]], &c = positions[tri[2]];
    const int3 lo = grid.cell(math::min(math::min(a, b), c));
    const int3 hi = grid.cell(math::max(math::max(a, b), c));
    for (int z = lo.z; z <= hi.z; z++) {
      for (int y = lo.y; y <= hi.y; y++) {
        for (int x = lo.x; x <= hi.x; x++) {
          const int3 cell(x, y, z);
          const int64_t i = grid.index(cell);
          if (state[i] == SURFACE) {
            continue;
          }
          const float3 centre = grid.centre(cell);
          if (tri_box_overlap(a - centre, b - centre, c - centre, half)) {
            state[i] = SURFACE;
          }
        }
      }
    }
  }

  /* Flood the outside (6-connected) from every empty border voxel. */
  Vector<int64_t> stack;
  for (const int64_t i : IndexRange(grid.size())) {
    const int3 c = grid.coords(i);
    const bool border = c.x == 0 || c.y == 0 || c.z == 0 || c.x == grid.dims.x - 1 ||
                        c.y == grid.dims.y - 1 || c.z == grid.dims.z - 1;
    if (border && state[i] == EMPTY) {
      state[i] = OUTSIDE;
      stack.append(i);
    }
  }
  const int3 steps[6] = {
      int3(1, 0, 0), int3(-1, 0, 0), int3(0, 1, 0), int3(0, -1, 0), int3(0, 0, 1), int3(0, 0, -1)};
  while (!stack.is_empty()) {
    const int3 c = grid.coords(stack.pop_last());
    for (const int3 &step : steps) {
      const int3 n = c + step;
      if (grid.contains(n)) {
        const int64_t j = grid.index(n);
        if (state[j] == EMPTY) {
          state[j] = OUTSIDE;
          stack.append(j);
        }
      }
    }
  }
  return seal_holes(grid, positions, tris, state);
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Distances and weights
 * \{ */

static float dist_to_segment(const float3 &p, const float3 &a, const float3 &b)
{
  const float3 ab = b - a;
  const float len_sq = math::length_squared(ab);
  const float t = len_sq > 0.0f ? std::clamp(math::dot(p - a, ab) / len_sq, 0.0f, 1.0f) : 0.0f;
  return math::distance(p, a + t * ab);
}

struct Neighbour {
  int3 step;
  float cost;
};

/** The solid voxels (compact indices) a bone's segment passes through, sampled every quarter
 * voxel. A straight segment leaves each (convex) voxel once, so skipping repeats of the last one
 * leaves no duplicates. */
static void segment_voxels(const Grid &grid,
                           const Span<int> compact,
                           const float3 &head,
                           const float3 &tail,
                           Vector<int> &r_voxels)
{
  r_voxels.clear();
  const float length = math::distance(head, tail);
  const int samples = std::max(2, int(std::ceil(length / (0.25f * grid.h))) + 1);
  for (int s = 0; s < samples; s++) {
    const float3 p = math::interpolate(head, tail, float(s) / float(samples - 1));
    const float3 f = (p - grid.origin) / grid.h;
    const int3 c(int(std::floor(f.x)), int(std::floor(f.y)), int(std::floor(f.z)));
    if (!grid.contains(c)) {
      continue;
    }
    const int k = compact[grid.index(c)];
    if (k >= 0 && (r_voxels.is_empty() || r_voxels.last() != k)) {
      r_voxels.append(k);
    }
  }
}

/** Per-vertex distance to one bone through the solid voxels (INF where it cannot reach). */
static void bone_distances(const Grid &grid,
                           const Span<int> compact,
                           const Span<int64_t> solid,
                           const Span<Neighbour> neighbours,
                           const float3 &head,
                           const float3 &tail,
                           const Span<float3> positions,
                           const Span<int64_t> vertex_voxel,
                           MutableSpan<float> scratch,
                           MutableSpan<float> r_dist)
{
  scratch.fill(INF);
  using Item = std::pair<float, int>;
  std::priority_queue<Item, std::vector<Item>, std::greater<>> heap;

  /* Seeds: the solid voxels along the bone, else the eight solid voxels nearest it. */
  Vector<int> along;
  segment_voxels(grid, compact, head, tail, along);
  for (const int k : along) {
    scratch[k] = 0.0f;
    heap.emplace(0.0f, k);
  }
  if (heap.empty()) {
    Vector<Item> nearest;
    nearest.reserve(solid.size());
    for (const int k : solid.index_range()) {
      nearest.append({dist_to_segment(grid.centre(grid.coords(solid[k])), head, tail), k});
    }
    const int64_t count = std::min<int64_t>(8, nearest.size());
    std::partial_sort(nearest.begin(), nearest.begin() + count, nearest.end());
    for (const Item &item : nearest.as_span().take_front(count)) {
      scratch[item.second] = item.first;
      heap.push(item);
    }
  }

  while (!heap.empty()) {
    const auto [d, k] = heap.top();
    heap.pop();
    if (d > scratch[k]) {
      continue;
    }
    const int3 c = grid.coords(solid[k]);
    for (const Neighbour &n : neighbours) {
      const int3 nc = c + n.step;
      if (!grid.contains(nc)) {
        continue;
      }
      const int j = compact[grid.index(nc)];
      if (j >= 0 && d + n.cost < scratch[j]) {
        scratch[j] = d + n.cost;
        heap.emplace(d + n.cost, j);
      }
    }
  }

  for (const int v : positions.index_range()) {
    const int64_t voxel = vertex_voxel[v];
    const int k = compact[voxel];
    r_dist[v] = (k >= 0 && scratch[k] != INF) ?
                    scratch[k] + math::distance(positions[v], grid.centre(grid.coords(voxel))) :
                    INF;
  }
}

/** Keep the \a count largest weights of a row (zeroing the rest), then normalize it. */
static void keep_largest(MutableSpan<float> row, const int count, Vector<int> &order)
{
  order.resize(row.size());
  for (const int b : row.index_range()) {
    order[b] = b;
  }
  if (count < row.size()) {
    std::nth_element(order.begin(), order.begin() + count, order.end(), [&](int a, int b) {
      return row[a] > row[b];
    });
    for (const int b : order.as_span().drop_front(count)) {
      row[b] = 0.0f;
    }
  }
  float sum = 0.0f;
  for (const float w : row) {
    sum += w;
  }
  if (sum > 0.0f) {
    for (float &w : row) {
      w /= sum;
    }
  }
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Python entry point
 * \{ */

/** Largest grid (voxels) and weight table (floats) accepted. */
static constexpr int64_t MAX_VOXELS = int64_t(1) << 26;
static constexpr int64_t MAX_WEIGHTS = int64_t(1) << 28;
static constexpr int MAX_BONES = 4096;

PyDoc_STRVAR(
    /* Wrap. */
    py_voxel_bind_doc,
    ".. function:: voxel_bind(mesh, bones, *, resolution=128, falloff=4.0, max_influences=4, "
    "smooth_iterations=3, skip_outside=False)\n"
    "\n"
    "   Skin weights by geodesic voxel binding: distances to each bone measured through the\n"
    "   mesh's voxelized volume (surface and inside), so no bone reaches a vertex across empty\n"
    "   space. Weights are proportional to ``1 / (d + h/2) ** falloff`` (h: the voxel size), cut "
    "to the\n"
    "   ``max_influences`` largest per vertex and normalized, then smoothed over the mesh's "
    "edges\n"
    "   (each pass blends a vertex half way to its neighbours' mean, weighted by inverse edge\n"
    "   length) and cut and normalized again. Vertices no bone reaches through the volume (loose\n"
    "   parts outside it, such as a sleeve shell around an arm) use straight-line distances to "
    "the\n"
    "   bones instead. A bone whose segment passes through no solid voxel (outside the body, "
    "such\n"
    "   as a game rig's root bone on the ground) reaches the volume from its nearest voxels.\n"
    "\n"
    "   :arg mesh: The mesh (its vertex positions as stored; no modifiers).\n"
    "   :arg bones: float32 buffer of ``B * 6``: each bone's head and tail, in the mesh's space.\n"
    "   :arg resolution: Voxels along the mesh's longest side (16 to 1024).\n"
    "   :arg falloff: Exponent of the inverse distance (> 0; higher is stiffer).\n"
    "   :arg max_influences: Bones per vertex (at least 1).\n"
    "   :arg smooth_iterations: Smoothing passes (0 to 100).\n"
    "   :arg skip_outside: Give bones outside the volume no weight (unless all bones are).\n"
    "   The volume is the voxels inside the surface: those the outside, flooded in from the\n"
    "   grid's border, does not reach, and those it reaches through holes in the surface but "
    "that\n"
    "   the surface's winding number (counted along grid lines from both ends of each axis) puts\n"
    "   inside in four of six counts. So a mesh that is not closed (a body without its head, a\n"
    "   separate jacket) still has its inside; its triangles should face outwards.\n"
    "\n"
    "   :return: (weights, unreached, outside, sealed): float32 bytes of ``V * B`` (row per\n"
    "      vertex, each row sums to 1), how many vertices fell back to straight-line distances,\n"
    "      the indices of the bones outside the volume, and the share of the volume found by the\n"
    "      winding count alone (0 for a closed mesh).\n"
    "   :rtype: tuple[bytes, int, list[int], float]\n");
static PyObject *py_voxel_bind(PyObject * /*self*/, PyObject *args, PyObject *kw)
{
  PyObject *py_mesh = nullptr, *py_bones = nullptr;
  int resolution = 128, max_influences = 4, smooth_iterations = 3, skip_outside = 0;
  float falloff = 4.0f;
  static const char *kwlist[] = {"mesh",
                                 "bones",
                                 "resolution",
                                 "falloff",
                                 "max_influences",
                                 "smooth_iterations",
                                 "skip_outside",
                                 nullptr};
  if (!PyArg_ParseTupleAndKeywords(args,
                                   kw,
                                   "OO|$ifiip:voxel_bind",
                                   const_cast<char **>(kwlist),
                                   &py_mesh,
                                   &py_bones,
                                   &resolution,
                                   &falloff,
                                   &max_influences,
                                   &smooth_iterations,
                                   &skip_outside))
  {
    return nullptr;
  }
  Mesh *mesh = mesh_from_py(py_mesh, "mesh");
  if (mesh == nullptr) {
    return nullptr;
  }
  if (resolution < 16 || resolution > 1024) {
    return value_error("resolution must be 16 to 1024, not %d", resolution);
  }
  if (!(falloff > 0.0f && falloff < 64.0f)) {
    return value_error("falloff must be above 0 and below 64, not %g", double(falloff));
  }
  if (max_influences < 1) {
    return value_error("max_influences must be at least 1, not %d", max_influences);
  }
  if (smooth_iterations < 0 || smooth_iterations > 100) {
    return value_error("smooth_iterations must be 0 to 100, not %d", smooth_iterations);
  }
  if (mesh->verts_num == 0) {
    return value_error("mesh '%s' has no vertices", mesh->id.name + 2);
  }
  PyBuf bones_buf;
  if (!bones_buf.acquire(py_bones, 'f', 6, "bones")) {
    return nullptr;
  }
  if (bones_buf.size() % 6 != 0 || bones_buf.size() / 6 > MAX_BONES) {
    return value_error(
        "bones: expected a head and a tail (6 floats) per bone, for 1 to %d bones; "
        "got %lld floats",
        MAX_BONES,
        (long long)bones_buf.size());
  }
  const Span<float> bone_values = bones_buf.span<float>();
  for (const float value : bone_values) {
    if (!std::isfinite(value)) {
      return value_error("bones: values must be finite");
    }
  }
  const int bones_num = int(bone_values.size() / 6);
  const int verts_num = mesh->verts_num;
  if (int64_t(verts_num) * bones_num > MAX_WEIGHTS) {
    return value_error("%d vertices x %d bones is too many weights (at most %lld)",
                       verts_num,
                       bones_num,
                       (long long)MAX_WEIGHTS);
  }
  const Span<float3> positions = mesh->vert_positions();
  for (const float3 &p : positions) {
    if (!(std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z))) {
      return value_error("mesh '%s' has non-finite vertex positions", mesh->id.name + 2);
    }
  }

  /* The grid: the mesh's bounds with two empty voxels all round. */
  float3 lo = positions[0], hi = positions[0];
  for (const float3 &p : positions) {
    lo = math::min(lo, p);
    hi = math::max(hi, p);
  }
  const float extent = math::reduce_max(hi - lo);
  Grid grid;
  grid.h = extent > 0.0f ? extent / float(resolution) : 1.0f;
  grid.dims = int3(int(std::ceil((hi.x - lo.x) / grid.h)) + 4,
                   int(std::ceil((hi.y - lo.y) / grid.h)) + 4,
                   int(std::ceil((hi.z - lo.z) / grid.h)) + 4);
  grid.origin = lo - float3(2.0f * grid.h);
  if (grid.size() > MAX_VOXELS) {
    return value_error("resolution %d needs %lld voxels for this mesh (at most %lld)",
                       resolution,
                       (long long)grid.size(),
                       (long long)MAX_VOXELS);
  }

  const Span<int3> tris = mesh->corner_tris();
  const Span<int> corner_verts = mesh->corner_verts();
  const Span<int2> edges = mesh->edges();
  Array<float> weights(int64_t(verts_num) * bones_num, 0.0f);
  int unreached = 0;
  Array<bool> outside(bones_num, false);
  int outside_num = 0;
  int64_t sealed = 0, solid_num = 0;

  Py_BEGIN_ALLOW_THREADS;
  /* Triangles by vertex. */
  Array<int3> vert_tris(tris.size());
  for (const int64_t t : tris.index_range()) {
    vert_tris[t] = int3(
        corner_verts[tris[t][0]], corner_verts[tris[t][1]], corner_verts[tris[t][2]]);
  }
  Array<uint8_t> state(grid.size(), EMPTY);
  sealed = voxelize(grid, positions, vert_tris, state);

  /* Solid voxels, numbered compactly. */
  Array<int> compact(grid.size(), -1);
  Vector<int64_t> solid;
  for (const int64_t i : IndexRange(grid.size())) {
    if (state[i] != OUTSIDE) {
      compact[i] = int(solid.size());
      solid.append(i);
    }
  }
  solid_num = solid.size();
  Array<int64_t> vertex_voxel(verts_num);
  for (const int v : IndexRange(verts_num)) {
    vertex_voxel[v] = grid.index(grid.cell(positions[v]));
  }
  Vector<Neighbour> neighbours;
  for (int dz = -1; dz <= 1; dz++) {
    for (int dy = -1; dy <= 1; dy++) {
      for (int dx = -1; dx <= 1; dx++) {
        if (dx != 0 || dy != 0 || dz != 0) {
          neighbours.append(
              {int3(dx, dy, dz), grid.h * std::sqrt(float(dx * dx + dy * dy + dz * dz))});
        }
      }
    }
  }
  auto bone_head = [&](const int b) {
    return float3(bone_values[b * 6], bone_values[b * 6 + 1], bone_values[b * 6 + 2]);
  };
  auto bone_tail = [&](const int b) {
    return float3(bone_values[b * 6 + 3], bone_values[b * 6 + 4], bone_values[b * 6 + 5]);
  };

  /* Bones outside the volume, and those left out. */
  {
    Vector<int> along;
    for (const int b : IndexRange(bones_num)) {
      segment_voxels(grid, compact, bone_head(b), bone_tail(b), along);
      outside[b] = along.is_empty();
      outside_num += int(outside[b]);
    }
  }
  const bool skipping = skip_outside && outside_num < bones_num;
  auto skipped = [&](const int b) { return skipping && outside[b]; };

  /* Distances: bone-major while computing, one bone per task. */
  Array<float> dist(int64_t(verts_num) * bones_num, INF);
  if (!solid.is_empty()) {
    threading::parallel_for(IndexRange(bones_num), 1, [&](const IndexRange range) {
      Array<float> scratch(solid.size());
      for (const int b : range) {
        if (skipped(b)) {
          continue;
        }
        bone_distances(grid,
                       compact,
                       solid,
                       neighbours,
                       bone_head(b),
                       bone_tail(b),
                       positions,
                       vertex_voxel,
                       scratch,
                       dist.as_mutable_span().slice(int64_t(b) * verts_num, verts_num));
      }
    });
  }

  /* Weights per vertex. */
  const float epsilon = 0.5f * grid.h;
  const int keep = std::min(max_influences, bones_num);
  Array<uint8_t> fell_back(verts_num, 0);
  threading::parallel_for(IndexRange(verts_num), 1024, [&](const IndexRange range) {
    Vector<int> order;
    Array<float> d(bones_num);
    for (const int v : range) {
      bool reached = false;
      for (const int b : IndexRange(bones_num)) {
        d[b] = dist[int64_t(b) * verts_num + v];
        reached |= d[b] != INF;
      }
      if (!reached) {
        fell_back[v] = 1;
        for (const int b : IndexRange(bones_num)) {
          d[b] = skipped(b) ? INF : dist_to_segment(positions[v], bone_head(b), bone_tail(b));
        }
      }
      /* Relative to the nearest bone, so the values stay in (0, 1] whatever the mesh's scale:
       * absolute ``(d + epsilon) ** -falloff`` overflows (small meshes, high falloff) or
       * underflows to an all-zero row (large ones). */
      float nearest = INF;
      for (const int b : IndexRange(bones_num)) {
        nearest = std::min(nearest, d[b]);
      }
      MutableSpan<float> row = weights.as_mutable_span().slice(int64_t(v) * bones_num, bones_num);
      for (const int b : IndexRange(bones_num)) {
        row[b] = d[b] == INF ? 0.0f : std::pow((nearest + epsilon) / (d[b] + epsilon), falloff);
      }
      keep_largest(row, keep, order);
    }
  });
  for (const uint8_t f : fell_back) {
    unreached += f;
  }

  /* Smooth over the mesh's edges (neighbours weighted by inverse edge length, so a long edge
   * does not pull weights from far away), then cut and normalize again. */
  if (smooth_iterations > 0 && !edges.is_empty()) {
    Array<float> edge_weight(edges.size());
    Array<float> total(verts_num, 0.0f);
    for (const int64_t e : edges.index_range()) {
      const float length = math::distance(positions[edges[e][0]], positions[edges[e][1]]);
      edge_weight[e] = 1.0f / std::max(length, 1e-4f * grid.h);
      total[edges[e][0]] += edge_weight[e];
      total[edges[e][1]] += edge_weight[e];
    }
    Array<float> sum(weights.size());
    for (int iteration = 0; iteration < smooth_iterations; iteration++) {
      sum.fill(0.0f);
      for (const int64_t e : edges.index_range()) {
        const int64_t a = int64_t(edges[e][0]) * bones_num, b = int64_t(edges[e][1]) * bones_num;
        for (const int k : IndexRange(bones_num)) {
          sum[a + k] += edge_weight[e] * weights[b + k];
          sum[b + k] += edge_weight[e] * weights[a + k];
        }
      }
      threading::parallel_for(IndexRange(verts_num), 1024, [&](const IndexRange range) {
        for (const int v : range) {
          if (total[v] == 0.0f) {
            continue;
          }
          for (const int k : IndexRange(bones_num)) {
            const int64_t i = int64_t(v) * bones_num + k;
            weights[i] = 0.5f * weights[i] + 0.5f * sum[i] / total[v];
          }
        }
      });
    }
    threading::parallel_for(IndexRange(verts_num), 1024, [&](const IndexRange range) {
      Vector<int> order;
      for (const int v : range) {
        keep_largest(
            weights.as_mutable_span().slice(int64_t(v) * bones_num, bones_num), keep, order);
      }
    });
  }
  Py_END_ALLOW_THREADS;

  PyObject *bytes = bytes_from(weights.as_span());
  if (bytes == nullptr) {
    return nullptr;
  }
  PyObject *outside_list = PyList_New(outside_num);
  for (int b = 0, i = 0; b < bones_num; b++) {
    if (outside[b]) {
      PyList_SET_ITEM(outside_list, i++, PyLong_FromLong(b));
    }
  }
  const double sealed_share = solid_num > 0 ? double(sealed) / double(solid_num) : 0.0;
  return Py_BuildValue("(NiNd)", bytes, unreached, outside_list, sealed_share);
}

#ifdef __GNUC__
#  pragma GCC diagnostic push
#  pragma GCC diagnostic ignored "-Wcast-function-type"
#endif

PyMethodDef voxel_bind_methods[] = {
    {"voxel_bind", (PyCFunction)py_voxel_bind, METH_VARARGS | METH_KEYWORDS, py_voxel_bind_doc},
    {nullptr, nullptr, 0, nullptr},
};

#ifdef __GNUC__
#  pragma GCC diagnostic pop
#endif

/** \} */

}  // namespace blender::agent
