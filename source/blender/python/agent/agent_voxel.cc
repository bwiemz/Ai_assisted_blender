/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup pyagent
 */

#include <algorithm>
#include <cmath>

#include "BLI_array.hh"
#include "BLI_math_vector.hh"
#include "BLI_task.hh"
#include "BLI_vector.hh"

#include "agent_voxel.hh"

namespace blender::agent {

/* -------------------------------------------------------------------- */
/** \name Voxel grid
 * \{ */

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
int64_t voxelize(const Grid &grid,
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

}  // namespace blender::agent
