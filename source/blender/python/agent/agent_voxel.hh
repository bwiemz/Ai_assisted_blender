/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup pyagent
 *
 * Solid voxels of a triangle mesh: the surface's voxels, and the inside the outside flood does
 * not reach (or reaches only through holes the surface's winding number closes). Shared by
 * voxel binding (skin weights) and collision hulls.
 */

#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>

#include "BLI_math_vector_types.hh"
#include "BLI_span.hh"

namespace blender::agent {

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

/**
 * Mark the voxels the triangles touch as #SURFACE, flood the outside (#OUTSIDE) from the
 * border, and seal the holes the flood came through: what is left #EMPTY is inside.
 * \a state must hold #EMPTY for every voxel; \a tris index \a positions.
 *
 * \return How many voxels sealing made solid.
 */
int64_t voxelize(const Grid &grid,
                 Span<float3> positions,
                 Span<int3> tris,
                 MutableSpan<uint8_t> state);

}  // namespace blender::agent
