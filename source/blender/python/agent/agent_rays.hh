/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup pyagent
 *
 * Triangles in a tree of four-wide boxes, for casting very many rays (bakes, vertex occlusion).
 * Against `BLI_kdopbvh.hh` it tests four boxes or four triangles at once, and answers "is
 * anything in the way" without looking for the closest hit.
 */

#pragma once

#include "BLI_array.hh"
#include "BLI_math_vector_types.hh"
#include "BLI_span.hh"

namespace blender::agent {

struct RayHit {
  int tri = -1;
  float distance = 0.0f;
};

class RayTree {
 public:
  /** Four child boxes. A child is a node's index or, below 0, `~index` of a leaf. */
  struct alignas(16) Node {
    /** By side (0 low, 1 high), axis and child. A missing child's box is inside out. */
    float bounds[2][3][4];
    int child[4];
  };
  /** Up to four triangles: by corner, axis and triangle. Missing ones are NaN. */
  struct alignas(16) Leaf {
    float corner[3][3][4];
    int tri[4];
  };

  RayTree() = default;
  /**
   * \param tris: The triangles' corners, into \a corner_verts, whose vertices are at
   * \a positions. Nothing of them is kept. Triangles with a non-finite position are left out.
   * Multi-threaded; the same triangles always give the same tree.
   */
  RayTree(Span<float3> positions, Span<int> corner_verts, Span<int3> tris);

  /**
   * The closest triangle that the ray meets, from either side, at a distance from 0 to under
   * \a reach. A ray through an edge or a vertex shared by triangles never slips between them.
   * \param direction: Unit length (else distances are in its lengths), not zero.
   */
  bool closest(const float3 &origin, const float3 &direction, float reach, RayHit &r_hit) const;

  /** Whether \a closest would find a triangle: faster, as the first one met will do. */
  bool blocked(const float3 &origin, const float3 &direction, float reach) const;

 private:
  /** Around all the triangles. */
  float3 low_ = float3(0.0f), high_ = float3(0.0f);
  Array<Node> nodes_;
  Array<Leaf> leaves_;
};

}  // namespace blender::agent
