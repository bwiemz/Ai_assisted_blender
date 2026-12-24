/* SPDX-FileCopyrightText: 2019 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#ifndef QUADRIFLOW_CAPI_HPP
#define QUADRIFLOW_CAPI_HPP

#ifdef __cplusplus
extern "C" {
#endif

struct QuadriflowRemeshData {
  const float *verts;
  const int *faces;
  int totfaces;
  int totverts;

  float *out_verts;
  int *out_faces;
  int out_totverts;
  int out_totfaces;

  int target_faces;
  bool preserve_sharp;
  bool preserve_boundary;
  bool adaptive_scale;
  bool minimum_cost_flow;
  bool aggresive_sat;
  int rng_seed;

  /* Optional (zero-initialize the struct to leave them out). */

  /** Pairs of input vertex indices, each an edge of the input mesh: the quads' edges follow
   * these lines. */
  const int *guide_edges;
  int totguide_edges;
  /** Per input vertex: relative face density (1 = uniform; 4 = four times the faces per area).
   * Normalized so the area-weighted mean is 1, keeping #target_faces. */
  const float *vert_density;

  /** Output: guide edges found in the mesh and constrained. */
  int out_totguide_edges_applied;
};

void QFLOW_quadriflow_remesh(QuadriflowRemeshData *qrd,
                             void (*update_cb)(void *, float progress, int *cancel),
                             void *update_cb_data);

#ifdef __cplusplus
}
#endif

#endif  // QUADRIFLOW_CAPI_HPP
