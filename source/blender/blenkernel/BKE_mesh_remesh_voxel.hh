/* SPDX-FileCopyrightText: 2019 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup bke
 */

#pragma once

#include "BLI_math_vector_types.hh"
#include "BLI_span.hh"

namespace blender {

struct Mesh;
struct ModifierData;
struct Object;
struct ReportList;

Mesh *BKE_mesh_remesh_voxel_fix_poles(const Mesh *mesh);
Mesh *BKE_mesh_remesh_voxel(const Mesh *mesh,
                            float voxel_size,
                            float adaptivity,
                            float isovalue,
                            const Object *object,
                            ModifierData *modifier_data);
Mesh *BKE_mesh_remesh_voxel(
    const Mesh *mesh, float voxel_size, float adaptivity, float isovalue, ReportList *reports);
/**
 * \param guide_edges: Pairs of vertex indices, each pair an edge of \a mesh. Edge loops of the
 * result follow these edges.
 */
Mesh *BKE_mesh_remesh_quadriflow(const Mesh *mesh,
                                 int target_faces,
                                 int seed,
                                 bool preserve_sharp,
                                 bool preserve_boundary,
                                 bool adaptive_scale,
                                 Span<int2> guide_edges,
                                 void (*update_cb)(void *, float progress, int *cancel),
                                 void *update_cb_data);

namespace bke {
void mesh_remesh_reproject_attributes(const Mesh &src, Mesh &dst);
}

}  // namespace blender
