/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup pyagent
 *
 * The `_agent` module: BlenderAgent's native core. Each feature lives in its own
 * `agent_<feature>.cc` and contributes its functions through the declarations below.
 * Python code uses the `agent` package (scripts/modules/agent), which wraps these.
 */

#pragma once

#include <Python.h>

namespace blender::agent {

/* Each feature file defines a nullptr-terminated method table. Declare a new feature's table
 * here and list it in `feature_tables()` in agent_py_module.cc. */
extern PyMethodDef mesh_health_methods[];
extern PyMethodDef raster_view_methods[];
extern PyMethodDef checkpoint_methods[];
extern PyMethodDef sculpt_methods[];
extern PyMethodDef sculpt_index_methods[];
extern PyMethodDef remesh_methods[];
extern PyMethodDef distance_methods[];
extern PyMethodDef uv_raster_methods[];
extern PyMethodDef voxel_bind_methods[];
extern PyMethodDef mesh_maps_methods[];
extern PyMethodDef xpbd_methods[];
extern PyMethodDef tex2d_methods[];
extern PyMethodDef terrain_methods[];
extern PyMethodDef cloud_methods[];
extern PyMethodDef voxel_hull_methods[];
extern PyMethodDef dense_methods[];
extern PyMethodDef attribute_hash_methods[];
extern PyMethodDef spring_methods[];
extern PyMethodDef graph_methods[];
extern PyMethodDef contact_methods[];
extern PyMethodDef weights_methods[];
extern PyMethodDef nearest_methods[];
extern PyMethodDef uv_pack_methods[];
extern PyMethodDef image_methods[];
extern PyMethodDef break_methods[];

/** Register the checkpoint list's load and exit hooks (idempotent; called at module init). */
void checkpoint_module_init();
/** Register the sculpt index cache's load and exit hooks (idempotent; called at module init). */
void sculpt_index_module_init();

}  // namespace blender::agent

namespace blender {

PyMODINIT_FUNC BPyInit__agent();

}  // namespace blender
