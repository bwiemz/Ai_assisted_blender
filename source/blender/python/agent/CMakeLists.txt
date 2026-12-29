# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# BlenderAgent native core: the `_agent` Python module.

set(INC
  .
  ../../editors/include
  ../../makesrna
)

set(INC_SYS
)

set(SRC
  agent_attribute_hash.cc
  agent_break.cc
  agent_checkpoint.cc
  agent_cloud.cc
  agent_contact.cc
  agent_dense.cc
  agent_distance.cc
  agent_graph.cc
  agent_image.cc
  agent_mesh_health.cc
  agent_mesh_maps.cc
  agent_nearest.cc
  agent_py_module.cc
  agent_py_util.cc
  agent_raster_view.cc
  agent_rays.cc
  agent_remesh.cc
  agent_sculpt.cc
  agent_sculpt_index.cc
  agent_spring.cc
  agent_uv_pack.cc
  agent_uv_raster.cc
  agent_voxel.cc
  agent_voxel_bind.cc
  agent_voxel_hull.cc
  agent_weights.cc
  agent_tex2d.cc
  agent_terrain.cc
  agent_xpbd.cc

  agent_distance.hh
  agent_py_module.hh
  agent_py_util.hh
  agent_rays.hh
  agent_sculpt_index.hh
  agent_uv_raster.hh
  agent_voxel.hh
)

set(LIB
  PRIVATE bf::blenkernel
  PRIVATE bf::blenlib
  PRIVATE bf::blenloader
  PRIVATE bf::depsgraph
  PRIVATE bf::dna
  PRIVATE bf::geometry
  PRIVATE bf::imbuf
  PRIVATE bf::intern::guardedalloc
  PRIVATE bf::windowmanager
  PRIVATE bf::dependencies::optional::python
  PRIVATE bf::dependencies::optional::tbb
  PRIVATE bf::extern::xxhash
  bf_python_ext
  # Checkpoint restore performs a global-undo step, which flushes and resets editor data.
  bf_editor_render
  bf_editor_util
)

if(WITH_QUADRIFLOW)
  list(APPEND INC
    ../../../../intern/quadriflow
  )
  list(APPEND LIB
    bf_intern_quadriflow
  )
  add_definitions(-DWITH_QUADRIFLOW)
endif()

if(WITH_UV_SLIM)
  add_definitions(-DWITH_UV_SLIM)
endif()

if(WITH_BULLET)
  list(APPEND LIB
    PRIVATE bf::dependencies::optional::bullet
  )
  # As Bullet itself is built: its headers have other types without it.
  add_definitions(-DBT_USE_DOUBLE_PRECISION)
endif()

blender_add_lib(bf_python_agent "${SRC}" "${INC}" "${INC_SYS}" "${LIB}")
