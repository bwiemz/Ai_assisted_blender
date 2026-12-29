/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup pyagent
 */

#include "BLI_span.hh"
#include "BLI_utildefines.hh"
#include "BLI_vector.hh"

#include "agent_py_module.hh"

namespace blender::agent {

/** Version of the native API; `agent.core_version` reports it. */
static constexpr const char *CORE_VERSION = "1.4";

/**
 * Every feature's method table. A feature file's table must be listed here: referencing it is
 * also what makes the linker pull that object file out of the static library.
 */
static Span<const PyMethodDef *> feature_tables()
{
  static const PyMethodDef *tables[] = {
      mesh_health_methods,
      checkpoint_methods,
      raster_view_methods,
      sculpt_methods,
      sculpt_index_methods,
      remesh_methods,
      distance_methods,
      uv_raster_methods,
      voxel_bind_methods,
      mesh_maps_methods,
      xpbd_methods,
      tex2d_methods,
      terrain_methods,
      cloud_methods,
      voxel_hull_methods,
      dense_methods,
      attribute_hash_methods,
      spring_methods,
      graph_methods,
      contact_methods,
      weights_methods,
      nearest_methods,
      uv_pack_methods,
      image_methods,
      break_methods,
  };
  return Span<const PyMethodDef *>(tables, ARRAY_SIZE(tables));
}

static Vector<PyMethodDef> &all_methods()
{
  static Vector<PyMethodDef> methods = [] {
    Vector<PyMethodDef> result;
    for (const PyMethodDef *table : feature_tables()) {
      for (const PyMethodDef *def = table; def->ml_name; def++) {
        result.append(*def);
      }
    }
    result.append({nullptr, nullptr, 0, nullptr});
    return result;
  }();
  return methods;
}

PyDoc_STRVAR(
    /* Wrap. */
    M_agent_doc,
    "BlenderAgent native core.\n"
    "\n"
    "Low-level functions on meshes and buffers. Use the ``agent`` package, which wraps these\n"
    "with world-space, object-level helpers.");

static PyModuleDef M_agent_module_def = {
    /*m_base*/ PyModuleDef_HEAD_INIT,
    /*m_name*/ "_agent",
    /*m_doc*/ M_agent_doc,
    /*m_size*/ 0,
    /*m_methods*/ nullptr, /* Set in #BPyInit__agent. */
    /*m_slots*/ nullptr,
    /*m_traverse*/ nullptr,
    /*m_clear*/ nullptr,
    /*m_free*/ nullptr,
};

}  // namespace blender::agent

namespace blender {

PyMODINIT_FUNC BPyInit__agent()
{
  agent::checkpoint_module_init();
  agent::sculpt_index_module_init();
  agent::M_agent_module_def.m_methods = agent::all_methods().data();
  PyObject *module = PyModule_Create(&agent::M_agent_module_def);
  if (module == nullptr) {
    return nullptr;
  }
  if (PyModule_AddStringConstant(module, "__version__", agent::CORE_VERSION) != 0) {
    Py_DECREF(module);
    return nullptr;
  }
  return module;
}

}  // namespace blender
