/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup pyagent
 *
 * `_agent.quad_remesh`: QuadriFlow with the agent patches. The quads' edge loops follow guide
 * edges, and per-vertex density weights move faces where detail is wanted while keeping the
 * total near the target. The result is a new mesh data-block; the input is not changed.
 */

#include <cmath>
#include <optional>
#include <string>

#include "BLI_array.hh"
#include "BLI_bounds.hh"
#include "BLI_math_vector.hh"
#include "BLI_math_vector_types.hh"
#include "BLI_offset_indices.hh"
#include "BLI_span.hh"

#include "BKE_lib_id.hh"
#include "BKE_mesh.hh"
#include "BKE_mesh_edges.hh"

#include "DNA_mesh_types.h"

#include "MEM_guardedalloc.h"

#ifdef WITH_QUADRIFLOW
#  include "quadriflow_capi.hpp"
#endif

#include "agent_py_module.hh"
#include "agent_py_util.hh"

namespace blender::agent {

#ifdef WITH_QUADRIFLOW

/** Faces QuadriFlow is asked for at most: beyond this it runs out of memory, not quality. */
constexpr int MAX_TARGET_FACES = 2'000'000;
/** Edges shorter than this fraction of the bounding box diagonal count as zero-length. */
constexpr float ZERO_LENGTH = 5e-5f;

/**
 * Why QuadriFlow cannot take \a mesh (it may crash on such input), or an empty string. Boundary
 * edges are fine; edges with more than two faces, flipped neighbors, wire edges and zero-length
 * edges are not (the checks of the Remesh operator).
 */
static std::string unsupported_reason(const Mesh &mesh)
{
  const Span<float3> positions = mesh.vert_positions();
  const Span<int2> edges = mesh.edges();
  const Span<int> corner_verts = mesh.corner_verts();
  const Span<int> corner_edges = mesh.corner_edges();
  Array<int> edge_faces(edges.size(), 0);
  Array<int> edge_vert(edges.size(), -1);
  for (const int corner : corner_verts.index_range()) {
    const int vert = corner_verts[corner];
    const int edge = corner_edges[corner];
    if (++edge_faces[edge] > 2) {
      return "edge " + std::to_string(edge) + " has more than two faces (non-manifold)";
    }
    if (edge_vert[edge] == -1) {
      edge_vert[edge] = vert;
    }
    else if (edge_vert[edge] == vert) {
      return "the faces around edge " + std::to_string(edge) +
             " point opposite ways (recalculate normals)";
    }
  }
  /* Relative to the size: QuadriFlow works on the mesh scaled into a unit box. */
  const std::optional<Bounds<float3>> bounds = bounds::min_max(positions);
  const float min_length = bounds ? ZERO_LENGTH * math::distance(bounds->min, bounds->max) : 0.0f;
  for (const int edge : edges.index_range()) {
    if (edge_faces[edge] == 0) {
      return "edge " + std::to_string(edge) + " has no faces (delete loose geometry)";
    }
    if (math::distance(positions[edges[edge][0]], positions[edges[edge][1]]) <= min_length) {
      return "edge " + std::to_string(edge) + " has (almost) no length (merge by distance)";
    }
  }
  return "";
}

static void no_progress(void * /*data*/, float /*progress*/, int *cancel)
{
  *cancel = 0;
}

/** A new mesh in `bpy.data` (no users, as `bpy.data.meshes.new` makes it). */
static PyObject *new_main_mesh(const char *name)
{
  PyObject *bpy = PyImport_ImportModule("bpy");
  if (bpy == nullptr) {
    return nullptr;
  }
  PyObject *result = nullptr;
  PyObject *data = PyObject_GetAttrString(bpy, "data");
  if (data != nullptr) {
    PyObject *meshes = PyObject_GetAttrString(data, "meshes");
    if (meshes != nullptr) {
      result = PyObject_CallMethod(meshes, "new", "s", name);
      Py_DECREF(meshes);
    }
    Py_DECREF(data);
  }
  Py_DECREF(bpy);
  return result;
}

PyDoc_STRVAR(
    /* Wrap. */
    py_quad_remesh_doc,
    ".. function:: quad_remesh(mesh, target_faces, *, guide_edges=None, density=None, "
    "preserve_sharp=False, preserve_boundary=True, seed=0)\n"
    "\n"
    "   Remesh into quads with QuadriFlow, into a new mesh data-block (``mesh`` is unchanged).\n"
    "\n"
    "   :arg mesh: A manifold mesh (boundaries allowed) without wire edges or edges shorter\n"
    "      than 5e-5 of its bounding box diagonal.\n"
    "   :type mesh: :class:`bpy.types.Mesh`\n"
    "   :arg target_faces: Number of quads wanted (the result lands near it).\n"
    "   :type target_faces: int\n"
    "   :arg guide_edges: int32 pairs of vertex indices, each an edge of ``mesh``: the quads'\n"
    "      edge loops follow these lines (like a boundary). Pairs that are not edges are "
    "skipped.\n"
    "   :type guide_edges: buffer or None\n"
    "   :arg density: float32 per vertex, relative faces per area (1 uniform, 4 four times as\n"
    "      many). Normalized by area so the total stays near ``target_faces``; effective range\n"
    "      1/16 to 16 times the mean.\n"
    "   :type density: buffer or None\n"
    "   :arg preserve_sharp: Keep edges sharper than 60 degrees.\n"
    "   :arg preserve_boundary: Keep the mesh boundary as an edge loop.\n"
    "   :arg seed: Random seed (results are deterministic for a seed).\n"
    "   :return: ``{'mesh': Mesh, 'guide_edges_applied': int}``.\n"
    "   :rtype: dict\n"
    "   :raises ValueError: For bad arguments or a mesh QuadriFlow cannot take.\n"
    "   :raises RuntimeError: When QuadriFlow fails.\n");
static PyObject *py_quad_remesh(PyObject * /*self*/, PyObject *args, PyObject *kw)
{
  static const char *kwlist[] = {"mesh",
                                 "target_faces",
                                 "guide_edges",
                                 "density",
                                 "preserve_sharp",
                                 "preserve_boundary",
                                 "seed",
                                 nullptr};
  PyObject *py_mesh = nullptr, *py_guides = Py_None, *py_density = Py_None;
  int target_faces = 0, preserve_sharp = 0, preserve_boundary = 1, seed = 0;
  if (!PyArg_ParseTupleAndKeywords(args,
                                   kw,
                                   "Oi|$OOppi:quad_remesh",
                                   const_cast<char **>(kwlist),
                                   &py_mesh,
                                   &target_faces,
                                   &py_guides,
                                   &py_density,
                                   &preserve_sharp,
                                   &preserve_boundary,
                                   &seed))
  {
    return nullptr;
  }
  const Mesh *mesh = mesh_from_py(py_mesh, "mesh");
  if (mesh == nullptr) {
    return nullptr;
  }
  if (target_faces <= 0 || target_faces > MAX_TARGET_FACES) {
    return value_error("target_faces must be between 1 and %d", MAX_TARGET_FACES);
  }
  if (mesh->faces_num == 0) {
    return value_error("mesh '%s' has no faces", mesh->id.name + 2);
  }
  const std::string reason = unsupported_reason(*mesh);
  if (!reason.empty()) {
    return value_error("QuadriFlow cannot remesh '%s': %s", mesh->id.name + 2, reason.c_str());
  }
  const int verts_num = mesh->verts_num;

  Array<int> guides;
  if (py_guides != Py_None) {
    PyBuf buf;
    if (!buf.acquire(py_guides, 'i', -1, "guide_edges")) {
      return nullptr;
    }
    if (buf.size() % 2 != 0) {
      return value_error("guide_edges: expected pairs of vertex indices, got %lld values",
                         (long long)buf.size());
    }
    guides = Array<int>(buf.span<int>());
    for (const int v : guides) {
      if (v < 0 || v >= verts_num) {
        return value_error(
            "guide_edges: vertex %d is out of range (the mesh has %d)", v, verts_num);
      }
    }
  }
  Array<float> density;
  if (py_density != Py_None) {
    PyBuf buf;
    if (!buf.acquire(py_density, 'f', -1, "density")) {
      return nullptr;
    }
    if (buf.size() != verts_num) {
      return value_error("density: expected %d values (one per vertex), got %lld",
                         verts_num,
                         (long long)buf.size());
    }
    density = Array<float>(buf.span<float>());
    for (const float d : density) {
      if (!std::isfinite(d) || d < 0.0f) {
        return value_error("density: values must be finite and not negative");
      }
    }
  }

  /* QuadriFlow reads triangles. */
  const Span<int3> corner_tris = mesh->corner_tris();
  Array<int3> vert_tris(corner_tris.size());
  bke::mesh::vert_tris_from_corner_tris(mesh->corner_verts(), corner_tris, vert_tris);

  QuadriflowRemeshData qrd = {};
  qrd.verts = mesh->vert_positions().cast<float>().data();
  qrd.totverts = verts_num;
  qrd.faces = vert_tris.as_span().cast<int>().data();
  qrd.totfaces = int(vert_tris.size());
  qrd.target_faces = target_faces;
  qrd.preserve_sharp = preserve_sharp;
  qrd.preserve_boundary = preserve_boundary;
  qrd.rng_seed = seed;
  qrd.guide_edges = guides.is_empty() ? nullptr : guides.data();
  qrd.totguide_edges = int(guides.size() / 2);
  qrd.vert_density = density.is_empty() ? nullptr : density.data();

  Py_BEGIN_ALLOW_THREADS;
  QFLOW_quadriflow_remesh(&qrd, no_progress, nullptr);
  Py_END_ALLOW_THREADS;

  if (qrd.out_faces == nullptr || qrd.out_totfaces == 0) {
    MEM_SAFE_DELETE(qrd.out_faces);
    MEM_SAFE_DELETE(qrd.out_verts);
    PyErr_Format(PyExc_RuntimeError,
                 "QuadriFlow failed on '%s' (try another seed or target_faces)",
                 mesh->id.name + 2);
    return nullptr;
  }

  Mesh *result = BKE_mesh_new_nomain(qrd.out_totverts, 0, qrd.out_totfaces, qrd.out_totfaces * 4);
  BKE_mesh_copy_parameters(result, mesh);
  offset_indices::fill_constant_group_size(4, 0, result->face_offsets_for_write());
  result->vert_positions_for_write().copy_from(
      Span(reinterpret_cast<const float3 *>(qrd.out_verts), qrd.out_totverts));
  result->corner_verts_for_write().copy_from(Span(qrd.out_faces, qrd.out_totfaces * 4));
  bke::mesh_calc_edges(*result, false, false);
  MEM_delete(qrd.out_faces);
  MEM_delete(qrd.out_verts);

  const std::string name = std::string(mesh->id.name + 2) + "_quad";
  PyObject *py_result = new_main_mesh(name.c_str());
  Mesh *dst = py_result ? mesh_from_py(py_result, "result") : nullptr;
  if (dst == nullptr) {
    BKE_id_free(nullptr, result);
    Py_XDECREF(py_result);
    return nullptr;
  }
  /* Frees `result`. */
  BKE_mesh_nomain_to_mesh(result, dst, nullptr, false);

  PyObject *ret = PyDict_New();
  PyDict_SetItemString(ret, "mesh", py_result);
  Py_DECREF(py_result);
  PyObject *applied = PyLong_FromLong(qrd.out_totguide_edges_applied);
  PyDict_SetItemString(ret, "guide_edges_applied", applied);
  Py_DECREF(applied);
  return ret;
}

#endif /* WITH_QUADRIFLOW */

PyMethodDef remesh_methods[] = {
#ifdef WITH_QUADRIFLOW
    {"quad_remesh", (PyCFunction)py_quad_remesh, METH_VARARGS | METH_KEYWORDS, py_quad_remesh_doc},
#endif
    {nullptr, nullptr, 0, nullptr},
};

}  // namespace blender::agent
