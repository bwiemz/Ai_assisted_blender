/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup pyagent
 *
 * `_agent.vertex_weights` and `_agent.vertex_weights_assign`: a mesh's vertex group weights as
 * arrays. The Python API gives them one vertex and one group at a time only, about a microsecond
 * each way: seconds for a skinned character, several times over in one export check.
 */

#include <algorithm>
#include <cmath>
#include <cstdint>

#include "MEM_guardedalloc.h"

#include "BLI_array.hh"
#include "BLI_index_range.hh"
#include "BLI_offset_indices.hh"
#include "BLI_span.hh"
#include "BLI_task.hh"
#include "BLI_vector.hh"

#include "BKE_mesh.hh"
#include "BKE_mesh_types.hh"

#include "DNA_mesh_types.h"
#include "DNA_meshdata_types.h"

#include "DEG_depsgraph.hh"

#include "agent_py_module.hh"
#include "agent_py_util.hh"

namespace blender::agent {

/** False with `ValueError` set when the mesh is in edit mode (its arrays are stale there). */
static bool check_object_mode(const Mesh &mesh)
{
  if (mesh.runtime->edit_mesh) {
    value_error("mesh '%s' is in edit mode; leave edit mode first", mesh.id.name + 2);
    return false;
  }
  return true;
}

/* -------------------------------------------------------------------- */
/** \name Reading
 * \{ */

PyDoc_STRVAR(
    /* Wrap. */
    py_vertex_weights_doc,
    ".. function:: vertex_weights(mesh)\n"
    "\n"
    "   Every vertex group weight of a mesh. (In edit mode, those from before it, as\n"
    "   ``mesh.vertices`` gives them.)\n"
    "\n"
    "   :arg mesh: The mesh.\n"
    "   :type mesh: :class:`bpy.types.Mesh`\n"
    "   :return: ``(offsets, groups, weights)``: vertex ``i``'s entries are those from\n"
    "      ``offsets[i]`` to ``offsets[i + 1]`` (int32, a number more than vertices) of "
    "``groups``\n"
    "      (int32, the group's index in its object) and ``weights`` (float32).\n"
    "   :rtype: tuple[bytes, bytes, bytes]\n");
static PyObject *py_vertex_weights(PyObject * /*self*/, PyObject *args, PyObject *kwargs)
{
  PyObject *py_mesh = nullptr;
  static const char *kwlist[] = {"mesh", nullptr};
  if (!PyArg_ParseTupleAndKeywords(
          args, kwargs, "O:vertex_weights", const_cast<char **>(kwlist), &py_mesh))
  {
    return nullptr;
  }
  const Mesh *mesh = mesh_from_py(py_mesh, "mesh");
  if (mesh == nullptr) {
    return nullptr;
  }
  const Span<MDeformVert> verts = mesh->deform_verts();
  Array<int> offsets(mesh->verts_num + 1, 0);
  int64_t total = 0;
  for (const int i : verts.index_range()) {
    offsets[i] = int(total);
    total += verts[i].totweight;
    if (total > INT32_MAX) {
      return value_error("mesh '%s' has over 2^31 weights", mesh->id.name + 2);
    }
  }
  if (!verts.is_empty()) {
    offsets.last() = int(total);
  }

  PyObject *groups = PyBytes_FromStringAndSize(nullptr, Py_ssize_t(total * sizeof(int)));
  PyObject *weights = PyBytes_FromStringAndSize(nullptr, Py_ssize_t(total * sizeof(float)));
  if (groups == nullptr || weights == nullptr) {
    Py_XDECREF(groups);
    Py_XDECREF(weights);
    return nullptr;
  }
  int *group_data = reinterpret_cast<int *>(PyBytes_AS_STRING(groups));
  float *weight_data = reinterpret_cast<float *>(PyBytes_AS_STRING(weights));
  threading::parallel_for(verts.index_range(), 4096, [&](const IndexRange range) {
    for (const int64_t i : range) {
      const Span<MDeformWeight> entries(verts[i].dw, verts[i].totweight);
      for (const int64_t k : entries.index_range()) {
        group_data[offsets[i] + k] = int(entries[k].def_nr);
        weight_data[offsets[i] + k] = entries[k].weight;
      }
    }
  });
  return Py_BuildValue("(NNN)", bytes_from(offsets.as_span()), groups, weights);
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Writing
 * \{ */

/**
 * Set \a vert's weights in \a groups to \a weights (above 0; else it leaves the group). Its other
 * entries stay as they are, before these.
 */
static void assign_vert(MDeformVert &vert,
                        const Span<int> columns,
                        const Span<int> groups,
                        const Span<float> weights)
{
  Vector<MDeformWeight, 32> entries;
  for (const MDeformWeight &entry : Span<MDeformWeight>(vert.dw, vert.totweight)) {
    if (entry.def_nr >= uint(columns.size()) || columns[entry.def_nr] == -1) {
      entries.append(entry);
    }
  }
  for (const int64_t k : groups.index_range()) {
    if (weights[k] > 0.0f) {
      MDeformWeight entry = {};
      entry.def_nr = uint(groups[k]);
      entry.weight = weights[k];
      entries.append(entry);
    }
  }
  if (entries.size() != vert.totweight) {
    MEM_SAFE_DELETE(vert.dw);
    if (!entries.is_empty()) {
      vert.dw = MEM_new_array_uninitialized<MDeformWeight>(size_t(entries.size()), __func__);
    }
    vert.totweight = int(entries.size());
  }
  std::copy(entries.begin(), entries.end(), vert.dw);
}

PyDoc_STRVAR(
    /* Wrap. */
    py_vertex_weights_assign_doc,
    ".. function:: vertex_weights_assign(mesh, groups, weights, *, vertices=None)\n"
    "\n"
    "   Set vertices' weights in some vertex groups, leaving their other groups alone.\n"
    "\n"
    "   :arg mesh: The mesh, not in edit mode.\n"
    "   :type mesh: :class:`bpy.types.Mesh`\n"
    "   :arg groups: Int32 indices of the groups, each once.\n"
    "   :arg weights: Float32, a row of ``len(groups)`` per vertex: its weight in each group. A\n"
    "      vertex leaves the groups where its weight is not above 0.\n"
    "   :arg vertices: Int32 vertex indices, each once, of the rows; every vertex by default.\n"
    "   :rtype: None\n");
static PyObject *py_vertex_weights_assign(PyObject * /*self*/, PyObject *args, PyObject *kwargs)
{
  PyObject *py_mesh = nullptr, *py_groups = nullptr, *py_weights = nullptr, *py_verts = Py_None;
  static const char *kwlist[] = {"mesh", "groups", "weights", "vertices", nullptr};
  if (!PyArg_ParseTupleAndKeywords(args,
                                   kwargs,
                                   "OOO|$O:vertex_weights_assign",
                                   const_cast<char **>(kwlist),
                                   &py_mesh,
                                   &py_groups,
                                   &py_weights,
                                   &py_verts))
  {
    return nullptr;
  }
  Mesh *mesh = mesh_from_py(py_mesh, "mesh");
  if (mesh == nullptr || !check_object_mode(*mesh)) {
    return nullptr;
  }
  PyBuf groups_buf, weights_buf, verts_buf;
  if (!groups_buf.acquire(py_groups, 'i', -1, "groups") ||
      !weights_buf.acquire(py_weights, 'f', -1, "weights"))
  {
    return nullptr;
  }
  const Span<int> groups = groups_buf.span<int>();
  const Span<float> weights = weights_buf.span<float>();
  Span<int> verts;
  if (py_verts != Py_None) {
    if (!verts_buf.acquire(py_verts, 'i', -1, "vertices")) {
      return nullptr;
    }
    verts = verts_buf.span<int>();
    Array<bool> seen(mesh->verts_num, false);
    for (const int vert : verts) {
      if (vert < 0 || vert >= mesh->verts_num || seen[vert]) {
        return value_error("vertices: %d is not one of the mesh's %d vertices, or is there twice",
                           vert,
                           mesh->verts_num);
      }
      seen[vert] = true;
    }
  }
  const int64_t rows = py_verts == Py_None ? mesh->verts_num : verts.size();
  if (weights.size() != rows * groups.size()) {
    return value_error("weights: %lld numbers, not %lld rows of %lld",
                       static_cast<long long>(weights.size()),
                       static_cast<long long>(rows),
                       static_cast<long long>(groups.size()));
  }
  for (const float weight : weights) {
    if (!std::isfinite(weight)) {
      return value_error("weights: they must be finite numbers");
    }
  }
  int most = -1;
  for (const int group : groups) {
    if (group < 0 || group > UINT16_MAX) {
      return value_error("groups: %d is not a vertex group's index", group);
    }
    most = std::max(most, group);
  }
  Array<int> columns(most + 1, -1);
  for (const int64_t k : groups.index_range()) {
    if (columns[groups[k]] != -1) {
      return value_error("groups: %d is there twice", groups[k]);
    }
    columns[groups[k]] = int(k);
  }
  if (rows == 0 || groups.is_empty()) {
    Py_RETURN_NONE;
  }

  MutableSpan<MDeformVert> deform_verts = mesh->deform_verts_for_write();
  threading::parallel_for(IndexRange(rows), 1024, [&](const IndexRange range) {
    for (const int64_t row : range) {
      const int64_t vert = verts.is_empty() ? row : verts[row];
      assign_vert(
          deform_verts[vert], columns, groups, weights.slice(row * groups.size(), groups.size()));
    }
  });
  DEG_id_tag_update(&mesh->id, ID_RECALC_GEOMETRY | ID_RECALC_SYNC_TO_EVAL);
  Py_RETURN_NONE;
}

/** \} */

#ifdef __GNUC__
#  pragma GCC diagnostic push
#  pragma GCC diagnostic ignored "-Wcast-function-type"
#endif

PyMethodDef weights_methods[] = {
    {"vertex_weights",
     (PyCFunction)py_vertex_weights,
     METH_VARARGS | METH_KEYWORDS,
     py_vertex_weights_doc},
    {"vertex_weights_assign",
     (PyCFunction)py_vertex_weights_assign,
     METH_VARARGS | METH_KEYWORDS,
     py_vertex_weights_assign_doc},
    {nullptr, nullptr, 0, nullptr},
};

#ifdef __GNUC__
#  pragma GCC diagnostic pop
#endif

}  // namespace blender::agent
