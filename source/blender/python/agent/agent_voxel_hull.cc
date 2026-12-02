/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup pyagent
 *
 * `_agent.voxelize`: a mesh's solid voxels, for convex decomposition into collision hulls
 * (agent.export.collision).
 */

#include <cmath>

#include "BLI_array.hh"
#include "BLI_math_matrix.hh"
#include "BLI_math_vector.hh"

#include "BKE_mesh.hh"

#include "DNA_mesh_types.h"

#include "agent_py_module.hh"
#include "agent_py_util.hh"
#include "agent_voxel.hh"

namespace blender::agent {

static constexpr int64_t MAX_VOXELS = int64_t(1) << 26;

PyDoc_STRVAR(
    /* Wrap. */
    py_voxelize_doc,
    ".. function:: voxelize(mesh, matrix, resolution)\n"
    "\n"
    "   The mesh's solid voxels: those its triangles touch, and those inside it. Inside is what\n"
    "   the outside, flooded in from the grid's border, does not reach, and what it reaches\n"
    "   through holes in the surface but the surface's winding number (counted along grid lines\n"
    "   from both ends of each axis) puts inside in four of six counts; so its triangles should\n"
    "   face outwards. The grid is cubic voxels over the transformed mesh's bounds with two "
    "empty\n"
    "   voxels all round.\n"
    "\n"
    "   :arg mesh: The mesh (its vertex positions as stored; no modifiers).\n"
    "   :arg matrix: 4x4 transform applied to the positions first (the identity for object "
    "space).\n"
    "   :arg resolution: Voxels along the transformed mesh's longest side (4 to 1024).\n"
    "   :return: ``occupancy``: bytes of ``dims`` x*y*z, 1 solid, 0 outside, x fastest (a numpy\n"
    "      array of shape ``(z, y, x)``); ``origin``: the grid's lowest corner; ``cell``: the\n"
    "      voxels' size; ``dims``: voxels along x, y and z; ``sealed``: how many solid voxels\n"
    "      only the winding count found (0 for a closed mesh).\n"
    "   :rtype: dict\n");
static PyObject *py_voxelize(PyObject * /*self*/, PyObject *args, PyObject *kw)
{
  PyObject *py_mesh = nullptr, *py_matrix = nullptr;
  int resolution = 64;
  static const char *kwlist[] = {"mesh", "matrix", "resolution", nullptr};
  if (!PyArg_ParseTupleAndKeywords(args,
                                   kw,
                                   "OOi:voxelize",
                                   const_cast<char **>(kwlist),
                                   &py_mesh,
                                   &py_matrix,
                                   &resolution))
  {
    return nullptr;
  }
  Mesh *mesh = mesh_from_py(py_mesh, "mesh");
  if (mesh == nullptr) {
    return nullptr;
  }
  float4x4 matrix;
  if (!matrix_from_py(py_matrix, "matrix", matrix)) {
    return nullptr;
  }
  if (resolution < 4 || resolution > 1024) {
    return value_error("resolution must be 4 to 1024, not %d", resolution);
  }
  const Span<int3> corner_tris = mesh->corner_tris();
  if (corner_tris.is_empty()) {
    return value_error("mesh '%s' has no faces to voxelize", mesh->id.name + 2);
  }
  const Span<float3> source = mesh->vert_positions();
  Array<float3> positions(source.size());
  for (const int64_t i : source.index_range()) {
    positions[i] = math::transform_point(matrix, source[i]);
    if (!(std::isfinite(positions[i].x) && std::isfinite(positions[i].y) &&
          std::isfinite(positions[i].z)))
    {
      return value_error("mesh '%s' has non-finite vertex positions (after the matrix)",
                         mesh->id.name + 2);
    }
  }
  float3 lo = positions[0], hi = positions[0];
  for (const float3 &p : positions) {
    lo = math::min(lo, p);
    hi = math::max(hi, p);
  }
  const float extent = math::reduce_max(hi - lo);
  if (!(extent > 0.0f)) {
    return value_error("mesh '%s' has no extent to voxelize", mesh->id.name + 2);
  }
  Grid grid;
  grid.h = extent / float(resolution);
  grid.dims = int3(int(std::ceil((hi.x - lo.x) / grid.h)) + 4,
                   int(std::ceil((hi.y - lo.y) / grid.h)) + 4,
                   int(std::ceil((hi.z - lo.z) / grid.h)) + 4);
  grid.origin = lo - float3(2.0f * grid.h);
  if (grid.size() > MAX_VOXELS) {
    return value_error("resolution %d needs %lld voxels for this mesh (at most %lld)",
                       resolution,
                       (long long)grid.size(),
                       (long long)MAX_VOXELS);
  }
  const Span<int> corner_verts = mesh->corner_verts();
  Array<uint8_t> occupancy(grid.size());
  int64_t sealed = 0;

  Py_BEGIN_ALLOW_THREADS;
  Array<int3> tris(corner_tris.size());
  for (const int64_t t : corner_tris.index_range()) {
    tris[t] = int3(corner_verts[corner_tris[t][0]],
                   corner_verts[corner_tris[t][1]],
                   corner_verts[corner_tris[t][2]]);
  }
  Array<uint8_t> state(grid.size(), EMPTY);
  sealed = voxelize(grid, positions, tris, state);
  for (const int64_t i : state.index_range()) {
    occupancy[i] = state[i] == OUTSIDE ? 0 : 1;
  }
  Py_END_ALLOW_THREADS;

  PyObject *bytes = bytes_from(occupancy.as_span());
  if (bytes == nullptr) {
    return nullptr;
  }
  return Py_BuildValue("{s:N,s:(fff),s:f,s:(iii),s:L}",
                       "occupancy",
                       bytes,
                       "origin",
                       grid.origin.x,
                       grid.origin.y,
                       grid.origin.z,
                       "cell",
                       grid.h,
                       "dims",
                       grid.dims.x,
                       grid.dims.y,
                       grid.dims.z,
                       "sealed",
                       (long long)sealed);
}

#ifdef __GNUC__
#  pragma GCC diagnostic push
#  pragma GCC diagnostic ignored "-Wcast-function-type"
#endif

PyMethodDef voxel_hull_methods[] = {
    {"voxelize", (PyCFunction)py_voxelize, METH_VARARGS | METH_KEYWORDS, py_voxelize_doc},
    {nullptr, nullptr, 0, nullptr},
};

#ifdef __GNUC__
#  pragma GCC diagnostic pop
#endif

}  // namespace blender::agent
