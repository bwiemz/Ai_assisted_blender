/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup pyagent
 *
 * `_agent.surface_tree`, `_agent.surface_nearest` and `_agent.surface_cast`: the points of a
 * triangle surface nearest to many points, or first hit by many rays, at once. The same answers as
 * `mathutils.bvhtree.BVHTree`, whose trees are built from Python lists and asked one at a time.
 */

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>

#include "BLI_array.hh"
#include "BLI_index_range.hh"
#include "BLI_kdopbvh.hh"
#include "BLI_math_geom.hh"
#include "BLI_math_vector.hh"
#include "BLI_math_vector_types.hh"
#include "BLI_span.hh"
#include "BLI_task.hh"

#include "agent_py_module.hh"
#include "agent_py_util.hh"

namespace blender::agent {

static const char *SURFACE_CAPSULE = "_agent.surface_tree";

/** Triangles and the tree over them, owned by a Python capsule. */
struct SurfaceTree {
  Array<float3> positions;
  Array<int3> tris;
  BVHTree *tree = nullptr;

  ~SurfaceTree()
  {
    if (tree) {
      BLI_bvhtree_free(tree);
    }
  }
};

static void surface_capsule_free(PyObject *capsule)
{
  delete static_cast<SurfaceTree *>(PyCapsule_GetPointer(capsule, SURFACE_CAPSULE));
}

/** One point's query: which triangles count, and the nearest so far. */
struct NearestQuery {
  const SurfaceTree &surface;
  /** Only triangles whose normal does not point against this, unless null. */
  const float3 *way;
};

static void nearest_tri_cb(void *userdata, int index, const float co[3], BVHTreeNearest *nearest)
{
  const NearestQuery &query = *static_cast<const NearestQuery *>(userdata);
  const int3 &tri = query.surface.tris[index];
  const float3 &a = query.surface.positions[tri.x];
  const float3 &b = query.surface.positions[tri.y];
  const float3 &c = query.surface.positions[tri.z];
  float3 point;
  closest_on_tri_to_point_v3(point, co, a, b, c);
  const float dist_sq = math::distance_squared(float3(co), point);
  if (!(dist_sq < nearest->dist_sq)) {
    return;
  }
  if (query.way && math::dot(math::cross(b - a, c - a), *query.way) < 0.0f) {
    return;
  }
  nearest->index = index;
  nearest->dist_sq = dist_sq;
  copy_v3_v3(nearest->co, point);
}

static void cast_tri_cb(void *userdata, int index, const BVHTreeRay *ray, BVHTreeRayHit *hit)
{
  const SurfaceTree &surface = *static_cast<const SurfaceTree *>(userdata);
  const int3 &tri = surface.tris[index];
  float dist;
  if (isect_ray_tri_watertight_v3(ray->origin,
                                  ray->isect_precalc,
                                  surface.positions[tri.x],
                                  surface.positions[tri.y],
                                  surface.positions[tri.z],
                                  &dist,
                                  nullptr) &&
      dist >= 0.0f && dist < hit->dist)
  {
    hit->index = index;
    hit->dist = dist;
  }
}

PyDoc_STRVAR(
    /* Wrap. */
    py_surface_tree_doc,
    ".. function:: surface_tree(positions, tris)\n"
    "\n"
    "   A tree over triangles, for :func:`surface_nearest` and :func:`surface_cast`. It keeps "
    "its\n"
    "   own copy of them.\n"
    "\n"
    "   :arg positions: Float32, 3 per vertex, finite.\n"
    "   :arg tris: Int32, 3 vertex indices per triangle.\n"
    "   :return: An opaque handle.\n");
static PyObject *py_surface_tree(PyObject * /*self*/, PyObject *args, PyObject *kwargs)
{
  PyObject *py_positions = nullptr, *py_tris = nullptr;
  static const char *kwlist[] = {"positions", "tris", nullptr};
  if (!PyArg_ParseTupleAndKeywords(
          args, kwargs, "OO:surface_tree", const_cast<char **>(kwlist), &py_positions, &py_tris))
  {
    return nullptr;
  }
  PyBuf positions_buf, tris_buf;
  if (!positions_buf.acquire(py_positions, 'f', -1, "positions") ||
      !tris_buf.acquire(py_tris, 'i', -1, "tris"))
  {
    return nullptr;
  }
  if (positions_buf.size() % 3 != 0 || tris_buf.size() % 3 != 0) {
    return value_error("positions and tris must have 3 numbers per vertex and per triangle");
  }
  const Span<float3> positions = positions_buf.span<float>().cast<float3>();
  const Span<int3> tris = tris_buf.span<int>().cast<int3>();
  if (tris.is_empty() || tris.size() > INT32_MAX) {
    return value_error("tris must hold 1 to 2^31 triangles");
  }
  for (const float3 &co : positions) {
    if (!std::isfinite(co.x) || !std::isfinite(co.y) || !std::isfinite(co.z)) {
      return value_error("positions must be finite numbers");
    }
  }
  for (const int3 &tri : tris) {
    for (const int k : IndexRange(3)) {
      if (tri[k] < 0 || tri[k] >= positions.size()) {
        return value_error("tris: %d is not one of the %lld vertices",
                           tri[k],
                           static_cast<long long>(positions.size()));
      }
    }
  }

  SurfaceTree *surface = new SurfaceTree{Array<float3>(positions), Array<int3>(tris), nullptr};
  Py_BEGIN_ALLOW_THREADS;
  /* The tree type and axes of #mathutils.bvhtree, so ties go to the same triangle. */
  surface->tree = BLI_bvhtree_new(int(tris.size()), 0.0f, 4, 6);
  for (const int64_t i : surface->tris.index_range()) {
    const int3 &tri = surface->tris[i];
    const float3 corners[3] = {
        surface->positions[tri.x], surface->positions[tri.y], surface->positions[tri.z]};
    BLI_bvhtree_insert(surface->tree, int(i), corners[0], 3);
  }
  BLI_bvhtree_balance(surface->tree);
  Py_END_ALLOW_THREADS;
  return PyCapsule_New(surface, SURFACE_CAPSULE, surface_capsule_free);
}

PyDoc_STRVAR(
    /* Wrap. */
    py_surface_nearest_doc,
    ".. function:: surface_nearest(tree, points, *, reach=inf, ways=None)\n"
    "\n"
    "   The nearest point of a surface to each point. Points run in parallel.\n"
    "\n"
    "   :arg tree: What :func:`surface_tree` returned.\n"
    "   :arg points: Float32, 3 per point, finite.\n"
    "   :arg reach: Only triangles nearer than this.\n"
    "   :type reach: float\n"
    "   :arg ways: Float32, 3 per point: only triangles whose normal does not point against it.\n"
    "   :return: ``(tris, locations, distances)``: per point the triangle's index (int32, -1 for\n"
    "      none), the nearest point on it (3 float32; the point itself for none) and how far "
    "that\n"
    "      is (float32; infinity for none).\n"
    "   :rtype: tuple[bytes, bytes, bytes]\n");
static PyObject *py_surface_nearest(PyObject * /*self*/, PyObject *args, PyObject *kwargs)
{
  PyObject *py_tree = nullptr, *py_points = nullptr, *py_ways = Py_None;
  double reach = INFINITY;
  static const char *kwlist[] = {"tree", "points", "reach", "ways", nullptr};
  if (!PyArg_ParseTupleAndKeywords(args,
                                   kwargs,
                                   "OO|$dO:surface_nearest",
                                   const_cast<char **>(kwlist),
                                   &py_tree,
                                   &py_points,
                                   &reach,
                                   &py_ways))
  {
    return nullptr;
  }
  if (!PyCapsule_IsValid(py_tree, SURFACE_CAPSULE)) {
    PyErr_SetString(PyExc_TypeError, "tree must be what surface_tree returned");
    return nullptr;
  }
  const SurfaceTree &surface = *static_cast<SurfaceTree *>(
      PyCapsule_GetPointer(py_tree, SURFACE_CAPSULE));
  if (!(reach >= 0.0)) {
    return value_error("reach must not be negative");
  }
  PyBuf points_buf, ways_buf;
  if (!points_buf.acquire(py_points, 'f', -1, "points")) {
    return nullptr;
  }
  if (points_buf.size() % 3 != 0) {
    return value_error("points must have 3 numbers each");
  }
  const Span<float3> points = points_buf.span<float>().cast<float3>();
  for (const float3 &co : points) {
    if (!std::isfinite(co.x) || !std::isfinite(co.y) || !std::isfinite(co.z)) {
      return value_error("points must be finite numbers");
    }
  }
  Span<float3> ways;
  if (py_ways != Py_None) {
    if (!ways_buf.acquire(py_ways, 'f', -1, "ways")) {
      return nullptr;
    }
    if (ways_buf.size() != points_buf.size()) {
      return value_error("ways must have 3 numbers per point");
    }
    ways = ways_buf.span<float>().cast<float3>();
  }

  Array<int> tris(points.size());
  Array<float3> locations(points.size());
  Array<float> distances(points.size());
  const float reach_sq = float(std::min(reach * reach, double(FLT_MAX)));
  Py_BEGIN_ALLOW_THREADS;
  threading::parallel_for(points.index_range(), 256, [&](const IndexRange range) {
    for (const int64_t i : range) {
      NearestQuery query{surface, ways.is_empty() ? nullptr : &ways[i]};
      BVHTreeNearest nearest;
      nearest.index = -1;
      nearest.dist_sq = reach_sq;
      BLI_bvhtree_find_nearest(surface.tree, points[i], &nearest, nearest_tri_cb, &query);
      tris[i] = nearest.index;
      locations[i] = nearest.index == -1 ? points[i] : float3(nearest.co);
      distances[i] = nearest.index == -1 ? INFINITY : std::sqrt(nearest.dist_sq);
    }
  });
  Py_END_ALLOW_THREADS;
  return Py_BuildValue("(NNN)",
                       bytes_from(tris.as_span()),
                       bytes_from(locations.as_span()),
                       bytes_from(distances.as_span()));
}

PyDoc_STRVAR(
    /* Wrap. */
    py_surface_cast_doc,
    ".. function:: surface_cast(tree, origins, directions, *, reach=inf)\n"
    "\n"
    "   The first triangle each ray hits, from either side. Rays run in parallel.\n"
    "\n"
    "   :arg tree: What :func:`surface_tree` returned.\n"
    "   :arg origins: Float32, 3 per ray, finite.\n"
    "   :arg directions: Float32, 3 per ray, finite; of any length above 0.\n"
    "   :arg reach: Only triangles nearer than this along the ray.\n"
    "   :type reach: float\n"
    "   :return: ``(tris, distances)``: per ray the triangle's index (int32, -1 for none) and "
    "how\n"
    "      far along it is (float32; infinity for none).\n"
    "   :rtype: tuple[bytes, bytes]\n");
static PyObject *py_surface_cast(PyObject * /*self*/, PyObject *args, PyObject *kwargs)
{
  PyObject *py_tree = nullptr, *py_origins = nullptr, *py_directions = nullptr;
  double reach = INFINITY;
  static const char *kwlist[] = {"tree", "origins", "directions", "reach", nullptr};
  if (!PyArg_ParseTupleAndKeywords(args,
                                   kwargs,
                                   "OOO|$d:surface_cast",
                                   const_cast<char **>(kwlist),
                                   &py_tree,
                                   &py_origins,
                                   &py_directions,
                                   &reach))
  {
    return nullptr;
  }
  if (!PyCapsule_IsValid(py_tree, SURFACE_CAPSULE)) {
    PyErr_SetString(PyExc_TypeError, "tree must be what surface_tree returned");
    return nullptr;
  }
  SurfaceTree &surface = *static_cast<SurfaceTree *>(
      PyCapsule_GetPointer(py_tree, SURFACE_CAPSULE));
  if (!(reach >= 0.0)) {
    return value_error("reach must not be negative");
  }
  PyBuf origins_buf, directions_buf;
  if (!origins_buf.acquire(py_origins, 'f', -1, "origins") ||
      !directions_buf.acquire(py_directions, 'f', -1, "directions"))
  {
    return nullptr;
  }
  if (origins_buf.size() % 3 != 0 || directions_buf.size() != origins_buf.size()) {
    return value_error("origins and directions must have 3 numbers per ray each");
  }
  const Span<float3> origins = origins_buf.span<float>().cast<float3>();
  const Span<float3> directions = directions_buf.span<float>().cast<float3>();
  for (const int64_t i : origins.index_range()) {
    const float length_sq = math::length_squared(directions[i]);
    if (!std::isfinite(math::length_squared(origins[i])) || !std::isfinite(length_sq)) {
      return value_error("origins and directions must be finite numbers");
    }
    if (length_sq == 0.0f) {
      return value_error("directions: ray %lld has none", static_cast<long long>(i));
    }
  }

  Array<int> tris(origins.size());
  Array<float> distances(origins.size());
  const float limit = float(std::min(reach, double(BVH_RAYCAST_DIST_MAX)));
  Py_BEGIN_ALLOW_THREADS;
  threading::parallel_for(origins.index_range(), 256, [&](const IndexRange range) {
    for (const int64_t i : range) {
      BVHTreeRayHit hit;
      hit.index = -1;
      hit.dist = limit;
      BLI_bvhtree_ray_cast(surface.tree,
                           origins[i],
                           math::normalize(directions[i]),
                           0.0f,
                           &hit,
                           cast_tri_cb,
                           &surface);
      tris[i] = hit.index;
      distances[i] = hit.index == -1 ? INFINITY : hit.dist;
    }
  });
  Py_END_ALLOW_THREADS;
  return Py_BuildValue("(NN)", bytes_from(tris.as_span()), bytes_from(distances.as_span()));
}

#ifdef __GNUC__
#  pragma GCC diagnostic push
#  pragma GCC diagnostic ignored "-Wcast-function-type"
#endif

PyMethodDef nearest_methods[] = {
    {"surface_tree",
     (PyCFunction)py_surface_tree,
     METH_VARARGS | METH_KEYWORDS,
     py_surface_tree_doc},
    {"surface_nearest",
     (PyCFunction)py_surface_nearest,
     METH_VARARGS | METH_KEYWORDS,
     py_surface_nearest_doc},
    {"surface_cast",
     (PyCFunction)py_surface_cast,
     METH_VARARGS | METH_KEYWORDS,
     py_surface_cast_doc},
    {nullptr, nullptr, 0, nullptr},
};

#ifdef __GNUC__
#  pragma GCC diagnostic pop
#endif

}  // namespace blender::agent
