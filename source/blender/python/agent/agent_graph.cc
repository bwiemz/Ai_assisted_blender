/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup pyagent
 *
 * Graph kernels on a mesh's edges (shortest paths, connected parts) and unwraps of the same faces
 * cut by different seams, solved side by side: the inner loops of the automatic seams of
 * `agent.uv`, and of the other searches along a mesh's edges.
 */

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <queue>

#include "BLI_array.hh"
#include "BLI_index_range.hh"
#include "BLI_math_vector_types.hh"
#include "BLI_span.hh"
#include "BLI_task.hh"
#include "BLI_utildefines.hh"
#include "BLI_vector.hh"

#include "GEO_uv_parametrizer.hh"

#include "agent_py_module.hh"
#include "agent_py_util.hh"

namespace blender::agent {

/* -------------------------------------------------------------------- */
/** \name Shortest paths
 * \{ */

struct EdgeLink {
  int vert;
  int edge;
};

/**
 * Dijkstra from all \a sources at once. Equal distances are settled by the lower vertex index, so
 * the paths do not depend on the order of the edges.
 */
static void shortest_paths(const Span<int2> edges,
                           const Span<double> weights,
                           const Span<int> sources,
                           const int goal,
                           MutableSpan<double> r_distances,
                           MutableSpan<int> r_parents)
{
  const int64_t verts_num = r_distances.size();
  Array<int> offsets(verts_num + 1, 0);
  for (const int2 &edge : edges) {
    offsets[edge.x + 1]++;
    offsets[edge.y + 1]++;
  }
  for (const int64_t i : IndexRange(verts_num)) {
    offsets[i + 1] += offsets[i];
  }
  Array<EdgeLink> links(edges.size() * 2);
  {
    Array<int> filled(offsets.as_span().drop_back(1));
    for (const int64_t i : edges.index_range()) {
      links[filled[edges[i].x]++] = {edges[i].y, int(i)};
      links[filled[edges[i].y]++] = {edges[i].x, int(i)};
    }
  }

  r_distances.fill(std::numeric_limits<double>::infinity());
  r_parents.fill(-1);
  using Reached = std::pair<double, int>;
  std::priority_queue<Reached, std::vector<Reached>, std::greater<Reached>> queue;
  for (const int source : sources) {
    r_distances[source] = 0.0;
    queue.push({0.0, source});
  }
  while (!queue.empty()) {
    const auto [distance, vert] = queue.top();
    queue.pop();
    if (vert == goal) {
      break;
    }
    if (distance > r_distances[vert]) {
      continue;
    }
    for (const EdgeLink &link :
         links.as_span().slice(offsets[vert], offsets[vert + 1] - offsets[vert]))
    {
      const double candidate = distance + weights[link.edge];
      if (candidate < r_distances[link.vert]) {
        r_distances[link.vert] = candidate;
        r_parents[link.vert] = link.edge;
        queue.push({candidate, link.vert});
      }
    }
  }
}

/** False with `ValueError` set when a value of \a indices is not in `[0, num)`. */
static bool check_indices(const Span<int> indices, const int64_t num, const char *arg_name)
{
  const int64_t bad = threading::parallel_reduce(
      indices.index_range(),
      8192,
      int64_t(-1),
      [&](const IndexRange range, int64_t found) {
        for (const int64_t i : range) {
          if (indices[i] < 0 || indices[i] >= num) {
            return std::max(found, i);
          }
        }
        return found;
      },
      [](const int64_t a, const int64_t b) { return std::max(a, b); });
  if (bad >= 0) {
    value_error("%s: index %d is outside 0..%lld", arg_name, indices[bad], (long long)num - 1);
    return false;
  }
  return true;
}

/** Pairs of indices below \a num from a buffer; false with an exception set otherwise. */
static bool pairs_from_buffer(const PyBuf &buf,
                              const int64_t num,
                              const char *arg_name,
                              Span<int2> &r_pairs)
{
  if (buf.size() % 2 != 0) {
    value_error("%s: expected pairs, got %lld values", arg_name, (long long)buf.size());
    return false;
  }
  if (!check_indices(buf.span<int>(), num, arg_name)) {
    return false;
  }
  r_pairs = buf.span<int>().cast<int2>();
  return true;
}

PyDoc_STRVAR(
    /* Wrap. */
    py_edge_paths_doc,
    ".. function:: edge_paths(vertex_count, edges, weights, sources, *, goal=-1)\n"
    "\n"
    "   The cheapest paths along ``edges`` to every vertex from the nearest of ``sources``.\n"
    "   Ties go to the path through the lower vertex index.\n"
    "\n"
    "   :arg edges: int32, 2 vertex indices per edge.\n"
    "   :arg weights: float64, one per edge (at least 0).\n"
    "   :arg sources: int32 vertex indices.\n"
    "   :arg goal: Stop once the path to this vertex is known; only the vertices nearer than it\n"
    "      then have their final values. -1: all.\n"
    "   :return: ``(distances, parents)``: float64 per vertex (inf where no path reaches), and\n"
    "      int32 per vertex, the index of the last edge of its path (-1 for a source or none).\n"
    "   :rtype: tuple[bytes, bytes]\n");
static PyObject *py_edge_paths(PyObject * /*self*/, PyObject *args, PyObject *kw)
{
  int verts_num, goal = -1;
  PyObject *py_edges, *py_weights, *py_sources;
  static const char *kwlist[] = {"vertex_count", "edges", "weights", "sources", "goal", nullptr};
  if (!PyArg_ParseTupleAndKeywords(args,
                                   kw,
                                   "iOOO|$i:edge_paths",
                                   const_cast<char **>(kwlist),
                                   &verts_num,
                                   &py_edges,
                                   &py_weights,
                                   &py_sources,
                                   &goal))
  {
    return nullptr;
  }
  PyBuf edges_buf, weights_buf, sources_buf;
  Span<int2> edges;
  if (verts_num < 0) {
    return value_error("vertex_count must be at least 0, got %d", verts_num);
  }
  if (!edges_buf.acquire(py_edges, 'i', -1, "edges") ||
      !pairs_from_buffer(edges_buf, verts_num, "edges", edges) ||
      !weights_buf.acquire(py_weights, 'd', edges.size(), "weights") ||
      !sources_buf.acquire(py_sources, 'i', -1, "sources") ||
      !check_indices(sources_buf.span<int>(), verts_num, "sources"))
  {
    return nullptr;
  }
  const Span<double> weights = weights_buf.span<double>().take_front(edges.size());
  /* Written so that NaN fails too: a negative weight could make the search run forever. */
  if (std::any_of(weights.begin(), weights.end(), [](const double w) { return !(w >= 0.0); })) {
    return value_error("weights must all be at least 0");
  }
  Array<double> distances(verts_num);
  Array<int> parents(verts_num);
  Py_BEGIN_ALLOW_THREADS;
  shortest_paths(edges, weights, sources_buf.span<int>(), goal, distances, parents);
  Py_END_ALLOW_THREADS;
  PyObject *py_distances = bytes_from(distances.as_span());
  PyObject *py_parents = bytes_from(parents.as_span());
  if (py_distances == nullptr || py_parents == nullptr) {
    Py_XDECREF(py_distances);
    Py_XDECREF(py_parents);
    return nullptr;
  }
  return Py_BuildValue("(NN)", py_distances, py_parents);
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Connected parts
 * \{ */

PyDoc_STRVAR(
    /* Wrap. */
    py_edge_components_doc,
    ".. function:: edge_components(count, pairs)\n"
    "\n"
    "   The connected parts of ``count`` items linked by ``pairs``, taken in their order.\n"
    "\n"
    "   :arg pairs: int32, 2 item indices per link.\n"
    "   :return: ``(labels, joined)``: int32 per item, the lowest item of its part; and uint8\n"
    "      per link, 1 where it joined two parts that no earlier link did (those links are a\n"
    "      spanning forest, the heaviest one when the pairs come heaviest first).\n"
    "   :rtype: tuple[bytes, bytes]\n");
static PyObject *py_edge_components(PyObject * /*self*/, PyObject *args, PyObject *kw)
{
  int count;
  PyObject *py_pairs;
  static const char *kwlist[] = {"count", "pairs", nullptr};
  if (!PyArg_ParseTupleAndKeywords(
          args, kw, "iO:edge_components", const_cast<char **>(kwlist), &count, &py_pairs))
  {
    return nullptr;
  }
  PyBuf pairs_buf;
  Span<int2> pairs;
  if (count < 0) {
    return value_error("count must be at least 0, got %d", count);
  }
  if (!pairs_buf.acquire(py_pairs, 'i', -1, "pairs") ||
      !pairs_from_buffer(pairs_buf, count, "pairs", pairs))
  {
    return nullptr;
  }
  Array<int> labels(count);
  Array<uint8_t> joined(pairs.size());
  Py_BEGIN_ALLOW_THREADS;
  for (const int i : IndexRange(count)) {
    labels[i] = i;
  }
  const auto find_root = [&](int item) {
    while (labels[item] != item) {
      labels[item] = labels[labels[item]];
      item = labels[item];
    }
    return item;
  };
  for (const int64_t i : pairs.index_range()) {
    const int a = find_root(pairs[i].x);
    const int b = find_root(pairs[i].y);
    joined[i] = a != b;
    /* The lower item stays the root, so every root is its part's lowest item. */
    labels[std::max(a, b)] = std::min(a, b);
  }
  /* Every parent is lower than its item, so one pass in order reaches the roots. */
  for (const int i : IndexRange(count)) {
    labels[i] = labels[labels[i]];
  }
  Py_END_ALLOW_THREADS;
  PyObject *py_labels = bytes_from(labels.as_span());
  PyObject *py_joined = bytes_from(joined.as_span());
  if (py_labels == nullptr || py_joined == nullptr) {
    Py_XDECREF(py_labels);
    Py_XDECREF(py_joined);
    return nullptr;
  }
  return Py_BuildValue("(NN)", py_labels, py_joined);
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Unwraps side by side
 * \{ */

enum class UnwrapMethod { AngleBased, Conformal, MinimumStretch };

struct UnwrapFaces {
  Span<float3> positions;
  Span<int> corner_verts;
  /** Face -> its first corner, and the corners' number last. */
  Span<int> offsets;
  Span<int2> edges;
};

/**
 * Blender's own unwrap (`uv.unwrap` on the selected faces, with no pins or weights, the holes
 * filled), without its Edit Mode mesh and without packing.
 */
static void unwrap_faces(const UnwrapFaces &faces,
                         const Span<uint8_t> seams,
                         const UnwrapMethod method,
                         const int iterations,
                         MutableSpan<float2> r_uvs)
{
  geometry::ParamHandle handle;
  Vector<geometry::ParamKey> keys;
  Vector<const float *> co;
  Vector<float *> uv;
  Vector<float> weight;
  Vector<bool> pin;
  Vector<bool> select;
  for (const int64_t face : faces.offsets.index_range().drop_back(1)) {
    const IndexRange corners = IndexRange::from_begin_end(faces.offsets[face],
                                                          faces.offsets[face + 1]);
    keys.clear();
    co.clear();
    uv.clear();
    weight.clear();
    weight.append_n_times(1.0f, corners.size());
    pin.clear();
    pin.append_n_times(false, corners.size());
    select.clear();
    select.append_n_times(true, corners.size());
    for (const int64_t corner : corners) {
      const int vert = faces.corner_verts[corner];
      keys.append(geometry::ParamKey(vert));
      co.append(&faces.positions[vert].x);
      uv.append(&r_uvs[corner].x);
    }
    geometry::uv_parametrizer_face_add(&handle,
                                       geometry::ParamKey(face),
                                       int(corners.size()),
                                       keys.data(),
                                       co.data(),
                                       uv.data(),
                                       weight.data(),
                                       pin.data(),
                                       select.data());
  }
  for (const int64_t edge : faces.edges.index_range()) {
    if (seams[edge]) {
      const geometry::ParamKey ends[2] = {geometry::ParamKey(faces.edges[edge].x),
                                          geometry::ParamKey(faces.edges[edge].y)};
      geometry::uv_parametrizer_edge_set_seam(&handle, ends);
    }
  }
  geometry::uv_parametrizer_construct_end(&handle, true, false, nullptr);
  if (method == UnwrapMethod::MinimumStretch) {
    geometry::ParamSlimOptions options;
    options.iterations = iterations;
    geometry::uv_parametrizer_slim_solve(&handle, &options, false, nullptr, nullptr);
  }
  else {
    geometry::uv_parametrizer_lscm_begin(
        &handle, false, method == UnwrapMethod::AngleBased, false);
    geometry::uv_parametrizer_lscm_solve(&handle, nullptr, nullptr);
    geometry::uv_parametrizer_lscm_end(&handle);
  }
  geometry::uv_parametrizer_average(&handle, true, false, false);
  geometry::uv_parametrizer_flush(&handle);
}

PyDoc_STRVAR(
    /* Wrap. */
    py_unwrap_trials_doc,
    ".. function:: unwrap_trials(positions, corner_verts, face_sizes, edges, seams, *, "
    "method='MINIMUM_STRETCH', iterations=10)\n"
    "\n"
    "   Unwrap the same faces once per set of seams, the sets at the same time on all cores,\n"
    "   with the solvers of Blender's Unwrap (its holes filled, no pins, no weights). The charts\n"
    "   are scaled to each other's world size but not packed: they lie over each other.\n"
    "\n"
    "   :arg positions: float32, 3 per vertex.\n"
    "   :arg corner_verts: int32, the vertex of each corner, face by face.\n"
    "   :arg face_sizes: int32, the corners of each face (at least 3).\n"
    "   :arg edges: int32, 2 vertices per edge.\n"
    "   :arg seams: uint8, ``sets * edges``: nonzero for a seam.\n"
    "   :arg method: ``'ANGLE_BASED'``, ``'CONFORMAL'`` or ``'MINIMUM_STRETCH'``.\n"
    "   :arg iterations: Minimum Stretch's.\n"
    "   :return: ``sets * corners * 2`` float32 UVs (0 in a chart that could not be solved).\n"
    "   :rtype: bytes\n");
static PyObject *py_unwrap_trials(PyObject * /*self*/, PyObject *args, PyObject *kw)
{
  PyObject *py_positions, *py_corner_verts, *py_face_sizes, *py_edges, *py_seams;
  const char *method_id = "MINIMUM_STRETCH";
  int iterations = 10;
  static const char *kwlist[] = {"positions",
                                 "corner_verts",
                                 "face_sizes",
                                 "edges",
                                 "seams",
                                 "method",
                                 "iterations",
                                 nullptr};
  if (!PyArg_ParseTupleAndKeywords(args,
                                   kw,
                                   "OOOOO|$si:unwrap_trials",
                                   const_cast<char **>(kwlist),
                                   &py_positions,
                                   &py_corner_verts,
                                   &py_face_sizes,
                                   &py_edges,
                                   &py_seams,
                                   &method_id,
                                   &iterations))
  {
    return nullptr;
  }
  UnwrapMethod method;
  if (STREQ(method_id, "ANGLE_BASED")) {
    method = UnwrapMethod::AngleBased;
  }
  else if (STREQ(method_id, "CONFORMAL")) {
    method = UnwrapMethod::Conformal;
  }
  else if (STREQ(method_id, "MINIMUM_STRETCH")) {
#ifndef WITH_UV_SLIM
    return value_error("this build has no Minimum Stretch unwrap (WITH_UV_SLIM)");
#endif
    method = UnwrapMethod::MinimumStretch;
  }
  else {
    return value_error("unknown method '%s'", method_id);
  }
  if (iterations < 0) {
    return value_error("iterations must be at least 0, got %d", iterations);
  }

  PyBuf positions_buf, corner_verts_buf, sizes_buf, edges_buf, seams_buf;
  if (!positions_buf.acquire(py_positions, 'f', -1, "positions") ||
      !corner_verts_buf.acquire(py_corner_verts, 'i', -1, "corner_verts") ||
      !sizes_buf.acquire(py_face_sizes, 'i', -1, "face_sizes") ||
      !edges_buf.acquire(py_edges, 'i', -1, "edges") ||
      !seams_buf.acquire(py_seams, 'B', -1, "seams"))
  {
    return nullptr;
  }
  if (positions_buf.size() % 3 != 0) {
    return value_error("positions: expected 3 values per vertex, got %lld",
                       (long long)positions_buf.size());
  }
  UnwrapFaces faces;
  faces.positions = positions_buf.span<float>().cast<float3>();
  faces.corner_verts = corner_verts_buf.span<int>();
  if (!check_indices(faces.corner_verts, faces.positions.size(), "corner_verts") ||
      !pairs_from_buffer(edges_buf, faces.positions.size(), "edges", faces.edges))
  {
    return nullptr;
  }
  const Span<int> sizes = sizes_buf.span<int>();
  Array<int> offsets(sizes.size() + 1);
  int64_t corners_num = 0;
  for (const int64_t i : sizes.index_range()) {
    if (sizes[i] < 3) {
      return value_error("face %lld has %d corners", (long long)i, sizes[i]);
    }
    offsets[i] = int(corners_num);
    corners_num += sizes[i];
    if (corners_num > faces.corner_verts.size()) {
      break;
    }
  }
  if (corners_num != faces.corner_verts.size()) {
    return value_error("face_sizes do not add up to the %lld corners",
                       (long long)faces.corner_verts.size());
  }
  offsets.last() = int(corners_num);
  faces.offsets = offsets;
  if (faces.edges.is_empty() || seams_buf.size() % faces.edges.size() != 0) {
    return value_error("seams: expected sets x %lld edges values, got %lld",
                       (long long)faces.edges.size(),
                       (long long)seams_buf.size());
  }
  const int64_t sets_num = seams_buf.size() / faces.edges.size();
  const Span<uint8_t> seams = seams_buf.span<uint8_t>();
  Array<float2> uvs(sets_num * corners_num, float2(0.0f));
  Py_BEGIN_ALLOW_THREADS;
  threading::parallel_for(IndexRange(sets_num), 1, [&](const IndexRange range) {
    for (const int64_t set : range) {
      unwrap_faces(faces,
                   seams.slice(set * faces.edges.size(), faces.edges.size()),
                   method,
                   iterations,
                   uvs.as_mutable_span().slice(set * corners_num, corners_num));
    }
  });
  Py_END_ALLOW_THREADS;
  return bytes_from(uvs.as_span());
}

/** \} */

#ifdef __GNUC__
#  pragma GCC diagnostic push
#  pragma GCC diagnostic ignored "-Wcast-function-type"
#endif

PyMethodDef graph_methods[] = {
    {"edge_paths", (PyCFunction)py_edge_paths, METH_VARARGS | METH_KEYWORDS, py_edge_paths_doc},
    {"edge_components",
     (PyCFunction)py_edge_components,
     METH_VARARGS | METH_KEYWORDS,
     py_edge_components_doc},
    {"unwrap_trials",
     (PyCFunction)py_unwrap_trials,
     METH_VARARGS | METH_KEYWORDS,
     py_unwrap_trials_doc},
    {nullptr, nullptr, 0, nullptr},
};

#ifdef __GNUC__
#  pragma GCC diagnostic pop
#endif

}  // namespace blender::agent
