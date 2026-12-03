/* SPDX-FileCopyrightText: 2019 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include <unordered_map>
#include <utility>
#include <vector>

#include "MEM_guardedalloc.h"

#include "optimizer.hpp"
#include "parametrizer.hpp"
#include "quadriflow_capi.hpp"

using namespace qflow;

struct ObjVertex {
  uint32_t p = (uint32_t)-1;
  uint32_t n = (uint32_t)-1;
  uint32_t uv = (uint32_t)-1;

  ObjVertex() = default;

  ObjVertex(uint32_t pi)
  {
    p = pi;
  }

  bool operator==(const ObjVertex &v) const
  {
    return v.p == p && v.n == n && v.uv == uv;
  }
};

struct ObjVertexHash {
  std::size_t operator()(const ObjVertex &v) const
  {
    size_t hash = std::hash<uint32_t>()(v.p);
    hash = hash * 37 + std::hash<uint32_t>()(v.uv);
    hash = hash * 37 + std::hash<uint32_t>()(v.n);
    return hash;
  }
};

using VertexMap = std::unordered_map<ObjVertex, uint32_t, ObjVertexHash>;

/**
 * The rotation of \a direction by a multiple of 90 degrees around \a normal that is closest to
 * \a reference. QuadriFlow's orientation field does not tell these four apart.
 * \a direction must be perpendicular to \a normal.
 */
static Vector3d closest_quarter_rotation(const Vector3d &reference,
                                         const Vector3d &direction,
                                         const Vector3d &normal)
{
  const Vector3d rotated = normal.cross(direction);
  const Vector3d candidates[4] = {direction, rotated, -direction, -rotated};
  int best = 0;
  for (int i = 1; i < 4; i++) {
    if (candidates[i].dot(reference) > candidates[best].dot(reference)) {
      best = i;
    }
  }
  return candidates[best];
}

/**
 * Constrain the orientation and position fields along the guide edges the way QuadriFlow
 * constrains them along a boundary: oriented along the guide, positioned on it. The guide edges
 * are also marked sharp, so the extracted quads keep an edge loop on them.
 */
static void constrain_to_guides(Parametrizer &field,
                                const QuadriflowRemeshData &qrd,
                                const VertexMap &vertexMap)
{
  Hierarchy &mRes = field.hierarchy;
  const MatrixXi &F = mRes.mF;
  const MatrixXd &V = mRes.mV[0];
  const MatrixXd &N = mRes.mN[0];
  const int verts_num = int(V.cols());

  /* The neighbors of each vertex, each with a directed edge between the two (either way). */
  std::vector<std::vector<std::pair<int, int>>> neighbors(verts_num);
  for (int de = 0; de < int(F.cols()) * 3; de++) {
    const int v1 = F(de % 3, de / 3);
    const int v2 = F((de + 1) % 3, de / 3);
    neighbors[v1].emplace_back(v2, de);
    neighbors[v2].emplace_back(v1, de);
  }

  std::vector<Vector3d> directions(verts_num, Vector3d::Zero());
  std::vector<std::pair<int, int>> pieces;
  for (int i = 0; i < qrd.totguide_edges; i++) {
    const auto start_it = vertexMap.find(ObjVertex(uint32_t(qrd.guide_edges[i * 2])));
    const auto end_it = vertexMap.find(ObjVertex(uint32_t(qrd.guide_edges[i * 2 + 1])));
    if (start_it == vertexMap.end() || end_it == vertexMap.end()) {
      /* A vertex no face uses. */
      continue;
    }
    const int start = int(start_it->second);
    const int end = int(end_it->second);
    const Vector3d origin = V.col(start);
    const Vector3d edge = V.col(end) - origin;
    const double length_squared = edge.squaredNorm();
    if (start == end || length_squared == 0.0) {
      continue;
    }

    /* #Parametrizer::Initialize splits long edges at their midpoints, so walk the edge's pieces:
     * step to the neighbor that lies on the edge, furthest along it. */
    pieces.clear();
    int current = start;
    double factor = 0.0;
    while (current != end) {
      int next = -1;
      double next_factor = factor;
      for (const auto &[neighbor, de] : neighbors[current]) {
        const Vector3d offset = V.col(neighbor) - origin;
        const double t = offset.dot(edge) / length_squared;
        if (t <= next_factor || t > 1.0 + 1e-9) {
          continue;
        }
        if ((offset - t * edge).squaredNorm() > 1e-16 * length_squared) {
          continue;
        }
        next = neighbor;
        next_factor = t;
      }
      if (next == -1) {
        break;
      }
      pieces.emplace_back(current, next);
      current = next;
      factor = next_factor;
    }
    if (current != end) {
      /* Not an edge of the input mesh. */
      continue;
    }

    for (const auto &[v1, v2] : pieces) {
      for (const auto &[neighbor, de] : neighbors[v1]) {
        if (neighbor == v2) {
          field.sharp_edges[de] = 1;
        }
      }
      /* Where guides cross or turn, add up their directions modulo 90 degrees, so that a
       * crossing keeps the direction of both guides instead of averaging to a diagonal. The
       * orientation field lies in the tangent plane, so the directions are compared there. */
      for (const int v : {v1, v2}) {
        const Vector3d normal = N.col(v);
        const Vector3d tangent = edge - normal * normal.dot(edge);
        if (tangent.squaredNorm() <= 1e-12 * length_squared) {
          continue;
        }
        directions[v] += closest_quarter_rotation(directions[v], tangent.normalized(), normal);
      }
    }
  }

  for (int v = 0; v < verts_num; v++) {
    if (directions[v].squaredNorm() == 0.0 || mRes.mCQw[0][v] != 0.0) {
      /* Not on a guide, or on the boundary, which keeps its own direction. */
      continue;
    }
    mRes.mCO[0].col(v) = V.col(v);
    mRes.mCQ[0].col(v) = directions[v].normalized();
    mRes.mCQw[0][v] = mRes.mCOw[0][v] = 1.0;
  }
}

static int check_if_canceled(float progress,
                             void (*update_cb)(void *, float progress, int *cancel),
                             void *update_cb_data)
{
  int cancel = 0;
  update_cb(update_cb_data, progress, &cancel);
  return cancel;
}

void QFLOW_quadriflow_remesh(QuadriflowRemeshData *qrd,
                             void (*update_cb)(void *, float progress, int *cancel),
                             void *update_cb_data)
{
  Parametrizer field;
  VertexMap vertexMap;

  /* Get remeshing parameters. */
  int faces = qrd->target_faces;

  if (qrd->preserve_sharp) {
    field.flag_preserve_sharp = 1;
  }
  if (qrd->preserve_boundary) {
    field.flag_preserve_boundary = 1;
  }
  if (qrd->adaptive_scale) {
    field.flag_adaptive_scale = 1;
  }
  if (qrd->minimum_cost_flow) {
    field.flag_minimum_cost_flow = 1;
  }
  if (qrd->aggresive_sat) {
    field.flag_aggresive_sat = 1;
  }
  if (qrd->rng_seed) {
    field.hierarchy.rng_seed = qrd->rng_seed;
  }

  if (check_if_canceled(0.0f, update_cb, update_cb_data) != 0) {
    return;
  }

  /* Copy mesh to quadriflow data structures. */
  std::vector<Vector3d> positions;
  std::vector<uint32_t> indices;
  std::vector<ObjVertex> vertices;

  for (int i = 0; i < qrd->totverts; i++) {
    Vector3d v(qrd->verts[i * 3], qrd->verts[i * 3 + 1], qrd->verts[i * 3 + 2]);
    positions.push_back(v);
  }

  for (int q = 0; q < qrd->totfaces; q++) {
    Vector3i f(qrd->faces[q * 3], qrd->faces[q * 3 + 1], qrd->faces[q * 3 + 2]);

    ObjVertex tri[6];
    int nVertices = 3;

    tri[0] = ObjVertex(f[0]);
    tri[1] = ObjVertex(f[1]);
    tri[2] = ObjVertex(f[2]);

    for (int i = 0; i < nVertices; ++i) {
      const ObjVertex &v = tri[i];
      VertexMap::const_iterator it = vertexMap.find(v);
      if (it == vertexMap.end()) {
        vertexMap[v] = (uint32_t)vertices.size();
        indices.push_back((uint32_t)vertices.size());
        vertices.push_back(v);
      }
      else {
        indices.push_back(it->second);
      }
    }
  }

  field.F.resize(3, indices.size() / 3);
  memcpy(field.F.data(), indices.data(), sizeof(uint32_t) * indices.size());

  field.V.resize(3, vertices.size());
  for (uint32_t i = 0; i < vertices.size(); ++i) {
    field.V.col(i) = positions.at(vertices[i].p);
  }

  if (check_if_canceled(0.1f, update_cb, update_cb_data)) {
    return;
  }

  /* Start processing the input mesh data */
  field.NormalizeMesh();
  field.Initialize(faces);

  if (check_if_canceled(0.2f, update_cb, update_cb_data)) {
    return;
  }

  /* Setup mesh boundary and guide constraints if needed */
  const bool use_guides = qrd->guide_edges != nullptr && qrd->totguide_edges > 0;
  if (field.flag_preserve_boundary || use_guides) {
    Hierarchy &mRes = field.hierarchy;
    mRes.clearConstraints();
    if (field.flag_preserve_boundary) {
      for (uint32_t i = 0; i < 3 * mRes.mF.cols(); ++i) {
        if (mRes.mE2E[i] == -1) {
          uint32_t i0 = mRes.mF(i % 3, i / 3);
          uint32_t i1 = mRes.mF((i + 1) % 3, i / 3);
          Vector3d p0 = mRes.mV[0].col(i0), p1 = mRes.mV[0].col(i1);
          Vector3d edge = p1 - p0;
          if (edge.squaredNorm() > 0) {
            edge.normalize();
            mRes.mCO[0].col(i0) = p0;
            mRes.mCO[0].col(i1) = p1;
            mRes.mCQ[0].col(i0) = mRes.mCQ[0].col(i1) = edge;
            mRes.mCQw[0][i0] = mRes.mCQw[0][i1] = mRes.mCOw[0][i0] = mRes.mCOw[0][i1] = 1.0;
          }
        }
      }
    }
    if (use_guides) {
      constrain_to_guides(field, *qrd, vertexMap);
    }
    mRes.propagateConstraints();
  }

  /* Optimize the mesh field orientations (tangential field etc) */
  Optimizer::optimize_orientations(field.hierarchy);
  field.ComputeOrientationSingularities();

  if (check_if_canceled(0.3f, update_cb, update_cb_data)) {
    return;
  }

  if (field.flag_adaptive_scale == 1) {
    field.EstimateSlope();
  }

  if (check_if_canceled(0.4f, update_cb, update_cb_data)) {
    return;
  }

  Optimizer::optimize_scale(field.hierarchy, field.rho, field.flag_adaptive_scale);
  field.flag_adaptive_scale = 1;

  Optimizer::optimize_positions(field.hierarchy, field.flag_adaptive_scale);

  field.ComputePositionSingularities();

  if (check_if_canceled(0.5f, update_cb, update_cb_data)) {
    return;
  }

  /* Compute the final quad geometry using a maxflow solver */
  if (!field.ComputeIndexMap()) {
    /* Error computing the result. */
    return;
  }

  if (check_if_canceled(0.9f, update_cb, update_cb_data)) {
    return;
  }

  /* Get the output mesh data */
  qrd->out_totverts = field.O_compact.size();
  qrd->out_totfaces = field.F_compact.size();

  qrd->out_verts = MEM_new_array_uninitialized<float>(qrd->out_totverts * 3, __func__);
  qrd->out_faces = MEM_new_array_uninitialized<int>(qrd->out_totfaces * 4, __func__);

  for (int i = 0; i < qrd->out_totverts; i++) {
    auto t = field.O_compact[i] * field.normalize_scale + field.normalize_offset;
    qrd->out_verts[i * 3] = t[0];
    qrd->out_verts[i * 3 + 1] = t[1];
    qrd->out_verts[i * 3 + 2] = t[2];
  }

  for (int i = 0; i < qrd->out_totfaces; i++) {
    qrd->out_faces[i * 4] = field.F_compact[i][0];
    qrd->out_faces[i * 4 + 1] = field.F_compact[i][1];
    qrd->out_faces[i * 4 + 2] = field.F_compact[i][2];
    qrd->out_faces[i * 4 + 3] = field.F_compact[i][3];
  }
}
