/* SPDX-FileCopyrightText: 2019 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include <algorithm>
#include <cmath>
#include <unordered_map>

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
 * Turn per-vertex face density weights into the edge-length multipliers QuadriFlow's scale field
 * starts from, normalized by vertex area so the total face count stays near the target.
 */
static void set_density(Parametrizer &field,
                        const QuadriflowRemeshData &qrd,
                        const std::vector<ObjVertex> &vertices)
{
  const MatrixXd &V = field.V;
  const MatrixXi &F = field.F;
  VectorXd area = VectorXd::Zero(V.cols());
  for (int f = 0; f < F.cols(); f++) {
    const Vector3d a = V.col(F(0, f)), b = V.col(F(1, f)), c = V.col(F(2, f));
    const double third = (b - a).cross(c - a).norm() / 6.0;
    for (int k = 0; k < 3; k++) {
      area[F(k, f)] += third;
    }
  }
  VectorXd density(V.cols());
  double weighted = 0.0, total = 0.0;
  for (int i = 0; i < V.cols(); i++) {
    const double d = qrd.vert_density[vertices[i].p];
    density[i] = std::isfinite(d) ? std::clamp(d, 1.0 / 256.0, 256.0) : 1.0;
    weighted += area[i] * density[i];
    total += area[i];
  }
  const double mean = (weighted > 0.0 && total > 0.0) ? weighted / total : 1.0;
  field.rho.resize(V.cols());
  for (int i = 0; i < V.cols(); i++) {
    /* Faces per area go with one over the edge length squared. */
    field.rho[i] = std::clamp(1.0 / std::sqrt(density[i] / mean), 0.25, 4.0);
  }
  field.flag_custom_density = 1;
}

/**
 * Constrain the fields along the guide edges as along a boundary: orientation along the guide,
 * positions on it, and the guide marked sharp so the extracted quads keep an edge loop on it.
 * Each input edge may have been split by Initialize(); the walk follows its pieces.
 */
static int apply_guides(Parametrizer &field,
                        const QuadriflowRemeshData &qrd,
                        const VertexMap &vertexMap)
{
  Hierarchy &mRes = field.hierarchy;
  const MatrixXi &F = mRes.mF;
  const MatrixXd &V = mRes.mV[0];
  const int nV = int(V.cols());

  /* Vertex -> (neighbor, directed edge) in both directions. */
  std::vector<std::vector<std::pair<int, int>>> adjacency(nV);
  for (int de = 0; de < F.cols() * 3; de++) {
    const int a = F(de % 3, de / 3), b = F((de + 1) % 3, de / 3);
    adjacency[a].emplace_back(b, de);
    adjacency[b].emplace_back(a, de);
  }

  std::vector<Vector3d> tangent(nV, Vector3d::Zero());
  int applied = 0;
  std::vector<std::pair<int, int>> chain;
  for (int g = 0; g < qrd.totguide_edges; g++) {
    const auto it_a = vertexMap.find(ObjVertex(uint32_t(qrd.guide_edges[g * 2])));
    const auto it_b = vertexMap.find(ObjVertex(uint32_t(qrd.guide_edges[g * 2 + 1])));
    if (it_a == vertexMap.end() || it_b == vertexMap.end() || it_a->second == it_b->second) {
      continue;
    }
    const int a = int(it_a->second), b = int(it_b->second);
    const Vector3d origin = V.col(a);
    const Vector3d dir = V.col(b) - origin;
    const double len2 = dir.squaredNorm();
    if (len2 <= 0.0) {
      continue;
    }
    chain.clear();
    int current = a;
    double t_current = 0.0;
    while (current != b) {
      int best = -1;
      double t_best = t_current;
      for (const auto &[n, de] : adjacency[current]) {
        const Vector3d rel = V.col(n) - origin;
        const double t = rel.dot(dir) / len2;
        if (t <= t_best || t > 1.0 + 1e-9) {
          continue;
        }
        /* Split points are midpoints, so the pieces lie on the segment up to rounding. */
        if ((rel - t * dir).squaredNorm() > 1e-16 * len2) {
          continue;
        }
        t_best = t;
        best = n;
      }
      if (best < 0) {
        break;
      }
      chain.emplace_back(current, best);
      current = best;
      t_current = t_best;
    }
    if (current != b) {
      continue; /* Not an edge of the mesh. */
    }
    applied++;
    const Vector3d d = dir / std::sqrt(len2);
    for (const auto &[i, j] : chain) {
      for (const auto &[n, de] : adjacency[i]) {
        if (n == j) {
          field.sharp_edges[de] = 1;
        }
      }
      for (const int v : {i, j}) {
        tangent[v] += (tangent[v].dot(d) < 0.0) ? -d : d;
      }
    }
  }

  for (int v = 0; v < nV; v++) {
    if (tangent[v].squaredNorm() <= 0.0) {
      continue;
    }
    mRes.mCO[0].col(v) = V.col(v);
    mRes.mCQ[0].col(v) = tangent[v].normalized();
    mRes.mCQw[0][v] = mRes.mCOw[0][v] = 1.0;
  }
  return applied;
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

  if (qrd->vert_density != nullptr) {
    set_density(field, *qrd, vertices);
  }
  qrd->out_totguide_edges_applied = 0;
  const bool use_guides = qrd->guide_edges != nullptr && qrd->totguide_edges > 0;

  /* Start processing the input mesh data */
  field.NormalizeMesh();
  field.Initialize(faces);

  if (check_if_canceled(0.2f, update_cb, update_cb_data)) {
    return;
  }

  /* Setup mesh boundary constraints if needed */
  if (field.flag_preserve_boundary || use_guides) {
    Hierarchy &mRes = field.hierarchy;
    mRes.clearConstraints();
    for (uint32_t i = 0; field.flag_preserve_boundary && i < 3 * mRes.mF.cols(); ++i) {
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
    if (use_guides) {
      qrd->out_totguide_edges_applied = apply_guides(field, *qrd, vertexMap);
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

  Optimizer::optimize_scale(field.hierarchy,
                            field.rho,
                            field.flag_adaptive_scale || field.flag_custom_density,
                            field.flag_custom_density);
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
