/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup pyagent
 *
 * Mesh-map baking: per-texel maps of a low-poly mesh's UV layout, measured on a high-poly mesh
 * by rays cast from a cage around the low one (or on the low mesh itself): ambient occlusion,
 * thickness, curvature, position, world- and tangent-space normals and height. These are the
 * inputs of a PBR texture set (see `agent.texture`).
 */

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstring>

#include "BLI_array.hh"
#include "BLI_index_mask.hh"
#include "BLI_kdopbvh.hh"
#include "BLI_math_matrix.hh"
#include "BLI_math_vector.hh"
#include "BLI_offset_indices.hh"
#include "BLI_task.hh"
#include "BLI_virtual_array.hh"

#include "BKE_attribute.hh"
#include "BKE_bvhutils.hh"
#include "BKE_mesh.hh"

#include "DNA_mesh_types.h"

#include "agent_py_module.hh"
#include "agent_py_util.hh"
#include "agent_uv_raster.hh"

namespace blender::agent {

/* -------------------------------------------------------------------- */
/** \name Surfaces
 * \{ */

enum MapType {
  AO,
  THICKNESS,
  CURVATURE,
  POSITION,
  WORLD_NORMAL,
  TANGENT_NORMAL,
  HEIGHT,
  MAP_TYPES
};
static constexpr const char *MAP_NAMES[MAP_TYPES] = {
    "AO", "THICKNESS", "CURVATURE", "POSITION", "WORLD_NORMAL", "TANGENT_NORMAL", "HEIGHT"};
static constexpr int MAX_SAMPLES = 4096;
/** At most 2^30 floats (4 GiB) in all the maps together. */
static constexpr int64_t MAX_FLOATS = int64_t(1) << 30;

/** A mesh in world space, ready for ray casts and for interpolating its attributes. */
struct Surface {
  Array<float3> positions;      /* World space. */
  Array<float3> corner_normals; /* World space, unit length. */
  Array<float> curvature;       /* Per vertex: see #vertex_curvature. Empty if not needed. */
  Span<int> corner_verts;
  Span<int3> tris;
  bke::BVHTreeFromMesh bvh;
  float3 bounds_min, bounds_max;
  float diagonal = 0.0f;
};

/**
 * Per-vertex signed mean dihedral angle (radians) of the edges around the vertex, weighted by
 * their length: positive where the surface is convex (bends away from its normals), negative
 * where concave, 0 where flat. Boundary and non-manifold edges do not count. Unlike curvature
 * in 1/length it does not depend on the mesh's size. \a mirrored: the positions went through a
 * matrix with a negative determinant, which turns the faces' winding (and so their normals) inside
 * out.
 */
static Array<float> vertex_curvature(const Mesh &mesh,
                                     const Span<float3> positions,
                                     const bool mirrored)
{
  const OffsetIndices<int> faces = mesh.faces();
  const Span<int> corner_verts = mesh.corner_verts();
  const Span<int> corner_edges = mesh.corner_edges();
  const Span<int2> edges = mesh.edges();
  Array<float3> face_normals(faces.size());
  Array<float3> face_centers(faces.size());
  threading::parallel_for(faces.index_range(), 1024, [&](const IndexRange range) {
    for (const int f : range) {
      const Span<int> verts = corner_verts.slice(faces[f]);
      const float3 normal = bke::mesh::face_normal_calc(positions, verts);
      face_normals[f] = mirrored ? -normal : normal;
      float3 center(0.0f);
      for (const int v : verts) {
        center += positions[v];
      }
      face_centers[f] = center / float(verts.size());
    }
  });
  Array<int2> edge_faces(edges.size(), int2(-1));
  Array<int> face_count(edges.size(), 0);
  for (const int f : faces.index_range()) {
    for (const int corner : faces[f]) {
      const int e = corner_edges[corner];
      if (face_count[e] < 2) {
        edge_faces[e][face_count[e]] = f;
      }
      face_count[e]++;
    }
  }
  Array<double> sum(mesh.verts_num, 0.0), weight(mesh.verts_num, 0.0);
  for (const int e : edges.index_range()) {
    if (face_count[e] != 2) {
      continue;
    }
    const int f1 = edge_faces[e][0], f2 = edge_faces[e][1];
    const float3 &n1 = face_normals[f1], &n2 = face_normals[f2];
    float angle = std::atan2(math::length(math::cross(n1, n2)), math::dot(n1, n2));
    /* Concave where the other face rises above this one's plane. */
    if (math::dot(n1, face_centers[f2] - face_centers[f1]) > 0.0f) {
      angle = -angle;
    }
    const int2 &edge = edges[e];
    const double length = math::distance(positions[edge[0]], positions[edge[1]]);
    for (const int v : {edge[0], edge[1]}) {
      sum[v] += double(angle) * length;
      weight[v] += length;
    }
  }
  Array<float> curvature(mesh.verts_num);
  for (const int v : curvature.index_range()) {
    curvature[v] = weight[v] > 0.0 ? float(sum[v] / weight[v]) : 0.0f;
  }
  return curvature;
}

static void build_surface(const Mesh &mesh,
                          const float4x4 &matrix,
                          const bool need_curvature,
                          Surface &s)
{
  const Span<float3> local = mesh.vert_positions();
  s.positions.reinitialize(local.size());
  threading::parallel_for(local.index_range(), 4096, [&](const IndexRange range) {
    for (const int v : range) {
      s.positions[v] = math::transform_point(matrix, local[v]);
    }
  });
  const float3x3 normal_matrix = math::transpose(math::invert(float3x3(matrix)));
  const Span<float3> normals = mesh.corner_normals();
  s.corner_normals.reinitialize(normals.size());
  threading::parallel_for(normals.index_range(), 4096, [&](const IndexRange range) {
    for (const int c : range) {
      s.corner_normals[c] = math::normalize(normal_matrix * normals[c]);
    }
  });
  s.corner_verts = mesh.corner_verts();
  s.tris = mesh.corner_tris();
  s.bvh = bke::bvhtree_from_mesh_corner_tris_ex(
      s.positions, mesh.faces(), s.corner_verts, s.tris, IndexMask(mesh.faces_num));
  s.bounds_min = float3(FLT_MAX);
  s.bounds_max = float3(-FLT_MAX);
  for (const float3 &p : s.positions) {
    s.bounds_min = math::min(s.bounds_min, p);
    s.bounds_max = math::max(s.bounds_max, p);
  }
  s.diagonal = math::distance(s.bounds_min, s.bounds_max);
  if (need_curvature) {
    s.curvature = vertex_curvature(mesh, s.positions, math::determinant(float3x3(matrix)) < 0.0f);
  }
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Sampling
 * \{ */

static uint32_t hash(uint32_t x)
{
  /* "lowbias32" by Chris Wellons. */
  x ^= x >> 16;
  x *= 0x7feb352dU;
  x ^= x >> 15;
  x *= 0x846ca68bU;
  x ^= x >> 16;
  return x;
}

static float unit_float(const uint32_t bits)
{
  return float(bits >> 8) * (1.0f / 16777216.0f);
}

static float radical_inverse(uint32_t bits)
{
  bits = (bits << 16U) | (bits >> 16U);
  bits = ((bits & 0x55555555U) << 1U) | ((bits & 0xAAAAAAAAU) >> 1U);
  bits = ((bits & 0x33333333U) << 2U) | ((bits & 0xCCCCCCCCU) >> 2U);
  bits = ((bits & 0x0F0F0F0FU) << 4U) | ((bits & 0xF0F0F0F0U) >> 4U);
  bits = ((bits & 0x00FF00FFU) << 8U) | ((bits & 0xFF00FF00U) >> 8U);
  return unit_float(bits);
}

/**
 * Sample \a i of \a count, cosine-weighted over the hemisphere around the unit \a normal: a
 * Hammersley point shifted by \a shift (a per-texel rotation, so neighbouring texels' noise
 * does not line up), on the side of the geometric normal \a facing.
 */
static float3 hemisphere_sample(
    const float3 &normal, const float3 &facing, const int i, const int count, const float2 &shift)
{
  float u1 = (float(i) + 0.5f) / float(count) + shift.x;
  float u2 = radical_inverse(uint32_t(i)) + shift.y;
  u1 -= std::floor(u1);
  u2 -= std::floor(u2);
  const float r = std::sqrt(u1);
  const float phi = 2.0f * float(M_PI) * u2;
  /* Orthonormal basis around the normal (Duff et al. 2017). */
  const float sign = std::copysign(1.0f, normal.z);
  const float a = -1.0f / (sign + normal.z);
  const float b = normal.x * normal.y * a;
  const float3 t(1.0f + sign * normal.x * normal.x * a, sign * b, -sign * normal.x);
  const float3 bt(b, sign + normal.y * normal.y * a, -normal.y);
  float3 dir = t * (r * std::cos(phi)) + bt * (r * std::sin(phi)) +
               normal * std::sqrt(std::max(0.0f, 1.0f - u1));
  /* Smooth normals can point a sample into the surface: mirror it out. */
  const float below = math::dot(dir, facing);
  if (below < 0.0f) {
    dir -= facing * (2.0f * below);
  }
  return math::normalize(dir);
}

static bool cast(const Surface &s,
                 const float3 &origin,
                 const float3 &dir,
                 const float max_distance,
                 BVHTreeRayHit &hit)
{
  /* The BVH's box test takes direction components under FLT_EPSILON as 0 while the triangle
   * test uses them as they are: a ray grazing a vertex (an object turned 90 degrees in float
   * gives a 7.5e-8 component) then misses boxes it passes through. Make them really 0. */
  float3 direction = dir;
  for (int k = 0; k < 3; k++) {
    if (std::abs(direction[k]) < FLT_EPSILON) {
      direction[k] = 0.0f;
    }
  }
  direction = math::normalize(direction);
  hit.index = -1;
  hit.dist = max_distance;
  BLI_bvhtree_ray_cast(s.bvh.tree,
                       origin,
                       direction,
                       0.0f,
                       &hit,
                       s.bvh.raycast_callback,
                       const_cast<bke::BVHTreeFromMesh *>(&s.bvh));
  return hit.index != -1;
}

static float3 barycentric(const float3 &a, const float3 &b, const float3 &c, const float3 &p)
{
  const float3 v0 = b - a, v1 = c - a, v2 = p - a;
  const float d00 = math::dot(v0, v0), d01 = math::dot(v0, v1), d11 = math::dot(v1, v1);
  const float d20 = math::dot(v2, v0), d21 = math::dot(v2, v1);
  const float denom = d00 * d11 - d01 * d01;
  if (!(std::abs(denom) > 0.0f)) {
    return float3(1.0f / 3.0f);
  }
  const float v = (d11 * d20 - d01 * d21) / denom;
  const float w = (d00 * d21 - d01 * d20) / denom;
  return float3(1.0f - v - w, v, w);
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Baking
 * \{ */

struct BakeSettings {
  bool maps[MAP_TYPES] = {};
  float cage_extrusion = 0.0f;
  float max_distance = 0.0f;
  float occlusion_distance = 0.0f;
  int samples = 64;
  uint32_t seed = 0;
};

struct LowMesh {
  Surface surface;
  Span<float3> object_normals; /* Object space, for the tangent frame. */
  Span<float> tangents;        /* Object space, 4 per corner: xyz and the bitangent sign. */
  float3x3 matrix;             /* Object to world. */
};

/** A point on the measured surface (high, or the low one itself). */
struct SurfacePoint {
  float3 position;
  float3 normal; /* Interpolated, unit. */
  float3 facing; /* Geometric, on the side of the normal. */
  int tri;
  float3 weights;
};

static SurfacePoint surface_point(const Surface &s, const int tri, const float3 &weights)
{
  const int3 &corners = s.tris[tri];
  SurfacePoint p;
  p.tri = tri;
  p.weights = weights;
  p.position = float3(0.0f);
  p.normal = float3(0.0f);
  for (int k = 0; k < 3; k++) {
    p.position += s.positions[s.corner_verts[corners[k]]] * weights[k];
    p.normal += s.corner_normals[corners[k]] * weights[k];
  }
  p.normal = math::normalize(p.normal);
  const float3 &a = s.positions[s.corner_verts[corners[0]]];
  const float3 &b = s.positions[s.corner_verts[corners[1]]];
  const float3 &c = s.positions[s.corner_verts[corners[2]]];
  float3 facing = math::cross(b - a, c - a);
  const float length = math::length(facing);
  facing = length > 0.0f ? facing / length : p.normal;
  p.facing = math::dot(facing, p.normal) < 0.0f ? -facing : facing;
  return p;
}

/** Fraction of hemisphere rays around \a dir from \a origin that leave without a hit within
 * \a distance (occlusion), or their mean free distance as a fraction of it (thickness). */
static float hemisphere_rays(const Surface &s,
                             const float3 &origin,
                             const float3 &dir,
                             const float3 &facing,
                             const float distance,
                             const int samples,
                             const float2 &shift,
                             const bool mean_distance)
{
  float total = 0.0f;
  BVHTreeRayHit hit;
  for (int i = 0; i < samples; i++) {
    const float3 ray = hemisphere_sample(dir, facing, i, samples, shift);
    const bool blocked = cast(s, origin, ray, distance, hit);
    total += mean_distance ? (blocked ? hit.dist / distance : 1.0f) : (blocked ? 0.0f : 1.0f);
  }
  return total / float(samples);
}

static void write(MutableSpan<float> map, const int64_t texel, const float3 &rgb)
{
  float *out = &map[texel * 4];
  out[0] = rgb.x;
  out[1] = rgb.y;
  out[2] = rgb.z;
  out[3] = 1.0f;
}

static void bake_texel(const LowMesh &low,
                       const Surface *high,
                       const BakeSettings &settings,
                       const int64_t texel,
                       const int tri,
                       const float3 &weights,
                       MutableSpan<MutableSpan<float>> maps)
{
  const SurfacePoint at_low = surface_point(low.surface, tri, weights);
  const Surface &measured = high != nullptr ? *high : low.surface;
  SurfacePoint at;
  if (high != nullptr) {
    const float3 origin = at_low.position + at_low.normal * settings.cage_extrusion;
    const float limit = settings.max_distance > 0.0f ? settings.max_distance :
                                                       BVH_RAYCAST_DIST_MAX;
    BVHTreeRayHit hit;
    if (!cast(*high, origin, -at_low.normal, limit, hit)) {
      return; /* Not covered: alpha stays 0. */
    }
    const int3 &corners = high->tris[hit.index];
    at = surface_point(*high,
                       hit.index,
                       barycentric(high->positions[high->corner_verts[corners[0]]],
                                   high->positions[high->corner_verts[corners[1]]],
                                   high->positions[high->corner_verts[corners[2]]],
                                   float3(hit.co)));
  }
  else {
    at = at_low;
  }

  const float3 encoded_normal = at.normal * 0.5f + float3(0.5f);
  if (settings.maps[WORLD_NORMAL]) {
    write(maps[WORLD_NORMAL], texel, encoded_normal);
  }
  if (settings.maps[TANGENT_NORMAL]) {
    /* As Blender's bake: in the low object's space, the interpolated (not normalized) normal and
     * tangent, the bitangent `sign * cross(N, T)`, and the normal solved in that frame. */
    const int3 &corners = low.surface.tris[tri];
    float3 n(0.0f), t(0.0f);
    float sign = 0.0f;
    for (int k = 0; k < 3; k++) {
      n += low.object_normals[corners[k]] * weights[k];
      const float *tangent = &low.tangents[int64_t(corners[k]) * 4];
      t += float3(tangent[0], tangent[1], tangent[2]) * weights[k];
      sign += tangent[3] * weights[k];
    }
    const float3 bitangent = math::cross(n, t) * (sign < 0.0f ? -1.0f : 1.0f);
    const float3x3 frame(t, bitangent, n);
    float3 local(0.0f, 0.0f, 1.0f);
    if (std::abs(math::determinant(frame)) > 1e-12f) {
      local = math::normalize(math::invert(frame) * (math::transpose(low.matrix) * at.normal));
    }
    write(maps[TANGENT_NORMAL], texel, local * 0.5f + float3(0.5f));
  }
  if (settings.maps[POSITION]) {
    float3 rgb;
    for (int k = 0; k < 3; k++) {
      const float extent = measured.bounds_max[k] - measured.bounds_min[k];
      rgb[k] = extent > 1e-12f ? (at.position[k] - measured.bounds_min[k]) / extent : 0.5f;
    }
    write(maps[POSITION], texel, rgb);
  }
  if (settings.maps[HEIGHT]) {
    write(maps[HEIGHT], texel, float3(math::dot(at.position - at_low.position, at_low.normal)));
  }
  if (settings.maps[CURVATURE]) {
    const int3 &corners = measured.tris[at.tri];
    float k = 0.0f;
    for (int c = 0; c < 3; c++) {
      k += measured.curvature[measured.corner_verts[corners[c]]] * at.weights[c];
    }
    write(
        maps[CURVATURE], texel, float3(0.5f + 0.5f * std::clamp(k / float(M_PI_2), -1.0f, 1.0f)));
  }
  if (settings.maps[AO] || settings.maps[THICKNESS]) {
    const float distance = settings.occlusion_distance > 0.0f ? settings.occlusion_distance :
                                                                std::max(measured.diagonal, 1e-6f);
    const float offset = std::max(measured.diagonal, 1e-3f) * 1e-4f;
    const uint32_t key = hash(uint32_t(texel) ^ hash(settings.seed + 0x9e3779b9U));
    const float2 shift(unit_float(hash(key)), unit_float(hash(key ^ 0x68bc21ebU)));
    if (settings.maps[AO]) {
      write(maps[AO],
            texel,
            float3(hemisphere_rays(measured,
                                   at.position + at.facing * offset,
                                   at.normal,
                                   at.facing,
                                   distance,
                                   settings.samples,
                                   shift,
                                   false)));
    }
    if (settings.maps[THICKNESS]) {
      write(maps[THICKNESS],
            texel,
            float3(hemisphere_rays(measured,
                                   at.position - at.facing * offset,
                                   -at.normal,
                                   -at.facing,
                                   distance,
                                   settings.samples,
                                   shift,
                                   true)));
    }
  }
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Python entry point
 * \{ */

static bool parse_maps(PyObject *value, BakeSettings &settings)
{
  PyObject *seq = PySequence_Fast(value, "maps must be a sequence of map names");
  if (seq == nullptr) {
    return false;
  }
  const Py_ssize_t count = PySequence_Fast_GET_SIZE(seq);
  bool ok = count > 0;
  if (!ok) {
    value_error("maps is empty");
  }
  for (Py_ssize_t i = 0; ok && i < count; i++) {
    PyObject *item = PySequence_Fast_GET_ITEM(seq, i);
    const char *name = PyUnicode_Check(item) ? PyUnicode_AsUTF8(item) : nullptr;
    if (name == nullptr) {
      PyErr_SetString(PyExc_TypeError, "maps must be strings");
      ok = false;
      break;
    }
    int found = -1;
    for (int m = 0; m < MAP_TYPES; m++) {
      if (std::strcmp(name, MAP_NAMES[m]) == 0) {
        found = m;
      }
    }
    if (found < 0) {
      value_error(
          "unknown map '%s' (AO, THICKNESS, CURVATURE, POSITION, WORLD_NORMAL, "
          "TANGENT_NORMAL or HEIGHT)",
          name);
      ok = false;
    }
    else if (settings.maps[found]) {
      value_error("map '%s' is listed twice", name);
      ok = false;
    }
    else {
      settings.maps[found] = true;
    }
  }
  Py_DECREF(seq);
  return ok;
}

PyDoc_STRVAR(
    /* Wrap. */
    py_bake_mesh_maps_doc,
    ".. function:: bake_mesh_maps(low, uv_map, width, height, maps, *, low_matrix, high=None, "
    "high_matrix=None, cage_extrusion=0.0, max_distance=0.0, ao_distance=0.0, samples=64, "
    "tangents=None, seed=0, padding=4)\n"
    "\n"
    "   Bake mesh maps into the UV layout of ``low``: for each texel a UV triangle covers, a\n"
    "   point of the measured surface. With ``high``, that is where a ray from the cage (the low\n"
    "   surface pushed out along its interpolated normal by ``cage_extrusion``) going back along\n"
    "   the normal first meets ``high``; without, the low surface itself. Images are row-major,\n"
    "   bottom row first.\n"
    "\n"
    "   Maps (RGBA float32; one-value maps repeat it in RGB; A is 1 where the texel has a\n"
    "   sample, else 0, also where padding filled RGB):\n"
    "\n"
    "   - ``AO``: the fraction of cosine-weighted hemisphere rays (Hammersley samples, rotated\n"
    "     per texel) that meet nothing within ``ao_distance``.\n"
    "   - ``THICKNESS``: the mean distance rays into the surface travel before leaving it, as a\n"
    "     fraction of ``ao_distance`` (1 for thick).\n"
    "   - ``CURVATURE``: per-vertex mean dihedral angle (length-weighted, signed), interpolated\n"
    "     and mapped to 0..1: 0.5 is flat, above convex, 1.0 at 90 degrees or more.\n"
    "   - ``POSITION``: the point in the measured surface's world bounding box, 0..1 per axis\n"
    "     (0.5 along an axis the box is flat in).\n"
    "   - ``WORLD_NORMAL``: the measured surface's interpolated normal, ``0.5 * n + 0.5``.\n"
    "   - ``TANGENT_NORMAL``: that normal in the low mesh's tangent space, OpenGL (+Y), as\n"
    "     Blender bakes it.\n"
    "   - ``HEIGHT``: the measured point's distance from the low surface along its normal, in\n"
    "     world units (raw, positive outward).\n"
    "\n"
    "   :arg low: The low mesh.\n"
    "   :type low: :class:`bpy.types.Mesh`\n"
    "   :arg uv_map: Name of its UV map.\n"
    "   :arg maps: Map names.\n"
    "   :arg low_matrix: Its object's world matrix (16 floats, row-major, or a Matrix).\n"
    "   :arg high: The high mesh, or None to measure the low one.\n"
    "   :arg high_matrix: Its world matrix (default: identity).\n"
    "   :arg cage_extrusion: How far out the rays start (world units).\n"
    "   :arg max_distance: How far rays from the cage go (0: no limit).\n"
    "   :arg ao_distance: How far occlusion and thickness rays go (0: the measured surface's\n"
    "      bounding-box diagonal).\n"
    "   :arg samples: Rays per texel for AO and for thickness.\n"
    "   :arg tangents: For ``TANGENT_NORMAL``: float32, 4 per corner of ``low`` (tangent xyz in\n"
    "      object space and bitangent sign), as ``Mesh.calc_tangents`` gives them.\n"
    "   :arg seed: Varies the per-texel sample rotation.\n"
    "   :arg padding: Texels without a sample, up to this many pixels from one, take its RGB.\n"
    "   :return: Map name to float32 bytes of ``width * height * 4`` values.\n"
    "   :rtype: dict[str, bytes]\n");
static PyObject *py_bake_mesh_maps(PyObject * /*self*/, PyObject *args, PyObject *kw)
{
  PyObject *py_low = nullptr, *py_maps = nullptr, *py_low_matrix = nullptr;
  PyObject *py_high = Py_None, *py_high_matrix = Py_None, *py_tangents = Py_None;
  const char *uv_map = nullptr;
  int width = 0, height = 0, samples = 64, seed = 0, padding = 4;
  float cage_extrusion = 0.0f, max_distance = 0.0f, ao_distance = 0.0f;
  static const char *kwlist[] = {"low",
                                 "uv_map",
                                 "width",
                                 "height",
                                 "maps",
                                 "low_matrix",
                                 "high",
                                 "high_matrix",
                                 "cage_extrusion",
                                 "max_distance",
                                 "ao_distance",
                                 "samples",
                                 "tangents",
                                 "seed",
                                 "padding",
                                 nullptr};
  if (!PyArg_ParseTupleAndKeywords(args,
                                   kw,
                                   "OsiiO|$OOOfffiOii:bake_mesh_maps",
                                   const_cast<char **>(kwlist),
                                   &py_low,
                                   &uv_map,
                                   &width,
                                   &height,
                                   &py_maps,
                                   &py_low_matrix,
                                   &py_high,
                                   &py_high_matrix,
                                   &cage_extrusion,
                                   &max_distance,
                                   &ao_distance,
                                   &samples,
                                   &py_tangents,
                                   &seed,
                                   &padding))
  {
    return nullptr;
  }
  const Mesh *low = mesh_from_py(py_low, "low");
  if (low == nullptr) {
    return nullptr;
  }
  const Mesh *high = nullptr;
  if (py_high != Py_None && (high = mesh_from_py(py_high, "high")) == nullptr) {
    return nullptr;
  }
  if (py_low_matrix == nullptr) {
    PyErr_SetString(PyExc_TypeError, "bake_mesh_maps() missing keyword argument 'low_matrix'");
    return nullptr;
  }
  float4x4 low_matrix, high_matrix = float4x4::identity();
  if (!matrix_from_py(py_low_matrix, "low_matrix", low_matrix) ||
      (py_high_matrix != Py_None && !matrix_from_py(py_high_matrix, "high_matrix", high_matrix)))
  {
    return nullptr;
  }
  BakeSettings settings;
  if (!parse_maps(py_maps, settings)) {
    return nullptr;
  }
  int map_count = 0;
  for (const bool wanted : settings.maps) {
    map_count += wanted ? 1 : 0;
  }
  if (width < 1 || height < 1 || int64_t(width) * height > MAX_IMAGE_PIXELS) {
    return value_error(
        "width and height must be at least 1 and give at most %lld pixels, not %d x %d",
        (long long)MAX_IMAGE_PIXELS,
        width,
        height);
  }
  if (int64_t(width) * height * 4 * map_count > MAX_FLOATS) {
    return value_error("%d maps of %d x %d pixels are more than %lld floats (4 GiB)",
                       map_count,
                       width,
                       height,
                       (long long)MAX_FLOATS);
  }
  if (samples < 1 || samples > MAX_SAMPLES) {
    return value_error("samples must be between 1 and %d, not %d", MAX_SAMPLES, samples);
  }
  if (!(cage_extrusion >= 0.0f && std::isfinite(cage_extrusion)) ||
      !(max_distance >= 0.0f && std::isfinite(max_distance)) ||
      !(ao_distance >= 0.0f && std::isfinite(ao_distance)))
  {
    return value_error(
        "cage_extrusion, max_distance and ao_distance must be finite and not negative, not %g, "
        "%g and %g",
        double(cage_extrusion),
        double(max_distance),
        double(ao_distance));
  }
  if (padding < 0) {
    return value_error("padding must not be negative, not %d", padding);
  }
  if (low->faces_num == 0) {
    return value_error("mesh '%s' has no faces", low->id.name + 2);
  }
  if (high != nullptr && high->faces_num == 0) {
    return value_error("mesh '%s' has no faces", high->id.name + 2);
  }
  for (const float4x4 *matrix : {&low_matrix, &high_matrix}) {
    const float det = math::determinant(float3x3(*matrix));
    if (!(det != 0.0f && std::isfinite(det)) ||
        !std::all_of(
            &(*matrix)[0][0], &(*matrix)[0][0] + 16, [](float v) { return std::isfinite(v); }))
    {
      return value_error("the object matrices must be finite and invertible");
    }
  }
  const VArray<float2> uv_varray = *low->attributes().lookup<float2>(uv_map,
                                                                     bke::AttrDomain::Corner);
  if (!uv_varray) {
    return value_error("mesh '%s' has no UV map named '%s'", low->id.name + 2, uv_map);
  }
  PyBuf tangent_buf;
  if (settings.maps[TANGENT_NORMAL]) {
    if (py_tangents == Py_None) {
      return value_error("TANGENT_NORMAL needs tangents (4 floats per corner)");
    }
    const int64_t expected = int64_t(low->corners_num) * 4;
    if (!tangent_buf.acquire(py_tangents, 'f', expected, "tangents")) {
      return nullptr;
    }
    if (tangent_buf.size() != expected) {
      return value_error("tangents: expected %lld floats (%d corners x 4), got %lld",
                         (long long)expected,
                         low->corners_num,
                         (long long)tangent_buf.size());
    }
  }
  settings.cage_extrusion = cage_extrusion;
  settings.max_distance = max_distance;
  settings.occlusion_distance = ao_distance;
  settings.samples = samples;
  settings.seed = uint32_t(seed);

  /* Mesh caches are filled here, with the GIL held. */
  const VArraySpan<float2> uvs(uv_varray);
  const Span<int3> low_tris = low->corner_tris();
  const Span<int> low_tri_faces = low->corner_tri_faces();
  LowMesh low_mesh;
  low_mesh.object_normals = low->corner_normals();
  low_mesh.tangents = tangent_buf.span<float>();
  low_mesh.matrix = float3x3(low_matrix);
  if (high != nullptr) {
    high->corner_tris();
    high->corner_normals();
  }
  const bool curvature = settings.maps[CURVATURE];
  const int64_t num = int64_t(width) * height;
  Array<Array<float>> pixels(MAP_TYPES);
  Array<MutableSpan<float>> maps(MAP_TYPES);
  for (const int m : IndexRange(MAP_TYPES)) {
    if (settings.maps[m]) {
      pixels[m] = Array<float>(num * 4, 0.0f);
      maps[m] = pixels[m];
    }
  }

  Py_BEGIN_ALLOW_THREADS;
  build_surface(*low, low_matrix, curvature && high == nullptr, low_mesh.surface);
  Surface high_surface;
  if (high != nullptr) {
    build_surface(*high, high_matrix, curvature, high_surface);
  }
  const Surface *measured_high = high != nullptr ? &high_surface : nullptr;
  Array<int> texel_tri(num);
  Array<float3> texel_weights(num);
  rasterize_uv_tris(uvs, low_tris, low_tri_faces, {}, {}, width, height, texel_tri, texel_weights);
  threading::parallel_for(IndexRange(num), 64, [&](const IndexRange range) {
    for (const int64_t texel : range) {
      if (texel_tri[texel] >= 0) {
        bake_texel(low_mesh,
                   measured_high,
                   settings,
                   texel,
                   texel_tri[texel],
                   texel_weights[texel],
                   maps);
      }
    }
  });
  /* Coverage: the texels given a sample (the same in every map). */
  Array<bool> covered(num);
  const Span<float> first = maps[std::distance(
      settings.maps, std::find(settings.maps, settings.maps + MAP_TYPES, true))];
  for (const int64_t i : IndexRange(num)) {
    covered[i] = first[i * 4 + 3] > 0.0f;
  }
  for (const int m : IndexRange(MAP_TYPES)) {
    if (settings.maps[m]) {
      pad_texels(covered, width, height, padding, 4, maps[m]);
      for (const int64_t i : IndexRange(num)) {
        maps[m][i * 4 + 3] = covered[i] ? 1.0f : 0.0f;
      }
    }
  }
  Py_END_ALLOW_THREADS;

  PyObject *result = PyDict_New();
  if (result == nullptr) {
    return nullptr;
  }
  for (const int m : IndexRange(MAP_TYPES)) {
    if (!settings.maps[m]) {
      continue;
    }
    PyObject *bytes = bytes_from(pixels[m].as_span());
    if (bytes == nullptr || PyDict_SetItemString(result, MAP_NAMES[m], bytes) != 0) {
      Py_XDECREF(bytes);
      Py_DECREF(result);
      return nullptr;
    }
    Py_DECREF(bytes);
  }
  return result;
}

#ifdef __GNUC__
#  pragma GCC diagnostic push
#  pragma GCC diagnostic ignored "-Wcast-function-type"
#endif

PyMethodDef mesh_maps_methods[] = {
    {"bake_mesh_maps",
     (PyCFunction)py_bake_mesh_maps,
     METH_VARARGS | METH_KEYWORDS,
     py_bake_mesh_maps_doc},
    {nullptr, nullptr, 0, nullptr},
};

#ifdef __GNUC__
#  pragma GCC diagnostic pop
#endif

/** \} */

}  // namespace blender::agent
