/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup pyagent
 *
 * Mesh-map baking: per-texel maps of a low-poly mesh's UV layout, measured on a high-poly mesh
 * by rays cast from a cage around the low one (or on the low mesh itself): ambient occlusion,
 * thickness, curvature, position, world- and tangent-space normals, height, material IDs, vertex
 * colours and the rays that missed. These are the inputs of a PBR texture set (see
 * `agent.texture`).
 */

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstring>
#include <limits>

#include "BLI_array.hh"
#include "BLI_index_mask.hh"
#include "BLI_kdopbvh.hh"
#include "BLI_math_matrix.hh"
#include "BLI_math_vector.hh"
#include "BLI_offset_indices.hh"
#include "BLI_task.hh"
#include "BLI_vector.hh"
#include "BLI_virtual_array.hh"

#include "BKE_attribute.hh"
#include "BKE_bvhutils.hh"
#include "BKE_mesh.hh"

#include "DNA_mesh_types.h"

#include "agent_py_module.hh"
#include "agent_py_util.hh"
#include "agent_rays.hh"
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
  MISSED,
  ID,
  COLOR,
  MAP_TYPES
};
static constexpr const char *MAP_NAMES[MAP_TYPES] = {"AO",
                                                     "THICKNESS",
                                                     "CURVATURE",
                                                     "POSITION",
                                                     "WORLD_NORMAL",
                                                     "TANGENT_NORMAL",
                                                     "HEIGHT",
                                                     "MISSED",
                                                     "ID",
                                                     "COLOR"};
static constexpr int MAX_SAMPLES = 4096;
/** At most 2^30 floats (4 GiB) in all the maps together. */
static constexpr int64_t MAX_FLOATS = int64_t(1) << 30;

/** A mesh and its object-to-world matrix. */
struct MeshPart {
  const Mesh *mesh;
  float4x4 matrix;
};

/**
 * One or more meshes in world space, as one: for casting rays at and interpolating their
 * attributes. Vertices, corners, faces and triangles of several meshes follow each other in order.
 */
struct Surface {
  Array<float3> positions;      /* World space. */
  Array<float3> corner_normals; /* World space, unit length. */
  Array<float> curvature;       /* Per vertex: see #vertex_curvature. Empty if not needed. */
  Span<int> corner_verts;
  Span<int3> tris;
  Span<int> tri_faces;
  /* The joined topology of several meshes (one mesh's own arrays are used as they are). */
  Array<int> joined_corner_verts, joined_tri_faces, joined_face_offsets;
  Array<int3> joined_tris;
  /** The faces, for offsets into them of several meshes too. */
  OffsetIndices<int> faces;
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

/** World-space positions and corner normals of one mesh, into the given slices. */
static void transform_part(const MeshPart &part,
                           MutableSpan<float3> r_positions,
                           MutableSpan<float3> r_corner_normals)
{
  const Span<float3> local = part.mesh->vert_positions();
  threading::parallel_for(local.index_range(), 4096, [&](const IndexRange range) {
    for (const int v : range) {
      r_positions[v] = math::transform_point(part.matrix, local[v]);
    }
  });
  const float3x3 normal_matrix = math::transpose(math::invert(float3x3(part.matrix)));
  const Span<float3> normals = part.mesh->corner_normals();
  threading::parallel_for(normals.index_range(), 4096, [&](const IndexRange range) {
    for (const int c : range) {
      r_corner_normals[c] = math::normalize(normal_matrix * normals[c]);
    }
  });
}

static void build_surface(const Span<MeshPart> parts, const bool need_curvature, Surface &s)
{
  int64_t verts = 0, corners = 0, faces = 0, tris = 0;
  for (const MeshPart &part : parts) {
    verts += part.mesh->verts_num;
    corners += part.mesh->corners_num;
    faces += part.mesh->faces_num;
    tris += part.mesh->corner_tris().size();
  }
  s.positions.reinitialize(verts);
  s.corner_normals.reinitialize(corners);
  if (need_curvature) {
    s.curvature.reinitialize(verts);
  }
  if (parts.size() == 1) {
    const Mesh &mesh = *parts[0].mesh;
    s.corner_verts = mesh.corner_verts();
    s.tris = mesh.corner_tris();
    s.tri_faces = mesh.corner_tri_faces();
  }
  else {
    s.joined_corner_verts.reinitialize(corners);
    s.joined_tris.reinitialize(tris);
    s.joined_tri_faces.reinitialize(tris);
    s.joined_face_offsets.reinitialize(faces + 1);
  }
  int vert_start = 0, corner_start = 0, face_start = 0, tri_start = 0;
  for (const MeshPart &part : parts) {
    const Mesh &mesh = *part.mesh;
    const IndexRange vert_range(vert_start, mesh.verts_num);
    const IndexRange corner_range(corner_start, mesh.corners_num);
    transform_part(part,
                   s.positions.as_mutable_span().slice(vert_range),
                   s.corner_normals.as_mutable_span().slice(corner_range));
    if (need_curvature) {
      s.curvature.as_mutable_span()
          .slice(vert_range)
          .copy_from(vertex_curvature(mesh,
                                      s.positions.as_span().slice(vert_range),
                                      math::determinant(float3x3(part.matrix)) < 0.0f));
    }
    if (parts.size() > 1) {
      const Span<int> corner_verts = mesh.corner_verts();
      for (const int c : corner_verts.index_range()) {
        s.joined_corner_verts[corner_start + c] = corner_verts[c] + vert_start;
      }
      const Span<int3> part_tris = mesh.corner_tris();
      const Span<int> tri_faces = mesh.corner_tri_faces();
      for (const int t : part_tris.index_range()) {
        s.joined_tris[tri_start + t] = part_tris[t] + int3(corner_start);
        s.joined_tri_faces[tri_start + t] = tri_faces[t] + face_start;
      }
      const Span<int> face_offsets = mesh.face_offsets();
      for (const int f : IndexRange(mesh.faces_num)) {
        s.joined_face_offsets[face_start + f] = face_offsets[f] + corner_start;
      }
      tri_start += int(part_tris.size());
    }
    vert_start += mesh.verts_num;
    corner_start += mesh.corners_num;
    face_start += mesh.faces_num;
  }
  OffsetIndices<int> face_offsets = parts[0].mesh->faces();
  if (parts.size() > 1) {
    s.joined_face_offsets.last() = corner_start;
    s.corner_verts = s.joined_corner_verts;
    s.tris = s.joined_tris;
    s.tri_faces = s.joined_tri_faces;
    face_offsets = OffsetIndices<int>(s.joined_face_offsets);
  }
  s.faces = face_offsets;
  s.bounds_min = float3(FLT_MAX);
  s.bounds_max = float3(-FLT_MAX);
  for (const float3 &p : s.positions) {
    s.bounds_min = math::min(s.bounds_min, p);
    s.bounds_max = math::max(s.bounds_max, p);
  }
  s.diagonal = math::distance(s.bounds_min, s.bounds_max);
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

/** Rays over the hemisphere around a direction: directions of a golden-angle spiral, which spreads
 * them evenly for any count (less noise than Hammersley points through the polar map). */
struct HemispherePattern {
  /** The angle of each sample, as a unit vector. */
  Array<float2> turns;

  explicit HemispherePattern(const int count) : turns(count)
  {
    constexpr double golden = 0.6180339887498949;
    for (const int i : turns.index_range()) {
      const double turn = double(i) * golden;
      const double angle = 2.0 * M_PI * (turn - std::floor(turn));
      turns[i] = float2(float(std::cos(angle)), float(std::sin(angle)));
    }
  }
};

/** The cosine-weighted rays of one texel: \a shift moves every sample along the spiral (by up to
 * one) and turns it, so neighbouring texels' noise does not line up. */
class HemisphereRays {
 public:
  HemisphereRays(const HemispherePattern &pattern,
                 const float3 &normal,
                 const float3 &facing,
                 const float2 &shift)
      : pattern_(pattern), normal_(normal), facing_(facing), shift_(shift.x)
  {
    /* Orthonormal basis around the normal (Duff et al. 2017), turned. */
    const float sign = std::copysign(1.0f, normal.z);
    const float a = -1.0f / (sign + normal.z);
    const float b = normal.x * normal.y * a;
    const float3 t(1.0f + sign * normal.x * normal.x * a, sign * b, -sign * normal.x);
    const float3 bt(b, sign + normal.y * normal.y * a, -normal.y);
    const float angle = 2.0f * float(M_PI) * shift.y;
    const float cos = std::cos(angle), sin = std::sin(angle);
    tangent_ = t * cos + bt * sin;
    bitangent_ = bt * cos - t * sin;
  }

  float3 operator[](const int i) const
  {
    const float u = (float(i) + shift_) / float(pattern_.turns.size());
    const float r = std::sqrt(u);
    const float2 &turn = pattern_.turns[i];
    float3 dir = tangent_ * (r * turn.x) + bitangent_ * (r * turn.y) +
                 normal_ * std::sqrt(std::max(0.0f, 1.0f - u));
    /* Smooth normals can point a sample into the surface: mirror it out. */
    const float below = math::dot(dir, facing_);
    if (below < 0.0f) {
      dir -= facing_ * (2.0f * below);
    }
    return math::normalize(dir);
  }

 private:
  const HemispherePattern &pattern_;
  float3 normal_, facing_, tangent_, bitangent_;
  float shift_;
};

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
  Span<float> cage;            /* World space, 3 per vertex; empty: push along the normals. */
  Span<float> skew;            /* Per corner, 0..1; empty: 0 everywhere. */
};

/** What the measured mesh carries for the ID and COLOR maps (empty when not asked for). */
struct MeasuredAttributes {
  Span<int> face_ids;
  Span<float> corner_colors; /* 4 per corner. */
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

/** A texel whose surroundings are measured: the surface it shows. */
struct Viewpoint {
  int64_t texel;
  float3 position, normal, facing;
};

/** The rays of a batch of texels, in the order they are cast in. Rays that start near each other
 * and go the same way meet the same boxes and triangles: cast one after another, they find them
 * in the processor's cache, and each has little left to search after the triangles the last one
 * ended at. */
class RayBatch {
 public:
  /** Texels a batch takes at a time: enough rays for many to go each way. */
  static int texels(const int samples)
  {
    return std::clamp(RAYS / samples, 1, 512);
  }

  /** The rays of \a points' hemispheres: over the surface, or under it (\a inside). */
  void aim(const Span<Viewpoint> points,
           const HemispherePattern &pattern,
           const uint32_t seed,
           const bool inside)
  {
    const int samples = int(pattern.turns.size());
    directions_.reinitialize(points.size() * samples);
    cells_.reinitialize(directions_.size());
    order_.reinitialize(directions_.size());
    int starts[CELLS + 1] = {};
    int ray = 0;
    for (const Viewpoint &p : points) {
      const uint32_t key = hash(uint32_t(p.texel) ^ hash(seed + 0x9e3779b9U));
      const float2 shift(unit_float(hash(key)), unit_float(hash(key ^ 0x68bc21ebU)));
      const HemisphereRays rays(
          pattern, inside ? -p.normal : p.normal, inside ? -p.facing : p.facing, shift);
      for (int i = 0; i < samples; i++, ray++) {
        directions_[ray] = rays[i];
        cells_[ray] = cell(directions_[ray]);
        starts[cells_[ray] + 1]++;
      }
    }
    for (int i = 0; i < CELLS; i++) {
      starts[i + 1] += starts[i];
    }
    for (const int i : cells_.index_range()) {
      order_[starts[cells_[i]]++] = i;
    }
  }

  Span<float3> directions() const
  {
    return directions_;
  }
  Span<int> order() const
  {
    return order_;
  }

 private:
  static constexpr int RAYS = 32768;
  static constexpr int SIDE = 16;
  static constexpr int CELLS = SIDE * SIDE;

  Array<float3> directions_;
  Array<uint8_t> cells_;
  Array<int> order_;

  /** Which of the CELLS ways \a direction goes (its place on an unfolded octahedron, in rows run
   * to and fro so that one cell leads to its neighbour). */
  static uint8_t cell(const float3 &direction)
  {
    const float size = std::abs(direction.x) + std::abs(direction.y) + std::abs(direction.z);
    float2 at(direction.x / size, direction.y / size);
    if (direction.z < 0.0f) {
      at = float2(std::copysign(1.0f - std::abs(at.y), at.x),
                  std::copysign(1.0f - std::abs(at.x), at.y));
    }
    const int x = std::clamp(int((at.x + 1.0f) * 0.5f * SIDE), 0, SIDE - 1);
    const int y = std::clamp(int((at.y + 1.0f) * 0.5f * SIDE), 0, SIDE - 1);
    return uint8_t(y * SIDE + (y & 1 ? SIDE - 1 - x : x));
  }
};

static void write(MutableSpan<float> map, const int64_t texel, const float3 &rgb)
{
  float *out = &map[texel * 4];
  out[0] = rgb.x;
  out[1] = rgb.y;
  out[2] = rgb.z;
  out[3] = 1.0f;
}

/** A distinct colour per ID: hues a golden-ratio turn apart, saturation 0.7, value 0.95. */
static float3 id_color(const int id)
{
  double hue = double(id) * 0.6180339887498949;
  hue = (hue - std::floor(hue)) * 6.0;
  const int sector = std::min(int(hue), 5);
  const float f = float(hue - double(sector));
  const float v = 0.95f, s = 0.7f;
  const float p = v * (1.0f - s), q = v * (1.0f - s * f), t = v * (1.0f - s * (1.0f - f));
  switch (sector) {
    case 0:
      return float3(v, t, p);
    case 1:
      return float3(q, v, p);
    case 2:
      return float3(p, v, t);
    case 3:
      return float3(p, q, v);
    case 4:
      return float3(t, p, v);
    default:
      return float3(v, p, q);
  }
}

/**
 * The ray that measures the high mesh at a point of the low one. It starts on the cage (the low
 * point pushed out along its interpolated normal by the extrusion, or the matching point of an
 * explicit cage mesh) and goes back through the low point. Skew bends the push direction toward
 * the low triangle's own normal, which keeps details on flat faces next to bevels from sliding
 * sideways (at the cost of gaps in the cage at hard edges).
 */
static void cage_ray(const LowMesh &low,
                     const BakeSettings &settings,
                     const int tri,
                     const float3 &weights,
                     const SurfacePoint &at_low,
                     float3 &r_origin,
                     float3 &r_direction)
{
  const int3 &corners = low.surface.tris[tri];
  float3 push = at_low.normal;
  float distance = settings.cage_extrusion;
  if (!low.cage.is_empty()) {
    float3 cage_point(0.0f);
    for (int k = 0; k < 3; k++) {
      const float *co = &low.cage[int64_t(low.surface.corner_verts[corners[k]]) * 3];
      cage_point += float3(co[0], co[1], co[2]) * weights[k];
    }
    const float3 offset = cage_point - at_low.position;
    distance = math::length(offset);
    if (distance > 0.0f) {
      push = offset / distance;
    }
  }
  if (!low.skew.is_empty()) {
    float amount = 0.0f;
    for (int k = 0; k < 3; k++) {
      amount += low.skew[corners[k]] * weights[k];
    }
    /* No skew leaves the ray exactly as without a skew array (no renormalising). */
    if (amount > 0.0f) {
      const float3 bent = math::interpolate(push, at_low.facing, std::min(amount, 1.0f));
      const float length = math::length(bent);
      if (length > 1e-6f) {
        push = bent / length;
      }
    }
  }
  r_origin = at_low.position + push * distance;
  r_direction = -push;
}

/**
 * Bake one texel's maps but AO and THICKNESS, and set \a r_view to where those are measured;
 * false where the ray from the cage missed the high mesh. \a tree holds the measured mesh, or
 * nothing when no ray is needed (no high mesh, no AO and no thickness).
 */
static bool bake_texel(const LowMesh &low,
                       const Surface *high,
                       const RayTree &tree,
                       const MeasuredAttributes &attributes,
                       const BakeSettings &settings,
                       const int64_t texel,
                       const int tri,
                       const float3 &weights,
                       MutableSpan<MutableSpan<float>> maps,
                       Viewpoint &r_view)
{
  const SurfacePoint at_low = surface_point(low.surface, tri, weights);
  const Surface &measured = high != nullptr ? *high : low.surface;
  SurfacePoint at;
  if (high != nullptr) {
    float3 origin, direction;
    cage_ray(low, settings, tri, weights, at_low, origin, direction);
    const float limit = settings.max_distance > 0.0f ? settings.max_distance :
                                                       std::numeric_limits<float>::infinity();
    RayHit hit;
    if (!tree.closest(origin, direction, limit, hit)) {
      if (settings.maps[MISSED]) {
        write(maps[MISSED], texel, float3(1.0f));
      }
      return false;
    }
    const int3 &corners = high->tris[hit.tri];
    at = surface_point(*high,
                       hit.tri,
                       barycentric(high->positions[high->corner_verts[corners[0]]],
                                   high->positions[high->corner_verts[corners[1]]],
                                   high->positions[high->corner_verts[corners[2]]],
                                   origin + direction * hit.distance));
  }
  else {
    at = at_low;
  }

  if (settings.maps[MISSED]) {
    write(maps[MISSED], texel, float3(0.0f));
  }
  if (settings.maps[ID]) {
    write(maps[ID], texel, id_color(attributes.face_ids[measured.tri_faces[at.tri]]));
  }
  if (settings.maps[COLOR]) {
    const int3 &corners = measured.tris[at.tri];
    float3 rgb(0.0f);
    for (int k = 0; k < 3; k++) {
      const float *color = &attributes.corner_colors[int64_t(corners[k]) * 4];
      rgb += float3(color[0], color[1], color[2]) * at.weights[k];
    }
    write(maps[COLOR], texel, rgb);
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
  r_view = {texel, at.position, at.normal, at.facing};
  return true;
}

/** The AO and THICKNESS maps at \a points, at most \a RayBatch::texels of them. */
static void bake_surroundings(const Surface &measured,
                              const RayTree &tree,
                              const HemispherePattern &pattern,
                              const BakeSettings &settings,
                              const Span<Viewpoint> points,
                              RayBatch &batch,
                              MutableSpan<MutableSpan<float>> maps)
{
  const int samples = settings.samples;
  const float distance = settings.occlusion_distance > 0.0f ? settings.occlusion_distance :
                                                              std::max(measured.diagonal, 1e-6f);
  const float offset = std::max(measured.diagonal, 1e-3f) * 1e-4f;
  if (settings.maps[AO]) {
    /* The share of each texel's rays that meet nothing within `distance`. */
    batch.aim(points, pattern, settings.seed, false);
    Array<int, 512> open(points.size(), 0);
    int leaf = -1;
    for (const int ray : batch.order()) {
      const Viewpoint &p = points[ray / samples];
      const float3 origin = p.position + p.facing * offset;
      open[ray / samples] += tree.blocked(origin, batch.directions()[ray], distance, leaf) ? 0 : 1;
    }
    for (const int i : points.index_range()) {
      write(maps[AO], points[i].texel, float3(float(open[i]) / float(samples)));
    }
  }
  if (settings.maps[THICKNESS]) {
    /* How far each texel's rays go before they meet something, on average, as a fraction of
     * `distance`, the farthest that counts. */
    batch.aim(points, pattern, settings.seed, true);
    Array<float> shares(points.size() * samples);
    int leaf = -1;
    for (const int ray : batch.order()) {
      const Viewpoint &p = points[ray / samples];
      const float3 origin = p.position - p.facing * offset;
      shares[ray] = tree.distance(origin, batch.directions()[ray], distance, leaf) / distance;
    }
    for (const int i : points.index_range()) {
      float total = 0.0f;
      for (const float share : shares.as_span().slice(int64_t(i) * samples, samples)) {
        total += share;
      }
      write(maps[THICKNESS], points[i].texel, float3(total / float(samples)));
    }
  }
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Python entry point
 * \{ */

static bool matrix_usable(const float4x4 &matrix)
{
  const float det = math::determinant(float3x3(matrix));
  return det != 0.0f && std::isfinite(det) &&
         std::all_of(&matrix[0][0], &matrix[0][0] + 16, [](float v) { return std::isfinite(v); });
}

/**
 * The high meshes: None (none), one mesh with an optional matrix, or a list or tuple of meshes
 * with None (all identity) or a list or tuple of as many matrices.
 */
/**
 * Read a mesh or a list or tuple of meshes (\a mesh_arg) with no matrix, one matrix, or a list
 * of one per mesh (\a matrix_arg). None adds nothing.
 */
static bool parse_highs(PyObject *py_high,
                        PyObject *py_high_matrix,
                        const char *mesh_arg,
                        const char *matrix_arg,
                        Vector<MeshPart> &r_parts)
{
  if (py_high == Py_None) {
    return true;
  }
  if (!PyList_Check(py_high) && !PyTuple_Check(py_high)) {
    MeshPart part = {mesh_from_py(py_high, mesh_arg), float4x4::identity()};
    if (part.mesh == nullptr ||
        (py_high_matrix != Py_None && !matrix_from_py(py_high_matrix, matrix_arg, part.matrix)))
    {
      return false;
    }
    r_parts.append(part);
    return true;
  }
  const Py_ssize_t count = PySequence_Size(py_high);
  if (count == 0) {
    value_error("%s is an empty list", mesh_arg);
    return false;
  }
  const bool matrices = py_high_matrix != Py_None;
  if (matrices && ((!PyList_Check(py_high_matrix) && !PyTuple_Check(py_high_matrix)) ||
                   PySequence_Size(py_high_matrix) != count))
  {
    value_error("with a list of meshes, %s must be None or a list of as many matrices (%zd)",
                matrix_arg,
                count);
    return false;
  }
  for (Py_ssize_t i = 0; i < count; i++) {
    /* Borrowed references: the list or tuple holds them. */
    PyObject *item = PyList_Check(py_high) ? PyList_GET_ITEM(py_high, i) :
                                             PyTuple_GET_ITEM(py_high, i);
    MeshPart part = {mesh_from_py(item, mesh_arg), float4x4::identity()};
    if (part.mesh == nullptr) {
      return false;
    }
    if (matrices) {
      PyObject *matrix = PyList_Check(py_high_matrix) ? PyList_GET_ITEM(py_high_matrix, i) :
                                                        PyTuple_GET_ITEM(py_high_matrix, i);
      if (!matrix_from_py(matrix, matrix_arg, part.matrix)) {
        return false;
      }
    }
    r_parts.append(part);
  }
  return true;
}

/** Acquire a buffer that must hold exactly \a count elements of \a kind. */
static bool acquire_exact(
    PyBuf &buf, PyObject *obj, const char kind, const int64_t count, const char *arg_name)
{
  if (!buf.acquire(obj, kind, count, arg_name)) {
    return false;
  }
  if (buf.size() != count) {
    value_error(
        "%s: expected %lld values, got %lld", arg_name, (long long)count, (long long)buf.size());
    return false;
  }
  return true;
}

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
          "TANGENT_NORMAL, HEIGHT, MISSED, ID or COLOR)",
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
    "high_matrix=None, cage_extrusion=0.0, cage_positions=None, skew=None, max_distance=0.0, "
    "ao_distance=0.0, samples=64, tangents=None, ids=None, colors=None, seed=0, padding=4, "
    "uncovered=0.0)\n"
    "\n"
    "   Bake mesh maps into the UV layout of ``low``: for each texel a UV triangle covers, a\n"
    "   point of the measured surface. With ``high``, that is where a ray from the cage going\n"
    "   back through the low point first meets ``high``; without, the low surface itself. The\n"
    "   cage is the low surface pushed out along its interpolated normal by ``cage_extrusion``,\n"
    "   or ``cage_positions``. Images are row-major, bottom row first. Where UV pieces overlap\n"
    "   (stacked or mirrored), one of them has all the texels: see ``uv_face_priority``.\n"
    "\n"
    "   Maps (RGBA float32; one-value maps repeat it in RGB; A is 1 where the texel has a\n"
    "   sample, else 0, also where padding filled RGB; texels without a sample that padding\n"
    "   does not reach hold ``uncovered`` in RGB):\n"
    "\n"
    "   - ``AO``: the fraction of cosine-weighted hemisphere rays (evenly spread, turned\n"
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
    "   - ``MISSED``: 1 where the ray from the cage met nothing, else 0. Its samples are every\n"
    "     texel a UV triangle covers (A is 1 there), where the other maps have none for a miss.\n"
    "   - ``ID``: a colour per ``ids`` value of the face hit: hue ``fract(id * 0.6180339887)``,\n"
    "     saturation 0.7, value 0.95 (HSV), so neighbouring IDs differ.\n"
    "   - ``COLOR``: ``colors`` interpolated at the point hit (RGB; their alpha is not baked).\n"
    "\n"
    "   :arg low: The low mesh.\n"
    "   :type low: :class:`bpy.types.Mesh`\n"
    "   :arg uv_map: Name of its UV map.\n"
    "   :arg maps: Map names.\n"
    "   :arg low_matrix: Its object's world matrix (16 floats, row-major, or a Matrix).\n"
    "   :arg high: The high mesh, a list of high meshes (measured as one: rays meet the nearest\n"
    "      of them), or None to measure the low one.\n"
    "   :arg high_matrix: Its world matrix, or a list of one per high mesh (default: identity).\n"
    "   :arg cage_extrusion: How far out the rays start (world units).\n"
    "   :arg cage_positions: Instead of ``cage_extrusion``: float32, 3 per vertex of ``low``, "
    "the\n"
    "      cage in world space (a copy of the low mesh, pushed out where it needs to be). Each\n"
    "      ray starts at the cage point and goes through the matching low point. Needs ``high``.\n"
    "   :arg skew: float32, one per corner of ``low``, 0..1: bends each ray from the push\n"
    "      direction (the interpolated normal, or toward the cage) to the low triangle's own\n"
    "      normal, so details on flat faces next to bevels land under their place in the UVs.\n"
    "      Needs ``high``.\n"
    "   :arg max_distance: How far rays from the cage go (0: no limit).\n"
    "   :arg ao_distance: How far occlusion and thickness rays go (0: the measured surface's\n"
    "      bounding-box diagonal).\n"
    "   :arg samples: Rays per texel for AO and for thickness.\n"
    "   :arg tangents: For ``TANGENT_NORMAL``: float32, 4 per corner of ``low`` (tangent xyz in\n"
    "      object space and bitangent sign), as ``Mesh.calc_tangents`` gives them.\n"
    "   :arg ids: For ``ID``: int32, one per face of the measured mesh (``high``, else ``low``;\n"
    "      of several high meshes, their faces one mesh after the other).\n"
    "   :arg colors: For ``COLOR``: float32, 4 per corner of the measured mesh (RGBA, as a\n"
    "      corner colour attribute holds them; of several, likewise in order).\n"
    "   :arg seed: Varies the per-texel sample rotation.\n"
    "   :arg padding: Texels without a sample, up to this many pixels from one, take its RGB.\n"
    "   :arg uncovered: RGB of the texels without a sample past ``padding``. NaN marks them for\n"
    "      compositing several bakes; :func:`uv_dilate` pads the result.\n"
    "   :return: Map name to float32 bytes of ``width * height * 4`` values.\n"
    "   :rtype: dict[str, bytes]\n");
static PyObject *py_bake_mesh_maps(PyObject * /*self*/, PyObject *args, PyObject *kw)
{
  PyObject *py_low = nullptr, *py_maps = nullptr, *py_low_matrix = nullptr;
  PyObject *py_high = Py_None, *py_high_matrix = Py_None, *py_tangents = Py_None;
  PyObject *py_cage = Py_None, *py_skew = Py_None, *py_ids = Py_None, *py_colors = Py_None;
  const char *uv_map = nullptr;
  int width = 0, height = 0, samples = 64, seed = 0, padding = 4;
  float cage_extrusion = 0.0f, max_distance = 0.0f, ao_distance = 0.0f, uncovered = 0.0f;
  static const char *kwlist[] = {
      "low",        "uv_map",       "width",       "height",         "maps",
      "low_matrix", "high",         "high_matrix", "cage_extrusion", "cage_positions",
      "skew",       "max_distance", "ao_distance", "samples",        "tangents",
      "ids",        "colors",       "seed",        "padding",        "uncovered",
      nullptr};
  if (!PyArg_ParseTupleAndKeywords(args,
                                   kw,
                                   "OsiiO|$OOOfOOffiOOOiif:bake_mesh_maps",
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
                                   &py_cage,
                                   &py_skew,
                                   &max_distance,
                                   &ao_distance,
                                   &samples,
                                   &py_tangents,
                                   &py_ids,
                                   &py_colors,
                                   &seed,
                                   &padding,
                                   &uncovered))
  {
    return nullptr;
  }
  const Mesh *low = mesh_from_py(py_low, "low");
  if (low == nullptr) {
    return nullptr;
  }
  Vector<MeshPart> highs;
  if (!parse_highs(py_high, py_high_matrix, "high", "high_matrix", highs)) {
    return nullptr;
  }
  const bool has_high = !highs.is_empty();
  if (py_low_matrix == nullptr) {
    PyErr_SetString(PyExc_TypeError, "bake_mesh_maps() missing keyword argument 'low_matrix'");
    return nullptr;
  }
  float4x4 low_matrix;
  if (!matrix_from_py(py_low_matrix, "low_matrix", low_matrix)) {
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
  int64_t high_verts = 0, high_corners = 0, high_faces = 0;
  for (const MeshPart &part : highs) {
    if (part.mesh->faces_num == 0) {
      return value_error("mesh '%s' has no faces", part.mesh->id.name + 2);
    }
    high_verts += part.mesh->verts_num;
    high_corners += part.mesh->corners_num;
    high_faces += part.mesh->faces_num;
  }
  if (high_corners > std::numeric_limits<int>::max() ||
      high_verts > std::numeric_limits<int>::max())
  {
    return value_error("the high meshes have more than 2^31 corners or vertices in all");
  }
  if (!matrix_usable(low_matrix) ||
      !std::all_of(highs.begin(), highs.end(), [](const MeshPart &part) {
        return matrix_usable(part.matrix);
      }))
  {
    return value_error("the object matrices must be finite and invertible");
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
  /* The cage and skew shape the rays to the high mesh: without one they would do nothing. */
  if (!has_high && (py_cage != Py_None || py_skew != Py_None)) {
    return value_error("cage_positions and skew need a high mesh");
  }
  PyBuf cage_buf, skew_buf, id_buf, color_buf;
  if (py_cage != Py_None) {
    if (cage_extrusion > 0.0f) {
      return value_error("give cage_extrusion or cage_positions, not both");
    }
    if (!acquire_exact(cage_buf, py_cage, 'f', int64_t(low->verts_num) * 3, "cage_positions")) {
      return nullptr;
    }
    const Span<float> cage = cage_buf.span<float>();
    if (!std::all_of(cage.begin(), cage.end(), [](float v) { return std::isfinite(v); })) {
      return value_error("cage_positions must be finite");
    }
  }
  if (py_skew != Py_None) {
    if (!acquire_exact(skew_buf, py_skew, 'f', low->corners_num, "skew")) {
      return nullptr;
    }
    const Span<float> skew = skew_buf.span<float>();
    if (!std::all_of(skew.begin(), skew.end(), [](float v) { return v >= 0.0f && v <= 1.0f; })) {
      return value_error("skew must be between 0 and 1");
    }
  }
  const int64_t measured_faces = has_high ? high_faces : low->faces_num;
  const int64_t measured_corners = has_high ? high_corners : low->corners_num;
  if (settings.maps[ID] && py_ids == Py_None) {
    return value_error("ID needs ids (one per face of the measured mesh)");
  }
  if (py_ids != Py_None && !acquire_exact(id_buf, py_ids, 'i', measured_faces, "ids")) {
    return nullptr;
  }
  if (settings.maps[COLOR] && py_colors == Py_None) {
    return value_error("COLOR needs colors (4 floats per corner of the measured mesh)");
  }
  if (py_colors != Py_None) {
    if (!acquire_exact(color_buf, py_colors, 'f', measured_corners * 4, "colors")) {
      return nullptr;
    }
    const Span<float> colors = color_buf.span<float>();
    if (!std::all_of(colors.begin(), colors.end(), [](float v) { return std::isfinite(v); })) {
      return value_error("colors must be finite");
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
  low_mesh.cage = cage_buf.span<float>();
  low_mesh.skew = skew_buf.span<float>();
  MeasuredAttributes attributes;
  attributes.face_ids = id_buf.span<int>();
  attributes.corner_colors = color_buf.span<float>();
  for (const MeshPart &part : highs) {
    part.mesh->corner_tris();
    part.mesh->corner_tri_faces();
    part.mesh->corner_normals();
  }
  const bool curvature = settings.maps[CURVATURE];
  const int64_t num = int64_t(width) * height;
  Array<Array<float>> pixels(MAP_TYPES);
  Array<MutableSpan<float>> maps(MAP_TYPES);
  for (const int m : IndexRange(MAP_TYPES)) {
    if (settings.maps[m]) {
      pixels[m] = Array<float>(num * 4, uncovered);
      maps[m] = pixels[m];
    }
  }

  Py_BEGIN_ALLOW_THREADS;
  const MeshPart low_part = {low, low_matrix};
  build_surface({low_part}, curvature && !has_high, low_mesh.surface);
  Surface high_surface;
  if (has_high) {
    build_surface(highs, curvature, high_surface);
  }
  const Surface *measured_high = has_high ? &high_surface : nullptr;
  const Surface &measured = has_high ? high_surface : low_mesh.surface;
  RayTree tree;
  if (has_high || settings.maps[AO] || settings.maps[THICKNESS]) {
    tree = RayTree(measured.positions, measured.corner_verts, measured.tris);
  }
  const HemispherePattern pattern(settings.samples);
  Array<int> texel_tri(num);
  Array<float3> texel_weights(num);
  rasterize_uv_tris(uvs,
                    low_tris,
                    low_tri_faces,
                    {},
                    uv_face_priority(*low, uvs),
                    width,
                    height,
                    texel_tri,
                    texel_weights);
  /* Coverage: the texels a UV triangle covers, and of those the ones whose ray hit. MISSED has
   * a sample at every one of the first, the other maps only at the second. */
  Array<bool> in_layout(num), hit(num);
  const bool surroundings = settings.maps[AO] || settings.maps[THICKNESS];
  const int batch_texels = RayBatch::texels(settings.samples);
  threading::parallel_for(IndexRange(num), 512, [&](const IndexRange range) {
    RayBatch batch;
    Vector<Viewpoint> points;
    points.reserve(batch_texels);
    auto flush = [&]() {
      bake_surroundings(measured, tree, pattern, settings, points, batch, maps);
      points.clear();
    };
    for (const int64_t texel : range) {
      Viewpoint point;
      in_layout[texel] = texel_tri[texel] >= 0;
      hit[texel] = in_layout[texel] && bake_texel(low_mesh,
                                                  measured_high,
                                                  tree,
                                                  attributes,
                                                  settings,
                                                  texel,
                                                  texel_tri[texel],
                                                  texel_weights[texel],
                                                  maps,
                                                  point);
      if (hit[texel] && surroundings) {
        points.append(point);
        if (points.size() == batch_texels) {
          flush();
        }
      }
    }
    if (!points.is_empty()) {
      flush();
    }
  });
  for (const int m : IndexRange(MAP_TYPES)) {
    if (settings.maps[m]) {
      const Span<bool> covered = m == MISSED ? in_layout.as_span() : hit.as_span();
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

PyDoc_STRVAR(
    /* Wrap. */
    py_surface_distances_doc,
    ".. function:: surface_distances(points, surface, *, matrix=None)\n"
    "\n"
    "   The distance from each point to the nearest point of a surface: one mesh, or several\n"
    "   taken as one (as ``high`` and ``high_matrix`` of :func:`bake_mesh_maps`), in world\n"
    "   space. Points run in parallel.\n"
    "\n"
    "   :arg points: float32, 3 per point, world space.\n"
    "   :arg surface: A mesh, or a list or tuple of meshes.\n"
    "   :arg matrix: Object-to-world matrix of the mesh, or a list of one per mesh (None: "
    "identity).\n"
    "   :return: float32 bytes, one distance per point.\n"
    "   :rtype: bytes\n");
static PyObject *py_surface_distances(PyObject * /*self*/, PyObject *args, PyObject *kw)
{
  PyObject *py_points = nullptr, *py_surface = nullptr, *py_matrix = Py_None;
  static const char *kwlist[] = {"points", "surface", "matrix", nullptr};
  if (!PyArg_ParseTupleAndKeywords(args,
                                   kw,
                                   "OO|$O:surface_distances",
                                   const_cast<char **>(kwlist),
                                   &py_points,
                                   &py_surface,
                                   &py_matrix))
  {
    return nullptr;
  }
  if (py_surface == Py_None) {
    return value_error("surface must be a mesh or a list of meshes, not None");
  }
  Vector<MeshPart> parts;
  if (!parse_highs(py_surface, py_matrix, "surface", "matrix", parts)) {
    return nullptr;
  }
  int64_t verts = 0, corners = 0;
  for (const MeshPart &part : parts) {
    if (part.mesh->faces_num == 0) {
      return value_error("mesh '%s' has no faces", part.mesh->id.name + 2);
    }
    if (!matrix_usable(part.matrix)) {
      return value_error("the matrices must be finite and invertible");
    }
    verts += part.mesh->verts_num;
    corners += part.mesh->corners_num;
  }
  if (corners > std::numeric_limits<int>::max() || verts > std::numeric_limits<int>::max()) {
    return value_error("the meshes have more than 2^31 corners or vertices in all");
  }
  PyBuf points_buf;
  if (!points_buf.acquire(py_points, 'f', -1, "points")) {
    return nullptr;
  }
  if (points_buf.size() % 3 != 0) {
    return value_error("points: expected 3 float32 values per point, got %lld",
                       (long long)points_buf.size());
  }
  const Span<float> coords = points_buf.span<float>();
  if (!std::all_of(coords.begin(), coords.end(), [](float v) { return std::isfinite(v); })) {
    return value_error("points must be finite");
  }
  /* Mesh caches are filled here, with the GIL held. */
  for (const MeshPart &part : parts) {
    part.mesh->corner_tris();
    part.mesh->corner_tri_faces();
    part.mesh->corner_normals();
  }
  const int64_t num = coords.size() / 3;
  Array<float> distances(num);
  Py_BEGIN_ALLOW_THREADS;
  Surface surface;
  build_surface(parts, false, surface);
  bke::BVHTreeFromMesh bvh = bke::bvhtree_from_mesh_corner_tris_ex(surface.positions,
                                                                   surface.faces,
                                                                   surface.corner_verts,
                                                                   surface.tris,
                                                                   surface.faces.index_range());
  threading::parallel_for(IndexRange(num), 256, [&](const IndexRange range) {
    for (const int64_t i : range) {
      const float3 co(coords[i * 3], coords[i * 3 + 1], coords[i * 3 + 2]);
      BVHTreeNearest nearest;
      nearest.index = -1;
      nearest.dist_sq = FLT_MAX;
      BLI_bvhtree_find_nearest(bvh.tree, co, &nearest, bvh.nearest_callback, &bvh);
      distances[i] = nearest.index >= 0 ? std::sqrt(nearest.dist_sq) : FLT_MAX;
    }
  });
  Py_END_ALLOW_THREADS;
  return bytes_from(distances.as_span());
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
    {"surface_distances",
     (PyCFunction)py_surface_distances,
     METH_VARARGS | METH_KEYWORDS,
     py_surface_distances_doc},
    {nullptr, nullptr, 0, nullptr},
};

#ifdef __GNUC__
#  pragma GCC diagnostic pop
#endif

/** \} */

}  // namespace blender::agent
