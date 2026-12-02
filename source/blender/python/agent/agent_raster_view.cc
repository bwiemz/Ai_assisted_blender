/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup pyagent
 *
 * `_agent.raster_view()`: a deterministic CPU rasterizer for diagnostic views of a mesh
 * (clay, normals, attributes, UV checker, islands, depth, optional wireframe). It needs no GPU,
 * window or scene changes, so it behaves the same in background mode and in the UI.
 *
 * Pipeline: project vertices, bin triangles into row bands, rasterize bands in parallel into a
 * visibility buffer (depth, triangle, perspective-correct barycentrics), shade every pixel, then
 * draw the mesh's real edges depth-tested on top.
 */

#include <algorithm>
#include <cmath>
#include <cstring>
#include <optional>

#include "BLI_array.hh"
#include "BLI_color_types.hh"
#include "BLI_disjoint_set.hh"
#include "BLI_math_matrix.hh"
#include "BLI_math_vector.hh"
#include "BLI_task.hh"
#include "BLI_vector.hh"
#include "BLI_virtual_array.hh"

#include "BKE_attribute.hh"
#include "BKE_mesh.hh"

#include "DNA_mesh_types.h"

#include "agent_py_module.hh"
#include "agent_py_util.hh"

namespace blender::agent {

enum class ViewMode { Clay, Normal, Attribute, UVChecker, Islands, Depth };

static std::optional<ViewMode> parse_mode(const StringRef mode)
{
  if (mode == "CLAY") {
    return ViewMode::Clay;
  }
  if (mode == "NORMAL") {
    return ViewMode::Normal;
  }
  if (mode == "ATTRIBUTE") {
    return ViewMode::Attribute;
  }
  if (mode == "UV_CHECKER") {
    return ViewMode::UVChecker;
  }
  if (mode == "ISLANDS") {
    return ViewMode::Islands;
  }
  if (mode == "DEPTH") {
    return ViewMode::Depth;
  }
  return std::nullopt;
}

/** Screen-space vertex: x, y in pixels (y up), z = NDC depth, w = clip w. */
struct ScreenVert {
  float x, y, z, inv_w;
  bool valid;
};

struct VisBuffer {
  int width, height;
  Array<float> depth;
  Array<int> tri;
  Array<float2> bary; /* Perspective-correct weights of corners 1 and 2. */
  Array<bool> back;   /* Triangle seen from behind (clockwise on screen). */
};

static void rasterize(const Span<ScreenVert> sv,
                      const Span<int3> tris,
                      const Span<int> corner_verts,
                      VisBuffer &vb)
{
  const int band_height = 16;
  const int bands = (vb.height + band_height - 1) / band_height;

  /* Bin triangles by the bands their screen bounding box touches. */
  Array<Vector<int>> band_tris(bands);
  for (const int t : tris.index_range()) {
    const ScreenVert &a = sv[corner_verts[tris[t][0]]];
    const ScreenVert &b = sv[corner_verts[tris[t][1]]];
    const ScreenVert &c = sv[corner_verts[tris[t][2]]];
    if (!a.valid || !b.valid || !c.valid) {
      continue;
    }
    const float ymin = std::min({a.y, b.y, c.y}), ymax = std::max({a.y, b.y, c.y});
    const float xmin = std::min({a.x, b.x, c.x}), xmax = std::max({a.x, b.x, c.x});
    if (ymax < 0.0f || ymin >= vb.height || xmax < 0.0f || xmin >= vb.width) {
      continue;
    }
    const int b0 = std::max(0, int(std::floor(ymin)) / band_height);
    const int b1 = std::min(bands - 1, int(std::floor(ymax)) / band_height);
    for (int band = b0; band <= b1; band++) {
      band_tris[band].append(t);
    }
  }

  threading::parallel_for(IndexRange(bands), 1, [&](const IndexRange range) {
    for (const int band : range) {
      const int y_begin = band * band_height;
      const int y_end = std::min(vb.height, y_begin + band_height);
      for (const int t : band_tris[band]) {
        const ScreenVert &a = sv[corner_verts[tris[t][0]]];
        const ScreenVert &b = sv[corner_verts[tris[t][1]]];
        const ScreenVert &c = sv[corner_verts[tris[t][2]]];
        const float area = (b.x - a.x) * (c.y - a.y) - (c.x - a.x) * (b.y - a.y);
        if (std::abs(area) < 1e-12f) {
          continue;
        }
        const bool back = area < 0.0f;
        const int x0 = std::max(0, int(std::floor(std::min({a.x, b.x, c.x}))));
        const int x1 = std::min(vb.width - 1, int(std::ceil(std::max({a.x, b.x, c.x}))));
        const int y0 = std::max(y_begin, int(std::floor(std::min({a.y, b.y, c.y}))));
        const int y1 = std::min(y_end - 1, int(std::ceil(std::max({a.y, b.y, c.y}))));
        for (int y = y0; y <= y1; y++) {
          const float py = y + 0.5f;
          for (int x = x0; x <= x1; x++) {
            const float px = x + 0.5f;
            /* Screen-space barycentrics. */
            const float w0 = ((b.x - px) * (c.y - py) - (c.x - px) * (b.y - py)) / area;
            const float w1 = ((c.x - px) * (a.y - py) - (a.x - px) * (c.y - py)) / area;
            const float w2 = 1.0f - w0 - w1;
            if (w0 < -1e-6f || w1 < -1e-6f || w2 < -1e-6f) {
              continue;
            }
            const float z = w0 * a.z + w1 * b.z + w2 * c.z; /* NDC z is screen-linear. */
            const int64_t i = int64_t(y) * vb.width + x;
            if (z >= vb.depth[i] || z < -1.0f || z > 1.0f) {
              continue;
            }
            /* Perspective-correct weights for attributes. */
            const float p0 = w0 * a.inv_w, p1 = w1 * b.inv_w, p2 = w2 * c.inv_w;
            const float sum = p0 + p1 + p2;
            vb.depth[i] = z;
            vb.tri[i] = t;
            vb.bary[i] = float2(p1 / sum, p2 / sum);
            vb.back[i] = back;
          }
        }
      }
    }
  });
}

static float3 ramp(float t)
{
  /* Blue, cyan, green, yellow, red. */
  static const float3 stops[5] = {
      {0.05f, 0.15f, 0.9f}, {0.0f, 0.8f, 0.9f}, {0.1f, 0.85f, 0.2f}, {0.95f, 0.9f, 0.1f},
      {0.9f, 0.1f, 0.05f}};
  t = std::clamp(t, 0.0f, 1.0f) * 4.0f;
  const int i = std::min(3, int(t));
  return math::interpolate(stops[i], stops[i + 1], t - i);
}

/**
 * A saturated colour for a small id. Hues step by the golden ratio, so consecutive ids (and
 * the first ids of different objects) land far apart on the colour wheel.
 */
static float3 id_color(const uint32_t id)
{
  constexpr double golden = 0.6180339887498949;
  const double cycle = 0.55 + double(id) * golden;
  const float hue = float(cycle - std::floor(cycle)) * 6.0f;
  const float value = (id & 1) ? 0.75f : 0.92f;
  const float saturation = 0.7f;
  const int sector = std::min(5, int(hue));
  const float f = hue - sector;
  const float p = value * (1.0f - saturation);
  const float q = value * (1.0f - saturation * f);
  const float t = value * (1.0f - saturation * (1.0f - f));
  switch (sector) {
    case 0:
      return {value, t, p};
    case 1:
      return {q, value, p};
    case 2:
      return {p, value, t};
    case 3:
      return {p, q, value};
    case 4:
      return {t, p, value};
    default:
      return {value, p, q};
  }
}

static uchar to_byte(const float v)
{
  return uchar(std::clamp(int(std::lround(v * 255.0f)), 0, 255));
}

/** Draw the mesh's edges over \a pixels with a depth test against \a vb. */
static void draw_wire(const Span<ScreenVert> sv,
                      const Span<int2> edges,
                      const VisBuffer &vb,
                      const float4 &color,
                      MutableSpan<uchar> pixels)
{
  constexpr float depth_bias = 2e-4f;
  /* The alpha of \a color is the line's opacity over what is already drawn. */
  const float opacity = std::clamp(color.w, 0.0f, 1.0f);
  const float3 rgb(color.x, color.y, color.z);
  for (const int2 edge : edges) {
    const ScreenVert &a = sv[edge[0]];
    const ScreenVert &b = sv[edge[1]];
    if (!a.valid || !b.valid) {
      continue;
    }
    const float dx = b.x - a.x, dy = b.y - a.y;
    const int steps = std::max(1, int(std::ceil(std::max(std::abs(dx), std::abs(dy)))));
    if (steps > 4 * (vb.width + vb.height)) {
      continue; /* Degenerate projection. */
    }
    for (int s = 0; s <= steps; s++) {
      const float f = float(s) / steps;
      const int x = int(std::floor(a.x + dx * f));
      const int y = int(std::floor(a.y + dy * f));
      if (x < 0 || y < 0 || x >= vb.width || y >= vb.height) {
        continue;
      }
      const float z = a.z + (b.z - a.z) * f;
      const int64_t i = int64_t(y) * vb.width + x;
      if (z <= vb.depth[i] + depth_bias) {
        uchar *px = &pixels[i * 4];
        for (int c = 0; c < 3; c++) {
          px[c] = to_byte(math::interpolate(px[c] / 255.0f, rgb[c], opacity));
        }
        px[3] = 255;
      }
    }
  }
}

PyDoc_STRVAR(
    /* Wrap. */
    py_raster_view_doc,
    ".. function:: raster_view(mesh, matrix, width, height, mode, *, view_matrix=None, "
    "attribute=None, uv_map=None, wire=False, wire_color=(0, 0, 0, 1), "
    "background=(0.18, 0.18, 0.18, 1), color_buffer=None, depth_buffer=None, id_seed=0)\n"
    "\n"
    "   Rasterize a diagnostic view of a mesh on the CPU.\n"
    "\n"
    "   :arg matrix: Object to clip space (projection @ view @ object), 16 floats row-major or "
    "a 4x4 matrix.\n"
    "   :arg mode: 'CLAY', 'NORMAL' (object normal * 0.5 + 0.5), 'ATTRIBUTE' (float on a "
    "blue-to-red ramp between its min and max, colours as stored), 'UV_CHECKER', 'ISLANDS', "
    "'DEPTH'.\n"
    "   :arg view_matrix: Object to view space, for lighting (defaults to ``matrix``).\n"
    "   :arg wire_color: Line colour; alpha is the line's opacity over the shaded surface.\n"
    "   :arg id_seed: Mixed into the ISLANDS colours; give each object of a composite a different "
    "seed so their islands differ in colour.\n"
    "   :arg color_buffer: Optional writable RGBA8 buffer (width*height*4) to draw into instead "
    "of a new image; pixels this mesh does not cover are left as they are.\n"
    "   :arg depth_buffer: Optional writable float32 buffer (width*height) shared between calls "
    "so several meshes composite with correct occlusion; initialise it to +inf.\n"
    "   :return: RGBA8 pixels, rows bottom first, or None when ``color_buffer`` is given.\n"
    "   :rtype: bytes | None\n");
static PyObject *py_raster_view(PyObject * /*self*/, PyObject *args, PyObject *kw)
{
  PyObject *py_mesh, *py_matrix, *py_view = Py_None;
  int width, height;
  const char *mode_str;
  const char *attribute = nullptr;
  const char *uv_map = nullptr;
  int wire = 0;
  int id_seed = 0;
  PyObject *py_wire_color = nullptr, *py_background = nullptr;
  PyObject *py_color_buffer = Py_None, *py_depth_buffer = Py_None;
  static const char *kwlist[] = {"mesh",
                                 "matrix",
                                 "width",
                                 "height",
                                 "mode",
                                 "view_matrix",
                                 "attribute",
                                 "uv_map",
                                 "wire",
                                 "wire_color",
                                 "background",
                                 "color_buffer",
                                 "depth_buffer",
                                 "id_seed",
                                 nullptr};
  if (!PyArg_ParseTupleAndKeywords(args,
                                   kw,
                                   "OOiis|$OzzpOOOOi:raster_view",
                                   const_cast<char **>(kwlist),
                                   &py_mesh,
                                   &py_matrix,
                                   &width,
                                   &height,
                                   &mode_str,
                                   &py_view,
                                   &attribute,
                                   &uv_map,
                                   &wire,
                                   &py_wire_color,
                                   &py_background,
                                   &py_color_buffer,
                                   &py_depth_buffer,
                                   &id_seed))
  {
    return nullptr;
  }
  const Mesh *mesh = mesh_from_py(py_mesh, "mesh");
  if (mesh == nullptr) {
    return nullptr;
  }
  if (width <= 0 || height <= 0 || int64_t(width) * height > (int64_t(1) << 26)) {
    return value_error("width and height must be positive and at most 64 Mpixel in total");
  }
  const std::optional<ViewMode> mode = parse_mode(mode_str);
  if (!mode) {
    return value_error(
        "unknown mode '%s' (CLAY, NORMAL, ATTRIBUTE, UV_CHECKER, ISLANDS, DEPTH)", mode_str);
  }
  float4x4 matrix, view_matrix;
  if (!matrix_from_py(py_matrix, "matrix", matrix)) {
    return nullptr;
  }
  if (py_view == Py_None) {
    view_matrix = matrix;
  }
  else if (!matrix_from_py(py_view, "view_matrix", view_matrix)) {
    return nullptr;
  }
  float4 wire_color(0.0f, 0.0f, 0.0f, 1.0f), background(0.18f, 0.18f, 0.18f, 1.0f);
  if (py_wire_color && !float4_from_py(py_wire_color, "wire_color", wire_color)) {
    return nullptr;
  }
  if (py_background && !float4_from_py(py_background, "background", background)) {
    return nullptr;
  }

  /* Look up the data the mode needs while we still hold the GIL (for error reporting). */
  const bke::AttributeAccessor attributes = mesh->attributes();
  std::optional<VArraySpan<float>> attr_float;
  std::optional<VArraySpan<ColorGeometry4f>> attr_color;
  std::optional<VArraySpan<float2>> uvs;
  float attr_min = 0.0f, attr_max = 1.0f;
  if (*mode == ViewMode::Attribute) {
    if (attribute == nullptr) {
      return value_error("mode 'ATTRIBUTE' needs attribute=<name>");
    }
    const std::optional<bke::AttributeMetaData> meta = attributes.lookup_meta_data(attribute);
    if (!meta) {
      return value_error("mesh '%s' has no attribute '%s'", mesh->id.name + 2, attribute);
    }
    if (ELEM(meta->data_type, bke::AttrType::ColorFloat, bke::AttrType::ColorByte)) {
      attr_color.emplace(
          *attributes.lookup<ColorGeometry4f>(attribute, bke::AttrDomain::Corner));
    }
    else {
      attr_float.emplace(*attributes.lookup<float>(attribute, bke::AttrDomain::Corner));
      if (!attr_float->is_empty()) {
        const auto [lo, hi] = std::minmax_element(attr_float->begin(), attr_float->end());
        attr_min = *lo;
        attr_max = *hi;
      }
    }
  }
  if (*mode == ViewMode::UVChecker) {
    const StringRefNull name = uv_map ? StringRefNull(uv_map) :
                                        mesh->active_or_default_uv_map_name();
    if (name.is_empty()) {
      return value_error("mesh '%s' has no UV map", mesh->id.name + 2);
    }
    const VArray<float2> uv_varray = *attributes.lookup<float2>(name, bke::AttrDomain::Corner);
    if (!uv_varray) {
      return value_error("mesh '%s' has no UV map named '%s'", mesh->id.name + 2, name.c_str());
    }
    uvs.emplace(uv_varray);
  }

  const int64_t num_pixels = int64_t(width) * height;
  PyBuf color_buf, depth_buf;
  const bool use_color_buffer = py_color_buffer != Py_None;
  if (use_color_buffer &&
      !color_buf.acquire(py_color_buffer, 'B', num_pixels * 4, "color_buffer", true))
  {
    return nullptr;
  }
  if (py_depth_buffer != Py_None &&
      !depth_buf.acquire(py_depth_buffer, 'f', num_pixels, "depth_buffer", true))
  {
    return nullptr;
  }
  Array<uchar> own_pixels(use_color_buffer ? 0 : num_pixels * 4);
  MutableSpan<uchar> pixels = use_color_buffer ? color_buf.mutable_span<uchar>() :
                                                 own_pixels.as_mutable_span();

  Py_BEGIN_ALLOW_THREADS;
  {
    const Span<float3> positions = mesh->vert_positions();
    const Span<int> corner_verts = mesh->corner_verts();
    const Span<int3> tris = mesh->corner_tris();
    const Span<float3> corner_normals = mesh->faces_num ? mesh->corner_normals() :
                                                          Span<float3>();

    Array<ScreenVert> sv(positions.size());
    threading::parallel_for(positions.index_range(), 4096, [&](const IndexRange range) {
      for (const int v : range) {
        const float4 clip = matrix * float4(positions[v], 1.0f);
        ScreenVert &s = sv[v];
        s.valid = clip.w > 1e-6f;
        if (!s.valid) {
          continue;
        }
        const float inv_w = 1.0f / clip.w;
        s.x = (clip.x * inv_w * 0.5f + 0.5f) * width;
        s.y = (clip.y * inv_w * 0.5f + 0.5f) * height;
        s.z = clip.z * inv_w;
        s.inv_w = inv_w;
      }
    });

    VisBuffer vb{width,
                 height,
                 Array<float>(num_pixels, std::numeric_limits<float>::infinity()),
                 Array<int>(num_pixels, -1),
                 Array<float2>(num_pixels),
                 Array<bool>(num_pixels, false)};
    if (depth_buf.size() > 0) {
      vb.depth.as_mutable_span().copy_from(depth_buf.span<float>().take_front(num_pixels));
    }
    rasterize(sv, tris, corner_verts, vb);
    if (depth_buf.size() > 0) {
      depth_buf.mutable_span<float>().take_front(num_pixels).copy_from(vb.depth);
    }

    /* Island ids per vertex for ISLANDS. */
    Array<int> vert_island;
    if (*mode == ViewMode::Islands) {
      DisjointSet<int> islands(mesh->verts_num);
      for (const int2 edge : mesh->edges()) {
        islands.join(edge[0], edge[1]);
      }
      /* Compact ids in order of first vertex, so colours do not depend on root choice. */
      vert_island.reinitialize(mesh->verts_num);
      Array<int> root_id(mesh->verts_num, -1);
      int next_id = 0;
      for (const int v : IndexRange(mesh->verts_num)) {
        int &id = root_id[islands.find_root(v)];
        if (id < 0) {
          id = next_id++;
        }
        vert_island[v] = id;
      }
    }

    float depth_min = std::numeric_limits<float>::infinity(), depth_max = -depth_min;
    if (*mode == ViewMode::Depth) {
      for (const float d : vb.depth) {
        if (std::isfinite(d)) {
          depth_min = std::min(depth_min, d);
          depth_max = std::max(depth_max, d);
        }
      }
    }

    const float3x3 normal_matrix = math::transpose(
        math::invert(float3x3(view_matrix)));
    const float3 light = math::normalize(float3(-0.4f, 0.6f, 0.7f));

    threading::parallel_for(IndexRange(num_pixels), 8192, [&](const IndexRange range) {
      for (const int64_t i : range) {
        uchar *out = &pixels[i * 4];
        const int t = vb.tri[i];
        if (t < 0) {
          if (use_color_buffer) {
            continue;
          }
          out[0] = to_byte(background.x);
          out[1] = to_byte(background.y);
          out[2] = to_byte(background.z);
          out[3] = to_byte(background.w);
          continue;
        }
        const int3 tri = tris[t];
        const float2 b = vb.bary[i];
        const float w0 = 1.0f - b.x - b.y;
        auto lerp3 = [&](const Span<float3> data) {
          return data[tri[0]] * w0 + data[tri[1]] * b.x + data[tri[2]] * b.y;
        };
        float3 n_obj = corner_normals.is_empty() ? float3(0, 0, 1) :
                                                   math::normalize(lerp3(corner_normals));
        float3 n_view = math::normalize(normal_matrix * n_obj);
        if (n_view.z < 0.0f) {
          n_view = -n_view; /* Two-sided lighting. */
        }
        const float diffuse = std::max(0.0f, math::dot(n_view, light));
        float3 color;
        switch (*mode) {
          case ViewMode::Clay: {
            const float3 base = vb.back[i] ? float3(0.8f, 0.42f, 0.42f) : float3(0.8f);
            color = base * (0.25f + 0.75f * diffuse);
            break;
          }
          case ViewMode::Normal:
            color = n_obj * 0.5f + 0.5f;
            break;
          case ViewMode::Attribute:
            if (attr_color) {
              const Span<ColorGeometry4f> c = *attr_color;
              const ColorGeometry4f v0 = c[tri[0]], v1 = c[tri[1]], v2 = c[tri[2]];
              color = float3(v0.r, v0.g, v0.b) * w0 + float3(v1.r, v1.g, v1.b) * b.x +
                      float3(v2.r, v2.g, v2.b) * b.y;
            }
            else {
              const Span<float> f = *attr_float;
              const float v = f[tri[0]] * w0 + f[tri[1]] * b.x + f[tri[2]] * b.y;
              const float range_size = attr_max - attr_min;
              color = ramp(range_size > 1e-12f ? (v - attr_min) / range_size : 0.5f);
            }
            color *= 0.6f + 0.4f * diffuse;
            break;
          case ViewMode::UVChecker: {
            const Span<float2> uv = *uvs;
            const float2 p = uv[tri[0]] * w0 + uv[tri[1]] * b.x + uv[tri[2]] * b.y;
            const int check = (int(std::floor(p.x * 8.0f)) + int(std::floor(p.y * 8.0f))) & 1;
            color = (check ? float3(0.85f, 0.85f, 0.85f) : float3(0.25f, 0.25f, 0.3f)) *
                    (0.45f + 0.55f * diffuse);
            break;
          }
          case ViewMode::Islands:
            color = id_color(uint32_t(vert_island[corner_verts[tri[0]]]) +
                             uint32_t(id_seed) * 101U) *
                    (0.35f + 0.65f * diffuse);
            break;
          case ViewMode::Depth: {
            const float range_size = depth_max - depth_min;
            const float d = range_size > 1e-12f ? (vb.depth[i] - depth_min) / range_size : 0.0f;
            color = float3(1.0f - d);
            break;
          }
        }
        out[0] = to_byte(color.x);
        out[1] = to_byte(color.y);
        out[2] = to_byte(color.z);
        out[3] = 255;
      }
    });

    if (wire) {
      draw_wire(sv, mesh->edges(), vb, wire_color, pixels);
    }
  }
  Py_END_ALLOW_THREADS;

  if (use_color_buffer) {
    Py_RETURN_NONE;
  }
  return bytes_from(own_pixels.as_span());
}

#ifdef __GNUC__
#  pragma GCC diagnostic push
#  pragma GCC diagnostic ignored "-Wcast-function-type"
#endif

PyMethodDef raster_view_methods[] = {
    {"raster_view",
     (PyCFunction)py_raster_view,
     METH_VARARGS | METH_KEYWORDS,
     py_raster_view_doc},
    {nullptr, nullptr, 0, nullptr},
};

#ifdef __GNUC__
#  pragma GCC diagnostic pop
#endif

}  // namespace blender::agent
