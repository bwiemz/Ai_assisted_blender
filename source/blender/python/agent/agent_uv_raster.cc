/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup pyagent
 *
 * UV-space rasterizer: per-corner values drawn into an image through a UV map, the basis of
 * texture-space bakes made from mesh data (face shadow SDFs, masks). Texels are sampled at
 * their centres; texels no triangle covers can be filled from the nearest covered texel.
 */

#include <algorithm>
#include <cmath>

#include "BLI_array.hh"
#include "BLI_math_vector.hh"
#include "BLI_math_vector_types.hh"
#include "BLI_task.hh"
#include "BLI_vector.hh"
#include "BLI_virtual_array.hh"

#include "BKE_attribute.hh"
#include "BKE_mesh.hh"

#include "DNA_mesh_types.h"

#include "agent_distance.hh"
#include "agent_py_module.hh"
#include "agent_py_util.hh"
#include "agent_uv_raster.hh"

namespace blender::agent {

/* -------------------------------------------------------------------- */
/** \name Rasterizer
 * \{ */

/** At most 2^30 floats (4 GiB) in all channels. */
static constexpr int64_t MAX_FLOATS = int64_t(1) << 30;
static constexpr int MAX_CHANNELS = 64;
static constexpr uint8_t COVERED = 255;

static bool finite(const float2 &v)
{
  return std::isfinite(v.x) && std::isfinite(v.y);
}

/**
 * Twice the signed pixel area of a drawable triangle, or 0 for one to skip: a UV that is not
 * finite, or a sliver whose area is lost in float rounding of its edges (its barycentrics
 * would be noise).
 */
static float drawable_area(const float2 &a, const float2 &b, const float2 &c)
{
  if (!finite(a) || !finite(b) || !finite(c)) {
    return 0.0f;
  }
  const float area = (b.x - a.x) * (c.y - a.y) - (c.x - a.x) * (b.y - a.y);
  const float longest = std::max(
      {math::length_squared(b - a), math::length_squared(c - b), math::length_squared(a - c)});
  if (!std::isfinite(area) || std::abs(area) <= 1e-6f * longest || std::abs(area) < 1e-12f) {
    return 0.0f;
  }
  return area;
}

static int floor_clamped(const float v)
{
  return int(std::floor(std::clamp(v, -1e8f, 1e8f)));
}
static int ceil_clamped(const float v)
{
  return int(std::ceil(std::clamp(v, -1e8f, 1e8f)));
}

/* Rows are split into bands drawn in parallel; within a band, triangles are drawn in index order,
 * so where UVs overlap (and priorities tie) the last triangle wins, the same on every run. */
void rasterize_uv_tris(const Span<float2> uvs,
                       const Span<int3> tris,
                       const Span<int> tri_faces,
                       const Span<uint8_t> face_mask,
                       const Span<float> face_priority,
                       const int width,
                       const int height,
                       MutableSpan<int> r_tri,
                       MutableSpan<float3> r_weights)
{
  r_tri.fill(-1);
  const int band_height = 16;
  const int bands = (height + band_height - 1) / band_height;
  const float2 scale(width, height);

  Array<Vector<int>> band_tris(bands);
  for (const int t : tris.index_range()) {
    if (!face_mask.is_empty() && face_mask[tri_faces[t]] == 0) {
      continue;
    }
    if (drawable_area(uvs[tris[t][0]] * scale, uvs[tris[t][1]] * scale, uvs[tris[t][2]] * scale) ==
        0.0f)
    {
      continue;
    }
    const float y0 = uvs[tris[t][0]].y * height, y1 = uvs[tris[t][1]].y * height,
                y2 = uvs[tris[t][2]].y * height;
    /* Texel row y samples at y + 0.5. */
    const int row_min = std::max(0, ceil_clamped(std::min({y0, y1, y2}) - 0.5f));
    const int row_max = std::min(height - 1, floor_clamped(std::max({y0, y1, y2}) - 0.5f));
    if (row_min > row_max) {
      continue;
    }
    for (int band = row_min / band_height; band <= row_max / band_height; band++) {
      band_tris[band].append(t);
    }
  }

  threading::parallel_for(IndexRange(bands), 1, [&](const IndexRange range) {
    for (const int band : range) {
      const int band_begin = band * band_height;
      const int band_end = std::min(height, band_begin + band_height);
      for (const int t : band_tris[band]) {
        const int3 &tri = tris[t];
        const float2 a = uvs[tri[0]] * scale, b = uvs[tri[1]] * scale, c = uvs[tri[2]] * scale;
        const float area = drawable_area(a, b, c); /* Non-zero: binned triangles only. */
        const int x0 = std::max(0, ceil_clamped(std::min({a.x, b.x, c.x}) - 0.5f));
        const int x1 = std::min(width - 1, floor_clamped(std::max({a.x, b.x, c.x}) - 0.5f));
        const int y0 = std::max(band_begin, ceil_clamped(std::min({a.y, b.y, c.y}) - 0.5f));
        const int y1 = std::min(band_end - 1, floor_clamped(std::max({a.y, b.y, c.y}) - 0.5f));
        for (int y = y0; y <= y1; y++) {
          const float py = y + 0.5f;
          for (int x = x0; x <= x1; x++) {
            const float px = x + 0.5f;
            const float w0 = ((b.x - px) * (c.y - py) - (c.x - px) * (b.y - py)) / area;
            const float w1 = ((c.x - px) * (a.y - py) - (a.x - px) * (c.y - py)) / area;
            const float w2 = 1.0f - w0 - w1;
            /* Centres on a shared edge belong to both triangles: no gaps between them. Written
             * so that a NaN weight is rejected too. */
            if (!(w0 >= -1e-6f && w1 >= -1e-6f && w2 >= -1e-6f)) {
              continue;
            }
            const int64_t texel = int64_t(y) * width + x;
            if (!face_priority.is_empty() && r_tri[texel] >= 0 &&
                face_priority[tri_faces[t]] < face_priority[tri_faces[r_tri[texel]]])
            {
              continue;
            }
            r_tri[texel] = t;
            r_weights[texel] = float3(w0, w1, w2);
          }
        }
      }
    }
  });
}

void pad_texels(const Span<bool> covered,
                const int width,
                const int height,
                const int padding,
                const int channels,
                MutableSpan<float> image)
{
  const int64_t num = int64_t(width) * height;
  if (padding <= 0 || !std::any_of(covered.begin(), covered.end(), [](bool c) { return c; })) {
    return;
  }
  Array<float> dist_sq(num);
  Array<int> nearest(num);
  distance_transform_squared(covered, width, height, dist_sq, nearest);
  const float limit = float(padding) * float(padding);
  threading::parallel_for(IndexRange(num), 8192, [&](const IndexRange range) {
    for (const int64_t i : range) {
      if (covered[i] || dist_sq[i] > limit) {
        continue;
      }
      std::copy_n(&image[int64_t(nearest[i]) * channels], channels, &image[i * channels]);
    }
  });
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Python entry point
 * \{ */

PyDoc_STRVAR(
    /* Wrap. */
    py_uv_rasterize_doc,
    ".. function:: uv_rasterize(mesh, uv_map, values, channels, width, height, *, padding=2, "
    "face_mask=None, face_priority=None)\n"
    "\n"
    "   Draw per-corner values into an image through a UV map.\n"
    "\n"
    "   Each texel is sampled at its centre, ``((x + 0.5) / width, (y + 0.5) / height)``; its\n"
    "   value interpolates the corner values of the triangle covering it. Where UV triangles\n"
    "   overlap, the one whose face has the highest ``face_priority`` wins, then the one with "
    "the\n"
    "   highest index. Images are row-major, bottom row first.\n"
    "\n"
    "   :arg mesh: The mesh (its corner triangles and UVs are used).\n"
    "   :type mesh: :class:`bpy.types.Mesh`\n"
    "   :arg uv_map: Name of the UV map.\n"
    "   :arg values: float32 buffer of ``len(mesh.loops) * channels`` values, corner by corner.\n"
    "   :arg channels: Values per corner (1-64).\n"
    "   :arg width: Image width in pixels.\n"
    "   :arg height: Image height in pixels.\n"
    "   :arg padding: Uncovered texels up to this many pixels from a covered one take the values\n"
    "      of the nearest covered texel (exact Euclidean); 0 for none. Their coverage stays 0.\n"
    "   :arg face_mask: Optional uint8/bool buffer, one per face: faces at 0 are not drawn.\n"
    "   :arg face_priority: Optional float32 buffer of finite values, one per face: where UVs\n"
    "      overlap, the face with the highest value wins (none: all equal).\n"
    "   :return: (image, coverage): float32 bytes of ``width * height * channels`` values and\n"
    "      uint8 bytes of ``width * height`` (255 where a triangle covers the texel, else 0).\n"
    "   :rtype: tuple[bytes, bytes]\n");
static PyObject *py_uv_rasterize(PyObject * /*self*/, PyObject *args, PyObject *kw)
{
  PyObject *py_mesh = nullptr, *py_values = nullptr, *py_face_mask = Py_None,
           *py_face_priority = Py_None;
  const char *uv_map = nullptr;
  int channels = 0, width = 0, height = 0, padding = 2;
  static const char *kwlist[] = {"mesh",
                                 "uv_map",
                                 "values",
                                 "channels",
                                 "width",
                                 "height",
                                 "padding",
                                 "face_mask",
                                 "face_priority",
                                 nullptr};
  if (!PyArg_ParseTupleAndKeywords(args,
                                   kw,
                                   "OsOiii|$iOO:uv_rasterize",
                                   const_cast<char **>(kwlist),
                                   &py_mesh,
                                   &uv_map,
                                   &py_values,
                                   &channels,
                                   &width,
                                   &height,
                                   &padding,
                                   &py_face_mask,
                                   &py_face_priority))
  {
    return nullptr;
  }
  const Mesh *mesh = mesh_from_py(py_mesh, "mesh");
  if (mesh == nullptr) {
    return nullptr;
  }
  if (channels < 1 || channels > MAX_CHANNELS) {
    return value_error("channels must be between 1 and %d, not %d", MAX_CHANNELS, channels);
  }
  if (width < 1 || height < 1 || int64_t(width) * height > MAX_IMAGE_PIXELS) {
    return value_error(
        "width and height must be at least 1 and give at most %lld pixels, not %d x %d",
        (long long)MAX_IMAGE_PIXELS,
        width,
        height);
  }
  if (int64_t(width) * height * channels > MAX_FLOATS) {
    return value_error("%d x %d pixels x %d channels is more than %lld floats (4 GiB)",
                       width,
                       height,
                       channels,
                       (long long)MAX_FLOATS);
  }
  if (padding < 0) {
    return value_error("padding must not be negative, not %d", padding);
  }
  if (mesh->faces_num == 0) {
    return value_error("mesh '%s' has no faces", mesh->id.name + 2);
  }

  const bke::AttributeAccessor attributes = mesh->attributes();
  const VArray<float2> uv_varray = *attributes.lookup<float2>(uv_map, bke::AttrDomain::Corner);
  if (!uv_varray) {
    return value_error("mesh '%s' has no UV map named '%s'", mesh->id.name + 2, uv_map);
  }

  const int64_t expected = int64_t(mesh->corners_num) * channels;
  PyBuf values_buf;
  if (!values_buf.acquire(py_values, 'f', expected, "values")) {
    return nullptr;
  }
  if (values_buf.size() != expected) {
    return value_error("values: expected %lld floats (%d corners x %d channels), got %lld",
                       (long long)expected,
                       mesh->corners_num,
                       channels,
                       (long long)values_buf.size());
  }
  PyBuf mask_buf;
  Span<uint8_t> face_mask;
  if (py_face_mask != Py_None) {
    if (!mask_buf.acquire(py_face_mask, 'B', mesh->faces_num, "face_mask")) {
      return nullptr;
    }
    if (mask_buf.size() != mesh->faces_num) {
      return value_error("face_mask: expected %d values (one per face), got %lld",
                         mesh->faces_num,
                         (long long)mask_buf.size());
    }
    face_mask = mask_buf.span<uint8_t>();
  }
  PyBuf priority_buf;
  Span<float> face_priority;
  if (py_face_priority != Py_None) {
    if (!priority_buf.acquire(py_face_priority, 'f', mesh->faces_num, "face_priority")) {
      return nullptr;
    }
    if (priority_buf.size() != mesh->faces_num) {
      return value_error("face_priority: expected %d values (one per face), got %lld",
                         mesh->faces_num,
                         (long long)priority_buf.size());
    }
    face_priority = priority_buf.span<float>();
    if (!std::all_of(face_priority.begin(),
                     face_priority.end(),
                     [](const float p) { return std::isfinite(p); }))
    {
      return value_error("face_priority: values must be finite");
    }
  }

  const VArraySpan<float2> uvs(uv_varray);
  const Span<int3> tris = mesh->corner_tris();
  const Span<int> tri_faces = mesh->corner_tri_faces();
  const Span<float> values = values_buf.span<float>();
  const int64_t num = int64_t(width) * height;
  Array<float> pixels(num * channels, 0.0f);
  Array<uint8_t> coverage_mask(num, 0);
  Py_BEGIN_ALLOW_THREADS;
  Array<int> texel_tri(num);
  Array<float3> texel_weights(num);
  rasterize_uv_tris(
      uvs, tris, tri_faces, face_mask, face_priority, width, height, texel_tri, texel_weights);
  Array<bool> covered(num);
  threading::parallel_for(IndexRange(num), 4096, [&](const IndexRange range) {
    for (const int64_t i : range) {
      covered[i] = texel_tri[i] >= 0;
      if (!covered[i]) {
        continue;
      }
      const int3 &tri = tris[texel_tri[i]];
      const float3 &w = texel_weights[i];
      const float *va = &values[int64_t(tri[0]) * channels];
      const float *vb = &values[int64_t(tri[1]) * channels];
      const float *vc = &values[int64_t(tri[2]) * channels];
      float *out = &pixels[i * channels];
      for (int ch = 0; ch < channels; ch++) {
        out[ch] = w[0] * va[ch] + w[1] * vb[ch] + w[2] * vc[ch];
      }
      coverage_mask[i] = COVERED;
    }
  });
  pad_texels(covered, width, height, padding, channels, pixels);
  Py_END_ALLOW_THREADS;

  PyObject *image = bytes_from(pixels.as_span());
  PyObject *coverage = bytes_from(coverage_mask.as_span());
  if (image == nullptr || coverage == nullptr) {
    Py_XDECREF(image);
    Py_XDECREF(coverage);
    return nullptr;
  }
  return Py_BuildValue("(NN)", image, coverage);
}

PyDoc_STRVAR(
    /* Wrap. */
    py_uv_dilate_doc,
    ".. function:: uv_dilate(pixels, width, height, channels, padding)\n"
    "\n"
    "   Pad an image whose empty texels hold NaN: each texel with a NaN channel, within\n"
    "   ``padding`` pixels (exact Euclidean) of a texel without one, takes all the channels of\n"
    "   the nearest such texel. For compositing several bakes made with ``uncovered=nan`` and\n"
    "   padding them once. Texels farther out stay as they are. Images are row-major.\n"
    "\n"
    "   :arg pixels: float32 buffer of ``width * height * channels`` values.\n"
    "   :arg channels: Values per texel (1-64).\n"
    "   :arg padding: How far to fill, in pixels (0: nothing).\n"
    "   :return: The padded image, float32 bytes of the same size.\n"
    "   :rtype: bytes\n");
static PyObject *py_uv_dilate(PyObject * /*self*/, PyObject *args, PyObject *kw)
{
  PyObject *py_pixels = nullptr;
  int width = 0, height = 0, channels = 0, padding = 0;
  static const char *kwlist[] = {"pixels", "width", "height", "channels", "padding", nullptr};
  if (!PyArg_ParseTupleAndKeywords(args,
                                   kw,
                                   "Oiiii:uv_dilate",
                                   const_cast<char **>(kwlist),
                                   &py_pixels,
                                   &width,
                                   &height,
                                   &channels,
                                   &padding))
  {
    return nullptr;
  }
  if (channels < 1 || channels > MAX_CHANNELS) {
    return value_error("channels must be between 1 and %d, not %d", MAX_CHANNELS, channels);
  }
  if (width < 1 || height < 1 || int64_t(width) * height > MAX_IMAGE_PIXELS) {
    return value_error(
        "width and height must be at least 1 and give at most %lld pixels, not %d x %d",
        (long long)MAX_IMAGE_PIXELS,
        width,
        height);
  }
  if (int64_t(width) * height * channels > MAX_FLOATS) {
    return value_error("%d x %d pixels x %d channels is more than %lld floats (4 GiB)",
                       width,
                       height,
                       channels,
                       (long long)MAX_FLOATS);
  }
  if (padding < 0) {
    return value_error("padding must not be negative, not %d", padding);
  }
  const int64_t num = int64_t(width) * height;
  PyBuf pixels_buf;
  if (!pixels_buf.acquire(py_pixels, 'f', num * channels, "pixels")) {
    return nullptr;
  }
  if (pixels_buf.size() != num * channels) {
    return value_error("pixels: expected %lld floats (%d x %d x %d), got %lld",
                       (long long)(num * channels),
                       width,
                       height,
                       channels,
                       (long long)pixels_buf.size());
  }
  const Span<float> source = pixels_buf.span<float>();
  Array<float> pixels(source.size());
  Py_BEGIN_ALLOW_THREADS;
  pixels.as_mutable_span().copy_from(source);
  Array<bool> covered(num);
  threading::parallel_for(IndexRange(num), 4096, [&](const IndexRange range) {
    for (const int64_t i : range) {
      const float *texel = &pixels[i * channels];
      covered[i] = std::none_of(texel, texel + channels, [](float v) { return std::isnan(v); });
    }
  });
  pad_texels(covered, width, height, padding, channels, pixels);
  Py_END_ALLOW_THREADS;
  return bytes_from(pixels.as_span());
}

#ifdef __GNUC__
#  pragma GCC diagnostic push
#  pragma GCC diagnostic ignored "-Wcast-function-type"
#endif

PyMethodDef uv_raster_methods[] = {
    {"uv_rasterize",
     (PyCFunction)py_uv_rasterize,
     METH_VARARGS | METH_KEYWORDS,
     py_uv_rasterize_doc},
    {"uv_dilate", (PyCFunction)py_uv_dilate, METH_VARARGS | METH_KEYWORDS, py_uv_dilate_doc},
    {nullptr, nullptr, 0, nullptr},
};

#ifdef __GNUC__
#  pragma GCC diagnostic pop
#endif

/** \} */

}  // namespace blender::agent
