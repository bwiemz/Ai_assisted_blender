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
#include <atomic>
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

enum class ViewMode { Clay, Normal, Attribute, UVChecker, Islands, Depth, Buffers };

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
  if (mode == "BUFFERS") {
    return ViewMode::Buffers;
  }
  return std::nullopt;
}

/** Screen-space vertex: x, y in pixels (y up), z = NDC depth, w = clip w. */
struct ScreenVert {
  float x, y, z, inv_w;
  bool valid;
};

/**
 * Inside the near clipping plane (clip z >= -w, both for perspective and orthographic
 * projections) and in front of the camera. Geometry outside is clipped, never projected.
 */
static bool clip_inside(const float4 &clip)
{
  return clip.z + clip.w >= 0.0f && clip.w > 1e-6f;
}

static ScreenVert project(const float4 &clip, const int width, const int height)
{
  ScreenVert s;
  s.valid = clip_inside(clip);
  if (!s.valid) {
    return s;
  }
  const float inv_w = 1.0f / clip.w;
  s.x = (clip.x * inv_w * 0.5f + 0.5f) * width;
  s.y = (clip.y * inv_w * 0.5f + 0.5f) * height;
  s.z = clip.z * inv_w;
  s.inv_w = inv_w;
  return s;
}

/** Where the segment \a a -> \a b crosses the near plane, as a fraction from \a a. */
static float near_crossing(const float4 &a, const float4 &b)
{
  const float da = a.z + a.w, db = b.z + b.w;
  return da / (da - db);
}

/** Screen coordinates far outside any image are clamped before conversion to int. */
static int to_pixel_floor(const float v)
{
  return int(std::floor(std::clamp(v, -1e8f, 1e8f)));
}
static int to_pixel_ceil(const float v)
{
  return int(std::ceil(std::clamp(v, -1e8f, 1e8f)));
}

/**
 * What a triangle's corners weigh at a place of the picture, found from its corners in clip space
 * instead of from where they are in the picture. A ground's triangle reaches from behind the eye
 * to the horizon: cut off at the near plane its corners lie millions of pixels away, and weights
 * found from those are wrong by many pixels.
 */
struct ExactWeights {
  /** Per corner: how its weight changes across and up, and its weight in the middle. */
  double3 rows[3];
  /** Of each corner. */
  double3 z, w;

  ExactWeights() = default;
  ExactWeights(const float4 &a, const float4 &b, const float4 &c)
      : z(a.z, b.z, c.z), w(a.w, b.w, c.w)
  {
    const double3 corners[3] = {{a.x, a.y, a.w}, {b.x, b.y, b.w}, {c.x, c.y, c.w}};
    for (int k = 0; k < 3; k++) {
      rows[k] = math::cross(corners[(k + 1) % 3], corners[(k + 2) % 3]);
    }
  }

  /** At normalized device coordinates; also the depth there. False where there is no answer. */
  bool at(const double x, const double y, double3 &r_weights, double &r_depth) const
  {
    const double3 place(x, y, 1.0);
    double3 weights(
        math::dot(rows[0], place), math::dot(rows[1], place), math::dot(rows[2], place));
    const double sum = weights.x + weights.y + weights.z;
    if (sum == 0.0) {
      return false;
    }
    weights /= sum;
    r_weights = weights;
    r_depth = math::dot(weights, z) / math::dot(weights, w);
    return true;
  }
};

/** Part of a mesh triangle that crosses the near plane: a triangle of the clipped polygon. */
struct ClippedTri {
  ScreenVert v[3];
  ExactWeights exact;
  int tri;
};

/**
 * Triangles per chunk of the passes over every triangle. Chunks are merged in order, so their
 * results come out in triangle order however the threads run (the depth test keeps the first of
 * two triangles at exactly the same depth).
 */
static constexpr int64_t TRI_CHUNK = 8192;

/** Append the clipped parts of the triangles in \a range to \a result, in order. */
static void clip_triangle_range(const Span<float4> clip,
                                const Span<ScreenVert> sv,
                                const Span<int3> tris,
                                const Span<int> corner_verts,
                                const Span<bool> skip,
                                const IndexRange range,
                                const int width,
                                const int height,
                                Vector<ClippedTri> &result)
{
  for (const int t : range) {
    int v[3];
    int inside = 0;
    for (int k = 0; k < 3; k++) {
      v[k] = corner_verts[tris[t][k]];
      inside += sv[v[k]].valid;
    }
    if (inside == 0 || inside == 3) {
      continue;
    }
    /* Skipped points are marked invalid too; a triangle touching one is not drawn at all. */
    if (!skip.is_empty() && (skip[v[0]] || skip[v[1]] || skip[v[2]])) {
      continue;
    }
    /* Sutherland-Hodgman against the near plane: at most 4 vertices. */
    float4 poly_clip[4];
    int poly_num = 0;
    for (int k = 0; k < 3; k++) {
      const int next = (k + 1) % 3;
      const float4 &a = clip[v[k]], &b = clip[v[next]];
      const bool a_in = sv[v[k]].valid, b_in = sv[v[next]].valid;
      if (a_in) {
        poly_clip[poly_num++] = a;
      }
      if (a_in != b_in) {
        poly_clip[poly_num++] = math::interpolate(a, b, near_crossing(a, b));
      }
    }
    ScreenVert poly[4];
    bool ok = poly_num >= 3;
    for (int k = 0; k < poly_num && ok; k++) {
      /* On the plane itself: project even if rounding put it a hair outside. */
      const float4 &c = poly_clip[k];
      if (c.w <= 1e-6f) {
        ok = false;
        break;
      }
      const float inv_w = 1.0f / c.w;
      poly[k] = {(c.x * inv_w * 0.5f + 0.5f) * width,
                 (c.y * inv_w * 0.5f + 0.5f) * height,
                 c.z * inv_w,
                 inv_w,
                 true};
    }
    if (!ok) {
      continue;
    }
    const ExactWeights exact(clip[v[0]], clip[v[1]], clip[v[2]]);
    for (int k = 1; k + 1 < poly_num; k++) {
      result.append({{poly[0], poly[k], poly[k + 1]}, exact, t});
    }
  }
}

/** Clip the mesh triangles that cross the near plane (those fully inside are not listed). */
static Vector<ClippedTri> clip_triangles(const Span<float4> clip,
                                         const Span<ScreenVert> sv,
                                         const Span<int3> tris,
                                         const Span<int> corner_verts,
                                         const Span<bool> skip,
                                         const int width,
                                         const int height)
{
  const int64_t chunks = (tris.size() + TRI_CHUNK - 1) / TRI_CHUNK;
  Array<Vector<ClippedTri>> parts(chunks);
  threading::parallel_for(IndexRange(chunks), 1, [&](const IndexRange range) {
    for (const int64_t chunk : range) {
      clip_triangle_range(
          clip,
          sv,
          tris,
          corner_verts,
          skip,
          tris.index_range().slice(chunk * TRI_CHUNK,
                                   std::min(TRI_CHUNK, tris.size() - chunk * TRI_CHUNK)),
          width,
          height,
          parts[chunk]);
    }
  });
  Vector<ClippedTri> result;
  for (const Vector<ClippedTri> &part : parts) {
    result.extend(part);
  }
  return result;
}

/** What is drawn at each pixel. All but the depth may be empty: then they are not written. */
struct VisBuffer {
  int width, height;
  MutableSpan<float> depth;
  MutableSpan<int> tri;
  MutableSpan<float2> bary; /* Perspective-correct weights of corners 1 and 2. */
  MutableSpan<bool> back;   /* Triangle seen from behind (clockwise on screen). */
  MutableSpan<int> object;  /* \a object_id. */
  int object_id = 0;
};

/**
 * Narrow the pixels [\a x0, \a x1] of a row to those that can lie inside a triangle whose doubled
 * area is \a area, for a triangle's edge \a a -> \a b and the row's centre \a py. \a slack is how
 * far (in doubled area) a pixel may be outside and still count: it covers the rasterizer's
 * tolerance and its rounding, so no pixel that it would draw is left out.
 */
static void narrow_row(const ScreenVert &a,
                       const ScreenVert &b,
                       const float py,
                       const double area,
                       const double slack,
                       int &x0,
                       int &x1)
{
  /* Doubled area of (a, b, pixel) along the row, positive inside: `offset - px * slope`. */
  const double sign = area < 0.0 ? -1.0 : 1.0;
  const double ay = double(a.y) - py, by = double(b.y) - py;
  const double slope = sign * (by - ay);
  const double offset = sign * (a.x * by - b.x * ay);
  if (slope == 0.0) {
    return;
  }
  const double limit = (offset + slack) / slope - 0.5;
  if (slope > 0.0) {
    if (limit < double(x1) - 1.0) {
      x1 = std::max(x0 - 1, int(std::floor(std::max(limit, -1.0))) + 1);
    }
  }
  else if (limit > double(x0) + 1.0) {
    x0 = std::min(x1 + 1, int(std::ceil(std::min(limit, double(x1) + 2.0))) - 1);
  }
}

/**
 * Whether a small triangle lies between the pixels' centres, so that it draws none (most of a
 * dense mesh's do). \a xmin to \a ymax are its bounds.
 */
static bool between_pixels(const ScreenVert &a,
                           const ScreenVert &b,
                           const ScreenVert &c,
                           const float xmin,
                           const float xmax,
                           const float ymin,
                           const float ymax)
{
  if (xmax - xmin > 2.0f || ymax - ymin > 2.0f) {
    return false;
  }
  /* Farther from a centre than the rasterizer's tolerance reaches. */
  constexpr float margin = 0.01f;
  if (std::floor(xmax + margin - 0.5f) >= xmin - margin - 0.5f &&
      std::floor(ymax + margin - 0.5f) >= ymin - margin - 0.5f)
  {
    return false;
  }
  /* A sliver's weights are mostly rounding: leave those to the rasterizer. */
  const float area = (b.x - a.x) * (c.y - a.y) - (c.x - a.x) * (b.y - a.y);
  return std::abs(area) > 2e-3f;
}

static void rasterize(const Span<ScreenVert> sv,
                      const Span<int3> tris,
                      const Span<int> corner_verts,
                      const Span<ClippedTri> clipped,
                      VisBuffer &vb)
{
  const int band_height = 16;
  const int bands = (vb.height + band_height - 1) / band_height;

  /* Entries >= 0 are mesh triangles fully inside the near plane, entries < 0 are clipped parts
   * (`-1 - index` into \a clipped). */
  struct Entry {
    const ScreenVert *v[3];
    /** Of a clipped part, else null. */
    const ExactWeights *exact;
    int tri;
  };
  auto entry = [&](const int id) -> Entry {
    if (id >= 0) {
      return {{&sv[corner_verts[tris[id][0]]],
               &sv[corner_verts[tris[id][1]]],
               &sv[corner_verts[tris[id][2]]]},
              nullptr,
              id};
    }
    const ClippedTri &c = clipped[-1 - id];
    return {{&c.v[0], &c.v[1], &c.v[2]}, &c.exact, c.tri};
  };

  /* Bin triangles by the bands their screen bounding box touches, keeping their order in each
   * band: the mesh triangles in order, then the clipped parts. Item `u` is mesh triangle `u`, or
   * clipped part `u - tris.size()`. Each chunk of items counts its entries per band, the counts
   * give each chunk its place in every band, and each chunk then writes its entries there. */
  const int64_t items = tris.size() + clipped.size();
  const auto id_of = [&](const int64_t u) {
    return u < tris.size() ? int(u) : -1 - int(u - tris.size());
  };
  /** The bands item \a id touches; false when it is not drawn. */
  const auto band_span = [&](const int id, int &r_b0, int &r_b1) {
    const Entry e = entry(id);
    const ScreenVert &a = *e.v[0], &b = *e.v[1], &c = *e.v[2];
    if (!a.valid || !b.valid || !c.valid) {
      return false;
    }
    const float ymin = std::min({a.y, b.y, c.y}), ymax = std::max({a.y, b.y, c.y});
    const float xmin = std::min({a.x, b.x, c.x}), xmax = std::max({a.x, b.x, c.x});
    if (ymax < 0.0f || ymin >= vb.height || xmax < 0.0f || xmin >= vb.width) {
      return false;
    }
    if (between_pixels(a, b, c, xmin, xmax, ymin, ymax)) {
      return false;
    }
    r_b0 = std::max(0, to_pixel_floor(ymin) / band_height);
    r_b1 = std::min(bands - 1, to_pixel_floor(ymax) / band_height);
    return true;
  };
  const int64_t chunks = (items + TRI_CHUNK - 1) / TRI_CHUNK;
  const auto chunk_range = [&](const int64_t chunk) {
    return IndexRange(chunk * TRI_CHUNK, std::min(TRI_CHUNK, items - chunk * TRI_CHUNK));
  };
  /* The first and last band of each item, found once: `[1, 0]` for none. */
  Array<int2> spans(items, NoInitialization());
  /* Per chunk and band: the count, then where the chunk's entries in the band start. */
  Array<int64_t> starts(chunks * bands, 0);
  threading::parallel_for(IndexRange(chunks), 1, [&](const IndexRange range) {
    for (const int64_t chunk : range) {
      MutableSpan<int64_t> counts = starts.as_mutable_span().slice(chunk * bands, bands);
      for (const int64_t u : chunk_range(chunk)) {
        int b0, b1;
        if (!band_span(id_of(u), b0, b1)) {
          b0 = 1;
          b1 = 0;
        }
        spans[u] = {b0, b1};
        for (int band = b0; band <= b1; band++) {
          counts[band]++;
        }
      }
    }
  });
  Array<int64_t> band_begin(bands + 1);
  int64_t total = 0;
  for (const int band : IndexRange(bands)) {
    band_begin[band] = total;
    for (const int64_t chunk : IndexRange(chunks)) {
      const int64_t count = starts[chunk * bands + band];
      starts[chunk * bands + band] = total;
      total += count;
    }
  }
  band_begin[bands] = total;
  Array<int> band_tris(total);
  threading::parallel_for(IndexRange(chunks), 1, [&](const IndexRange range) {
    for (const int64_t chunk : range) {
      MutableSpan<int64_t> next = starts.as_mutable_span().slice(chunk * bands, bands);
      for (const int64_t u : chunk_range(chunk)) {
        for (int band = spans[u][0]; band <= spans[u][1]; band++) {
          band_tris[next[band]++] = id_of(u);
        }
      }
    }
  });

  threading::parallel_for(IndexRange(bands), 1, [&](const IndexRange range) {
    for (const int band : range) {
      const int y_begin = band * band_height;
      const int y_end = std::min(vb.height, y_begin + band_height);
      for (const int id :
           band_tris.as_span().slice(band_begin[band], band_begin[band + 1] - band_begin[band]))
      {
        const Entry e = entry(id);
        const ScreenVert &a = *e.v[0], &b = *e.v[1], &c = *e.v[2];
        /* In double: a corner may be far outside the picture, and close to the eye. */
        const double3 xs(a.x, b.x, c.x), ys(a.y, b.y, c.y);
        const double area = (xs[1] - xs[0]) * (ys[2] - ys[0]) - (xs[2] - xs[0]) * (ys[1] - ys[0]);
        if (std::abs(area) < 1e-12) {
          continue;
        }
        const bool back = area < 0.0;
        const int x0 = std::max(0, to_pixel_floor(std::min({a.x, b.x, c.x})));
        const int x1 = std::min(vb.width - 1, to_pixel_ceil(std::max({a.x, b.x, c.x})));
        const int y0 = std::max(y_begin, to_pixel_floor(std::min({a.y, b.y, c.y})));
        const int y1 = std::min(y_end - 1, to_pixel_ceil(std::max({a.y, b.y, c.y})));
        const bool narrow = x1 - x0 >= 8;
        double slack = 0.0;
        if (narrow) {
          const double reach_x = double(std::max({a.x, b.x, c.x, float(x1 + 1)})) -
                                 std::min({a.x, b.x, c.x, float(x0)});
          const double reach_y = double(std::max({a.y, b.y, c.y, float(y1 + 1)})) -
                                 std::min({a.y, b.y, c.y, float(y0)});
          slack = 4e-6 * (std::abs(area) + reach_x * reach_y);
        }
        for (int y = y0; y <= y1; y++) {
          const float py = y + 0.5f;
          int row_x0 = x0, row_x1 = x1;
          if (narrow) {
            narrow_row(b, c, py, area, slack, row_x0, row_x1);
            narrow_row(c, a, py, area, slack, row_x0, row_x1);
            narrow_row(a, b, py, area, slack, row_x0, row_x1);
          }
          for (int x = row_x0; x <= row_x1; x++) {
            const double px = x + 0.5;
            /* Screen-space barycentrics. */
            const double w0 = ((xs[1] - px) * (ys[2] - py) - (xs[2] - px) * (ys[1] - py)) / area;
            const double w1 = ((xs[2] - px) * (ys[0] - py) - (xs[0] - px) * (ys[2] - py)) / area;
            const double w2 = 1.0 - w0 - w1;
            if (w0 < -1e-6 || w1 < -1e-6 || w2 < -1e-6) {
              continue;
            }
            double3 weights(0.0);
            double depth = 0.0;
            if (e.exact) {
              if (!e.exact->at(
                      px / vb.width * 2.0 - 1.0, py / vb.height * 2.0 - 1.0, weights, depth))
              {
                continue;
              }
            }
            else {
              depth = w0 * a.z + w1 * b.z + w2 * c.z; /* NDC z is screen-linear. */
            }
            const float z = float(depth);
            const int64_t i = int64_t(y) * vb.width + x;
            if (z >= vb.depth[i] || z < -1.0f || z > 1.0f) {
              continue;
            }
            if (!e.exact) {
              /* Perspective-correct. */
              weights = double3(w0 * a.inv_w, w1 * b.inv_w, w2 * c.inv_w);
              weights /= weights.x + weights.y + weights.z;
            }
            vb.depth[i] = z;
            if (!vb.tri.is_empty()) {
              vb.tri[i] = e.tri;
            }
            if (!vb.bary.is_empty()) {
              vb.bary[i] = float2(float(weights.y), float(weights.z));
            }
            if (!vb.back.is_empty()) {
              vb.back[i] = back;
            }
            if (!vb.object.is_empty()) {
              vb.object[i] = vb.object_id;
            }
          }
        }
      }
    }
  });
}

static float3 ramp(float t)
{
  /* Blue, cyan, green, yellow, red. */
  static const float3 stops[5] = {{0.05f, 0.15f, 0.9f},
                                  {0.0f, 0.8f, 0.9f},
                                  {0.1f, 0.85f, 0.2f},
                                  {0.95f, 0.9f, 0.1f},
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

/**
 * Clip the screen segment \a a -> \a b to the rectangle [lo, hi] (Liang-Barsky).
 * \return false when nothing is left; otherwise \a r_t0 and \a r_t1 bound the visible part.
 */
static bool clip_segment_2d(
    const float2 a, const float2 b, const float2 lo, const float2 hi, float &r_t0, float &r_t1)
{
  r_t0 = 0.0f;
  r_t1 = 1.0f;
  const float2 d = b - a;
  const float p[4] = {-d.x, d.x, -d.y, d.y};
  const float q[4] = {a.x - lo.x, hi.x - a.x, a.y - lo.y, hi.y - a.y};
  for (int k = 0; k < 4; k++) {
    if (p[k] == 0.0f) {
      if (q[k] < 0.0f) {
        return false;
      }
      continue;
    }
    const float t = q[k] / p[k];
    if (p[k] < 0.0f) {
      r_t0 = std::max(r_t0, t);
    }
    else {
      r_t1 = std::min(r_t1, t);
    }
  }
  return r_t0 <= r_t1;
}

/** Draw the mesh's edges over \a pixels with a depth test against \a vb. */
static void draw_wire(const Span<float4> clip,
                      const Span<ScreenVert> sv,
                      const Span<int2> edges,
                      const Span<bool> skip,
                      const VisBuffer &vb,
                      const float4 &color,
                      MutableSpan<uchar> pixels)
{
  constexpr float depth_bias = 2e-4f;
  /* The alpha of \a color is the line's opacity over what is already drawn. */
  const float opacity = std::clamp(color.w, 0.0f, 1.0f);
  const float3 rgb(color.x, color.y, color.z);
  for (const int2 edge : edges) {
    if (!skip.is_empty() && (skip[edge[0]] || skip[edge[1]])) {
      continue;
    }
    ScreenVert a = sv[edge[0]];
    ScreenVert b = sv[edge[1]];
    if (!a.valid && !b.valid) {
      continue;
    }
    if (!a.valid || !b.valid) {
      /* Replace the endpoint behind the near plane by the crossing point. */
      const float4 &ca = clip[edge[0]], &cb = clip[edge[1]];
      const float4 cross = math::interpolate(ca, cb, near_crossing(ca, cb));
      if (cross.w <= 1e-6f) {
        continue;
      }
      const float inv_w = 1.0f / cross.w;
      const ScreenVert s = {(cross.x * inv_w * 0.5f + 0.5f) * vb.width,
                            (cross.y * inv_w * 0.5f + 0.5f) * vb.height,
                            cross.z * inv_w,
                            inv_w,
                            true};
      (a.valid ? b : a) = s;
    }
    float t0, t1;
    if (!clip_segment_2d(float2(a.x, a.y),
                         float2(b.x, b.y),
                         float2(-1.0f),
                         float2(vb.width + 1.0f, vb.height + 1.0f),
                         t0,
                         t1))
    {
      continue;
    }
    const ScreenVert s0 = {math::interpolate(a.x, b.x, t0),
                           math::interpolate(a.y, b.y, t0),
                           math::interpolate(a.z, b.z, t0),
                           0.0f,
                           true};
    const ScreenVert s1 = {math::interpolate(a.x, b.x, t1),
                           math::interpolate(a.y, b.y, t1),
                           math::interpolate(a.z, b.z, t1),
                           0.0f,
                           true};
    const float dx = s1.x - s0.x, dy = s1.y - s0.y;
    const int steps = std::max(1, int(std::ceil(std::max(std::abs(dx), std::abs(dy)))));
    for (int s = 0; s <= steps; s++) {
      const float f = float(s) / steps;
      const int x = int(std::floor(s0.x + dx * f));
      const int y = int(std::floor(s0.y + dy * f));
      if (x < 0 || y < 0 || x >= vb.width || y >= vb.height) {
        continue;
      }
      const float z = s0.z + (s1.z - s0.z) * f;
      const int64_t i = int64_t(y) * vb.width + x;
      /* The surface's depth at the pixel centre can be nearer than the line's own by up to the
       * depth change across a pixel, far more than the bias where a surface is seen at a slant:
       * a line is drawn when it is no farther than the surface here or at a neighbour. Empty
       * neighbours (infinitely far) do not count, or lines hidden just inside a silhouette
       * would show along its edge. */
      float surface = vb.depth[i];
      const auto widen = [&](const int64_t n) {
        if (std::isfinite(vb.depth[n])) {
          surface = std::max(surface, vb.depth[n]);
        }
      };
      if (x > 0) {
        widen(i - 1);
      }
      if (x + 1 < vb.width) {
        widen(i + 1);
      }
      if (y > 0) {
        widen(i - vb.width);
      }
      if (y + 1 < vb.height) {
        widen(i + vb.width);
      }
      if (z <= surface + depth_bias) {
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
    "background=(0.18, 0.18, 0.18, 1), color_buffer=None, depth_buffer=None, id_seed=0, "
    "tri_buffer=None, bary_buffer=None, object_buffer=None, skip_attribute=None, "
    "positions=None)\n"
    "\n"
    "   Rasterize a diagnostic view of a mesh on the CPU.\n"
    "\n"
    "   :arg matrix: Object to clip space (projection @ view @ object), 16 floats row-major or "
    "a 4x4 matrix.\n"
    "   :arg mode: 'CLAY', 'NORMAL' (object normal * 0.5 + 0.5), 'ATTRIBUTE' (float on a "
    "blue-to-red ramp between its min and max, colours as stored), 'UV_CHECKER', 'ISLANDS', "
    "'DEPTH', or 'BUFFERS' (no picture: only fills the depth, triangle, weight and object "
    "buffers given, faster).\n"
    "   :arg view_matrix: Object to view space, for lighting (defaults to ``matrix``).\n"
    "   :arg wire_color: Line colour; alpha is the line's opacity over the shaded surface.\n"
    "   :arg id_seed: Mixed into the ISLANDS colours; give each object of a composite a different "
    "seed so their islands differ in colour.\n"
    "   :arg color_buffer: Optional writable RGBA8 buffer (width*height*4) to draw into instead "
    "of a new image; pixels this mesh does not cover are left as they are.\n"
    "   :arg depth_buffer: Optional writable float32 buffer (width*height) shared between calls "
    "so several meshes composite with correct occlusion; initialise it to +inf.\n"
    "   :arg tri_buffer: Optional writable int32 buffer (width*height): the ``loop_triangles`` "
    "index drawn at each pixel. Like the other buffers it is written only where this mesh is "
    "drawn (passes the depth test), so initialise it to -1.\n"
    "   :arg bary_buffer: Optional writable float32 buffer (width*height*2): the "
    "perspective-correct weights of the drawn triangle's 2nd and 3rd corners (the 1st is 1 - "
    "both).\n"
    "   :arg object_buffer: Optional writable int32 buffer (width*height): ``id_seed`` where this "
    "mesh is drawn; initialise it to -1.\n"
    "   :arg skip_attribute: A boolean point attribute: triangles and edges touching a point "
    "where it is true are not drawn (an outline shell, say). A mesh without it draws "
    "everything.\n"
    "   :arg positions: Optional float32 buffer, 3 per vertex: draw the mesh with its vertices "
    "there, as wind or a simulation moves them, without changing it. Normals stay the mesh's "
    "own.\n"
    "   :return: RGBA8 pixels, rows bottom first, or None when ``color_buffer`` is given or "
    "with 'BUFFERS'.\n"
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
  PyObject *py_tri_buffer = Py_None, *py_bary_buffer = Py_None, *py_object_buffer = Py_None;
  const char *skip_attribute = nullptr;
  PyObject *py_positions = Py_None;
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
                                 "tri_buffer",
                                 "bary_buffer",
                                 "object_buffer",
                                 "skip_attribute",
                                 "positions",
                                 nullptr};
  if (!PyArg_ParseTupleAndKeywords(args,
                                   kw,
                                   "OOiis|$OzzpOOOOiOOOzO:raster_view",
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
                                   &id_seed,
                                   &py_tri_buffer,
                                   &py_bary_buffer,
                                   &py_object_buffer,
                                   &skip_attribute,
                                   &py_positions))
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
        "unknown mode '%s' (CLAY, NORMAL, ATTRIBUTE, UV_CHECKER, ISLANDS, DEPTH, "
        "BUFFERS)",
        mode_str);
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
      const VArray<ColorGeometry4f> varray = *attributes.lookup<ColorGeometry4f>(
          attribute, bke::AttrDomain::Corner);
      if (!varray) {
        return value_error("attribute '%s' cannot be read per face corner", attribute);
      }
      attr_color.emplace(varray);
    }
    else {
      /* Types without a conversion to float (e.g. matrices) give no array. */
      const VArray<float> varray = *attributes.lookup<float>(attribute, bke::AttrDomain::Corner);
      if (!varray) {
        return value_error(
            "attribute '%s' cannot be shown: it is neither a colour nor convertible to a float",
            attribute);
      }
      attr_float.emplace(varray);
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

  /* Points not to draw (an outline shell, say): a mesh without the attribute skips nothing. */
  std::optional<VArraySpan<bool>> skip_span;
  if (skip_attribute != nullptr && attributes.contains(skip_attribute)) {
    const VArray<bool> skip_varray = *attributes.lookup<bool>(skip_attribute,
                                                              bke::AttrDomain::Point);
    if (!skip_varray) {
      return value_error("attribute '%s' cannot be read as a boolean per point", skip_attribute);
    }
    skip_span.emplace(skip_varray);
  }
  const Span<bool> skip_points = skip_span ? Span<bool>(*skip_span) : Span<bool>();

  const int64_t num_pixels = int64_t(width) * height;
  PyBuf color_buf, depth_buf;
  const bool use_picture = *mode != ViewMode::Buffers;
  const bool use_color_buffer = py_color_buffer != Py_None;
  if (!use_picture && (use_color_buffer || wire)) {
    return value_error("mode 'BUFFERS' draws no picture: leave out color_buffer and wire");
  }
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
  PyBuf tri_buf, bary_buf, object_buf;
  if (py_tri_buffer != Py_None &&
      !tri_buf.acquire(py_tri_buffer, 'i', num_pixels, "tri_buffer", true))
  {
    return nullptr;
  }
  if (py_bary_buffer != Py_None &&
      !bary_buf.acquire(py_bary_buffer, 'f', num_pixels * 2, "bary_buffer", true))
  {
    return nullptr;
  }
  if (py_object_buffer != Py_None &&
      !object_buf.acquire(py_object_buffer, 'i', num_pixels, "object_buffer", true))
  {
    return nullptr;
  }
  PyBuf positions_buf;
  if (py_positions != Py_None &&
      !positions_buf.acquire(py_positions, 'f', int64_t(mesh->verts_num) * 3, "positions"))
  {
    return nullptr;
  }
  Array<uchar> own_pixels(use_picture && !use_color_buffer ? num_pixels * 4 : 0);
  MutableSpan<uchar> pixels = use_color_buffer ? color_buf.mutable_span<uchar>() :
                                                 own_pixels.as_mutable_span();

  Py_BEGIN_ALLOW_THREADS;
  {
    const Span<float3> positions = py_positions == Py_None ?
                                       mesh->vert_positions() :
                                       positions_buf.span<float>()
                                           .take_front(int64_t(mesh->verts_num) * 3)
                                           .cast<float3>();
    const Span<int> corner_verts = mesh->corner_verts();
    const Span<int3> tris = mesh->corner_tris();
    /* Only asked for when they are drawn with: a new mesh has to compute them. */
    const Span<float3> corner_normals = mesh->faces_num && use_picture &&
                                                *mode != ViewMode::Depth ?
                                            mesh->corner_normals() :
                                            Span<float3>();

    Array<float4> clip(positions.size());
    Array<ScreenVert> sv(positions.size());
    std::atomic<bool> any_behind = false;
    threading::parallel_for(positions.index_range(), 4096, [&](const IndexRange range) {
      bool behind = false;
      for (const int v : range) {
        clip[v] = matrix * float4(positions[v], 1.0f);
        sv[v] = project(clip[v], width, height);
        behind |= !sv[v].valid;
        if (!skip_points.is_empty() && skip_points[v]) {
          sv[v].valid = false;
        }
      }
      if (behind) {
        any_behind.store(true, std::memory_order_relaxed);
      }
    });
    /* Most meshes lie wholly in front of the near plane: nothing of them needs clipping. */
    const Vector<ClippedTri> clipped = any_behind ? clip_triangles(clip,
                                                                   sv,
                                                                   tris,
                                                                   corner_verts,
                                                                   skip_points,
                                                                   width,
                                                                   height) :
                                                    Vector<ClippedTri>();

    /* Without a picture this draws straight into the buffers given: a pixel of theirs is only
     * written where this mesh passes the depth test, like the ones copied to them below. */
    Array<float> own_depth(use_picture || depth_buf.size() == 0 ? num_pixels : 0,
                           std::numeric_limits<float>::infinity());
    Array<int> own_tri(use_picture ? num_pixels : 0, -1);
    Array<float2> own_bary(use_picture ? num_pixels : 0);
    Array<bool> own_back(use_picture ? num_pixels : 0, false);
    VisBuffer vb{width, height, own_depth, own_tri, own_bary, own_back, {}, id_seed};
    if (use_picture) {
      if (depth_buf.size() > 0) {
        vb.depth.copy_from(depth_buf.span<float>().take_front(num_pixels));
      }
    }
    else {
      if (depth_buf.size() > 0) {
        vb.depth = depth_buf.mutable_span<float>().take_front(num_pixels);
      }
      if (tri_buf.size() > 0) {
        vb.tri = tri_buf.mutable_span<int>().take_front(num_pixels);
      }
      if (bary_buf.size() > 0) {
        vb.bary = bary_buf.mutable_span<float>().take_front(num_pixels * 2).cast<float2>();
      }
      if (object_buf.size() > 0) {
        vb.object = object_buf.mutable_span<int>().take_front(num_pixels);
      }
    }
    rasterize(sv, tris, corner_verts, clipped, vb);
    if (use_picture && depth_buf.size() > 0) {
      depth_buf.mutable_span<float>().take_front(num_pixels).copy_from(vb.depth);
    }
    /* The visibility buffer: written where this mesh is drawn, as the colour is. */
    if (use_picture && (tri_buf.size() > 0 || bary_buf.size() > 0 || object_buf.size() > 0)) {
      MutableSpan<int> tri_out = tri_buf.size() > 0 ? tri_buf.mutable_span<int>() :
                                                      MutableSpan<int>();
      MutableSpan<float> bary_out = bary_buf.size() > 0 ? bary_buf.mutable_span<float>() :
                                                          MutableSpan<float>();
      MutableSpan<int> object_out = object_buf.size() > 0 ? object_buf.mutable_span<int>() :
                                                            MutableSpan<int>();
      threading::parallel_for(IndexRange(num_pixels), 8192, [&](const IndexRange range) {
        for (const int64_t i : range) {
          const int t = vb.tri[i];
          if (t < 0) {
            continue;
          }
          if (!tri_out.is_empty()) {
            tri_out[i] = t;
          }
          if (!bary_out.is_empty()) {
            bary_out[i * 2] = vb.bary[i].x;
            bary_out[i * 2 + 1] = vb.bary[i].y;
          }
          if (!object_out.is_empty()) {
            object_out[i] = id_seed;
          }
        }
      });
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

    const float3x3 normal_matrix = math::transpose(math::invert(float3x3(view_matrix)));
    const float3 light = math::normalize(float3(-0.4f, 0.6f, 0.7f));

    const IndexRange shaded(use_picture ? num_pixels : 0);
    threading::parallel_for(shaded, 8192, [&](const IndexRange range) {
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
        if (*mode == ViewMode::Depth) {
          const float range_size = depth_max - depth_min;
          const float d = range_size > 1e-12f ? (vb.depth[i] - depth_min) / range_size : 0.0f;
          out[0] = out[1] = out[2] = to_byte(1.0f - d);
          out[3] = 255;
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
          case ViewMode::Depth:
          case ViewMode::Buffers:
            BLI_assert_unreachable(); /* Drawn above, or not at all. */
            break;
        }
        out[0] = to_byte(color.x);
        out[1] = to_byte(color.y);
        out[2] = to_byte(color.z);
        out[3] = 255;
      }
    });

    if (wire) {
      draw_wire(clip, sv, mesh->edges(), skip_points, vb, wire_color, pixels);
    }
  }
  Py_END_ALLOW_THREADS;

  if (use_color_buffer || !use_picture) {
    Py_RETURN_NONE;
  }
  return bytes_from(own_pixels.as_span());
}

#ifdef __GNUC__
#  pragma GCC diagnostic push
#  pragma GCC diagnostic ignored "-Wcast-function-type"
#endif

PyMethodDef raster_view_methods[] = {
    {"raster_view", (PyCFunction)py_raster_view, METH_VARARGS | METH_KEYWORDS, py_raster_view_doc},
    {nullptr, nullptr, 0, nullptr},
};

#ifdef __GNUC__
#  pragma GCC diagnostic pop
#endif

}  // namespace blender::agent
