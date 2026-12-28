/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup pyagent
 *
 * Tiling 2D texture kernels for `agent.texgraph`: periodic noise, a tile sampler, flood fill,
 * slope blur and a distance transform. Every image is a row-major float32 buffer, `height` rows
 * of `width` pixels (of `channels` values each where noted), and every kernel treats its edges
 * as wrapping: what leaves the right edge comes back on the left, so the results tile.
 */

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>

#include "BLI_array.hh"
#include "BLI_math_constants.hh"
#include "BLI_math_vector.hh"
#include "BLI_math_vector_types.hh"
#include "BLI_task.hh"
#include "BLI_vector.hh"

#include "agent_py_module.hh"
#include "agent_py_util.hh"

namespace blender::agent {

/* -------------------------------------------------------------------- */
/** \name Shared helpers
 * \{ */

static constexpr int MAX_SIDE = 16384;
/** 8192 x 8192: a float32 image of this size is 256 MiB. */
static constexpr int64_t MAX_PIXELS = int64_t(1) << 26;

static bool check_size(const int width, const int height)
{
  if (width < 1 || height < 1 || width > MAX_SIDE || height > MAX_SIDE) {
    value_error("width and height must be 1 to %d, got %d x %d", MAX_SIDE, width, height);
    return false;
  }
  if (int64_t(width) * height > MAX_PIXELS) {
    value_error("%d x %d is more than %lld pixels", width, height, (long long)MAX_PIXELS);
    return false;
  }
  return true;
}

/** Acquire a float32 buffer of exactly `pixels * channels` values. */
static bool acquire_image(
    PyBuf &buf, PyObject *obj, const int64_t pixels, const int channels, const char *arg_name)
{
  if (!buf.acquire(obj, 'f', -1, arg_name)) {
    return false;
  }
  if (buf.size() != pixels * channels) {
    value_error("%s: expected %lld float32 values (width x height%s), got %lld",
                arg_name,
                (long long)(pixels * channels),
                channels == 1 ? "" : " x channels",
                (long long)buf.size());
    return false;
  }
  return true;
}

/** Index of \a value among \a names, or -1 with `ValueError` set. */
static int parse_choice(const char *value, const char *arg_name, const Span<const char *> names)
{
  for (const int i : names.index_range()) {
    if (std::strcmp(value, names[i]) == 0) {
      return i;
    }
  }
  std::string list;
  for (const char *name : names) {
    list += list.empty() ? "" : ", ";
    list += name;
  }
  value_error("%s: unknown value '%s' (expected one of %s)", arg_name, value, list.c_str());
  return -1;
}

static bool finite_in(const double value, const double lo, const double hi, const char *arg_name)
{
  if (!std::isfinite(value) || value < lo || value > hi) {
    value_error("%s must be %g to %g, got %g", arg_name, lo, hi, value);
    return false;
  }
  return true;
}

/** Read an optional 2-sequence of numbers (None keeps \a r_value). */
static bool float2_arg(PyObject *value, const char *arg_name, double r_value[2])
{
  if (value == nullptr || value == Py_None) {
    return true;
  }
  PyObject *seq = PySequence_Fast(value, arg_name);
  if (seq == nullptr) {
    return false;
  }
  bool ok = PySequence_Fast_GET_SIZE(seq) == 2;
  for (int i = 0; ok && i < 2; i++) {
    r_value[i] = PyFloat_AsDouble(PySequence_Fast_GET_ITEM(seq, i));
    ok = !(r_value[i] == -1.0 && PyErr_Occurred()) && std::isfinite(r_value[i]);
  }
  Py_DECREF(seq);
  if (!ok) {
    if (!PyErr_Occurred()) {
      value_error("%s: expected 2 finite numbers", arg_name);
    }
    return false;
  }
  return true;
}

/** \a i wrapped into [0, n). */
static inline int wrap(const int i, const int n)
{
  const int r = i % n;
  return r < 0 ? r + n : r;
}

static inline uint32_t mix32(uint32_t h)
{
  h ^= h >> 16;
  h *= 0x7feb352du;
  h ^= h >> 15;
  h *= 0x846ca68bu;
  h ^= h >> 16;
  return h;
}

static inline uint32_t hash3(const uint32_t x, const uint32_t y, const uint32_t z)
{
  return mix32(x + 0x9e3779b9u + mix32(y + 0x85ebca6bu + mix32(z + 0xc2b2ae35u)));
}

/** A hash as a float in [0, 1). */
static inline float unit(const uint32_t h)
{
  return float(h >> 8) * (1.0f / 16777216.0f);
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Periodic noise
 * \{ */

enum NoiseKind { PERLIN, CELLS_F1, CELLS_F2, CELLS_F2F1, CELL_ID };
static constexpr std::array<const char *, 5> NOISE_KINDS = {
    "PERLIN", "CELLS_F1", "CELLS_F2", "CELLS_F2F1", "CELL_ID"};

/* 16 unit gradient directions. */
static float GRADIENTS[16][2];
static void init_gradients()
{
  static bool done = false;
  if (!done) {
    for (int i = 0; i < 16; i++) {
      const double angle = 2.0 * M_PI * (i + 0.5) / 16.0;
      GRADIENTS[i][0] = float(std::cos(angle));
      GRADIENTS[i][1] = float(std::sin(angle));
    }
    done = true;
  }
}

static inline float fade(const float t)
{
  return t * t * t * (t * (t * 6.0f - 15.0f) + 10.0f);
}

/** Gradient noise with a lattice of \a period cells (u, v in [0, period)), mapped to [0, 1]. */
static float perlin(const double u, const double v, const int period, const uint32_t seed)
{
  const int iu = int(std::floor(u)), iv = int(std::floor(v));
  const float tu = float(u - iu), tv = float(v - iv);
  auto corner = [&](const int di, const int dj) {
    const uint32_t h = hash3(
        uint32_t(wrap(iu + di, period)), uint32_t(wrap(iv + dj, period)), seed);
    const float *g = GRADIENTS[h & 15];
    return g[0] * (tu - float(di)) + g[1] * (tv - float(dj));
  };
  const float su = fade(tu), sv = fade(tv);
  const float a = corner(0, 0) + su * (corner(1, 0) - corner(0, 0));
  const float b = corner(0, 1) + su * (corner(1, 1) - corner(0, 1));
  /* Unit gradients bound 2D gradient noise to +-sqrt(1/2). */
  return 0.5f + float(M_SQRT1_2) * (a + sv * (b - a));
}

/** Cellular (Worley) noise: distances in cell widths to the nearest and second-nearest feature
 * points, one per cell of a lattice that wraps every \a period cells. */
static float cells(
    const double u, const double v, const int period, const uint32_t seed, const NoiseKind kind)
{
  const int iu = int(std::floor(u)), iv = int(std::floor(v));
  const float fu = float(u - iu), fv = float(v - iv);
  float f1 = std::numeric_limits<float>::max(), f2 = f1;
  uint32_t nearest = 0;
  /* A 5x5 neighbourhood: feature points may sit anywhere in their cell, so the second-nearest
   * can be two cells away. */
  for (int dj = -2; dj <= 2; dj++) {
    for (int di = -2; di <= 2; di++) {
      const uint32_t ci = uint32_t(wrap(iu + di, period)), cj = uint32_t(wrap(iv + dj, period));
      const uint32_t h = hash3(ci, cj, seed);
      const float px = float(di) + unit(h) - fu;
      const float py = float(dj) + unit(mix32(h ^ 0x68e31da4u)) - fv;
      const float d = std::sqrt(px * px + py * py);
      if (d < f1) {
        f2 = f1;
        f1 = d;
        nearest = h;
      }
      else if (d < f2) {
        f2 = d;
      }
    }
  }
  switch (kind) {
    case CELLS_F1:
      return f1;
    case CELLS_F2:
      return f2;
    case CELLS_F2F1:
      return f2 - f1;
    case CELL_ID:
      return unit(mix32(nearest ^ 0xb5297a4du));
    case PERLIN:
      break;
  }
  return 0.0f;
}

PyDoc_STRVAR(
    /* Wrap. */
    py_tex_noise_doc,
    ".. function:: tex_noise(width, height, *, kind='PERLIN', scale=4, octaves=1, "
    "roughness=0.5, seed=0, offset=(0.0, 0.0))\n"
    "\n"
    "   Noise that tiles: its lattice wraps every ``scale`` cells across the image, so the\n"
    "   right edge continues into the left and the top into the bottom.\n"
    "\n"
    "   :arg kind: ``PERLIN`` (gradient noise in [0, 1]), ``CELLS_F1``, ``CELLS_F2`` (distance\n"
    "      in cell widths to the nearest and second-nearest feature point; F1 is mostly under\n"
    "      1), ``CELLS_F2F1`` (their difference: bright ridges between cells) or ``CELL_ID``\n"
    "      (one random value in [0, 1) per cell).\n"
    "   :arg scale: Cells across the image, 1 to 4096.\n"
    "   :arg octaves: Layers added at twice the frequency each, 1 to 12.\n"
    "   :arg roughness: Each octave's weight relative to the last, 0 to 1.\n"
    "   :arg offset: Shift of the sampled domain in tiles: (0.5, 0) gives the image rolled by\n"
    "      half its width.\n"
    "   :return: ``height * width`` float32 values. Octaves are averaged by their weights.\n"
    "   :rtype: bytes\n");
static PyObject *py_tex_noise(PyObject * /*self*/, PyObject *args, PyObject *kw)
{
  int width = 0, height = 0, scale = 4, octaves = 1, seed = 0;
  const char *kind_name = "PERLIN";
  double roughness = 0.5;
  PyObject *py_offset = nullptr;
  static const char *kwlist[] = {
      "width", "height", "kind", "scale", "octaves", "roughness", "seed", "offset", nullptr};
  if (!PyArg_ParseTupleAndKeywords(args,
                                   kw,
                                   "ii|$siidiO:tex_noise",
                                   const_cast<char **>(kwlist),
                                   &width,
                                   &height,
                                   &kind_name,
                                   &scale,
                                   &octaves,
                                   &roughness,
                                   &seed,
                                   &py_offset))
  {
    return nullptr;
  }
  double offset[2] = {0.0, 0.0};
  if (!check_size(width, height) || !float2_arg(py_offset, "offset", offset) ||
      !finite_in(roughness, 0.0, 1.0, "roughness"))
  {
    return nullptr;
  }
  const int kind = parse_choice(kind_name, "kind", NOISE_KINDS);
  if (kind < 0) {
    return nullptr;
  }
  if (scale < 1 || scale > 4096) {
    return value_error("scale must be 1 to 4096, got %d", scale);
  }
  if (octaves < 1 || octaves > 12) {
    return value_error("octaves must be 1 to 12, got %d", octaves);
  }
  init_gradients();
  Array<float> out(int64_t(width) * height);
  Array<uint32_t> octave_seed(octaves);
  Array<float> weight(octaves);
  float weight_sum = 0.0f;
  for (int o = 0; o < octaves; o++) {
    octave_seed[o] = hash3(uint32_t(seed), uint32_t(o), 0x2545f491u);
    weight[o] = std::pow(float(roughness), float(o));
    weight_sum += weight[o];
  }
  auto evaluate = [&]() {
    threading::parallel_for(IndexRange(height), 8, [&](const IndexRange rows) {
      for (const int y : rows) {
        double v01 = std::fmod((y + 0.5) / height + offset[1], 1.0);
        v01 += v01 < 0.0 ? 1.0 : 0.0;
        for (int x = 0; x < width; x++) {
          double u01 = std::fmod((x + 0.5) / width + offset[0], 1.0);
          u01 += u01 < 0.0 ? 1.0 : 0.0;
          float sum = 0.0f;
          for (int o = 0; o < octaves; o++) {
            const int period = scale << o;
            const double u = u01 * period, v = v01 * period;
            const float value = kind == PERLIN ?
                                    perlin(u, v, period, octave_seed[o]) :
                                    cells(u, v, period, octave_seed[o], NoiseKind(kind));
            sum += weight[o] * value;
          }
          out[int64_t(y) * width + x] = weight_sum > 0.0f ? sum / weight_sum : 0.0f;
        }
      }
    });
  };
  Py_BEGIN_ALLOW_THREADS;
  evaluate();
  Py_END_ALLOW_THREADS;
  return bytes_from(out.as_span());
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Tile sampler
 * \{ */

enum TileBlend { BLEND_MAX, BLEND_ADD, BLEND_ALPHA };
static constexpr std::array<const char *, 3> TILE_BLENDS = {"MAX", "ADD", "ALPHA"};

struct TileSettings {
  int x_count = 4, y_count = 4;
  float scale = 1.0f, scale_random = 0.0f;
  float rotation = 0.0f, rotation_random = 0.0f;
  float row_offset = 0.0f, offset_random = 0.0f, position_random = 0.0f;
  float mask_probability = 0.0f, luminance_random = 0.0f;
  uint32_t seed = 0;
  TileBlend blend = BLEND_MAX;
  double offset[2] = {0.0, 0.0};
};

/** Bilinear sample of a pattern at (u, v) in [0, 1), clamped to its edge pixels. */
static float sample_pattern(
    const Span<float> pattern, const int pw, const int ph, float u, float v)
{
  const float x = u * pw - 0.5f, y = v * ph - 0.5f;
  const int x0 = int(std::floor(x)), y0 = int(std::floor(y));
  const float fx = x - x0, fy = y - y0;
  auto at = [&](const int i, const int j) {
    return pattern[int64_t(std::clamp(j, 0, ph - 1)) * pw + std::clamp(i, 0, pw - 1)];
  };
  const float a = at(x0, y0) + fx * (at(x0 + 1, y0) - at(x0, y0));
  const float b = at(x0, y0 + 1) + fx * (at(x0 + 1, y0 + 1) - at(x0, y0 + 1));
  return a + fy * (b - a);
}

/** One stamp, placed: its centre wrapped into the tile, and the pixels its square can reach. */
struct Stamp {
  double cx, cy;
  float w, h, cos, sin, luminance;
  int x_lo, x_hi, y_lo, y_hi;
};

/** The most pixel visits all stamps together may make (each visit is a bilinear sample). */
static constexpr double MAX_STAMP_WORK = 4294967296.0;

/** Place the stamps in their blending order; \a r_work: the pixels they visit in all. */
static Vector<Stamp> plan_stamps(const int width,
                                 const int height,
                                 const TileSettings &s,
                                 double &r_work)
{
  Vector<Stamp> stamps;
  r_work = 0.0;
  const double cell_w = double(width) / s.x_count, cell_h = double(height) / s.y_count;
  for (int j = 0; j < s.y_count; j++) {
    const float row_random = unit(hash3(uint32_t(j), 0xfffffu, s.seed));
    const float row_shift = float(j & 1) * s.row_offset + s.offset_random * row_random;
    for (int i = 0; i < s.x_count; i++) {
      const uint32_t instance = uint32_t(j) * uint32_t(s.x_count) + uint32_t(i);
      auto random = [&](const uint32_t k) { return unit(hash3(instance, k, s.seed)); };
      if (random(0) < s.mask_probability) {
        continue;
      }
      const float size = s.scale * (1.0f - s.scale_random * random(3));
      if (size <= 0.0f) {
        continue;
      }
      Stamp st;
      st.cx = ((i + 0.5 + row_shift + s.position_random * (random(1) - 0.5)) / s.x_count -
               s.offset[0]) *
              width;
      st.cy = ((j + 0.5 + s.position_random * (random(2) - 0.5)) / s.y_count - s.offset[1]) *
              height;
      /* Output wraps, so only the centre's place within the tile matters; this also keeps the
       * pixel bounds below in int range however far the offsets move it. */
      st.cx -= std::floor(st.cx / width) * width;
      st.cy -= std::floor(st.cy / height) * height;
      const float angle = s.rotation + s.rotation_random * (2.0f * random(4) - 1.0f);
      st.luminance = 1.0f - s.luminance_random * random(5);
      st.w = float(cell_w) * size;
      st.h = float(cell_h) * size;
      st.cos = std::cos(angle);
      st.sin = std::sin(angle);
      const double radius = 0.5 * std::sqrt(double(st.w) * st.w + double(st.h) * st.h);
      st.x_lo = int(std::floor(st.cx - radius));
      st.x_hi = int(std::ceil(st.cx + radius));
      st.y_lo = int(std::floor(st.cy - radius));
      st.y_hi = int(std::ceil(st.cy + radius));
      r_work += double(st.x_hi - st.x_lo + 1) * double(st.y_hi - st.y_lo + 1);
      stamps.append(st);
    }
  }
  return stamps;
}

/** Draw the stamps' rows \a py that wrap to output row \a y. */
static void stamp_row(float *row,
                      const int y,
                      const int width,
                      const int height,
                      const Span<float> pattern,
                      const int pw,
                      const int ph,
                      const Stamp &st,
                      const TileBlend blend)
{
  for (int py = st.y_lo + wrap(y - st.y_lo, height); py <= st.y_hi; py += height) {
    const float dy = float(py + 0.5 - st.cy);
    for (int px = st.x_lo; px <= st.x_hi; px++) {
      const float dx = float(px + 0.5 - st.cx);
      /* Into the instance's frame: rotate back, then scale to the unit square. */
      const float lu = (st.cos * dx + st.sin * dy) / st.w + 0.5f;
      const float lv = (-st.sin * dx + st.cos * dy) / st.h + 0.5f;
      if (lu < 0.0f || lu >= 1.0f || lv < 0.0f || lv >= 1.0f) {
        continue;
      }
      const float coverage = sample_pattern(pattern, pw, ph, lu, lv);
      float &dst = row[wrap(px, width)];
      switch (blend) {
        case BLEND_MAX:
          dst = std::max(dst, coverage * st.luminance);
          break;
        case BLEND_ADD:
          dst += coverage * st.luminance;
          break;
        case BLEND_ALPHA: {
          const float a = std::clamp(coverage, 0.0f, 1.0f);
          dst = dst * (1.0f - a) + st.luminance * a;
          break;
        }
      }
    }
  }
}

/**
 * Draw the stamps, in parallel over bands of rows. Each band takes the stamps reaching it in
 * their planned order, and within a stamp its rows and columns in increasing order: every pixel
 * sees the same sequence of blends as a serial pass would, so ALPHA gives the same result.
 */
static void tile_sample(MutableSpan<float> out,
                        const int width,
                        const int height,
                        const Span<float> pattern,
                        const int pw,
                        const int ph,
                        const Span<Stamp> stamps,
                        const TileBlend blend)
{
  out.fill(0.0f);
  constexpr int BAND = 16;
  const int bands = (height + BAND - 1) / BAND;
  Array<Vector<int>> band_stamps(bands);
  Array<int> last_added(bands, -1);
  for (const int index : stamps.index_range()) {
    const Stamp &st = stamps[index];
    const int64_t span = int64_t(st.y_hi) - st.y_lo + 1;
    if (span >= height) {
      for (const int b : IndexRange(bands)) {
        band_stamps[b].append(index);
      }
      continue;
    }
    /* The rows reached run from wrap(y_lo) for `span` rows, round the bottom edge if need be. */
    for (int64_t r = 0; r < span;) {
      const int row = wrap(int((st.y_lo + r) % height), height);
      const int b = row / BAND;
      if (last_added[b] != index) {
        band_stamps[b].append(index);
        last_added[b] = index;
      }
      r += std::min((b + 1) * BAND, height) - row;
    }
  }
  threading::parallel_for(IndexRange(bands), 1, [&](const IndexRange range) {
    for (const int b : range) {
      const int y_end = std::min((b + 1) * BAND, height);
      for (const int index : band_stamps[b]) {
        for (int y = b * BAND; y < y_end; y++) {
          stamp_row(
              &out[int64_t(y) * width], y, width, height, pattern, pw, ph, stamps[index], blend);
        }
      }
    }
  });
}

PyDoc_STRVAR(
    /* Wrap. */
    py_tex_tile_sample_doc,
    ".. function:: tex_tile_sample(width, height, pattern, pattern_width, pattern_height, *, "
    "x_count=4, y_count=4, scale=1.0, scale_random=0.0, rotation=0.0, rotation_random=0.0, "
    "row_offset=0.0, offset_random=0.0, position_random=0.0, mask_probability=0.0, "
    "luminance_random=0.0, seed=0, blend='MAX', offset=(0.0, 0.0))\n"
    "\n"
    "   Stamp a pattern once per cell of an ``x_count`` x ``y_count`` grid, each stamp\n"
    "   randomised on its own; stamps crossing an edge wrap to the other side.\n"
    "\n"
    "   :arg pattern: ``pattern_height * pattern_width`` float32 values, stretched over one\n"
    "      cell times ``scale``.\n"
    "   :arg scale_random: Up to this share smaller, at random (0 to 1).\n"
    "   :arg rotation: Radians. ``rotation_random``: up to this many radians either way.\n"
    "   :arg row_offset: Odd rows shift right by this many cells (0.5 lays bricks).\n"
    "   :arg offset_random: Each row shifts right by up to this many cells, at random.\n"
    "   :arg position_random: Each stamp moves up to half this many cells either way.\n"
    "   :arg mask_probability: Share of stamps left out (0 to 1).\n"
    "   :arg luminance_random: Up to this share darker, at random (0 to 1).\n"
    "   :arg blend: ``MAX``, ``ADD``, or ``ALPHA`` (each stamp over the last, its pattern as\n"
    "      coverage and its luminance as value).\n"
    "   :arg offset: Shift of the sampled domain in tiles, as for :func:`tex_noise`.\n"
    "   :return: ``height * width`` float32 values.\n"
    "   :rtype: bytes\n");
static PyObject *py_tex_tile_sample(PyObject * /*self*/, PyObject *args, PyObject *kw)
{
  int width = 0, height = 0, pw = 0, ph = 0, x_count = 4, y_count = 4, seed = 0;
  PyObject *py_pattern = nullptr, *py_offset = nullptr;
  double scale = 1.0, scale_random = 0.0, rotation = 0.0, rotation_random = 0.0;
  double row_offset = 0.0, offset_random = 0.0, position_random = 0.0;
  double mask_probability = 0.0, luminance_random = 0.0;
  const char *blend_name = "MAX";
  static const char *kwlist[] = {
      "width",          "height",          "pattern",          "pattern_width",
      "pattern_height", "x_count",         "y_count",          "scale",
      "scale_random",   "rotation",        "rotation_random",  "row_offset",
      "offset_random",  "position_random", "mask_probability", "luminance_random",
      "seed",           "blend",           "offset",           nullptr};
  if (!PyArg_ParseTupleAndKeywords(args,
                                   kw,
                                   "iiOii|$iiddddddddd"
                                   "isO:tex_tile_sample",
                                   const_cast<char **>(kwlist),
                                   &width,
                                   &height,
                                   &py_pattern,
                                   &pw,
                                   &ph,
                                   &x_count,
                                   &y_count,
                                   &scale,
                                   &scale_random,
                                   &rotation,
                                   &rotation_random,
                                   &row_offset,
                                   &offset_random,
                                   &position_random,
                                   &mask_probability,
                                   &luminance_random,
                                   &seed,
                                   &blend_name,
                                   &py_offset))
  {
    return nullptr;
  }
  TileSettings s;
  if (!check_size(width, height) || !float2_arg(py_offset, "offset", s.offset) ||
      !finite_in(s.offset[0], -1e6, 1e6, "offset") ||
      !finite_in(s.offset[1], -1e6, 1e6, "offset") || !finite_in(scale, 0.0, 16.0, "scale") ||
      !finite_in(scale_random, 0.0, 1.0, "scale_random") ||
      !finite_in(rotation, -1e6, 1e6, "rotation") ||
      !finite_in(rotation_random, 0.0, 1e6, "rotation_random") ||
      !finite_in(row_offset, -1e6, 1e6, "row_offset") ||
      !finite_in(offset_random, 0.0, 1e6, "offset_random") ||
      !finite_in(position_random, 0.0, 16.0, "position_random") ||
      !finite_in(mask_probability, 0.0, 1.0, "mask_probability") ||
      !finite_in(luminance_random, 0.0, 1.0, "luminance_random"))
  {
    return nullptr;
  }
  if (pw < 1 || ph < 1 || pw > MAX_SIDE || ph > MAX_SIDE) {
    return value_error(
        "pattern_width and pattern_height must be 1 to %d, got %d x %d", MAX_SIDE, pw, ph);
  }
  if (x_count < 1 || y_count < 1 || x_count > 1024 || y_count > 1024) {
    return value_error("x_count and y_count must be 1 to 1024, got %d x %d", x_count, y_count);
  }
  const int blend = parse_choice(blend_name, "blend", TILE_BLENDS);
  if (blend < 0) {
    return nullptr;
  }
  PyBuf pattern_buf;
  if (!acquire_image(pattern_buf, py_pattern, int64_t(pw) * ph, 1, "pattern")) {
    return nullptr;
  }
  s.x_count = x_count;
  s.y_count = y_count;
  s.scale = float(scale);
  s.scale_random = float(scale_random);
  s.rotation = float(rotation);
  s.rotation_random = float(rotation_random);
  s.row_offset = float(row_offset);
  s.offset_random = float(offset_random);
  s.position_random = float(position_random);
  s.mask_probability = float(mask_probability);
  s.luminance_random = float(luminance_random);
  s.seed = uint32_t(seed);
  s.blend = TileBlend(blend);
  double work = 0.0;
  const Vector<Stamp> stamps = plan_stamps(width, height, s, work);
  if (work > MAX_STAMP_WORK) {
    return value_error(
        "the stamps would visit %.3g pixels in all, more than 2^32: use fewer or smaller stamps, "
        "or a smaller image",
        work);
  }
  Array<float> out(int64_t(width) * height);
  const Span<float> pattern = pattern_buf.span<float>();
  Py_BEGIN_ALLOW_THREADS;
  tile_sample(out, width, height, pattern, pw, ph, stamps, s.blend);
  Py_END_ALLOW_THREADS;
  return bytes_from(out.as_span());
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Flood fill
 * \{ */

struct Islands {
  Array<int> ids;
  Array<float> random, bbox_uv, size;
  int count = 0;
};

static Islands flood_fill(const Span<float> mask,
                          const int width,
                          const int height,
                          const float threshold,
                          const bool diagonal,
                          const uint32_t seed,
                          const int offset_x,
                          const int offset_y)
{
  const int64_t n = int64_t(width) * height;
  Islands result;
  result.ids = Array<int>(n, -1);
  /* Each pixel's coordinates as reached from its island's first pixel, unwrapped: a pixel
   * reached across the right edge sits at x >= width, so an island crossing an edge has one
   * bounding box instead of two halves. */
  Array<int> ux(n), uy(n);
  struct Box {
    int x0, y0, x1, y1;
    int64_t pixels;
    /* The island wraps all the way around the tile along x (y): reached by two paths, a pixel
     * gets unwrapped coordinates a tile apart. Its box then depends on where the search began,
     * so it spans the whole tile instead, from the unshifted domain's edge. */
    bool winds_x, winds_y;
    /* The island's first pixel in reading order in the unshifted domain: where its box no
     * longer tells it apart (two islands winding both ways), this does. */
    int64_t first;
  };
  Vector<Box> boxes;
  Vector<int64_t> queue;
  static constexpr int STEPS[8][2] = {
      {1, 0}, {-1, 0}, {0, 1}, {0, -1}, {1, 1}, {1, -1}, {-1, 1}, {-1, -1}};
  const int steps = diagonal ? 8 : 4;
  for (int64_t start = 0; start < n; start++) {
    if (!(mask[start] > threshold) || result.ids[start] >= 0) {
      continue;
    }
    const int island = int(boxes.size());
    const int sx = int(start % width), sy = int(start / width);
    Box box = {sx, sy, sx, sy, 0, false, false, n};
    result.ids[start] = island;
    ux[start] = sx;
    uy[start] = sy;
    queue.clear();
    queue.append(start);
    for (int64_t head = 0; head < queue.size(); head++) {
      const int64_t p = queue[head];
      box.pixels++;
      box.first = std::min(box.first,
                           int64_t(wrap(int(p / width) + offset_y, height)) * width +
                               wrap(int(p % width) + offset_x, width));
      for (int k = 0; k < steps; k++) {
        const int qx = ux[p] + STEPS[k][0], qy = uy[p] + STEPS[k][1];
        const int64_t q = int64_t(wrap(qy, height)) * width + wrap(qx, width);
        if (result.ids[q] == island) {
          box.winds_x |= ux[q] != qx;
          box.winds_y |= uy[q] != qy;
          continue;
        }
        if (result.ids[q] >= 0 || !(mask[q] > threshold)) {
          continue;
        }
        result.ids[q] = island;
        ux[q] = qx;
        uy[q] = qy;
        box.x0 = std::min(box.x0, qx);
        box.x1 = std::max(box.x1, qx);
        box.y0 = std::min(box.y0, qy);
        box.y1 = std::max(box.y1, qy);
        queue.append(q);
      }
    }
    if (box.winds_x) {
      box.x0 = -offset_x;
      box.x1 = box.x0 + width - 1;
    }
    if (box.winds_y) {
      box.y0 = -offset_y;
      box.y1 = box.y0 + height - 1;
    }
    boxes.append(box);
  }
  result.count = int(boxes.size());
  result.random = Array<float>(n, 0.0f);
  result.bbox_uv = Array<float>(n * 2, 0.0f);
  result.size = Array<float>(n, 0.0f);
  threading::parallel_for(IndexRange(n), 4096, [&](const IndexRange range) {
    for (const int64_t p : range) {
      const int id = result.ids[p];
      if (id < 0) {
        continue;
      }
      const Box &box = boxes[id];
      /* Keyed by where the island sits in the (shifted) domain rather than by its id, which
       * follows reading order: the same island then gets the same value when the domain is
       * offset and it is found in another order. */
      const bool winds = box.winds_x || box.winds_y;
      const uint32_t key_x = uint32_t(winds ? box.first % width : wrap(box.x0 + offset_x, width));
      const uint32_t key_y = uint32_t(winds ? box.first / width : wrap(box.y0 + offset_y, height));
      result.random[p] = unit(hash3(key_x, key_y, seed ^ mix32(uint32_t(box.pixels))));
      /* Along a winding axis a pixel's unwrapped coordinate is only known up to whole tiles. */
      const int x = box.winds_x ? wrap(ux[p] - box.x0, width) : ux[p] - box.x0;
      const int y = box.winds_y ? wrap(uy[p] - box.y0, height) : uy[p] - box.y0;
      result.bbox_uv[p * 2 + 0] = (float(x) + 0.5f) / float(box.x1 - box.x0 + 1);
      result.bbox_uv[p * 2 + 1] = (float(y) + 0.5f) / float(box.y1 - box.y0 + 1);
      result.size[p] = float(double(box.pixels) / double(n));
    }
  });
  return result;
}

PyDoc_STRVAR(
    /* Wrap. */
    py_tex_flood_fill_doc,
    ".. function:: tex_flood_fill(mask, width, height, *, threshold=0.5, diagonal=False, "
    "seed=0, offset=(0.0, 0.0))\n"
    "\n"
    "   Find the islands of a mask: connected pixels above ``threshold``, joined across the\n"
    "   image's edges (an island cut by an edge counts once).\n"
    "\n"
    "   :arg diagonal: Join pixels that touch only at a corner too.\n"
    "   :arg offset: The domain's shift in tiles, as for :func:`tex_noise` (rounded to whole\n"
    "      pixels). Random values follow each island's place in the shifted domain, so an\n"
    "      island keeps its value when the mask is rolled and the offset rolls with it.\n"
    "   :return: ``count`` (islands), and per pixel: ``ids`` (int32, numbered in reading\n"
    "      order from the top-left; -1 outside every island), ``random`` (float32, one value in\n"
    "      [0, 1) per island, from ``seed``; 0 outside), ``bbox_uv`` (2 float32: where the pixel\n"
    "      lies in its island's bounding box, 0 to 1; a box crossing an edge is one box) and\n"
    "      ``size`` (float32: the island's share of the image's pixels).\n"
    "   :rtype: dict\n");
static PyObject *py_tex_flood_fill(PyObject * /*self*/, PyObject *args, PyObject *kw)
{
  PyObject *py_mask = nullptr, *py_offset = nullptr;
  int width = 0, height = 0, diagonal = 0, seed = 0;
  double threshold = 0.5;
  static const char *kwlist[] = {
      "mask", "width", "height", "threshold", "diagonal", "seed", "offset", nullptr};
  if (!PyArg_ParseTupleAndKeywords(args,
                                   kw,
                                   "Oii|$dpiO:tex_flood_fill",
                                   const_cast<char **>(kwlist),
                                   &py_mask,
                                   &width,
                                   &height,
                                   &threshold,
                                   &diagonal,
                                   &seed,
                                   &py_offset))
  {
    return nullptr;
  }
  PyBuf mask_buf;
  double offset[2] = {0.0, 0.0};
  if (!check_size(width, height) || !float2_arg(py_offset, "offset", offset) ||
      !finite_in(offset[0], -1e6, 1e6, "offset") || !finite_in(offset[1], -1e6, 1e6, "offset") ||
      !finite_in(threshold, -1e30, 1e30, "threshold") ||
      !acquire_image(mask_buf, py_mask, int64_t(width) * height, 1, "mask"))
  {
    return nullptr;
  }
  Islands islands;
  const Span<float> mask = mask_buf.span<float>();
  Py_BEGIN_ALLOW_THREADS;
  const int offset_x = int(std::lround(std::fmod(offset[0], 1.0) * width));
  const int offset_y = int(std::lround(std::fmod(offset[1], 1.0) * height));
  islands = flood_fill(
      mask, width, height, float(threshold), diagonal != 0, uint32_t(seed), offset_x, offset_y);
  Py_END_ALLOW_THREADS;
  return Py_BuildValue("{s:i,s:N,s:N,s:N,s:N}",
                       "count",
                       islands.count,
                       "ids",
                       bytes_from(islands.ids.as_span()),
                       "random",
                       bytes_from(islands.random.as_span()),
                       "bbox_uv",
                       bytes_from(islands.bbox_uv.as_span()),
                       "size",
                       bytes_from(islands.size.as_span()));
}

/** Set \a mask where the image's border cannot be reached through pixels that are not set. */
static void fill_holes(MutableSpan<uchar> mask, const int width, const int height)
{
  /* 0: not set, 1: set, 2: not set and joined to the border. Whole runs of a row are joined at
   * once; a run is listed by one of its pixels. */
  Vector<int2> stack;
  const auto reach = [&](const int x, const int y) {
    MutableSpan<uchar> row = mask.slice(int64_t(y) * width, width);
    if (row[x] != 0) {
      return;
    }
    int first = x, last = x;
    while (first > 0 && row[first - 1] == 0) {
      first--;
    }
    while (last + 1 < width && row[last + 1] == 0) {
      last++;
    }
    row.slice(first, last - first + 1).fill(2);
    stack.append({first, y});
  };
  for (const int x : IndexRange(width)) {
    reach(x, 0);
    reach(x, height - 1);
  }
  for (const int y : IndexRange(height)) {
    reach(0, y);
    reach(width - 1, y);
  }
  while (!stack.is_empty()) {
    const int2 run = stack.pop_last();
    const Span<uchar> row = mask.as_span().slice(int64_t(run.y) * width, width);
    for (int x = run.x; x < width && row[x] == 2; x++) {
      if (run.y > 0) {
        reach(x, run.y - 1);
      }
      if (run.y + 1 < height) {
        reach(x, run.y + 1);
      }
    }
  }
  for (uchar &pixel : mask) {
    pixel = pixel != 2;
  }
}

PyDoc_STRVAR(
    /* Wrap. */
    py_mask_fill_holes_doc,
    ".. function:: mask_fill_holes(mask, width, height)\n"
    "\n"
    "   A mask with its holes filled: the pixels that are not set and that no path of such\n"
    "   pixels, step by step across their sides, joins to the image's border.\n"
    "\n"
    "   :arg mask: ``width * height`` booleans (or bytes: set where not 0).\n"
    "   :return: The filled mask, a byte per pixel, 0 or 1.\n"
    "   :rtype: bytes\n");
static PyObject *py_mask_fill_holes(PyObject * /*self*/, PyObject *args)
{
  PyObject *py_mask = nullptr;
  int width = 0, height = 0;
  if (!PyArg_ParseTuple(args, "Oii:mask_fill_holes", &py_mask, &width, &height)) {
    return nullptr;
  }
  if (width < 1 || height < 1) {
    return value_error("width and height must be at least 1, got %d x %d", width, height);
  }
  PyBuf mask_buf;
  if (!mask_buf.acquire(py_mask, 'B', int64_t(width) * height, "mask")) {
    return nullptr;
  }
  Array<uchar> out(int64_t(width) * height);
  const Span<uchar> mask = mask_buf.span<uchar>();
  Py_BEGIN_ALLOW_THREADS;
  for (const int64_t i : out.index_range()) {
    out[i] = mask[i] != 0;
  }
  fill_holes(out, width, height);
  Py_END_ALLOW_THREADS;
  return bytes_from(out.as_span());
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Slope blur
 * \{ */

enum SlopeMode { SLOPE_BLUR, SLOPE_MIN, SLOPE_MAX };
static constexpr std::array<const char *, 3> SLOPE_MODES = {"BLUR", "MIN", "MAX"};

/** Bilinear sample with wrapping; integer coordinates are pixel centres. */
static void sample_wrapped(const Span<float> image,
                           const int width,
                           const int height,
                           const int channels,
                           const float x,
                           const float y,
                           float *r_value)
{
  const int x0 = int(std::floor(x)), y0 = int(std::floor(y));
  const float fx = x - float(x0), fy = y - float(y0);
  const int xa = wrap(x0, width), xb = wrap(x0 + 1, width);
  const int ya = wrap(y0, height), yb = wrap(y0 + 1, height);
  const float *p00 = &image[(int64_t(ya) * width + xa) * channels];
  const float *p10 = &image[(int64_t(ya) * width + xb) * channels];
  const float *p01 = &image[(int64_t(yb) * width + xa) * channels];
  const float *p11 = &image[(int64_t(yb) * width + xb) * channels];
  for (int c = 0; c < channels; c++) {
    const float a = p00[c] + fx * (p10[c] - p00[c]);
    const float b = p01[c] + fx * (p11[c] - p01[c]);
    r_value[c] = a + fy * (b - a);
  }
}

static void slope_blur(MutableSpan<float> out,
                       const Span<float> image,
                       const Span<float> slope,
                       const int width,
                       const int height,
                       const int channels,
                       const float intensity,
                       const int samples,
                       const SlopeMode mode)
{
  const float max_displacement = 4.0f * float(std::max(width, height));
  threading::parallel_for(IndexRange(height), 8, [&](const IndexRange rows) {
    float value[4], acc[4];
    for (const int y : rows) {
      const int y_up = wrap(y - 1, height), y_down = wrap(y + 1, height);
      for (int x = 0; x < width; x++) {
        const int x_left = wrap(x - 1, width), x_right = wrap(x + 1, width);
        /* The slope's gradient per tile (a ramp from 0 to 1 across the image has gradient 1),
         * times intensity, is how far uphill (in tiles) each pixel gathers from. */
        const float gx = 0.5f *
                         (slope[int64_t(y) * width + x_right] -
                          slope[int64_t(y) * width + x_left]) *
                         float(width);
        const float gy = 0.5f *
                         (slope[int64_t(y_down) * width + x] - slope[int64_t(y_up) * width + x]) *
                         float(height);
        /* Past a few tiles a displacement only wraps around again. Bounding it keeps the sample
         * coordinates in int range whatever the slope holds (a NaN gradient moves nothing). */
        auto bounded = [&](const float d) {
          return std::isnan(d) ? 0.0f : std::clamp(d, -max_displacement, max_displacement);
        };
        const float dx = bounded(intensity * gx * float(width));
        const float dy = bounded(intensity * gy * float(height));
        for (int c = 0; c < channels; c++) {
          acc[c] = mode == SLOPE_MIN ? std::numeric_limits<float>::max() :
                   mode == SLOPE_MAX ? -std::numeric_limits<float>::max() :
                                       0.0f;
        }
        for (int k = 0; k <= samples; k++) {
          const float t = float(k) / float(samples);
          sample_wrapped(image, width, height, channels, x + t * dx, y + t * dy, value);
          for (int c = 0; c < channels; c++) {
            switch (mode) {
              case SLOPE_BLUR:
                acc[c] += value[c];
                break;
              case SLOPE_MIN:
                acc[c] = std::min(acc[c], value[c]);
                break;
              case SLOPE_MAX:
                acc[c] = std::max(acc[c], value[c]);
                break;
            }
          }
        }
        float *dst = &out[(int64_t(y) * width + x) * channels];
        for (int c = 0; c < channels; c++) {
          dst[c] = mode == SLOPE_BLUR ? acc[c] / float(samples + 1) : acc[c];
        }
      }
    }
  });
}

PyDoc_STRVAR(
    /* Wrap. */
    py_tex_slope_blur_doc,
    ".. function:: tex_slope_blur(image, slope, width, height, *, intensity=0.05, samples=8, "
    "mode='BLUR')\n"
    "\n"
    "   Smear an image along the slope of another: each pixel gathers ``samples + 1`` taps on\n"
    "   the segment running uphill from it, so features streak downhill (a negative\n"
    "   ``intensity`` streaks them uphill).\n"
    "\n"
    "   :arg image: ``height * width * channels`` float32 values, 1 to 4 channels.\n"
    "   :arg slope: ``height * width`` float32 values.\n"
    "   :arg intensity: Segment length in tiles per unit of gradient (a slope rising 1 across\n"
    "      the image has gradient 1).\n"
    "   :arg mode: ``BLUR`` (average of the taps), ``MIN`` or ``MAX``.\n"
    "   :return: As many float32 values as ``image``.\n"
    "   :rtype: bytes\n");
static PyObject *py_tex_slope_blur(PyObject * /*self*/, PyObject *args, PyObject *kw)
{
  PyObject *py_image = nullptr, *py_slope = nullptr;
  int width = 0, height = 0, samples = 8;
  double intensity = 0.05;
  const char *mode_name = "BLUR";
  static const char *kwlist[] = {
      "image", "slope", "width", "height", "intensity", "samples", "mode", nullptr};
  if (!PyArg_ParseTupleAndKeywords(args,
                                   kw,
                                   "OOii|$dis:tex_slope_blur",
                                   const_cast<char **>(kwlist),
                                   &py_image,
                                   &py_slope,
                                   &width,
                                   &height,
                                   &intensity,
                                   &samples,
                                   &mode_name))
  {
    return nullptr;
  }
  if (!check_size(width, height) || !finite_in(intensity, -1e3, 1e3, "intensity")) {
    return nullptr;
  }
  if (samples < 1 || samples > 256) {
    return value_error("samples must be 1 to 256, got %d", samples);
  }
  const int mode = parse_choice(mode_name, "mode", SLOPE_MODES);
  if (mode < 0) {
    return nullptr;
  }
  const int64_t pixels = int64_t(width) * height;
  PyBuf image_buf, slope_buf;
  if (!image_buf.acquire(py_image, 'f', -1, "image") ||
      !acquire_image(slope_buf, py_slope, pixels, 1, "slope"))
  {
    return nullptr;
  }
  if (image_buf.size() % pixels != 0 || image_buf.size() / pixels < 1 ||
      image_buf.size() / pixels > 4)
  {
    return value_error(
        "image: expected width x height x 1 to 4 float32 values (%lld x n), "
        "got %lld",
        (long long)pixels,
        (long long)image_buf.size());
  }
  const int channels = int(image_buf.size() / pixels);
  Array<float> out(image_buf.size());
  const Span<float> image = image_buf.span<float>(), slope = slope_buf.span<float>();
  Py_BEGIN_ALLOW_THREADS;
  slope_blur(
      out, image, slope, width, height, channels, float(intensity), samples, SlopeMode(mode));
  Py_END_ALLOW_THREADS;
  return bytes_from(out.as_span());
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Distance
 * \{ */

/**
 * Squared distance transform of one line (Felzenszwalb & Huttenlocher): \a f holds each
 * sample's squared distance so far, or infinity; \a d receives the lower envelope of the
 * parabolas rooted at the finite samples. \a v (n) and \a z (n + 1) are scratch.
 */
static void edt_line(const double *f, const int n, double *d, int *v, double *z)
{
  constexpr double inf = std::numeric_limits<double>::infinity();
  int k = -1;
  for (int q = 0; q < n; q++) {
    if (f[q] == inf) {
      continue;
    }
    if (k < 0) {
      k = 0;
      v[0] = q;
      z[0] = -inf;
      z[1] = inf;
      continue;
    }
    double s;
    while (true) {
      const int p = v[k];
      s = ((f[q] + double(q) * q) - (f[p] + double(p) * p)) / (2.0 * (q - p));
      if (s <= z[k]) {
        k--; /* z[0] is -inf, so k stays >= 0. */
        continue;
      }
      break;
    }
    k++;
    v[k] = q;
    z[k] = s;
    z[k + 1] = inf;
  }
  if (k < 0) {
    std::fill(d, d + n, inf);
    return;
  }
  int j = 0;
  for (int q = 0; q < n; q++) {
    while (z[j + 1] < q) {
      j++;
    }
    const double dq = double(q - v[j]);
    d[q] = dq * dq + f[v[j]];
  }
}

static void distance(MutableSpan<float> out,
                     const Span<float> mask,
                     const int width,
                     const int height,
                     const float threshold,
                     const double limit)
{
  constexpr double inf = std::numeric_limits<double>::infinity();
  /* Pad by enough wrapped copies that every pixel's nearest mask pixel within `limit` (and
   * every pixel's nearest periodic copy, which is at most half the image away) is in range. */
  const int pad_x = std::min(int(std::ceil(width * 0.5)), int(std::ceil(limit)) + 1);
  const int pad_y = std::min(int(std::ceil(height * 0.5)), int(std::ceil(limit)) + 1);
  const int pw = width + 2 * pad_x, ph = height + 2 * pad_y;
  /* Pass 1: down each padded column, keeping the rows of the image itself. */
  Array<double> columns(int64_t(height) * pw);
  threading::parallel_for(IndexRange(pw), 16, [&](const IndexRange range) {
    Array<double> f(ph), d(ph), z(ph + 1);
    Array<int> v(ph);
    for (const int px : range) {
      const int x = wrap(px - pad_x, width);
      for (int py = 0; py < ph; py++) {
        const int y = wrap(py - pad_y, height);
        f[py] = mask[int64_t(y) * width + x] > threshold ? 0.0 : inf;
      }
      edt_line(f.data(), ph, d.data(), v.data(), z.data());
      for (int y = 0; y < height; y++) {
        columns[int64_t(y) * pw + px] = d[y + pad_y];
      }
    }
  });
  /* Pass 2: along each row. */
  threading::parallel_for(IndexRange(height), 8, [&](const IndexRange range) {
    Array<double> d(pw), z(pw + 1);
    Array<int> v(pw);
    for (const int y : range) {
      edt_line(&columns[int64_t(y) * pw], pw, d.data(), v.data(), z.data());
      for (int x = 0; x < width; x++) {
        out[int64_t(y) * width + x] = float(std::min(std::sqrt(d[x + pad_x]), limit));
      }
    }
  });
}

PyDoc_STRVAR(
    /* Wrap. */
    py_tex_distance_doc,
    ".. function:: tex_distance(mask, width, height, *, threshold=0.5, max_distance=0.0)\n"
    "\n"
    "   Euclidean distance in pixels from each pixel to the nearest pixel above ``threshold``,\n"
    "   measured across the image's edges as well (the image tiles).\n"
    "\n"
    "   :arg max_distance: Distances stop growing here; 0 means no limit, which on a tile is\n"
    "      at most half its diagonal. Pixels with no mask pixel in reach get the limit.\n"
    "   :return: ``height * width`` float32 values.\n"
    "   :rtype: bytes\n");
static PyObject *py_tex_distance(PyObject * /*self*/, PyObject *args, PyObject *kw)
{
  PyObject *py_mask = nullptr;
  int width = 0, height = 0;
  double threshold = 0.5, max_distance = 0.0;
  static const char *kwlist[] = {"mask", "width", "height", "threshold", "max_distance", nullptr};
  if (!PyArg_ParseTupleAndKeywords(args,
                                   kw,
                                   "Oii|$dd:tex_distance",
                                   const_cast<char **>(kwlist),
                                   &py_mask,
                                   &width,
                                   &height,
                                   &threshold,
                                   &max_distance))
  {
    return nullptr;
  }
  PyBuf mask_buf;
  if (!check_size(width, height) || !finite_in(threshold, -1e30, 1e30, "threshold") ||
      !finite_in(max_distance, 0.0, 1e9, "max_distance") ||
      !acquire_image(mask_buf, py_mask, int64_t(width) * height, 1, "mask"))
  {
    return nullptr;
  }
  const double half_diagonal = 0.5 * std::sqrt(double(width) * width + double(height) * height);
  const double limit = max_distance > 0.0 ? std::min(max_distance, half_diagonal) : half_diagonal;
  Array<float> out(int64_t(width) * height);
  const Span<float> mask = mask_buf.span<float>();
  Py_BEGIN_ALLOW_THREADS;
  distance(out, mask, width, height, float(threshold), limit);
  Py_END_ALLOW_THREADS;
  return bytes_from(out.as_span());
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Noise at places in space
 * \{ */

/** Two layers, so that what is masked by it breaks up as dry paint does. */
static double noise_layer(const double3 &at)
{
  const double3 cell = math::floor(at);
  double3 f = at - cell;
  f = f * f * (double3(3.0) - 2.0 * f);
  /* 32 bits wide, so that sums and products wrap round. */
  const uint32_t primes[3] = {73856093u, 19349663u, 83492791u};
  const uint32_t first = uint32_t(int64_t(cell.x)) * primes[0] +
                         uint32_t(int64_t(cell.y)) * primes[1] +
                         uint32_t(int64_t(cell.z)) * primes[2];
  double total = 0.0;
  for (int corner = 0; corner < 8; corner++) {
    const uint32_t x = corner & 1, y = corner >> 1 & 1, z = corner >> 2;
    uint32_t key = first + primes[0] * x + primes[1] * y + primes[2] * z;
    key = (key ^ (key >> 15)) * 0x2C1B3C6Du;
    key = (key ^ (key >> 12)) * 0x297A2D39u;
    const double value = double((key ^ (key >> 15)) & 0xFFFFu) / 65535.0;
    total += value * (x ? f.x : 1.0 - f.x) * (y ? f.y : 1.0 - f.y) * (z ? f.z : 1.0 - f.z);
  }
  return total;
}

PyDoc_STRVAR(
    /* Wrap. */
    py_noise_at_doc,
    ".. function:: noise_at(points, seed)\n"
    "\n"
    "   Smooth noise at places in space, its lumps about 1 wide, with a finer layer on it.\n"
    "   Places run in parallel.\n"
    "\n"
    "   :arg points: Float64, 3 per place, finite.\n"
    "   :arg seed: Another number gives another noise.\n"
    "   :type seed: int\n"
    "   :return: Float64 per place, 0 to 1.\n"
    "   :rtype: bytes\n");
static PyObject *py_noise_at(PyObject * /*self*/, PyObject *args)
{
  PyObject *py_points = nullptr;
  int seed = 0;
  if (!PyArg_ParseTuple(args, "Oi:noise_at", &py_points, &seed)) {
    return nullptr;
  }
  PyBuf buffer;
  if (!buffer.acquire(py_points, 'd', -1, "points")) {
    return nullptr;
  }
  if (buffer.size() % 3 != 0) {
    return value_error("points must have 3 numbers per place");
  }
  const Span<double3> points = buffer.span<double>().cast<double3>();
  for (const double3 &point : points) {
    /* Farther out there are no fractions left to blend by, and no whole numbers to hash. */
    if (!(math::reduce_max(math::abs(point)) < 1e12)) {
      return value_error("points must be finite numbers nearer than 1e12");
    }
  }
  Array<double> values(points.size());
  Py_BEGIN_ALLOW_THREADS;
  threading::parallel_for(points.index_range(), 4096, [&](const IndexRange range) {
    for (const int64_t i : range) {
      values[i] = 0.65 * noise_layer(points[i] + double3(17.0 * seed)) +
                  0.35 * noise_layer(points[i] * 2.3 + double3(17.0 * (double(seed) + 1.0)));
    }
  });
  Py_END_ALLOW_THREADS;
  return bytes_from(values.as_span());
}

/** \} */

#ifdef __GNUC__
#  pragma GCC diagnostic push
#  pragma GCC diagnostic ignored "-Wcast-function-type"
#endif

PyMethodDef tex2d_methods[] = {
    {"tex_noise", (PyCFunction)py_tex_noise, METH_VARARGS | METH_KEYWORDS, py_tex_noise_doc},
    {"tex_tile_sample",
     (PyCFunction)py_tex_tile_sample,
     METH_VARARGS | METH_KEYWORDS,
     py_tex_tile_sample_doc},
    {"tex_flood_fill",
     (PyCFunction)py_tex_flood_fill,
     METH_VARARGS | METH_KEYWORDS,
     py_tex_flood_fill_doc},
    {"noise_at", py_noise_at, METH_VARARGS, py_noise_at_doc},
    {"mask_fill_holes", (PyCFunction)py_mask_fill_holes, METH_VARARGS, py_mask_fill_holes_doc},
    {"tex_slope_blur",
     (PyCFunction)py_tex_slope_blur,
     METH_VARARGS | METH_KEYWORDS,
     py_tex_slope_blur_doc},
    {"tex_distance",
     (PyCFunction)py_tex_distance,
     METH_VARARGS | METH_KEYWORDS,
     py_tex_distance_doc},
    {nullptr, nullptr, 0, nullptr},
};

#ifdef __GNUC__
#  pragma GCC diagnostic pop
#endif

}  // namespace blender::agent
