/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup pyagent
 *
 * A cloud with a body for `agent.hand`, lit by following the light through it.
 *
 * The body is a thick band along a line: places in it are how far along the line they are, how
 * far beside it and how far before the plane of the picture, all in half widths of the band.
 * Lumps on lumps, in six sizes, heap it up and eat into it; below it frays into threads and has no
 * edge. How much of it lies between a place and the sun is found on a coarse net first, from its
 * large forms alone, as a painter groups light and shade. Then every texel looks through the body
 * once, and small forms take a little more or less light the way they face.
 */

#include <algorithm>
#include <cmath>
#include <cstdint>

#include "BLI_array.hh"
#include "BLI_math_vector_types.hh"
#include "BLI_task.hh"

#include "agent_py_module.hh"
#include "agent_py_util.hh"

namespace blender::agent {

static constexpr int MAX_SIDE = 8192;
static constexpr int64_t MAX_TEXELS = int64_t(1) << 24;
static constexpr int64_t MAX_NODES = int64_t(1) << 20;

/** How far before and behind the picture's plane the body can reach, in half widths. */
static constexpr float REACH = 1.15f;
/** Layers of the coarse net, and of the look through the body. */
static constexpr int LAYERS = 48;
static constexpr int STEPS = 112;
/** Small steps to one of those, within it. */
static constexpr int FINE = 4;
/** A place has at least this share of the shade around it. Its edge has little around it and stays
 * bright. */
static constexpr float GATHERED = 0.7f;

/* -------------------------------------------------------------------- */
/** \name What lumps are made of
 * \{ */

static uint32_t hashed(const int3 &cell, const uint32_t seed)
{
  uint32_t key = uint32_t(cell.x) * 73856093u + uint32_t(cell.y) * 19349663u +
                 uint32_t(cell.z) * 83492791u + seed * 2654435761u;
  key = (key ^ (key >> 15)) * 0x2C1B3C6Du;
  key = (key ^ (key >> 12)) * 0x297A2D39u;
  return key ^ (key >> 15);
}

static int3 cell_of(const float3 &at)
{
  return int3(int(std::floor(at.x)), int(std::floor(at.y)), int(std::floor(at.z)));
}

static float eased(const float low, const float high, const float x)
{
  const float t = std::clamp((x - low) / (high - low), 0.0f, 1.0f);
  return t * t * (3.0f - 2.0f * t);
}

/** Round lumps about 1 wide: 1 in the middle of each, less outwards, with creases between them. */
static float lumps(const float3 &at, const uint32_t seed)
{
  /* Those the place is likeliest to belong to first: the others then need no look. */
  static constexpr int order[3] = {0, -1, 1};
  const int3 cell = cell_of(at);
  const float3 f = at - float3(cell);
  float best = 1.0f;
  for (const int dz : order) {
    const float gap_z = dz > 0 ? 1.0f - f.z : (dz < 0 ? f.z : 0.0f);
    for (const int dy : order) {
      const float gap_y = dy > 0 ? 1.0f - f.y : (dy < 0 ? f.y : 0.0f);
      const float gap_yz = gap_y * gap_y + gap_z * gap_z;
      if (gap_yz >= best) {
        continue;
      }
      for (const int dx : order) {
        const float gap_x = dx > 0 ? 1.0f - f.x : (dx < 0 ? f.x : 0.0f);
        if (gap_x * gap_x + gap_yz >= best) {
          continue;
        }
        const uint32_t key = hashed(cell + int3(dx, dy, dz), seed);
        const float x = float(dx) + float(key & 1023) / 1023.0f - f.x;
        const float y = float(dy) + float((key >> 10) & 1023) / 1023.0f - f.y;
        const float z = float(dz) + float((key >> 20) & 1023) / 1023.0f - f.z;
        best = std::min(best, x * x + y * y + z * z);
      }
    }
  }
  return 1.0f - std::sqrt(best);
}

/** Smooth noise, 0 to 1, about 1 from a high to a low. */
static float wavy(const float3 &at, const uint32_t seed)
{
  const int3 cell = cell_of(at);
  float3 f = at - float3(cell);
  f = f * f * (float3(3.0f) - 2.0f * f);
  float total = 0.0f;
  for (int corner = 0; corner < 8; corner++) {
    const int x = corner & 1, y = corner >> 1 & 1, z = corner >> 2;
    const float value = float(hashed(cell + int3(x, y, z), seed) & 0xFFFFu) / 65535.0f;
    total += value * (x ? f.x : 1.0f - f.x) * (y ? f.y : 1.0f - f.y) * (z ? f.z : 1.0f - f.z);
  }
  return total;
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name The body
 * \{ */

struct Body {
  /** Length of the band, in half widths. */
  float span;
  /** Largest lumps to a half width, and how much longer than high they are. */
  float size, stretch;
  float much, soft, crisp, flat, torn, dense;
  uint32_t seed;
};

/**
 * How far a place is inside the cloud: above 0 within it, and well outside no less than it is.
 * \a at is along, below, before. \a whole: with its small lumps, or its large forms alone.
 */
static float inside(const Body &body, const float3 &at, const bool whole)
{
  const float ends = eased(-0.2f, 1.3f, at.x) * eased(-0.2f, 1.3f, body.span - at.x);
  const float below = std::max(at.y, 0.0f);
  const float beside = at.y * (1.0f + 1.5f * body.flat * below);
  const float room = 1.0f - beside * beside - 1.7f * at.z * at.z - 2.4f * (1.0f - ends);
  /* Nothing is left one and a half half widths beside the line, nor beyond its ends. */
  if (room < -1.25f) {
    return -1.0f;
  }
  /* Lumps are long in depth: or those behind would fill every gap between those before. */
  const float3 p(at.x * body.size / body.stretch, at.y * body.size, at.z * body.size * 0.55f);
  const uint32_t seed = body.seed * 16u;
  const float large = wavy(p * float3(0.45f, 0.6f, 0.4f), seed + 1) - 0.5f;
  const float middle = wavy(p * float3(1.1f, 1.2f, 0.9f) + float3(3.0f, 0.0f, 0.0f), seed + 2) -
                       0.5f;
  const float bend = wavy(p * float3(0.5f, 0.5f, 0.4f) + float3(9.0f, 0.0f, 0.0f), seed + 3) -
                     0.5f;
  const float3 w(p.x + 0.5f * large, p.y + 0.5f * bend, p.z);
  float deep = 0.55f * room + 1.5f * large + 0.9f * middle + 1.4f * (body.much - 0.55f) - 0.34f;
  /* It closes before the cut above, however much of it there is: cut through, it would show a
   * sheet as thin as paper there. */
  deep -= 2.6f *
          eased(std::clamp(0.35f + 1.2f * large + 0.9f * middle, 0.0f, 0.85f), 1.25f, -room);
  /* Its edge breaks up in some places and stays round and soft in others: crumbs all along it hide
   * its large forms. */
  const float broken = body.crisp *
                       eased(0.32f, 0.72f, wavy(p * float3(0.8f) + float3(5.0f), seed + 9));
  /* Each size of lumps can still add half its share: far from the edge they change nothing. */
  static constexpr float mean = 0.48f;
  deep += 1.25f * (lumps(w, seed + 4) - mean);
  if (deep < -0.8f) {
    return deep + 0.6f;
  }
  deep += (0.34f + 0.34f * broken) * (lumps(w * 2.2f, seed + 5) - mean);
  if (deep < -0.45f) {
    return deep + 0.3f;
  }
  if (!whole) {
    return deep;
  }
  /* Its foot has no edge but melts away. */
  const float foot = 1.0f - 0.72f * eased(-0.15f, 0.65f, at.y);
  const float softer = (0.34f + 0.66f * std::min(1.5f * broken, 1.0f)) * foot;
  if (deep > 0.9f) {
    return deep * softer;
  }
  /* Small lumps lean with the wind that made them: on straight axes they look poured. */
  const float lean = wavy(w * float3(2.3f, 2.9f, 2.3f), seed + 10) - 0.5f;
  const float3 v(w.x + 0.30f * lean, w.y - 0.22f * lean, w.z);
  deep += (0.16f + 0.34f * broken) * (lumps(v * 4.7f, seed + 6) - mean);
  if (deep > -0.35f && deep < 0.7f) {
    /* Heaped above, frayed below. */
    const float low = eased(-0.35f, 0.7f, at.y);
    const float ragged = body.torn * (0.06f + 1.6f * low * low);
    deep += (0.09f + 0.24f * broken) * (lumps(v * 10.0f, seed + 7) - mean);
    deep += (0.035f + 0.135f * broken) * (lumps(v * 21.0f, seed + 11) - mean);
    /* Threads that hang out of it, long along it. */
    const float thread = wavy(float3(v.x * 5.0f + 2.0f * lean, v.y * 17.0f, v.z * 9.0f),
                              seed + 8) +
                         0.5f * wavy(float3(v.x * 12.0f, v.y * 37.0f, v.z * 19.0f), seed + 12) -
                         0.75f;
    deep += 0.55f * ragged * thread;
  }
  return deep * softer;
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Light in it
 * \{ */

/** Values on a net over the picture, a node every \a each texels, in layers from back to front. */
struct Net {
  int columns, rows, each;

  int64_t node(const int column, const int row) const
  {
    return int64_t(row) * columns + column;
  }

  float layer_of(const float z) const
  {
    return (z + REACH) / (2.0f * REACH) * float(LAYERS) - 0.5f;
  }

  static float depth_of(const int layer)
  {
    return -REACH + 2.0f * REACH * (float(layer) + 0.5f) / float(LAYERS);
  }

  template<typename T> T between(const Span<T> values, const float x, const float y) const
  {
    const float c = std::clamp(x / float(each), 0.0f, float(columns) - 1.001f);
    const float r = std::clamp(y / float(each), 0.0f, float(rows) - 1.001f);
    const int c0 = int(c), r0 = int(r);
    const float fc = c - float(c0), fr = r - float(r0);
    const int64_t at = this->node(c0, r0);
    return (1.0f - fr) * ((1.0f - fc) * values[at] + fc * values[at + 1]) +
           fr * ((1.0f - fc) * values[at + columns] + fc * values[at + columns + 1]);
  }

  /** At a place in the body. \a beyond: what there is outside the net, or its edge goes on. */
  float within(const Span<float> values, float x, float y, float z, const bool beyond) const
  {
    x /= float(each);
    y /= float(each);
    z = this->layer_of(z);
    const float last_c = float(columns) - 1.001f, last_r = float(rows) - 1.001f;
    const float last_z = float(LAYERS) - 1.001f;
    if (beyond &&
        !(x >= 0.0f && y >= 0.0f && z >= 0.0f && x <= last_c && y <= last_r && z <= last_z))
    {
      return 0.0f;
    }
    x = std::clamp(x, 0.0f, last_c);
    y = std::clamp(y, 0.0f, last_r);
    z = std::clamp(z, 0.0f, last_z);
    const int c0 = int(x), r0 = int(y), z0 = int(z);
    const float fc = x - float(c0), fr = y - float(r0), fz = z - float(z0);
    float total = 0.0f;
    for (int corner = 0; corner < 4; corner++) {
      const int c = corner & 1, r = corner >> 1;
      const float *layers = &values[this->node(c0 + c, r0 + r) * LAYERS + z0];
      total += (c ? fc : 1.0f - fc) * (r ? fr : 1.0f - fr) *
               ((1.0f - fz) * layers[0] + fz * layers[1]);
    }
    return total;
  }
};

static void cloud_light(MutableSpan<float3> out,
                        const int width,
                        const int height,
                        const Net &net,
                        const Span<float3> places,
                        const Span<float3> suns,
                        const Body &body)
{
  const int64_t nodes = int64_t(net.columns) * net.rows;
  Array<float> thick(nodes * LAYERS), to_sun(nodes * LAYERS), to_sky(nodes * LAYERS);
  /* The nearest and the farthest layer with anything in it. */
  Array<int2> filled(nodes);
  threading::parallel_for(IndexRange(nodes), 64, [&](const IndexRange range) {
    for (const int64_t n : range) {
      int2 &fill = filled[n];
      fill = int2(LAYERS, -1);
      for (int layer = 0; layer < LAYERS; layer++) {
        const float deep = inside(
            body, float3(places[n].x, places[n].y, Net::depth_of(layer)), false);
        thick[n * LAYERS + layer] = eased(0.0f, 1.5f * body.soft, deep);
        /* Small lumps stick out farther than the large forms, and so can what lies between nodes.
         */
        if (deep > -0.4f) {
          fill.x = std::min(fill.x, layer);
          fill.y = layer;
        }
      }
    }
  });
  threading::parallel_for(IndexRange(nodes), 64, [&](const IndexRange range) {
    static constexpr float sunward[] = {
        0.03f, 0.07f, 0.13f, 0.21f, 0.32f, 0.47f, 0.68f, 0.95f, 1.3f};
    static constexpr float upward[] = {0.06f, 0.15f, 0.3f, 0.55f, 0.9f};
    for (const int64_t n : range) {
      const float x = float(n % net.columns * net.each), y = float(n / net.columns * net.each);
      const float half = places[n].z;
      const float3 &sun = suns[n];
      for (int layer = 0; layer < LAYERS; layer++) {
        const float z = Net::depth_of(layer);
        float before = 0.0f, over = 0.0f, last = 0.0f;
        for (const float far : sunward) {
          before += (far - last) * net.within(thick,
                                              x + sun.x * far * half,
                                              y - sun.y * far * half,
                                              z + sun.z * far,
                                              true);
          last = far;
        }
        last = 0.0f;
        for (const float far : upward) {
          over += (far - last) * net.within(thick, x, y - far * half, z + 0.3f * far, true);
          last = far;
        }
        to_sun[n * LAYERS + layer] = before;
        to_sky[n * LAYERS + layer] = over;
      }
    }
  });

  /* What a wide neighbourhood has before it. A painter gathers the light on the side of the sun:
   * where it finds a gap deep in the shade, its patch there reads as a stain. */
  Array<float> around = to_sun;
  {
    float half = 0.0f;
    for (const float3 &place : places) {
      half += place.z / float(nodes);
    }
    const int wide = std::max(int(0.24f * half / float(net.each) + 0.5f), 1);
    Array<float> from(around.size());
    for (const int turn : IndexRange(4)) {
      std::swap(from, around);
      const bool across = turn % 2 == 0;
      const int lines = across ? net.rows : net.columns, along = across ? net.columns : net.rows;
      const int64_t next = across ? 1 : net.columns;
      threading::parallel_for(IndexRange(lines), 8, [&](const IndexRange range) {
        for (const int line : range) {
          const int64_t begin = int64_t(line) * (across ? net.columns : 1);
          for (const int layer : IndexRange(LAYERS)) {
            const auto value = [&](const int i) {
              return from[(begin + std::clamp(i, 0, along - 1) * next) * LAYERS + layer];
            };
            float total = 0.0f;
            for (int i = -wide; i <= wide; i++) {
              total += value(i);
            }
            for (const int i : IndexRange(along)) {
              around[(begin + i * next) * LAYERS + layer] = total / float(2 * wide + 1);
              total += value(i + wide + 1) - value(i - wide);
            }
          }
        }
      });
    }
  }

  static constexpr float step = 2.0f * REACH / float(STEPS), fine = step / float(FINE);
  /* How deep a place is changes at most about this much faster than the place, lumps and all. */
  const float reach = 1.0f / (5.0f * std::max(body.size, 0.5f));
  threading::parallel_for(IndexRange(height), 4, [&](const IndexRange range) {
    for (const int64_t row : range) {
      for (const int64_t column : IndexRange(width)) {
        float3 &texel = out[row * width + column];
        texel = float3(0.0f);
        const int c = std::min(int(column) / net.each, net.columns - 2);
        const int r = std::min(int(row) / net.each, net.rows - 2);
        int first = LAYERS, last = -1;
        for (const int64_t n :
             {net.node(c, r), net.node(c + 1, r), net.node(c, r + 1), net.node(c + 1, r + 1)})
        {
          first = std::min(first, filled[n].x);
          last = std::max(last, filled[n].y);
        }
        if (last < first) {
          continue;
        }
        const float x = float(column), y = float(row);
        const float3 place = net.between(places, x, y);
        /* Another start for each texel: layers would show as steps. */
        const float start = float(hashed(int3(int(column), int(row), 0), 9) & 1023u) / 1023.0f;
        const float near = Net::depth_of(last + 1), away = Net::depth_of(first - 1);
        const float3 sun = net.between(suns, x, y);
        float left = 1.0f, lit = 0.0f, sky = 0.0f, formed = -1.0f, told = 1.0f;
        /* Outside it goes on in strides, longer ones where the body is far. Where one ends within
         * it, back to where the stride began and on in small steps: how far in the first look
         * falls would differ from texel to texel, and show as grain. */
        float stride = fine, small_until = near;
        for (float z = near - start * fine; z > away && left > 0.01f;) {
          const float deep = inside(body, float3(place.x, place.y, z), true);
          const float filled_here = eased(0.0f, body.soft, deep);
          if (filled_here <= 0.0f) {
            stride = z > small_until ? fine : std::clamp(-deep * reach, fine, 8.0f * step);
            z -= stride;
            continue;
          }
          if (stride > fine) {
            small_until = z;
            z += stride - fine;
            stride = fine;
            continue;
          }
          const float taken = left * (1.0f - std::exp(-filled_here * body.dense * fine));
          /* Its small forms have a side to the sun: how much less of it there is a little that
           * way. */
          if (formed < 0.0f || left < told - 0.2f) {
            static constexpr float off = 0.055f;
            const float3 there = net.between(
                places, x + sun.x * off * place.z, y - sun.y * off * place.z);
            const float less = deep -
                               inside(body, float3(there.x, there.y, z + sun.z * off), true);
            const float face = std::clamp(0.5f + 1.1f * less, 0.0f, 1.0f);
            formed = formed < 0.0f ? face : 0.5f * (formed + face);
            told = left;
          }
          /* Light that comes straight, and what has been thrown about in the cloud once and many
           * times, which goes deeper. */
          const float before = body.dense *
                               std::max(net.within(to_sun, x, y, z, false),
                                        GATHERED * net.within(around, x, y, z, false));
          const float over = body.dense * net.within(to_sky, x, y, z, false);
          lit += taken * ((0.45f + 0.55f * formed) * 0.66f * std::exp(-0.50f * before) +
                          (0.6f + 0.4f * formed) * 0.24f * std::exp(-0.14f * before) +
                          0.10f * std::exp(-0.04f * before));
          sky += taken * std::exp(-0.16f * over);
          left -= taken;
          z -= fine;
        }
        const float cover = 1.0f - left;
        if (cover > 1e-4f) {
          /* Many small shares: together they can come out a hair above the whole. */
          texel = float3(cover, std::min(lit / cover, 1.0f), std::min(sky / cover, 1.0f));
        }
      }
    }
  });
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Python
 * \{ */

PyDoc_STRVAR(
    /* Wrap. */
    py_cloud_light_doc,
    ".. function:: cloud_light(width, height, each, places, suns, *, span, size=1.6, stretch=1.2, "
    "much=0.6, soft=0.12, crisp=0.6, flat=0.8, torn=0.5, dense=16.0, seed=0)\n"
    "\n"
    "   A cloud with a body, and the light in it: a thick band along a line, heaped up and eaten\n"
    "   into by lumps of six sizes. Rows run in parallel.\n"
    "\n"
    "   ``places`` and ``suns`` stand on a net with a node every ``each`` texels from the first "
    "on:\n"
    "   ``width // each + 2`` nodes in each of ``height // each + 2`` rows, float32, 3 per node.\n"
    "\n"
    "   :arg places: How far along the line, how far beside it (below: above 0; both in half\n"
    "      widths of the band there), and how many texels that half width is.\n"
    "   :arg suns: The way to the sun: right, up and towards the viewer, at most 1 long.\n"
    "   :arg span: How long the band is, in half widths.\n"
    "   :arg size: How many of the largest lumps go to a half width.\n"
    "   :arg stretch: How much longer than high they are.\n"
    "   :arg much: 0 scraps, 1 closed.\n"
    "   :arg soft: How far its edge takes to get thick.\n"
    "   :arg crisp: How much of its edge breaks up into small lumps, 0 to 1.\n"
    "   :arg flat: How much its foot is cut off, 0 to 1.\n"
    "   :arg torn: How frayed its foot is, 0 to 1.\n"
    "   :arg dense: How much of the light a half width of it takes.\n"
    "   :return: Float32, 3 per texel: how much it covers, how much sunlight reaches what one\n"
    "      sees there, and how much light of the sky from above; each 0 to 1.\n"
    "   :rtype: bytes\n");
static PyObject *py_cloud_light(PyObject * /*self*/, PyObject *args, PyObject *kw)
{
  int width = 0, height = 0, each = 0, seed = 0;
  PyObject *py_places = nullptr, *py_suns = nullptr;
  Body body = {0.0f, 1.6f, 1.2f, 0.6f, 0.12f, 0.6f, 0.8f, 0.5f, 16.0f, 0};
  body.span = -1.0f;
  static const char *kwlist[] = {"width",
                                 "height",
                                 "each",
                                 "places",
                                 "suns",
                                 "span",
                                 "size",
                                 "stretch",
                                 "much",
                                 "soft",
                                 "crisp",
                                 "flat",
                                 "torn",
                                 "dense",
                                 "seed",
                                 nullptr};
  if (!PyArg_ParseTupleAndKeywords(args,
                                   kw,
                                   "iiiOO|$fffffffffi:cloud_light",
                                   const_cast<char **>(kwlist),
                                   &width,
                                   &height,
                                   &each,
                                   &py_places,
                                   &py_suns,
                                   &body.span,
                                   &body.size,
                                   &body.stretch,
                                   &body.much,
                                   &body.soft,
                                   &body.crisp,
                                   &body.flat,
                                   &body.torn,
                                   &body.dense,
                                   &seed))
  {
    return nullptr;
  }
  if (width < 1 || height < 1 || width > MAX_SIDE || height > MAX_SIDE ||
      int64_t(width) * height > MAX_TEXELS)
  {
    return value_error("width and height must be 1 to %d and at most %lld texels, got %d x %d",
                       MAX_SIDE,
                       (long long)MAX_TEXELS,
                       width,
                       height);
  }
  if (each < 1 || each > 1024) {
    return value_error("each must be 1 to 1024, got %d", each);
  }
  const Net net = {width / each + 2, height / each + 2, each};
  const int64_t nodes = int64_t(net.columns) * net.rows;
  if (nodes > MAX_NODES) {
    return value_error("a node every %d texels makes more than %lld nodes: take a larger each",
                       each,
                       (long long)MAX_NODES);
  }
  const struct {
    const char *name;
    float value, low, high;
  } limits[] = {{"span", body.span, 0.0f, 1e4f},
                {"size", body.size, 0.05f, 50.0f},
                {"stretch", body.stretch, 0.1f, 20.0f},
                {"much", body.much, 0.0f, 1.0f},
                {"soft", body.soft, 0.005f, 2.0f},
                {"crisp", body.crisp, 0.0f, 1.0f},
                {"flat", body.flat, 0.0f, 1.0f},
                {"torn", body.torn, 0.0f, 1.0f},
                {"dense", body.dense, 0.01f, 1000.0f}};
  for (const auto &limit : limits) {
    if (!(limit.value >= limit.low && limit.value <= limit.high)) {
      return value_error("%s must be %g to %g, got %g",
                         limit.name,
                         double(limit.low),
                         double(limit.high),
                         double(limit.value));
    }
  }
  body.seed = uint32_t(seed);
  PyBuf places_buf, suns_buf;
  if (!places_buf.acquire(py_places, 'f', nodes * 3, "places") ||
      !suns_buf.acquire(py_suns, 'f', nodes * 3, "suns"))
  {
    return nullptr;
  }
  const Span<float3> places = places_buf.span<float>().take_front(nodes * 3).cast<float3>();
  const Span<float3> suns = suns_buf.span<float>().take_front(nodes * 3).cast<float3>();
  for (const int64_t n : IndexRange(nodes)) {
    if (!(std::abs(places[n].x) < 1e5f && std::abs(places[n].y) < 1e5f && places[n].z > 0.0f &&
          places[n].z < 1e6f))
    {
      return value_error("places must be finite, with half widths above 0");
    }
    if (!(std::abs(suns[n].x) <= 1.01f && std::abs(suns[n].y) <= 1.01f &&
          std::abs(suns[n].z) <= 1.01f))
    {
      return value_error("suns must be directions at most 1 long");
    }
  }
  Array<float3> out(int64_t(width) * height);
  Py_BEGIN_ALLOW_THREADS;
  cloud_light(out, width, height, net, places, suns, body);
  Py_END_ALLOW_THREADS;
  return bytes_from(out.as_span());
}

/** \} */

#ifdef __GNUC__
#  pragma GCC diagnostic push
#  pragma GCC diagnostic ignored "-Wcast-function-type"
#endif

PyMethodDef cloud_methods[] = {
    {"cloud_light", (PyCFunction)py_cloud_light, METH_VARARGS | METH_KEYWORDS, py_cloud_light_doc},
    {nullptr, nullptr, 0, nullptr},
};

#ifdef __GNUC__
#  pragma GCC diagnostic pop
#endif

}  // namespace blender::agent
