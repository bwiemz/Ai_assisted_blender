/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup pyagent
 *
 * Terrain kernels for `agent.terrain`: droplet hydraulic erosion, thermal (talus) erosion and
 * D8 flow accumulation over depression-filled heights. A heightfield is a row-major float32
 * buffer of `height` rows of `width` cells, `cell_size` metres apart, holding heights in metres.
 */

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <queue>
#include <utility>
#include <vector>

#include "BLI_array.hh"
#include "BLI_math_constants.hh"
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
/** 8192 x 8192 cells: a float32 heightfield of this size is 256 MiB. */
static constexpr int64_t MAX_CELLS = int64_t(1) << 26;
/**
 * Work limits of one call, in droplet steps x brush cells and in thermal iterations x cells: about
 * two minutes on 16 threads. The kernels run with the GIL released and cannot be interrupted.
 */
static constexpr double HYDRAULIC_MAX_WORK = 1e12;
static constexpr double THERMAL_MAX_WORK = 2e10;

static bool check_size(const int width, const int height)
{
  if (width < 2 || height < 2 || width > MAX_SIDE || height > MAX_SIDE) {
    value_error("width and height must be 2 to %d, got %d x %d", MAX_SIDE, width, height);
    return false;
  }
  if (int64_t(width) * height > MAX_CELLS) {
    value_error("%d x %d is more than %lld cells", width, height, (long long)MAX_CELLS);
    return false;
  }
  return true;
}

static bool finite_in(const double value, const double lo, const double hi, const char *arg_name)
{
  if (!std::isfinite(value) || value < lo || value > hi) {
    value_error("%s must be %g to %g, got %g", arg_name, lo, hi, value);
    return false;
  }
  return true;
}

/** Acquire the heights: exactly `width * height` finite float32 values. */
static bool acquire_heights(PyBuf &buf, PyObject *obj, const int64_t cells, const bool writable)
{
  if (!buf.acquire(obj, 'f', -1, "heights", writable)) {
    return false;
  }
  if (buf.size() != cells) {
    value_error("heights: expected %lld float32 values (width x height), got %lld",
                (long long)cells,
                (long long)buf.size());
    return false;
  }
  const Span<float> values = buf.span<float>();
  if (!std::all_of(values.begin(), values.end(), [](const float v) { return std::isfinite(v); })) {
    value_error("heights must all be finite");
    return false;
  }
  return true;
}

/** The 8 neighbours of a cell and their distances in cells. */
static constexpr std::array<int2, 8> NEIGHBOURS = {int2(-1, -1),
                                                   int2(0, -1),
                                                   int2(1, -1),
                                                   int2(-1, 0),
                                                   int2(1, 0),
                                                   int2(-1, 1),
                                                   int2(0, 1),
                                                   int2(1, 1)};
static constexpr std::array<float, 8> NEIGHBOUR_DISTANCE = {
    float(M_SQRT2), 1.0f, float(M_SQRT2), 1.0f, 1.0f, float(M_SQRT2), 1.0f, float(M_SQRT2)};

/** SplitMix64: small, fast and the same on every platform. */
struct Rng {
  uint64_t state;

  explicit Rng(const uint64_t seed) : state(seed) {}

  uint64_t next()
  {
    uint64_t z = (state += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
  }

  /** Uniform in [0, 1). */
  float uniform()
  {
    return float(this->next() >> 40) * (1.0f / 16777216.0f);
  }
};

static uint64_t mix_seed(const uint64_t a, const uint64_t b, const uint64_t c)
{
  Rng rng(a * 0x2545f4914f6cdd1dull ^ b * 0x9e3779b97f4a7c15ull ^ c * 0xd1b54a32d192ed03ull);
  return rng.next();
}

static PyObject *float_bytes(const Span<float> values)
{
  return bytes_from(values);
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Hydraulic erosion
 *
 * Droplets (after Hans Theobald Beyer, 2015) roll down the bilinear surface with some inertia,
 * picking up sediment where they can carry more than they hold and dropping it where they slow
 * down or climb. All of it runs in cell units: heights are divided by the cell size first, so
 * the settings mean the same at any resolution and scaling heights and cell size together scales
 * the result.
 * \{ */

struct HydraulicSettings {
  int64_t droplets;
  int max_steps;
  int radius;
  float inertia;
  float capacity;
  float min_slope;
  float erode;
  float deposit;
  float evaporate;
  float gravity;
  float friction;
  uint64_t seed;
};

/** Cells within the erosion radius of a node, weighted `radius + 1 - distance`. */
struct Brush {
  Vector<int2> offsets;
  Vector<float> weights;

  explicit Brush(const int radius)
  {
    for (int dy = -radius; dy <= radius; dy++) {
      for (int dx = -radius; dx <= radius; dx++) {
        const float distance = std::sqrt(float(dx * dx + dy * dy));
        if (distance <= float(radius)) {
          offsets.append(int2(dx, dy));
          weights.append(float(radius) + 1.0f - distance);
        }
      }
    }
  }
};

struct HydraulicMaps {
  MutableSpan<float> h; /* Cell units. */
  MutableSpan<float> flow;
  MutableSpan<float> erosion;    /* Cell units. */
  MutableSpan<float> deposition; /* Cell units. */
  int width;
  int height;
};

/** Height and gradient (x, y) of the bilinear surface at a point of the cell at a node. */
static float3 height_gradient(
    const Span<float> h, const int width, const int64_t node, const float u, const float v)
{
  const float h00 = h[node], h10 = h[node + 1], h01 = h[node + width], h11 = h[node + width + 1];
  const float gx = (h10 - h00) * (1.0f - v) + (h11 - h01) * v;
  const float gy = (h01 - h00) * (1.0f - u) + (h11 - h10) * u;
  const float value = h00 * (1.0f - u) * (1.0f - v) + h10 * u * (1.0f - v) + h01 * (1.0f - u) * v +
                      h11 * u * v;
  return float3(value, gx, gy);
}

/** Add \a amount to the 4 corners of a node's cell, bilinearly. */
static void splat(MutableSpan<float> map,
                  const int width,
                  const int64_t node,
                  const float u,
                  const float v,
                  const float amount)
{
  map[node] += amount * (1.0f - u) * (1.0f - v);
  map[node + 1] += amount * u * (1.0f - v);
  map[node + width] += amount * (1.0f - u) * v;
  map[node + width + 1] += amount * u * v;
}

/** Whether a cell is inside the outermost ring, which is the base level and never eroded. */
static bool inside_ring(const HydraulicMaps &m, const int x, const int y)
{
  return x > 0 && y > 0 && x < m.width - 1 && y < m.height - 1;
}

/** Spread \a amount of sediment over the brush around a node (cells inside the ring). */
static void drop_around(HydraulicMaps &m,
                        const Brush &brush,
                        const int node_x,
                        const int node_y,
                        const float u,
                        const float v,
                        const float amount)
{
  if (amount <= 0.0f) {
    return;
  }
  float total = 0.0f;
  for (const int k : brush.offsets.index_range()) {
    if (inside_ring(m, node_x + brush.offsets[k].x, node_y + brush.offsets[k].y)) {
      total += brush.weights[k];
    }
  }
  if (total <= 0.0f) {
    const int64_t node = int64_t(node_y) * m.width + node_x;
    splat(m.h, m.width, node, u, v, amount);
    splat(m.deposition, m.width, node, u, v, amount);
    return;
  }
  for (const int k : brush.offsets.index_range()) {
    const int bx = node_x + brush.offsets[k].x, by = node_y + brush.offsets[k].y;
    if (inside_ring(m, bx, by)) {
      const int64_t i = int64_t(by) * m.width + bx;
      const float add = amount * brush.weights[k] / total;
      m.h[i] += add;
      m.deposition[i] += add;
    }
  }
}

/**
 * Run one droplet from (x, y), inside [0, width - 1) x [0, height - 1). It moves one cell per
 * step, so it touches only cells within `max_steps + radius + 1` of its start.
 *
 * Every change is bounded by the step the droplet takes, so no setting can make the terrain
 * run away: erosion lowers no cell below the height the droplet moves to (droplets dig no pits
 * beside their path), a droplet climbing out of a dip fills it at most up to the step, and one
 * carrying more than it can drops the excess where it arrives, at most up to where it came from.
 * \return The sediment it carried off the map (a droplet that stops on the map drops its load).
 */
static double run_droplet(
    HydraulicMaps &m, const HydraulicSettings &s, const Brush &brush, float x, float y)
{
  float dir_x = 0.0f, dir_y = 0.0f, speed = 1.0f, water = 1.0f, sediment = 0.0f;
  for (int step = 0; step < s.max_steps; step++) {
    const int node_x = int(x), node_y = int(y);
    const int64_t node = int64_t(node_y) * m.width + node_x;
    const float u = x - float(node_x), v = y - float(node_y);
    const float3 here = height_gradient(m.h, m.width, node, u, v);
    dir_x = dir_x * s.inertia - here.y * (1.0f - s.inertia);
    dir_y = dir_y * s.inertia - here.z * (1.0f - s.inertia);
    const float length = std::sqrt(dir_x * dir_x + dir_y * dir_y);
    if (length < 1e-12f) {
      break; /* Flat: the water soaks in where it is. */
    }
    dir_x /= length;
    dir_y /= length;
    splat(m.flow, m.width, node, u, v, water);
    const float new_x = x + dir_x, new_y = y + dir_y;
    if (new_x < 0.0f || new_y < 0.0f || new_x >= float(m.width - 1) ||
        new_y >= float(m.height - 1))
    {
      return double(sediment); /* Carried off the map. */
    }
    const int new_node_x = int(new_x), new_node_y = int(new_y);
    const int64_t new_node = int64_t(new_node_y) * m.width + new_node_x;
    const float new_u = new_x - float(new_node_x), new_v = new_y - float(new_node_y);
    const float new_h = height_gradient(m.h, m.width, new_node, new_u, new_v).x;
    const float dh = new_h - here.x;
    const float capacity = std::max(-dh, s.min_slope) * speed * water * s.capacity;
    if (dh > 0.0f) {
      /* Climbing: fill the dip behind, up to the step. */
      const float amount = std::min(dh, sediment);
      sediment -= amount;
      splat(m.h, m.width, node, u, v, amount);
      splat(m.deposition, m.width, node, u, v, amount);
    }
    else if (sediment > capacity) {
      /* Too much to carry: drop part of the excess where it arrives, up to the step. */
      const float amount = std::min((sediment - capacity) * s.deposit, -dh);
      sediment -= amount;
      splat(m.h, m.width, new_node, new_u, new_v, amount);
      splat(m.deposition, m.width, new_node, new_u, new_v, amount);
    }
    else {
      /* Pick up part of the spare capacity from the cells around, none of them below the
       * height the droplet moves to. The ring of edge cells is the base level and is not
       * eroded: droplets leave over it with their sediment, so nothing would fill a pit there. */
      const float amount = std::min((capacity - sediment) * s.erode, -dh);
      float total = 0.0f;
      for (const int k : brush.offsets.index_range()) {
        if (inside_ring(m, node_x + brush.offsets[k].x, node_y + brush.offsets[k].y)) {
          total += brush.weights[k];
        }
      }
      if (total > 0.0f && amount > 0.0f) {
        float taken = 0.0f;
        for (const int k : brush.offsets.index_range()) {
          const int bx = node_x + brush.offsets[k].x, by = node_y + brush.offsets[k].y;
          if (inside_ring(m, bx, by)) {
            const int64_t i = int64_t(by) * m.width + bx;
            const float take = std::min(amount * brush.weights[k] / total,
                                        std::max(0.0f, m.h[i] - new_h));
            m.h[i] -= take;
            m.erosion[i] += take;
            taken += take;
          }
        }
        sediment += taken;
      }
    }
    /* Gravity speeds a droplet up downhill; friction gives it a terminal speed that grows with
     * the slope, so what it can carry grows with slope and speed as stream power does. */
    speed = std::sqrt(std::max(0.0f, speed * speed - dh * s.gravity)) * (1.0f - s.friction);
    water *= 1.0f - s.evaporate;
    x = new_x;
    y = new_y;
  }
  /* Out of steps or on a flat: the water evaporates and drops what it carries around it. */
  const int node_x = int(x), node_y = int(y);
  drop_around(m, brush, node_x, node_y, x - float(node_x), y - float(node_y), sediment);
  return 0.0;
}

/**
 * Run the droplets in square tiles, each tile's droplets in order with its own random stream.
 * Tiles are coloured 2 x 2 and those of one colour run in parallel: a tile is wider than two
 * droplets' reach, so tiles of one colour never touch the same cells and the result does not
 * depend on the threads. The droplets are spread over several rounds so the map erodes evenly.
 * \return The sediment carried off the map.
 */
static double hydraulic(HydraulicMaps &m, const HydraulicSettings &s)
{
  const Brush brush(s.radius);
  const int reach = s.max_steps + s.radius + 2;
  const int tile = std::max(2 * reach + 2, 32);
  /* Droplets start in [0, width - 1) x [0, height - 1): the last row and column have no cell. */
  const int span_x = m.width - 1, span_y = m.height - 1;
  const int tiles_x = (span_x + tile - 1) / tile, tiles_y = (span_y + tile - 1) / tile;
  const int64_t num_tiles = int64_t(tiles_x) * tiles_y;
  /* Each tile's share of the droplets, by area, rounded so the shares add up exactly. */
  Array<int64_t> quota(num_tiles);
  const double total_area = double(span_x) * span_y;
  double cumulative = 0.0;
  int64_t given = 0;
  for (const int64_t t : IndexRange(num_tiles)) {
    const int tx = int(t % tiles_x), ty = int(t / tiles_x);
    const int w = std::min(tile, span_x - tx * tile), h = std::min(tile, span_y - ty * tile);
    cumulative += double(s.droplets) * w * h / total_area;
    const int64_t upto = t + 1 == num_tiles ? s.droplets : int64_t(std::llround(cumulative));
    quota[t] = upto - given;
    given = upto;
  }
  const int rounds = num_tiles > 1 ? 8 : 1;
  Array<double> left(num_tiles, 0.0);
  Vector<int64_t> members;
  for (int round = 0; round < rounds; round++) {
    for (int phase = 0; phase < 4; phase++) {
      members.clear();
      for (const int64_t t : IndexRange(num_tiles)) {
        if (((t % tiles_x) & 1) == (phase & 1) && ((t / tiles_x) & 1) == (phase >> 1)) {
          members.append(t);
        }
      }
      threading::parallel_for(members.index_range(), 1, [&](const IndexRange range) {
        for (const int64_t k : range) {
          const int64_t t = members[k];
          const int x0 = int(t % tiles_x) * tile, y0 = int(t / tiles_x) * tile;
          const int w = std::min(tile, span_x - x0), h = std::min(tile, span_y - y0);
          const int64_t count = quota[t] * (round + 1) / rounds - quota[t] * round / rounds;
          Rng rng(mix_seed(s.seed, uint64_t(round), uint64_t(t)));
          for (int64_t d = 0; d < count; d++) {
            /* Keep starts strictly inside the half-open range, whatever the rounding. */
            const float x = std::min(float(x0) + rng.uniform() * float(w),
                                     std::nextafter(float(x0 + w), 0.0f));
            const float y = std::min(float(y0) + rng.uniform() * float(h),
                                     std::nextafter(float(y0 + h), 0.0f));
            left[t] += run_droplet(m, s, brush, x, y);
          }
        }
      });
    }
  }
  double total = 0.0;
  for (const double value : left) {
    total += value;
  }
  return total;
}

PyDoc_STRVAR(
    /* Wrap. */
    py_terrain_hydraulic_doc,
    ".. function:: terrain_hydraulic(heights, width, height, *, cell_size=1.0, droplets=0, "
    "max_steps=64, inertia=0.3, capacity=4.0, min_slope=0.01, erode=0.3, deposit=0.3, "
    "evaporate=0.02, gravity=4.0, friction=0.1, radius=3, seed=0)\n"
    "\n"
    "   Erode a heightfield in place with water droplets that roll downhill, carrying sediment\n"
    "   from where they speed up to where they slow down. Each droplet moves one cell per step;\n"
    "   one that stops on the map drops its load there, so heights lose only the sediment\n"
    "   carried off the edges (``sediment_left``). The outermost ring of cells is the base\n"
    "   level: droplets leave over it but do not erode it. Heights are taken in units of\n"
    "   ``cell_size`` internally, so the settings mean the same at any resolution. The same\n"
    "   seed gives the same result on any number of threads.\n"
    "\n"
    "   :arg heights: Writable buffer of ``width * height`` float32 heights in metres, "
    "row-major.\n"
    "   :arg cell_size: Metres between cells.\n"
    "   :arg droplets: How many droplets (0: one per cell). ``droplets * max_steps * (2 *\n"
    "      radius + 1) ** 2`` may be at most 1e12 (minutes of work); the map is split into tiles\n"
    "      ``2 * (max_steps + radius + 2) + 2`` cells wide, processed in parallel, so a map only "
    "a\n"
    "      few tiles wide runs on few threads.\n"
    "   :arg max_steps: Steps a droplet takes at most.\n"
    "   :arg inertia: 0..0.99: how much of its direction a droplet keeps from step to step.\n"
    "   :arg capacity: Sediment a droplet can carry per unit of slope, speed and water.\n"
    "   :arg min_slope: Slope below which a droplet still carries as if this steep.\n"
    "   :arg erode: 0..1: share of its spare capacity a droplet picks up per step.\n"
    "   :arg deposit: 0..1: share of its excess sediment a droplet drops per step.\n"
    "   :arg evaporate: 0..1: share of its water a droplet loses per step.\n"
    "   :arg gravity: How fast droplets gain speed going downhill.\n"
    "   :arg friction: 0..0.99: share of its speed a droplet loses per step.\n"
    "   :arg radius: Cells around a droplet that it erodes (0: its own cell).\n"
    "   :arg seed: Random seed for the droplets' starts.\n"
    "   :return: ``flow`` (water that passed over each cell), ``erosion`` and ``deposition``\n"
    "      (metres taken from and added to each cell), each ``width * height`` float32 bytes,\n"
    "      and ``sediment_left`` (metres of height, summed over cells, carried off the map).\n"
    "   :rtype: dict\n");
static PyObject *py_terrain_hydraulic(PyObject * /*self*/, PyObject *args, PyObject *kw)
{
  PyObject *py_heights = nullptr;
  int width = 0, height = 0, max_steps = 64, radius = 3, seed = 0;
  long long droplets = 0;
  double cell_size = 1.0, inertia = 0.3, capacity = 4.0, min_slope = 0.01, erode = 0.3,
         deposit = 0.3, evaporate = 0.02, gravity = 4.0, friction = 0.1;
  static const char *kwlist[] = {"heights",
                                 "width",
                                 "height",
                                 "cell_size",
                                 "droplets",
                                 "max_steps",
                                 "inertia",
                                 "capacity",
                                 "min_slope",
                                 "erode",
                                 "deposit",
                                 "evaporate",
                                 "gravity",
                                 "friction",
                                 "radius",
                                 "seed",
                                 nullptr};
  if (!PyArg_ParseTupleAndKeywords(args,
                                   kw,
                                   "Oii|$dLiddddddddii:terrain_hydraulic",
                                   const_cast<char **>(kwlist),
                                   &py_heights,
                                   &width,
                                   &height,
                                   &cell_size,
                                   &droplets,
                                   &max_steps,
                                   &inertia,
                                   &capacity,
                                   &min_slope,
                                   &erode,
                                   &deposit,
                                   &evaporate,
                                   &gravity,
                                   &friction,
                                   &radius,
                                   &seed))
  {
    return nullptr;
  }
  if (!check_size(width, height) || !finite_in(cell_size, 1e-6, 1e6, "cell_size") ||
      !finite_in(inertia, 0.0, 0.99, "inertia") || !finite_in(capacity, 0.0, 1e3, "capacity") ||
      !finite_in(min_slope, 0.0, 1e3, "min_slope") || !finite_in(erode, 0.0, 1.0, "erode") ||
      !finite_in(deposit, 0.0, 1.0, "deposit") || !finite_in(evaporate, 0.0, 1.0, "evaporate") ||
      !finite_in(gravity, 0.0, 1e3, "gravity") || !finite_in(friction, 0.0, 0.99, "friction"))
  {
    return nullptr;
  }
  if (droplets < 0 || droplets > (1ll << 31)) {
    return value_error("droplets must be 0 (one per cell) to %lld, got %lld", 1ll << 31, droplets);
  }
  if (max_steps < 1 || max_steps > 4096) {
    return value_error("max_steps must be 1 to 4096, got %d", max_steps);
  }
  if (radius < 0 || radius > 32) {
    return value_error("radius must be 0 to 32, got %d", radius);
  }
  const int64_t cells = int64_t(width) * height;
  const int64_t droplet_count = droplets == 0 ? cells : int64_t(droplets);
  /* The run cannot be interrupted (the GIL is released): refuse one that would take minutes. */
  const double work = double(droplet_count) * max_steps * double(2 * radius + 1) *
                      (2 * radius + 1);
  if (work > HYDRAULIC_MAX_WORK) {
    return value_error(
        "droplets x max_steps x brush cells is %.3g, more than %.0e (minutes of work): use fewer "
        "droplets, steps or a smaller radius, or erode in several calls",
        work,
        HYDRAULIC_MAX_WORK);
  }
  PyBuf heights_buf;
  if (!acquire_heights(heights_buf, py_heights, cells, true)) {
    return nullptr;
  }
  HydraulicSettings settings;
  settings.droplets = droplet_count;
  settings.max_steps = max_steps;
  settings.radius = radius;
  settings.inertia = float(inertia);
  settings.capacity = float(capacity);
  settings.min_slope = float(min_slope);
  settings.erode = float(erode);
  settings.deposit = float(deposit);
  settings.evaporate = float(evaporate);
  settings.gravity = float(gravity);
  settings.friction = float(friction);
  settings.seed = uint64_t(uint32_t(seed));

  MutableSpan<float> heights = heights_buf.mutable_span<float>();
  Array<float> h(cells), flow(cells, 0.0f), erosion(cells, 0.0f), deposition(cells, 0.0f);
  double left = 0.0;
  Py_BEGIN_ALLOW_THREADS;
  const float scale = float(cell_size);
  for (const int64_t i : IndexRange(cells)) {
    h[i] = heights[i] / scale;
  }
  HydraulicMaps maps = {h, flow, erosion, deposition, width, height};
  left = hydraulic(maps, settings) * cell_size;
  for (const int64_t i : IndexRange(cells)) {
    heights[i] = h[i] * scale;
    erosion[i] *= scale;
    deposition[i] *= scale;
  }
  Py_END_ALLOW_THREADS;
  return Py_BuildValue("{sNsNsNsd}",
                       "flow",
                       float_bytes(flow),
                       "erosion",
                       float_bytes(erosion),
                       "deposition",
                       float_bytes(deposition),
                       "sediment_left",
                       left);
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Thermal erosion
 * \{ */

/**
 * Let material slide off slopes steeper than the talus angle until none is left, or for
 * \a iterations steps. Each step, a cell sheds half of (strength x) its largest excess over the
 * talus slope, shared among its lower neighbours by their excess; cells are updated together.
 * Nothing leaves the map. \return The iterations run.
 */
static int thermal(MutableSpan<float> h,
                   const int width,
                   const int height,
                   const float cell_size,
                   const float talus_tan,
                   const int iterations,
                   const float strength,
                   MutableSpan<float> talus,
                   double &r_moved)
{
  const int64_t cells = int64_t(width) * height;
  Array<float> shed(cells), excess_total(cells), next(cells);
  Array<float> row_largest(height);
  std::array<float, 8> drop_limit;
  for (const int k : IndexRange(8)) {
    drop_limit[k] = talus_tan * NEIGHBOUR_DISTANCE[k] * cell_size;
  }
  /* Settled when no cell stands more than this above the talus slope (or float32 rounding of the
   * heights cannot tell). */
  float highest = 0.0f;
  for (const float value : h) {
    highest = std::max(highest, std::abs(value));
  }
  const float tolerance = std::max(1e-5f * cell_size,
                                   8.0f * std::numeric_limits<float>::epsilon() * highest);
  r_moved = 0.0;
  int run = 0;
  for (; run < iterations; run++) {
    threading::parallel_for(IndexRange(height), 16, [&](const IndexRange rows) {
      for (const int y : rows) {
        float row_max = 0.0f;
        for (int x = 0; x < width; x++) {
          const int64_t c = int64_t(y) * width + x;
          float largest = 0.0f, sum = 0.0f;
          for (const int k : IndexRange(8)) {
            const int nx = x + NEIGHBOURS[k].x, ny = y + NEIGHBOURS[k].y;
            if (nx < 0 || ny < 0 || nx >= width || ny >= height) {
              continue;
            }
            const float excess = h[c] - h[int64_t(ny) * width + nx] - drop_limit[k];
            if (excess > 0.0f) {
              sum += excess;
              largest = std::max(largest, excess);
            }
          }
          shed[c] = largest > tolerance ? 0.5f * strength * largest : 0.0f;
          excess_total[c] = sum;
          row_max = std::max(row_max, largest);
        }
        row_largest[y] = row_max;
      }
    });
    if (*std::max_element(row_largest.begin(), row_largest.end()) <= tolerance) {
      break;
    }
    threading::parallel_for(IndexRange(height), 16, [&](const IndexRange rows) {
      for (const int y : rows) {
        for (int x = 0; x < width; x++) {
          const int64_t c = int64_t(y) * width + x;
          float gained = 0.0f;
          for (const int k : IndexRange(8)) {
            const int nx = x + NEIGHBOURS[k].x, ny = y + NEIGHBOURS[k].y;
            if (nx < 0 || ny < 0 || nx >= width || ny >= height) {
              continue;
            }
            const int64_t n = int64_t(ny) * width + nx;
            if (shed[n] <= 0.0f) {
              continue;
            }
            /* From n to c: the opposite direction has the same distance. */
            const float excess = h[n] - h[c] - drop_limit[k];
            if (excess > 0.0f) {
              gained += shed[n] * excess / excess_total[n];
            }
          }
          next[c] = h[c] - shed[c] + gained;
          talus[c] += gained;
        }
      }
    });
    for (const int64_t i : IndexRange(cells)) {
      r_moved += double(shed[i]);
    }
    h.copy_from(next);
  }
  return run;
}

PyDoc_STRVAR(
    /* Wrap. */
    py_terrain_thermal_doc,
    ".. function:: terrain_thermal(heights, width, height, *, cell_size=1.0, talus_angle=35.0, "
    "iterations=50, strength=0.5)\n"
    "\n"
    "   Erode a heightfield in place by letting material slide off slopes steeper than the\n"
    "   talus angle (the angle of repose of scree) onto the cells below, until no slope between\n"
    "   neighbouring cells (diagonals included) is steeper or ``iterations`` run out. Nothing\n"
    "   leaves the map. The same input gives the same result on any number of threads.\n"
    "\n"
    "   :arg heights: Writable buffer of ``width * height`` float32 heights in metres, "
    "row-major.\n"
    "   :arg cell_size: Metres between cells.\n"
    "   :arg talus_angle: Steepest stable slope in degrees, 0 to 89.\n"
    "   :arg iterations: Most steps to run; ``iterations * width * height`` may be at most 2e10.\n"
    "   :arg strength: Over 0 to 1: how much of the excess moves per step.\n"
    "   :return: ``talus`` (``width * height`` float32 bytes: metres of material that came to\n"
    "      rest on each cell), ``iterations`` (steps run: fewer once settled) and ``moved``\n"
    "      (metres of height, summed over cells and steps, that slid).\n"
    "   :rtype: dict\n");
static PyObject *py_terrain_thermal(PyObject * /*self*/, PyObject *args, PyObject *kw)
{
  PyObject *py_heights = nullptr;
  int width = 0, height = 0, iterations = 50;
  double cell_size = 1.0, talus_angle = 35.0, strength = 0.5;
  static const char *kwlist[] = {
      "heights", "width", "height", "cell_size", "talus_angle", "iterations", "strength", nullptr};
  if (!PyArg_ParseTupleAndKeywords(args,
                                   kw,
                                   "Oii|$ddid:terrain_thermal",
                                   const_cast<char **>(kwlist),
                                   &py_heights,
                                   &width,
                                   &height,
                                   &cell_size,
                                   &talus_angle,
                                   &iterations,
                                   &strength))
  {
    return nullptr;
  }
  if (!check_size(width, height) || !finite_in(cell_size, 1e-6, 1e6, "cell_size") ||
      !finite_in(talus_angle, 0.0, 89.0, "talus_angle") ||
      !finite_in(strength, 1e-6, 1.0, "strength"))
  {
    return nullptr;
  }
  if (iterations < 1 || iterations > 1000000) {
    return value_error("iterations must be 1 to 1000000, got %d", iterations);
  }
  if (double(iterations) * width * height > THERMAL_MAX_WORK) {
    return value_error(
        "iterations x cells is %.3g, more than %.0e (minutes of work): use fewer "
        "iterations or erode in several calls",
        double(iterations) * width * height,
        THERMAL_MAX_WORK);
  }
  const int64_t cells = int64_t(width) * height;
  PyBuf heights_buf;
  if (!acquire_heights(heights_buf, py_heights, cells, true)) {
    return nullptr;
  }
  MutableSpan<float> heights = heights_buf.mutable_span<float>();
  Array<float> talus(cells, 0.0f);
  double moved = 0.0;
  int run = 0;
  Py_BEGIN_ALLOW_THREADS;
  run = thermal(heights,
                width,
                height,
                float(cell_size),
                float(std::tan(talus_angle * M_PI / 180.0)),
                iterations,
                float(strength),
                talus,
                moved);
  Py_END_ALLOW_THREADS;
  return Py_BuildValue("{sNsisd}", "talus", float_bytes(talus), "iterations", run, "moved", moved);
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Flow accumulation
 * \{ */

/**
 * Multiple flow directions (Freeman 1991, Holmgren 1994): each cell shares its area among all
 * its lower neighbours by ``(slope / steepest slope) ^ exponent``, cells taken once every higher
 * neighbour has given its share.
 */
static void spread_downstream(const Span<double> filled,
                              const int width,
                              const int height,
                              const double exponent,
                              MutableSpan<double> r_area)
{
  const int64_t cells = int64_t(width) * height;
  auto lower = [&](const int64_t c, const int x, const int y, const int k, int64_t &r_n) {
    const int nx = x + NEIGHBOURS[k].x, ny = y + NEIGHBOURS[k].y;
    if (nx < 0 || ny < 0 || nx >= width || ny >= height) {
      return false;
    }
    r_n = int64_t(ny) * width + nx;
    return filled[r_n] < filled[c];
  };
  /* How many higher neighbours give to each cell. */
  Array<uint8_t> upstream(cells, 0);
  threading::parallel_for(IndexRange(height), 64, [&](const IndexRange rows) {
    for (const int y : rows) {
      for (int x = 0; x < width; x++) {
        const int64_t c = int64_t(y) * width + x;
        for (const int k : IndexRange(8)) {
          const int nx = x + NEIGHBOURS[k].x, ny = y + NEIGHBOURS[k].y;
          if (nx >= 0 && ny >= 0 && nx < width && ny < height &&
              filled[int64_t(ny) * width + nx] > filled[c])
          {
            upstream[c]++;
          }
        }
      }
    }
  });
  r_area.fill(1.0);
  Vector<int64_t> ready;
  for (const int64_t c : IndexRange(cells)) {
    if (upstream[c] == 0) {
      ready.append(c);
    }
  }
  while (!ready.is_empty()) {
    const int64_t c = ready.pop_last();
    const int x = int(c % width), y = int(c / width);
    std::array<double, 8> slope{};
    std::array<int64_t, 8> next{};
    double steepest = 0.0;
    for (const int k : IndexRange(8)) {
      if (lower(c, x, y, k, next[k])) {
        slope[k] = (filled[c] - filled[next[k]]) / double(NEIGHBOUR_DISTANCE[k]);
        steepest = std::max(steepest, slope[k]);
      }
      else {
        next[k] = -1;
      }
    }
    std::array<double, 8> weight{};
    double total = 0.0;
    if (steepest > 0.0) {
      for (const int k : IndexRange(8)) {
        if (next[k] >= 0) {
          weight[k] = std::pow(slope[k] / steepest, exponent);
          total += weight[k];
        }
      }
    }
    for (const int k : IndexRange(8)) {
      if (next[k] < 0) {
        continue;
      }
      if (total > 0.0) {
        r_area[next[k]] += r_area[c] * (weight[k] / total);
      }
      if (--upstream[next[k]] == 0) {
        ready.append(next[k]);
      }
    }
  }
}

/**
 * The heights with their depressions filled (Priority-Flood+epsilon; Barnes, Lehman and Mulla
 * 2014), in double precision, so every cell has a strictly lower neighbour on the way to the
 * map's edge.
 */
static void fill_depressions(const Span<float> h,
                             const int width,
                             const int height,
                             MutableSpan<double> filled)
{
  const int64_t cells = int64_t(width) * height;
  Array<bool> closed(cells, false);
  using Entry = std::pair<double, int64_t>;
  std::priority_queue<Entry, std::vector<Entry>, std::greater<>> open;
  std::queue<int64_t> pit;
  for (int y = 0; y < height; y++) {
    for (int x = 0; x < width; x++) {
      if (x == 0 || y == 0 || x == width - 1 || y == height - 1) {
        const int64_t i = int64_t(y) * width + x;
        filled[i] = double(h[i]);
        closed[i] = true;
        open.emplace(filled[i], i);
      }
    }
  }
  while (!open.empty() || !pit.empty()) {
    int64_t c;
    if (!pit.empty()) {
      c = pit.front();
      pit.pop();
    }
    else {
      c = open.top().second;
      open.pop();
    }
    const int cx = int(c % width), cy = int(c / width);
    const double raised = std::nextafter(filled[c], std::numeric_limits<double>::infinity());
    for (const int k : IndexRange(8)) {
      const int nx = cx + NEIGHBOURS[k].x, ny = cy + NEIGHBOURS[k].y;
      if (nx < 0 || ny < 0 || nx >= width || ny >= height) {
        continue;
      }
      const int64_t n = int64_t(ny) * width + nx;
      if (closed[n]) {
        continue;
      }
      closed[n] = true;
      if (double(h[n]) <= raised) {
        filled[n] = raised;
        pit.push(n);
      }
      else {
        filled[n] = double(h[n]);
        open.emplace(filled[n], n);
      }
    }
  }
}

/** Each cell's steepest lower neighbour of eight (D8), -1 for a cell that has none. */
static void steepest_receivers(const Span<double> filled,
                               const int width,
                               const int height,
                               MutableSpan<int64_t> r_receiver)
{
  r_receiver.fill(-1);
  threading::parallel_for(IndexRange(height), 64, [&](const IndexRange rows) {
    for (const int y : rows) {
      for (int x = 0; x < width; x++) {
        const int64_t c = int64_t(y) * width + x;
        double steepest = 0.0;
        for (const int k : IndexRange(8)) {
          const int nx = x + NEIGHBOURS[k].x, ny = y + NEIGHBOURS[k].y;
          if (nx < 0 || ny < 0 || nx >= width || ny >= height) {
            continue;
          }
          const int64_t n = int64_t(ny) * width + nx;
          const double slope = (filled[c] - filled[n]) / double(NEIGHBOUR_DISTANCE[k]);
          if (slope > steepest) {
            steepest = slope;
            r_receiver[c] = n;
          }
        }
      }
    }
  });
}

/** Sum areas (in cells) downstream, each cell once all of its upstream cells are done. */
static void sum_downstream(const Span<int64_t> receiver, MutableSpan<double> r_area)
{
  Array<int> upstream(receiver.size(), 0);
  for (const int64_t r : receiver) {
    if (r >= 0) {
      upstream[r]++;
    }
  }
  r_area.fill(1.0);
  Vector<int64_t> ready;
  for (const int64_t c : receiver.index_range()) {
    if (upstream[c] == 0) {
      ready.append(c);
    }
  }
  while (!ready.is_empty()) {
    const int64_t c = ready.pop_last();
    const int64_t r = receiver[c];
    if (r < 0) {
      continue;
    }
    r_area[r] += r_area[c];
    if (--upstream[r] == 0) {
      ready.append(r);
    }
  }
}

/**
 * The area draining through each cell, in cells (itself included): depressions are filled
 * (#fill_depressions), then each cell drains to its steepest lower neighbour (D8; or to all
 * lower ones when ``exponent > 0``, see #spread_downstream) and areas are summed downstream.
 */
static void flow_accumulation(const Span<float> h,
                              const int width,
                              const int height,
                              const double exponent,
                              MutableSpan<double> r_area)
{
  Array<double> filled(h.size());
  fill_depressions(h, width, height, filled);
  if (exponent > 0.0) {
    spread_downstream(filled, width, height, exponent, r_area);
    return;
  }
  Array<int64_t> receiver(h.size());
  steepest_receivers(filled, width, height, receiver);
  sum_downstream(receiver, r_area);
}

PyDoc_STRVAR(
    /* Wrap. */
    py_terrain_flow_doc,
    ".. function:: terrain_flow(heights, width, height, *, cell_size=1.0, exponent=0.0)\n"
    "\n"
    "   Flow accumulation: the area that drains through each cell. Depressions are filled first\n"
    "   (Priority-Flood+epsilon, without changing the heights passed in), so all water reaches\n"
    "   the edge of the map. Rivers are the cells with the most area upstream.\n"
    "\n"
    "   :arg heights: ``width * height`` float32 heights in metres, row-major.\n"
    "   :arg cell_size: Metres between cells.\n"
    "   :arg exponent: 0 for D8: each cell drains to its steepest lower neighbour of eight, so\n"
    "      flow on open slopes runs in lines. Above 0 (to 20), multiple flow directions: each\n"
    "      cell shares its water among all lower neighbours by slope to this power, so it "
    "spreads\n"
    "      over open slopes and gathers in valleys; 1 spreads widely, 4 to 8 keeps channels\n"
    "      sharp.\n"
    "   :return: ``width * height`` float32 values: square metres draining through each cell,\n"
    "      its own included.\n"
    "   :rtype: bytes\n");
static PyObject *py_terrain_flow(PyObject * /*self*/, PyObject *args, PyObject *kw)
{
  PyObject *py_heights = nullptr;
  int width = 0, height = 0;
  double cell_size = 1.0, exponent = 0.0;
  static const char *kwlist[] = {"heights", "width", "height", "cell_size", "exponent", nullptr};
  if (!PyArg_ParseTupleAndKeywords(args,
                                   kw,
                                   "Oii|$dd:terrain_flow",
                                   const_cast<char **>(kwlist),
                                   &py_heights,
                                   &width,
                                   &height,
                                   &cell_size,
                                   &exponent))
  {
    return nullptr;
  }
  if (!check_size(width, height) || !finite_in(cell_size, 1e-6, 1e6, "cell_size") ||
      !finite_in(exponent, 0.0, 20.0, "exponent"))
  {
    return nullptr;
  }
  const int64_t cells = int64_t(width) * height;
  PyBuf heights_buf;
  if (!acquire_heights(heights_buf, py_heights, cells, false)) {
    return nullptr;
  }
  const Span<float> heights = heights_buf.span<float>();
  Array<double> area(cells);
  Array<float> result(cells);
  Py_BEGIN_ALLOW_THREADS;
  flow_accumulation(heights, width, height, exponent, area);
  const double cell_area = cell_size * cell_size;
  for (const int64_t i : IndexRange(cells)) {
    result[i] = float(area[i] * cell_area);
  }
  Py_END_ALLOW_THREADS;
  return float_bytes(result);
}

PyDoc_STRVAR(
    /* Wrap. */
    py_terrain_drainage_doc,
    ".. function:: terrain_drainage(heights, width, height, *, cell_size=1.0)\n"
    "\n"
    "   How water leaves the map: the level it fills every depression to before it spills\n"
    "   (Priority-Flood), the neighbour each cell drains to over that surface (D8) and the area\n"
    "   draining through it. Lakes are the cells filled above their height; rivers follow the\n"
    "   receivers down from cell to cell to the edge of the map.\n"
    "\n"
    "   :arg heights: ``width * height`` float32 heights in metres, row-major.\n"
    "   :arg cell_size: Metres between cells.\n"
    "   :return: {``filled``: float32 metres, ``receiver``: int32 cell indices (-1 where water\n"
    "      leaves the map), ``area``: float32 square metres}, each ``width * height`` values.\n"
    "   :rtype: dict[str, bytes]\n");
static PyObject *py_terrain_drainage(PyObject * /*self*/, PyObject *args, PyObject *kw)
{
  PyObject *py_heights = nullptr;
  int width = 0, height = 0;
  double cell_size = 1.0;
  static const char *kwlist[] = {"heights", "width", "height", "cell_size", nullptr};
  if (!PyArg_ParseTupleAndKeywords(args,
                                   kw,
                                   "Oii|$d:terrain_drainage",
                                   const_cast<char **>(kwlist),
                                   &py_heights,
                                   &width,
                                   &height,
                                   &cell_size))
  {
    return nullptr;
  }
  if (!check_size(width, height) || !finite_in(cell_size, 1e-6, 1e6, "cell_size")) {
    return nullptr;
  }
  const int64_t cells = int64_t(width) * height;
  PyBuf heights_buf;
  if (!acquire_heights(heights_buf, py_heights, cells, false)) {
    return nullptr;
  }
  const Span<float> heights = heights_buf.span<float>();
  Array<float> r_filled(cells), r_area(cells);
  Array<int> r_receiver(cells);
  Py_BEGIN_ALLOW_THREADS;
  Array<double> filled(cells);
  fill_depressions(heights, width, height, filled);
  Array<int64_t> receiver(cells);
  steepest_receivers(filled, width, height, receiver);
  for (const int64_t i : IndexRange(cells)) {
    r_filled[i] = float(filled[i]);
    r_receiver[i] = int(receiver[i]);
  }
  Array<double> &area = filled; /* The levels are copied out: the areas can use their memory. */
  sum_downstream(receiver, area);
  const double cell_area = cell_size * cell_size;
  for (const int64_t i : IndexRange(cells)) {
    r_area[i] = float(area[i] * cell_area);
  }
  Py_END_ALLOW_THREADS;
  return Py_BuildValue("{sNsNsN}",
                       "filled",
                       float_bytes(r_filled),
                       "receiver",
                       PyBytes_FromStringAndSize(reinterpret_cast<const char *>(r_receiver.data()),
                                                 Py_ssize_t(r_receiver.as_span().size_in_bytes())),
                       "area",
                       float_bytes(r_area));
}

/** \} */

#ifdef __GNUC__
#  pragma GCC diagnostic push
#  pragma GCC diagnostic ignored "-Wcast-function-type"
#endif

PyMethodDef terrain_methods[] = {
    {"terrain_hydraulic",
     (PyCFunction)py_terrain_hydraulic,
     METH_VARARGS | METH_KEYWORDS,
     py_terrain_hydraulic_doc},
    {"terrain_thermal",
     (PyCFunction)py_terrain_thermal,
     METH_VARARGS | METH_KEYWORDS,
     py_terrain_thermal_doc},
    {"terrain_flow",
     (PyCFunction)py_terrain_flow,
     METH_VARARGS | METH_KEYWORDS,
     py_terrain_flow_doc},
    {"terrain_drainage",
     (PyCFunction)py_terrain_drainage,
     METH_VARARGS | METH_KEYWORDS,
     py_terrain_drainage_doc},
    {nullptr, nullptr, 0, nullptr},
};

#ifdef __GNUC__
#  pragma GCC diagnostic pop
#endif

}  // namespace blender::agent
