/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup pyagent
 *
 * `_agent.uv_upright`, `_agent.uv_skyline` and `_agent.uv_borders_cross`: the loops of
 * `agent.uv.pack` and `agent.uv.auto_seams` that visit every point or island one at a time.
 */

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

#include "BLI_array.hh"
#include "BLI_index_range.hh"
#include "BLI_math_base.hh"
#include "BLI_math_vector.hh"
#include "BLI_math_vector_types.hh"
#include "BLI_span.hh"
#include "BLI_task.hh"
#include "BLI_vector.hh"

#include "agent_py_module.hh"
#include "agent_py_util.hh"

namespace blender::agent {

/** Whether \a offsets start at 0, never fall and end at \a total; sets a `ValueError` if not. */
static bool check_offsets(const Span<int> offsets, const int64_t total, const char *what)
{
  bool ok = !offsets.is_empty() && offsets.first() == 0 && offsets.last() == total;
  for (int64_t i = 1; ok && i < offsets.size(); i++) {
    ok = offsets[i - 1] <= offsets[i];
  }
  if (!ok) {
    value_error("%s must rise from 0 to %lld", what, (long long)total);
  }
  return ok;
}

/* -------------------------------------------------------------------- */
/** \name Smallest bounding rectangle
 * \{ */

/** Twice the signed area of the triangle \a a, \a b, \a c. */
static double turn(const double2 &a, const double2 &b, const double2 &c)
{
  return (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
}

/** Convex hull (Andrew's monotone chain), counter-clockwise. \a points are sorted in place. */
static void convex_hull(Vector<double2> &points, Vector<double2> &r_hull)
{
  std::sort(points.begin(), points.end(), [](const double2 &a, const double2 &b) {
    return a.x != b.x ? a.x < b.x : a.y < b.y;
  });
  points.resize(std::unique(points.begin(), points.end()) - points.begin());
  r_hull.clear();
  if (points.size() < 3) {
    r_hull.extend(points);
    return;
  }
  const auto half = [&](const auto point_at) {
    const int64_t first = r_hull.size();
    for (const int64_t i : points.index_range()) {
      const double2 &p = point_at(i);
      while (r_hull.size() - first >= 2 && !(turn(r_hull.last(1), r_hull.last(), p) > 0.0)) {
        r_hull.remove_last();
      }
      r_hull.append(p);
    }
    r_hull.remove_last();
  };
  half([&](const int64_t i) -> const double2 & { return points[i]; });
  half([&](const int64_t i) -> const double2 & { return points.last(i); });
}

/** The rotation that gives \a points their smallest bounding rectangle, wider than tall. */
static double upright_angle(const Span<double2> points,
                            Vector<double2> &sorted,
                            Vector<double2> &hull)
{
  for (const double2 &p : points) {
    if (!std::isfinite(p.x) || !std::isfinite(p.y)) {
      return 0.0;
    }
  }
  sorted.clear();
  sorted.extend(points);
  convex_hull(sorted, hull);
  double best_angle = 0.0;
  double best_area = std::numeric_limits<double>::infinity();
  /* As the points lie, then with each of the hull's edges level. */
  const int64_t edges = hull.size() >= 3 ? hull.size() : 0;
  for (int64_t i = -1; i < edges; i++) {
    double angle = 0.0;
    if (i >= 0) {
      const double2 edge = hull[i + 1 < edges ? i + 1 : 0] - hull[i];
      angle = -std::atan2(edge.y, edge.x);
    }
    const double c = std::cos(angle), s = std::sin(angle);
    double2 low(std::numeric_limits<double>::infinity());
    double2 high(-std::numeric_limits<double>::infinity());
    for (const double2 &p : hull) {
      const double x = p.x * c - p.y * s, y = p.x * s + p.y * c;
      low.x = std::min(low.x, x);
      low.y = std::min(low.y, y);
      high.x = std::max(high.x, x);
      high.y = std::max(high.y, y);
    }
    const double2 extent = high - low;
    const double area = extent.x * extent.y;
    if (area < best_area - 1e-12) {
      best_area = area;
      best_angle = extent.y > extent.x ? angle + M_PI / 2.0 : angle;
    }
  }
  return best_angle;
}

PyDoc_STRVAR(
    /* Wrap. */
    py_uv_upright_doc,
    ".. function:: uv_upright(points, offsets)\n"
    "\n"
    "   Per group of points, the rotation (radians) that gives it its smallest bounding\n"
    "   rectangle, wider than tall: as it lies, or with an edge of its convex hull level.\n"
    "\n"
    "   :arg points: float64 (n, 2).\n"
    "   :arg offsets: int32, where each group starts in ``points``, and their number last.\n"
    "   :return: float64, an angle per group.\n"
    "   :rtype: bytes\n");
static PyObject *py_uv_upright(PyObject * /*self*/, PyObject *args)
{
  PyObject *py_points, *py_offsets;
  if (!PyArg_ParseTuple(args, "OO:uv_upright", &py_points, &py_offsets)) {
    return nullptr;
  }
  PyBuf points_buf, offsets_buf;
  if (!points_buf.acquire(py_points, 'd', -1, "points") ||
      !offsets_buf.acquire(py_offsets, 'i', 1, "offsets"))
  {
    return nullptr;
  }
  const Span<double2> points =
      points_buf.span<double>().take_front(points_buf.size() / 2 * 2).cast<double2>();
  const Span<int> offsets = offsets_buf.span<int>();
  if (!check_offsets(offsets, points.size(), "offsets")) {
    return nullptr;
  }
  Array<double> angles(offsets.size() - 1);
  Py_BEGIN_ALLOW_THREADS;
  threading::parallel_for(angles.index_range(), 64, [&](const IndexRange range) {
    Vector<double2> sorted, hull;
    for (const int64_t i : range) {
      angles[i] = upright_angle(
          points.slice(offsets[i], offsets[i + 1] - offsets[i]), sorted, hull);
    }
  });
  Py_END_ALLOW_THREADS;
  return bytes_from(angles.as_span());
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Skyline packing
 * \{ */

/** A level stretch of the skyline: its left end, its height and its width. */
struct Level {
  double x, y, width;
};

/**
 * Place the rectangles \a sizes in the unit square in \a order, each where its underside is
 * lowest (leftmost among equals), and write their lower left corners to \a r_corners.
 * \return false when one does not fit.
 */
static bool place_skyline(const Span<double2> sizes,
                          const Span<int> order,
                          MutableSpan<double2> r_corners)
{
  constexpr double eps = 1e-12;
  /* From left to right, no two neighbours at one height. */
  Vector<Level> levels;
  levels.append({0.0, 0.0, 1.0});
  for (const int index : order) {
    const double w = sizes[index].x, h = sizes[index].y;
    /* What the rectangle rests on, from each level's left end. */
    double best_y = std::numeric_limits<double>::infinity(), best_x = 0.0;
    int64_t best = -1;
    for (const int64_t start : levels.index_range()) {
      const double x = levels[start].x;
      if (x + w > 1.0 + eps) {
        break;
      }
      double y = levels[start].y;
      if (y >= best_y) {
        continue; /* Resting at least this high, further right: no better. */
      }
      const double reach = x + w - eps;
      for (int64_t k = start + 1; k < levels.size() && levels[k].x < reach; k++) {
        y = std::max(y, levels[k].y);
        if (y >= best_y) {
          break;
        }
      }
      if (y < best_y && y + h <= 1.0 + eps) {
        best_y = y;
        best_x = x;
        best = start;
      }
    }
    if (best < 0) {
      return false;
    }
    r_corners[index] = {best_x, best_y};
    /* Raise the levels under the rectangle: they end at the first starting at its right side or
     * after; the last of them may stick out past it. */
    const double right = best_x + w;
    int64_t end = best;
    while (end < levels.size() && levels[end].x < right - eps) {
      end++;
    }
    end = std::max(end, best + 1);
    const Level last = levels[end - 1];
    const double tail = last.x + last.width;
    Level raised[2] = {{best_x, best_y + h, w}, {right, last.y, tail - right}};
    const int64_t raised_num = tail > right + eps ? 2 : 1;
    if (end - best >= raised_num) {
      levels.remove(best, end - best - raised_num);
    }
    else {
      levels.insert(best, raised[0]);
    }
    std::copy_n(raised, raised_num, levels.begin() + best);
    /* Merge neighbours at one height around the change. */
    int64_t k = std::max<int64_t>(best - 1, 0);
    while (k + 1 < levels.size() && k <= best + raised_num) {
      if (std::abs(levels[k].y - levels[k + 1].y) <= eps) {
        levels[k].width += levels[k + 1].width;
        levels.remove(k + 1);
      }
      else {
        k++;
      }
    }
  }
  return true;
}

PyDoc_STRVAR(
    /* Wrap. */
    py_uv_skyline_doc,
    ".. function:: uv_skyline(sizes, order)\n"
    "\n"
    "   Place rectangles in the unit square, one after the other in ``order``, each where its\n"
    "   underside is lowest, leftmost among equals (bottom-left skyline packing).\n"
    "\n"
    "   :arg sizes: float64 (n, 2), the widths and heights.\n"
    "   :arg order: int32 (n), each rectangle once.\n"
    "   :return: float64 (n, 2), the lower left corners, or None when they do not all fit.\n"
    "   :rtype: bytes | None\n");
static PyObject *py_uv_skyline(PyObject * /*self*/, PyObject *args)
{
  PyObject *py_sizes, *py_order;
  if (!PyArg_ParseTuple(args, "OO:uv_skyline", &py_sizes, &py_order)) {
    return nullptr;
  }
  PyBuf sizes_buf, order_buf;
  if (!order_buf.acquire(py_order, 'i', -1, "order") ||
      !sizes_buf.acquire(py_sizes, 'd', order_buf.size() * 2, "sizes"))
  {
    return nullptr;
  }
  const Span<int> order = order_buf.span<int>();
  const Span<double2> sizes =
      sizes_buf.span<double>().take_front(order.size() * 2).cast<double2>();
  Array<bool> seen(order.size(), false);
  for (const int index : order) {
    if (index < 0 || index >= order.size() || seen[index]) {
      return value_error("order must hold each of the %lld rectangles once",
                         (long long)order.size());
    }
    seen[index] = true;
  }
  Array<double2> corners(order.size());
  bool fits = false;
  Py_BEGIN_ALLOW_THREADS;
  fits = place_skyline(sizes, order, corners);
  Py_END_ALLOW_THREADS;
  if (!fits) {
    Py_RETURN_NONE;
  }
  return bytes_from(corners.as_span());
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Crossing borders
 * \{ */

/** Whether the segments \a a - \a b and \a c - \a d cross: not when they only touch. */
static bool segments_cross(const double2 &a, const double2 &b, const double2 &c, const double2 &d)
{
  return turn(a, b, c) * turn(a, b, d) < 0.0 && turn(c, d, a) * turn(c, d, b) < 0.0;
}

/**
 * Whether two of the segments \a a[i] - \a b[i] cross. Only segments sharing a cell of a grid
 * about as fine as they are long are compared: two that cross share the cell where they do.
 */
static bool any_cross(const Span<double2> a, const Span<double2> b)
{
  const int64_t num = a.size();
  if (num < 2) {
    return false;
  }
  const auto every_pair = [&](const auto index, const int64_t count) {
    for (const int64_t i : IndexRange(count)) {
      const int64_t p = index(i);
      for (int64_t j = i + 1; j < count; j++) {
        const int64_t q = index(j);
        if (segments_cross(a[p], b[p], a[q], b[q])) {
          return true;
        }
      }
    }
    return false;
  };
  double2 low(std::numeric_limits<double>::infinity());
  double2 high(-std::numeric_limits<double>::infinity());
  Array<double> lengths(num);
  bool is_finite = true;
  for (const int64_t i : IndexRange(num)) {
    const double2 along = b[i] - a[i];
    lengths[i] = std::sqrt(along.x * along.x + along.y * along.y);
    is_finite &= std::isfinite(lengths[i]) && std::isfinite(a[i].x) && std::isfinite(a[i].y);
    low = math::min(low, math::min(a[i], b[i]));
    high = math::max(high, math::max(a[i], b[i]));
  }
  if (!is_finite) {
    return every_pair([](const int64_t i) { return i; }, num);
  }
  /* Cells of the median segment's length, but no more than about the segment count of them. */
  double *middle = lengths.data() + num / 2;
  std::nth_element(lengths.begin(), middle, lengths.end());
  double median = *middle;
  if (num % 2 == 0) {
    median = (median + *std::max_element(lengths.data(), middle)) * 0.5;
  }
  const double cell = std::max(
      {median, std::max(high.x - low.x, high.y - low.y) / std::sqrt(double(num)), 1e-12});
  struct Cells {
    int64_t x, y, columns, rows;
  };
  Array<Cells> cells(num);
  int64_t total = 0;
  int64_t rows = 0;
  for (const int64_t i : IndexRange(num)) {
    const double2 first = math::floor((math::min(a[i], b[i]) - low) / cell);
    const double2 last = math::floor((math::max(a[i], b[i]) - low) / cell);
    cells[i] = {int64_t(first.x),
                int64_t(first.y),
                int64_t(last.x) - int64_t(first.x) + 1,
                int64_t(last.y) - int64_t(first.y) + 1};
    total += cells[i].columns * cells[i].rows;
    rows = std::max(rows, cells[i].y + cells[i].rows);
  }
  if (total > 16 * num + 1024) {
    /* Long segments over many cells: every pair is cheaper. */
    return every_pair([](const int64_t i) { return i; }, num);
  }
  struct Entry {
    int64_t cell;
    int64_t segment;
  };
  Vector<Entry> entries;
  entries.reserve(total);
  for (const int64_t i : IndexRange(num)) {
    const Cells &c = cells[i];
    for (const int64_t y : IndexRange(c.y, c.rows)) {
      for (const int64_t x : IndexRange(c.x, c.columns)) {
        entries.append({x * rows + y, i});
      }
    }
  }
  std::sort(entries.begin(), entries.end(), [](const Entry &p, const Entry &q) {
    return p.cell != q.cell ? p.cell < q.cell : p.segment < q.segment;
  });
  for (int64_t first = 0; first < entries.size();) {
    int64_t end = first + 1;
    while (end < entries.size() && entries[end].cell == entries[first].cell) {
      end++;
    }
    if (every_pair([&](const int64_t i) { return entries[first + i].segment; }, end - first)) {
      return true;
    }
    first = end;
  }
  return false;
}

PyDoc_STRVAR(
    /* Wrap. */
    py_uv_borders_cross_doc,
    ".. function:: uv_borders_cross(starts, ends, offsets)\n"
    "\n"
    "   Per group of segments, whether two of them cross (not when they only touch).\n"
    "\n"
    "   :arg starts: float64 (n, 2), each segment's one end.\n"
    "   :arg ends: float64 (n, 2), its other.\n"
    "   :arg offsets: int32, where each group starts in both, and the segments' number last.\n"
    "   :return: A byte per group, 0 or 1.\n"
    "   :rtype: bytes\n");
static PyObject *py_uv_borders_cross(PyObject * /*self*/, PyObject *args)
{
  PyObject *py_starts, *py_ends, *py_offsets;
  if (!PyArg_ParseTuple(args, "OOO:uv_borders_cross", &py_starts, &py_ends, &py_offsets)) {
    return nullptr;
  }
  PyBuf starts_buf, ends_buf, offsets_buf;
  if (!starts_buf.acquire(py_starts, 'd', -1, "starts") ||
      !ends_buf.acquire(py_ends, 'd', starts_buf.size(), "ends") ||
      !offsets_buf.acquire(py_offsets, 'i', 1, "offsets"))
  {
    return nullptr;
  }
  const int64_t num = starts_buf.size() / 2;
  const Span<double2> starts = starts_buf.span<double>().take_front(num * 2).cast<double2>();
  const Span<double2> ends = ends_buf.span<double>().take_front(num * 2).cast<double2>();
  const Span<int> offsets = offsets_buf.span<int>();
  if (!check_offsets(offsets, num, "offsets")) {
    return nullptr;
  }
  Array<bool> crossing(offsets.size() - 1);
  Py_BEGIN_ALLOW_THREADS;
  threading::parallel_for(crossing.index_range(), 16, [&](const IndexRange range) {
    for (const int64_t i : range) {
      const IndexRange group = IndexRange::from_begin_end(offsets[i], offsets[i + 1]);
      crossing[i] = any_cross(starts.slice(group), ends.slice(group));
    }
  });
  Py_END_ALLOW_THREADS;
  return bytes_from(crossing.as_span());
}

/** \} */

PyMethodDef uv_pack_methods[] = {
    {"uv_upright", (PyCFunction)py_uv_upright, METH_VARARGS, py_uv_upright_doc},
    {"uv_skyline", (PyCFunction)py_uv_skyline, METH_VARARGS, py_uv_skyline_doc},
    {"uv_borders_cross", (PyCFunction)py_uv_borders_cross, METH_VARARGS, py_uv_borders_cross_doc},
    {nullptr, nullptr, 0, nullptr},
};

}  // namespace blender::agent
