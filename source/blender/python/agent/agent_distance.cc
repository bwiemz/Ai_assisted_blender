/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup pyagent
 *
 * Exact Euclidean distance transforms of pixel masks (Felzenszwalb & Huttenlocher, "Distance
 * Transforms of Sampled Functions", 2012): one 1D lower-envelope-of-parabolas pass down the
 * columns, one along the rows. Linear in the pixel count.
 */

#include <cmath>
#include <limits>

#include "BLI_array.hh"
#include "BLI_task.hh"

#include "agent_distance.hh"
#include "agent_py_module.hh"
#include "agent_py_util.hh"

namespace blender::agent {

/* -------------------------------------------------------------------- */
/** \name Distance transform
 * \{ */

static constexpr double INF = std::numeric_limits<double>::infinity();

/** Scratch for one 1D transform of up to \a n samples. */
struct Envelope {
  Array<int> v;    /* Sample of each parabola in the lower envelope. */
  Array<double> z; /* Where each parabola starts to be the lowest. */
  explicit Envelope(const int n) : v(n), z(n + 1) {}
};

/**
 * 1D squared distance transform of \a f (infinite samples are not features): for each q, the
 * minimum over p of (q - p)^2 + f(p), and the minimizing p (-1 when every sample is infinite).
 */
static void transform_1d(const Span<double> f,
                         Envelope &env,
                         MutableSpan<double> r_d,
                         MutableSpan<int> r_arg)
{
  const int n = int(f.size());
  int k = -1;
  for (int q = 0; q < n; q++) {
    if (f[q] == INF) {
      continue;
    }
    if (k < 0) {
      k = 0;
      env.v[0] = q;
      env.z[0] = -INF;
      env.z[1] = INF;
      continue;
    }
    double s;
    while (true) {
      const int p = env.v[k];
      s = ((f[q] + double(q) * q) - (f[p] + double(p) * p)) / (2.0 * (q - p));
      /* z[0] is -inf, so this never pops the last parabola. */
      if (s > env.z[k]) {
        break;
      }
      k--;
    }
    k++;
    env.v[k] = q;
    env.z[k] = s;
    env.z[k + 1] = INF;
  }
  if (k < 0) {
    r_d.fill(INF);
    r_arg.fill(-1);
    return;
  }
  int j = 0;
  for (int q = 0; q < n; q++) {
    while (env.z[j + 1] < q) {
      j++;
    }
    const int p = env.v[j];
    r_d[q] = double(q - p) * (q - p) + f[p];
    r_arg[q] = p;
  }
}

void distance_transform_squared(const Span<bool> is_feature,
                                const int width,
                                const int height,
                                MutableSpan<float> r_dist_sq,
                                MutableSpan<int> r_nearest)
{
  BLI_assert(is_feature.size() == int64_t(width) * height);
  BLI_assert(r_dist_sq.size() == is_feature.size());
  BLI_assert(r_nearest.is_empty() || r_nearest.size() == is_feature.size());

  /* Down each column: the row of the nearest feature in that column (-1: none). */
  Array<int> column_nearest(is_feature.size());
  threading::parallel_for(IndexRange(width), 16, [&](const IndexRange columns) {
    Envelope env(height);
    Array<double> f(height), d(height);
    Array<int> arg(height);
    for (const int x : columns) {
      for (int y = 0; y < height; y++) {
        f[y] = is_feature[int64_t(y) * width + x] ? 0.0 : INF;
      }
      transform_1d(f, env, d, arg);
      for (int y = 0; y < height; y++) {
        column_nearest[int64_t(y) * width + x] = arg[y];
      }
    }
  });

  /* Along each row, over the column results. */
  threading::parallel_for(IndexRange(height), 16, [&](const IndexRange rows) {
    Envelope env(width);
    Array<double> f(width), d(width);
    Array<int> arg(width);
    for (const int y : rows) {
      const int64_t row = int64_t(y) * width;
      for (int x = 0; x < width; x++) {
        const int nearest_y = column_nearest[row + x];
        f[x] = nearest_y < 0 ? INF : double(y - nearest_y) * (y - nearest_y);
      }
      transform_1d(f, env, d, arg);
      for (int x = 0; x < width; x++) {
        r_dist_sq[row + x] = float(d[x]);
        if (!r_nearest.is_empty()) {
          r_nearest[row + x] = arg[x] < 0 ?
                                   -1 :
                                   int(int64_t(column_nearest[row + arg[x]]) * width + arg[x]);
        }
      }
    }
  });
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Python entry point
 * \{ */

/** Largest grid accepted (pixels): 16384 x 16384. */
static constexpr int64_t MAX_PIXELS = int64_t(1) << 28;

PyDoc_STRVAR(
    /* Wrap. */
    py_distance_transform_doc,
    ".. function:: distance_transform(mask, width, height)\n"
    "\n"
    "   Exact signed Euclidean distance field of a pixel mask (Felzenszwalb-Huttenlocher, "
    "linear time).\n"
    "\n"
    "   Distances are in pixels to the boundary between the two kinds of pixel: the distance\n"
    "   between pixel centres to the nearest pixel of the other kind, less half a pixel, so the\n"
    "   pixels on either side of an edge read -0.5 and 0.5. A mask with no inside (or no "
    "outside)\n"
    "   pixel gives +inf (or -inf) everywhere.\n"
    "\n"
    "   :arg mask: uint8 or bool buffer of ``width * height`` pixels, row-major; > 0 is inside.\n"
    "   :arg width: Pixels per row.\n"
    "   :arg height: Rows.\n"
    "   :return: float32 bytes (``width * height``): negative inside, positive outside.\n"
    "   :rtype: bytes\n");
static PyObject *py_distance_transform(PyObject * /*self*/, PyObject *args, PyObject *kw)
{
  PyObject *py_mask = nullptr;
  int width = 0, height = 0;
  static const char *kwlist[] = {"mask", "width", "height", nullptr};
  if (!PyArg_ParseTupleAndKeywords(args,
                                   kw,
                                   "Oii:distance_transform",
                                   const_cast<char **>(kwlist),
                                   &py_mask,
                                   &width,
                                   &height))
  {
    return nullptr;
  }
  if (width < 1 || height < 1 || int64_t(width) * height > MAX_PIXELS) {
    return value_error(
        "width and height must be at least 1 and give at most %lld pixels, not %d x %d",
        (long long)MAX_PIXELS,
        width,
        height);
  }
  const int64_t num = int64_t(width) * height;
  PyBuf mask_buf;
  if (!mask_buf.acquire(py_mask, 'B', num, "mask")) {
    return nullptr;
  }
  if (mask_buf.size() != num) {
    return value_error("mask: expected %lld pixels (width * height), got %lld",
                       (long long)num,
                       (long long)mask_buf.size());
  }
  const Span<uint8_t> mask = mask_buf.span<uint8_t>();

  Array<float> result(num);
  Py_BEGIN_ALLOW_THREADS;
  Array<bool> inside(num), outside(num);
  for (const int64_t i : IndexRange(num)) {
    inside[i] = mask[i] > 0;
    outside[i] = !inside[i];
  }
  Array<float> to_inside(num), to_outside(num);
  distance_transform_squared(inside, width, height, to_inside, {});
  distance_transform_squared(outside, width, height, to_outside, {});
  threading::parallel_for(IndexRange(num), 8192, [&](const IndexRange range) {
    for (const int64_t i : range) {
      /* sqrt(inf) is inf: an absent kind stays infinite. */
      result[i] = inside[i] ? -(std::sqrt(to_outside[i]) - 0.5f) : std::sqrt(to_inside[i]) - 0.5f;
    }
  });
  Py_END_ALLOW_THREADS;
  return bytes_from(result.as_span());
}

#ifdef __GNUC__
#  pragma GCC diagnostic push
#  pragma GCC diagnostic ignored "-Wcast-function-type"
#endif

PyMethodDef distance_methods[] = {
    {"distance_transform",
     (PyCFunction)py_distance_transform,
     METH_VARARGS | METH_KEYWORDS,
     py_distance_transform_doc},
    {nullptr, nullptr, 0, nullptr},
};

#ifdef __GNUC__
#  pragma GCC diagnostic pop
#endif

/** \} */

}  // namespace blender::agent
