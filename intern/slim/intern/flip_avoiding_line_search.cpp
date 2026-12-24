/* SPDX-FileCopyrightText: 2016 Michael Rabinovich
 *                         2023 Blender Authors
 *
 * SPDX-License-Identifier: MPL-2.0 */

/** \file
 * \ingroup intern_slim
 */

#include "flip_avoiding_line_search.h"

#include <algorithm>
#include <cmath>

#include <Eigen/Dense>

#include "BLI_task.hh"

namespace slim {

/* Implement a bisection linesearch to minimize a mesh-based energy on vertices given at 'x' at a
 * search direction 'd', with initial step size. Stops when a point with lower energy is found, or
 * after maximal iterations have been reached.
 *
 * Inputs:
 *   x  						#X by dim list of variables
 *   destination  			#X by dim list of variables at the end of a step of size 1
 *   d  						#X by dim list of a given search direction
 *   step_size  			initial step size
 *   energy       			A function to compute the mesh-based energy (return an energy that is
 *   bigger than 0) cur_energy(OPTIONAL)     The energy at the given point. Helps save redundant
 *   computations.
 *							This is optional. If not specified, the function will compute it.
 * Outputs:
 *		x  						#X by dim list of variables at the new location
 * Returns the energy at the new point 'x'.
 */
static inline double line_search(Eigen::MatrixXd &x,
                                 const Eigen::MatrixXd &destination,
                                 const Eigen::MatrixXd &d,
                                 double step_size,
                                 const std::function<double(const Eigen::MatrixXd &)> &energy,
                                 double cur_energy = -1)
{
  double old_energy;
  if (cur_energy > 0) {
    old_energy = cur_energy;
  }
  else {
    old_energy = energy(x); /* No energy was given -> need to compute the current energy. */
  }
  double new_energy = old_energy;
  int cur_iter = 0;
  int MAX_STEP_SIZE_ITER = 12;
  Eigen::MatrixXd new_x;

  while (new_energy >= old_energy && cur_iter < MAX_STEP_SIZE_ITER) {
    /* The full step goes to the destination exactly: pins have to be right in their place. */
    if (step_size == 1.0) {
      new_x = destination;
    }
    else {
      new_x = x + step_size * d;
    }

    double cur_e = energy(new_x);
    if (cur_e >= old_energy) {
      step_size /= 2;
    }
    else {
      x.swap(new_x);
      new_energy = cur_e;
    }
    cur_iter++;
  }
  return new_energy;
}

/** The smallest positive solution of `a * t^2 + b * t + c = 0`, or infinity. */
static inline double get_smallest_pos_quad_zero(double a, double b, double c)
{
  if (!std::isfinite(a) || !std::isfinite(b) || !std::isfinite(c)) {
    throw SlimFailedException();
  }
  const double discriminant = b * b - 4 * a * c;
  if (discriminant < 0) {
    return INFINITY;
  }
  /* Adding numbers of the same sign keeps the precision, also when `a` is nearly zero: that is
   * the case when a single vertex of a triangle moves. */
  const double q = -0.5 * (b + std::copysign(std::sqrt(discriminant), b));
  if (q == 0.0) {
    return INFINITY; /* The area does not change. */
  }
  const double t1 = c / q;
  const double t2 = a != 0.0 ? q / a : INFINITY;
  if (t1 == t2) {
    return INFINITY; /* Means the orientation flips twice = doesn't flip. */
  }
  return std::min(t1 > 0 ? t1 : INFINITY, t2 > 0 ? t2 : INFINITY);
}

static inline double get_min_pos_root_2D(const Eigen::MatrixXd &uv,
                                         const Eigen::MatrixXi &F,
                                         const Eigen::MatrixXd &d,
                                         int f)
{
  using namespace std;
  /* Finding the smallest timestep t s.t a triangle get degenerated (<=> det = 0). */
  int v1 = F(f, 0);
  int v2 = F(f, 1);
  int v3 = F(f, 2);
  /* Get quadratic coefficients (ax^2 + b^x + c). */
  const double &U11 = uv(v1, 0);
  const double &U12 = uv(v1, 1);
  const double &U21 = uv(v2, 0);
  const double &U22 = uv(v2, 1);
  const double &U31 = uv(v3, 0);
  const double &U32 = uv(v3, 1);

  const double &V11 = d(v1, 0);
  const double &V12 = d(v1, 1);
  const double &V21 = d(v2, 0);
  const double &V22 = d(v2, 1);
  const double &V31 = d(v3, 0);
  const double &V32 = d(v3, 1);

  double a = V11 * V22 - V12 * V21 - V11 * V32 + V12 * V31 + V21 * V32 - V22 * V31;
  double b = U11 * V22 - U12 * V21 - U21 * V12 + U22 * V11 - U11 * V32 + U12 * V31 + U31 * V12 -
             U32 * V11 + U21 * V32 - U22 * V31 - U31 * V22 + U32 * V21;
  double c = U11 * U22 - U12 * U21 - U11 * U32 + U12 * U31 + U21 * U32 - U22 * U31;

  return get_smallest_pos_quad_zero(a, b, c);
}

static inline double compute_max_step_from_singularities(const Eigen::MatrixXd &uv,
                                                         const Eigen::MatrixXi &F,
                                                         const Eigen::MatrixXd &d)
{
  return blender::threading::parallel_reduce(
      blender::IndexRange(F.rows()),
      4096,
      double(INFINITY),
      [&](const blender::IndexRange range, double max_step) {
        for (const int64_t f : range) {
          max_step = std::min(max_step, get_min_pos_root_2D(uv, F, d, int(f)));
        }
        return max_step;
      },
      [](const double a, const double b) { return std::min(a, b); });
}

inline double flip_avoiding_line_search(
    const Eigen::MatrixXi &F,
    Eigen::MatrixXd &cur_v,
    const Eigen::MatrixXd &dst_v,
    const std::function<double(const Eigen::MatrixXd &)> &energy,
    double cur_energy)
{
  using namespace std;

  const Eigen::MatrixXd d = dst_v - cur_v;
  double min_step_to_singularity = compute_max_step_from_singularities(cur_v, F, d);
  double max_step_size = min(1., min_step_to_singularity * 0.8);
  return line_search(cur_v, dst_v, d, max_step_size, energy, cur_energy);
}

}  // namespace slim
