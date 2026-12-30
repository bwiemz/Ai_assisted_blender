/* SPDX-FileCopyrightText: 2016 Michael Rabinovich
 *                         2023 Blender Authors
 *
 * SPDX-License-Identifier: MPL-2.0 */

/** \file
 * \ingroup intern_slim
 */

#include "slim.h"
#include "doublearea.h"
#include "flip_avoiding_line_search.h"

#include "BLI_array.hh"
#include "BLI_assert.hh"
#include "BLI_task.hh"

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

#include <Eigen/Geometry>
#include <Eigen/SparseCholesky>

namespace slim {

using blender::IndexRange;

/** Faces handled by one task. */
static constexpr int FACES_GRAIN = 2048;

/**
 * The gradients of the three linear functions that are 1 at one corner of a face and 0 at the
 * others, in the plane of the face: along its first edge, then across it.
 */
static FaceGradients face_gradients(const Eigen::Vector3d &v1,
                                    const Eigen::Vector3d &v2,
                                    const Eigen::Vector3d &v3)
{
  const Eigen::Vector3d edge = v2 - v1;
  const Eigen::Vector3d normal = edge.cross(v3 - v1);
  const double double_area = normal.norm();
  const Eigen::Vector3d unit_normal = normal / double_area;
  const Eigen::Vector3d x = edge.normalized();
  const Eigen::Vector3d y = unit_normal.cross(x);

  /* The gradient is the opposite edge turned by 90 degrees, over twice the area. */
  const Eigen::Vector3d gradient2 = unit_normal.cross(v1 - v3) / double_area;
  const Eigen::Vector3d gradient3 = unit_normal.cross(edge) / double_area;
  FaceGradients result;
  result.col(1) << x.dot(gradient2), y.dot(gradient2);
  result.col(2) << x.dot(gradient3), y.dot(gradient3);
  result.col(0) = -result.col(1) - result.col(2);
  return result;
}

static inline double face_weight(const SLIMData &s, const int face)
{
  return s.withWeightedParameterization ? double(s.weightPerFaceMap(face)) : 1.0;
}

/** The derivatives of the UVs on a face: `[du/dx, du/dy; dv/dx, dv/dy]`, times its weight. */
static inline Eigen::Matrix2d face_jacobian(const SLIMData &s,
                                            const Eigen::MatrixXd &uv,
                                            const int face)
{
  const FaceGradients &gradients = s.gradients[face];
  Eigen::Matrix2d jacobian = Eigen::Matrix2d::Zero();
  for (int corner = 0; corner < 3; corner++) {
    const int vert = s.F(face, corner);
    for (int axis = 0; axis < 2; axis++) {
      jacobian(0, axis) += uv(vert, 0) * gradients(axis, corner);
      jacobian(1, axis) += uv(vert, 1) * gradients(axis, corner);
    }
  }
  return jacobian * face_weight(s, face);
}

/** Find which vertices share an edge, and with it the pattern of the linear system. */
static void analyze_linear_system(SLIMData &s)
{
  /* The edges at each vertex to vertices with a higher index, as linked lists. */
  std::vector<int> edges;
  std::vector<int> next_edge;
  std::vector<int> first_edge(s.v_num, -1);
  edges.reserve(3 * s.f_num);
  next_edge.reserve(2 * s.f_num);
  s.face_edges.resize(s.f_num);
  for (int face = 0; face < s.f_num; face++) {
    for (int corner = 0; corner < 3; corner++) {
      const int a = s.F(face, corner);
      const int b = s.F(face, (corner + 1) % 3);
      const int low = std::min(a, b);
      const int high = std::max(a, b);
      if (low == high) {
        throw SlimFailedException();
      }
      int edge = first_edge[low];
      while (edge != -1 && edges[2 * edge + 1] != high) {
        edge = next_edge[edge];
      }
      if (edge == -1) {
        edge = int(next_edge.size());
        edges.push_back(low);
        edges.push_back(high);
        next_edge.push_back(first_edge[low]);
        first_edge[low] = edge;
      }
      s.face_edges[face][corner] = {edge, a == low};
    }
  }
  s.vert_blocks.resize(s.v_num);
  s.edge_blocks.resize(next_edge.size());
  /* The current map tells which vertices are near each other. */
  s.cholesky.analyze(s.v_num, edges, s.V_o.data());
}

/**
 * With `U` the left singular vectors of the Jacobian `J`, the weight matrix is `W = U * D * U^T`.
 * Only its square is needed. That has the eigenvalues `(s - s^-3) / (s - 1)`, which is
 * `1 + 1/s + 1/s^2 + 1/s^3`, for the singular values `s` of `J`.
 *
 * A matrix with those eigenvectors is `a * I + b * J * J^T`, where `a` and `b` are symmetric
 * functions of both singular values, so they follow from the sum of their squares and from their
 * product.
 */
FaceProxy::FaceProxy(const Eigen::Matrix2d &j)
{
  const double squares = j.squaredNorm();
  const double product = std::abs(j.determinant());
  const double sum = std::sqrt(squares + 2.0 * product);
  /* The same for the inverses of the singular values. */
  const double inverse_product = 1.0 / product;
  const double inverse_sum = sum * inverse_product;
  const double inverse_sum_squared = inverse_sum * inverse_sum;

  const double b = -(1.0 + inverse_sum + inverse_sum_squared - inverse_product) * inverse_product /
                   sum;
  const double trace = 2.0 + inverse_sum + (inverse_sum_squared - 2.0 * inverse_product) +
                       inverse_sum * (inverse_sum_squared - 3.0 * inverse_product);
  const double a = 0.5 * (trace - b * squares);
  weight_squared.uu = a + b * (j(0, 0) * j(0, 0) + j(0, 1) * j(0, 1));
  weight_squared.uv = b * (j(0, 0) * j(1, 0) + j(0, 1) * j(1, 1));
  weight_squared.vv = a + b * (j(1, 0) * j(1, 0) + j(1, 1) * j(1, 1));

  const double x = j(0, 0) + j(1, 1);
  const double y = j(1, 0) - j(0, 1);
  const double length = std::sqrt(x * x + y * y);
  cos = length > 0.0 ? x / length : 1.0;
  sin = length > 0.0 ? y / length : 0.0;
}

/** Add a face's block for two of its corners, `(corner, corner + 1)`, to the matrix. */
static inline void add_edge_block(SLIMData &s,
                                  const int face,
                                  const int corner,
                                  const double (&block)[2][2])
{
  const SLIMData::FaceEdge edge = s.face_edges[face][corner];
  Block &target = s.edge_blocks[edge.index];
  target.uu += block[0][0];
  target.uv += edge.is_forward ? block[0][1] : block[1][0];
  target.vu += edge.is_forward ? block[1][0] : block[0][1];
  target.vv += block[1][1];
}

/** Start a linear system: the proximal term keeps it regular, as the energy does not change when
 * the map is moved. */
static void clear_linear_system(SLIMData &s)
{
  std::fill(
      s.vert_blocks.begin(), s.vert_blocks.end(), SymmetricBlock{s.proximal_p, 0.0, s.proximal_p});
  std::fill(s.edge_blocks.begin(), s.edge_blocks.end(), Block{});
}

/** Pull the pinned vertices to the given positions. */
static void add_soft_constraints(SLIMData &s,
                                 const Eigen::MatrixXd &positions,
                                 Eigen::MatrixXd &rhs)
{
  for (int i = 0; i < s.b.rows(); i++) {
    const int vert = s.b(i);
    rhs(vert, 0) += s.soft_const_p * positions(i, 0);
    rhs(vert, 1) += s.soft_const_p * positions(i, 1);
    s.vert_blocks[vert].uu += s.soft_const_p;
    s.vert_blocks[vert].vv += s.soft_const_p;
  }
}

/**
 * Build the linear system for the minimum of the quadratic energy (formulas (35) and (36) in the
 * paper): the matrix' blocks, and the right hand side.
 */
static void build_linear_system(SLIMData &s, Eigen::MatrixXd &rhs)
{
  const Eigen::MatrixXd &uv = s.V_o;
  s.face_proxies.resize(s.f_num);
  blender::threading::parallel_for(IndexRange(s.f_num), FACES_GRAIN, [&](const IndexRange range) {
    for (const int64_t face : range) {
      s.face_proxies[face] = FaceProxy(face_jacobian(s, uv, int(face)));
    }
  });

  clear_linear_system(s);
  rhs = s.proximal_p * uv;

  for (int face = 0; face < s.f_num; face++) {
    const FaceGradients &gradients = s.gradients[face];
    const FaceProxy &proxy = s.face_proxies[face];
    const SymmetricBlock &q = proxy.weight_squared;
    const double weight = face_weight(s, face);
    const double linear_factor = s.M(face) * weight;
    const double factor = linear_factor * weight;

    /* `W^2 * R` */
    const double target_ux = linear_factor * (q.uu * proxy.cos + q.uv * proxy.sin);
    const double target_uy = linear_factor * (q.uv * proxy.cos - q.uu * proxy.sin);
    const double target_vx = linear_factor * (q.uv * proxy.cos + q.vv * proxy.sin);
    const double target_vy = linear_factor * (q.vv * proxy.cos - q.uv * proxy.sin);
    for (int corner = 0; corner < 3; corner++) {
      const int vert = s.F(face, corner);
      const auto gradient = gradients.col(corner);
      rhs(vert, 0) += target_ux * gradient(0) + target_uy * gradient(1);
      rhs(vert, 1) += target_vx * gradient(0) + target_vy * gradient(1);
      const double diagonal = factor * gradient.squaredNorm();
      s.vert_blocks[vert].uu += diagonal * q.uu;
      s.vert_blocks[vert].uv += diagonal * q.uv;
      s.vert_blocks[vert].vv += diagonal * q.vv;
      const double other = factor * gradient.dot(gradients.col((corner + 1) % 3));
      add_edge_block(
          s, face, corner, {{other * q.uu, other * q.uv}, {other * q.uv, other * q.vv}});
    }
  }

  add_soft_constraints(s, s.bc, rhs);
}

/**
 * The second derivatives of a face's symmetric Dirichlet energy, as a sum of squares: along four
 * directions in the space of Jacobians, which are orthogonal. See "Analytic Eigensystems for
 * Isotropic Distortion Energies" (Smith, de Goes and Kim, 2019).
 */
struct FaceHessian {
  Eigen::Matrix2d directions[4];
  double factors[4];
  /** The first derivatives. */
  Eigen::Matrix2d gradient;

  FaceHessian(const Eigen::Matrix2d &j)
  {
    /* Singular value decomposition into rotations: `j = u * diagonal(s1, s2) * v^T`. */
    const double e = 0.5 * (j(0, 0) + j(1, 1));
    const double f = 0.5 * (j(0, 0) - j(1, 1));
    const double g = 0.5 * (j(1, 0) + j(0, 1));
    const double h = 0.5 * (j(1, 0) - j(0, 1));
    const double q = std::sqrt(e * e + h * h);
    const double r = std::sqrt(f * f + g * g);
    const double angle1 = std::atan2(g, f);
    const double angle2 = std::atan2(h, e);
    const Eigen::Matrix2d u = Eigen::Rotation2Dd(0.5 * (angle2 + angle1)).toRotationMatrix();
    const Eigen::Matrix2d vt = Eigen::Rotation2Dd(0.5 * (angle2 - angle1)).toRotationMatrix();
    const double s1 = q + r;
    const double s2 = q - r;

    /* The energy is `s1^2 + s1^-2 + s2^2 + s2^-2`. */
    const double cubes = s1 * s1 * s1 * s2 * s2 * s2;
    const double squares = s1 * s1 + s2 * s2;
    directions[0] = u.col(0) * vt.row(0);
    directions[1] = u.col(1) * vt.row(1);
    directions[2] = M_SQRT1_2 * (u.col(1) * vt.row(0) + u.col(0) * vt.row(1));
    directions[3] = M_SQRT1_2 * (u.col(1) * vt.row(0) - u.col(0) * vt.row(1));
    factors[0] = 2.0 + 6.0 / (s1 * s1 * s1 * s1);
    factors[1] = 2.0 + 6.0 / (s2 * s2 * s2 * s2);
    factors[2] = 2.0 + 2.0 * (squares + s1 * s2) / cubes;
    /* Turning the face: the only one that can be negative, on compressed faces. Without those the
     * energy goes down in the direction of the solution. */
    factors[3] = std::max(0.0, 2.0 - 2.0 * (squares - s1 * s2) / cubes);
    gradient = 2.0 * ((s1 - 1.0 / (s1 * s1 * s1)) * directions[0] +
                      (s2 - 1.0 / (s2 * s2 * s2)) * directions[1]);
  }
};

/** Build the linear system for a step of Newton's method. */
static void build_newton_system(SLIMData &s, Eigen::MatrixXd &rhs)
{
  /* The blocks of a face: on the diagonal, then for the edges. */
  struct FaceSystem {
    double verts[3][2][2];
    double edges[3][2][2];
    double rhs[3][2];
  };
  /* Not kept for the next call: while it waits below, this thread may solve another chart. */
  blender::Array<FaceSystem, 0> face_systems(s.f_num, blender::NoInitialization());
  blender::threading::parallel_for(IndexRange(s.f_num), FACES_GRAIN, [&](const IndexRange range) {
    for (const int64_t face : range) {
      const FaceHessian hessian(face_jacobian(s, s.V_o, int(face)));
      const double weight = face_weight(s, int(face));
      const double linear_factor = s.M(face) * weight;
      FaceSystem &system = face_systems[face];
      system = {};
      /* How the vertices move the Jacobian along each direction. */
      Eigen::Matrix<double, 2, 3> moves[4];
      double factors[4];
      for (int i = 0; i < 4; i++) {
        moves[i] = hessian.directions[i] * s.gradients[face];
        factors[i] = hessian.factors[i] * linear_factor * weight;
      }
      const Eigen::Matrix<double, 2, 3> forces = -linear_factor * hessian.gradient *
                                                 s.gradients[face];
      for (int corner = 0; corner < 3; corner++) {
        const int next = (corner + 1) % 3;
        for (int a = 0; a < 2; a++) {
          system.rhs[corner][a] = forces(a, corner);
          for (int b = 0; b < 2; b++) {
            for (int i = 0; i < 4; i++) {
              system.verts[corner][a][b] += factors[i] * moves[i](a, corner) * moves[i](b, corner);
              system.edges[corner][a][b] += factors[i] * moves[i](a, corner) * moves[i](b, next);
            }
          }
        }
      }
    }
  });

  clear_linear_system(s);
  rhs = Eigen::MatrixXd::Zero(s.v_num, 2);
  for (int face = 0; face < s.f_num; face++) {
    const FaceSystem &system = face_systems[face];
    for (int corner = 0; corner < 3; corner++) {
      const int vert = s.F(face, corner);
      rhs(vert, 0) += system.rhs[corner][0];
      rhs(vert, 1) += system.rhs[corner][1];
      s.vert_blocks[vert].uu += system.verts[corner][0][0];
      s.vert_blocks[vert].uv += system.verts[corner][0][1];
      s.vert_blocks[vert].vv += system.verts[corner][1][1];
      add_edge_block(s, face, corner, system.edges[corner]);
    }
  }

  Eigen::MatrixXd pins_offset(s.b.rows(), 2);
  for (int i = 0; i < s.b.rows(); i++) {
    pins_offset.row(i) = s.bc.row(i) - s.V_o.row(s.b(i));
  }
  add_soft_constraints(s, pins_offset, rhs);
}

/**
 * Solve the linear system when rounding errors made it indefinite, on nearly collapsed faces.
 * \return False if it is singular, and `rhs` is as it was.
 */
static bool solve_indefinite(const SLIMData &s, Eigen::MatrixXd &rhs)
{
  const int size = s.v_num;
  std::vector<Eigen::Triplet<double>> triplets;
  const auto add = [&](const int a, const int b, const Block &block) {
    triplets.emplace_back(a, b, block.uu);
    triplets.emplace_back(a, size + b, block.uv);
    triplets.emplace_back(size + a, b, block.vu);
    triplets.emplace_back(size + a, size + b, block.vv);
  };
  for (int vert = 0; vert < size; vert++) {
    const SymmetricBlock &block = s.vert_blocks[vert];
    add(vert, vert, {block.uu, block.uv, block.uv, block.vv});
  }
  std::vector<bool> added(s.edge_blocks.size(), false);
  for (int face = 0; face < s.f_num; face++) {
    for (int corner = 0; corner < 3; corner++) {
      const SLIMData::FaceEdge edge = s.face_edges[face][corner];
      if (!added[edge.index]) {
        added[edge.index] = true;
        int a = s.F(face, corner);
        int b = s.F(face, (corner + 1) % 3);
        if (!edge.is_forward) {
          std::swap(a, b);
        }
        const Block &block = s.edge_blocks[edge.index];
        add(a, b, block);
        add(b, a, {block.uu, block.vu, block.uv, block.vv});
      }
    }
  }
  Eigen::SparseMatrix<double> matrix(2 * size, 2 * size);
  matrix.setFromTriplets(triplets.begin(), triplets.end());
  Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> solver(matrix);
  if (solver.info() != Eigen::Success) {
    /* It stopped at a pivot of zero. The rest of the factor was never written. */
    return false;
  }
  Eigen::Map<Eigen::VectorXd> values(rhs.data(), 2 * size);
  values = solver.solve(Eigen::VectorXd(values)).eval();
  return true;
}

/** \return False if there is no solution. */
static bool solve_linear_system(SLIMData &s, Eigen::MatrixXd &rhs)
{
  if (s.cholesky.factorize(s.vert_blocks, s.edge_blocks)) {
    s.cholesky.solve(rhs.data(), rhs.data() + s.v_num);
  }
  else if (!solve_indefinite(s, rhs)) {
    return false;
  }
  return rhs.allFinite();
}

/**
 * The proximal term, as a share of the largest entry of the linear system, when that is singular
 * without: on a map with nearly collapsed faces, as a deep pocket has them at its end.
 */
static constexpr double SMALLEST_PROXIMAL_SHARE = 1e-16;
static constexpr double LARGEST_PROXIMAL_SHARE = 1e-8;

/** The largest entry on the diagonal of the linear system; infinite if one is not a number. */
static double largest_diagonal(const SLIMData &s)
{
  double largest = 0.0;
  for (const SymmetricBlock &block : s.vert_blocks) {
    if (!std::isfinite(block.uu + block.vv)) {
      return std::numeric_limits<double>::infinity();
    }
    largest = std::max({largest, block.uu, block.vv});
  }
  return largest;
}

/**
 * The map to go to next: the minimum of the quadratic energy, or with \a use_newton the minimum of
 * the second order approximation of the energy itself.
 */
static Eigen::MatrixXd next_map(SLIMData &s, const bool use_newton)
{
  BLI_assert(s.valid);
  if (!s.cholesky.is_analyzed()) {
    analyze_linear_system(s);
  }
  Eigen::MatrixXd uv;
  const auto solve = [&]() {
    if (use_newton) {
      build_newton_system(s, uv);
    }
    else {
      build_linear_system(s, uv);
    }
    return solve_linear_system(s, uv);
  };
  bool is_solved = solve();
  if (!is_solved) {
    /* Hold the vertices nearer to where they are, by a term that is not lost in the rounding
     * errors of the largest one. */
    const double proximal_p = s.proximal_p;
    const double largest = largest_diagonal(s);
    for (double share = SMALLEST_PROXIMAL_SHARE;
         !is_solved && share <= LARGEST_PROXIMAL_SHARE && std::isfinite(largest);
         share *= 100.0)
    {
      s.proximal_p = std::max(share * largest, proximal_p);
      is_solved = solve();
    }
    s.proximal_p = proximal_p;
  }
  if (!is_solved) {
    throw SlimFailedException();
  }
  if (use_newton) {
    uv += s.V_o;
  }
  /* The penalty makes up for any distance to the pins but the rounding errors. It is so large that
   * these would outweigh every improvement of the map, so that no step is taken anymore. */
  for (int i = 0; i < s.b.rows(); i++) {
    uv.row(s.b(i)) = s.bc.row(i);
  }
  return uv;
}

/** The symmetric Dirichlet energy, in two parts that depend on the map's scale differently. */
struct Energy {
  /** Sums of the squares of the singular values, and of their inverses, times the face area. */
  double stretch = 0.0;
  double compression = 0.0;
};

static Energy compute_energy_parts(const SLIMData &s, const Eigen::MatrixXd &uv)
{
  /* Added in an order that does not depend on the threads. */
  const int chunks_num = (s.f_num + FACES_GRAIN - 1) / FACES_GRAIN;
  std::vector<Energy> chunks(chunks_num);
  blender::threading::parallel_for(IndexRange(chunks_num), 1, [&](const IndexRange range) {
    for (const int64_t chunk : range) {
      Energy energy;
      const int end = std::min<int>(s.f_num, int(chunk + 1) * FACES_GRAIN);
      for (int face = int(chunk) * FACES_GRAIN; face < end; face++) {
        const Eigen::Matrix2d jacobian = face_jacobian(s, uv, face);
        const double squares = jacobian.squaredNorm() * s.M(face);
        const double determinant = jacobian.determinant();
        energy.stretch += squares;
        energy.compression += squares / (determinant * determinant);
      }
      chunks[chunk] = energy;
    }
  });
  Energy energy;
  for (const Energy &chunk : chunks) {
    energy.stretch += chunk.stretch;
    energy.compression += chunk.compression;
  }
  return energy;
}

static double compute_soft_const_energy(const SLIMData &s, const Eigen::MatrixXd &uv)
{
  double e = 0;
  for (int i = 0; i < s.b.rows(); i++) {
    e += s.soft_const_p * (s.bc.row(i) - uv.row(s.b(i))).squaredNorm();
  }
  return e;
}

static double compute_energy(const SLIMData &s, const Eigen::MatrixXd &uv)
{
  const Energy energy = compute_energy_parts(s, uv);
  return energy.stretch + energy.compression + compute_soft_const_energy(s, uv);
}

void slim_precompute(Eigen::MatrixXd &V,
                     Eigen::MatrixXi &F,
                     Eigen::MatrixXd &V_init,
                     SLIMData &data,
                     Eigen::VectorXi &b,
                     Eigen::MatrixXd &bc,
                     double soft_p)
{
  BLI_assert(data.valid);
  BLI_assert(F.cols() == 3);
  data.V = V;
  data.F = F;
  data.V_o = V_init;

  data.v_num = V.rows();
  data.f_num = F.rows();

  data.b = b;
  data.bc = bc;
  data.soft_const_p = soft_p;

  data.proximal_p = 0.0001;

  doublearea(V, F, data.M);
  data.M /= 2.;
  data.mesh_area = data.M.sum();

  data.gradients.resize(data.f_num);
  blender::threading::parallel_for(
      IndexRange(data.f_num), FACES_GRAIN, [&](const IndexRange range) {
        for (const int64_t face : range) {
          data.gradients[face] = face_gradients(
              V.row(F(face, 0)), V.row(F(face, 1)), V.row(F(face, 2)));
        }
      });

  data.energy = compute_energy(data, data.V_o) / data.mesh_area;
}

/**
 * Scale the mesh so that the energy is the lowest for the current map: when pins fix the scale of
 * the map, it is the mesh that has to follow.
 *
 * The energy when the Jacobians are scaled by `x` is `a * x^2 + b / x^2`, with the sums of the
 * squared singular values `a` and of their inverses `b`. Its derivative `2 * a * x - 2 * b / x^3`
 * is zero for `x^4 = b / a`.
 */
static void adapt_mesh_scale(SLIMData &s)
{
  const Energy energy = compute_energy_parts(s, s.V_o);
  const double scale = std::sqrt(std::sqrt(energy.compression / energy.stretch));
  for (FaceGradients &gradients : s.gradients) {
    gradients *= scale;
  }
}

/**
 * Stop when an iteration lowers the energy by a smaller part than this. More iterations would
 * still move the vertices a little (below 1e-4 of the map's size on the meshes tried), but not
 * lower the distortion measurably.
 */
static constexpr double CONVERGED = 1e-12;

/**
 * After this many iterations Newton's method takes over. The quadratic energy gets near the
 * solution from anywhere, but takes hundreds of iterations to settle when some faces stay
 * compressed: it underestimates how much their energy grows.
 */
static constexpr int NEWTON_START = 10;

void slim_solve(SLIMData &data, int iter_num)
{
  BLI_assert(data.valid);
  const bool are_pins_present = data.b.rows() > 0;

  if (are_pins_present) {
    data.energy = compute_energy(data, data.V_o) / data.mesh_area;
  }

  for (int i = 0; i < iter_num; i++) {
    const double previous_energy = data.energy;
    const Eigen::MatrixXd dest_res = next_map(data, i >= NEWTON_START);

    data.energy = flip_avoiding_line_search(
                      data.F,
                      data.V_o,
                      dest_res,
                      [&](const Eigen::MatrixXd &uv) { return compute_energy(data, uv); },
                      data.energy * data.mesh_area) /
                  data.mesh_area;

    if (are_pins_present) {
      adapt_mesh_scale(data);
      data.energy = compute_energy(data, data.V_o) / data.mesh_area;
    }
    if (previous_energy - data.energy <= CONVERGED * data.energy) {
      break;
    }
  }
}

}  // namespace slim
