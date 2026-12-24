/* SPDX-FileCopyrightText: 2016 Michael Rabinovich
 *                         2023 Blender Authors
 *
 * SPDX-License-Identifier: MPL-2.0 */

/** \file
 * \ingroup intern_slim
 */

#pragma once

#include <Eigen/Dense>
#include <Eigen/Sparse>

#include <array>
#include <stdexcept>
#include <vector>

#include "block_cholesky.h"

namespace slim {

class SlimFailedException : public std::runtime_error {
 public:
  SlimFailedException() : std::runtime_error("Slim operation failed") {}
};

/* Derivatives in the plane of a face of the three functions that are 1 at one of its corners and 0
 * at the others. */
using FaceGradients = Eigen::Matrix<double, 2, 3>;

/* The quadratic energy that stands in for the symmetric Dirichlet energy near a map (formula (28)
 * in the paper): for a face, the squared distance of its Jacobian from the closest rotation,
 * weighted by a matrix. */
struct FaceProxy {
  SymmetricBlock weight_squared;
  /* The closest rotation: `[cos, -sin; sin, cos]`. */
  double cos;
  double sin;

  FaceProxy() = default;
  FaceProxy(const Eigen::Matrix2d &jacobian);
};

/* Compute a SLIM map as derived in "Scalable Locally Injective Maps" [Rabinovich et al. 2016].. */
struct SLIMData {
  bool valid = true;

  /* Input. */
  Eigen::MatrixXd V; /* #V by 3 list of mesh vertex positions. */
  Eigen::MatrixXi F; /* #F by 3/3 list of mesh faces (triangles). */

  /* Optional Input. */
  /* Soft constraints. */
  Eigen::VectorXi b;
  Eigen::MatrixXd bc;
  double soft_const_p;

  int reflection_mode;
  bool skipInitialization = false;
  bool validPreInitialization = false;
  double expectedSurfaceAreaOfResultingMap = 0;

  /* Output. */
  Eigen::MatrixXd V_o; /* #V by dim list of mesh vertex positions (dim = 2 for parametrization, 3
                          otherwise). */
  Eigen::MatrixXd
      oldUVs; /* #V by dim list of mesh vertex positions (dim = 2 for parametrization,. */
              /* 3 otherwise). */

  /* Weight-map for weighted parameterization. */
  bool withWeightedParameterization;
  Eigen::VectorXf weightmap;
  Eigen::VectorXf weightPerFaceMap;
  double weightInfluence;

  double energy; /* Objective value. */

  /* Internal. */
  Eigen::VectorXd M;
  double mesh_area;
  int v_num;
  int f_num;
  double proximal_p;

  std::vector<FaceGradients> gradients;
  std::vector<FaceProxy> face_proxies;

  /* The linear system: a block for each vertex and each edge. */
  std::vector<SymmetricBlock> vert_blocks;
  std::vector<Block> edge_blocks;
  /* For each corner of a face, the edge to the next one, and whether it is stored in that
   * direction. */
  struct FaceEdge {
    int index;
    bool is_forward;
  };
  std::vector<std::array<FaceEdge, 3>> face_edges;
  /* Its pattern does not change, and is analyzed once. */
  BlockCholesky cholesky;
};

/* Compute necessary information to start using SLIM
 * Inputs:
 *		V           #V by 3 list of mesh vertex positions
 *		F           #F by 3/3 list of mesh faces (triangles)
 *    b           list of boundary indices into V
 *    bc          #b by dim list of boundary conditions
 *    soft_p      Soft penalty factor (can be zero)
 */
void slim_precompute(Eigen::MatrixXd &V,
                     Eigen::MatrixXi &F,
                     Eigen::MatrixXd &V_init,
                     SLIMData &data,
                     Eigen::VectorXi &b,
                     Eigen::MatrixXd &bc,
                     double soft_p);

/* Run iter_num iterations of SLIM, or less when the map does not change anymore
 * Outputs:
 *    V_o (in SLIMData): #V by dim list of mesh vertex positions
 */
void slim_solve(SLIMData &data, int iter_num);

}  // namespace slim
