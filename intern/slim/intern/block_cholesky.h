/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup intern_slim
 */

#pragma once

#include <memory>
#include <vector>

#include "BLI_index_range.hh"

namespace slim {

/** A symmetric 2x2 block: `[uu, uv; uv, vv]`. */
struct SymmetricBlock {
  double uu = 0.0;
  double uv = 0.0;
  double vv = 0.0;
};

/** A 2x2 block: `[uu, uv; vu, vv]`. */
struct Block {
  double uu = 0.0;
  double uv = 0.0;
  double vu = 0.0;
  double vv = 0.0;
};

/**
 * Cholesky factorization of the symmetric positive definite matrices that share one pattern of
 * non-zero 2x2 blocks: a block for each vertex of a mesh, on the diagonal, and one for each edge.
 *
 * #analyze finds what depends on the pattern only: the order of elimination, and which columns of
 * the factor have the same rows. #factorize works on those columns together, as dense matrices
 * (the multifrontal method), independent parts of the mesh at the same time. The result does not
 * depend on the number of threads.
 */
class BlockCholesky {
 public:
  /**
   * \param edges: The two vertices of each edge, `2 * edges_num` indices. No edge may be given
   * twice, nor have the same vertex at both ends.
   * \param positions: Two coordinates for each vertex, first the X of all, such that vertices that
   * share an edge are near each other: they only choose a good order.
   */
  void analyze(int verts_num, const std::vector<int> &edges, const double *positions);

  bool is_analyzed() const
  {
    return verts_num_ != 0;
  }

  /**
   * \param verts: The block on the diagonal for each vertex.
   * \param edges: The block for each edge, in the order given to #analyze: the first vertex' rows,
   * the second one's columns.
   * \return False when the matrix is not positive definite (numerically): #solve is not to be
   * used.
   */
  bool factorize(const std::vector<SymmetricBlock> &verts, const std::vector<Block> &edges);

  /**
   * Replace the right hand side with the solution, using the last factorization.
   * \param u, v: `verts_num` values each.
   */
  void solve(double *u, double *v) const;

 private:
  /**
   * Successive columns of the factor with the same rows below them. The front of a supernode is
   * the dense matrix of its columns and those rows.
   */
  struct Supernode {
    /** The first of its vertices, in the order of elimination, and how many there are. */
    int first;
    int size;
    /** Its rows below the diagonal block, in #rows_: vertices in the order of elimination. */
    int rows_start;
    int rows_num;
    /** The supernode its rows are passed to, or -1. */
    int parent;
    /** Start of its columns in #factor_, `2 * (size + rows_num)` values each. */
    int64_t factor_start;

    int front_size() const
    {
      return 2 * (size + rows_num);
    }
  };

  bool factorize_supernode(int index);
  bool factorize_supernodes(blender::IndexRange range);

  int verts_num_ = 0;
  /** The place of each vertex in the order of elimination. */
  std::vector<int> new_index_;
  std::vector<Supernode> supernodes_;
  std::vector<int> rows_;
  /** For each of #rows_, its place in the parent's front, counted in vertices. */
  std::vector<int> parent_position_;
  /** The children of each supernode, grouped by it. */
  std::vector<int> children_start_;
  std::vector<int> children_;
  /** Where the top left value of each vertex' and each edge's block goes in #factor_. */
  std::vector<int64_t> vert_target_;
  std::vector<int64_t> edge_target_;
  /** The number of values between columns there. */
  std::vector<int> vert_stride_;
  std::vector<int> edge_stride_;
  /** Whether an edge's first vertex is eliminated first, so that its block is stored transposed.
   */
  std::vector<bool> edge_transposed_;
  /** Subtrees done by one thread each, then the supernodes above them, grouped by depth. */
  std::vector<blender::IndexRange> subtrees_;
  std::vector<std::vector<int>> levels_;

  std::vector<double> factor_;
  /** What each supernode takes from the rows it passes to its parent, while that needs it. */
  std::vector<std::unique_ptr<double[]>> updates_;
};

}  // namespace slim
