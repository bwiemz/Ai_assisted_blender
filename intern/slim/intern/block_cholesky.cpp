/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup intern_slim
 */

#include "block_cholesky.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>

#include <Eigen/Dense>
#include <Eigen/OrderingMethods>
#include <Eigen/Sparse>

#include "BLI_assert.hh"
#include "BLI_task.hh"

namespace slim {

using blender::IndexRange;

/* -------------------------------------------------------------------- */
/** \name Analysis
 * \{ */

/** Neighbors of each vertex, grouped by vertex. */
struct Neighbors {
  std::vector<int> start;
  std::vector<int> indices;

  Neighbors(const int verts_num, const std::vector<int> &edges, const std::vector<int> &new_index)
      : start(verts_num + 1, 0), indices(edges.size())
  {
    for (const int vert : edges) {
      start[new_index[vert] + 1]++;
    }
    for (int i = 0; i < verts_num; i++) {
      start[i + 1] += start[i];
    }
    std::vector<int> next(start.begin(), start.end() - 1);
    for (size_t i = 0; i < edges.size(); i += 2) {
      const int a = new_index[edges[i]];
      const int b = new_index[edges[i + 1]];
      indices[next[a]++] = b;
      indices[next[b]++] = a;
    }
  }
};

/** Orders the vertices of a mesh so that eliminating them in that order fills in few blocks. */
class EliminationOrder {
 private:
  /** Parts this small are ordered by the degrees of their vertices. */
  static constexpr int LEAF_SIZE = 512;

  const Neighbors &neighbors_;
  const double *positions_;
  const int verts_num_;
  /** The part each vertex was last put in: 0 when it was taken out of all. */
  std::vector<int> part_;
  std::vector<int> local_index_;
  std::vector<double> distance_;
  int parts_num_ = 0;
  std::vector<int> order_;

 public:
  EliminationOrder(const Neighbors &neighbors, const double *positions, const int verts_num)
      : neighbors_(neighbors),
        positions_(positions),
        verts_num_(verts_num),
        part_(verts_num, 0),
        local_index_(verts_num, 0),
        distance_(verts_num, 0.0)
  {
  }

  /** The new index of each vertex. */
  std::vector<int> calculate()
  {
    std::vector<int> verts(verts_num_);
    for (int i = 0; i < verts_num_; i++) {
      verts[i] = i;
    }
    order_.reserve(verts_num_);
    this->order_part(verts);
    std::vector<int> new_index(verts_num_);
    for (int i = 0; i < verts_num_; i++) {
      new_index[order_[i]] = i;
    }
    return new_index;
  }

 private:
  /** Two halves of a part, and the vertices taken out of one of them to keep them apart. */
  struct Cut {
    std::vector<int> halves[2];
    std::vector<int> separator;
  };

  /** Cut at the median of the vertices' positions along a direction. */
  Cut cut_across(std::vector<int> &verts, const double x, const double y)
  {
    for (const int vert : verts) {
      distance_[vert] = positions_[vert] * x + positions_[verts_num_ + vert] * y;
    }
    const auto middle = verts.begin() + verts.size() / 2;
    std::nth_element(verts.begin(), middle, verts.end(), [&](const int a, const int b) {
      return distance_[a] != distance_[b] ? distance_[a] < distance_[b] : a < b;
    });
    Cut cut;
    cut.halves[0].assign(verts.begin(), middle);
    cut.halves[1].assign(middle, verts.end());
    const int first_part = parts_num_ + 1;
    parts_num_ += 2;
    for (int side = 0; side < 2; side++) {
      for (const int vert : cut.halves[side]) {
        part_[vert] = first_part + side;
      }
    }

    /* The vertices of either half that touch the other keep them apart: take the fewer. */
    std::vector<int> borders[2];
    for (int side = 0; side < 2; side++) {
      const int other_part = first_part + 1 - side;
      for (const int vert : cut.halves[side]) {
        const auto begin = neighbors_.indices.begin() + neighbors_.start[vert];
        const auto end = neighbors_.indices.begin() + neighbors_.start[vert + 1];
        if (std::any_of(begin, end, [&](const int other) { return part_[other] == other_part; })) {
          borders[side].push_back(vert);
        }
      }
    }
    const int side = borders[0].size() <= borders[1].size() ? 0 : 1;
    cut.separator = std::move(borders[side]);
    for (const int vert : cut.separator) {
      part_[vert] = 0;
    }
    std::vector<int> &half = cut.halves[side];
    half.erase(
        std::remove_if(half.begin(), half.end(), [&](const int vert) { return part_[vert] == 0; }),
        half.end());
    return cut;
  }

  /**
   * Cut the part in two halves, and put the vertices that keep them apart last: eliminating one
   * half does not touch the other (nested dissection).
   */
  void order_part(std::vector<int> &verts)
  {
    if (verts.size() <= LEAF_SIZE) {
      this->order_leaf(verts);
      return;
    }
    static constexpr double directions[][2] = {
        {1.0, 0.0}, {0.0, 1.0}, {M_SQRT1_2, M_SQRT1_2}, {M_SQRT1_2, -M_SQRT1_2}};
    Cut best = this->cut_across(verts, directions[0][0], directions[0][1]);
    for (int i = 1; i < 4; i++) {
      Cut cut = this->cut_across(verts, directions[i][0], directions[i][1]);
      if (cut.separator.size() < best.separator.size()) {
        best = std::move(cut);
      }
    }
    verts = {};
    this->order_part(best.halves[0]);
    this->order_part(best.halves[1]);
    this->order_leaf(best.separator);
  }

  /** Approximate minimum degree, counting the neighbors in the part only. */
  void order_leaf(const std::vector<int> &verts)
  {
    const int size = int(verts.size());
    if (size == 0) {
      return;
    }
    const int part = ++parts_num_;
    for (int i = 0; i < size; i++) {
      part_[verts[i]] = part;
      local_index_[verts[i]] = i;
    }
    std::vector<Eigen::Triplet<double>> triplets;
    for (int i = 0; i < size; i++) {
      triplets.emplace_back(i, i, 1.0);
      for (int k = neighbors_.start[verts[i]]; k < neighbors_.start[verts[i] + 1]; k++) {
        const int other = neighbors_.indices[k];
        if (part_[other] == part) {
          triplets.emplace_back(local_index_[other], i, 1.0);
        }
      }
    }
    Eigen::SparseMatrix<double> pattern(size, size);
    pattern.setFromTriplets(triplets.begin(), triplets.end());
    Eigen::PermutationMatrix<Eigen::Dynamic, Eigen::Dynamic, int> order;
    Eigen::AMDOrdering<int>()(pattern, order);
    for (int i = 0; i < size; i++) {
      order_.push_back(verts[order.indices()[i]]);
    }
  }
};

/** The elimination tree: the first row below the diagonal of each column of the factor, or -1. */
static std::vector<int> elimination_tree(const Neighbors &neighbors, const int verts_num)
{
  std::vector<int> parent(verts_num, -1);
  std::vector<int> ancestor(verts_num, -1);
  for (int row = 0; row < verts_num; row++) {
    for (int k = neighbors.start[row]; k < neighbors.start[row + 1]; k++) {
      int column = neighbors.indices[k];
      while (column != -1 && column < row) {
        const int next = ancestor[column];
        ancestor[column] = row;
        if (next == -1) {
          parent[column] = row;
        }
        column = next;
      }
    }
  }
  return parent;
}

/** The number of rows below the diagonal in each column of the factor. */
static std::vector<int> count_rows(const Neighbors &neighbors, const std::vector<int> &parent)
{
  const int verts_num = int(parent.size());
  std::vector<int> count(verts_num, 0);
  std::vector<int> last_row(verts_num, -1);
  for (int row = 0; row < verts_num; row++) {
    last_row[row] = row;
    for (int k = neighbors.start[row]; k < neighbors.start[row + 1]; k++) {
      for (int column = neighbors.indices[k]; column < row && last_row[column] != row;
           column = parent[column])
      {
        last_row[column] = row;
        count[column]++;
      }
    }
  }
  return count;
}

/**
 * Number the tree's vertices so that the vertices of each subtree follow each other, its root
 * last, and the root of the largest subtree right before its parent.
 */
static std::vector<int> postorder(const std::vector<int> &parent, const std::vector<int> &count)
{
  const int verts_num = int(parent.size());
  /* Children as linked lists, the one with the most rows last. A virtual root joins the trees. */
  std::vector<int> by_count(verts_num);
  for (int i = 0; i < verts_num; i++) {
    by_count[i] = i;
  }
  std::stable_sort(by_count.begin(), by_count.end(), [&](const int a, const int b) {
    return count[a] > count[b];
  });
  std::vector<int> first_child(verts_num + 1, -1);
  std::vector<int> next_sibling(verts_num, -1);
  for (const int i : by_count) {
    const int p = parent[i] == -1 ? verts_num : parent[i];
    next_sibling[i] = first_child[p];
    first_child[p] = i;
  }
  std::vector<int> new_index(verts_num);
  std::vector<int> stack = {verts_num};
  int next = 0;
  while (!stack.empty()) {
    const int vert = stack.back();
    const int child = first_child[vert];
    if (child != -1) {
      first_child[vert] = next_sibling[child];
      stack.push_back(child);
      continue;
    }
    stack.pop_back();
    if (vert != verts_num) {
      new_index[vert] = next++;
    }
  }
  return new_index;
}

/**
 * Whether storing `zeros` more values is worth it, to have one supernode of `size` vertices and
 * `rows_num` rows instead of two.
 */
static bool is_worth_merging(const int64_t zeros, const int64_t size, const int64_t rows_num)
{
  const int64_t total = size * (size + 1) / 2 + size * rows_num;
  if (size <= 4) {
    return true;
  }
  if (size <= 16) {
    return zeros * 5 < total;
  }
  return zeros * 20 < total;
}

/** Work of eliminating a supernode's columns, in multiplications of blocks. */
static int64_t elimination_work(const int64_t size, const int64_t rows_num)
{
  return size * (size + rows_num) * (size + rows_num);
}

/** Enough work for a task of its own. */
static constexpr int64_t SUBTREE_WORK = 100000;

void BlockCholesky::analyze(const int verts_num,
                            const std::vector<int> &edges,
                            const double *positions)
{
  verts_num_ = verts_num;
  supernodes_.clear();
  rows_.clear();
  subtrees_.clear();
  levels_.clear();

  /* The order, then the same order with subtrees together. */
  new_index_.resize(verts_num);
  for (int i = 0; i < verts_num; i++) {
    new_index_[i] = i;
  }
  new_index_ =
      EliminationOrder(Neighbors(verts_num, edges, new_index_), positions, verts_num).calculate();
  {
    const Neighbors neighbors(verts_num, edges, new_index_);
    const std::vector<int> parent = elimination_tree(neighbors, verts_num);
    const std::vector<int> order = postorder(parent, count_rows(neighbors, parent));
    for (int &index : new_index_) {
      index = order[index];
    }
  }
  const Neighbors neighbors(verts_num, edges, new_index_);
  const std::vector<int> parent = elimination_tree(neighbors, verts_num);
  const std::vector<int> count = count_rows(neighbors, parent);

  /* Group columns: those with the same rows, and those with nearly the same when they are few. */
  struct Group {
    int first, size, rows_num;
    int64_t zeros;
  };
  std::vector<Group> groups;
  for (int column = 0; column < verts_num; column++) {
    Group group = {column, 1, count[column], 0};
    while (!groups.empty()) {
      const Group &last = groups.back();
      const int last_parent = parent[group.first - 1];
      if (last_parent == -1 || last_parent >= group.first + group.size) {
        break;
      }
      const int size = last.size + group.size;
      const int64_t zeros = last.zeros + group.zeros +
                            int64_t(last.size) * (group.size + group.rows_num - last.rows_num);
      if (zeros != 0 && !is_worth_merging(zeros, size, group.rows_num)) {
        break;
      }
      group = {last.first, size, group.rows_num, zeros};
      groups.pop_back();
    }
    groups.push_back(group);
  }

  /* The rows of each supernode: its vertices' neighbors, and what its children pass on. */
  const int supernodes_num = int(groups.size());
  std::vector<int> supernode_of(verts_num);
  std::vector<int> first_child(supernodes_num, -1);
  std::vector<int> next_sibling(supernodes_num, -1);
  std::vector<int> seen_by(verts_num, -1);
  children_start_.assign(supernodes_num + 1, 0);
  int64_t factor_size = 0;
  for (int s = 0; s < supernodes_num; s++) {
    const Group &group = groups[s];
    const int end = group.first + group.size;
    const int rows_start = int(rows_.size());
    const auto add_row = [&](const int row) {
      if (row >= end && seen_by[row] != s) {
        seen_by[row] = s;
        rows_.push_back(row);
      }
    };
    for (int column = group.first; column < end; column++) {
      supernode_of[column] = s;
      for (int k = neighbors.start[column]; k < neighbors.start[column + 1]; k++) {
        add_row(neighbors.indices[k]);
      }
    }
    for (int child = first_child[s]; child != -1; child = next_sibling[child]) {
      const Supernode &node = supernodes_[child];
      for (int i = 0; i < node.rows_num; i++) {
        add_row(rows_[node.rows_start + i]);
      }
    }
    std::sort(rows_.begin() + rows_start, rows_.end());

    Supernode node;
    node.first = group.first;
    node.size = group.size;
    node.rows_start = rows_start;
    node.rows_num = int(rows_.size()) - rows_start;
    node.parent = -1;
    node.factor_start = factor_size;
    factor_size += int64_t(node.front_size()) * (2 * node.size);
    supernodes_.push_back(node);

    /* The parent has not been reached yet, but which it is follows from the first row. */
    if (node.rows_num != 0) {
      const int row = rows_[rows_start];
      const auto it = std::upper_bound(
          groups.begin() + s, groups.end(), row, [](const int value, const Group &other) {
            return value < other.first;
          });
      const int p = int(it - groups.begin()) - 1;
      supernodes_[s].parent = p;
      next_sibling[s] = first_child[p];
      first_child[p] = s;
      children_start_[p + 1]++;
    }
  }
  factor_.resize(factor_size);
  updates_.clear();
  updates_.resize(supernodes_num);

  for (int s = 0; s < supernodes_num; s++) {
    children_start_[s + 1] += children_start_[s];
  }
  children_.resize(children_start_.back());
  {
    std::vector<int> next(children_start_.begin(), children_start_.end() - 1);
    for (int s = 0; s < supernodes_num; s++) {
      if (supernodes_[s].parent != -1) {
        children_[next[supernodes_[s].parent]++] = s;
      }
    }
  }

  /* Where things go in the fronts. */
  const auto position_in_front = [&](const Supernode &node, const int row) {
    if (row < node.first + node.size) {
      return row - node.first;
    }
    const auto begin = rows_.begin() + node.rows_start;
    return node.size + int(std::lower_bound(begin, begin + node.rows_num, row) - begin);
  };
  parent_position_.resize(rows_.size());
  for (const Supernode &node : supernodes_) {
    for (int i = node.rows_start; i < node.rows_start + node.rows_num; i++) {
      parent_position_[i] = position_in_front(supernodes_[node.parent], rows_[i]);
    }
  }
  const auto block_target = [&](const int column, const int row, int64_t &target, int &stride) {
    const Supernode &node = supernodes_[supernode_of[column]];
    stride = node.front_size();
    target = node.factor_start + int64_t(2 * (column - node.first)) * stride +
             2 * position_in_front(node, row);
  };
  vert_target_.resize(verts_num);
  vert_stride_.resize(verts_num);
  for (int i = 0; i < verts_num; i++) {
    block_target(new_index_[i], new_index_[i], vert_target_[i], vert_stride_[i]);
  }
  const int edges_num = int(edges.size() / 2);
  edge_target_.resize(edges_num);
  edge_stride_.resize(edges_num);
  edge_transposed_.resize(edges_num);
  for (int i = 0; i < edges_num; i++) {
    const int a = new_index_[edges[2 * i]];
    const int b = new_index_[edges[2 * i + 1]];
    block_target(std::min(a, b), std::max(a, b), edge_target_[i], edge_stride_[i]);
    edge_transposed_[i] = a < b;
  }

  /* Split the work: whole subtrees while they are small, then one supernode at a time. */
  std::vector<int64_t> work(supernodes_num, 0);
  std::vector<int> subtree_start(supernodes_num);
  std::vector<int> depth(supernodes_num, -1);
  for (int s = 0; s < supernodes_num; s++) {
    subtree_start[s] = s;
    work[s] += elimination_work(supernodes_[s].size, supernodes_[s].rows_num);
    for (int c = children_start_[s]; c < children_start_[s + 1]; c++) {
      const int child = children_[c];
      work[s] += work[child];
      subtree_start[s] = std::min(subtree_start[s], subtree_start[child]);
    }
  }
  /* Neighboring subtrees that are smaller than that are joined into one task. */
  int64_t range_work = SUBTREE_WORK;
  for (int s = 0; s < supernodes_num; s++) {
    if (work[s] > SUBTREE_WORK) {
      depth[s] = 0;
      for (int c = children_start_[s]; c < children_start_[s + 1]; c++) {
        depth[s] = std::max(depth[s], depth[children_[c]] + 1);
      }
      levels_.resize(std::max(int(levels_.size()), depth[s] + 1));
      levels_[depth[s]].push_back(s);
      range_work = SUBTREE_WORK;
      continue;
    }
    if (supernodes_[s].parent != -1 && work[supernodes_[s].parent] <= SUBTREE_WORK) {
      continue;
    }
    const IndexRange range = IndexRange::from_begin_end(subtree_start[s], s + 1);
    if (range_work + work[s] <= SUBTREE_WORK) {
      subtrees_.back() = IndexRange::from_begin_end(subtrees_.back().start(), s + 1);
      range_work += work[s];
    }
    else {
      subtrees_.push_back(range);
      range_work = work[s];
    }
  }
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Factorization
 * \{ */

using Dense = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic>;
using Vector = Eigen::Matrix<double, Eigen::Dynamic, 1>;
using Stride = Eigen::OuterStride<>;

/** Columns eliminated together. */
static constexpr int PANEL = 4;
/** Fronts with more rows than this use matrix products that work in blocks for the cache. */
static constexpr int LARGE_FRONT = 96;

/** `target -= a * f[0] + b * f[1] + c * f[2] + d * f[3]` */
static inline void subtract_columns(double *__restrict target,
                                    const double *__restrict columns,
                                    const int64_t stride,
                                    const double (&factors)[PANEL],
                                    const int size)
{
  const double *a = columns;
  const double *b = columns + stride;
  const double *c = columns + 2 * stride;
  const double *d = columns + 3 * stride;
  for (int i = 0; i < size; i++) {
    target[i] -= a[i] * factors[0] + b[i] * factors[1] + c[i] * factors[2] + d[i] * factors[3];
  }
}

/**
 * Eliminate the first `columns_num` columns of a front.
 * \param front: Those columns, `size` rows each (only what is below the diagonal is used).
 * \param update: The lower triangle of the rest, a matrix of `size - columns_num` rows.
 */
static bool eliminate_small(double *front, const int size, const int columns_num, double *update)
{
  const int64_t stride = size;
  const int update_size = size - columns_num;
  int start = 0;
  for (; start < columns_num; start += PANEL) {
    const int width = std::min(PANEL, columns_num - start);
    /* The columns of the panel, one after the other. */
    for (int j = start; j < start + width; j++) {
      double *column = front + j * stride;
      for (int k = start; k < j; k++) {
        const double *other = front + k * stride;
        const double factor = other[j];
        for (int i = j; i < size; i++) {
          column[i] -= other[i] * factor;
        }
      }
      if (!(column[j] > 0.0 && std::isfinite(column[j]))) {
        return false;
      }
      const double scale = 1.0 / std::sqrt(column[j]);
      for (int i = j; i < size; i++) {
        column[i] *= scale;
      }
    }
    /* What it takes from the columns after it. */
    const double *panel = front + start * stride;
    if (width == PANEL) {
      for (int j = start + PANEL; j < columns_num; j++) {
        const double factors[PANEL] = {
            panel[j], panel[j + stride], panel[j + 2 * stride], panel[j + 3 * stride]};
        subtract_columns(front + j * stride + j, panel + j, stride, factors, size - j);
      }
      for (int j = 0; j < update_size; j++) {
        const int row = columns_num + j;
        const double factors[PANEL] = {
            panel[row], panel[row + stride], panel[row + 2 * stride], panel[row + 3 * stride]};
        subtract_columns(
            update + int64_t(j) * update_size + j, panel + row, stride, factors, update_size - j);
      }
    }
    else {
      /* The last columns: only the update is left. */
      for (int k = 0; k < width; k++) {
        const double *column = panel + k * stride + columns_num;
        for (int j = 0; j < update_size; j++) {
          double *target = update + int64_t(j) * update_size;
          const double factor = column[j];
          for (int i = j; i < update_size; i++) {
            target[i] -= column[i] * factor;
          }
        }
      }
    }
  }
  return true;
}

static bool eliminate_large(double *front, const int size, const int columns_num, double *update)
{
  const int update_size = size - columns_num;
  Eigen::Map<Dense, 0, Stride> diagonal(front, columns_num, columns_num, Stride(size));
  if (Eigen::internal::llt_inplace<double, Eigen::Lower>::blocked(diagonal) != -1 ||
      !std::isfinite(diagonal.diagonal().sum()))
  {
    return false;
  }
  if (update_size != 0) {
    Eigen::Map<Dense, 0, Stride> below(
        front + columns_num, update_size, columns_num, Stride(size));
    diagonal.triangularView<Eigen::Lower>().transpose().solveInPlace<Eigen::OnTheRight>(below);
    Eigen::Map<Dense> rest(update, update_size, update_size);
    rest.selfadjointView<Eigen::Lower>().rankUpdate(below, -1.0);
  }
  return true;
}

bool BlockCholesky::factorize_supernode(const int index)
{
  const Supernode &node = supernodes_[index];
  const int size = node.front_size();
  const int columns_num = 2 * node.size;
  const int update_size = size - columns_num;
  double *front = factor_.data() + node.factor_start;
  std::unique_ptr<double[]> update;
  if (update_size != 0) {
    update = std::make_unique<double[]>(size_t(update_size) * update_size);
  }

  /* Add what the children passed on. */
  for (int c = children_start_[index]; c < children_start_[index + 1]; c++) {
    const int child_index = children_[c];
    const Supernode &child = supernodes_[child_index];
    const int *position = parent_position_.data() + child.rows_start;
    const int child_size = 2 * child.rows_num;
    std::unique_ptr<double[]> passed = std::move(updates_[child_index]);
    for (int j = 0; j < child.rows_num; j++) {
      const double *source = passed.get() + int64_t(2 * j) * child_size;
      const int column = 2 * position[j];
      double *target = column < columns_num ?
                           front + int64_t(column) * size :
                           update.get() + int64_t(column - columns_num) * update_size -
                               columns_num;
      const int target_stride = column < columns_num ? size : update_size;
      for (int i = j; i < child.rows_num; i++) {
        const int row = 2 * position[i];
        target[row] += source[2 * i];
        target[row + 1] += source[2 * i + 1];
        target[target_stride + row] += source[child_size + 2 * i];
        target[target_stride + row + 1] += source[child_size + 2 * i + 1];
      }
    }
  }

  if (!(size > LARGE_FRONT ? eliminate_large(front, size, columns_num, update.get()) :
                             eliminate_small(front, size, columns_num, update.get())))
  {
    return false;
  }
  updates_[index] = std::move(update);
  return true;
}

bool BlockCholesky::factorize_supernodes(const IndexRange range)
{
  for (const int64_t index : range) {
    if (!this->factorize_supernode(int(index))) {
      return false;
    }
  }
  return true;
}

bool BlockCholesky::factorize(const std::vector<SymmetricBlock> &verts,
                              const std::vector<Block> &edges)
{
  using namespace blender;
  BLI_assert(int(verts.size()) == verts_num_ && edges.size() == edge_target_.size());
  std::memset(factor_.data(), 0, factor_.size() * sizeof(double));
  for (size_t i = 0; i < verts.size(); i++) {
    double *values = factor_.data() + vert_target_[i];
    values[0] = verts[i].uu;
    values[1] = verts[i].uv;
    values[vert_stride_[i]] = verts[i].uv;
    values[vert_stride_[i] + 1] = verts[i].vv;
  }
  for (size_t i = 0; i < edges.size(); i++) {
    double *values = factor_.data() + edge_target_[i];
    values[0] = edges[i].uu;
    values[1] = edge_transposed_[i] ? edges[i].uv : edges[i].vu;
    values[edge_stride_[i]] = edge_transposed_[i] ? edges[i].vu : edges[i].uv;
    values[edge_stride_[i] + 1] = edges[i].vv;
  }

  std::atomic<bool> succeeded = true;
  threading::parallel_for(IndexRange(subtrees_.size()), 1, [&](const IndexRange range) {
    for (const int64_t i : range) {
      if (!this->factorize_supernodes(subtrees_[i])) {
        succeeded = false;
      }
    }
  });
  for (const std::vector<int> &level : levels_) {
    if (!succeeded) {
      break;
    }
    threading::parallel_for(IndexRange(level.size()), 1, [&](const IndexRange range) {
      for (const int64_t i : range) {
        if (!this->factorize_supernode(level[i])) {
          succeeded = false;
        }
      }
    });
  }
  if (!succeeded) {
    for (std::unique_ptr<double[]> &update : updates_) {
      update.reset();
    }
  }
  return succeeded;
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Solution
 * \{ */

void BlockCholesky::solve(double *u, double *v) const
{
  std::vector<double> values(size_t(verts_num_) * 2);
  for (int i = 0; i < verts_num_; i++) {
    values[2 * new_index_[i]] = u[i];
    values[2 * new_index_[i] + 1] = v[i];
  }
  /* Down the columns of the factor... */
  for (const Supernode &node : supernodes_) {
    const int size = node.front_size();
    const int columns_num = 2 * node.size;
    const double *front = factor_.data() + node.factor_start;
    double *x = values.data() + 2 * node.first;
    const int *rows = rows_.data() + node.rows_start;
    for (int j = 0; j < columns_num; j++) {
      const double *column = front + int64_t(j) * size;
      const double value = x[j] / column[j];
      x[j] = value;
      for (int i = j + 1; i < columns_num; i++) {
        x[i] -= column[i] * value;
      }
      const double *below = column + columns_num;
      for (int i = 0; i < node.rows_num; i++) {
        values[2 * rows[i]] -= below[2 * i] * value;
        values[2 * rows[i] + 1] -= below[2 * i + 1] * value;
      }
    }
  }
  /* ... and back up its rows. */
  for (int s = int(supernodes_.size()) - 1; s >= 0; s--) {
    const Supernode &node = supernodes_[s];
    const int size = node.front_size();
    const int columns_num = 2 * node.size;
    const double *front = factor_.data() + node.factor_start;
    double *x = values.data() + 2 * node.first;
    const int *rows = rows_.data() + node.rows_start;
    for (int j = columns_num - 1; j >= 0; j--) {
      const double *column = front + int64_t(j) * size;
      const double *below = column + columns_num;
      double sum = x[j];
      for (int i = 0; i < node.rows_num; i++) {
        sum -= below[2 * i] * values[2 * rows[i]] + below[2 * i + 1] * values[2 * rows[i] + 1];
      }
      for (int i = j + 1; i < columns_num; i++) {
        sum -= column[i] * x[i];
      }
      x[j] = sum / column[j];
    }
  }
  for (int i = 0; i < verts_num_; i++) {
    u[i] = values[2 * new_index_[i]];
    v[i] = values[2 * new_index_[i] + 1];
  }
}

/** \} */

}  // namespace slim
