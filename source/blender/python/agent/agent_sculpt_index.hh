/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup pyagent
 *
 * A persistent spatial index for agent strokes and stamps on dense meshes: the paint BVH sculpt
 * mode builds (`bke::pbvh::Tree::from_mesh`, which reads a spatially organized mesh's groups
 * directly), kept per mesh between calls.
 *
 * - It stays valid while the mesh's face offsets and corner vertices are the same shared arrays.
 *   The index holds a user of each, so neither can be freed and their addresses reused while
 *   it exists, and a write to them copies them first (and so is seen).
 * - Its node bounds describe one positions array (the "source": the mesh positions or a shape
 *   key's data). The source is hashed in chunks; before each use every chunk is hashed again,
 *   and when any differs (an edit outside agent strokes, or another key) every leaf's bounds are
 *   recomputed. After an agent edit only the chunks it touched are hashed again.
 *
 * Python runs these with the GIL held for the cache, then releases it and locks the index's mutex
 * for the work; nothing waits for the GIL while holding that mutex.
 */

#pragma once

#include <memory>
#include <mutex>
#include <string>

#include "BLI_array.hh"
#include "BLI_bounds_types.hh"
#include "BLI_function_ref.hh"
#include "BLI_implicit_sharing_ptr.hh"
#include "BLI_math_matrix_types.hh"
#include "BLI_math_vector_types.hh"
#include "BLI_offset_indices.hh"
#include "BLI_span.hh"
#include "BLI_string_ref.hh"
#include "BLI_vector.hh"

#include "BKE_paint_bvh.hh"

namespace blender {
struct KeyBlock;
struct Mesh;
}  // namespace blender

namespace blender::agent {

/** The positions a stroke or stamp edits, and those that follow them. */
struct SculptTarget {
  /** A shape key's data, or the mesh positions. */
  MutableSpan<float3> positions;
  /** Get the same changes: the mesh positions under the basis key, and keys relative to it. */
  Vector<MutableSpan<float3>> followers;
  /** Null when the mesh positions are edited. */
  KeyBlock *key = nullptr;
  /** How the index names the positions: the key's name, or empty for the mesh positions. */
  std::string name;
};

/**
 * Resolve \a layer_key as `sculpt_stroke` does: the key it names; with none, the basis key when
 * the mesh has keys, else the mesh positions. Without \a write, the positions are only for reading
 * (shared data stays shared) and there are no followers. False with `ValueError` set when the
 * key is missing or does not match the mesh.
 */
bool sculpt_target(Mesh &mesh, const char *layer_key, bool write, SculptTarget &r_target);
/** Tag the updates an edit of \a target's positions needs. */
void sculpt_target_tag(Mesh &mesh, const SculptTarget &target);

class SculptIndex {
 public:
  bke::pbvh::Tree tree;
  /** Vertices used by no face: the tree holds none of them. */
  Vector<int> loose_verts;
  /** Per vertex: its slot in the running stroke's snapshot, else -1. */
  Array<int> slot;
  /** Whether any face has more than four corners (snapping then reads `Mesh::corner_tris`). */
  bool has_ngons = false;
  double build_seconds = 0.0;
  int verts_num = 0;
  int faces_num = 0;
  /** One stroke or edit at a time (the GIL is released while they run). */
  std::mutex mutex;

  SculptIndex(bke::pbvh::Tree tree) : tree(std::move(tree)) {}

  Span<bke::pbvh::MeshNode> nodes() const
  {
    return tree.nodes<bke::pbvh::MeshNode>();
  }

  /** Every leaf whose bounds come within \a radius of \a center (inclusive), in no set order. */
  void foreach_leaf_in_sphere(const float3 &center,
                              float radius,
                              FunctionRef<void(int leaf)> fn) const;
  /** Every leaf whose bounds overlap \a box (touching counts). */
  void foreach_leaf_in_box(const Bounds<float3> &box, FunctionRef<void(int leaf)> fn) const;
  /**
   * Leaves nearest first by the squared distance from \a co to their bounds, while that is below
   * the best found so far: \a fn gets the leaf and the best squared distance so far, and returns
   * the new best.
   */
  void foreach_leaf_nearest(const float3 &co, FunctionRef<float(int leaf, float best)> fn) const;
  /**
   * Leaves nearest first, by a lower bound of the distance from \a co (world space) to their
   * bounds moved by \a matrix, while that bound is not above the best found so far.
   */
  void foreach_leaf_nearest_world(const double3 &co,
                                  const double4x4 &matrix,
                                  FunctionRef<double(int leaf, double best)> fn) const;

  /** The vertex-to-edge map smoothing uses, built on first use and kept with the index. */
  GroupedSpan<int> vert_to_edge(const Mesh &mesh);

  /** Make the bounds describe \a source (named \a name), recomputing them if they do not. */
  void ensure_source(Span<float3> source, StringRef name);
  /**
   * After \a verts of the source moved: recompute the bounds of \a leaves and of every leaf their
   * bounds from before the edit overlap (which holds every leaf sharing their vertices), and hash
   * the chunks holding \a verts again.
   */
  void update_after_edit(Span<float3> source, Span<int> leaves, Span<int> verts);
  /** Approximate memory held, in bytes. */
  int64_t bytes() const;

 private:
  friend bool sculpt_index_matches(const SculptIndex &index, const Mesh &mesh);
  friend std::shared_ptr<SculptIndex> sculpt_index_ensure(const Mesh &mesh);

  ImplicitSharingPtr<> face_offsets_;
  ImplicitSharingPtr<> corner_verts_;
  ImplicitSharingPtr<> edges_;
  Array<int> vert_to_edge_offsets_;
  Array<int> vert_to_edge_indices_;
  std::string source_name_;
  /** A hash of each chunk of the source the bounds describe. */
  Array<uint64_t> chunk_hashes_;
};

/** The leaves of a paint BVH's \a nodes that hold faces, by node index. */
Vector<int> pbvh_leaves(Span<bke::pbvh::MeshNode> nodes);
/** Every leaf of \a nodes whose bounds overlap \a box (touching counts), in no set order. */
void foreach_leaf_in_box(Span<bke::pbvh::MeshNode> nodes,
                         const Bounds<float3> &box,
                         FunctionRef<void(int leaf)> fn);

/** Whether \a index was built for \a mesh's present topology. */
bool sculpt_index_matches(const SculptIndex &index, const Mesh &mesh);
/**
 * The index of \a mesh, built (with bounds over the mesh positions) when missing or no longer
 * matching its topology; building may drop the least recently used index of another mesh. Call
 * with the GIL held; the caller keeps the index alive while it uses it.
 */
std::shared_ptr<SculptIndex> sculpt_index_ensure(const Mesh &mesh);
/** The index of \a mesh when one is built and matches its topology, else null (GIL held). */
std::shared_ptr<SculptIndex> sculpt_index_find(const Mesh &mesh);
/**
 * Let go of the indexes whose mesh is no longer in the file or no longer has the topology they
 * were built for, so their arrays are freed (GIL held). Cheap: one pass over the file's meshes.
 */
void sculpt_index_prune();

}  // namespace blender::agent
