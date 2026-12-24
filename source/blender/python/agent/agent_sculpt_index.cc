/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup pyagent
 *
 * The persistent sculpt index (see agent_sculpt_index.hh), and the calls a VDM stamp makes on a
 * dense mesh: `_agent.sculpt_query`, `sculpt_gather`, `sculpt_offset` and `sculpt_area_normal`,
 * each touching only the part of the mesh the stamp reaches.
 */

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <queue>
#include <utility>

#include "BLI_array_utils.hh"
#include "BLI_bit_vector.hh"
#include "BLI_bounds.hh"
#include "BLI_index_mask.hh"
#include "BLI_listbase.hh"
#include "BLI_map.hh"
#include "BLI_math_matrix.hh"
#include "BLI_math_vector.hh"
#include "BLI_task.hh"
#include "BLI_time.hh"

#include "BKE_attribute.hh"
#include "BKE_attribute_storage.hh"
#include "BKE_blender.hh"
#include "BKE_callbacks.hh"
#include "BKE_global.hh"
#include "BKE_key.hh"
#include "BKE_list.hh"
#include "BKE_main.hh"
#include "BKE_mesh.hh"
#include "BKE_mesh_mapping.hh"
#include "BKE_mesh_types.hh"

#include "DEG_depsgraph.hh"

#include "DNA_key_types.h"
#include "DNA_mesh_types.h"

#include "agent_py_module.hh"
#include "agent_py_util.hh"
#include "agent_sculpt_index.hh"

namespace blender::agent {

/** Indexes kept at once; building one more drops the least recently used. */
static constexpr int MAX_INDEXES = 3;
/** Positions per hashed chunk of the source. */
static constexpr int64_t HASH_CHUNK = 65536;

/* -------------------------------------------------------------------- */
/** \name Targets
 * \{ */

static std::string key_names(const Key &key)
{
  std::string names;
  for (const KeyBlock &block : key.block) {
    names += names.empty() ? "" : ", ";
    names += block.name;
  }
  return names;
}

bool sculpt_target(Mesh &mesh, const char *layer_key, const bool write, SculptTarget &r_target)
{
  Key *key = mesh.key;
  KeyBlock *target_key = nullptr;
  if (layer_key != nullptr) {
    if (key == nullptr) {
      value_error("mesh '%s' has no shape keys; add a layer first (agent.sculpt.layer)",
                  mesh.id.name + 2);
      return false;
    }
    target_key = BKE_keyblock_find_name(key, layer_key);
    if (target_key == nullptr) {
      value_error("no shape key named '%s'; keys: %s", layer_key, key_names(*key).c_str());
      return false;
    }
  }
  else if (key != nullptr && key->refkey != nullptr) {
    target_key = key->refkey;
  }
  r_target = {};
  if (target_key == nullptr) {
    r_target.positions = write ? mesh.vert_positions_for_write() :
                                 MutableSpan<float3>(
                                     const_cast<float3 *>(mesh.vert_positions().data()),
                                     mesh.verts_num);
    return true;
  }
  if (target_key->totelem != mesh.verts_num || target_key->data == nullptr) {
    value_error("shape key '%s' has %d points but the mesh has %d vertices",
                target_key->name,
                target_key->totelem,
                mesh.verts_num);
    return false;
  }
  r_target.key = target_key;
  r_target.name = target_key->name;
  r_target.positions = {static_cast<float3 *>(target_key->data), target_key->totelem};
  if (!write) {
    return true;
  }
  if (target_key == key->refkey) {
    /* The basis key and the mesh positions are kept in sync. */
    r_target.followers.append(mesh.vert_positions_for_write());
  }
  const int index = BLI_findindex(&key->block, target_key);
  if (const std::optional<Array<bool>> dependent = BKE_keyblock_get_dependent_keys(key, index)) {
    for (const auto [i, other] : key->block.enumerate()) {
      if (&other != target_key && (*dependent)[i] && other.totelem == mesh.verts_num) {
        r_target.followers.append({static_cast<float3 *>(other.data), other.totelem});
      }
    }
  }
  return true;
}

void sculpt_target_tag(Mesh &mesh, const SculptTarget &target)
{
  if (target.key == nullptr || target.key == mesh.key->refkey) {
    mesh.tag_positions_changed();
  }
  if (mesh.key != nullptr) {
    DEG_id_tag_update(&mesh.key->id, ID_RECALC_GEOMETRY | ID_RECALC_SYNC_TO_EVAL);
  }
  DEG_id_tag_update(&mesh.id, ID_RECALC_GEOMETRY | ID_RECALC_SYNC_TO_EVAL);
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Traversal
 * \{ */

static bool is_leaf(const bke::pbvh::Node &node)
{
  return node.flag_ & bke::pbvh::Node::Leaf;
}

static bool is_empty(const Bounds<float3> &box)
{
  return !(box.min.x <= box.max.x && box.min.y <= box.max.y && box.min.z <= box.max.z);
}

/**
 * Squared distance from \a co to \a box, summed by axis as `math::distance_squared` sums it (so
 * no point in the box is nearer than the box); infinite for an empty box.
 */
static float box_distance_sq(const Bounds<float3> &box, const float3 &co)
{
  if (is_empty(box)) {
    return std::numeric_limits<float>::infinity();
  }
  float3 d(0.0f);
  for (int axis = 0; axis < 3; axis++) {
    if (co[axis] < box.min[axis]) {
      d[axis] = co[axis] - box.min[axis];
    }
    else if (co[axis] > box.max[axis]) {
      d[axis] = co[axis] - box.max[axis];
    }
  }
  return math::length_squared(d);
}

void SculptIndex::foreach_leaf_in_sphere(const float3 &center,
                                         const float radius,
                                         const FunctionRef<void(int leaf)> fn) const
{
  const Span<bke::pbvh::MeshNode> nodes = this->nodes();
  if (nodes.is_empty()) {
    return;
  }
  const float radius_sq = radius * radius;
  Vector<int, 64> stack = {0};
  while (!stack.is_empty()) {
    const int i = stack.pop_last();
    const bke::pbvh::MeshNode &node = nodes[i];
    if (!(box_distance_sq(node.bounds_, center) <= radius_sq)) {
      continue;
    }
    if (is_leaf(node)) {
      fn(i);
    }
    else {
      stack.append(node.children_offset_);
      stack.append(node.children_offset_ + 1);
    }
  }
}

Vector<int> pbvh_leaves(const Span<bke::pbvh::MeshNode> nodes)
{
  Vector<int> leaves;
  for (const int i : nodes.index_range()) {
    if (is_leaf(nodes[i]) && !nodes[i].faces().is_empty()) {
      leaves.append(i);
    }
  }
  return leaves;
}

void SculptIndex::foreach_leaf_in_box(const Bounds<float3> &box,
                                      const FunctionRef<void(int leaf)> fn) const
{
  agent::foreach_leaf_in_box(this->nodes(), box, fn);
}

void foreach_leaf_in_box(const Span<bke::pbvh::MeshNode> nodes,
                         const Bounds<float3> &box,
                         const FunctionRef<void(int leaf)> fn)
{
  if (nodes.is_empty() || is_empty(box)) {
    return;
  }
  Vector<int, 64> stack = {0};
  while (!stack.is_empty()) {
    const int i = stack.pop_last();
    const bke::pbvh::MeshNode &node = nodes[i];
    const Bounds<float3> &b = node.bounds_;
    if (is_empty(b) || b.min.x > box.max.x || b.min.y > box.max.y || b.min.z > box.max.z ||
        b.max.x < box.min.x || b.max.y < box.min.y || b.max.z < box.min.z)
    {
      continue;
    }
    if (is_leaf(node)) {
      fn(i);
    }
    else {
      stack.append(node.children_offset_);
      stack.append(node.children_offset_ + 1);
    }
  }
}

void SculptIndex::foreach_leaf_nearest(const float3 &co,
                                       const FunctionRef<float(int leaf, float best)> fn) const
{
  const Span<bke::pbvh::MeshNode> nodes = this->nodes();
  if (nodes.is_empty()) {
    return;
  }
  using Entry = std::pair<float, int>;
  std::priority_queue<Entry, std::vector<Entry>, std::greater<>> queue;
  queue.emplace(box_distance_sq(nodes[0].bounds_, co), 0);
  float best = std::numeric_limits<float>::max();
  while (!queue.empty()) {
    const auto [distance_sq, i] = queue.top();
    queue.pop();
    /* Nothing in a node this far can be strictly nearer (the callers keep strictly nearer). */
    if (!(distance_sq < best)) {
      break;
    }
    const bke::pbvh::MeshNode &node = nodes[i];
    if (is_leaf(node)) {
      best = fn(i, best);
      continue;
    }
    for (const int child : {node.children_offset_, node.children_offset_ + 1}) {
      const float child_sq = box_distance_sq(nodes[child].bounds_, co);
      if (child_sq < best) {
        queue.emplace(child_sq, child);
      }
    }
  }
}

/** \a p moved by \a matrix, summed as numpy's `p @ linear.T + offset`. */
static double3 transform_point_double(const double4x4 &matrix, const float3 &p)
{
  double3 w;
  for (int row = 0; row < 3; row++) {
    w[row] = (double(p.x) * matrix[0][row] + double(p.y) * matrix[1][row] +
              double(p.z) * matrix[2][row]) +
             matrix[3][row];
  }
  return w;
}

/** A lower bound of the distance from \a co to \a box moved by \a matrix. */
static double world_box_distance(const Bounds<float3> &box,
                                 const double4x4 &matrix,
                                 const double3 &co)
{
  if (is_empty(box)) {
    return std::numeric_limits<double>::infinity();
  }
  /* The moved box lies inside the bounds of its moved corners. */
  double3 lo(std::numeric_limits<double>::max());
  double3 hi(-std::numeric_limits<double>::max());
  for (int corner = 0; corner < 8; corner++) {
    const double3 w = transform_point_double(matrix,
                                             float3((corner & 1) ? box.max.x : box.min.x,
                                                    (corner & 2) ? box.max.y : box.min.y,
                                                    (corner & 4) ? box.max.z : box.min.z));
    lo = math::min(lo, w);
    hi = math::max(hi, w);
  }
  double distance_sq = 0.0;
  for (int axis = 0; axis < 3; axis++) {
    const double d = std::max({lo[axis] - co[axis], co[axis] - hi[axis], 0.0});
    distance_sq += d * d;
  }
  /* Slack for rounding: a bound, not an exact distance. */
  return std::max(0.0, std::sqrt(distance_sq) * (1.0 - 1e-9) - 1e-12);
}

void SculptIndex::foreach_leaf_nearest_world(const double3 &point,
                                             const double4x4 &matrix,
                                             const FunctionRef<double(int, double)> fn) const
{
  const Span<bke::pbvh::MeshNode> nodes = this->nodes();
  if (nodes.is_empty()) {
    return;
  }
  using Entry = std::pair<double, int>;
  std::priority_queue<Entry, std::vector<Entry>, std::greater<>> queue;
  queue.emplace(world_box_distance(nodes[0].bounds_, matrix, point), 0);
  double best = std::numeric_limits<double>::max();
  while (!queue.empty()) {
    const auto [distance, i] = queue.top();
    queue.pop();
    /* Not "at or above": a tie with the best goes to the lower face index, which may lie here. */
    if (distance > best) {
      break;
    }
    const bke::pbvh::MeshNode &node = nodes[i];
    if (is_leaf(node)) {
      best = fn(i, best);
      continue;
    }
    for (const int child : {node.children_offset_, node.children_offset_ + 1}) {
      const double child_distance = world_box_distance(nodes[child].bounds_, matrix, point);
      if (child_distance <= best) {
        queue.emplace(child_distance, child);
      }
    }
  }
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name The index
 * \{ */

static const ImplicitSharingInfo *attribute_sharing_info(const Mesh &mesh, const StringRef name)
{
  const bke::Attribute *attribute = mesh.attribute_storage.wrap().lookup(name);
  if (attribute == nullptr) {
    return nullptr;
  }
  const auto *array = std::get_if<bke::GList::ArrayData>(&attribute->data().data());
  return array ? array->sharing_info.get() : nullptr;
}

/** A user of \a info, or null. */
static ImplicitSharingPtr<> hold(const ImplicitSharingInfo *info)
{
  if (info == nullptr) {
    return {};
  }
  info->add_user();
  return ImplicitSharingPtr<>(info);
}

GroupedSpan<int> SculptIndex::vert_to_edge(const Mesh &mesh)
{
  const ImplicitSharingInfo *edges = attribute_sharing_info(mesh, ".edge_verts");
  if (edges == nullptr || edges_.get() != edges) {
    /* Without sharing info the edges cannot be told from new ones: build every time. */
    edges_ = hold(edges);
    bke::mesh::build_vert_to_edge_map(
        mesh.edges(), mesh.verts_num, vert_to_edge_offsets_, vert_to_edge_indices_);
  }
  return {OffsetIndices<int>(vert_to_edge_offsets_), vert_to_edge_indices_};
}

static int64_t chunks_num(const int64_t size)
{
  return (size + HASH_CHUNK - 1) / HASH_CHUNK;
}

/** Changes whenever a bit of \a chunk does: each step is a bijection of the running value. */
static uint64_t hash_chunk(const Span<float3> chunk)
{
  constexpr uint64_t multiplier = 0x9E3779B97F4A7C15ull;
  uint64_t hash = uint64_t(chunk.size()) * multiplier;
  for (const float3 &position : chunk) {
    uint32_t words[3];
    std::memcpy(words, &position, sizeof(words));
    for (const uint32_t word : words) {
      hash = (hash ^ word) * multiplier;
    }
  }
  return hash;
}

static Array<uint64_t> hash_chunks(const Span<float3> source)
{
  Array<uint64_t> hashes(chunks_num(source.size()));
  threading::parallel_for(hashes.index_range(), 1, [&](const IndexRange range) {
    for (const int64_t chunk : range) {
      hashes[chunk] = hash_chunk(source.slice_safe(chunk * HASH_CHUNK, HASH_CHUNK));
    }
  });
  return hashes;
}

void SculptIndex::ensure_source(const Span<float3> source, const StringRef name)
{
  Array<uint64_t> hashes = hash_chunks(source);
  if (name == source_name_ && hashes.as_span() == chunk_hashes_.as_span()) {
    return;
  }
  IndexMaskMemory memory;
  tree.tag_positions_changed(bke::pbvh::all_leaf_nodes(tree, memory));
  tree.update_bounds_mesh(source);
  source_name_ = name;
  chunk_hashes_ = std::move(hashes);
}

void SculptIndex::update_after_edit(const Span<float3> source,
                                    const Span<int> leaves,
                                    const Span<int> verts)
{
  const Span<bke::pbvh::MeshNode> nodes = this->nodes();
  BitVector<> dirty(nodes.size(), false);
  for (const int leaf : leaves) {
    /* The leaf's bounds are still those from before the edit: every leaf that shares one of
     * its vertices held that vertex then, so their bounds overlap. */
    this->foreach_leaf_in_box(nodes[leaf].bounds_, [&](const int other) { dirty[other].set(); });
  }
  IndexMaskMemory memory;
  const IndexMask mask = IndexMask::from_bits(dirty, memory);
  if (!mask.is_empty()) {
    tree.tag_positions_changed(mask);
    tree.update_bounds_mesh(source);
  }
  if (chunk_hashes_.size() != chunks_num(source.size())) {
    chunk_hashes_ = hash_chunks(source);
    return;
  }
  BitVector<> changed(chunk_hashes_.size(), false);
  for (const int vert : verts) {
    changed[vert / HASH_CHUNK].set();
  }
  IndexMaskMemory chunk_memory;
  IndexMask::from_bits(changed, chunk_memory)
      .foreach_index(
          [&](const int chunk) {
            chunk_hashes_[chunk] = hash_chunk(
                source.slice_safe(int64_t(chunk) * HASH_CHUNK, HASH_CHUNK));
          },
          exec_mode::grain_size(1));
}

int64_t SculptIndex::bytes() const
{
  int64_t bytes = sizeof(*this) + slot.as_span().size_in_bytes() +
                  loose_verts.as_span().size_in_bytes() + chunk_hashes_.as_span().size_in_bytes() +
                  vert_to_edge_offsets_.as_span().size_in_bytes() +
                  vert_to_edge_indices_.as_span().size_in_bytes() +
                  /* The tree's face order. */
                  int64_t(faces_num) * int64_t(sizeof(int));
  for (const bke::pbvh::MeshNode &node : this->nodes()) {
    /* The node's vertex set: its keys and about two 16-bit slots per key. */
    bytes += int64_t(sizeof(node)) + node.all_verts().size() * int64_t(sizeof(int) + 4);
  }
  return bytes;
}

bool sculpt_index_matches(const SculptIndex &index, const Mesh &mesh)
{
  return index.verts_num == mesh.verts_num && index.faces_num == mesh.faces_num &&
         index.face_offsets_.get() == mesh.runtime->face_offsets_sharing_info &&
         index.corner_verts_.get() == attribute_sharing_info(mesh, ".corner_vert");
}

/** Session UID to index, and the use order (least recent first). Used with the GIL held. */
struct IndexCache {
  Map<uint32_t, std::shared_ptr<SculptIndex>> indexes;
  Vector<uint32_t> order;

  void touch(const uint32_t uid)
  {
    order.remove_if([&](const uint32_t other) { return other == uid; });
    order.append(uid);
  }
  void drop(const uint32_t uid)
  {
    indexes.remove(uid);
    order.remove_if([&](const uint32_t other) { return other == uid; });
  }
  void clear()
  {
    indexes.clear();
    order.clear();
  }
};

static IndexCache &cache()
{
  static IndexCache cache;
  return cache;
}

std::shared_ptr<SculptIndex> sculpt_index_find(const Mesh &mesh)
{
  const std::shared_ptr<SculptIndex> *found = cache().indexes.lookup_ptr(mesh.id.session_uid);
  if (found == nullptr || !sculpt_index_matches(**found, mesh)) {
    return nullptr;
  }
  return *found;
}

void sculpt_index_prune()
{
  IndexCache &indexes = cache();
  if (indexes.indexes.is_empty() || G_MAIN == nullptr) {
    return;
  }
  Map<uint32_t, const Mesh *> meshes;
  for (const Mesh &mesh : G_MAIN->meshes) {
    if (indexes.indexes.contains(mesh.id.session_uid)) {
      meshes.add(mesh.id.session_uid, &mesh);
    }
  }
  Vector<uint32_t> stale;
  for (const auto item : indexes.indexes.items()) {
    const Mesh *const *mesh = meshes.lookup_ptr(item.key);
    if (mesh == nullptr || !sculpt_index_matches(*item.value, **mesh)) {
      stale.append(item.key);
    }
  }
  for (const uint32_t uid : stale) {
    indexes.drop(uid);
  }
}

/**
 * The indexes belong to the file they were built in: once another is loaded their meshes are gone,
 * and their arrays (GBs at 100M faces) must not stay held until the next stroke prunes them.
 */
static void clear_on_load(Main * /*bmain*/,
                          PointerRNA ** /*pointers*/,
                          const int /*pointers_num*/,
                          void * /*arg*/)
{
  cache().clear();
}

void sculpt_index_module_init()
{
  static bool done = false;
  if (done) {
    return;
  }
  done = true;
  static bCallbackFuncStore load_pre = {nullptr, nullptr, clear_on_load, nullptr, 0};
  BKE_callback_add(&load_pre, BKE_CB_EVT_LOAD_PRE);
  /* Before static destruction, while the guarded allocator still counts what the trees free. */
  BKE_blender_atexit_register([](void * /*user_data*/) { cache().clear(); }, nullptr);
}

std::shared_ptr<SculptIndex> sculpt_index_ensure(const Mesh &mesh)
{
  sculpt_index_prune();
  IndexCache &indexes = cache();
  const uint32_t uid = mesh.id.session_uid;
  if (std::shared_ptr<SculptIndex> index = sculpt_index_find(mesh)) {
    indexes.touch(uid);
    return index;
  }
  /* A stale index of this mesh first: the old topology need not stay alive for the new one. */
  indexes.drop(uid);
  while (indexes.order.size() >= MAX_INDEXES) {
    indexes.drop(indexes.order.first());
  }
  const double start = BLI_time_now_seconds();
  auto index = std::make_shared<SculptIndex>(bke::pbvh::Tree::from_mesh(mesh));
  index->verts_num = mesh.verts_num;
  index->faces_num = mesh.faces_num;
  index->face_offsets_ = hold(mesh.runtime->face_offsets_sharing_info);
  index->corner_verts_ = hold(attribute_sharing_info(mesh, ".corner_vert"));
  index->slot.reinitialize(mesh.verts_num);
  index->slot.fill(-1);
  mesh.verts_no_face().foreach_index([&](const int vert) { index->loose_verts.append(vert); });
  const OffsetIndices<int> faces = mesh.faces();
  index->has_ngons = threading::parallel_reduce(
      faces.index_range(),
      4096,
      false,
      [&](const IndexRange range, const bool found) {
        if (found) {
          return true;
        }
        for (const int face : range) {
          if (faces[face].size() > 4) {
            return true;
          }
        }
        return false;
      },
      std::logical_or<>());
  /* The tree's bounds are over the mesh positions. */
  index->source_name_ = "";
  index->chunk_hashes_ = hash_chunks(mesh.vert_positions());
  index->build_seconds = BLI_time_now_seconds() - start;
  indexes.order.append(uid);
  indexes.indexes.add_new(uid, index);
  return index;
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Python entry points
 * \{ */

static PyObject *py_sculpt_index_info(PyObject * /*self*/, PyObject *value)
{
  const Mesh *mesh = mesh_from_py(value, "mesh");
  if (mesh == nullptr) {
    return nullptr;
  }
  const std::shared_ptr<SculptIndex> index = sculpt_index_find(*mesh);
  const int held = int(cache().indexes.size());
  /* Whether the mesh carries the spatial groups a tree is built from fastest (by
   * sculpt mode, and by this index); they are runtime data, lost on any topology change. */
  PyObject *spatial = mesh->runtime->spatial_groups ? Py_True : Py_False;
  if (index == nullptr) {
    return Py_BuildValue(
        "{s:O,s:i,s:O}", "built", Py_False, "held", held, "spatially_organized", spatial);
  }
  int64_t leaves = 0;
  int64_t bytes = 0;
  {
    /* No holder of the mutex waits for the GIL. */
    std::lock_guard lock(index->mutex);
    for (const bke::pbvh::MeshNode &node : index->nodes()) {
      leaves += is_leaf(node) ? 1 : 0;
    }
    bytes = index->bytes();
  }
  return Py_BuildValue("{s:O,s:i,s:O,s:L,s:L,s:d,s:i,s:i}",
                       "built",
                       Py_True,
                       "held",
                       held,
                       "spatially_organized",
                       spatial,
                       "nodes",
                       (long long)leaves,
                       "bytes",
                       (long long)bytes,
                       "build_seconds",
                       index->build_seconds,
                       "verts",
                       index->verts_num,
                       "faces",
                       index->faces_num);
}

static PyObject *py_sculpt_index_drop(PyObject * /*self*/, PyObject *value)
{
  const Mesh *mesh = mesh_from_py(value, "mesh");
  if (mesh == nullptr) {
    return nullptr;
  }
  cache().drop(mesh->id.session_uid);
  Py_RETURN_NONE;
}

static bool finite3(const float3 &v)
{
  return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

static PyObject *py_sculpt_query(PyObject * /*self*/, PyObject *args, PyObject *kw)
{
  PyObject *py_mesh, *py_center;
  float radius;
  const char *layer_key = nullptr;
  static const char *kwlist[] = {"mesh", "center", "radius", "layer_key", nullptr};
  if (!PyArg_ParseTupleAndKeywords(args,
                                   kw,
                                   "OOf|$z:sculpt_query",
                                   const_cast<char **>(kwlist),
                                   &py_mesh,
                                   &py_center,
                                   &radius,
                                   &layer_key))
  {
    return nullptr;
  }
  Mesh *mesh = mesh_from_py(py_mesh, "mesh");
  float3 center;
  if (mesh == nullptr || !float3_from_py(py_center, "center", center)) {
    return nullptr;
  }
  if (!finite3(center) || !(radius >= 0.0f) || !std::isfinite(radius)) {
    return value_error("center and radius must be finite (radius not negative)");
  }
  SculptTarget target;
  if (!sculpt_target(*mesh, layer_key, false, target)) {
    return nullptr;
  }
  const std::shared_ptr<SculptIndex> index = sculpt_index_ensure(*mesh);
  Vector<int> verts;
  Py_BEGIN_ALLOW_THREADS;
  {
    std::lock_guard lock(index->mutex);
    const Span<float3> positions = target.positions;
    index->ensure_source(positions, target.name);
    const Span<bke::pbvh::MeshNode> nodes = index->nodes();
    const float radius_sq = radius * radius;
    index->foreach_leaf_in_sphere(center, radius, [&](const int leaf) {
      for (const int vert : nodes[leaf].verts()) {
        if (math::distance_squared(center, positions[vert]) <= radius_sq) {
          verts.append(vert);
        }
      }
    });
    for (const int vert : index->loose_verts) {
      if (math::distance_squared(center, positions[vert]) <= radius_sq) {
        verts.append(vert);
      }
    }
  }
  std::sort(verts.begin(), verts.end());
  Py_END_ALLOW_THREADS;
  return bytes_from(verts.as_span());
}

/** The vertex indices in \a py_indices, checked against \a mesh. */
static bool read_indices(PyObject *py_indices, const Mesh &mesh, Vector<int> &r_indices)
{
  PyBuf buffer;
  if (!buffer.acquire(py_indices, 'i', -1, "indices")) {
    return false;
  }
  r_indices = Vector<int>(buffer.span<int>());
  for (const int vert : r_indices) {
    if (vert < 0 || vert >= mesh.verts_num) {
      value_error("indices: %d is not a vertex of a mesh with %d", vert, mesh.verts_num);
      return false;
    }
  }
  return true;
}

static PyObject *py_sculpt_gather(PyObject * /*self*/, PyObject *args, PyObject *kw)
{
  PyObject *py_mesh, *py_indices;
  const char *layer_key = nullptr;
  static const char *kwlist[] = {"mesh", "indices", "layer_key", nullptr};
  if (!PyArg_ParseTupleAndKeywords(args,
                                   kw,
                                   "OO|$z:sculpt_gather",
                                   const_cast<char **>(kwlist),
                                   &py_mesh,
                                   &py_indices,
                                   &layer_key))
  {
    return nullptr;
  }
  Mesh *mesh = mesh_from_py(py_mesh, "mesh");
  if (mesh == nullptr) {
    return nullptr;
  }
  Vector<int> verts;
  SculptTarget target;
  if (!read_indices(py_indices, *mesh, verts) || !sculpt_target(*mesh, layer_key, false, target)) {
    return nullptr;
  }
  Array<float3> positions(verts.size());
  Array<float> mask(verts.size(), 0.0f);
  array_utils::gather(target.positions.as_span(), verts.as_span(), positions.as_mutable_span());
  /* As vdm_stamp reads the mask on a small mesh: a float attribute on the points, else none. */
  const bke::AttributeAccessor attributes = mesh->attributes();
  const std::optional<bke::AttributeMetaData> meta = attributes.lookup_meta_data(".sculpt_mask");
  if (meta && meta->domain == bke::AttrDomain::Point && meta->data_type == bke::AttrType::Float) {
    const VArraySpan<float> values = *attributes.lookup<float>(".sculpt_mask");
    array_utils::gather(Span<float>(values), verts.as_span(), mask.as_mutable_span());
  }
  PyObject *py_positions = bytes_from(positions.as_span());
  PyObject *py_mask = bytes_from(mask.as_span());
  return Py_BuildValue("(NN)", py_positions, py_mask);
}

static PyObject *py_sculpt_offset(PyObject * /*self*/, PyObject *args, PyObject *kw)
{
  PyObject *py_mesh, *py_indices, *py_offsets;
  const char *layer_key = nullptr;
  static const char *kwlist[] = {"mesh", "indices", "offsets", "layer_key", nullptr};
  if (!PyArg_ParseTupleAndKeywords(args,
                                   kw,
                                   "OOO|$z:sculpt_offset",
                                   const_cast<char **>(kwlist),
                                   &py_mesh,
                                   &py_indices,
                                   &py_offsets,
                                   &layer_key))
  {
    return nullptr;
  }
  Mesh *mesh = mesh_from_py(py_mesh, "mesh");
  if (mesh == nullptr) {
    return nullptr;
  }
  Vector<int> verts;
  if (!read_indices(py_indices, *mesh, verts)) {
    return nullptr;
  }
  if (std::adjacent_find(verts.begin(), verts.end(), std::greater_equal<>()) != verts.end()) {
    return value_error("indices must increase (each vertex once)");
  }
  PyBuf offsets_buffer;
  if (!offsets_buffer.acquire(py_offsets, 'd', -1, "offsets")) {
    return nullptr;
  }
  if (offsets_buffer.size() != verts.size() * 3) {
    return value_error("offsets: expected %lld float64 values (3 per index), got %lld",
                       (long long)(verts.size() * 3),
                       (long long)offsets_buffer.size());
  }
  const Span<double3> offsets = offsets_buffer.span<double>().cast<double3>();
  for (const double3 &offset : offsets) {
    if (!(std::isfinite(offset.x) && std::isfinite(offset.y) && std::isfinite(offset.z))) {
      return value_error("offsets must be finite");
    }
  }
  SculptTarget target;
  if (!sculpt_target(*mesh, layer_key, true, target)) {
    return nullptr;
  }
  /* Only an index already there is kept up to date: a stamp's query builds one first. */
  const std::shared_ptr<SculptIndex> index = sculpt_index_find(*mesh);
  Py_BEGIN_ALLOW_THREADS;
  {
    std::unique_lock<std::mutex> lock;
    Vector<int> leaves;
    if (index != nullptr) {
      lock = std::unique_lock(index->mutex);
      /* Bounds up to date first, so updating them after cannot hide an outside edit. */
      index->ensure_source(target.positions, target.name);
      if (!verts.is_empty()) {
        /* Every leaf holding one of the vertices has bounds over where it is now. */
        Bounds<float3> box(target.positions[verts.first()]);
        for (const int vert : verts) {
          box.min = math::min(box.min, target.positions[vert]);
          box.max = math::max(box.max, target.positions[vert]);
        }
        index->foreach_leaf_in_box(box, [&](const int leaf) { leaves.append(leaf); });
      }
    }
    /* In double then rounded once, as `read_co(...) + delta` written back by `foreach_set`. */
    auto add = [](float3 &position, const double3 &offset) {
      position = float3(double3(position) + offset);
    };
    for (const int64_t i : verts.index_range()) {
      add(target.positions[verts[i]], offsets[i]);
      for (MutableSpan<float3> follower : target.followers) {
        add(follower[verts[i]], offsets[i]);
      }
    }
    if (index != nullptr) {
      index->update_after_edit(target.positions, leaves, verts);
    }
  }
  Py_END_ALLOW_THREADS;
  sculpt_target_tag(*mesh, target);
  Py_RETURN_NONE;
}

static PyObject *py_sculpt_area_normal(PyObject * /*self*/, PyObject *args, PyObject *kw)
{
  PyObject *py_mesh, *py_matrix, *py_center;
  double radius;
  const char *layer_key = nullptr;
  static const char *kwlist[] = {"mesh", "matrix", "center", "radius", "layer_key", nullptr};
  if (!PyArg_ParseTupleAndKeywords(args,
                                   kw,
                                   "OOOd|$z:sculpt_area_normal",
                                   const_cast<char **>(kwlist),
                                   &py_mesh,
                                   &py_matrix,
                                   &py_center,
                                   &radius,
                                   &layer_key))
  {
    return nullptr;
  }
  Mesh *mesh = mesh_from_py(py_mesh, "mesh");
  if (mesh == nullptr) {
    return nullptr;
  }
  double4x4 matrix;
  {
    PyBuf buffer;
    if (!buffer.acquire(py_matrix, 'd', 16, "matrix")) {
      return nullptr;
    }
    if (buffer.size() != 16) {
      return value_error("matrix: expected 16 float64 values (row-major 4x4), got %lld",
                         (long long)buffer.size());
    }
    const Span<double> values = buffer.span<double>();
    for (int row = 0; row < 4; row++) {
      for (int col = 0; col < 4; col++) {
        matrix[col][row] = values[row * 4 + col];
      }
    }
  }
  double3 center;
  {
    PyBuf buffer;
    if (!buffer.acquire(py_center, 'd', 3, "center")) {
      return nullptr;
    }
    if (buffer.size() != 3) {
      return value_error("center: expected 3 float64 values, got %lld", (long long)buffer.size());
    }
    center = double3(buffer.span<double>().data());
  }
  if (!(std::isfinite(center.x) && std::isfinite(center.y) && std::isfinite(center.z)) ||
      !(radius >= 0.0) || !std::isfinite(radius))
  {
    return value_error("center and radius must be finite (radius not negative)");
  }
  const double3x3 linear(matrix);
  bool invertible = false;
  const double3x3 inverse = math::invert(linear, invertible);
  if (!invertible || !(std::abs(math::determinant(linear)) > 0.0)) {
    return value_error("the object's matrix is singular (a zero scale)");
  }
  SculptTarget target;
  if (!sculpt_target(*mesh, layer_key, false, target)) {
    return nullptr;
  }
  if (mesh->faces_num == 0) {
    Py_RETURN_NONE;
  }
  const std::shared_ptr<SculptIndex> index = sculpt_index_ensure(*mesh);
  double3 sum(0.0);
  Py_BEGIN_ALLOW_THREADS;
  {
    std::lock_guard lock(index->mutex);
    const Span<float3> positions = target.positions;
    index->ensure_source(positions, target.name);
    const OffsetIndices<int> faces = mesh->faces();
    const Span<int> corner_verts = mesh->corner_verts();
    const Span<bke::pbvh::MeshNode> nodes = index->nodes();
    /* A face's area vector (Newell: half the summed cross products) and centre, in the world,
     * as `_surface.face_areas`. */
    auto face_area = [&](const int face, double3 &r_centre) {
      const Span<int> verts = corner_verts.slice(faces[face]);
      double3 area(0.0);
      double3 centre(0.0);
      for (const int64_t i : verts.index_range()) {
        const double3 here = transform_point_double(matrix, positions[verts[i]]);
        const double3 there = transform_point_double(matrix,
                                                     positions[verts[(i + 1) % verts.size()]]);
        area += math::cross(here, there);
        centre += here;
      }
      r_centre = centre / double(verts.size());
      return area * 0.5;
    };
    /* The world sphere in object space: within the inverse's largest stretch, which its
     * Frobenius norm bounds. */
    double stretch = 0.0;
    for (int i = 0; i < 3; i++) {
      stretch += math::length_squared(inverse[i]);
    }
    const double3 local_center = inverse *
                                 (center - double3(matrix[3][0], matrix[3][1], matrix[3][2]));
    const double reach = radius * std::sqrt(stretch) * (1.0 + 1e-6) +
                         1e-6 * (1.0 + math::length(local_center));
    bool any = false;
    index->foreach_leaf_in_sphere(float3(local_center), float(reach), [&](const int leaf) {
      for (const int face : nodes[leaf].faces()) {
        double3 centre;
        const double3 area = face_area(face, centre);
        if (math::distance(centre, center) <= radius) {
          sum += area;
          any = true;
        }
      }
    });
    if (!any) {
      /* The nearest face's, by its centre; the lower index on a tie, as numpy's argmin. */
      int nearest = -1;
      double nearest_distance = std::numeric_limits<double>::max();
      index->foreach_leaf_nearest_world(center, matrix, [&](const int leaf, const double best) {
        for (const int face : nodes[leaf].faces()) {
          double3 centre;
          (void)face_area(face, centre);
          const double distance = math::distance(centre, center);
          if (distance < nearest_distance || (distance == nearest_distance && face < nearest)) {
            nearest_distance = distance;
            nearest = face;
          }
        }
        return std::min(best, nearest_distance);
      });
      if (nearest != -1) {
        double3 centre;
        sum = face_area(nearest, centre);
      }
    }
  }
  Py_END_ALLOW_THREADS;
  return Py_BuildValue("(ddd)", sum.x, sum.y, sum.z);
}

#ifdef __GNUC__
#  pragma GCC diagnostic push
#  pragma GCC diagnostic ignored "-Wcast-function-type"
#endif

PyMethodDef sculpt_index_methods[] = {
    {"sculpt_index_info", (PyCFunction)py_sculpt_index_info, METH_O, nullptr},
    {"sculpt_index_drop", (PyCFunction)py_sculpt_index_drop, METH_O, nullptr},
    {"sculpt_query", (PyCFunction)py_sculpt_query, METH_VARARGS | METH_KEYWORDS, nullptr},
    {"sculpt_gather", (PyCFunction)py_sculpt_gather, METH_VARARGS | METH_KEYWORDS, nullptr},
    {"sculpt_offset", (PyCFunction)py_sculpt_offset, METH_VARARGS | METH_KEYWORDS, nullptr},
    {"sculpt_area_normal",
     (PyCFunction)py_sculpt_area_normal,
     METH_VARARGS | METH_KEYWORDS,
     nullptr},
    {nullptr, nullptr, 0, nullptr},
};

#ifdef __GNUC__
#  pragma GCC diagnostic pop
#endif

/** \} */

}  // namespace blender::agent
