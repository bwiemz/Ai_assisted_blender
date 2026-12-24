/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup pyagent
 *
 * `_agent.dense_*`: work on dense meshes without edit mode, which converts the whole mesh to
 * BMesh and back (a second or more at a few million faces).
 *
 * - `dense_extract` copies a region of faces into a small patch mesh that remembers where every
 *   vertex and face came from; `dense_merge` puts the edited patch back: values only when the
 *   topology is unchanged, otherwise by replacing the region's faces and welding the patch's
 *   border to the rest of the mesh.
 * - `dense_transform`, `dense_smooth`, `dense_delete` and `dense_fill` change masked vertices
 *   (or their attributes) with array writes; `dense_read` and `dense_vertex_normals` read a
 *   whole attribute as one buffer.
 * - `dense_inside` masks the vertices inside a sphere or box.
 *
 * None of them update shape keys, so meshes with shape keys are refused where positions change.
 *
 * `make_dense` writes a closed quad sphere of a given face count, for tests and benchmarks.
 */

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <optional>
#include <type_traits>

#include "BLI_array.hh"
#include "BLI_array_utils.hh"
#include "BLI_color.hh"
#include "BLI_index_mask.hh"
#include "BLI_listbase.hh"
#include "BLI_map.hh"
#include "BLI_math_matrix.hh"
#include "BLI_math_vector.hh"
#include "BLI_offset_indices.hh"
#include "BLI_ordered_edge.hh"
#include "BLI_set.hh"
#include "BLI_span.hh"
#include "BLI_task.hh"
#include "BLI_utildefines.hh"
#include "BLI_vector.hh"
#include "BLI_virtual_array.hh"

#include "BKE_attribute.hh"
#include "BKE_attribute_math.hh"
#include "BKE_deform.hh"
#include "BKE_lib_id.hh"
#include "BKE_mesh.h"
#include "BKE_mesh.hh"
#include "BKE_mesh_edges.hh"
#include "BKE_mesh_mapping.hh"
#include "BKE_mesh_types.hh"

#include "DEG_depsgraph.hh"

#include "DNA_mesh_types.h"
#include "DNA_meshdata_types.h"
#include "DNA_object_types.h"

#include "GEO_mesh_copy_selection.hh"

#include "../generic/py_capi_utils.hh"

#include "agent_py_module.hh"
#include "agent_py_util.hh"

namespace blender::agent {

using bke::AttrDomain;
using bke::AttrType;

/** Patch attributes: the source vertex and face of each patch element. */
static constexpr const char *SRC_VERT = "agent_src_vert";
static constexpr const char *SRC_CHECK = "agent_src_check";
static constexpr const char *SRC_FACE = "agent_src_face";
/** Each vertex's index before #apply_spatial_organization, while it runs. */
static constexpr const char *VERT_ORDER = "agent_vert_order";

/** Check codes stay below this so they survive edit mode's float interpolation exactly. */
static constexpr uint32_t CHECK_RANGE = 1u << 24;

/** Longest patch border chain spliced into one edge of a kept face. */
static constexpr int MAX_CHAIN = 100'000;

/**
 * The check code stored beside each patch vertex's source index. Edit mode interpolates integer
 * attributes (a vertex made between sources 1000 and 1007 gets 1004), so an index alone can be
 * forged by an edit; an index whose check still matches was copied, not mixed (short of a 1 in
 * 2^24 accident).
 */
static int src_check(const int index)
{
  uint32_t x = uint32_t(index) * 0x9E3779B1u + 0x7F4A7C15u;
  x ^= x >> 16;
  x *= 0x85EBCA6Bu;
  x ^= x >> 13;
  x *= 0xC2B2AE35u;
  x ^= x >> 16;
  return int(x % CHECK_RANGE);
}

/* -------------------------------------------------------------------- */
/** \name Argument helpers
 * \{ */

/** False with `ValueError` set when the mesh is in edit mode (its arrays are stale there). */
static bool check_not_editing(const Mesh &mesh)
{
  if (mesh.runtime->edit_mesh) {
    value_error("mesh '%s' is in edit mode; leave edit mode first", mesh.id.name + 2);
    return false;
  }
  return true;
}

/** As #check_not_editing, and also refuse shape keys, which position changes would not update. */
static bool check_positions_editable(const Mesh &mesh)
{
  if (!check_not_editing(mesh)) {
    return false;
  }
  if (mesh.key != nullptr) {
    value_error(
        "mesh '%s' has shape keys, which the dense functions do not update; use edit mode or "
        "sculpt_stroke",
        mesh.id.name + 2);
    return false;
  }
  return true;
}

/**
 * Read a per-vertex uint8 mask (non-zero = selected) into \a buf. None leaves \a r_mask empty,
 * which means every vertex.
 */
static bool vert_mask_from_py(
    PyObject *obj, const Mesh &mesh, const char *arg_name, PyBuf &buf, Span<uint8_t> &r_mask)
{
  r_mask = {};
  if (obj == Py_None) {
    return true;
  }
  if (!buf.acquire(obj, 'B', -1, arg_name)) {
    return false;
  }
  if (buf.size() != mesh.verts_num) {
    value_error("%s: expected %d values (one per vertex), got %lld",
                arg_name,
                mesh.verts_num,
                (long long)buf.size());
    return false;
  }
  r_mask = buf.span<uint8_t>();
  return true;
}

/** The selected vertices of a mask read by #vert_mask_from_py (all of them for an empty mask). */
static IndexMask mask_to_index_mask(const Span<uint8_t> mask,
                                    const int verts_num,
                                    IndexMaskMemory &memory)
{
  if (mask.is_empty()) {
    return IndexMask(verts_num);
  }
  return IndexMask::from_predicate(
      IndexRange(verts_num), memory, [&](const int i) { return mask[i] != 0; });
}

/** Region faces from an int32 buffer: sorted, without duplicates, each in range, not empty. */
static bool region_from_py(PyObject *obj, const Mesh &mesh, Vector<int> &r_faces)
{
  PyBuf buf;
  if (!buf.acquire(obj, 'i', -1, "faces")) {
    return false;
  }
  r_faces.clear();
  r_faces.extend(buf.span<int>());
  for (const int face : r_faces) {
    if (face < 0 || face >= mesh.faces_num) {
      value_error("faces: face %d is out of range (the mesh has %d)", face, mesh.faces_num);
      return false;
    }
  }
  std::sort(r_faces.begin(), r_faces.end());
  r_faces.resize(std::unique(r_faces.begin(), r_faces.end()) - r_faces.begin());
  if (r_faces.is_empty()) {
    value_error("the region has no faces");
    return false;
  }
  return true;
}

/** Sorted vertices used by the faces of \a region. */
static Vector<int> region_verts(const Mesh &mesh, const Span<int> region)
{
  const OffsetIndices<int> faces = mesh.faces();
  const Span<int> corner_verts = mesh.corner_verts();
  Vector<int> verts;
  for (const int face : region) {
    verts.extend(corner_verts.slice(faces[face]));
  }
  std::sort(verts.begin(), verts.end());
  verts.resize(std::unique(verts.begin(), verts.end()) - verts.begin());
  return verts;
}

/**
 * A fingerprint of the mesh's size and the region's faces, so a merge can tell that the source
 * changed after the extraction (FNV-1a over 32-bit words).
 */
static uint64_t region_hash(const Mesh &mesh, const Span<int> region)
{
  const OffsetIndices<int> faces = mesh.faces();
  const Span<int> corner_verts = mesh.corner_verts();
  uint64_t hash = 1469598103934665603ull;
  const auto mix = [&](const uint64_t value) {
    hash ^= value & 0xFFFFFFFFull;
    hash *= 1099511628211ull;
  };
  mix(uint64_t(mesh.verts_num));
  mix(uint64_t(mesh.edges_num));
  mix(uint64_t(mesh.faces_num));
  mix(uint64_t(mesh.corners_num));
  for (const int face : region) {
    mix(uint64_t(face));
    mix(uint64_t(faces[face].size()));
    for (const int vert : corner_verts.slice(faces[face])) {
      mix(uint64_t(vert));
    }
  }
  return hash;
}

/** Attributes the merge handles itself (topology, patch bookkeeping) or never copies. */
static bool is_special_attribute(const StringRef name)
{
  return ELEM(name, ".edge_verts", ".corner_vert", ".corner_edge", SRC_VERT, SRC_CHECK, SRC_FACE);
}

static Set<std::string> vertex_group_names(const Mesh &mesh)
{
  Set<std::string> names;
  for (const bDeformGroup &group : mesh.vertex_group_names) {
    names.add(group.name);
  }
  return names;
}

/**
 * For each of \a from's vertex groups, the index of the group of the same name in \a to, or -1.
 */
static Array<int> vertex_group_map(const Mesh &from, const Mesh &to)
{
  Map<StringRef, int> to_index;
  int index = 0;
  for (const bDeformGroup &group : to.vertex_group_names) {
    to_index.add(group.name, index++);
  }
  Vector<int> map;
  for (const bDeformGroup &group : from.vertex_group_names) {
    map.append(to_index.lookup_default(group.name, -1));
  }
  return Array<int>(map.as_span());
}

/** Copy \a src into \a dst with group indices remapped through \a group_map (unknown dropped). */
static void copy_deform_vert(const MDeformVert &src, const Span<int> group_map, MDeformVert &dst)
{
  BKE_defvert_copy(&dst, &src);
  int kept = 0;
  for (const int i : IndexRange(dst.totweight)) {
    const MDeformWeight weight = dst.dw[i];
    const int group = weight.def_nr < uint(group_map.size()) ? group_map[weight.def_nr] : -1;
    if (group >= 0) {
      dst.dw[kept] = weight;
      dst.dw[kept].def_nr = uint(group);
      kept++;
    }
  }
  dst.totweight = kept;
}

/** Skips the patch bookkeeping attributes when copying a selection. */
class SkipSpecial : public bke::AttributeFilter {
 public:
  Result filter(const StringRef name) const override
  {
    return ELEM(name, SRC_VERT, SRC_CHECK, SRC_FACE) ? Result::AllowSkip : Result::Process;
  }
};

/** A Python int from a C long long, as a new reference owned by \a dict. */
static void dict_set_int(PyObject *dict, const char *key, const long long value)
{
  PyObject *item = PyLong_FromLongLong(value);
  PyDict_SetItemString(dict, key, item);
  Py_DECREF(item);
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Extract
 * \{ */

PyDoc_STRVAR(
    /* Wrap. */
    py_dense_extract_doc,
    ".. function:: dense_extract(mesh, target, *, faces=None, vert_mask=None)\n"
    "\n"
    "   Copy a region of ``mesh`` into ``target`` (replacing its geometry). Every attribute,\n"
    "   vertex group and UV map comes along; ``agent_src_vert`` with ``agent_src_check`` (point)\n"
    "   and ``agent_src_face`` (face) record where each element came from.\n"
    "\n"
    "   :arg faces: int32 face indices of the region.\n"
    "   :arg vert_mask: uint8 per vertex: the region is the faces whose vertices are all set.\n"
    "   :return: ``{'faces': bytes (sorted int32 region), 'region_hash': int, 'verts': int}``;\n"
    "      pass ``faces`` and ``region_hash`` to :func:`dense_merge`.\n"
    "   :raises ValueError: For an empty region, a mesh in edit mode or with shape keys.\n");
static PyObject *py_dense_extract(PyObject * /*self*/, PyObject *args, PyObject *kw)
{
  static const char *kwlist[] = {"mesh", "target", "faces", "vert_mask", nullptr};
  PyObject *py_mesh = nullptr, *py_target = nullptr, *py_faces = Py_None, *py_mask = Py_None;
  if (!PyArg_ParseTupleAndKeywords(args,
                                   kw,
                                   "OO|$OO:dense_extract",
                                   const_cast<char **>(kwlist),
                                   &py_mesh,
                                   &py_target,
                                   &py_faces,
                                   &py_mask))
  {
    return nullptr;
  }
  const Mesh *mesh = mesh_from_py(py_mesh, "mesh");
  Mesh *target = mesh ? mesh_from_py(py_target, "target") : nullptr;
  if (target == nullptr) {
    return nullptr;
  }
  if (target == mesh) {
    return value_error("target must be another mesh than the source");
  }
  if (!check_positions_editable(*mesh) || !check_not_editing(*target)) {
    return nullptr;
  }
  if ((py_faces == Py_None) == (py_mask == Py_None)) {
    return value_error("give either faces or vert_mask");
  }

  Vector<int> region;
  if (py_faces != Py_None) {
    if (!region_from_py(py_faces, *mesh, region)) {
      return nullptr;
    }
  }
  else {
    PyBuf buf;
    Span<uint8_t> mask;
    if (!vert_mask_from_py(py_mask, *mesh, "vert_mask", buf, mask)) {
      return nullptr;
    }
    const OffsetIndices<int> faces = mesh->faces();
    const Span<int> corner_verts = mesh->corner_verts();
    IndexMaskMemory memory;
    const IndexMask selected = IndexMask::from_predicate(
        faces.index_range(), memory, [&](const int face) {
          for (const int vert : corner_verts.slice(faces[face])) {
            if (mask[vert] == 0) {
              return false;
            }
          }
          return true;
        });
    region.resize(selected.size());
    selected.to_indices(region.as_mutable_span());
    if (region.is_empty()) {
      return value_error("no face has all of its vertices in vert_mask");
    }
  }

  Array<bool> face_selection(mesh->faces_num, false);
  for (const int face : region) {
    face_selection[face] = true;
  }
  const SkipSpecial filter;
  std::optional<Mesh *> copied = geometry::mesh_copy_selection(
      *mesh, VArray<bool>::from_span(face_selection), AttrDomain::Face, filter);
  Mesh *patch = nullptr;
  if (copied.has_value()) {
    patch = *copied;
  }
  else {
    /* The region is the whole mesh. */
    patch = BKE_mesh_copy_for_eval(*mesh);
    bke::MutableAttributeAccessor attributes = patch->attributes_for_write();
    attributes.remove(SRC_VERT);
    attributes.remove(SRC_CHECK);
    attributes.remove(SRC_FACE);
  }
  /* The copy keeps elements in source order, so the patch's vertex i is the region's i-th
   * smallest vertex index and its face j the j-th smallest face. */
  const Vector<int> verts = region_verts(*mesh, region);
  if (patch == nullptr || patch->verts_num != verts.size() || patch->faces_num != region.size()) {
    if (patch != nullptr) {
      BKE_id_free(nullptr, patch);
    }
    PyErr_SetString(PyExc_RuntimeError, "dense_extract: the copied region has unexpected size");
    return nullptr;
  }
  {
    bke::MutableAttributeAccessor attributes = patch->attributes_for_write();
    bke::SpanAttributeWriter<int> src_vert = attributes.lookup_or_add_for_write_only_span<int>(
        SRC_VERT, AttrDomain::Point);
    bke::SpanAttributeWriter<int> check = attributes.lookup_or_add_for_write_only_span<int>(
        SRC_CHECK, AttrDomain::Point);
    bke::SpanAttributeWriter<int> src_face = attributes.lookup_or_add_for_write_only_span<int>(
        SRC_FACE, AttrDomain::Face);
    src_vert.span.copy_from(verts);
    for (const int i : verts.index_range()) {
      check.span[i] = src_check(verts[i]);
    }
    src_face.span.copy_from(region);
    src_vert.finish();
    check.finish();
    src_face.finish();
  }
  /* Frees `patch`. */
  BKE_mesh_nomain_to_mesh(patch, target, nullptr, false);
  DEG_id_tag_update(&target->id, ID_RECALC_GEOMETRY | ID_RECALC_SYNC_TO_EVAL);

  PyObject *ret = PyDict_New();
  PyObject *faces_bytes = bytes_from(region.as_span());
  PyDict_SetItemString(ret, "faces", faces_bytes);
  Py_DECREF(faces_bytes);
  PyObject *hash = PyLong_FromUnsignedLongLong(region_hash(*mesh, region));
  PyDict_SetItemString(ret, "region_hash", hash);
  Py_DECREF(hash);
  dict_set_int(ret, "verts", verts.size());
  return ret;
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Merge
 * \{ */

/** Everything the merge reads from the patch. */
struct Patch {
  const Mesh *mesh = nullptr;
  /** Source vertex per patch vertex, or -1 when the index is missing, forged or out of range. */
  Array<int> src_vert;
  /** Source face per patch face (unchecked), or -1. */
  Array<int> src_face;
  /** Material slot remap for the patch's `material_index` (empty: unchanged). */
  Array<int> material_map;
};

/**
 * The patch's value of attribute \a name, adapted to \a domain and \a type, with
 * `material_index` remapped; empty when the patch lacks it or it cannot be adapted.
 */
static GVArray patch_values(const Patch &patch,
                            const StringRef name,
                            const AttrDomain domain,
                            const AttrType type)
{
  const bke::AttributeAccessor attributes = patch.mesh->attributes();
  GVArray values = *attributes.lookup(name, domain, type);
  if (!values || name != "material_index" || patch.material_map.is_empty() ||
      type != AttrType::Int32)
  {
    return values;
  }
  Array<int> remapped(values.size());
  values.typed<int>().materialize(remapped);
  for (int &slot : remapped) {
    slot = (slot >= 0 && slot < patch.material_map.size()) ? patch.material_map[slot] : 0;
  }
  return VArray<int>::from_container(std::move(remapped));
}

/**
 * Write \a dst from two sources: element i takes `patch[patch_index[i]]` when that index is not
 * -1, else `src[src_index[i]]` when that is not -1, else the type's default. A source may be
 * empty (then its indices are ignored).
 */
static void gather_two(const GVArray &src,
                       const Span<int> src_index,
                       const GVArray &patch,
                       const Span<int> patch_index,
                       GMutableSpan dst)
{
  const CPPType &type = dst.type();
  bke::attribute_math::to_static_type(type, [&]<typename T>() {
    const VArraySpan<T> src_values = src ? VArraySpan<T>(src.typed<T>()) : VArraySpan<T>();
    const VArraySpan<T> patch_values = patch ? VArraySpan<T>(patch.typed<T>()) : VArraySpan<T>();
    const T &fallback = *static_cast<const T *>(type.default_value());
    MutableSpan<T> values = dst.typed<T>();
    threading::parallel_for(values.index_range(), 4096, [&](const IndexRange range) {
      for (const int i : range) {
        if (patch_index[i] != -1 && !patch_values.is_empty()) {
          values[i] = patch_values[patch_index[i]];
        }
        else if (src_index[i] != -1 && !src_values.is_empty()) {
          values[i] = src_values[src_index[i]];
        }
        else {
          values[i] = fallback;
        }
      }
    });
  });
}

/** Scatter \a patch values into \a dst: `dst[dst_index[i]] = patch[i]` for indices not -1. */
static void scatter_patch(const GVArray &patch, const Span<int> dst_index, GMutableSpan dst)
{
  bke::attribute_math::to_static_type(dst.type(), [&]<typename T>() {
    const VArraySpan<T> values(patch.typed<T>());
    MutableSpan<T> out = dst.typed<T>();
    threading::parallel_for(values.index_range(), 4096, [&](const IndexRange range) {
      for (const int i : range) {
        if (dst_index[i] != -1) {
          out[dst_index[i]] = values[i];
        }
      }
    });
  });
}

/**
 * The values path: when the patch has the region's exact topology (each vertex and face traced
 * to the source, faces with the same corners in the same order, no element added or removed),
 * fill \a r_vert, \a r_edge, \a r_face and \a r_corner with each patch element's source element.
 */
static bool same_topology(const Mesh &mesh,
                          const Span<int> region,
                          const Patch &patch,
                          Array<int> &r_edge,
                          Array<int> &r_corner)
{
  const Mesh &pm = *patch.mesh;
  const Vector<int> verts = region_verts(mesh, region);
  if (pm.verts_num != verts.size() || pm.faces_num != region.size()) {
    return false;
  }
  /* Every vertex traced, each source vertex once. */
  Array<bool> seen(verts.size(), false);
  for (const int src : patch.src_vert) {
    const int64_t i = std::lower_bound(verts.begin(), verts.end(), src) - verts.begin();
    if (src == -1 || i == verts.size() || verts[i] != src || seen[i]) {
      return false;
    }
    seen[i] = true;
  }
  /* Every face traced once, with the same corners. */
  const OffsetIndices<int> src_faces = mesh.faces();
  const OffsetIndices<int> patch_faces = pm.faces();
  const Span<int> src_corner_verts = mesh.corner_verts();
  const Span<int> patch_corner_verts = pm.corner_verts();
  Array<bool> face_seen(region.size(), false);
  r_corner.reinitialize(pm.corners_num);
  for (const int face : patch_faces.index_range()) {
    const int src = patch.src_face[face];
    const int64_t i = std::lower_bound(region.begin(), region.end(), src) - region.begin();
    if (src == -1 || i == region.size() || region[i] != src || face_seen[i]) {
      return false;
    }
    face_seen[i] = true;
    const IndexRange src_face = src_faces[src];
    const IndexRange patch_face = patch_faces[face];
    if (src_face.size() != patch_face.size()) {
      return false;
    }
    for (const int k : patch_face.index_range()) {
      if (patch.src_vert[patch_corner_verts[patch_face[k]]] != src_corner_verts[src_face[k]]) {
        return false;
      }
      r_corner[patch_face[k]] = src_face[k];
    }
  }
  /* The same edges: the region's (each face corner's) and no others. */
  Map<OrderedEdge, int> region_edges;
  const Span<int> src_corner_edges = mesh.corner_edges();
  const Span<int2> src_edges = mesh.edges();
  for (const int face : region) {
    for (const int corner : src_faces[face]) {
      const int edge = src_corner_edges[corner];
      region_edges.add(OrderedEdge(src_edges[edge][0], src_edges[edge][1]), edge);
    }
  }
  const Span<int2> patch_edges = pm.edges();
  if (patch_edges.size() != region_edges.size()) {
    return false;
  }
  r_edge.reinitialize(patch_edges.size());
  /* Each region edge once: two patch edges on one would scatter into the same source edge. */
  Array<bool> edge_seen(mesh.edges_num, false);
  for (const int edge : patch_edges.index_range()) {
    const int a = patch.src_vert[patch_edges[edge][0]];
    const int b = patch.src_vert[patch_edges[edge][1]];
    const int *src = region_edges.lookup_ptr(OrderedEdge(a, b));
    if (src == nullptr || edge_seen[*src]) {
      return false;
    }
    edge_seen[*src] = true;
    r_edge[edge] = *src;
  }
  return true;
}

/** Write the patch's values over the region (#same_topology holds). */
static void merge_values(Mesh &mesh,
                         const Patch &patch,
                         const Span<int> edge_map,
                         const Span<int> corner_map)
{
  const Mesh &pm = *patch.mesh;
  const Set<std::string> groups = vertex_group_names(pm);
  bke::MutableAttributeAccessor attributes = mesh.attributes_for_write();
  Vector<std::string> names;
  pm.attributes().foreach_attribute([&](const bke::AttributeIter &iter) {
    if (!is_special_attribute(iter.name) && !groups.contains(iter.name) &&
        iter.data_type != AttrType::String)
    {
      names.append(iter.name);
    }
  });
  for (const std::string &name : names) {
    const bke::AttributeMetaData patch_meta = *pm.attributes().lookup_meta_data(name);
    std::optional<bke::AttributeMetaData> meta = attributes.lookup_meta_data(name);
    if (!meta) {
      if (!attributes.add(
              name, patch_meta.domain, patch_meta.data_type, bke::AttributeInitDefaultValue()))
      {
        continue;
      }
      meta = patch_meta;
    }
    const GVArray values = patch_values(patch, name, meta->domain, meta->data_type);
    if (!values) {
      continue;
    }
    bke::GSpanAttributeWriter writer = attributes.lookup_for_write_span(name);
    if (!writer) {
      continue;
    }
    switch (meta->domain) {
      case AttrDomain::Point:
        scatter_patch(values, patch.src_vert, writer.span);
        break;
      case AttrDomain::Edge:
        scatter_patch(values, edge_map, writer.span);
        break;
      case AttrDomain::Face:
        scatter_patch(values, patch.src_face, writer.span);
        break;
      case AttrDomain::Corner:
        scatter_patch(values, corner_map, writer.span);
        break;
      default:
        break;
    }
    writer.finish();
  }

  /* Vertex weights of the region come from the patch. */
  const Span<MDeformVert> patch_weights = pm.deform_verts();
  if (!patch_weights.is_empty() || !mesh.deform_verts().is_empty()) {
    const Array<int> group_map = vertex_group_map(pm, mesh);
    MutableSpan<MDeformVert> weights = mesh.deform_verts_for_write();
    threading::parallel_for(patch.src_vert.index_range(), 1024, [&](const IndexRange range) {
      for (const int p : range) {
        MDeformVert &dst = weights[patch.src_vert[p]];
        if (patch_weights.is_empty()) {
          BKE_defvert_clear(&dst);
        }
        else {
          copy_deform_vert(patch_weights[p], group_map, dst);
        }
      }
    });
  }
}

/** Patch vertex neighbors along open border edges (edges of exactly one patch face). */
struct Border {
  Array<int> offsets;
  Array<int> neighbors;
  Array<bool> on_border;

  Span<int> of(const int vert) const
  {
    return neighbors.as_span().slice(offsets[vert], offsets[vert + 1] - offsets[vert]);
  }
};

static Border patch_border(const Mesh &pm)
{
  const Span<int2> edges = pm.edges();
  Array<int> edge_faces(edges.size(), 0);
  for (const int edge : pm.corner_edges()) {
    edge_faces[edge]++;
  }
  Border border;
  border.offsets.reinitialize(pm.verts_num + 1);
  border.offsets.fill(0);
  border.on_border.reinitialize(pm.verts_num);
  border.on_border.fill(false);
  for (const int edge : edges.index_range()) {
    if (edge_faces[edge] == 1) {
      border.offsets[edges[edge][0]]++;
      border.offsets[edges[edge][1]]++;
      border.on_border[edges[edge][0]] = true;
      border.on_border[edges[edge][1]] = true;
    }
  }
  const OffsetIndices<int> offsets = offset_indices::accumulate_counts_to_offsets(border.offsets);
  border.neighbors.reinitialize(offsets.total_size());
  Array<int> fill(pm.verts_num, 0);
  for (const int edge : edges.index_range()) {
    if (edge_faces[edge] == 1) {
      const int a = edges[edge][0];
      const int b = edges[edge][1];
      border.neighbors[offsets[a][fill[a]++]] = b;
      border.neighbors[offsets[b][fill[b]++]] = a;
    }
  }
  return border;
}

/**
 * The shortest chain of unwelded patch border vertices leading from patch vertex \a from to
 * \a to, or empty. Each step follows the border; a vertex where it branches ends the search.
 */
static Vector<int> border_chain(const Border &border,
                                const Span<bool> welded,
                                const int from,
                                const int to)
{
  Vector<int> best;
  for (const int first : border.of(from)) {
    Vector<int> chain;
    int prev = from;
    int cur = first;
    bool found = false;
    while (chain.size() < MAX_CHAIN) {
      if (cur == to) {
        found = !chain.is_empty();
        break;
      }
      if (welded[cur]) {
        break;
      }
      chain.append(cur);
      const Span<int> next = border.of(cur);
      if (next.size() != 2) {
        break;
      }
      const int step = next[0] == prev ? next[1] : next[0];
      prev = cur;
      cur = step;
    }
    if (found && (best.is_empty() || chain.size() < best.size())) {
      best = std::move(chain);
    }
  }
  return best;
}

/** A corner inserted into a kept face: mixed from the face's corners \a a and \a b. */
struct SplicedCorner {
  int corner;
  int a;
  int b;
  float t;
};

struct ReplaceStats {
  int welded = 0;
  int spliced_edges = 0;
  int spliced_verts = 0;
  int unmatched_edges = 0;
};

/**
 * The replace path: a new mesh of the source's faces outside the region plus the patch's faces.
 * Patch vertices traced to a source vertex on the region's border are welded to it; patch border
 * vertices added between two welded ones (a subdivided border edge) are spliced into the kept
 * face on the other side, so the seam stays closed.
 */
static Mesh *merge_replace(const Mesh &mesh,
                           const Span<int> region,
                           const Patch &patch,
                           ReplaceStats &stats)
{
  const Mesh &pm = *patch.mesh;
  const OffsetIndices<int> src_faces = mesh.faces();
  const Span<int> src_corner_verts = mesh.corner_verts();
  const Span<int> src_corner_edges = mesh.corner_edges();
  const Span<int2> src_edges = mesh.edges();
  const Span<float3> src_positions = mesh.vert_positions();
  const OffsetIndices<int> patch_faces = pm.faces();
  const Span<int> patch_corner_verts = pm.corner_verts();
  const Span<int2> patch_edges = pm.edges();
  const Span<float3> patch_positions = pm.vert_positions();

  /* Which source vertices the region and the kept faces use. */
  Array<bool> in_region(mesh.faces_num, false);
  Array<bool> region_used(mesh.verts_num, false);
  Array<bool> region_edge(mesh.edges_num, false);
  for (const int face : region) {
    in_region[face] = true;
    for (const int corner : src_faces[face]) {
      region_used[src_corner_verts[corner]] = true;
      region_edge[src_corner_edges[corner]] = true;
    }
  }
  Array<bool> kept_used(mesh.verts_num, false);
  Array<bool> edge_in_face(mesh.edges_num, false);
  for (const int face : src_faces.index_range()) {
    for (const int corner : src_faces[face]) {
      edge_in_face[src_corner_edges[corner]] = true;
      if (!in_region[face]) {
        kept_used[src_corner_verts[corner]] = true;
      }
    }
  }

  /* Weld: per source border vertex, one patch vertex traced to it. Prefer one on the patch's
   * open border (an extrusion copies indices, leaving the copy inside), then the nearest. */
  const Border border = patch_border(pm);
  Map<int, int> weld;
  for (const int p : IndexRange(pm.verts_num)) {
    const int s = patch.src_vert[p];
    if (s == -1 || !region_used[s] || !kept_used[s]) {
      continue;
    }
    const int *current = weld.lookup_ptr(s);
    if (current == nullptr) {
      weld.add(s, p);
      continue;
    }
    const auto score = [&](const int v) {
      return std::make_pair(border.on_border[v] ? 0 : 1,
                            math::distance_squared(patch_positions[v], src_positions[s]));
    };
    if (score(p) < score(*current)) {
      weld.add_overwrite(s, p);
    }
  }
  Array<bool> welded(pm.verts_num, false);
  for (const int p : weld.values()) {
    welded[p] = true;
  }
  stats.welded = int(weld.size());

  /* New vertices: kept source vertices in order, then the patch's unwelded ones. */
  Array<int> src_to_new(mesh.verts_num, -1);
  Vector<int> vert_src;
  for (const int s : IndexRange(mesh.verts_num)) {
    if (!region_used[s] || kept_used[s]) {
      src_to_new[s] = int(vert_src.size());
      vert_src.append(s);
    }
  }
  Array<int> patch_to_new(pm.verts_num, -1);
  Array<int> vert_patch(vert_src.size(), -1);
  int verts_num = int(vert_src.size());
  for (const int p : IndexRange(pm.verts_num)) {
    if (welded[p]) {
      patch_to_new[p] = src_to_new[patch.src_vert[p]];
      vert_patch[patch_to_new[p]] = p;
    }
    else {
      patch_to_new[p] = verts_num++;
    }
  }
  Array<int> new_vert_src(verts_num, -1);
  Array<int> new_vert_patch(verts_num, -1);
  new_vert_src.as_mutable_span().take_front(vert_src.size()).copy_from(vert_src);
  new_vert_patch.as_mutable_span().take_front(vert_patch.size()).copy_from(vert_patch);
  for (const int p : IndexRange(pm.verts_num)) {
    if (!welded[p]) {
      new_vert_patch[patch_to_new[p]] = p;
    }
  }

  /* Splices: kept face corners whose edge bordered the region and whose welded ends the patch
   * no longer joins directly. */
  Set<OrderedEdge> patch_edge_set;
  for (const int2 edge : patch_edges) {
    patch_edge_set.add(OrderedEdge(edge[0], edge[1]));
  }
  Map<int, Vector<int>> splices; /* Source corner -> patch vertices inserted after it. */
  for (const int face : src_faces.index_range()) {
    if (in_region[face]) {
      continue;
    }
    const IndexRange corners = src_faces[face];
    for (const int k : corners.index_range()) {
      const int corner = corners[k];
      if (!region_edge[src_corner_edges[corner]]) {
        continue;
      }
      const int a = src_corner_verts[corner];
      const int b = src_corner_verts[corners[(k + 1) % corners.size()]];
      const int wa = weld.lookup_default(a, -1);
      const int wb = weld.lookup_default(b, -1);
      if (wa == -1 || wb == -1) {
        stats.unmatched_edges++;
        continue;
      }
      if (patch_edge_set.contains(OrderedEdge(wa, wb))) {
        continue;
      }
      Vector<int> chain = border_chain(border, welded, wa, wb);
      if (chain.is_empty()) {
        stats.unmatched_edges++;
        continue;
      }
      stats.spliced_edges++;
      stats.spliced_verts += int(chain.size());
      splices.add(corner, std::move(chain));
    }
  }

  /* Faces: kept ones in order (with splices), then the patch's. */
  const int kept_faces = mesh.faces_num - int(region.size());
  const int faces_num = kept_faces + pm.faces_num;
  Array<int> face_offsets(faces_num + 1);
  Array<int> face_src(faces_num, -1);
  Array<int> face_patch(faces_num, -1);
  {
    int face_i = 0;
    for (const int face : src_faces.index_range()) {
      if (in_region[face]) {
        continue;
      }
      int size = int(src_faces[face].size());
      if (!splices.is_empty()) {
        for (const int corner : src_faces[face]) {
          if (const Vector<int> *chain = splices.lookup_ptr(corner)) {
            size += int(chain->size());
          }
        }
      }
      face_offsets[face_i] = size;
      face_src[face_i++] = face;
    }
    for (const int face : patch_faces.index_range()) {
      face_offsets[face_i] = int(patch_faces[face].size());
      face_patch[face_i++] = face;
    }
  }
  const OffsetIndices<int> faces = offset_indices::accumulate_counts_to_offsets(face_offsets);
  const int corners_num = faces.total_size();

  Array<int> corner_verts(corners_num);
  Array<int> corner_src(corners_num, -1);
  Array<int> corner_patch(corners_num, -1);
  Vector<SplicedCorner> spliced;
  /* Source edges still used: by a kept face (not across a splice), or loose. */
  Array<bool> keep_edge(mesh.edges_num, false);
  if (splices.is_empty()) {
    threading::parallel_for(IndexRange(kept_faces), 1024, [&](const IndexRange range) {
      for (const int face_i : range) {
        const IndexRange src = src_faces[face_src[face_i]];
        const IndexRange dst = faces[face_i];
        for (const int k : src.index_range()) {
          corner_verts[dst[k]] = src_to_new[src_corner_verts[src[k]]];
          corner_src[dst[k]] = src[k];
        }
      }
    });
    for (const int face_i : IndexRange(kept_faces)) {
      for (const int corner : src_faces[face_src[face_i]]) {
        keep_edge[src_corner_edges[corner]] = true;
      }
    }
  }
  for (const int face_i : IndexRange(splices.is_empty() ? 0 : kept_faces)) {
    const IndexRange src = src_faces[face_src[face_i]];
    int dst = faces[face_i].start();
    for (const int k : src.index_range()) {
      const int corner = src[k];
      corner_verts[dst] = src_to_new[src_corner_verts[corner]];
      corner_src[dst++] = corner;
      const Vector<int> *chain = splices.lookup_ptr(corner);
      if (chain == nullptr) {
        keep_edge[src_corner_edges[corner]] = true;
        continue;
      }
      /* Parameter along the chain, by length, for mixing the corner values. */
      const int next = src[(k + 1) % src.size()];
      const int wa = weld.lookup(src_corner_verts[corner]);
      const int wb = weld.lookup(src_corner_verts[next]);
      Vector<float> along;
      float length = 0.0f;
      int prev = wa;
      for (const int p : *chain) {
        length += math::distance(patch_positions[prev], patch_positions[p]);
        along.append(length);
        prev = p;
      }
      length += math::distance(patch_positions[prev], patch_positions[wb]);
      for (const int i : chain->index_range()) {
        corner_verts[dst] = patch_to_new[(*chain)[i]];
        spliced.append({dst++, corner, next, length > 0.0f ? along[i] / length : 0.5f});
      }
    }
  }
  for (const int edge : IndexRange(mesh.edges_num)) {
    if (!edge_in_face[edge] && src_to_new[src_edges[edge][0]] != -1 &&
        src_to_new[src_edges[edge][1]] != -1)
    {
      keep_edge[edge] = true;
    }
  }
  for (const int face_i : IndexRange(kept_faces, pm.faces_num)) {
    const IndexRange src = patch_faces[face_patch[face_i]];
    const IndexRange dst = faces[face_i];
    for (const int k : src.index_range()) {
      corner_verts[dst[k]] = patch_to_new[patch_corner_verts[src[k]]];
      corner_patch[dst[k]] = src[k];
    }
  }

  /* Edges: kept source edges in order, then the patch's (a patch edge between two welded
   * vertices that duplicates a kept edge overrides that edge's values). */
  Vector<int2> edges;
  Vector<int> edge_src;
  Map<OrderedEdge, int> border_edges;
  for (const int edge : IndexRange(mesh.edges_num)) {
    if (!keep_edge[edge]) {
      continue;
    }
    const int2 verts(src_to_new[src_edges[edge][0]], src_to_new[src_edges[edge][1]]);
    if (region_used[src_edges[edge][0]] && region_used[src_edges[edge][1]]) {
      border_edges.add(OrderedEdge(verts[0], verts[1]), int(edges.size()));
    }
    edges.append(verts);
    edge_src.append(edge);
  }
  Array<int> edge_patch_front(edges.size(), -1);
  Vector<int> edge_patch_back;
  for (const int edge : patch_edges.index_range()) {
    const int2 verts(patch_to_new[patch_edges[edge][0]], patch_to_new[patch_edges[edge][1]]);
    if (welded[patch_edges[edge][0]] && welded[patch_edges[edge][1]]) {
      if (const int *existing = border_edges.lookup_ptr(OrderedEdge(verts[0], verts[1]))) {
        edge_patch_front[*existing] = edge;
        continue;
      }
    }
    edges.append(verts);
    edge_patch_back.append(edge);
  }

  Mesh *result = bke::mesh_new_no_attributes(verts_num, int(edges.size()), faces_num, corners_num);
  BKE_mesh_copy_parameters_for_eval(result, &mesh);
  bke::MutableAttributeAccessor dst = result->attributes_for_write();
  dst.add<int2>(".edge_verts", AttrDomain::Edge, bke::AttributeInitConstruct());
  result->edges_for_write().copy_from(edges);
  result->face_offsets_for_write().copy_from(face_offsets);
  dst.add<int>(".corner_vert", AttrDomain::Corner, bke::AttributeInitConstruct());
  dst.add<int>(".corner_edge", AttrDomain::Corner, bke::AttributeInitConstruct());
  result->corner_verts_for_write().copy_from(corner_verts);
  bke::mesh_calc_edges(*result, true, false);

  /* Per new edge, its source and patch edge (edges added by mesh_calc_edges have neither). */
  const int edges_num = result->edges_num;
  Array<int> new_edge_src(edges_num, -1);
  Array<int> new_edge_patch(edges_num, -1);
  new_edge_src.as_mutable_span().take_front(edge_src.size()).copy_from(edge_src);
  new_edge_patch.as_mutable_span().take_front(edge_patch_front.size()).copy_from(edge_patch_front);
  for (const int i : edge_patch_back.index_range()) {
    new_edge_patch[edge_src.size() + i] = edge_patch_back[i];
  }

  /* Attributes: the union of the source's and the patch's, the source's type winning. */
  const Set<std::string> groups = [&]() {
    Set<std::string> names = vertex_group_names(mesh);
    for (const std::string &name : vertex_group_names(pm)) {
      names.add(name);
    }
    return names;
  }();
  Map<std::string, bke::AttributeMetaData> metas;
  const auto collect = [&](const bke::AttributeIter &iter) {
    if (!is_special_attribute(iter.name) && !groups.contains(iter.name) &&
        iter.data_type != AttrType::String)
    {
      metas.add(iter.name, {iter.domain, iter.data_type});
    }
  };
  mesh.attributes().foreach_attribute(collect);
  pm.attributes().foreach_attribute(collect);
  const bke::AttributeAccessor src_attributes = mesh.attributes();
  for (const auto item : metas.items()) {
    const std::string &name = item.key;
    const bke::AttributeMetaData meta = item.value;
    bke::GSpanAttributeWriter writer = dst.lookup_or_add_for_write_only_span(
        name, meta.domain, meta.data_type);
    if (!writer) {
      continue;
    }
    const GVArray src_values = *src_attributes.lookup(name, meta.domain, meta.data_type);
    const GVArray patch_vals = patch_values(patch, name, meta.domain, meta.data_type);
    switch (meta.domain) {
      case AttrDomain::Point:
        gather_two(src_values, new_vert_src, patch_vals, new_vert_patch, writer.span);
        break;
      case AttrDomain::Edge:
        gather_two(src_values, new_edge_src, patch_vals, new_edge_patch, writer.span);
        break;
      case AttrDomain::Face:
        gather_two(src_values, face_src, patch_vals, face_patch, writer.span);
        break;
      case AttrDomain::Corner: {
        gather_two(src_values, corner_src, patch_vals, corner_patch, writer.span);
        if (src_values && !spliced.is_empty()) {
          bke::attribute_math::to_static_type(writer.span.type(), [&]<typename T>() {
            const VArraySpan<T> values(src_values.typed<T>());
            MutableSpan<T> out = writer.span.typed<T>();
            for (const SplicedCorner &s : spliced) {
              if constexpr (std::is_same_v<T, math::Quaternion> || std::is_same_v<T, float4x4>) {
                out[s.corner] = s.t < 0.5f ? values[s.a] : values[s.b];
              }
              else {
                out[s.corner] = bke::attribute_math::mix2<T>(s.t, values[s.a], values[s.b]);
              }
            }
          });
        }
        break;
      }
      default:
        break;
    }
    writer.finish();
  }

  /* Vertex weights: the patch's for its vertices (welded ones too), the source's for the rest.
   * A patch without weights (every group removed) leaves welded vertices the source's. */
  const Span<MDeformVert> src_weights = mesh.deform_verts();
  const Span<MDeformVert> patch_weights = pm.deform_verts();
  if (!src_weights.is_empty() || !patch_weights.is_empty()) {
    const Array<int> group_map = vertex_group_map(pm, *result);
    MutableSpan<MDeformVert> weights = result->deform_verts_for_write();
    threading::parallel_for(IndexRange(verts_num), 1024, [&](const IndexRange range) {
      for (const int v : range) {
        if (new_vert_patch[v] != -1 && !patch_weights.is_empty()) {
          copy_deform_vert(patch_weights[new_vert_patch[v]], group_map, weights[v]);
        }
        else if (new_vert_src[v] != -1 && !src_weights.is_empty()) {
          BKE_defvert_copy(&weights[v], &src_weights[new_vert_src[v]]);
        }
      }
    });
  }
  return result;
}

/**
 * #bke::mesh_apply_spatial_organization, keeping vertex group memberships. It reorders each group
 * through its weights, and writing a weight of 0 only zeroes an entry that is there: members
 * would stay at their old indices (at weight 0), and members at weight 0 would be lost. So each
 * vertex's deform data is moved with it afterwards instead.
 */
static void apply_spatial_organization(Mesh &mesh)
{
  Array<MDeformVert> deform;
  if (const Span<MDeformVert> old_deform = mesh.deform_verts(); !old_deform.is_empty()) {
    deform.reinitialize(old_deform.size());
    BKE_defvert_array_copy(deform.data(), old_deform.data(), int(old_deform.size()));
    bke::SpanAttributeWriter<int> order =
        mesh.attributes_for_write().lookup_or_add_for_write_only_span<int>(VERT_ORDER,
                                                                           AttrDomain::Point);
    array_utils::fill_index_range(order.span);
    order.finish();
  }
  bke::mesh_apply_spatial_organization(mesh);
  if (deform.is_empty()) {
    return;
  }
  bke::MutableAttributeAccessor attributes = mesh.attributes_for_write();
  {
    const VArraySpan<int> order = *attributes.lookup<int>(VERT_ORDER, AttrDomain::Point);
    MutableSpan<MDeformVert> dverts = mesh.deform_verts_for_write();
    BKE_defvert_array_free_elems(dverts.data(), int(dverts.size()));
    for (const int vert : dverts.index_range()) {
      /* Takes over the copy's weights: #order is a permutation, so each is taken once. */
      dverts[vert] = deform[order[vert]];
    }
  }
  attributes.remove(VERT_ORDER);
}

PyDoc_STRVAR(
    /* Wrap. */
    py_dense_merge_doc,
    ".. function:: dense_merge(mesh, patch, faces, region_hash, *, material_map=None, "
    "spatial_order=False)\n"
    "\n"
    "   Put a patch made by :func:`dense_extract` back into ``mesh``.\n"
    "\n"
    "   When the patch has the region's topology (vertices and faces traced, corners in order,\n"
    "   nothing added or removed), its values (positions, attributes, UVs, weights) are written\n"
    "   over the region in place. Otherwise the region's faces are replaced by the patch's: "
    "patch\n"
    "   vertices traced to the region's border are welded to it, and border vertices added\n"
    "   between two welded ones are spliced into the face on the other side, keeping the seam\n"
    "   closed (that face gains corners).\n"
    "\n"
    "   :arg faces: The ``faces`` bytes from :func:`dense_extract`.\n"
    "   :arg region_hash: The ``region_hash`` from :func:`dense_extract`; a mismatch means the\n"
    "      source changed since, and is refused.\n"
    "   :arg material_map: int32 per patch material slot: the source slot it becomes.\n"
    "   :arg spatial_order: After a replace, reorder the result into the groups sculpt mode's\n"
    "      tree is built from (``mesh_apply_spatial_organization``), as :func:`make_dense` does.\n"
    "      A replace builds a new mesh, which loses them; a values merge keeps them.\n"
    "   :return: ``{'mode': 'values' | 'replace', 'faces_removed', 'faces_added',\n"
    "      'verts_welded', 'edges_spliced', 'verts_spliced', 'edges_unmatched'}``; unmatched\n"
    "      border edges are left open.\n"
    "   :raises ValueError: For a changed source, a patch not made by :func:`dense_extract`, a\n"
    "      mesh in edit mode or with shape keys.\n");
static PyObject *py_dense_merge(PyObject * /*self*/, PyObject *args, PyObject *kw)
{
  static const char *kwlist[] = {
      "mesh", "patch", "faces", "region_hash", "material_map", "spatial_order", nullptr};
  PyObject *py_mesh = nullptr, *py_patch = nullptr, *py_faces = nullptr, *py_map = Py_None;
  unsigned long long expected_hash = 0;
  bool spatial_order = false;
  if (!PyArg_ParseTupleAndKeywords(args,
                                   kw,
                                   "OOOK|$OO&:dense_merge",
                                   const_cast<char **>(kwlist),
                                   &py_mesh,
                                   &py_patch,
                                   &py_faces,
                                   &expected_hash,
                                   &py_map,
                                   PyC_ParseBool,
                                   &spatial_order))
  {
    return nullptr;
  }
  Mesh *mesh = mesh_from_py(py_mesh, "mesh");
  const Mesh *patch_mesh = mesh ? mesh_from_py(py_patch, "patch") : nullptr;
  if (patch_mesh == nullptr) {
    return nullptr;
  }
  if (patch_mesh == mesh) {
    return value_error("patch must be another mesh than the source");
  }
  /* The patch may be in edit mode: only its arrays are read, which the caller brings up to date
   * (#Object.update_from_editmode). */
  if (!check_positions_editable(*mesh)) {
    return nullptr;
  }
  Vector<int> region;
  if (!region_from_py(py_faces, *mesh, region)) {
    return nullptr;
  }
  if (region_hash(*mesh, region) != expected_hash) {
    return value_error(
        "mesh '%s' changed since the region was extracted (its faces or size differ); extract "
        "again",
        mesh->id.name + 2);
  }

  Patch patch;
  patch.mesh = patch_mesh;
  const bke::AttributeAccessor patch_attributes = patch_mesh->attributes();
  const VArraySpan<int> src_vert = *patch_attributes.lookup<int>(SRC_VERT, AttrDomain::Point);
  const VArraySpan<int> src_check_values = *patch_attributes.lookup<int>(SRC_CHECK,
                                                                         AttrDomain::Point);
  const VArraySpan<int> src_face = *patch_attributes.lookup<int>(SRC_FACE, AttrDomain::Face);
  if (src_vert.is_empty() && patch_mesh->verts_num > 0) {
    return value_error(
        "patch '%s' has no int point attribute '%s': it was not made by "
        "dense_extract",
        patch_mesh->id.name + 2,
        SRC_VERT);
  }
  patch.src_vert.reinitialize(patch_mesh->verts_num);
  for (const int p : patch.src_vert.index_range()) {
    const int s = src_vert[p];
    const bool valid = s >= 0 && s < mesh->verts_num && !src_check_values.is_empty() &&
                       src_check_values[p] == src_check(s);
    patch.src_vert[p] = valid ? s : -1;
  }
  patch.src_face.reinitialize(patch_mesh->faces_num);
  for (const int f : patch.src_face.index_range()) {
    patch.src_face[f] = src_face.is_empty() ? -1 : src_face[f];
  }
  if (py_map != Py_None) {
    PyBuf buf;
    if (!buf.acquire(py_map, 'i', -1, "material_map")) {
      return nullptr;
    }
    patch.material_map = Array<int>(buf.span<int>());
  }

  PyObject *ret = PyDict_New();
  Array<int> edge_map;
  Array<int> corner_map;
  if (same_topology(*mesh, region, patch, edge_map, corner_map)) {
    merge_values(*mesh, patch, edge_map, corner_map);
    PyObject *mode = PyUnicode_FromString("values");
    PyDict_SetItemString(ret, "mode", mode);
    Py_DECREF(mode);
    dict_set_int(ret, "faces_removed", 0);
    dict_set_int(ret, "faces_added", 0);
    dict_set_int(ret, "verts_welded", patch_mesh->verts_num);
    dict_set_int(ret, "edges_spliced", 0);
    dict_set_int(ret, "verts_spliced", 0);
    dict_set_int(ret, "edges_unmatched", 0);
  }
  else {
    ReplaceStats stats;
    Mesh *result = merge_replace(*mesh, region, patch, stats);
    /* Frees `result`. */
    BKE_mesh_nomain_to_mesh(result, mesh, nullptr, false);
    if (spatial_order && mesh->faces_num > 0) {
      Py_BEGIN_ALLOW_THREADS;
      apply_spatial_organization(*mesh);
      Py_END_ALLOW_THREADS;
    }
    PyObject *mode = PyUnicode_FromString("replace");
    PyDict_SetItemString(ret, "mode", mode);
    Py_DECREF(mode);
    dict_set_int(ret, "faces_removed", region.size());
    dict_set_int(ret, "faces_added", patch_mesh->faces_num);
    dict_set_int(ret, "verts_welded", stats.welded);
    dict_set_int(ret, "edges_spliced", stats.spliced_edges);
    dict_set_int(ret, "verts_spliced", stats.spliced_verts);
    dict_set_int(ret, "edges_unmatched", stats.unmatched_edges);
  }
  DEG_id_tag_update(&mesh->id, ID_RECALC_GEOMETRY | ID_RECALC_SYNC_TO_EVAL);
  return ret;
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Bulk operations
 * \{ */

PyDoc_STRVAR(
    /* Wrap. */
    py_dense_transform_doc,
    ".. function:: dense_transform(mesh, mask, matrix)\n"
    "\n"
    "   Transform the masked vertices by a 4x4 matrix (in the mesh's space).\n"
    "\n"
    "   :arg mask: uint8 per vertex (non-zero = move), or None for all.\n"
    "   :arg matrix: 16 floats, row-major, or a ``mathutils.Matrix``.\n"
    "   :return: The number of vertices moved.\n"
    "   :rtype: int\n");
static PyObject *py_dense_transform(PyObject * /*self*/, PyObject *args, PyObject *kw)
{
  static const char *kwlist[] = {"mesh", "mask", "matrix", nullptr};
  PyObject *py_mesh = nullptr, *py_mask = nullptr, *py_matrix = nullptr;
  if (!PyArg_ParseTupleAndKeywords(args,
                                   kw,
                                   "OOO:dense_transform",
                                   const_cast<char **>(kwlist),
                                   &py_mesh,
                                   &py_mask,
                                   &py_matrix))
  {
    return nullptr;
  }
  Mesh *mesh = mesh_from_py(py_mesh, "mesh");
  if (mesh == nullptr || !check_positions_editable(*mesh)) {
    return nullptr;
  }
  PyBuf buf;
  Span<uint8_t> mask;
  float4x4 matrix;
  if (!vert_mask_from_py(py_mask, *mesh, "mask", buf, mask) ||
      !matrix_from_py(py_matrix, "matrix", matrix))
  {
    return nullptr;
  }
  IndexMaskMemory memory;
  const IndexMask selected = mask_to_index_mask(mask, mesh->verts_num, memory);
  MutableSpan<float3> positions = mesh->vert_positions_for_write();
  Py_BEGIN_ALLOW_THREADS;
  selected.foreach_index(
      [&](const int i) { positions[i] = math::transform_point(matrix, positions[i]); },
      exec_mode::grain_size(4096));
  Py_END_ALLOW_THREADS;
  mesh->tag_positions_changed();
  DEG_id_tag_update(&mesh->id, ID_RECALC_GEOMETRY | ID_RECALC_SYNC_TO_EVAL);
  return PyLong_FromLongLong(selected.size());
}

PyDoc_STRVAR(
    /* Wrap. */
    py_dense_smooth_doc,
    ".. function:: dense_smooth(mesh, mask, iterations=1, factor=0.5)\n"
    "\n"
    "   Laplacian smoothing of the masked vertices: each moves ``factor`` of the way to the\n"
    "   mean of its edge neighbors, ``iterations`` times (all vertices step together). Unmasked\n"
    "   vertices stay put and hold the masked ones' border.\n"
    "\n"
    "   :arg mask: uint8 per vertex (non-zero = smooth), or None for all.\n"
    "   :arg iterations: 1 to 10000.\n"
    "   :arg factor: Above 0, at most 1.\n"
    "   :return: The number of vertices smoothed.\n"
    "   :rtype: int\n");
static PyObject *py_dense_smooth(PyObject * /*self*/, PyObject *args, PyObject *kw)
{
  static const char *kwlist[] = {"mesh", "mask", "iterations", "factor", nullptr};
  PyObject *py_mesh = nullptr, *py_mask = nullptr;
  int iterations = 1;
  float factor = 0.5f;
  if (!PyArg_ParseTupleAndKeywords(args,
                                   kw,
                                   "OO|if:dense_smooth",
                                   const_cast<char **>(kwlist),
                                   &py_mesh,
                                   &py_mask,
                                   &iterations,
                                   &factor))
  {
    return nullptr;
  }
  Mesh *mesh = mesh_from_py(py_mesh, "mesh");
  if (mesh == nullptr || !check_positions_editable(*mesh)) {
    return nullptr;
  }
  if (iterations < 1 || iterations > 10000) {
    return value_error("iterations must be between 1 and 10000");
  }
  if (!(factor > 0.0f && factor <= 1.0f)) {
    return value_error("factor must be above 0 and at most 1");
  }
  PyBuf buf;
  Span<uint8_t> mask;
  if (!vert_mask_from_py(py_mask, *mesh, "mask", buf, mask)) {
    return nullptr;
  }
  IndexMaskMemory memory;
  const IndexMask selected = mask_to_index_mask(mask, mesh->verts_num, memory);
  MutableSpan<float3> positions = mesh->vert_positions_for_write();
  const Span<int2> edges = mesh->edges();
  Py_BEGIN_ALLOW_THREADS;
  Array<int> offsets;
  Array<int> indices;
  const GroupedSpan<int> vert_edges = bke::mesh::build_vert_to_edge_map(
      edges, mesh->verts_num, offsets, indices);
  Array<float3> a(positions.as_span());
  Array<float3> b(positions.as_span());
  for ([[maybe_unused]] const int iteration : IndexRange(iterations)) {
    const Span<float3> from = a;
    MutableSpan<float3> to = b;
    selected.foreach_index(
        [&](const int v) {
          const Span<int> around = vert_edges[v];
          if (around.is_empty()) {
            return;
          }
          float3 sum(0.0f);
          for (const int edge : around) {
            sum += from[bke::mesh::edge_other_vert(edges[edge], v)];
          }
          const float3 mean = sum / float(around.size());
          to[v] = from[v] + (mean - from[v]) * factor;
        },
        exec_mode::grain_size(2048));
    std::swap(a, b);
  }
  selected.foreach_index([&](const int v) { positions[v] = a[v]; }, exec_mode::grain_size(4096));
  Py_END_ALLOW_THREADS;
  mesh->tag_positions_changed();
  DEG_id_tag_update(&mesh->id, ID_RECALC_GEOMETRY | ID_RECALC_SYNC_TO_EVAL);
  return PyLong_FromLongLong(selected.size());
}

PyDoc_STRVAR(
    /* Wrap. */
    py_dense_delete_doc,
    ".. function:: dense_delete(mesh, mask)\n"
    "\n"
    "   Delete the masked vertices with their edges and faces (as edit mode's Delete Vertices).\n"
    "\n"
    "   :arg mask: uint8 per vertex (non-zero = delete).\n"
    "   :return: ``{'verts': int, 'edges': int, 'faces': int}`` removed.\n"
    "   :rtype: dict\n");
static PyObject *py_dense_delete(PyObject * /*self*/, PyObject *args, PyObject *kw)
{
  static const char *kwlist[] = {"mesh", "mask", nullptr};
  PyObject *py_mesh = nullptr, *py_mask = nullptr;
  if (!PyArg_ParseTupleAndKeywords(
          args, kw, "OO:dense_delete", const_cast<char **>(kwlist), &py_mesh, &py_mask))
  {
    return nullptr;
  }
  Mesh *mesh = mesh_from_py(py_mesh, "mesh");
  if (mesh == nullptr || !check_positions_editable(*mesh)) {
    return nullptr;
  }
  if (py_mask == Py_None) {
    return value_error("mask: a mask is required (None would delete everything)");
  }
  PyBuf buf;
  Span<uint8_t> mask;
  if (!vert_mask_from_py(py_mask, *mesh, "mask", buf, mask)) {
    return nullptr;
  }
  Array<bool> keep(mesh->verts_num);
  threading::parallel_for(keep.index_range(), 8192, [&](const IndexRange range) {
    for (const int i : range) {
      keep[i] = mask[i] == 0;
    }
  });
  const int verts = mesh->verts_num;
  const int edges = mesh->edges_num;
  const int faces = mesh->faces_num;
  std::optional<Mesh *> result = geometry::mesh_copy_selection(
      *mesh, VArray<bool>::from_span(keep), AttrDomain::Point);
  if (result.has_value()) {
    Mesh *kept = *result;
    if (kept == nullptr) {
      kept = BKE_mesh_new_nomain(0, 0, 0, 0);
      BKE_mesh_copy_parameters_for_eval(kept, mesh);
    }
    /* Frees `kept`. */
    BKE_mesh_nomain_to_mesh(kept, mesh, nullptr, false);
    DEG_id_tag_update(&mesh->id, ID_RECALC_GEOMETRY | ID_RECALC_SYNC_TO_EVAL);
  }
  return Py_BuildValue("{s:i,s:i,s:i}",
                       "verts",
                       verts - mesh->verts_num,
                       "edges",
                       edges - mesh->edges_num,
                       "faces",
                       faces - mesh->faces_num);
}

/** Up to four numbers from a number or a sequence of numbers. */
static bool numbers_from_py(PyObject *value, double r_values[4], int &r_count)
{
  if (PyNumber_Check(value) && !PySequence_Check(value)) {
    r_values[0] = PyFloat_AsDouble(value);
    r_count = 1;
    return !PyErr_Occurred();
  }
  PyObject *seq = PySequence_Fast(value, "value: expected a number or a sequence of numbers");
  if (seq == nullptr) {
    return false;
  }
  const Py_ssize_t size = PySequence_Fast_GET_SIZE(seq);
  if (size < 1 || size > 4) {
    Py_DECREF(seq);
    value_error("value: expected 1 to 4 numbers, got %zd", size);
    return false;
  }
  for (Py_ssize_t i = 0; i < size; i++) {
    r_values[i] = PyFloat_AsDouble(PySequence_Fast_GET_ITEM(seq, i));
    if (PyErr_Occurred()) {
      Py_DECREF(seq);
      return false;
    }
  }
  r_count = int(size);
  Py_DECREF(seq);
  return true;
}

PyDoc_STRVAR(
    /* Wrap. */
    py_dense_fill_doc,
    ".. function:: dense_fill(mesh, name, mask, value)\n"
    "\n"
    "   Set an existing attribute (or vertex group) to ``value`` on the masked elements. For an\n"
    "   edge, face or corner attribute, an element is masked when all its vertices are.\n"
    "\n"
    "   :arg mask: uint8 per vertex, or None for all.\n"
    "   :arg value: A number, or 2 to 4 numbers matching the attribute (colors in linear 0..1,\n"
    "      quaternions as w, x, y, z).\n"
    "   :return: The number of elements set.\n"
    "   :rtype: int\n");
static PyObject *py_dense_fill(PyObject * /*self*/, PyObject *args, PyObject *kw)
{
  static const char *kwlist[] = {"mesh", "name", "mask", "value", nullptr};
  PyObject *py_mesh = nullptr, *py_mask = nullptr, *py_value = nullptr;
  const char *name = nullptr;
  if (!PyArg_ParseTupleAndKeywords(args,
                                   kw,
                                   "OsOO:dense_fill",
                                   const_cast<char **>(kwlist),
                                   &py_mesh,
                                   &name,
                                   &py_mask,
                                   &py_value))
  {
    return nullptr;
  }
  Mesh *mesh = mesh_from_py(py_mesh, "mesh");
  if (mesh == nullptr || !check_not_editing(*mesh)) {
    return nullptr;
  }
  if (STREQ(name, "position") && !check_positions_editable(*mesh)) {
    return nullptr;
  }
  if (is_special_attribute(name)) {
    return value_error("'%s' is not filled by dense_fill (it is topology or patch data)", name);
  }
  bke::MutableAttributeAccessor attributes = mesh->attributes_for_write();
  const std::optional<bke::AttributeMetaData> meta = attributes.lookup_meta_data(name);
  if (!meta) {
    return value_error("mesh '%s' has no attribute or vertex group '%s'", mesh->id.name + 2, name);
  }
  PyBuf buf;
  Span<uint8_t> mask;
  double v[4] = {0.0, 0.0, 0.0, 0.0};
  int count = 0;
  if (!vert_mask_from_py(py_mask, *mesh, "mask", buf, mask) ||
      !numbers_from_py(py_value, v, count))
  {
    return nullptr;
  }
  int width = 0;
  switch (meta->data_type) {
    case AttrType::Bool:
    case AttrType::Int8:
    case AttrType::Int32:
    case AttrType::Float:
      width = 1;
      break;
    case AttrType::Float2:
    case AttrType::Int32_2D:
    case AttrType::Int16_2D:
      width = 2;
      break;
    case AttrType::Float3:
      width = 3;
      break;
    case AttrType::Float4:
    case AttrType::ColorFloat:
    case AttrType::ColorByte:
    case AttrType::Quaternion:
      width = 4;
      break;
    default:
      return value_error("attribute '%s' has a type dense_fill does not set", name);
  }
  if (count != width) {
    return value_error("value: attribute '%s' takes %d number(s), got %d", name, width, count);
  }

  IndexMaskMemory memory;
  IndexMask selected;
  const int domain_size = attributes.domain_size(meta->domain);
  if (mask.is_empty()) {
    selected = IndexMask(domain_size);
  }
  else {
    Array<bool> vert_selected(mesh->verts_num);
    for (const int i : vert_selected.index_range()) {
      vert_selected[i] = mask[i] != 0;
    }
    const VArray<bool> adapted = attributes.adapt_domain<bool>(
        VArray<bool>::from_span(vert_selected), AttrDomain::Point, meta->domain);
    selected = IndexMask::from_bools(adapted, memory);
  }

  bke::GSpanAttributeWriter writer = attributes.lookup_for_write_span(name);
  if (!writer) {
    return value_error("attribute '%s' cannot be written", name);
  }
  const auto f = [&](const int i) { return float(v[i]); };
  const auto fill = [&]<typename T>(const T &value) {
    MutableSpan<T> span = writer.span.typed<T>();
    selected.foreach_index([&](const int i) { span[i] = value; }, exec_mode::grain_size(4096));
  };
  switch (meta->data_type) {
    case AttrType::Bool:
      fill(v[0] != 0.0);
      break;
    case AttrType::Int8:
      fill(int8_t(std::clamp(v[0], -128.0, 127.0)));
      break;
    case AttrType::Int32:
      fill(int(std::clamp(v[0], double(INT32_MIN), double(INT32_MAX))));
      break;
    case AttrType::Float:
      fill(f(0));
      break;
    case AttrType::Float2:
      fill(float2(f(0), f(1)));
      break;
    case AttrType::Int32_2D:
      fill(int2(int(v[0]), int(v[1])));
      break;
    case AttrType::Int16_2D:
      fill(short2(short(std::clamp(v[0], -32768.0, 32767.0)),
                  short(std::clamp(v[1], -32768.0, 32767.0))));
      break;
    case AttrType::Float3:
      fill(float3(f(0), f(1), f(2)));
      break;
    case AttrType::Float4:
      fill(float4(f(0), f(1), f(2), f(3)));
      break;
    case AttrType::ColorFloat:
      fill(ColorGeometry4f(f(0), f(1), f(2), f(3)));
      break;
    case AttrType::ColorByte:
      fill(color::encode(ColorGeometry4f(f(0), f(1), f(2), f(3))));
      break;
    case AttrType::Quaternion:
      fill(math::Quaternion(f(0), f(1), f(2), f(3)));
      break;
    default:
      break;
  }
  writer.finish();
  DEG_id_tag_update(&mesh->id, ID_RECALC_GEOMETRY | ID_RECALC_SYNC_TO_EVAL);
  return PyLong_FromLongLong(selected.size());
}

PyDoc_STRVAR(
    /* Wrap. */
    py_dense_read_doc,
    ".. function:: dense_read(mesh, name)\n"
    "\n"
    "   An attribute or vertex group's values per vertex (other domains are averaged onto the\n"
    "   vertices as Blender's attribute domains do).\n"
    "\n"
    "   :return: ``(data: bytes, kind: str, width: int)``: kind 'float' (float32), 'int' (int32)\n"
    "      or 'bool' (uint8), ``width`` values per vertex (colors are linear floats).\n"
    "   :rtype: tuple\n");
static PyObject *py_dense_read(PyObject * /*self*/, PyObject *args, PyObject *kw)
{
  static const char *kwlist[] = {"mesh", "name", nullptr};
  PyObject *py_mesh = nullptr;
  const char *name = nullptr;
  if (!PyArg_ParseTupleAndKeywords(
          args, kw, "Os:dense_read", const_cast<char **>(kwlist), &py_mesh, &name))
  {
    return nullptr;
  }
  const Mesh *mesh = mesh_from_py(py_mesh, "mesh");
  if (mesh == nullptr || !check_not_editing(*mesh)) {
    return nullptr;
  }
  const bke::AttributeAccessor attributes = mesh->attributes();
  const std::optional<bke::AttributeMetaData> meta = attributes.lookup_meta_data(name);
  if (!meta) {
    return value_error("mesh '%s' has no attribute or vertex group '%s'", mesh->id.name + 2, name);
  }
  AttrType type;
  const char *kind;
  int width;
  switch (meta->data_type) {
    case AttrType::Bool:
      type = AttrType::Bool, kind = "bool", width = 1;
      break;
    case AttrType::Int8:
    case AttrType::Int32:
      type = AttrType::Int32, kind = "int", width = 1;
      break;
    case AttrType::Int16_2D:
    case AttrType::Int32_2D:
      type = AttrType::Int32_2D, kind = "int", width = 2;
      break;
    case AttrType::Float:
      type = AttrType::Float, kind = "float", width = 1;
      break;
    case AttrType::Float2:
      type = AttrType::Float2, kind = "float", width = 2;
      break;
    case AttrType::Float3:
      type = AttrType::Float3, kind = "float", width = 3;
      break;
    case AttrType::Float4:
      type = AttrType::Float4, kind = "float", width = 4;
      break;
    case AttrType::ColorFloat:
    case AttrType::ColorByte:
      type = AttrType::ColorFloat, kind = "float", width = 4;
      break;
    default:
      return value_error("attribute '%s' has a type dense_read does not read", name);
  }
  const GVArray values = *attributes.lookup(name, AttrDomain::Point, type);
  if (!values) {
    return value_error("attribute '%s' cannot be read per vertex", name);
  }
  const GVArraySpan span(values);
  PyObject *data = PyBytes_FromStringAndSize(static_cast<const char *>(span.data()),
                                             Py_ssize_t(span.size_in_bytes()));
  if (data == nullptr) {
    return nullptr;
  }
  return Py_BuildValue("(Nsi)", data, kind, width);
}

PyDoc_STRVAR(
    /* Wrap. */
    py_dense_inside_doc,
    ".. function:: dense_inside(mesh, matrix, *, sphere=None, box=None)\n"
    "\n"
    "   Which vertices lie in a sphere or a box (exactly one of them) once transformed by\n"
    "   ``matrix``.\n"
    "\n"
    "   :arg matrix: 16 floats, row-major, or a ``mathutils.Matrix``.\n"
    "   :arg sphere: ``(x, y, z, radius)``.\n"
    "   :arg box: ``(min x, min y, min z, max x, max y, max z)``.\n"
    "   :return: One uint8 per vertex, 1 inside.\n"
    "   :rtype: bytes\n");
static PyObject *py_dense_inside(PyObject * /*self*/, PyObject *args, PyObject *kw)
{
  static const char *kwlist[] = {"mesh", "matrix", "sphere", "box", nullptr};
  PyObject *py_mesh = nullptr, *py_matrix = nullptr, *py_sphere = Py_None, *py_box = Py_None;
  if (!PyArg_ParseTupleAndKeywords(args,
                                   kw,
                                   "OO|$OO:dense_inside",
                                   const_cast<char **>(kwlist),
                                   &py_mesh,
                                   &py_matrix,
                                   &py_sphere,
                                   &py_box))
  {
    return nullptr;
  }
  const Mesh *mesh = mesh_from_py(py_mesh, "mesh");
  if (mesh == nullptr || !check_not_editing(*mesh)) {
    return nullptr;
  }
  float4x4 object_to_world;
  if (!matrix_from_py(py_matrix, "matrix", object_to_world)) {
    return nullptr;
  }
  if ((py_sphere == Py_None) == (py_box == Py_None)) {
    return value_error("give either sphere or box");
  }
  double3 center, low, high;
  double radius = 0.0;
  if (py_sphere != Py_None) {
    if (!PyTuple_Check(py_sphere)) {
      PyErr_SetString(PyExc_TypeError, "sphere: expected a tuple of 4 numbers");
      return nullptr;
    }
    if (!PyArg_ParseTuple(py_sphere, "dddd:sphere", &center.x, &center.y, &center.z, &radius)) {
      return nullptr;
    }
  }
  else {
    if (!PyTuple_Check(py_box)) {
      PyErr_SetString(PyExc_TypeError, "box: expected a tuple of 6 numbers");
      return nullptr;
    }
    if (!PyArg_ParseTuple(py_box, "dddddd:box", &low.x, &low.y, &low.z, &high.x, &high.y, &high.z))
    {
      return nullptr;
    }
  }
  const Span<float3> positions = mesh->vert_positions();
  PyObject *result = PyBytes_FromStringAndSize(nullptr, Py_ssize_t(positions.size()));
  if (result == nullptr) {
    return nullptr;
  }
  MutableSpan<uint8_t> inside(reinterpret_cast<uint8_t *>(PyBytes_AS_STRING(result)),
                              positions.size());
  const double4x4 matrix(object_to_world);
  threading::parallel_for(positions.index_range(), 16384, [&](const IndexRange range) {
    if (py_sphere != Py_None) {
      for (const int64_t i : range) {
        const double3 world = math::transform_point(matrix, double3(positions[i]));
        inside[i] = math::distance_squared(world, center) <= radius * radius;
      }
    }
    else {
      for (const int64_t i : range) {
        const double3 world = math::transform_point(matrix, double3(positions[i]));
        inside[i] = (world.x >= low.x) & (world.x <= high.x) & (world.y >= low.y) &
                    (world.y <= high.y) & (world.z >= low.z) & (world.z <= high.z);
      }
    }
  });
  return result;
}

PyDoc_STRVAR(
    /* Wrap. */
    py_dense_vertex_normals_doc,
    ".. function:: dense_vertex_normals(mesh)\n"
    "\n"
    "   The vertex normals as float32 bytes, 3 per vertex.\n"
    "\n"
    "   :rtype: bytes\n");
static PyObject *py_dense_vertex_normals(PyObject * /*self*/, PyObject *args, PyObject *kw)
{
  static const char *kwlist[] = {"mesh", nullptr};
  PyObject *py_mesh = nullptr;
  if (!PyArg_ParseTupleAndKeywords(
          args, kw, "O:dense_vertex_normals", const_cast<char **>(kwlist), &py_mesh))
  {
    return nullptr;
  }
  const Mesh *mesh = mesh_from_py(py_mesh, "mesh");
  if (mesh == nullptr || !check_not_editing(*mesh)) {
    return nullptr;
  }
  return bytes_from(mesh->vert_normals());
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Dense test meshes
 * \{ */

/** The cube's surface lattice, n segments a side: point (i, j, k) with one of them 0 or n. */
struct SurfaceLattice {
  int64_t n;

  int64_t verts_num() const
  {
    return 6 * n * n + 2;
  }

  /** Bottom grid, then one ring of 4n points per layer between, then the top grid. */
  int64_t index(const int64_t i, const int64_t j, const int64_t k) const
  {
    const int64_t grid = (n + 1) * (n + 1);
    if (k == 0) {
      return i * (n + 1) + j;
    }
    if (k == n) {
      return grid + (n - 1) * 4 * n + i * (n + 1) + j;
    }
    int64_t ring;
    if (j == 0 && i < n) {
      ring = i;
    }
    else if (i == n && j < n) {
      ring = n + j;
    }
    else if (j == n && i > 0) {
      ring = 2 * n + (n - i);
    }
    else {
      ring = 3 * n + (n - j);
    }
    return grid + (k - 1) * 4 * n + ring;
  }

  /** The inverse of #index. */
  int3 point(const int64_t v) const
  {
    const int64_t grid = (n + 1) * (n + 1);
    if (v < grid) {
      return int3(int(v / (n + 1)), int(v % (n + 1)), 0);
    }
    const int64_t rings = (n - 1) * 4 * n;
    if (v >= grid + rings) {
      const int64_t t = v - grid - rings;
      return int3(int(t / (n + 1)), int(t % (n + 1)), int(n));
    }
    const int64_t t = v - grid;
    const int k = int(t / (4 * n) + 1);
    const int64_t ring = t % (4 * n);
    if (ring < n) {
      return int3(int(ring), 0, k);
    }
    if (ring < 2 * n) {
      return int3(int(n), int(ring - n), k);
    }
    if (ring < 3 * n) {
      return int3(int(n - (ring - 2 * n)), int(n), k);
    }
    return int3(0, int(n - (ring - 3 * n)), k);
  }
};

PyDoc_STRVAR(
    /* Wrap. */
    py_make_dense_doc,
    ".. function:: make_dense(mesh, faces, *, shape=\"SPHERE\", spatial_order=True)\n"
    "\n"
    "   Replace the mesh's geometry with a closed quad mesh of about ``faces`` faces: a cube of\n"
    "   ``n`` x ``n`` quads a side, with ``6 n^2`` faces, kept as a cube (\"CUBE\") or moved\n"
    "   onto the unit sphere (\"SPHERE\", the cube-to-sphere map that keeps quads even).\n"
    "   With ``spatial_order``, vertices and faces are reordered into the groups sculpt mode's\n"
    "   index uses (``mesh_apply_spatial_organization``), as Blender's remeshers leave them.\n"
    "\n"
    "   :arg faces: About how many faces, 6 to 500,000,000.\n"
    "   :return: ``{\"verts\", \"faces\", \"spatial_order\"}``.\n"
    "   :rtype: dict\n");
static PyObject *py_make_dense(PyObject * /*self*/, PyObject *args, PyObject *kw)
{
  static const char *kwlist[] = {"mesh", "faces", "shape", "spatial_order", nullptr};
  PyObject *py_mesh = nullptr;
  long long faces_wanted = 0;
  const char *shape = "SPHERE";
  bool spatial_order = true;
  if (!PyArg_ParseTupleAndKeywords(args,
                                   kw,
                                   "OL|$sO&:make_dense",
                                   const_cast<char **>(kwlist),
                                   &py_mesh,
                                   &faces_wanted,
                                   &shape,
                                   PyC_ParseBool,
                                   &spatial_order))
  {
    return nullptr;
  }
  Mesh *mesh = mesh_from_py(py_mesh, "mesh");
  if (mesh == nullptr || !check_not_editing(*mesh)) {
    return nullptr;
  }
  const bool sphere = STREQ(shape, "SPHERE");
  if (!sphere && !STREQ(shape, "CUBE")) {
    PyErr_Format(PyExc_ValueError, "shape must be SPHERE or CUBE, not '%s'", shape);
    return nullptr;
  }
  if (faces_wanted < 6 || faces_wanted > 500000000) {
    PyErr_Format(PyExc_ValueError, "faces must be from 6 to 500000000, not %lld", faces_wanted);
    return nullptr;
  }

  const SurfaceLattice lattice{std::max<int64_t>(1, std::llround(std::sqrt(faces_wanted / 6.0)))};
  const int64_t n = lattice.n;
  const int64_t faces_num = 6 * n * n;
  Mesh *result = nullptr;

  Py_BEGIN_ALLOW_THREADS;
  result = BKE_mesh_new_nomain(int(lattice.verts_num()), 0, int(faces_num), int(faces_num * 4));
  BKE_mesh_copy_parameters(result, mesh);
  offset_indices::fill_constant_group_size(4, 0, result->face_offsets_for_write());

  MutableSpan<float3> positions = result->vert_positions_for_write();
  threading::parallel_for(positions.index_range(), 65536, [&](const IndexRange range) {
    for (const int64_t v : range) {
      const int3 p = lattice.point(v);
      const float3 c = float3(p) * (2.0f / float(n)) - 1.0f;
      if (!sphere) {
        positions[v] = c;
        continue;
      }
      const float3 c2 = c * c;
      positions[v] = float3(c.x * std::sqrt(1.0f - c2.y / 2 - c2.z / 2 + c2.y * c2.z / 3),
                            c.y * std::sqrt(1.0f - c2.z / 2 - c2.x / 2 + c2.z * c2.x / 3),
                            c.z * std::sqrt(1.0f - c2.x / 2 - c2.y / 2 + c2.x * c2.y / 3));
    }
  });

  /* Each side's quads over (u, v), with u x v its outward normal; side s holds faces
   * [s n^2, (s + 1) n^2). */
  MutableSpan<int> corner_verts = result->corner_verts_for_write();
  threading::parallel_for(IndexRange(6 * n), 64, [&](const IndexRange range) {
    for (const int64_t row : range) {
      const int side = int(row / n);
      const int64_t u = row % n;
      for (int64_t v = 0; v < n; v++) {
        auto at = [&](const int64_t a, const int64_t b) -> int {
          switch (side) {
            case 0: /* +X: u = y, v = z. */
              return int(lattice.index(n, a, b));
            case 1: /* -X: u = z, v = y. */
              return int(lattice.index(0, b, a));
            case 2: /* +Y: u = z, v = x. */
              return int(lattice.index(b, n, a));
            case 3: /* -Y: u = x, v = z. */
              return int(lattice.index(a, 0, b));
            case 4: /* +Z: u = x, v = y. */
              return int(lattice.index(a, b, n));
            default: /* -Z: u = y, v = x. */
              return int(lattice.index(b, a, 0));
          }
        };
        const int64_t corner = 4 * (row * n + v);
        corner_verts[corner + 0] = at(u, v);
        corner_verts[corner + 1] = at(u + 1, v);
        corner_verts[corner + 2] = at(u + 1, v + 1);
        corner_verts[corner + 3] = at(u, v + 1);
      }
    }
  });
  bke::mesh_calc_edges(*result, false, false);
  Py_END_ALLOW_THREADS;

  /* Frees `result`. */
  BKE_mesh_nomain_to_mesh(result, mesh, nullptr, false);
  if (spatial_order) {
    Py_BEGIN_ALLOW_THREADS;
    bke::mesh_apply_spatial_organization(*mesh);
    Py_END_ALLOW_THREADS;
  }
  DEG_id_tag_update(&mesh->id, ID_RECALC_GEOMETRY | ID_RECALC_SYNC_TO_EVAL);

  PyObject *ret = PyDict_New();
  dict_set_int(ret, "verts", mesh->verts_num);
  dict_set_int(ret, "faces", mesh->faces_num);
  PyDict_SetItemString(ret, "spatial_order", spatial_order ? Py_True : Py_False);
  return ret;
}

/** \} */

#ifdef __GNUC__
#  pragma GCC diagnostic push
#  pragma GCC diagnostic ignored "-Wcast-function-type"
#endif

PyMethodDef dense_methods[] = {
    {"dense_extract",
     (PyCFunction)py_dense_extract,
     METH_VARARGS | METH_KEYWORDS,
     py_dense_extract_doc},
    {"dense_merge", (PyCFunction)py_dense_merge, METH_VARARGS | METH_KEYWORDS, py_dense_merge_doc},
    {"dense_transform",
     (PyCFunction)py_dense_transform,
     METH_VARARGS | METH_KEYWORDS,
     py_dense_transform_doc},
    {"dense_smooth",
     (PyCFunction)py_dense_smooth,
     METH_VARARGS | METH_KEYWORDS,
     py_dense_smooth_doc},
    {"dense_delete",
     (PyCFunction)py_dense_delete,
     METH_VARARGS | METH_KEYWORDS,
     py_dense_delete_doc},
    {"dense_fill", (PyCFunction)py_dense_fill, METH_VARARGS | METH_KEYWORDS, py_dense_fill_doc},
    {"dense_read", (PyCFunction)py_dense_read, METH_VARARGS | METH_KEYWORDS, py_dense_read_doc},
    {"dense_inside",
     (PyCFunction)py_dense_inside,
     METH_VARARGS | METH_KEYWORDS,
     py_dense_inside_doc},
    {"dense_vertex_normals",
     (PyCFunction)py_dense_vertex_normals,
     METH_VARARGS | METH_KEYWORDS,
     py_dense_vertex_normals_doc},
    {"make_dense", (PyCFunction)py_make_dense, METH_VARARGS | METH_KEYWORDS, py_make_dense_doc},
    {nullptr, nullptr, 0, nullptr},
};

#ifdef __GNUC__
#  pragma GCC diagnostic pop
#endif

}  // namespace blender::agent
