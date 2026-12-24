/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup RNA
 *
 * `foreach_get` and `foreach_set` for whole arrays of mesh elements and shape key points.
 *
 * Many of their properties have functions that get or set one item, which would be called for
 * each: tens to hundreds of times slower than copying the array the mesh has anyway. Going through
 * the elements also makes the mesh the only user of its arrays, so just reading them would copy
 * those it shares with other meshes.
 */

#include <algorithm>
#include <optional>

#include "BLI_array.hh"
#include "BLI_array_utils.hh"
#include "BLI_math_vector_types.hh"
#include "BLI_offset_indices.hh"
#include "BLI_span.hh"
#include "BLI_string_ref.hh"
#include "BLI_task.hh"

#include "BKE_attribute.hh"
#include "BKE_mesh.hh"

#include "DNA_mesh_types.h"

#include "RNA_access.hh"
#include "RNA_prototypes.hh"

#include "rna_access_internal.hh"
#include "rna_internal_types.hh"

namespace blender {

namespace {

template<typename T> struct Raw;
template<> struct Raw<bool> {
  static constexpr RawPropertyType type = PROP_RAW_BOOLEAN;
  static constexpr int size = 1;
};
template<> struct Raw<int> {
  static constexpr RawPropertyType type = PROP_RAW_INT;
  static constexpr int size = 1;
};
template<> struct Raw<int2> {
  static constexpr RawPropertyType type = PROP_RAW_INT;
  static constexpr int size = 2;
};
template<> struct Raw<int3> {
  static constexpr RawPropertyType type = PROP_RAW_INT;
  static constexpr int size = 3;
};
template<> struct Raw<float> {
  static constexpr RawPropertyType type = PROP_RAW_FLOAT;
  static constexpr int size = 1;
};
template<> struct Raw<float2> {
  static constexpr RawPropertyType type = PROP_RAW_FLOAT;
  static constexpr int size = 2;
};
template<> struct Raw<float3> {
  static constexpr RawPropertyType type = PROP_RAW_FLOAT;
  static constexpr int size = 3;
};

/**
 * The caller's array as \a num values of \a T, or nothing when it is of another type or length:
 * then the access of one item at a time converts, or reports what is wrong.
 */
template<typename T> std::optional<MutableSpan<T>> values(const RawArray &array, const int64_t num)
{
  if (array.type != Raw<T>::type || array.len != num * Raw<T>::size) {
    return std::nullopt;
  }
  return MutableSpan<T>(static_cast<T *>(array.array), num);
}

template<typename T> bool get(const Span<T> src, const RawArray &array)
{
  const std::optional<MutableSpan<T>> dst = values<T>(array, src.size());
  if (!dst) {
    return false;
  }
  array_utils::copy(src, *dst);
  return true;
}

template<typename T, typename Fn> bool get_each(const int num, const RawArray &array, const Fn &fn)
{
  const std::optional<MutableSpan<T>> dst = values<T>(array, num);
  if (!dst) {
    return false;
  }
  threading::parallel_for(IndexRange(num), 2048, [&](const IndexRange range) {
    for (const int i : range) {
      (*dst)[i] = fn(i);
    }
  });
  return true;
}

template<typename T>
bool get_attribute(const Mesh &mesh,
                   const StringRef name,
                   const bke::AttrDomain domain,
                   const RawArray &array)
{
  const bke::AttributeAccessor attributes = mesh.attributes();
  const VArray<T> src = *attributes.lookup_or_default<T>(name, domain, T(0));
  const std::optional<MutableSpan<T>> dst = values<T>(array, src.size());
  if (!dst) {
    return false;
  }
  array_utils::copy(src, *dst);
  return true;
}

bool mesh_get(const Mesh &mesh,
              const StringRef elements,
              const StringRef name,
              const RawArray &array)
{
  if (elements == "vertices") {
    if (name == "co") {
      return get(mesh.vert_positions(), array);
    }
    if (name == "normal") {
      return get(mesh.vert_normals(), array);
    }
    if (name == "select") {
      return get_attribute<bool>(mesh, ".select_vert", bke::AttrDomain::Point, array);
    }
    if (name == "hide") {
      return get_attribute<bool>(mesh, ".hide_vert", bke::AttrDomain::Point, array);
    }
  }
  else if (elements == "edges") {
    if (name == "vertices") {
      return get(mesh.edges(), array);
    }
    if (name == "use_seam") {
      return get_attribute<bool>(mesh, "uv_seam", bke::AttrDomain::Edge, array);
    }
    if (name == "use_edge_sharp") {
      return get_attribute<bool>(mesh, "sharp_edge", bke::AttrDomain::Edge, array);
    }
    if (name == "select") {
      return get_attribute<bool>(mesh, ".select_edge", bke::AttrDomain::Edge, array);
    }
    if (name == "hide") {
      return get_attribute<bool>(mesh, ".hide_edge", bke::AttrDomain::Edge, array);
    }
  }
  else if (elements == "loops") {
    if (name == "vertex_index") {
      return get(mesh.corner_verts(), array);
    }
    if (name == "edge_index") {
      return get(mesh.corner_edges(), array);
    }
    if (name == "normal") {
      return get(mesh.corner_normals(), array);
    }
  }
  else if (elements == "polygons") {
    const OffsetIndices<int> faces = mesh.faces();
    if (name == "loop_start") {
      return get_each<int>(
          mesh.faces_num, array, [&](const int i) { return int(faces[i].start()); });
    }
    if (name == "loop_total") {
      return get_each<int>(
          mesh.faces_num, array, [&](const int i) { return int(faces[i].size()); });
    }
    if (name == "vertices") {
      return get(mesh.corner_verts(), array); /* The corners of all faces, one after the other. */
    }
    if (name == "material_index") {
      return get_attribute<int>(mesh, "material_index", bke::AttrDomain::Face, array);
    }
    if (name == "use_smooth") {
      const bke::AttributeAccessor attributes = mesh.attributes();
      const VArray<bool> sharp = *attributes.lookup_or_default<bool>(
          "sharp_face", bke::AttrDomain::Face, false);
      return get_each<bool>(mesh.faces_num, array, [&](const int i) { return !sharp[i]; });
    }
    if (name == "select") {
      return get_attribute<bool>(mesh, ".select_poly", bke::AttrDomain::Face, array);
    }
    if (name == "hide") {
      return get_attribute<bool>(mesh, ".hide_poly", bke::AttrDomain::Face, array);
    }
    const Span<float3> positions = mesh.vert_positions();
    const Span<int> corner_verts = mesh.corner_verts();
    if (name == "normal") {
      return get_each<float3>(mesh.faces_num, array, [&](const int i) {
        return bke::mesh::face_normal_calc(positions, corner_verts.slice(faces[i]));
      });
    }
    if (name == "center") {
      return get_each<float3>(mesh.faces_num, array, [&](const int i) {
        return bke::mesh::face_center_calc(positions, corner_verts.slice(faces[i]));
      });
    }
    if (name == "area") {
      return get_each<float>(mesh.faces_num, array, [&](const int i) {
        return bke::mesh::face_area_calc(positions, corner_verts.slice(faces[i]));
      });
    }
  }
  else if (elements == "loop_triangles") {
    if (name == "loops") {
      return get(mesh.corner_tris(), array);
    }
    if (name == "polygon_index") {
      return get(mesh.corner_tri_faces(), array);
    }
    if (name == "vertices") {
      const Span<int3> tris = mesh.corner_tris();
      const Span<int> corner_verts = mesh.corner_verts();
      return get_each<int3>(tris.size(), array, [&](const int i) {
        return int3(corner_verts[tris[i][0]], corner_verts[tris[i][1]], corner_verts[tris[i][2]]);
      });
    }
  }
  return false;
}

template<typename T> bool set(MutableSpan<T> dst, const RawArray &array)
{
  const std::optional<MutableSpan<T>> src = values<T>(array, dst.size());
  if (!src) {
    return false;
  }
  array_utils::copy(src->as_span(), dst);
  return true;
}

/** Set an attribute, made when it is not there, to \a fn of each value given. */
template<typename T, typename Fn>
bool set_attribute(Mesh &mesh,
                   const StringRef name,
                   const bke::AttrDomain domain,
                   const RawArray &array,
                   const Fn &fn)
{
  bke::MutableAttributeAccessor attributes = mesh.attributes_for_write();
  const std::optional<MutableSpan<T>> src = values<T>(array, attributes.domain_size(domain));
  if (!src) {
    return false;
  }
  bke::AttributeWriter<T> writer = attributes.ensure_for_write<T>(
      name, domain, bke::AttributeInitDefaultValue());
  if (!writer) {
    return false;
  }
  Array<T> changed(src->size());
  for (const int64_t i : src->index_range()) {
    changed[i] = fn((*src)[i]);
  }
  writer.varray.set_all(changed);
  writer.finish();
  return true;
}

bool mesh_set(Mesh &mesh, const StringRef elements, const StringRef name, const RawArray &array)
{
  const auto same = [](const bool value) { return value; };
  if (elements == "vertices") {
    if (name == "co") {
      if (!values<float3>(array, mesh.verts_num)) {
        return false;
      }
      set(mesh.vert_positions_for_write(), array);
      mesh.tag_positions_changed();
      return true;
    }
    if (name == "select") {
      return set_attribute<bool>(mesh, ".select_vert", bke::AttrDomain::Point, array, same);
    }
  }
  else if (elements == "edges") {
    if (name == "vertices") {
      return set(mesh.edges_for_write(), array);
    }
    if (name == "use_seam") {
      return set_attribute<bool>(mesh, "uv_seam", bke::AttrDomain::Edge, array, same);
    }
    if (name == "use_edge_sharp") {
      return set_attribute<bool>(mesh, "sharp_edge", bke::AttrDomain::Edge, array, same);
    }
    if (name == "select") {
      return set_attribute<bool>(mesh, ".select_edge", bke::AttrDomain::Edge, array, same);
    }
  }
  else if (elements == "loops") {
    if (name == "vertex_index") {
      return set(mesh.corner_verts_for_write(), array);
    }
    if (name == "edge_index") {
      return set(mesh.corner_edges_for_write(), array);
    }
  }
  else if (elements == "polygons") {
    if (name == "material_index") {
      return set_attribute<int>(
          mesh, "material_index", bke::AttrDomain::Face, array, [](const int value) {
            return std::max(0, value);
          });
    }
    if (name == "use_smooth") {
      return set_attribute<bool>(
          mesh, "sharp_face", bke::AttrDomain::Face, array, [](const bool value) {
            return !value;
          });
    }
    if (name == "select") {
      return set_attribute<bool>(mesh, ".select_poly", bke::AttrDomain::Face, array, same);
    }
  }
  return false;
}

/**
 * The array a collection's items are in, when they are all of \a type and next to each other. For
 * collections whose items' properties have functions that only copy the value.
 */
template<typename T>
std::optional<MutableSpan<T>> items(PointerRNA &ptr, PropertyRNA &prop, const StructRNA *type)
{
  std::optional<MutableSpan<T>> found;
  CollectionPropertyIterator iter;
  RNA_property_collection_begin(&ptr, &prop, &iter);
  if (iter.valid && iter.ptr.type == type) {
    const ArrayIterator &array = iter.internal.array;
    if (!array.skip && !array.free_ptr && array.itemsize == sizeof(T)) {
      T *first = static_cast<T *>(iter.ptr.data);
      found = MutableSpan<T>(first, reinterpret_cast<T *>(array.endptr) - first);
    }
  }
  RNA_property_collection_end(&iter);
  return found;
}

/** Whether \a name of the collection's items may be set. */
bool editable(PointerRNA &ptr, PropertyRNA &prop, const char *name)
{
  bool result = false;
  CollectionPropertyIterator iter;
  RNA_property_collection_begin(&ptr, &prop, &iter);
  if (iter.valid) {
    PropertyRNA *itemprop = RNA_struct_find_property(&iter.ptr, name);
    result = itemprop && RNA_property_editable(&iter.ptr, itemprop);
  }
  RNA_property_collection_end(&iter);
  return result;
}

}  // namespace

bool rna_foreach_arrays(
    PointerRNA *ptr, PropertyRNA *prop, const char *name, const RawArray &array, const bool set_)
{
  const StringRef collection = RNA_property_identifier(prop);
  if (ptr->type == RNA_Mesh) {
    if (!set_) {
      return mesh_get(*static_cast<const Mesh *>(ptr->data), collection, name, array);
    }
    return editable(*ptr, *prop, name) &&
           mesh_set(*static_cast<Mesh *>(ptr->data), collection, name, array);
  }

  if (collection == "data" && ptr->type == RNA_ShapeKey && StringRef(name) == "co") {
    if (set_ && !editable(*ptr, *prop, name)) {
      return false;
    }
    if (const auto points = items<float3>(*ptr, *prop, RNA_ShapeKeyPoint)) {
      return set_ ? set(*points, array) : get(points->as_span(), array);
    }
  }
  if (collection == "data" && ptr->type == RNA_MeshUVLoopLayer && StringRef(name) == "uv") {
    if (set_ && !editable(*ptr, *prop, name)) {
      return false;
    }
    if (const auto uvs = items<float2>(*ptr, *prop, RNA_MeshUVLoop)) {
      return set_ ? set(*uvs, array) : get(uvs->as_span(), array);
    }
  }
  return false;
}

}  // namespace blender
