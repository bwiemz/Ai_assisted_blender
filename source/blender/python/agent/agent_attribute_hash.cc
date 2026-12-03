/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup pythonintern
 *
 * `_agent.attribute_hashes`: a hash of every attribute array of a mesh, curves or point cloud,
 * read where it is stored. `agent.checkpoint` summarizes the file with these after each push.
 * Reading the same arrays through RNA asks for write access, which gives the data-block its own
 * copy of every array a checkpoint (or undo step) shares with it.
 */

#include <Python.h>

#include <algorithm>
#include <cstring>
#include <optional>

#include "xxhash.h"

#include "BLI_array.hh"
#include "BLI_cpp_type.hh"
#include "BLI_generic_virtual_array.hh"
#include "BLI_span.hh"
#include "BLI_utildefines.hh"

#include "BKE_attribute.hh"
#include "BKE_curves.hh"

#include "DNA_curves_types.h"
#include "DNA_mesh_types.h"
#include "DNA_pointcloud_types.h"

#include "../generic/py_capi_utils.hh"

#include "agent_py_module.hh"

namespace blender::agent {

/** Bytes fed to the hash at once when an attribute stores a single value for all elements. */
static constexpr int64_t REPEAT_CHUNK = 1 << 16;

/**
 * Feed `values` to `state` as the array they stand for, so an attribute stored as one value
 * hashes the same as when it is expanded (RNA access expands it).
 */
static void hash_values(XXH3_state_t &state, const GVArray &values)
{
  const CPPType &type = values.type();
  if (values.is_span()) {
    const GSpan span = values.get_internal_span();
    XXH3_128bits_update(&state, span.data(), size_t(span.size_in_bytes()));
    return;
  }
  if (values.is_single()) {
    BUFFER_FOR_CPP_TYPE_VALUE(type, value);
    values.get_internal_single_to_uninitialized(value);
    const int64_t per_chunk = std::max<int64_t>(1, REPEAT_CHUNK / type.size);
    Array<char> chunk(per_chunk * type.size);
    for (int64_t i = 0; i < per_chunk; i++) {
      memcpy(chunk.data() + i * type.size, value, size_t(type.size));
    }
    type.destruct(value);
    for (int64_t start = 0; start < values.size(); start += per_chunk) {
      const int64_t count = std::min(per_chunk, values.size() - start);
      XXH3_128bits_update(&state, chunk.data(), size_t(count * type.size));
    }
    return;
  }
  const GVArraySpan span(values);
  XXH3_128bits_update(&state, span.data(), size_t(span.size_in_bytes()));
}

static PyObject *digest_as_bytes(XXH3_state_t &state)
{
  XXH128_canonical_t canonical;
  XXH128_canonicalFromHash(&canonical, XXH3_128bits_digest(&state));
  return PyBytes_FromStringAndSize(reinterpret_cast<const char *>(canonical.digest),
                                   sizeof(canonical.digest));
}

static bool set_item(PyObject *dict, const char *key, PyObject *value)
{
  if (value == nullptr) {
    return false;
  }
  const int error = PyDict_SetItemString(dict, key, value);
  Py_DECREF(value);
  return error == 0;
}

PyDoc_STRVAR(
    /* Wrap. */
    py_attribute_hashes_doc,
    ".. function:: attribute_hashes(data)\n"
    "\n"
    "   A 16-byte hash of each attribute array of a mesh, curves or point cloud, read where it\n"
    "   is stored. (Reading through RNA gives the data-block its own copy of every array a\n"
    "   checkpoint shares.) A hash covers the domain, the type, the size and the values; an\n"
    "   attribute stored as one value hashes as the array it stands for.\n"
    "\n"
    "   :arg data: A ``bpy.types.Mesh``, ``Curves`` or ``PointCloud``.\n"
    "   :return: ``{name: bytes}`` for every attribute, internal ones (names starting with\n"
    "      '.') included, and ``'__offsets'`` for the face offsets of a mesh or the curve\n"
    "      offsets of curves.\n"
    "   :rtype: dict[str, bytes]\n");
static PyObject *py_attribute_hashes(PyObject * /*self*/, PyObject *value)
{
  const char *type_name = value ? Py_TYPE(value)->tp_name : "nothing";
  std::optional<bke::AttributeAccessor> attributes;
  std::optional<Span<int>> offsets;
  if (STREQ(type_name, "Mesh")) {
    const Mesh *mesh = static_cast<const Mesh *>(PyC_RNA_AsPointer(value, "Mesh"));
    if (mesh == nullptr) {
      return nullptr;
    }
    attributes.emplace(mesh->attributes());
    offsets = mesh->face_offsets();
  }
  else if (STREQ(type_name, "Curves")) {
    const Curves *curves = static_cast<const Curves *>(PyC_RNA_AsPointer(value, "Curves"));
    if (curves == nullptr) {
      return nullptr;
    }
    const bke::CurvesGeometry &geometry = curves->geometry.wrap();
    attributes.emplace(geometry.attributes());
    offsets = geometry.offsets();
  }
  else if (STREQ(type_name, "PointCloud")) {
    const PointCloud *points = static_cast<const PointCloud *>(
        PyC_RNA_AsPointer(value, "PointCloud"));
    if (points == nullptr) {
      return nullptr;
    }
    attributes.emplace(points->attributes());
  }
  else {
    PyErr_Format(PyExc_TypeError,
                 "attribute_hashes: expected a bpy.types.Mesh, Curves or PointCloud, not %.200s",
                 type_name);
    return nullptr;
  }

  PyObject *result = PyDict_New();
  XXH3_state_t *state = XXH3_createState();
  bool ok = true;
  attributes->foreach_attribute([&](const bke::AttributeIter &iter) {
    if (!ok) {
      return;
    }
    const bke::GAttributeReader reader = iter.get();
    if (!reader) {
      return;
    }
    XXH3_128bits_reset(state);
    const int64_t header[3] = {int64_t(iter.domain), int64_t(iter.data_type), reader.varray.size()};
    XXH3_128bits_update(state, header, sizeof(header));
    hash_values(*state, reader.varray);
    ok = set_item(result, iter.name.c_str(), digest_as_bytes(*state));
  });
  if (ok && offsets) {
    XXH3_128bits_reset(state);
    XXH3_128bits_update(state, offsets->data(), size_t(offsets->size_in_bytes()));
    ok = set_item(result, "__offsets", digest_as_bytes(*state));
  }
  XXH3_freeState(state);
  if (!ok) {
    Py_DECREF(result);
    return nullptr;
  }
  return result;
}

PyMethodDef attribute_hash_methods[] = {
    {"attribute_hashes", py_attribute_hashes, METH_O, py_attribute_hashes_doc},
    {nullptr, nullptr, 0, nullptr},
};

}  // namespace blender::agent
