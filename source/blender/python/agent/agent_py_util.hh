/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup pyagent
 *
 * Argument helpers shared by the `_agent` module's functions: typed access to Python buffers
 * (numpy arrays, `array.array`, `bytes`), RNA pointers and matrices. Every helper sets a Python
 * exception and returns false/nullptr on failure, so callers only `return nullptr`.
 */

#pragma once

#include <Python.h>

#include "BLI_compiler_attrs.hh"
#include "BLI_math_matrix_types.hh"
#include "BLI_span.hh"

namespace blender {
struct Mesh;
struct bContext;
}  // namespace blender

namespace blender::agent {

/** A `bpy.types.Mesh` as #Mesh, or nullptr with `TypeError` set. */
Mesh *mesh_from_py(PyObject *value, const char *arg_name);

/** A `bpy.types.Context` (`bpy.context`) as #bContext, or nullptr with `TypeError` set. */
bContext *context_from_py(PyObject *value, const char *arg_name);

/**
 * Read 16 floats (row-major, i.e. `[v for row in matrix for v in row]`, or a `mathutils.Matrix`)
 * into a #float4x4.
 */
bool matrix_from_py(PyObject *value, const char *arg_name, float4x4 &r_matrix);

/** Read a 3-sequence of numbers. */
bool float3_from_py(PyObject *value, const char *arg_name, float3 &r_value);

/** Read a 4-sequence of numbers. */
bool float4_from_py(PyObject *value, const char *arg_name, float4 &r_value);

/**
 * A contiguous Python buffer of one element type, released on destruction.
 * Accepts anything exporting the buffer protocol (numpy, array.array, bytes, memoryview).
 */
class PyBuf {
  Py_buffer view_ = {};
  bool acquired_ = false;

 public:
  PyBuf() = default;
  PyBuf(const PyBuf &) = delete;
  PyBuf &operator=(const PyBuf &) = delete;
  ~PyBuf();

  /**
   * \param kind: 'f' float32, 'd' float64, 'i' int32, 'B' uint8.
   * \param min_len: required minimum number of elements (-1 for any).
   * \param writable: request a writable buffer.
   */
  bool acquire(
      PyObject *obj, char kind, int64_t min_len, const char *arg_name, bool writable = false);

  int64_t size() const;

  template<typename T> Span<T> span() const
  {
    return Span<T>(static_cast<const T *>(view_.buf), this->size());
  }
  template<typename T> MutableSpan<T> mutable_span()
  {
    return MutableSpan<T>(static_cast<T *>(view_.buf), this->size());
  }
};

/** A new `bytes` object holding a copy of \a data. */
template<typename T> PyObject *bytes_from(Span<T> data)
{
  return PyBytes_FromStringAndSize(reinterpret_cast<const char *>(data.data()),
                                   Py_ssize_t(data.size_in_bytes()));
}

/**
 * Set a `ValueError` and return nullptr (for `return error(...)` one-liners). The message is
 * formatted by C `printf` rules (so `%g` works; Python's `%R` and the like do not), checked by
 * the compiler.
 */
PyObject *value_error(const char *format, ...) ATTR_PRINTF_FORMAT(1, 2);

}  // namespace blender::agent
