/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup pyagent
 */

#include <cstdarg>
#include <cstdio>
#include <cstring>

#include "BLI_endian_defines.hh"
#include "BLI_utildefines.hh"

#include "../generic/py_capi_utils.hh"

#include "agent_py_util.hh"

namespace blender::agent {

Mesh *mesh_from_py(PyObject *value, const char *arg_name)
{
  if (value == nullptr || !STREQ(Py_TYPE(value)->tp_name, "Mesh")) {
    PyErr_Format(PyExc_TypeError,
                 "%s: expected a bpy.types.Mesh, not %.200s",
                 arg_name,
                 value ? Py_TYPE(value)->tp_name : "nothing");
    return nullptr;
  }
  return static_cast<Mesh *>(PyC_RNA_AsPointer(value, "Mesh"));
}

bContext *context_from_py(PyObject *value, const char *arg_name)
{
  if (value == nullptr || !STREQ(Py_TYPE(value)->tp_name, "Context")) {
    PyErr_Format(PyExc_TypeError,
                 "%s: expected bpy.context, not %.200s",
                 arg_name,
                 value ? Py_TYPE(value)->tp_name : "nothing");
    return nullptr;
  }
  return static_cast<bContext *>(PyC_RNA_AsPointer(value, "Context"));
}

static bool floats_from_py(PyObject *value, const char *arg_name, float *r_values, const int num)
{
  PyObject *fast = PySequence_Fast(value, "");
  if (fast == nullptr) {
    PyErr_Format(PyExc_TypeError, "%s: expected a sequence of %d numbers", arg_name, num);
    return false;
  }
  const Py_ssize_t len = PySequence_Fast_GET_SIZE(fast);
  /* A matrix arrives as a sequence of rows: flatten one level. */
  if (len != num && len > 0 && len * len == num) {
    PyObject **rows = PySequence_Fast_ITEMS(fast);
    for (Py_ssize_t r = 0; r < len; r++) {
      if (!floats_from_py(rows[r], arg_name, r_values + r * len, int(len))) {
        Py_DECREF(fast);
        return false;
      }
    }
    Py_DECREF(fast);
    return true;
  }
  if (len != num) {
    Py_DECREF(fast);
    PyErr_Format(PyExc_ValueError, "%s: expected %d numbers, got %zd", arg_name, num, len);
    return false;
  }
  PyObject **items = PySequence_Fast_ITEMS(fast);
  for (int i = 0; i < num; i++) {
    const double v = PyFloat_AsDouble(items[i]);
    if (v == -1.0 && PyErr_Occurred()) {
      Py_DECREF(fast);
      PyErr_Format(PyExc_TypeError, "%s: item %d is not a number", arg_name, i);
      return false;
    }
    r_values[i] = float(v);
  }
  Py_DECREF(fast);
  return true;
}

bool matrix_from_py(PyObject *value, const char *arg_name, float4x4 &r_matrix)
{
  float rows[16];
  if (!floats_from_py(value, arg_name, rows, 16)) {
    return false;
  }
  /* Python gives rows; #float4x4 is column-major. */
  for (int r = 0; r < 4; r++) {
    for (int c = 0; c < 4; c++) {
      r_matrix[c][r] = rows[r * 4 + c];
    }
  }
  return true;
}

bool float3_from_py(PyObject *value, const char *arg_name, float3 &r_value)
{
  return floats_from_py(value, arg_name, &r_value.x, 3);
}

bool float4_from_py(PyObject *value, const char *arg_name, float4 &r_value)
{
  return floats_from_py(value, arg_name, &r_value.x, 4);
}

PyBuf::~PyBuf()
{
  if (acquired_) {
    PyBuffer_Release(&view_);
  }
}

static char format_kind(const char *format)
{
  if (format == nullptr) {
    return 'B'; /* Unformatted buffers (bytes) are bytes. */
  }
  /* Skip byte-order / alignment prefixes; a byte order other than the machine's is refused
   * (its values would be read wrong), as a kind no caller asks for. */
  const bool little_endian = ENDIAN_ORDER == L_ENDIAN;
  while (*format && strchr("@=<>!", *format)) {
    if ((*format == '<' && !little_endian) || (ELEM(*format, '>', '!') && little_endian)) {
      return 'x'; /* Pad byte: matches no kind. */
    }
    format++;
  }
  return *format;
}

bool PyBuf::acquire(
    PyObject *obj, const char kind, const int64_t min_len, const char *arg_name, bool writable)
{
  const int flags = PyBUF_C_CONTIGUOUS | PyBUF_FORMAT | (writable ? PyBUF_WRITABLE : 0);
  if (PyObject_GetBuffer(obj, &view_, flags) != 0) {
    PyErr_Clear();
    PyErr_Format(PyExc_TypeError,
                 "%s: expected a contiguous%s buffer (numpy array, array.array or bytes), not "
                 "%.200s",
                 arg_name,
                 writable ? " writable" : "",
                 Py_TYPE(obj)->tp_name);
    return false;
  }
  acquired_ = true;

  const char got = format_kind(view_.format);
  bool ok = false;
  switch (kind) {
    case 'f':
      ok = got == 'f' && view_.itemsize == 4;
      break;
    case 'd':
      ok = got == 'd' && view_.itemsize == 8;
      break;
    case 'i':
      ok = (got == 'i' || got == 'l') && view_.itemsize == 4;
      break;
    case 'B':
      ok = (got == 'B' || got == 'b' || got == 'c' || got == '?') && view_.itemsize == 1;
      break;
  }
  if (!ok) {
    PyErr_Format(PyExc_TypeError,
                 "%s: expected element type %s, got format '%s' (itemsize %zd)",
                 arg_name,
                 kind == 'f' ? "float32" :
                 kind == 'd' ? "float64" :
                 kind == 'i' ? "int32" :
                               "uint8",
                 view_.format ? view_.format : "B",
                 view_.itemsize);
    return false;
  }
  if (min_len >= 0 && this->size() < min_len) {
    PyErr_Format(PyExc_ValueError,
                 "%s: expected at least %lld elements, got %lld",
                 arg_name,
                 (long long)min_len,
                 (long long)this->size());
    return false;
  }
  return true;
}

int64_t PyBuf::size() const
{
  return acquired_ && view_.itemsize > 0 ? int64_t(view_.len / view_.itemsize) : 0;
}

PyObject *value_error(const char *format, ...)
{
  /* PyErr_FormatV knows only a subset of printf (no %g or %f), so format in C. */
  char message[1024];
  va_list args;
  va_start(args, format);
  std::vsnprintf(message, sizeof(message), format, args);
  va_end(args);
  PyErr_SetString(PyExc_ValueError, message);
  return nullptr;
}

}  // namespace blender::agent
