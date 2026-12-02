/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup pyagent
 *
 * Named in-memory checkpoints of the whole file (memfile snapshots, the same format global undo
 * uses). A restore replaces #Main the way global undo does and keeps the UI. Every Python
 * reference to data-blocks taken before a restore is stale afterwards.
 */

#include <string>

#include "BLI_vector.hh"

#include "BKE_blender_undo.hh"
#include "BKE_context.hh"
#include "BKE_undo_system.hh"

#include "BLO_undofile.hh"

#include "agent_py_module.hh"
#include "agent_py_util.hh"

namespace blender::agent {

/** Limits: older checkpoints are dropped first once either is exceeded. */
static constexpr int64_t MAX_CHECKPOINTS = 16;
static constexpr size_t MAX_TOTAL_BYTES = size_t(4) << 30;

struct Checkpoint {
  std::string name;
  MemFileUndoData *data = nullptr;
};

/** Oldest first. */
static Vector<Checkpoint> &checkpoints()
{
  static Vector<Checkpoint> list;
  return list;
}

static int64_t find_checkpoint(const char *name)
{
  const Vector<Checkpoint> &list = checkpoints();
  for (const int64_t i : list.index_range()) {
    if (list[i].name == name) {
      return i;
    }
  }
  return -1;
}

static void drop_index(const int64_t index)
{
  Vector<Checkpoint> &list = checkpoints();
  BKE_memfile_undo_free(list[index].data);
  list.remove(index);
}

static void enforce_limits()
{
  Vector<Checkpoint> &list = checkpoints();
  auto total = [&]() {
    size_t bytes = 0;
    for (const Checkpoint &c : list) {
      bytes += c.data->undo_size;
    }
    return bytes;
  };
  while (list.size() > MAX_CHECKPOINTS || (list.size() > 1 && total() > MAX_TOTAL_BYTES)) {
    drop_index(0);
  }
}

PyDoc_STRVAR(
    /* Wrap. */
    py_checkpoint_push_doc,
    ".. function:: checkpoint_push(name, context)\n"
    "\n"
    "   Snapshot the whole file in memory under ``name`` (replacing an older one of that name).\n"
    "\n"
    "   :arg name: Checkpoint name.\n"
    "   :arg context: ``bpy.context``.\n"
    "   :return: Size of the snapshot in bytes.\n"
    "   :rtype: int\n");
static PyObject *py_checkpoint_push(PyObject * /*self*/, PyObject *args)
{
  const char *name;
  PyObject *py_context;
  if (!PyArg_ParseTuple(args, "sO:checkpoint_push", &name, &py_context)) {
    return nullptr;
  }
  bContext *C = context_from_py(py_context, "context");
  if (C == nullptr) {
    return nullptr;
  }
  Main *bmain = CTX_data_main(C);
  MemFileUndoData *data = BKE_memfile_undo_encode(bmain, nullptr);
  if (data == nullptr) {
    PyErr_SetString(PyExc_RuntimeError, "writing the checkpoint failed");
    return nullptr;
  }
  const int64_t existing = find_checkpoint(name);
  if (existing != -1) {
    drop_index(existing);
  }
  checkpoints().append({name, data});
  const size_t size = data->undo_size;
  enforce_limits();
  return PyLong_FromSize_t(size);
}

PyDoc_STRVAR(
    /* Wrap. */
    py_checkpoint_restore_doc,
    ".. function:: checkpoint_restore(name, context)\n"
    "\n"
    "   Replace the current file state with checkpoint ``name`` (it stays available).\n"
    "   All Python references to data-blocks taken before the call are stale afterwards.\n"
    "\n"
    "   :raises KeyError: When no checkpoint has that name.\n");
static PyObject *py_checkpoint_restore(PyObject * /*self*/, PyObject *args)
{
  const char *name;
  PyObject *py_context;
  if (!PyArg_ParseTuple(args, "sO:checkpoint_restore", &name, &py_context)) {
    return nullptr;
  }
  bContext *C = context_from_py(py_context, "context");
  if (C == nullptr) {
    return nullptr;
  }
  const int64_t index = find_checkpoint(name);
  if (index == -1) {
    PyErr_Format(PyExc_KeyError, "no checkpoint named '%s'", name);
    return nullptr;
  }
  if (!BKE_memfile_undo_decode(checkpoints()[index].data, STEP_UNDO, false, C)) {
    PyErr_Format(PyExc_RuntimeError, "restoring checkpoint '%s' failed", name);
    return nullptr;
  }
  Py_RETURN_NONE;
}

PyDoc_STRVAR(
    /* Wrap. */
    py_checkpoint_drop_doc,
    ".. function:: checkpoint_drop(name)\n"
    "\n"
    "   Free checkpoint ``name``.\n"
    "\n"
    "   :raises KeyError: When no checkpoint has that name.\n");
static PyObject *py_checkpoint_drop(PyObject * /*self*/, PyObject *args)
{
  const char *name;
  if (!PyArg_ParseTuple(args, "s:checkpoint_drop", &name)) {
    return nullptr;
  }
  const int64_t index = find_checkpoint(name);
  if (index == -1) {
    PyErr_Format(PyExc_KeyError, "no checkpoint named '%s'", name);
    return nullptr;
  }
  drop_index(index);
  Py_RETURN_NONE;
}

PyDoc_STRVAR(
    /* Wrap. */
    py_checkpoint_list_doc,
    ".. function:: checkpoint_list()\n"
    "\n"
    "   :return: ``[(name, size_in_bytes), ...]``, oldest first.\n"
    "   :rtype: list[tuple[str, int]]\n");
static PyObject *py_checkpoint_list(PyObject * /*self*/, PyObject * /*args*/)
{
  const Vector<Checkpoint> &list = checkpoints();
  PyObject *result = PyList_New(list.size());
  for (const int64_t i : list.index_range()) {
    PyList_SET_ITEM(
        result, i, Py_BuildValue("(sn)", list[i].name.c_str(), Py_ssize_t(list[i].data->undo_size)));
  }
  return result;
}

PyDoc_STRVAR(
    /* Wrap. */
    py_checkpoint_clear_doc,
    ".. function:: checkpoint_clear()\n"
    "\n"
    "   Free every checkpoint.\n");
static PyObject *py_checkpoint_clear(PyObject * /*self*/, PyObject * /*args*/)
{
  while (!checkpoints().is_empty()) {
    drop_index(0);
  }
  Py_RETURN_NONE;
}

PyMethodDef checkpoint_methods[] = {
    {"checkpoint_push", py_checkpoint_push, METH_VARARGS, py_checkpoint_push_doc},
    {"checkpoint_restore", py_checkpoint_restore, METH_VARARGS, py_checkpoint_restore_doc},
    {"checkpoint_drop", py_checkpoint_drop, METH_VARARGS, py_checkpoint_drop_doc},
    {"checkpoint_list", py_checkpoint_list, METH_NOARGS, py_checkpoint_list_doc},
    {"checkpoint_clear", py_checkpoint_clear, METH_NOARGS, py_checkpoint_clear_doc},
    {nullptr, nullptr, 0, nullptr},
};

}  // namespace blender::agent
