/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup pyagent
 *
 * Named in-memory checkpoints of the whole file (memfile snapshots, the same format global undo
 * uses). A restore works like a global undo step: data-blocks unchanged since the checkpoint are
 * kept as they are (runtime data such as unsaved image pixels included, and Python references to
 * them stay valid); changed ones are read back from the checkpoint.
 */

#include <string>

#include "BLI_ghash.hh"
#include "BLI_implicit_sharing.hh"
#include "BLI_listbase.hh"
#include "BLI_map.hh"
#include "BLI_vector.hh"

#include "BKE_blender.hh"
#include "BKE_blender_undo.hh"
#include "BKE_callbacks.hh"
#include "BKE_compositor.hh"
#include "BKE_context.hh"
#include "BKE_idtype.hh"
#include "BKE_lib_query.hh"
#include "BKE_main.hh"
#include "BKE_object.hh"
#include "BKE_scene.hh"
#include "BKE_scene_runtime.hh"
#include "BKE_undo_system.hh"

#include "BLO_undofile.hh"

#include "DEG_depsgraph.hh"

#include "DNA_action_types.h"
#include "DNA_object_types.h"
#include "DNA_scene_types.h"

#include "ED_render.hh"
#include "ED_util.hh"

#include "WM_api.hh"
#include "WM_types.hh"

#include "agent_py_module.hh"
#include "agent_py_util.hh"

namespace blender::agent {

/**
 * Limits: once either is exceeded the oldest user checkpoints are dropped. Internal checkpoints
 * (names starting with "__", taken by transactions and the MCP bridge) are never dropped by
 * the limits, so taking one cannot evict a checkpoint the user asked for.
 */
static constexpr int64_t MAX_CHECKPOINTS = 16;
static constexpr size_t MAX_TOTAL_BYTES = size_t(4) << 30;

struct Checkpoint {
  std::string name;
  MemFileUndoData *data = nullptr;

  bool is_internal() const
  {
    return name.starts_with("__");
  }
};

/**
 * Oldest first, and each one written against the one before it, as undo steps are: a chunk that
 * did not change since then shares the earlier checkpoint's buffer (see #drop_index).
 */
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
  if (index + 1 < list.size()) {
    /* The next checkpoint takes over the buffers it shares with this one. */
    BLO_memfile_merge(&list[index].data->memfile, &list[index + 1].data->memfile);
  }
  BKE_memfile_undo_free(list[index].data);
  list.remove(index);
}

static void clear_all()
{
  /* Newest first: nothing shares its buffers, so none have to change owner. */
  while (!checkpoints().is_empty()) {
    drop_index(checkpoints().size() - 1);
  }
}

/**
 * The memory each checkpoint holds, in the order of #checkpoints(): its own written data, and the
 * shared arrays (mesh attributes and the like, which a memfile keeps by taking a user of them
 * instead of copying) that nothing but checkpoints uses any more, each split evenly between the
 * checkpoints holding it. An array the file (or anything else) still uses costs them nothing, so
 * a checkpoint of a dense mesh is small until an edit replaces one of its arrays: a stroke makes
 * it hold one positions array. These sizes are what the limits sum.
 */
static Vector<size_t> held_bytes()
{
  const Vector<Checkpoint> &list = checkpoints();
  struct Held {
    size_t size = 0;
    int users = 0;
  };
  Map<const ImplicitSharingInfo *, Held> arrays;
  for (const Checkpoint &checkpoint : list) {
    const MemFileSharedStorage *storage = checkpoint.data->memfile.shared_storage;
    if (storage == nullptr) {
      continue;
    }
    for (const auto item : storage->sharing_info_by_address_id.items()) {
      Held &held = arrays.lookup_or_add_default(item.value.sharing_info);
      held.size = storage->size_by_address_id.lookup_default(item.key, 0);
      held.users++;
    }
  }
  Vector<size_t> result(list.size(), 0);
  for (const int64_t i : list.index_range()) {
    const MemFile &memfile = list[i].data->memfile;
    size_t bytes = 0;
    for (const MemFileChunk &chunk : memfile.chunks) {
      if (!chunk.is_identical) {
        bytes += chunk.size;
      }
    }
    if (memfile.shared_storage != nullptr) {
      for (const ImplicitSharingInfoAndData &shared :
           memfile.shared_storage->sharing_info_by_address_id.values())
      {
        const Held &held = arrays.lookup(shared.sharing_info);
        if (shared.sharing_info->strong_users() == held.users) {
          bytes += held.size / size_t(held.users);
        }
      }
    }
    result[i] = bytes;
  }
  return result;
}

static void enforce_limits()
{
  Vector<Checkpoint> &list = checkpoints();
  while (true) {
    int64_t user_count = 0, oldest_user = -1;
    size_t bytes = 0;
    const Vector<size_t> held = held_bytes();
    for (const int64_t i : list.index_range()) {
      bytes += held[i];
      if (!list[i].is_internal()) {
        user_count++;
        if (oldest_user == -1) {
          oldest_user = i;
        }
      }
    }
    const bool over = user_count > MAX_CHECKPOINTS || (user_count > 1 && bytes > MAX_TOTAL_BYTES);
    if (!over) {
      return;
    }
    drop_index(oldest_user);
  }
}

/**
 * Checkpoints belong to the file they were taken in: restoring one after another file was loaded
 * would bring back the old contents under the new file's path.
 */
static void clear_on_load(Main * /*bmain*/,
                          PointerRNA ** /*pointers*/,
                          const int /*pointers_num*/,
                          void * /*arg*/)
{
  clear_all();
}

void checkpoint_module_init()
{
  static bool done = false;
  if (done) {
    return;
  }
  done = true;
  static bCallbackFuncStore load_pre = {nullptr, nullptr, clear_on_load, nullptr, 0};
  BKE_callback_add(&load_pre, BKE_CB_EVT_LOAD_PRE);
  BKE_blender_atexit_register([](void * /*user_data*/) { clear_all(); }, nullptr);
}

/** Write the whole file to a memfile, comparing it chunk by chunk with \a reference if given. */
static MemFileUndoData *encode_main(Main *bmain, MemFileUndoData *reference)
{
  /* Edit-mode and sculpt changes live outside the data-blocks until flushed. */
  ED_editors_flush_edits_ex(bmain, false);
  /* Encoding marks Main as having a memfile undo step; that flag belongs to the undo system. */
  const bool undo_written = bmain->is_memfile_undo_written;
  MemFileUndoData *data = BKE_memfile_undo_encode(bmain, reference);
  bmain->is_memfile_undo_written = undo_written;
  return data;
}

/** Copy of `memfile_undosys_step_id_reused_cb` (editors/undo/memfile_undo.cc). */
static int id_reused_cb(LibraryIDLinkCallbackData *cb_data)
{
  ID *self_id = cb_data->self_id;
  ID **id_pointer = cb_data->id_pointer;
  ID *id = *id_pointer;
  if (id != nullptr && !ID_IS_LINKED(id) && (id->tag & ID_TAG_UNDO_OLD_ID_REUSED_UNCHANGED) == 0) {
    bool do_stop_iter = true;
    if (self_id->id_type() == ID_OB) {
      Object *ob_self = id_cast<Object *>(self_id);
      if (ob_self->type == OB_ARMATURE) {
        if (ob_self->data == id) {
          if (ob_self->pose != nullptr) {
            /* A re-read armature used by an unchanged armature object: the pose's bone pointers
             * must be rebuilt. */
            ob_self->pose->flag |= POSE_RECALC;
          }
        }
        else {
          do_stop_iter = false;
        }
      }
    }
    return do_stop_iter ? IDWALK_RET_STOP_ITER : IDWALK_RET_NOP;
  }
  return IDWALK_RET_NOP;
}

/**
 * Restore \a target the way `memfile_undosys_step_decode` performs a global undo step. The
 * current state is encoded against the checkpoint first, which marks every data-block whose
 * stored form did not change; those are kept from the current Main.
 */
static void run_undo_handlers(bContext *C, const eCbEvent event)
{
  Scene *scene = CTX_data_scene(C);
  wmWindowManager *wm = CTX_wm_manager(C);
  if (scene == nullptr || wm == nullptr) {
    return;
  }
  /* As `ed_undo_step_pre/post` do, so handlers can tell they run inside an undo step. */
  wm->op_undo_depth++;
  BKE_callback_exec_id(CTX_data_main(C), &scene->id, event);
  wm->op_undo_depth--;
}

static bool restore_main(bContext *C, MemFileUndoData *target)
{
  Main *bmain = CTX_data_main(C);
  wmWindowManager *wm = CTX_wm_manager(C);
  if (wm != nullptr) {
    /* Running jobs (renders, bakes, previews) hold pointers into the data about to be freed or
     * re-read: stop them first, as an undo step does. */
    ED_preview_kill_jobs_for_undo(wm, bmain);
    WM_jobs_kill_all(wm);
  }
  run_undo_handlers(C, BKE_CB_EVT_UNDO_PRE);

  MemFileUndoData *current = encode_main(bmain, target);

  GHash *depsgraphs = BKE_scene_undo_depsgraphs_extract(bmain);
  ED_editors_exit(bmain, false);
  const bool need_preview_render_restart = bmain->need_preview_render_restart;

  const bool ok = BKE_memfile_undo_decode(target, STEP_UNDO, true, C);

  /* The identity marks are only valid against the state just encoded. Chunks of `current` that
   * were identical share the checkpoint's buffers and are not freed with it. */
  BKE_memfile_undo_free(current);
  BLO_memfile_clear_future(&target->memfile);

  /* Main has been replaced. */
  bmain = CTX_data_main(C);
  if (bmain->wm.first() != nullptr) {
    ED_editors_init_for_undo(bmain);
  }
  bmain->need_preview_render_restart |= need_preview_render_restart;
  BKE_scene_undo_depsgraphs_restore(bmain, depsgraphs);

  ID *id = nullptr;
  FOREACH_MAIN_ID_BEGIN (bmain, id) {
    if (id->tag & ID_TAG_UNDO_OLD_ID_REUSED_UNCHANGED) {
      BKE_library_foreach_ID_link(bmain, id, id_reused_cb, nullptr, IDWALK_READONLY);
    }
    if (id->id_type() == ID_SCE) {
      Scene *scene = id_cast<Scene *>(id);
      if (bke::compositor::is_enabled(*scene, bke::compositor::ExecutionMode::Preview)) {
        bke::CompositorRuntime &compositor_runtime = scene->runtime->compositor;
        DEG_graph_free(compositor_runtime.preview_depsgraph);
        compositor_runtime.preview_depsgraph = nullptr;
      }
      if (scene->runtime->sequencer.depsgraph) {
        DEG_graph_free(scene->runtime->sequencer.depsgraph);
        scene->runtime->sequencer.depsgraph = nullptr;
      }
    }

    const uint recalc_flags = id->recalc | ((id->tag & ID_TAG_UNDO_OLD_ID_REREAD_IN_PLACE) ?
                                                ID_RECALC_SYNC_TO_EVAL :
                                                IDRecalcFlag(0));
    if (recalc_flags != 0) {
      DEG_id_tag_update_ex(bmain, id, recalc_flags);
    }
    BKE_idtype_id_foreach_embedded_id(id, [&](ID &embedded_id) {
      const uint embedded_recalc_flags = embedded_id.recalc |
                                         ((id->tag & ID_TAG_UNDO_OLD_ID_REREAD_IN_PLACE) ?
                                              ID_RECALC_SYNC_TO_EVAL :
                                              IDRecalcFlag(0));
      if (embedded_recalc_flags != 0) {
        DEG_id_tag_update_ex(bmain, &embedded_id, embedded_recalc_flags);
      }
    });
  }
  FOREACH_MAIN_ID_END;

  FOREACH_MAIN_ID_BEGIN (bmain, id) {
    id->tag &= ~(ID_TAG_UNDO_OLD_ID_REUSED_UNCHANGED | ID_TAG_UNDO_OLD_ID_REUSED_NOUNDO |
                 ID_TAG_UNDO_OLD_ID_REREAD_IN_PLACE);
    /* The tags set above belong to the restored state, not to edits made after it (a second
     * loop, as in `memfile_undosys_step_decode`, since tagging can reach other IDs). */
    id->recalc_after_undo_push = 0;
    BKE_idtype_id_foreach_embedded_id(
        id, [](ID &embedded_id) { embedded_id.recalc_after_undo_push = 0; });
  }
  FOREACH_MAIN_ID_END;

  /* Editor data (edit meshes, sculpt sessions) was freed above and is not in the checkpoint:
   * objects saved in such a mode come back in Object mode rather than in a mode without data. */
  for (Object &ob : bmain->objects) {
    if (ob.mode != OB_MODE_OBJECT && !BKE_object_has_mode_data(&ob, eObjectMode(ob.mode))) {
      ob.mode = OB_MODE_OBJECT;
      DEG_id_tag_update(&ob.id, ID_RECALC_SYNC_TO_EVAL);
    }
  }

  run_undo_handlers(C, BKE_CB_EVT_UNDO_POST);
  if (CTX_wm_manager(C) != nullptr) {
    WM_event_add_notifier(C, NC_SCENE | ND_LAYER_CONTENT, CTX_data_scene(C));
  }
  return ok;
}

PyDoc_STRVAR(
    /* Wrap. */
    py_checkpoint_push_doc,
    ".. function:: checkpoint_push(name, context)\n"
    "\n"
    "   Snapshot the whole file in memory under ``name`` (replacing an older one of that name).\n"
    "   Edit-mode changes are flushed into the data first. Names starting with ``__`` are\n"
    "   internal: they are never dropped to stay within the limits.\n"
    "\n"
    "   :arg name: Checkpoint name.\n"
    "   :arg context: ``bpy.context``.\n"
    "   :return: The memory the snapshot holds, in bytes (see ``checkpoint_list``).\n"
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
  /* Written against the newest checkpoint, so what did not change since then is stored once. */
  MemFileUndoData *data = encode_main(
      bmain, checkpoints().is_empty() ? nullptr : checkpoints().last().data);
  if (data == nullptr) {
    PyErr_SetString(PyExc_RuntimeError, "writing the checkpoint failed");
    return nullptr;
  }
  /* Appended before the one it replaces is dropped, so that one's buffers can move on to it. */
  const int64_t existing = find_checkpoint(name);
  checkpoints().append({name, data});
  if (existing != -1) {
    drop_index(existing);
  }
  enforce_limits();
  /* The limits never drop the newest checkpoint, so it is still the last. */
  return PyLong_FromSize_t(held_bytes().last());
}

PyDoc_STRVAR(
    /* Wrap. */
    py_checkpoint_restore_doc,
    ".. function:: checkpoint_restore(name, context)\n"
    "\n"
    "   Return the file to checkpoint ``name`` (it stays available), like a global undo step.\n"
    "   Data-blocks unchanged since then are kept as they are, so references to them stay\n"
    "   valid; references to changed or newly created data-blocks are stale afterwards.\n"
    "   Objects in Edit or Sculpt mode come back in Object mode.\n"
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
  if (!restore_main(C, checkpoints()[index].data)) {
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
    "   :return: ``[(name, size_in_bytes), ...]``, oldest first. A size is the memory the\n"
    "      checkpoint holds: its own data, and the arrays only checkpoints still use (split\n"
    "      between those holding them). Arrays the file still uses are not copied and count\n"
    "      nothing. The sizes sum to what the 4 GiB limit counts.\n"
    "   :rtype: list[tuple[str, int]]\n");
static PyObject *py_checkpoint_list(PyObject * /*self*/, PyObject * /*args*/)
{
  const Vector<Checkpoint> &list = checkpoints();
  const Vector<size_t> held = held_bytes();
  PyObject *result = PyList_New(list.size());
  for (const int64_t i : list.index_range()) {
    PyList_SET_ITEM(result, i, Py_BuildValue("(sn)", list[i].name.c_str(), Py_ssize_t(held[i])));
  }
  return result;
}

PyDoc_STRVAR(
    /* Wrap. */
    py_checkpoint_clear_doc,
    ".. function:: checkpoint_clear()\n"
    "\n"
    "   Free every checkpoint, internal ones included. Loading a file does this too.\n");
static PyObject *py_checkpoint_clear(PyObject * /*self*/, PyObject * /*args*/)
{
  clear_all();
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
