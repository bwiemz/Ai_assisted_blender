# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
In-memory checkpoints of the whole file, and transactions that roll back on error.

A checkpoint is a memory snapshot in the format global undo uses, and ``restore`` works like a
global undo step: data-blocks that did not change since the checkpoint are kept as they are
(unsaved image pixels included) and references to them stay valid. References to data-blocks
that changed or were created after the checkpoint are stale afterwards (they raise
ReferenceError): look them up again by name. Objects in Edit or Sculpt mode come back in Object
mode.

At most 16 user checkpoints are kept (4 GiB in total); the oldest go first. Names starting with
``__`` are internal (transactions, the MCP bridge) and never count against that. Loading a file
drops every checkpoint.

``diff`` lists what changed since a checkpoint: data-blocks added, removed, and changed, with the
aspects that changed in each (``ASPECTS``). It compares against a summary taken at ``push``,
which hashes the file's arrays whole (mesh arrays natively, in place, so the checkpoint keeps
sharing them): a few milliseconds per million mesh faces, for each push and each diff.

A checkpoint does not copy mesh attributes and other large arrays the file uses: it shares them,
so it costs only its own records (about 0.4 MB for an empty file) until an edit replaces an
array. Then it keeps the old one: a stroke on a dense mesh makes each checkpoint taken before it
hold one positions array (1.2 GB at 100M vertices). An array several checkpoints keep counts
once, split between them. ``list`` reports these sizes, and the 4 GiB limit sums them when a
checkpoint is pushed.
"""

from __future__ import annotations

import builtins
import itertools
from collections.abc import Generator
from contextlib import contextmanager
from typing import Any

import _agent
import bpy

from ._file_summary import ASPECTS, Summary, compare, summarize
from ._result import returns

__all__ = (
    "ASPECTS",
    "RolledBack",
    "clear",
    "diff",
    "drop",
    "list",
    "push",
    "restore",
    "transaction",
)

_counter = itertools.count(1)
# The summary of the file at each checkpoint that has one, for `diff`.
_summaries: dict[str, Summary] = {}
# Why a checkpoint taken with a summary has none: the error summarizing the file.
_summary_errors: dict[str, str] = {}


def _sync_summaries() -> None:
    """Forget the summaries of checkpoints that are gone (dropped, evicted, or a file loaded)."""
    names = {name for name, _size in _agent.checkpoint_list()}
    for table in (_summaries, _summary_errors):
        for name in [n for n in table if n not in names]:
            del table[name]


class RolledBack(RuntimeError):
    """
    Raised by ``transaction`` after an error was rolled back.

    ``original`` holds the exception that caused the rollback; it is also the ``__cause__``.
    """

    def __init__(self, original: BaseException, checkpoint: str) -> None:
        super().__init__(f"rolled back to checkpoint {checkpoint!r} after {type(original).__name__}: {original}")
        self.original: BaseException = original
        self.checkpoint: str = checkpoint


def push(name: str | None = None, *, summary: bool = True) -> str:
    """
    Snapshot the whole file in memory.

    :param name: Checkpoint name; generated when None. An existing checkpoint of that name is
        replaced.
    :param summary: Also summarize the file, so ``diff`` can compare against this checkpoint.
    :return: The checkpoint name.
    """
    name = name or f"checkpoint_{next(_counter)}"
    _agent.checkpoint_push(name, bpy.context)
    _ = _summaries.pop(name, None)
    _ = _summary_errors.pop(name, None)
    _sync_summaries()
    if summary:
        try:
            _summaries[name] = summarize()
        except Exception as ex:  # noqa: BLE001 (the summary only serves diff: keep the checkpoint)
            _summary_errors[name] = f"{type(ex).__name__}: {ex}"
    return name


def restore(name: str) -> None:
    """
    Return the file to checkpoint ``name``; the checkpoint stays available.

    Works like a global undo step: references to data-blocks unchanged since the checkpoint stay
    valid; references to changed or newly created ones are stale (look them up again by name).

    :raises KeyError: When there is no such checkpoint.
    """
    _agent.checkpoint_restore(name, bpy.context)
    if not bpy.app.background:
        # Keep the editor's own undo history in step with the restored state.
        try:
            bpy.ops.ed.undo_push(message=f"Restore checkpoint {name}")
        except RuntimeError:
            pass


def drop(name: str) -> None:
    """Free checkpoint ``name``. :raises KeyError: When there is no such checkpoint."""
    _ = _summaries.pop(name, None)
    _ = _summary_errors.pop(name, None)
    _agent.checkpoint_drop(name)


@returns("added", "removed", "changed", "truncated",
          nested={"added": ("*",), "removed": ("*",), "changed": ("*",)})
def diff(name: str, *, limit: int = 200) -> dict[str, Any]:
    """
    What changed in the file since checkpoint ``name``.

    :param limit: Most entries listed: an added or removed name, or a changed data-block,
        counts one. Added come first, then removed, then changed.
    :return: ``{"added": {id_type: [names]}, "removed": {id_type: [names]},
        "changed": {"ID_TYPE:name": [aspects]}, "truncated": bool}``, names sorted. An aspect
        is one of ``ASPECTS``: for an object ``transform`` (constraints included), ``parent``,
        ``data`` (which data-block it uses), ``modifiers``, ``materials`` (slots linked to the
        object), ``visibility``, ``action``, ``pose``; for a mesh ``mesh.topology``,
        ``mesh.positions``, ``mesh.attributes``, ``materials``, ``shape_keys``; ``node_tree``
        for node groups, materials, worlds and lights; ``image.pixels`` (pixels while unsaved,
        else the source) and ``image.size``; ``action`` for an action's keys; ``data`` for the
        settings of other data-blocks (cameras, lights, collections, armatures, curves, scenes,
        texts); and ``custom_properties`` for every data-block. Selection, the active object
        and node positions are not compared, nor what a scene's own top-level collection holds.
    :raises KeyError: When there is no such checkpoint, or it was taken without a summary
        (``transaction`` takes one only with ``keep=True``).
    """
    if limit < 0:
        raise ValueError(f"limit must be 0 or more, not {limit}")
    _sync_summaries()
    before = _summaries.get(name)
    if before is None:
        if name in _summary_errors:
            raise KeyError(f"checkpoint {name!r} has no summary to compare with: summarizing the file "
                           f"failed ({_summary_errors[name]})")
        if name in {n for n, _size in _agent.checkpoint_list()}:
            raise KeyError(f"checkpoint {name!r} has no summary to compare with "
                           "(taken by a transaction, or with summary=False)")
        raise KeyError(f"no checkpoint {name!r}")
    return compare(before, summarize(), limit)


def list() -> builtins.list[tuple[str, int]]:  # shadows the builtin on purpose: agent.checkpoint.list()
    """
    Return ``[(name, size_in_bytes), ...]``, oldest first.

    A size is the memory the checkpoint holds: its own records, plus the arrays only checkpoints
    still keep (split between them). Arrays the file still uses count nothing.
    """
    return _agent.checkpoint_list()


def clear() -> None:
    """Free every checkpoint, internal ones included."""
    _summaries.clear()
    _summary_errors.clear()
    _agent.checkpoint_clear()


def _drop_quietly(name: str) -> None:
    try:
        drop(name)
    except KeyError:
        pass  # Already gone (e.g. the block called clear()).


@contextmanager
def transaction(name: str | None = None, *, keep: bool = False) -> Generator[str, None, None]:
    """
    Run a block that is undone completely if it raises.

    On entry a checkpoint is pushed (an internal one unless ``name`` is given). If the block
    raises, the file is restored to it and ``RolledBack`` is raised with the original exception
    as cause. If the block succeeds the checkpoint is dropped, unless ``keep`` is True; only a
    kept checkpoint gets a summary for ``diff``. KeyboardInterrupt and SystemExit propagate
    without a rollback.

    Example::

        with agent.checkpoint.transaction():
            build_the_rig()          # any exception leaves the file as it was
    """
    checkpoint = push(name or f"__transaction_{next(_counter)}", summary=keep)
    try:
        yield checkpoint
    except (KeyboardInterrupt, SystemExit):
        _drop_quietly(checkpoint)
        raise
    except BaseException as ex:
        try:
            restore(checkpoint)
        finally:
            _drop_quietly(checkpoint)
        raise RolledBack(ex, checkpoint) from ex
    if not keep:
        _drop_quietly(checkpoint)
