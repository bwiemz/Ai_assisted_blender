# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
In-memory checkpoints of the whole file, and transactions that roll back on error.

A checkpoint is a memory snapshot in the format global undo uses. At most 16 are kept (4 GiB
in total); the oldest go first. After ``restore`` every Python reference to data-blocks taken
earlier is stale: look objects up again by name (``bpy.data.objects["Cube"]``).
"""

from __future__ import annotations

import atexit
import builtins
import itertools
from collections.abc import Generator
from contextlib import contextmanager

import _agent
import bpy

__all__ = (
    "RolledBack",
    "clear",
    "drop",
    "list",
    "push",
    "restore",
    "transaction",
)

_counter = itertools.count(1)


class RolledBack(RuntimeError):
    """
    Raised by ``transaction`` after an error was rolled back.

    ``original`` holds the exception that caused the rollback; it is also the ``__cause__``.
    """

    def __init__(self, original: BaseException, checkpoint: str) -> None:
        super().__init__(f"rolled back to checkpoint {checkpoint!r} after {type(original).__name__}: {original}")
        self.original: BaseException = original
        self.checkpoint: str = checkpoint


def push(name: str | None = None) -> str:
    """
    Snapshot the whole file in memory.

    :param name: Checkpoint name; generated when None. An existing checkpoint of that name is
        replaced.
    :return: The checkpoint name.
    """
    name = name or f"checkpoint_{next(_counter)}"
    _agent.checkpoint_push(name, bpy.context)
    return name


def restore(name: str) -> None:
    """
    Return the file to checkpoint ``name``; the checkpoint stays available.

    All earlier Python references to data-blocks are stale afterwards.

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
    _agent.checkpoint_drop(name)


def list() -> builtins.list[tuple[str, int]]:  # shadows the builtin on purpose: agent.checkpoint.list()
    """Return ``[(name, size_in_bytes), ...]``, oldest first."""
    return _agent.checkpoint_list()


def clear() -> None:
    """Free every checkpoint."""
    _agent.checkpoint_clear()


@contextmanager
def transaction(name: str | None = None, *, keep: bool = False) -> Generator[str, None, None]:
    """
    Run a block that is undone completely if it raises.

    On entry a checkpoint is pushed. If the block raises, the file is restored to it and
    ``RolledBack`` is raised with the original exception as cause. If the block succeeds the
    checkpoint is dropped, unless ``keep`` is True.

    Example::

        with agent.checkpoint.transaction():
            build_the_rig()          # any exception leaves the file as it was
    """
    checkpoint = push(name)
    try:
        yield checkpoint
    except BaseException as ex:
        if isinstance(ex, (KeyboardInterrupt, SystemExit)):
            raise
        restore(checkpoint)
        drop(checkpoint)
        raise RolledBack(ex, checkpoint) from ex
    if not keep:
        drop(checkpoint)


atexit.register(_agent.checkpoint_clear)
