# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""
Child processes that end with this MCP server, even when it is killed outright.

On Linux each child gets a parent-death signal (SIGTERM). That signal goes to the child when the
*thread* that started it ends, not the process, so every child is started from one thread that
lives as long as the server.
"""

__all__ = (
    "spawn",
)

import ctypes
import functools
import os
import queue
import signal
import subprocess
import threading
from typing import Any, cast

_PR_SET_PDEATHSIG = 1

_Reply = queue.Queue[subprocess.Popen[bytes] | BaseException]
_requests: queue.Queue[tuple[list[str], dict[str, Any], _Reply]] = queue.Queue()
_launcher: threading.Thread | None = None
_launcher_lock = threading.Lock()


def _prctl() -> Any:
    try:
        return ctypes.CDLL(None, use_errno=True).prctl
    except (OSError, AttributeError):
        return None


_PRCTL = _prctl()


def _die_with_parent(parent: int) -> None:
    # Runs in the child between fork and exec: no imports, no locks.
    if _PRCTL is not None:
        _PRCTL(_PR_SET_PDEATHSIG, signal.SIGTERM, 0, 0, 0)
    if os.getppid() != parent:  # The server already died.
        os._exit(1)


def _launch_loop() -> None:
    while True:
        command, options, reply = _requests.get()
        try:
            parent_death = functools.partial(_die_with_parent, os.getpid())
            proc = cast("subprocess.Popen[bytes]", subprocess.Popen(
                command, preexec_fn=parent_death, **options))  # noqa: PLW1509 (see _die_with_parent)
        except BaseException as ex:  # Handed back to the caller's thread.
            reply.put(ex)
        else:
            reply.put(proc)


def spawn(command: list[str], **options: Any) -> subprocess.Popen[bytes]:
    """``subprocess.Popen(command, **options)`` for a child that ends with this server."""
    global _launcher
    with _launcher_lock:
        if _launcher is None:
            _launcher = threading.Thread(target=_launch_loop, name="child-launcher", daemon=True)
            _launcher.start()
    reply: _Reply = queue.Queue()
    _requests.put((command, options, reply))
    result = reply.get()
    if isinstance(result, BaseException):
        raise result
    return result
