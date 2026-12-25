# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""
Child processes that end with this MCP server, even when it is killed outright.

On Linux each child gets a parent-death signal (SIGTERM). That signal goes to the child when the
*thread* that started it ends, not the process, so every child is started from one thread that
lives as long as the server. On Windows the children are in a job object that ends them once its
last handle, the server's, is gone. macOS has neither: there the bridge watches for it itself (its
``--parent``), and a job outlives a killed server.
"""

__all__ = (
    "running",
    "spawn",
)

import ctypes
import functools
import os
import queue
import signal
import subprocess
import sys
import threading
from typing import Any, cast, final

_Reply = queue.Queue[subprocess.Popen[bytes] | BaseException]
_requests: queue.Queue[tuple[list[str], dict[str, Any], _Reply]] = queue.Queue()
_launcher: threading.Thread | None = None
_launcher_lock = threading.Lock()

if sys.platform == "win32":
    from ctypes import wintypes

    _KILL_ON_JOB_CLOSE = 0x2000
    _EXTENDED_LIMITS = 9
    _QUERY_AND_WAIT = 0x1000 | 0x100000
    _WAIT_TIMEOUT = 0x102
    _ERROR_ACCESS_DENIED = 5

    @final
    class _Limits(ctypes.Structure):
        """``JOBOBJECT_EXTENDED_LIMIT_INFORMATION``."""

        _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64),
                    ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                    ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
                    ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD),
                    ("SchedulingClass", wintypes.DWORD), ("IoInfo", ctypes.c_uint64 * 6),
                    ("ProcessMemoryLimit", ctypes.c_size_t), ("JobMemoryLimit", ctypes.c_size_t),
                    ("PeakProcessMemoryUsed", ctypes.c_size_t), ("PeakJobMemoryUsed", ctypes.c_size_t)]

    _kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    _kernel.CreateJobObjectW.restype = wintypes.HANDLE
    _kernel.CreateJobObjectW.argtypes = (ctypes.c_void_p, wintypes.LPCWSTR)
    _kernel.SetInformationJobObject.argtypes = (wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD)
    _kernel.AssignProcessToJobObject.argtypes = (wintypes.HANDLE, wintypes.HANDLE)
    _kernel.OpenProcess.restype = wintypes.HANDLE
    _kernel.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
    _kernel.WaitForSingleObject.argtypes = (wintypes.HANDLE, wintypes.DWORD)
    _kernel.CloseHandle.argtypes = (wintypes.HANDLE,)

    @functools.cache
    def _children() -> int:
        """The job object of this server's children; its handle is never closed, so it ends with the server."""
        job = _kernel.CreateJobObjectW(None, None)
        limits = _Limits(LimitFlags=_KILL_ON_JOB_CLOSE)
        if not job or not _kernel.SetInformationJobObject(job, _EXTENDED_LIMITS, ctypes.byref(limits),
                                                          ctypes.sizeof(limits)):
            raise ctypes.WinError(ctypes.get_last_error())
        return cast(int, job)

    def _start(command: list[str], options: dict[str, Any]) -> subprocess.Popen[bytes]:
        proc = cast("subprocess.Popen[bytes]", subprocess.Popen(command, **options))
        # Not checked: it fails for a child that has ended already.
        _kernel.AssignProcessToJobObject(_children(), int(cast(Any, proc)._handle))
        return proc

    def running(pid: int) -> bool:
        """Whether a process with this id runs."""
        handle = _kernel.OpenProcess(_QUERY_AND_WAIT, False, pid)
        if not handle:
            return ctypes.get_last_error() == _ERROR_ACCESS_DENIED  # another user's
        try:
            return cast(int, _kernel.WaitForSingleObject(handle, 0)) == _WAIT_TIMEOUT
        finally:
            _kernel.CloseHandle(handle)
else:
    _PR_SET_PDEATHSIG = 1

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

    def _start(command: list[str], options: dict[str, Any]) -> subprocess.Popen[bytes]:
        parent_death = functools.partial(_die_with_parent, os.getpid())
        return cast("subprocess.Popen[bytes]", subprocess.Popen(
            command, preexec_fn=parent_death, **options))  # noqa: PLW1509 (see _die_with_parent)

    def running(pid: int) -> bool:
        """Whether a process with this id runs."""
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        except PermissionError:  # another user's
            return True
        return True


def _launch_loop() -> None:
    while True:
        command, options, reply = _requests.get()
        try:
            proc = _start(command, options)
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
