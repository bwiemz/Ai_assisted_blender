# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
A lock on an open file, for processes that agree to ask for it, on Linux, macOS and Windows
(stdlib only).

The system drops it when its holder ends, however it ends, so a crash never leaves it stuck. The
file itself stays readable and writable to all: on Windows, which guards the bytes it locks, the
one that is locked lies far beyond what the file holds.
"""

from __future__ import annotations

import sys

__all__ = ("lock", "unlock")

if sys.platform == "win32":
    import ctypes
    import msvcrt
    from ctypes import wintypes
    from typing import final

    _FAIL_IMMEDIATELY = 1
    _EXCLUSIVE = 2
    _ERROR_LOCK_VIOLATION = 33

    @final
    class _Overlapped(ctypes.Structure):
        """``OVERLAPPED``: here, where the locked byte is."""

        _fields_ = [("Internal", ctypes.c_size_t), ("InternalHigh", ctypes.c_size_t), ("Offset", wintypes.DWORD),
                    ("OffsetHigh", wintypes.DWORD), ("hEvent", wintypes.HANDLE)]

    _kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    _kernel.LockFileEx.argtypes = (wintypes.HANDLE, wintypes.DWORD, wintypes.DWORD, wintypes.DWORD, wintypes.DWORD,
                                   ctypes.POINTER(_Overlapped))
    _kernel.UnlockFileEx.argtypes = (wintypes.HANDLE, wintypes.DWORD, wintypes.DWORD, wintypes.DWORD,
                                     ctypes.POINTER(_Overlapped))

    def lock(fd: int, *, shared: bool = False, wait: bool = False) -> bool:
        """
        Lock the file open as ``fd``.

        :param shared: Only against those that ask for it alone, not against each other.
        :param wait: Until it is free, instead of returning False.
        :returns: Whether it is locked now.
        """
        flags = (0 if shared else _EXCLUSIVE) | (0 if wait else _FAIL_IMMEDIATELY)
        if _kernel.LockFileEx(msvcrt.get_osfhandle(fd), flags, 0, 1, 0, _Overlapped(OffsetHigh=1)):
            return True
        error = ctypes.get_last_error()
        if error == _ERROR_LOCK_VIOLATION:
            return False
        raise ctypes.WinError(error)

    def unlock(fd: int) -> None:
        """Let go of the lock :func:`lock` took."""
        if not _kernel.UnlockFileEx(msvcrt.get_osfhandle(fd), 0, 1, 0, _Overlapped(OffsetHigh=1)):
            raise ctypes.WinError(ctypes.get_last_error())
else:
    import fcntl

    def lock(fd: int, *, shared: bool = False, wait: bool = False) -> bool:
        """
        Lock the file open as ``fd``.

        :param shared: Only against those that ask for it alone, not against each other.
        :param wait: Until it is free, instead of returning False.
        :returns: Whether it is locked now.
        """
        try:
            fcntl.flock(fd, (fcntl.LOCK_SH if shared else fcntl.LOCK_EX) | (0 if wait else fcntl.LOCK_NB))
        except BlockingIOError:
            return False
        return True

    def unlock(fd: int) -> None:
        """Let go of the lock :func:`lock` took."""
        fcntl.flock(fd, fcntl.LOCK_UN)
