# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""How much memory this program can still take. A program that takes more than there is gets killed without a word."""

from __future__ import annotations

__all__ = ("memory_left",)

import ctypes
import re
import sys
from pathlib import Path
from typing import final

_CGROUPS = Path("/sys/fs/cgroup")
#: The names of a cgroup's limit, of what is used of it, and of what of that can be had back, for each of the two kinds of them.
_KINDS = (("", "memory.max", "memory.current", "inactive_file"), ("memory", "memory.limit_in_bytes", "memory.usage_in_bytes", "total_inactive_file"))


def memory_left() -> int | None:
    """Bytes, or None where the system does not say. In a container it is what the container may still take."""
    if sys.platform == "win32":
        return _windows()
    try:
        found = re.search(r"^MemAvailable:\s+(\d+)", Path("/proc/meminfo").read_text(encoding="ascii"), re.MULTILINE)
        groups = Path("/proc/self/cgroup").read_text(encoding="utf-8")
    except OSError:
        return None
    left = [] if found is None else [int(found.group(1)) * 1024]
    for line in groups.splitlines():
        _number, kinds, path = line.split(":", 2)
        for kind, limit, used, spare in _KINDS:
            if kind == "" and kinds == "" or kind and kind in kinds.split(","):
                left += _of_groups(_CGROUPS / kind / path.lstrip("/"), _CGROUPS / kind, limit, used, spare)
    return min(left, default=None)


def _of_groups(folder: Path, root: Path, limit: str, used: str, spare: str) -> list[int]:
    """What is left of the limit of a cgroup and of each it lies in."""
    out: list[int] = []
    while True:
        try:
            most = (folder / limit).read_text(encoding="ascii").strip()
            if most != "max":
                kept = re.search(rf"^{spare} (\d+)", (folder / "memory.stat").read_text(encoding="ascii"), re.MULTILINE)
                out.append(max(int(most) - int((folder / used).read_text(encoding="ascii")) + (0 if kept is None else int(kept.group(1))), 0))
        except (OSError, ValueError):
            pass  # not every one has a limit, nor may every one be read
        if folder == root or root not in folder.parents:
            return out
        folder = folder.parent


def _windows() -> int | None:
    @final
    class Status(ctypes.Structure):
        _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [(name, ctypes.c_ulonglong) for name in (
            "total", "left", "total_paged", "left_paged", "total_virtual", "left_virtual", "extended")]

    status = Status()
    status.length = ctypes.sizeof(Status)
    kernel = ctypes.windll.kernel32
    return int(status.left) if kernel.GlobalMemoryStatusEx(ctypes.byref(status)) else None
