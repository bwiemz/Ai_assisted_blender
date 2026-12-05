# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
One GPU job at a time: an exclusive ``flock`` on ``gpu.lock`` in :func:`~agent_labels.labels_dir`.

Unreal renders and critic scoring each hold it for their whole run. The kernel drops the lock
when its holder exits, however it exits, so a crash never leaves it stuck.
"""

from __future__ import annotations

import fcntl
import json
import os
import sys
import time
from collections.abc import Generator
from contextlib import contextmanager
from datetime import UTC, datetime
from typing import Any, cast

from .store import labels_dir

__all__ = ("holder", "lock")

_POLL = 0.05


def _path() -> str:
    return str(labels_dir() / "gpu.lock")


def _read(fd: int) -> dict[str, Any] | None:
    os.lseek(fd, 0, os.SEEK_SET)
    raw = os.read(fd, 4096)
    try:
        record = json.loads(raw.decode("utf-8")) if raw else None
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None
    return cast("dict[str, Any]", record) if isinstance(record, dict) else None


def _check(owner: object, timeout: object) -> None:
    if not isinstance(owner, str):
        raise TypeError(f"owner must be a string, not {type(owner).__name__}")
    if not owner:
        raise ValueError("owner must not be empty")
    if isinstance(timeout, bool) or not isinstance(timeout, int | float):
        raise TypeError(f"timeout must be a number, not {type(timeout).__name__}")
    if isinstance(timeout, int) and timeout > sys.float_info.max:  # the deadline's float() would overflow
        raise ValueError(f"timeout must be a finite number of seconds, at most {sys.float_info.max:.3g}")
    if not 0.0 <= timeout < float("inf"):  # rejects NaN as well as negatives and infinity
        raise ValueError(f"timeout must be a finite number of seconds, not {timeout!r}")


@contextmanager
def lock(owner: str, *, timeout: float = 3600.0) -> Generator[None]:
    """
    Hold the GPU for the ``with`` block, waiting for another holder to finish.

    :param owner: Who holds it (``unreal``, ``critic``, …), recorded for :func:`holder`.
    :param timeout: Seconds to wait before giving up.
    :raises TimeoutError: When the GPU stays taken for ``timeout`` seconds; the message names the
        holder.
    """
    _check(owner, timeout)
    fd = os.open(_path(), os.O_RDWR | os.O_CREAT, 0o600)
    try:
        deadline = time.monotonic() + timeout
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"the GPU is still held after {timeout} s by {_read(fd)}") from None
                time.sleep(_POLL)
        record = {"owner": owner, "pid": os.getpid(), "since": datetime.now(UTC).isoformat(timespec="seconds")}
        os.ftruncate(fd, 0)
        os.pwrite(fd, json.dumps(record).encode("utf-8"), 0)
        try:
            yield
        finally:
            os.ftruncate(fd, 0)
            fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


def holder() -> dict[str, Any] | None:
    """
    Who holds the GPU now.

    :returns: ``{"owner", "pid", "since"}``, or None when it is free.
    """
    fd = os.open(_path(), os.O_RDWR | os.O_CREAT, 0o600)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            return _read(fd)
        fcntl.flock(fd, fcntl.LOCK_UN)
        return None
    finally:
        os.close(fd)
