# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""Download a file that goes on where it was, and check it is the one meant (stdlib only)."""

from __future__ import annotations

__all__ = ("digest", "fetch")

import hashlib
import threading
import urllib.request
from collections.abc import Callable
from pathlib import Path
from urllib.parse import urlsplit

from . import jobs

_CHUNK = 1 << 20
_TRIES = 5


def digest(path: Path, stop: threading.Event | None = None) -> str:
    """The file's sha256; :class:`jobs.Cancelled` is raised once ``stop`` is set."""
    found = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(_CHUNK * 8):
            if stop is not None and stop.is_set():
                raise jobs.Cancelled
            found.update(chunk)
    return found.hexdigest()


def fetch(url: str, path: Path, *, size: int, sha256: str, what: str, count: Callable[[int], None],
          stop: threading.Event) -> None:
    """
    Download ``url`` to ``path``, going on from what an earlier try left, and check it.

    :param what: What to call it in an error.
    :param count: Told of the bytes as they come (fewer than none, when a part is had again).
    :raises RuntimeError: When it cannot be had, or is not the file of this ``size`` and ``sha256``.
    """
    parts = urlsplit(url)
    host = f"{parts.scheme}://{parts.netloc}"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file() and path.stat().st_size == size and digest(path, stop) == sha256:
        count(size)
        return
    part = path.with_name(path.name + ".part")
    counted = failures = 0
    while True:
        have = part.stat().st_size if part.is_file() else 0
        if have > size:
            part.unlink()
            have = 0
        count(have - counted)
        counted = have
        if have == size:
            break
        try:
            request = urllib.request.Request(url, headers={"Range": f"bytes={have}-", "User-Agent": "BlenderAgent"})
            with urllib.request.urlopen(request, timeout=60.0) as answer, part.open("ab") as stream:
                if have and answer.status != 206:  # the whole file again: start it over
                    _ = stream.truncate(0)
                    count(-counted)
                    counted = 0
                while chunk := answer.read(_CHUNK):
                    if stop.is_set():
                        raise jobs.Cancelled
                    _ = stream.write(chunk)
                    count(len(chunk))
                    counted += len(chunk)
                    failures = 0
        except OSError as error:  # refused, reset, timed out: urllib's errors are among them
            failures += 1
            code = getattr(error, "code", None)
            if failures >= _TRIES or (code is not None and code < 500 and code != 429):
                raise RuntimeError(f"could not download {what} from {host}: {error}") from None
            print(f"{path.name}: {error}; trying again", flush=True)
            _ = stop.wait(2.0 ** failures)
    if digest(part, stop) != sha256:
        part.unlink()
        raise RuntimeError(f"{path.name} arrived damaged and was deleted: run the setup again")
    _ = part.replace(path)
