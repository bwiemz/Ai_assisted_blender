# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
PNG writing at an exact bit depth (Blender's own writer picks the depth from the image and the
scene's output settings). Linear values, no colour management.
"""

from __future__ import annotations

import os
import struct
import uuid
import zlib
from collections import deque
from collections.abc import Callable, Generator
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

__all__ = ("Rows", "staged_writes", "write_png", "write_rows")

#: Rows ``first`` to ``last`` of a picture, bottom row first: H x W x C floats, 0 to 1.
Rows = Callable[[int, int], npt.NDArray[Any]]

# PNG colour types by channel count: grey, grey + alpha, RGB, RGBA.
_COLOR_TYPES = {1: 0, 2: 4, 3: 2, 4: 6}
#: Bytes of pixels compressed as one piece: large enough that the pieces lose nothing to being apart.
_BAND_BYTES = 1 << 20
_LEVEL = 4

_pool: ThreadPoolExecutor | None = None


def _chunk(kind: bytes, data: bytes) -> bytes:
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)


def _levels(rows: npt.NDArray[np.generic], bit_depth: int) -> npt.NDArray[np.uint8]:
    """Rows of floats (H x W x C, top first) as the bytes a PNG of ``bit_depth`` holds, H x (W x C x bytes)."""
    band = np.asarray(rows, dtype=np.float32)  # exact enough for 16 bits, half float64's memory
    top = np.float32((2 ** bit_depth) - 1)
    scaled = np.clip(band, 0.0, 1.0)
    scaled *= top
    np.rint(scaled, out=scaled)
    return np.ascontiguousarray(scaled.astype(">u2" if bit_depth == 16 else "u1")).reshape(len(band), -1).view(np.uint8)


def _filtered(rows: npt.NDArray[np.uint8], kind: int, step: int) -> npt.NDArray[np.uint8]:
    """
    Rows as PNG's filter ``kind`` writes them, each after its filter's number: 0 as they are, 1 less the
    pixel to the left (``step`` bytes before), 2 less the row above. ``rows`` has one row more at its top, the
    one above the first.
    """
    out = np.empty((len(rows) - 1, rows.shape[1] + 1), dtype=np.uint8)
    out[:, 0] = kind
    if kind == 0:
        out[:, 1:] = rows[1:]
    elif kind == 1:
        out[:, 1:step + 1] = rows[1:, :step]
        np.subtract(rows[1:, step:], rows[1:, :-step], out=out[:, step + 1:])
    else:
        np.subtract(rows[1:], rows[:-1], out=out[:, 1:])
    return out


def _band(source: Rows, height: int, first: int, last: int, bit_depth: int) -> tuple[bytes, npt.NDArray[np.uint8]]:
    """
    Rows ``first`` to ``last`` of the picture, counted from the top, compressed so that bands follow each
    other in one stream, and the bytes they stand for.
    """
    above = max(first - 1, 0)
    # PNG rows run top to bottom, Blender's bottom to top.
    band = source(height - last, height - above)
    # The least and the largest are NaN when any value is.
    if not (np.isfinite(band.min()) and np.isfinite(band.max())):
        raise ValueError("pixels must be finite")
    rows = _levels(band[::-1], bit_depth)
    if first == 0:
        rows = np.concatenate((np.zeros((1, rows.shape[1]), dtype=np.uint8), rows))
    step = band.shape[2] * bit_depth // 8
    # Which filter packs best depends on the picture (drawn lines: none; photos: the row above). A few rows tell.
    some = max(1, (len(rows) - 1) // 24)
    trials = [np.concatenate([_filtered(rows[k:k + 2], kind, step) for k in range(0, len(rows) - 1, some)]) for kind in range(3)]
    sizes = [len(zlib.compress(trial, 1)) for trial in trials]
    data = _filtered(rows, sizes.index(min(sizes)), step)
    packer = zlib.compressobj(_LEVEL, zlib.DEFLATED, -15, 9)
    packed = packer.compress(data) + packer.flush(zlib.Z_FINISH if last == height else zlib.Z_SYNC_FLUSH)
    return packed, data


def write_png(filepath: str | Path, pixels: npt.ArrayLike, *, bit_depth: int = 16) -> Path:
    """
    Write ``pixels`` (H x W or H x W x C floats in 0..1, C 1 to 4: grey, grey + alpha, RGB,
    RGBA; bottom row first, as Blender stores images) to a PNG of ``bit_depth`` 8 or 16 bits per
    channel. Values are clipped to 0..1 and rounded to the nearest level.

    :return: The path written (parent folders are created).
    :raises ValueError: For another shape, channel count or bit depth, or non-finite values.
    """
    array = np.asarray(pixels)
    if array.dtype.kind not in "fiub":
        array = array.astype(np.float32)
    if array.ndim == 2:
        array = array[:, :, None]
    if array.ndim != 3 or array.shape[2] not in _COLOR_TYPES or array.shape[0] < 1 or array.shape[1] < 1:
        raise ValueError(f"pixels must be H x W or H x W x 1..4, not shape {array.shape}")
    return write_rows(filepath, array.shape, lambda first, last: array[first:last], bit_depth=bit_depth)


def write_rows(filepath: str | Path, shape: tuple[int, ...], source: Rows, *, bit_depth: int) -> Path:
    """
    ``write_png`` for a picture that is never whole in memory: ``source(first, last)`` makes its rows as they
    are written, a few at a time, in any order and in several threads at once (so numpy work only, no ``bpy``).

    :param shape: The picture's height, width and channels.
    :raises ValueError: For a bad bit depth, or values that are not finite; no file is written then.
    """
    global _pool
    if bit_depth not in (8, 16):
        raise ValueError(f"bit_depth must be 8 or 16, not {bit_depth}")
    height, width, channels = shape
    path = Path(filepath)
    # The picture is written in bands, compressed side by side: only a few are held at a time.
    tall = max(1, _BAND_BYTES // (width * channels * bit_depth // 8 + 1))
    bands = [(first, min(first + tall, height)) for first in range(0, height, tall)]
    if len(bands) > 1 and height - bands[-1][0] < tall // 2:  # no sliver at the end
        bands[-2:] = [(bands[-2][0], height)]
    many = min(8, os.cpu_count() or 1)
    if len(bands) > 1 and _pool is None:
        _pool = ThreadPoolExecutor(max_workers=many, thread_name_prefix="agent_png")
    parts = [b"\x89PNG\r\n\x1a\n", _chunk(b"IHDR", struct.pack(
        ">IIBBBBB", width, height, bit_depth, _COLOR_TYPES[channels], 0, 0, 0))]
    check = 1
    waiting: deque[Future[tuple[bytes, npt.NDArray[np.uint8]]]] = deque()
    for index in range(len(bands)):
        if len(bands) == 1 or _pool is None:
            packed, data = _band(source, height, *bands[0], bit_depth)
        else:
            while index + len(waiting) < len(bands) and len(waiting) <= many:
                waiting.append(_pool.submit(_band, source, height, *bands[index + len(waiting)], bit_depth))
            packed, data = waiting.popleft().result()
        check = zlib.adler32(data, check)
        head = b"\x78\x9c" if index == 0 else b""
        tail = struct.pack(">I", check) if index == len(bands) - 1 else b""
        parts.append(_chunk(b"IDAT", head + packed + tail))
    parts.append(_chunk(b"IEND", b""))
    # In one go, so that a failure before this leaves the file that was there.
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as file:
        file.writelines(parts)
    return path


@contextmanager
def staged_writes() -> Generator[Callable[[Path], Path], None, None]:
    """
    Write several files together: the block gets ``stage(path)``, which returns a temporary path
    beside ``path`` to write instead (the same one for the same path). If the block raises, the
    temporary files are deleted and the real paths left as they were; when it ends, each is
    renamed into place. (Should a rename itself fail, the files renamed before it stay, and the
    rest are deleted.)
    """
    pending: dict[Path, Path] = {}
    tag = uuid.uuid4().hex[:8]

    def stage(path: Path) -> Path:
        return pending.setdefault(path, path.with_name(f".{path.name}.{tag}.tmp"))

    try:
        yield stage
        for path, temporary in pending.items():
            os.replace(temporary, path)
    finally:
        for temporary in pending.values():
            temporary.unlink(missing_ok=True)  # all of them on failure; none left after success
