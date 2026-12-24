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
from collections.abc import Callable, Generator
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import numpy.typing as npt

__all__ = ("staged_writes", "write_png")

# PNG colour types by channel count: grey, grey + alpha, RGB, RGBA.
_COLOR_TYPES = {1: 0, 2: 4, 3: 2, 4: 6}


def _chunk(kind: bytes, data: bytes) -> bytes:
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)


def write_png(filepath: str | Path, pixels: npt.ArrayLike, *, bit_depth: int = 16) -> Path:
    """
    Write ``pixels`` (H x W or H x W x C floats in 0..1, C 1 to 4: grey, grey + alpha, RGB,
    RGBA; bottom row first, as Blender stores images) to a PNG of ``bit_depth`` 8 or 16 bits per
    channel. Values are clipped to 0..1 and rounded to the nearest level.

    :return: The path written (parent folders are created).
    :raises ValueError: For another shape, channel count or bit depth, or non-finite values.
    """
    if bit_depth not in (8, 16):
        raise ValueError(f"bit_depth must be 8 or 16, not {bit_depth}")
    array = np.asarray(pixels, dtype=np.float32)  # exact enough for 16 bits, half float64's memory
    if array.ndim == 2:
        array = array[:, :, None]
    if array.ndim != 3 or array.shape[2] not in _COLOR_TYPES or array.shape[0] < 1 or array.shape[1] < 1:
        raise ValueError(f"pixels must be H x W or H x W x 1..4, not shape {array.shape}")
    if not np.isfinite(array).all():
        raise ValueError("pixels must be finite")
    height, width, channels = array.shape
    top = np.float32((2 ** bit_depth) - 1)
    levels = np.rint(np.clip(array[::-1], 0.0, 1.0) * top)  # PNG rows run top to bottom
    rows = levels.astype(">u2" if bit_depth == 16 else "u1").reshape(height, width * channels)
    # Filter type 0 (none) before every row.
    raw = np.hstack((np.zeros((height, 1), dtype=np.uint8), rows.view(np.uint8))).tobytes()
    header = struct.pack(">IIBBBBB", width, height, bit_depth, _COLOR_TYPES[channels], 0, 0, 0)
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", header) + _chunk(b"IDAT", zlib.compress(raw, 6))
                     + _chunk(b"IEND", b""))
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
