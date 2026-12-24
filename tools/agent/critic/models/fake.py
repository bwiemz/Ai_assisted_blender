# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
``fake``: a backend with no weights, for the tests. An image's value is a hash of its file's
bytes, from 0 up to (not including) 1; a view's value is the mean of its images'. The same files
always score the same. It reads every panel, whatever its pass.
"""

from __future__ import annotations

import hashlib
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

__all__ = ("ALWAYS_ADVISORY", "DELAY", "PASSES", "WORST", "load", "score", "unload")

ALWAYS_ADVISORY = False
WORST = "min"
PASSES: tuple[str, ...] = ()  # every pass
#: Seconds each score waits first (the worker's ``--fake-delay``), so a test can catch one midway.
DELAY = 0.0


def load() -> None:
    """Nothing to read."""


def unload() -> None:
    """Nothing to drop."""


def score(images: Sequence[Mapping[str, str]], context: Mapping[str, Any]) -> dict[str, float]:
    """
    A value per view: the mean over the view's images of a hash of each file's bytes.

    :raises ValueError: For an image that cannot be read, naming it.
    """
    _ = context  # the interface's: the fake ignores it
    if DELAY > 0.0:
        time.sleep(DELAY)
    values: dict[str, list[float]] = {}
    for image in images:
        path = Path(image["path"])
        try:
            data = path.read_bytes()
        except OSError as error:
            raise ValueError(f"cannot read the image {path}: {error.strerror or error}") from None
        values.setdefault(image["view"], []).append(int.from_bytes(hashlib.sha256(data).digest()[:8]) / 2.0**64)
    return {view: sum(found) / len(found) for view, found in values.items()}
