# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""A rectangle of an image's pixels, as they are stored: 8 bits or float, rows bottom first."""

from __future__ import annotations

__all__ = ("PAINTED", "read_part", "write_part")

from typing import Any

import _agent
import bpy
import numpy as np
import numpy.typing as npt

#: The property of an image whose pixels have to be packed before the file is saved.
PAINTED = "agent_hand_painted"


def read_part(image: bpy.types.Image, x: int, y: int, width: int, height: int) -> npt.NDArray[Any]:
    """The pixels of a rectangle, rows x columns x channels; not to be written to."""
    data, channels, is_float = _agent.image_read(image, x, y, width, height)
    return np.frombuffer(data, dtype=np.float32 if is_float else np.uint8).reshape(height, width, channels)


def write_part(image: bpy.types.Image, x: int, y: int, pixels: npt.NDArray[Any]) -> None:
    """Put pixels as ``read_part`` gives them back into an image."""
    _agent.image_write(image, x, y, pixels.shape[1], pixels.shape[0], np.ascontiguousarray(pixels))
    image[PAINTED] = True
