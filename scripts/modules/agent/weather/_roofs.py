# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
What is under the open sky. A picture, seen from straight above, of how high the topmost thing is at each
place: rain stops there, and what lies lower stays dry. One look at the scene makes it, so that nothing
has to be asked of the scene again while a drop falls.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import bpy
import numpy as np
import numpy.typing as npt

from .._nearest import Surface
from .._stage import OWN, Stage

__all__ = ("Roofs", "airy", "look")

Floats = npt.NDArray[np.float64]

#: The picture's side in pixels at most, and how fine it is where it need not be coarser, in metres.
_SIDE, _CELL = 1024, 0.12
#: The widest piece of land it covers, in metres, round where the camera is: past it, all is open sky.
_WIDEST = 600.0
#: How far under the lowest thing a place with nothing at all counts as being.
_NOTHING = -1000.0


@dataclass(frozen=True)
class Roofs:
    """The picture and where it lies: ``corner`` is its low x and y, ``base`` the height its values count from."""

    image: bpy.types.Image
    corner: tuple[float, float]
    side: float
    base: float

    @property
    def cell(self) -> float:
        return self.side / self.image.size[0]


def airy(obj: bpy.types.Object) -> bool:
    """Whether a thing is no roof: leaves drip, and what moves is not there for long."""
    if "agent_foliage" in obj or "agent_billboard" in obj or any(modifier.type == 'ARMATURE' for modifier in obj.modifiers):
        return True
    each: bpy.types.Object | None = obj
    while each is not None:
        held = each.animation_data
        if each.type == 'ARMATURE' or (held is not None and (held.action is not None or len(held.nla_tracks) > 0)):
            return True
        each = each.parent
    return False


def look(where: Stage, low: Floats, high: Floats, around: Floats, name: str = "Weather Roofs") -> Roofs:
    """
    Look down on a scene.

    :param low: The low corner of what is in it, and ``high`` its high one.
    :param around: Where the middle of the picture has to be when it cannot cover all.
    """
    margin = 4.0
    middle = (low[:2] + high[:2]) / 2.0
    side = float(np.max(high[:2] - low[:2])) + 2.0 * margin
    if side > _WIDEST:
        # As much of the scene as there is round the camera.
        reach = (np.array((side, side)) - _WIDEST) / 2.0
        middle = np.clip(around[:2], middle - reach, middle + reach)
        side = _WIDEST
    count = int(np.clip(2 ** math.ceil(math.log2(max(side / _CELL, 1.0))), 64, _SIDE))
    corner = middle - side / 2.0
    steps = (np.arange(count) + 0.5) * side / count
    x, y = np.meshgrid(corner[0] + steps, corner[1] + steps)
    base = float(low[2])
    above = float(high[2]) + 10.0
    origins = np.stack([x.ravel(), y.ravel(), np.full(count * count, above)], axis=1)
    solid = np.array([not airy(obj) for obj in where.owners] or [False], dtype=np.bool_)
    kept = solid[np.maximum(where.owner, 0)] & (where.owner >= 0)
    surface = where.surface if bool(kept.all()) else Surface(where.surface.positions, where.surface.triangles[kept]) \
        if bool(kept.any()) else None
    heights = np.full(count * count, _NOTHING, dtype=np.float32)
    if surface is not None:
        triangle, distance = surface.cast(origins, np.tile(np.array((0.0, 0.0, -1.0)), (len(origins), 1)))
        hit = triangle >= 0
        heights[hit] = (above - distance[hit] - base).astype(np.float32)
    pixels = np.ones((count * count, 4), dtype=np.float32)
    pixels[:, :3] = heights[:, None]
    image: Any = bpy.data.images.new(name, count, count, alpha=True, float_buffer=True, is_data=True)
    image.use_half_precision = False  # or a mountain's heights come in steps
    image.alpha_mode = 'CHANNEL_PACKED'
    image.pixels.foreach_set(pixels.ravel())
    image.pack()
    image[OWN] = "WEATHER"
    return Roofs(image, (float(corner[0]), float(corner[1])), side, base)
