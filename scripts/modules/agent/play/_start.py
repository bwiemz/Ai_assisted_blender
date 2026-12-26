# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# The bpy stubs leave custom properties, nodes and collections untyped.
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""Where the game begins: a place one can stand at, near where somebody looks."""

from __future__ import annotations

import math
import time
from collections.abc import Collection, Iterator
from dataclasses import dataclass
from typing import final

import bpy
from mathutils import Vector

from ._roles import START, marked

__all__ = ("STARTS", "Start", "start_of")

#: What the game can begin at, and what the panel says of it.
STARTS = {
    "AUTO": ("Where It Suits", "At an object called Player Start, else at the camera, else at a free place nearby"),
    "VIEW": ("This View", "Where you look from in the 3D view"),
    "CURSOR": ("3D Cursor", "At the 3D cursor"),
    "OBJECT": ("Selected Object", "At the active object"),
}

_TALL, _EYES, _WIDE = 1.75, 1.62, 0.3
#: How long (s) to look for a place.
_LOOKS = 1.5
_DOWN, _UP = Vector((0.0, 0.0, -1.0)), Vector((0.0, 0.0, 1.0))


@dataclass
class Start:
    """Where the player stands, and what they look along; all in Blender's axes."""

    at: Vector
    look: Vector
    #: Whether there is something to stand on, and something above.
    ground: bool
    inside: bool
    why: str


@final
class _Space:
    """The scene as one bumps into it."""

    def __init__(self, scene: bpy.types.Scene, depsgraph: bpy.types.Depsgraph, airy: Collection[str],
                 water: Collection[str]) -> None:
        self.scene, self.depsgraph, self.airy, self.water = scene, depsgraph, airy, water

    def hit(self, at: Vector, way: Vector, far: float) -> tuple[Vector, Vector, bool] | None:
        """The first thing on the way that is no leaf: where, its normal, and whether it is water."""
        start, left = at.copy(), far
        for _turn in range(24):
            found, where, normal, _face, obj, _matrix = self.scene.ray_cast(self.depsgraph, start[:], way[:],
                                                                            distance=left)
            if not found or obj is None:
                return None
            name = obj.original.name if obj.original is not None else obj.name
            if name not in self.airy:
                return Vector(where[:]), Vector(normal[:]), name in self.water
            left -= (Vector(where[:]) - start).length + 1e-3
            start = Vector(where[:]) + way * 1e-3
            if left <= 0.0:
                return None
        return None

    def floor(self, at: Vector, far: float = 60.0) -> Vector | None:
        """What one would stand on under a place; None over water, a slope, or nothing."""
        found = self.hit(at, _DOWN, far)
        if found is None or found[2] or abs(found[1].z) < 0.75:
            return None
        return found[0]

    def free(self, feet: Vector) -> bool:
        """Whether somebody fits there."""
        if self.hit(feet + Vector((0.0, 0.0, 0.1)), _UP, _TALL) is not None:
            return False
        for height in (0.15, 0.45, 0.8, 1.2, 1.6):
            middle = feet + Vector((0.0, 0.0, height))
            for k in range(8):
                turn = k * math.pi / 4.0
                if self.hit(middle, Vector((math.cos(turn), math.sin(turn), 0.0)), _WIDE) is not None:
                    return False
        return True

    def roofed(self, feet: Vector) -> bool:
        """Whether there is a ceiling."""
        eyes = feet + Vector((0.0, 0.0, _EYES))
        return sum(self.hit(eyes, Vector((x, y, 1.0)).normalized(), 30.0) is not None
                   for x, y in ((0.0, 0.0), (0.5, 0.0), (-0.5, 0.0), (0.0, 0.5), (0.0, -0.5))) >= 4

    def open_way(self, feet: Vector) -> Vector:
        """Where one sees furthest."""
        eyes = feet + Vector((0.0, 0.0, _EYES))
        best, most = Vector((0.0, 1.0, 0.0)), -1.0
        for k in range(16):
            turn = k * math.pi / 8.0
            way = Vector((math.cos(turn), math.sin(turn), 0.0))
            found = self.hit(eyes, way, 60.0)
            far = 60.0 if found is None else (found[0] - eyes).length
            if far > most + 0.5:
                best, most = way, far
        return best


def _rings(around: Vector) -> Iterator[Vector]:
    """Places around one, further and further off."""
    yield around
    for far in (0.4, 0.8, 1.3, 2.0, 3.0, 4.5, 6.5, 9.0, 13.0, 19.0, 28.0, 40.0):
        count = 8 if far < 2.0 else 12
        for k in range(count):
            turn = 2.0 * math.pi * (k + 0.5 * (count == 12)) / count
            yield around + Vector((far * math.cos(turn), far * math.sin(turn), 0.0))


def _near(space: _Space, eyes: Vector, look: Vector | None, why: str, *, roofed: bool = False,
          far: float = 60.0) -> Start | None:
    """The free place nearest to one, for somebody whose eyes would be about there."""
    until = time.perf_counter() + _LOOKS
    second: Start | None = None
    for place in _rings(eyes):
        if time.perf_counter() > until:
            break
        feet = space.floor(place, far)
        if feet is None or not space.free(feet):
            continue
        inside = space.roofed(feet)
        along = look if look is not None else space.open_way(feet)
        found = Start(feet, along, True, inside, why)
        if inside or not roofed:
            return found
        second = second or found
    return second


def _flat(way: Vector) -> Vector:
    """A direction, no steeper than one looks when walking."""
    level = Vector((way.x, way.y, 0.0))
    if level.length < 0.2:
        return Vector((0.0, 1.0, 0.0)) if level.length < 1e-4 else level.normalized()
    tilt = max(-0.35, min(0.35, way.normalized().z))
    return (level.normalized() + Vector((0.0, 0.0, tilt))).normalized()


def _marked(scene: bpy.types.Scene) -> bpy.types.Object | None:
    """The object the game is to begin at, by its mark or by its name."""
    named: bpy.types.Object | None = None
    for obj in scene.objects:
        if marked(obj) == START:
            return obj
        if "".join(each for each in obj.name.lower() if each.isalpha()) in ("playerstart", "spawn", "spawnpoint"):
            named = named or obj
    return named


def start_of(scene: bpy.types.Scene, depsgraph: bpy.types.Depsgraph, wanted: str, *, airy: Collection[str],
             water: Collection[str], low: Vector, high: Vector, view: tuple[Vector, Vector] | None = None) -> Start:
    """
    Where the game begins.

    :param wanted: One of ``STARTS``.
    :param airy: The objects one walks through, and ``water``: those of water.
    :param low: The corners of all there is, ``high`` the other.
    :param view: For ``VIEW``: where from, and which way.
    :raises ValueError: When there is no view, or no object, to begin at.
    """
    space = _Space(scene, depsgraph, airy, water)
    middle = (low + high) / 2.0
    found: Start | None = None
    at: tuple[Vector, Vector | None, str] | None = None
    there = _marked(scene)
    if wanted == "VIEW":
        if view is None:
            raise ValueError("there is no 3D view to begin at")
        at = view[0], _flat(view[1]), "where you looked from"
    elif wanted == "CURSOR":
        at = scene.cursor.location + Vector((0.0, 0.0, 1.0)), None, "at the 3D cursor"
    elif wanted == "OBJECT" or there is not None:
        obj = there if wanted != "OBJECT" else bpy.context.view_layer.objects.active
        if obj is None:
            raise ValueError("select the object to begin at")
        where = obj.matrix_world.translation
        facing = obj.matrix_world.to_3x3() @ Vector((0.0, -1.0, 0.0))
        at = where + Vector((0.0, 0.0, 0.5 if obj.type == 'EMPTY' else 0.1)), _flat(facing), f"at {obj.name}"
    elif scene.camera is not None:
        eye = scene.camera.matrix_world
        look = eye.to_3x3() @ Vector((0.0, 0.0, -1.0))
        feet = space.floor(eye.translation, 3.5)
        if feet is not None:
            at = eye.translation.copy(), _flat(look), "where the camera is"
        else:  # it looks on from outside: to what it looks at
            seen = space.hit(eye.translation, look.normalized(), 500.0)
            if seen is not None:
                at = seen[0] + Vector((0.0, 0.0, 1.0)), None, "where the camera looks"
    if at is not None:
        found = _near(space, *at, roofed=at[2] == "where the camera looks" and _covered(space, low, high))
    if found is None:
        above = Vector((middle.x, middle.y, high.z + 1.0))
        within = Vector((middle.x, middle.y, min(low.z + 2.0, middle.z)))
        deep = high.z - low.z + 2.0
        if _covered(space, low, high):
            found = _near(space, within, None, "at a free place", roofed=True)
        found = found or _near(space, above, None, "at a free place", far=deep) or _near(space, within, None, "at a free place")
    if found is not None:
        return found
    # Nothing to stand on: beside it all, on ground of its own.
    far = max(high.x - low.x, high.y - low.y, high.z - low.z) * 0.9 + 2.0
    feet = Vector((middle.x, low.y - min(far, 30.0), low.z))
    return Start(feet, _flat(middle - feet), False, False, "beside it")


def _covered(space: _Space, low: Vector, high: Vector) -> bool:
    """Whether what there is, is mostly inside: a room, not a land with a house on it."""
    if max(high.x - low.x, high.y - low.y) > 45.0:
        return False
    middle = Vector(((low.x + high.x) / 2.0, (low.y + high.y) / 2.0, high.z + 1.0))
    return space.hit(middle, _DOWN, 100.0) is not None
