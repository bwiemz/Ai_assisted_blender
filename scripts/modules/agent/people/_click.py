# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""What a click in the 3D view means to a person's step, and whom they speak to when nobody says."""

from __future__ import annotations

__all__ = ("Aim", "aims", "partner", "whole_of")

from dataclasses import dataclass

import bpy
from mathutils import Vector

from .._doings import STEPS
from .._things import PIECE
from ._perform import everyone, person_of
from ._steps import read

_LARGEST = {"SIT": 3.5, "PICK_UP": 1.5}  # metres a thing of several parts may be large
_NEAR = 6.0  # metres to somebody one speaks to unasked
_SMALL = 2.5  # what is not larger is looked at as a whole, and followed when it moves
_LEVEL = 0.7  # how much up a surface looks that one stands or puts things on


@dataclass(frozen=True)
class Aim:
    """What a step is for, as ``do`` takes it."""

    target: bpy.types.Object | None = None
    at: tuple[float, float, float] | None = None


def _wide(obj: bpy.types.Object) -> float:
    """How large a thing is with all that hangs on it."""
    corners = [one.matrix_world @ Vector(corner) for one in (obj, *obj.children_recursive)
               if one.type in {'MESH', 'CURVE', 'SURFACE', 'META', 'FONT'} for corner in one.bound_box]
    return max((max(co[k] for co in corners) - min(co[k] for co in corners) for k in range(3)), default=0.0)


def whole_of(obj: bpy.types.Object, what: str) -> bpy.types.Object:
    """
    The whole thing that a part belongs to which was clicked on: the chair of its cushion. For ``SIT`` that is what it
    hangs on, too; what else is on a table is a thing of its own.
    """
    most = _LARGEST.get(what)
    while most is not None and PIECE not in obj and (parent := obj.parent) is not None and person_of(parent) is None \
            and (parent.type == 'EMPTY' or what == "SIT") and _wide(parent) <= most:
        obj = parent
    return obj


def aims(rig: bpy.types.Object, what: str, obj: bpy.types.Object | None, at: Vector, normal: Vector) -> list[Aim]:
    """
    What a click means to a step, the likeliest first: the second is for when the first cannot be done.

    :param obj: What was clicked on, or None for the bare ground at ``at``.
    :raises ValueError: When that step is not for such a thing.
    """
    place = (at.x, at.y, at.z)
    wanted = STEPS[what].target
    if obj is None:
        if wanted == "THING":
            raise ValueError("Click on a thing")
        return [Aim(at=place)]
    whose = person_of(obj)
    if whose == rig:
        raise ValueError("Click on something else than themselves")
    if whose is not None:
        if what in {"SIT", "PICK_UP", "PUT_DOWN"}:
            raise ValueError(f"{whose.name} is a person")
        return [Aim(whose)]
    level = normal.z >= _LEVEL
    if what == "SIT":
        thing = whole_of(obj, what)
        return [Aim(thing, place), Aim(thing)] if level else [Aim(thing)]
    if what == "PICK_UP":
        return [Aim(whole_of(obj, what))]
    if what == "PUT_DOWN":
        if not level:
            raise ValueError("Click where it is put down: on something level")
        return [Aim(obj, place)]
    if what == "GO":  # onto the floor, or up to a thing
        return [Aim(at=place), Aim(whole_of(obj, "SIT"))] if level else [Aim(whole_of(obj, "SIT"))]
    return [Aim(obj) if _wide(obj) <= _SMALL else Aim(obj, place)]


def partner(rig: bpy.types.Object) -> bpy.types.Object | None:
    """Whom somebody speaks to when nobody says: who spoke to them last, whom they spoke to last, or who is near."""
    others = [other for other in everyone() if other != rig]
    best: tuple[int, bpy.types.Object | None] = (-1, None)
    for one in (rig, *others):
        record = read(one)
        for step in () if record is None else record.steps:
            if step.kind != "SAY" or step.span is None or step.span[1] <= best[0]:
                continue
            if one == rig and step.thing in others:
                best = (step.span[1], step.thing)
            elif one != rig and step.thing == rig:
                best = (step.span[1], one)
    if best[1] is not None:
        return best[1]
    place = rig.matrix_world.translation
    apart = {other: (other.matrix_world.translation - place).length for other in others}
    nearest = min(others, key=lambda other: apart[other], default=None)
    return nearest if nearest is not None and apart[nearest] <= _NEAR else None
