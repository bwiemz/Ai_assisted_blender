# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
The step of ``agent.hand.do`` that lets what a pose has swung out hang down again: long hair, a ribbon, a tassel, an earring.

Such a thing is tied to one bone and goes with it as a board does: a head that tilts by ten degrees swings hair that reaches the
waist a hand's breadth aside, where it stands in the air and fills the gap beside an arm. It really lies on the head as far as that
goes, and falls straight from there. It is bent back below the joint of the bone that carries it, as long as it was.
"""

from __future__ import annotations

__all__ = ("hang",)

import math
from typing import Any, cast

import bpy
import numpy as np
import numpy.typing as npt

from .._numbers import number
from ._eyes import things
from ._form import offset
from ._pose import (
    _figure,  # pyright: ignore[reportPrivateUsage]
    _weights_of,  # pyright: ignore[reportPrivateUsage]
    posed,
    unposed,
)
from ._work import Work, point_arg

Floats = npt.NDArray[np.float64]

_DOWN = np.array((0.0, 0.0, -1.0))
_BENDS = 0.3  # of its length below where it is held: over so much it comes round from the one way to the other


def hang(work: Work, *, on: object, at: object = None, keep: float = 0.15) -> dict[str, Any]:
    """Let the things ``on``, which a pose has swung aside, hang down from ``at`` on, the place where they are held."""
    stays = number(keep, "keep", low=0.0, high=1.0)
    spot = None if at is None else point_arg(at, "at")
    given: list[tuple[bpy.types.Object, Floats, Floats, Floats, Floats]] = []
    for obj in things(on, "on"):
        if obj.type != 'MESH':
            raise TypeError(f"on: {obj.name!r} is a {obj.type.lower()}, not a mesh")
        armature = obj.find_armature()
        if armature is None:
            raise ValueError(f"on: {obj.name!r} is tied to no skeleton, so no pose has swung it; tie it with 'pose' and 'wear'")
        mesh = work.editable(obj)
        now, carries = posed(work, obj, mesh)
        if carries is None:
            continue
        names = [bone.name for bone in cast(bpy.types.Armature, armature.data).bones if bone.use_deform]
        most = names[int(_weights_of(obj, names).sum(axis=0).argmax())]
        held = np.array((_figure(work, obj.name, None).matrix_world @ cast(Any, armature).pose.bones[most].head)[:], dtype=np.float64)
        given.append((obj, now, carries, _turned(carries), held))
    if not given:
        raise ValueError("on: no pose has moved it: 'hang' comes after 'pose'")
    # What hangs together goes together: hair and the ribbon on it bend at one place and by one angle.
    way = _unit(np.mean([entry[3] for entry in given], axis=0))
    held = np.mean([entry[4] for entry in given], axis=0)
    if spot is not None:
        held = _under(work, spot, held)
    long = max(float(((now - held) @ way).max()) for _obj, now, _carries, _way, _held in given)
    if long <= 0.0:
        raise ValueError("at: nothing of it is below that place")
    aside, size = 0.0, work.view.pixel_size(max(float(work.view.project(held[None])[1][0]), 1e-3))
    goal = _unit(stays * way + (1.0 - stays) * _DOWN)
    for obj, now, carries, _way, _held in given:
        steps = _fallen(now - held, way, goal, _BENDS * long)
        aside = max(aside, float(np.linalg.norm(steps, axis=1).max()) / size)
        _ = offset(work, obj, unposed(steps, carries))
    return {"on": [entry[0].name for entry in given], "swung": round(math.degrees(math.acos(float(np.clip(way @ _DOWN, -1.0, 1.0)))), 1), "moved_px": round(aside, 1)}


def _unit(way: Floats) -> Floats:
    return way / max(float(np.linalg.norm(way)), 1e-12)


def _turned(carries: Floats) -> Floats:
    """Where what was down as the thing was built points now."""
    return _unit((carries[:, :, :3] @ _DOWN).mean(axis=0))


def _under(work: Work, spot: Floats, near: Floats) -> Floats:
    """A pixel as a place, as far off as another."""
    return work.on_plane(spot[None], float(work.view.project(near[None])[1][0]))[0]


def _fallen(off: Floats, way: Floats, goal: Floats, bend: float) -> Floats:
    """Steps that take what lies along ``way`` from the origin on round to ``goal``, in a bend that is so long, no part of it stretched."""
    along = np.maximum(off @ way, 0.0)
    grid = np.linspace(0.0, max(float(along.max()), bend) * 1.001, 400)
    share = np.clip(grid / bend, 0.0, 1.0)
    share = share * share * (3.0 - 2.0 * share)
    ways = way + share[:, None] * (goal - way)
    ways /= np.linalg.norm(ways, axis=1, keepdims=True)
    # The middle line, and each place across it turned as the line turns there.
    line = np.concatenate([np.zeros((1, 3)), np.cumsum(0.5 * (ways[1:] + ways[:-1]) * np.diff(grid)[:, None], axis=0)])
    middle = np.stack([np.interp(along, grid, line[:, k]) for k in range(3)], axis=1)
    now = np.stack([np.interp(along, grid, ways[:, k]) for k in range(3)], axis=1)
    now /= np.linalg.norm(now, axis=1, keepdims=True)
    across = off - along[:, None] * way
    axis = np.cross(np.broadcast_to(way, now.shape), now)
    cos = (now @ way)[:, None]
    turned = across * cos + np.cross(axis, across) + axis * (axis * across).sum(axis=1, keepdims=True) / (1.0 + cos)
    return np.where((along > 0.0)[:, None], middle + turned - off, 0.0)
