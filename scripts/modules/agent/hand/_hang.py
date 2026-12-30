# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
The step of ``agent.hand.do`` that lets what a pose has swung out hang down again: long hair, a ribbon, a tassel, an earring.

Such a thing is tied to one bone and goes with it as a board does: a head that tilts by ten degrees swings hair that reaches the
waist a hand's breadth aside, where it stands in the air and fills the gap beside an arm. It really lies on the head as far as that
goes, and falls straight from there. It is bent back below the joint of the bone that carries it, as long as it was.

In a wind it streams instead: its ends more than what is near the joint, in waves that run down it. One wind blows through all that
hangs together, so a ribbon stays on the hair, and locks that lie apart part a little.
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
from ._paint import noise_at
from ._pose import (
    _figure,  # pyright: ignore[reportPrivateUsage]
    _weights_of,  # pyright: ignore[reportPrivateUsage]
    posed,
    unposed,
)
from ._settle import blown
from ._work import Work, point_arg

Floats = npt.NDArray[np.float64]

_DOWN = np.array((0.0, 0.0, -1.0))
_BENDS = 0.3  # of its length below where it is held: over so much it comes round from the one way to the other
_LIFTS = (0.45, 1.1)  # how much of the wind there is where it is held, and how much more at its ends
_WAVES = (1.15, 0.42)  # how many waves run down it in a wind, and by how many radians the ends of a strong one turn
_GUSTS = (9, 0.3, 0.35)  # so many winds side by side; how wide each is, of its length; how much stronger one is than another


def hang(work: Work, *, on: object, at: object = None, keep: float = 0.15, wind: object = (0.0, 0.0)) -> dict[str, Any]:
    """Let the things ``on``, which a pose has swung aside, hang down from ``at`` on, the place where they are held, or stream in a ``wind``."""
    stays = number(keep, "keep", low=0.0, high=1.0)
    spot = None if at is None else point_arg(at, "at")
    blows = blown(work, wind)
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
    for obj, now, carries, _way, _held in given:
        steps = _fallen(now - held, way, stays, blows, long)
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


def _fallen(off: Floats, way: Floats, stays: float, blows: Floats, long: float) -> Floats:
    """Steps that take what lies along ``way`` from the origin on round to where it falls, in a bend that is so long, no part of it stretched."""
    along = np.maximum(off @ way, 0.0)
    across = off - along[:, None] * way
    grid = np.linspace(0.0, max(float(along.max()), _BENDS * long) * 1.001, 400)
    many, wide, _stronger = _GUSTS
    if blows.any():
        gust = np.clip(1.6 * (np.asarray(noise_at(across / (wide * long), 5)) - 0.5) + 0.5, 0.0, 1.0) * (many - 1.0)
    else:
        many, gust = 1, np.zeros(len(off))
    middle, now = np.zeros_like(off), np.zeros_like(off)
    for k in range(many):
        much = np.clip(1.0 - np.abs(gust - k), 0.0, 1.0)[:, None]
        if not much.any():
            continue
        ways = _streamed(grid / long, way, stays, blows, k / max(many - 1.0, 1.0))
        line = np.concatenate([np.zeros((1, 3)), np.cumsum(0.5 * (ways[1:] + ways[:-1]) * np.diff(grid)[:, None], axis=0)])
        middle += much * np.stack([np.interp(along, grid, line[:, axis]) for axis in range(3)], axis=1)
        now += much * np.stack([np.interp(along, grid, ways[:, axis]) for axis in range(3)], axis=1)
    # Each place across the middle line is turned as the line turns there.
    now /= np.linalg.norm(now, axis=1, keepdims=True)
    axis = np.cross(np.broadcast_to(way, now.shape), now)
    cos = (now @ way)[:, None]
    turned = across * cos + np.cross(axis, across) + axis * (axis * across).sum(axis=1, keepdims=True) / np.maximum(1.0 + cos, 0.05)
    return np.where((along > 0.0)[:, None], middle + turned - off, 0.0)


def _streamed(down: Floats, way: Floats, stays: float, blows: Floats, gust: float) -> Floats:
    """Which way a hair goes at shares ``down`` its length, in the one of the winds side by side that ``gust``, 0 to 1, says."""
    share = np.clip(down / _BENDS, 0.0, 1.0)
    share = (share * share * (3.0 - 2.0 * share))[:, None]
    lifted = (_LIFTS[0] + _LIFTS[1] * down)[:, None] * blows * (1.0 + _GUSTS[2] * (gust - 0.5))
    goal = _DOWN + lifted
    goal /= np.maximum(np.linalg.norm(goal, axis=1, keepdims=True), 1e-12)
    ways = way + share * (stays * way + (1.0 - stays) * goal - way)
    ways /= np.maximum(np.linalg.norm(ways, axis=1, keepdims=True), 1e-12)
    strong = float(np.linalg.norm(blows))
    if strong <= 0.0:
        return ways
    # The waves run in the plane in which it streams, and a little out of it.
    aside = _unit(np.cross(_DOWN, blows)) if np.linalg.norm(np.cross(_DOWN, blows)) > 1e-6 * strong else np.array((1.0, 0.0, 0.0))
    turn = 2.0 * math.pi * (_WAVES[0] * down - 0.9 * gust)
    size = _WAVES[1] * min(strong, 1.0) ** 0.5 * down
    up = np.cross(np.broadcast_to(aside, ways.shape), ways)
    ways = ways + (size * np.sin(turn))[:, None] * up + (0.4 * size * np.cos(1.3 * turn))[:, None] * aside
    return ways / np.linalg.norm(ways, axis=1, keepdims=True)
