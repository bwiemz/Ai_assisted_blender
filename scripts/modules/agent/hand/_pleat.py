# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
The step of ``agent.hand.do`` that lays finished cloth in folds.

A tailor cuts, borders and embroiders a cloth while it is flat, and gathers it then. Made the other way round, the edge of a coat
wanders with each fold it was cut through, and what is painted across the folds is torn: some of it lies where the brush did not
come. So the cloth is made smooth, with all that is on it, and laid in folds last; its lining, its trims and its paint go along.
"""

from __future__ import annotations

__all__ = ("pleat",)

import math
from typing import Any, cast

import bpy
import numpy as np
import numpy.typing as npt

from .._nearest import Surface
from .._numbers import number, whole
from ._eyes import things
from ._form import offset
from ._make import (
    _leaning,  # pyright: ignore[reportPrivateUsage]
    _pleated,  # pyright: ignore[reportPrivateUsage]
    depth_of,
)
from ._pose import posed, unposed
from ._settle import (
    _sewn_on,  # pyright: ignore[reportPrivateUsage]
    _taken_along,  # pyright: ignore[reportPrivateUsage]
)
from ._work import Work, path_arg

Floats = npt.NDArray[np.float64]

_FINE = 64  # places the line of one fold is known at
_EDGE = 0.03  # of a cloth's length: what is so near to where it is held counts as held
_WIDE = 0.2  # of a fold: faces wider than that cannot show it
_PARTS = 72  # of the full round, to tell how much of it a cloth goes


def pleat(work: Work, *, on: object, axis: object = None, pleats: int = 12, fold: float | None = None, vary: float = 0.5,
          seed: int = 0, depth: object = None, with_: object = None) -> dict[str, Any]:
    """Lay the cloths ``on`` in folds round an axis, deeper towards their end; what is sewn on them goes along."""
    cloths, named = things(on, "on"), None if with_ is None else [] if with_ in ([], ()) else things(with_, "with")
    for arg, found in (("on", cloths), ("with", named or [])):
        for obj in found:
            if obj.type != 'MESH':
                raise TypeError(f"{arg}: {obj.name!r} is a {obj.type.lower()}, not a mesh")
    twice = {obj.name for obj in cloths} & {obj.name for obj in named or []}
    if twice:
        raise ValueError(f"with: {min(twice)!r} is in 'on' too")
    many = whole(pleats, "pleats", low=2, high=128)
    turns, waves, begins = _pleated(_FINE * many, many, number(vary, "vary", low=0.0, high=1.0), whole(seed, "seed", low=0, high=1_000_000))
    stands = [posed(work, obj, work.editable(obj)) for obj in cloths]
    every = np.concatenate([places for places, _carries in stands])
    if not len(every):
        raise ValueError("on: there is nothing of it")
    base, ahead, side, toward, size = _axis(work, every, axis, depth)
    long = (every - base) @ ahead
    low, high = float(long.min()), float(long.max())
    if high - low < 2.0 * size:
        raise ValueError("axis: the cloth has no length along it; draw it from where the cloth is held to its end")
    far = float(np.linalg.norm(every - base - long[:, None] * ahead, axis=1).max())
    deepest = 0.18 * far if fold is None else size * number(fold, "fold", low=0.0, high=1e4)

    def inward(places: Floats) -> tuple[Floats, Floats]:
        """How each place goes in, and at which part of the round it is, 0 to 1."""
        off = places - base
        along = off @ ahead
        out = off - along[:, None] * ahead
        reach = np.linalg.norm(out, axis=1)
        turn = np.mod(np.arctan2(out @ toward, out @ side), 2.0 * math.pi)
        wave = np.interp(turn, turns, waves, period=2.0 * math.pi)
        late = begins[np.searchsorted(turns, turn, side="right") - 1]
        ramp = np.power(np.clip(((along - low) / (high - low) - late) / (1.0 - late), 0.0, 1.0), 0.8)
        return -(np.minimum(deepest * ramp, 0.9 * reach) * wave / np.maximum(reach, 1e-12))[:, None] * out, turn / (2.0 * math.pi)

    along_too: list[str] = []
    most, folds, coarse = 0.0, 0.0, False
    for obj, (places, carries) in zip(cloths, stands, strict=True):
        mesh = cast(bpy.types.Mesh, obj.data)
        sheet = Surface.of(mesh, places)
        if not len(sheet.triangles):
            raise ValueError(f"on: {obj.name!r} has no faces")
        steps, share = inward(places)
        held = (places - base) @ ahead < low + _EDGE * (high - low)
        riders = [entry for entry in _sewn_on(work, sheet, held, None if named is None else {entry.session_uid for entry in named})
                  if entry[0] not in cloths]
        for other, there, moves in riders:
            _ = work.editable(other)
            _ = offset(work, other, unposed(_taken_along(there, sheet, places + steps) - there, moves))
            along_too.append(other.name)
        _ = offset(work, obj, unposed(steps, carries))
        most = max(most, float(np.linalg.norm(steps, axis=1).max()) / size)
        folds = max(folds, many * len(np.unique(np.floor(share * _PARTS))) / _PARTS)
        ends = share[sheet.triangles[:, (0, 1, 2, 0)]]
        wide = np.abs(np.diff(ends, axis=1))
        coarse |= bool(np.median(np.minimum(wide, 1.0 - wide).max(axis=1)) * many > _WIDE)
    if coarse:
        work.note("its faces are too wide to show so many folds: `detail` it with SUBDIVIDE first, or take fewer pleats")
    return {"on": [obj.name for obj in cloths], "with": along_too, "folds": round(folds, 1), "moved_px": round(most, 1)}


def _axis(work: Work, every: Floats, axis: object, depth: object) -> tuple[Floats, Floats, Floats, Floats, float]:
    """Where the axis begins, its way, the two ways across it, the second toward the viewer, and how large a pixel is there."""
    spots, off = work.view.project(every)
    if axis is None:
        middle = 0.5 * float(spots[:, 0].min() + spots[:, 0].max())
        ends = np.array([[middle, spots[:, 1].min()], [middle, spots[:, 1].max()]])
    else:
        ends = path_arg(axis, "axis", least=2)[:2]
    if np.allclose(ends[0], ends[1]):
        raise ValueError("axis: its two pixels are the same")
    way = (ends[1] - ends[0]) / np.linalg.norm(ends[1] - ends[0])
    slope = 0.0
    if depth is None:  # round the middle of what it is
        far = 0.5 * float(off.min() + off.max())
    else:
        marks = np.linspace(0.0, float(np.linalg.norm(ends[1] - ends[0])), 9)
        leans = _leaning(work, ends[0] + marks[:, None] * way, marks, depth) if isinstance(depth, str) else None
        far, slope = (depth_of(work, ends, depth), 0.0) if leans is None else leans
    size = work.view.pixel_size(far)
    base = work.on_plane(ends[:1], far)[0]
    ahead = work.step(way, far)[0]
    ahead = ahead / np.linalg.norm(ahead)
    toward = -np.asarray(work.view.direction, dtype=np.float64)
    side: Floats = np.cross(ahead, toward).astype(np.float64)
    if slope:
        ahead = ahead - min(max(slope / size, -1.5), 1.5) * toward
    ahead = ahead / np.linalg.norm(ahead)
    side = side / np.linalg.norm(side)
    return base, ahead, side, np.cross(side, ahead).astype(np.float64), size
