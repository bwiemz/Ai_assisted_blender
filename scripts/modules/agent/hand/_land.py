# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""The step of ``agent.hand.do`` that shapes a ground as on a map: a lake's bed, a river's, a plateau, a levelled place."""

from __future__ import annotations

__all__ = ("land",)

from typing import Any

import bpy
import numpy as np
import numpy.typing as npt

from .._numbers import number, whole
from .._strokes import inside
from ._form import offset
from ._paint import noise_at
from ._work import GRAIN, Work, off_line, path_arg, point_arg, resampled, smoothed

Floats = npt.NDArray[np.float64]


def land(work: Work, *, area: object = None, path: object = None, width: object = 60, by: float | None = None, to: object = None,
         soft: float = 40, rough: float = 0.0, smooth: bool = True, gravel: float | None = None, on: str | None = None, seed: int = 0) -> dict[str, Any]:
    """Raise or lower a ground by metres, or level it, in an area or along a line; or say how rough it is close by."""
    if gravel is not None and by is None and to is None and area is None and path is None:
        if on is None and work.on is None:
            raise ValueError("on: name the ground that has 'gravel'")
        return {"on": _strewn(work, work.named(on if on is not None else work.on), gravel).name, "gravel": gravel}
    if (area is None) == (path is None):
        raise ValueError("land needs either an 'area' (an outline) or a 'path' (a line, with 'width')")
    if (by is None) == (to is None):
        raise ValueError("land needs either 'by' (metres up, or down below 0) or 'to' (a pixel whose height all of it gets)")
    drawn = path_arg(area, "area", least=3) if area is not None else path_arg(path, "path", least=2)
    obj = work.target(drawn, on)
    mesh = work.editable(obj)
    world = work.world(obj, mesh)
    spots, depths = work.view.project(world)
    seen = np.isfinite(spots).all(axis=1) & (depths > 0.0)
    edge = number(soft, "soft", low=0.0, high=1e4)
    much = np.zeros(len(world))
    if area is not None:
        outline = smoothed(drawn, closed=True) if smooth and len(drawn) > 4 else drawn
        line = np.concatenate([outline, outline[:1]])
        near = np.flatnonzero(seen & (spots >= outline.min(axis=0)).all(axis=1) & (spots <= outline.max(axis=0)).all(axis=1))
        near = near[inside(spots[near], outline)]
        away, _at = off_line(spots[near], line)
        much[near] = 1.0 if edge <= 0.0 else np.clip(away / edge, 0.0, 1.0)
    else:
        line, along = resampled(smoothed(drawn) if smooth else drawn, 4.0)
        given = [number(value, "width", low=1.0, high=1e5) for value in width] if isinstance(width, (list, tuple)) else [number(width, "width", low=1.0, high=1e5)]
        half = 0.5 * np.interp(along, np.linspace(0.0, 1.0, len(given)), given)
        reach = float(half.max()) + edge
        near = np.flatnonzero(seen & (spots >= line.min(axis=0) - reach).all(axis=1) & (spots <= line.max(axis=0) + reach).all(axis=1))
        away, at = off_line(spots[near], line)
        room = np.interp(at, np.arange(len(line)), half)
        much[near] = np.where(away <= room, 1.0, 0.0) if edge <= 0.0 else np.clip((room + 0.5 * edge - away) / edge, 0.0, 1.0)
    much = much * much * (3.0 - 2.0 * much)
    if not much.any():
        raise ValueError(f"{'area' if area is not None else 'path'}: no vertex of {obj.name!r} is there; make its mesh finer, or draw it larger")
    if to is not None:
        place, _normal = work.places(point_arg(to, "to")[None], obj)
        if not np.isfinite(place).all():
            raise ValueError(f"to: {obj.name!r} does not show there")
        rise = float(place[0, 2]) - world[:, 2]
    else:
        assert by is not None
        rise = np.full(len(world), number(by, "by", low=-1e5, high=1e5))
    broken = number(rough, "rough", low=0.0, high=1.0)
    if broken > 0.0:
        chosen = much > 0.0
        span = float(np.ptp(world[chosen, :2], axis=0).max())
        flat = np.column_stack([world[:, :2], np.zeros(len(world))])
        lumps = sum(0.5 ** k * (noise_at(flat / max(0.2 * span / 2.1 ** k, 1e-6), whole(seed, "seed", low=0, high=10**6) + 5 * k) - 0.5) for k in range(3))
        size = abs(float(number(by, "by"))) if by is not None else 0.03 * span
        rise = rise + broken * 1.2 * size * np.asarray(lumps)
    step = np.zeros(world.shape)
    step[:, 2] = rise * much
    moved = offset(work, obj, step)
    if gravel is not None:
        _ = _strewn(work, obj, gravel)
    work.marks.append(line)
    after = world[:, 2] + step[:, 2]
    chosen = much > 0.5
    return {"on": obj.name, "vertices": moved, "height": [round(float(after[chosen].min()), 3), round(float(after[chosen].max()), 3)] if chosen.any() else None}


def _strewn(work: Work, obj: bpy.types.Object, gravel: float) -> bpy.types.Object:
    """Say how rough a ground is where one stands close to it."""
    much = number(gravel, "gravel", low=0.0, high=1.0)
    work.write(obj, GRAIN, much or None)
    work.touch(obj, moved=False)
    return obj
