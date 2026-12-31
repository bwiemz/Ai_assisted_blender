# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
The step of ``agent.hand.do`` that lets a river run through a ground.

Made of single steps a river is five or six of them in the right order: level its way, or a rise in it dams the water; carve a bed
that falls in steps, or it is a ribbon of one colour; fill it from a pixel of its shore; let it flow; lay its banks. Here it is one,
and it is worked out in metres on the ground, so that a river which goes off into the distance grows narrow by itself.
"""

from __future__ import annotations

__all__ = ("river",)

import math
from typing import Any, cast

import bmesh
import bpy
import numpy as np

from .._numbers import number, shown, whole
from ._bank import bank as laid
from ._form import offset
from ._growing import Floats
from ._make import per_point
from ._noise import noise_at
from ._water import on_level, poured
from ._work import Work, off_line, path_arg, resampled, smoothed

_FINE = 7.0  # squares of the ground across the river, at least
_MOST = 600_000  # faces the ground may get by it
#: Across it, from its middle (0) to its shore (1): how deep it is there. A channel, a shelf on both its sides, and a flat edge.
_BED = ((0.0, 0.3, 0.44, 0.7, 0.82, 1.0), (1.0, 0.94, 0.55, 0.42, 0.16, 0.0))


def river(work: Work, *, path: object, width: object = 8.0, deep: float = 1.6, cut: float = 0.6, slope: float = 0.35, colour: object = "#7fa3a0", below: object = "#2f5468",
          clear: float | None = None, mirror: float = 1.15, sheen: float = 0.6, ripples: float = 0.3, bank: bool = True, grass: float = 0.6, on: str | None = None, name: str = "River",
          seed: int = 0) -> dict[str, Any]:
    """Let a river run along a line: its bed, its water and its banks."""
    drawn = path_arg(path, "path", least=2)[:, :2]
    wide = 0.5 * per_point(width, "width", len(drawn), 8.0, low=0.05, high=1e4)
    depth, down, grade = number(deep, "deep", low=0.01, high=1e3), number(cut, "cut", low=0.0, high=1e3), number(slope, "slope", low=0.02, high=5.0)
    chance = whole(seed, "seed", low=0, high=10**6)
    if not isinstance(cast(object, name), str) or not name:
        raise TypeError(f"name must be a name, not {shown(name)}")
    ground = work.target(drawn, on)
    line, half = _course(work, ground, drawn, wide, chance)
    mesh = work.editable(ground)
    cell = _finer(work, ground, mesh, line, half)

    world = work.world(ground, mesh)
    near = np.flatnonzero(((world[:, :2] >= line.min(axis=0) - 12.0 * half.max()) & (world[:, :2] <= line.max(axis=0) + 12.0 * half.max())).all(axis=1))
    away, at = off_line(world[near, :2], line)
    room = np.interp(at, np.arange(len(line)), half)
    share = away / room
    beside = (share > 1.0) & (share < 1.6)
    if not beside.any():
        raise ValueError(f"path: the squares of {ground.name!r} are {cell:.3g} m wide, too wide for a river of {2.0 * half.mean():.3g} m; make it wider, or the ground's mesh finer")
    # It is as high all along: a little under the lowest of its shores.
    level = float(np.quantile(world[near[beside], 2], 0.12)) - down
    height = world[near, 2]
    uneven = 0.75 + 0.5 * noise_at(np.column_stack([world[near, :2] / (3.0 * half.mean()), np.zeros(len(near))]), chance + 1)
    bed = level - depth * np.interp(share, *_BED) * uneven
    # Beside it the land comes down to it, and nowhere is lower than its water, or that would run off.
    dry = np.maximum(away - room, 0.0)
    rises = level + 0.12 * down + grade * dry * (0.7 + 0.6 * uneven) + 0.02 * dry ** 2 / np.maximum(room, 1e-6)
    lowest = level + np.minimum(0.35 * down + 0.05, 0.4 * dry)
    shaped = np.where(share <= 1.0, np.minimum(bed, level - 0.02), np.where(share < 4.0, np.maximum(np.minimum(height, rises), lowest), np.minimum(height, rises)))
    steps = np.zeros(world.shape)
    steps[near, 2] = np.where(share < 11.0, shaped - height, 0.0)
    _ = offset(work, ground, steps)
    bpy.context.view_layer.update()

    way = np.column_stack([line, np.full(len(line), level)])
    told = poured(work, at=None, rise=0.0, colour=colour, deep=below, foam="#f4f1ea", clear=clear if clear is not None else 0.55 * depth, shore=0.07 * float(half.mean()), on=ground.name, name=name, texture=None,
                  mirror=mirror, sheen=sheen, ripples=ripples, surf=0.12, flow=None, rapids=None, seed=chance, along=way)
    out: dict[str, Any] = {"made": told["made"], "on": ground.name, "level": told["level"], "deepest": told["deepest"], "metres": round(float(np.linalg.norm(np.diff(line, axis=0), axis=1).sum()), 1)}
    spots, depths = work.view.project(way)
    shows = (depths > 0.0) & (spots >= 0.0).all(axis=1) & (spots < (work.view.width, work.view.height)).all(axis=1)
    if shows.any():
        some = spots[shows][:: max(1, int(shows.sum()) // 8)]
        out["middle"] = np.round(some).astype(int).tolist()  # pixels on its water: for boulders, or what crosses it
    if bank:
        try:
            made = laid(work, water=told["made"], on=ground.name, width=min(0.55 * float(half.mean()), 3.5), grass=grass, name=f"{name} bank", seed=chance)
            out["bank"] = made["made"]
            if "grass" in made:
                out["grass"] = made["grass"]
        except ValueError as ex:
            work.note(f"no bank was laid: {ex}")
    return out


def _course(work: Work, ground: bpy.types.Object, drawn: Floats, wide: Floats, seed: int) -> tuple[Floats, Floats]:
    """The river's middle on the map, evenly, and half its width there. What is drawn past the picture's edge goes on as high as what shows."""
    places, _normals = work.places(drawn, ground, snap=False)
    good = np.isfinite(places).all(axis=1)
    if good.sum() < 2:
        raise ValueError(f"path: draw it on {ground.name!r}, from where the river comes to where it goes; {int(good.sum())} of its {len(drawn)} points lie on it")
    if not good.all():
        level = float(np.median(places[good, 2]))
        places[~good] = on_level(work.view, drawn[~good], level)
        ahead = np.isfinite(places).all(axis=1)
        places, wide = places[ahead], wide[ahead]
    flat = places[:, :2]
    long = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(flat, axis=0), axis=1))))
    soft = smoothed(flat)
    line, along = resampled(soft, max(0.35 * float(wide.min()), long[-1] / 400.0))
    half = np.interp(along, long / max(float(long[-1]), 1e-9), wide)
    # It swells and narrows, as rivers do; none is as wide all along.
    half = half * (0.86 + 0.34 * noise_at(np.column_stack([along * long[-1] / (7.0 * wide.mean()), np.zeros((len(along), 2))]), seed + 3))
    return line, half


def _finer(work: Work, ground: bpy.types.Object, mesh: bpy.types.Mesh, line: Floats, half: Floats) -> float:
    """Part the ground's squares along the river until enough of them lie across it; how many metres wide they are then."""
    cell = math.inf
    for _round in range(3):
        world = work.world(ground, mesh)
        ends = np.empty(2 * len(mesh.edges), dtype=np.int32)
        mesh.edges.foreach_get("vertices", cast(Any, ends))
        ends = ends.reshape(-1, 2)
        middles = 0.5 * (world[ends[:, 0], :2] + world[ends[:, 1], :2])
        long = np.linalg.norm(world[ends[:, 0]] - world[ends[:, 1]], axis=1)
        around = np.flatnonzero(((middles >= line.min(axis=0) - 3.0 * half.max()) & (middles <= line.max(axis=0) + 3.0 * half.max())).all(axis=1))
        away, at = off_line(middles[around], line)
        room = np.interp(at, np.arange(len(line)), half)
        beside = away < 2.2 * room + long[around]
        if not beside.any():
            return cell
        cell = float(np.median(long[around][beside]))
        coarse = around[beside & (long[around] > 2.0 * room / _FINE)]
        if not len(coarse) or len(mesh.polygons) + 2 * len(coarse) > _MOST:
            return cell
        graph = bmesh.new()
        try:
            graph.from_mesh(mesh)
            graph.edges.ensure_lookup_table()
            _ = bmesh.ops.subdivide_edges(graph, edges=[graph.edges[k] for k in coarse.tolist()], cuts=1, use_grid_fill=True)
            _ = bmesh.ops.triangulate(graph, faces=[face for face in graph.faces if len(face.verts) > 4])
            graph.to_mesh(mesh)
        finally:
            graph.free()
        work.touch(ground)
        cell *= 0.5
    return cell
