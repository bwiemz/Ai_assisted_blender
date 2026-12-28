# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
The step of ``agent.hand.do`` that gives a bent elbow or knee its bone.

Skin that is tied to two bones bends as a hose does: in one wide curve, as thick at the bend as beside it. A limb runs nearly
straight up to the joint on both sides; there its outer edges meet in a point, the inner ones in a crease, and just above it it
is narrow. Where the two halves of the limb run is measured beside the bend, on what lies closest round it: that carries both
edges on to where they meet, and all that lies on the limb goes there together, so that a sleeve stays on its arm.
"""

from __future__ import annotations

__all__ = ("joint",)

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, cast, final

import bpy
import numpy as np
import numpy.typing as npt

from .._numbers import number, shown
from ..schema import suggest
from ._eyes import things, visible
from ._form import _subdivided, offset  # pyright: ignore[reportPrivateUsage]
from ._pose import (
    _below,  # pyright: ignore[reportPrivateUsage]
    _Figure,  # pyright: ignore[reportPrivateUsage]
    _figure,  # pyright: ignore[reportPrivateUsage]
    _weights_of,  # pyright: ignore[reportPrivateUsage]
    posed,
    unposed,
)
from ._work import Missed, Work, point_arg

Floats = npt.NDArray[np.float64]
Ints = npt.NDArray[np.int64]
Bools = npt.NDArray[np.bool_]

_STRAIGHT = 158.0  # degrees: a limb that bends less than this has no corner to show
_TIGHT = 1.6  # times as wide as the closest thing round the limb: what is wider hangs, and does not bend with it
_BESIDE = (2.0, 4.4)  # half widths from the joint between which a limb is as straight as it gets
_FADES = (2.6, 4.2)  # and where the change runs out
_COARSE = 0.3  # of the limb's half width: with longer edges than that a mesh cannot show a corner
_MOST = 1.2  # of the limb's half width: a point comes no further out than that, however sharp the bend


def joint(work: Work, *, at: object, on: object = None, point: float = 0.7, crease: float = 0.8, slim: float = 0.12) -> dict[str, Any]:
    """Give the bent elbow or knee ``at`` a pixel, or of that name, a ``point`` outside and a ``crease`` inside."""
    out, inside, thin = (number(value, name, low=0.0, high=high) for value, name, high in ((point, "point", 1.0), (crease, "crease", 1.0), (slim, "slim", 0.4)))
    named = None if on is None and work.on is None else things(on if on is not None else work.on, "on")
    spot = None if isinstance(at, str) else point_arg(at, "at")
    figure = _Figure(_figure(work, None if named is None else named[0].name, spot))
    part, bones = _meant(work, figure, at, spot)
    here = figure.obj.matrix_world
    ends = [np.array((here @ figure.at(name))[:], dtype=np.float64) for name in bones]
    ways = [ends[0] - ends[1], ends[2] - ends[1]]
    long = [float(np.linalg.norm(way)) for way in ways]
    ways = [way / length for way, length in zip(ways, long, strict=True)]
    bend = math.degrees(math.acos(float(np.clip(ways[0] @ ways[1], -1.0, 1.0))))
    if bend > _STRAIGHT:
        raise ValueError(f"at: the {part.split('_')[0]} is straight ({180.0 - bend:.0f} degrees bent): bend it with 'pose' first")
    if named is None:
        found = [obj for obj in visible() if obj.type == 'MESH' and obj.find_armature() == figure.obj]
    else:
        found = named
        for obj in found:
            if obj.type != 'MESH' or obj.find_armature() != figure.obj:
                raise ValueError(f"on: {obj.name!r} is not a mesh tied to {figure.obj.name!r}, so it does not bend with the {part.split('_')[0]}; tie it with 'pose' and 'wear'")
    limbs = [limb for obj in found if (limb := _limb_of(work, figure, obj, bones, ends[1], ways, long)) is not None]
    if not any(limb.whole for limb in limbs):
        raise Missed(f"nothing {'of ' + ', '.join(obj.name for obj in found) if named else 'that shows'} goes round the {part} from one side to the other")
    wide = min(limb.wide for limb in limbs if limb.whole)
    if named is None:
        limbs = [limb for limb in limbs if limb.wide <= _TIGHT * wide]
    for k, limb in enumerate(limbs):
        if limb.edge > _COARSE * wide:
            if cast(bpy.types.Mesh, limb.obj.data).shape_keys is not None:
                work.note(f"{limb.obj.name!r} is too coarse at the {part} to show a corner: 'detail' it first, SUBDIVIDE, which keeps its shape keys")
                continue
            _ = work.editable(limb.obj)
            _subdivided(work, limb.obj, 2 if limb.edge > 2.0 * _COARSE * wide else 1)
            finer = _limb_of(work, figure, limb.obj, bones, ends[1], ways, long)
            limbs[k] = limb if finer is None else finer
    corner = _Corner(np.concatenate([limb.samples for limb in limbs if limb.whole and limb.wide <= _TIGHT * wide]), ends[1], ways, long, wide)
    most, size = 0.0, work.view.pixel_size(max(float(work.view.project(ends[1][None])[1][0]), 1e-3))
    for limb in limbs:
        _ = work.editable(limb.obj)
        steps = corner.steps(limb.places, out, inside, thin) * limb.share[:, None]
        steps = _soft(steps, limb.links, min(max(math.ceil(2.0 * (0.22 * wide / max(limb.edge, 1e-6)) ** 2), 3), 60))
        most = max(most, float(np.linalg.norm(steps, axis=1).max(initial=0.0)) / size)
        _ = offset(work, limb.obj, unposed(steps, limb.carries))
    work.marks.append(work.view.project(np.array(ends))[0])
    return {"joint": part, "bent": round(180.0 - bend), "on": [limb.obj.name for limb in limbs], "moved_px": round(most, 1)}


def _meant(work: Work, figure: _Figure, at: object, spot: Floats | None) -> tuple[str, tuple[str, str, str]]:
    """Which joint is meant, and the three bones it is told by."""
    known = {**{f"elbow_{side}": (arm.upper, arm.fore, arm.hand) for side, arm in figure.rig.arms.items()},
             **{f"knee_{side}": (leg.thigh, leg.calf, leg.foot) for side, leg in figure.rig.legs.items()}}
    if not known:
        raise ValueError(f"on: {figure.obj.name!r} has no arms and legs")
    if spot is None:
        name = str(at).lower()
        if name not in known:
            raise ValueError(f"at must be a pixel on an elbow or a knee, or one of {', '.join(known)}, not {shown(at)}{suggest(name, known)}")
        return name, known[name]
    here = figure.obj.matrix_world
    pixels = np.array([work.view.project(np.array([(here @ figure.at(bone))[:] for bone in bones]))[0] for bones in known.values()])
    off = np.nan_to_num(np.linalg.norm(pixels[:, 1] - spot, axis=1), nan=1e9)
    nearest = int(off.argmin())
    if off[nearest] > 0.5 * float(np.linalg.norm(pixels[nearest, 0] - pixels[nearest, 1]) + 20.0):
        told = ", ".join(f"{name} [{x:.0f}, {y:.0f}]" for name, (x, y) in zip(known, pixels[:, 1], strict=True))
        raise ValueError(f"at: no elbow or knee is near [{spot[0]:g}, {spot[1]:g}]; they are at {told}")
    name = list(known)[nearest]
    return name, known[name]


@dataclass(frozen=True, eq=False)
class _Limb:
    """What of a thing lies round a joint."""

    obj: bpy.types.Object
    places: Floats
    carries: Floats | None
    links: Ints
    #: How far each vertex goes with the limb and not with the trunk, 0 to 1.
    share: Floats
    #: Points all over its faces there, half its width and how long its edges are.
    samples: Floats
    wide: float
    edge: float
    #: Whether it lies on both sides of the joint; a glove that ends below it does not, and still has to go along.
    whole: bool


def _limb_of(work: Work, figure: _Figure, obj: bpy.types.Object, bones: Sequence[str], middle: Floats, ways: Sequence[Floats], long: Sequence[float]) -> _Limb | None:
    mesh = cast(bpy.types.Mesh, obj.data)
    if not len(mesh.polygons):
        return None
    places, carries = posed(work, obj, mesh)
    names = [bone.name for bone in cast(bpy.types.Armature, figure.obj.data).bones if bone.use_deform]
    share = _weights_of(obj, names)[:, _below(figure.obj, bones[0], names)].sum(axis=1)
    off = places - middle
    along = np.stack([off @ way for way in ways])
    reach = 0.75 * np.array(long)
    near = (share > 0.5) & (along[0] < reach[0]) & (along[1] < reach[1]) & (np.linalg.norm(off, axis=1) < max(long))
    mesh.calc_loop_triangles()
    corners = np.empty(3 * len(mesh.loop_triangles), dtype=np.int32)
    mesh.loop_triangles.foreach_get("vertices", cast(Any, corners))
    corners = corners.reshape(-1, 3)[near[corners.reshape(-1, 3)].all(axis=1)]
    if len(corners) < 12:
        return None
    spots = places[corners]
    parts = np.array([(i, j, 4 - i - j) for i in range(5) for j in range(5 - i)]) / 4.0
    samples = np.einsum("pk,nkd->npd", parts, spots).reshape(-1, 3)
    # Half as wide as it is, square to each half and beside the joint.
    span = min(long)
    halves: list[float] = []
    along = np.stack([(samples - middle) @ way for way in ways])
    for way, t, other in zip(ways, along, along[::-1], strict=True):
        own = samples[(t > other) & (t > 0.25 * span) & (t < 0.55 * span)]
        if len(own) < 12:
            continue
        normal = np.cross(ways[0], ways[1])
        side = np.cross(normal / np.linalg.norm(normal), way)
        halves.append(0.5 * float(np.ptp(own @ side)))
    if not halves:
        return None
    ends = np.empty(2 * len(mesh.edges), dtype=np.int32)
    mesh.edges.foreach_get("vertices", cast(Any, ends))
    links = ends.reshape(-1, 2).astype(np.int64)
    wide = sum(halves) / len(halves)
    bent = near & (np.linalg.norm(off, axis=1) < 2.0 * wide)
    here = links[bent[links].all(axis=1)]
    edge = float(np.quantile(np.linalg.norm(places[here[:, 0]] - places[here[:, 1]], axis=1), 0.8)) if len(here) else 2.0 * wide
    return _Limb(obj, places, carries, links, np.clip((share - 0.5) / 0.4, 0.0, 1.0), samples, wide, edge, len(halves) == 2)


@final
class _Corner:
    """The corner that the two halves of a limb make, seen along the joint's axis: the edges it has, as heights over the line across the
    bend, and the ones it would have if both halves ran on straight. Bent as a hose it cuts that corner, outside and inside: all of
    it has to go outwards, to a point on the one side and into a crease on the other."""

    def __init__(self, samples: Floats, middle: Floats, ways: Sequence[Floats], long: Sequence[float], wide: float) -> None:
        self.normal = _unit(np.cross(ways[0], ways[1]))
        self.out = _unit(-(ways[0] + ways[1]))
        self.over = _unit(ways[0] - ways[1])
        self.middle, self.ways, self.wide = middle, ways, wide
        self.sides = [_unit(self.out - (self.out @ way) * way) for way in ways]
        off = samples - middle
        t = [off @ way for way in ways]
        #: Each half's outer and inner edge beside the joint, as lines: (height at the middle, slope), and its own middle line.
        self.edges: list[tuple[tuple[float, float], tuple[float, float]]] = []
        self.lines: list[tuple[tuple[float, float], tuple[float, float]]] = []
        for k, (way, side) in enumerate(zip(ways, self.sides, strict=True)):
            p, q, own = off @ side, off @ self.normal, t[k] > t[1 - k]
            rows: list[tuple[float, float, float, float]] = []
            for at in np.linspace(_BESIDE[0] * wide, min(_BESIDE[1] * wide, 0.72 * long[k]), 9).tolist():
                band = own & (np.abs(t[k] - at) < 0.3 * wide)
                if int(band.sum()) >= 6:
                    rows.append((at, float(p[band].max()), float(p[band].min()), 0.5 * float(q[band].max() + q[band].min())))
            if len(rows) < 3:
                raise ValueError("on: too little of the limb is covered on both sides of the joint to tell where it runs")
            known = np.array(rows)
            outer, inner, deep = (_line(known[:, 0], known[:, column]) for column in (1, 2, 3))
            self.edges.append((self._seen(way, side, outer), self._seen(way, side, inner)))
            self.lines.append(((0.5 * (outer[0] + inner[0]), 0.5 * (outer[1] + inner[1])), deep))
        near = np.maximum(*t) < 1.15 * _FADES[1] * wide
        across, height = off[near] @ self.over, off[near] @ self.out
        self.grid = np.linspace(-1.0, 1.0, 97) * _FADES[1] * wide
        self.outer, self.inner = _hull(across, height, self.grid), -_hull(across, -height, self.grid)

    def _seen(self, way: Floats, side: Floats, line: tuple[float, float]) -> tuple[float, float]:
        """An edge along a half as a height over the line across the bend."""
        start, along = side * line[0], way + side * line[1]
        slope = float(along @ self.out) / float(along @ self.over)
        return float(start @ self.out) - slope * float(start @ self.over), slope

    def _meeting(self, which: int, round_: float) -> Floats:
        """Where the two outer (0) or inner (1) edges run if they go on straight to each other, the corner as round as that."""
        one, other = (edges[which][0] + edges[which][1] * self.grid for edges in self.edges)
        return 0.5 * (one + other) - np.sqrt(0.25 * (one - other) ** 2 + round_ ** 2)

    def steps(self, places: Floats, point: float, crease: float, slim: float) -> Floats:
        """How far each place goes, in the world."""
        off = places - self.middle
        across, height, deep = off @ self.over, off @ self.out, off @ self.normal
        t = np.stack([off @ way for way in self.ways])
        half = t.argmax(axis=0)
        along = t[half, np.arange(len(places))]
        fades = 1.0 - _step((along / self.wide - _FADES[0]) / (_FADES[1] - _FADES[0]))
        thick = np.maximum(self.outer - self.inner, 0.2 * self.wide)
        pushed = point * _within(self._meeting(0, 0.1 * self.wide) - self.outer, _MOST * self.wide)
        drawn = crease * _within(self._meeting(1, 0.08 * self.wide) - self.inner, 0.45 * float(thick.min()) + float(pushed.max()))
        up = np.clip((height - np.interp(across, self.grid, self.inner)) / np.interp(across, self.grid, thick), 0.0, 1.0)
        by = np.interp(across, self.grid, drawn) * (1.0 - up) + np.interp(across, self.grid, pushed) * up
        out = (by * fades)[:, None] * self.out
        # Just above the joint a limb is narrow, and a little fuller below it. The bone at the corner is narrow too.
        waist = np.where(half == 0, -slim * _bump(along / self.wide, 1.9, 0.8), 0.3 * slim * _bump(along / self.wide, 2.3, 0.8))
        lines = np.array(self.lines)[half]
        sides = np.stack(self.sides)[half]
        middle = lines[:, :, 0] + lines[:, :, 1] * np.maximum(along, 0.0)[:, None]
        out += (waist * ((off * sides).sum(axis=1) - middle[:, 0]))[:, None] * sides
        thin = 0.35 * point * up ** 2 * np.interp(across, self.grid, pushed / self.wide)
        return out + ((waist - np.minimum(thin, 0.3) * fades) * (deep - middle[:, 1]))[:, None] * self.normal


def _unit(way: Floats) -> Floats:
    return way / np.linalg.norm(way)


def _within(values: Floats, most: float) -> Floats:
    """What is above 0 of a rise, all of it lower if it is higher than that: cut off, a point would be flat."""
    return np.maximum(values, 0.0) * min(1.0, most / max(float(values.max()), 1e-9))


def _bump(x: Floats, at: float, wide: float) -> Floats:
    return np.exp(-(((x - at) / wide) ** 2))


def _line(at: Floats, values: Floats) -> tuple[float, float]:
    """A straight line through what was measured: its height at 0, and its slope, which is never steep."""
    slope = float(np.clip(np.polyfit(at, values, 1)[0], -0.22, 0.22))
    return float(np.median(values - slope * at)), slope


def _step(x: Floats) -> Floats:
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def _hull(at: Floats, values: Floats, grid: Floats) -> Floats:
    """The greatest of some values along a line, evened out a little."""
    slot = np.round((at - grid[0]) / float(grid[1] - grid[0])).astype(np.int64)
    good = (slot >= 0) & (slot < len(grid))
    best = np.full(len(grid), -np.inf)
    np.maximum.at(best, slot[good], values[good])
    known = np.isfinite(best)
    best = np.interp(grid, grid[known], best[known])
    wave = np.exp(-0.5 * (np.arange(-4, 5) / 1.6) ** 2)
    ends = np.concatenate([2.0 * best[0] - best[4:0:-1], best, 2.0 * best[-1] - best[-2:-6:-1]])
    return np.asarray(np.convolve(ends, wave / wave.sum(), mode="valid"), dtype=np.float64)


def _soft(steps: Floats, links: Ints, rounds: int) -> Floats:
    """The steps evened out from each vertex to those beside it."""
    count = np.bincount(links.ravel(), minlength=len(steps)).astype(np.float64)
    for _round in range(rounds):
        total = np.zeros_like(steps)
        for axis in range(3):
            total[:, axis] = np.bincount(links[:, 0], steps[links[:, 1], axis], len(steps)) + np.bincount(links[:, 1], steps[links[:, 0], axis], len(steps))
        steps = np.where(count[:, None] > 0, 0.5 * steps + 0.5 * total / np.maximum(count, 1.0)[:, None], steps)
    return steps
