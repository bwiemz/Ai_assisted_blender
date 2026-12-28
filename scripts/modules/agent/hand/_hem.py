# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
The open edge of a cloth. Paint along it: a border on a hem, a facing, the fine line inside it, as wide everywhere as
measured on the cloth, on its folds too, where one drawn from any one side is drawn out or cut short. And drawing it even:
a tailor lays the edge of a coat flat, and its pleats run out before they get there.
"""

from __future__ import annotations

__all__ = ("Hem", "evened", "hem_of")

from dataclasses import dataclass
from typing import cast

import bpy
import numpy as np
import numpy.typing as npt

from .._links import shortest
from .._nearest import Surface
from ._form import offset
from ._pose import posed, unposed
from ._trim import nearest_rim
from ._work import Work

Floats = npt.NDArray[np.float64]
Bools = npt.NDArray[np.bool_]
Ints = npt.NDArray[np.int64]

_TURNS = 500  # to find how a strip of cloth lies between its edge and the rest
_ROUND = 1.1  # how much longer the way from vertex to vertex may be than the way straight over a flat cloth


@dataclass(eq=False)
class Hem:
    """An open edge, and from how far off it to how far the cloth is painted, in metres."""

    edge: Surface
    cloth: Surface
    #: How far each vertex of the cloth is from the edge, along the cloth.
    along: Floats
    begin: float
    end: float
    soft: float

    def at(self, places: Floats) -> Floats:
        """How strongly places on the cloth are painted."""
        away = self.edge.nearest(places, reach=self.end + self.soft).distance
        near = np.flatnonzero(np.isfinite(away))
        if len(near):  # over a fold it is farther than straight through the air
            hit = self.cloth.nearest(places[near])
            corners = self.cloth.triangles[hit.triangle]
            a, b, c = np.moveaxis(self.cloth.positions[corners], 1, 0)
            square = np.cross(b - a, c - a)
            whole = np.maximum(np.einsum("nk,nk->n", square, square), 1e-30)
            second = np.einsum("nk,nk->n", np.cross(hit.location - a, c - a), square) / whole
            third = np.einsum("nk,nk->n", np.cross(b - a, hit.location - a), square) / whole
            shares = np.column_stack([1.0 - second - third, second, third])
            away[near] = np.maximum(away[near], np.einsum("nk,nk->n", shares, self.along[corners]) / _ROUND)
        out = np.clip((self.end - away) / self.soft + 0.5, 0.0, 1.0)
        return out if self.begin <= 0.0 else out * np.clip((away - self.begin) / self.soft + 0.5, 0.0, 1.0)

    def reaches(self, corners: Floats) -> Bools:
        """Which triangles (n x 3 corners) it may lie on."""
        middle = corners.mean(axis=1)
        size = np.linalg.norm(corners - middle[:, None], axis=2).max(axis=1)
        return self.edge.nearest(middle).distance <= self.end + self.soft + size


def hem_of(work: Work, obj: bpy.types.Object, points: Floats, wide: float, inset: float, hard: float) -> tuple[Hem, Floats]:
    """The open edge of a cloth nearest to one pixel, or the stretch of it that a line runs beside, to be painted ``wide``
    pixels into the cloth from ``inset`` on; and where that edge is in the picture."""
    mesh = cast(bpy.types.Mesh, obj.data)
    places = posed(work, obj, mesh)[0]
    line = nearest_rim(work, obj, points, places)
    pixels, depths = work.view.project(line.places)
    pixel = work.view.pixel_size(float(np.nanmedian(depths)))
    ends = np.arange(len(line.places))
    pairs = np.column_stack([ends[:-1], ends[1:]])
    if line.closed:
        pairs = np.concatenate([pairs, [[ends[-1], ends[0]]]])
    cloth = Surface.of(mesh, places)
    links = _links(cloth.triangles, len(places))
    along, _parents = shortest(len(places), links, np.linalg.norm(places[links[:, 0]] - places[links[:, 1]], axis=1), line.verts)
    along = np.minimum(along, 1e6)  # a piece of its own never gets there
    soft = max((1.0 - hard) * wide, 1.0) * pixel
    return Hem(Surface(line.places, pairs[:, [0, 1, 1]]), cloth, along, inset * pixel, (inset + wide) * pixel, soft), pixels


def _links(triangles: Ints, count: int) -> Ints:
    """The vertices to go between on a cloth: along the edges of its triangles, and from corner to corner across them."""
    sides = np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]])
    across = np.concatenate([triangles[:, 2], triangles[:, 0], triangles[:, 1]])
    keys = sides.min(axis=1) * count + sides.max(axis=1)
    order = np.argsort(keys, kind="stable")
    first = np.flatnonzero(keys[order][1:] == keys[order][:-1])
    return np.concatenate([sides, np.column_stack([across[order[first]], across[order[first + 1]]])])


def evened(work: Work, obj: bpy.types.Object, points: Floats, wide: float) -> tuple[int, float]:
    """Take the waves shorter than ``wide`` pixels out of an open edge, all of it or a stretch, and let the folds of the cloth run
    out over half as much beside it; how many vertices moved, and how far at most, in pixels. The ends of a stretch stay."""
    mesh = work.editable(obj)
    places, carries = posed(work, obj, mesh)
    line = nearest_rim(work, obj, points, places)
    pixels, depths = work.view.project(line.places)
    if np.isfinite(pixels).all():
        work.marks.append(pixels)
    pixel = work.view.pixel_size(float(np.nanmedian(depths)))
    reach = 0.5 * wide * pixel  # more would take the folds out of a narrow cloth
    after = places.copy()
    after[line.verts] = _drawn_even(line.places, wide * pixel / 3.0, closed=line.closed)
    triangles = Surface.of(mesh, places).triangles
    links = _links(triangles, len(places))
    long = np.maximum(np.linalg.norm(places[links[:, 0]] - places[links[:, 1]], axis=1), 1e-9)
    along, _parents = shortest(len(places), links, long, line.verts)
    strip = (along < reach) & (along > 0.0)
    strip[_open(triangles, len(places))] = False
    after = _spanned(after, links, 1.0 / long, strip)
    share = np.clip(1.0 - along / reach, 0.0, 1.0)
    share = np.where(along > 0.0, share * share * (3.0 - 2.0 * share), 1.0)
    steps = share[:, None] * (after - places)
    moved = offset(work, obj, unposed(steps, carries))
    return moved, float(np.linalg.norm(steps, axis=1).max()) / pixel


def _open(triangles: Ints, count: int) -> Ints:
    """The vertices on open edges."""
    sides = np.sort(np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]]), axis=1)
    keys, met = np.unique(sides[:, 0] * count + sides[:, 1], return_counts=True)
    return np.unique(np.concatenate(np.divmod(keys[met == 1], count)))


def _drawn_even(places: Floats, wide: float, *, closed: bool) -> Floats:
    """A line through the middle of its waves, by the straight line that fits best round each place; the ends of an open one stay."""
    gaps = np.linalg.norm(np.diff(places, axis=0, append=places[:1]), axis=1)
    far = np.concatenate(([0.0], np.cumsum(gaps[:-1])))
    share = 0.5 * (gaps + np.roll(gaps, 1))
    if not closed:
        share[0], share[-1] = 0.5 * gaps[0], 0.5 * gaps[-2]
    out = np.empty_like(places)
    whole = float(gaps.sum())
    for start in range(0, len(places), 512):
        apart = far[None] - far[start:start + 512, None]
        if closed:
            apart = (apart + 0.5 * whole) % whole - 0.5 * whole
        weight = np.exp(-0.5 * (apart / wide) ** 2) * share
        none, one, two = weight.sum(axis=1), (weight * apart).sum(axis=1), (weight * apart ** 2).sum(axis=1)
        middle, slope = weight @ places, (weight * apart) @ places
        out[start:start + 512] = (two[:, None] * middle - one[:, None] * slope) / np.maximum(none * two - one * one, 1e-30)[:, None]
    if closed:
        return out
    end = np.clip(np.minimum(far, far[-1] - far) / (1.5 * wide), 0.0, 1.0)[:, None]
    return places + end * end * (3.0 - 2.0 * end) * (out - places)


def _spanned(places: Floats, links: Ints, pull: Floats, free: Bools) -> Floats:
    """A cloth drawn taut where it is free, between what is round that."""
    mine = links[free[links].any(axis=1)]
    pull = pull[free[links].any(axis=1)]
    ends, near = np.concatenate([mine, mine[:, ::-1]]), np.concatenate([pull, pull])
    kept = free[ends[:, 0]]
    ends, near = ends[kept], near[kept]
    inside = np.flatnonzero(free)
    if not len(inside):
        return places
    index = np.zeros(len(places), dtype=np.int64)
    index[inside] = np.arange(len(inside))
    row = index[ends[:, 0]]
    whole = np.maximum(np.bincount(row, near, len(inside)), 1e-12)
    out = places.copy()
    for _turn in range(_TURNS):
        sums: list[npt.NDArray[np.float64]] = [np.bincount(row, near * out[ends[:, 1], k], len(inside)) for k in range(3)]
        out[inside] = np.column_stack(sums) / whole[:, None]
    return out
