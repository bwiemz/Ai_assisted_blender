# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""The step of ``agent.hand.do`` that gives a surface another form from several drawn lines at once."""

from __future__ import annotations

__all__ = ("reshape",)

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, cast

import bpy
import numpy as np
import numpy.typing as npt

from .._nearest import Surface
from .._numbers import number, shown
from ..schema import suggest
from ._eyes import things
from ._form import across_from, coarse, depths_along, in_step, offset, spots_arg
from ._picture import outline_of
from ._pose import posed, unposed
from ._work import Work, flips, path_arg, resampled, smoothed, symmetry

Floats = npt.NDArray[np.float64]

_MOST = 900  # places held, on all sides together: more take long to solve for and say nothing new
_RIM = 260  # places round what changes that stay
_FADE = 0.35  # of the reach: the band past it in which the change runs out
_ROUND = 0.12  # of the reach: how softly it bends round a held place
_KEYS = ("from", "to", "nearer")


@dataclass(frozen=True)
class _Line:
    """A line drawn on a thing: where it is, where it goes, in pixels, and how much nearer each of its points comes."""

    first: Floats
    last: Floats
    nearer: Floats

    @property
    def length(self) -> float:
        return float(np.linalg.norm(np.diff(self.first, axis=0), axis=1).sum())

    def spread(self, step: float) -> _Line:
        """It as points so many pixels apart."""
        if len(self.first) == 1:
            return self
        count = max(2, 1 + round(self.length / step))
        first, last = in_step(self.first, self.last, count)
        along = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(self.first, axis=0), axis=1))))
        return _Line(first, last, np.interp(np.linspace(0.0, 1.0, count), along / max(float(along[-1]), 1e-9), self.nearer))


def _contours(work: Work, obj: bpy.types.Object, deep: float) -> Floats:
    """The pixels at the edge of a thing, and those within it where a part of it stands more than ``deep`` pixels in front of what is
    behind, as a chin before a neck."""
    mask = work.parts_of(obj)
    if not mask.any():
        raise ValueError(f"{obj.name!r} does not show in this view")
    far = np.where(mask, work.sight.depth, np.inf)
    least = deep * work.view.pixel_size(float(np.median(far[mask])))
    inner = np.zeros(mask.shape, dtype=np.bool_)
    for here, there in ((np.s_[1:, :], np.s_[:-1, :]), (np.s_[:-1, :], np.s_[1:, :]), (np.s_[:, 1:], np.s_[:, :-1]), (np.s_[:, :-1], np.s_[:, 1:])):
        inner[here] |= mask[here] & mask[there] & (np.where(mask[there], far[there], 0.0) - np.where(mask[here], far[here], 0.0) > least)
    rows, columns = np.nonzero(inner)
    return np.concatenate([outline_of(mask), np.column_stack([columns, rows])]).astype(np.float64) + 0.5


def _edge(work: Work, obj: bpy.types.Object, last: Floats, search: float) -> tuple[Floats, Floats]:
    """The edge of a thing across from a line that is given without where it comes from, and the line's points it was found for."""
    border = _contours(work, obj, 0.15 * search)
    line = resampled(smoothed(last), 6.0)[0]
    nearest, found = across_from(border, line, search)
    if found.any():  # where it leaps off to something else that sticks out there, such as an ear past a jaw, it is not the edge meant
        way = np.gradient(line, axis=0)
        square = np.column_stack([-way[:, 1], way[:, 0]]) / np.maximum(np.linalg.norm(way, axis=1), 1e-9)[:, None]
        aside = np.einsum("nk,nk->n", border[nearest] - line, square)
        found &= np.abs(aside - np.median(aside[found])) < 0.35 * search
    if found.sum() < 2:
        raise ValueError(f"lines: no edge of {obj.name!r} is within {search:g} pixels of the line at [{last[0, 0]:g}, {last[0, 1]:g}]; "
                         "say with 'from' which places go there")
    return border[nearest][found], line[found]


def _lines(work: Work, value: object, obj_of: Any, search: float) -> tuple[bpy.types.Object, list[_Line]]:
    """The lines as they were given, checked, and the thing they are on."""
    if not isinstance(value, (list, tuple)) or not value:
        raise ValueError("lines must be a list of lines, each {'from': [[x, y], ...], 'to': [[x, y], ...], 'nearer': pixels}")
    read: list[tuple[Floats | None, Floats, object]] = []
    for entry in cast("Sequence[object]", value):
        if not isinstance(entry, Mapping):
            raise TypeError(f"lines: each is {{'from': path, 'to': path, 'nearer': pixels}}, not {shown(entry)}")
        given = cast("Mapping[str, object]", entry)
        for key in given:
            if key not in _KEYS:
                raise ValueError(f"lines: a line has {', '.join(_KEYS)}, not {key!r}{suggest(str(key), _KEYS)}")
        if "from" not in given and "to" not in given:
            raise ValueError("lines: a line needs 'to', where it goes, or 'from' with 'nearer'")
        first = spots_arg(given["from"], "from") if "from" in given else None
        last = spots_arg(given["to"], "to") if "to" in given else cast(Floats, first)
        if first is not None and (len(first) == 1) != (len(last) == 1):
            raise ValueError("lines: 'from' and 'to' are both one pixel, or both a line")
        if first is None and "nearer" not in given and len(last) == 1:
            raise ValueError("lines: one pixel needs 'from'; only a line can fetch the edge across from it")
        read.append((first, last, given.get("nearer", 0.0)))
    known = [first if first is not None else last for first, last, _nearer in read]
    obj = obj_of(np.concatenate(known))
    out: list[_Line] = []
    for first, last, ahead in read:
        start, goal = _edge(work, obj, last, search) if first is None else (first, last)
        if isinstance(ahead, (list, tuple)):
            each = np.array([number(entry, "nearer", low=-4000.0, high=4000.0) for entry in cast("Sequence[object]", ahead)])
            drawn = last if first is None else first
            if len(each) != len(drawn):
                raise ValueError(f"nearer: {len(each)} numbers for a line of {len(drawn)} points; give one for each, or one number")
            each = np.interp(np.linspace(0.0, 1.0, len(start)), np.linspace(0.0, 1.0, len(each)), each) if first is None else each
        else:
            each = np.full(len(start), number(ahead, "nearer", low=-4000.0, high=4000.0))
        out.append(_Line(start, goal, each))
    return obj, out


def _staying(value: object) -> list[_Line]:
    """What is to stay: a pixel, a line, or several lines."""
    if value is None:
        return []
    if not isinstance(value, (list, tuple)) or not value:
        raise ValueError("stay must be a pixel, a line [[x, y], ...], or a list of lines")
    entries = cast("Sequence[Any]", value)
    deep = isinstance(entries[0], (list, tuple)) and len(entries[0]) > 0 and isinstance(entries[0][0], (list, tuple))
    lines = [path_arg(entry, "stay") for entry in entries] if deep else [spots_arg(entries, "stay")]
    return [_Line(line, line, np.zeros(len(line))) for line in lines]


def _apart(places: Floats, steps: Floats, cell: float) -> tuple[Floats, Floats, float]:
    """Places without those that lie as good as on each other, which go the way they do on average; and how much any of these
    disagreed about it."""
    _cells, index = np.unique(np.round(places / cell).astype(np.int64), axis=0, return_inverse=True)
    index = index.reshape(-1)
    many = np.bincount(index)
    middle = np.column_stack([np.bincount(index, places[:, k]) for k in range(3)]) / many[:, None]
    mean = np.column_stack([np.bincount(index, steps[:, k]) for k in range(3)]) / many[:, None]
    return middle, mean, float(np.linalg.norm(steps - mean[index], axis=1).max())


def _scattered(places: Floats, most: int) -> Floats:
    """Up to so many of some places, each as far from the others as can be."""
    if len(places) > 20_000:
        places = places[:: len(places) // 20_000 + 1]
    if len(places) <= most:
        return places
    taken = [0]
    away = np.linalg.norm(places - places[0], axis=1)
    for _k in range(most - 1):
        taken.append(int(away.argmax()))
        away = np.minimum(away, np.linalg.norm(places - places[taken[-1]], axis=1))
    return places[taken]


def _far(places: Floats, held: Floats) -> Floats:
    """How far each place is from the nearest of those held."""
    out = np.empty(len(places))
    for part in np.array_split(np.arange(len(places)), max(1, len(places) * len(held) // 4_000_000)):
        out[part] = np.sqrt(((places[part][:, None] - held[None]) ** 2).sum(axis=2).min(axis=1))
    return out


class _Change:
    """One smooth change of the space round some held places, that takes each of them just where it should go. Of all that do, it is
    the one that bends least on the way from one to the next, so that there is no dent between them."""

    held: Floats
    spots: Floats
    middle: Floats
    pulls: Floats
    reach: float

    def __init__(self, held: Floats, steps: Floats, rim: Floats, reach: float) -> None:
        self.held, self.reach = held, reach
        self.spots = np.concatenate([held, rim])
        self.middle = self.spots.mean(axis=0)
        near = (self.spots - self.middle) / reach
        count = len(near)
        whole = np.zeros((count + 4, count + 4))
        whole[:count, :count] = -np.sqrt(((near[:, None] - near[None]) ** 2).sum(axis=2) + _ROUND ** 2)
        flat = np.column_stack([np.ones(count), near])
        whole[:count, count:], whole[count:, :count] = flat, flat.T
        index = np.arange(count)
        whole[index, index] += 1e-4  # those that all but agree do so, instead of pulling what lies between them out of shape
        whole[count + np.arange(4), count + np.arange(4)] -= 1e-9  # all in one plane, they do not say how it goes across it
        self.pulls = np.linalg.solve(whole, np.concatenate([steps, np.zeros((len(rim) + 4, 3))]))

    def __call__(self, places: Floats) -> Floats:
        far = _far(places, self.held)
        out = np.zeros(places.shape)
        close = np.flatnonzero(far < (1.0 + _FADE) * self.reach)
        for part in np.array_split(close, max(1, len(close) * len(self.spots) // 4_000_000)):
            near = (places[part] - self.middle) / self.reach
            bent = -np.sqrt(((near[:, None] - ((self.spots - self.middle) / self.reach)[None]) ** 2).sum(axis=2) + _ROUND ** 2) @ self.pulls[:-4]
            fade = np.clip(((1.0 + _FADE) - far[part] / self.reach) / _FADE, 0.0, 1.0)
            out[part] = (bent + np.column_stack([np.ones(len(near)), near]) @ self.pulls[-4:]) * (fade * fade * (3.0 - 2.0 * fade))[:, None]
        return out


def _turned_over(mesh: bpy.types.Mesh, before: Floats, after: Floats) -> int:
    """How many triangles of a mesh look the other way than they did."""
    mesh.calc_loop_triangles()
    corners = np.empty(3 * len(mesh.loop_triangles), dtype=np.int32)
    mesh.loop_triangles.foreach_get("vertices", cast(Any, corners))
    ways = [np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]) for p in (before[corners.reshape(-1, 3)], after[corners.reshape(-1, 3)])]
    sizes = np.linalg.norm(ways[0], axis=1) * np.linalg.norm(ways[1], axis=1)
    return int((np.einsum("nk,nk->n", *ways) < -0.2 * sizes).sum())


def reshape(work: Work, *, lines: object, stay: object = None, width: float = 200, with_: object = None, on: str | None = None,
            mirror: object = None) -> dict[str, Any]:
    """Bring all the lines drawn on a thing where they should be, at once; what lies between them follows evenly."""
    reach = 0.5 * number(width, "width", low=4.0, high=8000.0)
    axes = work.mirror if mirror is None else symmetry(mirror)
    also = [] if with_ is None else things(cast(Any, [with_] if isinstance(with_, str) else with_), "with")
    def target(points: Floats) -> bpy.types.Object:
        return work.target(points, on)

    obj, drawn = _lines(work, lines, target, reach)
    drawn += _staying(stay)
    sides = flips(axes)
    step = max(3.0, sum(line.length for line in drawn) * len(sides) / _MOST)
    mesh = cast(bpy.types.Mesh, obj.data)
    now, carries = posed(work, obj, mesh)
    built = now if carries is None else work.world(obj, mesh)
    surface = Surface.of(mesh, now)
    places, steps, sizes = list[Floats](), list[Floats](), list[float]()
    for line in (each.spread(step) for each in drawn):
        there, _normals = work.places(line.first, obj)
        if not np.isfinite(there).all(axis=1).any():
            raise ValueError(f"lines: {obj.name!r} does not show at [{line.first[0, 0]:g}, {line.first[0, 1]:g}]")
        depths = depths_along(work, there, reach)
        hidden = ~np.isfinite(there).all(axis=1)
        for k in np.flatnonzero(hidden):
            there[k] = work.on_plane(line.first[k][None], float(depths[k]))[0]
        gone, size = line.last - line.first, work.view.pixel_size(float(np.median(depths)))
        went = gone[:, :1] * work.step(np.array((1.0, 0.0)), depths) + gone[:, 1:] * work.step(np.array((0.0, 1.0)), depths)
        went = went - line.nearer[:, None] * size * work.view.direction
        if carries is not None:  # as it was built, before the pose carried it there
            mine = carries[surface.triangles[surface.nearest(there).triangle, 0]]
            there, went = unposed(there - mine[:, :, 3], mine), unposed(went, mine)
        places.append(there)
        steps.append(went)
        sizes.append(size)
        work.marks += [line.last] if len(line.last) > 1 else [np.concatenate([line.first, line.last])]
    size = float(np.median(sizes))
    matrix = np.array(cast(Any, obj.matrix_world), dtype=np.float64)
    inverse = np.linalg.inv(matrix[:3, :3])
    held, ways = np.concatenate(places), np.concatenate(steps)
    local, turned = (held - matrix[:3, 3]) @ inverse.T, ways @ inverse.T
    held = np.concatenate([(local * sign) @ matrix[:3, :3].T + matrix[:3, 3] for sign in sides])
    ways = np.concatenate([(turned * sign) @ matrix[:3, :3].T for sign in sides])
    held, ways, apart = _apart(held, ways, min(step, 0.1 * reach) * 0.5 * size)
    if apart > max(4.0, 0.1 * reach) * size:
        work.note(f"two lines go apart by {2.0 * apart / size:.0f} pixels where they meet; what is there went half way")
    away = _far(built, held)
    band = (away > reach * size) & (away < (1.0 + _FADE) * reach * size)
    change = _Change(held, ways, _scattered(built[band], _RIM), reach * size)
    wanted = change(built)
    over = _turned_over(mesh, built, built + wanted)
    moved = offset(work, obj, wanted)
    coarse(work, obj, moved)
    if over:
        work.note(f"{over} faces of {obj.name!r} were turned over: lines there run into each other, or go too far for how near they are")
    for other in also:
        if other == obj:
            continue
        theirs = work.editable(other)
        moved += offset(work, other, change(work.world(other, theirs)))
    return {"on": obj.name, "vertices": moved, "moved_px": round(float(np.linalg.norm(wanted, axis=1).max()) / size, 1)}
