# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
The step of ``agent.hand.do`` that lets cloth fall: a skirt, coat tails or a cape as drawn, held where it is sewn on, comes down
by its own weight on what is under it.

Drawn folds are straight and all alike, and that is what makes cloth look like sheet metal. Fallen ones run from where the cloth
is held, lean on the legs, and make the hem's line. How wide and how long the cloth is stays as it was drawn; its lining and its
trims go with it.
"""

from __future__ import annotations

__all__ = ("blown", "settle")

import math
from collections.abc import Sequence
from typing import Any, cast

import _agent
import bpy
import numpy as np
import numpy.typing as npt

from .._links import components
from .._nearest import Surface
from .._numbers import number, shown
from .._strokes import inside
from ._cloth import outer
from ._eyes import things, visible
from ._form import offset
from ._pose import posed, unposed
from ._work import Work, path_arg

Floats = npt.NDArray[np.float64]
Ints = npt.NDArray[np.int64]
Bools = npt.NDArray[np.bool_]

_ON, _FAR = 0.025, 0.01  # metres, and of a cloth's size: how far off it its lining, its trims and what is sewn on it lie
_SMALL = 0.15  # of a cloth's size: what is no larger, a brooch or a button, goes along as it is, and does not bend
_EDGE = 0.03  # of a cloth's height: how much of its top is held, if nothing is said
_WEIGHT = 0.2  # kilograms a square metre
_RATE, _SUBSTEPS = 60, 10
_SAG = 0.3  # metres that a cloth with next to no shape of its own hangs below where it was drawn, were nothing else holding it
_REACH = 4.0  # times as far as something lies off a cloth: what of the cloth is farther tells next to nothing of where it goes
_BIT = 0.012  # of a cloth's size: how far a wind carries it at once
_LEANS = 1.35  # 1: cloth in a wind leans over like a board; more, and it hangs down first and then swings out
_CELL = 0.5  # of how far something lies off a cloth: finer than that the cloth need not be known
_CRUMPLE, _STIFF = 0.02, 0.8  # of a cloth's size: folds smaller than that are none; twice as large, if it is as stiff as can be


def settle(work: Work, *, on: object, onto: object = None, held: object = None, wind: object = (0.0, 0.0), swept: object = (0.0, 0.0),
           stiff: float = 0.8, keep: float = 0.0, time: float = 2.0, lift: float = 3, with_: object = None) -> dict[str, Any]:
    """Let the cloths ``on`` fall, the innermost first, ``onto`` what is under them; what is sewn on them goes along. ``swept``: how far
    a wind has carried their lowest end before they do."""
    falling, solid = things(on, "on"), [] if onto is None else things(onto, "onto")
    named = None if with_ is None else [] if with_ in ([], ()) else things(with_, "with")
    for arg, found in (("on", falling), ("onto", solid), ("with", named or [])):
        for obj in found:
            if obj.type != 'MESH':
                raise TypeError(f"{arg}: {obj.name!r} is a {obj.type.lower()}, not a mesh")
    for arg, found in (("onto", solid), ("with", named or [])):
        twice = {obj.name for obj in falling} & {obj.name for obj in found}
        if twice:
            raise ValueError(f"{arg}: {min(twice)!r} is in 'on' too")
    firm, shape = number(stiff, "stiff", low=0.0, high=1.0), number(keep, "keep", low=0.0, high=1.0)
    seconds = number(time, "time", low=0.1, high=20.0)
    off = number(lift, "lift", low=0.0, high=1000.0)
    area = None if held is None else path_arg(held, "held", least=3)
    pull = _pull(work, wind)
    goes = _of_picture(work, swept, "swept", "in pixels", most=10000.0)

    walls = [(world.astype(np.float32), triangles.astype(np.int32)) for world, triangles, _normals in map(outer, solid)]
    fell, stretched, stuck, kept, count = 0.0, 0.0, 0, 0, 0
    along: list[str] = []
    for obj in falling:
        mesh = work.editable(obj)
        places, carries = posed(work, obj, mesh)
        sheet = Surface.of(mesh, places)
        if not len(sheet.triangles):
            raise ValueError(f"on: {obj.name!r} has no faces")
        size = work.view.pixel_size(max(float(np.median(work.view.project(places)[1])), 1e-3))
        still = _held(work, obj, places, sheet.triangles, area)
        after, drawn = _fallen(places, sheet.triangles, still, walls, pull, (firm, shape), seconds, off * size, _carried(places, still, goes * size))
        if not np.isfinite(after).all() or float(np.abs(after - places).max()) > 4.0 * float(np.ptp(places, axis=0).max()):
            raise ValueError(f"{obj.name!r} did not come to rest; is it one cloth, with no two sheets of it in each other?")
        riders = [entry for entry in _sewn_on(work, sheet, still, None if named is None else {entry.session_uid for entry in named})
                  if entry[0] != obj and entry[0] not in solid]
        for other, there, moves in riders:
            _ = work.editable(other)
            _ = offset(work, other, unposed(_taken_along(there, sheet, after) - there, moves))
            along.append(other.name)
        _ = offset(work, obj, unposed(after - places, carries))
        walls.append((after.astype(np.float32), sheet.triangles.astype(np.int32)))
        fell = max(fell, float(np.linalg.norm(after - places, axis=1).max()) / size)
        stretched, stuck = max(stretched, drawn), stuck + _within(after[~still], walls[:len(solid)])
        kept, count = kept + int(still.sum()), count + len(places)
    if stuck > 0.02 * count:
        work.note(f"some of it is still inside {', '.join(obj.name for obj in solid)}: draw it farther off that, or `clear` it afterwards")
    return {"on": [obj.name for obj in falling], "with": along, "held": kept, "moved_px": round(fell, 1), "stretched": round(stretched, 3)}


def _sewn_on(work: Work, cloth: Surface, still: Bools, named: set[int] | None) -> list[tuple[bpy.types.Object, Floats, Floats | None]]:
    """What goes with a cloth, and where it is: what was named, or all that lies on it with nearly all it has and on nothing nearer."""
    low, high = cloth.positions.min(axis=0), cloth.positions.max(axis=0)
    near = _ON + _FAR * float((high - low).max())
    edge = cloth.positions[still]
    edge = edge[np.linspace(0, len(edge) - 1, min(len(edge), 1500)).astype(np.int64)]
    out: list[tuple[bpy.types.Object, Floats, Floats | None]] = []
    some: list[Floats] = []
    others: list[Surface] = []
    for obj in visible():
        if obj.type != 'MESH' or not len(cast(bpy.types.Mesh, obj.data).vertices) or (named is not None and obj.session_uid not in named):
            continue
        mesh = cast(bpy.types.Mesh, obj.data)
        places, moves = posed(work, obj, mesh)
        spots = places[np.linspace(0, len(places) - 1, min(len(places), 400)).astype(np.int64)]
        if named is None:
            around = ((spots > low - near) & (spots < high + near)).all(axis=1)
            # Not a belt, over the edge that the cloth hangs from.
            if (around.mean() < 0.9 or _off(cloth, spots) > near
                    or float((np.linalg.norm(spots[:, None] - edge[None], axis=2).min(axis=1) < near).mean()) > 0.5):
                if around.any() and len(mesh.polygons):
                    others.append(Surface.of(mesh, places))
                continue
        out.append((obj, places, moves))
        some.append(spots)
    if named is not None:
        return out
    sizes = [_area(other) for other in others]
    kept: list[tuple[bpy.types.Object, Floats, Floats | None]] = []
    for entry, spots in zip(out, some):
        own, far = _area(Surface.of(cast(bpy.types.Mesh, entry[0].data), entry[1])), _off(cloth, spots)
        if not any(size > 1.5 * own and _off(other, spots) < 0.8 * far for size, other in zip(sizes, others)):
            kept.append(entry)
    return kept


def _off(surface: Surface, spots: Floats) -> float:
    """How far off a surface nearly all of some places are."""
    return float(np.quantile(surface.nearest(spots).distance, 0.9))


def _area(surface: Surface) -> float:
    corners = surface.positions[surface.triangles]
    return 0.5 * float(np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1).sum())


def _within(places: Floats, walls: Sequence[tuple[Any, Any]]) -> int:
    """How many places are inside one of the things under a cloth, by more than a hair."""
    out = np.zeros(len(places), dtype=np.bool_)
    for wall, triangles in walls:
        solid = Surface(wall.astype(np.float64), triangles.astype(np.int64))
        hits = solid.nearest(places, reach=0.03)
        met = np.flatnonzero(hits.triangle >= 0)
        out[met] |= np.einsum("nk,nk->n", places[met] - hits.location[met], solid.normals(hits.triangle[met])) < -0.002
    return int(out.sum())


def blown(work: Work, wind: object) -> Floats:
    """Which way a wind blows and how strongly, as a share of the weight of what it blows at; told across the picture, down it and toward
    the viewer."""
    return _of_picture(work, wind, "wind", "as shares of the weight", most=5.0)


def _of_picture(work: Work, told: object, arg: str, meant: str, *, most: float) -> Floats:
    """A step in the world, told across the picture, down it and toward the viewer."""
    if not isinstance(told, (list, tuple)) or len(cast("Sequence[object]", told)) not in (2, 3):
        raise TypeError(f"{arg} must be [across, down] or [across, down, toward the viewer], {meant}, not {shown(told)}")
    blows = [number(entry, arg, low=-most, high=most) for entry in cast("Sequence[object]", told)] + [0.0]
    view = work.view
    middle = np.array([[0.5 * view.width, 0.5 * view.height]])
    spots = np.concatenate([middle, middle + (1.0, 0.0), middle + (0.0, 1.0)])
    at = work.on_plane(spots, 1.0)
    across, down = ((at[k] - at[0]) / max(float(np.linalg.norm(at[k] - at[0])), 1e-12) for k in (1, 2))
    return blows[0] * across + blows[1] * down - blows[2] * np.asarray(view.direction)


def _carried(places: Floats, still: Bools, step: Floats) -> Floats | None:
    """How far a wind carries each place of a cloth: the farther the lower it hangs below what is held, the lowest the whole ``step``."""
    if not step.any() or not still.any():
        return None
    high = float(places[still, 2].min())
    share = np.clip((high - places[:, 2]) / max(high - float(places[:, 2].min()), 1e-9), 0.0, 1.0) ** _LEANS
    return share[:, None] * step


def _pull(work: Work, wind: object) -> Floats:
    """Which way cloth falls: its weight, and the wind."""
    return 9.81 * (np.array((0.0, 0.0, -1.0)) + blown(work, wind))


def _held(work: Work, obj: bpy.types.Object, places: Floats, triangles: Ints, area: Floats | None) -> Bools:
    """What does not move: all within an area of the picture, or the top of each piece as it was built."""
    built = work.world(obj, cast(bpy.types.Mesh, obj.data))[:, 2]
    still = np.zeros(len(places), dtype=np.bool_)
    if area is not None:
        still = np.asarray(inside(work.view.project(places)[0], area), dtype=np.bool_)
        if not still.any():
            raise ValueError(f"held: nothing of {obj.name!r} lies in it; draw it round the edge the cloth is sewn on by")
    pairs = np.concatenate([triangles[:, (0, 1)], triangles[:, (1, 2)]])
    label = components(len(places), pairs)
    low, high = np.full(len(places), np.inf), np.full(len(places), -np.inf)
    np.minimum.at(low, label, built)
    np.maximum.at(high, label, built)
    has = np.bincount(label, still, len(places))[label] > 0
    low, high = low[label], high[label]
    return still | (~has & (built >= high - _EDGE * (high - low)))


def _fallen(places: Floats, triangles: Ints, still: Bools, walls: Sequence[tuple[Any, Any]], pull: Floats, body: tuple[float, float],
            seconds: float, gap: float, swept: Floats | None = None) -> tuple[Floats, float]:
    """Where a cloth comes to rest, and by what share it is stretched there. ``swept``: how far each place of it was carried before."""
    sides = np.sort(np.concatenate([triangles[:, (0, 1)], triangles[:, (1, 2)], triangles[:, (2, 0)]]), axis=1)
    across = np.concatenate([triangles[:, 2], triangles[:, 0], triangles[:, 1]])
    order = np.lexsort((sides[:, 1], sides[:, 0]))
    sides, across = sides[order], across[order]
    twin = np.flatnonzero((sides[1:] == sides[:-1]).all(axis=1) & (across[1:] != across[:-1]))
    wings = np.column_stack([across[twin], across[twin + 1]]).astype(np.int32)
    edges = sides[np.concatenate(([True], (sides[1:] != sides[:-1]).any(axis=1)))].astype(np.int32)
    rest, bent = (np.linalg.norm(places[pairs[:, 0]] - places[pairs[:, 1]], axis=1) for pairs in (edges, wings))
    corners = places[triangles]
    size = 0.5 * np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1)
    mass = np.maximum(np.bincount(triangles.ravel(), np.repeat(size / 3.0, 3), len(places)) * _WEIGHT, 1e-7)
    light = np.where(still, 0.0, 1.0 / mass).astype(np.float32)
    firm, shape = body
    # A cloth with a shape of its own hangs by springs from where each place was drawn.
    ghosts = np.flatnonzero(~still)[:, None] if shape > 0.0 else np.empty((0, 1), dtype=np.int64)
    springs = np.concatenate([ghosts, len(places) + np.arange(len(ghosts))[:, None]], axis=1).astype(np.int32)
    slack = (_SAG * (1.0 - shape) ** 2 / (9.81 * mass[ghosts[:, 0]]))
    now = np.concatenate([places, places[ghosts[:, 0]]]).astype(np.float32).ravel()
    light = np.concatenate([light, np.zeros(len(ghosts), dtype=np.float32)])
    speed = np.zeros(len(now), dtype=np.float32)
    taut = np.concatenate([edges, springs]), np.concatenate([rest, np.zeros(len(springs))]).astype(np.float32), np.concatenate([np.full(len(edges), 5e-4), slack]).astype(np.float32)
    folds = (np.maximum(bent, 1e-5) ** 2 / 10.0 ** (4.0 * firm - 5.5)).astype(np.float32)

    def run(count: int, weight: float) -> None:
        _ = _agent.xpbd_solve(
            now, light, edges=taut[0], edge_rest=taut[1], edge_compliance=taut[2], bends=wings, bend_rest=bent.astype(np.float32), bend_compliance=folds,
            colliders=list(walls), thickness=gap, friction=0.15, self_radius=0.3 * float(np.median(rest)),
            gravity=tuple((pull * weight).tolist()), dt=1.0 / _RATE, substeps=_SUBSTEPS, steps=count, damping=1.5, velocities=speed)

    if swept is not None:
        # Bit by bit: put there at once, it would be in the leg that stands in its way, or on the wrong side of it.
        far, across_all = float(np.linalg.norm(swept, axis=1).max()), float(np.ptp(places, axis=0).max())
        bits = min(max(math.ceil(far / (_BIT * across_all)), 1), 60)
        bit = (np.concatenate([swept, swept[ghosts[:, 0]]]) / bits).astype(np.float32).ravel()
        for _k in range(bits):
            now += bit
            run(2, 0.25)
    steps = max(round(seconds * _RATE), 6)
    parts = [steps // 6] * 3 + [steps - 3 * (steps // 6)]
    for k, count in enumerate(parts):  # its weight comes on bit by bit: dropped, it would stretch and swing
        run(count, (k + 1) / len(parts))
    small = _CRUMPLE * (1.0 + max(firm - _STIFF, 0.0) / (1.0 - _STIFF)) * float(np.ptp(places, axis=0).max())
    after = places + _evened(now[:3 * len(places)].reshape(-1, 3).astype(np.float64) - places, edges.astype(np.int64), rest, small, still)
    long = np.linalg.norm(after[edges[:, 0]] - after[edges[:, 1]], axis=1)
    return after, float(np.maximum(long - rest, 0.0).sum() / rest.sum())


def _evened(values: Floats, edges: Ints, lengths: Floats, wide: float, still: Bools | None = None) -> Floats:
    """Values at each vertex without what differs over less than ``wide``. It is how far a place fell that is made even, not
    the cloth, so that a clean cut edge and a drawn seam stay as clean as they were."""
    middle = float(np.median(lengths))
    near = 1.0 / np.maximum(lengths, 0.1 * middle)
    ends, near = np.concatenate([edges, edges[:, ::-1]]), np.concatenate([near, near])
    whole = np.maximum(np.bincount(ends[:, 0], near, len(values)), 1e-12)
    out: Floats = values
    for _round in range(min(max(round(2.0 * (wide / middle) ** 2), 4), 320)):
        mean: Floats = np.column_stack([np.bincount(ends[:, 0], near * out[ends[:, 1], k], len(values)) for k in range(values.shape[1])]) / whole[:, None]
        out = np.asarray(0.5 * (out + mean), dtype=np.float64)
        if still is not None:
            out[still] = values[still]
    return out


def _frames(places: Floats, triangles: Ints, toward: Ints) -> Floats:
    """How the cloth lies at each vertex: along it, across it and off it."""
    corners = places[triangles]
    faces = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    out = np.column_stack([np.bincount(triangles.ravel(), np.repeat(faces[:, k], 3), len(places)) for k in range(3)])
    out /= np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)
    along = places[toward] - places
    along -= np.einsum("nk,nk->n", along, out)[:, None] * out
    along /= np.maximum(np.linalg.norm(along, axis=1, keepdims=True), 1e-12)
    return cast(Floats, np.stack([along, np.cross(out, along), out], axis=2))


def _as_all_round(points: Floats, off: Floats, places: Floats, moves: Floats) -> Floats:
    """Where points go that lie ``off`` some places, each of which goes its own way (a turn, 9 numbers, and a shift, 3): as the places round them
    do, the less the farther away. Seen from so far single places count for nothing, so they are taken together in cells a part of that wide."""
    out = np.empty_like(points)
    level = np.floor(np.log2(off))
    for step in np.unique(level):
        cells = np.floor((places - places.min(axis=0)) / (_CELL * 2.0**step)).astype(np.int64)
        across = cells.max(axis=0) + 1
        _keys, cell, many = np.unique((cells[:, 0] * across[1] + cells[:, 1]) * across[2] + cells[:, 2], return_inverse=True, return_counts=True)
        mean = np.stack([np.bincount(cell, column) for column in np.hstack((places, moves)).T], axis=1) / many[:, None]
        order = np.flatnonzero(level == step)
        order = order[np.argsort(points[order, int(np.ptp(points, axis=0).argmax())])]
        for some in np.array_split(order, len(order) // 128 + 1):
            spots, reach = points[some], _REACH * float(off[some].max())
            near = ((mean[:, :3] > spots.min(axis=0) - reach) & (mean[:, :3] < spots.max(axis=0) + reach)).all(axis=1)
            middle = spots.mean(axis=0)
            here, there = spots - middle, mean[near, :3] - middle
            square = np.square(here).sum(axis=1)[:, None] + np.square(there).sum(axis=1) - 2.0 * here @ there.T
            weight = many[near] * np.exp(0.5 * (1.0 - square / np.square(off[some])[:, None]))
            move = (weight / weight.sum(axis=1, keepdims=True)) @ mean[near, 3:]
            out[some] = np.einsum("nij,nj->ni", move[:, :9].reshape(-1, 3, 3), spots) + move[:, 9:]
    return out


def _taken_along(points: Floats, cloth: Surface, after: Floats) -> Floats:
    """What lies on a cloth, where the cloth has gone, turned as that has turned there. What lies off it, a sash over deep folds, goes as
    all of the cloth within so far does: the nearest of it is now this side of a fold, now that one, and would tear it."""
    triangles = cloth.triangles.astype(np.int64)
    toward = np.zeros(len(after), dtype=np.int64)
    toward[triangles.ravel()] = triangles[:, (1, 2, 0)].ravel()
    turned = _frames(after, triangles, toward) @ _frames(cloth.positions, triangles, toward).transpose(0, 2, 1)
    edges = np.unique(np.sort(np.concatenate([triangles[:, (0, 1)], triangles[:, (1, 2)], triangles[:, (2, 0)]]), axis=1), axis=0)
    lengths = np.linalg.norm(cloth.positions[edges[:, 0]] - cloth.positions[edges[:, 1]], axis=1)
    size = float(np.ptp(cloth.positions, axis=0).max())
    left, _sizes, right = np.linalg.svd(_evened(turned.reshape(-1, 9), edges, lengths, _CRUMPLE * size).reshape(-1, 3, 3))
    turned = left @ right  # the nearest turn to the mean of those round it
    small = float(np.ptp(points, axis=0).max()) < _SMALL * size
    near = cloth.nearest(points.mean(axis=0, keepdims=True) if small else points)
    corners, shares = cloth.weights(near)
    if small:
        corners, shares = np.repeat(corners, len(points), axis=0), np.repeat(shares, len(points), axis=0)
    here = np.einsum("nk,nki->ni", shares, after[corners] + np.einsum("nkij,nkj->nki", turned[corners], points[:, None] - cloth.positions[corners]))
    if small:
        return here
    share = np.clip(near.distance / float(np.median(lengths)) - 0.5, 0.0, 1.0)
    lies_off = np.flatnonzero(share)
    if len(lies_off):
        shift = after - np.einsum("nij,nj->ni", turned, cloth.positions)
        goes = _as_all_round(points[lies_off], near.distance[lies_off], cloth.positions, np.hstack((turned.reshape(-1, 9), shift)))
        here[lies_off] += share[lies_off, None] * (goes - here[lies_off])
    return here
