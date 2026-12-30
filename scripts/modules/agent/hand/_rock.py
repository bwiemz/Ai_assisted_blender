# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
The step of ``agent.hand.do`` that hews a form into rock: slabs with clean edges, ledges one above the other, chips.

Rock breaks into blocks that lie in layers, their joints beside those of the layer under them. The form is filled with such
blocks: some at its sides stand out a little and some are missing, which makes ledges, and planes take off their edges. On a cliff
they are of three sizes: gullies run down it, great blocks stand on the buttresses between those and small ones lie in them. Weather
then has some blocks stand in beds, one farther out than the next, and takes pieces from their corners: what is large needs small
forms beside its great ones, or it looks like a pebble. All of a rock's faces are then parts of planes, its corners lie where
those meet, and the mesh is given as few faces as that needs.

The tops of the blocks are level, so that there is a ledge to stand on and to plant; and thin pieces have come off the great faces,
aslant: that is the middle size between a block and a crack, without which a face looks like a wall of a house.

A boulder is no small cliff: hewn into blocks it is a heap. Asked for blocks as large as itself, it is one mass within a few planes.
"""

from __future__ import annotations

__all__ = ("rock",)

import math
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import Any, cast

import bpy
import numpy as np
import numpy.typing as npt

from .. import sculpt as _sculpt
from .._links import components
from .._nearest import Surface
from .._numbers import number, shown, whole
from ._bluff import worn
from ._carry import carried, is_pictured
from ._crag import Crags, split
from ._eyes import things
from ._faces import fewer
from ._form import take_over
from ._paint import in_pieces, noise_at, shows_at
from ._sun import KEY, light_of
from ._work import CALM, HEWN, LAID_OUT, Work

Floats = npt.NDArray[np.float64]
Ints = npt.NDArray[np.int64]

KINDS = ("BEDS", "MASSES", "CRAGS", "BLUFF")
_GREAT, _SMALL = np.array((3.2, 3.0, 3.3)), np.array((0.5, 0.5, 0.45))  # how large the greatest and the least blocks are, in blocks
_HOLD = 0.45  # of what is under a block has to carry it
_BESIDE = 0.25  # as much as that, what is beside it holds
_MOST = 260_000  # faces, before it is given fewer
_AT_ONCE = 15_000  # places, on each processor
_GRAZED = 6.0  # degrees between a wall and the light along it: on nearer ones each swell of the stone is a streak of sun
_ROUND = np.array([(x, y, z) for x in (-2, -1, 0, 1) for y in (-2, -1, 0, 1) for z in (-1, 0, 1)])  # the cells whose blocks may reach a place


def rock(work: Work, *, on: object, size: float = 60, rough: float = 0.5, ledges: float = 0.4, strata: float = 0,
         kind: str = "BEDS", faces: int | None = None, seed: int = 0) -> dict[str, Any]:
    """Hew things into rock: slabs about ``size`` pixels across, with ledges, or great masses that lie in one another."""
    if not isinstance(cast(object, kind), str) or kind.upper() not in KINDS:
        raise ValueError(f"kind must be one of {', '.join(KINDS)}, not {shown(kind)}")
    massive, calm, drawn = kind.upper() == "MASSES", kind.upper() == "BLUFF", kind.upper() in {"CRAGS", "BLUFF"}
    wide = number(size, "size", low=2.0, high=4000.0)
    much, steps = number(rough, "rough", low=0.0, high=1.0), number(ledges, "ledges", low=0.0, high=1.0)
    chance, common = whole(seed, "seed", low=0, high=10**6), number(strata, "strata", low=0.0, high=1.0)
    found = things(on, "on")
    counts: list[int] = []
    for index, obj in enumerate(found):
        if obj.type != 'MESH':
            raise TypeError(f"on: {obj.name!r} is a {obj.type.lower()}, not a mesh")
        mesh = work.editable(obj)
        if mesh.shape_keys is not None:
            raise ValueError(f"on: {obj.name!r} has shape keys, which a new mesh would lose")
        if mesh.users > 1:
            raise ValueError(f"on: {mesh.users} things share {obj.name!r}'s mesh: JOIN them, or make their meshes their own")
        slab = wide * _pixel_at(work, obj)
        if _open(mesh):
            raise ValueError(f"on: {obj.name!r} is a sheet, and rock is solid: draw the cliff as a 'form' or 'block' of its own, standing in the ground")
        before = cast(bpy.types.Mesh, mesh.copy()) if is_pictured(mesh) else None
        try:
            box = np.ptp(work.world(obj, mesh), axis=0)
            wide_, one = float(np.median(box)), slab > 0.45 * float(np.median(box))
            slab = min(slab, 0.5 * wide_ if one else 0.5 * float(box.min()))  # a rock is no smaller than what it is made of
            area = 2.0 * float(np.sum(box * box[[1, 2, 0]]))
            fine = float(box.max()) / (80.0 if drawn else 170.0) if one else max(slab / (30.0 if drawn else 17.0), math.sqrt(area / _MOST))
            if not drawn:
                _sculpt.remesh(obj, max(2.5 * fine, 0.3 * slab))  # one skin, whatever it was put together from
                mesh = cast(bpy.types.Mesh, obj.data)
            mesh.calc_loop_triangles()
            own = np.empty(3 * len(mesh.loop_triangles), dtype=np.int32)
            mesh.loop_triangles.foreach_get("vertices", cast(Any, own))
            form = Surface(work.world(obj, mesh), own)
            if drawn:
                _warn_of_grazing(work, obj, form, wide)
            noise = np.random.default_rng(chance + 31 * index)
            hewn = (_cragged(form, slab, fine, much, steps, noise, partial(worn, strata=common) if calm else split) if drawn else _boulder(form, fine, much, steps, noise) if one else _massed(form, slab, fine, much, steps, common, noise) if massive
                    else _hewn(form, slab, fine, much, steps, common, noise))
            places, quads = hewn if drawn else _without_crumbs(*hewn, 0.02 * slab ** 3)  # small stones drawn beside large ones are no crumbs
            take_over(work, mesh, _meshed(obj, places, quads))
            many = max(200, min(40_000, round(90.0 * area / slab ** 2))) if faces is None else whole(faces, "faces", low=20, high=200_000)
            if len(cast(bpy.types.Mesh, obj.data).polygons) * 2 > many:
                fewer(work, obj, many, quads=False, alike=False)
            mesh = cast(bpy.types.Mesh, obj.data)
            mesh[LAID_OUT] = 0
            mesh[HEWN] = slab
            if calm:
                mesh[CALM] = 1
            elif CALM in mesh:
                del mesh[CALM]
            if before is not None:
                carried(work, obj, before)
                mesh = cast(bpy.types.Mesh, obj.data)
        finally:
            if before is not None:
                bpy.data.meshes.remove(before)
        mesh.shade_smooth()
        mesh.set_sharp_from_angle(angle=math.radians(16.0))
        work.touch(obj)
        counts.append(len(mesh.polygons))
    return {"on": [obj.name for obj in found], "faces": counts}


def _pixel_at(work: Work, obj: bpy.types.Object) -> float:
    """How many metres a pixel is on a thing, where it shows."""
    shown_ = work.parts_of(obj)
    far = float(np.median(work.sight.depth[shown_])) if shown_.any() else float(
        work.view.project(np.array(obj.matrix_world.translation[:], dtype=np.float64)[None])[1][0])
    return work.view.pixel_size(max(far, 1e-3))


def _warn_of_grazing(work: Work, obj: bpy.types.Object, form: Surface, wide: float) -> None:
    """Say so when the sun shines along walls that were drawn: hewn stone is never quite flat, and there every swell of it is lit by itself."""
    scene = bpy.context.scene
    if scene is None or KEY not in scene:
        return
    corners = form.positions[form.triangles]
    across = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    ways = across / np.maximum(np.linalg.norm(across, axis=1), 1e-12)[:, None]
    off = np.degrees(np.arcsin(np.clip(ways @ np.array(light_of(scene).toward, dtype=np.float64), -1.0, 1.0)))
    near = np.flatnonzero((np.abs(off) < _GRAZED) & (np.abs(ways[:, 2]) < 0.6))
    shares = np.array([(a + 0.5, b + 0.5, 9.0 - a - b) for a in range(10) for b in range(10 - a)]) / 10.0  # places spread over a wall
    seen: list[tuple[float, float, Floats]] = []
    for one in near.tolist():
        spots = shares @ corners[one]
        at, depths = work.view.project(spots)
        turned = (work.view.eye - spots if work.view.perspective else -work.view.direction[None]) @ ways[one] > 0.0
        good = np.flatnonzero(turned & np.isfinite(at).all(axis=1))
        good = good[shows_at(work, obj, at[good], depths[good], work.view.pixel_size(max(float(np.median(depths)), 1e-3)) * 2.5, None)] if len(good) else good
        if len(good):
            flat, _depths = work.view.project(corners[one])
            (ax, ay), (bx, by) = flat[1] - flat[0], flat[2] - flat[0]
            seen.append((0.5 * abs(float(ax * by - ay * bx)) * len(good) / len(shares), float(off[one]), at[good].mean(axis=0)))
    if sum(size for size, _off, _at in seen) < 0.5 * wide ** 2:
        return
    _size, by, middle = max(seen, key=lambda wall: wall[0])
    work.note(f"the sun shines along a wall of {obj.name!r}, at [{middle[0]:.0f}, {middle[1]:.0f}] {abs(by):.0f} degrees from edge-on: its light will lie there in streaks, like wax that ran. "
              "Turn that wall 10 degrees and more to the sun or from it (its far corners sideways), and hew it then")


def _open(mesh: bpy.types.Mesh) -> bool:
    """Whether a mesh is a sheet; a crack or two do not make it one. The rim of a sheet of n faces is about as long as 4 times
    the root of n, however fine it is."""
    edges = np.empty(len(mesh.loops), dtype=np.int32)
    mesh.loops.foreach_get("edge_index", cast(Any, edges))
    return int((np.bincount(edges, minlength=len(mesh.edges)) == 1).sum()) > math.sqrt(len(mesh.edges))


def _index(spots: npt.NDArray[np.float32], ways: Ints, dims: Ints) -> Ints:
    """The numbers of the cells round some places."""
    cells = np.clip(np.floor(spots).astype(np.int64)[:, None] + ways, 0, dims - 1)
    return (cells[..., 0] * dims[1] + cells[..., 1]) * dims[2] + cells[..., 2]


@dataclass(frozen=True)
class _Blocks:
    """Rock that is broken into blocks: a point of each, in layers of bricks a little off their places. A place belongs to the
    block whose point is nearest, some points reaching farther than others, and so blocks meet in planes; planes of its own
    then take off a block's edges."""

    turn: Floats  # from the world to the blocks' own space, where all of them are about 1 wide
    back: Floats
    first: Ints
    points: npt.NDArray[np.float32]  # X x Y x Z x 3
    reach: npt.NDArray[np.float32]
    kept: npt.NDArray[np.bool_]
    planes: npt.NDArray[np.float32]  # of each block, how many x 4: which way, and how far from its point
    deep: float  # how far in a block's own planes may cut
    tops: npt.NDArray[np.float32]  # of each block, a plane: which way, and how far from its point; what is over it is not there

    @classmethod
    def over(cls, low: Floats, high: Floats, size: Floats, loose: float, noise: np.random.Generator) -> _Blocks:
        about = noise.random() * math.pi
        lean = np.radians(noise.normal(size=2) * 2.5)
        turn = np.array(((math.cos(about), math.sin(about), 0.0), (-math.sin(about), math.cos(about), 0.0), (0.0, 0.0, 1.0)))
        turn = turn @ np.array(((1.0, 0.0, -lean[0]), (0.0, 1.0, -lean[1]), (lean[0], lean[1], 1.0)))
        turn = turn / size[:, None]
        corners = np.array([(x, y, z) for x in (low[0], high[0]) for y in (low[1], high[1]) for z in (low[2], high[2])]) @ turn.T
        first = np.floor(corners.min(axis=0)).astype(np.int64) - 2
        dims = np.ceil(corners.max(axis=0)).astype(np.int64) + 3 - first
        at = np.stack(np.meshgrid(*(np.arange(n, dtype=np.float64) for n in dims), indexing="ij"), axis=-1) + 0.5
        layer = np.arange(dims[2])
        at[..., 0] += 0.5 * (layer % 2) + 0.3 * noise.random(dims[2])  # each layer's joints beside those under it
        at[..., 1] += 0.5 * (layer // 2 % 2) + 0.3 * noise.random(dims[2])
        at[..., 2] += 0.9 * (noise.random(dims[2]) - 0.5)
        at += (noise.random(at.shape) - 0.5) * (0.3 + 0.7 * loose, 0.3 + 0.7 * loose, 0.05 + 0.4 * loose)
        many = int(dims.prod())
        # Edges and corners are taken off at many slants, some hardly and some far; two more make a side aslant.
        ways = np.array([(x, y, z) for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1) if abs(x) + abs(y) + abs(z) > 1], dtype=np.float64)
        count = 5 + round(5 * loose)
        way = ways[noise.integers(len(ways), size=(many, count))] * (1.0 + 0.7 * (noise.random((many, count, 3)) - 0.5))
        way[:, :3] = noise.normal(size=(many, 3, 3)) * (1.0, 1.0, 0.35)
        way /= np.linalg.norm(way, axis=2)[..., None]
        far = 0.5 * np.abs(way).sum(axis=2) * (1.0 - (0.06 + 0.3 * loose) * noise.random((many, count)) ** 1.6)
        return cls(turn, np.linalg.inv(turn), first, at.astype(np.float32), (noise.random(many) ** 2 * 1.1 * loose).astype(np.float32),
                   np.zeros(tuple(dims), dtype=np.bool_), np.concatenate([way, far[..., None]], axis=2).astype(np.float32), 0.1 + 0.2 * loose,
                   np.tile(np.array((0.0, 0.0, 1.0, 9.0), dtype=np.float32), (many, 1)))

    def middles(self) -> Floats:
        return (self.points.reshape(-1, 3).astype(np.float64) + self.first) @ self.back.T

    def level(self, covered: Callable[[Floats], npt.NDArray[np.bool_]], noise: np.random.Generator) -> None:
        """Give blocks on which nothing stands a top to stand on. Between the four that would lie over it, a block ends in a point,
        and a cliff of those is a row of tents. One that is a thin slab, or stands on little, is a hat, and is taken away.
        ``covered``: whether places are in the rock."""
        whose = np.flatnonzero(self.kept)
        columns = np.array([(x, y) for x in (-0.3, 0.0, 0.3) for y in (-0.3, 0.0, 0.3)])
        heights = np.arange(-1.2, 1.25, 0.1)
        spots = np.array([(x, y, z) for x, y in columns for z in heights])
        points = self.points.reshape(-1, 3)[whose].astype(np.float64) + self.first
        places = ((points[:, None] + spots).reshape(-1, 3)) @ self.back.T
        own = (self.owner(places) == np.repeat(whose, len(spots))).reshape(len(whose), len(columns), -1)
        top, foot = np.where(own, heights, 0.0).max(axis=2), np.where(own, heights, 0.0).min(axis=2)  # how far each column of it goes

        def shut(off: Floats) -> Floats:
            at = np.column_stack([np.tile(columns, (len(whose), 1)), off.ravel()]).reshape(len(whose), -1, 3)
            return covered((points[:, None] + at).reshape(-1, 3) @ self.back.T).reshape(len(whose), -1).mean(axis=1)

        free, held = shut(top + 0.12) < 0.4, shut(foot - 0.12) > 0.4
        high = np.sort(top, axis=1)[:, len(columns) // 5]
        thin = free & ((high - np.median(foot, axis=1) < 0.5) | ~held)
        self.kept.reshape(-1)[whose[thin]] = False
        some, high = whose[free & ~thin], high[free & ~thin]
        way = np.column_stack([noise.normal(size=(len(some), 2)) * 0.07, np.ones(len(some))])
        self.tops[some] = np.column_stack([way, high])

    def owner(self, places: Floats) -> Ints:
        """The number of the block that each place belongs to, kept or not."""
        out = np.empty(len(places), dtype=np.int64)
        dims, points, reach = np.array(self.kept.shape), self.points.reshape(-1, 3), self.reach

        def found(here: slice) -> None:
            spots = (places[here] @ self.turn.T - self.first).astype(np.float32)
            index = _index(spots, _ROUND, dims)
            out[here] = index[np.arange(len(spots)), (((points[index] - spots[:, None]) ** 2).sum(axis=2) - reach[index]).argmin(axis=1)]

        _ = in_pieces(len(places), found, _AT_ONCE)
        return out

    def inside(self, places: Floats, *, whole_: bool = False) -> tuple[npt.NDArray[np.float32], Floats, Ints]:
        """How far within the blocks that are kept places are, in blocks' widths and below 0 outside; which way that grows, in the
        world; and the number of the kept block that is nearest. ``whole_``: as if nothing were taken off the blocks."""
        out, way, whose = np.empty(len(places), dtype=np.float32), np.zeros((len(places), 3)), np.zeros(len(places), dtype=np.int64)
        dims = np.array(self.kept.shape)
        points, kept = self.points.reshape(-1, 3), self.kept.ravel()
        # Where all blocks round a place are kept, or none is, there is no surface to be found.
        cells = np.stack(np.meshgrid(*(np.arange(n) for n in dims), indexing="ij"), axis=-1).reshape(-1, 3)
        round_ = np.zeros(len(cells), dtype=np.int64)
        for way_ in _ROUND:
            beside = np.clip(cells + way_, 0, dims - 1)
            round_ += self.kept[tuple(beside.T)]
        mixed = (round_ > 0) & (round_ < len(_ROUND))

        def found(piece: slice) -> None:
            spots = (places[piece] @ self.turn.T - self.first).astype(np.float32)
            own_cell = _index(spots, np.zeros((1, 3), dtype=np.int64), dims)[:, 0]
            out[piece] = np.where(round_[own_cell] > 0, 1.0, -1.0)
            ask = np.flatnonzero(mixed[own_cell])
            if not len(ask):
                return
            spots, here = spots[ask], ask + piece.start
            index = _index(spots, _ROUND, dims)
            far = ((points[index] - spots[:, None]) ** 2).sum(axis=2) - self.reach[index]
            own = kept[index]
            to_in, to_out = np.where(own, far, 1e6), np.where(own, 1e6, far)
            line = np.arange(len(spots))
            a, b = to_in.argmin(axis=1), to_out.argmin(axis=1)
            near, off, one, two = to_in[line, a], to_out[line, b], index[line, a], index[line, b]
            across = points[one] - points[two]
            apart = np.maximum(np.sqrt((across ** 2).sum(axis=1)), 1e-3)
            value = np.where(near > 1e5, -1.0, np.where(off > 1e5, 1.0, (off - near) / (2.0 * apart))).astype(np.float32)
            grows = across / apart[:, None]
            top = self.tops[one]
            flat = top[:, 3] - np.einsum("nk,nk->n", top[:, :3], spots - points[one])
            level = flat < value
            value, grows = np.where(level, flat, value), np.where(level[:, None], -top[:, :3], grows)
            if not whole_:
                planes = self.planes[one]
                cut = planes[..., 3] - np.einsum("npk,nk->np", planes[..., :3], spots - points[one])
                first = cut.argmin(axis=1)
                least = cut[line, first]
                floor = value - self.deep
                taken = np.maximum(least, floor) < value
                value = np.where(taken, np.maximum(least, floor), value)
                grows = np.where((taken & (least > floor))[:, None], -planes[line, first, :3], grows)
            grows = grows @ self.turn
            out[here], way[here], whose[here] = value, grows / np.maximum(np.linalg.norm(grows, axis=1), 1e-12)[:, None], one

        _ = in_pieces(len(places), found, _AT_ONCE)
        return out, way, whose


@dataclass(frozen=True)
class _Pile:
    """Blocks of one size."""

    blocks: _Blocks
    each: float  # metres of the blocks' own unit
    back: npt.NDArray[np.float32]  # blocks x 64: how far a bed stands back, in metres


@dataclass(frozen=True)
class _Flakes:
    """What came off the face of the rock in thin pieces: a great plane has shallow ones in it, each a little aslant, with a step
    along one side of it, or it is as blank as a wall."""

    blocks: _Blocks  # those that are kept are the ones that are gone
    unit: float  # metres of the blocks' own unit
    deep: npt.NDArray[np.float32]  # of each, how far in it goes at its middle, in metres, and how that changes along x, y and z
    most: float

    @classmethod
    def over(cls, low: Floats, high: Floats, slab: float, step: float, much: float, common: float, noise: np.random.Generator) -> _Flakes:
        size = slab * np.array((0.95, 0.85, 0.75))
        blocks = _Blocks.over(low - slab, high + slab, size, 0.6, noise)
        many, most = blocks.kept.size, max(slab * (0.06 + 0.16 * much), 2.5 * step)
        blocks.kept[...] = (noise.random(many) < (0.2 + 0.35 * much) * (1.0 - common)).reshape(blocks.kept.shape)
        slope = noise.normal(size=(many, 3))
        slope *= (most / (0.55 * slab) * (0.4 + 0.6 * noise.random(many)) / np.linalg.norm(slope, axis=1))[:, None]
        return cls(blocks, float(size.min()), np.column_stack([most * (0.15 + 0.45 * noise.random(many)), slope]).astype(np.float32), most)

    def taken(self, places: Floats, depth: npt.NDArray[np.float32], way: Floats) -> None:
        """Take them out of how far within the rock places are, and of which way that grows."""
        near = np.flatnonzero((depth > -self.unit) & (depth < 1.5 * self.most + self.unit))
        if not len(near):
            return
        at, own = places[near], depth[near].astype(np.float64)
        within, grows, one = self.blocks.inside(at, whole_=True)
        middle = (self.blocks.points.reshape(-1, 3)[one].astype(np.float64) + self.blocks.first) @ self.blocks.back.T
        slope = self.deep[one, 1:].astype(np.float64)
        far = self.deep[one, 0] + np.einsum("nk,nk->n", at - middle, slope)
        shut = far <= 0.0
        floor, wall = own - np.minimum(far, self.most), -self.unit * within.astype(np.float64)
        cut = np.maximum(floor, wall)
        here = way[near]
        less = (cut < own) & ~shut & (here[:, 2] < 0.7)  # what one stands on stays level
        on_floor = (less & (floor >= wall))[:, None]
        aslant = here - np.where(far[:, None] < self.most, slope, 0.0)
        aslant /= np.maximum(np.linalg.norm(aslant, axis=1), 1e-9)[:, None]
        way[near] = np.where(on_floor, aslant, np.where(less[:, None], -grows, here))
        depth[near] = np.where(less, cut, own)


@dataclass(frozen=True)
class _Broken:
    """Blocks as weather leaves them: some in beds that stand out more and less, and corners from which pieces are gone."""

    piles: list[_Pile]
    flakes: _Flakes
    pieces: _Blocks | None
    small: float  # metres of the pieces' own unit
    level: Floats  # which way is up through the beds, and the heights of their feet
    feet: Floats

    def _beds(self, pile: _Pile, places: Floats) -> tuple[npt.NDArray[np.float32], Floats]:
        out, way, one = pile.blocks.inside(places)
        out *= np.float32(pile.each)
        near = np.flatnonzero(np.abs(out) < 2.5 * float(pile.back.max()) + self.small)
        at, own, height = out[near].astype(np.float64), one[near], places[near] @ self.level
        bed = np.clip(np.searchsorted(self.feet, height, side="right") - 1, 1, len(self.feet) - 3)
        value, grows = at - pile.back[own, bed & 63], way[near]
        for step, off in ((1, self.feet[bed + 1] - height), (-1, height - self.feet[bed])):
            beside = at - pile.back[own, (bed + step) & 63]
            ledge, notch = np.minimum(beside, -off), np.maximum(beside, off)  # what the next bed adds, and what it leaves bare
            more, less = ledge > value, notch < value
            flat = np.where(more, -off < beside, off > beside)
            grows = np.where(((more | less) & flat)[:, None], np.where(more, step, -step)[:, None] * self.level, grows)
            value = np.where(more, ledge, np.where(less, notch, value))
        out[near], way[near] = value, grows
        return out, way

    def inside(self, places: Floats, by: list[npt.NDArray[np.bool_]] | None = None) -> tuple[npt.NDArray[np.float32], Floats]:
        """How far within the rock places are, in metres, and which way that grows. ``by``: for each pile, the places it is near."""
        out, way = np.full(len(places), -1e3, dtype=np.float32), np.zeros((len(places), 3))
        for k, pile in enumerate(self.piles):
            here = np.arange(len(places)) if by is None else np.flatnonzero(by[k])
            other, grows = self._beds(pile, places[here])
            more = other > out[here]
            out[here[more]], way[here[more]] = other[more], grows[more]
        self.flakes.taken(places, out, way)
        if self.pieces is not None:
            near = np.flatnonzero(out > -self.small)
            piece, grows, _one = self.pieces.inside(places[near])
            piece *= np.float32(self.small)
            less = piece < out[near]
            out[near[less]], way[near[less]] = piece[less], grows[less]
        return out, way


def _weathered(piled: list[tuple[_Blocks, float]], low: Floats, high: Floats, margin: Floats, slab: float, step: float, much: float, common: float,
               noise: np.random.Generator) -> _Broken:
    """Blocks with beds and broken corners. ``piled``: the blocks of each size, and how large they are; ``common``: how much
    hard and soft beds run on through all blocks, as strata do; ``step``: what is finer than that cannot be cut."""
    lean = np.radians(noise.normal(size=2) * 5.0)
    level = np.array((lean[0], lean[1], 1.0))
    level /= np.linalg.norm(level)
    reach = float(np.abs(level) @ np.maximum(np.abs(low), np.abs(high))) + slab
    feet = np.cumsum(np.maximum(slab * (0.13 + 0.34 * noise.random(max(8, round(2.0 * reach / (0.1 * slab)))) ** 1.5), 3.5 * step)) - reach
    much *= float(np.clip((np.min(high - low - 2.0 * margin) / slab - 1.0) / 1.5, 0.25, 1.0))  # a pillar would not stand
    through = np.where(noise.random(64) < 0.5, 0.0, slab * (0.08 + 0.2 * much) * (0.35 + 0.65 * noise.random(64)))
    piles: list[_Pile] = []
    for blocks, each in piled:
        many = blocks.kept.size
        back = np.where(noise.random((many, 64)) < 0.45, 0.0, slab * (0.05 + 0.17 * much) * noise.random((many, 64)) ** 0.5)
        back[noise.random(many) > (0.3 + 0.6 * much) / (1 + len(piles))] = 0.0  # a whole block now and then: the eye rests on it
        if common > 0.0:  # hard beds stand out as ribs, soft ones are worn back, everywhere at one height
            back = (1.0 - 0.75 * common) * back + common * through
        back = np.round(back / (1.8 * step)) * 1.8 * step  # a ledge less deep than two cells comes out as teeth
        piles.append(_Pile(blocks, each, back.astype(np.float32)))
    flakes = _Flakes.over(low, high, slab, step, much, common, noise)  # what has strata breaks along those instead

    def inside(places: Floats) -> tuple[Floats, Floats]:
        """How far within any of the blocks, in metres about, and which way that grows."""
        depth, grows = np.full(len(places), -np.inf), np.zeros((len(places), 3))
        for blocks, each in piled:
            value, way, _one = blocks.inside(places)
            stretch = np.linalg.norm(way @ blocks.back, axis=1)
            other = value * np.where(stretch > 0.0, stretch, each)  # deep in them it grows no way
            depth, grows = np.maximum(depth, other), np.where((other > depth)[:, None], way, grows)
        return depth, grows

    size = slab * np.array((0.55, 0.45, 0.3))
    pieces = _Blocks.over(low - slab, high + slab, size, 0.35, noise)
    pieces.kept[...] = True
    middles = pieces.middles()
    # On a plane, as much of a ball round a place lies outside as its depth says; where more does, there is an edge or a corner.
    ball = 0.6 * float(size.max())
    ways = np.array([(x, y, z) for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1) if (x, y, z) != (0, 0, 0)], dtype=np.float64)
    ways *= ball / np.linalg.norm(ways, axis=1)[:, None]
    depth = inside(middles)[0]
    near = np.flatnonzero(np.abs(depth) < ball)
    out = (inside((middles[near][:, None] + ways).reshape(-1, 3))[0] < 0.0).reshape(len(near), -1).mean(axis=1)
    corner = np.zeros(len(middles), dtype=np.bool_)
    corner[near] = (out - 0.5 * (1.0 - depth[near] / ball) > 0.14) & (depth[near] > -0.5 * ball)
    zone = noise_at(middles / (1.2 * slab), int(noise.integers(1 << 16))) > 0.62 - 0.24 * much
    gone = corner & zone & (noise.random(len(middles)) < 0.25 + 0.7 * much)
    pieces.kept.reshape(-1)[gone] = False
    pieces.planes[~(corner & zone), :, 3] = 9.0  # whole, and so nothing of them shows
    return _Broken(piles, flakes, pieces if gone.any() else None, 0.3 * slab, level, feet)


def _cragged(form: Surface, slab: float, step: float, much: float, steps: float, noise: np.random.Generator, way: Callable[..., tuple[npt.NDArray[np.float32], Floats, Crags]]) -> tuple[Floats, Ints]:
    """The solids of a form, with the walls they were drawn with: each parted along joints, or one worn mass."""
    grid, low, rock_ = way(form.positions, form.triangles, slab, step, much, steps, noise)
    places, quads = _skin(grid, low, step, rock_)
    # Nothing hangs in the air: of what is in one of the solids only the greatest piece is left.
    label, volume = _pieces(places, quads)
    owner = rock_.owner(places)
    order = np.argsort(volume[label])
    greatest = np.full(len(rock_.parts), -1, dtype=np.int64)
    greatest[owner[order]] = label[order]  # the last one written is the greatest
    used, index = np.unique(quads[np.isin(label[quads[:, 0]], greatest)], return_inverse=True)
    quads = index.reshape(-1, 4)
    return _without_teeth(places[used], quads), quads


def _skin(values: npt.NDArray[np.float32], low: Floats, step: float, blocks: _Broken | _Masses | _Heaped | Crags) -> tuple[Floats, Ints]:
    """The surface where a grid of values goes through 0, as quads; each corner is where the planes that pass its cell meet,
    so that edges are sharp."""
    inside = values > 0.0
    dims = np.array(values.shape) - 1
    total = sum(inside[x:x + dims[0], y:y + dims[1], z:z + dims[2]].astype(np.int8) for x in (0, 1) for y in (0, 1) for z in (0, 1))
    cells = np.argwhere((total > 0) & (total < 8))
    number_of = np.full(tuple(dims), -1, dtype=np.int64)
    number_of[tuple(cells.T)] = np.arange(len(cells))
    many = len(cells)
    met, summed = np.zeros(many), np.zeros((many, 3))
    square, side = np.zeros((many, 9)), np.zeros((many, 3))
    way = np.eye(3, dtype=np.int64)
    quads: list[Ints] = []
    for axis in range(3):
        one, two = (axis + 1) % 3, (axis + 2) % 3
        # The edges of the grid that the surface crosses: where, and which way it faces there.
        ahead, behind_ = [slice(1, -1)] * 3, [slice(1, -1)] * 3
        ahead[axis], behind_[axis] = slice(0, -1), slice(1, None)
        first, last = inside[tuple(ahead)], inside[tuple(behind_)]
        at = np.argwhere(first != last)
        offset = np.ones(3, dtype=np.int64)
        offset[axis] = 0
        at += offset
        p, q = values[tuple(at.T)].astype(np.float64), values[tuple((at + way[axis]).T)].astype(np.float64)
        share = p / (p - q)
        spots = at + share[:, None] * way[axis]
        _off, faces_to = blocks.inside(low + step * spots)
        ring = [at - way[one] - way[two], at - way[two], at, at - way[one]]
        corner = np.column_stack([number_of[tuple(entry.T)] for entry in ring])
        quads.append(np.where((p > 0.0)[:, None], corner, corner[:, ::-1]))
        level = np.einsum("nk,nk->n", faces_to, spots)
        for k in range(4):
            index = corner[:, k]
            met += np.bincount(index, minlength=many)
            for i in range(3):
                summed[:, i] += np.bincount(index, spots[:, i], many)
                side[:, i] += np.bincount(index, faces_to[:, i] * level, many)
                for j in range(3):
                    square[:, 3 * i + j] += np.bincount(index, faces_to[:, i] * faces_to[:, j], many)
    middle = summed / np.maximum(met, 1.0)[:, None]
    held = 0.03 * np.maximum(met, 1.0)  # what no plane says is left in the middle
    found = np.linalg.solve(square.reshape(-1, 3, 3) + held[:, None, None] * np.eye(3), (side + held[:, None] * middle)[..., None])[..., 0]
    places = low + step * np.clip(found, cells - 0.1, cells + 1.1)
    # Where more planes pass a cell than have one point in common, the corner is off all of them: such stand out as teeth.
    every = np.arange(many)
    for _again in range(3):
        off, faces_to = blocks.inside(places[every])
        wrong = np.abs(off) > 0.08 * step
        every = every[wrong]
        if not len(every):
            break
        moved = places[every] - off[wrong, None] * faces_to[wrong]
        places[every] = low + step * np.clip((moved - low) / step, cells[every] - 0.4, cells[every] + 1.4)
    return places, np.concatenate(quads)


def _without_teeth(places: Floats, quads: Ints) -> Floats:
    """The corners of a skin with its teeth taken down: where a step is less than a cell, the skin goes up and down it from one face to
    the next. Such a face looks another way than nearly all beside it, which none does at a sharp edge."""
    ends = np.concatenate([quads[:, [k, (k + 1) % 4]] for k in range(4)])
    ends.sort(axis=1)
    key = ends[:, 0] * len(places) + ends[:, 1]
    order = np.argsort(key, kind="stable")
    twice = np.flatnonzero(key[order][1:] == key[order][:-1])
    one, two = order[twice] % len(quads), order[twice + 1] % len(quads)
    lines = ends[order[twice]]
    around = np.maximum(np.bincount(lines.ravel(), minlength=len(places)), 1)
    places = places.copy()
    for _again in range(6):
        looks = np.cross(places[quads[:, 2]] - places[quads[:, 0]], places[quads[:, 3]] - places[quads[:, 1]])
        looks /= np.maximum(np.linalg.norm(looks, axis=1), 1e-12)[:, None]
        alike = np.einsum("nk,nk->n", looks[one], looks[two]) > 0.8
        alone = np.bincount(one[alike], minlength=len(quads)) + np.bincount(two[alike], minlength=len(quads)) < 2
        if not alone.any():
            break
        moved = np.unique(quads[alone])
        middle = np.stack([np.bincount(lines[:, 0], places[lines[:, 1], k], len(places)) + np.bincount(lines[:, 1], places[lines[:, 0], k], len(places))
                           for k in range(3)], axis=1) / around[:, None]
        places[moved] = 0.4 * places[moved] + 0.6 * middle[moved]
    return places


def _pieces(places: Floats, quads: Ints) -> tuple[Ints, Floats]:
    """Which piece of a skin each corner is of, and how much there is in each: below 0 for a hollow."""
    label = np.asarray(components(len(places), np.concatenate([quads[:, :2], quads[:, 1:3], quads[:, 2:]])), dtype=np.int64)
    a, b, c, d = (places[quads[:, k]] for k in range(4))
    return label, np.bincount(label[quads[:, 0]], np.einsum("nk,nk->n", a, np.cross(b, c) + np.cross(c, d)) / 6.0, len(places))


def _without_crumbs(places: Floats, quads: Ints, least: float) -> tuple[Floats, Ints]:
    """A skin without the small bits that float beside it, and without the hollows shut in it."""
    label, volume = _pieces(places, quads)
    quads = quads[volume[label[quads[:, 0]]] > max(min(least, 0.5 * float(volume.max())), 0.08 * float(volume.max()))]
    used, quads = np.unique(quads, return_inverse=True)
    return places[used], quads.reshape(-1, 4)


def _meshed(obj: bpy.types.Object, places: Floats, quads: Ints) -> bpy.types.Mesh:
    """A mesh of quads in an object's own space, with its materials."""
    old = cast(bpy.types.Mesh, obj.data)
    back = np.linalg.inv(np.array(cast(Any, obj.matrix_world), dtype=np.float64))
    made = bpy.data.meshes.new(old.name)
    made.vertices.add(len(places))
    made.vertices.foreach_set("co", cast(Any, (places @ back[:3, :3].T + back[:3, 3]).astype(np.float32).ravel()))
    made.loops.add(4 * len(quads))
    made.loops.foreach_set("vertex_index", cast(Any, quads.astype(np.int32).ravel()))
    made.polygons.add(len(quads))
    made.polygons.foreach_set("loop_start", cast(Any, np.arange(0, 4 * len(quads), 4, dtype=np.int32)))
    made.update(calc_edges=True)
    for material in old.materials:
        made.materials.append(material)
    return made


def _smooth(share: Floats) -> Floats:
    return share * share * (3.0 - 2.0 * share)


def _piled(form: Surface, low: Floats, high: Floats, size: Floats, slab: float, foot: float, much: float,
           carved: Callable[[Floats], Floats], noise: np.random.Generator, least: float = 0.55) -> tuple[_Blocks, npt.NDArray[np.bool_], npt.NDArray[np.bool_]]:
    """Blocks of a size all over a form, which of them are there, and which lie deep in it. ``carved``: how far in it is worn;
    ``least``: how much of a block has to lie in it."""
    blocks = _Blocks.over(low - slab, high + slab, size, much, noise)
    # A block is there when most of it lies in the form, so that the outline is as it was drawn; a few more stand out of it
    # or are gone, but none is thrown up on its top.
    every = 0.2 * float(size.min())
    grid = [np.arange(a - 0.6 * wide, b + 0.6 * wide, every) for a, b, wide in zip(low, high, size, strict=True)]
    spots = np.stack(np.meshgrid(*grid, indexing="ij"), axis=-1).reshape(-1, 3)
    spots += (noise.random(spots.shape) - 0.5) * every
    owner = blocks.owner(spots)
    spots[:, 2] = np.maximum(spots[:, 2], foot + 0.02 * float(high[2] - low[2]))  # it goes on down for a little under its foot
    away = spots[:, :2] - 0.5 * (low + high)[:2]  # what is worn away lies outside: places are looked for farther out
    away /= np.maximum(np.linalg.norm(away, axis=1), 1e-9)[:, None]
    many = blocks.kept.size

    def share_in(at: Floats) -> Floats:
        near = ((at > low) & (at < high)).all(axis=1)
        return np.bincount(owner[near], _is_in(form, at[near]), many) / np.maximum(np.bincount(owner, minlength=many), 1)

    air = share_in(spots) < 0.3  # of the form itself: what is worn away there does not hold what is over it
    spots[:, :2] += away * carved(spots)[:, None]
    share = share_in(spots)
    spots[:, :2] += 0.8 * slab * away
    deep = share_in(spots) > 0.9
    wild = (0.1 + 0.35 * much) * (noise.random(many) - 0.55)
    high_up = blocks.middles()[:, 2]
    wild = np.where(high_up > high[2] - 0.6 * size[2], np.minimum(wild, 0.0), wild)
    kept = share + np.where(high_up < foot + max(0.8 * float(size[2]), 1.3 * slab), 0.2, wild) > least  # none is missing at its foot: it has to stand
    return blocks, _held(owner.reshape([len(entry) for entry in grid]), kept, int((grid[2] < foot).sum()) + 1, air), deep


def _held(owner: Ints, kept: npt.NDArray[np.bool_], ground: int, air: npt.NDArray[np.bool_]) -> npt.NDArray[np.bool_]:
    """The blocks that stay where they are: what lies under a block, and less than half as much what is beside it, holds it, and one that too
    little of holds is taken away whole, and then what it held. ``owner``: the block at each place of a grid, ``ground`` layers of
    which are under the foot; what reaches down there stands. ``air``: blocks that lie outside the form: what is over those was
    drawn so, as an arch or an overhang, and stands as well."""
    many = len(kept)
    under = (owner[:, :, 1:] != owner[:, :, :-1]).nonzero()
    above, below = owner[:, :, 1:][under], owner[:, :, :-1][under]
    stands = np.bincount(owner[:, :, :ground].ravel(), minlength=many) > 0
    beside = [(a[a != b], b[a != b]) for a, b in ((owner[1:], owner[:-1]), (owner[:, 1:], owner[:, :-1]))]
    one, two = np.concatenate([part for a, b in beside for part in (a, b)]), np.concatenate([part for a, b in beside for part in (b, a)])
    foot, sides = np.maximum(np.bincount(above, minlength=many), 1), np.maximum(np.bincount(one, minlength=many), 1)
    kept = kept.copy()
    for _ in range(owner.shape[2]):
        hold = np.bincount(above, kept[below] | air[below], many) / foot + _BESIDE * np.bincount(one, kept[two], many) / sides
        falls = kept & ~stands & (hold < _HOLD)
        if not falls.any():
            break
        kept &= ~falls
    # And what touches nothing that stands, or no more than by a corner, hangs in the air.
    ends = np.concatenate([np.column_stack([above, below]), np.column_stack([one, two])]).astype(np.int64)
    ends = ends[kept[ends].all(axis=1)]
    touching, much = np.unique(ends[:, 0] * many + ends[:, 1], return_counts=True)
    links = np.column_stack([touching // many, touching % many])
    broad = np.bincount(owner.ravel(), minlength=many) ** (2.0 / 3.0)
    piece = np.asarray(components(many, links[much > 0.15 * np.minimum(broad[links[:, 0]], broad[links[:, 1]])]), dtype=np.int64)
    whole_ = np.zeros(int(piece.max(initial=0)) + 1, dtype=np.bool_)
    whole_[piece[kept & stands]] = True
    return kept & whole_[piece]


def _hewn(form: Surface, slab: float, step: float, much: float, steps: float, common: float, noise: np.random.Generator) -> tuple[Floats, Ints]:
    """A form as a pile of blocks of rock, their edges broken off here and there: places and quads, in the world."""
    low, high = form.positions.min(axis=0), form.positions.max(axis=0)
    size = slab * np.array((1.0, 0.85, 1.9 - 1.25 * steps))
    size[2] = min(size[2], 0.55 * float(high[2] - low[2]))  # a boulder lies, it is no column
    foot = float(low[2])
    across = float(np.min(high - low)) / slab  # how many blocks: a boulder has no gullies
    carve = slab * (0.5 + 1.2 * much) * float(np.clip((across - 2.5) / 2.0, 0.0, 1.0))
    seed = int(noise.integers(1 << 16))

    def gullies(places: Floats) -> Floats:
        """How worn a cliff is at some places: bands that run down it."""
        found = noise_at(places / (slab * np.array((1.7, 1.7, 8.0))), seed)
        found = _smooth(np.clip((found - 0.52) / 0.13, 0.0, 1.0)) * min(carve / slab, 1.0)
        return found * np.clip((places[:, 2] - foot) / (1.6 * slab), 0.15, 1.0)  # what falls down them lies at their foot

    blocks, kept, deep = _piled(form, low, high, size, slab, foot, much, lambda at: carve * gullies(at), noise)
    for _try in range(4):
        if int(kept.sum()) >= 6:
            break
        size = size * 0.72  # so few blocks have no form
        blocks, kept, deep = _piled(form, low, high, size, slab, foot, much, lambda at: carve * gullies(at), noise)
    piled = [(blocks, float(size.min()))]
    margin = 0.95 * size
    # A cliff of blocks all of one size looks built: its buttresses are of great ones, and its gullies are full of small ones.
    middles = blocks.middles()
    worn = gullies(middles)
    for wide, there in ((_GREAT, worn < 0.1), (_SMALL, worn > 0.3)):
        own = np.minimum(size * wide, 0.8 * (high - low))
        if carve <= 0.0 or not (kept & there).any():
            continue
        others, held, _deep = _piled(form, low, high, own, slab, foot, 0.5 * much, lambda at: carve * gullies(at), noise, 0.75 if wide is _GREAT else 0.55)
        at = gullies(others.middles())
        held &= (at < 0.1) & (noise.random(len(held)) < 0.9) if wide is _GREAT else at > 0.15
        if held.any():
            others.kept[...] = held.reshape(others.kept.shape)
            lower = middles - (0.0, 0.0, 0.5 * size[2])  # they take the others' place, but for what they stand on
            kept = kept & (deep | ~there | (np.minimum(others.inside(middles, whole_=True)[0], others.inside(lower, whole_=True)[0]) < 0.0))
            piled.append((others, float(own.min())))
    blocks.kept[...] = kept.reshape(blocks.kept.shape)

    def covered(places: Floats) -> npt.NDArray[np.bool_]:
        return np.any([places[:, 2] < foot, *(pile.inside(places, whole_=True)[0] > 0.0 for pile, _wide in piled)], axis=0)

    for _again in range(3):
        for pile, _wide in piled:
            pile.level(covered, noise)
    low, high = low - margin, high + margin
    low[2] = foot - 0.3 * slab
    dims = np.ceil((high - low) / step).astype(np.int64) + 1

    # First roughly, then finely where the surface may be: near where the blocks end, and as deep as a cut goes.
    coarse = 4
    few = -(-dims // coarse) + 1
    rough_at = np.stack(np.meshgrid(*(np.arange(n) for n in few), indexing="ij"), axis=-1).reshape(-1, 3)
    known = [np.repeat(np.repeat(np.repeat((pile.inside(low + (rough_at * coarse + 1.5) * step, whole_=True)[0] * wide).reshape(tuple(few)),
                                           coarse, 0), coarse, 1), coarse, 2)[:dims[0], :dims[1], :dims[2]] for pile, wide in piled]
    values = np.max(known, axis=0)
    deep_in = np.any([far > 3.5 * step + max(pile.deep * wide + 0.25 * slab, 0.45 * slab) for far, (pile, wide) in zip(known, piled, strict=True)], axis=0)
    fine = np.argwhere((values > -3.5 * step) & ~deep_in)
    here = tuple(fine.T)
    broken = _weathered(piled, low, high, margin, slab, step, much, common, noise)
    values[here] = broken.inside(low + fine * step, [far[here] > -3.5 * step for far in known])[0]
    values[[0, -1]] = values[:, [0, -1]] = values[:, :, [0, -1]] = -1.0
    return _skin(values, low, step, broken)


@dataclass(frozen=True)
class _Masses:
    """A boulder: one or a few great pieces that lie in one another, each within planes, with corners gone that planes bound as well."""

    bodies: list[tuple[Floats, Floats]]  # of each, which way its planes face, and how far out they are
    gone: list[tuple[Floats, Floats]]  # what is beyond all of a corner's planes is not there

    def inside(self, places: Floats) -> tuple[npt.NDArray[np.float32], Floats]:
        """How far within the boulder places are, in metres, and which way that grows."""
        out, way = np.full(len(places), -np.inf), np.zeros((len(places), 3))
        for faces, far in self.bodies:
            depth = far - places @ faces.T
            nearest = depth.argmin(axis=1)
            least = depth[np.arange(len(places)), nearest]
            more = least > out
            out[more], way[more] = least[more], -faces[nearest[more]]
        for faces, far in self.gone:
            depth = far - places @ faces.T
            nearest = depth.argmax(axis=1)
            most = depth[np.arange(len(places)), nearest]
            less = most < out
            out[less], way[less] = most[less], -faces[nearest[less]]
        return out.astype(np.float32), way


def _facing(round_: Floats, up: Floats) -> Floats:
    """Ways so many radians round and so many up."""
    return np.column_stack([np.cos(round_) * np.cos(up), np.sin(round_) * np.cos(up), np.sin(up)])


def _boulder(form: Surface, step: float, much: float, steps: float, noise: np.random.Generator) -> tuple[Floats, Ints]:
    """A form as one boulder: a few broad sides, shoulders aslant, a flat top that leans, a foot that draws in, and ledges where
    pieces are gone. A long one is two or three of them that lie in one another, for one alone would be a loaf."""
    low, high = form.positions.min(axis=0), form.positions.max(axis=0)
    span = high - low
    along = 0 if span[0] >= span[1] else 1
    aspect = float(span[along] / span[1 - along])
    count = 1 + int(aspect > 1.35) + int(aspect > 2.1)

    def between(least: float, most: float, many: int) -> Floats:
        return least + (most - least) * noise.random(many)

    bodies: list[tuple[Floats, Floats]] = []
    gone: list[tuple[Floats, Floats]] = []
    for k in range(count):
        points = form.positions
        if count > 1:  # its own share of the length, and not as high as the greatest of them
            wide = span[along] * (0.78 if count == 2 else 0.6)
            start = low[along] + (span[along] - wide) * k / (count - 1)
            points = points[(points[:, along] >= start) & (points[:, along] <= start + wide)]
            if len(points) < 4:
                continue
        lower = 1.0 if k == count // 2 else float(noise.uniform(0.6, 0.85))
        sides, shoulders, feet = 5 + round(2 * much), 4, 4
        first = noise.random(3) * 2.0 * math.pi
        rounds = [first[j] + (np.arange(many) + 0.75 * (noise.random(many) - 0.5)) * 2.0 * math.pi / many for j, many in enumerate((sides, shoulders, feet))]
        faces = np.concatenate([_facing(between(0.0, 2.0 * math.pi, 2), between(1.2, 1.5, 2)), _facing(rounds[0], between(-0.08, 0.22, sides)),
                                _facing(rounds[1], between(0.55, 0.95, shoulders)), _facing(rounds[2], between(-0.6, -0.35, feet)), np.array([(0.0, 0.0, -1.0)])])
        centre = np.array((*(0.5 * (points.min(axis=0) + points.max(axis=0)))[:2], low[2]))
        reach = ((points - centre) @ faces.T).max(axis=0)
        taken = np.concatenate([between(0.0, 0.1, 2), between(0.0, 0.05 + 0.16 * much, sides), between(-0.02, 0.1 + 0.12 * much, shoulders), between(0.0, 0.1, feet), np.zeros(1)])
        reach *= 1.0 - taken
        reach[faces[:, 2] > 0.5] *= lower
        body = faces, reach + faces @ centre
        bodies.append(body)
        # Ledges, one above the other: beyond a side a piece is gone all along it, down to a bed.
        turned, many = float(noise.uniform(0.0, 2.0 * math.pi)), round((0.5 + 2.4 * steps) * (0.6 + 0.6 * noise.random()))
        for ledge in range(many):
            turned += float(noise.uniform(1.2, 2.6))
            bound = np.concatenate([_facing(np.array([turned]), between(-0.02, 0.25, 1)), _facing(between(0.0, 2.0 * math.pi, 1), between(1.38, 1.54, 1))])
            far = ((points - centre) @ bound.T).max(axis=0) * (float(noise.uniform(0.42, 0.78)), lower * (0.25 + 0.55 * (ledge + noise.random()) / many))
            gone.append((bound, far + bound @ centre))
    margin = np.full(3, 3.37 * step)  # no plane on the grid's own places, where in and out are one
    low, high = low - margin, high + margin
    dims = np.ceil((high - low) / step).astype(np.int64) + 1
    rock_ = _Masses(bodies, gone)
    values = np.empty(int(dims.prod()), dtype=np.float32)

    def fill(piece: slice) -> None:
        at = np.stack(np.unravel_index(np.arange(piece.start, min(piece.stop, len(values))), tuple(dims)), axis=-1)
        values[piece] = rock_.inside(low + at * step)[0]

    _ = in_pieces(len(values), fill, 4 * _AT_ONCE)
    grid = values.reshape(tuple(dims))
    grid[[0, -1]] = grid[:, [0, -1]] = grid[:, :, [0, -1]] = -1.0
    return _skin(grid, low, step, rock_)


@dataclass(frozen=True)
class _Mass:
    """One of the masses of a cliff: what lies within all its planes, but for pieces that are gone from its corners."""

    faces: Floats
    far: Floats
    gone: list[tuple[Floats, Floats]]
    low: Floats
    high: Floats

    def inside(self, places: Floats, soft: float) -> tuple[Floats, Floats]:
        """How far within it places are, and which way that grows; its edges are worn round, ``soft`` metres wide."""
        depth = self.far - places @ self.faces.T
        least = depth.min(axis=1)
        share = np.exp(-(depth - least[:, None]) / soft)
        total = share.sum(axis=1)
        off, way = least - soft * np.log(total), -(share @ self.faces) / total[:, None]
        for faces, far in self.gone:
            left = far - places @ faces.T
            nearest = left.argmax(axis=1)
            most = left[np.arange(len(places)), nearest]
            less = most < off
            off[less], way[less] = most[less], -faces[nearest[less]]
        return off, way


@dataclass(frozen=True)
class _Laid:
    """Beds that run through a cliff at one height, thick and thin, as hard and soft ones wear: each stands out or back as a whole,
    in some places more than in others."""

    much: float  # metres
    thick: float
    edge: float  # metres over which one goes over into the next
    slab: float
    seed: int

    def out(self, places: Floats) -> tuple[Floats, Floats]:
        """How far the rock stands out at places, in metres, and how fast that grows upwards."""
        flat = np.column_stack([places[:, :2] / (1.6 * self.slab), np.zeros(len(places))])
        lean = 0.07 * places[:, 0] - 0.05 * places[:, 1] + 0.5 * self.thick * (noise_at(flat, self.seed) - 0.5)
        level = (places[:, 2] + lean) / self.thick
        stretch = 1.6 * (noise_at(np.column_stack([np.zeros((len(level), 2)), 0.55 * level]), self.seed + 1) - 0.5)
        level += stretch
        bed = np.floor(level)
        proud = np.random.default_rng(self.seed).uniform(-1.0, 0.0, 512)
        proud[::2] = 0.35 * proud[::2]  # hard ones and soft ones, by turns
        own, over = proud[bed.astype(np.int64) & 511], proud[(bed.astype(np.int64) + 1) & 511]
        near = np.clip((level - bed - 1.0) * self.thick / self.edge + 1.0, 0.0, 1.0)
        shown = np.clip(3.2 * noise_at(places / (self.slab * np.array((2.4, 2.4, 1.5))), self.seed + 2) - 1.05, 0.0, 1.0)
        return self.much * shown * (own + (over - own) * near), self.much * shown * (over - own) / self.edge * ((near > 0.0) & (near < 1.0))


@dataclass(frozen=True)
class _Heaped:
    """A cliff of masses that lie in one another, and the beds that run through all of them."""

    masses: list[_Mass]
    soft: float
    laid: _Laid | None = None

    def inside(self, places: Floats) -> tuple[npt.NDArray[np.float32], Floats]:
        out, way = self._massive(places)
        if self.laid is not None:
            more, grows = self.laid.out(places)
            way = way + np.column_stack([np.zeros((len(places), 2)), grows])
            long_ = np.linalg.norm(way, axis=1)
            return ((out + more) / long_).astype(np.float32), way / long_[:, None]
        return out.astype(np.float32), way

    def _massive(self, places: Floats) -> tuple[Floats, Floats]:
        out, way = np.full(len(places), -1e3), np.zeros((len(places), 3))
        way[:, 2] = 1.0

        def look(piece: slice) -> None:
            # Places that follow one another lie close together, so most of the masses are out of reach of a piece as a whole.
            some, far, faces = places[piece], out[piece], way[piece]
            first, last = some.min(axis=0), some.max(axis=0)
            for mass in self.masses:
                if (mass.low >= last).any() or (mass.high <= first).any():
                    continue
                here = np.flatnonzero(((some > mass.low) & (some < mass.high)).all(axis=1))
                if not len(here):
                    continue
                off, faced = mass.inside(some[here], self.soft)
                more = off > far[here]
                far[here[more]], faces[here[more]] = off[more], faced[more]

        _ = in_pieces(len(places), look, _AT_ONCE)
        return out, way / np.maximum(np.linalg.norm(way, axis=1), 1e-9)[:, None]


def _wedged(rock_: _Heaped, slab: float, much: float, many: int, foot: float, top: float, noise: np.random.Generator) -> list[_Mass]:
    """Small stones where one mass of a cliff meets another: most lie on a ledge against the wall behind it, two or three together;
    some stick in the joint. None stands out over the top of the form."""
    masses = rock_.masses
    out: list[_Mass] = []
    for _try in range(12 * many):
        if len(out) >= many or len(masses) < 2:
            break
        one = masses[int(noise.integers(len(masses)))]
        beside = [other for other in masses if other is not one and (other.low < one.high).all() and (other.high > one.low).all()]
        if not beside:
            continue
        other = beside[int(noise.integers(len(beside)))]
        spot = (np.maximum(one.low, other.low) + noise.random(3) * (np.minimum(one.high, other.high) - np.maximum(one.low, other.low)))[None]
        faced = [np.zeros((1, 3))] * 2
        for _turn in range(8):  # on to the line where the two skins cross
            for k, mass in enumerate((one, other)):
                off, faced[k] = mass.inside(spot, rock_.soft)
                spot = spot - off[:, None] * faced[k] / np.maximum(np.linalg.norm(faced[k], axis=1), 1e-9)[:, None]
        if spot[0, 2] < foot + 0.2 * slab or abs(float(rock_.inside(spot)[0][0])) > 0.12 * slab:
            continue
        ways = np.concatenate(faced)
        ways /= np.maximum(np.linalg.norm(ways, axis=1), 1e-9)[:, None]
        floor, wall = (ways[0], ways[1]) if ways[0, 2] < ways[1, 2] else (ways[1], ways[0])  # both point into the rock
        ledge = floor[2] < -0.6 and abs(float(wall[2])) < 0.6
        if float(floor @ wall) > 0.45 or (not ledge and noise.random() < 0.8):
            continue
        wide = slab * float(noise.uniform(0.28, 0.62))
        # Something bears it, and something is behind it.
        if (rock_.inside(spot + np.stack([0.3 * wide * floor - 0.3 * wide * wall, 0.35 * wide * wall]))[0] < 0.0).any():
            continue
        along = np.cross(faced[0][0], faced[1][0])
        along /= max(float(np.linalg.norm(along)), 1e-9)
        for k in range(1 + int(noise.random() < 0.6) + int(noise.random() < 0.35)):
            sides, shoulders = 4 + int(noise.random() < 0.5 + 0.4 * much), 3
            rounds = [noise.random() * 6.3 + (np.arange(n) + 0.6 * (noise.random(n) - 0.5)) * 2.0 * math.pi / n for n in (sides, shoulders)]
            faces = np.concatenate([_facing(np.array([noise.random() * 6.3]), noise.uniform(1.2, 1.5, 1)), _facing(rounds[0], noise.uniform(-0.05, 0.25, sides)),
                                    _facing(rounds[1], noise.uniform(0.5, 0.95, shoulders)), np.array([(0.0, 0.0, -1.0)])])
            tall = wide * float(noise.uniform(0.7, 1.3))
            reach = np.concatenate([[0.5 * tall], 0.5 * wide * noise.uniform(0.7, 1.1, sides), 0.5 * (wide * 0.6 + tall * 0.55) * noise.uniform(0.85, 1.15, shoulders), [0.6 * tall]])
            middle = spot[0] + (0.0, 0.0, 0.18 * tall if ledge else 0.0) - 0.15 * wide * wall
            if middle[2] + 0.5 * tall > top:
                break
            out.append(_Mass(faces, reach + faces @ middle, [], middle - 1.1 * max(wide, tall), middle + 1.1 * max(wide, tall)))
            spot = spot + along * wide * float(noise.uniform(0.7, 1.0))
            wide *= float(noise.uniform(0.5, 0.8))
    return out


def _massed(form: Surface, slab: float, step: float, much: float, steps: float, common: float, noise: np.random.Generator) -> tuple[Floats, Ints]:
    """A form as great masses, each a few broad planes with worn edges, and lesser ones between and before them: every one is
    what a part of the form comes to when only few planes may bound it, and so together they keep its outline. Small stones lie on
    their ledges and in their joints, and beds may run through all of them."""
    low, high = form.positions.min(axis=0), form.positions.max(axis=0)
    skin = form.positions
    normals = form.normals(np.arange(len(form.triangles)))
    first = np.zeros(len(skin), dtype=np.int64)
    first[form.triangles.ravel()] = np.repeat(np.arange(len(form.triangles)), 3)
    normals = normals[first]
    net = 0.32 * slab
    grid = np.stack(np.meshgrid(*(np.arange(a - 1.5 * net, b + 2.0 * net, net) for a, b in zip(low, high, strict=True)), indexing="ij"), axis=-1).reshape(-1, 3)
    grid = grid[grid[:, 2] > low[2]]
    within = _is_in(form, grid)
    filled, empty = np.concatenate([skin, grid[within]]), grid[~within]
    soft = max(0.2 * step, 0.003 * slab)
    masses: list[_Mass] = []

    def between(least: float, most: float, many: int) -> Floats:
        return least + (most - least) * noise.random(many)

    def mass(middle: Floats, normal: Floats, wide: float, tall: float) -> _Mass | None:
        about = noise.random() * math.pi
        turn = np.array(((math.cos(about), math.sin(about), 0.0), (-math.sin(about), math.cos(about), 0.0), (0.0, 0.0, 1.0)))
        middle = middle - 0.22 * wide * normal * (1.0, 1.0, 0.6)
        half = np.array((0.5 * wide, 0.5 * wide * noise.uniform(0.75, 1.1), 0.5 * tall))
        foot, top = middle[2] - half[2], middle[2] + half[2]
        if foot < low[2] + 0.6 * wide:
            foot = low[2] - 1.0
        off = (filled - middle) @ turn.T
        own = filled[(np.abs(off[:, :2]) < half[:2]).all(axis=1) & (filled[:, 2] > foot) & (filled[:, 2] < top)]
        if len(own) < 8:
            return None
        # Four or five sides, broad and narrow ones; more, and all alike, make a pillar of it.
        sides, shoulders, feet = 4 + round(1.6 * much * noise.random()), 3, 3
        rounds = [noise.random() * 6.3 + (np.arange(many) + 0.95 * (noise.random(many) - 0.5)) * 2.0 * math.pi / many for many in (sides, shoulders, feet)]
        faces = np.concatenate([_facing(between(0.0, 6.3, 2), between(1.22, 1.52, 2)), _facing(rounds[0], between(-0.08, 0.34, sides)),
                                _facing(rounds[1], between(0.45, 0.95, shoulders)), _facing(rounds[2], between(-0.8, -0.45, feet)), np.array([(0.0, 0.0, -1.0)])])
        centre = np.array((*own.mean(axis=0)[:2], own[:, 2].min()))
        reach = ((own - centre) @ faces.T).max(axis=0)
        span = own.max(axis=0) - own.min(axis=0)
        cut = float(min(span[0], span[1], span[2]))
        reach -= cut * np.concatenate([between(0.0, 0.05, 2), between(0.0, 0.06 + 0.12 * much, sides), (0.12 + 0.5 * much) * noise.random(shoulders) ** 3,
                                       between(0.0, 0.1, feet), np.full(1, -0.2 * cut if foot < low[2] else 0.0)])
        # A corner between two sides that no rock of the form fills is cut off, or it stands out of the outline as a spike.
        turned = np.sort(rounds[0] % (2.0 * math.pi))
        corners = _facing(turned + 0.5 * (np.diff(turned, append=turned[0] + 2.0 * math.pi)), np.full(sides, 0.1))
        faces, reach = np.concatenate([faces, corners]), np.concatenate([reach, ((own - centre) @ corners.T).max(axis=0) + 0.1 * cut])
        # Its edges broke off in chips, wide and narrow ones: planes that lie over an edge between two others, aslant.
        pairs = noise.integers(2 + sides + shoulders, size=(round((3 + 9 * much) * noise.uniform(0.6, 1.2)), 2))
        over = faces[pairs[:, 0]] + faces[pairs[:, 1]] * noise.uniform(0.5, 1.6, (len(pairs), 1)) + 0.25 * noise.normal(size=(len(pairs), 3))
        over = over[np.linalg.norm(over, axis=1) > 0.8]
        over /= np.linalg.norm(over, axis=1)[:, None]
        corners = own - centre
        within_ = corners[(corners @ faces.T <= reach).all(axis=1)]
        if len(within_) and len(over):
            chipped = (within_ @ over.T).max(axis=0) - cut * (0.015 + 0.10 * noise.random(len(over)) ** 2)
            faces, reach = np.concatenate([faces, over]), np.concatenate([reach, chipped])
        gone: list[tuple[Floats, Floats]] = []
        for _ledge in range(int(noise.random() < 0.35 + 0.5 * steps) + int(noise.random() < steps - 0.2)):
            # Where a piece fell off a corner there is a bed below and a wall behind.
            bound = np.concatenate([_facing(noise.random(1) * 6.3, between(0.0, 0.24, 1)), _facing(noise.random(1) * 6.3, between(1.3, 1.52, 1))])
            far = ((own - centre) @ bound.T).max(axis=0) * (float(noise.uniform(0.45, 0.8)), float(noise.uniform(0.45, 0.85)))
            gone.append((bound, far + bound @ centre))
        room = np.array((0.35 * wide, 0.35 * wide, 0.12 * tall))
        box = own.min(axis=0) - room, own.max(axis=0) + room
        walls = np.concatenate([np.eye(3), -np.eye(3)])
        return _Mass(np.concatenate([faces, walls]), np.concatenate([reach + faces @ centre, box[1] - soft * 3.0, -box[0] - soft * 3.0]), gone, *box)

    # Great ones first; then lesser ones where the form is not yet filled, and a few that stand before the others.
    open_ = np.ones(len(skin), dtype=np.bool_)
    middles = np.zeros((0, 3))
    for least, most, left, spare in ((2.2, 3.0, 0.25, 0.10), (1.2, 1.8, 0.08, 0.14), (0.7, 1.0, 0.02, 0.3)):
        tries = 0
        while open_.mean() > left and tries < 90 and len(masses) < 160:
            tries += 1
            free = np.flatnonzero(open_)
            some = free[noise.integers(len(free), size=12)]
            far = np.full(len(some), 1.0) if not len(middles) else np.linalg.norm((skin[some][:, None] - middles[None]) * (1.0, 1.0, 0.6), axis=2).min(axis=1)
            chosen = int(some[far.argmax()])
            wide = slab * noise.uniform(least, most)
            made = mass(skin[chosen], normals[chosen], wide, wide * noise.uniform(1.0, 1.5) * (1.9 - 1.1 * steps))
            if made is None:
                open_[chosen] = False
                continue
            # What bulges out of the form would fill the steps of its outline.
            out = empty[(empty > made.low).all(axis=1) & (empty < made.high).all(axis=1)]
            if len(out) and (made.inside(out, soft)[0] > 0.25 * net).sum() * net ** 3 > spare * wide ** 2 * min(1.5 * wide, high[2] - low[2]):
                continue
            open_[chosen] = False
            masses.append(made)
            middles = np.concatenate([middles, skin[[chosen]]])
            still = np.flatnonzero(open_ & (skin > made.low).all(axis=1) & (skin < made.high).all(axis=1))
            if len(still):
                open_[still[made.inside(skin[still], soft)[0] > -0.16 * slab]] = False
    one_, two, three = (form.positions[form.triangles[:, k]] for k in range(3))
    area = 0.5 * float(np.linalg.norm(np.cross(two - one_, three - one_), axis=1).sum())
    masses += _wedged(_Heaped(masses, soft), slab, much, round(min(0.55 * much * area / slab ** 2, 240)), float(low[2]), float(high[2]), noise)
    laid = None if common <= 0.0 else _Laid(0.34 * common * slab, 0.55 * slab, 0.8 * step, slab, int(noise.integers(1 << 16)))
    rock_ = _Heaped(masses, soft, laid)
    low, high = np.minimum(low, np.min([one.low for one in masses], axis=0)), np.maximum(high, np.max([one.high for one in masses], axis=0))
    low[2] = form.positions[:, 2].min()
    margin = np.full(3, 2.37 * step)
    low, high = low - margin, high + margin
    dims = np.ceil((high - low) / step).astype(np.int64) + 1
    grid_ = np.full(tuple(dims), -1.0, dtype=np.float32)

    def fill(one: _Mass) -> tuple[tuple[slice, ...], npt.NDArray[np.float32]]:
        begin, end = np.maximum(np.floor((one.low - low) / step).astype(int), 0), np.minimum(np.ceil((one.high - low) / step).astype(int) + 1, dims)
        lines = [low[k] + step * np.arange(begin[k], end[k]) for k in range(3)]
        spots = np.stack(np.meshgrid(*lines, indexing="ij"), axis=-1).reshape(-1, 3)
        return tuple(slice(a, b) for a, b in zip(begin, end, strict=True)), one.inside(spots, soft)[0].reshape(tuple(end - begin)).astype(np.float32)

    for part in in_pieces(len(masses), lambda here: [fill(one) for one in masses[here]], 1):
        for piece, values in part:
            grid_[piece] = np.maximum(grid_[piece], values)
    if laid is not None:
        # Only where the skin can come to lie: elsewhere the beds change nothing.
        near = np.argwhere((grid_ > -step) & (grid_ < laid.much + 2.0 * step))
        _ = in_pieces(len(near), lambda here: grid_.__setitem__(tuple(near[here].T), grid_[tuple(near[here].T)] + laid.out(np.asarray(low + step * near[here], dtype=np.float64))[0]), _AT_ONCE)
    grid_[[0, -1]] = grid_[:, [0, -1]] = grid_[:, :, [0, -1]] = -1.0
    return _skin(grid_, low, step, rock_)


def _is_in(form: Surface, spots: Floats) -> npt.NDArray[np.bool_]:
    """Whether places lie inside a form."""
    votes = np.zeros(len(spots))
    for way in ((0.02, 0.03, 1.0), (1.0, 0.05, 0.07), (-0.4, 0.9, 0.11)):  # inside, the first wall on any way is met from behind
        ways = np.broadcast_to(np.array(way) / np.linalg.norm(way), spots.shape)
        hit, _far = form.cast(spots, ways)
        votes += np.where(hit >= 0, np.sign(np.einsum("nk,nk->n", form.normals(np.maximum(hit, 0)), ways)), -1.0)
    return votes > 0.0
