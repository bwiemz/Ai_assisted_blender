# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
The step of ``agent.hand.do`` that hews a form into rock: slabs with clean edges, ledges one above the other, chips.

Rock breaks into blocks that lie in layers, their joints beside those of the layer under them. The form is filled with such
blocks: some at its sides stand out a little and some are missing, which makes ledges, and planes take off their edges. Weather
then has some blocks stand in beds, one farther out than the next, and takes pieces from their corners: what is large needs small
forms beside its great ones, or it looks like a pebble. All of a rock's faces are then parts of planes, its corners lie where
those meet, and the mesh is given as few faces as that needs.
"""

from __future__ import annotations

__all__ = ("rock",)

import math
from dataclasses import dataclass
from typing import Any, cast

import bpy
import numpy as np
import numpy.typing as npt

from .. import sculpt as _sculpt
from .._links import components
from .._nearest import Surface
from .._numbers import number, whole
from ._carry import carried, is_pictured
from ._eyes import things
from ._faces import fewer
from ._form import take_over
from ._paint import in_pieces, noise_at
from ._work import HEWN, LAID_OUT, Work

Floats = npt.NDArray[np.float64]
Ints = npt.NDArray[np.int64]

_HOLD = 0.45  # of what is under a block has to carry it
_MOST = 260_000  # faces, before it is given fewer
_AT_ONCE = 15_000  # places, on each processor
_ROUND = np.array([(x, y, z) for x in (-2, -1, 0, 1) for y in (-2, -1, 0, 1) for z in (-1, 0, 1)])  # the cells whose blocks may reach a place


def rock(work: Work, *, on: object, size: float = 60, rough: float = 0.5, ledges: float = 0.4, strata: float = 0,
         faces: int | None = None, seed: int = 0) -> dict[str, Any]:
    """Hew things into rock: slabs about ``size`` pixels across, with ledges."""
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
            slab = min(slab, 0.5 * float(box.min()))  # a boulder is no smaller than what it is made of
            area = 2.0 * float(np.sum(box * box[[1, 2, 0]]))
            fine = max(slab / 17.0, math.sqrt(area / _MOST))
            _sculpt.remesh(obj, max(2.5 * fine, 0.3 * slab))  # one skin, whatever it was put together from
            mesh = cast(bpy.types.Mesh, obj.data)
            mesh.calc_loop_triangles()
            own = np.empty(3 * len(mesh.loop_triangles), dtype=np.int32)
            mesh.loop_triangles.foreach_get("vertices", cast(Any, own))
            form = Surface(work.world(obj, mesh), own)
            places, quads = _without_crumbs(*_hewn(form, slab, fine, much, steps, common, np.random.default_rng(chance + 31 * index)), 0.02 * slab ** 3)
            take_over(work, mesh, _meshed(obj, places, quads))
            many = max(200, min(40_000, round(90.0 * area / slab ** 2))) if faces is None else whole(faces, "faces", low=20, high=200_000)
            if len(cast(bpy.types.Mesh, obj.data).polygons) * 2 > many:
                fewer(work, obj, many, quads=False, alike=False)
            mesh = cast(bpy.types.Mesh, obj.data)
            mesh[LAID_OUT] = 0
            mesh[HEWN] = slab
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
                   np.zeros(tuple(dims), dtype=np.bool_), np.concatenate([way, far[..., None]], axis=2).astype(np.float32), 0.1 + 0.2 * loose)

    def middles(self) -> Floats:
        return (self.points.reshape(-1, 3).astype(np.float64) + self.first) @ self.back.T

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
        out, way, whose = np.empty(len(places), dtype=np.float32), np.empty((len(places), 3)), np.empty(len(places), dtype=np.int64)
        dims = np.array(self.kept.shape)
        points, kept = self.points.reshape(-1, 3), self.kept.ravel()

        def found(here: slice) -> None:
            spots = (places[here] @ self.turn.T - self.first).astype(np.float32)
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
class _Broken:
    """Blocks as weather leaves them: some in beds that stand out more and less, and corners from which pieces are gone."""

    blocks: _Blocks
    pieces: _Blocks | None
    each: float  # metres of the blocks' own unit, and of the pieces'
    small: float
    level: Floats  # which way is up through the beds, and the heights of their feet
    feet: Floats
    back: npt.NDArray[np.float32]  # blocks x 64: how far a bed stands back, in metres

    def inside(self, places: Floats) -> tuple[npt.NDArray[np.float32], Floats]:
        """How far within the rock places are, in metres, and which way that grows."""
        out, way, one = self.blocks.inside(places)
        out *= np.float32(self.each)
        near = np.flatnonzero(np.abs(out) < 2.5 * float(self.back.max()) + self.small)
        at, own, height = out[near].astype(np.float64), one[near], places[near] @ self.level
        bed = np.clip(np.searchsorted(self.feet, height, side="right") - 1, 1, len(self.feet) - 3)
        value, grows = at - self.back[own, bed & 63], way[near]
        for step, off in ((1, self.feet[bed + 1] - height), (-1, height - self.feet[bed])):
            beside = at - self.back[own, (bed + step) & 63]
            ledge, notch = np.minimum(beside, -off), np.maximum(beside, off)  # what the next bed adds, and what it leaves bare
            more, less = ledge > value, notch < value
            flat = np.where(more, -off < beside, off > beside)
            grows = np.where(((more | less) & flat)[:, None], np.where(more, step, -step)[:, None] * self.level, grows)
            value = np.where(more, ledge, np.where(less, notch, value))
        out[near], way[near] = value, grows
        if self.pieces is not None:
            near = np.flatnonzero(out > -self.small)
            piece, grows, _one = self.pieces.inside(places[near])
            piece *= np.float32(self.small)
            less = piece < out[near]
            out[near[less]], way[near[less]] = piece[less], grows[less]
        return out, way


def _weathered(blocks: _Blocks, each: float, low: Floats, high: Floats, margin: Floats, slab: float, much: float, common: float,
               noise: np.random.Generator) -> _Broken:
    """Blocks with beds and broken corners. ``common``: how much hard and soft beds run on through all blocks, as strata do."""
    lean = np.radians(noise.normal(size=2) * 5.0)
    level = np.array((lean[0], lean[1], 1.0))
    level /= np.linalg.norm(level)
    reach = float(np.abs(level) @ np.maximum(np.abs(low), np.abs(high))) + slab
    feet = np.cumsum(slab * (0.13 + 0.34 * noise.random(max(8, round(2.0 * reach / (0.1 * slab)))) ** 1.5)) - reach
    many = blocks.kept.size
    much *= float(np.clip((np.min(high - low - 2.0 * margin) / slab - 1.0) / 1.5, 0.25, 1.0))  # a pillar would not stand
    back = np.where(noise.random((many, 64)) < 0.45, 0.0, slab * (0.05 + 0.17 * much) * noise.random((many, 64)) ** 0.5)
    back[noise.random(many) > 0.3 + 0.6 * much] = 0.0  # a whole block now and then: the eye rests on it
    if common > 0.0:  # hard beds stand out as ribs, soft ones are worn back, everywhere at one height
        through = np.where(noise.random(64) < 0.5, 0.0, slab * (0.08 + 0.2 * much) * (0.35 + 0.65 * noise.random(64)))
        back = (1.0 - 0.75 * common) * back + common * through

    size = slab * np.array((0.55, 0.45, 0.3))
    pieces = _Blocks.over(low - slab, high + slab, size, 0.35, noise)
    pieces.kept[...] = True
    middles = pieces.middles()
    # On a plane, as much of a ball round a place lies outside as its depth says; where more does, there is an edge or a corner.
    ball = 0.6 * float(size.max())
    ways = np.array([(x, y, z) for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1) if (x, y, z) != (0, 0, 0)], dtype=np.float64)
    ways *= ball / np.linalg.norm(ways, axis=1)[:, None]
    depth, grows, _one = blocks.inside(middles)
    depth = depth * np.linalg.norm(grows @ blocks.back, axis=1)
    near = np.flatnonzero(np.abs(depth) < ball)
    out = (blocks.inside((middles[near][:, None] + ways).reshape(-1, 3))[0] < 0.0).reshape(len(near), -1).mean(axis=1)
    corner = np.zeros(len(middles), dtype=np.bool_)
    corner[near] = (out - 0.5 * (1.0 - depth[near] / ball) > 0.14) & (depth[near] > -0.5 * ball)
    zone = noise_at(middles / (1.2 * slab), int(noise.integers(1 << 16))) > 0.62 - 0.24 * much
    gone = corner & zone & (noise.random(len(middles)) < 0.25 + 0.7 * much)
    pieces.kept.reshape(-1)[gone] = False
    pieces.planes[~(corner & zone), :, 3] = 9.0  # whole, and so nothing of them shows
    return _Broken(blocks, pieces if gone.any() else None, each, 0.3 * slab, level, feet, back.astype(np.float32))


def _skin(values: npt.NDArray[np.float32], low: Floats, step: float, blocks: _Broken) -> tuple[Floats, Ints]:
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
    return low + step * np.clip(found, cells - 0.1, cells + 1.1), np.concatenate(quads)


def _without_crumbs(places: Floats, quads: Ints, least: float) -> tuple[Floats, Ints]:
    """A skin without the small bits that float beside it, and without the hollows shut in it."""
    label = np.asarray(components(len(places), np.concatenate([quads[:, :2], quads[:, 1:3], quads[:, 2:]])), dtype=np.int64)
    a, b, c, d = (places[quads[:, k]] for k in range(4))
    volume = np.bincount(label[quads[:, 0]], np.einsum("nk,nk->n", a, np.cross(b, c) + np.cross(c, d)) / 6.0, len(places))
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


def _piled(form: Surface, low: Floats, high: Floats, size: Floats, slab: float, foot: float, much: float,
           noise: np.random.Generator) -> tuple[_Blocks, npt.NDArray[np.bool_]]:
    """Blocks of a size all over a form, and which of them are there."""
    blocks = _Blocks.over(low - slab, high + slab, size, much, noise)
    # A block is there when most of it lies in the form, so that the outline is as it was drawn; a few more stand out of it
    # or are gone, but none is thrown up on its top.
    every = 0.2 * float(size.min())
    grid = [np.arange(a - 0.6 * wide, b + 0.6 * wide, every) for a, b, wide in zip(low, high, size, strict=True)]
    spots = np.stack(np.meshgrid(*grid, indexing="ij"), axis=-1).reshape(-1, 3)
    spots += (noise.random(spots.shape) - 0.5) * every
    owner = blocks.owner(spots)
    spots[:, 2] = np.maximum(spots[:, 2], foot + 0.02 * float(high[2] - low[2]))  # it goes on down for a little under its foot
    near = ((spots > low) & (spots < high)).all(axis=1)
    many = blocks.kept.size
    share = np.bincount(owner[near], _is_in(form, spots[near]), many) / np.maximum(np.bincount(owner, minlength=many), 1)
    wild = (0.1 + 0.35 * much) * (noise.random(many) - 0.55)
    high_up = blocks.middles()[:, 2]
    wild = np.where(high_up > high[2] - 0.6 * size[2], np.minimum(wild, 0.0), wild)
    kept = share + np.where(high_up < foot + 0.8 * size[2], 0.15, wild) > 0.55  # none is missing at its foot: it has to stand
    return blocks, _held(owner.reshape([len(entry) for entry in grid]), kept, int((grid[2] < foot).sum()) + 1)


def _held(owner: Ints, kept: npt.NDArray[np.bool_], ground: int) -> npt.NDArray[np.bool_]:
    """The blocks that stay where they are: what lies under a block, and half as much what is beside it, holds it, and one that too
    little of holds is taken away whole, and then what it held. ``owner``: the block at each place of a grid, ``ground`` layers of
    which are under the foot; what reaches down there stands."""
    many = len(kept)
    under = (owner[:, :, 1:] != owner[:, :, :-1]).nonzero()
    above, below = owner[:, :, 1:][under], owner[:, :, :-1][under]
    stands = np.bincount(owner[:, :, :ground].ravel(), minlength=many) > 0
    beside = [(a[a != b], b[a != b]) for a, b in ((owner[1:], owner[:-1]), (owner[:, 1:], owner[:, :-1]))]
    one, two = np.concatenate([part for a, b in beside for part in (a, b)]), np.concatenate([part for a, b in beside for part in (b, a)])
    foot, sides = np.maximum(np.bincount(above, minlength=many), 1), np.maximum(np.bincount(one, minlength=many), 1)
    kept = kept.copy()
    for _ in range(owner.shape[2]):
        hold = np.bincount(above, kept[below], many) / foot + 0.5 * np.bincount(one, kept[two], many) / sides
        falls = kept & ~stands & (hold < _HOLD)
        if not falls.any():
            break
        kept &= ~falls
    return kept


def _hewn(form: Surface, slab: float, step: float, much: float, steps: float, common: float, noise: np.random.Generator) -> tuple[Floats, Ints]:
    """A form as a pile of blocks of rock, their edges broken off here and there: places and quads, in the world."""
    low, high = form.positions.min(axis=0), form.positions.max(axis=0)
    size = slab * np.array((1.0, 0.85, 1.9 - 1.25 * steps))
    size[2] = min(size[2], 0.55 * float(high[2] - low[2]))  # a boulder lies, it is no column
    foot = float(low[2])
    blocks, kept = _piled(form, low, high, size, slab, foot, much, noise)
    for _try in range(4):
        if int(kept.sum()) >= 6:
            break
        size = size * 0.72  # so few blocks have no form
        blocks, kept = _piled(form, low, high, size, slab, foot, much, noise)
    blocks.kept[...] = kept.reshape(blocks.kept.shape)
    each = float(size.min())
    margin = 0.95 * size
    low, high = low - margin, high + margin
    low[2] = foot - 0.3 * slab
    dims = np.ceil((high - low) / step).astype(np.int64) + 1

    # First roughly, then finely where the surface may be: near where the blocks end, and as deep as a cut goes.
    coarse = 4
    few = -(-dims // coarse) + 1
    rough_at = np.stack(np.meshgrid(*(np.arange(n) for n in few), indexing="ij"), axis=-1).reshape(-1, 3)
    known = blocks.inside(low + (rough_at * coarse + 1.5) * step, whole_=True)[0].reshape(tuple(few)) * each
    values = np.repeat(np.repeat(np.repeat(known, coarse, 0), coarse, 1), coarse, 2)[:dims[0], :dims[1], :dims[2]].copy()
    fine = np.argwhere((values > -3.5 * step) & (values < 3.5 * step + max(blocks.deep * float(size.max()), 0.45 * slab)))
    broken = _weathered(blocks, each, low, high, margin, slab, much, common, noise)
    values[tuple(fine.T)] = broken.inside(low + fine * step)[0]
    values[[0, -1]] = values[:, [0, -1]] = values[:, :, [0, -1]] = -1.0
    return _skin(values, low, step, broken)


def _is_in(form: Surface, spots: Floats) -> npt.NDArray[np.bool_]:
    """Whether places lie inside a form."""
    votes = np.zeros(len(spots))
    for way in ((0.02, 0.03, 1.0), (1.0, 0.05, 0.07), (-0.4, 0.9, 0.11)):  # inside, the first wall on any way is met from behind
        ways = np.broadcast_to(np.array(way) / np.linalg.norm(way), spots.shape)
        hit, _far = form.cast(spots, ways)
        votes += np.where(hit >= 0, np.sign(np.einsum("nk,nk->n", form.normals(np.maximum(hit, 0)), ways)), -1.0)
    return votes > 0.0
