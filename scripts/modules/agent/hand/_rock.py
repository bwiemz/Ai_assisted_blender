# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
The step of ``agent.hand.do`` that hews a form into rock: slabs with clean edges, ledges one above the other, chips.

Rock breaks into blocks that lie in layers, their joints beside those of the layer under them. The form is filled with such
blocks: some at its sides stand out a little and some are missing, which makes ledges, and planes take off their edges. All of
a rock's faces are then parts of planes, its corners lie where those meet, and the mesh is given as few faces as that needs.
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
from ._work import LAID_OUT, Work

Floats = npt.NDArray[np.float64]
Ints = npt.NDArray[np.int64]

_MOST = 160_000  # faces, before it is given fewer
_ROUND = np.array([(x, y, z) for x in (-2, -1, 0, 1) for y in (-2, -1, 0, 1) for z in (-1, 0, 1)])  # the cells whose blocks may reach a place


def rock(work: Work, *, on: object, size: float = 60, rough: float = 0.5, ledges: float = 0.4, faces: int | None = None, seed: int = 0) -> dict[str, Any]:
    """Hew things into rock: slabs about ``size`` pixels across, with ledges."""
    wide = number(size, "size", low=2.0, high=4000.0)
    much, steps = number(rough, "rough", low=0.0, high=1.0), number(ledges, "ledges", low=0.0, high=1.0)
    chance = whole(seed, "seed", low=0, high=10**6)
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
            fine = max(slab / 8.0, math.sqrt(area / _MOST))
            _sculpt.remesh(obj, 2.5 * fine)  # one skin, whatever it was put together from
            mesh = cast(bpy.types.Mesh, obj.data)
            mesh.calc_loop_triangles()
            own = np.empty(3 * len(mesh.loop_triangles), dtype=np.int32)
            mesh.loop_triangles.foreach_get("vertices", cast(Any, own))
            form = Surface(work.world(obj, mesh), own)
            places, quads = _without_crumbs(*_hewn(form, slab, fine, much, steps, np.random.default_rng(chance + 31 * index)), 0.02 * slab ** 3)
            take_over(work, mesh, _meshed(obj, places, quads))
            many = max(200, min(24_000, round(34.0 * area / slab ** 2))) if faces is None else whole(faces, "faces", low=20, high=200_000)
            if len(cast(bpy.types.Mesh, obj.data).polygons) * 2 > many:
                fewer(work, obj, many, quads=False, alike=False)
            mesh = cast(bpy.types.Mesh, obj.data)
            mesh[LAID_OUT] = 0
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
        for start in range(0, len(places), 40_000):
            here = slice(start, start + 40_000)
            spots = (places[here] @ self.turn.T - self.first).astype(np.float32)
            index = _index(spots, _ROUND, dims)
            out[here] = index[np.arange(len(spots)), (((points[index] - spots[:, None]) ** 2).sum(axis=2) - reach[index]).argmin(axis=1)]
        return out

    def inside(self, places: Floats, *, whole_: bool = False) -> tuple[npt.NDArray[np.float32], Floats]:
        """How far within the blocks that are kept places are, in blocks' widths and below 0 outside; and which way that grows,
        in the world. ``whole_``: as if nothing were taken off the blocks."""
        out, way = np.empty(len(places), dtype=np.float32), np.empty((len(places), 3))
        dims = np.array(self.kept.shape)
        points, kept = self.points.reshape(-1, 3), self.kept.ravel()
        for start in range(0, len(places), 40_000):
            here = slice(start, start + 40_000)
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
            out[here], way[here] = value, grows @ self.turn
        return out, way / np.maximum(np.linalg.norm(way, axis=1), 1e-12)[:, None]


def _skin(values: npt.NDArray[np.float32], low: Floats, step: float, blocks: _Blocks) -> tuple[Floats, Ints]:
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
    quads = quads[volume[label[quads[:, 0]]] > min(least, 0.5 * float(volume.max()))]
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
    return blocks, share + np.where(blocks.middles()[:, 2] > high[2] - 0.6 * size[2], np.minimum(wild, 0.0), wild) > 0.55


def _hewn(form: Surface, slab: float, step: float, much: float, steps: float, noise: np.random.Generator) -> tuple[Floats, Ints]:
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
    fine = np.argwhere((values > -3.5 * step) & (values < 3.5 * step + blocks.deep * float(size.max())))
    values[tuple(fine.T)] = blocks.inside(low + fine * step)[0] * each
    values[[0, -1]] = values[:, [0, -1]] = values[:, :, [0, -1]] = -1.0
    return _skin(values, low, step, blocks)


def _is_in(form: Surface, spots: Floats) -> npt.NDArray[np.bool_]:
    """Whether places lie inside a form."""
    votes = np.zeros(len(spots))
    for way in ((0.02, 0.03, 1.0), (1.0, 0.05, 0.07), (-0.4, 0.9, 0.11)):  # inside, the first wall on any way is met from behind
        ways = np.broadcast_to(np.array(way) / np.linalg.norm(way), spots.shape)
        hit, _far = form.cast(spots, ways)
        votes += np.where(hit >= 0, np.sign(np.einsum("nk,nk->n", form.normals(np.maximum(hit, 0)), ways)), -1.0)
    return votes > 0.0
