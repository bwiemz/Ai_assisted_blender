# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""Solids to pieces: how many of each, where the cracks run, and the cut itself."""

from __future__ import annotations

import math
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, cast

import _agent
import bpy
import numpy as np
import numpy.typing as npt

from .._breakage import KINDS
from .._nearest import Surface
from ._cells import Cell, bend, bricks, divided, fans, hull, lumps, ruffle, web
from ._flat import Flat, join
from ._solids import Solid, volume_of

__all__ = ("INSIDE", "Joint", "Piece", "cut", "joints_of", "shares")

Floats = npt.NDArray[np.float64]
Ints = npt.NDArray[np.int64]

#: The attribute that is 1 on the faces a cut made.
INSIDE = "agent_inside"
#: A sheet is this much thinner than it is wide, or more.
_SHEET = 0.16
#: Whole things shorter than this much of a piece go along with what they are on.
SMALL = 0.7
#: How wide and tall a brick is with its mortar, in metres.
_BRICK = (0.225, 0.075)


@dataclass
class Piece:
    """
    What comes off in one.

    :ivar solid: The solid it is of, by number; the largest one, when it took small ones along.
    :ivar flat: Its surface.
    :ivar hulls: Convex shapes that fill it, for it to bump into things with.
    :ivar cut: Whether it is only a part of its solid.
    """

    solid: int
    flat: Flat
    kind: str
    volume: float
    mass: float
    center: Floats
    hulls: list[Floats] = field(default_factory=list)
    cut: bool = False


@dataclass
class Joint:
    """
    Where two pieces hold on to each other.

    :ivar area: Of the surface they share, in square metres.
    :ivar cracked: Both are of one solid: the joint is as strong as what it is made of.
    """

    a: int
    b: int
    area: float
    at: Floats
    cracked: bool


# -- How many ----------------------------------------------------------------------------------------


def _counts(solids: Sequence[Solid], size: float, close: Floats) -> Floats:
    """How many pieces about ``size`` across each solid gives; ``close``: how much finer each is, by its place."""
    out = np.ones(len(solids))
    for i, solid in enumerate(solids):
        kind = KINDS[solid.kind]
        if kind.pattern == "WHOLE" or not solid.closed:
            continue
        across = size * float(close[i]) * (0.6 if solid.kind == "GLASS" else 1.0)
        fields = np.maximum(solid.sides / (across * np.array((3.0, 0.8, 0.8) if kind.pattern == "SPLINTERS" else (1.0,) * 3)), 1.0)
        filled = float(np.clip(solid.volume / max(float(np.prod(solid.sides)), 1e-30), 0.05, 1.0))
        out[i] = max(float(np.prod(fields)) * filled, 1.0)
    return out


def shares(solids: Sequence[Solid], pieces: int, at: Floats | None) -> tuple[Ints, float]:
    """
    How many pieces each solid breaks into, for ``pieces`` of them in all.

    :param at: Where it is hit: pieces are smaller there.
    :return: Those numbers, and how large across a piece is.
    """
    boxes = np.array([solid.corners for solid in solids])
    whole = float(np.linalg.norm(boxes[:, 1].max(axis=0) - boxes[:, 0].min(axis=0)))
    close = np.ones(len(solids))
    if at is not None:
        away = np.linalg.norm(np.maximum(np.maximum(boxes[:, 0] - at, at - boxes[:, 1]), 0.0), axis=1)
        close = 0.55 + 1.2 * np.minimum(away / max(0.6 * whole, 1e-12), 1.0)
    extra = pieces + int(np.sum(_counts(solids, 1e9 * whole, close)) - 1)
    small, large = 1e-4 * whole, 2.0 * whole
    for _step in range(50):
        middle = math.sqrt(small * large)
        if _counts(solids, middle, close).sum() > extra:
            small = middle
        else:
            large = middle
    counts = _counts(solids, large, close)
    return np.maximum(np.rint(counts), 1).astype(np.int64), large


# -- Where the cracks run ----------------------------------------------------------------------------


def _seeds(solid: Solid, count: int, at: Floats | None, stretch: Floats, rng: np.random.Generator) -> Floats:
    """
    Points within a solid, in the space of its axes, evenly spread but closer together near ``at``.

    :param stretch: How much further apart they are along each axis.
    """
    inside = solid.volume > 0.97 * float(np.prod(solid.sides))
    surface = None if inside else Surface(solid.flat.points, solid.flat.triangles())
    found: list[Floats] = []
    have, wanted = 0, 8 * count
    for _round in range(12):
        tries = rng.uniform(solid.low, solid.high, (max(4 * wanted, 64), 3))
        if at is not None:  # more of them around the blow
            spot = at + rng.normal(0.0, 0.22 * float(solid.sides[0]), (len(tries) // 2, 3)) * (1.0, 1.0, 1.0)
            tries[: len(spot)] = np.where((spot > solid.low) & (spot < solid.high), spot, tries[: len(spot)])
        if surface is not None:
            world = tries @ solid.axes
            hits = surface.nearest(world)
            tries = tries[np.einsum("ij,ij->i", surface.normals(hits.triangle), world - hits.location) < 0.0]
        found.append(tries)
        have += len(tries)
        if have >= wanted:
            break
    points = np.concatenate(found)
    if len(points) < 2:
        return np.zeros((0, 3))
    points = points[rng.permutation(len(points))]
    spread = np.ones(len(points))
    if at is not None:
        reach = 0.5 * float(np.linalg.norm(solid.sides))
        spread = 0.3 + 0.7 * np.minimum(np.linalg.norm(points - at, axis=1) / reach, 1.0)
    # Each next one is the furthest of a few from those chosen: even, but not regular.
    even = points / stretch
    chosen = [0]
    nearest = np.linalg.norm(even - even[0], axis=1)
    pool = 6
    for step in range(1, min(count, len(points))):
        some = (np.arange(pool) + step * pool) % len(points)
        best = int(some[np.argmax(nearest[some] / spread[some])])
        if nearest[best] <= 0.0:
            continue
        chosen.append(best)
        nearest = np.minimum(nearest, np.linalg.norm(even - even[best], axis=1))
    return points[chosen]


def _cells(solid: Solid, count: int, at: Floats | None, rough: float, seed: int) -> list[Cell]:
    """The cells that cut a solid into about ``count`` pieces."""
    rng = np.random.default_rng(seed)
    kind = KINDS[solid.kind]
    sides = solid.sides
    pad = 0.02 * float(sides.max()) + 1e-6
    low, high = solid.low - pad, solid.high + pad
    here = None if at is None else solid.axes @ at
    if here is not None and np.any((here < solid.low - 0.5 * sides[0]) | (here > solid.high + 0.5 * sides[0])):
        here = None  # hit elsewhere
    if here is not None:
        here = np.clip(here, solid.low, solid.high)
    sheet = sides[2] < _SHEET * sides[1]
    if kind.pattern == "WEB" and sheet:
        spot = here if here is not None else rng.uniform(solid.low + 0.3 * sides, solid.high - 0.3 * sides)
        cells = web(spot[:2], low, high, count, rng)
        return [Cell(cell.points @ solid.axes, cell.faces) for cell in cells]
    if kind.pattern == "BRICKS" and sides[2] < 0.75 and sides[1] > 4.0 * _BRICK[1]:
        return _brick_cells(solid, count, here, rng)
    long = kind.pattern == "SPLINTERS"
    stretch = np.array((4.0, 1.0, 1.0)) if long else np.ones(3)
    points = _seeds(solid, count, here, stretch, rng)
    if len(points) < 2:
        return []
    cells = lumps(points / stretch, low / stretch, high / stretch)
    for cell in cells:
        cell.points = cell.points * stretch
    if rough > 0.0:
        across = (solid.volume / len(points)) ** (1.0 / 3.0)
        across = max(across, 0.7 * math.sqrt(solid.volume / sides[2] / len(points)))
        parts = 3.0 if len(points) <= 250 else (2.5 if len(points) <= 800 else 2.0)
        if long:
            # Torn along the grain: how far it goes changes much from fibre to fibre, and little along them.
            width = float(min(sides[1], 4.0 * sides[2]))
            waves = ((0.45 * width, 0.5 * width * rough), (0.13 * width, 0.22 * width * rough))

            def move(p: Floats) -> Floats:
                fibres = p * np.array((0.07, 1.0, 1.0))
                return p + ruffle(fibres, waves, seed) * np.array((1.0, 0.04, 0.04))

            fine = max(0.2 * width, across / parts / 2.0)
        else:
            waves = ((0.55 * across, 0.11 * across * rough), (0.2 * across, 0.035 * across * rough))

            def move(p: Floats) -> Floats:
                return p + ruffle(p, waves, seed)

            fine = across / parts
        cells = bend(cells, move, fine)
    return [Cell(cell.points @ solid.axes, cell.faces) for cell in cells]


def _brick_cells(solid: Solid, count: int, here: Floats | None, rng: np.random.Generator) -> list[Cell]:
    """Cells along a wall's bricks. Its courses lie level: the axis nearest to upright is up."""
    axes, low, high = solid.axes.copy(), solid.low.copy(), solid.high.copy()
    if abs(axes[0, 2]) > abs(axes[1, 2]):  # taller than wide
        axes, low, high = axes[[1, 0, 2]], low[[1, 0, 2]], high[[1, 0, 2]]
        here = None if here is None else here[[1, 0, 2]]
        axes[2], low[2], high[2] = -axes[2], -high[2], -low[2]
        here = None if here is None else here * (1.0, 1.0, -1.0)
    turned = Solid(solid.source, solid.flat, solid.kind, axes, low, high, solid.volume, solid.closed)
    points = _seeds(turned, count, here, np.array((1.4, 1.0, 1.0)), rng)
    if len(points) < 2:
        return []
    low, high = low.copy(), high.copy()
    low[2] -= 0.01
    high[2] += 0.01
    cells = bricks(points, low, high, _BRICK, rng)
    return [Cell(cell.points @ axes, cell.faces, [hull @ axes for hull in cell.hulls]) for cell in cells]


# -- The cut -----------------------------------------------------------------------------------------


@contextmanager
def _workshop() -> Generator[bpy.types.Scene, None, None]:
    """A scene of its own to cut in, gone after with all that was made in it."""
    scene = bpy.data.scenes.new("Cutting")
    try:
        yield scene
    finally:
        objects = list(scene.collection.objects)
        meshes = {cast(bpy.types.Mesh, obj.data) for obj in objects}
        bpy.data.scenes.remove(scene)
        bpy.data.batch_remove(cast(Any, [*objects, *meshes]))


def _cell_mesh(cell: Cell) -> bpy.types.Mesh:
    if isinstance(cell.faces, np.ndarray):
        corners, starts = cell.faces.ravel(), np.arange(len(cell.faces) + 1) * cell.faces.shape[1]
    else:
        corners = np.array([corner for face in cell.faces for corner in face], dtype=np.int64)
        starts = np.append(0, np.cumsum([len(face) for face in cell.faces]))
    count = len(cell.faces)
    mesh = Flat(cell.points, corners, starts,
                np.zeros(count, dtype=np.int64), np.ones(count, dtype=np.bool_),
                np.zeros(int(starts[-1]), dtype=np.bool_)).to_mesh("Cell")
    made = cast(Any, mesh.attributes.new(INSIDE, 'INT', 'FACE'))
    made.data.foreach_set("value", np.ones(count, dtype=np.int32))
    return mesh


def _carve(jobs: Sequence[tuple[Solid, Sequence[Cell]]]) -> list[list[Flat | None]]:
    """What each cell has of its solid; None for nothing."""
    with _workshop() as scene:
        made: list[list[bpy.types.Object]] = []
        for solid, cells in jobs:
            whole = solid.flat.to_mesh("Whole")
            row: list[bpy.types.Object] = []
            for cell in cells:
                knife = bpy.data.objects.new("Cell", _cell_mesh(cell))
                part = bpy.data.objects.new("Part", whole)
                scene.collection.objects.link(knife)
                scene.collection.objects.link(part)
                cutter = cast(bpy.types.BooleanModifier, part.modifiers.new("Cut", 'BOOLEAN'))
                cutter.operation, cutter.solver = 'INTERSECT', 'MANIFOLD'
                cutter.object = knife
                row.append(part)
            if not cells:
                bpy.data.meshes.remove(whole)
            made.append(row)
        layer = scene.view_layers[0]
        layer.update()
        depsgraph = layer.depsgraph
        assert depsgraph is not None
        out: list[list[Flat | None]] = []
        for (solid, _cells_of), row in zip(jobs, made, strict=True):
            parts: list[Flat | None] = []
            for part in row:
                mesh = cast(bpy.types.Mesh, part.evaluated_get(depsgraph).data)
                flat = Flat.of(mesh) if len(mesh.polygons) else None
                if flat is not None:
                    flat.materials = list(cast(bpy.types.Mesh, part.data).materials)  # not all the solid's
                    flat.uv = solid.flat.uv
                parts.append(flat)
            out.append(parts)
        return out


def _crooked(solid: Solid) -> bool:
    """Whether a convex shape round a solid is mostly not it: a frame, a ring, a chair of one surface."""
    if solid.volume > 0.6 * float(np.prod(solid.sides)):
        return False
    shape = hull(solid.flat.points, 1e-6 * float(solid.sides[0]))
    return shape is not None and solid.volume < 0.6 * volume_of(shape.points, fans(shape.faces))[0]


def _shapes(solid: Solid) -> list[Floats]:
    """Convex shapes that fill a solid which is hollow or crooked: the corners of what is in each box of a grid."""
    sides, points = solid.sides, solid.flat.points @ solid.axes.T
    step = max(math.sqrt(float(sides[0] * sides[1])) / 5.0, float(sides[0]) / 10.0, float(sides[2]) / 5.0)
    parts = np.maximum(np.rint(sides / step), 1).astype(np.int64)
    points, triangles = divided(points, solid.flat.triangles(), step / 2.5)
    points = np.concatenate([points, points[triangles].mean(axis=1)])
    place = (points - solid.low) / np.maximum(sides, 1e-12) * parts
    # A point on the border between two boxes belongs to both.
    ways = np.array([(x, y, z) for x in (-0.12, 0.12) for y in (-0.12, 0.12) for z in (-0.12, 0.12)])
    boxes = np.clip(np.floor(place[None] + ways[:, None]), 0, parts - 1).astype(np.int64)
    box = (boxes[..., 0] * parts[1] + boxes[..., 1]) * parts[2] + boxes[..., 2]
    members = np.unique(box * len(points) + np.arange(len(points)))
    box, who = members // len(points), members % len(points)
    out: list[Floats] = []
    for some in np.split(points[who], np.flatnonzero(np.diff(box)) + 1):
        if len(some) >= 4 and np.linalg.matrix_rank(some - some[0], tol=1e-6 * float(sides[0])) == 3:
            out.append(some @ solid.axes)
    return out


def _piece(index: int, solid: Solid, flat: Flat, hulls: Sequence[Floats], cut_: bool) -> Piece:
    volume, center = volume_of(flat.points, flat.triangles())
    if not solid.closed or volume <= 0.0 or not np.all(np.isfinite(center)):
        volume, center = solid.volume, (flat.points.min(axis=0) + flat.points.max(axis=0)) / 2.0
    return Piece(index, flat, solid.kind, volume, volume * KINDS[solid.kind].density, center, list(hulls), cut_)


def cut(solids: Sequence[Solid], counts: Ints, size: float, at: Floats | None, rough: float | None, seed: int
        ) -> list[Piece]:
    """
    Every solid in pieces; those with a count of 1 as they are.

    :param size: How large across a piece is.
    :param at: Where it is hit.
    :param rough: How uneven the broken faces are, 0 to 1; None: as what it is made of.
    """
    left = {i for i, solid in enumerate(solids) if counts[i] > 1 and solid.closed}
    done: dict[int, list[Piece]] = {}
    # A cut that goes wrong is tried again elsewhere, and then straight.
    for turn, even in enumerate((1.0, 1.0, 0.0)):
        jobs: list[tuple[int, list[Cell]]] = []
        for i in sorted(left):
            uneven = even * (KINDS[solids[i].kind].rough if rough is None else rough)
            cells = _cells(solids[i], int(counts[i]), at, uneven, seed + 7919 * i + 104729 * turn)
            if len(cells) > 1:
                jobs.append((i, cells))
            else:
                left.discard(i)
        if not jobs:
            break
        for (i, cells), parts in zip(jobs, _carve([(solids[i], cells) for i, cells in jobs]), strict=True):
            found = [piece for cell, part in zip(cells, parts, strict=True) if part is not None
                     for piece in _islands(i, solids[i], cell, part)]
            # What a cut lost would be a hole, and what it has too much a piece in another.
            if abs(sum(piece.volume for piece in found) / solids[i].volume - 1.0) < 0.005:
                done[i] = found
                left.discard(i)
    out: list[Piece] = []
    for i, solid in enumerate(solids):
        if i in done:
            out.extend(done[i])
            continue
        shapes = _shapes(solid) if solid.sides[0] > SMALL * size and _crooked(solid) else [solid.flat.points]
        out.append(_piece(i, solid, solid.flat, shapes, False))
    return out


def _islands(index: int, solid: Solid, cell: Cell, part: Flat) -> list[Piece]:
    """The pieces a cell cut out: more than one, where what is left in it does not hang together."""
    parts, least = part.split(part.parts()), 1e-7 * solid.volume
    volumes = [volume_of(island.points, island.triangles())[0] for island in parts]
    if len(parts) > 1 and min(volumes) < -least:
        parts, volumes = [part], [sum(volumes)]  # a hollow in it
    return [_piece(index, solid, island, cell.hulls or [island.points], True)
            for island, volume in zip(parts, volumes, strict=True) if volume > least]


# -- What holds on to what ---------------------------------------------------------------------------


def _areas(pieces: Sequence[Piece], reach: float) -> tuple[Ints, Floats]:
    """``_agent.joint_areas`` of pieces."""
    triangles = [piece.flat.triangles() for piece in pieces]
    first = np.cumsum([0, *(len(piece.flat.points) for piece in pieces)])
    pairs, values = _agent.joint_areas(
        np.concatenate([piece.flat.points for piece in pieces]).astype(np.float32),
        np.concatenate([t + first[k] for k, t in enumerate(triangles)]).astype(np.int32),
        first.astype(np.int32), np.cumsum([0, *(len(t) for t in triangles)]).astype(np.int32),
        np.full(len(pieces), reach, dtype=np.float64))
    return (np.frombuffer(pairs, dtype=np.int32).reshape(-1, 2).astype(np.int64),
            np.frombuffer(values, dtype=np.float64).reshape(-1, 8))


def joints_of(pieces: Sequence[Piece], size: float) -> tuple[list[Piece], list[Joint]]:
    """
    What holds on to what. Crumbs, and small whole things such as a knob, go with the piece they are most joined to.

    :param size: How large across a piece is.
    :return: The pieces that are left, and the joints between them.
    """
    corners = np.array([(piece.flat.points.min(axis=0), piece.flat.points.max(axis=0)) for piece in pieces])
    longest = (corners[:, 1] - corners[:, 0]).max(axis=1)
    whole = float(np.linalg.norm(corners[:, 1].max(axis=0) - corners[:, 0].min(axis=0)))
    pairs, values = _areas(pieces, float(np.clip(1.5e-3 * whole, 1e-6, 0.012)))
    near: list[dict[int, tuple[float, Floats]]] = [{} for _ in pieces]
    for (a, b), row in zip(pairs, values, strict=True):
        near[a][int(b)] = near[b][int(a)] = (float(max(row[0], row[1])), row[2:5])
    into = list(range(len(pieces)))
    typical = float(np.median([piece.volume for piece in pieces if piece.cut] or [0.0]))

    def end(k: int) -> int:
        while into[k] != k:
            k = into[k]
        return k

    for k in sorted(range(len(pieces)), key=lambda k: pieces[k].volume):
        piece = pieces[k]
        crumb = piece.cut and piece.volume < 0.04 * typical and piece.kind != "GLASS"
        if longest[k] > SMALL * size or not (crumb or not piece.cut):
            continue
        around: dict[int, float] = {}
        for other, (area, _at) in near[k].items():
            root = end(other)
            if root != k and pieces[root].volume >= piece.volume:
                bonus = 4.0 if crumb and pieces[root].solid == piece.solid else 1.0
                around[root] = around.get(root, 0.0) + area * bonus
        if around:
            into[k] = max(around, key=lambda other: around[other])
    groups: dict[int, list[int]] = {}
    for k in range(len(pieces)):
        groups.setdefault(end(k), []).append(k)
    number = {root: n for n, root in enumerate(groups)}
    joints: dict[tuple[int, int], Joint] = {}
    for a, around_a in enumerate(near):
        for b, (area, at) in around_a.items():
            one, two = number[end(a)], number[end(b)]
            if a > b or one == two:
                continue
            key = (min(one, two), max(one, two))
            same = pieces[a].solid == pieces[b].solid
            old = joints.get(key)
            if old is not None:
                same, total = old.cracked or same, old.area + area
                area, at = total, (old.at * old.area + at * area) / max(total, 1e-30)
            joints[key] = Joint(*key, area, at, same)
    kept = [_together([pieces[root], *(pieces[k] for k in members if k != root)]) for root, members in groups.items()]
    return kept, list(joints.values())


def _together(pieces: Sequence[Piece]) -> Piece:
    """One piece of several."""
    main = pieces[0]
    if len(pieces) == 1:
        return main
    mass = sum(piece.mass for piece in pieces)
    center = np.sum([piece.mass * piece.center for piece in pieces], axis=0) / mass
    hulls = [hull for piece in pieces if piece is main or piece.volume > 0.02 * main.volume for hull in piece.hulls]
    return Piece(main.solid, join([piece.flat for piece in pieces]), main.kind, sum(piece.volume for piece in pieces),
                 mass, center, hulls, main.cut)
