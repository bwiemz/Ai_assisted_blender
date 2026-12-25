# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
How a building comes down: ``broken`` takes away what has fallen, ``rubble`` lays it where it fell.

What stands of the walls is a landscape of its own over the plan: high here, low there, its edge stepped as courses
of stone break. Roofs and floors go before the walls, glass before either, and what nothing holds up any more falls too.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import cast

import bmesh
import bpy
import numpy as np
import numpy.typing as npt

from ..landscape._make import grid_mesh
from ..terrain import _fbm  # pyright: ignore[reportPrivateUsage]
from ._masonry import SLOTS, Floats, Ints, cut, slots_of, solids_of

__all__ = ("Broken", "broken", "rubble", "sampled")

#: How high a course of stone is, metres: what broken walls are stepped by.
_COURSE = 0.3
#: How near solids are that touch, metres.
_HAND = 0.2
#: The most cells the plan is parted in each way.
_MOST_CELLS = 150
#: How often a break is made anew that leaves stones hanging together by an edge.
_TRIES = 4
#: The most stones that lie about a ruin.
MOST_STONES = 900
#: How much less stands of what is weak, as a share of the height.
_WEAKER = {"roof": 0.85, "wood": 0.6}


@dataclass(frozen=True)
class Broken:
    """
    What became of a building.

    :ivar mesh: What stands: a new mesh.
    :ivar stands: How much of its surface that is, 0 to 1.
    :ivar fallen: Where on it what fell was, N x 3, evenly over the surface.
    :ivar area: How much surface fell, square metres.
    """

    mesh: bpy.types.Mesh
    stands: float
    fallen: Floats
    area: float


def _corners(mesh: bpy.types.Mesh) -> tuple[Floats, Floats, Ints]:
    """A mesh's triangles (N x 3 x 3), their normals and slots."""
    mesh.calc_loop_triangles()
    count = len(mesh.loop_triangles)
    co = np.empty(3 * len(mesh.vertices), dtype=np.float32)
    mesh.vertices.foreach_get("co", co)
    index, slot = np.empty(3 * count, dtype=np.int32), np.empty(count, dtype=np.int32)
    mesh.loop_triangles.foreach_get("vertices", index)
    mesh.loop_triangles.foreach_get("material_index", slot)
    corners = co.reshape(-1, 3).astype(np.float64)[index.reshape(-1, 3)]
    return corners, np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), slot.astype(np.int64)


def sampled(mesh: bpy.types.Mesh, spacing: float, most: int, rng: np.random.Generator
            ) -> tuple[Floats, Floats, Ints, Ints, float]:
    """
    Places strewn evenly over a mesh, about ``spacing`` metres apart: where they are, the normals and slots there, which
    triangle each is on, and the mesh's area.
    """
    corners, normals, slot = _corners(mesh)
    doubled = np.linalg.norm(normals, axis=1)
    area = float(doubled.sum()) / 2.0
    if area <= 0.0:
        none = np.zeros(0, dtype=np.int64)
        return np.zeros((0, 3)), np.zeros((0, 3)), none, none, 0.0
    count = min(most, max(1, round(area / spacing**2)))
    # At even steps along the summed area, so small faces get their share.
    steps = (np.arange(count) + rng.random(count)) / count * doubled.sum()
    picked = np.minimum(np.searchsorted(np.cumsum(doubled), steps), len(doubled) - 1)
    u, v = rng.random(count), rng.random(count)
    over = u + v > 1.0
    u[over], v[over] = 1.0 - u[over], 1.0 - v[over]
    a, b, c = corners[picked, 0], corners[picked, 1], corners[picked, 2]
    points = a + u[:, None] * (b - a) + v[:, None] * (c - a)
    return points, normals[picked] / doubled[picked, None], slot[picked], picked.astype(np.int64), area


# -- What falls -----------------------------------------------------------------------------------


@dataclass(frozen=True)
class _Plan:
    """The plan of a building in cells, and how high what is in each stands."""

    low: Floats
    cell: float
    stands: Floats

    def at(self, points: Floats) -> tuple[Ints, Ints]:
        rows, columns = self.stands.shape
        place = np.floor((points[:, :2] - self.low) / self.cell).astype(np.int64)
        return np.clip(place[:, 1], 0, rows - 1), np.clip(place[:, 0], 0, columns - 1)

    def height(self, points: Floats) -> Floats:
        return self.stands[self.at(points)]


def _share(even: Floats, amount: float) -> Floats:
    """How much of its height stands, from a number that is evenly spread over 0 to 1."""
    low = 1.0 - 0.95 * amount**0.7
    high = 2.2 + (0.28 - 2.2) * amount**0.8
    return np.clip(low + (high - low) * even**1.4, 0.0, 1.0)


def _planned(points: Floats, base: float, top: float, amount: float, seed: int) -> _Plan:
    low, high = points[:, :2].min(axis=0), points[:, :2].max(axis=0)
    reach = float((high - low).max())
    cell = max(min(0.62, max(0.3, (top - base) / 16.0)), (reach + 1.0) / _MOST_CELLS)
    low = low - 1.6 * cell
    columns, rows = (np.ceil((high - low) / cell + 1.6).astype(np.int64)).tolist()
    side = max(rows, columns)
    # Big bites, about as wide as the building is high, with a ragged edge.
    bites = max(2, min(side // 4, round(side * cell / max(2.5, 0.55 * (top - base)))))
    noise = _fbm(side, bites, 4, seed * 13 + 5, roughness=0.5)[:rows, :columns].astype(np.float64)
    plan = _Plan(low, cell, noise)
    # Evened out over the cells that hold something: then the amount means the same for every seed.
    there = np.zeros(noise.shape, dtype=np.bool_)
    there[plan.at(points)] = True
    held = np.sort(noise[there])
    even = np.searchsorted(held, noise, side="right") / len(held)
    stands = base + (top - base) * _share(even, amount)
    stepped = np.round(stands / _COURSE) * _COURSE
    return _Plan(low, cell, np.where(stands >= top - 1e-6, top + 1.0, stepped))


def _above(plan: _Plan, top: float, slot: int, rng: np.random.Generator) -> bpy.types.Mesh | None:
    """All the space over what stands, as a closed solid; None when there is none under ``top``."""
    if (plan.stands > top).all():
        return None
    rows, columns = plan.stands.shape
    x, y = np.meshgrid(np.arange(columns + 1), np.arange(rows + 1))
    corner = (np.stack((x, y), axis=2) + rng.uniform(-0.24, 0.24, (rows + 1, columns + 1, 2))) * plan.cell + plan.low
    # Each cell has corners of its own, drawn in a little, so its steps are slopes and never walls that lie on each other.
    own = np.stack((corner[:-1, :-1], corner[:-1, 1:], corner[1:, 1:], corner[1:, :-1]), axis=2)
    middle = own.mean(axis=2, keepdims=True)
    own = middle + (own - middle) * 0.95
    tilt = rng.normal(0.0, 0.1, (rows, columns, 1, 2))
    height = plan.stands[:, :, None] + np.sum((own - middle) * tilt, axis=3)
    points = np.concatenate((own.reshape(-1, 2), height.reshape(-1, 1)), axis=1)
    index = np.arange(4 * rows * columns).reshape(rows, columns, 4)
    faces = [index.reshape(-1, 4),
             np.stack((index[:, :-1, 1], index[:, 1:, 0], index[:, 1:, 3], index[:, :-1, 2]), axis=2).reshape(-1, 4),
             np.stack((index[:-1, :, 3], index[:-1, :, 2], index[1:, :, 1], index[1:, :, 0]), axis=2).reshape(-1, 4),
             np.stack((index[:-1, :-1, 2], index[:-1, 1:, 3], index[1:, 1:, 0], index[1:, :-1, 1]),
                      axis=2).reshape(-1, 4)]
    # The rim, counter-clockwise, and up from it.
    rim = np.concatenate((index[0, :, :2].ravel(), index[:, -1, 1:3].ravel(), index[-1, ::-1, 2:4].ravel(),
                          index[::-1, 0][:, [3, 0]].ravel()))
    rim = rim[np.concatenate(([True], rim[1:] != rim[:-1]))]
    rim = rim[:-1] if rim[0] == rim[-1] else rim
    first = len(points)
    lid = points[rim].copy()
    lid[:, 2] = top + 2.0
    after = np.roll(np.arange(len(rim)), -1)
    faces.append(np.column_stack((rim, rim[after], first + after, first + np.arange(len(rim)))))
    bm = bmesh.new()
    try:
        verts = [bm.verts.new(point) for point in np.concatenate((points, lid)).tolist()]
        for face in np.concatenate(faces).tolist():
            _ = bm.faces.new([verts[k] for k in face])
        _ = bm.faces.new([verts[first + k] for k in range(len(rim))])
        for face in bm.faces:
            face.material_index = slot
        _ = bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
        made = bpy.data.meshes.new("agent_above")
        bm.to_mesh(made)
    finally:
        bm.free()
    return made


def _without(mesh: bpy.types.Mesh, gone: npt.NDArray[np.bool_]) -> bpy.types.Mesh:
    """A new mesh without some of its vertices."""
    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        bm.verts.ensure_lookup_table()
        bmesh.ops.delete(bm, geom=[bm.verts[k] for k in np.flatnonzero(gone).tolist()], context='VERTS')
        made = bpy.data.meshes.new(mesh.name)
        bm.to_mesh(made)
    finally:
        bm.free()
    return made


def _slots(mesh: bpy.types.Mesh) -> Ints:
    """The slot of the first face of each vertex."""
    total, corner = np.empty(len(mesh.polygons), dtype=np.int32), np.empty(len(mesh.loops), dtype=np.int32)
    mesh.polygons.foreach_get("loop_total", total)
    mesh.loops.foreach_get("vertex_index", corner)
    slot = np.zeros(len(mesh.vertices), dtype=np.int64)
    slot[corner] = np.repeat(slots_of(mesh), total)
    return slot


def _co(mesh: bpy.types.Mesh) -> Floats:
    co = np.empty(3 * len(mesh.vertices), dtype=np.float32)
    mesh.vertices.foreach_get("co", co)
    return co.reshape(-1, 3).astype(np.float64)


def _held_up(mesh: bpy.types.Mesh, base: float, rng: np.random.Generator) -> npt.NDArray[np.bool_]:
    """
    Which vertices belong to solids that stand on the ground, or are held by some that do: for stone and roofs, with what
    holds them under their weight; wood and iron are held by a joint.
    """
    solid = solids_of(mesh)
    count = int(solid.max(initial=-1)) + 1
    if count <= 1:
        return np.ones(len(solid), dtype=np.bool_)
    points, _, _, triangle, _ = sampled(mesh, 0.16, 400_000, rng)
    index = np.empty(3 * len(mesh.loop_triangles), dtype=np.int32)
    mesh.loop_triangles.foreach_get("vertices", index)
    co = _co(mesh)
    everywhere = np.concatenate((points, co))
    of = np.concatenate((solid[index[::3]][triangle], solid))
    # Solids that come within a hand of each other touch.
    cell = np.floor(everywhere / _HAND).astype(np.int64)
    lowest = cell.min(axis=0) - 1
    cell -= lowest
    size = cell.max(axis=0) + 2
    pairs = np.unique(np.column_stack(((cell[:, 0] * size[1] + cell[:, 1]) * size[2] + cell[:, 2], of)), axis=0)
    touches: list[Ints] = []
    for step in (0, 1, size[2], size[1] * size[2]):
        at = np.searchsorted(pairs[:, 0], pairs[:, 0] + step)
        for k in range(3):  # a cell holds few solids
            there = np.minimum(at + k, len(pairs) - 1)
            meets = (pairs[there, 0] == pairs[:, 0] + step) & (pairs[there, 1] != pairs[:, 1])
            one, other = pairs[meets], pairs[there[meets]]
            touches += [np.column_stack((one[:, 1], other[:, 1], one[:, 0])),
                        np.column_stack((other[:, 1], one[:, 1], other[:, 0]))]
    held, by, key = np.concatenate(touches).T
    place = (np.column_stack((key // (size[1] * size[2]), key // size[2] % size[1])) + lowest[:2] + 0.5) * _HAND

    share = np.maximum(np.bincount(of, minlength=count), 1)
    weight = np.column_stack([np.bincount(of, weights=everywhere[:, k], minlength=count) / share for k in range(2)])
    joined = np.ones(count, dtype=np.bool_)
    joined[solid] = ~np.isin(_slots(mesh), [SLOTS.index(name) for name in ("stone", "trim", "roof")])
    low = np.full(count, np.inf)
    np.minimum.at(low, solid, co[:, 2])
    stands = low < base + 0.35
    while True:
        new = stands[by] & ~stands[held]
        if not new.any():
            break
        least, most = np.full((count, 2), np.inf), np.full((count, 2), -np.inf)
        np.minimum.at(least, held[new], place[new])
        np.maximum.at(most, held[new], place[new])
        over = ((weight > least - 0.35) & (weight < most + 0.35)).all(axis=1)
        more = np.isfinite(least[:, 0]) & (over | joined)
        if not more.any():
            break
        stands |= more
    return stands[solid]


def broken(mesh: bpy.types.Mesh, amount: float, seed: int, *,
           masonry: Sequence[str] = ("stone", "trim", "roof")) -> Broken:
    """
    What is left of a building (closed solids, in slots as ``SLOTS`` has them) when so much of it, 0 to 1, has come down.
    What fell counts only in the slots of ``masonry``: timber and cloth leave no stones.
    """
    rng = np.random.default_rng((seed, 71))
    before, _, slots, _, area = sampled(mesh, 0.25, 200_000, rng)
    base, top = float(before[:, 2].min(initial=0.0)), float(before[:, 2].max(initial=0.0))
    base = max(base, min(0.0, top))  # what is under the ground does not count
    if amount <= 0.0 or area <= 0.0 or top - base < 0.2:
        return Broken(_copy(mesh), 1.0, np.zeros((0, 3)), 0.0)
    plan = _planned(before, base, top, amount, seed)
    slot = _slots(mesh)
    # Glass breaks first, then what is thin: bars, frames and rails.
    solid = solids_of(mesh)
    count = int(solid.max()) + 1
    co = _co(mesh)
    low, high = np.full((count, 3), np.inf), np.full((count, 3), -np.inf)
    np.minimum.at(low, solid, co)
    np.maximum.at(high, solid, co)
    thin = np.sort(high - low, axis=1)[:, 1] < 0.3
    kind = np.zeros(count, dtype=np.int64)
    np.maximum.at(kind, solid, slot)  # glass and light are the last slots
    chance = np.where(kind >= SLOTS.index("glass"), 1.0 - (1.0 - amount) ** 6,
                      np.where(thin, min(1.0, 1.3 * amount), 0.0))
    lost = rng.random(count) < chance
    parts: list[bpy.types.Mesh] = []
    trash: list[bpy.types.Mesh] = []
    try:
        for weaker, chosen in _by_strength(kind):
            keep = chosen[solid] & ~lost[solid]
            if not keep.any():
                continue
            part = _without(mesh, ~keep)
            trash.append(part)
            lower = _Plan(plan.low, plan.cell, np.where(plan.stands > top, top + 1.0 if weaker * amount < 0.02
                                                        else top - weaker * amount * (top - base) * 0.35,
                                                        plan.stands - weaker * amount * (top - base) * 0.6))
            parts.append(_broken_off(part, lower, top, rng))
        whole = _together(parts, mesh.name)
        trash.append(whole)
        made = _without(whole, ~_held_up(whole, base, rng)) if len(whole.vertices) else _copy(whole)
    finally:
        for each in (*trash, *parts):
            bpy.data.meshes.remove(each)
    left = _corners(made)[1]
    stands = min(1.0, float(np.linalg.norm(left, axis=1).sum()) / 2.0 / area)
    fell = before[:, 2] > np.minimum(plan.height(before), top) + 0.2
    fell |= np.isin(slots, [SLOTS.index("roof")]) & (rng.random(len(before)) < amount)
    fell &= np.isin(slots, [SLOTS.index(name) for name in masonry])
    return Broken(made, stands, before[fell], area * float(fell.mean()))


def _broken_off(part: bpy.types.Mesh, plan: _Plan, top: float, rng: np.random.Generator) -> bpy.types.Mesh:
    """What stands of closed solids: a new mesh."""
    held, tries = _pinched(part), _TRIES
    while True:
        tool = _above(plan, top, len(SLOTS), rng)
        if tool is None:
            return _copy(part)
        try:
            left = cut(part, tool)
        finally:
            bpy.data.meshes.remove(tool)
        _open_up(left)
        tries -= 1
        if tries == 0 or _pinched(left) <= held:
            return left
        bpy.data.meshes.remove(left)


def _copy(mesh: bpy.types.Mesh) -> bpy.types.Mesh:
    return cast(bpy.types.Mesh, mesh.copy())


def _pinched(mesh: bpy.types.Mesh) -> int:
    """How many edges a solid only just hangs together by: those with more than the two faces an edge has."""
    edge = np.empty(len(mesh.loops), dtype=np.int32)
    mesh.loops.foreach_get("edge_index", edge)
    return int((np.bincount(edge) > 2).sum()) if len(edge) else 0


def _open_up(mesh: bpy.types.Mesh) -> None:
    """Where a solid broke it is as in its other faces: those of the break are in a slot after all others."""
    slot, solid = slots_of(mesh), solids_of(mesh)
    start = np.empty(len(mesh.polygons), dtype=np.int32)
    mesh.polygons.foreach_get("loop_start", start)
    corner = np.empty(len(mesh.loops), dtype=np.int32)
    mesh.loops.foreach_get("vertex_index", corner)
    of = solid[corner[start]]
    counts = np.zeros((int(solid.max(initial=0)) + 1, len(SLOTS) + 1), dtype=np.int64)
    np.add.at(counts, (of, slot), 1)
    mesh.polygons.foreach_set("material_index", np.where(slot < len(SLOTS), slot,
                                                         np.argmax(counts[:, :-1], axis=1)[of]).astype(np.int32))


def _by_strength(kind: Ints) -> list[tuple[float, npt.NDArray[np.bool_]]]:
    """The solids that break together, and how much weaker they are than walls."""
    weak = {name: kind == SLOTS.index(name) for name in _WEAKER}
    walls = ~np.any(list(weak.values()), axis=0)
    return [(0.0, walls), *((_WEAKER[name], chosen) for name, chosen in weak.items() if chosen.any())]


def _together(meshes: list[bpy.types.Mesh], name: str) -> bpy.types.Mesh:
    bm = bmesh.new()
    try:
        for mesh in meshes:
            bm.from_mesh(mesh)
        made = bpy.data.meshes.new(name)
        bm.to_mesh(made)
    finally:
        bm.free()
    return made


# -- What lies there ------------------------------------------------------------------------------


def _stones(rng: np.random.Generator, count: int) -> list[tuple[Floats, list[list[int]]]]:
    """Broken blocks about a metre across, each the hull of a box with some corners off."""
    made: list[tuple[Floats, list[list[int]]]] = []
    for _ in range(count):
        half = np.array((0.5, float(rng.uniform(0.28, 0.42)), float(rng.uniform(0.2, 0.34))))
        corners = np.array([(x, y, z) for x in (-1.0, 1.0) for y in (-1.0, 1.0) for z in (-1.0, 1.0)]) * half
        corners += rng.normal(0.0, 0.035, corners.shape)
        off = rng.random(8) < 0.3
        points = [corner for corner, gone in zip(corners, off, strict=True) if not gone]
        for corner in corners[off]:  # a corner off leaves three
            for axis in range(3):
                near = corner.copy()
                near[axis] -= math.copysign(float(rng.uniform(0.2, 0.5)) * half[axis], corner[axis])
                points.append(near)
        bm = bmesh.new()
        try:
            for point in points:
                _ = bm.verts.new(point.tolist())
            hull = bmesh.ops.convex_hull(bm, input=list(bm.verts))
            unused = {v for v in (*hull["geom_interior"], *hull["geom_unused"]) if isinstance(v, bmesh.types.BMVert)}
            bmesh.ops.delete(bm, geom=list(unused), context='VERTS')
            _ = bmesh.ops.dissolve_limit(bm, angle_limit=math.radians(4.0), verts=list(bm.verts), edges=list(bm.edges))
            bm.verts.index_update()
            made.append((np.array([v.co[:] for v in bm.verts]), [[v.index for v in face.verts] for face in bm.faces]))
        finally:
            bm.free()
    return made


def rubble(name: str, fell: Broken, amount: float, ground: float, seed: int) -> bpy.types.Mesh | None:
    """
    What fell, in heaps under where it was: a new mesh of stones (slot 0) on mounds of earth and dust (slot 1). None when
    next to nothing did.
    """
    rng = np.random.default_rng((seed, 72))
    # Of what falls much is carried off, and much is dust.
    size = 0.5
    count = round(0.9 * fell.area * (0.5 + 0.5 * amount))
    if count < 4 or len(fell.fallen) == 0:
        return None
    if count > MOST_STONES:
        size *= min(2.0, (count / MOST_STONES) ** (1.0 / 3.0))
        count = MOST_STONES
    from_ = fell.fallen[rng.integers(0, len(fell.fallen), count)]
    toward = rng.uniform(0.0, 2.0 * math.pi, count)
    far = (from_[:, 2] - ground) * 0.34 * rng.random(count) ** 1.6 + 0.3
    places = from_[:, :2] + far[:, None] * np.column_stack((np.cos(toward), np.sin(toward)))
    across = size * np.clip(rng.lognormal(0.0, 0.42, count), 0.4, 2.3)
    order = np.argsort(-across)  # the big ones first, at the bottom
    places, across = places[order], across[order]

    cell = 0.5
    low = places.min(axis=0) - 3.0
    columns, rows = (np.ceil((places.max(axis=0) + 3.0 - low) / cell).astype(np.int64)).tolist()
    pile = np.zeros((rows, columns))
    height = np.zeros(count)
    for k in range(count):
        # It rolls to the lowest place there is about it.
        spots = np.clip(((places[k] - low) / cell + rng.uniform(-1.2, 1.2, (3, 2))).astype(np.int64), 0,
                        (columns - 1, rows - 1))
        lowest = int(np.argmin(pile[spots[:, 1], spots[:, 0]]))
        column, row = spots[lowest]
        places[k] = low + (np.array((column, row)) + rng.random(2)) * cell
        height[k] = pile[row, column]
        pile[row, column] += 0.42 * across[k] * min(1.0, (across[k] / cell) ** 2)
    smooth = pile
    for _ in range(3):
        padded = np.pad(smooth, 1, mode="edge")
        smooth = (padded[:-2, 1:-1] + padded[2:, 1:-1] + padded[1:-1,
                                                                :-2] + padded[1:-1, 2:] + 2.0 * padded[1:-1, 1:-1]) / 6.0

    kinds = _stones(rng, 10)
    points: list[Floats] = []
    faces: list[list[int]] = []
    first = 0
    for k in range(count):
        shape, sides = kinds[k % len(kinds)]
        spun = shape * across[k] @ _turn(float(rng.uniform(0.0, 2.0 * math.pi)), rng.normal(0.0, 0.3, 2)).T
        spun += (places[k, 0], places[k, 1], ground + 0.7 * height[k] - float(spun[:, 2].min()) - 0.18 * across[k])
        points.append(spun)
        faces += [[first + i for i in side] for side in sides]
        first += len(shape)
    stones = len(faces)
    mesh = bpy.data.meshes.new(name)
    try:
        mesh.from_pydata(np.concatenate(points).tolist(), [], faces)
        mound = _mound(smooth, low, cell, ground, rng)
        if mound is not None:
            both = _together([mesh, mound], name)
            bpy.data.meshes.remove(mesh)
            bpy.data.meshes.remove(mound)
            mesh = both
        slot = np.zeros(len(mesh.polygons), dtype=np.int32)
        slot[stones:] = 1
        mesh.polygons.foreach_set("material_index", slot)
        mesh.polygons.foreach_set("use_smooth", slot == 1)
        mesh.update()
    except BaseException:
        bpy.data.meshes.remove(mesh)
        raise
    return mesh


def _turn(heading: float, tilt: Floats) -> Floats:
    """A rotation: tilted a little, then turned to a heading."""
    cos, sin = math.cos(heading), math.sin(heading)
    turned = np.array(((cos, -sin, 0.0), (sin, cos, 0.0), (0.0, 0.0, 1.0)))
    (a, b), (c, d) = (math.cos(tilt[0]), math.sin(tilt[0])), (math.cos(tilt[1]), math.sin(tilt[1]))
    leant = np.array(((1.0, 0.0, 0.0), (0.0, a, -b), (0.0, b,
                                                      a))) @ np.array(((c, 0.0, d), (0.0, 1.0, 0.0), (-d, 0.0, c)))
    return turned @ leant


def _mound(pile: Floats, low: Floats, cell: float, ground: float, rng: np.random.Generator) -> bpy.types.Mesh | None:
    """The earth and dust between the stones, a thin skin where they lie thick."""
    height = 0.85 * pile + rng.normal(0.0, 0.02, pile.shape)
    kept = height > 0.07
    if int(kept.sum()) < 4:
        return None
    # A ring of cells round it goes under the ground.
    padded = np.pad(kept, 1)
    about = padded[1:-1, 1:-1] | padded[:-2, 1:-1] | padded[2:, 1:-1] | padded[1:-1, :-2] | padded[1:-1, 2:]
    z = ground + np.where(kept, height, -0.25)
    columns, rows = np.arange(pile.shape[1]), np.arange(pile.shape[0])
    whole = about[:-1, :-1] & about[1:, :-1] & about[:-1, 1:] & about[1:, 1:]
    if not whole.any():
        return None
    x, y = (low[0] + (columns + 0.5) * cell).astype(np.float32), (low[1] + (rows + 0.5) * cell).astype(np.float32)
    return grid_mesh("agent_mound", whole, x, y, z.astype(np.float32), {})
