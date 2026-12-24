# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
The scene as a grid (``agent.scenemap``): which of its cells something is in, what in it can be
stood on, and how high it is free above that.

The grid is turned with the scene's walls (its *frame*), so that what lines up with them lines up
with the cells. Everything here is in that frame; ``turned`` leads in and out of it.
"""

from __future__ import annotations

__all__ = (
    "GROUND",
    "Copy",
    "Floor",
    "Grid",
    "Item",
    "blocks",
    "build",
    "focus",
    "gather",
    "items_of",
    "slide_max",
    "slide_min",
    "turned",
    "wall_angle",
    "whole",
    "within",
)

import math
import re
from collections.abc import Collection, Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any, cast

import _agent
import bpy
import numpy as np
import numpy.typing as npt

from ._nearest import Surface
from ._things import read as _made
from ._things import thing_of as _thing_of

Floats = npt.NDArray[np.float64]
Singles = npt.NDArray[np.float32]
Ints = npt.NDArray[np.int64]
Bools = npt.NDArray[np.bool_]

GROUND = -1  # the item of a ground nothing in the scene makes
_SURFACES = frozenset({"MESH", "CURVE", "SURFACE", "META", "FONT"})
_LEVEL = 0.64  # cos 50 degrees: steeper faces are not stood on
_WALL = 0.3  # faces nearer to upright than this are walls
_MANY = 20
_WATER = re.compile(r"(?i)\b(water|ocean|sea|river|lake|waterfall)\b")
_FINE = 1 << 18  # heights in a cell are told apart to this part of it
_MOST_CELLS = 96_000_000
_MOST_TRIANGLES = 8_000_000  # that rays are cast at
_STEPS = np.array((1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48))
_ACROSS = ((1.0, 0.0, 0.0), (-1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, -1.0, 0.0))


def turned(points: npt.NDArray[np.floating], angle: float) -> Floats:
    """Points (n x 2 or n x 3) turned by ``angle`` about the Z axis."""
    out = np.array(points, dtype=np.float64)
    c, s = math.cos(angle), math.sin(angle)
    out[..., 0], out[..., 1] = c * points[..., 0] - s * points[..., 1], s * points[..., 0] + c * points[..., 1]
    return out


# -- What there is --------------------------------------------------------------------------------


@dataclass(eq=False)
class _Shape:
    """A mesh, read once for all its copies."""

    co: Singles
    tris: npt.NDArray[np.int32]
    uses: int = 0


@dataclass(eq=False)
class Copy:
    """One mesh in the scene: an object's own, or a copy that it puts there."""

    owner: bpy.types.Object
    shape: _Shape
    matrix: Floats
    corners: Floats
    #: The frame's angle, and the box around it there (from ``items_of``).
    angle: float = 0.0
    low: Floats = field(default_factory=lambda: np.zeros(3))
    high: Floats = field(default_factory=lambda: np.zeros(3))

    def positions(self, angle: float) -> Floats:
        return turned(self.shape.co.astype(np.float64) @ self.matrix[:3, :3].T + self.matrix[:3, 3], angle)

    @property
    def triangles(self) -> npt.NDArray[np.int32]:
        """The corners, turned outwards when the copy is mirrored."""
        return self.shape.tris if np.linalg.det(self.matrix[:3, :3]) >= 0.0 else self.shape.tris[:, ::-1]


def _shape_of(obj: bpy.types.Object) -> _Shape | None:
    mesh = obj.to_mesh()
    if mesh is None:
        return None
    try:
        co = np.empty(len(mesh.vertices) * 3, dtype=np.float32)
        mesh.vertices.foreach_get("co", co)
        tris = np.empty(len(mesh.loop_triangles) * 3, dtype=np.int32)
        mesh.loop_triangles.foreach_get("vertices", tris)
    finally:
        obj.to_mesh_clear()
    return _Shape(co.reshape(-1, 3), tris.reshape(-1, 3)) if len(tris) else None


def gather(without: Collection[bpy.types.Object] = ()) -> list[Copy]:
    """What is seen of the scene and has a surface."""
    bpy.context.view_layer.update()
    shapes: dict[int, _Shape | None] = {}
    shown: dict[int, bool] = {obj.session_uid: False for obj in without}
    copies: list[Copy] = []
    for instance in bpy.context.evaluated_depsgraph_get().object_instances:
        obj = instance.object
        if obj is None or obj.type not in _SURFACES:
            continue
        copied = bool(instance.is_instance) and instance.parent is not None
        owner = cast(bpy.types.Object, cast(Any, instance.parent if copied else obj).original)
        key = owner.session_uid
        if key not in shown:
            shown[key] = owner.visible_get() and owner.display_type not in {'WIRE', 'BOUNDS'}
        if not shown[key] or (not copied and not instance.show_self):
            continue
        data = cast(Any, obj.data).as_pointer() if isinstance(obj.data, bpy.types.Mesh) else obj.as_pointer()
        if data not in shapes:
            shapes[data] = _shape_of(obj)
        shape = shapes[data]
        if shape is None:
            continue
        shape.uses += 1
        matrix = np.array(cast(Any, instance.matrix_world), dtype=np.float64)
        box = np.array([corner[:] for corner in obj.bound_box], dtype=np.float64)
        copies.append(Copy(owner, shape, matrix, box @ matrix[:3, :3].T + matrix[:3, 3]))
    return copies


def wall_angle(copies: Sequence[Copy]) -> float:
    """How far the scene's walls are turned off the X and Y axes, between -45 and 45 degrees, in radians; 0 when
    they have no one direction."""
    total, every = 0.0 + 0.0j, 0.0
    seen: set[int] = set()
    for copy in copies:
        if copy.shape.uses > 1 and id(copy.shape) in seen:
            continue
        seen.add(id(copy.shape))
        co = copy.positions(0.0)[copy.shape.tris]
        normal = np.cross(co[:, 1] - co[:, 0], co[:, 2] - co[:, 0])
        flat = np.hypot(normal[:, 0], normal[:, 1])
        upright = (flat > 0.0) & (np.abs(normal[:, 2]) < _WALL * flat)  # none of those without an area
        if upright.any():
            area = flat[upright]
            total += complex(np.sum(area * ((normal[upright, 0] + 1j * normal[upright, 1]) / area) ** 4))
            every += float(area.sum())
    if abs(total) < 0.35 * every or every <= 0.0:
        return 0.0
    angle = math.atan2(total.imag, total.real) / 4.0
    return 0.0 if abs(angle) < math.radians(0.3) else angle


@dataclass(eq=False)
class Item:
    """A thing of the scene: an object, or what is made of several (a rig's figure, a made house)."""

    name: str
    lead: bpy.types.Object
    #: What made it (a kind of ``agent.create``), or the type of its object.
    what: str
    copies: list[int] = field(default_factory=list[int])
    low: Floats = field(default_factory=lambda: np.full(3, np.inf))
    high: Floats = field(default_factory=lambda: np.full(3, -np.inf))
    #: The Empty it belongs to with others.
    group: str | None = None
    #: Others are inside it, with walls of it around them.
    room: bool = False
    #: Many copies that one object spreads about, such as trees: nothing stands on them.
    scatter: bool = False
    #: Those walls show their backs to the inside, which is a room all the same.
    inside_out: bool = False

    @property
    def plan(self) -> float:
        """The area of the box around it, seen from above."""
        return float(np.prod(np.maximum(self.high - self.low, 0.0)[:2]))

    def add(self, points: Floats) -> None:
        self.low = np.minimum(self.low, points.min(axis=0))
        self.high = np.maximum(self.high, points.max(axis=0))


def within(inner: Item, outer: Item) -> bool:
    """Whether most of an item's box is in another's."""
    shared = np.minimum(inner.high, outer.high) - np.maximum(inner.low, outer.low)
    size = np.maximum(inner.high - inner.low, 1e-9)
    return bool(np.all(shared > 0.9 * size) and np.prod(size) < 0.5 * np.prod(np.maximum(outer.high - outer.low, 1e-9)))


def focus(items: Sequence[Item]) -> tuple[Floats, Floats, list[Item]]:
    """The box of what the scene is about: a ground or a sky far larger than all the rest is left out."""
    kept = sorted(items, key=lambda item: -item.plan)
    giants: list[Item] = []
    while len(kept) > 1:
        rest = kept[1:]
        low, high = np.min([item.low for item in rest], axis=0), np.max([item.high for item in rest], axis=0)
        if kept[0].room or kept[0].plan <= 6.0 * max(float(np.prod((high - low)[:2])), 1e-12):
            break
        giants.append(kept.pop(0))
    return np.min([item.low for item in kept], axis=0), np.max([item.high for item in kept], axis=0), giants


def items_of(copies: Sequence[Copy], angle: float) -> list[Item]:
    """What the scene is made of, the largest first: each copy belongs to one item. ``angle``: the frame's."""
    owners: dict[bpy.types.Object, Item] = {}
    if len(copies):
        boxes = turned(np.stack([copy.corners for copy in copies]), -angle)
        for copy, low, high in zip(copies, boxes.min(axis=1), boxes.max(axis=1), strict=True):
            copy.low, copy.high, copy.angle = low, high, angle
    for index, copy in enumerate(copies):
        item = owners.get(copy.owner)
        if item is None:
            item = owners[copy.owner] = Item(copy.owner.name, copy.owner, copy.owner.type)
        item.copies.append(index)
    for item in owners.values():
        item.low = np.min([copies[at].low for at in item.copies], axis=0)
        item.high = np.max([copies[at].high for at in item.copies], axis=0)
    if not owners:
        return []
    low, high, _giants = focus(list(owners.values()))
    scene = max(float(np.prod((high - low)[:2])), 1e-12)

    def join(leads: Iterable[tuple[bpy.types.Object, bpy.types.Object]]) -> None:
        """Put owners together under a lead each."""
        whole_: dict[bpy.types.Object, list[bpy.types.Object]] = {}
        for owner, lead in leads:
            whole_.setdefault(lead, []).append(owner)
        for lead, members in whole_.items():
            if members == [lead]:
                continue
            parts = [owners[member] for member in members]
            made = Item(lead.name, lead, lead.type)
            for part in parts:
                made.copies.extend(part.copies)
                made.add(np.stack((part.low, part.high)))
            for member in members:
                del owners[member]
            owners[lead] = made

    # What agent.create made is one thing, but a town that is the scene is not.
    made_of: list[tuple[bpy.types.Object, bpy.types.Object]] = []
    for owner in owners:
        thing = _thing_of(owner)
        if thing is not None:
            made_of.append((owner, thing))
    sizes: dict[bpy.types.Object, tuple[Floats, Floats, int]] = {}
    for owner, thing in made_of:
        box = owners[owner]
        was = sizes.get(thing, (box.low, box.high, 0))
        sizes[thing] = (np.minimum(was[0], box.low), np.maximum(was[1], box.high), was[2] + 1)

    def large(thing: bpy.types.Object) -> bool:
        lo, hi, count = sizes[thing]
        return count > 5 and float(np.prod((hi - lo)[:2])) > 0.5 * scene

    join((owner, thing) for owner, thing in made_of if not large(thing))

    # Parts parented to what they are parts of: not the chairs parented to a room.
    walls: dict[int, Surface | None] = {}

    def carrier(obj: bpy.types.Object) -> bpy.types.Object:
        at = obj
        while (parent := at.parent) is not None:
            if parent.type == 'ARMATURE':
                at = parent
                continue
            if parent not in owners or parent.type == 'EMPTY':
                break
            mine, its = owners.get(at), owners[parent]
            if mine is not None and mine.plan > 1.5 * its.plan:
                break
            middle = 0.5 * (owners[obj].low + owners[obj].high)
            if _holds(copies, its, middle, owners[obj].plan, walls):
                break
            room = 0.5 * float(np.max(its.high - its.low))
            if not bool(np.all((middle > its.low - room) & (middle < its.high + room))):
                break
            at = parent
        return at

    join([(owner, carrier(owner)) for owner in owners])
    all_plan = float(np.prod((np.max([item.high for item in owners.values()], axis=0)
                              - np.min([item.low for item in owners.values()], axis=0))[:2]))

    # An Empty over parts that are close together (an imported chair) is a thing; over a set of things, a group.
    empties: dict[bpy.types.Object, list[bpy.types.Object]] = {}
    for owner in owners:
        parent = owner.parent
        if parent is not None and parent.type == 'EMPTY' and _made(parent) is None:
            empties.setdefault(parent, []).append(owner)
    for empty, members in empties.items():
        boxes = [owners[member] for member in members]
        lo, hi = np.min([box.low for box in boxes], axis=0), np.max([box.high for box in boxes], axis=0)
        around = max(float(np.prod((hi - lo)[:2])), 1e-12)
        if len(members) > 1 and around < 0.4 * all_plan and sum(box.plan for box in boxes) > 0.3 * around:
            join([(member, empty) for member in members])
        else:
            for box in boxes:
                box.group = empty.name

    for item in owners.values():
        item.scatter = len(item.copies) >= _MANY and len({copies[at].owner for at in item.copies[:200]}) == 1
    items = sorted(owners.values(), key=lambda item: (-item.plan * max(float(item.high[2] - item.low[2]), 1e-3), item.name))
    for item in items:
        record = _made(item.lead)
        if record is not None:
            item.what = str(record["kind"])
        elif isinstance(item.lead.data, bpy.types.Mesh) and len(item.lead.data.materials) and all(
                material is not None and _WATER.search(material.name) for material in item.lead.data.materials):
            item.what = "WATER"
    for outer in [item for item in items if not item.scatter][:12]:
        if outer.high[2] - outer.low[2] > 1.5:
            _walls_around(outer, copies, items, angle)
    return items


def _holds(copies: Sequence[Copy], outer: Item, middle: Floats, plan: float, walls: dict[int, Surface | None]) -> bool:
    """Whether something parented to an item is not a part of it but stands on it or in it: on a floor, on a wide
    ground, in a room."""
    size = outer.high - outer.low
    if (size[2] < 0.06 * max(size[:2]) and middle[2] > outer.high[2]) or (outer.plan > 100.0 and plan < 0.02 * outer.plan):
        return True
    if size[2] <= 1.5:
        return False
    if id(outer) not in walls:
        walls[id(outer)] = _walls_of(copies, outer)
    return _seen_around(walls[id(outer)], (middle - outer.low)[None]) is not None


def _walls_of(copies: Sequence[Copy], item: Item) -> Surface | None:
    """An item's faces, from the low corner of its box; None for too many."""
    parts = [copies[at] for at in item.copies[:200]]
    if sum(len(part.shape.tris) for part in parts) > 2_000_000:
        return None
    firsts = np.cumsum([0, *(len(part.shape.co) for part in parts)]).tolist()
    return Surface(np.concatenate([part.positions(-part.angle) for part in parts]) - item.low,
                   np.concatenate([part.triangles + first for part, first in zip(parts, firsts[:-1], strict=True)]))


def _seen_around(walls: Surface | None, probes: Floats) -> bool | None:
    """None unless from at least half the probes a thing's upright faces are seen on three of four sides; then
    whether those are their backs."""
    if walls is None:
        return None
    way = np.tile(np.array(_ACROSS), (len(probes), 1))
    hit, _far = walls.cast(np.repeat(probes, 4, axis=0), way)
    normal = walls.normals(np.maximum(hit, 0))
    upright = (hit >= 0) & (np.abs(normal[:, 2]) < _WALL)
    if (upright.reshape(-1, 4).sum(axis=1) >= 3).mean() < 0.5:
        return None
    backs = upright & (np.einsum("nk,nk->n", normal, way) > 0.0)
    return int(backs.sum()) > 0.5 * int(upright.sum())


def _walls_around(outer: Item, copies: Sequence[Copy], items: Sequence[Item], angle: float) -> None:
    """Whether an item is a room: from what is inside it (things, the camera), walls of it are seen all around."""
    probes = [0.5 * (inner.low + inner.high) for inner in items if inner is not outer and within(inner, outer)][:8]
    camera = bpy.context.scene.camera
    if camera is not None:
        eye = turned(np.array(camera.matrix_world.translation, dtype=np.float64), -angle)
        if np.all((eye > outer.low) & (eye < outer.high)):
            probes.append(eye)
    if not probes:
        return
    backs = _seen_around(_walls_of(copies, outer), np.array(probes) - outer.low)
    outer.room, outer.inside_out = backs is not None, bool(backs)


# -- The grid -------------------------------------------------------------------------------------


def _lattice(corners: Singles, spacing: float) -> tuple[Singles, Ints]:
    """Points no further apart than ``spacing`` over triangles (n x 3 x 3), and the triangle of each."""
    sides = np.linalg.norm(corners[:, (1, 2, 0)] - corners, axis=2)
    longest = sides.max(axis=1)
    tiny = longest <= 0.5 * spacing
    points, of = [corners[tiny].mean(axis=1)], [np.flatnonzero(tiny)]
    rest = np.flatnonzero(~tiny)
    if len(rest):
        # Rows along the shortest side, from the corner across from it.
        short = sides[rest].argmin(axis=1)
        ordered = np.stack([corners[rest, (short + k) % 3] for k in (2, 0, 1)], axis=1)
        long_ = np.searchsorted(_STEPS, np.ceil(longest[rest] / spacing).clip(1, _STEPS[-1]))
        wide = np.searchsorted(_STEPS, np.ceil(sides[rest].min(axis=1) / spacing).clip(1, _STEPS[-1]))
        code = long_ * len(_STEPS) + wide
        order = np.argsort(code, kind="stable")
        starts = np.concatenate(([0], np.flatnonzero(np.diff(code[order])) + 1))
        for here in np.split(order, starts[1:]):
            n, m = int(_STEPS[long_[here[0]]]), int(_STEPS[wide[here[0]]])
            s, t = np.meshgrid(np.arange(1, n + 1) / n, np.arange(m + 1) / m, indexing="ij")
            weights = np.column_stack([1.0 - s.ravel(), (s * (1.0 - t)).ravel(), (s * t).ravel()])
            weights = np.concatenate(([(1.0, 0.0, 0.0)], weights)).astype(np.float32)
            flat = ordered[here].transpose(0, 2, 1).reshape(-1, 3) @ weights.T
            points.append(flat.reshape(-1, 3, len(weights)).transpose(0, 2, 1).reshape(-1, 3))
            of.append(np.repeat(rest[here], len(weights)))
    return np.concatenate(points).astype(np.float32), np.concatenate(of).astype(np.int64)


def _cut(corners: Singles, spacing: float, low: Floats, high: Floats) -> tuple[Singles, Ints]:
    """The triangles that reach into a box, those large for its cells in pieces; and which each is of."""
    of = np.arange(len(corners))
    done: list[Singles] = []
    whose: list[Ints] = []
    limit = float(_STEPS[-1]) * spacing
    while len(corners):
        inside = np.all((corners.max(axis=1) >= low) & (corners.min(axis=1) <= high), axis=1)
        corners, of = corners[inside], of[inside]
        sides = np.linalg.norm(corners[:, (1, 2, 0)] - corners, axis=2)
        large = sides.max(axis=1) > limit
        done.append(corners[~large])
        whose.append(of[~large])
        corners, of = corners[large], of[large]
        if not len(corners):
            break
        at = sides[large].argmax(axis=1)
        a, b, c = (corners[np.arange(len(corners)), (at + k) % 3] for k in range(3))
        middle = 0.5 * (a + b)
        corners = np.concatenate((np.stack((a, middle, c), axis=1), np.stack((middle, b, c), axis=1)))
        of = np.concatenate((of, of))
    if not done:
        return corners, of
    return np.concatenate(done), np.concatenate(whose)


def _up(corners: npt.NDArray[np.floating]) -> Floats:
    """How level triangles lie: 1 looking up, 0 upright, -1 looking down."""
    normal = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    return normal[:, 2] / np.maximum(np.linalg.norm(normal, axis=1), 1e-30)


@dataclass(eq=False)
class Floor:
    """Connected cells that can be stood on, one above each place of the plan."""

    item: int
    columns: Ints  # their place in the plan
    z: Floats
    ceiling: Floats  # where the next thing above is, infinite for the open sky
    owners: Ints  # the item each is of


@dataclass(eq=False)
class Grid:
    """What fills a box of the scene, in cells."""

    low: Floats
    cell: float
    tall: float  # the cells' height
    dims: tuple[int, int, int]
    #: The numbers of the filled cells, ``(x * ny + y) * nz + z``, in order.
    filled: Ints
    floors: list[Floor]
    #: All that is level: the place in the plan, the height and the item of each.
    level: tuple[Ints, Floats, Ints]
    surface: Surface
    #: The item each triangle of ``surface`` is of.
    triangle_items: Ints
    #: How many copies were too many triangles to cast rays at.
    unseen: int = 0

    def above(self, columns: Ints, z: Floats) -> Floats:
        """Where the first thing over each column's height ``z`` begins (infinite for nothing), a cell's
        height or more above it."""
        nz = self.dims[2]
        layer = np.clip(np.floor((z - self.low[2]) / self.tall).astype(np.int64) + 1, 0, nz)
        start = columns * nz + layer
        at = np.searchsorted(self.filled, start)
        found = self.filled[np.minimum(at, len(self.filled) - 1)] if len(self.filled) else np.full(len(start), -1)
        ok = (at < len(self.filled)) & (found < (columns + 1) * nz) & (layer < nz)
        return np.where(ok, self.low[2] + (found - columns * nz) * self.tall, np.inf)

    def centres(self, columns: Ints) -> Floats:
        """The middles of columns in the plan."""
        ny = self.dims[1]
        return self.low[:2] + (np.column_stack((columns // ny, columns % ny)) + 0.5) * self.cell

    def cast(self, origins: Floats, directions: Floats, reach: float = math.inf) -> tuple[Ints, Floats]:
        """The first triangle rays hit, and how far off; from and in the frame."""
        return self.surface.cast(origins - self.low, directions, reach=reach)


def _largest(copies: Sequence[Copy], shape: _Shape) -> float:
    """By how much a shape is scaled up in its largest copy."""
    linear = np.stack([copy.matrix[:3, :3] for copy in copies if copy.shape is shape])
    return max(float(np.linalg.norm(linear, axis=1).max()), 1e-12)


def _once(shape: _Shape, spacing: float) -> tuple[Singles, Singles]:
    """Points on a mesh at most ``spacing`` apart, few to a place, with their normals: for all its copies."""
    corners, _of = _cut(shape.co[shape.tris], spacing, np.full(3, -np.inf), np.full(3, np.inf))
    points, of = _lattice(corners, spacing)
    normal = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-30)
    cells = np.floor(points / spacing).astype(np.int64)
    cells = np.column_stack((cells - cells.min(axis=0), np.round(normal[of] * 1.4).astype(np.int64) + 1))
    code = np.zeros(len(cells), dtype=np.int64)
    for column, span in zip(cells.T, cells.max(axis=0) + 1, strict=True):
        code = code * span + column
    _values, first = np.unique(code, return_index=True)
    return points[first], normal[of[first]].astype(np.float32)


def _fill(copies: Sequence[Copy], items: Sequence[Item], angle: float, low: Floats, dims: tuple[int, int, int],
          cell: float, tall: float) -> tuple[Bools, Ints, Floats, Ints, Bools]:
    """The filled cells, and what is level in them: the cell's number, the height, the item, and whether it looks
    up. Of an item's own in one cell it is the highest, but one that looks up before one that looks down."""
    nx, ny, nz = dims
    filled = np.zeros(nx * ny * nz, dtype=np.bool_)
    size = np.array((cell, cell, tall))
    high = low + np.array(dims) * size
    spacing = 0.6 * min(cell, 1.6 * tall)
    keys: list[Ints] = []
    heights: list[Floats] = []
    whose: list[Ints] = []
    upward: list[Bools] = []

    def put(points: Singles, up: npt.NDArray[np.floating], item: int) -> None:
        """Fill in points, from the box's low corner."""
        x, y, z = (points[:, axis] * np.float32(1.0 / size[axis]) for axis in range(3))
        within = (x >= 0) & (x < nx) & (y >= 0) & (y < ny) & (z >= 0) & (z < nz)
        if not within.all():
            x, y, z, up = x[within], y[within], z[within], up[within]
        layer = z.astype(np.int32)
        flat = (x.astype(np.int64) * ny + y.astype(np.int32)) * nz + layer
        filled[flat] = True
        if items[item].scatter:
            return
        level = np.abs(up) >= _LEVEL
        if level.any():
            # The cell, whether it looks up and the height in the cell as one number, to sort them at once.
            part = np.clip((z[level] - layer[level]) * _FINE, 0, _FINE - 1).astype(np.int64)
            code = np.sort((flat[level] * 2 + (up[level] > 0.0)) * _FINE + part)
            code = code[np.append(np.diff(code // (2 * _FINE)) != 0, True)]
            cell_ = code // (2 * _FINE)
            keys.append(cell_)
            heights.append(low[2] + (cell_ % nz + (code % _FINE + 0.5) / _FINE) * tall)
            whose.append(np.full(len(code), item, dtype=np.int64))
            upward.append((code // _FINE) % 2 == 1)

    kept: dict[int, tuple[Singles, Singles]] = {}
    for number, item in enumerate(items):
        alike: dict[int, list[Copy]] = {}
        for copy in (copies[index] for index in item.copies):
            if np.any(copy.high < low) or np.any(copy.low > high):
                continue
            if copy.shape.uses < 4:
                co = (copy.positions(-angle) - low).astype(np.float32)
                corners, _of = _cut(co[copy.triangles], spacing, np.zeros(3), high - low)
                points, of = _lattice(corners, spacing)
                put(points, _up(corners)[of], number)
            else:
                alike.setdefault(id(copy.shape), []).append(copy)
        for key, same in alike.items():
            if key not in kept:
                kept[key] = _once(same[0].shape, spacing / _largest(copies, same[0].shape))
            points, normals = kept[key]
            for first in range(0, len(same), max(1, 2_000_000 // len(points))):
                matrices = np.stack([copy.matrix for copy in same[first:first + max(1, 2_000_000 // len(points))]])
                world = points.astype(np.float64) @ matrices[:, :3, :3].transpose(0, 2, 1) + matrices[:, None, :3, 3]
                across = normals.astype(np.float64) @ np.linalg.pinv(matrices[:, :3, :3])
                up = across[..., 2] / np.maximum(np.linalg.norm(across, axis=2), 1e-30)
                put((turned(world.reshape(-1, 3), -angle) - low).astype(np.float32), up.ravel(), number)
    if not keys:
        none = np.zeros(0, dtype=np.int64)
        return filled, none, np.zeros(0), none, np.zeros(0, dtype=np.bool_)
    return filled, np.concatenate(keys), np.concatenate(heights), np.concatenate(whose), np.concatenate(upward)


def _rays(copies: Sequence[Copy], items: Sequence[Item], angle: float, low: Floats, high: Floats) -> tuple[Surface, Ints, int]:
    """The triangles of what reaches into the box, whole things, the largest first up to a limit."""
    positions: list[Floats] = []
    tris: list[npt.NDArray[np.int32]] = []
    whose: list[Ints] = []
    verts, total, unseen = 0, 0, 0
    wanted: list[tuple[int, Copy]] = []
    for number, item in enumerate(items):
        for copy in (copies[index] for index in item.copies):
            if not (np.any(copy.high < low) or np.any(copy.low > high)):
                if item.scatter and len(item.copies) * len(copy.shape.tris) > 500_000:
                    continue  # a wood is not something to be inside of
                wanted.append((number, copy))
    wanted.sort(key=lambda entry: -float(np.ptp(entry[1].corners, axis=0).max()))
    for number, copy in wanted:
        if total + len(copy.shape.tris) > _MOST_TRIANGLES:
            unseen += 1
            continue
        positions.append(copy.positions(-angle) - low)
        tris.append(copy.triangles + verts)
        whose.append(np.full(len(copy.shape.tris), number, dtype=np.int64))
        verts += len(copy.shape.co)
        total += len(copy.shape.tris)
    if not tris:
        far = np.array(((0.0, 0.0, -1e6), (1.0, 0.0, -1e6), (0.0, 1.0, -1e6)))
        return Surface(far, np.array(((0, 1, 2),))), np.array([GROUND]), unseen
    return Surface(np.concatenate(positions), np.concatenate(tris)), np.concatenate(whose), unseen


def build(copies: Sequence[Copy], items: Sequence[Item], angle: float, low: Floats, high: Floats, cell: float,
          tall: float, *, ground: float | None = None, afloat: bool = False) -> Grid:
    """The grid of the box ``low`` to ``high`` of the frame. ``ground``: a floor nothing in the scene makes.
    ``afloat``: water is a floor too."""
    dims = cast("tuple[int, int, int]", tuple(int(v) for v in np.maximum(
        np.ceil((high - low) / np.array((cell, cell, tall)) - 1e-6), 1)))
    if math.prod(dims) > _MOST_CELLS:
        raise ValueError(f"{dims[0]} x {dims[1]} x {dims[2]} cells are too many")
    nx, ny, nz = dims
    filled, keys, z, owners, looks_up = _fill(copies, items, angle, low, dims, cell, tall)
    if ground is not None and low[2] <= ground < low[2] + nz * tall:
        layer = int((ground - low[2]) / tall)
        under = np.arange(nx * ny) * nz + layer
        filled[under] = True
        keys = np.concatenate((keys, under))
        z = np.concatenate((z, np.full(len(under), ground)))
        owners = np.concatenate((owners, np.full(len(under), GROUND)))
        looks_up = np.concatenate((looks_up, np.ones(len(under), dtype=np.bool_)))
    surface, triangle_items, unseen = _rays(copies, items, angle, low, high)
    grid = Grid(low, cell, tall, dims, np.flatnonzero(filled), [], (keys // nz, z, owners), surface, triangle_items, unseen)
    del filled
    if not len(keys):
        return grid
    # One thing to stand on in a cell: the highest, but what looks up before what looks down.
    order = np.lexsort((z, looks_up, keys))
    order = order[np.append(np.diff(keys[order]) != 0, True)]
    keys, z, owners, looks_up = keys[order], z[order], owners[order], looks_up[order]
    columns = keys // nz
    ceiling = grid.above(columns, z)
    water = np.array([item.what == "WATER" for item in items] + [False], dtype=np.bool_)
    keep = (ceiling - z > 0.75 * tall) & (afloat | ~water[owners])
    keys, columns, z, owners, ceiling = keys[keep], columns[keep], z[keep], owners[keep], ceiling[keep]
    looks_up = looks_up[keep]
    if not len(keys):
        return grid

    # What looks out at the backs of faces, to at least three of five sides, is inside something solid;
    # so is what stands on the back of a face, with the back of another overhead.
    rooms = np.array([item.inside_out for item in items] + [False], dtype=np.bool_)
    start = np.column_stack((grid.centres(columns), z + 0.6 * tall))
    backs = np.zeros(len(keys), dtype=np.int64)
    for way in ((0.0, 0.0, 1.0), *_ACROSS):
        hit, far = grid.cast(start, np.broadcast_to(np.array(way), start.shape))
        found = hit >= 0
        facing = surface.normals(hit[found]) @ np.array(way)
        behind = (facing > 1e-6) & ~rooms[triangle_items[hit[found]]]
        backs[found] += behind * np.where(looks_up[found] | (way[2] == 0.0), 1, 3)
        if way[2]:
            backs[found] += 3 * water[triangle_items[hit[found]]]  # the bed of a lake
            # Rays tell a ceiling's height better than cells do.
            ceiling = np.where(np.isfinite(ceiling), np.clip(start[:, 2] + far, ceiling, ceiling + tall), ceiling)
    keep = backs < 3
    keys, columns, z, owners, ceiling = keys[keep], columns[keep], z[keep], owners[keep], ceiling[keep]
    if not len(keys):
        return grid

    # Neighbours at nearly the same height are one floor.
    pairs: list[Ints] = []
    steps = math.ceil(0.8 * cell / tall)
    for step, inside in ((ny, columns // ny < nx - 1), (1, columns % ny < ny - 1)):
        here = np.flatnonzero(inside)
        for layer in range(-steps, steps + 1):
            wanted = keys[here] + step * nz + layer
            at = np.minimum(np.searchsorted(keys, wanted), len(keys) - 1)
            joined = (keys[at] == wanted) & (np.abs(z[at] - z[here]) <= 0.8 * cell)
            pairs.append(np.column_stack((here[joined], at[joined])))
    links = np.concatenate(pairs).astype(np.int32)
    labels = np.arange(len(keys))
    if len(links):
        found, _joined = _agent.edge_components(len(keys), np.ascontiguousarray(links).ravel())
        labels = np.frombuffer(found, dtype=np.int32).astype(np.int64)
    order = np.lexsort((z, columns, labels))
    starts = np.concatenate(([0], np.flatnonzero(np.diff(labels[order])) + 1))
    for part in np.split(order, starts[1:]):
        first = np.concatenate(([True], np.diff(columns[part]) != 0))  # one height at each place
        part = part[first]
        of_items, counts = np.unique(owners[part], return_counts=True)
        grid.floors.append(Floor(int(of_items[counts.argmax()]), columns[part], z[part], ceiling[part], owners[part]))
    grid.floors.sort(key=lambda floor: -len(floor.columns))
    return grid


# -- Boxes of cells -------------------------------------------------------------------------------


def _slide(values: Any, width: int, axis: int, pick: Any) -> Any:
    out, done = np.moveaxis(values, axis, 0), 1
    while done < width:
        step = min(done, width - done)
        out = pick(out[:-step], out[step:])
        done += step
    return np.moveaxis(out, 0, axis)


def slide_min(values: Any, wide: int, deep: int) -> Any:
    """The least of each ``wide`` x ``deep`` box of an array; each axis is a box less one shorter."""
    return _slide(_slide(values, wide, 0, np.minimum), deep, 1, np.minimum)


def slide_max(values: Any, wide: int, deep: int) -> Any:
    """The greatest of each ``wide`` x ``deep`` box of an array."""
    return _slide(_slide(values, wide, 0, np.maximum), deep, 1, np.maximum)


def blocks(free: Bools, most: int, least: int) -> list[tuple[int, int, int, int]]:
    """The largest empty rectangles of a plan, one after another and apart: ``(x, y, wide, deep)`` in cells, up
    to ``most`` of them, each at least ``least`` cells wide and deep."""
    left = free.copy()
    found: list[tuple[int, int, int, int]] = []
    while len(found) < most:
        # How many free cells there are up to each one, along Y.
        run = np.zeros((left.shape[0], left.shape[1] + 1), dtype=np.int32)
        for y in range(left.shape[1]):
            run[:, y + 1] = np.where(left[:, y], run[:, y] + 1, 0)
        run = run[:, 1:]
        best = (0, 0, 0, 0, 0)
        depths = np.unique(np.round(np.geomspace(least, max(int(run.max()), least), 48)).astype(np.int64))
        for deep in depths[::-1].tolist():
            if deep * left.shape[0] <= best[0]:
                continue
            tall = run >= deep
            wide = np.zeros(left.shape[1], dtype=np.int32)
            most_wide, spot = 0, (0, 0)
            for x in range(left.shape[0]):
                wide = np.where(tall[x], wide + 1, 0)
                y = int(wide.argmax())
                if wide[y] > most_wide:
                    most_wide, spot = int(wide[y]), (x, y)
            if most_wide >= least and most_wide * deep > best[0]:
                best = (most_wide * deep, spot[0] - most_wide + 1, spot[1] - deep + 1, most_wide, deep)
        if not best[0]:
            break
        _area, x, y, wide_, deep_ = best
        found.append((x, y, wide_, deep_))
        left[x:x + wide_, y:y + deep_] = False
    return found


def whole(floor: Floor, grid: Grid) -> tuple[Floats, Floats, Ints, tuple[int, int]]:
    """A floor as arrays over its part of the plan: heights and ceilings (NaN and minus infinity off it), its
    items, and where in the grid that part begins."""
    ny = grid.dims[1]
    x, y = floor.columns // ny, floor.columns % ny
    x0, y0 = int(x.min()), int(y.min())
    shape = int(x.max()) - x0 + 1, int(y.max()) - y0 + 1
    z, ceiling = np.full(shape, np.nan), np.full(shape, -np.inf)
    owners = np.full(shape, GROUND - 1, dtype=np.int64)
    z[x - x0, y - y0], ceiling[x - x0, y - y0], owners[x - x0, y - y0] = floor.z, floor.ceiling, floor.owners
    return z, ceiling, owners, (x0, y0)
