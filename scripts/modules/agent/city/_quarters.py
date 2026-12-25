# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
What stands out of doors in a town's districts: a market's stalls, a park's paths and trees, fields
and barns, chimneys, and the hedges, fences and walls between the lots.

Things that come again (a stall, a bench) are one mesh for the whole town. What follows the land (paths,
fences, crops) is one mesh for its district.
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import cast

import bpy
import numpy as np
import numpy.typing as npt
from mathutils import Matrix

from ..building._plan import Colour, Faces, materials
from ..parts import stamp
from .layout import inset
from .zoning import District, middle_of

Floats = npt.NDArray[np.float64]
Bools = npt.NDArray[np.bool_]
Place = Sequence[float] | Floats

#: On an object of a district: the district's name.
DISTRICT = "agent_district"
#: What the blocks are laid with, in the order of the ground's materials (``District.ground``).
GROUNDS: dict[str, tuple[str, Colour]] = {
    "GRASS": ("AgentCity_yard", (0.16, 0.22, 0.09, 1.0)), "PAVING": ("AgentCity_paving", (0.42, 0.39, 0.34, 1.0)),
    "HARD": ("AgentCity_hard", (0.2, 0.19, 0.18, 1.0))}
_PIECE = "agent_town_piece"  # on a mesh that comes again: which it is
_COLOURS: dict[str, Colour] = {
    "path": (0.5, 0.43, 0.31, 1.0), "stone": (0.55, 0.53, 0.49, 1.0), "water": (0.05, 0.13, 0.17, 1.0),
    "timber": (0.23, 0.14, 0.075, 1.0), "boards": (0.33, 0.2, 0.12, 1.0), "barn": (0.3, 0.07, 0.045, 1.0),
    "thatch": (0.34, 0.25, 0.11, 1.0), "hedge": (0.055, 0.12, 0.03, 1.0), "brick": (0.32, 0.12, 0.075, 1.0),
    "iron": (0.09, 0.1, 0.11, 1.0), "soil": (0.13, 0.08, 0.045, 1.0), "wheat": (0.55, 0.4, 0.12, 1.0),
    "greens": (0.12, 0.26, 0.05, 1.0), "cloth_white": (0.8, 0.78, 0.7, 1.0), "cloth_red": (0.5, 0.05, 0.04, 1.0),
    "cloth_blue": (0.05, 0.13, 0.35, 1.0), "cloth_green": (0.05, 0.25, 0.1, 1.0), "cloth_gold": (0.62, 0.38, 0.05, 1.0),
    "fruit_red": (0.55, 0.06, 0.03, 1.0), "fruit_gold": (0.75, 0.4, 0.04, 1.0)}
_CLOTHS = ("cloth_red", "cloth_blue", "cloth_green", "cloth_gold")
_PATH = 2.2  # metres: a park path's width
_LIFT = 0.04  # metres a path stands above the grass
_MOST_TREES = 400  # in one garden or park


@dataclass(frozen=True)
class Stand:
    """A rectangle on the ground: the middle of its front, the way its front runs, its front and its depth."""

    at: tuple[float, float]
    facing: float
    wide: float
    deep: float

    def seen(self, points: Floats) -> Floats:
        """Points as this sees them: along its front from the middle, and in from it."""
        across = np.array((math.cos(self.facing), math.sin(self.facing)))
        away = points - np.array(self.at)
        return np.stack((away @ across, away @ np.array((-across[1], across[0]))), axis=-1)

    def outside(self, points: Floats) -> Floats:
        """How far points are from it: 0 inside."""
        seen = self.seen(points)
        return np.hypot(np.maximum(np.abs(seen[..., 0]) - 0.5 * self.wide, 0.0),
                        np.maximum(np.maximum(-seen[..., 1], seen[..., 1] - self.deep), 0.0))


# -- Outlines -------------------------------------------------------------------------------------


def _inside(points: Floats, outline: Floats) -> Bools:
    after = np.roll(outline, -1, axis=0)
    y = points[:, 1, None]
    crosses = (outline[:, 1] > y) != (after[:, 1] > y)
    rise = np.where(crosses, after[:, 1] - outline[:, 1], 1.0)
    at = outline[:, 0] + (y - outline[:, 1]) / rise * (after[:, 0] - outline[:, 0])
    return np.logical_xor.reduce(crosses & (points[:, 0, None] < at), axis=1)


def _to_edge(points: Floats, outline: Floats) -> Floats:
    """How far points are from an outline's sides."""
    sides = np.roll(outline, -1, axis=0) - outline
    away = points[:, None] - outline
    along = np.clip((away * sides).sum(-1) / np.maximum((sides * sides).sum(-1), 1e-12), 0.0, 1.0)
    return np.linalg.norm(away - along[..., None] * sides, axis=-1).min(axis=1)


def heart(outline: Floats) -> tuple[Floats, float]:
    """The place in an outline farthest from its sides, near its middle for choice, and how far that is."""
    low, high = outline.min(axis=0), outline.max(axis=0)
    grid = np.stack(np.meshgrid(*(np.linspace(low[k], high[k], 25) for k in (0, 1))), axis=-1).reshape(-1, 2)
    spots = np.concatenate((middle_of(outline)[0][None], grid))
    room = np.where(_inside(spots, outline), _to_edge(spots, outline), -1.0)
    best = int(np.argmax(room - 0.15 * np.linalg.norm(spots - spots[0], axis=1)))
    return spots[best], float(room[best])


def _long_way(outline: Floats) -> Floats:
    """The way an outline is longest."""
    away = outline - outline.mean(axis=0)
    _values, ways = np.linalg.eigh(away.T @ away)
    return ways[:, 1]


def _reach(outline: Floats, start: Floats, way: Floats) -> float:
    """How far it is from inside an outline to its side, one way."""
    sides = np.roll(outline, -1, axis=0) - outline
    turn = way[0] * sides[:, 1] - way[1] * sides[:, 0]
    away = outline - start
    with np.errstate(divide="ignore", invalid="ignore"):
        far = (away[:, 0] * sides[:, 1] - away[:, 1] * sides[:, 0]) / turn
        along = (away[:, 0] * way[1] - away[:, 1] * way[0]) / turn
    hit = (np.abs(turn) > 1e-9) & (far > 1e-6) & (along >= -1e-9) & (along <= 1.0 + 1e-9)
    return float(far[hit].min()) if hit.any() else 0.0


def scatter(outline: Floats, count: int, chance: random.Random, *, edge: float, apart: float,
            clear: Sequence[tuple[Stand, float]] = ()) -> list[Floats]:
    """
    Up to ``count`` places in an outline, ``edge`` from its sides and ``apart`` from one another.

    :param clear: What to keep off, and by how much.
    """
    if count < 1:
        return []
    low, high = outline.min(axis=0), outline.max(axis=0)
    drawn = np.random.default_rng(chance.randrange(2**31)).uniform(low, high, (min(60 * count, 6000), 2))
    fine = _inside(drawn, outline) & (_to_edge(drawn, outline) >= edge)
    for stand, margin in clear:
        fine &= stand.outside(drawn) >= margin
    found: list[Floats] = []
    for spot in drawn[fine]:
        if len(found) >= count:
            break
        if not found or float(np.linalg.norm(np.array(found) - spot, axis=1).min()) >= apart:
            found.append(spot)
    return found


def _runs(sides: Iterable[tuple[Floats, Floats]]) -> list[tuple[Floats, Floats]]:
    """Lines from point to point, those that lie on one another made one: two lots share the side between them."""
    lines: list[tuple[Floats, float, list[tuple[float, float]]]] = []
    for a, b in sides:
        way = (b - a) / max(float(np.linalg.norm(b - a)), 1e-12)
        if way[0] < -1e-6 or (abs(way[0]) <= 1e-6 and way[1] < 0.0):
            way = -way
        off = float(way[0] * a[1] - way[1] * a[0])
        ends = sorted((float(a @ way), float(b @ way)))
        for other, at, spans in lines:
            if abs(other[0] * way[1] - other[1] * way[0]) < 1e-4 and abs(at - off) < 0.02:
                spans.append((ends[0], ends[1]))
                break
        else:
            lines.append((way, off, [(ends[0], ends[1])]))
    found: list[tuple[Floats, Floats]] = []
    for way, off, spans in lines:
        base = off * np.array((-way[1], way[0]))
        joined: list[tuple[float, float]] = []
        for low, high in sorted(spans):
            if joined and low <= joined[-1][1] + 0.02:
                joined[-1] = (joined[-1][0], max(joined[-1][1], high))
            else:
                joined.append((low, high))
        found += [(base + low * way, base + high * way) for low, high in joined]
    return found


def _cut(a: Floats, b: Floats, clear: Sequence[tuple[Stand, float]]) -> list[tuple[Floats, Floats]]:
    """What is left of a line from ``a`` to ``b`` off the rectangles to keep ``clear``."""
    spans = [(0.0, 1.0)]
    for stand, margin in clear:
        start, end = stand.seen(a), stand.seen(b)
        first, last = 0.0, 1.0
        for k, (low, high) in enumerate(((-0.5 * stand.wide - margin, 0.5 * stand.wide + margin),
                                         (-margin, stand.deep + margin))):
            step = float(end[k] - start[k])
            if abs(step) < 1e-9:
                if not low < start[k] < high:
                    first, last = 1.0, 0.0
                continue
            cuts = sorted(((low - float(start[k])) / step, (high - float(start[k])) / step))
            first, last = max(first, cuts[0]), min(last, cuts[1])
        if first < last:
            spans = [part for low, high in spans for part in ((low, min(high, first)), (max(low, last), high)) if part[1] > part[0]]
    long = float(np.linalg.norm(b - a))
    return [(a + low * (b - a), a + high * (b - a)) for low, high in spans if (high - low) * long > 0.5]


# -- Shapes ---------------------------------------------------------------------------------------


class _Shape:
    """A mesh being put together from closed solids, each of a colour by name."""

    def __init__(self) -> None:
        self.faces: Faces = Faces()
        self.slots: list[str] = []

    def slot(self, colour: str) -> int:
        if colour not in self.slots:
            self.slots.append(colour)
        return self.slots.index(colour)

    def slab(self, outline: Floats, low: float, high: float, colour: str, hole: Floats | None = None) -> None:
        self.faces.prism(outline, low, high, self.slot(colour), hole=hole)

    def box(self, at: Place, size: Sequence[float], low: float, high: float, colour: str, turn: float = 0.0) -> None:
        """An upright box: its middle, its size along x and y before it is turned, its bottom and top."""
        c, s = math.cos(turn), math.sin(turn)
        x, y = 0.5 * size[0], 0.5 * size[1]
        self.slab(np.array([(at[0] + c * u - s * v, at[1] + s * u + c * v) for u, v in ((-x, -y), (x, -y), (x, y), (-x, y))]),
                  low, high, colour)

    def drum(self, at: Place, radius: float, low: float, high: float, colour: str, *, top: float | None = None,
             sides: int = 12, hole: float = 0.0) -> None:
        """An upright round: narrowing to ``top`` if given, a ring with a ``hole``."""
        angles = np.arange(sides) * 2.0 * math.pi / sides
        ring = np.column_stack((np.cos(angles), np.sin(angles)))
        middle = np.array(at[:2], dtype=np.float64)
        if top is None:
            self.slab(middle + radius * ring, low, high, colour, None if hole <= 0.0 else middle + hole * ring)
            return
        points = [(*(middle + radius * p), low) for p in ring]
        if top <= 0.0:
            points.append((*middle, high))
            walls = [(k, (k + 1) % sides, sides) for k in range(sides)]
            self.faces.solid(points, [*walls, tuple(range(sides))], self.slot(colour))
            return
        points += [(*(middle + top * p), high) for p in ring]
        walls = [(k, (k + 1) % sides, sides + (k + 1) % sides, sides + k) for k in range(sides)]
        self.faces.solid(points, [*walls, tuple(range(sides)), tuple(range(sides, 2 * sides))], self.slot(colour))

    def beam(self, profile: Sequence[tuple[float, float]], x0: float, x1: float, colour: str) -> None:
        """A solid of one (y, z) profile from ``x0`` to ``x1``."""
        count = len(profile)
        points = [(x, y, z) for x in (x0, x1) for y, z in profile]
        walls = [(k, (k + 1) % count, count + (k + 1) % count, count + k) for k in range(count)]
        self.faces.solid(points, [*walls, tuple(range(count)), tuple(range(count, 2 * count))], self.slot(colour))

    def finish(self, name: str, home: bpy.types.Collection) -> bpy.types.Object | None:
        """The object, or None if nothing was added."""
        if not self.slots:
            self.faces.free()
            return None
        return self.faces.finish(name, materials([(f"AgentCity_{slot}", _COLOURS[slot]) for slot in self.slots], []), home,
                                 weld=False)


def _stall(cloth: str) -> _Shape:
    s = _Shape()
    for x in (-1.45, 1.45):
        for y, tall in ((-1.0, 2.15), (1.0, 2.55)):
            s.box((x, y), (0.08, 0.08), 0.0, tall, "timber")
    s.box((0.0, -0.55), (2.8, 0.8), 0.8, 0.88, "timber")
    s.box((0.0, -0.2), (2.7, 0.06), 0.0, 0.8, "boards")
    wide = 3.2 / 8
    for k in range(8):  # the awning, in stripes
        x = -1.6 + k * wide
        s.beam(((-1.3, 2.05), (1.15, 2.6), (1.15, 2.64), (-1.3, 2.09)), x, x + wide, cloth if k % 2 else "cloth_white")
        s.beam(((-1.32, 1.85), (-1.3, 1.85), (-1.3, 2.09), (-1.32, 2.09)), x, x + wide, cloth if k % 2 else "cloth_white")
    for k, goods in enumerate(("fruit_gold", "greens", "fruit_red")):
        x = -0.9 + 0.9 * k
        s.box((x, -0.55), (0.7, 0.55), 0.88, 1.0, "boards")
        s.box((x, -0.55), (0.6, 0.45), 1.0, 1.08, goods)
    return s


def _bench() -> _Shape:
    s = _Shape()
    for x in (-0.7, 0.7):
        s.box((x, 0.0), (0.07, 0.42), 0.0, 0.42, "iron")
        s.box((x, 0.2), (0.07, 0.05), 0.42, 0.85, "iron")
    for y in (-0.15, 0.0, 0.15):
        s.box((0.0, y), (1.7, 0.12), 0.42, 0.46, "boards")
    for z in (0.58, 0.74):
        s.box((0.0, 0.16), (1.7, 0.04), z, z + 0.1, "boards")
    return s


def _fountain() -> _Shape:
    s = _Shape()
    s.drum((0.0, 0.0), 3.0, 0.0, 0.18, "stone", sides=24)
    s.drum((0.0, 0.0), 2.6, 0.18, 0.7, "stone", sides=24, hole=2.3)
    s.drum((0.0, 0.0), 2.3, 0.18, 0.55, "water", sides=24)
    s.drum((0.0, 0.0), 0.42, 0.55, 1.5, "stone", top=0.26)
    s.drum((0.0, 0.0), 0.3, 1.5, 1.8, "stone", top=1.15, sides=16)
    s.drum((0.0, 0.0), 1.02, 1.8, 1.83, "water", sides=16)
    s.drum((0.0, 0.0), 0.16, 1.83, 2.5, "stone", top=0.1)
    s.drum((0.0, 0.0), 0.22, 2.5, 2.85, "stone", top=0.0, sides=8)
    return s


def _bandstand() -> _Shape:
    s = _Shape()
    s.drum((0.0, 0.0), 3.4, 0.0, 0.7, "stone", sides=8)
    s.box((0.0, -3.5), (1.8, 0.9), 0.0, 0.35, "stone")
    for k in range(8):
        turn = k * math.pi / 4.0
        x, y = 3.0 * math.cos(turn), 3.0 * math.sin(turn)
        s.box((x, y), (0.14, 0.14), 0.7, 3.5, "iron", turn)
        if k != 5:  # the way in
            to = turn + math.pi / 8.0
            s.box((2.78 * math.cos(to), 2.78 * math.sin(to)), (0.05, 2.1), 1.5, 1.58, "iron", to)
    s.drum((0.0, 0.0), 3.6, 3.5, 3.65, "cloth_white", sides=8)
    s.drum((0.0, 0.0), 3.7, 3.65, 5.2, "cloth_green", top=0.35, sides=8)
    s.drum((0.0, 0.0), 0.3, 5.2, 5.9, "iron", top=0.0, sides=8)
    return s


def _chimney() -> _Shape:
    s = _Shape()
    s.box((0.0, 0.0), (3.0, 3.0), 0.0, 3.0, "brick")
    s.drum((0.0, 0.0), 1.25, 3.0, 23.0, "brick", top=0.75, sides=16)
    s.drum((0.0, 0.0), 0.95, 21.6, 22.0, "stone", sides=16)
    s.drum((0.0, 0.0), 0.98, 23.0, 23.6, "stone", sides=16)
    return s


def _tank() -> _Shape:
    s = _Shape()
    s.drum((0.0, 0.0), 2.4, 0.0, 0.3, "stone", sides=20)
    s.drum((0.0, 0.0), 2.1, 0.3, 5.0, "iron", sides=20)
    for z in (1.8, 3.4):
        s.drum((0.0, 0.0), 2.16, z, z + 0.12, "stone", sides=20)
    s.drum((0.0, 0.0), 2.2, 5.0, 5.7, "iron", top=0.4, sides=20)
    return s


def _crates() -> _Shape:
    s = _Shape()
    for (x, y, z), turn in (((-0.75, 0.0, 0.0), 0.05), ((0.65, 0.1, 0.0), -0.12), ((0.0, 1.35, 0.0), 0.3), ((-0.1, 0.1, 1.2), 0.2)):
        s.box((x, y), (1.2, 1.2), z, z + 1.12, "boards", turn)
        for top in (0.0, 1.0):
            s.box((x, y), (1.26, 1.26), z + top, z + top + 0.14, "timber", turn)
    return s


def _hay() -> _Shape:
    s, sides = _Shape(), 14
    ring = [(0.7 * math.cos(k * 2.0 * math.pi / sides), 0.68 + 0.7 * math.sin(k * 2.0 * math.pi / sides)) for k in range(sides)]
    s.beam(ring, -0.6, 0.6, "wheat")
    return s


def _barn() -> _Shape:
    """9 m by 13 m, its front's middle at the origin."""
    s, half = _Shape(), 4.5
    gable = ((-half, 0.0), (half, 0.0), (half, 3.6), (0.0, 7.0), (-half, 3.6))
    # Along y: beams run along x, so its profile is turned a quarter.
    points = [(x, y, z) for y in (0.0, 13.0) for x, z in gable]
    s.faces.solid(points, [*((k, (k + 1) % 5, 5 + (k + 1) % 5, 5 + k) for k in range(5)), tuple(range(5)), tuple(range(5, 10))],
                  s.slot("barn"))
    for hand in (-1.0, 1.0):
        edge = ((0.0, 7.02), (hand * 5.1, 3.17), (hand * 5.1, 3.37), (0.0, 7.24))
        points = [(x, y, z) for y in (-0.5, 13.5) for x, z in edge]
        s.faces.solid(points, [*((k, (k + 1) % 4, 4 + (k + 1) % 4, 4 + k) for k in range(4)), (0, 1, 2, 3), (4, 5, 6, 7)],
                      s.slot("thatch"))
        s.box((hand * 0.95, -0.05), (1.8, 0.1), 0.05, 3.0, "timber")
        s.box((hand * 1.95, -0.06), (0.16, 0.12), 0.0, 3.15, "cloth_white")
    s.box((0.0, -0.06), (4.06, 0.12), 3.0, 3.16, "cloth_white")
    s.box((0.0, -0.04), (1.0, 0.08), 4.4, 5.4, "timber")
    return s


_MODELS: dict[str, Callable[[], _Shape]] = {
    **{f"STALL {k}": (lambda cloth=cloth: _stall(cloth)) for k, cloth in enumerate(_CLOTHS)},
    "BENCH": _bench, "FOUNTAIN": _fountain, "BANDSTAND": _bandstand, "CHIMNEY": _chimney, "TANK": _tank, "CRATES": _crates,
    "HAY": _hay, "BARN": _barn}


# -- One district ---------------------------------------------------------------------------------


class Quarter:
    """
    A district being laid out: what is put in it goes in its collection, marked as its own.

    :param town: The town's collection: things that come again share their mesh with the others in it.
    :param home: The district's own.
    :param tree: The kind of its trees.
    """

    def __init__(self, town: bpy.types.Collection, home: bpy.types.Collection, name: str, level: float, tree: str,
                 chance: random.Random) -> None:
        self.town: bpy.types.Collection = town
        self.home: bpy.types.Collection = home
        self.name: str = name
        self.level: float = level
        self.kind: str = tree
        self.chance: random.Random = chance
        self.meshes: dict[str, bpy.types.Mesh] = {}
        for obj in town.all_objects:
            if isinstance(obj.data, bpy.types.Mesh) and _PIECE in obj.data:
                self.meshes[str(obj.data[_PIECE])] = obj.data

    def _mesh(self, what: str) -> bpy.types.Mesh:
        if what not in self.meshes:
            title = what.title()
            made = _MODELS[what]().finish(f"{self.town.name} {title}", self.home)
            assert made is not None  # every model has something in it
            mesh = cast(bpy.types.Mesh, made.data)
            mesh[_PIECE] = what
            bpy.data.objects.remove(made)
            self.meshes[what] = mesh
        return self.meshes[what]

    def own(self, obj: bpy.types.Object, part: str) -> bpy.types.Object:
        """Mark an object as the district's."""
        obj[DISTRICT] = self.name
        if part and isinstance(obj.data, bpy.types.Mesh) and "part" not in obj.data.attributes:
            _ = stamp(obj, part)
        return obj

    def put(self, what: str, at: Place, turn: float = 0.0) -> None:
        obj = bpy.data.objects.new(f"{self.home.name} {what.split()[0].title()}", self._mesh(what))
        obj.matrix_world = Matrix.Translation((float(at[0]), float(at[1]), self.level)) @ Matrix.Rotation(turn, 4, 'Z')
        self.home.objects.link(self.own(obj, what.split()[0].lower()))

    def tree(self, at: Place, tall: float) -> None:
        from ..landscape import plants  # the landscapes load with the first tree

        models = plants.models(self.kind).objects
        model = models[self.chance.randrange(len(models))]
        obj = bpy.data.objects.new(f"{self.home.name} Tree", model.data)
        size = tall / max(float(corner[2]) for corner in model.bound_box)
        obj.matrix_world = (Matrix.Translation((float(at[0]), float(at[1]), self.level))
                            @ Matrix.Rotation(self.chance.uniform(0.0, 2.0 * math.pi), 4, 'Z') @ Matrix.Scale(size, 4))
        self.home.objects.link(self.own(obj, ""))

    def add(self, shape: _Shape, what: str) -> None:
        obj = shape.finish(f"{self.home.name} {what}", self.home)
        if obj is not None:
            obj.location.z = self.level
            _ = self.own(obj, what.lower())

    # -- Kinds of place ---------------------------------------------------------------------------

    def trees(self, outline: Floats, many: float, tall: tuple[float, float], *, edge: float, apart: float,
              clear: Sequence[tuple[Stand, float]] = ()) -> None:
        """Trees in an outline: ``many`` for each 100 square metres."""
        wanted = many * middle_of(outline)[1] / 100.0
        count = min(int(wanted) + (self.chance.random() < wanted % 1.0), _MOST_TREES)
        for spot in scatter(outline, count, self.chance, edge=edge, apart=apart, clear=clear):
            self.tree(spot, self.chance.uniform(*tall))

    def market(self, outline: Floats, many: float) -> None:
        """A square: stalls in rows either side of a fountain, benches about it, trees round the edge."""
        middle, room = heart(outline)
        way = _long_way(outline)
        turn = math.atan2(way[1], way[0])
        across = np.array((-way[1], way[0]))
        clear: list[tuple[Stand, float]] = []
        if room > 5.0:
            self.put("FOUNTAIN", middle)
            clear.append((_round(middle, 3.0), 0.0))
            for k in range(4):
                to = turn + (k + 0.5) * math.pi / 2.0
                self.put("BENCH", middle + 4.6 * np.array((math.cos(to), math.sin(to))), to - math.pi / 2.0)
        far = float(np.linalg.norm(outline - middle, axis=1).max())
        stalls: list[Stand] = []
        for row in range(1, max(2, int(far / 4.0))):
            for hand in (-1.0, 1.0):
                # Two rows stand back to back, then a way between them for the people.
                off = hand * (3.6 + 3.1 * (row - 1) + 3.2 * ((row - 1) // 2))
                line = middle + off * across + np.arange(-far, far, 4.2)[:, None] * way
                fine = _inside(line, outline) & (_to_edge(line, outline) > 5.0) & (np.linalg.norm(line - middle, axis=1) > 6.4)
                for spot in line[fine]:
                    if self.chance.random() < 0.82:
                        faces = turn + (math.pi if (hand > 0.0) == (row % 2 == 0) else 0.0)
                        self.put(f"STALL {self.chance.randrange(len(_CLOTHS))}", spot, faces)
                        stalls.append(Stand((float(spot[0]), float(spot[1])), 0.0, 0.1, 0.1))
        rim = inset(outline, 2.4)
        if rim is not None:  # round the edge, evenly
            for spot in _spaced(rim, 100.0 / max(many * 25.0, 1.0)):
                if all(float(stall.outside(spot)) > 2.8 for stall in stalls):
                    self.tree(spot, self.chance.uniform(4.5, 6.0))

    def park(self, outline: Floats, many: float) -> None:
        """Grass, with paths from its sides to what is in its middle, trees and benches."""
        middle, room = heart(outline)
        shape = _Shape()
        way = _long_way(outline)
        turn = math.atan2(way[1], way[0])
        clear: list[tuple[Stand, float]] = []
        if room > 7.0:
            what = self.chance.choice(("POND", "FOUNTAIN", "BANDSTAND"))
            wide = min(0.38 * room, 8.0) if what == "POND" else 4.2
            if what == "POND":
                shape.drum(middle, wide, -0.02, 0.12, "stone", sides=28, hole=wide - 0.45)
                shape.drum(middle, wide - 0.45, -0.02, 0.05, "water", sides=28)
            else:
                self.put(what, middle, turn)
            ring = wide + _PATH
            shape.drum(middle, ring, -0.02, _LIFT, "path", sides=28, hole=wide)
            clear.append((_round(middle, ring), 1.2))
            for k in range(4):
                to = turn + k * math.pi / 2.0
                ahead = np.array((math.cos(to), math.sin(to)))
                far = _reach(outline, middle, ahead)
                if far > ring + 1.0:
                    start = middle + (ring - 0.15) * ahead
                    self._way(shape, start, middle + far * ahead)
                    clear.append((Stand((float(start[0]), float(start[1])), to - math.pi / 2.0, _PATH, far - ring), 1.0))
                to += math.pi / 4.0
                self.put("BENCH", middle + (ring + 0.5) * np.array((math.cos(to), math.sin(to))), to - math.pi / 2.0)
        self.add(shape, "Paths")
        self.trees(outline, many, (6.0, 9.5), edge=1.8, apart=4.6, clear=clear)

    def _way(self, shape: _Shape, a: Floats, b: Floats, wide: float = _PATH) -> None:
        """A straight path."""
        long = float(np.linalg.norm(b - a))
        shape.box(0.5 * (a + b), (long, wide), -0.02, _LIFT, "path", math.atan2(float(b[1] - a[1]), float(b[0] - a[0])))

    def field(self, shape: _Shape, outline: Floats) -> None:
        """Ploughed land with a crop in rows."""
        bed = inset(outline, 1.4)
        if bed is None or middle_of(bed)[1] < 40.0:
            return
        shape.slab(bed, -0.02, 0.05, "soil")
        inner = inset(bed, 0.4)
        if inner is None:
            return
        crop, apart, wide, tall = self.chance.choice((("wheat", 0.95, 0.72, 0.85), ("greens", 1.15, 0.5, 0.28), ("soil", 0.9, 0.42, 0.16),
                                                      ("wheat", 0.95, 0.72, 0.7), ("greens", 1.4, 0.62, 0.42)))
        way = _long_way(inner)
        across = np.array((-way[1], way[0]))
        offs, longs = inner @ across, inner @ way
        ends, off_ends = np.roll(longs, -1), np.roll(offs, -1)
        for off in np.arange(offs.min() + 0.5 * apart, offs.max() - 0.3 * apart, apart):
            hit = (offs > off) != (off_ends > off)
            cuts = np.sort(longs[hit] + (off - offs[hit]) / (off_ends[hit] - offs[hit]) * (ends[hit] - longs[hit]))
            for low, high in zip(cuts[::2], cuts[1::2], strict=True):
                if high - low > 1.0:
                    shape.box(off * across + 0.5 * (low + high) * way, (high - low, wide), 0.03, 0.05 + tall, crop,
                              math.atan2(way[1], way[0]))

    def farmyard(self, lot: Floats, house: Stand) -> None:
        """What stands behind a farmhouse: a barn if there is room, hay, a tree or two."""
        clear = [(house, 3.0)]
        for spot in scatter(lot, 40, self.chance, edge=1.5, apart=1.0, clear=[(house, 4.0)]):
            for turned in (house.facing, house.facing + math.pi / 2.0, house.facing - math.pi / 2.0):
                barn = Stand((float(spot[0]), float(spot[1])), turned, 10.4, 14.0)
                corners = _corners(barn)
                if (_inside(corners, lot) & (_to_edge(corners, lot) > 0.8)).all() and float(house.outside(corners).min()) > 2.5 \
                        and float(barn.outside(_corners(house)).min()) > 2.5:
                    self.put("BARN", spot, turned)
                    clear.append((barn, 1.0))
                    break
            if len(clear) > 1:
                break
        for spot in scatter(lot, 4, self.chance, edge=1.5, apart=1.7, clear=clear):
            self.put("HAY", spot, self.chance.uniform(0.0, math.pi))
            clear.append((_round(spot, 1.0), 1.5))
        self.trees(lot, 0.3, (4.5, 6.5), edge=1.5, apart=5.0, clear=clear)

    def yard(self, lot: Floats, houses: Sequence[Stand]) -> None:
        """What stands in a works' yard."""
        clear = [(house, 1.0) for house in houses]
        for what, wide, often in (("CHIMNEY", 1.7, 0.5), ("TANK", 2.5, 0.4), ("CRATES", 1.6, 0.9), ("CRATES", 1.6, 0.5)):
            if self.chance.random() < often:
                for spot in scatter(lot, 1, self.chance, edge=wide + 1.2, apart=1.0,
                                    clear=[(stand, margin + wide) for stand, margin in clear]):
                    self.put(what, spot, houses[0].facing if houses else 0.0)
                    clear.append((_round(spot, wide), 0.5))

    def bounds(self, what: str, outline: Floats, lots: Sequence[Floats], houses: Sequence[Stand], shape: _Shape) -> None:
        """The hedges, fences or walls of a block."""
        clear = [(house, 0.12) for house in houses]
        if what == "WALL":
            around = inset(outline, 0.4)
            if around is None:
                return
            sides = list(zip(around, np.roll(around, -1, axis=0), strict=True))
            gate = max(range(len(sides)), key=lambda k: float(np.linalg.norm(sides[k][1] - sides[k][0])))
            for k, (a, b) in enumerate(sides):
                way = (b - a) / max(float(np.linalg.norm(b - a)), 1e-9)
                _pier(shape, a, way, 0.55, 2.25)
                if k != gate:
                    _wall(shape, a, b)
                    continue
                open_ = min(0.25 * float(np.linalg.norm(b - a)), 3.0)
                for start, end in ((a, 0.5 * (a + b) - open_ * way), (0.5 * (a + b) + open_ * way, b)):
                    _wall(shape, start, end)
                    _pier(shape, end if start is a else start, way, 0.7, 2.7)
            return
        front: list[tuple[Floats, Floats]] = []
        between: list[tuple[Floats, Floats]] = []
        for lot in lots:
            ends = np.roll(lot, -1, axis=0)
            on_street = _to_edge(0.5 * (lot + ends), outline) < 0.01
            for a, b, street in zip(lot, ends, on_street, strict=True):
                (front if street else between).append((a, b))
        for a, b in _runs(between):
            for start, end in _cut(a, b, clear):
                self._bound(shape, what, start, end)
        if what == "HEDGE":  # to the street too, but for the way in
            ways = [(Stand(_before(house, 9.0), house.facing, 1.8, 9.0), 0.0) for house in houses]
            kerb = inset(outline, 0.45)
            if kerb is not None:
                for a, b in zip(kerb, np.roll(kerb, -1, axis=0), strict=True):
                    for start, end in _cut(a, b, ways):
                        self._bound(shape, what, start, end)

    def _bound(self, shape: _Shape, what: str, a: Floats, b: Floats) -> None:
        """A stretch of hedge, of board fence or of rails. Where two meet they run into one another, so no two are
        quite of a size."""
        long = float(np.linalg.norm(b - a))
        turn, other = math.atan2(float(b[1] - a[1]), float(b[0] - a[0])), self.chance.random()
        if what == "HEDGE":
            shape.box(0.5 * (a + b), (long, 0.62 + 0.12 * other), 0.0, 1.32 + 0.2 * other, "hedge", turn)
            return
        count = max(1, math.ceil(long / 2.6))
        for k in range(count + 1):
            size = 0.1 + 0.03 * self.chance.random()
            shape.box(a + k / count * (b - a), (size, size), 0.0, (1.2 if what == "RAILS" else 1.55) + size, "timber", turn)
        if what == "RAILS":
            for z in (0.45, 0.95):
                shape.box(0.5 * (a + b), (long, 0.05), z + 0.02 * other, z + 0.13 + 0.02 * other, "timber", turn)
        else:
            shape.box(0.5 * (a + b), (long, 0.05), 0.08, 1.46 + 0.06 * other, "boards", turn)

    def paths_to(self, houses: Sequence[Stand], setback: float, shape: _Shape) -> None:
        """A way from the pavement to each front door."""
        if setback >= 1.0:
            for house in houses:
                self._way(shape, np.array(_before(house, setback)), np.array(house.at), 1.4)


def _round(at: Place, radius: float) -> Stand:
    """A square about a round thing, to keep off."""
    return Stand((float(at[0]), float(at[1]) - radius), 0.0, 2.0 * radius, 2.0 * radius)


def _before(stand: Stand, far: float) -> tuple[float, float]:
    """The place ``far`` metres in front of a rectangle."""
    return stand.at[0] + far * math.sin(stand.facing), stand.at[1] - far * math.cos(stand.facing)


def _corners(stand: Stand) -> Floats:
    across = np.array((math.cos(stand.facing), math.sin(stand.facing)))
    inward = np.array((-across[1], across[0]))
    return np.array([np.array(stand.at) + x * stand.wide * across + y * stand.deep * inward
                     for x, y in ((-0.5, 0.0), (0.5, 0.0), (0.5, 1.0), (-0.5, 1.0))])


def _spaced(outline: Floats, apart: float) -> list[Floats]:
    """Places round an outline, evenly, ``apart`` metres from one to the next, about."""
    ends = np.roll(outline, -1, axis=0)
    along = np.concatenate(([0.0], np.cumsum(np.linalg.norm(ends - outline, axis=1))))
    count = max(1, round(along[-1] / apart))
    found: list[Floats] = []
    for at in np.arange(count) * along[-1] / count:
        k = min(int(np.searchsorted(along, at, side="right")) - 1, len(outline) - 1)
        found.append(outline[k] + (at - along[k]) / max(float(along[k + 1] - along[k]), 1e-9) * (ends[k] - outline[k]))
    return found


def _wall(shape: _Shape, a: Floats, b: Floats) -> None:
    """A stretch of wall, from pier to pier."""
    long = float(np.linalg.norm(b - a))
    if long > 0.3:
        turn = math.atan2(float(b[1] - a[1]), float(b[0] - a[0]))
        shape.box(0.5 * (a + b), (long, 0.28), 0.0, 2.0, "brick", turn)
        shape.box(0.5 * (a + b), (long, 0.4), 2.0, 2.12, "stone", turn)


def _pier(shape: _Shape, at: Floats, way: Floats, wide: float, tall: float) -> None:
    turn = math.atan2(float(way[1]), float(way[0]))
    shape.box(at, (wide, wide), 0.0, tall, "brick", turn)
    shape.box(at, (wide + 0.12, wide + 0.12), tall, tall + 0.12, "stone", turn)


def lay_out(quarter: Quarter, kind: str, entry: District, outline: Floats, lots: Sequence[Floats],
            stands: Sequence[Stand | None], setback: float) -> None:
    """
    What stands out of doors on one block of a district.

    :param lots: What the block was cut into.
    :param stands: The house on each of them, where there is one.
    """
    houses = [stand for stand in stands if stand is not None]
    if kind == "MARKET":
        quarter.market(outline, entry.trees)
        return
    if kind == "PARK":
        quarter.park(outline, entry.trees)
        return
    shape = _Shape()
    if kind == "FARMS":
        for lot, stand in zip(lots, stands, strict=True):
            if stand is None:
                quarter.field(shape, lot)
            else:
                quarter.farmyard(lot, stand)
        quarter.add(shape, "Fields")
        shape = _Shape()
    if kind == "WORKS":
        for lot, stand in zip(lots, stands, strict=True):
            quarter.yard(lot, [stand] if stand is not None else [])
    if entry.bounds:
        quarter.bounds("RAILS" if kind == "FARMS" else entry.bounds, outline, lots, houses, shape)
    if entry.ground == "GRASS":
        quarter.paths_to(houses, setback, shape)
    quarter.add(shape, "Bounds")
    if entry.trees > 0.0 and kind != "FARMS":
        for lot in lots:
            quarter.trees(lot, entry.trees, (4.0, 6.5), edge=1.6, apart=4.5,
                          clear=[*((house, 1.9) for house in houses), *((Stand(_before(house, 9.0), house.facing, 2.0, 9.0), 1.0)
                                                                       for house in houses)])
