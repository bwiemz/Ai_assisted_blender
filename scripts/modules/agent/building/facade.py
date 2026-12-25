# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Facades from a split grammar: ``facade`` evaluates a style's rules over a width and height, then
builds every terminal cell as mesh.

The facade stands in the XZ plane, its bottom-left corner at the origin, x along its width and z
up, its wall face at y = 0 looking toward -Y and its back at y = ``WALL_DEPTH``. Projections
(cornices, bay windows, balconies, sills, pilasters, signs, mullions) come out toward -Y by at
most 0.4 m; openings go through the wall, their glass and leaves set back toward +Y (windows
0.15 m, doors 0.2 m, shop fronts 0.1 m). Every piece is a closed solid.
"""

from __future__ import annotations

__all__ = ("CELL_ATTRIBUTE", "MOST_PROJECTION", "RECORD", "SLOTS", "TEXEL_DENSITY", "TEXTURE_SIZE", "WALL_DEPTH",
           "facade")

import bisect
import json
import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any, cast

import bmesh
import bpy
import numpy as np
from mathutils import Matrix

from .._numbers import number, shown
from .._uvproject import world_align
from ..parts import assign, check_name, stamp
from ..schema import suggest
from ..shapes import arch, railing
from ..shapes.core import Grid, Layout, add_grid, name_arg
from ._plan import SLOTS, TEXEL_DENSITY, TEXTURE_SIZE, mark_slots, slot_materials
from .grammar import (
    Cell,
    _given_args,  # pyright: ignore[reportPrivateUsage]  (the package's own rules)
    evaluate,
)
from .styles import resolve

#: The face attribute holding each face's cell: its index in ``obj["agent_facade"]["cells"]``.
CELL_ATTRIBUTE = "facade_cell"
#: The custom property holding the facade's style, seed, size, floors and cells (JSON).
RECORD = "agent_facade"
#: How far anything comes out of the wall face, in metres.
MOST_PROJECTION = 0.4
#: The wall's thickness, in metres: it runs from its face (y = 0) back to y = WALL_DEPTH.
WALL_DEPTH = 0.3

_WINDOW_REVEAL = 0.15
_DOOR_REVEAL = 0.2
_SHOP_REVEAL = 0.1
_FRAME = 0.06  # a window or door frame's width
_SILL = 0.06  # a sill's height and how far it comes out
_COURSE = 0.3  # a rusticated course's height
_GROOVE = (0.02, 0.015)  # a rustication groove's height and depth
_KEYSTONE = (0.2, 0.3, 0.06)  # width, height, how far out
_ARCH_MARGIN = 0.15  # wall beside an arched opening
_ARCH_TOP = (0.1, 0.25)  # wall above an arched opening, without and with a keystone
_BAY_FRONT = 0.3  # a bay window's front face as a share of its cell's width, each side of the middle
_PILASTER = 0.15
_SIGN = (0.1, 0.05, 0.08)  # how far a sign comes out, its margin at the sides, at top and bottom
_MULLION = (0.06, 0.1)  # a mullion's width and how far it comes out
_TRANSOM = 0.06
_SLAB = 0.15  # a balcony slab's thickness
_RAIL = 1.0  # a balcony railing's height
_EAVE = (0.12, 0.3, 0.03)  # an eave's fascia height (at most), its soffit's height at the wall (a share), a tile row's rise
_TILE = 0.06  # a tile row's half width (at most)
_LATTICE = (0.025, 0.02)  # a lattice bar's width and how far in front of the glass it stands
_STEEL = (0.03, 0.02, 0.1)  # a steel glazing bar's width and depth, and the steel window's reveal
_POST = (0.2, 0.3, 0.03)  # how far a timber post comes out, its stone base's height (at most), its inset on the base
_BUTTRESS = (0.4, 0.22, 0.55, 0.3)  # out below and above the set-off, the set-off's height (a share), its slope (at most)
_PIER = 0.25  # how far a brick pier comes out
_SLAT = 0.1  # a roller shutter's slat
_HOUSING = (0.45, 0.3, 0.1)  # a roller door's coil housing: height (at most) and how far out; its guide rails' width
_TRACERY = (0.05, 16)  # a tracery bar's width; the steps round its ring
_WELD = 1e-5  # metres: a box thinner than this is not built
_PANE = 0.01  # a pane's thickness: glass, a door's leaf
_SHUTTER = 0.04  # a roller shutter's thickness (its grooves go 0.015 m into it)
_MOST_END = 4.0  # metres: the most ``ends`` may move the wall's back at either end
_END_SHARE = 0.45  # an end's mitre moves the wall's back at most this share of its first (or last) column
_SNAP = 1e-6  # metres: cells' edges this close are one line
#: The terminals that go through the wall: the wall slab has a hole where each is, which it fills.
_HOLES = frozenset({"WINDOW", "ARCH_WINDOW", "DOOR", "SHOPFRONT", "CURTAIN_WALL", "LATTICE_WINDOW", "TRACERY_WINDOW",
                    "POINTED_DOOR", "STEEL_WINDOW", "ROLLER_DOOR"})
_MOST_PIECES = 10_000  # mullions, courses, bars, tile rows or slats in one cell
_TERMINAL_ARGS: dict[str, tuple[str, ...]] = {"WALL": ("rusticated",), "ARCH_WINDOW": ("keystone",),
                                              "SHOPFRONT": ("riser",), "CURTAIN_WALL": ("mullion",),
                                              "EAVE": ("tiles",), "LATTICE_WINDOW": ("lattice",),
                                              "STEEL_WINDOW": ("pane",)}

_FLAGS = ("rusticated", "keystone")  # terminal arguments that are true or false; the others are numbers

Point = tuple[float, float, float]


class _Builder:
    """
    A facade's bmesh, built of closed solids: each solid's faces share its own vertices (welded
    with nothing else) and look out of it, each face in its material slot and cell.
    """

    def __init__(self) -> None:
        self.bm: bmesh.types.BMesh = bmesh.new()
        self.cells: bmesh.types.BMLayerItem[int] = self.bm.faces.layers.int.new(CELL_ATTRIBUTE)
        self.cell: int = 0
        self.layout: Layout = Layout()
        self._unwound: list[int] = []  # the faces ``finish`` turns to look out

    def _own(self, made: bmesh.types.BMFace, slot: str, cell: int | None = None) -> None:
        made.material_index = SLOTS.index(slot)
        made[self.cells] = self.cell if cell is None else cell

    def solid(self, points: Sequence[Point], polygons: Sequence[Sequence[int]], slots: Sequence[str],
              cells: Sequence[int] | None = None) -> None:
        """A closed solid: ``points`` shared by its ``polygons``, each in its slot (and cell, else the current one)."""
        verts = [self.bm.verts.new(point) for point in points]
        self._unwound += range(len(self.bm.faces), len(self.bm.faces) + len(polygons))
        for k, (polygon, slot) in enumerate(zip(polygons, slots, strict=True)):
            face = self.bm.faces.new([verts[i] for i in polygon])
            self._own(face, slot, None if cells is None else cells[k])

    def loft(self, rings: Sequence[Sequence[Point]], slots: Sequence[str | Sequence[str]], caps: tuple[str, str]) -> None:
        """
        A solid through ``rings`` (one polygon moved along, point for point): the sides from ring k
        to ring k + 1 in ``slots[k]`` (one slot, or one for each side), the first ring's cap in
        ``caps[0]`` and the last's in ``caps[1]``.
        """
        count = len(rings[0])
        points = [point for ring in rings for point in ring]
        polygons: list[list[int]] = [list(range(count)), list(range(len(points) - count, len(points)))]
        faces: list[str] = list(caps)
        for k, slot in enumerate(slots):
            for j in range(count):
                j1 = (j + 1) % count
                polygons.append([k * count + j, k * count + j1, (k + 1) * count + j1, (k + 1) * count + j])
                faces.append(slot if isinstance(slot, str) else slot[j])
        self.solid(points, polygons, faces)

    def box(self, x0: float, x1: float, y0: float, y1: float, z0: float, z1: float, slot: str, *,
            front: str | None = None) -> None:
        """A box from y0 (its front, in ``front``'s slot when given) back to y1; none when it is flat."""
        if x1 - x0 > _WELD and y1 - y0 > _WELD and z1 - z0 > _WELD:
            rings = [[(x0, y, z0), (x1, y, z0), (x1, y, z1), (x0, y, z1)] for y in (y0, y1)]
            self.loft(rings, [slot], (front or slot, slot))

    def bands(self, x0: float, x1: float, y0: float, y1: float, levels: Sequence[float], slots: Sequence[str]) -> None:
        """A box from y0 to y1 cut across at ``levels`` (rising), the band from level k to k + 1 in ``slots[k]``."""
        rings = [[(x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z)] for z in levels]
        self.loft(rings, slots, (slots[0], slots[-1]))

    def glazing(self, x0: float, x1: float, z0: float, z1: float, y: float, slot: str) -> None:
        """
        Glass in a frame (in ``slot``) round it, one pane thick from depth ``y``: front and back each
        the frame's ring (mitred at the corners) round the glass.
        """
        frame = min(_FRAME, (x1 - x0) / 4.0, (z1 - z0) / 4.0)
        outer = ((x0, z0), (x1, z0), (x1, z1), (x0, z1))
        inner = ((x0 + frame, z0 + frame), (x1 - frame, z0 + frame), (x1 - frame, z1 - frame), (x0 + frame, z1 - frame))
        points = [(x, depth, z) for depth in (y, y + _PANE) for x, z in (*outer, *inner)]
        polygons: list[list[int]] = []
        slots: list[str] = []
        for face in (0, 8):  # the front and the back: the ring, then the glass
            polygons += [[face + j, face + (j + 1) % 4, face + 4 + (j + 1) % 4, face + 4 + j] for j in range(4)]
            polygons.append([face + 4, face + 5, face + 6, face + 7])
            slots += [slot] * 4 + ["glass"]
        polygons += [[j, (j + 1) % 4, 8 + (j + 1) % 4, 8 + j] for j in range(4)]
        self.solid(points, polygons, slots + [slot] * 4)

    def annulus(self, outer: Sequence[tuple[float, float]], inner: Sequence[tuple[float, float]], y0: float, y1: float,
                slot: str) -> None:
        """The ring between two polygons in (x, z), ``inner`` inside ``outer`` point for point, from y0 to y1."""
        count = len(outer)
        points = [(x, y, z) for y in (y0, y1) for x, z in (*outer, *inner)]
        polygons: list[list[int]] = []
        for j in range(count):
            j1 = (j + 1) % count
            for a, b in ((0, count), (2 * count, 3 * count), (0, 2 * count), (count, 3 * count)):  # front, back, out, in
                polygons.append([a + j, a + j1, b + j1, b + j])
        self.solid(points, polygons, [slot] * len(polygons))

    def _adopt_from(self, count: int, slot: str) -> None:
        """Take the faces past the first ``count``, new ones (nothing is ever removed, so they are the last)."""
        faces = self.bm.faces
        faces.ensure_lookup_table()
        for k in range(count, len(faces)):
            self._own(faces[k], slot)

    def grid(self, grid: Grid, slot: str) -> None:
        """A swept solid (``shapes``' grid, its profile closed and its ends capped), wound out."""
        before = len(self.bm.faces)
        add_grid(self.bm, grid, self.layout, 1.0, 30.0)
        self._adopt_from(before, slot)
        self._unwound += range(before, len(self.bm.faces))

    def adopt(self, obj: bpy.types.Object, offset: Point, slot: str) -> None:
        """A ``shapes`` object's mesh (a closed solid), moved by ``offset``; the object and its mesh are removed."""
        mesh = cast(bpy.types.Mesh, obj.data)
        before = len(self.bm.faces)
        try:
            mesh.transform(Matrix.Translation(offset))
            self.bm.from_mesh(mesh)
        finally:
            bpy.data.objects.remove(obj)
            bpy.data.meshes.remove(mesh)
        self._adopt_from(before, slot)

    def finish(self, mesh: bpy.types.Mesh) -> None:
        """
        Every solid's faces turned to look out, written to ``mesh`` flat, with world-aligned UVs.
        Once for all of them: an operator passes over the whole bmesh, however few faces it is given.
        """
        self.bm.faces.ensure_lookup_table()
        _ = bmesh.ops.recalc_face_normals(self.bm, faces=[self.bm.faces[k] for k in self._unwound])
        self.bm.to_mesh(mesh)
        mesh.polygons.foreach_set("use_smooth", np.zeros(len(mesh.polygons), dtype=np.bool_))
        world_align(mesh, TEXEL_DENSITY / TEXTURE_SIZE)
        mesh.update()


def _arg(cell: Cell, key: str, default: float, *, low: float, high: float | None = None) -> float:
    return number(cell.args.get(key, default), f"{cell.path}: args[{key!r}]", low=low, high=high, above=True)


def _too_small(cell: Cell, need: str) -> ValueError:
    return ValueError(f"{cell.path}: a {cell.rule} cell {cell.w:.3g} x {cell.h:.3g} m is too small; it needs {need}")


def _too_many(cell: Cell, count: int, what: str) -> ValueError:
    return ValueError(f"{cell.path}: a {cell.rule} cell {cell.w:.3g} x {cell.h:.3g} m would have {count} {what}, "
                      f"over the {_MOST_PIECES} a cell may have")


def _courses(b: _Builder, cell: Cell, x0: float, x1: float, z0: float, z1: float, y0: float, y1: float, course: float,
             slot: str, what: str) -> None:
    """
    Courses about ``course`` tall from ``z0`` to ``z1``, each a solid from its face at depth ``y0``
    back to ``y1``, their edges chamfered where two meet: a V groove going in between each two.
    """
    courses = max(1, round((z1 - z0) / course))
    if courses > _MOST_PIECES:
        raise _too_many(cell, courses, what)
    step = (z1 - z0) / courses
    half, deep = _GROOVE[0] / 2.0, _GROOVE[1]
    for k in range(courses):
        bottom, top = z0 + k * step, z0 + (k + 1) * step
        profile = [(y1, bottom)]  # (y, z), round the course's end: its back, bottom, face and top
        profile += [(y0 + deep, bottom), (y0, bottom + half)] if k else [(y0, bottom)]
        profile += [(y0, top - half), (y0 + deep, top)] if k < courses - 1 else [(y0, top)]
        profile.append((y1, top))
        b.loft([[(x, y, z) for y, z in profile] for x in (x0, x1)], [slot], (slot, slot))


def _hole(cell: Cell) -> bool:
    """Whether the cell goes through the wall: an opening's, or a rusticated wall's (its courses are the wall)."""
    return cell.rule in _HOLES or (cell.rule == "WALL" and cell.args.get("rusticated") is True)


def _wall(b: _Builder, cell: Cell) -> None:
    rusticated = cell.args.get("rusticated", False)
    if not isinstance(rusticated, bool):
        raise TypeError(f"{cell.path}: args['rusticated'] must be true or false, not {shown(rusticated)}")
    if rusticated:  # a plain wall is the slab's
        _courses(b, cell, cell.x, cell.x + cell.w, cell.y, cell.y + cell.h, 0.0, WALL_DEPTH, _COURSE, "wall",
                 f"rusticated courses ({_COURSE:g} m each)")


def _bars(b: _Builder, cell: Cell, x0: float, x1: float, z0: float, z1: float, y: float, pitch: float,
          bar: tuple[float, float], slot: str, what: str) -> None:
    """Bars ``bar`` (width, depth) wide across a rectangle both ways, the panes between about ``pitch``
    each way, from depth ``y`` going in."""
    across, up = max(1, round((x1 - x0) / pitch)), max(1, round((z1 - z0) / pitch))
    if across + up > _MOST_PIECES:
        raise _too_many(cell, across + up - 2, what)
    width, deep = bar
    for k in range(1, across):
        middle = x0 + k * (x1 - x0) / across
        b.box(middle - width / 2.0, middle + width / 2.0, y, y + deep, z0, z1, slot)
    for k in range(1, up):
        middle = z0 + k * (z1 - z0) / up
        b.box(x0, x1, y, y + deep, middle - width / 2.0, middle + width / 2.0, slot)


def _window(b: _Builder, cell: Cell) -> None:
    x0, x1, z0, z1 = cell.x, cell.x + cell.w, cell.y, cell.y + cell.h
    if cell.h <= 2.0 * _SILL or cell.w <= 2.0 * _FRAME:
        raise _too_small(cell, f"over {2.0 * _SILL:g} m each way")
    b.box(x0, x1, -_SILL, WALL_DEPTH, z0, z0 + _SILL, "trim")  # the sill, through the wall under the opening
    b.glazing(x0, x1, z0 + _SILL, z1, _WINDOW_REVEAL, "frame")


def _arch_window(b: _Builder, cell: Cell) -> None:
    keystone = cell.args.get("keystone", False)
    if not isinstance(keystone, bool):
        raise TypeError(f"{cell.path}: args['keystone'] must be true or false, not {shown(keystone)}")
    margin = min(_ARCH_MARGIN, 0.15 * cell.w)
    wide = cell.w - 2.0 * margin
    tall = cell.h - _ARCH_TOP[1 if keystone else 0]
    if tall < wide / 2.0 + _SILL:
        raise _too_small(cell, f"a round arch {wide:.3g} m wide to rise {wide / 2.0:.3g} m above a sill")
    middle, z0 = cell.x + cell.w / 2.0, cell.y
    made = arch(wide, tall, _WINDOW_REVEAL, kind="ROUND", wall=(cell.w, cell.h), name="_facade_arch")
    b.adopt(made, (middle, _WINDOW_REVEAL / 2.0, z0), "wall")
    # The glass, a pane behind the opening: the arch's back hides its corners outside.
    b.box(middle - wide / 2.0, middle + wide / 2.0, _WINDOW_REVEAL + 0.001, _WINDOW_REVEAL + 0.001 + _PANE, z0 + _SILL,
          z0 + tall, "glass")
    b.box(middle - wide / 2.0, middle + wide / 2.0, -_SILL, _WINDOW_REVEAL, z0, z0 + _SILL, "trim")
    if keystone:
        width, height, out = _KEYSTONE
        b.box(middle - width / 2.0, middle + width / 2.0, -out, 0.0, z0 + tall - height * 0.4, z0 + tall + height * 0.6,
              "trim")


def _bay_window(b: _Builder, cell: Cell) -> None:
    x0, x1, z0, z1 = cell.x, cell.x + cell.w, cell.y, cell.y + cell.h
    middle = (x0 + x1) / 2.0
    out = min(MOST_PROJECTION, cell.w / 2.0)
    lower, upper = min(0.6, 0.25 * cell.h), min(0.3, 0.12 * cell.h)
    plan = ((x0, 0.0), (middle - _BAY_FRONT * cell.w, -out), (middle + _BAY_FRONT * cell.w, -out), (x1, 0.0))
    rings = [[(x, y, z) for x, y in plan] for z in (z0, z0 + lower, z1 - upper, z1)]
    glazed = ["glass"] * 3 + ["trim"]  # its three sides glazed; its back, against the wall, not
    b.loft(rings, ["trim", glazed, "trim"], ("trim", "trim"))


def _lattice_window(b: _Builder, cell: Cell) -> None:
    pitch = _arg(cell, "lattice", 0.2, low=_LATTICE[0])
    _window(b, cell)
    x0, x1, z0, z1 = cell.x, cell.x + cell.w, cell.y + _SILL, cell.y + cell.h
    frame = min(_FRAME, (x1 - x0) / 4.0, (z1 - z0) / 4.0)
    width, front = _LATTICE
    _bars(b, cell, x0 + frame, x1 - frame, z0 + frame, z1 - frame, _WINDOW_REVEAL - front, pitch,
          (width, front - 0.005), "frame", f"lattice bars (a pane every {pitch:g} m); give a wider 'lattice'")


def _steel_window(b: _Builder, cell: Cell) -> None:
    pitch = _arg(cell, "pane", 0.5, low=_STEEL[0])
    x0, x1, z0, z1 = cell.x, cell.x + cell.w, cell.y, cell.y + cell.h
    if cell.h <= 2.0 * _SILL or cell.w <= 2.0 * _FRAME:
        raise _too_small(cell, f"over {2.0 * _SILL:g} m each way")
    width, deep, reveal = _STEEL
    b.box(x0, x1, -_SILL, WALL_DEPTH, z0, z0 + _SILL, "trim")  # a concrete sill, through the wall
    b.glazing(x0, x1, z0 + _SILL, z1, reveal, "frame")
    frame = min(_FRAME, (x1 - x0) / 4.0, (z1 - z0 - _SILL) / 4.0)
    _bars(b, cell, x0 + frame, x1 - frame, z0 + _SILL + frame, z1 - frame, reveal - deep, pitch, (width, deep), "frame",
          f"glazing bars (a pane every {pitch:g} m); give a wider 'pane'")


def _pointed(cell: Cell, top: float, what: str) -> tuple[float, float, float]:
    """A pointed (equilateral) arch in the cell: its opening's width, height to the apex and rise;
    refused when the opening cannot rise as its arch does above ``what`` (``top`` of it)."""
    margin = min(_ARCH_MARGIN, 0.15 * cell.w)
    wide = cell.w - 2.0 * margin
    tall = cell.h - _ARCH_TOP[0]
    rise = wide * math.sqrt(3.0) / 2.0
    if tall < rise + top:
        raise _too_small(cell, f"a pointed arch {wide:.3g} m wide to rise {rise:.3g} m above {what}")
    return wide, tall, rise


def _tracery_window(b: _Builder, cell: Cell) -> None:
    wide, tall, rise = _pointed(cell, _SILL + _TRACERY[0], "a sill")
    middle, z0 = cell.x + cell.w / 2.0, cell.y
    made = arch(wide, tall, _WINDOW_REVEAL, kind="POINTED", wall=(cell.w, cell.h), name="_facade_arch")
    b.adopt(made, (middle, _WINDOW_REVEAL / 2.0, z0), "wall")
    # The glass, a pane behind the opening: the arch's back hides its corners outside.
    b.box(middle - wide / 2.0, middle + wide / 2.0, _WINDOW_REVEAL + 0.001, _WINDOW_REVEAL + 0.001 + _PANE, z0 + _SILL,
          z0 + tall, "glass")
    b.box(middle - wide / 2.0, middle + wide / 2.0, -_SILL, _WINDOW_REVEAL, z0, z0 + _SILL, "trim")
    # The tracery: a ring in the head (inside the arch's curves) on a mullion from the sill.
    bar, steps = _TRACERY
    spring = z0 + tall - rise
    outer, centre = 0.22 * wide, spring + 0.36 * wide
    inner = outer - min(bar, outer / 3.0)
    y = _WINDOW_REVEAL - 0.03
    b.box(middle - bar / 2.0, middle + bar / 2.0, y, y + 0.02, z0 + _SILL, centre - inner, "trim")
    turns = [2.0 * math.pi * k / steps for k in range(steps)]
    b.annulus([(middle + outer * math.cos(t), centre + outer * math.sin(t)) for t in turns],
              [(middle + inner * math.cos(t), centre + inner * math.sin(t)) for t in turns], y, y + 0.02, "trim")


def _pointed_door(b: _Builder, cell: Cell) -> None:
    wide, tall, rise = _pointed(cell, 0.0, "the ground")
    middle, z0 = cell.x + cell.w / 2.0, cell.y
    made = arch(wide, tall, _DOOR_REVEAL, kind="POINTED", wall=(cell.w, cell.h), name="_facade_arch")
    b.adopt(made, (middle, _DOOR_REVEAL / 2.0, z0), "wall")
    # The leaves, behind the opening: the arch's back hides their corners outside.
    b.box(middle - wide / 2.0, middle + wide / 2.0, _DOOR_REVEAL + 0.001, _DOOR_REVEAL + 0.001 + _PANE, z0, z0 + tall,
          "frame")
    stile = min(_FRAME, wide / 8.0)
    b.box(middle - stile / 2.0, middle + stile / 2.0, _DOOR_REVEAL - 0.02, _DOOR_REVEAL, z0, z0 + tall - rise, "trim")


def _eave(b: _Builder, cell: Cell) -> None:
    pitch = _arg(cell, "tiles", 0.25, low=_TILE / 2.0)
    x0, x1, z0, h = cell.x, cell.x + cell.w, cell.y, cell.h
    if h < 0.2 or cell.w < 0.2:
        raise _too_small(cell, "0.2 m each way for its slope, fascia and soffit")
    fascia, _soffit, rise = _EAVE
    out, edge = MOST_PROJECTION - rise, min(fascia, 0.3 * h)
    profile = eave_profile(h)  # soffit, fascia, the tiled slope, the wall (mass.py turns it round corners)
    rows = [[(x, y, z0 + z) for y, z in profile] for x in (x0, x1)]
    b.grid(Grid(np.array(rows, dtype=np.float64), closed_profile=True, closed_path=False, cap="NGON"), "trim")
    count = max(1, round(cell.w / pitch))
    if count > _MOST_PIECES:
        raise _too_many(cell, count, f"tile rows (one every {pitch:g} m); give a wider 'tiles'")
    # Each row a ridge lying on the slope, up from the fascia; it stops where its crest meets the cell's top.
    climb = h - edge
    length = math.hypot(out, climb)
    ny, nz = -climb / length, out / length  # the slope's normal: out and up
    end = 1.0 - nz * rise / climb
    half = min(_TILE, cell.w / count / 3.0)
    feet = [(-out + t * out, z0 + edge + t * climb) for t in (0.0, end)]
    crests = [(y + ny * rise, z + nz * rise) for y, z in feet]
    for k in range(count):
        middle = x0 + (k + 0.5) * cell.w / count
        b.loft([[(middle - half, fy, fz), (middle, cy, cz), (middle + half, fy, fz)]
                for (fy, fz), (cy, cz) in zip(feet, crests, strict=True)], ["trim"], ("trim", "trim"))


def _post(b: _Builder, cell: Cell) -> None:
    out, base, inset = _POST
    x0, x1, z0, z1 = cell.x, cell.x + cell.w, cell.y, cell.y + cell.h
    plinth, side = min(base, 0.2 * cell.h), min(inset, cell.w / 6.0)
    b.box(x0, x1, -min(out + 0.05, MOST_PROJECTION), 0.0, z0, z0 + plinth, "trim")  # its stone base
    b.box(x0 + side, x1 - side, -out, 0.0, z0 + plinth, z1, "frame")  # the timber


def _buttress(b: _Builder, cell: Cell) -> None:
    low, high, share, most = _BUTTRESS
    h = cell.h
    slope = min(most, 0.1 * h)
    setoff = share * h
    profile = ((0.0, 0.0), (-low, 0.0), (-low, setoff), (-high, setoff + slope), (-high, h - slope), (0.0, h))
    rows = [[(x, y, cell.y + z) for y, z in profile] for x in (cell.x, cell.x + cell.w)]
    b.grid(Grid(np.array(rows, dtype=np.float64), closed_profile=True, closed_path=False, cap="NGON"), "trim")


def _pier(b: _Builder, cell: Cell) -> None:
    out = min(_PIER, MOST_PROJECTION)
    _courses(b, cell, cell.x, cell.x + cell.w, cell.y, cell.y + cell.h, -out, 0.0, _COURSE, "trim",
             f"brick courses ({_COURSE:g} m each)")


def _roller_door(b: _Builder, cell: Cell) -> None:
    x0, x1, z0, z1 = cell.x, cell.x + cell.w, cell.y, cell.y + cell.h
    tallest, out, rail = _HOUSING
    housing, rail = min(tallest, 0.15 * cell.h), min(rail, cell.w / 6.0)
    top = z1 - housing
    if top - z0 <= 2.0 * _SLAT:
        raise _too_small(cell, f"over {2.0 * _SLAT:g} m under its coil housing for the shutter's slats")
    b.box(x0, x1, -out, 0.0, top, z1, "frame")  # the coil housing
    b.box(x0, x1, 0.0, WALL_DEPTH, top, z1, "wall")  # the wall behind it, over the opening
    for left, right in ((x0, x0 + rail), (x1 - rail, x1)):  # the guide rails, the opening's sides
        b.box(left, right, 0.0, WALL_DEPTH, z0, top, "wall", front="frame")
    _courses(b, cell, x0 + rail, x1 - rail, z0, top, _DOOR_REVEAL, _DOOR_REVEAL + _SHUTTER, _SLAT, "frame",
             f"shutter slats ({_SLAT:g} m each)")


def eave_profile(height: float) -> tuple[tuple[float, float], ...]:
    """A tiled eave's body ``height`` tall, as ``cornice_profile`` gives a cornice's: as (y, z), out
    toward -Y, clockwise from the wall under the soffit: the soffit out and down, the fascia,
    the tiled slope back up to the wall (the tiles' ridges lie on that slope)."""
    fascia, soffit, rise = _EAVE
    out, edge, under = MOST_PROJECTION - rise, min(fascia, 0.3 * height), soffit * height
    return ((0.0, under), (-out, 0.0), (-out, edge), (0.0, height))


def cornice_profile(height: float) -> tuple[tuple[float, float], ...]:
    """A cornice's profile ``height`` tall, as (y, z): out toward -Y (at most ``MOST_PROJECTION``), up from its bottom."""
    out = min(MOST_PROJECTION, 0.9 * height)
    return ((0.0, 0.0), (-0.25 * out, 0.2 * height), (-0.5 * out, 0.45 * height), (-out, 0.7 * height), (-out, height),
            (0.0, height))


def _cornice(b: _Builder, cell: Cell) -> None:
    rows = [[(x, y, cell.y + z) for y, z in cornice_profile(cell.h)] for x in (cell.x, cell.x + cell.w)]
    b.grid(Grid(np.array(rows, dtype=np.float64), closed_profile=True, closed_path=False, cap="NGON"), "trim")


def _balcony(b: _Builder, cell: Cell) -> None:
    x0, x1, z0 = cell.x, cell.x + cell.w, cell.y
    out = MOST_PROJECTION
    rail = min(_RAIL, cell.h - _SLAB - 0.01)
    if rail < 0.3 or cell.w < 0.3:
        raise _too_small(cell, f"{_SLAB + 0.31:g} m of height and 0.3 m of width for its slab and railing")
    b.box(x0, x1, -out, 0.0, z0, z0 + _SLAB, "trim")
    edge = 0.05
    made = railing([(x0 + edge, -out + edge, z0 + _SLAB), (x1 - edge, -out + edge, z0 + _SLAB)], height=rail,
                   balusters=4, name="_facade_railing")
    b.adopt(made, (0.0, 0.0, 0.0), "frame")


def _shopfront(b: _Builder, cell: Cell) -> None:
    x0, x1, z0, z1 = cell.x, cell.x + cell.w, cell.y, cell.y + cell.h
    riser = _arg(cell, "riser", 0.5, low=0.0, high=0.5 * cell.h)
    border = min(_FRAME * 2.0, cell.w / 6.0)
    if cell.w <= 3.0 * border or cell.h - riser <= 3.0 * border:
        raise _too_small(cell, "room for its glass above the riser")
    b.box(x0, x1, 0.0, WALL_DEPTH, z0, z0 + riser, "trim")  # the stall riser
    ix0, ix1, iz0, iz1 = x0 + border, x1 - border, z0 + riser, z1 - border
    for left, right, bottom in ((x0, ix0, iz0), (ix1, x1, iz0), (ix0, ix1, iz1)):  # the frame, through the wall
        b.box(left, right, 0.0, WALL_DEPTH, bottom, z1, "frame")
    transom = iz0 + 0.75 * (iz1 - iz0)
    b.bands(ix0, ix1, _SHOP_REVEAL, _SHOP_REVEAL + _PANE, (iz0, transom - _TRANSOM / 2.0, transom + _TRANSOM / 2.0, iz1),
            ("glass", "frame", "glass"))


def _door(b: _Builder, cell: Cell) -> None:
    x0, x1, z0, z1 = cell.x, cell.x + cell.w, cell.y, cell.y + cell.h
    border = min(_FRAME * 1.5, cell.w / 6.0, cell.h / 6.0)
    ix0, ix1, iz1 = x0 + border, x1 - border, z1 - border
    for left, right, bottom in ((x0, ix0, z0), (ix1, x1, z0), (ix0, ix1, iz1)):  # the frame; the opening's sides
        b.box(left, right, 0.0, WALL_DEPTH, bottom, z1, "wall", front="frame")
    light = z0 + 0.8 * (iz1 - z0)
    b.bands(ix0, ix1, _DOOR_REVEAL, _DOOR_REVEAL + _PANE, (z0, light, iz1), ("frame", "glass"))  # the leaf, a fanlight


def _pillar(b: _Builder, cell: Cell) -> None:
    b.box(cell.x, cell.x + cell.w, -min(_PILASTER, MOST_PROJECTION), 0.0, cell.y, cell.y + cell.h, "trim")


def _sign(b: _Builder, cell: Cell) -> None:
    x0, x1, z0, z1 = cell.x, cell.x + cell.w, cell.y, cell.y + cell.h
    out, side, rim = _SIGN
    if cell.w > 2.0 * side and cell.h > 2.0 * rim:
        b.box(x0 + side, x1 - side, -out, 0.0, z0 + rim, z1 - rim, "sign")


def _curtain_wall(b: _Builder, cell: Cell) -> None:
    x0, x1, z0, z1 = cell.x, cell.x + cell.w, cell.y, cell.y + cell.h
    pitch = _arg(cell, "mullion", 1.5, low=_MULLION[0])
    if cell.h <= 2.0 * _TRANSOM:
        raise _too_small(cell, f"over {2.0 * _TRANSOM:g} m of height for its transoms")
    width, out = _MULLION
    first, last = math.ceil(x0 / pitch - 1e-9), math.floor(x1 / pitch + 1e-9)
    if last - first + 1 > _MOST_PIECES:
        raise _too_many(cell, last - first + 1, f"mullions (one every {pitch:g} m); give a wider 'mullion'")
    centres = sorted({x0, x1, *(k * pitch for k in range(first, last + 1))})  # on the facade's grid of ``pitch``
    for k, centre in enumerate(centres):
        left, right = max(x0, centre - width / 2.0), min(x1, centre + width / 2.0)
        b.box(left, right, -out, WALL_DEPTH, z0, z1, "frame")  # a mullion, through the wall
        if k + 1 < len(centres):
            pane0, pane1 = right, min(x1, centres[k + 1] - width / 2.0)
            if pane1 - pane0 > _WELD:
                b.box(pane0, pane1, -out / 2.0, WALL_DEPTH, z0, z0 + _TRANSOM, "frame")
                b.box(pane0, pane1, -out / 2.0, WALL_DEPTH, z1 - _TRANSOM, z1, "frame")
                b.box(pane0, pane1, 0.0, _PANE, z0 + _TRANSOM, z1 - _TRANSOM, "glass")


def _lines(values: Iterable[float]) -> list[float]:
    """The distinct values, rising, each within ``_SNAP`` of the one before taken as that one."""
    found: list[float] = []
    for value in sorted(values):
        if not found or value - found[-1] > _SNAP:
            found.append(value)
    return found


def _slab(b: _Builder, cells: Sequence[Cell], ends: tuple[float, float]) -> None:
    """
    The wall: one solid from its face (y = 0) back to ``WALL_DEPTH``, a hole through it at every
    cell ``_hole`` names, its faces in the wall slot, each in the cell it covers (a hole's sides
    in the hole's). Its back starts ``ends[0]`` in from x = 0 and stops ``ends[1]`` short of the
    far end (a mitre; negative runs past), each at most ``_END_SHARE`` of its first or last column.
    """
    xs = _lines(v for c in cells for v in (c.x, c.x + c.w))
    zs = _lines(v for c in cells for v in (c.y, c.y + c.h))
    if len(xs) < 2 or len(zs) < 2:  # no cells, or none wider or taller than the lines tell apart: no wall
        return
    spans = [(bisect.bisect_left(xs, c.x - _SNAP), bisect.bisect_left(xs, c.x + c.w - _SNAP),
              bisect.bisect_left(zs, c.y - _SNAP), bisect.bisect_left(zs, c.y + c.h - _SNAP)) for c in cells]
    owner = np.full((len(xs) - 1, len(zs) - 1), -1, dtype=np.int64)  # the cell on each square of the lines' grid
    for k, (i0, i1, j0, j1) in enumerate(spans):
        owner[i0:i1, j0:j1] = k
    solid = [not _hole(c) for c in cells]

    def wall(i: int, j: int) -> int | None:
        """The cell on square (i, j) when it is wall, else None (a hole, or outside the facade)."""
        k = int(owner[i, j]) if 0 <= i < owner.shape[0] and 0 <= j < owner.shape[1] else -1
        return k if k >= 0 and solid[k] else None

    on_x: dict[int, set[int]] = {}  # each vertical line's corners (z indices), and each horizontal line's
    on_z: dict[int, set[int]] = {}
    for i0, i1, j0, j1 in spans:
        for i in (i0, i1):
            on_x.setdefault(i, set()).update((j0, j1))
        for j in (j0, j1):
            on_z.setdefault(j, set()).update((i0, i1))
    last = len(xs) - 1
    start, end = ends
    start = min(start, _END_SHARE * (xs[1] - xs[0])) if start > 0.0 else start
    end = min(end, _END_SHARE * (xs[last] - xs[last - 1])) if end > 0.0 else end
    points: list[Point] = []
    numbered: dict[tuple[int, int, int, bool], int] = {}

    def vertex(i: int, j: int, k: int, back: bool) -> int:
        """Corner (i, j) of cell k's faces, at the front or the back; two copies where only the two
        squares diagonally across it are wall (a pinch), one for each side's cells."""
        ne, nw, sw, se = (wall(i, j) is not None, wall(i - 1, j) is not None, wall(i - 1, j - 1) is not None,
                          wall(i, j - 1) is not None)
        side = int(spans[k][0] >= i) if ne == sw and nw == se and ne != nw else 0
        key = (i, j, side, back)
        if key not in numbered:
            x = xs[i] + (start if back and i == 0 else 0.0) - (end if back and i == last else 0.0)
            numbered[key] = len(points)
            points.append((x, WALL_DEPTH if back else 0.0, zs[j]))
        return numbered[key]

    polygons: list[list[int]] = []
    owners: list[int] = []
    for k, (i0, i1, j0, j1) in enumerate(spans):
        if not solid[k] or i0 == i1 or j0 == j1:  # a hole, or a cell thinner than the lines tell apart
            continue
        # Round the cell's rectangle through every corner on its sides, noting the square across each step.
        loop = ([((i, j0), (i, j0 - 1)) for i in sorted(on_z[j0]) if i0 <= i < i1]
                + [((i1, j), (i1, j)) for j in sorted(on_x[i1]) if j0 <= j < j1]
                + [((i, j1), (i - 1, j1)) for i in sorted(on_z[j1], reverse=True) if i0 < i <= i1]
                + [((i0, j), (i0 - 1, j - 1)) for j in sorted(on_x[i0], reverse=True) if j0 < j <= j1])
        front = [vertex(i, j, k, False) for (i, j), _ in loop]
        back = [vertex(i, j, k, True) for (i, j), _ in loop]
        polygons += [front, back[::-1]]
        owners += [k, k]
        for m, (_, (si, sj)) in enumerate(loop):
            if wall(si, sj) is None:  # a hole's side (the hole's), or the facade's rim
                m1 = (m + 1) % len(loop)
                polygons.append([front[m], front[m1], back[m1], back[m]])
                across = int(owner[si, sj]) if 0 <= si < owner.shape[0] and 0 <= sj < owner.shape[1] else -1
                owners.append(across if across >= 0 else k)
    if polygons:
        b.solid(points, polygons, ["wall"] * len(polygons), owners)


#: The part (``agent.parts``) of a terminal's faces that are not wall: the rest are ``trim``.
_PARTS = {"WINDOW": "window", "ARCH_WINDOW": "window", "BAY_WINDOW": "window", "CURTAIN_WALL": "window",
          "SHOPFRONT": "window", "DOOR": "door", "CORNICE": "cornice", "BALCONY": "balcony",
          "LATTICE_WINDOW": "window", "TRACERY_WINDOW": "window", "STEEL_WINDOW": "window", "POINTED_DOOR": "door",
          "ROLLER_DOOR": "door", "EAVE": "eave", "POST": "post", "BUTTRESS": "buttress", "PIER": "pier"}


def _stamp_parts(obj: bpy.types.Object, cells: Sequence[Cell], part: str | None) -> None:
    """Every face in a part: ``part`` when given, else ``wall`` for the wall slot and the cell's own part."""
    if part is not None:
        _ = stamp(obj, part)
        return
    mesh = cast(bpy.types.Mesh, obj.data)
    count = len(mesh.polygons)
    owner = np.zeros(count, dtype=np.int32)
    found = next(a for a in mesh.attributes if a.name == CELL_ATTRIBUTE)
    assert isinstance(found, bpy.types.IntAttribute)
    found.data.foreach_get("value", owner)
    slot = np.zeros(count, dtype=np.int32)
    mesh.polygons.foreach_get("material_index", slot)
    wall = SLOTS.index("wall")
    _ = assign(obj, ["wall" if s == wall else _PARTS.get(cells[c].rule, "trim")
                     for c, s in zip(owner.tolist(), slot.tolist(), strict=True)])


_TERMINALS: dict[str, Callable[[_Builder, Cell], None]] = {
    "WALL": _wall, "WINDOW": _window, "DOOR": _door, "ARCH_WINDOW": _arch_window, "BAY_WINDOW": _bay_window,
    "CORNICE": _cornice, "BALCONY": _balcony, "SHOPFRONT": _shopfront, "PILLAR": _pillar, "SIGN": _sign,
    "CURTAIN_WALL": _curtain_wall, "EAVE": _eave, "LATTICE_WINDOW": _lattice_window, "POST": _post,
    "TRACERY_WINDOW": _tracery_window, "POINTED_DOOR": _pointed_door, "BUTTRESS": _buttress, "PIER": _pier,
    "STEEL_WINDOW": _steel_window, "ROLLER_DOOR": _roller_door}


def _check_args(rules: Mapping[str, Any]) -> None:
    """Every terminal argument the rules give, on each part and option, picked by the seed or not."""
    for where, terminal, args in _given_args(rules):
        known = _TERMINAL_ARGS.get(terminal, ())
        unknown = sorted(str(key) for key in set(args) - set(known))
        if unknown:
            raise ValueError(f"{where}: {terminal} takes no argument {unknown[0]!r}{suggest(unknown[0], known)}; "
                             f"it takes: {', '.join(known) or 'none'}")
        for key, value in args.items():
            if key in _FLAGS:
                if not isinstance(value, bool):
                    raise TypeError(f"{where}: args[{key!r}] must be true or false, not {shown(value)}")
            else:
                _ = number(value, f"{where}: args[{key!r}]")


def _floors(cells: Sequence[Cell], floor_rules: Sequence[str]) -> int:
    """How many floor-rule applications the cells came from."""
    found: set[str] = set()
    for cell in cells:
        steps = cell.path.split("/")
        for k, step in enumerate(steps):
            if step.split("#")[0] in floor_rules:
                found.add("/".join(steps[:k + 1]))
                break
    return len(found)


def _ends(value: object) -> tuple[float, float]:
    """``facade``'s ``ends``: two numbers, each at most ``_MOST_END`` either way, else an error naming it."""
    if isinstance(value, str | bytes) or not isinstance(value, Sequence):
        raise TypeError(f"ends must be two numbers (start, end), not {shown(value)}")
    if len(value) != 2:
        raise ValueError(f"ends must be two numbers (start, end), not {len(value)} of them")
    start, end = (number(v, f"ends[{k}]", low=-_MOST_END, high=_MOST_END) for k, v in enumerate(value))
    return start, end


def facade(width: float, height: float, *, style: str | Mapping[str, Any] = "VICTORIAN", seed: int = 0,
           name: str = "Facade", part: str | None = None, ends: Sequence[float] = (0.0, 0.0)) -> bpy.types.Object:
    """
    Build a facade: ``style``'s rules evaluated over ``width`` x ``height`` (``building.evaluate``),
    every terminal cell built as mesh. The object stands in the XZ plane, its bottom-left corner
    at the origin and its wall face at y = 0 looking toward -Y; projections come out at most 0.4 m,
    openings are set back.

    The wall is a slab ``WALL_DEPTH`` (0.3 m) thick, its back at y = 0.3, and every opening goes
    through it. Every piece is a closed solid (no edge one face uses, none three do; pieces touch
    and overlap, unwelded), as Gate 1's ``manifold`` check asks.

    Terminals: WALL (``args``: ``rusticated``, grooved courses 0.3 m tall), WINDOW (sill, frame,
    glass), DOOR (frame, leaf and fanlight), ARCH_WINDOW (a round arch through the
    wall, ``shapes.arch``; ``keystone``), BAY_WINDOW (a three-sided oriel 0.4 m out, glazed),
    CORNICE (a molding swept across the cell), BALCONY (a slab with a ``shapes.railing``),
    SHOPFRONT (stall riser of ``riser`` m, framed glass with a transom), PILLAR (a pilaster), SIGN
    (a sign box on the wall), CURTAIN_WALL (glass between mullions every ``mullion`` m, 1.5 by
    default, counted from the facade's left edge, with transoms), EAVE (a tiled pent roof sloping
    out from the wall, over a soffit, a tile row every ``tiles`` m, 0.25 by default),
    LATTICE_WINDOW (a WINDOW behind a timber lattice, a pane every ``lattice`` m, 0.2 by
    default), POST (a timber post on a stone base), TRACERY_WINDOW (a pointed arch through the
    wall, glazed, a mullion carrying a ring of tracery in its head), POINTED_DOOR (a pointed arch
    through the wall, its leaves behind), BUTTRESS (a stepped buttress, 0.4 m out below its
    set-off), PIER (a brick pier in courses), STEEL_WINDOW (a steel frame of panes ``pane`` m
    across, 0.5 by default, over a sill) and ROLLER_DOOR (a slatted shutter in guide rails under
    its coil housing).

    The mesh has material slots ``SLOTS`` (wall, trim, glass, frame, sign, with materials
    ``AgentFacade_<slot>`` made once and shared, or the style's own ``colours``), flat faces, world-aligned UVs at 512 px/m (of a
    2048 texture) in ``UVMap``, parts (``agent.parts``: ``wall`` for the wall slot, else ``window``,
    ``door``, ``cornice``, ``balcony``, ``eave``, ``post``, ``buttress``, ``pier`` or ``trim`` by
    the cell's terminal), the face int attribute
    ``facade_cell`` and ``obj["agent_facade"]``
    (JSON): ``{"style", "seed", "width", "height", "floors", "cells": [{"rule", "x", "y", "w", "h",
    "path"}]}``, ``floors`` counting the style's ``floor_rules``.

    :param width: The facade's width in metres.
    :param height: Its height in metres.
    :param style: A name in ``STYLES``, that of a place's style (``agent.themes``), or a style dict (``start``
        and ``rules``, or ``based_on``, and optionally ``name``, ``floor_height``, ``floor_rules``, ``corner``,
        ``colours`` and ``roofs``; see ``styles``).
    :param seed: Picks the rules' ``choose`` options, and among several ``colours``.
    :param name: The object's name; Blender adds ``.001`` if it is taken.
    :param part: One part (``agent.parts``) for every face instead of the parts by terminal.
    :param ends: How far the wall's back starts in from x = 0 and stops short of the far end, in
        metres (each at most 4 either way; negative runs past the end): a mitre, so the walls of a
        building's sides meet at its corners (``mass`` gives them). Each is held to 45% of the
        wall's first (or last) column, so the back never crosses itself.
    :return: The new object, in the active collection.
    :raises TypeError: For arguments of the wrong type.
    :raises ValueError: For an unknown style or rule, an unknown terminal argument on any part or
        option (picked by the seed or not), sizes the rules cannot fit, a cell too small for its
        terminal or with over 10,000 mullions, courses, bars, tile rows or slats (naming its
        path), or ``ends`` not two numbers within 4 m.
    """
    wide = number(width, "width", low=0.0, above=True)
    tall = number(height, "height", low=0.0, above=True)
    mitres = _ends(ends)
    chosen = resolve(style)
    style_name, rules, start, floor_rules = chosen.name, chosen.rules, chosen.start, chosen.floor_rules
    label = name_arg(name)
    own_part = None if part is None else check_name(part)
    _check_args(rules)
    cells = evaluate(rules, start, wide, tall, seed=seed)
    builder = _Builder()
    try:
        for index, cell in enumerate(cells):
            builder.cell = index
            _TERMINALS[cell.rule](builder, cell)
        _slab(builder, cells, mitres)
        record = json.dumps({"style": style_name, "seed": seed, "width": wide, "height": tall,
                             "floors": _floors(cells, floor_rules),
                             "cells": [{"rule": c.rule, "x": c.x, "y": c.y, "w": c.w, "h": c.h, "path": c.path}
                                       for c in cells]})
        mesh = bpy.data.meshes.new(label)
        created: list[bpy.types.Material] = []
        try:
            builder.finish(mesh)
            for material in slot_materials(created, chosen.picked(seed)):
                mesh.materials.append(material)
            mark_slots(mesh)
            obj = bpy.data.objects.new(label, mesh)
        except BaseException:
            bpy.data.meshes.remove(mesh)
            for material in created:
                bpy.data.materials.remove(material)
            raise
        try:
            bpy.context.collection.objects.link(obj)  # refused when the active collection is linked from a library
            obj[RECORD] = record
            _stamp_parts(obj, cells, own_part)
        except BaseException:
            bpy.data.objects.remove(obj)
            bpy.data.meshes.remove(mesh)
            for material in created:
                bpy.data.materials.remove(material)
            raise
        return obj
    finally:
        builder.bm.free()
