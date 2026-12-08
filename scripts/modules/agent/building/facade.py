# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Facades from a split grammar: ``facade`` evaluates a style's rules over a width and height, then
builds every terminal cell as mesh.

The facade stands in the XZ plane, its bottom-left corner at the origin, x along its width and z
up, its wall face at y = 0 looking toward -Y. Projections (cornices, bay windows, balconies,
sills, pilasters, signs, mullions) come out toward -Y by at most 0.4 m; openings are set back
toward +Y (windows 0.15 m, doors 0.2 m, shop fronts 0.1 m).
"""

from __future__ import annotations

__all__ = ("CELL_ATTRIBUTE", "MOST_PROJECTION", "RECORD", "SLOTS", "TEXEL_DENSITY", "TEXTURE_SIZE", "facade")

import itertools
import json
import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any, cast

import bmesh
import bpy
import numpy as np
from mathutils import Vector

from .._numbers import number, shown
from .._uvproject import world_aligned
from ..parts import assign, check_name, stamp
from ..schema import suggest
from ..shapes import arch, railing
from ..shapes.core import Grid, Layout, add_grid, name_arg
from ._plan import SLOTS, TEXEL_DENSITY, TEXTURE_SIZE, slot_materials
from .grammar import Cell, _given_args, evaluate  # pyright: ignore[reportPrivateUsage] (the package's own rules)
from .styles import resolve

#: The face attribute holding each face's cell: its index in ``obj["agent_facade"]["cells"]``.
CELL_ATTRIBUTE = "facade_cell"
#: The custom property holding the facade's style, seed, size, floors and cells (JSON).
RECORD = "agent_facade"
#: How far anything comes out of the wall face, in metres.
MOST_PROJECTION = 0.4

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
_WELD = 1e-5  # metres: vertices this close become one
_MOST_PIECES = 10_000  # mullions, courses, bars, tile rows or slats in one cell
_TERMINAL_ARGS: dict[str, tuple[str, ...]] = {"WALL": ("rusticated",), "ARCH_WINDOW": ("keystone",),
                                              "SHOPFRONT": ("riser",), "CURTAIN_WALL": ("mullion",),
                                              "EAVE": ("tiles",), "LATTICE_WINDOW": ("lattice",),
                                              "STEEL_WINDOW": ("pane",)}

_FLAGS = ("rusticated", "keystone")  # terminal arguments that are true or false; the others are numbers

_OUT = Vector((0.0, -1.0, 0.0))
_IN = Vector((0.0, 1.0, 0.0))
_LEFT = Vector((-1.0, 0.0, 0.0))
_RIGHT = Vector((1.0, 0.0, 0.0))
_UP = Vector((0.0, 0.0, 1.0))
_DOWN = Vector((0.0, 0.0, -1.0))

Point = tuple[float, float, float]


class _Builder:
    """A facade's bmesh: faces wound to look a given way, each with its material slot and cell."""

    def __init__(self) -> None:
        self.bm: bmesh.types.BMesh = bmesh.new()
        self.cells: bmesh.types.BMLayerItem[int] = self.bm.faces.layers.int.new(CELL_ATTRIBUTE)
        self.cell: int = 0
        self.layout: Layout = Layout()

    def face(self, corners: Sequence[Point], slot: str, facing: Vector) -> None:
        made = self.bm.faces.new([self.bm.verts.new(c) for c in corners])
        made.normal_update()
        if made.normal.dot(facing) < 0.0:
            made.normal_flip()
        self._own(made, slot)

    def _own(self, made: bmesh.types.BMFace, slot: str) -> None:
        made.material_index = SLOTS.index(slot)
        made[self.cells] = self.cell
        made.tag = True

    def front(self, x0: float, x1: float, z0: float, z1: float, y: float, slot: str) -> None:
        """A rectangle in the plane at depth ``y``, looking out."""
        if x1 - x0 > _WELD and z1 - z0 > _WELD:
            self.face(((x0, y, z0), (x1, y, z0), (x1, y, z1), (x0, y, z1)), slot, _OUT)

    def box(self, x0: float, x1: float, y0: float, y1: float, z0: float, z1: float, slot: str, *,
            back: bool = False) -> None:
        """A box from y0 (its front) to y1; its back only with ``back``."""
        self.front(x0, x1, z0, z1, y0, slot)
        self.face(((x0, y0, z0), (x0, y1, z0), (x0, y1, z1), (x0, y0, z1)), slot, _LEFT)
        self.face(((x1, y0, z0), (x1, y1, z0), (x1, y1, z1), (x1, y0, z1)), slot, _RIGHT)
        self.face(((x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)), slot, _UP)
        self.face(((x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0)), slot, _DOWN)
        if back:
            self.face(((x0, y1, z0), (x1, y1, z0), (x1, y1, z1), (x0, y1, z1)), slot, _IN)

    def reveal(self, x0: float, x1: float, z0: float, z1: float, depth: float, slot: str, *,
               bottom: bool = True) -> None:
        """An opening's sides, from the wall face back to ``depth``, looking into it."""
        self.face(((x0, 0.0, z0), (x0, depth, z0), (x0, depth, z1), (x0, 0.0, z1)), slot, _RIGHT)
        self.face(((x1, 0.0, z0), (x1, depth, z0), (x1, depth, z1), (x1, 0.0, z1)), slot, _LEFT)
        self.face(((x0, 0.0, z1), (x1, 0.0, z1), (x1, depth, z1), (x0, depth, z1)), slot, _DOWN)
        if bottom:
            self.face(((x0, 0.0, z0), (x1, 0.0, z0), (x1, depth, z0), (x0, depth, z0)), slot, _UP)

    def ring(self, outer: tuple[float, float, float, float], inner: tuple[float, float, float, float], y: float,
             slot: str) -> None:
        """The border between two rectangles (x0, x1, z0, z1), ``inner`` inside ``outer``, at depth ``y``."""
        ox0, ox1, oz0, oz1 = outer
        ix0, ix1, iz0, iz1 = inner
        self.front(ox0, ix0, oz0, oz1, y, slot)
        self.front(ix1, ox1, oz0, oz1, y, slot)
        self.front(ix0, ix1, oz0, iz0, y, slot)
        self.front(ix0, ix1, iz1, oz1, y, slot)

    def _adopt_new(self, slot: str) -> list[bmesh.types.BMFace]:
        made = [face for face in self.bm.faces if not face.tag]
        for face in made:
            self._own(face, slot)
        return made

    def grid(self, grid: Grid, slot: str) -> None:
        """A swept shell (``shapes``' grid), wound out."""
        add_grid(self.bm, grid, self.layout, 1.0, 30.0)
        _ = bmesh.ops.recalc_face_normals(self.bm, faces=self._adopt_new(slot))

    def adopt(self, obj: bpy.types.Object, offset: Point, slot: str) -> None:
        """A ``shapes`` object's mesh, moved by ``offset``; the object and its mesh are removed."""
        mesh = cast(bpy.types.Mesh, obj.data)
        try:
            self.bm.from_mesh(mesh)
        finally:
            bpy.data.objects.remove(obj)
            bpy.data.meshes.remove(mesh)
        made = self._adopt_new(slot)
        verts = list({vert for face in made for vert in face.verts})
        _ = bmesh.ops.translate(self.bm, vec=offset, verts=verts)


def _arg(cell: Cell, key: str, default: float, *, low: float, high: float | None = None) -> float:
    return number(cell.args.get(key, default), f"{cell.path}: args[{key!r}]", low=low, high=high, above=True)


def _too_small(cell: Cell, need: str) -> ValueError:
    return ValueError(f"{cell.path}: a {cell.rule} cell {cell.w:.3g} x {cell.h:.3g} m is too small; it needs {need}")


def _too_many(cell: Cell, count: int, what: str) -> ValueError:
    return ValueError(f"{cell.path}: a {cell.rule} cell {cell.w:.3g} x {cell.h:.3g} m would have {count} {what}, "
                      f"over the {_MOST_PIECES} a cell may have")


def _courses(b: _Builder, cell: Cell, x0: float, x1: float, z0: float, z1: float, y: float, course: float | None,
             slot: str, what: str, *, closed: bool) -> None:
    """A front at depth ``y`` from ``z0`` to ``z1`` in courses about ``course`` tall (one with None), a V
    groove going in between each two; its ends closed with ``closed``."""
    courses = max(1, round((z1 - z0) / course)) if course is not None else 1
    if courses > _MOST_PIECES:
        raise _too_many(cell, courses, what)
    step = (z1 - z0) / courses
    half, deep = _GROOVE[0] / 2.0, _GROOVE[1]
    for k in range(courses):
        bottom, top = z0 + k * step, z0 + (k + 1) * step
        b.front(x0, x1, bottom + (half if k else 0.0), top - (half if k < courses - 1 else 0.0), y, slot)
        if k < courses - 1:  # a V groove above this course
            low, high = top - half, top + half
            b.face(((x0, y, low), (x1, y, low), (x1, y + deep, top), (x0, y + deep, top)), slot, Vector((0.0, -1.0, 1.0)))
            b.face(((x0, y + deep, top), (x1, y + deep, top), (x1, y, high), (x0, y, high)), slot, Vector((0.0, -1.0, -1.0)))
            if closed:
                b.face(((x0, y, low), (x0, y + deep, top), (x0, y, high)), slot, _RIGHT)
                b.face(((x1, y, low), (x1, y + deep, top), (x1, y, high)), slot, _LEFT)


def _wall(b: _Builder, cell: Cell) -> None:
    rusticated = cell.args.get("rusticated", False)
    if not isinstance(rusticated, bool):
        raise TypeError(f"{cell.path}: args['rusticated'] must be true or false, not {shown(rusticated)}")
    _courses(b, cell, cell.x, cell.x + cell.w, cell.y, cell.y + cell.h, 0.0, _COURSE if rusticated else None, "wall",
             f"rusticated courses ({_COURSE:g} m each)", closed=True)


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


def _glazing(b: _Builder, x0: float, x1: float, z0: float, z1: float, depth: float) -> None:
    """A frame round an opening and the glass inside it, at ``depth``."""
    frame = min(_FRAME, (x1 - x0) / 4.0, (z1 - z0) / 4.0)
    b.ring((x0, x1, z0, z1), (x0 + frame, x1 - frame, z0 + frame, z1 - frame), depth, "frame")
    b.front(x0 + frame, x1 - frame, z0 + frame, z1 - frame, depth, "glass")


def _window(b: _Builder, cell: Cell) -> None:
    x0, x1, z0, z1 = cell.x, cell.x + cell.w, cell.y, cell.y + cell.h
    if cell.h <= 2.0 * _SILL or cell.w <= 2.0 * _FRAME:
        raise _too_small(cell, f"over {2.0 * _SILL:g} m each way")
    b.box(x0, x1, -_SILL, _WINDOW_REVEAL, z0, z0 + _SILL, "trim")  # the sill, its top the opening's bottom
    b.reveal(x0, x1, z0 + _SILL, z1, _WINDOW_REVEAL, "wall", bottom=False)
    _glazing(b, x0, x1, z0 + _SILL, z1, _WINDOW_REVEAL)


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
    # The glass, a rectangle behind the opening: the arch's back hides it outside.
    b.front(middle - wide / 2.0, middle + wide / 2.0, z0 + _SILL, z0 + tall, _WINDOW_REVEAL + 0.001, "glass")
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
    b.front(x0, x1, z0, z1, 0.0, "wall")  # the wall behind, seen through the glass
    for (ax, ay), (bx, by) in itertools.pairwise(plan):
        facing = Vector((by - ay, -(bx - ax), 0.0))  # the side's outward normal in plan
        for bottom, top, slot in ((z0, z0 + lower, "trim"), (z0 + lower, z1 - upper, "glass"), (z1 - upper, z1, "trim")):
            b.face(((ax, ay, bottom), (bx, by, bottom), (bx, by, top), (ax, ay, top)), slot, facing)
    b.face([(x, y, z1) for x, y in plan], "trim", _UP)
    b.face([(x, y, z0) for x, y in plan], "trim", _DOWN)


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
    b.box(x0, x1, -_SILL, reveal, z0, z0 + _SILL, "trim")  # a concrete sill
    b.reveal(x0, x1, z0 + _SILL, z1, reveal, "wall", bottom=False)
    _glazing(b, x0, x1, z0 + _SILL, z1, reveal)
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
    # The glass, a rectangle behind the opening: the arch's back hides it outside.
    b.front(middle - wide / 2.0, middle + wide / 2.0, z0 + _SILL, z0 + tall, _WINDOW_REVEAL + 0.001, "glass")
    b.box(middle - wide / 2.0, middle + wide / 2.0, -_SILL, _WINDOW_REVEAL, z0, z0 + _SILL, "trim")
    # The tracery: a ring in the head (inside the arch's curves) on a mullion from the sill.
    bar, steps = _TRACERY
    spring = z0 + tall - rise
    outer, centre = 0.22 * wide, spring + 0.36 * wide
    inner = outer - min(bar, outer / 3.0)
    y = _WINDOW_REVEAL - 0.03
    b.box(middle - bar / 2.0, middle + bar / 2.0, y, y + 0.02, z0 + _SILL, centre - inner, "trim")
    for k in range(steps):
        turns = [2.0 * math.pi * (k + j) / steps for j in (0, 1)]
        ring = [(middle + radius * math.cos(t), y, centre + radius * math.sin(t))
                for radius, order in ((outer, turns), (inner, turns[::-1])) for t in order]
        b.face(ring, "trim", _OUT)


def _pointed_door(b: _Builder, cell: Cell) -> None:
    wide, tall, rise = _pointed(cell, 0.0, "the ground")
    middle, z0 = cell.x + cell.w / 2.0, cell.y
    made = arch(wide, tall, _DOOR_REVEAL, kind="POINTED", wall=(cell.w, cell.h), name="_facade_arch")
    b.adopt(made, (middle, _DOOR_REVEAL / 2.0, z0), "wall")
    # The leaves, behind the opening: the arch's back hides their corners outside.
    b.front(middle - wide / 2.0, middle + wide / 2.0, z0, z0 + tall, _DOOR_REVEAL + 0.001, "frame")
    stile = min(_FRAME, wide / 8.0)
    b.box(middle - stile / 2.0, middle + stile / 2.0, _DOOR_REVEAL - 0.02, _DOOR_REVEAL, z0, z0 + tall - rise, "trim")


def _eave(b: _Builder, cell: Cell) -> None:
    pitch = _arg(cell, "tiles", 0.25, low=_TILE / 2.0)
    x0, x1, z0, h = cell.x, cell.x + cell.w, cell.y, cell.h
    if h < 0.2 or cell.w < 0.2:
        raise _too_small(cell, "0.2 m each way for its slope, fascia and soffit")
    fascia, soffit, rise = _EAVE
    out, edge, under = MOST_PROJECTION - rise, min(fascia, 0.3 * h), soffit * h
    b.front(x0, x1, z0, z0 + under, 0.0, "wall")  # the wall under the soffit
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
    down, up = Vector((0.0, -out, -climb)), Vector((0.0, out, climb))
    for k in range(count):
        middle = x0 + (k + 0.5) * cell.w / count
        (fy0, fz0), (fy1, fz1) = feet
        (cy0, cz0), (cy1, cz1) = crests
        left, right = middle - half, middle + half
        b.face(((left, fy0, fz0), (left, fy1, fz1), (middle, cy1, cz1), (middle, cy0, cz0)), "trim",
               Vector((-1.0, ny, nz)))
        b.face(((middle, cy0, cz0), (middle, cy1, cz1), (right, fy1, fz1), (right, fy0, fz0)), "trim",
               Vector((1.0, ny, nz)))
        b.face(((left, fy0, fz0), (middle, cy0, cz0), (right, fy0, fz0)), "trim", down)
        b.face(((left, fy1, fz1), (middle, cy1, cz1), (right, fy1, fz1)), "trim", up)


def _post(b: _Builder, cell: Cell) -> None:
    out, base, inset = _POST
    x0, x1, z0, z1 = cell.x, cell.x + cell.w, cell.y, cell.y + cell.h
    plinth, side = min(base, 0.2 * cell.h), min(inset, cell.w / 6.0)
    b.box(x0, x1, -min(out + 0.05, MOST_PROJECTION), 0.0, z0, z0 + plinth, "trim")  # its stone base
    b.front(x0, x1, z0 + plinth, z1, 0.0, "wall")  # the wall behind it, seen beside the inset timber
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
    x0, x1, z0, z1 = cell.x, cell.x + cell.w, cell.y, cell.y + cell.h
    b.face(((x0, -out, z0), (x0, 0.0, z0), (x0, 0.0, z1), (x0, -out, z1)), "trim", _LEFT)
    b.face(((x1, -out, z0), (x1, 0.0, z0), (x1, 0.0, z1), (x1, -out, z1)), "trim", _RIGHT)
    b.face(((x0, -out, z1), (x1, -out, z1), (x1, 0.0, z1), (x0, 0.0, z1)), "trim", _UP)
    b.face(((x0, -out, z0), (x1, -out, z0), (x1, 0.0, z0), (x0, 0.0, z0)), "trim", _DOWN)
    _courses(b, cell, x0, x1, z0, z1, -out, _COURSE, "trim", f"brick courses ({_COURSE:g} m each)", closed=False)


def _roller_door(b: _Builder, cell: Cell) -> None:
    x0, x1, z0, z1 = cell.x, cell.x + cell.w, cell.y, cell.y + cell.h
    tallest, out, rail = _HOUSING
    housing, rail = min(tallest, 0.15 * cell.h), min(rail, cell.w / 6.0)
    top = z1 - housing
    if top - z0 <= 2.0 * _SLAT:
        raise _too_small(cell, f"over {2.0 * _SLAT:g} m under its coil housing for the shutter's slats")
    b.box(x0, x1, -out, 0.0, top, z1, "frame")  # the coil housing
    inner = (x0 + rail, x1 - rail, z0, top)
    b.ring((x0, x1, z0, top), inner, 0.0, "frame")  # the guide rails
    b.reveal(*inner, _DOOR_REVEAL, "wall", bottom=False)
    _courses(b, cell, x0 + rail, x1 - rail, z0, top, _DOOR_REVEAL, _SLAT, "frame",
             f"shutter slats ({_SLAT:g} m each)", closed=False)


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
    b.front(x0, x1, z0, z0 + cell.h, 0.0, "wall")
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
    b.front(x0, x1, z0, z0 + riser, 0.0, "trim")  # the stall riser
    inner = (x0 + border, x1 - border, z0 + riser, z1 - border)
    b.ring((x0, x1, z0 + riser, z1), inner, 0.0, "frame")
    b.reveal(*inner, _SHOP_REVEAL, "frame")
    ix0, ix1, iz0, iz1 = inner
    transom = iz0 + 0.75 * (iz1 - iz0)
    b.front(ix0, ix1, iz0, transom - _TRANSOM / 2.0, _SHOP_REVEAL, "glass")
    b.front(ix0, ix1, transom - _TRANSOM / 2.0, transom + _TRANSOM / 2.0, _SHOP_REVEAL, "frame")
    b.front(ix0, ix1, transom + _TRANSOM / 2.0, iz1, _SHOP_REVEAL, "glass")


def _door(b: _Builder, cell: Cell) -> None:
    x0, x1, z0, z1 = cell.x, cell.x + cell.w, cell.y, cell.y + cell.h
    border = min(_FRAME * 1.5, cell.w / 6.0, cell.h / 6.0)
    inner = (x0 + border, x1 - border, z0, z1 - border)
    b.ring((x0, x1, z0, z1), inner, 0.0, "frame")
    b.reveal(*inner, _DOOR_REVEAL, "wall", bottom=False)
    ix0, ix1, iz0, iz1 = inner
    light = iz0 + 0.8 * (iz1 - iz0)
    b.front(ix0, ix1, iz0, light, _DOOR_REVEAL, "frame")  # the leaf
    b.front(ix0, ix1, light, iz1, _DOOR_REVEAL, "glass")  # the fanlight


def _pillar(b: _Builder, cell: Cell) -> None:
    b.box(cell.x, cell.x + cell.w, -min(_PILASTER, MOST_PROJECTION), 0.0, cell.y, cell.y + cell.h, "trim")


def _sign(b: _Builder, cell: Cell) -> None:
    x0, x1, z0, z1 = cell.x, cell.x + cell.w, cell.y, cell.y + cell.h
    out, side, rim = _SIGN
    b.front(x0, x1, z0, z1, 0.0, "wall")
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
        b.box(left, right, -out, 0.0, z0, z1, "frame")
        if k + 1 < len(centres):
            pane0, pane1 = right, min(x1, centres[k + 1] - width / 2.0)
            if pane1 - pane0 > _WELD:
                b.box(pane0, pane1, -out / 2.0, 0.0, z0, z0 + _TRANSOM, "frame")
                b.box(pane0, pane1, -out / 2.0, 0.0, z1 - _TRANSOM, z1, "frame")
                b.front(pane0, pane1, z0 + _TRANSOM, z1 - _TRANSOM, 0.0, "glass")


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


def facade(width: float, height: float, *, style: str | Mapping[str, Any] = "VICTORIAN", seed: int = 0,
           name: str = "Facade", part: str | None = None) -> bpy.types.Object:
    """
    Build a facade: ``style``'s rules evaluated over ``width`` x ``height`` (``building.evaluate``),
    every terminal cell built as mesh. The object stands in the XZ plane, its bottom-left corner
    at the origin and its wall face at y = 0 looking toward -Y; projections come out at most 0.4 m,
    openings are set back.

    Terminals: WALL (``args``: ``rusticated``, grooved courses 0.3 m tall), WINDOW (sill, reveal,
    frame, glass), DOOR (frame, reveal, leaf and fanlight), ARCH_WINDOW (a round arch through the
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
    ``AgentFacade_<slot>`` made once and shared), flat faces, world-aligned UVs at 512 px/m (of a
    2048 texture) in ``UVMap``, parts (``agent.parts``: ``wall`` for the wall slot, else ``window``,
    ``door``, ``cornice``, ``balcony``, ``eave``, ``post``, ``buttress``, ``pier`` or ``trim`` by
    the cell's terminal), the face int attribute
    ``facade_cell`` and ``obj["agent_facade"]``
    (JSON): ``{"style", "seed", "width", "height", "floors", "cells": [{"rule", "x", "y", "w", "h",
    "path"}]}``, ``floors`` counting the style's ``floor_rules``.

    :param width: The facade's width in metres.
    :param height: Its height in metres.
    :param style: A name in ``STYLES`` or a style dict (``start``, ``rules``, and optionally
        ``name``, ``floor_height``, ``floor_rules`` and ``corner``).
    :param seed: Picks the rules' ``choose`` options.
    :param name: The object's name; Blender adds ``.001`` if it is taken.
    :param part: One part (``agent.parts``) for every face instead of the parts by terminal.
    :return: The new object, in the active collection.
    :raises TypeError: For arguments of the wrong type.
    :raises ValueError: For an unknown style or rule, an unknown terminal argument on any part or
        option (picked by the seed or not), sizes the rules cannot fit, or a cell too small for its terminal or with over 10,000 mullions, courses, bars, tile
        rows or slats (naming its path).
    """
    wide = number(width, "width", low=0.0, above=True)
    tall = number(height, "height", low=0.0, above=True)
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
        _ = bmesh.ops.remove_doubles(builder.bm, verts=list(builder.bm.verts), dist=_WELD)
        for face in builder.bm.faces:
            face.smooth = False
        world_aligned(builder.bm, TEXEL_DENSITY / TEXTURE_SIZE)
        record = json.dumps({"style": style_name, "seed": seed, "width": wide, "height": tall,
                             "floors": _floors(cells, floor_rules),
                             "cells": [{"rule": c.rule, "x": c.x, "y": c.y, "w": c.w, "h": c.h, "path": c.path}
                                       for c in cells]})
        mesh = bpy.data.meshes.new(label)
        created: list[bpy.types.Material] = []
        try:
            builder.bm.to_mesh(mesh)
            mesh.update()
            for material in slot_materials(created):
                mesh.materials.append(material)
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
