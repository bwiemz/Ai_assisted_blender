# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
What is round the furniture: floors, walls with their doorways and windows cut in them, ceilings, and
the woodwork; doors and windows as things of their own.

Walls are one face thick and face into their rooms. Seen from outside they are not there, so a room can
be looked into and worked in; light still stops at them, and seen from inside nothing is missing.
"""

from __future__ import annotations

__all__ = ("Cell", "door", "shell", "window")

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from ._shape import Shape
from .pieces import Kit, Piece
from .plan import TURNS, Opening

#: Before a slot's name: it is not to be seen from behind, or not from above.
_BEHIND, _ABOVE = "BEHIND:", "ABOVE:"


@dataclass
class Cell:
    """One room of a shell: where its middle is, how large it is inside, and what is let into its walls."""

    kind: str
    x: float
    y: float
    width: float
    depth: float
    openings: list[Opening] = field(default_factory=list[Opening])
    wet: bool = False


#: Each wall's start, the way along it seen from inside, and the way into the room.
_ALONG = {"N": (1.0, 0.0), "E": (0.0, -1.0), "S": (-1.0, 0.0), "W": (0.0, 1.0)}


def _start(cell: Cell, wall: str) -> tuple[float, float]:
    w, d = cell.width / 2.0, cell.depth / 2.0
    return {"N": (cell.x - w, cell.y + d), "E": (cell.x + w, cell.y + d), "S": (cell.x + w, cell.y - d),
            "W": (cell.x - w, cell.y - d)}[wall]


def _where(cell: Cell, wall: str, at: float) -> float:
    """How far along a wall, from its start, a place on it is."""
    return {"N": at + cell.width / 2.0, "E": cell.depth / 2.0 - at, "S": cell.width / 2.0 - at,
            "W": at + cell.depth / 2.0}[wall]


def shell(cells: Sequence[Cell], height: float, kit: Kit, *, thick: float, see_in: bool,
          outline: tuple[float, float, float, float]) -> Shape:
    """
    The shell of one room or several, one mesh. ``outline`` is the rectangle the outer walls' outsides
    make; ``thick`` how thick the walls are, rooms next to each other being that far apart.
    """
    s = kit.shape()
    mark, over = (_BEHIND, _ABOVE) if see_in else ("", "")
    x0, y0, x1, y1 = outline
    for cell in cells:
        floor, wall = ("wet_floor", "wet_wall") if cell.wet else ("floor", "wall")
        w, d = cell.width / 2.0, cell.depth / 2.0
        low = [(cell.x - w, cell.y - d, 0.0), (cell.x + w, cell.y - d, 0.0), (cell.x + w, cell.y + d, 0.0),
               (cell.x - w, cell.y + d, 0.0)]
        along_x = cell.width >= cell.depth
        size = (cell.width, cell.depth) if along_x else (cell.depth, cell.width)
        _ = s.quad(low if along_x else [low[1], low[2], low[3], low[0]], floor, uv=size)
        run = 0.0
        for side, (ax, ay) in _ALONG.items():
            sx, sy = _start(cell, side)
            long = cell.width if side in "NS" else cell.depth
            holes = []
            for one in cell.openings:
                if one.wall == side:
                    mid = _where(cell, side, one.at)
                    holes.append((mid - one.width / 2.0, one.low, mid + one.width / 2.0, one.high, one))
            cuts = [(a, b, c, e) for a, b, c, e, _ in holes]
            _ = s.grid((sx, sy, 0.0), (ax, ay, 0.0), [0.0, long, *(v for a, _, c, _ in cuts for v in (a, c))],
                       [0.0, height, *(v for _, b, _, e in cuts for v in (b, e))],
                       mark + wall, start=run, without=cuts)
            run += long
            _woodwork(s, kit, cell, side, long, height, holes, thick, mark)
        ceiling = [(x, y, height) for x, y, _ in low][::-1]
        _ = s.quad(ceiling, mark + "ceiling", uv=(cell.width, cell.depth))
        _beams(s, kit, cell, height, over)
    # The slab under it all, a little proud of the walls' outsides.
    _ = s.box(((x0 + x1) / 2.0, (y0 + y1) / 2.0, -0.16), (x1 - x0, y1 - y0, 0.158), "CONCRETE", bevel=0.004)
    if not see_in:
        _outside(s, cells, height, outline, thick)
    return s


def _outside(s: Shape, cells: Sequence[Cell], height: float, outline: tuple[float, float, float, float],
             thick: float) -> None:
    """The walls' outer faces and a flat top."""
    x0, y0, x1, y1 = outline
    slot = "outside"
    for side, start, way, long in (("N", (x1, y1), (-1.0, 0.0), x1 - x0), ("E", (x1, y0), (0.0, 1.0), y1 - y0),
                                   ("S", (x0, y0), (1.0, 0.0), x1 - x0),
                                   ("W", (x0, y1), (0.0, -1.0), y1 - y0)):
        holes = []
        for cell in cells:
            reach = {"N": y1 - cell.y - cell.depth / 2.0, "E": x1 - cell.x - cell.width / 2.0,
                     "S": cell.y - cell.depth / 2.0 - y0, "W": cell.x - cell.width / 2.0 - x0}[side]
            if reach > thick + 0.01:
                continue  # its wall there is inside
            for one in cell.openings:
                if one.wall == side:
                    at = (cell.x if side in "NS" else cell.y) + one.at
                    mid = {"N": x1 - at, "E": at - y0, "S": at - x0, "W": y1 - at}[side]
                    holes.append((mid - one.width / 2.0, one.low, mid + one.width / 2.0, one.high))
        _ = s.grid((*start, 0.0), (*way, 0.0), [0.0, long, *(v for a, _, c, _ in holes for v in (a, c))],
                   [0.0, height + 0.15, *(v for _, b, _, e in holes for v in (b, e))], slot,
                   without=holes)
    top = height + 0.15
    _ = s.quad([(x0, y0, top), (x1, y0, top), (x1, y1, top), (x0, y1, top)], "CONCRETE")


def _woodwork(s: Shape, kit: Kit, cell: Cell, side: str, long: float, height: float,
              holes: Sequence[tuple[float, float, float, float, Opening]], through: float, mark: str) -> None:
    """Skirting, cornice, and what lines and frames each opening in one wall."""
    sx, sy = _start(cell, side)
    turn = TURNS[side]
    trim = mark + "trim"
    kind = kit.style.legs
    # In the wall's own frame: x along it from its start, y from the wall (0) out of the room, z up.
    _ = s.place((sx, sy, 0.0), turn)
    back = (0.0, 1.0, 0.0)
    if not cell.wet:
        tall = {"TAPER": 0.08, "TURNED": 0.16, "PLANK": 0.12, "STEEL": 0.07}[kind]
        at = 0.0
        for a, _, b, _, one in sorted([hole for hole in holes if hole[4].low < 0.1], key=lambda hole: hole[0]):
            edge = 0.07 if one.kind == "DOOR" or one.kind == "ARCH" else 0.0
            if a - edge - at > 0.03:
                _ = s.box(((at + a - edge) / 2.0, -0.008, 0.0), (a - edge - at, 0.016, tall), trim, bevel=0.004,
                          bare=back)
            at = b + edge
        if long - at > 0.03:
            _ = s.box(((at + long) / 2.0, -0.008, 0.0), (long - at, 0.016, tall), trim, bevel=0.004, bare=back)
        if kind == "TURNED":
            _ = s.box((long / 2.0, -0.02, height - 0.045), (long, 0.04, 0.045), mark + "ceiling", bevel=0.012,
                      bare=back)
            _ = s.box((long / 2.0, -0.01, height - 0.11), (long, 0.02, 0.065), mark + "ceiling", bevel=0.006, bare=back)
    for a, low, b, high, one in holes:
        mid, wide = (a + b) / 2.0, b - a
        door = one.kind != "WINDOW"
        # The faces inside the opening, as deep as the wall, or halfway where the next room does the rest.
        thick = one.deep or through
        lining = [((a, 0.0, high), (b, 0.0, high), (b, thick, high), (a, thick, high))[::-1],
                  ((a, thick, low), (a, 0.0, low), (a, 0.0, high), (a, thick, high))[::-1],
                  ((b, 0.0, low), (b, thick, low), (b, thick, high), (b, 0.0, high))[::-1],
                  ((a, 0.0, low), (b, 0.0, low), (b, thick, low), (a, thick, low))]
        for i, corners in enumerate(lining):
            _ = s.quad(corners, "floor" if door and i == 3 else "trim")
        edge = {"TAPER": 0.055, "TURNED": 0.095, "PLANK": 0.1, "STEEL": 0.05}[kind]
        proud = {"TAPER": 0.014, "TURNED": 0.026, "PLANK": 0.03, "STEEL": 0.012}[kind]
        for x in (a - edge / 2.0, b + edge / 2.0):
            _ = s.box((x, -proud / 2.0, low), (edge, proud, high - low), trim, bevel=0.004, bare=back)
        beam = 1.5 if kind == "PLANK" else 1.0
        _ = s.box((mid, -proud * beam / 2.0, high), (wide + 2.0 * edge + (0.12 if kind == "PLANK" else 0.0),
                                                     proud * beam, edge * beam), trim, bevel=0.005, bare=back)
        if not door:
            _ = s.box((mid, -0.03, low - 0.03), (wide + 2.0 * edge + 0.05, 0.06, 0.03), trim, bevel=0.006, bare=back)
    _ = s.place()


def _beams(s: Shape, kit: Kit, cell: Cell, height: float, over: str) -> None:
    """A rustic ceiling's beams, across the shorter way; an industrial one's, of steel."""
    kind = kit.style.legs
    if kind not in ("PLANK", "STEEL") or cell.wet or height < 2.45:
        return
    across = cell.width >= cell.depth
    long, short = (cell.width, cell.depth) if across else (cell.depth, cell.width)
    count = max(1, round(long / (1.3 if kind == "PLANK" else 2.6)))
    up = (0.0, 0.0, 1.0)
    for i in range(count):
        at = ((i + 0.5) / count - 0.5) * long
        where = (cell.x + at, cell.y) if across else (cell.x, cell.y + at)
        size = (0.15, short) if across else (short, 0.15)
        if kind == "PLANK":
            _ = s.box((*where, height - 0.17), (*size, 0.17), over + "wood", bevel=0.014, bare=up)
        else:
            thin = (0.02, short) if across else (short, 0.02)
            _ = s.box((*where, height - 0.018), (*size, 0.018), over + "metal", bevel=0.002, bare=up)
            _ = s.box((*where, height - 0.2), (*thin, 0.19), over + "metal", bevel=0.001, bare=up)
            _ = s.box((*where, height - 0.215), (*size, 0.018), over + "metal", bevel=0.002)


def door(kit: Kit, width: float, height: float) -> Piece:
    """A door's leaf, its hinge at the origin: it reaches along +X, its face to the room at y = 0."""
    s, kind = kit.shape(), kit.style.legs
    w, h, t = width - 0.012, height - 0.012, 0.042
    mid = 0.006 + w / 2.0
    if kind == "TURNED":
        rail = 0.11
        _ = s.boxes("door", ((0.006 + rail / 2.0, t / 2.0, 0.006), (rail, t, h)),
                    ((0.006 + w - rail / 2.0, t / 2.0, 0.006), (rail, t, h)),
                    ((mid, t / 2.0, 0.006), (w - 2.0 * rail, t, 0.2)),
                    ((mid, t / 2.0, h - rail + 0.006), (w - 2.0 * rail, t, rail)),
                    ((mid, t / 2.0, 0.86), (w - 2.0 * rail, t, 0.16)), ((mid, t / 2.0, 0.2), (0.09, t, h - 0.25)),
                    bevel=0.005)
        _ = s.box((mid, t / 2.0, 0.1), (w - 0.1, 0.014, h - 0.15), "door", bevel=0.0005)
        each = (w - 2.0 * rail - 0.09) / 2.0
        for x in (0.006 + rail + each / 2.0, 0.006 + w - rail - each / 2.0):
            for z, tall in ((0.25, 0.56), (1.07, h - rail - 1.11)):
                _ = s.box((x, t / 2.0, z), (each - 0.07, 0.03, tall), "door", bevel=0.008)
    elif kind == "PLANK":
        count = max(3, round(w / 0.16))
        for i in range(count):
            _ = s.box((0.006 + (i + 0.5) * w / count, t / 2.0, 0.006), (w / count - 0.003, t, h), "door", bevel=0.005)
        for z in (0.28, h - 0.34):
            for y in (-0.004, t + 0.004):
                _ = s.box((0.006 + 0.42 * w, y, z), (0.82 * w, 0.008, 0.05), "metal", bevel=0.002)
    elif kind == "STEEL":
        _ = s.box((mid, t / 2.0, 0.006), (w, t, h), "door", bevel=0.003)
        for y in (0.0, t):
            for z in (0.012, 0.95, h - 0.07):
                _ = s.box((mid, y, z), (w - 0.01, 0.014, 0.07), "metal", bevel=0.002)
    else:
        _ = s.box((mid, t / 2.0, 0.006), (w, t, h), "door", bevel=0.003)
    x, z = 0.006 + w - 0.06, 1.02
    for way in (-1.0, 1.0):
        y = 0.0 if way < 0.0 else t
        if kind == "PLANK":
            ring = [(x + 0.035 * math.cos(a), y + way * 0.018, z + 0.035 * math.sin(a))
                    for a in np.linspace(0.0, 2.0 * math.pi, 14, endpoint=False)]
            _ = s.rod(ring, 0.006, "metal", sides=7, closed=True).box((x, y + way * 0.01, z + 0.02),
                                                                      (0.035, 0.02, 0.04), "metal", bevel=0.004)
        elif kind == "TURNED":
            _ = s.place((x, y, z), tilt=-90.0 * way).lathe((0.0, 0.0, 0.0), [(0.027, 0.0), (0.027, 0.006),
                                                                             (0.01, 0.012), (0.01, 0.03),
                                                                             (0.026, 0.042), (0.027, 0.056),
                                                                             (0.0, 0.066)], "metal", sides=18).place()
        else:
            _ = s.rod([(x, y, z), (x, y + way * 0.05, z), (x - 0.11, y + way * 0.05, z)], 0.009, "metal", sides=8)
    return Piece("Door", s)


def window(kit: Kit, width: float, height: float) -> Piece:
    """A window to stand in an opening: its foot at z = 0, its middle at the origin."""
    s, kind = kit.shape(), kit.style.legs
    t, deep = {"TAPER": (0.05, 0.05), "TURNED": (0.055, 0.06), "PLANK": (0.06, 0.07), "STEEL": (0.035, 0.04)}[kind]
    slot = "metal" if kind == "STEEL" else "trim"
    x, bar = width / 2.0 - t / 2.0, 0.55 * t
    _ = s.boxes(slot, ((-x, 0.0, 0.0), (t, deep, height)), ((x, 0.0, 0.0), (t, deep, height)),
                ((0.0, 0.0, 0.0), (width - 2.0 * t, deep, t)), ((0.0, 0.0, height - t), (width - 2.0 * t, deep, t)),
                bevel=0.004)
    each = {"TAPER": (1.0, 9.0), "TURNED": (0.36, 0.42), "PLANK": (0.3, 0.32), "STEEL": (0.42, 0.42)}[kind]
    columns, rows = max(1, round(width / each[0])), max(1, round(height / each[1]))
    for i in range(1, columns):
        _ = s.box((-width / 2.0 + i * width / columns, 0.0, t), (bar, 0.7 * deep, height - 2.0 * t), slot, bevel=0.002)
    for j in range(1, rows):
        thick = 1.8 * bar if kind == "TURNED" and j == rows // 2 and rows > 2 else bar
        _ = s.box((0.0, 0.0, j * height / rows - thick / 2.0), (width - 2.0 * t, 0.72 * deep, thick), slot, bevel=0.002)
    _ = s.quad([(-width / 2.0 + t, 0.0, t), (width / 2.0 - t, 0.0, t), (width / 2.0 - t, 0.0, height - t),
                (-width / 2.0 + t, 0.0, height - t)], "GLASS")
    return Piece("Window", s)
