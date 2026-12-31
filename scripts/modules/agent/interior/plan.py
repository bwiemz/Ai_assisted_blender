# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
Where the furniture of a room goes: a rectangle with its doors and windows, and what has been put in it.

A piece is only put where it fits: not into another, not before a door, no tall one across a window, not
in the space another needs to be used, and never so that somebody could not walk from a door to what is
there already.
"""

from __future__ import annotations

__all__ = ("Opening", "Placed", "Space")

import math
import random
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

from .pieces import PIECES, Kit, Piece, Top

Rect = tuple[float, float, float, float]
Array = npt.NDArray[Any]

#: Each wall's turn for a piece with its back to it, in degrees.
TURNS = {"N": 0.0, "E": -90.0, "S": 180.0, "W": 90.0}
#: Half as wide as somebody passing sideways, in metres.
_BODY = 0.2
#: Below this, a thing stands in the way of somebody walking.
_HEAD = 1.95


@dataclass(frozen=True)
class Opening:
    """
    A door, a window or an open way through a wall.

    :ivar wall: ``N`` (+Y), ``E`` (+X), ``S`` (-Y) or ``W`` (-X).
    :ivar at: Its middle along the wall: x or y, from the room's middle.
    :ivar kind: ``DOOR``, ``WINDOW`` or ``ARCH``.
    :ivar inward: Whether a door's leaf opens into this room.
    :ivar deep: How far its lining reaches from this room; 0 is all through the wall.
    """

    wall: str
    at: float
    width: float
    low: float
    high: float
    kind: str = "DOOR"
    inward: bool = True
    deep: float = 0.0


@dataclass(frozen=True)
class Placed:
    """A piece where it goes: its origin, its turn about Z in degrees, and what it stands on, if not the floor."""

    kind: str
    piece: Piece
    x: float
    y: float
    z: float
    turn: float
    on: Placed | None = None
    wall: str = ""

    def world(self, x: float, y: float) -> tuple[float, float]:
        """A point of the piece's own, in the room."""
        c, s = math.cos(math.radians(self.turn)), math.sin(math.radians(self.turn))
        return self.x + c * x - s * y, self.y + s * x + c * y

    @property
    def rect(self) -> Rect:
        return _covered(self.piece, self.x, self.y, self.turn)

    @property
    def top(self) -> float:
        return self.z + self.piece.bounds[5]


def _covered(piece: Piece, x: float, y: float, turn: float, before: float = 0.0, *, only_before: bool = False) -> Rect:
    """The rectangle a piece covers when put there, with ``before`` metres in front of it."""
    x0, y0, _, x1, y1, _ = piece.bounds
    if only_before:
        y1 = y0
    y0 -= before
    c, s = math.cos(math.radians(turn)), math.sin(math.radians(turn))
    xs = [x + c * a - s * b for a in (x0, x1) for b in (y0, y1)]
    ys = [y + s * a + c * b for a in (x0, x1) for b in (y0, y1)]
    return min(xs), min(ys), max(xs), max(ys)


def _strip(one: Placed, deep: float) -> Rect:
    """Where those stand who come to sit down on a piece: along the middle of the ``deep`` metres before it."""
    x0, y0, _, x1, _, _ = one.piece.bounds
    ends = [one.world(x, y0 - 0.5 * deep) for x in (x0 + 0.2, x1 - 0.2)]
    return min(x for x, _ in ends), min(y for _, y in ends), max(x for x, _ in ends), max(y for _, y in ends)


def _meet(a: Rect, b: Rect, slack: float = 0.004) -> bool:
    return a[0] < b[2] - slack and b[0] < a[2] - slack and a[1] < b[3] - slack and b[1] < a[3] - slack


def _grown(a: Rect, by: float) -> Rect:
    return a[0] - by, a[1] - by, a[2] + by, a[3] + by


class Space:
    """
    A room being furnished: ``width`` along x, ``depth`` along y, its middle at the origin.

    :ivar placed: What is in it.
    :ivar things: How much lies about: 1 is usual, 0 is nothing but the furniture.
    """

    def __init__(self, width: float, depth: float, height: float, openings: Sequence[Opening], kit: Kit, *,
                 things: float = 1.0, seed: int = 0) -> None:
        self.width: float = width
        self.depth: float = depth
        self.height: float = height
        self.openings: tuple[Opening, ...] = tuple(openings)
        self.kit: Kit = kit
        self.things: float = things
        self.chance: random.Random = random.Random(f"space/{seed}")
        self.placed: list[Placed] = []
        self._solid: list[tuple[Rect, float, float]] = []
        self._access: list[Rect] = []
        self._ways: list[Rect] = []
        self._doors: list[Rect] = []
        self._swings: list[Rect] = []
        for door in self.openings:
            if door.kind != "WINDOW":
                deep = max(door.width + 0.05, 0.9) if door.kind == "DOOR" and door.inward else 0.7
                self._doors.append(self._before(door.wall, door.at, door.width + 0.1, deep))
                if door.kind == "DOOR" and door.inward:
                    self._swings.append(self._doors[-1])
        # The floor in squares: where the middle of somebody walking can be, and where they can get to.
        cell = max(0.1, math.sqrt(width * depth) / 90.0)
        across, along = max(2, round(width / cell)), max(2, round(depth / cell))
        self._xs: Array = (np.arange(across) + 0.5) * width / across - width / 2.0
        self._ys: Array = (np.arange(along) + 0.5) * depth / along - depth / 2.0
        self._open: Array = np.ones((across, along), dtype=bool)
        self._open[np.abs(self._xs) > width / 2.0 - _BODY, :] = False
        self._open[:, np.abs(self._ys) > depth / 2.0 - _BODY] = False
        self._reached: Array | None = None

    # -- Measures ---------------------------------------------------------------------------------

    @property
    def area(self) -> float:
        return self.width * self.depth

    def length(self, wall: str) -> float:
        return self.width if wall in "NS" else self.depth

    def _before(self, wall: str, at: float, width: float, deep: float, off: float = 0.0) -> Rect:
        """The floor before a stretch of wall."""
        x, y, h = self.width / 2.0, self.depth / 2.0, width / 2.0
        if wall == "N":
            return at - h, y - off - deep, at + h, y - off
        if wall == "S":
            return at - h, -y + off, at + h, -y + off + deep
        if wall == "E":
            return x - off - deep, at - h, x - off, at + h
        return -x + off, at - h, -x + off + deep, at + h

    def against(self, piece: Piece, wall: str, at: float, gap: float = 0.0) -> tuple[float, float, float]:
        """Where a piece goes with its back to a wall and its middle at ``at`` along it: x, y and turn."""
        turn = TURNS[wall]
        x0, _, _, x1, y1, _ = piece.bounds
        px, py = {"N": (at, self.depth / 2.0), "S": (at, -self.depth / 2.0), "E": (self.width / 2.0, at),
                  "W": (-self.width / 2.0, at)}[wall]
        c, s = math.cos(math.radians(turn)), math.sin(math.radians(turn))
        a, b = (x0 + x1) / 2.0, (0.0 if piece.hangs == "WALL" else y1) + gap
        return px - (c * a - s * b), py - (s * a + c * b), turn

    def windows(self) -> list[Opening]:
        return [one for one in self.openings if one.kind == "WINDOW"]

    def doors(self) -> list[Opening]:
        return [one for one in self.openings if one.kind != "WINDOW"]

    def some(self, count: float) -> int:
        """``count`` as ``things`` has it, chance settling the odd part."""
        wanted = count * self.things
        return int(wanted) + (self.chance.random() < wanted - int(wanted))

    # -- Whether something fits -------------------------------------------------------------------

    def free(self, rect: Rect, low: float, high: float, *, doors: bool = True, access: bool = True,
             slack: float = 0.004,
             under: Placed | None = None) -> bool:
        """Whether a box is inside the room with nothing in it but ``under``, nor in a door's way or in what another
        piece needs."""
        x, y = self.width / 2.0 + 0.002, self.depth / 2.0 + 0.002
        if rect[0] < -x or rect[2] > x or rect[1] < -y or rect[3] > y or high > self.height + 0.001:
            return False
        tucked = under.rect if under else None
        if any(_meet(rect, other, slack) and low < top and bottom < high and other != tucked for other, bottom,
               top in self._solid):
            return False
        if low < _HEAD and doors and any(_meet(rect, other) for other in self._doors):
            return False
        return not (low < _HEAD and access and any(_meet(rect, other) for other in self._access))

    def _across(self, wall: str, a: float, b: float, low: float, high: float) -> bool:
        """Whether a stretch of wall has an opening in it between these heights, or a window's curtains."""
        for one in self.openings:
            side = 0.3 if one.kind == "WINDOW" and one.high - one.low > 0.8 else 0.06
            if one.wall == wall and a < one.at + one.width / 2.0 + side and one.at - one.width / 2.0 - side < b \
                    and low < one.high + 0.06 and one.low - 0.02 < high:
                return True
        return False

    def _span(self, rect: Rect) -> tuple[slice, slice]:
        i, j = np.searchsorted(self._xs, (rect[0], rect[2])), np.searchsorted(self._ys, (rect[1], rect[3]))
        return slice(int(i[0]), int(i[1])), slice(int(j[0]), int(j[1]))

    def _reach(self, open_: Array) -> Array:
        """The squares one can get to from the first door, or where there is none, from the most open one."""
        seen = np.zeros_like(open_)
        if self._doors:
            start = self._span(_grown(self._doors[0], 0.05))
            seen[start] = open_[start]
        elif open_.any():
            where = np.argwhere(open_)
            i, j = where[len(where) // 2]
            seen[i, j] = True
        # Along whole free runs at a time, one way and then the other, until nothing is new.
        runs = []
        for flat in (open_, open_.T):
            ends = np.cumsum(~flat, axis=1) + np.arange(len(flat))[:, None] * (flat.shape[1] + 1)
            runs.append(ends)
        count = int(seen.sum())
        while count:
            for turned, ends in zip((False, True), runs, strict=True):
                now = seen.T if turned else seen
                lit = np.zeros(ends.size + ends.shape[0] + 1, dtype=bool)
                lit[ends[now]] = True
                now = lit[ends] & (open_.T if turned else open_)
                seen = now.T if turned else now
            now_count = int(seen.sum())
            if now_count == count:
                break
            count = now_count
        return seen

    def walkable(self, extra: Rect | None = None, need: Rect | None = None, way: Rect | None = None) -> bool:
        """Whether one can walk from a door to the others and to the front of everything, with ``extra`` stood there
        too, which has ``need`` before it, or at least ``way``."""
        if self._reached is None:
            self._reached = self._reach(self._open)
        seen = self._reached
        if extra is not None:
            covered = self._span(_grown(extra, _BODY))
            if seen[covered].any():
                open_ = self._open.copy()
                open_[covered] = False
                seen = self._reach(open_)
                if not seen.any():
                    return False
                if any(not seen[self._span(_grown(rect, 0.05))].any() for rect in (*self._doors[1:], *self._ways)) or \
                        any(not seen[self._span(_grown(rect, _BODY))].any() for rect in self._access):
                    return False
        if way is not None and not seen[self._span(_grown(way, 0.05))].any():
            return False
        if need is not None:
            return bool(seen[self._span(_grown(need, _BODY))].any())
        return bool(seen.any()) and (extra is not None or all(
            seen[self._span(_grown(rect, by))].any() for rects, by in ((self._doors, 0.05), (self._access, _BODY))
            for rect in rects))

    def keep_way(self, piece: Placed, deep: float) -> None:
        """Let nothing that comes later close the way to the ``deep`` metres before a piece, if there is one now."""
        way = _strip(piece, deep)
        if self.walkable(way=way):
            self._ways.append(way)

    # -- Putting things there ---------------------------------------------------------------------

    def make(self, kind: str, /, **sizes: object) -> Piece:
        """A piece of a kind, in the room's style."""
        return PIECES[kind](self.kit, **sizes)

    def put(self, kind: str, piece: Piece, x: float, y: float, turn: float, z: float = 0.0, *, on: Placed | None = None,
            wall: str = "", solid: bool = True, access: bool = True) -> Placed:
        """Put a piece there, whether or not it fits."""
        one = Placed(kind, piece, x, y, z, turn, on, wall)
        self.placed.append(one)
        if solid and on is None and piece.bounds[5] - piece.bounds[2] > 0.03:
            low, high = z + piece.bounds[2], z + piece.bounds[5]
            self._solid.append((one.rect, low, high))
            if low < 1.0 and high > 0.15:
                self._open[self._span(_grown(one.rect, _BODY))] = False
                self._reached = None
        if access and piece.clear and on is None:
            self._access.append(self._need(piece, x, y, turn, piece.clear))
        return one

    def _need(self, piece: Piece, x: float, y: float, turn: float, clear: float) -> Rect:
        """The floor before a piece, as much of it as is in the room."""
        rect = _covered(piece, x, y, turn, clear, only_before=True)
        w, d = self.width / 2.0, self.depth / 2.0
        return max(rect[0], -w), max(rect[1], -d), min(rect[2], w), min(rect[3], d)

    def try_put(self, kind: str, piece: Piece, x: float, y: float, turn: float, *, loose: bool = False, wall: str = "",
                walk: bool = True, access: bool = True, under: Placed | None = None, way: float = 0.0) -> Placed | None:
        """Put a standing piece there if it fits; ``loose`` ones may stand where another piece wants its front free,
        and partly under ``under``. One must be able to walk to the ``way`` metres before it."""
        rect = _covered(piece, x, y, turn)
        low, high = piece.bounds[2], piece.bounds[5]
        if not self.free(rect, max(low, 0.0), high, access=not loose, under=under):
            return None
        need = None
        if piece.clear and not loose and access:
            need = self._need(piece, x, y, turn, piece.clear)
            whole = _covered(piece, x, y, turn, piece.clear, only_before=True)
            if (need[2] - need[0]) * (need[3] - need[1]) < 0.75 * (whole[2] - whole[0]) * (whole[3] - whole[1]):
                return None
            if any(_meet(need, other) and bottom < 1.0 for other, bottom, _ in self._solid):
                return None
        strip = _strip(Placed(kind, piece, x, y, 0.0, turn), way) if way else None
        if walk and high > 0.15 and not self.walkable(rect, need, strip):
            return None
        if strip is not None:
            self._ways.append(strip)
        return self.put(kind, piece, x, y, turn, wall=wall, access=need is not None)

    def spots(self, wall: str, half: float, step: float = 0.1) -> list[float]:
        """Middles along a wall for something ``half`` as wide."""
        reach = self.length(wall) / 2.0 - half
        if reach < -0.002:
            return []
        reach = max(reach, 0.0)
        count = max(1, int(2.0 * reach / step))
        found = {round(-reach + 2.0 * reach * i / count, 4) for i in range(count + 1)}
        found.update(one.at for one in self.openings if one.wall == wall and one.kind == "WINDOW" and abs(one.at)
                     <= reach)
        found.add(0.0)
        return sorted(found)

    def wall(self, kind: str, piece: Piece | None = None, *, walls: str = "NEWS", middle: float = 0.0,
             corner: float = 0.0,
             near: tuple[float, float] | None = None, far: tuple[float, float] | None = None, window: float = 0.0,
             order: float = 0.0, gap: float = 0.0, walk: bool = True, loose: bool = False,
             **sizes: object) -> Placed | None:
        """
        Stand a piece with its back to a wall, at the best place it fits: ``middle``, ``corner`` and ``window``
        are how much it wants to be there, ``near`` and ``far`` a point it wants to be by or away from, ``order``
        how much it prefers the walls named first.
        """
        piece = piece or self.make(kind, **sizes)
        x0, _, low, x1, _, high = piece.bounds
        half = (x1 - x0) / 2.0
        found: list[tuple[float, str, float]] = []
        for rank, wall in enumerate(walls):
            reach = max(self.length(wall) / 2.0 - half, 0.01)
            for at in self.spots(wall, half):
                if self._across(wall, at - half, at + half, max(low, 0.0), high) and gap < 0.5:
                    continue
                x, y, _ = self.against(piece, wall, at, gap)
                score = self.chance.uniform(0.0, 0.12) - order * rank + (corner - middle) * abs(at) / reach
                if near:
                    score -= math.hypot(x - near[0], y - near[1])
                if far:
                    score += 0.5 * math.hypot(x - far[0], y - far[1])
                if window:
                    lit = [abs(one.at - at) for one in self.windows() if one.wall == wall]
                    score += window * (1.0 - min(min(lit) / 1.2, 1.0)) if lit else 0.0
                found.append((score, wall, at))
        for _, wall, at in sorted(found, reverse=True):
            x, y, turn = self.against(piece, wall, at, gap)
            if one := self.try_put(kind, piece, x, y, turn, wall=wall, walk=walk, loose=loose):
                return one
        return None

    def hang(self, kind: str, piece: Piece | None = None, *, over: Placed | None = None, z: float = 1.5,
             walls: str = "NEWS",
             wall: str = "", at: float | None = None, middle: float = 0.0, **sizes: object) -> Placed | None:
        """Hang a piece on a wall with its foot at ``z``: over another, at a place on a wall, or where there is room."""
        piece = piece or self.make(kind, **sizes)
        x0, _, low, x1, _, high = piece.bounds
        half = (x1 - x0) / 2.0
        if over is not None:
            wall = over.wall
            mid = over.rect
            at = (mid[0] + mid[2]) / 2.0 if wall in "NS" else (mid[1] + mid[3]) / 2.0
        if wall and at is not None:
            places = [(0.0, wall, at)]
        else:
            places = [(self.chance.random() - middle * abs(spot) / max(self.length(one) / 2.0, 0.1), one, spot)
                      for one in walls for spot in self.spots(one, half + 0.08, 0.25)]
        for _, one, spot in sorted(places, reverse=True):
            if self._across(one, spot - half, spot + half, z + low, z + high):
                continue
            x, y, turn = self.against(piece, one, spot)
            if self.free(_covered(piece, x, y, turn), z + low, z + high, doors=False, access=False):
                return self.put(kind, piece, x, y, turn, z, wall=one)
        return None

    def facing(self, target: Placed, kind: str, piece: Piece, gaps: Iterable[float], *, aside: Sequence[float] = (0.0,),
               walk: bool = True) -> Placed | None:
        """Stand a piece looking at the front of another, the first of ``gaps`` metres away that fits."""
        front = target.piece.bounds[1]
        mid = (target.piece.bounds[0] + target.piece.bounds[3]) / 2.0
        for gap in gaps:
            for shift in aside:
                x, y = target.world(mid + shift, front - gap + piece.bounds[1])
                if one := self.try_put(kind, piece, x, y, target.turn + 180.0, walk=walk, loose=True):
                    return one
        return None

    def beside(self, target: Placed, kind: str, piece: Piece, side: float, gap: float = 0.03, *,
               back: bool = True) -> Placed | None:
        """Stand a piece at the side of another (``side`` -1 or 1), their backs in line."""
        x0, y0, _, x1, y1, _ = target.piece.bounds
        a0, b0, _, a1, b1, _ = piece.bounds
        x = x1 + gap - a0 if side > 0 else x0 - gap - a1
        y = y1 - b1 if back else (y0 + y1 - b0 - b1) / 2.0
        return self.try_put(kind, piece, *target.world(x, y), target.turn, loose=True)

    def middle(self, kind: str, piece: Piece, margin: float, *, turns: Sequence[float] = (0.0, 90.0),
               centre: float = 0.25,
               loose: bool = False) -> Placed | None:
        """Stand a piece out in the room, ``margin`` metres free all round, where it is most open."""
        step = max(0.15, math.sqrt(self.area) / 60.0)
        xs = np.arange(-self.width / 2.0 + 0.2, self.width / 2.0 - 0.2 + 1e-6, step)
        ys = np.arange(-self.depth / 2.0 + 0.2, self.depth / 2.0 - 0.2 + 1e-6, step)
        xs, ys = np.append(xs, 0.0), np.append(ys, 0.0)
        gx, gy = (one.ravel() for one in np.meshgrid(xs, ys, indexing="ij"))
        solids = np.array([[*rect] for rect, low, _ in self._solid if low < _HEAD] + [[*rect] for rect in self._doors],
                          dtype=np.float64).reshape(-1, 4)
        best: list[tuple[float, float, float, float]] = []
        for turn in turns:
            a0, b0, a1, b1 = _covered(piece, 0.0, 0.0, turn)
            x0, y0, x1, y1 = gx + a0, gy + b0, gx + a1, gy + b1
            room = np.minimum.reduce([x0 + self.width / 2.0, self.width / 2.0 - x1, y0 + self.depth / 2.0,
                                      self.depth / 2.0 - y1])
            if len(solids):
                dx = np.maximum(solids[None, :, 0] - x1[:, None], x0[:, None] - solids[None, :, 2])
                dy = np.maximum(solids[None, :, 1] - y1[:, None], y0[:, None] - solids[None, :, 3])
                room = np.minimum(room, np.maximum(dx, dy).min(axis=1))
            score = np.minimum(room, 1.5 * margin + 0.3) - centre * np.hypot(gx, gy) / max(self.width, self.depth)
            good = np.flatnonzero(room >= margin - 1e-6)
            for i in good[np.argsort(-score[good], kind="stable")][:12]:
                best.append((float(score[i]), float(gx[i]), float(gy[i]), turn))
        for _, x, y, turn in sorted(best, reverse=True):
            if one := self.try_put(kind, piece, x, y, turn, loose=loose):
                return one
        return None

    def around(self, table: Placed, kind: str, piece: Piece, *, ends: bool = True, each: float = 0.62,
               tuck: float = 0.2,
               most: int = 99) -> list[Placed]:
        """Seats round a table, their fronts under it."""
        x0, y0, _, x1, y1, _ = table.piece.bounds
        a0, b0, _, a1, _, _ = piece.bounds
        wide = max(a1 - a0 + 0.06, each)
        spots: list[tuple[float, float, float]] = []
        if table.kind == "ROUND_TABLE":
            r = (x1 - x0) / 2.0
            count = min(most, max(2, int(2.0 * math.pi * (r + 0.2) / wide)))
            for i in range(count):
                a = 2.0 * math.pi * i / count - math.pi / 2.0
                out = r - tuck - b0
                spots.append((out * math.cos(a), out * math.sin(a), math.degrees(a) - 90.0))
        else:
            count = max(1, int((x1 - x0 - 0.08) / wide))
            for i in range(count):
                x = (i - (count - 1) / 2.0) * (x1 - x0 - 0.1) / count
                spots += [(x, y0 + tuck + b0, 180.0), (x, y1 - tuck - b0, 0.0)]
            if ends and y1 - y0 > 0.78:
                spots += [(x0 + tuck + b0, 0.0, 90.0), (x1 - tuck - b0, 0.0, -90.0)]
        made = []
        for x, y, turn in spots[:most]:
            wx, wy = table.world(x, y)
            turn += table.turn + self.chance.uniform(-5.0, 5.0)
            rect = _covered(piece, wx, wy, turn)
            others = [one for one in self._solid if one[0] != table.rect]
            if any(_meet(rect, other) and low < piece.bounds[5] for other, low,
                   _ in others) or any(_meet(rect, door) for door in self._doors):
                continue
            if max(abs(rect[0]), abs(rect[2])) > self.width / 2.0 or max(abs(rect[1]), abs(rect[3])) > self.depth / 2.0:
                continue
            made.append(self.put(kind, piece, wx, wy, turn, access=False))
        return made

    def on(self, target: Placed | None, *kinds: str, at: Sequence[tuple[float, float]] = (), top: int | None = None,
           turn: float | None = None) -> list[Placed]:
        """Put small things on a piece's top, each where there is room for it; ``at`` are places as shares of the top."""
        made: list[Placed] = []
        if target is None or not target.piece.tops:
            return made
        tops: Sequence[Top] = target.piece.tops if top is None else target.piece.tops[top:top + 1]
        for i, kind in enumerate(kinds):
            piece = self.make(kind)
            b = piece.bounds
            for attempt in range(14):
                one = tops[self.chance.randrange(len(tops))]
                about = 12.0 if kind in _FACING else 180.0
                facing = turn if turn is not None else self.chance.uniform(-about, about)
                a0, b0, a1, b1 = _covered(piece, 0.0, 0.0, facing)
                if b[5] > one.room or a1 - a0 > one.x1 - one.x0 or b1 - b0 > one.y1 - one.y0:
                    continue
                low, high = (one.x0 - a0, one.y0 - b0), (one.x1 - a1, one.y1 - b1)
                if i < len(at) and attempt == 0:
                    share = at[i]
                else:
                    share = self.chance.random(), self.chance.random() ** 0.6
                x, y = low[0] + (high[0] - low[0]) * share[0], low[1] + (high[1] - low[1]) * share[1]
                made_one = Placed(kind, piece, *target.world(x, y), target.z + one.z, target.turn + facing, target)
                rect = made_one.rect
                if any(_meet(rect, other.rect) for other in self.placed if other.on is target):
                    continue
                self.placed.append(made_one)
                made.append(made_one)
                break
        return made

    def rug(self, x: float, y: float, turn: float, w: float, d: float) -> Placed | None:
        """A rug there, no larger than the floor and clear of the doors."""
        if round(turn / 90.0) % 2:
            wide, deep = d, w
        else:
            wide, deep = w, d
        rect = [x - wide / 2.0, y - deep / 2.0, x + wide / 2.0, y + deep / 2.0]
        edge = (self.width / 2.0 - 0.12, self.depth / 2.0 - 0.12)
        rect = [max(rect[0], -edge[0]), max(rect[1], -edge[1]), min(rect[2], edge[0]), min(rect[3], edge[1])]
        for door in self._swings:
            if _meet((rect[0], rect[1], rect[2], rect[3]), door):  # drawn back from it, the shortest way
                ways = [(door[2] - rect[0], 0, door[2]), (door[3] - rect[1], 1, door[3]),
                        (rect[2] - door[0], 2, door[0]), (rect[3] - door[1], 3, door[1])]
                _, side, to = min(ways)
                rect[side] = to
        wide, deep = rect[2] - rect[0], rect[3] - rect[1]
        if min(wide, deep) < 0.5:
            return None
        if round(turn / 90.0) % 2:
            wide, deep = deep, wide
        piece = self.make("RUG", w=round(wide, 3), d=round(deep, 3))
        return self.put("RUG", piece, (rect[0] + rect[2]) / 2.0, (rect[1] + rect[3]) / 2.0, 90.0 * round(turn / 90.0),
                        solid=False)

    def lamp(self, kind: str, x: float, y: float, *, foot: float = 2.1, power: float = 40.0,
             **sizes: object) -> Placed | None:
        """Hang a lamp from the ceiling, its foot ``foot`` above the floor or as near as the ceiling lets it be."""
        drop = max(self.height - foot, 0.35 if kind == "HANGING_LAMP" else 0.55)
        piece = self.make(kind, drop=round(drop, 3), power=power, **sizes)
        rect = _covered(piece, x, y, 0.0)
        if not self.free(rect, self.height + piece.bounds[2], self.height, doors=False, access=False):
            return None
        return self.put(kind, piece, x, y, 0.0, self.height)

    def gaps(self, wall: str, low: float, high: float, deep: float) -> list[tuple[float, float]]:
        """The free stretches of a wall for something ``deep`` standing from ``low`` to ``high``."""
        step = 0.05
        reach = self.length(wall) / 2.0
        found: list[tuple[float, float]] = []
        start: float | None = None
        count = int(2.0 * reach / step)
        for i in range(count + 1):
            a = -reach + i * step
            good = i < count and not self._across(wall, a, a + step, low, high) and self.free(
                self._before(wall, a + step / 2.0, step, deep), low, high)
            if good and start is None:
                start = a
            elif not good and start is not None:
                found.append((start, a))
                start = None
        return found


#: Things that look one way, so stand with their front to the front.
_FACING = frozenset({"TELEVISION", "COMPUTER", "BOOKS", "PAPERS", "OPEN_BOOK", "BREAD_BOARD", "TOWELS", "PLACE_SETTING",
                     "TABLE_LAMP", "KETTLE", "POT", "SOAP"})
