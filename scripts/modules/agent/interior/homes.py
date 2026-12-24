# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
Where the rooms of a home are: a hall through its middle from the front door, bedrooms and a bathroom
along one side of it, and along the other the rooms everybody uses. So nobody walks through a bedroom to
reach another room, and every room but the hall has a window.
"""

from __future__ import annotations

__all__ = ("layout", "openings", "window_size")

import itertools
import random
from collections.abc import Sequence

from .plan import Opening
from .rooms import ROOMS
from .shell import Cell

#: How wide each kind wants to be next to the others, and the least it can be in metres.
_SHARE = {"LIVING_ROOM": (1.6, 3.0), "KITCHEN": (1.15, 2.4), "DINING_ROOM": (1.15, 2.6), "STUDY": (0.85, 2.2),
          "BEDROOM": (1.0, 2.4),
          "BATHROOM": (0.72, 1.7)}
#: The hall's width, a doorway's width and height, in metres.
_HALL = 1.35
DOOR = (0.86, 2.05)
#: The thickness of the walls round a home and of those inside it.
OUTER, INNER = 0.3, 0.12


def window_size(style: str, kind: str, length: float, height: float) -> tuple[float, float, float]:
    """How wide a room's windows are, and from where to where they reach, on a wall ``length`` long."""
    wide, low, high = {"MODERN": (1.7, 0.75, 2.2), "CLASSIC": (1.1, 0.55, 2.3), "RUSTIC": (0.85, 0.95, 1.95),
                       "INDUSTRIAL": (2.1, 0.7, 2.35)}[style]
    if ROOMS[kind].sill is not None:
        low = max(low, ROOMS[kind].sill or 0.0)
    if kind == "BATHROOM":
        wide = 0.7
    elif kind == "KITCHEN":
        wide = min(wide, 1.3)
    if height > 2.9:
        high += min(0.35 * (height - 2.7), 0.8)
    high = min(high, height - 0.22)
    return min(wide, max(0.45, 0.62 * length - 0.3)), min(low, high - 0.4), high


def openings(kind: str, style: str, width: float, depth: float, height: float, windows: int,
             door: float | None = None) -> list[Opening]:
    """A single room's door, in its front wall, and its windows, shared out among the walls it likes them in."""
    found: list[Opening] = []
    wide = min(DOOR[0] if width * depth < 30.0 else 1.0, width - 0.5)
    share = ROOMS[kind].door if door is None else door
    found.append(Opening("S", share * (width / 2.0 - wide / 2.0 - 0.18), wide, 0.0, min(DOOR[1], height - 0.12)))
    order = [*ROOMS[kind].windows, *(wall for wall in "NEWS" if wall not in ROOMS[kind].windows)]
    counts = dict.fromkeys(order, 0)
    most: dict[str, int] = {}
    for wall in order:
        length = width if wall in "NS" else depth
        size = window_size(style, kind, length, height)[0]
        most[wall] = max(0, int((length - 0.5) / (size + 0.75)))
        if wall == "S":
            most[wall] = max(0, int((length - wide - 1.0) / (size + 0.75)))
    left = windows
    while left > 0:
        open_ = [wall for wall in order if counts[wall] < most[wall]]
        if not open_:
            break
        # The liked walls fill up one after another, each to half before the next is begun.
        wall = min(open_, key=lambda one: (counts[one] >= max(1, most[one] // 2), order.index(one)))
        counts[wall] += 1
        left -= 1
    for wall, count in counts.items():
        length = width if wall in "NS" else depth
        size, low, high = window_size(style, kind, length, height)
        spots = ([((i + 0.5) / count - 0.5) * length for i in range(count)] if wall != "S"
                 else _beside(found[0], length, size, count))
        found += [Opening(wall, at, size, low, high, "WINDOW") for at in spots]
    return found


def _beside(door: Opening, length: float, size: float, count: int) -> list[float]:
    """Places for windows in the wall the door is in."""
    spots: list[float] = []
    free = [(-length / 2.0 + 0.25, door.at - door.width / 2.0 - 0.3),
            (door.at + door.width / 2.0 + 0.3, length / 2.0 - 0.25)]
    room = [max(0, int((b - a + 0.5) / (size + 0.5))) for a, b in free]
    for _ in range(count):
        side = 0 if room[0] >= room[1] else 1
        if room[side] < 1:
            break
        room[side] -= 1
        spots.append(float(side))
    made: list[float] = []
    for side, (a, b) in enumerate(free):
        n = spots.count(float(side))
        made += [a + (i + 0.5) / n * (b - a) for i in range(n)]
    return made


def _strip(kinds: Sequence[str], length: float) -> list[float]:
    """How wide each room of a row is."""
    free = length - INNER * (len(kinds) - 1)
    least = sum(_SHARE[kind][1] for kind in kinds)
    if least > free + 1e-6:
        raise ValueError(f"width: {', '.join(ROOMS[kind].label.lower() for kind in kinds)} side by side need "
                         f"{least + INNER * (len(kinds) - 1) + 2.0 * OUTER:.1f} m; make it wider or ask for fewer rooms")
    shares = [_SHARE[kind][0] * (1.3 if kind == "BEDROOM" and i == kinds.index("BEDROOM") else 1.0) for i,
              kind in enumerate(kinds)]
    widths = [0.0] * len(kinds)
    held: set[int] = set()
    while True:  # those that would be too narrow get their least, and the others share the rest
        rest = free - sum(_SHARE[kinds[i]][1] for i in held)
        total = sum(share for i, share in enumerate(shares) if i not in held)
        for i, kind in enumerate(kinds):
            widths[i] = _SHARE[kind][1] if i in held else rest * shares[i] / total
        short = {i for i, kind in enumerate(kinds) if i not in held and widths[i] < _SHARE[kind][1] - 1e-9}
        if not short:
            return widths
        held |= short


def layout(width: float, depth: float, height: float, bedrooms: int, style: str, *, dining: bool, study: bool,
           seed: int) -> list[Cell]:
    """
    The rooms of a home ``width`` by ``depth`` outside, the hall first.

    :raises ValueError: When they do not fit.
    """
    chance = random.Random(f"home/{seed}")
    free = depth - 2.0 * OUTER - 2.0 * INNER - _HALL
    if free < 4.7:
        raise ValueError(f"depth: a home needs at least {4.7 + 2.0 * OUTER + 2.0 * INNER + _HALL:.1f} m, "
                         f"not {depth:g} m")
    back_deep = min(max(0.47 * free, 2.3), 4.8)
    front_deep = free - back_deep
    private = ["BEDROOM"] * bedrooms
    private.insert(1 if bedrooms > 1 else chance.randrange(2), "BATHROOM")
    if bedrooms > 3:
        private.insert(4, "BATHROOM")
    public = ["LIVING_ROOM", *(["DINING_ROOM"] if dining else []), "KITCHEN", *(["STUDY"] if study else [])]
    if chance.random() < 0.5:
        private.reverse()
    if chance.random() < 0.5:
        public.reverse()
    inside = width - 2.0 * OUTER
    left = -inside / 2.0
    top = depth / 2.0 - OUTER
    hall = Cell("HALL", 0.0, top - back_deep - INNER - _HALL / 2.0, inside, _HALL)
    side = chance.choice(("W", "E"))
    hall.openings.append(Opening(side, 0.0, 0.95, 0.0, min(2.1, height - 0.12)))
    cells = [hall]
    for kinds, deep, y, inner, outer in ((private, back_deep, top - back_deep / 2.0, "S", "N"),
                                         (public, front_deep, -depth / 2.0 + OUTER + front_deep / 2.0, "N", "S")):
        x = left
        row: list[Cell] = []
        for i, (kind, wide) in enumerate(zip(kinds, _strip(kinds, inside), strict=True)):
            cell = Cell(kind, x + wide / 2.0, y, wide, deep, wet=ROOMS[kind].wet)
            x += wide + INNER
            # Its door by the end nearer the middle of the home, where the hall is easiest reached.
            at = (wide / 2.0 - DOOR[0] / 2.0 - 0.2) * (1.0 if cell.x < 0.0 else -1.0)
            cell.openings.append(Opening(inner, at, DOOR[0], 0.0, DOOR[1], deep=INNER / 2.0))
            hall.openings.append(Opening("N" if inner == "S" else "S", cell.x + at - hall.x, DOOR[0], 0.0, DOOR[1],
                                         inward=False, deep=INNER / 2.0))
            walls = [outer, *(["W"] if i == 0 else []), *(["E"] if i == len(kinds) - 1 else [])]
            for j, wall in enumerate(walls):
                length = wide if wall in "NS" else deep
                size, low, high = window_size(style, kind, length, height)
                if j == 0:
                    count = max(1, int((length - 0.6) / (size + 1.5)))
                else:
                    count = int(kind not in ("BATHROOM", "KITCHEN") and length > 3.0)
                cell.openings += [Opening(wall, ((n + 0.5) / count - 0.5) * length, size, low, high, "WINDOW")
                                  for n in range(count)]
            row.append(cell)
        for a, b in itertools.pairwise(row):  # the rooms everybody uses open into each other
            pair = {a.kind, b.kind}
            if "LIVING_ROOM" in pair and deep > 2.8 and not pair & {"STUDY", "BEDROOM"}:
                at = (-1.0 if inner == "N" else 1.0) * max(0.0, deep / 2.0 - 1.35)
                a.openings.append(Opening("E", at, 1.4, 0.0, 2.15, "ARCH", deep=INNER / 2.0))
                b.openings.append(Opening("W", at, 1.4, 0.0, 2.15, "ARCH", deep=INNER / 2.0))
        cells += row
    return cells
