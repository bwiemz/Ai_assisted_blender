# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# The stubs give foreach_get/foreach_set an ndarray of unknown dtype:
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
A head made for anime: large eye openings, a small mouth, a point of a nose, a pointed chin and simple ears.

:func:`head` lays an all-quad mesh over a shape given by a few numbers (``agent.hero._skull``). Each eye and the mouth lie
in rings of quads, as face shapes need them. It carries the head template's landmarks and vertex groups
(``agent.retopo.templates``), so that face shapes, expressions, eyes and lip sync work on it as on any template head.

``agent.hero.base_character(style="ANIME")`` puts it on the hero's body.
"""

from __future__ import annotations

__all__ = ("HEIGHT", "head")

import itertools
import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import cast

import bpy
import numpy as np
import numpy.typing as npt

from .._numbers import number, shown
from .._seams import Unwrapper
from ..parts import assign
from ..retopo.templates import TEMPLATE_ID, VERTEX_GROUPS
from ._skull import HEIGHT, Skull, curve

Floats = npt.NDArray[np.float64]
Ints = npt.NDArray[np.int64]

#: Columns round the head, the first at the front. They stand closer on the face than behind it.
COLUMNS = 48
_HALF = COLUMNS // 2
_EYE_COLUMNS, _EYE_ROWS = (1, 9), (14, 20)
_MOUTH_COLUMNS, _MOUTH_ROWS = (-3, 3), (8, 11)
_EAR_COLUMNS, _EAR_ROWS = (13, 17), (13, 19)
#: The rows' heights at the front, from the jaw's edge up (row 6 on).
_FRONT = (0.0015, 0.0095, 0.0185, 0.0245, 0.0305, 0.0365, 0.0460, 0.0535, 0.0610, 0.0707, 0.0803, 0.0900, 0.0997,
          0.1093, 0.1190, 0.1330, 0.1480, 0.1630, 0.1780)
_JAW_ROW, _LID_ROW, _ROWS = 6, 14, 25
_LID = 0.0032  # how thick the lids are, metres
#: Degrees from the front, and the height of the jaw's edge there.
_JAW = ((0.0, 0.0015), (11.5, 0.0035), (20.0, 0.0070), (32.0, 0.0140), (50.0, 0.0250), (70.0, 0.0380), (85.0, 0.0440),
        (110.0, 0.0470), (180.0, 0.0480))


def _turn(k: float) -> float:
    """Which way column ``k`` faces, radians from the front, for 0 to half of them."""
    degrees = curve([k], (0.0, 1.0, 9.0, float(_HALF)), (0.0, 5.6, 51.0, 180.0))[0]
    return math.radians(float(degrees))


@dataclass
class Cage:
    co: list[Sequence[float]] = field(default_factory=list)
    faces: list[tuple[int, ...]] = field(default_factory=list)
    kinds: list[str] = field(default_factory=list)
    fixed: set[int] = field(default_factory=set)
    grid: dict[tuple[int, int], int] = field(default_factory=dict)
    rings: dict[str, list[list[int]]] = field(default_factory=dict)
    cap: dict[tuple[int, int], int] = field(default_factory=dict)
    shells: dict[str, list[int]] = field(default_factory=dict)  # the inside of each ear
    middle_of_eyes: float = 0.0

    def add(self, point: Sequence[float] | Floats) -> int:
        self.co.append([float(v) for v in point])
        return len(self.co) - 1


def _heights() -> Floats:
    """The height of each row at each column from the front to the back."""
    turns = np.array([_turn(k) for k in range(_HALF + 1)])
    degrees = np.degrees(turns)
    jaw = curve(degrees, [a for a, _ in _JAW], [z for _, z in _JAW])
    lid = curve(degrees, (0.0, 25.0, 85.0, 180.0), (_FRONT[8], _FRONT[8] + 0.0010, 0.0740, 0.0820))
    top = _FRONT[-1]
    out = np.empty((_ROWS, _HALF + 1))
    neck = curve(degrees, (0.0, 30.0, 70.0, 180.0), (0.0060, 0.0140, 0.0240, 0.0200))
    out[0] = curve(degrees, (0.0, 90.0, 180.0), (-0.0300, -0.0110, 0.0060))
    out[3] = jaw - neck
    for row in (1, 2):
        out[row] = out[0] + (out[3] - out[0]) * row / 3.0
    for row in (4, 5):
        out[row] = out[3] + (jaw - out[3]) * (row - 3) / 3.0
    for row in range(_JAW_ROW, _ROWS):
        z = _FRONT[row - _JAW_ROW]
        if row <= _LID_ROW:
            share = (z - _FRONT[0]) / (_FRONT[8] - _FRONT[0])
            out[row] = jaw + (lid - jaw) * share
        else:
            share = (z - _FRONT[8]) / (top - _FRONT[8])
            out[row] = lid + (top - lid) * share
    return out


def eye_line(skull: Skull, count: int = 64) -> Floats:
    """The left eye's opening seen from the front (x, z), from its inner corner over the top and back underneath."""
    x, z, wide, tall = skull.eyes
    turn = np.linspace(math.pi, -math.pi, count, endpoint=False)
    c, s = np.cos(turn), np.sin(turn)
    out_x = x + wide * np.sign(c) * np.abs(c) ** 0.86
    over, under = 1.06 * tall, 0.94 * tall
    out_z = z + np.where(s >= 0.0, over * np.abs(s) ** 0.80, -under * np.abs(s) ** 0.92)
    # The outer half of the upper lid falls more steeply, and the corners tilt up outward.
    out_z = out_z + 0.10 * tall * c - 0.05 * tall * np.maximum(s, 0.0) * c
    return np.stack((out_x, out_z), axis=1)


def _on_line(line: Floats, angle: float, middle: tuple[float, float], half: tuple[float, float]) -> tuple[float, float]:
    """The point of a closed line that lies at ``angle`` from the middle, in units of its half width and height."""
    q = (line - np.array(middle)) / np.array(half)
    turns = np.unwrap(np.arctan2(q[:, 1], q[:, 0]))
    order = np.argsort(turns)
    at = np.array([angle])
    x = np.asarray(np.interp(at, turns[order], line[order, 0], period=2.0 * math.pi), dtype=np.float64)
    z = np.asarray(np.interp(at, turns[order], line[order, 1], period=2.0 * math.pi), dtype=np.float64)
    return x.item(), z.item()


def _block(columns: tuple[int, int], rows: tuple[int, int]) -> list[tuple[int, int]]:
    """The grid's points round a block of it, against the clock seen from outside, from its lower first corner."""
    (k0, k1), (r0, r1) = columns, rows
    return [*[(r0, k) for k in range(k0, k1)], *[(r, k1) for r in range(r0, r1)],
            *[(r1, k) for k in range(k1, k0, -1)], *[(r, k0) for r in range(r1, r0, -1)]]


def _inside(columns: tuple[int, int], rows: tuple[int, int], row: int, k: int) -> bool:
    return rows[0] < row < rows[1] and columns[0] < k < columns[1]


def _covers(columns: tuple[int, int], rows: tuple[int, int], row: int, k: int) -> bool:
    return rows[0] <= row < rows[1] and columns[0] <= k < columns[1]


def _mirrored(columns: tuple[int, int]) -> tuple[int, int]:
    return -columns[1], -columns[0]


def cage(skull: Skull) -> Cage:
    """The head's mesh: every face a quad, the right side the left's mirror image to the last bit."""
    made = Cage()
    heights = _heights()
    blocks = {"eye_L": (_EYE_COLUMNS, _EYE_ROWS), "eye_R": (_mirrored(_EYE_COLUMNS), _EYE_ROWS),
              "mouth": (_MOUTH_COLUMNS, _MOUTH_ROWS), "ear_L": (_EAR_COLUMNS, _EAR_ROWS),
              "ear_R": (_mirrored(_EAR_COLUMNS), _EAR_ROWS)}
    turns = np.array([_turn(k) for k in range(_HALF + 1)])
    # Rays level from all round to the head's axis, which follows the neck below the jaw.
    axis = curve(heights.ravel(), (-0.09, -0.02, 0.02, 0.05), (0.040, 0.031, 0.010, 0.006)).reshape(heights.shape)
    way = np.stack((np.sin(turns), -np.cos(turns), 0.0 * turns), axis=1)
    middle = np.stack((0.0 * axis, axis, heights), axis=2)
    points = skull.met((middle + 0.2 * way).reshape(-1, 3), np.tile(-way, (_ROWS, 1)), 0.2).reshape(_ROWS, _HALF + 1, 3)
    for row in (4, 5):
        share = (row - 3) / 3.0
        points[row] = skull.settled(points[3] + (points[6] - points[3]) * share)
    points[:, (0, _HALF), 0] = 0.0
    signed = [k if k <= _HALF else k - COLUMNS for k in range(COLUMNS)]
    for row in range(_ROWS):
        for k in signed:
            if any(_inside(*block, row, k) for block in blocks.values()):
                continue
            x, y, z = points[row, abs(k)]
            made.grid[row, k] = made.add((-x if k < 0 else x, y, z))
    grid = made.grid
    grid.update({(row, -_HALF): grid[row, _HALF] for row in range(_ROWS)})
    made.fixed.update(grid[0, k] for k in signed)
    for row in range(_ROWS - 1):
        for k in range(-_HALF, _HALF):
            if not any(_covers(*block, row, k) for block in blocks.values()):
                made.faces.append((grid[row, k], grid[row, k + 1], grid[row + 1, k + 1], grid[row + 1, k]))
                made.kinds.append("face" if _JAW_ROW <= row < 22 and -11 <= k < 11 else "side")
    _openings(made, skull)
    _ears(made, skull)
    _cap(made, skull)
    _relaxed(made, skull)
    return made


def _ring_faces(made: Cage, loops: list[list[int]], kind: str, flipped: bool) -> None:
    for outer, inner in itertools.pairwise(loops):
        count = len(outer)
        for m in range(count):
            n = (m + 1) % count
            face = (outer[m], outer[n], inner[n], inner[m])
            made.faces.append(face[::-1] if flipped else face)
            made.kinds.append(kind)


def _in_front(skull: Skull, flat: Floats) -> Floats:
    """Points given from the front (x, z), on the skin."""
    start = np.stack((flat[:, 0], np.full(len(flat), -0.14), flat[:, 1]), axis=1)
    return skull.met(start, np.tile((0.0, 1.0, 0.0), (len(flat), 1)), 0.16)


def _openings(made: Cage, skull: Skull) -> None:
    """The eyes and the mouth: rings from the block's edge in to the hole."""
    x, z, wide, tall = skull.eyes
    made.middle_of_eyes = z
    round_eye = _block(_EYE_COLUMNS, _EYE_ROWS)
    line = eye_line(skull)
    outer = np.array([made.co[made.grid[at]] for at in round_eye])
    flat = outer[:, (0, 2)]
    centre = 0.5 * (flat.min(0) + flat.max(0))
    half = 0.5 * np.ptp(flat, axis=0)
    hole = np.array([_on_line(line, math.atan2((b - centre[1]) / half[1], (a - centre[0]) / half[0]), (x, z), (wide, tall))
                     for a, b in flat.tolist()])
    loops: dict[str, list[list[int]]] = {side: [[made.grid[row, sign * k] for row, k in round_eye]]
                                         for side, sign in (("eye_L", 1), ("eye_R", -1))}
    ring = outer
    for share in (0.34, 0.64, 0.86, 1.0):
        ring = _in_front(skull, flat + (hole - flat) * share)
        for side, sign in (("eye_L", 1.0), ("eye_R", -1.0)):
            loops[side].append([made.add((sign * a, b, c)) for a, b, c in ring.tolist()])
    # The lids are thick: their edges go straight back, so that a closing lid passes in front of the eye.
    ring = ring + (0.0, _LID, 0.0)
    for side, sign in (("eye_L", 1.0), ("eye_R", -1.0)):
        made.fixed.update(loops[side][-1])
        loops[side].append([made.add((sign * a, b, c)) for a, b, c in ring.tolist()])
    round_mouth = _block(_MOUTH_COLUMNS, _MOUTH_ROWS)
    outer = np.array([made.co[made.grid[at]] for at in round_mouth])
    flat = outer[:, (0, 2)]
    middle = 0.0285
    half = np.array((np.abs(flat[:, 0]).max(), 0.5 * np.ptp(flat[:, 1])))
    angle = np.arctan2((flat[:, 1] - flat[:, 1].mean()) / half[1], flat[:, 0] / half[0])
    lips = np.stack((0.0115 * np.cos(angle), middle + 0.0006 * np.sin(angle)), axis=1)
    loops["mouth"] = [[made.grid[at] for at in round_mouth]]
    for share in (0.36, 0.68, 0.88, 1.0):
        ring = _in_front(skull, flat + (lips - flat) * share)
        ring[np.abs(ring[:, 0]) < 1e-9, 0] = 0.0
        loops["mouth"].append([made.add(point) for point in ring.tolist()])
    for name, found in loops.items():
        _ring_faces(made, found, "face", name.endswith("_R"))
        made.rings[name] = found
        made.fixed.update(found[-1])


def _ears(made: Cage, skull: Skull) -> None:
    """The ears: rings out of the head, over a rim and into the shell, which the block's own grid closes."""
    around = _block(_EAR_COLUMNS, _EAR_ROWS)
    outer = np.array([made.co[made.grid[at]] for at in around])
    centre = np.array((0.0, 0.012, 0.0890))
    q = (outer - centre)[:, 1:] / np.array((0.5 * np.ptp(outer[:, 1]), 0.5 * np.ptp(outer[:, 2])))
    turn = np.arctan2(q[:, 1], q[:, 0])
    back, up = np.cos(turn), np.sin(turn)

    def loop(deep: float, high: float, lean: float, out: float, spread: float, drop: float = 0.0) -> Floats:
        """An oval of the ear: half its depth and height, how far it leans back, and how far its front and back stand out."""
        b, u = deep * back * (1.0 + 0.16 * up), high * up
        y, z = centre[1] + b + lean * u, centre[2] + u + drop
        start = np.stack((np.full(len(y), 0.16), y, z), axis=1)
        skin = skull.met(start, np.tile((-1.0, 0.0, 0.0), (len(y), 1)), 0.16)
        skin[:, 0] += out + spread * (0.5 + 0.5 * back) ** 1.2
        return skin

    rings = [loop(0.0085, 0.0175, 0.16, 0.0006, 0.0010), loop(0.0095, 0.0195, 0.18, 0.0020, 0.0065),
             loop(0.0135, 0.0245, 0.22, 0.0030, 0.0125, 0.0015), loop(0.0120, 0.0225, 0.22, 0.0040, 0.0130, 0.0015),
             loop(0.0088, 0.0170, 0.20, 0.0022, 0.0085, 0.0010)]
    (k0, k1), (r0, r1) = _EAR_COLUMNS, _EAR_ROWS
    for name, sign in (("ear_L", 1), ("ear_R", -1)):
        loops = [[made.grid[row, sign * k] for row, k in around]]
        for ring in rings:
            loops.append([made.add((sign * x, y, z)) for x, y, z in ring.tolist()])
            made.fixed.update(loops[-1])
        _ring_faces(made, loops, "side", sign < 0)
        # The shell's floor: the block's grid again, evened out between its last ring.
        floor = {at: index for at, index in zip(around, loops[-1], strict=True)}
        edge = {at: np.array(made.co[index]) for at, index in floor.items()}
        for row in range(r0 + 1, r1):
            for k in range(k0 + 1, k1):
                s, t = (k - k0) / (k1 - k0), (row - r0) / (r1 - r0)
                a = (1 - s) * edge[row, k0] + s * edge[row, k1]
                b = (1 - t) * edge[r0, k] + t * edge[r1, k]
                c = ((1 - s) * (1 - t) * edge[r0, k0] + s * (1 - t) * edge[r0, k1] + (1 - s) * t * edge[r1, k0]
                     + s * t * edge[r1, k1])
                point = a + b - c
                point[0] -= sign * 0.0035 * math.sin(math.pi * s) * math.sin(math.pi * t)
                floor[row, k] = made.add(point)
                made.fixed.add(floor[row, k])
        for row in range(r0, r1):
            for k in range(k0, k1):
                face = (floor[row, k], floor[row, k + 1], floor[row + 1, k + 1], floor[row + 1, k])
                made.faces.append(face if sign > 0 else face[::-1])
                made.kinds.append("side")
        made.rings[name] = loops
        made.shells[name[-1]] = [index for at, index in floor.items() if _inside(_EAR_COLUMNS, _EAR_ROWS, *at)]


def _square(k: int) -> tuple[int, int]:
    """Column ``k`` on the edge of the square grid that closes the crown, its middle at 0, 0."""
    side = COLUMNS // 4
    half = side // 2
    k %= COLUMNS
    if k < half:
        return k, -half
    if k < half + side:
        return half, k - half - half
    if k < half + 2 * side:
        return half - (k - half - side), half
    if k < half + 3 * side:
        return -half, half - (k - half - 2 * side)
    return -half + (k - half - 3 * side), -half


def _cap(made: Cage, skull: Skull) -> None:
    """The crown: a square grid within the top row."""
    half = COLUMNS // 8
    cap = made.cap
    for k in range(-_HALF, _HALF):
        cap[_square(k)] = made.grid[_ROWS - 1, k]
    edge = {at: np.array(made.co[index]) for at, index in cap.items()}
    base = np.array((0.0, 0.010, 0.120))
    inner = [(a, b) for a in range(-half + 1, half) for b in range(-half + 1, half)]
    ways: list[Floats] = []
    for a, b in inner:
        s, t = (a + half) / (2 * half), (b + half) / (2 * half)
        point = ((1 - s) * edge[-half, b] + s * edge[half, b] + (1 - t) * edge[a, -half] + t * edge[a, half]
                 - (1 - s) * (1 - t) * edge[-half, -half] - s * (1 - t) * edge[half, -half]
                 - (1 - s) * t * edge[-half, half] - s * t * edge[half, half])
        lift = (1.0 - (a / half) ** 2) * (1.0 - (b / half) ** 2)
        point = point - base + np.array((0.0, 0.0, 0.06 * lift))
        ways.append(point / np.linalg.norm(point))
    way: Floats = np.array(ways, dtype=np.float64)
    for at, point in zip(inner, skull.met(base + 0.2 * way, -way, 0.2).tolist(), strict=True):
        cap[at] = made.add((0.0 if at[0] == 0 else point[0], *point[1:]))
    for a in range(-half, half):
        for b in range(-half, half):
            made.faces.append((cap[a, b], cap[a + 1, b], cap[a + 1, b + 1], cap[a, b + 1]))
            made.kinds.append("cap")


def twins(made: Cage) -> Ints:
    """Each vertex's mirror image: the nearest to where that would be."""
    co = np.array(made.co)
    out = np.empty(len(co), dtype=np.int64)
    for start in range(0, len(co), 512):
        wanted = co[start:start + 512] * (-1.0, 1.0, 1.0)
        away = ((wanted[:, None, :] - co[None, :, :]) ** 2).sum(axis=2)
        out[start:start + 512] = away.argmin(axis=1)
        worst = math.sqrt(float(away.min(axis=1).max()))
        if worst > 1e-5:
            raise RuntimeError(f"the head's two sides differ by {worst} m")
    return out


def _relaxed(made: Cage, skull: Skull, rounds: int = 60) -> None:
    """Even the quads out: each vertex goes towards the middle of those it is joined to, on the skin."""
    co = np.array(made.co)
    twin = twins(made)
    pairs = {(min(a, b), max(a, b)) for face in made.faces for a, b in zip(face, (*face[1:], face[0]), strict=True)}
    edges = np.array(sorted(pairs), dtype=np.int64)
    both = np.concatenate((edges, edges[:, ::-1]))
    count = np.bincount(both[:, 0], minlength=len(co)).astype(np.float64)
    free = np.ones(len(co), dtype=np.bool_)
    free[list(made.fixed)] = False
    middle = np.abs(co[:, 0]) < 1e-12
    for _ in range(rounds):
        sums: list[Floats] = [np.bincount(both[:, 0], weights=co[both[:, 1], axis], minlength=len(co)) for axis in range(3)]
        mean = np.stack(sums, axis=1) / count[:, None]
        moved = skull.settled(co[free] + 0.5 * (mean[free] - co[free]), 2)
        co[free] = moved
        co[middle, 0] = 0.0
        co = 0.5 * (co + co[twin] * (-1.0, 1.0, 1.0))
    made.co = co.tolist()


def _groups(made: Cage) -> dict[str, dict[int, float]]:
    """The template's vertex groups: name -> vertex -> weight."""
    found: dict[str, dict[int, float]] = {name: {} for name in VERTEX_GROUPS}
    co, grid = made.co, made.grid

    def paint(name: str, verts: Iterable[int], weight: float) -> None:
        group = found[name]
        for v in verts:
            group[v] = max(group.get(v, 0.0), weight)

    def cells(rows: range, columns: range) -> list[int]:
        return [grid[row, k] for row in rows for k in columns if (row, k) in grid]

    for side, sign in (("L", 1), ("R", -1)):
        middle = made.middle_of_eyes
        for level, loop in enumerate(made.rings[f"eye_{side}"]):
            paint(f"eye_ring_{side}", loop, 0.5 if level == 0 else 1.0)
            for v in loop if level else ():
                paint(f"{'lid_upper' if co[v][2] > middle else 'lid_lower'}_{side}", [v], 1.0 if level > 1 else 0.5)

        def across(low: int, high: int, sign: int = sign) -> range:
            return range(low, high) if sign > 0 else range(1 - high, 1 - low)

        paint(f"nasolabial_{side}", cells(range(8, 14), across(2, 5)), 1.0)
        paint(f"brow_{side}", cells(range(21, 23), across(1, 10)), 1.0)
        paint(f"brow_{side}", cells(range(20, 21), across(1, 10)), 0.5)
        paint(f"cheek_{side}", cells(range(9, 14), across(5, 12)), 1.0)
        paint(f"ear_{side}", [v for loop in made.rings[f"ear_{side}"] for v in loop], 1.0)
        paint(f"ear_{side}", made.shells[side], 1.0)
    lips = made.rings["mouth"]
    parting = float(np.mean([co[v][2] for v in lips[-1]]))
    for level, loop in enumerate(lips):
        paint("mouth_ring", loop, 0.5 if level == 0 else 1.0)
        for v in loop if level else ():
            above = co[v][2] - parting
            if abs(above) < 1e-9:
                paint("lip_upper", [v], 0.5)
                paint("lip_lower", [v], 0.5)
            else:
                paint("lip_upper" if above > 0.0 else "lip_lower", [v], 1.0)
            if above < 0.0:
                paint("jaw", [v], 1.0)
    paint("jaw", cells(range(5, 6), range(-13, 14)), 0.5)
    paint("jaw", cells(range(6, 9), range(-13, 14)), 1.0)
    paint("jaw", cells(range(9, 10), range(-13, 14)), 0.5)
    paint("nose", cells(range(11, 17), range(-1, 2)), 1.0)
    paint("nose", cells(range(12, 15), range(-2, 3)), 0.5)
    paint("neck_seam", cells(range(1), range(-_HALF, _HALF)), 1.0)
    paint("face", cells(range(_JAW_ROW, 23), range(-11, 12)), 1.0)
    for name in ("eye_L", "eye_R", "mouth"):
        paint("face", [v for loop in made.rings[name] for v in loop], 1.0)
    return found


def _landmarks(made: Cage, skull: Skull) -> dict[str, int]:
    """The template's landmarks: name -> vertex."""
    co, grid = made.co, made.grid
    at = np.array(co)
    inner, brow = skull.eyes[0], skull.eyes[1] + skull.eyes[3] * 1.06 + 0.019

    def nearest(point: Sequence[float], among: Iterable[int]) -> int:
        """The one of ``among`` nearest the skin at ``point``."""
        skin = skull.settled(np.array([point], dtype=np.float64))[0]
        return min(among, key=lambda v: float(((at[v] - skin) ** 2).sum()))

    middle_line = [index for (_, k), index in grid.items() if k == 0]
    found: dict[str, int] = {}
    for side, sign in (("L", 1), ("R", -1)):
        hole = made.rings[f"eye_{side}"][-2]  # the lids' front edge
        found[f"eye_inner_{side}"] = min(hole, key=lambda v: sign * co[v][0])
        found[f"eye_outer_{side}"] = max(hole, key=lambda v: sign * co[v][0])
        found[f"eye_top_{side}"] = max(hole, key=lambda v: (round(co[v][2], 9), -abs(co[v][0])))
        found[f"eye_bottom_{side}"] = min(hole, key=lambda v: (round(co[v][2], 9), abs(co[v][0])))
        half = [index for (_, k), index in grid.items() if 0 < sign * k < _HALF]
        found[f"brow_mid_{side}"] = nearest((sign * (inner + 0.003), -0.080, brow), half)
        rim = [v for loop in made.rings[f"ear_{side}"][1:] for v in loop]
        found[f"ear_top_{side}"] = max(rim, key=lambda v: co[v][2])
        found[f"jaw_angle_{side}"] = nearest((sign * 0.064, -0.016, 0.040), half)
    mouth = made.rings["mouth"][-1]
    found["mouth_corner_L"] = max(mouth, key=lambda v: co[v][0])
    found["mouth_corner_R"] = min(mouth, key=lambda v: co[v][0])
    middle = [v for v in mouth if co[v][0] == 0.0]
    found["lip_top"] = max(middle, key=lambda v: co[v][2])
    found["lip_bottom"] = min(middle, key=lambda v: co[v][2])
    found["nose_tip"] = min((grid[row, 0] for row in range(11, 18)), key=lambda v: co[v][1])
    found["chin"] = nearest((0.0, -0.0755, 0.0015), middle_line)
    found["forehead"] = grid[23, 0]
    found["crown"] = max(made.cap.values(), key=lambda v: (co[v][2], -abs(co[v][0])))
    found["neck_front"], found["neck_back"] = grid[1, 0], grid[1, _HALF]
    return found


def _part_names(made: Cage) -> list[str]:
    """Each face's part."""
    ears = {side: {v for loop in made.rings[f"ear_{side}"][1:] for v in loop} | set(made.shells[side]) for side in "LR"}
    neck = {index for (row, _), index in made.grid.items() if row <= _JAW_ROW - 2}
    names: list[str] = []
    for face, kind in zip(made.faces, made.kinds, strict=True):
        ear = next((side for side, verts in ears.items() if not verts.isdisjoint(face)), None)
        names.append(f"ear_{ear}" if ear else "neck" if neck.issuperset(face) else "face" if kind == "face" else "head")
    return names


def _seams(made: Cage, mesh: bpy.types.Mesh) -> npt.NDArray[np.bool_]:
    """Where the head is cut to lie flat: up the back and over the crown, round the neck, and round each ear."""
    cuts: list[list[int]] = []
    half = COLUMNS // 8
    cuts.append([*[made.grid[row, _HALF] for row in range(_ROWS)], *[made.cap[0, b] for b in range(half - 1, -half + 2, -1)]])
    cuts.append([made.grid[_JAW_ROW - 2, k] for k in [*range(-_HALF, _HALF), -_HALF]])
    for side in "LR":
        loop = made.rings[f"ear_{side}"][1]
        cuts.append([*loop, loop[0]])
    wanted = {(min(a, b), max(a, b)) for cut in cuts for a, b in itertools.pairwise(cut)}
    edges = np.zeros(len(mesh.edges) * 2, dtype=np.int64)
    mesh.edges.foreach_get("vertices", edges)
    return np.array([(min(a, b), max(a, b)) in wanted for a, b in edges.reshape(-1, 2).tolist()], dtype=np.bool_)


def head(*, name: str = "AnimeHead", jaw: float = 0.0, cheeks: float = 0.0, nose: float = 1.0, eye_width: float = 1.0,
         eye_height: float = 1.0, eye_spacing: float = 1.0) -> bpy.types.Object:
    """
    Make an anime head and neck, about 1,700 quads: facing -Y, its chin at z = 0 and its crown ``HEIGHT`` above, its two
    sides mirror images. The eyes, the mouth and the neck are open.

    It carries what ``agent.retopo.anime_head`` does (``agent_landmarks``, the vertex groups, a UV map without overlaps,
    and the parts ``face``, ``head``, ``neck``, ``ear_L`` and ``ear_R``), so face shapes, expressions, ``agent.eyes`` and
    lip sync work on it.

    :param name: The object's and the mesh's name.
    :param jaw: -1 for a round jaw to 1 for a lean one.
    :param cheeks: -1 for flat cheeks to 1 for full ones.
    :param nose: How far the nose stands out, 0 to 2.
    :param eye_width: The eyes' width, 0.7 to 1.15 times the usual.
    :param eye_height: The eyes' height, 0.5 to 1.2 times the usual.
    :param eye_spacing: How far apart the eyes are, 0.9 to 1.15 times the usual.
    :raises TypeError: For a value that is not a number, or a name that is not text.
    :raises ValueError: For a value out of its range.
    """
    if not isinstance(cast(object, name), str) or not name:  # MCP callers send any JSON type
        raise TypeError(f"name must be a non-empty string, not {shown(name)}")
    usual = Skull().eyes
    wide = usual[2] * number(eye_width, "eye_width", low=0.7, high=1.15)
    tall = usual[3] * number(eye_height, "eye_height", low=0.5, high=1.2)
    apart = usual[0] * number(eye_spacing, "eye_spacing", low=0.9, high=1.15)
    skull = Skull(jaw=number(jaw, "jaw", low=-1.0, high=1.0), cheeks=number(cheeks, "cheeks", low=-1.0, high=1.0),
                  nose=number(nose, "nose", low=0.0, high=2.0), eyes=(apart, usual[1], wide, tall))
    made = cage(skull)
    mesh = bpy.data.meshes.new(name)
    obj = bpy.data.objects.new(name, mesh)
    try:
        mesh.from_pydata(made.co, [], made.faces)
        if mesh.validate():
            raise RuntimeError("the head's mesh is not sound")
        mesh.shade_smooth()
        cast(bpy.types.Scene, bpy.context.scene).collection.objects.link(obj)
        with Unwrapper(obj, "UVMap", "MINIMUM_STRETCH") as unwrapper:
            uvs, _ = unwrapper.unwrap(_seams(made, mesh))
        layer = mesh.uv_layers.new(name="UVMap")
        assert layer is not None
        layer.uv.foreach_set("vector", uvs.astype(np.float32).ravel())
        for group_name, weights in _groups(made).items():
            group = obj.vertex_groups.new(name=group_name)
            for weight in sorted(set(weights.values())):
                group.add([v for v, w in weights.items() if w == weight], weight, 'REPLACE')
        _ = assign(obj, _part_names(made))
    except BaseException:
        bpy.data.objects.remove(obj)
        bpy.data.meshes.remove(mesh)
        raise
    obj["agent_template"] = TEMPLATE_ID
    obj["agent_landmarks"] = _landmarks(made, skull)
    return obj
