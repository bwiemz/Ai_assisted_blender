# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
A whole head of anime hair, fitted to a character's head: ``build``.

The hair is made in layers, as a modeller builds it. A cap covers the scalp up to the hairline. Over it lie the locks:
an under layer, the outer layer from the crown, the fringe and the locks beside the face. Neighbouring locks go in
clumps: a clump's locks run side by side at the top, bend together, and end at different lengths close to its longest
one, so that it narrows to a point. Each lock keeps its share of the head's width and then tapers to its tip. Fine
wisps stand off a few of the locks. Hair that is tied runs over the skull to its tie and goes on as a tail or a bun.

The locks are ``agent.hair``'s clumps, with the same attributes, UVs and part names, so that everything there works on
the result: ``check``, ``chains``, ``highlight_uvs``, ``tip_alpha`` and ``shadow_mask``.
"""

from __future__ import annotations

__all__ = (
    "BANGS",
    "STYLES",
    "WIDTH",
    "build",
)

import math
from collections.abc import Sequence
from contextlib import ExitStack
from dataclasses import dataclass
from itertools import pairwise
from typing import Any, cast

import bpy
import numpy as np
import numpy.typing as npt
from mathutils import Vector
from mathutils.bvhtree import BVHTree

from ._hung import points as hung_points
from ._numbers import number, shown, whole
from ._outline import outline_off
from .hair import (
    _Builder,  # pyright: ignore[reportPrivateUsage]  (the one strand builder)
    _clump,  # pyright: ignore[reportPrivateUsage]
    _frames,  # pyright: ignore[reportPrivateUsage]
    _mesh,  # pyright: ignore[reportPrivateUsage]
    _section,  # pyright: ignore[reportPrivateUsage]
    _tangents,  # pyright: ignore[reportPrivateUsage]
)

Floats = npt.NDArray[np.float64]
Indices = npt.NDArray[np.int64]

#: What becomes of the hair: LOOSE hangs, SHORT is cropped in rows of short locks, and the rest is tied.
STYLES = ("LOOSE", "SHORT", "PONYTAIL", "TWIN_TAILS", "BUN")
#: The fringe: FULL hangs over the forehead, PARTED falls to both sides, SWEPT to one, NONE is combed back.
BANGS = ("FULL", "PARTED", "SWEPT", "NONE")
#: The point attribute holding how wide a lock is there, in metres.
WIDTH = "hair_width"

_ROWS, _COLUMNS = 34, 72  # the skull's measured directions, down from the crown and round it
_DEEPEST = math.radians(150.0)  # how far down from the crown it is measured
_OVER = 22  # points of a line where it lies on the skull
_LINE = 40  # points of a whole line while it is shaped
_CREASE = math.cos(math.radians(38.0))  # more than a lock is sampled to bend at a point is a dent
_STEP = 0.012  # metres between the points of a falling line, on a head of the usual size
_FACE = 60.0  # degrees either side of the nose: the fringe
_PART = 26.0  # degrees off the nose: where a swept fringe is parted
_SIDES = 6  # a lock's corners round
_OVERLAP = 1.45  # a lock's width over its share of the head
_USUAL = 0.244  # metres from chin to crown of the head the sizes here are for


@dataclass
class _Lock:
    """One lock: its middle line root first, which way its outer face looks, and its width along it."""

    points: Floats
    outward: Floats
    widths: Floats
    part: str
    thickness: float = 0.3
    bend: float = 0.0  # 1 / metres: how it curves round the head across its width


@dataclass
class _Flow:
    """Lines that run side by side, (points, lines, 3), with what shapes them further on."""

    lines: Floats
    part: list[str]
    widths: Floats  # (points, lines)
    clear: Floats  # how far each stays off the body
    clumps: Indices
    leader: Indices  # per line: the longest line of its clump
    fixed: int = 0  # points at the start that stay as they are
    tail: Floats | None = None  # the middle line of the tail they are in, (points, 3)
    pull: float = 1.0
    apart: float = 0.3  # the share of a line where its clump begins to close


def _ease(x: npt.ArrayLike) -> Floats:
    t = np.clip(np.asarray(x, dtype=np.float64), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _unit(v: Floats) -> Floats:
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def _way(tilt: npt.ArrayLike, turn: npt.ArrayLike) -> Floats:
    """The direction ``tilt`` radians down from the crown and ``turn`` round from the nose to the character's left."""
    a, b = np.broadcast_arrays(np.asarray(tilt, dtype=np.float64), np.asarray(turn, dtype=np.float64))
    return np.stack((np.sin(a) * np.sin(b), -np.sin(a) * np.cos(b), np.cos(a)), axis=-1)


def _between(a: Floats, b: Floats, t: Floats) -> Floats:
    """The directions from each of ``a`` (lines, 3) round to ``b``, at ``t`` (points): (points, lines, 3)."""
    angle = np.arccos(np.clip((a * b).sum(axis=-1), -0.9999, 0.9999))
    first, second = np.sin((1.0 - t[:, None]) * angle), np.sin(t[:, None] * angle)
    return _unit(first[..., None] * a + second[..., None] * b)


class _Head:
    """The body's head: its skull's shape as a smooth distance each way from its middle, and what hair must clear."""

    def __init__(self, co: Floats, faces: Sequence[Sequence[int]], marks: dict[str, int], parting: float | None) -> None:
        self.parting: float | None = parting  # where the hairline rises to it over the forehead, in degrees
        self.crown: float = float(co[marks["crown"], 2])
        self.chin: float = float(co[marks["chin"], 2])
        self.scale: float = (self.crown - self.chin) / _USUAL
        ears = 0.5 * (co[marks["ear_top_L"]] + co[marks["ear_top_R"]])
        self.centre: Floats = ears + np.array((0.0, 0.012, 0.012)) * self.scale
        self.radius: float = self.crown - float(self.centre[2])
        self.eyes: float = float(co[marks["eye_top_L"], 2])
        self.ears: float = float(ears[2])
        near = np.linalg.norm(co - self.centre, axis=1) < 2.2 * self.radius
        skull = BVHTree.FromPolygons(co.tolist(), [tuple(face) for face in faces if near[face[0]]])
        tilts = np.linspace(0.0, _DEEPEST, _ROWS)
        turns = np.arange(_COLUMNS) * 2.0 * math.pi / _COLUMNS
        ways = _way(tilts[:, None], turns[None, :])
        raw = np.empty((_ROWS, _COLUMNS))
        for i, j in np.ndindex(_ROWS, _COLUMNS):
            way = Vector(ways[i, j].tolist())
            distance = skull.ray_cast(Vector(self.centre.tolist()) + 3.0 * self.radius * way, -way)[3]
            raw[i, j] = self.radius if distance is None else 3.0 * self.radius - distance
        raw = np.maximum(raw, _narrowed(_widened(raw, 3), 3))  # the eyes' openings are holes in it
        self.reach: Floats = _smoothed(raw, 12)  # hair lies over the ears, not round them
        # Without the ears: what stands out from the skull at the sides and is narrower than a sixth of the way round.
        sides = np.abs(np.degrees((turns + math.pi) % (2.0 * math.pi) - math.pi))
        sides = (sides > 55.0) & (sides < 135.0)
        turned = [np.roll(raw, k, axis=1) for k in range(-6, 7)]
        least = np.min(turned, axis=0)
        bare = np.max([np.roll(least, k, axis=1) for k in range(-6, 7)], axis=0)
        self.close: Floats = _smoothed(np.where(sides, bare, raw), 2)
        away = co - self.centre
        far = np.linalg.norm(away, axis=1)
        ways = away / np.maximum(far, 1e-9)[:, None]
        turn = np.degrees(np.abs(np.arctan2(ways[:, 0], -ways[:, 1])))
        skull_ = np.linalg.norm(self.on(ways, close=True) - self.centre, axis=1)
        ears_ = near & (turn > 55.0) & (turn < 135.0) & (ways[:, 2] > -0.6) & (far > skull_ + 0.0025 * self.scale)
        self.ear: list[bool] = [any(ears_[v] for v in face) for face in faces]
        self.tree: BVHTree = BVHTree.FromPolygons(co.tolist(), [tuple(face) for face in faces])

    def on(self, ways: Floats, lift: npt.ArrayLike = 0.0, *, close: bool = False) -> Floats:
        """The skull's points in the directions ``ways`` (..., 3), ``lift`` metres off it."""
        grid = self.close if close else self.reach
        tilt = np.arccos(np.clip(ways[..., 2], -1.0, 1.0))
        turn = np.arctan2(ways[..., 0], -ways[..., 1])
        i = np.minimum(tilt / _DEEPEST, 1.0) * (_ROWS - 1)
        j = (turn / (2.0 * math.pi) % 1.0) * _COLUMNS
        i0, j0 = np.minimum(i.astype(np.int64), _ROWS - 2), j.astype(np.int64) % _COLUMNS
        u, v, j1 = i - i0, j - np.floor(j), (j0 + 1) % _COLUMNS
        far = (1.0 - u) * ((1.0 - v) * grid[i0, j0] + v * grid[i0, j1]) + u * (
            (1.0 - v) * grid[i0 + 1, j0] + v * grid[i0 + 1, j1])
        return self.centre + (far + np.asarray(lift, dtype=np.float64))[..., None] * ways

    def hairline(self, turns: Floats) -> Floats:
        """How far down from the crown the hair begins, round the head."""
        tall, brow = self.crown - self.chin, self.eyes
        round_ = np.degrees(np.abs((turns + math.pi) % (2.0 * math.pi) - math.pi))
        height = np.interp(round_, (0.0, 35.0, 62.0, 78.0, 100.0, 125.0, 180.0), (
            brow + 0.50 * (self.crown - brow), brow + 0.46 * (self.crown - brow), brow + 0.20 * (self.crown - brow),
            self.ears - 0.04 * tall, self.ears + 0.02 * tall, self.chin + 0.30 * tall, self.chin + 0.20 * tall))
        if self.parting is not None:
            off = np.degrees(np.abs((turns - math.radians(self.parting) + math.pi) % (2.0 * math.pi) - math.pi))
            height = np.maximum(height, brow + (0.78 - 0.32 * _ease(off / 38.0) - off / 90.0 * 0.3) * (self.crown - brow))
        tilts = np.linspace(0.3, _DEEPEST, 90)
        z = self.on(_way(tilts[:, None], turns[None, :]))[..., 2]
        under = z <= height[None, :]
        under[-1] = True
        return tilts[np.argmax(under, axis=0)]

    def clear(self, points: Floats, by: Floats) -> tuple[Floats, Floats]:
        """``points`` (N, 3) moved out where they are nearer than ``by`` to the body or inside it, and the body's
        direction outward there, shorter the farther it is."""
        moved, away = points.copy(), np.zeros_like(points)
        for k, (point, least) in enumerate(zip(points.tolist(), by.tolist(), strict=True)):
            at, normal, face, distance = self.tree.find_nearest(Vector(point))
            if at is None or normal is None or distance is None or face is None or self.ear[face]:
                continue  # the hair lies over the ears: below, by the skull's shape
            # Far from it, a point behind the nearest face is outside a sharp edge, not in the body.
            signed = distance if (Vector(point) - at).dot(normal) >= 0.0 or distance > 0.03 * self.scale else -distance
            if signed < least:
                moved[k] = (at + normal * least)[:]
            away[k] = (normal * min(1.0, max(0.0, 1.0 - signed / (0.05 * self.scale))))[:]
        # Over the ears too, less and less below them and towards the face.
        ways = _unit(moved - self.centre)
        round_ = np.degrees(np.abs(np.arctan2(ways[:, 0], -ways[:, 1])))
        share = _ease((round_ - 52.0) / 22.0) * _ease((ways[:, 2] + 0.75) / 0.6)
        beside = (share > 0.0) | ((round_ <= 52.0) & (ways[:, 2] > -0.65))
        if beside.any():
            over, bare = (np.linalg.norm(self.on(ways[beside], close=close) - self.centre, axis=1) + 0.7 * by[beside]
                          for close in (False, True))
            far = np.linalg.norm(moved[beside] - self.centre, axis=1)
            far = np.maximum(far, bare + share[beside] * (over - bare))
            moved[beside] = self.centre + far[:, None] * ways[beside]
        return moved, away

    def over_shoulder(self, points: Floats) -> npt.NDArray[np.bool_]:
        """Which of ``points`` have the top of a shoulder under them."""
        down = Vector((0.0, 0.0, -1.0))
        found = np.zeros(len(points), dtype=np.bool_)
        for k, point in enumerate(points.tolist()):
            _at, normal, _face, _distance = self.tree.ray_cast(Vector(point), down, 0.30 * self.scale)
            found[k] = normal is not None and normal.z > 0.45
        return found


def _uncreased(line: Floats) -> Floats:
    """A lock's middle without its dents, where one point was pushed out of the body and the next was not: they settle
    between their neighbours."""
    for _ in range(40):
        ways = _unit(np.diff(line, axis=0))
        sharp = np.flatnonzero((ways[1:] * ways[:-1]).sum(axis=1) < _CREASE) + 1
        if len(sharp) == 0:
            break
        line[sharp] = 0.4 * line[sharp] + 0.3 * (line[sharp - 1] + line[sharp + 1])
    return line


def _widened(raw: Floats, cells: int) -> Floats:
    """Each way's farthest within ``cells`` of it."""
    for _ in range(cells):
        raw = np.maximum(raw, np.maximum(np.roll(raw, 1, axis=1), np.roll(raw, -1, axis=1)))
        raw[1:-1] = np.maximum(raw[1:-1], np.maximum(raw[:-2], raw[2:]))
    return raw


def _narrowed(raw: Floats, cells: int) -> Floats:
    return -_widened(-raw, cells)


def _smoothed(raw: Floats, rounds: int) -> Floats:
    """A smooth surface over ``raw``, hardly nearer the middle than it anywhere."""
    found = _widened(raw.copy(), rounds // 5)
    for _ in range(rounds):
        found = 0.5 * found + 0.25 * (np.roll(found, 1, axis=1) + np.roll(found, -1, axis=1))
        found[1:-1] = 0.5 * found[1:-1] + 0.25 * (found[:-2] + found[2:])
        found[0] = found[0].mean()
    return found


def _runs(lines: Floats) -> list[tuple[int, int]]:
    """The lines (points, lines, 3) that lie side by side at their ends, as (first, past the last): a parting is a gap."""
    if lines.shape[1] < 3:
        return [(0, lines.shape[1])]
    gaps: Floats = np.linalg.norm(np.diff(lines[-1], axis=0), axis=1)
    cuts = [0, *(np.flatnonzero(gaps > 2.5 * float(np.median(gaps))) + 1).tolist(), lines.shape[1]]
    return list(pairwise(cuts))


def _in_clumps(runs: Sequence[tuple[int, int]], chance: np.random.Generator,
               sizes: tuple[int, int]) -> tuple[Indices, Indices]:
    """The neighbouring lines of each of ``runs`` in clumps of ``sizes``: each line's clump, and the line that leads
    it."""
    clumps, leader = np.empty(runs[-1][1], dtype=np.int64), np.empty(runs[-1][1], dtype=np.int64)
    k = 0
    for first, last in runs:
        while first < last:
            size = min(last - first, int(chance.integers(sizes[0], sizes[1] + 1)))
            if last - first - size < sizes[0]:
                size = last - first
            clumps[first:first + size] = k
            leader[first:first + size] = first + (size // 2 if size < 3 else int(chance.integers(1, size - 1)))
            first, k = first + size, k + 1
    return clumps, leader


def _spacing(lines: Floats, runs: Sequence[tuple[int, int]]) -> Floats:
    """How far apart neighbouring lines of a run are, (points, lines)."""
    found = np.full(lines.shape[:2], 0.02)
    for first, last in runs:
        if last - first > 1:
            gaps = np.linalg.norm(np.diff(lines[:, first:last], axis=1), axis=2)
            found[:, first:last] = 0.5 * (np.concatenate((gaps[:, :1], gaps), axis=1)
                                          + np.concatenate((gaps, gaps[:, -1:]), axis=1))
    return found


def _along(line: Floats) -> Floats:
    return np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))))


def _at(line: Floats, along: Floats, where: Floats) -> Floats:
    """The points ``where`` metres along ``line``; past its end, straight on."""
    found = np.stack([np.interp(where, along, line[:, k]) for k in range(3)], axis=1)
    past = where > along[-1]
    if past.any():
        found[past] = line[-1] + (where[past] - along[-1])[:, None] * _unit(line[-1] - line[-2])
    return found


class _Maker:
    """The locks of one hairstyle, section by section."""

    def __init__(self, head: _Head, chance: np.random.Generator, side: float, *, length: float, fringe: float,
                 sides: float, wave: float, curl: float, spread: float, locks: int, clump: float, wisps: float,
                 thickness: float, tie: float) -> None:
        self.head: _Head = head
        self.chance: np.random.Generator = chance
        self.side: float = side  # the side a swept fringe goes to
        self.floor: float = head.crown - length
        self.length: float = length
        self.fringe: float = fringe
        self.sides: float = sides
        self.wave: float = wave
        self.curl: float = curl
        self.spread: float = spread
        self.count: int = locks
        self.clump: float = clump
        self.wisps: float = wisps
        self.thickness: float = thickness
        self.tie: float = tie
        self.made: list[_Lock] = []
        self.lift: float = (0.008 + 0.014 * spread) * head.scale

    def share(self, part: float, least: int) -> int:
        return max(least, round(self.count * part))

    # The sections.

    def outer(self, first: float, last: float, *, start: float, share: float, lift: float, floor: float,
              under: bool = False) -> None:
        """Locks from a ring ``start`` degrees off the crown, over the skull between the turns ``first`` and ``last``
        (degrees), and down to the height ``floor``."""
        count = self.share(share, 8)
        step = (last - first) / count
        turns = np.radians(first + step * (np.arange(count) + 0.5 + self.chance.uniform(-0.18, 0.18, count)))
        t = np.linspace(0.0, 1.0, _OVER)
        tilts = np.radians(start + (90.0 - start) * t)
        lines = self.head.on(_way(tilts[:, None], turns[None, :]),
                             lift * ((0.0 if under else 0.7) + (1.0 if under else 0.3) * _ease(t / 0.35))[:, None]
                             * self._staggered(count))
        parts = [_side_or_back(turn) for turn in turns]
        self._hang(lines, parts, np.full(count, floor), sizes=(2, 4), widest=0.07 if under else 0.05,
                   vary=0.08 if under else 0.16, pull=0.35 if under else 1.0, taper=0.72 if under else 0.5,
                   clear=0.5 * self.lift if under else None)

    def bangs(self, kind: str, *, tied: bool) -> None:
        """The hair over the forehead."""
        head, count = self.head, self.share(0.15, 6)
        k = (np.arange(count) + 0.5) / count
        jitter = self.chance.uniform(-0.2, 0.2, count) / count
        t = np.linspace(0.0, 1.0, _OVER)
        ends = np.radians(-_FACE + 2.0 * _FACE * (k + jitter))
        starts, roots, lean = 0.55 * ends, np.full(count, 10.0), 0.10 * np.sign(ends) * _ease(np.abs(ends) / 0.5)
        side = self.side
        if kind == "PARTED":
            half = np.where(k < 0.5, -1.0, 1.0)
            inner = np.abs(2.0 * k - 1.0)
            ends = np.radians(half * (37.0 + (_FACE + 4.0 - 37.0) * (inner + jitter)))
            starts, roots, lean = np.radians(half * 2.0), 40.0 - 30.0 * inner, 0.16 * half
        elif kind == "SWEPT":
            over = k >= 0.3  # these cross the forehead, the others fall straight down beside it
            out = np.where(over, (k - 0.3) / 0.7, (0.3 - k) / 0.3)
            ends = np.radians(side * np.where(over, -_PART + 4.0 + (_FACE + _PART) * (out + jitter),
                                              -_PART - 12.0 - (_FACE - _PART - 8.0) * (out + jitter)))
            starts, roots = np.radians(side * (-_PART + np.where(over, 2.0, -2.0))), 40.0 - 28.0 * out
            lean = side * np.where(over, 0.34 * (1.0 - out), -0.16)
        tilts = np.radians(roots[None, :] + (68.0 - roots[None, :]) * t[:, None])
        turns = starts[None, :] + (ends - starts)[None, :] * _ease(1.15 * t)[:, None]
        order = np.argsort(ends)
        tilts, turns, ends = tilts[:, order], turns[:, order], ends[order]
        lean = np.broadcast_to(lean, count)[order]
        lift = (0.010 + 0.012 * self.spread) * head.scale
        lines = head.on(_way(tilts, turns),
                        lift * ((0.0 if tied else 0.4) + (1.0 if tied else 0.6) * _ease(t / 0.5))[:, None]
                        * self._staggered(count))
        # Down to the eyes over the nose, and past them at the sides of the face.
        out = np.degrees(np.abs(ends))
        usual = head.eyes + (0.030 - 0.042 * self.fringe) * head.scale
        cheek = head.chin + (0.075 - 0.02 * self.fringe) * head.scale
        aside = _ease((out - 30.0) / (_FACE - 30.0)) if kind == "FULL" else _ease((out - 16.0) / 22.0)
        floors = usual + (min(cheek, usual) - usual) * aside
        self._hang(lines, ["hair_bangs"] * count, floors, sizes=(2, 3), widest=0.045, vary=0.10, lean=lean,
                   clear=max(0.45 * lift, 0.010 * head.scale), waves=0.5, taper=0.62, apart=0.55)

    def beside(self) -> None:
        """The locks that hang in front of the ears."""
        if self.sides <= 0.0:
            return
        head, each = self.head, self.share(0.04, 3)
        t = np.linspace(0.0, 1.0, _OVER)
        lowest = head.chin + (0.09 - 0.24 * self.sides) * head.scale
        for side in (-1.0, 1.0):
            ends = np.radians(side * (54.0 + 22.0 * (np.arange(each) + 0.5) / each))
            starts = np.radians(side * np.linspace(38.0, 60.0, each))
            turns = starts[None, :] + (ends - starts)[None, :] * _ease(t)[:, None]
            tilts = np.radians(14.0 + (86.0 - 14.0) * t)[:, None] + 0.0 * turns
            lines = head.on(_way(tilts, turns), 1.25 * self.lift * (0.3 + 0.7 * _ease(t / 0.4))[:, None]
                            * self._staggered(each))
            self._hang(lines, [f"hair_side_{'L' if side > 0.0 else 'R'}"] * each, np.full(each, lowest),
                       sizes=(each, each), widest=0.03, vary=0.22, clear=0.6 * self.lift)

    def combed(self, tie: Floats, starts: Floats) -> None:
        """Hair combed over the skull from the directions ``starts``, side by side, to its tie in the direction
        ``tie``."""
        count = len(starts)
        t = np.linspace(0.0, 1.0, _OVER)
        ways = _between(starts, np.broadcast_to(tie, starts.shape), t)
        lift = 0.45 * self.lift * _ease(t / 0.22) * (1.0 - 0.6 * _ease((t - 0.7) / 0.3))
        lines = self.head.on(ways, lift[:, None] * self._staggered(count)
                             + 0.003 * self.head.scale * _ease(t / 0.1)[:, None])
        widths = np.maximum(_spacing(lines, [(0, count)]) * _OVERLAP * self.thickness, 0.006 * self.head.scale)
        widths = np.minimum(widths, 0.05 * self.head.scale) * (0.2 + 0.8 * _ease(t / 0.2))[:, None]
        for k, turn in enumerate(np.arctan2(starts[:, 0], -starts[:, 1]).tolist()):
            self._add(lines[:, k], widths[:, k], _side_or_back(turn), end=0.7)

    def back(self) -> None:
        """The front combed back over the top, to hang behind."""
        head, count = self.head, self.share(0.22, 9)
        turns = np.radians(np.linspace(-_FACE - 6.0, _FACE + 6.0, count))
        t = np.linspace(0.0, 1.0, _OVER)
        out = np.abs(turns) / math.radians(_FACE + 6.0)
        ends = np.sign(turns) * (math.pi - 1.3 * out ** 1.5)
        ways = _between(_way(head.hairline(turns) - 0.02, turns), _way(np.radians(90.0 + 16.0 * out), ends), t)
        lift = 1.4 * self.lift * _ease(t / 0.2)
        lines = head.on(ways, lift[:, None] * self._staggered(count))
        self._hang(lines, ["hair_back"] * count, np.full(count, self.floor), sizes=(2, 4), widest=0.05, vary=0.16,
                   root=0.2)

    def rows(self) -> None:
        """Short hair: rows of locks from the crown down, each over the next, their tips standing off."""
        head = self.head
        long = min(0.17, max(0.06, 0.48 * self.length)) * head.scale
        for row, start in enumerate((92.0, 64.0, 36.0, 4.0)):
            first = 58.0 if start > 50.0 else (50.0 if start > 20.0 else 0.0)
            count = self.share(0.20, 10)
            step = (360.0 - 2.0 * first) / count
            turns = np.radians(first + step * (np.arange(count) + 0.5 + self.chance.uniform(-0.25, 0.25, count)))
            turns = turns[math.radians(start) < head.hairline(turns) - 0.10]
            if not len(turns):
                continue
            t = np.linspace(0.0, 1.0, _OVER)
            tilts = math.radians(start) + t * 0.7 * long / head.radius
            lift = (0.004 + 0.0022 * row + 0.008 * self.spread) * head.scale
            lines = head.on(_way(tilts[:, None], turns[None, :]),
                            lift * _ease(t / 0.4)[:, None] * self._staggered(len(turns)))
            self._hang(lines, [_side_or_back(turn) for turn in turns], np.full(len(turns), -1e9), sizes=(2, 4),
                       widest=0.045, vary=0.3, longest=long, weight=0.30 - 0.22 * self.spread,
                       clear=0.5 * lift, taper=0.2)

    def tail(self, tie: Floats, part: str, share: float) -> None:
        """A tail from the tie in the direction ``tie``."""
        head, scale, count = self.head, self.head.scale, self.share(share, 12)
        base = head.on(tie, 0.012 * scale)
        thin = (0.0095 + 0.004 * self.spread) * scale
        self._band(base, tie, thin, part)
        going = _unit(tie + np.array((0.0, 0.0, 0.35)))
        points = [base]
        step = _STEP * scale
        long = max(0.12 * scale, float(base[2]) - self.floor + 0.05 * scale)
        for k in range(math.ceil(long / step)):
            going = _unit(0.80 * going + 0.20 * np.array((0.0, 0.0, -1.0)))
            wide = thin * (1.0 + (1.2 + 1.8 * self.spread) * float(_ease(k * step / (0.10 * scale))))
            at, _away = head.clear((points[-1] + step * going)[None], np.array([wide + 0.004 * scale]))
            going = _unit(at[0] - points[-1])
            points.append(at[0])
            if points[-1][2] < self.floor:
                break
        middle = np.array(points)
        along = _along(middle)
        middle = _at(middle, along, np.linspace(0.0, float(along[-1]), _LINE))
        for _ in range(3):
            middle[1:-1] = 0.5 * middle[1:-1] + 0.25 * (middle[:-2] + middle[2:])
        u = np.linspace(0.0, 1.0, _LINE)
        ahead = _tangents(middle)
        aside = np.array((1.0, 0.0, 0.0)) if abs(tie[0]) < 0.5 else np.array((0.0, 1.0, 0.0))
        across = _unit(aside - (ahead @ aside)[:, None] * ahead)
        through = np.cross(ahead, across)
        full = thin * (1.0 + (1.4 + 2.2 * self.spread) * np.sin(math.pi * np.clip(u, 0.0, 1.0) ** 0.62) ** 0.8)
        full = np.maximum(full, 0.0) * (1.0 - 0.35 * _ease((u - 0.7) / 0.3))
        inside = max(4, count // 3)
        angle = np.concatenate((np.arange(inside) * 2.0 * math.pi / inside,
                                np.arange(count - inside) * 2.0 * math.pi / (count - inside)))
        angle += self.chance.uniform(-0.12, 0.12, count)
        rho = np.where(np.arange(count) < inside, 0.45, 1.0)
        around = np.cos(angle)[None, :, None] * across[:, None] + np.sin(angle)[None, :, None] * through[:, None]
        lines = middle[:, None] + (full[:, None] * rho[None, :])[..., None] * around
        widths = np.broadcast_to(full[:, None] * rho * 2.0 * math.pi / np.where(rho < 1.0, inside, count - inside)
                                 * 1.7 * self.thickness, (_LINE, count))
        clumps, leader = _in_clumps([(0, count)], self.chance, (2, 4))
        flow = _Flow(lines, [part] * count, np.array(widths), np.full(count, 0.003 * scale), clumps, leader,
                     fixed=3, tail=middle, pull=0.8)
        short = np.where(rho < 1.0, 1.0, self.chance.uniform(0.72, 1.0, count))
        self._shape(flow, [_along(lines[:, k])[-1] * short[k] for k in range(count)], taper=0.45, waves=1.0)

    def bun(self, tie: Floats) -> None:
        """A bun at the tie: locks wound over a ball."""
        head, scale = self.head, self.head.scale
        size = (0.030 + 0.012 * self.spread) * scale
        base = head.on(tie, 0.55 * size)
        aside = _unit(np.cross(tie, np.array((0.0, 0.0, 1.0)) if abs(tie[2]) < 0.9 else np.array((0.0, 1.0, 0.0))))
        other = np.cross(tie, aside)
        count = self.share(0.14, 9)
        t = np.linspace(0.0, 1.0, _LINE)
        for k in range(count):
            angle = 2.0 * math.pi * (k + self.chance.uniform(-0.15, 0.15)) / count + 3.4 * t
            polar = math.radians(118.0) * (1.0 - t) ** 0.8 + math.radians(6.0)
            out = (np.cos(angle) * np.sin(polar))[:, None] * aside + (np.sin(angle) * np.sin(polar))[:, None] * other
            out = _unit(out + np.cos(polar)[:, None] * tie)
            line = base + size * (1.0 + 0.10 * np.sin(math.pi * t))[:, None] * out
            wide = 2.0 * math.pi * size * np.sin(np.minimum(polar, math.pi / 2)) / count * 1.7
            self.made.append(_Lock(line, out, np.maximum(wide, 0.003 * scale) * self._tapered(t, 0.8), "hair_bun",
                                   thickness=0.4, bend=1.0 / size))

    def standing(self, size: float) -> None:
        """The lock that stands up at the crown."""
        if size <= 0.0:
            return
        head, t = self.head, np.linspace(0.0, 1.0, _LINE)
        side = 1.0 if self.chance.random() < 0.5 else -1.0
        long = (0.03 + 0.07 * size) * head.scale
        bend = 2.6 * t ** 1.3 - 0.35  # up, over, and down towards its tip
        ahead = _unit(np.array((0.35 * side, -1.0, 0.0)))
        steps = np.sin(bend)[:, None] * ahead + np.cos(bend)[:, None] * np.array((0.0, 0.0, 1.0))
        root = head.on(_way(math.radians(9.0), math.pi), 0.0)
        line = root + np.concatenate((np.zeros((1, 3)), np.cumsum(steps[:-1] * long / (_LINE - 1), axis=0)))
        outward = np.broadcast_to(np.cross(ahead, (0.0, 0.0, 1.0)), line.shape)
        widths = 0.012 * head.scale * (0.6 + 0.4 * _ease(t / 0.4)) * self._tapered(t, 0.35)
        self.made.append(_Lock(line, np.array(outward), widths, "hair_ahoge", thickness=0.5))

    def fine(self) -> None:
        """Wisps beside some of the locks."""
        near = [lock for lock in self.made if lock.part != "hair_bun" and len(lock.points) > 4 and lock.widths[-1] == 0.0]
        count = min(len(near), round(0.35 * self.wisps * self.count))
        scale = self.head.scale
        order: Indices = self.chance.permutation(len(near))
        chosen: list[int] = []
        for k in order.tolist():
            if len(chosen) < count and k - 1 not in chosen and k + 1 not in chosen:  # two side by side would cross
                chosen.append(k)
        for lock in [near[k] for k in chosen]:
            along = _along(lock.points)
            long = float(along[-1])
            more = 0.0 if lock.part == "hair_bangs" else 0.025  # none past the fringe, into the eyes
            where = np.linspace(self.chance.uniform(0.25, 0.5) * long, long + self.chance.uniform(0.0, more) * scale, 18)
            line = _at(lock.points, along, where)
            u = np.linspace(0.0, 1.0, 18)
            out = np.stack([np.interp(where, along, lock.outward[:, axis]) for axis in range(3)], axis=1)
            across = _unit(np.cross(_tangents(line), out))
            wide = np.interp(where, along, lock.widths)
            side = 1.0 if self.chance.random() < 0.5 else -1.0
            off = side * (0.35 * wide + 0.010 * scale * self.chance.uniform(0.4, 1.0) * _ease(u))
            line = line + off[:, None] * across + (0.0015 + 0.004 * _ease(u))[:, None] * scale * out
            widths = 0.0042 * scale * (0.4 + 0.6 * _ease(u / 0.3)) * self._tapered(u, 0.35)
            self.made.append(_Lock(line, out, widths, lock.part, thickness=0.5))

    # What they share.

    def _staggered(self, count: int) -> Floats:
        """Every other line lies a little higher, so that each lies over the next."""
        return 1.0 + 0.16 * np.where(np.arange(count) % 2 == 0, 1.0, -1.0) + self.chance.uniform(-0.08, 0.08, count)

    @staticmethod
    def _tapered(u: Floats, first: float) -> Floats:
        """A width's share left at ``u``: full to ``first``, then rounding in to a sharp tip."""
        return 1.0 - np.clip((u - first) / (1.0 - first), 0.0, 1.0) ** 1.75

    def _hang(self, lines: Floats, parts: list[str], floors: Floats, *, sizes: tuple[int, int], widest: float,
              vary: float, lean: Floats | None = None, clear: float | None = None, waves: float = 1.0,
              longest: float | None = None, weight: float = 0.35, taper: float = 0.5, pull: float = 1.0,
              apart: float = 0.3, root: float = 1.0) -> None:
        """Go on from where ``lines`` (points, lines, 3) leave the skull, down to ``floors`` and clear of the body, and
        make locks of them."""
        head, scale, count = self.head, self.head.scale, lines.shape[1]
        off = np.full(count, self.lift if clear is None else clear) * np.linspace(1.0, 1.0, count)
        runs = _runs(lines)
        widths = np.clip(_spacing(lines, runs) * _OVERLAP * self.thickness * self.chance.uniform(0.85, 1.25, count),
                         0.003 * scale, widest * scale)
        widths *= (root + (1.0 - root) * _ease(np.linspace(0.0, 1.0, _OVER) / 0.2))[:, None]
        step = _STEP * scale
        going = _unit(lines[-1] - lines[-2])
        at = lines[-1].copy()
        flat = _unit((at - head.centre) * (1.0, 1.0, 0.0))
        side = np.cross((0.0, 0.0, 1.0), flat)  # towards a growing turn
        clumps, leader = _in_clumps(runs, self.chance, sizes)
        ahead = np.where(flat[leader, 1] < 0.05, 1.0, -1.0)  # a clump goes past a shoulder on one side of it
        falling: list[Floats] = []
        lowest = float(floors.min())
        most = 400 if longest is None else math.ceil(longest / step) + 1
        for k in range(most):
            down = k * step
            tuck = (0.30 * (1.0 - self.spread) - 0.10) * math.exp(-down / (0.10 * scale)) if longest is None else 0.0
            wanted = np.array((0.0, 0.0, -1.0)) - tuck * flat + 0.10 * self.spread * flat
            if lean is not None:
                wanted = wanted + lean[:, None] * side
            if longest is None and float(at[:, 2].min()) < head.chin + 0.02 * scale:  # past the shoulders
                wanted = wanted + (head.over_shoulder(at) * 0.9 * ahead)[:, None] * np.array((0.0, -1.0, 0.0))
            going = _unit((1.0 - weight) * going + weight * _unit(wanted))
            moved = head.clear(at + step * going, off)[0]
            going = _unit(moved - at)
            at = moved
            falling.append(at)
            if longest is None and float(at[:, 2].max()) < lowest:
                break
        whole_ = np.concatenate((lines, np.array(falling)))
        leads: npt.NDArray[np.bool_] = np.equal(leader, np.arange(count))
        less: Floats = np.where(leads, 1.0 - 0.25 * vary * self.chance.random(count),
                        1.0 - vary * self.chance.uniform(0.4, 1.4, count))
        lengths: list[float] = []
        for k in range(count):
            along = _along(whole_[:, k])
            under = whole_[:, k, 2] <= floors[k]
            under[:_OVER // 2] = False
            end = float(along[int(np.argmax(under))]) if under.any() else float(along[-1])
            start = float(along[_OVER - 1])
            lengths.append(longest * less[k] if longest is not None else max(0.4 * start, start + (end - start) * less[k])
                           if end > start else end * (1.0 - 0.4 * (1.0 - less[k])))
        held = np.concatenate((widths, np.repeat(widths[-1:], len(falling), axis=0)))
        flow = _Flow(whole_, parts, held, off, clumps, leader, pull=pull, apart=apart)
        self._shape(flow, lengths, taper=taper, waves=waves)

    def _shape(self, flow: _Flow, lengths: Sequence[float], *, taper: float, waves: float) -> None:
        """Cut the lines to their lengths, bend each clump's together, wave and curl them, and make them locks."""
        head, scale = self.head, self.head.scale
        count = flow.lines.shape[1]
        alongs = [_along(flow.lines[:, k]) for k in range(count)]
        number_ = int(flow.clumps.max()) + 1
        phase = self.chance.uniform(0.0, 2.0 * math.pi, number_)
        sway = self.chance.uniform(0.4, 1.0, number_) * np.where(self.chance.random(number_) < 0.5, -1.0, 1.0)
        u = np.linspace(0.0, 1.0, _LINE)
        for k in range(count):
            long, lead, group = lengths[k], int(flow.leader[k]), int(flow.clumps[k])
            s = u * long
            line = _at(flow.lines[:, k], alongs[k], s)
            widths = np.interp(s, alongs[k], flow.widths[:, k])
            free = _ease((s - 0.05 * scale) / (0.12 * scale))
            near = _ease((u - flow.apart) / (1.0 - flow.apart))
            if lead != k:  # come close to the clump's leader, as far along
                line = line + (0.85 * self.clump * flow.pull * near)[:, None] * (
                    _at(flow.lines[:, lead], alongs[lead], s) - line)
            out = self._outward(line, flow.tail, u)
            across = _unit(np.cross(out, _tangents(line)))
            turn = phase[group] + s * 2.0 * math.pi / (0.26 * scale)
            swing = 0.034 * self.wave * waves * scale * free * (0.4 + 0.6 * u)
            line = line + (swing * np.sin(turn) + 0.012 * scale * sway[group] * waves * free
                           * np.sin(math.pi * u * 1.5))[:, None] * across + (0.5 * swing * np.cos(turn))[:, None] * out
            if self.curl:
                last = 0.09 * scale
                bent = np.clip((s - (long - last)) / last, 0.0, 1.0) * free
                line = line + (0.030 * scale * self.curl * bent ** 2)[:, None] * out
                line[:, 2] += 0.014 * scale * abs(self.curl) * bent ** 3
            hangs = s > float(alongs[k][min(_OVER, len(alongs[k]) - 1)]) * 0.8 if flow.tail is None else u > 0.15
            away = np.zeros_like(line)
            if hangs.any():
                for _ in range(2):
                    line[hangs], away[hangs] = head.clear(line[hangs], np.full(int(hangs.sum()), flow.clear[k]))
                    line[1:-1] = 0.5 * line[1:-1] + 0.25 * (line[:-2] + line[2:])
            out = _unit(self._outward(line, flow.tail, u) + 1.5 * away)
            self.made.append(_Lock(line, out, widths * self._tapered(u, taper), flow.part[k],
                                   thickness=min(0.3, 0.008 * scale / float(widths.max())),
                                   bend=0.0 if flow.tail is not None else 0.8 / head.radius))

    def _outward(self, line: Floats, tail: Floats | None, u: Floats) -> Floats:
        """Away from the skull's middle above it, from its axis below, and from the middle of a tail in one."""
        if tail is not None:
            known = np.linspace(0.0, 1.0, len(tail))
            middle = np.stack([np.interp(u, known, tail[:, axis]) for axis in range(3)], axis=1)
            return _unit(line - middle)
        middle = np.broadcast_to(self.head.centre, line.shape).copy()
        middle[:, 2] = np.minimum(line[:, 2], middle[:, 2])
        return _unit(line - middle)

    def _add(self, line: Floats, widths: Floats, part: str, *, end: float) -> None:
        """A lock that goes on into a tie: it keeps ``end`` of its width there."""
        share = np.linspace(1.0, end, len(line))
        self.made.append(_Lock(line, self._outward(line, None, share), widths * share, part, bend=0.8 / self.head.radius))

    def _band(self, base: Floats, tie: Floats, size: float, part: str) -> None:
        """Hair wound round the tail's root."""
        aside = _unit(np.cross(tie, np.array((0.0, 0.0, 1.0)) if abs(tie[2]) < 0.9 else np.array((0.0, 1.0, 0.0))))
        other = np.cross(tie, aside)
        angle = np.linspace(0.0, 2.0 * math.pi * 1.12, _LINE)
        out = np.cos(angle)[:, None] * aside + np.sin(angle)[:, None] * other
        line = base + 1.25 * size * out + np.linspace(-0.3, 0.3, _LINE)[:, None] * size * tie
        self.made.append(_Lock(line, out, np.full(_LINE, 1.3 * size), part, thickness=0.5))


def _side_or_back(turn: float) -> str:
    round_ = (math.degrees(turn) + 180.0) % 360.0 - 180.0
    if abs(round_) > 100.0:
        return "hair_back"
    return "hair_side_L" if round_ >= 0.0 else "hair_side_R"


def _sampled(lock: _Lock, scale: float) -> _Lock:
    """The lock with as many points as its bends need: close where it bends, far apart where it is straight."""
    steps = np.diff(lock.points, axis=0)
    long = np.linalg.norm(steps, axis=1)
    ways = steps / np.maximum(long, 1e-12)[:, None]
    bends = np.concatenate(([0.0], np.arccos(np.clip((ways[1:] * ways[:-1]).sum(axis=1), -1.0, 1.0)), [0.0]))
    need = np.concatenate(([0.0], np.cumsum(long / (0.045 * scale) + 0.5 * (bends[1:] + bends[:-1]) / 0.26)))
    count = max(4, math.ceil(float(need[-1])))
    at = np.interp(np.linspace(0.0, float(need[-1]), count + 1), need, np.arange(len(need), dtype=np.float64))

    def kept(values: Floats) -> Floats:
        return np.stack([np.interp(at, np.arange(len(values)), values[:, k]) for k in range(values.shape[1])], axis=1)

    widths = np.interp(at, np.arange(len(lock.widths)), lock.widths)
    return _Lock(kept(lock.points), _unit(kept(lock.outward)), widths, lock.part, lock.thickness, lock.bend)


def _cleared(lock: _Lock, head: _Head) -> None:
    """Move the lock out where its surface, not only its middle, would be in the body; its root stays."""
    tangents = _tangents(lock.points)
    normals, across = _frames(tangents, lock.outward, 0.0, np.linspace(0.0, 1.0, len(tangents)))
    corners = _section("CLUMP", lock.widths, normals, across, _SIDES, lock.thickness, lock.bend)
    away = head.clear(lock.points, np.zeros(len(lock.points)))[1]
    reach = np.maximum((-np.einsum("skc,sc->sk", corners, _unit(away))).max(axis=1), 0.0)
    share = _along(lock.points)
    free = _ease(share / (0.06 * head.scale))
    moved = head.clear(lock.points, (reach + 0.001 * head.scale) * free)[0]
    lock.points = _uncreased(lock.points + free[:, None] * (moved - lock.points))


def _cap(build: _Builder, head: _Head, strand: int, *, short: float) -> int:
    """The scalp's cover, from the crown to ``short`` radians above the hairline and tucked in there; returns its
    faces."""
    columns, rows = 48, 14
    turns = np.arange(columns) * 2.0 * math.pi / columns
    ends = head.hairline(turns)
    for _ in range(3):
        ends = 0.5 * ends + 0.25 * (np.roll(ends, 1) + np.roll(ends, -1))
    ends = ends - short
    share = np.linspace(0.0, 1.0, rows + 1)[1:]
    rings = head.on(_way(share[:, None] * ends[None, :], turns[None, :]), 0.0035 * head.scale, close=True)
    tuck = head.on(_way(ends + 0.05, turns), -0.006 * head.scale, close=True)
    top = head.on(_way(0.0, 0.0), 0.0035 * head.scale, close=True)
    co = np.concatenate((top[None], rings.reshape(-1, 3), tuck))
    down = _unit(np.concatenate((rings[1:] - rings[:-1], (tuck - rings[-1])[None])).reshape(-1, 3))
    tangent = np.concatenate((np.array([[0.0, -1.0, 0.0]]), down, down[-columns:]))
    first = build.points(co, np.zeros(len(co)), tangent)
    before = len(build.starts)
    for j in range(columns):
        k = (j + 1) % columns
        build.face((first, first + 1 + j, first + 1 + k), ((0.5, 0.0), (0.0, 0.0), (1.0, 0.0)), strand)
        for i in range(rows):
            a, b = first + 1 + i * columns + j, first + 1 + i * columns + k
            build.face((a, a + columns, b + columns, b), ((0.0, 0.0), (0.0, 0.0), (1.0, 0.0), (1.0, 0.0)), strand)
    return len(build.starts) - before


def build(
    body: bpy.types.Object,
    *,
    style: str = "LOOSE",
    bangs: str = "FULL",
    length: float = 0.42,
    fringe: float = 0.7,
    sides: float = 0.5,
    wave: float = 0.25,
    curl: float = 0.0,
    spread: float = 0.3,
    locks: int = 90,
    clump: float = 0.7,
    wisps: float = 0.4,
    thickness: float = 1.0,
    tie: float = 0.6,
    ahoge: float = 0.0,
    seed: int = 0,
    name: str = "Hair",
) -> bpy.types.Object:
    """
    Make a hairstyle on a character's head, as one mesh in world space where the character stands at rest.

    :param body: The character's mesh, with the hero's landmarks (``agent.hero.base_character`` and the topology
        templates have them), facing -Y.
    :param style: One of :data:`STYLES`.
    :param bangs: One of :data:`BANGS`.
    :param length: Metres from the crown down to the tips, whatever the head's size; of SHORT hair, 0.3 of it is a lock's
        length.
    :param fringe: How far the fringe comes down: 0 leaves the forehead half free, 1 covers the eyes' upper part.
    :param sides: How long the locks in front of the ears are: 0 none, 0.5 to the jaw, 1 to the chest.
    :param wave: 0 to 1: how much the locks wave, a clump's together.
    :param curl: -1 to 1: the tips turn in or out.
    :param spread: 0 to 1: the hair's volume.
    :param locks: How many locks, about.
    :param clump: 0 to 1: how closely a clump's locks come together at its tip.
    :param wisps: 0 to 1: how many fine strands stand off the locks.
    :param thickness: A lock's width over its usual one.
    :param tie: Tied hair: how high the tie is, 0 at the nape to 1 near the crown.
    :param ahoge: 0 to 1: the size of a lock that stands up at the crown.
    :return: The hair, in the current collection, weighted to the bone of the head where the character has one
        (``agent.skin.attach(hair, rig)`` then makes it follow). Parts: ``hair_cap``, ``hair_bangs``, ``hair_side_L``/``_R``,
        ``hair_back``, ``hair_tail``/``hair_tail_L``/``_R``, ``hair_bun`` and ``hair_ahoge``, as the style has them.
    :raises TypeError: For an argument of the wrong type.
    :raises ValueError: For a value out of range or an unknown style, or a body without the landmarks or a height.
    """
    from .hero.base import (
        _landmarks_of,  # pyright: ignore[reportPrivateUsage]  (the one landmark reader)
    )
    from .hero.fit import (  # the pose it was built in
        _at_rest,  # pyright: ignore[reportPrivateUsage]
        _positions,  # pyright: ignore[reportPrivateUsage]
    )

    if style not in STYLES:
        raise ValueError(f"style must be one of {', '.join(STYLES)}, not {shown(style)}")
    if bangs not in BANGS:
        raise ValueError(f"bangs must be one of {', '.join(BANGS)}, not {shown(bangs)}")
    shares = {key: number(value, key, low=0.0, high=1.0) for key, value in (
        ("fringe", fringe), ("sides", sides), ("wave", wave), ("spread", spread), ("clump", clump), ("wisps", wisps),
        ("tie", tie))}
    rises = number(ahoge, "ahoge", low=0.0, high=1.0)
    marks = _landmarks_of(body, ("crown", "chin", "ear_top_L", "ear_top_R", "eye_top_L"), "body")
    with ExitStack() as cleanup:
        _ = outline_off(body, cleanup)
        _at_rest(body, cleanup)
        where = body.matrix_world.copy()
        inverse = np.array(cast(Any, where.inverted()), dtype=np.float64)
        co = _positions(body) @ inverse[:3, :3].T + inverse[:3, 3]
    mesh = cast(bpy.types.Mesh, body.data)
    faces = [tuple(face.vertices) for face in mesh.polygons]
    if (hung := hung_points(mesh)) is not None:  # lashes and other drawn lines hold no hair
        faces = [face for face in faces if not hung[face[0]]]
    if float(co[marks["crown"], 2] - co[marks["chin"], 2]) <= 0.0:
        raise ValueError(f"body {body.name!r}: its crown is not above its chin")
    chance = np.random.default_rng(whole(seed, "seed", low=0))
    side = 1.0 if chance.random() < 0.5 else -1.0
    head = _Head(co, faces, marks, {"PARTED": 0.0, "SWEPT": -_PART * side}.get(bangs))
    maker = _Maker(head, chance, side, length=number(length, "length", low=0.05, high=3.0),
                   curl=number(curl, "curl", low=-1.0, high=1.0),
                   locks=whole(locks, "locks", low=20, high=1000),
                   thickness=number(thickness, "thickness", low=0.2, high=4.0), **shares)
    _make(maker, style, bangs)
    maker.standing(rises)
    maker.fine()

    build_ = _Builder()
    kinds = ["hair_cap"] * _cap(build_, head, 0, short=0.06 if bangs != "NONE" and style in ("LOOSE", "SHORT") else 0.0)
    wide = [np.full(build_.count, head.scale)]  # each point's lock's width there; the cap has no end to thin out to
    for k, lock in enumerate(maker.made, start=1):
        fitted = _sampled(lock, head.scale)
        if lock.part not in ("hair_bun", "hair_ahoge"):
            _cleared(fitted, head)
        tangents = _tangents(fitted.points)
        along = _along(fitted.points)
        share = along / along[-1]
        normals, across = _frames(tangents, fitted.outward, 0.0, share)
        before, points = len(build_.starts), build_.count
        _clump(build_, k, fitted.points, tangents, normals, across, fitted.widths, share, _SIDES, fitted.thickness,
               bend=fitted.bend)
        kinds += [fitted.part] * (len(build_.starts) - before)
        rings = (build_.count - points) // _SIDES
        wide += [np.repeat(fitted.widths[:rings], _SIDES), fitted.widths[-1:]]
    turn = np.array(cast(Any, where), dtype=np.float64)
    build_.co = [points @ turn[:3, :3].T + turn[:3, 3] for points in build_.co]
    build_.tangent = [_unit(ways @ turn[:3, :3].T) for ways in build_.tangent]
    made = _mesh(name, build_, np.array(build_.uv, dtype=np.float64), kinds)
    widths = cast(bpy.types.Mesh, made.data).attributes.new(WIDTH, 'FLOAT', 'POINT')
    cast(bpy.types.FloatAttribute, widths).data.foreach_set("value", np.concatenate(wide).astype(np.float32))
    rig = body.parent
    if rig is not None and isinstance(rig.data, bpy.types.Armature) and "head" in rig.data.bones:
        made.vertex_groups.new(name="head").add(list(range(len(cast(bpy.types.Mesh, made.data).vertices))), 1.0, 'REPLACE')
    return made


def _make(maker: _Maker, style: str, bangs: str) -> None:
    """Every section the style has, the lowest first."""
    first = _FACE - 4.0 if bangs != "NONE" else _FACE + 4.0
    if style == "LOOSE":
        maker.outer(72.0, 288.0, start=62.0, share=0.20, lift=0.45 * maker.lift, floor=maker.floor + 0.03, under=True)
        maker.outer(first, 360.0 - first, start=2.5, share=0.38, lift=maker.lift, floor=maker.floor)
        if bangs == "NONE":
            maker.back()
    elif style == "SHORT":
        maker.rows()
    else:
        head = maker.head
        if style == "TWIN_TAILS":
            tilt = math.radians(100.0 - 58.0 * maker.tie)
            turns = np.radians(np.linspace(2.0, 178.0, maker.share(0.20, 12)))
            edge = _way(head.hairline(turns) - 0.02, turns)
            # The parting, from the nape over the crown to the forehead.
            ends = head.hairline(np.array((math.pi, 0.0)))
            over = np.linspace(-float(ends[0]), float(ends[1]), maker.share(0.20, 12) + 2)[1:-1]
            parting = _way(np.abs(over), np.where(over < 0.0, math.pi - 0.02, 0.02))
            for side, letter in ((1.0, "L"), (-1.0, "R")):
                to = _way(tilt, side * math.radians(112.0 - 8.0 * maker.tie))
                maker.combed(to, np.concatenate((edge, parting)) * (side, 1.0, 1.0))
                maker.tail(to, f"hair_tail_{letter}", 0.24)
        else:
            to = _way(math.radians(108.0 - 80.0 * maker.tie), math.pi)
            turns = np.radians(np.linspace(-180.0, 180.0, maker.share(0.5, 24), endpoint=False))
            maker.combed(to, _way(head.hairline(turns) - 0.02, turns))
            if style == "PONYTAIL":
                maker.tail(to, "hair_tail", 0.40)
            else:
                maker.bun(to)
    if bangs != "NONE":
        maker.bangs(bangs, tied=style not in ("LOOSE", "SHORT"))
        maker.beside()
