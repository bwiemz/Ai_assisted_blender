# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
What hand-drawn strokes mean (``agent.pointing``): circles, arrows, lines, crosses, scribbles and
writing, told apart by their shape on the screen. Numbers only: points are pixels, n x 2.
"""

from __future__ import annotations

__all__ = ("Mark", "inside", "marks", "resampled")

import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

Floats = npt.NDArray[np.float64]
Bools = npt.NDArray[np.bool_]

_DOT = 8.0  # pixels: a stroke smaller than this is a dot
_COUNT = 64  # the points a stroke is judged by


@dataclass(frozen=True)
class Mark:
    """One or more strokes that mean one thing."""

    #: CIRCLE, ARROW, LINE, CROSS, SCRIBBLE, CURVE, DOT or WRITING.
    kind: str
    #: Which strokes it is, in the order given.
    strokes: tuple[int, ...]
    #: What it goes round or covers, a closed outline (CIRCLE, CROSS, SCRIBBLE, WRITING), else None.
    outline: Floats | None = None
    #: The way it goes, tail to tip (ARROW, LINE, CURVE, DOT), else None.
    path: Floats | None = None


def resampled(points: Floats, count: int = _COUNT) -> Floats:
    """``count`` points evenly along a stroke."""
    steps = np.linalg.norm(np.diff(points, axis=0), axis=1)
    along = np.concatenate(([0.0], np.cumsum(steps)))
    if along[-1] <= 0.0:
        return np.repeat(points[:1], count, axis=0)
    at = np.linspace(0.0, along[-1], count)
    return np.column_stack([np.interp(at, along, points[:, k]) for k in range(points.shape[1])])


def _length(points: Floats) -> float:
    return float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())


def _reach(points: Floats) -> float:
    """The diagonal of the points' bounds."""
    return float(np.linalg.norm(points.max(axis=0) - points.min(axis=0)))


def _area(outline: Floats) -> float:
    x, y = outline[:, 0], outline[:, 1]
    return abs(0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)))


def _hull(points: Floats) -> Floats:
    """The convex outline round points (Andrew's monotone chain)."""
    ordered = np.unique(points, axis=0)
    if len(ordered) < 3:
        return ordered

    def half(way: Floats) -> list[Floats]:
        chain: list[Floats] = []
        for point in way:
            while len(chain) > 1:
                a, b = chain[-1] - chain[-2], point - chain[-2]
                if a[0] * b[1] - a[1] * b[0] > 0.0:
                    break
                _ = chain.pop()
            chain.append(point)
        return chain[:-1]

    return np.array(half(ordered) + half(ordered[::-1]))


def inside(points: Floats, outline: Floats) -> Bools:
    """Which points an outline goes round (even-odd)."""
    result = np.zeros(len(points), dtype=np.bool_)
    x, y = points[:, 0], points[:, 1]
    for a, b in zip(outline, np.roll(outline, -1, axis=0), strict=True):
        if a[1] == b[1]:
            continue
        spans = (a[1] > y) != (b[1] > y)
        result ^= spans & (x < a[0] + (y - a[1]) * (b[0] - a[0]) / (b[1] - a[1]))
    return result


def _loop(p: Floats) -> Floats | None:
    """The closed part of a stroke whose ends about meet, else None: people overshoot, or stop short."""
    third = len(p) * 35 // 100
    gaps = np.linalg.norm(p[:third, None] - p[None, -third:], axis=2)
    i, j = np.unravel_index(int(gaps.argmin()), gaps.shape)
    start, end = int(i), len(p) - third + int(j)
    ends = float(np.linalg.norm(p[0] - p[-1]))
    if ends < 1.6 * gaps[i, j] + 1e-9:  # no better inside: keep all of it
        start, end = 0, len(p) - 1
    loop = p[start:end + 1]
    around = _length(loop) + float(np.linalg.norm(loop[0] - loop[-1]))
    if np.linalg.norm(loop[0] - loop[-1]) > 0.3 * _reach(loop) or _length(loop) < 0.55 * _length(p):
        return None
    return loop if 4.0 * math.pi * _area(loop) / max(around * around, 1e-9) > 0.3 else None


def _arrow(p: Floats) -> int | None:
    """Where the tip is of an arrow drawn in one stroke: straight there, then a head by the tip."""
    far = np.linalg.norm(p - p[0], axis=1)
    tip = int(np.argmax(far >= 0.97 * far.max()))  # the first time it gets there
    tip += int(far[tip:min(tip + 4, len(p))].argmax())
    if tip < 0.45 * len(p) or tip > 0.93 * len(p):
        return None
    shaft = _length(p[:tip + 1])
    head = np.linalg.norm(p[tip:] - p[tip], axis=1)
    if far[tip] < 0.9 * shaft or head.max() > 0.5 * shaft or head.max() < 0.08 * shaft:
        return None
    return tip


def _alone(points: Floats) -> Mark:
    """What one stroke is by itself."""
    if _reach(points) < _DOT:
        return Mark("DOT", (0,), path=points.mean(axis=0, keepdims=True))
    p = resampled(points)
    length, chord = _length(p), float(np.linalg.norm(p[-1] - p[0]))
    if chord > 0.92 * length:
        return Mark("LINE", (0,), path=p)
    loop = _loop(p)
    if loop is not None:
        return Mark("CIRCLE", (0,), outline=loop)
    tip = _arrow(p)
    if tip is not None:
        return Mark("ARROW", (0,), path=p[:tip + 1])
    if length > 3.2 * _reach(p):
        return Mark("SCRIBBLE", (0,), outline=_hull(p))
    return Mark("CURVE", (0,), path=p)


def _is_head(shaft: Floats, tip: Floats, back: Floats, small: Floats) -> bool:
    """Whether a small stroke is (one side of) the head at the end of a shaft; ``back`` points along it."""
    long = _length(shaft)
    away = small - tip
    far = np.linalg.norm(away, axis=1)
    return bool(_length(small) < 1.1 * long and far.max() < 0.55 * long and far.min() < max(0.1 * long, 6.0)
                and float(away[int(far.argmax())] @ back) > 0.1 * float(far.max()))


def _crossing(a: Floats, b: Floats) -> bool:
    """Whether two straight strokes cross near their middles."""
    da, db = a[-1] - a[0], b[-1] - b[0]
    la, lb = float(np.linalg.norm(da)), float(np.linalg.norm(db))
    turn = float(da[0] * db[1] - da[1] * db[0]) / (la * lb)
    if abs(turn) < 0.5 or max(la, lb) > 2.5 * min(la, lb):
        return False
    gap = b[0] - a[0]
    s = float(gap[0] * db[1] - gap[1] * db[0]) / (turn * la * lb)
    t = float(gap[0] * da[1] - gap[1] * da[0]) / (turn * la * lb)
    return 0.2 < s < 0.8 and 0.2 < t < 0.8


def _writing(strokes: Sequence[Floats], singles: Sequence[Mark], free: Sequence[int], view: float) -> list[list[int]]:
    """Groups of small strokes side by side, as letters are."""
    small = [k for k in free if singles[k].kind != "DOT" and _reach(strokes[k]) < 0.12 * view]
    group = {k: k for k in small}
    boxes = {k: (strokes[k].min(axis=0), strokes[k].max(axis=0)) for k in small}

    def root(k: int) -> int:
        while group[k] != k:
            k = group[k]
        return k

    for a, b in itertools.combinations(small, 2):
        (low_a, high_a), (low_b, high_b) = boxes[a], boxes[b]
        apart = np.maximum(np.maximum(low_a - high_b, low_b - high_a), 0.0)
        tall = max(float(high_a[1] - low_a[1]), float(high_b[1] - low_b[1]), 6.0)
        if apart[0] < 0.9 * tall and apart[1] < 0.6 * tall:
            group[root(a)] = root(b)
    found: dict[int, list[int]] = {}
    for k in small:
        found.setdefault(root(k), []).append(k)
    return [sorted(members) for members in found.values()
            if len(members) > 2 and {singles[k].kind for k in members} != {"CIRCLE"}]


def marks(strokes: Sequence[Floats], view: float) -> list[Mark]:
    """
    What strokes mean, in the order they were drawn.

    :param strokes: Each one's points on the screen, n x 2 (one point or more).
    :param view: The diagonal of the view in pixels: letters are small in it.
    """
    singles = [_alone(np.asarray(points, dtype=np.float64)) for points in strokes]
    used: set[int] = set()
    found: list[Mark] = []

    words = _writing(strokes, singles, range(len(strokes)), view)
    letters = {k: len(members) for members in words for k in members}

    # A shaft and the head drawn after it (Blender's own arrows are three strokes too).
    order = sorted((k for k, mark in enumerate(singles) if mark.kind in ("LINE", "CURVE")),
                   key=lambda k: -_length(strokes[k]))
    for k in order:
        path = singles[k].path
        if k in used or path is None:
            continue
        for shaft in (path, path[::-1]):
            tip = shaft[-1]
            back = shaft[-max(2, len(shaft) // 4)] - tip
            back /= max(float(np.linalg.norm(back)), 1e-9)
            heads = [j for j in range(len(strokes)) if j != k and j not in used and singles[j].kind in ("LINE", "CURVE")
                     and _length(strokes[j]) < 0.8 * _length(shaft) and _is_head(shaft, tip, back, strokes[j])]
            if letters.get(k, 0) > 1 + len(heads):  # a stroke of a letter, among others
                continue
            if heads and (len(heads) > 1 or singles[heads[0]].kind == "CURVE") and len(heads) < 4:
                found.append(Mark("ARROW", tuple(sorted((k, *heads))), path=shaft))
                used.update((k, *heads))
                break

    for members in _writing(strokes, singles, [k for k in range(len(strokes)) if k not in used], view):
        every = np.concatenate([strokes[k] for k in members])
        low, high = every.min(axis=0), every.max(axis=0)
        found.append(Mark("WRITING", tuple(members), outline=np.array([low, (high[0], low[1]), high, (low[0], high[1])])))
        used.update(members)

    lines = [k for k, mark in enumerate(singles) if mark.kind == "LINE" and k not in used]
    for a, b in itertools.combinations(lines, 2):
        if a not in used and b not in used and _crossing(strokes[a][[0, -1]], strokes[b][[0, -1]]):
            found.append(Mark("CROSS", (a, b), outline=_hull(np.concatenate([strokes[a], strokes[b]]))))
            used.update((a, b))

    found += [Mark(mark.kind, (k,), mark.outline, mark.path) for k, mark in enumerate(singles) if k not in used]
    return sorted(found, key=lambda mark: mark.strokes[0])
