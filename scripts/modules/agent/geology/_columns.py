# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
Basalt columns: lava that shrank as it cooled and split into upright, mostly six-sided pillars, broken off at different
heights. Each is a prism of its own, so their edges are true and cost few faces.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
import numpy.typing as npt

from ._forms import Wear
from ._rock import Floats, Ints, Skin

__all__ = ("columns",)

#: How far apart the columns' middles are, metres, at size 1.
_APART = 0.72


def _cells(points: Floats, apart: float) -> list[Floats]:
    """The cell of each point: the ground nearer to it than to any other, as a polygon counter-clockwise."""
    reach = 2.6 * apart
    order = np.argsort(points[:, 0])
    ranked = points[order, 0]
    square = apart * np.array(((-1.3, -1.3), (1.3, -1.3), (1.3, 1.3), (-1.3, 1.3)))
    found: list[Floats] = []
    for point in points:
        first, last = np.searchsorted(ranked, (point[0] - reach, point[0] + reach))
        near = points[order[first:last]] - point
        far = np.hypot(near[:, 0], near[:, 1])
        near = near[(far > 1e-9) & (far < reach)]
        polygon = square
        for other in near[np.argsort(np.hypot(near[:, 0], near[:, 1]))]:
            side = polygon @ other - 0.5 * float(other @ other)
            if (side <= 0.0).all():
                continue
            kept: list[Floats] = []
            for k in range(len(polygon)):
                a, b = polygon[k - 1], polygon[k]
                if (side[k - 1] <= 0.0) != (side[k] <= 0.0):
                    kept.append(a + (b - a) * (side[k - 1] / (side[k - 1] - side[k])))
                if side[k] <= 0.0:
                    kept.append(b)
            polygon = np.array(kept)
        # Corners that all but meet are one.
        gap = np.linalg.norm(polygon - np.roll(polygon, 1, axis=0), axis=1)
        polygon = polygon[gap > 0.12 * apart] if (gap > 0.12 * apart).sum() >= 3 else polygon
        found.append(polygon + point)
    return found


def columns(rng: np.random.Generator, wear: Wear, detail: float, ground: Callable[[Floats], Floats] | None = None) -> Skin:
    """
    A field of columns, tall at the back (+Y) and stepping down to the front, as at the Giant's Causeway.

    :param ground: How high the ground is at places; by default 0.

    The skin's ``tone`` is each column's own; its ``hollow`` is how deep between others a place is.
    """
    s = wear.size
    apart = _APART * math.sqrt(s)  # larger is more of them, and only somewhat thicker
    wide, deep, high = 8.5 * s, 6.5 * s, 9.0 * s
    # Farther out than they stand, as a cell with none beyond it runs out wide.
    rows, across = math.ceil(1.5 * deep / (0.866 * apart)), math.ceil(1.5 * wide / apart)
    i, j = np.meshgrid(np.arange(-across, across + 1), np.arange(-rows, rows + 1))
    points = np.stack(((i + 0.5 * (j % 2)).ravel() * apart, j.ravel() * 0.866 * apart), axis=1)
    points = points + rng.normal(0.0, 0.13 * apart, points.shape)
    turn = np.arctan2(points[:, 1] / deep, points[:, 0] / wide)
    edge = 1.0 + sum(rng.normal(0.0, 0.1) * np.cos(k * turn + rng.uniform(0.0, 6.3)) for k in (2, 3, 5))
    out = np.hypot(points[:, 0] / wide, points[:, 1] / deep) / edge
    there = out < 1.0
    cells = _cells(points, apart)
    # Tall behind, low before, in clumps that broke at the same joint.
    back = np.clip(0.5 + 0.5 * points[:, 1] / deep, 0.0, 1.0)
    clumps = np.zeros(len(points))
    for _ in range(9):
        middle = rng.uniform(-1.0, 1.0, 2) * (wide, deep)
        clumps += rng.normal(0.0, 1.0) * np.exp(-((points - middle) ** 2).sum(axis=1) / (0.26 * wide) ** 2)
    rise = back ** 2.1 * np.sqrt(np.clip(1.0 - out ** 3, 0.0, 1.0))
    height = high * (0.05 + 0.95 * rise) * (1.0 + 0.16 * clumps) + wear.of(0.12, 0.45) * apart * rng.normal(0.0, 1.0, len(points))
    joint = 0.42 * apart
    height = np.maximum(np.round(height / joint) * joint + rng.normal(0.0, 0.03 * apart, len(points)), 0.15 * apart)
    floor = np.zeros(len(points)) if ground is None else ground(points)
    there &= height > floor - 0.05 * apart
    lean = np.array((rng.normal(0.0, 0.035), rng.uniform(0.0, 0.09)))  # they all lean one way
    gap, bevel = 0.022 * apart, wear.of(0.03, 0.085) * apart
    places: list[Floats] = []
    faces: list[Ints] = []
    tones: list[Floats] = []
    hollows: list[Floats] = []
    start = 0
    near = _lowest_beside(points, np.maximum(height, floor), floor, there, 1.45 * apart)
    for k in np.flatnonzero(there).tolist():
        middle, tall = points[k], float(height[k])
        ring = cells[k] - middle
        sides = len(ring)
        away: Floats = np.hypot(ring[:, 0], ring[:, 1])[:, None]
        ring = ring * np.maximum(1.0 - gap / away, 0.5)
        # Only what shows: from under the lowest neighbour's top up, cut across at the joints.
        low = min(float(near[k]), tall) - 0.6 * apart
        count = max(1, min(40, round((tall - bevel - low) / (1.7 * apart) * min(detail, 1.5))))
        levels = np.linspace(low, tall - bevel, count + 1)
        rings = [np.concatenate((ring * (1.0 + rng.normal(0.0, 0.012)), np.full((sides, 1), level)), axis=1) for level in levels]
        rings.append(np.concatenate((ring * (1.0 - bevel / away), np.full((sides, 1), tall)), axis=1))
        rings[-1][:, 2] += rng.normal(0.0, 0.05, 2) @ ring.T  # not quite level
        dish = float(rng.normal(-0.02, 0.035)) * apart
        body = np.concatenate((*rings, [[0.0, 0.0, tall + dish]], [[0.0, 0.0, low]]))
        body[:, :2] += middle + lean * body[:, 2:]
        index = np.arange(len(rings) * sides).reshape(-1, sides) + start
        beside = np.roll(index, -1, axis=1)
        quads = np.stack((index[:-1], beside[:-1], beside[1:], index[1:]), axis=-1).reshape(-1, 4)
        cap, base = start + len(body) - 2, start + len(body) - 1
        top = np.stack((index[-1], beside[-1], np.full(sides, cap), np.full(sides, -1)), axis=-1)
        bottom = np.stack((beside[0], index[0], np.full(sides, base), np.full(sides, -1)), axis=-1)
        faces.append(np.concatenate((quads, top, bottom)).astype(np.int32))
        places.append(body)
        tones.append(np.full(len(body), float(rng.random())))
        # Dark down between them, light on the broken edges.
        depth = np.clip((tall - body[:, 2]) / (2.5 * apart), 0.0, 1.0) * 0.4 - 0.1
        depth[(len(rings) - 1) * sides:len(rings) * sides] = -0.45
        hollows.append(depth)
        start += len(body)
    return Skin(np.concatenate(places), np.concatenate(faces), np.concatenate(tones), np.concatenate(hollows))


def _lowest_beside(points: Floats, height: Floats, floor: Floats, there: npt.NDArray[np.bool_], reach: float) -> Floats:
    """How high the lowest column beside each is, or the ground where none is."""
    found = np.empty(len(points))
    for k, point in enumerate(points):
        beside = np.hypot(*(points - point).T) < reach
        found[k] = float(np.where(there[beside], height[beside], floor[beside]).min())
    return found
