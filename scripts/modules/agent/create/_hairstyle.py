# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
A head of hair from a few settings: the lines its locks follow, for ``agent.hair.strands``.

Locks start in rings round the crown, run down over the skull, and hang from where it turns under.
Those at the front stop at the fringe's length or are swept aside to leave the face free.
"""

from __future__ import annotations

__all__ = ("locks",)

import math
import random
from collections.abc import Mapping

import numpy as np
import numpy.typing as npt
from mathutils import Vector
from mathutils.bvhtree import BVHTree

Floats = npt.NDArray[np.float64]

_STEP = 0.018  # metres between a line's points
#: The rings the locks start in, inner over outer: degrees from the crown, share of the locks, lift off the skull.
_RINGS = ((62.0, 0.30, 0.004), (38.0, 0.36, 0.010), (4.0, 0.34, 0.017))
_DEEPEST = math.radians(100.0)  # how far down from the crown the skull is measured
_FACE = math.radians(52.0)  # the face's half width, seen from above


def _ease(x: float) -> float:
    x = min(1.0, max(0.0, x))
    return x * x * (3.0 - 2.0 * x)


def locks(co: Floats, faces: list[tuple[int, ...]], marks: Mapping[str, int], *, count: int, length: float,
          fringe: float, wave: float, spread: float, seed: int) -> tuple[list[list[list[float]]], float]:
    """
    The lines a hairstyle's locks follow, in the space of ``co``, root first, and the skull's radius.

    :param co: The body's vertices at rest, z up and facing -y.
    :param marks: Landmark name -> vertex: the ears' tops, the crown, the forehead and an eye's.
    :param count: How many locks, about.
    :param length: How far the longest hang below the crown, in metres.
    :param fringe: 0 sweeps the front aside; 1 lets it hang to the eyes.
    :param wave: 0 to 1: how much the locks wave.
    :param spread: 0 to 1: how far they stand off the head and neck.
    """
    chance = random.Random(seed)
    scale = float(co[marks["crown"], 2] - co[marks["chin"], 2]) / 0.244  # the base's head is 0.244 m tall
    centre: Floats = 0.5 * (co[marks["ear_top_L"]] + co[marks["ear_top_R"]])
    centre = np.array([centre[0], centre[1] + 0.012 * scale, centre[2] + 0.012 * scale])
    radius = float(co[marks["crown"], 2] - centre[2])
    near = np.linalg.norm(co - centre, axis=1) < 2.2 * radius
    skull = BVHTree.FromPolygons(co.tolist(), [face for face in faces if near[face[0]]])
    brow = float(co[marks["eye_top_L"], 2]) + 0.004 * scale

    # How far the skull reaches each way, spread and blurred: hair lies over the ears, not round them.
    rows, columns = 20, 48
    reach = np.empty((rows, columns))
    for i in range(rows):
        for j in range(columns):
            tilt, turn = i * _DEEPEST / (rows - 1), 2.0 * math.pi * j / columns
            way = np.array([math.sin(tilt) * math.sin(turn), -math.sin(tilt) * math.cos(turn), math.cos(tilt)])
            distance = skull.ray_cast(Vector((centre + 3.0 * radius * way).tolist()), Vector((-way).tolist()))[3]
            reach[i, j] = radius if distance is None else 3.0 * radius - distance
    for _ in range(3):
        reach = np.maximum(reach, np.maximum(np.roll(reach, 1, axis=1), np.roll(reach, -1, axis=1)))
        reach[1:-1] = np.maximum(reach[1:-1], np.maximum(reach[:-2], reach[2:]))
    for _ in range(4):
        reach = 0.5 * reach + 0.25 * (np.roll(reach, 1, axis=1) + np.roll(reach, -1, axis=1))
        reach[1:-1] = 0.5 * reach[1:-1] + 0.25 * (reach[:-2] + reach[2:])

    def surface(tilt: float, turn: float) -> Floats:
        """The skull's point ``tilt`` down from the crown, ``turn`` round from the face."""
        i, j = min(tilt / _DEEPEST, 1.0) * (rows - 1), (turn / (2.0 * math.pi) % 1.0) * columns
        i0, j0 = min(int(i), rows - 2), int(j) % columns
        u, v = i - i0, j - int(j)
        row = (1.0 - u) * reach[i0] + u * reach[i0 + 1]
        far = float((1.0 - v) * row[j0] + v * row[(j0 + 1) % columns])
        return centre + far * np.array([math.sin(tilt) * math.sin(turn), -math.sin(tilt) * math.cos(turn), math.cos(tilt)])

    lines: list[list[list[float]]] = []
    for ring, (start, share, lift) in enumerate(_RINGS):
        number = max(6, round(count * share))
        for k in range(number):
            turn = 2.0 * math.pi * (k + 0.5 * (ring % 2) + chance.uniform(-0.18, 0.18)) / number
            turn = (turn + math.pi) % (2.0 * math.pi) - math.pi  # 0 at the face
            front = abs(turn) < _FACE
            swept = front and chance.random() >= fringe * 1.4
            side = math.copysign(1.0, turn) if abs(turn) > 0.06 else chance.choice((-1.0, 1.0))
            hang = length * chance.uniform(0.86, 1.0)
            phase, weight = chance.uniform(0.0, 2.0 * math.pi), chance.uniform(0.7, 1.3)
            tilt, points = math.radians(start * chance.uniform(0.85, 1.15)), []
            off = (lift + 0.012 * spread) * scale
            going = turn
            travelled = 0.0
            # Over the skull, down to where it turns under (the hairline at the face).
            under = math.radians(92.0)
            while tilt < under:
                if swept:  # comb it round to the temple as it comes forward
                    going = turn + (side * (_FACE + 0.35) - turn) * _ease(tilt / math.radians(80.0))
                at = surface(tilt, going)
                out = (at - centre) / max(float(np.linalg.norm(at - centre)), 1e-9)
                # Roots grow out of the scalp; the rest lies ``off`` it.
                points.append(at + out * off * _ease(len(points) / 2.0))
                if len(points) > 1:
                    travelled += float(np.linalg.norm(points[-1] - points[-2]))
                if front and not swept and points[-1][2] < brow + (1.0 - min(1.0, fringe)) * 0.05 * scale:
                    break
                tilt += _STEP * scale / radius
            # Hanging: straight down, easing out.
            last = points[-1]
            flat = np.array([math.sin(going), -math.cos(going), 0.0])
            floor = float(co[marks["crown"], 2]) - hang
            if front and not swept:
                floor = max(floor, brow - (0.35 + 0.35 * chance.random()) * 0.03 * scale * fringe)
            steps = max(0, math.ceil((last[2] - floor) / (_STEP * scale)))
            for step in range(1, steps + 1):
                down = step * _STEP * scale
                points.append(last + np.array([0.0, 0.0, -down]) + flat * (0.10 * spread * down - 0.02 * _ease(down / 0.1)
                                                                          * scale * (1.0 - spread)))
            if wave > 0.0:
                across = np.array([math.cos(going), math.sin(going), 0.0])
                along = 0.0
                for i in range(1, len(points)):
                    along += float(np.linalg.norm(points[i] - points[i - 1]))
                    grown = _ease(along / (0.25 * scale))
                    points[i] = points[i] + wave * grown * weight * 0.022 * scale * (
                        across * math.sin(phase + along * 24.0 / scale) + 0.5 * flat * math.cos(phase + along * 24.0 / scale))
            if len(points) > 2:
                lines.append([point.tolist() for point in points])
    return lines, radius
