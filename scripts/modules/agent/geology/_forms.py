# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
The forms rock wears to: each a rough shape in a volume, with the beds and joints that made it what it is. They stand on
height 0, their middle on the origin.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from ._rock import Beds, Field, Rock, lay_beds

__all__ = ("Build", "Wear", "arch", "butte", "hogback", "hoodoos", "mushroom", "pinnacles", "stack", "tor")

_F = np.float32


@dataclass(frozen=True)
class Wear:
    """
    How a form is to be made.

    :ivar size: Times its own size.
    :ivar old: How far the weather has got, 0 to 1: soft beds worn back, joints opened, edges rounded.
    """

    size: float
    old: float

    def of(self, fresh: float, worn: float) -> float:
        """From one value to another as it wears."""
        return fresh + (worn - fresh) * self.old


Build = Callable[[Rock, Wear], None]


def _hypot(x: Field, y: Field) -> Field:
    return np.sqrt(x * x + y * y)


def _most(*distances: Field) -> Field:
    out = distances[0]
    for each in distances[1:]:
        out = np.maximum(out, each)
    return out


def _mound(rock: Rock, wear: Wear, high: float, wide: float, deep: float) -> None:
    """The low rise a formation stands on. It falls on below the ground, however the ground lies."""
    x, y, z = (axis / _F(wear.size) for axis in rock.axes())
    uneven = 0.33 * min(wide, deep) * wear.size
    out = np.maximum(_hypot(x / _F(wide), y / _F(deep)) + rock.noise((uneven, uneven, 0.0)) * _F(0.09), 0.0)
    top = _F(high + 0.3) * np.exp(-(out ** _F(2.4))) - _F(0.3) - _F(0.5 * min(wide, deep)) * np.maximum(out - _F(0.85), 0.0)
    rock.join((z - top) * _F(0.85 * wear.size), 0.25 * wear.size)


def _lay(rock: Rock, wear: Wear, high: float, thick: float, depth: float, *, even: float = 0.0, dip: float = 0.0) -> Beds:
    """Beds through a whole form, and the soft ones worn back."""
    reach = 0.6 * float(max(rock.body.shape[:2])) * rock.voxel * math.sin(math.radians(dip))
    beds = lay_beds(rock.rng, -reach - 4.0 * wear.size, high + reach + 4.0 * wear.size, thick * math.sqrt(wear.size),
                    even=even, dip=dip, heading=float(rock.rng.uniform(0.0, 360.0)) if dip < 25.0 else 90.0)
    rock.wear_beds(beds, depth * wear.size)
    return beds


def _boulders(rock: Rock, count: int, reach: float, size: float) -> None:
    """Blocks that came down, about the foot: the farther out, the fewer."""
    rng = rock.rng
    _, _, z = rock.axes()
    floor = np.where(rock.body < 0.0, z, -np.inf).max(axis=2)  # how high the rock is over each column
    for _ in range(count):
        turn, out = float(rng.uniform(0.0, 2.0 * math.pi)), reach * float(rng.uniform(0.35, 1.0)) ** 0.7
        at = (out * math.cos(turn), out * math.sin(turn))
        i, j = (int(np.clip(round((at[k] - rock.low[k]) / rock.voxel), 0, rock.body.shape[k] - 1)) for k in range(2))
        lies = float(floor[i, j])
        big = size * float(np.exp(rng.normal(-0.35, 0.45)))
        if lies > 1.2 * big + 0.35 * size:  # on top of the rock, not beside it
            continue
        _block(rock, (*at, max(lies, 0.0) + 0.22 * big), big * rng.uniform(0.6, 1.1, 3), float(rng.uniform(0.0, 180.0)),
               float(rng.uniform(-25.0, 25.0)), 0.25 * big)


def _block(rock: Rock, middle: tuple[float, float, float], half: np.ndarray, turn: float, lean: float, soft: float,
           blend: float = 0.0) -> None:
    """A block of rock with rounded edges, ``half`` as wide each way, turned and leaning."""
    rng = rock.rng
    # Corners knocked off by a few flat faces.
    cuts = rng.normal(0.0, 1.0, (5, 3))
    cuts /= np.linalg.norm(cuts, axis=1, keepdims=True)
    reaches = (np.abs(cuts) @ half * rng.uniform(0.62, 0.95, 5) * (1.0 if soft < 0.35 * min(half) else 1.35)).astype(_F)
    cuts = cuts.astype(_F)
    a, b = math.radians(turn), math.radians(lean)
    ways = (np.array(((math.cos(a), math.sin(a), 0.0), (-math.sin(a), math.cos(a), 0.0), (0.0, 0.0, 1.0)))
            @ np.array(((1.0, 0.0, 0.0), (0.0, math.cos(b), math.sin(b)), (0.0, -math.sin(b), math.cos(b))))).astype(_F)
    inner = np.maximum(half - soft, 0.02).astype(_F)

    def distance(x: Field, y: Field, z: Field) -> Field:
        own = [x * way[0] + y * way[1] + z * way[2] for way in ways]
        off = [np.abs(each) - reach for each, reach in zip(own, inner, strict=True)]
        past = [np.maximum(each, 0.0) for each in off]
        box = np.sqrt(past[0] ** 2 + past[1] ** 2 + past[2] ** 2) + np.minimum(_most(*off), 0.0) - _F(soft)
        return _most(box, *(own[0] * cut[0] + own[1] * cut[1] + own[2] * cut[2] - to
                            for cut, to in zip(cuts, reaches, strict=True))).astype(_F)

    rock.put(middle, float(np.linalg.norm(half)) + soft + blend + 2.0 * rock.voxel, distance, blend)


def _rough(rock: Rock, wear: Wear, size: float, depth: float) -> None:
    """Lumps, large and small."""
    rock.swell(rock.noise(size) * _F(depth) + rock.noise(0.38 * size) * _F(0.42 * depth))
    if 0.13 * size > 2.0 * rock.voxel:
        rock.swell(rock.noise(0.13 * size) * _F(0.16 * depth * (1.0 - 0.5 * wear.old)))


def arch(rock: Rock, wear: Wear) -> None:
    """A fin of rock that the weather broke through."""
    s, rng = wear.size, rock.rng
    x, y, z = (axis / _F(s) for axis in rock.axes())
    high = 12.0 * float(rng.uniform(0.92, 1.08))
    foot = np.exp(-np.maximum(z, 0.0) / _F(2.4))
    bend = rock.noise((9.0 * s, 0.0, 0.0))
    # The hole: high and round above, its feet standing apart. The rock stands about it, wherever it leans.
    wide, tall = wear.of(4.8, 6.0), wear.of(0.66, 0.74) * high
    aside, lean = float(rng.uniform(-0.9, 0.9)), float(rng.uniform(-0.12, 0.12))
    x, half = x - _F(aside) - _F(lean) * z, wide + 5.6
    top = _F(high) * (1.0 - _F(0.24) * (x / _F(half)) ** 2) + _F(0.9) * rock.noise((5.0 * s, 0.0, 0.0))
    top = np.maximum(top, _F(tall + 2.3) * (1.0 - _F(0.16) * (x / _F(half)) ** 2))  # never too thin over it to hold
    thick = _F(2.3) * (_F(1.12) - _F(0.3) * z / _F(high)) + _F(2.2) * foot + _F(0.35) * rock.noise((6.0 * s, 0.0, 5.0 * s))
    ends = np.abs(x) - _F(half) - _F(2.6) * foot + _F(0.26) * z
    rock.join(_most(np.abs(y - bend * _F(0.9)) - thick, z - top, ends) * _F(0.92 * s))
    off = x / _F(wide)
    up = np.where(z > 0.28 * tall, (z - _F(0.28 * tall)) / _F(0.72 * tall), (z - _F(0.28 * tall)) / _F(1.7 * tall))
    rock.carve((_hypot(off, up) - 1.0) * _F(min(wide, 0.72 * tall) * s), 0.8 * s)
    if rng.random() < 0.45:  # a window beside it, where the next one begins
        side = 1.0 if rng.random() < 0.5 else -1.0
        rock.carve((_hypot(x - _F(side * (wide + 3.4)), (z - _F(0.36 * high)) / _F(0.75)) - 1.0) * _F(0.75 * s), 0.3 * s)
    core = rock.body + _F(wear.of(0.5, 0.7) * s)  # what is left of it always holds: one that was worn through fell
    rock.calm_below(1.2 * s)
    _rough(rock, wear, 3.4 * s, 0.34 * s)
    rock.break_up((2.6 * s, 2.6 * s, 0.9 * s), 0.55 * s)
    rock.break_up((0.9 * s, 0.9 * s, 0.4 * s), 0.2 * s)
    _ = _lay(rock, wear, high * s, 1.0, wear.of(0.2, 0.5))
    rock.crack(float(rng.uniform(-12.0, 12.0)), 4.6 * s, wear.of(0.35, 0.6) * s, 0.16 * s)
    rock.join(core, 0.4 * s)
    rock.round_off(wear.of(0.0, 0.2) * s)
    _boulders(rock, 22, 9.5 * s, 0.75 * s)


def hoodoos(rock: Rock, wear: Wear) -> None:
    """Spires in rows, each kept from the rain by the harder rock on its top."""
    s, rng = wear.size, rock.rng
    x, y, z = (axis / _F(s) for axis in rock.axes())
    _mound(rock, wear, 2.6, 10.0, 5.6)
    rock.swell(rock.noise((2.0 * s, 2.4 * s, 0.0)) * _F(0.25 * s))
    spots: list[tuple[float, float]] = []
    for _ in range(400):
        px, py = float(rng.uniform(-8.0, 8.0)), float(rng.normal(0.0, 1.0)) * 1.7
        py += 0.9 * math.sin(0.5 * px)
        if all(math.hypot(px - a, py - b) > 2.7 for a, b in spots):
            spots.append((px, py))
        if len(spots) == 9:
            break
    flutes = np.abs(rock.noise((0.7 * s, 0.7 * s, 4.0 * s))) * _F(-0.3) + rock.noise((1.9 * s, 1.9 * s, 2.6 * s)) * _F(0.34)
    waves = rock.noise((0.0, 0.0, 0.9 * s)) * _F(0.09)  # all have the same waists, bed for bed
    for px, py in spots:
        near = math.exp(-(px / 8.0) ** 2 - (py / 4.0) ** 2)
        tall = (4.4 + 5.6 * near) * float(rng.uniform(0.82, 1.12))
        thick = 0.7 + 0.08 * tall
        lean = rng.uniform(-0.05, 0.05, 2)
        # Squarish, as the joints cut it.
        way = float(rng.uniform(0.0, math.pi / 2.0))
        a, b = x - _F(px) - _F(lean[0]) * z, y - _F(py) - _F(lean[1]) * z
        a, b = a * _F(math.cos(way)) + b * _F(math.sin(way)), b * _F(math.cos(way)) - a * _F(math.sin(way))
        out = (np.abs(a) ** _F(3.0) + np.abs(b * _F(rng.uniform(1.0, 1.35))) ** _F(3.0)) ** _F(1.0 / 3.0)
        wide = _F(thick) * (_F(1.22) - _F(0.52) * np.clip(z / _F(tall), 0.0, 1.0)) + waves * _F(1.0 + 0.6 * wear.old) + flutes
        rock.join(_most(out - wide, z - _F(tall)) * _F(0.9 * s), 0.7 * s)
        cap = thick * float(rng.uniform(0.86, 1.08))
        turn = float(rng.uniform(0.0, 180.0))
        _block(rock, ((px + lean[0] * tall) * s, (py + lean[1] * tall) * s, (tall + 0.15 * cap) * s),
               np.array((cap, 0.85 * cap, 0.5 * cap)) * s, turn, float(rng.uniform(-6.0, 6.0)), 0.2 * cap * s, 0.12 * s)
    rock.calm_below(1.0 * s)
    _rough(rock, wear, 1.6 * s, 0.09 * s)
    rock.break_up((0.9 * s, 0.9 * s, 0.5 * s), 0.22 * s)
    _ = _lay(rock, wear, 11.0 * s, 0.5, wear.of(0.1, 0.27))
    rock.round_off(wear.of(0.0, 0.1) * s)
    _boulders(rock, 16, 8.5 * s, 0.4 * s)


def _mountain(rock: Rock, wear: Wear, wide: float, deep: float, high: float) -> None:
    """A block of beds with cliffs above and what fell from them lying below."""
    s, rng = wear.size, rock.rng
    x, y, z = (axis / _F(s) for axis in rock.axes())
    # Round, but for bays and spurs.
    out = _hypot(x, y * _F(wide / deep))
    turn = np.arctan2(y * _F(wide / deep), x)
    edge = np.zeros_like(turn)
    for times in (2, 3, 5, 7, 11):
        edge += _F(rng.normal(0.0, 0.17 / times**0.75)) * np.cos(times * turn + _F(rng.uniform(0.0, 6.3)))
    past = (out - _F(wide) * (1.0 + edge)) * _F(0.85)
    past = past + rock.noise((0.3 * high * s, 0.3 * high * s, 0.0)) * _F(0.05 * high)
    foot = 0.52 * high
    # The cliff goes back by a step where a softer bed lies.
    step = _F(0.05 * high) * np.clip((z - _F(0.74 * high)) * _F(1.2), 0.0, 1.0)
    top = _F(high) + rock.noise((0.5 * high * s, 0.5 * high * s, 0.0)) * _F(0.012 * high)
    rock.join(_most(past + _F(0.09) * (z - _F(foot)) + step, z - top) * _F(s))
    ribs = np.abs(rock.noise((0.13 * high * s, 0.13 * high * s, 1.6 * high * s)))
    rock.swell((0.42 - ribs) * _F(0.075 * high * s) * np.clip((z - _F(0.42 * high)) / _F(0.1 * high), 0.0, 1.0))
    gullies = np.abs(rock.noise((0.22 * high * s, 0.22 * high * s, 0.0)) + _F(0.4) * rock.noise((0.09 * high * s, 0.09 * high * s, 0.0))) * _F(0.035 * high)
    slope = _F(foot) - np.maximum(past, -0.05 * high) * _F(0.66)
    slope = np.where(slope < 0.25 * foot, _F(0.25 * foot) - (_F(0.25 * foot) - slope) * _F(0.8), slope)  # gentler at the foot
    rock.join((z - slope + gullies) * _F(0.82 * s), 0.02 * high * s)
    rock.calm_below(0.06 * high * s)
    _rough(rock, wear, 0.16 * high * s, 0.011 * high * s)
    cliff = np.clip((z - slope) / _F(0.03 * high), 0.12, 1.0)
    rock.break_up((0.12 * high * s, 0.12 * high * s, 0.055 * high * s), 0.035 * high * s, cliff)
    _ = _lay(rock, wear, high * s, 0.075 * high, wear.of(0.012, 0.032) * high)
    for heading in rng.uniform(0.0, 180.0) + np.array((0.0, 78.0)):
        rock.crack(float(heading), 0.2 * high * s, wear.of(0.02, 0.04) * high * s, 0.012 * high * s)
    rock.round_off(wear.of(0.0, 0.012) * high * s)
    _boulders(rock, 60, 1.35 * wide * s, 0.045 * high * s)


def butte(rock: Rock, wear: Wear) -> None:
    """What is left of a plateau: cliffs all round, on the slope of what fell from them."""
    _mountain(rock, wear, 17.0, 14.0, 44.0)


def mesa(rock: Rock, wear: Wear) -> None:
    """A wide table of rock with cliffs all round."""
    _mountain(rock, wear, 58.0, 42.0, 38.0)


def pinnacles(rock: Rock, wear: Wear) -> None:
    """Towers of limestone that the rain has fluted, their feet cut in where water stood."""
    s, rng = wear.size, rock.rng
    x, y, z = (axis / _F(s) for axis in rock.axes())
    _mound(rock, wear, 1.6, 15.0, 15.0)
    spots: list[tuple[float, float, float]] = []
    for _ in range(400):
        px, py = rng.normal(0.0, 7.0, 2).tolist()
        size = float(rng.uniform(0.55, 1.0)) if spots else 1.15
        if math.hypot(px, py) < 13.0 and all(math.hypot(px - a, py - b) > 3.7 * (size + other) * 0.9 for a, b, other in spots):
            spots.append((px, py, size))
        if len(spots) == 6:
            break
    lumps = rock.noise((5.0 * s, 5.0 * s, 9.0 * s))
    for px, py, size in spots:
        tall, thick = 32.0 * size * float(rng.uniform(0.85, 1.1)), 5.3 * size
        lean = rng.uniform(-0.04, 0.04, 2)
        out = _hypot(x - _F(px) - _F(lean[0]) * z, y - _F(py) - _F(lean[1]) * z)
        part = np.clip(z / _F(tall), 0.0, 1.0)
        wide = _F(thick) * np.sqrt(np.maximum(1.0 - part ** _F(4.6), 0.0)) * (_F(1.08) - _F(0.3) * part)
        wide = wide - _F(wear.of(0.2, 0.75)) * np.exp(-(((z - _F(2.4)) / _F(1.1)) ** 2))  # where the water stood
        rock.join(_most((out - wide - lumps * _F(0.13 * thick)) * _F(0.85), z - _F(tall)) * _F(s), 1.6 * s)
    # Cut by the rain into upright blades, sharp between round grooves.
    rock.calm_below(3.0 * s)
    flutes = np.abs(rock.noise((1.5 * s, 1.5 * s, 12.0 * s)))
    steep = np.clip((z - _F(1.5)) / _F(3.0), 0.0, 1.0)
    rock.swell(-np.sqrt(np.minimum(flutes, _F(1.0))) * _F(wear.of(0.35, 0.8) * s) * steep)
    _rough(rock, wear, 2.6 * s, 0.2 * s)
    rock.break_up((2.4 * s, 2.4 * s, 2.6 * s), 0.6 * s)
    _ = _lay(rock, wear, 38.0 * s, 2.6, wear.of(0.2, 0.5), even=0.4)
    rock.crack(float(rng.uniform(0.0, 180.0)), 5.0 * s, 0.7 * s, 0.22 * s)
    rock.round_off(wear.of(0.0, 0.1) * s)
    _boulders(rock, 24, 14.0 * s, 0.9 * s)


def stack(rock: Rock, wear: Wear) -> None:
    """What the sea left standing off a cliff, cut in where the waves break."""
    s, rng = wear.size, rock.rng
    x, y, z = (axis / _F(s) for axis in rock.axes())
    shelf = _hypot(x, y) + rock.noise((4.0 * s, 4.0 * s, 0.0)) * _F(1.1)
    rock.join(_most((shelf - _F(9.5)) * _F(0.6), z - _F(0.9) + _F(0.16) * shelf) * _F(s))
    lumps = rock.noise((4.5 * s, 4.5 * s, 7.0 * s))
    turn = float(rng.uniform(0.0, 2.0 * math.pi))
    for px, py, tall, thick in ((0.0, 0.0, 20.0 * float(rng.uniform(0.9, 1.1)), 5.0),
                                (8.0 * math.cos(turn), 8.0 * math.sin(turn), float(rng.uniform(4.0, 8.0)), 1.9)):
        way = turn + 0.6
        a = (x - _F(px)) * _F(math.cos(way)) + (y - _F(py)) * _F(math.sin(way))
        b = (y - _F(py)) * _F(math.cos(way)) - (x - _F(px)) * _F(math.sin(way))
        out = _hypot(a / _F(1.18), b * _F(1.12))
        wide = _F(thick) * (_F(1.1) - _F(0.42) * np.clip(z / _F(tall), 0.0, 1.0) ** _F(1.4))
        # The notch at the water, and the foot spreading under it.
        wide = wide - _F(wear.of(0.08, 0.2) * thick) * np.exp(-(((z - _F(2.9)) / _F(1.6)) ** 2)) + _F(0.3 * thick) * np.exp(-np.maximum(z, 0.0) / _F(0.8))
        top = _F(tall) + a * _F(0.16) + rock.noise((2.5 * s, 2.5 * s, 0.0)) * _F(0.05 * tall * 0.4)
        rock.join(_most(out - wide - lumps * _F(0.16 * thick), z - top) * _F(0.88 * s), 0.6 * s)
    rock.calm_below(1.6 * s)
    _rough(rock, wear, 2.6 * s, 0.2 * s)
    rock.break_up((2.8 * s, 2.8 * s, 1.7 * s), 0.5 * s)
    _ = _lay(rock, wear, 24.0 * s, 1.15, wear.of(0.14, 0.36), dip=float(rng.uniform(4.0, 13.0)))
    first = float(rng.uniform(0.0, 180.0))
    rock.crack(first, 3.0 * s, wear.of(0.3, 0.5) * s, 0.14 * s)
    rock.crack(first + 82.0, 3.6 * s, wear.of(0.25, 0.45) * s, 0.14 * s)
    rock.round_off(wear.of(0.0, 0.18) * s)
    _boulders(rock, 26, 8.0 * s, 0.7 * s)


def tor(rock: Rock, wear: Wear) -> None:
    """Granite come apart along its joints into piled, rounded blocks."""
    s, rng = wear.size, rock.rng
    _mound(rock, wear, 1.1, 6.2, 5.4)
    heading = float(rng.uniform(0.0, 180.0))
    turn = math.radians(heading)
    # Joints, near and far apart, both ways; and the sheets it splits in, level all through it.
    lines = [np.cumsum(np.concatenate(([0.0], rng.choice((1.1, 1.5, 2.0, 2.7), count) * rng.uniform(0.9, 1.1, count))))
             for count in (6, 5)]
    lines = [line - 0.5 * line[-1] for line in lines]
    sheets = np.concatenate(([0.0], np.cumsum(rng.choice((0.6, 0.9, 1.3, 1.9), 14) * rng.uniform(0.9, 1.1, 14))))
    middle = [0.5 * (line[1:] + line[:-1]) for line in lines]
    peak = rng.uniform(-0.9, 0.9, 2)
    tall = 7.6 * np.exp(-((middle[0][:, None] - peak[0]) / 4.4) ** 2 - ((middle[1][None, :] - peak[1]) / 3.4) ** 2)
    tall = tall * rng.uniform(0.55, 1.12, tall.shape)
    wide = np.pad(tall, 1)
    beside = np.max([wide[:-2, 1:-1], wide[2:, 1:-1], wide[1:-1, :-2], wide[1:-1, 2:]], axis=0)
    tall = np.minimum(tall, beside + 1.6)  # nothing stands far above all that is round it
    best = np.unravel_index(int(np.argmax(tall)), tall.shape)
    for i, j in np.argwhere(tall > 0.8).tolist():
        size = np.array((lines[0][i + 1] - lines[0][i], lines[1][j + 1] - lines[1][j]))
        level, away, lift = 0, rng.normal(0.0, 0.1, 2), 0.35 + float(rng.uniform(-0.45, 0.05))
        while sheets[level] < tall[i, j] and level < len(sheets) - 2:
            upto = level + (2 if rng.random() < 0.4 else 1)  # not every joint opened
            thick = float(sheets[upto] - sheets[level])
            half = np.array((*(0.55 * size * rng.uniform(0.86, 1.04, 2)), 0.54 * thick))
            away = away + rng.normal(0.0, 0.08, 2)
            a, b = middle[0][i] + away[0], middle[1][j] + away[1]
            _block(rock, ((a * math.cos(turn) - b * math.sin(turn)) * s, (a * math.sin(turn) + b * math.cos(turn)) * s,
                          (lift + float(sheets[level]) + 0.5 * thick) * s), half * s, heading + float(rng.normal(0.0, 6.0)),
                   float(rng.normal(0.0, 3.5)), wear.of(0.25, 0.75) * float(min(half)) * s, 0.08 * s)
            level = upto
        if (i, j) == best and rng.random() < 0.7:  # one that looks about to fall
            big = float(rng.uniform(0.8, 1.1))
            a, b = middle[0][i] + away[0], middle[1][j] + away[1]
            _block(rock, ((a * math.cos(turn) - b * math.sin(turn)) * s, (a * math.sin(turn) + b * math.cos(turn)) * s,
                          (0.3 + float(sheets[level]) + 0.58 * big) * s), np.array((1.3, 0.95, 0.72)) * big * s,
                   float(rng.uniform(0.0, 180.0)), float(rng.uniform(-9.0, 9.0)), 0.65 * big * s, 0.04 * s)
    rock.calm_below(1.0 * s)
    _rough(rock, wear, 1.9 * s, 0.13 * s)
    rock.break_up((1.5 * s, 1.5 * s, 1.2 * s), wear.of(0.22, 0.12) * s)
    rock.round_off(wear.of(0.0, 0.1) * s)
    _boulders(rock, 18, 6.6 * s, 0.75 * s)


def hogback(rock: Rock, wear: Wear) -> None:
    """Beds tilted on end, the hard ones standing up as a row of plates."""
    s, rng = wear.size, rock.rng
    x, _, z = (axis / _F(s) for axis in rock.axes())
    dip = float(rng.uniform(46.0, 62.0))
    beds = lay_beds(rng, -30.0 * s, 30.0 * s, 0.55 * math.sqrt(s), dip=dip, heading=90.0)
    rock.beds = beds
    through = rock.height() / _F(s)
    long = np.clip(1.0 - (np.abs(x) / _F(15.5)) ** _F(2.6), 0.0, 1.0)
    at = -4.4
    while at < 4.6:
        thick, gap = float(rng.uniform(0.8, 1.9)), float(rng.uniform(0.15, 0.7))
        # Each ends above in teeth of its own.
        own = float(rng.uniform(0.45, 1.05)) * math.exp(-((at / 4.2) ** 2))
        way = x + _F(rng.uniform(0.0, 40.0)) + z * _F(rng.uniform(-0.25, 0.25))
        teeth = _F(0.5) * np.abs(((way / _F(rng.uniform(3.6, 6.4))) % 2.0) - 1.0) + _F(0.18) * np.abs(((way / _F(1.9)) % 2.0) - 1.0)
        top = _F(11.0 * own) * (_F(0.5) + teeth) * long - _F(2.5) * (1.0 - long)
        middle = at * math.sin(math.radians(dip))
        rock.join(_most((z - top) * _F(0.6), np.abs(through - _F(middle)) - _F(0.5 * thick)) * _F(s))
        at += thick + gap
    _mound(rock, wear, 1.7, 15.0, 6.0)
    rock.calm_below(1.2 * s)
    _rough(rock, wear, 1.8 * s, 0.1 * s)
    rock.break_up((1.8 * s, 1.2 * s, 1.4 * s), 0.26 * s)
    rock.wear_beds(beds, wear.of(0.05, 0.16) * s)
    rock.crack(0.0, 2.9 * s, wear.of(0.15, 0.32) * s, 0.12 * s)
    rock.round_off(wear.of(0.0, 0.1) * s)
    _boulders(rock, 24, 12.0 * s, 0.55 * s)


def mushroom(rock: Rock, wear: Wear) -> None:
    """A rock that blown sand has cut away at the foot, its hard top left."""
    s, rng = wear.size, rock.rng
    x, y, z = (axis / _F(s) for axis in rock.axes())
    tall = 5.2 * float(rng.uniform(0.9, 1.1))
    neck, cap = wear.of(1.5, 0.85), float(rng.uniform(2.3, 2.7))
    lean = rng.uniform(-0.06, 0.06, 2)
    at = np.clip(z / _F(tall), -0.2, 1.0)
    shape = np.interp(at.ravel(), (-0.2, 0.0, 0.12, 0.3, 0.46, 0.6, 0.72, 0.86, 0.96, 1.0),
                      (3.0, 2.2, 1.65, neck, 1.05 * neck, 0.72 * cap, cap, 0.97 * cap, 0.7 * cap, 0.45 * cap)).astype(_F).reshape(at.shape)
    a, b = x - _F(lean[0]) * z, (y - _F(lean[1]) * z) * _F(float(rng.uniform(1.12, 1.4)))
    out = (np.abs(a) ** _F(2.6) + np.abs(b) ** _F(2.6)) ** _F(1.0 / 2.6)
    lumps = rock.noise((1.9 * s, 1.9 * s, 2.4 * s)) * _F(0.42) + rock.noise((3.4 * s, 3.4 * s, 0.0)) * _F(0.4)
    rock.join(_most((out - shape - lumps) * _F(0.7), z - _F(tall) - lumps) * _F(s))
    _mound(rock, wear, 0.6, 2.9, 2.9)
    rock.calm_below(0.8 * s)
    _rough(rock, wear, 1.0 * s, 0.07 * s)
    rock.break_up((1.2 * s, 1.2 * s, 0.55 * s), 0.34 * s)
    _ = _lay(rock, wear, tall * s, 0.42, wear.of(0.1, 0.24))
    rock.round_off(wear.of(0.0, 0.1) * s)
    _boulders(rock, 7, 4.0 * s, 0.4 * s)
