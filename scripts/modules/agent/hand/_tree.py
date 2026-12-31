# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
The step of ``agent.hand.do`` that grows broad trees and bushes.

A broad tree is read by its clumps: ten or so masses of leaves, of very unlike size, each at the end of a limb, with sky and wood
between them. Each is light on top and dark beneath, whatever its single leaves do; so the leaves take their light from the clump
they grow on. Its outline is what tells leaves from moss: small twigs of leaves stand out of it all round. Behind the leaves every
clump has a dark body, or a tree far off is a sieve.
"""

from __future__ import annotations

__all__ = ("tree",)

import math
from typing import Any, cast

import numpy as np

from .._numbers import number, shown, whole
from ._growing import (
    TALL,
    UP,
    Floats,
    Grown,
    dot,
    four_colours,
    planted,
    stand,
    sticks,
    unit,
)
from ._noise import noise_at
from ._work import Work, check_colour

KINDS = ("BROAD", "BUSH")
#: From the dark within to the light tips.
COLOURS: dict[str, tuple[str, str, str, str]] = {
    "GREEN": ("#28483c", "#47743f", "#85a548", "#d3cf6c"),
    "OLIVE": ("#2f4032", "#5a6b36", "#96944a", "#d8b964"),
    "AUTUMN": ("#6a3a30", "#b0603a", "#dc944a", "#f4cd7a"),
    "BLOSSOM": ("#7d5672", "#c98ba0", "#eeb6b8", "#ffe0d2"),
}
_SHINES = 1.5  # metres of a tree 12 metres high that the sun shines into its leaves
_LEAF = np.array(((0.0, 0.0, 0.0), (0.42, 0.3, 0.05), (1.0, 0.0, -0.08), (0.42, -0.3, 0.05)))  # along it, across it, off its face


def tree(work: Work, *, at: object, tall: object = 300, kind: str = "BROAD", wide: float | None = None, clumps: int = 12, bend: float = 0.0,
         bare: float | None = None, colours: object = "GREEN", bark: object = "#6d5a50", detail: object = "AUTO", on: str | None = None,
         name: str | None = None, seed: int = 0) -> dict[str, Any]:
    """Grow broad trees or bushes where the points are: each one of its own."""
    sort = str(kind).upper()
    if sort not in KINDS:
        raise ValueError(f"kind must be one of {', '.join(KINDS)}, not {shown(kind)}")
    bush = sort == "BUSH"
    across = number(1.7 if bush else 0.95, "wide", low=0.2, high=4.0) if wide is None else number(wide, "wide", low=0.2, high=4.0)
    masses = whole(clumps, "clumps", low=3, high=40)
    blown = number(bend, "bend", low=-1.0, high=1.0)
    trunk = 0.0 if bush else 0.3 if bare is None else number(bare, "bare", low=0.05, high=0.7)
    chance = whole(seed, "seed", low=0, high=10**6)
    called = ("Bush" if bush else "Tree") if name is None else name
    ramp, wood = four_colours(colours, COLOURS), check_colour(bark, "bark")
    right = work.view.view_to_world[:3, 0]
    right = unit(right * np.array((1.0, 1.0, 0.0)) + 1e-9)
    made: list[str] = []
    metres: list[float] = []
    faces = 0
    for k, spot in enumerate(stand(work, at, tall, detail, called, on)):
        rng = np.random.default_rng(chance + 7919 * k)
        grown = _grown(rng, across, masses, trunk, blown * right, spot.detail)
        top = max(float(entry[:, 2].max()) for entry in grown.places)  # its leaves stand out over its clumps
        obj = planted(work, called, grown, spot.height / top, spot.place, ramp, wood)
        made.append(obj.name)
        metres.append(float(f"{spot.height:.3g}"))
        faces += len(cast(Any, obj.data).polygons)
    return {"made": made, "metres": metres, "faces": faces}


def _clumps(rng: np.random.Generator, across: float, masses: int, trunk: float) -> tuple[Floats, Floats]:
    """The middles of the clumps and their half widths: a dome on top, a shelf to one side, a low arm to the other, and what is between."""
    high = TALL * (1.0 - trunk)
    half = 0.5 * TALL * across
    turn = rng.uniform(0.0, 2.0 * math.pi)
    low = TALL * trunk
    # Sizes that differ: a few great ones and many a third of them.
    share = np.sort(rng.uniform(0.0, 1.0, masses) ** 1.5)[::-1]
    body = min(high, 1.5 * half)
    size = (0.15 + 0.13 * share) * body * (12.0 / masses) ** 0.3 * (1.0 if trunk > 0.0 else 1.25)
    size[0] = max(size[0], 0.3 * body)
    middles, sizes = np.empty((0, 3)), np.empty(0)
    given = [np.array((0.0, 0.0, low + high - 0.74 * size[0]))]
    if masses > 3 and trunk > 0.0:
        for angle, height in ((turn, 0.42), (turn + math.pi + rng.uniform(-0.5, 0.5), 0.2)):
            given.append(np.array((0.8 * half * math.cos(angle), 0.8 * half * math.sin(angle), low + height * high)))
    for k in range(masses):
        if k < len(given):
            best = given[k]
        else:
            # Of some places in the crown the one that stands best clear of those there are, and still leans on one of them.
            angle, up = rng.uniform(0.0, 2.0 * math.pi, 40), rng.uniform(0.02, 0.86, 40)
            reach = half * np.sqrt(np.clip(1.0 - (2.0 * np.maximum(up - 0.36, 0.0) / 1.3) ** 2, 0.05, 1.0)) * rng.uniform(0.35, 1.0, 40)
            reach = np.minimum(reach, half - 0.6 * size[k])
            spots = np.column_stack([reach * np.cos(angle), reach * np.sin(angle), low + up * high])
            gap = np.linalg.norm(spots[:, None] - middles[None], axis=2) / (sizes[None] + size[k])
            nearest = gap.min(axis=1)
            best = spots[int(np.argmin(np.abs(nearest - (rng.uniform(0.78, 1.02) if trunk > 0.0 else rng.uniform(0.6, 0.85)))))]
        best = np.array(best)
        best[2] = max(best[2], (0.3 if trunk <= 0.0 else 0.6) * size[k] + (0.0 if trunk <= 0.0 else 0.7 * low))
        middles, sizes = np.vstack([middles, best]), np.append(sizes, size[k])
    if trunk <= 0.0:
        # A bush has no air beneath it: what nothing carries comes down to the ground.
        for k in range(1, masses):
            beside = np.linalg.norm(middles[:, :2] - middles[k, :2], axis=1)
            if not ((middles[:, 2] < middles[k, 2] - 0.2 * size[k]) & (beside < 0.75 * sizes)).any():
                middles[k, 2] = min(middles[k, 2], 0.42 * size[k])
    return middles, sizes


def _grown(rng: np.random.Generator, across: float, masses: int, trunk: float, blown: Floats, detail: int) -> Grown:
    """One tree 12 metres high, its foot at the origin; ``blown``: which way the wind has bent it, and how far."""
    grown = Grown()
    middles, sizes = _clumps(rng, across, masses, trunk)
    force = float(np.linalg.norm(blown))
    if force > 0.0:
        # Bent by the wind of many years: the higher, the farther over, and the clumps lie flat like shelves.
        middles = middles + blown[None] * (0.55 * TALL * (middles[:, 2] / TALL) ** 1.4)[:, None]
        middles[:, 2] *= 1.0 - 0.16 * force
    flat = np.array((1.0, 1.0, 0.72 - 0.2 * force))
    if trunk > 0.0:
        _wood(grown, rng, middles, sizes, trunk, blown, detail)
    # Each clump is a ball with others that stand out of it.
    balls, radii, of = [], [], []
    for k, (middle, size) in enumerate(zip(middles, sizes, strict=True)):
        many = 9 if detail else 5
        way = unit(rng.normal(size=(many, 3)) + 0.35 * UP)
        part = np.where(np.arange(many) % 4 == 0, 0.62, 0.42) * rng.uniform(0.85, 1.15, many)
        balls.append(np.vstack([middle, middle + way * flat * (0.72 * size)]))
        radii.append(np.append(0.74, part) * size)
        of.append(np.full(many + 1, k))
    ball, radius, clump = np.concatenate(balls), np.concatenate(radii), np.concatenate(of)
    _bodies(grown, ball, radius, flat, middles[clump], rng)
    # The leaves, as twigs of a few, all over what shows of the balls.
    leaf = (0.56, 0.34, 0.24)[detail] * (1.0 if trunk > 0.0 else 0.92)
    area = 4.0 * math.pi * radius ** 2 * 0.85
    want = area * (1.35, 1.6, 1.7)[detail] / leaf ** 2
    which = np.repeat(np.arange(len(ball)), rng.poisson(want))
    way = unit(rng.normal(size=(len(which), 3)))
    spots = ball[which] + way * flat * radius[which][:, None]
    free = np.ones(len(which), dtype=np.bool_)
    for k in range(len(ball)):
        inside = np.linalg.norm((spots - ball[k]) / flat, axis=1) < 0.93 * radius[k]
        free &= ~(inside & (which != k))
    free &= spots[:, 2] > -0.1 * TALL if trunk <= 0.0 else spots[:, 2] > 0.55 * trunk * TALL
    which, way, spots = which[free], way[free], spots[free]
    _twigs(grown, rng, spots, way, unit((spots - middles[clump[which]]) / flat), (spots[:, 2] - middles[clump[which], 2]) / (sizes[clump[which]] * flat[2]),
           np.clip(spots[:, 2] / TALL, 0.0, 1.0), leaf, 5 if detail else 4, rng.uniform(0.88, 1.12, len(middles))[clump[which]])
    if detail == 0:
        grown.through = [0.4 * through for through in grown.through]
    return grown


def _bodies(grown: Grown, ball: Floats, radius: Floats, flat: Floats, middle: Floats, rng: np.random.Generator) -> None:
    """The dark within: a rough ball in each, a little smaller than its leaves reach."""
    rings, sides = 5, 9
    up = np.cos(math.pi * np.arange(1, rings + 1) / (rings + 1))
    turn = 2.0 * math.pi * (np.arange(sides)[None] + 0.5 * (np.arange(rings) % 2)[:, None]) / sides
    around = np.sqrt(1.0 - up ** 2)[:, None]
    shell = np.concatenate([[(0.0, 0.0, 1.0)], np.stack([np.cos(turn) * around, np.sin(turn) * around, np.broadcast_to(up[:, None], turn.shape)], axis=2).reshape(-1, 3), [(0.0, 0.0, -1.0)]])
    last = len(shell) - 1
    table = [[0, 1 + j, 1 + (j + 1) % sides] for j in range(sides)] + [[last, last - sides + (j + 1) % sides, last - sides + j] for j in range(sides)]
    for i in range(rings - 1):
        for j in range(sides):
            a, b = 1 + i * sides + j, 1 + i * sides + (j + 1) % sides
            table += [[a, a + sides, b], [b, a + sides, b + sides]]
    rough = rng.uniform(0.8, 0.97, (len(ball), len(shell), 1))
    places = ball[:, None] + shell[None] * flat * radius[:, None, None] * rough
    places[..., 2] = np.maximum(places[..., 2], -0.12 * TALL)
    out = unit((places - middle[:, None]) / flat)
    light = np.clip(0.2 + 0.24 * out[..., 2], 0.02, 0.45)
    grown.put(places, (np.arange(len(ball)) * len(shell))[:, None, None] + np.array(table), light, 0.92, unit(out + 0.3 * UP), 0.35 * _SHINES * np.ones(light.shape))


def _twigs(grown: Grown, rng: np.random.Generator, spots: Floats, way: Floats, out: Floats, high: Floats, level: Floats, leaf: float, leaves: int, tone: Floats) -> None:
    """A twig of a few pointed leaves at each place: most lie on the crown, every fourth stands out of it."""
    count = len(spots)
    if not count:
        return
    # What stands out comes in tufts, here many and there none: an outline of one depth all along is a clipped hedge's.
    tufted = noise_at(spots / 1.1, int(rng.integers(1 << 30)))
    stands = rng.random(count) < 0.1 + 0.55 * np.clip((tufted - 0.48) / 0.16, 0.0, 1.0)
    spin = rng.uniform(0.0, 2.0 * math.pi, count)
    one = unit(np.cross(way, UP + 1e-3))
    two = np.cross(way, one)
    along = one * np.cos(spin)[:, None] + two * np.sin(spin)[:, None]
    along = unit(along + way * np.where(stands, 1.1, 0.16)[:, None] - UP * np.where(stands, 0.1, 0.22)[:, None])
    face = unit(way - along * dot(way, along)[:, None] + 1e-6)
    aside = np.cross(face, along)
    long = leaf * rng.uniform(0.75, 1.3, count) * np.where(stands, 1.3, 1.0)
    spots = spots + way * (np.where(stands, rng.uniform(0.1, 0.9, count), 0.0) * leaf)[:, None]
    angles = np.linspace(-1.15, 1.15, leaves)
    parts, lights = [], []
    for k, angle in enumerate(angles):
        twist = angle + rng.uniform(-0.18, 0.18, count)
        root = spots + along * (long * 0.55 * (1.0 - abs(angle) / 1.15) * (k % 2))[:, None]
        ahead = along * np.cos(twist)[:, None] + aside * np.sin(twist)[:, None]
        over = np.cross(face, ahead)
        size = (long * (1.0 - 0.22 * abs(angle)) * rng.uniform(0.85, 1.15, count))[:, None, None]
        parts.append(root[:, None] + size * (_LEAF[None, :, :1] * ahead[:, None] + _LEAF[None, :, 1:2] * over[:, None] + _LEAF[None, :, 2:] * face[:, None]))
        lights.append(np.broadcast_to(np.array((0.0, 0.1, 0.2, 0.1)), (count, 4)))
    places = np.stack(parts, axis=1).reshape(count, 4 * leaves, 3)
    # Light on a clump's top and dark beneath it: that, and not the single leaf, is what one sees of a tree.
    upper = np.clip(0.5 + 0.52 * high, 0.0, 1.0)
    own = np.clip(0.06 + 0.6 * upper * upper * (3.0 - 2.0 * upper) + 0.14 * level + rng.normal(0.0, 0.05, count) + np.where(stands, 0.05, 0.0), 0.0, 1.0)
    light = np.clip(own[:, None] + np.stack(lights, axis=1).reshape(count, -1), 0.0, 1.0)
    normals = np.broadcast_to(unit(0.8 * out + 0.25 * way + 0.25 * UP)[:, None], places.shape)
    table = np.arange(4 * leaves).reshape(leaves, 4)
    shade = (tone * rng.uniform(0.94, 1.06, count))[:, None]
    grown.put(places, (np.arange(count) * 4 * leaves)[:, None, None] + table, light, shade, normals, _SHINES * (0.7 + 0.5 * light))


def _wood(grown: Grown, rng: np.random.Generator, middles: Floats, sizes: Floats, trunk: float, blown: Floats, detail: int) -> None:
    """A trunk that is no pole, wide at its foot, and a limb from it into every clump."""
    fork = TALL * (trunk + 0.14)
    lean = np.append(rng.choice((-1.0, 1.0), 2) * rng.uniform(0.03, 0.075, 2), 0.0) * TALL
    top = middles[0] * np.array((0.6, 0.6, 1.0))

    def middle(t: Any) -> Floats:
        """Places on the trunk, ``t`` of its height up."""
        t = np.asarray(t, dtype=np.float64)[..., None]
        return t * top + lean * np.sin(math.pi * np.minimum(t * 1.2, 1.0)) + blown * (0.05 * TALL) * np.sin(math.pi * t)

    rings, sides = ((6, 7), (12, 10), (30, 34))[detail]
    up = np.arange(rings + 1) / rings if detail < 2 else (np.arange(rings + 1) / rings) ** 1.5
    turn, phase = 2.0 * math.pi * np.arange(sides) / sides, rng.uniform(0.0, 2.0 * math.pi)
    axis = middle(up)
    axis[0, 2] = -0.4
    round_ = np.column_stack([np.cos(turn), np.sin(turn), np.zeros(sides)])
    # At its foot it goes out into a few roots.
    roots = 0.55 + 0.9 * np.maximum(np.sin(4.0 * turn + phase + 0.8 * np.sin(turn)), 0.0) ** 1.5
    foot = 1.7 * (np.maximum(1.0 - 7.0 * up, 0.0) ** 2)[:, None] * roots[None]
    wide = 0.027 * TALL * (1.0 - 0.8 * up)[:, None] * (1.0 + foot)
    # Bark: long furrows that run up it, part and join.
    at = np.concatenate([np.broadcast_to(round_[None, :, :2] * 5.0, (rings + 1, sides, 2)), np.broadcast_to(5.0 * up[:, None, None] + 9.0, (rings + 1, sides, 1))], axis=2)
    furrow = np.clip((noise_at(at.reshape(-1, 3), int(rng.integers(1 << 16))).reshape(rings + 1, sides) - 0.3) / 0.4, 0.0, 1.0)
    furrowed = 1.0 + 0.1 * np.sin(3.0 * turn + phase)[None] + 0.16 * (furrow - 0.5)
    table = np.array([[sides * i + j, sides * i + (j + 1) % sides, sides * (i + 1) + (j + 1) % sides, sides * (i + 1) + j] for i in range(rings) for j in range(sides)])
    grown.put(axis[:, None] + round_[None] * (wide * furrowed)[..., None], table, -1e-3 - 0.5 * (1.0 - furrow) ** 1.5, 1.0,
              np.broadcast_to(unit(round_ + 0.15 * UP), (rings + 1, sides, 3)), 0.0)
    if len(middles) < 2:
        return
    ends = middles[1:] - np.array((0.0, 0.0, 0.25)) * sizes[1:, None]
    share = np.clip((fork + 0.35 * (ends[:, 2] - fork) + rng.uniform(-0.03, 0.03, len(ends)) * TALL) / max(float(top[2]), 1e-6), 0.55 * trunk + 0.1, 0.85)
    start = middle(share)
    thick = 0.012 * TALL * (sizes[1:] / sizes.max()) ** 0.5 + 0.004 * TALL
    # Up first and then out: two pieces with a knee.
    knee = start + (ends - start) * np.array((0.42, 0.42, 0.62)) + UP * 0.02 * TALL
    sticks(grown, start, knee, thick, 0.0, 3, thin=0.35)
    sticks(grown, knee, ends, 0.7 * thick, -0.05, 3)

