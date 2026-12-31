# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
The step of ``agent.hand.do`` that grows firs.

What makes a fir read as one is not its needles. There is a trunk one sees between the boughs; the boughs stand apart from each
other, are of unlike lengths and hang; each bears twigs to both its sides, and those end in a few pointed fingers that are light at
their tips and dark where they begin; and behind them is a second, darker layer, so that a bough has a body. A tree that stands near
has twigs with small fans along them, one farther off has the fans alone, and one far away has fewer of them round a dark notched body:
sky that comes through a tree a few dozen pixels high makes a thin yellow fuzz of it, and not a wood.
"""

from __future__ import annotations

__all__ = ("fir",)

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, cast

import bpy
import numpy as np
import numpy.typing as npt

from .._numbers import number, shown, whole
from ._coat import filled, let_through
from ._make import per_point
from ._paint import with_vertices
from ._picture import Paints
from ._work import GROWN, Work, check_colour, path_arg

Floats = npt.NDArray[np.float64]
Ints = npt.NDArray[np.int64]

_TALL = 12.0  # metres: a tree is worked out so high, and then made as high as it is to be
_UP = np.array((0.0, 0.0, 1.0))
_SHINES = 1.7  # metres of that tree the sun shines into its needles
_STOPS = np.array((0.0, 0.45, 0.8, 1.0))  # where along a twig each of its four colours is
#: From how many pixels high on a tree has twigs with small fans, and fans at all.
_NEAR, _FAR = 340.0, 110.0
_MOST = 60  # trees in one step


def fir(work: Work, *, at: object, tall: object = 300, wide: float = 0.34, tiers: int = 19, bare: float = 0.1, hang: float = 0.45,
        detail: object = "AUTO", colours: object = ("#21423a", "#4b7044", "#8b9a4a", "#d8bd62"), bark: object = "#7a6050",
        on: str | None = None, name: str = "Fir", seed: int = 0) -> dict[str, Any]:
    """Grow firs where the points are: each a tree of its own."""
    feet = path_arg(at, "at")[:, :2]
    if len(feet) > _MOST:
        raise ValueError(f"at: {len(feet)} trees are more than {_MOST} in one step: make a few, and 'scatter' those")
    if isinstance(tall, Sequence) and not isinstance(tall, str) and len(tall) != len(feet):
        raise ValueError(f"tall: one height for all, or one for each of the {len(feet)} firs, not {len(tall)}")
    high = per_point(tall, "tall", len(feet), 300.0, low=4.0, high=8000.0)
    across = number(wide, "wide", low=0.05, high=1.5)
    rows = whole(tiers, "tiers", low=4, high=60)
    trunk, droop = number(bare, "bare", low=0.0, high=0.7), number(hang, "hang", low=0.0, high=1.5)
    chance = whole(seed, "seed", low=0, high=10**6)
    if isinstance(detail, str) and detail.upper() != "AUTO" or isinstance(detail, bool):
        raise ValueError(f"detail must be AUTO, 0 (far), 1 or 2 (near), not {shown(detail)}")
    if not isinstance(cast(object, name), str) or not name:
        raise TypeError(f"name must be a name, not {shown(name)}")
    given = list(colours) if isinstance(colours, (list, tuple)) else []
    if len(given) != len(_STOPS):
        raise ValueError(f"colours must be four, from the dark within to the light tips, not {shown(colours)}")
    ramp, wood = np.array([check_colour(entry, "colours") for entry in given]), check_colour(bark, "bark")
    host = None if on is None else work.named(on)
    places, _normals = work.places(feet, host)
    lost = np.flatnonzero(~np.isfinite(places).all(axis=1))
    if len(lost):
        spot = feet[lost[0]]
        raise ValueError(f"at: there is nothing at [{spot[0]:g}, {spot[1]:g}] to stand on" + ("" if host is None else f" of {host.name!r}"))
    depths = work.view.project(places)[1]
    made: list[str] = []
    metres: list[float] = []
    faces = 0
    for k, place in enumerate(places):
        height = float(high[k]) * work.view.pixel_size(float(depths[k]))
        fine = whole(detail, "detail", low=0, high=2) if not isinstance(detail, str) else 2 if high[k] >= _NEAR else 1 if high[k] >= _FAR else 0
        grown = _grown(np.random.default_rng(chance + 7919 * k), 0.5 * _TALL * across, rows, trunk, droop, fine)
        obj = _object(work, name, grown, height / _TALL, place, ramp, wood)
        made.append(obj.name)
        metres.append(float(f"{height:.3g}"))
        faces += len(cast(bpy.types.Mesh, obj.data).polygons)
    return {"made": made, "metres": metres, "faces": faces}


@dataclass(eq=False)
class _Grown:
    """A tree as arrays: faces are given by their corners, one after the other."""

    places: list[Floats]
    corners: list[Ints]
    sizes: list[Ints]
    #: How light each vertex is along the tree's colours; below 0 it is wood, as deep in its furrows as it is below that.
    light: list[Floats]
    #: What the colour is multiplied by.
    shade: list[Floats]
    normals: list[Floats]
    through: list[Floats]
    count: int = 0

    def put(self, places: Floats, faces: Ints, light: Floats, shade: Floats | float, normals: Floats, through: Floats | float) -> None:
        flat = places.reshape(-1, 3)
        self.places.append(flat)
        self.corners.append((faces + self.count).ravel())
        self.sizes.append(np.full(faces.size // faces.shape[-1], faces.shape[-1]))
        self.light.append(np.broadcast_to(light, places.shape[:-1]).ravel())
        self.shade.append(np.broadcast_to(shade, places.shape[:-1]).ravel())
        self.normals.append(normals.reshape(-1, 3))
        self.through.append(np.broadcast_to(through, places.shape[:-1]).ravel())
        self.count += len(flat)


def _unit(ways: Floats) -> Floats:
    return ways / np.maximum(np.linalg.norm(ways, axis=-1, keepdims=True), 1e-9)


def _dot(a: Floats, b: Floats) -> Floats:
    return np.einsum("...k,...k->...", a, b)


@dataclass(eq=False)
class _Twigs:
    """Where twigs begin, and how they go."""

    base: Floats
    ahead: Floats
    aside: Floats
    size: Floats
    tone: Floats
    shade: Floats
    #: Which way is out of the tree there, and how high its bough is.
    out: Floats
    level: Floats


def _fans(tree: _Grown, twigs: _Twigs, fingers: int, lighter: Floats | float, rng: np.random.Generator) -> None:
    """A fan for each twig: a spine that hangs, and flat pointed fingers to both its sides."""
    count = len(twigs.base)
    if not count:
        return
    ahead = _unit(twigs.ahead)
    aside = _unit(twigs.aside - ahead * _dot(twigs.aside, ahead)[:, None])
    over = _unit(np.cross(aside, ahead))
    over = np.where(over[:, [2]] < 0.0, -over, over)
    size = twigs.size

    def spine(t: Any) -> Floats:
        return twigs.base + ahead * (size * t)[:, None] - _UP * (0.3 * size * t * t)[:, None]

    spots: list[Floats] = []
    light: list[Any] = []
    faces: list[list[int]] = []
    one = np.ones(count)
    for j in range(fingers):
        t = 0.06 + 0.84 * j / fingers
        for sign in (-1.0, 1.0):
            long = size * (0.6 - 0.36 * t) * (0.7 + 0.5 * min(1.0, 3.0 * t)) * rng.uniform(0.85, 1.18, count)
            way = _unit(ahead * (0.8 + 0.25 * t) + sign * aside * (0.78 - 0.25 * t) - _UP * rng.uniform(0.12, 0.32, count)[:, None]
                        + over * rng.uniform(-0.12, 0.12, count)[:, None]) * long[:, None]
            a, e = spine(t * one), spine(min(t + 0.156, 1.0) * one)
            tip = 0.5 * (a + e) + way
            lower = 0.35 * a + 0.65 * e + 0.52 * way + 0.1 * long[:, None] * _unit(ahead - 0.2 * sign * aside)
            upper = a + 0.55 * way - 0.05 * long[:, None] * ahead
            first = len(spots)
            spots += [a, upper, tip, lower, e]
            light += [0.12 + 0.35 * t, 0.42 + 0.35 * t, 0.8 + 0.25 * t, 0.45 + 0.35 * t, 0.17 + 0.35 * t]
            faces.append([first + k for k in (range(5) if sign > 0.0 else range(4, -1, -1))])
    a, e = spine(0.8 * one), spine(one)
    long, way = 0.3 * size[:, None], _unit(e - a)
    first = len(spots)
    spots += [a, a + 0.5 * long * way + 0.22 * long * aside, e + 0.45 * long * way, a + 0.5 * long * way - 0.22 * long * aside]
    light += [0.5, 0.75, 1.05, 0.75]
    places = np.stack(spots, axis=1)
    bright = np.clip(np.array(light)[None] * twigs.tone[:, None] + np.reshape(lighter, (-1, 1)), 0.0, 1.0)
    # The whole tree is lit as one body: a twig's face takes the light by where on the tree it is, and little by how it lies.
    lie = (places[..., 2] - twigs.level[:, None]) / size[:, None]
    normals = _unit(0.75 * twigs.out[:, None] + 0.55 * _UP * np.clip(0.9 + lie, -0.35, 1.0)[..., None] + 0.35 * over[:, None])
    starts = (np.arange(count) * len(spots))[:, None, None]
    through = _SHINES * (0.6 + 0.6 * bright)
    before = tree.count
    tree.put(places, starts + np.array(faces), bright, twigs.shade[:, None], normals, through)
    tree.corners.append((starts[:, 0] + first + np.arange(4) + before).ravel())
    tree.sizes.append(np.full(count, 4))


def _sprays(tree: _Grown, twigs: _Twigs, pairs: int, rng: np.random.Generator) -> None:
    """Near ones: a hanging twig with small fans to both its sides, light at its end."""
    ahead = _unit(twigs.ahead)
    aside = _unit(twigs.aside - ahead * _dot(twigs.aside, ahead)[:, None])
    size, count = twigs.size, len(twigs.base)

    def spine(t: Any) -> Floats:
        return twigs.base + ahead * (size * t)[:, None] - _UP * (0.34 * size * t * t)[:, None]

    one = np.ones(count)
    for j in range(pairs):
        t = 0.16 + 0.62 * j / max(pairs - 1, 1)
        for sign in (-1.0, 1.0):
            way = _unit(ahead * (0.62 + 0.3 * t) + sign * aside * (0.85 - 0.25 * t) - _UP * rng.uniform(0.18, 0.43, count)[:, None])
            _fans(tree, _Twigs(spine((t + 0.04 * sign) * one), way, np.cross(_UP, way) + 1e-6, size * (0.56 - 0.26 * t) * rng.uniform(0.8, 1.25, count),
                               twigs.tone * rng.uniform(0.88, 1.12, count), twigs.shade, twigs.out, twigs.level), 4, -0.16 + 0.3 * t, rng)
    _fans(tree, _Twigs(spine(0.74 * one), spine(one) - spine(0.7 * one), aside, 0.42 * size, 1.06 * twigs.tone, twigs.shade, twigs.out, twigs.level), 5, 0.1, rng)


def _sticks(tree: _Grown, start: Floats, end: Floats, thick: Floats, sag: float, steps: int) -> None:
    """Three-sided wood that thins and sags towards its end."""
    way = _unit(end - start)
    one = _unit(np.cross(way, _UP) + 1e-6)
    two, long = np.cross(one, way), np.linalg.norm(end - start, axis=1)
    along = np.linspace(0.0, 1.0, steps + 1)[None, :, None, None]
    round_ = np.radians((0.0, 120.0, 240.0))
    off = one[:, None] * np.cos(round_)[None, :, None] + two[:, None] * np.sin(round_)[None, :, None]
    line = start[:, None, None] + (end - start)[:, None, None] * along - _UP * sag * long[:, None, None, None] * along ** 2
    places = line + off[:, None] * thick[:, None, None, None] * (1.0 - 0.85 * along)
    table = np.array([[3 * i + a, 3 * i + (a + 1) % 3, 3 * i + 3 + (a + 1) % 3, 3 * i + 3 + a] for i in range(steps) for a in range(3)])
    faces = (np.arange(len(start)) * 3 * (steps + 1))[:, None, None] + table
    tree.put(places, faces, np.array(-0.3), 1.0, np.broadcast_to(off[:, None], places.shape), 0.0)


def _grown(rng: np.random.Generator, reach: float, tiers: int, bare: float, droop: float, detail: int) -> _Grown:
    """One tree, 12 metres high, its foot at the origin; ``reach``: how long its boughs are, ``detail``: 2 near, 1, 0 far."""
    tree = _Grown([], [], [], [], [], [], [])
    lean = np.vstack([np.zeros(2), rng.uniform(-0.25, 0.25, (4, 2))])

    def middle(z: Any) -> Floats:
        """The middle of the trunk at heights: no trunk is quite straight."""
        z = np.asarray(z, dtype=np.float64)
        part = np.clip(z / _TALL, 0.0, 1.0) * 4.0
        first = np.minimum(part.astype(np.int64), 3)
        share = part - first
        share = (share * share * (3.0 - 2.0 * share))[..., None]
        return np.concatenate([lean[first] * (1.0 - share) + lean[first + 1] * share, z[..., None]], axis=-1)

    # The trunk, with furrows, and wider at its foot, which goes into the ground.
    rings, sides, turn = 14, 9, 2.0 * math.pi * np.arange(9) / 9.0
    phase, up = rng.uniform(0.0, 2.0 * math.pi), np.arange(rings + 1) / rings
    tall = -0.5 + (0.985 * _TALL + 0.5) * up
    axis = middle(np.maximum(tall, 0.0))
    axis[:, 2] = tall
    wide = 0.021 * _TALL * (1.0 - up) ** 0.85 * (1.0 + 0.9 * np.maximum(1.0 - 9.0 * up, 0.0) ** 2) + 0.012
    round_ = np.column_stack([np.cos(turn), np.sin(turn), np.zeros(sides)])
    furrowed = 1.0 + 0.13 * np.sin(3.0 * turn + phase)[None] + 0.07 * np.sin(5.0 * turn[None] + 4.0 * up[:, None])
    table = np.array([[sides * i + j, sides * i + (j + 1) % sides, sides * (i + 1) + (j + 1) % sides, sides * (i + 1) + j] for i in range(rings) for j in range(sides)])
    tree.put(axis[:, None] + round_[None] * (wide[:, None] * furrowed)[..., None], table, -1e-3 - (0.225 * (1.0 + np.sin(3.0 * turn + phase)))[None], 1.0,
             np.broadcast_to(_unit(round_ + 0.15 * _UP), (rings + 1, sides, 3)), 0.0)

    # The boughs, tier by tier; each is off its tier a little, and no two are of a length.
    along = np.clip((np.arange(tiers) + rng.uniform(-0.25, 0.25, tiers)) / (tiers - 1), 0.0, 1.0)
    many = np.where(along < 0.85, rng.integers(4, 7, tiers) if detail else rng.integers(5, 8, tiers), 5)
    tier = np.repeat(np.arange(tiers), many)
    count = len(tier)
    within = np.arange(count) - np.repeat(np.cumsum(many) - many, many)
    u = along[tier]
    angle = rng.uniform(0.0, 2.0 * math.pi) + 1.1 * tier + 2.0 * math.pi * within / many[tier] + rng.uniform(-0.45, 0.45, count)
    foot = _TALL * (bare + (0.965 - bare) * u ** 0.94) + rng.uniform(-0.034, 0.034, count) * _TALL * (1.0 - 0.6 * u)
    uneven = rng.choice((0.5, 0.7, 0.85, 0.95, 1.05, 1.3), count)
    # The lowest are the longest and near of a length: with short ones there, the tree stands on a dark plug under its own skirt.
    long = (reach * (1.0 - u) ** 0.7 + 0.2 * (1.0 - u) ** 0.3 + 0.05) * np.where(u < 0.16, 1.12 * np.maximum(uneven, 0.85), uneven)
    start, out = middle(foot), np.column_stack([np.cos(angle), np.sin(angle), np.zeros(count)])
    aside = np.cross(_UP, out)
    rise, falls, bent = 0.08 + 0.55 * u ** 2, droop * (1.0 - 0.55 * u) * rng.uniform(0.75, 1.25, count), rng.uniform(-0.12, 0.12, count)

    def bough(which: Any, s: Floats) -> Floats:
        """Places on boughs, ``s`` of the way out."""
        l, s_ = long[which][:, None], s[:, None]
        return (start[which] + out[which] * l * s_ * (1.0 - 0.1 * s_) + aside[which] * l * bent[which][:, None] * s_ ** 2
                + _UP * l * (rise[which][:, None] * s_ - falls[which][:, None] * s_ ** 1.7))

    every = np.arange(count)
    _sticks(tree, start, bough(every, np.full(count, 0.8)), 0.05 * np.sqrt(long), 0.0, 3)
    tone = rng.uniform(0.84, 1.18, count) * (0.9 + 0.22 * u)
    twigs_of = (np.maximum(2, np.round(1.6 + 1.2 * long)) if detail == 0 else np.maximum(3, np.round(2.4 + 2.3 * long))).astype(np.int64)
    fingers = 6 if detail else 3
    size = 0.34 * long * np.where(long > 0.8, 1.0, 1.25) * (1.0 if detail else 1.6)
    # Behind, a darker and shorter layer, so that a bough has a body; then the twigs one sees.
    for front in (0.0, 1.0):
        pairs = twigs_of if front or detail else twigs_of // 2
        which = np.repeat(np.repeat(every, pairs), 2)
        step = np.repeat(np.arange(int(pairs.sum())) - np.repeat(np.cumsum(pairs) - pairs, pairs), 2)
        sign = np.tile((-1.0, 1.0), int(pairs.sum()))
        n = len(which)
        s = 0.2 + 0.66 * (step + 0.5 * front) / pairs[which]
        on = bough(which, s)
        way = _unit(bough(which, np.minimum(s + 0.05, 1.0)) - bough(which, s - 0.05))
        ahead = (way * (0.55 + 0.45 * s)[:, None] + aside[which] * (sign * (0.95 - 0.45 * s) * rng.uniform(0.8, 1.2, n))[:, None] - _UP * (0.16 * (2.0 - s))[:, None])
        twigs = _Twigs(on - _UP * (0.07 * (1.0 - front) * long[which])[:, None], ahead, aside[which] * (0.6 + 0.55 * sign)[:, None],
                       size[which] * (0.8 + 0.2 * front) * (0.62 + 0.62 * np.sin(math.pi * np.clip(0.18 + 0.75 * s, 0.0, 1.0))) * rng.uniform(0.8, 1.2, n),
                       tone[which] * rng.uniform(0.9, 1.1, n) * (0.72 + 0.42 * s) * (0.8 + 0.2 * front), np.full(n, 0.5 + 0.5 * front), out[which], on[:, 2])
        ends = _Twigs(bough(every, np.full(count, 0.8)), bough(every, np.ones(count)) - bough(every, np.full(count, 0.8)), aside, 0.95 * size, 1.1 * tone,
                      np.ones(count), out, bough(every, np.full(count, 0.9))[:, 2])
        for group in (twigs, ends) if front else (twigs,):
            if detail == 2 and front:
                group.size = group.size * 1.12
                _sprays(tree, group, 3, rng)
            else:
                _fans(tree, group, fingers, 0.0, rng)
    if detail == 0:
        # What is far away is closed: skirts of dark points stand inside the boughs.
        rows, points = max(6, tiers // 2), 11
        share = np.arange(rows) / rows
        upper, lower = (_TALL * (bare + (0.97 - bare) * np.minimum(share + more, 1.0)) for more in (1.9 / rows, 0.0))
        angle = math.pi * np.arange(2 * points) / points + np.arange(rows)[:, None]
        wide = 0.66 * (reach * (1.0 - share) ** 0.75 + 0.12)[:, None] * np.where(np.arange(2 * points) % 2, rng.uniform(0.85, 1.2, (rows, 2 * points)), rng.uniform(0.5, 0.7, (rows, 2 * points)))
        rim = np.stack([np.cos(angle) * wide, np.sin(angle) * wide, np.broadcast_to(-0.03 * _TALL * (np.arange(2 * points) % 2), wide.shape)], axis=2)
        places = np.concatenate([middle(upper)[:, None], middle(lower)[:, None] + rim], axis=1)
        ways = np.concatenate([np.broadcast_to(_UP, (rows, 1, 3)), _unit(np.stack([np.cos(angle), np.sin(angle), np.full_like(angle, 0.75)], axis=2))], axis=1)
        table = np.array([[0, 1 + j, 1 + (j + 1) % (2 * points)] for j in range(2 * points)])
        tree.put(places, (np.arange(rows) * (1 + 2 * points))[:, None, None] + table, np.array(0.0), 0.85, ways, 0.0)
    # Its top is a spike with a few short twigs that point up along it.
    q = np.arange(9) / 8.0
    angle = 2.4 * np.arange(9) + phase
    away = np.column_stack([np.cos(angle), np.sin(angle), np.zeros(9)])
    tip = _TALL * (0.9 + 0.085 * q)
    _fans(tree, _Twigs(middle(tip), away * (0.95 - 0.35 * q)[:, None] + _UP * (0.35 + 0.75 * q)[:, None], np.cross(_UP, away),
                       _TALL * (0.052 - 0.026 * q) * rng.uniform(0.85, 1.15, 9), np.ones(9), np.ones(9), away, tip), fingers, 0.0, rng)
    _sticks(tree, middle([0.94 * _TALL]), middle([_TALL]) + 0.035 * _TALL * _UP, np.array([0.02]), 0.0, 2)
    # And low down a few dead twigs.
    angle = rng.uniform(0.0, 2.0 * math.pi, 4)
    away = np.column_stack([np.cos(angle), np.sin(angle), rng.uniform(-0.1, 0.2, 4)])
    start = middle(_TALL * rng.uniform(0.05, bare + 0.1, 4))
    _sticks(tree, start, start + away * (0.5 * reach * rng.uniform(0.3, 0.6, 4))[:, None], np.full(4, 0.022), 0.12, 4)
    if detail == 0:
        tree.through = [0.35 * through for through in tree.through]
    return tree


def _object(work: Work, name: str, tree: _Grown, scale: float, place: Floats, ramp: Floats, wood: Floats) -> bpy.types.Object:
    points, sizes, light = np.concatenate(tree.places) * scale, np.concatenate(tree.sizes), np.concatenate(tree.light)
    starts = np.cumsum(sizes) - sizes
    mesh = filled(name, points, np.concatenate(tree.corners), starts, np.ones(len(sizes), dtype=np.bool_), np.zeros(len(sizes), dtype=np.int64))
    mesh.normals_split_custom_set_from_vertices(cast(Any, np.concatenate(tree.normals).astype(np.float32)))
    let_through(mesh, np.concatenate(tree.through) * scale)
    cast(Any, mesh)[GROWN] = 1
    obj = bpy.data.objects.new(name, mesh)
    obj.location = place.tolist()
    collection = bpy.context.collection
    assert collection is not None
    collection.objects.link(obj)
    bpy.context.view_layer.update()
    _ = work.made(obj)
    colours = np.column_stack([np.interp(light, _STOPS, ramp[:, k]) for k in range(3)]) * np.concatenate(tree.shade)[:, None]
    colours = np.where((light < 0.0)[:, None], wood * (1.0 + np.minimum(light, 0.0)[:, None] * np.array((0.9, 0.9, 0.75))), colours)
    named = with_vertices(work, obj, [Paints(colour=colours.mean(axis=0))])
    values = np.ones((len(points), 4), dtype=np.float32)
    values[:, :3] = np.clip(colours, 0.0, 1.0)
    cast(Any, mesh.color_attributes[named]).data.foreach_set("color_srgb", values.ravel())
    return obj
