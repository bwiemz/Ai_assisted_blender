# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
The step of ``agent.hand.do`` that lets grass grow on a ground.

Grass is read by three things. It stands in tufts whose height goes up and down over many metres, not in one length like a carpet;
swaths of longer, paler stalks lie across it; and it has its ground's own colour where it grows and another at its tips, or it is
either lost in the ground or strewn on it. How many tufts there are is worked out where they are seen: as many to the metre near by
as a meadow has, and farther off no more than can be told apart.
"""

from __future__ import annotations

__all__ = ("grass", "grown_on", "meadow", "pixel_sizes")

import math
from typing import Any, cast

import bpy
import numpy as np

from .._numbers import number, shown, whole
from .._strokes import inside
from ._ground import ground_look
from ._growing import UP, Floats, Grown, planted, unit
from ._make import per_point
from ._noise import noise_at
from ._water import in_world
from ._work import Work, check_colour, off_line, path_arg, resampled, smoothed

_LEVEL = 0.62  # how level the ground is that grass covers: the upward part of its normal
_MOST = 90_000  # tufts in one step
_SMALLEST = 3.2  # pixels: smaller tufts than this are left to the ground's paint
_BLADES = ((40.0, 15, 3), (13.0, 10, 2), (0.0, 7, 1))  # from how many pixels high on: how many blades to a tuft, and in how many pieces


def meadow(work: Work, *, on: str | None = None, area: object = None, tall: float = 0.35, much: float = 1.0, long: float = 0.3, tips: object = "#cdc56c",
           flowers: object = None, blooms: float = 0.3, bare: object = None, bare_width: object = 60, name: str = "Meadow", seed: int = 0) -> dict[str, Any]:
    """Let grass grow on what is level of a ground, as far as this view shows it."""
    height, thick = number(tall, "tall", low=0.01, high=50.0), number(much, "much", low=0.02, high=4.0)
    swaths, share = number(long, "long", low=0.0, high=1.0), number(blooms, "blooms", low=0.0, high=1.0)
    pale = check_colour(tips, "tips")
    heads = [] if flowers is None else [check_colour(entry, "flowers") for entry in (flowers if isinstance(flowers, (list, tuple)) and flowers and not isinstance(flowers[0], (int, float)) else [flowers])]
    chance = whole(seed, "seed", low=0, high=10**6)
    if not isinstance(cast(object, name), str) or not name:
        raise TypeError(f"name must be a name, not {shown(name)}")
    outline = None if area is None else path_arg(area, "area", 3)[:, :2]
    ground = _ground(work, on)
    rng = np.random.default_rng(chance)

    # Every pixel that shows the ground stands for so many square metres of it.
    rows, columns = np.nonzero(work.parts_of(ground))
    if outline is not None:
        within = inside(np.column_stack([columns, rows]).astype(np.float64) + 0.5, outline)
        rows, columns = rows[within], columns[within]
    trodden = np.ones(len(rows)) if bare is None else _beside(np.column_stack([columns, rows]).astype(np.float64) + 0.5, bare, bare_width)
    rows, columns, trodden = rows[trodden > 0.0], columns[trodden > 0.0], trodden[trodden > 0.0]
    if not len(rows):
        raise ValueError(f"the view shows nothing of {ground.name!r}" + ("" if outline is None else " inside 'area'"))
    _part, _face, places, normals = work.sight.at(rows, columns)
    level = normals[:, 2] > _LEVEL
    if not level.any():
        raise ValueError(f"{ground.name!r} is too steep there for grass")
    rows, columns, places, normals, trodden = rows[level], columns[level], places[level], normals[level], trodden[level]
    pixel = pixel_sizes(work, places)
    ways = unit(places - work.view.eye) if work.view.perspective else np.broadcast_to(work.view.direction, places.shape)
    room = pixel ** 2 / np.maximum(np.abs(np.einsum("nk,nk->n", ways, normals)), 0.04)
    high = height / pixel
    each = np.minimum(thick / (0.5 * height) ** 2, thick / (3.4 * pixel) ** 2) * room * np.clip((high - _SMALLEST) / _SMALLEST, 0.0, 1.0)
    # Thinner the steeper it is, and not to a line.
    each *= np.clip((normals[:, 2] - _LEVEL) / 0.18, 0.0, 1.0)
    each *= trodden
    if float(each.sum()) < 1.0:
        raise ValueError(f"tall: grass {height:g} m high is smaller than {_SMALLEST:g} pixels everywhere in this view; make it taller, or look from nearer by")
    each *= min(1.0, _MOST / float(each.sum()))
    which = np.repeat(np.arange(len(rows)), rng.poisson(each))
    # Not in the rows of the pixels: anywhere within its own.
    spread = np.sqrt(room[which])[:, None]
    spots = places[which] + np.column_stack([rng.uniform(-0.5, 0.5, (len(which), 2)), np.zeros(len(which))]) * spread
    made = grown_on(work, ground, spots, height * (0.45 + 0.55 * trodden[which]), pixel[which], pale, swaths, heads, share, name, chance)
    return {"made": made.name, "on": ground.name, "tufts": int(cast(Any, made)["agent_hand_tufts"]), "faces": len(cast(bpy.types.Mesh, made.data).polygons)}


def _beside(spots: Floats, bare: object, width: object) -> Floats:
    """How thick grass stands at pixels beside strokes that stay bare, a path or some of them: 0 on one, and 1 half its width beyond its edge."""
    text = "bare must be a path of pixels, [[x, y], ...], or some of them"
    if isinstance(bare, str) or not isinstance(bare, (list, tuple, np.ndarray)) or not len(bare):
        raise TypeError(f"{text}, not {shown(bare)}")
    first = cast("list[Any]", bare)[0]
    several = isinstance(first, (list, tuple, np.ndarray)) and len(first) > 0 and isinstance(first[0], (list, tuple, np.ndarray))
    out = np.ones(len(spots))
    for path in cast("list[object]", bare) if several else [bare]:
        drawn = path_arg(path, "bare", least=2)[:, :2]
        half = 0.5 * per_point(width, "bare_width", len(drawn), 60.0, low=0.5, high=4000.0)
        far = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(drawn, axis=0), axis=1))))
        line, along = resampled(smoothed(drawn), max(float(half.min()), 2.0))
        away, at = off_line(spots, line)
        room = np.interp(np.interp(at, np.arange(len(line)), along * far[-1]), far, half)
        out = np.minimum(out, np.clip((away / room - 0.9) / 0.6, 0.0, 1.0))
    return out


def pixel_sizes(work: Work, places: Floats) -> Floats:
    """How many metres wide a pixel is at each place."""
    depths = work.view.depths(places)
    near, far = float(depths.min()), float(depths.max())
    at = np.linspace(near, far, 24) if far > near else np.array([near])
    return np.interp(depths, at, [work.view.pixel_size(float(depth)) for depth in at])


def _ground(work: Work, named: str | None) -> bpy.types.Object:
    """What the grass grows on: as named, else what shows most level pixels."""
    if named is not None:
        obj = work.named(named)
        if obj.type != 'MESH':
            raise ValueError(f"on: {named!r} is no mesh")
        return obj
    rows, columns = np.nonzero(work.sight.part >= 0)
    rows, columns = rows[::7], columns[::7]
    part, _face, _places, normals = work.sight.at(rows, columns)
    flat = part[normals[:, 2] > _LEVEL]
    if not len(flat):
        raise ValueError("on: the view shows no level ground; name what the grass shall grow on")
    best = work.sight.parts[int(np.bincount(flat).argmax())]
    return best.source or best.owner


def grown_on(work: Work, ground: bpy.types.Object, spots: Floats, heights: Floats, pixel: Floats, pale: Floats, swaths: float, heads: list[Floats], share: float,
             name: str, seed: int, *, above: bool = False) -> bpy.types.Object:
    """An object of tufts at places on a ground, with the ground's colour at their roots; ``above``: they stand on something that lies on it."""
    land, rng = in_world(ground), np.random.default_rng(seed + 1)
    top = float(land.positions[:, 2].max()) + 1.0
    triangle, away = land.cast(np.column_stack([spots[:, :2], np.full(len(spots), top)]), np.broadcast_to((0.0, 0.0, -1.0), (len(spots), 3)))
    # What stands over the ground there, as a bridge does, is not what was seen.
    good = np.isfinite(away) & (above | (np.abs(top - away - spots[:, 2]) < 3.0 * np.maximum(heights, pixel)))
    if not good.any():
        raise ValueError(f"nothing of {ground.name!r} lies open to the sky there")
    lie = spots[good, 2] if above else (top - away)[good]
    spots, heights, pixel, triangle = np.column_stack([spots[good, :2], lie]), heights[good], pixel[good], triangle[good]
    under, _through = ground_look(ground, triangle, spots)
    normals = land.normals(triangle)
    normals = np.where(normals[:, [2]] < 0.0, -normals, normals)

    # Up and down over many metres, and longer stalks in swaths that lie across.
    flat = spots * np.array((1.0, 1.0, 0.0))
    typical = float(np.median(heights))
    rolling = noise_at(flat / (16.0 * typical), seed + 2)
    streaks = noise_at(np.column_stack([flat[:, 0] * 0.45 + flat[:, 1] * 0.2, flat[:, 1] - 0.4 * flat[:, 0], flat[:, 2]]) / (11.0 * typical), seed + 3)
    bar = float(np.quantile(streaks, 1.0 - 0.8 * swaths)) if swaths > 0.0 else 2.0
    stalks = np.clip((streaks - bar) / 0.05, 0.0, 1.0)
    sizes = heights * (0.85 + 0.6 * np.clip((rolling - 0.25) / 0.5, 0.0, 1.0)) * np.where(rng.random(len(spots)) < 0.55, rng.uniform(0.6, 0.85, len(spots)), rng.uniform(0.85, 1.3, len(spots))) * (1.0 + 0.9 * stalks)
    patch = noise_at(flat / (22.0 * typical), seed + 4)[:, None]
    dry = np.clip((patch - 0.45) / 0.25, 0.0, 1.0)
    tint = under * (1.0 + 0.28 * (rng.random((len(spots), 1)) - 0.5) + 0.24 * (patch - 0.5))
    tint = tint * (1.0 - 0.3 * dry) + 0.3 * dry * (0.5 * under + 0.5 * pale)
    ends = tint + (0.26 + 0.42 * stalks[:, None] + 0.18 * dry) * (pale - tint)

    middle = 0.5 * (spots.min(axis=0) + spots.max(axis=0))
    grown = Grown()
    showing = sizes / pixel
    upper = np.inf
    for least, blades, pieces in _BLADES:
        some = (showing >= least) & (showing < upper)
        grass(grown, rng, (spots - middle)[some], sizes[some], blades, pieces, pixel[some], tint[some], ends[some], normals[some])
        upper = least
    if heads and share > 0.0:
        # Flowers grow in companies, each of one colour.
        company = noise_at(flat / (9.0 * typical), seed + 5)
        blooming = (company > float(np.quantile(company, 1.0 - 0.45 * share))) & (rng.random(len(spots)) < 0.35) & (showing > 6.0)
        kind = (noise_at(flat / (14.0 * typical), seed + 6) * 997.0).astype(np.int64) % len(heads)
        kind = np.where(rng.random(len(spots)) < 0.12, rng.integers(0, len(heads), len(spots)), kind)
        _flowers(grown, rng, (spots - middle)[blooming], sizes[blooming], pixel[blooming], np.array(heads)[kind[blooming]], ends[blooming], normals[blooming])
    obj = planted(work, name, grown, 1.0, middle, None, pale)
    cast(Any, obj)["agent_hand_tufts"] = len(spots)
    return obj


def grass(grown: Grown, rng: np.random.Generator, roots: Floats, sizes: Floats, blades: int, pieces: int, pixel: Floats, tint: Floats, ends: Floats, normals: Floats) -> None:
    """Tufts of blades that fan out from one root and bend over: their ground's colour below, another at their tips."""
    count = len(roots)
    if not count:
        return
    which = np.repeat(np.arange(count), blades)
    many = len(which)
    angle, size = rng.uniform(0.0, 2.0 * math.pi, many), sizes[which]
    away = np.column_stack([np.cos(angle), np.sin(angle), np.zeros(many)])
    long = size * rng.uniform(0.55, 1.1, many)
    bow = rng.uniform(0.15, 0.75, many)
    foot = roots[which] + away * (0.2 * size * np.sqrt(rng.random(many)))[:, None] - UP * (0.06 * size)[:, None]
    # No thinner than one can see, and no broader than a blade is.
    wide = np.clip(0.045 * size, 0.45 * pixel[which], 0.12 * size)
    across = np.cross(away, UP) * wide[:, None]
    spots, light, faces = [], [], []
    for k in range(pieces + 1):
        t = k / pieces
        middle = foot + UP * (long * (t - 0.28 * bow * t * t))[:, None] + away * (long * bow * 0.75 * t ** 1.8)[:, None]
        if k == pieces:
            spots.append(middle)
            light.append(t)
        else:
            spots += [middle - across * (1.0 - 0.6 * t), middle + across * (1.0 - 0.6 * t)]
            light += [t, t]
    tip = 2 * pieces
    faces = [[2 * k, 2 * k + 1, 2 * k + 3, 2 * k + 2] for k in range(pieces - 1)]
    places, starts = np.stack(spots, axis=1), (np.arange(many) * len(spots))[:, None, None]
    share = np.array(light)
    along = (share * share * (3.0 - 2.0 * share))[None, :, None]
    dark = (0.74 + 0.3 * share)[None, :, None]
    colours = (tint[which][:, None] * dark) * (1.0 - along) + ends[which][:, None] * along
    lit = np.broadcast_to(unit(0.8 * normals[which] + 0.35 * UP + 0.12 * away)[:, None], places.shape)
    through = 0.8 * size[:, None] * (0.4 + 0.6 * share)[None]
    before = grown.count
    if faces:
        grown.put(places, starts + np.array(faces), share[None], 1.0, lit, through)
        last = (starts[:, 0] + np.array([tip - 2, tip - 1, tip]) + before)
        grown.corners.append(last.ravel())
        grown.sizes.append(np.full(many, 3))
    else:
        grown.put(places, starts + np.array([[0, 1, 2]]), share[None], 1.0, lit, through)
    grown.own.append(colours.reshape(-1, 3))


def _flowers(grown: Grown, rng: np.random.Generator, roots: Floats, sizes: Floats, pixel: Floats, colour: Floats, stem: Floats, normals: Floats) -> None:
    """Small open flowers on stalks a little higher than the grass."""
    count = len(roots)
    if not count:
        return
    angle = rng.uniform(0.0, 2.0 * math.pi, count)
    away = np.column_stack([np.cos(angle), np.sin(angle), np.zeros(count)])
    head = roots + UP * (sizes * rng.uniform(0.95, 1.3, count))[:, None] + away * (0.2 * sizes)[:, None]
    wide = np.maximum(0.5 * pixel, 0.02 * sizes)
    side = np.cross(away, UP) * wide[:, None]
    stalk = np.stack([roots - side, roots + side, head], axis=1)
    lit = np.broadcast_to(unit(0.8 * normals + 0.35 * UP)[:, None], stalk.shape)
    grown.put(stalk, (np.arange(count) * 3)[:, None, None] + np.array([[0, 1, 2]]), 0.5, 1.0, lit, 0.0)
    grown.own.append(np.broadcast_to(0.8 * stem[:, None], stalk.shape).reshape(-1, 3))
    petals = 6
    out = np.maximum(0.13 * sizes, 1.1 * pixel) * rng.uniform(0.8, 1.3, count)
    turn = 2.0 * math.pi * np.arange(petals)[None] / petals + angle[:, None]
    up = unit(0.9 * UP + 0.55 * away + 0.2 * rng.normal(size=(count, 3)))
    one = unit(np.cross(up, away) + 1e-6)
    two = np.cross(up, one)
    rim = (one[:, None] * np.cos(turn)[..., None] + two[:, None] * np.sin(turn)[..., None] + 0.2 * up[:, None]) * (out[:, None] * np.where(np.arange(petals) % 2, 0.72, 1.0))[..., None]
    disc = np.concatenate([head[:, None], head[:, None] + rim], axis=1)
    table = np.array([[0, 1 + k, 1 + (k + 1) % petals] for k in range(petals)])
    lit = np.broadcast_to(unit(0.7 * normals + 0.5 * UP)[:, None], disc.shape)
    grown.put(disc, (np.arange(count) * (petals + 1))[:, None, None] + table, 1.0, 1.0, lit, np.broadcast_to(0.4 * sizes[:, None], disc.shape[:2]))
    shade = np.concatenate([np.full((count, 1), 0.86), np.broadcast_to(rng.uniform(0.92, 1.06, (count, 1)), (count, petals))], axis=1)
    grown.own.append((colour[:, None] * shade[..., None]).reshape(-1, 3))


