# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
The step of ``agent.hand.do`` that lets things press down the grass they stand in: shoes, a wheel, a stone, the foot of a staff.

Grass grown over a hill knows nothing of who stands there, and blades that go straight up through a shoe say that it was put into
the picture later. Here every blade beside it leans away from it, the nearer the further, and one that it stands on lies flat: a
trodden ring, which shows the shoe and says how heavy it is.
"""

from __future__ import annotations

__all__ = ("tread",)

from typing import Any, NamedTuple, cast

import numpy as np
import numpy.typing as npt

from .._links import components
from .._numbers import number, whole
from ._clear import Wall, links_of, wall_of
from ._eyes import things
from ._form import offset
from ._pose import posed, unposed
from ._work import Work

Floats = npt.NDArray[np.float64]
Ints = npt.NDArray[np.int64]
Bools = npt.NDArray[np.bool_]

_UP = np.array((0.0, 0.0, 1.0))
_ROOT = 0.15  # of its length: how much of a blade counts as its root
_LYING = 0.12  # how far up, for one part along the ground, a blade points that is pressed down
_BASE = 0.55  # how much of its turn a blade makes at its root; the rest along its length, so that it bends over
_UNEVEN, _ASTRAY = 0.3, 0.45  # how much less some lean than others, and how far (radians) off the straight way out
_SOLE = 1500  # points of what stands there that push


class _Blades(NamedTuple):
    """The loose pieces of a thing that can be reached: the vertices of all, which piece each is of, and per piece its root, its way up and length."""

    of: Ints
    piece: Ints
    roots: Floats
    ways: Floats
    lengths: Floats


def tread(work: Work, *, on: object, by: object, reach: float = 40, flat: float = 0.9, seed: int = 0) -> dict[str, Any]:
    """Press the blades of ``on`` down around ``by`` and under it."""
    wide, flat = number(reach, "reach", low=1.0, high=4000.0), number(flat, "flat", low=0.0, high=1.0)
    rng = np.random.default_rng(whole(seed, "seed", low=0, high=2**31 - 1))
    growing, standing = things(on, "on"), things(by, "by")
    for arg, found in (("on", growing), ("by", standing)):
        for obj in found:
            if obj.type != 'MESH':
                raise TypeError(f"{arg}: {obj.name!r} is a {obj.type.lower()}, not a mesh")
    both = {obj.name for obj in growing} & {obj.name for obj in standing}
    if both:
        raise ValueError(f"by: {min(both)!r} is in 'on' too; it cannot stand on itself")
    wall = wall_of(work, standing, "by")
    room = wide * work.view.pixel_size(max(float(np.median(work.view.project(wall.surface.positions)[1])), 1e-3))
    counts, pressed = [], 0
    for obj in growing:
        mesh = work.editable(obj)
        places, carries = posed(work, obj, mesh)
        blades = _blades(places, links_of(mesh), wall, room)
        steps, many = np.zeros_like(places), 0
        if len(blades.roots):
            steps[blades.of], many = _pressed(places[blades.of], blades, wall, room, flat, rng)
        kept = np.empty(3 * len(mesh.loops) if many and mesh.has_custom_normals else 0, dtype=np.float32)
        if len(kept):
            cast(Any, mesh.corner_normals).foreach_get("vector", kept)
        counts.append(offset(work, obj, unposed(steps, carries)))
        if len(kept):  # grass is shaded as the hill it grows on, however it lies
            mesh.normals_split_custom_set(cast(Any, kept.reshape(-1, 3)))
        pressed += many
    names = [obj.name for obj in growing]
    if not pressed:
        work.note(f"nothing of {', '.join(names)} grows within {wide:g} pixels of {', '.join(obj.name for obj in standing)}")
    return {"on": names, "blades": pressed, "vertices": counts}


def _blades(places: Floats, links: Ints, wall: Wall, room: float) -> _Blades:
    """The pieces with any part within ``room`` of the box round what stands there. The root of each is its end on the ground, which may slope."""
    low, high = wall.surface.positions.min(axis=0) - room, wall.surface.positions.max(axis=0) + room
    label = components(len(places), links)
    near = np.zeros(len(places), dtype=np.bool_)
    near[label[((places >= low) & (places <= high)).all(axis=1)]] = True
    of = np.flatnonzero(near[label])
    names, piece = np.unique(label[of], return_inverse=True)
    if not len(names):
        return _Blades(of, piece, np.empty((0, 3)), np.empty((0, 3)), np.empty(0))
    here, count = places[of], len(names)
    size = np.sqrt(sum((_most(here[:, k], piece, count) + _most(-here[:, k], piece, count)) ** 2 for k in range(3)))
    roots = _lowest(here, piece, size, _UP)
    roots = _lowest(here, piece, size, _ground(roots))  # on a slope the lowest end of one that leans downhill is its tip
    out = np.linalg.norm(here - roots[piece], axis=1)
    lengths = _most(out, piece, count)
    tips = np.zeros((count, 3))
    ends = out >= 0.999 * lengths[piece]
    tips[piece[ends]] = here[ends]
    return _Blades(of, piece, roots, (tips - roots) / np.maximum(lengths, 1e-9)[:, None], lengths)


def _lowest(here: Floats, piece: Ints, size: Floats, up: Floats) -> Floats:
    """The middle of the lower end of each piece."""
    height, count = here @ up, len(size)
    low = height + _most(-height, piece, count)[piece] <= _ROOT * size[piece]
    return np.stack([np.bincount(piece, here[:, k] * low, count) for k in range(3)], axis=1) / np.bincount(piece, low, count)[:, None]


def _most(values: Floats, piece: Ints, count: int) -> Floats:
    out = np.full(count, -np.inf)
    np.maximum.at(out, piece, values)
    return out


def _ground(roots: Floats) -> Floats:
    """The way up from the ground that the roots stand on."""
    if len(roots) < 4:
        return _UP
    _u, sizes, ways = np.linalg.svd(roots - roots.mean(axis=0), full_matrices=False)
    up = ways[2] * np.sign(ways[2, 2] or 1.0)
    return up if sizes[1] > 1e-6 and up[2] > 0.5 else _UP


def _pressed(places: Floats, blades: _Blades, wall: Wall, room: float, flat: float, rng: np.random.Generator) -> tuple[Floats, int]:
    """How far each vertex goes, and how many blades lean."""
    roots, up = blades.roots, _ground(blades.roots)
    near = wall.surface.nearest(roots, reach=room + float(blades.lengths.max()))
    found = near.triangle >= 0
    apart = np.where(found[:, None], near.location - roots, 0.0)
    above = apart @ up
    aside = np.linalg.norm(apart - above[:, None] * up, axis=1)
    share = np.where(found & (above < blades.lengths), np.clip(1.0 - aside / room, 0.0, 1.0), 0.0)
    share = flat * share * share * (3.0 - 2.0 * share) * (1.0 - _UNEVEN * rng.random(len(roots)) * (share < 0.999))
    away = _away(roots, wall, up, room)
    side, turn = np.cross(up, away), rng.normal(0.0, _ASTRAY, len(roots))[:, None]
    away = away * np.cos(turn) + side * np.sin(turn)
    lying = away + _LYING * up
    wanted = blades.ways * (1.0 - share[:, None]) + lying / np.linalg.norm(lying, axis=1)[:, None] * share[:, None]
    wanted /= np.maximum(np.linalg.norm(wanted, axis=1), 1e-9)[:, None]
    hinge = np.cross(blades.ways, wanted)
    sine = np.linalg.norm(hinge, axis=1)
    angle = np.arctan2(sine, np.einsum("ij,ij->i", blades.ways, wanted))
    leaning = (share > 1e-3) & (sine > 1e-6)
    hinge = np.where(leaning[:, None], hinge / np.maximum(sine, 1e-9)[:, None], up)
    arm, k = places - roots[blades.piece], hinge[blades.piece]
    along = np.linalg.norm(arm, axis=1) / np.maximum(blades.lengths[blades.piece], 1e-9)
    turned = np.where(leaning, angle, 0.0)[blades.piece] * (_BASE + (1.0 - _BASE) * np.minimum(along, 1.0))
    sin, cos = np.sin(turned)[:, None], np.cos(turned)[:, None]
    out = arm * cos + np.cross(k, arm) * sin + k * np.einsum("ij,ij->i", k, arm)[:, None] * (1.0 - cos)
    sunk = np.minimum(out @ up - np.minimum(arm @ up, 0.0), 0.0) * leaning[blades.piece]
    return out - sunk[:, None] * up - arm, int(np.count_nonzero(leaning))


def _away(roots: Floats, wall: Wall, up: Floats, room: float) -> Floats:
    """Which way, along the ground, each root is pushed by all of what stands near it: from under a sole by the shortest way out."""
    points = _spread(wall)
    low = (points @ up) < float((roots @ up).max()) + room  # a leg above it pushes nothing
    points = points[low] if low.any() else points
    out = np.empty_like(roots)
    for start in range(0, len(roots), 512):
        gap = roots[start:start + 512, None] - points[None]
        gap -= (gap @ up)[..., None] * up
        out[start:start + 512] = (gap / np.maximum(np.linalg.norm(gap, axis=2), 0.05 * room)[..., None] ** 3).sum(axis=1)
    size = np.linalg.norm(out, axis=1)
    return np.where((size > 1e-9)[:, None], out / np.maximum(size, 1e-9)[:, None], np.cross(up, (0.0, 1.0, 0.0)))


def _spread(wall: Wall) -> Floats:
    """Points evenly over a surface, however large its faces are."""
    a, b, c = (wall.surface.positions[wall.surface.triangles[:, k]].astype(np.float64) for k in range(3))
    area = np.cumsum(np.linalg.norm(np.cross(b - a, c - a), axis=1))
    rng = np.random.default_rng(1)
    face = np.minimum(np.searchsorted(area, (np.arange(_SOLE) + 0.5) / _SOLE * area[-1]), len(area) - 1)
    u, v = rng.random((2, _SOLE, 1))
    u, v = np.where(u + v > 1.0, 1.0 - u, u), np.where(u + v > 1.0, 1.0 - v, v)
    return a[face] + u * (b - a)[face] + v * (c - a)[face]
