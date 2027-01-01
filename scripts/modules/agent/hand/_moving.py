# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
What moves in a film, and where it is at each moment: gusts of wind that run over the land, and what they do to grass, to trees and to what hangs.
Nothing in the scene is changed for it: ``_eye`` draws each thing where ``sway`` says that it is. What flows, drifts or billows asks ``now``.
"""

from __future__ import annotations

__all__ = ("KINDS", "SWAYS", "WIND", "Wind", "adrift", "at", "forget", "gust", "now", "seconds", "sheen", "sway", "wind_of")

import contextlib
import json
import math
from collections.abc import Generator
from dataclasses import dataclass
from typing import Any, cast

import bpy
import numpy as np
import numpy.typing as npt

from .._eye import Moved, Part
from .._links import components
from ._noise import noise_at

Floats = npt.NDArray[np.float64]
Floats32 = npt.NDArray[np.float32]

#: The wind of a scene, as JSON.
WIND = "agent_hand_wind"
#: What the wind does to a thing: how it stands, and how much of the wind it feels.
SWAYS = "agent_hand_sways"
KINDS = ("GRASS", "TREE", "HANGS", "FLIES", "BLOWN")
_ADRIFT = ("FLIES", "BLOWN")

_CELLS = 96  # to each side: how finely the wind over a meadow is worked out
_TIP = 0.42  # of a blade's length: how far its tip goes in the strongest gust
_TOP = 0.028  # of a tree's height: the same for its top
_LEAF = 0.011  # of a tree's height: how far its leaves go beside that
_CIRCLE = 34.0  # metres: about how wide the circles of birds are
_GLIDES = 11.0  # metres a second
_RUN = 9.0  # metres: how far a petal is blown through where it stands, before it is gone and comes again
_FLUTTERS = 230.0  # metres: up to here one sees single leaves move


@dataclass(frozen=True)
class Wind:
    """The wind of a scene."""

    #: Where it blows to, level, of length 1.
    toward: tuple[float, float] = (-0.94, -0.34)
    #: 0 still, 0.5 a breeze, 1 a strong wind.
    much: float = 0.5
    #: Metres: how far it is from one gust to the next, and how many of them it runs in a second.
    gusts: float = 24.0
    speed: float = 7.0


_now: float | None = None


def now() -> float | None:
    """The moment that is drawn, in seconds; None in a picture that is no film's."""
    return _now


def seconds() -> float:
    """The moment that is drawn, in seconds: 0 in a picture that is no film's."""
    return _now or 0.0


@contextlib.contextmanager
def at(moment: float) -> Generator[None]:
    """Draw what the scene is like at a moment."""
    global _now
    before, _now = _now, float(moment)
    try:
        yield
    finally:
        _now = before


def wind_of(scene: Any) -> Wind:
    """The wind of a scene; a breeze where none was told."""
    kept = None if scene is None else scene.get(WIND)
    if not isinstance(kept, str):
        return Wind()
    told = json.loads(kept)
    return Wind(cast("tuple[float, float]", tuple(told["toward"])), told["much"], told["gusts"], told["speed"])


def gust(wind: Wind, x: Any, y: Any, moment: float) -> Floats:
    """How strong the wind is at places, 0 to 1: gusts run over the land with it, each long across its way, and wax and wane as they go."""
    along = x * wind.toward[0] + y * wind.toward[1] - wind.speed * moment
    across = -x * wind.toward[1] + y * wind.toward[0]
    size = wind.gusts
    broad = noise_at(np.column_stack([along / size, across / (2.2 * size), np.full(len(along), 0.09 * moment)]), 6100)
    fine = noise_at(np.column_stack([along / (0.3 * size), across / (0.5 * size), np.full(len(along), 0.21 * moment)]), 6101)
    share = np.clip((0.72 * broad + 0.28 * fine - 0.3) / 0.4, 0.0, 1.0)
    return share * share * (3.0 - 2.0 * share)


@dataclass(eq=False)
class _Rooted:
    """How the vertices of a mesh hang on what holds them: how far each is from there, and how far the farthest are."""

    points: Floats32
    #: 0 to about 1: how far from its root, as a share of how long the blades there are.
    out: Floats32
    long: float


_rooted: dict[tuple[int, str], _Rooted] = {}


def forget() -> None:
    """Let go of what ``sway`` worked out for each mesh: before a film and after it, as they may be changed between two."""
    _rooted.clear()


def _roots(mesh: bpy.types.Mesh, kind: str) -> _Rooted:
    key = (mesh.as_pointer(), kind)
    if (found := _rooted.get(key)) is not None:
        return found
    points = np.empty(3 * len(mesh.vertices), dtype=np.float32)
    mesh.vertices.foreach_get("co", points)
    points = points.reshape(-1, 3)
    high = points[:, 2] if kind != "HANGS" else -points[:, 2]
    if kind == "TREE":
        low = float(high.min()) if len(high) else 0.0
        long = max(float(high.max()) - low, 1e-6) if len(high) else 1.0
        # Its leaves lie round the middle of its crown, and the wood within stands still.
        middle = np.median(points[:, :2], axis=0) if len(points) else np.zeros(2)
        away = np.hypot(points[:, 0] - middle[0], points[:, 1] - middle[1])
        wide = max(float(np.quantile(away, 0.9)), 1e-6) if len(points) else 1.0
        out = np.clip((high - low) / long, 0.0, 1.0) * np.clip(away / wide, 0.15, 1.0)
        found = _Rooted(points, out.astype(np.float32), long)
    else:
        edges = np.empty(2 * len(mesh.edges), dtype=np.int32)
        mesh.edges.foreach_get("vertices", edges)
        blade = components(len(points), edges.reshape(-1, 2))
        root = np.full(len(points), np.inf, dtype=np.float32)
        np.minimum.at(root, blade, high)
        up = high - root[blade]
        long = max(float(np.quantile(up[up > 0.0], 0.93)) if (up > 0.0).any() else 1.0, 1e-6)
        found = _Rooted(points, (up / np.float32(long)).astype(np.float32), long)
    _rooted[key] = found
    return found


def _waves(wind: Wind, x: Floats32, y: Floats32, moment: float) -> Floats32:
    """``gust`` at very many places that lie close together: worked out on a grid, and between its lines."""
    low = np.array((x.min(), y.min()), dtype=np.float64) - 1e-3
    wide = np.array((x.max(), y.max()), dtype=np.float64) + 1e-3 - low
    many = np.clip(np.ceil(wide / (0.06 * wind.gusts)), 2, _CELLS).astype(int) + 1
    across, along = np.meshgrid(np.linspace(0.0, 1.0, many[0]), np.linspace(0.0, 1.0, many[1]))
    grid = gust(wind, low[0] + wide[0] * across.ravel(), low[1] + wide[1] * along.ravel(), moment).astype(np.float32).reshape(across.shape)
    c, r = (x - np.float32(low[0])) * np.float32((many[0] - 1) / wide[0]), (y - np.float32(low[1])) * np.float32((many[1] - 1) / wide[1])
    c0, r0 = np.minimum(c.astype(np.int32), many[0] - 2), np.minimum(r.astype(np.int32), many[1] - 2)
    c, r = c - c0, r - r0
    flat, at_ = grid.reshape(-1), r0 * many[0] + c0
    return ((1.0 - r) * ((1.0 - c) * flat[at_] + c * flat[at_ + 1]) + r * ((1.0 - c) * flat[at_ + many[0]] + c * flat[at_ + many[0] + 1])).astype(np.float32, copy=False)


def adrift(owner: Any) -> bool:
    """Whether a thing goes through the air by itself: a bird, or a petal in the wind. It is part of nothing that it passes."""
    told = owner.get(SWAYS)
    return isinstance(told, str) and json.loads(told)[0] in _ADRIFT


def sway(part: Part, wind: Wind, moment: float, eye: Floats | None = None) -> Moved | None:
    """Where the wind has a plant at a moment; None for what stands still. ``eye``: single leaves only move near it."""
    told = part.owner.get(SWAYS)
    if told is None or part.mesh is None or wind.much <= 0.0:
        return None
    kind, much = json.loads(cast(str, told))
    much *= wind.much
    mesh, matrix = part.mesh, part.matrix
    if kind == "TREE":
        return _tree(part, mesh, wind, much, moment, eye)
    if kind == "FLIES":
        return _flies(part, mesh, much / wind.much, moment)
    if kind == "BLOWN":
        return Moved(matrix=_blown(matrix, wind, much, moment))
    return Moved(positions=lambda: _blades(mesh, kind, matrix, wind, much, moment), rides=True)


def _blades(mesh: bpy.types.Mesh, kind: str, matrix: Floats, wind: Wind, much: float, moment: float) -> Floats32:
    """Grass, reeds and flowers bend from their roots, and vines from where they hang."""
    held = _roots(mesh, kind)
    turn, move = matrix[:3, :3].astype(np.float32), matrix[:3, 3].astype(np.float32)
    x = held.points @ turn[0] + move[0]
    y = held.points @ turn[1] + move[1]
    size = float(np.cbrt(abs(np.linalg.det(matrix[:3, :3]))))
    blows = _waves(wind, x, y, moment)
    # Each clump springs back in its own time, the longer the slower.
    quick = np.float32(2.0 * math.pi * 0.62 / math.sqrt(max(held.long * size, 0.12)) ** 0.7)
    each = np.float32(2.3 / max(held.long * size, 0.05) ** 0.6)
    beat = quick * np.float32(moment) - each * (x * np.float32(1.9 * wind.toward[0]) + y * np.float32(1.9 * wind.toward[1])) + each * np.float32(0.6) * (x - y)
    lean = np.float32(much) * (np.float32(1.35) * blows - np.float32(0.22) + (np.float32(0.1) + np.float32(0.3) * blows) * np.sin(beat))
    aside = np.float32(0.16 * much) * (np.float32(0.4) + blows) * np.sin(np.float32(1.37) * beat + np.float32(1.0))
    bend = np.minimum(held.out, 1.6) ** np.float32(1.6) * np.float32(_TIP * held.long * size * (0.35 if kind == "HANGS" else 1.0))
    out = np.empty_like(held.points)
    level, across = bend * lean, bend * aside
    out[:, 0] = level * np.float32(wind.toward[0]) - across * np.float32(wind.toward[1])
    out[:, 1] = level * np.float32(wind.toward[1]) + across * np.float32(wind.toward[0])
    # What bends comes lower: it does not grow longer.
    long = np.maximum(held.out * np.float32(held.long * size), np.float32(1e-5))
    sinks = long - np.sqrt(np.maximum(long * long - level * level - across * across, np.float32(0.04) * long * long))
    out[:, 2] = sinks if kind == "HANGS" else -sinks
    return (held.points + out @ np.linalg.inv(matrix[:3, :3]).astype(np.float32).T).astype(np.float32, copy=False)


def _tree(part: Part, mesh: bpy.types.Mesh, wind: Wind, much: float, moment: float, eye: Floats | None) -> Moved:
    """A tree leans from its foot, its top the farthest; close by, its leaves go to and fro as well."""
    matrix, middle = part.matrix, part.middle
    held = _roots(mesh, "TREE")
    tall = held.long * float(np.linalg.norm(matrix[:3, 2]))
    blows = float(gust(wind, middle[:1], middle[1:2], moment)[0])
    # The taller, the slower; and no two are at the same point of their way.
    beat = 2.0 * math.pi * moment * 0.55 / max(tall / 8.0, 0.3) ** 0.45 + 2.4 * float(middle[0] + 1.7 * middle[1])
    lean = much * (1.5 * blows - 0.25 + (0.18 + 0.4 * blows) * math.sin(beat))
    aside = 0.35 * much * (0.3 + blows) * math.sin(0.73 * beat + 1.3)
    ahead, across = np.array((*wind.toward, 0.0)), np.array((-wind.toward[1], wind.toward[0], 0.0))
    foot = part.middle[2] - 0.5 * tall
    slant = np.eye(4)
    slant[:3, 2] += _TOP * (lean * ahead + aside * across) * 2.0
    slant[:3, 3] = -foot * (slant[:3, 2] - np.array((0.0, 0.0, 1.0)))
    moved = Moved(matrix=slant @ matrix, rides=True)
    if eye is None or part.distance - part.radius > _FLUTTERS:
        return moved
    fades = float(np.clip(2.0 - 2.0 * (part.distance - part.radius) / _FLUTTERS, 0.0, 1.0))

    def leaves() -> Floats32:
        size = held.long
        wave = held.points @ np.array((9.1, 7.3, 11.9), dtype=np.float32) / np.float32(size)
        swing = np.float32(_LEAF * size * much * (0.45 + 1.1 * blows) * fades) * held.out
        time = np.float32((moment * 5.2 / max(tall / 6.0, 0.4) ** 0.3 + float(middle[0])) % (200.0 * math.pi))
        one, two = np.sin(time + wave), np.sin(np.float32(1.63) * time + np.float32(2.1) * wave + np.float32(0.7))
        return (held.points + np.stack([swing * (one + np.float32(0.4) * two), swing * (np.float32(0.7) * two), swing * np.float32(0.6) * (two - np.float32(0.5) * one)], axis=1)).astype(np.float32, copy=False)

    moved.positions = leaves
    return moved


def _own(place: Floats, count: int) -> Floats:
    """Numbers from 0 to 1 that belong to a place, so that no two things move alike."""
    return np.modf(np.abs(np.sin(place @ np.array((12.9898, 78.233, 37.719)) + 17.17 * np.arange(1, count + 1)) * 43758.5453))[0]


def _level(angle: float) -> Floats:
    s, c = math.sin(angle), math.cos(angle)
    return np.array(((c, -s, 0.0), (s, c, 0.0), (0.0, 0.0, 1.0)))


def _flies(part: Part, mesh: bpy.types.Mesh, much: float, moment: float) -> Moved:
    """A bird goes round in a wide circle, leaning into it; it beats its wings for a while, then it glides."""
    matrix = part.matrix
    own = _own(matrix[:3, 3], 4)
    wide = _CIRCLE * (0.7 + 0.6 * own[0])
    turned = (1.0 if own[1] < 0.8 else -1.0) * moment * _GLIDES * much / wide
    # It flies the way its wings lie across, and its circle's middle is beside it.
    across = matrix[:3, 0] / max(float(np.linalg.norm(matrix[:3, 0])), 1e-9)
    middle = matrix[:3, 3] - wide * across * math.copysign(1.0, turned or 1.0)
    out = np.eye(4)
    out[:3, :3] = _level(turned)
    out[:3, 3] = middle - out[:3, :3] @ middle
    out[2, 3] += 1.6 * math.sin(0.31 * moment + 6.0 * own[2])
    beats = 0.5 + 0.5 * math.tanh(3.0 * math.sin(2.0 * math.pi * (moment / 5.3 + own[3])))
    wing = 0.55 + beats * 1.05 * math.sin(2.0 * math.pi * 2.7 * moment + 6.28 * own[2])

    def wings() -> Floats32:
        points = np.empty(3 * len(mesh.vertices), dtype=np.float32)
        mesh.vertices.foreach_get("co", points)
        points = points.reshape(-1, 3)
        away = np.abs(points[:, 0]) / np.float32(max(float(np.abs(points[:, 0]).max()), 1e-9))
        high = np.float32(max(float(np.ptp(points[:, 2])), 1e-9))
        points[:, 2] += (np.float32(wing) - 1.0) * high * away
        return points

    return Moved(matrix=out @ matrix, positions=wings)


def _blown(matrix: Floats, wind: Wind, much: float, moment: float) -> Floats:
    """A petal comes down the wind through where it stands and tumbles; where its way begins and ends it is too small to be seen."""
    own = _own(matrix[:3, 3], 6)
    lasts = _RUN / max(0.42 * wind.speed * max(much, 0.05), 0.1)
    share = float(np.modf(moment / lasts + 1.0 + own[0])[0])
    along = (share - 0.5) * _RUN
    time = moment + 9.0 * own[1]
    way = np.array((wind.toward[0], wind.toward[1], -0.10)) * along
    way += 0.22 * np.array((-wind.toward[1], wind.toward[0], 0.0)) * math.sin(2.1 * time + 6.28 * own[2]) + np.array((0.0, 0.0, 0.16 * math.sin(2.9 * time)))
    tilt = 2.0 * math.pi * own[4] + (1.9 + 1.4 * own[3]) * time
    axis = np.array((math.cos(6.28 * own[5]), math.sin(6.28 * own[5]), 0.35))
    x, y, z = axis / np.linalg.norm(axis)
    cross = np.array(((0.0, -z, y), (z, 0.0, -x), (-y, x, 0.0)))
    turn = np.eye(3) + math.sin(tilt) * cross + (1.0 - math.cos(tilt)) * cross @ cross
    out = matrix.copy()
    out[:3, :3] = min(1.0, 8.0 * min(share, 1.0 - share)) * turn @ matrix[:3, :3]
    out[:3, 3] += way
    return out


def sheen(owners: list[Any], part: npt.NDArray[Any], places: Floats) -> Floats | None:
    """How much lighter the wind makes grass at places, times what it is: where a gust lies on a meadow, its blades show their pale sides, and that runs
    over it as waves do. None when nothing of it moves."""
    if _now is None:
        return None
    wind = wind_of(bpy.context.scene)
    grass = np.array([(told := owner.get(SWAYS)) is not None and json.loads(told)[0] == "GRASS" for owner in owners])
    here = np.flatnonzero(grass[part]) if wind.much > 0.0 else np.zeros(0, dtype=np.int64)
    if not len(here):
        return None
    out = np.ones(len(part))
    out[here] = 1.0 + 0.62 * wind.much * (gust(wind, places[here, 0], places[here, 1], _now) - 0.38)
    return out
