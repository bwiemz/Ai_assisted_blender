# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
The landmarks there are, each built whole, at the size such a thing is: a ruin is one that was (``ruin``).

Each builder lays closed solids into a ``Masonry``, standing on z = 0 round the origin, its front to -Y.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, cast

import bpy
import numpy as np
from mathutils import Matrix

from .. import building, shapes
from ._masonry import Floats, Masonry, regular, up_at

__all__ = ("KINDS", "Landmark")

Builder = Callable[[Masonry, np.random.Generator], None]
Look = tuple[str, Mapping[str, Any]]


@dataclass(frozen=True)
class Landmark:
    """
    A kind of landmark.

    :ivar build: Builds it at its own size.
    :ivar looks: What its slots are made of, where not as usual: a kind of ``agent.materials`` and settings.
    :ivar likes: Where it stands best (``sites``): on a HEIGHT, by the SHORE, in the OPEN, or on a ROAD.
    :ivar tall: Its height, metres.
    :ivar wide: How far it reaches from its middle, metres.
    :ivar note: What it is.
    """

    build: Builder
    likes: str
    tall: float
    wide: float
    note: str
    looks: Mapping[str, Look] = field(default_factory=dict[str, Look])


# -- Parts of several of them ---------------------------------------------------------------------


def _square(x: float, y: float) -> Floats:
    """A rectangle's corners, from its half sizes."""
    return np.array(((-x, -y), (x, -y), (x, y), (-x, y)))


def _merlons(b: Masonry, corners: Floats, z: float, height: float, thick: float, *, wide: float = 1.0,
             gap: float = 0.8) -> None:
    """Battlements on a counter-clockwise outline: blocks inside its sides, one at each corner."""
    for k in range(len(corners)):
        a, c = corners[k], corners[(k + 1) % len(corners)]
        length = float(np.linalg.norm(c - a))
        count = max(1, round(length / (wide + gap)))
        step = length / count
        place = up_at(float(a[0]), float(a[1]), 0.0, math.atan2(float(c[1] - a[1]), float(c[0] - a[0])))
        for i in range(count):  # the next side's first is this one's corner
            b.box(i * step, i * step + step * wide / (wide + gap), 0.0, thick, z, z + height, "stone", place=place)


def _round_tower(b: Masonry, at: tuple[float, float], radius: float, height: float, *, thick: float = 0.9,
                 sides: int = 20,
                 taper: float = 0.88, floors: Sequence[float] = (), slits: Sequence[tuple[float, float]] = ()) -> None:
    """A round tower with battlements that lean out over it. ``slits``: heights and directions of its windows."""
    middle = np.array(at)
    top = radius * taper
    b.hollow(regular(sides, radius + 0.4) + middle, regular(sides, radius - thick) + middle, -0.6, 1.0, "stone",
             top=regular(sides, radius + 0.1) + middle)
    b.hollow(regular(sides, radius) + middle, regular(sides, radius - thick) + middle, 0.9, height, "stone",
             top=regular(sides, top) + middle, inner_top=regular(sides, top - thick) + middle)
    crown = top + 0.45
    b.hollow(regular(sides, top - 0.02) + middle, regular(sides, top - thick) + middle, height - 0.7, height, "trim",
             top=regular(sides, crown) + middle)
    b.prism(regular(sides, crown) + middle, height, height + 0.25, "trim")
    b.hollow(regular(sides, crown) + middle, regular(sides, crown - 0.4) + middle, height + 0.25, height + 0.95, "stone")
    count = max(6, round(2.0 * math.pi * crown / 1.7))
    for k in range(count):
        place = up_at(*at, 0.0, 2.0 * math.pi * (k + 0.5) / count)
        b.box(crown - 0.4, crown, -0.45, 0.45, height + 0.95, height + 1.75, "stone", place=place)
    for level in floors:
        inside = radius + (top - radius) * level / height - thick
        b.prism(regular(sides, inside + 0.05) + middle, level - 0.18, level, "wood")
    for level, toward in slits:
        out = radius - 0.5 * thick
        b.opening((at[0] + out * math.cos(toward), at[1] + out * math.sin(toward), level), toward, 0.35, 1.5, thick,
                  arched=False)


def _column(b: Masonry, at: tuple[float, float], radius: float, z0: float, z1: float, slot: str = "stone",
            sides: int = 16) -> None:
    """A column with a foot, a shaft that swells a little, and a capital."""
    tall = z1 - z0
    b.box(-1.35 * radius, 1.35 * radius, -1.35 * radius, 1.35 * radius, z0, z0 + 0.35 * radius, slot,
          place=up_at(*at, 0.0))
    b.turned(((1.25 * radius, z0 + 0.35 * radius), (1.25 * radius, z0 + 0.6 * radius), (radius, z0 + 0.8 * radius),
              (0.98 * radius, z0 + 0.4 * tall), (0.8 * radius, z1 - 1.0 * radius), (0.86 * radius, z1 - 0.9 * radius),
              (1.3 * radius, z1 - 0.45 * radius)), sides, slot, at=at, turn=math.pi / sides)
    b.box(-1.4 * radius, 1.4 * radius, -1.4 * radius, 1.4 * radius, z1 - 0.45 * radius, z1, "trim", place=up_at(*at, 0.0))


def _roof(b: Masonry, outline: Floats, z: float, **settings: Any) -> None:
    made = shapes.roof([(float(x), float(y), z) for x, y in outline], **settings)
    b.adopt(made, Matrix(), "roof")


def _monolith(b: Masonry, rng: np.random.Generator, at: tuple[float, float], size: tuple[float, float, float],
              turn: float,
              z: float = -0.5) -> None:
    """A rough standing stone, a little narrower at its top."""
    wide, deep, tall = size
    count = 9
    angle = np.sort(np.arange(count) + rng.uniform(-0.3, 0.3, count)) * 2.0 * math.pi / count
    outline = np.column_stack((np.cos(angle), np.sin(angle)))
    outline = np.sign(outline) * np.abs(outline) ** 0.55 * np.array((wide, deep)) / 2.0  # squarish
    cos, sin = math.cos(turn), math.sin(turn)
    lean = rng.normal(0.0, 0.035, 2) * tall
    rings: list[Floats] = []
    for share, times in ((0.0, 1.04), (0.3, 1.0), (0.65, 0.95), (0.93, 0.84), (1.0, 0.66)):
        ring = outline * times * (1.0 + rng.normal(0.0, 0.035, (count, 1))) + lean * share
        height = z + (tall - z) * share + (rng.normal(0.0, 0.03 * wide, count) if share == 1.0 else 0.0)
        rings.append(np.column_stack((at[0] + ring[:, 0] * cos - ring[:, 1] * sin,
                                      at[1] + ring[:, 0] * sin + ring[:, 1] * cos,
                                      np.full(count, height))))
    b.loft(rings, "stone")


# -- The kinds ------------------------------------------------------------------------------------


def _watchtower(b: Masonry, rng: np.random.Generator) -> None:
    height = float(rng.uniform(13.0, 16.0))
    turns = [(level, -0.5 * math.pi + k * 2.1) for k, level in enumerate(np.arange(4.5, height - 2.0, 2.6))]
    _round_tower(b, (0.0, 0.0), 3.4, height, floors=(4.2, 8.4, height - 2.2), slits=turns)
    b.opening((0.0, -3.1, 0.1), -0.5 * math.pi, 1.3, 2.5, 1.4)
    if rng.random() < 0.6:  # with a hat on
        for k in range(6):
            angle = 2.0 * math.pi * k / 6
            foot = (2.7 * math.cos(angle), 2.7 * math.sin(angle))
            b.beam((*foot, height + 0.2), (*foot, height + 3.0), 0.22, 0.22, "wood")
        b.turned(((3.9, height + 2.9), (3.95, height + 3.05), (0.0, height + 7.2)), 20, "roof")


def _castle(b: Masonry, rng: np.random.Generator) -> None:
    half, wall, thick = 20.0, 8.0, 1.8
    outer, inner = _square(half, half), _square(half - thick, half - thick)
    b.hollow(outer, inner, -0.6, wall, "stone")
    b.hollow(outer * 1.012, outer * 0.99, wall - 0.4, wall - 0.05, "trim")
    _merlons(b, outer, wall, 1.5, 0.5)
    for x, y in outer:
        turn = math.atan2(float(y), float(x))
        _round_tower(b, (float(x), float(y)), 3.6, 12.5 + float(rng.uniform(0.0, 1.5)), floors=(4.0, 8.0),
                     slits=((5.0, turn), (9.0, turn + 0.7), (9.0, turn - 0.7)))
    for x in (-3.9, 3.9):  # the gate, between two towers of its own
        _round_tower(b, (x, -half - 0.4), 2.4, 10.5, floors=(5.0,), slits=((6.0, -0.5 * math.pi), (2.5, -0.5 * math.pi)),
                     sides=16)
    b.box(-3.0, 3.0, -half - 1.6, -half + 2.4, 5.2, 10.0, "stone")
    _merlons(b, np.array(((-3.0, -half - 1.6), (3.0, -half - 1.6), (3.0, -half + 2.4), (-3.0, -half + 2.4))), 10.0, 1.2,
             0.45)
    b.opening((0.0, -half, -0.2), -0.5 * math.pi, 3.4, 4.8, 5.0)
    # The keep, near the back.
    x, y, tall, middle = 6.5, 5.5, float(rng.uniform(16.0, 19.0)), np.array((0.0, 5.0))
    b.hollow(_square(x + 0.4, y + 0.4) + middle, _square(x - 1.2, y - 1.2) + middle, -0.6, 1.4, "stone",
             top=_square(x + 0.05, y + 0.05) + middle)
    b.hollow(_square(x, y) + middle, _square(x - 1.2, y - 1.2) + middle, 1.3, tall, "stone")
    for level in (4.5, 8.8, 13.0, tall - 0.6):
        b.prism(_square(x - 1.15, y - 1.15) + middle, level - 0.2, level, "wood")
    b.hollow(_square(x + 0.3, y + 0.3) + middle, _square(x - 1.2, y - 1.2) + middle, tall - 0.1, tall + 0.3, "trim")
    _merlons(b, _square(x + 0.3, y + 0.3) + middle, tall + 0.3, 1.5, 0.5)
    b.opening((0.0, middle[1] - y, 1.2), -0.5 * math.pi, 1.6, 3.0, 2.0)
    for level in (5.6, 10.0):
        for way in (-0.5 * math.pi, 0.5 * math.pi):
            for across in (-3.2, 0.0, 3.2):
                b.opening((across, middle[1] + math.copysign(y, way), level), way, 0.9, 2.0, 1.6)
        for way in (0.0, math.pi):
            for across in (-2.2, 2.2):
                b.opening((x if way == 0.0 else -x, middle[1] + across, level), way, 0.9, 2.0, 1.6)


def _temple(b: Masonry, _rng: np.random.Generator) -> None:
    across, along, space, radius, high = 6, 11, 2.7, 0.52, 6.4
    half = np.array(((across - 1) * space / 2.0, (along - 1) * space / 2.0))
    for k in range(3):  # its steps
        out = half + 1.0 + 0.45 * (2 - k)
        b.prism(_square(*out), -0.5 if k == 0 else 0.38 * k, 0.38 * (k + 1), "stone")
    floor = 1.14
    top = floor + high
    for i in range(across):
        for j in range(along):
            if i in (0, across - 1) or j in (0, along - 1):
                _column(b, (float(i * space - half[0]), float(j * space - half[1])), radius, floor, top)
    beam = half + 0.5
    b.hollow(_square(*beam), _square(*(half - 0.5)), top, top + 0.75, "stone")
    b.hollow(_square(*(beam + 0.08)), _square(*(half - 0.5)), top + 0.75, top + 1.45, "trim")
    for k in range(2 * across - 1):  # the blocks along the frieze
        x = -half[0] + k * space / 2.0
        for y in (-beam[1] - 0.12, beam[1] - 0.05):
            b.box(x - 0.3, x + 0.3, y, y + 0.17, top + 0.8, top + 1.42, "stone")
    for k in range(2 * along - 1):
        y = -half[1] + k * space / 2.0
        for x in (-beam[0] - 0.12, beam[0] - 0.05):
            b.box(x, x + 0.17, y - 0.3, y + 0.3, top + 0.8, top + 1.42, "stone")
    out = beam + 0.45
    b.hollow(_square(*out), _square(*(half - 0.5)), top + 1.45, top + 1.72, "trim")
    eaves, pitch = top + 1.72, 16.0
    rise = float(out[0]) * math.tan(math.radians(pitch))
    for y in (-beam[1], beam[1] - 0.5):  # the gables
        ring = np.array(((-out[0], y, eaves), (out[0], y, eaves), (0.0, y, eaves + rise)))
        b.loft([ring, ring + np.array((0.0, 0.5, 0.0))], "stone")
    _roof(b, _square(*out), eaves, kind="GABLE", pitch=pitch, overhang=0.12, thickness=0.22)
    room = half - space * np.array((1.0, 1.6))
    b.hollow(_square(*(room + 0.3)), _square(*(room - 0.3)), floor, top + 0.3, "stone")
    b.opening((0.0, -float(room[1]), floor), -0.5 * math.pi, 2.2, 4.4, 0.8, arched=False)


def _chapel(b: Masonry, rng: np.random.Generator) -> None:
    b.box(-4.7, 4.7, -7.2, 12.2, -0.6, 0.1, "trim")
    b.box(-3.2, 3.2, -12.6, -6.4, -0.6, 0.14, "trim")
    for corners, floors, roof in (([(-4.5, -7.0), (4.5, -7.0), (4.5, 12.0), (-4.5, 12.0)], 2, "GABLE"),
                                  ([(-3.0, -12.4), (3.0, -12.4), (3.0, -6.6), (-3.0, -6.6)], 4, "FLAT")):
        made = building.mass(corners, floors=floors, style="GOTHIC", roof=roof, seed=int(rng.integers(2**31)),
                             name="agent_chapel")
        height = max((obj.matrix_world @ v.co).z for obj in made.objects for v in cast(bpy.types.Mesh, obj.data).vertices)
        for obj in list(made.objects):
            b.adopt(obj, obj.matrix_world.copy(), None)
        bpy.data.collections.remove(made)
    middle = np.array((0.0, -9.5))
    b.loft([np.column_stack((_square(3.3, 3.2) + middle, np.full(4, height - 0.2))),
            np.column_stack((_square(2.5, 2.4) + middle, np.full(4, height + 2.0))),
            np.column_stack((_square(0.06, 0.06) + middle, np.full(4, height + 13.0)))], "roof")
    b.turned(((0.0, height + 12.4), (0.22, height + 12.7), (0.22, height + 12.95), (0.05, height + 13.2),
              (0.03, height + 15.0),
              (0.0, height + 15.05)), 8, "metal", at=(0.0, -9.5))


def _stone_circle(b: Masonry, rng: np.random.Generator) -> None:
    count, radius = 14, 11.0
    for k in range(count):
        angle = 2.0 * math.pi * (k + 0.5) / count
        _monolith(b, rng, (radius * math.cos(angle), radius * math.sin(angle)),
                  (2.0, 1.1, 4.2 + float(rng.normal(0.0, 0.08))),
                  angle + 0.5 * math.pi)
    for k in range(count):  # what lies across them, from one's middle to the next's
        angle = 2.0 * math.pi * (k + 1.0) / count
        reach = 2.0 * radius * math.sin(math.pi / count)
        place = up_at(radius * math.cos(angle) * 0.985, radius * math.sin(angle) * 0.985, 0.0, angle + 0.5 * math.pi)
        b.box(-0.49 * reach, 0.49 * reach, -0.5, 0.5, 4.1, 4.95 + float(rng.uniform(-0.05, 0.1)), "stone", place=place)
    for k in range(5):  # five gates of three stones within
        angle = math.radians(-90.0 + 180.0 + (k - 2) * 52.0)
        middle = np.array((5.6 * math.cos(angle), 5.6 * math.sin(angle)))
        along = np.array((-math.sin(angle), math.cos(angle)))
        tall = 5.4 + 0.5 * (2 - abs(k - 2))
        for side in (-1.0, 1.0):
            spot = middle + along * side * 1.35
            _monolith(b, rng, (float(spot[0]), float(spot[1])), (1.9, 1.2, tall), angle + 0.5 * math.pi)
        b.box(-2.5, 2.5, -0.6, 0.6, tall - 0.12, tall + 0.85, "stone",
              place=up_at(float(middle[0]), float(middle[1]), 0.0, angle + 0.5 * math.pi))
    b.box(-2.2, 2.2, -0.6, 0.6, -0.3, 0.55, "trim", place=up_at(0.0, 1.0, 0.0, 0.08))


def _aqueduct(b: Masonry, _rng: np.random.Generator) -> None:
    def tier(count: int, bay: float, pier: float, z: float, height: float, deep: float) -> None:
        for k in range(count):
            made = shapes.arch(bay - pier, height - 1.1, deep, kind="ROUND", wall=(bay, height), segments=14,
                               name="agent_bay")
            b.adopt(made, Matrix.Translation(((k - (count - 1) / 2.0) * bay, 0.0, z)), "stone")

    tier(6, 9.0, 2.4, -0.6, 13.0, 3.2)
    b.box(-27.3, 27.3, -1.85, 1.85, 12.4, 12.95, "trim")
    tier(12, 4.5, 1.4, 12.95, 6.2, 2.2)
    b.box(-27.2, 27.2, -1.35, 1.35, 19.15, 19.55, "trim")
    for y in (-1.1, 0.7):
        b.box(-27.0, 27.0, y, y + 0.4, 19.55, 20.8, "stone")
    for k in range(7):  # what the feet stand on
        b.box(-1.6, 1.6, -2.0, 2.0, -0.6, 0.9, "trim", place=up_at((k - 3.0) * 9.0, 0.0, 0.0))


def _obelisk(b: Masonry, _rng: np.random.Generator) -> None:
    for k in range(3):
        b.prism(_square(3.0 - 0.6 * k, 3.0 - 0.6 * k), -0.5 if k == 0 else 0.4 * k, 0.4 * (k + 1), "stone")
    b.prism(_square(1.25, 1.25), 1.2, 3.0, "trim")
    b.prism(_square(1.45, 1.45), 3.0, 3.3, "trim")
    b.prism(_square(1.0, 1.0), 3.3, 17.0, "stone", top=_square(0.66, 0.66))
    b.loft([np.column_stack((_square(0.68, 0.68), np.full(4, 17.0))),
            np.column_stack((_square(0.02, 0.02), np.full(4, 18.5)))], "metal")


def _lighthouse(b: Masonry, _rng: np.random.Generator) -> None:
    sides, bands, height, low, high, thick = 24, 5, 21.0, 4.0, 2.7, 0.7
    b.hollow(regular(sides, low + 0.6), regular(sides, low - thick), -0.8, 0.8, "trim")
    for k in range(bands):
        a, c = low + (high - low) * k / bands, low + (high - low) * (k + 1) / bands
        b.hollow(regular(sides, a), regular(sides, a - thick), 0.8 + height * k / bands, 0.8 + height * (k + 1) / bands,
                 "stone" if k % 2 == 0 else "paint", top=regular(sides, c), inner_top=regular(sides, c - thick))
    top = 0.8 + height
    b.hollow(regular(sides, high), regular(sides, 0.8), top - 0.7, top, "trim", top=regular(sides, high + 1.1))
    b.prism(regular(sides, high + 1.2), top, top + 0.22, "trim")
    for k in range(14):
        angle = 2.0 * math.pi * k / 14
        spot = ((high + 1.05) * math.cos(angle), (high + 1.05) * math.sin(angle))
        b.beam((*spot, top + 0.2), (*spot, top + 1.3), 0.06, 0.06, "metal")
    for z in (0.7, 1.28):
        b.hollow(regular(28, high + 1.08), regular(28, high + 1.02), top + z, top + z + 0.06, "metal")
    b.hollow(regular(12, 1.95), regular(12, 1.7), top + 0.2, top + 1.0, "stone")
    b.hollow(regular(12, 1.85), regular(12, 1.8), top + 1.0, top + 3.2, "glass")
    for x, y in regular(12, 1.87):
        b.beam((float(x), float(y), top + 0.95), (float(x), float(y), top + 3.25), 0.08, 0.08, "metal")
    b.turned(((0.35, top + 0.2), (0.35, top + 1.3), (0.7, top + 1.6), (0.75, top + 2.1), (0.7, top + 2.6),
              (0.0, top + 2.9)), 12, "light")
    b.turned(((2.15, top + 3.15), (2.2, top + 3.3), (1.7, top + 4.1), (0.8, top + 4.7), (0.18, top + 4.9),
              (0.12, top + 5.3), (0.24, top + 5.55),
              (0.05, top + 5.8), (0.0, top + 7.0)), 16, "metal")
    b.opening((0.0, -low, 0.7), -0.5 * math.pi, 1.2, 2.4, 1.5)
    for k in range(5):
        toward = -0.5 * math.pi + 1.3 * (k + 1)
        out = low + (high - low) * (3.2 * (k + 1)) / height
        b.opening((out * math.cos(toward), out * math.sin(toward), 0.8 + 3.2 * (k + 1)), toward, 0.6, 1.2, 1.0)


def _windmill(b: Masonry, rng: np.random.Generator) -> None:
    sides, low, high, height, thick = 8, 3.9, 2.6, 9.5, 0.5
    turn = math.pi / sides
    b.hollow(regular(sides, low + 0.25, turn), regular(sides, low - thick, turn), -0.6, 0.7, "trim")
    b.hollow(regular(sides, low, turn), regular(sides, low - thick, turn), 0.6, height, "stone",
             top=regular(sides, high, turn), inner_top=regular(sides, high - thick, turn))
    for level in (3.2, 6.3, height):
        inside = low + (high - low) * (level - 0.6) / (height - 0.6) - thick
        b.prism(regular(sides, inside + 0.05, turn), level - 0.16, level, "wood")
    b.turned(((high + 0.35, height - 0.05), (high + 0.4, height + 0.15), (high * 0.86, height + 1.5),
              (high * 0.5, height + 2.5),
              (0.0, height + 2.9)), sides, "roof", turn=turn)
    b.opening((0.0, -low + 0.1, 0.1), -0.5 * math.pi, 1.2, 2.3, 1.2)
    for k, level in enumerate((4.2, 4.2, 7.0)):
        toward = -0.5 * math.pi + (0.25, 1.0, 0.5)[k] * math.pi * (1.0 if k != 1 else -0.5)
        out = low + (high - low) * level / height
        b.opening((out * math.cos(toward), out * math.sin(toward), level), toward, 0.7, 1.1, 0.9)
    # The sails, on a shaft that comes out of the cap.
    hub = np.array((0.0, -high - 1.15, height + 1.0))
    b.beam((0.0, 0.6, height + 1.05), (hub - np.array((0.0, 0.25, 0.0))).tolist(), 0.42, 0.42, "wood")
    start = float(rng.uniform(0.0, 0.5 * math.pi))
    for k in range(4):
        angle = start + 0.5 * math.pi * k
        out = np.array((math.cos(angle), 0.0, math.sin(angle)))
        across = np.array((-math.sin(angle), 0.0, math.cos(angle)))
        b.beam(hub.tolist(), (hub + 7.6 * out).tolist(), 0.2, 0.2, "wood")
        for i in range(9):
            at = hub + (1.5 + 0.74 * i) * out
            b.beam((at - 0.25 * across).tolist(), (at + 1.35 * across).tolist(), 0.07, 0.07, "wood")
        for reach in (0.6, 1.3):
            b.beam((hub + 1.45 * out + reach * across).tolist(), (hub + 7.5 * out + reach * across).tolist(), 0.07, 0.07,
                   "wood")
        ring = np.array([hub + along * out + side * across for along,
                         side in ((1.5, 0.14), (7.4, 0.14), (7.4, 1.3), (1.5, 1.3))])
        b.loft([ring + np.array((0.0, 0.05, 0.0)), ring + np.array((0.0, 0.075, 0.0))], "paint")


def _torii(b: Masonry, _rng: np.random.Generator) -> None:
    span, high = 3.3, 6.6
    for side in (-1.0, 1.0):
        x = side * span
        b.turned(((0.75, -0.5), (0.75, 0.25), (0.62, 0.4)), 16, "stone", at=(x, 0.0))
        rings = [np.column_stack((regular(16, 0.42) * times + np.array((x * lean, 0.0)), np.full(16, z)))
                 for z, times, lean in ((0.38, 1.0, 1.04), (3.0, 0.95, 1.02), (high, 0.88, 1.0))]
        b.loft(rings, "paint")
    b.box(-span - 1.15, span + 1.15, -0.2, 0.2, 4.75, 5.3, "paint")
    b.box(-0.2, 0.2, -0.16, 0.16, 5.25, high + 0.05, "paint")
    for bottom, thick, deep, reach, slot in ((high, 0.42, 0.36, 1.55, "paint"), (high + 0.4, 0.34, 0.52, 1.95, "roof")):
        rings = []
        for t in np.linspace(-1.0, 1.0, 15):  # it sweeps up to its ends
            x, up = float(t) * (span + reach), 0.55 * float(t) ** 4
            rings.append(np.array([(x, y, bottom + up + z) for y,
                                   z in ((-deep, 0.0), (deep, 0.0), (deep, thick * 0.8), (0.0, thick),
                                                                       (-deep, thick * 0.8))]))
        b.loft(rings, slot)


def _pagoda(b: Masonry, _rng: np.random.Generator) -> None:
    for k in range(2):
        b.prism(_square(6.6 - 0.7 * k, 6.6 - 0.7 * k), -0.5 if k == 0 else 0.5, 0.5 * (k + 1), "stone")
    z, half = 1.0, 3.9
    for tier in range(5):
        tall = 3.0 * 0.93**tier
        b.hollow(_square(half, half), _square(half - 0.25, half - 0.25), z, z + tall, "wood")
        b.prism(_square(half - 0.2, half - 0.2), z, z + 0.15, "wood")
        for i in range(4):  # posts, and a rail round each floor
            for x, y in ((-half + i * 2.0 * half / 3.0, -half), (half, -half + i * 2.0 * half / 3.0),
                         (half - i * 2.0 * half / 3.0, half),
                         (-half, half - i * 2.0 * half / 3.0)):
                b.box(-0.17, 0.17, -0.17, 0.17, z, z + tall + 0.02, "paint", place=up_at(x, y, 0.0))
        b.hollow(_square(half + 0.12, half + 0.12), _square(half - 0.05, half - 0.05), z + tall - 0.45, z + tall - 0.1,
                 "paint")
        for way in range(4):
            toward = 0.5 * math.pi * way
            b.opening((half * math.cos(toward), half * math.sin(toward), z + 0.2), toward, 1.1 * 0.93**tier, tall - 0.95,
                      0.5, arched=False)
        _roof(b, _square(half, half), z + tall - 0.05, kind="HIP", pitch=26.0, overhang=1.7 * 0.93**tier, thickness=0.2,
              eave_curve=0.45)
        smaller = half * 0.86
        z += tall + (half - smaller) * math.tan(math.radians(26.0)) + 0.1
        half = smaller
    top = z + half * math.tan(math.radians(26.0)) * 0.55
    b.turned(((0.5, top - 0.5), (0.5, top), (0.12, top + 0.25), (0.1, top + 0.6)) + tuple(
        (radius, top + 0.75 + 0.42 * k + lift) for k in range(7)
        for radius, lift in ((0.1, 0.0), (0.42 - 0.04 * k, 0.1), (0.42 - 0.04 * k, 0.18), (0.1, 0.26)))
        + ((0.1, top + 4.0), (0.2, top + 4.2), (0.0, top + 4.9)), 12, "metal")


def _gate(b: Masonry, _rng: np.random.Generator) -> None:
    x, y = 7.6, 2.6
    b.box(-x - 0.25, x + 0.25, -y - 0.25, y + 0.25, -0.5, 1.0, "trim")
    b.box(-x, x, -y, y, 1.0, 10.6, "stone")
    b.box(-x - 0.55, x + 0.55, -y - 0.95, y + 0.95, 10.6, 11.2, "trim")
    b.box(-x + 0.2, x - 0.2, -y + 0.1, y - 0.1, 11.2, 14.0, "stone")
    b.box(-x - 0.05, x + 0.05, -y - 0.15, y + 0.15, 14.0, 14.4, "trim")
    b.opening((0.0, 0.0, -0.6), -0.5 * math.pi, 4.4, 8.6, 6.0)
    for side in (-1.0, 1.0):
        b.opening((side * 4.95, 0.0, -0.6), -0.5 * math.pi, 1.9, 5.0, 6.0)
        for face in (-1.0, 1.0):
            for place in (3.05, 6.85):
                b.box(-0.7, 0.7, -0.62, 0.62, 0.95, 2.4, "trim", place=up_at(side * place, face * (y + 0.35), 0.0))
                _column(b, (side * place, face * (y + 0.35)), 0.42, 2.4, 10.62)
            b.box(-1.2, 1.2, -0.06, 0.06, 6.2, 8.4, "trim", place=up_at(side * 4.95, face * y, 0.0))
    for face in (-1.0, 1.0):
        b.box(-4.6, 4.6, -0.06, 0.06, 11.7, 13.5, "trim", place=up_at(0.0, face * (y - 0.1), 0.0))


def _pyramid(b: Masonry, _rng: np.random.Generator) -> None:
    tiers, rise, half, step = 8, 2.0, 18.0, 1.75
    for k in range(tiers):
        out = half - step * k
        b.prism(_square(out, out), -0.5 if k == 0 else rise * k, rise * (k + 1) - 0.25, "stone",
                top=_square(out - 0.35, out - 0.35))
        b.prism(_square(out - 0.15, out - 0.15), rise * (k + 1) - 0.25, rise * (k + 1), "trim")
    top = tiers * rise
    steps = 40
    for way in range(4):
        turn = Matrix.Rotation(0.5 * math.pi * way, 4, 'Z')
        for i in range(steps):
            near = half + 1.6 - (step * tiers + 1.4) * i / steps
            b.box(-2.4, 2.4, -near, -near + 1.0, max(-0.5, top * i / steps - 1.0), top * (i + 1) / steps, "trim",
                  place=turn)
        for side in (-1.0, 1.0):  # what runs up beside the steps
            ring = np.array(((side * 2.4, -half - 1.9, -0.5), (side * 3.1, -half - 1.9, -0.5),
                             (side * 3.1, -half - 1.9, 0.7), (side * 2.4, -half - 1.9, 0.7)))
            over = ring + np.array((0.0, step * tiers + 1.6, top - 0.2))
            matrix = np.array(turn)[:3, :3].T
            b.loft([ring @ matrix, over @ matrix], "stone")
    room = 3.1
    b.hollow(_square(room, room), _square(room - 0.7, room - 0.7), top - 0.1, top + 3.6, "stone")
    b.prism(_square(room + 0.35, room + 0.35), top + 3.6, top + 4.2, "trim")
    b.prism(_square(room - 0.3, room - 0.3), top + 4.2, top + 6.6, "stone", top=_square(1.6, 1.0))
    for way in range(4):
        toward = 0.5 * math.pi * way
        b.opening((room * math.cos(toward), room * math.sin(toward), top), toward, 1.5, 2.5, 1.2, arched=False)


_MARBLE: Look = ("STONE", {"stone": "LIMESTONE", "colour": (0.66, 0.62, 0.54), "dark": (0.42, 0.37, 0.29), "layers": 0.1,
                           "cracks": 0.12})
_SAND: Look = ("BRICKS", {"colour": (0.5, 0.37, 0.22), "second": (0.4, 0.28, 0.16), "mortar": (0.24, 0.17, 0.1),
                          "width": 0.9, "height": 0.45,
                          "gap": 0.014, "vary": 0.6, "worn": 0.35, "dirt": 0.15})
_WHITE: Look = ("PLASTER", {"colour": (0.74, 0.73, 0.69), "worn": 0.12, "dirt": 0.15})

#: Every kind there is, by name.
KINDS: dict[str, Landmark] = {
    "WATCHTOWER": Landmark(_watchtower, "HEIGHT", 21.5, 4.5, "A round stone tower with battlements"),
    "CASTLE": Landmark(_castle, "HEIGHT", 19.5, 32.5, "Four towers, a wall round a yard, a gate and a keep"),
    "TEMPLE": Landmark(_temple, "HEIGHT", 11.7, 17.7, "Columns on steps, under a low roof",
                       {"stone": _MARBLE, "trim": _MARBLE, "roof": ("BRICKS", {
                           "colour": (0.4, 0.16, 0.08), "second": (0.3, 0.11, 0.055), "mortar": (0.12, 0.05, 0.03),
                                                                               "width": 0.42,
                           "height": 0.5, "gap": 0.02, "vary": 0.6, "worn": 0.2})}),
    "CHAPEL": Landmark(_chapel, "OPEN", 32.0, 13.5, "A church with pointed windows and a spire"),
    "STONE_CIRCLE": Landmark(_stone_circle, "OPEN", 7.2, 12.0, "Standing stones with others laid across them",
                             {"stone": ("STONE", {"stone": "GRANITE", "colour": (0.3, 0.29, 0.27), "speckle": 0.4,
                                                  "cracks": 0.3})}),
    "AQUEDUCT": Landmark(_aqueduct, "OPEN", 20.8, 28.8, "Two rows of arches that carried water"),
    "OBELISK": Landmark(_obelisk, "ROAD", 18.5, 4.3, "A pointed pillar with a gilded tip",
                        {"stone": ("STONE", {"stone": "GRANITE", "colour": (0.44, 0.31, 0.26), "dark": (0.2, 0.13, 0.11),
                                             "cracks": 0.1}),
                         "metal": ("METAL", {"metal": "GOLD", "roughness": 0.2})}),
    "LIGHTHOUSE": Landmark(_lighthouse, "SHORE", 28.8, 4.8, "A white tower with red bands and a light", {
        "stone": _WHITE, "paint": ("PLASTER", {"colour": (0.5, 0.045, 0.03), "worn": 0.12, "dirt": 0.15}),
        "metal": ("PAINTED_METAL", {"colour": (0.07, 0.075, 0.08), "worn": 0.2})}),
    "WINDMILL": Landmark(_windmill, "HEIGHT", 18.1, 8.6, "Eight walls, a turning cap and four sails", {
        "stone": _WHITE, "paint": ("FABRIC", {"colour": (0.62, 0.55, 0.42)}),
        "roof": ("PLANKS", {"wood": "GREY", "worn": 0.4})}),
    "TORII": Landmark(_torii, "SHORE", 7.9, 5.4, "The red gate of a shrine", {
        "paint": ("WOOD", {"colour": (0.52, 0.055, 0.02), "dark": (0.4, 0.035, 0.012), "varnish": 0.4}),
        "roof": ("WOOD", {"colour": (0.03, 0.028, 0.026), "dark": (0.015, 0.014, 0.013), "varnish": 0.3})}),
    "PAGODA": Landmark(_pagoda, "HEIGHT", 21.0, 9.4, "Five floors with a sweeping roof each", {
        "paint": ("WOOD", {"colour": (0.42, 0.05, 0.022), "dark": (0.3, 0.03, 0.013), "varnish": 0.4}),
        "wood": ("PLASTER", {"colour": (0.64, 0.6, 0.5), "worn": 0.05}),
        "metal": ("METAL", {"metal": "BRONZE", "tarnish": 0.3})}),
    "GATE": Landmark(_gate, "ROAD", 14.4, 9.0, "A triumphal arch: three passages between columns",
                     {"stone": _MARBLE, "trim": _MARBLE}),
    "PYRAMID": Landmark(_pyramid, "OPEN", 22.6, 25.6, "Eight steps with stairs up each side and a shrine on top", {
        "stone": _SAND, "trim": ("STONE", {"stone": "SANDSTONE", "cracks": 0.2})}),
}
