# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
Furniture and the things that lie about: each kind (``PIECES``) put together from boards, cushions and
turned parts in a style's own way.

A piece stands on z = 0 about the origin, its front to -Y and its back at +Y. What hangs on a wall has
its back at y = 0; what hangs from a ceiling has its top at z = 0.
"""

from __future__ import annotations

__all__ = ("PIECES", "Kit", "Lamp", "Piece", "Top")

import functools
import math
import random
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np

from ._shape import Point, Shape, turned
from .looks import STYLES, Style, palette

Colour = tuple[float, float, float]


@dataclass(frozen=True)
class Top:
    """A place on a piece to put things: x0, y0, x1, y1, how high it is, and how much room is above it."""

    x0: float
    y0: float
    x1: float
    y1: float
    z: float
    room: float = 0.6


@dataclass(frozen=True)
class Lamp:
    """A light a piece gives: where, how strong in watts, its colour and the size of what shines."""

    at: tuple[float, float, float]
    power: float
    colour: Colour = (1.0, 0.72, 0.44)
    radius: float = 0.05


@dataclass(frozen=True)
class Piece:
    """
    A piece of furniture, not yet in the file.

    :ivar clear: The room it needs before it, to be used.
    :ivar hangs: ``""``, ``WALL`` or ``CEILING``.
    :ivar extra: Object properties its materials read.
    """

    label: str
    shape: Shape
    tops: tuple[Top, ...] = ()
    lamps: tuple[Lamp, ...] = ()
    clear: float = 0.0
    hangs: str = ""
    extra: Mapping[str, tuple[float, ...]] = field(default_factory=dict[str, tuple[float, ...]])

    @functools.cached_property
    def bounds(self) -> tuple[float, float, float, float, float, float]:
        """The least x, y and z of it, then the greatest."""
        low, high = self.shape.bounds()
        return float(low[0]), float(low[1]), float(low[2]), float(high[0]), float(high[1]), float(high[2])


class Kit:
    """What pieces are made with: a style, what each part is made in, and chance."""

    def __init__(self, style: str = "MODERN", seed: int = 0, *, lit: bool = True, looks: Mapping[str, str]
                 | None = None) -> None:
        self.name: str = style
        self.style: Style = STYLES[style]
        self.looks: dict[str, str] = dict(palette(style, seed) if looks is None else looks)
        self.lit: bool = lit
        self.chance: random.Random = random.Random(f"{style}/{seed}")

    def shape(self) -> Shape:
        return Shape(self.chance.randrange(2**31))

    def look(self, slot: str) -> str:
        """The look of a slot: a part of the palette, or a look by its own name."""
        return self.looks.get(slot, slot)

    def bulb(self) -> str:
        return "BULB" if self.lit else "UNLIT_BULB"

    def shade(self) -> str:
        return "SHADE" if self.lit else "UNLIT_SHADE"


# -- Parts pieces have in common -------------------------------------------------------------------


def _legs(k: Kit, s: Shape, w: float, d: float, h: float, slot: str = "wood", *, inset: float = 0.04,
          slim: float = 1.0) -> None:
    """Four legs under something ``w`` by ``d``, up to ``h``, as the style has them."""
    kind = k.style.legs
    x, y = w / 2.0 - inset, d / 2.0 - inset
    if kind == "STEEL":
        t = 0.028 * slim
        for sx in (-1.0, 1.0):  # a frame at each end
            _ = s.boxes("metal", ((sx * x, -y, 0.0), (t, t, h)), ((sx * x, y, 0.0), (t, t, h)),
                        ((sx * x, 0.0, 0.0), (t, 2.0 * y - t, t)), bevel=0.002)
        _ = s.box((0.0, y, 0.12 * h), (2.0 * x - t, t * 0.8, t * 0.8), "metal", bevel=0.002)
        return
    for sx, sy in ((-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)):
        if kind == "TAPER":
            r = 0.021 * slim * (h / 0.7) ** 0.35
            _ = s.rod([(sx * (x + 0.012), sy * (y + 0.012), 0.0), (sx * (x - 0.02 * h), sy * (y - 0.02 * h), h)],
                      (0.6 * r, 1.05 * r),
                      slot, sides=12)
        elif kind == "TURNED":
            r = 0.03 * slim * (h / 0.7) ** 0.4
            _ = s.lathe((sx * x, sy * y, 0.0), [(q * r, z * h) for q, z in turned(
                (0.45, 0.0), (0.62, 0.02), (0.62, 0.05), (0.42, 0.08), (0.55, 0.3), (0.92, 0.52), (0.78, 0.6),
                (0.5, 0.64),
                (0.95, 0.67), (0.95, 0.7), (0.6, 0.73), (0.9, 0.76), (1.0, 0.78))], slot, sides=12)
            _ = s.box((sx * x, sy * y, 0.78 * h), (1.9 * r, 1.9 * r, 0.22 * h), slot, bevel=0.003)
        else:
            t = 0.066 * slim * (h / 0.7) ** 0.3
            _ = s.box((sx * x, sy * y, 0.0), (t, t, h), slot, bevel=0.008, taper=0.9)


def _board(k: Kit, s: Shape, at: Point, w: float, d: float, t: float, slot: str = "wood") -> None:
    """A top: one board, or in a rustic style planks side by side."""
    x, y, z = at
    if k.style.legs == "PLANK" and d > 0.3:
        count = max(2, round(d / 0.16))
        each = d / count
        for i in range(count):
            _ = s.box((x + k.chance.uniform(-0.004, 0.004), y - d / 2.0 + (i + 0.5) * each,
                       z + k.chance.uniform(-0.0015, 0.0)),
                      (w, each - 0.003, t), slot, bevel=0.005)
        return
    _ = s.box((x, y, z), (w, d, t), slot, bevel=k.style.bevel)
    if k.style.legs == "TURNED":  # a moulding under the edge
        _ = s.box((x, y, z - 0.012), (w - 0.03, d - 0.03, 0.014), slot, bevel=0.005)


def _pull(k: Kit, s: Shape, x: float, y: float, z: float, *, upright: bool, long: float = 0.14) -> None:
    """A knob or a bar to open something by, standing out of a front at ``y``."""
    if k.style.legs == "TURNED":
        _ = s.place((x, y, z), tilt=90.0).lathe((0.0, 0.0, 0.0), [(0.006, 0.0), (0.006, 0.012), (0.014, 0.017),
                                                                  (0.015, 0.024), (0.0, 0.031)],
                                               "metal", sides=10).place()
    elif k.style.legs == "PLANK":
        r = 0.026
        ring = [(x + r * math.cos(a), y - 0.016, z + r * math.sin(a))
                for a in np.linspace(0.0, 2.0 * math.pi, 10, endpoint=False)]
        _ = s.rod(ring, 0.004, "metal", sides=6, closed=True)
        _ = s.box((x, y - 0.008, z + r - 0.012), (0.03, 0.014, 0.024), "metal", bevel=0.002)
    else:
        half = long / 2.0
        a, b = ((x, z - half), (x, z + half)) if upright else ((x - half, z), (x + half, z))
        out = y - 0.026
        _ = s.rod([(a[0], y, a[1]), (a[0], out, a[1]), (b[0], out, b[1]), (b[0], y, b[1])], 0.0045, "metal", sides=6)


def _front(k: Kit, s: Shape, x0: float, x1: float, z0: float, z1: float, y: float, slot: str, *,
           pull: str = "RIGHT") -> None:
    """A door or a drawer's front, its face at about ``y``; ``pull`` is where its handle is: NONE, LEFT, RIGHT, MIDDLE
    or TOP."""
    gap = 0.0016 if k.style.legs != "PLANK" else 0.003
    x0, x1, z0, z1 = x0 + gap, x1 - gap, z0 + gap, z1 - gap
    w, h, mid = x1 - x0, z1 - z0, (x0 + x1) / 2.0
    kind = k.style.legs
    face = y - 0.018
    if kind == "TURNED" and w > 0.16 and h > 0.12:  # a frame round a raised panel
        rail = min(0.06, 0.24 * min(w, h))
        _ = s.boxes(slot, ((x0 + rail / 2.0, y - 0.009, z0), (rail, 0.018, h)),
                    ((x1 - rail / 2.0, y - 0.009, z0), (rail, 0.018, h)),
                    ((mid, y - 0.009, z0), (w - 2.0 * rail, 0.018, rail)),
                    ((mid, y - 0.009, z1 - rail), (w - 2.0 * rail, 0.018, rail)), bevel=0.003)
        _ = s.box((mid, y - 0.005, z0 + rail), (w - 2.0 * rail, 0.01, h - 2.0 * rail), slot, bevel=0.0005)
        if min(w, h) - 2.0 * rail > 0.06:
            _ = s.box((mid, y - 0.0075, z0 + rail + 0.022), (w - 2.0 * rail - 0.044, 0.015, h - 2.0 * rail - 0.044),
                      slot, bevel=0.006)
    elif kind == "PLANK" and h > 0.35:
        count = max(2, round(w / 0.13))
        for i in range(count):
            _ = s.box((x0 + (i + 0.5) * w / count, y - 0.011, z0), (w / count - 0.002, 0.022, h), slot, bevel=0.004)
        for level in (0.18, 0.82):
            _ = s.box((mid, y - 0.025, z0 + level * h - 0.018), (w * 0.86, 0.006, 0.036), "metal", bevel=0.002)
        face = y - 0.022
    else:
        _ = s.box((mid, y - 0.009, z0), (w, 0.018, h), slot, bevel=min(k.style.bevel, 0.004))
    if pull == "TOP":
        _pull(k, s, mid, face, z1 - 0.05, upright=False)
    elif pull == "MIDDLE":
        _pull(k, s, mid, face, (z0 + z1) / 2.0, upright=False, long=min(0.16, 0.5 * w))
    elif pull != "NONE":
        x = x1 - 0.035 if pull == "RIGHT" else x0 + 0.035
        low = z0 > 1.2  # a wall cupboard's is at its foot
        _pull(k, s, x, face, z0 + 0.12 if low else z1 - 0.14 if z1 < 1.2 else 1.0, upright=True)


def _doors(k: Kit, s: Shape, x0: float, x1: float, z0: float, z1: float, y: float, slot: str,
           widest: float = 0.55) -> None:
    """Doors side by side over an opening, in pairs."""
    count = max(1, math.ceil((x1 - x0) / widest - 1e-6))
    each = (x1 - x0) / count
    for i in range(count):
        side = "RIGHT" if count == 1 or i % 2 == 0 else "LEFT"
        _front(k, s, x0 + i * each, x0 + (i + 1) * each, z0, z1, y, slot, pull=side)


def _drawers(k: Kit, s: Shape, x0: float, x1: float, z0: float, z1: float, y: float, slot: str, rows: int) -> None:
    each = (z1 - z0) / rows
    for i in range(rows):
        _front(k, s, x0, x1, z0 + i * each, z0 + (i + 1) * each, y, slot, pull="MIDDLE")


#: The cloth and leather books are bound in.
_BINDINGS: tuple[Colour, ...] = ((0.22, 0.05, 0.04), (0.05, 0.1, 0.17), (0.06, 0.13, 0.07), (0.3, 0.19, 0.08),
                                 (0.1, 0.05, 0.03),
                                (0.5, 0.42, 0.3), (0.03, 0.03, 0.035), (0.32, 0.11, 0.04), (0.14, 0.15, 0.16),
                                 (0.42, 0.3, 0.09))
_BRIGHT: tuple[Colour, ...] = (*_BINDINGS, (0.7, 0.67, 0.6), (0.72, 0.4, 0.06), (0.06, 0.25, 0.27), (0.62, 0.12, 0.07),
                               (0.6, 0.6, 0.58))


def _tone(k: Kit, colour: Colour) -> Colour:
    by = k.chance.uniform(0.75, 1.3)
    return min(colour[0] * by, 1.0), min(colour[1] * by, 1.0), min(colour[2] * by, 1.0)


def _books(k: Kit, s: Shape, x0: float, x1: float, front: float, z: float, tall: float, deep: float,
           full: float = 0.85) -> None:
    """Books standing on a shelf from ``x0`` to ``x1``, their spines at ``front``, in runs with gaps between."""
    tones = _BRIGHT if k.name in ("MODERN", "INDUSTRIAL") else _BINDINGS
    x = x0 + 0.004
    while x < x1 - 0.03:
        if k.chance.random() > full:  # a gap, or a few lying flat
            wide = k.chance.uniform(0.12, 0.24)
            if x + wide < x1 and k.chance.random() < 0.6:
                level = z
                for _ in range(k.chance.randint(2, 4)):
                    thick = k.chance.uniform(0.018, 0.035)
                    if level + thick > z + tall - 0.03:
                        break
                    _ = s.block((x + wide / 2.0, front + 0.09, level), (min(wide, 0.21) - 0.01, 0.15, thick),
                                "COLOURED",
                                colour=_tone(k, k.chance.choice(tones)))
                    level += thick
            x += wide
            continue
        tone = k.chance.choice(tones)
        same = k.chance.random() < 0.3
        size, thick = k.chance.uniform(0.62, 0.93), k.chance.uniform(0.016, 0.042)
        for _ in range(k.chance.randint(3, 9)):
            if not same:
                size, thick, tone = k.chance.uniform(0.6, 0.94), k.chance.uniform(0.014, 0.046), k.chance.choice(tones)
            if x + thick > x1 - 0.004:
                x = x1
                break
            into = k.chance.uniform(0.0, 0.018)
            depth = min(deep - 0.02, k.chance.uniform(0.13, 0.19))
            _ = s.block((x + thick / 2.0, front + into + depth / 2.0, z),
                        (thick - 0.0008, depth, size * min(tall, 0.31)), "COLOURED",
                        colour=_tone(k, tone))
            x += thick
        if x < x1 - 0.1 and k.chance.random() < 0.35:  # the last one leans on them
            size = min(tall, 0.31) * k.chance.uniform(0.6, 0.8)
            _ = s.block((x + 0.012 + size * math.sin(math.radians(12.0)), front + 0.08, z), (0.022, 0.15, size),
                        "COLOURED",
                        colour=_tone(k, k.chance.choice(tones)), turn=-12.0)
            x += 0.03 + size * 0.22


def _carcass(k: Kit, s: Shape, w: float, d: float, z0: float, z1: float, slot: str, *, back: float = 0.012,
             t: float = 0.018,
             shelves: Sequence[float] = ()) -> None:
    """An open box standing on its end, its back at +Y: sides, floor, lid, back and shelves at the heights given."""
    t *= k.style.heavy
    _ = s.boxes(slot, ((-w / 2.0 + t / 2.0, 0.0, z0), (t, d, z1 - z0)), ((w / 2.0 - t / 2.0, 0.0, z0), (t, d, z1 - z0)),
                ((0.0, 0.0, z0), (w - 2.0 * t, d, t)), ((0.0, 0.0, z1 - t), (w - 2.0 * t, d, t)),
                ((0.0, d / 2.0 - back / 2.0, z0 + t), (w - 2.0 * t, back, z1 - z0 - 2.0 * t)),
                bevel=min(k.style.bevel, 0.4 * t))
    for z in shelves:
        _ = s.box((0.0, -0.002, z), (w - 2.0 * t, d - 0.02, t), slot, bevel=min(k.style.bevel, 0.4 * t))


def _cornice(k: Kit, s: Shape, w: float, d: float, z: float, slot: str) -> float:
    """A classic piece's crown; how high it makes the piece."""
    if k.style.legs == "TURNED":
        _ = s.box((0.0, -0.008, z), (w + 0.03, d + 0.02, 0.022), slot, bevel=0.007)
        _ = s.box((0.0, -0.018, z + 0.022), (w + 0.075, d + 0.045, 0.03), slot, bevel=0.012)
        return z + 0.052
    if k.style.legs == "PLANK":
        _ = s.box((0.0, -0.015, z), (w + 0.05, d + 0.03, 0.035), slot, bevel=0.009)
        return z + 0.035
    return z


# -- Seats -----------------------------------------------------------------------------------------


def _chair(k: Kit, *, w: float = 0.45, d: float = 0.5, h: float = 0.86) -> Piece:
    s, seat, kind = k.shape(), 0.45, k.style.legs
    back = d / 2.0
    if kind == "TAPER":
        r = 0.016
        for x in (-1.0, 1.0):
            _ = s.rod([(x * (w / 2.0 - 0.01), -back + 0.01, 0.0), (x * (w / 2.0 - 0.035), -back + 0.045, seat - 0.02)],
                      (0.6 * r, r), "wood", sides=10)
            _ = s.rod([(x * (w / 2.0 - 0.01), back + 0.03, 0.0), (x * (w / 2.0 - 0.035), back - 0.045, seat),
                       (x * (w / 2.0 - 0.05), back + 0.005, h - 0.1)],
                      (0.6 * r, r, 0.75 * r), "wood", sides=10)
        _ = s.boxes("wood", ((0.0, 0.0, seat - 0.055), (w - 0.07, d - 0.1, 0.035)))
        _ = s.cushion((0.0, 0.0, seat - 0.025), (w, d - 0.02, 0.05), "fabric", puff=0.12, soft=0.9)
        bend = np.linspace(-1.0, 1.0, 9)
        rows = np.array([[(u * w / 2.0, back + 0.012 - 0.04 * u * u + 0.1 * (z - (h - 0.18)), z) for u in bend]
                         for z in (h - 0.18, h - 0.1, h)])
        _ = s.sheet(rows[::-1], "wood").sheet(rows + (0.0, -0.014, 0.0), "wood")
        edge = [*rows[0], *rows[2][::-1]]
        _ = s.rod([(float(p[0]), float(p[1]) - 0.007, float(p[2])) for p in edge], 0.009, "wood", sides=6, closed=True)
    elif kind == "TURNED":
        for x in (-1.0, 1.0):
            _ = s.lathe((x * (w / 2.0 - 0.03), -back + 0.04, 0.0), [(q * 0.024, z * (seat - 0.03)) for q, z in turned(
                (0.5, 0.0), (0.7, 0.03), (0.45, 0.08), (0.8, 0.5), (0.55, 0.62), (1.0, 0.67), (0.6, 0.72), (1.0, 0.78),
                (1.0, 1.0))], "wood", sides=12)
            _ = s.rod([(x * (w / 2.0 - 0.03), back + 0.045, 0.0), (x * (w / 2.0 - 0.03), back - 0.02, seat),
                       (x * (w / 2.0 - 0.035), back + 0.02, h * 0.8),
                       (x * (w / 2.0 - 0.05), back + 0.06, h + 0.1)], (0.014, 0.019, 0.016, 0.013), "wood", sides=10)
        _ = s.box((0.0, 0.0, seat - 0.075), (w - 0.02, d - 0.05, 0.055), "wood", bevel=0.005)
        _ = s.cushion((0.0, 0.0, seat - 0.025), (w, d - 0.03, 0.075), "fabric", puff=0.35, soft=0.9)
        _ = s.place((0.0, back + 0.02, seat + 0.14), tilt=-8.0).cushion((0.0, 0.0, 0.0), (w - 0.09, 0.05, 0.42),
                                                                        "fabric", puff=0.35, soft=0.9)
        _ = s.box((0.0, 0.004, 0.43), (w - 0.05, 0.026, 0.05), "wood", bevel=0.01).place()
        h += 0.1
    elif kind == "PLANK":
        t = 0.045
        for x in (-1.0, 1.0):
            _ = s.box((x * (w / 2.0 - t / 2.0), -back + t / 2.0, 0.0), (t, t, seat - 0.03), "wood", bevel=0.007)
            _ = s.box((x * (w / 2.0 - t / 2.0), back - t / 2.0, 0.0), (t, t, h), "wood", bevel=0.007)
            _ = s.box((x * (w / 2.0 - t / 2.0), 0.0, 0.16), (0.025, d - 2.0 * t, 0.04), "wood", bevel=0.005)
        _board(k, s, (0.0, -0.005, seat - 0.03), w + 0.01, d, 0.032)
        for i in range(3):
            _ = s.box((0.0, back - t / 2.0, seat + 0.1 + 0.115 * i), (w - 2.0 * t, 0.018, 0.075), "wood", bevel=0.005)
    else:
        t = 0.02
        for x in (-1.0, 1.0):
            at = x * (w / 2.0 - t / 2.0)
            _ = s.boxes("metal", ((at, -back + t / 2.0, 0.0), (t, t, seat - 0.02)),
                        ((at, back - t / 2.0, 0.0), (t, t, h)),
                        ((at, 0.0, 0.1), (t, d - 2.0 * t, t)), bevel=0.002)
        _ = s.boxes("metal", ((0.0, -back + t / 2.0, seat - 0.04), (w - 2.0 * t, t, t)),
                    ((0.0, back - t / 2.0, seat - 0.04), (w - 2.0 * t, t, t)), bevel=0.002)
        _ = s.box((0.0, 0.0, seat - 0.02), (w, d, 0.024), "wood", bevel=0.004)
        _ = s.box((0.0, back - t - 0.01, h - 0.2), (w, 0.02, 0.17), "wood", bevel=0.004)
    return Piece("Chair", s, clear=0.35)


def _armchair(k: Kit, *, w: float = 0.85, d: float = 0.85) -> Piece:
    return _couch(k, w, d, 1, "Armchair")


def _sofa(k: Kit, *, w: float = 2.1, d: float = 0.92) -> Piece:
    return _couch(k, w, d, max(2, round((w - 0.35) / 0.68)), "Sofa")


def _couch(k: Kit, w: float, d: float, seats: int, label: str) -> Piece:
    s, soft, kind = k.shape(), k.style.soft, k.style.legs
    leg, base, seat = 0.13, 0.2, 0.44
    h = 0.82
    if kind == "PLANK":  # a settle: planks with cushions on them
        arm = 0.07
        for x in (-1.0, 1.0):
            _ = s.box((x * (w / 2.0 - arm / 2.0), 0.0, 0.0), (arm, d - 0.1, 0.62), "wood", bevel=0.01)
            _ = s.box((x * (w / 2.0 - arm / 2.0), 0.0, 0.62), (arm + 0.05, d - 0.06, 0.035), "wood", bevel=0.009)
        _board(k, s, (0.0, 0.0, 0.3), w - 2.0 * arm, d - 0.14, 0.035)
        _ = s.box((0.0, -d / 2.0 + 0.09, 0.2), (w - 2.0 * arm, 0.03, 0.1), "wood", bevel=0.006)
        for i in range(3):
            _ = s.box((0.0, d / 2.0 - 0.09, 0.36 + 0.17 * i), (w - 2.0 * arm, 0.028, 0.13), "wood", bevel=0.006)
        h, inner, floor, thick = 0.86, w - 2.0 * arm - 0.01, 0.335, 0.12
        top_of_back = 0.42
    else:
        arm = 0.13 if kind != "TURNED" else 0.19
        _legs(k, s, w - 0.04, d - 0.06, leg, "wood" if kind != "STEEL" else "metal", inset=0.05, slim=1.3)
        _ = s.cushion((0.0, 0.0, leg), (w - 0.02, d - 0.03, base), "fabric", puff=0.0, soft=0.2 + 0.2 * soft, n=8)
        tall = 0.6 if kind != "TURNED" else 0.62
        for x in (-1.0, 1.0):
            at = x * (w / 2.0 - arm / 2.0)
            _ = s.cushion((at, 0.0, leg + 0.02), (arm, d, tall - leg), "fabric", puff=0.06, soft=0.5 + 0.4 * soft, n=8)
            if kind == "TURNED":
                _ = s.rod([(at + x * 0.02, -d / 2.0 - 0.004, tall), (at + x * 0.02, d / 2.0 - 0.02, tall)], 0.095,
                          "fabric", sides=18)
        _ = s.place((0.0, d / 2.0 - 0.13, leg + 0.02),
                    tilt=-7.0).cushion((0.0, 0.0, 0.0), (w - 0.03, 0.17, h - leg - 0.06), "fabric", puff=0.05,
                                                                        soft=0.5 + 0.45 * soft, n=8).place()
        if kind == "TURNED":
            _ = s.rod([(-w / 2.0 + 0.05, d / 2.0 - 0.03, h - 0.03), (w / 2.0 - 0.05, d / 2.0 - 0.03, h - 0.03)],
                      0.085, "fabric", sides=18)
        inner, floor, thick, top_of_back = w - 2.0 * arm - 0.01, leg + base - 0.02, seat - leg - base + 0.05, 0.4
    each = inner / seats
    for i in range(seats):
        x = -inner / 2.0 + (i + 0.5) * each
        _ = s.cushion((x, -0.06, floor), (each - 0.006, d - 0.2, thick), "fabric", puff=0.16, soft=0.6 + 0.3 * soft,
                      n=8)
        back = s.place((x, d / 2.0 - 0.285, floor + thick - 0.02), tilt=-14.0)
        _ = back.cushion((0.0, 0.0, 0.0), (each - 0.012, 0.16, top_of_back), "fabric", puff=0.35, soft=0.95, n=8).place()
    pillows = k.chance.randint(1, 2) if seats == 1 else k.chance.randint(2, 4)
    for i in range(pillows if seats > 1 else pillows - 1):
        side = -1.0 if i % 2 == 0 else 1.0
        x = side * (inner / 2.0 - 0.2 - 0.26 * (i // 2))
        size = k.chance.uniform(0.38, 0.46)
        _ = s.place((x, d / 2.0 - 0.44 - 0.05 * (i // 2), floor + thick + 0.005),
                    turn=-side * k.chance.uniform(4.0, 16.0),
                    tilt=-22.0).cushion((0.0, 0.0, 0.0), (size, 0.12, size), "accent" if i != 1 else "blanket",
                                        puff=0.55, soft=1.0).place()
    return Piece(label, s, clear=0.45)


def _stool(k: Kit, *, w: float = 0.36, h: float = 0.45, label: str = "Stool") -> Piece:
    s, kind = k.shape(), k.style.legs
    slot = "leather" if kind in ("TURNED", "STEEL") and h > 0.6 else "wood"
    r = w / 2.0
    for i in range(4 if h > 0.6 or kind != "PLANK" else 3):
        a = math.radians(45.0 + (90.0 if h > 0.6 or kind != "PLANK" else 120.0) * i)
        _ = s.rod([(math.cos(a) * r * 0.98, math.sin(a) * r * 0.98, 0.0),
                   (math.cos(a) * r * 0.62, math.sin(a) * r * 0.62, h - 0.03)],
                  0.012 if kind == "STEEL" else (0.014, 0.019), "metal" if kind == "STEEL" else "wood", sides=8)
    if h > 0.6:
        rung = r * 0.86
        ring = [(math.cos(a) * rung, math.sin(a) * rung, 0.24) for a in np.linspace(0.0, 2.0 * math.pi, 20, endpoint=False)]
        _ = s.rod(ring, 0.008, "metal", sides=6, closed=True)
    t = 0.035 if slot == "wood" else 0.06
    _ = s.lathe((0.0, 0.0, h - t), [(r * 0.94, 0.0), (r, 0.008), (r, t - 0.012), (r * 0.94, t),
                                    (0.0, t + (0.0 if slot == "wood" else 0.01))], slot, sides=22)
    return Piece(label, s, clear=0.2)


def _bar_stool(k: Kit) -> Piece:
    return _stool(k, w=0.36, h=0.74, label="Bar Stool")


def _bench(k: Kit, *, w: float = 1.4, d: float = 0.34, h: float = 0.45) -> Piece:
    s = k.shape()
    t = 0.032 * k.style.heavy
    if k.style.legs == "PLANK":
        for x in (-1.0, 1.0):
            _ = s.box((x * (w / 2.0 - 0.18), 0.0, 0.0), (0.05, d - 0.06, h - t), "wood", bevel=0.008)
        _ = s.box((0.0, 0.0, 0.14), (w - 0.36, 0.03, 0.09), "wood", bevel=0.006)
    else:
        _legs(k, s, w, d, h - t)
    _board(k, s, (0.0, 0.0, h - t), w, d, t)
    return Piece("Bench", s, clear=0.35)


def _office_chair(k: Kit) -> Piece:
    if k.style.legs in ("TURNED", "PLANK"):  # a captain's chair of its day
        return _chair(k, w=0.52, d=0.54, h=0.92)
    s = k.shape()
    for i in range(5):
        a = math.radians(90.0 + 72.0 * i)
        x, y = math.cos(a), math.sin(a)
        _ = s.rod([(0.03 * x, 0.03 * y, 0.1), (0.29 * x, 0.29 * y, 0.066)], (0.02, 0.012), "metal", sides=8)
        _ = s.place((0.29 * x, 0.29 * y, 0.028), 72.0 * i,
                    tilt=90.0).lathe((0.0, 0.0, -0.018), [(0.022, 0.0), (0.028, 0.006), (0.028, 0.03), (0.022, 0.036)],
                                                                              "RUBBER", sides=14).place()
    _ = s.lathe((0.0, 0.0, 0.08), [(0.032, 0.0), (0.032, 0.1), (0.016, 0.105), (0.016, 0.32)], "metal", sides=14)
    _ = s.box((0.0, 0.0, 0.4), (0.24, 0.28, 0.03), "PLASTIC", bevel=0.008)
    _ = s.cushion((0.0, -0.01, 0.42), (0.5, 0.49, 0.085), "fabric", puff=0.15, soft=0.9, n=8)
    _ = s.rod([(0.0, 0.1, 0.41), (0.0, 0.27, 0.43), (0.0, 0.29, 0.6)], 0.018, "metal", sides=8)
    _ = s.place((0.0, 0.25, 0.56), tilt=-9.0).cushion((0.0, 0.0, 0.0), (0.46, 0.075, 0.54), "fabric", puff=0.2,
                                                      soft=0.95, n=8).place()
    for x in (-1.0, 1.0):
        _ = s.rod([(x * 0.2, 0.03, 0.42), (x * 0.285, 0.03, 0.44), (x * 0.285, 0.03, 0.62)], 0.011, "metal", sides=8)
        _ = s.box((x * 0.285, 0.0, 0.62), (0.06, 0.25, 0.026), "PLASTIC", bevel=0.01)
    return Piece("Desk Chair", s, clear=0.3)


# -- Tables ----------------------------------------------------------------------------------------


def _table(k: Kit, *, w: float = 1.6, d: float = 0.85, h: float = 0.75, label: str = "Table") -> Piece:
    s, t = k.shape(), 0.03 * k.style.heavy
    kind = k.style.legs
    if kind == "PLANK" and w > 1.2:  # on trestles
        for x in (-1.0, 1.0):
            at = x * (w / 2.0 - 0.28)
            _ = s.box((at, 0.0, 0.0), (0.09, d - 0.12, 0.07), "wood", bevel=0.012)
            _ = s.box((at, 0.0, h - t - 0.07), (0.09, d - 0.14, 0.07), "wood", bevel=0.012)
            for y in (-1.0, 1.0):
                _ = s.box((at, y * 0.13, 0.07), (0.07, 0.09, h - t - 0.14), "wood", bevel=0.01)
        _ = s.box((0.0, 0.0, 0.24), (w - 0.42, 0.045, 0.11), "wood", bevel=0.01)
    else:
        if kind != "STEEL":
            rail, x, y = 0.07 if h > 0.5 else 0.045, w / 2.0 - 0.055, d / 2.0 - 0.055
            z = h - t - rail
            _ = s.boxes("wood", ((0.0, -y, z), (2.0 * x - 0.02, 0.02, rail)),
                        ((0.0, y, z), (2.0 * x - 0.02, 0.02, rail)),
                        ((-x, 0.0, z), (0.02, 2.0 * y - 0.02, rail)), ((x, 0.0, z), (0.02, 2.0 * y - 0.02, rail)),
                        bevel=0.002)
        _legs(k, s, w, d, h - t, inset=0.055)
    _board(k, s, (0.0, 0.0, h - t), w, d, t)
    return Piece(label, s, (Top(-w / 2.0, -d / 2.0, w / 2.0, d / 2.0, h),))


def _round_table(k: Kit, *, w: float = 1.0, h: float = 0.75, label: str = "Round Table") -> Piece:
    s, r, t = k.shape(), w / 2.0, 0.028 * k.style.heavy
    kind = k.style.legs
    if kind == "TAPER" and h > 0.5:
        _ = s.lathe((0.0, 0.0, 0.0), [(0.62 * r, 0.0), (0.62 * r, 0.008), (0.3 * r, 0.03), (0.09 * r, 0.12),
                                      (0.075 * r, 0.4), (0.12 * r, h - t - 0.03),
                                      (0.3 * r, h - t)], "metal", sides=28)
    elif kind == "TURNED":
        _ = s.lathe((0.0, 0.0, 0.16), [(q * 0.1, z * (h - t - 0.16)) for q, z in turned(
            (0.4, 0.0), (0.75, 0.06), (0.95, 0.2), (0.7, 0.34), (0.42, 0.42), (0.6, 0.46), (0.42, 0.5), (0.36, 0.75),
            (0.6, 0.86), (1.1, 1.0))], "wood", sides=20)
        for i in range(3):
            a = math.radians(90.0 + 120.0 * i)
            x, y = math.cos(a), math.sin(a)
            path = [(0.03 * x, 0.03 * y, 0.26), (0.25 * r * x, 0.25 * r * y, 0.23), (0.5 * r * x, 0.5 * r * y, 0.1),
                    (0.72 * r * x, 0.72 * r * y, 0.022)]
            _ = s.rod(path, (0.03, 0.026, 0.02, 0.021), "wood", sides=10)
    else:
        for i in range(4):
            a = math.radians(45.0 + 90.0 * i)
            x, y = math.cos(a), math.sin(a)
            _ = s.rod([(0.78 * r * x, 0.78 * r * y, 0.0), (0.62 * r * x, 0.62 * r * y, h - t)], 0.013 if kind == "STEEL"
                      else (0.02, 0.032),
                      "metal" if kind == "STEEL" else "wood", sides=8)
    _ = s.lathe((0.0, 0.0, h - t), [(r - 0.012, 0.0), (r, 0.008), (r, t - 0.006), (r - 0.005, t), (0.0, t)], "wood",
                sides=40)
    reach = 0.68 * r
    return Piece(label, s, (Top(-reach, -reach, reach, reach, h),))


def _coffee_table(k: Kit, *, w: float = 1.1, d: float = 0.6) -> Piece:
    if k.style.legs in ("TAPER", "TURNED") and k.chance.random() < 0.4:
        return _round_table(k, w=0.85, h=0.38, label="Coffee Table")
    return _table(k, w=w, d=d, h=0.4, label="Coffee Table")


def _side_table(k: Kit, *, w: float = 0.45, d: float = 0.42, h: float = 0.55) -> Piece:
    s = k.shape()
    if k.style.legs == "STEEL":
        return _table(k, w=w, d=d, h=h, label="Bedside Table")
    foot = 0.2 if k.style.legs != "PLANK" else 0.08
    _legs(k, s, w, d, foot, slim=0.9)
    body = d - 0.02
    _ = s.box((0.0, 0.01, foot), (w, body, h - foot - 0.02), "wood", bevel=0.002)
    y = 0.01 - body / 2.0
    _drawers(k, s, -w / 2.0 + 0.012, w / 2.0 - 0.012, foot + 0.012, h - 0.032, y, "wood", 2 if k.style.legs != "PLANK"
             else 1)
    _board(k, s, (0.0, 0.0, h - 0.02), w + 0.02, d + 0.01, 0.02 * k.style.heavy)
    top = h - 0.02 + 0.02 * k.style.heavy
    return Piece("Bedside Table", s, (Top(-w / 2.0, -d / 2.0, w / 2.0, d / 2.0, top),), clear=0.3)


def _desk(k: Kit, *, w: float = 1.4, d: float = 0.68, h: float = 0.75) -> Piece:
    s, t = k.shape(), 0.028 * k.style.heavy
    chest = 0.4
    kind = k.style.legs
    sides = (1.0,) if kind in ("TAPER", "STEEL") else (-1.0, 1.0) if w > 1.25 else (1.0,)
    for x in sides:
        at = x * (w / 2.0 - chest / 2.0 - 0.02)
        foot = 0.05 if kind != "TAPER" else 0.12
        _ = s.box((at, 0.02, foot), (chest, d - 0.08, h - t - foot), "wood" if kind != "STEEL" else "wood2",
                  bevel=0.002)
        _drawers(k, s, at - chest / 2.0 + 0.01, at + chest / 2.0 - 0.01, foot + 0.01, h - t - 0.008,
                 0.02 - (d - 0.08) / 2.0,
                 "wood" if kind != "STEEL" else "wood2", 3)
        _ = s.box((at, 0.03, 0.0), (chest - 0.05, d - 0.16, foot), "wood" if kind != "TAPER" else "metal", bevel=0.002)
    if len(sides) == 1:
        x = -w / 2.0 + 0.05
        if kind == "TAPER":
            for y in (-1.0, 1.0):
                _ = s.rod([(x - 0.015, y * (d / 2.0 - 0.045), 0.0), (x + 0.01, y * (d / 2.0 - 0.06), h - t)],
                          (0.012, 0.021), "wood", sides=12)
        else:
            m = "metal" if kind == "STEEL" else "wood"
            size = 0.028 if kind == "STEEL" else 0.06
            _ = s.boxes(m, ((x, -d / 2.0 + 0.05, 0.0), (size, size, h - t)),
                        ((x, d / 2.0 - 0.05, 0.0), (size, size, h - t)), ((x, 0.0, 0.0), (size, d - 0.1, size)))
        _ = s.box((0.0, d / 2.0 - 0.06, h - t - 0.3), (w - 0.12 - chest, 0.018, 0.28), "wood" if kind != "STEEL"
                  else "wood2", bevel=0.002)
    _board(k, s, (0.0, 0.0, h - t), w, d, t)
    return Piece("Desk", s, (Top(-w / 2.0, -d / 2.0, w / 2.0, d / 2.0, h, 0.7),), clear=0.75)


def _bar(k: Kit, *, w: float = 2.4, d: float = 0.6, h: float = 1.08) -> Piece:
    s = k.shape()
    _ = s.box((0.0, 0.06, 0.0), (w - 0.1, d - 0.2, 0.1), "wood", bevel=0.004)
    _ = s.box((0.0, 0.04, 0.1), (w - 0.04, d - 0.14, h - 0.16), "wood", bevel=0.006)
    y = 0.04 - (d - 0.14) / 2.0
    count = max(1, round((w - 0.04) / 0.6))
    each = (w - 0.04) / count
    for i in range(count):
        _front(k, s, -w / 2.0 + 0.02 + i * each, -w / 2.0 + 0.02 + (i + 1) * each, 0.14, h - 0.1, y, "wood",
               pull="NONE")
    _board(k, s, (0.0, 0.0, h - 0.06), w, d, 0.06)
    _ = s.rod([(-w / 2.0 + 0.06, -d / 2.0 - 0.06, 0.2), (w / 2.0 - 0.06, -d / 2.0 - 0.06, 0.2)], 0.018, "metal",
              sides=12)
    for x in np.linspace(-w / 2.0 + 0.2, w / 2.0 - 0.2, max(2, round(w / 0.9))):
        _ = s.rod([(float(x), -d / 2.0 - 0.06, 0.2), (float(x), y + 0.01, 0.2)], 0.009, "metal", sides=8)
    return Piece("Bar", s, (Top(-w / 2.0, -d / 2.0, w / 2.0, d / 2.0, h),), clear=0.7)


# -- Beds ------------------------------------------------------------------------------------------


def _bed(k: Kit, *, w: float = 1.6, d: float = 2.1) -> Piece:
    """``w`` is the mattress's width; its head is at the back."""
    s, kind = k.shape(), k.style.legs
    side, long = 0.05 * k.style.heavy, d - 0.08
    wide = w + 2.0 * side
    foot, rail, top = 0.12, 0.28 if kind != "TURNED" else 0.32, 0.52
    head = {"TAPER": 0.95, "TURNED": 1.35, "PLANK": 1.1, "STEEL": 1.05}[kind]
    y1 = d / 2.0
    metal = kind == "STEEL"
    slot = "metal" if metal else "wood"
    t = 0.03 if metal else 0.055 * k.style.heavy
    for x in (-1.0, 1.0):
        at = x * (wide / 2.0 - t / 2.0)
        if kind == "TURNED":
            for y, tall in ((-y1 + t / 2.0, 0.72), (y1 - t / 2.0, head)):
                _ = s.box((at, y, 0.1), (t, t, rail), slot, bevel=0.006)
                _ = s.lathe((at, y, 0.0), [(0.02, 0.0), (0.03, 0.03), (0.025, 0.1)], slot, sides=12)
                _ = s.lathe((at, y, 0.1 + rail), [(q * 0.03, z * (tall - 0.1 - rail)) for q, z in turned(
                    (1.0, 0.0), (0.7, 0.06), (0.95, 0.16), (0.6, 0.3), (0.75, 0.62), (0.55, 0.74), (1.05, 0.82),
                    (1.2, 0.9), (0.6, 0.97), (0.0, 1.0))], slot, sides=14)
        else:
            _ = s.box((at, -y1 + t / 2.0, 0.0), (t, t, rail + 0.04 if kind != "PLANK" else 0.55), slot, bevel=0.005
                      if not metal else 0.002)
            _ = s.box((at, y1 - t / 2.0, 0.0), (t, t, head), slot, bevel=0.005 if not metal else 0.002)
        _ = s.box((at, 0.0, foot), (0.028, d - 2.0 * t, rail - foot), slot, bevel=0.004 if not metal else 0.002)
    inner = wide - 2.0 * t
    if metal:
        for y, tall in ((-y1 + t / 2.0, rail), (y1 - t / 2.0, head)):
            _ = s.box((0.0, y, tall - 0.03), (inner, 0.026, 0.026), slot, bevel=0.002)
        for x in np.linspace(-inner / 2.0, inner / 2.0, max(4, round(inner / 0.14)) + 1)[1:-1]:
            _ = s.rod([(float(x), y1 - t / 2.0, foot), (float(x), y1 - t / 2.0, head - 0.02)], 0.007, slot, sides=6)
        _ = s.box((0.0, -y1 + t / 2.0, foot), (inner, 0.026, 0.026), slot, bevel=0.002)
    elif kind == "TAPER":
        _ = s.box((0.0, -y1 + t / 2.0, foot), (inner, 0.03, rail - foot), slot, bevel=0.004)
        _ = s.cushion((0.0, y1 - 0.045, foot + 0.1), (wide - 0.01, 0.085, head - foot - 0.12), "fabric", puff=0.12,
                      soft=0.8, n=8)
    elif kind == "TURNED":
        for y, z1 in ((-y1 + t / 2.0, 0.6), (y1 - t / 2.0, 1.12)):
            _ = s.box((0.0, y, foot), (inner, 0.03, z1 - foot - 0.04), slot, bevel=0.004)
            steps = np.linspace(-1.0, 1.0, 13)
            crest = [(float(u) * inner / 2.0, z1 - 0.04 + (0.16 if z1 > 1.0 else 0.05) * (1.0 - float(u) ** 2) ** 0.7)
                     for u in steps][::-1]
            _ = s.panel([(-inner / 2.0, z1 - 0.05), (inner / 2.0, z1 - 0.05), *crest[1:-1]], 0.04, (0.0, y - 0.02, 0.0),
                        slot)
        _ = s.box((0.0, y1 - t / 2.0 - 0.02, 0.6), (inner - 0.24, 0.02, 0.42), slot, bevel=0.009)
    else:
        for y, z1 in ((-y1 + t / 2.0, 0.5), (y1 - t / 2.0, head - 0.06)):
            count = max(3, round(inner / 0.17))
            for i in range(count):
                _ = s.box((-inner / 2.0 + (i + 0.5) * inner / count, y, foot), (inner / count - 0.003, 0.03, z1 - foot),
                          slot, bevel=0.005)
            _ = s.box((0.0, y, z1 - 0.01), (inner + 0.02, 0.06, 0.05), slot, bevel=0.009)
    # Bedding: a mattress, a quilt over its edges with the sheet turned down, a throw, pillows.
    _ = s.cushion((0.0, -0.01, rail - 0.06), (w, long - 0.06, top - rail + 0.06), "bed", puff=0.0, soft=0.35, n=8)
    reach = 0.7 * long
    _ = s.cushion((0.0, -long / 2.0 + reach / 2.0 + 0.02, top - 0.13), (w + 0.05, reach, 0.2), "blanket", puff=0.06,
                  soft=0.75, n=10)
    _ = s.cushion((0.0, -long / 2.0 + reach + 0.02, top - 0.11), (w + 0.052, 0.3, 0.19), "bed", puff=0.05, soft=0.7,
                  n=8)
    if w > 0.8 and k.chance.random() < 0.6:
        _ = s.cushion((0.0, -long / 2.0 + 0.38, top - 0.12), (w + 0.075, 0.5, 0.215), "accent", puff=0.04, soft=0.7,
                      n=8)
    count = 2 if w > 1.2 else 1
    wide_pillow = min(0.7, (w - 0.06) / count)
    for i in range(count):
        x = (i - (count - 1) / 2.0) * (wide_pillow + 0.03)
        for layer, slope in ((0, -28.0), (1, -48.0)) if k.name != "RUSTIC" else ((0, -20.0),):
            _ = s.place((x + k.chance.uniform(-0.015, 0.015), long / 2.0 - 0.12 - 0.14 * layer,
                         top - 0.005 + 0.02 * layer), k.chance.uniform(-4.0, 4.0),
                        tilt=slope).cushion((0.0, 0.0, 0.0), (wide_pillow, 0.13, 0.42), "bed", puff=0.7, soft=1.0,
                                            n=8).place()
    return Piece("Bed", s, clear=0.5)


# -- Storage ---------------------------------------------------------------------------------------


def _bookcase(k: Kit, *, w: float = 0.9, d: float = 0.32, h: float = 2.0, full: float = 0.85) -> Piece:
    s, t = k.shape(), 0.022 * k.style.heavy
    foot = 0.08
    rows = max(2, round((h - foot) / 0.36))
    each = (h - foot - t) / rows
    slot = "wood"
    if k.style.legs == "STEEL":
        for x in (-1.0, 1.0):
            for y in (-1.0, 1.0):
                _ = s.box((x * (w / 2.0 - 0.012), y * (d / 2.0 - 0.012), 0.0), (0.024, 0.024, h), "metal", bevel=0.002)
        for i in range(rows + 1):
            _ = s.box((0.0, 0.0, foot + i * each), (w - 0.002, d - 0.002, t), slot, bevel=0.003)
        _ = s.rod([(-w / 2.0 + 0.012, d / 2.0 - 0.005, foot), (w / 2.0 - 0.012, d / 2.0 - 0.005, h - 0.1)], 0.004,
                  "metal", sides=6)
        _ = s.rod([(w / 2.0 - 0.012, d / 2.0 - 0.005, foot), (-w / 2.0 + 0.012, d / 2.0 - 0.005, h - 0.1)], 0.004,
                  "metal", sides=6)
        inner = w - 0.05
    else:
        _ = s.box((0.0, 0.01, 0.0), (w - 0.02, d - 0.03, foot), slot, bevel=0.003)
        _carcass(k, s, w, d, foot, h, slot, t=0.022, shelves=[foot + i * each for i in range(1, rows)])
        inner = w - 2.0 * t - 0.004
        _ = _cornice(k, s, w, d, h, slot)
    for i in range(rows):
        z = foot + i * each + t
        room = each - t - 0.02
        if k.chance.random() < 0.16 and full < 1.0:  # a shelf of other things
            _ornaments(k, s, -inner / 2.0, inner / 2.0, 0.0, z, room)
            continue
        _books(k, s, -inner / 2.0, inner / 2.0, -d / 2.0 + 0.035, z, room, d - 0.05, full)
    return Piece("Bookcase", s, clear=0.6)


def _ornaments(k: Kit, s: Shape, x0: float, x1: float, y: float, z: float, room: float) -> None:
    """A vase, a bowl, a box: things that stand on a shelf."""
    x = x0 + 0.1
    while x < x1 - 0.08:
        kind = k.chance.randrange(4)
        size = min(room - 0.02, k.chance.uniform(0.14, 0.26))
        if kind == 0:
            _ = s.lathe((x, y, z), [(q * size * 0.36, v * size) for q, v in _VASE], "pot", sides=18)
        elif kind == 1:
            r = min(0.09, 0.45 * size)
            _ = s.lathe((x, y, z), [(0.4 * r, 0.0), (0.45 * r, 0.008), (r, 0.5 * r), (0.96 * r, 0.5 * r),
                                    (0.42 * r, 0.014), (0.0, 0.012)], "dish", sides=20)
        elif kind == 2:
            _ = s.box((x, y, z), (0.16, 0.12, min(size, 0.11)), "wood2", bevel=0.004)
        else:
            _books(k, s, x - 0.08, x + 0.1, y - 0.1, z, room, 0.2, 1.0)
        x += k.chance.uniform(0.2, 0.34)


_VASE = ((0.45, 0.0), (0.62, 0.03), (1.0, 0.32), (0.92, 0.52), (0.42, 0.76), (0.4, 0.86), (0.58, 1.0), (0.5, 0.99),
         (0.32, 0.85), (0.3, 0.7), (0.0, 0.6))


def _wardrobe(k: Kit, *, w: float = 1.4, d: float = 0.6, h: float = 2.05) -> Piece:
    s, slot = k.shape(), "wood" if k.style.legs != "STEEL" else "wood2"
    foot = 0.08
    _ = s.box((0.0, 0.02, 0.0), (w - 0.04, d - 0.08, foot), slot, bevel=0.003)
    _ = s.box((0.0, 0.01, foot), (w, d - 0.02, h - foot), slot, bevel=0.003)
    y = 0.01 - (d - 0.02) / 2.0
    split = foot + (0.28 if k.style.legs == "TURNED" else 0.0)
    if split > foot:
        for i in range(2):
            _front(k, s, -w / 2.0 + 0.015 + i * (w / 2.0 - 0.015), i * (w / 2.0 - 0.015), foot + 0.01, split, y,
                   slot, pull="MIDDLE")
    _doors(k, s, -w / 2.0 + 0.015, w / 2.0 - 0.015, split + 0.01, h - 0.02, y, slot, widest=0.72)
    return Piece("Wardrobe", s, clear=0.7)


def _dresser(k: Kit, *, w: float = 1.1, d: float = 0.46, h: float = 0.85, rows: int = 3,
             label: str = "Chest of Drawers") -> Piece:
    s, foot = k.shape(), 0.14 if k.style.legs != "PLANK" else 0.07
    slot = "wood" if k.style.legs != "STEEL" else "wood2"
    t = 0.022 * k.style.heavy
    _legs(k, s, w, d - 0.02, foot, slim=1.1)
    _ = s.box((0.0, 0.01, foot), (w, d - 0.03, h - foot - t), slot, bevel=0.002)
    y = 0.01 - (d - 0.03) / 2.0
    columns = 2 if w > 0.8 else 1
    for i in range(columns):
        x0 = -w / 2.0 + 0.012 + i * (w - 0.024) / columns
        _drawers(k, s, x0, x0 + (w - 0.024) / columns, foot + 0.012, h - t - 0.008, y, slot, rows)
    _board(k, s, (0.0, 0.0, h - t), w + 0.02, d, t)
    return Piece(label, s, (Top(-w / 2.0, -d / 2.0, w / 2.0, d / 2.0, h, 0.9),), clear=0.6)


def _sideboard(k: Kit, *, w: float = 1.6, d: float = 0.42, h: float = 0.62) -> Piece:
    s, foot = k.shape(), 0.14
    slot = "wood" if k.style.legs != "STEEL" else "wood2"
    t = 0.022 * k.style.heavy
    _legs(k, s, w, d - 0.02, foot, slim=1.1)
    _carcass(k, s, w, d - 0.02, foot, h - t, slot)
    third = (w - 0.03) / 3.0
    x0 = -w / 2.0 + 0.015
    y = -(d - 0.02) / 2.0 + 0.018
    for i in (0, 2):
        _front(k, s, x0 + i * third, x0 + (i + 1) * third, foot + 0.02, h - t - 0.02, y, slot, pull="RIGHT" if i == 0
               else "LEFT")
    for x in (-third / 2.0, third / 2.0):
        _ = s.box((x, 0.0, foot + 0.018), (0.018, d - 0.05, h - foot - t - 0.036), slot, bevel=0.002)
    middle = (foot + h - t) / 2.0
    _ = s.box((0.0, 0.0, middle), (third - 0.02, d - 0.06, 0.018), slot, bevel=0.002)
    _books(k, s, -third / 2.0 + 0.02, third / 2.0 - 0.02, -d / 2.0 + 0.07, foot + 0.022, middle - foot - 0.03, d - 0.1,
           0.8)
    _board(k, s, (0.0, 0.0, h - t), w + 0.015, d, t)
    return Piece("Sideboard", s, (Top(-w / 2.0, -d / 2.0, w / 2.0, d / 2.0, h, 1.0),), clear=0.5)


def _wall_shelf(k: Kit, *, w: float = 0.9, d: float = 0.22, drinks: bool = False) -> Piece:
    s, t = k.shape(), 0.026 * k.style.heavy
    _ = s.box((0.0, -d / 2.0, 0.0), (w, d, t), "wood", bevel=k.style.bevel)
    for x in (-w / 2.0 + 0.12, w / 2.0 - 0.12):
        _ = s.rod([(x, -d + 0.03, -0.002), (x, -0.006, -0.002), (x, -0.006, -0.15)], 0.007, "metal", sides=6)
        _ = s.rod([(x, -d + 0.05, -0.004), (x, -0.008, -0.14)], 0.005, "metal", sides=6)
    if drinks:
        for i in range(int((w - 0.08) / 0.1)):
            if k.chance.random() < 0.85:
                _bottle_on(k, s, (-w / 2.0 + 0.09 + 0.1 * i, -d / 2.0 + k.chance.uniform(-0.02, 0.02), t),
                           k.chance.uniform(0.8, 1.0))
    elif k.chance.random() < 0.5:
        _books(k, s, -w / 2.0 + 0.03, w / 2.0 - 0.03, -d + 0.03, t, 0.28, d - 0.03, 0.7)
    else:
        _ornaments(k, s, -w / 2.0 + 0.02, w / 2.0 - 0.02, -d / 2.0, t, 0.26)
    return Piece("Wall Shelf", s, hangs="WALL")


def _chest(k: Kit, *, w: float = 0.95, d: float = 0.48, h: float = 0.52) -> Piece:
    s = k.shape()
    lid = 0.16
    _ = s.box((0.0, 0.0, 0.0), (w, d, h - lid), "wood", bevel=0.007)
    curve = [(-d / 2.0 * math.cos(a), h - lid + lid * math.sin(a)) for a in np.linspace(0.0, math.pi, 9)]
    _ = s.place(turn=90.0).panel([(d / 2.0, h - lid + 0.002), *[(x, z + 0.002) for x, z in curve[1:-1]][::-1],
                                  (-d / 2.0, h - lid + 0.002)],
                                 w, (0.0, -w / 2.0, 0.0), "wood").place()
    for x in (-w / 2.0 + 0.12, 0.0, w / 2.0 - 0.12):
        _ = s.box((x, 0.0, 0.0), (0.045, d + 0.012, h - lid), "metal", bevel=0.002)
        outer = [(-(d / 2.0 + 0.006) * math.cos(a), h - lid + (lid + 0.006) * math.sin(a))
                 for a in np.linspace(0.0, math.pi, 9)]
        _ = s.rod([(x, y, z) for y, z in outer], 0.008, "metal", sides=6)
    _ = s.box((0.0, -d / 2.0 - 0.012, h - lid - 0.08), (0.09, 0.016, 0.1), "metal", bevel=0.004)
    return Piece("Chest", s, clear=0.4)


def _barrel(k: Kit, *, w: float = 0.6, h: float = 0.85) -> Piece:
    s, r = k.shape(), w / 2.0
    count = 16
    levels = np.linspace(0.0, 1.0, 7)
    for i in range(count):  # staves, each a board bent round
        a0, a1 = 2.0 * math.pi * i / count, 2.0 * math.pi * (i + 1) / count - 0.012
        rows = np.array([[(math.cos(a) * r * (0.8 + 0.2 * math.sin(math.pi * float(v))),
                           math.sin(a) * r * (0.8 + 0.2 * math.sin(math.pi * float(v))),
                           float(v) * h) for a in (a0, (a0 + a1) / 2.0, a1)] for v in levels])
        _ = s.sheet(rows, "wood")
    _ = s.lathe((0.0, 0.0, 0.02), [(0.77 * r, 0.0), (0.0, 0.0)], "wood", sides=count)
    _ = s.lathe((0.0, 0.0, h - 0.03), [(0.785 * r, 0.0), (0.0, 0.001)], "wood", sides=count)
    for v in (0.08, 0.27, 0.73, 0.92):
        out = r * (0.8 + 0.2 * math.sin(math.pi * v)) + 0.004
        _ = s.lathe((0.0, 0.0, v * h - 0.018), [(out - 0.006, 0.0), (out, 0.0), (out, 0.036), (out - 0.006, 0.036)],
                    "IRON", sides=2 * count, closed=True)
    return Piece("Barrel", s, (Top(-0.4 * r, -0.4 * r, 0.4 * r, 0.4 * r, h - 0.028, 0.6),))


def _crate(k: Kit, *, w: float = 0.55, d: float = 0.42, h: float = 0.36) -> Piece:
    s, t = k.shape(), 0.016
    rows = 3
    each = h / rows
    for i in range(rows):
        z = i * each + 0.004
        _ = s.boxes("wood2", ((0.0, -d / 2.0 + t / 2.0, z), (w, t, each - 0.014)),
                    ((0.0, d / 2.0 - t / 2.0, z), (w, t, each - 0.014)),
                    ((-w / 2.0 + t / 2.0, 0.0, z), (t, d - 2.0 * t, each - 0.014)),
                    ((w / 2.0 - t / 2.0, 0.0, z), (t, d - 2.0 * t, each - 0.014)), bevel=0.003)
    for x in (-1.0, 1.0):
        for y in (-1.0, 1.0):
            _ = s.box((x * (w / 2.0 - t - 0.014), y * (d / 2.0 - t - 0.014), 0.0), (0.028, 0.028, h - 0.01), "wood2",
                      bevel=0.003)
    _ = s.box((0.0, 0.0, 0.004), (w - 2.0 * t, d - 2.0 * t, 0.014), "wood2", bevel=0.002)
    if k.chance.random() < 0.6:
        _heap(k, s, w - 0.1, d - 0.1, h - 0.1)
    return Piece("Crate", s)


def _heap(k: Kit, s: Shape, w: float, d: float, z: float, size: float = 0.036) -> None:
    """Fruit or roots piled up to about ``z``."""
    colour = k.chance.choice(((0.45, 0.05, 0.02), (0.3, 0.4, 0.05), (0.55, 0.25, 0.03), (0.34, 0.2, 0.09)))
    across, deep = max(2, int(w / (2.0 * size))), max(2, int(d / (2.0 * size)))
    for i in range(across):
        for j in range(deep):
            r = size * k.chance.uniform(0.85, 1.05)
            at = (-w / 2.0 + (i + 0.5) * w / across + k.chance.uniform(-0.006, 0.006), -d / 2.0 + (j + 0.5) * d / deep,
                  z - r + k.chance.uniform(0.0, 0.03))
            _ = s.lathe(at, [(0.0, 0.06 * r), (0.62 * r, 0.24 * r), (r, 0.95 * r), (0.72 * r, 1.68 * r),
                             (0.25 * r, 1.86 * r), (0.0, 1.76 * r)], "FOOD", sides=9,
                        colour=_tone(k, colour))


# -- Kitchen ---------------------------------------------------------------------------------------


def _counter(k: Kit, *, w: float = 1.2, d: float = 0.62, h: float = 0.9, kind: str = "PLAIN") -> Piece:
    """A run of floor cupboards under a worktop: PLAIN, or with a SINK or a HOB in the middle, or an OVEN under it."""
    s, plinth, t = k.shape(), 0.09, 0.035
    body = d - 0.05
    _ = s.box((0.0, 0.05, 0.0), (w, body - 0.06, plinth), "PLASTIC" if k.style.legs != "PLANK" else "wood", bevel=0.001)
    y = 0.02 - body / 2.0
    _ = s.box((0.0, 0.02 + 0.009, plinth), (w - 0.001, body - 0.018, h - t - plinth), "cabinet", bevel=0.001)
    units = max(1, round(w / 0.6))
    each = w / units
    middle = units // 2 if units % 2 else units // 2 - 1
    for i in range(units):
        x0 = -w / 2.0 + i * each
        if kind == "OVEN" and i == middle:
            _oven(s, x0 + each / 2.0, y + 0.009, plinth + 0.06, min(each, 0.6) - 0.01, h - t - plinth - 0.07)
        elif kind == "PLAIN" and i % 3 == 1:
            _drawers(k, s, x0, x0 + each, plinth, h - t, y + 0.009, "cabinet", 3)
        else:
            _front(k, s, x0, x0 + each, h - t - 0.16, h - t, y + 0.009, "cabinet", pull="MIDDLE" if kind != "SINK"
                   or i != middle else "NONE")
            _doors(k, s, x0, x0 + each, plinth, h - t - 0.16, y + 0.009, "cabinet", widest=0.62)
    at = -w / 2.0 + (middle + 0.5) * each
    top: list[Top] = []
    if kind == "SINK":
        hw, hd = min(0.27, each / 2.0 - 0.05), 0.2
        cy = -0.01
        z = h - t
        _ = s.boxes("top", (((-w / 2.0 + at - hw) / 2.0, 0.0, z), (at - hw + w / 2.0, d, t)),
                    (((w / 2.0 + at + hw) / 2.0, 0.0, z), (w / 2.0 - at - hw, d, t)),
                    ((at, (-d / 2.0 + cy - hd) / 2.0, z), (2.0 * hw, cy - hd + d / 2.0, t)),
                    ((at, (d / 2.0 + cy + hd) / 2.0, z), (2.0 * hw, d / 2.0 - cy - hd, t)),
                    bevel=0.002)
        deep = 0.17
        basin = [((-hw, -hd), (hw, -hd)), ((hw, -hd), (hw, hd)), ((hw, hd), (-hw, hd)), ((-hw, hd), (-hw, -hd))]
        slot = "STEEL" if k.name != "CLASSIC" else "CERAMIC"
        for (ax, ay), (bx, by) in basin:
            _ = s.quad([(at + bx * 0.92, cy + by * 0.92, h - deep), (at + ax * 0.92, cy + ay * 0.92, h - deep),
                        (at + ax, cy + ay, h - 0.002), (at + bx, cy + by, h - 0.002)], slot)
        _ = s.quad([(at - hw * 0.92, cy - hd * 0.92, h - deep), (at + hw * 0.92, cy - hd * 0.92, h - deep),
                    (at + hw * 0.92, cy + hd * 0.92, h - deep),
                    (at - hw * 0.92, cy + hd * 0.92, h - deep)], slot)
        _ = s.lathe((at, cy, h - deep + 0.001), [(0.035, 0.0), (0.03, 0.003), (0.0, 0.002)], "tap", sides=16)
        _tap(k, s, (at, d / 2.0 - 0.07, h), 0.28)
        top += [Top(-w / 2.0, -d / 2.0, at - hw - 0.04, d / 2.0, h, 0.45),
                Top(at + hw + 0.04, -d / 2.0, w / 2.0, d / 2.0, h, 0.45)]
    else:
        _board(k, s, (0.0, 0.0, h - t), w, d, t, "top")
        if kind in ("HOB", "OVEN"):
            _ = s.box((at, 0.0, h), (0.58, 0.5, 0.006), "SCREEN", bevel=0.002)
            for x, yy, r in ((-0.15, -0.12, 0.085), (0.15, -0.12, 0.07), (-0.15, 0.12, 0.07), (0.15, 0.12, 0.085)):
                _ = s.lathe((at + x, yy, h + 0.006), [(r, 0.0), (r, 0.0012), (r - 0.004, 0.0012), (r - 0.004, 0.0)],
                            "STEEL", sides=28, closed=True)
            top += [Top(-w / 2.0, -d / 2.0, at - 0.32, d / 2.0, h, 0.45),
                    Top(at + 0.32, -d / 2.0, w / 2.0, d / 2.0, h, 0.45)]
        else:
            top.append(Top(-w / 2.0, -d / 2.0, w / 2.0, d / 2.0, h, 0.45))
    return Piece("Kitchen Counter", s, tuple(t_ for t_ in top if t_.x1 - t_.x0 > 0.18), clear=0.85)


def _oven(s: Shape, x: float, y: float, z: float, w: float, h: float) -> None:
    _ = s.box((x, y - 0.011, z), (w, 0.022, h), "STEEL", bevel=0.003)
    _ = s.box((x, y - 0.024, z + 0.05), (w - 0.09, 0.006, h - 0.22), "SCREEN", bevel=0.002)
    _ = s.rod([(x - w / 2.0 + 0.05, y - 0.02, z + h - 0.13), (x - w / 2.0 + 0.05, y - 0.055, z + h - 0.13),
               (x + w / 2.0 - 0.05, y - 0.055, z + h - 0.13),
               (x + w / 2.0 - 0.05, y - 0.02, z + h - 0.13)], 0.008, "CHROME", sides=8)
    for i in range(4):
        knob = s.place((x + (i - 1.5) * 0.11, y - 0.022, z + h - 0.05), tilt=90.0)
        _ = knob.lathe((0.0, 0.0, 0.0), [(0.019, 0.0), (0.017, 0.02), (0.0, 0.022)], "PLASTIC", sides=14).place()


def _tap(k: Kit, s: Shape, at: Point, h: float) -> None:
    x, y, z = at
    arc = [(x, y, z), (x, y, z + 0.6 * h)] + [(x, y - 0.075 + 0.075 * math.cos(a), z + 0.6 * h + 0.075 * math.sin(a)
                                               * 1.2) for a in np.linspace(0.3, math.pi, 7)]
    _ = s.rod([*arc, (x, y - 0.15, z + 0.52 * h)], 0.011, "tap", sides=10)
    _ = s.lathe((x, y, z), [(0.024, 0.0), (0.024, 0.012), (0.014, 0.02), (0.0, 0.02)], "tap", sides=16)
    for side in (-1.0, 1.0) if k.style.legs in ("TURNED", "PLANK") else (1.0,):
        _ = s.lathe((x + side * 0.075, y, z), [(0.017, 0.0), (0.014, 0.03), (0.0, 0.034)], "tap", sides=12)
        _ = s.rod([(x + side * 0.075 - 0.028, y, z + 0.036), (x + side * 0.075 + 0.028, y, z + 0.036)], 0.005, "tap",
                  sides=6)


def _wall_cabinet(k: Kit, *, w: float = 1.2, d: float = 0.34, h: float = 0.68) -> Piece:
    s = k.shape()
    if k.style.legs in ("PLANK", "STEEL"):  # open shelves with crockery
        t = 0.03
        for z in (0.0, 0.34):
            _ = s.box((0.0, -d / 2.0 + 0.04, z), (w, d - 0.08, t), "wood", bevel=k.style.bevel)
            for x in (-w / 2.0 + 0.15, w / 2.0 - 0.15):
                _ = s.rod([(x, -d + 0.1, z - 0.002), (x, -0.006, z - 0.002), (x, -0.006, z - 0.12)], 0.007, "metal",
                          sides=6)
            _crockery(k, s, -w / 2.0 + 0.08, w / 2.0 - 0.08, -d / 2.0 + 0.04, z + t)
        return Piece("Kitchen Shelves", s, hangs="WALL")
    _ = s.box((0.0, -d / 2.0 + 0.01, 0.0), (w - 0.001, d - 0.02, h), "cabinet", bevel=0.001)
    _doors(k, s, -w / 2.0, w / 2.0, 0.0, h, -d + 0.02, "cabinet", widest=0.62)
    return Piece("Wall Cupboard", s, hangs="WALL")


def _crockery(k: Kit, s: Shape, x0: float, x1: float, y: float, z: float) -> None:
    x = x0
    while x < x1:
        kind = k.chance.randrange(4)
        if kind == 0:  # plates
            for i in range(k.chance.randint(3, 7)):
                _ = s.lathe((x, y, z + 0.011 * i), _PLATE, "dish", sides=20)
        elif kind == 1:
            _ = s.lathe((x, y, z), [(0.035, 0.0), (0.045, 0.01), (0.045, 0.13), (0.03, 0.15), (0.032, 0.17),
                                    (0.0, 0.175)], "pot", sides=16)
        elif kind == 2:
            for i in range(k.chance.randint(1, 3)):
                _ = s.lathe((x, y, z + 0.028 * i), [(0.035, 0.0), (0.04, 0.006), (0.075, 0.05), (0.071, 0.05),
                                                    (0.036, 0.01), (0.0, 0.008)], "dish", sides=18)
        else:
            _cup(s, (x, y, z), "dish")
        x += k.chance.uniform(0.17, 0.26)


_PLATE = ((0.055, 0.0), (0.062, 0.004), (0.118, 0.016), (0.12, 0.019), (0.07, 0.008), (0.0, 0.007))


def _cup(s: Shape, at: Point, slot: str) -> None:
    x, y, z = at
    _ = s.lathe(at, [(0.028, 0.0), (0.036, 0.006), (0.04, 0.085), (0.036, 0.085), (0.031, 0.01), (0.0, 0.008)], slot,
                sides=16)
    _ = s.rod([(x + 0.037, y, z + 0.068), (x + 0.062, y, z + 0.06), (x + 0.06, y, z + 0.032),
               (x + 0.035, y, z + 0.022)], 0.0045, slot, sides=6)


def _fridge(k: Kit, *, w: float = 0.66, d: float = 0.66, h: float = 1.85) -> Piece:
    s = k.shape()
    slot = {"MODERN": "STEEL", "CLASSIC": "CREAM_LACQUER", "RUSTIC": "CREAM_LACQUER", "INDUSTRIAL": "STEEL"}[k.name]
    round_ = 0.03 if slot != "STEEL" else 0.006
    _ = s.box((0.0, 0.04, 0.03), (w, d - 0.08, h - 0.03), slot, bevel=round_)
    _ = s.box((0.0, 0.05, 0.0), (w - 0.06, d - 0.14, 0.03), "PLASTIC", bevel=0.001)
    y, split = -d / 2.0 + 0.03, 0.36 * h
    for z0, z1 in ((0.045, split), (split + 0.008, h - 0.004)):
        _ = s.box((0.0, y, z0), (w - 0.004, 0.058, z1 - z0), slot, bevel=round_)
    for z0, z1 in ((split - 0.3, split - 0.05), (split + 0.06, split + 0.46)):
        x = w / 2.0 - 0.055
        _ = s.rod([(x, y - 0.028, z0), (x, y - 0.062, z0 + 0.01), (x, y - 0.062, z1 - 0.01), (x, y - 0.028, z1)],
                  0.009, "CHROME", sides=8)
    return Piece("Fridge", s, clear=0.8)


def _range(k: Kit, *, w: float = 0.9, d: float = 0.65, h: float = 0.91, up: float = 2.4) -> Piece:
    """A cooker of its own: enamelled or, in a rustic kitchen, an iron stove with its fire showing and a pipe up to
    ``up``."""
    s = k.shape()
    iron = k.name == "RUSTIC"
    slot = "IRON" if iron else "STEEL" if k.name != "CLASSIC" else "CREAM_LACQUER"
    for x in (-1.0, 1.0):
        for y in (-1.0, 1.0):
            _ = s.lathe((x * (w / 2.0 - 0.06), y * (d / 2.0 - 0.07), 0.0), [(0.018, 0.0), (0.026, 0.05), (0.022, 0.1)],
                        slot, sides=10)
    _ = s.box((0.0, 0.02, 0.09), (w, d - 0.05, h - 0.12), slot, bevel=0.008)
    _ = s.box((0.0, 0.0, h - 0.03), (w + 0.02, d, 0.03), slot if iron else "BLACK_STEEL", bevel=0.006)
    y = 0.02 - (d - 0.05) / 2.0
    half = w / 2.0
    for x in (-half / 2.0, half / 2.0):
        _ = s.box((x, y - 0.012, 0.18), (half - 0.05, 0.026, 0.44), slot, bevel=0.007)
        if not iron:
            _ = s.box((x, y - 0.027, 0.27), (half - 0.15, 0.006, 0.24), "SCREEN", bevel=0.002)
        _ = s.rod([(x - half / 2.0 + 0.06, y - 0.02, 0.58), (x - half / 2.0 + 0.06, y - 0.055, 0.58),
                   (x + half / 2.0 - 0.06, y - 0.055, 0.58),
                   (x + half / 2.0 - 0.06, y - 0.02, 0.58)], 0.008, "BRASS" if k.name == "CLASSIC" else "CHROME"
                  if not iron else "IRON", sides=8)
    lamps: tuple[Lamp, ...] = ()
    if iron:
        _ = s.box((-half / 2.0, y - 0.028, 0.32), (0.2, 0.006, 0.14), "EMBERS" if k.lit else "WICK", bevel=0.002)
        for i in range(5):
            _ = s.box((-half / 2.0 - 0.08 + 0.04 * i, y - 0.034, 0.31), (0.012, 0.01, 0.16), "IRON", bevel=0.002)
        _ = s.rod([(half - 0.16, d / 2.0 - 0.14, h), (half - 0.16, d / 2.0 - 0.14, up)], 0.07, "IRON", sides=16)
        lamps = (Lamp((-half / 2.0, y - 0.12, 0.38), 6.0, (1.0, 0.32, 0.08), 0.06),) if k.lit else ()
    else:
        for i in range(6):
            _ = s.place((-half + 0.1 + i * (w - 0.2) / 5.0, y - 0.001, 0.75), tilt=90.0).lathe(
                (0.0, 0.0, 0.0), [(0.022, 0.0), (0.02, 0.022), (0.0, 0.025)], "BLACK_STEEL" if k.name != "CLASSIC"
                else "BRASS", sides=14).place()
        for x in (-0.28 * w, 0.0, 0.28 * w):
            for yy in (-0.13, 0.13):
                _ = s.lathe((x, yy, h), [(0.045, 0.0), (0.04, 0.012), (0.0, 0.014)], "IRON", sides=16)
                _ = s.boxes("IRON", ((x, yy, h + 0.016), (0.22, 0.012, 0.012)),
                            ((x, yy, h + 0.016), (0.012, 0.22, 0.012)), bevel=0.002)
    return Piece("Cooker", s, (Top(-0.38 * w, -0.2, 0.38 * w, 0.2, h + (0.0 if iron else 0.028), 0.5),), lamps,
                 clear=0.85)


def _hood(k: Kit, *, w: float = 0.7, d: float = 0.48, h: float = 0.8) -> Piece:
    s = k.shape()
    slot = {"MODERN": "STEEL", "CLASSIC": "cabinet", "RUSTIC": "COPPER", "INDUSTRIAL": "STEEL"}[k.name]
    _ = s.box((0.0, -d / 2.0, 0.0), (w, d, 0.06), slot, bevel=0.004)
    x0, x1, y0, y1 = w / 2.0 - 0.01, 0.13, d - 0.01, 0.27
    low = [(-x0, -y0, 0.06), (x0, -y0, 0.06), (x0, -0.002, 0.06), (-x0, -0.002, 0.06)]
    high = [(-x1, -y1, 0.3), (x1, -y1, 0.3), (x1, -0.002, 0.3), (-x1, -0.002, 0.3)]
    for i in range(4):
        j = (i + 1) % 4
        _ = s.quad([low[i], low[j], high[j], high[i]], slot)
    _ = s.box((0.0, -0.136, 0.3), (0.26, 0.268, h - 0.3), slot, bevel=0.003)
    lamps = (Lamp((0.0, -d / 2.0, -0.03), 5.0, (1.0, 0.86, 0.66), 0.04),) if k.lit else ()
    return Piece("Cooker Hood", s, lamps=lamps, hangs="WALL")


# -- Bathroom --------------------------------------------------------------------------------------


def _toilet(k: Kit) -> Piece:
    s = k.shape()
    c = "CERAMIC"
    rows = [(0.105, 0.13, 0.0), (0.1, 0.125, 0.06), (0.095, 0.13, 0.16), (0.14, 0.18, 0.28), (0.18, 0.235, 0.37),
            (0.183, 0.24, 0.395)]
    count = 24
    ring = []
    for w, d, z in rows:
        ring.append([(w * math.cos(a), -0.07 + d * math.sin(a) * (1.0 if math.sin(a) < 0 else 0.86), z)
                     for a in np.linspace(0.0, 2.0 * math.pi, count + 1)])
    _ = s.sheet(np.array(ring), c)
    for z, slot, grow in ((0.395, c, 1.0), (0.42, "WHITE_LACQUER", 1.02)):
        outline = [(grow * 0.185 * math.cos(a), -0.07 + grow * 0.242 * math.sin(a) * (1.0 if math.sin(a) < 0 else 0.86))
                   for a in
                   np.linspace(0.0, 2.0 * math.pi, count, endpoint=False)]
        _ = s.panel(outline, 0.022, (0.0, 0.0, z), slot, flat=True)
    _ = s.cushion((0.0, 0.245, 0.4), (0.4, 0.17, 0.36), c, puff=0.0, soft=0.35, n=6)
    _ = s.box((0.0, 0.16, 0.0), (0.2, 0.2, 0.4), c, bevel=0.02)
    _ = s.box((0.0, 0.245, 0.755), (0.42, 0.19, 0.03), c, bevel=0.009)
    _ = s.lathe((0.0, 0.245, 0.785), [(0.022, 0.0), (0.02, 0.008), (0.0, 0.009)], "tap", sides=16)
    return Piece("Toilet", s, clear=0.6)


def _basin(k: Kit, *, w: float = 0.7, d: float = 0.48, h: float = 0.86) -> Piece:
    s = k.shape()
    if k.style.legs in ("TAPER", "TURNED", "PLANK"):
        _ = s.box((0.0, 0.01, 0.12), (w, d - 0.04, h - 0.15), "cabinet" if k.style.legs != "PLANK" else "wood",
                  bevel=0.002)
        _legs(k, s, w, d - 0.03, 0.12, slim=1.1)
        _doors(k, s, -w / 2.0 + 0.01, w / 2.0 - 0.01, 0.14, h - 0.05, 0.01 - (d - 0.04) / 2.0, "cabinet"
               if k.style.legs != "PLANK" else "wood")
    else:
        _legs(k, s, w, d, h - 0.03)
    _board(k, s, (0.0, 0.0, h - 0.03), w + 0.02, d, 0.03, "top")
    r = 0.2
    _ = s.lathe((0.0, -0.03, h), [(0.08, 0.0), (0.13, 0.01), (r, 0.11), (r - 0.008, 0.115), (r - 0.02, 0.11),
                                  (0.1, 0.022), (0.0, 0.015)], "CERAMIC", sides=32, squash=0.82)
    _tap(k, s, (0.0, d / 2.0 - 0.05, h), 0.3)
    return Piece("Washbasin", s, (Top(-w / 2.0, 0.0, -w / 2.0 + 0.12, d / 2.0 - 0.02, h, 0.3),), clear=0.65)


def _bath(k: Kit, *, w: float = 1.7, d: float = 0.75, h: float = 0.58) -> Piece:
    s = k.shape()
    c = "CERAMIC"
    count = 40

    def oval(x: float, y: float, z: float, square: float) -> list[tuple[float, float, float]]:
        return [(math.copysign(abs(math.cos(a)) ** square, math.cos(a)) * x,
                 math.copysign(abs(math.sin(a)) ** square, math.sin(a)) * y, z)
                for a in np.linspace(0.0, 2.0 * math.pi, count + 1)]

    x, y = w / 2.0, d / 2.0
    inner = [oval(x - 0.075, y - 0.075, h, 0.62), oval(x - 0.1, y - 0.095, h - 0.06, 0.62),
             oval(x - 0.17, y - 0.14, h - 0.32, 0.65), oval(x - 0.28, y - 0.2, h - 0.41, 0.7),
             oval(0.02, 0.02, h - 0.42, 1.0)]
    if k.style.legs in ("TURNED", "PLANK"):  # it stands on feet
        lift = 0.13
        outer = [oval(x - 0.24, y - 0.16, lift, 0.7), oval(x - 0.13, y - 0.1, lift + 0.08, 0.68),
                 oval(x - 0.06, y - 0.045, h - 0.06, 0.64), oval(x - 0.012, y - 0.012, h - 0.02, 0.62),
                 oval(x - 0.001, y - 0.001, h - 0.01, 0.62), oval(x - 0.004, y - 0.004, h - 0.003, 0.62),
                 oval(x - 0.012, y - 0.012, h, 0.62), *inner]
        for sx in (-1.0, 1.0):
            for sy in (-1.0, 1.0):
                _ = s.rod([(sx * (x - 0.33), sy * (y - 0.14), lift + 0.07), (sx * (x - 0.27), sy * (y - 0.06), 0.08),
                           (sx * (x - 0.25), sy * (y - 0.05), 0.008)], (0.02, 0.026, 0.022), "tap", sides=10)
    else:
        outer = [oval(x - 0.03, y - 0.03, 0.0, 0.34), oval(x - 0.02, y - 0.02, h - 0.03, 0.34),
                 oval(x, y, h - 0.024, 0.34), oval(x, y, h, 0.36), *inner]
    _ = s.sheet(np.array(outer), c)
    _ = s.disc((0.0, 0.0, h - 0.42), 0.02, c, sides=count)
    px = -x + 0.05 if k.style.legs in ("TAPER", "STEEL") else -x + 0.02
    _ = s.rod([(px, 0.0, h - 0.02), (px, 0.0, h + 0.12), (px + 0.06, 0.0, h + 0.17), (px + 0.17, 0.0, h + 0.13)],
              0.014, "tap", sides=10)
    for sy in (-1.0, 1.0):
        _ = s.lathe((px, sy * 0.1, h - 0.005), [(0.02, 0.0), (0.017, 0.045), (0.0, 0.05)], "tap", sides=12)
    return Piece("Bath", s, clear=0.6)


def _shower(k: Kit, *, w: float = 0.9, d: float = 0.9, h: float = 2.05) -> Piece:
    s = k.shape()
    x, y = w / 2.0, d / 2.0
    _ = s.box((0.0, 0.0, 0.0), (w, d, 0.055), "CERAMIC", bevel=0.01)
    _ = s.lathe((0.0, 0.0, 0.056), [(0.045, 0.0), (0.04, 0.003), (0.0, 0.003)], "tap", sides=18)
    for a, b in (((-x + 0.01, -y + 0.01), (x - 0.01, -y + 0.01)), ((x - 0.01, -y + 0.01), (x - 0.01, y))):
        _ = s.quad([(*a, 0.06), (*b, 0.06), (*b, h), (*a, h)], "GLASS")
        _ = s.rod([(*a, h), (*b, h)], 0.012, "metal", sides=8)
        _ = s.rod([(*a, 0.06), (*b, 0.06)], 0.01, "metal", sides=8)
    for at in ((-x + 0.01, -y + 0.01), (x - 0.01, -y + 0.01), (x - 0.01, y - 0.006)):
        _ = s.rod([(*at, 0.055), (*at, h)], 0.012, "metal", sides=8)
    _ = s.rod([(-0.12, -y - 0.03, 0.95), (-0.12, -y - 0.03, 1.2)], 0.01, "tap", sides=8)
    _ = s.rod([(-0.1, y - 0.03, 0.95), (-0.1, y - 0.03, 2.02), (-0.1, y - 0.1, 2.12), (-0.1, y - 0.34, 2.12),
               (-0.1, y - 0.36, 2.08)], 0.011, "tap", sides=8)
    _ = s.lathe((-0.1, y - 0.36, 2.055), [(0.1, 0.0), (0.1, 0.012), (0.02, 0.03), (0.0, 0.03)], "tap", sides=22)
    _ = s.box((-0.1, y - 0.03, 1.0), (0.2, 0.045, 0.05), "tap", bevel=0.01)
    return Piece("Shower", s, clear=0.6)


def _towel_rail(k: Kit, *, w: float = 0.55) -> Piece:
    s = k.shape()
    _ = s.rod([(-w / 2.0, 0.0, 0.6), (-w / 2.0, -0.07, 0.6), (w / 2.0, -0.07, 0.6), (w / 2.0, 0.0, 0.6)], 0.009,
              "tap", sides=8)
    for x, wide, slot, low in ((-0.12, 0.26, "accent", 0.06), (0.14, 0.2, "bed", 0.2)):
        across = np.linspace(-wide / 2.0, wide / 2.0, 7)
        fall = [(-0.055, 0.12 + low), (-0.056, 0.4), (-0.058, 0.6), (-0.07, 0.614), (-0.083, 0.6), (-0.087, 0.4),
                (-0.09, low)]
        rows = np.array([[(x + float(u), y - 0.004 * math.cos(float(u) * 40.0) * (0.62 - z), z) for u in across] for y,
                         z in fall])
        _ = s.sheet(rows[::-1], slot)
    return Piece("Towel Rail", s, hangs="WALL")


# -- Lamps -----------------------------------------------------------------------------------------


def _shade_of(k: Kit, s: Shape, at: Point, r0: float, r1: float, h: float) -> None:
    """A lampshade open at both ends, its bulb inside."""
    _ = s.lathe(at, [(r0, 0.0), (r0 + 0.002, 0.0), (r1 + 0.002, h), (r1, h)], k.shade(), sides=28, closed=True)
    x, y, z = at
    _ = s.lathe((x, y, z + 0.3 * h), [(0.0, 0.0), (0.022, 0.014), (0.03, 0.036), (0.02, 0.062), (0.012, 0.075),
                                      (0.0, 0.078)], k.bulb(), sides=12)


def _floor_lamp(k: Kit) -> Piece:
    s, kind = k.shape(), k.style.legs
    if kind == "STEEL" or (kind == "TAPER" and k.chance.random() < 0.4):  # an arm and a dome
        _ = s.lathe((0.0, 0.0, 0.0), [(0.15, 0.0), (0.15, 0.014), (0.02, 0.026), (0.0, 0.026)], "metal", sides=28)
        _ = s.rod([(0.0, 0.0, 0.02), (0.0, 0.0, 1.35), (0.0, -0.06, 1.5), (0.0, -0.2, 1.56), (0.0, -0.3, 1.52)],
                  0.009, "metal", sides=8)
        _ = s.place((0.0, -0.31, 1.52), tilt=0.0).lathe((0.0, 0.0, -0.13), [(0.12, 0.0), (0.115, 0.035), (0.06, 0.1),
                                                                            (0.022, 0.12), (0.022, 0.14), (0.019, 0.14),
                                                                            (0.05, 0.1), (0.108, 0.035), (0.115, 0.0)],
                                                       "metal", sides=24, closed=True).place()
        _ = s.lathe((0.0, -0.31, 1.4), [(0.0, 0.0), (0.03, 0.018), (0.028, 0.045), (0.0, 0.06)], k.bulb(), sides=12)
        lamp = Lamp((0.0, -0.31, 1.37), 28.0, radius=0.05)
        return Piece("Floor Lamp", s, lamps=(lamp,) if k.lit else ())
    if kind == "TAPER":
        for i in range(3):
            a = math.radians(90.0 + 120.0 * i)
            _ = s.rod([(0.23 * math.cos(a), 0.23 * math.sin(a), 0.0), (0.02 * math.cos(a), 0.02 * math.sin(a), 1.2)],
                      (0.009, 0.014), "wood", sides=8)
        _ = s.lathe((0.0, 0.0, 1.17), [(0.035, 0.0), (0.035, 0.03), (0.01, 0.035), (0.01, 0.12)], "metal", sides=14)
    else:
        _ = s.lathe((0.0, 0.0, 0.0), [(0.15, 0.0), (0.155, 0.02), (0.1, 0.045), (0.035, 0.07), (0.022, 0.12),
                                      (0.014, 0.3), (0.02, 0.6), (0.032, 0.64), (0.014, 0.68), (0.013, 1.2),
                                      (0.026, 1.23),
                                      (0.01, 1.26)], "metal" if kind == "TURNED" else "wood", sides=18)
    _shade_of(k, s, (0.0, 0.0, 1.22), 0.21, 0.15, 0.28)
    return Piece("Floor Lamp", s, lamps=(Lamp((0.0, 0.0, 1.34), 26.0, radius=0.07),) if k.lit else ())


def _table_lamp(k: Kit) -> Piece:
    s, kind = k.shape(), k.style.legs
    if kind == "STEEL":
        _ = s.lathe((0.0, 0.0, 0.0), [(0.08, 0.0), (0.08, 0.012), (0.012, 0.02), (0.0, 0.02)], "metal", sides=22)
        _ = s.rod([(0.0, 0.0, 0.01), (0.0, 0.08, 0.22), (0.0, -0.05, 0.4)], 0.006, "metal", sides=8)
        _ = s.place((0.0, -0.06, 0.4), tilt=-28.0).lathe((0.0, 0.0, -0.1), [(0.075, 0.0), (0.07, 0.03), (0.03, 0.08),
                                                                            (0.02, 0.11), (0.0, 0.11), (0.0, 0.1),
                                                                            (0.026, 0.078), (0.066, 0.0)], "metal",
                                                         sides=20, closed=True).place()
        _ = s.lathe((0.0, -0.08, 0.315), [(0.0, 0.0), (0.022, 0.014), (0.02, 0.035), (0.0, 0.045)], k.bulb(), sides=10)
        return Piece("Desk Lamp", s, lamps=(Lamp((0.0, -0.1, 0.29), 7.0, radius=0.03),) if k.lit else ())
    base = "pot" if kind != "PLANK" else "wood"
    if kind == "TAPER":
        _ = s.lathe((0.0, 0.0, 0.0), [(0.05, 0.0), (0.06, 0.006), (0.085, 0.07), (0.07, 0.14), (0.025, 0.18),
                                      (0.012, 0.2), (0.012, 0.25)], base, sides=22)
    else:
        _ = s.lathe((0.0, 0.0, 0.0), [(0.065, 0.0), (0.068, 0.012), (0.035, 0.025), (0.03, 0.05), (0.062, 0.11),
                                      (0.05, 0.17), (0.02, 0.2), (0.026, 0.215), (0.01, 0.23), (0.01, 0.26)], base,
                    sides=20)
    _shade_of(k, s, (0.0, 0.0, 0.24), 0.135, 0.09, 0.18)
    return Piece("Table Lamp", s, lamps=(Lamp((0.0, 0.0, 0.32), 9.0, radius=0.05),) if k.lit else ())


def _pendant(k: Kit, *, drop: float = 0.8, power: float = 40.0) -> Piece:
    """A lamp on a cord ``drop`` long."""
    s, kind = k.shape(), k.style.legs
    _ = s.lathe((0.0, 0.0, -0.025), [(0.0, 0.0), (0.045, 0.002), (0.05, 0.025), (0.0, 0.025)], "metal", sides=18)
    z = -drop
    if kind == "PLANK":
        _ = s.rod([(0.0, 0.0, -0.02), (0.0, 0.0, z + 0.3)], 0.006, "metal", sides=6)
        return _lantern_on(k, s, z, power)
    _ = s.rod([(0.0, 0.0, -0.02), (0.0, 0.0, z + 0.2)], 0.0035, "PLASTIC", sides=6)
    if kind == "TAPER" and k.chance.random() < 0.5:  # a paper globe
        r = 0.21
        _ = s.lathe((0.0, 0.0, z), [(r * math.sin(a), r - r * math.cos(a) * 0.98)
                                    for a in np.linspace(0.12, math.pi - 0.12, 15)],
                    "PAPER_SHADE" if k.lit else "WHITE_COTTON", sides=30)
        radius = 0.16
    elif kind == "TURNED":
        _shade_of(k, s, (0.0, 0.0, z), 0.24, 0.12, 0.2)
        radius = 0.1
    else:
        _ = s.lathe((0.0, 0.0, z), [(0.2, 0.0), (0.195, 0.05), (0.12, 0.13), (0.035, 0.17), (0.03, 0.215), (0.0, 0.22),
                                    (0.0, 0.205), (0.025, 0.165), (0.112, 0.125), (0.187, 0.048), (0.194, 0.0)],
                    "metal", sides=32, closed=True)
        _ = s.lathe((0.0, 0.0, z + 0.02), [(0.0, 0.0), (0.036, 0.024), (0.034, 0.055), (0.015, 0.1), (0.0, 0.1)],
                    k.bulb(), sides=14)
        radius = 0.05
    below = z - 0.03 if kind == "STEEL" or radius == 0.05 else z + 0.2 if radius == 0.16 else z + 0.06
    lamp = Lamp((0.0, 0.0, below), power, radius=radius)
    return Piece("Hanging Lamp", s, lamps=(lamp,) if k.lit else (), hangs="CEILING")


def _lantern_on(k: Kit, s: Shape, z: float, power: float) -> Piece:
    w = 0.09
    _ = s.box((0.0, 0.0, z), (2.0 * w + 0.03, 2.0 * w + 0.03, 0.016), "IRON", bevel=0.004)
    _ = s.lathe((0.0, 0.0, z + 0.25), [(0.14, 0.0), (0.14, 0.01), (0.05, 0.06), (0.02, 0.075), (0.0, 0.08)], "IRON",
                sides=4)
    for x in (-1.0, 1.0):
        for y in (-1.0, 1.0):
            _ = s.box((x * w, y * w, z + 0.014), (0.012, 0.012, 0.24), "IRON", bevel=0.002)
    _flame(k, s, (0.0, 0.0, z + 0.016), 0.09)
    lamp = Lamp((0.0, 0.0, z + 0.13), 1.1 * power, (1.0, 0.6, 0.3), 0.03)
    return Piece("Hanging Lantern", s, lamps=(lamp,) if k.lit else (), hangs="CEILING")


def _flame(k: Kit, s: Shape, at: Point, h: float, r: float = 0.016) -> None:
    """A candle ``h`` tall, burning if the lamps are lit."""
    x, y, z = at
    _ = s.lathe(at, [(r, 0.0), (r, h - 0.004), (0.8 * r, h), (0.0, h - 0.004)], "WAX", sides=12)
    _ = s.rod([(x, y, z + h - 0.004), (x, y, z + h + 0.008)], 0.0014, "WICK", sides=5)
    if k.lit:
        _ = s.lathe((x, y, z + h + 0.004), [(0.0, 0.0), (0.0055, 0.008), (0.006, 0.014), (0.003, 0.028), (0.0, 0.038)],
                    "FLAME", sides=8)


def _chandelier(k: Kit, *, drop: float = 1.0, power: float = 70.0, w: float = 0.8) -> Piece:
    s, kind, r = k.shape(), k.style.legs, w / 2.0
    z = -drop
    count = 8 if kind == "PLANK" else 6
    lamps: list[Lamp] = []
    _ = s.lathe((0.0, 0.0, -0.03), [(0.0, 0.0), (0.05, 0.002), (0.06, 0.03), (0.0, 0.03)], "metal", sides=18)
    angles = [2.0 * math.pi * i / count for i in range(count)]
    if kind == "PLANK":  # a cartwheel
        ring = r - 0.03
        _ = s.lathe((0.0, 0.0, z), [(ring - 0.035, 0.0), (ring + 0.03, 0.0), (ring + 0.03, 0.05), (ring - 0.035, 0.05)],
                    "wood", sides=36, closed=True)
        for a in angles[::2]:
            _ = s.place((0.0, 0.0, z + 0.008), math.degrees(a)).box((ring / 2.0, 0.0, 0.0), (ring, 0.045, 0.034),
                                                                    "wood", bevel=0.005).place()
            _ = s.rod([(ring * math.cos(a), ring * math.sin(a), z + 0.05), (0.0, 0.0, z + 0.5)], 0.004, "IRON", sides=6)
        _ = s.rod([(0.0, 0.0, z + 0.5), (0.0, 0.0, -0.02)], 0.008, "IRON", sides=6)
        ends = [(ring * math.cos(a), ring * math.sin(a), z + 0.05) for a in angles]
    elif kind == "STEEL" or kind == "TAPER":
        _ = s.rod([(0.0, 0.0, z + 0.1), (0.0, 0.0, -0.02)], 0.008, "metal", sides=8)
        ends = []
        for i, a in enumerate(angles):
            tip = (r * math.cos(a), r * math.sin(a), z + 0.06 + 0.12 * (i % 2))
            _ = s.rod([(0.0, 0.0, tip[2]), tip], 0.006, "metal", sides=6)
            _ = s.lathe(tip, [(0.0, -0.075), (0.05, -0.05), (0.062, 0.0), (0.05, 0.045), (0.015, 0.06), (0.0, 0.06)],
                        "PAPER_SHADE" if k.lit else "WHITE_COTTON", sides=16)
            lamps.append(Lamp((tip[0], tip[1], tip[2] - 0.005), power / count, radius=0.06))
    else:
        _ = s.lathe((0.0, 0.0, z), [(0.0, 0.0), (0.02, 0.012), (0.035, 0.05), (0.015, 0.08), (0.05, 0.14),
                                    (0.055, 0.18), (0.02, 0.26), (0.03, 0.29), (0.012, 0.34), (0.01, 0.42)], "metal",
                    sides=18)
        _ = s.rod([(0.0, 0.0, z + 0.4), (0.0, 0.0, -0.02)], 0.006, "metal", sides=6)
        ends = []
        for a in angles:
            c, d = math.cos(a), math.sin(a)
            path = [(0.04 * c, 0.04 * d, z + 0.17), (0.3 * r * c, 0.3 * r * d, z + 0.08),
                    (0.65 * r * c, 0.65 * r * d, z + 0.02), (0.93 * r * c, 0.93 * r * d, z + 0.07),
                    (r * c, r * d, z + 0.15)]
            _ = s.rod(path, 0.007, "metal", sides=8)
            _ = s.lathe((r * c, r * d, z + 0.15), [(0.012, 0.0), (0.035, 0.012), (0.036, 0.016), (0.0, 0.014)], "metal",
                        sides=14)
            ends.append((r * c, r * d, z + 0.163))
    for x, y, level in ends:
        _flame(k, s, (x, y, level), 0.08, 0.012)
        lamps.append(Lamp((x, y, level + 0.11), power / count, (1.0, 0.62, 0.32), 0.02))
    # One lamp in the middle does for all: many small ones cost more to render than they show.
    middle = Lamp((0.0, 0.0, z + 0.16), power, lamps[0].colour if lamps else (1.0, 0.7, 0.4), 0.7 * r)
    return Piece("Chandelier", s, lamps=(middle,) if k.lit else (), hangs="CEILING")


def _sconce(k: Kit) -> Piece:
    s, kind = k.shape(), k.style.legs
    if kind == "PLANK":  # a torch in a ring
        _ = s.box((0.0, -0.008, 0.0), (0.07, 0.016, 0.2), "IRON", bevel=0.004)
        _ = s.rod([(0.0, -0.01, 0.05), (0.0, -0.11, 0.09)], 0.008, "IRON", sides=6)
        _ = s.place((0.0, -0.1, -0.08), tilt=12.0).lathe((0.0, 0.0, 0.0), [(0.014, 0.0), (0.02, 0.3), (0.04, 0.33),
                                                                           (0.045, 0.42), (0.03, 0.44), (0.0, 0.44)],
                                                         "wood", sides=12).place()
        if k.lit:
            for i in range(4):
                a = 1.6 * i
                _ = s.lathe((0.016 * math.cos(a), -0.19 + 0.016 * math.sin(a), 0.33 + 0.01 * i),
                            [(0.0, 0.0), (0.028, 0.035), (0.03, 0.06), (0.012, 0.13), (0.0, 0.17)], "FLAME", sides=9)
        lamp = Lamp((0.0, -0.24, 0.45), 18.0, (1.0, 0.52, 0.22), 0.05)
        return Piece("Torch", s, lamps=(lamp,) if k.lit else (), hangs="WALL")
    _ = s.place((0.0, 0.0, 0.1), tilt=90.0).lathe((0.0, 0.0, 0.0), [(0.05, 0.0), (0.05, 0.012), (0.03, 0.022),
                                                                    (0.0, 0.022)], "metal", sides=18).place()
    _ = s.rod([(0.0, -0.02, 0.1), (0.0, -0.09, 0.09), (0.0, -0.11, 0.14)], 0.006, "metal", sides=8)
    _shade_of(k, s, (0.0, -0.11, 0.15), 0.07, 0.05, 0.12)
    return Piece("Wall Lamp", s, lamps=(Lamp((0.0, -0.13, 0.22), 9.0, radius=0.04),) if k.lit else (), hangs="WALL")


def _candles(k: Kit) -> Piece:
    s = k.shape()
    if k.name in ("CLASSIC", "RUSTIC") and k.chance.random() < 0.6:
        _ = s.lathe((0.0, 0.0, 0.0), [(0.05, 0.0), (0.052, 0.006), (0.015, 0.02), (0.02, 0.05), (0.01, 0.09),
                                      (0.024, 0.12), (0.024, 0.125), (0.0, 0.122)], "metal", sides=16)
        _flame(k, s, (0.0, 0.0, 0.122), 0.13, 0.011)
        top = 0.28
    else:
        for x, y, h in ((-0.03, 0.01, 0.12), (0.03, 0.02, 0.08), (0.0, -0.035, 0.055)):
            _flame(k, s, (x, y, 0.004), h, 0.024)
        _ = s.lathe((0.0, 0.0, 0.0), [(0.075, 0.0), (0.082, 0.008), (0.078, 0.008), (0.07, 0.004), (0.0, 0.004)],
                    "dish", sides=24)
        top = 0.14
    return Piece("Candles", s, lamps=(Lamp((0.0, 0.0, top + 0.05), 2.4, (1.0, 0.57, 0.26), 0.015),) if k.lit else ())


def _fireplace(k: Kit, *, w: float = 1.5, d: float = 0.42, h: float = 1.15) -> Piece:
    s, kind = k.shape(), k.style.legs
    stone = {"TAPER": "CONCRETE", "TURNED": "MARBLE", "PLANK": "RUBBLE", "STEEL": "BRICK"}[kind]
    hole, tall = 0.72, 0.68
    side = (w - hole) / 2.0
    for x in (-1.0, 1.0):
        _ = s.box((x * (hole + side) / 2.0, 0.0, 0.0), (side, d, h - 0.06), stone, bevel=0.008)
        if kind == "TURNED":
            _ = s.box((x * (hole + side) / 2.0, -d / 2.0 - 0.02, 0.0), (0.7 * side, 0.05, h - 0.2), stone, bevel=0.01)
    _ = s.box((0.0, 0.0, tall), (hole, d, h - 0.06 - tall), stone, bevel=0.004)
    _ = s.box((0.0, -0.02, h - 0.06), (w + 0.12, d + 0.09, 0.06), stone if kind != "PLANK" else "wood", bevel=0.012)
    _ = s.box((0.0, d / 2.0 - 0.02, 0.0), (hole, 0.04, tall), "WICK", bevel=0.001)
    _ = s.box((0.0, -0.18, 0.0), (w, d + 0.36, 0.03), stone, bevel=0.006)
    for x in (-0.17, 0.17):
        _ = s.box((x, 0.0, 0.03), (0.016, 0.26, 0.07), "IRON", bevel=0.003)
    for i, (y, z, turn) in enumerate(((-0.05, 0.13, 4.0), (0.07, 0.13, -7.0), (0.01, 0.2, 14.0))):
        c, sn = math.cos(math.radians(turn)) * 0.24, math.sin(math.radians(turn)) * 0.24
        _ = s.rod([(-c, y - sn, z), (0.0, y, z + 0.005), (c, y + sn, z)], (0.04, 0.045, 0.036) if i
                  else (0.045, 0.05, 0.042), "OLD_OAK", sides=9)
    if k.lit:
        _ = s.box((0.0, 0.01, 0.032), (0.42, 0.2, 0.03), "EMBERS", bevel=0.01)
        for i in range(7):
            x, r = -0.18 + 0.06 * i, k.chance.uniform(0.024, 0.04)
            up = k.chance.uniform(0.14, 0.3) * (1.0 - 0.5 * abs(i - 3) / 3.0)
            _ = s.lathe((x, k.chance.uniform(-0.05, 0.05), 0.16), [(0.0, 0.0), (r, 0.18 * up), (0.9 * r, 0.42 * up),
                                                                   (0.35 * r, 0.8 * up), (0.0, up)], "FLAME", sides=9)
    lamp = Lamp((0.0, -0.16, 0.34), 45.0, (1.0, 0.47, 0.17), 0.12)
    return Piece("Fireplace", s, (Top(-w / 2.0, -d / 2.0, w / 2.0, d / 2.0 - 0.04, h, 0.7),), (lamp,) if k.lit else (),
                 clear=0.9)


# -- On walls, floors and at windows ---------------------------------------------------------------


def _rug(k: Kit, *, w: float = 2.4, d: float = 1.6) -> Piece:
    s = k.shape()
    z = 0.012
    _ = s.quad([(-w / 2.0, -d / 2.0, z), (w / 2.0, -d / 2.0, z), (w / 2.0, d / 2.0, z), (-w / 2.0, d / 2.0, z)],
               "rug", uv=(w, d))
    _ = s.rod([(-w / 2.0, -d / 2.0, z / 2.0), (w / 2.0, -d / 2.0, z / 2.0), (w / 2.0, d / 2.0, z / 2.0),
               (-w / 2.0, d / 2.0, z / 2.0)], z / 2.0 + 0.0005, "blanket", sides=6, closed=True)
    return Piece("Rug", s, extra={"agent_rug": (w, d, 0.0)})


def _picture(k: Kit, *, w: float = 0.6, h: float = 0.45) -> Piece:
    s = k.shape()
    t = {"TURNED": 0.055, "PLANK": 0.04}.get(k.style.legs, 0.02)
    deep = 0.022
    x = w / 2.0
    _ = s.boxes("frame", ((-x + t / 2.0, -deep / 2.0, 0.0), (t, deep, h)),
                ((x - t / 2.0, -deep / 2.0, 0.0), (t, deep, h)), ((0.0, -deep / 2.0, 0.0), (w - 2.0 * t, deep, t)),
                ((0.0, -deep / 2.0, h - t), (w - 2.0 * t, deep, t)), bevel=min(0.4 * t, 0.012))
    mat = 0.0 if k.style.legs in ("TURNED", "PLANK") or min(w, h) < 0.35 else 0.05
    x0, z0 = x - t, t
    if mat:
        _ = s.quad([(-x0, -0.008, z0), (x0, -0.008, z0), (x0, -0.008, h - z0), (-x0, -0.008, h - z0)], "WHITE_COTTON")
    x0, z0 = x0 - mat, z0 + mat
    wide = max(w - 2.0 * (t + mat), 0.01)
    _ = s.quad([(-x0, -0.0095, z0), (x0, -0.0095, z0), (x0, -0.0095, h - z0), (-x0, -0.0095, h - z0)], "PICTURE",
               uv=(wide / max(h - 2.0 * z0, 0.01), 1.0))
    return Piece("Picture", s, hangs="WALL")


def _mirror(k: Kit, *, w: float = 0.55, h: float = 0.75) -> Piece:
    s = k.shape()
    if k.style.legs in ("TAPER", "STEEL"):
        r = min(w, h) / 2.0
        _ = s.place((0.0, 0.0, r), tilt=90.0).lathe((0.0, 0.0, 0.0), [(r, 0.0), (r, 0.022), (r - 0.012, 0.022),
                                                                      (r - 0.012, 0.012), (0.0, 0.012)], "metal",
                                                    sides=44)
        _ = s.lathe((0.0, 0.0, 0.0125), [(r - 0.0125, 0.0), (0.0, 0.0002)], "MIRROR", sides=44).place()
        return Piece("Mirror", s, hangs="WALL")
    t = 0.05
    _ = s.boxes("frame", ((-w / 2.0 + t / 2.0, -0.014, 0.0), (t, 0.028, h)),
                ((w / 2.0 - t / 2.0, -0.014, 0.0), (t, 0.028, h)), ((0.0, -0.014, 0.0), (w - 2.0 * t, 0.028, t)),
                ((0.0, -0.014, h - t), (w - 2.0 * t, 0.028, t)), bevel=0.012)
    _ = s.quad([(-w / 2.0 + t, -0.009, t), (w / 2.0 - t, -0.009, t), (w / 2.0 - t, -0.009, h - t),
                (-w / 2.0 + t, -0.009, h - t)], "MIRROR")
    return Piece("Mirror", s, hangs="WALL")


def _curtains(k: Kit, *, w: float = 1.4, h: float = 2.2, foot: float = 0.015) -> Piece:
    """A pair either side of a window ``w`` wide, on a pole ``h`` above the floor, down to ``foot``."""
    s = k.shape()
    reach = w / 2.0 + 0.24
    y = -0.09
    _ = s.rod([(-reach - 0.05, y, h), (reach + 0.05, y, h)], 0.013, "metal" if k.style.legs != "PLANK" else "wood",
              sides=10)
    for x in (-1.0, 1.0):
        _ = s.rod([(x * (reach - 0.03), 0.0, h), (x * (reach - 0.03), y, h)], 0.008, "metal", sides=6)
        _ = s.place((x * (reach + 0.05), y, h), lean=90.0 * x).lathe(
            (0.0, 0.0, 0.0), [(0.013, 0.0), (0.026, 0.012), (0.024, 0.035), (0.0, 0.048)],
            "metal" if k.style.legs != "PLANK" else "wood", sides=12).place()
        wide = 0.17 * w + 0.16
        folds = max(4, round(wide / 0.075))
        u = np.linspace(0.0, 1.0, folds * 6 + 1)
        rows = []
        for v in np.linspace(0.0, 1.0, 9):
            z = h - 0.02 - (h - 0.02 - foot) * float(v)
            spread = 1.0 + 0.16 * float(v) ** 2
            sway = 0.026 + 0.012 * float(v)
            wave = np.sin(u * folds * 2.0 * math.pi + 0.5 * float(v)) * sway + 0.008 * np.sin(u * 7.0 + 5.0 * float(v))
            out = x * (reach - wide * spread * (1.0 - u) if x > 0 else reach - wide * spread * u)
            rows.append(np.column_stack((out, y + wave, np.full(len(u), z))))
        _ = s.sheet(np.array(rows[::-1]), "curtain")
    return Piece("Curtains", s, hangs="WALL")


def _plant(k: Kit, *, h: float = 1.1) -> Piece:
    s = k.shape()
    r = 0.06 + 0.13 * min(h, 1.4) / 1.1
    pot = r * 1.6
    _ = s.lathe((0.0, 0.0, 0.0), [(0.72 * r, 0.0), (0.78 * r, 0.01), (r, 0.94 * pot), (r + 0.006, pot), (r - 0.01, pot),
                                  (0.9 * r, 0.86 * pot), (0.0, 0.85 * pot)], "pot", sides=26)
    _ = s.lathe((0.0, 0.0, 0.85 * pot), [(0.89 * r, 0.0), (0.4 * r, 0.02), (0.0, 0.026)], "SOIL", sides=16)
    base, kind = 0.86 * pot, k.chance.randrange(3)
    up = h - base
    if kind == 0:  # upright blades
        for i in range(max(7, int(16 * min(h, 1.0)))):
            a, away = 2.4 * i, 0.5 * r * math.sqrt((i + 0.5) / 16.0)
            tall, wide = up * k.chance.uniform(0.6, 1.0), 0.028 + 0.028 * min(h, 1.0)
            lean = 0.1 * tall * k.chance.uniform(0.4, 1.8)
            c, d = math.cos(a), math.sin(a)
            rows = []
            for v in np.linspace(0.0, 1.0, 7):
                half = wide * (0.55 + 0.75 * float(v) - 1.28 * float(v) ** 3.2)
                x, y = (away + lean * float(v) ** 2) * c, (away + lean * float(v) ** 2) * d
                rows.append([(x - d * q * max(half, 0.001) + c * 0.25 * abs(q) * half, y + c * q * max(half, 0.001)
                              + d * 0.25 * abs(q) * half, base + tall * float(v)) for q in (-1.0, 0.0, 1.0)])
            _ = s.sheet(np.array(rows), "LEAF")
    else:  # leaves on stalks: arching over, or up a stem
        count = max(9, int((16 if kind == 1 else 22) * min(h, 1.3)))
        if kind == 2:
            _ = s.rod([(0.0, 0.0, base - 0.02), (0.012, 0.01, base + 0.45 * up), (-0.01, 0.02, base + 0.88 * up)],
                      (0.011, 0.009, 0.004), "OLD_PINE", sides=7)
        for i in range(count):
            a = 2.4 * i + k.chance.uniform(-0.2, 0.2)
            c, d = math.cos(a), math.sin(a)
            share = (i + 0.5) / count
            if kind == 1:
                root, rise, out = (0.02 * c, 0.02 * d, base), up * (0.45 + 0.5 * share), (0.42 - 0.26 * share) * up + 0.04
            else:
                root, rise = (0.0, 0.0, base + (0.18 + 0.68 * share) * up), 0.12 * up
                out = (0.24 - 0.12 * share) * up + 0.02
            long = (0.3 if kind == 1 else 0.24) * up ** 0.7 * k.chance.uniform(0.8, 1.1)
            tip = (root[0] + out * c, root[1] + out * d, root[2] + rise)
            _ = s.rod([root, (root[0] + 0.45 * out * c, root[1] + 0.45 * out * d, root[2] + 0.75 * rise), tip],
                      (0.0045, 0.0035, 0.002), "LEAF", sides=5)
            wide = long * (0.42 if kind == 1 else 0.24)
            rows = []
            for v in np.linspace(0.0, 1.0, 7):
                f = float(v)
                half = wide * max(math.sin(math.pi * min(f ** 0.75, 1.0)) ** 0.8 if 0.0 < f < 1.0 else 0.0, 0.02)
                x, y = tip[0] + long * f * c * (1.0 - 0.12 * f), tip[1] + long * f * d * (1.0 - 0.12 * f)
                z = tip[2] + long * (0.16 * f - 0.55 * f * f)
                rows.append([(x - d * q * half, y + c * q * half, z + 0.3 * abs(q) * half)
                             for q in (-1.0, -0.5, 0.0, 0.5, 1.0)])
            _ = s.sheet(np.array(rows), "LEAF")
    return Piece("House Plant", s)


def _clock(k: Kit) -> Piece:
    s, r = k.shape(), 0.16
    _ = s.place((0.0, 0.0, r), tilt=90.0).lathe((0.0, 0.0, 0.0), [(r, 0.0), (r, 0.03), (r - 0.018, 0.034),
                                                                  (r - 0.02, 0.02), (0.0, 0.02)], "frame", sides=36)
    _ = s.lathe((0.0, 0.0, 0.0205), [(r - 0.021, 0.0), (0.0, 0.0002)], "WHITE_LACQUER", sides=36)
    for i in range(12):
        a = math.pi / 6.0 * i
        _ = s.place((0.0, 0.0, r), tilt=90.0)
        _ = s.block((0.118 * math.cos(a), 0.118 * math.sin(a), 0.0205), (0.009, 0.009, 0.002), "PLASTIC")
    _ = s.rod([(0.0, 0.0, 0.0245), (0.052, 0.04, 0.0245)], 0.004, "PLASTIC",
              sides=5).rod([(0.0, 0.0, 0.026), (-0.05, 0.085, 0.026)], 0.003, "PLASTIC", sides=5).place()
    return Piece("Clock", s, hangs="WALL")


def _blackboard(k: Kit, *, w: float = 3.0, h: float = 1.2) -> Piece:
    s = k.shape()
    white = k.name == "MODERN"
    _ = s.box((0.0, -0.012, 0.0), (w, 0.024, h), "WHITE_LACQUER" if white else "BLACKBOARD", bevel=0.001)
    t = 0.03 if white else 0.06
    slot = "metal" if white else "wood"
    _ = s.boxes(slot, ((-w / 2.0 + t / 2.0, -0.018, 0.0), (t, 0.036, h)),
                ((w / 2.0 - t / 2.0, -0.018, 0.0), (t, 0.036, h)), ((0.0, -0.018, 0.0), (w - 2.0 * t, 0.036, t)),
                ((0.0, -0.018, h - t), (w - 2.0 * t, 0.036, t)), ((0.0, -0.05, -0.012), (0.8 * w, 0.09, 0.016)),
                bevel=0.003)
    ink: Colour = (0.03, 0.05, 0.16) if white else (0.72, 0.72, 0.68)
    for row in range(4):
        x = -w / 2.0 + 0.25
        z = h - 0.27 - 0.19 * row
        end = x + k.chance.uniform(0.35, 0.8) * (w - 0.5)
        while x < end:  # words
            long = k.chance.uniform(0.1, 0.32)
            n = max(4, int(long / 0.02))
            line = [(x + long * i / n, -0.0262, z + 0.022 * math.sin(2.4 * i + row) * k.chance.uniform(0.5, 1.3))
                    for i in range(n + 1)]
            _ = s.rod(line, 0.0032, "COLOURED", sides=3, colour=ink)
            x += long + 0.06
    return Piece("Whiteboard" if white else "Blackboard", s, hangs="WALL")


# -- Things that lie about -------------------------------------------------------------------------


def _book_stack(k: Kit) -> Piece:
    s, z = k.shape(), 0.0
    for _ in range(k.chance.randint(2, 4)):
        t, w = k.chance.uniform(0.018, 0.035), k.chance.uniform(0.15, 0.2)
        _ = s.place((0.0, 0.0, z), k.chance.uniform(-14.0, 14.0))
        colour = _tone(k, k.chance.choice(_BRIGHT if k.name in ("MODERN", "INDUSTRIAL") else _BINDINGS))
        _ = s.block((0.0, 0.0, 0.0), (w, 0.75 * w + 0.09, 0.003), "COLOURED",
                    colour=colour).block((0.0, 0.0, t - 0.003), (w, 0.75 * w + 0.09, 0.003), "COLOURED", colour=colour)
        _ = s.block((-w / 2.0 + 0.0015, 0.0, 0.003), (0.003, 0.75 * w + 0.09, t - 0.006), "COLOURED",
                    colour=colour).block((0.002, 0.0, 0.003), (w - 0.01, 0.75 * w + 0.08, t - 0.006), "PAGES").place()
        z += t
    return Piece("Books", s)


def _open_book(k: Kit) -> Piece:
    s = k.shape()
    colour = _tone(k, k.chance.choice(_BINDINGS))
    _ = s.block((0.0, 0.0, 0.0), (0.32, 0.23, 0.004), "COLOURED", colour=colour)
    u = np.linspace(0.0, 1.0, 7)
    for side in (-1.0, 1.0):
        out = side * 0.15 * u if side > 0 else side * 0.15 * u[::-1]
        up = 0.006 + 0.016 * np.sin(np.minimum(u * 1.25, 1.0) * math.pi) ** 0.8 * (1.0 - 0.6 * u) + 0.004 * (1.0 - u)
        up = up if side > 0 else up[::-1]
        _ = s.sheet(np.array([np.column_stack((out, np.full(7, y), up)) for y in (-0.105, 0.105)]), "PAGES")
    return Piece("Open Book", s)


def _papers(k: Kit) -> Piece:
    s = k.shape()
    for i in range(k.chance.randint(3, 6)):
        _ = s.place((k.chance.uniform(-0.04, 0.04), k.chance.uniform(-0.03, 0.03), 0.0012 * i),
                    k.chance.uniform(-18.0, 18.0)).block((0.0, 0.0, 0.0), (0.21, 0.29, 0.0011), "PAGES").place()
    _ = s.rod([(-0.05, -0.06, 0.013), (0.07, 0.02, 0.013)], 0.004, "PLASTIC", sides=6)
    return Piece("Papers", s)


def _place_setting(k: Kit) -> Piece:
    """One person's plate, knife, fork and glass."""
    s = k.shape()
    if k.name == "RUSTIC":
        _ = s.lathe((0.0, 0.0, 0.0), [(0.05, 0.0), (0.09, 0.03), (0.105, 0.055), (0.1, 0.056), (0.084, 0.034),
                                      (0.045, 0.008), (0.0, 0.007)], "wood2", sides=22)
        _ = s.lathe((0.0, 0.0, 0.03), [(0.08, 0.0), (0.0, 0.004)], "FOOD", sides=16, colour=(0.3, 0.13, 0.04))
        _tankard(k, s, (0.16, 0.1, 0.0))
    else:
        _ = s.lathe((0.0, 0.0, 0.0), _PLATE, "dish", sides=28)
        _ = s.lathe((0.0, 0.0, 0.009), [(q * 0.72, z * 0.9) for q, z in _PLATE], "dish", sides=24)
        _glass_on(s, (0.15, 0.13, 0.0), stem=k.name == "CLASSIC")
    for x, wide in ((-0.155, 0.02), (0.15, 0.016)):
        _ = s.boxes("STEEL" if k.name != "CLASSIC" else "BRASS", ((x, -0.05, 0.0), (0.011, 0.11, 0.003)),
                    ((x, 0.05, 0.0), (wide, 0.09, 0.0022)), bevel=0.0009)
    return Piece("Place Setting", s)


def _glass_on(s: Shape, at: Point, *, stem: bool = False) -> None:
    if stem:
        _ = s.lathe(at, [(0.032, 0.0), (0.032, 0.002), (0.004, 0.008), (0.0035, 0.07), (0.012, 0.078), (0.036, 0.11),
                         (0.031, 0.165), (0.0298, 0.165), (0.0345, 0.11), (0.0, 0.08)], "GLASS", sides=20)
    else:
        _ = s.lathe(at, [(0.03, 0.0), (0.036, 0.11), (0.0345, 0.11), (0.029, 0.007), (0.0, 0.006)], "GLASS", sides=18)


def _tankard(k: Kit, s: Shape, at: Point) -> None:
    del k
    x, y, z = at
    _ = s.lathe(at, [(0.046, 0.0), (0.048, 0.01), (0.042, 0.125), (0.037, 0.125), (0.041, 0.095), (0.0, 0.095)],
                "wood", sides=14)
    for level in (0.022, 0.1):
        _ = s.lathe((x, y, z + level), [(0.046, 0.0), (0.0485, 0.0), (0.0485, 0.01), (0.046, 0.01)], "IRON", sides=14,
                    closed=True)
    _ = s.rod([(x + 0.043, y, z + 0.1), (x + 0.08, y, z + 0.09), (x + 0.08, y, z + 0.035), (x + 0.045, y, z + 0.025)],
              0.007, "wood", sides=6)


def _mug(k: Kit) -> Piece:
    s = k.shape()
    if k.name == "RUSTIC":
        _tankard(k, s, (0.0, 0.0, 0.0))
        return Piece("Tankard", s)
    _cup(s, (0.0, 0.0, 0.0), "dish" if k.chance.random() < 0.5 else "pot")
    _ = s.lathe((0.0, 0.0, 0.066), [(0.034, 0.0), (0.0, 0.0002)], "FOOD", sides=14, colour=(0.05, 0.022, 0.01))
    return Piece("Mug", s)


_BOTTLE = ((0.034, 0.0), (0.037, 0.006), (0.037, 0.17), (0.03, 0.2), (0.014, 0.235), (0.0125, 0.285), (0.0155, 0.29),
           (0.0155, 0.302), (0.0, 0.302))


def _bottle_on(k: Kit, s: Shape, at: Point, size: float = 1.0) -> None:
    slot = k.chance.choice(("GREEN_GLASS", "AMBER_GLASS", "GREEN_GLASS", "GLASS"))
    fat = k.chance.uniform(0.9, 1.35)
    tall = size * k.chance.uniform(0.85, 1.05) / fat**0.5
    _ = s.lathe(at, [(q * fat * size, z * tall) for q, z in _BOTTLE], slot, sides=14)
    x, y, z = at
    _ = s.lathe((x, y, z + 0.06 * tall), [(0.0376 * fat * size, 0.0), (0.0376 * fat * size, 0.075 * tall)], "COLOURED",
                sides=14, colour=_tone(k, k.chance.choice(((0.6, 0.5, 0.34), (0.5, 0.1, 0.06), (0.07, 0.1, 0.13)))))
    _ = s.lathe((x, y, z + 0.3 * tall), [(0.012, 0.0), (0.011, 0.018), (0.0, 0.018)], "OLD_PINE", sides=8)


def _bottles(k: Kit) -> Piece:
    s = k.shape()
    for i in range(k.chance.randint(1, 3)):
        _bottle_on(k, s, (0.095 * i - 0.09, k.chance.uniform(-0.03, 0.03), 0.0))
    return Piece("Bottles", s)


def _bowl(k: Kit) -> Piece:
    s = k.shape()
    _ = s.lathe((0.0, 0.0, 0.0), [(0.05, 0.0), (0.055, 0.008), (0.115, 0.045), (0.14, 0.085), (0.135, 0.086),
                                  (0.108, 0.05), (0.05, 0.016), (0.0, 0.014)], "wood2" if k.name == "RUSTIC"
                else "dish", sides=28)
    colour = k.chance.choice(((0.5, 0.05, 0.02), (0.35, 0.45, 0.06), (0.65, 0.28, 0.02)))
    for i in range(7):
        a, away = 2.0 * math.pi * i / 6.0, 0.058 if i < 6 else 0.0
        r = k.chance.uniform(0.033, 0.039)
        _ = s.lathe((away * math.cos(a), away * math.sin(a), 0.03 if i < 6 else 0.075),
                    [(0.0, 0.08 * r), (0.6 * r, 0.2 * r), (r, 0.95 * r), (0.75 * r, 1.7 * r), (0.25 * r, 1.9 * r),
                     (0.0, 1.78 * r)], "FOOD",
                    sides=12, colour=_tone(k, colour))
    return Piece("Fruit Bowl", s)


def _vase(k: Kit) -> Piece:
    s, h = k.shape(), 0.24
    _ = s.lathe((0.0, 0.0, 0.0), [(q * 0.085, v * h) for q, v in _VASE], "pot", sides=24)
    colour = k.chance.choice(((0.75, 0.7, 0.62), (0.6, 0.08, 0.1), (0.75, 0.45, 0.06), (0.36, 0.2, 0.5)))
    for i in range(k.chance.randint(5, 9)):
        a = 2.4 * i
        out, tall = 0.03 + 0.012 * i, k.chance.uniform(0.2, 0.32)
        tip = (out * math.cos(a) * 1.8, out * math.sin(a) * 1.8, h + tall * 0.75)
        _ = s.rod([(0.0, 0.0, 0.7 * h), (0.012 * math.cos(a), 0.012 * math.sin(a), h), tip], (0.002, 0.002, 0.0016),
                  "LEAF", sides=5)
        _ = s.lathe((tip[0], tip[1], tip[2] - 0.008), [(0.0, 0.0), (0.012, 0.004), (0.03, 0.018), (0.026, 0.03),
                                                       (0.014, 0.022), (0.0, 0.026)], "FOOD", sides=9,
                    colour=_tone(k, colour))
        for q in (0.35, 0.6):
            leaf = np.array([[(tip[0] * q + 0.03 * f * math.cos(a + 1.3 * (1 if q < 0.5 else -1)) - w * 0.012
                               * math.sin(a), tip[1] * q + 0.03 * f * math.sin(a + 1.3) + w * 0.012 * math.cos(a),
                              h + (tip[2] - h) * q + 0.022 * f) for w in (-math.sin(math.pi * f) - 0.05,
                                                                          math.sin(math.pi * f) + 0.05)]
                             for f in (0.0, 0.35, 0.7, 1.0)])
            _ = s.sheet(leaf, "LEAF")
    return Piece("Vase of Flowers", s)


def _television(k: Kit, *, w: float = 1.2) -> Piece:
    s, h = k.shape(), 0.565 * w
    for x in (-0.3 * w, 0.3 * w):
        _ = s.rod([(x, -0.1, 0.004), (x, 0.0, 0.055), (x, 0.1, 0.004)], 0.007, "PLASTIC", sides=6)
    _ = s.box((0.0, 0.0, 0.05), (w, 0.035, h), "PLASTIC", bevel=0.004)
    _ = s.box((0.0, -0.0175, 0.06), (w - 0.016, 0.003, h - 0.024), "SCREEN", bevel=0.0008)
    return Piece("Television", s)


def _computer(k: Kit) -> Piece:
    s = k.shape()
    if k.name in ("CLASSIC", "RUSTIC"):  # a typewriter
        _ = s.box((0.0, 0.03, 0.01), (0.3, 0.2, 0.07), "BLACK_STEEL", bevel=0.02)
        _ = s.rod([(-0.18, 0.08, 0.12), (0.18, 0.08, 0.12)], 0.019, "RUBBER",
                  sides=14).box((0.0, 0.07, 0.08), (0.3, 0.05, 0.03), "BLACK_STEEL", bevel=0.006)
        for row in range(4):
            for i in range(10):
                _ = s.lathe((-0.112 + 0.025 * i + 0.006 * (row % 2), -0.07 - 0.026 * (3 - row) + 0.03,
                             0.03 + 0.016 * row), [(0.009, 0.0), (0.009, 0.004), (0.0, 0.0045)], "BRASS", sides=8)
        _ = s.box((0.0, -0.05, 0.006), (0.3, 0.14, 0.024), "BLACK_STEEL", bevel=0.007)
        _ = s.quad([(-0.105, 0.085, 0.13), (0.105, 0.085, 0.13), (0.105, 0.12, 0.3), (-0.105, 0.12, 0.3)],
                   "PAGES").quad([(0.105, 0.086, 0.13), (-0.105, 0.086, 0.13), (-0.105, 0.121, 0.3),
                                  (0.105, 0.121, 0.3)], "PAGES")
        return Piece("Typewriter", s)
    _ = s.boxes("STEEL", ((0.0, 0.12, 0.0), (0.22, 0.17, 0.01)), ((0.0, 0.15, 0.01), (0.05, 0.02, 0.24)), bevel=0.004)
    _ = s.box((0.0, 0.125, 0.12), (0.61, 0.026, 0.36), "PLASTIC",
              bevel=0.004).box((0.0, 0.1115, 0.128), (0.594, 0.002, 0.34), "SCREEN", bevel=0.0005)
    _ = s.box((0.0, -0.1, 0.0), (0.42, 0.13, 0.012), "PLASTIC", bevel=0.004)
    for row in range(4):
        _ = s.box((0.0, -0.142 + 0.028 * row, 0.012), (0.39, 0.022, 0.005), "RUBBER", bevel=0.002)
    _ = s.cushion((0.28, -0.1, 0.005), (0.06, 0.1, 0.025), "PLASTIC", puff=0.3, soft=0.9, n=4)
    return Piece("Computer", s)


def _kettle(k: Kit) -> Piece:
    s = k.shape()
    slot = "COPPER" if k.name in ("CLASSIC", "RUSTIC") else "STEEL"
    _ = s.lathe((0.0, 0.0, 0.0), [(0.075, 0.0), (0.09, 0.01), (0.085, 0.08), (0.05, 0.13), (0.035, 0.135),
                                  (0.034, 0.142), (0.01, 0.15), (0.012, 0.165), (0.0, 0.168)], slot, sides=24)
    _ = s.rod([(0.075, 0.0, 0.05), (0.12, 0.0, 0.09), (0.135, 0.0, 0.13)], (0.017, 0.011, 0.008), slot, sides=8)
    _ = s.rod([(-0.07, 0.0, 0.1), (-0.075, 0.0, 0.19), (0.0, 0.0, 0.22), (0.05, 0.0, 0.18), (0.045, 0.0, 0.125)],
              0.007, "PLASTIC" if slot == "STEEL" else "wood", sides=6)
    return Piece("Kettle", s)


def _pan(k: Kit) -> Piece:
    s = k.shape()
    slot = "COPPER" if k.name in ("CLASSIC", "RUSTIC") else "STEEL"
    _ = s.lathe((0.0, 0.0, 0.0), [(0.1, 0.0), (0.108, 0.006), (0.11, 0.105), (0.106, 0.105), (0.103, 0.01),
                                  (0.0, 0.008)], slot, sides=28)
    _ = s.lathe((0.0, 0.0, 0.106), [(0.112, 0.0), (0.1, 0.012), (0.02, 0.022), (0.012, 0.03), (0.016, 0.042),
                                    (0.0, 0.045)], slot, sides=28)
    for x in (-1.0, 1.0):
        _ = s.rod([(x * 0.108, -0.035, 0.08), (x * 0.14, -0.03, 0.085), (x * 0.14, 0.03, 0.085),
                   (x * 0.108, 0.035, 0.08)], 0.005, "BRASS" if slot == "COPPER" else slot, sides=6)
    return Piece("Cooking Pot", s)


def _cutting_board(k: Kit) -> Piece:
    s = k.shape()
    _ = s.box((0.0, 0.0, 0.0), (0.38, 0.25, 0.02), "wood2" if k.name == "RUSTIC" else "OAK", bevel=0.006)
    loaf = 0.2
    ends = [(float(v), math.sin(math.pi * min(max(float(v), 0.04), 0.96)) ** 0.4) for v in np.linspace(0.0, 1.0, 9)]
    rows = np.array([[(-loaf / 2.0 + loaf * v, 0.055 * math.cos(a) * thick, 0.02 + 0.075 * math.sin(a) * thick)
                      for a in np.linspace(math.pi, 0.0, 9)] for v, thick in ends])
    _ = s.sheet(rows, "FOOD", colour=(0.36, 0.16, 0.05))
    _ = s.boxes("STEEL", ((0.03, -0.09, 0.02), (0.17, 0.028, 0.002)),
                bevel=0.0006).box((-0.105, -0.09, 0.02), (0.1, 0.022, 0.012), "wood", bevel=0.004)
    return Piece("Bread Board", s)


def _towels(k: Kit) -> Piece:
    s = k.shape()
    for i in range(3):
        _ = s.cushion((0.0, 0.0, 0.05 * i), (0.3, 0.22, 0.052), "accent" if i == 1 else "bed", puff=0.05, soft=0.8, n=5)
    return Piece("Towels", s)


def _soap(k: Kit) -> Piece:
    s = k.shape()
    for x, h, slot in ((-0.035, 0.13, "AMBER_GLASS"), (0.04, 0.1, "dish")):
        _ = s.lathe((x, 0.0, 0.0), [(0.027, 0.0), (0.03, 0.005), (0.03, 0.8 * h), (0.012, 0.9 * h), (0.012, h),
                                    (0.0, h)], slot, sides=16)
    _ = s.rod([(-0.035, 0.0, 0.13), (-0.035, 0.0, 0.16), (-0.035, -0.035, 0.16)], 0.004, "PLASTIC", sides=6)
    return Piece("Soap", s)


# -- Shops and schools -----------------------------------------------------------------------------


def _school_desk(k: Kit) -> Piece:
    s = k.shape()
    steel = k.name in ("MODERN", "INDUSTRIAL")
    w, d, h = 0.68, 0.5, 0.72
    if steel:
        for x in (-1.0, 1.0):
            _ = s.rod([(x * 0.3, -0.2, 0.0), (x * 0.3, -0.2, h - 0.03), (x * 0.3, 0.2, h - 0.03), (x * 0.3, 0.2, 0.0)],
                      0.013, "metal", sides=8)
    else:
        for x in (-1.0, 1.0):
            _ = s.boxes("metal", ((x * 0.29, 0.02, 0.0), (0.03, 0.4, 0.03)),
                        ((x * 0.29, 0.0, 0.03), (0.03, 0.05, h - 0.06)),
                        ((x * 0.29, 0.0, h - 0.13), (0.03, 0.34, 0.03)))
    _ = s.box((0.0, 0.0, h - 0.13), (w - 0.06, d - 0.06, 0.014), "metal" if steel else "wood", bevel=0.003)
    _ = s.boxes("metal" if steel else "wood", ((0.0, d / 2.0 - 0.04, h - 0.12), (w - 0.06, 0.012, 0.095)), bevel=0.002)
    _ = s.box((0.0, 0.0, h - 0.024), (w, d, 0.024), "wood", bevel=0.006)
    return Piece("School Desk", s, (Top(-w / 2.0, -d / 2.0, w / 2.0, d / 2.0, h, 0.4),), clear=0.5)


def _goods(k: Kit, s: Shape, x0: float, x1: float, front: float, z: float, room: float, deep: float) -> None:
    """Rows of one thing, then of another, as a shop has them."""
    x = x0
    while x < x1 - 0.06:
        kind = k.chance.randrange(4)
        colour = k.chance.choice(_BRIGHT)
        wide = k.chance.uniform(0.06, 0.12)
        run = min(k.chance.randint(3, 6), int((x1 - x) / (wide + 0.008)))
        tall = min(room - 0.03, k.chance.uniform(0.12, 0.26))
        for i in range(run):
            at = (x + (i + 0.5) * (wide + 0.008), front + wide / 2.0 + 0.01, z)
            if kind == 0:
                r = 0.42 * wide
                _ = s.lathe(at, [(r, 0.0), (r, 0.7 * tall), (0.4 * r, 0.86 * tall), (0.4 * r, tall), (0.0, tall)],
                            "COLOURED", sides=10, colour=colour)
            elif kind == 1:
                r = 0.46 * wide
                _ = s.lathe(at, [(r, 0.0), (r, 0.6 * tall), (r - 0.004, 0.62 * tall), (0.0, 0.62 * tall)], "COLOURED",
                            sides=12, colour=colour)
            else:
                _ = s.block((at[0], front + min(deep, 0.2) / 2.0 + 0.005, z),
                            (wide, min(deep, 0.2), tall if kind == 2 else 0.6 * tall), "COLOURED", colour=colour)
        x += run * (wide + 0.008) + k.chance.uniform(0.02, 0.07)
        if run == 0:
            break


def _gondola(k: Kit, *, w: float = 1.2, d: float = 0.5, h: float = 1.5, both: bool = False) -> Piece:
    """Shop shelves stacked with goods; ``both`` has them on either side."""
    s = k.shape()
    slot = "wood" if k.name in ("CLASSIC", "RUSTIC") else "wood2"
    deep = d / 2.0 if both else d
    _ = s.box((0.0, 0.0, 0.0), (w, d, 0.12), slot, bevel=0.004)
    _ = s.box((0.0, 0.0 if both else d / 2.0 - 0.012, 0.12), (w - 0.004, 0.024, h - 0.12), slot, bevel=0.002)
    for x in (-w / 2.0 + 0.012, w / 2.0 - 0.012):
        _ = s.box((x, 0.0 if both else d / 2.0 - 0.02, 0.12), (0.024, 0.04, h - 0.12), "metal" if slot == "wood2"
                  else slot, bevel=0.002)
    rows = max(2, round((h - 0.15) / 0.34))
    each = (h - 0.13) / rows
    for turn in (0.0, 180.0) if both else (0.0,):
        _ = s.place((0.0, 0.0, 0.0), turn)
        for i in range(rows):
            z = 0.12 + i * each
            reach = deep * (1.0 - 0.09 * i) - 0.02
            back = 0.0 if both else d / 2.0 - 0.024
            if i:
                _ = s.box((0.0, back - reach / 2.0, z), (w - 0.03, reach, 0.018), slot, bevel=0.003)
                _ = s.box((0.0, back - reach - 0.002, z - 0.012), (w - 0.03, 0.006, 0.034), "WHITE_LACQUER"
                          if slot == "wood2" else slot, bevel=0.001)
            _goods(k, s, -w / 2.0 + 0.03, w / 2.0 - 0.03, back - reach + 0.015, z + (0.019 if i else 0.001),
                   each - 0.02, reach - 0.03)
    _ = s.place()
    return Piece("Shop Shelves", s, clear=0.8)


def _till(k: Kit, *, w: float = 1.6, d: float = 0.62) -> Piece:
    made = _bar(k, w=w, d=d, h=0.98)
    s = made.shape
    x, z = w / 2.0 - 0.32, 0.98
    old = k.name in ("CLASSIC", "RUSTIC")
    body = "BRASS" if old else "PLASTIC"
    _ = s.box((x, 0.0, z), (0.36, 0.34, 0.1), "wood" if old else body, bevel=0.006)
    _ = s.place((x, 0.02, z + 0.1), tilt=0.0).box((0.0, 0.05, 0.0), (0.32, 0.16, 0.2 if old else 0.02), body,
                                                  bevel=0.01)
    if old:
        for row in range(3):
            for i in range(6):
                _ = s.lathe((-0.11 + 0.044 * i, -0.13 + 0.035 * row, 0.02 + 0.035 * row),
                            [(0.013, 0.0), (0.013, 0.006), (0.0, 0.007)], "CERAMIC", sides=10)
        _ = s.box((0.0, -0.07, 0.0), (0.3, 0.13, 0.06), body, bevel=0.01)
    else:
        screen = s.place((x, 0.09, z + 0.12), turn=180.0, tilt=18.0)
        _ = screen.box((0.0, 0.0, 0.0), (0.34, 0.02, 0.24), "PLASTIC", bevel=0.004)
        _ = screen.box((0.0, 0.011, 0.01), (0.32, 0.002, 0.22), "SCREEN", bevel=0.0005)
    _ = s.place()
    # Whoever serves stands behind it.
    return Piece("Shop Counter", s, (Top(-w / 2.0, -d / 2.0, w / 2.0 - 0.55, d / 2.0, z, 0.5),), clear=0.8)


#: Every kind of furniture there is, by name, and what makes it.
PIECES: dict[str, Callable[..., Piece]] = {
    "CHAIR": _chair, "ARMCHAIR": _armchair, "SOFA": _sofa, "STOOL": _stool, "BAR_STOOL": _bar_stool, "BENCH": _bench,
    "DESK_CHAIR": _office_chair,
    "TABLE": _table, "ROUND_TABLE": _round_table, "COFFEE_TABLE": _coffee_table, "BEDSIDE_TABLE": _side_table,
    "DESK": _desk, "BAR": _bar,
    "BED": _bed, "BOOKCASE": _bookcase, "WARDROBE": _wardrobe, "DRESSER": _dresser, "SIDEBOARD": _sideboard,
    "WALL_SHELF": _wall_shelf, "CHEST": _chest,
    "BARREL": _barrel, "CRATE": _crate, "COUNTER": _counter, "WALL_CUPBOARD": _wall_cabinet, "FRIDGE": _fridge,
    "COOKER": _range, "HOOD": _hood,
    "TOILET": _toilet, "WASHBASIN": _basin, "BATH": _bath, "SHOWER": _shower, "TOWEL_RAIL": _towel_rail,
    "FLOOR_LAMP": _floor_lamp, "TABLE_LAMP": _table_lamp, "HANGING_LAMP": _pendant, "CHANDELIER": _chandelier,
    "WALL_LAMP": _sconce, "CANDLES": _candles, "FIREPLACE": _fireplace,
    "RUG": _rug, "PICTURE": _picture, "MIRROR": _mirror, "CURTAINS": _curtains, "PLANT": _plant, "CLOCK": _clock,
    "BLACKBOARD": _blackboard,
    "BOOKS": _book_stack, "OPEN_BOOK": _open_book, "PAPERS": _papers, "PLACE_SETTING": _place_setting, "MUG": _mug,
    "BOTTLES": _bottles, "FRUIT_BOWL": _bowl, "VASE": _vase,
    "TELEVISION": _television, "COMPUTER": _computer, "KETTLE": _kettle, "POT": _pan, "BREAD_BOARD": _cutting_board,
    "TOWELS": _towels, "SOAP": _soap,
    "SCHOOL_DESK": _school_desk, "SHOP_SHELVES": _gondola, "SHOP_COUNTER": _till,
}
