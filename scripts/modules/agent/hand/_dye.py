# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
Other colours for a painted picture: what is of one family of colours in it (the blue of a costume, say) becomes another, and
its shades, folds and patterns stay. Worked out in OKLab, where equal steps look equal.
"""

from __future__ import annotations

__all__ = ("Family", "dyed", "lch", "lightness", "share_of")

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from ._picture import encoded
from ._work import linear

Floats = npt.NDArray[np.float64]
Bytes = npt.NDArray[np.uint8]

_TO_CONES = np.array(((0.4122214708, 0.5363325363, 0.0514459929), (0.2119034982, 0.6806995451, 0.1073969566), (0.0883024619, 0.2817188376, 0.6299787005)))
_TO_LAB = np.array(((0.2104542553, 0.7936177850, -0.0040720468), (1.9779984951, -2.4285922050, 0.4505937099), (0.0259040371, 0.7827717662, -0.8086757660)))
_FROM_LAB, _FROM_CONES = np.linalg.inv(_TO_LAB), np.linalg.inv(_TO_CONES)
_FULL = 0.3  # the strongest colour a screen shows, about


@dataclass(frozen=True)
class Family:
    """Colours that become others together: those whose hue is within ``wide`` degrees of ``of``'s, or all for 0."""

    of: str
    to: Floats
    wide: float = 0.0
    #: Colours weaker than the first are none of it, stronger than the second are all; for ``pale`` the other way round.
    strong: tuple[float, float] = (0.02, 0.05)
    #: What is almost white, or grey, and at least so light.
    pale: float = 0.0
    #: Its other tones keep their distance from it, as a blush does on any skin.
    beside: bool = False
    #: How gently it begins, in degrees to each side of ``wide``.
    soft: float = 8.0
    #: Its hues and strengths come close together, as hair is one colour in whatever blues it was painted.
    even: bool = False


def lch(colour: Floats) -> tuple[float, float, float]:
    """Lightness (0..1), strength (0 is grey) and hue (degrees) of a displayed colour."""
    lab = _lab(np.asarray(colour, dtype=np.float64)[None])[0]
    return float(lab[0]), float(math.hypot(lab[1], lab[2])), math.degrees(math.atan2(lab[2], lab[1])) % 360.0


def _lab(colours: Floats) -> Floats:
    return np.cbrt(linear(colours) @ _TO_CONES.T) @ _TO_LAB.T


def _shown(lab: Floats) -> Floats:
    """As displayed; what no screen can show loses strength, not hue."""
    out = (lab @ _FROM_LAB.T) ** 3 @ _FROM_CONES.T
    for _ in range(6):
        over = (out.max(axis=1) > 1.002) | (out.min(axis=1) < -0.002)
        if not over.any():
            break
        lab = lab.copy()
        lab[over, 1:] *= 0.88
        out[over] = (lab[over] @ _FROM_LAB.T) ** 3 @ _FROM_CONES.T
    return encoded(out)


def _step(x: Floats, low: float, high: float) -> Floats:
    t = np.clip((x - low) / (high - low), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _belongs(family: Family, light: Floats, strong: Floats, hue: Floats) -> Floats:
    """How much of each colour is of the family, 0 to 1."""
    if family.pale > 0.0:
        return (1.0 - _step(strong, *family.strong)) * _step(light, family.pale - 0.08, family.pale + 0.08)
    if family.wide > 0.0:
        away = np.abs((hue - lch(_hex(family.of))[2] + 180.0) % 360.0 - 180.0)
        return (1.0 - _step(away, family.wide - family.soft, family.wide + family.soft)) * _step(strong, *family.strong)
    return np.ones(len(light))


def _hex(colour: str) -> Floats:
    return np.array([int(colour[k:k + 2], 16) / 255.0 for k in (1, 3, 5)])


def share_of(pixels: Bytes, family: Family) -> float:
    """How much of a picture is of a family of colours, 0 to 1."""
    lab = _lab(pixels[::8, ::8, :3].reshape(-1, 3) / 255.0)
    return float(_belongs(family, lab[:, 0], np.hypot(lab[:, 1], lab[:, 2]), np.degrees(np.arctan2(lab[:, 2], lab[:, 1]))).mean())


def lightness(pixels: Bytes) -> float:
    """How light a picture is on the whole, 0 (black) to 1 (white)."""
    return float(_lab(pixels[::8, ::8, :3].reshape(-1, 3) / 255.0)[:, 0].mean())


def _changed(colours: Floats, families: Sequence[Family]) -> Floats:
    lab = _lab(colours)
    light, strong, hue = lab[:, 0], np.hypot(lab[:, 1], lab[:, 2]), np.degrees(np.arctan2(lab[:, 2], lab[:, 1]))
    out, left = np.zeros_like(lab), np.ones(len(lab))
    for family in families:
        of, to = lch(_hex(family.of)), lch(family.to)
        share = _belongs(family, light, strong, hue)
        share = np.minimum(share, left)
        left = left - share
        if family.pale > 0.0:
            # White is not a hue that turns: it is multiplied, as cloth is by its dye.
            tint = np.array((to[0] / max(of[0], 1e-3), to[1] * math.cos(math.radians(to[2])), to[1] * math.sin(math.radians(to[2]))))
            new = np.column_stack([light * tint[0], lab[:, 1] * tint[0] + tint[1] * light, lab[:, 2] * tint[0] + tint[2] * light])
        else:
            # Black stays black and white white; between them the family's own lightness goes to the new one.
            ends, middle = (0.0, of[0], 1.0), min(max(to[0], 0.12), 0.94)
            tone = np.interp(light, ends, (0.0 if to[0] > 0.12 else to[0] * 0.5, middle, 1.0))
            if family.beside:
                aside = lab[:, 1:] - _lab(_hex(family.of)[None])[0, 1:]
                strength = np.clip(tone / middle, 0.0, 1.0)[:, None]  # a dark line on it stays a dark line
                out += share[:, None] * np.column_stack([tone, (_lab(family.to[None])[0, 1:] + 0.8 * aside) * strength**2])
                continue
            # Its hues come closer together: what lies far apart among blues would not be one colour among reds.
            ratio = strong / max(of[1], 1e-3)
            if family.even:
                ratio = np.where(ratio > 1.0, ratio**0.3, ratio)
            colour = np.minimum(ratio * min(to[1], 3.0 * of[1]), _FULL)
            off = (hue - of[2] + 180.0) % 360.0 - 180.0
            way = np.radians(to[2] + (0.15 if family.even else 0.6) * off if to[1] > 0.004 else hue)
            new = np.column_stack([tone, colour * np.cos(way), colour * np.sin(way)])
        out += share[:, None] * new
    return _shown(out + left[:, None] * lab)


def dyed(pixels: Bytes, families: Sequence[Family]) -> Bytes:
    """A picture (rows x columns x 3 or more channels, 0..255) in other colours."""
    rgb = pixels[..., :3].astype(np.uint32)
    code = (rgb[..., 0] << 16) | (rgb[..., 1] << 8) | rgb[..., 2]
    # A picture of four million pixels has some fifty thousand colours: each is worked out once.
    there = np.zeros(1 << 24, dtype=np.bool_)
    there[code] = True
    known = np.flatnonzero(there)
    colours = np.column_stack([known >> 16, (known >> 8) & 255, known & 255]) / 255.0
    table = np.zeros((1 << 24, 3), dtype=np.uint8)
    table[known] = np.clip(np.rint(_changed(colours, families) * 255.0), 0, 255).astype(np.uint8)
    out = pixels.copy()
    out[..., :3] = table[code]
    return out
