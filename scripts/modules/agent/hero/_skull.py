# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
The shape of an anime head, as a function of place: below 0 inside, above outside, about the distance in metres near the
surface. ``agent.hero.anime`` lays its mesh on it.

The head faces -Y with its chin near the origin; ``HEIGHT`` is chin to crown. It is a stack of rounded sections, whose
widths and depths are tables over the height, with a neck, a nose and lips melted in.
"""

from __future__ import annotations

__all__ = ("HEIGHT", "Skull", "curve")

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

Floats = npt.NDArray[np.float64]

HEIGHT = 0.235
#: Height, half width, front, back, where it is widest (y), how square (2 is an ellipse).
_SECTIONS: tuple[tuple[float, ...], ...] = (
    (-0.0030, 0.0020, -0.0670, -0.0590, -0.0620, 2.0),
    (0.0010, 0.0115, -0.0735, -0.0490, -0.0590, 2.0),
    (0.0060, 0.0200, -0.0770, -0.0380, -0.0550, 2.0),
    (0.0140, 0.0310, -0.0800, -0.0240, -0.0480, 2.0),
    (0.0260, 0.0450, -0.0828, -0.0040, -0.0370, 2.05),
    (0.0400, 0.0585, -0.0850, 0.0220, -0.0230, 2.15),
    (0.0550, 0.0690, -0.0862, 0.0520, -0.0090, 2.3),
    (0.0750, 0.0775, -0.0868, 0.0800, 0.0030, 2.45),
    (0.0980, 0.0828, -0.0862, 0.0970, 0.0100, 2.45),
    (0.1200, 0.0858, -0.0880, 0.1040, 0.0130, 2.35),
    (0.1420, 0.0870, -0.0896, 0.1070, 0.0140, 2.2),
)
_ROUND = 2.2  # how full the crown is: 2 is an ellipsoid
#: The neck: height, middle (y), half width, half depth.
_NECK: tuple[tuple[float, ...], ...] = (
    (-0.0400, 0.0345, 0.0440, 0.0430),
    (-0.0180, 0.0300, 0.0385, 0.0390),
    (0.0200, 0.0230, 0.0350, 0.0360),
    (0.0700, 0.0150, 0.0350, 0.0360),
)


def curve(at: npt.ArrayLike, knots: Sequence[float] | Floats, values: Sequence[float] | Floats) -> Floats:
    """A smooth line through the knots that never overshoots them (Fritsch and Carlson's), level beyond its ends."""
    x, y = np.asarray(knots, dtype=np.float64), np.asarray(values, dtype=np.float64)
    step = np.diff(x)
    slope = np.diff(y) / step
    ends = np.zeros(len(x))
    ends[0], ends[-1] = slope[0], slope[-1]
    same = slope[:-1] * slope[1:] > 0.0
    a, b = 2.0 * step[1:] + step[:-1], step[1:] + 2.0 * step[:-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        ends[1:-1] = np.where(same, (a + b) / (a / slope[:-1] + b / slope[1:]), 0.0)
    p = np.clip(np.asarray(at, dtype=np.float64), x[0], x[-1])
    k = np.clip(np.searchsorted(x, p, side="right") - 1, 0, len(x) - 2)
    h, t = step[k], (p - x[k]) / step[k]
    return np.asarray(y[k] * (1 + 2 * t) * (1 - t) ** 2 + h * ends[k] * t * (1 - t) ** 2
                      + y[k + 1] * t * t * (3 - 2 * t) + h * ends[k + 1] * t * t * (t - 1), dtype=np.float64)


def _melted(a: Floats, b: Floats, reach: float) -> Floats:
    """Two shapes as one, the crease between them filled over about ``reach``."""
    share = np.maximum(reach - np.abs(a - b), 0.0) / reach
    return np.asarray(np.minimum(a, b) - 0.25 * reach * share * share, dtype=np.float64)


def _ball(p: Floats, centre: Sequence[float], radii: Sequence[float]) -> Floats:
    """About the distance to an ellipsoid."""
    r = np.asarray(radii)
    q = (p - np.asarray(centre)) / r
    near = np.linalg.norm(q, axis=-1)
    return np.asarray(near * (near - 1.0) / np.maximum(np.linalg.norm(q / r, axis=-1), 1e-9), dtype=np.float64)


def _rod(p: Floats, a: Sequence[float], b: Sequence[float], thick: tuple[float, float]) -> Floats:
    """The distance to a rod from ``a`` to ``b`` with round ends, ``thick`` at each."""
    start, along = np.asarray(a), np.asarray(b) - np.asarray(a)
    t = np.clip((p - start) @ along / float(along @ along), 0.0, 1.0)
    return np.asarray(np.linalg.norm(p - start - t[..., None] * along, axis=-1) - (thick[0] + t * (thick[1] - thick[0])),
                      dtype=np.float64)


@dataclass(frozen=True)
class Skull:
    """
    One head's shape.

    :ivar jaw: -1 round and soft to 1 lean and pointed.
    :ivar length: How long the lower face is: -1 a child's to 1 an adult's.
    :ivar cheeks: -1 hollow to 1 full.
    :ivar nose: How far the nose stands out, 1 as drawn on most girls.
    :ivar eyes: The eyes' middle (x, z) and half their width and height, for their hollows.
    """

    jaw: float = 0.0
    length: float = 0.0
    cheeks: float = 0.0
    nose: float = 1.0
    eyes: tuple[float, float, float, float] = (0.0400, 0.0900, 0.0225, 0.0215)

    def _section(self, p: Floats) -> Floats:
        """How far out of its section each point is: 0 on the skin, -1 in the middle."""
        table = np.array(_SECTIONS, dtype=np.float64)
        z = p[..., 2]
        top = table[-1, 0]
        width, front, back, middle, square = (curve(z, table[:, 0], table[:, k]) for k in range(1, 6))
        low = np.exp(-(((z - 0.022) / 0.024) ** 2))
        width = width * (1.0 - 0.10 * self.jaw * low + 0.05 * self.cheeks * np.exp(-(((z - 0.050) / 0.022) ** 2)))
        across = np.abs(p[..., 0]) / width
        deep = p[..., 1] - middle
        deep = np.where(deep < 0.0, -deep / (middle - front), deep / (back - middle))
        out = (across ** square + deep ** square) ** (1.0 / square)
        # Past its widest the skull closes like an egg; past the chin it is gone.
        up = np.maximum(z - top, 0.0) / (HEIGHT - top)
        out = (out ** _ROUND + up ** _ROUND) ** (1.0 / _ROUND) - 1.0
        return np.asarray(out + np.maximum(table[0, 0] - z, 0.0) / 0.004, dtype=np.float64)

    def _head(self, p: Floats) -> Floats:
        value = self._section(p)
        step = 1e-5
        grow = np.stack([self._section(p + step * axis) - value for axis in np.eye(3)], axis=-1) / step
        near = value / np.maximum(np.linalg.norm(grow, axis=-1), 1.0)
        # Far below the jaw that is much too small: the jaw's underside is all above a slanted plane.
        under = (0.0265 + 0.54 * p[..., 1] - p[..., 2]) / 1.1365
        return np.maximum(near, under)

    @staticmethod
    def _neck(p: Floats) -> Floats:
        table = np.array(_NECK, dtype=np.float64)
        z = p[..., 2]
        middle, width, deep = (curve(z, table[:, 0], table[:, k]) for k in range(1, 4))
        q = np.stack((p[..., 0] / width, (p[..., 1] - middle) / deep), axis=-1)
        inside = np.minimum(width, deep) * (np.linalg.norm(q, axis=-1) - 1.0)
        return np.maximum(inside, z - 0.09)

    def __call__(self, p: Floats) -> Floats:
        """About how far each point (the last axis is x, y, z) is out of the skin."""
        x, z = self.eyes[:2]
        side = np.abs(p[..., 0])
        front = np.clip(-p[..., 1] / 0.03, 0.0, 1.0)
        out = self._head(p)
        # The eyes lie in shallow hollows, for the brow and the cheeks to catch the light.
        hollow = np.exp(-(((side - x) / (1.35 * self.eyes[2])) ** 2) - ((p[..., 2] - z) / (1.15 * self.eyes[3])) ** 2)
        out = out + 0.0030 * hollow * front
        cheek = np.exp(-(((side - 0.044) / 0.018) ** 2) - ((p[..., 2] - 0.048) / 0.015) ** 2)
        out = out - (0.0010 + 0.0015 * self.cheeks) * cheek * front
        out = _melted(out, self._neck(p), 0.016)
        # A drawn nose is a point and hardly a bridge; the lips barely stand out.
        tip = 0.0090 * self.nose
        nose = _melted(_rod(p, (0.0, -0.0835, 0.0800), (0.0, -0.0850 - 0.5 * tip, 0.0590), (0.0022, 0.0030)),
                       _ball(p, (0.0, -0.0845 - 0.55 * tip, 0.0535), (0.0048, 0.0060, 0.0044)), 0.006)
        out = _melted(out, nose, 0.009)
        lips = np.minimum(_ball(p, (0.0, -0.0818, 0.0318), (0.0105, 0.0034, 0.0026)),
                          _ball(p, (0.0, -0.0808, 0.0252), (0.0080, 0.0036, 0.0030)))
        return _melted(out, lips, 0.006)

    def settled(self, p: Floats, steps: int = 6) -> Floats:
        """Each point moved straight in or out onto the skin."""
        step = 2e-5
        for _ in range(steps):
            out = self(p)
            way = np.stack([self(p + step * axis) - out for axis in np.eye(3)], axis=-1) / step
            p = p - out[..., None] * way / np.maximum((way * way).sum(axis=-1, keepdims=True), 0.25)
        return p

    def met(self, start: Floats, way: Floats, far: float, samples: int = 72) -> Floats:
        """
        Where rays from ``start`` (outside), going ``way`` (unit vectors), first meet the skin within ``far``; the nearest
        point to it on the ray for those that miss.
        """
        reach = np.linspace(0.0, far, samples)
        along = start[:, None, :] + reach[None, :, None] * way[:, None, :]
        out = self(along)
        inside = out <= 0.0
        hit = inside.any(axis=1)
        first = np.where(hit, np.argmax(inside, axis=1), np.argmin(out, axis=1))
        high = reach[first]
        low = np.where(hit, reach[np.maximum(first - 1, 0)], high)
        for _ in range(26):
            middle = 0.5 * (low + high)
            within = self(start + middle[:, None] * way) <= 0.0
            high, low = np.where(within, middle, high), np.where(within, low, middle)
        return np.asarray(start + (0.5 * (low + high))[:, None] * way, dtype=np.float64)
