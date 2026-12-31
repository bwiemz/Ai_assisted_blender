# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
The way of a camera through a scene: places it passes at moments, and between them a line without a jolt, in how fast it goes as well.
"""

from __future__ import annotations

__all__ = ("Path",)

from collections.abc import Sequence
from typing import Any, final

import numpy as np
import numpy.typing as npt

Floats = npt.NDArray[np.float64]


@final
class Path:
    """``keys``: each ``{"at": seconds, "stand": [x, y, z], "toward": [x, y, z], "lens": mm}``, in their order; a lens that is left out is the one before.
    It sets out from rest and comes to rest. ``toward`` may lie near or far: only which way it is counts between the keys."""

    def __init__(self, keys: Sequence[dict[str, Any]]) -> None:
        if len(keys) < 2:
            raise ValueError("a camera's way needs two places at the least")
        #: As they were given.
        self.keys: list[dict[str, Any]] = [dict(key) for key in keys]
        self.times: Floats = np.array([float(key["at"]) for key in keys])
        if (np.diff(self.times) <= 0.0).any():
            raise ValueError("the moments of a camera's way have to come one after the other")
        stands = np.array([[float(v) for v in key["stand"]] for key in keys])
        ways = np.array([[float(v) for v in key["toward"]] for key in keys]) - stands
        away = np.linalg.norm(ways, axis=1)
        if (away < 1e-6).any():
            raise ValueError("a camera cannot look at the place it stands on")
        lenses, lens = list[float](), 28.0
        for key in keys:
            lens = float(key.get("lens") or lens)
            lenses.append(lens)
        # Distances and lenses are ratios: half way from 1 to 100 is 10.
        self.values: Floats = np.column_stack([stands, ways / away[:, None], np.log(away), np.log(lenses)])
        self.bends: Floats = _bends(self.times, self.values)

    @property
    def lasts(self) -> float:
        return float(self.times[-1])

    def at(self, moment: float) -> dict[str, Any]:
        """Where it stands, what it looks toward and through which lens at a moment, as ``look`` takes them."""
        times = self.times
        t = float(np.clip(moment, times[0], times[-1]))
        k = int(np.clip(np.searchsorted(times, t, side="right") - 1, 0, len(times) - 2))
        wide = times[k + 1] - times[k]
        b = (t - times[k]) / wide
        a = 1.0 - b
        found: Floats = a * self.values[k] + b * self.values[k + 1] + ((a ** 3 - a) * self.bends[k] + (b ** 3 - b) * self.bends[k + 1]) * wide * wide / 6.0
        way: Floats = found[3:6] / max(float(np.linalg.norm(found[3:6])), 1e-9)
        stand = found[:3]
        return {"stand": tuple(stand.tolist()), "toward": tuple((stand + float(np.exp(found[6])) * way).tolist()), "lens": float(np.exp(found[7]))}


def _bends(times: Floats, values: Floats) -> Floats:
    """The second derivatives at the keys of the cubics between them that go over into one another, at rest at both ends."""
    many = len(times)
    wide = np.diff(times)
    slopes = np.diff(values, axis=0) / wide[:, None]
    left, right = np.zeros((many, many)), np.zeros_like(values)
    left[0, 0], left[0, 1], right[0] = 2.0 * wide[0], wide[0], 6.0 * slopes[0]
    left[-1, -1], left[-1, -2], right[-1] = 2.0 * wide[-1], wide[-1], -6.0 * slopes[-1]
    for k in range(1, many - 1):
        left[k, k - 1:k + 2] = wide[k - 1], 2.0 * (wide[k - 1] + wide[k]), wide[k]
        right[k] = 6.0 * (slopes[k] - slopes[k - 1])
    return np.linalg.solve(left, right)
