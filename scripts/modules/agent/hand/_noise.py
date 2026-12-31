# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""Smooth noise in space: what paint, land, water, clouds and wind are uneven by."""

from __future__ import annotations

__all__ = ("noise_at",)

import _agent
import numpy as np
import numpy.typing as npt

Floats = npt.NDArray[np.float64]


def noise_at(places: Floats, seed: int) -> Floats:
    """Smooth noise in space, 0 to 1: two layers, so that a stroke breaks up as dry paint does."""
    return np.frombuffer(_agent.noise_at(np.ascontiguousarray(places, dtype=np.float64), seed), dtype=np.float64)
