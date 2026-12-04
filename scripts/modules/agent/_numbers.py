# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""Checks of number arguments the toolkit's modules share."""

from __future__ import annotations

__all__ = ("finite",)

import math
from typing import SupportsFloat, SupportsIndex


def finite(value: SupportsFloat | SupportsIndex) -> bool:
    """
    Whether ``value`` is a finite number: False for inf and nan, and for an int too large to be a
    float (``10**400``), on which ``math.isfinite`` raises ``OverflowError``.
    """
    try:
        return math.isfinite(value)
    except OverflowError:
        return False
