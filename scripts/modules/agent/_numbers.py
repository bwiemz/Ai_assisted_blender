# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
Checks of number arguments the toolkit's modules share. An int may be far past what a float or a
count can hold (JSON carries ``10**400`` exactly): these refuse it with an error naming the
argument, where ``math.isfinite`` and ``float`` would raise ``OverflowError``.
"""

from __future__ import annotations

__all__ = ("MOST_INT", "as_float", "finite", "number", "real", "seeded", "shown", "whole")

import math
import numbers
import random
from typing import SupportsFloat, SupportsIndex, TypeGuard

import numpy as np

#: The largest whole number Blender's C code takes (a 32-bit int): ``whole``'s bound when given none.
MOST_INT = 2**31 - 1
_LOG10_2 = 0.30102999566398120


def finite(value: SupportsFloat | SupportsIndex) -> bool:
    """
    Whether ``value`` is a finite number: False for inf and nan, and for an int too large to be a
    float (``10**400``), on which ``math.isfinite`` raises ``OverflowError``.
    """
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def as_float(value: SupportsFloat | SupportsIndex) -> float:
    """
    ``float(value)``, except that an int too large to be a float becomes inf of its sign, where
    ``float`` raises ``OverflowError``: a finiteness check after the conversion then refuses it.
    """
    try:
        return float(value)
    except OverflowError:
        return -math.inf if isinstance(value, numbers.Real) and value < 0 else math.inf


def real(value: object) -> TypeGuard[numbers.Real]:
    """A real number, Python's or numpy's (an array's items are numpy's), but not True or False."""
    kind = type(value)
    if kind is float or kind is int:  # nearly every one: without asking the abstract class
        return True
    return isinstance(value, numbers.Real) and not isinstance(value, (bool, np.bool_))


def _digits(value: int) -> int:
    """The decimal digits of ``value``, counted without printing it."""
    n = abs(value)
    digits = int(n.bit_length() * _LOG10_2) + 1
    if n >= 10**digits:
        digits += 1
    elif digits > 1 and n < 10 ** (digits - 1):
        digits -= 1
    return digits


def shown(value: object) -> str:
    """
    ``value`` as an error message shows it: its repr, except an int too large to be a float, by its
    length (Python refuses to print an int of over 4300 digits, and 400 read no better).
    """
    if isinstance(value, numbers.Integral) and not isinstance(value, (bool, np.bool_)) and not finite(value):
        return f"an int of {_digits(int(value))} digits"
    return repr(value)


def number(value: object, arg: str, *, low: float | None = None, high: float | None = None,
           above: bool = False) -> float:
    """A finite number in [low, high] (over ``low`` with ``above``), else an error naming ``arg``."""
    if not real(value):
        raise TypeError(f"{arg} must be a number, not {shown(value)}")
    if not finite(value):
        raise ValueError(f"{arg} must be finite, not {shown(value)}")
    result = float(value)
    if low is not None and (result < low or (above and result == low)):
        raise ValueError(f"{arg} must be {'over' if above else 'at least'} {low:g}, not {shown(value)}")
    if high is not None and result > high:
        raise ValueError(f"{arg} must be at most {high:g}, not {shown(value)}")
    return result


def whole(value: object, arg: str, *, low: int, high: int | None = None) -> int:
    """
    A whole number (Python's or numpy's) from ``low`` to ``high`` (``MOST_INT`` when not given), as
    an int, else an error naming ``arg``.
    """
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Integral):
        raise TypeError(f"{arg} must be a whole number, not {shown(value)}")
    result = int(value)
    most = MOST_INT if high is None else high
    if result < low:
        raise ValueError(f"{arg} must be at least {low}, not {shown(result)}")
    if result > most:
        raise ValueError(f"{arg} must be at most {most}, not {shown(result)}")
    return result


def seeded(value: object, arg: str = "seed") -> random.Random:
    """
    A ``random.Random`` for a seed, a whole number from -2**63 to 2**63 - 1, else an error naming
    ``arg``. A negative seed is taken modulo 2**64 (one of 0 or more as it is): ``random.Random``
    seeds an int by its absolute value, which would give a seed and its negative the same numbers.
    """
    return random.Random(whole(value, arg, low=-(2**63), high=2**63 - 1) % 2**64)
