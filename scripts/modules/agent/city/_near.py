# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
Segments that may touch, found through a grid of square cells: the road network's and the
blocks' crossing tests, in memory and time near linear in the segments for a city's roads. Also
``numpy``'s rolls and lengths for the few rows of an outline, where its own spend their time on
checks: a town asks for them hundreds of thousands of times.
"""

from __future__ import annotations

__all__ = ("following", "length_of", "lengths_of", "near_pairs", "preceding", "turns")

import math
from collections.abc import Iterator
from typing import Any, TypeVar

import numpy as np
import numpy.typing as npt

Floats = npt.NDArray[np.float64]
Ints = npt.NDArray[np.int64]
_Item = TypeVar("_Item", bound="np.generic[Any]")

_CHUNK = 1 << 20  # pairs handed out at a time
_COVER = 16  # cells a box covers on average, at most, once the grid has grown to fit


def following(items: npt.NDArray[_Item]) -> npt.NDArray[_Item]:
    """Each row's next one round a loop: ``np.roll(items, -1, axis=0)``."""
    return np.concatenate((items[1:], items[:1]))


def preceding(items: npt.NDArray[_Item]) -> npt.NDArray[_Item]:
    """Each row's last one round a loop: ``np.roll(items, 1, axis=0)``."""
    return np.concatenate((items[-1:], items[:-1]))


def lengths_of(vectors: Floats) -> Floats:
    """The length of each row: ``np.linalg.norm(vectors, axis=1)`` to the last bit."""
    return np.sqrt(np.add.reduce(vectors * vectors, axis=1))


def length_of(vector: Floats) -> float:
    """One vector's length: ``np.linalg.norm(vector)`` to the last bit."""
    return math.sqrt(float(vector.dot(vector)))


def turns(p: Floats, q: Floats, r: Floats) -> Floats:
    """Twice the signed area of each triangle p, q, r (rows): over 0 where r is left of p -> q."""
    return (q[:, 0] - p[:, 0]) * (r[:, 1] - p[:, 1]) - (q[:, 1] - p[:, 1]) * (r[:, 0] - p[:, 0])


def near_pairs(low: Floats, high: Floats, size: float) -> tuple[int, Iterator[tuple[Ints, Ints]]]:
    """
    Pairs of boxes (rows of ``low`` and ``high``, their (n, 2) corners) that share a cell of a
    square grid ``size`` wide, doubled until the boxes cover at most 16 cells each on average.
    Boxes that overlap or touch always share a cell; boxes that share one need not touch.

    :return: How many pairs there are (a pair sharing several cells counts once for each), and
        the pairs, as (first, second) index arrays with first < second, about a million at a time.
    """
    count = len(low)
    while True:  # counted in floats: a hair-thin grid over a wide network overflows int64
        first, last = np.floor(low / size), np.floor(high / size)
        spans = last - first + 1.0
        if float(np.prod(spans, axis=1).sum()) <= _COVER * count + 1024.0:
            break
        size *= 2.0
    corner, wide = first.astype(np.int64), spans.astype(np.int64)
    cells = wide[:, 0] * wide[:, 1]
    box = np.repeat(np.arange(count, dtype=np.int64), cells)
    place = np.arange(len(box), dtype=np.int64) - np.repeat(np.cumsum(cells) - cells, cells)
    across = np.repeat(wide[:, 0], cells)
    column = np.repeat(corner[:, 0], cells) + place % across
    row = np.repeat(corner[:, 1], cells) + place // across
    order = np.lexsort((box, row, column))  # by cell, then box
    box, column, row = box[order], column[order], row[order]
    fresh = np.ones(len(box), dtype=np.bool_)
    fresh[1:] = (column[1:] != column[:-1]) | (row[1:] != row[:-1])
    starts = np.flatnonzero(fresh)
    members = np.diff(np.append(starts, len(box)))
    later = np.repeat(starts + members, members) - np.arange(len(box)) - 1  # entries after each in its cell
    return int(later.sum()), _batches(box, later)


def _batches(box: Ints, later: Ints) -> Iterator[tuple[Ints, Ints]]:
    """Each entry paired with the entries after it in its cell, about ``_CHUNK`` pairs at a time."""
    upto = np.cumsum(later)
    start = 0
    while start < len(box):
        before = int(upto[start] - later[start])
        stop = max(start + 1, int(np.searchsorted(upto, before + _CHUNK, side="right")))
        mine = later[start:stop]
        total = int(mine.sum())
        if total:
            left = np.repeat(np.arange(start, stop, dtype=np.int64), mine)
            right = left + 1 + np.arange(total, dtype=np.int64) - np.repeat(np.cumsum(mine) - mine, mine)
            yield box[left], box[right]
        start = stop
