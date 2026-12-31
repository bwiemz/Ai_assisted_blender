# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
When each sound of a recording is heard, for a person's own voice whose words are known: the speaker says the same
words, and the two are laid over each other so that they fit best (dynamic time warping on their spectra).
"""

from __future__ import annotations

__all__ = ("fitted",)

import math

import numpy as np
import numpy.typing as npt

Floats = npt.NDArray[np.float64]

_HOP = 0.0125  # seconds from one look at the sound to the next
_BANDS = 32
_ALIKE = 0.35  # how far, of the whole, the two may run apart
_QUIET = 0.03  # quieter than this, of the loudest, is a pause
_PAUSE = 0.14  # seconds


def _spectra(samples: Floats, rate: int) -> tuple[Floats, Floats]:
    """What a sound is like at each moment, whoever makes it, and how loud it is."""
    hop, wide = round(_HOP * rate), round(0.025 * rate)
    count = max(1, 1 + (len(samples) - wide) // hop)
    padded = np.concatenate((samples, np.zeros(wide)))
    frames = padded[np.arange(count)[:, None] * hop + np.arange(wide)] * np.hanning(wide)
    size = 1 << math.ceil(math.log2(wide))
    power = np.abs(np.fft.rfft(frames, size)) ** 2
    # Bands as wide as the ear hears them, up to 7600 Hz.
    ear = np.linspace(2595.0 * math.log10(1.0 + 80.0 / 700.0), 2595.0 * math.log10(1.0 + 7600.0 / 700.0), _BANDS + 2)
    edges = 700.0 * (10.0 ** (ear / 2595.0) - 1.0)
    hertz = np.fft.rfftfreq(size, 1.0 / rate)
    rise = (hertz[None] - edges[:-2, None]) / (edges[1:-1] - edges[:-2])[:, None]
    fall = (edges[2:, None] - hertz[None]) / (edges[2:] - edges[1:-1])[:, None]
    bands = np.log(power @ np.clip(np.minimum(rise, fall), 0.0, None).T + 1e-7)
    loud = np.sqrt(np.mean(frames ** 2, axis=1))
    # The slow shape of the spectrum tells the sounds apart, and its fine one the speakers.
    order = np.arange(1, 14)[:, None]
    shape = bands @ np.cos(np.pi / _BANDS * order * (np.arange(_BANDS) + 0.5)).T
    shape = (shape - shape.mean(axis=0)) / (shape.std(axis=0) + 1e-6)
    level = np.log(loud + 1e-4)
    level = (level - level.mean()) / (level.std() + 1e-6)
    change = np.gradient(shape, axis=0) if len(shape) > 1 else np.zeros_like(shape)
    return np.concatenate((shape, 1.5 * level[:, None], change), axis=1), loud


def _path(a: Floats, b: Floats) -> npt.NDArray[np.int64]:
    """For each row of ``a`` the row of ``b`` it goes with, in order."""
    n, m = len(a), len(b)
    slope = m / n
    band = max(12, int(_ALIKE * max(n, m)))
    width = 2 * band + 1
    centre = np.rint(np.arange(n) * slope).astype(np.int64)
    cost = np.full((n, width), np.inf)
    came = np.zeros((n, width), dtype=np.int8)
    lengths = (a ** 2).sum(axis=1), (b ** 2).sum(axis=1)
    for k in range(n):
        columns = centre[k] - band + np.arange(width)
        inside = (columns >= 0) & (columns < m)
        at = np.clip(columns, 0, m - 1)
        apart = np.sqrt(np.maximum(lengths[0][k] + lengths[1][at] - 2.0 * (b[at] @ a[k]), 0.0))
        apart = np.where(inside, apart, np.inf)
        if k == 0:
            cost[0] = np.where(columns == 0, apart, np.where(inside, np.cumsum(np.where(inside, apart, 0.0)), np.inf))
            came[0] = 2
            continue
        shift = int(centre[k] - centre[k - 1])
        before = np.full(width + 4, np.inf)
        before[2:-2] = cost[k - 1]
        index = np.arange(width) + 2 + shift
        ups = [before[np.clip(index - step, 0, width + 3)] for step in range(3)]  # b stands still, goes on, skips one
        ups = [ups[0] + 0.35 * np.minimum(apart, 1e6), ups[1], ups[2] + 0.35 * np.minimum(apart, 1e6)]
        best = np.argmin(ups, axis=0)
        cost[k] = np.min(ups, axis=0) + apart
        came[k] = best
    out = np.zeros(n, dtype=np.int64)
    column = int(np.clip(m - 1 - (centre[-1] - band), 0, width - 1))
    if not np.isfinite(cost[-1, column]):
        column = int(np.argmin(cost[-1]))
    for k in range(n - 1, -1, -1):
        out[k] = np.clip(centre[k] - band + column, 0, m - 1)
        if k:
            column = int(np.clip(column - int(came[k, column]) + int(centre[k] - centre[k - 1]), 0, width - 1))
    return np.maximum.accumulate(out)


def _heard(loud: Floats) -> npt.NDArray[np.int64]:
    """The moments that are in no long pause."""
    quiet = np.concatenate(([False], loud < _QUIET * loud.max(), [False]))
    begins, ends = np.flatnonzero(quiet[1:] & ~quiet[:-1]), np.flatnonzero(~quiet[1:] & quiet[:-1])
    keep = np.ones(len(loud), dtype=np.bool_)
    for begin, end in zip(begins.tolist(), ends.tolist(), strict=True):
        if (end - begin) * _HOP > _PAUSE or begin == 0 or end == len(loud):
            # A moment of it stays beside each sound; none where nothing is said yet, or any more.
            keep[begin + (begin > 0):end - (end < len(loud))] = False
    return np.flatnonzero(keep)


def fitted(recorded: Floats, rate: int, said: Floats, said_rate: int, sounds: list[tuple[str, float, float]]
           ) -> list[tuple[str, float, float]]:
    """
    The sounds of a recording with their times.

    :param recorded: Its samples, and ``rate`` how many a second.
    :param said: The same words as the speaker says them, and ``sounds`` when each of its sounds is heard there.
    """
    (mine, loud), (other, theirs) = _spectra(recorded, rate), _spectra(said, said_rate)
    # A pause tells nothing of the words, and people make them where they like: without those, then.
    mine_at, other_at = _heard(loud), _heard(theirs)
    path = np.interp(_path(mine[mine_at], other[other_at]), np.arange(len(other_at)), other_at)
    path += np.linspace(0.0, 1e-6, len(path))  # never still, so that it can be asked the other way round
    times = (mine_at + 0.5) * _HOP
    marks = np.array([[start, end] for _sign, start, end in sounds])
    found = np.interp(marks / _HOP - 0.5, path, times)
    out: list[tuple[str, float, float]] = []
    quiet = loud < _QUIET * loud.max()
    for (sign, _start, _end), (start, end) in zip(sounds, found.tolist(), strict=True):
        # A pause that the speaker does not make is none of the sound's.
        silent = np.flatnonzero(quiet[int(start / _HOP):int(end / _HOP)])
        if sign.isalpha() and len(silent) * _HOP > _PAUSE:
            stop = min(start + max(float(silent[0]) * _HOP, 0.06), end)
            out += [(sign, start, stop), (" ", stop, end)]
        else:
            out.append((sign, start, max(end, start)))
    return out
