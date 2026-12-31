# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
Turns (quaternions) and paths over many frames at once: arrays with a row for each frame.

A turn is ``(w, x, y, z)`` along the last axis. A person looks along -Y, their left is +X and up is +Z.
"""

from __future__ import annotations

__all__ = (
    "BACK",
    "FORWARD",
    "LEFT",
    "UP",
    "about",
    "aim",
    "between",
    "blend",
    "cross",
    "ease",
    "from_matrix",
    "leaned",
    "posture",
    "rolled",
    "rotate",
    "smooth",
    "smooth_below",
    "span",
    "then",
    "undone",
    "unit",
    "unwrapped",
    "yawed",
)

import math

import numpy as np
import numpy.typing as npt

Floats = npt.NDArray[np.float64]

LEFT: Floats = np.array((1.0, 0.0, 0.0))
FORWARD: Floats = np.array((0.0, -1.0, 0.0))
BACK: Floats = np.array((0.0, 1.0, 0.0))
UP: Floats = np.array((0.0, 0.0, 1.0))


def then(second: Floats, first: Floats) -> Floats:
    """``first``, then ``second``: their product."""
    w, x, y, z = (second[..., k] for k in range(4))
    a, b, c, d = (first[..., k] for k in range(4))
    return np.stack((w * a - x * b - y * c - z * d, w * b + x * a + y * d - z * c,
                     w * c - x * d + y * a + z * b, w * d + x * c - y * b + z * a), axis=-1)


def undone(turn: Floats) -> Floats:
    """The turn undone."""
    return turn * np.array((1.0, -1.0, -1.0, -1.0))


def rotate(turn: Floats, vector: Floats) -> Floats:
    """Vectors turned."""
    axis, w = turn[..., 1:], turn[..., :1]
    twice = 2.0 * cross(axis, vector)
    return vector + w * twice + cross(axis, twice)


def cross(a: Floats, b: Floats) -> Floats:
    """The vectors square to both."""
    ax, ay, az = a[..., 0], a[..., 1], a[..., 2]
    bx, by, bz = b[..., 0], b[..., 1], b[..., 2]
    return np.stack((ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx), axis=-1)


def unit(vector: Floats, instead: Floats | None = None) -> Floats:
    """Vectors made one long; those without a length are ``instead`` (or stay nothing)."""
    length = np.linalg.norm(vector, axis=-1, keepdims=True)
    out = vector / np.maximum(length, 1e-12)
    return out if instead is None else np.where(length > 1e-9, out, instead)


def about(axis: Floats, degrees: Floats | float) -> Floats:
    """Turns about an axis (one long)."""
    half = np.radians(np.asarray(degrees, dtype=np.float64)) / 2.0
    sine = np.sin(half)[..., None]
    return np.concatenate((np.cos(half)[..., None], sine * axis), axis=-1)


def yawed(degrees: Floats | float) -> Floats:
    """About up: positive turns to the left."""
    return about(UP, degrees)


def leaned(degrees: Floats | float) -> Floats:
    """About the left: positive bows forward."""
    return about(LEFT, degrees)


def rolled(degrees: Floats | float) -> Floats:
    """About forward: positive tips over to the right."""
    return about(FORWARD, degrees)


def posture(yaws: Floats | float, leans: Floats | float, rolls: Floats | float) -> Floats:
    """A body's turn: tipped to the side, then bowed, then turned."""
    return then(yawed(yaws), then(leaned(leans), rolled(rolls)))


def between(a: Floats, b: Floats) -> Floats:
    """The shortest turns of unit vectors ``a`` onto ``b``."""
    dot = np.sum(a * b, axis=-1, keepdims=True)
    out = np.concatenate((1.0 + dot, cross(np.broadcast_to(a, np.broadcast_shapes(a.shape, b.shape)),
                                           np.broadcast_to(b, np.broadcast_shapes(a.shape, b.shape)))), axis=-1)
    opposite = np.abs(a[..., 0:1]) < 0.9
    other = np.where(opposite, cross(a, np.broadcast_to(LEFT, a.shape)), cross(a, np.broadcast_to(UP, a.shape)))
    around = np.concatenate((np.zeros_like(other[..., :1]), unit(other)), axis=-1)
    return unit(np.where(dot > -1.0 + 1e-9, out, around))


def from_matrix(matrix: Floats) -> Floats:
    """The turns of rotation matrices (... x 3 x 3)."""
    m = matrix
    trace = m[..., 0, 0] + m[..., 1, 1] + m[..., 2, 2]
    # Of the four ways to read a turn off a matrix, for each the one with the largest divisor.
    squares = np.stack((1.0 + trace, 1.0 + 2.0 * m[..., 0, 0] - trace, 1.0 + 2.0 * m[..., 1, 1] - trace,
                        1.0 + 2.0 * m[..., 2, 2] - trace), axis=-1)
    a, b, c = m[..., 2, 1] - m[..., 1, 2], m[..., 0, 2] - m[..., 2, 0], m[..., 1, 0] - m[..., 0, 1]
    d, e, f = m[..., 1, 0] + m[..., 0, 1], m[..., 0, 2] + m[..., 2, 0], m[..., 2, 1] + m[..., 1, 2]
    rows = np.stack((np.stack((squares[..., 0], a, b, c), axis=-1), np.stack((a, squares[..., 1], d, e), axis=-1),
                     np.stack((b, d, squares[..., 2], f), axis=-1), np.stack((c, e, f, squares[..., 3]), axis=-1)), axis=-2)
    best = squares.argmax(axis=-1)
    return unit(np.take_along_axis(rows, best[..., None, None], axis=-2)[..., 0, :])


def aim(along: Floats, across: Floats, to_along: Floats, to_across: Floats) -> Floats:
    """The turns that bring the direction ``along`` onto ``to_along`` and ``across`` as near as can be to
    ``to_across``."""
    def frame(a: Floats, b: Floats) -> Floats:
        a, b = np.broadcast_arrays(a, b)
        first = unit(a)
        third = unit(cross(first, b))
        return np.stack((first, cross(third, first), third), axis=-1)

    return from_matrix(frame(to_along, to_across) @ np.swapaxes(frame(along, across), -1, -2))


def blend(a: Floats, b: Floats, share: Floats | float) -> Floats:
    """From the turns ``a`` (0) to ``b`` (1), the short way round."""
    a, b = np.broadcast_arrays(a, b)
    weight = np.broadcast_to(np.asarray(share, dtype=np.float64), a.shape[:-1])[..., None]
    dot = np.sum(a * b, axis=-1, keepdims=True)
    b = np.where(dot < 0.0, -b, b)
    angle = np.arccos(np.clip(np.abs(dot), 0.0, 1.0))
    sine = np.sin(angle)
    near = sine < 1e-4
    safe = np.where(near, 1.0, sine)
    left = np.where(near, 1.0 - weight, np.sin((1.0 - weight) * angle) / safe)
    right = np.where(near, weight, np.sin(weight * angle) / safe)
    return unit(left * a + right * b)


def ease(x: npt.ArrayLike) -> Floats:
    """0 to 1, starting and stopping gently."""
    x = np.clip(np.asarray(x, dtype=np.float64), 0.0, 1.0)
    return x * x * x * (x * (6.0 * x - 15.0) + 10.0)


def span(times: Floats, start: float, end: float, into: float, out: float) -> Floats:
    """How much something counts that lasts from ``start`` to ``end``: up over ``into`` seconds, and gone again
    over ``out`` seconds before the end."""
    return ease((times - start) / max(into, 1e-6)) * ease((end - times) / max(out, 1e-6))


def unwrapped(degrees: Floats) -> Floats:
    """Angles without jumps of a full turn."""
    return np.degrees(np.unwrap(np.radians(degrees)))


def smooth(values: Floats, frames: float) -> Floats:
    """Values over time (the first axis), averaged over about ``frames`` to either side; the ends keep theirs."""
    reach = math.ceil(3.0 * frames)
    if reach < 1 or len(values) < 2:
        return values.copy()
    weight = np.exp(-0.5 * (np.arange(-reach, reach + 1) / frames) ** 2)
    weight /= weight.sum()
    flat = values.reshape(len(values), -1)
    padded = np.concatenate((np.repeat(flat[:1], reach, axis=0), flat, np.repeat(flat[-1:], reach, axis=0)))
    out = np.stack([np.convolve(padded[:, k], weight, mode="valid") for k in range(flat.shape[1])], axis=1)
    return np.asarray(out.reshape(values.shape), dtype=np.float64)


def smooth_below(values: Floats, frames: int) -> Floats:
    """A soft line that stays under ``values``."""
    if frames < 1 or len(values) < 3:
        return values.copy()
    padded = np.concatenate((np.full(2 * frames, values[0]), values, np.full(2 * frames, values[-1])))
    least = np.lib.stride_tricks.sliding_window_view(padded, 2 * frames + 1).min(axis=1)
    weight = np.hanning(2 * frames + 3)[1:-1]
    return np.convolve(least, weight / weight.sum(), mode="valid")
