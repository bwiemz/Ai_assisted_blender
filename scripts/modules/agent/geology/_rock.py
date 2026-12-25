# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportPrivateUsage=false
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Rock as a volume: a rough form, the beds and joints it is made of, and what the weather makes of them. The hard beds stand
out and the soft ones wear back, all over a formation at the same heights, as they were laid down.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, final

import numpy as np
import numpy.typing as npt

from ..landscape.caves import _spline_weights

__all__ = ("F32", "Beds", "Field", "Floats", "Ints", "Rock", "Skin", "lay_beds")

F32 = npt.NDArray[np.float32]
#: Numbers over a grid, of any precision.
Field = npt.NDArray[np.floating[Any]]
Floats = npt.NDArray[np.float64]
Ints = npt.NDArray[np.int32]
#: How far a place is outside a form, from its x, y and z about the form's middle, each to broadcast.
Distance = Callable[[F32, F32, F32], Field]

_MOST_VOXELS = 24_000_000


@dataclass
class Beds:
    """
    Layers of rock.

    :ivar edges: The height each begins at, the lowest first, and where the last ends.
    :ivar hard: How hard each is, 0 to 1.
    :ivar tone: Where on the stone's row of colours each is, 0 to 1.
    :ivar up: The way they were laid down, a unit vector: leaning in beds that dip.
    """

    edges: Floats
    hard: Floats
    tone: Floats
    up: Floats

    def table(self, values: Floats, step: float, soft: float) -> tuple[float, F32]:
        """``values`` of the beds at even steps of height, from the first returned on, running into each other over
        ``soft`` metres."""
        low, high = float(self.edges[0]), float(self.edges[-1])
        at = np.arange(low, high + step, step)
        found = values[np.clip(np.searchsorted(self.edges, at, side="right") - 1, 0, len(values) - 1)]
        wide = max(1, round(soft / step))
        shape = np.hanning(2 * wide + 1)
        found = np.convolve(np.pad(found, wide, mode="edge"), shape / shape.sum(), mode="valid")
        return low, found.astype(np.float32)


def lay_beds(rng: np.random.Generator, low: float, high: float, thick: float, *, even: float = 0.0, dip: float = 0.0,
             heading: float = 0.0) -> Beds:
    """Beds about ``thick`` metres thick from ``low`` to ``high``: ``even`` 1 for all alike, leaning by ``dip`` degrees."""
    count = max(2, math.ceil(2.5 * (high - low) / thick))
    size = thick * np.exp(rng.normal(0.0, 0.55 * (1.0 - even), count))
    edges = low + np.concatenate(([0.0], np.cumsum(size)))
    last = int(np.searchsorted(edges, high)) + 1
    edges = edges[:last + 1]
    count = len(edges) - 1
    # Hard and soft in turn, but not strictly.
    hard = np.clip(0.5 + 0.32 * np.where(np.arange(count) % 2 == 0, 1.0, -1.0) + rng.normal(0.0, 0.2, count), 0.0, 1.0)
    lean, way = math.radians(dip), math.radians(heading)
    up = np.array((math.sin(lean) * math.cos(way), math.sin(lean) * math.sin(way), math.cos(lean)))
    return Beds(edges, hard, rng.random(count), up)


@dataclass
class Skin:
    """
    A formation's surface.

    :ivar positions: Its vertices, metres.
    :ivar quads: Four vertices to a face, counter-clockwise from outside.
    :ivar tone: Which bed each vertex is in, as the beds' ``tone``; 0.5 without beds.
    :ivar hollow: How far each is in a crack (up to 1) or out on an edge (down to -1).
    """

    positions: Floats
    quads: Ints
    tone: Floats
    hollow: Floats


@final
class Rock:
    """A grid of distances to a rock's face, metres, below 0 in the rock: x, y, z order."""

    def __init__(self, low: Sequence[float], high: Sequence[float], voxel: float, rng: np.random.Generator) -> None:
        self.low = np.array(low, dtype=np.float64)
        span = np.array(high, dtype=np.float64) - self.low
        self.voxel = max(voxel, (float(np.prod(span)) / _MOST_VOXELS) ** (1.0 / 3.0))
        self.rng = rng
        shape = tuple(int(n) for n in np.ceil(span / self.voxel) + 1)
        self.body: F32 = np.full(shape, np.float32(np.linalg.norm(span)))
        self.beds: Beds | None = None
        self._fold: F32 | None = None
        self._calm: F32 = np.ones((1, 1, 1), dtype=np.float32)

    def calm_below(self, height: float) -> None:
        """From now on wear the rock less and less from ``height`` down to the ground, where its foot is to run out evenly."""
        self._calm = np.clip(self.axes()[2] / np.float32(height), 0.0, 1.0)

    def axes(self) -> tuple[F32, F32, F32]:
        """The grid's x, y and z, to broadcast."""
        x, y, z = ((self.low[k] + np.arange(self.body.shape[k]) * self.voxel).astype(np.float32) for k in range(3))
        return x[:, None, None], y[None, :, None], z[None, None, :]

    def join(self, distance: Field, blend: float = 0.0) -> None:
        """Add a form given over the whole grid, running into what is there within ``blend`` metres."""
        self.body = _smooth_min(self.body, distance, blend)

    def carve(self, distance: Field, blend: float = 0.0) -> None:
        """Take a form away."""
        self.body = -_smooth_min(-self.body, distance, blend)

    def put(self, middle: Sequence[float], reach: float, distance: Distance, blend: float = 0.0) -> None:
        """Add a form that lies within ``reach`` metres of its middle."""
        at = np.array(middle, dtype=np.float64)
        shape = np.array(self.body.shape)
        first = np.maximum(np.floor((at - reach - self.low) / self.voxel), 0).astype(np.int64)
        last = np.minimum(np.ceil((at + reach - self.low) / self.voxel) + 1, shape).astype(np.int64)
        if (last <= first).any():
            return
        block = tuple(slice(a, b) for a, b in zip(first.tolist(), last.tolist(), strict=True))
        x, y, z = ((self.low[k] + np.arange(first[k], last[k]) * self.voxel - at[k]).astype(np.float32) for k in range(3))
        self.body[block] = _smooth_min(self.body[block], distance(x[:, None, None], y[None, :, None], z[None, None, :]),
                                       blend)

    def noise(self, size: Sequence[float] | float) -> F32:
        """Smooth noise over the grid, about -1 to 1, its lumps ``size`` metres along each axis. An axis of size 0 is left
        out: the noise is the same all along it."""
        sizes = (size,) * 3 if isinstance(size, (int, float)) else tuple(size)
        weights: list[F32] = []
        for axis, wide in enumerate(sizes):
            if wide <= 0.0:
                weights.append(np.ones((1, 1), dtype=np.float32))
                continue
            at = np.arange(self.body.shape[axis]) * self.voxel / wide
            weights.append(_spline_weights(math.ceil(float(at[-1])) + 3, at + 1.0).astype(np.float32))
        spread = 1.6 if all(wide > 0.0 for wide in sizes) else 1.25
        knots = self.rng.normal(0.0, spread, [w.shape[1] for w in weights]).astype(np.float32)
        lumps = np.tensordot(weights[0], knots, (1, 0))
        lumps = np.tensordot(lumps, weights[1], (1, 1))
        return np.tensordot(lumps, weights[2], (1, 1)).astype(np.float32)

    def swell(self, amount: Field | float) -> None:
        """Move the face out by so many metres, in where it is under 0."""
        self.body -= np.asarray(amount, dtype=np.float32) * self._calm

    def height(self) -> F32:
        """How high each place is in the beds, gently folded."""
        assert self.beds is not None
        x, y, z = self.axes()
        up = self.beds.up.astype(np.float32)
        if self._fold is None:
            wide = 0.4 * float(max(self.body.shape[:2])) * self.voxel
            self._fold = self.noise((wide, wide, 0.0)) * np.float32(0.012 * wide)
        return x * up[0] + y * up[1] + z * up[2] + self._fold

    def wear_beds(self, beds: Beds, depth: float) -> None:
        """Lay the rock in beds, and wear the soft ones back, up to ``depth`` metres."""
        self.beds = beds
        step = 0.25 * self.voxel
        low, worn = beds.table(1.0 - beds.hard, step, 0.8 * self.voxel)
        index = np.clip(((self.height() - np.float32(low)) / np.float32(step)).astype(np.int32), 0, len(worn) - 1)
        self.body += worn[index] * (np.float32(depth) * self._calm)

    def crack(self, heading: float, spacing: float, depth: float, width: float) -> None:
        """Upright joints across the rock, about ``spacing`` metres apart: the face goes in along them."""
        x, y, _ = self.axes()
        way = math.radians(heading)
        wide = 2.5 * spacing
        along = x * np.float32(math.cos(way)) + y * np.float32(math.sin(way)) + self.noise((wide, wide, 3.0 * wide)) * np.float32(0.35 * spacing)
        low, high = float(along.min()), float(along.max())
        count = max(1, math.ceil((high - low) / spacing)) + 2
        at = low + spacing * (np.arange(count) - 0.5 + self.rng.uniform(-0.3, 0.3, count))
        deep = self.rng.uniform(0.25, 1.0, count)
        right = np.clip(np.searchsorted(at, along.ravel()), 1, count - 1).reshape(along.shape)
        for side in (right - 1, right):
            off = (along - at[side].astype(np.float32)) / np.float32(width)
            self.body += np.exp(-off * off) * deep[side].astype(np.float32) * (np.float32(depth) * self._calm)

    def break_up(self, size: Sequence[float], depth: float, share: Field | None = None) -> None:
        """
        Break the face into blocks about ``size`` metres along each axis, some gone back by up to ``depth``: flat faces and
        corners, as rock has and noise does not.

        :param share: How much of it, 0 to 1, for each place of the grid.
        """
        wide = np.array(size, dtype=np.float64)
        close = np.argwhere(np.abs(self.body) < 1.5 * depth + 2.0 * self.voxel)
        if len(close) == 0:
            return
        at = close * self.voxel / wide
        cell = np.floor(at).astype(np.int64)
        count = cell.max(axis=0) + 3
        seeds = self.rng.uniform(0.08, 0.92, (*count.tolist(), 3)).astype(np.float32)
        back = np.clip(self.rng.normal(0.35, 0.38, count.tolist()), 0.0, 1.0).astype(np.float32)
        best = np.full(len(at), np.inf, dtype=np.float32)
        found = np.zeros(len(at), dtype=np.float32)
        inside = (at - cell).astype(np.float32)
        for corner in range(27):
            step = np.array((corner // 9 - 1, corner // 3 % 3 - 1, corner % 3 - 1))
            i, j, k = (cell + step + 1).T
            off = ((seeds[i, j, k] + step.astype(np.float32) - inside) * wide.astype(np.float32)) / np.float32(wide.max())
            far = (off * off).sum(axis=1)
            nearer = far < best
            best[nearer], found[nearer] = far[nearer], back[i, j, k][nearer]
        where = tuple(close.T)
        self.body[where] += found * np.float32(depth) * np.broadcast_to(
            self._calm if share is None else share * self._calm, self.body.shape)[where]

    def round_off(self, reach: float) -> None:
        """Wear away edges and fill corners, ``reach`` metres wide."""
        cells = round(reach / self.voxel)
        if cells >= 1:
            limit = np.float32(3.0 * reach + 2.0 * self.voxel)
            body = np.clip(self.body, -limit, limit)
            for _ in range(2):
                body = _blurred(body, cells)
            self.body = np.where(np.abs(self.body) < limit, body, self.body).astype(np.float32)

    def reach_down(self, to: float) -> None:
        """Let the rock go on straight down from the grid's bottom to a height, and so the grid; at most as far as it is high."""
        more = min(math.ceil((self.low[2] - to) / self.voxel) + 2, self.body.shape[2])
        if more > 2:
            self.body = np.pad(self.body, ((0, 0), (0, 0), (more, 0)), mode="edge")
            self.low[2] -= more * self.voxel

    def skin(self, ground: F32 | float) -> Skin:
        """
        The rock's surface, closed underneath at ``ground``: a height, or one for each column of the grid. Pieces that
        would hang in the air are left out.
        """
        import openvdb  # pyright: ignore[reportMissingImports]  # Blender's own

        z = self.axes()[2]
        under = np.asarray(ground, dtype=np.float32)
        solid = np.maximum(self.body, (under[:, :, None] if under.ndim == 2 else under) - z)
        edge = np.float32(0.5 * self.voxel)  # nothing runs out of the grid
        for axis in range(3):
            for end in (0, -1):
                side: list[Any] = [slice(None)] * 3
                side[axis] = end
                solid[tuple(side)] = np.maximum(solid[tuple(side)], edge)
        grid = openvdb.FloatGrid(1e6)
        grid.copyFromArray(np.ascontiguousarray(solid, dtype=np.float32))
        points, quads = grid.convertToQuads(0.0)
        at = np.asarray(points, dtype=np.float64)
        quads = np.asarray(quads, dtype=np.int32)
        if len(quads) == 0:
            raise ValueError("nothing is left of the rock")
        low = under if under.ndim == 0 else self._at(np.broadcast_to(under[:, :, None], (*under.shape, 2)), at * (1.0, 1.0, 0.0))
        quads = _grounded(quads, self.low[2] + at[:, 2] * self.voxel < np.asarray(low) + 1.5 * self.voxel, len(at))
        used, compact = np.unique(quads, return_inverse=True)
        quads, at = compact.reshape(-1, 4).astype(np.int32), at[used]
        positions = self.low + at * self.voxel
        a, b, c = (positions[quads[:, k]] for k in range(3))
        if float((np.cross(b - a, c - a) * (a - positions.mean(axis=0))).sum()) < 0.0:
            quads = quads[:, ::-1]
        reach = max(2, round(0.35 / self.voxel))
        near = np.clip(solid, np.float32(-4 * self.voxel * reach), np.float32(4 * self.voxel * reach))
        hollow = -self._at(_blurred(near, reach), at) / (0.5 * reach * self.voxel)
        tone = np.full(len(at), 0.5)
        if self.beds is not None:
            start, tones = self.beds.table(self.beds.tone, 0.25 * self.voxel, 1.2 * self.voxel)
            assert self._fold is not None
            fold = self._at(np.broadcast_to(self._fold, (*self._fold.shape[:2], 2)), at * (1.0, 1.0, 0.0))
            index = np.clip((positions @ self.beds.up + fold - start) / (0.25 * self.voxel), 0, len(tones) - 1)
            tone = tones[index.astype(np.int64)].astype(np.float64)
        return Skin(positions, np.ascontiguousarray(quads), tone, np.clip(hollow, -1.0, 1.0))

    def _at(self, values: npt.NDArray[Any], at: Floats) -> Floats:
        """The grid's values at fractional indices."""
        shape = np.array(values.shape)
        at = np.clip(at, 0.0, shape - 1.001)
        base = np.floor(at).astype(np.int64)
        part = at - base
        total = np.zeros(len(at))
        for corner in range(8):
            step = np.array(((corner >> 2) & 1, (corner >> 1) & 1, corner & 1))
            place = base + step
            total += np.prod(np.where(step == 1, part, 1.0 - part), axis=1) * values[place[:, 0], place[:, 1], place[:, 2]]
        return total


def _smooth_min(a: Field, b: Field, blend: float) -> F32:
    if blend <= 0.0:
        return np.minimum(a, b).astype(np.float32)
    near = np.maximum(np.float32(blend) - np.abs(a - b), 0.0) / np.float32(blend)
    return (np.minimum(a, b) - near * near * np.float32(0.25 * blend)).astype(np.float32)


def _blurred(values: Field, cells: int) -> F32:
    """The mean of a grid's values within ``cells`` along each axis."""
    out = values
    for axis in range(3):
        width = [(0, 0)] * 3
        width[axis] = (cells + 1, cells)
        total = np.cumsum(np.pad(out, width, mode="edge"), axis=axis, dtype=np.float32 if out.shape[axis] < 256 else np.float64)
        ahead: list[Any] = [slice(None)] * 3
        behind: list[Any] = [slice(None)] * 3
        ahead[axis], behind[axis] = slice(2 * cells + 1, None), slice(None, -(2 * cells + 1))
        out = ((total[tuple(ahead)] - total[tuple(behind)]) / np.float32(2 * cells + 1)).astype(np.float32)
    return out


def _grounded(quads: Ints, low: npt.NDArray[np.bool_], count: int) -> Ints:
    """The quads of the surfaces that reach down to the ground, which ``low`` vertices are at."""
    label = np.arange(count, dtype=np.int64)
    edges = np.concatenate((quads[:, [0, 1]], quads[:, [1, 2]], quads[:, [2, 3]]))
    while True:  # each vertex takes the lowest label beside it, then that label's own
        least = np.minimum(label[edges[:, 0]], label[edges[:, 1]])
        before = label.copy()
        np.minimum.at(label, edges[:, 0], least)
        np.minimum.at(label, edges[:, 1], least)
        for _ in range(4):
            label = label[label]
        if np.array_equal(label, before):
            break
    stands = np.zeros(count, dtype=np.bool_)
    stands[label[low]] = True
    return quads[stands[label[quads[:, 0]]]]
