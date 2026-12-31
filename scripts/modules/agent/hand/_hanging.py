# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Hair and cloth in a film: a net of a few hundred knots through all that hangs, worked out for a whole film at once with ``_agent.xpbd_solve``, and every
vertex carried by the knots near it. Knots keep their distances to one another, are drawn back to the shape that was modelled, by the root strongly and at
the ends hardly, are taken along by what they hang on, blown by the wind, and kept out of the body. One net runs through all layers of a dress, trims and
lining too, so that none comes through another.

The shape as modelled is the one at rest, whatever wind it was modelled in: weight and steady wind are in it already, and only what changes moves it.
"""

from __future__ import annotations

__all__ = ("Net", "capsule", "carried", "flutter", "knots", "play")

import heapq
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import _agent
import numpy as np
import numpy.typing as npt

from ._noise import noise_at

Floats = npt.NDArray[np.float64]
Floats32 = npt.NDArray[np.float32]
Ints = npt.NDArray[np.int64]

_NEAR = 6  # knots that carry a vertex
_SUBSTEPS = 12
_SETTLES = 1.5  # seconds before a film begins
_STRAIGHT = 0.8  # how straight, as a cosine, three knots in a row lie that keep each other from kinking
_BESIDE = 1.75  # of a cell: how near one another two knots lie side by side
_SMOOTHED = 6  # times each knot goes along with those it is tied to, by half


@dataclass(eq=False)
class Net:
    """The knots of what hangs, at rest."""

    places: Floats
    #: Pairs of them that keep their distance.
    ties: Ints
    #: Pairs that only lie side by side, as locks of hair do: they go along with one another, but softly.
    beside: Ints
    #: How far each is from where it is held, in metres along the net; 0 where it is held.
    loose: Floats
    #: Which of the things it was made from each is of, by most of its vertices.
    of: Ints
    #: How far each is from where it would be if it were stiff, for each picture of the film: pictures x knots x 3.
    film: Floats32 = field(default_factory=lambda: np.zeros((0, 0, 3), dtype=np.float32))
    fps: float = 24.0

    def away(self, moment: float) -> Floats32:
        """How far each is from where it would be if it were stiff, at a moment."""
        if not len(self.film):
            return np.zeros((len(self.places), 3), dtype=np.float32)
        at = min(max(moment * self.fps, 0.0), len(self.film) - 1.0)
        first = min(int(at), len(self.film) - 1)
        share = np.float32(at - first)
        return self.film[first] if share <= 0.0 else (1.0 - share) * self.film[first] + share * self.film[min(first + 1, len(self.film) - 1)]


def knots(places: Sequence[Floats], edges: Sequence[Ints], held: Sequence[npt.NDArray[np.bool_]], size: float) -> Net:
    """A net through some meshes, given their vertices in the world, their edges and which vertices are held: a knot for each cell of ``size`` metres that
    has vertices in it."""
    of = np.concatenate([np.full(len(own), k) for k, own in enumerate(places)])
    offsets = np.concatenate([[0], np.cumsum([len(own) for own in places])])
    every, firm = np.concatenate(places), np.concatenate(held)
    cells = np.floor((every - every.min(axis=0)) / size).astype(np.int64)
    span = cells.max(axis=0) + 1
    _names, knot = np.unique(cells[:, 0] * span[1] * span[2] + cells[:, 1] * span[2] + cells[:, 2], return_inverse=True)
    many = int(knot.max()) + 1
    count = np.bincount(knot, minlength=many)
    middles = np.column_stack([np.bincount(knot, weights=every[:, k], minlength=many) for k in range(3)]) / count[:, None]
    pairs = np.concatenate([knot[own.astype(np.int64) + offset] for own, offset in zip(edges, offsets[:-1], strict=True)])
    pairs = np.sort(pairs[pairs[:, 0] != pairs[:, 1]], axis=1)
    codes = np.unique(pairs[:, 0] * many + pairs[:, 1])
    ties = np.column_stack(np.divmod(codes, many)).astype(np.int64)
    fixed = np.bincount(knot, weights=firm, minlength=many) >= 0.34 * count
    owner = np.zeros(many, dtype=np.int64)
    owner[knot] = of
    return Net(middles, ties, _beside(middles, codes, _BESIDE * size), _reach(middles, ties, fixed), owner)


def _beside(places: Floats, codes: Ints, reach: float) -> Ints:
    """The pairs of knots within reach of each other that are not tied (``codes``)."""
    many = len(places)
    squares = np.square(places).sum(axis=1)
    found: list[Ints] = []
    for start in range(0, many, 2048):
        away = squares[start:start + 2048, None] + squares - 2.0 * places[start:start + 2048] @ places.T
        a, b = np.nonzero(away < reach * reach)
        a += start
        found.append((a * many + b)[a < b])
    return np.column_stack(np.divmod(np.setdiff1d(np.concatenate(found), codes), many)).astype(np.int64)


def _reach(places: Floats, ties: Ints, fixed: npt.NDArray[np.bool_]) -> Floats:
    """How far each knot is from the nearest that is held, along the net. What hangs together with none is taken to be held at its top."""
    near: list[list[tuple[int, float]]] = [[] for _ in places]
    for (a, b), long in zip(ties.tolist(), np.linalg.norm(places[ties[:, 0]] - places[ties[:, 1]], axis=1).tolist(), strict=True):
        near[a].append((b, long))
        near[b].append((a, long))
    out = np.full(len(places), np.inf)

    def spread(starts: list[int]) -> None:
        heap = [(0.0, k) for k in starts]
        out[starts] = 0.0
        while heap:
            far, k = heapq.heappop(heap)
            if far > out[k]:
                continue
            for other, long in near[k]:
                if far + long < out[other]:
                    out[other] = far + long
                    heapq.heappush(heap, (far + long, other))

    spread(np.flatnonzero(fixed).tolist())
    while len(left := np.flatnonzero(~np.isfinite(out))):
        spread([int(left[np.argmax(places[left, 2])])])
    return out


def _rows(places: Floats, ties: Ints) -> Ints:
    """Pairs of knots with one between them, about in a row: what keeps a strand or a cloth from kinking there."""
    near: list[list[int]] = [[] for _ in places]
    for a, b in ties.tolist():
        near[a].append(b)
        near[b].append(a)
    out: list[tuple[int, int]] = []
    for k, others in enumerate(near):
        if len(others) < 2:
            continue
        ways = places[others] - places[k]
        ways /= np.maximum(np.linalg.norm(ways, axis=1), 1e-9)[:, None]
        for i, j in np.argwhere(np.triu(-(ways @ ways.T) > _STRAIGHT, 1)).tolist():
            out.append((min(others[i], others[j]), max(others[i], others[j])))
    return np.unique(np.array(out, dtype=np.int64).reshape(-1, 2), axis=0)


def _calmed(film: Floats32, ties: Ints, fixed: npt.NDArray[np.bool_]) -> Floats32:
    """A film of knots without the trembling of single ones, in place and in time."""
    many = film.shape[1]
    count = np.maximum(np.bincount(ties.ravel(), minlength=many), 1).astype(np.float32)[None, :, None]
    ends, others = np.concatenate([ties[:, 0], ties[:, 1]]), np.concatenate([ties[:, 1], ties[:, 0]])
    order = np.argsort(ends, kind="stable")
    ends, others = ends[order], others[order]
    starts = np.flatnonzero(np.diff(ends, prepend=-1))
    for _ in range(_SMOOTHED):
        around = np.zeros_like(film)
        around[:, ends[starts]] = np.add.reduceat(film[:, others], starts, axis=1)
        film = (0.5 * film + 0.5 * around / count).astype(np.float32, copy=False)
        film[:, fixed] = 0.0
    padded = np.concatenate([film[:1], film, film[-1:]])
    return (0.25 * padded[:-2] + 0.5 * padded[1:-1] + 0.25 * padded[2:]).astype(np.float32, copy=False)


def capsule(a: Floats, b: Floats, first: float, last: float, around: int = 14, rings: int = 4) -> tuple[Floats32, npt.NDArray[np.int32]]:
    """A round body from ``a`` to ``b``, as thick as ``first`` and ``last`` there: its corners, and its triangles wound outwards."""
    axis = b - a
    long = float(np.linalg.norm(axis))
    axis = axis / long if long > 1e-9 else np.array((0.0, 0.0, 1.0))
    side = np.cross(axis, (1.0, 0.0, 0.0) if abs(axis[0]) < 0.8 else (0.0, 1.0, 0.0))
    side /= np.linalg.norm(side)
    other = np.cross(axis, side)
    slants = np.concatenate([np.linspace(-0.5 * math.pi, 0.0, rings + 1), np.linspace(0.0, 0.5 * math.pi, rings + 1)])
    middles = np.where((np.arange(len(slants)) <= rings)[:, None], a, b)
    thick = np.where(np.arange(len(slants)) <= rings, first, last)
    turn = np.arange(around) / around * 2.0 * math.pi
    ring = np.cos(turn)[:, None] * side + np.sin(turn)[:, None] * other
    points = middles[:, None] + thick[:, None, None] * (np.cos(slants)[:, None, None] * ring + np.sin(slants)[:, None, None] * axis)
    index = np.arange(len(slants) * around).reshape(len(slants), around)
    here, there = index[:-1], index[1:]
    right, right_there = np.roll(here, -1, axis=1), np.roll(there, -1, axis=1)
    faces = np.concatenate([np.stack([here, right, right_there], axis=-1).reshape(-1, 3), np.stack([here, right_there, there], axis=-1).reshape(-1, 3)])
    return points.reshape(-1, 3).astype(np.float32), faces.astype(np.int32)


def carried(net: Net, places: Floats | Floats32) -> tuple[npt.NDArray[np.int32], Floats32]:
    """Which knots carry each place, and how much of it each does."""
    if len(net.places) == 1:
        return np.zeros((len(places), 1), dtype=np.int32), np.ones((len(places), 1), dtype=np.float32)
    many = min(_NEAR, len(net.places) - 1)
    which, share = np.empty((len(places), many), dtype=np.int32), np.empty((len(places), many), dtype=np.float32)
    at = net.places.astype(np.float32)
    squares = np.square(at).sum(axis=1)
    for start in range(0, len(places), 8192):
        piece = places[start:start + 8192].astype(np.float32)
        away = np.maximum(np.square(piece).sum(axis=1)[:, None] + squares - 2.0 * piece @ at.T, 0.0)
        near = np.argpartition(away, many, axis=1)[:, :many + 1]
        found = np.take_along_axis(away, near, axis=1)
        order = np.argsort(found, axis=1)
        near, found = np.take_along_axis(near, order, axis=1), np.take_along_axis(found, order, axis=1)
        # None at the farthest: as a place moves on, one knot takes over from another without a jump.
        much = np.square(1.0 - found[:, :many] / np.maximum(found[:, many:], 1e-12)) + 1e-9
        which[start:start + 8192], share[start:start + 8192] = near[:, :many], much / much.sum(axis=1, keepdims=True)
    return which, share


def play(net: Net, frames: int, fps: float, *, held: Callable[[float], Floats], blows: Callable[[Floats, float], Floats],
         bodies: Callable[[float], list[tuple[Floats32, npt.NDArray[np.int32]]]], firm: float = 16.0, slack: float = 2.6, whole: float = 0.45,
         settles: float = _SETTLES) -> dict[str, float]:
    """Work out a film of ``frames`` pictures. ``held``: where the knots would be at a moment if they were stiff; ``blows``: how the wind pushes at
    places then, in m/s²; ``bodies``: what they are kept out of. ``firm`` and ``slack``: how fast, in radians a second, what is held and what hangs
    ``whole`` metres below it swings back."""
    many = len(net.places)
    share = np.clip(net.loose / whole, 0.0, 1.0)
    quick = firm * (slack / firm) ** (share ** 0.6)
    fixed = net.loose <= 1e-9
    # Each knot has a twin that stays where it would be if it were stiff, and draws it back.
    free = np.flatnonzero(~fixed)
    mass = np.concatenate([np.where(fixed, 0.0, 1.0), np.zeros(many)]).astype(np.float32)
    goals = np.column_stack([free, free + many])
    lengths = np.linalg.norm(net.places[net.ties[:, 0]] - net.places[net.ties[:, 1]], axis=1)
    edges = np.concatenate([net.ties, net.beside, goals]).astype(np.int32)
    lengths = np.concatenate([lengths, np.linalg.norm(net.places[net.beside[:, 0]] - net.places[net.beside[:, 1]], axis=1)])
    rest = np.concatenate([lengths, np.zeros(len(goals))]).astype(np.float32)
    soft = np.concatenate([np.full(len(net.ties), 2e-5), np.full(len(net.beside), 3e-3), 1.0 / np.square(quick[free])]).astype(np.float32)
    pins = np.concatenate([np.flatnonzero(fixed), np.arange(many, 2 * many)]).astype(np.int32)
    dt = 1.0 / fps
    rows = _rows(net.places, net.ties)
    apart = np.linalg.norm(net.places[rows[:, 0]] - net.places[rows[:, 1]], axis=1).astype(np.float32)

    def run(first: int, last: int, start: tuple[Floats32, Floats32], windy: bool) -> tuple[list[Floats32], tuple[Floats32, Floats32], int]:
        places, speeds = start
        out: list[Floats32] = []
        through = 0
        shapes = bodies(first * dt)
        for k in range(first, last):
            moment = k * dt
            stiff = held(moment).astype(np.float32)
            twins = np.concatenate([stiff, stiff])
            if windy:
                push = blows(places[:many].reshape(-1, 3).astype(np.float64), moment) * dt
                speeds[:many][free] += (push[free] * share[free, None]).astype(np.float32)
            after = bodies(moment)
            colliders = [(was.ravel(), faces.ravel(), now.ravel()) for (was, faces), (now, _same) in zip(shapes, after, strict=True)]
            shapes = after
            flat, moving = np.ascontiguousarray(places).ravel().copy(), np.ascontiguousarray(speeds).ravel().copy()
            told = _agent.xpbd_solve(flat, mass, edges=edges.ravel(), edge_rest=rest, edge_compliance=soft, bends=rows.astype(np.int32).ravel(),
                                     bend_rest=apart, bend_compliance=4e-4, pins=pins, pin_targets=twins[pins].ravel(),
                                     colliders=colliders, thickness=0.004, friction=0.05, gravity=(0.0, 0.0, 0.0), dt=dt, substeps=_SUBSTEPS, steps=1,
                                     damping=0.82, velocities=moving)
            through = max(through, int(told["penetrations"]))
            places, speeds = flat.reshape(-1, 3), moving.reshape(-1, 3)
            out.append(places[:many] - stiff)
        return out, (places, speeds), through

    stiff = held(0.0).astype(np.float32)
    begin = (np.concatenate([stiff, stiff]), np.zeros((2 * many, 3), dtype=np.float32))
    # What the bodies push away already at rest was modelled so: that much is no movement.
    calm, _state, _through = run(-round(settles * fps), 0, begin, False)
    before, state, _through = run(-round(settles * fps), 0, begin, True)
    del before
    found, _state, through = run(0, frames, state, True)
    net.film, net.fps = _calmed(np.stack(found) - calm[-1], np.concatenate([net.ties, net.beside]), fixed), fps
    return {"knots": float(many), "ties": float(len(net.ties)), "inside": float(through), "farthest": float(np.linalg.norm(net.film, axis=2).max())}


def flutter(places: Floats, toward: Floats, moment: float, *, size: float = 0.7, speed: float = 1.7, seed: int = 6300) -> Floats:
    """How air pushes this way and that at places, about -1 to 1 along each axis: eddies that go by with the wind."""
    carried_ = (places - speed * moment * toward) / size
    return np.stack([2.0 * np.array(noise_at(carried_ + (0.0, 0.0, 0.6 * moment), seed + k)) - 1.0 for k in range(3)], axis=1)
