# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportPrivateUsage=false

"""
Where feet would go over a land: round what is steep, from side to side up what cannot be gone round, over a river
where it is narrow, and along the ways there are already.

The land is a lattice of places, each joined to those up to three steps away in every direction by a straight leg.
What a leg costs is read off the ground under it. Legs are long, so a path that climbs turns now and then instead of at
every step.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from .._links import components, shortest
from .._numbers import finite
from ..terrain import Heightfield, _bilinear, _fbm, _near
from .rivers import LAKE, RIVER, SEA, Waters, _smoothed
from .roads import _resampled, _spans, mean_about

__all__ = ("SPAN", "Country", "Crossing", "Route", "Stop", "Trail", "lay_out")

Floats = npt.NDArray[np.float64]
Ints = npt.NDArray[np.int64]
Mask = npt.NDArray[np.bool_]

#: The widest water a footbridge spans, metres.
SPAN = 24.0
#: The deepest and the widest water with stepping stones through it, metres.
_FORD, _FORD_SPAN = 0.55, 14.0
#: What a leg costs above its length: turning is work.
_TURN = 3.0
#: What a metre costs along a way there is already.
_TRODDEN = 0.35
#: Metres between a course's points.
STEP = 0.5


@dataclass(frozen=True)
class Stop:
    """
    A place to walk to.

    :ivar ends: Where a path to it may end: x, y and what ending there costs above ending at the best of them.
    """

    name: str
    what: str
    at: tuple[float, float, float]
    ends: tuple[tuple[float, float, float], ...]


@dataclass(frozen=True, eq=False)
class Route:
    """The way from one place to another: its places, and which of them lie on a way there was."""

    points: Floats
    trodden: Mask
    cost: float
    end: int


@dataclass(frozen=True)
class Crossing:
    """Water a path goes through or over: the course's first and last point at its banks, whether by a bridge or by
    stones, and how high the water stands."""

    first: int
    last: int
    bridge: bool
    level: float


@dataclass(frozen=True, eq=False)
class Trail:
    """A path laid out: N x 2 points ``STEP`` metres apart, and where it crosses water."""

    points: Floats
    crossings: tuple[Crossing, ...]


class Country:
    """
    A land as one who walks it sees it.

    :param closed: Where no path may go.
    :param steepest: The steepest a path is to climb where the land lets it, as a slope (0.35 is 35 in 100).
    """

    def __init__(self, hf: Heightfield, waters: Waters, closed: Mask, *, steepest: float, seed: int) -> None:
        across = max(hf.extent)
        self.hf: Heightfield = hf
        self.step: float = max(4.0, 2.0 * hf.cell_size, across / 200.0)
        self.steepest: float = steepest
        self.easy: float = 0.75 * steepest  # what is climbed at the least cost for each metre up
        ground = mean_about(hf.data, 1)
        grad_y, grad_x = np.gradient(ground, hf.cell_size)
        self.ground: npt.NDArray[np.float32] = ground.astype(np.float32)
        self.slope: Floats = np.hypot(grad_x, grad_y)
        self.wet: Mask = waters.kind > 0
        self.depth: npt.NDArray[np.float32] = waters.depth
        reach = max(4.0, 6.0 / hf.cell_size)
        out, within = ((1.0 - _near(mask, reach)) * reach * hf.cell_size if mask.any()
                       else np.full(mask.shape, 1e3, np.float32)
                       for mask in (self.wet, ~self.wet))
        self._shore: npt.NDArray[np.float32] = np.where(self.wet, -within, out).astype(np.float32)
        still = (waters.kind == LAKE) | (waters.kind == SEA)
        self.closed: Mask = closed | (_near(still, max(1.0, 1.5 / hf.cell_size)) > 0.0 if still.any() else still)
        side = max(hf.data.shape)
        self.taste: Floats = 0.75 + 0.5 * _fbm(side, max(4, round(across / 45.0)), 3,
                                               seed + 951)[:hf.height, :hf.width].astype(np.float64)

        half = np.floor((0.5 * np.array(hf.extent) - 1.0) / self.step).astype(np.int64)
        columns, rows = (np.arange(-n, n + 1, dtype=np.float64) for n in half.tolist())
        x, y = np.meshgrid(columns * self.step, rows * self.step)
        self.shape: tuple[int, int] = (len(rows), len(columns))
        self.places: Floats = np.column_stack((x.ravel(), y.ravel()))
        self.lattice: int = len(self.places)
        #: Which places lie on a way there is.
        self.on: Mask = np.zeros(self.lattice, dtype=np.bool_)
        index = np.arange(self.lattice).reshape(self.shape)
        pairs: list[Ints] = []
        costs: list[Floats] = []
        for dy in range(4):
            for dx in range(-3, 4):
                if (dy == 0 and dx <= 0) or dy >= self.shape[0] or abs(dx) >= self.shape[1]:
                    continue
                a = index[:self.shape[0] - dy, max(0, -dx):self.shape[1] - max(0, dx)].ravel()
                b = index[dy:, max(0, dx):self.shape[1] + min(0, dx)].ravel()
                cost = self.price(self.places[a], self.places[b])
                open_ = np.isfinite(cost)
                pairs.append(np.column_stack((a[open_], b[open_])))
                costs.append(cost[open_])
        self._pairs: list[Ints] = pairs
        self._costs: list[Floats] = costs
        self._span()

    def _span(self) -> None:
        """Join places on either side of a river too wide for the other legs."""
        shore = self.shore(self.places)
        bank = np.flatnonzero((shore > 0.0) & (shore < 1.5 * self.step) & ~self.closed[self.cells(self.places)])
        if not len(bank):
            return
        most = math.ceil((SPAN + self.step) / self.step)
        row, column = np.divmod(bank, self.shape[1])
        there = np.zeros(self.lattice, dtype=np.bool_)
        there[bank] = True
        for dy in range(most + 1):
            for dx in range(-most, most + 1):
                if max(abs(dx), dy) <= 3 or (dy == 0 and dx < 0) or math.gcd(dx, dy) > 1 and max(abs(dx), dy) % 2:
                    continue
                if math.hypot(dx, dy) * self.step > SPAN + self.step:
                    continue
                inside = (row + dy < self.shape[0]) & (column + dx >= 0) & (column + dx < self.shape[1])
                a, b = bank[inside], bank[inside] + dy * self.shape[1] + dx
                over = there[b] & (self.shore(0.5 * (self.places[a] + self.places[b])) < 0.0)
                self._join(a[over], b[over])

    def cells(self, points: Floats) -> tuple[Ints, Ints]:
        """The rows and columns nearest to places."""
        hf = self.hf
        column = np.clip(np.rint(points[..., 0] / hf.cell_size + 0.5 * (hf.width - 1)), 0, hf.width - 1).astype(np.int64)
        row = np.clip(np.rint(points[..., 1] / hf.cell_size + 0.5 * (hf.height - 1)), 0, hf.height - 1).astype(np.int64)
        return row, column

    def _at(self, grid: npt.NDArray[np.float32], points: Floats) -> Floats:
        hf = self.hf
        return _bilinear(grid, points[..., 0] / hf.cell_size + 0.5 * (hf.width - 1),
                         points[..., 1] / hf.cell_size + 0.5 * (hf.height - 1))

    def heights(self, points: Floats) -> Floats:
        return self._at(self.ground, points)

    def shore(self, points: Floats) -> Floats:
        """How far places are from the water's edge, metres; less than 0 in it."""
        return self._at(self._shore, points)

    def price(self, a: Floats, b: Floats) -> Floats:
        """What straight legs between places cost, infinite for those that nobody goes."""
        if not len(a):
            return np.empty(0)
        long = np.linalg.norm(b - a, axis=1)
        count = max(2, math.ceil(float(long.max()) / max(self.hf.cell_size, self.step / 3.0)) + 1)
        points = a[:, None] + np.linspace(0.0, 1.0, count)[None, :, None] * (b - a)[:, None]
        at = self.cells(points)
        run = np.maximum(long, 1e-6) / (count - 1)
        climb = np.abs(np.diff(self.heights(points), axis=1)) / run[:, None]
        steep = self.slope[at]
        aslant = np.sqrt(np.maximum((0.5 * (steep[:, 1:] + steep[:, :-1])) ** 2 - climb ** 2, 0.0))
        each = 1.0 + (climb / self.easy) ** 3 + 0.8 * aslant ** 2 + 30.0 * np.maximum(aslant - 0.9, 0.0) ** 2
        wet = self.wet[at]
        toll = np.where(wet, np.where(self.depth[at] > _FORD, 9.0, 5.0), 0.0)
        cost = ((each * self.taste[at][:, 1:] + toll[:, 1:]) * run[:, None]).sum(axis=1) + _TURN
        shut = self.closed[at].any(axis=1) | wet[:, 0] | wet[:, -1] | (wet.sum(axis=1) * run > 0.8 * SPAN)
        return np.where(shut, np.inf, cost)

    def _add(self, points: Floats, on: bool) -> Ints:
        """More places, each joined to those of the lattice about it."""
        first = len(self.places)
        new = np.arange(first, first + len(points))
        self.places = np.concatenate((self.places, points))
        self.on = np.concatenate((self.on, np.full(len(points), on)))
        middle = 0.5 * (np.array(self.shape[::-1]) - 1)
        near = np.rint(points / self.step + middle).astype(np.int64)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                column, row = near[:, 0] + dx, near[:, 1] + dy
                inside = (column >= 0) & (column < self.shape[1]) & (row >= 0) & (row < self.shape[0])
                self._join(new[inside], row[inside] * self.shape[1] + column[inside])
        return new

    def _join(self, a: Ints, b: Ints, cost: Floats | None = None) -> None:
        worth = self.price(self.places[a], self.places[b]) if cost is None else cost
        open_ = np.isfinite(worth)
        self._pairs.append(np.column_stack((a[open_], b[open_])))
        self._costs.append(worth[open_])

    def add_way(self, course: Floats) -> None:
        """Count a road or a path as there: going along it is easy, and paths can turn off it anywhere."""
        points = _resampled(course, 0.7 * self.step)
        before = np.flatnonzero(self.on)
        new = self._add(points[:, :2], True)
        long = np.linalg.norm(np.diff(points[:, :2], axis=0), axis=1)
        climb = np.abs(np.diff(points[:, 2])) / np.maximum(long, 1e-6)
        self._join(new[:-1], new[1:], _TRODDEN * long * (1.0 + (climb / self.easy) ** 3))
        for k in new.tolist():  # to the ways it meets
            gap = np.linalg.norm(self.places[before] - self.places[k], axis=1)
            near = gap < self.step
            self._join(np.full(int(near.sum()), k), before[near], gap[near])

    def add_stop(self, stop: Stop) -> list[tuple[int, float]]:
        """The places where a path to a stop may end, with what each costs above the best."""
        spots = np.array([end[:2] for end in stop.ends]).reshape(-1, 2)
        tolls = np.array([end[2] for end in stop.ends])
        half = 0.5 * np.array(self.hf.extent) - self.hf.cell_size
        row, column = self.cells(spots)
        fit = ~self.closed[row, column] & ~self.wet[row, column] & (np.abs(spots) <= half).all(axis=1)
        if not fit.any():  # the nearest that is open
            gap = np.linalg.norm(self.places[:self.lattice] - spots.mean(axis=0), axis=1)
            row, column = self.cells(self.places[:self.lattice])
            gap[self.closed[row, column] | self.wet[row, column]] = np.inf
            nearest = int(np.argmin(gap))
            return [(nearest, 0.0)] if gap[nearest] < 5.0 * self.step else []
        return list(zip(self._add(spots[fit], False).tolist(), tolls[fit].tolist(), strict=True))

    def rim(self, side: tuple[int, int] | None = None) -> list[tuple[int, float]]:
        """The places at the edge of the land, all round or at one side (east, north)."""
        reach = 0.5 * np.array(self.hf.extent) - 1.0 - self.step
        x, y = self.places[:self.lattice].T
        at = (np.abs(x) > reach[0]) | (np.abs(y) > reach[1]) if side is None else (x * side[0] > reach[0]) | (y * side[1] > reach[1])
        row, column = self.cells(self.places[:self.lattice])
        return [(int(k), 0.0) for k in np.flatnonzero(at & ~self.closed[row, column] & ~self.wet[row, column])]

    def ways(self) -> list[tuple[int, float]]:
        """The places on the ways there are."""
        return [(int(k), 0.0) for k in np.flatnonzero(self.on)]

    def reach(self, starts: Sequence[tuple[int, float]]) -> tuple[Floats, Ints, Ints]:
        """What it costs to come to every place from the cheapest of ``starts``, the link that leads back, and all the
        links."""
        pairs, costs = np.concatenate(self._pairs), np.concatenate(self._costs)
        # One place more, joined to every start by what starting there costs.
        source = len(self.places)
        first = np.array([[source, k] for k, _ in starts], dtype=np.int64).reshape(-1, 2)
        pairs = np.concatenate((pairs, first))
        costs = np.concatenate((costs, np.array([toll + 1e-6 for _, toll in starts])))
        cost, parent = shortest(source + 1, pairs, costs, [source])
        return cost, parent, pairs

    def route(self, reached: tuple[Floats, Ints, Ints], ends: Sequence[tuple[int, float]]) -> Route | None:
        """The way to the cheapest of ``ends``, from where ``reach`` started; None if there is none."""
        cost, parent, pairs = reached
        if not ends:
            return None
        end = min(ends, key=lambda each: float(cost[each[0]]) + each[1])
        if not finite(cost[end[0]]):
            return None
        source, cell, way = len(self.places), end[0], [end[0]]
        while parent[cell] >= 0:
            a, b = pairs[parent[cell]]
            cell = int(b if a == cell else a)
            if cell == source:
                break
            way.append(cell)
        chain = np.array(way[::-1], dtype=np.int64)
        return Route(self.places[chain], self.on[chain], float(cost[end[0]]) + end[1], end[0])


# -- From a chain of legs to a path ---------------------------------------------------------------


def fresh(route: Route) -> list[Floats]:
    """The stretches of a route that lie on no way yet, each from the way it leaves to the one it comes to."""
    out: list[Floats] = []
    for first, last in _spans(~route.trodden):
        piece = route.points[max(0, first - 1):last + 2]
        if len(piece) >= 2 and float(np.linalg.norm(np.diff(piece, axis=0), axis=1).sum()) > 3.0:
            out.append(piece)
    return out


def _rounded(points: Floats) -> Floats:
    """A line with its corners cut round, its ends held."""
    for _ in range(3):
        if len(points) < 3:
            break
        a, b = points[:-1], points[1:]
        cut = np.empty((2 * len(a), 2))
        cut[0::2], cut[1::2] = 0.75 * a + 0.25 * b, 0.25 * a + 0.75 * b
        points = np.concatenate((points[:1], cut[1:-1], points[-1:]))
    return points


def _aside(points: Floats) -> Floats:
    """Which way is to the side of a line, at each of its points."""
    ahead = np.gradient(points, axis=0)
    ahead /= np.maximum(np.linalg.norm(ahead, axis=1, keepdims=True), 1e-9)
    return np.column_stack((-ahead[:, 1], ahead[:, 0]))


def _held(count: int, reach: float) -> Floats:
    """0 at a line's ends, 1 from ``reach`` metres on."""
    along = np.arange(count) * STEP
    return np.clip(np.minimum(along, along[::-1]) / reach, 0.0, 1.0)


def _wander(points: Floats, rng: np.random.Generator) -> Floats:
    """A line that sways a little, as nobody walks straight."""
    count = len(points)
    if count < 24:
        return points
    sway = np.zeros(count)
    for wide, far in ((0.55, 16.0), (0.22, 6.0)):
        knots = max(3, math.ceil(count * STEP / far) + 1)
        sway += wide * np.interp(np.linspace(0.0, knots - 1.0, count), np.arange(knots), rng.uniform(-1.0, 1.0, knots))
    sway = _smoothed(sway, max(3, min(round(5.0 / STEP) | 1, (count - 1) | 1)))
    return points + _aside(points) * (sway * _held(count, 8.0))[:, None]


def _round_trees(points: Floats, trees: Floats, room: float) -> Floats:
    """A line that goes round the trees in its way: ``room`` metres from their middles where it can."""
    if not len(trees) or len(points) < 24:
        return points
    low, high = points.min(axis=0) - 2.0 * room, points.max(axis=0) + 2.0 * room
    about = trees[((trees >= low) & (trees <= high)).all(axis=1)]
    if not len(about):
        return points
    reach = max(3, round(6.0 / STEP) | 1)
    for _ in range(4):
        side = _aside(points)
        push = np.zeros(len(points))
        for tree in about:
            apart = np.hypot(points[:, 0] - tree[0], points[:, 1] - tree[1])
            k = int(np.argmin(apart))
            if apart[k] >= room:
                continue
            off = float((points[k] - tree) @ side[k])
            push[k] += math.copysign(room - abs(off), off if off else 1.0)
        if not push.any():
            break
        # Each push eased in and out over some metres.
        ease = np.hanning(reach + 2)[1:-1]
        spread = np.convolve(push, ease, mode="same") if len(points) >= reach else push
        points = points + side * (np.clip(spread, -1.5, 1.5) * _held(len(points), 4.0))[:, None]
    return points


def _one_bank(a: Floats, b: Floats, land: Country) -> bool:
    """Whether two dry places are on one side of the water between them."""
    row, column = land.cells(np.stack((a, b)))
    reach = max(4, round(12.0 / land.hf.cell_size))
    first_row, first = max(0, int(row.min()) - reach), max(0, int(column.min()) - reach)
    dry = ~land.wet[first_row:int(row.max()) + reach + 1, first:int(column.max()) + reach + 1]
    index = np.arange(dry.size).reshape(dry.shape)
    pairs = np.concatenate([np.column_stack((index[p][dry[p] & dry[q]], index[q][dry[p] & dry[q]]))
                            for p, q in ((np.s_[:-1, :], np.s_[1:, :]), (np.s_[:, :-1], np.s_[:, 1:]))])
    label = components(dry.size, pairs)
    one, other = label[index[row - first_row, column - first]]
    return bool(one == other)


def _off_water(points: Floats, land: Country) -> Floats:
    """A line that keeps to its bank: where it is in the water, or at it, and does not cross it, it goes round."""
    if not land.wet.any():
        return points
    room = 1.1
    for _ in range(3):
        row, column = land.cells(points)
        over = np.zeros(len(points), dtype=np.bool_)
        for first, last in _spans(land.wet[row, column]):
            a, b = max(0, first - 1), min(len(points) - 1, last + 1)
            if a < first and b > last and not _one_bank(points[a], points[b], land):
                over[max(0, first - round(4.0 / STEP)):last + 1 + round(4.0 / STEP)] = True
        for _ in range(12):
            away = land.shore(points)
            push = np.where(over | (away >= room), 0.0, np.minimum(room - away, 0.4))
            push[[0, -1]] = 0.0
            if push.max(initial=0.0) < 0.02:
                break
            step = 0.5 * land.hf.cell_size
            uphill = np.column_stack([land.shore(points + d) - land.shore(points - d) for d in np.eye(2) * step])
            uphill /= np.maximum(np.linalg.norm(uphill, axis=1, keepdims=True), 1e-6)
            points = points + uphill * push[:, None]
        else:
            continue
        break
    held = points[[0, -1]].copy()
    smooth = _smoothed(points, max(3, min(5, (len(points) - 1) | 1)))
    smooth[[0, -1]] = held
    return smooth


def crossings(points: Floats, waters: Waters, land: Country) -> tuple[Floats, list[Crossing]]:
    """
    Where a line crosses water, each time straight over from bank to bank.

    :raises ValueError: Where there is too much water to cross.
    """
    row, column = land.cells(points)
    wet = land.wet[row, column]
    if not wet.any():
        return points, []
    grow = max(1, math.ceil(0.7 * max(land.hf.cell_size, 0.8) / STEP))
    spans: list[tuple[int, int]] = []
    for first, last in _spans(wet):
        first, last = max(0, first - grow), min(len(points) - 1, last + grow)
        if spans and first - spans[-1][1] < round(3.0 / STEP):
            spans[-1] = (spans[-1][0], last)
        else:
            spans.append((first, last))
    points = points.copy()
    found: list[Crossing] = []
    for first, last in spans:
        if first == 0 or last == len(points) - 1:
            raise ValueError("it begins or ends in the water")
        points[first:last + 1] = np.linspace(points[first], points[last], last + 1 - first)
        row, column = land.cells(points[first:last + 1])
        under = land.wet[row, column]
        long = math.dist(points[last], points[first])
        if long > 1.6 * SPAN:
            raise ValueError(f"it crosses {long:.0f} m of water, and a footbridge spans {SPAN:.0f}")
        if not under.any():
            continue
        deep = land.depth[row, column][under]
        level = (land.hf.data[row, column][under] + deep).astype(np.float64)
        calm = (waters.kind[row, column][under] == RIVER).all()
        ford = bool(calm) and float(deep.max()) <= _FORD and long <= _FORD_SPAN and float(np.ptp(level)) < 0.6
        found.append(Crossing(first, last, not ford, float(level.max() if not ford else np.median(level))))
    return points, found


def lay_out(points: Floats, waters: Waters, land: Country, trees: Floats, *, room: float, drawn: bool,
            rng: np.random.Generator
            ) -> Trail:
    """
    The path that goes the way of a chain of places.

    :param trees: x, y of what is to be gone round.
    :param drawn: It is somebody's own line: kept to but for its corners.
    """
    line = _resampled(points if drawn else _rounded(points), STEP)
    if drawn:
        line = _smoothed(line, max(3, min(round(2.0 / STEP) | 1, (len(line) - 1) | 1)))
        line[0], line[-1] = points[0], points[-1]
    else:
        line = _wander(line, rng)
    line = _off_water(_round_trees(line, trees, room), land)
    line = _resampled(line, STEP)
    line, found = crossings(line, waters, land)
    return Trail(line, tuple(found))
