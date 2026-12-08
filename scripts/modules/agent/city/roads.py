# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Road networks: crossings joined by roads, each of a class (``MAIN``, ``STREET``, ``ALLEY`` or your
own) and a width, as a planar graph (``RoadGraph``) a city is laid out from. ``road_network`` makes
one as a grid, as rings and spokes, or as organic streets grown from seed roads (on a heightfield,
following the ground); ``RoadGraph.to_dict`` and ``from_dict`` keep one as JSON.
"""

from __future__ import annotations

__all__ = ("ROAD_KINDS", "ROAD_WIDTHS", "Road", "RoadGraph", "road_network")

import bisect
import heapq
import itertools
import math
import random
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, cast

import numpy as np
import numpy.typing as npt

from .._numbers import number, shown, whole
from .._result import returns
from ..shapes.core import choice, points
from ..terrain import Heightfield
from ._near import near_pairs, turns

Floats = npt.NDArray[np.float64]
Ints = npt.NDArray[np.int64]
Bools = npt.NDArray[np.bool_]

#: The ways ``road_network`` lays roads out.
ROAD_KINDS: tuple[str, ...] = ("GRID", "RADIAL", "ORGANIC")
#: Each road class's width in metres, kerb to kerb, unless ``road_network`` is given others.
ROAD_WIDTHS: dict[str, float] = {"MAIN": 16.0, "STREET": 10.0, "ALLEY": 5.0}

_SPOKES = 8
_STEP = (20.0, 40.0)  # metres: an ORGANIC road grows a step this long at a time
_TURN = math.radians(12.0)  # an ORGANIC step turns at random by up to this either way
_STEER = tuple(math.radians(turn) for turn in (0.0, 15.0, -15.0, 30.0, -30.0))  # turns tried in turn on the ground
_GRADE = 0.08  # an ORGANIC road on the ground takes the first turn that climbs under this
_BRANCH = 0.15  # an ORGANIC step's chance of a branch
_BRANCH_TURN = (math.radians(60.0), math.radians(120.0))  # a branch's turn off its road, either way
_SNAP = 15.0  # metres: an ORGANIC road ending this close to another joins it
_LEAST_TURN = math.radians(30.0)  # the least angle between two ORGANIC roads at a crossing
_LEAST_BLOCK = 1500.0  # square metres: an ORGANIC road that would close a smaller block is not built
_LEAST_ROAD = 10.0  # metres: the shortest ORGANIC road, and how far one keeps from a crossing it does not join
_SEEDS = 4  # ORGANIC seed roads, from the bounds' centre
_TRIES = 3  # steps an ORGANIC road tries (each turning up to _TURN more either way) before it stops
_LEAST_ORGANIC = 80.0  # metres: an ORGANIC network's bounds' shorter side, for its first steps
_MOST_ORGANIC = 1e8  # square metres: an ORGANIC network's bounds (some 400 crossings a km2), under _MOST_NODES
_MOST_WALK = 1000  # sides walked round a face before it counts as no block
_CELL = 50.0  # metres: the cells an ORGANIC network's crossings and roads are found by
_MOST_JITTER = 0.25  # of a block: each crossing stays in its own quarter, so roads never cross
_MOST_NODES = 100_000
_MOST_SIZE = 100_000.0  # metres: the most bounds, a block or a road's width may span
_MOST_COORD = 1e7  # metres from the origin
_LEAST = 1e-6  # metres: crossings closer than this are one place, roads closer than this meet
_MOST_PAIRS = 20_000_000  # pairs of roads close enough to test for meeting


@dataclass(frozen=True)
class Road:
    """
    A road between two crossings.

    :param a: Its first crossing's index in ``RoadGraph.nodes``.
    :param b: Its other crossing's index.
    :param width: Its width in metres, kerb to kerb.
    :param klass: Its class: ``MAIN``, ``STREET``, ``ALLEY`` or one of your own.
    """

    a: int
    b: int
    width: float
    klass: str


@dataclass(eq=False)
class RoadGraph:
    """
    A road network: crossings and the roads between them. Roads meet only at the crossings they
    join (the graph is planar), and all of them are connected; ``city.blocks`` checks both.

    :param nodes: The crossings, (N, 2) in metres.
    :param edges: The roads.
    """

    nodes: Floats
    edges: list[Road] = field(default_factory=list[Road])

    @returns("nodes", "edges", nested={"edges": ("a", "b", "width", "klass")})
    def to_dict(self) -> dict[str, Any]:
        """The graph as JSON-able data: ``nodes`` as ``[x, y]`` lists, ``edges`` as dicts of ``a``, ``b``, ``width`` and ``klass``."""
        nodes = np.asarray(self.nodes, dtype=np.float64)
        return {"nodes": [[float(x), float(y)] for x, y in nodes],
                "edges": [{"a": road.a, "b": road.b, "width": road.width, "klass": road.klass} for road in self.edges]}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RoadGraph:
        """
        A graph from ``to_dict``'s data, checked as ``city.blocks`` checks one.

        :param data: ``{"nodes": [[x, y], ...], "edges": [{"a", "b", "width", "klass"}, ...]}``.
        :return: The graph.
        :raises TypeError: For data, a crossing or a road of the wrong type, naming it.
        :raises ValueError: For a road joining a crossing that is not there or itself, a width
            not over 0, two crossings in one place, a road given twice, roads that meet away
            from a crossing they share, or roads not all connected.
        """
        if not isinstance(cast(object, data), Mapping):
            raise TypeError(f"data must be a dict with 'nodes' and 'edges', not {shown(data)}")
        unknown = sorted(str(key) for key in set(data) - {"nodes", "edges"})
        if unknown:
            raise ValueError(f"data: unknown key {unknown[0]!r}; a road graph has 'nodes' and 'edges'")
        nodes = points(data.get("nodes"), "nodes", 2, least=2)
        given = data.get("edges")
        if isinstance(given, str | bytes | Mapping) or not isinstance(given, Sequence):
            raise TypeError(f"edges must be a list of roads, not {shown(given)}")
        roads: list[Road] = []
        for k, entry in enumerate(given):
            where = f"edges[{k}]"
            if not isinstance(entry, Mapping):
                raise TypeError(f"{where} must be a dict with 'a', 'b', 'width' and 'klass', not {shown(entry)}")
            road = cast(Mapping[str, object], entry)
            extra = sorted(str(key) for key in set(road) - {"a", "b", "width", "klass"})
            if extra:
                raise ValueError(f"{where}: unknown key {extra[0]!r}; a road has 'a', 'b', 'width' and 'klass'")
            roads.append(Road(whole(road.get("a"), f"{where} a", low=0, high=len(nodes) - 1),
                              whole(road.get("b"), f"{where} b", low=0, high=len(nodes) - 1),
                              number(road.get("width"), f"{where} width", low=0.0, high=_MOST_SIZE, above=True),
                              _klass(road.get("klass"), f"{where} klass")))
        graph = cls(nodes, roads)
        _ = checked(graph, "")
        return graph


def _klass(value: object, arg: str) -> str:
    if not isinstance(value, str) or not value:
        raise TypeError(f"{arg} must be a non-empty string, not {shown(value)}")
    return value


def _distances(p: Floats, a: Floats, b: Floats) -> Floats:
    """Each point p's distance to its segment ab (rows)."""
    ab = b - a
    t = np.clip(np.einsum("ij,ij->i", p - a, ab) / np.einsum("ij,ij->i", ab, ab), 0.0, 1.0)
    return np.linalg.norm(p - a - t[:, None] * ab, axis=1)


def _meeting(nodes: Floats, ends: Ints, one: Ints, other: Ints) -> Bools:
    """Which pairs of roads (``ends``: each road's two crossings) touch anywhere but at a crossing they share."""
    a1, b1, a2, b2 = ends[one, 0], ends[one, 1], ends[other, 0], ends[other, 1]
    p, q, r, s = nodes[a1], nodes[b1], nodes[a2], nodes[b2]
    one_a = (a1 == a2) | (a1 == b2)  # one's first crossing is the one they share
    other_a = (a2 == a1) | (a2 == b1)
    shared = one_a | (b1 == a2) | (b1 == b2)
    far_one = np.where(one_a[:, None], q, p)
    far_other = np.where(other_a[:, None], s, r)
    along = (_distances(far_one, r, s) < _LEAST) | (_distances(far_other, p, q) < _LEAST)  # from it, along each other
    crossing = (turns(r, s, p) * turns(r, s, q) < 0.0) & (turns(p, q, r) * turns(p, q, s) < 0.0)
    close = np.minimum.reduce([_distances(p, r, s), _distances(q, r, s), _distances(r, p, q),
                               _distances(s, p, q)]) < _LEAST
    return np.where(shared, along, crossing | close)


def _first_meeting(nodes: Floats, roads: Sequence[Road], prefix: str) -> tuple[int, int] | None:
    """
    Two roads that meet away from a crossing they share (``_meeting``), else None: the lowest pair
    in the first batch of near pairs holding one. Roads crowded so close that over
    ``_MOST_PAIRS`` pairs need a test are refused, naming ``prefix`` + ``edges``.
    """
    ends = np.array([(road.a, road.b) for road in roads], dtype=np.int64)
    ends_a, ends_b = nodes[ends[:, 0]], nodes[ends[:, 1]]
    size = max(float(np.median(np.linalg.norm(ends_b - ends_a, axis=1))), 1e-3)
    total, batches = near_pairs(np.minimum(ends_a, ends_b) - _LEAST, np.maximum(ends_a, ends_b) + _LEAST, size)
    if total > _MOST_PAIRS:
        raise ValueError(f"{prefix}edges: the roads are too crowded to check: over {_MOST_PAIRS} pairs of them lie "
                         "close together")
    for one, other in batches:
        meets = _meeting(nodes, ends, one, other)
        if meets.any():
            found = int(np.argmin(one[meets] * len(roads) + other[meets]))
            return int(one[meets][found]), int(other[meets][found])
    return None


def checked(graph: object, prefix: str = "graph.") -> tuple[Floats, list[Road]]:
    """
    ``graph``'s crossings and roads, checked: a ``RoadGraph`` whose roads join two crossings
    each, are over 0 wide, are each given once, meet only at the crossings they share and are
    all connected; its crossings are apart. Errors name ``prefix`` + ``nodes`` or ``edges``.
    """
    if not isinstance(graph, RoadGraph):
        raise TypeError(f"{prefix.rstrip('.') or 'graph'} must be a RoadGraph (from road_network or "
                        f"RoadGraph.from_dict), not {shown(graph)}")
    nodes = points(graph.nodes, f"{prefix}nodes", 2, least=2)
    if len(nodes) > _MOST_NODES:
        raise ValueError(f"{prefix}nodes: {len(nodes)} crossings, over the {_MOST_NODES} a network may have")
    if float(np.abs(nodes).max()) > _MOST_COORD:
        raise ValueError(f"{prefix}nodes: a crossing is over {_MOST_COORD:g} m from the origin")
    places: dict[tuple[int, int], list[int]] = {}
    for k, (kx, ky) in enumerate(np.floor(nodes / _LEAST).astype(np.int64).tolist()):
        for near in ((kx + dx, ky + dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1)):
            for other in places.get(near, ()):
                if float(np.linalg.norm(nodes[k] - nodes[other])) < _LEAST:
                    raise ValueError(f"{prefix}nodes: crossings {other} and {k} are in the same place")
        places.setdefault((kx, ky), []).append(k)
    given = cast(object, graph.edges)
    if not isinstance(given, Sequence) or isinstance(given, str | bytes):
        raise TypeError(f"{prefix}edges must be a list of Roads, not {shown(given)}")
    roads = list(given)
    if not roads:
        raise ValueError(f"{prefix}edges: a network needs roads")
    pairs: dict[tuple[int, int], int] = {}
    for k, road in enumerate(roads):
        where = f"{prefix}edges[{k}]"
        if not isinstance(road, Road):
            raise TypeError(f"{where} must be a Road, not {shown(road)}")
        _ = whole(road.a, f"{where} a", low=0, high=len(nodes) - 1)
        _ = whole(road.b, f"{where} b", low=0, high=len(nodes) - 1)
        _ = number(road.width, f"{where} width", low=0.0, high=_MOST_SIZE, above=True)
        _ = _klass(road.klass, f"{where} klass")
        if road.a == road.b:
            raise ValueError(f"{where}: a road joins two crossings, not crossing {road.a} to itself")
        pair = (min(road.a, road.b), max(road.a, road.b))
        if pair in pairs:
            raise ValueError(f"{where} joins crossings {pair[0]} and {pair[1]}, as edges[{pairs[pair]}] does")
        pairs[pair] = k
    if len(nodes) >= 3 and len(roads) > 3 * len(nodes) - 6:  # Euler: a planar graph's most edges
        raise ValueError(f"{prefix}edges: {len(roads)} roads; a network of {len(nodes)} crossings has at most "
                         f"{3 * len(nodes) - 6} (3 x crossings - 6) when roads meet only at crossings")
    checked_roads = cast(list[Road], roads)
    meeting = _first_meeting(nodes, checked_roads, prefix)
    if meeting is not None:
        raise ValueError(f"{prefix}edges: roads {meeting[0]} and {meeting[1]} cross or touch away from a crossing "
                         "they share; split them at a crossing where they meet")
    parent = list(range(len(nodes)))

    def root(k: int) -> int:
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    for road in checked_roads:
        parent[root(road.a)] = root(road.b)
    used = sorted({end for road in checked_roads for end in (road.a, road.b)})
    apart = [k for k in used if root(k) != root(used[0])]
    if apart:
        raise ValueError(f"{prefix}edges: the roads are not all connected (crossing {apart[0]} cannot be reached "
                         f"from crossing {used[0]})")
    return nodes, checked_roads


def _pair(value: object, arg: str) -> tuple[float, float]:
    if isinstance(value, str | bytes) or not isinstance(value, Sequence | np.ndarray) or len(value) != 2:
        raise TypeError(f"{arg} must be (length, depth) in metres, not {shown(value)}")
    first, second = cast(Sequence[object], value)
    return (number(first, f"{arg}[0]", low=0.0, high=_MOST_SIZE, above=True),
            number(second, f"{arg}[1]", low=0.0, high=_MOST_SIZE, above=True))


def _bounds(value: object) -> tuple[float, float, float, float]:
    if isinstance(value, str | bytes) or not isinstance(value, Sequence | np.ndarray) or len(value) != 4:
        raise TypeError(f"bounds must be (x0, y0, x1, y1) in metres, not {shown(value)}")
    x0, y0, x1, y1 = (number(v, f"bounds[{k}]", low=-_MOST_COORD, high=_MOST_COORD)
                      for k, v in enumerate(cast(Sequence[object], value)))
    for low, high, axis in ((x0, x1, "x"), (y0, y1, "y")):
        if not 0.0 < high - low <= _MOST_SIZE:
            raise ValueError(f"bounds: {axis}1 must be over {axis}0 by at most {_MOST_SIZE:g} m, not {low:g} to {high:g}")
    return x0, y0, x1, y1


def _widths(value: object) -> dict[str, float]:
    if not isinstance(value, Mapping):
        raise TypeError(f"widths must be a dict of road class -> metres, not {shown(value)}")
    found: dict[str, float] = {}
    for klass, width in cast(Mapping[object, object], value).items():
        name = _klass(klass, "widths' road classes")
        found[name] = number(width, f"widths[{name!r}]", low=0.0, high=_MOST_SIZE, above=True)
    missing = [klass for klass in ("MAIN", "STREET") if klass not in found]
    if missing:
        raise ValueError(f"widths needs MAIN and STREET; it lacks {', '.join(missing)}")
    return found


def _too_many(count: float, what: str) -> ValueError:
    many = f"{count:.0f}" if count < 1e12 else "over a trillion"
    return ValueError(f"block: {what} make {many} crossings, over the {_MOST_NODES} a network may have")


def _grid(bounds: tuple[float, float, float, float], block: tuple[float, float], main_every: int,
          widths: Mapping[str, float], jitter: float, chance: random.Random) -> tuple[Floats, list[Road], int, int]:
    """A lattice of roads round and across the bounds, ``block`` apart (stretched to fit)."""
    x0, y0, x1, y1 = bounds
    lines = ((x1 - x0) / block[0] + 1.0) * ((y1 - y0) / block[1] + 1.0)  # inf for a block of a hair
    if lines > 2.0 * _MOST_NODES:
        raise _too_many(lines, f"{block[0]:g} x {block[1]:g} m blocks over the bounds")
    across, up = max(1, round((x1 - x0) / block[0])), max(1, round((y1 - y0) / block[1]))
    if (across + 1) * (up + 1) > _MOST_NODES:
        raise _too_many((across + 1) * (up + 1), f"{block[0]:g} x {block[1]:g} m blocks over the bounds")
    xs, ys = np.meshgrid(np.linspace(x0, x1, across + 1), np.linspace(y0, y1, up + 1))
    if jitter > 0.0:  # a crossing on the bounds moves only along them
        shift = np.random.default_rng(chance.getrandbits(64)).uniform(-jitter, jitter, (up + 1, across + 1, 2))
        shift[:, :, 0] *= (x1 - x0) / across
        shift[:, :, 1] *= (y1 - y0) / up
        shift[:, [0, -1], 0] = 0.0
        shift[[0, -1], :, 1] = 0.0
        xs, ys = xs + shift[:, :, 0], ys + shift[:, :, 1]
    nodes = np.column_stack([xs.ravel(), ys.ravel()])

    def road(a: int, b: int, line: int) -> Road:
        klass = "MAIN" if line % main_every == 0 else "STREET"
        return Road(a, b, widths[klass], klass)

    roads = [road(j * (across + 1) + i, j * (across + 1) + i + 1, j) for j in range(up + 1) for i in range(across)]
    roads += [road(j * (across + 1) + i, (j + 1) * (across + 1) + i, i) for i in range(across + 1) for j in range(up)]
    return nodes, roads, across, up


class _Growth:
    """An ORGANIC network as it grows: its crossings, the roads round each, and where they lie."""

    def __init__(self) -> None:
        self.xy: list[tuple[float, float]] = []
        self.around: list[list[tuple[float, int]]] = []  # each crossing's roads, (heading, other crossing), by heading
        self.klass: dict[tuple[int, int], str] = {}  # each road (lower crossing first) and its class
        self.node_cells: dict[tuple[int, int], list[int]] = {}
        self.road_cells: dict[tuple[int, int], set[tuple[int, int]]] = {}

    @staticmethod
    def _cells(x0: float, y0: float, x1: float, y1: float) -> list[tuple[int, int]]:
        i0, i1 = math.floor(min(x0, x1) / _CELL), math.floor(max(x0, x1) / _CELL)
        j0, j1 = math.floor(min(y0, y1) / _CELL), math.floor(max(y0, y1) / _CELL)
        return [(i, j) for i in range(i0, i1 + 1) for j in range(j0, j1 + 1)]

    def add_node(self, x: float, y: float) -> int:
        self.xy.append((x, y))
        self.around.append([])
        self.node_cells.setdefault((math.floor(x / _CELL), math.floor(y / _CELL)), []).append(len(self.xy) - 1)
        return len(self.xy) - 1

    def drop_last_node(self) -> None:
        x, y = self.xy.pop()
        _ = self.around.pop()
        _ = self.node_cells[(math.floor(x / _CELL), math.floor(y / _CELL))].pop()

    def heading(self, a: int, b: int) -> float:
        (ax, ay), (bx, by) = self.xy[a], self.xy[b]
        return math.atan2(by - ay, bx - ax)

    def add_road(self, a: int, b: int, klass: str) -> None:
        key = (min(a, b), max(a, b))
        self.klass[key] = klass
        bisect.insort(self.around[a], (self.heading(a, b), b))
        bisect.insort(self.around[b], (self.heading(b, a), a))
        (ax, ay), (bx, by) = self.xy[a], self.xy[b]
        for cell in self._cells(ax, ay, bx, by):
            self.road_cells.setdefault(cell, set()).add(key)

    def drop_road(self, a: int, b: int) -> str:
        key = (min(a, b), max(a, b))
        klass = self.klass.pop(key)
        self.around[a] = [entry for entry in self.around[a] if entry[1] != b]
        self.around[b] = [entry for entry in self.around[b] if entry[1] != a]
        (ax, ay), (bx, by) = self.xy[a], self.xy[b]
        for cell in self._cells(ax, ay, bx, by):
            self.road_cells[cell].discard(key)
        return klass

    def roads_near(self, x0: float, y0: float, x1: float, y1: float, reach: float) -> set[tuple[int, int]]:
        found: set[tuple[int, int]] = set()
        for cell in self._cells(min(x0, x1) - reach, min(y0, y1) - reach, max(x0, x1) + reach, max(y0, y1) + reach):
            found |= self.road_cells.get(cell, set())
        return found

    def nodes_near(self, x0: float, y0: float, x1: float, y1: float, reach: float) -> list[int]:
        cells = self._cells(min(x0, x1) - reach, min(y0, y1) - reach, max(x0, x1) + reach, max(y0, y1) + reach)
        return [k for cell in cells for k in self.node_cells.get(cell, ())]

    def neighbours(self, k: int) -> set[int]:
        return {other for _heading, other in self.around[k]}

    def face(self, here: int, there: int) -> float:
        """The signed area of the face on the left of the road ``here`` to ``there``: over 0 for a
        block (walked counter-clockwise), under 0 for the outside; inf past ``_MOST_WALK`` sides."""
        start = (here, there)
        ox, oy = self.xy[here]
        twice = 0.0
        for _ in range(_MOST_WALK):
            (x0, y0), (x1, y1) = self.xy[here], self.xy[there]
            twice += (x0 - ox) * (y1 - oy) - (x1 - ox) * (y0 - oy)
            around = self.around[there]
            place = next(k for k, (_heading, other) in enumerate(around) if other == here)
            here, there = there, around[place - 1][1]  # turn as far right as the roads allow
            if (here, there) == start:
                return twice / 2.0
        return math.inf


def _apart(h: float, other: float) -> float:
    """The angle between two headings, 0 to pi."""
    turn = abs(h - other) % (2.0 * math.pi)
    return min(turn, 2.0 * math.pi - turn)


def _to_segment(px: float, py: float, a: tuple[float, float], b: tuple[float, float]) -> tuple[float, float, float]:
    """A point's distance to segment ab, and the nearest point on it."""
    (ax, ay), (bx, by) = a, b
    ex, ey = bx - ax, by - ay
    t = min(max(((px - ax) * ex + (py - ay) * ey) / (ex * ex + ey * ey), 0.0), 1.0)
    nx, ny = ax + t * ex, ay + t * ey
    return math.hypot(px - nx, py - ny), nx, ny


def _ray_hit(px: float, py: float, dx: float, dy: float, reach: float, a: tuple[float, float],
             b: tuple[float, float]) -> float | None:
    """How far the ray from (px, py) along the unit (dx, dy) runs, up to ``reach``, before it meets
    segment ab (its ends included); None if it does not."""
    (ax, ay), (bx, by) = a, b
    ex, ey = bx - ax, by - ay
    across = dx * ey - dy * ex
    if abs(across) < 1e-12:  # parallel: the clearance keeps such roads apart
        return None
    wx, wy = ax - px, ay - py
    t = (wx * ey - wy * ex) / across
    s = (wx * dy - wy * dx) / across
    if 0.0 < t <= reach and -1e-9 <= s <= 1.0 + 1e-9:
        return t
    return None


def _touch(p: tuple[float, float], q: tuple[float, float], a: tuple[float, float], b: tuple[float, float]) -> bool:
    """Whether segments pq and ab cross or touch."""

    def side(o: tuple[float, float], m: tuple[float, float], n: tuple[float, float]) -> float:
        return (m[0] - o[0]) * (n[1] - o[1]) - (m[1] - o[1]) * (n[0] - o[0])

    if side(a, b, p) * side(a, b, q) < 0.0 and side(p, q, a) * side(p, q, b) < 0.0:
        return True
    return min(_to_segment(*p, a, b)[0], _to_segment(*q, a, b)[0], _to_segment(*a, p, q)[0],
               _to_segment(*b, p, q)[0]) < _LEAST


def _ground(field: Heightfield) -> Callable[[float, float], float]:
    """The height at a world point: ``field``'s (centred on the origin, edges held), bilinear."""
    data = field.data
    east, north = field.extent
    size, columns, rows = field.cell_size, field.width, field.height

    def at(x: float, y: float) -> float:
        c = min(max((x + east / 2.0) / size, 0.0), columns - 1.0)
        r = min(max((y + north / 2.0) / size, 0.0), rows - 1.0)
        c0, r0 = min(int(c), columns - 2), min(int(r), rows - 2)
        fc, fr = c - c0, r - r0
        low = float(data[r0, c0]) * (1.0 - fc) + float(data[r0, c0 + 1]) * fc
        high = float(data[r0 + 1, c0]) * (1.0 - fc) + float(data[r0 + 1, c0 + 1]) * fc
        return low * (1.0 - fr) + high * fr

    return at


def _steer(start: tuple[float, float], heading: float, length: float,
           ground: Callable[[float, float], float] | None) -> float:
    """``heading``, or on the ground the first of it and turns from it (``_STEER``) that climbs
    under ``_GRADE`` over ``length``, else the one that climbs least."""
    if ground is None:
        return heading
    px, py = start
    z = ground(px, py)
    best, least = heading, math.inf
    for turn in _STEER:
        h = heading + turn
        grade = abs(ground(px + math.cos(h) * length, py + math.sin(h) * length) - z) / length
        if grade < _GRADE:
            return h
        if grade < least:
            best, least = h, grade
    return best


def _step(g: _Growth, u: int, heading: float, length: float, klass: str,
          bounds: tuple[float, float, float, float]) -> tuple[int, bool] | None:
    """
    One step of ORGANIC road from crossing ``u``: to its end, or to the road it meets or ends within
    ``_SNAP`` of (a T; an X at a crossing), cut short at the bounds. The crossing it reaches and
    whether the road goes on from it; None, building nothing, where the road would come under
    ``_LEAST_TURN`` to another at a crossing, closer than ``_LEAST_ROAD`` to a crossing it does not
    join, be shorter than that, cross a road or close a block under ``_LEAST_BLOCK``.
    """
    x0, y0, x1, y1 = bounds
    px, py = g.xy[u]
    dx, dy = math.cos(heading), math.sin(heading)
    edge = min((x1 - px) / dx if dx > 1e-12 else (x0 - px) / dx if dx < -1e-12 else math.inf,
               (y1 - py) / dy if dy > 1e-12 else (y0 - py) / dy if dy < -1e-12 else math.inf)
    reach = min(length + _SNAP, edge)
    ends = (px, py, px + dx * reach, py + dy * reach)
    hit, met = math.inf, None
    for road in g.roads_near(*ends, 0.0):
        if u not in road:
            found = _ray_hit(px, py, dx, dy, reach, g.xy[road[0]], g.xy[road[1]])
            if found is not None and found < hit:
                hit, met = found, road
    node: int | None = None  # the crossing it joins
    split: tuple[int, int] | None = None  # or the road it meets, at (qx, qy)
    if met is not None:
        qx, qy, split = px + dx * hit, py + dy * hit, met
    elif edge <= length:  # on the bounds, exactly
        qx, qy = min(max(px + dx * edge, x0), x1), min(max(py + dy * edge, y0), y1)
    else:
        qx, qy = px + dx * length, py + dy * length
        near = [(math.hypot(g.xy[k][0] - qx, g.xy[k][1] - qy), k) for k in g.nodes_near(qx, qy, qx, qy, _SNAP) if k != u]
        near = [entry for entry in near if entry[0] <= _SNAP]
        if near:
            node = min(near)[1]
        else:
            best = (math.inf, qx, qy)
            for road in g.roads_near(qx, qy, qx, qy, _SNAP):
                if u not in road:
                    found = _to_segment(qx, qy, g.xy[road[0]], g.xy[road[1]])
                    if found[0] <= _SNAP and found < best:
                        best, split = found, road
            if split is not None:
                qx, qy = best[1], best[2]
    if split is not None:  # a meeting near one of the road's ends joins that crossing instead
        a, b = split
        for end in (a, b):
            if math.hypot(g.xy[end][0] - qx, g.xy[end][1] - qy) < _LEAST_ROAD:
                node, split = end, None
                break
    if node is not None:
        if node in g.neighbours(u) or len(g.around[node]) >= 4:
            return None
        qx, qy = g.xy[node]
    run = math.hypot(qx - px, qy - py)
    if run < _LEAST_ROAD or len(g.around[u]) >= 4:
        return None
    way = math.atan2(qy - py, qx - px)
    if any(_apart(way, h) < _LEAST_TURN for h, _other in g.around[u]):
        return None
    back = way + math.pi
    if node is not None and any(_apart(back, h) < _LEAST_TURN for h, _other in g.around[node]):
        return None
    if split is not None:
        along = g.heading(*split)
        if _apart(back, along) < _LEAST_TURN or _apart(back, along + math.pi) < _LEAST_TURN:
            return None
    # Nothing crossed, and every crossing it does not join kept at a distance.
    related = {u, *g.neighbours(u)}
    if node is not None:
        related |= {node, *g.neighbours(node)}
    if split is not None:
        related |= set(split)
    p, q = (px, py), (qx, qy)
    for road in g.roads_near(px, py, qx, qy, 0.0):
        if u in road or (node is not None and node in road) or road == split:
            continue
        if _touch(p, q, g.xy[road[0]], g.xy[road[1]]):
            return None
    for k in g.nodes_near(px, py, qx, qy, _LEAST_ROAD):
        if k not in related and _to_segment(*g.xy[k], p, q)[0] < _LEAST_ROAD:
            return None
    # Build it, and take it down again if it closes a block too small.
    kept = ""
    if split is not None:
        kept = g.drop_road(*split)
        reached = g.add_node(qx, qy)
        g.add_road(split[0], reached, kept)
        g.add_road(reached, split[1], kept)
    elif node is not None:
        reached = node
    else:
        reached = g.add_node(qx, qy)
    g.add_road(u, reached, klass)
    if node is None and split is None:
        return reached, edge > length
    if any(0.0 < g.face(*side) < _LEAST_BLOCK for side in ((u, reached), (reached, u))):
        _ = g.drop_road(u, reached)
        if split is not None:
            _ = g.drop_road(split[0], reached)
            _ = g.drop_road(reached, split[1])
            g.drop_last_node()
            g.add_road(split[0], split[1], kept)
        return None
    return reached, False


def _grow(bounds: tuple[float, float, float, float], widths: Mapping[str, float], chance: random.Random,
          ground: Callable[[float, float], float] | None) -> tuple[Floats, list[Road]]:
    """An ORGANIC network grown from the bounds' centre (``road_network``)."""
    x0, y0, x1, y1 = bounds
    g = _Growth()
    centre = g.add_node((x0 + x1) / 2.0, (y0 + y1) / 2.0)
    order = itertools.count()
    tips: list[tuple[float, int, int, float, str]] = []  # (how far grown, order, crossing, heading, class)
    first = chance.uniform(0.0, 2.0 * math.pi)
    for k in range(_SEEDS):
        heading = first + 2.0 * math.pi * k / _SEEDS + chance.uniform(-_TURN, _TURN)
        heapq.heappush(tips, (0.0, next(order), centre, heading, "MAIN"))
    while tips:
        grown, _order, u, heading, klass = heapq.heappop(tips)
        made: tuple[int, bool] | None = None
        length, aim = 0.0, heading
        for attempt in range(_TRIES):  # a refused step tries again, turning further
            length = chance.uniform(*_STEP)
            aim = _steer(g.xy[u], heading + chance.uniform(-_TURN, _TURN) * (1 + 2 * attempt), length, ground)
            made = _step(g, u, aim, length, klass, bounds)
            if made is not None:
                break
        if made is None or not made[1]:
            continue
        heading = aim
        if len(g.xy) > _MOST_NODES:
            raise ValueError(f"bounds: an ORGANIC network over them grows over the {_MOST_NODES} crossings a network "
                             "may have")
        heapq.heappush(tips, (grown + length, next(order), made[0], heading, klass))
        if chance.random() < _BRANCH:
            side = chance.choice((-1.0, 1.0))
            heapq.heappush(tips, (grown + length, next(order), made[0], heading + side * chance.uniform(*_BRANCH_TURN),
                                  "STREET"))
    nodes = np.array(g.xy, dtype=np.float64)
    roads = [Road(a, b, widths[klass], klass) for (a, b), klass in sorted(g.klass.items())]
    return nodes, roads


def _radial(bounds: tuple[float, float, float, float], ring: float, main_every: int, widths: Mapping[str, float],
            jitter: float, chance: random.Random) -> tuple[Floats, list[Road]]:
    """Rings every ``ring`` metres round the bounds' centre, through ``_SPOKES`` spokes."""
    x0, y0, x1, y1 = bounds
    reach = min(x1 - x0, y1 - y0) / 2.0
    if 1.0 + _SPOKES * reach / ring > 2.0 * _MOST_NODES:  # inf for rings a hair apart
        raise _too_many(1.0 + _SPOKES * reach / ring, f"rings {ring:g} m apart")
    rings = math.floor(reach / ring + 1e-9)
    if rings < 1:
        raise ValueError(f"block: a RADIAL network's first ring, {ring:g} m out, does not fit in bounds "
                         f"{x1 - x0:g} x {y1 - y0:g} m")
    if 1 + _SPOKES * rings > _MOST_NODES:
        raise _too_many(1 + _SPOKES * rings, f"rings {ring:g} m apart")
    radii = np.repeat(ring * np.arange(1, rings + 1, dtype=np.float64), _SPOKES)
    if jitter > 0.0:  # in or out only: a ring's crossings stay between its neighbours'
        radii += np.random.default_rng(chance.getrandbits(64)).uniform(-jitter, jitter, len(radii)) * ring
    angles = np.tile(2.0 * math.pi * np.arange(_SPOKES) / _SPOKES, rings)
    centre = np.array([(x0 + x1) / 2.0, (y0 + y1) / 2.0])
    nodes = np.vstack([centre, centre + radii[:, None] * np.column_stack([np.cos(angles), np.sin(angles)])])

    def node(k: int, s: int) -> int:  # ring k (from 1), spoke s
        return 1 + (k - 1) * _SPOKES + s % _SPOKES

    main = widths["MAIN"]
    roads = [Road(0 if k == 1 else node(k - 1, s), node(k, s), main, "MAIN")
             for s in range(_SPOKES) for k in range(1, rings + 1)]
    for k in range(1, rings + 1):
        klass = "MAIN" if k % main_every == 0 else "STREET"
        roads += [Road(node(k, s), node(k, s + 1), widths[klass], klass) for s in range(_SPOKES)]
    return nodes, roads


def road_network(bounds: tuple[float, float, float, float], *, kind: str = "GRID",
                 block: tuple[float, float] = (80.0, 60.0), main_every: int = 3,
                 widths: Mapping[str, float] = ROAD_WIDTHS, jitter: float = 0.0, seed: int = 0,
                 heightfield: Heightfield | None = None) -> RoadGraph:
    """
    A road network over ``bounds``.

    - ``GRID``: a lattice of roads ``block`` apart between centrelines (stretched to fit the bounds
      exactly), round the bounds' edges and across them; every ``main_every``-th line counting
      from the left and the bottom is ``MAIN``, the others ``STREET``.
    - ``RADIAL``: rings round the bounds' centre every ``block[0]`` metres, as many as fit inside
      them, through 8 spokes (each ring an octagon), and the spokes from the centre to the outer
      ring. Spokes are ``MAIN``, so is every ``main_every``-th ring; the others are ``STREET``.
    - ``ORGANIC``: streets grown from the bounds' centre. Four ``MAIN`` seed roads extend in steps
      of 20 to 40 m, each step turning at random by up to 12 degrees, and on a ``heightfield``
      taking the first of straight on and turns of 15 and 30 degrees either way that climbs under
      8 % (else the gentlest); at each step a road branches with a chance of 0.15, a ``STREET``
      turning 60 to 120 degrees off it. A road ending within 15 m of another joins it, in a T (or
      an X at a crossing). No two roads meet at under 30 degrees, a crossing joins four at most,
      a road keeps 10 m from crossings it does not join, and a road that would close a block under
      1,500 m2 is not built; a step refused tries twice more, turning further. Growth stops at the
      bounds and where no road can be built, so some roads end without joining; on steep ground the
      streets keep to the contours and spread slowly across them. ``block``, ``main_every`` and
      ``jitter`` do not apply.

    :param bounds: ``(x0, y0, x1, y1)`` in metres; each side over 0 and at most 100 km.
    :param kind: One of ``ROAD_KINDS``.
    :param block: A block's length and depth in metres, centreline to centreline.
    :param main_every: Every this many lines (or rings) is ``MAIN``, from 1 (all of them).
    :param widths: Each road class's width in metres; needs ``MAIN`` and ``STREET``.
    :param jitter: Moves each crossing at random by up to this share of a block, from 0 to 0.25;
        crossings on the bounds move only along them, RADIAL's only in or out.
    :param seed: Picks the jitter and ORGANIC's growth; the same seed gives the same network.
    :param heightfield: The ground ORGANIC roads follow (``terrain.Heightfield``, centred on the
        origin, as ``conform_terrain`` takes it); None is flat. Only for ORGANIC.
    :return: The network, its roads all connected and meeting only at crossings.
    :raises TypeError: For an argument of the wrong type.
    :raises ValueError: For an unknown kind, bounds out of order, a width or block not over 0, a
        jitter out of range, over 100,000 crossings, a RADIAL network with no room for a ring, an
        ORGANIC one in bounds under 80 m a side or over 100 km2, or a heightfield for a kind other
        than ORGANIC.
    """
    area = _bounds(bounds)
    shape = choice(kind, "kind", ROAD_KINDS)
    size = _pair(block, "block")
    every = whole(main_every, "main_every", low=1)
    sizes = _widths(widths)
    shift = number(jitter, "jitter", low=0.0, high=_MOST_JITTER)
    chance = random.Random(whole(seed, "seed", low=-(2**63), high=2**63 - 1))
    if heightfield is not None and not isinstance(cast(object, heightfield), Heightfield):
        raise TypeError(f"heightfield must be a terrain.Heightfield or None, not {shown(heightfield)}")
    if heightfield is not None and shape != "ORGANIC":
        raise ValueError(f"heightfield: only ORGANIC roads follow the ground, not {shape}")
    if shape == "RADIAL":
        nodes, roads = _radial(area, size[0], every, sizes, shift, chance)
    elif shape == "GRID":
        nodes, roads, _across, _up = _grid(area, size, every, sizes, shift, chance)
    else:
        x0, y0, x1, y1 = area
        if min(x1 - x0, y1 - y0) < _LEAST_ORGANIC:
            raise ValueError(f"bounds: an ORGANIC network needs {_LEAST_ORGANIC:g} m a side for its first steps, "
                             f"not {x1 - x0:g} x {y1 - y0:g} m")
        if (x1 - x0) * (y1 - y0) > _MOST_ORGANIC:
            raise ValueError(f"bounds: an ORGANIC network over {(x1 - x0) * (y1 - y0) / 1e6:g} km2 would grow over "
                             f"the {_MOST_NODES} crossings a network may have; at most {_MOST_ORGANIC / 1e6:g} km2")
        nodes, roads = _grow(area, sizes, chance, None if heightfield is None else _ground(heightfield))
    return RoadGraph(nodes, roads)
