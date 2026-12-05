# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Road networks: crossings joined by roads, each of a class (``MAIN``, ``STREET``, ``ALLEY`` or your
own) and a width, as a planar graph (``RoadGraph``) a city is laid out from. ``road_network`` makes
one as a grid, as rings and spokes, or as an organic grid; ``RoadGraph.to_dict`` and ``from_dict``
keep one as JSON.
"""

from __future__ import annotations

__all__ = ("ROAD_KINDS", "ROAD_WIDTHS", "Road", "RoadGraph", "road_network")

import math
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, cast

import numpy as np
import numpy.typing as npt

from .._numbers import number, shown, whole
from .._result import returns
from ..shapes.core import choice, points
from ._near import near_pairs, turns

Floats = npt.NDArray[np.float64]
Ints = npt.NDArray[np.int64]
Bools = npt.NDArray[np.bool_]

#: The ways ``road_network`` lays roads out.
ROAD_KINDS: tuple[str, ...] = ("GRID", "RADIAL", "ORGANIC")
#: Each road class's width in metres, kerb to kerb, unless ``road_network`` is given others.
ROAD_WIDTHS: dict[str, float] = {"MAIN": 16.0, "STREET": 10.0, "ALLEY": 5.0}

_SPOKES = 8
_REMOVED = 0.2  # the share of an ORGANIC grid's inner roads taken out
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


def _organic(roads: list[Road], across: int, up: int, chance: random.Random) -> list[Road]:
    """
    ``roads`` (``_grid``'s) with a share of the inner ones taken out at random: only a road
    whose two blocks share nothing but it, so every block stays one simple outline and the
    network stays connected.
    """
    columns = across + 1
    corners = [{j * columns + i, j * columns + i + 1, (j + 1) * columns + i + 1, (j + 1) * columns + i}
               for j in range(up) for i in range(across)]
    owner = list(range(len(corners)))

    def root(k: int) -> int:
        while owner[k] != k:
            owner[k] = owner[owner[k]]
            k = owner[k]
        return k

    inner: list[tuple[int, int, int]] = []  # road, the block on each side
    level = (up + 1) * across  # _grid's horizontal roads come first
    for j in range(1, up):
        inner += [(j * across + i, (j - 1) * across + i, j * across + i) for i in range(across)]
    for i in range(1, across):
        inner += [(level + i * up + j, j * across + i - 1, j * across + i) for j in range(up)]
    chance.shuffle(inner)
    removed: set[int] = set()
    for k, first, second in inner:
        if len(removed) >= round(_REMOVED * len(inner)):
            break
        one, other = root(first), root(second)
        if one == other or corners[one] & corners[other] != {roads[k].a, roads[k].b}:
            continue
        owner[other] = one
        corners[one] |= corners[other]
        removed.add(k)
    return [road for k, road in enumerate(roads) if k not in removed]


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
                 widths: Mapping[str, float] = ROAD_WIDTHS, jitter: float = 0.0, seed: int = 0) -> RoadGraph:
    """
    A road network over ``bounds``.

    - ``GRID``: a lattice of roads ``block`` apart between centrelines (stretched to fit the bounds
      exactly), round the bounds' edges and across them; every ``main_every``-th line counting
      from the left and the bottom is ``MAIN``, the others ``STREET``.
    - ``RADIAL``: rings round the bounds' centre every ``block[0]`` metres, as many as fit inside
      them, through 8 spokes (each ring an octagon), and the spokes from the centre to the outer
      ring. Spokes are ``MAIN``, so is every ``main_every``-th ring; the others are ``STREET``.
    - ``ORGANIC``: a ``GRID`` with a fifth of its inner roads taken out at random, merging their
      blocks into larger, irregular ones; a road is kept where taking it out would leave a block
      that is not one simple outline, so the network stays connected.

    :param bounds: ``(x0, y0, x1, y1)`` in metres; each side over 0 and at most 100 km.
    :param kind: One of ``ROAD_KINDS``.
    :param block: A block's length and depth in metres, centreline to centreline.
    :param main_every: Every this many lines (or rings) is ``MAIN``, from 1 (all of them).
    :param widths: Each road class's width in metres; needs ``MAIN`` and ``STREET``.
    :param jitter: Moves each crossing at random by up to this share of a block, from 0 to 0.25;
        crossings on the bounds move only along them, RADIAL's only in or out.
    :param seed: Picks the jitter and ORGANIC's roads; the same seed gives the same network.
    :return: The network, its roads all connected and meeting only at crossings.
    :raises TypeError: For an argument of the wrong type.
    :raises ValueError: For an unknown kind, bounds out of order, a width or block not over 0, a
        jitter out of range, over 100,000 crossings, or a RADIAL network with no room for a ring.
    """
    area = _bounds(bounds)
    shape = choice(kind, "kind", ROAD_KINDS)
    size = _pair(block, "block")
    every = whole(main_every, "main_every", low=1)
    sizes = _widths(widths)
    shift = number(jitter, "jitter", low=0.0, high=_MOST_JITTER)
    chance = random.Random(whole(seed, "seed", low=-(2**63), high=2**63 - 1))
    if shape == "RADIAL":
        nodes, roads = _radial(area, size[0], every, sizes, shift, chance)
    else:
        nodes, roads, across, up = _grid(area, size, every, sizes, shift, chance)
        if shape == "ORGANIC":
            roads = _organic(roads, across, up, chance)
    return RoadGraph(nodes, roads)
