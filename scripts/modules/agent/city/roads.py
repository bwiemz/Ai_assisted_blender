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

Floats = npt.NDArray[np.float64]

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


def _distance(p: Sequence[float], a: Sequence[float], b: Sequence[float]) -> float:
    """Point p's distance to segment ab."""
    dx, dy = b[0] - a[0], b[1] - a[1]
    t = ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / (dx * dx + dy * dy)
    t = min(1.0, max(0.0, t))
    return math.hypot(p[0] - a[0] - t * dx, p[1] - a[1] - t * dy)


def _side(p: Sequence[float], q: Sequence[float], r: Sequence[float]) -> float:
    return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])


def _meet(xy: list[list[float]], one: Road, other: Road) -> bool:
    """Whether two roads touch anywhere but at a crossing they share."""
    p, q, r, s = xy[one.a], xy[one.b], xy[other.a], xy[other.b]
    shared = {one.a, one.b} & {other.a, other.b}
    if shared:  # they meet at it; they must not run along each other from there
        far_one = q if one.a in shared else p
        far_other = s if other.a in shared else r
        return _distance(far_one, r, s) < _LEAST or _distance(far_other, p, q) < _LEAST
    if _side(r, s, p) * _side(r, s, q) < 0.0 and _side(p, q, r) * _side(p, q, s) < 0.0:
        return True
    return min(_distance(p, r, s), _distance(q, r, s), _distance(r, p, q), _distance(s, p, q)) < _LEAST


def _first_meeting(nodes: Floats, roads: Sequence[Road]) -> tuple[int, int] | None:
    """The first two roads that meet away from a crossing they share (``_meet``), else None."""
    ends_a = nodes[[road.a for road in roads]]
    ends_b = nodes[[road.b for road in roads]]
    low = np.minimum(ends_a, ends_b) - _LEAST
    high = np.maximum(ends_a, ends_b) + _LEAST
    size = max(float(np.median(np.linalg.norm(ends_b - ends_a, axis=1))), 1e-3)
    while True:  # a grid of cells no road spans too many of
        first, last = np.floor(low / size).astype(np.int64), np.floor(high / size).astype(np.int64)
        if int(np.prod(last - first + 1, axis=1).sum()) <= 16 * len(roads) + 1024:
            break
        size *= 2.0
    cells: dict[tuple[int, int], list[int]] = {}
    for k, ((x0, y0), (x1, y1)) in enumerate(zip(first.tolist(), last.tolist(), strict=True)):
        for cx in range(x0, x1 + 1):
            for cy in range(y0, y1 + 1):
                cells.setdefault((cx, cy), []).append(k)
    xy = nodes.tolist()
    tried: set[tuple[int, int]] = set()
    found: tuple[int, int] | None = None
    for members in cells.values():
        for i, one in enumerate(members):
            for other in members[i + 1:]:
                if (one, other) in tried:
                    continue
                tried.add((one, other))
                if _meet(xy, roads[one], roads[other]) and (found is None or (one, other) < found):
                    found = (one, other)
    return found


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
    checked_roads = cast(list[Road], roads)
    meeting = _first_meeting(nodes, checked_roads)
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


def _too_many(count: int, what: str) -> ValueError:
    return ValueError(f"block: {what} make {count} crossings, over the {_MOST_NODES} a network may have")


def _grid(bounds: tuple[float, float, float, float], block: tuple[float, float], main_every: int,
          widths: Mapping[str, float], jitter: float, chance: random.Random) -> tuple[Floats, list[Road], int, int]:
    """A lattice of roads round and across the bounds, ``block`` apart (stretched to fit)."""
    x0, y0, x1, y1 = bounds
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
