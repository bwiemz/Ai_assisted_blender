# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
A city's ground: the blocks between a road network's roads (``blocks``) and the lots a block is cut
into (``lots``).
"""

from __future__ import annotations

__all__ = ("blocks", "lots")

import math
import random
from collections.abc import Sequence

import numpy as np
import numpy.typing as npt

from .._numbers import number, whole
from ..building._plan import footprint
from .roads import Road, RoadGraph, checked

Floats = npt.NDArray[np.float64]
Bools = npt.NDArray[np.bool_]

_CUT = 1.5  # a lot over this many times its frontage (or depth) is cut in two
_SWAY = 0.1  # a cut lands up to this share of the lot either side of its middle
_MOST_LOTS = 100_000
_MOST_SIZE = 100_000.0  # metres


def _area(poly: Floats) -> float:
    x, y = poly[:, 0], poly[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def _faces(nodes: Floats, roads: Sequence[Road]) -> list[tuple[list[int], list[int]]]:
    """
    The graph's bounded faces, counter-clockwise: each its crossings and the road along each side
    (side k runs from crossing k).
    """
    links: list[list[tuple[float, int, int]]] = [[] for _ in range(len(nodes))]  # angle, other crossing, road
    for k, road in enumerate(roads):
        dx, dy = (nodes[road.b] - nodes[road.a]).tolist()
        links[road.a].append((math.atan2(dy, dx), road.b, k))
        links[road.b].append((math.atan2(-dy, -dx), road.a, k))
    at: dict[tuple[int, int], int] = {}  # (crossing, other) -> the other's place round the crossing
    for node, around in enumerate(links):
        around.sort()
        for place, (_angle, other, _road) in enumerate(around):
            at[(node, other)] = place
    seen: set[tuple[int, int]] = set()
    found: list[tuple[list[int], list[int]]] = []
    for k, road in enumerate(roads):
        for start in ((road.a, road.b), (road.b, road.a)):
            if start in seen:
                continue
            corners: list[int] = []
            sides: list[int] = []
            here, there, along = start[0], start[1], k
            while (here, there) not in seen:  # keep the face on the left: turn as far right as the roads allow
                seen.add((here, there))
                corners.append(here)
                sides.append(along)
                around = links[there]
                _angle, onward, along = around[(at[(there, here)] - 1) % len(around)]
                here, there = there, onward
            if _area(nodes[corners]) > 1e-9:  # the outer face runs clockwise
                found.append((corners, sides))
    return found


def _simple(poly: Floats) -> bool:
    """Whether no two sides of an outline cross (sides that share a corner are not compared)."""
    a, b = poly[:, None, :], np.roll(poly, -1, axis=0)[:, None, :]
    c, d = poly[None], np.roll(poly, -1, axis=0)[None]

    def side(p: Floats, q: Floats, r: Floats) -> Floats:
        return (q[..., 0] - p[..., 0]) * (r[..., 1] - p[..., 1]) - (q[..., 1] - p[..., 1]) * (r[..., 0] - p[..., 0])

    crossing = (side(c, d, a) * side(c, d, b) < 0.0) & (side(a, b, c) * side(a, b, d) < 0.0)
    apart = np.abs(np.subtract.outer(np.arange(len(poly)), np.arange(len(poly))))
    return not bool((crossing & (apart > 1) & (apart < len(poly) - 1)).any())


def _inset(poly: Floats, distances: Floats) -> Floats | None:
    """
    A counter-clockwise outline with side k moved in by ``distances[k]``, its corners where the
    moved sides meet; None when a side vanishes or turns round (no room left).
    """
    count = len(poly)
    along = np.roll(poly, -1, axis=0) - poly
    along /= np.linalg.norm(along, axis=1)[:, None]
    inward = np.column_stack([-along[:, 1], along[:, 0]])
    made: list[Floats] = []
    sides: list[int] = []  # the side each new corner starts, -1 for a step between two
    for k in range(count):
        before, after = k - 1, k
        turn = float(along[before, 0] * along[after, 1] - along[before, 1] * along[after, 0])
        first = poly[k] + distances[before] * inward[before]
        if abs(turn) < 1e-9:  # straight on (or straight back, round a dead end)
            second = poly[k] + distances[after] * inward[after]
            if float(np.linalg.norm(second - first)) > 1e-9:
                made.append(first)
                sides.append(-1)
            made.append(second)
        else:
            gap = first - (poly[k] + distances[after] * inward[after])
            reach = -float(gap[0] * along[after, 1] - gap[1] * along[after, 0]) / turn
            made.append(first + reach * along[before])
        sides.append(after)
    result = np.array(made)
    onward = np.roll(result, -1, axis=0) - result
    for side, step in zip(sides, onward, strict=True):
        if side >= 0 and float(step @ along[side]) <= 1e-9:
            return None
    if _area(result) <= 1e-9 or not _simple(result):
        return None
    return result


def blocks(graph: RoadGraph) -> list[Floats]:
    """
    The blocks between ``graph``'s roads: each bounded face of the planar graph as a
    counter-clockwise outline (N, 2), its sides moved in by half the width of the road along each,
    so a block's edge is the kerb. A face its roads leave no room in is left out.

    :param graph: A ``RoadGraph`` (``road_network``'s or ``RoadGraph.from_dict``'s).
    :return: The blocks, in metres.
    :raises TypeError: For a graph, crossing or road of the wrong type.
    :raises ValueError: For a graph ``RoadGraph.from_dict`` would refuse (roads crossing away from
        a crossing, unconnected roads, ...), naming ``graph.nodes`` or ``graph.edges``.
    """
    nodes, roads = checked(graph)
    return [block for _corners, _sides, block in faced_blocks(nodes, roads)]


def faced_blocks(nodes: Floats, roads: Sequence[Road]) -> list[tuple[list[int], list[int], Floats]]:
    """Each block (``blocks``) with the face it is cut from: the face's crossings and the road along each side."""
    half = np.array([road.width for road in roads]) / 2.0
    found: list[tuple[list[int], list[int], Floats]] = []
    for corners, sides in _faces(nodes, roads):
        block = _inset(nodes[corners], half[sides])
        if block is not None:
            found.append((corners, sides, block))
    return found


def inset(poly: Floats, distance: float) -> Floats | None:
    """A counter-clockwise outline moved in by ``distance`` on every side, corner for corner; None when no room is left."""
    return _inset(poly, np.full(len(poly), distance))


def _hull(poly: Floats) -> Floats:
    """The convex hull of an outline's corners, counter-clockwise (Andrew's monotone chain)."""
    ordered = sorted({(float(x), float(y)) for x, y in poly})

    def chain(corners: Sequence[tuple[float, float]]) -> list[tuple[float, float]]:
        kept: list[tuple[float, float]] = []
        for p in corners:
            while len(kept) >= 2 and ((kept[-1][0] - kept[-2][0]) * (p[1] - kept[-2][1])
                                      - (kept[-1][1] - kept[-2][1]) * (p[0] - kept[-2][0])) <= 0.0:
                _ = kept.pop()
            kept.append(p)
        return kept[:-1]

    return np.array(chain(ordered) + chain(ordered[::-1]))


def _box(poly: Floats) -> tuple[tuple[Floats, float, float], tuple[Floats, float, float]]:
    """An outline's smallest bounding rectangle: each of its two axes with the outline's extent along it."""
    hull = _hull(poly)
    sides = np.roll(hull, -1, axis=0) - hull
    lengths = np.linalg.norm(sides, axis=1)
    u = sides[lengths > 1e-12] / lengths[lengths > 1e-12, None]
    v = np.column_stack([-u[:, 1], u[:, 0]])
    on_u, on_v = hull @ u.T, hull @ v.T
    best = int(np.argmin(np.ptp(on_u, axis=0) * np.ptp(on_v, axis=0)))
    return ((u[best], float(on_u[:, best].min()), float(on_u[:, best].max())),
            (v[best], float(on_v[:, best].min()), float(on_v[:, best].max())))


def _cut(poly: Floats, kerb: Bools, axis: Floats, at: float) -> list[tuple[Floats, Bools]]:
    """
    A simple outline cut by the line where ``p . axis == at`` into its pieces (more than two
    where the line passes through a concave outline more than twice), each counter-clockwise like
    ``poly`` with its sides' ``kerb`` flags; the cut's sides are not kerb.
    """
    level = poly @ axis - at
    while float(np.abs(level).min()) < 1e-9:  # a corner on the line: move the line a hair
        at += 1e-6
        level = poly @ axis - at
    across = np.array([-axis[1], axis[0]])
    corners: list[Floats] = []
    flags: list[bool] = []
    place: list[float | None] = []  # how far along the cut each crossing point is; None for a corner
    count = len(poly)
    for k in range(count):
        corners.append(poly[k])
        flags.append(bool(kerb[k]))
        place.append(None)
        after = (k + 1) % count
        if level[k] * level[after] < 0.0:
            point = poly[k] + level[k] / (level[k] - level[after]) * (poly[after] - poly[k])
            corners.append(point)
            flags.append(bool(kerb[k]))
            place.append(float(point @ across))
    crossings = sorted((k for k, found in enumerate(place) if found is not None), key=lambda k: place[k] or 0.0)
    if not crossings:
        return [(poly, kerb)]
    partner: dict[int, int] = {}
    for first, second in zip(crossings[0::2], crossings[1::2], strict=True):  # the line's stretches inside
        partner[first], partner[second] = second, first
    total = len(corners)
    used = [False] * total
    pieces: list[tuple[Floats, Bools]] = []
    for start in range(total):
        if used[start] or place[start] is not None:
            continue
        points: list[Floats] = []
        kerbs: list[bool] = []
        k = start
        for _step in range(2 * total + 2):
            used[k] = True
            points.append(corners[k])
            if place[k] is None:
                kerbs.append(flags[k])
                k = (k + 1) % total
            else:  # along the cut to the other end of this stretch, then on round the outline
                other = partner[k]
                kerbs += [False, flags[other]]
                points.append(corners[other])
                k = (other + 1) % total
            if k == start:
                break
        else:
            raise RuntimeError("a cut piece's outline did not close")
        pieces.append((np.array(points), np.array(kerbs)))
    return pieces


def _fronts(poly: Floats, kerb: Bools, frontage: float) -> bool:
    """Whether a piece keeps a stretch of kerb worth a lot: a quarter of the frontage."""
    lengths = np.linalg.norm(np.roll(poly, -1, axis=0) - poly, axis=1)
    return float(lengths[kerb].sum()) >= 0.25 * frontage


def _split(poly: Floats, kerb: Bools, frontage: float, depth: float,
           chance: random.Random) -> list[tuple[Floats, Bools]] | None:
    """
    A piece cut in two across its longer excess (its width along the kerb over ``frontage``, or
    its depth over ``depth``), if over ``_CUT`` times; None when it is a lot (or no cut keeps both
    halves on the kerb).
    """
    u, v = _box(poly)
    sides = (np.roll(poly, -1, axis=0) - poly)[kerb]
    facing = float(np.abs(sides @ u[0]).sum()) >= float(np.abs(sides @ v[0]).sum())
    along, back = (u, v) if facing else (v, u)  # along the kerb (cut to narrow the lot), and into the block
    sway = chance.uniform(-_SWAY, _SWAY)
    excesses = ((along[2] - along[1]) / frontage, (back[2] - back[1]) / depth)
    for excess, (axis, low, high) in sorted(zip(excesses, (along, back), strict=True), key=lambda pair: -pair[0]):
        if excess <= _CUT:
            break
        pieces = _cut(poly, kerb, axis, low + (high - low) * (0.5 + sway))
        if len(pieces) > 1 and all(_area(p) > 1e-9 and _fronts(p, k, frontage) for p, k in pieces):
            return pieces
    return None


def lots(block: Floats | Sequence[Sequence[float]], *, frontage: float = 12.0, depth: float | None = None,
         seed: int = 0) -> list[Floats]:
    """
    Cut a block into lots by recursive splits of their smallest bounding rectangles (after Parish
    and Müller): a piece wider along its kerb than 1.5 x ``frontage`` is cut across, one deeper
    than 1.5 x ``depth`` is cut along, each cut near the middle; a cut is made only if both halves
    keep kerb. The lots fill the block exactly, and every lot keeps a stretch of the block's edge
    (its street).

    :param block: A counter-clockwise or clockwise outline, (x, y) points (``blocks`` gives them).
    :param frontage: A lot's width along its street in metres, about.
    :param depth: A lot's depth from its street in metres, about; None reaches half way across the
        block, so lots stand back to back.
    :param seed: Moves the cuts off the middle (by up to a tenth); the same seed gives the same lots.
    :return: The lots, counter-clockwise (N, 2) outlines.
    :raises TypeError: For an argument of the wrong type.
    :raises ValueError: For a block that crosses itself or encloses nothing, a frontage or depth
        not over 0, or one that would make over 100,000 lots.
    """
    corners, _level = footprint(block, "block")
    wide = number(frontage, "frontage", low=0.0, high=_MOST_SIZE, above=True)
    given = None if depth is None else number(depth, "depth", low=0.0, high=_MOST_SIZE, above=True)
    chance = random.Random(whole(seed, "seed", low=-(2**63), high=2**63 - 1))
    first, second = _box(corners)
    deep = min(first[2] - first[1], second[2] - second[1]) / 2.0 if given is None else given
    if _area(corners) / (wide * deep) > _MOST_LOTS:
        raise ValueError(f"frontage and depth: {wide:g} x {deep:g} m lots in a {_area(corners):g} m2 block would be "
                         f"over {_MOST_LOTS} lots")
    todo: list[tuple[Floats, Bools]] = [(corners, np.ones(len(corners), dtype=np.bool_))]
    found: list[Floats] = []
    while todo:
        poly, kerb = todo.pop()
        pieces = _split(poly, kerb, wide, deep, chance)
        if pieces is None:
            found.append(poly)
            if len(found) > _MOST_LOTS:
                raise ValueError(f"frontage and depth: the block makes over {_MOST_LOTS} lots of {wide:g} x {deep:g} m")
        else:
            todo += reversed(pieces)
    return found
