# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
The straight skeleton of an outline: the ridges, hips and valleys of the roof whose slopes all
rise at the same pitch from the outline's sides (``roof`` uses it for footprints of any shape).

The outline's sides move inward at one speed; where a side shrinks away or a concave corner runs
into a side across from it, the lines the corners drew end in a node. Each side sweeps one face.
"""

from __future__ import annotations

__all__ = ("Skeleton", "crosses", "offset", "skeleton", "squared")

from dataclasses import dataclass
from typing import final

import numpy as np
import numpy.typing as npt

type Array = npt.NDArray[np.float64]

_PARALLEL = 1e-9  # two sides' directions' cross product under this are parallel


@dataclass
class Skeleton:
    """An outline's straight skeleton: its nodes, the outline's own corners first."""

    points: Array  # (N, 2)
    inset: Array  # (N,): each node's distance from the sides whose faces meet there
    faces: list[list[int]]  # per side k (corner k to k + 1), its face's nodes, counter-clockwise from corner k


@dataclass(eq=False)
class _Corner:
    """A corner of the shrinking outline: where side ``before`` ends and side ``after`` begins."""

    before: int
    after: int
    node: int  # where it started
    start: float  # the inset it started at
    at: Array
    speed: Array  # per unit of inset
    concave: bool = False

    def place(self, inset: float) -> Array:
        return self.at + self.speed * (inset - self.start)


def _sides(outline: Array) -> tuple[Array, Array]:
    """Each side's direction and its inward normal, of a counter-clockwise outline."""
    edges = np.roll(outline, -1, axis=0) - outline
    along = edges / np.linalg.norm(edges, axis=1)[:, None]
    return along, np.column_stack([-along[:, 1], along[:, 0]])


def _cross(a: Array, b: Array) -> float:
    return float(a[0] * b[1] - a[1] * b[0])


def _speed(along: Array, normals: Array, before: int, after: int) -> Array:
    """How a corner between two sides moves as both move inward by one unit."""
    turn = _cross(along[before], along[after])
    if abs(turn) < _PARALLEL:
        return normals[before].copy()
    # The point both sides' lines pass through: n.x = 1 for each.
    return (along[after] - along[before]) / turn


def crosses(outline: Array) -> bool:
    """Whether two sides of an outline cross."""
    one, other = np.triu_indices(len(outline), 2)
    keep = other - one < len(outline) - 1  # (sides that share a corner are not compared)
    ends = np.roll(outline, -1, axis=0)
    a, b, c, d = outline[one[keep]], ends[one[keep]], outline[other[keep]], ends[other[keep]]

    def turns(p: Array, q: Array, r: Array) -> Array:
        return (q[:, 0] - p[:, 0]) * (r[:, 1] - p[:, 1]) - (q[:, 1] - p[:, 1]) * (r[:, 0] - p[:, 0])

    return bool(((turns(c, d, a) * turns(c, d, b) < 0.0) & (turns(a, b, c) * turns(a, b, d) < 0.0)).any())


def offset(outline: Array, distance: float) -> Array:
    """
    A counter-clockwise outline with every side moved ``distance`` outward (inward below 0),
    its corners mitred. Sides that would shrink away are not taken out: see ``skeleton``.
    """
    along, normals = _sides(outline)
    count = len(outline)
    return outline - distance * np.array([_speed(along, normals, k - 1 if k else count - 1, k) for k in range(count)])


def squared(outline: Array, within: float) -> Array:
    """
    A counter-clockwise outline without its corners that do not turn, and with sides that are
    parallel or square to each other but for rounding (``within``, in radians) made exactly so,
    each turned about its middle.
    """
    kept: list[Array] = list(outline)
    k = 0
    while k < len(kept) and len(kept) > 3:
        back, ahead = kept[k] - kept[k - 1], kept[(k + 1) % len(kept)] - kept[k]
        if float(back @ ahead) > 0.0 and abs(_cross(back, ahead)) <= within * float(back @ ahead):
            del kept[k]
        else:
            k += 1
    outline = np.array(kept)
    edges = np.roll(outline, -1, axis=0) - outline
    lengths = np.linalg.norm(edges, axis=1)
    quarter = 0.5 * np.pi
    angles = np.arctan2(edges[:, 1], edges[:, 0])
    fit = angles.copy()
    left = np.ones(len(outline), dtype=np.bool_)
    while left.any():  # the sides at about the longest one's angle, or square to it, take their mean angle
        lead = int(np.where(left, lengths, -1.0).argmax())
        turns = angles - angles[lead]
        astray: Array = turns - quarter * np.round(turns / quarter)
        group = left & (np.abs(astray) <= within)
        mean = angles[lead] + float(np.average(astray[group], weights=lengths[group]))
        fit[group] = mean + quarter * np.round(turns[group] / quarter)
        left &= ~group
    along = np.column_stack([np.cos(fit), np.sin(fit)])
    normals = np.column_stack([-along[:, 1], along[:, 0]])
    level = np.einsum("ij,ij->i", normals, outline + 0.5 * edges)  # each side's line: n.x = level
    result = outline.copy()
    for k in range(len(outline)):
        turn = _cross(along[k - 1], along[k])
        if abs(turn) > within:
            result[k] = (level[k - 1] * along[k] - level[k] * along[k - 1]) / turn
    # (Where sides barely turn, their lines may meet far off: then the outline stays as it is.)
    return result if np.abs(result - outline).max() <= within * np.ptp(outline, axis=0).max() else outline


@final
class _Wavefront:
    def __init__(self, outline: Array) -> None:
        self.along, self.normals = _sides(outline)
        size = float(np.ptp(outline, axis=0).max())
        self.tolerance: float = 1e-10 * size  # events this close together happen at once
        self.same: float = 1e-7 * size  # nodes this close together are one
        self.points: list[Array] = [point.copy() for point in outline]
        self.inset: list[float] = [0.0] * len(outline)
        self.arcs: list[tuple[int, int, int, int]] = []  # its two nodes, the sides whose faces it parts
        count = len(outline)
        self.level: float = 0.0
        self.loops: list[tuple[float, list[_Corner]]] = \
            [(0.0, [self.corner(k - 1 if k else count - 1, k, k) for k in range(count)])]

    def corner(self, before: int, after: int, node: int) -> _Corner:
        return _Corner(before, after, node, self.level, self.points[node],
                       _speed(self.along, self.normals, before, after),
                       _cross(self.along[before], self.along[after]) < -_PARALLEL)

    def node(self, place: Array) -> int:
        """The node at ``place`` at the present inset: one already there, or a new one."""
        for k in range(len(self.points) - 1, -1, -1):
            if abs(self.inset[k] - self.level) < self.same and \
                    float(np.abs(self.points[k] - place).max()) < self.same:
                return k
        self.points.append(place)
        self.inset.append(self.level)
        return len(self.points) - 1

    def arc(self, a: int, b: int, before: int, after: int) -> None:
        if a != b:
            self.arcs.append((a, b, before, after))

    def end(self, corner: _Corner, node: int) -> None:
        self.arc(corner.node, node, corner.before, corner.after)

    def facing(self, corner: _Corner) -> bool:
        """Whether its two sides run back along each other: a ridge between them."""
        return abs(_cross(self.along[corner.before], self.along[corner.after])) < _PARALLEL and \
            float(self.along[corner.before] @ self.along[corner.after]) < 0.0

    def close(self, loop: list[_Corner]) -> None:
        """Keep ``loop`` moving, once the ridges where two of its sides have met are drawn."""
        while len(loop) > 2:
            k = next((k for k, corner in enumerate(loop) if self.facing(corner)), None)
            if k is None:
                self.loops.append((self.level, loop))
                return
            # The ridge runs from there to the nearer of the corners before and after.
            here, last, following = loop[k], loop[k - 1], loop[(k + 1) % len(loop)]
            a, b = last.place(self.level), following.place(self.level)
            start = self.points[here.node]
            if float(np.linalg.norm(a - start)) <= float(np.linalg.norm(b - start)):
                other, sides = last, (last.before, here.after)
            else:
                other, sides = following, (here.before, following.after)
            node = self.node(other.place(self.level))
            self.end(other, node)
            self.arc(here.node, node, here.before, here.after)
            loop[k] = self.corner(*sides, node)
            loop.remove(other)
        if len(loop) == 2:
            nodes = [self.node(corner.place(self.level)) for corner in loop]
            for corner, node in zip(loop, nodes, strict=True):
                self.end(corner, node)
            self.arc(nodes[0], nodes[1], loop[0].before, loop[0].after)

    def following(self, loop: list[_Corner]) -> tuple[float, int, int] | None:
        """
        What happens to ``loop`` next: the inset, a corner k of it, and -1 when the side after
        corner k shrinks away, or the side (from corner m) that the concave corner k runs into.
        """
        level, slack = self.level, self.tolerance
        after = [corner.after for corner in loop]
        along, normals = self.along[after], self.normals[after]
        places = np.array([corner.place(level) for corner in loop])
        speeds = np.array([corner.speed for corner in loop])
        lengths = np.einsum("ij,ij->i", np.roll(places, -1, axis=0) - places, along)
        rates = np.einsum("ij,ij->i", np.roll(speeds, -1, axis=0) - speeds, along)
        with np.errstate(divide="ignore", invalid="ignore"):
            gone = np.where(lengths <= slack, level, np.where(rates < 0.0, level - lengths / rates, np.inf))
        first = int(gone.argmin())
        found = (float(gone[first]), first, -1)
        concave = np.array([k for k, corner in enumerate(loop) if corner.concave], dtype=np.int64)
        if len(concave):  # each concave corner against each side it is not on
            count = len(loop)
            ahead = np.einsum("kmj,mj->km", places[concave, None] - places, normals)
            closing = 1.0 - speeds[concave] @ normals.T
            own = (np.arange(count) == concave[:, None]) | (np.arange(count) == (concave[:, None] - 1) % count)
            with np.errstate(divide="ignore", invalid="ignore"):
                wait = np.where(own | (ahead < -slack) | (closing <= _PARALLEL), np.inf, np.maximum(ahead, 0.0) / closing)
            for index in np.argsort(wait, axis=None, kind="stable").tolist():
                row, m = divmod(index, count)
                inset = float(wait[row, m])
                if not level + inset < found[0] - slack:  # (a side that shrinks away at the same time goes first)
                    break
                k = int(concave[row])
                place = places[k] + speeds[k] * inset
                start, end = places[m] + speeds[m] * inset, places[(m + 1) % count] + speeds[(m + 1) % count] * inset
                if float((place - start) @ along[m]) >= -slack and float((end - place) @ along[m]) >= -slack:
                    found = (level + inset, k, m)
                    break
        return found if found[0] < np.inf else None

    def run(self) -> None:
        """Shrink every loop to nothing. (Loops that have parted never meet again, so one after the other.)"""
        for _step in range(20 * len(self.points) + 20):
            if not self.loops:
                return
            self.level, loop = self.loops.pop()
            event = self.following(loop)
            if event is None:
                break
            level, k, m = event
            self.level = max(level, self.level)
            corner = loop[k]
            if m < 0:
                other = loop[(k + 1) % len(loop)]
                node = self.node(0.5 * (corner.place(self.level) + other.place(self.level)))
                self.end(corner, node)
                self.end(other, node)
                loop[k] = self.corner(corner.before, other.after, node)
                loop.remove(other)
                self.close(loop)
                continue
            node = self.node(corner.place(self.level))
            self.end(corner, node)
            side, count = loop[m].after, len(loop)
            turned = loop[k + 1:] + loop[:k]  # the corners after it, round to the one before it
            cut = (m - k - 1) % count + 1  # up to where the side starts
            self.close([self.corner(side, corner.after, node), *turned[:cut]])
            self.close([self.corner(corner.before, side, node), *turned[cut:]])
        raise ValueError("could not work out the roof's ridges")


def _merged(points: Array, faces: list[list[int]], corners: int, distance: float) -> list[list[int]]:
    """``faces`` with nodes joined by a line under ``distance`` long made one (never two of the outline's corners)."""
    into = list(range(len(points)))

    def found(node: int) -> int:
        while into[node] != node:
            node = into[node]
        return node

    for ring in faces:
        for a, b in zip(ring, ring[1:] + ring[:1], strict=True):
            a, b = sorted((found(a), found(b)))  # (the outline's corners come first, and stay)
            if a != b and b >= corners and float(np.linalg.norm(points[a] - points[b])) < distance:
                into[b] = a
    merged: list[list[int]] = []
    for ring in faces:
        kept = [found(node) for node in ring]
        merged.append([node for k, node in enumerate(kept) if node != kept[k - 1]])
    return merged


def skeleton(outline: Array, merge: float = 0.0) -> Skeleton:
    """
    :param outline: (N, 2), counter-clockwise, not crossing itself, no two corners in one place.
    :param merge: Nodes joined by a line shorter than this become one, which leaves no slivers
        where sides are a rounding error from meeting at once.
    :raises ValueError: When the faces found do not cover the outline exactly.
    """
    front = _Wavefront(np.asarray(outline, dtype=np.float64))
    front.run()
    count = len(outline)
    points: Array = np.array(front.points, dtype=np.float64)
    links: list[dict[int, list[int]]] = [{} for _ in range(count)]
    for a, b, before, after in front.arcs:
        for side in (before, after):
            links[side].setdefault(a, []).append(b)
            links[side].setdefault(b, []).append(a)
    faces: list[list[int]] = []
    covered = 0.0
    for side in range(count):
        first, here = side, (side + 1) % count
        ring, last = [first, here], -1
        while True:  # along its arcs, from its end corner back to its first
            onward = [node for node in links[side].get(here, ()) if node != last]
            if not onward or len(ring) > len(points) + 1:
                raise ValueError("could not work out the roof's ridges")
            last, here = here, onward[0]
            if here == first:
                break
            ring.append(here)
        faces.append(ring)
        x, y = points[ring].T
        covered += 0.5 * float(x @ np.roll(y, -1) - y @ np.roll(x, -1))
    x, y = np.asarray(outline, dtype=np.float64).T
    area = 0.5 * float(x @ np.roll(y, -1) - y @ np.roll(x, -1))
    if abs(covered - area) > 1e-5 * area:
        raise ValueError("could not work out the roof's ridges")
    if merge > 0.0:
        faces = _merged(points, faces, count, merge)
    return Skeleton(points, np.array(front.inset, dtype=np.float64), faces)
