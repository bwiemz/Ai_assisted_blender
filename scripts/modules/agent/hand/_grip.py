# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
A hand that takes hold of a thing: its palm against it, and each finger bent until it touches.

A hand is measured on its skin as the figure was built, each part of a finger as a rod of its bone with the thickness of the flesh
and the glove on it. What it holds is seen from there, so that a finger can be tried at hundreds of bends at once.
"""

from __future__ import annotations

__all__ = ("Hand", "Held")

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from mathutils import Matrix, Vector

from .._nearest import Surface

Floats = npt.NDArray[np.float64]

FINGERS = ("index", "middle", "ring", "pinky")
_SLANT = math.tan(math.radians(14.0))  # a rod lies across a hand from the first joint of its index finger down to its heel
_ROOT = 0.26  # how far past the knuckles the middle of a rod lies, of the first part of a finger
_DEEP = 0.8  # and how much farther into the palm a thick one lies, of its radius
_PRESS = 0.10  # how deep flesh gives where it touches, of its thickness
_TOGETHER = 22.0  # degrees: how far a finger comes over to the next
_BENDS = (92.0, 112.0, 72.0)  # how far each joint of a finger goes, in degrees
_SNUG = (0.35, 1.0, 0.6)  # how much it matters that each part of a finger lies on what the hand holds
_ALONG = np.linspace(0.12, 1.0, 5)  # where along each part of a finger it is measured


@dataclass(frozen=True, eq=False)
class Held:
    """The place of a thing that a hand goes round, in the armature's space."""

    surface: Surface
    middle: Floats  #: the middle of it there
    axis: Floats | None  #: which way it is long, None for a ball
    radius: float

    @classmethod
    def at(cls, surface: Surface, place: Floats, reach: float) -> Held:
        """What a hand finds within reach about a place on a thing."""
        corners = surface.positions[surface.triangles]
        away = np.linalg.norm(corners - place, axis=2).min(axis=1)
        size = np.linalg.norm(corners - np.roll(corners, 1, axis=1), axis=2).max(axis=1)
        corners = corners[away < reach + size]
        areas = 0.5 * np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1)
        if not len(corners) or areas.sum() <= 0.0:
            raise ValueError("holds: there is nothing of that thing at 'to'")
        dice = np.random.default_rng(1)
        picked = corners[dice.choice(len(corners), 20000, p=areas / areas.sum())]
        a, b = np.sqrt(dice.random(20000)), dice.random(20000)
        points = np.einsum("nk,nkj->nj", np.column_stack([1.0 - a, a * (1.0 - b), a * b]), picked)
        points = points[np.linalg.norm(points - place, axis=1) < reach]
        if len(points) < 20:
            raise ValueError("holds: there is nothing of that thing at 'to'")
        middle = points.mean(axis=0)
        spread, ways = np.linalg.eigh(np.cov((points - middle).T))
        axis = ways[:, 2] if spread[2] > 1.8 * spread[1] else None
        off = points - middle
        if axis is not None:
            middle = middle + axis * float((place - middle) @ axis)  # held where it was pointed at
            off = off - np.outer(off @ axis, axis)
        return cls(surface, middle, axis, float(np.median(np.linalg.norm(off, axis=1))))


@dataclass(frozen=True, eq=False)
class _Part:
    """One part of a finger, as the figure was built."""

    head: Floats
    tail: Floats
    thick: float


class Hand:
    """One hand of a figure as it was built: which way it points, where its palm is, and its fingers."""

    def __init__(self, heads: Mapping[str, Vector], tips: Mapping[str, Vector], palm: Vector, axis: Callable[[str], Vector], skin: Mapping[str, Floats]) -> None:
        """
        :param heads: Where the bones begin: ``hand``, and ``<finger>_<1..3>``.
        :param tips: Where each finger ends.
        :param palm: Which way the palm faces.
        :param axis: About what a bone turns to curl.
        :param skin: The places of the skin, or of the glove, that go with each bone.
        """
        self.wrist: Floats = np.array(heads["hand"][:])
        self.fingers: dict[str, list[_Part]] = {}
        self.axes: dict[str, list[Floats]] = {}
        for finger in ("thumb", *FINGERS):
            names = [f"{finger}_{k}" for k in (1, 2, 3)]
            if any(name not in heads for name in names) or finger not in tips:
                continue
            ends = [np.array(heads[name][:]) for name in names] + [np.array(tips[finger][:])]
            parts = []
            for name, head, tail in zip(names, ends[:-1], ends[1:], strict=True):
                parts.append(_Part(head, tail, _thick(skin.get(name), head, tail)))
            self.fingers[finger] = parts
            self.axes[finger] = [np.array(axis(name)[:]) for name in names]
        if not {"index", "pinky"} <= set(self.fingers):
            raise ValueError("holds: this figure's hand has no finger bones")
        roots = np.array([self.fingers[f][0].head for f in FINGERS if f in self.fingers])
        self.root: Floats = roots.mean(axis=0)
        self.along: Floats = _unit(self.root - self.wrist)
        normal = np.array(palm[:])
        self.palm: Floats = _unit(normal - self.along * float(normal @ self.along))
        across = roots[0] - roots[-1]
        self.across: Floats = _unit(across - self.palm * float(across @ self.palm))  # from the little finger to the index
        self.length: float = float(np.linalg.norm(self.root - self.wrist)) * 2.0
        flesh = skin.get("hand")
        flesh = np.empty((0, 3)) if flesh is None else flesh
        share = (flesh - self.wrist) @ self.along / (0.5 * self.length)
        self.flesh: Floats = flesh[(share > 0.3) & ((flesh - self.root) @ self.palm > 0.0)]
        near = self.flesh[np.abs((self.flesh - self.wrist) @ self.along / (0.5 * self.length) - 0.8) < 0.25] if len(self.flesh) else self.flesh
        self.thick: float = float(np.quantile((near - self.root) @ self.palm, 0.7)) if len(near) else 0.12 * self.length

    def onto(self, radius: float) -> tuple[Floats, Floats]:
        """Where the middle of a rod lies in this hand, and which way it goes, towards the index finger."""
        first = self.fingers["middle" if "middle" in self.fingers else "index"][0]
        ahead = _ROOT * float(np.linalg.norm(first.tail - first.head)) - _DEEP * radius
        return self.root + self.along * ahead + self.palm * (self.thick + radius), _unit(self.across + self.along * _SLANT)

    def sunk(self, thing: Surface) -> float:
        """How deep a thing, seen from the hand as it was built, lies in its palm; below 0 for a gap."""
        if not len(self.flesh):
            return 0.0
        hits = thing.nearest(self.flesh)
        off = _signed(thing, self.flesh, hits.distance, hits.triangle)
        return -float(np.quantile(off, 0.02))

    def closed(self, thing: Surface, radius: float) -> tuple[dict[str, list[tuple[Floats, float]]], list[str]]:
        """How each joint turns to go round a thing of some radius, seen from the hand as it was built: the moves of each bone, an
        axis and degrees, and which fingers touch it."""
        moves: dict[str, list[tuple[Floats, float]]] = {}
        touching: list[str] = []
        rods: list[tuple[Floats, Floats, float]] = []
        closed: dict[str, Floats] = {}
        for finger in FINGERS:
            if finger not in self.fingers:
                continue
            bends, touches = self._bent(finger, thing, self.onto(radius)[0])
            for k, bend in enumerate(bends):
                moves[f"{finger}_{k + 1}"] = [(self.axes[finger][k], bend)]
            if touches:
                touching.append(finger)
            closed[finger] = self._chain(finger, np.array([bends]), None)[0]
        # Side by side, as the fingers of a fist lie: those beside the middle one come over to it.
        for finger, beside in (("index", "middle"), ("ring", "middle"), ("pinky", "ring")):
            if finger in closed and beside in closed:
                axis, degrees, closed[finger] = self._beside(finger, closed[finger], beside, closed[beside])
                moves[f"{finger}_1"].append((axis, degrees))
        for finger, chain in closed.items():
            rods += [(chain[k], chain[k + 1], part.thick) for k, part in enumerate(self.fingers[finger])]
        if "thumb" in self.fingers:
            thumb, touches = self._opposed(thing, self.onto(radius)[0], rods)
            moves.update(thumb)
            if touches:
                touching.append("thumb")
        return moves, touching

    def _beside(self, finger: str, chain: Floats, beside: str, other: Floats) -> tuple[Floats, float, Floats]:
        """About what and how far a bent finger turns at its root to lie against the next one, and where it is then."""
        ahead = _unit(chain[1] - chain[0])
        over = _unit((other[1:3] - chain[1:3]).mean(axis=0))
        axis = np.cross(ahead, over)
        if float(np.linalg.norm(axis)) < 0.3:
            return self.palm, 0.0, chain
        axis = _unit(axis)
        steps = np.arange(0.0, _TOGETHER + 0.5, 0.5)
        tried = chain[0] + np.einsum("nij,kj->nki", _turns(axis, steps), chain - chain[0])
        gap = np.full(len(steps), np.inf)
        for k in (1, 2):  # their roots always touch
            for j in (1, 2):
                room = (self.fingers[finger][k].thick + self.fingers[beside][j].thick) * (1.0 - 0.5 * _PRESS)
                gap = np.minimum(gap, _between(tried[:, k], tried[:, k + 1], other[j], other[j + 1]) - room)
        met = np.flatnonzero(gap <= 0.0)
        best = 0 if gap[0] <= 0.0 else int(met[0]) if len(met) else int(gap.argmin())
        return axis, float(steps[best]), tried[best]

    def _chain(self, finger: str, bends: Floats, swings: Floats | None) -> Floats:
        """Where the joints and the tip of a finger are at each of some bends (n, 3), the first part swung over the palm: (n, 4, 3)."""
        parts, axes = self.fingers[finger], self.axes[finger]
        turned = np.broadcast_to(np.eye(3), (len(bends), 3, 3))
        at = np.broadcast_to(parts[0].head, (len(bends), 3))
        out = [at]
        for k, part in enumerate(parts):
            own = _turns(axes[k], bends[:, k])
            if k == 0 and swings is not None:
                own = _turns(self.along, swings) @ own
            turned = turned @ own
            at = at + np.einsum("nij,j->ni", turned, part.tail - part.head)
            out.append(at)
        return np.stack(out, axis=1)

    def _clear(self, finger: str, chains: Floats, thing: Surface) -> tuple[Floats, Floats]:
        """How far each part of a finger is off a thing, and off the palm, at each of some bends: (n, 3) each."""
        parts = self.fingers[finger]
        thick = np.array([part.thick for part in parts])
        spots = chains[:, :-1, None] + (chains[:, 1:, None] - chains[:, :-1, None]) * _ALONG[None, None, :, None]
        flat = spots.reshape(-1, 3)
        hits = thing.nearest(flat)
        off = _signed(thing, flat, hits.distance, hits.triangle).reshape(spots.shape[:3])
        off[:, 2, -1] += 0.5 * thick[2]  # its end is round
        clear = off.min(axis=2) - thick * (1.0 - _PRESS)
        # A finger that has gone all the way round comes to lie on the palm.
        back = (spots - self.root) @ self.along < 0.0
        high = np.where(back, (spots - self.root) @ self.palm - self.thick, np.inf).min(axis=2) - 0.8 * thick
        high[:, 0] = np.inf
        return clear, high

    def _bent(self, finger: str, thing: Surface, middle: Floats) -> tuple[list[float], bool]:
        """Close a finger round a thing whose middle lies there: each joint as far as brings its part against it, or its end down on
        the palm."""
        thick = np.array([part.thick for part in self.fingers[finger]])
        low, high = np.full(3, -6.0), np.array(_BENDS)
        best, step = 0.5 * (low + high), 0.5 * (high - low)
        clear = np.empty((0, 3))
        found = 0
        for count in ((10, 12, 8), (5, 5, 5), (5, 5, 5), (5, 5, 5)):
            grid = np.stack(np.meshgrid(*[np.linspace(-1.0, 1.0, n) for n in count], indexing="ij"), axis=-1).reshape(-1, 3)
            tried = np.clip(best + grid * step, low, high)
            chains = self._chain(finger, tried, None)
            clear, palm = self._clear(finger, chains, thing)
            cost = 8.0 * np.square(np.minimum(np.minimum(clear, palm), 0.0) / thick).sum(axis=1)  # not through it, nor through the palm
            # Snug: a part that is off it leaves a hole; the last one may lie on the palm instead.
            gaps = np.maximum(np.column_stack([clear[:, 0], clear[:, 1], np.minimum(clear[:, 2], palm[:, 2])]), 0.0) / thick
            cost += np.square(np.minimum(gaps, 3.0)) @ np.array(_SNUG)
            # And round it: it lies on the inner side of every part, not on the back of a finger that has closed beside it.
            ways, off = chains[:, 1:] - chains[:, :-1], middle - chains[:, :-1]
            within = (off @ self.palm) * (ways @ self.along) - (off @ self.along) * (ways @ self.palm)
            cost += 8.0 * np.square(np.minimum(within / np.linalg.norm(ways, axis=2) / thick, 0.0)).sum(axis=1)
            cost += 0.05 * np.square((tried[:, 2] - 0.6 * tried[:, 1]) / 30.0)  # the last two joints go together
            found = int(cost.argmin())
            best, step = tried[found], step * (0.25 if count[0] > 5 else 0.5)
        return best.tolist(), bool(clear[found].min() < 0.35 * float(thick.min()))

    def _opposed(self, thing: Surface, middle: Floats, rods: Sequence[tuple[Floats, Floats, float]]) -> tuple[dict[str, list[tuple[Floats, float]]], bool]:
        """Lay the thumb over a thing from the other side: its last part on it, past nothing of the fingers."""
        parts = self.fingers["thumb"]
        sign = 1.0 if float(np.cross(self.along, self.across) @ self.palm) > 0.0 else -1.0  # swung in front of the palm
        low, high = np.array([-14.0, -10.0, 0.0, 0.0]), np.array([34.0, 62.0, 56.0, 72.0])
        best, step = 0.5 * (low + high), 0.5 * (high - low)
        chain = np.empty((0, 4, 3))
        found = 0
        for round_ in range(4):
            count = (7, 9, 7, 7) if round_ == 0 else (5, 5, 5, 5)
            grid = np.stack(np.meshgrid(*[np.linspace(-1.0, 1.0, n) for n in count], indexing="ij"), axis=-1).reshape(-1, 4)
            tried = np.clip(best + grid * step, low, high)
            chain = self._chain("thumb", tried[:, [0, 2, 3]], sign * tried[:, 1])
            clear, palm = self._clear("thumb", chain, thing)
            thick = np.array([part.thick for part in parts])
            cost = 6.0 * np.square(np.minimum(np.minimum(clear, palm), 0.0) / thick).sum(axis=1)  # not through it
            off = clear.copy()
            for head, tail, thick_ in rods:
                for k in (1, 2):
                    gap = _between(chain[:, k], chain[:, k + 1], head, tail) - (thick[k] + thick_) * 0.94
                    cost += 5.0 * np.square(np.minimum(gap, 0.0) / thick[k])
                    off[:, k] = np.minimum(off[:, k], gap)
            cost += np.square(np.maximum(off[:, 2], 0.0) / thick[2]) + 0.25 * np.square(np.maximum(off[:, 1], 0.0) / thick[1])  # on it, or on the fingers round it
            # Round it, over the ends of the fingers, and as little bent as that takes.
            way = chain[:, 3] - chain[:, 2]
            way /= np.maximum(np.linalg.norm(way, axis=1, keepdims=True), 1e-9)
            over = chain[:, 3] - middle
            over -= np.outer(over @ self.across, self.across)
            over /= np.maximum(np.linalg.norm(over, axis=1, keepdims=True), 1e-9)
            cost += 1.2 * np.square(np.minimum(over @ self.palm - 0.75, 0.0))
            cost += 0.8 * np.square(way @ self.across + 0.15)
            if rods:  # its end by the end of the index finger
                _head, tip, thick_ = rods[2]
                cost += 0.12 * np.square(np.linalg.norm(chain[:, 3] - tip, axis=1) / (thick[2] + thick_) - 1.0)
            cost += 0.1 * np.square(tried / np.array([30.0, 45.0, 45.0, 55.0])).sum(axis=1)
            found = int(cost.argmin())
            best, step = tried[found], step * (0.34 if round_ == 0 else 0.5)
        clear = self._clear("thumb", chain[found:found + 1], thing)[0][0]
        axes = self.axes["thumb"]
        return ({"thumb_1": [(axes[0], float(best[0])), (self.along, sign * float(best[1]))], "thumb_2": [(axes[1], float(best[2]))],
                 "thumb_3": [(axes[2], float(best[3]))]}, bool(clear[1:].min() < 0.35 * parts[2].thick))


def _thick(skin: Floats | None, head: Floats, tail: Floats) -> float:
    """How thick the flesh about a bone is."""
    length = float(np.linalg.norm(tail - head))
    if skin is None or len(skin) < 4 or length < 1e-9:
        return 0.28 * length
    way = (tail - head) / length
    off = skin - head
    share = off @ way / length
    far = np.linalg.norm(off - np.outer(off @ way, way), axis=1)
    inner = far[(share > 0.1) & (share < 0.9)]
    return float(np.median(inner if len(inner) > 3 else far))


def _unit(way: Floats) -> Floats:
    return way / max(float(np.linalg.norm(way)), 1e-12)


def _signed(thing: Surface, points: Floats, distance: Floats, triangle: npt.NDArray[np.int64]) -> Floats:
    """How far points are off a closed thing, below 0 within it."""
    middles = thing.positions[thing.triangles[triangle]].mean(axis=1)
    inside = np.einsum("nk,nk->n", points - middles, thing.normals(triangle)) < 0.0
    return np.where(inside, -distance, distance)


def _turns(axis: Floats, degrees: Floats) -> Floats:
    """The turns about an axis by some angles: (n, 3, 3)."""
    x, y, z = _unit(axis)
    cross = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    angles = np.radians(degrees)[:, None, None]
    return np.eye(3) + np.sin(angles) * cross + (1.0 - np.cos(angles)) * (cross @ cross)


def _between(a: Floats, b: Floats, c: Floats, d: Floats) -> Floats:
    """How far lines (n, 3 each end) come to one line."""
    shares = np.linspace(0.0, 1.0, 7)
    spots = a[:, None] + (b - a)[:, None] * shares[None, :, None]
    way = d - c
    along = np.clip(((spots - c) @ way) / max(float(way @ way), 1e-12), 0.0, 1.0)
    return np.linalg.norm(spots - (c + along[..., None] * way), axis=2).min(axis=1)


def seen(surface: Surface, turn: Matrix) -> Surface:
    """A thing as something sees it that a transform brought to where it is."""
    back = np.array(turn.inverted(), dtype=np.float64)
    return Surface(surface.positions @ back[:3, :3].T + back[:3, 3], surface.triangles)
