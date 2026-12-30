# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
Rock that stays one mass: what ``rock`` of ``agent.hand.do`` hews as BLUFF.

What carries a turf near by, or a wall that is to be calm, is no heap of blocks. It is one great form with two or three broad planes,
and what tells that it is stone is its edge: crisp, for a worn round one makes a boulder of it, with flat pieces gone, most of them small
and one or two large. So nothing is parted here. Each solid of a thing keeps the walls it was drawn with; broad planes a few degrees
aslant break them, a stretch of a wall stands back a little beside the next, and one or two cracks run down from the rim and end.
What tells that several of them are one rock is what goes through all: flat cuts that lie one way, and beds that dip one way.
"""

from __future__ import annotations

__all__ = ("Bluffs", "worn")

import math
from dataclasses import dataclass
from typing import override

import numpy as np
import numpy.typing as npt

from ._crag import Crags, Floats, Ints, Solid, gridded, solids
from ._paint import in_pieces, noise_at
from ._relief import facets

_AT_ONCE = 60_000  # places, on each processor
_LEVEL = 0.75  # what faces up more than this is a top
_FOOT = -0.85  # and what faces down so much is what it stands on: nothing breaks off there
_WAVE = 0.008  # of how wide a plane is: how far a wall is off a plane, in long swells
_SHALLOW = 0.008  # of the same: how far an edge is worn where it is sharp
_ROUND = 0.015  # and how much farther where it is round
_FARTHEST = 0.7  # and how much what stands back, cracks and worn edges can take off a wall
_TIPPED = 0.2  # of a plane's width: how much a broad plane that leans takes off a wall at its head, or its foot, at the most
_TAKEN = 0.18  # of how thick the solid is behind the wall: how much it takes off a corner at the most, or a slab is cut to a blade
_ALIKE = 0.985  # walls that look the same way but for this are one: four corners drawn by hand lie in no one plane
_KINKED = 0.6  # of the same: how far a break in a wall runs one way
#: The flat cuts a wall is made of: how wide they are, as shares of a plane, and how deep the deepest goes.
_CUTS = ((0.7, 0.22), (0.25, 0.06))


@dataclass(frozen=True)
class _Line:
    """A line over a wall, past which it stands back."""

    across: Floats  # which way over the wall its far side is
    far: float
    back: float  # how much it stands back past the line
    wide: float  # and how wide the way there is
    down: Floats
    winds: float
    crack: float = 0.0  # how deep a crack lies along it
    end: float = 0.0  # and how far down that goes


@dataclass(frozen=True)
class _Chips:
    """Flat pieces gone from the edges of a solid."""

    spots: Floats
    looks: Floats  # which way each break looks
    deep: Floats
    along: Floats  # along what it runs out, and how fast
    runs: Floats

    @classmethod
    def of(cls, solid: Solid, slab: float, much: float, noise: np.random.Generator) -> _Chips:
        """Along each edge about one in every width of a plane, few of them large."""
        spots: list[Floats] = []
        looks: list[Floats] = []
        along: list[Floats] = []
        deep: list[float] = []
        runs: list[float] = []
        for one, two, start, stop in _edges(solid):
            long = float(np.linalg.norm(stop - start))
            way = (stop - start) / max(long, 1e-9)
            for _ in range(int(noise.poisson(long / slab * (0.4 + 1.6 * much)))):
                share, luck, turned, askew, run = noise.random(5).tolist()
                look = _unit((0.3 + 0.4 * turned) * one + (0.7 - 0.4 * turned) * two)
                spots.append(start + share * (stop - start))
                looks.append(_unit(look + 0.5 * (askew - 0.5) * way))
                deep.append(slab * (0.03 + 0.34 * much * luck ** 2.4))
                along.append(way)
                runs.append(0.15 + 0.7 * run)
        return cls(_rows(spots), _rows(looks), np.array(deep), _rows(along), np.array(runs))


@dataclass(frozen=True)
class _Grain:
    """How a rock breaks, in all of its solids alike."""

    turns: Floats  # how the flat cuts of each size lie
    heights: npt.NDArray[np.float32]  # and how deep each corner of them is
    up: Floats  # across its beds
    beds: Floats  # how high each begins
    knots: Floats  # and how much each stands back, as a line through these heights
    backs: Floats
    groove: float
    seed: int

    @classmethod
    def of(cls, slab: float, strata: float, noise: np.random.Generator) -> _Grain:
        turns = np.stack([np.linalg.qr(noise.normal(size=(3, 3)))[0] @ np.diag((1.0, 1.0, 0.7)) for _ in _CUTS])
        heights = (np.maximum(noise.random((len(_CUTS), 4096)) - 0.35, 0.0) / 0.65).astype(np.float32)  # a third of them not at all
        about, steep = noise.uniform(0.0, 2.0 * math.pi), noise.uniform(0.06, 0.18)
        up = _unit(np.array((steep * math.cos(about), steep * math.sin(about), 1.0)))
        # Beds are counted from the floor of the world and come again after 256: so they lie where they lay when more is drawn on.
        thick, backs = 0.15 + 2.2 * noise.random(256) ** 2.5, 0.2 * strata * slab * noise.random(256)
        beds = slab * np.concatenate([[0.0], np.cumsum(thick)])
        return cls(turns, heights, up, beds, np.stack([beds - 0.02 * slab, beds + 0.02 * slab], axis=1).ravel(),
                   np.stack([backs[np.arange(-1, 256)], backs[np.arange(257) % 256]], axis=1).ravel(), 0.09 * strata * slab, int(noise.integers(1 << 16)))

    def lost(self, places: Floats, slab: float, much: float, bent: Floats) -> Floats:
        """How much of a wall is gone at places."""
        out = np.zeros(len(places))
        for (wide, deep), turn, heights in zip(_CUTS, self.turns, self.heights, strict=True):
            out += slab * deep * much * facets(places @ turn.T / (slab * wide), heights)[0]
        if self.groove > 0.0:
            level = (places @ self.up + 0.1 * slab * bent) % float(self.beds[-1])
            out += np.interp(level, self.knots, self.backs)
            next_ = np.clip(np.searchsorted(self.beds, level), 1, len(self.beds) - 1)
            off = np.minimum(np.abs(level - self.beds[next_ - 1]), np.abs(level - self.beds[next_]))
            there = np.flatnonzero(off < 0.05 * slab)  # the joint between two beds is a groove that comes and goes
            shows = np.clip((noise_at(places[there] / (0.9 * slab), self.seed) - 0.42) / 0.12, 0.0, 1.0)
            out[there] += self.groove * shows * (1.0 - off[there] / (0.05 * slab))
        return out


@dataclass(frozen=True)
class _Wear:
    """What has become of one solid."""

    #: Which way each of its planes looks: the tops it was drawn with, and then each wall with those that break it.
    ways: Floats
    far: Floats
    tops: int
    lines: dict[tuple[int, int], list[_Line]]  # over each wall: from which plane to which it is
    chips: _Chips
    much: float
    seed: int


@dataclass(frozen=True)
class Bluffs(Crags):
    """Solids that each stay one mass."""

    grain: _Grain
    kept: dict[int, _Wear]  # by the identity of the solid

    @override
    def inside(self, places: Floats) -> tuple[npt.NDArray[np.float32], Floats]:
        """How far within the rock places are, in metres, and which way that grows: asked only of the solid each lies deepest in."""
        out, way = np.full(len(places), -1e3), np.zeros((len(places), 3))
        way[:, 2] = -1.0
        near, least = 2.0 * self.step, 0.2 * self.step

        def look(piece: slice) -> None:
            some, best = places[piece], np.full(len(out[piece]), -1)
            for index, (solid, first) in enumerate(self.parts):
                here = np.flatnonzero(((some > solid.low - self.slab) & (some < solid.high + self.slab)).all(axis=1))
                if len(here):
                    off = self.off_one(solid, first, some[here], near)
                    more = off > out[piece][here]
                    out[piece.start + here[more]], best[here[more]] = off[more], index
            for index, (solid, _first) in enumerate(self.parts):
                here = np.flatnonzero((best == index) & (np.abs(out[piece]) < self.slab))
                if not len(here):
                    continue
                found = out[piece][here]
                lost = found <= -near  # there it is only known to be farther out
                if lost.any():
                    found[lost] = self._within(solid, some[here[lost]])
                for k in range(3):
                    aside = some[here]
                    aside[:, k] += least
                    way[piece.start + here, k] = (self._within(solid, aside) - found) / least

        _ = in_pieces(len(places), look, _AT_ONCE)
        return out.astype(np.float32), way / np.maximum(np.linalg.norm(way, axis=1), 1e-9)[:, None]

    @override
    def off_one(self, solid: Solid, first: object, places: Floats, near: float) -> Floats:
        rough = solid.depths(places)[0]
        out = np.where(rough > 0.0, rough, -1e3)
        here = np.flatnonzero((rough > -near) & (rough < self.slab))
        if len(here):
            out[here] = self._within(solid, places[here])
        return np.maximum(out, -near)

    def _within(self, solid: Solid, places: Floats) -> Floats:
        """How far within a solid places are that are not far from its skin."""
        slab, wear = self.slab, self.kept[id(solid)]
        depth = wear.far[:, None] - wear.ways @ places.T if len(wear.ways) else solid.depths(places)[0][None]
        wave = 2.0 * _WAVE * slab * (noise_at(places / (1.3 * slab), wear.seed) - 0.5)
        bent = noise_at(places / (0.45 * slab), wear.seed + 1) - 0.5
        off_all = wave + self.grain.lost(places, slab, wear.much, bent)  # is taken off at the end: only the tops have to be told apart
        depth[:wear.tops] += off_all - 0.4 * wave
        most = depth.min(axis=0) + _FARTHEST * slab
        for (begin, end), lines in wear.lines.items():
            here = np.flatnonzero(depth[begin:end].min(axis=0) < most)  # elsewhere another wall is so much nearer that this one is not seen
            some = places[here]
            bends = facets(some / (_KINKED * slab), self.grain.heights[1])[0] - 0.33  # a break runs straight, and then another way
            loss = np.zeros(len(here))
            for line in lines:
                off = some @ line.across - line.far + line.winds * bends
                loss += line.back * np.clip(0.5 + off / line.wide, 0.0, 1.0)
                if line.crack > 0.0:
                    lasts = np.clip((line.end - some @ line.down) / (0.8 * slab), 0.0, 1.0)
                    loss += line.crack * lasts * np.clip(1.0 - np.abs(off) / (0.4 * line.crack * lasts + 0.004 * slab), 0.0, 1.0)
            depth[begin:end, here] -= loss
        # Edges are worn round, here more and there less; those between planes that look nearly the same way are broad by themselves.
        rounder = np.clip((noise_at(places / (0.8 * slab), wear.seed + 2) - 0.38) / 0.3, 0.0, 1.0)
        wide_ = slab * (_SHALLOW + _ROUND * wear.much * rounder ** 1.6)
        each = np.arange(len(places))
        first = depth.argmin(axis=0)
        out = depth[first, each]
        for _ in range(min(2, len(depth) - 1)):
            depth[first, each] = np.inf
            next_ = depth.argmin(axis=0)
            near = depth[next_, each]
            meet = np.einsum("nk,nk->n", wear.ways[first], wear.ways[next_])
            reach = np.maximum(wide_ * np.sqrt(np.clip(1.0 - meet, 0.0, 2.0)), 1e-9)
            out = np.minimum(out, near) - np.maximum(reach - np.abs(near - out), 0.0) ** 2 / (4.0 * reach)
            first = next_
        out -= off_all
        chips = wear.chips
        left = chips.looks @ places.T
        for past, spot, look, deep, along, runs in zip(left, chips.spots, chips.looks, chips.deep, chips.along, chips.runs, strict=True):
            past -= float(spot @ look) - deep
            here = np.flatnonzero(past > -3.0 * self.step)  # farther in it lets the rock as it is
            out[here] = np.minimum(out[here], runs * np.abs(places[here] @ along - float(spot @ along)) - past[here])
        return out


def _unit(way: Floats) -> Floats:
    return way / max(float(np.linalg.norm(way)), 1e-9)


def _rows(of: list[Floats]) -> Floats:
    return np.array(of, dtype=np.float64).reshape(-1, 3)


def _broken(solid: Solid, slab: float, much: float, steps: float, seed: int, noise: np.random.Generator) -> _Wear:
    """What is to become of one solid."""
    ways, far = (solid.faces, solid.far) if solid.faces is not None else (np.empty((0, 3)), np.empty(0))
    corners, normals = solid.form.positions[solid.form.triangles], solid.form.normals(np.arange(len(solid.form.triangles)))
    lines: dict[tuple[int, int], list[_Line]] = {}
    top = (ways[:, 2] < -0.5) | (ways[:, 2] > _LEVEL)
    more, offs, tops = list(ways[top]), list(far[top]), int(top.sum())
    cut: list[Floats] = []  # the walls that have their planes
    for look, out_ in zip(ways[~top], far[~top].tolist(), strict=True):
        begin = len(more)
        more.append(look)
        offs.append(out_)
        own = corners[(normals @ look > 0.999)].reshape(-1, 3)
        dice = noise.random((8, 6)).tolist()
        if len(own) < 3 or any(float(look @ other) > _ALIKE for other in cut):
            continue
        across = _unit(np.cross((0.0, 0.0, 1.0), look))
        up = np.cross(look, across)
        wide, tall, high = float(np.ptp(own @ across)), float(np.ptp(own @ up)), float((own @ up).max())
        middle = 0.5 * (own.min(axis=0) + own.max(axis=0))
        middle = middle + (out_ - middle @ look) * look
        if wide < 0.5 * slab:
            continue
        cut.append(look)
        along: Floats = solid.form.positions @ look
        room = _TAKEN * float(along.max() - along.min())
        # Broad planes, aslant by little: most turn about an upright line, and so a wall has ridges that run down it.
        for turned, begins, side, lean, *_ in dice[:min(3, 1 + int(wide / (1.2 * slab)))]:
            to = across if side < 0.5 else -across
            begin_at = 0.5 * wide * (0.1 + 0.5 * begins)
            steep = min(math.radians(7.0 + 15.0 * turned), math.atan(room / (0.5 * wide - begin_at)))
            most = min(_TIPPED * slab, room) / max(0.5 * tall * math.tan(steep), 1e-9)  # or the head of a tall wall is cut to a point
            way = math.cos(steep) * look + math.sin(steep) * _unit(to + min(max(0.8 * lean - 0.1, -most), most) * up)
            more.append(way)
            offs.append(float(way @ (middle + begin_at * to)))
        own_lines = lines[begin, len(more)] = []
        # Stretches that stand back, and a crack beside some of them.
        for at, back, deep, end, lean, wind in dice[3:3 + min(3, round(wide / slab * (0.35 + 0.5 * much)))]:
            line = _unit(across + 0.9 * (lean - 0.5) * up) * (1.0 if back < 0.5 else -1.0)
            stands = slab * (0.02 + 0.13 * abs(2.0 * back - 1.0)) * (0.4 + 0.6 * much)
            own_lines.append(_Line(line, float(line @ (middle + (at - 0.5) * 0.85 * wide * across)), stands, 0.5 * stands, -up, 0.3 * slab * (0.4 + wind),
                               slab * (0.04 + 0.14 * much * deep) if deep > 0.45 else 0.0, (0.5 + 1.8 * end) * slab - high))
        # And shelves: what is over a line stands back.
        for at, back, lean, _a, _b, wind in dice[6:6 + round(1.6 * steps * min(tall / slab, 1.25))]:
            line = _unit(up + 0.3 * (lean - 0.5) * across)
            stands = slab * (0.08 + 0.3 * back) * steps
            own_lines.append(_Line(line, float(line @ (middle + (0.5 * tall - (0.35 + 1.1 * at) * slab) * up)), stands, 0.5 * stands, -up, 0.2 * slab * wind))
    return _Wear(_rows(more), np.array(offs), tops, lines, _Chips.of(solid, slab, much, noise), 0.25 + 0.75 * much, seed)


def _edges(solid: Solid) -> list[tuple[Floats, Floats, Floats, Floats]]:
    """The edges of a solid that stick out: which way its two walls look, and where it begins and ends."""
    triangles, positions = solid.form.triangles, solid.form.positions
    if len(triangles) > 5000:  # a thing that is modelled so finely has no edges to break
        return []
    normals = solid.form.normals(np.arange(len(triangles)))
    met: dict[tuple[int, int], int] = {}
    out: list[tuple[Floats, Floats, Floats, Floats]] = []
    for index, corners in enumerate(triangles.tolist()):
        for k in range(3):
            key = (min(corners[k], corners[(k + 1) % 3]), max(corners[k], corners[(k + 1) % 3]))
            other = met.setdefault(key, index)
            if other == index or float(normals[index] @ normals[other]) > 0.94:
                continue
            beside = positions[triangles[index]].mean(axis=0) - positions[key[0]]
            down = min(float(normals[index][2]), float(normals[other][2]))
            if float(beside @ normals[other]) < 0.0 and down > _FOOT:
                out.append((normals[other], normals[index], positions[key[0]], positions[key[1]]))
    return out


def worn(positions: Floats, triangles: Ints, slab: float, step: float, much: float, steps: float,
         noise: np.random.Generator, strata: float = 0.0) -> tuple[npt.NDArray[np.float32], Floats, Bluffs]:
    """What was drawn, each solid of it one worn mass: a grid of how far within the rock places are, where the grid begins, and the rock."""
    grain = _Grain.of(slab, strata, noise)  # first, so that a solid drawn on later leaves the others as they were
    parts = solids(positions, triangles)
    kept = {id(solid): _broken(solid, slab, much, steps, int(noise.integers(1 << 16)), np.random.default_rng(int(noise.integers(1 << 31)))) for solid in parts}
    rock = Bluffs([(solid, None) for solid in parts], slab, step, grain, kept)
    return *gridded(rock, positions), rock
