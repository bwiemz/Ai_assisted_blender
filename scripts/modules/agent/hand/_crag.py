# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Rock that keeps the walls it was drawn with: what ``rock`` of ``agent.hand.do`` hews as CRAGS.

The great forms of a cliff are a matter of design, where a wall turns to the light and where from it, and no chance finds them. So
they stay as they were drawn, each solid of a thing a buttress of its own, and only what is smaller is broken out of them. Joints
part a buttress along its own walls, and beds across; each part is parted again until it is small enough, some sooner than others,
which leaves great calm blocks beside heaps of small ones. A block stands back a little from the wall that was drawn, turned by a
few degrees, so that each catches the light in its own way; where two meet there is a gap, narrow and deep; and edges are worn, here
more than there.
"""

from __future__ import annotations

__all__ = ("Crags", "Floats", "Ints", "Solid", "gridded", "solids", "split")

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from .._links import components
from .._nearest import Surface
from ._paint import in_pieces, noise_at

Floats = npt.NDArray[np.float64]
Ints = npt.NDArray[np.int64]

_OPENS = 0.22  # how fast a gap gets wider towards the outside: metres to each side for one of depth
_AT_ONCE = 250_000  # places, on each processor: with fewer it goes through all the joints too often
_WHOLE = 2.0  # slabs: nothing is broken so far within
_LEVEL = 0.75  # what faces up more than this is a top: it stays about where it was drawn, to stand on and to plant


@dataclass(frozen=True)
class _Joint:
    """A plane that parts a block in two."""

    way: Floats
    far: float
    deep: float  # metres that the gap along it goes in
    turn: float  # radians: how an edge at it is worn, from along the wall to across it
    one: _Joint | _Block  # what lies where ``way`` points from
    two: _Joint | _Block


@dataclass(frozen=True)
class _Block:
    """What is left when no more is parted."""

    back: float  # metres it stands back from the walls
    lean: Floats  # how much farther back it is with each metre along: its face is turned a little
    middle: Floats
    along: Floats  # of each chip off its edges: the way it runs out,
    at: Floats  # where on that way it is deepest,
    chip: Floats  # how deep it is there,
    runs: Floats  # and how fast it gets less from there
    cuts: Floats  # planes that its face is broken by, and its corners: which way each looks, a row for each,
    far: Floats  # and how far off it is


@dataclass(frozen=True)
class Solid:
    """One of the solids a thing was drawn as."""

    form: Surface
    faces: Floats | None  # which way its planes look, when it is convex; None when it is not
    far: Floats
    low: Floats
    high: Floats

    @classmethod
    def of(cls, form: Surface) -> Solid:
        low, high = form.positions.min(axis=0), form.positions.max(axis=0)
        normals = form.normals(np.arange(len(form.triangles)))
        good = np.linalg.norm(normals, axis=1) > 0.5
        far = np.einsum("nk,nk->n", normals, form.positions[form.triangles[:, 0]])
        reach = (form.positions @ normals.T).max(axis=0) if len(normals) < 2000 else np.full(len(normals), np.inf)
        if not (good.any() and (reach[good] - far[good] < 1e-3 * float(np.max(high - low))).all()):
            return cls(form, None, far, low, high)
        planes = np.unique(np.round(np.column_stack([normals[good], reach[good] / float(np.max(high - low))]), 3), axis=0)
        ways = planes[:, :3] / np.linalg.norm(planes[:, :3], axis=1)[:, None]
        return cls(form, ways, (form.positions @ ways.T).max(axis=0), low, high)

    def depths(self, places: Floats) -> tuple[Floats, Floats, Floats, Floats]:
        """How deep within the nearest of its walls places lie, and within the next one; and which way each of them looks."""
        if self.faces is not None and len(self.faces) > 1:
            depth = self.far - places @ self.faces.T
            two = np.argpartition(depth, 1, axis=1)[:, :2]
            both = np.take_along_axis(depth, two, axis=1)
            swap = both[:, 0] > both[:, 1]
            two[swap], both[swap] = two[swap][:, ::-1], both[swap][:, ::-1]
            return both[:, 0], both[:, 1], self.faces[two[:, 0]], self.faces[two[:, 1]]
        hits = self.form.nearest(places)
        normals = self.form.normals(np.maximum(hits.triangle, 0))
        votes = np.zeros(len(places))
        for way in ((0.02, 0.03, 1.0), (1.0, 0.05, 0.07), (-0.4, 0.9, 0.11)):  # inside, the first wall on any way is met from behind
            ways = np.broadcast_to(np.array(way) / np.linalg.norm(way), places.shape)
            hit, _far = self.form.cast(places, ways)
            votes += np.where(hit >= 0, np.sign(np.einsum("nk,nk->n", self.form.normals(np.maximum(hit, 0)), ways)), -1.0)
        depth = np.where(votes > 0.0, hits.distance, -hits.distance)
        return depth, np.full(len(places), np.inf), normals, normals

    def about(self) -> float:
        """The way its greatest wall looks, in radians."""
        corners = self.form.positions[self.form.triangles]
        area = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        flat = np.linalg.norm(area, axis=1)
        walls = np.abs(area[:, 2]) < 0.6 * np.maximum(flat, 1e-12)
        if not walls.any():
            return 0.0
        # What looks about one way counts together. Opposite walls are often as large as each other: the first way round is taken then, and
        # not what the last digit says, which is another one on another machine.
        degree = np.round(np.degrees(np.arctan2(area[walls, 1], area[walls, 0]))).astype(np.int64) % 360
        share = np.bincount(degree, flat[walls], 360)
        about = sum(np.roll(share, by) * (1.0 - abs(by) / 18.0) for by in range(-17, 18))
        greatest = int(np.flatnonzero(about > 0.999 * float(np.max(about)))[0])
        of_it = area[walls][np.abs((degree - greatest + 180) % 360 - 180) <= 3].sum(axis=0)
        return math.atan2(float(of_it[1]), float(of_it[0])) if of_it[:2].any() else math.radians(greatest)


@dataclass(frozen=True)
class Crags:
    """A cliff of drawn solids, each parted along joints of its own."""

    parts: Sequence[tuple[Solid, _Joint | _Block | None]]
    slab: float
    step: float

    def inside(self, places: Floats) -> tuple[npt.NDArray[np.float32], Floats]:
        """How far within the rock places are, in metres, and which way that grows."""
        out, way = np.full(len(places), -1e3), np.zeros((len(places), 3))
        way[:, 2] = -1.0

        def look(piece: slice) -> None:
            for solid, first in self.parts:
                some = places[piece]
                here = np.flatnonzero(((some > solid.low - self.slab) & (some < solid.high + self.slab)).all(axis=1))
                if not len(here):
                    continue
                off, grows = self.of_one(solid, first, some[here])
                more = off > out[piece][here]
                out[piece.start + here[more]], way[piece.start + here[more]] = off[more], grows[more]

        _ = in_pieces(len(places), look, _AT_ONCE)
        return out.astype(np.float32), way

    def owner(self, places: Floats) -> Ints:
        """Which of its solids places lie deepest in."""
        out, best = np.zeros(len(places), dtype=np.int64), np.full(len(places), -np.inf)
        for index, (solid, _first) in enumerate(self.parts):
            here = np.flatnonzero(((places > solid.low - self.slab) & (places < solid.high + self.slab)).all(axis=1))
            if len(here):
                depth = solid.depths(places[here])[0]
                more = depth > best[here]
                out[here[more]], best[here[more]] = index, depth[more]
        return out

    def off_one(self, solid: Solid, first: _Joint | _Block | None, places: Floats, near: float) -> Floats:
        """How far within one of its solids alone places are. What is farther than ``near`` out of it is only known to be that."""
        return self._of_one(solid, first, places, near)[0]

    def of_one(self, solid: Solid, first: _Joint | _Block | None, places: Floats) -> tuple[Floats, Floats]:
        """The same, and which way that grows."""
        return self._of_one(solid, first, places, 2.0 * self.step)

    def _of_one(self, solid: Solid, first: _Joint | _Block | None, places: Floats, near: float) -> tuple[Floats, Floats]:
        depth, next_, looks, others = solid.depths(places)
        out, way = np.full(len(places), -1e3), -looks
        whole = depth > _WHOLE * self.slab
        out[whole] = depth[whole]
        begin = np.flatnonzero((depth > -near) & ~whole)
        stack: list[tuple[_Joint | _Block | None, Ints, Floats, Floats, Floats]] = [
            (first, begin, np.full(len(begin), 1e3), np.zeros((len(begin), 3)), np.full(len(begin), 0.8))]
        while stack:
            node, here, least, side, turn = stack.pop()
            if node is None or not len(here):
                continue
            if isinstance(node, _Joint):
                off = places[here] @ node.way - node.far
                gap = _OPENS * (depth[here] - node.deep)
                for sign, child in ((-1.0, node.one), (1.0, node.two)):
                    within = sign * off + np.minimum(gap, near)
                    some = np.flatnonzero(within > -near)
                    closer = within[some] < least[some]
                    stack.append((child, here[some], np.where(closer, within[some], least[some]),
                                  np.where(closer[:, None], sign * node.way, side[some]), np.where(closer, node.turn, turn[some])))
                continue
            some = places[here]
            back = node.back + (some - node.middle) @ node.lean
            # Each of the two walls about a place stands back by its own measure, or a rim is a thin lip.
            walls = [(far - back * stands, -look - node.lean * stands[:, None])
                     for far, look in ((depth[here], looks[here]), (np.minimum(next_[here], 1e3), others[here]))
                     for stands in (1.0 - 0.7 * np.clip((look[:, 2] - _LEVEL) / 0.15, 0.0, 1.0),)]
            first_ = walls[0][0] <= walls[1][0]
            face, grows = np.where(first_, walls[0][0], walls[1][0]), np.where(first_[:, None], walls[0][1], walls[1][1])
            for way_, far in zip(node.cuts, node.far, strict=True):
                cut = far - some @ way_
                closer = cut < face
                face, grows = np.where(closer, cut, face), np.where(closer[:, None], -way_, grows)
            # What is off its edges: a little everywhere, and flat chips, deepest at one place.
            past = some @ node.along.T - node.at
            chips = node.chip - node.runs * np.abs(past)
            most = chips.argmax(axis=1)
            each = np.arange(len(here))
            worn = chips[each, most]
            slopes = (-node.runs[most] * np.sign(past[each, most]))[:, None] * node.along[most]
            least_, slopes = 0.012 * self.slab, np.where((worn > 0.012 * self.slab)[:, None], slopes, 0.0)
            worn = np.maximum(worn, least_)
            over, under = np.cos(turn), np.sin(turn)
            # The nearest of: its face, the gap beside it, the edge between those two, and the edge between two walls.
            found = np.stack([face, least, over * face + under * least - worn, 0.707 * (walls[0][0] + walls[1][0]) - 1.4 * worn])
            which = found.argmin(axis=0)
            value = found[which, each]
            better = value > out[here]
            if not better.any():
                continue
            rows = here[better]
            out[rows] = value[better]
            ways = np.stack([grows, side, over[:, None] * grows + under[:, None] * side - slopes, 0.707 * (walls[0][1] + walls[1][1]) - 1.4 * slopes])
            way[rows] = ways[which, each][better]
        out = np.maximum(out, -near)
        return out, way / np.maximum(np.linalg.norm(way, axis=1), 1e-9)[:, None]


def _broken(solid: Solid, middle: Floats, half: Floats, back: float, slab: float, much: float, noise: np.random.Generator) -> tuple[Floats, Floats]:
    """The planes that break a block where it shows: one or two wide and flat ones over its face, steep ones that take corners off, and one
    along the edge where it is at two walls. Which way each looks, and how far off it is."""
    # A block that goes through from wall to wall is as far from one as from the other: a little beside its middle one is plainly nearer.
    middle = middle + 0.004 * slab * np.array((0.61, -0.67, 0.42))
    depth, next_, look, other = (entry[0] for entry in solid.depths(middle[None]))
    ways: list[Floats] = []
    fars: list[float] = []
    wide = float(np.min(half[:2]))
    # As many as ever are thrown for each block, or a hair's breadth at one of them would change all that come after it.
    dice, share, luck, askew = noise.random((4, 4)), float(noise.uniform(0.3, 0.7)), float(noise.random()), float(noise.normal())
    if abs(depth) < 1.6 * float(half.max()) and look[2] < _LEVEL:
        across = np.cross((0.0, 0.0, 1.0), look)
        across /= max(float(np.linalg.norm(across)), 1e-9)
        up = np.cross(look, across)
        front = middle + (depth - back) * look
        # How steep a break is, how far from the middle it begins and how often there is one.
        for (least, greatest, near, far, most), (steep, begins, chance, turned) in zip(
                ((8.0, 24.0, -0.1, 0.5, 1.0), (10.0, 26.0, 0.0, 0.6, 0.6), (28.0, 55.0, 0.55, 0.9, 0.8), (28.0, 55.0, 0.6, 0.95, 0.6)), dice.tolist(), strict=True):
            if chance > most * (0.45 + 0.55 * much):
                continue
            steep, begins, turned = least + steep * (greatest - least), near + begins * (far - near), 2.0 * math.pi * turned
            to = math.cos(turned) * across + math.sin(turned) * up
            tall = 1.0 / max(abs(math.cos(turned)) / max(wide, 1e-9), abs(math.sin(turned)) / max(float(half[2]), 1e-9))  # how far it is to its border
            way = math.cos(math.radians(steep)) * look + math.sin(math.radians(steep)) * to
            ways.append(way)
            fars.append(float(way @ (front + begins * tall * to)))
    meet = float(look @ other)
    if next_ < 1.2 * float(half.max()) and abs(meet) < 0.97:
        # The place on the edge beside its middle, by how far it is to either wall.
        a = (depth - next_ * meet) / (1.0 - meet * meet)
        edge = middle + a * look + (next_ - depth * meet) / (1.0 - meet * meet) * other
        along = np.cross(look, other)
        way = share * look + (1.0 - share) * other + askew * 0.16 * along
        way /= np.linalg.norm(way)
        gone = min(slab, 2.0 * wide) * (0.03 + 0.24 * much * luck ** 1.3) * (0.45 if max(look[2], other[2]) > _LEVEL else 1.0)
        ways.append(way)
        fars.append(float(way @ edge) - gone)
    return np.array(ways, dtype=np.float64).reshape(-1, 3), np.array(fars, dtype=np.float64)


def _parted(solid: Solid, slab: float, much: float, steps: float, step: float, seed: int, dip: Floats, noise: np.random.Generator) -> _Joint | _Block:
    """The joints of a solid: along its greatest wall, and beds across, which ``dip`` one way in all of a cliff."""
    about = solid.about()
    bed = dip + (*(0.02 * noise.normal(size=2)), 1.0)
    bed /= np.linalg.norm(bed)
    wall = np.array((math.cos(about), math.sin(about), 0.0))
    wall -= (wall @ bed) * bed
    wall /= np.linalg.norm(wall)
    # The joints across a wall do not meet it squarely: what they part is a wedge, and no box.
    aside = np.cross(wall, bed) + float(noise.choice((-1.0, 1.0)) * noise.uniform(0.15, 0.5)) * wall
    axes = np.array((aside / np.linalg.norm(aside), wall, bed))
    back_to = np.linalg.inv(axes)  # what is so far along each of them, as a place
    shape = np.array((1.0, 1.0, 1.75 - 1.15 * steps))  # how tall a block is beside its width
    corners = solid.form.positions @ axes.T

    def part(low: Floats, high: Floats, level: int) -> _Joint | _Block:
        wide = (high - low) / shape
        size = float(np.prod(wide)) ** (1.0 / 3.0) / slab
        middle = back_to @ (0.5 * (low + high))
        # Whole stretches are calm, and others are broken small.
        calm = float(np.clip((noise_at((middle / (2.6 * slab))[None], seed)[0] - 0.36) / 0.28, 0.0, 1.0))
        stops = 1.0 if size < 0.42 else (0.25 + 0.6 * calm if size < 0.8 else 0.1 + 0.55 * calm if size < 1.6 else 0.35 * calm if size < 2.6 else 0.0)
        if level > 14 or (noise.random() < stops * (1.25 - 0.5 * much) and float(wide.max()) < 2.6 * float(wide.min())):
            back = 0.0 if noise.random() < 0.3 else slab * (0.02 + 0.15 * much) * float(noise.random()) ** 1.4 * min(size, 1.3)
            if size < 1.0 and noise.random() < 0.10 * much:
                back += 0.45 * slab * size  # one that fell out
            back = round(back / (2.0 * step)) * 2.0 * step  # a ledge less deep than two cells comes out as teeth
            turned = np.radians(noise.normal(size=2) * (4.0 + 7.0 * much) / max(size, 0.7))
            lean = turned[0] * axes[0] + 0.5 * turned[0] * axes[1] + 0.6 * turned[1] * axes[2]
            reach = float(np.abs(back_to.T @ lean) @ (high - low)) * 0.5
            most = (0.1 + 0.14 * much) * slab * min(size, 1.5)
            lean *= min(1.0, most / max(reach, 1e-9))
            reach = min(reach, most)
            many = 2 + int(noise.integers(0, 4))
            along = noise.normal(size=(many, 3)) * (1.0, 1.0, 1.6) @ axes
            along /= np.linalg.norm(along, axis=1)[:, None]
            spots = (low + noise.random((many, 3)) * (high - low)) @ back_to.T
            chip = slab * (0.015 + 0.2 * much * noise.random(many) ** 2.5) * min(size, 1.2)
            # It stands farthest out at a corner, and nothing of it is before the wall that was drawn.
            cuts, far = _broken(solid, middle, 0.5 * (high - low), back + 0.5 * reach, slab, much, noise)
            return _Block(back + reach, lean, middle, along, np.einsum("nk,nk->n", spots, along), chip, noise.uniform(0.12, 0.6, many), cuts, far)
        chosen = int(np.argmax(wide * (0.75 + 0.5 * noise.random(3))))
        share = float(noise.uniform(0.27, 0.73))
        at = low[chosen] + share * (high[chosen] - low[chosen])
        way = axes[chosen] + (noise.normal(size=3) * ((0.05, 0.05, 0.04) if chosen < 2 else (0.045, 0.045, 0.0))) @ axes
        if chosen < 2 and 0.5 < size < 2.6 and noise.random() < 0.2 + 0.15 * much:
            way += float(noise.choice((-1.0, 1.0)) * noise.uniform(0.3, 0.75)) * axes[2]  # aslant: wedges, or it is masonry
        way /= np.linalg.norm(way)
        spot = low + 0.5 * (high - low)
        spot[chosen] = at
        deep = 0.0 if noise.random() < 0.28 else slab * (0.05 + 0.13 * float(noise.random())) * min(max(size, 0.6), 2.0)
        first, last = high.copy(), low.copy()
        first[chosen] = last[chosen] = at
        return _Joint(way, float(way @ (back_to @ spot)), deep, float(noise.uniform(0.5, 1.05)), part(low, first, level + 1), part(last, high, level + 1))

    return part(corners.min(axis=0) - 0.1 * step, corners.max(axis=0) + 0.1 * step, 0)


def solids(positions: Floats, triangles: Ints) -> list[Solid]:
    """The solids that a thing was drawn as."""
    label = np.asarray(components(len(positions), np.concatenate([triangles[:, :2], triangles[:, 1:]])), dtype=np.int64)
    out: list[Solid] = []
    for one in np.unique(label[triangles[:, 0]]):
        own = triangles[label[triangles[:, 0]] == one]
        used, index = np.unique(own, return_inverse=True)
        if len(used) >= 4:
            out.append(Solid.of(Surface(positions[used], index.reshape(-1, 3))))
    return out


def split(positions: Floats, triangles: Ints, slab: float, step: float, much: float, steps: float,
          noise: np.random.Generator) -> tuple[npt.NDArray[np.float32], Floats, Crags]:
    """What was drawn, broken along joints: a grid of how far within the rock places are, where the grid begins, and the rock."""
    seed = int(noise.integers(1 << 16))
    turned = noise.random() * 2.0 * math.pi
    dip = float(noise.uniform(0.05, 0.13)) * np.array((math.cos(turned), math.sin(turned), 0.0))
    rock = Crags([(solid, _parted(solid, slab, much, steps, step, seed, dip, noise)) for solid in solids(positions, triangles)], slab, step)
    return *gridded(rock, positions), rock


def gridded(rock: Crags, positions: Floats) -> tuple[npt.NDArray[np.float32], Floats]:
    """A grid of how far within a rock places are, and where the grid begins."""
    step, parts = rock.step, rock.parts
    low, high = positions.min(axis=0) - 2.37 * step, positions.max(axis=0) + 2.37 * step
    dims = np.ceil((high - low) / step).astype(np.int64) + 1
    grid = np.full(tuple(dims), -1.0, dtype=np.float32)
    # First roughly, then finer: only near the rock's skin is there anything to find out, and nowhere that is within another solid.
    begins = [np.maximum(np.floor((solid.low - low) / step).astype(np.int64) - 2, 0) // 4 for solid, _first in parts]
    ends = [-(-np.minimum(np.ceil((solid.high - low) / step).astype(np.int64) + 3, dims) // 4) for solid, _first in parts]

    def sorted_out(solid: Solid, first: _Joint | _Block | None, cells: Ints, wide: int) -> tuple[Ints, Ints]:
        """Which cells of so many places across are all within the rock, and which may be at its skin."""
        middles = low + step * (wide * cells + 0.5 * (wide - 1))
        reach = 1.35 * 0.87 * wide * step  # half across a cell, and it grows no faster than that
        about = np.concatenate(in_pieces(len(cells), lambda here: rock.off_one(solid, first, middles[here], 1.05 * reach), _AT_ONCE)) if len(cells) else np.empty(0)
        return cells[about >= reach], cells[np.abs(about) < reach]

    def parts_of(cells: Ints, wide: int) -> Ints:
        """The places in cells, or the cells that are half as wide."""
        return (wide * cells[:, None] + np.stack(np.meshgrid(*(np.arange(wide),) * 3, indexing="ij"), axis=-1).reshape(-1, 3)).reshape(-1, 3)

    def fill(cells: Ints, wide: int) -> None:
        spots = parts_of(cells, wide)
        grid[tuple(spots[(spots < dims).all(axis=1)].T)] = 4.0 * step

    skin: list[Ints] = []
    taken = np.zeros(tuple(-(-dims // 4)), dtype=np.bool_)
    for (solid, first), begin, end in zip(parts, begins, ends, strict=True):
        cells = begin + np.stack(np.meshgrid(*(np.arange(n) for n in end - begin), indexing="ij"), axis=-1).reshape(-1, 3)
        full, some = sorted_out(solid, first, cells, 4)
        taken[tuple(full.T)] = True
        skin.append(some)
    fill(np.argwhere(taken), 4)
    for (solid, first), some in zip(parts, skin, strict=True):
        full, some = sorted_out(solid, first, parts_of(some[~taken[tuple(some.T)]], 2), 2)
        fill(full, 2)
        spots = parts_of(some, 2)
        spots = spots[(spots < dims).all(axis=1)]
        spots = spots[grid[tuple(spots.T)] < 4.0 * step]
        if len(spots):
            found = np.concatenate(in_pieces(len(spots), lambda here, solid=solid, first=first, spots=spots:
                                             rock.off_one(solid, first, low + step * spots[here], 2.0 * step).astype(np.float32), _AT_ONCE))
            grid[tuple(spots.T)] = np.maximum(grid[tuple(spots.T)], found)
    grid[[0, -1]] = grid[:, [0, -1]] = grid[:, :, [0, -1]] = -1.0
    return grid, low
