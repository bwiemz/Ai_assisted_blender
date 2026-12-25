# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownArgumentType=false

"""
Which part of a town is what: its blocks shared out among districts.

A district is a few blocks side by side that are one kind of place: a market, homes, works. A plan
(``PLANS``) says how much of a town each kind takes; ``zone`` finds where. The market is in the
middle and the shops round it, works lie to one side with the villas on the other, farms are at the
rim, and works never stand next to villas. What is left over is homes, cut into districts of a few
blocks each, so that each can be made anew by itself.

Numbers only: nothing here is made in the file. ``town`` builds the districts.
"""

from __future__ import annotations

__all__ = ("DISTRICTS", "PLANS", "District", "Zone", "beside", "zone")

import math
import random
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, cast

import numpy as np
import numpy.typing as npt

from .._numbers import number, shown, whole
from ..schema import suggest

Floats = npt.NDArray[np.float64]


@dataclass(frozen=True)
class District:
    """
    A kind of district: where in a town it belongs and what stands on it.

    What a kind leaves None is as the town's own settings have it.

    :ivar where: 0 is the middle of the town, 1 its rim.
    :ivar side: 1 is the works' side of the town, -1 the far one, 0 all round.
    :ivar patch: The most blocks one district of it has.
    :ivar room: The narrowest block it takes, metres (``room_of``).
    :ivar apart: The kinds it never stands beside.
    :ivar style: The houses' style, in a town of European houses if ``western``.
    :ivar floors: The fewest and most floors.
    :ivar raised: Floors more than the town's houses have.
    :ivar frontage: How wide the lots are, metres; 0 leaves a block whole.
    :ivar gap: Metres between the houses.
    :ivar setback: Metres between the pavement and the houses.
    :ivar shops: Its houses have shop windows, where their style has any.
    :ivar least, most: The smallest and largest house, front and depth, metres.
    :ivar models: The most different houses it is given: large ones take long to build.
    :ivar ground: What its blocks are laid with: GRASS, PAVING or HARD.
    :ivar bounds: What stands round its lots: a HEDGE, a FENCE behind the houses, a WALL round the block, or nothing.
    :ivar trees: Trees in its gardens and squares, for each 100 square metres.
    """

    label: str
    note: str
    where: float
    side: int = 0
    patch: int = 6
    room: float = 0.0
    apart: tuple[str, ...] = ()
    style: str | None = None
    western: bool = False
    floors: tuple[int, int] | None = None
    raised: int = 0
    frontage: float | None = None
    gap: float | None = None
    setback: float | None = None
    shops: bool = True
    least: tuple[int, int] = (5, 6)
    most: tuple[int, int] = (18, 14)
    models: int = 64
    ground: str = "GRASS"
    bounds: str = ""
    trees: float = 0.0


#: The kinds of district there are.
DISTRICTS: dict[str, District] = {
    "MARKET": District("Market", "An open square with stalls, a fountain and benches", 0.0, patch=1, room=18.0, frontage=0.0,
                       ground="PAVING", trees=0.35),
    "CIVIC": District("Civic", "One great hall and its tower, standing free", 0.15, patch=1, room=30.0, style="GOTHIC", western=True,
                      floors=(2, 2), frontage=0.0, gap=16.0, setback=9.0, least=(12, 10), most=(34, 18), models=1,
                      ground="PAVING", trees=0.5),
    "SHOPS": District("Shops", "Tall narrow houses wall to wall along the busiest streets", 0.2, patch=5, raised=1,
                      frontage=9.0, gap=0.0, setback=0.0, ground="PAVING"),
    "TOWERS": District("Towers", "Glass towers standing free on paving", 0.15, patch=4, room=30.0, style="MODERN", floors=(8, 16),
                       frontage=30.0, gap=8.0, setback=6.0, least=(12, 10), most=(26, 20), models=4, ground="PAVING", trees=0.5),
    "HOMES": District("Homes", "The town's own houses, with their back gardens", 0.5, patch=6, shops=False, bounds="FENCE",
                      trees=0.5),
    "VILLAS": District("Villas", "Large houses, each in a garden behind a hedge", 0.75, side=-1, patch=5, room=25.0, apart=("WORKS",),
                       floors=(2, 2), frontage=22.0, gap=7.0, setback=6.0, shops=False, least=(8, 7), most=(16, 11),
                       bounds="HEDGE", trees=0.7),
    "PARK": District("Park", "Paths, trees and benches about a pond, a fountain or a bandstand", 0.45, patch=2, frontage=0.0,
                     trees=0.9),
    "WORKS": District("Works", "Halls, chimneys and yards behind a wall", 0.85, side=1, patch=5, room=28.0, apart=("VILLAS", "CIVIC"),
                      style="INDUSTRIAL", floors=(1, 2), frontage=36.0, gap=6.0, setback=5.0, least=(12, 9), most=(30, 20),
                      models=6, ground="HARD", bounds="WALL"),
    "FARMS": District("Farms", "Fields in rows, with a farmhouse and a barn", 1.0, patch=4, room=25.0, apart=("TOWERS",), style="COTTAGE",
                      western=True, floors=(1, 2), frontage=34.0, gap=4.0, setback=5.0, least=(8, 7), most=(12, 9), models=3,
                      bounds="FENCE", trees=0.12),
}

#: How much of a town each kind of district takes, by plan: a share of its blocks. HOMES have what is left.
PLANS: dict[str, dict[str, float]] = {
    "MARKET_TOWN": {"MARKET": 0.04, "CIVIC": 0.03, "SHOPS": 0.14, "WORKS": 0.1, "FARMS": 0.12, "VILLAS": 0.12, "PARK": 0.07},
    "VILLAGE": {"MARKET": 0.05, "CIVIC": 0.03, "FARMS": 0.45, "VILLAS": 0.06, "PARK": 0.03},
    "CITY": {"TOWERS": 0.18, "MARKET": 0.03, "CIVIC": 0.03, "SHOPS": 0.2, "WORKS": 0.12, "VILLAS": 0.06, "PARK": 0.08},
    "FACTORY_TOWN": {"MARKET": 0.03, "SHOPS": 0.08, "WORKS": 0.36, "FARMS": 0.04, "PARK": 0.05},
}
_FIRST = "MARKET"  # a town has one as soon as there is a block to spare
_LEAST_BLOCKS = 4  # fewer have no room for a market


@dataclass(frozen=True)
class Zone:
    """
    One district of a town.

    :ivar name: What it is called: its kind, numbered where there are several.
    :ivar kind: A name in ``DISTRICTS``.
    :ivar blocks: Its blocks, by their places in the town's.
    """

    name: str
    kind: str
    blocks: tuple[int, ...]


def middle_of(outline: Floats) -> tuple[Floats, float]:
    """An outline's middle (its centre of area) and its area."""
    after = np.roll(outline, -1, axis=0)
    cross = outline[:, 0] * after[:, 1] - after[:, 0] * outline[:, 1]
    twice = float(cross.sum())
    if abs(twice) < 1e-9:
        return outline.mean(axis=0), 0.0
    return ((outline + after) * cross[:, None]).sum(axis=0) / (3.0 * twice), 0.5 * abs(twice)


def room_of(outline: Floats) -> float:
    """How wide a block is, about: across a long one, and across the circle that fits into one with three sides or four."""
    round_ = float(np.linalg.norm(np.roll(outline, -1, axis=0) - outline, axis=1).sum())
    return 4.0 * middle_of(outline)[1] / max(round_, 1e-9)


def beside(sides: Sequence[Sequence[int]]) -> list[set[int]]:
    """Each block's neighbours: those with a road between them. ``sides`` has the road along each side of each block."""
    along: dict[int, list[int]] = {}
    for block, roads in enumerate(sides):
        for road in set(roads):
            along.setdefault(road, []).append(block)
    found: list[set[int]] = [set() for _ in sides]
    for blocks in along.values():
        for a in blocks:
            found[a].update(b for b in blocks if b != a)
    return found


def _counts(shares: Mapping[str, float], total: int) -> dict[str, int]:
    """How many of ``total`` blocks each kind gets: whole ones that come nearest the shares, HOMES the rest."""
    wanted = {**shares, "HOMES": max(0.0, 1.0 - sum(shares.values()))}
    exact = {kind: share * total for kind, share in wanted.items()}
    found = {kind: math.floor(count + 1e-9) for kind, count in exact.items()}
    if _FIRST in found and total >= _LEAST_BLOCKS:
        found[_FIRST] = max(1, found[_FIRST])
    order = sorted(exact, key=lambda kind: found[kind] - exact[kind])  # the most still owed first
    for kind in order[:max(0, total - sum(found.values()))]:
        found[kind] += 1
    over = sum(found.values()) - total
    if over > 0:
        found["HOMES"] = max(0, found["HOMES"] - over)
    return found


class _Land:
    """The blocks being shared out."""

    def __init__(self, outlines: Sequence[Floats], links: Sequence[set[int]], seed: int) -> None:
        middles = np.array([middle_of(outline)[0] for outline in outlines])
        self.middles: Floats = middles
        self.room: list[float] = [room_of(outline) for outline in outlines]
        self.links: Sequence[set[int]] = links
        self.kind: list[str] = [""] * len(middles)  # what each has become
        self.chance: random.Random = random.Random(seed)
        reach = np.maximum(np.abs(middles).max(axis=0), 1e-9)
        out = np.abs(middles) / reach
        round_ = np.linalg.norm(middles, axis=1)
        self.out: Floats = 0.5 * out.max(axis=1) + 0.5 * round_ / max(float(round_.max()), 1e-9)  # 0 the middle, 1 the rim
        turn = self.chance.uniform(-math.pi, math.pi)
        self.works: Floats = middles / reach @ np.array((math.cos(turn), math.sin(turn)))  # towards the works' side
        self.fancy: Floats = np.array([self.chance.uniform(0.0, 0.12) for _ in middles])
        self.size: float = float(np.median([min((float(np.linalg.norm(middles[a] - middles[b])) for b in near), default=1.0)
                                            for a, near in enumerate(links)]))  # from block to block

    def fits(self, kind: str) -> Floats:
        """How well each block suits a kind."""
        entry = DISTRICTS[kind]
        return -np.abs(self.out - entry.where) + 0.45 * entry.side * self.works + self.fancy

    def allowed(self, block: int, kind: str) -> bool:
        """Whether a block is free, wide enough, and next to nothing the kind must keep away from."""
        return not self.kind[block] and self.room[block] >= DISTRICTS[kind].room and not any(
            self.kind[near] in DISTRICTS[kind].apart or kind in DISTRICTS[self.kind[near]].apart
            for near in self.links[block] if self.kind[near])

    def grow(self, kind: str, count: int, start: int, score: Floats) -> list[int]:
        """Up to ``count`` blocks side by side from ``start``, the best first, a compact lot of them."""
        taken = [start]
        self.kind[start] = kind
        while len(taken) < count:
            edge = {near for block in taken for near in self.links[block] if self.allowed(near, kind)}
            if not edge:
                break
            best = max(sorted(edge), key=lambda block: float(score[block])
                       + 0.3 * sum(near in taken for near in self.links[block])
                       - 0.2 * float(np.linalg.norm(self.middles[block] - self.middles[taken].mean(axis=0))) / self.size)
            self.kind[best] = kind
            taken.append(best)
        return taken


def _parted(land: _Land, blocks: Sequence[int], most: int) -> list[list[int]]:
    """Blocks cut into compact lots of ``most`` at the most, each of them side by side."""
    left, found = set(blocks), cast("list[list[int]]", [])
    while left:
        # One stretch of blocks side by side at a time.
        stretch, todo = set[int](), [min(left)]
        while todo:
            block = todo.pop()
            if block not in stretch:
                stretch.add(block)
                todo += [near for near in land.links[block] if near in left]
        left -= stretch
        parts = math.ceil(len(stretch) / most)
        ordered = sorted(stretch)
        seeds = [max(ordered, key=lambda block: float(land.out[block]))]
        while len(seeds) < parts:
            seeds.append(max((b for b in ordered if b not in seeds), key=lambda block: min(
                float(np.linalg.norm(land.middles[block] - land.middles[seed])) for seed in seeds)))
        lots, free = [[seed] for seed in seeds], stretch - set(seeds)
        growing = True
        while growing:  # the smallest that can grow takes the block nearest its middle
            growing = False
            for lot in sorted(lots, key=len):
                edge = sorted({near for block in lot for near in land.links[block] if near in free})
                if edge and len(lot) < most:
                    at = land.middles[lot].mean(axis=0)
                    best = min(edge, key=lambda block: float(np.linalg.norm(land.middles[block] - at)))
                    lot.append(best)
                    free.remove(best)
                    growing = True
                    break
        found += lots
        left |= free  # shut in by lots that are full
    return found


def _told(places: Sequence[Mapping[str, Any]], outlines: Sequence[Floats], middles: Floats) -> list[tuple[str, list[int]]]:
    """The districts that are given by place, each with the blocks it covers; a later one covers an earlier."""
    from ..landscape.painted import covers  # maps come with the landscapes

    across = 2.0 * float(np.abs(np.concatenate(outlines)).max())
    owner: dict[int, int] = {}
    kinds: list[str] = []
    for k, place in enumerate(places):
        if not isinstance(cast(object, place), Mapping):
            raise TypeError(f"places[{k}] must be a dict of 'what' and where, not {shown(place)}")
        kind = place.get("what")
        if not isinstance(kind, str) or kind not in DISTRICTS:
            raise ValueError(f"places[{k}]: unknown district {shown(kind)}{suggest(str(kind), DISTRICTS)}; one of "
                             f"{', '.join(DISTRICTS)}")
        kinds.append(kind)
        inside = np.flatnonzero(covers(place, middles[:, 0], middles[:, 1], across, f"places[{k}]")).tolist()
        if not inside and "at" in place:  # the block it is on, or the nearest
            inside = [int(np.argmin(np.linalg.norm(middles - np.asarray(place["at"], dtype=np.float64)[:2], axis=1)))]
        for block in inside:
            owner[block] = k
    return [(kind, blocks) for k, kind in enumerate(kinds) if (blocks := sorted(b for b, by in owner.items() if by == k))]


def named(kinds: Sequence[str]) -> list[str]:
    """What districts of these kinds are called: by their kind, numbered where there are several."""
    count, seen = Counter(kinds), Counter[str]()
    found: list[str] = []
    for kind in kinds:
        seen[kind] += 1
        found.append(DISTRICTS[kind].label + (f" {seen[kind]}" if count[kind] > 1 else ""))
    return found


def zone(outlines: Sequence[Floats], sides: Sequence[Sequence[int]], plan: str | Mapping[str, float] = "MARKET_TOWN", *,
         places: Sequence[Mapping[str, Any]] = (), seed: int = 0) -> list[Zone]:
    """
    Share a town's blocks out among districts.

    :param outlines: The blocks (``city.blocks``), about the town's middle.
    :param sides: The road along each side of each block, by which its neighbours are known.
    :param plan: A name in ``PLANS``, or the share of the blocks each kind takes; HOMES have what is left.
    :param places: Districts where you say: each a dict of ``what`` (a name in ``DISTRICTS``) and where, as a
        landscape's painted map has it: ``at`` (x, y) and ``radius``, ``area`` (corners), or ``path`` and
        ``width``. A block is in it if its middle is. The plan shares out the rest.
    :param seed: Which side the works are on, and which of the places that suit a kind it gets.
    :return: The districts. Every block is in one, and a district's blocks are side by side unless ``places`` has
        them otherwise.
    :raises TypeError: For a plan or place of the wrong type.
    :raises ValueError: For an unknown plan or kind, a share under 0, shares over 1 in all, or a place without a where.
    """
    if isinstance(plan, str):
        if plan not in PLANS:
            raise ValueError(f"plan: unknown {shown(plan)}{suggest(plan, PLANS)}; one of {', '.join(PLANS)}")
        shares: Mapping[str, float] = PLANS[plan]
    elif isinstance(cast(object, plan), Mapping):
        shares = _shares(plan)
    else:
        raise TypeError(f"plan must be a name or a dict of kind -> share, not {shown(plan)}")
    start = whole(seed, "seed", low=0)
    if not outlines:
        return []
    land = _Land(outlines, beside(sides), start)
    middles = land.middles
    found = _told(places, outlines, middles) if places else []
    for kind, blocks in found:
        for block in blocks:
            land.kind[block] = kind
    owed = _counts(shares, len(outlines))
    for kind, blocks in found:
        owed[kind] = max(0, owed.get(kind, 0) - len(blocks))
    for kind in shares:
        left, patch = min(owed[kind], land.kind.count("")), DISTRICTS[kind].patch
        lots = math.ceil(left / patch)
        mine: list[int] = [block for each, blocks in found if each == kind for block in blocks]
        while left:
            score = land.fits(kind)
            if mine:  # another of them is somewhere else, a second market well away
                away = np.linalg.norm(middles[:, None] - middles[mine], axis=2).min(axis=1) / land.size
                score = score + (0.9 * np.minimum(away / 5.0, 1.0) if patch <= 2 else 0.35 * np.minimum(away / 3.0, 1.0))
            free = [block for block in range(len(outlines)) if land.allowed(block, kind)]
            if not free:
                break  # nowhere it may stand: homes have it
            best = max(free, key=lambda block: float(score[block]))
            blocks = land.grow(kind, min(patch, math.ceil(left / max(1, lots))), best, score)
            left, lots = left - len(blocks), lots - 1
            mine += blocks
            found.append((kind, sorted(blocks)))
    rest = [block for block, kind in enumerate(land.kind) if not kind]
    found += [("HOMES", sorted(blocks)) for blocks in _parted(land, rest, DISTRICTS["HOMES"].patch)]
    names = named([kind for kind, _blocks in found])
    return [Zone(name, kind, tuple(blocks)) for name, (kind, blocks) in zip(names, found, strict=True)]


def _shares(plan: Mapping[str, float]) -> dict[str, float]:
    """A plan of your own, checked."""
    shares: dict[str, float] = {}
    for kind, share in plan.items():
        if kind not in DISTRICTS:
            raise ValueError(f"plan: unknown district {shown(kind)}{suggest(str(kind), DISTRICTS)}; one of {', '.join(DISTRICTS)}")
        if kind != "HOMES":  # they have the rest whatever is said
            shares[kind] = number(share, f"plan[{kind!r}]", low=0.0, high=1.0)
    if sum(shares.values()) > 1.0 + 1e-9:
        raise ValueError(f"plan: its shares make {sum(shares.values()):.3g} in all, over 1")
    return shares


def again(zones: Sequence[Zone], index: int, kind: str) -> Zone:
    """One of the districts as another kind, with a name the others do not have."""
    was = zones[index]
    if kind == was.kind:
        return was
    label, names = DISTRICTS[kind].label, {each.name for k, each in enumerate(zones) if k != index}
    if label not in names and f"{label} 1" not in names:
        return replace(was, name=label, kind=kind)
    free = next(k for k in range(2, len(zones) + 3) if f"{label} {k}" not in names)
    return replace(was, name=f"{label} {free}", kind=kind)
