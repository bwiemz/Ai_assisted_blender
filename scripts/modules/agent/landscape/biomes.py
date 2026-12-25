# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportPrivateUsage=false
"""
Biomes: what grows where, and the ground under it.

A climate gives every place a temperature (colder with height) and a moisture (from its water, the
rain its hills catch and the lee they make). Each biome has a temperature and a moisture it is at
home in, and holds the places nearest to them, fading into the next one. Rock on the steeps, sand
at the water's edge and snow in the cold lie over them all. How they go over into one another, and how
what grows minds its place and its neighbours, is in ``_rules``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import cast

import numpy as np
import numpy.typing as npt

from .._numbers import number, shown, whole
from .._result import returns
from ..terrain import (
    Heightfield,
    _bilinear,
    _fbm,
    _near,
    _normalised,
    _smoothstep,
    scatter,
)
from ._rules import (
    COLD,
    WETTER,
    Site,
    between,
    climate_of,
    eased,
    mingled,
    widened,
)
from .plants import KINDS, TREES
from .rivers import LAKE, RIVER, SEA, Waters

__all__ = (
    "BIOMES",
    "CLIMATES",
    "Biome",
    "Cover",
    "Plant",
    "cover",
   
    "plant",
)

F32 = npt.NDArray[np.float32]
Floats = npt.NDArray[np.float64]
Colour = tuple[float, float, float]


@dataclass(frozen=True)
class Plant:
    """
    One kind of thing a biome is planted with.

    :ivar kind: One of ``plants.KINDS``.
    :ivar density: How many to a hectare (100 x 100 m) where the biome is all there is.
    :ivar height: The shortest and the tallest, metres.
    :ivar spacing: The least distance between two, metres.
    :ivar steepest: The steepest ground it holds on to, degrees.
    :ivar clumped: 0 (spread evenly) to 1 (in groups with bare ground between).
    :ivar water: Below 0, only within that many metres of a river or lake; above 0, no nearer than
        that; 0 anywhere dry.
    :ivar shade: -1 (wants the open sky) to 1 (wants the shade of trees); by default what its kind likes
        (``LIKES``). This, ``border`` and ``wild`` count where ``plant`` is asked for ``ecology``.
    :ivar border: How much it likes the borders of woods, 0 to 1; by default what its kind likes.
    :ivar wild: It only grows there with ``ecology``.
    """

    kind: str
    density: float
    height: tuple[float, float]
    spacing: float = 0.0
    steepest: float = 35.0
    clumped: float = 0.4
    water: float = 0.0
    shade: float | None = None
    border: float | None = None
    wild: bool = False

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(f"unknown plant kind {self.kind!r} (kinds: {', '.join(KINDS)})")
        _ = number(self.density, "Plant.density", low=0.0, high=100_000.0)
        _ = number(self.spacing, "Plant.spacing", low=0.0)
        _ = number(self.clumped, "Plant.clumped", low=0.0, high=1.0)
        if self.shade is not None:
            _ = number(self.shade, "Plant.shade", low=-1.0, high=1.0)
        if self.border is not None:
            _ = number(self.border, "Plant.border", low=0.0, high=1.0)
        low, high = self.height
        if not 0.0 < low <= high:
            raise ValueError(f"Plant.height must be a shortest and a tallest over 0, not {self.height}")


@dataclass(frozen=True)
class Biome:
    """
    A biome.

    :ivar temperature: The yearly mean it is at home in, degrees Celsius.
    :ivar moisture: The moisture it is at home in, 0 (desert) to 1 (bog).
    :ivar ground: Two colours (linear RGB) its ground is patched with.
    :ivar rock: Its bare rock's colour.
    :ivar plants: What it is planted with.
    :ivar natural: Whether a climate brings it by itself, or only naming it does.
    """

    temperature: float
    moisture: float
    ground: tuple[Colour, Colour]
    rock: Colour = (0.17, 0.155, 0.135)
    plants: tuple[Plant, ...] = ()
    natural: bool = True


def _banks(reeds: float, *more: Plant) -> tuple[Plant, ...]:
    """What grows in the shallows and along the water, with ``ecology``."""
    return (Plant("REED", reeds, (1.0, 2.1), steepest=20.0, clumped=0.9, water=-5.0, wild=True), *more)


#: The biomes there are, by name. Add to it, or give ``cover`` a table of your own.
BIOMES: dict[str, Biome] = {
    "SNOW": Biome(-12.0, 0.5, ((0.72, 0.77, 0.83), (0.8, 0.83, 0.87)), (0.14, 0.14, 0.15),
                  (Plant("BOULDER", 5, (0.6, 2.2)),)),
    "TUNDRA": Biome(-4.0, 0.4, ((0.1, 0.095, 0.045), (0.16, 0.13, 0.075)), (0.16, 0.155, 0.15),
                    (Plant("BOULDER", 22, (0.4, 1.8)), Plant("DRY_GRASS", 700, (0.15, 0.35)),
                     Plant("BUSH", 25, (0.3, 0.6)), Plant("BUSH", 160, (0.4, 0.9), water=-14.0, wild=True))),
    "TAIGA": Biome(3.0, 0.55, ((0.05, 0.065, 0.025), (0.085, 0.075, 0.035)), (0.15, 0.145, 0.135),
                   (Plant("PINE", 230, (8, 17), 3.2, 40.0), Plant("SNOWY_PINE", 12, (8, 15), 3.2, 40.0),
                    Plant("BOULDER", 14, (0.5, 1.8)), Plant("FERN", 160, (0.4, 0.8)), Plant("GRASS", 300, (0.25, 0.5)),
                    Plant("DEAD_TREE", 6, (5, 11), 3.0, wild=True), Plant("BUSH", 45, (0.5, 1.2), wild=True),
                    *_banks(2500, Plant("BIRCH", 90, (6, 11), 3.0, water=-14.0, wild=True)))),
    "MEADOW": Biome(8.0, 0.45, ((0.075, 0.12, 0.028), (0.12, 0.145, 0.04)), (0.18, 0.17, 0.15),
                    (Plant("GRASS", 1300, (0.3, 0.7), clumped=0.25), Plant("FLOWERS", 260, (0.3, 0.55), clumped=0.8),
                     Plant("PINE", 7, (6, 13), 5.0), Plant("BUSH", 14, (0.7, 1.4)), Plant("BOULDER", 7, (0.4, 1.6)),
                     *_banks(4500, Plant("BIRCH", 55, (6, 11), 4.0, water=-14.0, wild=True)))),
    "FOREST": Biome(12.0, 0.65, ((0.05, 0.075, 0.02), (0.085, 0.085, 0.032)), (0.15, 0.14, 0.12),
                    (Plant("OAK", 120, (7, 13), 4.5), Plant("BIRCH", 65, (8, 13), 3.5), Plant("PINE", 18, (9, 16), 4.0),
                     Plant("BUSH", 70, (0.8, 1.8)), Plant("FERN", 330, (0.4, 0.9)), Plant("GRASS", 420, (0.25, 0.5)),
                     Plant("BOULDER", 9, (0.4, 1.5)), Plant("DEAD_TREE", 4, (4, 9), 3.0, wild=True),
                     Plant("FLOWERS", 130, (0.25, 0.5), clumped=0.8, wild=True), *_banks(4000))),
    "GRASSLAND": Biome(13.0, 0.32, ((0.125, 0.135, 0.04), (0.19, 0.165, 0.065)), (0.2, 0.18, 0.145),
                       (Plant("GRASS", 1000, (0.35, 0.8), clumped=0.2), Plant("DRY_GRASS", 500, (0.35, 0.8)),
                        Plant("BUSH", 9, (0.7, 1.5)), Plant("OAK", 2, (7, 11), 8.0), Plant("BOULDER", 5, (0.4, 1.4)),
                        *_banks(4500, Plant("BIRCH", 60, (6, 11), 4.0, water=-16.0, wild=True),
                                Plant("BUSH", 90, (0.8, 2.0), water=-16.0, wild=True)))),
    "SHRUBLAND": Biome(18.0, 0.26, ((0.17, 0.135, 0.065), (0.23, 0.17, 0.09)), (0.27, 0.225, 0.165),
                       (Plant("BUSH", 95, (0.8, 2.0), 1.4), Plant("DRY_BUSH", 95, (0.6, 1.6), 1.2),
                        Plant("DRY_GRASS", 500, (0.3, 0.6)), Plant("OAK", 5, (4, 7), 6.0),
                        Plant("BOULDER", 16, (0.4, 1.9)),
                        *_banks(3500, Plant("OAK", 60, (5, 9), 4.5, water=-18.0, wild=True)))),
    "SAVANNA": Biome(25.0, 0.36, ((0.24, 0.17, 0.065), (0.3, 0.215, 0.09)), (0.25, 0.17, 0.11),
                     (Plant("ACACIA", 11, (5, 8.5), 7.0), Plant("DRY_GRASS", 1100, (0.5, 1.1), clumped=0.25),
                      Plant("DRY_BUSH", 22, (0.7, 1.6)), Plant("BOULDER", 5, (0.5, 2.2)),
                      *_banks(3500, Plant("ACACIA", 55, (5, 9), 5.0, water=-22.0, wild=True),
                              Plant("BUSH", 120, (0.8, 2.0), water=-18.0, wild=True)))),
    "DESERT": Biome(27.0, 0.06, ((0.46, 0.31, 0.165), (0.53, 0.375, 0.215)), (0.36, 0.215, 0.125),
                    (Plant("CACTUS", 9, (2.0, 5.0), 4.0), Plant("DRY_BUSH", 13, (0.4, 1.1)),
                     Plant("BOULDER", 9, (0.4, 2.4)), Plant("DEAD_TREE", 0.8, (3, 5), 10.0),
                     *_banks(3000, Plant("PALM", 90, (5, 10), 3.0, water=-14.0, wild=True),
                             Plant("GRASS", 900, (0.3, 0.7), water=-12.0, wild=True)))),
    "JUNGLE": Biome(26.5, 0.85, ((0.038, 0.065, 0.016), (0.075, 0.068, 0.026)), (0.115, 0.115, 0.09),
                    (Plant("JUNGLE_TREE", 95, (13, 23), 5.0, 42.0), Plant("PALM", 55, (6, 11), 3.5),
                     Plant("FERN", 780, (0.7, 1.7), clumped=0.2), Plant("BUSH", 150, (1.0, 2.6)),
                     Plant("BOULDER", 7, (0.5, 1.8)), *_banks(3500))),
    "SWAMP": Biome(17.0, 0.97, ((0.042, 0.05, 0.022), (0.065, 0.058, 0.032)), (0.12, 0.115, 0.1),
                   (Plant("REED", 1100, (1.1, 2.2), steepest=12.0, clumped=0.6), Plant("DEAD_TREE", 22, (4, 8), 4.0, 14.0),
                    Plant("BIRCH", 14, (6, 10), 4.0, 14.0), Plant("FERN", 260, (0.5, 1.0)))),
    # Those a climate does not bring by itself.
    "AUTUMN": Biome(10.0, 0.62, ((0.17, 0.09, 0.03), (0.125, 0.1, 0.035)), (0.15, 0.14, 0.12),
                    (Plant("AUTUMN_OAK", 110, (7, 13), 4.5), Plant("AUTUMN_BIRCH", 75, (8, 13), 3.5),
                     Plant("PINE", 14, (9, 15), 4.0), Plant("FERN", 160, (0.4, 0.8)), Plant("DRY_GRASS", 380, (0.25, 0.5)),
                     Plant("BOULDER", 9, (0.4, 1.5)), Plant("DRY_BUSH", 60, (0.8, 1.7), wild=True),
                     Plant("DEAD_TREE", 4, (4, 9), 3.0, wild=True), *_banks(3500)), False),
    "BLOSSOM": Biome(13.0, 0.55, ((0.1, 0.135, 0.035), (0.33, 0.18, 0.185)), (0.17, 0.155, 0.15),
                     (Plant("SAKURA", 75, (5, 9), 5.0), Plant("GRASS", 800, (0.25, 0.5), clumped=0.2),
                      Plant("FLOWERS", 260, (0.3, 0.5), clumped=0.7), Plant("BOULDER", 9, (0.4, 1.5)),
                      Plant("BUSH", 45, (0.7, 1.5), wild=True), *_banks(3500)), False),
    "VOLCANIC": Biome(20.0, 0.15, ((0.022, 0.02, 0.021), (0.048, 0.04, 0.038)), (0.032, 0.028, 0.029),
                      (Plant("BOULDER", 45, (0.4, 2.6), steepest=45.0), Plant("DEAD_TREE", 7, (3, 6), 6.0),
                       Plant("DRY_GRASS", 60, (0.2, 0.4)))
                      , False),
    "BADLANDS": Biome(24.0, 0.1, ((0.36, 0.15, 0.07), (0.45, 0.22, 0.11)), (0.38, 0.14, 0.065),
                      (Plant("DRY_BUSH", 22, (0.4, 1.0)), Plant("BOULDER", 16, (0.4, 2.4)), Plant("CACTUS", 3, (1.5, 3.5), 5.0),
                       Plant("DEAD_TREE", 1.5, (3, 5), 8.0)), False),
    "MUSHROOM": Biome(16.0, 0.8, ((0.075, 0.05, 0.085), (0.05, 0.085, 0.06)), (0.12, 0.1, 0.135),
                      (Plant("MUSHROOM", 60, (2.0, 11.0), 3.5, 40.0), Plant("FERN", 520, (0.5, 1.2)),
                       Plant("GRASS", 260, (0.25, 0.5)), Plant("BOULDER", 9, (0.4, 1.5))), False),
    "CRYSTAL": Biome(2.0, 0.3, ((0.1, 0.1, 0.15), (0.17, 0.165, 0.23)), (0.13, 0.12, 0.19),
                     (Plant("CRYSTAL", 55, (0.7, 6.5), 2.5, 55.0), Plant("BOULDER", 22, (0.4, 1.8)),
                      Plant("DEAD_TREE", 4, (3, 6), 6.0)), False),
}

#: Climates by name: the mean temperature on the lowest land (degrees) and the moisture (0 to 1).
CLIMATES: dict[str, tuple[float, float]] = {
    "TEMPERATE": (13.0, 0.58),
    "TROPICAL": (27.0, 0.8),
    "SAVANNA": (26.0, 0.36),
    "ARID": (28.0, 0.08),
    "MEDITERRANEAN": (19.0, 0.3),
    "BOREAL": (4.0, 0.55),
    "ARCTIC": (-7.0, 0.45),
}


#: Metres: what is lower than this is ground cover; how deep reeds stand in the water.
_SMALL, _REEDS = 1.25, 0.45
#: The moisture of a biome that water changes.
_DRY = 0.38
#: How many young trees there are to an old one, with ``ecology``.
_YOUNG = 0.35
_SAND: Colour = (0.52, 0.42, 0.27)
_PEBBLES: Colour = (0.14, 0.13, 0.11)
_SOIL: Colour = (0.17, 0.13, 0.085)
_SNOW: Colour = (0.78, 0.82, 0.88)


@dataclass(frozen=True, eq=False)
class Cover:
    """
    What lies on a field, grids of its shape.

    :ivar weights: How much of each place each biome holds, 0 to 1, by name; together 1.
    :ivar layers: What lies over them: ``ROCK``, ``SAND`` and ``SNOW``, 0 to 1.
    :ivar temperature: Degrees Celsius.
    :ivar moisture: 0 to 1.
    :ivar colour: H x W x 3 linear RGB of the ground.
    :ivar table: The biomes by name, those of ``weights``.
    """

    weights: dict[str, F32]
    layers: dict[str, F32]
    temperature: F32
    moisture: F32
    colour: F32
    table: dict[str, Biome] = field(default_factory=dict[str, Biome])

    @returns(dynamic=True)
    def shares(self) -> dict[str, float]:
        """How much of the land each biome holds, 0 to 1, the biggest first."""
        totals = {name: float(w.mean()) for name, w in self.weights.items()}
        return dict(sorted(totals.items(), key=lambda item: -item[1]))


def _climate(hf: Heightfield, waters: Waters | None, temperature: float, moisture: float, seed: int
             ) -> tuple[F32, F32]:
    """Each place's temperature and moisture."""
    heights = hf.data
    side = max(heights.shape)
    noise = [_normalised(_fbm(side, 3, 5, seed + s))[:heights.shape[0], :heights.shape[1]] - 0.5 for s in (301, 302)]
    lowest, highest = hf.height_range
    if waters is not None and waters.sea_level is not None:
        lowest = max(lowest, waters.sea_level)
    relief = max(highest - lowest, 1e-6)
    # A small map shows a whole range's belts: a degree for each 1 % its relief is of its breadth.
    colder = min(26.0, 100.0 * relief / max(max(hf.extent), 1e-6))
    grad_y, grad_x = np.gradient(heights, np.float32(hf.cell_size))
    warmth = temperature - colder * np.clip((heights - lowest) / relief, 0.0, 1.0)
    warmth += 2.0 * np.clip(-grad_y, -1.0, 1.0) + 3.0 * noise[0]  # the sun stands in the south

    # Rain comes from the west: hills catch it, and what lies behind them stays dry.
    crest = heights[:, 0].copy()
    behind = np.empty_like(heights)
    fall = np.float32(relief * 1.5 / heights.shape[1])
    for column in range(heights.shape[1]):
        crest = np.maximum(crest - fall, heights[:, column])
        behind[:, column] = crest
    shadow = np.clip((behind - heights) / np.float32(relief) - 0.12, 0.0, 0.6)
    wet = moisture - 0.45 * shadow + 0.12 * np.clip(grad_x, -0.8, 0.8) + 0.24 * noise[1]
    if waters is not None:
        fresh = (waters.kind == RIVER) | (waters.kind == LAKE)
        if fresh.any():
            wet = wet + (0.3 if moisture > 0.15 else 0.18) * _near(fresh, max(4.0, 0.06 * side)) ** 1.5
    return warmth.astype(np.float32), np.clip(wet, 0.0, 1.0).astype(np.float32)


def cover(
    hf: Heightfield,
    waters: Waters | None = None,
    *,
    climate: str | tuple[float, float] = "TEMPERATE",
    biomes: Sequence[str] | None = None,
    regions: Mapping[str, npt.ArrayLike] | None = None,
    table: Mapping[str, Biome] | None = None,
    talus: npt.ArrayLike | None = None,
    worn: npt.ArrayLike | None = None,
    transition: float | None = None,
    ecology: float = 0.0,
    seed: int = 0,
) -> Cover:
    """
    Work out the biomes of a field, and the colour of its ground.

    Left to the climate, the biomes that suit it share the land by temperature and moisture: forest
    in the valleys, pines above, then tundra and snow; greener by the water, drier behind the
    hills. Named ones share the land about evenly, each where it suits it best, and snow falls only
    if a cold one (SNOW, TUNDRA, TAIGA) is among them.

    :param waters: What ``rivers.carve`` returned with ``hf``.
    :param climate: One of ``CLIMATES``, or (degrees Celsius on the lowest land, moisture 0 to 1).
    :param biomes: Names of ``BIOMES`` (or of ``table``) to use, and no others.
    :param regions: Where a biome lies whatever the climate says: a grid of 0 to 1 by name.
    :param table: Biomes by name, in place of ``BIOMES``.
    :param talus: Where loose rock has slid to (``terrain.masks``' ``talus``).
    :param worn: Where feet and wheels have trodden the ground bare, 0 to 1 (``roads.Ways.worn``).
    :param transition: How wide one biome goes over into the next, metres: 0 as cut with a knife. By default as wide as
        the climate changes there, and as soft as ``regions`` are.
    :param ecology: How much the biomes mind one another, 0 to 1: tongues and islands of each reach into the next, and
        between two of ``regions`` that never meet in nature lies what grows in the climate between theirs (of ``biomes``,
        where those are named).
    :param seed: Random seed, for the edges and the patches.
    :raises ValueError: For an unknown climate or biome, or a grid of another shape.
    """
    known = dict(BIOMES if table is None else table)
    if isinstance(climate, str):
        if climate.upper() not in CLIMATES:
            raise ValueError(f"climate must be one of {', '.join(CLIMATES)} or (temperature, moisture), not {climate!r}")
        warm, wet = CLIMATES[climate.upper()]
    else:
        warm = number(climate[0], "climate's temperature", low=-60.0, high=60.0)
        wet = number(climate[1], "climate's moisture", low=0.0, high=1.0)
    start = whole(seed, "seed", low=0)
    rule = number(ecology, "ecology", low=0.0, high=1.0)
    wide = None if transition is None else number(transition, "transition", low=0.0, high=10_000.0) / hf.cell_size
    if biomes is not None and (isinstance(cast(object, biomes), str) or not biomes):
        raise ValueError(f"biomes must be a list of names, not {shown(biomes)}")
    named = None if biomes is None else [str(name).upper() for name in dict.fromkeys(biomes)]
    fixed = {str(name).upper(): np.clip(np.asarray(mask, dtype=np.float32), 0.0, 1.0)
             for name, mask in (regions or {}).items()}
    for name in (*(named or ()), *fixed):
        if name not in known:
            raise ValueError(f"unknown biome {name!r} (biomes: {', '.join(known)})")
    for name, mask in fixed.items():
        if mask.shape != hf.data.shape:
            raise ValueError(f"region {name!r} has shape {mask.shape}, not the field's {hf.data.shape}")

    warmth, damp = _climate(hf, waters, warm, wet, start)
    shape = hf.data.shape
    side = max(shape)
    grad_y, grad_x = np.gradient(hf.data, np.float32(hf.cell_size))
    steep = np.degrees(np.arctan(np.hypot(grad_x, grad_y)))
    chosen = named or [name for name, biome in known.items() if biome.natural]
    logits = np.empty((len(chosen), *shape), dtype=np.float32)
    for i, name in enumerate(chosen):
        home = known[name]
        away = ((warmth - home.temperature) / 6.5) ** 2 + ((damp - home.moisture) / 0.2) ** 2
        if named is not None and len(chosen) > 1:
            # Evenly: how well it suits a place beside the others there, not how well it suits the map.
            away = (away - float(np.median(away))) / max(float(away.std()), 1e-6)
            away = away * 0.5 - 3.2 * (_normalised(_fbm(side, 3, 4, start * 13 + 400 + i))[:shape[0], :shape[1]] - 0.5)
        elif name == "SWAMP":
            away = away + np.clip((steep - 4.0) / 6.0, 0.0, 4.0)
        logits[i] = -2.4 * away
    if named is not None and len(chosen) > 1:
        logits *= np.float32(1.6)
        for _ in range(12):  # shift each until they hold about the same
            weights = _softmax(logits)
            logits -= np.log(np.maximum(weights.mean(axis=(1, 2)), 1e-4) * len(chosen))[:, None, None]
    if wide is not None:
        logits = widened(logits, wide)
    if rule > 0.0 and len(chosen) > 1:
        logits = mingled(logits, rule, start)
    weights = _softmax(logits)
    del logits
    held = {name: weights[i] for i, name in enumerate(chosen)}
    homes = {name: (biome.temperature, biome.moisture) for name, biome in known.items() if biome.natural}
    watered = np.zeros(shape, dtype=np.float32)
    if waters is not None and rule > 0.0 and fixed and (fresh := (waters.kind == RIVER) | (waters.kind == LAKE)).any():
        watered = _smoothstep(0.0, 0.85, _near(fresh, max(2.0, 16.0 / hf.cell_size))) * ~fresh  # its banks, not its bed
    for i, (name, mask) in enumerate(fixed.items()):
        if rule > 0.0 or wide is not None:
            apart = np.zeros(shape, dtype=np.float32)
            if name in homes:
                about, moist, part, _ = climate_of(held, homes)
                apart = part * np.hypot((about - np.float32(homes[name][0])) / COLD,
                                        (moist - np.float32(homes[name][1])) / WETTER)
            mask = eased(mask, apart, wide, rule, side, start + 31 * i)
            if rule > 0.0 and name in homes and homes[name][1] < _DRY and watered.any():
                mask = mask * (1.0 - np.float32(0.7 * rule) * watered)  # green follows the water into dry land
        held = {other: (w * (1.0 - mask)).astype(np.float32) for other, w in held.items()}
        held[name] = (held[name] + mask if name in held else mask).astype(np.float32)
    if rule > 0.0 and (fixed or named):
        allowed = homes if named is None else {name: home for name, home in homes.items() if name in (*named, *fixed)}
        held = between(held, allowed, rule)
    held = {name: w for name, w in held.items() if float(w.max()) > 0.02}
    total = np.sum(list(held.values()), axis=0)
    held = {name: (w / np.maximum(total, 1e-6)).astype(np.float32) for name, w in held.items()}
    layers = _layers(hf, waters, held, warmth, steep, talus, side, start)
    if named is not None and not {"SNOW", "TUNDRA", "TAIGA"} & set(held):
        layers["SNOW"][:] = 0.0  # only the biomes asked for, and those know no snow
    bare = None if worn is None else np.clip(np.asarray(worn, dtype=np.float32), 0.0, 1.0)
    if bare is not None:
        if bare.shape != shape:
            raise ValueError(f"worn has shape {bare.shape}, not the field's {shape}")
        layers["ROCK"] *= 1.0 - bare
    colour = _colours(hf, waters, held, known, layers, bare, start)
    return Cover(held, layers, warmth, damp, colour, {name: known[name] for name in held})


def _softmax(logits: F32) -> F32:
    raised = np.exp(logits - logits.max(axis=0))
    return (raised / raised.sum(axis=0)).astype(np.float32)


def _layers(hf: Heightfield, waters: Waters | None, held: dict[str, F32], warmth: F32, steep: F32,
            talus: npt.ArrayLike | None, side: int, seed: int) -> dict[str, F32]:
    """The rock, sand and snow over the biomes."""
    shape = hf.data.shape
    grit = _fbm(side, 24, 5, seed + 501)[:shape[0], :shape[1]] - 0.5
    rock = _smoothstep(36.0, 48.0, steep + 22.0 * grit)
    if talus is not None:
        rock = np.maximum(rock, 0.55 * np.clip(np.asarray(talus, dtype=np.float32), 0.0, 1.0))
    sand = np.zeros(shape, dtype=np.float32)
    if waters is not None:
        if waters.sea_level is not None:
            # A beach as high as the waves reach, where the shore is not a cliff.
            reach = 0.006 * max(hf.extent)
            above = hf.data - np.float32(waters.sea_level)
            sand = 1.0 - _smoothstep(0.5 * reach, reach, above + 0.8 * reach * grit)
        fresh = (waters.kind == RIVER) | (waters.kind == LAKE)
        if fresh.any():
            sand = np.maximum(sand, 0.85 * _smoothstep(0.35, 0.8, _near(fresh, 3.5) + 0.8 * grit))
            sand[fresh] = 1.0
        sand *= 1.0 - _smoothstep(24.0, 36.0, steep)
        sand[waters.kind == SEA] = 1.0
    cold = 1.0 - _smoothstep(-6.5, -2.0, warmth + 7.0 * grit)
    snow = np.maximum(cold, held.get("SNOW", np.float32(0.0)) * np.float32(1.0)) * (1.0 - _smoothstep(42.0, 56.0, steep))
    if waters is not None:
        snow = snow * (waters.kind == 0)
    return {"ROCK": rock.astype(np.float32), "SAND": sand.astype(np.float32), "SNOW": np.asarray(snow, dtype=np.float32)}


def _colours(hf: Heightfield, waters: Waters | None, held: dict[str, F32], known: Mapping[str, Biome],
             layers: dict[str, F32], worn: F32 | None, seed: int) -> F32:
    """The ground's colour everywhere."""
    shape = hf.data.shape
    side = max(shape)
    patches = _smoothstep(0.38, 0.62, _fbm(side, 14, 6, seed + 502, roughness=0.6)[:shape[0], :shape[1]])
    grain = _fbm(side, max(8, side // 6), 3, seed + 503, roughness=0.7)[:shape[0], :shape[1]]
    ground = np.zeros((*shape, 3), dtype=np.float32)
    stone = np.zeros((*shape, 3), dtype=np.float32)
    for name, share in held.items():
        biome = known[name]
        a, b = (np.array(c, dtype=np.float32) for c in biome.ground)
        ground += share[..., None] * (a + (b - a) * patches[..., None])
        stone += share[..., None] * np.array(biome.rock, dtype=np.float32)
    # Beds of rock, level but for a little folding.
    thick = max(0.06 * (hf.height_range[1] - hf.height_range[0]), 3.0 * hf.cell_size)
    folded = hf.data / np.float32(thick) + 5.0 * _fbm(side, 2, 6, seed + 504, roughness=0.6)[:shape[0], :shape[1]]
    beds = np.random.default_rng((seed, 505)).uniform(0.82, 1.2, 257).astype(np.float32)
    index = np.floor(folded).astype(np.int64) % 256
    within = _smoothstep(0.35, 0.65, folded - np.floor(folded))
    stone *= (beds[index] * (1.0 - within) + beds[index + 1] * within)[..., None]

    def over(base: F32, top: npt.ArrayLike, share: F32) -> F32:
        return (base + (np.asarray(top, dtype=np.float32) - base) * share[..., None]).astype(np.float32)

    out = over(ground, stone, layers["ROCK"])
    shore = np.zeros((*shape, 3), dtype=np.float32) + np.array(_PEBBLES, dtype=np.float32)
    if waters is not None and waters.sea_level is not None:
        beach = _smoothstep(0.0, 1.0, 1.0 - (hf.data - np.float32(waters.sea_level)) / np.float32(0.02 * max(hf.extent)))
        shore = over(shore, _SAND, beach)
    dry = sum((held.get(name, np.float32(0.0)) for name in ("DESERT", "SAVANNA", "BADLANDS")), np.zeros(shape, np.float32))
    shore = over(shore, _SAND, np.asarray(dry, dtype=np.float32))
    out = over(out, shore, layers["SAND"])
    if worn is not None:
        out = over(out, _SOIL, 0.85 * worn)
    out = over(out, _SNOW, layers["SNOW"])
    out *= (0.8 + 0.4 * grain)[..., None]
    if waters is not None:
        out *= np.where(waters.kind > 0, np.float32(0.6), np.float32(1.0))[..., None]  # wet
    return np.clip(out, 0.0, 1.0).astype(np.float32)


@dataclass(frozen=True, eq=False)
class Planting:
    """One kind's places: N x 3 ``points`` on the ground, each ``heights`` metres tall, with the
    ground's ``normals`` and the ``warmth`` there."""

    kind: str
    points: Floats
    heights: Floats
    normals: Floats
    warmth: Floats


def plant(
    hf: Heightfield,
    land: Cover,
    waters: Waters | None = None,
    *,
    density: float = 1.0,
    keep_clear: npt.ArrayLike | None = None,
    most: int = 200_000,
    ecology: float = 0.0,
    seed: int = 0,
) -> list[Planting]:
    """
    Where everything the biomes are planted with stands: each kind as thick as its biome is, on
    ground it can hold on to, out of the water, trees clear of one another.

    :param density: Times every plant's own density (0 to 10).
    :param keep_clear: A grid of ``hf``'s shape, True where nothing may grow (a cave's mouth, a
        road).
    :param most: The most plants in all: over it those under 1.2 m are thinned first, then the rest.
    :param ecology: How much they mind their place and one another, 0 (each kind by itself, as thick everywhere as its biome
        has it) to 1: trees shorter and fewer towards the cold, on windy crests and in the dry; the old within a wood, the
        young along its border and in its gaps; ferns in the shade, grass and flowers in the light, bushes between them;
        reeds in the shallows and trees along the water; boulders below the crags.
    :param seed: Random seed.
    """
    times = number(density, "density", low=0.0, high=10.0)
    limit = whole(most, "most", low=0, high=5_000_000)
    start = whole(seed, "seed", low=0)
    rule = number(ecology, "ecology", low=0.0, high=1.0)
    shape = hf.data.shape
    side = max(shape)
    free = np.ones(shape, dtype=np.bool_)
    if keep_clear is not None:
        blocked = np.asarray(keep_clear, dtype=np.bool_)
        if blocked.shape != shape:
            raise ValueError(f"keep_clear has shape {blocked.shape}, not the field's {shape}")
        free &= ~blocked
    fresh = np.zeros(shape, dtype=np.bool_)
    wadable = free
    if waters is not None:
        fresh = (waters.kind == RIVER) | (waters.kind == LAKE)
        wadable = free & ((waters.kind == 0) | (fresh & (waters.depth < _REEDS)))
        free = free & (waters.kind == 0)
    grad_y, grad_x = (np.asarray(g, dtype=np.float32) for g in np.gradient(hf.data, np.float32(hf.cell_size)))
    steep = np.degrees(np.arctan(np.hypot(grad_x, grad_y)))
    bare = 1.0 - np.maximum(0.85 * land.layers["ROCK"], np.maximum(0.93 * land.layers["SAND"], 0.75 * land.layers["SNOW"]))

    # Everything each kind is asked for, the widest-set first: big trees choose, grass fills in.
    asked: dict[str, list[tuple[Plant, F32]]] = {}
    for name, weight in land.weights.items():
        for entry in land.table[name].plants:
            if rule > 0.0 or not entry.wild:
                asked.setdefault(entry.kind, []).append((entry, weight))
    order = sorted(asked, key=lambda kind: -max(p.spacing * 100.0 + p.height[1] for p, _ in asked[kind]))
    site = None
    if rule > 0.0:
        order.sort(key=lambda kind: kind not in TREES)
        site = _site(hf, land, rule)
    hectares = hf.extent[0] * hf.extent[1] / 10_000.0
    # Over the limit the small ones go first: a wood without its grass is still a wood.
    counts = [0.0, 0.0]  # the big ones and the small
    for entry, weight in (each for kind in order for each in asked[kind]):
        if site is None:
            share = float(weight.mean())
        else:  # only where it can stand
            there = weight * _by_water(entry, fresh, hf.cell_size, rule) * (wadable if entry.kind == "REED" else free * bare)
            there = there * (steep <= entry.steepest) * site.room(entry.kind, entry.shade, entry.border, entry.kind in TREES)
            share = float(there.mean())
            share *= (1.0 - 0.2 * entry.clumped) * (1.0 + _YOUNG * rule * (entry.kind in TREES))
        counts[entry.height[1] < _SMALL] += entry.density * times * hectares * share
    thin_big = min(1.0, limit / counts[0]) if counts[0] > 0.0 else 1.0
    thin_small = min(1.0, max(0.0, limit - counts[0]) / counts[1]) if counts[1] > 0.0 else 1.0
    made: list[Planting] = []
    taken, room = np.empty((0, 3)), np.empty(0)  # what stands with a space of its own, and half that
    rng = np.random.default_rng((start, 71))
    for number_, kind in enumerate(order):
        if site is not None and made and kind not in TREES and not site.crowns.any():
            made, taken, room = _wooded(site, made, free & (steep < 36.0), taken, room, start)
        points: list[Floats] = []
        heights: list[Floats] = []
        for index, (entry, weight) in enumerate(asked[kind]):
            clump = _normalised(_fbm(side, 9, 4, start * 17 + 601 + number_)[:shape[0], :shape[1]])
            mask = weight * free * (steep <= entry.steepest)
            # Rocks lie where nothing grows.
            mask = mask * (bare if kind not in ("BOULDER", "CRYSTAL", "MUSHROOM") else np.maximum(bare, 0.45))
            mask = mask * (1.0 - entry.clumped + entry.clumped * _smoothstep(0.42, 0.6, clump) * 1.6)
            mask = mask * _by_water(entry, fresh, hf.cell_size, rule)
            each = entry.density * times * (thin_small if entry.height[1] < _SMALL else thin_big) / 10_000.0
            if site is not None:
                if kind == "REED":  # they stand in the shallows, whatever lies on the shore
                    mask = weight * wadable * (steep <= entry.steepest) * _by_water(entry, fresh, hf.cell_size, rule)
                    mask = mask * (1.0 - entry.clumped + entry.clumped * _smoothstep(0.42, 0.6, clump) * 1.6)
                mask = np.maximum(mask * site.room(kind, entry.shade, entry.border, kind in TREES), 0.0)
                most_of_it = max(1.0, float(mask.max()))  # there can be more than its biome has of it
                mask, each = mask / np.float32(most_of_it), each * most_of_it
            found = scatter(hf, np.clip(mask, 0.0, 1.0), density=each, min_distance=entry.spacing, seed=start * 101 + 7 * number_ + index)
            if site is not None:  # not a step beside where it may
                there = (wadable if kind == "REED" else free)[site.cells(found)]
                found = found[there & (site.at(steep, found) <= entry.steepest + 6.0)]
            if entry.spacing > 0.0:
                found = found[_apart(found, 0.5 * entry.spacing, taken, room)]
                taken = np.concatenate((taken, found))
                room = np.concatenate((room, np.full(len(found), 0.5 * entry.spacing)))
            if len(found) == 0:
                continue
            points.append(found)
            # More young ones than old.
            heights.append(entry.height[0] + (entry.height[1] - entry.height[0]) * rng.beta(1.6, 2.2, len(found)))
        if not points:
            continue
        spots = np.concatenate(points)
        column = spots[:, 0] / hf.cell_size + 0.5 * (hf.width - 1)
        row = spots[:, 1] / hf.cell_size + 0.5 * (hf.height - 1)
        normals = np.column_stack((-_bilinear(grad_x, column, row),
                                   -_bilinear(grad_y, column, row), np.ones(len(spots))))
        normals /= np.linalg.norm(normals, axis=1, keepdims=True)
        made.append(Planting(kind, spots, np.concatenate(heights), normals, _bilinear(land.temperature, column, row)))
    return made


def _by_water(entry: Plant, fresh: npt.NDArray[np.bool_], cell: float, rule: float) -> F32 | npt.NDArray[np.bool_]:
    """Where a plant may stand for the water's sake."""
    if not entry.water or not fresh.any():
        return np.full(fresh.shape, not (entry.wild and entry.water < 0.0))
    near = _near(fresh, max(1.0, abs(entry.water) / cell))
    if entry.water > 0.0:
        return near <= 0.0
    return _smoothstep(0.0, 0.6, near) if rule > 0.0 else near > 0.0


def _site(hf: Heightfield, land: Cover, rule: float) -> Site:
    """What the places are like for what grows there."""
    homes = {name: (biome.temperature, biome.moisture) for name, biome in land.table.items()}
    used, wet, _, _ = climate_of(land.weights, homes)
    # Trees put on a cold peak grow there, if a little less: the biome says they are at home.
    return Site(hf, np.maximum(land.temperature, used - np.float32(3.0)), _smoothstep(0.12, 0.35, wet - land.moisture),
                land.layers["ROCK"], rule)


def _wooded(site: Site, trees: list[Planting], free: npt.NDArray[np.bool_], taken: Floats, room: Floats, seed: int
            ) -> tuple[list[Planting], Floats, Floats]:
    """The trees that stand as tall as they grow among one another, with young ones where there is light for them."""
    site.roof([(each.points, each.heights) for each in trees])
    made = [replace(each, heights=each.heights * site.grown(each.points)) for each in trees]
    site.roof([(each.points, each.heights) for each in made])
    hf = site.hf
    half = 0.5 * np.array(hf.extent) - hf.cell_size
    rng = np.random.default_rng((seed, 73))
    for k, each in enumerate(made):
        count = round(_YOUNG * site.rule * len(each.points))
        if each.kind == "DEAD_TREE" or not count:
            continue
        of = rng.integers(0, len(each.points), count)
        away, turn = each.heights[of] * rng.uniform(0.45, 1.6, count), rng.uniform(0.0, math.tau, count)
        tall = each.heights[of] * rng.uniform(0.14, 0.42, count)
        x, y = each.points[of, 0] + away * np.cos(turn), each.points[of, 1] + away * np.sin(turn)
        spots = np.column_stack((x, y, np.zeros(count)))
        dark = site.at(site.crowns, spots)
        stays = (np.abs(x) < half[0]) & (np.abs(y) < half[1]) & (rng.random(count) > dark)
        stays &= site.at(free.astype(np.float32), spots) > 0.99
        stays[stays] = _apart(spots[stays], 0.7, taken, room)
        spots, tall, of = spots[stays], tall[stays], of[stays]
        spots[:, 2] = site.at(hf.data, spots)
        made[k] = _planted(each.kind, np.concatenate((each.points, spots)), np.concatenate((each.heights, tall)), hf,
                           np.concatenate((each.warmth, each.warmth[of])))
        taken, room = np.concatenate((taken, spots)), np.concatenate((room, np.full(len(spots), 0.7)))
    return made, taken, room


def _planted(kind: str, points: Floats, heights: Floats, hf: Heightfield, warmth: Floats) -> Planting:
    grad_y, grad_x = (np.asarray(g, dtype=np.float32) for g in np.gradient(hf.data, np.float32(hf.cell_size)))
    column, row = points[:, 0] / hf.cell_size + 0.5 * (hf.width - 1), points[:, 1] / hf.cell_size + 0.5 * (hf.height - 1)
    normals = np.column_stack((-_bilinear(grad_x, column, row), -_bilinear(grad_y, column, row), np.ones(len(points))))
    return Planting(kind, points, heights, normals / np.linalg.norm(normals, axis=1, keepdims=True), warmth)


def _apart(points: Floats, room: float, taken: Floats, taken_room: Floats) -> npt.NDArray[np.bool_]:
    """Which points keep ``room`` and the others' own room from every one of ``taken``."""
    clear = np.ones(len(points), dtype=np.bool_)
    if len(points) == 0 or len(taken) == 0:
        return clear
    size = room + float(taken_room.max())  # no two farther apart than a square of this are in the way
    low = np.minimum(points[:, :2].min(axis=0), taken[:, :2].min(axis=0)) - size
    squares = [np.floor((p[:, :2] - low) / size).astype(np.int64) for p in (points, taken)]
    columns = int(max(q[:, 0].max() for q in squares)) + 3
    keys = squares[1][:, 1] * columns + squares[1][:, 0]
    order = np.argsort(keys, kind="stable")
    keys = keys[order]
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            key = (squares[0][:, 1] + dy) * columns + squares[0][:, 0] + dx
            first, last = np.searchsorted(keys, key, side="left"), np.searchsorted(keys, key, side="right")
            for step in range(int((last - first).max())):
                here = np.flatnonzero(first + step < last)
                other = order[first[here] + step]
                gap = np.hypot(points[here, 0] - taken[other, 0], points[here, 1] - taken[other, 1])
                clear[here[gap < room + taken_room[other]]] = False
    return clear
