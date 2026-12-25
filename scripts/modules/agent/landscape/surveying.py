# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportPrivateUsage=false
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
What lies and grows on a landscape, looked over as one who knows plants would: which biomes there are and how they go over
into one another, how much of it is wood, and what stands where it could not: in the water, on a cliff, on a road, in the
air, or far from any place it grows at. That comes about when the ground is changed under it, by hand or by layers.
"""

from __future__ import annotations

import json
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from itertools import combinations
from typing import Any, cast

import bpy
import numpy as np
import numpy.typing as npt

from .._result import returns
from ..terrain import _near
from ._make import LANDSCAPE, all_or_nothing
from ._own import meant
from ._rules import COLD, WETTER, Site, climate_of, laws, strangeness
from ._there import _covered, _Land, _terrain, biomes_there, read_land, standing
from ._tiles import shared
from .assemble import sculpted, shape_of
from .biomes import BIOMES, Biome, Cover, cover
from .footpaths import on_paths
from .plants import KINDS, TREES, drop_unused, replant
from .plants import RECORD as PLANTED
from .regions import _at, _swap, locks

__all__ = ("survey",)

F32 = npt.NDArray[np.float32]
Floats = npt.NDArray[np.float64]
Mask = npt.NDArray[np.bool_]
#: Why a plant stands wrong, in the order they are looked for.
_WHY = ("OFF_GROUND", "WATER", "STEEP", "ROAD", "CLIMATE")
#: How deep in the water plants stand, metres, and reeds do.
_WET, _REEDS = 0.35, 0.8
#: How strange to one another (``_rules.strangeness``) biomes are that do not meet in nature.
_STRANGE = 3.0
#: How strange a place's biome is to all that a plant grows in before it does not stand there.
_FOREIGN = 2.2


def _borders(lies: Cover, cell: float, across: float) -> list[dict[str, Any]]:
    """Where one biome goes over into another: the longest first."""
    names = list(lies.weights)
    if len(names) < 2:
        return []
    weights = np.stack([lies.weights[name] for name in names])
    first = np.argmax(weights, axis=0)
    sides = [(first[:, :-1], first[:, 1:], np.s_[:, :-1]), (first[:-1], first[1:], np.s_[:-1])]
    out: list[dict[str, Any]] = []
    for i, j in combinations(range(len(names)), 2):
        met = np.zeros(first.shape, dtype=np.bool_)
        count = 0
        for a, b, where in sides:
            here = ((a == i) & (b == j)) | ((a == j) & (b == i))
            met[where] |= here
            count += int(here.sum())
        # A line across a grid crosses 4 / pi as many of its edges as it is cells long.
        length = count * cell * 0.7854
        if length < 0.03 * across:
            continue
        one, other = weights[i], weights[j]
        share = (one - other) / np.maximum(one + other, 1e-6)
        grad_y, grad_x = np.gradient(share, cell)
        width = 2.2 / max(float(np.median(np.hypot(grad_x, grad_y)[met])), 1e-6)
        a, b = lies.table[names[i]], lies.table[names[j]]
        apart = strangeness((a.temperature, a.moisture), (b.temperature, b.moisture))
        out.append({"between": [names[i], names[j]], "length": round(length, 1), "width": round(min(width, across), 1),
                    "natural": not (a.natural and b.natural and apart > _STRANGE)})
    return sorted(out, key=lambda each: -float(each["length"]))


class _Plants:
    """The plants of one object: their places, how tall each is, and where each has its foot."""

    def __init__(self, land: _Land, obj: bpy.types.Object, points: Floats) -> None:
        self.obj: bpy.types.Object = obj
        self.kind: str = str(obj[PLANTED]["kind"])
        self.points: Floats = points
        scale = np.empty(len(points), dtype=np.float32)
        attribute: Any = cast(bpy.types.Mesh, obj.data).attributes["scale"]
        attribute.data.foreach_get("value", scale)
        self.heights: Floats = scale.astype(np.float64) * KINDS[self.kind].tall
        #: How much too high each stands.
        self.over: Floats = points[:, 2] + KINDS[self.kind].sink * self.heights - _at(land.hf.data, land.hf, points)


@dataclass(frozen=True, eq=False)
class _Climate:
    """The biomes there can be, and the temperature and the moisture that what lies at each place is at home in."""

    known: Mapping[str, Biome]
    warm: F32
    wet: F32
    #: Where what grows on the land beside it reaches in.
    beside: Mask


def _wrong(land: _Land, each: _Plants, climate: _Climate | None, clear: F32, steep: F32) -> dict[str, Mask]:
    """Which of an object's plants stand where they could not, by why. ``clear``: where the roads, the houses
    and the like are; footpaths go by their own width, and what is small may grow at their edges."""
    hf, waters = land.hf, land.waters
    at = land.cells(each.points)
    found = {"OFF_GROUND": np.abs(each.over) > np.maximum(0.4, 0.12 * each.heights),
             "WATER": (waters.kind[at] > 0) & (_at(waters.depth, hf,
                                                   each.points) > (_REEDS if each.kind == "REED" else _WET)),
             "ROAD": _at(clear, hf, each.points) > 0.95}
    walked = [(road.course[:, :2], road.width) for road in land.roads.values() if road.foot]
    if walked:
        found["ROAD"] |= on_paths(each.points, each.kind, walked)
    table = BIOMES if climate is None else climate.known
    hold = [plant.steepest for biome in table.values() for plant in biome.plants if plant.kind == each.kind]
    if hold:
        found["STEEP"] = _at(steep, hf, each.points) > max(hold) + 15.0
    if climate is not None:
        homes = [(biome.temperature, biome.moisture) for biome in climate.known.values()
                 if any(p.kind == each.kind for p in biome.plants)]
        strange = np.min([np.hypot((climate.warm - t) / COLD, (climate.wet - m) / WETTER) for t, m in homes],
                         axis=0) if homes else None
        if strange is not None and (strange < _FOREIGN).any():
            found["CLIMATE"] = _near(strange < _FOREIGN, max(2.0, 14.0 / hf.cell_size))[at] <= 0.0
        elif strange is not None:
            found["CLIMATE"] = np.ones(len(each.points), dtype=np.bool_)
        if "CLIMATE" in found:
            found["CLIMATE"] &= ~climate.beside[at]
    seen = np.zeros(len(each.points), dtype=np.bool_)
    out: dict[str, Mask] = {}
    for why in _WHY:
        if why in found:
            out[why] = found[why] & ~seen
            seen |= found[why] & (why != "OFF_GROUND")  # that is put right, the rest is not
    return out


@returns("collection", "biomes", "borders", "woods", "plants", "misplaced", "fixed", "notes", "seconds",
         nested={"biomes": ("*",), "borders": ("between", "length", "width", "natural"),
                 "woods": ("share", "trees", "per_hectare", "height", "tallest"), "plants": ("*",),
                 "misplaced": ("why", "count", "kinds", "at")})
def survey(landscape: str | bpy.types.Collection | bpy.types.Object | None = None, *, fix: bool = False,
           regions: Mapping[str, npt.ArrayLike] | None = None,
           table: Mapping[str, Biome] | None = None) -> dict[str, Any]:
    """
    Look over what lies and grows on a landscape, as its ground is now.

    :param landscape: Its collection, its name or an object of it; by default the only one there is.
    :param fix: Put what stands in the air or in the ground back on it, and take away what else is ``misplaced``, but for
        what is locked.
    :param regions, table: What it was built with, if it was: the landscape does not keep them, and without them its
        biomes are not known.
    :return: The share of the land each of the ``biomes`` holds. The ``borders`` between them, the longest first: how long
        and how wide each is, metres, and whether the two meet in nature (``natural``). The ``woods``: the share of the
        land under the crowns of trees, how many ``trees`` there are, and to a hectare, their mean ``height`` and the
        ``tallest``. The ``plants`` by kind. What is ``misplaced``, by ``why``: OFF_GROUND, in the WATER, on ground too
        STEEP for it, on a ROAD (or at a house or a cave, or in a rock formation), or in a climate it does not live in
        (CLIMATE); how many of which kinds, and where the first few are. How many were ``fixed``.
    :raises ValueError: For a landscape there is not.
    """
    began = time.perf_counter()
    home = meant(landscape)
    terrain = _terrain(home)
    if bpy.context.view_layer is not None:
        bpy.context.view_layer.update()
    land = read_land(home)
    hf = land.hf
    raw = home[LANDSCAPE].get("settings")
    settings: dict[str, Any] = {} if raw is None else json.loads(raw)
    notes: list[str] = []
    lost = [key for key, given in (("regions", regions), ("table", table)) if given is None
            and key in home[LANDSCAPE].get("missing", ())]
    seed = int(settings.get("seed", 0))
    ways = standing(land, [], seed)
    lies: Cover | None = None
    if lost or not settings:
        notes.append("its biomes are not known: it does not keep the " + (" and the ".join(lost)
                                                                          or "settings") + " it was built with")
    else:
        lies = cover(hf, land.waters, **laws(settings), regions=biomes_there(land, seed, regions) or None, table=table,
                     worn=ways.worn, seed=seed)
    grad_y, grad_x = np.gradient(hf.data, np.float32(hf.cell_size))
    steep = np.degrees(np.arctan(np.hypot(grad_x, grad_y))).astype(np.float32)
    all_plants = [_Plants(land, obj, points) for obj, points in land.plants.items() if len(points)]
    climate: _Climate | None = None
    if lies is not None:
        known = BIOMES if table is None else table
        warm, wet, _, _ = climate_of(lies.weights, {name: (biome.temperature, biome.moisture) for name,
                                                    biome in known.items()})
        climate = _Climate(known, warm, wet, shared(home, hf.data.shape, round(0.2 * min(hf.data.shape))))
    driven = replace(land, roads={obj: road for obj, road in land.roads.items() if not road.foot})
    # What was built keeps a little more clear than it takes up, and was laid to a cell or so: what stands at the edge
    # is beside it.
    clear = (_near(~standing(driven, [], seed).clear, max(1.5, 0.8 / hf.cell_size)) <= 0.0).astype(np.float32)
    wrong = [_wrong(land, each, climate, clear, steep) for each in all_plants]

    fixed = 0
    if fix and any(which.any() for found in wrong for which in found.values()):
        clean, held = not sculpted(home), 0
        mine = _covered([shape for area in locks(home) for shape in area["shapes"]], hf)
        meshes: dict[bpy.types.Object, bpy.types.Mesh] = {}
        with all_or_nothing():
            for each, found in zip(all_plants, wrong, strict=True):
                off = found["OFF_GROUND"]
                gone = np.any([which for why, which in found.items() if why != "OFF_GROUND"], axis=0)
                stays = mine[land.cells(each.points)]
                held += int((stays & (off | gone)).sum())
                off, gone = off & ~stays, gone & ~stays
                if off.any() or gone.any():
                    meshes[each.obj] = replant(each.obj, gone, rise=np.where(off, -each.over, 0.0))
                    fixed += int((off | gone).sum())
        for obj, mesh in meshes.items():
            _swap(obj, mesh)
        if held:
            notes.append(f"{held} of them stand in what is locked, and stay as they are")
        if clean:
            home[LANDSCAPE]["shape"] = shape_of(terrain)
        drop_unused()

    counts: dict[str, int] = {}
    for each in all_plants:
        counts[each.kind] = counts.get(each.kind, 0) + len(each.points)
    borders = [] if lies is None else _borders(lies, hf.cell_size, max(hf.extent))
    for each in borders:
        if not each["natural"]:
            a, b = each["between"]
            notes.append(f"{a} meets {b} within {each['width']:g} m, over {each['length']:g} m: in nature something lies between them"
                         + (": ecology=1 lays it, or a wider transition" if settings.get("biomes") is None
                            else ", but it is not one of the landscape's biomes"))
    return {
        "collection": home.name,
        "biomes": {} if lies is None else {name: round(share, 4) for name, share in lies.shares().items()
                                           if share >= 0.001},
        "borders": borders[:12], "woods": _woods(hf.extent, [e for e in all_plants if e.kind in TREES], land),
        "plants": dict(sorted(counts.items(), key=lambda item: -item[1])),
        "misplaced": _told(all_plants, wrong), "fixed": fixed, "notes": notes,
            "seconds": round(time.perf_counter() - began, 2)}


def _woods(extent: tuple[float, float], trees: Sequence[_Plants], land: _Land) -> dict[str, Any]:
    """How much of the land is under trees, and what they are like."""
    none = np.zeros(land.hf.data.shape, np.float32)
    count = sum(len(each.points) for each in trees)
    if not count:
        return {"share": 0.0, "trees": 0, "per_hectare": 0.0, "height": 0.0, "tallest": 0.0}
    site = Site(land.hf, none, none, none, 1.0)
    site.roof([(each.points, each.heights) for each in trees])
    heights = np.concatenate([each.heights for each in trees])
    return {"share": round(float(site.crowns.mean()), 4), "trees": count,
            "per_hectare": round(count / (extent[0] * extent[1] / 10_000.0), 1),
            "height": round(float(heights.mean()), 1),
            "tallest": round(float(heights.max()), 1)}


def _told(plants: Sequence[_Plants], wrong: Sequence[Mapping[str, Mask]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for why in _WHY:
        kinds: dict[str, int] = {}
        places: list[list[float]] = []
        for each, found in zip(plants, wrong, strict=True):
            if why in found and found[why].any():
                kinds[each.kind] = kinds.get(each.kind, 0) + int(found[why].sum())
                places += [[round(float(v), 1) for v in point] for point in each.points[found[why]][:4]]
        if kinds:
            out.append({"why": why, "count": sum(kinds.values()), "kinds": kinds, "at": places[:8]})
    return out
