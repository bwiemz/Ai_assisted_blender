# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportPrivateUsage=false
"""
How biomes go over into one another, and how what grows minds its place and its neighbours: the rules ``biomes.cover`` and
``biomes.plant`` go by where they are asked for ``ecology``.

Between two biomes that never meet in nature lies what grows in the climate between theirs. A border is no line: tongues
and islands of either reach into the other. Trees are shorter and fewer towards the cold, on windy crests and where it is
too dry for them; old ones stand within a wood, young ones along its edge and in its gaps. Under their crowns grows what
likes the shade, outside it what wants the sun, and bushes on the border. Reeds stand in the shallows, a wood follows the
water into dry land, and boulders lie at the foot of the crags they fell from.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import numpy.typing as npt

from ..terrain import Heightfield, _bilinear, _fbm, _near, _normalised, _smoothstep
from .roads import mean_about

__all__ = ("COLD", "LIKES", "WETTER", "Site", "between", "eased", "laws", "mingled", "strangeness", "widened")

F32 = npt.NDArray[np.float32]
Floats = npt.NDArray[np.float64]
Mask = npt.NDArray[np.bool_]
#: A temperature (degrees) and a moisture (0 to 1).
Home = tuple[float, float]

#: How many degrees, and how much moisture, make one step from biome to biome.
COLD, WETTER = 6.5, 0.2
#: What each kind likes where its ``Plant`` does not say: the shade (-1 wants the open sky, 1 the shade of trees), and the
#: borders of woods (0 to 1).
LIKES: dict[str, tuple[float, float]] = {
    "FERN": (0.8, 0.1), "MUSHROOM": (0.3, 0.0), "GRASS": (-0.55, 0.0), "DRY_GRASS": (-0.75, 0.0),
                                         "FLOWERS": (-0.85, 0.35),
    "BUSH": (-0.35, 0.9), "DRY_BUSH": (-0.6, 0.4), "CACTUS": (-0.9, 0.0), "REED": (-0.5, 0.0)}


def laws(settings: Mapping[str, Any]) -> dict[str, Any]:
    """What ``cover`` is to go by, of the settings a landscape was built with; one built before there were rules, by none."""
    climate = settings["climate"]
    return {"climate": climate if isinstance(climate, str) else (float(climate[0]), float(climate[1])),
            "biomes": settings["biomes"], "transition": settings.get("transition"), "ecology": settings.get("ecology", 0.0)}


def strangeness(a: Home, b: Home) -> float:
    """How far apart two biomes are at home, in steps from one to the next: over 3 they never meet in nature."""
    return math.hypot((a[0] - b[0]) / COLD, (a[1] - b[1]) / WETTER)


def widened(logits: F32, width: float) -> F32:
    """``logits`` made so flat or steep that where two biomes meet, one goes over into the other within ``width`` cells."""
    if len(logits) < 2:
        return logits
    order = np.argpartition(logits, len(logits) - 2, axis=0)[-2:]
    slope = np.zeros((2, *logits.shape[1:]), dtype=np.float32)
    for axis in (0, 1):  # how fast the first draws away from the second
        grown = np.gradient(logits, axis=axis + 1)
        first, second = (np.take_along_axis(grown, order[k:k + 1], axis=0)[0] for k in (1, 0))
        slope[axis] = first - second
    steep = mean_about(np.hypot(slope[0], slope[1]), max(1, round(0.01 * max(logits.shape[1:]))))
    # Two of them, x apart, share as 1 : exp(x): from a tenth to nine tenths is 4.4 of it.
    flat = np.maximum(steep * max(width, 0.25) / 4.4, 1e-4).astype(np.float32)
    top = logits.max(axis=0)
    return np.maximum((logits - top) / flat, np.float32(-60.0)).astype(np.float32)


def mingled(logits: F32, rule: float, seed: int) -> F32:
    """Tongues and islands of each biome in the next."""
    shape = logits.shape[1:]
    side = max(shape)
    out = logits.copy()
    for k in range(len(out)):
        out[k] += np.float32(2.6 * rule) * (_normalised(_fbm(side, 20, 4, seed * 13 + 1451 + k,
                                                             roughness=0.6))[:shape[0], :shape[1]] - 0.5)
    return out


def _afar(mask: Mask, reach: float) -> F32:
    """How many cells each is from the mask's border, more than 0 in it; at most ``reach``."""
    if mask.all() or not mask.any():
        return np.full(mask.shape, reach if mask.any() else -reach, dtype=np.float32)
    out, within = (1.0 - _near(mask, reach), 1.0 - _near(~mask, reach))
    return np.where(mask, within, -out).astype(np.float32) * np.float32(reach)


def eased(mask: F32, apart: F32, width: float | None, rule: float, across: float, seed: int) -> F32:
    """
    Where a biome was put, going over into what lies round it: within ``width`` cells; without, as it is, but for what never
    meets it in nature, which gives it the more room, the stranger it is.

    :param apart: How strange what lies there is to it (``strangeness``).
    :param across: How many cells wide the land is.
    """
    room = np.float32(0.05 * across * rule) * np.maximum(apart - np.float32(1.5), 0.0)
    if width is not None:
        room = np.maximum(room, np.float32(max(width, 0.25) / 0.6))  # from a tenth to nine tenths of it
    inside = mask > 0.5
    if not inside.any() or float(room.max()) <= 0.0:
        return mask
    deep = float(((1.0 - _near(~inside, 0.25 * across)) * 0.25 * across).max()) if not inside.all() else across
    room = mean_about(np.clip(room, 0.25, max(1.4 * deep, 0.25)), max(1, round(0.01 * across))).astype(np.float32)
    rough = 0.9 * (rule if width is None else max(rule, 0.25))
    away = _afar(inside, (0.62 + 0.5 * rough) * float(room.max()) + 2.0)  # beyond the longest tongue
    shape = mask.shape
    ragged = _normalised(_fbm(max(shape), 18, 5, seed + 1487, roughness=0.6))[:shape[0], :shape[1]] - 0.5
    # Rather round it than in it: what was asked for is to be there.
    shift = np.float32(0.0 if width is not None else 0.12)
    new = _smoothstep(-0.5, 0.5, away / room + shift + np.float32(rough) * ragged)
    share = np.ones(shape, np.float32) if width is not None else _smoothstep(1.5, 2.5, apart)
    share = mean_about(share, max(1, round(0.01 * across))).astype(np.float32)
    return (mask + (new - mask) * share).astype(np.float32)


def climate_of(held: Mapping[str, F32], homes: Mapping[str, Home]) -> tuple[F32, F32, F32, F32]:
    """
    The climate the biomes of ``homes`` that lie somewhere are at home in on average, its temperature and moisture; how
    much of the place is theirs; and how strange to one another they are (squared).
    """
    ours = [name for name in held if name in homes]
    shape = next(iter(held.values())).shape
    part = np.zeros(shape, np.float32)
    warm, wet, square = part.copy(), part.copy(), part.copy()
    for name in ours:
        t, m = homes[name][0] / COLD, homes[name][1] / WETTER
        part += held[name]
        warm += held[name] * np.float32(t)
        wet += held[name] * np.float32(m)
        square += held[name] * np.float32(t * t + m * m)
    whole = np.maximum(part, 1e-4)
    warm, wet, square = warm / whole, wet / whole, square / whole
    strange = np.maximum(square - warm * warm - wet * wet, np.float32(0.0)).astype(np.float32)
    return (warm * np.float32(COLD)).astype(np.float32), (wet * np.float32(WETTER)).astype(np.float32), part, strange


def between(held: dict[str, F32], homes: Mapping[str, Home], rule: float) -> dict[str, F32]:
    """What lies where biomes meet that never do in nature: in part what is at home in the climate between theirs."""
    if len(homes) < 3 or not any(name in homes for name in held):
        return held
    warm, wet, part, strange = climate_of(held, homes)
    share = np.float32(rule) * part * _smoothstep(0.8, 1.8, strange)
    if float(share.max()) < 0.02:
        return held
    logits = np.stack([-2.4 * (((warm - t) / COLD) ** 2 + ((wet - m) / WETTER) ** 2) for t, m in homes.values()])
    raised = np.exp(logits - logits.max(axis=0))
    raised /= raised.sum(axis=0)
    out = {name: (w * (1.0 - share)).astype(np.float32) for name, w in held.items()}
    for name, mine in zip(homes, raised, strict=True):
        more = (mine * share).astype(np.float32)
        out[name] = out[name] + more if name in out else more
    return out


class Site:
    """
    What a place is like for what grows there.

    :param warmth: How warm it is, or the biomes that lie there are used to, degrees.
    :param dry: How much drier it is than they are used to, 0 to 1.
    :param rock: How much of it is bare rock, 0 to 1.
    """

    def __init__(self, hf: Heightfield, warmth: F32, dry: F32, rock: F32, rule: float) -> None:
        self.hf: Heightfield = hf
        self.rule: float = rule
        cell = hf.cell_size
        about = max(1, round(min(25.0, 0.06 * max(hf.extent)) / cell))
        crest = ((hf.data - mean_about(hf.data, about)) / np.float32(about * cell)).astype(np.float32)
        windy = _smoothstep(0.1, 0.32, crest)
        #: How well a tree does there, 0 to 1.
        self.vigour: F32 = (_smoothstep(-4.0, 3.5, warmth) * (1.0 - 0.45 * windy) * (1.0 - 0.45 * dry)).astype(np.float32)
        crags = rock > 0.6
        near = _near(crags, max(1.5, 9.0 / cell)) if crags.any() else np.zeros(rock.shape, np.float32)
        #: Whether rocks from a crag come to lie there, 0 to 1.
        self.foot: F32 = (near * (1.0 - rock) * _smoothstep(0.02, 0.12, -crest)).astype(np.float32)
        #: How much of the sky the crowns of trees take, 0 to 1, and how near the border of a wood is.
        self.crowns: F32 = np.zeros(rock.shape, np.float32)
        self.border: F32 = self.crowns.copy()
        self.within: F32 = self.crowns.copy()

    def cells(self, points: Floats) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64]]:
        """The rows and columns nearest to places."""
        hf = self.hf
        return (np.clip(np.rint(points[:, 1] / hf.cell_size + 0.5 * (hf.height - 1)), 0, hf.height - 1).astype(np.int64),
                np.clip(np.rint(points[:, 0] / hf.cell_size + 0.5 * (hf.width - 1)), 0, hf.width - 1).astype(np.int64))

    def at(self, grid: F32, points: Floats) -> Floats:
        """A grid's values at places."""
        hf = self.hf
        return _bilinear(grid, points[:, 0] / hf.cell_size + 0.5 * (hf.width - 1),
                         points[:, 1] / hf.cell_size + 0.5 * (hf.height - 1))

    def roof(self, trees: Sequence[tuple[Floats, Floats]]) -> None:
        """Take note of the trees that stand: their places and heights."""
        area = np.zeros(self.crowns.shape, np.float64)
        for points, heights in trees:
            np.add.at(area, self.cells(points), math.pi * (0.27 * heights) ** 2)
        cell = self.hf.cell_size
        area /= cell * cell
        # Twice, for crowns are round.
        near, far = (mean_about(mean_about(area, max(1, round(0.5 * reach / cell))), max(1, round(0.5 * reach / cell)))
                     for reach in (3.0, 11.0))
        self.crowns = (1.0 - np.exp(-1.2 * near)).astype(np.float32)
        wood = _smoothstep(0.08, 0.75, far)
        self.within = wood.astype(np.float32)
        self.border = (4.0 * wood * (1.0 - wood)).astype(np.float32)

    def room(self, kind: str, shade: float | None, border: float | None, tree: bool) -> F32:
        """How many of a kind there are to what there would be of it without rules: 1 is as many."""
        rule = np.float32(self.rule)
        if tree:
            return (1.0 + rule * (np.minimum(1.6 * self.vigour, 1.0) - 1.0)).astype(np.float32)
        if kind == "BOULDER":
            return 1.0 + rule * (2.6 * self.foot - 0.35)
        likes = LIKES.get(kind, (0.0, 0.0))
        dark, edge = (likes[k] if own is None else own for k, own in enumerate((shade, border)))
        out = np.ones(self.crowns.shape, np.float32)
        if dark > 0.0:
            out += np.float32(dark) * (1.5 * _smoothstep(0.12, 0.6, self.crowns) - 0.9)
        elif dark < 0.0:
            out += np.float32(dark) * _smoothstep(0.2, 0.75, self.crowns)
        out += np.float32(1.6 * edge) * self.border
        return (1.0 + rule * (np.maximum(out, 0.0) - 1.0)).astype(np.float32)

    def grown(self, points: Floats) -> Floats:
        """How tall trees grow to how tall they would without rules."""
        good = self.at(self.vigour, points)
        inner = self.at(self.within, points)
        return 1.0 + self.rule * ((0.35 + 0.65 * good) * (0.82 + 0.33 * inner) - 1.0)
