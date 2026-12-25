# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""What rock looks like: the colours of its beds, dark where water ran, pale on fresh edges, and the ground's own at its foot."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import bpy
import numpy as np

from ..landscape._make import material, shared
from ..landscape.ground import COLOUR
from ..landscape.seasons import snowed, weather
from ._rock import Floats, Rock, Skin

__all__ = ("LAND", "STONES", "Stone", "colours", "look", "of_land")

Colour = tuple[float, float, float]


@dataclass(frozen=True)
class Stone:
    """
    A kind of rock.

    :ivar note: What it is.
    :ivar beds: The colours its beds have, linear.
    :ivar stain: What water leaves on it in streaks.
    :ivar streaks: How much of it is so stained, 0 to 1.
    :ivar grain: How coarse its grain is, times the usual.
    :ivar bedded: How much the finer layers show, 0 to 1.
    :ivar rough: Its roughness.
    """

    note: str
    beds: tuple[Colour, ...]
    stain: Colour
    streaks: float = 0.4
    grain: float = 1.0
    bedded: float = 1.0
    rough: float = 0.92


#: The stone that is whatever a landscape's own rock is.
LAND = "LAND"
#: Every stone there is, by name.
STONES: dict[str, Stone] = {
    "SANDSTONE": Stone("Red desert sandstone, in bands", ((0.40, 0.155, 0.07), (0.47, 0.215, 0.105), (0.33, 0.115, 0.055),
                                                          (0.55, 0.33, 0.19), (0.43, 0.18, 0.085)), (0.07, 0.03, 0.022), 0.55),
    "YELLOW_SANDSTONE": Stone("Pale, honey-coloured sandstone", ((0.50, 0.36, 0.20), (0.57, 0.43, 0.26), (0.42, 0.28, 0.15),
                                                                 (0.60, 0.49, 0.33)), (0.14, 0.085, 0.045), 0.4),
    "LIMESTONE": Stone("Grey-white limestone, streaked black", ((0.42, 0.40, 0.35), (0.48, 0.455, 0.40), (0.36, 0.345, 0.305)),
                       (0.075, 0.075, 0.068), 0.6, 0.8, 0.45),
    "CHALK": Stone("White chalk with thin bands of flint", ((0.74, 0.725, 0.67), (0.70, 0.685, 0.63), (0.77, 0.76, 0.71),
                                                            (0.52, 0.50, 0.45)), (0.36, 0.35, 0.27), 0.35, 0.7, 0.7, 0.96),
    "BASALT": Stone("Dark lava", ((0.062, 0.060, 0.060), (0.080, 0.076, 0.073), (0.048, 0.047, 0.048)), (0.10, 0.092, 0.07),
                    0.35, 1.2, 0.2, 0.8),
    "GRANITE": Stone("Speckled grey granite", ((0.31, 0.285, 0.265), (0.35, 0.315, 0.285), (0.28, 0.265, 0.25)),
                     (0.085, 0.085, 0.075), 0.45, 1.9, 0.0, 0.85),
    "SLATE": Stone("Blue-grey slate", ((0.125, 0.135, 0.15), (0.165, 0.17, 0.18), (0.095, 0.10, 0.112), (0.15, 0.135, 0.125)),
                   (0.19, 0.115, 0.06), 0.25, 0.8, 1.0, 0.7),
}


def of_land(rock: Sequence[float]) -> Stone:
    """The stone of a landscape whose bare rock has this colour."""
    def of(red: float, green: float, blue: float) -> Colour:
        """The colour times these."""
        return min(0.9, rock[0] * red), min(0.9, rock[1] * green), min(0.9, rock[2] * blue)

    beds = of(1.0, 1.0, 1.0), of(1.3, 1.2, 1.08), of(0.8, 0.8, 0.8), of(1.49, 1.38, 1.24), of(0.85, 0.92, 1.02)
    return Stone("The land's own rock", beds, of(0.28, 0.28, 0.28), 0.45)


def colours(rock: Rock | None, skin: Skin, stone: Stone, normals: Floats, seed: int) -> tuple[Floats, Floats]:
    """The colour of each vertex, linear red, green and blue; and how patchy what grows on it would be there, -1 to 1."""
    beds = np.array(stone.beds, dtype=np.float64)
    at = np.clip(skin.tone, 0.0, 1.0) * (len(beds) - 1)
    first = np.minimum(at.astype(np.int64), len(beds) - 2)
    part = (at - first)[:, None]
    part = part * part * (3.0 - 2.0 * part)
    out = beds[first] * (1.0 - part) + beds[first + 1] * part
    steep = np.clip(1.25 - np.abs(normals[:, 2]) * 1.6, 0.0, 1.0)
    patches = np.sin(skin.positions[:, 0] * 1.7) * np.sin(skin.positions[:, 1] * 1.3)
    if rock is not None:
        rng, rock.rng = rock.rng, np.random.default_rng((seed, 5))
        span = 0.06 * float(max(rock.body.shape)) * rock.voxel
        cells = (skin.positions - rock.low) / rock.voxel
        streaks = rock._at(rock.noise((0.35 * span, 0.35 * span, 7.0 * span)), cells)  # pyright: ignore[reportPrivateUsage]
        patches = rock._at(rock.noise(3.0 * span), cells)  # pyright: ignore[reportPrivateUsage]
        rock.rng = rng
        stained = np.clip((streaks + 0.55 * patches - 0.25) * 1.6, 0.0, 1.0) * steep * stone.streaks
        out = out + (np.array(stone.stain) - out) * stained[:, None]
        out *= (1.0 + 0.1 * patches)[:, None]
    # Cracks are dark, edges rubbed pale.
    out *= (1.0 - 0.55 * np.clip(skin.hollow, 0.0, 1.0) + 0.28 * np.clip(-skin.hollow, 0.0, 1.0))[:, None]
    return np.clip(out, 0.0, 1.0), np.clip(patches, -1.0, 1.0)


def look(name: str, stone: Stone) -> bpy.types.Material:
    """The material of a stone, in the colours its mesh holds (``ground_colour``), with a finer grain than they have, and
    snow in the landscape's winter. Made once in a file for each stone."""
    title = f"{name.replace('_', ' ').title()} Rock"
    found = shared(title)
    if found is not None:
        return found
    made, nodes, shader = material(title, stone.beds[0], stone.rough)
    place = nodes.add("ShaderNodeTexCoord").outputs["Object"]
    coarse = nodes.noise(place, 0.8 * stone.grain, 8.0, Roughness=0.62)
    grit = nodes.noise(place, 7.0 * stone.grain, 5.0, Roughness=0.7)
    factor = nodes.math('MULTIPLY', nodes.ramp(coarse, 0.28, 0.72, 0.74, 1.24), nodes.ramp(grit, 0.25, 0.75, 0.82, 1.18))
    height = nodes.math('ADD', nodes.math('MULTIPLY', coarse, 0.16), nodes.math('MULTIPLY', grit, 0.035))
    if stone.bedded > 0.0:
        layers = nodes.noise(nodes.vector('MULTIPLY', place, (0.16, 0.16, 3.4)), 1.0, 6.0, Roughness=0.6, Distortion=0.35)
        band = nodes.ramp(layers, 0.3, 0.7, 1.0 - 0.26 * stone.bedded, 1.0 + 0.2 * stone.bedded)
        factor = nodes.math('MULTIPLY', factor, band)
        height = nodes.math('ADD', height, nodes.math('MULTIPLY', layers, 0.09 * stone.bedded))
    colour: Any = nodes.add("ShaderNodeAttribute", attribute_name=COLOUR)
    base = nodes.vector('SCALE', colour.outputs["Color"], scale=factor)
    links = nodes.tree.links
    _ = links.new(snowed(nodes, base, weather(nodes)["Snow"], low=0.5, high=0.78), shader.inputs["Base Color"])
    _ = links.new(nodes.add("ShaderNodeBump", {"Height": height, "Distance": 1.0, "Strength": 0.7}).outputs[0],
                  shader.inputs["Normal"])
    shader.inputs["Specular IOR Level"].default_value = 0.3
    return made
