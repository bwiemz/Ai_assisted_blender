# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
What grows (and lies) on the land: light models of trees, plants, cacti, giant mushrooms,
crystals and boulders, a few of each kind, and thousands of instances of them on points.

A model is one hidden object whatever the number of its instances, so a forest costs the memory
of a few trees.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import bmesh
import bpy
import numpy as np
import numpy.typing as npt

from .. import foliage, rocks
from ..foliage import Level, Species
from ._make import Nodes, add_object, make_mesh, material, set_attribute, shared
from .seasons import CHANCE, MONTH, SPREAD, WARMTH, now, snowed, weather

__all__ = (
    "KINDS",
    "TREES",
    "Kind",
    "drop_unused",
    "models",
    "place",
    "replant",
    "scatter_group",
    "stone",
    "undress",
)

F32 = npt.NDArray[np.float32]
Floats = npt.NDArray[np.float64]
Colour = tuple[float, float, float]


@dataclass(frozen=True)
class Kind:
    """
    A kind of thing to place.

    :ivar tall: The height its models are built at, metres.
    :ivar model: Makes one: (name, seed, collection) -> object, its foot at the origin.
    :ivar lean: How far it tilts at random, degrees.
    :ivar follow: 0 to 1: how far it stands out from the slope rather than upright.
    :ivar sink: How deep it is set in the ground, as a share of its height.
    :ivar variants: How many models of it are made.
    :ivar sheds: It loses its leaves for the winter: it has models half bare and bare as well.
    """

    tall: float
    model: Callable[..., bpy.types.Object]
    lean: float = 3.0
    follow: float = 0.0
    sink: float = 0.02
    variants: int = 3
    sheds: bool = False


def _species(name: str, levels: tuple[Level, ...], tall: float, **settings: Any) -> Species:
    return Species(name=name, levels=levels, default_height=tall, **settings)


#: Trees and plants for seeing by the thousand: few branches, leaves in clumps.
_SPECIES: dict[str, Species] = {
    "OAK": _species(
        "oak", (Level(children=17, angle_random=4.0, segments=6, children_start=0.3, wobble=5.0),
                Level(length=0.52, children=7, angle=58.0, angle_random=14.0, segments=5, children_start=0.25, wobble=9.0),
                Level(length=0.42, angle=48.0, angle_random=16.0, segments=2, wobble=10.0)),
        9.0, gravitropism=0.12, phototropism=0.25, tip_radius=0.012, crown_shape="SPHERE", crown_width=0.42, prune=0.4,
        leaf_size=1.4, leaf_aspect=1.0, leaves_per_twig=2, leaf_kind="CLUSTER"),
    "BIRCH": _species(
        "birch", (Level(children=20, angle_random=2.0, segments=7, children_start=0.28, wobble=2.5),
                  Level(length=0.3, children=5, angle=48.0, angle_random=10.0, segments=4, children_start=0.25, wobble=7.0),
                  Level(length=0.45, angle=45.0, angle_random=14.0, segments=2, wobble=10.0)),
        10.0, gravitropism=-0.05, phototropism=0.15, tip_radius=0.007, crown_shape="FLAME", crown_width=0.24, prune=0.3,
        leaf_size=1.15, leaf_aspect=0.95, leaves_per_twig=2, leaf_kind="CLUSTER"),
    "PINE": _species(
        "pine", (Level(children=46, angle_random=1.5, segments=7, children_start=0.1, wobble=1.2),
                 Level(length=0.3, children=5, angle=84.0, angle_random=7.0, segments=3, children_start=0.2, wobble=4.0),
                 Level(length=0.38, angle=48.0, angle_random=8.0, segments=2, wobble=5.0)),
        13.0, gravitropism=-0.22, phototropism=0.05, apical_dominance=0.7, tip_radius=0.006, crown_shape="CONE",
        crown_width=0.24, prune=0.3, leaf_size=1.0, leaf_aspect=0.75, leaves_per_twig=1, leaf_kind="CLUSTER"),
    "SAKURA": _species(
        "sakura", (Level(length=0.55, children=7, angle_random=5.0, segments=5, children_start=0.5, wobble=6.0),
                   Level(length=0.85, children=8, angle=42.0, angle_random=12.0, segments=5, children_start=0.25, wobble=8.0),
                   Level(length=0.45, children=3, angle=45.0, angle_random=15.0, segments=3, children_start=0.2, wobble=10.0),
                   Level(length=0.4, angle=40.0, angle_random=15.0, segments=2, wobble=12.0)),
        7.0, gravitropism=-0.1, phototropism=0.35, apical_dominance=0.3, tip_radius=0.007, crown_shape="SPHERE",
        crown_width=0.55, prune=0.3, leaf_size=0.85, leaf_aspect=0.95, leaves_per_twig=2, leaf_kind="CLUSTER"),
    "ACACIA": _species(
        "acacia", (Level(length=0.6, children=7, angle_random=7.0, segments=5, children_start=0.55, wobble=6.0),
                   Level(length=1.05, children=7, angle=62.0, angle_random=8.0, segments=5, children_start=0.45, wobble=7.0),
                   Level(length=0.42, children=3, angle=50.0, angle_random=12.0, segments=3, children_start=0.3, wobble=9.0),
                   Level(length=0.5, angle=40.0, angle_random=12.0, segments=2, wobble=8.0)),
        6.5, gravitropism=0.05, phototropism=0.5, apical_dominance=0.2, tip_radius=0.008, crown_shape="INVERSE_CONE",
        crown_width=0.65, prune=0.2, leaf_size=0.75, leaf_aspect=1.0, leaves_per_twig=1, leaf_kind="CLUSTER"),
    "JUNGLE_TREE": _species(
        "jungle_tree", (Level(children=14, angle_random=3.0, segments=7, children_start=0.55, wobble=3.0),
                        Level(length=0.42, children=7, angle=60.0, angle_random=12.0, segments=5, children_start=0.3,
                              wobble=8.0),
                        Level(length=0.45, angle=48.0, angle_random=14.0, segments=2, wobble=10.0)),
        16.0, gravitropism=0.1, phototropism=0.3, tip_radius=0.016, crown_shape="SPHERE", crown_width=0.36, prune=0.2,
        leaf_size=2.0, leaf_aspect=0.95, leaves_per_twig=2, leaf_kind="CLUSTER"),
    "DEAD_TREE": _species(
        "dead_tree", (Level(children=9, angle_random=8.0, segments=6, children_start=0.35, wobble=8.0),
                      Level(length=0.45, children=4, angle=55.0, angle_random=18.0, segments=5, children_start=0.3, wobble=12.0),
                      Level(length=0.45, angle=45.0, angle_random=20.0, segments=3, wobble=15.0)),
        6.0, gravitropism=0.1, tip_radius=0.008, crown_width=0.4, leaves_per_twig=0),
    "BUSH": _species(
        "bush", (Level(length=0.12, children=9, segments=2, wobble=2.0),
                 Level(length=6.0, children=5, angle=38.0, angle_random=16.0, segments=3, children_start=0.25, wobble=8.0),
                 Level(length=0.45, angle=45.0, angle_random=15.0, segments=2, wobble=10.0)),
        1.4, gravitropism=0.1, phototropism=0.4, apical_dominance=0.4, tip_radius=0.004, crown_shape="CYLINDER",
        crown_width=0.65, leaf_size=0.3, leaf_aspect=0.95, leaves_per_twig=2, leaf_kind="CLUSTER"),
    "FERN": _species(
        "fern", (Level(length=0.06, children=11, segments=1, wobble=0.0),
                 Level(length=17.0, angle=42.0, angle_random=14.0, segments=5, wobble=3.0, ribbon_width=0.26)),
        0.8, gravitropism=-0.4, phototropism=0.2, apical_dominance=0.0, tip_radius=0.002, crown_shape="CYLINDER",
        crown_width=1.2, leaves_per_twig=0),
    "GRASS": _species(
        "grass", (Level(length=0.03, children=24, segments=1, wobble=0.0),
                  Level(length=30.0, angle=20.0, angle_random=13.0, segments=3, wobble=6.0, ribbon_width=0.022)),
        0.5, gravitropism=-0.3, phototropism=0.3, apical_dominance=0.0, tip_radius=0.002, crown_shape="CYLINDER",
        crown_width=1.0, leaves_per_twig=0),
    "REED": _species(
        "reed", (Level(length=0.02, children=16, segments=1, wobble=0.0),
                 Level(length=48.0, angle=7.0, angle_random=6.0, segments=3, wobble=2.0, ribbon_width=0.035)),
        1.7, gravitropism=-0.06, apical_dominance=0.0, tip_radius=0.002, crown_shape="CYLINDER", crown_width=0.5,
        leaves_per_twig=0),
    "FLOWERS": _species(
        "flowers", (Level(length=0.08, children=9, segments=1, wobble=0.0),
                    Level(length=10.0, angle=30.0, angle_random=18.0, segments=2, wobble=6.0)),
        0.45, gravitropism=0.15, phototropism=0.3, apical_dominance=0.0, tip_radius=0.002, crown_shape="CYLINDER",
        crown_width=0.9, leaf_size=0.26, leaf_aspect=1.0, leaves_per_twig=1, leaf_kind="CLUSTER"),
}

#: Bark, then leaves: the atlas they are painted with, and its colours at the stalk and the tip.
_LOOKS: dict[str, tuple[Colour, str, Colour, Colour]] = {
    "OAK": ((0.1, 0.07, 0.045), "ROUND", (0.13, 0.25, 0.07), (0.42, 0.56, 0.2)),
    "AUTUMN_OAK": ((0.1, 0.07, 0.045), "MAPLE", (0.6, 0.17, 0.05), (0.95, 0.58, 0.14)),
    "BIRCH": ((0.55, 0.54, 0.5), "ROUND", (0.24, 0.38, 0.1), (0.62, 0.7, 0.28)),
    "AUTUMN_BIRCH": ((0.55, 0.54, 0.5), "ROUND", (0.7, 0.45, 0.08), (0.98, 0.8, 0.25)),
    "PINE": ((0.09, 0.055, 0.035), "NEEDLE", (0.12, 0.23, 0.13), (0.27, 0.43, 0.24)),
    "SNOWY_PINE": ((0.09, 0.055, 0.035), "NEEDLE", (0.16, 0.25, 0.2), (0.9, 0.94, 0.97)),
    "SAKURA": ((0.08, 0.045, 0.04), "BLOSSOM", (0.86, 0.46, 0.58), (1.0, 0.78, 0.86)),
    "ACACIA": ((0.14, 0.09, 0.055), "ROUND", (0.24, 0.31, 0.09), (0.55, 0.6, 0.24)),
    "JUNGLE_TREE": ((0.13, 0.1, 0.07), "ROUND", (0.06, 0.21, 0.05), (0.3, 0.5, 0.13)),
    "DEAD_TREE": ((0.2, 0.17, 0.14), "ROUND", (0.2, 0.2, 0.1), (0.3, 0.3, 0.2)),
    "PALM": ((0.2, 0.14, 0.09), "NEEDLE", (0.15, 0.31, 0.07), (0.46, 0.6, 0.2)),
    "BUSH": ((0.1, 0.07, 0.045), "ROUND", (0.14, 0.27, 0.08), (0.4, 0.54, 0.2)),
    "DRY_BUSH": ((0.16, 0.12, 0.08), "ROUND", (0.26, 0.25, 0.11), (0.47, 0.44, 0.22)),
    "FERN": ((0.1, 0.12, 0.05), "NEEDLE", (0.11, 0.28, 0.07), (0.38, 0.57, 0.17)),
    "GRASS": ((0.1, 0.12, 0.05), "", (0.07, 0.14, 0.03), (0.24, 0.33, 0.09)),
    "DRY_GRASS": ((0.2, 0.16, 0.08), "", (0.24, 0.18, 0.07), (0.55, 0.44, 0.2)),
    "REED": ((0.1, 0.12, 0.05), "", (0.12, 0.17, 0.05), (0.42, 0.38, 0.17)),
    "FLOWERS": ((0.1, 0.16, 0.05), "BLOSSOM", (0.2, 0.36, 0.1), (0.94, 0.62, 0.25)),
    "IVY": ((0.1, 0.07, 0.045), "ROUND", (0.075, 0.19, 0.05), (0.27, 0.44, 0.13)),
}


#: Which leaves turn in autumn, to what (one tree this, another that), and fall; the rest stay green.
_TURNING: dict[str, tuple[Colour, Colour]] = {
    "OAK": ((0.5, 0.17, 0.03), (0.55, 0.36, 0.07)),
    "AUTUMN_OAK": ((0.62, 0.12, 0.03), (0.75, 0.36, 0.06)),
    "BIRCH": ((0.78, 0.5, 0.06), (0.7, 0.56, 0.12)),
    "AUTUMN_BIRCH": ((0.78, 0.46, 0.05), (0.75, 0.56, 0.12)),
    "SAKURA": ((0.6, 0.15, 0.06), (0.7, 0.3, 0.08)),
    "BUSH": ((0.42, 0.13, 0.05), (0.42, 0.3, 0.09)),
}
#: Low growth that dries where it stands instead.
_DRYING = ("FERN", "GRASS", "REED", "DRY_GRASS", "DRY_BUSH")


# --------------------------------------------------------------------------------------------
# Models


def _in_season(nodes: Nodes, look: str, color: Any, chance: Any) -> Any:
    """A leaf's colour as the season has it."""
    now = weather(nodes, instanced=True)
    if look in _TURNING:
        light = nodes.add("ShaderNodeRGBToBW", {"Color": color}).outputs[0]
        shade = nodes.math('ADD', 0.45, nodes.math('MULTIPLY', light, 2.4))
        one, other = _TURNING[look]
        leaf = nodes.vector('SCALE', nodes.mix(nodes.math('FRACT', nodes.math('MULTIPLY', chance, 5.7)), (*one, 1.0),
                                               (*other, 1.0)), scale=shade)
        color = nodes.mix(nodes.math('MULTIPLY', now["Turn"], 0.92), color, leaf)
        if look != "SAKURA":  # which flowers then
            color = nodes.mix(nodes.math('MULTIPLY', now["Fresh"], 0.7), color,
                              nodes.mix(1.0, color, (1.35, 1.5, 0.7, 1.0), 'MULTIPLY'))
    elif look in _DRYING:
        color = nodes.mix(nodes.math('MULTIPLY', now["Dry"], 0.85), color,
                          nodes.mix(1.0, color, (2.3, 1.15, 0.9, 1.0), 'MULTIPLY'))
    return snowed(nodes, color, now["Snow"], low=-0.25, high=0.45, most=0.9)


def _leaf_material(name: str, look: str) -> bpy.types.Material:
    """Leaves cut out of a painted atlas, or a plain blade's colours up its length; each instance a
    shade of its own, turning with the season (``seasons``)."""
    found = shared(name)
    if found is not None:
        return found
    _, atlas, base, tip = _LOOKS[look]
    made, nodes, shader = material(name, tuple(0.5 * (a + b) for a, b in zip(base, tip, strict=True)), 0.6)
    links = nodes.tree.links
    uv = nodes.add("ShaderNodeTexCoord").outputs["UV"]
    shown: Any = 1.0
    if atlas:
        pixels = (foliage.leaf_atlas(atlas, (1, 1), 512, base=base, tip=tip, seed=3) if look in ("PALM", "FERN")
                  else _sprays(atlas, base, tip))
        image = bpy.data.images.new(name, pixels.shape[1], pixels.shape[0], alpha=True)
        image.pixels.foreach_set(pixels.ravel())  # pyright: ignore[reportArgumentType]
        image.pack()
        painted = nodes.add("ShaderNodeTexImage", {"Vector": uv}, image=image)
        color = painted.outputs["Color"]
        # As opaque as it is painted: seen from far, a pixel is many leaves and gaps, less than half of it
        # leaf, and with a limit whole forests would be cut away.
        shown = painted.outputs["Alpha"]
    else:
        height = nodes.add("ShaderNodeSeparateXYZ", {"Vector": uv}).outputs[1]
        color = nodes.mix(nodes.ramp(height, 0.0, 0.5), (*base, 1.0), (*tip, 1.0))
    chance = nodes.add("ShaderNodeObjectInfo").outputs["Random"]
    color = nodes.add("ShaderNodeHueSaturation", {
        "Color": color, "Hue": nodes.math('ADD', 0.482, nodes.math('MULTIPLY', chance, 0.036)),
        "Value": nodes.math('ADD', 0.72, nodes.math('MULTIPLY', nodes.math('FRACT', nodes.math('MULTIPLY', chance, 7.3)),
                                                    0.5))}).outputs["Color"]
    color = _in_season(nodes, look, color, chance)
    _ = links.new(color, shader.inputs["Base Color"])
    shader.inputs["Specular IOR Level"].default_value = 0.25
    # Light shows through a leaf.
    through = nodes.add("ShaderNodeBsdfTranslucent", {"Color": color})
    both = nodes.add("ShaderNodeMixShader", {0: 0.35, 1: shader.outputs[0], 2: through.outputs[0]})
    end = next(node for node in nodes.tree.nodes if node.bl_idname == "ShaderNodeOutputMaterial")
    if atlas:  # cut out both alike
        clear = nodes.add("ShaderNodeBsdfTransparent")
        both = nodes.add("ShaderNodeMixShader", {0: shown, 1: clear.outputs[0], 2: both.outputs[0]})
    _ = links.new(both.outputs[0], end.inputs["Surface"])
    return made


def leaves(look: str) -> bpy.types.Material:
    """The leaves of a look (``IVY``, ``BUSH`` ...): sprays cut out of a painted atlas of 2 x 2, made once in a file."""
    return _leaf_material(f"{look.title()} Leaves", look)


def _sprays(kind: str, base: Colour, tip: Colour) -> F32:
    """
    An atlas of 2 x 2 leafy sprays, 1024 pixels a side, each of many small bunches of leaves: a card
    of a tree seen by the thousand is a metre of foliage, not one leaf.
    """
    side = 512
    # Painted no finer than they are laid down.
    bunch = foliage.leaf_atlas(kind, (2, 2), side // 2, base=base, tip=tip, seed=3).reshape(2, side // 4, 2, side // 4, 4)
    bunches = [bunch[row, :, column] for row in range(2) for column in range(2)]
    atlas = np.zeros((2 * side, 2 * side, 4), dtype=np.float32)
    atlas[..., :3] = 0.5 * (np.array(base) + np.array(tip))  # so mipmaps do not darken the leaves' edges
    for cell in range(4):
        rng = np.random.default_rng((cell, 17))
        spray = atlas[side * (cell // 2):side * (cell // 2 + 1), side * (cell % 2):side * (cell % 2 + 1)]
        for x, y, turn, across, light in (_fir if kind == "NEEDLE" else _bough)(rng):
            _stamp(spray, bunches[int(rng.integers(4))], x, y, turn, across, light)
    return atlas


def _bough(rng: np.random.Generator) -> list[tuple[float, float, float, float, float]]:
    """Where a broad-leaved spray's bunches go: x, y (shares of the cell), turn from upright,
    breadth, and light, those behind first."""
    placed: list[tuple[float, float, float, float, float]] = [(0.5, 0.1, 0.0, 0.22, 0.8)]
    count = 60
    for i in range(count):
        radius, heading = 0.37 * math.sqrt(float(rng.random())), float(rng.uniform(0.0, 2.0 * math.pi))
        x, y = 0.5 + radius * math.cos(heading), 0.53 + 1.05 * radius * math.sin(heading)
        turn = math.atan2(0.5 - x, y - 0.12) * 0.9 + float(rng.normal(0.0, 0.35))
        placed.append((x, y, turn, float(rng.uniform(0.15, 0.22)), 0.78 + 0.42 * i / count + 0.3 * (y - 0.5)))
    return placed


def _fir(rng: np.random.Generator) -> list[tuple[float, float, float, float, float]]:
    """A conifer's spray: side shoots of needles in pairs up a twig, shorter toward its tip."""
    placed: list[tuple[float, float, float, float, float]] = []
    pairs = 8
    for i in range(pairs):
        up = i / (pairs - 1)
        reach = 0.46 * (1.0 - 0.74 * up) * float(rng.uniform(0.86, 1.0))
        for hand in (-1.0, 1.0):
            rise = 0.55 + float(rng.normal(0.0, 0.06))
            turn = -hand * math.atan2(1.0, rise)
            for part in (0.2, 0.5, 0.8):
                placed.append((0.5 + hand * reach * part, 0.06 + 0.76 * up + rise * reach * part, turn,
                               0.17 - 0.05 * up, 0.95 + 0.4 * up))
        placed.append((0.5, 0.08 + 0.76 * up, 0.0, 0.16, 1.0 + 0.3 * up))
    placed.append((0.5, 0.92, 0.0, 0.14, 1.35))
    return placed


def _stamp(onto: F32, what: F32, x: float, y: float, turn: float, across: float, light: float) -> None:
    """Lay a turned picture over another, its middle at x, y (shares of it), rows from the bottom."""
    side = onto.shape[0]
    half = 0.71 * across * side
    left, right = max(0, math.floor(x * side - half)), min(side, math.ceil(x * side + half))
    low, high = max(0, math.floor(y * side - half)), min(side, math.ceil(y * side + half))
    if right <= left or high <= low:
        return
    dx = (np.arange(left, right) + 0.5 - x * side)[None] / (across * side)
    dy = (np.arange(low, high) + 0.5 - y * side)[:, None] / (across * side)
    c, s = math.cos(turn), math.sin(turn)
    u, v = c * dx + s * dy + 0.5, -s * dx + c * dy + 0.5
    size = what.shape[0]
    row, column = np.nonzero((u >= 0.0) & (u < 1.0) & (v >= 0.0) & (v < 1.0))
    picked = what[(v[row, column] * size).astype(np.int64), (u[row, column] * size).astype(np.int64)]
    seen = np.nonzero(picked[:, 3])[0]  # most of a bunch's picture is clear
    row, column, picked = low + row[seen], left + column[seen], picked[seen]
    here, share = onto[row, column], picked[:, 3:]
    here[:, :3] += (np.clip(picked[:, :3] * light, 0.0, 1.0) - here[:, :3]) * share
    here[:, 3:] = np.maximum(here[:, 3:], share)
    onto[row, column] = here


def _bark_material(name: str, color: Colour) -> bpy.types.Material:
    found = shared(name)
    if found is not None:
        return found
    made, nodes, shader = material(name, color, 0.9)
    grain = nodes.noise(nodes.vector('MULTIPLY', nodes.add("ShaderNodeTexCoord").outputs["Object"], (7.0, 7.0, 1.2)), 1.0,
                        4.0)
    links = nodes.tree.links
    bark = nodes.mix(nodes.ramp(grain, 0.3, 0.7), (*(c * 0.55 for c in color), 1.0),
                     (*(min(1.0, c * 1.35) for c in color), 1.0))
    _ = links.new(snowed(nodes, bark, weather(nodes, instanced=True)["Snow"]), shader.inputs["Base Color"])
    _ = links.new(nodes.add("ShaderNodeBump", {"Height": grain, "Strength": 0.4, "Distance": 0.04}).outputs[0],
                  shader.inputs["Normal"])
    return made


def _grown(species: str, look: str | None = None) -> Callable[..., bpy.types.Object]:
    def model(name: str, seed: int, collection: bpy.types.Collection, bare: bool = False) -> bpy.types.Object:
        rules = _SPECIES[species]
        worn = look or species
        skeleton = foliage.grow(rules, seed=seed)
        woody = species not in ("GRASS", "REED", "FERN", "FLOWERS")
        single = worn == "FERN" or not _LOOKS[worn][1]
        # Leaves hide the twigs that bear them; without leaves they are what there is to see.
        every = bare or species == "DEAD_TREE"
        obj = foliage.build_tree(skeleton, name=name, ring_segments=(4 if bare else 6) if woody else 3,
                                 leaf_atlas=(1, 1) if single else (2, 2), leaves=not bare,
                                 max_level=None if every else min(1, len(rules.levels) - 1))
        mesh = obj.data
        assert isinstance(mesh, bpy.types.Mesh)
        for used in obj.users_collection:
            used.objects.unlink(obj)
        collection.objects.link(obj)
        for slot, made in enumerate((_bark_material(f"{worn.title()} Bark", _LOOKS[worn][0]),
                                     _leaf_material(f"{worn.title()} Leaves", worn))):
            old = mesh.materials[slot]
            mesh.materials[slot] = made
            if old is not None and old.users == 0:
                bpy.data.materials.remove(old)
        return obj

    return model


def _turned(profile: Floats, sides: int, ribs: int = 0, depth: float = 0.0) -> tuple[Floats, npt.NDArray[np.int32]]:
    """A profile of (radius, height) points turned round the z axis, its surface pressed in between
    ``ribs``."""
    turn = np.arange(sides) * 2.0 * math.pi / sides
    press = 1.0 - depth * (0.5 - 0.5 * np.cos(turn * ribs)) if ribs else np.ones(sides)
    ring = np.stack((np.cos(turn) * press, np.sin(turn) * press), axis=-1)
    positions = np.concatenate((profile[:, None, :1] * ring[None], np.broadcast_to(profile[:, None, 1:], (len(profile), sides, 1))),
                               axis=2)
    index = np.arange(len(profile) * sides, dtype=np.int32).reshape(len(profile), sides)
    beside = np.roll(index, -1, axis=1)
    return positions.reshape(-1, 3), np.stack((index[:-1], beside[:-1], beside[1:], index[1:]), axis=-1).reshape(-1, 4)


def _cactus(name: str, seed: int, collection: bpy.types.Collection) -> bpy.types.Object:
    """A column cactus with a few arms that turn up."""
    rng = np.random.default_rng((seed, 5))
    pieces: list[tuple[Floats, npt.NDArray[np.int32]]] = []

    def column(path: Floats, radius: float) -> None:
        steps = np.linalg.norm(np.diff(path, axis=0), axis=1)
        along = np.concatenate(([0.0], np.cumsum(steps)))
        left = along[-1] - along
        wide = radius * np.sqrt(np.clip(left / (1.3 * radius), 0.0, 1.0) * (2.0 - np.clip(left / (1.3 * radius), 0.0, 1.0)))
        wide[-1] = 0.02 * radius
        flat, faces = _turned(np.column_stack((wide, np.zeros(len(path)))), 16, 8, 0.22)
        rings = flat.reshape(len(path), 16, 3)
        ahead = np.gradient(path, axis=0)
        ahead /= np.linalg.norm(ahead, axis=1, keepdims=True)
        side = np.cross(ahead, (0.0, 1.0, 0.0) if abs(ahead[0][1]) < 0.7 else (1.0, 0.0, 0.0))
        side /= np.linalg.norm(side, axis=1, keepdims=True)
        other = np.cross(ahead, side)
        pieces.append(((path[:, None] + rings[..., :1] * side[:, None] + rings[..., 1:2] * other[:, None]).reshape(-1, 3),
                       faces))

    tall, radius = 3.0, 0.24
    column(np.column_stack((np.zeros(16), np.zeros(16), np.concatenate((np.linspace(0.0, tall - 0.3, 9),
                                                                     tall - 0.3 * np.linspace(0.85, 0.0, 7))))), radius)
    for turn in np.arange(int(rng.integers(1, 4))) * 2.2 + rng.uniform(0.0, 6.0):
        out = np.array((math.cos(turn), math.sin(turn), 0.0))
        at, up, reach = rng.uniform(0.9, 1.6), rng.uniform(0.6, 1.2), 0.5
        bend = np.linspace(0.0, math.pi / 2.0, 7)
        elbow = out[None] * (reach * np.sin(bend))[:, None] + np.array((0, 0, 1.0))[None] * (reach * (1 - np.cos(bend)))[:, None]
        rise = elbow[-1] + np.array((0, 0, 1.0))[None] * np.concatenate((np.linspace(0.1, up - 0.2, 5),
                                                                       up - 0.2 * np.linspace(0.8, 0.0, 6)))[:, None]
        column(np.concatenate((elbow, rise)) + np.array((0, 0, at)), 0.68 * radius)
    starts = np.cumsum([0, *(len(p) for p, _ in pieces)])
    mesh = make_mesh(name, np.concatenate([p for p, _ in pieces]),
                     np.concatenate([f + s for (_, f), s in zip(pieces, starts, strict=False)]))
    look = shared("Cactus") or material("Cactus", (0.09, 0.19, 0.07), 0.7)[0]
    return add_object(name, mesh, collection, part="cactus", materials=(look,))


def _palm(name: str, seed: int, collection: bpy.types.Collection) -> bpy.types.Object:
    """A palm: a bare trunk leaning into a curve, and a crown of drooping fronds."""
    rng = np.random.default_rng((seed, 4))
    tall = 7.0
    t = np.linspace(0.0, 1.0, 12)
    heading, lean = float(rng.uniform(0.0, 2.0 * math.pi)), float(rng.uniform(0.3, 1.5))
    trunk, faces = _turned(np.column_stack((0.11 + 0.05 * (1.0 - t) + 0.1 * np.exp(-t * 14.0), t * tall)), 8)
    share = np.clip(trunk[:, 2] / tall, 0.0, 1.0)
    out = np.array((math.cos(heading), math.sin(heading)))
    trunk[:, :2] += (lean * share ** 1.7)[:, None] * out
    head = np.array((*(lean * out), tall - 0.05))
    pieces, uvs, slots = [(trunk, faces)], [np.column_stack((np.tile(np.arange(8) / 4.0, 12), np.repeat(t * 4.0, 8)))], [0]
    count = int(rng.integers(15, 20))
    along = np.linspace(0.0, 1.0, 8)
    for i in range(count):
        turn = i * math.radians(137.5) + float(rng.normal(0.0, 0.15))
        # The youngest stand up in the middle, the oldest hang.
        rise = math.radians(72.0 - 80.0 * i / count + float(rng.normal(0.0, 6.0)))
        length = float(rng.uniform(2.6, 3.4))
        bend = rise - along * math.radians(75.0 + 20.0 * i / count)
        step = length / (len(along) - 1)
        way = np.array((math.cos(turn), math.sin(turn), 0.0))
        spine = np.zeros((len(along), 3))
        spine[1:] = np.cumsum(np.cos(bend[:-1])[:, None] * way + np.sin(bend[:-1])[:, None] * np.array((0.0, 0.0, 1.0)), axis=0
                              ) * step
        side = np.array((-way[1], way[0], 0.0))
        fold = np.array((0.0, 0.0, 1.0))
        half = 0.62
        columns = np.stack([spine + head + side * half * u - fold * 0.34 * half * abs(u) for u in (-1.0, 0.0, 1.0)], axis=1)
        index = np.arange(len(along) * 3, dtype=np.int32).reshape(-1, 3)
        quads = np.stack((index[:-1, :-1], index[:-1, 1:], index[1:, 1:], index[1:, :-1]), axis=-1).reshape(-1, 4)
        pieces.append((columns.reshape(-1, 3), quads))
        uvs.append(np.column_stack((np.tile((0.02, 0.5, 0.98), len(along)), np.repeat(0.02 + 0.96 * along, 3))))
        slots.append(1)
    starts = np.cumsum([0, *(len(p) for p, _ in pieces)])
    mesh = make_mesh(name, np.concatenate([p for p, _ in pieces]),
                     np.concatenate([f + s for (_, f), s in zip(pieces, starts, strict=False)]), uvs=np.concatenate(uvs))
    slot = np.concatenate([np.full(len(f), k, dtype=np.int32) for (_, f), k in zip(pieces, slots, strict=True)])
    obj = add_object(name, mesh, collection, part="palm", materials=(_bark_material("Palm Bark", _LOOKS["PALM"][0]),
                                                                     _leaf_material("Palm Leaves", "PALM")))
    mesh.polygons.foreach_set("material_index", slot)
    return obj


def _mushroom(name: str, seed: int, collection: bpy.types.Collection) -> bpy.types.Object:
    """A giant mushroom: a stem flaring at its foot, a domed cap with a pale gilled underside."""
    rng = np.random.default_rng((seed, 6))
    tall, cap, dome = 4.0, float(rng.uniform(1.2, 1.9)), float(rng.uniform(0.6, 1.1))
    t = np.linspace(0.0, 1.0, 9)
    stem = np.column_stack((0.2 + 0.2 * np.exp(-t * 6.0) + 0.05 * np.exp(-(1.0 - t) * 6.0), t * (tall - dome)))
    curl = np.linspace(0.0, math.pi / 2.0, 9)
    under = np.column_stack((np.linspace(0.26, cap * 0.94, 5), (tall - dome) - 0.1 * np.sin(np.linspace(0, math.pi, 5))))
    over = np.column_stack((cap * np.cos(curl), (tall - dome) + dome * np.sin(curl) ** 0.85))
    over[0] = (cap, tall - dome - 0.03)
    over[-1, 0] = 0.01
    sides = 20
    pieces = [_turned(stem, sides), _turned(under, sides, 10, 0.0), _turned(over, sides)]
    starts = np.cumsum([0, *(len(p) for p, _ in pieces)])
    positions = np.concatenate([p for p, _ in pieces])
    share = np.clip(positions[:, 2] / tall, 0.0, 1.0)
    positions[:, 0] += float(rng.uniform(-0.5, 0.5)) * share ** 2  # a bent stem
    flesh = np.concatenate([np.full(len(p), v) for (p, _), v in zip(pieces, (1.0, 1.0, 0.0), strict=True)])
    mesh = make_mesh(name, positions, np.concatenate([f + s for (_, f), s in zip(pieces, starts, strict=False)]),
                     attributes={"flesh": flesh})
    look = shared("Mushroom")
    if look is None:
        look, nodes, shader = material("Mushroom", (0.5, 0.06, 0.05), 0.45)
        chance = nodes.add("ShaderNodeObjectInfo").outputs["Random"]
        spots = nodes.add("ShaderNodeTexVoronoi", {"Vector": nodes.add("ShaderNodeTexCoord").outputs["Object"], "Scale": 1.9}
                          ).outputs["Distance"]
        skin = nodes.mix(nodes.math('GREATER_THAN', chance, 0.5), (0.45, 0.04, 0.05, 1.0), (0.13, 0.08, 0.42, 1.0))
        skin = nodes.mix(nodes.ramp(spots, 0.2, 0.14), skin, (0.85, 0.8, 0.7, 1.0))
        color = nodes.mix(nodes.attribute("flesh", "Fac"), skin, (0.62, 0.54, 0.42, 1.0))
        links = nodes.tree.links
        _ = links.new(color, shader.inputs["Base Color"])
    return add_object(name, mesh, collection, part="mushroom", materials=(look,))


def _crystal(name: str, seed: int, collection: bpy.types.Collection) -> bpy.types.Object:
    """A cluster of six-sided crystals growing out from one root, faintly glowing."""
    rng = np.random.default_rng((seed, 7))
    pieces: list[tuple[Floats, npt.NDArray[np.int32]]] = []
    for i in range(int(rng.integers(5, 9))):
        tall = 2.0 * (1.0 if i == 0 else float(rng.uniform(0.3, 0.75)))
        wide = tall * float(rng.uniform(0.1, 0.16))
        flat, faces = _turned(np.array(((wide * 0.8, -0.2), (wide, tall * 0.55), (wide * 0.95, tall * 0.8), (0.004, tall))), 6)
        tilt, turn = (0.12 if i == 0 else float(rng.uniform(0.25, 0.8))), float(rng.uniform(0.0, 2.0 * math.pi))
        c, s = math.cos(tilt), math.sin(tilt)
        lean = np.array(((c, 0.0, s), (0.0, 1.0, 0.0), (-s, 0.0, c)))
        c, s = math.cos(turn), math.sin(turn)
        pieces.append((flat @ (np.array(((c, -s, 0.0), (s, c, 0.0), (0.0, 0.0, 1.0))) @ lean).T, faces))
    starts = np.cumsum([0, *(len(p) for p, _ in pieces)])
    mesh = make_mesh(name, np.concatenate([p for p, _ in pieces]),
                     np.concatenate([f + s for (_, f), s in zip(pieces, starts, strict=False)]), smooth=False)
    look = shared("Crystal")
    if look is None:
        look, nodes, shader = material("Crystal", (0.12, 0.45, 0.6), 0.08)
        chance = nodes.add("ShaderNodeObjectInfo").outputs["Random"]
        color = nodes.mix(chance, (0.05, 0.42, 0.62, 1.0), (0.45, 0.1, 0.6, 1.0))
        links = nodes.tree.links
        for socket in ("Base Color", "Emission Color"):
            _ = links.new(color, shader.inputs[socket])
        shader.inputs["Emission Strength"].default_value = 0.35
        shader.inputs["Coat Weight"].default_value = 0.5
    return add_object(name, mesh, collection, part="crystal", materials=(look,))


def stone() -> bpy.types.Material:
    """The weathered grey stone of the landscape's boulders, made once in a file."""
    look = shared("Boulder")
    if look is None:
        look, nodes, shader = material("Boulder", (0.21, 0.2, 0.185), 0.9)
        place = nodes.add("ShaderNodeTexCoord").outputs["Object"]
        grain = nodes.noise(place, 2.6, 8.0, Roughness=0.65)
        chance = nodes.add("ShaderNodeObjectInfo").outputs["Random"]
        color = nodes.mix(nodes.ramp(grain, 0.3, 0.7), (0.1, 0.095, 0.085, 1.0), (0.32, 0.305, 0.28, 1.0))
        color = nodes.mix(nodes.math('MULTIPLY', chance, 0.35), color, (0.26, 0.2, 0.14, 1.0))
        links = nodes.tree.links
        color = snowed(nodes, color, weather(nodes, instanced=True)["Snow"], low=0.45, high=0.7)
        _ = links.new(color, shader.inputs["Base Color"])
        _ = links.new(nodes.add("ShaderNodeBump", {"Height": grain, "Strength": 0.5, "Distance": 0.08}).outputs[0],
                      shader.inputs["Normal"])
    return look


def _boulder(name: str, seed: int, collection: bpy.types.Collection) -> bpy.types.Object:
    rng = np.random.default_rng((seed, 8))
    size = (float(rng.uniform(1.0, 1.7)), float(rng.uniform(0.9, 1.4)), 1.0)
    obj = rocks.rock("BOULDER", size=size, facets=22, chisel=0.35, seed=seed, name=name)
    mesh = obj.data
    assert isinstance(mesh, bpy.types.Mesh)
    for used in obj.users_collection:
        used.objects.unlink(obj)
    collection.objects.link(obj)
    mesh.materials.append(stone())
    return obj


#: Every kind there is to place, by name.
KINDS: dict[str, Kind] = {
    **{name: Kind(rules.default_height, _grown(name), sink=0.015, sheds=name in _TURNING or name == "FLOWERS")
       for name, rules in _SPECIES.items()},
    "AUTUMN_OAK": Kind(9.0, _grown("OAK", "AUTUMN_OAK"), sink=0.015, sheds=True),
    "AUTUMN_BIRCH": Kind(10.0, _grown("BIRCH", "AUTUMN_BIRCH"), sink=0.015, sheds=True),
    "SNOWY_PINE": Kind(13.0, _grown("PINE", "SNOWY_PINE"), sink=0.015),
    "DRY_BUSH": Kind(1.4, _grown("BUSH", "DRY_BUSH"), follow=0.3),
    "DRY_GRASS": Kind(0.5, _grown("GRASS", "DRY_GRASS"), follow=0.5),
    "PALM": Kind(8.0, _palm, lean=4.0),
    "CACTUS": Kind(3.0, _cactus, lean=2.0),
    "MUSHROOM": Kind(4.0, _mushroom, lean=6.0, sink=0.03),
    "CRYSTAL": Kind(2.0, _crystal, lean=8.0, follow=0.7, sink=0.02),
    "BOULDER": Kind(1.0, _boulder, lean=25.0, follow=0.6, sink=0.28, variants=5),
}

#: The kinds that are trees.
TREES: tuple[str, ...] = ("OAK", "BIRCH", "PINE", "SAKURA", "ACACIA", "PALM", "JUNGLE_TREE", "AUTUMN_OAK", "AUTUMN_BIRCH",
                          "SNOWY_PINE", "DEAD_TREE")


#: The collection every kind's models are in, one collection to a kind; the property that says which.
MODELS = "Plant Models"
_MODEL = "agent_plant_model"
#: The property of a model: how many times its size as grown it is.
_TIMES = "agent_times"


def models(kind: str) -> bpy.types.Collection:
    """
    The models of a kind, in a collection of their own: made once in a file, and used by every
    landscape in it. They are ``<Kind> 0`` on, the order ``place`` numbers them in; those that shed their
    leaves have as many again half bare, and bare, once a season needs them (``undress``).
    """
    for found in bpy.data.collections:
        if found.get(_MODEL) == kind and found.library is None and len(found.objects) >= KINDS[kind].variants:
            return found
    entry = KINDS[kind]
    scene = bpy.context.scene
    assert scene is not None
    shelf = next((c for c in scene.collection.children if c.get(_MODEL) == "ALL"), None)
    if shelf is None:
        shelf = bpy.data.collections.new(MODELS)
        shelf[_MODEL] = "ALL"
        scene.collection.children.link(shelf)
        for layer in scene.view_layers:
            layer.layer_collection.children[shelf.name].exclude = True
    title = kind.title().replace("_", " ")
    home = bpy.data.collections.new(f"{title} Models")
    shelf.children.link(home)
    for i in range(entry.variants):
        obj = entry.model(f"{title} {i}", 31 * i + 1, home)
        mesh = obj.data
        assert isinstance(mesh, bpy.types.Mesh)
        co = np.empty(3 * len(mesh.vertices), dtype=np.float32)
        mesh.vertices.foreach_get("co", co)
        times = entry.tall / float(co[2::3].max())
        mesh.vertices.foreach_set("co", co * times)
        mesh.update()
        obj[_TIMES] = times
    home[_MODEL] = kind  # last: it is whole
    undress(now(), [home])
    return home


def undress(month: float, homes: Sequence[bpy.types.Collection] | None = None) -> None:
    """Make the half bare and bare models a month needs, of all the kinds there are models of or those in
    ``homes``, unless they are there."""
    if 4.8 < month < 9.8:
        return
    for home in homes if homes is not None else [c for c in bpy.data.collections if c.get(_MODEL) in KINDS and c.library is None]:
        kind = str(home[_MODEL])
        entry = KINDS[kind]
        full = sorted(home.objects, key=lambda obj: obj.name)
        if not entry.sheds or len(full) != entry.variants:
            continue
        title = kind.title().replace("_", " ")
        for i, whole in enumerate(full):
            mesh = whole.data
            assert isinstance(mesh, bpy.types.Mesh)
            obj = bpy.data.objects.new(f"{title} {entry.variants + i}", _thinned(mesh, i))
            home.objects.link(obj)
            bare = entry.model(f"{title} {2 * entry.variants + i}", 31 * i + 1, home, bare=True)
            twigs = bare.data
            assert isinstance(twigs, bpy.types.Mesh)
            if twigs.vertices:
                co = np.empty(3 * len(twigs.vertices), dtype=np.float32)
                twigs.vertices.foreach_get("co", co)
                twigs.vertices.foreach_set("co", co * np.float32(whole.get(_TIMES, 1.0)))
                twigs.update()


def _thinned(mesh: bpy.types.Mesh, seed: int) -> bpy.types.Mesh:
    """A plant's mesh with more than half of its leaves gone."""
    thin = mesh.copy()
    assert thin is not None
    layer: Any = thin.attributes.get("leaf")
    if layer is None or not len(layer.data):
        return thin
    leaf = np.empty(len(layer.data), dtype=np.int32)
    layer.data.foreach_get("value", leaf)
    gone = np.random.default_rng((seed, 23)).random(int(leaf.max()) + 2) > 0.42
    going = np.flatnonzero((leaf >= 0) & gone[leaf])
    if len(going):
        work = bmesh.new()
        work.from_mesh(thin)
        work.verts.ensure_lookup_table()
        bmesh.ops.delete(work, geom=[work.verts[i] for i in going.tolist()], context='VERTS')
        work.to_mesh(thin)
        work.free()
    return thin


def drop_unused() -> None:
    """Take away the models no landscape in the file uses."""
    used = {str(obj[RECORD]["kind"]) for obj in bpy.data.objects if RECORD in obj}
    spare = [c for c in bpy.data.collections if _MODEL in c and c[_MODEL] != "ALL" and c[_MODEL] not in used
             and c.library is None]
    meshes = {obj.data for home in spare for obj in home.objects if obj.data is not None}
    looks = {slot for mesh in meshes for slot in getattr(mesh, "materials", ()) if slot is not None}
    bpy.data.batch_remove([*(obj for home in spare for obj in home.objects), *spare])
    bpy.data.batch_remove([mesh for mesh in meshes if mesh.users == 0])
    painted = {node.image for look in looks if look.users == 0 and look.node_tree is not None
               for node in look.node_tree.nodes if isinstance(node, bpy.types.ShaderNodeTexImage) and node.image}
    bpy.data.batch_remove([look for look in looks if look.users == 0])
    bpy.data.batch_remove([image for image in painted if image.users == 0])
    bpy.data.batch_remove([c for c in bpy.data.collections if c.get(_MODEL) == "ALL" and not c.children and not c.objects])


# --------------------------------------------------------------------------------------------
# Instances

_GROUP = "Agent Scatter"
#: The property of an object of instances: {"kind", "count"}.
RECORD = "agent_plants"


def _scatter_group() -> bpy.types.GeometryNodeTree:
    """The node group that puts a collection's objects on the mesh's points, by the points'
    ``variant``, ``rotation`` and ``scale`` attributes. Where the kind has them (``Variants`` over 0), the
    half bare and bare ones as the month, the point's ``warmth`` and its ``chance`` have it."""
    found = scatter_group()
    if found is not None:
        return found
    tree: Any = bpy.data.node_groups.new(_GROUP, 'GeometryNodeTree')
    face: Any = tree.interface
    face.new_socket("Geometry", in_out='INPUT', socket_type='NodeSocketGeometry')
    face.new_socket("Models", in_out='INPUT', socket_type='NodeSocketCollection')
    face.new_socket("Variants", in_out='INPUT', socket_type='NodeSocketInt')
    face.new_socket("Geometry", in_out='OUTPUT', socket_type='NodeSocketGeometry')
    nodes = Nodes(tree)
    start = nodes.add("NodeGroupInput")
    models = nodes.add("GeometryNodeCollectionInfo", {"Collection": start.outputs["Models"], "Separate Children": True,
                                                      "Reset Children": True})

    def stored(name: str, kind: str) -> Any:
        return nodes.add("GeometryNodeInputNamedAttribute", {"Name": name}, data_type=kind).outputs[0]

    # The same calendar as ``seasons``' shaders keep: when leaves fall, and come.
    month = nodes.add("ShaderNodeValue", name=MONTH, label="Month (1 to 12)")
    month.outputs[0].default_value = now()
    own = nodes.math('ADD', month.outputs[0], nodes.math('MULTIPLY', nodes.math('SUBTRACT', stored(CHANCE, 'FLOAT'), 0.5), SPREAD))
    stage = nodes.math('ADD', nodes.math('GREATER_THAN', own, 10.75), nodes.math('GREATER_THAN', own, 11.1))
    stage = nodes.math('ADD', stage, nodes.math('LESS_THAN', own, 4.0))
    stage = nodes.math('ADD', stage, nodes.math('LESS_THAN', own, 3.6))
    stage = nodes.math('MULTIPLY', stage, nodes.math('LESS_THAN', stored(WARMTH, 'FLOAT'), 20.3))
    picked = nodes.math('ADD', stored("variant", 'INT'), nodes.math('MULTIPLY', stage, start.outputs["Variants"]))
    placed = nodes.add("GeometryNodeInstanceOnPoints", {
        "Points": start.outputs["Geometry"], "Instance": models.outputs[0], "Pick Instance": True,
        "Instance Index": picked, "Rotation": stored("rotation", 'FLOAT_VECTOR'),
        "Scale": stored("scale", 'FLOAT')})
    _ = nodes.add("NodeGroupOutput", {0: placed.outputs[0]})
    tree[_GROUP] = 2
    return tree


def scatter_group() -> bpy.types.GeometryNodeTree | None:
    """The file's node group of ``place``, if it has one; its ``MONTH`` node's value is the month."""
    return next((g for g in bpy.data.node_groups if isinstance(g, bpy.types.GeometryNodeTree) and g.get(_GROUP) == 2
                 and g.library is None), None)


def _standing(kind: str, points: Floats, heights: Floats, normals: Floats, seed: int, warmth: Floats | None
              ) -> tuple[Floats, dict[str, npt.NDArray[Any]]]:
    """Where each plant's foot is, and what else the node group wants to know of it, by attribute."""
    entry = KINDS[kind]
    rng = np.random.default_rng((seed, len(points), 9))
    count = len(points)
    up = np.array((0.0, 0.0, 1.0)) * (1.0 - entry.follow) + normals * entry.follow
    tilt = np.radians(entry.lean)
    up = up + rng.normal(0.0, tilt * 0.5, (count, 3))
    up /= np.linalg.norm(up, axis=1, keepdims=True)
    turn = rng.uniform(0.0, 2.0 * math.pi, count)
    lean = np.arccos(np.clip(up[:, 2], -1.0, 1.0))
    toward = np.arctan2(up[:, 1], up[:, 0])
    values: dict[str, npt.NDArray[Any]] = {
        "rotation": _euler(turn, lean, toward), "scale": heights / entry.tall,
        WARMTH: np.full(count, 10.0) if warmth is None else warmth, CHANCE: rng.random(count),
        "variant": rng.integers(0, entry.variants, count).astype(np.int32)}
    return points - up * (entry.sink * heights)[:, None], values


def place(name: str, kind: str, points: Floats, heights: Floats, normals: Floats, collection: bpy.types.Collection,
          seed: int = 0, warmth: Floats | None = None) -> bpy.types.Object:
    """
    Instances of a kind's models on N x 3 ``points``, each ``heights`` metres tall, turned every
    way, tilted and sunk as the kind is.

    :param normals: N x 3 unit normals of the ground there.
    :param warmth: Each point's mean temperature, degrees Celsius, for the seasons; by default 10.
    :return: The object holding the points; the instances are its Geometry Nodes modifier's.
    """
    entry = KINDS[kind]
    count = len(points)
    feet, values = _standing(kind, points, heights, normals, seed, warmth)
    mesh = bpy.data.meshes.new(name)
    mesh.vertices.add(count)
    mesh.vertices.foreach_set("co", feet.astype(np.float32).ravel())
    for key in ("rotation", "scale", WARMTH, CHANCE):
        set_attribute(mesh, key, values[key])
    variant: Any = mesh.attributes.new("variant", 'INT', 'POINT')
    variant.data.foreach_set("value", values["variant"])
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    collection.objects.link(obj)
    modifier: Any = obj.modifiers.new("Scatter", 'NODES')
    group = _scatter_group()
    modifier.node_group = group
    sockets: dict[str, Any] = {str(getattr(item, "name", "")): item for item in group.interface.items_tree}
    given = modifier.properties.inputs
    getattr(given, sockets["Models"].identifier).value = models(kind)
    getattr(given, sockets["Variants"].identifier).value = entry.variants if entry.sheds else 0
    obj[RECORD] = {"kind": kind, "count": count}
    return obj


def replant(obj: bpy.types.Object, gone: npt.NDArray[np.bool_], more: tuple[Floats, Floats, Floats, Floats] | None = None, *,
            rise: Floats | None = None, seed: int = 0) -> bpy.types.Mesh:
    """
    A mesh for an object of ``place`` in place of its own, without the points that are ``gone`` and with ``more``;
    whatever the others have, they keep.

    :param gone: One for each point of the object's.
    :param more: The new ones' points, heights, normals and warmth, as ``place`` takes them.
    :param rise: How much higher each point of the object's is to stand, metres.
    """
    mesh = obj.data
    assert isinstance(mesh, bpy.types.Mesh)
    made = mesh.copy()
    assert made is not None
    try:
        if rise is not None and rise.any():
            co = np.empty(3 * len(made.vertices), dtype=np.float32)
            made.vertices.foreach_get("co", co)
            co[2::3] += rise.astype(np.float32)
            made.vertices.foreach_set("co", co)
        if gone.any():
            bm = bmesh.new()
            try:
                bm.from_mesh(made)
                bm.verts.ensure_lookup_table()
                bmesh.ops.delete(bm, geom=[bm.verts[i] for i in np.flatnonzero(gone).tolist()], context='VERTS')
                bm.to_mesh(made)
            finally:
                bm.free()
        if more is not None and len(more[0]):
            feet, values = _standing(str(obj[RECORD]["kind"]), *more[:3], seed, more[3])
            first = len(made.vertices)
            made.vertices.add(len(feet))
            for key, new in {"position": feet, **values}.items():
                attribute: Any = made.attributes[key]
                field = "vector" if new.ndim == 2 else "value"
                every = np.empty((len(made.vertices), *new.shape[1:]), dtype=np.int32 if key == "variant" else np.float32)
                attribute.data.foreach_get(field, every.ravel())
                every[first:] = new
                attribute.data.foreach_set(field, every.ravel())
        made.update()
    except BaseException:
        bpy.data.meshes.remove(made)
        raise
    return made


def _euler(turn: Floats, lean: Floats, toward: Floats) -> Floats:
    """XYZ Euler angles that turn about z by ``turn``, then lean over by ``lean`` toward a heading."""
    cl, sl = np.cos(lean), np.sin(lean)
    ch, sh = np.cos(toward), np.sin(toward)
    # Rz(h) Ry(l) Rz(-h) Rz(t)
    a, b = np.cos(turn - toward), np.sin(turn - toward)
    r00, r10, r20 = ch * cl * a - sh * b, sh * cl * a + ch * b, -sl * a
    r21, r22 = sl * b, cl
    return np.column_stack((np.arctan2(r21, r22), np.arcsin(np.clip(-r20, -1.0, 1.0)), np.arctan2(r10, r00)))

