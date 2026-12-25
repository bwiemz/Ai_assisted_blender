# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportPrivateUsage=false
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
A landscape from a painted map: a colour for the sea, one for mountains, one for a river, a
forest, a road. ``LEGEND`` says which.

A map is two pictures of the land from above, its north up, one over the other: the *land* (its
shape and its waters) and the *cover* (what grows there, roads and villages), so a forest can lie on
mountains. What is left unpainted is gentle country with what its climate brings. Maps are painted
by hand in Blender (the Landscape panel), drawn from a list of shapes (``draw``), or read from a
picture made elsewhere.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import Any, cast

import _agent
import bpy
import numpy as np
import numpy.typing as npt

from .._links import components, shortest
from .._numbers import number, shown, whole
from .._result import returns
from ..schema import suggest
from ..terrain import Heightfield, _bilinear, _fbm, _near, _ridged, _smoothstep
from ._make import Nodes
from .roads import mean_about

__all__ = (
    "LEGEND",
    "Map",
    "Mark",
    "Sketch",
    "covers",
    "draw",
    "finish",
    "images",
    "read",
    "regions",
    "sheet",
    "sketch",
)

F32 = npt.NDArray[np.float32]
Floats = npt.NDArray[np.float64]
Ints = npt.NDArray[np.int64]
Mask = npt.NDArray[np.bool_]
Bytes = npt.NDArray[np.uint8]
Colour = tuple[float, float, float]


@dataclass(frozen=True)
class Mark:
    """
    Something to paint.

    :ivar layer: ``LAND`` or ``COVER``.
    :ivar colour: What it is painted with, sRGB.
    :ivar line: It is drawn as a line, not filled in.
    """

    layer: str
    colour: Colour
    note: str
    line: bool = False


#: What can be painted. The names on ``COVER`` but ROAD and VILLAGE are ``biomes.BIOMES``.
LEGEND: dict[str, Mark] = {
    "SEA": Mark("LAND", (0.10, 0.24, 0.55), "Open water at height 0"),
    "LAKE": Mark("LAND", (0.25, 0.58, 0.92), "A lake, as high as the land round it"),
    "RIVER": Mark("LAND", (0.60, 0.92, 1.0), "A river as wide as it is drawn; it finds which way is down", True),
    "PLAINS": Mark("LAND", (0.66, 0.82, 0.45), "Nearly flat land"),
    "HILLS": Mark("LAND", (0.80, 0.70, 0.32), "Rolling hills"),
    "MOUNTAINS": Mark("LAND", (0.42, 0.33, 0.28), "Mountains, highest in the middle of what is painted"),
    "PLATEAU": Mark("LAND", (0.86, 0.47, 0.22), "A high, flat top with cliffs round it"),
    "ROAD": Mark("COVER", (0.0, 0.0, 0.0), "A road, with bridges where it crosses water", True),
    "VILLAGE": Mark("COVER", (0.92, 0.05, 0.08), "Houses along the roads there"),
    "FOREST": Mark("COVER", (0.12, 0.42, 0.14), "Oaks, birches and ferns"),
    "TAIGA": Mark("COVER", (0.05, 0.28, 0.30), "Pines"),
    "JUNGLE": Mark("COVER", (0.0, 0.62, 0.22), "Tall trees, palms and ferns"),
    "MEADOW": Mark("COVER", (0.55, 0.90, 0.35), "Grass and flowers"),
    "GRASSLAND": Mark("COVER", (0.72, 0.76, 0.28), "Open grass with a few trees"),
    "SHRUBLAND": Mark("COVER", (0.50, 0.52, 0.26), "Dry bushes"),
    "SAVANNA": Mark("COVER", (0.93, 0.72, 0.18), "Tall dry grass and acacias"),
    "DESERT": Mark("COVER", (0.97, 0.88, 0.60), "Sand, cacti and dry bushes"),
    "SWAMP": Mark("COVER", (0.27, 0.30, 0.10), "Reeds and dead trees"),
    "TUNDRA": Mark("COVER", (0.60, 0.62, 0.62), "Boulders and low growth"),
    "SNOW": Mark("COVER", (0.98, 0.99, 1.0), "Snow and boulders"),
    "AUTUMN": Mark("COVER", (0.95, 0.40, 0.05), "Woods in red and gold"),
    "BLOSSOM": Mark("COVER", (1.0, 0.62, 0.80), "Cherry trees in flower"),
    "MUSHROOM": Mark("COVER", (0.60, 0.20, 0.75), "Giant mushrooms"),
    "CRYSTAL": Mark("COVER", (0.35, 0.85, 0.85), "Glowing crystals"),
    "VOLCANIC": Mark("COVER", (0.33, 0.12, 0.20), "Black rock and ash"),
    "BADLANDS": Mark("COVER", (0.70, 0.27, 0.16), "Red rock and dust"),
}
_NAMES = tuple(LEGEND)
LAYERS = ("LAND", "COVER")
_ROLLING = "ROLLING"  # what is not painted
#: How many pixels a side a new map has.
PIXELS = 512
#: A map's highest mountains, as a share of its size.
_RELIEF = 0.2


@dataclass(frozen=True, eq=False)
class Map:
    """
    A map as grids, rows from the south: at each pixel one more than the index in ``LEGEND`` of what is
    painted there, or 0.
    """

    land: Bytes
    cover: Bytes

    def holds(self, what: str) -> Mask:
        """Where something of ``LEGEND`` is painted."""
        layer = self.land if LEGEND[what].layer == "LAND" else self.cover
        return layer == _NAMES.index(what) + 1

    def has(self, *what: str) -> bool:
        """Whether any of these is painted on it."""
        return any(bool(self.holds(name).any()) for name in what)

    def names(self) -> list[str]:
        """What is painted on it, as ``LEGEND`` orders it."""
        there = set(np.unique(self.land).tolist()) | set(np.unique(self.cover).tolist())
        return [name for i, name in enumerate(_NAMES) if i + 1 in there]


# -- Drawing one ----------------------------------------------------------------------------------


def _points(value: object, what: str, least: int) -> Floats:
    try:
        points = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError):
        points = np.empty((0, 0))
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < least or not np.isfinite(points).all():
        raise ValueError(f"{what} must be {least} or more x, y points, not {shown(value)}")
    return points


def _to_line(x: Floats, y: Floats, line: Floats) -> Floats:
    """Each place's distance from a line."""
    out = np.full(np.broadcast_shapes(x.shape, y.shape), np.inf)
    for a, b in pairwise(line):
        run = b - a
        t = np.clip(((x - a[0]) * run[0] + (y - a[1]) * run[1]) / max(float(run @ run), 1e-12), 0.0, 1.0)
        out = np.minimum(out, np.hypot(x - a[0] - t * run[0], y - a[1] - t * run[1]))
    return out


def _within(x: Floats, y: Floats, area: Floats) -> Mask:
    """Which places a polygon encloses."""
    inside = np.zeros(np.broadcast_shapes(x.shape, y.shape), dtype=np.bool_)
    for a, b in zip(area, np.roll(area, -1, axis=0), strict=True):
        if a[1] == b[1]:
            continue
        inside ^= ((y >= a[1]) != (y >= b[1])) & (x < a[0] + (y - a[1]) * (b[0] - a[0]) / (b[1] - a[1]))
    return inside


def covers(shape: Mapping[str, Any], x: Floats, y: Floats, across: float, called: str, *, least: float = 0.0) -> Mask:
    """
    Which of the places ``x``, ``y`` (which broadcast) a shape of ``draw`` covers.

    :param across: Metres a side of the land.
    :param called: What to call the shape in an error.
    :param least: Half the width of the thinnest line.
    :raises ValueError: For a shape without a place.
    """
    if "path" in shape:
        wide = number(shape.get("width", 0.02 * across), f"{called}'s width", low=0.0, above=True)
        return _to_line(x, y, _points(shape["path"], f"{called}'s path", 2)) <= max(0.5 * wide, least)
    if "area" in shape:
        return _within(x, y, _points(shape["area"], f"{called}'s area", 3))
    if "at" in shape:
        middle = _points([shape["at"]], f"{called}'s at", 1)[0]
        reach = number(shape.get("radius", 0.1 * across), f"{called}'s radius", low=0.0, above=True)
        return np.hypot(x - middle[0], y - middle[1]) <= reach
    raise ValueError(f"{called} has no place: give at and radius, area, or path and width")


def draw(shapes: Sequence[Mapping[str, Any]], size: float, *, pixels: int = PIXELS, on: Map | None = None) -> Map:
    """
    Draw a map from shapes, one after another, over ``on`` if given. Places are metres from the middle
    of the land, x to the east and y to the north. Each shape is a dict of ``what`` (a name in ``LEGEND``, or
    ``ERASE``) and where:

    - ``at`` (x, y) and ``radius``: a round patch;
    - ``area``: the corners of a patch of any shape;
    - ``path`` (points) and, if other than 2 % of ``size``, ``width``: a line, as for a RIVER or a ROAD.

    :param size: Metres a side of the land the map is of.
    :raises ValueError: For an unknown name, or a shape without a place.
    :raises TypeError: For a shape that is not a dict.
    """
    across = number(size, "size", low=0.0, above=True)
    side = whole(pixels, "pixels", low=32, high=4096)
    if on is None:
        layers = {name: np.zeros((side, side), dtype=np.uint8) for name in LAYERS}
    else:
        layers, side = {"LAND": on.land.copy(), "COVER": on.cover.copy()}, on.land.shape[0]
    at = ((np.arange(side) + 0.5) / side - 0.5) * across
    x, y = at[None, :], at[:, None]
    for k, shape in enumerate(shapes):
        if not isinstance(cast(object, shape), Mapping):
            raise TypeError(f"shape {k} must be a dict of 'what' and where, not {shown(shape)}")
        what = str(shape.get("what", "")).upper()
        if what not in LEGEND and what != "ERASE":
            raise ValueError(f"shape {k}: 'what' {shape.get('what')!r} is not one{suggest(what, LEGEND)}; there are {', '.join(_NAMES)}")
        unknown = set(shape) - {"what", "at", "radius", "area", "path", "width"}
        if unknown:
            raise ValueError(f"shape {k} ({what}): unknown key {min(unknown)!r}; give at and radius, area, or path and width")
        covered = covers(shape, x, y, across, f"shape {k} ({what})", least=0.75 * across / side)
        for name in LAYERS if what == "ERASE" else (LEGEND[what].layer,):
            layers[name][covered] = 0 if what == "ERASE" else _NAMES.index(what) + 1
    return Map(layers["LAND"], layers["COVER"])


# -- Pictures -------------------------------------------------------------------------------------


def _matched(pixels: F32, names: Sequence[str], furthest: float) -> Bytes:
    """What each pixel's colour stands for, if any is within ``furthest`` of it."""
    height, width = pixels.shape[:2]
    # Each colour once: a painted picture has few.
    packed = np.clip(np.rint(pixels[..., :3] * 255.0), 0, 255).astype(np.uint32)
    codes, inverse = np.unique((packed[..., 0] << 16) | (packed[..., 1] << 8) | packed[..., 2], return_inverse=True)
    colours = np.stack(((codes >> 16) & 255, (codes >> 8) & 255, codes & 255), axis=1) / 255.0
    known = np.array([LEGEND[name].colour for name in names])
    out = np.empty(len(codes), dtype=np.uint8)
    for first in range(0, len(codes), 65536):
        gaps = np.linalg.norm(colours[first:first + 65536, None] - known[None], axis=2)
        best = gaps.argmin(axis=1)
        out[first:first + 65536] = np.where(gaps[np.arange(len(best)), best] <= furthest,
                                            np.array([_NAMES.index(name) + 1 for name in names], dtype=np.uint8)[best], 0)
    found = out[inverse.reshape(height, width)]
    if pixels.shape[2] == 4:
        found[pixels[..., 3] < 0.5] = 0
    return found


def _grid(image: bpy.types.Image) -> F32:
    width, height = image.size[0], image.size[1]
    if not width or not height:
        raise ValueError(f"the picture {image.name!r} has no pixels")
    flat = np.empty(width * height * image.channels, dtype=np.float32)
    image.pixels.foreach_get(flat)
    return flat.reshape(height, width, image.channels)


def _cleaned(layer: Bytes) -> Bytes:
    """Without the odd pixels a brush's edge leaves: each takes what most of its neighbours have."""
    votes = np.stack([np.roll(layer, (dy, dx), axis=(0, 1)) for dy in (-1, 0, 1) for dx in (-1, 0, 1)])
    alone = (votes == layer).sum(axis=0) <= 3
    if not alone.any():
        return layer
    around = np.sort(votes[:, alone], axis=0)
    out = layer.copy()
    out[alone] = around[4]  # the middle one: the commonest, if there is a majority
    return out


def _squared(layer: Bytes) -> Bytes:
    """The middle of a picture that is not square."""
    height, width = layer.shape
    side = min(height, width)
    top, left = (height - side) // 2, (width - side) // 2
    return layer[top:top + side, left:left + side]


def read(source: object, size: float) -> Map:
    """
    A map from what there is of one: a ``Map``; ``draw``'s shapes; the two images ``images`` made (land,
    cover); one picture, as an image or a file's path, with the colours of both layers on it (what is
    not near one of ``LEGEND`` counts as unpainted).

    :param size: Metres a side of the land.
    :raises ValueError: For something else, or a file that cannot be read.
    """
    if isinstance(source, Map):
        return source
    if isinstance(source, bpy.types.Image):
        found = _squared(_matched(_grid(source), _NAMES, 0.22))
        land = found * np.isin(found, [i + 1 for i, name in enumerate(_NAMES) if LEGEND[name].layer == "LAND"])
        return Map(_cleaned(land), _cleaned(found - land))
    if isinstance(source, str | Path):
        path = Path(bpy.path.abspath(str(source)))
        if not path.is_file():
            raise ValueError(f"painted: there is no picture at {path}")
        try:
            image = bpy.data.images.load(str(path))
        except RuntimeError as error:
            raise ValueError(f"painted: {error}") from error
        try:
            return read(image, size)
        finally:
            bpy.data.images.remove(image)
    pictures = [each for each in source if isinstance(each, bpy.types.Image)] if isinstance(source, Sequence) else []
    if len(pictures) == 2:
        pair = [_cleaned(_matched(_grid(image), [name for name in _NAMES if LEGEND[name].layer == layer], 9.0))
                for image, layer in zip(pictures, LAYERS, strict=True)]
        if pair[0].shape != pair[1].shape or pair[0].shape[0] != pair[0].shape[1]:
            raise ValueError("painted: the two pictures of a map must be square and of one size")
        return Map(pair[0], pair[1])
    if isinstance(source, Sequence):
        return draw(cast("Sequence[Mapping[str, Any]]", source), size)
    raise ValueError(f"painted must be shapes, a picture or a map, not {shown(source)}")


def images(drawn: Map | None = None, *, name: str = "Landscape", pixels: int = PIXELS) -> tuple[bpy.types.Image, bpy.types.Image]:
    """A map as two images to paint on, clear where nothing is painted; without ``drawn`` a clean one."""
    if drawn is None:
        drawn = Map(np.zeros((pixels, pixels), np.uint8), np.zeros((pixels, pixels), np.uint8))
    colours = np.array([(1.0, 1.0, 1.0, 0.0), *((*mark.colour, 1.0) for mark in LEGEND.values())], dtype=np.float32)
    made: list[bpy.types.Image] = []
    for layer, label in ((drawn.land, "Map Land"), (drawn.cover, "Map Cover")):
        image = bpy.data.images.new(f"{name} {label}", layer.shape[1], layer.shape[0], alpha=True)
        image.pixels.foreach_set(colours[layer].ravel())  # pyright: ignore[reportArgumentType]
        image.update()
        image.pack()
        made.append(image)
    return made[0], made[1]


def sheet(pair: Sequence[bpy.types.Image], size: float, home: bpy.types.Collection, *, name: str = "Landscape Map"
          ) -> bpy.types.Object:
    """A flat sheet as wide as the land that shows both layers of a map, to paint on from above. Where both are
    painted they show in stripes."""
    half = 0.5 * number(size, "size", low=0.0, above=True)
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata([(-half, -half, 0.0), (half, -half, 0.0), (half, half, 0.0), (-half, half, 0.0)], [], [(0, 1, 2, 3)])
    layer: Any = mesh.uv_layers.new(name="UVMap")
    layer.data.foreach_set("uv", (0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0))
    look = bpy.data.materials.new(name)
    tree = look.node_tree
    assert tree is not None
    nodes = Nodes(tree)
    nodes.tree.nodes.clear()
    land, cover = (nodes.add("ShaderNodeTexImage", image=image, interpolation='Closest').outputs for image in pair)
    across = nodes.add("ShaderNodeSeparateXYZ", {0: nodes.add("ShaderNodeTexCoord").outputs["UV"]}).outputs
    stripes = nodes.math('LESS_THAN', nodes.math('FRACT', nodes.math(
        'MULTIPLY', nodes.math('ADD', across[0], across[1]), 60.0)), 0.4)
    color = nodes.mix(land["Alpha"], (0.84, 0.8, 0.67, 1.0), land["Color"])
    over = nodes.math('MULTIPLY', cover["Alpha"], nodes.math('SUBTRACT', 1.0, nodes.math('MULTIPLY', land["Alpha"], stripes)))
    shine = nodes.add("ShaderNodeEmission", {"Color": nodes.mix(over, color, cover["Color"])})
    _ = nodes.add("ShaderNodeOutputMaterial", {"Surface": shine.outputs[0]})
    mesh.materials.append(look)
    obj = bpy.data.objects.new(name, mesh)
    obj.hide_render = True
    home.objects.link(obj)
    return obj


# -- Lines out of strokes ---------------------------------------------------------------------------


@dataclass
class _Line:
    """A drawn line: its points in pixels (x, y), its width in pixels, and the line it runs into (-1 for
    none) at its last point."""

    points: Floats
    width: float
    into: int = -1


def _thinned(mask: Mask) -> Mask:
    """The middle line of every stroke, one pixel wide (Zhang and Suen's thinning)."""
    grid = np.pad(mask, 1)
    for _ in range(max(mask.shape)):
        gone = False
        for half in (0, 1):
            p = [np.roll(grid, shift, axis=(0, 1)) for shift in
                 ((-1, 0), (-1, -1), (0, -1), (1, -1), (1, 0), (1, 1), (0, 1), (-1, 1))]  # round, from the north
            count = np.sum(p, axis=0)
            turns = np.sum([~p[k] & p[(k + 1) % 8] for k in range(8)], axis=0)
            a, b = (p[0] & p[2] & p[4], p[2] & p[4] & p[6]) if half == 0 else (p[0] & p[2] & p[6], p[0] & p[4] & p[6])
            peel = grid & (count >= 2) & (count <= 6) & (turns == 1) & ~a & ~b
            if peel.any():
                grid &= ~peel
                gone = True
        if not gone:
            break
    return grid[1:-1, 1:-1]


def _pieces(mask: Mask) -> list[Ints]:
    """The cells of each connected patch of a mask, as flat indices, the biggest first."""
    cells = np.flatnonzero(mask)
    if not len(cells):
        return []
    index = np.full(mask.size, -1, dtype=np.int64)
    index[cells] = np.arange(len(cells))
    pairs = _pairs(mask, index)
    label = components(len(cells), pairs)
    order = np.argsort(label, kind="stable")
    cuts = np.flatnonzero(np.diff(label[order])) + 1
    return sorted((cells[part] for part in np.split(order, cuts)), key=len, reverse=True)


def _pairs(mask: Mask, index: Ints) -> Ints:
    """Which of a mask's cells touch, by their ``index``."""
    height, width = mask.shape
    grid = index.reshape(mask.shape)
    out: list[Ints] = []
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        a = grid[:height - dy, max(0, -dx):width - max(0, dx)]
        b = grid[dy:, max(0, dx):width + min(0, dx)]
        both = (a >= 0) & (b >= 0)
        out.append(np.column_stack((a[both], b[both])))
    return np.concatenate(out)


def _lines(mask: Mask, last: Callable[[Floats], int]) -> list[_Line]:
    """
    The strokes of a mask as lines: every connected drawing's longest first, then its branches, each
    running into one before it.

    :param last: Given the pixels (x, y) of a drawing's ends, which one its longest line ends at.
    """
    if not mask.any():
        return []
    height, width = mask.shape
    reach = float(max(height, width))
    pad = np.pad(~mask, 1, constant_values=True)
    inner = np.frombuffer(_agent.tex_distance(pad.astype(np.float32), pad.shape[1], pad.shape[0], max_distance=reach),
                          dtype=np.float32).reshape(pad.shape)[1:-1, 1:-1]
    thin = _thinned(mask)
    # A round dot thins away to nothing or to a point; it is no line.
    made: list[_Line] = []
    for cells in _pieces(thin):
        broad = 2.0 * float(np.median(inner.ravel()[cells]))
        if len(cells) < max(6.0, 1.5 * broad):
            continue
        only = np.zeros(mask.size, dtype=np.bool_)
        only[cells] = True
        index = np.full(mask.size, -1, dtype=np.int64)
        index[cells] = np.arange(len(cells))
        pairs = _pairs(only.reshape(mask.shape), index)
        spots = np.column_stack((cells % width, cells // width)).astype(np.float64)
        lengths = np.linalg.norm(spots[pairs[:, 0]] - spots[pairs[:, 1]], axis=1)
        touching = np.bincount(pairs.ravel(), minlength=len(cells))
        ends = np.flatnonzero(touching == 1)
        if not len(ends):  # a ring: cut it anywhere
            ends = np.array([0])
        start = int(ends[last(spots[ends])])
        used = np.full(len(cells), -1, dtype=np.int64)  # the line each cell is on
        sources = np.array([start])
        while True:
            distance, parent = shortest(len(cells), pairs, lengths, sources)
            distance = np.where(np.isfinite(distance), distance, -1.0)
            far = int(np.argmax(distance))
            if distance[far] < max(6.0, 1.3 * broad):
                break
            way = [far]
            while parent[way[-1]] >= 0:
                a, b = pairs[parent[way[-1]]]
                way.append(int(b if a == way[-1] else a))
            track = np.array(way)
            made.append(_Line(spots[track], max(2.0 * float(np.median(inner.ravel()[cells[track]])), 1.0),
                              int(used[track[-1]])))
            used[track[used[track] < 0]] = len(made) - 1
            sources = np.flatnonzero(used >= 0)
    return made


# -- The land ---------------------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class Sketch:
    """
    The land a map shows, before rain and rivers work on it.

    :ivar hf: Its heights.
    :ivar rivers: Each painted river from its spring down: N x 3 of x, y and width in metres.
    :ivar into: The index of the river each runs into, or -1.
    :ivar lakes: Which painted lake each cell is in, -1 for none.
    :ivar sea: Where the sea is painted; None if nowhere.
    :ivar regions: How much of each place each painted biome holds, by name.
    :ivar places: The painted villages: x, y and how far each reaches.
    :ivar roads: The painted roads: N x 3 of x, y and width.
    """

    hf: Heightfield
    rivers: tuple[Floats, ...]
    into: tuple[int, ...]
    lakes: npt.NDArray[np.int32]
    sea: Mask | None
    regions: dict[str, F32]
    places: tuple[tuple[float, float, float], ...]
    roads: tuple[Floats, ...]


def _evened(noise: F32) -> F32:
    """Noise about 0, its spread 1."""
    return (noise - float(noise.mean())) / max(float(noise.std()), 1e-6)


def _shares(drawn: Map, x: Floats, y: Floats, reach: int) -> dict[str, F32]:
    """How much each shape of land has to say at each cell, what is unpainted among them."""
    shapes = {name: drawn.holds(name) for name in ("PLAINS", "HILLS", "MOUNTAINS", "PLATEAU", "SEA")}
    shapes[_ROLLING] = drawn.land == 0  # rivers and lakes lie in whatever is round them
    out: dict[str, F32] = {}
    for name, mask in shapes.items():
        if mask.any():
            sampled = _bilinear(mask.astype(np.float32), x, y)
            out[name] = mean_about(mean_about(sampled, reach), max(1, reach // 2)).astype(np.float32)
    total = np.maximum(np.sum(list(out.values()), axis=0), 1e-3)
    return {name: (share / total).astype(np.float32) for name, share in out.items()} or {
        _ROLLING: np.ones(x.shape, np.float32)}


def sketch(drawn: Map, *, size: float = 512.0, cells: int = 513, relief: float | None = None, seed: int = 0) -> Sketch:
    """
    The land a map shows: its shapes blended into one another, sea and lakes where they are painted, a
    valley for each river.

    :param size: Metres a side.
    :param cells: Vertices a side.
    :param relief: How high its highest mountains are, metres; by default a fifth of ``size``.
    :param seed: The same map with another seed is another land of the same plan.
    """
    across = number(size, "size", low=20.0, high=20_000.0)
    side = whole(cells, "cells", low=33, high=4097)
    high = _RELIEF * across if relief is None else number(relief, "relief", low=0.0, above=True, high=2.0 * across)
    start = whole(seed, "seed", low=0)
    pixels = drawn.land.shape[0]
    cell = across / (side - 1)

    away, x, y = _looked_at(pixels, side, start)

    def placed(points: Floats) -> Floats:
        """Pixels as metres from the middle, moved as the edges are."""
        at = np.clip((points + 0.5) / pixels * (side - 1), 0.0, side - 1.0)
        moved = points - np.column_stack([_bilinear(a, at[:, 0], at[:, 1]) for a in away])
        return np.clip(((moved + 0.5) / pixels - 0.5) * across, -0.5 * across, 0.5 * across)

    def cells_of(mask: Mask) -> F32:
        return _bilinear(mask.astype(np.float32), x, y).astype(np.float32)

    shares = _shares(drawn, x, y, max(1, round(0.03 * side)))
    none = np.zeros((side, side), dtype=np.float32)
    rolling = _fbm(side, 4, 6, start + 961)
    heights = shares.get(_ROLLING, none) * (0.045 + 0.075 * rolling)
    heights += shares.get("PLAINS", none) * (0.03 + 0.02 * _fbm(side, 5, 5, start + 962))
    if "HILLS" in shares:
        heights += shares["HILLS"] * (0.06 + 0.24 * _fbm(side, 7, 6, start + 963) ** 1.2)
    if "MOUNTAINS" in shares:
        # As high as what is painted has room for: steeply up from its edge, then easing.
        deep = 1.6 * high / cell
        inward = (1.0 - _near(cells_of(drawn.holds("MOUNTAINS")) < 0.5, deep)) * deep * cell / high
        rise = 1.0 - np.exp(-1.9 * inward)
        heights += shares["MOUNTAINS"] * 0.07 + 1.15 * rise * (0.28 + 0.72 * _ridged(side, 5, 7, start + 964))
    if "PLATEAU" in shares:
        edge = mean_about(cells_of(drawn.holds("PLATEAU")), max(1, round(0.008 * side)))
        top = _smoothstep(0.35, 0.65, edge)
        heights += shares["PLATEAU"] * 0.1
        heights = heights * (1.0 - top) + top * (0.36 + 0.035 * _fbm(side, 6, 5, start + 965))
    heights = (heights * high).astype(np.float32)

    sea = cells_of(drawn.holds("SEA")) > 0.5
    lake = cells_of(_filled(drawn.holds("LAKE"), drawn.holds("RIVER"))) > 0.5
    labels = np.full(side * side, -1, dtype=np.int32)
    for k, patch in enumerate(part for part in _pieces(lake & ~sea) if len(part) >= 24):
        labels[patch] = k
    lakes = labels.reshape(side, side)
    if sea.any():
        heights = _shored(heights, sea, across, side, start)
    middle = 0.5 * (side - 1)

    def height_at(points: Floats) -> Floats:
        at = np.clip(points / cell + middle, 0.0, side - 1.0)
        return _bilinear(heights.astype(np.float32), at[:, 0], at[:, 1])

    def first(_ends: Floats) -> int:
        return 0

    def mouth(ends: Floats) -> int:
        """The end of a drawn river it runs out at: into the sea, else over the edge or into a lake, else the
        lowest."""
        spots = placed(ends)
        near = [min(float(np.min(np.abs(np.abs(p) - 0.5 * across))) / across, 1.0) for p in spots]
        at = np.clip(np.rint(spots / cell + middle), 0, side - 1).astype(np.int64)
        reach = max(3, round(0.03 * side))
        rank: list[tuple[int, float]] = []
        for (column, row), gap, z in zip(at.tolist(), near, height_at(spots).tolist(), strict=True):
            about = np.s_[max(0, row - reach):row + reach + 1, max(0, column - reach):column + reach + 1]
            rank.append((0 if sea[about].any() else 1 if gap < 0.03 or (lakes[about] >= 0).any() else 2, z))
        return min(range(len(rank)), key=rank.__getitem__)

    rivers: list[Floats] = []
    into: list[int] = []
    for line in _lines(drawn.holds("RIVER"), mouth):
        course = _reaching(placed(line.points), line.width / pixels * across, sea, lakes, line.into < 0, across, cell)
        rivers.append(course)
        into.append(line.into)
    if rivers:
        heights = _valleys(heights, rivers, into, cell)
    regions = _regions(drawn, cells_of, side, start)
    places: list[tuple[float, float, float]] = []
    for patch in _pieces(drawn.holds("VILLAGE")):
        if len(patch) >= 12:
            spot = placed(np.array([[float((patch % pixels).mean()), float((patch // pixels).mean())]]))[0]
            places.append((float(spot[0]), float(spot[1]), 1.15 * math.sqrt(len(patch) / math.pi) / pixels * across))
    streets = np.array(places).reshape(-1, 3)
    roads: list[Floats] = []
    for line in _lines(drawn.holds("ROAD"), first):
        points = placed(line.points)
        for k, inward in ((0, 1), (-1, -2)):  # a road drawn nearly to the edge goes on over it
            gap = 0.5 * across - np.abs(points[k])
            if float(gap.min()) < 0.03 * across and (k == 0 or line.into < 0):
                axis = int(np.argmin(gap))
                points[k][axis] = math.copysign(0.5 * across, points[k][axis])
                points[inward] = 0.5 * (points[k] + points[inward])
        for k in (0, -1):  # and one that ends at a village goes on into it
            gaps = np.linalg.norm(streets[:, :2] - points[k], axis=1)
            if (k == 0 or line.into < 0) and len(gaps) and gaps.min() < 1.4 * streets[int(gaps.argmin()), 2]:
                middle_of = streets[int(gaps.argmin()), None, :2]
                points = np.concatenate((middle_of, points) if k == 0 else (points, middle_of))
        # Drawn wide enough to see, it is no wider than a road is.
        wide = min(max(0.7 * line.width / pixels * across, 3.0), 9.0)
        roads.append(np.column_stack((points, np.full(len(points), wide))))
    result = Sketch(Heightfield(heights, cell), tuple(rivers), tuple(into), lakes, sea if sea.any() else None, regions,
                    tuple(places), tuple(roads))
    return Sketch(finish(result.hf, result), result.rivers, result.into, lakes, result.sea, regions, result.places,
                  result.roads)


def _looked_at(pixels: int, side: int, seed: int) -> tuple[list[F32], Floats, Floats]:
    """Where on a map each cell looks: a little beside itself, for edges as nature draws them. How far beside, then
    the columns and the rows."""
    away = [(0.007 * pixels * (_evened(_fbm(side, 6, 3, seed + 951 + k)) + 0.5 * _evened(_fbm(side, 24, 4, seed + 953 + k)))
             ).astype(np.float32) for k in (0, 1)]
    along = np.linspace(-0.5, pixels - 0.5, side)
    x, y = (np.clip(at, 0.0, pixels - 1.0).astype(np.float64) for at in (along[None, :] + away[0], along[:, None] + away[1]))
    return away, x, y


@returns(dynamic=True)
def regions(drawn: Map, cells: int, seed: int = 0) -> dict[str, F32]:
    """How much of each place each painted biome holds, by name, as ``sketch`` with that ``seed`` has it."""
    _, x, y = _looked_at(drawn.land.shape[0], cells, seed)
    return _regions(drawn, lambda mask: _bilinear(mask.astype(np.float32), x, y).astype(np.float32), cells, seed)


def _regions(drawn: Map, cells_of: Callable[[Mask], F32], side: int, seed: int) -> dict[str, F32]:
    """How much of each place each painted biome holds, its edge as ragged as a wood's."""
    names = [name for name in drawn.names() if LEGEND[name].layer == "COVER" and name not in ("ROAD", "VILLAGE")]
    if not names:
        return {}
    # Under a road or a village lies what is painted round it.
    known = ~(drawn.holds("ROAD") | drawn.holds("VILLAGE"))
    reach = max(1, round(0.02 * drawn.land.shape[0]))
    out: dict[str, F32] = {}
    ragged = 0.32 * _evened(_fbm(side, 22, 5, seed + 981, roughness=0.6)) / 2.5
    for name in names:
        mask = drawn.holds(name).astype(np.float64)
        filled, hole, about = mask.copy(), ~known, reach
        while hole.any() and about < known.shape[0]:  # farther and farther in, until a village's middle is reached
            near, all_near = mean_about(mask, about), mean_about(known, about)
            seen = hole & (all_near > 0.02)
            filled[seen] = near[seen] / all_near[seen]
            hole &= ~seen
            about *= 2
        soft = mean_about(cells_of(filled > 0.5), max(1, round(0.012 * side)))
        out[name] = _smoothstep(0.36, 0.64, soft + ragged)
    return out


def _shored(heights: F32, sea: Mask, across: float, side: int, seed: int) -> F32:
    """The land coming down to a shore at 0 where the sea is painted, and the sea bed beyond."""
    inland = 1.0 - _near(sea, max(3.0, 0.07 * side))
    out_at_sea = 1.0 - _near(~sea, max(3.0, 0.12 * side)) if not sea.all() else np.ones(sea.shape, np.float32)
    rough = _fbm(side, 9, 5, seed + 971)
    land = heights * (0.04 + 0.96 * _smoothstep(0.0, 1.0, inland)) + np.float32(0.004 * across) * _smoothstep(0.0, 0.15, inland)
    bed = -np.float32(0.05 * across) * out_at_sea * (0.75 + 0.5 * rough) - np.float32(0.0015 * across)
    return np.where(sea, bed, np.maximum(land, np.float32(0.0006 * across))).astype(np.float32)


def _filled(lake: Mask, river: Mask) -> Mask:
    """The lakes with the rivers drawn across them: a river's pixels with lake on both sides."""
    if not (lake.any() and river.any()):
        return lake
    reach = 0.04 * lake.shape[0]
    grown = _near(lake, reach) > 0.0
    return lake | (river & (_near(~grown, reach) <= 0.0))


def _reaching(points: Floats, width: float, sea: Mask, lakes: npt.NDArray[np.int32], free: bool, across: float, cell: float
              ) -> Floats:
    """A river's course, its mouth drawn on into the water it nearly reaches or over the edge of the map,
    and its spring back into a lake it nearly touches."""
    side = sea.shape[0]
    middle = 0.5 * (side - 1)
    reach = max(3.0 * width, 0.03 * across)
    out = [points]
    for k in (0, -1) if free else (0,):
        end = points[k]
        targets: list[tuple[float, Floats]] = []
        for water in ((sea, lakes >= 0) if k == -1 else (lakes >= 0,)):
            rows, columns = np.nonzero(water)
            if not len(rows):
                continue
            spots = (np.column_stack((columns, rows)) - middle) * cell
            gaps = np.linalg.norm(spots - end, axis=1)
            best = int(np.argmin(gaps))
            if gaps[best] < reach:
                on = spots[best] - end
                # On past the shore, so its water meets that beyond.
                on = on + (on / max(float(np.linalg.norm(on)), 1e-9) if gaps[best] > cell else
                           (end - points[-2 if k == -1 else 1]) / max(float(np.linalg.norm(end - points[-2 if k == -1 else 1])), 1e-9)
                           ) * max(1.5 * width, 6.0 * cell)
                targets.append((float(gaps[best]), end + on))
        gap = 0.5 * across - np.abs(end)
        if k == -1 and float(gap.min()) < reach:
            axis = int(np.argmin(gap))
            edge = end.copy()
            edge[axis] = math.copysign(0.5 * across, end[axis])
            targets.append((float(gap.min()), edge))
        if targets:
            goal = min(targets, key=lambda target: target[0])[1]
            out = [*out, goal[None]] if k == -1 else [goal[None], *out]
    course = np.clip(np.concatenate(out), -0.5 * across, 0.5 * across)
    return np.column_stack((course, np.full(len(course), width)))


def _valleys(heights: F32, rivers: Sequence[Floats], into: Sequence[int], cell: float) -> F32:
    """The land lowered to each river, which only ever runs down."""
    side = heights.shape[0]
    middle = 0.5 * (side - 1)
    floor = np.full(heights.shape, np.inf, dtype=np.float32)
    ends: list[tuple[Floats, Floats]] = []
    for course, parent in zip(rivers, into, strict=True):
        steps = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(course[:, :2], axis=0), axis=1))))
        at = np.arange(0.0, float(steps[-1]) + 0.5 * cell, 0.5 * cell)
        points = np.column_stack([np.interp(at, steps, course[:, k]) for k in (0, 1)]) / cell + middle
        points = np.clip(points, 0.0, side - 1.0)
        level = np.minimum.accumulate(_bilinear(heights, points[:, 0], points[:, 1]))
        if parent >= 0:  # no lower than where it ends
            other, below = ends[parent]
            level = np.maximum(level, below[int(np.argmin(np.linalg.norm(other - points[-1], axis=1)))])
        ends.append((points, level))
        cells = np.rint(points).astype(np.int64)
        np.minimum.at(floor, (cells[:, 1], cells[:, 0]), level.astype(np.float32))
    on = np.isfinite(floor)
    reach = max(4, round(0.055 * side))
    near = _near(on, float(reach))
    held = np.where(on, floor, 0.0).astype(np.float64)
    weight = on.astype(np.float64)
    for _ in range(2):
        held, weight = mean_about(held, reach // 2 + 1), mean_about(weight, reach // 2 + 1)
    level = np.where(weight > 1e-9, held / np.maximum(weight, 1e-9), heights)
    share = _smoothstep(0.0, 1.0, near)
    return np.where(near > 0.0, heights + (np.minimum(level, heights) - heights) * share, heights).astype(np.float32)


def finish(hf: Heightfield, plan: Sketch) -> Heightfield:
    """Put back what rain has blurred: sea and land each on their own side of the shore, and level shores
    round the lakes."""
    heights = hf.data.copy()
    cell = hf.cell_size
    if plan.sea is not None:
        heights = np.where(plan.sea, np.minimum(heights, -0.1 * cell), np.maximum(heights, 0.04 * cell)).astype(np.float32)
    for k in range(int(plan.lakes.max()) + 1):
        own = plan.lakes == k
        rows, columns = np.nonzero(own)
        spread = max(6, round(0.35 * math.sqrt(len(rows))))
        block = np.s_[max(0, int(rows.min()) - spread):int(rows.max()) + spread + 1,
                      max(0, int(columns.min()) - spread):int(columns.max()) + spread + 1]
        inside = own[block]
        near = _near(inside, float(spread))
        ring = (near > 1.0 - 2.5 / spread) & ~inside & (plan.lakes[block] < 0)
        if plan.sea is not None:
            ring &= ~plan.sea[block]
        if not ring.any():
            continue
        ground = heights[block]
        level = float(np.percentile(ground[ring], 25.0))
        if plan.sea is not None:
            level = max(level, 0.3 * cell)
        eased = level + (ground - level) * _smoothstep(0.0, 1.0, 1.0 - near)
        moved = np.where(inside, level, np.maximum(eased, level + 0.05 * cell))
        other = (plan.lakes[block] >= 0) & ~inside
        if plan.sea is not None:
            other |= plan.sea[block]
        heights[block] = np.where((near > 0.0) & ~other, moved, ground)
    return Heightfield(heights.astype(np.float32), cell)
