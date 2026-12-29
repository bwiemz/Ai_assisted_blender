# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
A sky to paint on. It is the scene's world, not a dome: nothing to frame, hide or light round, and it lights the
scene in a render as it looks.

Its picture is laid out by direction. The lower half of the image is the half of the sky toward +Y (what the front
view looks at), the upper half the other one; across is round the horizon, up is from ``_LOWEST`` degrees below it
to straight above. So a texel is about as large as a pixel of a picture through a 35 mm lens.
"""

from __future__ import annotations

__all__ = ("FAR", "SKY", "behind", "colour_runs", "directions", "painted_sky", "sky", "sky_at", "sky_towards")

import math
from collections.abc import Sequence
from typing import Any, cast

import bpy
import numpy as np
import numpy.typing as npt

from .._numbers import number, shown, whole
from ._eyes import place_at
from ._picture import Picture, texels
from ._pixels import write_part
from ._work import Work, check_colour

Floats = npt.NDArray[np.float64]

#: What a step calls it: ``"on": "SKY"``.
SKY = "SKY"
#: How far off it is taken to be, in metres.
FAR = 1000.0
_NODE = "Painted Sky"
_LOWEST = 15.0
_TALL = math.radians(_LOWEST + 90.0)


def painted_sky() -> bpy.types.Image | None:
    """The picture of the scene's sky, if it has one from here."""
    scene = bpy.context.scene
    world = None if scene is None else scene.world
    tree = None if world is None else world.node_tree
    node: Any = None if tree is None else tree.nodes.get(_NODE)
    return None if node is None or node.type != 'TEX_IMAGE' else node.image


def _spots(ways: Floats, size: int) -> Floats:
    """Where in the image (0 to 1) directions are."""
    away = ways[:, 1] < 0.0
    side = np.where(away, -1.0, 1.0)
    u = np.arctan2(ways[:, 0] * side, np.abs(ways[:, 1])) / math.pi + 0.5
    up = (np.arcsin(np.clip(ways[:, 2], -1.0, 1.0)) + math.radians(_LOWEST)) / _TALL
    half = size // 2
    v = (np.clip(up, 0.0, 1.0) * (half - 1) + 0.5) / size + 0.5 * away
    return np.column_stack([np.clip(u, 0.5 / size, 1.0 - 0.5 / size), v])


def directions(columns: npt.NDArray[Any], rows: npt.NDArray[Any], size: int) -> Floats:
    """The ways the texels of some columns and rows lie, row after row, as unit vectors."""
    half = size // 2
    away = rows >= half
    round_ = ((columns + 0.5) / size - 0.5) * math.pi
    up = (rows - half * away) / (half - 1) * _TALL - math.radians(_LOWEST)
    side = np.where(away, -1.0, 1.0) * np.cos(up)
    out = np.empty((len(rows), len(columns), 3))
    np.multiply.outer(side, np.sin(round_), out=out[..., 0])
    np.multiply.outer(side, np.cos(round_), out=out[..., 1])
    out[..., 2] = np.sin(up)[:, None]
    return out.reshape(-1, 3)


def behind(top: Picture, view: Any, covered: npt.NDArray[np.bool_]) -> None:
    """Put the sky into a picture, where nothing covers it."""
    source = painted_sky()
    if source is None or not view.perspective or covered.all():
        return
    rows, columns = np.nonzero(~covered)
    ways = place_at(view, np.column_stack([columns, rows]).astype(np.float64) + 0.5, 1.0) - view.eye
    ways /= np.linalg.norm(ways, axis=1)[:, None]
    found = texels(source, _spots(ways, int(source.size[0])))
    if found is not None:
        top[rows, columns, :3] = found


def sky_at(ways: Floats) -> Floats | None:
    """The painted sky's colours each way (unit vectors), as displayed; None without one."""
    source = painted_sky()
    return None if source is None else texels(source, _spots(ways, int(source.size[0])))


def sky_towards(ways: Floats) -> Floats | None:
    """The sky's colour just over the horizon each way (unit vectors), as displayed; None without a painted sky."""
    source = painted_sky()
    if source is None:
        return None
    count = 72
    round_ = np.arange(count) / count * 2.0 * math.pi
    lines: list[Floats] = []
    for up in np.radians((1.0, 2.5, 4.5)):
        found = texels(source, _spots(np.column_stack([np.sin(round_) * math.cos(up), np.cos(round_) * math.cos(up), np.full(count, math.sin(up))]),
                                      int(source.size[0])))
        if found is None:
            return None
        lines.append(found)
    ring = np.mean(lines, axis=0)
    ring = np.mean([np.roll(ring, k, axis=0) for k in range(-4, 5)], axis=0)  # clouds that touch it leave no streaks
    at = np.arctan2(ways[:, 0], ways[:, 1]) % (2.0 * math.pi)
    closed = np.concatenate([ring, ring[:1]])
    return np.column_stack([np.interp(at, np.append(round_, 2.0 * math.pi), closed[:, k]) for k in range(3)])


def colour_runs(colours: object, *, least: int = 2) -> tuple[Floats, Floats]:
    """Colours that run into each other: how far along each is, 0 to 1, and what it is."""
    if isinstance(colours, str) or not isinstance(colours, (Sequence, np.ndarray)) or len(colours) < least:
        raise TypeError(f"colours must be {'two' if least == 2 else 'one'} or more colours, or [share, colour] pairs, not {shown(colours)}")
    pairs = [entry for entry in colours if isinstance(entry, (list, tuple)) and len(entry) == 2]
    if pairs and len(pairs) != len(colours):
        raise ValueError("colours: give [share, colour] for each, or for none")
    shares = np.array([number(entry[0], "colours", low=0.0, high=1.0) for entry in pairs]) if pairs else np.linspace(0.0, 1.0, len(colours))
    if (np.diff(shares) < 0.0).any():
        raise ValueError("colours: the shares must go up")
    return shares, np.array([check_colour(entry[1] if pairs else entry, "colours") for entry in cast("Sequence[Any]", colours)])


def _nodes(tree: Any, image: bpy.types.Image, strength: float) -> None:
    """The world's shader: which way a ray goes, as a place in the image."""
    tree.nodes.clear()
    size = int(image.size[0])

    def node(kind: str, x: float, y: float, operation: str | None = None, **inputs: float) -> Any:
        made = tree.nodes.new(kind)
        made.location = (x, y)
        if operation is not None:
            made.operation = operation
        for key, value in inputs.items():
            made.inputs[int(key[1:])].default_value = value
        return made

    def link(source: Any, target: Any, socket: int = 0) -> None:
        _ = tree.links.new(source, target.inputs[socket])

    way = node("ShaderNodeSeparateXYZ", -1300, 0)
    link(node("ShaderNodeTexCoord", -1500, 0).outputs["Generated"], way)
    away = node("ShaderNodeMath", -1100, 200, 'LESS_THAN', _1=0.0)
    link(way.outputs[1], away)
    side = node("ShaderNodeMath", -900, 200, 'MULTIPLY_ADD', _1=-2.0, _2=1.0)
    link(away.outputs[0], side)
    across = node("ShaderNodeMath", -700, 200, 'MULTIPLY')
    link(way.outputs[0], across)
    link(side.outputs[0], across, 1)
    deep = node("ShaderNodeMath", -700, 0, 'ABSOLUTE')
    link(way.outputs[1], deep)
    turn = node("ShaderNodeMath", -500, 200, 'ARCTAN2')
    link(across.outputs[0], turn)
    link(deep.outputs[0], turn, 1)
    u = node("ShaderNodeMath", -300, 200, 'MULTIPLY_ADD', _1=1.0 / math.pi, _2=0.5)
    link(turn.outputs[0], u)
    height = node("ShaderNodeMath", -900, -200, 'ARCSINE')
    link(way.outputs[2], height)
    up = node("ShaderNodeMath", -700, -200, 'MULTIPLY_ADD', _1=1.0 / _TALL, _2=math.radians(_LOWEST) / _TALL)
    up.use_clamp = True
    link(height.outputs[0], up)
    low = node("ShaderNodeMath", -500, -200, 'MULTIPLY_ADD', _1=(size // 2 - 1) / size, _2=0.5 / size)
    link(up.outputs[0], low)
    v = node("ShaderNodeMath", -300, -200, 'MULTIPLY_ADD', _1=0.5)
    link(away.outputs[0], v)
    link(low.outputs[0], v, 2)
    spot = node("ShaderNodeCombineXYZ", -100, 0)
    link(u.outputs[0], spot)
    link(v.outputs[0], spot, 1)
    picture = node("ShaderNodeTexImage", 100, 0)
    picture.name = picture.label = _NODE
    picture.image, picture.extension = image, 'EXTEND'
    link(spot.outputs[0], picture)
    light = node("ShaderNodeBackground", 400, 0)
    light.inputs["Strength"].default_value = strength
    link(picture.outputs["Color"], light)
    link(light.outputs[0], node("ShaderNodeOutputWorld", 600, 0))


def _rings(sunward: object) -> Floats:
    """What a sky is towards the sun: red, green, blue and how much of that there is, for every quarter of a degree away from it."""
    if isinstance(sunward, str) or not isinstance(sunward, (list, tuple)) or len(cast("Sequence[Any]", sunward)) < 2:
        raise TypeError(f"sunward must be [degrees from the sun, colour, how much of it] for two or more rings, not {shown(sunward)}")
    rings: list[tuple[float, ...]] = []
    for ring in cast("Sequence[Any]", sunward):
        if not isinstance(ring, (list, tuple)) or len(cast("Sequence[Any]", ring)) != 3:
            raise TypeError(f"sunward must be [degrees from the sun, colour, how much of it] for each ring, not {shown(ring)}")
        away, colour, much = cast("Sequence[Any]", ring)
        rings.append((number(away, "sunward", low=0.0, high=180.0), *check_colour(colour, "sunward"), number(much, "sunward", low=0.0, high=1.0)))
    told = np.array(rings)
    at, values, gaps = told[:, 0], told[:, 1:], np.diff(told[:, 0])
    if (gaps <= 0.0).any():
        raise ValueError("sunward: the degrees must go up from ring to ring")
    # In straight lines from ring to ring each would show as an edge: a curve through them that never overshoots.
    climbs = np.diff(values, axis=0) / gaps[:, None]
    before, after = climbs[:-1], climbs[1:]
    slopes = np.zeros_like(values)
    slopes[1:-1] = np.where(before * after > 0.0, 2.0 * before * after / np.where(before * after > 0.0, before + after, 1.0), 0.0)
    off = np.clip(np.arange(721) * 0.25, at[0], at[-1])
    k = np.clip(np.searchsorted(at, off, side="right") - 1, 0, len(gaps) - 1)
    t, gap = ((off - at[k]) / gaps[k])[:, None], gaps[k][:, None]
    return ((2.0 * t**3 - 3.0 * t**2 + 1.0) * values[k] + (t**3 - 2.0 * t**2 + t) * gap * slopes[k]
            + (3.0 * t**2 - 2.0 * t**3) * values[k + 1] + (t**3 - t**2) * gap * slopes[k + 1])


def sky(work: Work, *, colours: object, sunward: object = None, strength: float = 1.0, texture: int = 4096) -> dict[str, Any]:
    """A sky, its colours given from the horizon up, and others round the sun; clouds are then painted on it."""
    shares, tones = colour_runs(colours, least=1)
    rings = None if sunward is None else _rings(sunward)
    sun = np.zeros(3)
    if rings is not None:
        from ._lit import light_of

        sun = np.array(light_of(bpy.context.scene).toward, dtype=np.float64)
        sun /= np.linalg.norm(sun)
    size = whole(texture, "texture", low=512, high=8192) // 2 * 2
    power = number(strength, "strength", low=0.0, high=100.0)
    scene = bpy.context.scene
    assert scene is not None
    image = bpy.data.images.new("Sky_paint", size, size, alpha=False)
    work.journal.made.append(image)
    half = size // 2
    heights = np.degrees(np.arange(half) / (half - 1) * _TALL) - _LOWEST
    share = np.clip(heights / 90.0, 0.0, 1.0)
    line = np.column_stack([np.interp(share, shares, tones[:, k]) for k in range(3)] + [np.ones(half)])
    # A run of few levels over many rows shows as bands: a texel of noise hides them.
    noise = np.random.default_rng(0)
    for start in range(0, size, 256):
        rows = line[np.arange(start, min(start + 256, size)) % half][:, None]
        band = np.repeat(rows * 255.0, size, axis=1)
        if rings is not None:
            off = 4.0 * np.degrees(np.arccos(np.clip(directions(np.arange(size), np.arange(start, start + len(rows)), size) @ sun, -1.0, 1.0)))
            much = np.interp(off, np.arange(len(rings)), rings[:, 3]).reshape(len(rows), size)
            if much.any():
                for k in range(3):
                    tone = np.interp(off, np.arange(len(rings)), rings[:, k]).reshape(len(rows), size)
                    band[..., k] += much * (255.0 * tone - band[..., k])
        band[..., :3] += noise.random((len(rows), size, 1)) - 0.5
        write_part(image, 0, start, np.round(np.clip(band, 0.0, 255.0)).astype(np.uint8))
    world = bpy.data.worlds.new("Painted Sky")
    work.journal.made.append(world)
    tree = world.node_tree
    if tree is None:
        world.use_nodes = True
        tree = world.node_tree
    _nodes(tree, image, power)
    before = scene.world
    work.journal.ways.append(lambda: setattr(scene, "world", before))
    scene.world = world
    if not work.view.perspective:
        work.note("the sky shows in views with perspective: look with stand and toward, or through the camera")
    return {"name": SKY, "into": image.name}
