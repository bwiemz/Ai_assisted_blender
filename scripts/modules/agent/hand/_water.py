# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
The step of ``agent.hand.do`` that lets water into the hollows of a ground: a lake, a river in its bed, the sea.

It fills what lies lower than it from one place on, and is painted for the depth it stands over: clear at the shore, deep
colour further out, foam where it meets the land and what stands in it, light that dances on the shallows.
``look``'s mode LIT shows what lies under it (``into``), lets it mirror what is behind it (``mirrored``), and break in foam round
what stands in it (``washed``).
"""

from __future__ import annotations

__all__ = ("BANK", "FALLING", "MIST", "WATER", "as_lines", "cut_at", "flooded", "foam_on", "in_world", "into", "mirrored", "on_level", "poured", "under_water", "washed", "water")

import math
from collections.abc import Sequence
from typing import Any, cast

import bpy
import numpy as np
import numpy.typing as npt

from .._eye import Sight, View
from .._nearest import Surface
from .._numbers import number, shown, whole
from .._surface import world_matrix
from ._eyes import place_at, visible
from ._moving import now, seconds
from ._paint import new_image, new_material, noise_at, with_image
from ._picture import Picture, encoded, paints_of, seen_values
from ._pixels import write_part
from ._sky import sky_at, sky_towards
from ._work import (
    GROWN,
    LAID_OUT,
    SHEER,
    Work,
    check_colour,
    linear,
    path_arg,
    point_arg,
    resampled,
    smoothed,
)

Floats = npt.NDArray[np.float64]
Bools = npt.NDArray[np.bool_]

#: The property of an object that is water.
WATER = "agent_hand_water"
#: The object's property with the mist that stands about it: of each puff the place (its own space), the size in metres, and how thick it is.
MIST = "agent_hand_mist"
#: The property of a bank laid along a water's shore: water does not break on it, as it does not on the ground.
BANK = "agent_hand_bank"
#: What falls: it shines white of itself, but in the colour of the scene's light.
FALLING = "agent_hand_falling"
#: The property of water with how wide its shore is, in metres.
_EDGE = "agent_hand_shore"
#: The property of water with how much of what it mirrors is seen: 1 as in nature, up to 3 as a painter has it.
_MIRROR = "agent_hand_mirror"
#: The property of water one sees into: at how many metres of water a third is left of what lies under it. Where its picture is foam
#: that hides all, the picture's fourth channel says.
_CLEAR = "agent_hand_clear"
#: The property of water with how much of the glow over the horizon lies on it, 0 to 1.
_SHEEN = "agent_hand_sheen"
#: The property of water with how much it is ruffled, 0 (glass) to 1.
_RIPPLES = "agent_hand_ripples"
#: The property of water that flows: places along its way (its own space), from where it comes to where it goes.
_FLOW = "agent_hand_flow"
#: The property of water that runs white in places: of each the place (its own space, on the level) and how many metres it reaches.
_RAPIDS = "agent_hand_rapids"
_WAKE = 22.0  # of the width of its shore: how far foam drifts from what it breaks on, at least
_TRAILS = 3.2  # of the width of a stone: how far foam drifts from that
_COLLAR = 0.05  # of the width of a stone: how wide the foam round it is
_SHALLOW = 0.62  # how much less is mirrored where one sees all of the bed
_GLOWS = 3.0  # how much brighter than the sky over the horizon its glow on water is: any darker, and an evening's gold is mud
_TURNS = (0.12, 0.3)  # between which slants (the sine of the angle) water turns from the gold of the low sky to the cool of the high one
_TORN = 0.2  # how soft the border of a dash is on that way: one half gold over blue green is mud, so each dash is the one or the other
_FRAYED = (1.6, 1.2, 1.0)  # how much dashes across the view, small waves and patches of wind have to say in which of the two a place is
_RUFFLED = 0.9  # how much less of the glow lies where the wind goes
_STREAKED = (0.36, 0.64)  # of the noise that parts a river's smooth streaks from its rough ones, from where to where the one goes over into the other
_ALONG = 0.45  # how much of what a wind does to its glow the streaks of a river do: hard ones that cross the dashes make a plaid of it
_DASHED, _BENT = 2.6, 1.2  # how many times as long as a small wave the dashes of gold are, and how much they are bent: long and straight ones are stripes
_FULLER = 0.8  # how much more of a hue what is mirrored has than the thing itself
_LANE = (0.13, 0.25, 1.0)  # the lane of that glow under a low sun: how wide in radians, how much wider under a steep look, how strong
_COOLED = 0.6  # of the hue of the sky high up, what is mirrored has where one looks into the water steeply
_SMEARED = (0.022, 0.006)  # of the longer side: how far what is mirrored from far off is drawn out, down and across
_KEEPS = 0.8  # of that, how much less a thing has that stands over the water
_APART = 0.12  # and from how far off, as a share of the way from the eye by that and on: a third is still sharp there
_FINGERS = 0.007  # of the longer side: how far its borders reach into one another, in dashes that lie across the view
_GREY = np.array((0.2126, 0.7152, 0.0722))
_SECTOR, _WHOLE = 36.0, 0.36  # degrees: in a film the waves lie one way over as much of the way round; and how much of a half of that has only these
_LEVELS = (0.5, 0.0, 0.5, 0.5, 0.0, 0.5)  # round what each of the patterns on water goes
_RUNS = 2.0  # metres a second: how fast a river carries what lies on it, in a film
_CELLS = 360  # along the longer side of what is searched for hollows
_FACES = 72


def water(work: Work, *, at: object, rise: float = 0.0, colour: object = "#7fe0d4", deep: object = "#1c78b4", foam: object = "#ffffff",
          clear: float | None = None, shore: float | None = None, on: str | None = None, name: str = "Water", texture: int | None = None,
          mirror: float = 1.0, sheen: float = 0.0, ripples: float = 1.0, surf: float = 0.3, flow: object = None, rapids: object = None, seed: int = 0) -> dict[str, Any]:
    """Fill the hollow of a ground with water, as high as the ground is at a pixel."""
    return poured(work, at=at, rise=rise, colour=colour, deep=deep, foam=foam, clear=clear, shore=shore, on=on, name=name, texture=texture,
                  mirror=mirror, sheen=sheen, ripples=ripples, surf=surf, flow=flow, rapids=rapids, seed=seed)


def poured(work: Work, *, at: object, rise: float, colour: object, deep: object, foam: object, clear: float | None, shore: float | None, on: str | None, name: str,
           texture: int | None, mirror: float, sheen: float, ripples: float, surf: float, flow: object, rapids: object, seed: int, along: Floats | None = None) -> dict[str, Any]:
    """What ``water`` does. ``along``: the way of a river, places in the world as high as its water, instead of ``at``, ``rise`` and ``flow``."""
    if along is None:
        point = point_arg(at, "at")
        ground = work.target(point[None], on)
        places, _normals = work.places(point[None], ground)
    else:
        ground, places = work.named(on), along
    if not np.isfinite(places).all():
        raise ValueError(f"at: {ground.name!r} does not show there; give a pixel of its shore")
    if not isinstance(cast(object, name), str) or not name:
        raise TypeError(f"name must be a name, not {shown(name)}")
    level = float(places[0, 2]) + number(rise, "rise", low=-1e4, high=1e4)
    chance = whole(seed, "seed", low=0, high=10**6)
    thrown, lapped = number(mirror, "mirror", low=0.0, high=3.0), number(surf, "surf", low=0.0, high=1.0)
    glowing, ruffled = number(sheen, "sheen", low=0.0, high=1.0), number(ripples, "ripples", low=0.0, high=1.0)
    land = in_world(ground)
    low, high = land.positions[:, :2].min(axis=0), land.positions[:, :2].max(axis=0)
    # Twice: over all of the ground, then closer over what is wet of it.
    wet, bed = flooded(land, low, high, level, places[0, :2])
    for round_ in range(2):
        rows, columns = np.nonzero(wet)
        if not len(rows) and round_ == 0:
            raise ValueError(f"at: nothing of {ground.name!r} lies lower than water as high as that pixel; give a pixel of the shore, "
                             "'rise' in metres, or 'on', the ground's name")
        step = (high - low) / (wet.shape[1], wet.shape[0])
        first, last = low + step * (columns.min() - 1.5, rows.min() - 1.5), low + step * (columns.max() + 2.5, rows.max() + 2.5)
        first, last = np.maximum(first, land.positions[:, :2].min(axis=0)), np.minimum(last, land.positions[:, :2].max(axis=0))
        finer = flooded(land, first, last, level, places[0, :2])
        if not finer[0].any():
            break
        (wet, bed), low, high = finer, first, last
    span = high - low
    deepest = float(bed[wet].max())
    if along is None and deepest < 0.008 * float(span.max()):
        work.note(f"the water is only {deepest:.2g} m deep: 'at' takes a pixel of the hollow's shore, not of its bottom")
    far = float(np.linalg.norm(places[0] - work.view.eye)) if work.view.perspective else work.held.focus_depth
    pixel = work.view.pixel_size(max(far, 1e-3))
    edge = min(14.0 * pixel, 0.05 * float(span.max())) if shore is None else number(shore, "shore", low=0.0, high=1e4)
    size = 2048 if texture is None else whole(texture, "texture", low=64, high=8192)
    obj = _sheet(work, name, low, high, level, wet)
    way: Floats | None = along
    if flow is not None:
        line, _away = resampled(smoothed(path_arg(flow, "flow", 2)[:, :2]), 12.0)
        course = on_level(work.view, line, level)
        way = course[np.isfinite(course).all(axis=1)]
        if len(way) < 2:
            raise ValueError("flow: that line does not lie on the water; draw it along the river as the view shows it, from where it comes")
    white_: Floats | None = None
    if rapids is not None:
        if way is None:
            raise ValueError("rapids: only water with a 'flow' runs white")
        rings = np.array([[number(value, "rapids", low=-1e5, high=1e5) for value in cast("Sequence[object]", entry)] for entry in cast("Sequence[object]", rapids)], dtype=np.float64)
        if rings.ndim != 2 or rings.shape[1] != 3 or (rings[:, 2] <= 0.0).any():
            raise ValueError("rapids: give places as [[x, y, how many pixels round it], ...]")
        middles = on_level(work.view, rings[:, :2], level)
        cell = np.floor((np.nan_to_num(middles[:, :2], nan=np.inf) - low) / span * wet.shape[::-1])
        within = ((cell >= 0) & (cell < wet.shape[::-1])).all(axis=1)
        column, row = np.where(within[:, None], cell, 0).astype(np.int64).T
        if len(dry := np.flatnonzero(~within | ~wet[row, column])):
            raise ValueError(f"rapids: [{rings[dry[0], 0]:g}, {rings[dry[0], 1]:g}] does not lie on the water")
        reach = rings[:, 2] * np.array([work.view.pixel_size(max(float(d), 1e-3)) for d in work.view.project(middles)[1]])
        white_ = np.column_stack([middles, reach])
    # As deep as one sees into it, or half as deep as it mostly is.
    clearly = max(0.55 * float(np.quantile(bed[wet], 0.7)), 1e-3) if clear is None else number(clear, "clear", low=1e-3, high=1e4)
    obj[_EDGE], obj[_MIRROR], obj[_CLEAR], obj[_SHEEN], obj[_RIPPLES] = max(edge, 1e-6), thrown, clearly, glowing, ruffled
    if way is not None:
        obj[_FLOW] = (way - np.array(obj.location[:])).astype(np.float64).ravel().tolist()
    if white_ is not None:
        obj[_RAPIDS] = (white_ - (*obj.location[:], 0.0)).ravel().tolist()
    texels, white = _painted(_others(obj, ground, low, high, level)[0], low, high, level, wet, bed, size, chance, max(edge, 1e-6), clearly, lapped,
                             (linear(check_colour(colour, "colour")), linear(check_colour(deep, "deep")), linear(check_colour(foam, "foam"))))
    image = new_image(work, obj, size, encoded(texels[0, 0]), alpha=True)
    out = np.empty((size, size, 4), dtype=np.uint8)
    out[..., :3], out[..., 3] = np.round(255.0 * encoded(texels)), np.round(255.0 * white)
    write_part(image, 0, 0, out)
    material = new_material(work, name, encoded(texels.reshape(-1, 3).mean(axis=0)))
    cast(bpy.types.Mesh, obj.data).materials.append(material)
    with_image(work, obj, 0, image, "UVMap")
    shader = next(node for node in cast(Any, material.node_tree).nodes if node.type == 'BSDF_PRINCIPLED')
    shader.inputs["Roughness"].default_value = 0.08
    return {"made": obj.name, "level": round(level, 3), "metres": [round(float(v), 2) for v in span], "deepest": round(deepest, 3)}


def on_level(view: Any, pixels: Floats, level: float) -> Floats:
    """The places so high that show at pixels, NaN where the view does not look down on any."""
    near, far = place_at(view, pixels, 1.0), place_at(view, pixels, 2.0)
    fall = far[:, 2] - near[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        steps = np.where(np.abs(fall) > 1e-9, (level - near[:, 2]) / fall, np.nan)
    steps[steps < (-1.0 if view.perspective else -1e9)] = np.nan
    return near + steps[:, None] * (far - near)


def in_world(obj: bpy.types.Object) -> Surface:
    evaluated = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    mesh = evaluated.to_mesh()
    assert mesh is not None
    try:
        own = Surface.of(mesh)
        matrix = world_matrix(obj)
        return Surface(own.positions @ matrix[:3, :3].T + matrix[:3, 3], own.triangles)
    finally:
        evaluated.to_mesh_clear()


def _middles(low: Floats, high: Floats, wide: int, tall: int) -> Floats:
    x, y = low[0] + (np.arange(wide) + 0.5) / wide * (high[0] - low[0]), low[1] + (np.arange(tall) + 0.5) / tall * (high[1] - low[1])
    return np.stack(np.meshgrid(x, y), axis=-1)


def flooded(land: Surface, low: Floats, high: Floats, level: float, start: Floats) -> tuple[Bools, Floats]:
    """Which cells of a box are under water that spreads from a place, and how deep it is in each."""
    span = high - low
    each = float(span.max()) / _CELLS
    wide, tall = max(8, round(span[0] / each)), max(8, round(span[1] / each))
    spots = _middles(low, high, wide, tall).reshape(-1, 2)
    top = float(land.positions[:, 2].max()) + 1.0
    origins = np.column_stack([spots, np.full(len(spots), top)])
    _hit, away = land.cast(origins, np.broadcast_to((0.0, 0.0, -1.0), origins.shape))
    depth = np.where(np.isfinite(away), level - (top - away), -1.0).reshape(tall, wide)  # beside the ground there is no water
    lower = depth > 0.0
    if not lower.any():
        return lower, depth
    # The nearest pool, and rather a large one than a puddle on the way to it.
    rows, columns = np.nonzero(lower)
    at = (start - low) / span * (wide, tall) - 0.5
    label = _pools(lower)
    names, where = np.unique(label[rows, columns], return_inverse=True)
    near = np.full(len(names), np.inf)
    np.minimum.at(near, where, np.hypot(columns - at[0], rows - at[1]))
    return label == names[int(np.argmin((near + 2.0) / np.sqrt(np.bincount(where))))], depth


def _pools(lower: Bools) -> npt.NDArray[np.int64]:
    from .._links import components

    count = lower.size
    index = np.arange(count).reshape(lower.shape)
    across, down = lower[:, 1:] & lower[:, :-1], lower[1:] & lower[:-1]
    pairs = np.concatenate([np.column_stack([index[:, :-1][across], index[:, 1:][across]]), np.column_stack([index[:-1][down], index[1:][down]])])
    label = np.asarray(components(count, pairs), dtype=np.int64).reshape(lower.shape)
    return np.where(lower, label, -1)


def _sheet(work: Work, name: str, low: Floats, high: Floats, level: float, wet: Bools) -> bpy.types.Object:
    """The water's surface, as far as it reaches and a little under its shore."""
    tall, wide = wet.shape
    every = max(1, max(tall, wide) // _FACES)
    rows, columns = math.ceil(tall / every), math.ceil(wide / every)
    padded = np.zeros((rows * every, columns * every), dtype=np.bool_)
    padded[:tall, :wide] = wet
    used = padded.reshape(rows, every, columns, every).any(axis=(1, 3))
    grown = np.pad(used, 1)
    used = grown[1:-1, 1:-1] | grown[:-2, 1:-1] | grown[2:, 1:-1] | grown[1:-1, :-2] | grown[1:-1, 2:] | grown[:-2, :-2] | grown[2:, 2:] | grown[:-2, 2:] | grown[2:, :-2]
    share_x, share_y = np.minimum(np.arange(columns + 1) * every / wide, 1.0), np.minimum(np.arange(rows + 1) * every / tall, 1.0)
    u, v = np.meshgrid(share_x, share_y)
    r, c = np.nonzero(used)
    line = columns + 1
    corners = np.column_stack([r * line + c, r * line + c + 1, (r + 1) * line + c + 1, (r + 1) * line + c])
    needed, corners = np.unique(corners, return_inverse=True)
    corners = corners.reshape(-1, 4)
    uv = np.column_stack([u.ravel(), v.ravel()])[needed]
    middle = np.array((*(0.5 * (low + high)), level))
    places = np.column_stack([low + uv * (high - low), np.full(len(uv), level)]) - middle
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata([tuple(entry) for entry in places.tolist()], [], corners.tolist(), shade_flat=False)
    layer = cast(Any, mesh.uv_layers.new(name="UVMap"))
    layer.uv.foreach_set("vector", uv[corners.ravel()].astype(np.float32).ravel())
    mesh[LAID_OUT] = len(mesh.polygons)
    obj = bpy.data.objects.new(name, mesh)
    obj.location = middle.tolist()
    obj[WATER] = True
    collection = bpy.context.collection
    assert collection is not None
    collection.objects.link(obj)
    bpy.context.view_layer.update()
    _ = work.made(obj)
    return obj


def _others(own: bpy.types.Object, ground: bpy.types.Object | None, low: Floats, high: Floats, level: float) -> tuple[Surface | None, Floats]:
    """What else stands in the water, cut at its level: segments, as triangles without width; and how wide the thing is that each is of.
    Without ``ground``, what the water lies in is none of it."""
    found: list[Floats] = []
    sizes: list[Floats] = []
    for obj in visible():
        if obj.type != 'MESH' or obj in (own, ground) or WATER in obj or BANK in obj:
            continue
        mesh = cast(bpy.types.Mesh, obj.data)
        if SHEER in mesh.attributes or GROWN in mesh:  # reeds and grass: water does not break on them
            continue
        corners = np.array(obj.bound_box, dtype=np.float64) @ world_matrix(obj)[:3, :3].T + world_matrix(obj)[:3, 3]
        a, b = corners.min(axis=0), corners.max(axis=0)
        if a[2] > level or b[2] < level or (a[:2] > high).any() or (b[:2] < low).any() or ((a[:2] <= low) & (b[:2] >= high)).all() or len(mesh.polygons) > 400_000:
            continue
        lines = cut_at(in_world(obj), level)
        if len(lines):
            found.append(lines)
            sizes.append(np.full(len(lines), float(np.ptp(lines.reshape(-1, 3)[:, :2], axis=0).mean())))
    return (as_lines(np.concatenate(found)), np.concatenate(sizes)) if found else (None, np.zeros(0))


def cut_at(surface: Surface, level: float) -> Floats:
    """Where a surface comes through a level: segments, n x 2 x 3."""
    tris = surface.positions[surface.triangles] - (0.0, 0.0, level)
    tris = tris[(tris[..., 2].min(axis=1) < 0.0) & (tris[..., 2].max(axis=1) > 0.0)]
    cuts: list[Floats] = []
    for i, j in ((0, 1), (1, 2), (2, 0)):
        p, q = tris[:, i], tris[:, j]
        t = p[:, 2] / np.where(np.abs(p[:, 2] - q[:, 2]) < 1e-12, 1.0, p[:, 2] - q[:, 2])
        cuts.append(np.where(((p[:, 2] > 0.0) != (q[:, 2] > 0.0))[:, None], p + t[:, None] * (q - p), np.nan))
    ends = np.stack(cuts, axis=1)
    good = np.isfinite(ends[..., 0])
    order = np.argsort(~good, axis=1, kind="stable")
    ends = np.take_along_axis(ends, order[..., None], axis=1)[good.sum(axis=1) == 2][:, :2]
    ends[..., 2] = level
    return ends


def as_lines(ends: Floats) -> Surface:
    """Segments as triangles without width, to look up what is near them."""
    k = np.arange(len(ends))
    return Surface(ends.reshape(-1, 3), np.column_stack([2 * k, 2 * k + 1, 2 * k + 1]))


def _eased(low: Any, high: Any, x: Any) -> Any:
    t = np.clip((x - low) / (high - low), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _shore(wet: Bools, bed: Floats, low: Floats, high: Floats, level: float) -> Surface | None:
    """The line where the ground comes out of the water, between the cells, as triangles without width."""
    tall, wide = wet.shape
    spots = _middles(low, high, wide, tall)
    value = np.where(wet, np.maximum(bed, 1e-6), np.minimum(bed, -1e-6))
    found: list[Floats] = []
    for a, b in ((np.s_[:, :-1], np.s_[:, 1:]), (np.s_[:-1], np.s_[1:])):
        crossed = wet[a] != wet[b]
        p, q = value[a][crossed], value[b][crossed]
        share = (p / (p - q))[:, None]
        found.append(spots[a][crossed] + share * (spots[b][crossed] - spots[a][crossed]))
    points = np.concatenate(found)
    if not len(points):
        return None
    k = np.arange(len(points))
    return Surface(np.column_stack([points, np.full(len(points), level)]), np.column_stack([k, k, k]))


def _between(values: Floats, x: Floats, y: Floats) -> Floats:
    """The values of a grid at columns and rows between its own."""
    tall, wide = values.shape
    c, r = np.clip(x.astype(int), 0, wide - 2), np.clip(y.astype(int), 0, tall - 2)
    fx, fy = x - c, (y - r)[:, None]
    lines = values[:, c] * (1.0 - fx) + values[:, c + 1] * fx
    return lines[r] * (1.0 - fy) + lines[r + 1] * fy


def _painted(others: Surface | None, low: Floats, high: Floats, level: float, wet: Bools, bed: Floats, size: int, seed: int,
             edge: float, clear: float, surf: float, colours: tuple[Floats, Floats, Floats]) -> tuple[Floats, Floats]:
    """The water's picture (linear), its first row the lowest, and how much of each texel is foam."""
    shallow, deep, foam = colours
    spots = _middles(low, high, size, size)
    # How deep it is, between the cells.
    tall, wide = wet.shape
    depth = _between(bed, np.clip((np.arange(size) + 0.5) / size * wide - 0.5, 0.0, wide - 1.0), np.clip((np.arange(size) + 0.5) / size * tall - 0.5, 0.0, tall - 1.0))
    span = high - low

    def noise(cell: float, chance: int) -> Floats:
        """Smooth noise over the picture with waves about ``cell`` metres long: worked out at few places, and between them."""
        few = np.clip(np.ceil(span / cell * 9.0).astype(int) + 2, 8, size)
        line_x, line_y = np.linspace(low[0], high[0], few[0]), np.linspace(low[1], high[1], few[1])
        grid = np.stack(np.meshgrid(line_x, line_y), axis=-1).reshape(-1, 2)
        values = noise_at(np.column_stack([grid / cell, np.zeros(len(grid))]), chance).reshape(few[1], few[0])
        return _between(values, np.linspace(0.0, few[0] - 1.0, size), np.linspace(0.0, few[1] - 1.0, size))

    # Light breaks into a net on the bed; big soft patches keep it from being even.
    patches = noise(9.0 * edge, seed)
    share = 1.0 - np.exp(-np.maximum(depth, 0.0) / clear * (0.8 + 0.4 * patches))
    out = shallow + share[..., None] * (deep - shallow)
    dance = np.exp(-1.6 * share) * _eased(0.35, 0.6, patches)
    lively = np.flatnonzero(dance > 0.02)
    if len(lively):
        warp = np.column_stack([noise(2.2 * edge, seed + 3).ravel()[lively], noise(2.2 * edge, seed + 4).ravel()[lively]]) - 0.5
        net = np.abs(noise_at(np.column_stack([spots.reshape(-1, 2)[lively] / (1.7 * edge) + 1.4 * warp, np.zeros(len(lively))]), seed + 5) - 0.5)
        lines = 0.5 * _eased(0.045, 0.0, net) * dance.ravel()[lively]
        out.reshape(-1, 3)[lively] += lines[:, None] * (foam - out.reshape(-1, 3)[lively])
    # Foam: a full edge, and a thin line that has come loose from it.
    half = size // 2
    places = np.column_stack([_middles(low, high, half, half).reshape(-1, 2), np.full(half * half, level)])
    finer: Floats = np.clip((np.arange(size, dtype=np.float64) + 0.5) / 2.0 - 0.5, 0.0, half - 1.0)
    wobble, torn = noise(1.3 * edge, seed + 7), noise(0.45 * edge, seed + 8)
    white = np.zeros((size, size))
    for line, share_of in ((_shore(wet, bed, low, high, level), surf), (others, 1.0)):
        if line is None or share_of <= 0.0:
            continue
        near = line.nearest(places, reach=4.0 * edge)
        away = _between(np.where(near.triangle >= 0, near.distance, 4.0 * edge).reshape(half, half), finer, finer) / edge
        # A line of foam all along a river is a hem. It lies here and there, and runs out thin at both its ends.
        some = np.ones((size, size))
        if share_of < 1.0:
            stretch = noise(14.0 * edge, seed + 9)
            along = stretch[away < 1.0]
            much = float(np.quantile(along, 1.0 - share_of)) if len(along) else 1.0
            some = _eased(much - 0.05, much + 0.05, stretch)
        full = _eased(0.12, 0.0, away + 1.2 * (1.0 - some) - 0.25 - 0.7 * wobble - 0.35 * (torn - 0.5))
        loose = _eased(0.16, 0.08, np.abs(away - 1.75 - 0.9 * (wobble - 0.5))) * _eased(0.42, 0.52, torn * 0.5 + wobble * 0.5) * some
        out = out + (0.3 * _eased(2.2, 0.0, away) * some)[..., None] * (0.5 * (shallow + foam) - out)
        white = np.maximum(white, np.maximum(full, 0.75 * loose))
    return np.clip(out + (0.94 * white)[..., None] * (foam - out), 0.0, 1.0), white


# -- In a picture ---------------------------------------------------------------------------------


def foam_on(sight: Sight, part: Any, rows: Any, columns: Any) -> Floats:
    """How much of what is seen at pixels is the foam that a water's own picture has; 1 for water one does not see into."""
    out = np.zeros(len(part))
    for k, entry in enumerate(sight.parts):
        if WATER not in entry.owner or not len(here := np.flatnonzero(part == k)):
            continue
        out[here] = 1.0
        materials = cast(bpy.types.Mesh, entry.owner.data).materials
        image = paints_of(materials[0]).image if _CLEAR in entry.owner and len(materials) else None
        if image is not None and (seen := seen_values(sight, k, image.name, None, rows[here], columns[here], sight.triangle[rows[here], columns[here]])) is not None:
            out[here] = seen[:, 3]
    return out


def washed(sight: Sight, part: Any, places: Floats, base: Floats, foam: Floats) -> None:
    """Let the colours at pixels (linear, changed in place, as is ``foam``) show where water meets things: it breaks in foam round what
    stands in it now, and what lies just above it is wet, and so darker."""
    for k, entry in enumerate(sight.parts):
        own = entry.owner
        if WATER not in own:
            continue
        edge = 0.4 * float(cast(Any, own).get(_EDGE, 0.0))
        corners = np.array(own.bound_box, dtype=np.float64) @ world_matrix(own)[:3, :3].T + world_matrix(own)[:3, 3]
        low, high = corners.min(axis=0), corners.max(axis=0)
        if edge <= 0.0:
            continue
        up = (places[:, 2] - high[2]) / edge
        near = np.flatnonzero((up > -0.5) & (up < 1.4) & (part != k) & ((places[:, :2] > low[:2]) & (places[:, :2] < high[:2])).all(axis=1))
        if len(near):
            uneven = noise_at(places[near] * (1.0, 1.0, 0.0) / (3.0 * edge), 17)
            base[near] *= (1.0 - 0.42 * _eased(0.15, 0.0, up[near] - 0.3 - 0.9 * uneven))[:, None] * (1.0, 1.0, 1.03)
        here = np.flatnonzero(part == k)
        if not len(here):
            continue
        course = _course(own, places[here])
        if course is not None and own.get(_RAPIDS) is not None:
            ran = _white_water(own, places[here], course)
            base[here] += (0.92 * ran)[:, None] * (0.95 - base[here])
            foam[here] = np.maximum(foam[here], ran)
        lines, sizes = _others(own, None, low[:2], high[:2], float(high[2]))
        if lines is None:
            continue
        # In water that flows foam drifts far from what it breaks on, and farther from what is larger.
        sizes = np.minimum(sizes, 24.0 * edge)
        trails = np.maximum(_WAKE * edge, _TRAILS * sizes)
        met = lines.nearest(places[here], reach=2.6 * max(edge, _COLLAR * float(sizes.max())) + (0.0 if course is None else float(trails.max())))
        close = met.triangle >= 0
        here, each = here[close], np.maximum(edge, _COLLAR * sizes[met.triangle[close]])
        away = met.distance[close] / each
        if not len(here):
            continue
        flat = places[here] * (1.0, 1.0, 0.0)
        lapping = (0.0, 0.0, 0.55 * seconds())
        wobble, torn = noise_at(flat / (1.3 * edge) + lapping, 7), noise_at(flat / (0.45 * edge) + lapping, 8)
        full = _eased(0.16, 0.0, away - 0.9 * wobble - 0.5 * (torn - 0.5))
        loose = _eased(0.2, 0.08, np.abs(away - 1.6 - 0.9 * (wobble - 0.5))) * _eased(0.42, 0.52, 0.5 * (torn + wobble))
        # It comes and goes round a thing: a whole ring is drawn with compasses.
        some = 0.25 + 0.75 * _eased(0.38, 0.56, noise_at(flat / (5.0 * edge) + lapping, 9))
        white = np.maximum(0.85 * full, 0.6 * loose) * some
        if course is not None:
            drift, along, across = course
            # It does not wait round a stone, as in still water: the stream takes it.
            white = np.maximum(0.85 * full * some, 0.25 * loose * some)
            white = np.maximum(white, _wake(lines, sizes, trails, places[here], (drift[close], along[close], across[close]), edge))
        base[here] += (0.9 * white)[:, None] * (0.95 - base[here])
        foam[here] = np.maximum(foam[here], white)


def _course(own: Any, places: Floats) -> tuple[Floats, Floats, Floats] | None:
    """Which way a water flows at places, how far along its way they lie and how far beside it, in metres; None for water that is still."""
    kept = own.get(_FLOW)
    if kept is None:
        return None
    matrix = world_matrix(own)
    line = (np.array(kept, dtype=np.float64).reshape(-1, 3) @ matrix[:3, :3].T + matrix[:3, 3])[:, :2]
    legs = np.diff(line, axis=0)
    long = np.maximum(np.linalg.norm(legs, axis=1), 1e-9)
    legs /= long[:, None]
    near = as_lines(np.stack([line[:-1], line[1:]], axis=1) @ np.eye(2, 3)).nearest(places * (1.0, 1.0, 0.0))
    leg = np.maximum(near.triangle, 0)
    drift, off = legs[leg], places[:, :2] - line[leg]
    # On its own way it goes no further than the leg is long: past a bend's corner many places share one.
    along = np.concatenate([[0.0], np.cumsum(long)])[leg] + np.clip(np.einsum("nk,nk->n", off, drift), 0.0, long[leg])
    return drift, along, np.where(off[:, 1] * drift[:, 0] - off[:, 0] * drift[:, 1] < 0.0, -1.0, 1.0) * near.distance


def _lace(places: Floats, cell: float, seed: int) -> Floats:
    """Foam as it lies on water: threads round holes, 1 on a thread and 0 in a hole, the holes about ``cell`` metres wide."""
    flat = places * (1.0, 1.0, 0.0) / cell
    bent = np.column_stack([noise_at(0.7 * flat, seed), noise_at(0.7 * flat, seed + 1), np.zeros(len(flat))]) - 0.5
    ridge = np.abs(noise_at(flat + 1.1 * bent, seed + 2) - 0.5)
    finer = np.abs(noise_at(2.3 * flat + 0.8 * bent, seed + 3) - 0.5)
    return np.maximum(_eased(0.13, 0.03, ridge), 0.7 * _eased(0.1, 0.02, finer))


def _carried(places: Floats, along: Floats, across: Floats) -> Floats:
    """Where what a stream carries was laid down, for its pattern; the places themselves in a picture that is no film's."""
    return places if now() is None else np.column_stack([along, across, np.zeros(len(along))])


def _apart(far: Floats) -> list[tuple[float, float]]:
    """How far off the water in a picture mostly lies, and what share that has. In a film the camera comes nearer, and a pattern that grew with every
    metre of it would swim: there it is between two sizes, and goes over from the one into the other."""
    middle = float(np.median(far))
    if now() is None:
        return [(middle, 1.0)]
    octave = math.log2(max(middle, 1e-6))
    low = math.floor(octave)
    return [(2.0 ** low, 1.0 - (octave - low)), (2.0 ** (low + 1), octave - low)]


def _waves(view: View, there: Floats, way: Floats, far: Floats, size: Floats, row: Floats) -> tuple[Floats, ...]:
    """The patterns on water, all from 0 to 1 but the ripple and the fingers, which go to both sides of 0: patches of wind, ripples, crests, dashes,
    fingers, and where sparks lie thick. They lie across the view. In a film they would turn with the camera: there each place has them across
    the way one looks at it, in a few steps that go over into one another, and that way hardly changes as one flies by."""
    if now() is None:
        across = view.view_to_world[:2, 0]
        return _pattern(there[:, :2] @ np.array((across, (-across[1], across[0]))).T, size, row, _apart(far))
    sizes = _apart(far)
    steps = np.degrees(np.arctan2(way[:, 0], way[:, 1])) / _SECTOR
    middle = np.round(steps)
    beside = np.clip((np.abs(steps - middle) - _WHOLE) / (0.5 - _WHOLE), 0.0, 1.0)
    share = 0.5 * beside * beside * (3.0 - 2.0 * beside)  # half and half where one takes over from the other
    out = [np.zeros(len(there)) for _ in range(6)]
    for k in np.unique(np.concatenate([middle, (middle + np.sign(steps - middle))[share > 0.0]])).tolist():
        weight = np.where(middle == k, 1.0 - share, np.where(middle + np.sign(steps - middle) == k, share, 0.0))
        here = np.flatnonzero(weight > 0.0)
        if not len(here):
            continue
        angle = math.radians(k * _SECTOR)
        turn = np.array(((math.cos(angle), -math.sin(angle)), (math.sin(angle), math.cos(angle))))
        found = _pattern(there[here, :2] @ turn.T, size[here], row[here], sizes)
        # The mean of two patterns is a flatter one: it is made as strong as either.
        strong = weight[here] / np.hypot(weight[here], 1.0 - weight[here])
        for one, values, level in zip(out, found, _LEVELS, strict=True):
            one[here] += strong * (values - level)
    return tuple(one + level for one, level in zip(out, _LEVELS, strict=True))


def _pattern(lying: Floats, size: Floats, row: Floats, sizes: list[tuple[float, float]]) -> tuple[Floats, ...]:
    """``_waves`` at places, across and along the view."""
    time, many = seconds(), len(lying)
    patches, thick = np.zeros(many), np.zeros(many)
    for middle, share in sizes:
        patches += share * noise_at(np.column_stack([(lying + (0.0, 1.1 * time)) / (0.16 * middle + 1.0) * (0.45, 1.0), np.full(many, 2.0 + 0.12 * time)]), 13)
        thick += share * noise_at(np.column_stack([(lying + (0.0, 1.1 * time)) / (0.09 * middle + 0.6) * (0.4, 1.0), np.full(many, 6.0 + 0.2 * time)]), 16)
    ripple, crest, dash, finger = np.zeros(many), np.zeros(many), np.zeros(many), np.zeros(many)
    octave, finer = np.log2(size), np.log2(np.where(row > 0.0, np.clip(0.4 * size, 1.7 * row, 2.6 * row), 0.4 * size))
    for step in (0, 1):  # between two sizes, so that there is no seam where one takes over from the other
        level = np.exp2(np.floor(octave) + step)
        share = np.abs(1.0 - step - (octave - np.floor(octave)))
        # Waves come on as fast as waves of their size do, and none lasts for long.
        comes, lasts = 1.6 * time / np.sqrt(level), 0.75 * time / np.sqrt(level)
        ripple += share * (noise_at(np.column_stack([lying[:, 0] / (5.0 * level), lying[:, 1] / level + comes, lasts]), 11) - 0.5)
        # Crests are short arcs, not rules: their way is bent before it is cut.
        arc = noise_at(np.column_stack([lying[:, 0] / (1.7 * level), lying[:, 1] / (3.0 * level) + comes / 3.0, 3.0 + lasts]), 14) - 0.5
        finger += share * (noise_at(np.column_stack([lying[:, 0] / (_DASHED * level), lying[:, 1] / (0.55 * level) + comes / 0.55 + _BENT * arc, 4.0 + lasts]), 21) - 0.5)
        crest += share * noise_at(np.column_stack([lying[:, 0] / (1.9 * level), lying[:, 1] / (0.8 * level) + comes / 0.8 + 2.6 * arc, 1.0 + lasts]), 12)
        # The sun's sparks: each a small dash that lies across the view, many of them close together. Few and large they are flakes of paint.
        level = np.exp2(np.floor(finer) + step)
        share = np.abs(1.0 - step - (finer - np.floor(finer)))
        dash += share * noise_at(np.column_stack([lying[:, 0] / (0.75 * level), lying[:, 1] / (0.4 * level) + 0.8 * time / np.sqrt(level) + 1.3 * arc, 5.0 + 1.5 * time / np.sqrt(level)]), 15)
    return patches, ripple, crest, dash, finger, thick


def _wake(lines: Surface, sizes: Floats, trails: Floats, places: Floats, course: tuple[Floats, Floats, Floats], edge: float) -> Floats:
    """How much foam there is at places downstream of what a water breaks on, ``sizes`` wide and for ``trails`` metres: threads that tear
    as they go, along both its sides most."""
    out = np.zeros(len(places))
    drift, along, across = course
    ran = along - _RUNS * seconds()
    # Drawn out along its way, and finer across it; no thread of it runs straight.
    sway = 1.7 * edge * (noise_at(np.column_stack([ran / (5.0 * edge), across / (6.0 * edge), np.zeros(len(places))]), 30) - 0.5)
    thread = noise_at(np.column_stack([ran / (7.0 * edge), (across + sway) / (0.9 * edge), np.zeros(len(places))]), 31)
    lace = _lace(_carried(places, ran, across), 2.4 * edge, 33)
    lump = noise_at(np.column_stack([ran / (2.2 * edge), across / (1.1 * edge), np.ones(len(places))]), 32)
    for back in (np.linspace(0.05, 1.0, 14) ** 1.3 * float(trails.max())).tolist():
        spots = places.copy()
        spots[:, :2] -= back * drift
        met = lines.nearest(spots, reach=2.6 * max(edge, 0.12 * float(sizes.max())))
        size, trail = sizes[np.maximum(met.triangle, 0)], trails[np.maximum(met.triangle, 0)]
        near = np.where(met.triangle >= 0, met.distance, np.inf) / np.maximum(edge, 0.12 * size)
        share = np.clip(back / trail, 0.0, 1.0)
        fades = (1.0 - share) ** 0.8
        out = np.maximum(out, fades * _eased(2.4, 0.6, near) * _eased(0.32 + 0.24 * share, 0.46 + 0.24 * share, 0.6 * thread + 0.4 * lump))
    # Whole only close behind the thing; then holes open in it.
    return 0.9 * out * (0.3 + 0.7 * np.maximum(lace, _eased(0.62, 0.9, out)))


def _white_water(own: Any, places: Floats, course: tuple[Floats, Floats, Floats]) -> Floats:
    """How much foam there is at places where a river runs fast over its bed: short waves that stand across it and break, and between
    them streaks that go with it, thick in the middle of a rapid and few towards its ends."""
    matrix = world_matrix(own)
    rings = np.array(own.get(_RAPIDS), dtype=np.float64).reshape(-1, 4)
    middles = rings[:, :3] @ matrix[:3, :3].T + matrix[:3, 3]
    _drift, along, across = course
    out = np.zeros(len(places))
    for middle, reach in zip(middles, rings[:, 3], strict=True):
        away = np.linalg.norm(places[:, :2] - middle[:2], axis=1) / reach
        near = np.flatnonzero(away < 1.0)
        if not len(near):
            continue
        a, c, flat = along[near] / reach, across[near] / reach, places[near, :2] / reach
        # Its waves stand, and rise and break where they are; what lies on them goes with the stream.
        time = seconds()
        runs = a - 1.6 * _RUNS * time / reach
        carried = _carried(places[near], runs * reach, across[near])
        much = _eased(1.0, 0.25, away[near] + 0.7 * (noise_at(np.column_stack([1.6 * flat, np.zeros(len(near))]), 41) - 0.5))
        bent = noise_at(np.column_stack([runs / 0.5, c / 0.35, np.zeros(len(near))]), 42) - 0.5
        waves = noise_at(np.column_stack([a / 0.075 + 3.0 * bent, c / 0.24, np.full(len(near), 1.0 + 1.1 * time)]), 43)
        streaks = noise_at(np.column_stack([runs / 0.5, c / 0.05 + 2.0 * bent, np.full(len(near), 2.0)]), 44)
        torn = noise_at(np.column_stack([carried[:, :2] / reach / 0.035, np.full(len(near), 3.0)]), 45)
        value = 0.42 * waves + 0.38 * streaks + 0.2 * torn
        level = 0.66 - 0.19 * much
        lace = _lace(carried, 0.05 * reach, 46)
        broken = _eased(level, level + 0.09, value)
        out[near] = np.maximum(out[near], np.minimum(3.0 * much, 1.0) * broken * (0.35 + 0.65 * np.maximum(lace, _eased(level + 0.08, level + 0.17, value))))
    return out


def under_water(sight: Sight, only: Any) -> set[int]:
    """What may lie under the waters in a view, as ``see`` wants it: what reaches down to one's level, and is none itself."""
    waters: list[tuple[Floats, Floats]] = []
    for entry in sight.parts:
        if _CLEAR in entry.owner:
            corners = np.array(entry.owner.bound_box, dtype=np.float64) @ world_matrix(entry.owner)[:3, :3].T + world_matrix(entry.owner)[:3, 3]
            waters.append((corners.min(axis=0), corners.max(axis=0)))
    out: set[int] = set()
    for obj in visible():
        if WATER in obj or FALLING in obj or (only is not None and obj.session_uid not in only):
            continue
        corners = np.array(obj.bound_box, dtype=np.float64) @ world_matrix(obj)[:3, :3].T + world_matrix(obj)[:3, 3]
        low, high = corners.min(axis=0), corners.max(axis=0)
        if obj.is_instancer or any((low <= b).all() and (high[:2] >= a[:2]).all() for a, b in waters):
            out.add(obj.session_uid)
    return out


def into(sight: Sight, part: Any, places: Floats, colours: Floats, foam: Floats, below: Floats, bed: Floats) -> tuple[Floats, Floats]:
    """The colours of water at pixels with what lies under it, seen there at the places ``below`` (NaN for nothing) in its colours ``bed``,
    all linear and lit. The deeper it lies, the more of the water's own colour is before it; ``foam`` hides it. And how much of the bed is
    left at each, 0 to 1."""
    clear = np.array([float(cast(Any, entry.owner).get(_CLEAR, 0.0)) for entry in sight.parts])[part]
    # Light goes down to it and comes back up to the eye, both steeply: water bends a slanted look downwards.
    way = below - places
    slant = np.clip(np.abs(way[:, 2]) / np.maximum(np.linalg.norm(way, axis=1), 1e-9), 0.0, 1.0)
    deep = np.abs(way[:, 2]) / np.sqrt(1.0 - (1.0 - slant ** 2) / 1.77)
    seen = np.isfinite(deep) & (clear > 0.0)
    deep = np.where(seen, deep, 0.0)
    # What it takes first is what it has not itself: earth under green water turns green before it is gone.
    hue = colours / np.maximum(colours.max(axis=1, keepdims=True), 1e-6)
    left = np.exp(-(deep / np.maximum(clear, 1e-6))[:, None] * (1.0 + 0.9 * (1.0 - hue)))
    left = left * (seen * (1.0 - foam))[:, None]
    # Wet earth is darker than dry.
    return colours + left * (0.82 * np.where(seen[:, None], bed, 0.0) - colours), left.mean(axis=1)


def mirrored(sight: Sight, top: Picture, rows: Any, columns: Any, places: Floats, colours: Floats, toward: Floats,
             sun: Floats, clear: Floats | None = None, foam: Floats | None = None) -> Floats:
    """The colours of water at pixels with what it mirrors: of the picture so far (linear) where that shows it, else of the sky.
    What stands over the water is mirrored soft, drawn out downwards and bent by the ripples; close by, one sees into it. ``clear``: how
    much of its bed is seen in ``colours``; where that is most of them, less is mirrored, or no shore has shallows."""
    view = sight.view
    each = 2 if len(rows) > 60_000 else 1  # water is never quite still: four pixels may mirror the same
    tall, wide = view.height // each + 1, view.width // each + 1
    _keys, first, own = np.unique((rows // each).astype(np.int64) * wide + columns // each, return_index=True, return_inverse=True)
    r, c, there = rows[first] // each, columns[first] // each, places[first]
    way = there - view.eye if view.perspective else np.broadcast_to(view.direction, there.shape).copy()
    far = np.linalg.norm(way, axis=1) if view.perspective else np.full(len(there), 10.0)
    way /= np.linalg.norm(way, axis=1)[:, None]
    found, off = _mirror(sight, top, rows[first], columns[first], there, way, far)
    # Soft, more so up and down.
    picture, held = np.zeros((tall, wide, 3), dtype=np.float32), np.zeros((tall, wide), dtype=np.float32)
    picture[r, c], held[r, c] = found, 1.0
    high = max(view.height, view.width) // each
    for reach, axis in ((max(1, high // 190), 0), (max(1, high // 260), 0), (max(1, high // 600), 1)):
        picture, held = _drawn_out(picture, reach, axis), _drawn_out(held, reach, axis)
    # A ripple turns the look by an angle: at its foot a tree is mirrored as it is, its top and the sky by it are one smear.
    broad, wet, close = picture, held, np.zeros((tall, wide, 3), dtype=np.float32)
    close[r, c] = np.column_stack([np.exp(-off / _APART), np.ones(len(off)), off < 1.0])
    for reach, axis in ((max(1, round(_SMEARED[0] * high)), 0), (max(1, round(_SMEARED[1] * high)), 1)) * 2:
        broad, wet, close = _drawn_out(broad, reach, axis), _drawn_out(wet, reach, axis), _drawn_out(close, reach if axis else max(1, reach // 4), axis)
    # Ripples: long across the view, and finer close by, but none finer than a few rows of the picture.
    size = np.clip(0.014 * far, 0.05, 2.5)
    row = far * view.pixel_size(1.0) * each / np.maximum(-way[:, 2], 0.01) if view.perspective else np.zeros(len(far))
    calm = np.sqrt(np.clip(size / np.maximum(3.0 * row, 1e-9), 0.0, 1.0))
    size = np.maximum(size, 3.0 * row)
    patches, ripple, crest, dash, finger, thick = _waves(view, there, way, far, size, row)
    # Wind in patches: where it ruffles the water one sees the water, and what is mirrored lies between them.
    wind, time = _eased(0.46, 0.64, patches), seconds()
    # Where it flows, it is smooth and rough in long streaks that go with it: that is how one sees from far off which way.
    here_, flows = sight.part[rows[first], columns[first]], np.zeros(len(there), dtype=bool)
    for k, entry in enumerate(sight.parts):
        if _FLOW in entry.owner and len(these := np.flatnonzero(here_ == k)) and (course := _course(entry.owner, there[these])) is not None:
            wide_ = max(4.0 * float(cast(Any, entry.owner).get(_EDGE, 1.0)), 1e-6)
            _way, along, across = course
            along = along - _RUNS * time
            # They wind and end, some broad and some thin: even ones are the lines on a road.
            across = across + 1.5 * wide_ * (noise_at(np.column_stack([along / (9.0 * wide_), across / (4.0 * wide_), np.full(len(these), 9.0)]), 19) - 0.5)
            streaks = 0.6 * noise_at(np.column_stack([along / (9.0 * wide_), across / wide_, np.full(len(these), 7.0)]), 17)
            streaks += 0.4 * noise_at(np.column_stack([along / (3.5 * wide_), across / (0.4 * wide_), np.full(len(these), 8.0)]), 18)
            # Sky or water, and little between: gold half over blue green is grey.
            wind[these] = _eased(*_STREAKED, 0.85 * streaks + 0.15 * wind[these])
            patches[these] = streaks
            flows[these] = True
    # Still water has none of this: broad shapes are what makes it water from far off, and lines all over a narrow river are gravel.
    rough = np.array([float(cast(Any, entry.owner).get(_RIPPLES, 1.0)) for entry in sight.parts])[here_]
    wind *= rough
    ripple *= 0.25 + 0.75 * rough
    bent = 2.0 * ripple * (0.35 + 0.65 * calm)
    # Of a thing and the sky beside it the thing decides, and a little beyond its border: no dark lies round a foot. And glass turns no look.
    smeared = (1.0 - np.clip(3.0 * close[r, c, 0] / np.maximum(close[r, c, 1], 1e-6), 0.0, 1.0)) * _eased(0.0, 0.4, rough)
    at_r = np.clip(np.round(r + bent * high / 150.0).astype(np.int64), 0, tall - 1)
    at_c = np.clip(np.round(c + bent * high / 90.0 + 4.0 * _FINGERS * high * smeared * finger).astype(np.int64), 0, wide - 1)
    ashore = held[at_r, at_c] < 0.02  # past the shore: from where it is
    at_r[ashore], at_c[ashore] = r[ashore], c[ashore]
    soft = picture[at_r, at_c] / np.maximum(held[at_r, at_c], 1e-6)[:, None]
    soft += smeared[:, None] * (broad[at_r, at_c] / np.maximum(wet[at_r, at_c], 1e-6)[:, None] - soft)
    faced = np.clip(-way[:, 2], 0.0, 1.0)
    share = np.clip(0.04 + 0.76 * (1.0 - faced) ** 3.6 + 0.1 * ripple, 0.0, 0.78)
    # One half and half all over is a flat ribbon: where no wind goes it is a mirror, and where one does it shows its own depth.
    share = share * (1.0 - 0.5 * wind) + _eased(0.04, 0.2, faced) * (0.42 * share * (1.0 - wind) - 0.2 * share * wind)
    # The crests catch the sky, and some of them the sun.
    ahead = way - 2.0 * way[:, [2]] * (0.0, 0.0, 1.0)
    sunny = np.clip(ahead @ toward, 0.0, 1.0) ** 30
    # The sparks come where the wind is, and in dashes: strewn over all of it they are litter, and a crest that is all sun is a hole in the water.
    light = calm * (0.12 * _eased(0.55, 0.75, crest) * (0.3 + 0.7 * wind)
                    + (0.1 + 0.9 * sunny) * (0.1 + 0.9 * wind) * _eased(0.77, 0.83, crest) * _eased(0.5, 0.62, dash))
    # Under a low sun in front lies its path: the crests there throw it back, each a spark, and far off all together a sheen.
    level = np.maximum(np.hypot(way[:, 0], way[:, 1]) * math.hypot(float(toward[0]), float(toward[1])), 1e-6)
    beside = np.arccos(np.clip((way[:, 0] * toward[0] + way[:, 1] * toward[1]) / level, -1.0, 1.0))
    low_sun = float(_eased(0.0, 0.03, toward[2])) * (1.0 - float(_eased(0.45, 0.8, toward[2])))
    path = np.exp(-(beside / (0.05 + 0.08 * faced)) ** 2) * low_sun
    path *= math.hypot(float(toward[0]), float(toward[1]))
    # They lie thick in some places and thin in others: strewn evenly they are noise.
    swarm = 0.45 + 0.55 * _eased(0.42, 0.58, thick)
    light += path * (calm * _eased(0.68 - 0.13 * swarm, 0.76 - 0.13 * swarm, dash) * _eased(0.3, 0.55, crest) + 0.45 * (1.0 - calm) * (0.6 + 0.8 * crest) + 0.12 * (0.4 + 1.2 * crest))
    light *= rough
    # As a painter mixes it: what is mirrored has more colour than the thing itself, or an evening sky over green water is grey mud.
    soft = _fuller(soft, _FULLER)
    # The steeper the look, the higher the sky it shows. An evening's gold and the water's own blue green lie side by side, in the streaks of
    # its flow and frayed into dashes across the view, and the gold ones grow few towards the viewer; on glass the one goes over into the other.
    gone = -0.2 + 1.4 * _eased(*_TURNS, faced)
    border = _TORN + 0.6 * (1.0 - _eased(0.0, 0.2, rough))
    golden = _eased(-border, border, 0.5 + (_FRAYED[0] * finger + _FRAYED[1] * ripple + _FRAYED[2] * np.where(flows, _ALONG, 1.0) * (0.5 - patches)) * _eased(0.0, 0.2, rough) - gone)
    if (upper := _high_sky()) is not None:
        # That is the sky's own: a bridge or a cliff keeps its colours in the water, or it is not seen there.
        cooled = (_COOLED * (1.0 - golden) * (1.0 - _KEEPS * np.clip(close[r, c, 2] / np.maximum(close[r, c, 1], 1e-6), 0.0, 1.0)))[:, None]
        soft += cooled * ((soft @ _GREY)[:, None] * upper / max(float(upper @ _GREY), 1e-6) - soft)
    # Looked down on, water mirrors the sky high up, grey as the clouds are from below. A painter gives it the glow over the horizon that the
    # eye goes to: all of it far off, and less the more steeply one looks into it. What is dark in it, a cliff, a tree, stays so by half.
    shine = np.array([float(cast(Any, entry.owner).get(_SHEEN, 0.0)) for entry in sight.parts])[here_]
    if (shine > 0.0).any() and (low_sky := sky_towards(ahead)) is not None:
        glow = _GLOWS * _fuller(linear(low_sky), 0.25)
        dark = _eased(0.26, 0.9, _GLOWS * soft.mean(axis=1) / np.maximum(glow.mean(axis=1), 1e-6))
        # Under a low sun it comes on towards the viewer as a lane, in bands that lie across it and thin out where one looks down steeply.
        near = np.exp(-(beside / (_LANE[0] + _LANE[1] * faced)) ** 2) * low_sun
        bands = _eased(-0.05, 0.12, finger - 0.3 * (1.0 - near) - 0.25 * _eased(0.1, 0.5, faced))
        lane = shine * near * bands * (1.0 - _eased(0.3, 0.6, faced)) * _LANE[2]
        shine = np.clip(shine * golden * (0.4 + 0.6 * dark) * (1.0 - _RUFFLED * np.where(flows, _ALONG, 1.0) * wind) * (0.85 + 0.9 * ripple), 0.0, 1.0)
        shine = np.maximum(shine, lane)
        soft = soft + shine[:, None] * (glow - soft)
    # Gold, and no brighter than the picture can show: beyond that a spark is white, and a fleck of paint. A crest that is none has the sky's colour.
    gold = _fuller(np.asarray(sun, dtype=np.float64)[None], 0.35)[0]
    gold *= min(1.1, 1.15 / max(float(np.max(gold)), 1e-6))
    pale = soft / np.maximum(soft.max(axis=1, keepdims=True), 1e-6)
    pale = 0.35 + 0.65 * pale
    sparks = pale + np.maximum(sunny, path)[:, None] * (gold - pale)
    share, soft, light, sparks, shine = share[own][:, None], soft[own], light[own][:, None], sparks[own], shine[own]
    # Glare lies in dashes on it as the sparks do: whole, it is a hole in the water.
    glare = np.clip(1.6 * (soft.mean(axis=1) - 0.45), 0.0, 1.0) * (calm * _eased(0.06, 0.2, faced) * (1.0 - rough * _eased(0.5, 0.64, dash)))[own]
    soft *= 1.0 - (0.65 * glare * (1.0 - 0.6 * shine))[:, None]
    # A bright sky shows in water far more than a dark rock does at the same slant: what it mirrors is added to what it is.
    strong = np.sqrt(np.clip((soft.mean(axis=1) + 0.02) / (colours.mean(axis=1) + 0.02), 1.0, 9.0))[:, None]
    share = share * strong / (share * strong + 1.0 - share)
    thrown = np.array([float(cast(Any, entry.owner).get(_MIRROR, 1.0)) for entry in sight.parts])
    much = thrown[sight.part[rows, columns]][:, None]
    share = np.where(much > 1.0, 1.0 - (1.0 - share) ** np.maximum(much, 1.0), share * much)
    share = np.maximum(share, 0.95 * shine[:, None])  # the glow lies on it however little else it mirrors
    if clear is not None:
        share *= (1.0 - _SHALLOW * _eased(0.1, 0.8, clear))[:, None]
    if foam is not None:  # nor is anything in foam
        share *= 1.0 - (0.8 * foam * np.array([_CLEAR in entry.owner for entry in sight.parts])[sight.part[rows, columns]])[:, None]
    # Looked down into, it tints what it mirrors a little; far off it is all sky. More of a tint is paint, not water.
    hue = colours / np.maximum(colours.max(axis=1, keepdims=True), 1e-6)
    tint = 1.0 - (0.14 * _eased(0.06, 0.34, faced)[own])[:, None] * (1.0 - hue)
    return colours + share * (soft * tint - colours) + light * (sparks - 0.5 * colours)


def _high_sky() -> Floats | None:
    """The sky's mean colour high up, linear; None without a painted sky."""
    round_ = np.arange(48) / 48.0 * 2.0 * math.pi
    ways = [np.column_stack([np.sin(round_) * math.cos(up), np.cos(round_) * math.cos(up), np.full(48, math.sin(up))]) for up in np.radians((45.0, 60.0, 75.0))]
    found = sky_at(np.concatenate(ways))
    return None if found is None else linear(found).mean(axis=0)


def _fuller(colours: Floats, much: float) -> Floats:
    """Colours, as bright as they were, with more of a hue."""
    grey = colours @ _GREY
    return np.maximum(grey[:, None] + (1.0 + much) * (colours - grey[:, None]), 0.0)


def _drawn_out(picture: Picture, reach: int, axis: int) -> Picture:
    """The mean of each pixel and ``reach`` more on both its sides, down (0) or across (1)."""
    lines = np.moveaxis(picture, axis, 0)
    padded = np.concatenate([np.zeros((reach + 1, *lines.shape[1:]), dtype=np.float64), lines, np.zeros((reach, *lines.shape[1:]), dtype=np.float64)])
    summed = np.cumsum(padded, axis=0)
    return np.moveaxis(((summed[2 * reach + 1:] - summed[:-2 * reach - 1]) / (2 * reach + 1)).astype(np.float32), 0, axis)


def _mirror(sight: Sight, top: Picture, rows: Any, columns: Any, places: Floats, way: Floats, far: Floats) -> tuple[Floats, Floats]:
    """What still water mirrors at pixels, and how far off that is beside the way from the eye, 0 (at its foot) to 1 (the sky)."""
    view = sight.view
    back = way * (1.0, 1.0, -1.0)
    back[:, 2] = np.maximum(back[:, 2], 0.004)
    back /= np.linalg.norm(back, axis=1)[:, None]
    sky = sky_at(back)
    found = linear(np.broadcast_to((0.62, 0.8, 0.93), (len(places), 3)).copy() if sky is None else sky)
    depth, height, width = sight.depth, view.height, view.width
    own = depth[rows, columns]
    solid = np.array([WATER not in entry.owner for entry in sight.parts] + [True])[sight.part]
    open_ = np.arange(len(places))
    off = np.ones(len(places))
    reach = 0.02 * far + 0.05
    for _step in range(92):
        if not len(open_):
            break
        spots, deep = view.project(places[open_] + back[open_] * reach[open_, None])
        c, r = np.floor(spots[:, 0]), np.floor(spots[:, 1])
        within = np.isfinite(c) & np.isfinite(r) & (c >= 0) & (c < width) & (r >= 0) & (r < height) & (deep > 0.0)
        open_, c, r, deep = open_[within], c[within].astype(np.int64), r[within].astype(np.int64), deep[within]
        behind_by = deep - depth[r, c]
        # What stands before the water, somebody close to the eye, is not behind it to be mirrored, nor is water: far off the next pixel is
        # many metres away, and which of them would mirror itself changes from picture to picture.
        met = (behind_by > 0.0) & (behind_by < 0.35 * reach[open_] + 0.02 * deep) & (depth[r, c] > 0.6 * own[open_]) & solid[r, c]
        found[open_[met]] = top[r[met], c[met], :3]
        off[open_[met]] = reach[open_[met]] / (reach[open_[met]] + far[open_[met]])
        open_ = open_[~met]
        reach[open_] *= 1.1
    return found, off
