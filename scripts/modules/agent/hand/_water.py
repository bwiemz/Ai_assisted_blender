# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
The step of ``agent.hand.do`` that lets water into the hollows of a ground: a lake, a river in its bed, the sea.

It fills what lies lower than it from one place on, and is painted for the depth it stands over: clear at the shore, deep
colour further out, foam where it meets the land and what stands in it, light that dances on the shallows.
``look``'s mode LIT lets it mirror what is behind it (``mirrored``), and break in foam round what stands in it (``washed``).
"""

from __future__ import annotations

__all__ = ("FALLING", "MIST", "WATER", "mirrored", "washed", "water")

import math
from typing import Any, cast

import bpy
import numpy as np
import numpy.typing as npt

from .._eye import Sight
from .._nearest import Surface
from .._numbers import number, shown, whole
from .._surface import world_matrix
from ._eyes import visible
from ._paint import new_image, new_material, noise_at, with_image
from ._picture import Picture, encoded
from ._pixels import write_part
from ._sky import sky_at
from ._work import LAID_OUT, Work, check_colour, linear, point_arg

Floats = npt.NDArray[np.float64]
Bools = npt.NDArray[np.bool_]

#: The property of an object that is water.
WATER = "agent_hand_water"
#: The object's property with the mist that stands about it: of each puff the place (its own space), the size in metres, and how thick it is.
MIST = "agent_hand_mist"
#: What falls: it shines white of itself, but in the colour of the scene's light.
FALLING = "agent_hand_falling"
#: The property of water with how wide its shore is, in metres.
_EDGE = "agent_hand_shore"
#: The property of water with how much of what it mirrors is seen, 0 to 1.
_MIRROR = "agent_hand_mirror"
_CELLS = 360  # along the longer side of what is searched for hollows
_FACES = 72


def water(work: Work, *, at: object, rise: float = 0.0, colour: object = "#7fe0d4", deep: object = "#1c78b4", foam: object = "#ffffff",
          clear: float | None = None, shore: float | None = None, on: str | None = None, name: str = "Water", texture: int | None = None,
          mirror: float = 1.0, seed: int = 0) -> dict[str, Any]:
    """Fill the hollow of a ground with water, as high as the ground is at a pixel."""
    point = point_arg(at, "at")
    ground = work.target(point[None], on)
    places, _normals = work.places(point[None], ground)
    if not np.isfinite(places).all():
        raise ValueError(f"at: {ground.name!r} does not show there; give a pixel of its shore")
    if not isinstance(cast(object, name), str) or not name:
        raise TypeError(f"name must be a name, not {shown(name)}")
    level = float(places[0, 2]) + number(rise, "rise", low=-1e4, high=1e4)
    chance = whole(seed, "seed", low=0, high=10**6)
    thrown = number(mirror, "mirror", low=0.0, high=1.0)
    land = _in_world(ground)
    low, high = land.positions[:, :2].min(axis=0), land.positions[:, :2].max(axis=0)
    # Twice: over all of the ground, then closer over what is wet of it.
    wet, bed = _flooded(land, low, high, level, places[0, :2])
    for round_ in range(2):
        rows, columns = np.nonzero(wet)
        if not len(rows) and round_ == 0:
            raise ValueError(f"at: nothing of {ground.name!r} lies lower than water as high as that pixel; give a pixel of the shore, "
                             "'rise' in metres, or 'on', the ground's name")
        step = (high - low) / (wet.shape[1], wet.shape[0])
        first, last = low + step * (columns.min() - 1.5, rows.min() - 1.5), low + step * (columns.max() + 2.5, rows.max() + 2.5)
        first, last = np.maximum(first, land.positions[:, :2].min(axis=0)), np.minimum(last, land.positions[:, :2].max(axis=0))
        finer = _flooded(land, first, last, level, places[0, :2])
        if not finer[0].any():
            break
        (wet, bed), low, high = finer, first, last
    span = high - low
    deepest = float(bed[wet].max())
    if deepest < 0.008 * float(span.max()):
        work.note(f"the water is only {deepest:.2g} m deep: 'at' takes a pixel of the hollow's shore, not of its bottom")
    far = float(np.linalg.norm(places[0] - work.view.eye)) if work.view.perspective else work.held.focus_depth
    pixel = work.view.pixel_size(max(far, 1e-3))
    edge = min(14.0 * pixel, 0.05 * float(span.max())) if shore is None else number(shore, "shore", low=0.0, high=1e4)
    size = 2048 if texture is None else whole(texture, "texture", low=64, high=8192)
    obj = _sheet(work, name, low, high, level, wet)
    obj[_EDGE], obj[_MIRROR] = max(edge, 1e-6), thrown
    texels = _painted(_others(obj, ground, low, high, level), low, high, level, wet, bed, size, chance, max(edge, 1e-6),
                      None if clear is None else number(clear, "clear", low=1e-3, high=1e4),
                      (linear(check_colour(colour, "colour")), linear(check_colour(deep, "deep")), linear(check_colour(foam, "foam"))))
    image = new_image(work, obj, size, encoded(texels[0, 0]))
    out = np.full((size, size, 4), 255, dtype=np.uint8)
    out[..., :3] = np.round(255.0 * encoded(texels))
    write_part(image, 0, 0, out)
    material = new_material(work, name, encoded(texels.reshape(-1, 3).mean(axis=0)))
    cast(bpy.types.Mesh, obj.data).materials.append(material)
    with_image(work, obj, 0, image, "UVMap")
    shader = next(node for node in cast(Any, material.node_tree).nodes if node.type == 'BSDF_PRINCIPLED')
    shader.inputs["Roughness"].default_value = 0.08
    return {"made": obj.name, "level": round(level, 3), "metres": [round(float(v), 2) for v in span], "deepest": round(deepest, 3)}


def _in_world(obj: bpy.types.Object) -> Surface:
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


def _flooded(land: Surface, low: Floats, high: Floats, level: float, start: Floats) -> tuple[Bools, Floats]:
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


def _others(own: bpy.types.Object, ground: bpy.types.Object | None, low: Floats, high: Floats, level: float) -> Surface | None:
    """What else stands in the water, cut at its level: segments, as triangles without width. Without ``ground``, what the water lies in is none of it."""
    found: list[Floats] = []
    for obj in visible():
        if obj.type != 'MESH' or obj in (own, ground) or WATER in obj:
            continue
        corners = np.array(obj.bound_box, dtype=np.float64) @ world_matrix(obj)[:3, :3].T + world_matrix(obj)[:3, 3]
        a, b = corners.min(axis=0), corners.max(axis=0)
        if a[2] > level or b[2] < level or (a[:2] > high).any() or (b[:2] < low).any() or ((a[:2] <= low) & (b[:2] >= high)).all() or len(cast(bpy.types.Mesh, obj.data).polygons) > 400_000:
            continue
        surface = _in_world(obj)
        tris = surface.positions[surface.triangles] - (0.0, 0.0, level)
        tris = tris[(tris[..., 2].min(axis=1) < 0.0) & (tris[..., 2].max(axis=1) > 0.0)]
        if not len(tris):
            continue
        cuts: list[Floats] = []
        for i, j in ((0, 1), (1, 2), (2, 0)):
            p, q = tris[:, i], tris[:, j]
            t = p[:, 2] / np.where(np.abs(p[:, 2] - q[:, 2]) < 1e-12, 1.0, p[:, 2] - q[:, 2])
            cuts.append(np.where(((p[:, 2] > 0.0) != (q[:, 2] > 0.0))[:, None], p + t[:, None] * (q - p), np.nan))
        ends = np.stack(cuts, axis=1)
        good = np.isfinite(ends[..., 0])
        order = np.argsort(~good, axis=1, kind="stable")
        ends = np.take_along_axis(ends, order[..., None], axis=1)[good.sum(axis=1) == 2][:, :2]
        found.append(ends)
    if not found or not sum(len(entry) for entry in found):
        return None
    ends = np.concatenate(found)
    ends[..., 2] = level
    count = len(ends)
    k = np.arange(count)
    return Surface(ends.reshape(-1, 3), np.column_stack([2 * k, 2 * k + 1, 2 * k + 1]))


def _eased(low: float, high: float, x: Any) -> Any:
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
             edge: float, clear: float | None, colours: tuple[Floats, Floats, Floats]) -> Floats:
    """The water's picture (linear), its first row the lowest."""
    shallow, deep, foam = colours
    spots = _middles(low, high, size, size)
    # How deep it is, between the cells.
    tall, wide = wet.shape
    depth = _between(bed, np.clip((np.arange(size) + 0.5) / size * wide - 0.5, 0.0, wide - 1.0), np.clip((np.arange(size) + 0.5) / size * tall - 0.5, 0.0, tall - 1.0))
    usual = float(np.quantile(bed[wet], 0.7))
    clearly = max(0.55 * usual, 1e-3) if clear is None else clear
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
    share = 1.0 - np.exp(-np.maximum(depth, 0.0) / clearly * (0.8 + 0.4 * patches))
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
    away = np.full(half * half, 4.0 * edge)
    places = np.column_stack([_middles(low, high, half, half).reshape(-1, 2), np.full(half * half, level)])
    for line in (_shore(wet, bed, low, high, level), others):
        if line is not None:
            near = line.nearest(places, reach=4.0 * edge)
            away = np.minimum(away, np.where(near.triangle >= 0, near.distance, np.inf))
    finer: Floats = np.clip((np.arange(size, dtype=np.float64) + 0.5) / 2.0 - 0.5, 0.0, half - 1.0)
    away = _between(away.reshape(half, half), finer, finer) / edge
    wobble, torn = noise(1.3 * edge, seed + 7), noise(0.45 * edge, seed + 8)
    full = _eased(0.12, 0.0, away - 0.25 - 0.7 * wobble - 0.35 * (torn - 0.5))
    loose = _eased(0.16, 0.08, np.abs(away - 1.75 - 0.9 * (wobble - 0.5))) * _eased(0.42, 0.52, torn * 0.5 + wobble * 0.5)
    white = np.maximum(full, 0.75 * loose)
    pale = _eased(2.2, 0.0, away) * 0.3
    out = out + pale[..., None] * (0.5 * (shallow + foam) - out)
    return np.clip(out + (0.94 * white)[..., None] * (foam - out), 0.0, 1.0)


# -- In a picture ---------------------------------------------------------------------------------


def washed(sight: Sight, part: Any, places: Floats, base: Floats) -> None:
    """Let the colours at pixels (linear, changed in place) show where water meets things: it breaks in foam round what stands in it now,
    and what lies just above it is wet, and so darker."""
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
        lines = _others(own, None, low[:2], high[:2], float(high[2]))
        here = np.flatnonzero(part == k)
        if lines is None or not len(here):
            continue
        met = lines.nearest(places[here], reach=2.6 * edge)
        close = met.triangle >= 0
        here, away = here[close], met.distance[close] / edge
        flat = places[here] * (1.0, 1.0, 0.0)
        wobble, torn = noise_at(flat / (1.3 * edge), 7), noise_at(flat / (0.45 * edge), 8)
        full = _eased(0.14, 0.0, away - 0.15 - 0.6 * wobble - 0.35 * (torn - 0.5))
        loose = _eased(0.2, 0.08, np.abs(away - 1.6 - 0.9 * (wobble - 0.5))) * _eased(0.42, 0.52, 0.5 * (torn + wobble))
        white = np.maximum(full, 0.7 * loose)
        base[here] += (0.9 * white)[:, None] * (0.95 - base[here])




def mirrored(sight: Sight, top: Picture, rows: Any, columns: Any, places: Floats, colours: Floats, toward: Floats,
             sun: Floats) -> Floats:
    """The colours of water at pixels with what it mirrors: of the picture so far (linear) where that shows it, else of the sky.
    What stands over the water is mirrored soft, drawn out downwards and bent by the ripples; close by, one sees into it."""
    view = sight.view
    each = 2 if len(rows) > 60_000 else 1  # water is never quite still: four pixels may mirror the same
    tall, wide = view.height // each + 1, view.width // each + 1
    _keys, first, own = np.unique((rows // each).astype(np.int64) * wide + columns // each, return_index=True, return_inverse=True)
    r, c, there = rows[first] // each, columns[first] // each, places[first]
    way = there - view.eye if view.perspective else np.broadcast_to(view.direction, there.shape).copy()
    far = np.linalg.norm(way, axis=1) if view.perspective else np.full(len(there), 10.0)
    way /= np.linalg.norm(way, axis=1)[:, None]
    found = _mirror(sight, top, rows[first], columns[first], there, way, far)
    # Soft, more so up and down.
    picture, held = np.zeros((tall, wide, 3), dtype=np.float32), np.zeros((tall, wide), dtype=np.float32)
    picture[r, c], held[r, c] = found, 1.0
    high = max(view.height, view.width) // each
    for reach, axis in ((max(1, high // 190), 0), (max(1, high // 260), 0), (max(1, high // 600), 1)):
        picture, held = _drawn_out(picture, reach, axis), _drawn_out(held, reach, axis)
    # Ripples: long across the view, and finer close by, but none finer than a few rows of the picture.
    size = np.clip(0.014 * far, 0.05, 2.5)
    row = far * view.pixel_size(1.0) * each / np.maximum(-way[:, 2], 0.01) if view.perspective else np.zeros(len(far))
    calm = np.sqrt(np.clip(size / np.maximum(3.0 * row, 1e-9), 0.0, 1.0))
    size = np.maximum(size, 3.0 * row)
    turn = np.array(((view.view_to_world[0, 0], view.view_to_world[1, 0]), (-view.view_to_world[1, 0], view.view_to_world[0, 0])))
    lying = there[:, :2] @ turn.T
    # Wind in patches: where it ruffles the water one sees the water, and what is mirrored lies between them.
    wind = _eased(0.46, 0.64, noise_at(np.column_stack([lying / (0.16 * float(np.median(far)) + 1.0) * (0.45, 1.0), np.full(len(lying), 2.0)]), 13))
    ripple, crest, dash = np.zeros(len(there)), np.zeros(len(there)), np.zeros(len(there))
    octave, finer = np.log2(size), np.log2(np.where(row > 0.0, np.clip(0.4 * size, 1.7 * row, 2.6 * row), 0.4 * size))
    for step in (0, 1):  # between two sizes, so that there is no seam where one takes over from the other
        level = np.exp2(np.floor(octave) + step)
        share = np.abs(1.0 - step - (octave - np.floor(octave)))
        ripple += share * (noise_at(np.column_stack([lying[:, 0] / (5.0 * level), lying[:, 1] / level, np.zeros(len(lying))]), 11) - 0.5)
        # Crests are short arcs, not rules: their way is bent before it is cut.
        arc = noise_at(np.column_stack([lying[:, 0] / (1.7 * level), lying[:, 1] / (3.0 * level), np.full(len(lying), 3.0)]), 14) - 0.5
        crest += share * noise_at(np.column_stack([lying[:, 0] / (1.9 * level), lying[:, 1] / (0.8 * level) + 2.6 * arc, np.ones(len(lying))]), 12)
        # The sun's sparks: each a small dash that lies across the view, many of them close together. Few and large they are flakes of paint.
        level = np.exp2(np.floor(finer) + step)
        share = np.abs(1.0 - step - (finer - np.floor(finer)))
        dash += share * noise_at(np.column_stack([lying[:, 0] / (0.75 * level), lying[:, 1] / (0.4 * level) + 1.3 * arc, np.full(len(lying), 5.0)]), 15)
    bent = 2.0 * ripple * (0.35 + 0.65 * calm)
    at_r = np.clip(np.round(r + bent * high / 150.0).astype(np.int64), 0, tall - 1)
    at_c = np.clip(np.round(c + bent * high / 90.0).astype(np.int64), 0, wide - 1)
    off = held[at_r, at_c] < 0.02  # past the shore: from where it is
    at_r[off], at_c[off] = r[off], c[off]
    soft = picture[at_r, at_c] / np.maximum(held[at_r, at_c], 1e-6)[:, None]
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
    path = np.exp(-(beside / (0.05 + 0.08 * faced)) ** 2) * float(_eased(0.0, 0.03, toward[2])) * (1.0 - float(_eased(0.45, 0.8, toward[2])))
    path *= math.hypot(float(toward[0]), float(toward[1]))
    # They lie thick in some places and thin in others: strewn evenly they are noise.
    swarm = 0.45 + 0.55 * _eased(0.42, 0.58, noise_at(np.column_stack([lying / (0.09 * float(np.median(far)) + 0.6) * (0.4, 1.0), np.full(len(lying), 6.0)]), 16))
    light += path * (calm * _eased(0.64 - 0.12 * swarm, 0.74 - 0.12 * swarm, dash) * _eased(0.3, 0.55, crest) + 0.45 * (1.0 - calm) * (0.6 + 0.8 * crest) + 0.05 * (0.4 + 1.2 * crest))
    # Gold, and no brighter than the picture can show: beyond that a spark is white, and a fleck of paint.
    gold = sun * min(1.1, 1.15 / max(float(np.max(sun)), 1e-6))
    sparks = (0.9, 1.0, 1.0) + np.maximum(sunny, path)[:, None] * (gold - (0.9, 1.0, 1.0))
    share, soft, light, sparks = share[own][:, None], soft[own], light[own][:, None], sparks[own]
    # As a painter mixes it: what is mirrored has more colour than the thing itself, or stone over blue water is grey mud.
    soft = np.maximum(soft + 0.3 * (soft - soft.mean(axis=1, keepdims=True)), 0.0)
    # Glare lies in dashes on it as the sparks do: whole, it is a hole in the water.
    glare = np.clip(1.6 * (soft.mean(axis=1) - 0.45), 0.0, 1.0) * (calm * _eased(0.06, 0.2, faced) * (1.0 - _eased(0.5, 0.64, dash)))[own]
    soft *= 1.0 - 0.65 * glare[:, None]
    # A bright sky shows in water far more than a dark rock does at the same slant: what it mirrors is added to what it is.
    strong = np.sqrt(np.clip((soft.mean(axis=1) + 0.02) / (colours.mean(axis=1) + 0.02), 1.0, 9.0))[:, None]
    share = share * strong / (share * strong + 1.0 - share)
    thrown = np.array([float(cast(Any, entry.owner).get(_MIRROR, 1.0)) for entry in sight.parts])
    share *= thrown[sight.part[rows, columns]][:, None]
    # Looked down into, it tints what it mirrors a little; far off it is all sky. More of a tint is paint, not water.
    hue = colours / np.maximum(colours.max(axis=1, keepdims=True), 1e-6)
    tint = 1.0 - (0.14 * _eased(0.06, 0.34, faced)[own])[:, None] * (1.0 - hue)
    return colours + share * (soft * (0.9, 0.96, 1.0) * tint - colours) + light * (sparks - 0.5 * colours)


def _drawn_out(picture: Picture, reach: int, axis: int) -> Picture:
    """The mean of each pixel and ``reach`` more on both its sides, down (0) or across (1)."""
    lines = np.moveaxis(picture, axis, 0)
    padded = np.concatenate([np.zeros((reach + 1, *lines.shape[1:]), dtype=np.float64), lines, np.zeros((reach, *lines.shape[1:]), dtype=np.float64)])
    summed = np.cumsum(padded, axis=0)
    return np.moveaxis(((summed[2 * reach + 1:] - summed[:-2 * reach - 1]) / (2 * reach + 1)).astype(np.float32), 0, axis)


def _mirror(sight: Sight, top: Picture, rows: Any, columns: Any, places: Floats, way: Floats, far: Floats) -> Floats:
    """What still water mirrors at pixels."""
    view = sight.view
    back = way * (1.0, 1.0, -1.0)
    back[:, 2] = np.maximum(back[:, 2], 0.004)
    back /= np.linalg.norm(back, axis=1)[:, None]
    sky = sky_at(back)
    found = linear(np.broadcast_to((0.62, 0.8, 0.93), (len(places), 3)).copy() if sky is None else sky)
    depth, height, width = sight.depth, view.height, view.width
    open_ = np.arange(len(places))
    reach = 0.02 * far + 0.05
    for _step in range(92):
        if not len(open_):
            break
        spots, deep = view.project(places[open_] + back[open_] * reach[open_, None])
        c, r = np.floor(spots[:, 0]), np.floor(spots[:, 1])
        within = np.isfinite(c) & np.isfinite(r) & (c >= 0) & (c < width) & (r >= 0) & (r < height) & (deep > 0.0)
        open_, c, r, deep = open_[within], c[within].astype(np.int64), r[within].astype(np.int64), deep[within]
        behind_by = deep - depth[r, c]
        met = (behind_by > 0.0) & (behind_by < 0.35 * reach[open_] + 0.02 * deep) & ~((rows[open_] == r) & (columns[open_] == c))
        found[open_[met]] = top[r[met], c[met], :3]
        open_ = open_[~met]
        reach[open_] *= 1.1
    return found
