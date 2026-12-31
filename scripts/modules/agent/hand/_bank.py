# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
The step of ``agent.hand.do`` that gives a water a bank.

A ground is made of squares two or three metres wide, so where it goes into a river there is a smooth slope of mud and nothing else.
A bank is a narrow strip as fine as the picture shows, laid on the ground along the shore: bars of gravel that run out flat under the
water in the inner bends, bare earth in the outer ones, pebbles of three sizes, and at both its sides the ground's own colour.
"""

from __future__ import annotations

__all__ = ("bank",)

import math
from typing import Any, cast

import bpy
import numpy as np
import numpy.typing as npt

from .._numbers import number, shown, whole
from ._coat import filled, let_through
from ._eyes import visible
from ._paint import in_pieces, noise_at, with_vertices
from ._picture import Paints, blurred, paints_of, texels
from ._water import BANK, WATER, as_lines, cut_at, flooded, in_world
from ._work import SHEER, Work, check_colour, linear, path_arg

Floats = npt.NDArray[np.float64]
Bools = npt.NDArray[np.bool_]
Ints = npt.NDArray[np.int64]

_MOST = 300_000  # vertices
_TILE = 8  # cells: how many are looked at at once whether they are near the shore
_SLOPE = 0.11  # how steep a bar runs into the water
#: Pebbles: how wide the places are that hold one each (in shares of the bank's width), what share of the places has one, and how high it is for its width.
_PEBBLES = ((0.30, 0.10, 0.34), (0.115, 0.42, 0.42), (0.05, 0.75, 0.5))


def bank(work: Work, *, water: str | None = None, on: str | None = None, width: float = 2.5, bars: float = 0.4, stones: float = 0.6, vary: float = 0.5,
         colour: object = "#bfac92", earth: object = "#86684a", area: object = None, name: str = "Bank", seed: int = 0) -> dict[str, Any]:
    """Lay a bank along the shore of a water, where the view shows it."""
    wet_one = _water_of(work, water)
    wide = number(width, "width", low=1e-3, high=1e3)
    much, strewn = number(bars, "bars", low=0.0, high=1.0), number(stones, "stones", low=0.0, high=1.0)
    uneven = number(vary, "vary", low=0.0, high=1.0)
    chance = whole(seed, "seed", low=0, high=10**6)
    if not isinstance(cast(object, name), str) or not name:
        raise TypeError(f"name must be a name, not {shown(name)}")
    grey, brown = linear(check_colour(colour, "colour")), linear(check_colour(earth, "earth"))
    outline = None if area is None else path_arg(area, "area", 3)[:, :2]
    corners = np.array([v.co[:] for v in cast(bpy.types.Mesh, wet_one.data).vertices], dtype=np.float64)
    corners = corners @ np.array(cast(Any, wet_one.matrix_world))[:3, :3].T + np.array(cast(Any, wet_one.matrix_world))[:3, 3]
    level = float(corners[:, 2].max())
    ground = _ground_of(work, on, corners, wet_one)
    land = in_world(ground)
    low, high = corners[:, :2].min(axis=0) - 4.0 * wide, corners[:, :2].max(axis=0) + 4.0 * wide
    low, high = np.maximum(low, land.positions[:, :2].min(axis=0)), np.minimum(high, land.positions[:, :2].max(axis=0))
    wet, _bed = flooded(land, low, high, level, corners[:, :2].mean(axis=0))
    lines = cut_at(land, level)
    if len(lines):
        # Those of this water, and not of a puddle beside it.
        middles = 0.5 * (lines[:, 0, :2] + lines[:, 1, :2])
        lines = lines[_looked_up(blurred(wet.astype(np.float64), 1), low, high, middles) > 0.0]
    if not len(lines):
        raise ValueError(f"water: {wet_one.name!r} has no shore on {ground.name!r}")
    shore = as_lines(lines)
    # Gravel lies in the inner bends, where the land goes out into the water, and here and there besides.
    open_ = _spread(wet, 5.0 * wide, low, high)

    def scored(at: Floats) -> Floats:
        return 2.2 * _looked_up(open_, low, high, at) + noise_at(np.column_stack([at, np.zeros(len(at))]) / (9.0 * wide), chance)

    beside = scored(0.5 * (lines[:, 0, :2] + lines[:, 1, :2]))
    least = float(np.quantile(beside, 1.0 - much)) if 0.0 < much < 1.0 else (-1e3 if much >= 1.0 else 1e3)

    def barred(at: Floats) -> Floats:
        return _eased(least - 0.12, least + 0.12, scored(at))

    spots, faces, each = _grid(work, shore, land, low, high, level, wide, outline, barred)
    if not len(spots):
        raise ValueError("the view shows no shore of that water" + ("" if outline is None else " inside 'area'"))

    top = float(land.positions[:, 2].max()) + 1.0
    triangle, away = land.cast(np.column_stack([spots, np.full(len(spots), top)]), np.broadcast_to((0.0, 0.0, -1.0), (len(spots), 3)))
    under = top - away
    on_ground = np.isfinite(under)
    under = np.where(on_ground, under, level)
    flat = np.column_stack([spots, np.zeros(len(spots))])
    near = shore.nearest(np.column_stack([spots, np.full(len(spots), level)]))
    out = np.where(under > level, 1.0, -1.0) * near.distance / wide  # in widths of the bank: over the land, and out into the water below 0

    bar = barred(spots)
    rough = noise_at(flat / (0.7 * wide), chance + 1) - 0.5
    fine = noise_at(flat / (0.16 * wide), chance + 2) - 0.5
    shelf = level + _SLOPE * wide * (out + 1.0 * bar + 0.5 * rough) - (1.0 - bar) * 1.2 * wide
    reach = 2.0 + 1.6 * rough
    shelf -= 0.9 * wide * np.maximum(-out - reach, 0.0)
    height = np.maximum(under, shelf)
    # Where the land is steep, earth has come down in clods.
    height += wide * (0.018 + 0.05 * (1.0 - bar) * _eased(-0.4, 0.3, out) * (0.5 + rough) + 0.02 * fine)

    # A strip as wide everywhere is a hem: here it is broad, and there the grass runs down to the water.
    broad = noise_at(flat / (4.5 * wide), chance + 3) - 0.5
    inner = np.maximum(1.0 + 0.7 * rough + 0.25 * fine + uneven * (4.2 * broad - 0.15), -0.1)
    outer = 4.2 + 0.8 * rough
    edge = _eased(inner, inner - 0.45, out) * _eased(outer, outer - 0.5, -out)
    # Pebbles lie in groups, and those one sees lie dry: under water they are specks.
    groups = 1.0 - uneven * (1.0 - _eased(0.42, 0.6, noise_at(flat / (1.3 * wide), chance + 4)))
    pebbles, tone, own = _pebbled(spots, wide, chance, strewn * (0.35 + 0.65 * bar) * edge * groups * _eased(-0.5, -0.1, out))
    height += pebbles
    height = height * edge + (under - 0.05 * wide) * (1.0 - edge)

    colours = _coloured(grey, brown, bar, rough, fine, flat / wide, tone, own, chance)
    ground_own, through = _ground_look(ground, triangle, np.column_stack([spots, under]))
    ground_own = linear(ground_own)
    # Its colour goes over into the ground's before it ends, or it is a ribbon on the grass.
    mixed = _eased(inner - 0.05, inner - 0.75, out + 0.35 * fine)[:, None] * np.where(own, 1.0, 0.85 + 0.15 * bar)[:, None]
    mixed = np.where((own & (edge > 0.5))[:, None], np.maximum(mixed, 0.75), mixed)
    colours = ground_own + mixed * (colours - ground_own)

    seen = (height > under - 0.04 * wide) & on_ground
    faces = faces[seen[faces].any(axis=1) & on_ground[faces].all(axis=1)]
    kept, faces = np.unique(faces, return_inverse=True)
    if not len(kept):
        raise ValueError("nothing of a bank would show there")
    points = np.column_stack([spots, height])[kept]
    middle = 0.5 * (points.min(axis=0) + points.max(axis=0))
    obj = _object(work, name, points - middle, faces.reshape(-1, 4), middle, colours[kept])
    # Where it goes over into the ground it is lit as that is: ground that is grass has the sun shining into it.
    most = float(through[kept].max())
    obj[BANK] = most if most > 0.0 else 1.0
    if most > 0.0:
        let_through(obj.data, through[kept] * (1.0 - mixed[kept, 0]))
    return {"made": obj.name, "along": wet_one.name, "on": ground.name, "faces": len(faces) // 4 if faces.ndim == 1 else len(faces),
            "cell": float(f"{each:.3g}"), "bars": round(float(bar[np.abs(out) < 0.35].mean()) if (np.abs(out) < 0.35).any() else 0.0, 2)}


def _eased(low: Any, high: Any, x: Any) -> Any:
    t = np.clip((x - low) / (high - low), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _water_of(work: Work, named: str | None) -> bpy.types.Object:
    if named is not None:
        obj = work.named(named)
        if WATER not in obj:
            raise ValueError(f"water: {named!r} was not made by the step 'water'")
        return obj
    found = [obj for obj in visible() if WATER in obj]
    if len(found) != 1:
        raise ValueError("water: there is none yet; make it with the step 'water' first" if not found else
                         f"water: name one of {', '.join(repr(obj.name) for obj in found)}")
    return found[0]


def _ground_of(work: Work, named: str | None, corners: Floats, wet: bpy.types.Object) -> bpy.types.Object:
    """What the water lies in: as named, else the widest thing that reaches from under it to over it."""
    if named is not None:
        obj = work.named(named)
        if obj.type != 'MESH':
            raise ValueError(f"on: {named!r} is no mesh")
        return obj
    best: tuple[float, bpy.types.Object] | None = None
    level = float(corners[:, 2].max())
    for obj in visible():
        if obj.type != 'MESH' or obj == wet or WATER in obj or BANK in obj:
            continue
        box = np.array(obj.bound_box, dtype=np.float64) @ np.array(cast(Any, obj.matrix_world))[:3, :3].T + np.array(cast(Any, obj.matrix_world))[:3, 3]
        low, high = box.min(axis=0), box.max(axis=0)
        across = np.minimum(high, corners.max(axis=0))[:2] - np.maximum(low, corners.min(axis=0))[:2]
        if low[2] < level < high[2] and (across > 0.0).all() and (best is None or float(np.prod(high[:2] - low[:2])) > best[0]):
            best = float(np.prod(high[:2] - low[:2])), obj
    if best is None:
        raise ValueError("on: name the ground that the water lies in")
    return best[1]


def _looked_up(values: Floats, low: Floats, high: Floats, spots: Floats) -> Floats:
    """The values of a grid of cells over a box, at places in it."""
    tall, wide = values.shape
    at = (spots - low) / (high - low) * (wide, tall) - 0.5
    x, y = np.clip(at[:, 0], 0.0, wide - 1.001), np.clip(at[:, 1], 0.0, tall - 1.001)
    c, r = x.astype(np.int64), y.astype(np.int64)
    fx, fy = x - c, y - r
    return (values[r, c] * (1.0 - fx) + values[r, c + 1] * fx) * (1.0 - fy) + (values[r + 1, c] * (1.0 - fx) + values[r + 1, c + 1] * fx) * fy


def _spread(wet: Bools, reach: float, low: Floats, high: Floats) -> Floats:
    """What share of the land about each cell is water, ``reach`` metres round it."""
    cells = max(1, round(reach / float((high - low)[0]) * wet.shape[1]))
    return blurred(blurred(wet.astype(np.float64), cells), max(1, cells // 2))


def _grid(work: Work, shore: Any, land: Any, low: Floats, high: Floats, level: float, wide: float, outline: Floats | None, barred: Any) -> tuple[Floats, Ints, float]:
    """The places of a net along the shore where the view shows it, its squares, and how wide the finest of them are: about as wide as a pixel is
    there, so finer near the eye than far from it."""
    view = work.view
    # Large tiles first, then each cut in four until its cells are as fine as the picture shows them.
    step = 2.0 * wide
    first = np.floor(low / step).astype(np.int64)
    count = np.ceil(high / step).astype(np.int64) - first
    tiles = np.stack(np.meshgrid(np.arange(count[0]), np.arange(count[1])), axis=-1).reshape(-1, 2) + first
    top = float(land.positions[:, 2].max()) + 1.0

    def shows(some: Ints, step: float) -> tuple[Bools, Floats]:
        middles = np.column_stack([(some + 0.5) * step, np.full(len(some), level)])
        near = shore.nearest(middles, reach=4.6 * wide + step)
        spots, deep = view.project(middles)
        around = 0.02 * max(view.width, view.height) + step / np.maximum(view.pixel_size(1.0) * np.maximum(deep, 1e-3) if view.perspective else view.pixel_size(1.0), 1e-9)
        good = (near.triangle >= 0) & np.isfinite(spots).all(axis=1) & (deep > 0.0)
        good &= (spots[:, 0] > -around) & (spots[:, 1] > -around) & (spots[:, 0] < view.width + around) & (spots[:, 1] < view.height + around)
        if outline is not None:
            good &= _inside(spots, outline)
        # Under water there is a bank only where gravel lies.
        at = np.flatnonzero(good)
        _hit, away = land.cast(np.column_stack([middles[at, :2], np.full(len(at), top)]), np.broadcast_to((0.0, 0.0, -1.0), (len(at), 3)))
        out = np.where(top - away > level, 1.0, -1.0) * near.distance[at]
        good[at] = (out < 1.5 * wide + step) & (out > -(0.8 + 3.7 * barred(middles[at, :2])) * wide - step)
        return good, deep

    good, deep = shows(tiles, step)
    tiles, deep = tiles[good], deep[good]
    if not len(tiles):
        return np.zeros((0, 2)), np.zeros((0, 4), dtype=np.int64), step
    fine = np.maximum(0.75 * view.pixel_size(1.0) * (deep if view.perspective else np.ones(len(deep))), wide / 80.0)
    # No more of it than a mesh may have.
    fine *= max(1.0, math.sqrt(float((step ** 2 / fine ** 2).sum()) * 0.55 / _MOST))
    places: list[Floats] = []
    squares: list[Ints] = []
    each, begun = step / _TILE, 0
    while len(tiles):
        done = (each <= 1.42 * fine) | (each < wide / 90.0)
        if done.any():
            inner = np.stack(np.meshgrid(np.arange(_TILE), np.arange(_TILE)), axis=-1).reshape(-1, 2)
            corners = (tiles[done][:, None] * _TILE + inner[None]).reshape(-1, 2)[:, None] + np.array(((0, 0), (1, 0), (1, 1), (0, 1)))
            least = corners.reshape(-1, 2).min(axis=0)
            line = int(corners[..., 0].max() - least[0]) + 2
            names, faces = np.unique((corners[..., 1] - least[1]) * line + corners[..., 0] - least[0], return_inverse=True)
            places.append(np.column_stack([names % line + least[0], names // line + least[1]]) * each)
            squares.append(faces.reshape(-1, 4) + begun)
            begun += len(names)
        tiles, fine = tiles[~done], fine[~done]
        tiles = (2 * tiles[:, None] + np.array(((0, 0), (1, 0), (0, 1), (1, 1)))).reshape(-1, 2)
        fine, step = np.repeat(fine, 4), 0.5 * step
        if len(tiles):
            good, _deep = shows(tiles, step)
            tiles, fine, each = tiles[good], fine[good], 0.5 * each
    return np.concatenate(places), np.concatenate(squares), each


def _inside(spots: Floats, outline: Floats) -> Bools:
    x, y = spots[:, 0], spots[:, 1]
    out = np.zeros(len(spots), dtype=np.bool_)
    for (ax, ay), (bx, by) in zip(outline, np.roll(outline, -1, axis=0), strict=True):
        with np.errstate(divide="ignore", invalid="ignore"):
            out ^= ((ay > y) != (by > y)) & (x < (bx - ax) * (y - ay) / (by - ay) + ax)
    return out


def _dice(cells: Ints, seed: int) -> Floats:
    """Six even random numbers for each place of a net, always the same ones for one place."""
    x, y = cells[..., 0].astype(np.uint64), cells[..., 1].astype(np.uint64)
    out = np.empty((*cells.shape[:-1], 6))
    with np.errstate(over="ignore"):
        for k in range(6):
            value = x * np.uint64(0x9E3779B97F4A7C15) ^ (y * np.uint64(0xC2B2AE3D27D4EB4F) + np.uint64(0x165667B19E3779F9 + 7919 * (seed + 1) * (k + 1)))
            value ^= value >> np.uint64(31)
            value *= np.uint64(0xD6E8FEB86659FD93)
            value ^= value >> np.uint64(29)
            value *= np.uint64(0xA0761D6478BD642F)
            value ^= value >> np.uint64(32)
            out[..., k] = (value >> np.uint64(11)).astype(np.float64) * 2.0 ** -53
    return out


def _pebbled(spots: Floats, wide: float, seed: int, much: Floats) -> tuple[Floats, Floats, Bools]:
    """How high pebbles stand at places (metres), a number from 0 to 1 that is the same all over one, and where there are any.
    ``much``: how thick they lie, 0 to 1."""
    height, tone, own = np.zeros(len(spots)), np.zeros(len(spots)), np.zeros(len(spots), dtype=np.bool_)
    for layer, (size, share, tall) in enumerate(_PEBBLES):
        cell = size * wide

        def part(here: slice, layer: int = layer, cell: float = cell, share: float = share, tall: float = tall) -> None:
            some, thick = spots[here], much[here]
            home = np.floor(some / cell).astype(np.int64)
            best, which = np.zeros(len(some)), np.zeros(len(some))
            for x in (-1, 0, 1):
                for y in (-1, 0, 1):
                    place = home + (x, y)
                    dice = _dice(place, seed + 101 * layer)
                    middle = (place + 0.15 + 0.7 * dice[:, :2]) * cell
                    turn = math.pi * dice[:, 2]
                    off = some - middle
                    along, across = np.cos(turn) * off[:, 0] + np.sin(turn) * off[:, 1], np.cos(turn) * off[:, 1] - np.sin(turn) * off[:, 0]
                    radius = cell * (0.3 + 0.34 * dice[:, 3])
                    # Rounded blocks and no balls: flat on top, steep at their sides, longer than wide.
                    inside = 1.0 - (np.abs(along) / radius) ** 2.6 - (np.abs(across) / (radius * (0.6 + 0.3 * dice[:, 4]))) ** 2.6
                    rise = tall * radius * np.clip(inside, 0.0, 1.0) ** 0.42 * (dice[:, 5] < share * thick * 1.6)
                    more = rise > best
                    best[more], which[more] = rise[more], (7.31 * dice[more, 0] + 3.77 * dice[more, 3]) % 1.0
            on_top = best > height[here]
            height[here] = np.where(on_top, best, height[here])
            tone[here] = np.where(on_top, which, tone[here])
            own[here] |= best > 0.0

        _ = in_pieces(len(spots), part, 60_000)
    return height, tone, own


def _coloured(grey: Floats, brown: Floats, bar: Floats, rough: Floats, fine: Floats, flat: Floats, tone: Floats, own: Bools, seed: int) -> Floats:
    """The colours of earth, sand and pebbles, linear."""
    sand = 0.5 * grey + 0.5 * brown * 1.35
    under = brown + bar[:, None] * (sand - brown)
    grain = noise_at(flat / 0.045, seed + 6) - 0.5
    under = under * np.exp2(0.8 * rough + 0.7 * fine + 0.9 * grain)[:, None]
    # Each pebble has a colour of its own: grey ones, warm ones, a few pale and a few dark.
    warm = np.array((1.16, 1.0, 0.82))
    light = np.exp2(1.5 * (tone - 0.5) + 0.9 * (tone > 0.92))
    hue = np.where((np.modf(tone * 17.0)[0] < 0.42)[:, None], warm, (0.95, 1.0, 1.07))
    stone = grey * light[:, None] * hue * np.exp2(0.35 * grain)[:, None]
    # Between them it is dark.
    return np.clip(np.where(own[:, None], stone, under * (0.82 + 0.12 * (1.0 - bar))[:, None]), 0.0, 1.0)


def _ground_look(ground: bpy.types.Object, triangle: Ints, places: Floats) -> tuple[Floats, Floats]:
    """The ground's own colours at places on its triangles, as displayed, and how many metres deep the sun shines into it there."""
    evaluated = ground.evaluated_get(bpy.context.evaluated_depsgraph_get())
    mesh = evaluated.to_mesh()
    out, deep = np.full((len(places), 3), 0.5), np.zeros(len(places))
    try:
        assert mesh is not None
        mesh.calc_loop_triangles()

        def read(items: Any, prop: str, kind: Any, width: int) -> Any:
            found = np.empty(len(items) * width, dtype=kind)
            items.foreach_get(prop, found)
            return found.reshape(-1, width)

        hit = np.maximum(triangle, 0)
        loops, verts = read(mesh.loop_triangles, "loops", np.int32, 3)[hit], read(mesh.loop_triangles, "vertices", np.int32, 3)[hit]
        slots = read(mesh.polygons, "material_index", np.int32, 1)[read(mesh.loop_triangles, "polygon_index", np.int32, 1)[hit, 0], 0]
        matrix = np.array(cast(Any, ground.matrix_world), dtype=np.float64)
        points = read(mesh.vertices, "co", np.float32, 3).astype(np.float64)[verts] @ matrix[:3, :3].T + matrix[:3, 3]
        # Seen from above.
        a, b, c, p = points[:, 0, :2], points[:, 1, :2], points[:, 2, :2], places[:, :2]
        size = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
        size = np.where(np.abs(size) < 1e-12, 1.0, size)
        second = ((p[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (p[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])) / size
        third = ((b[:, 0] - a[:, 0]) * (p[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (p[:, 0] - a[:, 0])) / size
        shares = np.column_stack([1.0 - second - third, second, third])
        sheer = cast(Any, mesh.attributes.get(SHEER))
        if sheer is not None and sheer.domain == 'POINT' and sheer.data_type == 'FLOAT':
            deep = np.einsum("nk,nk->n", shares, read(sheer.data, "value", np.float32, 1)[verts, 0]) * abs(float(np.linalg.det(matrix[:3, :3]))) ** (1.0 / 3.0)
        paints = [paints_of(material) for material in mesh.materials] or [Paints()]
        for slot in np.unique(slots).tolist():
            here, paint = slots == slot, paints[min(slot, len(paints) - 1)]
            out[here] = paint.colour
            if paint.image is not None:
                layer = mesh.uv_layers.get(paint.uv_map) if paint.uv_map else next((entry for entry in mesh.uv_layers if entry.active_render), None)
                if layer is not None:
                    uv = np.einsum("nk,nkj->nj", shares[here], read(layer.uv, "vector", np.float32, 2)[loops[here]])
                    found = texels(paint.image, uv)
                    out[here] = out[here] if found is None else found
            elif paint.attribute is not None:
                kept = cast(Any, mesh.color_attributes.get(paint.attribute) if paint.attribute else mesh.color_attributes.active_color)
                if kept is not None:
                    values = read(kept.data, "color_srgb", np.float32, 4)[..., :3]
                    out[here] = np.einsum("nk,nkj->nj", shares[here], values[(loops if kept.domain == 'CORNER' else verts)[here]])
    finally:
        evaluated.to_mesh_clear()
    return np.clip(out, 0.0, 1.0), np.maximum(deep, 0.0)


def _object(work: Work, name: str, points: Floats, faces: Ints, middle: Floats, colours: Floats) -> bpy.types.Object:
    count = len(faces)
    mesh = filled(name, points, faces.ravel(), 4 * np.arange(count, dtype=np.int64), np.ones(count, dtype=np.bool_), np.zeros(count, dtype=np.int64))
    obj = bpy.data.objects.new(name, mesh)
    obj.location = middle.tolist()
    collection = bpy.context.collection
    assert collection is not None
    collection.objects.link(obj)
    bpy.context.view_layer.update()
    _ = work.made(obj)
    from ._picture import encoded

    shown_ = encoded(colours)
    named = with_vertices(work, obj, [Paints(colour=shown_.mean(axis=0))])
    layer = cast(Any, mesh.color_attributes[named])
    values = np.ones((len(points), 4), dtype=np.float32)
    values[:, :3] = shown_
    layer.data.foreach_set("color_srgb", values.ravel())
    return obj
