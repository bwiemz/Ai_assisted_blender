# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
The step of ``agent.hand.do`` that says what things are made of: skin, cloth, silk, leather, metal, gem, hair, sheer.

An anime game's character is lit by hand as much as by its shader. Its pictures have the corners darkened, the hems
lightened and a metal's gleam painted in; its shadows are of another colour on skin than on cloth, and its outlines a
dark shade of what they go round. This paints and sets all of that for a thing at once, on the colours it has:

- into its colours: corners (rays, against everything near), light from above, edges, and what the material shows;
- into a picture of masks (``agent.toon``'s ``ilm``): where it shines, and where shadow comes early;
- into its toon look: the shadow's tint, the outline's colour, how soft and how large the shine is.
"""

from __future__ import annotations

__all__ = ("KINDS", "finish")

import math
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
from typing import Any, cast, final

import _agent
import bmesh
import bpy
import numpy as np
import numpy.typing as npt

from .._links import components
from .._nearest import Surface
from .._numbers import number, shown
from ..schema import suggest
from ._cel import LINE, look_again, one_picture
from ._eyes import own_faces, things, visible
from ._paint import bleed, in_pieces, new_image, noise_at, picture_size, used_elsewhere
from ._picture import encoded, paints_of
from ._pixels import PAINTED, read_part, write_part
from ._relief import chipped
from ._sun import light_of
from ._work import (
    CAST_ON,
    FACET,
    FINISHED,
    FLOW,
    HEWN,
    THROUGH,
    THROWS,
    Work,
    box_of,
    check_colour,
    linear,
)

Floats = npt.NDArray[np.float64]
Floats32 = npt.NDArray[np.float32]
Bools = npt.NDArray[np.bool_]

_RAYS = 16  # to each place, to find how much is in its way
_MOST = 3_000_000  # triangles that can be in the way
#: The object's property that says it was finished: once is enough for the corners.


@dataclass(frozen=True)
class _Kind:
    """How a material takes the light. Colours are linear, times the thing's own."""

    shadow: tuple[float, float, float]
    corner: tuple[float, float, float]
    #: How strongly edges are lightened, and how much of white is in that.
    edge: float = 0.25
    white: float = 0.35
    #: Whether its sharp edges are lightened too, or only its open ends.
    ridges: bool = True
    #: How strong its shine is, and how large (``agent.toon``'s ``specular_size``).
    shine: float = 0.0
    size: float = 0.03
    soft: float = 0.03
    rim: float = 0.0
    metal: float = 0.0
    #: How thick its outline is, of what a figure's would be: a landscape has none.
    line: float = 1.0
    #: How much of its small folds the border of its shade leaves out.
    even: float = 0.0
    #: How much the shadows of other things show on it: cloth and hair are shaded by their own form, or a costume is all blots.
    cast_on: float = 1.0


KINDS: dict[str, _Kind] = {
    "SKIN": _Kind((0.86, 0.6, 0.57), (0.88, 0.62, 0.58), edge=0.0, soft=0.05),
    "CLOTH": _Kind((0.58, 0.54, 0.74), (0.62, 0.55, 0.74), edge=0.3, ridges=False, even=0.7, cast_on=0.3),
    "SILK": _Kind((0.55, 0.5, 0.74), (0.6, 0.5, 0.74), edge=0.35, ridges=False, shine=0.3, size=0.1, soft=0.08, rim=0.15, even=0.7, cast_on=0.3),
    "LEATHER": _Kind((0.5, 0.42, 0.52), (0.5, 0.4, 0.48), edge=0.45, shine=0.2, size=0.035, even=0.5, cast_on=0.6),
    "METAL": _Kind((0.62, 0.47, 0.5), (0.5, 0.36, 0.36), edge=0.8, white=0.75, shine=0.8, size=0.03, metal=1.0, cast_on=0.5),
    "GEM": _Kind((0.7, 0.62, 0.8), (0.55, 0.45, 0.65), edge=0.5, white=0.7, shine=1.0, size=0.02),
    "HAIR": _Kind((0.6, 0.5, 0.7), (0.6, 0.48, 0.68), edge=0.0, soft=0.04, line=0.6, cast_on=0.25),
    "ROCK": _Kind((0.42, 0.45, 0.66), (0.5, 0.46, 0.6), edge=0.6, white=0.25, soft=0.05, line=0.0),
    # What shines of itself, and falling water, spray and mist: no shade on it.
    "GLOW": _Kind((1.0, 1.0, 1.0), (1.0, 1.0, 1.0), edge=0.0, line=0.0),
    "SHEER": _Kind((0.68, 0.55, 0.66), (0.6, 0.5, 0.62), edge=0.0, shine=0.12, size=0.12, soft=0.06),
}
#: A polished metal's bands: how far along each is, and what it is of the metal's own colour (below 1), or of white (above).
_BANDS = np.array(((0.0, 0.42), (0.2, 0.5), (0.24, 0.72), (0.44, 0.8), (0.48, 1.0), (0.64, 1.06), (0.66, 1.62), (0.73, 1.7), (0.75, 1.1),
                   (0.9, 0.96), (0.93, 1.3), (1.0, 1.35)))
#: How wide a tooth of the light on hair is, of the head's radius.
_TOOTH = 0.095


# -- The thing, laid out in its picture -----------------------------------------------------------


@dataclass(eq=False)
class _Laid:
    """A thing's surface at the texels of its picture."""

    obj: bpy.types.Object
    uv_map: str
    size: int
    texels: npt.NDArray[np.int64]
    places: Floats
    normals: Floats


def _calmed(mesh: bpy.types.Mesh, verts: npt.NDArray[np.int32], normals: Floats32, times: int) -> Floats32:
    """Corners' normals, evened out along what is smooth: a band of light on polished metal has a clean border, and faces that turn
    by a degree more or less than their neighbours would tear it. Nothing goes across a sharp edge, where normals are not shared."""
    keys = np.column_stack([verts.astype(np.int64), np.round(normals * 512.0).astype(np.int64)])
    _groups, first, group = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    group = group.ravel()
    starts, totals = np.empty(len(mesh.polygons), dtype=np.int32), np.empty(len(mesh.polygons), dtype=np.int32)
    mesh.polygons.foreach_get("loop_start", cast(Any, starts))
    mesh.polygons.foreach_get("loop_total", cast(Any, totals))
    after = np.arange(len(verts)) + 1
    after[starts + totals - 1] = starts  # the next corner of the same face
    one, two = group, group[after]
    own = normals[first].astype(np.float64)
    count = np.maximum(np.bincount(one, minlength=len(own)) + np.bincount(two, minlength=len(own)), 1)[:, None]
    for _ in range(times):
        beside = np.column_stack([np.bincount(one, own[two, k], len(own)) + np.bincount(two, own[one, k], len(own)) for k in range(3)]) / count
        own = 0.5 * own + 0.5 * beside
        own /= np.maximum(np.linalg.norm(own, axis=1), 1e-9)[:, None]
    return own[group].astype(np.float32)


def _corners_of(obj: bpy.types.Object, mesh: bpy.types.Mesh, *, plain: bool = False, calm: int = 0) -> tuple[Floats32, Floats32]:
    """Every corner's place and normal, in the world."""
    matrix = np.array(cast(Any, obj.matrix_world), dtype=np.float64)
    verts = np.empty(len(mesh.loops), dtype=np.int32)
    mesh.loops.foreach_get("vertex_index", verts)
    co = np.empty(3 * len(mesh.vertices), dtype=np.float32)
    mesh.vertices.foreach_get("co", co)
    normals = np.empty(3 * len(mesh.loops), dtype=np.float32)
    if plain:
        own = np.empty(3 * len(mesh.vertices), dtype=np.float32)
        cast(Any, mesh.vertex_normals).foreach_get("vector", own)
        normals = own.reshape(-1, 3)[verts]
    else:
        mesh.corner_normals.foreach_get("vector", normals)
    if calm:
        normals = _calmed(mesh, verts, normals.reshape(-1, 3), calm).ravel()
    places = (co.reshape(-1, 3) @ matrix[:3, :3].T + matrix[:3, 3])[verts]
    return places.astype(np.float32), (normals.reshape(-1, 3) @ np.linalg.pinv(matrix[:3, :3])).astype(np.float32)


def _laid(obj: bpy.types.Object, uv_map: str, size: int, *, plain: bool = False, calm: int = 0) -> _Laid:
    """``plain``: with the normals of its form, not those it is shaded by; ``calm``: how many times these are evened out."""
    mesh = cast(bpy.types.Mesh, obj.data)
    places, normals = _corners_of(obj, mesh, plain=plain, calm=calm)
    raw, covers = _agent.uv_rasterize(mesh, uv_map, np.concatenate([places, normals], axis=1), 6, size, size, padding=1)
    texels = np.flatnonzero(np.frombuffer(covers, dtype=np.uint8))
    values = np.frombuffer(raw, dtype=np.float32).reshape(-1, 6)[texels].astype(np.float64)
    turned = values[:, 3:]
    turned /= np.sqrt(np.maximum(np.einsum("nk,nk->n", turned, turned), 1e-18))[:, None]
    return _Laid(obj, uv_map, size, texels, values[:, :3], turned)


def _solid(obj: bpy.types.Object, depsgraph: bpy.types.Depsgraph) -> Surface | None:
    """A thing's surface in its own space, without its outline and without the thickness of a sheet: from both, its own faces lie hidden."""
    from .. import toon

    outline = toon.outline_modifier(obj)
    others = [entry for entry in obj.modifiers if entry != outline and entry.show_viewport and entry.type != 'SOLIDIFY']
    if not others:
        return Surface.of(cast(bpy.types.Mesh, obj.data))
    evaluated = obj.evaluated_get(depsgraph)
    mesh = evaluated.to_mesh()
    try:
        if mesh is None or not len(mesh.polygons):
            return None
        own = Surface.of(mesh)
        return Surface(own.positions, own.triangles[own_faces(mesh, own.triangles)])
    finally:
        evaluated.to_mesh_clear()


def _near_by(found: list[bpy.types.Object], reach: float) -> Surface | None:
    """Everything that can be in the way of light to some things, as one surface in the world."""
    boxes = [box_of(obj) for obj in found]
    low, high = np.min([a for a, _b in boxes], axis=0) - reach, np.max([b for _a, b in boxes], axis=0) + reach
    depsgraph = bpy.context.evaluated_depsgraph_get()
    spots: list[Floats] = []
    triangles: list[npt.NDArray[np.int64]] = []
    count = total = 0
    for obj in dict.fromkeys([*found, *visible()]):
        if obj.type != 'MESH':
            continue
        a, b = box_of(obj)
        if (a > high).any() or (b < low).any():
            continue
        own = _solid(obj, depsgraph)
        if own is None or total + len(own.triangles) > _MOST:
            continue
        matrix = np.array(cast(Any, obj.matrix_world), dtype=np.float64)
        spots.append(own.positions @ matrix[:3, :3].T + matrix[:3, 3])
        triangles.append(own.triangles + count)
        count += len(own.positions)
        total += len(own.triangles)
    return Surface(np.concatenate(spots), np.concatenate(triangles)) if spots else None


def _is_open(obj: bpy.types.Object, share: float = 0.0) -> bool:
    """Whether more than a share of a thing's edges have a face on one side only."""
    mesh = cast(bpy.types.Mesh, obj.data)
    edges = np.empty(len(mesh.loops), dtype=np.int32)
    mesh.loops.foreach_get("edge_index", edges)
    return int((np.bincount(edges, minlength=len(mesh.edges)) == 1).sum()) > share * len(mesh.edges)


def _hidden(laid: _Laid, around: Surface, reach: float) -> Floats32:
    """How much of the light from all round is kept from each texel, 0 to 1, as a picture."""
    first = (np.arange(_RAYS) + 0.5) / _RAYS
    turn = np.arange(_RAYS) * math.pi * (3.0 - math.sqrt(5.0))
    wide = np.sqrt(first)
    local = np.column_stack([wide * np.cos(turn), wide * np.sin(turn), np.sqrt(1.0 - first)])
    n = laid.normals
    helper = np.where(np.abs(n[:, [0]]) < 0.9, [[1.0, 0.0, 0.0]], [[0.0, 1.0, 0.0]])
    tangent = np.cross(n, helper)
    tangent /= np.maximum(np.linalg.norm(tangent, axis=1), 1e-9)[:, None]
    other = np.cross(n, tangent)
    # Each texel its own turn of the same rays: the noise is then smoothed away.
    spin = np.random.default_rng(0).random(len(n)) * 2.0 * math.pi
    across, along = np.cos(spin)[:, None] * tangent + np.sin(spin)[:, None] * other, np.cos(spin)[:, None] * other - np.sin(spin)[:, None] * tangent
    kept = np.full(len(n), float(_RAYS), dtype=np.float32)
    for side in (1.0, -1.0) if _is_open(laid.obj) else (1.0,):  # a sheet is seen from the side that is not against anything
        met = np.zeros(len(n), dtype=np.float32)
        starts = laid.places + 0.012 * reach * side * n
        for ray in local:
            hit, _far = around.cast(starts, ray[0] * across + ray[1] * along + ray[2] * side * n, reach=reach)
            met += hit >= 0
        kept = np.minimum(kept, met)
    out = np.zeros(laid.size * laid.size, dtype=np.float32)
    share = np.zeros_like(out)
    out[laid.texels], share[laid.texels] = kept / _RAYS, 1.0
    out, share = out.reshape(laid.size, laid.size), share.reshape(laid.size, laid.size)
    for _round in range(3):
        for picture in (out, share):
            for axis in (0, 1):
                moved = np.moveaxis(picture, axis, 0)
                moved[1:-1] = 0.25 * moved[:-2] + 0.5 * moved[1:-1] + 0.25 * moved[2:]
    return (out / np.maximum(share, 1e-3)).astype(np.float32)


def _at(picture: Floats32, texels: npt.NDArray[np.int64], size: int) -> Floats:
    """A small picture's values at the texels of a larger one."""
    small = picture.shape[0]
    y, x = np.divmod(texels, size)
    a, b = (x + 0.5) * small / size - 0.5, (y + 0.5) * small / size - 0.5
    left, low = np.floor(a).astype(np.int64), np.floor(b).astype(np.int64)
    fx, fy = a - left, b - low
    out = np.zeros(len(texels))
    for right, up, share in ((0, 0, (1.0 - fx) * (1.0 - fy)), (1, 0, fx * (1.0 - fy)), (0, 1, (1.0 - fx) * fy), (1, 1, fx * fy)):
        out += share * picture[np.clip(low + up, 0, small - 1), np.clip(left + right, 0, small - 1)]
    return out


def _ends(obj: bpy.types.Object, *, ridges: bool, rock: bool = False, folds: bool = False) -> Surface | None:
    """A thing's open ends and (``ridges``) sharp edges, as triangles without width, to ask for the nearest of; None without any.

    ``rock``: shorter edges count too, and less sharp ones; ``folds``: the edges that are folded inward instead."""
    mesh = cast(bpy.types.Mesh, obj.data)
    matrix = np.array(cast(Any, obj.matrix_world), dtype=np.float64)
    co = np.empty(3 * len(mesh.vertices), dtype=np.float32)
    mesh.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3).astype(np.float64) @ matrix[:3, :3].T + matrix[:3, 3]
    ends = np.empty(2 * len(mesh.edges), dtype=np.int32)
    mesh.edges.foreach_get("vertices", ends)
    ends = ends.reshape(-1, 2)
    edges, faces = np.empty(len(mesh.loops), dtype=np.int32), np.repeat(np.arange(len(mesh.polygons)), [len(face.loop_indices) for face in mesh.polygons])
    mesh.loops.foreach_get("edge_index", edges)
    normals = np.empty(3 * len(mesh.polygons), dtype=np.float32)
    mesh.polygons.foreach_get("normal", normals)
    normals = normals.reshape(-1, 3).astype(np.float64)
    middles = np.empty(3 * len(mesh.polygons), dtype=np.float32)
    mesh.polygons.foreach_get("center", middles)
    middles = middles.reshape(-1, 3).astype(np.float64)
    met = np.bincount(edges, minlength=len(ends))
    order = np.argsort(edges, kind="stable")
    starts = np.concatenate(([0], np.cumsum(met)))[:-1]
    two = np.flatnonzero(met == 2)
    a, b = faces[order[starts[two]]], faces[order[starts[two] + 1]]
    bent = np.einsum("nk,nk->n", normals[a], normals[b]) < math.cos(math.radians(36.0 if rock else 38.0))
    ridge = (np.einsum("nk,nk->n", normals[a], middles[b] - middles[a]) < 0.0) != folds  # out, not a fold inward
    sharp = two[bent & ridge & ridges]
    if len(sharp):  # a rim, not the many short creases of a glove
        label = components(len(co), ends[sharp].astype(np.int64))[ends[sharp, 0]]
        lengths = np.linalg.norm(co[ends[sharp, 1]] - co[ends[sharp, 0]], axis=1)
        piece = components(len(co), ends.astype(np.int64))
        low, high = np.full((len(co), 3), np.inf), np.full((len(co), 3), -np.inf)
        np.minimum.at(low, piece, co)
        np.maximum.at(high, piece, co)
        big = np.linalg.norm(high - low, axis=1)[piece[ends[sharp, 0]]]
        sharp = sharp[np.bincount(label, lengths)[label] > (0.1 if rock else 0.6) * big]
    chosen = sharp if folds else np.concatenate([np.flatnonzero(met == 1), sharp])
    if not len(chosen):
        return None
    p, q = co[ends[chosen, 0]], co[ends[chosen, 1]]
    return Surface(np.concatenate([p, q]), np.column_stack([np.arange(len(p)), np.arange(len(p)) + len(p), np.arange(len(p)) + len(p)]))


# -- What a material shows ------------------------------------------------------------------------


def _eased(x: Any) -> Any:
    return x * x * (3.0 - 2.0 * x)


def _by_piece(laid: _Laid) -> tuple[Floats, Floats]:
    """
    For each texel of a thing that is several pieces in one, as the rings and stars of a costume are once joined: how high it lies
    on its own piece, aslant, about -0.5 to 0.5; and how much it lies in a large flat face of it, 0 to 1.
    """
    mesh = cast(bpy.types.Mesh, laid.obj.data)
    ends, verts = np.empty(2 * len(mesh.edges), dtype=np.int32), np.empty(len(mesh.loops), dtype=np.int32)
    mesh.edges.foreach_get("vertices", cast(Any, ends))
    mesh.loops.foreach_get("vertex_index", cast(Any, verts))
    _labels, piece = np.unique(components(len(mesh.vertices), ends.reshape(-1, 2).astype(np.int64)), return_inverse=True)
    raw, _covers = _agent.uv_rasterize(mesh, laid.uv_map, piece[verts].astype(np.float32)[:, None], 1, laid.size, laid.size, padding=1)
    own = np.rint(np.frombuffer(raw, dtype=np.float32)[laid.texels]).astype(np.int64)
    count = int(piece.max()) + 1
    way = (np.round(8.0 * laid.normals).astype(np.int64) + 8) @ np.array((1, 17, 289))
    _keys, alike, many = np.unique(own * 17 ** 3 + way, return_inverse=True, return_counts=True)
    share = many[alike] / np.maximum(np.bincount(own, minlength=count), 1)[own]
    low, high = np.full((count, 3), np.inf), np.full((count, 3), -np.inf)
    places = _corners_of(laid.obj, mesh)[0]
    np.minimum.at(low, piece[verts], places)
    np.maximum.at(high, piece[verts], places)
    low[np.isinf(low)], high[np.isinf(high)] = 0.0, 0.0  # a loose point has no surface
    size = np.maximum((high - low).max(axis=1), 1e-6)
    rise = ((laid.places - 0.5 * (low + high)[own]) @ np.array((0.45, -0.2, 0.9))) / size[own]
    return rise, _eased(np.clip((share - 0.05) / 0.07, 0.0, 1.0))


def _gleam(colours: Floats, normals: Floats, rise: Floats, flatness: Floats) -> Floats:
    """A polished metal, as it is painted: hard bands of dark, own colour and white, by which way the surface turns, and aslant
    over what is flat, which would be one dull colour otherwise."""
    flat = np.hypot(normals[:, 0], normals[:, 1])
    turned = np.arctan2(normals[:, 0], -normals[:, 1])  # 0 to the front
    along = 0.5 + 0.34 * normals[:, 2] + 0.3 * flat * np.sin(2.0 * turned + 0.9) + 0.06 * np.sin(5.0 * turned)
    along += 0.12 * rise
    along += flatness * (np.clip(0.5 + 0.95 * rise + 0.08 * normals[:, 2], 0.05, 0.9) - along)
    value = np.interp(np.clip(along, 0.0, 1.0), _BANDS[:, 0], _BANDS[:, 1])[:, None]
    own = np.minimum(value, 1.0)
    # The dark of gold is brown, of silver blue: its own colour, deeper.
    deep = colours ** (1.0 + 0.45 * (1.0 - own)) * own
    pale = np.clip(value - 1.0, 0.0, 1.0)
    return deep + pale * (1.0 - deep) * (0.35 + 0.65 * (colours / np.maximum(colours.max(axis=1), 1e-3)[:, None]))


def _jewel(colours: Floats, middle: Floats, span: Floats, places: Floats) -> Floats:
    """A cut stone: dark above, lit from within below, a pale rim at its foot."""
    size = max(0.5 * float(span[2]), 1e-6)
    low = np.clip(0.5 - 0.5 * (places[:, 2] - middle[2]) / size, 0.0, 1.0)[:, None]
    deep = colours ** 1.35 * (0.45 + 0.35 * low)
    light = np.clip(1.5 * colours + 0.12, 0.0, 1.0)
    out = deep + _eased(np.clip((low - 0.35) / 0.6, 0.0, 1.0)) * (light - deep)
    return out


def _cells(places: Floats, seed: int) -> tuple[Floats32, Floats32, npt.NDArray[np.int64]]:
    """Space broken into cells about 1 wide: how far each place is from the nearest wall between two of them; how much that wall is
    a ceiling to it, 1, or a floor, -1; and a number for the cell and for the wall."""
    rng = np.random.default_rng(seed)
    own = rng.random((4096, 3)).astype(np.float32) * 0.8 + 0.1
    first = np.floor(places - 0.5).astype(np.int64)
    spots = (places - first).astype(np.float32)
    many = len(places)
    near, next_ = np.full(many, 1e9, dtype=np.float32), np.full(many, 1e9, dtype=np.float32)
    to, beside = np.zeros((many, 3), dtype=np.float32), np.zeros((many, 3), dtype=np.float32)
    number_, other = np.zeros(many, dtype=np.int64), np.zeros(many, dtype=np.int64)
    for k in range(8):
        way = np.array((k & 1, k >> 1 & 1, k >> 2), dtype=np.int64)
        cell = first + way
        index = (cell[:, 0] * 73856093 ^ cell[:, 1] * 19349663 ^ cell[:, 2] * 83492791) & 4095
        across = own[index] + way.astype(np.float32) - spots
        far = np.einsum("nk,nk->n", across, across)
        nearer = far < near
        second = np.where(nearer, near, far)
        better = second < next_
        next_ = np.where(better, second, next_)
        beside = np.where(better[:, None], np.where(nearer[:, None], to, across), beside)
        other = np.where(better, np.where(nearer, number_, index), other)
        near = np.where(nearer, far, near)
        to = np.where(nearer[:, None], across, to)
        number_ = np.where(nearer, index, number_)
    between = beside - to
    apart = np.maximum(np.sqrt(np.einsum("nk,nk->n", between, between)), 1e-4)
    return (next_ - near) / (2.0 * apart), between[:, 2] / apart, np.stack([number_, (number_ * 31 + other * 31) & 4095], axis=1)


def _weathered(colours: Floats, normals: Floats, places: Floats, low: Floats, size: float, slab: float, least: float) -> Floats:
    """Rock, as it is painted: a tone for each plane, pale and warm above and cool under what stands over; cracks across the planes,
    dark with a lit lip under them; beds that show in some places; a few broad washes of a brush; and dark where water runs down or
    the foot is wet. ``slab`` is how large its blocks are, and no line is thinner than ``least``."""
    up = normals[:, 2]
    # A plane's tone goes with the way it faces, coarsely: neighbours differ, and one plane is one tone.
    way = np.round(normals * 2.2)
    own = np.modf(np.abs(np.sin(way @ np.array((12.9898, 78.233, 37.719))) * 43758.5453))[0] - 0.5
    broad = noise_at(places / (0.5 * size), 21) - 0.5
    across = np.column_stack([places[:, 0] + 0.6 * places[:, 1], places[:, 1] - 0.6 * places[:, 0], np.zeros(len(places))])
    steep = np.clip(1.4 - np.abs(up) * 1.6, 0.0, 1.0)
    dice = np.random.default_rng(97).random((4096, 3))

    # Cracks in two sizes. Their walls are planes, bent a little; many of them are shut, and each opens and closes along its way.
    bent = np.stack([noise_at(places / (0.45 * slab), 31 + k) - 0.5 for k in range(3)], axis=1)
    fine = np.stack([noise_at(places / (0.1 * slab), 41 + k) - 0.5 for k in range(3)], axis=1)
    lines, lips, chips = np.zeros(len(places)), np.zeros(len(places)), np.zeros(len(places))
    for k, (wide, tall, open_, thick, much) in enumerate(((1.3, 0.9, 0.3, 0.011, 1.0), (0.45, 0.34, 0.0, 0.008, 0.8))):
        warped = places + slab * wide * (0.16 * bent + 0.05 * fine)
        off, above, numbers = _cells(warped / (slab * np.array((wide, wide, tall))), 51 + k)
        off = off * slab * wide * tall / np.sqrt((above * wide) ** 2 + (1.0 - above ** 2) * tall ** 2)  # in metres, though the cells are flat
        there = np.clip((noise_at(places / (0.7 * wide * slab), 61 + k) - 0.36) * 4.0, 0.0, 1.0) * (dice[numbers[:, 1], 0] < open_)
        broken = np.clip(1.7 * noise_at(places / (0.16 * wide * slab), 63 + k) - 0.2, 0.0, 1.0)
        width = np.maximum(thick * slab * (0.4 + 1.1 * broken), least)
        lines = np.maximum(lines, much * there * np.clip(1.0 - off / width, 0.0, 1.0) ** 0.7 * np.minimum(thick * slab / least, 1.0))
        lips = np.maximum(lips, much * there * np.clip(above, 0.0, 1.0) * np.clip(1.0 - np.abs(off - 1.6 * width) / (1.4 * width), 0.0, 1.0) * broken)
        lips = np.maximum(lips - lines, 0.0)
        chips += much * (dice[numbers[:, 0], 1] - 0.5) * np.clip((noise_at(places / (1.3 * slab), 67 + k) - 0.4) * 5.0, 0.0, 1.0)

    # The beds it was laid down in: thick and thin, each a tone of its own, seen where the wall is worn.
    level = (places[:, 2] + 0.10 * places[:, 0] - 0.06 * places[:, 1]) / (0.17 * slab) + 1.5 * bent[:, 0] + 0.35 * fine[:, 1]
    level += 1.3 * (noise_at(np.column_stack([np.zeros(len(places)), np.zeros(len(places)), 0.45 * level]), 71) - 0.5)
    bed = np.floor(level).astype(np.int64)
    height = (level - bed) * 0.17 * slab  # over the foot of the bed
    top = 0.17 * slab - height
    worn = steep * _eased(np.clip((noise_at(np.column_stack([across[:, :2] / (1.2 * slab), places[:, 2] / (0.6 * slab)]), 73) - 0.52) * 7.0, 0.0, 1.0))
    thin = np.maximum(0.01 * slab, least)
    spots = np.column_stack([across[:, :2] / (0.25 * slab), 0.37 * bed.astype(np.float64)])
    gone = np.clip(2.6 * noise_at(spots, 75) - 0.8, 0.0, 1.0)
    beds = worn * 0.5 * (dice[bed & 4095, 2] - 0.5)
    lines = np.maximum(lines, 0.8 * worn * gone * (dice[bed & 4095, 1] < 0.7) * np.clip(1.0 - height / thin, 0.0, 1.0))
    lips = np.maximum(lips, 0.8 * worn * gone * (dice[bed + 1 & 4095, 1] < 0.7) * np.clip(1.0 - top / (2.2 * thin), 0.0, 1.0))

    # Washes: the edge of each stroke is crisp on one side, and all of them slant one way.
    slant = np.column_stack([across[:, 0] + 0.8 * places[:, 2], across[:, 1], places[:, 2] - 0.5 * across[:, 0]]) / (0.5 * slab)
    wash = noise_at(slant * (1.0, 1.0, 0.45), 25) + 0.25 * (noise_at(slant * 3.1, 26) - 0.5)
    wash = _eased(np.clip((wash - 0.5) / 0.05, 0.0, 1.0)) * 0.5 + _eased(np.clip((wash - 0.62) / 0.04, 0.0, 1.0)) * 0.5 - 0.4
    side = across / (0.22 * slab)
    side[:, 2] = places[:, 2] / (2.0 * slab)
    run = np.clip(noise_at(side, 22) - 0.62, 0.0, 1.0) * steep * np.clip(2.0 * broad + 0.6, 0.0, 1.0)
    foot = np.clip(1.0 - (places[:, 2] - low[2]) / (0.3 * size), 0.0, 1.0) ** 1.5
    under = np.clip(-up, 0.0, 1.0)
    tone = (1.0 + 0.22 * np.clip(up, 0.0, 1.0) - 0.3 * under + 0.2 * own + 0.24 * broad + 0.12 * wash + 0.16 * chips + 0.36 * beds
            - 0.8 * run - 0.2 * foot)
    warm = np.clip(0.55 * up + 1.1 * broad + 0.5 * own + 0.5 * chips - 0.4 * foot, -0.6, 0.7)[:, None] * np.array((0.10, 0.02, -0.13))
    out = colours * (tone[:, None] + warm)
    # Some of it is another stone, greyer and cooler, whose border follows the beds.
    grey = _eased(np.clip((noise_at(np.column_stack([across[:, :2] / (2.2 * slab), level / 7.0]), 81) + 0.12 * (fine[:, 2] + bent[:, 2]) - 0.5) / 0.09, 0.0, 1.0))
    even = out @ np.array((0.3, 0.55, 0.15))
    # The chips in its faces, lit from above: a little, as the light of a picture breaks on them once more.
    turned = chipped(places, normals, slab, np.full(len(places), 1.34 * least)) - normals
    out = out * (1.0 + 0.42 * (turned @ np.array((-0.25, -0.25, 0.94))))[:, None]
    # Of a stone of a strong colour it is another tone, not another colour: grey patches on yellow sandstone are mould.
    strong = np.ptp(colours, axis=1) / np.maximum(colours.max(axis=1), 1e-6)
    out = out + (0.36 / (1.0 + 6.0 * np.maximum(strong - 0.35, 0.0)) * grey)[:, None] * (even[:, None] * np.array((0.95, 0.96, 1.02)) - out)
    out = out * (1.0 + np.clip(lines, 0.0, 1.0)[:, None] * (np.array((0.34, 0.33, 0.45)) - 1.0))
    out = out + 0.55 * np.clip(lips, 0.0, 1.0)[:, None] * (np.minimum(1.5 * out + 0.06, 1.0) - out)
    return np.clip(out, 0.0, 1.0)


@dataclass(eq=False)
class _Planes:
    """Rock whose planes are known: which way the one at each texel looks, and how light and how warm it is, -1 to 1 each."""

    normals: Floats
    tone: Floats
    warmth: Floats
    #: Which way the brighter side of the sky lies.
    toward: Floats


def _planes_of(laid: _Laid) -> _Planes | None:
    mesh = cast(bpy.types.Mesh, laid.obj.data)
    kept = cast(Any, mesh.attributes.get(FACET))
    if kept is None or kept.domain != 'FACE' or kept.data_type != 'INT':
        return None
    count = len(mesh.polygons)
    own, sides, room, totals = np.empty(count, dtype=np.int32), np.empty(3 * count, dtype=np.float32), np.empty(count, dtype=np.float32), np.empty(count, dtype=np.int32)
    kept.data.foreach_get("value", own)
    mesh.polygons.foreach_get("normal", cast(Any, sides))
    mesh.polygons.foreach_get("area", cast(Any, room))
    mesh.polygons.foreach_get("loop_total", cast(Any, totals))
    _ids, own = np.unique(own, return_inverse=True)
    many = int(own.max()) + 1
    turned = (sides.reshape(-1, 3) * room[:, None]).astype(np.float64) @ np.linalg.pinv(np.array(cast(Any, laid.obj.matrix_world), dtype=np.float64)[:3, :3])
    ways = np.column_stack([np.bincount(own, turned[:, k], many) for k in range(3)])
    ways /= np.maximum(np.linalg.norm(ways, axis=1, keepdims=True), 1e-12)
    raw, _covers = _agent.uv_rasterize(mesh, laid.uv_map, np.repeat(own, totals).astype(np.float32)[:, None], 1, laid.size, laid.size, padding=1)
    here = np.clip(np.round(np.frombuffer(raw, dtype=np.float32)[laid.texels]).astype(np.int64), 0, many - 1)
    dice = np.random.default_rng(29).uniform(-1.0, 1.0, (many, 2))
    large = np.bincount(own, room, many)
    dice[:, 0] *= np.clip(large / max(float(np.quantile(large, 0.7)), 1e-12), 0.0625, 1.0) ** 0.5  # small ones do not flicker
    sun = np.array(light_of(bpy.context.scene).toward, dtype=np.float64)
    ahead = math.atan2(sun[1], sun[0]) + 0.9  # beside the sun: right under it, planes to its left and its right would be alike
    return _Planes(ways[here], dice[here, 0], dice[here, 1], np.array((0.62 * math.cos(ahead), 0.62 * math.sin(ahead), 0.62)))


def _planed(colours: Floats, planes: _Planes, piece: slice, places: Floats, low: Floats, size: float, slab: float) -> Floats:
    """Rock of flat cuts, as it is painted: one calm tone for each plane, by which way it looks and a little by chance, some warm and some
    cool; broad and faint what lies over that: runs where water comes down, pale flecks, and darker towards the ground."""
    ways = planes.normals[piece]
    broad, middle, fine = (noise_at(places / (scale * slab), seed) - 0.5 for scale, seed in ((1.1, 21), (0.28, 22), (0.068, 23)))
    warm = np.clip(0.15 + 0.55 * planes.warmth[piece] + 0.5 * broad, 0.0, 1.0)[:, None]
    faces = np.clip(ways @ planes.toward, -1.0, 1.0)
    shown_ = encoded(colours) * (np.array((0.955, 0.965, 1.035)) * (1.0 - warm) + np.array((1.10, 1.03, 0.97)) * warm)
    shown_ = shown_ * (0.92 + 0.26 * faces + 0.1 * planes.tone[piece] + 0.07 * broad + 0.05 * middle)[:, None]
    runs = noise_at(places / (0.17 * slab, 0.17 * slab, 3.0 * slab), 24)
    shown_ = shown_ * (1.0 - 0.1 * _eased(np.clip((runs - 0.54) / 0.25, 0.0, 1.0)) * (np.abs(ways[:, 2]) < 0.5))[:, None]
    fleck = 0.2 * _eased(np.clip((0.75 * noise_at(places / (0.3 * slab), 25) + 0.25 * fine + 0.125 - 0.6) / 0.12, 0.0, 1.0))[:, None]
    shown_ = shown_ + fleck * (np.minimum(1.18 * shown_ + 0.03, 1.0) - shown_)
    over = (places[:, 2] - low[2]) / max(0.33 * size, 1e-9) + 0.35 * broad
    return linear(np.clip(shown_ * (0.86 + 0.14 * _eased(np.clip(over, 0.0, 1.0)))[:, None], 0.0, 1.0))


#: What grows on rock where no colour is given for it.
_MOSS = "#7f9650"


def _mossed(colours: Floats, normals: Floats, places: Floats, slab: float, moss: Floats) -> Floats:
    """Moss and short grass on what is level, in two greens, with a border that frays."""
    middle, fine = noise_at(places / (0.28 * slab), 22) - 0.5, noise_at(places / (0.068 * slab), 23) - 0.5
    there = _eased(np.clip((normals[:, 2] + 0.45 * middle + 0.25 * fine - 0.62 + 0.4 * (moss[3] - 0.5)) / 0.1, 0.0, 1.0))[:, None]
    light = _eased(np.clip((0.6 * middle + 0.4 * fine + 0.15) / 0.35, 0.0, 1.0))[:, None]
    return colours + there * (moss[:3] * (0.32 + 0.68 * light) - colours)


def _sheer(colours: Floats, normals: Floats, under: Floats) -> Floats:
    """A thin knit over skin: the skin comes through where it is stretched towards you, and not at the sides."""
    faced = np.abs(normals[:, 1:2]) ** 2.2
    return colours + 0.42 * faced * (under - colours)


def _ring(places: Floats, normals: Floats, middle: Floats, radius: float, at: float, strands: Floats, flow: Floats | None = None) -> Floats:
    """The sheen of hair: a band round the head with teeth above and below, narrow at the sides of each lock. It lies at one
    height, or it would break where a lock lies on another."""
    out_from = places - middle
    away = np.linalg.norm(out_from, axis=1)
    up = out_from[:, 2] / max(radius, 1e-9)
    round_ = np.arctan2(out_from[:, 0], -out_from[:, 1])
    # Where a lock's surface faces the way the whole head does there is its ridge; its sides turn away.
    level = np.column_stack([np.cos(round_), np.sin(round_), np.zeros(len(round_))])
    aside = np.abs(np.einsum("nk,nk->n", normals, level))
    ridge = np.clip(1.0 - aside / 0.62, 0.0, 1.0)
    if flow is not None:  # a lock that knows its own borders
        ridge = np.where(flow[:, 0] > 0.5, np.clip(1.05 - flow[:, 2] ** 0.8, 0.0, 1.0), ridge)
    # In teeth, as it is drawn: along the strands, no two alike, clean at their edges.
    teeth = (round_ if flow is None else np.where(flow[:, 0] > 0.5, flow[:, 0] / max(radius, 1e-9), round_)) / _TOOTH + 0.35 * (strands - 0.5)
    tooth = np.floor(teeth)
    long, short, tip = (np.modf(np.abs(np.sin(tooth * by + 1.7)) * 43758.5453)[0] for by in (12.9898, 78.233, 37.719))
    within, tip = teeth - tooth, 0.3 + 0.4 * tip
    point = np.where(within < tip, within / tip, (1.0 - within) / (1.0 - tip))
    wave = 0.03 * np.sin(5.0 * round_ + 0.7) + 0.02 * np.sin(11.0 * round_)
    top = at + 0.03 + wave + (0.02 + 0.06 * short) * (1.0 - point) - 0.05 * (1.0 - ridge)
    foot = at + wave - ridge * (0.03 + (0.04 + 0.13 * long) * point)
    inside = _eased(np.clip((top - up) / 0.012, 0.0, 1.0)) * _eased(np.clip((up - foot) / 0.012, 0.0, 1.0))
    return np.where((ridge > 0.12) & (away > 0.6 * radius), inside, 0.0)


def _away(places: Floats, normals: Floats, middle: Floats) -> Floats:
    """How much each place of a lock is turned to the side that is away from the face, -1 to 1."""
    out_from = places - middle
    round_ = np.arctan2(out_from[:, 0], -out_from[:, 1])
    aside: Floats = np.einsum("nk,nk->n", normals, np.column_stack([np.cos(round_), np.sin(round_), np.zeros(len(round_))]))
    return aside * np.where(round_ < 0.0, -1.0, 1.0)


def _side(away: Floats) -> Floats:
    """The side of each lock that is turned away, 0 to 1: a clean border along it, nearer to its ridge on the side away from the
    face, so that a lock looks full whatever the light on the whole head is."""
    return _eased(np.clip((np.where(away > 0.0, away, 0.6 * -away) - 0.36) / 0.07, 0.0, 1.0))


def _brushed(flow: Floats, radius: float, texel: float, seed: float, share: float) -> Floats:
    """Lines drawn along a lock, 0 to 1: a few long ones, each thin at both ends as a brush leaves it, and none beside the next."""
    def chance(*of: Any) -> Any:
        return np.modf(np.abs(np.sin(sum((entry * by for entry, by in zip(of, (12.9898, 78.233, 37.719), strict=False)), seed * 4.1414)) * 43758.5453))[0]

    wide = 0.055 * radius
    lane = np.floor(flow[:, 0] / wide)
    long = radius * (0.7 + 1.3 * chance(lane, 1.0))
    run = flow[:, 1] / (long / share) + chance(lane, 2.0)
    turn = np.floor(run)
    on = (run - turn) / share
    middle = lane + 0.5 + 0.55 * (chance(lane, 3.0, turn) - 0.5) + 0.08 * np.sin(5.0 * on + 6.0 * chance(lane, 4.0))
    thick = np.maximum(0.0055 * radius * (0.5 + chance(lane, 5.0, turn)), 0.6 * texel) * np.sqrt(np.sin(np.pi * np.clip(on, 0.0, 1.0)))
    off = np.abs(flow[:, 0] - middle * wide)
    return np.where((on < 1.0) & (flow[:, 0] > 0.5), np.clip((thick - off) / max(1.7 * texel, 1e-9) + 0.5, 0.0, 1.0) * np.clip(4.0 * thick / max(texel, 1e-9), 0.0, 1.0), 0.0)


def _flow(laid: _Laid) -> Floats | None:
    """How hair runs at each texel, as ``FLOW`` says; None where nothing says it."""
    mesh = cast(bpy.types.Mesh, laid.obj.data)
    kept = cast(Any, mesh.attributes.get(FLOW))
    if kept is None or kept.domain != 'POINT' or kept.data_type != 'FLOAT_VECTOR':
        return None
    runs, verts = np.empty(3 * len(mesh.vertices), dtype=np.float32), np.empty(len(mesh.loops), dtype=np.int32)
    kept.data.foreach_get("vector", runs)
    mesh.loops.foreach_get("vertex_index", cast(Any, verts))
    raw, _covers = _agent.uv_rasterize(mesh, laid.uv_map, runs.reshape(-1, 3)[verts], 3, laid.size, laid.size, padding=1)
    return np.frombuffer(raw, dtype=np.float32).reshape(-1, 3)[laid.texels].astype(np.float64)


def _strands(places: Floats, middle: Floats, radius: float, flow: Floats | None = None) -> Floats:
    """The strands of hair: streaks, 0 to 1, that run along each lock and break off here and there. What does not say how it runs
    (``flow``) falls from the top of the head."""
    if flow is not None:
        along = flow[:, 1]
        own = 0.6 * noise_at(np.column_stack([flow[:, 0] * 190.0, 5.0 * along, 0.0 * along]), 93) \
            + 0.4 * noise_at(np.column_stack([flow[:, 0] * 520.0, 8.0 * along, 0.0 * along]), 94)
        known = flow[:, 0] > 0.5
        return own if known.all() else np.where(known, own, _strands(places, middle, radius))
    out_from = (places - middle) / max(radius, 1e-9)
    round_ = np.arctan2(out_from[:, 0], -out_from[:, 1])
    down = np.where(out_from[:, 2] > 0.0, np.arctan2(np.hypot(out_from[:, 0], out_from[:, 1]), out_from[:, 2]) - 0.5 * math.pi, -out_from[:, 2])
    fine: Floats = np.column_stack([np.cos(round_), np.sin(round_), np.zeros(len(round_))])
    return 0.62 * noise_at(fine * 9.0 + (0.0, 0.0, 1.0) * (0.7 * down)[:, None], 91) + 0.38 * noise_at(fine * 24.0 + (0.0, 0.0, 1.0) * (1.3 * down)[:, None], 92)


@contextmanager
def _at_rest() -> Generator[None]:
    """Everything as its own mesh has it, which is what is painted: unposed, and without the thickness that lies over a sheet."""
    from .. import toon

    here = visible()
    rigs = [obj.data for obj in here if obj.type == 'ARMATURE']  # and those that are hidden, but move what shows
    rigs += [entry.object.data for obj in here for entry in obj.modifiers if isinstance(entry, bpy.types.ArmatureModifier) and entry.object is not None]
    stood = [rig for rig in dict.fromkeys(rigs) if isinstance(rig, bpy.types.Armature) and rig.is_editable and rig.pose_position != 'REST']
    thick: list[bpy.types.Modifier] = []
    for obj in here:
        outline = toon.outline_modifier(obj)
        shows = [entry for entry in obj.modifiers if entry != outline and entry.show_viewport]
        if any(entry.type != 'SOLIDIFY' for entry in shows):  # alone, it is left out without this
            thick += [entry for entry in shows if entry.type == 'SOLIDIFY']
    if not stood and not thick:
        yield
        return
    try:
        for rig in stood:
            rig.pose_position = 'REST'
        for entry in thick:
            entry.show_viewport = False
        bpy.context.view_layer.update()
        yield
    finally:
        for rig in stood:
            rig.pose_position = 'POSE'
        for entry in thick:
            entry.show_viewport = True
        bpy.context.view_layer.update()


@_at_rest()
def finish(work: Work, *, on: object, kind: str = "CLOTH", corners: float | None = None, edges: float | None = None, shine: float | None = None,
           part: object = None, under: object = None, ring: float | None = None, line: object = None, width: float | None = None,
           shadow: object = None, even: float | None = None, cast_on: float | None = None, sheer: float | None = None,
           throws: float | None = None, moss: object = None) -> dict[str, Any]:
    """What things are made of, painted and set."""
    from .. import toon

    found = things(on, "on")
    name = kind.upper() if isinstance(cast(object, kind), str) else ""
    if name not in KINDS:
        raise ValueError(f"kind must be one of {', '.join(KINDS)}, not {shown(kind)}{suggest(str(kind).upper(), KINDS)}")
    look = KINDS[name]
    only = None if part is None else linear(check_colour(part, "part"))
    skin = linear(check_colour("#f6cdb9" if under is None else under, "under"))
    thick = None if width is None else number(width, "width", low=0.0, high=200.0)
    ink = None if line is None else linear(check_colour(line, "line"))
    tint = np.array(look.shadow) if shadow is None else linear(check_colour(shadow, "shadow"))
    gloss = look.shine if shine is None else number(shine, "shine", low=0.0, high=1.0)
    height = None if ring is None else number(ring, "ring", low=-1.0, high=1.0)
    calm = None if even is None else number(even, "even", low=0.0, high=1.0)
    shaded = None if cast_on is None else number(cast_on, "cast_on", low=0.0, high=1.0)
    deep = None if sheer is None else number(sheer, "sheer", low=0.0, high=100.0)
    far = None if throws is None else number(throws, "throws", low=0.0, high=10_000.0)
    if far and name != "GLOW":
        raise ValueError(f"throws: only GLOW throws light on what is round it, not {name}")
    green: Floats | None = None
    if moss is not None and moss is not False:
        # A colour, or how much of it grows (0.5 where only a colour is given).
        much_ = 0.5 if moss is True or not isinstance(moss, (int, float)) else number(moss, "moss", low=0.0, high=1.0)
        green = np.append(linear(check_colour(_MOSS if isinstance(moss, (bool, int, float)) else moss, "moss")), much_) if much_ > 0.0 else None
    if green is not None and name != "ROCK":
        raise ValueError(f"moss: it grows on ROCK only, not on {name}")
    if height is None and name == "HAIR":
        height = 0.62
    for obj in found:
        if obj.type != 'MESH':
            raise TypeError(f"on: {obj.name!r} is a {obj.type.lower()}, not a mesh")
        if cast(bpy.types.Mesh, obj.data).users > 1:
            raise ValueError(f"on: {obj.name!r} shares its mesh with others, whose colours would change too: JOIN them, or make their meshes their own")
    spans = np.array([max(obj.dimensions[:]) for obj in found])
    whole = float(max(max(obj.dimensions[:]) for obj in found)) if len(found) < 4 else float(np.ptp(np.concatenate(
        [np.array(cast(Any, obj.matrix_world))[None, :3, 3] for obj in found]), axis=0).max() + spans.max())
    reach = max(0.06 * whole, 0.25 * float(np.median(spans)))
    around = _near_by(found, reach)
    middle, radius = _head_of(found) if height is not None else (np.zeros(3), 1.0)
    done: list[str] = []
    texels = 0
    for obj in found:
        mesh = work.editable(obj)
        before = toon.settings_of(obj)
        settings = {} if before is None else before.to_dict()
        if before is not None and before.sdf and not isinstance(before.base_color, str) and mesh.uv_layers.get(before.uv_map or "") is not None:
            # A face of one plain colour: its picture is laid out as that of its shadows is, for both are looked up by one map.
            settings["base_color"] = new_image(work, obj, picture_size(work, obj), encoded(np.array(before.base_color[:3]))).name
        elif not isinstance(settings.get("base_color"), str):
            if not len(mesh.polygons):
                raise ValueError(f"on: {obj.name!r} has no faces")
            name_ = one_picture(work, obj, mesh, None)
            shared = bpy.data.images[name_].users > 1 or any(slot.material is not None and used_elsewhere(slot.material, obj) for slot in obj.material_slots)
            if shared and bpy.data.images[name_] not in work.journal.made:
                name_ = _copied(work, name_)
            was = paints_of(obj.material_slots[0].material) if len(obj.material_slots) else None
            settings["base_color"] = name_
            settings["uv_map"] = was.uv_map if was is not None and was.image is not None else None
        elif before is not None:
            settings["base_color"] = _own(work, obj, settings["base_color"])
        image = bpy.data.images[settings["base_color"]]
        size = int(image.size[0])
        uv_map = settings.get("uv_map") or next((layer.name for layer in mesh.uv_layers if layer.active_render), mesh.uv_layers[0].name)
        _turned_out(work, obj, mesh)
        again = FINISHED in obj
        if (calm is not None or not (again or only is not None)) and (look.even if calm is None else calm) > 0.0:
            _evened(work, obj, look.even if calm is None else calm)
        laid = _laid(obj, uv_map, size, calm=min(max(round(len(mesh.vertices) / 800), 6), 24) if look.metal > 0.0 else 0)
        if not len(laid.texels) or image.size[0] != image.size[1]:
            work.note(f"finish: {obj.name!r} has no square picture laid out: it only got its shadow and line")
            laid = None
        front = np.array(before.forward, dtype=np.float64) if name == "SKIN" and before is not None and before.sdf else None
        much = (0.0 if again else 0.75 if front is None else 0.35) if corners is None else number(corners, "corners", low=0.0, high=1.0)
        bright = (0.0 if again else look.edge) if edges is None else number(edges, "edges", low=0.0, high=1.0)
        masks = None
        if laid is not None:
            masks = _painted(work, laid, image, name, look, only, around, reach, much, bright, gloss, skin, (middle, radius, height), front, green)
            texels += len(laid.texels)
        if name == "SKIN" and only is None:
            _face_anew(work, obj, settings)
        settings.update(shadow_tint=[*(tint if shadow is not None or name != "ROCK" else _stone_shade(tint, image)).tolist(), 1.0], shadow_softness=look.soft, specular_size=look.size, rim=look.rim)
        if masks is not None:
            settings["ilm"] = _masks(work, obj, *masks, before_name=settings.get("ilm"), partly=only is not None)
        settings["outline_color"] = [*(ink if ink is not None else _ink_of(image)).tolist(), 1.0]
        if thick is not None:
            settings["outline_width"] = thick * work.view.pixel_size(work.held.focus_depth)
        elif before is None:
            settings["outline_width"] = look.line * min(LINE, 0.004 * max(obj.dimensions[:]))
        settings["uv_map"] = uv_map if len(mesh.uv_layers) > 1 else None
        _ = toon.setup(obj, settings)
        kept = {key: obj.get(key) for key in (FINISHED, CAST_ON, THROUGH, THROWS)}
        obj[FINISHED] = name
        if shaded is not None or not (again or only is not None):
            obj[CAST_ON] = look.cast_on if shaded is None else shaded
        if deep is not None:
            obj[THROUGH] = deep
        if far is not None:
            obj[THROWS] = far
        work.journal.ways.append(look_again(obj, before))
        work.journal.ways.append(partial(_put_back, obj, kept))
        work.touch(obj, moved=False)
        done.append(obj.name)
    return {"on": done, "texels": texels}


def _stone_shade(tint: Floats, image: bpy.types.Image) -> Floats:
    """The shadow's tint of rock, for one of a strong colour: blue shade makes grey of sandstone, and it is to stay sandstone there."""
    pixels = np.empty(len(cast(Any, image.pixels)), dtype=np.float32)
    cast(Any, image.pixels).foreach_get(pixels)
    pixels = pixels.reshape(-1, 4)[::97]
    pixels = pixels[pixels[:, 3] > 0.5, :3] if (pixels[:, 3] > 0.5).any() else pixels[:, :3]
    colour = linear(pixels.astype(np.float64)).mean(axis=0)
    strong = float(np.ptp(colour)) / max(float(colour.max()), 1e-6)
    grey = float(tint @ np.array((0.3, 0.6, 0.1)))
    return tint + 0.75 * min(max((strong - 0.35) / 0.3, 0.0), 1.0) * (grey - tint)


def _face_anew(work: Work, obj: bpy.types.Object, settings: dict[str, Any]) -> None:
    """Draw the shadows of a face for the form it has now: the map of them that it came with is of the one it had, whose open
    mouth or broad jaw is then a smear on this one."""
    from .. import face_sdf, normals, toon
    from ..hero.character import FACE_NORMALS_GROUP

    image, group, uv_map = bpy.data.images.get(settings.get("sdf") or ""), settings.get("face_group"), settings.get("uv_map")
    mesh = cast(bpy.types.Mesh, obj.data)
    if image is None or not image.size[0] or not group or obj.vertex_groups.get(group) is None or mesh.uv_layers.get(uv_map or "") is None:
        return
    others = (toon.settings_of(other) for other in bpy.data.objects if other != obj and other.type == 'MESH')
    if image.library is not None or any(entry is not None and entry.sdf == image.name for entry in others):
        image = bpy.data.images[_copied(work, image.name)]
        settings["sdf"] = image.name
    else:
        work.journal.pictures.append((image, 0, 0, read_part(image, 0, 0, int(image.size[0]), int(image.size[1]))))
    if obj.vertex_groups.get(FACE_NORMALS_GROUP) is not None:
        _ = normals.from_proxy(obj, "ELLIPSOID", mask_group=FACE_NORMALS_GROUP)
    turn = np.array(cast(Any, obj.matrix_world), dtype=np.float64)[:3, :3]
    front: list[float] = (turn @ np.array(settings.get("forward", (0.0, -1.0, 0.0)), dtype=np.float64)).tolist()
    up: list[float] = (turn @ np.array(settings.get("up", (0.0, 0.0, 1.0)), dtype=np.float64)).tolist()
    _ = face_sdf.bake(obj, uv_map=uv_map, size=int(image.size[0]), face_group=group, image_name=image.name, forward=front, up=up)
    image[PAINTED] = True  # so that it is kept with the file


def _put_back(obj: bpy.types.Object, kept: dict[str, Any]) -> None:
    for key, value in kept.items():
        if value is None:
            obj.pop(key, None)
        else:
            obj[key] = value


@final
class _Wide:
    """The mean of values round each vertex of a cloth, as wide as its small folds are; not across sharp edges."""

    def __init__(self, mesh: bpy.types.Mesh, places: Floats) -> None:
        self.ways = np.empty(3 * len(mesh.vertices), dtype=np.float32)
        cast(Any, mesh.vertex_normals).foreach_get("vector", self.ways)
        self.ways = self.ways.reshape(-1, 3)
        ends = np.empty(2 * len(mesh.edges), dtype=np.int32)
        mesh.edges.foreach_get("vertices", cast(Any, ends))
        a, b = ends.reshape(-1, 2).T
        share = np.clip((np.einsum("nk,nk->n", self.ways[a], self.ways[b]) - 0.3) / 0.4, 0.0, 1.0)
        long = np.linalg.norm(places[a] - places[b], axis=1)
        each = max(float(np.median(long)), 1e-9)
        share /= np.maximum(long / each, 0.05)  # the nearer, the more: beside a cut some are very near
        self.times = min(max(round((0.09 * float(np.median(np.ptp(places, axis=0))) / each) ** 2), 2), 160)
        self.a, self.b, self.twice = np.concatenate([a, b]), np.concatenate([b, a]), np.concatenate([share, share])
        self.met = 1.0 + np.bincount(self.a, self.twice, len(places))

    def of(self, values: npt.NDArray[np.floating]) -> Floats:
        wide = values.astype(np.float64)
        for _ in range(self.times):
            wide = np.column_stack([(wide[:, k] + np.bincount(self.a, self.twice * wide[self.b, k], len(wide))) / self.met for k in range(wide.shape[1])])
        return wide


def _evened(work: Work, obj: bpy.types.Object, much: float) -> None:
    """Shade a thing partly as if it had no small folds, so that the border of its shade is one clean line, as it is drawn: the
    folds are still there to see, by what is painted in them. Sharp edges stay."""
    mesh = cast(bpy.types.Mesh, obj.data)
    if not len(mesh.edges):
        return
    own, verts = np.empty(3 * len(mesh.loops), dtype=np.float32), np.empty(len(mesh.loops), dtype=np.int32)
    cast(Any, mesh.corner_normals).foreach_get("vector", own)
    mesh.loops.foreach_get("vertex_index", cast(Any, verts))
    around = _Wide(mesh, work.world(obj, mesh))
    wide = around.of(around.ways)
    wide /= np.maximum(np.linalg.norm(wide, axis=1), 1e-9)[:, None]
    mixed = own.reshape(-1, 3) + much * (wide - around.ways)[verts]
    mesh.normals_split_custom_set((mixed / np.maximum(np.linalg.norm(mixed, axis=1), 1e-9)[:, None]).tolist())


def _folds(work: Work, laid: _Laid) -> Floats:
    """How deep in a fold each texel of a cloth lies, 0 to 1: the light passes over folds, so their shade is painted, its border as
    clean as that of the light. It ends where the fold does."""
    mesh = cast(bpy.types.Mesh, laid.obj.data)
    if not len(mesh.edges):
        return np.zeros(len(laid.texels))
    places = work.world(laid.obj, mesh)
    around = _Wide(mesh, places)
    turn = np.array(cast(Any, laid.obj.matrix_world), dtype=np.float64)[:3, :3]
    ways = around.ways @ np.linalg.pinv(turn)
    rise = np.einsum("nk,nk->n", places - around.of(places), ways / np.maximum(np.linalg.norm(ways, axis=1), 1e-9)[:, None])[:, None]
    rise = rise - around.of(rise)
    high = np.sqrt(np.maximum(around.of(rise * rise), 1e-18))
    size = float(np.median(np.ptp(places, axis=0)))
    verts = np.empty(len(mesh.loops), dtype=np.int32)
    mesh.loops.foreach_get("vertex_index", cast(Any, verts))
    given = np.column_stack([-rise / (1.4 * high), high / max(size, 1e-9)]).astype(np.float32)[verts]
    raw, _covers = _agent.uv_rasterize(mesh, laid.uv_map, given, 2, laid.size, laid.size, padding=1)
    deep, much = np.frombuffer(raw, dtype=np.float32).reshape(-1, 2)[laid.texels].T.astype(np.float64)
    # As it is drawn: a wedge with a clean border, a point where the fold begins and as wide as the fold is where it is deepest.
    open_ = np.clip((much - 0.002) / 0.012, 0.0, 1.0)
    return _eased(np.clip((deep - (0.95 - 0.6 * open_)) / 0.16, 0.0, 1.0)) * _eased(np.clip(open_ / 0.12, 0.0, 1.0))


def _turned_out(work: Work, obj: bpy.types.Object, mesh: bpy.types.Mesh) -> None:
    """Turn closed pieces of a mesh that are inside out: they would be painted, lit and lined as their own inner side."""
    mesh.calc_loop_triangles()
    count = len(mesh.loop_triangles)
    verts, faces = np.empty(3 * count, dtype=np.int32), np.empty(count, dtype=np.int32)
    mesh.loop_triangles.foreach_get("vertices", verts)
    mesh.loop_triangles.foreach_get("polygon_index", faces)
    verts = verts.reshape(-1, 3)
    co = np.empty(3 * len(mesh.vertices), dtype=np.float32)
    mesh.vertices.foreach_get("co", co)
    corners = co.reshape(-1, 3).astype(np.float64)[verts]
    label = components(len(mesh.vertices), np.concatenate([verts[:, :2], verts[:, 1:]]))
    ends, met = np.empty(2 * len(mesh.edges), dtype=np.int32), np.empty(len(mesh.loops), dtype=np.int32)
    mesh.edges.foreach_get("vertices", ends)
    mesh.loops.foreach_get("edge_index", met)
    most = int(label.max(initial=0)) + 1
    unclosed = np.bincount(label[ends[::2]], np.bincount(met, minlength=len(mesh.edges)) != 2, most)
    piece = label[verts[:, 0]]
    volume = np.bincount(piece, np.einsum("nk,nk->n", corners[:, 0], np.cross(corners[:, 1], corners[:, 2])), most)
    inside_out = (volume < 0.0) & (unclosed == 0)
    if not inside_out.any():
        return
    graph = bmesh.new()
    try:
        graph.from_mesh(mesh)
        graph.faces.ensure_lookup_table()
        chosen = np.unique(faces[inside_out[piece]]).tolist()
        _ = bmesh.ops.reverse_faces(graph, faces=[graph.faces[k] for k in chosen])
        graph.to_mesh(mesh)
    finally:
        graph.free()
    work.note(f"{obj.name!r} was inside out: its faces were turned")


def _own(work: Work, obj: bpy.types.Object, name: str) -> str:
    """A thing's picture, a copy of it where others are painted with it too."""
    from .. import toon

    others = (toon.settings_of(other) for other in bpy.data.objects if other != obj and other.type == 'MESH')
    if not any(own is not None and own.base_color == name for own in others):
        return name
    return _copied(work, name)


def _copied(work: Work, name: str) -> str:
    old = bpy.data.images[name]
    image = cast(bpy.types.Image, old.copy())
    work.journal.made.append(image)
    write_part(image, 0, 0, read_part(old, 0, 0, *old.size))  # what was painted and not yet saved is not in Blender's copy
    return image.name


def _head_of(found: list[bpy.types.Object]) -> tuple[Floats, float]:
    """The middle and radius of the ball that hair goes round: its upper part, for hair hangs down."""
    boxes = [box_of(obj) for obj in found]
    low, high = np.min([a for a, _b in boxes], axis=0), np.max([b for _a, b in boxes], axis=0)
    wide = 0.5 * min(float(high[0] - low[0]), float(high[1] - low[1]))
    return np.array((0.5 * (low[0] + high[0]), 0.5 * (low[1] + high[1]), high[2] - 1.05 * wide)), wide


def _ink_of(image: bpy.types.Image) -> Floats:
    """A deep, full shade of what a picture mostly is: anime's lines are coloured, not black, and fair things have lighter ones."""
    wide, tall = image.size
    pixels = read_part(image, 0, 0, wide, tall)[::max(tall // 128, 1), ::max(wide // 128, 1), :3].reshape(-1, 3)
    colours = linear((pixels / 255.0 if pixels.dtype == np.uint8 else pixels).astype(np.float64))
    own = np.median(colours, axis=0)
    most = max(float(own.max()), 1e-3)
    full = own / most
    warm = np.array((1.0, 0.62, 0.55)) if float(full.min()) > 0.7 else np.ones(3)  # what is almost white gets a warm brown
    return np.clip(warm * full ** 2.6 * (0.03 + 0.17 * most ** 1.5) + 0.004, 0.0, 1.0)


def _painted(work: Work, laid: _Laid, image: bpy.types.Image, name: str, look: _Kind, only: Floats | None, around: Surface | None, reach: float,
             much: float, bright: float, gloss: float, skin: Floats, head: tuple[Floats, float, float | None],
             front: Floats | None = None, moss: Floats | None = None) -> tuple[Floats32, Floats32, Floats32, int]:
    """Paint a thing's own light into its picture; the masks of where it shines, how hidden it is and where it is of this kind, and their size."""
    size = laid.size
    small = min(size, 2 ** min(max(math.ceil(math.log2(max(max(laid.obj.dimensions[:]) / (0.035 * reach), 1.0))), 6), 9))
    pixels = read_part(image, 0, 0, size, size)
    work.journal.pictures.append((image, 0, 0, pixels))
    scale = 255.0 if pixels.dtype == np.uint8 else 1.0
    new = pixels.copy().reshape(-1, pixels.shape[2])
    here = np.ones(len(laid.texels))
    if only is not None:
        there = encoded(only)

        def alike(piece: slice) -> None:
            off = np.linalg.norm(new[laid.texels[piece], :3] / scale - there, axis=1)
            here[piece] = _eased(np.clip((0.24 - off) / 0.08, 0.0, 1.0))

        _ = in_pieces(len(here), alike)
        if not here.any():
            raise ValueError(f"part: nothing of {laid.obj.name!r} is painted that colour")
    hidden = np.zeros((small, small), dtype=np.float32)
    if around is not None and much > 0.0:
        coarse = laid if small == size else _laid(laid.obj, laid.uv_map, small)
        hidden = _hidden(coarse, around, reach)
        if front is not None:  # a face's picture is laid out from the front: a shade on what turns away from there is a streak over ear and neck
            ways = coarse.normals @ (np.array(cast(Any, laid.obj.matrix_world), dtype=np.float64)[:3, :3] @ front)
            hidden.reshape(-1)[coarse.texels] *= _eased(np.clip((ways - 0.2) / 0.3, 0.0, 1.0)).astype(np.float32)
    low, high = box_of(laid.obj)
    middle, span = 0.5 * (low + high), high - low
    rock = name == "ROCK"
    slab = float(cast(Any, laid.obj.data).get(HEWN, 0.5 * float(np.median(span))))
    ends = None if bright <= 0.0 else _ends(laid.obj, ridges=look.ridges, rock=rock)
    cracks = _ends(laid.obj, ridges=True, rock=True, folds=True) if rock and much > 0.0 else None
    whole = max(float(span.max()), 1e-6)
    width = max(0.035 * slab if rock else 0.0035 * min(1.0, max(laid.obj.dimensions[:]) / 0.12), (3.0 if rock else 1.5) * _texel(laid))
    if look.metal > 0.0 and (thick := _thickness(laid.obj)) > 0.0:  # on a thin rim, light from both its edges would meet
        width = min(width, max(0.16 * thick, 0.75 * _texel(laid)))

    # A lock has its own light on its ridge, whichever way it is shaded.
    rise, flatness = _by_piece(laid) if look.metal > 0.0 else (np.zeros(0), np.zeros(0))
    folds = _folds(work, laid) if look.even > 0.0 and much > 0.0 else None
    flow, texel = None if head[2] is None else _flow(laid), _texel(laid)
    planes = _planes_of(laid) if rock else None
    plain = laid.normals if head[2] is None else _laid(laid.obj, laid.uv_map, size, plain=True).normals

    def colour(piece: slice) -> None:
        texels, places, normals = laid.texels[piece], laid.places[piece], laid.normals[piece]
        was = linear(new[texels, :3].astype(np.float64) / scale)
        out = was
        if look.metal > 0.0:
            out = _gleam(out, normals, rise[piece], flatness[piece])
        elif name == "GEM":
            out = _jewel(out, middle, span, places)
        elif name == "ROCK":
            out = _weathered(out, normals, places, low, whole, slab, 0.75 * _texel(laid)) if planes is None else _planed(out, planes, piece, places, low, whole, slab)
        elif name == "SHEER":
            out = _sheer(out, normals, skin)
        if look.metal <= 0.0:  # light from the sky, and none from below: what faces down is a little deeper
            out = out * (1.0 + 0.1 * much * normals[:, [2]])
        if much > 0.0:
            shaded = np.clip(1.5 * (_at(hidden, texels, size) - 0.12), 0.0, 1.0)[:, None] * much
            out = out * (1.0 + shaded * (np.array(look.corner) - 1.0))
        if folds is not None:
            weigh, tone = np.array((0.3, 0.6, 0.1)), np.log(np.array(look.shadow))
            least = (out * np.array(look.shadow)) @ weigh / np.maximum(out @ weigh, 1e-6)
            strong = np.clip(math.log(0.5) / np.log(np.clip(least, 0.1, 0.95)), 0.8, 1.8)  # as much darker on blue as on white
            out = out * (1.0 + (much * folds[piece])[:, None] * (np.exp(strong[:, None] * tone) - 1.0))
        worn: Any = 1.0
        if rock:  # chipped here and whole there, as a dry brush leaves it, and for whole stretches not at all
            worn = np.clip(2.6 * noise_at(places / (0.12 * slab), 26) - 0.6, 0.0, 1.0) * np.clip(4.0 * noise_at(places / (0.9 * slab), 28) - 1.3, 0.0, 1.0)
        if cracks is not None:
            deep = np.clip(1.0 - cracks.nearest(places, reach=0.7 * width).distance / (0.7 * width * (0.35 + 0.65 * worn)), 0.0, 1.0)
            out = out * (1.0 + (_eased(deep) * much)[:, None] * (np.array(look.corner) * 0.8 - 1.0))
        if ends is not None:
            off = ends.nearest(places, reach=width).distance / (width * (0.4 + 0.6 * worn))
            near = _eased(np.clip((1.5 if rock else 1.0) * (1.0 - off), 0.0, 1.0))[:, None] * bright
            if rock:  # an edge catches the sky more than one that looks down
                near *= np.clip(0.75 + 0.6 * normals[:, [2]], 0.2, 1.0) * np.clip(2.0 * worn, 0.0, 1.0)[:, None]
            pale = out + look.white * (1.0 - out)
            out = out + near * (np.minimum(1.35 * pale, 1.0) - out)
        if moss is not None:
            out = _mossed(out, normals if planes is None else planes.normals[piece], places, slab, moss)
        if head[2] is not None:
            runs = None if flow is None else flow[piece]
            streak = _strands(places, head[0], head[1], runs)
            dark, pale = _eased(np.clip((0.43 - streak) / 0.05, 0.0, 1.0)), _eased(np.clip((streak - 0.6) / 0.05, 0.0, 1.0))
            away = _away(places, plain[piece], head[0])
            side, tone = 0.8 * _side(away), np.array(look.shadow) ** 0.6
            if runs is not None:
                known = runs[:, 0] > 0.5
                # Drawn, not combed: a few long lines, each with a light one beside it, and little of the fine grain.
                dark = np.where(known, np.maximum(1.6 * _brushed(runs, head[1], texel, 1.0, 0.45), 0.12 * dark), dark)
                pale = np.where(known, 1.8 * _brushed(runs + (0.006 * head[1], 0.0, 0.0), head[1], texel, 1.0, 0.45) + 0.2 * pale, pale)
                # Each tip has a shade of one clean border along its sides, broad on the one that is away from the face; and it is
                # deep where another lock lies over it.
                border = np.clip(runs[:, 2] + 0.12 * (streak - 0.5), 0.0, 1.0)
                begins = np.where(away > 0.0, 0.3, 0.62)
                own = np.maximum(_eased(np.clip((border - begins) / 0.06, 0.0, 1.0)), 0.9 * _eased(np.clip((_at(hidden, texels, size) - 0.42) / 0.1, 0.0, 1.0)))
                side = np.where(known, own + 0.45 * _eased(np.clip((runs[:, 2] - 0.9) / 0.06, 0.0, 1.0)), side)
                tone = np.where(known[:, None], np.array(look.shadow) ** 0.8, tone)
            out = out * (1.0 + much * (dark[:, None] * (np.array(look.shadow) ** 0.45 - 1.0) + 0.1 * pale[:, None]))
            out = out * (1.0 + much * side[:, None] * (tone - 1.0))
            sheen = _ring(places, plain[piece], head[0], head[1], head[2], streak, runs)[:, None]
            light = np.clip(out * 1.35 + 0.16 * (1.0 - out), 0.0, 1.0)  # of its own colour: a white one is a hole
            out = out + 0.85 * sheen * (light - out)
        out = was + here[piece, None] * (out - was)
        values = encoded(np.clip(out, 0.0, 1.0)) * scale
        new[texels, :3] = np.round(values) if scale == 255.0 else values

    _ = in_pieces(len(here), colour)
    new = new.reshape(pixels.shape)
    _bled(new, np.bincount(laid.texels, minlength=size * size).reshape(size, size) > 0)
    write_part(image, 0, 0, new)
    image[PAINTED] = True
    # Of each texel of the masks, the share that is of this kind.
    rows, columns = np.divmod(laid.texels, size)
    spots = (rows * small // size) * small + columns * small // size
    count = np.bincount(spots, minlength=small * small)
    covered = (count > 0).reshape(small, small)
    count = np.maximum(count, 1)
    where = (np.bincount(spots, here, small * small) / count).reshape(small, small).astype(np.float32)
    shining = gloss * where
    if look.metal <= 0.0 and name != "GEM":  # the same shine is much louder on something dark
        light = np.bincount(spots, new[rows, columns, :3].astype(np.float32) @ np.array((0.3, 0.6, 0.1), dtype=np.float32) / scale, small * small) / count
        shining = shining * (0.2 + 0.8 * light.reshape(small, small)).astype(np.float32)
    for picture in (shining, where):
        _bled(picture[..., None], covered)
    return shining, hidden * much, where, small


def _bled(picture: npt.NDArray[Any], covered: Bools) -> None:
    """Carry the colours of a picture out over the edges of its pieces, in place: else what was there before shows along each seam."""
    bleed(picture, covered.copy(), ~covered)


def _thickness(obj: bpy.types.Object) -> float:
    """About how many metres thick a thing is, by its volume and its surface: as thick as a rod, twice as thick as a plate. 0 of a sheet."""
    mesh = cast(bpy.types.Mesh, obj.data)
    if _is_open(obj, 0.05):
        return 0.0
    mesh.calc_loop_triangles()
    corners, places = np.empty(3 * len(mesh.loop_triangles), dtype=np.int32), np.empty(3 * len(mesh.vertices), dtype=np.float32)
    mesh.loop_triangles.foreach_get("vertices", cast(Any, corners))
    mesh.vertices.foreach_get("co", cast(Any, places))
    a, b, c = (places.reshape(-1, 3).astype(np.float64)[corners.reshape(-1, 3)[:, k]] for k in range(3))
    across = np.cross(b - a, c - a)
    area = 0.5 * float(np.linalg.norm(across, axis=1).sum())
    scale = float(np.prod(np.abs(np.array(obj.matrix_world.to_scale()[:])))) ** (1.0 / 3.0)
    return 4.0 * scale * abs(float(np.einsum("nk,nk->", a - a.mean(axis=0), across))) / 6.0 / max(area, 1e-12)


def _texel(laid: _Laid) -> float:
    """About how many metres a texel is wide."""
    mesh = cast(bpy.types.Mesh, laid.obj.data)
    areas = np.empty(len(mesh.polygons), dtype=np.float32)
    mesh.polygons.foreach_get("area", areas)
    scale = float(np.prod(np.abs(np.array(laid.obj.matrix_world.to_scale()[:])))) ** (2.0 / 3.0)
    return math.sqrt(float(areas.sum()) * scale / max(len(laid.texels), 1))


def _masks(work: Work, obj: bpy.types.Object, glint: Floats32, hidden: Floats32, where: Floats32, size: int, *, before_name: str | None, partly: bool) -> str:
    """The picture of masks: red where it shines, green where shadow begins, blue where it is metal, alpha which tint."""
    values = np.zeros((size, size, 4), dtype=np.uint8)
    values[..., 0] = np.round(255.0 * np.clip(glint * (1.0 - 0.7 * hidden), 0.0, 1.0))
    values[..., 1] = np.round(255.0 * np.clip(0.5 + 0.3 * np.clip(hidden - 0.25, 0.0, 1.0), 0.0, 1.0))
    old = None if before_name is None else bpy.data.images.get(before_name)
    if partly and old is not None and tuple(old.size) == (size, size):
        rest = read_part(old, 0, 0, size, size)
        if rest.dtype == np.uint8 and rest.shape[2] == 4:
            values[..., 0] = np.where(where > 0.5, values[..., 0], rest[..., 0])
            values[..., 1] = np.maximum(values[..., 1], rest[..., 1])
    image = bpy.data.images.new(f"{obj.name}_masks", size, size, alpha=True, is_data=True)
    work.journal.made.append(image)
    image.alpha_mode = 'CHANNEL_PACKED'
    write_part(image, 0, 0, values)
    return image.name
