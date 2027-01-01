# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
The pictures ``agent.hand`` shows: a view shaded so that its forms can be read, with the pixel numbers a
model needs to point at it. Everything is drawn from the visibility buffer, on the CPU.
"""

from __future__ import annotations

__all__ = ("BACKGROUND", "JUMP", "MODES", "Paints", "Picture", "base_socket", "blurred", "colours_on", "disc", "draw", "edge_lines", "encoded", "goes_on",
           "hollows", "lay_over", "line", "outline_of", "paints_of", "rulers", "seen_base", "seen_colours", "seen_values", "skin", "texels", "whole_skin")

import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, cast

import bpy
import numpy as np
import numpy.typing as npt

from .. import image
from .._eye import Sight, by_part
from .._links import components
from ._pixels import read_part
from ._work import LOCK, SHEER, linear

if TYPE_CHECKING:
    from ..toon import ToonSettings

Floats = npt.NDArray[np.float64]
Bools = npt.NDArray[np.bool_]
Picture = npt.NDArray[np.float32]

#: What ``look`` can draw: CLAY (form alone), COLOUR (the materials' own colours, softly lit), FLAT (the
#: colours alone, as painted), TOON (as ``agent.toon`` shades), LIT (as a game shows it, ``_lit``), NORMAL, SILHOUETTE.
MODES = ("CLAY", "COLOUR", "FLAT", "TOON", "LIT", "NORMAL", "SILHOUETTE")

#: Pixels: neighbours whose depths are further apart than so many of them may be two things, one before the other.
JUMP = 14.0
BACKGROUND = (0.23, 0.24, 0.26)
_PLAIN = np.array((0.8, 0.8, 0.8))
_FEW_PIECES = 256  # a mesh of more is a crown of leaves or a field of grass, not things joined
_MOST_JOINED = 1_000_000  # vertices


# -- Colours of materials -------------------------------------------------------------------------


@dataclass(eq=False)
class Paints:
    """Where the base colour of a material comes from."""

    colour: Floats = field(default_factory=_PLAIN.copy)  # as displayed (sRGB)
    image: bpy.types.Image | None = None
    uv_map: str | None = None
    attribute: str | None = None


def encoded(linear: npt.ArrayLike) -> Floats:
    """Linear colours as displayed (sRGB)."""
    x = np.clip(np.asarray(linear, dtype=np.float64), 0.0, 1.0)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1.0 / 2.4) - 0.055)


def _behind(socket: Any, deep: int = 0) -> Any:
    """The first node that gives a colour of its own behind a socket: an image, an attribute or a plain colour."""
    if deep > 8 or not socket.is_linked:
        return None
    node = socket.links[0].from_node
    if node.type in {'TEX_IMAGE', 'ATTRIBUTE', 'VERTEX_COLOR', 'RGB'}:
        return node
    ways = [entry for entry in node.inputs if entry.is_linked and entry.type in {'RGBA', 'VALUE', 'VECTOR'}]
    ways.sort(key=lambda entry: entry.type != 'RGBA')
    for entry in ways:
        found = _behind(entry, deep + 1)
        if found is not None:
            return found
    return None


def base_socket(material: bpy.types.Material) -> Any:
    """The socket a material's base colour goes into, if it has one that can be told."""
    tree = material.node_tree
    if tree is None:
        return None
    shaders = [node for node in tree.nodes if node.inputs.get("Base Color") is not None]
    return shaders[0].inputs["Base Color"] if shaders else next(
        (node.inputs["Color"] for node in tree.nodes if node.type in {'EMISSION', 'BSDF_DIFFUSE'}), None)


def paints_of(material: bpy.types.Material | None) -> Paints:
    """Where a material's base colour comes from, as far as can be told without rendering it."""
    if material is None:
        return Paints()
    fallback = Paints(encoded(material.diffuse_color[:3]))
    base = base_socket(material)
    if base is None:
        return fallback
    if not base.is_linked:
        return Paints(encoded(base.default_value[:3]))
    node = _behind(base)
    if node is None:
        return fallback
    if node.type == 'RGB':
        return Paints(encoded(node.outputs[0].default_value[:3]))
    if node.type == 'TEX_IMAGE':
        way = node.inputs["Vector"]
        source = way.links[0].from_node if way.is_linked else None
        uv = source.uv_map if source is not None and source.type == 'UVMAP' and source.uv_map else None
        return Paints(image=node.image, uv_map=uv) if node.image is not None else fallback
    name = node.attribute_name if node.type == 'ATTRIBUTE' else node.layer_name
    return Paints(attribute=name)


@dataclass(eq=False)
class _Skin:
    """What a mesh's colours are looked up by."""

    paints: list[Paints]
    corners: npt.NDArray[np.int32]  # T x 3
    uvs: dict[str, npt.NDArray[np.float32]]
    attributes: dict[str, tuple[str, npt.NDArray[np.float32]]]
    #: Which vertices belong to the face, by the name of the attribute that says so (``whole_skin``).
    faces: dict[str, npt.NDArray[np.float32]] = field(default_factory=dict[str, "npt.NDArray[np.float32]"])
    #: The UV map a render takes.
    uv_map: str | None = None
    #: How deep the sun shines into it at each vertex, in its own metres (``whole_skin``).
    sheer: npt.NDArray[np.float32] | None = None


def skin(mesh: bpy.types.Mesh) -> _Skin:
    """Read what colours a mesh (``_eye.see``'s ``extra``)."""
    paints = [paints_of(material) for material in mesh.materials] or [Paints()]
    corners = np.empty(3 * len(mesh.loop_triangles), dtype=np.int32)
    uvs: dict[str, npt.NDArray[np.float32]] = {}
    attributes: dict[str, tuple[str, npt.NDArray[np.float32]]] = {}
    if len(corners) and any(entry.image is not None or entry.attribute is not None for entry in paints):
        mesh.loop_triangles.foreach_get("loops", corners)
    default = next((layer.name for layer in mesh.uv_layers if layer.active_render), None)
    for entry in paints:
        if entry.image is not None:
            entry.uv_map = entry.uv_map if entry.uv_map and mesh.uv_layers.get(entry.uv_map) is not None else default
            layer = None if entry.uv_map is None else mesh.uv_layers.get(entry.uv_map)
            if layer is not None and layer.name not in uvs:
                out = np.empty(2 * len(mesh.loops), dtype=np.float32)
                layer.uv.foreach_get("vector", out)
                uvs[layer.name] = out.reshape(-1, 2)
        elif entry.attribute is not None and entry.attribute not in attributes:
            found = cast(Any, mesh.color_attributes.get(entry.attribute) if entry.attribute else mesh.color_attributes.active_color)
            if found is not None:
                out = np.empty(4 * len(found.data), dtype=np.float32)
                found.data.foreach_get("color_srgb", out)
                attributes[entry.attribute] = (found.domain, out.reshape(-1, 4))
    return _Skin(paints, corners.reshape(-1, 3), uvs, attributes)


def whole_skin(mesh: bpy.types.Mesh) -> _Skin:
    """``skin``, and what the toon look's other pictures are looked up by."""
    from .. import toon

    out = skin(mesh)
    out.uv_map = next((layer.name for layer in mesh.uv_layers if layer.active_render), None)
    if len(out.corners) and len(mesh.uv_layers):
        loops = np.empty(out.corners.size, dtype=np.int32)
        mesh.loop_triangles.foreach_get("loops", loops)
        out.corners = loops.reshape(-1, 3)
    for layer in mesh.uv_layers:
        if layer.name not in out.uvs:
            values = np.empty(2 * len(mesh.loops), dtype=np.float32)
            layer.uv.foreach_get("vector", values)
            out.uvs[layer.name] = values.reshape(-1, 2)
    face = cast(Any, mesh.attributes.get(toon.FACE_ATTRIBUTE))
    if face is not None and face.domain == 'POINT' and face.data_type == 'FLOAT':
        values = np.empty(len(mesh.vertices), dtype=np.float32)
        face.data.foreach_get("value", values)
        out.faces[toon.FACE_ATTRIBUTE] = values
    sheer = cast(Any, mesh.attributes.get(SHEER))
    if sheer is not None and sheer.domain == 'POINT' and sheer.data_type == 'FLOAT':
        out.sheer = np.empty(len(mesh.vertices), dtype=np.float32)
        sheer.data.foreach_get("value", out.sheer)
    return out


def seen_values(sight: Sight, part: int, name: str | None, uv_map: str | None, rows: Any, columns: Any, triangle: Any,
                mirrored: float | None = None) -> Floats | None:
    """What a picture of numbers, such as a toon look's masks, holds at pixels of one part (seen with ``whole_skin``): RGBA. ``mirrored``:
    read on the other side of this u."""
    source = None if name is None else bpy.data.images.get(name)
    own = cast(_Skin, sight.table(part).extra)
    uvs = own.uvs.get(uv_map or "", own.uvs.get(own.uv_map or ""))
    wide, tall = (0, 0) if source is None else (int(source.size[0]), int(source.size[1]))
    if source is None or uvs is None or not wide * tall:
        return None
    b = sight.weights[rows, columns].astype(np.float64)
    spots = np.einsum("nk,nkj->nj", np.column_stack([1.0 - b[:, 0] - b[:, 1], b]), uvs[own.corners[triangle]])
    if mirrored is not None:
        spots[:, 0] = 2.0 * mirrored - spots[:, 0]
    x, y = spots[:, 0] * wide - 0.5, spots[:, 1] * tall - 0.5
    left, low = np.floor(x).astype(np.int64), np.floor(y).astype(np.int64)
    fx, fy = (x - left)[:, None], (y - low)[:, None]
    pixels = read_part(source, 0, 0, wide, tall)
    scale = 1.0 / 255.0 if pixels.dtype == np.uint8 else 1.0
    out = np.zeros((len(spots), pixels.shape[2]))
    for right, up, share in ((0, 0, (1.0 - fx) * (1.0 - fy)), (1, 0, fx * (1.0 - fy)), (0, 1, (1.0 - fx) * fy), (1, 1, fx * fy)):
        out += share * scale * pixels[(low + up) % tall, (left + right) % wide]
    return out if out.shape[1] == 4 else np.column_stack([np.repeat(out[:, :1], 3, axis=1) if out.shape[1] < 3 else out[:, :3], np.ones(len(out))])


def texels(source: bpy.types.Image, uv: Floats) -> Floats | None:
    """An image's colours at places, as displayed. Only the part of it that they take up is read."""
    wide, tall = source.size
    if wide * tall == 0:
        return None
    x, y = np.floor(uv[:, 0] * wide).astype(np.int64) % wide, np.floor(uv[:, 1] * tall).astype(np.int64) % tall
    left, low = int(x.min()), int(y.min())
    pixels = read_part(source, left, low, int(x.max()) + 1 - left, int(y.max()) + 1 - low)[y - low, x - left]
    pixels = np.repeat(pixels[:, :1], 3, axis=1) if pixels.shape[1] < 3 else pixels[:, :3]
    if pixels.dtype == np.uint8:
        return pixels / 255.0
    out = pixels.astype(np.float64)
    return out if getattr(source.colorspace_settings, "name", "") == 'sRGB' else encoded(out)


def _smooth_texels(source: bpy.types.Image, uv: Floats) -> Floats | None:
    """An image's colours between its texels, as displayed."""
    wide, tall = source.size
    x, y = uv[:, 0] * wide - 0.5, uv[:, 1] * tall - 0.5
    left, low = np.floor(x), np.floor(y)
    fx, fy = (x - left)[:, None], (y - low)[:, None]
    out: Any = 0.0
    for right, up, share in ((0, 0, (1.0 - fx) * (1.0 - fy)), (1, 0, fx * (1.0 - fy)), (0, 1, (1.0 - fx) * fy), (1, 1, fx * fy)):
        found = texels(source, np.column_stack([(left + right + 0.5) / max(wide, 1), (low + up + 0.5) / max(tall, 1)]))
        if found is None:
            return None
        out = out + share * found
    return out


def colours_on(own: _Skin, slots: npt.NDArray[Any], triangles: npt.NDArray[Any], verts: npt.NDArray[Any], weights: Floats) -> Floats:
    """The base colour at places of a mesh, as displayed: each on a triangle of it, by the weights of its corners."""
    out = np.tile(_PLAIN, (len(slots), 1))
    slots = np.clip(slots, 0, len(own.paints) - 1)
    for index in np.unique(slots).tolist():
        paint, at = own.paints[index], np.flatnonzero(slots == index)
        colour: Any = paint.colour
        if paint.image is not None and paint.uv_map in own.uvs:
            found = _smooth_texels(paint.image, np.einsum("nk,nkj->nj", weights[at], own.uvs[paint.uv_map][own.corners[triangles[at]]]))
            colour = colour if found is None else found
        elif paint.attribute in own.attributes:
            domain, values = own.attributes[paint.attribute]
            index_of = own.corners[triangles[at]] if domain == 'CORNER' else verts[at]
            colour = np.einsum("nk,nkj->nj", weights[at], values[index_of][..., :3])
        out[at] = colour
    return np.clip(out, 0.0, 1.0)


def _colours(sight: Sight, rows: Any, columns: Any, part: Any, face: Any, *, smooth: bool = False) -> Floats:
    """The base colour at pixels that show something, as displayed; ``smooth``: between the texels where these are larger than a pixel."""
    out = np.tile(_PLAIN, (len(rows), 1))
    # Where each image shows and at which UVs: copies of a thing share it, so it is read once, at the end.
    images: dict[str, tuple[bpy.types.Image, list[Any], list[Floats]]] = {}
    for k, here in by_part(part):
        table = sight.table(k)
        own = cast(_Skin, table.extra)
        slot = np.clip(table.materials[face[here]], 0, len(own.paints) - 1)
        b = sight.weights[rows[here], columns[here]].astype(np.float64)
        weights = np.column_stack([1.0 - b[:, 0] - b[:, 1], b])
        triangle = sight.triangle[rows[here], columns[here]]
        for index in np.unique(slot).tolist():
            paint, at = own.paints[index], slot == index
            colour: Any = paint.colour
            if paint.image is not None and paint.uv_map in own.uvs:
                _image, spots, places = images.setdefault(paint.image.name_full, (paint.image, [], []))
                spots.append(here[at])
                places.append(np.einsum("nk,nkj->nj", weights[at], own.uvs[paint.uv_map][own.corners[triangle[at]]]))
            elif paint.attribute in own.attributes:
                domain, values = own.attributes[paint.attribute]
                index_of = own.corners[triangle[at]] if domain == 'CORNER' else table.verts[triangle[at]]
                colour = np.einsum("nk,nkj->nj", weights[at], values[index_of][..., :3])
            out[here[at]] = colour
    for source, spots, places in images.values():
        uv, at = np.concatenate(places), np.concatenate(spots)
        found = texels(source, uv)
        if found is None:
            continue
        if smooth and len(uv) > 1:
            size = np.array(source.size[:])
            step = np.abs(np.diff(uv, axis=0, append=uv[-1:]) * size).max(axis=1)
            large = np.flatnonzero(step < 0.75)
            if len(large):
                between = _smooth_texels(source, uv[large])
                if between is not None:
                    found[large] = between
        out[at] = found
    return np.clip(out, 0.0, 1.0)


def seen_base(sight: Sight, rows: Any, columns: Any, *, smooth: bool = False) -> Floats:
    """The base colour at pixels that show something, as displayed; ``smooth``: as a renderer has it, between the texels."""
    part = sight.part[rows, columns]
    face = np.empty(len(part), dtype=np.int32)
    triangle = sight.triangle[rows, columns]
    for k, here in by_part(part):
        face[here] = sight.table(k).faces[triangle[here]]
    return _colours(sight, rows, columns, part, face, smooth=smooth)


def seen_colours(sight: Sight, spots: Floats) -> Floats:
    """The base colour round pixels as displayed, NaN where nothing shows; ``sight``: seen with ``skin``."""
    out = np.full((len(spots), 3), np.nan)
    tall, wide = sight.part.shape
    for k, spot in enumerate(np.floor(spots).astype(np.int64)):
        x, y = spot.tolist()
        if not (0 <= x < wide and 0 <= y < tall) or sight.part[y, x] < 0:
            continue
        rows, columns = np.nonzero(sight.part[max(y - 1, 0):y + 2, max(x - 1, 0):x + 2] == sight.part[y, x])
        rows, columns = rows + max(y - 1, 0), columns + max(x - 1, 0)
        part, face, _places, _normals = sight.at(rows, columns)
        out[k] = np.median(_colours(sight, rows, columns, part, face), axis=0)
    return out


# -- Shading --------------------------------------------------------------------------------------


def blurred(values: npt.NDArray[Any], reach: int) -> npt.NDArray[Any]:
    """The mean of a square of pixels round each."""
    for axis in (0, 1):
        moved = np.moveaxis(values, axis, 0)
        padded = np.concatenate([np.repeat(moved[:1], reach + 1, axis=0), moved, np.repeat(moved[-1:], reach, axis=0)])
        total = np.cumsum(padded, axis=0)
        values = np.moveaxis((total[2 * reach + 1:] - total[:-2 * reach - 1]) / (2 * reach + 1), 0, axis)
    return values


def hollows(sight: Sight, covered: Bools, normals: Floats) -> Floats:
    """How far each pixel lies behind what is on both sides of it, 0 to 1: folds and joints darken, as in soft light.
    Only what is near counts, so that a tree casts no halo on the hills beyond it. ``normals``: of the covered pixels, toward the
    viewer; where they run on evenly, a kink is only a border between two faces of a mesh that is seen as smooth."""
    size = max(covered.shape)
    reaches = (max(2, size // 200), max(4, size // 64))
    edge = reaches[-1]
    depth = np.pad(np.where(covered, sight.depth, np.inf).astype(np.float32), edge, constant_values=np.inf)
    tall, wide = covered.shape
    here = depth[edge:edge + tall, edge:edge + wide]
    pixel = np.float32(sight.view.pixel_size(1.0))
    dark = np.zeros(covered.shape, dtype=np.float32)
    turn = sight.view.view_to_world[:3, :3]
    fall = np.zeros((2, tall, wide), dtype=np.float32)  # how fast it runs away from the eye, to the right and down
    fall[:, covered] = (normals @ (turn[:, :2] * (1.0, -1.0)) / np.maximum(normals @ turn[:, 2], 0.15)[:, None]).T
    with np.errstate(invalid="ignore"):
        scale = 1.0 / (pixel * here) if sight.view.perspective else 1.0 / pixel
        for reach in reaches:
            slant = max(round(0.7 * reach), 1)
            for x, y in ((reach, 0), (0, reach), (slant, slant), (slant, -slant)):
                a = (here - depth[edge + y:edge + y + tall, edge + x:edge + x + wide]) * scale
                b = (here - depth[edge - y:edge - y + tall, edge - x:edge - x + wide]) * scale
                behind = (a + b) * np.float32(0.5 / reach)
                near = 1.0 - np.maximum(np.abs(a), np.abs(b)) / np.float32(7.0 * reach)  # less and less: a limit would be seen
                felt = np.where(near > 0.0, np.clip(1.06 * behind - 0.06, 0.0, 1.0) * np.minimum(1.6 * near, 1.0), 0.0)  # not the facets of a bend
                rows, columns = np.nonzero((felt > 0.0) & (behind < 0.4))
                if len(rows):
                    one = (np.clip(rows + y, 0, tall - 1), np.clip(columns + x, 0, wide - 1))
                    other = (np.clip(rows - y, 0, tall - 1), np.clip(columns - x, 0, wide - 1))
                    same = (sight.part[one] == sight.part[rows, columns]) & (sight.part[other] == sight.part[rows, columns])
                    bent = -(x * (fall[0][one] - fall[0][other]) + y * (fall[1][one] - fall[1][other])) / np.float32(4.0 * reach)
                    kept = 2.5 * np.maximum(bent, 0.0) + 4.0 * np.maximum(behind[rows, columns] - 0.3, 0.0)
                    felt[rows, columns] *= np.where(same, np.minimum(kept / behind[rows, columns], 1.0), 1.0)
                dark += felt
    soft = blurred(dark, 1)
    return np.where(covered, np.clip(0.2 * soft, 0.0, 1.0), 0.0)


def goes_on(places: Floats, normals: Floats, others: Floats, their_normals: Floats, fine: Floats) -> Bools:
    """Whether places beside each other in the picture, far apart in depth, lie on one surface all the same: one flat on the
    other, or a flat thing seen at a slant. ``fine``: a pixel's size there."""
    step = places - others
    gap = np.maximum(np.abs(np.einsum("nk,nk->n", step, normals)), np.abs(np.einsum("nk,nk->n", step, their_normals)))
    return (np.einsum("nk,nk->n", normals, their_normals) > 0.9) & (gap < 3.0 * fine)


def _pieces(sight: Sight) -> npt.NDArray[np.int64]:
    """A number for each pixel's thing, another for each piece of a mesh that is joined from a few, such as locks of hair."""
    ids = sight.part.astype(np.int64) * _FEW_PIECES
    for k, here in by_part(sight.part.reshape(-1)):
        verts = sight.table(k).verts
        count = len(sight.table(k).positions)
        if count > _MOST_JOINED:
            continue
        label = components(count, np.concatenate([verts[:, :2], verts[:, 1:]]))
        kinds, piece = np.unique(label[verts[sight.triangle.reshape(-1)[here], 0]], return_inverse=True)
        if len(kinds) < _FEW_PIECES:
            ids.reshape(-1)[here] += piece
    return ids


def _edges(sight: Sight, covered: Bools, places: Floats, normals: Floats, step: Picture | None = None) -> Bools:
    """Where one thing, or one piece of a joined one, ends in front of another; ``places`` and ``normals`` are those of the
    covered pixels. ``step`` takes how far off, in metres, what lies behind is there. Where two pieces lie nearly flush, as a
    trim on its cloth, the line is all along on the one that is in front for the most part, and is there or not for a whole
    stretch: pixel by pixel it would be dots."""
    ids = _pieces(sight)
    depth = np.where(covered, sight.depth, 1e30)
    view = sight.view
    pixel = depth * view.pixel_size(1.0) if view.perspective else np.full(depth.shape, view.pixel_size(1.0))
    index = np.full(ids.shape, -1, dtype=np.int64)
    index[covered] = np.arange(len(places))
    found, apart = np.zeros(ids.shape, dtype=np.bool_), np.zeros(ids.shape, dtype=np.bool_)
    met: list[tuple[int, Any, Any, Any]] = []
    kept: list[Any] = []
    flush: list[tuple[Any, Any, Any, Any]] = []
    borders = [np.zeros(ids.shape, dtype=np.float32) for _ in range(2)]  # where pieces meet, and where that is lined: the flush ones go with the rest
    count = int(ids.max(initial=0)) + 1
    for axis in (0, 1):
        a, b = np.moveaxis(ids, axis, 0), np.moveaxis(depth, axis, 0)
        c, k = np.moveaxis(pixel, axis, 0), np.moveaxis(index, axis, 0)
        fine = np.minimum(c[1:], c[:-1])
        jump = (a[1:] != a[:-1]) | (np.abs(b[1:] - b[:-1]) > JUMP * fine)
        border = (a[1:] != a[:-1]) & (k[1:] >= 0) & (k[:-1] >= 0)
        meets = border & (np.abs(b[1:] - b[:-1]) < 6.0 * fine)
        both = np.nonzero(jump & (k[1:] >= 0) & (k[:-1] >= 0))
        one, other = k[1:][both], k[:-1][both]
        jump[both] = ~goes_on(places[one], normals[one], places[other], normals[other], fine[both])
        nearer = b[1:] < b[:-1]
        close = np.nonzero(meets)
        np.moveaxis(borders[0], axis, 0)[1:] += border
        np.moveaxis(borders[1], axis, 0)[1:] += border & jump
        one, other = a[1:][close].astype(np.int64), a[:-1][close].astype(np.int64)
        met.append((axis, jump, nearer, b))
        kept.append(meets)
        flush.append((close, np.minimum(one, other) * count + np.maximum(one, other), one > other, (b[1:] - b[:-1])[close] / fine[close]))
    _pairs, which = np.unique(np.concatenate([entry[1] for entry in flush]), return_inverse=True)
    ahead = np.bincount(which, np.concatenate([np.where(entry[2], entry[3], -entry[3]) for entry in flush])) < 0.0  # of a pair, the later one
    start = 0
    # How far off the next thing is found to be goes up and down with each step of a border that runs aslant: a stretch is longer than one.
    lined = blurred(borders[1], 12) > 0.2 * blurred(borders[0], 12)
    for (axis, jump, nearer, b), meets, (close, _keys, later, _gaps) in zip(met, kept, flush, strict=True):
        nearer[close] = ahead[which[start:start + len(later)]] == later
        start += len(later)
        jump[meets] = np.moveaxis(lined, axis, 0)[1:][meets]
        out = np.moveaxis(found, axis, 0)
        out[1:] |= jump & nearer
        out[:-1] |= jump & ~nearer
        things = np.moveaxis(sight.part, axis, 0)
        two = jump & (things[1:] != things[:-1])
        out = np.moveaxis(apart, axis, 0)
        out[1:] |= two
        out[:-1] |= two
        if step is not None:
            far, gap = np.moveaxis(step, axis, 0), np.where(jump, np.minimum(np.abs(b[1:] - b[:-1]), 1e6), 0.0).astype(np.float32)
            np.maximum(far[1:], np.where(nearer, gap, 0.0), out=far[1:])
            np.maximum(far[:-1], np.where(nearer, 0.0, gap), out=far[:-1])
    found &= covered
    return found & ~_crumbs(found, apart)


def _crumbs(lined: Bools, apart: Bools | None = None) -> Bools:
    """The bits of line that reach too short a way to say anything, where a fold just covers itself or one lock another: nobody
    would draw them, and small rings and dots look like dirt. What parts two things (``apart``), such as a small one from what it
    lies on, is no crumb."""
    rows, columns = np.nonzero(lined)
    out = np.zeros_like(lined)
    if not len(rows):
        return out
    index = np.full((lined.shape[0] + 1, lined.shape[1] + 2), -1, dtype=np.int64)
    index[rows, columns + 1] = np.arange(len(rows))
    pairs: list[npt.NDArray[np.int64]] = []
    for down, right in ((0, 1), (1, -1), (1, 0), (1, 1)):
        beside = index[rows + down, columns + 1 + right]
        there = beside >= 0
        pairs.append(np.column_stack([np.flatnonzero(there), beside[there]]))
    label = components(len(rows), np.concatenate(pairs))
    reach = np.zeros(len(rows), dtype=np.int64)
    for along in (rows, columns):
        least, most = np.full(len(rows), len(index) + index.shape[1]), np.full(len(rows), -1)
        np.minimum.at(least, label, along)
        np.maximum.at(most, label, along)
        reach = np.maximum(reach, most - least + 1)
    crumb = reach < max(lined.shape) // 50
    if apart is not None:
        crumb &= np.bincount(label, apart[rows, columns], len(rows)) == 0
    short = crumb[label]
    out[rows[short], columns[short]] = True
    return out


def _wires(sight: Sight, faces: npt.NDArray[np.int32]) -> Bools:
    """The borders between faces."""
    found = np.zeros(faces.shape, dtype=np.bool_)
    found[:, 1:] |= (faces[:, 1:] != faces[:, :-1]) & (sight.part[:, 1:] == sight.part[:, :-1])
    found[1:] |= (faces[1:] != faces[:-1]) & (sight.part[1:] == sight.part[:-1])
    return found & (sight.part >= 0)


def draw(sight: Sight, mode: str, *, wire: bool, light: Sequence[float] | None = None) -> Picture:
    """The view as a picture, top row first (TOON: as ``agent.toon`` shades what has no settings of its own)."""
    view = sight.view
    top = np.empty((view.height, view.width, 4), dtype=np.float32)
    top[...] = (*BACKGROUND, 1.0)
    covered = sight.part >= 0
    if not covered.any():
        return top
    rows, columns = np.nonzero(covered)
    part, face, places, normals = sight.at(rows, columns)
    turn = view.view_to_world[:3, :3]
    facing = np.where(np.einsum("nk,k->n", normals, turn[:, 2])[:, None] < -0.2, -normals, normals)
    if mode == "SILHOUETTE":
        top[rows, columns, :3] = 1.0
        return top
    if mode == "NORMAL":
        top[rows, columns, :3] = np.clip(0.5 + 0.5 * (facing @ turn), 0.0, 1.0)
        return top
    colours = np.full((len(rows), 3), 0.72) if mode == "CLAY" else _colours(sight, rows, columns, part, face)
    if mode == "TOON":
        return _as_toon(sight, top, covered, colours, places, facing, light)
    if mode != "FLAT":
        main = turn @ np.array((-0.45, 0.6, 0.66)) if light is None else np.asarray(light, dtype=np.float64)
        main = main / np.linalg.norm(main)
        wrap = np.clip(0.5 + 0.5 * (facing @ main), 0.0, 1.0)
        sky = np.clip(0.5 + 0.5 * facing[:, 2], 0.0, 1.0)
        # Clay is lit to show its form; colours are to be seen, so their shadows are light.
        shade = 0.2 + 0.62 * wrap ** 1.7 + 0.22 * sky if mode == "CLAY" else 0.42 + 0.5 * wrap ** 1.5 + 0.13 * sky
        shade *= 1.0 - 0.55 * hollows(sight, covered, facing)[rows, columns]
        colours = colours * np.clip(shade, 0.0, 1.15)[:, None]
    top[rows, columns, :3] = np.clip(colours, 0.0, 1.0)
    if mode != "FLAT":
        ends = _edges(sight, covered, places, facing)
        crowd = blurred(ends.astype(np.float32), max(3, max(ends.shape) // 160))[ends]
        top[ends, :3] *= 0.4 + 0.6 * np.clip(4.0 * crowd - 0.8, 0.0, 1.0)[:, None]  # fine things, such as grass, would go black
    if wire:
        faces = np.full(covered.shape, -1, dtype=np.int32)
        faces[rows, columns] = face
        lines = _wires(sight, faces)
        if lines.sum() < 0.45 * covered.sum():  # closer together than that they hide the form
            top[lines, :3] = 0.55 * top[lines, :3] + 0.45 * np.array((0.05, 0.12, 0.3), dtype=np.float32)
    return top


def is_simple_toon(settings: ToonSettings, obj: bpy.types.Object) -> bool:
    """Whether a toon look is no more than bands of light, a rim and an outline, which ``draw`` does by itself."""
    from .. import toon

    return not any((settings.ilm, settings.sdf, settings.highlight, settings.alpha_attribute, settings.hair_shadow, settings.ramp_tints,
                    settings.draw_over, settings.alpha_from_base_color, toon.POLISH_KEY in obj)) and not any(
        slot.material is not None and toon.OVERLAY_KEY in slot.material for slot in obj.material_slots)


def _as_toon(sight: Sight, top: Picture, covered: Bools, colours: Floats, places: Floats, facing: Floats, light: Sequence[float] | None) -> Picture:
    """Two bands of light and thin outlines, by the formulas of the toon material: with each thing's own settings, and as they
    start for what has none."""
    from .. import toon

    main = np.asarray(toon._toon_light_direction() if light is None else light, dtype=np.float64)  # pyright: ignore[reportPrivateUsage]
    main = main / np.linalg.norm(main)
    part = sight.part[covered]
    plain = toon.ToonSettings()
    looks = [toon.settings_of(entry.owner) or plain for entry in sight.parts]
    soft = np.array([max(own.shadow_softness, 1e-4) for own in looks])[part]
    x = np.clip((0.5 * (facing @ main) + soft) / (2.0 * soft), 0.0, 1.0)
    lit = (x * x * (3.0 - 2.0 * x))[:, None]
    tint = np.array([own.shadow_tint[:3] for own in looks])[part]
    base = linear(colours)
    shaded = base * (tint + (1.0 - tint) * lit)
    rims = np.array([own.rim for own in looks])
    if rims[part].any():
        view = sight.view
        away = view.eye - places if view.perspective else np.broadcast_to(-view.direction, places.shape)
        turned = 1.0 - np.einsum("nk,nk->n", facing, away) / np.maximum(np.linalg.norm(away, axis=1), 1e-12)
        x = np.clip((turned - 0.55) / 0.2, 0.0, 1.0)[:, None]
        shaded += x * x * (3.0 - 2.0 * x) * lit * rims[part][:, None] * base
    top[covered, :3] = encoded(np.clip(shaded, 0.0, 1.0))
    ink = [own.outline_color[:3] for own in looks]
    edge_lines(sight, top, covered, places, facing, encoded(np.array(ink)), [own.outline_width for own in looks])
    return top


def _inside_faces(sight: Sight, covered: Bools) -> Bools | None:
    """Where the faces of figures are (their toon look's face group), eyes and mouths with them; None for none (seen without ``whole_skin``)."""
    from .. import toon

    out: Bools | None = None
    for k in np.unique(sight.part[covered]).tolist():
        weights = getattr(sight.table(k).extra, "faces", {}).get(toon.FACE_ATTRIBUTE)
        if weights is None or not weights.any():
            continue
        rows, columns = np.nonzero(sight.part == k)
        own = np.zeros(covered.shape, dtype=np.float32)
        own[rows, columns] = weights[sight.table(k).verts[sight.triangle[rows, columns]]].min(axis=1) > 0.5
        on_it = own > 0.0
        if not on_it.any():
            continue
        # What is let into it or lies on it is closed over: eyes and lashes are things of their own.
        reach = min(math.ceil(0.014 / max(sight.view.pixel_size(float(np.median(sight.depth[on_it]))), 1e-12)), max(covered.shape) // 4)
        closed = blurred((blurred(own, reach) > 1e-6).astype(np.float32), reach) > 1.0 - 1e-4
        out = closed | on_it if out is None else out | closed | on_it
    return out


def _borders(part: npt.NDArray[np.int32]) -> Bools:
    """Which pixels lie beside one of another thing, or of none."""
    out = np.zeros(part.shape, dtype=np.bool_)
    for axis in (0, 1):
        both, these = np.moveaxis(out, axis, 0), np.moveaxis(part, axis, 0)
        other = these[1:] != these[:-1]
        both[1:] |= other
        both[:-1] |= other
    return out


_WIDEST_LINE = 6.0  # pixels: how far a line grows to each side of where it is drawn


def edge_lines(sight: Sight, top: Picture, covered: Bools, places: Floats, facing: Floats, ink: Floats, widths: Sequence[float]) -> None:
    """Draw round things and pieces of them, in place: ``ink`` and ``widths`` (metres, 0 for no line) of each part."""
    part = sight.part[covered]
    drawn = np.asarray(widths, dtype=np.float64)
    if not drawn[part].any():
        return
    hair = np.array([LOCK in entry.owner for entry in sight.parts])
    still = _inside_faces(sight, covered)
    step = np.zeros(covered.shape, dtype=np.float32) if hair.any() or still is not None else None
    ends = _edges(sight, covered, places, facing, step)
    strong = np.ones(ends.shape, dtype=np.float32)
    if step is not None:  # a strand that lies on its lock has no line of its own, one that stands off it has
        lies = np.zeros(ends.shape, dtype=np.bool_)
        lies[covered] = hair[part]
        ends &= ~lies | (step > 0.002)
        # Its outline is whole; within it the locks part softly, the less the closer one lies on the next, or a head of hair is a heap of shards.
        within = lies & ~_borders(sight.part)
        strong[lies] = np.clip(step[lies] / 0.012, 0.35, 1.0)
        strong[within] = np.clip((step[within] - 0.002) / 0.018, 0.0, 0.5)
        if still is not None:  # a line round each eye would make it stare: a face has only those that are painted, and its outline
            ends &= ~still | lies | (step > 0.012)
        # What these rules leave of a line may be a dot here and there.
        ends &= ~(_crumbs(ends & (strong > 0.12)) & (lies if still is None else lies | still))
    crowd = blurred(ends.astype(np.float32), max(3, max(ends.shape) // 160))[ends]
    thick = 1.0 - np.clip(4.0 * crowd - 0.8, 0.0, 1.0)  # fine things, such as grass, would be all outline
    thick *= (drawn[sight.part[ends]] > 0.0) * strong[ends]
    top[ends, :3] += thick[:, None] * (ink[sight.part[ends]] - top[ends, :3])
    # As wide as it is where it is drawn: by how far off all of the picture is, a face would change its lines with the land behind it. And it
    # grows by less than a pixel at a time, or in a film all lines would grow and shrink at once.
    spans = sight.view.pixel_size(1.0) * (sight.depth[ends] if sight.view.perspective else 1.0)
    left = np.zeros(ends.shape, dtype=np.float32)  # pixels that a line still grows from here to each side
    left[ends] = np.clip(0.5 * (drawn[sight.part[ends]] / np.maximum(spans, 1e-12) - 1.0), 0.0, _WIDEST_LINE)
    while (left > 0.0).any():
        rows, columns = np.nonzero((blurred((left > 0.0).astype(np.float32), 1) > 0.05) & ~ends & covered)
        more, darkest = np.zeros(len(rows), dtype=np.float32), top[rows, columns, :3].copy()
        for r, c in [(r, c) for r in (-1, 0, 1) for c in (-1, 0, 1) if r or c]:
            from_r, from_c = np.clip(rows + r, 0, ends.shape[0] - 1), np.clip(columns + c, 0, ends.shape[1] - 1)
            its = left[from_r, from_c]
            darkest = np.where((its > 0.0)[:, None], np.minimum(darkest, top[from_r, from_c, :3]), darkest)
            more = np.maximum(more, its)
        top[rows, columns, :3] += np.minimum(more, 1.0)[:, None] * (darkest - top[rows, columns, :3])
        ends[rows, columns] = True
        left[...] = 0.0
        left[rows, columns] = np.maximum(more - 1.0, 0.0)


# -- Numbers and marks ----------------------------------------------------------------------------


def line(top: Picture, points: Floats, width: float, colour: Sequence[float], opacity: float = 1.0) -> None:
    """Draw a line through pixels (x, y) on a picture, in place."""
    points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    points = points[np.isfinite(points).all(axis=1)]
    if not len(points):
        return
    pieces = [points[:1]]
    for a, b in itertools.pairwise(points):
        steps = min(math.ceil(float(np.linalg.norm(b - a)) / max(0.35 * width, 0.7)), 4096)
        pieces.append(a + (b - a) * (np.arange(1, steps + 1) / max(steps, 1))[:, None])
    disc(top, np.concatenate(pieces), width, colour, opacity)


def disc(top: Picture, spots: Floats, width: float, colour: Sequence[float], opacity: float = 1.0) -> None:
    """Draw round dots on a picture, in place."""
    reach = np.arange(-math.ceil(0.5 * width), math.ceil(0.5 * width) + 1)
    x, y = (axis.ravel() for axis in np.meshgrid(reach, reach))
    dot = np.column_stack([x, y])[x * x + y * y <= 0.25 * width * width + 0.3]
    every = (np.floor(np.asarray(spots)).astype(np.int64)[:, None] + dot[None]).reshape(-1, 2)
    within = (every >= 0).all(axis=1) & (every[:, 0] < top.shape[1]) & (every[:, 1] < top.shape[0])
    every = np.unique(every[within], axis=0)
    mixed = (1.0 - opacity) * top[every[:, 1], every[:, 0], :3] + opacity * np.asarray(colour[:3])
    top[every[:, 1], every[:, 0], :3] = mixed.astype(np.float32)


def rulers(top: Picture, *, every: int = 100) -> Picture:
    """Pixel numbers along the top and left, and a small cross where their lines meet."""
    height, width = top.shape[:2]
    light, dark = np.array((1.0, 0.86, 0.35), dtype=np.float32), np.array((0.05, 0.05, 0.06), dtype=np.float32)
    band = 15
    top[:band, :, :3] = 0.25 * top[:band, :, :3] + 0.75 * dark
    top[:, :band + 13, :3] = 0.25 * top[:, :band + 13, :3] + 0.75 * dark
    for x in range(0, width, every // 10):
        top[:(6 if x % every else band), x, :3] = light
    for y in range(0, height, every // 10):
        top[y, :(6 if y % every else band), :3] = light
    for y in range(every, height, every):
        for x in range(every, width, every):
            for shade, reach in ((dark, 5), (light, 4)):
                span = 1 if shade is dark else 0
                rows, columns = slice(max(y - span, 0), y + span + 1), slice(max(x - reach, 0), x + reach + 1)
                top[rows, columns, :3] = 0.55 * top[rows, columns, :3] + 0.45 * shade
                rows, columns = slice(max(y - reach, 0), y + reach + 1), slice(max(x - span, 0), x + span + 1)
                top[rows, columns, :3] = 0.55 * top[rows, columns, :3] + 0.45 * shade
    for x in range(every, width - 12, every):
        top = image.text(top, str(x), (x + 3, 0), origin="TOP", size_px=11, color=(*light.tolist(), 1.0))
    for y in range(every, height - 12, every):
        top = image.text(top, str(y), (2, y + 1), origin="TOP", size_px=11, color=(*light.tolist(), 1.0))
    return top


def outline_of(mask: Bools) -> Floats:
    """The border pixels of a mask, as (x, y)."""
    inner = mask.copy()
    inner[1:] &= mask[:-1]
    inner[:-1] &= mask[1:]
    inner[:, 1:] &= mask[:, :-1]
    inner[:, :-1] &= mask[:, 1:]
    rows, columns = np.nonzero(mask & ~inner)
    return np.column_stack([columns, rows]).astype(np.float64)


def lay_over(top: Picture, other: Picture, opacity: float) -> Picture:
    """A picture laid over another of the same size, its see-through parts left out."""
    cover = opacity * other[..., 3:4]
    out = top.copy()
    out[..., :3] = (1.0 - cover) * top[..., :3] + cover * other[..., :3]
    return out
