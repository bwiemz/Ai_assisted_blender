# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Painting a thing from a picture of it: strokes, filled areas and gradients drawn in the picture go onto the
surface that shows there, into its texture (or its vertices, when it has too many faces to unwrap well).

A stroke works on the part of the texture it reaches and nothing else: the triangles under it are drawn into
the texture, each texel's place on the surface looked up in the picture, and only that rectangle of the image
is read, kept for undoing and written (``_agent.image_read`` and ``image_write``).
"""

from __future__ import annotations

__all__ = ("BLENDS", "TILE", "Cover", "Ink", "bleed", "filled", "gradient", "in_pieces", "keep_painted", "new_image", "new_material", "noise_at", "on_sky", "own_material",
           "paint", "picture_size", "pixel_sizes",
           "shows_at", "used_elsewhere", "with_image", "with_vertices")

import math
import os
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from itertools import pairwise
from typing import TYPE_CHECKING, Any, TypeVar, cast

import _agent
import bpy
import numpy as np
import numpy.typing as npt
from bpy.app.handlers import persistent

from .._images import keep
from .._links import components
from .._numbers import number, shown, whole
from ..schema import suggest
from ..uv import texel_density
from ._eyes import own_faces
from ._layout import laid_flat, lay_out
from ._noise import noise_at
from ._picture import JUMP, Paints, base_socket, blurred, encoded, goes_on, paints_of
from ._pixels import PAINTED, read_part, write_part
from ._sky import FAR, SKY, colour_runs, directions, painted_sky
from ._work import (
    LAID_OUT,
    Missed,
    Work,
    box_of,
    check_colour,
    flips,
    linear,
    path_arg,
    point_arg,
    resampled,
    smoothed,
    symmetry,
)

if TYPE_CHECKING:
    from ._hem import Hem

Floats = npt.NDArray[np.float64]
Bools = npt.NDArray[np.bool_]
_T = TypeVar("_T")
Ints = npt.NDArray[np.int64]

BLENDS = ("MIX", "MULTIPLY", "SCREEN", "OVERLAY", "ADD", "BLUR")
WHERE = ("UP", "FLAT", "DOWN", "SIDE", "CAVITY", "EDGE")
INTO = ("AUTO", "TEXTURE", "VERTICES")

_TEXEL = 0.0005  # metres: what a pixel of a new picture covers, unless that takes more than 2048 of them
_PERSON = 2.5  # metres
TILE = 1024  # texels: how much of a texture is worked on at once
_CHECKED = 512  # texels: how finely it is checked that materials do not lie over each other in the UV map
_BLEED = 4  # texels: how far colour goes past the edge of an island, against dark seams
_SLANT = 0.3  # the cosine under which a face is seen at a steep slant (over 72 degrees off)
_AT_ONCE = 1 << 16  # texels: a piece of a tile, worked on by one processor
_SKY_TILE = 128  # texels
_MOST_UNWRAPPED = 150_000  # faces: a finer mesh without UVs is painted by its vertices


# -- Images ---------------------------------------------------------------------------------------


@persistent
def keep_painted(*_unused: object) -> None:
    """Put painted pictures into the blend file before it is saved: Blender does not save their pixels itself. One read
    from a file is kept there too, the file left as it is; so is one that an earlier save put there and was painted since."""
    for image in bpy.data.images:
        if image.get(PAINTED) and image.is_dirty and image.library is None:
            _ = keep(image)
            del image[PAINTED]


# -- What is painted on ---------------------------------------------------------------------------


@dataclass(eq=False)
class _Slot:
    """One of a mesh's materials, and where its colour is kept."""

    index: int
    image: bpy.types.Image | None
    uv_map: str | None
    attribute: str | None


def new_material(work: Work, name: str, colour: Floats) -> bpy.types.Material:
    material = bpy.data.materials.new(name)
    work.journal.made.append(material)
    tree = material.node_tree
    assert tree is not None
    shader = next((node for node in tree.nodes if node.type == 'BSDF_PRINCIPLED'), None)
    if shader is None:
        shader = tree.nodes.new("ShaderNodeBsdfPrincipled")
        output = next((node for node in tree.nodes if node.type == 'OUTPUT_MATERIAL'), None) or tree.nodes.new("ShaderNodeOutputMaterial")
        _ = tree.links.new(shader.outputs[0], output.inputs[0])
    values = (*linear(colour).tolist(), 1.0)
    cast(Any, shader.inputs["Base Color"]).default_value = values
    cast(Any, shader.inputs["Roughness"]).default_value = 0.85
    material.diffuse_color = values
    return material


def own_material(work: Work, obj: bpy.types.Object, index: int, colour: Floats | None = None) -> bpy.types.Material:
    """The material in a slot of an object that may be changed for this object alone: a new one where there is
    none, a copy where others use it."""
    mesh = cast(bpy.types.Mesh, obj.data)
    if not len(obj.material_slots):
        material = new_material(work, f"{obj.name} paint", np.array((0.8, 0.8, 0.8)) if colour is None else colour)
        mesh.materials.append(material)
        return material
    slot = obj.material_slots[index]
    material = slot.material
    if material is None:
        made = new_material(work, f"{obj.name} paint", np.array((0.8, 0.8, 0.8)) if colour is None else colour)
    elif material.library is not None or used_elsewhere(material, obj):
        made = cast(bpy.types.Material, material.copy())
        made.name = f"{obj.name} {material.name}"
        work.journal.made.append(made)
        work.note(f"{obj.name!r} got its own copy of material {material.name!r}, which other things use too")
    else:
        return material
    if slot.link == 'OBJECT':
        work.journal.ways.append(lambda: setattr(slot, "material", material))
    slot.material = made
    return made


def used_elsewhere(material: bpy.types.Material, obj: bpy.types.Object) -> bool:
    for other in bpy.data.objects:
        if other.data != obj.data and any(slot.material == material for slot in other.material_slots):
            return True
    return False


def _linked(work: Work, material: bpy.types.Material, node: Any) -> None:
    """Let a node give a material its base colour."""
    tree = material.node_tree
    assert tree is not None
    base = base_socket(material)
    if base is None:
        tree.nodes.remove(node)
        raise ValueError(f"material {material.name!r} has no base colour to paint; give the object a plain material first")
    before = [link.from_socket for link in base.links]
    node.location = (base.node.location[0] - 320.0, base.node.location[1])
    _ = tree.links.new(node.outputs["Color"], base)

    def back() -> None:
        tree.nodes.remove(node)
        for socket in before:
            _ = tree.links.new(socket, base)

    work.journal.ways.append(back)


def picture_size(work: Work, obj: bpy.types.Object) -> int:
    """How wide a new picture for a thing is: fine enough for where it is looked at from now, and what is no larger than a
    person for being looked at near by."""
    mesh = cast(bpy.types.Mesh, obj.data)
    areas = np.empty(len(mesh.polygons), dtype=np.float32)
    mesh.polygons.foreach_get("area", areas)
    matrix = np.array(cast(Any, obj.matrix_world), dtype=np.float64)
    area = float(areas.sum()) * abs(float(np.linalg.det(matrix[:3, :3]))) ** (2.0 / 3.0)
    low, high = box_of(obj)
    far = float(work.view.project(0.5 * (low + high)[None])[1][0])
    texel = 0.5 * work.view.pixel_size(max(far, 1e-3))
    if float((high - low).max()) < _PERSON:
        texel = min(texel, _TEXEL)
    # About two thirds of a picture are covered by what is laid out in it.
    return 2 ** min(max(math.ceil(math.log2(max(math.sqrt(1.5 * area) / texel, 1.0)) - 0.2), 8), 11)


def new_image(work: Work, obj: bpy.types.Object, size: int, colour: Floats, *, alpha: bool = False) -> bpy.types.Image:
    """An image of one colour. ``alpha``: its fourth channel is a measure of its own, and hides nothing."""
    image = bpy.data.images.new(f"{obj.name}_paint", size, size, alpha=alpha)
    if alpha:
        image.alpha_mode = 'CHANNEL_PACKED'
    work.journal.made.append(image)
    value = np.array([*np.round(255.0 * colour), 255.0]).astype(np.uint8)
    write_part(image, 0, 0, np.broadcast_to(value, (size, size, 4)))
    return image


def with_image(work: Work, obj: bpy.types.Object, index: int, image: bpy.types.Image, uv_map: str) -> None:
    """Let an image give one of an object's materials its colour."""
    material = own_material(work, obj, index)
    tree = material.node_tree
    assert tree is not None
    node = tree.nodes.new("ShaderNodeTexImage")
    cast(Any, node).image = image
    if len(cast(bpy.types.Mesh, obj.data).uv_layers) > 1:
        way = tree.nodes.new("ShaderNodeUVMap")
        cast(Any, way).uv_map = uv_map
        _ = tree.links.new(way.outputs["UV"], node.inputs["Vector"])
    _linked(work, material, node)


def _shared_image(work: Work, obj: bpy.types.Object, paints: list[Paints], plain: list[int], size: int, uv_map: str) -> bpy.types.Image | None:
    """One image for all the plain materials of an object, each part of it in its own colour; None where they lie over
    each other in the UV map, and so cannot share."""
    surface = _surface(obj, {uv_map}, hollow=False)
    slots = np.clip(surface.slots, 0, len(paints) - 1)
    places = surface.uvs[uv_map][surface.loops]
    ours = np.isin(slots, plain)
    if not ours.any() or places[ours].min() < -1e-3 or places[ours].max() > 1.001:
        return None
    taken = np.zeros(_CHECKED * _CHECKED, dtype=np.bool_)
    for index in plain:
        if (slots == index).any():
            here = laid_flat(places[slots == index] * np.float32(_CHECKED), _CHECKED, _CHECKED)[0] >= 0
            if (here & taken).sum() > 2:
                return None
            taken |= here
    image = new_image(work, obj, size, paints[plain[0]].colour)
    for index in plain:
        with_image(work, obj, index, image, uv_map)
        mine = slots == index
        if mine.any() and not np.allclose(paints[index].colour, paints[plain[0]].colour):
            ink = Ink(np.zeros(1), paints[index].colour[None], None, False, 1.0, "MIX", 0.0, 1.0, None, 0)
            _ = _on_image(work, obj, surface, [], None, ink, image, surface.uvs[uv_map], mine, ours, through=True, radius=1.0)
    return image


def with_vertices(work: Work, obj: bpy.types.Object, colours: list[Paints], name: str = "Paint") -> str:
    """Give a mesh colours of its own per vertex, starting as its materials are."""
    mesh = cast(bpy.types.Mesh, obj.data)
    attribute = cast(Any, mesh.color_attributes.new(name, 'BYTE_COLOR', 'POINT'))
    values = np.ones((len(mesh.vertices), 4), dtype=np.float32)
    values[:, :3] = colours[0].colour
    if len(colours) > 1:
        slots = np.empty(len(mesh.polygons), dtype=np.int32)
        mesh.polygons.foreach_get("material_index", slots)
        totals = np.empty(len(mesh.polygons), dtype=np.int32)
        mesh.polygons.foreach_get("loop_total", totals)
        verts = np.empty(len(mesh.loops), dtype=np.int32)
        mesh.loops.foreach_get("vertex_index", verts)
        table = np.array([entry.colour for entry in colours], dtype=np.float32)
        values[verts, :3] = table[np.repeat(np.clip(slots, 0, len(colours) - 1), totals)]
    attribute.data.foreach_set("color_srgb", values.ravel())
    mesh.color_attributes.active_color = attribute
    for index in range(max(len(obj.material_slots), 1)):
        material = own_material(work, obj, index, colours[min(index, len(colours) - 1)].colour)
        tree = material.node_tree
        assert tree is not None
        node = tree.nodes.new("ShaderNodeAttribute")
        cast(Any, node).attribute_name = attribute.name
        _linked(work, material, node)
    return attribute.name


def _active_uv(obj: bpy.types.Object) -> str:
    """The UV map that pictures are looked up by, unless a material names another."""
    mesh = cast(bpy.types.Mesh, obj.data)
    return next((layer.name for layer in mesh.uv_layers if layer.active_render), mesh.uv_layers[0].name)


def _rooms(obj: bpy.types.Object, uv_map: str) -> tuple[Floats, Floats, Floats]:
    """Where the triangles lie in a UV map, how much room each has there, and how large each is in the world."""
    surface = _surface(obj, {uv_map}, hollow=False)
    places = surface.uvs[uv_map][surface.loops].astype(np.float64)
    a, b = places[:, 1] - places[:, 0], places[:, 2] - places[:, 0]
    corners = surface.world[surface.tris]
    size = 0.5 * np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1)
    return places, 0.5 * np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]), size


def _for_a_part(obj: bpy.types.Object, uv_map: str) -> bool:
    """Whether a UV map has no room at all for much of a thing."""
    _places, room, size = _rooms(obj, uv_map)
    return float(size[room < 1e-3 * float(room.sum()) / max(float(size.sum()), 1e-30) * size].sum()) > 0.1 * float(size.sum())


def _is_torn(obj: bpy.types.Object) -> bool:
    """Whether some faces have no room of their own in the UV map, which cuts and bevels leave, or all of them together have
    hardly any, as what was parted from something large."""
    places, room, size = _rooms(obj, _active_uv(obj))
    dense = room / np.maximum(size, 1e-30)
    if float(size[dense < 0.01 * float(np.median(dense))].sum()) > 0.002 * float(size.sum()):
        return True
    covered = int((laid_flat(places.astype(np.float32) * np.float32(_CHECKED), _CHECKED, _CHECKED)[0] >= 0).sum())
    return covered < 0.12 * _CHECKED ** 2 or float(room.sum()) * _CHECKED ** 2 > 1.03 * covered + 200.0


def _slots(work: Work, obj: bpy.types.Object, into: str, size: int, *, flat: bool = False) -> list[_Slot]:
    """Where each material of an object keeps its colour, made where there is no such place yet. ``flat``: for one colour all over, which no mesh is too coarse for."""
    from .. import toon

    settings = toon.settings_of(obj)
    if settings is None or isinstance(settings.base_color, str):
        return _own_slots(work, obj, into, size, flat=flat)
    # The toon look of one plain colour: it is to take the picture that is made now.
    def back() -> None:
        _ = toon.setup(obj, settings)

    toon.remove(obj)
    work.journal.ways.append(back)
    mesh = cast(bpy.types.Mesh, obj.data)
    # Its other pictures (the shadows of a face) say which UV map it is looked up by.
    laid = settings.uv_map if settings.uv_map is not None and mesh.uv_layers.get(settings.uv_map) is not None else None
    if laid is not None and (settings.sdf or settings.ilm):
        image = new_image(work, obj, size, encoded(settings.base_color[:3]))
        out = [_Slot(0, image, laid, None)]
    else:
        out = _own_slots(work, obj, "TEXTURE", size, encoded(settings.base_color[:3]))
    assert out[0].image is not None
    _ = toon.setup(obj, settings, base_color=out[0].image.name)
    work.journal.ways.append(lambda: toon.remove(obj))
    return out


def _also_painted(work: Work, obj: bpy.types.Object, own: bool) -> None:
    """Say what else has the picture an object is painted in, for it changes too; or give the object (``own``) a copy of it first."""
    from .. import toon

    for index, slot in enumerate(obj.material_slots):
        image = paints_of(slot.material).image
        if slot.material is None or image is None or image.users < 2 or "agent_overlay" in slot.material:
            continue
        others = [other.name for other in bpy.data.objects if other.data != obj.data and any(
            entry.material is not None and paints_of(entry.material).image == image for entry in other.material_slots)]
        if not others:
            continue
        if not own:
            work.note(f"{obj.name!r} has its picture together with {', '.join(repr(name) for name in others[:4])}"
                      f"{' and more' if len(others) > 4 else ''}: what is painted on it shows there too. 'own': true gives it a copy of its own first")
            continue
        copy = cast(bpy.types.Image, image.copy())
        copy.name = f"{obj.name}_paint"
        work.journal.made.append(copy)
        settings = toon.settings_of(obj)
        if settings is not None and settings.base_color == image.name:
            _ = toon.setup(obj, settings, base_color=copy.name)
            work.journal.ways.append(lambda settings=settings: toon.setup(obj, settings))
            return
        tree = own_material(work, obj, index).node_tree
        for node in () if tree is None else tree.nodes:
            if getattr(node, "image", None) == image:
                cast(Any, node).image = copy
                work.journal.ways.append(lambda node=node, image=image: setattr(node, "image", image))


def _own_slots(work: Work, obj: bpy.types.Object, into: str, size: int, colour: Floats | None = None, *, flat: bool = False) -> list[_Slot]:
    """Where each material of an object keeps its colour, made where there is no such place yet."""
    mesh = cast(bpy.types.Mesh, obj.data)
    paints = [paints_of(slot.material) for slot in obj.material_slots] or [Paints()]
    if colour is not None and paints[0].image is None:
        paints[0] = replace(paints[0], colour=colour)
    pictured = [entry.image is not None and len(mesh.uv_layers) > 0 for entry in paints]
    if any(pictured) and into != "VERTICES" and mesh.get(LAID_OUT) == -1 and mesh.users == 1 and mesh.shape_keys is None and _is_torn(obj):
        # Cut from something larger after that was painted: it has a scrap of that one's picture, and takes one of its own now.
        from ._carry import carried  # which needs this module

        before = cast(bpy.types.Mesh, mesh.copy())
        try:
            carried(work, obj, before, size)
        finally:
            bpy.data.meshes.remove(before)
        mesh = cast(bpy.types.Mesh, obj.data)
        paints = [paints_of(slot.material) for slot in obj.material_slots]
        pictured = [entry.image is not None and len(mesh.uv_layers) > 0 for entry in paints]
    named = next((entry.attribute for entry in paints if entry.attribute is not None), None)
    bare = not len(mesh.uv_layers) or mesh.get(LAID_OUT) == 0  # no UVs, or none worth keeping
    if into == "VERTICES" or (into == "AUTO" and not any(pictured) and (named is not None or (
            bare and len(mesh.polygons) > _MOST_UNWRAPPED))):
        name = named
        if name is None:
            name = with_vertices(work, obj, paints)
            if into != "VERTICES" and not flat:
                work.note(f"{obj.name!r} is painted by its vertices ('{name}'): finer strokes need a finer mesh, or 'into': 'TEXTURE'")
        elif not name:
            active = mesh.color_attributes.active_color
            name = with_vertices(work, obj, paints) if active is None else active.name
        elif mesh.color_attributes.get(name) is None:
            name = with_vertices(work, obj, paints, name)
        return [_Slot(index, None, None, name) for index in range(len(paints))]
    if not len(mesh.uv_layers):
        if mesh.shape_keys is None and len(mesh.polygons) > 4 * _MOST_UNWRAPPED:
            raise ValueError(f"{obj.name!r} has {len(mesh.polygons):,} faces and no UVs: use 'into': 'VERTICES'")
        _ = lay_out(obj, size)
        work.note(f"{obj.name!r} had no UVs: it was unwrapped by itself for a {size} pixel texture")
    elif not any(pictured) and mesh.get(LAID_OUT, len(mesh.polygons)) != len(mesh.polygons) <= _MOST_UNWRAPPED and (
            mesh.get(LAID_OUT) == 0 or _is_torn(obj)):
        # A form made here that was never laid out, or was cut since, and nothing is painted by its UVs yet: they may as well be new.
        _ = lay_out(obj, size)
        mesh = cast(bpy.types.Mesh, obj.data)
        mesh[LAID_OUT] = len(mesh.polygons)
    active = next((layer.name for layer in mesh.uv_layers if layer.active_render), mesh.uv_layers[0].name)
    out: list[_Slot] = []
    # Brows, lashes and mouths drawn over a face keep their own pictures.
    drawn = {index for index, slot in enumerate(obj.material_slots) if slot.material is not None and "agent_overlay" in slot.material}
    plain = [index for index, entry in enumerate(paints) if entry.image is None and index not in drawn]
    shared = _shared_image(work, obj, paints, plain, size, active) if len(plain) > 1 else None
    for index, entry in enumerate(paints):
        if index in drawn:
            continue
        image, name = entry.image, entry.uv_map if entry.uv_map and mesh.uv_layers.get(entry.uv_map) is not None else active
        if image is None:
            image = shared
            if image is None:
                image = new_image(work, obj, size, entry.colour)
                with_image(work, obj, index, image, name)
        elif image.library is not None:
            raise ValueError(f"image {image.name!r} is linked from another file and cannot be painted")
        out.append(_Slot(index, image, name, None))
    return out


# -- What is drawn, in pixels ---------------------------------------------------------------------


@dataclass(eq=False)
class Cover:
    """How strongly each place of the picture is painted: ``values`` over a box of it, ``scale`` to a pixel."""

    values: npt.NDArray[np.float32]
    left: float
    top: float
    scale: float
    #: How squarely a surface must face the viewer, as cosines: from where paint begins, and from where it is whole. None: any that shows.
    facing: tuple[float, float] | None = None
    #: The pixels of the view that may be painted; None: all.
    keep: Bools | None = None
    #: Whether a sheet shows its back here, as a lining and the inside of a hood do: that is painted too.
    backs: bool = False
    #: Paint along an open edge instead, by how far places are from that on the cloth.
    hem: Hem | None = None
    #: Paint all of a thing, in the picture and hidden or not, as far as ``facing`` lets it.
    whole: bool = False
    #: Whether it is a stroke along a path, and not an area filled.
    stroke: bool = False

    def at(self, spots: Floats) -> Floats:
        """Between the values, 0 beyond them."""
        if self.whole:
            return np.ones(len(spots))
        tall, wide = self.values.shape
        x, y = (spots[:, 0] - self.left) * self.scale - 0.5, (spots[:, 1] - self.top) * self.scale - 0.5
        within = (x > -1.0) & (y > -1.0) & (x < wide) & (y < tall)
        out = np.zeros(len(spots))
        x, y = x[within], y[within]
        c, r = np.floor(x).astype(np.int64), np.floor(y).astype(np.int64)
        fx, fy = x - c, y - r
        padded = np.pad(self.values, 1)
        c, r = c + 1, r + 1
        out[within] = ((1.0 - fy) * ((1.0 - fx) * padded[r, c] + fx * padded[r, c + 1])
                       + fy * ((1.0 - fx) * padded[r + 1, c] + fx * padded[r + 1, c + 1]))
        return out

    @property
    def box(self) -> tuple[float, float, float, float]:
        return (self.left, self.top, self.left + self.values.shape[1] / self.scale, self.top + self.values.shape[0] / self.scale)


def _eased(x: Any) -> Any:
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def _dabbed(points: Floats, along: Floats, radii: Floats, spread: float, seed: int, large: float | None = None) -> tuple[Floats, Floats]:
    """The dabs of a scattered stroke: many sizes, thrown up to ``spread`` of the width to either side; ``large``: how wide the largest is."""
    far = float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum()) if len(points) > 1 else 0.0
    if large is not None:  # small ones all over a wide stroke: pebbles, petals
        noise, wide = np.random.default_rng(seed), 2.0 * float(np.mean(radii))
        count = min(max(round(spread * 0.6 * (far + wide) * wide / max(large * large, 0.25)), 1), 4000)
        at = noise.random(count)
        middle = np.column_stack([np.interp(at, along, points[:, k]) for k in range(2)]) if len(points) > 1 else np.repeat(points, count, axis=0)
        room = np.interp(at, along, radii) if len(points) > 1 else np.full(count, radii[0])
        turn, away = noise.random(count) * 2.0 * math.pi, np.sqrt(noise.random(count)) * room
        size = 0.5 * large * (0.25 + 0.75 * noise.random(count) ** 2.0) * room / float(np.max(radii))
        return middle + np.column_stack([np.cos(turn), np.sin(turn)]) * away[:, None], size
    count = min(max(round((1.0 + 2.0 * spread) * (far / max(0.7 * float(np.median(radii)), 0.25) + 4.0)), 3), 4000)
    noise = np.random.default_rng(seed)
    at = np.sort(noise.random(count))
    middle = np.column_stack([np.interp(at, along, points[:, k]) for k in range(2)]) if len(points) > 1 else np.repeat(points, count, axis=0)
    room = np.interp(at, along, radii) if len(points) > 1 else np.full(count, radii[0])
    turn, away = noise.random(count) * 2.0 * math.pi, np.sqrt(noise.random(count)) * 2.0 * spread * room
    # Small ones reach the edge, large ones stay in the middle: a ragged outline round a full body.
    size = room * (0.18 + 0.62 * noise.random(count) ** 1.4) * (1.0 - 0.45 * np.clip(away / np.maximum(2.0 * room, 1e-9), 0.0, 1.0))
    return middle + np.column_stack([np.cos(turn), np.sin(turn)]) * away[:, None], size


def _stroke(points: Floats, radii: Floats, hardness: float, view: Any, *, joined: bool = True) -> Cover:
    """A brush stroke, as wide at each point as its radius; not ``joined``: a dab at each."""
    scale = min(max(2.0, 6.0 / float(radii.max())), 8.0)
    low = np.maximum((points - radii[:, None]).min(axis=0) - 1.0, -2.0)
    high = np.minimum((points + radii[:, None]).max(axis=0) + 1.0, (view.width + 2.0, view.height + 2.0))
    if (high <= low).any():
        raise ValueError("path: the stroke is outside the picture")
    scale = min(scale, math.sqrt(9e6 / float(np.prod(high - low))))
    wide, tall = np.maximum(np.ceil((high - low) * scale).astype(np.int64), 1)
    share = np.full((tall, wide), np.inf, dtype=np.float32)
    spots, reach = (points - low) * scale - 0.5, radii * scale
    back = 1 if joined and len(points) > 1 else 0
    for k in range(back, len(points)):
        a, b, ra, rb = spots[k - back], spots[k], reach[k - back], reach[k]
        most = max(ra, rb)
        c0, r0 = np.maximum(np.floor(np.minimum(a, b) - most).astype(np.int64), 0)
        c1, r1 = np.ceil(np.maximum(a, b) + most).astype(np.int64) + 1
        part = share[r0:max(r1, 0), c0:max(c1, 0)]
        if not part.size:
            continue
        y, x = np.ogrid[r0:r0 + part.shape[0], c0:c0 + part.shape[1]]
        along = b - a
        t = np.clip(((x - a[0]) * along[0] + (y - a[1]) * along[1]) / max(float(along @ along), 1e-12), 0.0, 1.0)
        far = np.hypot(x - a[0] - t * along[0], y - a[1] - t * along[1])
        np.minimum(part, far / np.maximum(ra + t * (rb - ra), 1e-6), out=part, casting="unsafe")
    soft = max(1.0 - hardness, 1.0 / float(reach.max()))
    return Cover(_eased((1.0 - share) / soft).astype(np.float32), float(low[0]), float(low[1]), scale, stroke=True)


def filled(outline: Floats, softness: float, view: Any) -> Cover:
    """The inside of a closed line, fading over ``softness`` pixels across it."""
    margin = 0.5 * softness + 1.0
    low = np.maximum(outline.min(axis=0) - margin, -2.0)
    high = np.minimum(outline.max(axis=0) + margin, (view.width + 2.0, view.height + 2.0))
    if (high <= low).any():
        raise ValueError("area: it is outside the picture")
    scale = min(2.0, math.sqrt(9e6 / float(np.prod(high - low))))
    wide, tall = (int(v) for v in np.maximum(np.ceil((high - low) * scale), 1))
    a = (outline - low) * scale - 0.5
    b = np.roll(a, -1, axis=0)
    turns = np.zeros((tall, wide + 1), dtype=np.int32)
    rows = np.arange(tall)
    for (ax, ay), (bx, by) in zip(a, b, strict=True):
        if ay == by:
            continue
        here = rows[max(math.ceil(min(ay, by)), 0):max(math.ceil(max(ay, by)), 0)]
        x = ax + (here - ay) * (bx - ax) / (by - ay)
        turns[here, np.clip(np.ceil(x), 0, wide).astype(np.int64)] += 1
    mask = (np.cumsum(turns, axis=1)[:, :wide] & 1).astype(np.uint8)
    if not mask.any():
        raise ValueError("area: it goes round nothing")
    if mask.all():
        return Cover(np.ones((tall, wide), dtype=np.float32), float(low[0]), float(low[1]), scale)
    away = np.frombuffer(_agent.distance_transform(mask, wide, tall), dtype=np.float32).reshape(tall, wide)
    return Cover(_eased(0.5 - away / max(softness * scale, 1.0)).astype(np.float32), float(low[0]), float(low[1]), scale)


# -- Colour ---------------------------------------------------------------------------------------


@dataclass(eq=False)
class Ink:
    """What colour is laid on, where, and how."""

    #: Colours as displayed at shares of the way along ``line`` (a single one: everywhere).
    shares: Floats
    colours: Floats
    line: tuple[Floats, Floats] | None
    round_: bool
    opacity: float
    blend: str
    grain: float
    grain_size: float  # metres
    where: str | None
    seed: int

    @property
    def is_even(self) -> bool:
        """Whether as much goes on everywhere."""
        return self.where is None and self.grain <= 0.0

    def colour(self, spots: Floats) -> Floats:
        if self.line is None:
            return np.broadcast_to(self.colours[0], (len(spots), 3))
        start, along = self.line[0], self.line[1] - self.line[0]
        if self.round_:
            share = np.linalg.norm(spots - start, axis=1) / max(float(np.linalg.norm(along)), 1e-9)
        else:
            share = (spots - start) @ along / max(float(along @ along), 1e-9)
        share = np.nan_to_num(share, nan=0.0)  # what lies behind the viewer is like the start
        return np.column_stack([np.interp(share, self.shares, self.colours[:, k]) for k in range(3)])

    def share(self, places: Floats, normals: Floats, hollow: Floats | None) -> Floats | float:
        """How much of it goes on at places of the surface."""
        out: Any = self.opacity
        if self.where in {"UP", "DOWN"}:
            out = out * _eased((normals[:, 2] * (1.0 if self.where == "UP" else -1.0) - 0.15) / 0.6)
        elif self.where == "FLAT":
            out = out * _eased((normals[:, 2] - 0.74) / 0.14)
        elif self.where == "SIDE":
            out = out * _eased((1.0 - np.abs(normals[:, 2]) - 0.25) / 0.5)
        elif hollow is not None:
            out = out * _eased(hollow if self.where == "CAVITY" else -hollow)
        if self.grain > 0.0:
            noise = noise_at(places / self.grain_size, self.seed)
            out = out * (1.0 - self.grain + self.grain * _eased((noise - 0.3) / 0.35))
        return out


def _blended(under: Floats, colour: Floats, blend: str) -> Floats:
    if blend == "MULTIPLY":
        return under * colour
    if blend == "SCREEN":
        return 1.0 - (1.0 - under) * (1.0 - colour)
    if blend == "OVERLAY":
        return np.where(under < 0.5, 2.0 * under * colour, 1.0 - 2.0 * (1.0 - under) * (1.0 - colour))
    if blend == "ADD":
        return np.minimum(under + colour, 1.0)
    return colour


def _is_linear(image: bpy.types.Image) -> bool:
    """Whether an image's stored values are linear light rather than as displayed."""
    return image.is_float and getattr(image.colorspace_settings, "name", "") != 'sRGB'


# -- Laying it on ---------------------------------------------------------------------------------


@dataclass(eq=False)
class _Side:
    """A side that is painted: the one drawn on, or one that mirrors it, whose places are looked up where they mirror to."""

    turn: Floats
    shift: Floats
    plain: bool

    def seen(self, world: Floats) -> Floats:
        return world if self.plain else world @ self.turn.T + self.shift

    @property
    def handed(self) -> float:
        return 1.0 if self.plain else float(np.sign(np.linalg.det(self.turn)))

    @property
    def slack(self) -> float:
        """How many pixels behind what shows a place may be: the two sides are never quite alike."""
        return 1.0 if self.plain else 5.0


def _sides(obj: bpy.types.Object, axes: str) -> list[_Side]:
    matrix = np.array(cast(Any, obj.matrix_world), dtype=np.float64)
    out: list[_Side] = []
    for sign in flips(axes):
        turn = matrix[:3, :3] @ np.diag(sign) @ np.linalg.inv(matrix[:3, :3]) if (sign < 0.0).any() else np.eye(3)
        out.append(_Side(turn, matrix[:3, 3] - turn @ matrix[:3, 3], not (sign < 0.0).any()))
    return out


@dataclass(eq=False)
class _Surface:
    """An object as it shows, for painting."""

    world: Floats  # each vertex
    normals: Floats  # each face corner, as it is shaded: a flat face has one all over
    tris: npt.NDArray[np.int32]
    loops: npt.NDArray[np.int32]
    slots: npt.NDArray[np.int32]  # each triangle's material
    uvs: dict[str, npt.NDArray[np.float32]]
    hollow: Floats | None


def _hollow(positions: Floats, normals: Floats, edges: npt.NDArray[np.int32]) -> Floats:
    """How hollow (1) or ridged (-1) a mesh is at each vertex, evened out over its neighbours."""
    a, b = edges[:, 0], edges[:, 1]
    way = positions[b] - positions[a]
    way /= np.maximum(np.linalg.norm(way, axis=1, keepdims=True), 1e-12)
    count = np.maximum(np.bincount(np.concatenate([a, b]), minlength=len(positions)), 1)
    lift = (np.bincount(a, np.einsum("nk,nk->n", normals[a], way), len(positions))
            - np.bincount(b, np.einsum("nk,nk->n", normals[b], way), len(positions))) / count
    for _round in range(3):
        lift = 0.5 * lift + 0.5 * (np.bincount(a, lift[b], len(positions)) + np.bincount(b, lift[a], len(positions))) / count
    spread = float(np.percentile(np.abs(lift), 92.0)) if len(lift) else 0.0
    return np.clip(lift / max(spread, 0.02), -1.0, 1.0)


def _surface(obj: bpy.types.Object, uv_maps: set[str], *, hollow: bool) -> _Surface:
    """Read an object with its modifiers, but without its toon outline: that lies in the same UVs, turned inside out."""
    evaluated = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    mesh = cast(bpy.types.Mesh, evaluated.data)

    def read(items: Any, prop: str, kind: Any, width: int) -> Any:
        out = np.empty(len(items) * width, dtype=kind)
        items.foreach_get(prop, out)
        return out.reshape(-1, width) if width > 1 else out

    mesh.calc_loop_triangles()
    matrix = np.array(cast(Any, evaluated.matrix_world), dtype=np.float64)
    local = read(mesh.vertices, "co", np.float32, 3).astype(np.float64)
    normals = read(mesh.vertex_normals, "vector", np.float32, 3).astype(np.float64)
    bent = _hollow(local, normals, read(mesh.edges, "vertices", np.int32, 2)) if hollow else None
    world = local @ matrix[:3, :3].T + matrix[:3, 3]
    turned = read(mesh.corner_normals, "vector", np.float32, 3).astype(np.float64) @ np.linalg.pinv(matrix[:3, :3])
    turned /= np.maximum(np.linalg.norm(turned, axis=1, keepdims=True), 1e-12)
    tris, loops = read(mesh.loop_triangles, "vertices", np.int32, 3), read(mesh.loop_triangles, "loops", np.int32, 3)
    faces = read(mesh.loop_triangles, "polygon_index", np.int32, 1)
    own = own_faces(mesh, tris)
    tris, loops, faces = tris[own], loops[own], faces[own]
    slots = read(mesh.polygons, "material_index", np.int32, 1)[faces]
    uvs = {name: read(mesh.uv_layers[name].uv, "vector", np.float32, 2) for name in uv_maps}
    return _Surface(world, turned, tris, loops, slots, uvs, bent)


def _widened(depths: Floats) -> Floats:
    """The furthest of the pixels round each: a texel at a thing's edge falls beside the last pixel that shows it."""
    for axis in (0, 1):
        moved = np.moveaxis(depths, axis, 0)
        wider = moved.copy()
        wider[1:] = np.maximum(wider[1:], moved[:-1])
        wider[:-1] = np.maximum(wider[:-1], moved[1:])
        depths = np.moveaxis(wider, 0, axis)
    return depths


def _reaches(work: Work, obj: bpy.types.Object, keep: Bools | None) -> tuple[Floats | None, Floats]:
    """How near and how far off an object may be at each pixel and still show there, at the pixels ``keep`` alone: the
    farthest is minus infinity where it does not show. No nearest when all pixels count: nothing can be before what shows."""
    sight, had = work.sight, work.reaches
    if had is not None and had[0] is sight and had[1] == obj.session_uid and had[2] is keep:
        return had[3], had[4]
    own = work.parts_of(obj)
    if keep is not None:
        own &= keep
    farthest = _widened(np.where(own, sight.depth, -np.inf))
    nearest = None if keep is None else -_widened(np.where(own, -sight.depth, -np.inf))
    work.reaches = (sight, obj.session_uid, keep, nearest, farthest)
    return nearest, farthest


def shell_of(obj: bpy.types.Object) -> float:
    """How thick a cloth or a coat is made by a modifier, in metres: what shows of it lies so far off its own faces, on either side."""
    scale = float(max(np.abs(np.array(obj.matrix_world.to_scale()[:]))))
    return scale * sum(abs(cast(bpy.types.SolidifyModifier, entry).thickness) for entry in obj.modifiers if entry.type == 'SOLIDIFY' and entry.show_viewport)


def shows_at(work: Work, obj: bpy.types.Object, spots: Floats, depths: Floats, slack: Floats | float, keep: Bools | None = None) -> Bools:
    """Which places of an object, by where they are in the picture and how far off, are not hidden there; ``keep``: at these
    pixels alone, on what shows at them."""
    view = work.view
    nearest, farthest = _reaches(work, obj, keep)
    good = np.isfinite(spots).all(axis=1)
    at = np.floor(np.where(good[:, None], spots, 0.0)).astype(np.int64)
    good &= (at[:, 0] >= -1) & (at[:, 0] <= view.width) & (at[:, 1] >= -1) & (at[:, 1] <= view.height)
    rows, columns = np.clip(at[:, 1], 0, view.height - 1), np.clip(at[:, 0], 0, view.width - 1)
    good &= depths <= farthest[rows, columns] + slack
    return good if nearest is None else good & (depths >= nearest[rows, columns] - slack)


def _parts_run_over(work: Work, obj: bpy.types.Object, cover: Cover, line: Floats) -> Bools | None:
    """The pixels a stroke may paint: a cheek behind the muzzle that its line runs along is another part, and its width does not
    spill on it, unless it covers most of that part (a leaf, a tuft). None: all."""
    sight, view = work.sight, work.view
    left, top, right, bottom = cover.box
    room = 0.5 * max(right - left, bottom - top)
    c0, r0 = max(math.floor(left - room), 0), max(math.floor(top - room), 0)
    c1, r1 = min(math.ceil(right + room), view.width), min(math.ceil(bottom + room), view.height)
    if c1 - c0 < 2 or r1 - r0 < 2:
        return None
    own = work.parts_of(obj)[r0:r1, c0:c1]
    depth = np.where(own, sight.depth[r0:r1, c0:c1], 0.0)
    pixel = pixel_sizes(view, depth)
    index = np.arange(own.size).reshape(own.shape)
    linked: list[Ints] = []
    parted = False

    def seen(at: Ints) -> tuple[Floats, Floats, Floats]:
        rows, columns = np.divmod(at, own.shape[1])
        _part, _face, places, normals = sight.at(rows + r0, columns + c0)
        back = view.view_to_world[:3, 2]
        return places, np.where((normals @ back)[:, None] < -0.2, -normals, normals), np.broadcast_to(pixel, own.shape)[rows, columns]

    for axis in (0, 1):
        here, far, at = np.moveaxis(own, axis, 0), np.moveaxis(depth, axis, 0), np.moveaxis(index, axis, 0)
        size = np.moveaxis(np.broadcast_to(pixel, own.shape), axis, 0)
        both = here[1:] & here[:-1]
        jump = both & (np.abs(far[1:] - far[:-1]) > JUMP * np.minimum(size[1:], size[:-1]))
        if jump.any():
            (places, normals, fine), (others, theirs, _fine) = seen(at[1:][jump]), seen(at[:-1][jump])
            apart = ~goes_on(places, normals, others, theirs, fine)
            parted |= bool(apart.any())
            rows, columns = np.nonzero(jump)
            both[rows[apart], columns[apart]] = False
        linked.append(np.column_stack([at[1:][both], at[:-1][both]]))
    if not parted:
        return None
    labels = components(own.size, np.concatenate(linked))
    rows, columns = np.nonzero(own)
    mine = labels[index[rows, columns]]
    under = cover.at((np.column_stack([columns, rows]) + np.array((c0 + 0.5, r0 + 0.5))).astype(np.float64)) > 0.25
    many, covered = np.bincount(mine, minlength=own.size), np.bincount(mine[under], minlength=own.size)
    at = np.floor(line).astype(np.int64) - np.array((c0, r0))
    at = at[((at >= 0) & (at < (own.shape[1], own.shape[0]))).all(axis=1)]
    at = at[own[at[:, 1], at[:, 0]]]
    if not len(at):
        return None  # drawn beside it: only its width is on it
    good = 2 * covered >= np.maximum(many, 1)
    good[labels[index[at[:, 1], at[:, 0]]]] = True
    left_out = float((under & ~good[mine]).sum()) / max(int(under.sum()), 1)
    if not left_out:
        return None
    if left_out > 0.2:
        work.note(f"{left_out:.0%} of a stroke's width lay on parts of {obj.name!r} behind or before the one its line runs over, and was left out; "
                  "'spill': true paints them too")
    out = np.ones((view.height, view.width), dtype=np.bool_)
    out[r0:r1, c0:c1] = good[labels].reshape(own.shape)
    return out


def _lay_on(work: Work, obj: bpy.types.Object, cover: Cover | None, ink: Ink, slots: list[_Slot], *, through: bool,
            radius: float, axes: str) -> int:
    """Paint what a cover (None: all of it) lies on; how many texels or vertices changed."""
    sides = _sides(obj, axes if cover is not None and not cover.whole else "")
    if cover is not None and not through:
        cover = replace(cover, backs=_shows_its_back(work, obj, cover))
    if slots[0].attribute is not None:
        return _on_vertices(work, obj, sides, cover, ink, slots[0].attribute, through=through)
    surface = _surface(obj, {slot.uv_map for slot in slots if slot.uv_map is not None}, hollow=ink.where in {"CAVITY", "EDGE"})
    chosen, thick = np.full(len(surface.tris), cover is None), shell_of(obj) > 0.0
    for side in sides if cover is not None else ():
        assert cover is not None
        seen = side.seen(surface.world)
        if cover.hem is not None:
            chosen |= cover.hem.reaches(seen[surface.tris])
            continue
        if cover.whole:
            chosen[:] = True
            continue
        corners = work.view.project(seen)[0][surface.tris]
        left, top, right, bottom = cover.box
        low, high = corners.min(axis=1), corners.max(axis=1)
        with np.errstate(invalid="ignore"):
            here = (high[:, 0] >= left) & (low[:, 0] <= right) & (high[:, 1] >= top) & (low[:, 1] <= bottom)
        if not through:
            a, b, c = (seen[surface.tris[:, k]] for k in range(3))
            square = side.handed * np.cross(b - a, c - a)
            to_eye = work.view.eye - a if work.view.perspective else np.broadcast_to(-work.view.direction, a.shape)
            towards = np.einsum("nk,nk->n", square, to_eye)
            if cover.backs:
                towards = np.abs(towards)
            elif not thick:  # else its other side shows as well, with the same paint
                here &= towards > 0.0
            if side.plain and cover.facing is None:
                _warn_of_slant(work, obj, cover, seen[surface.tris[here]].mean(axis=1), np.linalg.norm(square[here], axis=1),
                               towards[here] / np.maximum(np.linalg.norm(to_eye[here], axis=1), 1e-12), np.abs(square[here, 2]))
        chosen |= here
    done = 0
    together: dict[tuple[str, str], list[int]] = {}  # the materials that share an image
    for slot in slots:
        assert slot.image is not None and slot.uv_map is not None
        together.setdefault((slot.image.name_full, slot.uv_map), []).append(slot.index)
    for indices in together.values():
        slot = slots[indices[0]]
        assert slot.image is not None and slot.uv_map is not None
        mine = np.isin(np.clip(surface.slots, 0, len(slots) - 1), indices) if len(slots) > 1 else np.ones(len(chosen), np.bool_)
        if (chosen & mine).any():
            done += _on_image(work, obj, surface, sides, cover, ink, slot.image, surface.uvs[slot.uv_map], chosen & mine, mine,
                              through=through, radius=radius)
    return done


def _warn_of_slant(work: Work, obj: bpy.types.Object, cover: Cover, middles: Floats, sizes: Floats, squarely: Floats, level: Floats) -> None:
    """Say so when much of what is painted is seen edge-on: from other sides the paint is drawn out into streaks. Not of a stroke on
    level ground (``level``: how much of each lies so): from a low eye all of it is seen so, and a road is meant as it shows."""
    at, depths = work.view.project(middles)
    hit = np.flatnonzero(cover.at(np.where(np.isfinite(at), at, -1e6)) > 0.5)
    hit = hit[shows_at(work, obj, at[hit], depths[hit], 2.5 * pixel_sizes(work.view, depths[hit]), cover.keep)]
    if not len(hit):
        return
    slanted = squarely[hit] < _SLANT * sizes[hit]
    if cover.stroke:
        slanted &= level[hit] < 0.8 * sizes[hit]
    share = float(sizes[hit][slanted].sum()) / max(float(sizes[hit].sum()), 1e-30)
    if share > 0.4:
        work.note(f"{share:.0%} of what was painted of {obj.name!r} is seen at a steep slant from here: from other sides the paint is drawn out long there. "
                  "'facing': 60 keeps it to what is turned to you; paint the rest from a view that faces it")


def _on_image(work: Work, obj: bpy.types.Object, surface: _Surface, sides: list[_Side], cover: Cover | None, ink: Ink,
              image: bpy.types.Image, uvs: npt.NDArray[np.float32], chosen: Bools, mine: Bools, *, through: bool, radius: float) -> int:
    """Paint one image where the chosen triangles are in it."""
    width, height = int(image.size[0]), int(image.size[1])
    if not width or not height:
        raise ValueError(f"image {image.name!r} has no pixels to paint (is its file missing?)")
    places = uvs[surface.loops] * np.array((width, height), dtype=np.float32)
    low, high = places.min(axis=1), places.max(axis=1)
    first, last = low[chosen].min(axis=0), high[chosen].max(axis=0)
    if (first < (-0.02 * width - 1.0, -0.02 * height - 1.0)).any() or (last > (1.02 * width + 1.0, 1.02 * height + 1.0)).any():
        raise ValueError(f"{obj.name!r}'s UVs go beyond its texture (it repeats), so painting one place would paint others: "
                         "use 'into': 'VERTICES' on a copy with a plain material, or unwrap it again (agent.uv.unwrap)")
    x0, y0 = (max(int(v), 0) for v in np.floor(first) - _BLEED)
    x1, y1 = min(math.ceil(last[0]) + _BLEED, width), min(math.ceil(last[1]) + _BLEED, height)
    done = 0
    for y in range(y0, y1, TILE):
        for x in range(x0, x1, TILE):
            tile = (x, y, min(x + TILE, x1), min(y + TILE, y1))
            touching = mine & (high[:, 0] >= tile[0]) & (low[:, 0] <= tile[2]) & (high[:, 1] >= tile[1]) & (low[:, 1] <= tile[3])
            here = np.flatnonzero(touching)
            if chosen[here].any():
                done += _on_tile(work, obj, surface, sides, cover, ink, image, places[here], here, chosen[here], tile,
                                 through=through, radius=radius)
    return done


def _covered(work: Work, obj: bpy.types.Object, sides: list[_Side], cover: Cover | None, world: Floats, *, through: bool,
             slack: float, normals: Floats | None = None, facing: Callable[[_Side, Floats], Bools] | None = None) -> tuple[Floats, Floats]:
    """How much paint gets to places of an object, and the pixel each has it from: its own, or that of the place it mirrors."""
    amount, spots, thick = np.zeros(len(world)), np.full((len(world), 2), np.nan), shell_of(obj)
    for side in sides:
        seen = side.seen(world)
        at, depths = work.view.project(seen)
        if cover is None:
            return np.ones(len(world)), at
        if cover.hem is not None:
            here = cover.hem.at(seen)
            more = here > amount
            amount[more], spots[more] = here[more], at[more]
            continue
        here = cover.at(np.where(np.isfinite(at), at, -1e6))
        if not through:
            if facing is not None:
                here = np.where(facing(side, seen), here, 0.0)
            if not cover.whole:
                near = np.flatnonzero(here > 1.0 / 512.0)
                behind = slack * side.slack * pixel_sizes(work.view, depths[near]) + 1.2 * thick
                here[near[~shows_at(work, obj, at[near], depths[near], behind, cover.keep)]] = 0.0
            if cover.facing is not None:
                assert normals is not None
                near = np.flatnonzero(here > 1.0 / 512.0)
                to_eye = work.view.eye - seen[near] if work.view.perspective else np.broadcast_to(-work.view.direction, (len(near), 3))
                square = np.einsum("nk,nk->n", normals[near] @ side.turn, to_eye) / np.maximum(np.linalg.norm(to_eye, axis=1), 1e-12)
                square = np.abs(square) if cover.backs else square
                here[near] *= _eased((square - cover.facing[0]) / (cover.facing[1] - cover.facing[0]))
        more = here > amount
        amount[more], spots[more] = here[more], at[more]
    return amount, spots


def _mixed(part: npt.NDArray[Any], at: tuple[Ints, Ints], amount: Floats, colour_on: Callable[[Floats], Floats], is_linear: bool) -> None:
    """Lay colour on texels of a part of an image, as strongly as ``amount``: ``colour_on`` makes it from what is there."""
    whole_, channels = 1.0 if part.dtype == np.float32 else 255.0, min(part.shape[2], 3)
    under = part[at][:, :channels].astype(np.float64) / whole_
    under = encoded(under) if is_linear else under
    mixed = under + amount[:, None] * (colour_on(under) - under)
    values = (linear(mixed) if is_linear else np.clip(mixed, 0.0, 1.0)) * whole_
    part[at[0], at[1], :channels] = values.astype(np.float32) if whole_ == 1.0 else np.round(values).astype(np.uint8)


def _laid_over(part: npt.NDArray[np.uint8], at: tuple[Ints, Ints], amount: Floats, colours: Floats) -> None:
    """Lay colours on texels of a clear picture, over what lies on it already."""
    under = part[at].astype(np.float64) / 255.0
    left = under[:, 3] * (1.0 - amount)
    cover = left + amount
    mixed = (left[:, None] * under[:, :3] + amount[:, None] * colours) / np.maximum(cover, 1e-9)[:, None]
    part[at] = np.round(255.0 * np.clip(np.column_stack([mixed, cover]), 0.0, 1.0)).astype(np.uint8)


def in_pieces(count: int, do: Callable[[slice], _T], size: int = _AT_ONCE) -> list[_T]:
    """What ``do`` gives for each part of ``count`` items, in order: on several processors, so it may only read and write arrays."""
    pieces = [slice(start, start + size) for start in range(0, count, size)]
    if len(pieces) < 2:
        return [do(piece) for piece in pieces]
    with ThreadPoolExecutor(min(len(pieces), os.cpu_count() or 1, 8), thread_name_prefix="agent_paint") as pool:
        return list(pool.map(do, pieces))


def _on_tile(work: Work, obj: bpy.types.Object, surface: _Surface, sides: list[_Side], cover: Cover | None, ink: Ink,
             image: bpy.types.Image, places: npt.NDArray[np.float32], here: Ints, chosen: Bools, tile: tuple[int, int, int, int], *, through: bool,
             radius: float) -> int:
    x0, y0, x1, y1 = tile
    wide, tall = x1 - x0, y1 - y0
    triangle, weights = laid_flat(places - np.array((x0, y0), dtype=np.float32), wide, tall, every=True)
    inside = np.flatnonzero(triangle >= 0)
    inside = inside[chosen[triangle[inside]]]
    everywhere = cover is None and ink.line is None  # one colour over all: where it shows does not matter
    if cover is not None and not cover.whole and not through and len(inside):
        _ = _reaches(work, obj, cover.keep)  # looked up by every piece

    def reached(piece: slice) -> tuple[Ints, Floats, Floats]:
        """Which of these texels get paint, how much, and the pixels it has its colour by."""
        texels = inside[piece]
        world = normals = spots = np.zeros((0, 3))
        hollow = None
        amount: Any = 1.0
        if not (everywhere and ink.is_even):
            share = np.empty((len(texels), 3))
            share[:, 1:] = weights.reshape(-1, 2)[texels]
            share[:, 0] = 1.0 - share[:, 1] - share[:, 2]
            verts = surface.tris[here[triangle[texels]]]
            world = np.einsum("nk,nkj->nj", share, surface.world[verts])
            turned = cover is not None and cover.facing is not None
            if turned:
                normals = np.einsum("nk,nkj->nj", share, surface.normals[surface.loops[here[triangle[texels]]]])
                normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
            if not everywhere:
                amount, spots = _covered(work, obj, sides, cover, world, through=through, slack=2.5, normals=normals)
                kept = amount > 1.0 / 512.0
                if not kept.all():
                    texels, share, verts, world, spots, amount = texels[kept], share[kept], verts[kept], world[kept], spots[kept], amount[kept]
                    normals = normals[kept] if turned else normals
            if ink.where in {"UP", "FLAT", "DOWN", "SIDE"} and not turned:
                normals = np.einsum("nk,nkj->nj", share, surface.normals[surface.loops[here[triangle[texels]]]])
            if surface.hollow is not None:
                hollow = np.einsum("nk,nk->n", share, surface.hollow[verts])
        return texels, np.broadcast_to(np.asarray(amount * ink.share(world, normals, hollow), dtype=np.float64), (len(texels),)), spots

    found = [entry for entry in in_pieces(len(inside), reached) if len(entry[0])]
    if not found:
        return 0
    ats = [np.divmod(texels, wide) for texels, _amount, _spots in found]
    r0, c0 = max(min(int(rows.min()) for rows, _ in ats) - _BLEED, 0), max(min(int(columns.min()) for _, columns in ats) - _BLEED, 0)
    r1, c1 = min(max(int(rows.max()) for rows, _ in ats) + _BLEED + 1, tall), min(max(int(columns.max()) for _, columns in ats) + _BLEED + 1, wide)
    was = read_part(image, x0 + c0, y0 + r0, c1 - c0, r1 - r0)
    part = was.copy()
    is_linear = _is_linear(image)
    free = (triangle < 0).reshape(tall, wide)[r0:r1, c0:c1]
    soft: Floats | None = None
    if ink.blend == "BLUR":
        source = part[..., :min(part.shape[2], 3)].astype(np.float64) / (1.0 if part.dtype == np.float32 else 255.0)
        soft = _softened(encoded(source) if is_linear else source, ~free, max(1, round(radius)))
    painted = np.zeros(part.shape[:2], dtype=np.bool_)

    def mix(piece: slice) -> None:
        for (_texels, amount, spots), (rows, columns) in zip(found[piece], ats[piece], strict=True):
            at = (rows - r0, columns - c0)

            def colour_on(under: Floats, at: tuple[Ints, Ints] = at, spots: Floats = spots) -> Floats:
                if soft is not None:
                    return soft[at]
                return _blended(under, ink.colour(spots if len(spots) else under)[:, :under.shape[1]], ink.blend)

            _mixed(part, at, amount, colour_on, is_linear)
            painted[at] = True

    _ = in_pieces(len(found), mix, 1)
    bleed(part, painted, free)
    work.journal.pictures.append((image, x0 + c0, y0 + r0, was))
    write_part(image, x0 + c0, y0 + r0, part)
    return sum(len(texels) for texels, _amount, _spots in found)


def _sky_parts(view: Any, cover: Cover | None, size: int) -> list[tuple[int, int, int, int]]:
    """The parts of a sky's image, left, low, right and high, that may show in the box of a cover."""
    edges = np.append(np.arange(0, size, _SKY_TILE), size)
    many = len(edges) - 1
    if cover is None:
        return [(0, int(low), size, int(high)) for low, high in pairwise(edges)]
    # Four steps across each tile: from one to the next a line on the sky hardly bends.
    line = np.minimum(np.linspace(edges[:-1], edges[1:], 5, axis=1), size - 1).ravel()
    spots = view.project(view.eye + directions(line, line, size) * FAR)[0]
    net = spots.reshape(many, 5, many, 5, 2).transpose(0, 2, 1, 3, 4)
    margin = np.maximum(np.abs(np.diff(net, axis=2)).max(axis=(2, 3)), np.abs(np.diff(net, axis=3)).max(axis=(2, 3)))
    low, high = net.min(axis=(2, 3)) - margin, net.max(axis=(2, 3)) + margin
    left, top, right, bottom = cover.box
    outside = (low[..., 0] > right) | (high[..., 0] < left) | (low[..., 1] > bottom) | (high[..., 1] < top)  # false for NaN
    near = ~outside & np.isfinite(spots).all(axis=1).reshape(many, 5, many, 5).any(axis=(1, 3))
    out: list[tuple[int, int, int, int]] = []
    for r in range(many):
        chosen = np.flatnonzero(near[r])
        for run in np.split(chosen, np.flatnonzero(np.diff(chosen) > 1) + 1) if len(chosen) else ():
            out.append((int(edges[run[0]]), int(edges[r]), int(edges[run[-1] + 1]), int(edges[r + 1])))
    return out


def on_sky(work: Work, cover: Cover | None, ink: Ink, *, radius: float, apart: bpy.types.Image | None = None) -> dict[str, Any]:
    """Paint the sky: behind whatever stands before it too, so that nothing shows when the viewer moves. ``apart``: a clear picture before it instead."""
    if ink.where is not None:
        raise ValueError("where: a sky has no sides; leave it out")
    image, view = apart or painted_sky(), work.view
    assert image is not None
    size, changed = int(image.size[0]), 0
    eye, reach = view.eye, max(1, round(radius * size / math.pi * view.pixel_size(1.0))) if ink.blend == "BLUR" else 0
    for x0, y0, x1, y1 in _sky_parts(view, cover, size):
        ways = directions(np.arange(x0, x1), np.arange(y0, y1), size)
        spots = view.project(eye + ways * FAR)[0]
        amount = np.ones(len(ways)) if cover is None else cover.at(np.where(np.isfinite(spots), spots, -1e6))
        kept = np.flatnonzero(amount > 1.0 / 512.0)
        if not len(kept):
            continue
        rows, columns = np.divmod(kept, x1 - x0)
        ways, spots = ways[kept], spots[kept]
        amount = amount[kept] * ink.share(ways * FAR, ways, None)
        # What a blur takes in lies round the part too.
        c0, c1 = max(x0 + int(columns.min()) - 2 * reach, 0), min(x0 + int(columns.max()) + 1 + 2 * reach, size)
        r0, r1 = max(y0 + int(rows.min()) - 2 * reach, 0), min(y0 + int(rows.max()) + 1 + 2 * reach, size)
        was = read_part(image, c0, r0, c1 - c0, r1 - r0)
        part, at = was.copy(), (rows + y0 - r0, columns + x0 - c0)
        soft = _softened(was[..., :3] / 255.0, np.ones(was.shape[:2], dtype=np.bool_), reach)[at] if reach else None

        def colour_on(under: Floats, soft: Floats | None = soft, spots: Floats = spots) -> Floats:
            return _blended(under, ink.colour(spots), ink.blend) if soft is None else soft

        if apart is None:
            _mixed(part, at, amount, colour_on, False)
        else:
            _laid_over(part, at, amount, ink.colour(spots))
        work.journal.pictures.append((image, c0, r0, was))
        write_part(image, c0, r0, part)
        changed += len(rows)
    if not changed:
        raise ValueError("none of the sky was painted: the stroke is outside the picture, or where the sky ends, 15 degrees below the horizon")
    if SKY not in work.changed:
        work.changed.append(SKY)
    return {"on": SKY, "into": image.name, "texels": changed}


def _target(work: Work, points: Floats, on: str | None) -> bpy.types.Object | None:
    """What to paint: None is the sky, which a step names, or whose first pixel shows nothing else."""
    name = on if on is not None else work.on
    if name is not None and isinstance(cast(object, name), str) and name.upper() == SKY and name not in bpy.data.objects:
        if painted_sky() is None:
            raise ValueError("on: the scene has no sky to paint; make one first with the step sky")
        if not work.view.perspective:
            raise ValueError("on: the sky shows only in views with perspective: look with stand and toward, or through the camera")
        return None
    if name is None and work.view.perspective and painted_sky() is not None and not work.shows(points[0]):
        return None
    return work.target(points, on)


def pixel_sizes(view: Any, depths: Floats) -> Floats | float:
    """How large a pixel is at each depth."""
    return depths * view.pixel_size(1.0) if view.perspective else view.pixel_size(1.0)


def bleed(part: npt.NDArray[Any], painted: Bools, free: Bools) -> None:
    """Carry painted colour out over the empty texels beside it, in place."""
    tall, wide = painted.shape
    reached = painted.copy()  # what is at most that far from painted texels: only there is anything to do
    left, by = _BLEED, 1
    while left:  # by 1, 2 and 1 again is by 4
        by = min(by, left)
        was = reached.copy()
        reached[by:] |= was[:-by]
        reached[:-by] |= was[by:]
        was = reached.copy()
        reached[:, by:] |= was[:, :-by]
        reached[:, :-by] |= was[:, by:]
        left, by = left - by, 2 * by
    rows, columns = np.nonzero(reached & free & ~painted)
    # With a border, a texel beside each: never painted beyond the edge.
    done = np.zeros((tall + 2, wide + 2), dtype=np.bool_)
    done[1:-1, 1:-1] = painted
    here, colours = (rows + 1) * (wide + 2) + columns + 1, part.reshape(tall * wide, -1)
    mine, flags = rows * wide + columns, done.reshape(-1)
    for _round in range(_BLEED):
        for step, beside in ((-(wide + 2), -wide), (wide + 2, wide), (-1, -1), (1, 1)):
            takes = flags[here + step]
            if takes.any():
                goal = mine[takes]
                colours[goal] = colours[goal + beside]
                flags[here[takes]] = True
                here, mine = here[~takes], mine[~takes]
    painted[...] = done[1:-1, 1:-1]


def _softened(values: Floats, covered: Bools, reach: int) -> Floats:
    """Values evened out over ``reach`` texels, those of no surface left out."""
    count = covered.astype(np.float64)[..., None]
    total = np.where(covered[..., None], values, 0.0)
    reach = min(reach, 64)
    for _round in range(2):
        total, count = blurred(total, reach), blurred(count, reach)
    return total / np.maximum(count, 1e-9)


def _on_vertices(work: Work, obj: bpy.types.Object, sides: list[_Side], cover: Cover | None, ink: Ink, name: str, *, through: bool) -> int:
    """Paint a mesh's own colours."""
    mesh = cast(bpy.types.Mesh, obj.data)
    attribute = cast(Any, mesh.color_attributes[name])
    world = work.world(obj, mesh)
    matrix = np.array(cast(Any, obj.matrix_world), dtype=np.float64)
    normals = np.empty(3 * len(mesh.vertices), dtype=np.float32)
    mesh.vertex_normals.foreach_get("vector", cast(Any, normals))
    local = normals.reshape(-1, 3).astype(np.float64)
    turned = local @ np.linalg.pinv(matrix[:3, :3])
    turned /= np.maximum(np.linalg.norm(turned, axis=1, keepdims=True), 1e-12)

    thick = shell_of(obj) > 0.0 or (cover is not None and cover.backs)

    def facing(side: _Side, seen: Floats) -> Bools:
        if thick:
            return np.ones(len(seen), dtype=np.bool_)
        to_eye = work.view.eye - seen if work.view.perspective else np.broadcast_to(-work.view.direction, seen.shape)
        return np.einsum("nk,nk->n", turned @ side.turn.T, to_eye) > -0.1 * np.linalg.norm(to_eye, axis=1)

    # A smoothed thing lies a little inside its own vertices.
    amount, spots = _covered(work, obj, sides, cover, world, through=through, slack=4.0, normals=turned, facing=facing)
    hollow = None
    if ink.where in {"CAVITY", "EDGE"}:
        edges = np.empty(2 * len(mesh.edges), dtype=np.int32)
        mesh.edges.foreach_get("vertices", edges)
        hollow = _hollow(world, turned, edges.reshape(-1, 2))
    amount = amount * ink.share(world, turned, hollow)
    at = np.flatnonzero(amount > 1.0 / 512.0)
    if not len(at):
        return 0
    corners = attribute.domain == 'CORNER'
    verts = np.arange(len(world))
    if corners:
        verts = np.empty(len(mesh.loops), dtype=np.int32)
        mesh.loops.foreach_get("vertex_index", verts)
    values = np.empty(4 * len(attribute.data), dtype=np.float32)
    attribute.data.foreach_get("color_srgb", values)
    values = values.reshape(-1, 4)
    here = np.flatnonzero(amount[verts] > 1.0 / 512.0)
    under = values[here, :3].astype(np.float64)
    if ink.blend == "BLUR":
        edges = np.empty(2 * len(mesh.edges), dtype=np.int32)
        mesh.edges.foreach_get("vertices", edges)
        a, b = edges.reshape(-1, 2).T
        each = np.zeros((len(world), 3))
        each[verts] = values[:, :3]
        count = np.maximum(np.bincount(edges, minlength=len(world)), 1)[:, None]
        for _round in range(4):
            near_ = np.column_stack([np.bincount(a, each[b, k], len(world)) + np.bincount(b, each[a, k], len(world)) for k in range(3)])
            each = 0.4 * each + 0.6 * near_ / count
        colour = each[verts[here]]
    else:
        colour = _blended(under, ink.colour(spots[verts[here]]), ink.blend)
    values[here, :3] = under + amount[verts[here]][:, None] * (colour - under)
    attribute.data.foreach_set("color_srgb", values.ravel())
    return len(at)


# -- The steps ------------------------------------------------------------------------------------


def _one_of(value: object, arg: str, options: Sequence[str]) -> str:
    if not isinstance(value, str) or value.upper() not in options:
        raise ValueError(f"{arg} must be one of {', '.join(options)}, not {shown(value)}{suggest(str(value).upper(), options)}")
    return value.upper()


def _smallest(work: Work, points: Floats, obj: bpy.types.Object | None) -> float:
    return work.view.pixel_size(FAR) if obj is None else work.view.pixel_size(work.depth_near(points[:: max(len(points) // 16, 1)], obj))


def _is_away(work: Work, obj: bpy.types.Object, cover: Cover) -> bool:
    """Whether a thing shows where it is to be painted, but nowhere there within the cover's ``facing``."""
    rows, columns = np.nonzero(work.parts_of(obj))
    here = cover.at(np.column_stack([columns, rows]).astype(np.float64) + 0.5) > 1.0 / 512.0
    if cover.facing is None or not here.any():
        return False
    return bool((np.abs(_squarely(work, rows[here], columns[here])) <= cover.facing[0]).all())


def _squarely(work: Work, rows: Ints, columns: Ints) -> Floats:
    """How squarely what shows at some pixels faces the viewer, as a cosine: below 0 its back shows."""
    _part, _face, places, normals = work.sight.at(rows, columns)
    to_eye = work.view.eye - places if work.view.perspective else np.broadcast_to(-work.view.direction, places.shape)
    return np.einsum("nk,nk->n", normals, to_eye) / np.maximum(np.linalg.norm(to_eye, axis=1), 1e-12)


def _shows_its_back(work: Work, obj: bpy.types.Object, cover: Cover) -> bool:
    """Whether much of what a cover lies on is the back of a sheet, not a few pixels at a rim."""
    rows, columns = np.nonzero(work.parts_of(obj) if cover.keep is None else work.parts_of(obj) & cover.keep)
    here = cover.at(np.column_stack([columns, rows]).astype(np.float64) + 0.5) > 1.0 / 512.0
    if not here.any():
        return False
    return float((_squarely(work, rows[here], columns[here]) < -0.1).mean()) > 0.1


def _paint(work: Work, obj: bpy.types.Object | None, cover: Cover | None, ink: Ink, *, axes: str, through: bool, into: str, texture: int | None,
           own: bool, radius: float) -> dict[str, Any]:
    if obj is None:
        return on_sky(work, cover, ink, radius=radius)
    if into != "VERTICES":
        _also_painted(work, obj, own)
    slots = _slots(work, obj, _one_of(into, "into", INTO), picture_size(work, obj) if texture is None else whole(texture, "texture", low=64, high=8192),
                   flat=cover is None and ink.is_even)
    for slot in slots:
        if slot.image is not None and slot.image.source == 'FILE' and slot.image.packed_file is None:
            work.note(f"image {slot.image.name!r} is read from a file, which stays as it is: the painted picture is saved in the blend file")
    size = radius * _density(work, obj, slots[0]) if ink.blend == "BLUR" and slots[0].image is not None else 1.0
    changed = _lay_on(work, obj, cover, ink, slots, through=through, radius=size, axes=axes)
    if not changed:
        if cover is not None and cover.facing is not None and _is_away(work, obj, cover):
            raise Missed(f"nothing of {obj.name!r} was painted: all of it there is turned away from you further than 'facing'; give more degrees, or a view that faces it")
        if slots[0].image is not None and _is_torn(obj):
            raise ValueError(f"nothing of {obj.name!r} was painted: its UV map lies over itself or has no room for some faces; "
                             "the step {'do': 'surface', 'op': 'UNWRAP'} lays it out anew and keeps its paint")
        laid = slots[0].uv_map
        if laid is not None and laid != _active_uv(obj) and _for_a_part(obj, laid):
            raise Missed(f"nothing of {obj.name!r} was painted: its picture is laid out by the UV map {laid!r}, which has room for a part of it alone "
                         "(a face has its shadows there); lay a sheet of the same colour over what you want to paint and paint that, with the step "
                         "{'do': 'faces', 'op': 'COVER', 'by': 0.3}, which ends where clothes cover it")
        raise Missed(f"nothing of {obj.name!r} was painted: it does not show there" + ("" if ink.where is None else f", or nothing there is {ink.where.lower()}"))
    work.touch(obj, moved=False)
    into_ = slots[0].attribute if slots[0].image is None else slots[0].image.name
    return {"on": obj.name, "into": into_, "texels" if slots[0].image is not None else "vertices": changed}


def _density(work: Work, obj: bpy.types.Object, slot: _Slot) -> float:
    """Texels to a pixel of the picture, about: by the areas of the mesh and of its UVs."""
    mesh = cast(bpy.types.Mesh, obj.data)
    assert slot.image is not None and slot.uv_map is not None
    found = texel_density(obj, int(max(slot.image.size[:])), slot.uv_map) if len(mesh.polygons) else {}
    return float(found.get("median") or 0.0) * work.view.pixel_size(work.held.focus_depth) or 1.0


def _inked(*, shares: Floats, colours: Floats, line: tuple[Floats, Floats] | None, round_: bool,
          opacity: object, blend: object, grain: object, grain_size: float, where: object, seed: object) -> Ink:
    return Ink(shares, colours, line, round_, number(opacity, "opacity", low=0.0, high=1.0), _one_of(blend, "blend", BLENDS),
                number(grain, "grain", low=0.0, high=1.0), grain_size, None if where is None else _one_of(where, "where", WHERE),
                whole(seed, "seed", low=0, high=1_000_000))


def _facing(cover: Cover | None, value: float | None, *, through: bool, sky: bool) -> Cover | None:
    """A cover that goes only on what is turned at most so many degrees away from the viewer; None is all of a thing."""
    if value is None:
        return cover
    degrees = number(value, "facing", low=5.0, high=90.0)
    if sky:
        raise ValueError("facing: the sky has no sides; leave it out")
    if through:
        raise ValueError("facing: 'through' takes every side; give one of the two")
    return replace(cover or Cover(np.ones((1, 1), dtype=np.float32), 0.0, 0.0, 1.0, whole=True), facing=(math.cos(math.radians(degrees)), math.cos(math.radians(max(degrees - 15.0, 0.0)))))


def _along_a_rim(work: Work, path: object, on: str | None, wide: float, inset: float, hard: float, others: dict[str, object]) -> tuple[Floats, bpy.types.Object, Cover]:
    """The open edge that is meant, and what lies along it, ``wide`` pixels into the cloth."""
    from ._hem import hem_of  # which needs steps that need this module

    if path is None:
        raise ValueError("rim: paint along the open edge nearest to 'path', one pixel for all of it or a line beside a stretch of it")
    given = next((name for name, value in others.items() if value is not None), None)
    if given is not None:
        raise ValueError(f"rim: a border is as wide all along and on every side; leave out {given}")
    points = path_arg(path, "path")
    obj = work.target(points, on, edit=False, reach=40.0)
    if not isinstance(obj.data, bpy.types.Mesh):
        raise TypeError(f"on: {obj.name!r} is a {obj.type.lower()}, not a mesh")
    hem, pixels = hem_of(work, obj, points, wide, inset, hard)
    if np.isfinite(pixels).all():
        work.marks.append(pixels)
    return points, obj, Cover(np.zeros((1, 1), dtype=np.float32), 0.0, 0.0, 1.0, hem=hem)


def paint(work: Work, *, colour: object = None, path: object = None, area: object = None, everything: bool = False,
          width: object = 30, hardness: float = 0.7, opacity: float = 1.0, pressure: object = None, taper: bool = False,
          blend: str = "MIX", grain: float = 0.0, grain_size: float | None = None, where: str | None = None,
          dabs: float | None = None, dab: float | None = None, facing: float | None = None, through: bool = False, spill: bool = False, smooth: bool = True,
          rim: bool = False, inset: float = 0.0, softness: float = 2.0, into: str = "AUTO", texture: int | None = None, own: bool = False,
          on: str | None = None, seed: int = 0, mirror: object = None) -> dict[str, Any]:
    """Paint a stroke, an area or all of a thing in one colour."""
    if sum(entry is not None for entry in (path, area)) + bool(everything) != 1:
        raise ValueError("paint needs one of 'path' (a stroke), 'area' (an outline to fill) or 'all': true")
    mode = _one_of(blend, "blend", BLENDS)
    if colour is None and mode != "BLUR":
        raise ValueError("colour: which colour, '#rrggbb' or [r, g, b]?")
    tone = check_colour("#808080" if colour is None else colour)
    listed = isinstance(width, (Sequence, np.ndarray)) and not isinstance(width, str)
    widths = np.array([number(v, "width", low=0.0, high=4000.0) for v in cast("Sequence[object]", width)]) if listed else \
        np.array([number(width, "width", low=0.5, high=4000.0)])
    across = max(float(widths.max(initial=0.0)), 0.5)
    if dabs is not None and path is None:
        raise ValueError("dabs: only a stroke ('path') is made of dabs")
    if dab is not None and dabs is None:
        raise ValueError("dab is how wide the largest of a stroke's 'dabs' is: give 'dabs' too, how many (1 is a loose cover)")
    cover: Cover | None = None
    if inset and not rim:
        raise ValueError("inset is how far in from an open edge the paint begins: give 'rim' true too")
    if rim:
        points, obj, cover = _along_a_rim(work, path, on, across, number(inset, "inset", low=0.0, high=4000.0), number(hardness, "hardness", low=0.0, high=1.0),
                                          {"dabs": dabs, "pressure": pressure, "taper": taper or None, "a list of widths": listed or None, "facing": facing})
        through = True
    elif path is not None:
        points = path_arg(path, "path")
        obj = _target(work, points, on)
        soft = smoothed(points) if smooth else points
        line, along = resampled(soft, max(0.12 * across, 1.0)) if len(soft) > 1 else (soft, np.zeros(1))
        radii = np.full(len(line), 0.5 * across)
        far = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(soft, axis=0), axis=1))))
        knots = far[:: 8 if len(soft) > len(points) else 1] / max(float(far[-1]), 1e-9)  # how far along each pixel given is
        weights = np.array([number(v, "pressure", low=0.0, high=4.0) for v in cast("Sequence[object]", pressure)]) if pressure is not None else None
        for arg, given in (("width", widths / across if listed else None), ("pressure", weights)):
            if given is not None:
                if not len(given):
                    raise ValueError(f"{arg} is empty")
                if len(given) != len(points):  # spread evenly along the path, as 'draw' does
                    given = np.interp(np.linspace(0.0, 1.0, len(points)), np.linspace(0.0, 1.0, len(given)), given)
                radii *= np.interp(along, knots, given)
        if taper:
            radii *= np.sqrt(np.clip(4.0 * along * (1.0 - along), 0.0, 1.0)) * 0.95 + 0.05
        hard = number(hardness, "hardness", low=0.0, high=1.0)
        work.marks.append(line)
        if dabs is None:
            cover = _stroke(line, np.maximum(radii, 0.05), hard, work.view)
            inner = 0.5 * radii[:, None]  # what the middle half of its width runs over
            line = np.concatenate([line, *(line + inner * way for way in ((1, 0), (-1, 0), (0, 1), (0, -1)))])
        else:
            spots, sizes = _dabbed(line, along, radii, number(dabs, "dabs", low=0.0, high=4.0), whole(seed, "seed", low=0, high=1_000_000),
                                    None if dab is None else number(dab, "dab", low=0.5, high=4000.0))
            cover = _stroke(spots, np.maximum(sizes, 0.05), hard, work.view, joined=False)
            line = spots
        if obj is not None and not through and not spill:
            cover = replace(cover, keep=_parts_run_over(work, obj, cover, line))
    elif area is not None:
        points = path_arg(area, "area", least=3)
        middle = points.mean(axis=0, keepdims=True)
        obj = _target(work, np.concatenate([middle, points]), on)
        outline_ = smoothed(points, closed=True) if smooth and len(points) > 4 else points
        cover = filled(outline_, number(softness, "softness", low=0.0, high=2000.0), work.view)
        work.marks.append(np.concatenate([outline_, outline_[:1]]))
    else:
        points = np.array([[0.5 * work.view.width, 0.5 * work.view.height]])
        obj = _target(work, points, on)
    pixel = _smallest(work, points, obj)
    grit = max(across, 6.0) / 5.0 * pixel if grain_size is None else number(grain_size, "grain_size", low=0.5, high=4000.0) * pixel
    ink = _inked(shares=np.zeros(1), colours=tone[None], line=None, round_=False, opacity=opacity, blend=mode, grain=grain,
                grain_size=grit, where=where, seed=seed)
    cover = _facing(cover, facing, through=bool(through), sky=obj is None)
    return _paint(work, obj, cover, ink, axes=work.mirror if mirror is None else symmetry(mirror), through=bool(through), into=into, texture=texture, own=bool(own), radius=0.25 * across)


def gradient(work: Work, *, start: object, to: object, colours: object, area: object = None, round: bool = False,
             opacity: float = 1.0, blend: str = "MIX", grain: float = 0.0, grain_size: float | None = None,
             where: str | None = None, facing: float | None = None, through: bool | None = None, smooth: bool = True, softness: float = 2.0, into: str = "AUTO",
             texture: int | None = None, own: bool = False, on: str | None = None, seed: int = 0, mirror: object = None) -> dict[str, Any]:
    """Paint a run of colours from one pixel to another, over all of a thing or an area of it."""
    first, last = point_arg(start, "start"), point_arg(to, "to")
    if np.allclose(first, last):
        raise ValueError("start and to are the same pixel: a gradient runs from one to the other")
    shares, tones = colour_runs(colours)
    cover = None
    if area is not None:
        points = path_arg(area, "area", least=3)
        obj = _target(work, np.concatenate([points.mean(axis=0, keepdims=True), points]), on)
        outline_ = smoothed(points, closed=True) if smooth and len(points) > 4 else points
        cover = filled(outline_, number(softness, "softness", low=0.0, high=2000.0), work.view)
        work.marks.append(np.concatenate([outline_, outline_[:1]]))
    else:
        points = np.array([first, 0.5 * (first + last), last])
        obj = _target(work, points, on)
    pixel = _smallest(work, points, obj)
    grit = 6.0 * pixel if grain_size is None else number(grain_size, "grain_size", low=0.5, high=4000.0) * pixel
    ink = _inked(shares=shares, colours=tones, line=(first, last), round_=bool(round), opacity=opacity, blend=blend, grain=grain,
                grain_size=grit, where=where, seed=seed)
    if ink.blend == "BLUR":
        raise ValueError("blend: a gradient cannot BLUR; paint with it")
    work.marks.append(np.array([first, last]))
    # Over all of a thing, but only on what shows of an area; and with 'facing' on one side.
    deep = area is None and facing is None if through is None else bool(through)
    cover = _facing(cover, facing, through=deep, sky=obj is None)
    return _paint(work, obj, cover, ink, axes=work.mirror if mirror is None else symmetry(mirror), through=deep, into=into, texture=texture, own=bool(own), radius=1.0)
