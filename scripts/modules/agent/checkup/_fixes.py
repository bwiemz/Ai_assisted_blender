# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""Mending what a checkup found."""

from __future__ import annotations

import contextlib
import math
from collections.abc import Callable, Generator
from pathlib import Path
from typing import Any

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector

from .. import contact, uv
from .._checks import CHECKS
from ..export import checks
from ._mesh import Found, Surface
from ._things import ENGINE_CHECKS, extent, move_apart

__all__ = ("FIXES", "MESH_FIXES")

_Part = bmesh.types.BMVert | bmesh.types.BMEdge | bmesh.types.BMFace
#: Faces joined along an edge that turn more than this keep a hard edge there.
_HARD = math.radians(30.0)
#: Beyond this many faces a mesh is unwrapped the quick way.
_MANY = 60_000


@contextlib.contextmanager
def _editing(mesh: bpy.types.Mesh) -> Generator[bmesh.types.BMesh, None, None]:
    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        for items in (bm.verts, bm.edges, bm.faces):
            items.ensure_lookup_table()
        yield bm
        bm.to_mesh(mesh)
    finally:
        bm.free()
    mesh.update()


def _drop_loose(bm: bmesh.types.BMesh) -> None:
    edges: list[_Part] = [edge for edge in bm.edges if not edge.link_faces]
    _ = bmesh.ops.delete(bm, geom=edges, context='EDGES')
    _ = bmesh.ops.delete(bm, geom=[vert for vert in bm.verts if not vert.link_faces], context='VERTS')


def _loose(mesh: bpy.types.Mesh, _found: Found) -> None:
    with _editing(mesh) as bm:
        _drop_loose(bm)


def _zero_area(mesh: bpy.types.Mesh, found: Found) -> None:
    size = Surface(mesh).size
    with _editing(mesh) as bm:
        _ = bmesh.ops.dissolve_degenerate(bm, dist=max(size * 2e-6, 1e-8), edges=bm.edges[:])
        flat: list[_Part] = [face for face in bm.faces if face.calc_area() <= (size * 1e-6) ** 2]
        if len(flat) <= found.count:
            _ = bmesh.ops.delete(bm, geom=flat, context='FACES_ONLY')
        _drop_loose(bm)


def _faces_out(mesh: bpy.types.Mesh, found: Found) -> None:
    with _editing(mesh) as bm:
        _ = bmesh.ops.delete(bm, geom=[bm.faces[int(i)] for i in found.which], context='FACES_ONLY')
        _drop_loose(bm)


def _join(mesh: bpy.types.Mesh, found: Found) -> None:
    normals = None
    if mesh.has_custom_normals:  # joined corners would be smoothed together
        normals = np.empty(len(mesh.loops) * 3, dtype=np.float32)
        mesh.corner_normals.foreach_get("vector", normals)
    corners = len(mesh.loops)
    surface = Surface(mesh)
    ends = np.unique(surface.edges[found.which])
    with _editing(mesh) as bm:
        middles = {_spot(edge, surface.size) for edge in (bm.edges[int(i)] for i in found.which)}
        _ = bmesh.ops.remove_doubles(bm, verts=[bm.verts[int(i)] for i in ends], dist=max(surface.size * 2e-6, 1e-7))
        for edge in bm.edges:
            if len(edge.link_faces) == 2 and _spot(edge, surface.size) in middles and edge.calc_face_angle() > _HARD:
                edge.smooth = False
    if normals is not None and len(mesh.loops) == corners:
        mesh.normals_split_custom_set(normals.reshape(-1, 3))


def _spot(edge: bmesh.types.BMEdge, size: float) -> tuple[int, ...]:
    """A number for where the middle of an edge is."""
    step = max(size * 1e-5, 1e-6)
    return tuple(round(v / step) for v in (edge.verts[0].co + edge.verts[1].co) / 2.0)


def _fill(mesh: bpy.types.Mesh, found: Found) -> None:
    with _editing(mesh) as bm:
        made = bmesh.ops.holes_fill(bm, edges=[bm.edges[int(i)] for i in found.which], sides=0)["faces"]
        if not made:
            raise RuntimeError("its edges do not go round in a ring; it needs filling by hand (F in Edit Mode)")
        layers = list(bm.loops.layers.uv.values())
        for face in made:
            beside = [loop.link_loop_radial_next for loop in face.loops if loop.link_loop_radial_next is not loop]
            if beside and beside[0].vert is beside[0].link_loop_radial_next.vert:
                face.normal_flip()
            for loop in face.loops:
                other = loop.link_loop_radial_next
                if other is loop:
                    continue
                face.material_index, face.smooth = other.face.material_index, other.face.smooth
                twin = other if other.vert is loop.vert else other.link_loop_next
                for layer in layers:
                    loop[layer].uv = twin[layer].uv
        bm.normal_update()
        bent = [face for face in made if len(face.verts) > 4
                and max(abs((vert.co - face.verts[0].co).dot(face.normal)) for vert in face.verts)
                > 1e-3 * face.calc_perimeter()]
        if bent:
            _ = bmesh.ops.triangulate(bm, faces=bent)


def _turn(mesh: bpy.types.Mesh, found: Found) -> None:
    with _editing(mesh) as bm:
        _ = bmesh.ops.reverse_faces(bm, faces=[bm.faces[int(i)] for i in found.which])


def _sharpen(mesh: bpy.types.Mesh, _found: Found) -> None:
    surface = Surface(mesh)
    sharp = surface.sharp.copy()
    sharp[surface.pairs[0][surface.bend > math.radians(38.0)]] = True
    attribute = mesh.attributes.get("sharp_edge") or mesh.attributes.new("sharp_edge", 'BOOLEAN', 'EDGE')
    attribute.data.foreach_set("value", sharp)  # pyright: ignore[reportAttributeAccessIssue]
    mesh.update()


def _smooth(mesh: bpy.types.Mesh, found: Found) -> None:
    mesh.shade_smooth()
    _sharpen(mesh, found)


#: How what is wrong with a mesh is mended.
MESH_FIXES: dict[str, Callable[[bpy.types.Mesh, Found], None]] = {
    "LOOSE": _loose, "ZERO_AREA": _zero_area, "DOUBLED_FACES": _faces_out, "NOT_JOINED": _join,
    "INSIDE_FACES": _faces_out, "HOLES": _fill, "INSIDE_OUT": _turn, "STRAY": _faces_out,
    "BLURRED_CORNERS": _sharpen, "FACETED": _smooth,
}


# -- Objects -----------------------------------------------------------------------------------------


@contextlib.contextmanager
def _alone(obj: bpy.types.Object) -> Generator[None, None, None]:
    """With only this object selected and active, for operators."""
    with bpy.context.temp_override(object=obj, active_object=obj, selected_objects=[obj],
                                   selected_editable_objects=[obj]):
        yield


def _remove(obj: bpy.types.Object, _data: dict[str, Any]) -> None:
    bpy.data.objects.remove(obj)


def _relink(_obj: bpy.types.Object, data: dict[str, Any]) -> None:
    for image in data["images"]:
        path: Path | None = data["there"].get(image.name_full)
        if path is not None:
            image.filepath = bpy.path.relpath(str(path))
            image.reload()


def _close(obj: bpy.types.Object, data: dict[str, Any]) -> None:
    mesh = obj.data
    assert isinstance(mesh, bpy.types.Mesh)
    if not data["found"].data["sheet"]:
        _fill(mesh, data["found"])
        return
    solidify = obj.modifiers.new("Thickness", 'SOLIDIFY')
    assert isinstance(solidify, bpy.types.SolidifyModifier)
    unit = bpy.context.scene.unit_settings.scale_length * 1000.0 if bpy.context.scene else 1000.0
    solidify.thickness = 2.0 * data["least"] / unit / max(min(abs(v) for v in obj.scale), 1e-6)
    solidify.use_even_offset = True


def _solid(obj: bpy.types.Object, _data: dict[str, Any]) -> None:
    nothing = bpy.data.collections.new("Nothing")
    try:
        union = obj.modifiers.new("One Solid", 'BOOLEAN')
        assert isinstance(union, bpy.types.BooleanModifier)
        union.operation, union.solver, union.use_self = 'UNION', 'EXACT', True
        union.operand_type, union.collection = 'COLLECTION', nothing
        with _alone(obj):
            _ = bpy.ops.object.modifier_apply(modifier=union.name, single_user=True)
    finally:
        bpy.data.collections.remove(nothing)


def _unwrap(obj: bpy.types.Object, _data: dict[str, Any]) -> None:
    mesh = obj.data
    assert isinstance(mesh, bpy.types.Mesh)
    if len(mesh.polygons) <= _MANY:
        _ = uv.unwrap(obj)
        return
    layer = bpy.context.view_layer
    assert layer is not None
    before = [other for other in layer.objects if other.select_get()], layer.objects.active
    for other in before[0]:
        other.select_set(False)
    obj.select_set(True)
    layer.objects.active = obj
    try:
        _ = bpy.ops.object.mode_set(mode='EDIT')
        _ = bpy.ops.mesh.select_all(action='SELECT')
        _ = bpy.ops.uv.smart_project(island_margin=0.002)
    finally:
        _ = bpy.ops.object.mode_set(mode='OBJECT')
        obj.select_set(False)
        for other in before[0]:
            other.select_set(True)
        layer.objects.active = before[1]


def _apply_scale(obj: bpy.types.Object, _data: dict[str, Any]) -> None:
    with _alone(obj):
        _ = bpy.ops.object.transform_apply(location=False, rotation=False, scale=True, isolate_users=True)


def _resize(_obj: bpy.types.Object | None, data: dict[str, Any]) -> None:
    """Scale everything about the middle of where it stands."""
    objects: list[bpy.types.Object] = data["objects"]
    low, high = extent([obj for obj in objects if obj.dimensions.length > 0.0])
    foot = Vector(((low.x + high.x) / 2.0, (low.y + high.y) / 2.0, low.z))
    matrix = Matrix.Translation(foot) @ Matrix.Scale(data["factor"], 4) @ Matrix.Translation(-foot)
    chosen = set(objects)
    for obj in objects:
        parent = obj.parent
        while parent is not None and parent not in chosen:
            parent = parent.parent
        if parent is None:
            obj.matrix_world = matrix @ obj.matrix_world


def _lighten(obj: bpy.types.Object, data: dict[str, Any]) -> None:
    decimate = obj.modifiers.new("Fewer Faces", 'DECIMATE')
    assert isinstance(decimate, bpy.types.DecimateModifier)
    decimate.ratio = data["ratio"] * 0.99
    first = next((i for i, modifier in enumerate(obj.modifiers) if modifier.type == 'ARMATURE'), None)
    if first is not None:  # bones move what is left
        obj.modifiers.move(len(obj.modifiers) - 1, first)


def _set_down(_obj: bpy.types.Object, data: dict[str, Any]) -> None:
    _ = contact.drop(data["objects"], ground=data["ground"])


def _apart(obj: bpy.types.Object, data: dict[str, Any]) -> None:
    move_apart(obj, data["at"])


def _origin(obj: bpy.types.Object, _data: dict[str, Any]) -> None:
    with _alone(obj):
        _ = bpy.ops.object.origin_set(type='ORIGIN_GEOMETRY', center='BOUNDS')


def _slots(obj: bpy.types.Object, data: dict[str, Any]) -> None:
    mesh = obj.data
    assert isinstance(mesh, bpy.types.Mesh)
    for index in sorted(data["found"].data["slots"], reverse=True):
        _ = mesh.materials.pop(index=index)  # the faces of those after it follow


def _rendered(obj: bpy.types.Object, _data: dict[str, Any]) -> None:
    obj.hide_render = False


def _engine(_obj: bpy.types.Object, data: dict[str, Any]) -> None:
    _ = checks.fix([data["issue"]])


def _camera(_obj: bpy.types.Object | None, _data: dict[str, Any]) -> None:
    from .. import shots

    _ = shots.suggest(count=1)
    _ = shots.take(1)


def _light(_obj: bpy.types.Object | None, data: dict[str, Any]) -> None:
    from .. import lighting

    low, high = extent([obj for obj in data["objects"] if obj.dimensions.length > 0.0])
    _ = lighting.light("BRIGHT_DAY" if (high - low).length > 15.0 else "PRODUCT")


#: How what is wrong with an object, or with it all, is mended.
FIXES: dict[str, Callable[[Any, dict[str, Any]], None]] = {
    "TWICE": _remove, "MISSING_PICTURE": _relink, "OPEN": _close, "CROSSING": _solid, "NO_PICTURE_MAP": _unwrap,
    "NO_UV": _unwrap, "MIRRORED_SCALE": _apply_scale, "UNEVEN_SCALE": _apply_scale, "SCALE": _apply_scale,
    "TINY": _resize, "HUGE": _resize, "HEAVY": _lighten, "FLOATING": _set_down, "FLICKER": _apart,
    "FAR_ORIGIN": _origin, "UNUSED_SLOTS": _slots, "NOT_RENDERED": _rendered, "NO_CAMERA": _camera, "NO_LIGHT": _light,
    **{code: _engine for code in ENGINE_CHECKS if CHECKS[code].fix},
}
