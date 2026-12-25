# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""Pieces to objects of the file, and back from them."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any, cast

import bpy
import numpy as np
import numpy.typing as npt
from mathutils import Matrix, Vector

from .._breakage import PIECE, RECORD, WHOLE
from .._nearest import Surface
from ._cut import INSIDE, Joint, Piece
from ._flat import Flat, Layer
from ._paint import GRAIN, LOCAL, METRES, RANDOM, WORLD, Paint, random_of
from ._solids import NORMAL, Solid

__all__ = ("Broken", "build", "read")

Floats = npt.NDArray[np.float64]
Ints = npt.NDArray[np.int64]
_HULLS, _HULL_STARTS = "agent_hulls", "agent_hull_starts"


@dataclass
class Broken:
    """
    Something broken, read back from the file.

    :ivar numbers: Each piece's number, which its joints are by.
    :ivar centers: Each piece's centre of mass before it moved, in the empty's space; its object's origin.
    :ivar joints: Two pieces (places in the lists here), and ``Joint``'s area, place (3) and cracked.
    """

    empty: bpy.types.Object
    record: dict[str, Any]
    pieces: list[bpy.types.Object]
    numbers: list[int]
    centers: Floats
    masses: Floats
    kinds: list[str]
    links: Ints
    joints: Floats
    wholes: list[bpy.types.Object]

    def hulls(self, index: int) -> list[Floats]:
        """The convex shapes a piece bumps into things with, from its centre, in the empty's directions."""
        obj = self.pieces[index]
        mesh = cast(bpy.types.Mesh, obj.data)
        turn = np.array(cast(Any, rest_of(obj).to_quaternion().to_matrix()))
        stored = cast(Any, mesh).get(_HULLS)
        if stored is None:
            flat = np.empty(len(mesh.vertices) * 3, dtype=np.float32)
            mesh.vertices.foreach_get("co", flat)
            return [corners_of(flat.reshape(-1, 3).astype(np.float64)) @ turn.T]
        points = np.array(stored, dtype=np.float64).reshape(-1, 3) @ turn.T
        return np.split(points, np.array(cast(Any, mesh)[_HULL_STARTS], dtype=np.int64)[1:])


def rest_of(obj: bpy.types.Object) -> Matrix:
    """Where a piece is before it moves, in its empty's space."""
    return Matrix([list(cast(Any, obj)["agent_rest"])[k:k + 4] for k in range(0, 16, 4)])


def _inner_normals(flat: Flat, inside: npt.NDArray[np.bool_]) -> Floats:
    """A normal for each corner of the broken faces, smooth where they run on, and sharp at their edges."""
    facing, areas, _middle = flat.normals()
    owners = flat.owners
    out = facing[owners]
    # Each corner with every other of the broken faces at its point: only what faces about the same way counts.
    corners = np.flatnonzero(inside[owners])
    corners = corners[np.argsort(flat.corners[corners], kind="stable")]
    _points, first, count = np.unique(flat.corners[corners], return_index=True, return_counts=True)
    times = np.repeat(count, count)
    one = np.repeat(np.arange(len(corners)), times)
    step = np.arange(len(one)) - np.repeat(np.cumsum(times) - times, times)
    other = np.repeat(np.repeat(first, count), times) + step
    a, b = owners[corners[one]], owners[corners[other]]
    alike = np.einsum("ij,ij->i", facing[a], facing[b]) > 0.75
    total = np.zeros((len(corners), 3))
    np.add.at(total, one[alike], facing[b[alike]] * areas[b[alike], None])
    out[corners] = total / np.maximum(np.linalg.norm(total, axis=1), 1e-30)[:, None]
    return out


def _dressed(piece: Piece, solids: Sequence[Solid], paint: Paint, origin: Vector) -> Flat:
    """A piece's surface with its materials, normals, UVs, and the attributes these need."""
    solid = solids[piece.solid]
    flat = replace(piece.flat, layers=dict(piece.flat.layers))
    mark = flat.layers.pop(INSIDE, None)
    inside = np.zeros(len(flat.slots), dtype=np.bool_) if mark is None else mark.values[:, 0] > 0
    settled = [paint.outside(material) for material in flat.materials] or [(None, frozenset[str]())]
    materials = [material for material, _needs in settled]
    needs = frozenset[str]().union(*(found for _material, found in settled))
    slots = np.minimum(flat.slots, len(materials) - 1)
    normal = flat.layers.pop(NORMAL, None)
    if inside.any():
        outer = solid.flat.materials[_most(solid.flat)] if solid.flat.materials else None
        inner = paint.inside(piece.kind, outer)
        if inner is outer:
            inner, found = paint.outside(outer)
            needs |= found
        if inner not in materials:
            materials.append(inner)
        slots = np.where(inside, materials.index(inner), slots)
        needs |= {GRAIN}
        for name, layer in flat.layers.items():
            if layer.kind == "FLOAT2" and layer.domain == "CORNER":
                flat.layers[name] = replace(layer, values=_box_uv(flat, inside, solid, layer.values))
    if normal is not None or inside.any():
        given = _inner_normals(flat, inside)
        if normal is not None:
            old = normal.values.astype(np.float64)
            size = np.linalg.norm(old, axis=1)
            keep = ~inside[flat.owners] & (size > 0.1)
            given[keep] = old[keep] / size[keep][:, None]
        flat.layers["custom_normal"] = Layer("FLOAT_VECTOR", "CORNER", given.astype(np.float32))
        flat.flat = np.zeros(len(flat.slots), dtype=np.bool_)  # its normals say what is, but not to all who read it
    flat.materials, flat.slots = materials, slots
    turn, place, scale = home_of(solid)
    for name in needs:
        if name == GRAIN:
            values = flat.points @ solid.axes.T - (solid.low + solid.high) / 2.0
        elif name == WORLD:
            values = flat.points + np.array(origin[:])
        else:
            values = (flat.points - place) @ turn
            values = values / scale if name == LOCAL else values
        assert name in {GRAIN, WORLD, LOCAL, METRES}
        flat.layers[name] = Layer("FLOAT_VECTOR", "POINT", values.astype(np.float32))
    return flat


def _most(flat: Flat) -> int:
    """The material slot most of a surface is in."""
    return min(int(np.bincount(flat.slots, flat.normals()[1]).argmax()), len(flat.materials) - 1)


def home_of(solid: Solid) -> tuple[Floats, Floats, Floats]:
    """The rotation (its columns the object's axes), the place and the scale of the object a solid is of."""
    place, turn, scale = solid.source.local.inverted_safe().decompose()
    return np.array(cast(Any, turn.to_matrix())), np.array(place[:]), np.array([v or 1.0 for v in scale[:]])


def _box_uv(flat: Flat, inside: npt.NDArray[np.bool_], solid: Solid, values: npt.NDArray[Any]) -> npt.NDArray[Any]:
    """UVs for the broken faces: laid on from the solid's sides, as large as on its outside."""
    outer = solid.flat
    uv = outer.layers.get(flat.uv[0] or next(iter(flat.layers)))
    density = 1.0
    if uv is not None and uv.kind == "FLOAT2":
        after = outer.next_corner()
        a, b = uv.values.astype(np.float64), uv.values[after].astype(np.float64)
        start = np.repeat(a[outer.starts[:-1]], outer.counts, axis=0)
        cross = (a - start)[:, 0] * (b - start)[:, 1] - (a - start)[:, 1] * (b - start)[:, 0]
        laid = np.abs(np.add.reduceat(cross, outer.starts[:-1])).sum() / 2.0
        density = float(np.sqrt(laid / max(outer.normals()[1].sum(), 1e-30))) or 1.0
    facing, _areas, _middle = flat.normals()
    corners = np.flatnonzero(inside[flat.owners])
    along = flat.points[flat.corners[corners]] @ solid.axes.T
    side = np.abs(facing[flat.owners[corners]] @ solid.axes.T).argmax(axis=1)
    pick = np.array([(1, 2), (0, 2), (0, 1)])[side]
    out = values.copy()
    out[corners] = np.take_along_axis(along, pick, axis=1) * density
    return out


def _spread(count: int) -> Floats:
    """Directions spread evenly all round."""
    steps = np.arange(count) + 0.5
    up, turn = np.arccos(1.0 - 2.0 * steps / count), np.pi * (1.0 + 5.0**0.5) * steps
    return np.column_stack([np.cos(turn) * np.sin(up), np.sin(turn) * np.sin(up), np.cos(up)])


_WAYS = _spread(80)


def corners_of(points: Floats) -> Floats:
    """The points of a convex shape that matter to it: the furthest each way. Bumping into others costs by them."""
    if len(points) <= 16:
        return points
    # As if it were as wide as it is long, or the ends of a thin one would be all there is.
    middle, sides = (points.max(axis=0) + points.min(axis=0)) / 2.0, np.maximum(np.ptp(points, axis=0), 1e-9)
    return points[np.unique((((points - middle) / sides) @ _WAYS.T).argmax(axis=0))]


def build(name: str, objects: Sequence[bpy.types.Object], solids: Sequence[Solid], pieces: Sequence[Piece],
          joints: Sequence[Joint], origin: Vector, record: dict[str, Any]) -> bpy.types.Object:
    """
    The pieces as objects under one empty, in a collection of their own, with a copy of each of ``objects`` that is
    seen until they part.
    """
    paint = Paint()
    collection = bpy.data.collections.new(f"{name} Broken")
    (objects[0].users_collection or (bpy.context.scene.collection,))[0].children.link(collection)
    empty = bpy.data.objects.new(f"{name} Broken", None)
    empty.empty_display_size = 0.1 * max(float(np.ptp(np.array([s.corners for s in solids]).reshape(-1, 3), axis=0).max()), 0.01)
    empty.location = origin
    collection.objects.link(empty)
    # New objects have their places without an update of the whole scene, which would be one for each.
    for number, piece in enumerate(pieces):
        solid = solids[piece.solid]
        turn, place, scale = home_of(solid)
        flat = _dressed(piece, solids, paint, origin)
        flat.points = (flat.points - piece.center) @ turn
        if "custom_normal" in flat.layers:
            layer = flat.layers["custom_normal"]
            flat.layers["custom_normal"] = replace(layer, values=(layer.values @ turn).astype(np.float32))
        mesh = flat.to_mesh(f"{name} Piece")
        source = solid.source.obj.data
        if isinstance(source, bpy.types.Mesh):  # generated coordinates run on over all pieces
            mesh.use_auto_texspace = False
            offset = (piece.center - place) @ turn
            mesh.texspace_location = (np.array(source.texspace_location[:]) * scale - offset).tolist()
            mesh.texspace_size = np.maximum(np.abs(np.array(source.texspace_size[:]) * scale), 1e-6).tolist()
        if len(piece.hulls) > 1:
            hulls = [corners_of((points - piece.center) @ turn) for points in piece.hulls]
            cast(Any, mesh)[_HULLS] = np.concatenate(hulls).astype(np.float64).ravel().tolist()
            cast(Any, mesh)[_HULL_STARTS] = np.cumsum([0, *(len(points) for points in hulls[:-1])]).tolist()
        obj = bpy.data.objects.new(f"{name} Piece", mesh)
        rest = Matrix.Translation(piece.center.tolist()) @ Matrix(turn.tolist()).to_4x4()
        obj.rotation_mode = 'QUATERNION'
        obj.location, obj.rotation_quaternion = rest.to_translation(), rest.to_quaternion()
        obj.parent = empty
        obj[PIECE], cast(Any, obj)[RANDOM] = number, random_of(solid.source.obj)
        cast(Any, obj)["agent_rest"] = [value for row in rest for value in row]
        collection.objects.link(obj)
    for source in objects:
        whole = cast(bpy.types.Object, source.copy())
        whole.name = f"{source.name} Whole"
        whole.animation_data_clear()
        whole.parent, whole[WHOLE] = empty, True
        place = Matrix.Translation((-origin)[:]) @ source.matrix_world
        whole.matrix_parent_inverse = Matrix.Identity(4)
        whole.delta_location, whole.delta_scale = (0.0, 0.0, 0.0), (1.0, 1.0, 1.0)
        whole.delta_rotation_euler, whole.delta_rotation_quaternion = (0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0)
        whole.rotation_mode = 'QUATERNION'
        whole.matrix_basis = place
        while whole.constraints:
            whole.constraints.remove(whole.constraints[0])
        cast(Any, whole)["agent_rest"] = [value for row in place for value in row]
        cast(Any, whole)[RANDOM] = random_of(source)
        for slot, own in zip(whole.material_slots, source.material_slots, strict=True):
            seen = paint.whole(own.material)
            if seen is not own.material:
                slot.link, slot.material = 'OBJECT', seen
        collection.objects.link(whole)
    empty[RECORD] = json.dumps(record | {
        "mass": [round(piece.mass, 6) for piece in pieces], "kind": [piece.kind for piece in pieces],
        "joints": [[j.a, j.b, float(f"{j.area:.5g}"), *(round(float(v), 5) for v in j.at), int(j.cracked)] for j in joints],
        "hidden": {obj.name: [obj.hide_viewport, obj.hide_render] for obj in objects},
    })
    show_whole(empty, True)
    for obj in objects:
        obj.hide_viewport = obj.hide_render = True
    return empty


def without_lines() -> None:
    """
    Turn "Relationship Lines" off in the 3D views: Blender draws a dashed one from each piece to the empty, and with
    hundreds of pieces one would see little else.
    """
    manager = bpy.context.window_manager
    for window in () if manager is None else manager.windows:
        for area in window.screen.areas:
            for space in area.spaces:
                if isinstance(space, bpy.types.SpaceView3D):
                    space.overlay.show_relationship_lines = False


def show_whole(empty: bpy.types.Object, whole: bool) -> None:
    """Show what is broken as it was, or its pieces."""
    for obj in empty.children:
        if WHOLE in obj:
            obj.hide_viewport = obj.hide_render = not whole
        elif PIECE in obj:
            obj.hide_viewport = obj.hide_render = whole


def read(empty: bpy.types.Object) -> Broken:
    """Something broken, as it is now: pieces that were deleted are no longer part of it."""
    record = json.loads(cast(str, cast(Any, empty)[RECORD]))
    pieces = sorted((obj for obj in empty.children if PIECE in obj and obj.type == 'MESH'),
                    key=lambda obj: cast(int, cast(Any, obj)[PIECE]))
    numbers = [cast(int, cast(Any, obj)[PIECE]) for obj in pieces]
    place = {number: k for k, number in enumerate(numbers)}
    if len(place) != len(pieces):
        raise ValueError(f"{empty.name!r} has a copy of one of its pieces under it: take the copy out of it first")
    kept = [row for row in record["joints"] if row[0] in place and row[1] in place]
    return Broken(empty, record, pieces, numbers,
                  np.array([rest_of(obj).to_translation()[:] for obj in pieces]).reshape(-1, 3),
                  np.array([record["mass"][n] for n in numbers], dtype=np.float64),
                  [record["kind"][n] for n in numbers],
                  np.array([(place[row[0]], place[row[1]]) for row in kept], dtype=np.int64).reshape(-1, 2),
                  np.array([row[2:] for row in kept], dtype=np.float64).reshape(-1, 5),
                  [obj for obj in empty.children if WHOLE in obj])


def surface_of(broken: Broken) -> Surface:
    """All the pieces' surfaces as one, in the empty's space, as they were."""
    points: list[Floats] = []
    triangles: list[Ints] = []
    count = 0
    for obj in broken.pieces:
        flat = Flat.of(cast(bpy.types.Mesh, obj.data))
        rest = np.array(cast(Any, rest_of(obj)))
        points.append(flat.points @ rest[:3, :3].T + rest[:3, 3])
        triangles.append(flat.triangles() + count)
        count += len(flat.points)
    return Surface(np.concatenate(points), np.concatenate(triangles))
