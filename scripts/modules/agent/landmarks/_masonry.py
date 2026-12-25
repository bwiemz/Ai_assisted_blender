# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Things built of closed solids, each in the material of its slot, and cutting them: what the landmarks are
made of, and what makes ruins of them. Everything stays closed, so it can be cut again, printed and exported.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from itertools import pairwise
from typing import Any, cast

import bmesh
import bpy
import numpy as np
import numpy.typing as npt
from mathutils import Matrix

from .._uvproject import world_align
from ..parts import assign

__all__ = ("SLOTS", "Masonry", "bared", "cut", "dressed", "regular", "slot_of", "slots_of", "solids_of", "up_at")

Floats = npt.NDArray[np.float64]
Ints = npt.NDArray[np.int64]
Point = tuple[float, float]

#: What a landmark's faces are made of, in the order of its materials.
SLOTS = ("stone", "trim", "roof", "wood", "metal", "paint", "glass", "light")


def regular(sides: int, radius: float, turn: float = 0.0) -> Floats:
    """A regular polygon's corners, counter-clockwise, the first at ``turn`` radians."""
    angle = turn + np.arange(sides) * 2.0 * math.pi / sides
    return radius * np.column_stack((np.cos(angle), np.sin(angle)))


class Masonry:
    """
    A bmesh of closed solids. ``openings`` are cut through all of them at the end.
    """

    def __init__(self) -> None:
        self.bm: bmesh.types.BMesh = bmesh.new()
        self.holes: bmesh.types.BMesh = bmesh.new()

    # -- Solids -----------------------------------------------------------------------------------

    def solid(self, points: Sequence[Sequence[float]] | Floats, faces: Sequence[Sequence[int]], slot: str,
              into: bmesh.types.BMesh | None = None) -> None:
        """A closed solid of ``points`` and the ``faces`` between them, however they are wound."""
        bm = self.bm if into is None else into
        verts = [bm.verts.new([float(v) for v in point]) for point in points]
        made: list[bmesh.types.BMFace] = []
        for face in faces:
            one = bm.faces.new([verts[k] for k in face])
            one.material_index = SLOTS.index(slot)
            made.append(one)
        _ = bmesh.ops.recalc_face_normals(bm, faces=made)

    def loft(self, rings: Sequence[Floats], slot: str, into: bmesh.types.BMesh | None = None) -> None:
        """A solid through rings of the same number of points (N x 3), capped at both ends."""
        count = len(rings[0])
        faces: list[list[int]] = [list(range(count)), list(range((len(rings) - 1) * count, len(rings) * count))]
        for k in range(len(rings) - 1):
            faces += [[k * count + j, k * count + (j + 1) % count, (k + 1) * count + (j + 1) % count, (k + 1) * count + j]
                      for j in range(count)]
        self.solid(np.concatenate(rings), faces, slot, into)

    def prism(self, outline: Floats, z0: float, z1: float, slot: str, *, top: Floats | None = None) -> None:
        """An outline (N x 2) from ``z0`` up to ``z1``, where it is ``top``."""
        self.loft([_at(outline, z0), _at(outline if top is None else top, z1)], slot)

    def hollow(self, outline: Floats, inner: Floats, z0: float, z1: float, slot: str, *, top: Floats | None = None,
               inner_top: Floats | None = None) -> None:
        """A wall round a hollow, between two outlines of as many points."""
        count = len(outline)
        rings = [_at(outline, z0), _at(outline if top is None else top, z1),
                 _at(inner if inner_top is None else inner_top, z1),
                 _at(inner, z0)]
        faces = [[k * count + j, k * count + (j + 1) % count, (k + 1) % 4 * count + (j + 1) % count,
                  (k + 1) % 4 * count + j]
                 for k in range(4) for j in range(count)]
        self.solid(np.concatenate(rings), faces, slot)

    def box(self, x0: float, x1: float, y0: float, y1: float, z0: float, z1: float, slot: str, *,
            place: Matrix | None = None) -> None:
        """A box, moved by ``place``."""
        ring = np.array(((x0, y0), (x1, y0), (x1, y1), (x0, y1)))
        rings = [_at(ring, z0), _at(ring, z1)]
        if place is not None:
            turn = np.array(cast(Any, place))
            rings = [each @ turn[:3, :3].T + turn[:3, 3] for each in rings]
        self.loft(rings, slot)

    def beam(self, a: Sequence[float], b: Sequence[float], width: float, depth: float, slot: str) -> None:
        """A square bar from one place to another, ``width`` wide and ``depth`` high."""
        start, end = np.array(a, dtype=np.float64), np.array(b, dtype=np.float64)
        along = (end - start) / float(np.linalg.norm(end - start))
        side = np.cross(along, (0.0, 0.0, 1.0) if abs(along[2]) < 0.95 else (1.0, 0.0, 0.0))
        side /= float(np.linalg.norm(side))
        up = np.cross(side, along)
        ring = np.array([side * x * width / 2.0 + up * z * depth / 2.0 for x, z in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
        self.loft([start + ring, end + ring], slot)

    def turned(self, profile: Sequence[Point], sides: int, slot: str, *, at: Point = (0.0, 0.0),
               turn: float = 0.0) -> None:
        """A solid turned on an upright axis: a profile of (radius, height) from the bottom up; a radius of 0 is a tip."""
        points: list[Floats] = []
        faces: list[list[int]] = []
        rings: list[list[int]] = []
        count = 0
        for radius, z in profile:
            if radius <= 1e-9:
                points.append(np.array([[at[0], at[1], z]]))
                rings.append([count])
                count += 1
            else:
                points.append(_at(regular(sides, radius, turn) + np.array(at), z))
                rings.append(list(range(count, count + sides)))
                count += sides
        for one, other in pairwise(rings):
            for j in range(sides):
                j1 = (j + 1) % sides
                faces.append(list(dict.fromkeys((one[j % len(one)], one[j1 % len(one)], other[j1 % len(other)],
                                                 other[j % len(other)]))))
        faces += [ring for ring in (rings[0], rings[-1]) if len(ring) > 1]
        self.solid(np.concatenate(points), faces, slot)

    def adopt(self, obj: bpy.types.Object, place: Matrix, slot: str | None) -> None:
        """
        A mesh object's solids, moved; the object and its mesh are removed. In ``slot``, or for None in what their
        materials' names say.
        """
        mesh = cast(bpy.types.Mesh, obj.data)
        before = len(self.bm.faces)
        try:
            mesh.transform(place)
            names = [slot or slot_of("" if material is None else material.name)
                     for material in mesh.materials] or [slot or "stone"]
            self.bm.from_mesh(mesh)
        finally:
            bpy.data.objects.remove(obj)
            bpy.data.meshes.remove(mesh)
        self.bm.faces.ensure_lookup_table()
        for k in range(before, len(self.bm.faces)):
            face = self.bm.faces[k]
            face.material_index = SLOTS.index(names[min(face.material_index, len(names) - 1)])
            face.smooth = False

    # -- Openings ---------------------------------------------------------------------------------

    def opening(self, at: Sequence[float], toward: float, width: float, height: float, depth: float, *,
                arched: bool = True) -> None:
        """
        A door or a window to cut: ``width`` wide and ``height`` high with its sill's middle ``at``, ``depth`` through the
        wall to both sides, seen from ``toward`` (radians). With an arched head.
        """
        half = width / 2.0
        outline = [(-half, 0.0), (half, 0.0)]
        if arched:
            spring = max(height - half, 0.02)
            outline += [(half * math.cos(a), spring + half * math.sin(a)) for a in np.linspace(0.0, math.pi, 9)]
        else:
            outline += [(half, height), (-half, height)]
        ring = np.array(outline)
        out, along = np.array((math.cos(toward), math.sin(toward),
                               0.0)), np.array((-math.sin(toward), math.cos(toward), 0.0))
        middle = np.array(at, dtype=np.float64)
        rings = [middle + ring[:, :1] * along + ring[:, 1:] * np.array((0.0, 0.0, 1.0)) + side * depth * out
                 for side in (-1.0, 1.0)]
        self.loft(rings, "stone", self.holes)

    # -- The end ----------------------------------------------------------------------------------

    def free(self) -> None:
        self.bm.free()
        self.holes.free()

    def finish(self, name: str, materials: Sequence[bpy.types.Material | None],
               collection: bpy.types.Collection) -> bpy.types.Object:
        """All of it as a new object, its openings cut. Frees the bmeshes, whatever happens."""
        made: list[bpy.types.Mesh] = []
        try:
            mesh = bpy.data.meshes.new(name)
            made.append(mesh)
            self.bm.to_mesh(mesh)
            if len(self.holes.faces):
                tool = bpy.data.meshes.new(name)
                made.append(tool)
                self.holes.to_mesh(tool)
                mesh = cut(mesh, tool)
                made.append(mesh)
        except BaseException:
            for each in made:
                bpy.data.meshes.remove(each)
            raise
        finally:
            self.free()
        for each in made[:-1]:
            bpy.data.meshes.remove(each)
        mesh.name = name
        for material in materials:
            mesh.materials.append(material)
        obj = bpy.data.objects.new(name, mesh)
        collection.objects.link(obj)
        dressed(obj)
        return obj


def dressed(obj: bpy.types.Object) -> None:
    """Flat faces, UV maps in metres, and each face in the part its slot is called."""
    mesh = cast(bpy.types.Mesh, obj.data)
    count = len(mesh.polygons)
    mesh.polygons.foreach_set("use_smooth", np.zeros(count, dtype=np.bool_))
    if count:
        world_align(mesh, 1.0)
        _ = assign(obj, [SLOTS[k] if k < len(SLOTS) else "stone" for k in slots_of(mesh).tolist()])
    mesh.update()


def slot_of(material: str) -> str:
    """The slot a material belongs in, by what it is called."""
    name = material.lower()
    for slot, words in (("roof", ("roof", "tile", "thatch", "slate")), ("wood", ("wood", "plank", "timber", "door")),
                        ("glass", ("glass", "window")), ("light", ("light", "glow", "lamp")),
                        ("metal", ("metal", "iron", "copper")), ("trim", ("trim", "sign", "frame"))):
        if any(word in name for word in words):
            return slot
    return "stone"


def _at(outline: Floats, z: float) -> Floats:
    return np.column_stack((outline, np.full(len(outline), z)))


# -- Cutting --------------------------------------------------------------------------------------


def cut(mesh: bpy.types.Mesh, tool: bpy.types.Mesh, *, operation: str = 'DIFFERENCE') -> bpy.types.Mesh:
    """
    A new mesh: ``mesh`` without what is in ``tool`` (or with INTERSECT only that), both of closed solids. The faces cut keep
    their slots; those of the cut are in the tool's. Done in a scene of its own, so nothing of yours is evaluated for it.
    """
    scene = bpy.data.scenes.new("agent_cut")
    objects: list[bpy.types.Object] = []
    copy = cast(bpy.types.Mesh, mesh.copy())
    # The solver tells slots apart by the materials in them: with none, all would be the first.
    marks = [bpy.data.materials.new("agent_cut") for _ in range(1 + max(int(slots_of(each).max(initial=0))
                                                                        for each in (mesh, tool)))]
    try:
        for each in (copy, tool):
            obj = bpy.data.objects.new("agent_cut", each)
            objects.append(obj)
            scene.collection.objects.link(obj)
            bared(each)
            for mark in marks:
                each.materials.append(mark)
        modifier = cast(bpy.types.BooleanModifier, objects[0].modifiers.new("Cut", 'BOOLEAN'))
        modifier.solver = 'MANIFOLD'
        modifier.operation = cast(Any, operation)
        modifier.material_mode = 'INDEX'
        modifier.object = objects[1]
        with bpy.context.temp_override(scene=scene, view_layer=scene.view_layers[0]):
            graph = bpy.context.evaluated_depsgraph_get()
            made = bpy.data.meshes.new_from_object(objects[0].evaluated_get(graph))
        bared(made)
        return made
    finally:
        for obj in objects:
            bpy.data.objects.remove(obj)
        bpy.data.meshes.remove(copy)
        bpy.data.scenes.remove(scene)
        bared(tool)
        bpy.data.batch_remove(marks)


def slots_of(mesh: bpy.types.Mesh) -> npt.NDArray[np.int32]:
    """The number of each face's slot."""
    slot = np.zeros(len(mesh.polygons), dtype=np.int32)
    mesh.polygons.foreach_get("material_index", slot)
    return slot


def bared(mesh: bpy.types.Mesh) -> None:
    """Take a mesh's materials away and leave its faces their slots, which Blender would all make the first."""
    slot = slots_of(mesh)
    mesh.materials.clear()
    mesh.polygons.foreach_set("material_index", slot)


def solids_of(mesh: bpy.types.Mesh) -> Ints:
    """Which solid each vertex is of: 0 on, by its edges."""
    from .._links import components

    count = len(mesh.vertices)
    pairs = np.empty(2 * len(mesh.edges), dtype=np.int32)
    mesh.edges.foreach_get("vertices", pairs)
    _, label = np.unique(components(count, pairs.reshape(-1, 2)), return_inverse=True)
    return label.astype(np.int64)


def up_at(x: float, y: float, z: float, turn: float = 0.0) -> Matrix:
    """A matrix that turns about the vertical and then moves."""
    return Matrix.Translation((x, y, z)) @ Matrix.Rotation(turn, 4, 'Z')
