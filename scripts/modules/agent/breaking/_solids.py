# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
What there is to break: each object's surface as the scene shows it, in the closed solids it is made of (a wall, a
window frame, a chair's leg), each with what it is made of.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import Any, cast

import bmesh
import bpy
import numpy as np
import numpy.typing as npt
from mathutils import Matrix, Vector

from .._breakage import KINDS, MADE_OF, kind_of_words
from .._materials import read_record
from .._numbers import finite
from ._flat import Flat, Layer

__all__ = ("NORMAL", "Solid", "Source", "kind_of", "solids_of", "source_of", "volume_of")

Floats = npt.NDArray[np.float64]
Ints = npt.NDArray[np.int64]
#: The attribute a mesh's normals are in, for its pieces to be shaded as it was.
NORMAL = "agent_normal"
_SURFACES = frozenset({"MESH", "CURVE", "SURFACE", "META", "FONT"})
#: What the materials of ``agent.materials`` are, by their kind there.
_MADE = {"METAL": "METAL", "PAINTED_METAL": "METAL", "WOOD": "WOOD", "PLANKS": "WOOD", "STONE": "STONE", "MARBLE": "STONE",
         "BRICKS": "BRICKS", "COBBLES": "STONE", "TILES": "CERAMIC", "CONCRETE": "CONCRETE", "PLASTER": "CONCRETE",
         "FABRIC": "SOFT", "LEATHER": "SOFT", "PLASTIC": "SOFT", "GLASS": "GLASS", "ICE": "ICE", "EARTH": "STONE",
         "SAND": "STONE", "LAVA": "STONE"}


@dataclass
class Source:
    """
    One object's surface.

    :ivar flat: In the world's directions and metres, from a place all that breaks together shares.
    :ivar local: From there to the object's own space.
    """

    obj: bpy.types.Object
    flat: Flat
    local: Matrix


@dataclass
class Solid:
    """
    One closed part of an object.

    :ivar flat: It alone.
    :ivar kind: What it is made of (``_breakage.KINDS``).
    :ivar axes: Its own directions, one per row: the longest first, the thinnest last.
    :ivar low, high: Its box along them.
    :ivar volume: In cubic metres.
    :ivar closed: It has an inside: it can be cut.
    """

    source: Source
    flat: Flat
    kind: str
    axes: Floats
    low: Floats
    high: Floats
    volume: float
    closed: bool

    @property
    def corners(self) -> tuple[Floats, Floats]:
        """The lowest and the highest corner of a box round it that is not turned."""
        return self.flat.points.min(axis=0), self.flat.points.max(axis=0)

    @property
    def sides(self) -> Floats:
        """How long, wide and thick it is."""
        return self.high - self.low


def _shape(obj: bpy.types.Object, depsgraph: bpy.types.Depsgraph) -> bpy.types.Mesh | None:
    """A mesh of what an object shows, instances and all, in its own space."""
    found: list[tuple[bpy.types.Object, Matrix]] = []
    if obj.type in _SURFACES and obj.instance_type in {'NONE', 'COLLECTION'}:
        found.append((obj.evaluated_get(depsgraph), Matrix.Identity(4)))
    if obj.instance_type != 'NONE' or any(m.type == 'NODES' for m in obj.modifiers):
        back = obj.matrix_world.inverted_safe()
        for instance in depsgraph.object_instances:
            if instance.is_instance and instance.parent is not None and instance.parent.original == obj \
                    and instance.object is not None and instance.object.type in _SURFACES:
                found.append((instance.object, back @ instance.matrix_world))
    made: bpy.types.Mesh | None = None
    whole = bmesh.new()
    materials: list[bpy.types.Material | None] = []
    try:
        for evaluated, matrix in found:
            mesh = bpy.data.meshes.new_from_object(evaluated, preserve_all_data_layers=False, depsgraph=depsgraph)
            if len(found) == 1:
                made = mesh
                return mesh if len(mesh.polygons) else None
            first = len(whole.faces)
            mesh.transform(matrix)
            slots = [slot.material for slot in evaluated.material_slots] or [None]
            whole.from_mesh(mesh)
            bpy.data.meshes.remove(mesh)
            whole.faces.ensure_lookup_table()
            for face in whole.faces[first:]:
                face.material_index = min(face.material_index, len(slots) - 1) + len(materials)
            materials.extend(slots)
        if not whole.faces:
            return None
        made = bpy.data.meshes.new(obj.name)
        whole.to_mesh(made)
        for material in materials:
            made.materials.append(material)
        return made
    finally:
        whole.free()
        if made is not None and not len(made.polygons):
            bpy.data.meshes.remove(made)


def source_of(obj: bpy.types.Object, depsgraph: bpy.types.Depsgraph, origin: Vector) -> Source | None:
    """An object's surface to cut up, as seen from ``origin``; None when it has none."""
    mesh = _shape(obj, depsgraph)
    if mesh is None:
        return None
    try:
        for index, slot in enumerate(obj.material_slots):  # materials may hang on the object, not on its mesh
            if index < len(mesh.materials):
                mesh.materials[index] = slot.material
        flat = Flat.of(mesh)
        normals = np.empty(len(mesh.loops) * 3, dtype=np.float32)
        mesh.corner_normals.foreach_get("vector", normals)
    finally:
        bpy.data.meshes.remove(mesh)
    here = Matrix.Translation((-origin)[:]) @ obj.matrix_world
    if abs(here.determinant()) < 1e-15:
        raise ValueError(f"{obj.name!r} is scaled to nothing")
    matrix = np.array(cast(Any, here), dtype=np.float64)
    flat.points = flat.points @ matrix[:3, :3].T + matrix[:3, 3]
    if not flat.flat.all():
        turned = normals.reshape(-1, 3) @ np.linalg.inv(matrix[:3, :3])
        turned /= np.maximum(np.linalg.norm(turned, axis=1), 1e-30)[:, None]
        flat.layers[NORMAL] = Layer("FLOAT_VECTOR", "CORNER", turned.astype(np.float32))
    return Source(obj, flat.turned() if here.determinant() < 0.0 else flat, here.inverted())


def kind_of(material: bpy.types.Material | None) -> str | None:
    """What a material is, by how it was made, how it looks and what it is called; None when nothing tells."""
    if material is None:
        return None
    said = material.get(MADE_OF)
    if isinstance(said, str) and (said in KINDS or not said):
        return said or None
    record = read_record(material)
    if record is not None and record.get("kind") in _MADE:
        return _MADE[record["kind"]]
    named = kind_of_words(re.findall(r"[a-z]+", re.sub(r"([a-z])([A-Z])", r"\1 \2", material.name).lower()))
    if named is not None:
        return named
    tree = material.node_tree
    for node in tree.nodes if tree is not None else ():
        if node.bl_idname in {"ShaderNodeBsdfGlass", "ShaderNodeBsdfRefraction"}:
            return "GLASS"
        if node.bl_idname == "ShaderNodeBsdfPrincipled":
            for socket, kind in (("Transmission Weight", "GLASS"), ("Metallic", "METAL")):
                given = cast(Any, node.inputs[socket])
                if not given.is_linked and given.default_value > 0.5:
                    return kind
    return None


def volume_of(points: Floats, triangles: Ints) -> tuple[float, Floats]:
    """What a closed surface holds, and the middle of that."""
    about = points.mean(axis=0)
    a, b, c = (points[triangles[:, k]] - about for k in range(3))
    parts = np.einsum("ij,ij->i", a, np.cross(b, c)) / 6.0
    volume = float(parts.sum())
    if abs(volume) < 1e-18:
        return 0.0, about
    return volume, about + (parts[:, None] * (a + b + c) / 4.0).sum(axis=0) / volume


def _axes(points: Floats, triangles: Ints) -> tuple[Floats, Floats, Floats]:
    """The directions a solid lies in: those most of its surface faces, the longest first."""
    a, b, c = (points[triangles[:, k]] for k in range(3))
    cross = np.cross(b - a, c - a)
    area = np.linalg.norm(cross, axis=1)
    facing = cross[area > 0.0] / area[area > 0.0][:, None]
    area = area[area > 0.0]
    if not len(area):
        return np.eye(3), points.min(axis=0), points.max(axis=0)

    def most(able: npt.NDArray[np.bool_]) -> Floats:
        """The direction most of the surface faces, forward or back."""
        ways, weight = facing[able], area[able]
        key = np.round(ways * np.where(ways[np.arange(len(ways)), np.abs(ways).argmax(axis=1)] < 0, -1.0, 1.0)[:, None] * 24.0)
        _, group = np.unique(key, axis=0, return_inverse=True)
        best = int(np.bincount(group.ravel(), weight).argmax())
        first = ways[group.ravel() == best]
        signs = np.where(first @ first[0] < 0.0, -1.0, 1.0)
        found = (first * (signs * weight[group.ravel() == best])[:, None]).sum(axis=0)
        return found / np.linalg.norm(found)

    one = most(np.ones(len(area), dtype=np.bool_))
    across = np.abs(facing @ one) < 0.35
    if across.any():
        two = most(across)
    else:
        two = np.cross(one, (1.0, 0.0, 0.0) if abs(one[0]) < 0.7 else (0.0, 1.0, 0.0))
    two = two - one * float(two @ one)
    two /= np.linalg.norm(two)
    axes = np.stack([one, two, np.cross(one, two)])
    along = points @ axes.T
    order = np.argsort(-(np.ptp(along, axis=0)))
    axes = axes[order]
    if np.linalg.det(axes) < 0.0:
        axes[1] = -axes[1]
    along = points @ axes.T
    return axes, along.min(axis=0), along.max(axis=0)


def _changed(flat: Flat, change: Callable[[bmesh.types.BMesh], object]) -> Flat:
    """A mesh after a change made to it by ``bmesh``."""
    mesh, work = flat.to_mesh("Broken"), bmesh.new()
    try:
        work.from_mesh(mesh)
        _ = change(work)
        work.to_mesh(mesh)
        return Flat.of(mesh)
    finally:
        work.free()
        bpy.data.meshes.remove(mesh)


def _thickened(flat: Flat, thickness: float) -> Flat:
    """A surface without an inside with one."""
    def thicken(work: bmesh.types.BMesh) -> None:
        _ = bmesh.ops.recalc_face_normals(work, faces=work.faces[:])
        _ = bmesh.ops.solidify(work, geom=[*work.faces], thickness=thickness)
        _ = bmesh.ops.recalc_face_normals(work, faces=work.faces[:])

    out = _changed(flat, thicken)
    _ = out.layers.pop(NORMAL, None)  # those of the side that is new are not known
    return out


def _filled(flat: Flat) -> Flat | None:
    """A surface with small holes, such as a statue without an underside, closed; None when they are not small."""
    before = float(flat.normals()[1].sum())
    whole = _changed(flat, lambda work: bmesh.ops.holes_fill(work, edges=[e for e in work.edges if e.is_boundary],
                                                             sides=0))
    added = float(whole.normals()[1].sum()) - before
    return whole if whole.closed() and added < 0.2 * before else None


def solids_of(source: Source, kind: str | None) -> list[Solid]:
    """The solids an object is made of. ``kind``: what all of it is made of; None: what its materials say."""
    flat = source.flat
    size = float(np.linalg.norm(np.ptp(flat.points, axis=0)))
    if flat.borders().any():  # many files keep a corner once for each side of a seam
        flat = _changed(flat, lambda work: bmesh.ops.remove_doubles(work, verts=work.verts[:], dist=1e-6 * size))
    kinds = [kind_of(material) for material in flat.materials] or [None]
    found = (_solid(source, part, kind, kinds, size) for part in flat.split(flat.parts()))
    return [solid for solid in found if solid is not None]


def _made_of(flat: Flat, kinds: Sequence[str | None]) -> str:
    """What most of a surface is made of."""
    _facing, areas, _middle = flat.normals()
    shares: dict[str, float] = {}
    for slot, area in enumerate(np.bincount(flat.slots, areas)):
        named = kinds[min(slot, len(kinds) - 1)] or "STONE"
        shares[named] = shares.get(named, 0.0) + float(area)
    return max(shares, key=lambda name: shares[name])


def _solid(source: Source, flat: Flat, kind: str | None, kinds: Sequence[str | None], size: float) -> Solid | None:
    kind = kind or _made_of(flat, kinds)
    axes, low, high = _axes(flat.points, flat.triangles())
    if flat.borders().any():
        whole = _filled(flat) if KINDS[kind].solid else None
        if whole is None:  # a pane, a pot of one surface: as thick as such a thing usually is
            middle = float(np.sort(high - low)[1])
            thick = float(np.clip(0.03 * middle, 0.002, 0.01 if kind == "GLASS" else 0.12))
            whole = _thickened(flat, min(thick, 0.2 * middle) if middle > 0.0 else thick)
        flat = whole
        axes, low, high = _axes(flat.points, flat.triangles())
    volume, _middle = volume_of(flat.points, flat.triangles())
    if volume < 0.0:  # inside out
        flat, volume = flat.turned(), -volume
        if NORMAL in flat.layers:
            flat.layers[NORMAL] = replace(flat.layers[NORMAL], values=-flat.layers[NORMAL].values)
    closed = volume > 1e-12 * size**3 and flat.closed()
    if not closed:
        volume = max(volume, 0.05 * float(np.prod(np.maximum(high - low, 1e-4 * size))))
    return Solid(source, flat, kind, axes, low, high, volume, closed) if finite(volume) and volume > 0.0 else None
