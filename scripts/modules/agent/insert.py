# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Insert mesh, as ZBrush's IMM brushes and curve inserts make it: a part mesh laid on a surface,
standing along the surface normal.

- ``place`` puts one copy of the part at the surface point closest to a location.
- ``along`` lays copies of the part along a path projected onto the surface, or one continuous
  chain of it bent along the path (zips, stitches, belts).

The part's origin is its attach point, its local +Z points out of the surface and its local +Y
is its length, laid along a path. The part is taken in its own axes, times its object scale; its
location, rotation and parents are ignored.

Each copy carries an insert id in the int face attribute ``agent_insert``. JOIN and UNION add the
copies to the target and give their faces a new face set (``.sculpt_face_set``), so sculpt mode
shows them as a polygroup; SEPARATE makes a new object parented to the target, as a subtool.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from contextlib import ExitStack
from typing import Any, cast, final

import _agent
import bmesh
import bpy
import numpy as np
from mathutils import Matrix
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

from ._outline import outline_off
from ._result import returns
from ._surface import Array, face_areas, frame, number, read_co, vector3, world_matrix
from .parts import carry, has_parts, labels

__all__ = ("MODES", "along", "place")

#: Where the part goes: into the target's mesh, into an object of its own parented to the
#: target, or into the target's mesh through an exact Boolean union (applied).
MODES = ("JOIN", "SEPARATE", "UNION")
_ID = "agent_insert"
_FACE_SET = ".sculpt_face_set"
_MAX_COPIES = 10_000
_MAX_SAMPLES = 200_000
#: Each copy's path samples: the path is projected onto the surface this many times per spacing.
_SAMPLES_PER_COPY = 16


def _mesh_object(what: str, obj: object) -> bpy.types.Object:
    if not isinstance(obj, bpy.types.Object) or obj.type != 'MESH':
        raise TypeError(f"{what} must be a mesh object, not {obj!r}")
    if obj.mode == 'EDIT':
        raise ValueError(f"{obj.name!r} is in edit mode: leave it first")
    return obj


def _choice(what: str, value: object, choices: tuple[str, ...]) -> str:
    if not isinstance(value, str) or value not in choices:
        raise ValueError(f"{what} must be one of {', '.join(choices)}, not {value!r}")
    return value


def _flag(what: str, value: object) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{what} must be true or false, not {value!r}")
    return value


def _check(target: bpy.types.Object, part: bpy.types.Object, mode: str, name: object) -> str | None:
    """Everything that would stop the insert halfway, checked before anything changes."""
    if part == target:
        raise ValueError(f"{part.name!r} cannot be inserted into itself")
    if name is not None and (not isinstance(name, str) or not name.strip() or len(name) > 63):
        raise ValueError(f"name must be a non-empty string of at most 63 characters, not {name!r}")
    if name is not None and mode != "SEPARATE":
        raise ValueError(f"name names the SEPARATE object; {mode} adds the part to {target.name!r}")
    # Their parts (agent.parts) are carried over: a table that disagrees with its ids stops it here.
    for obj in (part,) if mode == "SEPARATE" else (part, target):
        if obj.mode == 'OBJECT' and has_parts(obj):
            _ = labels(obj)
    if mode == "SEPARATE":
        return name
    if target.mode != 'OBJECT':
        raise ValueError(f"{target.name!r} is in {target.mode.lower()} mode: leave it first to {mode} into it")
    mesh = target.data
    assert isinstance(mesh, bpy.types.Mesh)
    if mode == "UNION":
        keys = mesh.shape_keys
        if keys is not None and len(keys.key_blocks):
            names = ", ".join(key.name for key in keys.key_blocks)
            raise ValueError(f"{target.name!r} has shape keys ({names}), which a Boolean cannot keep: use JOIN")
        if mesh.users > 1:
            raise ValueError(f"{target.name!r} shares its mesh with {mesh.users - 1} other user(s), "
                             "which a Boolean cannot be applied to: use JOIN")
    return None


def _int_faces(mesh: bpy.types.Mesh, name: str) -> Array | None:
    attribute = next((a for a in mesh.attributes if a.name == name), None)
    if not isinstance(attribute, bpy.types.IntAttribute) or attribute.domain != 'FACE':
        return None
    values = np.zeros(len(mesh.polygons), dtype=np.int32)
    attribute.data.foreach_get("value", values)
    return values.astype(np.float64)


def _next_id(target: bpy.types.Object) -> int:
    """One more than every insert id on the target and its children (its SEPARATE inserts)."""
    meshes = [target.data] + [child.data for child in target.children if child.type == 'MESH']
    best = 0
    for mesh in meshes:
        assert isinstance(mesh, bpy.types.Mesh)
        values = _int_faces(mesh, _ID)
        if values is not None and len(values):
            best = max(best, int(values.max()))
    return best + 1


def _closed(mesh: bpy.types.Mesh) -> bool:
    health = _agent.mesh_health(mesh, uv_map=None, self_intersections=False)
    return int(health["non_manifold_edges"]) == 0 and int(health["boundary_edges"]) == 0


def _polygons(mesh: bpy.types.Mesh) -> list[list[int]]:
    starts = np.zeros(len(mesh.polygons), dtype=np.int64)
    mesh.polygons.foreach_get("loop_start", starts)
    corner_verts = np.zeros(len(mesh.loops), dtype=np.int64)
    mesh.loops.foreach_get("vertex_index", corner_verts)
    order = np.argsort(starts)
    pieces = np.split(corner_verts, starts[order][1:])
    faces: list[list[int]] = [[] for _ in range(len(starts))]
    for face, piece in zip(order.tolist(), pieces, strict=True):
        faces[face] = piece.tolist()
    return faces


@final
class _Surface:
    """The evaluated target in world space (without an ``agent.toon`` outline shell): closest
    points and area-weighted normals."""

    def __init__(self, target: bpy.types.Object) -> None:
        self.name = target.name
        with ExitStack() as cleanup:
            _ = outline_off(target, cleanup)
            evaluated = target.evaluated_get(bpy.context.evaluated_depsgraph_get())
            mesh = evaluated.to_mesh()
            if mesh is None:
                raise ValueError(f"{target.name!r} has no mesh to insert onto")
            try:
                world = world_matrix(target)
                points = read_co(mesh.vertices, len(mesh.vertices)) @ world[:3, :3].T + world[:3, 3]
                self.area, centres = face_areas(mesh, points, world[:3, :3])
                faces = _polygons(mesh)
            finally:
                evaluated.to_mesh_clear()
        if not faces:
            raise ValueError(f"{target.name!r} has no faces to insert onto")
        self.tree = BVHTree.FromPolygons(points.tolist(), faces)
        self.centres = KDTree(len(centres))
        for index, centre in enumerate(centres.tolist()):
            self.centres.insert(centre, index)
        self.centres.balance()

    def closest(self, point: Array) -> tuple[Array, int]:
        location, _, face, _ = self.tree.find_nearest(point.tolist())
        if location is None or face is None:
            raise ValueError(f"found no surface on {self.name!r} near {point.tolist()}")
        return np.array(location, dtype=np.float64), face

    def normal(self, at: Array, radius: float, face: int) -> Array:
        """
        The area-weighted normal of the faces whose centres lie within ``radius`` of ``at``, or
        ``face``'s own when none does.
        """
        near = [index for _, index, _ in self.centres.find_range(at.tolist(), radius)] if radius > 0 else []
        n = self.area[near].sum(axis=0) if near else self.area[face]
        length = float(np.linalg.norm(n))
        if length < 1e-12:
            raise ValueError(f"the surface of {self.name!r} at {at.tolist()} has no clear normal; give normal")
        return n / length

    def distance(self, points: Array) -> Array:
        found = [self.tree.find_nearest(point)[3] for point in points.tolist()]
        return np.array([math.inf if d is None else d for d in found], dtype=np.float64)


@final
class _Part:
    """The part's evaluated mesh (without an ``agent.toon`` outline shell), a temporary copy, and its
    size in its own axes times its scale."""

    def __init__(self, part: bpy.types.Object) -> None:
        self.name = part.name
        self.source = cast(bpy.types.Mesh, part.data)  # its parts' table: copies keep only the ids
        with ExitStack() as cleanup:
            _ = outline_off(part, cleanup)
            self.mesh = bpy.data.meshes.new_from_object(part.evaluated_get(bpy.context.evaluated_depsgraph_get()))
        try:  # its parts are carried over after the join: an id its table does not name would stop it there
            _ = labels(part, mesh=self.mesh)
        except ValueError as error:
            self.free()
            raise ValueError(f"part: {part.name!r} with its modifiers has faces whose part ids its own table does not "
                             "name (a modifier such as a Boolean brings in another parted mesh's faces); apply the "
                             "modifier, or give those faces parts, first") from error
        self.scale = np.diag([*np.array(part.scale, dtype=np.float64), 1.0])
        co = read_co(self.mesh.vertices, len(self.mesh.vertices)) * self.scale.diagonal()[:3]
        if not len(self.mesh.polygons):
            self.free()
            raise ValueError(f"{part.name!r} has no faces to insert")
        self.co = co
        self.footprint = float(np.linalg.norm(co[:, :2], axis=1).max())
        self.ends = (float(co[:, 1].min()), float(co[:, 1].max()))
        self.length = self.ends[1] - self.ends[0]
        self.base = float(co[:, 2].min())
        self.base_points = co[co[:, 2] <= self.base + 1e-6 * max(1.0, float(np.abs(co).max()))]

    def free(self) -> None:
        bpy.data.meshes.remove(self.mesh)

    def build(self, matrices: list[Array], ids: list[int]) -> bpy.types.Mesh:
        """A mesh holding one copy of the part per matrix (applied after the part's scale)."""
        mirrored = [k for k, matrix in enumerate(matrices) if np.linalg.det((matrix @ self.scale)[:3, :3]) < 0]
        # The copies are placed and numbered all at once at the end: an operator for each copy
        # would pass over every copy before it, too.
        placed = np.concatenate([self.co @ matrix[:3, :3].T + matrix[:3, 3] for matrix in matrices])
        bm = bmesh.new()
        try:
            for _matrix in matrices:
                bm.from_mesh(self.mesh)  # appends; it copies the mesh's layers only the first time
            _ = bm.faces.layers.int.get(_ID) or bm.faces.layers.int.new(_ID)
            if mirrored:  # keep their faces facing out
                bm.faces.ensure_lookup_table()
                count = len(self.mesh.polygons)
                _ = bmesh.ops.reverse_faces(bm, faces=[bm.faces[k * count + face] for k in mirrored for face in range(count)])
            mesh = bpy.data.meshes.new(self.name)
            bm.to_mesh(mesh)
        finally:
            bm.free()
        mesh.vertices.foreach_set("co", np.ascontiguousarray(placed, dtype=np.float32).ravel())
        numbers = next(a for a in mesh.attributes if a.name == _ID)
        assert isinstance(numbers, bpy.types.IntAttribute)
        numbers.data.foreach_set("value", np.repeat(np.array(ids, dtype=np.int32), len(self.mesh.polygons)))
        mesh.update()
        for material in self.mesh.materials:
            mesh.materials.append(material)
        return mesh


def _placement(point: Array, t: Array, b: Array, n: Array, scale: float, offset: float) -> Array:
    matrix = np.eye(4)
    matrix[:3, 0], matrix[:3, 1], matrix[:3, 2] = t * scale, b * scale, n * scale
    matrix[:3, 3] = point + offset * n
    return matrix


def _mark(mesh: bpy.types.Mesh, ids: list[int]) -> int:
    """Give the faces holding ``ids`` a new face set; returns it."""
    values = _int_faces(mesh, _ID)
    assert values is not None
    mask = np.isin(values, ids)
    found = next((a for a in mesh.attributes if a.name == _FACE_SET), None)
    if found is not None and (not isinstance(found, bpy.types.IntAttribute) or found.domain != 'FACE'):
        mesh.attributes.remove(found)
        found = None
    if found is None:
        layer = mesh.attributes.new(_FACE_SET, 'INT', 'FACE')
        sets = np.ones(len(mesh.polygons), dtype=np.int32)
    else:
        layer = found
        sets = np.zeros(len(mesh.polygons), dtype=np.int32)
        layer.data.foreach_get("value", sets)
    assert isinstance(layer, bpy.types.IntAttribute)
    face_set = int(sets[~mask].max(initial=0)) + 1
    sets[mask] = face_set
    layer.data.foreach_set("value", sets)
    mesh.update()
    return face_set


def _join(target: bpy.types.Object, holder: bpy.types.Object) -> None:
    with bpy.context.temp_override(active_object=target, object=target, selected_objects=[target, holder],
                                   selected_editable_objects=[target, holder]):
        result = bpy.ops.object.join()
    if 'FINISHED' not in result:
        raise RuntimeError(f"joining the insert into {target.name!r} failed")


def _union(target: bpy.types.Object, holder: bpy.types.Object) -> None:
    mesh = target.data
    assert isinstance(mesh, bpy.types.Mesh)
    made = _int_faces(mesh, _ID) is None
    if made:
        _ = mesh.attributes.new(_ID, 'INT', 'FACE')  # zero on the target's own faces
    modifier = target.modifiers.new(name="AgentInsertUnion", type='BOOLEAN')
    assert isinstance(modifier, bpy.types.BooleanModifier)
    name = modifier.name
    try:
        modifier.operation = 'UNION'
        modifier.solver = 'EXACT'
        modifier.operand_type = 'OBJECT'
        modifier.object = holder
        modifier.material_mode = 'TRANSFER'
        with bpy.context.temp_override(object=target, active_object=target):
            if len(target.modifiers) > 1:  # applied first, so it sees the mesh as saved
                _ = bpy.ops.object.modifier_move_to_index(modifier=name, index=0)
            result = bpy.ops.object.modifier_apply(modifier=name)
        if 'FINISHED' not in result:
            raise RuntimeError(f"applying the union to {target.name!r} failed")
    except BaseException:
        if made and (found := next((a for a in mesh.attributes if a.name == _ID), None)) is not None:
            mesh.attributes.remove(found)
        raise
    finally:
        left = target.modifiers.get(name)
        if left is not None:
            target.modifiers.remove(left)


def _commit(target: bpy.types.Object, part: _Part, make: Callable[[Array], bpy.types.Mesh], ids: list[int],
            mode: str, name: str | None, basis: Array) -> dict[str, Any]:
    """
    Add the copies ``make`` builds to the target. ``make`` gets the matrix from world space to
    the space its mesh is wanted in (reversing faces where that matrix mirrors); ``basis`` is a
    SEPARATE object's world matrix.
    """
    collections = list(target.users_collection) or [bpy.context.scene.collection]
    if mode == "SEPARATE":
        mesh = make(np.linalg.inv(basis))
        obj = bpy.data.objects.new(name or part.name, mesh)
        collections[0].objects.link(obj)
        obj.parent = target
        obj.matrix_parent_inverse = Matrix(np.linalg.inv(world_matrix(target)).tolist())
        obj.matrix_basis = Matrix(basis.tolist())
        carry(part.source, obj)
        return {"ids": ids, "object": obj.name, "faces_added": len(mesh.polygons), "face_set": None,
                "manifold": _closed(mesh)}

    target_mesh = target.data
    assert isinstance(target_mesh, bpy.types.Mesh)
    before = len(target_mesh.polygons)
    # Built in the target's own space and placed where the target is: neither the join nor the
    # Boolean then moves it, and a mirrored target gets faces that wind out in its space.
    target_world = world_matrix(target)
    mesh = make(np.linalg.inv(target_world))
    holder = bpy.data.objects.new(f"{target.name}.insert", mesh)
    collections[0].objects.link(holder)
    holder.matrix_world = Matrix(target_world.tolist())
    holder_name = holder.name
    try:
        if mode == "JOIN":
            _join(target, holder)
        else:
            holder.hide_render = True
            _union(target, holder)
    finally:
        left = bpy.data.objects.get(holder_name)
        if left is not None:
            bpy.data.objects.remove(left)
        bpy.data.meshes.remove(mesh)
    face_set = _mark(target_mesh, ids)
    inserted = _int_faces(target_mesh, _ID)
    assert inserted is not None
    carry(part.source, target, np.isin(inserted, ids))
    return {"ids": ids, "object": target.name, "faces_added": len(target_mesh.polygons) - before,
            "face_set": face_set, "manifold": _closed(target_mesh)}


@returns("id", "object", "faces_added", "face_set", "manifold")
def place(target: bpy.types.Object, part: bpy.types.Object, location: object, *, normal: object = None,
          up: object = None, angle: float = 0.0, scale: float = 1.0, offset: float = 0.0, mode: str = "JOIN",
          name: str | None = None) -> dict[str, Any]:
    """
    Put one copy of ``part`` on ``target`` at the surface point closest to the world-space
    ``location``, its +Z along the surface normal there.

    The normal is the area-weighted normal of the evaluated surface under the part (the faces
    whose centres lie within its footprint), unless ``normal`` is given. The part's +Y is ``up``
    (default world +Z) laid flat on the surface, or world +X's turn where up lies along the
    normal, then turned ``angle`` degrees about it. ``scale`` multiplies the part's size and
    ``offset`` lifts it off the surface (negative sinks it), in world units.

    Returns ``{"id", "object", "faces_added", "face_set", "manifold"}``: the insert id, the
    object now holding the part (the target, or the SEPARATE object), the faces added, the new
    face set (None for SEPARATE) and whether that object's mesh is closed and manifold.
    """
    target = _mesh_object("target", target)
    part = _mesh_object("part", part)
    at = vector3("location", location)
    given = None if normal is None else vector3("normal", normal, nonzero=True)
    up_vector = None if up is None else vector3("up", up, nonzero=True)
    turn = number("angle", angle)
    size = number("scale", scale, positive=True)
    lift = number("offset", offset)
    mode = _choice("mode", mode, MODES)
    label = _check(target, part, mode, name)

    surface = _Surface(target)
    piece = _Part(part)
    try:
        point, face = surface.closest(at)
        n = given if given is not None else surface.normal(point, piece.footprint * size, face)
        t, b, n = frame(n, up_vector, turn)
        matrix = _placement(point, t, b, n, size, lift)
        ids = [_next_id(target)]
        result = _commit(target, piece, lambda space: piece.build([space @ matrix], ids), ids, mode, label, matrix)
    finally:
        piece.free()
    return {"id": ids[0], **{k: v for k, v in result.items() if k != "ids"}}


@final
class _Track:
    """A world-space path projected onto the surface, by arc length."""

    def __init__(self, surface: _Surface, path: Array, step: float) -> None:
        self.surface = surface
        lengths = np.linalg.norm(np.diff(path, axis=0), axis=1)
        total = float(lengths.sum())
        if total < 1e-9:
            raise ValueError("points must not all be the same point")
        h = step / _SAMPLES_PER_COPY
        if total / h > _MAX_SAMPLES:
            raise ValueError(f"the path is {total:.4g} long, too long for spacing {step:.4g}: "
                             f"at most {_MAX_SAMPLES // _SAMPLES_PER_COPY} copies' length")
        samples = [path[0]]
        for a, b, length in zip(path[:-1], path[1:], lengths.tolist(), strict=True):
            cuts = max(1, math.ceil(length / h))
            samples.extend(a + (b - a) * (k / cuts) for k in range(1, cuts + 1))
        points = np.array([surface.closest(p)[0] for p in samples])
        keep = np.concatenate(([True], np.linalg.norm(np.diff(points, axis=0), axis=1) > 1e-9))
        self.points = points[keep]
        self.s = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(self.points, axis=0), axis=1))))
        self.length = float(self.s[-1])
        if self.length < 1e-9:
            raise ValueError(f"the path projects onto a single point of {surface.name!r}")
        self.delta = min(step / 4, self.length / 2)

    def at(self, s: float) -> Array:
        s = min(max(s, 0.0), self.length)
        return np.array([np.interp(s, self.s, self.points[:, axis]) for axis in range(3)])

    def frame(self, s: float, radius: float) -> tuple[Array, Array, Array, Array]:
        """The surface point at arc length ``s``, and the frame there: +Y along the path, +Z out."""
        point, face = self.surface.closest(self.at(s))
        n = self.surface.normal(point, radius, face)
        tangent = self.at(s + self.delta) - self.at(s - self.delta)
        t, b, n = frame(n, tangent if float(np.linalg.norm(tangent)) > 1e-12 else None)
        return point, t, b, n


def _wall(faces: list[bmesh.types.BMFace], y: float, tolerance: float) -> list[bmesh.types.BMFace]:
    """The faces lying wholly in the plane at ``y`` along +Y: a copy's end wall."""
    return [face for face in faces if all(abs(vert.co.y - y) <= tolerance for vert in face.verts)]


def _same_points(a: list[bmesh.types.BMFace], b: list[bmesh.types.BMFace], tolerance: float) -> bool:
    """Whether two walls hold the same vertex positions, so welding closes the chain between them."""
    ours = list({vert for face in a for vert in face.verts})
    theirs = list({vert for face in b for vert in face.verts})
    if len(ours) != len(theirs):
        return False
    tree = KDTree(len(theirs))
    for index, vert in enumerate(theirs):
        tree.insert(vert.co, index)
    tree.balance()
    matched: set[int] = set()
    for vert in ours:
        _, index, distance = tree.find(vert.co)
        if index is None or distance is None or distance > tolerance:
            return False
        matched.add(index)
    return len(matched) == len(theirs)


def _chain(part: _Part, track: _Track, step: float, offset: float, ids: list[int],
           bm: bmesh.types.BMesh) -> tuple[Callable[[Array], bpy.types.Mesh], Array, Array]:
    """
    Build into ``bm`` the part repeated every ``step`` along its +Y, merged where copies meet end
    to end (the end walls between them removed when they match), bent along the track and fitted to the surface: each vertex goes to the surface point
    closest to its place beside the path, then up the surface normal there by its height plus
    ``offset``. Returns the mesh maker, the chain's base points in world space and its frame at
    the start.
    """
    copies = max(1, round(track.length / step))
    tolerance = 1e-5 * max(step, part.footprint)
    spans: list[tuple[int, int]] = []
    kept = read_co(part.mesh.vertices, len(part.mesh.vertices))
    try:
        for k in range(copies):  # each moved before it is added: an operator would pass over all of ``bm``
            first_face = len(bm.faces)
            part.mesh.vertices.foreach_set("co", np.ascontiguousarray(part.co + (0.0, k * step, 0.0), dtype=np.float32).ravel())
            part.mesh.update()
            bm.from_mesh(part.mesh)
            spans.append((first_face, len(bm.faces)))
    finally:
        part.mesh.vertices.foreach_set("co", np.ascontiguousarray(kept, dtype=np.float32).ravel())
        part.mesh.update()
    bm.faces.ensure_lookup_table()
    if abs(step - part.length) <= tolerance:  # the copies meet end to end: open the walls between them
        walls: list[bmesh.types.BMVert | bmesh.types.BMEdge | bmesh.types.BMFace] = []
        for k in range(copies - 1):
            end = _wall(bm.faces[spans[k][0]:spans[k][1]], part.ends[1] + k * step, tolerance)
            start = _wall(bm.faces[spans[k + 1][0]:spans[k + 1][1]], part.ends[0] + (k + 1) * step, tolerance)
            if end and start and _same_points(end, start, tolerance):
                walls.extend(end + start)
        if walls:
            _ = bmesh.ops.delete(bm, geom=walls, context='FACES_ONLY')
    _ = bmesh.ops.remove_doubles(bm, verts=bm.verts[:], dist=tolerance)
    if np.linalg.det(part.scale[:3, :3]) < 0:  # a mirrored part: keep its faces facing out
        _ = bmesh.ops.reverse_faces(bm, faces=bm.faces[:])
    layer = bm.faces.layers.int.get(_ID) or bm.faces.layers.int.new(_ID)
    for face in bm.faces:
        face[layer] = ids[0]
    local = np.array([v.co[:] for v in bm.verts], dtype=np.float64)

    start = float(local[:, 1].min())
    stretch = track.length / max(float(local[:, 1].max()) - start, 1e-12)
    frames: dict[float, tuple[Array, Array, Array, Array]] = {}
    world = np.zeros_like(local)
    for i, (x, y, z) in enumerate(local.tolist()):
        s = (y - start) * stretch
        if s not in frames:
            frames[s] = track.frame(s, part.footprint)
        point, t, _, _ = frames[s]
        ground, face = track.surface.closest(point + x * t)
        world[i] = ground + (z + offset) * track.surface.normal(ground, part.footprint, face)
    base = world[local[:, 2] <= part.base + 1e-6 * max(1.0, float(np.abs(local).max()))]
    point, t, b, n = track.frame(0.0, part.footprint)
    basis = _placement(point, t, b, n, 1.0, offset)

    def make(space: Array) -> bpy.types.Mesh:
        placed = world @ space[:3, :3].T + space[:3, 3]
        for vert, co in zip(bm.verts, placed.tolist(), strict=True):
            vert.co = co
        if np.linalg.det(space[:3, :3]) < 0:  # into a mirrored space: keep the faces facing out
            _ = bmesh.ops.reverse_faces(bm, faces=bm.faces[:])
        mesh = bpy.data.meshes.new(part.name)
        bm.to_mesh(mesh)
        for material in part.mesh.materials:
            mesh.materials.append(material)
        return mesh

    return make, base, basis


@returns("ids", "copies", "faces_added", "max_surface_gap")
def along(target: bpy.types.Object, part: bpy.types.Object, points: object, *, spacing: float | None = None,
          mode: str = "JOIN", deform: bool = False, offset: float = 0.0, name: str | None = None) -> dict[str, Any]:
    """
    Lay ``part`` along a world-space path of ``points`` projected onto ``target``'s surface,
    its +Y along the path and its +Z along the surface normal.

    Copies sit every ``spacing`` along the projected path from its start (default: the part's
    length along its +Y), each with its own insert id. With ``deform``, the part is instead
    repeated into one continuous chain (one id), bent along the path and fitted to the surface
    over the path's whole length, as ZBrush's curve inserts lay zips, stitches and belts.
    The chain bends at the part's own vertices: give a part with cuts along its length to bend
    it smoothly. ``offset`` lifts the part off the surface (negative sinks it), in world units.

    Returns ``{"ids", "copies", "faces_added", "max_surface_gap"}``: the insert ids, the copies
    laid, the faces added, and the largest distance from the part's base (its lowest vertices)
    to the surface as it was.
    """
    target = _mesh_object("target", target)
    part = _mesh_object("part", part)
    try:
        path = np.asarray(points, dtype=np.float64)
    except (TypeError, ValueError):
        path = np.zeros(0)
    if path.ndim != 2 or path.shape[1:] != (3,) or len(path) < 2 or not np.all(np.isfinite(path)):
        raise ValueError(f"points must be two or more points of three finite numbers, not {points!r}")
    mode = _choice("mode", mode, MODES)
    chain = _flag("deform", deform)
    lift = number("offset", offset)
    step = None if spacing is None else number("spacing", spacing, positive=True)
    label = _check(target, part, mode, name)

    surface = _Surface(target)
    piece = _Part(part)
    bm = bmesh.new()
    try:
        if step is None:
            if piece.length <= 1e-9:
                raise ValueError(f"{part.name!r} has no length along its +Y: give spacing")
            step = piece.length
        track = _Track(surface, path, step)
        if track.length / step > _MAX_COPIES:
            raise ValueError(f"the path holds {track.length / step:.0f} copies at spacing {step:.4g}, "
                             f"more than {_MAX_COPIES}")
        first = _next_id(target)
        if chain:
            ids = [first]
            make, base, basis = _chain(piece, track, step, lift, ids, bm)
            copies = 1
        else:
            copies = math.floor(track.length / step + 1e-9) + 1
            ids = list(range(first, first + copies))
            matrices = []
            for k in range(copies):
                point, t, b, n = track.frame(k * step, piece.footprint)
                matrices.append(_placement(point, t, b, n, 1.0, lift))
            base = np.concatenate([piece.base_points @ m[:3, :3].T + m[:3, 3] for m in matrices])
            basis = matrices[0]

            def copies_in(space: Array) -> bpy.types.Mesh:
                return piece.build([space @ m for m in matrices], ids)

            make = copies_in

        gap = float(surface.distance(base).max())
        result = _commit(target, piece, make, ids, mode, label, basis)
    finally:
        bm.free()
        piece.free()
    return {"ids": ids, "copies": copies, "faces_added": result["faces_added"], "max_surface_gap": gap}
