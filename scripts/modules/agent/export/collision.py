# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Engine helper objects for a mesh: simple collision (convex hulls by a voxel decomposition, a box,
sphere or capsule) and sockets, named as Unreal's FBX importer expects them (``UCX_`` /
``UBX_`` / ``USP_`` / ``UCP_<mesh>_NN``, ``SOCKET_<name>``).
"""

from __future__ import annotations

import heapq
import math
import re
from collections.abc import Sequence
from contextlib import ExitStack
from dataclasses import dataclass, field

import _agent
import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector

from .._numbers import finite
from .._outline import outline_off
from ._records import owned

__all__ = (
    "COLLISION_KINDS",
    "add_socket",
    "make_collision",
)

#: Kind to Unreal's collision prefix.
COLLISION_KINDS: dict[str, str] = {"CONVEX": "UCX", "BOX": "UBX", "SPHERE": "USP", "CAPSULE": "UCP"}
#: A part whose hull exceeds its voxels by less than this share of the whole volume is not split.
_CONCAVITY = 0.02
#: Coarse voxels along a part's longest side when searching for where to split it.
_COARSE = 24
_SOCKET_NAME = re.compile(r"^[A-Za-z0-9_]{1,50}$")


def _mesh_object(obj: object) -> bpy.types.Object:
    if not isinstance(obj, bpy.types.Object) or not isinstance(obj.data, bpy.types.Mesh):
        raise TypeError(f"obj must be a mesh object, not {getattr(obj, 'name', type(obj).__name__)!r}")
    if obj.mode == 'EDIT':
        raise ValueError(f"{obj.name!r} is in Edit mode, whose changes live in a separate copy; switch to Object mode")
    return obj


def _evaluated(obj: bpy.types.Object) -> bpy.types.Mesh:
    """The object's mesh with its modifiers but ``agent.toon``'s outline (not its surface), in
    object space, as a new data-block (the caller removes it)."""
    with ExitStack() as cleanup:
        _ = outline_off(obj, cleanup)
        depsgraph = bpy.context.evaluated_depsgraph_get()
        return bpy.data.meshes.new_from_object(obj.evaluated_get(depsgraph), depsgraph=depsgraph)


def _positions(mesh: bpy.types.Mesh) -> np.ndarray:
    co = np.zeros(len(mesh.vertices) * 3, dtype=np.float64)
    mesh.vertices.foreach_get("co", co)
    return co.reshape(-1, 3)


# --------------------------------------------------------------------------------------------
# Hulls


def _flat(points: np.ndarray) -> bool:
    """Whether ``points`` span less than a volume (fewer than four, or all on a plane or line)."""
    if len(points) < 4:
        return True
    centred = points - points.mean(axis=0)
    singular = np.linalg.svd(centred, compute_uv=False)
    return bool(singular[2] <= 1e-7 * max(float(singular[0]), 1e-30))


def _hull(points: np.ndarray) -> bmesh.types.BMesh | None:
    """The convex hull of ``points`` as a BMesh (faces facing out), or None for flat input."""
    if _flat(points):
        return None
    bm = bmesh.new()
    for p in points.tolist():
        bm.verts.new(p)
    result = bmesh.ops.convex_hull(bm, input=list(bm.verts), use_existing_faces=False)
    loose: list[bmesh.types.BMVert | bmesh.types.BMEdge | bmesh.types.BMFace] = list(
        {g: None for g in (*result["geom_interior"], *result["geom_unused"]) if isinstance(g, bmesh.types.BMVert)})
    if loose:
        bmesh.ops.delete(bm, geom=loose, context='VERTS')
    if not bm.faces:
        bm.free()
        return None
    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    return bm


def _volume(points: np.ndarray) -> float:
    bm = _hull(points)
    if bm is None:
        return 0.0
    try:
        return float(bm.calc_volume(signed=False))
    finally:
        bm.free()


def _corners(mask: np.ndarray, offset: tuple[int, int, int]) -> np.ndarray:
    """
    The corners of ``mask``'s voxels (z, y, x; at ``offset``) that can be on its convex hull: the
    outer faces of the first and last voxel of each row along x. In voxel units, (x, y, z).
    """
    rows = mask.any(axis=2)
    zs, ys = np.nonzero(rows)
    if len(zs) == 0:
        return np.zeros((0, 3))
    width = mask.shape[2]
    first = mask[zs, ys].argmax(axis=1)
    last = width - 1 - mask[zs, ys][:, ::-1].argmax(axis=1)
    out = []
    for x in (first, last + 1):
        for dy in (0, 1):
            for dz in (0, 1):
                out.append(np.column_stack([x + offset[2], ys + dy + offset[1], zs + dz + offset[0]]))
    return np.unique(np.concatenate(out).astype(np.float64), axis=0)


def _coarse(mask: np.ndarray, factor: int) -> np.ndarray:
    """``mask`` in blocks of ``factor``³ voxels: a block is solid if any voxel in it is."""
    if factor == 1:
        return mask
    shape = [math.ceil(n / factor) * factor for n in mask.shape]
    padded = np.zeros(shape, dtype=bool)
    padded[:mask.shape[0], :mask.shape[1], :mask.shape[2]] = mask
    z, y, x = (n // factor for n in shape)
    return padded.reshape(z, factor, y, factor, x, factor).any(axis=(1, 3, 5))


def _hollow(mask: np.ndarray) -> float:
    """How much of ``mask``'s convex hull it does not fill, in voxels."""
    count = int(mask.sum())
    return max(_volume(_corners(mask, (0, 0, 0))) - count, 0.0) if count else 0.0


@dataclass
class _Part:
    """Solid voxels inside a box of the grid, and the cuts that made the box."""

    lo: tuple[int, int, int]  # numpy axes: z, y, x
    hi: tuple[int, int, int]
    cuts: list[tuple[int, int, bool]] = field(default_factory=list)  # (numpy axis, index, keep above)

    def mask(self, solid: np.ndarray) -> np.ndarray:
        return solid[self.lo[0]:self.hi[0], self.lo[1]:self.hi[1], self.lo[2]:self.hi[2]]


def _tight(part: _Part, solid: np.ndarray) -> _Part | None:
    """``part``'s box shrunk to its solid voxels (None if it has none)."""
    mask = part.mask(solid)
    if not mask.any():
        return None
    lo, hi = list(part.lo), list(part.hi)
    for axis in range(3):
        others = tuple(a for a in range(3) if a != axis)
        filled = np.flatnonzero(mask.any(axis=others))
        lo[axis], hi[axis] = part.lo[axis] + int(filled[0]), part.lo[axis] + int(filled[-1]) + 1
    return _Part((lo[0], lo[1], lo[2]), (hi[0], hi[1], hi[2]), list(part.cuts))


def _split(part: _Part, solid: np.ndarray) -> tuple[int, int] | None:
    """Where to split ``part`` (numpy axis, grid index): the axis plane leaving the least hull unfilled."""
    mask = part.mask(solid)
    factor = max(1, math.ceil(max(mask.shape) / _COARSE))
    coarse = _coarse(mask, factor)
    best: tuple[float, int, int] | None = None
    for axis in range(3):
        for k in range(1, coarse.shape[axis]):
            below, above = np.split(coarse, [k], axis=axis)
            if not below.any() or not above.any():
                continue
            cost = _hollow(below) + _hollow(above)
            if best is None or cost < best[0] - 1e-9:
                best = (cost, axis, k * factor)
    if best is None:
        return None
    _, axis, near = best
    # Refined at full resolution about the coarse choice.
    finest: tuple[float, int] | None = None
    for k in range(max(1, near - factor + 1), min(mask.shape[axis], near + factor)):
        below, above = np.split(mask, [k], axis=axis)
        if not below.any() or not above.any():
            continue
        cost = _hollow(below) + _hollow(above)
        if finest is None or cost < finest[0] - 1e-9:
            finest = (cost, k)
    if finest is None:
        return None
    return axis, part.lo[axis] + finest[1]


def _decompose(solid: np.ndarray, max_hulls: int) -> list[_Part]:
    """
    A simplified V-HACD: split the solid voxels on the axis plane that most reduces their
    hulls' excess over them, the most concave part first, until ``max_hulls`` parts or every part's
    excess is under 2% of the whole volume.
    """
    total = float(solid.sum())
    start = _tight(_Part((0, 0, 0), (solid.shape[0], solid.shape[1], solid.shape[2])), solid)
    assert start is not None
    done: list[_Part] = []
    heap: list[tuple[float, int, _Part]] = [(-_hollow(start.mask(solid)) / total, 0, start)]
    counter = 1
    while heap and len(heap) + len(done) < max_hulls:
        concavity, _, part = heapq.heappop(heap)
        if -concavity < _CONCAVITY:
            done.append(part)
            break
        where = _split(part, solid)
        if where is None:
            done.append(part)
            continue
        axis, index = where
        for keep_above in (False, True):
            lo, hi = list(part.lo), list(part.hi)
            if keep_above:
                lo[axis] = index
            else:
                hi[axis] = index
            piece = _tight(_Part((lo[0], lo[1], lo[2]), (hi[0], hi[1], hi[2]), [*part.cuts, (axis, index, keep_above)]),
                           solid)
            if piece is not None:
                heapq.heappush(heap, (-_hollow(piece.mask(solid)) / total, counter, piece))
                counter += 1
    return done + [part for _, _, part in heap]


def _clipped_points(mesh: bpy.types.Mesh, part: _Part, origin: Vector, cell: float, solid: np.ndarray
                    ) -> np.ndarray:
    """
    The points whose hull is the mesh's solid inside ``part``'s box: the mesh cut by the box's cut
    planes, and the box's corners that lie inside the solid.
    """
    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        for axis, index, keep_above in part.cuts:
            xyz = 2 - axis  # numpy axis (z, y, x) to x, y, z
            normal = Vector((0.0, 0.0, 0.0))
            normal[xyz] = 1.0
            point = origin.copy()
            point[xyz] += index * cell
            geom = [*bm.verts, *bm.edges, *bm.faces]
            _ = bmesh.ops.bisect_plane(bm, geom=geom, dist=1e-7 * cell, plane_co=(point.x, point.y, point.z),
                                       plane_no=(normal.x, normal.y, normal.z),
                                       clear_inner=keep_above, clear_outer=not keep_above)
        points = [(v.co.x, v.co.y, v.co.z) for v in bm.verts]
    finally:
        bm.free()
    # The box's corners inside the solid (all eight voxels about the grid point solid).
    for z in (part.lo[0], part.hi[0]):
        for y in (part.lo[1], part.hi[1]):
            for x in (part.lo[2], part.hi[2]):
                block = solid[max(z - 1, 0):z + 1, max(y - 1, 0):y + 1, max(x - 1, 0):x + 1]
                if block.size == 8 and bool(block.all()):
                    points.append((origin.x + x * cell, origin.y + y * cell, origin.z + z * cell))
    return np.array(points, dtype=np.float64).reshape(-1, 3)


def _directions(count: int) -> np.ndarray:
    """The 26 box directions (corners first, then faces, then edges), then ``count`` spread over the sphere."""
    corners = [(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]
    faces = [tuple(float(s) if i == a else 0.0 for i in range(3)) for a in range(3) for s in (-1, 1)]
    edges = [tuple(float(v) for v in d) for d in
             ((1, 1, 0), (1, -1, 0), (-1, 1, 0), (-1, -1, 0), (1, 0, 1), (1, 0, -1), (-1, 0, 1), (-1, 0, -1),
              (0, 1, 1), (0, 1, -1), (0, -1, 1), (0, -1, -1))]
    base = np.array([*corners, *faces, *edges], dtype=np.float64)
    k = np.arange(count) + 0.5
    polar = np.arccos(1.0 - 2.0 * k / max(count, 1))
    turn = np.pi * (1.0 + 5.0**0.5) * k
    sphere = np.column_stack([np.cos(turn) * np.sin(polar), np.sin(turn) * np.sin(polar), np.cos(polar)])
    out = np.concatenate([base, sphere])
    return out / np.linalg.norm(out, axis=1, keepdims=True)


def _fewer(points: np.ndarray, limit: int) -> np.ndarray:
    """At most ``limit`` of ``points``: the furthest along as many directions as that allows."""
    directions = _directions(256)

    def extremes(n: int) -> np.ndarray:
        return np.unique(np.argmax(points @ directions[:n].T, axis=0))

    low, high = 4, len(directions)
    if len(extremes(high)) <= limit:
        return points[extremes(high)]
    while high - low > 1:  # the longest prefix of directions whose extremes fit
        middle = (low + high) // 2
        if len(extremes(middle)) <= limit:
            low = middle
        else:
            high = middle
    return points[extremes(low)]


def _hull_mesh(name: str, points: np.ndarray, limit: int) -> bpy.types.Mesh | None:
    bm = _hull(points)
    if bm is None:
        return None
    if len(bm.verts) > limit:
        chosen = _fewer(np.array([(v.co.x, v.co.y, v.co.z) for v in bm.verts]), limit)
        bm.free()
        bm = _hull(chosen)
        if bm is None:
            return None
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    return mesh


# --------------------------------------------------------------------------------------------
# Primitives


def _box(name: str, low: np.ndarray, high: np.ndarray) -> bpy.types.Mesh:
    bm = bmesh.new()
    size = high - low
    centre = (high + low) / 2.0
    _ = bmesh.ops.create_cube(bm, size=1.0, matrix=Matrix.LocRotScale(tuple(centre.tolist()), None,
                                                                      tuple(np.maximum(size, 1e-6).tolist())))
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    return mesh


def _round(name: str, centre: np.ndarray, radius: float, axis: int, half: float) -> bpy.types.Mesh:
    """
    A sphere of ``radius`` at ``centre`` (16 sides, rings every 22.5 degrees, the equator one of
    them, so its widest is the radius); with ``half`` > 0, a capsule: its two halves ``half`` from
    the middle along ``axis``, joined by a cylinder.
    """
    sides = np.linspace(0.0, 2.0 * np.pi, 16, endpoint=False)
    rings = np.linspace(0.0, np.pi / 2.0, 5)
    points = [(radius * math.sin(t) * math.cos(a), radius * math.sin(t) * math.sin(a), sign * (half + radius * math.cos(t)))
              for sign in (1.0, -1.0) for t in rings for a in sides]
    local = np.unique(np.round(np.array(points), 9), axis=0)
    order = [a for a in range(3) if a != axis] + [axis]  # z becomes ``axis``
    placed = np.zeros_like(local)
    placed[:, order] = local
    bm = _hull(placed + centre)
    assert bm is not None
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    return mesh


def _capsule(name: str, points: np.ndarray) -> bpy.types.Mesh:
    low, high = points.min(axis=0), points.max(axis=0)
    axis = int(np.argmax(high - low))
    centre = (high + low) / 2.0
    others = [a for a in range(3) if a != axis]
    radial = np.linalg.norm(points[:, others] - centre[others], axis=1)
    radius = max(float(radial.max()), 1e-6)
    along = np.abs(points[:, axis] - centre[axis])
    half = max(0.0, float(np.max(along - np.sqrt(np.maximum(radius * radius - radial * radial, 0.0)))))
    return _round(name, centre, radius, axis, half)


# --------------------------------------------------------------------------------------------
# Public


def _owned(obj: bpy.types.Object, key: str) -> list[bpy.types.Object]:
    return owned(obj.name, key)


def _discard(obj: bpy.types.Object) -> None:
    data = obj.data
    bpy.data.objects.remove(obj)
    if isinstance(data, bpy.types.Mesh) and data.users == 0:
        bpy.data.meshes.remove(data)


def _whole(name: str, value: object, low: int, high: int) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or not low <= value <= high:
        raise ValueError(f"{name} must be an int from {low} to {high}, not {value!r}")
    return value


def make_collision(
    obj: bpy.types.Object,
    *,
    kind: str = "CONVEX",
    max_hulls: int = 8,
    resolution: int = 64,
    max_hull_verts: int = 32,
    replace: bool = True,
) -> list[bpy.types.Object]:
    """
    Simple collision for static mesh ``obj`` (with its modifiers), as objects at its transform in
    its collections, drawn as wire and hidden from renders, named for Unreal's importer:

    - ``CONVEX``: ``UCX_<name>_NN``, convex hulls from a simplified V-HACD. The mesh is
      voxelized (``_agent.voxelize``, ``resolution`` voxels along its longest side) and its solid
      split on axis planes, each time where the two sides' hulls exceed their voxels least, the
      most concave part first, until ``max_hulls`` parts or every part's excess is under 2% of the
      volume. Each hull is the mesh itself cut to its part (exact where the mesh is convex), with
      at most ``max_hull_verts`` vertices.
    - ``BOX``: ``UBX_<name>_00``, the bounding box in object space.
    - ``SPHERE``: ``USP_<name>_00``, a sphere about the bounds' centre through the furthest vertex.
    - ``CAPSULE``: ``UCP_<name>_00``, along the bounds' longest side, holding every vertex.

    Each records ``agent_collision`` (``of``, ``kind``, ``index``).

    :param replace: Remove the collision objects made for ``obj`` before (else add to them, for
        compound collision).
    :raises ValueError: For a skinned mesh (skeletal meshes collide through a physics asset), or a
        name another object already has.
    """
    obj = _mesh_object(obj)
    if not isinstance(kind, str) or kind.upper() not in COLLISION_KINDS:  # pyright: ignore[reportUnnecessaryIsInstance] (MCP callers send any JSON type)
        raise ValueError(f"kind must be one of {', '.join(COLLISION_KINDS)}, not {kind!r}")
    kind = kind.upper()
    max_hulls = _whole("max_hulls", max_hulls, 1, 64)
    resolution = _whole("resolution", resolution, 8, 256)
    max_hull_verts = _whole("max_hull_verts", max_hull_verts, 4, 255)
    if any(isinstance(m, bpy.types.ArmatureModifier) for m in obj.modifiers):
        raise ValueError(f"{obj.name!r} is skinned: skeletal meshes collide through a physics asset, not "
                         f"{COLLISION_KINDS[kind]}_ meshes")
    if replace:
        for old in _owned(obj, "agent_collision"):
            _discard(old)
    prefix = COLLISION_KINDS[kind]
    taken = {int(o["agent_collision"]["index"]) for o in _owned(obj, "agent_collision")
             if o["agent_collision"]["kind"] == kind}
    mesh = _evaluated(obj)
    meshes: list[bpy.types.Mesh] = []
    try:
        points = _positions(mesh)
        if len(points) == 0:
            raise ValueError(f"{obj.name!r} has no vertices")
        if kind == "BOX":
            meshes.append(_box("box", points.min(axis=0), points.max(axis=0)))
        elif kind == "SPHERE":
            centre = (points.min(axis=0) + points.max(axis=0)) / 2.0
            meshes.append(_round("sphere", centre, float(np.linalg.norm(points - centre, axis=1).max()), 2, 0.0))
        elif kind == "CAPSULE":
            meshes.append(_capsule("capsule", points))
        else:
            grid = _agent.voxelize(mesh, Matrix.Identity(4), resolution)
            nx, ny, nz = grid["dims"]
            solid = np.frombuffer(grid["occupancy"], dtype=np.uint8).reshape(nz, ny, nx).astype(bool)
            origin, cell = Vector(grid["origin"]), float(grid["cell"])
            for part in _decompose(solid, max_hulls):
                made = _hull_mesh("hull", _clipped_points(mesh, part, origin, cell, solid), max_hull_verts)
                if made is None:  # a flat piece: its voxels' hull instead
                    voxels = _corners(part.mask(solid), part.lo) * cell + np.array(origin[:])
                    made = _hull_mesh("hull", voxels, max_hull_verts)
                if made is not None:
                    meshes.append(made)
    except BaseException:
        for made_mesh in meshes:
            bpy.data.meshes.remove(made_mesh)
        raise
    finally:
        bpy.data.meshes.remove(mesh)
    out: list[bpy.types.Object] = []
    index = 0
    for hull in meshes:
        while index in taken:
            index += 1
        name = f"{prefix}_{obj.name}_{index:02d}"
        if bpy.data.objects.get(name) is not None:
            for made_mesh in meshes[len(out):]:
                bpy.data.meshes.remove(made_mesh)
            raise ValueError(f"an object named {name!r} exists and was not made for {obj.name!r}")
        hull.name = name
        piece = bpy.data.objects.new(name, hull)
        for collection in list(obj.users_collection) or [bpy.context.scene.collection]:
            collection.objects.link(piece)
        piece.matrix_world = obj.matrix_world.copy()
        piece.display_type = 'WIRE'
        piece.hide_render = True
        piece["agent_collision"] = {"of": obj.name, "kind": kind, "index": index}
        out.append(piece)
        index += 1
    return out


def socket_args(obj: object, name: object, location: object, bone: object) -> tuple[Vector, float]:
    """Check ``add_socket``'s arguments without making anything: the socket's offset and the bone's
    length (0 without a bone)."""
    if not isinstance(obj, bpy.types.Object):
        raise TypeError(f"obj must be an object, not {type(obj).__name__}")
    if not isinstance(name, str) or not _SOCKET_NAME.match(name):
        raise ValueError(f"name must be letters, digits and underscores (1 to 50), not {name!r}")
    offset = Vector((0.0, 0.0, 0.0))
    if location is not None:
        if isinstance(location, (str, bytes)) or not isinstance(location, Sequence):
            raise ValueError(f"location must be 3 numbers, not {location!r}")
        values = list(location)
        if len(values) != 3:
            raise ValueError(f"location must be 3 numbers, not {location!r}")
        numbers: list[float] = []
        for value in values:
            if not isinstance(value, (int, float)) or isinstance(value, bool) or not finite(value):
                raise ValueError(f"location must be 3 finite numbers, not {location!r}")
            numbers.append(float(value))
        offset = Vector(numbers)
    length = 0.0
    if bone is not None:
        data = obj.data
        if not isinstance(data, bpy.types.Armature):
            raise ValueError(f"bone sockets go on an armature; {obj.name!r} is a {obj.type.lower()}")
        if not isinstance(bone, str) or bone not in data.bones:
            raise ValueError(f"{obj.name!r} has no bone {bone!r}")
        length = data.bones[bone].length
    full = f"SOCKET_{name}"
    socket = bpy.data.objects.get(full)
    if socket is not None:
        record = socket.get("agent_socket")
        if record is None or not hasattr(record, "get") or record.get("of") != obj.name:
            raise ValueError(f"an object named {full!r} exists and is not a socket of {obj.name!r}")
    return offset, length


def add_socket(
    obj: bpy.types.Object,
    name: str,
    *,
    location: Sequence[float] | None = None,
    bone: str | None = None,
) -> bpy.types.Object:
    """
    A ``SOCKET_<name>`` empty parented to ``obj`` (Unreal's FBX importer makes it a static mesh
    socket), at ``location`` in ``obj``'s space; or, with ``bone``, parented to that bone of
    armature ``obj``, at ``location`` from the bone's head in the bone's axes (a skeletal socket;
    the export manifest lists it for the import script). Running it again with the same name moves
    the socket. It records ``agent_socket`` (``of``, ``name``, ``bone``).

    :raises ValueError: For a name that is not letters, digits and underscores (up to 50), a bone
        the armature lacks, or a name another object already has.
    """
    offset, length = socket_args(obj, name, location, bone)
    full = f"SOCKET_{name}"
    socket = bpy.data.objects.get(full)  # if there is one, socket_args found it to be obj's
    if socket is None:
        socket = bpy.data.objects.new(full, None)
        for collection in list(obj.users_collection) or [bpy.context.scene.collection]:
            collection.objects.link(socket)
    socket.empty_display_type = 'ARROWS'
    socket.empty_display_size = max(0.05, 0.1 * max(obj.dimensions.x, obj.dimensions.y, obj.dimensions.z)) if obj.type == 'MESH' else 0.1
    socket.parent = obj
    if bone is not None:
        socket.parent_type = 'BONE'
        socket.parent_bone = bone
        # A bone's child sits at its tail: undo that, so the socket is placed from the head.
        socket.matrix_parent_inverse = Matrix.Translation((0.0, -length, 0.0))
    else:
        socket.parent_type = 'OBJECT'
        socket.parent_bone = ""
        socket.matrix_parent_inverse = Matrix.Identity(4)
    socket.matrix_basis = Matrix.Translation((offset.x, offset.y, offset.z))
    socket["agent_socket"] = {"of": obj.name, "name": name, "bone": bone or ""}
    return socket
