# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Preparing a generated mesh: import it as one object, clean its geometry, find its symmetry
plane, turn and scale it upright (Z up, facing -Y, standing on z = 0), and mirror one side.
"""

from __future__ import annotations

__all__ = (
    "AXES",
    "FORMATS",
    "KINDS",
    "clean",
    "import_mesh",
    "normalize",
    "symmetrize",
    "symmetry",
)

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import _agent
import bmesh
import bpy
import numpy as np
import numpy.typing as npt
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

from .._result import returns
from ._args import choice, flag, mesh_object, number, single_user, with_faces

Floats = npt.NDArray[np.float64]
Ints = npt.NDArray[np.int64]
_Geometry = bmesh.types.BMVert | bmesh.types.BMEdge | bmesh.types.BMFace

#: File types ``import_mesh`` reads.
FORMATS = (".glb", ".gltf", ".fbx", ".obj")
#: What ``normalize`` stands upright: a figure on two feet, or anything else.
KINDS = ("CHARACTER", "PROP")
#: World axes as ``normalize`` names them.
AXES = ("+X", "-X", "+Y", "-Y", "+Z", "-Z")
_SIDES = ("AUTO", "+X", "-X")

#: Surface samples for the symmetry score, and the share of them the plane fit uses.
_SAMPLES = 20000
_FIT_SAMPLES = 2000
_FIT_ROUNDS = 12
_SEED = 0
#: The bottom slice (feet) and the band above it (ankles), as fractions of the height.
_FEET = 0.03
_ANKLES = (0.06, 0.12)
#: A part of a slice counts when it holds this share of the slice's vertices.
_PART = 0.1
#: Axes whose extent is within this fraction of the largest may be up (a T-pose's arm span).
_UP_EXTENT = 0.85
#: Symmetry this good places the plane exactly; below it the side axis is rounded to a world axis.
_SYMMETRIC = 0.8
#: Coplanar faces: normals within 5 degrees.
_COPLANAR = math.cos(math.radians(5.0))
_AXIS_DEGREES = 2.0
_CONFIDENT = 0.6


def _axis(name: str) -> Floats:
    vector = np.zeros(3)
    vector["XYZ".index(name[1])] = 1.0 if name[0] == "+" else -1.0
    return vector


def _axis_name(direction: Floats) -> str:
    index = int(np.abs(direction).argmax())
    return ("+" if direction[index] > 0.0 else "-") + "XYZ"[index]


def _path(value: object) -> Path:
    if not isinstance(value, str | Path):
        raise TypeError(f"filepath must be a path, not {value!r}")
    return Path(value)


def _world(obj: bpy.types.Object, mesh: bpy.types.Mesh) -> Floats:
    co = np.zeros(len(mesh.vertices) * 3, dtype=np.float32)
    mesh.vertices.foreach_get("co", co)
    matrix = np.array(obj.matrix_world, dtype=np.float64)
    return co.reshape(-1, 3).astype(np.float64) @ matrix[:3, :3].T + matrix[:3, 3]


def _triangles(mesh: bpy.types.Mesh) -> Ints:
    mesh.calc_loop_triangles()
    tris = np.zeros(len(mesh.loop_triangles) * 3, dtype=np.int32)
    mesh.loop_triangles.foreach_get("vertices", tris)
    return tris.reshape(-1, 3).astype(np.int64)


def _edges(mesh: bpy.types.Mesh) -> Ints:
    edges = np.zeros(len(mesh.edges) * 2, dtype=np.int32)
    mesh.edges.foreach_get("vertices", edges)
    return edges.reshape(-1, 2).astype(np.int64)


def _world_scale(obj: bpy.types.Object) -> float:
    det = abs(obj.matrix_world.to_3x3().determinant())
    return det ** (1.0 / 3.0) if det > 0.0 else 1.0


# ---------------------------------------------------------------------------------------------
# Import


#: The data-block kinds an import can add: a failed import removes what it added of them, and a
#: finished one what it added that nothing uses (the dropped armatures' actions, say).
_IMPORTED = ("actions", "armatures", "cameras", "collections", "curves", "images", "lights", "materials", "meshes",
             "node_groups", "objects", "textures", "worlds")


def _added(before: dict[str, set[bpy.types.ID]]) -> list[bpy.types.ID]:
    """The data-blocks of ``_IMPORTED`` kinds not in ``before``."""
    return [block for kind in _IMPORTED for block in getattr(bpy.data, kind) if block not in before[kind]]


def _drop_unused(before: dict[str, set[bpy.types.ID]]) -> None:
    """Remove the added data-blocks nothing uses (a fake user aside), until none is left: removing
    a material can leave its images unused."""
    for _ in range(len(_IMPORTED)):
        unused = [block for block in _added(before) if block.users - int(block.use_fake_user) <= 0]
        if not unused:
            return
        bpy.data.batch_remove(unused)


def import_mesh(filepath: str | Path, *, name: str | None = None) -> bpy.types.Object:
    """
    Import a glTF/GLB, FBX or OBJ file as one mesh object: its mesh objects joined, their
    transforms (parents' too) applied to the mesh, so the object sits at the origin unrotated and
    unscaled. Materials and images (packed ones too) are kept; everything that is not a mesh
    (empties, armatures, cameras, lights) is deleted, and a printed note lists it, as is the data
    the import added that nothing uses then (their actions, say). The scene's selection and
    active object are left as they were; a failed import leaves nothing it added.

    :param name: The object's and mesh's name (default: the file's name without its suffix).
    :return: The object.
    :raises ValueError: For a file that is missing, of another type, or holds no mesh; outside
        Object Mode.
    """
    path = _path(filepath)
    suffix = path.suffix.lower()
    if suffix not in FORMATS:
        raise ValueError(f"filepath must be a {', '.join(FORMATS)} file, not {path.suffix or 'one without a suffix'!r} "
                         f"({str(path)!r})")
    if not path.is_file():
        raise ValueError(f"filepath {str(path)!r} is not a file")
    if name is not None and (not isinstance(name, str) or not name):  # pyright: ignore[reportUnnecessaryIsInstance]
        raise ValueError(f"name must be a non-empty string, not {name!r}")
    if bpy.context.mode != 'OBJECT':
        raise ValueError(f"importing needs Object Mode, not {bpy.context.mode}: switch first")

    layer = bpy.context.view_layer
    selected = [obj for obj in layer.objects if obj.select_get()]
    active = layer.objects.active
    before = {kind: set(getattr(bpy.data, kind)) for kind in _IMPORTED}
    try:
        if suffix in (".glb", ".gltf"):
            done = bpy.ops.import_scene.gltf(filepath=str(path))
        elif suffix == ".fbx":
            done = bpy.ops.import_scene.fbx(filepath=str(path))
        else:
            done = bpy.ops.wm.obj_import(filepath=str(path))
        if 'FINISHED' not in done:
            raise ValueError(f"could not import {str(path)!r}")
        gathered = _gather([obj for obj in bpy.data.objects if obj not in before["objects"]], name or path.stem, path)
        _drop_unused(before)
        return gathered
    except BaseException:
        bpy.data.batch_remove(_added(before))
        raise
    finally:
        # Objects just removed can leave empty bases in the view layer until it syncs: skip them.
        for obj in [obj for obj in layer.objects if obj is not None]:
            obj.select_set(obj in selected)
        if active is None or active.name in layer.objects:
            layer.objects.active = active


def _gather(new: list[bpy.types.Object], name: str, path: Path) -> bpy.types.Object:
    bpy.context.view_layer.update()
    meshes = [obj for obj in new if obj.type == 'MESH']
    others = [obj for obj in new if obj.type != 'MESH']
    if not meshes:
        raise ValueError(f"{str(path)!r} holds no mesh")
    matrices = {obj: obj.matrix_world.copy() for obj in meshes}
    seen: set[bpy.types.Mesh] = set()
    for obj in meshes:
        mesh = obj.data
        assert isinstance(mesh, bpy.types.Mesh)
        if mesh in seen:  # instances of one mesh: each gets its own, to bake its own transform
            copied = mesh.copy()
            assert copied is not None
            obj.data = mesh = copied
        seen.add(mesh)
        matrix = matrices[obj]
        mesh.transform(matrix, shape_keys=True)
        if matrix.determinant() < 0.0:
            mesh.flip_normals()
        for modifier in [m for m in obj.modifiers if getattr(m, "object", None) in others]:
            obj.modifiers.remove(modifier)
    for obj in meshes:
        obj.parent = None
        _reset_transform(obj)
    dropped = [f"{obj.name} ({obj.type.lower()})" for obj in others]
    for obj in others:
        data = obj.data
        bpy.data.objects.remove(obj)
        if data is not None and data.users == 0:
            bpy.data.batch_remove([data])
    first = meshes[0]
    if len(meshes) > 1:
        joined = [obj.data for obj in meshes[1:]]
        with bpy.context.temp_override(active_object=first, object=first, selected_objects=meshes,
                                       selected_editable_objects=meshes):
            _ = bpy.ops.object.join()
        bpy.data.batch_remove([mesh for mesh in joined if mesh is not None and mesh.users == 0])
    first.name = name
    assert first.data is not None
    first.data.name = name
    if dropped:
        print(f"agent.ingest.import_mesh: dropped {len(dropped)} objects that are not meshes: {', '.join(dropped)}")
    return first


def _reset_transform(obj: bpy.types.Object) -> None:
    obj.matrix_parent_inverse = Matrix.Identity(4)
    obj.matrix_basis = Matrix.Identity(4)
    obj.delta_location = (0.0, 0.0, 0.0)
    obj.delta_rotation_euler = (0.0, 0.0, 0.0)
    obj.delta_rotation_quaternion = (1.0, 0.0, 0.0, 0.0)
    obj.delta_scale = (1.0, 1.0, 1.0)
    obj.matrix_world = Matrix.Identity(4)


# ---------------------------------------------------------------------------------------------
# Clean


@returns("merged_vertices", "removed_loose", "removed_degenerate", "removed_duplicate_faces", "z_fighting_faces",
         "holes_filled", "flipped_fixed", "components")
def clean(obj: bpy.types.Object, *, merge_distance: float = 1e-5, fill_holes: int = 8,
          z_fighting: bool = True) -> dict[str, Any]:
    """
    Repair what generated meshes are made with, in this order:

    1. vertices in no face are removed (``removed_loose``);
    2. faces left with under 3 corners once vertices within ``merge_distance`` are merged, and
       faces on the same corners as an earlier one, are removed (``removed_degenerate``,
       ``removed_duplicate_faces``); the vertices are merged (``merged_vertices``); faces with
       no area left are dissolved (Blender's Degenerate Dissolve; also ``removed_degenerate``);
    3. with ``z_fighting``, of two coplanar faces (normals within 5 degrees, no edge shared)
       where one's centre lies on the other (within ``merge_distance`` of it, and farther than
       that from its border), the smaller is removed (``z_fighting_faces``);
    4. holes of at most ``fill_holes`` edges get a face each (``holes_filled``; 0 fills none);
    5. faces are wound consistently, facing out (``flipped_fixed`` counts those turned, not
       counting the new ones).

    ``merge_distance`` is in world units (divided by the object's mean scale). Edges and
    vertices left without faces by steps 2 and 3 go with them.

    :return: {"merged_vertices", "removed_loose", "removed_degenerate",
        "removed_duplicate_faces", "z_fighting_faces", "holes_filled", "flipped_fixed",
        "components": the connected parts after}.
    :raises ValueError: For bad options, or a mesh other objects share (they would change too).
    """
    obj, mesh = mesh_object(obj)
    single_user(obj, mesh)
    distance = number("merge_distance", merge_distance) / _world_scale(obj)
    if isinstance(fill_holes, bool) or not isinstance(fill_holes, int) or fill_holes < 0:  # pyright: ignore[reportUnnecessaryIsInstance]
        raise ValueError(f"fill_holes must be a whole number of edges, at least 0, not {fill_holes!r}")
    fighting = flag("z_fighting", z_fighting)

    corner_verts = np.zeros(len(mesh.loops), dtype=np.int32)
    mesh.loops.foreach_get("vertex_index", corner_verts)
    starts = np.zeros(len(mesh.polygons), dtype=np.int32)
    mesh.polygons.foreach_get("loop_start", starts)
    counts = np.zeros(len(mesh.polygons), dtype=np.int32)
    mesh.polygons.foreach_get("loop_total", counts)
    used = np.zeros(len(mesh.vertices), dtype=np.bool_)
    used[corner_verts] = True

    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        bm.verts.ensure_lookup_table()
        bm.faces.ensure_lookup_table()
        loose: list[_Geometry] = [bm.verts[int(i)] for i in np.flatnonzero(~used)]
        targetmap = bmesh.ops.find_doubles(bm, verts=[bm.verts[int(i)] for i in np.flatnonzero(used)],
                                           dist=distance)["targetmap"]
        mapping = np.arange(len(bm.verts), dtype=np.int64)
        for vert, target in targetmap.items():
            mapping[vert.index] = target.index
        collapsing, duplicate = _doubled_faces(mapping[corner_verts], starts, counts)
        doomed = np.flatnonzero(collapsing | duplicate)
        doomed_faces: list[_Geometry] = [bm.faces[int(i)] for i in doomed]
        _ = bmesh.ops.delete(bm, geom=doomed_faces, context='FACES_ONLY')
        _ = bmesh.ops.delete(bm, geom=loose, context='VERTS')
        _ = bmesh.ops.weld_verts(bm, targetmap=targetmap)
        faces_before = len(bm.faces)
        _ = bmesh.ops.dissolve_degenerate(bm, dist=distance, edges=bm.edges[:])
        degenerate = int(collapsing.sum()) + max(0, faces_before - len(bm.faces))
        _drop_loose(bm)

        fought = _z_fighting(bm, distance) if fighting else 0
        _drop_loose(bm)
        filled: list[bmesh.types.BMFace] = []
        if fill_holes:
            filled = bmesh.ops.holes_fill(bm, edges=bm.edges[:], sides=fill_holes)["faces"]
        new = set(filled)
        bm.normal_update()
        normals = {face: face.normal.copy() for face in bm.faces if face not in new}
        _ = bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
        bm.normal_update()
        flipped = sum(1 for face, normal in normals.items() if face.normal.dot(normal) < 0.0)
        bm.to_mesh(mesh)
    finally:
        bm.free()
    mesh.update()
    health = _agent.mesh_health(mesh, self_intersections=False)
    return {
        "merged_vertices": len(targetmap),
        "removed_loose": len(loose),
        "removed_degenerate": degenerate,
        "removed_duplicate_faces": int(duplicate.sum()),
        "z_fighting_faces": fought,
        "holes_filled": len(filled),
        "flipped_fixed": flipped,
        "components": int(health["islands"]),
    }


def _doubled_faces(corners: Ints, starts: npt.NDArray[np.int32],
                   counts: npt.NDArray[np.int32]) -> tuple[npt.NDArray[np.bool_], npt.NDArray[np.bool_]]:
    """Faces under 3 distinct (merged) corners, and faces on the same corners as an earlier one."""
    faces = len(starts)
    if not faces:
        empty = np.zeros(0, dtype=np.bool_)
        return empty, empty
    width = int(counts.max())
    rows = np.full((faces, width), -1, dtype=np.int64)
    face_of = np.repeat(np.arange(faces), counts)
    rows[face_of, np.arange(len(corners)) - np.repeat(starts.astype(np.int64), counts)] = corners
    rows.sort(axis=1)
    distinct = rows >= 0
    distinct[:, 1:] &= rows[:, 1:] != rows[:, :-1]
    collapsing = distinct.sum(axis=1) < 3
    sets = np.where(distinct, rows, -1)
    sets.sort(axis=1)
    duplicate = np.zeros(faces, dtype=np.bool_)
    kept = np.flatnonzero(~collapsing)
    if len(kept):
        _unique, first = np.unique(sets[kept], axis=0, return_index=True)
        duplicate[kept] = True
        duplicate[kept[first]] = False
    return collapsing, duplicate


def _drop_loose(bm: bmesh.types.BMesh) -> None:
    edges: list[_Geometry] = [edge for edge in bm.edges if not edge.link_faces]
    if edges:
        _ = bmesh.ops.delete(bm, geom=edges, context='EDGES')
    verts: list[_Geometry] = [vert for vert in bm.verts if not vert.link_faces]
    if verts:
        _ = bmesh.ops.delete(bm, geom=verts, context='VERTS')


def _z_fighting(bm: bmesh.types.BMesh, distance: float) -> int:
    """
    Remove the smaller of each two coplanar faces where one's centre lies on the other: over it,
    not on its border (a sliver beside its neighbour is thin, not overlapping).
    """
    bm.faces.ensure_lookup_table()
    bm.faces.index_update()
    bm.normal_update()
    tree = BVHTree.FromBMesh(bm)
    areas = [face.calc_area() for face in bm.faces]
    gone: set[int] = set()
    for face in bm.faces:
        if face.index in gone:
            continue
        centre = face.calc_center_median()
        for _location, _normal, other, _distance in tree.find_nearest_range(centre, distance):
            if other == face.index or other in gone:
                continue
            under = bm.faces[other]
            if abs(face.normal.dot(under.normal)) < _COPLANAR or any(edge in face.edges for edge in under.edges) \
                    or _clearance(centre, under) <= distance:
                continue
            # The smaller goes; of two the same size, the later.
            smaller = face.index if (areas[face.index], -face.index) < (areas[other], -other) else other
            gone.add(smaller)
            if smaller == face.index:
                break
    if gone:
        doomed: list[_Geometry] = [bm.faces[i] for i in sorted(gone)]
        _ = bmesh.ops.delete(bm, geom=doomed, context='FACES')
    return len(gone)


def _clearance(point: Vector, face: bmesh.types.BMFace) -> float:
    """The distance from ``point`` to ``face``'s border."""
    nearest = math.inf
    for loop in face.loops:
        start, end = loop.vert.co, loop.link_loop_next.vert.co
        along = end - start
        length = along.length_squared
        share = 0.0 if length == 0.0 else max(0.0, min(1.0, (point - start).dot(along) / length))
        nearest = min(nearest, (start + along * share - point).length)
    return nearest


# ---------------------------------------------------------------------------------------------
# Symmetry


@dataclass
class _Plane:
    normal: Floats
    point: Floats
    score: float


def _samples(world: Floats, tris: Ints, count: int) -> Floats:
    """``count`` points spread over the surface by area (seeded)."""
    a, b, c = world[tris[:, 0]], world[tris[:, 1]], world[tris[:, 2]]
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    total = float(area.sum())
    if total <= 0.0:
        raise ValueError("the mesh has no surface area")
    rng = np.random.default_rng(_SEED)
    pick = rng.choice(len(tris), size=count, p=area / total)
    root, share = np.sqrt(rng.random(count)), rng.random(count)
    return (a[pick] * (1.0 - root)[:, None] + b[pick] * (root * (1.0 - share))[:, None]
            + c[pick] * (root * share)[:, None])


def _mirrored(points: Floats, normal: Floats, offset: float) -> Floats:
    return points - 2.0 * (points @ normal - offset)[:, None] * normal


def _score(obj: bpy.types.Object, mesh: bpy.types.Mesh, samples: Floats, normal: Floats, offset: float,
           tolerance: float) -> float:
    """The share of ``samples`` whose mirror image lies within ``tolerance`` of the surface."""
    mirrored = _mirrored(samples, normal, offset).astype(np.float32)
    distances = np.frombuffer(_agent.surface_distances(mirrored.ravel(), mesh, matrix=obj.matrix_world),
                              dtype=np.float32)
    return float((distances <= tolerance).mean())


def _refine(tree: BVHTree, points: Floats, normal: Floats, offset: float, tolerance: float) -> tuple[Floats, float]:
    """
    Gauss-Newton on the mirror plane: each point's mirror image should lie on the surface
    (residual: its distance along the normal of the nearest surface point).
    """
    for _round in range(_FIT_ROUNDS):
        mirrored = _mirrored(points, normal, offset)
        nearest = [tree.find_nearest(Vector(point)) for point in mirrored.tolist()]
        found = np.array([hit[0] is not None for hit in nearest])
        if found.sum() < 10:
            break
        location = np.array([hit[0][:] for hit in nearest if hit[0] is not None])
        surface = np.array([hit[1][:] for hit in nearest if hit[1] is not None])
        near = mirrored[found]
        source = points[found]
        residual = np.einsum("ij,ij->i", surface, near - location)
        gap = np.linalg.norm(near - location, axis=1)
        inliers = gap <= max(3.0 * tolerance, float(np.median(gap)))
        weight = np.where(np.abs(residual) <= tolerance, 1.0, tolerance / np.maximum(np.abs(residual), 1e-30))
        weight = np.sqrt(weight * inliers)
        tangent_a = np.cross(normal, (1.0, 0.0, 0.0) if abs(normal[0]) < 0.9 else (0.0, 1.0, 0.0))
        tangent_a /= np.linalg.norm(tangent_a)
        tangent_b = np.cross(normal, tangent_a)
        side = source @ normal - offset
        columns = []
        for tangent in (tangent_a, tangent_b):
            change = -2.0 * (source @ tangent)[:, None] * normal - 2.0 * side[:, None] * tangent
            columns.append(np.einsum("ij,ij->i", surface, change))
        columns.append(2.0 * surface @ normal)
        jacobian = np.column_stack(columns) * weight[:, None]
        step, *_rest = np.linalg.lstsq(jacobian, -residual * weight, rcond=None)
        normal = normal + step[0] * tangent_a + step[1] * tangent_b
        normal /= np.linalg.norm(normal)
        offset += float(step[2])
        if abs(step[0]) + abs(step[1]) < 1e-7 and abs(step[2]) < 1e-3 * tolerance:
            break
    return normal, offset


def _symmetry(obj: bpy.types.Object, mesh: bpy.types.Mesh, world: Floats, tolerance: float) -> _Plane:
    tris = _triangles(mesh)
    samples = _samples(world, tris, _SAMPLES)
    reach = tolerance * float(np.linalg.norm(np.ptp(world, axis=0)))
    centre = samples.mean(axis=0)
    _values, vectors = np.linalg.eigh(np.cov((samples - centre).T))
    candidates: list[Floats] = []
    for normal in [vectors[:, i] for i in range(3)] + [np.eye(3)[i] for i in range(3)]:
        if all(abs(float(normal @ other)) < math.cos(math.radians(1.0)) for other in candidates):
            candidates.append(normal)
    tree = BVHTree.FromPolygons(world.tolist(), tris.tolist())
    fit = samples[:_FIT_SAMPLES]
    best: _Plane | None = None
    for start in candidates:
        normal, offset = _refine(tree, fit, start, float(centre @ start), reach)
        score = _score(obj, mesh, samples, normal, offset, reach)
        if best is None or score > best.score:
            # Facing its largest component's way; the point nearest the samples' centre.
            if normal[int(np.abs(normal).argmax())] < 0.0:
                normal, offset = -normal, -offset
            best = _Plane(normal, centre - (float(centre @ normal) - offset) * normal, score)
    assert best is not None
    return best


@returns("plane_normal", "plane_point", "score", "axis")
def symmetry(obj: bpy.types.Object, *, tolerance: float = 0.005) -> dict[str, Any]:
    """
    ``obj``'s mirror plane, world space. It starts from the principal axes of its surface and
    the world axes through its centre, and refines each by fitting the plane that mirrors the
    surface onto itself; the best scoring wins.

    :param tolerance: How near (a fraction of the bounding box diagonal) a mirrored point must
        lie to the surface to count.
    :return: {"plane_normal": [x, y, z] (its largest component positive), "plane_point": the
        point of the plane nearest the surface's centre, "score": the share of 20,000 seeded
        surface samples whose mirror image lies within ``tolerance`` of the surface, "axis":
        "X", "Y" or "Z" when the normal is within 2 degrees of that world axis, else None}.
    """
    obj, mesh = mesh_object(obj)
    reach = number("tolerance", tolerance, positive=True)
    with_faces(obj, mesh)
    plane = _symmetry(obj, mesh, _world(obj, mesh), reach)
    index = int(np.abs(plane.normal).argmax())
    aligned = abs(float(plane.normal[index])) >= math.cos(math.radians(_AXIS_DEGREES))
    return {
        "plane_normal": plane.normal.tolist(),
        "plane_point": plane.point.tolist(),
        "score": plane.score,
        "axis": "XYZ"[index] if aligned else None,
    }


# ---------------------------------------------------------------------------------------------
# Normalize


def _parts(edges: Ints, chosen: npt.NDArray[np.bool_]) -> list[Ints]:
    """The groups of ``chosen`` vertices joined by edges between them, largest first."""
    indices = np.flatnonzero(chosen)
    parent = {int(i): int(i) for i in indices}

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a, b in edges[chosen[edges[:, 0]] & chosen[edges[:, 1]]].tolist():
        ra, rb = root(a), root(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    groups: dict[int, list[int]] = {}
    for i in indices.tolist():
        groups.setdefault(root(i), []).append(i)
    return sorted((np.array(group, dtype=np.int64) for group in groups.values()), key=len, reverse=True)


def _slice(heights: Floats, low: float, high: float) -> npt.NDArray[np.bool_]:
    bottom, extent = float(heights.min()), float(np.ptp(heights))
    return (heights >= bottom + low * extent - 1e-12) & (heights <= bottom + high * extent + 1e-12)


def _feet(world: Floats, edges: Ints, up: Floats) -> int:
    """How many sizeable separate parts the bottom slice along ``up`` has (two feet: 2)."""
    chosen = _slice(world @ up, 0.0, _FEET)
    parts = _parts(edges, chosen)
    return sum(1 for part in parts if len(part) >= _PART * chosen.sum())


def _spread(world: Floats, up: Floats) -> float:
    """The area of the bottom slice's box across ``up``."""
    chosen = world[_slice(world @ up, 0.0, _FEET)]
    across = chosen - np.outer(chosen @ up, up)
    return float(np.prod(np.sort(np.ptp(across, axis=0))[1:]))


def _character_up(world: Floats, edges: Ints, forward: Floats | None) -> tuple[Floats, float]:
    """Up and its confidence: the long axis whose bottom slice is two feet."""
    extent = np.ptp(world, axis=0)
    long = [i for i in range(3) if extent[i] >= _UP_EXTENT * extent.max()
            and (forward is None or abs(float(forward[i])) < 0.5)]
    if not long:
        long = [i for i in range(3) if forward is None or abs(float(forward[i])) < 0.5]
    directions = [sign * np.eye(3)[i] for i in long for sign in (1.0, -1.0)]
    standing = [direction for direction in directions if _feet(world, edges, direction) == 2]
    if len(standing) == 1:
        return standing[0], 1.0
    # No end (or several) stands on two feet: the longest axis, wider end down.
    pool = standing or directions
    longest = max(pool, key=lambda d: (float(extent[int(np.abs(d).argmax())]), _spread(world, d)))
    axis = np.abs(longest)
    up = axis if _spread(world, axis) >= _spread(world, -axis) else -axis
    return up, 0.4


def _character_forward(world: Floats, plane: _Plane, up: Floats) -> tuple[Floats, float]:
    """Forward and its confidence: across the mirror plane, the way the toes point."""
    side = plane.normal - float(plane.normal @ up) * up
    confidence = 1.0
    if np.linalg.norm(side) < 0.5:  # the mirror plane is not upright: take the wider way as across
        horizontal = [i for i in range(3) if abs(float(up[i])) < 0.5]
        extent = np.ptp(world, axis=0)
        side = np.eye(3)[max(horizontal, key=lambda i: float(extent[i]))]
        confidence = 0.4
    elif plane.score < _SYMMETRIC:
        index = int(np.argmax([abs(float(side[i])) if abs(float(up[i])) < 0.5 else -1.0 for i in range(3)]))
        side = np.eye(3)[index]
        confidence = 0.5
    side = side / np.linalg.norm(side)
    across = np.cross(up, side)
    heights = world @ up
    feet = world[_slice(heights, 0.0, _FEET)]
    ankles = world[_slice(heights, *_ANKLES)]
    if not len(ankles):
        ankles = world[_slice(heights, _FEET, _ANKLES[1])]
    offset = float((feet.mean(axis=0) - ankles.mean(axis=0)) @ across) if len(ankles) else 0.0
    length = float(np.ptp(feet @ across)) if len(feet) else 0.0
    confidence *= min(1.0, abs(offset) / max(0.1 * length, 1e-12))
    return (across if offset >= 0.0 else -across), confidence


def _prop_forward(up: Floats) -> Floats:
    """The direction the least turn taking ``up`` to +Z takes to -Y."""
    turn = Vector(up.tolist()).rotation_difference(Vector((0.0, 0.0, 1.0))).to_matrix()
    return np.array(turn.transposed() @ Vector((0.0, -1.0, 0.0)), dtype=np.float64)


@returns("rotation", "scale", "up_from", "forward_from", "confidence", "height_m", optional=("warning",))
def normalize(obj: bpy.types.Object, *, kind: str = "CHARACTER", up: str = "AUTO", forward: str = "AUTO",
              height: float | None = None, ground: bool = True, center: bool = True) -> dict[str, Any]:
    """
    Stand ``obj`` upright in place: turn (and with ``height`` scale) its mesh so up is +Z and
    forward is -Y, with its bottom on z = 0 (``ground``) and the middle of its bottom slice (the
    feet) at x = y = 0 (``center``; a character with symmetry score 0.8 or more has its mirror
    plane put on x = 0 instead, for ``symmetrize``). The transform is applied to the mesh: the
    object ends unparented at the identity.

    Directions found (``"AUTO"``), CHARACTER: up is the longest world axis (or one within 15 % of
    it, as a T-pose's arm span), the way that puts the end whose lowest 3 % splits into two
    separate parts (the feet) at the bottom; forward is across up and the mirror plane's normal,
    the way the bottom slice reaches out from the slice above it (toes point forward). PROP: up
    is +Z; forward is where the least turn taking up to +Z takes -Y.

    :param up: ``"AUTO"`` or the world axis that is up now ("+X" ... "-Z").
    :param forward: ``"AUTO"`` or the world axis the front faces now; across ``up``.
    :param height: The height to scale to (metres), or None to keep the size.
    :return: {"rotation": the turn applied (XYZ Euler degrees, world space), "scale": the factor
        applied, "up_from" and "forward_from": the world axes found or given, "confidence": 0
        to 1, "height_m": the height after}, and "warning" naming the axis to pass explicitly
        when the confidence is under 0.6.
    :raises ValueError: For bad options, or a mesh other objects share (they would change too).
    """
    obj, mesh = mesh_object(obj)
    single_user(obj, mesh)
    what = choice("kind", kind, KINDS)
    up_name = choice("up", up, ("AUTO", *AXES))
    forward_name = choice("forward", forward, ("AUTO", *AXES))
    if up_name != "AUTO" and forward_name != "AUTO" and up_name[1] == forward_name[1]:
        raise ValueError(f"forward must be across up ({up_name}), not {forward_name!r}")
    size = None if height is None else number("height", height, positive=True)
    on_ground, centred = flag("ground", ground), flag("center", center)
    with_faces(obj, mesh)

    world = _world(obj, mesh)
    given_up = None if up_name == "AUTO" else _axis(up_name)
    given_forward = None if forward_name == "AUTO" else _axis(forward_name)
    plane: _Plane | None = None
    up_confidence = forward_confidence = 1.0
    if what == "CHARACTER":
        plane = _symmetry(obj, mesh, world, 0.005)
        if given_up is None:
            up_vector, up_confidence = _character_up(world, _edges(mesh), given_forward)
        else:
            up_vector = given_up
        if given_forward is None:
            forward_vector, forward_confidence = _character_forward(world, plane, up_vector)
        else:
            forward_vector = given_forward
    else:
        up_vector = given_up if given_up is not None else np.array([0.0, 0.0, 1.0])
        forward_vector = given_forward if given_forward is not None else _prop_forward(up_vector)
    forward_vector = forward_vector - float(forward_vector @ up_vector) * up_vector
    forward_vector /= np.linalg.norm(forward_vector)
    rotation = np.vstack((np.cross(up_vector, forward_vector), -forward_vector, up_vector))

    turned = world @ rotation.T
    bottom, extent = float(turned[:, 2].min()), float(np.ptp(turned[:, 2]))
    if extent <= 0.0:
        raise ValueError(f"{obj.name!r} is flat across its up axis: pass up= the axis that is up")
    scale = size / extent if size is not None else 1.0
    feet = turned[turned[:, 2] <= bottom + _FEET * extent + 1e-12]
    middle = (feet[:, :2].min(axis=0) + feet[:, :2].max(axis=0)) / 2.0
    if plane is not None and plane.score >= _SYMMETRIC:
        middle[0] = float(rotation[0] @ plane.point)
    shift = np.array([-middle[0] if centred else 0.0, -middle[1] if centred else 0.0, -bottom if on_ground else 0.0])
    total = np.eye(4)
    total[:3, :3] = scale * rotation
    total[:3, 3] = scale * shift
    original = obj.matrix_world.copy()
    mesh.transform(Matrix(total.tolist()) @ original, shape_keys=True)
    if original.determinant() < 0.0:
        mesh.flip_normals()
    obj.parent = None
    _reset_transform(obj)
    z = np.zeros(len(mesh.vertices) * 3, dtype=np.float32)
    mesh.vertices.foreach_get("co", z)
    z = z.reshape(-1, 3)[:, 2]
    if on_ground and float(z.min()) != 0.0:  # rounding: put the lowest point on 0 exactly
        mesh.transform(Matrix.Translation((0.0, 0.0, -float(z.min()))), shape_keys=True)
        z = z - z.min()
    mesh.update()

    confidence = min(up_confidence, forward_confidence)
    result: dict[str, Any] = {
        "rotation": [math.degrees(angle) for angle in Matrix(rotation.tolist()).to_euler('XYZ')],
        "scale": scale,
        "up_from": _axis_name(up_vector),
        "forward_from": _axis_name(forward_vector),
        "confidence": confidence,
        "height_m": float(np.ptp(z)),
    }
    if confidence < _CONFIDENT:
        weak, axis = ("up", result["up_from"]) if up_confidence <= forward_confidence else \
            ("forward", result["forward_from"])
        result["warning"] = (f"the {weak} axis is a guess (confidence {confidence:.2f}, took {weak}='{axis}'): if the "
                             f"result is turned, pass {weak}= the axis that is {weak} now")
    return result


# ---------------------------------------------------------------------------------------------
# Symmetrize


@returns("kept", "score_before", "vertices", "faces")
def symmetrize(obj: bpy.types.Object, *, side: str = "AUTO", tolerance: float = 0.005) -> dict[str, Any]:
    """
    Make ``obj`` mirror-symmetric across the world X = 0 plane (where ``normalize`` puts the
    mirror plane of a symmetric character): one side is kept and mirrored onto the other, and
    vertices within ``tolerance`` (a fraction of the bounding box diagonal) of the plane are
    put on it and joined.

    :param side: ``"+X"``, ``"-X"``, or ``"AUTO"``: the side with more vertices.
    :return: {"kept": "+X" or "-X", "score_before": the symmetry score of the X = 0 plane
        before (as ``symmetry``), "vertices", "faces": the counts after}.
    :raises ValueError: For bad options, a mesh with shape keys (they would not be mirrored), or a
        mesh other objects share.
    """
    obj, mesh = mesh_object(obj)
    single_user(obj, mesh)
    which = choice("side", side, _SIDES)
    reach = number("tolerance", tolerance, positive=True)
    with_faces(obj, mesh)
    if mesh.shape_keys is not None:
        raise ValueError(f"{obj.name!r} has shape keys, which symmetrize cannot mirror: remove them first")
    world = _world(obj, mesh)
    distance = reach * float(np.linalg.norm(np.ptp(world, axis=0)))
    samples = _samples(world, _triangles(mesh), _SAMPLES)
    before = _score(obj, mesh, samples, np.array([1.0, 0.0, 0.0]), 0.0, distance)
    if which == "AUTO":
        which = "+X" if (world[:, 0] > 0.0).sum() >= (world[:, 0] < 0.0).sum() else "-X"
    matrix = obj.matrix_world.copy()
    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        bm.transform(matrix)
        _ = bmesh.ops.symmetrize(bm, input=bm.verts[:] + bm.edges[:] + bm.faces[:],
                                 direction="X" if which == "+X" else "-X", dist=distance)
        bm.transform(matrix.inverted())
        bm.to_mesh(mesh)
    finally:
        bm.free()
    mesh.update()
    return {"kept": which, "score_before": before, "vertices": len(mesh.vertices), "faces": len(mesh.polygons)}
