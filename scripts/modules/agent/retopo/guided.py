# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""Guided quad remesh and surface projection."""

from __future__ import annotations

import heapq
import itertools
import math
import statistics
import warnings
from collections.abc import Sequence
from typing import Any

import _agent
import bmesh
import bpy
import numpy as np
import numpy.typing as npt
from mathutils import Matrix, Vector, kdtree

from .._apart import face_outward, pull_apart
from .._nearest import Surface
from ..sculpt import curve_points
from ._common import edge_pairs, mesh_object, positions, result_object, xyz

__all__ = (
    "project_to_surface",
    "quad_remesh",
    "simplify",
)

Guide = bpy.types.Object | Sequence[Vector] | Sequence[Sequence[float]]

#: Edges shorter than this fraction of the bounding box diagonal are merged before remeshing
#: (the native call refuses edges up to 5e-5 of it).
_MERGE_FRACTION = 6e-5
_TEMP_NAME = "__agent_retopo_work"
#: With density weights, a result further than this from the target is remeshed once more.
_COUNT_TOLERANCE = 0.25


def _evaluated_copy(obj: bpy.types.Object) -> bpy.types.Mesh:
    """The object's evaluated mesh (modifiers applied) as a new data-block, object space."""
    depsgraph = bpy.context.evaluated_depsgraph_get()
    return bpy.data.meshes.new_from_object(
        obj.evaluated_get(depsgraph), preserve_all_data_layers=True, depsgraph=depsgraph)


def _decimated(mesh: bpy.types.Mesh, faces: int) -> bpy.types.Mesh:
    """A collapse-decimated copy of ``mesh`` with about ``faces`` faces (weights carried)."""
    temp = bpy.data.objects.new(_TEMP_NAME, mesh)
    scene = bpy.context.scene
    scene.collection.objects.link(temp)
    try:
        modifier = temp.modifiers.new("decimate", 'DECIMATE')
        assert isinstance(modifier, bpy.types.DecimateModifier)
        modifier.ratio = min(1.0, faces / max(len(mesh.polygons), 1))
        depsgraph = bpy.context.evaluated_depsgraph_get()
        depsgraph.update()
        return bpy.data.meshes.new_from_object(
            temp.evaluated_get(depsgraph), preserve_all_data_layers=True, depsgraph=depsgraph)
    finally:
        bpy.data.objects.remove(temp)


def _clean(bm: bmesh.types.BMesh, symmetry_x: bool) -> None:
    """
    Make ``bm`` acceptable to QuadriFlow: the +X half when mirroring, no tiny or loose edges, and none with more than
    two faces or with two wound against each other. Nor may surfaces touch at a vertex: it goes around one of them.
    """
    if not bm.verts:
        return
    co = np.array([v.co for v in bm.verts])
    diagonal = float(np.linalg.norm(co.max(axis=0) - co.min(axis=0)))
    if symmetry_x:
        geom = [*bm.verts, *bm.edges, *bm.faces]
        cut = bmesh.ops.bisect_plane(bm, geom=geom, dist=diagonal * _MERGE_FRACTION,
                                     plane_co=(0.0, 0.0, 0.0), plane_no=(1.0, 0.0, 0.0),
                                     clear_inner=True)
        for element in cut["geom_cut"]:
            if isinstance(element, bmesh.types.BMVert):
                element.co.x = 0.0
    # A pass welds each cluster into its most central vertex, which can leave a vertex just
    # outside the cluster within the distance of it: repeat until a pass merges nothing. An edge
    # with more than two faces may be halved below, and its halves have to be long enough.
    while True:
        count = len(bm.verts)
        bmesh.ops.remove_doubles(bm, verts=list(bm.verts), dist=diagonal * _MERGE_FRACTION)
        short = [e for e in bm.edges if len(e.link_faces) > 2 and e.calc_length() <= 2.0 * diagonal * _MERGE_FRACTION]
        if short:
            bmesh.ops.collapse(bm, edges=short)
        elif len(bm.verts) == count:
            break
    loose_edges: list[bmesh.types.BMVert | bmesh.types.BMEdge | bmesh.types.BMFace] = [
        e for e in bm.edges if not e.link_faces]
    if loose_edges:
        bmesh.ops.delete(bm, geom=loose_edges, context='EDGES')
    loose_verts: list[bmesh.types.BMVert | bmesh.types.BMEdge | bmesh.types.BMFace] = [
        v for v in bm.verts if not v.link_faces]
    if loose_verts:
        bmesh.ops.delete(bm, geom=loose_verts, context='VERTS')
    _ = face_outward(bm)
    if pull_apart(bm):
        _ = face_outward(bm)
    _ = pull_apart(bm, wound=True, touching=True)


def _density(bm: bmesh.types.BMesh, group_index: int, ratio: float) -> npt.NDArray[np.float32]:
    layer = bm.verts.layers.deform.active
    if layer is None:
        raise ValueError("the evaluated mesh has no vertex weights (a modifier dropped them)")
    weights = np.array([v[layer].get(group_index, 0.0) for v in bm.verts], dtype=np.float64)
    return np.power(ratio, np.clip(weights, 0.0, 1.0) - 0.5).astype(np.float32)


def _guide_points(guide: Guide, spacing: float) -> list[Vector]:
    """World-space points along a guide: a curve or edge-chain object, or a point sequence."""
    if isinstance(guide, bpy.types.Object):
        rough = curve_points(guide, resolution=64)
        length = sum((b - a).length for a, b in itertools.pairwise(rough))
        count = int(min(4096, max(64, math.ceil(length / max(spacing, 1e-9)))))
        return curve_points(guide, resolution=count)
    if any(len(p) != 3 for p in guide):
        raise ValueError("guide points must be 3D")
    points = [Vector(xyz(p)) for p in guide]
    if len(points) < 2:
        raise ValueError("a guide needs at least 2 points")
    # A point list whose ends are about one step apart is a loop that was not closed.
    gaps = [(b - a).length for a, b in itertools.pairwise(points)]
    if len(points) > 2 and (points[-1] - points[0]).length <= 1.5 * statistics.median(gaps):
        points.append(points[0].copy())
    return points


def _adjacency(co: npt.NDArray[np.float64], edges: npt.NDArray[np.int32]) -> list[list[tuple[int, float]]]:
    lengths = np.linalg.norm(co[edges[:, 0]] - co[edges[:, 1]], axis=1)
    adjacency: list[list[tuple[int, float]]] = [[] for _ in range(len(co))]
    for (a, b), length in zip(edges.tolist(), lengths.tolist(), strict=True):
        adjacency[a].append((b, length))
        adjacency[b].append((a, length))
    return adjacency


def _shortest_path(adjacency: list[list[tuple[int, float]]], start: int, goal: int) -> list[int]:
    """Dijkstra along edges; [start] when start == goal, [] when unreachable."""
    if start == goal:
        return [start]
    distance = {start: 0.0}
    previous: dict[int, int] = {}
    queue = [(0.0, start)]
    while queue:
        d, v = heapq.heappop(queue)
        if v == goal:
            break
        if d > distance.get(v, math.inf):
            continue
        for n, length in adjacency[v]:
            nd = d + length
            if nd < distance.get(n, math.inf):
                distance[n] = nd
                previous[n] = v
                heapq.heappush(queue, (nd, n))
    if goal not in previous:
        return []
    path = [goal]
    while path[-1] != start:
        path.append(previous[path[-1]])
    path.reverse()
    return path


def _closest_on_polyline(p: npt.NDArray[np.float64], polyline: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """The point of ``polyline`` (n x 3, n >= 2) closest to ``p``."""
    a, b = polyline[:-1], polyline[1:]
    ab = b - a
    denom = np.maximum(np.einsum("ij,ij->i", ab, ab), 1e-30)
    t = np.clip(np.einsum("ij,ij->i", p - a, ab) / denom, 0.0, 1.0)
    closest = a + ab * t[:, None]
    return closest[int(np.argmin(np.linalg.norm(closest - p, axis=1)))]


def _guide_edges(mesh: bpy.types.Mesh, guides: Sequence[Guide], to_local: Matrix,
                 symmetry_x: bool) -> npt.NDArray[np.int32]:
    """
    Mesh edges (vertex index pairs) along the guides: nearest vertices joined by shortest paths.

    The path vertices are then moved onto the guide line in ``mesh`` (a working copy whose result
    is projected back onto the real surface), so the loop follows the guide rather than the
    zig-zag of the mesh edges near it.
    """
    co = positions(mesh)
    edges = edge_pairs(mesh)
    if len(edges) == 0:
        return np.zeros(0, dtype=np.int32)
    spacing = float(np.mean(np.linalg.norm(co[edges[:, 0]] - co[edges[:, 1]], axis=1)))
    tree = kdtree.KDTree(len(co))
    for i, p in enumerate(co.tolist()):
        tree.insert(p, i)
    tree.balance()
    adjacency = _adjacency(co, edges)
    result: set[tuple[int, int]] = set()
    ordered: list[tuple[int, int]] = []
    targets: dict[int, list[npt.NDArray[np.float64]]] = {}
    for guide in guides:
        polyline: list[Vector] = []
        mapped: list[tuple[int, int]] = []  # (vertex, index of its guide point)
        for point in _guide_points(guide, spacing):
            local = to_local @ point
            if symmetry_x:
                local.x = abs(local.x)
            polyline.append(local)
            _co, index, _dist = tree.find(xyz(local))
            if index is not None and (not mapped or mapped[-1][0] != index):
                mapped.append((index, len(polyline) - 1))
        line = np.array([xyz(p) for p in polyline], dtype=np.float64)
        for (a, i), (b, j) in itertools.pairwise(mapped):
            path = _shortest_path(adjacency, a, b)
            window = line[max(0, i - 1):min(len(line), j + 2)]
            for v in path:
                targets.setdefault(v, []).append(_closest_on_polyline(co[v], window))
            for u, v in itertools.pairwise(path):
                key = (min(u, v), max(u, v))
                if key not in result:
                    result.add(key)
                    ordered.append((u, v))  # Keep the guide's direction for the tangents.

    moved = co.copy()
    for v, points in targets.items():
        moved[v] = np.mean(points, axis=0)
    # Undo moves that would squeeze an edge to (almost) nothing.
    for v in targets:
        if any(np.linalg.norm(moved[v] - moved[n]) < 0.1 * spacing for n, _length in adjacency[v]):
            moved[v] = co[v]
    mesh.vertices.foreach_set("co", moved.reshape(-1))
    mesh.update()
    return np.array(ordered, dtype=np.int32).reshape(-1)


def _snap_seam_and_mirror(bm: bmesh.types.BMesh) -> None:
    """Put the open seam of a +X half exactly on x = 0, then mirror and weld it."""
    lengths = [e.calc_length() for e in bm.edges]
    tolerance = 0.25 * (sum(lengths) / len(lengths)) if lengths else 0.0
    for v in bm.verts:
        if v.is_boundary and abs(v.co.x) <= tolerance:
            v.co.x = 0.0
    geom = [*bm.verts, *bm.edges, *bm.faces]
    copy = bmesh.ops.duplicate(bm, geom=geom)["geom"]
    for element in copy:
        if isinstance(element, bmesh.types.BMVert):
            element.co.x = -element.co.x
    # A mirror image is inside out: turn its faces back (before welding replaces any of them).
    bmesh.ops.reverse_faces(bm, faces=[f for f in copy if isinstance(f, bmesh.types.BMFace)])
    seam = [v for v in bm.verts if v.co.x == 0.0]
    bmesh.ops.remove_doubles(bm, verts=seam, dist=1e-6)


def quad_remesh(
    obj: bpy.types.Object,
    target_faces: int,
    *,
    guides: Sequence[Guide] = (),
    density_group: str | None = None,
    density_ratio: float = 4.0,
    symmetry_x: bool = False,
    preserve_sharp: bool = False,
    preserve_boundary: bool = True,
    decimate_to: int = 200_000,
    seed: int = 0,
) -> bpy.types.Object:
    """
    Retopologize a mesh object into quads (QuadriFlow) as a new object ``<name>_retopo``.

    The source is not changed. Its evaluated mesh (modifiers applied) is remeshed in object
    space, and the result's vertices are projected back onto it. Re-running replaces the mesh of
    an existing ``<name>_retopo`` object.

    :param target_faces: Number of quads wanted in the whole result (it lands near it).
    :param guides: Lines the edge loops should follow (eyes, mouth, jaw, joints): curve objects,
        mesh objects that are one edge chain, or sequences of world-space points. They are
        projected to the nearest vertices and joined along the surface; a point list whose ends
        are about one step apart is closed into a loop.
    :param density_group: Vertex group of the source whose weights ask for more faces
        (weight 1) or fewer (weight 0); paint it with soft falloffs. This is a hint: QuadriFlow
        keeps a regular all-quad grid, which only bends so far, so expect about 1.3 to 1.6 times
        the faces per area at weight 1 compared with weight 0. For stronger differences remesh
        separate parts (head, body) with their own ``target_faces``.
    :param density_ratio: Requested faces per area at weight 1 over weight 0 (4 works best;
        higher ratios mostly lower the total).
    :param symmetry_x: Remesh the +X half and mirror it across the object's X axis, giving an
        exactly symmetric result (the source should be roughly symmetric).
    :param preserve_sharp: Keep edges sharper than 60 degrees as edge loops.
    :param preserve_boundary: Keep open boundaries as edge loops.
    :param decimate_to: Sources with more faces are decimated to this many first (speed); the
        projection still uses the full surface.
    :param seed: QuadriFlow's random seed; another seed gives another valid layout.
    :raises TypeError: If ``obj`` is not a mesh object.
    :raises ValueError: For bad arguments, or when the mesh cannot be remeshed (non-manifold).
    :raises RuntimeError: When QuadriFlow fails (try another seed or face count).
    """
    mesh_object(obj, "the source")
    if target_faces <= 0:
        raise ValueError(f"target_faces must be positive, not {target_faces}")
    if not 1.0 <= density_ratio <= 256.0:
        raise ValueError(f"density_ratio must be between 1 and 256, not {density_ratio}")
    group_index = None
    if density_group is not None:
        group = obj.vertex_groups.get(density_group)
        if group is None:
            names = ", ".join(g.name for g in obj.vertex_groups) or "none"
            raise ValueError(f"{obj.name!r} has no vertex group {density_group!r} (groups: {names})")
        group_index = group.index
    if decimate_to < 1000:
        raise ValueError(f"decimate_to must be at least 1000, not {decimate_to}")

    work = _evaluated_copy(obj)
    try:
        if len(work.polygons) > decimate_to:
            decimated = _decimated(work, decimate_to)
            bpy.data.meshes.remove(work)
            work = decimated
        bm = bmesh.new()
        try:
            bm.from_mesh(work)
            _clean(bm, symmetry_x)
            if not bm.faces:
                raise ValueError(f"{obj.name!r} has no faces to remesh"
                                 + (" on the +X side" if symmetry_x else ""))
            density = None if group_index is None else _density(bm, group_index, density_ratio)
            bm.to_mesh(work)
        finally:
            bm.free()

        guide_edges = _guide_edges(work, guides, obj.matrix_world.inverted(), symmetry_x) if guides else None
        wanted = max(1, target_faces // 2) if symmetry_x else target_faces

        def run(target: int) -> dict[str, Any]:
            return _agent.quad_remesh(work, target, guide_edges=guide_edges, density=density,
                                      preserve_sharp=preserve_sharp,
                                      preserve_boundary=preserve_boundary or symmetry_x, seed=seed)

        remeshed = run(wanted)
        got = len(remeshed["mesh"].polygons)
        if density is not None and abs(got / wanted - 1.0) > _COUNT_TOLERANCE:
            # Density weights can pull the count away from the target; one corrected run,
            # keeping the first result if QuadriFlow fails on the new target.
            try:
                corrected = run(max(1, round(wanted * wanted / max(got, 1))))
            except RuntimeError:
                corrected = None
            if corrected is not None:
                bpy.data.meshes.remove(remeshed["mesh"])
                remeshed = corrected
    finally:
        bpy.data.meshes.remove(work)

    mesh: bpy.types.Mesh = remeshed["mesh"]
    try:
        mesh.name = f"{obj.name}_retopo"
        _project_mesh(mesh, obj, Matrix.Identity(4))
        _unfold(mesh, obj)
        if symmetry_x:
            bm = bmesh.new()
            try:
                bm.from_mesh(mesh)
                _snap_seam_and_mirror(bm)
                bm.to_mesh(mesh)
            finally:
                bm.free()
        _transfer_materials(mesh, obj)
        result = result_object(obj, mesh, "_retopo")
    except BaseException:
        if mesh.users == 0:
            bpy.data.meshes.remove(mesh)
        raise
    if guide_edges is not None and len(guide_edges) > 0:
        requested = len(guide_edges) // 2
        applied: int = remeshed["guide_edges_applied"]
        if applied < requested:
            warnings.warn(f"{requested - applied} of {requested} guide edges were not used",
                          stacklevel=2)
    return result


def simplify(obj: bpy.types.Object, target_faces: int) -> bpy.types.Object:
    """
    A mesh object with fewer faces, as a new object ``<name>_retopo``: triangles, by collapsing edges (Blender's
    Decimate), where ``quad_remesh`` cannot make quads. It bends less well than quads, and has no edge loops.

    The source is not changed. The new mesh has its materials, but not its UV maps: ``agent.uv.unwrap`` it.

    :param target_faces: As for ``quad_remesh``, the number of quads wanted: it gets twice as many triangles.
    :raises TypeError: If ``obj`` is not a mesh object.
    :raises ValueError: For a bad ``target_faces``, or a mesh without faces.
    """
    mesh_object(obj, "the source")
    if target_faces <= 0:
        raise ValueError(f"target_faces must be positive, not {target_faces}")
    work = _evaluated_copy(obj)
    try:
        bm = bmesh.new()
        try:
            bm.from_mesh(work)
            _clean(bm, symmetry_x=False)
            if not bm.faces:
                raise ValueError(f"{obj.name!r} has no faces to simplify")
            bmesh.ops.triangulate(bm, faces=list(bm.faces))
            bm.to_mesh(work)
        finally:
            bm.free()
        mesh = _decimated(work, 2 * target_faces)
    finally:
        bpy.data.meshes.remove(work)
    mesh.name = f"{obj.name}_retopo"
    for layer in list(mesh.uv_layers):
        mesh.uv_layers.remove(layer)
    try:
        return result_object(obj, mesh, "_retopo")
    except BaseException:
        if mesh.users == 0:
            bpy.data.meshes.remove(mesh)
        raise


def _transfer_materials(mesh: bpy.types.Mesh, source: bpy.types.Object) -> None:
    """Give ``mesh`` (in ``source``'s object space) the source's materials, each face the
    material of the nearest source face."""
    source_mesh = mesh_object(source, "the source")
    for material in source_mesh.materials:
        mesh.materials.append(material)
    if len(source_mesh.materials) < 2:
        return
    depsgraph = bpy.context.evaluated_depsgraph_get()
    evaluated = source.evaluated_get(depsgraph)
    evaluated_mesh = evaluated.to_mesh()
    assert evaluated_mesh is not None
    try:
        indices = np.zeros(len(evaluated_mesh.polygons), dtype=np.int32)
        evaluated_mesh.polygons.foreach_get("material_index", indices)
        centers = np.zeros(len(mesh.polygons) * 3, dtype=np.float64)
        mesh.polygons.foreach_get("center", centers)
        if len(indices):
            surface = Surface.of(evaluated_mesh)
            nearest = surface.faces[surface.nearest(centers.reshape(-1, 3)).triangle]
            mesh.polygons.foreach_set("material_index", indices[nearest])
    finally:
        evaluated.to_mesh_clear()


def _project_mesh(mesh: bpy.types.Mesh, target: bpy.types.Object, to_target: Matrix,
                            offset: float = 0.0) -> None:
    """
    Move ``mesh``'s vertices to the nearest points of ``target``'s evaluated surface. With shape
    keys, the reference key is projected and every key moves with it, keeping its shape.

    :param to_target: Maps ``mesh`` coordinates into ``target``'s object space.
    :param offset: Distance along the surface normal, in ``target``'s object space.
    """
    depsgraph = bpy.context.evaluated_depsgraph_get()
    surface = Surface.evaluated(target, depsgraph)
    if surface is None:
        return
    keys = mesh.shape_keys
    if keys is not None:
        # In Object mode the shape comes from the key blocks: mesh.vertices alone is not shown.
        rest = np.zeros(len(mesh.vertices) * 3, dtype=np.float64)
        keys.reference_key.data.foreach_get("co", rest)
        co = rest.reshape(-1, 3)
    else:
        co = positions(mesh)
    before = co
    there, back = np.array(to_target), np.array(to_target.inverted())
    hits = surface.nearest(co @ there[:3, :3].T + there[:3, 3])
    co = (hits.location + surface.normals(hits.triangle) * offset) @ back[:3, :3].T + back[:3, 3]
    mesh.vertices.foreach_set("co", co.reshape(-1))
    if keys is not None:
        delta = co - before
        for block in keys.key_blocks:
            shape = np.zeros(len(block.data) * 3, dtype=np.float64)
            block.data.foreach_get("co", shape)
            block.data.foreach_set("co", (shape.reshape(-1, 3) + delta).reshape(-1))
    mesh.update()


def _unfold(mesh: bpy.types.Mesh, source: bpy.types.Object, rounds: int = 48) -> None:
    """
    Turn back the few faces that QuadriFlow's layout folds over their neighbours, so that they face
    into the shape: their corners go to the middle of the vertices round them, on ``source``'s surface,
    and with every few rounds those of more faces round them do. A vertex of an open boundary goes to
    the middle of the two beside it there.
    """
    surface = Surface.evaluated(source, bpy.context.evaluated_depsgraph_get())
    count = len(mesh.vertices)
    if surface is None or not count:
        return
    edges = edge_pairs(mesh)
    corners = np.zeros(len(mesh.loops), dtype=np.int32)
    mesh.loops.foreach_get("vertex_index", corners)
    totals = np.zeros(len(mesh.polygons), dtype=np.int32)
    mesh.polygons.foreach_get("loop_total", totals)
    face_of = np.repeat(np.arange(len(totals)), totals)
    loop_edges = np.zeros(len(mesh.loops), dtype=np.int32)
    mesh.loops.foreach_get("edge_index", loop_edges)
    border = np.bincount(loop_edges, minlength=len(edges)) == 1
    on_border = np.zeros(count, dtype=np.bool_)
    on_border[edges[border].ravel()] = True
    pulls = edges[border | ~on_border[edges].any(axis=1)]
    inward = edges[~border & on_border[edges].any(axis=1)]  # these pull only their inner end

    def folded() -> npt.NDArray[np.bool_]:
        normals, centers = (np.zeros(3 * len(totals), dtype=np.float64) for _ in range(2))
        mesh.polygons.foreach_get("normal", normals)
        mesh.polygons.foreach_get("center", centers)
        there = surface.normals(surface.nearest(centers.reshape(-1, 3)).triangle)
        return np.einsum("ij,ij->i", normals.reshape(-1, 3), there) <= 0.0

    first = best = positions(mesh)
    bad = folded()
    least = start = int(bad.sum())
    if not start:
        return
    to = np.concatenate([pulls[:, 0], pulls[:, 1], *(inward[~on_border[inward[:, k]], k] for k in (0, 1))])
    by = np.concatenate([pulls[:, 1], pulls[:, 0], *(inward[~on_border[inward[:, k]], 1 - k] for k in (0, 1))])
    around = np.bincount(to, minlength=count)
    for turn in range(rounds):
        if not least:
            break
        moved = np.zeros(count, dtype=np.bool_)
        moved[corners[bad[face_of]]] = True
        for _ in range(1 + turn // 8):  # and those next to them, to make room
            moved[edges[moved[edges].any(axis=1)].ravel()] = True
        moved &= around > 0
        co = positions(mesh)
        for _ in range(1 + turn // 8):
            middle = np.zeros_like(co)
            np.add.at(middle, to, co[by])
            co[moved] = surface.nearest(middle[moved] / around[moved][:, None]).location
        mesh.vertices.foreach_set("co", co.reshape(-1))
        mesh.update()
        bad = folded()
        if int(bad.sum()) < least:
            least, best = int(bad.sum()), co
    mesh.vertices.foreach_set("co", (best if least < start else first).reshape(-1))
    mesh.update()


def project_to_surface(obj: bpy.types.Object, target: bpy.types.Object, *, offset: float = 0.0) -> None:
    """
    Move a mesh object's vertices onto the nearest points of another object's surface.

    Works in world space, so the two objects may be placed and scaled differently. On a mesh
    with shape keys, the reference (Basis) shape is projected and every key moves by the same
    amount per vertex, so each keeps its shape relative to the Basis.

    :param target: Any object with a surface (mesh, or curve/text with geometry); its evaluated
        shape is used.
    :param offset: World-space distance to keep above the surface, along its normal (negative
        goes inside).
    :raises TypeError: If ``obj`` is not a mesh object.
    :raises ValueError: If ``obj`` is in Edit mode or is ``target``.
    """
    mesh = mesh_object(obj, "the object")
    if obj.mode == 'EDIT':
        raise ValueError(f"{obj.name!r} is in Edit mode, whose changes live in a separate copy; "
                         "switch to Object mode first")
    if obj == target:
        raise ValueError("cannot project an object onto itself")
    to_target = target.matrix_world.inverted() @ obj.matrix_world
    det = abs(target.matrix_world.to_3x3().determinant())
    if det < 1e-18:
        raise ValueError(f"{target.name!r} has zero scale on some axis")
    _project_mesh(mesh, target, to_target, offset / det ** (1.0 / 3.0))
