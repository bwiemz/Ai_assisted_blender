# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
The surface and topology polish operators, registered in ``OPERATORS`` on import. Each works on
one part and leaves every corner of the other parts as it was: its position, custom normal and
UV.

- ``bevel_hard_edges``: chamfers (``agent.hardsurface.chamfer``, named ``polish.<part>``) the
  part's edges bent at least ``angle`` whose ends are both its own (on no other part's face). A
  non-destructive Bevel modifier, which a later call on the part replaces.
- ``transfer_normal_cage``: custom normals from a proxy shape fitted to the part
  (``agent.normals.from_proxy``), on its own vertices.
- ``recalc_weighted_normals``: face-weighted custom normals (a Weighted Normal modifier's, as
  ``agent.hardsurface.weighted_normals`` sets up), on its own vertices.
- ``fix_normals``: turns the part's faces outward, wound as their neighbours are.
- ``weld_seams``: merges each of the part's own vertices into the nearest vertex within
  ``distance``, another part's first (so a split seam closes onto the other part, which stays).
- ``fill_holes``: fills the part's open boundary loops of up to ``max_sides`` edges (those over 4
  sides triangulated).
- ``place_seams``: cuts the part's seams again (``agent.uv.auto_seams``) where the whole model
  hides them, and lays its new islands into the UV map's free room at the rest of the asset's
  texel density (down to half of it); with no room it refuses, changing nothing: other parts'
  islands never move, as a texture may be painted through them. (In a UV map it makes, the
  mesh having none, every island is packed instead: no one's islands are there yet.)
- ``bake_masks``: writes the point attributes ``mask_curvature`` (0.5 flat, towards 1 on convex
  edges, towards 0 in concave ones), ``mask_cavity`` (towards 1 deep in a recess) and ``mask_ao``
  (1 open), each 0 to 1.
- ``clean_part_topology``: ``weld_seams``, ``fill_holes``, ``fix_normals``, ``place_seams`` and
  ``bake_masks`` in turn, as one transaction; a step with nothing to do is passed over, and so
  is ``place_seams`` with no room (the part keeps its seams and UVs).

The shading operators shade the part smooth (a flat face shows no custom normal), marking sharp
the edges where one of its flat faces met another part's, and its own hard edges between flat faces,
so the creases there stay.
"""

from __future__ import annotations

__all__ = ()

import contextlib
import math
import zlib
from collections.abc import Mapping
from typing import Any, cast

import bmesh
import bpy
import numpy as np
import numpy.typing as npt
from mathutils import kdtree

from ..hardsurface import chamfer
from ..modstack import edits as stack_edits
from ..modstack import remove as stack_remove
from ..modstack import tag as stack_tag
from ..normals import from_proxy
from ..parts import GROUP_PREFIX, PART_ATTRIBUTE
from ..uv import auto_seams, pack
from ..uv import islands as uv_islands
from ..uv import visibility as uv_visibility
from ._core import Operator, Param, Region, register
from ._masks import ao, concavity, mean_curvature, vertex_normals

Floats = npt.NDArray[np.float64]
Ints = npt.NDArray[np.int64]
Bools = npt.NDArray[np.bool_]

#: The point attributes ``bake_masks`` writes.
_MASKS = ("mask_curvature", "mask_cavity", "mask_ao")
#: Mean curvature times the mean edge length that reads 0 or 1 in ``mask_curvature``: about what
#: a 90 degree edge measures.
_TURN = 1.0
#: The concavity that reads 1 in ``mask_cavity``: neighbours rising at 30 degrees on average.
_DEEP = 0.5
#: How far apart two flat faces of a part turn, in degrees, for the edge between them to be one it is meant to
#: have: it stays sharp when the part is shaded smooth. What ``agent.defects`` takes for a hard edge.
_HARD_DEGREES = 40.0
#: hardsurface.chamfer's longest name.
_CHAMFER_NAME = 32
#: The temporary vertex group of a part's own vertices.
_OWN_GROUP = "agent_polish_own"
#: The cells along each side of the grid that finds free room in the UV square.
_GRID = 512
#: Room left around each island: 8 pixels of a 2048 texture, in grid cells.
_MARGIN = 2
#: The shares of the asset's texel density at which ``place_seams`` tries to fit the part's islands.
_SHRINK = (1.0, 0.9, 0.8, 0.7, 0.6, 0.5)


# ---------------------------------------------------------------------------------------------
# Shared


def _own(region: Region, op: str) -> Bools:
    """The part's own vertices (on none of another part's faces), else an error."""
    if not region.movable.any():
        raise ValueError(f"{op}: every vertex of part {region.part!r} is shared with another part's faces, so it has "
                         "none of its own to change")
    return region.movable


def _floats(prop: str, collection: Any, width: int) -> Floats:
    found = np.zeros(len(collection) * width)
    collection.foreach_get(prop, found)
    return found.reshape(-1, width) if width > 1 else found


def _bools(mesh: bpy.types.Mesh, name: str, domain: str, count: int) -> Bools:
    """The bool attribute ``name`` on ``domain`` (all False when ``mesh`` has none)."""
    found = np.zeros(count, dtype=np.bool_)
    attribute = mesh.attributes.get(name)
    if attribute is not None and attribute.domain == domain and attribute.data_type == 'BOOLEAN':
        cast(Any, attribute).data.foreach_get("value", found)
    return found


def _set_bools(mesh: bpy.types.Mesh, name: str, domain: str, values: Bools) -> None:
    found = mesh.attributes.get(name)
    if found is not None and (found.domain != domain or found.data_type != 'BOOLEAN'):
        mesh.attributes.remove(found)
        found = None
    attribute: Any = found if found is not None else cast(Any, mesh.attributes).new(name, 'BOOLEAN', domain)
    attribute.data.foreach_set("value", values)


def _edges_of(region: Region, corners: Bools) -> Bools:
    """The edges of the faces of ``corners``."""
    found = np.zeros(len(region.edges), dtype=np.bool_)
    found[region.corner_edges[corners]] = True
    return found


def _part_id(region: Region) -> int:
    ids = np.zeros(len(region.mesh.polygons), dtype=np.int32)
    cast(Any, region.mesh.attributes[PART_ATTRIBUTE]).data.foreach_get("value", ids)
    return int(ids[region.faces[0]])


# ---------------------------------------------------------------------------------------------
# Shading


def _corner_normals(mesh: bpy.types.Mesh) -> Floats:
    return _floats("vector", mesh.corner_normals, 3)


def _shade_smooth(region: Region) -> None:
    """
    Shade the part's faces smooth, first marking sharp each edge between one of its flat faces
    and another part's face (the crease there stays, and the other part's corners keep their
    normals), and each edge beside one of its flat faces where the part bends hard.
    """
    mesh = region.mesh
    flat = _bools(mesh, "sharp_face", 'FACE', len(mesh.polygons))
    flat_part = flat & region.in_part
    if not flat_part.any():
        return
    crease = _edges_of(region, flat_part[region.corner_faces]) & _edges_of(region, ~region.in_part[region.corner_faces])
    normal = _floats("normal", mesh.polygons, 3)
    edges, first, second = region.edge_faces()
    hard = np.einsum("ij,ij->i", normal[first], normal[second]) < math.cos(math.radians(_HARD_DEGREES))
    crease[edges[hard & (flat_part[first] | flat_part[second])]] = True
    if crease.any():
        _set_bools(mesh, "sharp_edge", 'EDGE', _bools(mesh, "sharp_edge", 'EDGE', len(mesh.edges)) | crease)
    flat[region.in_part] = False
    _set_bools(mesh, "sharp_face", 'FACE', flat)
    mesh.update()


def _cage(obj: bpy.types.Object, region: Region, params: Mapping[str, Any]) -> None:
    own = _own(region, "transfer_normal_cage")
    _shade_smooth(region)
    group = obj.vertex_groups.new(name=_OWN_GROUP)
    try:
        group.add(np.flatnonzero(own).tolist(), 1.0, 'REPLACE')
        _ = from_proxy(obj, str(params["proxy"]), mask_group=group.name, strength=float(params["strength"]))
    finally:
        obj.vertex_groups.remove(group)


def _weighted_corner_normals(mesh: bpy.types.Mesh, weight: int, threshold: float) -> Floats:
    """The corner normals a Weighted Normal modifier (face area, keeping sharp edges, using face
    strengths) gives ``mesh``, measured on a copy."""
    scene = bpy.context.scene
    assert scene is not None
    copy = mesh.copy()
    assert copy is not None
    temp = bpy.data.objects.new("agent_polish_weighted", copy)
    try:
        scene.collection.objects.link(temp)
        modifier = cast(bpy.types.WeightedNormalModifier, temp.modifiers.new("WeightedNormals", 'WEIGHTED_NORMAL'))
        modifier.mode = 'FACE_AREA'
        modifier.weight = weight
        modifier.thresh = threshold
        modifier.keep_sharp = True
        modifier.use_face_influence = True
        held = temp.evaluated_get(bpy.context.evaluated_depsgraph_get())
        evaluated = held.to_mesh()
        assert evaluated is not None
        try:
            found = _corner_normals(evaluated)
        finally:
            held.to_mesh_clear()
    finally:
        bpy.data.objects.remove(temp)
        bpy.data.meshes.remove(copy)
    if len(found) != len(mesh.loops):  # a Weighted Normal modifier keeps the faces as they are
        raise RuntimeError(f"the weighted normals came back for {len(found)} corners, not {len(mesh.loops)}")
    return found


def _weighted(obj: bpy.types.Object, region: Region, params: Mapping[str, Any]) -> None:
    _ = obj
    own = _own(region, "recalc_weighted_normals")
    mesh = region.mesh
    _shade_smooth(region)
    before = _corner_normals(mesh)
    weighted = _weighted_corner_normals(mesh, int(params["weight"]), float(params["threshold"]))
    ours = own[region.corner_verts]
    before[ours] = weighted[ours]
    mesh.normals_split_custom_set(before.tolist())
    mesh.update()


# ---------------------------------------------------------------------------------------------
# Chamfers


def _chamfer_name(part: str) -> str:
    """``polish.<part>``, shortened with a checksum past hardsurface's longest chamfer name."""
    name = f"polish.{part}"
    return name if len(name) <= _CHAMFER_NAME else f"polish.{part[:16]}.{zlib.crc32(part.encode()):08x}"


def _bevel(obj: bpy.types.Object, region: Region, params: Mapping[str, Any]) -> None:
    own = _own(region, "bevel_hard_edges")
    name = _chamfer_name(region.part)
    if any(edit["name"] == f"{name}.edges" for edit in stack_edits(obj)):
        stack_remove(obj, f"{name}.edges")
    if obj.modifiers.get(name) is not None:
        stack_remove(obj, name)
    edges = np.flatnonzero(own[region.edges].all(axis=1))
    if not len(edges):
        raise ValueError(f"bevel_hard_edges: part {region.part!r} has no edge with both ends its own to chamfer")
    _ = stack_tag(obj, name, domain="EDGE", indices=edges.tolist())
    scale = obj.matrix_world.to_scale()
    world = (abs(scale.x) + abs(scale.y) + abs(scale.z)) / 3.0  # chamfer refuses a scale not the same on every axis
    angle = float(params["angle"])
    made = chamfer(obj, edges={"and": [{"tag": name}, {"edge_angle": angle}]},
                   width=float(params["width"]) * region.size * world, segments=int(params["segments"]), name=name)
    if made["edges"] == 0:
        raise ValueError(f"bevel_hard_edges: no edge of part {region.part!r} with both ends its own is bent "
                         f"{angle:g} degrees or more")


# ---------------------------------------------------------------------------------------------
# Topology


def _corner_verts(mesh: bpy.types.Mesh) -> npt.NDArray[np.int32]:
    found = np.zeros(len(mesh.loops), dtype=np.int32)
    mesh.loops.foreach_get("vertex_index", found)
    return found


def _keep_custom_normals(mesh: bpy.types.Mesh, shown: Floats, verts: npt.NDArray[np.int32],
                         turned: list[int]) -> None:
    """
    Set the custom normals the corners showed before ``_fix_normals`` (``shown``, ``verts``: by
    corner then), matched again by face and vertex; a turned face's corners keep theirs on its
    outer side. The round trip through bmesh turns a custom normal with its face, so one set
    pointing out while the face was inside out would point in now.
    """
    sizes = np.zeros(len(mesh.polygons), dtype=np.int32)
    mesh.polygons.foreach_get("loop_total", sizes)
    face_of = np.repeat(np.arange(len(sizes)), sizes)
    values = np.empty_like(shown)
    values[np.lexsort((_corner_verts(mesh), face_of))] = shown[np.lexsort((verts, face_of))]
    facing = _floats("normal", mesh.polygons, 3)
    corners = np.flatnonzero(np.isin(face_of, turned))
    inward = (values[corners] * facing[face_of[corners]]).sum(axis=1) < 0.0
    values[corners[inward]] *= -1.0
    mesh.normals_split_custom_set(values.tolist())


def _fix_normals(region: Region) -> int:
    """Turn the part's faces outward (recalculated over everything joined to them); how many turned."""
    shown = _corner_normals(region.mesh) if region.mesh.has_custom_normals else None
    verts = _corner_verts(region.mesh)
    bm = bmesh.new()
    try:
        bm.from_mesh(region.mesh)
        bm.faces.ensure_lookup_table()
        joined: set[int] = set(region.faces.tolist())
        todo = list(joined)
        while todo:
            for edge in bm.faces[todo.pop()].edges:
                for face in edge.link_faces:
                    if face.index not in joined:
                        joined.add(face.index)
                        todo.append(face.index)
        faces = [bm.faces[i] for i in sorted(joined)]
        before = {face.index: [v.index for v in face.verts] for face in faces}
        _ = bmesh.ops.recalc_face_normals(bm, faces=faces)

        def turned(face: bmesh.types.BMFace) -> bool:
            was, now = before[face.index], [v.index for v in face.verts]
            return now[(now.index(was[0]) + 1) % len(now)] != was[1]

        flipped = [face for face in faces if turned(face)]
        outside = [face for face in flipped if not region.in_part[face.index]]
        if outside:  # the rest stays as it is, inside out or not
            _ = bmesh.ops.reverse_faces(bm, faces=outside, flip_multires=True)
        count = len(flipped) - len(outside)
        if count:
            ours = [face.index for face in flipped if region.in_part[face.index]]
            bm.to_mesh(region.mesh)
            region.mesh.update()
            if shown is not None:
                _keep_custom_normals(region.mesh, shown, verts, ours)
        return count
    finally:
        bm.free()


def _fix(obj: bpy.types.Object, region: Region, params: Mapping[str, Any]) -> None:
    _ = obj, params
    if not _fix_normals(region):
        raise ValueError(f"fix_normals: every face of part {region.part!r} faces outward already, wound as its "
                         "neighbours are")


def _weld_seams(obj: bpy.types.Object, region: Region, distance: float) -> int:
    """
    Merge each of the part's own vertices within ``distance`` of another part's onto the nearest
    such (it stays put); then, in index order, each own vertex left takes in the own vertices
    left within ``distance`` of it, as Merge by Distance does: a merged vertex takes in no other,
    so none moves further than ``distance``. How many merged.
    """
    own = region.movable
    used = np.zeros(len(region.co), dtype=np.bool_)
    used[region.corner_verts] = True
    candidates = np.flatnonzero(used)
    tree = kdtree.KDTree(len(candidates))
    for vertex in candidates.tolist():
        tree.insert(region.co[vertex].tolist(), vertex)
    tree.balance()
    near = {vertex: sorted((dist, int(index)) for _co, index, dist in tree.find_range(region.co[vertex].tolist(), distance)
                           if index != vertex)
            for vertex in np.flatnonzero(own & used).tolist()}
    targets: dict[int, int] = {}
    for vertex, found in near.items():
        fixed = [other for _dist, other in found if not own[other]]
        if fixed:
            targets[vertex] = fixed[0]
    for vertex in sorted(near):
        if vertex in targets:
            continue
        for _dist, other in near[vertex]:
            if own[other] and other not in targets:
                targets[other] = vertex
    if not targets:
        return 0
    bm = bmesh.new()
    try:
        bm.from_mesh(region.mesh)
        bm.verts.ensure_lookup_table()
        group = obj.vertex_groups.get(GROUP_PREFIX + region.part)
        if group is not None:  # the other part's vertices the part now uses join its group
            deform = bm.verts.layers.deform.verify()
            for target in {t for t in targets.values() if not own[t]}:
                bm.verts[target][deform][group.index] = 1.0
        _ = bmesh.ops.weld_verts(bm, targetmap={bm.verts[v]: bm.verts[t] for v, t in targets.items()})
        bm.to_mesh(region.mesh)
    finally:
        bm.free()
    region.mesh.update()
    return len(targets)


def _weld(obj: bpy.types.Object, region: Region, params: Mapping[str, Any]) -> None:
    distance = float(params["distance"])
    if not _weld_seams(obj, region, distance):
        raise ValueError(f"weld_seams: no vertex of part {region.part!r} of its own is within {distance:g} of another")


def _fill_holes(region: Region, max_sides: int) -> int:
    """Fill the part's open boundary loops of up to ``max_sides`` edges; how many."""
    bm = bmesh.new()
    try:
        bm.from_mesh(region.mesh)
        bm.faces.ensure_lookup_table()
        edges = [edge for edge in bm.edges if edge.is_boundary and region.in_part[edge.link_faces[0].index]]
        made = cast(list[bmesh.types.BMFace], bmesh.ops.holes_fill(bm, edges=edges, sides=max_sides)["faces"])
        if not made:
            return 0
        layer = bm.faces.layers.int[PART_ATTRIBUTE]
        part = _part_id(region)
        for face in made:
            face[layer] = part
        large = [face for face in made if len(face.verts) > 4]
        if large:
            _ = bmesh.ops.triangulate(bm, faces=large, quad_method='BEAUTY', ngon_method='BEAUTY')
        bm.to_mesh(region.mesh)
    finally:
        bm.free()
    region.mesh.update()
    return len(made)


def _fill(obj: bpy.types.Object, region: Region, params: Mapping[str, Any]) -> None:
    _ = obj
    sides = int(params["max_sides"])
    if not _fill_holes(region, sides):
        raise ValueError(f"fill_holes: part {region.part!r} has no open boundary loop of {sides} edges or fewer")


# ---------------------------------------------------------------------------------------------
# Seams and UVs


def _piece(obj: bpy.types.Object, region: Region) -> tuple[bpy.types.Object, Ints, Ints]:
    """A temporary object of the part's faces alone, placed as ``obj`` is, with each of its edges'
    and faces' index in ``obj``'s mesh."""
    bm = bmesh.new()
    try:
        bm.from_mesh(region.mesh)
        edge_layer = bm.edges.layers.int.new("agent_polish_edge")
        face_layer = bm.faces.layers.int.new("agent_polish_face")
        for edge in bm.edges:
            edge[edge_layer] = edge.index
        for face in bm.faces:
            face[face_layer] = face.index
        bm.faces.ensure_lookup_table()
        _ = bmesh.ops.delete(bm, geom=[f for f in bm.faces if not region.in_part[f.index]], context='FACES')
        _ = bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context='VERTS')
        mesh = bpy.data.meshes.new("agent_polish_piece")
        bm.to_mesh(mesh)
    finally:
        bm.free()
    edge_of = np.zeros(len(mesh.edges), dtype=np.int64)
    cast(Any, mesh.attributes["agent_polish_edge"]).data.foreach_get("value", edge_of)
    face_of = np.zeros(len(mesh.polygons), dtype=np.int64)
    cast(Any, mesh.attributes["agent_polish_face"]).data.foreach_get("value", face_of)
    piece = bpy.data.objects.new("agent_polish_piece", mesh)
    scene = bpy.context.scene
    assert scene is not None
    scene.collection.objects.link(piece)
    piece.matrix_world = obj.matrix_world.copy()
    return piece, edge_of, face_of


def _uvs(mesh: bpy.types.Mesh, name: str) -> Floats:
    return _floats("vector", mesh.uv_layers[name].uv, 2)


def _face_areas(region: Region, uvs: Floats) -> tuple[Floats, Floats]:
    """Each face's UV area and world area."""
    starts = np.r_[0, np.cumsum(region.face_sizes)[:-1]]
    nxt = np.arange(len(region.corner_faces)) + 1
    ends = starts + region.face_sizes
    nxt[ends - 1] = starts
    cross = uvs[:, 0] * uvs[nxt, 1] - uvs[nxt, 0] * uvs[:, 1]
    uv_area = np.abs(np.add.reduceat(cross, starts)) * 0.5 if len(starts) else np.zeros(0)
    matrix = np.array(region.obj.matrix_world, dtype=np.float64)
    world = region.co @ matrix[:3, :3].T
    tri_area = 0.5 * np.linalg.norm(np.cross(world[region.tris[:, 1]] - world[region.tris[:, 0]],
                                             world[region.tris[:, 2]] - world[region.tris[:, 0]]), axis=1)
    return uv_area, np.bincount(region.tri_faces, weights=tri_area, minlength=len(region.face_sizes))


def _occupied(uvs: Floats, region: Region, faces: Bools) -> Ints:
    """Grid cells (rows v, columns u) covered by the UV bounding boxes of ``faces``, grown by the margin."""
    grid = np.zeros((_GRID + 1, _GRID + 1), dtype=np.int64)
    if faces.any():
        starts = np.r_[0, np.cumsum(region.face_sizes)[:-1]]
        low = np.minimum.reduceat(uvs, starts)[faces]
        high = np.maximum.reduceat(uvs, starts)[faces]
        lo = np.clip(np.floor(low * _GRID).astype(np.int64) - _MARGIN, 0, _GRID)
        hi = np.clip(np.ceil(high * _GRID).astype(np.int64) + _MARGIN, 0, _GRID)
        keep = (hi > lo).all(axis=1)
        lo, hi = lo[keep], hi[keep]
        np.add.at(grid, (lo[:, 1], lo[:, 0]), 1)
        np.add.at(grid, (lo[:, 1], hi[:, 0]), -1)
        np.add.at(grid, (hi[:, 1], lo[:, 0]), -1)
        np.add.at(grid, (hi[:, 1], hi[:, 0]), 1)
    return (grid.cumsum(axis=0).cumsum(axis=1)[:_GRID, :_GRID] > 0).astype(np.int64)


def _first_free(taken: Ints, width: int, height: int) -> tuple[int, int] | None:
    """The lowest, then leftmost, free ``width`` x ``height`` cells of ``taken``: (row, column)."""
    if width > _GRID or height > _GRID:
        return None
    total = np.zeros((_GRID + 1, _GRID + 1), dtype=np.int64)
    total[1:, 1:] = taken.cumsum(axis=0).cumsum(axis=1)
    window = total[height:, width:] - total[:-height, width:] - total[height:, :-width] + total[:-height, :-width]
    free = np.argwhere(window == 0)
    return (int(free[0, 0]), int(free[0, 1])) if len(free) else None


def _lay_out(shapes: list[Floats], taken: Ints) -> list[Floats] | None:
    """
    Each island's points (already at their size) moved, and turned a quarter where that fits
    better, into free cells of ``taken``; None when one does not fit.
    """
    taken = taken.copy()
    placed: list[Floats | None] = [None] * len(shapes)
    order = sorted(range(len(shapes)), key=lambda i: -float(np.ptp(shapes[i], axis=0).max()) if len(shapes[i]) else 0.0)
    for index in order:
        points = shapes[index]
        found = None
        for turned in (points, np.stack([points[:, 1], -points[:, 0]], axis=1)):
            local = turned - turned.min(axis=0)
            cells = np.ceil(local.max(axis=0) * _GRID).astype(np.int64) + _MARGIN
            spot = _first_free(taken, max(int(cells[0]), 1), max(int(cells[1]), 1))
            if spot is not None:
                found = (spot, local, cells)
                break
        if found is None:
            return None
        (row, column), local, cells = found
        taken[row:row + int(cells[1]), column:column + int(cells[0])] = 1
        placed[index] = local + np.array([column, row], dtype=np.float64) / _GRID
    return [p for p in placed if p is not None]


class _NoRoom(ValueError):
    """``place_seams`` found no free room in the UV map for the part's islands; it changed nothing."""


def _place_seams(obj: bpy.types.Object, region: Region, params: Mapping[str, Any]) -> None:
    mesh = region.mesh
    uv_map = mesh.uv_layers.active.name if mesh.uv_layers.active is not None else "UVMap"
    seen = uv_visibility(obj)
    piece, edge_of, face_of = _piece(obj, region)
    piece_mesh = cast(bpy.types.Mesh, piece.data)
    try:
        _ = auto_seams(piece, max_stretch=float(params["max_stretch"]), hard_angle=float(params["hard_angle"]),
                       hide=params["hide"] == "ON", uv_map=uv_map, visibility=seen[edge_of])
        cut = np.zeros(len(piece_mesh.edges), dtype=np.bool_)
        piece_mesh.edges.foreach_get("use_seam", cut)
        piece_uvs = _uvs(piece_mesh, uv_map)
        islands = [(island.corners, island.uv_area, island.area_3d) for island in uv_islands(piece, uv_map)]
        piece_starts = np.zeros(len(piece_mesh.polygons), dtype=np.int64)
        piece_mesh.polygons.foreach_get("loop_start", piece_starts)
        piece_sizes = np.zeros(len(piece_mesh.polygons), dtype=np.int64)
        piece_mesh.polygons.foreach_get("loop_total", piece_sizes)
    finally:
        bpy.data.objects.remove(piece)
        bpy.data.meshes.remove(piece_mesh)

    # Each corner of the piece is one of obj's: the same face, the same place in it.
    starts = np.r_[0, np.cumsum(region.face_sizes)[:-1]]
    offset = np.arange(len(piece_uvs)) - np.repeat(piece_starts, piece_sizes)
    corner_of = starts[np.repeat(face_of, piece_sizes)] + offset
    made = mesh.uv_layers.get(uv_map) is None  # Blender starts it a square per face: no islands of anyone's yet
    if made:
        _ = mesh.uv_layers.new(name=uv_map)
    uvs = _uvs(mesh, uv_map)
    repack = False
    uv_area, world_area = _face_areas(region, uvs)
    rest = ~region.in_part & (uv_area > 1e-12)
    density = math.sqrt(float(uv_area[rest].sum()) / float(world_area[rest].sum())) if rest.any() else 0.0
    if density <= 0.0 or not islands:  # nothing else is unwrapped: keep auto_seams' own layout
        uvs[corner_of] = piece_uvs
    else:
        sized = [piece_uvs[corners] * (density / math.sqrt(area / world) if area > 0.0 and world > 0.0 else 1.0)
                 for corners, area, world in islands]
        taken = _occupied(uvs, region, ~region.in_part)
        laid = next((found for share in _SHRINK if (found := _lay_out([s * share for s in sized], taken)) is not None),
                    None)
        if laid is None and not made:  # other parts' islands never move: a texture may be painted through them
            raise _NoRoom(f"place_seams: the UV map {uv_map!r} has no free room for part {region.part!r}'s islands at "
                          "half the asset's texel density or more, and the other parts' islands stay where they are: "
                          "make room first (agent.uv.pack)")
        for (corners, _area, _world), points in zip(islands, laid if laid is not None else sized, strict=True):
            uvs[corner_of[corners]] = points
        repack = laid is None

    # Seams: the part's edges as cut, and its border with other parts (its islands end there now).
    inside = region.in_part[region.corner_faces]
    ours, theirs = _edges_of(region, inside), _edges_of(region, ~inside)
    seams = np.zeros(len(mesh.edges), dtype=np.bool_)
    mesh.edges.foreach_get("use_seam", seams)
    seams[ours & ~theirs] = False
    seams[edge_of] = cut
    seams[ours & theirs] = True
    mesh.edges.foreach_set("use_seam", seams)
    mesh.uv_layers[uv_map].uv.foreach_set("vector", uvs.astype(np.float32).ravel())
    if repack:  # in a map made here: every island packed, each keeping its texel density
        _ = pack([obj], uv_map, keep_density=True)


# ---------------------------------------------------------------------------------------------
# Masks


def _bake(obj: bpy.types.Object, region: Region, params: Mapping[str, Any]) -> None:
    mesh = region.mesh
    present = all((found := mesh.attributes.get(name)) is not None and found.domain == 'POINT'
                  and found.data_type == 'FLOAT' for name in _MASKS)
    # The part's vertices; every vertex when a mask is missing, so other parts read real values too.
    write = region.verts if present else np.ones(len(region.co), dtype=np.bool_)
    co, edges = region.co, region.edges
    lengths = np.linalg.norm(co[edges[:, 0]] - co[edges[:, 1]], axis=1)
    count = np.bincount(edges.ravel(), minlength=len(co)).astype(np.float64)
    reach = np.bincount(edges.ravel(), weights=np.repeat(lengths, 2), minlength=len(co)) / np.maximum(count, 1.0)
    turn = mean_curvature(co, region.tris) * reach
    values = (0.5 + 0.5 * np.clip(turn / _TURN, -1.0, 1.0),
              np.clip(concavity(co, edges, vertex_normals(co, region.tris)) / _DEEP, 0.0, 1.0),
              ao(obj, samples=int(params["ao_samples"]), vertices=write))
    for name, measured in zip(_MASKS, values, strict=True):
        old = mesh.attributes.get(name)
        if old is not None and (old.domain != 'POINT' or old.data_type != 'FLOAT'):
            mesh.attributes.remove(old)
            old = None
        current = np.zeros(len(co))
        if old is not None:
            cast(Any, old).data.foreach_get("value", current)
        attribute: Any = old if old is not None else cast(Any, mesh.attributes).new(name, 'FLOAT', 'POINT')
        current[write] = measured[write]
        attribute.data.foreach_set("value", current)
    mesh.update()


# ---------------------------------------------------------------------------------------------
# All at once


def _clean(obj: bpy.types.Object, region: Region, params: Mapping[str, Any]) -> None:
    part = region.part
    _ = _weld_seams(obj, region, float(params["distance"]))
    _ = _fill_holes(Region(obj, part), int(params["max_sides"]))
    _ = _fix_normals(Region(obj, part))
    with contextlib.suppress(_NoRoom):  # no room for its islands: the part keeps its seams and UVs
        _place_seams(obj, Region(obj, part), params)
    _bake(obj, Region(obj, part), params)


_ANGLE = Param("angle", 20.0, 80.0, 40.0, "deg", stronger="low")
_WIDTH = Param("width", 0.002, 0.03, 0.01, "size")
_SEGMENTS = Param("segments", 1, 3, 2, "count")
_PROXY = Param("proxy", 0.0, 0.0, "ELLIPSOID", "choice", ("ELLIPSOID", "SPHERE", "CYLINDER"), stronger="none")
_STRENGTH = Param("strength", 0.0, 1.0, 0.5, "fraction")
_WEIGHT = Param("weight", 1, 100, 50, "count")
_THRESHOLD = Param("threshold", 0.001, 0.1, 0.01, "fraction", stronger="none")
_DISTANCE = Param("distance", 1e-5, 1e-3, 1e-4, "m", reach=3e-4)
_MAX_SIDES = Param("max_sides", 3, 64, 8, "count", reach=16)
_HARD_ANGLE = Param("hard_angle", 30.0, 90.0, 60.0, "deg", stronger="low")
_MAX_STRETCH = Param("max_stretch", 0.02, 0.2, 0.08, "fraction", stronger="low")
_HIDE = Param("hide", 0.0, 0.0, "ON", "choice", ("ON", "OFF"), stronger="none")
_AO_SAMPLES = Param("ao_samples", 8, 128, 32, "count", reach=64)

_ = register(Operator("bevel_hard_edges", ("melted_edges",), (_ANGLE, _WIDTH, _SEGMENTS), "GEOMETRY", _bevel))
_ = register(Operator("transfer_normal_cage", ("lumpy", "face_artifact"), (_PROXY, _STRENGTH), "GEOMETRY", _cage))
_ = register(Operator("recalc_weighted_normals", ("lumpy", "melted_edges", "face_artifact"), (_WEIGHT, _THRESHOLD),
                      "GEOMETRY", _weighted))
_ = register(Operator("fix_normals", ("face_artifact", "bad_topology"), (), "GEOMETRY", _fix))
_ = register(Operator("weld_seams", ("bad_topology",), (_DISTANCE,), "GEOMETRY", _weld))
_ = register(Operator("fill_holes", ("bad_topology",), (_MAX_SIDES,), "GEOMETRY", _fill))
_ = register(Operator("place_seams", ("bad_topology",), (_HARD_ANGLE, _MAX_STRETCH, _HIDE), "GEOMETRY",
                      _place_seams))
_ = register(Operator("bake_masks", ("plastic", "flat_material"), (_AO_SAMPLES,), "GEOMETRY", _bake))
_ = register(Operator("clean_part_topology", ("bad_topology",),
                      (_DISTANCE, _MAX_SIDES, _HARD_ANGLE, _MAX_STRETCH, _HIDE, _AO_SAMPLES), "GEOMETRY", _clean))
