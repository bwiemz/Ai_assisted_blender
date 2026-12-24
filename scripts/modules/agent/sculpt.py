# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Headless sculpting: brush strokes along world-space paths, sculpt layers (shape keys), stroke
paths from curves, vector-displacement stamps, local densifying, and voxel remeshing. No sculpt
mode, window or PBVH is involved.
"""

from __future__ import annotations

import itertools
import math
import os
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from typing import Any, Literal, cast

import _agent
import bmesh
import bpy
import numpy as np
import numpy.typing as npt
from mathutils import Matrix, Vector, geometry

from ._result import returns
from ._surface import (
    Array,
    area_normal,
    face_areas,
    frame,
    number,
    read_co,
    vector3,
    world_matrix,
)

__all__ = (
    "BRUSHES",
    "DENSE_FACES",
    "FALLOFFS",
    "bake_vdm",
    "curve_points",
    "densify",
    "drop_index",
    "index_info",
    "layer",
    "remesh",
    "stroke",
    "vdm_brush",
    "vdm_grid",
    "vdm_stamp",
)

Brush = Literal[
    "DRAW", "CLAY", "CLAY_STRIPS", "INFLATE", "CREASE", "PINCH", "SMOOTH", "FLATTEN", "FILL",
    "SCRAPE", "GRAB", "SNAKE_HOOK", "LAYER", "MASK",
]
Falloff = Literal["SMOOTH", "SPHERE", "ROOT", "SHARP", "LINEAR", "CONSTANT"]

#: Brush names accepted by ``stroke``.
BRUSHES: tuple[str, ...] = (
    "DRAW", "CLAY", "CLAY_STRIPS", "INFLATE", "CREASE", "PINCH", "SMOOTH", "FLATTEN", "FILL",
    "SCRAPE", "GRAB", "SNAKE_HOOK", "LAYER", "MASK",
)
#: Falloff curves accepted by ``stroke`` (t = distance / radius).
FALLOFFS: tuple[str, ...] = ("SMOOTH", "SPHERE", "ROOT", "SHARP", "LINEAR", "CONSTANT")

#: At or above this many faces, ``stroke`` and ``vdm_stamp`` work on a spatial index kept with the
#: mesh between calls (the paint BVH sculpt mode builds), so a call reads only the part of the mesh
#: it reaches. The results are the same either way; the first call on a mesh builds the index.
DENSE_FACES = 2_000_000


@returns("built", "held", "spatially_organized",
          optional=("nodes", "bytes", "build_seconds", "verts", "faces"))
def index_info(obj: bpy.types.Object) -> dict[str, Any]:
    """
    The object's sculpt index, if one is built for its present topology: {"built", "held" (indexes
    kept, of any mesh), "spatially_organized" (the mesh is in the spatial groups that sculpt mode's
    tree, and this index, are built from fastest; ``make_dense``, ``remesh`` and dense merges leave
    them, any other topology change loses them)}, plus "nodes" (leaves), "bytes" (approximate
    memory), "build_seconds", "verts" and "faces" when built. Up to three indexes are kept; one
    whose mesh was removed or rebuilt is let go at the next stroke.
    """
    return dict(_agent.sculpt_index_info(_mesh_of(obj)))


def drop_index(obj: bpy.types.Object) -> None:
    """Free the object's sculpt index (the next dense stroke or stamp builds it again)."""
    _agent.sculpt_index_drop(_mesh_of(obj))


def _mesh_of(obj: bpy.types.Object) -> bpy.types.Mesh:
    if not isinstance(obj.data, bpy.types.Mesh):
        raise TypeError(f"{obj.name!r} is not a mesh object (type {obj.type})")
    if obj.mode == 'EDIT':
        raise ValueError(f"{obj.name!r} is in Edit mode, whose changes live in a separate copy; "
                         "switch to Object mode first")
    return obj.data


def _world_scale(matrix: Matrix) -> float:
    """Average linear scale of a world matrix (cube root of |det|)."""
    det = abs(matrix.to_3x3().determinant())
    if det < 1e-18:
        raise ValueError("the object has zero scale on some axis")
    return det ** (1.0 / 3.0)


def _target_name(obj: bpy.types.Object, mesh: bpy.types.Mesh, brush: str, layer_key: str | None) -> str:
    """The shape key (or "positions" / "mask") a stroke writes to, as the native call picks it."""
    if brush == "MASK":
        return "mask"
    if layer_key is not None:
        return layer_key
    keys = mesh.shape_keys
    if keys is None or not keys.key_blocks:
        return "positions"
    active = obj.active_shape_key
    return active.name if active is not None else keys.key_blocks[0].name


@returns("dabs", "verts_moved", "max_displacement", "target", optional=("warning",))
def stroke(
    obj: bpy.types.Object,
    brush: Brush | str,
    points: Sequence[Sequence[float]],
    radius: float,
    strength: float = 0.5,
    *,
    pressure: Sequence[float] | None = None,
    falloff: Falloff | str = "SMOOTH",
    spacing: float = 0.2,
    symmetry: str = "",
    normal_radius: float = 0.5,
    front_faces_only: bool = False,
    use_mask: bool = True,
    layer_key: str | None = None,
    invert: bool = False,
) -> dict[str, Any]:
    """
    Sculpt a brush stroke along world-space points on a mesh object.

    :param brush: DRAW (out along the brush normal), CLAY / CLAY_STRIPS (build up towards a
        plane just above the surface; strips use a square footprint along the stroke), INFLATE
        (along each vertex normal), CREASE (draw plus pinch), PINCH, SMOOTH, FLATTEN, FILL
        (raise what is below the average plane), SCRAPE (lower what is above), GRAB (move what
        is under the first point by last - first), SNAKE_HOOK (drag along the stroke), LAYER
        (raise to at most strength * radius * 0.2) or MASK (paint ``.sculpt_mask``; invert
        clears it).
    :param points: Stroke path in world space; the stroke is resampled every
        ``spacing * radius``. Dab centres snap to the surface (except GRAB and SNAKE_HOOK).
    :param radius: World-space radius (converted with the object's average scale).
    :param strength: 0..10. Additive brushes move ``strength * pressure * falloff * radius *
        spacing`` per dab; GRAB at 1.0 moves the centre by the full distance.
    :param pressure: One value per point (0..1 typical), interpolated along the stroke.
    :param falloff: SMOOTH, SPHERE, ROOT, SHARP, LINEAR or CONSTANT.
    :param symmetry: Mirror the stroke across the object's local axes, e.g. "X" or "XZ". Where a
        dab overlaps its mirror image the strength is shared, so a stroke along the mirror plane
        acts once and vertices on the plane stay on it.
    :param normal_radius: Fraction of the radius averaged for the brush normal and plane.
    :param front_faces_only: Skip vertices facing away from the brush normal.
    :param use_mask: Masked vertices (``.sculpt_mask`` = 1) do not move.
    :param layer_key: Shape key to sculpt (see ``layer``). Default: the active shape key when
        the mesh has keys (edits to the basis carry over to keys relative to it), else the
        mesh positions. Sculpting positions alone on a mesh with keys would be lost.
    :param invert: Reverse the brush (DRAW pushes in, FILL scrapes, SMOOTH sharpens...).
    :return: {"dabs", "verts_moved", "max_displacement" (world units), "target" (key name,
        "positions" or "mask")}, plus "warning" when the result is not visible.
    """
    mesh = _mesh_of(obj)
    matrix = obj.matrix_world
    scale = _world_scale(matrix)
    world = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if world.size == 0:
        raise ValueError("points is empty; give at least one point")
    to_object = np.array(matrix.inverted(), dtype=np.float64)
    local = (world @ to_object[:3, :3].T + to_object[:3, 3]).astype(np.float32)
    target = _target_name(obj, mesh, brush, layer_key)
    native_key = target if target not in {"positions", "mask"} else None
    result = _agent.sculpt_stroke(
        mesh,
        brush,
        local.ravel(),
        radius / scale,
        strength,
        pressure=None if pressure is None else np.asarray(pressure, dtype=np.float32),
        falloff=falloff,
        spacing=spacing,
        symmetry=symmetry,
        normal_radius=normal_radius,
        front_faces_only=front_faces_only,
        use_mask=use_mask,
        layer_key=native_key,
        invert=invert,
        use_index=len(mesh.polygons) >= DENSE_FACES,
    )
    if brush != "MASK":
        result["max_displacement"] = float(result["max_displacement"]) * scale
    result["target"] = target
    keys = mesh.shape_keys
    if native_key is not None and keys is not None:
        key = keys.key_blocks.get(native_key)
        if key is not None and key != keys.reference_key and (key.mute or key.value == 0.0):
            result["warning"] = (f"shape key {native_key!r} is muted or at value 0: the change is "
                                 "stored but not visible")
    obj.update_tag(refresh={'DATA'})
    return result


def layer(obj: bpy.types.Object, name: str) -> bpy.types.ShapeKey:
    """
    A sculpt layer: shape key ``name``, relative to the basis, at value 1.0, made active.

    Creates the "Basis" key first when the mesh has none, and returns the existing key when
    ``name`` already exists. Sculpt into it with ``stroke(..., layer_key=name)``; its value then
    blends the change in and out without touching the basis.
    """
    mesh = _mesh_of(obj)
    if mesh.shape_keys is None:
        _ = obj.shape_key_add(name="Basis", from_mix=False)
    keys = mesh.shape_keys
    assert keys is not None
    existing = keys.key_blocks.get(name)
    if existing is not None:
        obj.active_shape_key_index = keys.key_blocks.find(name)
        return existing
    key = obj.shape_key_add(name=name, from_mix=False)
    assert key is not None
    key.relative_key = keys.reference_key
    key.value = 1.0
    obj.active_shape_key_index = keys.key_blocks.find(key.name)
    return key


# --- vector-displacement stamps ---------------------------------------------------------------------

#: A stamp densifies to edges of 2 * radius / this many (or the VDM's side, when smaller).
_VDM_DENSIFY_SIDE = 128
#: Fewer vertices than this in a stamp's square, without densify, get a warning.
_VDM_MIN_VERTS = 64
#: densify refuses to add more vertices than this.
_DENSIFY_MAX_VERTS = 4_000_000
_DENSIFY_MAX_ROUNDS = 64

def densify(obj: bpy.types.Object, location: Sequence[float], radius: float, edge_length: float) -> int:
    """
    Split the edges longer than ``edge_length`` that pass within ``radius`` of ``location``,
    again and again, until none is longer. A face that ``location`` lies over, within ``radius``
    of its plane but farther than that from all its edges (the middle of a big face), is split
    down to it first. Everything is in world units. Edges elsewhere stay whole. Attributes, UVs
    and shape keys are carried, as bmesh interpolates them.

    :return: How many vertices were added (at the end of the vertex list; the others keep their
        indices and places).
    """
    return _densify(obj, location, radius, edge_length)


def _segment_distances(a: Array, b: Array, point: Array) -> Array:
    """The distance from ``point`` to each segment ``a[i]``..``b[i]``."""
    ab = b - a
    t = np.einsum("ij,ij->i", point - a, ab) / np.maximum(np.einsum("ij,ij->i", ab, ab), 1e-300)
    return np.asarray(np.linalg.norm(a + np.clip(t, 0.0, 1.0)[:, None] * ab - point, axis=1), dtype=np.float64)


def _over(corners: Sequence[Vector], point: Vector, radius: float) -> bool:
    """Whether ``point`` lies over the polygon ``corners`` (a fan of triangles from the first),
    within ``radius`` of its plane."""
    if len(corners) < 3:
        return False
    points = np.array([c.to_tuple() for c in corners], dtype=np.float64)
    normal = Vector(np.cross(points, np.roll(points, -1, axis=0)).sum(axis=0).tolist())  # Newell's method
    if normal.length_squared == 0.0 or abs((point - corners[0]).dot(normal.normalized())) >= radius:
        return False
    return any(geometry.intersect_point_tri(point, corners[0], corners[i], corners[i + 1]) is not None
               for i in range(1, len(corners) - 1))


def _densify(obj: bpy.types.Object, location: Sequence[float], radius: float, edge_length: float) -> int:
    # vdm_stamp's ``densify`` flag shadows the public name.
    mesh = _mesh_of(obj)
    centre = vector3("location", location)
    radius = number("radius", radius, positive=True)
    edge_length = number("edge_length", edge_length, positive=True)
    matrix = world_matrix(obj)
    linear, offset = matrix[:3, :3], matrix[:3, 3]
    world = read_co(mesh.vertices, len(mesh.vertices)) @ linear.T + offset
    ends = np.zeros(len(mesh.edges) * 2, dtype=np.int64)
    mesh.edges.foreach_get("vertices", ends)
    ends = ends.reshape(-1, 2)
    long = np.linalg.norm(world[ends[:, 0]] - world[ends[:, 1]], axis=1) > edge_length
    if not long.any():
        return 0
    # Only long edges can split: the reach is measured for those alone (few on a dense mesh).
    near = np.zeros(len(ends), dtype=bool)
    candidates = np.flatnonzero(long)
    near[candidates] = _segment_distances(world[ends[candidates, 0]], world[ends[candidates, 1]], centre) < radius
    sizes = np.zeros(len(mesh.polygons), dtype=np.int64)
    mesh.polygons.foreach_get("loop_total", sizes)
    corner_verts = np.zeros(len(mesh.loops), dtype=np.int64)
    mesh.loops.foreach_get("vertex_index", corner_verts)
    corner_edges = np.zeros(len(mesh.loops), dtype=np.int64)
    mesh.loops.foreach_get("edge_index", corner_edges)
    corner_faces = np.repeat(np.arange(len(sizes)), sizes)
    has_near = np.bincount(corner_faces, weights=near[corner_edges], minlength=len(sizes)) > 0
    has_long = np.bincount(corner_faces, weights=long[corner_edges], minlength=len(sizes)) > 0
    area, face_centre = face_areas(mesh, world)
    # The faces the centre may lie over with every edge out of reach: their plane within reach
    # of it, and its foot on the plane within their corners' bounding sphere. ``_over`` decides.
    pocket = np.flatnonzero(has_long & ~has_near)
    lengths = np.linalg.norm(area[pocket], axis=1)
    pocket, lengths = pocket[lengths > 0.0], lengths[lengths > 0.0]
    normals = area[pocket] / lengths[:, None]
    heights = np.einsum("ij,ij->i", centre - face_centre[pocket], normals)
    pocket, normals, heights = pocket[np.abs(heights) < radius], normals[np.abs(heights) < radius], heights[np.abs(heights) < radius]
    if len(pocket):
        chosen = np.zeros(len(sizes), dtype=bool)
        chosen[pocket] = True
        corners = np.flatnonzero(chosen[corner_faces])
        spread = np.linalg.norm(world[corner_verts[corners]] - face_centre[corner_faces[corners]], axis=1)
        bound = np.maximum.reduceat(spread, np.concatenate(([0], np.cumsum(sizes[pocket])[:-1])))
        foot = centre - heights[:, None] * normals
        pocket = pocket[np.linalg.norm(foot - face_centre[pocket], axis=1) <= bound]
    if not near.any() and not len(pocket):
        return 0
    touched = has_near.copy()
    touched[pocket] = True
    # What the split adds, at most: each touched face, or the disc of the reach on it.
    estimate = float(np.minimum(np.linalg.norm(area[touched], axis=1), math.pi * radius ** 2).sum()) / edge_length ** 2
    if estimate > _DENSIFY_MAX_VERTS:
        raise ValueError(f"densifying {obj.name!r} to {edge_length:g} m within {radius:g} m would add about "
                         f"{estimate:.3g} vertices (limit {_DENSIFY_MAX_VERTS:,}): raise edge_length or shrink "
                         "the radius")

    to_world = Matrix(matrix.tolist())
    to_world_3 = to_world.to_3x3()
    target = Vector(centre.tolist())

    def is_long(edge: bmesh.types.BMEdge) -> bool:
        a, b = edge.verts
        return (to_world_3 @ (a.co - b.co)).length > edge_length

    def splits(edge: bmesh.types.BMEdge) -> bool:
        if not is_long(edge):
            return False
        a, b = (to_world @ v.co for v in edge.verts)
        ab = b - a
        t = min(1.0, max(0.0, (target - a).dot(ab) / ab.length_squared))
        return (a + t * ab - target).length < radius

    def under(face: bmesh.types.BMFace) -> list[bmesh.types.BMEdge]:
        """The long edges of ``face`` when the centre lies over it: split them to reach it."""
        if not _over([to_world @ v.co for v in face.verts], target, radius):
            return []
        return [e for e in face.edges if is_long(e)]

    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        start = len(bm.verts)
        bm.edges.ensure_lookup_table()
        bm.faces.ensure_lookup_table()
        chosen_edges: set[bmesh.types.BMEdge] = {bm.edges[int(i)] for i in np.flatnonzero(near)}
        descend = False
        for index in pocket:
            found = under(bm.faces[int(index)])
            chosen_edges.update(found)
            descend = descend or bool(found)
        edges_now: list[bmesh.types.BMEdge] = list(chosen_edges)
        for _ in range(_DENSIFY_MAX_ROUNDS):
            if not edges_now:
                break
            result = bmesh.ops.subdivide_edges(bm, edges=edges_now, cuts=1, use_grid_fill=True,
                                               use_single_edge=True)
            if len(bm.verts) - start > _DENSIFY_MAX_VERTS:
                raise ValueError(f"densifying {obj.name!r} passed {_DENSIFY_MAX_VERTS:,} new vertices: raise "
                                 "edge_length or shrink the radius")
            # "geom" leaves out the edges a split vertex gets inside its faces: take every edge
            # touching what the split made, and (to go on down to the centre) every face.
            made: set[bmesh.types.BMEdge] = set()
            faces: set[bmesh.types.BMFace] = set()
            for element in result["geom"]:
                if isinstance(element, bmesh.types.BMEdge):
                    made.add(element)
                    faces.update(element.link_faces)
                elif isinstance(element, bmesh.types.BMVert):
                    made.update(element.link_edges)
                    faces.update(element.link_faces)
                elif isinstance(element, bmesh.types.BMFace):
                    made.update(element.edges)
                    faces.add(element)
            chosen_edges = {e for e in made if e.is_valid and splits(e)}
            if descend:
                for face in faces:
                    if face.is_valid:
                        chosen_edges.update(under(face))
            edges_now = list(chosen_edges)
        added = len(bm.verts) - start
        bm.to_mesh(mesh)
    finally:
        bm.free()
    mesh.update()
    obj.update_tag(refresh={'DATA'})
    return added


def _vdm_pixels(vdm: object) -> npt.NDArray[np.float32]:
    """The VDM as an (h, w, 3) float array, row 0 at the bottom, as Blender stores images."""
    if isinstance(vdm, bpy.types.Image):
        return _image_pixels(vdm)
    if isinstance(vdm, (str, os.PathLike)):
        path = bpy.path.abspath(os.fspath(cast(Any, vdm)))
        before = {image.as_pointer() for image in bpy.data.images}
        try:
            image = bpy.data.images.load(path, check_existing=True)
        except RuntimeError as ex:
            raise ValueError(f"cannot load the VDM {path!r}: {ex}") from ex
        try:
            # Read as loaded: a float EXR's pixels are its stored values. Setting its colour space
            # to Non-Color afterwards would reinterpret the buffer, not restore them.
            return _image_pixels(image)
        finally:
            if image.as_pointer() not in before:  # loaded for this stamp: let it go
                bpy.data.images.remove(image)
    array: npt.NDArray[np.float32]
    try:
        array = np.asarray(vdm, dtype=np.float32)
    except (TypeError, ValueError):
        array = np.zeros((0, 0, 0), dtype=np.float32)
    if array.ndim != 3 or array.shape[2] not in (3, 4) or min(array.shape[:2]) < 2 or not np.all(np.isfinite(array)):
        raise ValueError("vdm must be an Image, an image path, or an (h, w, 3) array of finite numbers (h, w >= 2), "
                         f"not {type(vdm).__name__} of shape {getattr(array, 'shape', None)}")
    return array[..., :3]


def _image_pixels(image: bpy.types.Image) -> npt.NDArray[np.float32]:
    size = np.zeros(2, dtype=np.int32)
    image.size.foreach_get(size)
    width, height = int(size[0]), int(size[1])
    if width < 2 or height < 2 or image.channels < 3:
        raise ValueError(f"the VDM image {image.name!r} is {width} x {height} with {image.channels} channels: it needs "
                         "RGB and at least 2 x 2 pixels")
    pixels = np.zeros(width * height * image.channels, dtype=np.float32)
    image.pixels.foreach_get(pixels)
    pixels = pixels.reshape(height, width, image.channels)[..., :3]
    if not np.all(np.isfinite(pixels)):
        raise ValueError(f"the VDM image {image.name!r} holds values that are not finite")
    return pixels


def _bilinear(pixels: npt.NDArray[np.float32], x: Array, y: Array) -> Array:
    """``pixels`` at brush-square coordinates (x, y) in [-1, 1]: pixel centres, edges clamped."""
    height, width = pixels.shape[:2]
    px = np.clip((x + 1.0) * 0.5 * width - 0.5, 0.0, width - 1.0)
    py = np.clip((y + 1.0) * 0.5 * height - 0.5, 0.0, height - 1.0)
    x0, y0 = np.floor(px).astype(np.int64), np.floor(py).astype(np.int64)
    x1, y1 = np.minimum(x0 + 1, width - 1), np.minimum(y0 + 1, height - 1)
    fx, fy = (px - x0)[:, None], (py - y0)[:, None]
    p = pixels.astype(np.float64)
    return ((p[y0, x0] * (1 - fx) + p[y0, x1] * fx) * (1 - fy) + (p[y1, x0] * (1 - fx) + p[y1, x1] * fx) * fy)


def _check_target(mesh: bpy.types.Mesh, target: str) -> bpy.types.ShapeKey | None:
    """The shape key ``target`` names (None for "positions"), as the native stroke checks it."""
    if target == "positions":
        return None
    keys = mesh.shape_keys
    if keys is None:
        raise ValueError(f"mesh {mesh.name!r} has no shape keys; add a layer first (agent.sculpt.layer)")
    key = keys.key_blocks.get(target)
    if key is None:
        raise ValueError(f"no shape key named {target!r}; keys: {', '.join(k.name for k in keys.key_blocks)}")
    return key


def _followers(mesh: bpy.types.Mesh, key: bpy.types.ShapeKey) -> list[Any]:
    """What gets a key's edits too: keys relative to it, at any depth; the positions under the basis."""
    keys = mesh.shape_keys
    assert keys is not None
    out: list[Any] = [mesh.vertices] if key == keys.reference_key else []
    if not keys.use_relative:
        return out
    marked = {key.name}
    grew = True
    while grew:  # breadth first, as BKE_keyblock_get_dependent_keys: safe against reference cycles
        grew = False
        for other in keys.key_blocks:
            if other.name not in marked and other.relative_key.name in marked:
                marked.add(other.name)
                grew = True
    return out + [other.data for other in keys.key_blocks if other.name in marked and other != key]


def _dense_area_normal(mesh: bpy.types.Mesh, matrix: Array, at: Array, radius: float, key: str | None,
                       what: str) -> Array:
    """``area_normal`` over ``face_areas``, from the sculpt index: only the faces near ``at`` are read."""
    area = _agent.sculpt_area_normal(mesh, np.ascontiguousarray(matrix, dtype=np.float64).ravel(),
                                     np.asarray(at, dtype=np.float64), radius, layer_key=key)
    if area is None:
        raise ValueError(f"{what} has no faces to take a normal from; give normal")
    n = np.asarray(area, dtype=np.float64)
    if float(np.linalg.det(matrix[:3, :3])) < 0.0:  # as face_areas turns mirrored faces back
        n = -n
    length = float(np.linalg.norm(n))
    if length < 1e-12:
        raise ValueError(f"the surface of {what} at {np.asarray(at).tolist()} has no clear normal; give normal")
    return n / length


@returns("verts_moved", "max_displacement", "verts_added", "target", optional=("warning",))
def vdm_stamp(obj: bpy.types.Object, vdm: object, location: Sequence[float], radius: float, strength: float = 1.0,
              *, normal: Sequence[float] | None = None, up: Sequence[float] | None = None, angle: float = 0.0,
              densify: bool | None = None, layer_key: str | None = None, use_mask: bool = True) -> dict[str, Any]:
    """
    Stamp a vector-displacement map (VDM), as ZBrush's VDM brushes and Blender's VDM Draw brush do:
    every vertex under the brush square moves by the vector the map holds there, so a stamp can
    make overhangs a height map cannot.

    The convention is Blender's (``sculpt.cc``, Area Plane mapping): the image spans the brush
    square [-1, 1]^2 around ``location``; its RGB is the displacement in units of the radius, R
    along the tangent ("right"), G along the bitangent ("up") and B along the normal. Each vertex's
    position before the stamp is projected onto the brush plane; vertices outside the square, or
    farther than ``radius`` from the plane, stay put. Everything is in world units.

    :param vdm: An Image, an image path (an EXR with linear values, as VDM brushes are), or an
        (h, w, 3) float array whose row 0 is the bottom of the square (y = -1).
    :param location: The stamp's centre, in the world.
    :param radius: Half the square's side, in world units.
    :param strength: Scales the displacement (negative pushes the other way).
    :param normal: The brush normal (default: the surface's, area-weighted within 0.5 * radius).
    :param up: The direction "up" in the image points, projected onto the brush plane (default:
        world +Z). Where it lies along the normal, the tangent ("right") is world +X instead, so
        on a floor the image's right is +X and its up +Y.
    :param angle: Degrees to turn the stamp about the normal.
    :param densify: First split the edges in the square's reach to ``2 * radius / min(128, image
        side)``, so the mesh can hold the map (see ``densify``). Default: on a mesh of fewer than
        ``DENSE_FACES`` faces. A denser mesh is not densified unless asked (``True``), as densify
        reads every edge and splits through bmesh over the whole mesh.
    :param layer_key: Shape key to write, as ``stroke`` picks and writes it (default: the active
        key when the mesh has keys, else the positions). Keys relative to it follow it.
    :param use_mask: Masked vertices (``.sculpt_mask`` = 1) do not move.
    :return: {"verts_moved", "max_displacement" (world units), "verts_added", "target"}, plus
        "warning" when too few vertices fall in the square to show the map, or the key is muted.
    """
    mesh = _mesh_of(obj)
    pixels = _vdm_pixels(vdm)
    centre = vector3("location", location)
    radius = number("radius", radius, positive=True)
    strength = number("strength", strength)
    given_normal = None if normal is None else vector3("normal", normal, nonzero=True)
    up_vector = None if up is None else vector3("up", up, nonzero=True)
    angle = number("angle", angle)
    if densify is not None and not isinstance(cast(object, densify), bool):
        raise TypeError(f"densify must be true, false or None, not {densify!r}")
    if not isinstance(cast(object, use_mask), bool):
        raise TypeError(f"use_mask must be true or false, not {use_mask!r}")
    if layer_key is not None and not isinstance(cast(object, layer_key), str):
        raise TypeError(f"layer_key must be a shape key's name, not {layer_key!r}")
    target = _target_name(obj, mesh, "DRAW", layer_key)
    _ = _check_target(mesh, target)

    added = 0
    if densify is None:
        densify = len(mesh.polygons) < DENSE_FACES
    if densify:
        side = min(_VDM_DENSIFY_SIDE, max(pixels.shape[:2]))
        added = _densify(obj, centre.tolist(), radius * math.sqrt(2.0), 2.0 * radius / side)
    key = _check_target(mesh, target)  # densify rebuilt the mesh's keys
    source = mesh.vertices if key is None else key.data
    native_key = None if key is None else key.name
    matrix = world_matrix(obj)
    linear, offset = matrix[:3, :3], matrix[:3, 3]
    # A dense mesh is read and written only where the stamp reaches, through its sculpt index.
    dense = len(mesh.polygons) >= DENSE_FACES
    reached: npt.NDArray[np.int32] | None = None
    dense_mask: npt.NDArray[np.float32] | None = None
    if dense:
        inverse = np.linalg.inv(linear)
        # Every vertex in the square and within radius of its plane is within radius * sqrt(3)
        # of the centre; in object space, within that times the inverse's largest stretch.
        reach = float(np.linalg.norm(inverse, 2)) * radius * math.sqrt(3.0) * (1.0 + 1e-5) + 1e-6
        local_centre = inverse @ (centre - offset)
        reached = np.frombuffer(_agent.sculpt_query(mesh, local_centre.tolist(), reach, layer_key=native_key),
                                dtype=np.int32)
        found_co, found_mask = _agent.sculpt_gather(mesh, reached, layer_key=native_key)
        rest = np.frombuffer(found_co, dtype=np.float32).reshape(-1, 3).astype(np.float64)
        dense_mask = np.frombuffer(found_mask, dtype=np.float32)
    else:
        rest = read_co(source, len(mesh.vertices))

    world = rest @ linear.T + offset
    if given_normal is not None:
        n = given_normal
    elif dense:
        n = _dense_area_normal(mesh, matrix, centre, 0.5 * radius, native_key, repr(obj.name))
    else:
        area, centres = face_areas(mesh, world, linear)
        n = area_normal(area, centres, centre, 0.5 * radius, repr(obj.name))
    t, b, n = frame(n, up_vector, angle)

    d = world - centre
    x: Array = np.asarray(d @ t, dtype=np.float64) / radius
    y: Array = np.asarray(d @ b, dtype=np.float64) / radius
    h: Array = np.asarray(d @ n, dtype=np.float64)
    inside = (np.abs(x) <= 1.0) & (np.abs(y) <= 1.0) & (np.abs(h) <= radius)
    rgb = _bilinear(pixels, x[inside], y[inside])
    moves = strength * radius * (rgb[:, :1] * t + rgb[:, 1:2] * b + rgb[:, 2:] * n)
    if use_mask:
        if dense_mask is not None:  # gathered as below: a float point attribute, else zeros
            moves *= (1.0 - np.clip(dense_mask[inside], 0.0, 1.0))[:, None]
        else:
            mask = next((a for a in mesh.attributes if a.name == ".sculpt_mask"), None)
            if isinstance(mask, bpy.types.FloatAttribute) and mask.domain == 'POINT':
                values = np.zeros(len(mesh.vertices), dtype=np.float32)
                mask.data.foreach_get("value", values)
                moves *= (1.0 - np.clip(values[inside], 0.0, 1.0))[:, None]
    delta = np.zeros_like(rest)
    delta[inside] = moves @ np.linalg.inv(linear).T
    moved = np.any(delta != 0.0, axis=1)
    if reached is not None:
        # The key and what follows it, as below, for the vertices that move.
        _agent.sculpt_offset(mesh, np.ascontiguousarray(reached[moved]), np.ascontiguousarray(delta[moved]).ravel(),
                             layer_key=native_key)
    else:
        for destination in [source, *(_followers(mesh, key) if key is not None else [])]:
            destination.foreach_set("co", (read_co(destination, len(mesh.vertices)) + delta).ravel())
        mesh.update()
    obj.update_tag(refresh={'DATA'})

    result: dict[str, Any] = {"verts_moved": int(moved.sum()),
                              "max_displacement": float(np.linalg.norm(moves, axis=1).max()) if len(moves) else 0.0,
                              "verts_added": added, "target": target}
    count = int(inside.sum())
    if count == 0:
        result["warning"] = (f"{obj.name!r}: no vertex falls in the stamp's square at {centre.tolist()} (radius "
                             f"{radius:g}): nothing moved")
    elif not densify and count < _VDM_MIN_VERTS:
        result["warning"] = (f"{obj.name!r}: only {count} vertices fall in the stamp's square, too few to show the "
                             "map; let vdm_stamp densify (densify=True) or densify first")
    elif key is not None and key != cast(bpy.types.Key, mesh.shape_keys).reference_key and (key.mute or key.value == 0.0):
        result["warning"] = f"shape key {target!r} is muted or at value 0: the change is stored but not visible"
    return result


# --- baking VDMs ----------------------------------------------------------------------------------

_VDM_REST = "agent_vdm_rest"
_VDM_MAX_SIDE = 4096


def _remake(grid: bpy.types.Object, why: str) -> ValueError:
    return ValueError(f"{grid.name!r} is not an untouched vdm_grid ({why}): re-make the grid with "
                      "agent.sculpt.vdm_grid and sculpt that")


def _texel_centres(side: int) -> Array:
    """The centres of ``side`` texels across the brush square [-1, 1]."""
    return np.linspace(-1.0 + 1.0 / side, 1.0 - 1.0 / side, side)


def vdm_grid(name: str, resolution: int = 128) -> bpy.types.Object:
    """
    A grid to sculpt a VDM on: the brush square [-1, 1]^2 in XY (normal +Z, radius 1), with
    ``resolution`` quads a side and UVs 0..1, linked to the scene. Its vertices sit on the texel
    centres of a ``resolution + 1`` texel square, so vertex (i, j) is texel (i, j) and
    ``bake_vdm`` is exact. Its rest positions are kept in the point attribute ``agent_vdm_rest``.
    Sculpt it with ``stroke`` or ``vdm_stamp`` (or in sculpt mode), without changing its topology.
    """
    if not isinstance(cast(object, name), str) or not name:
        raise ValueError(f"name must be a name, not {name!r}")
    side = _whole_number("resolution", resolution, 1, _VDM_MAX_SIDE - 1) + 1
    t = _texel_centres(side)
    x, y = np.meshgrid(t, t)  # vertex j * side + i is texel (i, j): row j, column i
    points = np.stack([x.ravel(), y.ravel(), np.zeros(side * side)], axis=1)
    j, i = np.meshgrid(np.arange(side - 1), np.arange(side - 1), indexing="ij")
    first = (j * side + i).ravel()
    faces = np.stack([first, first + 1, first + side + 1, first + side], axis=1)
    mesh = bpy.data.meshes.new(name)
    mesh.vertices.add(len(points))
    mesh.vertices.foreach_set("co", points.ravel())
    mesh.loops.add(faces.size)
    mesh.loops.foreach_set("vertex_index", faces.ravel())
    mesh.polygons.add(len(faces))
    mesh.polygons.foreach_set("loop_start", np.arange(0, faces.size, 4))
    mesh.update(calc_edges=True)
    uv = mesh.uv_layers.new(name="UVMap")
    assert uv is not None
    uv.data.foreach_set("uv", (points[faces.ravel(), :2] * 0.5 + 0.5).ravel())
    rest = mesh.attributes.new(_VDM_REST, 'FLOAT_VECTOR', 'POINT')
    assert isinstance(rest, bpy.types.FloatVectorAttribute)
    rest.data.foreach_set("vector", points.ravel())
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def _whole_number(what: str, value: object, low: int, high: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
        raise ValueError(f"{what} must be a whole number from {low} to {high}, not {value!r}")
    return value


def bake_vdm(grid: bpy.types.Object, *, resolution: int | None = None, path: str | None = None) -> bpy.types.Image:
    """
    Bake a sculpted ``vdm_grid`` into a VDM: a float RGB image (Non-Color) of each vertex's
    displacement from its rest position, in units of the radius, in ``vdm_stamp``'s convention
    (R along +X, G along +Y, B along +Z of the grid). The grid as evaluated counts (shape keys
    mixed in).

    :param resolution: Texels a side (default: the grid's vertices a side, exact); another value
        resamples bilinearly.
    :param path: Also save it there as an OpenEXR (32-bit float, ZIP); the image then reads from
        that file. Without it the image is packed into the .blend file.
    :raises ValueError: "re-make the grid" when the grid's topology or rest attribute changed.
    """
    if not isinstance(cast(object, grid), bpy.types.Object) or grid.type != 'MESH':
        raise TypeError(f"grid must be a mesh object made by vdm_grid, not {grid!r}")
    mesh = _mesh_of(grid)
    side = math.isqrt(len(mesh.vertices))
    rest_attribute = next((a for a in mesh.attributes if a.name == _VDM_REST), None)
    if not isinstance(rest_attribute, bpy.types.FloatVectorAttribute) or rest_attribute.domain != 'POINT':
        raise _remake(grid, f"it has no {_VDM_REST} point attribute")
    if side < 2 or side * side != len(mesh.vertices):
        raise _remake(grid, f"{len(mesh.vertices)} vertices is not a square grid")
    rest = np.zeros(len(mesh.vertices) * 3)
    rest_attribute.data.foreach_get("vector", rest)
    rest = rest.reshape(-1, 3)
    t = _texel_centres(side)
    x, y = np.meshgrid(t, t)
    if not np.allclose(rest, np.stack([x.ravel(), y.ravel(), np.zeros(side * side)], axis=1), atol=1e-6):
        raise _remake(grid, "its vertices are not in grid order")
    if resolution is not None:
        resolution = _whole_number("resolution", resolution, 2, _VDM_MAX_SIDE)
    if path is not None and (not isinstance(cast(object, path), str) or not path):
        raise ValueError(f"path must be a file path, not {path!r}")
    evaluated = grid.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
    assert isinstance(evaluated, bpy.types.Mesh)
    if len(evaluated.vertices) != len(mesh.vertices):
        raise _remake(grid, "its modifiers change its vertex count")
    texels = (read_co(evaluated.vertices, len(evaluated.vertices)) - rest).reshape(side, side, 3).astype(np.float32)
    if resolution is not None and resolution != side:
        u = _texel_centres(resolution)  # texel (i, j) of the result is row j, column i
        texels = _bilinear(texels, np.tile(u, resolution), np.repeat(u, resolution))
        texels = texels.reshape(resolution, resolution, 3).astype(np.float32)
    height, width = texels.shape[:2]
    rgba = np.ones((height, width, 4), dtype=np.float32)
    rgba[..., :3] = texels
    image = bpy.data.images.new(f"{grid.name}.vdm", width, height, alpha=False, float_buffer=True)
    try:
        settings = image.colorspace_settings
        assert settings is not None
        settings.name = 'Non-Color'  # pyright: ignore[reportAttributeAccessIssue]  # set before writing: data, stored as is
        image.pixels.foreach_set(rgba.ravel())  # pyright: ignore[reportArgumentType] (takes any buffer)
        image.file_format = 'OPEN_EXR'
        if path is None:
            image.pack()
        else:
            target = bpy.path.abspath(path)
            scene = bpy.data.scenes.new("AgentVDM.save")
            try:
                output = scene.render.image_settings
                output.file_format = 'OPEN_EXR'
                output.color_mode = 'RGB'
                output.color_depth = '32'
                output.exr_codec = 'ZIP'
                image.save_render(target, scene=scene)  # Image.save cannot pick the codec
            finally:
                bpy.data.scenes.remove(scene)
            image.filepath_raw = target
            image.source = 'FILE'
    except Exception:
        bpy.data.images.remove(image)
        raise
    return image


@contextmanager
def _sculpt_mode() -> Generator[None]:
    """
    Sculpt mode as the context sees it: a brush texture slot takes Area Plane mapping only then.
    Already in sculpt mode, nothing changes; otherwise a throwaway object is active in sculpt
    mode for the duration, and the previous active object comes back.
    """
    view_layer = bpy.context.view_layer
    previous = view_layer.objects.active
    if previous is not None and previous.mode == 'SCULPT':
        yield
        return
    if previous is not None and previous.mode != 'OBJECT':
        raise ValueError(f"{previous.name!r} is in {previous.mode.replace('_', ' ').title()} mode: leave it (or "
                         "enter Sculpt mode) first")
    mesh = bpy.data.meshes.new("AgentVDM.mode")
    mesh.from_pydata([(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)], [], [(0, 1, 2)])
    obj = bpy.data.objects.new("AgentVDM.mode", mesh)
    bpy.context.scene.collection.objects.link(obj)
    view_layer.objects.active = obj
    try:
        with bpy.context.temp_override(object=obj, active_object=obj):
            _ = bpy.ops.object.mode_set(mode='SCULPT')
        yield
    finally:
        if obj.mode != 'OBJECT':
            with bpy.context.temp_override(object=obj, active_object=obj):
                _ = bpy.ops.object.mode_set(mode='OBJECT')
        bpy.data.objects.remove(obj)
        bpy.data.meshes.remove(mesh)
        view_layer.objects.active = previous


def vdm_brush(image: bpy.types.Image, name: str, *, radius: float | None = None) -> bpy.types.Brush:
    """
    A sculpt brush that stamps ``image`` (a VDM, as ``bake_vdm`` makes) in Blender's sculpt mode
    the way ``vdm_stamp`` does: Draw, the image as its texture mapped to the Area Plane, colour as
    displacement, constant falloff, strength 1, and an Anchored stroke (drag to place and size it,
    like ZBrush's DragRect). It is marked as an asset, so it shows in the sculpt brush shelf
    (Current File).

    :param radius: Lock the brush size to this radius in scene units (for Space and Dots strokes;
        an Anchored stroke sizes by the drag).
    """
    if not isinstance(cast(object, image), bpy.types.Image):
        raise TypeError(f"image must be an Image, not {image!r}")
    if not isinstance(cast(object, name), str) or not name:
        raise ValueError(f"name must be a name, not {name!r}")
    size = None if radius is None else 2.0 * number("radius", radius, positive=True)
    brush = bpy.data.brushes.new(name, mode='SCULPT')
    texture = None
    try:
        brush.sculpt_brush_type = 'DRAW'
        texture = cast(bpy.types.ImageTexture, bpy.data.textures.new(name, type='IMAGE'))
        texture.image = image
        brush.texture = texture
        brush.use_color_as_displacement = True
        brush.curve_distance_falloff_preset = 'CONSTANT'
        brush.strength = 1.0
        brush.stroke_method = 'ANCHORED'
        if size is not None:
            brush.use_locked_size = 'SCENE'
            brush.unprojected_size = size
        slot = brush.texture_slot
        assert slot is not None
        with _sculpt_mode():
            slot.map_mode = 'AREA_PLANE'
        brush.asset_mark()
    except Exception:
        bpy.data.brushes.remove(brush)
        if texture is not None:
            bpy.data.textures.remove(texture)
        raise
    return brush


def _walk(neighbors: list[list[int]], start: int) -> list[int]:
    """Follow unvisited neighbors from ``start`` until the chain ends or closes."""
    chain, visited, current = [start], {start}, start
    while True:
        nxt = [n for n in neighbors[current] if n not in visited]
        if not nxt:
            return chain
        current = nxt[0]
        visited.add(current)
        chain.append(current)


def _chain(mesh: bpy.types.Mesh) -> list[int]:
    """
    Vertex indices of the edge chain containing vertex 0, from its start. A closed chain ends
    with vertex 0 again.
    """
    neighbors: list[list[int]] = [[] for _ in mesh.vertices]
    pairs = np.zeros(len(mesh.edges) * 2, dtype=np.int32)
    mesh.edges.foreach_get("vertices", pairs)
    for a, b in pairs.reshape(-1, 2).tolist():
        neighbors[a].append(b)
        neighbors[b].append(a)
    if len(neighbors[0]) == 1:
        return _walk(neighbors, 0)  # Curves evaluate from the start of the spline.
    # Vertex 0 inside an open chain: walk to one end first; a closed chain starts at 0.
    end = _walk(neighbors, 0)[-1]
    if len(neighbors[end]) == 1:
        return _walk(neighbors, end)
    chain = _walk(neighbors, 0)
    if len(chain) > 2 and chain[0] in neighbors[chain[-1]]:
        chain.append(chain[0])
    return chain


def _resample(points: Sequence[Vector], count: int) -> list[Vector]:
    lengths = [0.0]
    for a, b in itertools.pairwise(points):
        lengths.append(lengths[-1] + (b - a).length)
    total = lengths[-1]
    if total <= 0.0:
        raise ValueError("the curve has no length")
    result: list[Vector] = []
    segment = 0
    for i in range(count):
        target = total * i / (count - 1)
        while segment < len(points) - 2 and lengths[segment + 1] < target:
            segment += 1
        span = lengths[segment + 1] - lengths[segment]
        f = 0.0 if span <= 0.0 else (target - lengths[segment]) / span
        result.append(points[segment].lerp(points[segment + 1], min(max(f, 0.0), 1.0)))
    return result


def curve_points(curve_obj: bpy.types.Object, resolution: int = 64) -> list[Vector]:
    """
    Evenly spaced world-space points along a curve object's first spline, for ``stroke``.

    :param curve_obj: A curve without bevel or extrusion (or a mesh that is one edge chain).
    :param resolution: Number of points returned (at least 2), evenly spaced by arc length.
    """
    if resolution < 2:
        raise ValueError(f"resolution must be at least 2, not {resolution}")
    depsgraph = bpy.context.evaluated_depsgraph_get()
    evaluated = curve_obj.evaluated_get(depsgraph)
    try:
        mesh = evaluated.to_mesh()
    except RuntimeError as ex:
        raise ValueError(f"{curve_obj.name!r} has no curve geometry") from ex
    if mesh is None:
        raise ValueError(f"{curve_obj.name!r} has no curve geometry")
    try:
        if len(mesh.polygons) > 0:
            raise ValueError(f"{curve_obj.name!r} has faces (bevel or extrusion); remove them so "
                             "the curve evaluates to a line")
        if len(mesh.vertices) < 2:
            raise ValueError(f"{curve_obj.name!r} evaluates to fewer than 2 points")
        local = [mesh.vertices[i].co.copy() for i in _chain(mesh)]
    finally:
        evaluated.to_mesh_clear()
    matrix = curve_obj.matrix_world
    return _resample([matrix @ co for co in local], resolution)


def remesh(obj: bpy.types.Object, voxel_size: float, *, adaptivity: float = 0.0) -> None:
    """
    Voxel-remesh a mesh object in place (uniform, watertight, for further sculpting).

    :param voxel_size: World-space voxel size; smaller is denser (the vertex count grows with
        1 / voxel_size squared).
    :param adaptivity: 0 keeps the topology uniform; higher values reduce faces on flat areas
        (and produce triangles).
    :raises ValueError: For a non-mesh object, a non-positive voxel size, or when the remesher
        refuses the object (linked data, Multires).
    """
    mesh = _mesh_of(obj)
    if voxel_size <= 0.0:
        raise ValueError(f"voxel_size must be positive, not {voxel_size}")
    mesh.remesh_voxel_size = voxel_size / _world_scale(obj.matrix_world)
    mesh.remesh_voxel_adaptivity = adaptivity
    with bpy.context.temp_override(object=obj, active_object=obj, selected_objects=[obj],
                                   selected_editable_objects=[obj]):
        try:
            result = bpy.ops.object.voxel_remesh()
        except RuntimeError as ex:
            raise ValueError(f"voxel remesh of {obj.name!r} failed: {ex}") from ex
    if 'FINISHED' not in result:
        raise ValueError(f"voxel remesh of {obj.name!r} did not run")
