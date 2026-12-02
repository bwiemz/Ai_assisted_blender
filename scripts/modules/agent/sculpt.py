# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Headless sculpting: brush strokes along world-space paths, sculpt layers (shape keys), stroke
paths from curves, and voxel remeshing. No sculpt mode, window or PBVH is involved.
"""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from typing import Any, Literal

import _agent
import bpy
import numpy as np
from mathutils import Matrix, Vector

__all__ = (
    "BRUSHES",
    "FALLOFFS",
    "curve_points",
    "layer",
    "remesh",
    "stroke",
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
