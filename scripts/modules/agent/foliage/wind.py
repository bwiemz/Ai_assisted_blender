# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Wind data for engine foliage shaders, in the manner of SpeedTree's: per-vertex weights for trunk
sway, branch motion and leaf flutter, a phase per branch, and the pivot each part turns about,
in a vertex colour and two extra UV maps that FBX and glTF carry to Unreal and Unity.
"""

from __future__ import annotations

import math
from typing import Any

import bpy
import numpy as np
import numpy.typing as npt

from .growth import Skeleton

__all__ = (
    "WIND_ATTRIBUTES",
    "WIND_LAYOUT",
    "preview_wind",
    "wind_weights",
)

F64 = npt.NDArray[np.float64]

#: Point attributes ``wind_weights`` writes besides the colour and UV maps.
WIND_ATTRIBUTES: tuple[str, ...] = ("wind_trunk", "wind_branch", "wind_leaf", "wind_phase", "wind_pivot", "wind_level")

#: Where ``wind_weights`` puts each value, for writing the engine's wind material.
WIND_LAYOUT: dict[str, Any] = {
    "color": {
        "attribute": "Wind",
        "R": "trunk sway weight: 0 at the root, (height / tree height) ^ 1.5 above",
        "G": "branch weight: 0 on the trunk, rising along each branch and with its level",
        "B": "leaf flutter: 0 on bark, rising from each leaf's stalk to its tip (a blade's base to tip); "
             "a cluster card (low LODs) flutters as a whole about one of its leaves' stalks",
        "A": "phase: a random 0..1 per branch (a leaf takes its twig's), to offset its motion",
    },
    "uv_maps": {
        "UVMap": "index 0: the material's own UVs",
        "WindPivot": "index 1: (x, y) of the pivot the vertex turns about: its branch's base, a leaf's stalk",
        "WindPivotZ": "index 2: (z of the pivot, level: 0 trunk, 1.. branches, one past the last for leaves)",
    },
    "space": "pivots are in the object's space, in Blender units and axes: convert them as the mesh is converted "
             "on export (centimetres and a mirrored Y for Unreal; Y up for Unity)",
    "unreal": "Vertex Color RGBA and TexCoord[1], TexCoord[2] in the material (FBX keeps UV maps in order)",
    "unity": "COLOR and TEXCOORD1, TEXCOORD2 (mesh.colors, mesh.uv2, mesh.uv3) in the shader",
}


def _int_attribute(mesh: bpy.types.Mesh, name: str) -> npt.NDArray[np.int64] | None:
    attribute = next((a for a in mesh.attributes if a.name == name), None)
    if not isinstance(attribute, bpy.types.IntAttribute):
        return None
    values = np.empty(len(mesh.vertices), dtype=np.int32)
    attribute.data.foreach_get("value", values)
    return values.astype(np.int64)


def _float_attribute(mesh: bpy.types.Mesh, name: str) -> F64 | None:
    attribute = next((a for a in mesh.attributes if a.name == name), None)
    if not isinstance(attribute, bpy.types.FloatAttribute):
        return None
    values = np.empty(len(mesh.vertices), dtype=np.float32)
    attribute.data.foreach_get("value", values)
    return values.astype(np.float64)


def _positions(mesh: bpy.types.Mesh) -> F64:
    co = np.empty(len(mesh.vertices) * 3, dtype=np.float32)
    mesh.vertices.foreach_get("co", co)
    return co.reshape(-1, 3).astype(np.float64)


def _mesh(obj: bpy.types.Object) -> bpy.types.Mesh:
    mesh = obj.data
    if not isinstance(mesh, bpy.types.Mesh):
        raise TypeError(f"{obj.name!r} is not a mesh object")
    if obj.mode == 'EDIT':
        raise ValueError(f"{obj.name!r} is in Edit mode, whose changes live in a separate copy; switch to Object mode")
    return mesh


def _set_float(mesh: bpy.types.Mesh, name: str, values: F64) -> None:
    existing = next((a for a in mesh.attributes if a.name == name), None)
    if existing is not None:
        mesh.attributes.remove(existing)
    attribute = mesh.attributes.new(name, 'FLOAT', 'POINT')
    assert isinstance(attribute, bpy.types.FloatAttribute)
    attribute.data.foreach_set("value", values.astype(np.float32))


def _set_uv(mesh: bpy.types.Mesh, name: str, per_vertex: F64, corner_vertex: npt.NDArray[np.int32]) -> None:
    layer = mesh.uv_layers.get(name) or mesh.uv_layers.new(name=name, do_init=False)
    if layer is None:
        raise ValueError(f"cannot add UV map {name!r}: the mesh has the most UV maps it can hold")
    layer.uv.foreach_set("vector", per_vertex[corner_vertex].astype(np.float32).reshape(-1))


def wind_weights(tree_obj: bpy.types.Object, skeleton: Skeleton) -> None:
    """
    Write wind data to a tree built by ``build_tree`` (or one of its LODs), laid out as
    ``WIND_LAYOUT`` says: colour attribute ``Wind`` (made the active and render colour), UV maps
    ``WindPivot`` and ``WindPivotZ`` (after the existing ones; ``UVMap`` stays active), and point
    attributes ``WIND_ATTRIBUTES``. A mesh without ``build_tree``'s attributes (a billboard) gets
    trunk sway only, about the object's origin.

    :param skeleton: The skeleton the tree was built from.
    :raises TypeError: If ``tree_obj`` is not a mesh object.
    :raises ValueError: If it is in Edit mode, or its branch indices are not the skeleton's.
    """
    mesh = _mesh(tree_obj)
    co = _positions(mesh)
    n = len(co)
    height = max(skeleton.height, 1e-6)
    depth = len(skeleton.species.levels)
    branch = _int_attribute(mesh, "branch")
    t = _float_attribute(mesh, "branch_t")
    leaf = _int_attribute(mesh, "leaf")
    trunk = np.clip(co[:, 2] / height, 0.0, 1.0) ** 1.5
    weight = np.zeros(n)
    flutter = np.zeros(n)
    phase = np.zeros(n)
    pivot = np.zeros((n, 3))
    level = np.zeros(n)
    if branch is not None and t is not None and leaf is not None:
        if n and (int(branch.max()) >= len(skeleton.branches) or int(branch.min()) < 0):
            raise ValueError(f"{tree_obj.name!r} was not built from this skeleton (branch indices out of range)")
        levels = np.array([b.level for b in skeleton.branches])
        bases = np.array([b.points[0] for b in skeleton.branches])
        ribbons = np.array([b.ribbon_width > 0.0 for b in skeleton.branches])
        phases = np.random.default_rng(skeleton.seed + 2654435761).random(len(skeleton.branches))
        own_level = levels[branch]
        weight = np.where(own_level > 0, (own_level - 1 + np.clip(t, 0.0, 1.0) ** 1.5) / max(depth - 1, 1), 0.0)
        weight = np.clip(weight, 0.0, 1.0)
        phase = phases[branch]
        pivot = bases[branch]
        level = own_level.astype(np.float64)
        is_leaf = leaf >= 0
        if is_leaf.any():
            leaves = skeleton.leaves
            index = leaf[is_leaf]
            stalk = leaves.positions[index]
            reach = np.linalg.norm(co[is_leaf] - stalk, axis=1) / np.maximum(leaves.sizes[index], 1e-6)
            flutter[is_leaf] = np.clip(reach, 0.0, 1.0)
            pivot[is_leaf] = stalk
            level[is_leaf] = depth
        blade = ribbons[branch] & ~is_leaf
        flutter[blade] = np.clip(t[blade], 0.0, 1.0) ** 2
    corner_vertex = np.empty(len(mesh.loops), dtype=np.int32)
    mesh.loops.foreach_get("vertex_index", corner_vertex)
    colors = mesh.color_attributes
    existing = colors.get("Wind")
    if existing is not None:
        colors.remove(existing)
    color = colors.new("Wind", 'FLOAT_COLOR', 'POINT')
    assert isinstance(color, bpy.types.FloatColorAttribute)
    color.data.foreach_set("color", np.stack((trunk, weight, flutter, phase), axis=1).astype(np.float32).reshape(-1))
    colors.active_color_name = "Wind"
    colors.default_color_name = "Wind"
    main = mesh.uv_layers.get("UVMap") or mesh.uv_layers.active
    _set_uv(mesh, "WindPivot", pivot[:, :2], corner_vertex)
    _set_uv(mesh, "WindPivotZ", np.stack((pivot[:, 2], level), axis=1), corner_vertex)
    if main is not None:
        mesh.uv_layers.active = main
        main.active_render = True
    for name, values in (("wind_trunk", trunk), ("wind_branch", weight), ("wind_leaf", flutter),
                         ("wind_phase", phase), ("wind_level", level)):
        _set_float(mesh, name, values)
    existing_pivot = next((a for a in mesh.attributes if a.name == "wind_pivot"), None)
    if existing_pivot is not None:
        mesh.attributes.remove(existing_pivot)
    vector = mesh.attributes.new("wind_pivot", 'FLOAT_VECTOR', 'POINT')
    assert isinstance(vector, bpy.types.FloatVectorAttribute)
    vector.data.foreach_set("vector", pivot.astype(np.float32).reshape(-1))
    mesh.update()


def preview_wind(
    tree_obj: bpy.types.Object,
    *,
    strength: float = 1.0,
    time: float = 0.0,
    direction: tuple[float, float] = (1.0, 0.0),
) -> F64:
    """
    The tree's vertices moved by a reference wind built on ``wind_weights``' data, for checks and
    snapshots (engines run their own): the trunk leans with the wind (by its weight, up to 3% of
    the height), branches swing about their pivots (by their weight and phase), leaves flutter
    along their normals. The mesh is not changed.

    :param strength: 0 (calm) to about 2 (a gale).
    :param time: Seconds into the wind's cycle.
    :param direction: The wind's heading in the XY plane.
    :return: (N, 3) object-space positions.
    :raises ValueError: If the tree has no wind data (run ``wind_weights`` first).
    """
    mesh = _mesh(tree_obj)
    names = ("wind_trunk", "wind_branch", "wind_leaf", "wind_phase")
    columns = [_float_attribute(mesh, name) for name in names]
    if any(c is None for c in columns):
        raise ValueError(f"{tree_obj.name!r} has no wind data: run wind_weights first")
    trunk, weight, flutter, phase = (c for c in columns if c is not None)
    pivot_attribute = next((a for a in mesh.attributes if a.name == "wind_pivot"), None)
    assert isinstance(pivot_attribute, bpy.types.FloatVectorAttribute)
    pivot = np.empty(len(mesh.vertices) * 3, dtype=np.float32)
    pivot_attribute.data.foreach_get("vector", pivot)
    co = _positions(mesh)
    height = float(co[:, 2].max() - min(float(co[:, 2].min()), 0.0)) or 1.0
    heading = np.array((direction[0], direction[1], 0.0))
    heading = heading / max(float(np.linalg.norm(heading)), 1e-9)
    normals = np.empty(len(mesh.vertices) * 3, dtype=np.float32)
    mesh.vertex_normals.foreach_get("vector", normals)
    sway = strength * (0.6 + 0.4 * math.sin(time * 1.3))
    swing = np.sin(time * 2.1 + 2.0 * math.pi * phase)
    flap = np.sin(time * 7.0 + 2.0 * math.pi * (phase + 0.37 * flutter))
    reach = np.linalg.norm(co - pivot.reshape(-1, 3), axis=1)
    offset = heading[None, :] * (0.03 * height * sway * trunk)[:, None]
    offset += (0.8 * heading + np.array((0.0, 0.0, 0.3)))[None, :] * (strength * 0.06 * reach * weight * swing)[:, None]
    offset += normals.reshape(-1, 3).astype(np.float64) * (strength * 0.02 * flutter * flap)[:, None]
    return co + offset
