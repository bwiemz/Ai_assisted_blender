# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
LOD chains for any mesh: each level a collapse-decimated copy of the mesh with a share of its
triangles, its UV seams and material borders kept where they are so textures do not swim.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from itertools import pairwise
from typing import Any

import bpy
import numpy as np

from .._numbers import finite, shown
from .._result import returns
from ._records import owned

__all__ = (
    "lod_record",
    "make_lods",
    "triangle_count",
)

_LOCK_GROUP = "_agent_lod_lock"
_TEMP_NAME = "_agent_lod_temp"
#: A level more than this over its triangle budget is decimated again with its seams held less firmly.
_OVER = 0.1


def triangle_count(mesh: bpy.types.Mesh) -> int:
    """Triangles in ``mesh`` (each face of n sides is n - 2)."""
    sides = np.zeros(len(mesh.polygons), dtype=np.int64)
    mesh.polygons.foreach_get("loop_total", sides)
    return int(np.sum(sides - 2))


def _seam_vertices(mesh: bpy.types.Mesh) -> np.ndarray:
    """Vertices on a UV seam (corners with different UVs, in any map) or between materials."""
    n = len(mesh.vertices)
    corners = np.zeros(len(mesh.loops), dtype=np.int64)
    mesh.loops.foreach_get("vertex_index", corners)
    seam = np.zeros(n, dtype=bool)

    def differs(values: np.ndarray) -> np.ndarray:
        low = np.full(n, np.inf)
        high = np.full(n, -np.inf)
        np.minimum.at(low, corners, values)
        np.maximum.at(high, corners, values)
        return (high - low) > 1e-6

    for layer in mesh.uv_layers:
        uv = np.zeros(len(mesh.loops) * 2, dtype=np.float64)
        layer.uv.foreach_get("vector", uv)
        seam |= differs(uv[0::2]) | differs(uv[1::2])
    if len(mesh.materials) > 1:
        sides = np.zeros(len(mesh.polygons), dtype=np.int64)
        mesh.polygons.foreach_get("loop_total", sides)
        materials = np.zeros(len(mesh.polygons), dtype=np.int64)
        mesh.polygons.foreach_get("material_index", materials)
        seam |= differs(np.repeat(materials, sides).astype(np.float64))
    return seam


def _decimated(mesh: bpy.types.Mesh, ratio: float, seams: np.ndarray, hold: float) -> bpy.types.Mesh:
    """
    A collapse-decimated copy of ``mesh`` with about ``ratio`` of its triangles. ``hold`` 1 locks
    the ``seams`` vertices (no edge of theirs collapses), less only discourages collapsing them,
    0 ignores them.
    """
    copy = mesh.copy()
    assert copy is not None
    temp = bpy.data.objects.new(_TEMP_NAME, copy)
    scene = bpy.context.scene
    scene.collection.objects.link(temp)
    try:
        modifier = temp.modifiers.new("decimate", 'DECIMATE')
        assert isinstance(modifier, bpy.types.DecimateModifier)
        modifier.decimate_type = 'COLLAPSE'
        modifier.ratio = ratio
        if hold > 0.0 and seams.any():
            group = temp.vertex_groups.new(name=_LOCK_GROUP)
            group.add(np.flatnonzero(seams).tolist(), hold, 'REPLACE')
            # Decimate's weights say how freely a vertex collapses: inverted, a seam vertex held
            # fully gets 0, which keeps its edges; held partly, a cost for collapsing them.
            modifier.vertex_group = _LOCK_GROUP
            modifier.invert_vertex_group = True
            modifier.vertex_group_factor = 10.0
        depsgraph = bpy.context.evaluated_depsgraph_get()
        depsgraph.update()
        result = bpy.data.meshes.new_from_object(temp.evaluated_get(depsgraph), preserve_all_data_layers=True,
                                                 depsgraph=depsgraph)
    finally:
        bpy.data.objects.remove(temp)
        bpy.data.meshes.remove(copy)
    return result


def _numbers(name: str, values: object, count: int | None = None) -> list[float]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise TypeError(f"{name} must be a list of numbers, not {type(values).__name__}")
    out: list[float] = []
    for value in values:
        if not isinstance(value, (int, float)) or isinstance(value, bool) or not finite(value):
            raise ValueError(f"{name} must hold finite numbers, not {shown(value)}")
        out.append(float(value))
    if count is not None and len(out) != count:
        raise ValueError(f"{name} must have one value per level ({count}), not {len(out)}")
    if any(b >= a for a, b in pairwise(out)) or any(v <= 0.0 for v in out):
        raise ValueError(f"{name} must be positive and fall from level to level, not {out}")
    return out


def _remove_old(obj: bpy.types.Object) -> None:
    """Remove the LOD levels an earlier ``make_lods`` made of ``obj``."""
    for other in owned(obj.name, "agent_lod"):
        if other is obj:
            continue
        mesh = other.data
        bpy.data.objects.remove(other)
        if isinstance(mesh, bpy.types.Mesh) and mesh.users == 0:
            bpy.data.meshes.remove(mesh)


def make_lods(
    obj: bpy.types.Object,
    *,
    ratios: Sequence[float] = (1.0, 0.5, 0.25, 0.125),
    screen_sizes: Sequence[float] | None = None,
) -> list[bpy.types.Object]:
    """
    A LOD chain for mesh object ``obj``: LOD0 is ``obj`` itself; each later level is a copy (named
    ``<name>_LOD<n>``, at ``obj``'s transform, in its collections, with its modifiers, materials
    and vertex groups) whose mesh is collapse-decimated to ``ratios[n]`` of LOD0's triangles. The
    mesh as stored is decimated (before modifiers; shape keys are dropped). Vertices on UV seams
    and between materials stay where they are; if that keeps a level more than 10% over its
    budget, they are only discouraged from moving, then let go (``agent_lod["seams"]`` says
    which: ``kept``, ``eased`` or ``moved``). Running it again replaces the levels it made.

    Each level records ``agent_lod``: ``of`` (LOD0's name), ``level``, ``triangles``, ``ratio``
    (asked), ``screen_size`` and ``seams``.

    :param ratios: Shares of LOD0's triangles, the first 1.0, falling.
    :param screen_sizes: The screen size (share of the screen's height, as Unreal measures it) below
        which each level shows; default ``sqrt(ratio)``, which keeps triangles per screen area level.
    :return: The levels, LOD0 first.
    """
    if not isinstance(obj, bpy.types.Object) or not isinstance(obj.data, bpy.types.Mesh):  # pyright: ignore[reportUnnecessaryIsInstance] (MCP callers send any JSON type)
        raise TypeError(f"obj must be a mesh object, not {getattr(obj, 'name', type(obj).__name__)!r}")
    if obj.mode == 'EDIT':
        raise ValueError(f"{obj.name!r} is in Edit mode, whose changes live in a separate copy; switch to Object mode")
    shares = _numbers("ratios", ratios)
    if not 1 <= len(shares) <= 8 or shares[0] != 1.0:
        raise ValueError(f"ratios must be 1 to 8 shares, the first 1.0 (LOD0 itself), not {shares}")
    sizes = [math.sqrt(r) for r in shares] if screen_sizes is None else _numbers("screen_sizes", screen_sizes,
                                                                                  len(shares))
    mesh = obj.data
    base = triangle_count(mesh)
    if base == 0:
        raise ValueError(f"{obj.name!r} has no faces to decimate")
    _remove_old(obj)
    seams = _seam_vertices(mesh)
    chain = [obj]
    made: list[bpy.types.Object] = []
    try:
        for level, (ratio, size) in enumerate(zip(shares, sizes, strict=True)):
            if level == 0:
                continue
            budget = base * ratio
            reduced: bpy.types.Mesh | None = None
            how = "kept"
            for hold, label in ((1.0, "kept"), (0.5, "eased"), (0.0, "moved")):
                if reduced is not None:
                    bpy.data.meshes.remove(reduced)
                reduced = _decimated(mesh, ratio, seams, hold)
                how = label
                if triangle_count(reduced) <= budget * (1.0 + _OVER):
                    break
            assert reduced is not None
            reduced.name = f"{obj.name}_LOD{level}"
            lod = obj.copy()
            assert lod is not None
            lod.data = reduced
            lod.name = f"{obj.name}_LOD{level}"
            made.append(lod)
            for collection in list(obj.users_collection) or [bpy.context.scene.collection]:
                collection.objects.link(lod)
            lock = lod.vertex_groups.get(_LOCK_GROUP)
            if lock is not None:
                lod.vertex_groups.remove(lock)
            for key in [k for k in lod.keys() if k.startswith("agent_") and k != "agent_lod"]:  # noqa: SIM118 (an ID's custom properties)
                del lod[key]  # LOD0's own records (collision, sockets) are not the level's
            lod["agent_lod"] = {"of": obj.name, "level": level, "triangles": triangle_count(reduced), "ratio": ratio,
                                "screen_size": size, "seams": how}
            chain.append(lod)
    except BaseException:
        for lod in made:
            data = lod.data
            bpy.data.objects.remove(lod)
            if isinstance(data, bpy.types.Mesh) and data.users == 0:
                bpy.data.meshes.remove(data)
        raise
    obj["agent_lod"] = {"of": obj.name, "level": 0, "triangles": base, "ratio": 1.0, "screen_size": sizes[0],
                        "seams": "kept"}
    return chain


@returns("of", "level", "triangles", "ratio", "screen_size", "seams")
def lod_record(obj: bpy.types.Object) -> dict[str, Any] | None:
    """``obj``'s ``agent_lod`` record as plain data, if ``make_lods`` made or chained it."""
    record = obj.get("agent_lod")
    if record is None or not hasattr(record, "to_dict"):
        return None
    return dict(record.to_dict())
