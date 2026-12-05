# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""Mesh health: one structured report of topology, intersection and UV problems."""

from __future__ import annotations

from contextlib import ExitStack
from typing import Any

import _agent
import bpy

from ._outline import outline_off
from ._result import returns

__all__ = ("report",)


def _world_scale(obj: bpy.types.Object) -> float:
    """Average linear scale of the object's world matrix (cube root of |det|)."""
    det = abs(obj.matrix_world.to_3x3().determinant())
    return det ** (1.0 / 3.0) if det > 0.0 else 1.0


@returns("object", "verts", "edges", "faces", "tris", "quads", "ngons", "poles", "boundary_edges",
          "non_manifold_edges", "wire_edges", "loose_verts", "degenerate_faces", "inconsistent_winding_edges",
          "islands", "self_intersections", "uv",
          nested={"poles": ("3", "5", "6+"), "self_intersections": ("pairs", "sample"),
                  "uv": ("map", "islands", "flipped_faces", "overlapping_faces", "out_of_bounds_faces",
                         "zero_area_faces", "texel_density", "area_distortion"),
                  "uv.texel_density": ("min", "max", "mean", "stdev"), "uv.area_distortion": ("mean", "max")})
def report(
    obj: bpy.types.Object,
    *,
    evaluated: bool = True,
    uv_map: str | None = None,
    check_uv: bool = True,
    texture_size: int = 0,
    self_intersections: bool = True,
    max_pairs: int = 100,
) -> dict[str, Any]:
    """
    Report everything that makes a mesh unfit for production.

    :param obj: A mesh object (or any object that converts to a mesh, e.g. a curve).
    :param evaluated: Inspect the result of modifiers (True) or the original mesh data. An
        ``agent.toon`` outline shell is left out: it is how the outline renders, not the mesh.
    :param uv_map: UV map to check; None uses the active UV map when the mesh has one.
    :param check_uv: Set False to skip all UV checks.
    :param texture_size: Texture size in pixels; > 0 adds texel density (px per metre, using the
        object's world scale).
    :param self_intersections: Test faces against each other.
    :param max_pairs: How many intersecting face pairs to list in ``self_intersections.sample``.
    :return: dict with ``object`` plus the keys of ``_agent.mesh_health``: verts, edges, faces,
        tris, quads, ngons, poles {"3", "5", "6+"} (interior vertices with valence != 4),
        boundary_edges, non_manifold_edges, wire_edges, loose_verts, degenerate_faces,
        inconsistent_winding_edges, islands, self_intersections {"pairs", "sample"} and uv
        {map, islands, flipped_faces, overlapping_faces, out_of_bounds_faces, zero_area_faces,
        texel_density {min, max, mean, stdev} | None, area_distortion {mean, max}} | None.
    """
    with ExitStack() as cleanup:
        if evaluated:
            _ = outline_off(obj, cleanup)  # a render effect, not the mesh
            source = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
        else:
            source = obj
        result = _report(obj, source, evaluated=evaluated, uv_map=uv_map, check_uv=check_uv,
                         texture_size=texture_size, self_intersections=self_intersections, max_pairs=max_pairs)

    uv = result.get("uv")
    if uv and uv.get("texel_density"):
        scale = _world_scale(obj)
        uv["texel_density"] = {k: v / scale for k, v in uv["texel_density"].items()}
    result["object"] = obj.name
    return result


def _report(obj: bpy.types.Object, source: bpy.types.Object, *, evaluated: bool, uv_map: str | None,
            check_uv: bool, texture_size: int, self_intersections: bool, max_pairs: int) -> dict[str, Any]:
    """``_agent.mesh_health`` on ``source``'s mesh (``obj``'s own data when not ``evaluated``)."""
    mesh: bpy.types.Mesh | None
    if isinstance(obj.data, bpy.types.Mesh) and not evaluated:
        mesh = obj.data
        owned = False
    else:
        try:
            mesh = source.to_mesh()
        except RuntimeError:
            mesh = None
        owned = mesh is not None
    if mesh is None:
        raise ValueError(f"object {obj.name!r} ({obj.type}) has no mesh geometry")

    try:
        name = uv_map
        if check_uv and name is None and mesh.uv_layers.active is not None:
            name = mesh.uv_layers.active.name
        result: dict[str, Any] = _agent.mesh_health(
            mesh,
            uv_map=name if check_uv else None,
            texture_size=texture_size,
            self_intersections=self_intersections,
            max_pairs=max_pairs,
        )
    finally:
        if owned:
            source.to_mesh_clear()
    return result
