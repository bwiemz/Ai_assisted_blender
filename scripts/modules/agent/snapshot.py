# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Multi-view diagnostic snapshots, rendered on the CPU (no GPU, window or scene changes).

Modes: CLAY (back faces tinted red), NORMAL (object normal as colour), ATTRIBUTE (a float
attribute on a blue-to-red ramp, or a colour attribute as stored), UV_CHECKER, ISLANDS, DEPTH.
Views use Blender axes: "front" looks along +Y (from -Y), "right" looks along -X (from +X),
"top" looks down -Z, "three_quarter" is front-right at 45 degrees azimuth, 20 degrees up.
"""

from __future__ import annotations

import math
import os
from collections.abc import Iterable, Sequence
from typing import Any

import _agent
import bpy
import numpy as np
from mathutils import Matrix, Vector

from ._result import returns

__all__ = (
    "MODES",
    "VIEWS",
    "multiview",
    "view_matrices",
    "view_pixels",
)

MODES: tuple[str, ...] = ("CLAY", "NORMAL", "ATTRIBUTE", "UV_CHECKER", "ISLANDS", "DEPTH")

#: View name -> (direction from the target to the camera, up vector).
VIEWS: dict[str, tuple[tuple[float, float, float], tuple[float, float, float]]] = {
    "front": ((0.0, -1.0, 0.0), (0.0, 0.0, 1.0)),
    "back": ((0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
    "right": ((1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
    "left": ((-1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
    "top": ((0.0, 0.0, 1.0), (0.0, 1.0, 0.0)),
    "bottom": ((0.0, 0.0, -1.0), (0.0, -1.0, 0.0)),
    "three_quarter": (
        (math.cos(math.radians(20)) * math.sin(math.radians(45)),
         -math.cos(math.radians(20)) * math.cos(math.radians(45)),
         math.sin(math.radians(20))),
        (0.0, 0.0, 1.0),
    ),
}

DEFAULT_VIEWS: tuple[str, ...] = ("front", "right", "back", "left", "top", "three_quarter")

_BACKGROUND = (0.18, 0.18, 0.18, 1.0)
#: Wire lines are drawn at this opacity so dense meshes keep their shading readable.
_WIRE_COLOR = (0.0, 0.0, 0.0, 0.55)


def _flatten(matrix: Matrix) -> list[float]:
    return [v for row in matrix for v in row]


def _world_bounds(objects: Sequence[bpy.types.Object], depsgraph: bpy.types.Depsgraph) -> tuple[Vector, float]:
    """
    Centre and radius of the combined world-space bounding boxes of the evaluated objects (the
    originals' matrices are stale until the depsgraph evaluates, e.g. right after a move).
    """
    evaluated = [obj.evaluated_get(depsgraph) for obj in objects]
    corners = [obj.matrix_world @ Vector(c) for obj in evaluated for c in obj.bound_box]
    lo = Vector((min(c.x for c in corners), min(c.y for c in corners), min(c.z for c in corners)))
    hi = Vector((max(c.x for c in corners), max(c.y for c in corners), max(c.z for c in corners)))
    centre = (lo + hi) * 0.5
    radius = max((hi - lo).length * 0.5, 1e-6)
    return centre, radius


def _cross(a: Vector, b: Vector) -> Vector:
    """3D cross product (``Vector.cross`` is typed to also return a float for 2D vectors)."""
    return Vector((a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x))


def _view_projection(view: str, centre: Vector, radius: float) -> tuple[Matrix, Matrix]:
    """View matrix (world to camera, camera looks down -Z) and orthographic projection."""
    if view not in VIEWS:
        raise ValueError(f"unknown view {view!r}; views: {', '.join(VIEWS)}")
    direction, up_hint = VIEWS[view]
    to_camera = Vector(direction).normalized()
    up = Vector(up_hint).normalized()
    forward = -to_camera
    right = _cross(forward, up).normalized()
    true_up = _cross(right, forward)
    eye = centre + to_camera * (radius * 2.0)
    back = -forward
    rotation = Matrix((
        (right.x, right.y, right.z),
        (true_up.x, true_up.y, true_up.z),
        (back.x, back.y, back.z),
    ))
    view_matrix = rotation.to_4x4()
    view_matrix.translation = -(rotation @ eye)

    near, far = radius * 0.5, radius * 3.5
    s = 1.0 / (radius * 1.05)
    projection = Matrix((
        (s, 0.0, 0.0, 0.0),
        (0.0, s, 0.0, 0.0),
        (0.0, 0.0, -2.0 / (far - near), -(far + near) / (far - near)),
        (0.0, 0.0, 0.0, 1.0),
    ))
    return view_matrix, projection


def _resolve(objects: Iterable[bpy.types.Object | str]) -> list[bpy.types.Object]:
    result: list[bpy.types.Object] = []
    for item in objects:
        obj = bpy.data.objects[item] if isinstance(item, str) else item
        if obj.type in {'MESH', 'CURVE', 'SURFACE', 'META', 'FONT', 'CURVES', 'POINTCLOUD'}:
            result.append(obj)
    if not result:
        raise ValueError("no objects with geometry to snapshot")
    return result


def view_matrices(lo: Sequence[float], hi: Sequence[float], view: str = "front") -> tuple[Matrix, Matrix]:
    """
    The view matrix (world to camera) and orthographic projection that ``view_pixels`` would
    frame objects whose world bounding box is ``lo``..``hi`` with, to draw any geometry
    (``_agent.raster_view``) in the same framing without objects in the scene.
    """
    low, high = Vector(lo), Vector(hi)
    return _view_projection(view, (low + high) * 0.5, max((high - low).length * 0.5, 1e-6))


def view_pixels(
    objects: Iterable[bpy.types.Object | str],
    view: str = "front",
    mode: str = "CLAY",
    *,
    size: int = 384,
    wire: bool = False,
    attribute: str | None = None,
    uv_map: str | None = None,
) -> np.ndarray:
    """
    Render one view of the evaluated objects.

    :param wire: Draw mesh edges on top (depth tested), except on meshes with more edges than
        the view has pixels: their wire would cover them completely.
    :return: uint8 array of shape (size, size, 4), rows bottom first (Blender pixel order).
    """
    return _render(objects, view, mode, size=size, wire=wire, attribute=attribute, uv_map=uv_map)[0]


def _render(
    objects: Iterable[bpy.types.Object | str],
    view: str,
    mode: str,
    *,
    size: int,
    wire: bool,
    attribute: str | None,
    uv_map: str | None,
) -> tuple[np.ndarray, list[str]]:
    """``view_pixels``, and the names of the objects whose wire was too dense to draw."""
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}; modes: {', '.join(MODES)}")
    objs = _resolve(objects)
    depsgraph = bpy.context.evaluated_depsgraph_get()
    centre, radius = _world_bounds(objs, depsgraph)
    view_matrix, projection = _view_projection(view, centre, radius)

    color = np.empty((size, size, 4), dtype=np.uint8)
    color[:, :] = [round(c * 255) for c in _BACKGROUND]
    depth = np.full(size * size, np.inf, dtype=np.float32)
    wire_skipped: list[str] = []
    for index, obj in enumerate(objs):
        obj_eval = obj.evaluated_get(depsgraph)
        mesh = obj_eval.to_mesh()
        if mesh is None:
            continue
        try:
            # More edges than pixels: lines a pixel or less long that cover the whole surface
            # (a 25M-face mesh came out black), and most of the snapshot's time.
            draw_wire = wire and len(mesh.edges) <= size * size
            if wire and not draw_wire:
                wire_skipped.append(obj.name)
            object_to_view = view_matrix @ obj_eval.matrix_world
            _agent.raster_view(
                mesh,
                _flatten(projection @ object_to_view),
                size,
                size,
                mode,
                view_matrix=_flatten(object_to_view),
                attribute=attribute,
                uv_map=uv_map,
                wire=draw_wire,
                wire_color=_WIRE_COLOR,
                background=_BACKGROUND,
                color_buffer=color,
                depth_buffer=depth,
                id_seed=index,
            )
        finally:
            obj_eval.to_mesh_clear()
    return color, wire_skipped


def _save_png(pixels: np.ndarray, filepath: str) -> None:
    height, width = pixels.shape[:2]
    image = bpy.data.images.new("agent_snapshot_tmp", width, height, alpha=True)
    try:
        flat = (pixels.astype(np.float32) / 255.0).ravel()
        # foreach_set takes any buffer (the fast path); the stub only lists Sequence.
        image.pixels.foreach_set(flat)  # pyright: ignore[reportArgumentType]
        image.filepath_raw = filepath
        image.file_format = 'PNG'
        image.save()
    finally:
        bpy.data.images.remove(image)


_snapshot_counter = 0


@returns("filepath", "width", "height", "cells", "wire_skipped")
def multiview(
    objects: Iterable[bpy.types.Object | str],
    *,
    views: Sequence[str] = DEFAULT_VIEWS,
    modes: Sequence[str] = ("CLAY",),
    size: int = 384,
    wire: bool = True,
    attribute: str | None = None,
    uv_map: str | None = None,
    filepath: str | None = None,
) -> dict[str, Any]:
    """
    Render a contact sheet: one row per mode, one column per view, each cell ``size`` pixels.

    :param objects: Objects (or names); their evaluated geometry is drawn together.
    :param views: Names from ``VIEWS``.
    :param modes: Names from ``MODES``. ATTRIBUTE needs ``attribute``.
    :param wire: Draw mesh edges on top (depth tested), except on meshes with more edges than a
        cell has pixels: their wire would cover them completely, so they are drawn shaded only.
    :param filepath: PNG path; default ``<bpy.app.tempdir>/agent_snapshot_<n>.png``.
    :return: {"filepath", "width", "height", "cells": [[view, mode], ...], "wire_skipped": [names]}
        with cells in reading order (first row left to right, then the next row), and the objects
        drawn without their wire.
    """
    global _snapshot_counter
    objs = _resolve(objects)
    rows, cols = len(modes), len(views)
    if rows == 0 or cols == 0:
        raise ValueError("need at least one view and one mode")
    sheet = np.zeros((rows * size, cols * size, 4), dtype=np.uint8)
    cells: list[list[str]] = []
    wire_skipped: list[str] = []
    for r, mode in enumerate(modes):
        for c, view in enumerate(views):
            cell, skipped = _render(
                objs, view, mode, size=size, wire=wire, attribute=attribute, uv_map=uv_map)
            wire_skipped.extend(name for name in skipped if name not in wire_skipped)
            # Row 0 is the top of the picture; pixel rows are stored bottom first.
            top = (rows - 1 - r) * size
            sheet[top:top + size, c * size:(c + 1) * size] = cell
            cells.append([view, mode])

    if filepath is None:
        _snapshot_counter += 1
        filepath = os.path.join(bpy.app.tempdir or "/tmp", f"agent_snapshot_{_snapshot_counter}.png")
    _save_png(sheet, filepath)
    return {"filepath": filepath, "width": cols * size, "height": rows * size, "cells": cells,
            "wire_skipped": wire_skipped}
