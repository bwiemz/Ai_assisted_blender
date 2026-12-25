# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""
Bring what was made into view: all of it, in the part of the 3D view that the sidebar and the toolbar leave free, and
only when it is not to be seen there already. Blender's own *Frame Selected* counts the part under the sidebar in, and
needs to be started from the view, not from a button beside it.
"""

from __future__ import annotations

__all__ = (
    "bring_into_view",
    "fitted",
    "inside",
)

from collections.abc import Sequence
from typing import Any

import bpy
import numpy as np
import numpy.typing as npt
from mathutils import Vector

Floats = npt.NDArray[np.float64]

#: How much of the free part the things fill, at the most.
_FILL = 0.86
#: The regions that lie over the view, by the side they are on.
_SIDES = {'LEFT': 0, 'RIGHT': 1, 'BOTTOM': 2, 'TOP': 3}


def _on_screen(points: Floats, distance: float, scale: Floats, *, perspective: bool) -> Floats:
    """Where points go (-1 to 1 across the view), given along its right, up and back from what it looks at."""
    away = distance - points[:, 2:] if perspective else np.ones((len(points), 1))
    shown: Floats = np.where(away > 1e-6, points[:, :2] * scale / np.maximum(away, 1e-6), np.inf)
    return shown


def inside(points: Floats, distance: float, scale: Floats, free: Floats, *, perspective: bool) -> bool:
    """
    Whether all points are seen in the free part of a view.

    :param points: Along the view's right, up and back, from the point it looks at.
    :param distance: From the eye to that point.
    :param scale: What a length at distance 1 (without ``perspective``: anywhere) is of half the view, across and up.
    :param free: The free part: its left, right, bottom and top, each -1 to 1 of the view.
    """
    shown = _on_screen(points, distance, scale, perspective=perspective)
    return bool(np.all((shown >= free[[0, 2]]) & (shown <= free[[1, 3]])))


def fitted(points: Floats, scale: Floats, free: Floats, *, perspective: bool) -> tuple[Floats, float]:
    """
    The place to look at, along the view's right, up and back, and how far from it to be, for the points to fill the
    free part. ``scale`` without ``perspective`` is that of distance 1; the rest is as in :func:`inside`.
    """
    low, high = points.min(axis=0), points.max(axis=0)
    middle, size = (low + high) / 2.0, np.maximum(high - low, 1e-3)
    centre, half = (free[[0, 2]] + free[[1, 3]]) / 2.0, (free[[1, 3]] - free[[0, 2]]) / 2.0 * _FILL
    part = np.column_stack([centre - half, centre + half]).ravel()  # left, right, bottom, top
    distance = float(np.max(scale * size[:2] / 2.0 / half))
    while True:
        # What is looked at is off the middle of the things by as much as the free part is off the view's.
        at = middle - np.append(centre * distance / scale, 0.0)
        now = scale if perspective else scale / distance
        if inside(points - at, distance, now, part, perspective=perspective):
            return at, distance
        distance *= 1.02


def _free(area: bpy.types.Area, window: bpy.types.Region) -> Floats:
    """The part of a view that no other region lies over: left, right, bottom and top, -1 to 1."""
    edges = [window.x, window.x + window.width, window.y, window.y + window.height]
    for region in area.regions:
        side = _SIDES.get(region.alignment)
        if side is None or region.type == 'WINDOW' or min(region.width, region.height) <= 1:
            continue
        # Its edge towards the middle; one that lies beside the view, not over it, changes nothing.
        start, length = (region.x, region.width) if side < 2 else (region.y, region.height)
        edges[side] = min(edges[side], start) if side % 2 else max(edges[side], start + length)
    across, up = (np.asarray(edges[k:k + 2], dtype=np.float64) for k in (0, 2))
    return np.concatenate([(across - window.x) / window.width, (up - window.y) / window.height]) * 2.0 - 1.0


def _corners(context: bpy.types.Context, objects: Sequence[bpy.types.Object]) -> Floats:
    """The corners of the boxes round objects, in the world."""
    context.view_layer.update()
    graph = context.evaluated_depsgraph_get()
    return np.array([obj.matrix_world @ Vector(corner) for obj in objects
                     for corner in obj.evaluated_get(graph).bound_box], dtype=np.float64).reshape(-1, 3)


def bring_into_view(context: bpy.types.Context, objects: Sequence[bpy.types.Object], *, always: bool = False) -> bool:
    """
    Turn a 3D view to objects, without changing the side it looks from. A view through the camera stays.

    :param always: Also when all of them are to be seen already.
    :return: Whether the view changed.
    """
    area, space = context.area, context.space_data
    if area is None or not isinstance(space, bpy.types.SpaceView3D) or not objects:
        return False
    window: Any = next((region for region in area.regions if region.type == 'WINDOW'), None)
    view: Any = space.region_3d
    if window is None or view is None or view.view_perspective == 'CAMERA' or min(window.width, window.height) <= 1:
        return False
    free = _free(area, window)
    scale = np.array([view.window_matrix[0][0], view.window_matrix[1][1]], dtype=np.float64)
    if np.any(scale <= 0.0) or free[1] - free[0] < 0.2 or free[3] - free[2] < 0.2:
        return False  # not drawn yet, or next to nothing of it is free
    axes = np.array(view.view_rotation.to_matrix(), dtype=np.float64)  # its right, up and back, as columns
    points = _corners(context, objects) @ axes
    if not np.all(np.isfinite(points)):
        return False
    perspective: bool = view.is_perspective
    at = np.array(view.view_location, dtype=np.float64) @ axes
    if not always and inside(points - at, view.view_distance, scale, free, perspective=perspective):
        return False
    at, distance = fitted(points, scale if perspective else scale * view.view_distance, free, perspective=perspective)
    view.view_location, view.view_distance = axes @ at, distance
    space.clip_end = max(space.clip_end, 4.0 * distance)
    return True
