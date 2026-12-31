# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
A picture's view as a camera of the scene, for who opens the file, renders it or goes on from there.
"""

from __future__ import annotations

__all__ = ("camera",)

from collections.abc import Callable
from functools import partial
from typing import Any, cast

import bpy
from mathutils import Matrix

from .._numbers import shown
from ._work import Work

_SENSOR = 36.0  # millimetres, as the lens of ``look`` is meant


def camera(work: Work, *, name: str = "Camera") -> dict[str, Any]:
    """Leave the view that the step is done in as the scene's camera, with the picture's size as the render's."""
    if not isinstance(cast(object, name), str) or not name:
        raise TypeError(f"name must be a name, not {shown(name)}")
    scene = bpy.context.scene
    assert scene is not None
    view, back = work.view, work.journal.ways
    there = bpy.data.objects.get(name)
    if there is not None and there.type != 'CAMERA':
        raise ValueError(f"name: {name!r} is a {there.type.lower()} already; give the camera another name")
    data = bpy.data.cameras.new(name)
    work.journal.made.append(data)
    if there is None:
        there = bpy.data.objects.new(name, data)
        cast(bpy.types.Collection, scene.collection).objects.link(there)
        work.journal.made.append(there)
    else:
        back.append(partial(_as_before, there, cast(bpy.types.Camera, there.data), there.matrix_world.copy()))
        there.data = data
    clip, placed = view.to_clip, view.view_to_world.copy()
    data.sensor_fit, data.sensor_width = 'HORIZONTAL', _SENSOR
    if view.perspective:
        data.lens = 0.5 * _SENSOR * float(clip[0, 0])
        # A part of a picture is seen past the middle of the lens.
        data.shift_x, data.shift_y = 0.5 * float(clip[0, 2]), 0.5 * float(clip[1, 2]) * view.height / view.width
        data.clip_start, data.clip_end = max(float(clip[2, 3] / (clip[2, 2] - 1.0)), 1e-3), float(clip[2, 3] / (clip[2, 2] + 1.0))
    else:
        data.type, data.ortho_scale = 'ORTHO', 2.0 / float(clip[0, 0])
        placed[:3, 3] -= placed[:3, 0] * clip[0, 3] / clip[0, 0] + placed[:3, 1] * clip[1, 3] / clip[1, 1]
        data.clip_end = 2.0 / abs(float(clip[2, 2]))
    there.matrix_world = Matrix(placed.tolist())
    render = scene.render
    for owner, field, value in ((scene, "camera", there), (render, "resolution_x", view.width), (render, "resolution_y", view.height),
                                (render, "resolution_percentage", 100)):
        back.append(_set(owner, field, value))
    bpy.context.view_layer.update()
    return {"made": there.name, "size": [view.width, view.height], **({"lens": round(data.lens, 1)} if view.perspective else {"metres_across": round(data.ortho_scale, 3)})}


def _set(owner: Any, field: str, value: object) -> Callable[[], None]:
    """Set it, and tell how to set it back."""
    before = getattr(owner, field)
    setattr(owner, field, value)
    return partial(setattr, owner, field, before)


def _as_before(obj: bpy.types.Object, data: bpy.types.Camera, matrix: Matrix) -> None:
    obj.data, obj.matrix_world = data, matrix
