# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
Where annotation strokes were drawn from. A circle round a thing lands partly on what is behind
it, so once the view has turned it only makes sense through the eye that drew it. The Agent
Bridge add-on calls ``watch`` after every redraw of a 3D view; ``agent.pointing`` asks ``drawn_from``.
Kept for the session, not in the file.
"""

from __future__ import annotations

__all__ = ("Seen", "drawn_from", "frame_of", "strokes_of", "watch")

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any, cast

import bpy
import numpy as np
import numpy.typing as npt

Floats = npt.NDArray[np.float64]
_Key = tuple[int, tuple[float, ...], tuple[float, ...]]

_MOST = 1000  # strokes remembered


@dataclass(frozen=True, eq=False)
class Seen:
    """A 3D view as it was: its matrices, its size in pixels and, looking through a camera, the corners of the
    camera's frame in it (shares of the view, lowest and highest)."""

    world_to_view: Floats
    to_clip: Floats
    width: int
    height: int
    perspective: bool
    frame: Floats | None

    def same(self, other: Seen) -> bool:
        return abs(self.width / self.height - other.width / other.height) < 0.01 \
            and np.allclose(self.world_to_view, other.world_to_view, atol=1e-4) \
            and np.allclose(self.to_clip, other.to_clip, atol=1e-4)


_views: dict[_Key, Seen] = {}
_known: set[_Key] = set()  # every stroke there was, so that new ones stand out
_count: tuple[int, int] = (0, 0)  # the annotation's id and how many strokes it had


def strokes_of(scene: bpy.types.Scene) -> Iterator[tuple[bpy.types.AnnotationLayer, bpy.types.AnnotationStroke]]:
    """The strokes that show at the current frame; hidden layers and the Measure tool's rulers aside."""
    notes = scene.annotation
    for layer in () if notes is None else notes.layers:
        if layer.annotation_hide or layer.is_ruler:
            continue
        frame = layer.active_frame
        if frame is None and len(layer.frames):  # not yet drawn since it was loaded or made
            before = [frame for frame in layer.frames if frame.frame_number <= scene.frame_current]
            frame = max(before, key=lambda frame: frame.frame_number) if before else layer.frames[0]
        for stroke in () if frame is None else frame.strokes:
            if len(stroke.points):
                yield layer, stroke


def _key(stroke: bpy.types.AnnotationStroke) -> _Key:
    first, last = (cast("tuple[float, ...]", tuple(cast(Any, stroke.points[k]).co)) for k in (0, -1))
    return len(stroke.points), first, last


def frame_of(camera: bpy.types.Object, to_clip: Floats) -> Floats | None:
    """The corners of a camera's frame in a view with the matrix ``to_clip`` from world space, in shares of the
    view from its upper left."""
    placed = camera.matrix_world.normalized()
    corners = [(placed @ corner)[:] for corner in
               cast(bpy.types.Camera, camera.data).view_frame(scene=bpy.context.scene)]
    clip = np.column_stack([np.array(corners), np.ones(4)]) @ to_clip.T
    if not (clip[:, 3] > 1e-9).all():
        return None
    shares = np.column_stack([0.5 + 0.5 * clip[:, 0] / clip[:, 3], 0.5 - 0.5 * clip[:, 1] / clip[:, 3]])
    return np.array([shares.min(axis=0), shares.max(axis=0)], dtype=np.float64)


def now(region: bpy.types.Region, sight: bpy.types.RegionView3D, space: bpy.types.SpaceView3D) -> Seen:
    """A 3D view in a window, as it is."""
    to_view = np.array(cast(Any, sight.view_matrix), dtype=np.float64)
    to_clip = np.array(cast(Any, sight.window_matrix), dtype=np.float64)
    through = space.camera if sight.view_perspective == 'CAMERA' else None
    return Seen(to_view, to_clip, max(region.width, 16), max(region.height, 16), bool(sight.is_perspective),
                None if through is None else frame_of(through, to_clip @ to_view))


def watch() -> None:
    """Remember the view for a stroke that was just drawn in it. Called as a 3D view is drawn."""
    global _count
    context = bpy.context
    scene = context.scene
    if scene is None or scene.annotation is None:
        return
    found = [stroke for _layer, stroke in strokes_of(scene)]
    before, _count = _count, (scene.annotation.session_uid, len(found))
    if _count == before or not found:
        return
    keys = {_key(stroke) for stroke in found}
    fresh = keys - _known
    _known.update(fresh)
    # Several at once are a file's that was opened or a script's: where from is not known.
    region, sight, space = context.region, context.region_data, context.space_data
    if len(fresh) != 1 or region is None or sight is None or not isinstance(space, bpy.types.SpaceView3D):
        return
    if len(_views) >= _MOST:
        del _views[next(iter(_views))]
    _views[fresh.pop()] = now(region, sight, space)


def drawn_from(stroke: bpy.types.AnnotationStroke) -> Seen | None:
    """The view a stroke was drawn in, if that was seen."""
    return _views.get(_key(stroke))
