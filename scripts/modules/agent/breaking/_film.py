# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""A break in a few pictures beside each other: before it, just after, on its way, and how it comes to lie."""

from __future__ import annotations

__all__ = ("frames_of", "strip")

import math
import tempfile
from contextlib import ExitStack
from pathlib import Path
from typing import Any, cast

import bpy
import numpy as np
from mathutils import Vector

from .. import image as _image
from .. import render as _render
from ..render import _aim_studio, _place, _studio, _studio_world  # pyright: ignore[reportPrivateUsage]
from ..snapshot import view_vectors
from ._out import Broken, rest_of


def frames_of(broken: Broken, count: int, fps: float) -> list[int]:
    """Frames that tell how it breaks: most of them soon after the blow, when most happens."""
    record = broken.record
    if record.get("breaks_at") is None:
        scene = bpy.context.scene
        assert scene is not None
        return [scene.frame_current]
    first, last = int(record["breaks_at"]), int(record["frames"][1])
    if count == 1:
        return [last]
    after = np.geomspace(min(0.12 * fps, last - first + 1.0), max(last - first, 1), count - 1)
    return list(dict.fromkeys([first - 1, *(first + round(float(step)) for step in after)]))


def _spread(broken: Broken, frames: list[int]) -> tuple[Vector, float]:
    """The middle and the size of what is to be seen: what flies far off may leave the picture."""
    scene = bpy.context.scene
    assert scene is not None
    home = broken.empty.matrix_world  # until it breaks its pieces are hidden, and Blender does not say where they are
    places = [tuple((home @ rest_of(piece)).translation[:]) for piece in broken.pieces]
    if len(frames) > 1:
        scene.frame_set(frames[-1])
        places += [tuple(piece.matrix_world.translation[:]) for piece in broken.pieces]
    points = np.array(places)
    low, high = np.quantile(points, 0.06, axis=0), np.quantile(points, 0.94, axis=0)
    middle = (low + high) / 2.0
    piece = max((max(piece.dimensions[:]) for piece in broken.pieces), default=1.0)
    return Vector(middle.tolist()), float(np.linalg.norm(high - low)) / 2.0 + 0.5 * piece


def strip(broken: Broken, path: Path, count: int, size: int, samples: int) -> tuple[list[int], str]:
    """
    Draw it, through the scene's camera, or from where the blow came when there is none.

    :return: The frames, and whose view it is: ``SCENE`` or ``OWN``.
    """
    scene = bpy.context.scene
    assert scene is not None
    frames = frames_of(broken, count, scene.render.fps / scene.render.fps_base)
    now, sub = scene.frame_current, scene.frame_subframe
    with ExitStack() as undo:
        undo.callback(lambda: scene.frame_set(now, subframe=sub))
        way = Vector((0.0, 1.0, 0.0)) if not broken.record.get("toward") else Vector(broken.record["toward"])
        view = f"az{(math.degrees(math.atan2(-way.x, way.y)) + 32.0) % 360.0:.0f}el16"
        camera, whose = scene.camera, "SCENE"
        if camera is None:
            data = bpy.data.cameras.new(".agent_break")
            undo.callback(lambda: bpy.data.cameras.remove(data))
            camera = bpy.data.objects.new(".agent_break", data)
            scene.collection.objects.link(camera)
            middle, radius = _spread(broken, frames)
            wide = scene.render.resolution_x / max(scene.render.resolution_y, 1)
            _place(camera, view, middle, radius * max(wide, 1.0), 50.0)
            whose = "OWN"
        if not any(obj.type == 'LIGHT' and not obj.hide_render for obj in scene.objects):
            world, studio = scene.world, _studio_world()
            scene.world = studio
            undo.callback(lambda: bpy.data.worlds.remove(studio))
            undo.callback(lambda: setattr(scene, "world", world))
            suns = _studio(scene)
            undo.callback(lambda: bpy.data.batch_remove(cast(Any, [sun.data for sun in suns])))
            _aim_studio(suns, view_vectors(view)[0])
        cells: list[Any] = []
        with tempfile.TemporaryDirectory() as folder:
            for k, frame in enumerate(frames):
                scene.frame_set(frame)
                one = Path(folder, f"{k}.png")
                _ = _render.still(one, camera=camera, quality="DRAFT", size=size, samples=samples)
                cells.append(_image.read(one, origin="TOP"))
    sheet = cells[0] if len(cells) == 1 else _image.grid(
        cells, columns=2 if len(cells) <= 4 else 3, origin="TOP", labels=[f"frame {frame}" for frame in frames])
    _ = _image.write(path, sheet[..., :3], origin="TOP")
    return frames, whose
