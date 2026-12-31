# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""A few frames of the scene rendered small, beside each other in one picture."""

from __future__ import annotations

__all__ = ("draw",)

import tempfile
from collections.abc import Callable, Sequence
from contextlib import ExitStack
from pathlib import Path
from typing import Any, cast

import bpy

from . import image as _image
from . import render as _render
from .render import _aim_studio, _studio, _studio_world  # pyright: ignore[reportPrivateUsage]
from .snapshot import view_vectors


def draw(path: Path, frames: Sequence[int], look: Callable[[int], bpy.types.Object], *, view: str, size: int,
         samples: int) -> None:
    """
    Render some frames into one PNG. The scene is at the frame it was at afterwards.

    :param look: The camera for a frame. It is asked with the scene at that frame.
    :param view: Where from it is about seen (``agent.snapshot`` view): a scene without a light gets some for it.
    :param size: The longer side of each in pixels.
    :param samples: Cycles samples for each pixel.
    """
    scene = bpy.context.scene
    assert scene is not None
    now, sub = scene.frame_current, scene.frame_subframe
    with ExitStack() as undo:
        undo.callback(lambda: scene.frame_set(now, subframe=sub))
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
                _ = _render.still(one, camera=look(frame), quality="DRAFT", size=size, samples=samples)
                cells.append(_image.read(one, origin="TOP"))
    sheet = cells[0] if len(cells) == 1 else _image.grid(
        cells, columns=2 if len(cells) <= 4 else 3, origin="TOP", labels=[f"frame {frame}" for frame in frames])
    _ = _image.write(path, sheet[..., :3], origin="TOP")
