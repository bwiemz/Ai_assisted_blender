# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# The bpy stubs leave custom properties, nodes and collections untyped.
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
The light that comes from no lamp: a picture of the scene's sky for the game, and how bright it is in the shade, in
the open and where the game begins. An engine that draws sixty pictures in a second does not follow light from wall to
wall; Cycles does, once, for a tiny picture all round.
"""

from __future__ import annotations

import math
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import bpy
import numpy as np
import numpy.typing as npt

from .. import image as _image
from ..export._fingerprint import digest

__all__ = ("Sky", "Sun", "inside", "sky_of")

Pixels = npt.NDArray[np.float32]
Colour = tuple[float, float, float]

#: How wide the sky's picture is, and the first look at it that says whether it changed.
_WIDE, _GLANCE = 2048, 64
#: Brighter than so many times the rest of the sky is the sun.
_SUN = 40.0


@dataclass
class Sun:
    """A sun that shines from the picture of the sky itself: where it stands, and what light it gives."""

    toward: tuple[float, float, float]
    colour: Colour
    #: What a white surface facing it shows.
    energy: float


@dataclass
class Sky:
    """What is around everything."""

    #: The picture, as a file Godot reads (``.hdr``); empty for a sky of one colour.
    picture: bytes
    #: What the sky is like in one colour, and what light it gives in the open.
    colour: Colour
    open: Colour
    sun: Sun | None
    print: str


def _drawn(scene: bpy.types.Scene, wide: int, samples: int, *, bounces: int = 0) -> Pixels | None:
    """A picture all round from the scene's camera, top first, with -Y in its middle; None where Cycles cannot."""
    render: Any = scene.render
    with tempfile.TemporaryDirectory(prefix="agent_play_") as spare:
        path = Path(spare) / "sky.exr"
        try:
            render.engine, render.filepath, render.use_file_extension = 'CYCLES', str(path), False
            render.resolution_x, render.resolution_y, render.resolution_percentage = wide, wide // 2, 100
            render.use_border = render.use_compositing = render.use_sequencer = render.film_transparent = False
            render.use_motion_blur = render.use_freestyle = False
            render.image_settings.file_format = 'OPEN_EXR'
            cycles: Any = getattr(scene, "cycles")  # noqa: B009
            cycles.device, cycles.samples, cycles.use_denoising, cycles.seed = 'CPU', samples, False, 0
            cycles.use_adaptive_sampling = False
            if bounces:
                cycles.max_bounces, cycles.sample_clamp_indirect, cycles.sample_clamp_direct = bounces, 10.0, 0.0
            if 'FINISHED' not in bpy.ops.render.render(write_still=True, scene=scene.name):
                return None
            pixels = _image.read(path, origin="TOP")[..., :3]
        except (OSError, RuntimeError, AttributeError, TypeError, ValueError):
            return None
    return np.nan_to_num(np.clip(pixels, 0.0, 1e6), nan=0.0, posinf=1e6).astype(np.float32)


def _eye(scene: bpy.types.Scene, at: Sequence[float]) -> tuple[bpy.types.Object, bpy.types.Camera]:
    data = bpy.data.cameras.new("Agent Play")
    eye = bpy.data.objects.new("Agent Play", data)
    data.type = 'PANO'
    cast(Any, data).panorama_type = 'EQUIRECTANGULAR'
    data.clip_start, data.clip_end = 0.01, 1e5
    eye.location, eye.rotation_euler = tuple(at), (math.pi / 2.0, 0.0, math.pi)
    scene.collection.objects.link(eye)
    scene.camera = eye
    return eye, data


def _of_world(world: bpy.types.World, wide: int) -> Pixels | None:
    scene = bpy.data.scenes.new("Agent Play")
    eye, data = _eye(scene, (0.0, 0.0, 0.0))
    try:
        scene.world = world
        return _drawn(scene, wide, 1 if wide > _GLANCE else 4)
    finally:
        bpy.data.objects.remove(eye)
        bpy.data.cameras.remove(data)
        bpy.data.scenes.remove(scene)


def _all_round(pixels: Pixels) -> npt.NDArray[np.float64]:
    """How much of the whole round each row's pixels take."""
    rows = (np.arange(len(pixels)) + 0.5) / len(pixels) * math.pi
    weight = np.sin(rows)
    return weight / (weight.sum() * pixels.shape[1])


def _mean(pixels: Pixels) -> Colour:
    """The mean of all that is seen round about."""
    found = np.einsum("ijk,i->k", pixels.astype(np.float64), _all_round(pixels))
    return float(found[0]), float(found[1]), float(found[2])


def _above(pixels: Pixels) -> Colour:
    """What a sky gives a thing that stands on the ground: mostly its upper half."""
    half = len(pixels) // 2
    rows = (np.arange(len(pixels)) + 0.5) / len(pixels) * math.pi
    weight = np.sin(rows) * np.where(np.arange(len(pixels)) < half, 0.85, 0.15)
    found = np.einsum("ijk,i->k", pixels.astype(np.float64), weight / (weight.sum() * pixels.shape[1]))
    return float(found[0]), float(found[1]), float(found[2])


def _without_sun(pixels: Pixels) -> tuple[Pixels, Sun | None]:
    """The sky without what is far brighter than the rest of it, which gives light of its own."""
    bright = pixels.max(axis=2)
    lit = bright[: max(len(bright) // 2, 1)]
    usual = float(np.percentile(lit[lit > 0.0], 90)) if (lit > 0.0).any() else 0.0
    limit = _SUN * usual
    mask = bright > limit
    if usual <= 0.0 or not mask.any() or mask.mean() > 0.01:
        return pixels, None
    out = pixels.copy()
    out[mask] *= (limit / bright[mask])[:, None]
    # Each pixel's part of the round (sr) times what it shines beyond the rest.
    share = _all_round(pixels)[:, None] * 4.0 * math.pi
    more = (pixels - out).astype(np.float64) * share[..., None]
    light = more.reshape(-1, 3).sum(axis=0)
    rows, columns = np.nonzero(mask)
    weight = more[rows, columns].sum(axis=1)
    up = math.pi * (rows + 0.5) / len(pixels)
    turn = 2.0 * math.pi * (columns + 0.5) / pixels.shape[1]  # 0 at the left edge: +Y, then -X by way of the middle
    ways = np.stack([np.sin(up) * np.sin(turn), np.sin(up) * np.cos(turn), np.cos(up)], axis=1)
    toward = (ways * weight[:, None]).sum(axis=0)
    toward /= max(float(np.linalg.norm(toward)), 1e-9)
    most = float(light.max())
    if most / math.pi < 0.02:
        return out, None
    return out, Sun((float(toward[0]), float(toward[1]), float(toward[2])),
                    (float(light[0]) / most, float(light[1]) / most, float(light[2]) / most), most / math.pi)


def _hdr(pixels: Pixels) -> bytes:
    """A picture as a Radiance file: three numbers and what to multiply them by for each pixel."""
    most = pixels.max(axis=2)
    _share, power = np.frexp(np.maximum(most, 1e-32))
    scale = np.where(most > 1e-32, np.ldexp(256.0, -power), 0.0)
    out = np.zeros((*most.shape, 4), dtype=np.uint8)
    out[..., :3] = np.clip(pixels * scale[..., None], 0.0, 255.0).astype(np.uint8)
    out[..., 3] = np.where(most > 1e-32, power + 128, 0)
    head = f"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y {pixels.shape[0]} +X {pixels.shape[1]}\n"
    return head.encode("ascii") + out.tobytes()


def _plain(world: bpy.types.World | None) -> Colour | None:
    """The colour of a world that is one colour; None for others."""
    if world is None:
        return 0.0, 0.0, 0.0
    tree = world.node_tree
    output: Any = None if tree is None else next(
        (node for node in tree.nodes if node.bl_idname == "ShaderNodeOutputWorld" and cast(Any, node).is_active_output), None)
    if output is None or not output.inputs["Surface"].is_linked:
        return 0.0, 0.0, 0.0
    node = output.inputs["Surface"].links[0].from_node
    if node.bl_idname != "ShaderNodeBackground" or node.inputs[0].is_linked or node.inputs[1].is_linked:
        return None
    strength = float(node.inputs[1].default_value)
    red, green, blue = (float(each) * strength for each in node.inputs[0].default_value[:3])
    return red, green, blue


def sky_of(world: bpy.types.World | None, was: str = "") -> Sky | None:
    """
    A scene's sky.

    :param was: The print of the last time.
    :return: None when that is still what it is like.
    """
    colour = _plain(world)
    if colour is not None or world is None:
        colour = colour or (0.0, 0.0, 0.0)
        now = digest("plain", [round(each, 5) for each in colour])
        return None if now == was else Sky(b"", colour, colour, None, now)
    glance = _of_world(world, _GLANCE)
    if glance is None:
        return Sky(b"", (0.4, 0.5, 0.65), (0.4, 0.5, 0.65), None, "")
    now = digest("drawn", _WIDE, np.round(glance, 4).tobytes())
    if now == was:
        return None
    pixels = _of_world(world, _WIDE)
    if pixels is None:
        pixels = glance
    pixels, sun = _without_sun(pixels)
    return Sky(_hdr(pixels), _mean(pixels), _above(pixels), sun, now)


def inside(scene: bpy.types.Scene, at: Sequence[float]) -> Colour | None:
    """How bright it is in the shade at a place of the scene, from what lies around it: None where that cannot be told."""
    copy = cast(bpy.types.Scene, scene.copy())
    eye, data = _eye(copy, at)
    try:
        pixels = _drawn(copy, 64, 48, bounces=6)
    finally:
        bpy.data.objects.remove(eye)
        bpy.data.cameras.remove(data)
        bpy.data.scenes.remove(copy)
    if pixels is None:
        return None
    # Not the lamps themselves, which give their own light in the game.
    bright = pixels.max(axis=2)
    limit = max(6.0 * float(np.median(bright)), 1e-4)
    return _mean(pixels * np.minimum(1.0, limit / np.maximum(bright, 1e-9))[..., None])
