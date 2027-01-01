# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
The steps of ``agent.hand.do`` that light the scene: ``light``, from which side the sun comes, what is left in the shade, how thick
the air is and how much bright things glow; ``mist``, what lies in the low places. ``look`` shows them in mode LIT. In the file the
light is a sun, a world and nodes of the compositor, so that a render shows the same; mist is in the pictures only.
"""

from __future__ import annotations

__all__ = ("light", "mist")

import dataclasses
import json
import math
from functools import partial
from typing import Any, Literal, cast

import bpy
import numpy as np
import numpy.typing as npt

from .._numbers import number, shown, whole
from ._eyes import place_at, things
from ._mist import Layer, layers_of, row_of
from ._sky import painted_sky, sky_towards
from ._sun import KEY, Light, light_from, light_of
from ._work import AFTER, Work, check_colour, linear, point_arg

Floats = npt.NDArray[np.float64]

_AIR = "Hand Air"  # the compositor's nodes made here
_OWN = "agent_hand_air"
_NO_SHADOW = "agent_hand_no_shadow"  # on an object: 'light' took its shadow away
_DEEP = 20000.0  # metres: how far the mist is measured
_POWER = 3.2  # a sun of this many watts a square metre shows a plain colour about as it is


def _from_side(work: Work, side: float, height: float) -> Floats:
    """The way to a sun so many degrees round from behind the viewer, to the right, and so many up."""
    axes = work.view.view_to_world[:3, :3]
    back, right = axes[:, 2].copy(), axes[:, 0].copy()
    if abs(back[2]) > 0.95:  # from above: behind the viewer is where the picture's foot is
        back = -axes[:, 1]
    back[2] = right[2] = 0.0
    back /= np.linalg.norm(back)
    right /= np.linalg.norm(right)
    a, h = math.radians(side), math.radians(height)
    return math.cos(h) * (math.cos(a) * back + math.sin(a) * right) + math.sin(h) * np.array((0.0, 0.0, 1.0))


def _spots(work: Work, value: object, arg: str, size: float) -> tuple[tuple[float, ...], ...]:
    """Places in the picture that are to lie in the sun or in the shade, as places in the world, how far round each, and how many times
    farther along the way the sun shines."""
    entries = cast("list[object]", list(cast(Any, value))) if isinstance(value, (list, tuple)) else None
    if entries is None or not all(isinstance(entry, (list, tuple)) for entry in entries):
        raise ValueError(f"{arg} must be a list of places in the picture, each [x, y], [x, y, how wide in pixels] or [x, y, wide, how many times longer than wide], not {shown(value)}")
    out: list[tuple[float, ...]] = []
    for k, entry in enumerate(cast("list[list[object]]", entries)):
        name = f"{arg}[{k}]"
        pixel = point_arg(entry[:2] if len(entry) in {3, 4} else entry, name)
        place = work.places(pixel[None], None)[0][0]
        if not np.isfinite(place).all():
            raise ValueError(f"{name}: nothing but sky is at [{pixel[0]:g}, {pixel[1]:g}]; give a pixel on the land or on what stands there")
        wide = size
        if len(entry) > 2:
            wide = number(entry[2], name, low=1.0) * work.view.pixel_size(float(work.view.project(place[None])[1][0]))
        x, y, z = (round(float(v), 4) for v in place)
        long = () if len(entry) < 4 else (number(entry[3], f"{name}, how long", low=1.0, high=50.0),)
        out.append((x, y, z, max(round(0.5 * wide, 4), 1e-4), *long))
    return tuple(out)


def light(work: Work, *, side: float | None = None, height: float | None = None, at: object = None, cast_side: float | None = None,
          cast_height: float | Literal[False] | None = None, colour: object = None,
          strength: float | None = None, shade: object = None, haze: float | None = None, haze_colour: object = None,
          glow: float | None = None, vivid: float | None = None, clouds: float | None = None, cloud_size: float | None = None,
          cloud_dark: float | None = None, cloud_seed: int | None = None, sunlit: object = None, shaded: object = None, beams: float | None = None,
          rim: float | None = None, rim_width: float | None = None, bind: float | None = None, fill: float | None = None, fill_side: float | None = None,
          fill_height: float | None = None, fill_colour: object = None, shadowless: object = None, soft: float | None = None, off: bool = False) -> dict[str, Any]:
    """The light of the scene: what is left out stays as it was."""
    scene = bpy.context.scene
    assert scene is not None
    kept = scene.get(KEY)
    if off:
        if kept is None:
            raise ValueError("off: the scene has no light from here")
        _shadows(work, [])
        _put(work, scene, None)
        return {"sun": None}
    before = light_of(scene)
    given: dict[str, Any] = {}
    if at is not None:
        if side is not None or height is not None:
            raise ValueError("light takes 'at', where the sun stands in the picture, or 'side' and 'height'")
        if not work.view.perspective:
            raise ValueError("at: only a view with perspective (look with stand and toward) has a sky for the sun to stand in")
        way = place_at(work.view, point_arg(at, "at")[None], 1.0)[0] - work.view.eye
        given["toward"] = way
    elif side is not None or height is not None or kept is None:
        turned = number(35.0 if side is None else side, "side", low=-360.0, high=360.0)
        given["toward"] = _from_side(work, turned, number(45.0 if height is None else height, "height", low=-5.0, high=90.0))
    if cast_height is False:
        if cast_side is not None:
            raise ValueError("cast_side goes with cast_height, how many degrees up the light comes from")
        given["cast"] = None
    elif cast_height is not None or cast_side is not None:
        if cast_height is None or cast_side is None:
            raise ValueError("cast_side and cast_height go together: from where the light comes, in degrees, when that is not where the sun is seen")
        given["cast"] = _from_side(work, number(cast_side, "cast_side", low=-360.0, high=360.0), number(cast_height, "cast_height", low=1.0, high=90.0))
        given["cast"] = tuple(round(float(v), 6) for v in given["cast"])
    if "toward" in given:
        given["toward"] = tuple(round(float(v), 6) for v in given["toward"] / np.linalg.norm(given["toward"]))
    for key, value, arg in (("sun", colour, "colour"), ("shade", shade, "shade"), ("haze_colour", haze_colour, "haze_colour")):
        if value is not None:
            given[key] = tuple(round(float(v), 4) for v in check_colour(value, arg))
    if strength is not None:
        given["strength"] = number(strength, "strength", low=0.0, high=4.0)
    if haze is not None:
        far = number(haze, "haze", low=0.0)
        given["haze"] = None if far == 0.0 else far
    if glow is not None:
        given["glow"] = number(glow, "glow", low=0.0, high=2.0)
    if vivid is not None:
        given["vivid"] = number(vivid, "vivid", low=0.0, high=1.0)
    if soft is not None:
        given["soft"] = number(soft, "soft", low=0.0, high=10.0)
    if beams is not None:
        given["beams"] = number(beams, "beams", low=0.0, high=1.0)
    if rim is not None:
        given["rim"] = number(rim, "rim", low=0.0, high=2.0)
    if rim_width is not None:
        given["rim_width"] = number(rim_width, "rim_width", low=0.3, high=6.0)
    if bind is not None:
        given["bind"] = number(bind, "bind", low=0.0, high=1.0)
    if fill is not None:
        given["fill_much"] = number(fill, "fill", low=0.0, high=1.0)
    if fill_side is not None or fill_height is not None or (fill is not None and before.fill is None):
        if fill_side is None and before.fill is not None:
            raise ValueError("fill_height goes with fill_side: which way the brighter side of the sky lies")
        side_ = _from_side(work, number(-90.0 if fill_side is None else fill_side, "fill_side", low=-360.0, high=360.0),
                           number(38.0 if fill_height is None else fill_height, "fill_height", low=-5.0, high=90.0))
        given["fill"] = tuple(round(float(v), 6) for v in side_)
    if fill_colour is not None:
        given["fill_colour"] = None if fill_colour is False else tuple(round(float(v), 4) for v in check_colour(fill_colour, "fill_colour"))
    if given.get("fill_colour") is not None and given.get("fill_much", before.fill_much) <= 0.0:
        work.note("fill_colour shows only with fill above 0")
    if clouds is not None:
        given["clouds"] = number(clouds, "clouds", low=0.0, high=1.0)
    if cloud_size is not None:
        given["cloud_size"] = number(cloud_size, "cloud_size", low=0.01, high=1e6)
    if cloud_dark is not None:
        given["cloud_dark"] = number(cloud_dark, "cloud_dark", low=0.0, high=1.0)
    if cloud_seed is not None:
        given["cloud_seed"] = whole(cloud_seed, "cloud_seed", low=0, high=10**6)
    for arg, value in (("sunlit", sunlit), ("shaded", shaded)):
        if value is not None:
            given[arg] = _spots(work, value, arg, given.get("cloud_size", before.cloud_size))
    if shadowless is not None:
        _shadows(work, [] if isinstance(shadowless, (list, tuple)) and not shadowless else things(shadowless, "shadowless"))
    now = dataclasses.replace(before, **given)
    _put(work, scene, now)
    if now.haze is not None and not work.view.perspective:
        work.note("haze shows in views with perspective: look with stand and toward, or through the camera")
    work.note("look with mode LIT to see the light")
    return {"sun": [round(v, 3) for v in now.toward], "haze": now.haze, "glow": now.glow, "vivid": now.vivid, "clouds": now.clouds}


def _shadows(work: Work, without: list[bpy.types.Object]) -> None:
    """Let these things, and of those that lost it here no others, throw no shadow."""

    def turn(obj: bpy.types.Object, throws: bool) -> None:
        obj.visible_shadow = throws
        if throws:
            del obj[_NO_SHADOW]
        else:
            obj[_NO_SHADOW] = True

    for obj in bpy.data.objects:
        if (_NO_SHADOW in obj) != (obj in without) and (_NO_SHADOW in obj or obj.visible_shadow):
            work.journal.ways.append(partial(turn, obj, _NO_SHADOW not in obj))
            turn(obj, _NO_SHADOW in obj)


def mist(work: Work, *, at: object = None, level: float | None = None, fade: float | None = None, half: float | None = None, patches: float | None = None,
         size: float | None = None, clear: float | None = None, colour: object = None, seed: int | None = None, name: str = "Mist", off: bool = False) -> dict[str, Any]:
    """Lay a mist in the low places of the land, or change the one of that name."""
    if not isinstance(cast(object, name), str) or not name:
        raise ValueError(f"name must be a word, not {shown(name)}")
    scene = bpy.context.scene
    assert scene is not None
    now = light_of(scene)
    every = layers_of(now.mist)
    before = next((entry for entry in every if entry.name == name), None)
    rest = tuple(row_of(entry) for entry in every if entry.name != name)
    if off:
        if before is None:
            raise ValueError(f"off: there is no mist called {name!r}" + (f"; there are {', '.join(entry.name for entry in every)}" if every else ""))
        _put(work, scene, dataclasses.replace(now, mist=rest))
        return {"mist": None}
    if at is not None and level is not None:
        raise ValueError("mist takes 'at', a pixel of the land as high as it reaches, or 'level' in metres")
    if at is not None:
        spot = point_arg(at, "at")
        place = work.places(spot[None], None)[0][0]
        if not np.isfinite(place).all():
            raise ValueError(f"at: nothing but sky is at [{spot[0]:g}, {spot[1]:g}]; give a pixel on the land or on what stands there")
        height = float(place[2])
    elif level is not None:
        height = number(level, "level", low=-1e5, high=1e5)
    elif before is not None:
        height = before.level
    else:
        raise ValueError("mist needs 'at', a pixel of the land as high as it reaches, or 'level' in metres")
    old = before or Layer(name, height, 12.0, 260.0, 0.6, 90.0, 0)
    made = Layer(name, round(height, 3), old.fade if fade is None else number(fade, "fade", low=0.001, high=1e5),
                 old.half if half is None else number(half, "half", low=0.01, high=1e6),
                 old.patches if patches is None else number(patches, "patches", low=0.0, high=1.0),
                 old.size if size is None else number(size, "size", low=0.01, high=1e6),
                 old.seed if seed is None else whole(seed, "seed", low=0, high=10**6),
                 old.colour if colour is None else cast(Any, tuple(round(float(v), 4) for v in check_colour(colour, "colour"))),
                 old.clear if clear is None else number(clear, "clear", low=0.0, high=1e6))
    _put(work, scene, dataclasses.replace(now, mist=(*rest, row_of(made))))
    if not work.view.perspective:
        work.note("mist shows in views with perspective: look with stand and toward, or through the camera")
    work.note("look with mode LIT to see the mist")
    return {"mist": name, "level": made.level}


# -- In the file ----------------------------------------------------------------------------------


def _put(work: Work, scene: bpy.types.Scene, now: Light | None) -> None:
    """Keep a light with the scene, and make its sun, world and compositor; None takes them away."""
    kept = scene.get(KEY)
    before = None if not isinstance(kept, str) else light_from(kept)

    def back() -> None:
        _set(scene, before)

    work.journal.ways.append(back)
    _set(scene, now)


def _set(scene: bpy.types.Scene, now: Light | None) -> None:
    from .. import toon

    settings = cast(Any, scene.view_settings)
    if now is None:
        if KEY in scene:
            was = scene.get(_OWN)
            del scene[KEY]
            if isinstance(was, str):
                told = json.loads(was)
                settings.view_transform, settings.look = told["view"]
                sun = bpy.data.objects.get(told["sun"]) if told["made"] else None
                if sun is not None:
                    data: Any = sun.data
                    bpy.data.objects.remove(sun)
                    if isinstance(data, bpy.types.Light) and data.users == 0:
                        bpy.data.lights.remove(data)
                if told["world"] and scene.world is not None and scene.world.name == told["world"]:
                    bpy.data.worlds.remove(scene.world)
                del scene[_OWN]
        _air(scene, None)
        return
    suns = {obj.name for obj in scene.objects}
    sun = toon.light(now.comes)
    lamp = cast(bpy.types.SunLight, sun.data)
    lamp.color, lamp.energy, lamp.angle = linear(np.array(now.sun)).tolist(), _POWER * now.strength, math.radians(1.5)
    told: dict[str, Any] = {"view": [settings.view_transform, settings.look], "sun": sun.name, "made": sun.name not in suns, "world": None}
    if isinstance(scene.get(_OWN), str):
        told = json.loads(scene[_OWN])
    if painted_sky() is None and (scene.world is None or scene.world.name == told["world"]):
        world = scene.world or bpy.data.worlds.new("Hand Light")
        told["world"], scene.world = world.name, world
        tree = world.node_tree
        ground: Any = None if tree is None else next((node for node in tree.nodes if node.type == 'BACKGROUND'), None)
        if ground is None and tree is not None:
            ground = tree.nodes.new("ShaderNodeBackground")
            _ = tree.links.new(ground.outputs[0], tree.nodes.new("ShaderNodeOutputWorld").inputs[0])
        if ground is not None:
            ground.inputs[0].default_value = (*linear(np.array(now.shade)).tolist(), 1.0)
    settings.view_transform, settings.look = 'Standard', 'None'  # the colours as they are painted
    scene[KEY], scene[_OWN] = now.to_json(), json.dumps(told)
    _air(scene, now)


def air_again(scene: bpy.types.Scene) -> None:
    """The compositor's part anew, for another world: nothing in a scene without a light of ``light``."""
    if KEY in scene:
        _air(scene, light_of(scene))


AFTER["WORLD"] = air_again


def _air(scene: bpy.types.Scene, now: Light | None) -> None:
    """The compositor's part: the air and the glow. A compositor of the user's own is left alone."""
    group: Any = scene.compositing_node_group
    if group is not None and _OWN not in group:
        return
    if group is not None:
        scene.compositing_node_group = None
        bpy.data.node_groups.remove(group)
    if now is None or (now.haze is None and now.glow <= 0.0 and now.vivid <= 0.0):
        return
    group = bpy.data.node_groups.new(_AIR, 'CompositorNodeTree')
    group[_OWN] = True
    _ = group.interface.new_socket("Image", in_out='OUTPUT', socket_type='NodeSocketColor')
    nodes, links = group.nodes, group.links

    def node(kind: str, x: float, operation: str | None = None, second: float | None = None) -> Any:
        made = nodes.new(kind)
        made.location = (x, 0.0 if operation is None else -260.0)
        if operation is not None:
            made.operation = operation
        if second is not None:
            made.inputs[1].default_value = second
        return made

    layers = node("CompositorNodeRLayers", -1200.0)
    picture = layers.outputs["Image"]
    if now.haze is not None:
        for layer in scene.view_layers:
            layer.use_pass_mist = layer.use_pass_z = True
        world = scene.world
        if world is not None:
            mist = world.mist_settings
            mist.start, mist.depth, mist.falloff = 0.0, _DEEP, 'LINEAR'
        left = node("ShaderNodeMath", -900.0, 'MULTIPLY', -_DEEP / now.haze)
        _ = links.new(layers.outputs["Mist"], left.inputs[0])
        half = node("ShaderNodeMath", -720.0, 'POWER')
        half.inputs[0].default_value = 2.0
        _ = links.new(left.outputs[0], half.inputs[1])
        taken = node("ShaderNodeMath", -540.0, 'SUBTRACT')
        taken.inputs[0].default_value = 1.0
        _ = links.new(half.outputs[0], taken.inputs[1])
        there = node("ShaderNodeMath", -720.0, 'LESS_THAN', 1e6)  # the sky has its own haze
        there.location = (-720.0, -440.0)
        _ = links.new(layers.outputs["Depth"], there.inputs[0])
        much = node("ShaderNodeMath", -360.0, 'MULTIPLY')
        _ = links.new(taken.outputs[0], much.inputs[0])
        _ = links.new(there.outputs[0], much.inputs[1])
        mixed = node("ShaderNodeMix", -180.0)
        mixed.data_type = 'RGBA'
        sockets = [entry for entry in mixed.inputs if entry.type == 'RGBA']
        colour = now.haze_colour
        if colour is None:
            round_ = np.arange(12) / 12.0 * 2.0 * math.pi
            found = sky_towards(np.column_stack([np.sin(round_), np.cos(round_), np.zeros(12)]))
            colour = (0.72, 0.82, 0.93) if found is None else found.mean(axis=0)
        sockets[1].default_value = (*linear(np.array(colour)).tolist(), 1.0)
        _ = links.new(much.outputs[0], mixed.inputs[0])
        _ = links.new(picture, sockets[0])
        picture = next(entry for entry in mixed.outputs if entry.type == 'RGBA')
    if now.glow > 0.0:
        glare = node("CompositorNodeGlare", 100.0)
        for name, value in (("Type", "Bloom"), ("Threshold", 0.82), ("Strength", min(now.glow, 1.0)), ("Size", 0.5)):
            glare.inputs[name].default_value = value
        _ = links.new(picture, glare.inputs["Image"])
        picture = glare.outputs["Image"]
    if now.vivid > 0.0:
        graded = node("CompositorNodeHueSat", 260.0)
        graded.inputs["Saturation"].default_value = 1.0 + 0.8 * now.vivid
        _ = links.new(picture, graded.inputs["Image"])
        picture = graded.outputs["Image"]
    _ = links.new(picture, node("NodeGroupOutput", 440.0).inputs[0])
    scene.compositing_node_group = group



