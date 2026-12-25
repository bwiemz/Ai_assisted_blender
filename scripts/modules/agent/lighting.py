# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Light a scene in a mood: golden hour, horror, a product shot. One call sets the sun and sky or the lamps
round the subject, the lamps the scene has, the air, and how bright the picture is.

It fits the scene. Out of doors the sun stands to the side of what the camera looks at. In a room it is
turned to shine in at the windows. Lamps round a thing keep their distance by its size, and in a room stay
inside its walls. Lamps you put there yourself are put out, and ``clear`` brings all of it back as it was.

Typical use::

    agent.lighting.light("GOLDEN_HOUR")
    agent.lighting.light("PORTRAIT", subject="Hero", direction=30)
    agent.lighting.light("HORROR", haze=0.8, brightness=-0.5)
    agent.lighting.clear()
"""

from __future__ import annotations

__all__ = ("MOODS", "RECORD", "clear", "current", "light")

import json
import math
import os
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

import bpy
import numpy as np
import numpy.typing as npt
from mathutils import Vector

from . import image as _image
from ._moods import MOODS, Light, Setup, Sky
from ._numbers import number, shown
from ._result import returns
from ._stage import OWN, Stage, Subject, stage, subject_of
from .landscape import sky as _sky
from .landscape._make import Nodes, all_or_nothing
from .schema import suggest

Floats = npt.NDArray[np.float64]

#: The scene's custom property with the mood it is lit in and its settings, as JSON.
RECORD = "agent_lighting"
#: And with what was there before: the world, the view, and the lamps that were put out.
_BEFORE = "agent_lighting_before"
#: On a lamp of the scene's or a glowing material: how bright it was, and how bright it was made.
_WAS = "agent_lighting_was"
_VIEW = ("view_transform", "look", "exposure", "use_white_balance", "white_balance_temperature")
#: The looks of ``agent.interior`` that glow while their lamps are lit.
_LAMP_LOOKS, _FLAME_LOOKS = ("BULB", "SHADE"), ("FLAME", "EMBERS")
_FLAME = 0.64  # a light with less green than this to its red is a flame's


# -- What was there -------------------------------------------------------------------------------


def _own(scene: bpy.types.Scene) -> bpy.types.Collection | None:
    return next((c for c in scene.collection.children if c.get(OWN) == "LIGHTING"), None)


def _remember(scene: bpy.types.Scene) -> None:
    """Keep how the scene was lit, for ``clear``."""
    view = scene.view_settings
    before: dict[str, Any] = {"view": json.dumps({key: getattr(view, key) for key in _VIEW}), "hidden": []}
    if scene.world is not None:
        before["world"] = scene.world
    scene[_BEFORE] = before


def _hide(scene: bpy.types.Scene, objects: Sequence[bpy.types.Object]) -> None:
    before = scene[_BEFORE]
    held = [dict(each) for each in before["hidden"]] if "hidden" in before else []
    held += [{"part": obj, "render": bool(obj.hide_render), "viewport": bool(obj.hide_viewport)} for obj in objects]
    before["hidden"] = held
    for obj in objects:
        obj.hide_render = obj.hide_viewport = True


def _view(scene: bpy.types.Scene, key: str, value: Any) -> None:
    """Set a view setting that this scene's display may not have."""
    try:
        setattr(scene.view_settings, key, value)
    except TypeError:
        if key == "look":
            setattr(scene.view_settings, key, 'None')


def _show_again(scene: bpy.types.Scene) -> None:
    before = scene.get(_BEFORE)
    if before is None:
        return
    for each in before.get("hidden", ()):
        obj = each.get("part")
        if isinstance(obj, bpy.types.Object):
            obj.hide_render, obj.hide_viewport = bool(each["render"]), bool(each["viewport"])


def _undim(scene: bpy.types.Scene) -> None:
    """The scene's lamps, and what glows, as bright as they were."""
    for data in {obj.data for obj in scene.objects if obj.type == 'LIGHT'}:
        if data is not None and _WAS in data:
            was, made = data[_WAS]
            lamp = cast(Any, data)
            if abs(lamp.energy - made) <= 1e-4 * max(abs(made), 1e-6):  # else it was changed by hand since
                lamp.energy = was
            del data[_WAS]
    for material in bpy.data.materials:
        if _WAS in material:
            was, _ = material[_WAS]
            glow = _glow(material)
            if glow is not None:
                glow.default_value = was
            del material[_WAS]


def _glow(material: bpy.types.Material) -> Any:
    tree = material.node_tree
    shader = None if tree is None else next((node for node in tree.nodes if node.bl_idname
                                             == "ShaderNodeBsdfPrincipled"), None)
    return None if shader is None else shader.inputs["Emission Strength"]


def _dim(scene: bpy.types.Scene, lamps: Sequence[bpy.types.Object], strong: float, flames: float) -> None:
    for data in {obj.data for obj in lamps}:
        lamp = cast(Any, data)
        share = flames if lamp.color[1] < _FLAME * max(lamp.color[0], 1e-6) else strong
        was = float(lamp.energy)
        lamp.energy = was * share
        lamp[_WAS] = [was, float(lamp.energy)]
    if not any(obj.type == 'MESH' for obj in scene.objects):
        return
    for material in bpy.data.materials:
        look = material.get("agent_look")
        if look in _LAMP_LOOKS or look in _FLAME_LOOKS:
            glow = _glow(material)
            if glow is not None:
                was = float(glow.default_value)
                share = flames if look in _FLAME_LOOKS else strong
                glow.default_value = was * min(share, 1.5)
                material[_WAS] = [was, float(glow.default_value)]


@returns("cleared")
def clear(scene: bpy.types.Scene | None = None) -> dict[str, Any]:
    """
    Take a mood away: the world, lamps and view the scene had before it come back.

    :return: ``cleared``: whether there was a mood.
    """
    scene = scene or _scene()
    was = RECORD in scene
    home = _own(scene)
    if home is not None:
        blocks: list[bpy.types.ID | None] = [obj.data for obj in home.objects]
        slots = [slot.material for obj in home.objects for slot in obj.material_slots]
        world = home.get("world")
        bpy.data.batch_remove(list(home.objects))
        bpy.data.collections.remove(home)
        if isinstance(world, bpy.types.World):
            if scene.world == world:
                scene.world = None
            blocks.append(world)
        for some in (blocks, slots):
            unique = {block.session_uid: block for block in some if block is not None}
            bpy.data.batch_remove([block for block in unique.values() if block.users == 0])
    _show_again(scene)
    _undim(scene)
    before = scene.get(_BEFORE)
    if before is not None:
        kept = before.get("world")
        if isinstance(kept, bpy.types.World):
            scene.world = kept
        for key, value in json.loads(before["view"]).items():
            _view(scene, key, value)
        del scene[_BEFORE]
    if was:
        del scene[RECORD]
    _weathered(scene)
    bpy.context.view_layer.update()  # which else still lists what was removed
    return {"cleared": was}


@returns("mood", "subject", "direction", "brightness", "warmth", "haze", "lamps", "backdrop")
def current(scene: bpy.types.Scene | None = None) -> dict[str, Any] | None:
    """The mood a scene is lit in and its settings, as ``light`` takes them; None without one."""
    raw = (scene or _scene()).get(RECORD)
    if not isinstance(raw, str):
        return None
    try:
        record = json.loads(raw)
    except json.JSONDecodeError:
        return None
    if not isinstance(record, dict) or record.get("settings", {}).get("mood") not in MOODS:
        return None
    return cast("dict[str, Any]", record["settings"])


def _weathered(scene: bpy.types.Scene) -> None:
    """Have the scene's weather, if it has one, draw its clouds over the sky there is now."""
    if "agent_weather" in scene:
        from .weather import follow

        follow(scene)


def _scene() -> bpy.types.Scene:
    scene = bpy.context.scene
    if scene is None:
        raise RuntimeError("there is no scene to light")
    return scene


# -- Fitting it to the scene ----------------------------------------------------------------------


def _facing(scene: bpy.types.Scene, subject: Subject) -> float:
    """The bearing, counterclockwise from +X in degrees, of the camera from the subject; its front without one."""
    way = subject.front
    if scene.camera is not None:
        matrix = scene.camera.matrix_world
        if subject.kind == "OBJECT" or subject.kind == "CHARACTER":
            off = np.array(matrix.translation[:]) - subject.centre
        else:
            off = np.array(matrix.to_3x3() @ Vector((0.0, 0.0, 1.0)))
        if float(np.hypot(off[0], off[1])) > 1e-3:
            way = off
    return math.degrees(math.atan2(way[1], way[0]))


def _through_windows(where: Stage, inside: tuple[Floats, Floats], eye: bpy.types.Object | None, height: float,
                     likes: float) -> tuple[float, float]:
    """
    The bearing from which light at a height falls furthest into a room, and how much of what is in it that reaches:
    of what the camera sees, if it is in there. Between bearings much alike it is the one nearer ``likes``.
    """
    low, high = inside
    points = None
    if eye is not None:
        at = np.array(eye.matrix_world.translation[:])
        if bool(np.all(at > low - 0.1) and np.all(at < high + 0.1)):
            turn = np.array(cast(Any, eye.matrix_world.to_3x3()))
            u, v = np.meshgrid(np.linspace(-0.6, 0.6, 22), np.linspace(-0.45, 0.35, 14))
            ways = np.column_stack((u.ravel(), v.ravel(), -np.ones(u.size))) @ turn.T
            _, triangle, far = where.cast(np.tile(at, (len(ways), 1)), ways)
            hit = np.isfinite(far)
            length = np.linalg.norm(ways, axis=1, keepdims=True)
            points = (at + ways / length * (far[:, None] if len(far) else 0.0))[hit]
            points = points - (ways / length)[hit] * 0.01
            del triangle
    if points is None or len(points) < 20:
        chance = np.random.default_rng(0)
        span = high - low
        points = low + chance.random((400, 3)) * span * (1.0, 1.0, 0.0)
        points[:, 2] += chance.choice((0.03, 0.45, 0.8), 400)
    rise = math.radians(height)
    best = likes, 0.0, -1.0
    for turn_ in np.arange(0.0, 360.0, 10.0):
        a = math.radians(float(turn_))
        way = np.array((math.cos(rise) * math.cos(a), math.cos(rise) * math.sin(a), math.sin(rise)))
        _, _, far = where.cast(points, np.tile(way, (len(points), 1)))
        lit = float(np.isinf(far).mean())
        # Beyond a point more of it is not better: what faces the camera would be lit flat, from behind it.
        score = min(lit, 0.12) * (1.0 + 0.75 * math.cos(a - math.radians(likes)))
        if score > best[2]:
            best = float(turn_), lit, score
    return (best[0], best[1]) if best[1] > 0.002 else (likes, 0.0)


def _anchor(subject: Subject) -> tuple[Floats, float]:
    """What the lamps of a set stand round, and its radius."""
    if subject.kind == "CHARACTER" and subject.head is not None:
        head, size = subject.head
        tall = float(subject.high[2] - subject.low[2])
        return head - np.array((0.0, 0.0, 0.12 * tall)), max(0.3 * tall, 1.5 * size)
    if subject.kind == "ROOM":
        low, high = subject.low, subject.high
        return np.array([*((low + high) / 2.0)[:2],
                         low[2] + 0.42 * float(high[2] - low[2])]), 0.5 * float(np.min((high - low)[:2]))
    return subject.centre, subject.radius


def _lamps_of_set(home: bpy.types.Collection, where: Stage, subject: Subject, lights: Sequence[Light],
                  facing: float) -> float:
    """The lamps round the subject. How much light the strongest gives it."""
    centre, radius = _anchor(subject)
    others = None if subject.kind == "ROOM" else where.index(subject.objects)
    strongest = 0.0
    for one in lights:
        turn, up = math.radians(facing + one.turn), math.radians(one.height)
        way = np.array((math.cos(up) * math.cos(turn), math.cos(up) * math.sin(turn), math.sin(up)))
        far = one.far * radius
        if subject.inside is not None:  # within the walls
            origin = centre[None]
            met = np.array((np.inf,))
            for _ in range(8):  # past the subject itself
                owner, _, met = where.cast(origin, way[None])
                if others is None or owner[0] < 0 or not others[owner[0]]:
                    break
                origin = origin + way * (float(met[0]) + 0.002)
            reach = float(np.linalg.norm(origin[0] - centre)) + float(met[0])
            far = min(far, max(0.93 * reach - 0.03, 0.15))
        spot = centre + way * far
        if subject.kind != "ROOM":
            spot[2] = max(float(spot[2]), float(subject.low[2]) + 0.03 * radius)
        else:
            spot[2] = max(float(spot[2]), float(subject.low[2]) + 0.12)
        data = cast(Any, bpy.data.lights.new(one.name, 'AREA'))
        wide, tall = one.size if isinstance(one.size, tuple) else (one.size, one.size)
        shrunk = min(1.0, max(far / max(one.far * radius, 1e-9), 0.35))
        data.shape = 'RECTANGLE'
        data.size, data.size_y = (max(side * radius * shrunk, 0.01) for side in (wide, tall))
        distance = float(np.linalg.norm(spot - centre))
        if subject.kind == "ROOM" and one.height > 80.0:  # from the ceiling, for all of the room
            distance = max(distance, 0.8 * radius)
        # A lamp of P watts gives what faces it P / (pi d^2) at a distance d; pi of that shows white as 1.
        data.energy = math.pi ** 2 * distance ** 2 * one.level
        data.color = one.colour
        data.use_shadow = one.shadow
        obj = bpy.data.objects.new(one.name, data)
        home.objects.link(obj)
        obj.location = Vector(spot.tolist())
        obj.rotation_euler = Vector((centre - spot).tolist()).to_track_quat('-Z', 'Y').to_euler()
        obj.visible_camera = False
        obj[OWN] = "LIGHTING"
        strongest = max(strongest, one.level)
    return strongest


def _dark(name: str, around: Sequence[float], back: Sequence[float]) -> bpy.types.World:
    """A world of one colour, and another where the camera sees it."""
    world = bpy.data.worlds.new(name)
    tree = world.node_tree
    assert tree is not None
    tree.nodes.clear()
    nodes = Nodes(tree)
    seen = nodes.add("ShaderNodeLightPath").outputs["Is Camera Ray"]
    colour = nodes.mix(seen, (*around, 1.0), (*back, 1.0))
    _ = nodes.add("ShaderNodeOutputWorld", {"Surface": nodes.add("ShaderNodeBackground", {"Color": colour}).outputs[0]})
    world.color = tuple(back)
    return world


def _haze(home: bpy.types.Collection, subject: Subject, thick: float) -> None:
    """Air that shows the light in it: a box about the subject, or all of the inside of a room."""
    if subject.inside is not None:
        low, high = subject.inside[0] + 0.002, subject.inside[1] - 0.002
        for room in subject.rooms[1:]:
            corners = np.array(room["corners"], dtype=np.float64)
            low = np.minimum(low, corners.min(axis=0) + 0.002)
            high = np.maximum(high, np.array([*corners.max(axis=0)[:2] - 0.002, high[2]]))
    elif subject.kind == "LAND":
        span = subject.high - subject.low
        low, high = subject.low - 0.05 * span, subject.high + np.array((0.05, 0.05, 0.35)) * span
    else:
        reach = 24.0 * subject.radius  # so that what is behind it pales, and not the thing itself
        low, high = subject.centre - reach, subject.centre + reach
        low[2] = subject.low[2] - 0.5 * subject.radius
    across = float(np.linalg.norm((high - low)[:2])) / 2.0
    corners = [(x, y, z) for x in (0, 1) for y in (0, 1) for z in (0, 1)]
    mesh = bpy.data.meshes.new("Haze")
    middle = (low + high) / 2.0
    mesh.from_pydata([tuple((np.array(c) - 0.5) * (high - low)) for c in corners], [],
                     [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)])
    material = bpy.data.materials.new("Haze")
    tree = material.node_tree
    assert tree is not None
    tree.nodes.clear()
    nodes = Nodes(tree)
    volume = nodes.add("ShaderNodeVolumeScatter", {"Color": (0.92, 0.95, 1.0, 1.0), "Density": 1.5 * thick / across,
                                                   "Anisotropy": 0.35})
    _ = nodes.add("ShaderNodeOutputMaterial", {"Volume": volume.outputs[0]})
    mesh.materials.append(material)
    obj = bpy.data.objects.new("Haze", mesh)
    home.objects.link(obj)
    obj.location = Vector(middle.tolist())
    obj.display_type, obj.hide_select = 'BOUNDS', True
    obj[OWN] = "LIGHTING"


def _backdrop(home: bpy.types.Collection, subject: Subject, colour: Sequence[float], facing: float) -> None:
    """A studio's sweep: a floor that bends up into a wall behind the subject."""
    r = subject.radius
    # Seen from the side: from in front of the subject to behind it, then up.
    bend, back, top = 2.4 * r, 5.0 * r, 11.0 * r
    side = [(-14.0 * r, 0.0), (back - bend, 0.0), *((back - bend + bend * math.sin(a), bend - bend * math.cos(a))
                                                    for a in np.linspace(0.0, math.pi / 2.0, 14)[1:]), (back, top)]
    a = math.radians(facing + 180.0)
    ahead, across = np.array((math.cos(a), math.sin(a), 0.0)), np.array((-math.sin(a), math.cos(a), 0.0))
    foot = np.array([subject.centre[0], subject.centre[1], subject.low[2] - 0.0005 * r])
    points = [tuple(foot + ahead * x + np.array((0.0, 0.0, z)) + across * y) for x, z in side
              for y in (-14.0 * r, 14.0 * r)]
    mesh = bpy.data.meshes.new("Backdrop")
    mesh.from_pydata(points, [], [(2 * i, 2 * i + 2, 2 * i + 3, 2 * i + 1) for i in range(len(side) - 1)])
    if mesh.polygons[0].normal.z < 0.0:
        mesh.flip_normals()
    mesh.shade_smooth()
    material = bpy.data.materials.new("Backdrop")
    tree = material.node_tree
    assert tree is not None
    shader = cast(Any, next(node for node in tree.nodes if node.bl_idname == "ShaderNodeBsdfPrincipled"))
    shader.inputs["Base Color"].default_value = (*colour, 1.0)
    shader.inputs["Roughness"].default_value = 0.75
    mesh.materials.append(material)
    obj = bpy.data.objects.new("Backdrop", mesh)
    home.objects.link(obj)
    obj.hide_select = True
    obj[OWN] = "LIGHTING"


def _brightness(scene: bpy.types.Scene, camera: bpy.types.Object) -> float | None:
    """How bright what the camera sees is, windows and sky aside: a small picture of it, taken and thrown away."""
    from . import render as _render

    output = scene.render.image_settings
    keep = [(scene.render, key) for key in ("filepath", "use_file_extension", "film_transparent", "resolution_x",
                                            "resolution_y", "resolution_percentage")]
    kept = [(owner, key, getattr(owner, key)) for owner, key in keep]
    kept += [(output, key, getattr(output, key)) for key in ("file_format", "color_mode", "color_depth")]
    was = scene.camera
    handle, path = tempfile.mkstemp(prefix="agent-light-", suffix=".exr")
    os.close(handle)
    try:
        longer = 72 / max(scene.render.resolution_x, scene.render.resolution_y)
        scene.camera = camera
        scene.render.filepath, scene.render.use_file_extension, scene.render.film_transparent = path, False, True
        scene.render.resolution_x, scene.render.resolution_y = (max(16, round(v * longer))
                                                                for v in (scene.render.resolution_x,
                                                                          scene.render.resolution_y))
        scene.render.resolution_percentage = 100
        output.file_format = 'OPEN_EXR'
        output.color_mode, output.color_depth = 'RGBA', '16'
        with _render.settings(scene, "DRAFT", engine="CYCLES", samples=12):
            if 'FINISHED' not in bpy.ops.render.render(write_still=True, scene=scene.name):
                return None
        pixels = _image.read(Path(path), origin="TOP")
    except RuntimeError:  # no engine here to ask
        return None
    finally:
        scene.camera = was
        for owner, key, value in kept:  # the file format before the depths it has
            setattr(owner, key, value)
        Path(path).unlink(missing_ok=True)
    luminance = pixels[..., :3] @ np.array((0.2126, 0.7152, 0.0722), dtype=np.float32)
    seen = luminance[pixels[..., 3] > 0.5]
    if seen.size < 40 or not np.isfinite(seen).all():
        return None
    # The mean of the logarithms, so that a lamp in the picture does not count for the whole of it.
    return float(np.exp(np.log(np.maximum(seen, 1e-5)).mean()))


def _viewpoint(scene: bpy.types.Scene, subject: Subject) -> tuple[bpy.types.Object, bool] | None:
    """A camera to judge a room by: the scene's, if it is in it, else one put in its corner."""
    assert subject.inside is not None
    low, high = subject.inside
    if scene.camera is not None:
        at = np.array(scene.camera.matrix_world.translation[:])
        if bool(np.all(at > low - 0.1) and np.all(at < high + 0.1)):
            return scene.camera, False
    from .shots import suggest as find

    kept = scene.get("agent_shots")
    camera = bpy.data.objects.new("agent_light", bpy.data.cameras.new("agent_light"))
    try:
        shot = find(None if subject.kind == "ROOM" else subject.objects[0], count=1)["shots"][0]
        from .shots import _place  # pyright: ignore[reportPrivateUsage]

        _place(camera, shot)
    except ValueError:
        cast(Any, camera.data).lens = 18.0
        corner = np.array((low[0] + 0.3, low[1] + 0.3, low[2] + 0.6 * float(high[2] - low[2])))
        camera.location = Vector(corner.tolist())
        camera.rotation_euler = Vector(((low + high) / 2.0 - corner).tolist()).to_track_quat('-Z', 'Y').to_euler()
    finally:
        if kept is None:
            scene.pop("agent_shots", None)
        else:
            scene["agent_shots"] = kept
    scene.collection.objects.link(camera)
    bpy.context.view_layer.update()
    return camera, True


# -- What is asked --------------------------------------------------------------------------------


@returns("mood", "place", "subject", "exposure", "lights", "put_out")
def light(mood: str, *, subject: bpy.types.Object | str | Sequence[bpy.types.Object | str] | None = None,
          direction: float = 0.0, brightness: float = 0.0,
          warmth: float = 0.0, haze: float | None = None, lamps: float | None = None, backdrop: bool | None = None,
          measure: bool = True) -> dict[str, Any]:
    """
    Light the scene in a mood, in place of the mood it had.

    :param mood: One of ``MOODS``.
    :param subject: What it is for: an object, its name, or several. None is what the scene is about.
    :param direction: Turns where the light comes from, in degrees counterclockwise from above, away from where
        it fits the scene.
    :param brightness: Makes the picture brighter or darker, in stops (1 is twice as bright), -6 to 6.
    :param warmth: -1 (cold) to 1 (warm).
    :param haze: How thick the air is, 0 (clear) to 1; None is the mood's own. It takes longer to render.
    :param lamps: How brightly the lamps that are in the scene burn, 1 being as they were made; None is the mood's own.
    :param backdrop: Whether there is a studio's backdrop behind it. None is the mood's own, and only for something
        that stands by itself.
    :param measure: In a room, whose windows let in who knows how much, take a small picture to find how bright it
        should be. False keeps the exposure the last mood found.
    :return: ``mood``, ``place`` (OUTDOORS or INDOORS), ``subject`` (its name), ``exposure`` (the scene's now, in stops),
        ``lights`` (the names of those made) and ``put_out`` (the scene's own that are off meanwhile).
    :raises TypeError: For an argument of the wrong type.
    :raises ValueError: For an unknown mood or object, a number out of range, or a scene with nothing in it. The
        scene is left as it was then.
    """
    scene = _scene()
    if not isinstance(cast(object, mood), str) or mood not in MOODS:
        raise ValueError(f"mood: unknown {shown(mood)}{suggest(str(mood), MOODS)}; moods: {', '.join(MOODS)}")
    turn = number(direction, "direction", low=-360.0, high=360.0)
    stops = number(brightness, "brightness", low=-6.0, high=6.0)
    warm = number(warmth, "warmth", low=-1.0, high=1.0)
    air = None if haze is None else number(haze, "haze", low=0.0, high=1.0)
    burn = None if lamps is None else number(lamps, "lamps", low=0.0, high=10.0)
    for value, name in ((backdrop, "backdrop"), (measure, "measure")):
        if value is not None and not isinstance(cast(object, value), bool):
            raise TypeError(f"{name} must be true or false, not {shown(value)}")
    last = _exposure(scene)
    where = stage(scene, glass=False)
    about = subject_of(scene, subject, where)
    inside = about.inside is not None
    kind = MOODS[mood]
    setup = kind.indoors if inside and kind.indoors is not None else kind.outside
    names = None
    if subject is not None:
        given = [subject] if isinstance(subject, (str, bpy.types.Object)) else subject
        names = [one if isinstance(one, str) else one.name for one in given]
    _ = clear(scene)
    _remember(scene)
    try:
        with all_or_nothing():
            made = _lit(scene, where, about, setup, turn, warm, air, burn, backdrop)
        if inside and measure or last is None or not inside:
            last = _exposed(scene, about, setup)
    except BaseException:
        _ = clear(scene)
        raise
    scene.view_settings.exposure = max(-10.0, min(10.0, last + stops))
    scene[RECORD] = json.dumps({"exposure": last, "place": "INDOORS" if inside else "OUTDOORS",
                                "settings": {"mood": mood, "subject": names, "direction": turn, "brightness": stops,
                                             "warmth": warm, "haze": air, "lamps": burn, "backdrop": backdrop}})
    _weathered(scene)
    bpy.context.view_layer.update()
    return {"mood": mood, "place": "INDOORS" if inside else "OUTDOORS", "subject": about.objects[0].name,
            "exposure": round(float(scene.view_settings.exposure), 3), **made}


def _exposure(scene: bpy.types.Scene) -> float | None:
    """What the last mood found, before ``brightness``."""
    try:
        return float(json.loads(str(scene.get(RECORD)))["exposure"])
    except (json.JSONDecodeError, KeyError, TypeError):
        return None


def _lit(scene: bpy.types.Scene, where: Stage, about: Subject, setup: Setup, turn: float, warm: float,
         air: float | None, burn: float | None, backdrop: bool | None
         ) -> dict[str, Any]:
    home = bpy.data.collections.new("Lighting")
    home[OWN] = "LIGHTING"
    scene.collection.children.link(home)
    facing = _facing(scene, about)
    if setup.sky is not None:
        home["world"] = _heaven(scene, home, where, about, setup.sky, facing, turn)
    else:
        world = _dark("Lighting", setup.around, setup.back)
        scene.world = world
        home["world"] = world
    if setup.lights:
        _ = _lamps_of_set(home, where, about, setup.lights, facing + turn)
    thick = setup.haze if air is None else air
    if thick > 0.0:
        _haze(home, about, thick)
    # Lamps that are part of a thing (a table lamp's bulb) burn as the mood has them; loose ones go out.
    lamps = [obj for obj in scene.objects if obj.type == 'LIGHT' and OWN not in obj and obj.visible_get()]
    fixed = [obj for obj in lamps if obj.parent is not None and obj.parent.type == 'MESH']
    loose = [obj for obj in lamps if obj not in fixed]
    alone = about.kind != "ROOM" and about.inside is None
    others = [obj for obj in scene.objects if obj.type == 'MESH' and OWN not in obj and obj.visible_get() and obj
              not in about.objects] if alone else []
    flat = [obj for obj in others if obj.dimensions.z < 0.02 * max(obj.dimensions.x, obj.dimensions.y, 1e-9)]
    if backdrop or (backdrop is None and setup.backdrop is not None and alone and about.kind != "LAND"
                    and len(flat) == len(others)):
        _backdrop(home, about, setup.backdrop or (0.3, 0.3, 0.3), facing)
        loose = [*loose, *flat]
    _hide(scene, loose)
    _dim(scene, fixed, setup.lamps if burn is None else burn, setup.flames if burn is None else burn)
    _view(scene, "view_transform", 'AgX')
    _view(scene, "look", setup.contrast)
    warm += setup.warmth
    _view(scene, "use_white_balance", abs(warm) > 1e-6)
    _view(scene, "white_balance_temperature", 6500.0 * 2.0 ** (0.55 * warm))
    return {"lights": [obj.name for obj in home.objects if obj.type == 'LIGHT'], "put_out": [obj.name for obj in loose]}


def _heaven(scene: bpy.types.Scene, home: bpy.types.Collection, where: Stage, about: Subject, sky: Sky, facing: float,
            turn: float) -> bpy.types.World:
    """The sun or the moon, and the sky. The sky."""
    sun = _sky.make(scene, home, "Lighting")
    del sun[_sky.RECORD]
    moon = cast(bpy.types.Object, sun["agent_moon"])
    world = cast(bpy.types.World, sun["agent_world"])
    sun.name, moon.name = "Sun", "Moon"
    sun[OWN] = moon[OWN] = "LIGHTING"
    night = sky.height < -8.0
    height = sky.moon if night else max(sky.height, 2.0)
    aim = facing + sky.turn
    if about.inside is not None:
        aim, _ = _through_windows(where, about.inside, scene.camera, height, aim)
    aim += turn
    bearing = 90.0 - aim  # from north, clockwise
    _sky.stand(sun, sky.height, bearing - 160.0 if night else bearing, sky.clouds, (sky.moon, bearing), drift=0.4)
    for lamp in (sun, moon):
        data = cast(Any, lamp.data)
        data.energy *= sky.strength
        # clouds spread it
        data.angle = math.radians((1.2 if about.inside is not None else 0.6) + 24.0 * sky.clouds ** 3)
        if data.energy <= 0.0:
            bpy.data.objects.remove(lamp)
            bpy.data.lights.remove(data)
    if sky.fill != 1.0 and world.node_tree is not None:
        for name in ("Overhead", "Horizon", "Below", "Glow Colour", "Cloud Colour", "Cloud Shade"):
            colour = cast(Any, world.node_tree.nodes[name].outputs[0])
            colour.default_value = (*(sky.fill * v for v in colour.default_value[:3]), 1.0)
    return world


def _exposed(scene: bpy.types.Scene, about: Subject, setup: Setup) -> float:
    """How far to open the shutter, in stops, for the picture to be as bright as the mood has it."""
    if about.inside is not None:
        bpy.context.view_layer.update()
        found = _viewpoint(scene, about)
        if found is not None:
            camera, own = found
            try:
                bright = _brightness(scene, camera)
            finally:
                if own:
                    data = camera.data
                    bpy.data.objects.remove(camera)
                    if data is not None:
                        bpy.data.batch_remove([data])
            if bright is not None:
                return max(-6.0, min(9.0, math.log2(setup.bright / bright)))
    level = math.pi * max((one.level for one in setup.lights),
                          default=0.0) * 0.6 + math.pi * float(np.mean(setup.around))
    home = _own(scene)
    if setup.sky is not None and home is not None:
        for obj in home.objects:
            if obj.type == 'LIGHT' and cast(Any, obj.data).type == 'SUN':
                level += 0.62 * float(cast(Any, obj.data).energy)
        world = scene.world
        tree = None if world is None else world.node_tree
        if tree is not None:
            level += math.pi * 0.5 * sum(float(np.mean(cast(Any, tree.nodes[name].outputs[0]).default_value[:3]))
                                         for name in ("Overhead", "Horizon"))
    # Of what falls on it a thing sends back a quarter, but rock, grass and trees half of that.
    share = 0.13 if about.kind == "LAND" else 0.25
    return max(-6.0, min(9.0, math.log2(setup.bright / max(share * level / math.pi, 1e-5))))
