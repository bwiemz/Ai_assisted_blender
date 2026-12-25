# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Weather for any scene: rain, thunderstorms, snow, blizzards and fog. Drops and flakes fall in front of the camera and
stop at roofs, the ground gets wet and fills with puddles or turns white, clouds draw over the sky the
scene has and its sun dims behind them, and lightning lights it all.

Everything follows a few numbers on an empty called ``Weather``, and each of them can be keyframed: a storm that
comes up is two calls of ``make`` with a ``frame``. Nothing is simulated, so any frame can be looked at first.
Nothing the scene had is changed for good: ``clear`` takes all of it away.

Typical use::

    agent.weather.make("STORM", strength=0.8, wind_from=300)
    agent.weather.make("CLEAR", frame=1)
    agent.weather.make("RAIN", strength=0.9, frame=120)
    agent.weather.change({"puddles": 0.9, "fog": 0.0})
    agent.weather.clear()
"""

from __future__ import annotations

__all__ = ("KINDS", "RECORD", "SETTINGS", "change", "clear", "control_of", "current", "follow", "make", "refresh")

import json
import math
from collections.abc import Mapping
from typing import Any, cast

import bpy
import numpy as np
from mathutils import Vector

from .._numbers import number, shown
from .._result import returns
from .._stage import OWN, room_at, stage
from .._weathers import KINDS, SETTINGS, values_of
from ..landscape._make import all_or_nothing
from ..schema import suggest
from . import _dials, _fall, _ground, _roofs, _sky

#: The scene's custom property with the weather last asked for, as JSON.
RECORD = "agent_weather"
#: On the collection: the sun of the sky it brought, and the world that was there before.
_SUN, _WORLD = "agent_weather_sun", "agent_weather_world"
_DOWN = Vector((0.0, 0.0, -1.0))


def _scene() -> bpy.types.Scene:
    scene = bpy.context.scene
    if scene is None:
        raise RuntimeError("there is no scene for weather")
    return scene


def _home(scene: bpy.types.Scene) -> bpy.types.Collection | None:
    return next((c for c in scene.collection.children_recursive if c.get(OWN) == "WEATHER"), None)


def control_of(scene: bpy.types.Scene | None = None) -> bpy.types.Object | None:
    """The empty whose custom properties are a scene's weather; None without weather."""
    home = _home(scene or _scene())
    return None if home is None else next((obj for obj in home.objects if "storm_bearing" in obj), None)


# -- Building it ----------------------------------------------------------------------------------


def _describe(control: bpy.types.Object, key: str, **told: object) -> None:
    """Set what the interface shows of a property: its range and description."""
    cast("Any", control.id_properties_ui(key)).update(**told)


def _new_control(scene: bpy.types.Scene, home: bpy.types.Collection) -> bpy.types.Object:
    control = bpy.data.objects.new("Weather", None)
    home.objects.link(control)
    control[OWN] = "WEATHER"
    control.empty_display_type, control.empty_display_size = 'SPHERE', 0.4
    camera = scene.camera
    bearing = 0.0
    if camera is not None:
        ahead = camera.matrix_world.to_quaternion() @ _DOWN
        bearing = math.degrees(math.atan2(ahead.x, ahead.y)) % 360.0
    for key, setting in SETTINGS.items():
        control[key] = 0.0
        _describe(control, key, min=0.0, max=setting.high, soft_min=0.0, soft_max=setting.high, default=0.0,
                  description=setting.note, precision=2)
    control["wind_from"] = (bearing + 60.0) % 360.0  # across the picture, and a little toward it
    control["storm_bearing"] = bearing
    _describe(control, "storm_bearing", min=0.0, max=360.0, description="Where lightning strikes, in degrees clockwise "
              "from north (Y)")
    for key in _dials.FLASH:
        control[key] = 0.0
    _describe(control, "flash", description="How bright lightning is at this moment")
    for key, expression in _dials.FLASH.items():
        _dials.drive(control, f'["{key}"]', expression, control)
    return control


def _own_blocks(control: bpy.types.Object | None, home: bpy.types.Collection | None) -> list[bpy.types.ID]:
    """What the weather made, but for its empty and its collection."""
    blocks: list[bpy.types.ID] = []
    for kind in ("objects", "collections", "meshes", "lights", "materials", "node_groups", "images"):
        blocks += [block for block in getattr(bpy.data, kind) if block.get(OWN) == "WEATHER" and block not in (control, home)
                   and not block.get(_ground.PLAIN)]
    return blocks


def _take_down(control: bpy.types.Object | None, home: bpy.types.Collection | None) -> None:
    _ground.unsoak()
    _sky.undress()
    bpy.data.batch_remove(_own_blocks(control, home))


def _put_up(scene: bpy.types.Scene, control: bpy.types.Object, home: bpy.types.Collection) -> tuple[int, list[str]]:
    """Everything that follows the control: fitted to the scene as it is now."""
    from ..interior import rooms_in

    where = stage(scene)
    camera = scene.camera
    if where.owners:
        low, high = where.surface.positions.min(axis=0), where.surface.positions.max(axis=0)
    else:
        low, high = np.array((-10.0, -10.0, 0.0)), np.array((10.0, 10.0, 3.0))
    eye = np.array(camera.matrix_world.translation[:]) if camera is not None else (low + high) / 2.0
    roofs = _roofs.look(where, low, high, eye)
    middle = (float((low[0] + high[0]) / 2.0), float((low[1] + high[1]) / 2.0), float(low[2]) + 5.0)

    looks = _fall.drops_look("Weather Rain", 0.45), _fall.drops_look("Weather Snow", 0.96)
    shapes, glow = _sky.bolt_shapes()
    _sky.bolt_look(glow, control)
    for name, group in (("Weather Falling", _fall.fall_group(control, roofs, looks, middle, camera)),
                        ("Weather Lightning", _fall.bolt_group(control, shapes, glow, middle, camera, float(low[2])))):
        mesh = bpy.data.meshes.new(name)
        mesh[OWN] = "WEATHER"
        obj = bpy.data.objects.new(name, mesh)
        obj[OWN] = "WEATHER"
        home.objects.link(obj)
        obj.hide_select = True
        # What is drawn thin so that one can see it at all should not darken the ground as a wall would.
        obj.visible_shadow = obj.visible_diffuse = obj.visible_volume_scatter = False
        cycles: Any = getattr(obj, "cycles", None)
        if cycles is not None:
            cycles.use_motion_blur = False  # a drop is as long as its blur already
        modifier: Any = obj.modifiers.new(name, 'NODES')
        modifier.node_group = group
    _sky.strike(control, home)[OWN] = "WEATHER"

    span = high - low
    reach = float(np.clip(0.5 * math.hypot(float(span[0]), float(span[1])), 15.0, 400.0))
    centre = (low + high) / 2.0
    half = np.maximum(0.55 * span, 3.0 * reach)
    box_low = np.minimum(np.array((centre[0] - half[0], centre[1] - half[1], low[2] - 0.5)), eye - 2.0)
    box_high = np.maximum(np.array((centre[0] + half[0], centre[1] + half[1], high[2] + 0.35 * reach)), eye + 2.0)
    fog = _sky.fog_box(control, home, box_low, box_high, reach, rooms_in(scene))
    fog[OWN] = "WEATHER"

    for obj in _ground.bare(scene):
        plain = next((m for m in bpy.data.materials if m.get(_ground.PLAIN)), None)
        if plain is None:
            plain = bpy.data.materials.new("Weather Plain")
            plain[_ground.PLAIN] = True
        cast("Any", obj.data).materials.append(plain)
    bpy.context.view_layer.update()
    count, left = _ground.soak(_ground.worn_by(scene), _ground.ground_group(control, roofs),
                               _ground.ripple_group(control, roofs))
    _sky.dress(scene, control, _sky.sky_group(control))
    return count, left


def _needs_sky(scene: bpy.types.Scene) -> bool:
    """Whether there is neither sky nor sun out there, but one dull colour."""
    if "agent_lighting" in scene or not _sky.is_plain(scene.world):
        return False
    if any(obj.type == 'LIGHT' and cast("Any", obj.data).type == 'SUN' and OWN not in obj for obj in scene.objects):
        return False
    from ..interior import rooms_in

    return scene.camera is None or room_at(rooms_in(scene), scene.camera.matrix_world.translation[:]) is None


# -- Setting it -----------------------------------------------------------------------------------


def _frame(frame: object) -> int | None:
    if frame is not None and (isinstance(frame, bool) or not isinstance(frame, int)):
        raise TypeError(f"frame must be a whole number, not {shown(frame)}")
    return frame


def _checked(settings: object, arg: str) -> dict[str, float]:
    if not isinstance(settings, Mapping):
        raise TypeError(f"{arg} must be a dict of settings and numbers, not {shown(settings)}")
    out: dict[str, float] = {}
    for key, value in cast("Mapping[object, object]", settings).items():
        if not isinstance(key, str) or key not in SETTINGS:
            raise ValueError(f"{arg}: there is no {shown(key)}{suggest(str(key), SETTINGS)}; settings: {', '.join(SETTINGS)}")
        out[key] = number(value, key, low=0.0, high=SETTINGS[key].high)
    return out


def _animated(control: bpy.types.Object) -> set[str]:
    """The settings that have keyframes."""
    from bpy_extras import anim_utils

    held = control.animation_data
    if held is None or held.action is None or held.action_slot is None:
        return set()
    bag = anim_utils.action_get_channelbag_for_slot(held.action, held.action_slot)
    paths = {curve.data_path for curve in (() if bag is None else bag.fcurves)}
    return {key for key in SETTINGS if f'["{key}"]' in paths}


def _set(control: bpy.types.Object, values: Mapping[str, float], frame: int | None) -> list[str]:
    """Set the settings, and keyframe them. Which of them have keyframes that will undo it at the next frame."""
    for key, value in values.items():
        control[key] = value
        if frame is not None:
            _ = control.keyframe_insert(f'["{key}"]', frame=frame)
    control.update_tag()
    bpy.context.view_layer.update()
    return [] if frame is not None else sorted(_animated(control) & set(values))


@returns("kind", "strength", "settings", "materials", "left", "animated", "frame")
def make(kind: str, *, strength: float = 0.6, wind: float | None = None, wind_from: float | None = None,
         settings: Mapping[str, float] | None = None, frame: int | None = None, fit: bool = True) -> dict[str, Any]:
    """
    Give the scene a weather, or change the one it has.

    It fits the scene as it is now: call it again (or ``refresh``) when houses or materials were added.
    A scene that has no sky and no sun gets both, for the clouds to be in front of.

    :param kind: One of ``KINDS``: CLEAR, OVERCAST, RAIN, STORM, SNOW, BLIZZARD, FOG or AFTER_RAIN. CLEAR is the same
        scene in dry weather, to animate from or to; ``clear`` takes the weather away.
    :param strength: 0 (hardly any) to 1 (all there is).
    :param wind: Its speed in metres a second (0 to 40); by default the kind's.
    :param wind_from: Where it comes from, in degrees clockwise from north, which is Y; by default as it was, at first
        from the side of the picture.
    :param settings: Any of ``SETTINGS`` to set otherwise than the kind has them: ``{"puddles": 1.0}``.
    :param frame: Also keyframe all of it there. The weather changes evenly from one such frame to the next.
    :param fit: False changes a weather the scene has already without fitting it to the scene again, which is
        instant: for a second keyframe.
    :return: ``settings``: what each was set to; ``materials``: how many follow the weather, and ``left``: the names of
        those that cannot, being linked from another file (not looked for without ``fit``); ``animated``: settings whose own keyframes take over again
        at the next frame, as no ``frame`` was given.
    :raises ValueError: For an unknown kind or setting, or a number out of range.
    """
    scene = _scene()
    name = str(kind).upper()
    if name not in KINDS:
        raise ValueError(f"kind: unknown {shown(kind)}{suggest(name, KINDS)}; kinds: {', '.join(KINDS)}")
    share = number(strength, "strength", low=0.0, high=1.0)
    at = _frame(frame)
    values = values_of(name, share)
    if wind is not None:
        values["wind"] = number(wind, "wind", low=0.0, high=SETTINGS["wind"].high)
    if wind_from is not None:
        values["wind_from"] = number(wind_from, "wind_from", low=-360.0, high=360.0) % 360.0
    values |= _checked({} if settings is None else settings, "settings")
    count, left = _built(scene) if fit or control_of(scene) is None else (_ground.soaked(), [])
    control = control_of(scene)
    assert control is not None
    if at is not None and "wind_from" not in values:
        values["wind_from"] = float(control["wind_from"])
    animated = _set(control, values, at)
    scene[RECORD] = json.dumps({"kind": name, "strength": share})
    return {"kind": name, "strength": share, "settings": {key: float(control[key]) for key in SETTINGS},
            "materials": count, "left": left, "animated": animated, "frame": at}


def _built(scene: bpy.types.Scene) -> tuple[int, list[str]]:
    control = control_of(scene)
    home = _home(scene)
    if control is not None and home is not None:
        _take_down(control, home)
        try:
            with all_or_nothing():
                return _put_up(scene, control, home)
        except BaseException:
            _ = clear(scene)
            raise
    if home is not None:  # its empty was deleted by hand
        _ = clear(scene)
    try:
        with all_or_nothing():
            home = bpy.data.collections.new("Weather")
            home[OWN] = "WEATHER"
            scene.collection.children.link(home)
            if _needs_sky(scene):
                from ..landscape.sky import daylight

                if scene.world is not None:
                    home[_WORLD] = scene.world
                home[_SUN] = bpy.data.objects[daylight(13.5, clouds=0.15)["sun"]]
            return _put_up(scene, _new_control(scene, home), home)
    except BaseException:
        _ground.unsoak()
        _sky.undress()
        raise


@returns("settings", "animated", "frame")
def change(settings: Mapping[str, float], *, frame: int | None = None) -> dict[str, Any]:
    """
    Set some numbers of the scene's weather, at once.

    :param settings: Any of ``SETTINGS`` and what to set it to.
    :param frame: Also keyframe them there.
    :return: As ``make``: ``settings``, all of them as they are now, and ``animated``.
    :raises ValueError: Without weather, for an unknown setting, or a number out of range.
    """
    values = _checked(settings, "settings")
    at = _frame(frame)
    control = control_of()
    if control is None:
        raise ValueError("the scene has no weather to change: make one first")
    animated = _set(control, values, at)
    return {"settings": {key: float(control[key]) for key in SETTINGS}, "animated": animated, "frame": at}


@returns("materials", "left")
def refresh() -> dict[str, Any]:
    """
    Fit the weather to the scene as it is now, after things were added or moved: what is under a roof, which
    materials get wet. Its settings and their keyframes stay.

    :raises ValueError: Without weather.
    """
    scene = _scene()
    if control_of(scene) is None:
        raise ValueError("the scene has no weather to refresh: make one first")
    count, left = _built(scene)
    return {"materials": count, "left": left}


def follow(scene: bpy.types.Scene) -> None:
    """Draw the scene's clouds over the sky it has now, and dim the suns it has now, if it has weather. Moods and the
    time of day see to it themselves."""
    control = control_of(scene)
    group = next((g for g in bpy.data.node_groups if g.get(OWN) == "WEATHER" and g.name.startswith("Weather Sky")), None)
    if control is not None and isinstance(group, bpy.types.ShaderNodeTree):
        _sky.dress(scene, control, group)


@returns("kind", "strength", "settings", "keyframes")
def current(scene: bpy.types.Scene | None = None) -> dict[str, Any] | None:
    """The scene's weather: the kind and strength last asked for, its settings as they are at this frame, and the
    names of those that have keyframes. None without one."""
    scene = scene or _scene()
    control = control_of(scene)
    if control is None:
        return None
    try:
        record = json.loads(str(scene.get(RECORD, "{}")))
    except json.JSONDecodeError:
        record = {}
    held = record if isinstance(record, dict) else {}
    kind = held.get("kind")
    return {"kind": kind if kind in KINDS else "CLEAR", "strength": float(held.get("strength", 0.6)),
            "settings": {key: float(control.get(key, 0.0)) for key in SETTINGS}, "keyframes": sorted(_animated(control))}


@returns("cleared")
def clear(scene: bpy.types.Scene | None = None) -> dict[str, Any]:
    """
    Take the weather away: the ground, the sky and the sun are as they were.

    :return: ``cleared``: whether there was any.
    """
    scene = scene or _scene()
    home = _home(scene)
    was = home is not None or RECORD in scene
    _take_down(None, None if home is None else home)
    if home is not None:
        sun, world = home.get(_SUN), home.get(_WORLD)
        bpy.data.collections.remove(home)
        if isinstance(sun, bpy.types.Object):
            own = sun.get("agent_world"), sun.get("agent_moon")
            if scene.world is not None and scene.world == own[0]:
                scene.world = world if isinstance(world, bpy.types.World) else None
            lamps = [obj for obj in (sun, own[1]) if isinstance(obj, bpy.types.Object)]
            data = [obj.data for obj in lamps]
            bpy.data.batch_remove(lamps)
            bpy.data.batch_remove([block for block in (*data, own[0]) if isinstance(block, bpy.types.ID) and not block.users])
    for plain in [m for m in bpy.data.materials if m.get(_ground.PLAIN)]:
        for mesh in bpy.data.meshes:
            if len(mesh.materials) == 1 and mesh.materials[0] == plain:
                mesh.materials.clear()
        if not plain.users:
            bpy.data.materials.remove(plain)
    if RECORD in scene:
        del scene[RECORD]
    bpy.context.view_layer.update()
    return {"cleared": was}
