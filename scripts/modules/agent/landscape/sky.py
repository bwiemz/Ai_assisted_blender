# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
The time of the day: a sun that stands where it does at that hour, month and latitude, a moon for
the night, and a sky that goes with them. Setting the hour only moves and colours them, so it is
done at once, and it can be keyframed.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from typing import Any, cast

import bpy
import numpy as np

from .._numbers import number, shown
from .._result import returns
from ._make import LANDSCAPE, TAG, Nodes, keep
from .plants import scatter_group, undress
from .seasons import MONTH, group, month_of, now

__all__ = (
    "HOUR",
    "daylight",
    "follow",
    "season",
    "sun_at",
)

Colour = tuple[float, float, float]

#: The hour a landscape's sky is made at: a warm sun, low enough to model the land.
HOUR = 16.0
_LATITUDE = 45.0
_CLOUDS = 0.3
#: The property of a sun: what ``daylight`` set it to, as JSON.
RECORD = "agent_daylight"
#: The property of a scene lit by ``agent.lighting``.
_MOOD = "agent_lighting"

# By the sun's height in degrees: the light's strength and colour, the sky overhead, at the horizon and
# below it, how strong the glow about the sun is and its colour, and how far the stars are out.
_KEYS: tuple[tuple[float, float, Colour, Colour, Colour, Colour, float, Colour, float], ...] = (
    (-90, 0.0, (1.0, 0.4, 0.2), (0.0045, 0.008, 0.022), (0.014, 0.022, 0.045), (0.004, 0.005, 0.008), 0.0, (0.3, 0.2, 0.2), 1.0),
    (-14, 0.0, (1.0, 0.4, 0.2), (0.0055, 0.01, 0.028), (0.022, 0.032, 0.062), (0.005, 0.006, 0.01), 0.0, (0.5, 0.25, 0.2), 1.0),
    (-6, 0.0, (1.0, 0.4, 0.2), (0.022, 0.042, 0.115), (0.17, 0.13, 0.19), (0.025, 0.025, 0.035), 0.45, (0.9, 0.34, 0.16), 0.25),
    (-1, 0.02, (1.0, 0.36, 0.14), (0.06, 0.11, 0.25), (0.52, 0.32, 0.25), (0.07, 0.065, 0.075), 0.9, (1.6, 0.6, 0.2), 0.0),
    (4, 1.5, (1.0, 0.5, 0.22), (0.1, 0.2, 0.42), (0.74, 0.55, 0.4), (0.16, 0.14, 0.13), 1.0, (1.9, 0.95, 0.4), 0.0),
    (12, 3.4, (1.0, 0.74, 0.47), (0.12, 0.26, 0.56), (0.7, 0.68, 0.62), (0.26, 0.26, 0.25), 0.75, (1.5, 1.1, 0.7), 0.0),
    (34, 5.0, (1.0, 0.93, 0.82), (0.13, 0.3, 0.66), (0.62, 0.74, 0.86), (0.3, 0.33, 0.33), 0.35, (1.2, 1.1, 0.95), 0.0),
    (90, 5.6, (1.0, 0.97, 0.92), (0.1, 0.27, 0.68), (0.56, 0.71, 0.88), (0.31, 0.34, 0.34), 0.25, (1.1, 1.08, 1.0), 0.0),
)
_MOONLIGHT = 0.16


def sun_at(hour: float, month: float = 7.0, latitude: float = _LATITUDE) -> tuple[float, float]:
    """The sun's height above the horizon and its bearing clockwise from north, in degrees; the hour
    is the sun's own, 12 when it stands highest."""
    tilt = math.radians(23.44) * math.cos(2.0 * math.pi * (month - 6.2) / 12.0)
    north, turn = math.radians(latitude), math.radians(15.0 * (hour - 12.0))
    up = math.sin(north) * math.sin(tilt) + math.cos(north) * math.cos(tilt) * math.cos(turn)
    east = -math.cos(tilt) * math.sin(turn)
    ahead = math.sin(tilt) * math.cos(north) - math.cos(tilt) * math.sin(north) * math.cos(turn)
    return math.degrees(math.asin(max(-1.0, min(1.0, up)))), math.degrees(math.atan2(east, ahead)) % 360.0


def _mixed(height: float) -> tuple[float, Colour, Colour, Colour, Colour, float, Colour, float]:
    """``_KEYS`` between its rows."""
    at = [row[0] for row in _KEYS]
    flat = np.array([[row[1], *row[2], *row[3], *row[4], *row[5], row[6], *row[7], row[8]] for row in _KEYS])
    v = [float(np.interp(height, at, flat[:, k])) for k in range(flat.shape[1])]
    return (v[0], (v[1], v[2], v[3]), (v[4], v[5], v[6]), (v[7], v[8], v[9]), (v[10], v[11], v[12]), v[13],
            (v[14], v[15], v[16]), v[17])


def _toward(height: float, bearing: float) -> Colour:
    """The unit vector to a place in the sky."""
    h, b = math.radians(height), math.radians(bearing)
    return math.cos(h) * math.sin(b), math.cos(h) * math.cos(b), math.sin(h)


def _world(name: str) -> bpy.types.World:
    """A sky whose colours are inputs of named nodes, for ``daylight`` to set."""
    world = bpy.data.worlds.new(name)
    world[TAG] = True
    tree = world.node_tree
    assert tree is not None
    tree.nodes.clear()
    nodes = Nodes(tree)

    def colour(label: str) -> Any:
        node = nodes.add("ShaderNodeRGB", name=label, label=label)
        return node.outputs[0]

    def value(label: str) -> Any:
        node = nodes.add("ShaderNodeValue", name=label, label=label)
        return node.outputs[0]

    way = nodes.add("ShaderNodeTexCoord").outputs["Generated"]
    up = nodes.add("ShaderNodeSeparateXYZ", {"Vector": way}).outputs[2]
    zenith, horizon, below = colour("Overhead"), colour("Horizon"), colour("Below")
    sky = nodes.mix(nodes.ramp(up, 0.0, 0.42), horizon, zenith)
    to_sun = nodes.add("ShaderNodeCombineXYZ", name="To the Sun", label="To the Sun").outputs[0]
    facing = nodes.add("ShaderNodeVectorMath", {0: way, 1: to_sun}, operation='DOT_PRODUCT').outputs["Value"]
    near = nodes.math('MAXIMUM', facing, 0.0)
    halo = nodes.math('ADD', nodes.math('MULTIPLY', nodes.math('POWER', near, 7.0), 0.45), nodes.math('POWER', near, 90.0))
    # The glow lies along the horizon at dusk.
    halo = nodes.math('MULTIPLY', nodes.math('MULTIPLY', halo, value("Glow")), nodes.ramp(up, 0.7, 0.0, 0.35, 1.0))
    sky = nodes.mix(halo, sky, colour("Glow Colour"), 'ADD')
    # Clouds: noise on a plane overhead, thinning toward the horizon.
    parts = nodes.add("ShaderNodeSeparateXYZ", {"Vector": way}).outputs
    far = nodes.math('ADD', nodes.math('MAXIMUM', up, 0.0), 0.11)
    plane = nodes.add("ShaderNodeCombineXYZ", {0: nodes.math('DIVIDE', parts[0], far), 1: nodes.math('DIVIDE', parts[1], far),
                                               2: value("Cloud Drift")}).outputs[0]
    puffs = nodes.noise(plane, 0.75, 6.0, Roughness=0.58)
    amount = value("Clouds")
    edge = nodes.math('SUBTRACT', 0.8, nodes.math('MULTIPLY', amount, 0.5))
    thick = nodes.add("ShaderNodeMapRange", {"Value": puffs, "From Min": edge, "From Max": nodes.math('ADD', edge, 0.2)},
                      interpolation_type='SMOOTHSTEP').outputs["Result"]
    lit = nodes.mix(nodes.ramp(puffs, 0.45, 0.8), colour("Cloud Colour"), colour("Cloud Shade"))
    cover = nodes.math('MULTIPLY', thick, nodes.ramp(up, 0.01, 0.16, 0.0, 0.9))
    sky = nodes.mix(cover, sky, lit)
    # Stars, but not through the clouds. Shaders are mixed, not colours, so that by day, and under the
    # horizon, a renderer passes over what does not show.
    points = nodes.add("ShaderNodeTexVoronoi", {"Vector": way, "Scale": 130.0}).outputs
    bright = nodes.math('MULTIPLY', nodes.ramp(points["Distance"], 0.035, 0.1, 1.0, 0.0), nodes.math(
        'POWER', nodes.add("ShaderNodeSeparateColor", {"Color": points["Color"]}).outputs[0], 5.0))
    out = value("Stars")
    bright = nodes.math('MULTIPLY', nodes.math('MULTIPLY', nodes.math('MULTIPLY', bright, out), nodes.ramp(up, 0.02, 0.2)),
                        nodes.math('SUBTRACT', 1.0, cover))

    def lights(color: Any) -> Any:
        return nodes.add("ShaderNodeBackground", {"Color": color, "Strength": 1.15}).outputs[0]

    night = lights(nodes.mix(bright, sky, (1.6, 1.7, 2.0, 1.0), 'ADD'))
    above = nodes.add("ShaderNodeMixShader", {0: nodes.math('GREATER_THAN', out, 0.0), 1: lights(sky), 2: night}).outputs[0]
    whole = nodes.add("ShaderNodeMixShader", {0: nodes.ramp(up, -0.2, 0.0), 1: lights(below), 2: above}).outputs[0]
    _ = nodes.add("ShaderNodeOutputWorld", {"Surface": whole})
    cycles: Any = getattr(world, "cycles", None)
    if cycles is not None:  # a sky without a sun in it needs no fine map of where its light comes from
        cycles.sampling_method, cycles.sample_map_resolution = 'MANUAL', 256
    return world


def _lamp(name: str, home: bpy.types.Collection, angle: float) -> bpy.types.Object:
    lamp: Any = bpy.data.lights.new(name, 'SUN')
    lamp.angle = math.radians(angle)
    made = bpy.data.objects.new(name, lamp)
    home.objects.link(made)
    return made


def _suns(scene: bpy.types.Scene) -> list[bpy.types.Object]:
    return [obj for obj in scene.collection.all_objects if RECORD in obj]


def make(scene: bpy.types.Scene, home: bpy.types.Collection, name: str) -> bpy.types.Object:
    """A sun and a moon in ``home`` and a sky for the scene, for ``daylight`` to set. The scene's other
    suns of this kind are left as they are."""
    sun, moon = _lamp(f"{name} Sun", home, 0.7), _lamp(f"{name} Moon", home, 0.6)
    world = _world(f"{name} Sky")
    scene.world = world
    sun[RECORD] = "{}"
    sun["agent_moon"] = moon
    sun["agent_world"] = world
    return sun


def _key(owner: Any, path: str, frame: int | None) -> None:
    if frame is not None:
        _ = owner.keyframe_insert(path, frame=frame)


def _set(sun: bpy.types.Object, hour: float, month: float, latitude: float, clouds: float, frame: int | None
         ) -> tuple[float, float]:
    """Turn and colour a sun, its moon and its sky for a time of the day."""
    height, bearing = sun_at(hour, month, latitude)
    # The moon stands across from the sun, never under the horizon's haze.
    moon = max(28.0, min(max(-height, 0.0) * 1.4, 70.0)), bearing + 160.0
    stand(sun, height, bearing, clouds, moon, drift=0.05 * hour, frame=frame)
    sun[RECORD] = json.dumps({"hour": hour, "month": month, "latitude": latitude, "clouds": clouds})
    return height, bearing


def stand(sun: bpy.types.Object, height: float, bearing: float, clouds: float, moonrise: tuple[float, float], *,
          drift: float = 0.0, frame: int | None = None) -> None:
    """
    Turn and colour a sun of ``make``, its moon and its sky for the sun ``height`` degrees above the horizon at a
    ``bearing`` clockwise from north, and the moon at the height and bearing of ``moonrise``.
    """
    strength, light, overhead, horizon, below, glow, glow_colour, stars = _mixed(height)
    grey = 0.55 * clouds
    moon = sun.get("agent_moon")
    rise = max(-height, 0.0)
    # An overcast sun is weaker, and what it lights is greyer.
    lamps: list[tuple[object, float, float, float, Colour]] = [
        (sun, height, bearing, strength * (1.0 - 0.75 * clouds ** 3), light),
        (moon, *moonrise, _MOONLIGHT * min(max(rise - 4.0, 0.0) / 6.0, 1.0),
         (0.55, 0.7, 1.0))]
    for lamp, up, turn, energy, colour in lamps:
        if not isinstance(lamp, bpy.types.Object) or not isinstance(lamp.data, bpy.types.Light):
            continue
        lamp.rotation_mode = 'XYZ'
        # Turned on without a jump back through north, or a keyframed sun would spin round.
        aim = math.pi - math.radians(turn)
        old = lamp.rotation_euler[2]
        if frame is not None:
            aim += 2.0 * math.pi * round((old - aim) / (2.0 * math.pi))
        lamp.rotation_euler = (math.pi / 2.0 - math.radians(up), 0.0, aim)
        data: Any = lamp.data
        data.energy, data.color = energy, colour
        _key(lamp, "rotation_euler", frame)
        _key(data, "energy", frame)
        _key(data, "color", frame)
    world = sun.get("agent_world")
    tree = world.node_tree if isinstance(world, bpy.types.World) else None
    if tree is not None:
        def dulled(colour: Colour) -> Colour:
            mean = sum(colour) / 3.0
            return cast("Colour", tuple(c + (0.92 * mean - c) * grey for c in colour))

        day = min(max((height + 6.0) / 18.0, 0.0), 1.0)
        white = tuple((0.35 * h + 0.65 * s) * (0.25 + 0.85 * day) for h, s in zip(horizon, light, strict=True))
        shade = tuple(0.62 * h * (0.4 + 0.6 * day) for h in horizon)
        toward = _toward(height, bearing)
        inputs: dict[str, Any] = {
            "Overhead": (*dulled(overhead), 1.0), "Horizon": (*dulled(horizon), 1.0), "Below": (*below, 1.0),
            "Glow Colour": (*glow_colour, 1.0), "Glow": glow * (1.0 - 0.6 * clouds), "Stars": stars, "Clouds": clouds,
            "Cloud Colour": (*white, 1.0), "Cloud Shade": (*shade, 1.0), "Cloud Drift": drift}
        for name, value in inputs.items():
            node = tree.nodes.get(name)
            if node is not None:
                cast("Any", node.outputs[0]).default_value = value
                _key(node.outputs[0], "default_value", frame)
        aimed = tree.nodes.get("To the Sun")
        if aimed is not None:
            for socket, value in zip(aimed.inputs, toward, strict=True):
                cast("Any", socket).default_value = value
                _key(socket, "default_value", frame)


def read(sun: bpy.types.Object) -> dict[str, float]:
    """What a sun was last set to."""
    try:
        found = json.loads(str(sun.get(RECORD, "{}")))
    except json.JSONDecodeError:
        found = {}
    return {str(key): float(value) for key, value in found.items()} if isinstance(found, dict) else {}


def season(when: str | float, *, frame: int | None = None) -> float:
    """
    Set the time of the year of the file's landscapes: SPRING, SUMMER, AUTUMN, WINTER, or a month
    (10.5: late October). What it does to a place depends on its climate: none in the tropics,
    snow in the valleys of a boreal land, only on the heights of a mediterranean one. The sun of
    ``daylight`` moves with it.

    :param frame: Also keyframe it there, for a year to go by.
    :return: The month.
    :raises ValueError: For no season or month, or when the file has no landscape.
    """
    month = month_of(when)
    tree = group()
    if tree is None:
        raise ValueError("the file has no landscape to change the season of")
    if frame is not None and (isinstance(frame, bool) or not isinstance(cast(object, frame), int)):
        raise TypeError(f"frame must be a whole number, not {shown(frame)}")
    undress(month)
    scattered = scatter_group()
    for each in (tree, scattered):
        if each is not None:
            socket: Any = each.nodes[MONTH].outputs[0]
            socket.default_value = month
            if frame is not None:
                _ = socket.keyframe_insert("default_value", frame=frame)
    follow(month, frame=frame)
    return month


def follow(month: float, *, frame: int | None = None) -> None:
    """Move every sun of ``daylight``'s to another month, at the hour it stands at."""
    for scene in bpy.data.scenes:
        for sun in _suns(scene):
            was = read(sun)
            if was:
                _ = _set(sun, was["hour"], month, was["latitude"], was["clouds"], frame)


@returns("sun", "hour", "month", "height", "bearing", "latitude", "clouds")
def daylight(hour: float = HOUR, *, latitude: float | None = None, clouds: float | None = None,
             frame: int | None = None) -> dict[str, Any]:
    """
    Set the time of the day of the scene: where the sun stands at that hour in the landscape's season
    (``season``), its light, the moon's, and the sky's colours, from dawn through dusk to a
    night with stars. A scene without a sun and sky of this kind gets them, in the collection of
    its landscape if it has one, and the world it had stays in the file.

    :param hour: 0 to 24 by the sun: at 12 it stands highest.
    :param latitude: Degrees north of the equator (-90 to 90): how high the sun climbs; by
        default as it was, at first 45. The sun crosses the south of the sky north of the tropics.
    :param clouds: 0 (clear) to 1 (overcast); by default as it was, at first 0.3.
    :param frame: Also keyframe it there: once an hour is enough for a day to go by.
    :return: What it was set to, with the sun's ``height`` above the horizon and ``bearing`` from north in
        degrees.
    :raises ValueError: For a number out of range.
    """
    at = number(hour, "hour", low=0.0, high=24.0)
    if frame is not None and (isinstance(frame, bool) or not isinstance(cast(object, frame), int)):
        raise TypeError(f"frame must be a whole number, not {shown(frame)}")
    north = None if latitude is None else number(latitude, "latitude", low=-90.0, high=90.0)
    cover = None if clouds is None else number(clouds, "clouds", low=0.0, high=1.0)
    scene = bpy.context.scene
    if scene is None:
        raise RuntimeError("there is no scene to light")
    if _MOOD in scene:  # the last one asked has the say
        from ..lighting import clear

        _ = clear(scene)
    suns: Sequence[bpy.types.Object] = _suns(scene)
    if not suns:
        land = next((c for c in scene.collection.children_recursive if LANDSCAPE in c), None)
        sun = make(scene, scene.collection if land is None else land, "Landscape" if land is None else land.name)
        if land is not None:
            keep(land, sun, sun["agent_moon"])
        suns = [sun]
    height = bearing = 0.0
    month = now()
    for sun in suns:
        was = read(sun)
        north = was.get("latitude", _LATITUDE) if north is None else north
        cover = was.get("clouds", _CLOUDS) if cover is None else cover
        height, bearing = _set(sun, at, month, north, cover, frame)
        world = sun.get("agent_world")
        if isinstance(world, bpy.types.World):
            scene.world = world
    if "agent_weather" in scene:  # its clouds go over the new sky too
        from ..weather import follow

        follow(scene)
    return {"sun": suns[0].name, "hour": at, "month": month, "height": height, "bearing": bearing,
            "latitude": north, "clouds": cover}
