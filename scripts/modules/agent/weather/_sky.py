# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
The weather overhead: clouds in front of whatever sky the scene has, its suns dimmed behind them, fog, and
lightning. The sky itself is not changed. One node is put before its output, and a sun is dimmed by its
exposure, which its strength, and any keyframes on that, know nothing of.
"""

from __future__ import annotations

import math
import os
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import bpy
import numpy as np
import numpy.typing as npt

from .. import image as _image
from .._stage import OWN
from ..landscape._make import Nodes
from ._dials import Dials, drive
from ._fall import BOLTS

__all__ = ("bolt_shapes", "dress", "fog_box", "is_plain", "sky_group", "strike", "undress")

Floats = npt.NDArray[np.float64]

_NODE = "Agent Weather"
#: In the fog's material: the node with the colour of the sky.
_LIGHT = "Weather Sky Light"
#: On a sun: the exposure it had.
_WAS = "agent_weather_was"


# -- The sky --------------------------------------------------------------------------------------


def sky_group(control: bpy.types.Object) -> bpy.types.ShaderNodeTree:
    """The node group that draws clouds over a sky, and lights them from within when lightning strikes."""
    tree: Any = bpy.data.node_groups.new("Weather Sky", 'ShaderNodeTree')
    tree[OWN] = "WEATHER"
    face = tree.interface
    face.new_socket("Surface", in_out='INPUT', socket_type='NodeSocketShader')
    light = face.new_socket("Light", in_out='INPUT', socket_type='NodeSocketColor')
    light.default_value, light.description = (0.6, 0.65, 0.7, 1.0), "How bright the sky is that the clouds are lit by"
    face.new_socket("Surface", in_out='OUTPUT', socket_type='NodeSocketShader')
    n = Nodes(tree)
    given = n.add("NodeGroupInput").outputs
    dials = Dials(n, control)
    clouds, darkness = dials("clouds"), dials("darkness")
    way = n.add("ShaderNodeTexCoord").outputs["Generated"]
    parts = n.add("ShaderNodeSeparateXYZ", {0: way}).outputs
    up = parts[2]
    # On a level sheet overhead, which goes with the wind.
    far = n.math('ADD', n.math('MAXIMUM', up, 0.0), 0.1)
    sheet = n.add("ShaderNodeCombineXYZ", {
        0: n.math('ADD', n.math('DIVIDE', parts[0], far), dials("sin(wind_from * 0.0174533) * t * 0.012")),
        1: n.math('ADD', n.math('DIVIDE', parts[1], far), dials("cos(wind_from * 0.0174533) * t * 0.012")),
        2: dials("t * 0.006")}).outputs[0]
    puffs = n.noise(sheet, 0.8, 7.0, Roughness=0.56)
    banks = n.noise(sheet, 0.24, 2.0)
    thick = n.math('ADD', n.math('MULTIPLY', puffs, 0.62), n.math('MULTIPLY', banks, 0.38))
    edge = n.math('MULTIPLY_ADD', clouds, -0.6, 0.72)
    cover = n.add("ShaderNodeMapRange", {"Value": thick, "From Min": edge, "From Max": n.math('ADD', edge, 0.17)},
                  interpolation_type='SMOOTHSTEP').outputs["Result"]
    # Toward the horizon one sees along the clouds, not between them.
    cover = n.add("ShaderNodeMix", {0: n.ramp(up, 0.24, 0.02), 2: cover, 3: n.math('POWER', clouds, 1.5)},
                  data_type='FLOAT').outputs[0]
    cover = n.math('MULTIPLY', cover, n.ramp(clouds, 0.0, 0.06))
    # White clouds are brighter than a blue sky; thin places let more light through, and a storm hardly any.
    tone = n.ramp(thick, 0.3, 0.68, 2.0, 1.4)
    deep = n.ramp(thick, 0.32, 0.62, 0.95, 0.24)
    tone = n.add("ShaderNodeMix", {0: darkness, 2: tone, 3: deep}, data_type='FLOAT').outputs[0]
    tone = n.math('MULTIPLY', tone, n.ramp(up, 0.0, 0.3, 1.18, 1.0))
    grey = n.add("ShaderNodeRGBToBW", {0: given["Light"]}).outputs[0]
    hue = n.mix(0.35, n.add("ShaderNodeCombineColor", {0: grey, 1: grey, 2: grey}).outputs[0], given["Light"])
    lit = n.vector('SCALE', hue, scale=n.math('MULTIPLY', tone, 0.92))
    above = n.add("ShaderNodeMixShader", {0: cover, 1: given["Surface"], 2: n.add("ShaderNodeBackground", {
        "Color": n.vector('MULTIPLY', lit, (0.94, 0.985, 1.05))}).outputs[0]}).outputs[0]
    # Under the horizon there is ground, which has no more light than the sky.
    dull = n.add("ShaderNodeMixShader", {0: dials("0.55 * clouds + 0.3 * darkness * clouds"), 1: given["Surface"],
                                         2: n.add("ShaderNodeBackground", {"Color": (0.0, 0.0, 0.0, 1.0)}).outputs[0]}
                 ).outputs[0]
    whole = n.add("ShaderNodeMixShader", {0: n.ramp(up, -0.06, 0.0), 1: dull, 2: above}).outputs[0]
    # Lightning: the clouds about it glow.
    bearing = math.radians(control["storm_bearing"])
    toward = (math.sin(bearing) * 0.95, math.cos(bearing) * 0.95, 0.31)
    facing = n.add("ShaderNodeVectorMath", {0: way, 1: toward}, operation='DOT_PRODUCT').outputs["Value"]
    glow = n.math('MULTIPLY_ADD', n.math('POWER', n.math('MAXIMUM', facing, 0.0), 9.0), 2.2, 0.3)
    glow = n.math('MULTIPLY', n.math('MULTIPLY', glow, n.ramp(thick, 0.3, 0.7, 1.3, 0.5)), n.ramp(up, -0.03, 0.02))
    struck = n.add("ShaderNodeBackground", {"Color": (0.62, 0.72, 1.0, 1.0), "Strength": n.math(
        'MULTIPLY', glow, dials("flash * 1.5"))}).outputs[0]
    _ = n.add("NodeGroupOutput", {0: n.add("ShaderNodeAddShader", {0: whole, 1: struck}).outputs[0]})
    return tree


def is_plain(world: bpy.types.World | None) -> bool:
    """Whether a scene's world is no more than one dull colour: there is no sky to put clouds in front of."""
    if world is None or world.node_tree is None:
        return True
    output: Any = next((node for node in world.node_tree.nodes if node.bl_idname == "ShaderNodeOutputWorld"), None)
    if output is None or not output.inputs["Surface"].is_linked:
        return True
    node = output.inputs["Surface"].links[0].from_node
    if node.bl_idname != "ShaderNodeBackground" or node.inputs[0].is_linked or node.inputs[1].is_linked:
        return False
    return max(node.inputs[0].default_value[:3]) * node.inputs[1].default_value < 0.25


def _light_of(world: bpy.types.World) -> tuple[float, float, float]:
    """How bright a sky is on the whole, its sun aside: a small picture of all of it, taken and thrown away."""
    scene = bpy.data.scenes.new("Weather Look")
    camera = bpy.data.cameras.new("Weather Look")
    eye = bpy.data.objects.new("Weather Look", camera)
    handle, path = tempfile.mkstemp(prefix="agent-weather-", suffix=".exr")
    os.close(handle)
    try:
        scene.collection.objects.link(eye)
        scene.camera, scene.world = eye, world
        eye.rotation_euler = (math.radians(90.0 + 45.0), 0.0, 0.0)
        camera.type = 'PANO'
        panorama: Any = camera
        panorama.panorama_type = 'EQUIRECTANGULAR'
        render: Any = scene.render
        render.engine, render.filepath, render.use_file_extension = 'CYCLES', path, False
        render.resolution_x, render.resolution_y, render.resolution_percentage = 64, 32, 100
        render.image_settings.file_format = 'OPEN_EXR'
        cycles: Any = getattr(scene, "cycles")  # noqa: B009
        cycles.device, cycles.samples, cycles.use_denoising = 'CPU', 4, False
        if 'FINISHED' not in bpy.ops.render.render(write_still=True, scene=scene.name):
            return 0.6, 0.65, 0.7
        pixels = _image.read(Path(path), origin="TOP")[..., :3].reshape(-1, 3)
        middle = np.median(pixels[np.isfinite(pixels).all(axis=1)], axis=0)
        return float(middle[0]), float(middle[1]), float(middle[2])
    except (RuntimeError, AttributeError, TypeError):  # no Cycles here to ask
        return 0.6, 0.65, 0.7
    finally:
        bpy.data.objects.remove(eye)
        bpy.data.cameras.remove(camera)
        bpy.data.scenes.remove(scene)
        Path(path).unlink(missing_ok=True)


def _shine(world: bpy.types.World, horizon: Any, light: Sequence[float]) -> None:
    """Give the fog the brightness of a sky; one whose colours go with the hour, that of the hour."""
    for look in bpy.data.materials:
        held: Any = look.node_tree.nodes.get(_LIGHT) if look.node_tree is not None and look.library is None else None
        if held is None:
            continue
        glow = held.outputs[0]
        _ = glow.driver_remove("default_value")
        if horizon is None:  # nearly grey, as it is light from all of the sky
            grey = 0.2126 * light[0] + 0.7152 * light[1] + 0.0722 * light[2]
            glow.default_value = (*(0.8 * grey + 0.2 * value for value in light[:3]), 1.0)
            continue
        for index in range(3):
            driver = glow.driver_add("default_value", index).driver
            driver.type, driver.expression = 'SCRIPTED', "0.2 * own + 0.8 * green"
            for name, channel in (("own", index), ("green", 1)):
                variable = driver.variables.new()
                variable.name, variable.type = name, 'SINGLE_PROP'
                target = variable.targets[0]
                target.id_type = 'WORLD'
                target.id, target.data_path = world, f'node_tree.nodes["Horizon"].outputs[0].default_value[{channel}]'


def dress(scene: bpy.types.Scene, control: bpy.types.Object, group: bpy.types.ShaderNodeTree) -> None:
    """Put the weather's clouds before a scene's sky, and its suns behind them."""
    world = scene.world
    tree: Any = None if world is None or world.library is not None else world.node_tree
    if world is not None and tree is not None:
        for output in [node for node in tree.nodes if node.bl_idname == "ShaderNodeOutputWorld"]:
            into = output.inputs["Surface"]
            if not into.is_linked:
                continue
            source = into.links[0].from_socket
            horizon: Any = tree.nodes.get("Horizon")
            node: Any = source.node
            if not node.name.startswith(_NODE):
                node = tree.nodes.new("ShaderNodeGroup")
                node.name = node.label = _NODE
                node.node_tree = group
                node.location = (output.location[0] - 10.0, output.location[1] - 160.0)
                if horizon is not None:  # a landscape's sky, whose colours go with the hour
                    _ = tree.links.new(horizon.outputs[0], node.inputs["Light"])
                else:
                    node.inputs["Light"].default_value = (*_light_of(world), 1.0)
                _ = tree.links.new(source, node.inputs["Surface"])
                _ = tree.links.new(node.outputs[0], into)
            _shine(world, horizon, tuple(node.inputs["Light"].default_value))
    for data in {obj.data for obj in scene.objects if obj.type == 'LIGHT' and OWN + "_flash" not in obj}:
        lamp: Any = data
        if lamp.type != 'SUN' or lamp.library is not None:
            continue
        if _WAS not in lamp:
            held = lamp.animation_data
            if held is not None and (any(curve.data_path == "exposure" for curve in held.drivers)):
                continue  # it follows something else
            lamp[_WAS] = float(lamp.exposure)
        drive(lamp, "exposure", f"{lamp[_WAS]:g} - 3.6 * pow(clouds, 2.2) - 2.6 * darkness * clouds", control)


def undress() -> None:
    """Every sky and sun of the file as it was."""
    for world in bpy.data.worlds:
        tree: Any = None if world.library is not None else world.node_tree
        if tree is None:
            continue
        for node in [node for node in tree.nodes if node.name.startswith(_NODE)]:
            before = node.inputs[0].links[0].from_socket if node.inputs[0].is_linked else None
            after = [link.to_socket for link in node.outputs[0].links]
            tree.nodes.remove(node)
            if before is not None:
                for socket in after:
                    _ = tree.links.new(before, socket)
    for data in bpy.data.lights:
        if _WAS in data:
            lamp: Any = data
            _ = lamp.driver_remove("exposure")
            lamp.exposure = lamp[_WAS]
            del lamp[_WAS]


# -- Fog ------------------------------------------------------------------------------------------


def fog_box(control: bpy.types.Object, home: bpy.types.Collection, low: Floats, high: Floats, reach: float,
            rooms: Sequence[Mapping[str, Any]]) -> bpy.types.Object:
    """
    The air with fog in it.

    :param reach: The distance that counts as far here: at full strength one sees less than half of it.
    :param rooms: The rooms there are: each is a hollow in the fog.
    """
    middle = (low + high) / 2.0
    boxes = [(low - middle, np.diag(high - low))]
    for room in rooms:
        corners = np.array(room["corners"], dtype=np.float64)
        up = np.array((0.0, 0.0, room["height"] + 0.08))
        boxes.append((corners[0] - (0.0, 0.0, 0.04) - middle, np.stack([corners[1] - corners[0], corners[3] - corners[0], up])))
    points: list[tuple[float, ...]] = []
    faces: list[tuple[int, ...]] = []
    for k, (start, sides) in enumerate(boxes):
        # A hollow's sides face the other way: what goes in there goes out of the fog.
        outward = (np.linalg.det(sides) > 0.0) == (k == 0)
        for face in ((0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)):
            faces.append(tuple(8 * k + corner for corner in (face if outward else face[::-1])))
        points += [tuple((start + np.array((x, y, z)) @ sides).tolist()) for x in (0, 1) for y in (0, 1) for z in (0, 1)]
    mesh = bpy.data.meshes.new("Weather Fog")
    mesh.from_pydata(points, [], faces)
    look = bpy.data.materials.new("Weather Fog")
    look[OWN] = mesh[OWN] = "WEATHER"
    tree = look.node_tree
    assert tree is not None
    tree.nodes.clear()
    n = Nodes(tree)
    dials = Dials(n, control)
    density = dials(f"{3.9 / (0.4 * reach):.6g} * pow(fog, 1.5)")
    # Light that bounced about in fog a hundred times is what makes it bright, and what a render would never get
    # to the end of. So most of it has the brightness of the sky, which it hides things behind, and takes none of
    # the light on its way to them; the rest is lit by the lamps there are.
    path = n.add("ShaderNodeLightPath").outputs
    seen = n.math('MULTIPLY', n.math('SUBTRACT', 1.0, path["Is Shadow Ray"]), n.math('SUBTRACT', 1.0, path["Is Diffuse Ray"]))
    density = n.math('MULTIPLY', density, seen)
    most = n.math('MULTIPLY', density, 0.75)
    sky = n.add("ShaderNodeRGB", label=_LIGHT)
    sky.name = _LIGHT
    hides = n.add("ShaderNodeVolumeAbsorption", {"Color": (0.0, 0.0, 0.0, 1.0), "Density": most}).outputs[0]
    glow = n.math('MULTIPLY', most, dials("1.2 - 0.9 * darkness + flash * 0.7"))
    bright = n.add("ShaderNodeEmission", {"Color": sky.outputs[0], "Strength": glow}).outputs[0]
    lit = n.add("ShaderNodeVolumeScatter", {"Color": (0.93, 0.96, 1.0, 1.0), "Density": n.math(
        'MULTIPLY', density, 0.25), "Anisotropy": 0.3}).outputs[0]
    volume = n.add("ShaderNodeAddShader", {0: n.add("ShaderNodeAddShader", {0: hides, 1: bright}).outputs[0], 1: lit})
    _ = n.add("ShaderNodeOutputMaterial", {"Volume": volume.outputs[0]})
    mesh.materials.append(look)
    box = bpy.data.objects.new("Weather Fog", mesh)
    home.objects.link(box)
    box.location = tuple(middle.tolist())
    box.display_type, box.hide_select = 'BOUNDS', True
    for path in ("hide_render", "hide_viewport"):  # clear air costs nothing
        drive(box, path, "1.0 if fog < 0.004 else 0.0", control)
    return box


# -- Lightning ------------------------------------------------------------------------------------


def strike(control: bpy.types.Object, home: bpy.types.Collection) -> bpy.types.Object:
    """The light of lightning: a sun for as long as a stroke lasts."""
    lamp: Any = bpy.data.lights.new("Weather Flash", 'SUN')
    lamp.angle, lamp.color = math.radians(1.0), (0.72, 0.82, 1.0)
    lamp[OWN] = "WEATHER"
    made = bpy.data.objects.new("Weather Flash", lamp)
    home.objects.link(made)
    made.hide_select = True
    made[OWN + "_flash"] = True
    made.rotation_euler = (math.radians(58.0), 0.0, math.pi - math.radians(control["storm_bearing"]))
    drive(lamp, "energy", "flash * 5.0", control)
    for path in ("hide_render", "hide_viewport"):  # its shadows take time even while it is dark
        drive(made, path, "1.0 if flash < 0.002 else 0.0", control)
    return made


def _ribbon(line: Floats, wide: Sequence[float]) -> tuple[list[tuple[float, float, float]], list[tuple[int, ...]]]:
    """A flat band along a line in the x, z plane."""
    along = np.gradient(line, axis=0)
    side = np.stack([along[:, 1], -along[:, 0]], axis=1) / np.maximum(np.linalg.norm(along, axis=1), 1e-9)[:, None]
    half = 0.5 * np.asarray(wide)[:, None]
    both = np.concatenate([line - side * half, line + side * half])
    count = len(line)
    return ([(float(x), 0.0, float(z)) for x, z in both],
            [(k, k + 1, count + k + 1, count + k) for k in range(count - 1)])


def _crooked(rng: np.random.Generator, start: Floats, end: Floats, turns: int, rough: float) -> Floats:
    """A line that breaks at every step: halved again and again, each middle put a little aside."""
    line = np.stack([start, end])
    shift = float(np.linalg.norm(end - start)) * rough
    for _ in range(turns):
        middle = (line[1:] + line[:-1]) / 2.0 + rng.normal(0.0, shift, (len(line) - 1, 2)) * (1.0, 0.35)
        out = np.empty((2 * len(line) - 1, 2))
        out[::2], out[1::2] = line, middle
        line, shift = out, shift * 0.52
    return line


def bolt_shapes() -> tuple[bpy.types.Collection, bpy.types.Material]:
    """Strokes of lightning to choose from, as tall as half of how far off they are, and what they glow with."""
    look = bpy.data.materials.new("Weather Lightning")
    home = bpy.data.collections.new("Weather Strokes")
    look[OWN] = home[OWN] = "WEATHER"
    for k in range(BOLTS):
        rng = np.random.default_rng((611, k))
        line = _crooked(rng, np.array((rng.normal(0.0, 0.07), 0.52)), np.array((0.0, -0.02)), 6, 0.075)
        points, faces = _ribbon(line, np.linspace(0.0034, 0.0021, len(line)).tolist())
        for _ in range(int(rng.integers(4, 8))):
            first = int(rng.integers(4, len(line) * 3 // 4))
            way = rng.choice((-1.0, 1.0)) * rng.uniform(0.35, 1.0)
            long = rng.uniform(0.06, 0.2) * (1.0 - first / len(line)) + 0.03
            branch = _crooked(rng, line[first], line[first] + np.array((way, -0.9)) * long, 4, 0.09)
            more, sides = _ribbon(branch, np.linspace(0.0017, 0.0004, len(branch)).tolist())
            faces += [tuple(corner + len(points) for corner in face) for face in sides]
            points += more
        mesh = bpy.data.meshes.new("Weather Stroke")
        mesh.from_pydata(points, [], faces)
        mesh[OWN] = "WEATHER"
        shape = bpy.data.objects.new("Weather Stroke", mesh)
        shape[OWN] = "WEATHER"
        home.objects.link(shape)
    return home, look


def bolt_look(look: bpy.types.Material, control: bpy.types.Object) -> None:
    tree = look.node_tree
    assert tree is not None
    tree.nodes.clear()
    n = Nodes(tree)
    glow = n.add("ShaderNodeEmission", {"Color": (0.72, 0.82, 1.0, 1.0), "Strength": Dials(n, control)("flash * 45.0")})
    _ = n.add("ShaderNodeOutputMaterial", {"Surface": glow.outputs[0]})
    cycles: Any = getattr(look, "cycles", None)
    if cycles is not None:  # the lamp gives the light, which is far easier to sample
        cycles.emission_sampling = 'NONE'
