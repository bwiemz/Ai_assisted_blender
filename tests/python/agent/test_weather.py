# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# pyright: reportPrivateUsage=false, reportAttributeAccessIssue=false, reportOptionalMemberAccess=false
# pyright: reportOptionalSubscript=false, reportArgumentType=false, reportCallIssue=false

"""
``agent.weather``: what falls stops at roofs and comes down with the wind, the ground gets wet under the open sky only,
the settings can be keyframed, and all is as it was once it is cleared; and the Weather panel.
"""

import json
import math
import operator
import tempfile
import unittest
from pathlib import Path
from typing import Any, cast, override

import addon_utils
import bpy
import numpy as np
import numpy.typing as npt
from agent import _mcp, image, interior, lighting, toon, weather
from agent._weathers import KINDS, SETTINGS, values_of
from agent.landscape import sky
from mathutils import Vector


def state() -> dict[str, Any]:
    """Everything a weather may change."""
    scene = bpy.context.scene
    kinds = ("objects", "collections", "meshes", "materials", "lights", "worlds", "cameras", "images", "node_groups", "scenes",
             "actions")
    trees = {**{m.name: m.node_tree for m in bpy.data.materials}, **{w.name: w.node_tree for w in bpy.data.worlds}}
    return {**{kind: sorted(block.name for block in getattr(bpy.data, kind)) for kind in kinds},
            "world": scene.world and scene.world.name, "keys": sorted(scene.keys()),
            "nodes": {name: sorted(node.name for node in tree.nodes) for name, tree in trees.items() if tree},
            "links": {name: sorted((link.from_node.name, link.from_socket.name, link.to_node.name, link.to_socket.name)
                                   for link in tree.links) for name, tree in trees.items() if tree},
            "slots": {mesh.name: [m and m.name for m in mesh.materials] for mesh in bpy.data.meshes},
            "suns": {data.name: (round(data.energy, 4), round(data.exposure, 4), data.animation_data is None or not len(
                data.animation_data.drivers)) for data in bpy.data.lights}}


def material(name: str, colour: tuple[float, float, float] = (0.5, 0.5, 0.5)) -> bpy.types.Material:
    made = bpy.data.materials.new(name)
    shader = next(node for node in made.node_tree.nodes if node.type == 'BSDF_PRINCIPLED')
    shader.inputs["Base Color"].default_value = (*colour, 1.0)
    return made


def box(name: str, low: tuple[float, float, float], high: tuple[float, float, float],
        look: bpy.types.Material | None = None) -> bpy.types.Object:
    points = [(x, y, z) for x in (low[0], high[0]) for y in (low[1], high[1]) for z in (low[2], high[2])]
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(points, [], [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)])
    if look is not None:
        mesh.materials.append(look)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def falling(frame: int = 1) -> npt.NDArray[np.float64]:
    """Where the points of the drops and flakes are at a frame."""
    bpy.context.scene.frame_set(frame)
    mesh = bpy.data.objects["Weather Falling"].evaluated_get(bpy.context.evaluated_depsgraph_get()).data
    points = np.empty(3 * len(mesh.vertices))
    mesh.vertices.foreach_get("co", points)
    return points.reshape(-1, 3)


class Clean(unittest.TestCase):
    @override
    def setUp(self) -> None:
        _ = bpy.ops.wm.read_homefile(use_empty=True, use_factory_startup=True)
        scene = bpy.context.scene
        scene.world = bpy.data.worlds.new("Mine")
        camera = bpy.data.objects.new("Camera", bpy.data.cameras.new("Camera"))
        scene.collection.objects.link(camera)
        camera.location, camera.rotation_euler = (0.0, -14.0, 1.7), (math.radians(88.0), 0.0, 0.0)
        scene.camera = camera
        bpy.context.view_layer.update()

    def yard(self) -> None:
        """A yard, and a roof on it that is high enough to stand under."""
        _ = box("Yard", (-20.0, -20.0, -0.2), (20.0, 20.0, 0.0), material("Paving"))
        _ = box("Roof", (-3.0, -3.0, 3.0), (3.0, 3.0, 3.3), material("Tiles"))


class SettingTest(Clean):
    def test_every_kind(self) -> None:
        self.yard()
        for name in KINDS:
            with self.subTest(kind=name):
                made = weather.make(name, strength=0.5)
                self.assertEqual((made["kind"], made["materials"], made["left"], made["animated"]), (name, 2, [], []))
                for key, value in values_of(name, 0.5).items():
                    self.assertAlmostEqual(made["settings"][key], value, places=4, msg=key)
        found = weather.current()
        self.assertEqual((found["kind"], found["strength"], found["keyframes"]), ("AFTER_RAIN", 0.5, []))

    def test_more_is_more(self) -> None:
        for name in KINDS:
            weak, strong = values_of(name, 0.0), values_of(name, 1.0)
            for key, setting in SETTINGS.items():
                if key != "wind_from":
                    self.assertLessEqual(0.0, weak[key], (name, key))
                    self.assertLessEqual(weak[key], strong[key], (name, key))
                    self.assertLessEqual(strong[key], setting.high, (name, key))

    def test_own_settings(self) -> None:
        self.yard()
        made = weather.make("rain", wind=12.0, wind_from=-90.0, settings={"puddles": 1.0})
        self.assertEqual((made["settings"]["wind"], made["settings"]["wind_from"], made["settings"]["puddles"]), (12.0, 270.0, 1.0))
        self.assertEqual(weather.make("RAIN")["settings"]["wind_from"], 270.0)  # stays as it was

    def test_bad_input(self) -> None:
        self.yard()
        for error, message, call in (
                (ValueError, "SNOW", lambda: weather.make("SNOWY")),
                (ValueError, "strength", lambda: weather.make("RAIN", strength=1.5)),
                (ValueError, "wind", lambda: weather.make("RAIN", wind=99.0)),
                (ValueError, "puddles", lambda: weather.make("RAIN", settings={"puddle": 1.0})),
                (TypeError, "frame", lambda: weather.make("RAIN", frame=cast("int", 1.5))),
                (TypeError, "settings", lambda: weather.make("RAIN", settings=cast("Any", [1]))),
                (ValueError, "no weather", lambda: weather.change({"rain": 1.0})),
                (ValueError, "no weather", weather.refresh)):
            with self.subTest(message=message), self.assertRaisesRegex(error, message):
                _ = call()
        self.assertIsNone(weather.current())
        self.assertNotIn("Weather", bpy.data.objects)

    def test_keyframes(self) -> None:
        self.yard()
        _ = weather.make("CLEAR", frame=1)
        made = weather.make("STORM", strength=1.0, frame=101, fit=False)
        self.assertEqual((made["frame"], made["materials"], made["animated"]), (101, 2, []))
        scene, control = bpy.context.scene, weather.control_of()
        rain = []
        for frame in (1, 26, 51, 76, 101, 150):
            scene.frame_set(frame)
            rain.append(control["rain"])
        self.assertEqual((rain[0], rain[4], rain[5]), (0.0, 1.0, 1.0))
        self.assertEqual(rain, sorted(rain))
        self.assertTrue(0.2 < rain[2] < 0.8, rain)
        self.assertEqual(len(falling(1)), 0)
        self.assertGreater(len(falling(101)), len(falling(51)))
        self.assertEqual(weather.change({"rain": 0.2})["animated"], ["rain"])  # its keyframes take over again
        self.assertIn("rain", weather.current()["keyframes"])


class FallingTest(Clean):
    def test_roofs_keep_it_off(self) -> None:
        self.yard()
        for kind in ("RAIN", "SNOW"):
            _ = weather.make(kind, strength=1.0, wind=0.0)
            for frame in (1, 33):
                points = falling(frame)
                self.assertGreater(len(points), 5000)
                under = (abs(points[:, :2]) < 2.6).all(axis=1) & (points[:, 2] < 2.9)
                self.assertEqual(int(under.sum()), 0, (kind, frame))
                beside = (points[:, 1] < -4.0) & (points[:, 2] < 2.9)
                self.assertGreater(int(beside.sum()), 500, (kind, frame))
        # Nor does it go through the ground, but for the little that lies on it.
        self.assertGreater(float(points[(abs(points[:, :2]) < 19.0).all(axis=1), 2].min()), -0.1)

    def test_rooms_stay_dry(self) -> None:
        _ = interior.room("LIVING_ROOM", seed=2)
        _ = weather.make("RAIN", strength=1.0)
        points = falling(30)
        inside = (abs(points[:, 0]) < 2.4) & (abs(points[:, 1]) < 2.1) & (points[:, 2] < 2.6)
        self.assertLess(int(inside.sum()), 8)  # not one drop in a room; the tip of one at a wall, perhaps
        fog = bpy.data.objects["Weather Fog"].data
        self.assertEqual(len(fog.polygons), 12)  # the box, and a hollow in it

    def test_wind_carries_it(self) -> None:
        self.yard()
        for from_, way in ((90.0, (-1.0, 0.0)), (180.0, (0.0, 1.0))):
            _ = weather.make("RAIN", strength=1.0, wind=12.0, wind_from=from_)
            bpy.context.scene.frame_set(1)
            graph = bpy.context.evaluated_depsgraph_get()
            mesh = bpy.data.objects["Weather Falling"].evaluated_get(graph).data
            leans = Vector()
            for face in list(mesh.polygons)[::7]:
                corners: list[Any] = sorted((mesh.vertices[i].co for i in face.vertices), key=operator.itemgetter(2))
                low, high = corners[0], corners[-1]
                if (low - high).length > 0.1:  # a drop, not part of a splash
                    leans += low - high
            leans.normalize()
            self.assertGreater(leans.x * way[0] + leans.y * way[1], 0.5, from_)
            self.assertLess(leans.z, -0.3)

    def test_moves_by_itself(self) -> None:
        self.yard()
        _ = weather.make("SNOW", strength=0.5)
        first, again, later = falling(10), falling(10), falling(11)
        np.testing.assert_allclose(first, again, atol=1e-6)
        self.assertFalse(len(first) == len(later) and np.allclose(first, later, atol=1e-3))


class GroundTest(Clean):
    def picture(self) -> npt.NDArray[np.float32]:
        """The yard from above, small."""
        scene = bpy.context.scene
        bpy.data.objects["Weather Falling"].hide_render = True
        scene.camera.location, scene.camera.rotation_euler = (0.0, 0.0, 40.0), (0.0, 0.0, 0.0)
        scene.camera.data.type, scene.camera.data.ortho_scale = 'ORTHO', 16.0
        scene.render.engine, scene.cycles.device, scene.cycles.samples = 'CYCLES', 'CPU', 8
        scene.render.resolution_x = scene.render.resolution_y = 64
        scene.view_settings.view_transform, scene.view_settings.exposure = 'Standard', -3.0
        with tempfile.TemporaryDirectory() as folder:
            scene.render.filepath = str(Path(folder) / "yard.png")
            _ = bpy.ops.render.render(write_still=True)
            return image.read(Path(folder) / "yard.png", origin="BOTTOM")[..., :3]

    def test_snow_lies_in_the_open(self) -> None:
        grey = material("Paving", (0.05, 0.05, 0.05))
        _ = box("Yard", (-20.0, -20.0, -0.2), (20.0, 20.0, 0.0), grey)
        roof = box("Roof", (-3.0, -3.0, 3.0), (3.0, 3.0, 3.3), grey)
        _ = weather.make("SNOW", strength=1.0, wind=0.0, settings={"fog": 0.0})
        roof.hide_render = True  # to look under it
        bright = self.picture().mean(axis=2)
        middle = bright[26:38, 26:38].mean()
        corner = np.concatenate([bright[:8, :8].ravel(), bright[-8:, -8:].ravel()]).mean()
        self.assertGreater(corner, 2.5 * middle)

    def test_what_gets_wet(self) -> None:
        looks = {name: material(name) for name in ("Paving", "Lawn_Grass", "OakLeaves", "Lake Water", "Waterfall Mist")}
        for i, look in enumerate(looks.values()):
            _ = box(look.name, (3.0 * i, 0.0, 0.0), (3.0 * i + 2.0, 2.0, 1.0), look)
        made = weather.make("RAIN")
        self.assertEqual(made["materials"], 4)  # not the mist
        worn = {name: next((node for node in look.node_tree.nodes if node.name.startswith("Agent Weather")), None)
                for name, look in looks.items()}
        self.assertIsNone(worn["Waterfall Mist"])
        self.assertIn("Ripples", worn["Lake Water"].name)
        firm = {name: (worn[name].inputs["Firm"].default_value, worn[name].inputs["Leafy"].default_value)
                for name in ("Paving", "Lawn_Grass", "OakLeaves")}
        self.assertEqual(firm, {"Paving": (1.0, 0.0), "Lawn_Grass": (0.0, 0.0), "OakLeaves": (0.0, 1.0)})

    def test_what_is_drawn_stays_as_drawn(self) -> None:
        drawn = box("Hero", (0.0, 0.0, 0.0), (1.0, 1.0, 1.0), material("Coat"))
        _ = toon.setup(drawn)
        # A look of one's own in a group gets wet like any other.
        kept = material("Grouped")
        tree = kept.node_tree
        group = bpy.data.node_groups.new("Look", 'ShaderNodeTree')
        group.interface.new_socket("Shader", in_out='OUTPUT', socket_type='NodeSocketShader')
        _ = group.links.new(group.nodes.new("ShaderNodeBsdfDiffuse").outputs[0], group.nodes.new("NodeGroupOutput").inputs[0])
        tree.nodes.clear()
        inside = tree.nodes.new("ShaderNodeGroup")
        inside.node_tree = group
        _ = tree.links.new(inside.outputs[0], tree.nodes.new("ShaderNodeOutputMaterial").inputs[0])
        _ = box("Block", (3.0, 0.0, 0.0), (4.0, 1.0, 1.0), kept)
        self.assertEqual(weather.make("SNOW")["materials"], 1)
        self.assertIn("Agent Weather", tree.nodes)
        for look in drawn.data.materials:
            self.assertNotIn("Agent Weather", look.node_tree.nodes)

    def test_what_has_no_material(self) -> None:
        bare = box("Bare", (-5.0, -5.0, -0.2), (5.0, 5.0, 0.0))
        self.assertEqual(weather.make("RAIN")["materials"], 1)
        self.assertEqual(len(bare.data.materials), 1)
        _ = weather.clear()
        self.assertEqual(len(bare.data.materials), 0)

    def test_linked_materials_are_named(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = str(Path(folder) / "kit.blend")
            bpy.data.libraries.write(path, {material("Kit Stone")})
            bpy.data.materials.remove(bpy.data.materials["Kit Stone"])
            library: Any = bpy.data.libraries.load(path, link=True)
            with library as (_, wanted):
                wanted.materials = ["Kit Stone"]
            _ = box("Block", (0.0, 0.0, 0.0), (1.0, 1.0, 1.0), bpy.data.materials["Kit Stone"])
            made = weather.make("RAIN")
            self.assertEqual((made["materials"], made["left"]), (0, ["Kit Stone"]))

    def test_new_things(self) -> None:
        self.yard()
        _ = weather.make("RAIN", settings={"rain": 0.31})
        _ = box("Shed", (6.0, 0.0, 2.0), (9.0, 3.0, 2.2), material("Tin"))
        found = weather.refresh()
        self.assertEqual(found["materials"], 3)
        self.assertAlmostEqual(weather.current()["settings"]["rain"], 0.31, places=5)
        self.assertEqual(len([obj for obj in bpy.data.objects if obj.name.startswith("Weather Falling")]), 1)


class SkyTest(Clean):
    def suns(self) -> list[float]:
        graph = bpy.context.evaluated_depsgraph_get()
        return [obj.data.evaluated_get(graph).exposure for obj in bpy.context.scene.objects
                if obj.type == 'LIGHT' and obj.data.type == 'SUN' and obj.name != "Weather Flash"]

    def test_brings_a_sky_where_there_is_none(self) -> None:
        self.yard()
        before = state()
        _ = weather.make("OVERCAST")
        self.assertNotEqual(bpy.context.scene.world.name, "Mine")
        self.assertTrue(self.suns())
        _ = weather.clear()
        self.assertEqual(state(), before)

    def test_hour_and_mood_take_the_clouds_along(self) -> None:
        self.yard()
        _ = sky.daylight(12.0, clouds=0.2)
        _ = weather.make("STORM", strength=1.0)
        self.assertLess(max(self.suns()), -3.0)

        def fog() -> float:
            look = next(m for m in bpy.data.materials if m.node_tree and "Weather Sky Light" in m.node_tree.nodes)
            held = look.evaluated_get(bpy.context.evaluated_depsgraph_get()).node_tree.nodes["Weather Sky Light"]
            return float(held.outputs[0].default_value[1])

        noon = fog()
        _ = sky.daylight(23.0)
        self.assertLess(fog(), 0.4 * noon)
        _ = lighting.light("GOLDEN_HOUR")
        self.assertTrue(any(node.name.startswith("Agent Weather") for node in bpy.context.scene.world.node_tree.nodes))
        self.assertLess(max(self.suns()), -3.0)
        _ = lighting.clear()
        self.assertTrue(any(node.name.startswith("Agent Weather") for node in bpy.context.scene.world.node_tree.nodes))

    def test_lightning(self) -> None:
        self.yard()
        _ = weather.make("STORM", strength=1.0)
        scene, control = bpy.context.scene, weather.control_of()
        flash = []
        for frame in range(1, 241):
            scene.frame_set(frame)
            flash.append(float(control["flash"]))
            if frame % 7 == 0:  # its lamp is there for as long as the stroke only
                lamp = bpy.data.objects["Weather Flash"]
                self.assertEqual((lamp.hide_render, lamp.hide_viewport), (flash[-1] < 0.002,) * 2)
        self.assertGreater(max(flash), 0.5)
        self.assertLess(sum(value > 0.05 for value in flash), 120)  # and dark most of the time
        _ = weather.change({"lightning": 0.0})
        for frame in range(1, 241, 7):
            scene.frame_set(frame)
            self.assertEqual(control["flash"], 0.0)


class ClearTest(Clean):
    def test_all_as_it_was(self) -> None:
        self.yard()
        _ = box("Bare", (6.0, 6.0, 0.0), (7.0, 7.0, 1.0))
        cut = material("Cut Out")
        nodes, links = cut.node_tree.nodes, cut.node_tree.links
        mixed, clear = nodes.new("ShaderNodeMixShader"), nodes.new("ShaderNodeBsdfTransparent")
        shader = next(node for node in nodes if node.type == 'BSDF_PRINCIPLED')
        out = next(node for node in nodes if node.type == 'OUTPUT_MATERIAL')
        _ = links.new(clear.outputs[0], mixed.inputs[1]), links.new(shader.outputs[0], mixed.inputs[2])
        _ = links.new(mixed.outputs[0], out.inputs[0])
        _ = box("Card", (8.0, 6.0, 0.0), (9.0, 6.1, 1.0), cut)
        _ = sky.daylight(15.0)
        before = state()
        for kind in ("RAIN", "BLIZZARD"):
            _ = weather.make(kind)
        self.assertNotEqual(state(), before)
        self.assertEqual(weather.clear(), {"cleared": True})
        self.assertEqual(state(), before)
        self.assertEqual(weather.clear(), {"cleared": False})

    def test_after_its_empty_was_deleted(self) -> None:
        self.yard()
        before = state()
        _ = weather.make("SNOW")
        bpy.data.objects.remove(bpy.data.objects["Weather"])
        self.assertIsNone(weather.current())
        _ = weather.make("RAIN")
        self.assertEqual(weather.current()["kind"], "RAIN")
        _ = weather.clear()
        self.assertEqual(state(), before)

    def test_saved_and_opened(self) -> None:
        self.yard()
        before = state()
        _ = weather.make("SNOW", strength=0.7)
        points = falling(20)
        with tempfile.TemporaryDirectory() as folder:
            path = str(Path(folder) / "snow.blend")
            _ = bpy.ops.wm.save_as_mainfile(filepath=path)
            _ = bpy.ops.wm.open_mainfile(filepath=path)
            self.assertEqual(weather.current()["kind"], "SNOW")
            np.testing.assert_allclose(falling(20), points, atol=1e-4)
            _ = weather.clear()
            after = state()
        self.assertEqual({key: after[key] for key in ("materials", "nodes", "links", "slots", "world")},
                         {key: before[key] for key in ("materials", "nodes", "links", "slots", "world")})


class ToolTest(Clean):
    def test_asked_by_an_agent(self) -> None:
        self.yard()
        told = _mcp.weather()
        self.assertEqual((sorted(told["kinds"]), sorted(told["settings"]), told["current"]), (sorted(KINDS), sorted(SETTINGS), None))
        made = _mcp.weather("RAIN", {"strength": 0.4, "settings": {"fog": 0.0}}, picture=False)
        self.assertEqual((made["strength"], made["settings"]["fog"]), (0.4, 0.0))
        self.assertNotIn("png_base64", made)
        changed = _mcp.weather(options={"wind": 9.0, "frame": 12}, picture=False)
        self.assertEqual((changed["settings"]["wind"], changed["frame"]), (9.0, 12))
        with self.assertRaisesRegex(ValueError, "give a kind for strength"):
            _ = _mcp.weather(options={"strength": 1.0})
        with self.assertRaisesRegex(ValueError, "give a kind for frame"):
            _ = _mcp.weather(options={"frame": 1})
        bpy.context.scene.frame_set(5)
        seen = _mcp.weather("SNOW", {"frame": 40}, size=48)
        self.assertGreater(len(seen["png_base64"]), 100)
        self.assertEqual(bpy.context.scene.frame_current, 5)
        _ = json.dumps(seen)
        self.assertEqual(_mcp.weather("NONE"), {"cleared": True})
        bpy.context.scene.camera = None
        self.assertIn("no camera", _mcp.weather("FOG", size=48)["note"])


class PanelTest(Clean):
    @override
    def setUp(self) -> None:
        super().setUp()
        _ = addon_utils.enable("agent_bridge")
        self.addCleanup(addon_utils.disable, "agent_bridge")

    def test_buttons_and_sliders(self) -> None:
        self.yard()
        scene, ops = bpy.context.scene, bpy.ops.agent_bridge
        before = state()
        scene.agent_weather_panel.strength = 0.9  # nothing to set yet
        self.assertNotIn(weather.RECORD, scene)
        self.assertEqual(ops.weather_key(), {'CANCELLED'})
        self.assertEqual(ops.weather(kind="RAIN"), {'FINISHED'})
        control = weather.control_of()
        slow = control["rain"]
        scene.agent_weather_panel.strength = 1.0
        self.assertGreater(control["rain"], slow)
        self.assertEqual(scene.agent_weather_panel.strength, 1.0)
        self.assertEqual(ops.weather(kind="SNOW"), {'FINISHED'})
        self.assertEqual(weather.current()["strength"], 1.0)  # stays as it was set
        self.assertEqual(ops.weather_fit(), {'FINISHED'})
        # Once there is a keyframe, a click at another frame makes the next one.
        scene.frame_set(1)
        self.assertEqual(ops.weather_key(), {'FINISHED'})
        scene.frame_set(50)
        self.assertEqual(ops.weather(kind="CLEAR"), {'FINISHED'})
        scene.frame_set(1)
        self.assertEqual(control["snowfall"], 1.0)
        scene.frame_set(50)
        self.assertEqual(control["snowfall"], 0.0)
        self.assertEqual(ops.weather_clear(), {'FINISHED'})
        self.assertEqual(ops.weather_clear(), {'CANCELLED'})
        self.assertEqual({**state(), "actions": []}, {**before, "actions": []})


if __name__ == "__main__":
    unittest.main()
