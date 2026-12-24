# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# pyright: reportPrivateUsage=false, reportAttributeAccessIssue=false, reportOptionalMemberAccess=false
# pyright: reportOptionalSubscript=false, reportArgumentType=false, reportCallIssue=false

"""
``agent.lighting``: every mood indoors and out, fitted to the subject and the camera; all as it was once it is
cleared; and the Light & Camera panel.
"""

import json
import math
import unittest
from typing import Any, cast, override

import addon_utils
import bpy
import numpy as np
from agent import _mcp, interior, lighting, shots
from agent._moods import MOODS
from agent._stage import stage
from agent.landscape import sky
from mathutils import Vector


def light(name: str, *, energy: float = 100.0) -> bpy.types.Object:
    data = bpy.data.lights.new(name, 'POINT')
    data.energy = energy
    obj = bpy.data.objects.new(name, data)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def state() -> dict[str, Any]:
    """Everything a mood may change."""
    scene, view = bpy.context.scene, bpy.context.scene.view_settings
    kinds = ("objects", "collections", "meshes", "materials", "lights", "worlds", "cameras", "images", "node_groups")
    return {**{kind: sorted(block.name for block in getattr(bpy.data, kind)) for kind in kinds},
            "world": scene.world and scene.world.name, "camera": scene.camera and scene.camera.name,
            "view": (view.view_transform, view.look, round(view.exposure, 5), view.use_white_balance,
                     round(view.white_balance_temperature, 2)),
            "energy": {data.name: round(data.energy, 4) for data in bpy.data.lights},
            "glow": {m.name: round(lighting._glow(m).default_value, 4) for m in bpy.data.materials
                     if lighting._glow(m)},
            "hidden": {obj.name: (obj.hide_render, obj.hide_viewport) for obj in bpy.data.objects},
            "keys": sorted(scene.keys())}


class Clean(unittest.TestCase):
    @override
    def setUp(self) -> None:
        _ = bpy.ops.wm.read_homefile(use_empty=True, use_factory_startup=True)
        scene = bpy.context.scene
        scene.render.resolution_x, scene.render.resolution_y = 300, 200
        scene.world = bpy.data.worlds.new("Mine")

    def thing(self) -> bpy.types.Object:
        _ = bpy.ops.mesh.primitive_plane_add(size=30.0)
        bpy.context.active_object.name = "Ground"
        _ = bpy.ops.mesh.primitive_monkey_add(size=1.0, location=(0.0, 0.0, 1.0))
        bpy.context.active_object.name = "Thing"
        return cast("bpy.types.Object", bpy.context.active_object)

    def camera(self, at: tuple[float, float, float]) -> bpy.types.Object:
        obj = bpy.data.objects.new("Camera", bpy.data.cameras.new("Camera"))
        bpy.context.scene.collection.objects.link(obj)
        obj.location = at
        obj.rotation_euler = (-obj.location).to_track_quat('-Z', 'Y').to_euler()
        bpy.context.scene.camera = obj
        bpy.context.view_layer.update()
        return obj


class MoodTest(Clean):
    def test_every_mood_and_back(self) -> None:
        _ = self.thing()
        _ = light("Own")
        _ = self.camera((0.0, -6.0, 1.0))
        icons = set(bpy.types.UILayout.bl_rna.functions["prop"].parameters["icon"].enum_items.keys())
        before = state()
        for name, mood in MOODS.items():
            with self.subTest(mood=name):
                self.assertIn(mood.icon, icons)
                made = lighting.light(name)
                self.assertEqual((made["place"], made["subject"]), ("OUTDOORS", "Thing"))
                self.assertIn("Own", made["put_out"])
                self.assertTrue(bpy.data.objects["Own"].hide_render)
                self.assertGreater(len(made["lights"]), 0)
                self.assertNotEqual(bpy.context.scene.world.name, "Mine")
                self.assertEqual(lighting.current()["mood"], name)
                self.assertLess(abs(made["exposure"]), 6.0)
                _ = json.dumps(made)
        self.assertTrue(lighting.clear()["cleared"])
        self.assertEqual(state(), before)
        self.assertFalse(lighting.clear()["cleared"])

    def test_every_mood_in_a_room_and_back(self) -> None:
        _ = interior.room("TAVERN", seed=2)
        _ = shots.suggest(count=1)
        _ = shots.take(1)
        before = state()
        for name in MOODS:
            with self.subTest(mood=name):
                made = lighting.light(name, measure=False)
                self.assertEqual(made["place"], "INDOORS")
                self.assertEqual(made["put_out"], [])  # its lamps are its own
        _ = lighting.clear()
        self.assertEqual(state(), before)

    def test_what_a_person_did_meanwhile_is_kept(self) -> None:
        _ = interior.room("BEDROOM", seed=1)
        lamp = next(obj.data for obj in bpy.data.objects if obj.type == 'LIGHT')
        _ = lighting.light("GOLDEN_HOUR", measure=False)
        lamp.energy = 77.0
        _ = lighting.clear()
        self.assertAlmostEqual(lamp.energy, 77.0, places=3)

    def test_the_settings(self) -> None:
        _ = self.thing()
        _ = self.camera((0.0, -6.0, 1.0))
        scene = bpy.context.scene

        def bearing() -> float:
            way = bpy.data.objects["Key"].location
            return math.degrees(math.atan2(way.y, way.x))
        made = lighting.light("PORTRAIT")
        first = bearing()
        self.assertAlmostEqual(first, -90.0 + 40.0, delta=1.0)  # from the camera's side
        self.assertAlmostEqual(lighting.light("PORTRAIT", brightness=1.5)["exposure"], made["exposure"] + 1.5, places=3)
        _ = lighting.light("PORTRAIT", direction=90.0)
        self.assertAlmostEqual(math.remainder(bearing() - first, 360.0), 90.0, delta=1.0)
        _ = lighting.light("PORTRAIT", warmth=0.8)
        self.assertTrue(scene.view_settings.use_white_balance)
        self.assertGreater(scene.view_settings.white_balance_temperature, 6500.0)
        self.assertNotIn("Haze", scene.objects)
        _ = lighting.light("PORTRAIT", haze=0.5)
        self.assertIn("Haze", scene.objects)
        _ = lighting.light("PORTRAIT", backdrop=True)
        self.assertIn("Backdrop", scene.objects)
        self.assertTrue(scene.objects["Ground"].hide_render)
        self.assertEqual(lighting.current()["backdrop"], True)

    def test_lamps_grow_with_the_subject_and_stay_in_its_room(self) -> None:
        thing = self.thing()
        _ = lighting.light("PORTRAIT")
        near = (bpy.data.objects["Key"].location - thing.location).length
        thing.scale = (10.0, 10.0, 10.0)
        bpy.context.view_layer.update()
        _ = lighting.light("PORTRAIT")
        self.assertAlmostEqual((bpy.data.objects["Key"].location - thing.location).length / near, 10.0, delta=0.6)
        _ = lighting.clear()
        _ = interior.room("LIVING_ROOM", at=(100.0, 0.0, 0.0), seed=1)
        room, = interior.rooms_in()
        corners = np.array(room["corners"])
        for one in lighting.light("NEON", measure=False, subject="Sofa")["lights"]:
            if bpy.data.objects[one].data.type == 'AREA':
                at = np.array(bpy.data.objects[one].location)
                self.assertTrue((at[:2] > corners.min(axis=0)[:2]).all() and (at[:2] < corners.max(axis=0)[:2]).all(),
                                one)

    def test_the_sun_comes_in_at_the_window(self) -> None:
        for seed in (1, 2, 5):
            _ = bpy.ops.wm.read_homefile(use_empty=True, use_factory_startup=True)
            _ = interior.room("LIVING_ROOM", seed=seed)
            _ = lighting.light("GOLDEN_HOUR", measure=False)
            sun = next(obj for obj in bpy.context.scene.objects if obj.type == 'LIGHT' and obj.data.type == 'SUN')
            bpy.context.view_layer.update()
            toward = np.array(sun.matrix_world.to_3x3() @ Vector((0.0, 0.0, 1.0)))
            corners = np.array(interior.rooms_in()[0]["corners"])
            low, high = corners.min(axis=0), corners.max(axis=0)
            u, v, w = np.meshgrid(np.linspace(0.1, 0.9, 12), np.linspace(0.1, 0.9, 12), (0.1, 0.6, 1.2, 1.8))
            points = np.column_stack((low[0] + u.ravel() * (high[0] - low[0]), low[1] + v.ravel() * (high[1] - low[1]),
                                      w.ravel()))
            owner, _, _ = stage(bpy.context.scene, glass=False).cast(points, np.tile(toward, (len(points), 1)))
            self.assertGreater((owner < 0).mean(), 0.01, f"seed {seed}")

    def test_a_room_is_exposed_for_what_is_in_it(self) -> None:
        _ = interior.room("BEDROOM", seed=1)
        cameras = len(bpy.data.cameras)
        day, night = (lighting.light(name)["exposure"] for name in ("BRIGHT_DAY", "MOONLIGHT"))
        # By night there is much less light, once it is counted how bright each picture is to be.
        self.assertGreater(night - math.log2(MOODS["MOONLIGHT"].indoors.bright),
                           day - math.log2(MOODS["BRIGHT_DAY"].indoors.bright) + 1.5)
        self.assertEqual(len(bpy.data.cameras), cameras)
        self.assertIsNone(bpy.context.scene.camera)
        self.assertNotIn("agent_shots", bpy.context.scene)

    def test_the_last_asked_has_the_say(self) -> None:
        _ = self.thing()
        _ = lighting.light("HORROR")
        _ = sky.daylight(hour=9.0)
        self.assertIsNone(lighting.current())
        self.assertNotIn("From Below", bpy.data.objects)
        self.assertEqual([obj.hide_render for obj in bpy.data.objects if obj.type == 'LIGHT'].count(True), 0)
        _ = lighting.light("GOLDEN_HOUR")
        _ = lighting.clear()
        self.assertEqual([obj.hide_render for obj in bpy.data.objects if obj.type == 'LIGHT'].count(True), 0)

    def test_what_is_refused_changes_nothing(self) -> None:
        with self.assertRaisesRegex(ValueError, "nothing"):
            _ = lighting.light("HORROR")
        _ = self.thing()
        before = state()
        for given, error in (({"mood": "SPOOKY"}, ValueError), ({"mood": 3}, ValueError), ({"haze": 2.0}, ValueError),
                             ({"warmth": "warm"}, TypeError), ({"direction": math.nan}, ValueError),
                             ({"backdrop": 1}, TypeError), ({"subject": "Nobody"}, ValueError)):
            with self.subTest(given=given), self.assertRaises(error):
                _ = lighting.light(**{"mood": "HORROR", **given})
        self.assertEqual(state(), before)
        with self.assertRaisesRegex(ValueError, "HORROR"):
            _ = lighting.light("HOROR")

    def test_through_mcp(self) -> None:
        _ = self.thing()
        self.assertEqual(set(_mcp.light()["moods"]), set(MOODS))
        self.assertIsNone(_mcp.light()["current"])
        self.assertIn("agent_shots", _mcp.light("NEON")["note"])
        _ = self.camera((0.0, -6.0, 1.0))
        bpy.context.scene.render.engine = 'CYCLES'
        self.assertTrue(_mcp.light("NEON", {"direction": 20.0}, size=64)["png_base64"])
        self.assertEqual(_mcp.light()["current"]["direction"], 20.0)
        self.assertEqual(_mcp.light("NONE"), {"cleared": True})
        with self.assertRaisesRegex(ValueError, "mood"):
            _ = _mcp.light(options={"haze": 0.2})


class PanelTest(Clean):
    @override
    def setUp(self) -> None:
        super().setUp()
        _ = addon_utils.enable("agent_bridge")
        self.addCleanup(addon_utils.disable, "agent_bridge")

    def test_buttons_and_sliders(self) -> None:
        scene, ops = bpy.context.scene, bpy.ops.agent_bridge
        _ = self.thing()
        _ = self.camera((0.0, -6.0, 1.0))
        self.assertEqual(scene.agent_light.haze, 0.0)
        self.assertEqual(ops.light(mood="HORROR"), {'FINISHED'})
        self.assertAlmostEqual(scene.agent_light.haze, MOODS["HORROR"].outside.haze, places=4)  # the mood's own
        before = bpy.data.objects["From Below"].location.copy()
        scene.agent_light.direction = 45.0
        self.assertGreater((bpy.data.objects["From Below"].location - before).length, 0.1)
        scene.agent_light.haze = 0.0
        self.assertNotIn("Haze", bpy.data.objects)
        self.assertEqual(lighting.current()["direction"], 45.0)
        self.assertEqual(ops.light(mood="HORROR"), {'FINISHED'})
        self.assertEqual(lighting.current()["direction"], 45.0)  # fitted again as it was set
        self.assertEqual(ops.light(mood="NEON"), {'FINISHED'})
        self.assertEqual(lighting.current()["direction"], 0.0)
        self.assertEqual(ops.light_clear(), {'FINISHED'})
        self.assertEqual(ops.light_clear(), {'CANCELLED'})
        self.assertEqual(scene.world.name, "Mine")

    def test_shots(self) -> None:
        scene, manager, ops = bpy.context.scene, bpy.context.window_manager, bpy.ops.agent_bridge
        thing = self.thing()
        manager.agent_shots_count = 3
        self.assertEqual(ops.shots(), {'FINISHED'})
        self.assertEqual(len(shots.suggested()), 3)
        self.assertEqual(ops.shot_take(number=2), {'FINISHED'})
        self.assertEqual(scene.camera.name, shots.suggested()[1]["name"])
        manager.agent_stage_for = "SELECTED"
        thing.select_set(False)
        with self.assertRaisesRegex(RuntimeError, "Select what"):
            _ = ops.shots()
        thing.select_set(True)
        self.assertEqual(ops.shots(), {'FINISHED'})


if __name__ == "__main__":
    unittest.main()
