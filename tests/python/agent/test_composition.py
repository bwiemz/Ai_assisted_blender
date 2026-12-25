# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# pyright: reportPrivateUsage=false, reportAttributeAccessIssue=false, reportOptionalMemberAccess=false
# pyright: reportOptionalSubscript=false, reportArgumentType=false

"""
``agent.composition``: a view with nothing wrong has no faults, each thing done wrong on purpose is found and named, a
camera is turned to where less is wrong, and what one sees along a path.
"""

import base64
import json
import math
import tempfile
import unittest
from collections.abc import Collection
from pathlib import Path
from typing import Any, cast, override

import addon_utils
import bpy
import numpy as np
from agent import _composing, _mcp, composition, image, interior, lighting
from mathutils import Euler, Vector

#: Small and quick: what is measured is smaller still.
SMALL: dict[str, Any] = {"size": 192, "samples": 4}


def surface(name: str, colour: tuple[float, float, float], *, spots: float = 0.0) -> bpy.types.Material:
    """A plain colour, or one with lighter and darker spots so many metres large."""
    look = bpy.data.materials.new(name)
    tree = look.node_tree
    shader = tree.nodes["Principled BSDF"]
    shader.inputs["Base Color"].default_value = (*colour, 1.0)
    shader.inputs["Roughness"].default_value = 0.9
    if spots:
        place, noise, ramp = (tree.nodes.new(kind) for kind in ("ShaderNodeNewGeometry", "ShaderNodeTexNoise",
                                                                "ShaderNodeMix"))
        noise.inputs["Scale"].default_value = 1.0 / spots
        ramp.data_type = 'RGBA'
        _ = tree.links.new(place.outputs["Position"], noise.inputs["Vector"])
        _ = tree.links.new(noise.outputs["Fac"], ramp.inputs["Factor"])
        for slot, much in ((6, 0.3), (7, 1.7)):
            ramp.inputs[slot].default_value = (*(much * value for value in colour), 1.0)
        _ = tree.links.new(ramp.outputs[2], shader.inputs["Base Color"])
    return look


def box(name: str, at: tuple[float, float, float], size: tuple[float, float, float],
        look: bpy.types.Material | None = None,
        turn: float = 0.0) -> bpy.types.Object:
    _ = bpy.ops.mesh.primitive_cube_add(size=1.0, location=at, rotation=(0.0, 0.0, turn))
    obj = cast("bpy.types.Object", bpy.context.active_object)
    obj.name, obj.scale = name, size
    if look is not None:
        obj.data.materials.append(look)
    bpy.context.view_layer.update()
    return obj


def look_from(at: tuple[float, float, float], to: tuple[float, float, float], *, roll: float = 0.0,
              lens: float = 35.0) -> bpy.types.Object:
    """The scene's camera, put there."""
    scene = bpy.context.scene
    camera = scene.camera
    if camera is None:
        camera = bpy.data.objects.new("Camera", bpy.data.cameras.new("Camera"))
        scene.collection.objects.link(camera)
        scene.camera = camera
        camera.data.clip_end = 1e4
    way = (Vector(to) - Vector(at)).to_track_quat('-Z', 'Y')
    camera.location = at
    camera.rotation_euler = (way @ Euler((0.0, 0.0, -math.radians(roll))).to_quaternion()).to_euler()
    camera.data.lens = lens
    bpy.context.view_layer.update()
    return camera


def kinds(found: dict[str, Any]) -> set[str]:
    return {fault["kind"] for fault in found["faults"]}


class Land(unittest.TestCase):
    """A wide land with rocks in two rows, a hill behind them and a red statue, seen from a man's height."""

    @override
    def setUp(self) -> None:
        _ = bpy.ops.wm.read_homefile(use_empty=True, use_factory_startup=True)
        scene = bpy.context.scene
        scene.render.resolution_x, scene.render.resolution_y = 480, 270
        world = bpy.data.worlds.new("World")
        world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.35, 0.5, 0.8, 1.0)
        scene.world = world
        sun = bpy.data.objects.new("Sun", bpy.data.lights.new("Sun", 'SUN'))
        sun.data.energy, sun.rotation_euler = 3.0, (0.9, 0.0, 0.9)
        scene.collection.objects.link(sun)
        _ = box("Ground", (0.0, 0.0, -0.5), (8000.0, 8000.0, 1.0), surface("Grass", (0.10, 0.16, 0.05), spots=0.8))
        rock = surface("Rock", (0.22, 0.20, 0.18), spots=0.5)
        for index, (x, y, size) in enumerate(((-9.0, 14.0, 2.2), (7.0, 20.0, 3.0), (-3.0, 34.0, 4.0), (18.0, 40.0, 6.0),
                                              (-22.0, 45.0, 7.0))):
            _ = box(f"Rock {index}", (x, y, 0.3 * size), (size, 0.8 * size, 0.7 * size), rock, turn=0.5 * index)
        _ = box("Statue", (2.6, 12.0, 1.6), (0.9, 0.9, 3.2), surface("Red", (0.55, 0.05, 0.03)), turn=0.4)
        _ = look_from((0.0, 0.0, 1.7), (0.0, 20.0, 2.2))

    def judged(self, wanted: Collection[str] = (), *, unwanted: Collection[str] = (), **settings: Any) -> dict[str, Any]:
        found = composition.evaluate(**{**SMALL, **settings})
        self.assertLessEqual(set(wanted), kinds(found), found["faults"])
        self.assertFalse(set(unwanted) & kinds(found), found["faults"])
        return found


class EvaluateTest(Land):
    def test_a_view_with_nothing_wrong(self) -> None:
        found = self.judged(subject="Statue")
        self.assertEqual((found["score"], found["faults"]), (100, []))
        self.assertEqual((found["camera"], found["subject"], found["draws"]["object"]), ("Camera", "Statue", "Statue"))
        self.assertAlmostEqual(found["numbers"]["roll"], 0.0, places=2)
        self.assertEqual(found["numbers"]["subject_hidden"], 0.0)
        self.assertGreater(found["numbers"]["subject"], 0.01)

    def test_how_the_camera_is_held(self) -> None:
        for roll, side in ((7.0, "left"), (-7.0, "right")):
            camera = look_from((0.0, 0.0, 1.7), (0.0, 20.0, 2.2), roll=roll)
            found = self.judged({"TILTED"})
            self.assertIn(side, found["faults"][0]["says"])
            self.assertAlmostEqual(abs(found["numbers"]["roll"]), 7.0, places=1)
            # A camera whose right side is down shows a horizon that drops to the left.
            right = camera.matrix_world.to_3x3() @ Vector((1.0, 0.0, 0.0))
            self.assertEqual(right.z < 0.0, side == "left")
        _ = look_from((0.0, 0.0, 1.7), (0.0, 20.0, 40.0))
        bare = self.judged({"BARE"})
        self.assertLess(bare["score"], 70)
        # One that looks straight down is not held askew.
        _ = look_from((0.0, 0.0, 30.0), (0.0, 0.1, 0.0))
        _ = self.judged(unwanted={"TILTED"})

    def test_what_stands_in_the_way(self) -> None:
        plain = self.judged()["score"]
        board = box("Board", (-0.5, 1.2, 1.7), (0.9, 0.05, 2.0))
        found = self.judged({"BLOCKED"})
        self.assertLess(found["score"], plain - 10)
        self.assertLess(next(fault for fault in found["faults"] if fault["kind"] == "BLOCKED")["at"][0], 0.3)
        # It may be what the picture is of.
        _ = self.judged(unwanted={"BLOCKED"}, subject=board)

    def test_the_light(self) -> None:
        view = bpy.context.scene.view_settings
        view.exposure = 4.0
        self.assertLess(self.judged({"BURNT"}, unwanted={"DARK"})["score"], 85)
        view.exposure = -4.5
        self.assertLess(self.judged({"DARK"}, unwanted={"BURNT"})["score"], 85)

    def test_the_end_of_the_world(self) -> None:
        bpy.data.objects["Ground"].scale = (120.0, 120.0, 1.0)
        _ = look_from((0.0, 0.0, 12.0), (0.0, 40.0, 0.0))
        found = self.judged({"WORLDS_EDGE"})
        self.assertLess(found["score"], 85)
        bpy.data.objects["Ground"].scale = (8000.0, 8000.0, 1.0)
        _ = self.judged(unwanted={"WORLDS_EDGE"})

    def test_the_subject(self) -> None:
        wall = box("Wall", (1.6, 7.5, 1.5), (3.0, 0.3, 6.0))
        found = self.judged({"HIDDEN"}, subject="Statue")
        self.assertIn("does not show", found["faults"][0]["says"])
        wall.location = (1.55, 7.5, 0.4)
        wall.scale = (1.4, 0.3, 3.4)
        found = self.judged({"HIDDEN"}, subject="Statue")
        self.assertGreater(found["numbers"]["subject_hidden"], 0.4)
        self.assertLess(found["numbers"]["subject_hidden"], 1.0)
        bpy.data.objects.remove(wall)
        statue = bpy.data.objects["Statue"]
        for at, kind in (((6.0, 70.0, 1.6), "SMALL"), ((6.2, 12.0, 1.6), "CUT"), ((5.35, 12.0, 1.6), "AT_EDGE")):
            statue.location = at
            _ = self.judged({kind}, subject="Statue")

    def test_a_subject_that_does_not_stand_out(self) -> None:
        grey = surface("Grey", (0.20, 0.2, 0.2))
        _ = box("Backdrop", (0.0, 30.0, 10.0), (90.0, 1.0, 26.0), grey)
        statue = bpy.data.objects["Statue"]
        statue.rotation_euler.z, statue.location.x = 0.0, 0.0
        found = self.judged(unwanted={"FAINT"}, subject="Statue")
        apart = found["numbers"]["subject_outline"]
        statue.data.materials[0] = grey
        found = self.judged({"FAINT"}, subject="Statue")
        self.assertLess(found["numbers"]["subject_outline"], apart - 0.3)

    def test_one_thing_by_itself(self) -> None:
        for obj in list(bpy.data.objects):
            if obj.type == 'MESH' and obj.name != "Statue":
                bpy.data.objects.remove(obj)
        _ = look_from((0.0, 0.0, 3.0), (2.6, 12.0, 1.6), lens=60.0)
        _ = self.judged({"WORLDS_EDGE"})
        found = self.judged(subject="Statue")
        self.assertEqual(found["faults"], [])
        # A mood's backdrop is no other thing.
        _ = lighting.light("PRODUCT", subject="Statue")
        self.assertIn("Backdrop", bpy.data.objects)
        _ = self.judged(unwanted={"WORLDS_EDGE", "BARE", "BANDS", "MELTING", "EMPTY_FRONT"}, subject="Statue")

    def test_the_sheet_and_the_scene_as_it_was(self) -> None:
        before = {name: len(getattr(bpy.data, name)) for name in ("objects", "cameras", "meshes", "images", "materials")}
        render = bpy.context.scene.render
        was = (render.engine, render.filepath, render.resolution_x, bpy.context.scene.camera.matrix_world.copy())
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "more" / "sheet.png"
            found = self.judged(subject=["Statue", "Rock 1"], sheet=path)
            self.assertEqual(found["sheet"], str(path))
            picture = image.read(path, origin="TOP")
        self.assertGreater(picture.shape[1], 2 * SMALL["size"])
        self.assertGreater(picture.shape[0], 2 * 108)
        self.assertEqual({name: len(getattr(bpy.data, name)) for name in before}, before)
        self.assertEqual((render.engine, render.filepath, render.resolution_x, bpy.context.scene.camera.matrix_world),
                         was)
        self.assertIn(composition.RECORD, bpy.context.scene)

    def test_a_room(self) -> None:
        _ = interior.room("BEDROOM", at=(500.0, 0.0, 0.0), seed=1)
        corners = np.array(interior.rooms_in()[0]["corners"])
        middle, (x, y, z) = corners.mean(axis=0), corners.min(axis=0)
        _ = look_from((x + 0.4, y + 0.4, z + 1.5), (float(middle[0]), float(middle[1]), z + 1.0), lens=20.0)
        _ = self.judged(unwanted={"WORLDS_EDGE", "BARE", "BANDS", "BLOCKED"})

    def test_what_cannot_be_judged(self) -> None:
        with self.assertRaisesRegex(ValueError, "no object"):
            _ = composition.evaluate(subject="Nothing", **SMALL)
        with self.assertRaisesRegex(ValueError, "camera"):
            _ = composition.evaluate("Statue", **SMALL)
        with self.assertRaises(ValueError):
            _ = composition.evaluate(size=20)
        camera = bpy.context.scene.camera
        camera.data.type = 'ORTHO'
        with self.assertRaisesRegex(ValueError, "perspective"):
            _ = composition.evaluate(**SMALL)
        bpy.data.objects.remove(camera)
        with self.assertRaisesRegex(ValueError, "no camera"):
            _ = composition.evaluate(**SMALL)


class NumbersTest(unittest.TestCase):
    """What the measures say of pictures made of numbers."""

    @staticmethod
    def flat(level: float) -> _composing.Picture:
        height, width = 108, 192
        rows = np.linspace(0.5, -0.5, height)[:, None]
        rise = np.broadcast_to(rows, (height, width))
        rgb = np.full((height, width, 3), level)
        depth = np.where(rise > 0.0, np.inf, np.minimum(1.7 / np.maximum(-rise, 1e-4), 900.0))
        return _composing.Picture(rgb, depth, np.where(rise > 0.0, -1, 0).astype(np.int32), rise.copy(), 0.0)

    def test_what_draws_the_eye(self) -> None:
        picture = self.flat(0.4)
        picture.rgb[60:70, 120:132] = (0.8, 0.1, 0.1)
        found = _composing.measure(picture)
        self.assertAlmostEqual(found["draw"][0], 126 / 192, delta=0.05)
        self.assertAlmostEqual(found["draw"][1], 65 / 108, delta=0.08)
        self.assertGreater(found["balance"], 0.55)

    def test_the_worst_comes_first_and_the_score_never_falls_below_nothing(self) -> None:
        faults = _composing.judge(_composing.measure(self.flat(0.98)))
        self.assertIn("BURNT", {fault.kind for fault in faults})
        self.assertEqual([fault.points for fault in faults], sorted((fault.points for fault in faults), reverse=True))
        self.assertEqual(_composing.score([]), 100)
        self.assertEqual(_composing.score([_composing.Fault("BARE", "", None, 70.0)] * 2), 0)
        self.assertLessEqual({fault.kind for fault in faults}, set(composition.FAULTS))


class ReframeTest(Land):
    def test_a_camera_is_levelled_and_turned_to_the_subject(self) -> None:
        camera = look_from((0.0, 0.0, 1.7), (-5.2, 20.0, 2.0), roll=6.0)
        place = camera.matrix_world.translation.copy()
        before = self.judged({"TILTED"}, subject="Statue")
        data = {name: len(getattr(bpy.data, name)) for name in ("objects", "cameras")}
        was = camera.matrix_world.copy()
        only = composition.reframe(subject="Statue", apply=False, **SMALL)
        self.assertTrue(only["changed"])
        self.assertEqual(camera.matrix_world, was)
        found = composition.reframe(subject="Statue", **SMALL)
        self.assertEqual((found["after"], found["turned"], found["lens"]), (only["after"], only["turned"], only["lens"]))
        self.assertAlmostEqual(abs(found["levelled"]), 6.0, places=1)
        self.assertLess(found["turned"], 0.0)  # to the right, where the statue is
        self.assertEqual({name: len(getattr(bpy.data, name)) for name in data}, data)
        self.assertLess((camera.matrix_world.translation - place).length, 1e-4)
        after = self.judged(unwanted={"TILTED", "CUT", "HIDDEN"}, subject="Statue")
        self.assertGreater(after["score"], before["score"] + 15)
        # What was promised is what one gets.
        self.assertLess(abs(after["score"] - found["after"]), 12)

    def test_a_good_picture_is_left_alone(self) -> None:
        camera = bpy.context.scene.camera
        was, lens = camera.matrix_world.copy(), camera.data.lens
        found = composition.reframe(subject="Statue", **SMALL)
        self.assertEqual((found["changed"], found["turned"], found["tipped"], found["levelled"]), (False, 0.0, 0.0, 0.0))
        self.assertEqual((camera.matrix_world, camera.data.lens), (was, lens))

    def test_only_levelled(self) -> None:
        camera = look_from((0.0, 0.0, 1.7), (0.0, 20.0, 2.2), roll=-5.0)
        ahead = camera.matrix_world.to_3x3() @ Vector((0.0, 0.0, -1.0))
        found = composition.reframe(turn=0.0, **SMALL)
        self.assertTrue(found["changed"])
        self.assertLess((camera.matrix_world.to_3x3() @ Vector((0.0, 0.0, -1.0)) - ahead).length, 1e-4)
        self.assertAlmostEqual((camera.matrix_world.to_3x3() @ Vector((1.0, 0.0, 0.0))).z, 0.0, places=4)

    def test_a_very_wide_lens(self) -> None:
        _ = look_from((0.0, 0.0, 1.7), (0.0, 20.0, 2.2), roll=8.0, lens=8.0)
        before = self.judged({"TILTED"})
        found = composition.reframe(**SMALL)
        self.assertGreater(found["after"], found["before"])
        self.assertLess(abs(found["before"] - before["score"]), 12)

    def test_a_camera_that_something_else_moves(self) -> None:
        camera = bpy.context.scene.camera
        track = camera.constraints.new('TRACK_TO')
        with self.assertRaisesRegex(ValueError, "constraint"):
            _ = composition.reframe(**SMALL)
        camera.constraints.remove(track)
        _ = camera.keyframe_insert("rotation_euler", frame=1)
        with self.assertRaisesRegex(ValueError, "animated"):
            _ = composition.reframe(**SMALL)


class WalkTest(Land):
    LINE: tuple[tuple[float, float, float], ...] = ((0.0, -300.0, 0.0), (0.0, 0.0, 0.0), (0.0, 300.0, 0.0))

    def bare(self) -> None:
        for obj in list(bpy.data.objects):
            if obj.name.startswith(("Rock", "Statue")):
                bpy.data.objects.remove(obj)

    def test_nothing_to_see(self) -> None:
        self.bare()
        found = composition.walk(self.LINE)
        self.assertEqual((found["length"], found["landmarks"], found["reveals"]), (600.0, [], []))
        dull, = found["stretches"]
        self.assertEqual((dull["kind"], dull["start"], dull["end"]), ("DULL", 0.0, 600.0))
        self.assertAlmostEqual(dull["at"][2], 0.0, places=3)
        self.assertEqual(composition.walk(self.LINE, dull=700.0)["stretches"], [])
        # Something to walk past every now and then.
        for index in range(7):
            _ = box(f"Post {index}", (5.0, -300.0 + 100.0 * index, 1.5), (1.5, 1.5, 3.0))
        self.assertEqual(composition.walk(self.LINE)["stretches"], [])

    def test_between_walls(self) -> None:
        self.bare()
        for side in (-1.6, 1.6):
            _ = box("Hedge", (side, 0.0, 2.5), (0.4, 120.0, 5.0))
        found = composition.walk(self.LINE)
        shut, = (one for one in found["stretches"] if one["kind"] == "SHUT_IN")
        self.assertAlmostEqual(shut["start"], 240.0, delta=12.0)
        self.assertAlmostEqual(shut["end"], 360.0, delta=12.0)

    def test_a_landmark_behind_a_hill(self) -> None:
        self.bare()
        tower = box("Tower", (0.0, 380.0, 15.0), (8.0, 8.0, 30.0))
        hill = box("Hill", (0.0, 60.0, 10.0), (400.0, 10.0, 45.0))
        path = [(0.0, -300.0, 0.0), (0.0, 40.0, 0.0), (230.0, 41.0, 0.0), (230.0, 100.0, 0.0), (0.0, 300.0, 0.0)]
        found = composition.walk(path, watch=tower)
        mark, = found["landmarks"]
        self.assertEqual(mark["object"], "Tower")
        # Out of its shadow the tower comes into sight.
        self.assertGreater(mark["first"], 340.0)
        self.assertLess(mark["first"], 640.0)
        self.assertAlmostEqual(mark["gone"], mark["first"], delta=6.0)
        self.assertIn(["Tower"], [one["objects"] for one in found["reveals"]])
        self.assertIn("LOST", {one["kind"] for one in found["stretches"]})
        bpy.data.objects.remove(hill)
        found = composition.walk(path, watch=tower)
        self.assertEqual((found["landmarks"][0]["first"], found["landmarks"][0]["gone"]), (0.0, 0.0))
        self.assertNotIn("LOST", {one["kind"] for one in found["stretches"]})
        self.assertEqual(composition.walk(path)["landmarks"][0]["object"], "Tower")

    def test_paths(self) -> None:
        curve = bpy.data.curves.new("Way", 'CURVE')
        curve.dimensions, curve.bevel_depth = '3D', 0.5
        spline = curve.splines.new('POLY')
        spline.points.add(2)
        for point, at in zip(spline.points, ((0.0, 0.0), (30.0, 0.0), (30.0, 40.0)), strict=True):
            point.co = (*at, 0.2, 1.0)
        way = bpy.data.objects.new("Way", curve)
        way.location = (0.0, 5.0, 0.0)
        bpy.context.scene.collection.objects.link(way)
        found = composition.walk("Way")
        self.assertEqual((found["path"], found["length"]), ("Way", 70.0))
        counts = len(bpy.data.objects), len(bpy.data.curves)
        self.assertEqual(composition.walk(way)["length"], 70.0)
        self.assertEqual((len(bpy.data.objects), len(bpy.data.curves)), counts)
        for wrong, error in (("Nowhere", ValueError), ("Statue", ValueError), ([(0, 0, 0)], ValueError), (3, TypeError),
                             ([(0, 0, 0), (0, 0, 0)], ValueError), ([(0, 0), (1, 1)], ValueError)):
            with self.subTest(path=wrong), self.assertRaises(error):
                _ = composition.walk(wrong)
        with self.assertRaises(ValueError):
            _ = composition.walk("Way", watch="Nowhere")

    def test_pictures_on_the_way(self) -> None:
        counts = len(bpy.data.objects), len(bpy.data.cameras)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "way.png"
            found = composition.walk(self.LINE, pictures=path, size=96, samples=1)
            self.assertEqual(found["pictures"], str(path))
            self.assertGreater(image.read(path, origin="TOP").shape[1], 96)
        self.assertEqual((len(bpy.data.objects), len(bpy.data.cameras)), counts)


class PanelTest(Land):
    @override
    def setUp(self) -> None:
        super().setUp()
        _ = addon_utils.enable("agent_bridge")
        self.addCleanup(addon_utils.disable, "agent_bridge")

    def test_buttons(self) -> None:
        scene, ops = bpy.context.scene, cast(Any, bpy.ops).agent_bridge
        camera = look_from((0.0, 0.0, 1.7), (0.0, 20.0, 2.2), roll=6.0)
        self.assertFalse(ops.composition_sheet.poll())
        self.assertEqual(ops.composition(), {'FINISHED'})
        found = json.loads(scene[composition.RECORD])
        self.assertEqual(found["camera"], "Camera")
        self.assertIn("TILTED", kinds(found))
        self.assertTrue(ops.composition_sheet.poll())
        self.assertEqual(ops.composition_reframe(), {'FINISHED'})
        self.assertAlmostEqual((camera.matrix_world.to_3x3() @ Vector((1.0, 0.0, 0.0))).z, 0.0, places=4)
        self.assertNotIn("TILTED", kinds(json.loads(scene[composition.RECORD])))
        bpy.context.window_manager.agent_stage_for = "SELECTED"
        for obj in bpy.context.selected_objects:
            obj.select_set(False)
        with self.assertRaisesRegex(RuntimeError, "Select what"):
            _ = ops.composition()
        bpy.data.objects["Statue"].select_set(True)
        self.assertEqual(ops.composition(), {'FINISHED'})
        self.assertEqual(json.loads(scene[composition.RECORD])["subject"], "Statue")
        bpy.data.objects.remove(camera)
        self.assertFalse(ops.composition.poll())

    def test_walking_along_the_selected_path(self) -> None:
        scene, ops = bpy.context.scene, cast(Any, bpy.ops).agent_bridge
        bpy.context.view_layer.objects.active = bpy.data.objects["Statue"]
        self.assertFalse(ops.composition_walk.poll())
        _ = bpy.ops.curve.primitive_nurbs_path_add(location=(0.0, 5.0, 0.0))
        self.assertEqual(ops.composition_walk(), {'FINISHED'})
        self.assertEqual(json.loads(scene[composition.WALKED])["path"], bpy.context.active_object.name)


class ToolTest(Land):
    def test_what_the_tools_answer(self) -> None:
        camera = look_from((0.0, 0.0, 1.7), (0.0, 20.0, 2.2), roll=6.0)
        found = _mcp.composition(subject="Statue", picture=False)
        self.assertNotIn("png_base64", found)
        self.assertNotIn("sheet", found)
        found = _mcp.composition("Camera", ["Statue"], reframe=True)
        self.assertTrue(base64.b64decode(found["png_base64"]).startswith(b"\x89PNG"))
        self.assertTrue(found["reframed"]["changed"])
        self.assertAlmostEqual((camera.matrix_world.to_3x3() @ Vector((1.0, 0.0, 0.0))).z, 0.0, places=4)
        found = _mcp.walk([[0.0, 0.0, 0.0], [0.0, 60.0, 0.0]], {"watch": "Statue"})
        self.assertNotIn("pictures", found)
        self.assertEqual((found["length"], found["landmarks"][0]["object"]), (60.0, "Statue"))
        _ = json.dumps(found)


if __name__ == "__main__":
    unittest.main()
