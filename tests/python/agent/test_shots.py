# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# pyright: reportPrivateUsage=false, reportAttributeAccessIssue=false, reportOptionalMemberAccess=false
# pyright: reportOptionalSubscript=false, reportArgumentType=false

"""
``agent.shots``: angles that show the subject whole and unhidden, for an object, a character, a room and a
landscape; and the camera they are taken with.
"""

import tempfile
import unittest
from pathlib import Path
from typing import Any, cast, override

import bpy
import numpy as np
from agent import _mcp, create, image, interior, shots
from agent._stage import OWN, room_at, stage, subject_of
from mathutils import Quaternion, Vector


def box(name: str, at: tuple[float, float, float], size: tuple[float, float, float]) -> bpy.types.Object:
    _ = bpy.ops.mesh.primitive_cube_add(size=1.0, location=at)
    obj = cast("bpy.types.Object", bpy.context.active_object)
    obj.name, obj.scale = name, size
    bpy.context.view_layer.update()
    return obj


class Clean(unittest.TestCase):
    @override
    def setUp(self) -> None:
        _ = bpy.ops.wm.read_homefile(use_empty=True, use_factory_startup=True)
        scene = bpy.context.scene
        scene.render.resolution_x, scene.render.resolution_y = 600, 400


class StageTest(Clean):
    def test_rays_know_whose_surface_they_meet(self) -> None:
        near, far = box("Near", (0.0, 0.0, 0.5), (1.0, 1.0, 1.0)), box("Far", (5.0, 0.0, 0.5), (1.0, 1.0, 1.0))
        hidden = box("Hidden", (2.5, 0.0, 0.5), (1.0, 1.0, 1.0))
        hidden.hide_render = True
        where = stage(bpy.context.scene)
        self.assertEqual({obj.name for obj in where.owners}, {"Near", "Far"})
        owner, _, distance = where.cast(np.array([[2.0, 0.0, 0.5]] * 3),
                                        np.array([[-1.0, 0, 0], [1.0, 0, 0], [0, 0, 1.0]]))
        self.assertEqual([where.owners[i].name if i >= 0 else None for i in owner], [near.name, far.name, None])
        self.assertTrue(np.allclose(distance[:2], (1.5, 2.5)))

    def test_what_a_scene_is_about(self) -> None:
        with self.assertRaisesRegex(ValueError, "nothing"):
            _ = subject_of(bpy.context.scene)
        ground = box("Ground", (0.0, 0.0, -0.05), (40.0, 40.0, 0.1))
        thing = box("Thing", (1.0, 0.0, 0.5), (1.0, 1.0, 1.0))
        light = box("Marked", (9.0, 0.0, 0.5), (1.0, 1.0, 1.0))
        light[OWN] = "LIGHTING"
        about = subject_of(bpy.context.scene)
        self.assertEqual((about.kind, about.objects), ("OBJECT", [thing]))
        self.assertEqual(subject_of(bpy.context.scene, ground.name).objects, [ground])
        with self.assertRaisesRegex(ValueError, "no object"):
            _ = subject_of(bpy.context.scene, "Nowhere")
        with self.assertRaises(TypeError):
            _ = subject_of(bpy.context.scene, 3)
        _ = interior.room("BEDROOM", at=(20.0, 0.0, 0.0), seed=1)
        about = subject_of(bpy.context.scene)
        self.assertEqual((about.kind, about.rooms[0]["kind"]), ("ROOM", "BEDROOM"))
        self.assertIsNotNone(room_at(interior.rooms_in(), (20.0, 0.0, 1.0)))
        self.assertIsNone(room_at(interior.rooms_in(), (0.0, 0.0, 1.0)))


def seen(shot: dict[str, Any], points: np.ndarray) -> np.ndarray:
    """Where points are in a shot's picture, -1 to 1 across and up."""
    turn = np.array(Quaternion(shot["rotation"]).to_matrix())
    local = (points - np.array(shot["location"])) @ turn
    reach = 18.0 / shot["lens"]
    ahead = -local[:, 2:]
    rise = shot["rise"] * 36.0 / shot["lens"] / (reach / 1.5)
    return local[:, :2] / ahead / (reach, reach * 400.0 / 600.0) - (0.0, rise)


class ObjectTest(Clean):
    def test_all_of_it_is_in_the_picture(self) -> None:
        thing = box("Thing", (3.0, 2.0, 1.0), (1.0, 0.6, 2.0))
        _ = box("Ground", (0.0, 0.0, -0.05), (40.0, 40.0, 0.1))
        found = shots.suggest("Thing", count=6)
        self.assertEqual((found["kind"], found["subject"]), ("OBJECT", "Thing"))
        names = [shot["name"] for shot in found["shots"]]
        self.assertEqual(names[0], "Three-Quarter")
        self.assertEqual(len(set(names)), len(names))
        corners = np.array([thing.matrix_world @ Vector(corner) for corner in thing.bound_box])
        for shot in found["shots"]:
            with self.subTest(shot=shot["name"]):
                self.assertGreater(shot["location"][2], 0.0)
                if shot["name"] != "Detail":
                    at = seen(shot, corners)
                    self.assertLess(np.abs(at).max(), 1.0)
                    self.assertGreater(np.abs(at).max(), 0.6)
                    self.assertLess(np.abs(at.min(axis=0) + at.max(axis=0)).max(), 0.35)

    def test_nothing_is_in_front_of_it(self) -> None:
        _ = box("Thing", (0.0, 0.0, 0.5), (1.0, 1.0, 1.0))
        for x in (-3.0, 0.0, 3.0):  # a wall before its front, and only its other sides free
            _ = box("Wall", (x, -2.0, 2.0), (3.0, 0.2, 4.0))
        for shot in shots.suggest("Thing", count=6)["shots"]:
            where = stage(bpy.context.scene)
            eye = np.array(shot["location"])
            owner, _, _ = where.cast(eye[None], (np.array((0.0, 0.0, 0.5)) - eye)[None])
            self.assertEqual(where.owners[int(owner[0])].name, "Thing", shot["name"])

    def test_shut_in(self) -> None:
        _ = box("Thing", (0.0, 0.0, 0.0), (0.2, 0.2, 0.2))
        _ = box("Crate", (0.0, 0.0, 0.0), (0.3, 0.3, 0.3))
        with self.assertRaisesRegex(ValueError, "no viewpoint"):
            _ = shots.suggest("Thing")

    def test_what_it_does_not_take(self) -> None:
        _ = box("Thing", (0.0, 0.0, 0.5), (1.0, 1.0, 1.0))
        for given, error in (({"count": 0}, ValueError), ({"count": 2.5}, TypeError), ({"size": 5000}, ValueError),
                             ({"seed": -1}, ValueError)):
            with self.subTest(given=given), self.assertRaises(error):
                _ = shots.suggest(**given)
        self.assertEqual(shots.suggested(), [])
        with self.assertRaisesRegex(ValueError, "suggest first"):
            _ = shots.take(1)


class PlaceTest(Clean):
    def test_a_room_from_inside_it(self) -> None:
        _ = interior.room("LIVING_ROOM", seed=3)
        found = shots.suggest(count=6)
        room, = interior.rooms_in()
        names = [shot["name"] for shot in found["shots"]]
        self.assertEqual(found["kind"], "ROOM")
        self.assertLessEqual({"Across the Room", "Dollhouse"}, set(names))
        for shot in found["shots"]:
            inside = room_at([room], shot["location"]) is not None
            self.assertEqual(inside, shot["name"] not in {"Dollhouse", "Plan"}, shot["name"])
            if inside and shot["name"] != "Detail":  # level, so that the walls stand straight
                self.assertAlmostEqual((Quaternion(shot["rotation"]) @ Vector((0.0, 0.0, -1.0))).z, 0.0, places=4)

    def test_a_shut_room_has_no_view_from_outside(self) -> None:
        _ = interior.room("BEDROOM", see_in=False, seed=1)
        self.assertNotIn("Dollhouse", {shot["name"] for shot in shots.suggest(count=8)["shots"]})

    def test_a_character(self) -> None:
        _ = create.make("CHARACTER", at=(2.0, 0.0, 0.0))
        found = shots.suggest(count=5)
        self.assertEqual(found["kind"], "CHARACTER")
        by = {shot["name"]: shot for shot in found["shots"]}
        self.assertLessEqual({"Full Figure", "Close-Up"}, set(by))
        self.assertGreater(by["Close-Up"]["focus"], 0.0)
        self.assertLess(by["Close-Up"]["focus"], by["Full Figure"]["lens"])
        # From before them: characters face -Y.
        self.assertLess(by["Close-Up"]["location"][1], 0.0)

    def test_a_landscape_never_shows_its_edge(self) -> None:
        from agent import landscape

        _ = landscape.build("HILLS", size=200.0, detail="LOW", density=0.1, seed=2)
        found = shots.suggest(count=4)
        self.assertEqual(found["kind"], "LAND")
        where = stage(bpy.context.scene)
        for shot in found["shots"]:
            turn = np.array(Quaternion(shot["rotation"]).to_matrix())
            reach = 18.0 / shot["lens"]
            u, v = np.meshgrid(np.linspace(-1.0, 1.0, 20), np.linspace(-1.0, 1.0, 14))
            ways = np.column_stack((u.ravel() * reach, v.ravel() * reach / 1.5, -np.ones(u.size))) @ turn.T
            owner, _, _ = where.cast(np.tile(shot["location"], (len(ways), 1)), ways)
            below = (owner < 0) & (ways[:, 2] / np.linalg.norm(ways, axis=1) < -0.03)
            self.assertLess(below.mean(), 0.04, shot["name"])


class TakeTest(Clean):
    def test_the_persons_camera_is_left(self) -> None:
        _ = box("Thing", (0.0, 0.0, 0.5), (1.0, 1.0, 1.0))
        scene = bpy.context.scene
        own = bpy.data.objects.new("Mine", bpy.data.cameras.new("Mine"))
        scene.collection.objects.link(own)
        scene.camera = own
        found = shots.suggest(count=3)["shots"]
        self.assertEqual(scene.camera, own)
        first = shots.take(1)
        self.assertNotEqual(first["camera"], "Mine")
        self.assertEqual(tuple(own.location), (0.0, 0.0, 0.0))
        camera = scene.camera
        self.assertTrue(np.allclose(camera.location, found[0]["location"], atol=1e-3))
        self.assertAlmostEqual(camera.data.lens, found[0]["lens"], places=3)
        # The next one moves it; a new one is another.
        second = shots.take(found[1]["name"].lower())
        self.assertEqual(second["shot"], 2)
        self.assertEqual(scene.camera, camera)
        _ = shots.take(3, new=True, name="Third")
        self.assertEqual((scene.camera.name, len(bpy.data.cameras)), ("Third", 3))
        for wrong, error in ((9, ValueError), ("Sideways", ValueError), (1.5, TypeError)):
            with self.subTest(wrong=wrong), self.assertRaises(error):
                _ = shots.take(wrong)

    def test_a_sheet_leaves_no_trace(self) -> None:
        _ = box("Thing", (0.0, 0.0, 0.5), (1.0, 1.0, 1.0))
        scene = bpy.context.scene
        scene.render.engine = 'CYCLES'
        before = (len(bpy.data.objects), len(bpy.data.cameras), scene.render.filepath, scene.render.resolution_x)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "sheet.png"
            self.assertEqual(shots.suggest(count=2, sheet=path, size=96)["sheet"], str(path))
            pixels = image.read(path, origin="TOP")
        self.assertGreater(pixels.shape[1], 180)
        self.assertGreater(float(pixels[..., :3].std()), 0.01)
        self.assertEqual((len(bpy.data.objects), len(bpy.data.cameras), scene.render.filepath,
                          scene.render.resolution_x),
                         before)
        found = _mcp.shots({"count": 2, "size": 96})
        self.assertTrue(found["png_base64"])
        self.assertNotIn("png_base64", _mcp.shots({"count": 2}, picture=False))
        self.assertEqual(_mcp.take_shot(2)["shot"], 2)


if __name__ == "__main__":
    unittest.main()
