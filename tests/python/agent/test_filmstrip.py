# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# unittest builds fixtures in setUp(), not __init__, so instance attributes set there are expected:
# pyright: reportUninitializedInstanceVariable=false

"""Animation measured and drawn as a film strip: sound moves are clean, and each fault put in is found."""

import base64
import math
import unittest
from collections.abc import Callable
from typing import Any, override

import bpy
import numpy as np
from agent import _mcp, animal, filmstrip, image, motion
from agent.motion import combat
from mocap_rigs import Body, build, ue

ORANGE = np.array((0.906, 0.400, 0.141))
BLUE = np.array((0.200, 0.549, 0.929))


def walker(*, in_place: bool = False) -> bpy.types.Object:
    """A humanoid's walk, a key on every frame."""
    obj = build("Hero", ue, Body(arm_angle=45.0))
    _ = motion.locomotion(obj, gait="WALK", in_place=in_place)
    return obj


def change(obj: bpy.types.Object, bone: str, prop: str, axis: int, how: Callable[[float, float], float]) -> None:
    """Rewrite one curve's keys: ``how(frame, value)``."""
    assert obj.animation_data is not None and obj.animation_data.action is not None
    path = f'pose.bones["{bone}"].{prop}'
    for layer in obj.animation_data.action.layers:
        for strip in layer.strips:
            assert isinstance(strip, bpy.types.ActionKeyframeStrip)
            for curve in strip.channelbags[0].fcurves:
                if curve.data_path == path and curve.array_index == axis:
                    for key in curve.keyframe_points:
                        key.co.y = how(key.co.x, key.co.y)
                    curve.update()
                    return
    raise AssertionError(f"no curve {path}[{axis}]")


def _names(obj: bpy.types.Object) -> list[str]:
    assert obj.pose is not None
    return [bone.name for bone in obj.pose.bones]


def kinds(found: dict[str, Any]) -> list[str]:
    return [problem["kind"] for problem in found["problems"]]


def coloured(path: str, colour: np.ndarray) -> int:
    """How many pixels of a picture have ``colour``."""
    pixels = image.read(path, origin="TOP")
    return int((np.abs(pixels[..., :3] - colour).max(axis=-1) < 0.02).sum())


class Empty(unittest.TestCase):
    @override
    def setUp(self) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.context.scene.render.fps = 24


class MeasureTest(Empty):
    def test_sound_moves_are_clean(self) -> None:
        obj = build("Hero", ue, Body(arm_angle=45.0))
        for name in ("WALK", "RUN", "JUMP", "TURN_L", "KICK", "SLASH_H"):
            if name in motion.GAITS:
                _ = motion.locomotion(obj, gait=name, in_place=False)
            elif name in motion.TEMPLATES:
                _ = motion.template(obj, name)
            else:
                _ = combat.attack(obj, name)
            found = filmstrip.measure(obj)
            self.assertEqual(found["problems"], [], name)
            self.assertTrue(found["ok"])
            self.assertTrue(any(foot["planted"] for foot in found["feet"].values()), name)

    def test_walks_on_the_spot_against_its_own_floor(self) -> None:
        for in_place in (True, False):
            with self.subTest(in_place=in_place):
                found = filmstrip.measure(walker(in_place=in_place))
                self.assertEqual(found["in_place"], in_place)
                self.assertAlmostEqual(found["speed"], 1.4, delta=0.03)
                self.assertTrue(all(foot["slide"] < 0.01 for foot in found["feet"].values()))

    def test_sliding_feet(self) -> None:
        obj = walker()
        # The body goes on 15% farther than its steps do.
        first, last = 1, 27
        root = next(bone.name for bone in obj.pose.bones if bone.parent is None)  # pyright: ignore[reportOptionalMemberAccess]
        bone = obj.pose.bones[root]  # pyright: ignore[reportOptionalMemberAccess]
        scene = bpy.context.scene
        ways: list[Any] = []
        for frame in (first, last):
            scene.frame_set(frame)
            ways.append(bone.location.copy())
        axis = max(range(3), key=lambda at: abs(ways[1][at] - ways[0][at]))
        start = ways[0][axis]
        change(obj, root, "location", axis, lambda _frame, value: start + (value - start) * 1.15)
        found = filmstrip.measure(obj)
        slides = [problem for problem in found["problems"] if problem["kind"] == "SLIDE"]
        self.assertEqual({problem["where"] for problem in slides}, set(found["feet"]))
        self.assertGreater(slides[0]["amount"], 0.05)
        self.assertIn("slides", slides[0]["says"])
        self.assertFalse(found["ok"])

    def test_twitch_jump_and_shake_name_their_bone_and_frame(self) -> None:
        obj = walker()
        bone = next(name for name in _names(obj) if "lowerarm" in name.lower() and name.endswith("_l"))
        prop = "rotation_quaternion"
        change(obj, bone, prop, 1, lambda frame, value: value + (0.2 if frame == 10 else 0.0))
        found = filmstrip.measure(obj)
        self.assertEqual(kinds(found), ["TWITCH"])
        self.assertEqual([found["problems"][0][key] for key in ("where", "first", "last", "unit")],
                         [bone, 10, 10, "degrees"])
        change(obj, bone, prop, 1, lambda frame, value: value - (0.2 if frame == 10 else 0.0) + (0.5 if frame >= 15 else 0.0))
        found = filmstrip.measure(obj, loop=False)
        jump = found["problems"][0]
        self.assertEqual([jump[key] for key in ("kind", "where", "first", "last")], ["JUMP", bone, 14, 15])
        self.assertGreater(jump["amount"], 40.0)
        change(obj, bone, prop, 1, lambda frame, value: value - (0.5 if frame >= 15 else 0.0)
               + (0.03 * (-1.0) ** frame if 8 <= frame <= 20 else 0.0))
        found = filmstrip.measure(obj)
        self.assertEqual(kinds(found), ["SHAKE"])
        shake = found["problems"][0]
        self.assertEqual(shake["where"], bone)
        self.assertTrue(6 <= shake["first"] <= 10 and 18 <= shake["last"] <= 23, shake)

    def test_steps_loop_and_ground(self) -> None:
        obj = walker(in_place=True)
        action = obj.animation_data.action  # pyright: ignore[reportOptionalMemberAccess]
        assert action is not None
        _ = combat.on_twos(action)
        self.assertIn("STEPS", kinds(filmstrip.measure(obj)))

        obj = walker(in_place=True)
        calf = next(name for name in _names(obj) if "lowerarm" in name.lower())
        change(obj, calf, "rotation_quaternion", 1, lambda frame, value: value + 0.1 * (frame - 1.0) / 26.0)
        found = filmstrip.measure(obj)
        self.assertEqual(kinds(found), ["LOOP"])
        self.assertEqual(found["problems"][0]["where"], calf)
        self.assertEqual(filmstrip.measure(obj, loop=False)["problems"], [])

        dog = animal.body("DOG")
        rig = bpy.data.objects[animal.rig(dog)["armature"]]
        _ = animal.gait(rig, "STAND")
        self.assertEqual(filmstrip.measure(rig)["problems"], [])
        rig.location.z = -0.05
        found = filmstrip.measure(rig, ground=0.0)
        self.assertEqual(kinds(found), ["UNDER"])
        self.assertAlmostEqual(found["problems"][0]["amount"], 0.05, delta=0.01)

    def test_an_object_by_itself(self) -> None:
        _ = bpy.ops.mesh.primitive_cube_add(size=0.4)
        cube = bpy.context.active_object
        assert cube is not None
        for frame in range(1, 41):
            cube.location = (0.05 * frame, 0.0, abs(math.sin(frame * 0.3)))
            _ = cube.keyframe_insert("location", frame=frame)
        self.assertEqual(filmstrip.measure("Cube")["problems"], [])  # a bounce is no fault
        cube.location = (0.05 * 20, 0.6, 0.3)
        _ = cube.keyframe_insert("location", frame=20)
        found = filmstrip.measure(cube)
        self.assertEqual([(p["kind"], p["where"], p["first"]) for p in found["problems"]], [("TWITCH", "Cube", 20)])

    def test_an_action_by_name_and_the_scene_after(self) -> None:
        obj = walker()
        walk = obj.animation_data.action  # pyright: ignore[reportOptionalMemberAccess]
        assert walk is not None
        run = motion.locomotion(obj, gait="RUN", in_place=False)
        bpy.context.scene.frame_set(7)
        self.assertAlmostEqual(filmstrip.measure(obj, action=walk.name)["speed"], 1.4, delta=0.03)
        self.assertEqual(obj.animation_data.action, run)  # pyright: ignore[reportOptionalMemberAccess]
        self.assertEqual(bpy.context.scene.frame_current, 7)

    def test_bad_input(self) -> None:
        obj = walker()
        for call, message in (
                (lambda: filmstrip.measure("Heroo"), "Hero"),
                (lambda: filmstrip.measure(obj, action="Wakl"), "Walk"),
                (lambda: filmstrip.measure(obj, frame_range=(9, 3)), "forward"),
                (lambda: filmstrip.measure(obj, feet=["fot_l"]), "foot_l"),
                (lambda: filmstrip.strip(obj, frames=[500]), "outside"),
                (lambda: filmstrip.strip(obj, frames=0), "frames"),
                (lambda: filmstrip.strip(obj, view="frnt"), "front"),
                (lambda: filmstrip.strip(obj, mode="CLY"), "CLAY")):
            with self.assertRaisesRegex(ValueError, message):
                _ = call()


class StripTest(Empty):
    def test_the_picture(self) -> None:
        dog = animal.body("DOG", detail=40)
        rig = bpy.data.objects[animal.rig(dog)["armature"]]
        _ = animal.gait(rig, "TROT")
        found = filmstrip.strip(dog, frames=6, size=160)
        self.assertEqual(found["problems"], [])
        self.assertEqual(len(found["frames"]), 6)
        self.assertEqual((found["frames"][0], found["frames"][-1]), tuple(found["range"]))
        pixels = image.read(found["filepath"], origin="TOP")
        self.assertEqual(pixels.shape[:2], (found["height"], found["width"]))
        self.assertGreater(coloured(found["filepath"], BLUE), 500)
        self.assertEqual(coloured(found["filepath"], ORANGE), 0)

    def test_faults_are_orange(self) -> None:
        obj = walker()
        bone = next(name for name in _names(obj) if "calf" in name.lower())
        change(obj, bone, "rotation_quaternion", 1, lambda frame, value: value + (0.6 if frame == 9 else 0.0))
        found = filmstrip.strip(obj, frames=[8, 9, 10], size=160)
        self.assertIn("TWITCH", kinds(found))
        self.assertEqual(found["frames"], [8, 9, 10])
        self.assertGreater(coloured(found["filepath"], ORANGE), 200)

    def test_the_agents_tool(self) -> None:
        _ = walker()
        found = _mcp.film_strip(["Hero"], {"frames": 4, "size": 128})
        self.assertTrue(base64.b64decode(found["png_base64"]).startswith(b"\x89PNG"))
        self.assertNotIn("filepath", found)
        self.assertEqual(len(found["frames"]), 4)
        self.assertNotIn("png_base64", _mcp.film_strip(["Hero"], {}, picture=False))
        with self.assertRaisesRegex(ValueError, "frames"):
            _ = _mcp.film_strip(["Hero"], {"framse": 4})
