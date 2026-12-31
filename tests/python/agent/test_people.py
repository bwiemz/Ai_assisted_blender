# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# pyright: reportPrivateUsage=false

"""
People who do things and talk (``agent.people``), measured where their bones, their lips and what they hold are in the
finished animation.
"""

from __future__ import annotations

import itertools
import sys
import unittest
from collections.abc import Sequence
from typing import Any, cast

import bpy
import numpy as np
from agent import create, interior, people
from agent._doings import STEPS
from agent.lipsync.keys import ANIME_VISEMES, ARKIT_VISEMES
from agent.people._legs import PACES
from mathutils import Vector
from people_fixtures import OnStage, bone, cube, delete, furniture, place
from speaker_fixtures import lines_of

#: The shapes that speaking is made of.
MOUTHS = {shape for table in (ANIME_VISEMES, ARKIT_VISEMES) for shapes in table.values() for shape in shapes}


def _bottom(obj: bpy.types.Object) -> Vector:
    """The middle of a thing's lowest side in the world, as it is shown."""
    held = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    corners = np.array([held.matrix_world @ Vector(corner) for corner in held.bound_box])
    middle = (corners.min(axis=0) + corners.max(axis=0)) / 2
    return Vector((float(middle[0]), float(middle[1]), float(corners[:, 2].min())))


def _fine(told: dict[str, Any]) -> dict[str, Any]:
    """What was told, when all of it can be done."""
    problems = [(step["do"], step["problem"]) for step in told["steps"] if step["problem"]]
    assert not problems, problems
    return told


class WalkTest(OnStage):
    def track(self, told: dict[str, Any], slot: str = "hips") -> np.ndarray:
        """Where a bone is in each frame."""
        return np.array([place(self.anna, slot, frame) for frame in range(told["start"], told["end"] + 1)])

    def test_round_a_wall(self) -> None:
        _ = cube("Wall", (4.0, 0.2, 2.5), (0.0, -1.5, 1.25))
        told = _fine(people.do("Anna", "GO", at=(0.0, -3.0, 0.0)))
        hips = self.track(told)
        self.near(Vector(hips[-1]), (0.0, -3.0), 0.1, "xy")
        self.assertGreater(float(np.abs(hips[:, 0]).max()), 2.0)
        inside = (np.abs(hips[:, 0]) < 2.1) & (np.abs(hips[:, 1] + 1.5) < 0.25)
        self.assertFalse(inside.any(), hips[inside])
        # One foot stands still while the other one is in the air, or both do.
        feet = [np.linalg.norm(np.diff(self.track(told, f"foot_{side}")[:, :2], axis=0), axis=1) for side in "lr"]
        self.assertLess(float(np.percentile(np.minimum(*feet), 95)), 0.012)
        self.assertLess(float(self.track(told, "toe_l")[:, 2].min()), 0.05)
        speed = np.linalg.norm(np.diff(hips[:, :2], axis=0), axis=1) * bpy.context.scene.render.fps
        self.assertAlmostEqual(float(np.median(speed)), PACES["WALK"].speed, delta=0.35)

    def test_paces(self) -> None:
        self.assertEqual(tuple(PACES), STEPS["GO"].settings[0].choices)
        seconds = [_fine(people.script("Anna", [{"do": "GO", "at": (0, -5, 0), "settings": {"pace": pace}}]))["seconds"]
                   for pace in PACES]
        self.assertEqual(seconds, sorted(seconds, reverse=True))
        self.assertGreater(seconds[0], 1.8 * seconds[-1])

    def test_up_stairs(self) -> None:
        for k in range(5):
            _ = cube(f"Step {k}", (1.4, 0.3, 0.17 * (k + 1)), (0.0, -1.5 - 0.3 * k, 0.085 * (k + 1)))
        _ = cube("Landing", (3.0, 2.0, 0.85), (0.0, -3.85, 0.425))
        before = place(self.anna, "hips", 1).z
        told = _fine(people.do("Anna", "GO", at=(0.0, -3.8, 0.85)))
        self.near(place(self.anna, "hips", told["end"]), (0.0, -3.8, before + 0.85), 0.12)

    def test_nowhere(self) -> None:
        _ = cube("Tower", (1.0, 1.0, 3.0), (0.0, -3.0, 1.5))
        told = people.script("Anna", [{"do": "GO", "at": (0, -3, 3.0)}, {"do": "GO", "at": (-2, 0, 0)}])
        self.assertEqual(told["problems"], 1)
        self.assertTrue(told["steps"][0]["problem"])
        self.near(place(self.anna, "hips", told["end"]), (-2.0, 0.0), 0.1, "xy")

    def test_through_a_door(self) -> None:
        for side in (-1, 1):
            _ = cube(f"Wall {side}", (5.55, 0.12, 2.4), (side * 3.225, -2.0, 1.2))
        _ = cube("Over it", (0.9, 0.12, 0.35), (0.0, -2.0, 2.225))
        door = cube("Door", (0.86, 0.04, 2.0), (0.0, -2.0, 1.02))
        assert isinstance(door.data, bpy.types.Mesh)
        for vertex in door.data.vertices:
            vertex.co.x += 0.43
        door.location.x = -0.43  # it hangs on its left side
        told = _fine(people.do("Anna", "GO", at=(0.0, -4.0, 0.0)))
        self.assertEqual(told["moves"], ["Door"])
        hips = self.track(told)
        crossing = hips[int(np.argmin(np.abs(hips[:, 1] + 2.0)))]
        self.assertLess(abs(float(crossing[0])), 0.3)
        scene = bpy.context.scene
        turned = []
        for frame in range(told["start"], told["end"] + 1):
            scene.frame_set(frame)
            turned.append(abs(door.matrix_world.to_euler().z))
        self.assertGreater(max(turned), 1.0)
        self.assertEqual(turned[0], 0.0)


class SitTest(OnStage):
    def test_at_a_table(self) -> None:
        _, chair = furniture('TABLE', (-2, -2, 0)), furniture('CHAIR', (-2, -1.45, 0))
        stands = place(self.anna, "hips", 1).z
        told = _fine(people.script("Anna", [{"do": "SIT", "target": chair.name}, {"do": "WAIT"}]))
        self.assertEqual(told["moves"], [chair.name])  # it is pulled out from the table and in again
        hips = place(self.anna, "hips", told["end"])
        self.assertLess(hips.z, 0.75 * stands)
        self.assertGreater(hips.z, 0.4)
        self.near(hips, chair.matrix_world.translation[:], 0.25, "xy")
        head = place(self.anna, "head", told["end"])
        self.assertGreater(head.z, hips.z + 0.35)
        for side in "lr":
            foot, knee = place(self.anna, f"foot_{side}", told["end"]), place(self.anna, f"calf_{side}", told["end"])
            self.assertLess(foot.z, 0.2)
            self.assertLess(knee.y, hips.y - 0.2)  # under the table
            self.assertLess(knee.z, 0.72)
        told = _fine(people.do("Anna", "STAND"))
        self.near(place(self.anna, "hips", told["end"]), (0, 0, stands), 0.06, "z")

    def test_what_is_no_seat(self) -> None:
        tall, thin = cube("Cupboard", (1.0, 0.5, 2.0), (-2, -2, 1.0)), cube("Pole", (0.05, 0.05, 0.45), (0, -2, 0.225))
        told = people.script("Anna", [{"do": "SIT", "target": tall}, {"do": "SIT", "target": thin}])
        self.assertEqual(told["problems"], 2)
        self.assertTrue(all("nobody can sit" in step["problem"] for step in told["steps"]), told["steps"])


class HandsTest(OnStage):
    def test_a_mug(self) -> None:
        _, mug = furniture('TABLE', (-2, -2, 0)), furniture('MUG', (-1.6, -1.8, 0.75))
        shelf = cube("Shelf", (0.5, 0.4, 1.0), (0.0, -3.0, 0.5))
        told = _fine(people.script("Anna", [{"do": "PICK_UP", "target": mug.name}, {"do": "PUT_DOWN", "target": shelf.name}]))
        first, second = (step["frames"] for step in told["steps"])
        scene = bpy.context.scene
        scene.frame_set(first[0])
        self.near(_bottom(mug), (-1.6, -1.8, 0.75), 0.03)
        for frame in np.linspace(first[1], (second[0] + second[1]) // 2, 6).astype(int).tolist():
            hands = [place(self.anna, f"hand_{side}", frame) for side in "lr"]
            self.assertLess(min((hand - _bottom(mug)).length for hand in hands), 0.25)
        scene.frame_set(told["end"])
        self.near(_bottom(mug), (0.0, -3.0, 1.0), 0.3)
        self.assertAlmostEqual(_bottom(mug).z, 1.0, delta=0.01)
        self.assertEqual(told["moves"], [mug.name])

    def test_what_cannot_be_held(self) -> None:
        big, high = cube("Block", (2, 2, 2), (-3, -3, 1)), cube("Lamp", (0.1, 0.1, 0.1), (0, -2, 3.5))
        told = people.script("Anna", [{"do": "PUT_DOWN", "at": (0, -1, 0)}, {"do": "PICK_UP", "target": big},
                                      {"do": "PICK_UP", "target": high}])
        for step, words in zip(told["steps"], ("nothing in their hands", "too large", "too high up"), strict=True):
            self.assertIn(words, step["problem"])
        self.assertEqual(told["moves"], [])


class GestureTest(OnStage):
    def test_wave_while_walking(self) -> None:
        told = _fine(people.script("Anna", [{"do": "GO", "at": (0, -4, 0)}, {"do": "WAVE", "target": "Ben", "together": True}]))
        go, wave = (step["frames"] for step in told["steps"])
        self.assertLess(wave[0], go[1])
        middle = (wave[0] + wave[1]) // 2
        self.assertGreater(max(place(self.anna, f"hand_{side}", middle).z for side in "lr"), place(self.anna, "neck", middle).z)
        self.assertLess(place(self.anna, "hips", middle).y, -0.2)

    def sideways(self, frame: int) -> float:
        """How far to her left Anna's face is turned, -1 to 1."""
        _ = place(self.anna, "head", frame)
        assert self.anna.pose is not None
        head = self.anna.pose.bones[bone(self.anna, "head")]
        return (head.matrix.to_3x3() @ (head.bone.matrix_local.to_3x3().inverted() @ Vector((0.0, -1.0, 0.0)))).x

    def test_look_at_what_moves(self) -> None:
        """With keys, along a path, and by the bones of somebody who has no list of steps."""
        def keyed() -> bpy.types.Object:
            ball = cube("Ball", (0.2, 0.2, 0.2), (-3, -3, 1.4))
            for frame, x in ((1, -3.0), (120, 3.0)):
                ball.location.x = x
                ball.keyframe_insert("location", frame=frame)
            return ball

        def on_a_path() -> bpy.types.Object:
            curve = bpy.data.curves.new("Path", 'CURVE')
            curve.dimensions, curve.use_path, curve.path_duration = '3D', True, 119
            points = curve.splines.new('POLY').points
            points.add(1)
            points[0].co, points[1].co = (-3, -3, 1.4, 1), (3, -3, 1.4, 1)
            for frame, value in ((1, 0.0), (120, 119.0)):
                curve.eval_time = value
                curve.keyframe_insert("eval_time", frame=frame)
            path, kite = bpy.data.objects.new("Path", curve), cube("Kite", (0.2, 0.2, 0.2), (0, 0, 0))
            bpy.context.scene.collection.objects.link(path)
            follow = cast("bpy.types.FollowPathConstraint", kite.constraints.new('FOLLOW_PATH'))
            follow.target = path
            return kite

        def by_bones() -> bpy.types.Object:
            assert self.ben.pose is not None
            hips = self.ben.pose.bones[bone(self.ben, "hips")]
            self.ben.rotation_euler.z = 0.0
            into = hips.bone.matrix_local.to_3x3().inverted()
            for frame, x in ((1, -3.0), (120, 3.0)):
                hips.location = into @ (Vector((x, -3.0, 0.0)) - self.ben.location)
                hips.keyframe_insert("location", frame=frame)
            return self.ben

        for make in (keyed, on_a_path, by_bones):
            with self.subTest(make.__name__):
                bpy.context.scene.frame_set(60)
                thing = make()
                told = _fine(people.script("Anna", [{"do": "LOOK", "target": thing, "settings": {"seconds": 5.0}}]))
                self.assertLess(self.sideways(25), -0.2)
                self.assertGreater(self.sideways(100), 0.2)
                self.assertEqual(told["end"], 121)
                self.assertFalse(told["stale"])
                bpy.context.scene.frame_set(90)
                self.assertFalse(people.describe("Anna")["stale"])  # that it is elsewhere now is as it should be
        self.assertEqual(len(bpy.data.scenes), 1)

    def test_go_to_what_moves(self) -> None:
        cart = cube("Cart", (0.6, 0.6, 0.6), (-5, -4, 0.3))
        for frame, x in ((1, -5.0), (240, 5.0)):
            cart.location.x = x
            cart.keyframe_insert("location", frame=frame)
        told = _fine(people.do("Anna", "GO", cart))
        there = place(self.anna, "hips", told["end"])
        self.assertLess((there - cart.matrix_world.translation).to_2d().length, 1.3)
        for frame in (1, 240):
            cart.location.x = -cart.location.x
            cart.keyframe_insert("location", frame=frame)
        self.assertTrue(people.describe("Anna")["stale"])

    def test_everything_that_needs_nothing(self) -> None:
        kinds = [kind for kind, step in STEPS.items() if step.target in ("", "MAY") and kind not in ("STAND", "SAY")]
        told = _fine(people.script("Anna", [{"do": kind} for kind in kinds]))
        parts = ("head", "hand_l", "hand_r")
        still = np.array([place(self.anna, slot, 1) for slot in parts])
        for step in told["steps"]:
            if step["do"] == "WAIT":
                continue
            with self.subTest(step["do"]):
                first, last = step["frames"]
                frames = np.linspace(first, last, 9).astype(int).tolist()
                moved = [np.linalg.norm(np.array([place(self.anna, slot, frame, tail=slot == "head") for slot in parts]) - still, axis=1)
                         for frame in frames]
                self.assertGreater(float(np.ptp(np.array(moved), axis=0).max()), 0.004)


class ListTest(OnStage):
    def action(self) -> bpy.types.Action | None:
        """What moves Anna."""
        moves = self.anna.animation_data
        assert moves is not None
        return moves.action

    def test_change_and_remove(self) -> None:
        _ = people.script("Anna", [{"do": "GO", "at": (0, -2, 0)}, {"do": "WAVE"}])
        told = people.do("Anna", "NOD", before=1)
        self.assertEqual([step["do"] for step in told["steps"]], ["GO", "NOD", "WAVE"])
        long = people.change("Anna", 2, settings={"seconds": 6.0})
        self.assertGreater(long["seconds"], told["seconds"] + 3.0)
        self.assertEqual(long["steps"][2]["settings"]["seconds"], 6.0)
        moved = people.change("Anna", 2, to=0, target="Ben")
        self.assertEqual([(step["do"], step["target"]) for step in moved["steps"]], [("WAVE", "Ben"), ("GO", None), ("NOD", None)])
        self.assertEqual([step["do"] for step in people.remove("Anna", 1)["steps"]], ["WAVE", "NOD"])
        self.assertEqual(people.describe("Anna")["steps"], people.describe(self.anna.children[0].name)["steps"])

    def test_clear(self) -> None:
        mug = furniture('MUG', (0, -2, 0))
        self.anna.keyframe_insert("location", frame=5)
        before, where = self.action(), mug.matrix_world.copy()
        end = bpy.context.scene.frame_end
        _ = _fine(people.script("Anna", [{"do": "PICK_UP", "target": mug}, {"do": "GO", "at": (-3, -4, 0)},
                                         {"do": "WAIT", "settings": {"seconds": 20}}]))
        self.assertGreater(bpy.context.scene.frame_end, end)
        self.assertNotEqual(self.action(), before)
        told = people.clear("Anna")
        self.assertEqual(told, {"person": "Anna", "also": []})
        self.assertEqual((self.action(), bpy.context.scene.frame_end), (before, end))
        bpy.context.scene.frame_set(200)
        self.assertLess((mug.matrix_world.translation - where.translation).length, 1e-4)
        self.assertEqual(people.describe("Anna")["steps"], [])
        self.assertFalse([action.name for action in bpy.data.actions if "acts" in action.name and action.users])

    def test_what_was_moved(self) -> None:
        chair = furniture('CHAIR', (-2, -2, 0))
        told = _fine(people.do("Anna", "SIT", chair))
        self.assertFalse(told["stale"])
        chair.location.x += 1.5
        bpy.context.view_layer.update()
        self.assertTrue(people.describe("Anna")["stale"])
        self.assertEqual(people.update(), {"people": ["Anna"], "problems": 0, "also": []})
        told = people.describe("Anna")
        self.assertFalse(told["stale"])
        self.near(place(self.anna, "hips", told["end"]), (-0.5, -2.0), 0.25, "xy")
        self.assertEqual(people.update("Anna", start=40)["people"], ["Anna"])
        self.assertEqual(people.describe("Anna")["steps"][0]["frames"][0], 40)

    def test_somebody_is_deleted(self) -> None:
        mug, scene = furniture('MUG', (0, -2, 0)), bpy.context.scene
        rests, before = mug.matrix_world.copy(), (scene.frame_end, scene.sync_mode)
        _ = people.script("Anna", [{"do": "PICK_UP", "target": mug}, {"do": "GO", "at": (-3, -4, 0)}])
        _ = people.talk([{"person": "Anna", "to": "Ben", "text": "Look what I have found over there!"},
                         {"person": "Ben", "text": "Oh, lovely."}])
        later = people.do("Ben", "PICK_UP", mug)
        self.assertEqual(len(lines_of(bpy.context.scene)), 2)
        delete(self.anna)
        self.assertIn("Anna", bpy.data.objects)  # Ben speaks to her
        self.assertEqual([step["target"] for step in people.describe("Ben")["steps"]], [None, "Mug"])
        self.assertTrue(people.describe("Ben")["stale"])
        told = people.update()
        self.assertEqual((told["people"], told["problems"]), (["Ben"], 0))
        self.assertEqual(len(lines_of(bpy.context.scene)), 1)
        steps = people.describe("Ben")["steps"]
        self.assertLess(steps[0]["frames"][0], later["steps"][0]["frames"][0])  # nobody is to finish first
        first, last = steps[1]["frames"]
        bpy.context.scene.frame_set(first)
        self.assertLess((mug.matrix_world.translation - rests.translation).length, 1e-4)
        bpy.context.scene.frame_set(last)
        self.assertGreater(mug.matrix_world.translation.z, 0.5)
        _ = people.clear("Ben")
        self.assertIsNone(mug.animation_data)
        self.assertLess((mug.matrix_world.translation - rests.translation).length, 1e-4)
        self.assertEqual((scene.frame_end, scene.sync_mode, lines_of(scene)), (*before, []))

    def test_the_last_one_is_deleted(self) -> None:
        mug = furniture('MUG', (0, -2, 0))
        rests = mug.matrix_world.copy()
        _ = people.do("Anna", "PICK_UP", mug)
        for rig in (self.anna, self.ben):
            delete(rig)
        self.assertEqual(people.update(), {"people": [], "problems": 0, "also": []})
        self.assertLess((mug.matrix_world.translation - rests.translation).length, 1e-4)
        self.assertIsNone(mug.animation_data)

    def test_keep_what_another_moves_too(self) -> None:
        mug = furniture('MUG', (0, -2, 0))
        told = _fine(people.script("Anna", [{"do": "PICK_UP", "target": mug}, {"do": "PUT_DOWN", "at": (-2, -3, 0)}]))
        middle = told["steps"][1]["frames"][0]
        bpy.context.scene.frame_set(middle)
        held = mug.matrix_world.translation.copy()
        _ = _fine(people.script("Ben", [{"do": "PICK_UP", "target": mug}], start=told["end"] + 1))
        _ = people.keep("Anna")
        _ = people.update()  # her keys are the user's now
        bpy.context.scene.frame_set(middle)
        self.assertLess((mug.matrix_world.translation - held).length, 1e-4)
        _ = people.clear("Ben")
        bpy.context.scene.frame_set(middle)
        self.assertLess((mug.matrix_world.translation - held).length, 1e-4)

    def test_keep(self) -> None:
        told = people.do("Anna", "GO", at=(0, -2, 0))
        there = place(self.anna, "hips", told["end"])
        action = people.keep("Anna")["action"]
        self.assertEqual(self.action(), bpy.data.actions[action])
        self.assertEqual(people.describe("Anna")["steps"], [])
        self.assertLess((place(self.anna, "hips", told["end"]) - there).length, 1e-5)
        with self.assertRaisesRegex(ValueError, "does nothing yet"):
            _ = people.keep("Anna")

    def test_somebody_else_is_waited_for(self) -> None:
        """Whoever goes to a person goes to where that person is by then, and goes there anew when they go elsewhere."""
        _ = people.do("Ben", "GO", at=(3, -4, 0))
        told = _fine(people.script("Anna", [{"do": "WAIT", "settings": {"seconds": 5.0}}, {"do": "GO", "target": "Ben"}]))
        self.assertLess((place(self.anna, "hips", told["end"]) - place(self.ben, "hips", told["end"])).to_2d().length, 1.6)
        again = people.change("Ben", 0, at=(-4, 3, 0))
        self.assertEqual(again["also"], ["Anna"])
        end = people.describe("Anna")["end"]
        self.near(place(self.anna, "hips", end), (-4, 3), 1.6, "xy")

    def test_the_file_is_opened_again(self) -> None:
        mug = furniture('MUG', (0, -2, 0))
        told = _fine(people.script("Anna", [{"do": "PICK_UP", "target": mug},
                                            {"do": "SAY", "target": "Ben", "settings": {"text": "Look at this"}}]))
        path = str(self.root / "again.blend")
        bpy.ops.wm.save_as_mainfile(filepath=path)
        bpy.ops.wm.open_mainfile(filepath=path)
        self.assertEqual(people.describe("Anna"), told)
        _ = _fine(people.do("Anna", "NOD"))
        self.assertEqual(people.clear("Anna")["person"], "Anna")
        self.assertEqual(lines_of(bpy.context.scene), [])

    def test_what_is_wrong(self) -> None:
        _ = cube("Rock", (0.3, 0.3, 0.3), (0, -3, 0.15))
        for error, words, call in (
                (ValueError, "is no person", lambda: people.do("Rock", "NOD")),
                (ValueError, "no object 'Ann' in the scene", lambda: people.do("Ann", "NOD")),
                (ValueError, "unknown step 'NODD'", lambda: people.do("Anna", "NODD")),
                (ValueError, "is for nothing", lambda: people.do("Anna", "NOD", "Rock")),
                (ValueError, "needs a target: the object", lambda: people.do("Anna", "SIT", at=(0, 0, 0))),
                (ValueError, "or at", lambda: people.do("Anna", "GO")),
                (ValueError, "is a person", lambda: people.do("Anna", "PICK_UP", "Ben")),
                (ValueError, "nobody does that with themselves", lambda: people.do("Anna", "WAVE", "Anna")),
                (TypeError, "at must be a place", lambda: people.do("Anna", "GO", at=cast("Any", "there"))),
                (ValueError, "has no setting 'pase'", lambda: people.do("Anna", "GO", "Rock", settings={"pase": "RUN"})),
                (ValueError, "SAY needs a text", lambda: people.do("Anna", "SAY")),
                (ValueError, r"steps\[1\]: unknown step", lambda: people.script("Anna", [{"do": "NOD"}, {"do": "FLY"}])),
                (ValueError, "there are no steps yet", lambda: people.remove("Anna", 0)),
                (ValueError, r"lines\[0\]: unknown 'txt'", lambda: people.talk([{"person": "Anna", "txt": "Hi"}])),
                (ValueError, "Lena does not speak French", lambda: people.do(
                    "Anna", "SAY", settings={"text": "Oui", "voice": "Lena", "language": "French"}))):
            with self.subTest(words), self.assertRaisesRegex(error, words):
                call()
        self.assertEqual(people.describe("Anna")["steps"], [])
        self.assertIsNone(self.anna.animation_data)


class TalkTest(OnStage):
    def lips(self, rig: bpy.types.Object, frames: Sequence[int]) -> float:
        """How much the lips move in these frames: the most any shape changes."""
        keys = [obj.data.shape_keys for obj in rig.children_recursive
                if isinstance(obj.data, bpy.types.Mesh) and obj.data.shape_keys is not None]
        values = []
        for frame in frames:
            bpy.context.scene.frame_set(frame)
            values.append([block.value for key in keys for block in key.key_blocks if block.name in MOUTHS])
        return float(np.ptp(np.array(values), axis=0).max())

    def test_a_talk(self) -> None:
        told = people.talk([{"person": "Anna", "text": "Hello Ben, how are you today?"},
                            {"person": "Ben", "text": "Fine! And you?"}, {"person": "Anna", "text": "I am well."}])
        self.assertEqual([line["problem"] for line in told["lines"]], ["", "", ""])
        self.assertEqual([(line["person"], line["to"]) for line in told["lines"]], [("Anna", "Ben"), ("Ben", "Anna"), ("Anna", "Ben")])
        voices = {line["person"]: line["voice"] for line in told["lines"]}
        self.assertEqual(len(set(voices.values())), 2)
        frames = [line["frames"] for line in told["lines"]]
        self.assertTrue(all(a[1] <= b[0] for a, b in itertools.pairwise(frames)), frames)
        strips = lines_of(bpy.context.scene)
        self.assertEqual(len(strips), 3)
        for (_name, first, last), line in zip(strips, frames, strict=True):
            self.assertLessEqual(abs(first - line[0]) + abs(last - line[1]), 4)
        self.assertGreater(self.lips(self.anna, range(frames[0][0], frames[0][1])), 0.4)
        self.assertLess(self.lips(self.ben, range(frames[0][0], frames[0][1])), 0.05)
        # He is turned away from her, and turns his head when she speaks to him.
        before, after = (place(self.ben, "head", frame, tail=True) for frame in (1, frames[0][1]))
        self.assertGreater((before - after).length, 0.003)
        self.assertEqual(bpy.context.scene.sync_mode, 'AUDIO_SYNC')
        # Said another way it takes longer, and what comes after waits.
        longer = people.change("Anna", 0, settings={"text": "Hello Ben, how are you today, after all that rain and snow?"})
        self.assertEqual(longer["also"], ["Ben"])
        self.assertGreater(people.describe("Ben")["steps"][0]["frames"][0], frames[1][0] + 10)
        self.assertEqual(people.describe("Ben")["steps"][0]["after"], "Anna")
        # Other lines in their place.
        again = people.talk([{"person": "Ben", "text": "Goodbye."}], anew=True)
        self.assertEqual((again["people"], len(people.describe("Ben")["steps"]), len(people.describe("Anna")["steps"])), (["Ben"], 1, 2))
        for person in ("Anna", "Ben"):
            _ = people.clear(person)
        self.assertEqual(lines_of(bpy.context.scene), [])

    def test_voices(self) -> None:
        told = people.do("Anna", "SAY", settings={"text": "Good evening"})
        self.assertIsNotNone(people.voice("Anna")["voice"])
        self.assertEqual(people.voice("Anna", "otis"), {"person": "Anna", "voice": "Otis", "also": []})
        self.assertEqual(people.describe("Anna")["steps"][0]["problem"], "")
        self.assertEqual(told["steps"][0]["settings"]["voice"], "AUTO")
        with self.assertRaisesRegex(ValueError, "unknown voice"):
            _ = people.voice("Anna", "Nobody")

    def test_without_a_speaker(self) -> None:
        self.no_speaker()
        told = people.talk([{"person": "Anna", "text": "Can you hear me?"}])
        line = told["lines"][0]
        self.assertIn("there is no sound to it", line["problem"])
        self.assertGreater(line["frames"][1] - line["frames"][0], 10)
        self.assertGreater(self.lips(self.anna, range(*line["frames"])), 0.4)  # the lips move all the same
        self.assertEqual(lines_of(bpy.context.scene), [])

    def test_a_recording(self) -> None:
        path = self.recording(2.0)
        told = _fine(people.do("Anna", "SAY", "Ben", settings={"sound": str(path)}))
        first, last = told["steps"][0]["frames"]
        self.assertAlmostEqual((last - first) / bpy.context.scene.render.fps, 2.4, delta=0.15)
        self.assertEqual(len(lines_of(bpy.context.scene)), 1)
        self.assertGreater(self.lips(self.anna, range(first, last)), 0.2)
        path.unlink()  # the file has it
        _ = _fine(people.do("Anna", "NOD"))
        gone = people.do("Anna", "SAY", settings={"sound": str(self.root / "never.wav")})
        self.assertIn("cannot be read", gone["steps"][2]["problem"])


class HomeTest(OnStage):
    def test_at_home(self) -> None:
        """In furnished rooms: through closed doors to the sofa."""
        home = interior.make_home("MODERN", doors_open=0.0)
        bpy.context.scene.collection.children.link(home)
        for obj in (bpy.data.objects["Floor"], self.ben):
            obj.location.x += 100.0
        self.anna.location = (-4.5, 0.1, 0.0)
        bpy.context.view_layer.update()
        sofa = next(obj for obj in home.all_objects if "Sofa" in obj.name)
        told = _fine(people.do("Anna", "SIT", sofa))
        self.assertLess(place(self.anna, "hips", told["end"]).z, 0.75)
        self.assertLess((place(self.anna, "hips", told["end"]) - sofa.matrix_world.translation).to_2d().length, 1.2)

    def test_every_seat_of_a_living_room(self) -> None:
        self.ben.location.x = 100.0
        sizes = ((0.0, 0.0), (6.0, 5.0), (5.0, 4.0), (4.2, 3.8))
        for seed, (width, depth) in enumerate(sizes, 3):
            made = create.make('ROOM', {'kind': 'LIVING_ROOM', 'width': width, 'depth': depth, 'seed': seed})
            room = bpy.data.objects[made["object"]]
            door = next(obj for obj in room.children if obj.name.startswith("Door"))
            into = -door.matrix_world.translation
            into.z = 0.0
            self.anna.location = door.matrix_world.translation + 0.9 * into.normalized()
            self.anna.location.z = 0.0
            bpy.context.view_layer.update()
            seats = [obj for obj in room.children if obj.name.split(".")[0] in ("Sofa", "Armchair")]
            self.assertTrue(any("Sofa" in obj.name for obj in seats))
            for seat in seats:
                with self.subTest(seat.name, seed=seed):
                    _ = _fine(people.script("Anna", [{"do": "SIT", "target": seat}]))
            _ = people.clear("Anna")
            for obj in [*room.children_recursive, room]:
                bpy.data.objects.remove(obj)

    def test_a_film(self) -> None:
        _ = people.do("Anna", "WAVE", "Ben")
        path = self.root / "film.png"
        told = people.film(str(path), "Anna", count=1, size=64, samples=1)
        self.assertEqual((told["people"], len(told["frames"])), (["Anna"], 1))
        image = bpy.data.images.load(str(path))
        self.assertGreaterEqual(max(image.size), 64)
        self.assertEqual(bpy.context.scene.camera, None)
        with self.assertRaisesRegex(ValueError, "they do nothing yet"):
            _ = people.film(str(path), "Ben")


if __name__ == "__main__":
    sys.argv = [__file__, *(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])]
    unittest.main()
