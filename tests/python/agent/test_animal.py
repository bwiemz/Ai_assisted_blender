# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# pyright: reportPrivateUsage=false
# The add-on's operators and properties, and many of an object's, are not in the stubs as they are:
# pyright: reportAttributeAccessIssue=false, reportOptionalMemberAccess=false, reportOptionalSubscript=false
# pyright: reportArgumentType=false, reportOperatorIssue=false, reportCallIssue=false, reportIndexIssue=false

"""
``agent.animal``: six kinds of body, their joints found whatever way they stand, a skeleton that rests as the mesh
was, gaits whose feet neither slide nor sink; and the Create entry, the panel and the agents' tool for them.
"""

import math
import unittest
from dataclasses import replace
from typing import Any, override
from unittest import mock

import bpy
import numpy as np
import numpy.typing as npt
from agent import _mcp, animal, create, filmstrip
from agent.animal.body import standing
from agent.animal.find import error
from agent.animal.gait import _FEET
from agent.animal.rig import LEGS
from mathutils import Matrix, Vector

Floats = npt.NDArray[np.float64]


def positions(obj: bpy.types.Object, *, evaluated: bool = False) -> Floats:
    """A mesh's vertices in the world."""
    owner = obj.evaluated_get(bpy.context.evaluated_depsgraph_get()) if evaluated else obj
    mesh = owner.data
    co = np.empty(3 * len(mesh.vertices), dtype=np.float32)
    mesh.vertices.foreach_get("co", co)
    world = np.array(owner.matrix_world)
    return co.reshape(-1, 3).astype(np.float64) @ world[:3, :3].T + world[:3, 3]


def rigged(kind: str, **options: Any) -> tuple[bpy.types.Object, bpy.types.Object, dict[str, Any]]:
    """A kind's body with its skeleton: the mesh, the armature, and what ``rig`` told."""
    mesh = animal.body(kind)
    told = animal.rig(mesh, kind, **options)
    return mesh, bpy.data.objects[told["armature"]], told


class Clean(unittest.TestCase):
    @override
    def setUp(self) -> None:
        _ = bpy.ops.wm.read_homefile(use_empty=True, use_factory_startup=True)


class BodyTest(Clean):
    def test_every_kind_is_one_closed_skin_the_same_on_both_sides(self) -> None:
        for kind, built in animal.KINDS.items():
            with self.subTest(kind=kind):
                obj = animal.body(kind, height=2.0, detail=60)
                mesh = obj.data
                co = positions(obj)
                self.assertTrue(all(len(p.vertices) == 4 for p in mesh.polygons))
                self.assertEqual(2 * len(mesh.edges), len(mesh.loops))  # every edge between two faces
                self.assertAlmostEqual(float(co[:, 2].min()), 0.0, delta=1e-3)
                np.testing.assert_allclose(co[:, 0].max(), -co[:, 0].min(), atol=1e-4)
                # Its nose is to the front, and it is as high as asked at the shoulders.
                self.assertGreater(-float(co[:, 1].min()), 1.85 * built.head[-1][0])
                back = co[(np.abs(co[:, 0]) < 0.05) & (np.abs(co[:, 1] - 0.16) < 0.1), 2].max()
                self.assertAlmostEqual(float(back), 2.0, delta=0.02)

    def test_colour_and_refusals(self) -> None:
        plain, blue = animal.body("CAT", detail=40), animal.body("CAT", detail=40, colour=(0.1, 0.2, 0.7), name="Blue")
        self.assertEqual(blue.name, "Blue")
        shades = []
        for obj in (plain, blue):
            layer: Any = obj.data.attributes["coat"]
            colour = np.empty(4 * len(obj.data.vertices), dtype=np.float32)
            layer.data.foreach_get("color", colour)
            shades.append(colour.reshape(-1, 4)[:, :3].mean(axis=0))
        self.assertGreater(shades[0][0], shades[0][2])
        self.assertGreater(shades[1][2], 2.0 * shades[1][0])
        for call, words in ((lambda: animal.body("DOGE"), "DOG"), (lambda: animal.body(height=0.0), "height"),
                            (lambda: animal.body(detail=10), "detail"), (lambda: animal.body(colour=(2, 0, 0)), "colour")):
            with self.assertRaisesRegex(ValueError, words):
                _ = call()


class FindTest(Clean):
    def test_joints_are_found_whatever_way_it_stands(self) -> None:
        for kind, built in animal.KINDS.items():
            obj = animal.body(kind)
            true = standing(built, obj.data["agent_scale"])
            for turn, size, told in ((0.0, 1.0, kind), (200.0, 3.0, None)):
                with self.subTest(kind=kind, turn=turn):
                    obj.matrix_world = (Matrix.Translation((3.0, -2.0, 1.0)) @ Matrix.Rotation(math.radians(turn), 4, 'Z')
                                        @ Matrix.Scale(size, 4))
                    bpy.context.view_layer.update()
                    found = animal.find(obj, told)
                    off = error(found, {name: obj.matrix_world @ Vector(place) for name, place in true.items()})
                    self.assertGreater(len(off), 30)
                    tall = built.height * size
                    self.assertLess(float(np.mean(list(off.values()))) / tall, 0.07)
                    if told is not None:
                        self.assertLess(max(off.values()) / tall, 0.12, max(off, key=lambda name: off[name]))
                    self.assertGreater((found["shoulder_l"] - found["shoulder_r"]).dot(
                        obj.matrix_world.to_3x3() @ Vector((1.0, 0.0, 0.0))), 0.0)  # left is left

    def test_long_tails_are_found_and_the_way_can_be_told(self) -> None:
        for kind in ("DOG", "CAT", "HORSE", "COW"):
            with self.subTest(kind=kind):
                self.assertIn("tail_4", animal.find(animal.body(kind), kind))
        cat = animal.body("CAT")
        for forward in (None, (0, -1, 0), (0, 1, 0)):
            found = animal.find(cat, "CAT", forward=forward)
            ahead = found["fore_ball_l"] - found["hind_ball_l"]
            self.assertEqual(ahead.y > 0.0, forward == (0, 1, 0))

    def test_a_tail_that_hangs_to_one_side(self) -> None:
        """A model made from a picture seldom has its tail straight behind it."""
        dog = animal.KINDS["DOG"]
        tail = ((-1.08, 0.87, 0.045), (-1.14, 0.79, 0.036), *((-1.16, z, 0.03) for z in (0.7, 0.6, 0.5, 0.4, 0.3)))
        with mock.patch.dict(animal.KINDS, {"DOG": replace(dog, tail=tail)}):
            obj = animal.body("DOG", detail=60)
        co = positions(obj) / dog.height
        hangs = (co[:, 1] > 1.03) & (np.abs(co[:, 0]) < 0.07)
        for side in (0.0, 0.1, 0.18, 0.25, -0.1, -0.25):
            with self.subTest(side=side):
                swung = co.copy()
                swung[hangs, 0] += side * np.clip((0.87 - co[hangs, 2]) / 0.57, 0.0, 1.2) ** 1.3
                obj.data.vertices.foreach_set("co", (swung * dog.height).ravel())
                obj.data.update()
                found = animal.find(obj, "DOG")
                self.assertIn("tail_4", found)
                tip = Vector((1.1 * side, 1.09, 0.27)) * dog.height
                self.assertLess((found["tail_4"] - tip).length, 0.12 * dog.height)
        self.assertTrue(animal.rig(obj, "DOG", bind=False)["tail"])

    def test_what_does_not_stand_on_four_feet_is_refused(self) -> None:
        _ = bpy.ops.mesh.primitive_uv_sphere_add()
        ball = bpy.context.object
        with self.assertRaisesRegex(ValueError, "four"):
            _ = animal.find(ball)
        with self.assertRaisesRegex(ValueError, "HORSE"):
            _ = animal.find(animal.body("HORSE"), "HORSES")
        with self.assertRaisesRegex(ValueError, "forward"):
            _ = animal.find(animal.body("HORSE"), forward=(0, 0, 1))
        with self.assertRaises(TypeError):
            _ = animal.find("Horse")


class RigTest(Clean):
    def test_it_rests_as_it_was_and_every_vertex_is_bound(self) -> None:
        for kind in ("DOG", "HORSE", "BEAR"):
            with self.subTest(kind=kind):
                mesh, armature, told = rigged(kind)
                self.assertEqual(told["kind"], kind)
                self.assertEqual(told["bound"]["unreached_vertices"], 0)
                self.assertEqual(told["bound"]["outside_bones"], [])
                tall = animal.KINDS[kind].height
                np.testing.assert_allclose(positions(mesh, evaluated=True), positions(mesh), atol=2e-3 * tall)
                self.assertTrue(all(v.groups for v in mesh.data.vertices))
                self.assertLessEqual(set(told["controls"]), {b.name for b in armature.pose.bones})
                self.assertTrue(told["tail"])

    def test_controls_move_what_they_should(self) -> None:
        mesh, armature, _ = rigged("DOG")
        bones = armature.pose.bones
        before = {b.name: b.matrix.translation.copy() for b in bones}
        # A foot goes where its control goes; the other feet stay.
        bones["ctrl_fore_foot_l"].matrix = Matrix.Translation((0.0, -0.12, 0.1)) @ bones["ctrl_fore_foot_l"].matrix
        bpy.context.view_layer.update()
        self.assertLess((bones["fore_toes_l"].matrix.translation - before["fore_toes_l"] - Vector((0.0, -0.12, 0.1))).length, 1e-3)
        for other in ("fore_toes_r", "hind_toes_l", "hind_toes_r", "spine_02"):
            self.assertLess((bones[other].matrix.translation - before[other]).length, 1e-4)
        self.assertGreater((bones["forearm_l"].matrix.translation - before["forearm_l"]).length, 0.01)
        bones["ctrl_fore_foot_l"].matrix_basis = Matrix.Identity(4)
        # The body goes down and its feet stay on the ground, knees and elbows bending the way they do.
        bones["body"].matrix = Matrix.Translation((0.0, 0.0, -0.08)) @ bones["body"].matrix
        bpy.context.view_layer.update()
        for foot in _FEET:
            toes = LEGS[foot][4]
            self.assertLess((bones[toes].matrix.translation - before[toes]).length, 1e-3)
        self.assertLess(bones["shank_l"].matrix.translation.y, before["shank_l"].y)  # the stifle forward (-Y)
        self.assertGreater(bones["forearm_l"].matrix.translation.y, before["forearm_l"].y + 0.0)  # the elbow back
        self.assertLess(positions(mesh, evaluated=True)[:, 2].max(), positions(mesh)[:, 2].max() - 0.07)

    def test_joints_given_are_used_and_a_rig_is_made_again_in_place(self) -> None:
        mesh, armature, told = rigged("CAT")
        nose = Vector(told["joints"]["nose"]) + Vector((0.0, -0.01, 0.02))
        again = animal.rig(mesh, "CAT", joints={"nose": nose}, name=armature.name, bind=False)
        self.assertEqual(again["armature"], armature.name)
        self.assertIsNone(again["bound"])
        self.assertLess((armature.matrix_world @ armature.data.bones["head"].tail_local - nose).length, 1e-4)
        with self.assertRaisesRegex(ValueError, "wing"):
            _ = animal.rig(mesh, "CAT", joints={"wing": (0, 0, 0)})


class GaitTest(Clean):
    def _played(self, armature: bpy.types.Object, frames: range) -> dict[str, Floats]:
        """Where the ends of its toes, and its root, are at each frame, in the world."""
        scene = bpy.context.scene
        bones = armature.pose.bones
        tips: list[list[list[float]]] = []
        roots: list[list[float]] = []
        reached: list[float] = []
        for frame in frames:
            scene.frame_set(frame)
            tips.append([list(armature.matrix_world @ bones[LEGS[foot][4]].tail) for foot in _FEET])
            roots.append(list(armature.matrix_world @ bones["root"].head))
            reached.append(max((bones[LEGS[foot][4]].head - bones[f"ctrl_{foot[:4]}_foot_{foot[-1]}"].head).length for foot in _FEET))
        return {"tips": np.array(tips), "root": np.array(roots), "reached": np.array(reached)}

    def test_no_foot_slides_or_sinks_and_every_leg_reaches(self) -> None:
        for kind in ("DOG", "CAT", "DEER"):
            _mesh, armature, _told = rigged(kind, bind=False)
            tall = animal.KINDS[kind].height
            rest = np.array([armature.data.bones[LEGS[foot][4]].tail_local[2] for foot in _FEET])
            for name, model in animal.GAITS.items():
                with self.subTest(kind=kind, gait=name):
                    action = animal.gait(armature, name, in_place=False)
                    count = round(action.frame_range[1]) - 1
                    played = self._played(armature, range(1, count + 2))
                    tips = played["tips"]
                    self.assertLess(float(played["reached"].max()) / tall, 2e-3)
                    self.assertGreater(float((tips[..., 2] - rest).min()) / tall, -2e-3)
                    for i, lands in enumerate(model.down):
                        for k in range(count):
                            at, after = ((j / count - lands) % 1.0 for j in (k, k + 1))
                            if at < after < model.duty:
                                self.assertLess(float(np.linalg.norm(tips[k + 1, i] - tips[k, i])) / tall, 1e-3)
                    # A stride on, it is as it was.
                    gone = played["root"][-1] - played["root"][0]
                    np.testing.assert_allclose(tips[-1] - tips[0], np.broadcast_to(gone, (4, 3)), atol=1e-4)
                    fps = bpy.context.scene.render.fps
                    self.assertAlmostEqual(-float(gone[1]) * fps / count, action["agent_speed"], places=3)

    def test_every_kind_moves_without_a_jolt(self) -> None:
        bpy.context.scene.render.fps = 60
        for kind in animal.KINDS:
            made = animal.rig(animal.body(kind, detail=60))
            self.assertEqual(made["kind"], kind)
            for gait in ("WALK", "GALLOP"):
                _ = animal.gait(bpy.data.objects[made["armature"]], gait)
                seen = filmstrip.measure(made["armature"])
                self.assertEqual([problem["says"] for problem in seen["problems"]], [], f"{kind} {gait}")
                self.assertTrue(seen["in_place"])

    def test_a_kind_is_told_from_its_legs(self) -> None:
        for kind in ("DOG", "HORSE", "COW", "DEER", "BEAR"):
            body = animal.body(kind, detail=60)
            del body.data["agent_kind"]  # as any model comes
            self.assertEqual(animal.rig(body)["kind"], kind)

    def test_it_goes_on_for_ever(self) -> None:
        _mesh, armature, _told = rigged("HORSE", bind=False)
        action = animal.gait(armature, "WALK", in_place=False)
        count = round(action.frame_range[1]) - 1
        played = self._played(armature, range(1, 3 * count + 2, count))
        steps = np.diff(played["root"], axis=0)
        np.testing.assert_allclose(steps, np.broadcast_to(steps[0], steps.shape), atol=1e-4)
        self.assertGreater(-float(steps[0, 1]), 1.0)
        # In its place, it stays; and nothing of the walk before stays with it.
        _ = animal.gait(armature, "TROT")
        self.assertLess(float(np.ptp(self._played(armature, range(1, 40, 6))["root"], axis=0).max()), 1e-6)
        stand = animal.gait(armature, "STAND")
        self.assertEqual(stand["agent_speed"], 0.0)
        rest = np.array([armature.matrix_world @ armature.data.bones[LEGS[foot][4]].tail_local for foot in _FEET])
        tips = self._played(armature, range(1, 90, 11))["tips"]
        np.testing.assert_allclose(tips, np.broadcast_to(rest, tips.shape), atol=2e-3)

    def test_speed_stride_and_frames_make_each_other(self) -> None:
        _mesh, armature, _told = rigged("DOG", bind=False)
        fps = bpy.context.scene.render.fps
        self.assertAlmostEqual(animal.gait(armature, "WALK", speed=0.7)["agent_speed"], 0.7, places=4)
        made = animal.gait(armature, "TROT", stride=0.9, frames=12)
        self.assertEqual(round(made.frame_range[1]) - 1, 12)
        self.assertAlmostEqual(made["agent_speed"], 0.9 * fps / 12, places=4)
        # Small animals take quicker steps than large ones, and faster ones longer.
        slow, quick = (animal.gait(armature, "WALK", speed=v) for v in (0.6, 1.2))
        self.assertGreater(slow.frame_range[1], quick.frame_range[1])
        self.assertGreater(1.2 * quick.frame_range[1], 0.6 * slow.frame_range[1])
        for options, words in (({"gait": "AMBLE"}, "GALLOP"), ({"speed": -1.0}, "speed"), ({"stride": 9.0, "frames": 20}, "too long"),
                               ({"speed": 1.0, "stride": 1.0, "frames": 20}, "two"), ({"gait": "STAND", "speed": 1.0}, "standing"),
                               ({"frames": 3}, "frames"), ({"lift": 9.0}, "lift")):
            with self.assertRaisesRegex(ValueError, words):
                _ = animal.gait(armature, **options)

    def test_only_its_own_rigs(self) -> None:
        plain = bpy.data.objects.new("Plain", bpy.data.armatures.new("Plain"))
        bpy.context.collection.objects.link(plain)
        bpy.context.view_layer.update()
        with self.assertRaisesRegex(ValueError, "animal.rig"):
            _ = animal.gait(plain)
        with self.assertRaises(TypeError):
            _ = animal.gait(animal.body("DOG", detail=40))


class ToolsTest(Clean):
    def test_create_makes_one_that_moves(self) -> None:
        made = create.make("ANIMAL", {"kind": "DEER", "size": 2.0, "gait": "TROT"}, at=(4.0, 1.0, 0.0), name="Hart")
        skin = bpy.data.objects[made["object"]]
        armature = skin.parent
        self.assertEqual(skin.name, "Hart")
        self.assertEqual(tuple(armature.location), (4.0, 1.0, 0.0))
        self.assertAlmostEqual(float(positions(skin)[:, 2].max()), 2.0 * 1.45, delta=0.1)
        self.assertEqual(armature.animation_data.action.name, "Trot")
        still = bpy.data.objects[create.make("ANIMAL", {"gait": "STILL", "natural": False, "colour": (0.8, 0.8, 0.8)})["object"]]
        self.assertIsNone(still.parent.animation_data)
        with self.assertRaisesRegex(ValueError, "made once"):
            _ = create.change(skin, {"size": 1.0})

    def test_the_tool_makes_rigs_and_moves(self) -> None:
        new = _mcp.animal("COW", {"at": [2.0, 0.0, 0.0], "height": 1.0}, {"gait": "WALK"})
        self.assertEqual(bpy.data.objects[new["armature"]].location[0], 2.0)
        self.assertGreater(new["speed"], 0.5)
        self.assertEqual(new["unreached_vertices"], 0)
        # By its mesh or its armature: another gait, the same skeleton.
        for name in (new["mesh"], new["armature"]):
            again = _mcp.animal(None, {"name": name}, {"gait": "CANTER"})
            self.assertEqual(again["armature"], new["armature"])
            self.assertGreater(again["speed"], new["speed"])
        dog = animal.body("DOG", name="Rex")
        told = _mcp.animal(None, {"name": "Rex"}, {})
        self.assertEqual(told["mesh"], dog.name)
        self.assertNotIn("action", told)
        with self.assertRaisesRegex(ValueError, "Nobody"):
            _ = _mcp.animal(None, {"name": "Nobody"}, {})
        with self.assertRaisesRegex(ValueError, "height"):
            _ = _mcp.animal(None, {"name": animal.body("DOG").name, "height": 1.0}, {})

    def test_the_panel(self) -> None:
        _ = bpy.ops.preferences.addon_enable(module="agent_bridge")
        try:
            given = bpy.context.scene.agent_animal
            horse = animal.body("HORSE")
            bpy.context.view_layer.objects.active = horse
            horse.select_set(True)
            self.assertFalse(bpy.ops.agent_bridge.animal_gait.poll())
            self.assertEqual(bpy.ops.agent_bridge.animal_rig(), {'FINISHED'})
            given.travels, given.speed = True, 4.0
            self.assertEqual(bpy.ops.agent_bridge.animal_gait(gait="CANTER"), {'FINISHED'})
            armature = horse.parent
            self.assertAlmostEqual(armature.animation_data.action["agent_speed"], 4.0, places=3)
            self.assertFalse(bpy.context.scene.use_preview_range)
            given.travels = False
            self.assertEqual(bpy.ops.agent_bridge.animal_gait(gait="STAND"), {'FINISHED'})
            self.assertEqual(bpy.context.scene.frame_preview_end, 96)
            self.assertEqual(bpy.ops.agent_bridge.animal_pose(), {'FINISHED'})
            self.assertEqual(armature.mode, 'POSE')
            _ = bpy.ops.object.mode_set(mode='OBJECT')
        finally:
            _ = bpy.ops.preferences.addon_disable(module="agent_bridge")


if __name__ == "__main__":
    import sys
    sys.argv = [__file__, *(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])]
    unittest.main()
