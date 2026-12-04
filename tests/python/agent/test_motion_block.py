# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# pyright: reportUninitializedInstanceVariable=false

"""``agent.motion`` poses and blocking: pose assets, mirrored poses, and keyed poses with
anticipation, overshoot and holds."""

import math
import unittest
from itertools import pairwise
from typing import Any, override

import bpy
from agent import motion
from mathutils import Euler, Matrix, Quaternion, Vector
from mocap_rigs import Body, armature_bones, build, mixamo, pose_bone, ue

MIRROR = Matrix.Diagonal((-1.0, 1.0, 1.0, 1.0))


def rig(roll: float = 0.0) -> tuple[bpy.types.Object, Body]:
    body = Body(arm_angle=45.0, roll=roll)
    return build("Rig", ue, body), body


def turn(obj: bpy.types.Object, name: str, axis: tuple[float, float, float], degrees: float) -> None:
    """Pose bone ``name`` turned ``degrees`` about ``axis`` (armature axes, about its head) from rest."""
    bone = pose_bone(obj, name)
    rest = bone.bone.matrix_local.to_quaternion()
    bone.rotation_quaternion = rest.inverted() @ Quaternion(axis, math.radians(degrees)) @ rest


def reset(obj: bpy.types.Object) -> None:
    pose = obj.pose
    assert pose is not None
    for bone in pose.bones:
        bone.location = (0.0, 0.0, 0.0)
        bone.rotation_quaternion = (1.0, 0.0, 0.0, 0.0)
        bone.scale = (1.0, 1.0, 1.0)


def rotations(obj: bpy.types.Object) -> dict[str, Quaternion]:
    pose = obj.pose
    assert pose is not None
    return {bone.name: bone.rotation_quaternion.copy() for bone in pose.bones}


def angle_between(a: Quaternion, b: Quaternion) -> float:
    if a.dot(b) < 0.0:
        b = Quaternion((-b.w, -b.x, -b.y, -b.z))
    return a.rotation_difference(b).angle


def world_head(obj: bpy.types.Object, name: str, frame: float | None = None) -> Vector:
    if frame is not None:
        bpy.context.scene.frame_set(int(frame), subframe=frame - int(frame))
    bpy.context.view_layer.update()
    return obj.matrix_world @ pose_bone(obj, name).head


def raise_arm(obj: bpy.types.Object, body: Body, degrees: float) -> None:
    turn(obj, body.slots["upperarm_l"][0], (0.0, 1.0, 0.0), -degrees)  # up from the A-pose, to the left side


class PoseTest(unittest.TestCase):
    @override
    def setUp(self) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)

    def test_save_apply_pose_round_trip(self) -> None:
        obj, body = rig()
        raise_arm(obj, body, 40.0)
        turn(obj, body.slots["spine"][0], (1.0, 0.0, 0.0), 12.0)
        pose_bone(obj, body.slots["hips"][0]).location = (0.0, 0.05, -0.02)
        saved = rotations(obj)
        hips = pose_bone(obj, body.slots["hips"][0]).location.copy()
        action = motion.save_pose(obj, "Wave")
        self.assertIsNotNone(action.asset_data)
        frames = {round(key.co.x, 6) for layer in action.layers for strip in layer.strips
                  for bag in strip.channelbags  # pyright: ignore[reportAttributeAccessIssue] (a keyframe strip's; the stubs type the base)
                  for curve in bag.fcurves for key in curve.keyframe_points}
        self.assertEqual(len(frames), 1, "one frame")
        reset(obj)
        motion.apply_pose(obj, "Wave")
        for name, rotation in rotations(obj).items():
            self.assertLess(angle_between(rotation, saved[name]), 1e-5, name)
        self.assertLess((pose_bone(obj, body.slots["hips"][0]).location - hips).length, 1e-6)
        read = motion.pose(obj, action)
        self.assertEqual(set(read), {b.name for b in armature_bones(obj)})
        self.assertEqual(set(read[body.slots["hips"][0]]), {"location", "rotation", "scale"})
        # Half way, and only some bones.
        reset(obj)
        arm = body.slots["upperarm_l"][0]
        motion.apply_pose(obj, action, weight=0.5, bones=[arm])
        half = Quaternion().slerp(saved[arm], 0.5)
        self.assertLess(angle_between(rotations(obj)[arm], half), 1e-5)
        self.assertLess(angle_between(rotations(obj)[body.slots["spine"][0]], Quaternion()), 1e-9)

    def test_partial_pose(self) -> None:
        obj, body = rig()
        arm = body.slots["upperarm_l"][0]
        raise_arm(obj, body, 30.0)
        action = motion.save_pose(obj, "Arm", bones=[arm], asset=False)
        self.assertIsNone(action.asset_data)
        self.assertEqual(set(motion.pose(obj, action)), {arm})

    def test_mirror_pose(self) -> None:
        # Bone rolls alternate in sign, so the two sides' local axes differ: mirroring must be in
        # armature space, not a swap of channel values.
        obj, body = rig(roll=0.3)
        raise_arm(obj, body, 50.0)
        turn(obj, body.slots["forearm_l"][0], (0.0, 0.0, 1.0), 30.0)
        turn(obj, body.slots["thigh_l"][0], (1.0, 0.0, 0.0), -20.0)
        turn(obj, body.slots["spine"][0], (0.0, 0.0, 1.0), 15.0)
        bpy.context.view_layer.update()
        before = {b.name: (obj.matrix_world @ b.head, obj.matrix_world @ b.tail) for b in obj.pose.bones}  # pyright: ignore[reportOptionalMemberAccess]
        action = motion.save_pose(obj, "Left")
        reset(obj)
        motion.apply_pose(obj, action, mirror=True)
        bpy.context.view_layer.update()
        for slot in ("upperarm", "forearm", "hand", "thigh", "calf", "foot"):
            left, right = body.slots[f"{slot}_l"][0], body.slots[f"{slot}_r"][0]
            for k in range(2):
                mirrored = MIRROR @ before[left][k]
                got = obj.matrix_world @ (pose_bone(obj, right).head if k == 0 else pose_bone(obj, right).tail)
                self.assertLess((got - mirrored).length, 1e-4, f"{right} {k}")
        # The middle mirrors onto itself: the spine turns the other way about Z.
        spine = body.slots["spine"][-1]
        got = obj.matrix_world @ pose_bone(obj, spine).tail
        self.assertLess((got - MIRROR @ before[spine][1]).length, 1e-4)

    def test_mirror_by_names_without_a_humanoid(self) -> None:
        data = bpy.data.armatures.new("Tail")
        obj = bpy.data.objects.new("Tail", data)
        bpy.context.collection.objects.link(obj)
        bpy.context.view_layer.objects.active = obj
        bpy.ops.object.mode_set(mode='EDIT')
        for name, x in (("ear.L", 0.1), ("ear.R", -0.1), ("LeftWing", 0.3), ("RightWing", -0.3)):
            bone = data.edit_bones.new(name)
            bone.head, bone.tail = (x, 0.0, 1.0), (x * 1.5, 0.0, 1.2)
        bpy.ops.object.mode_set(mode='OBJECT')
        turn(obj, "ear.L", (0.0, 1.0, 0.0), 20.0)
        turn(obj, "LeftWing", (1.0, 0.0, 0.0), 30.0)
        bpy.context.view_layer.update()
        left_ear, left_wing = (obj.matrix_world @ pose_bone(obj, n).tail for n in ("ear.L", "LeftWing"))
        action = motion.save_pose(obj, "Ears")
        reset(obj)
        motion.apply_pose(obj, action, mirror=True)
        bpy.context.view_layer.update()
        self.assertLess((obj.matrix_world @ pose_bone(obj, "ear.R").tail - MIRROR @ left_ear).length, 1e-4)
        self.assertLess((obj.matrix_world @ pose_bone(obj, "RightWing").tail - MIRROR @ left_wing).length, 1e-4)

    def test_bad_arguments_name_themselves(self) -> None:
        obj, _body = rig()
        with self.assertRaisesRegex(ValueError, "'Nope'"):
            motion.apply_pose(obj, "Nope")
        with self.assertRaisesRegex(TypeError, "weight"):
            motion.apply_pose(obj, {}, weight="1")  # pyright: ignore[reportArgumentType]
        with self.assertRaisesRegex(TypeError, "asset"):
            motion.save_pose(obj, "Flag", asset="no")  # pyright: ignore[reportArgumentType]
        self.assertNotIn("Flag", bpy.data.actions)
        with self.assertRaisesRegex(ValueError, "weight"):
            motion.apply_pose(obj, {}, weight=math.nan)
        with self.assertRaisesRegex(ValueError, "weight"):
            motion.apply_pose(obj, {}, weight=10**400)  # an int past the float range
        with self.assertRaisesRegex(ValueError, "location.*an int of 401 digits"):
            motion.apply_pose(obj, {"pelvis": {"location": (10**400, 0, 0)}})
        with self.assertRaisesRegex(ValueError, "'nope'"):
            motion.apply_pose(obj, {"nope": {"rotation": (1, 0, 0, 0)}})
        with self.assertRaisesRegex(ValueError, "'nope'"):
            motion.save_pose(obj, "X", bones=["nope"])
        with self.assertRaisesRegex(TypeError, "armature"):
            motion.save_pose(bpy.data.objects.new("Empty", None), "X")
        actions = len(bpy.data.actions)
        with self.assertRaisesRegex(ValueError, "name"):
            motion.save_pose(obj, "")
        self.assertEqual(len(bpy.data.actions), actions)
        # Another rig's pose keys none of these bones: said, not silently nothing.
        other = build("Other", mixamo, Body())
        theirs = motion.save_pose(other, "Theirs")
        with self.assertRaisesRegex(ValueError, "'Theirs'"):
            motion.apply_pose(obj, theirs)


class BlockTest(unittest.TestCase):
    obj: bpy.types.Object
    body: Body
    poses: dict[str, dict[str, Any]]

    @override
    def setUp(self) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.context.scene.render.fps = 24
        self.obj, self.body = rig()
        self.poses = {}
        for label, degrees in (("down", 0.0), ("side", 45.0), ("up", 90.0)):
            reset(self.obj)
            raise_arm(self.obj, self.body, degrees)
            self.poses[label] = motion.pose(self.obj, motion.save_pose(self.obj, label, bones=[self.arm]))
        reset(self.obj)

    @property
    def arm(self) -> str:
        return self.body.slots["upperarm_l"][0]

    @property
    def hand(self) -> str:
        return self.body.slots["hand_l"][0]

    def arm_at(self, frame: float) -> Quaternion:
        bpy.context.scene.frame_set(int(frame), subframe=frame - int(frame))
        return pose_bone(self.obj, self.arm).rotation_quaternion.copy()

    def wanted(self, label: str) -> Quaternion:
        return Quaternion(self.poses[label][self.arm]["rotation"])

    def test_block_hits_keys(self) -> None:
        action = motion.block(self.obj, [{"frame": 1, "pose": "down"}, {"frame": 12, "pose": "side"},
                                         {"frame": 24, "pose": self.poses["up"]}], name="Raise")
        self.assertEqual(self.obj.animation_data.action, action)  # pyright: ignore[reportOptionalMemberAccess]
        for frame, label in ((1, "down"), (12, "side"), (24, "up")):
            self.assertLess(angle_between(self.arm_at(frame), self.wanted(label)), 1e-4, frame)
        # Eased (the default): it leaves a key slowly, so a frame after the first moves less than
        # the middle frame does.
        step_start = angle_between(self.arm_at(2), self.arm_at(1))
        step_middle = angle_between(self.arm_at(7), self.arm_at(6))
        self.assertLess(step_start, 0.5 * step_middle)
        linear = motion.block(self.obj, [{"frame": 1, "pose": "down"}, {"frame": 13, "pose": "up", "ease": "LINEAR"}],
                              name="Linear")
        self.assertEqual(self.obj.animation_data.action, linear)  # pyright: ignore[reportOptionalMemberAccess]
        steps = [angle_between(self.arm_at(f + 1), self.arm_at(f)) for f in range(1, 13)]
        self.assertGreater(min(steps), 0.75 * max(steps), "about even steps (quaternions keyed linearly)")
        stepped = motion.block(self.obj, [{"frame": 1, "pose": "down"}, {"frame": 13, "pose": "up"}], name="Stepped",
                               interpolation="CONSTANT")
        self.assertEqual(self.obj.animation_data.action, stepped)  # pyright: ignore[reportOptionalMemberAccess]
        self.assertLess(angle_between(self.arm_at(12), self.wanted("down")), 1e-6)

    def test_axis_angle_turns_through(self) -> None:
        pose_bone(self.obj, self.arm).rotation_mode = 'AXIS_ANGLE'
        # +20 then -20 degrees about the bone's Z: written as axis-angle the axis flips, which,
        # interpolated channel by channel, would hold 20 degrees and snap to -20.
        motion.block(self.obj, [{"frame": 1, "pose": {self.arm: {"rotation": (math.radians(20.0), 0.0, 0.0, 1.0)}}},
                                {"frame": 11, "pose": {self.arm: {"rotation": (math.radians(-20.0), 0.0, 0.0, 1.0)}}}],
                     name="Twist")
        turns: list[float] = []
        for frame in range(1, 12):
            bpy.context.scene.frame_set(frame)
            stored = [0.0] * 4
            pose_bone(self.obj, self.arm).rotation_axis_angle.foreach_get(stored)
            angle, axis = stored[0], Vector(stored[1:])
            q = Quaternion(axis.normalized(), angle) if axis.length > 1e-9 else Quaternion()
            turns.append(math.degrees(q.to_euler().z))
        self.assertAlmostEqual(turns[0], 20.0, places=3)
        self.assertAlmostEqual(turns[-1], -20.0, places=3)
        for frame in range(3, 10):
            self.assertLess(abs(turns[frame - 1]), 19.0, (frame, turns))
        self.assertTrue(all(b <= a + 1e-6 for a, b in pairwise(turns)), turns)

    def test_euler_bone_on_a_rolled_rig_turns_the_short_way(self) -> None:
        # Keyed 170 then -170 degrees about Z, an Euler bone goes 20 degrees through 180, not 340
        # back through 0; the rig's rolled bones change nothing.
        bpy.ops.wm.read_factory_settings(use_empty=True)
        obj, body = rig(roll=0.3)
        arm = body.slots["upperarm_l"][0]
        bone = pose_bone(obj, arm)
        bone.rotation_mode = 'XYZ'
        keys = [(1, 170.0), (11, -170.0)]
        motion.block(obj, [{"frame": f, "pose": {arm: {"rotation": (0.0, 0.0, math.radians(z))}}} for f, z in keys],
                     name="Spin")
        for frame, z in [*keys, (6, 180.0)]:
            bpy.context.scene.frame_set(frame)
            got = bone.rotation_euler.to_quaternion()
            self.assertLess(angle_between(got, Euler((0.0, 0.0, math.radians(z))).to_quaternion()),
                            math.radians(0.5 if frame != 6 else 2.0), frame)

    def test_fps_rescales_frames(self) -> None:
        motion.block(self.obj, [{"frame": 1, "pose": "down"}, {"frame": 31, "pose": "up"}], name="At30", fps=30.0)
        self.assertLess(angle_between(self.arm_at(25), self.wanted("up")), 1e-4)  # 30 frames at 30 fps: 24 at 24

    def test_overshoot_and_anticipation(self) -> None:
        motion.block(self.obj, [{"frame": 1, "pose": "down"}, {"frame": 21, "pose": "up", "overshoot": 0.2}],
                     name="Over", settle_frames=6)
        start, key = world_head(self.obj, self.hand, 1), world_head(self.obj, self.hand, 21)
        arriving = (key - world_head(self.obj, self.hand, 20)).normalized()
        past = world_head(self.obj, self.hand, 24)  # mid-settle: 21 + 6 // 2
        # 20 % more turn than the segment's: on its 90 degree arc, a chord of 0.2 of the arc's length.
        self.assertGreater((past - key).dot(arriving), 0.9 * (past - key).length, "on past the key")
        self.assertAlmostEqual((past - key).length / (key - start).length, 0.2 * (math.pi / 2) / math.sqrt(2),
                               delta=0.03)
        self.assertLess((world_head(self.obj, self.hand, 27) - key).length, 1e-4, "settled")
        motion.block(self.obj, [{"frame": 1, "pose": "down"}, {"frame": 21, "pose": "up"}], name="Wind",
                     anticipation=0.15)
        start, key = world_head(self.obj, self.hand, 1), world_head(self.obj, self.hand, 21)
        wind_up = world_head(self.obj, self.hand, 21 - 5)  # 21 - max(2, round(0.25 * 20))
        self.assertLess((wind_up - start).dot(key - start), 0.0, "first against the travel")
        self.assertLess((world_head(self.obj, self.hand, 21) - key).length, 1e-4)

    def test_holds(self) -> None:
        motion.block(self.obj, [{"frame": 1, "pose": "side", "hold": 6}, {"frame": 20, "pose": "up", "hold": 4},
                                {"frame": 30, "pose": "down"}], name="Hold")
        for frame in range(1, 8):
            self.assertLess(angle_between(self.arm_at(frame), self.wanted("side")), 1e-4, frame)
        self.assertGreater(angle_between(self.arm_at(12), self.wanted("side")), 1e-2)
        for frame in range(20, 25):
            self.assertLess(angle_between(self.arm_at(frame), self.wanted("up")), 1e-4, frame)

    def test_bad_keys_name_themselves(self) -> None:
        cases: list[tuple[list[dict[str, Any]], str]] = [
            ([], "keys"),
            ([{"frame": 5, "pose": "down"}, {"frame": 5, "pose": "up"}], "frame"),
            ([{"frame": 1, "pose": "down", "ease": "SLOW"}], "ease"),
            ([{"frame": 1, "pose": "down", "hold": -1}], "hold"),
            ([{"frame": 1, "pose": "down", "bounce": 1}], "bounce"),
            ([{"frame": 1}], "pose"),
            ([{"frame": 10**400, "pose": "down"}], "frame"),  # an int past the float range
            ([{"frame": 1, "pose": {}}, {"frame": 5, "pose": {}}], "pose"),
        ]
        actions = len(bpy.data.actions)
        for keys, pattern in cases:
            with self.subTest(pattern=pattern), self.assertRaisesRegex(ValueError, pattern):
                motion.block(self.obj, keys, name="Bad")
        with self.assertRaisesRegex(ValueError, "interpolation"):
            motion.block(self.obj, [{"frame": 1, "pose": "down"}], name="Bad", interpolation="SPLINE")
        self.assertEqual(len(bpy.data.actions), actions, "nothing made")


if __name__ == "__main__":
    unittest.main()
