# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# pyright: reportUninitializedInstanceVariable=false

"""Actions that turn a rig's own limbs, on a rig whose limbs IK controls hold: they show, and the controls come back."""

import math
import unittest
from typing import Any, cast, override

import bpy
from agent import mocap, motion, rig
from mathutils import Matrix, Quaternion, Vector


def markers() -> dict[str, Vector]:
    """The joints of a person 1.7 m tall, facing -Y, arms out at 45 degrees."""
    found = {name: Vector((0.0, y, z)) for name, y, z in (
        ("neck", 0.0, 1.46), ("head_top", 0.0, 1.70), ("chin", -0.06, 1.50), ("chest", 0.0, 1.25),
        ("pelvis", 0.0, 0.95), ("ground", 0.0, 0.0))}
    for side, s in (("l", 1.0), ("r", -1.0)):
        down = Vector((s * math.sin(math.radians(45.0)), 0.0, -math.cos(math.radians(45.0))))
        shoulder = Vector((s * 0.16, 0.0, 1.38))
        for name, along in (("shoulder", 0.0), ("elbow", 0.30), ("wrist", 0.55), ("hand_tip", 0.73)):
            found[f"{name}_{side}"] = shoulder + along * down
        for name, y, z in (("hip", 0.0, 0.90), ("knee", 0.0, 0.48), ("ankle", 0.0, 0.08), ("ball", -0.12, 0.02),
                           ("toe", -0.19, 0.02)):
            found[f"{name}_{side}"] = Vector((s * 0.10, y, z))
    return found


class ControlsTest(unittest.TestCase):
    rig: bpy.types.Object
    plain: bpy.types.Object

    @override
    def setUp(self) -> None:
        _ = bpy.ops.wm.read_factory_settings(use_empty=True)
        self.rig = rig.build_rig(markers(), name="Held")
        self.plain = rig.build_rig(markers(), name="Plain", controls=False)

    def at(self, obj: bpy.types.Object, bone: str, frame: int | None = None) -> Matrix:
        if frame is not None:
            bpy.context.scene.frame_set(frame)
        bpy.context.view_layer.update()
        pose = obj.pose
        assert pose is not None
        return pose.bones[bone].matrix.copy()

    def assert_same_motion(self, frames: range) -> None:
        for frame in frames:
            bpy.context.scene.frame_set(frame)
            for bone in ("hand_l", "hand_r", "lowerarm_l", "foot_l", "foot_r", "calf_r"):
                here, there = self.at(self.rig, bone), self.at(self.plain, bone)
                self.assertLess((here.translation - there.translation).length, 2e-3, (bone, frame))
                turn = here.to_quaternion().rotation_difference(there.to_quaternion()).angle
                self.assertLess(min(turn, 2.0 * math.pi - turn), 0.02, (bone, frame))

    def test_a_walk_shows_on_a_rig_with_controls(self) -> None:
        for obj in (self.rig, self.plain):
            _ = motion.locomotion(obj, gait="WALK")
        self.assertGreater((self.at(self.rig, "foot_l", 1).translation
                            - self.at(self.rig, "foot_l", 14).translation).length, 0.2)
        self.assert_same_motion(range(1, 27, 5))

    def test_a_template_and_a_retarget_show_on_a_rig_with_controls(self) -> None:
        for obj in (self.rig, self.plain):
            _ = motion.template(obj, "JUMP")
        self.assert_same_motion(range(1, 20, 6))
        source = rig.build_rig(markers(), name="Source", controls=False)
        walk = motion.locomotion(source, gait="WALK")
        for obj in (self.rig, self.plain):
            _ = mocap.retarget(source, obj, walk)
        self.assert_same_motion(range(1, 27, 5))

    def test_reading_an_action_leaves_the_controls_as_they_were(self) -> None:
        walk = motion.locomotion(self.rig, gait="WALK")
        animation = self.rig.animation_data
        assert animation is not None
        animation.action = None
        _ = rig.controls(self.rig)
        _ = mocap.detect_contacts(self.rig, walk)
        pose = self.rig.pose
        assert pose is not None
        self.assertEqual({c.influence for b in pose.bones for c in b.constraints if c.type == 'IK'}, {1.0})

    def test_controls_take_the_limbs_back_where_they_are(self) -> None:
        walk = motion.locomotion(self.rig, gait="WALK")
        bpy.context.scene.frame_set(8)
        self.assertEqual(rig.controls(self.rig), {"limbs": 4, "on": True, "keyed_by": walk.name})
        animation = self.rig.animation_data
        assert animation is not None
        bpy.context.scene.frame_set(8)
        before = {b: self.at(self.rig, b) for b in ("hand_l", "hand_r", "lowerarm_r", "foot_l", "foot_r", "calf_l")}
        animation.action = None
        self.assertEqual(rig.controls(self.rig), {"limbs": 4, "on": True, "keyed_by": None})
        for bone, matrix in before.items():
            self.assertLess((self.at(self.rig, bone).translation - matrix.translation).length, 5e-3, bone)
        pose = self.rig.pose
        assert pose is not None
        pose.bones["ctrl_ik_foot_l"].location.z += 0.1
        pose.bones["ctrl_ik_foot_l"].location.y += 0.1
        self.assertGreater((self.at(self.rig, "foot_l").translation - before["foot_l"].translation).length, 0.05)
        # Off: the limb's own rotation shows.
        self.assertFalse(rig.controls(self.rig, False)["on"])
        hand = self.at(self.rig, "hand_l").translation.copy()
        pose.bones["upperarm_l"].rotation_quaternion = Quaternion((1.0, 0.0, 0.0), 0.8)
        self.assertGreater((self.at(self.rig, "hand_l").translation - hand).length, 0.1)

    def test_a_pose_of_the_controls_is_left_to_them(self) -> None:
        """An action that moves the controls, not the limbs, does not take the limbs off them."""
        action = motion.block(self.rig, [{"frame": 1, "pose": {"ctrl_ik_hand_l": {"location": (0.0, 0.0, 0.0)}}},
                                         {"frame": 9, "pose": {"ctrl_ik_hand_l": {"location": (0.0, -0.1, 0.0)}}}], name="Reach")
        hand = self.at(self.rig, "hand_l", 1).translation
        self.assertGreater((self.at(self.rig, "hand_l", 9).translation - hand).length, 0.05)
        self.assertIsNone(rig.controls(self.rig)["keyed_by"], action.name)

    def test_bad_input(self) -> None:
        with self.assertRaisesRegex(ValueError, "no arms or legs held by IK"):
            _ = rig.controls(self.plain)
        with self.assertRaises(TypeError):
            _ = rig.controls(self.rig, cast(Any, 1))
        with self.assertRaises(TypeError):
            _ = rig.controls(cast(Any, None))


if __name__ == "__main__":
    unittest.main()
