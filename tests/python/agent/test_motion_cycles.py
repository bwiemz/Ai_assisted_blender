# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# pyright: reportUninitializedInstanceVariable=false

"""``agent.motion`` cycles: walk and run cycles, templates, and follow-through on springs."""

import math
import unittest
from typing import override
from unittest import mock

import bpy
from agent import motion
from agent.mocap import cleanup, physics
from agent.motion._body import Rig
from agent.rig import SpringSettings, set_spring
from mathutils import Vector
from mocap_rigs import (
    Body,
    armature_bones,
    build,
    cmu,
    leg_length,
    mixamo,
    pose_bone,
    ue,
    vrm,
)


def merged(ranges: list[tuple[int, int]], first: int, last: int) -> list[tuple[int, int]]:
    """``ranges`` of a looping action (``last`` is ``first`` again): one running over the loop's
    end and on from its start is one range."""
    ranges = sorted(ranges)
    if len(ranges) > 1 and ranges[0][0] <= first and ranges[-1][1] >= last - 1:
        ranges = [(ranges[-1][0], ranges[0][1]), *ranges[1:-1]]
    return ranges


def world(obj: bpy.types.Object, name: str, frame: int, tail: bool = False) -> Vector:
    bpy.context.scene.frame_set(frame)
    bone = pose_bone(obj, name)
    return obj.matrix_world @ (bone.tail if tail else bone.head)


def frame_range(action: bpy.types.Action) -> tuple[int, int]:
    start, end = action.frame_range
    return round(start), round(end)


class CycleTest(unittest.TestCase):
    @override
    def setUp(self) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.context.scene.render.fps = 24

    def check_plants(self, obj: bpy.types.Object, body: Body, action: bpy.types.Action) -> None:
        """One contact per foot a cycle, the feet taking turns; a planted foot does not slide."""
        first, last = frame_range(action)
        feet = [body.slots["foot_l"][0], body.slots["foot_r"][0]]
        contacts = cleanup.detect_contacts(obj, action, feet)
        starts: list[int] = []
        for foot in feet:
            ranges = merged(contacts[foot], first, last)
            self.assertEqual(len(ranges), 1, f"{foot}: {contacts[foot]}")
            starts.append(ranges[0][0])
            for a, b in contacts[foot]:
                balls = [world(obj, foot, f, tail=True) for f in range(a, b + 1)]
                slide = max(((p - balls[0]) - (p - balls[0]).project(Vector((0, 0, 1)))).length for p in balls)
                self.assertLess(slide, 0.005, f"{foot} slides over {a}-{b}")
        period = last - first
        apart = abs(starts[0] - starts[1]) % period
        self.assertAlmostEqual(min(apart, period - apart), period / 2, delta=2, msg=f"alternating: {starts}")

    def check_loops(self, obj: bpy.types.Object, action: bpy.types.Action, carrier: str | None, stride: float
                    ) -> None:
        """The last frame is the first again (the carrier a stride on)."""
        first, last = frame_range(action)
        pose = obj.pose
        assert pose is not None
        bpy.context.scene.frame_set(first)
        start = {b.name: b.matrix_basis.copy() for b in pose.bones}
        bpy.context.scene.frame_set(last)
        for bone in pose.bones:
            before, after = start[bone.name], bone.matrix_basis
            self.assertLess(before.to_quaternion().rotation_difference(after.to_quaternion()).angle, 1e-4, bone.name)
            moved = (obj.matrix_world.to_3x3() @ bone.bone.matrix_local.to_3x3()
                     @ (after.to_translation() - before.to_translation())).length
            self.assertAlmostEqual(moved, stride if bone.name == carrier else 0.0, delta=1e-4, msg=bone.name)

    def test_walk_cycle_loops_and_plants(self) -> None:
        body = Body(arm_angle=45.0)
        obj = build("Rig", ue, body)
        length = leg_length(obj, body)
        action = motion.locomotion(obj, in_place=False)
        self.assertEqual(obj.animation_data.action, action)  # pyright: ignore[reportOptionalMemberAccess]
        first, last = frame_range(action)
        count = round(24 * 120 / 110)
        self.assertEqual((first, last), (1, 1 + count))
        self.assertTrue(action.use_cyclic)
        self.check_plants(obj, body, action)
        hips = body.slots["hips"][0]
        stride = 1.4 * count / 24
        self.check_loops(obj, action, hips, stride)
        heights = [world(obj, hips, f).z for f in range(first, last)]
        bob = max(heights) - min(heights)
        # At the default stride the legs' reach sets the bob (Ruling): more than the table's 0.02 L,
        # under what a bouncing walk shows, the standing knee soft at mid-stance, not crouched.
        self.assertGreater(bob, 0.02 * length * 0.7)
        self.assertLess(bob, 0.12 * length)
        calf = body.slots["calf_l"][0]
        mid = first + round(0.3 * count)  # mid-stance of the left foot
        bpy.context.scene.frame_set(mid)
        thigh_dir = pose_bone(obj, body.slots["thigh_l"][0]).matrix.to_3x3() @ Vector((0, 1, 0))
        calf_dir = pose_bone(obj, calf).matrix.to_3x3() @ Vector((0, 1, 0))
        self.assertLess(math.degrees(thigh_dir.angle(calf_dir)), 30.0, "the standing knee is soft, not crouched")
        # Slow enough that the reach does not bind: the table's bob, 0.02 L.
        slow = motion.locomotion(obj, speed=0.5, in_place=False, name="Stroll")
        first, last = frame_range(slow)
        heights = [world(obj, hips, f).z for f in range(first, last)]
        self.assertAlmostEqual(max(heights) - min(heights), 0.02 * length, delta=0.3 * 0.02 * length)
        self.check_plants(obj, body, slow)

    def test_knees_bend_forward(self) -> None:
        for rig in (ue, mixamo):
            body = Body(arm_angle=45.0)
            obj = build("Rig", rig, body)
            for gait in motion.GAITS:
                action = motion.locomotion(obj, gait=gait, in_place=False)
                first, last = frame_range(action)
                for frame in range(first, last + 1):
                    for side in "lr":
                        hip, knee, ankle = (world(obj, body.slots[f"{part}_{side}"][0], frame)
                                            for part in ("thigh", "calf", "foot"))
                        line = (ankle - hip).normalized()
                        ahead = (knee - hip) - line * (knee - hip).dot(line)
                        # The character faces -Y; its knees are ahead of the line from hip to ankle.
                        self.assertLess(ahead.y, 0.0, f"{gait} {side} frame {frame}")

    def test_toes_stay_above_the_floor(self) -> None:
        # The toe bends as the foot rolls off it; through the swing that follows its tip must not
        # dip under the floor, however long the toe or however it slopes from a raised ball.
        for gait in ("WALK", "RUN"):
            for toe, ball in ((0.06, 0.0), (0.12, 0.0), (0.1, 0.035)):
                with self.subTest(gait=gait, toe=toe, ball=ball):
                    bpy.ops.wm.read_factory_settings(use_empty=True)
                    bpy.context.scene.render.fps = 24
                    body = Body(arm_angle=45.0, toe=toe, ball=ball)
                    obj = build("Rig", ue, body)
                    action = motion.locomotion(obj, gait=gait, in_place=False)
                    first, last = frame_range(action)
                    tips = [world(obj, body.slots[f"toe_{side}"][0], f, tail=True).z
                            for f in range(first, last + 1) for side in ("l", "r")]
                    self.assertGreater(min(tips), -0.002, "a toe goes through the floor")

    def test_toe_floor_bounds_only_a_toe_that_can_reach_the_floor(self) -> None:
        # A toe bone whose tail points back and down (an FBX read without automatic bone
        # orientation) says nothing about where the toes are, and a toe lifted higher than its
        # length cannot reach the floor: neither gets a bound, the schedule alone bends them.
        body = Body(arm_angle=45.0, ball=0.02)
        obj = build("Rig", ue, body)
        self.assertEqual(Rig(obj).toe_floor("l", -15.0, 1.0), -math.inf, "lifted a metre")
        bpy.context.view_layer.objects.active = obj
        bpy.ops.object.mode_set(mode='EDIT')
        for side in ("l", "r"):
            toe = obj.data.edit_bones[body.slots[f"toe_{side}"][0]]  # pyright: ignore[reportOptionalMemberAccess, reportAttributeAccessIssue]
            toe.tail = toe.head + Vector((0.0, 0.05, -0.02))  # behind the ball (it faces -Y) and below it
        bpy.ops.object.mode_set(mode='OBJECT')
        self.assertEqual(Rig(obj).toe_floor("l", 0.0, 0.0), -math.inf, "a toe pointing back")
        action = motion.locomotion(obj, in_place=False)
        first, last = frame_range(action)
        bends = []
        for f in range(first, last + 1):
            bpy.context.scene.frame_set(f)
            for side in ("l", "r"):
                bends.append(math.degrees(pose_bone(obj, body.slots[f"toe_{side}"][0]).matrix_basis.to_quaternion().angle))
        self.assertLess(max(bends), 50.0, "the toe bends no further than the schedule's 45 degrees")

    def test_in_place_stays_put(self) -> None:
        body = Body(arm_angle=0.0)
        obj = build("Rig", ue, body)
        action = motion.locomotion(obj)
        first, last = frame_range(action)
        hips = body.slots["hips"][0]
        travel = [world(obj, hips, f).y for f in range(first, last + 1)]
        self.assertLess(max(travel) - min(travel), 0.05, "the body stays put")
        self.check_loops(obj, action, None, 0.0)
        # The arms hang and swing: T-pose arms come down to the sides.
        bpy.context.scene.frame_set(first)
        arm = pose_bone(obj, body.slots["upperarm_l"][0])
        down = (arm.tail - arm.head).normalized()
        self.assertGreater(-down.z, 0.8)

    def test_run_has_flight(self) -> None:
        body = Body(arm_angle=45.0)
        obj = build("Rig", ue, body)
        action = motion.locomotion(obj, gait="RUN", in_place=False)
        first, last = frame_range(action)
        self.assertEqual(last - first, round(24 * 120 / 170))
        flights = merged(physics.airborne_ranges(obj, action), first, last)
        self.assertEqual(len(flights), 2, flights)

    def test_locomotion_on_other_rig(self) -> None:
        # Each other naming, and a UE rig with a root bone (which then carries the body).
        for naming, extra in ((mixamo, {}), (cmu, {"hip_joints": True}), (vrm, {"roll": 0.3}), (ue, {"root": True})):
            with self.subTest(naming=naming.__name__, **extra):
                bpy.ops.wm.read_factory_settings(use_empty=True)
                bpy.context.scene.render.fps = 24
                body = Body(arm_angle=30.0, **extra)  # pyright: ignore[reportArgumentType]
                obj = build("Rig", naming, body)
                action = motion.locomotion(obj, in_place=False)
                self.check_plants(obj, body, action)
                carrier = "root" if extra.get("root") else body.slots["hips"][0]
                count = round(24 * 120 / 110)
                self.check_loops(obj, action, carrier, 1.4 * count / 24)
        # No legs: the slot is named.
        data = bpy.data.armatures.new("Torso")
        torso = bpy.data.objects.new("Torso", data)
        bpy.context.collection.objects.link(torso)
        bpy.context.view_layer.objects.active = torso
        bpy.ops.object.mode_set(mode='EDIT')
        for name, head, tail, parent in (("hips", (0, 0, 1), (0, 0, 1.1), None), ("spine", (0, 0, 1.1), (0, 0, 1.5), "hips"),
                                         ("head", (0, 0, 1.5), (0, 0, 1.7), "spine")):
            bone = data.edit_bones.new(name)
            bone.head, bone.tail = head, tail
            if parent:
                bone.parent = data.edit_bones[parent]
        bpy.ops.object.mode_set(mode='OBJECT')
        with self.assertRaisesRegex(ValueError, "thigh"):
            motion.locomotion(torso)

    def test_bad_arguments_name_themselves(self) -> None:
        obj = build("Rig", ue, Body())
        actions = len(bpy.data.actions)
        for kwargs, pattern in (({"gait": "FLY"}, "gait"), ({"speed": -1.0}, "speed"),
                                ({"speed": 1.0, "stride": 1.0, "cadence": 100.0}, "at most two"),
                                ({"cadence": 100.0, "frames": 20}, "cadence or frames"),
                                ({"speed": 9.0, "cadence": 60.0}, "too long"), ({"arm_swing": math.inf}, "arm_swing"),
                                ({"frames": 2}, "frames"), ({"frames": 10**400}, "frames"),
                                ({"speed": 10**400}, "speed")):
            with self.subTest(kwargs=kwargs), self.assertRaisesRegex(ValueError, pattern):
                motion.locomotion(obj, **kwargs)  # pyright: ignore[reportArgumentType]
        self.assertEqual(len(bpy.data.actions), actions, "nothing made")


class CycleLengthTest(unittest.TestCase):
    @override
    def setUp(self) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.context.scene.render.fps = 24
        self.obj: bpy.types.Object = build("Rig", ue, Body(arm_angle=45.0))

    def test_a_cycle_too_long_to_count_names_its_cause(self) -> None:
        # Small enough that the cycle's length overflows a float (Blender flushes subnormals to 0).
        for kwargs, pattern in (({"cadence": 1e-306}, "cadence 1e-306"),
                                ({"speed": 1e-307, "stride": 1.0}, "stride 1 at speed 1e-307")):
            with self.subTest(**{k: str(v) for k, v in kwargs.items()}), \
                    self.assertRaisesRegex(ValueError, f"{pattern} .*out of range"):
                motion.locomotion(self.obj, **kwargs)  # pyright: ignore[reportArgumentType]


class TemplateTest(unittest.TestCase):
    @override
    def setUp(self) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.context.scene.render.fps = 30
        self.body: Body = Body(arm_angle=45.0)
        self.obj: bpy.types.Object = build("Rig", ue, self.body)

    def test_templates_build(self) -> None:
        lengths = {"IDLE": 120, "ATTACK": 30, "HIT": 20, "JUMP": 40, "TURN_L": 24, "TURN_R": 24}
        self.assertEqual(set(motion.TEMPLATES), set(lengths))
        for kind in motion.TEMPLATES:
            with self.subTest(kind=kind):
                action = motion.template(self.obj, kind)
                self.assertEqual(self.obj.animation_data.action, action)  # pyright: ignore[reportOptionalMemberAccess]
                first, last = frame_range(action)
                loops = kind == "IDLE"
                self.assertEqual((first, last), (1, lengths[kind] + 1 if loops else lengths[kind]))
                self.assertEqual(action.use_cyclic, loops)
        # Turns end facing a quarter turn round, feet planted.
        for kind, sign in (("TURN_L", 1.0), ("TURN_R", -1.0)):
            motion.template(self.obj, kind)
            bpy.context.scene.frame_set(24)
            forward = (pose_bone(self.obj, self.body.slots["foot_l"][0]).tail
                       - pose_bone(self.obj, self.body.slots["foot_l"][0]).head)
            heading = math.degrees(math.atan2(forward.y, forward.x))  # -90 at rest: facing -Y
            off = (heading - (-90.0 + sign * 90.0) + 180.0) % 360.0 - 180.0
            self.assertLess(abs(off), 8.0, f"{kind} ends facing {heading:.1f} degrees")
        # Half the frames, half the length.
        self.assertEqual(frame_range(motion.template(self.obj, "HIT", frames=40)), (1, 40))

    def test_jump_is_ballistic(self) -> None:
        length = leg_length(self.obj, self.body)
        flights: list[int] = []
        for intensity in (1.0, 1.5):
            with self.subTest(intensity=intensity):
                jump = motion.template(self.obj, "JUMP", intensity=intensity)
                self.assertEqual(frame_range(jump), (1, 40))
                found = physics.airborne_ranges(self.obj, jump)
                self.assertEqual(len(found), 1, found)
                first, last = found[0]
                flights.append(last - first)
                com = physics.com_track(self.obj, jump)  # from frame 1
                apex = float(com[first - 1:last, 2].max() - com[first - 2, 2])  # over take-off
                self.assertAlmostEqual(apex / (0.3 * length * intensity), 1.0, delta=0.15)
                report = physics.ballistic_fix(self.obj, jump)
                self.assertEqual(len(report["flights"]), 1, report)
                self.assertLess(report["flights"][0]["error_before"], 0.01, "the flight is already ballistic")
        self.assertGreater(flights[1], flights[0], "a higher jump stays up longer")

    def test_templates_keep_feet_planted(self) -> None:
        foot = self.body.slots["foot_l"][0]
        for kind in ("IDLE", "ATTACK", "HIT"):
            with self.subTest(kind=kind):
                action = motion.template(self.obj, kind)
                first, last = frame_range(action)
                balls = [world(self.obj, foot, f, tail=True) for f in range(first, last + 1)]
                self.assertLess(max((b - balls[0]).length for b in balls), 0.005)

    def test_templates_at_24_fps_and_a_given_jump_length(self) -> None:
        bpy.context.scene.render.fps = 24
        lengths = {"IDLE": 96, "ATTACK": 24, "HIT": 16, "JUMP": 32, "TURN_L": 19, "TURN_R": 19}
        for kind, length in lengths.items():
            with self.subTest(kind=kind):
                action = motion.template(self.obj, kind)
                self.assertEqual(frame_range(action), (1, length + 1 if kind == "IDLE" else length))
        jump = motion.template(self.obj, "JUMP", frames=60)
        self.assertEqual(frame_range(jump), (1, 60))
        self.assertEqual(len(physics.airborne_ranges(self.obj, jump)), 1)
        report = physics.ballistic_fix(self.obj, jump)
        self.assertLess(report["flights"][0]["error_before"], 0.01, "the flight is ballistic")

    def test_turns_keep_the_standing_foot_planted(self) -> None:
        # One foot steps on frames 3-11, the other on 11-19; each stands still the rest of the turn.
        feet = [self.body.slots["foot_l"][0], self.body.slots["foot_r"][0]]

        def slide(foot: str, first: int, last: int) -> float:
            balls = [world(self.obj, foot, f, tail=True) for f in range(first, last + 1)]
            return max((b - balls[0]).length for b in balls)

        for kind in ("TURN_L", "TURN_R"):
            motion.template(self.obj, kind)
            for foot in feet:
                with self.subTest(kind=kind, foot=foot):
                    self.assertLess(slide(foot, 1, 3), 0.005)
                    self.assertLess(slide(foot, 19, 24), 0.005)
                    still = sorted((slide(foot, 3, 11), slide(foot, 11, 19)))
                    self.assertLess(still[0], 0.005, "planted while the other foot steps")
                    self.assertGreater(still[1], 0.05, "it steps once")

    def test_keys_rounded_onto_one_frame_are_refused(self) -> None:
        # At 6 fps the jump's 40 frames at 30 fps round down to the 8-frame floor: its keys and
        # flight crowd onto the same whole frames, which is refused, nothing left behind.
        bpy.context.scene.render.fps = 6
        held = motion.template(self.obj, "HIT")
        actions = len(bpy.data.actions)
        with self.assertRaisesRegex(ValueError, "frames: 8 is too few for JUMP"):
            motion.template(self.obj, "JUMP")
        self.assertEqual(len(bpy.data.actions), actions)
        self.assertEqual(self.obj.animation_data.action, held)  # pyright: ignore[reportOptionalMemberAccess]

    def test_foot_lock_keeps_the_jump(self) -> None:
        # detect_contacts counts the frame before take-off as planted: pinning it must not hold a
        # foot back as the jump leaves the ground.
        jump = motion.template(self.obj, "JUMP")
        feet = [self.body.slots["foot_l"][0], self.body.slots["foot_r"][0]]
        contacts = cleanup.detect_contacts(self.obj, jump, feet)
        flights = physics.airborne_ranges(self.obj, jump)
        report = cleanup.foot_lock(self.obj, jump, contacts)
        for foot in feet:
            self.assertEqual(len(contacts[foot]), 2, contacts[foot])  # before and after the flight
            self.assertLess(report[foot]["slide_after"], 0.005)
        self.assertEqual(physics.airborne_ranges(self.obj, jump), flights)

    def test_bad_template_arguments(self) -> None:
        actions = len(bpy.data.actions)
        with self.assertRaisesRegex(ValueError, "kind"):
            motion.template(self.obj, "DANCE")
        with self.assertRaisesRegex(ValueError, "intensity"):
            motion.template(self.obj, "HIT", intensity=-1.0)
        with self.assertRaisesRegex(ValueError, "frames"):
            motion.template(self.obj, "ATTACK", frames=3)
        self.assertEqual(len(bpy.data.actions), actions)
        # Too short for the flight a jump that high takes: found out after keying, and undone.
        held = motion.template(self.obj, "HIT")
        with self.assertRaisesRegex(ValueError, "frames"):
            motion.template(self.obj, "JUMP", intensity=3.0, frames=14)
        self.assertEqual(len(bpy.data.actions), actions + 1)
        self.assertEqual(self.obj.animation_data.action, held, "the armature plays what it played")  # pyright: ignore[reportOptionalMemberAccess]
        self.assertFalse(held.use_fake_user)


class FollowThroughTest(unittest.TestCase):
    @override
    def setUp(self) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.context.scene.render.fps = 30

    @staticmethod
    def add_tail(obj: bpy.types.Object, hips: str) -> list[str]:
        """Four bones hanging back from the hips."""
        data = obj.data
        assert isinstance(data, bpy.types.Armature)
        bpy.context.view_layer.objects.active = obj
        bpy.ops.object.mode_set(mode='EDIT')
        parent = data.edit_bones[hips]
        start = parent.head + Vector((0.0, 0.08, 0.0))
        tail: list[str] = []
        for i in range(4):
            bone = data.edit_bones.new(f"tail_{i}")
            bone.head, bone.tail = start, start + Vector((0.0, 0.12, -0.02))
            bone.parent = parent
            start, parent = bone.tail.copy(), bone
            tail.append(bone.name)
        bpy.ops.object.mode_set(mode='OBJECT')
        return tail

    def test_follow_through_moves_chain(self) -> None:
        body = Body(arm_angle=45.0)
        obj = build("Rig", ue, body)
        hips = body.slots["hips"][0]
        tail = self.add_tail(obj, hips)
        attack = motion.template(obj, "ATTACK")
        with self.assertRaisesRegex(ValueError, "rig.set_spring"):
            motion.follow_through(obj, attack)
        set_spring(obj, tail, SpringSettings(stiffness=0.6, drag=0.15))
        baked = motion.follow_through(obj, attack)
        self.assertNotEqual(baked, attack)
        self.assertEqual(obj.animation_data.action, baked)  # pyright: ignore[reportOptionalMemberAccess]
        self.assertEqual(frame_range(baked), frame_range(attack))
        tip = tail[-1]
        rest = (armature_bones(obj)[hips].matrix_local.inverted() @ armature_bones(obj)[tip].tail_local)
        lag: list[float] = []
        for frame in range(1, 31):
            bpy.context.scene.frame_set(frame)
            pelvis = pose_bone(obj, hips).matrix
            lag.append((pelvis.inverted() @ pose_bone(obj, tip).tail - rest).length)
        strike = 14
        self.assertGreater(max(lag), 0.01, "the tail moves against the body")
        self.assertGreater(lag.index(max(lag)) + 1, strike, "it lags: furthest after the strike")
        # The body's keys are the attack's.
        bpy.context.scene.frame_set(14)
        arm = pose_bone(obj, body.slots["upperarm_r"][0]).matrix_basis.to_quaternion()
        obj.animation_data.action = attack  # pyright: ignore[reportOptionalMemberAccess]
        bpy.context.scene.frame_set(14)
        played = pose_bone(obj, body.slots["upperarm_r"][0]).matrix_basis.to_quaternion()
        self.assertLess(arm.rotation_difference(played).angle, 1e-5)

    def test_failed_follow_through_changes_nothing(self) -> None:
        body = Body(arm_angle=45.0)
        obj = build("Rig", ue, body)
        set_spring(obj, self.add_tail(obj, body.slots["hips"][0]), SpringSettings(stiffness=0.6, drag=0.15))
        attack = motion.template(obj, "ATTACK")
        idle = motion.template(obj, "IDLE")  # played, the armature its only user
        self.assertFalse(idle.use_fake_user)
        bpy.context.scene.frame_set(7)
        actions = len(bpy.data.actions)
        with (mock.patch("agent.rig.springbone.simulate_springs", side_effect=RuntimeError("no room")),
              self.assertRaisesRegex(RuntimeError, "no room")):
            motion.follow_through(obj, attack)
        self.assertEqual(obj.animation_data.action, idle)  # pyright: ignore[reportOptionalMemberAccess]
        self.assertFalse(idle.use_fake_user, "its fake-user flag as it was")
        self.assertEqual(bpy.context.scene.frame_current, 7)
        self.assertEqual(len(bpy.data.actions), actions)


if __name__ == "__main__":
    unittest.main()
