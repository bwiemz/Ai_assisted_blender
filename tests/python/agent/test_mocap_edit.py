# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# pyright: reportUninitializedInstanceVariable=false

"""Mocap cleanup and splicing: ``agent.mocap`` contacts, foot locking, smoothing, key reduction, splices."""

import math
import unittest
from itertools import pairwise
from typing import Any, override

import bpy
import numpy as np
from agent import mocap
from mathutils import Quaternion, Vector
from mocap_rigs import Body, build, key_walk, mixamo, pose_bone

FOOT_L, FOOT_R, HIPS = "mixamorig:LeftFoot", "mixamorig:RightFoot", "mixamorig:Hips"


def ankle(rig: bpy.types.Object, frame: int, foot: str = FOOT_L) -> Vector:
    bpy.context.scene.frame_set(frame)
    return rig.matrix_world @ pose_bone(rig, foot).head


def active(rig: bpy.types.Object) -> bpy.types.Action:
    action = rig.animation_data.action  # pyright: ignore[reportOptionalMemberAccess]
    assert action is not None
    return action


def channels(action: bpy.types.Action, rig: bpy.types.Object) -> Any:
    from bpy_extras import anim_utils

    slot = rig.animation_data.action_slot if rig.animation_data and rig.animation_data.action == action else \
        action.slots[0]
    assert slot is not None
    return anim_utils.action_get_channelbag_for_slot(action, slot)


def walk(rig: bpy.types.Object, body: Body, name: str, **kwargs: Any) -> tuple[bpy.types.Action,
                                                                               dict[str, list[tuple[int, int]]]]:
    """A walk keyed into a new action of its own, left active."""
    animation = rig.animation_data or rig.animation_data_create()
    assert animation is not None
    animation.action = None
    planted = key_walk(rig, body, **kwargs)
    action = active(rig)
    action.name = name
    return action, planted


class EditTest(unittest.TestCase):
    body: Body
    rig: bpy.types.Object

    @override
    def setUp(self) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.context.scene.render.fps = 24
        self.body = Body()
        self.rig = build("Rig", mixamo, self.body)

    def test_contacts_on_synthetic_walk(self) -> None:
        action, planted = walk(self.rig, self.body, "Walk")
        self.assertEqual(planted[FOOT_L], [(1, 13), (25, 37)])
        found = mocap.detect_contacts(self.rig, action, [FOOT_L, FOOT_R])
        for foot in (FOOT_L, FOOT_R):
            self.assertEqual(len(found[foot]), len(planted[foot]), (foot, found[foot]))
            for (first, last), (want_first, want_last) in zip(found[foot], planted[foot], strict=True):
                # The landing and lift-off frames move on one side: within a frame of the plan.
                self.assertLessEqual(abs(first - want_first), 1, found[foot])
                self.assertLessEqual(abs(last - want_last), 1, found[foot])
        # The default bones are the characterised feet and toes.
        self.assertEqual(set(mocap.detect_contacts(self.rig)),
                         {FOOT_L, FOOT_R, "mixamorig:LeftToeBase", "mixamorig:RightToeBase"})
        # Nothing is planted if nothing is slow enough.
        self.assertEqual(mocap.detect_contacts(self.rig, action, [FOOT_L], speed=1e-9)[FOOT_L], [])
        with self.assertRaises(ValueError):
            _ = mocap.detect_contacts(self.rig, action, ["nope"])
        with self.assertRaises(ValueError):
            _ = mocap.detect_contacts(self.rig, action, [FOOT_L], height=-1.0)

    def test_foot_lock_removes_slide(self) -> None:
        action, _ = walk(self.rig, self.body, "Slide", slide=0.02)
        contacts = mocap.detect_contacts(self.rig, action, [FOOT_L, FOOT_R])

        def slide(foot: str) -> float:
            worst = 0.0
            for first, last in contacts[foot]:
                points = [ankle(self.rig, f, foot) for f in range(first, last + 1)]
                mean = sum(points, Vector()) / len(points)
                worst = max(worst, *((p - mean).length for p in points))
            return worst

        self.assertGreater(slide(FOOT_L), 0.008)  # it slides about 2 cm a step
        swinging = ankle(self.rig, 19)  # mid-swing, more than the blend from any contact
        report = mocap.foot_lock(self.rig, action, contacts, blend=3)
        for foot in (FOOT_L, FOOT_R):
            self.assertLess(slide(foot), 0.005, foot)
            self.assertLess(report[foot]["slide_after"], 0.005)
            self.assertGreater(report[foot]["slide_before"], 0.008)
            self.assertEqual(report[foot]["ranges"], len(contacts[foot]))
        self.assertLess((ankle(self.rig, 19) - swinging).length, 1e-5)  # untouched away from contacts
        with self.assertRaisesRegex(ValueError, "not a foot"):
            _ = mocap.foot_lock(self.rig, action, {HIPS: [(1, 3)]})
        with self.assertRaisesRegex(ValueError, "outside"):
            _ = mocap.foot_lock(self.rig, action, {FOOT_L: [(40, 90)]})
        with self.assertRaises(TypeError):
            _ = mocap.foot_lock(self.rig, action, [(1, 3)])  # pyright: ignore[reportArgumentType]
        with self.assertRaises(TypeError):
            _ = mocap.foot_lock(self.rig, action, {FOOT_L: [(1.5, 3)]})  # pyright: ignore[reportArgumentType]
        # An action with several slots, none of them the rig's: which to use is not guessed.
        several = bpy.data.actions.new("Several")
        for name in ("A", "B"):
            _ = several.slots.new(id_type='OBJECT', name=name)
        with self.assertRaisesRegex(ValueError, "several slots"):
            _ = mocap.detect_contacts(self.rig, several, [FOOT_L])

    def test_smooth_removes_jitter_keeps_motion(self) -> None:
        bpy.context.scene.render.fps = 60  # a capture rate: an arm swinging once a second, the hips swaying
        rng = np.random.default_rng(3)
        arm = pose_bone(self.rig, "mixamorig:LeftArm")
        hips = pose_bone(self.rig, HIPS)
        frames = np.arange(1, 241)
        clean_angle = 0.6 * np.sin(2 * np.pi * frames / 60.0)
        clean_x = 0.3 * np.sin(2 * np.pi * frames / 120.0)
        noisy_angle = clean_angle + rng.normal(0.0, 0.03, len(frames))
        noisy_x = clean_x + rng.normal(0.0, 0.01, len(frames))
        for k, frame in enumerate(frames):
            q = Quaternion((1.0, 0.0, 0.0), float(noisy_angle[k]))
            if k % 7 == 3:
                q.negate()  # the same rotation, the other sign: smoothing must not see a jump
            arm.rotation_quaternion = q
            _ = arm.keyframe_insert("rotation_quaternion", frame=int(frame))
            hips.location = (float(noisy_x[k]), 0.0, 0.0)
            _ = hips.keyframe_insert("location", frame=int(frame))
        action = active(self.rig)
        bag = channels(action, self.rig)
        x_curve = bag.fcurves.find('pose.bones["mixamorig:Hips"].location', index=0)
        for point in x_curve.keyframe_points:
            point.interpolation = 'CONSTANT'  # stepped keys: smoothing keeps them stepped

        def read() -> tuple[np.ndarray, np.ndarray]:
            path = 'pose.bones["mixamorig:LeftArm"].rotation_quaternion'
            q = np.array([[bag.fcurves.find(path, index=i).evaluate(float(f)) for i in range(4)] for f in frames])
            q *= np.sign(q[:, :1])
            angles = 2.0 * np.arctan2(q[:, 1], q[:, 0])
            x = np.array([bag.fcurves.find('pose.bones["mixamorig:Hips"].location', index=0).evaluate(float(f))
                          for f in frames])
            return angles, x

        angles, x = read()
        before = (np.sqrt(np.mean((angles - clean_angle) ** 2)), np.sqrt(np.mean((x - clean_x) ** 2)))
        count = mocap.smooth(action)
        self.assertEqual(count, 4 + 3)  # the arm's quaternion, the hips' location
        self.assertEqual({p.interpolation for p in x_curve.keyframe_points}, {'CONSTANT'})
        angles, x = read()
        after = (np.sqrt(np.mean((angles - clean_angle) ** 2)), np.sqrt(np.mean((x - clean_x) ** 2)))
        self.assertLess(after[0], 0.7 * before[0], (before, after))
        self.assertLess(after[1], 0.7 * before[1], (before, after))
        # The motion stays: its swing and its timing.
        self.assertGreater(np.ptp(angles), 0.9 * np.ptp(clean_angle))
        self.assertGreater(np.corrcoef(angles, clean_angle)[0, 1], 0.99)
        self.assertLessEqual(abs(int(np.argmax(angles[:60])) - int(np.argmax(clean_angle[:60]))), 1)
        # A lower cutoff smooths more: the error left wobbles less from frame to frame.
        wobble = np.sqrt(np.mean(np.diff(angles - clean_angle, 2) ** 2))
        _ = mocap.smooth(action, cutoff=2.0)
        angles, _ = read()
        self.assertLess(np.sqrt(np.mean(np.diff(angles - clean_angle, 2) ** 2)), 0.5 * wobble)
        with self.assertRaises(ValueError):
            _ = mocap.smooth(action, cutoff=0.0)
        with self.assertRaises(TypeError):
            _ = mocap.smooth(action, bones=HIPS)  # a name, not a list of names
        with self.assertRaisesRegex(ValueError, "no bone named 'nope'"):
            _ = mocap.reduce_keys(action, bones=["nope"])

    def test_reduce_keys_within_tolerance(self) -> None:
        hips = pose_bone(self.rig, HIPS)
        arm = pose_bone(self.rig, "mixamorig:LeftArm")
        frames = range(1, 201)
        for frame in frames:
            hips.location = (0.5 * math.sin(2 * math.pi * frame / 96.0), 0.002 * frame, 0.0)
            _ = hips.keyframe_insert("location", frame=frame)
            arm.rotation_quaternion = Quaternion((0.0, 0.6, 0.8), 0.8 * math.sin(2 * math.pi * frame / 60.0))
            _ = arm.keyframe_insert("rotation_quaternion", frame=frame)
        action = active(self.rig)
        bag = channels(action, self.rig)
        location = 'pose.bones["mixamorig:Hips"].location'
        rotation = 'pose.bones["mixamorig:LeftArm"].rotation_quaternion'
        before = {(c.data_path, c.array_index): [c.evaluate(float(f)) for f in frames] for c in bag.fcurves}
        keys_before = sum(len(c.keyframe_points) for c in bag.fcurves)
        removed = mocap.reduce_keys(action, tolerance=0.001)
        keys_after = sum(len(c.keyframe_points) for c in bag.fcurves)
        self.assertEqual(removed, keys_before - keys_after)
        self.assertGreater(removed, 0.5 * keys_before)
        self.assertEqual(len(bag.fcurves.find(location, index=1).keyframe_points), 2)  # a straight line
        for index in range(3):
            curve = bag.fcurves.find(location, index=index)
            error = max(abs(curve.evaluate(float(f)) - before[(location, index)][k]) for k, f in enumerate(frames))
            self.assertLessEqual(error, 0.001 + 1e-6)
        for k, frame in enumerate(frames):
            was = Quaternion([before[(rotation, i)][k] for i in range(4)])
            now = Quaternion([bag.fcurves.find(rotation, index=i).evaluate(float(frame)) for i in range(4)]).normalized()
            self.assertLessEqual(was.rotation_difference(now).angle, 0.001 + 1e-6, frame)
        self.assertEqual(mocap.reduce_keys(action, tolerance=0.001), 0)  # nothing more to take

    def test_splice_continuity(self) -> None:
        walk_a, _ = walk(self.rig, self.body, "WalkA")
        walk_b, _ = walk(self.rig, self.body, "WalkB", turn=90.0, origin=(3.0, 2.0), stride=25.0)
        names = [HIPS, "mixamorig:LeftUpLeg", "mixamorig:LeftLeg", FOOT_L, "mixamorig:RightUpLeg"]

        def track(action: bpy.types.Action, last: int) -> tuple[list[Vector], dict[str, list[Quaternion]]]:
            animation = self.rig.animation_data
            assert animation is not None
            animation.action = action
            if animation.action_slot is None:
                animation.action_slot = action.slots[0]
            heads: list[Vector] = []
            turns: dict[str, list[Quaternion]] = {n: [] for n in names}
            for frame in range(1, last + 1):
                bpy.context.scene.frame_set(frame)
                heads.append(pose_bone(self.rig, HIPS).head.copy())
                for n in names:
                    turns[n].append(pose_bone(self.rig, n).matrix_basis.to_quaternion())
            return heads, turns

        def steps(heads: list[Vector]) -> list[float]:
            return [(b - a).length for a, b in pairwise(heads)]

        def turn_steps(turns: list[Quaternion]) -> list[float]:
            return [a.rotation_difference(b).angle for a, b in pairwise(turns)]

        clip_tracks = [track(walk_a, 49), track(walk_b, 49)]
        made = mocap.splice(self.rig, [mocap.Clip(walk_a, 1, 49), mocap.Clip(walk_b, 1, 49)], blend=8)
        self.assertEqual(active(self.rig), made)
        self.assertEqual((made.frame_range.x, made.frame_range.y), (1.0, 90.0))  # 49 + 49 - 8 frames
        heads, turns = track(made, 90)
        worst_step = max(max(steps(h)) for h, _ in clip_tracks)
        self.assertLess(max(steps(heads)), 1.5 * worst_step)  # no root jump
        for n in names:
            own = max(max(turn_steps(t[n])) for _, t in clip_tracks)
            self.assertLess(max(turn_steps(turns[n])), 2.0 * own + 1e-3, n)
        # The second clip walked +X from (3, 2); here it carries on along the first clip's -Y.
        travel = heads[-1] - heads[-20]
        self.assertLess(math.degrees(travel.angle(Vector((0.0, -1.0, 0.0)))), 10.0)
        self.assertLess((heads[0] - clip_tracks[0][0][0]).length, 1e-4)  # it starts as the first clip does

    def test_splice_blend_longer_than_clip_raises(self) -> None:
        walk_a, _ = walk(self.rig, self.body, "WalkA")
        walk_b, _ = walk(self.rig, self.body, "WalkB")
        actions = len(bpy.data.actions)
        with self.assertRaisesRegex(ValueError, "too few"):
            _ = mocap.splice(self.rig, [mocap.Clip(walk_a, 1, 5), mocap.Clip(walk_b, 1, 49)], blend=8)
        with self.assertRaisesRegex(ValueError, "too few"):  # a middle clip blends at both ends
            _ = mocap.splice(self.rig, [mocap.Clip(walk_a, 1, 49), mocap.Clip(walk_b, 1, 16),
                                        mocap.Clip(walk_a, 1, 49)], blend=8)
        with self.assertRaises(ValueError):
            _ = mocap.splice(self.rig, [mocap.Clip(walk_a, 9, 5)])
        with self.assertRaises(ValueError):
            _ = mocap.splice(self.rig, [mocap.Clip(walk_a, 1, 49, speed=0.0)])
        with self.assertRaises(TypeError):
            _ = mocap.splice(self.rig, [(walk_a, 1, 49)])  # pyright: ignore[reportArgumentType]
        with self.assertRaises(ValueError):
            _ = mocap.splice(self.rig, [])
        self.assertEqual(len(bpy.data.actions), actions)
        # Speed: twice as fast is half the frames.
        self.assertEqual(mocap.Clip(walk_a, 1, 49, speed=2.0).length, 25)
        fast = mocap.splice(self.rig, [mocap.Clip(walk_a, 1, 49, speed=2.0)], name="Fast")
        self.assertEqual((fast.frame_range.x, fast.frame_range.y), (1.0, 25.0))
        # As NLA strips: the clips on two tracks, overlapping by the blend.
        laid = mocap.splice(self.rig, [mocap.Clip(walk_a, 1, 49), mocap.Clip(walk_b, 1, 49)], blend=8, as_nla=True,
                            name="Laid")
        animation = self.rig.animation_data
        assert animation is not None
        self.assertIsNone(animation.action)
        strips = sorted((s for t in animation.nla_tracks for s in t.strips), key=lambda s: s.frame_start)
        self.assertEqual([(s.frame_start, s.frame_end, s.blend_in) for s in strips], [(1.0, 49.0, 0.0),
                                                                                      (42.0, 90.0, 7.0)])
        bpy.context.scene.frame_set(20)
        nla_pose = pose_bone(self.rig, "mixamorig:LeftUpLeg").matrix.copy()
        animation.use_nla = False
        animation.action = laid
        animation.action_slot = laid.slots[0]
        bpy.context.scene.frame_set(20)
        baked = pose_bone(self.rig, "mixamorig:LeftUpLeg").matrix
        self.assertLess(max(abs(nla_pose[i][j] - baked[i][j]) for i in range(4) for j in range(4)), 1e-4)


if __name__ == "__main__":
    unittest.main()
