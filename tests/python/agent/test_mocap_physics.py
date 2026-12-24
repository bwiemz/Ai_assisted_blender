# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# pyright: reportUninitializedInstanceVariable=false

"""Physics posing: ``agent.mocap`` centre of mass, ballistic flight, jump arcs and balance."""

import math
import unittest
from typing import override

import bpy
import numpy as np
from agent import mocap
from mathutils import Matrix, Quaternion, Vector
from mocap_rigs import Body, build, key_location, key_rotation, mixamo, pose_bone

FOOT_L, FOOT_R, HIPS = "mixamorig:LeftFoot", "mixamorig:RightFoot", "mixamorig:Hips"
ARM_L, THIGH_L, SPINE = "mixamorig:LeftArm", "mixamorig:LeftUpLeg", "mixamorig:Spine"
FPS = 30


def stand(rig: bpy.types.Object, last: int, lift: dict[int, float] | None = None) -> bpy.types.Action:
    """A new action: the hips keyed every frame to ``last``, raised by ``lift`` (metres, by frame) where given."""
    if rig.animation_data is not None:
        rig.animation_data.action = None
    for frame in range(1, last + 1):
        key_location(rig, HIPS, frame, Vector((0.0, 0.0, (lift or {}).get(frame, 0.0))))
    animation = rig.animation_data
    assert animation is not None and animation.action is not None
    return animation.action


class PhysicsTest(unittest.TestCase):
    body: Body
    rig: bpy.types.Object

    @override
    def setUp(self) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.context.scene.render.fps = FPS
        self.body = Body()
        self.rig = build("Rig", mixamo, self.body)

    def test_com_of_symmetric_pose_on_axis(self) -> None:
        both = sum(mass * (1 if part in ("head", "trunk") else 2) for part, mass in mocap.SEGMENT_MASS.items())
        self.assertAlmostEqual(both, 1.0, places=6)
        com = mocap.center_of_mass(self.rig)
        self.assertLess(abs(com.x), 1e-6)  # the T-pose is symmetric
        self.assertLess(abs(com.y), 0.01)
        height = 0.08 + 0.45 + 0.42 + 0.1 + 0.5 + 0.1 + 0.22
        self.assertTrue(0.52 < com.z / height < 0.6, com.z / height)  # people: about 55% of height
        # The left arm raised straight up: only its three segments move, each swung 90 degrees
        # about the shoulder, so the centre of mass moves by their mass times their distance.
        key_rotation(self.rig, ARM_L, 1, Quaternion((0.0, 1.0, 0.0), math.radians(-90.0)))
        bpy.context.scene.frame_set(1)
        reach = sum(mocap.SEGMENT_MASS[p] * d for p, d in (("upperarm", 0.5772 * 0.3),
                                                            ("forearm", 0.3 + 0.4574 * 0.26),
                                                            ("hand", 0.3 + 0.26 + 0.04)))
        raised = mocap.center_of_mass(self.rig)
        self.assertLess((raised - (com + Vector((-reach, 0.0, reach)))).length, 1e-5)
        # It is in world space: the rig moved, turned and scaled carries it along.
        self.rig.matrix_world = Matrix.LocRotScale((1.0, 2.0, 0.5), Quaternion((0.0, 0.0, 1.0), math.pi / 2),
                                                   (2.0, 2.0, 2.0))
        bpy.context.view_layer.update()
        self.assertLess((mocap.center_of_mass(self.rig) - self.rig.matrix_world @ raised).length, 1e-5)
        # At a frame, from the animation; the scene's frame is left as it was.
        key_rotation(self.rig, ARM_L, 10, Quaternion())
        bpy.context.scene.frame_set(1)
        at_ten = mocap.center_of_mass(self.rig, frame=10)
        self.assertLess((at_ten - self.rig.matrix_world @ com).length, 1e-5)
        self.assertEqual(bpy.context.scene.frame_current, 1)
        with self.assertRaises(TypeError):
            _ = mocap.center_of_mass(self.rig, ch="Rig")  # pyright: ignore[reportArgumentType]

    def test_com_track_follows_the_hips(self) -> None:
        action = stand(self.rig, 5, {3: 0.2})
        track = mocap.com_track(self.rig, action)
        self.assertEqual(track.shape, (5, 3))
        self.assertAlmostEqual(float(track[2, 2] - track[0, 2]), 0.2, places=5)
        self.assertEqual(mocap.com_track(self.rig, action, frame_range=(2, 4)).shape, (3, 3))

    def test_ballistic_fix_gives_constant_g(self) -> None:
        # A floaty jump: the hips rise and fall on a half sine from frame 10 to 26, legs tucking.
        lift = {f: 0.25 * math.sin(math.pi * (f - 10) / 16) for f in range(10, 27)}
        action = stand(self.rig, 40, lift)
        for frame, bend in ((10, 0.0), (18, 40.0), (26, 0.0)):
            key_rotation(self.rig, THIGH_L, frame, Quaternion((1.0, 0.0, 0.0), math.radians(bend)))
        bpy.context.scene.frame_set(18)
        thigh_before = pose_bone(self.rig, THIGH_L).matrix_basis.copy()
        flights = mocap.airborne_ranges(self.rig, action)
        self.assertEqual(len(flights), 1, flights)
        first, last = flights[0]
        self.assertTrue(9 <= first <= 12 and 24 <= last <= 27, flights)
        # A key past the action's manual range survives the rewrite, stepped as it was.
        key_location(self.rig, HIPS, 60, Vector((0.0, 0.0, 0.5)))
        action.use_frame_range = True
        action.frame_start, action.frame_end = 1.0, 40.0
        from bpy_extras import anim_utils

        bag = anim_utils.action_get_channelbag_for_slot(action, action.slots[0])
        assert bag is not None
        lift_z = bag.fcurves.find(f'pose.bones["{HIPS}"].location', index=1)
        assert lift_z is not None
        lift_z.keyframe_points[-1].interpolation = 'CONSTANT'
        report = mocap.ballistic_fix(self.rig, action)
        self.assertEqual(report["skipped"], [])
        far = [p for p in lift_z.keyframe_points if p.co.x == 60.0]
        self.assertEqual(len(far), 1)
        self.assertAlmostEqual(far[0].co.y, 0.5, places=6)
        self.assertEqual(far[0].interpolation, 'CONSTANT')
        (flight,) = report["flights"]
        self.assertEqual((flight["takeoff"], flight["landing"]), (first - 1, last + 1))
        self.assertGreater(abs(flight["acceleration_before"] + 9.81), 0.1 * 9.81)  # it was not ballistic
        self.assertLess(flight["error_after"], 1e-4)
        track = mocap.com_track(self.rig, action, frame_range=(flight["takeoff"], flight["landing"]))
        t = np.arange(len(track)) / FPS
        fitted = 2.0 * np.polyfit(t, track[:, 2], 2)[0]
        self.assertLess(abs(fitted + 9.81), 0.02 * 9.81, fitted)
        self.assertAlmostEqual(flight["acceleration_after"], fitted, places=3)
        # Straight across, at a steady speed.
        across = track[:, :2]
        steps = np.diff(across, axis=0)
        self.assertLess(float(np.ptp(steps, axis=0).max()), 1e-5)
        # The legs keep their motion; the ground frames do not move.
        bpy.context.scene.frame_set(18)
        self.assertLess(max(abs(thigh_before[i][j] - pose_bone(self.rig, THIGH_L).matrix_basis[i][j])
                            for i in range(4) for j in range(4)), 1e-6)
        bpy.context.scene.frame_set(5)
        self.assertLess(pose_bone(self.rig, HIPS).location.length, 1e-6)
        # Explicit ranges; a flight at the action's start has no takeoff and is skipped.
        self.assertEqual(mocap.ballistic_fix(self.rig, action, ranges=[(1, 4)])["skipped"], [(1, 4)])
        with self.assertRaises(ValueError):
            _ = mocap.ballistic_fix(self.rig, action, ranges=[(50, 60)])
        with self.assertRaises(ValueError):
            _ = mocap.ballistic_fix(self.rig, action, gravity=0.0)
        with self.assertRaises(ValueError):
            _ = mocap.airborne_ranges(self.rig, action, {"nope": [(1, 2)]})
        # Contacts wholly before the range asked about leave all of it airborne.
        self.assertEqual(mocap.airborne_ranges(self.rig, action, {FOOT_L: [(1, 3)]}, frame_range=(10, 20)),
                         [(10, 20)])

    def test_flight_starts_when_the_feet_leave(self) -> None:
        # Still to frame 10, thrown straight up, down again on frame 21: 10 is the last frame on the
        # ground (it has not moved since 9) and 21 the first again (it stays), whatever the speed
        # on their other side.
        lift = {f: 0.3 * math.sin(math.pi * (f - 10) / 11) for f in range(10, 22)}
        action = stand(self.rig, 30, lift)
        self.assertEqual(mocap.airborne_ranges(self.rig, action), [(11, 20)])
        self.assertEqual(mocap.detect_contacts(self.rig, action, [FOOT_L])[FOOT_L], [(1, 10), (21, 30)])

    def test_jump_arc_hits_apex(self) -> None:
        action = stand(self.rig, 40)
        start = mocap.com_track(self.rig, action)[0]
        report = mocap.jump_arc(self.rig, action, 10, 26, apex_height=0.5)
        span = 16 / FPS
        self.assertAlmostEqual(report["gravity"], 8 * 0.5 / span**2, places=6)  # level ends: g = 8h/T²
        self.assertAlmostEqual(report["apex_frame"], 18.0, places=6)
        self.assertAlmostEqual(report["apex"], start[2] + 0.5, places=6)
        track = mocap.com_track(self.rig, action)
        self.assertAlmostEqual(float(track[17, 2] - start[2]), 0.5, places=4)  # frame 18
        self.assertEqual(int(np.argmax(track[:, 2])), 17)
        self.assertLess(report["error_after"], 1e-4)
        self.assertLess(float(np.abs(track[:9, 2] - start[2]).max()), 1e-6)  # still before takeoff
        # Real gravity, uneven ends: from standing to a ledge 0.2 m up.
        ledge = stand(self.rig, 40, {f: 0.2 for f in range(26, 41)})
        report = mocap.jump_arc(self.rig, ledge, 10, 26)
        self.assertAlmostEqual(report["gravity"], 9.81)
        track = mocap.com_track(self.rig, ledge, frame_range=(10, 26))
        self.assertAlmostEqual(float(track[-1, 2] - track[0, 2]), 0.2, places=4)
        self.assertLess(abs(2.0 * np.polyfit(np.arange(17) / FPS, track[:, 2], 2)[0] + 9.81), 1e-3)
        apex = mocap.jump_arc(self.rig, ledge, 10, 26, apex_height=0.6)
        highest = float(mocap.com_track(self.rig, ledge)[:, 2].max())  # on a whole frame, near the top
        self.assertTrue(apex["apex"] - 0.003 < highest <= apex["apex"] + 1e-6, (highest, apex))
        self.assertAlmostEqual(apex["apex"] - float(track[0, 2]), 0.6, places=6)
        with self.assertRaisesRegex(ValueError, "above"):
            _ = mocap.jump_arc(self.rig, ledge, 10, 26, apex_height=0.1)  # under the ledge
        with self.assertRaises(ValueError):
            _ = mocap.jump_arc(self.rig, ledge, 26, 10)
        with self.assertRaises(ValueError):
            _ = mocap.jump_arc(self.rig, ledge, 30, 60)

    def test_balance_detects_lean(self) -> None:
        action = stand(self.rig, 40)
        # Leaning back from frame 21: the upper body tips 35 degrees toward +Y, behind the heels.
        key_rotation(self.rig, SPINE, 20, Quaternion())
        key_rotation(self.rig, SPINE, 21, Quaternion((1.0, 0.0, 0.0), math.radians(-35.0)))
        key_rotation(self.rig, SPINE, 40, Quaternion((1.0, 0.0, 0.0), math.radians(-35.0)))
        both = {FOOT_L: [(1, 40)], FOOT_R: [(1, 40)]}
        report = mocap.balance_report(self.rig, action, both)
        margins = report["margins"]
        self.assertEqual(len(margins), 40)
        self.assertTrue(all(m is not None and m > 0.02 for m in margins[:20]), margins[:20])
        self.assertTrue(all(m is not None and m < 0.0 for m in margins[20:]), margins[20:])
        self.assertEqual(report["unbalanced"], [(21, 40)])
        self.assertEqual(report["balanced_fraction"], 0.5)
        self.assertGreaterEqual(report["worst_frame"], 21)
        # Standing upright on the left foot alone: the centre of mass is over neither sole.
        one = mocap.balance_report(self.rig, action, {FOOT_L: [(1, 40)]}, frame_range=(1, 20))
        self.assertTrue(all(m is not None and -0.08 < m < -0.05 for m in one["margins"]), one["margins"])
        # Nothing planted: no margin to give.
        none = mocap.balance_report(self.rig, action, {FOOT_L: [(1, 5)]}, frame_range=(1, 10))
        self.assertEqual(none["margins"][5:], [None] * 5)
        # By default the contacts are found from the feet: standing still, both are planted.
        found = mocap.balance_report(self.rig, action, frame_range=(1, 20))
        self.assertEqual(found["unbalanced"], [])


if __name__ == "__main__":
    unittest.main()
