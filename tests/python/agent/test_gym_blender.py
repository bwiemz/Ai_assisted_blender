# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""The lookdev gym's Blender side (``tools/agent/unreal/gym.py``), with no Unreal: Blender's views
of the export's objects at rest, without outlines, on the sphere both programs frame, and the
contact strip's frames of an action."""

import sys
import tempfile
import unittest
from pathlib import Path
from typing import cast, override

import bmesh
import bpy
import numpy as np
import numpy.typing as npt
from agent import image, snapshot, toon

UNREAL_TOOLS = Path(__file__).resolve().parents[3] / "tools" / "agent" / "unreal"
if str(UNREAL_TOOLS) not in sys.path:
    sys.path.insert(0, str(UNREAL_TOOLS))

import gym  # beside ue.py and roundtrip.py, which it imports


def rigged() -> tuple[bpy.types.Object, bpy.types.Object]:
    """A 1 m bar along +X at 1 m up, skinned whole to the one bone of an armature."""
    scene = bpy.context.scene
    assert scene is not None
    data = bpy.data.armatures.new("Rig")
    rig = bpy.data.objects.new("Rig", data)
    scene.collection.objects.link(rig)
    bpy.context.view_layer.objects.active = rig
    _ = bpy.ops.object.mode_set(mode='EDIT')
    bone = data.edit_bones.new("arm")
    bone.head, bone.tail = (0.0, 0.0, 1.0), (1.0, 0.0, 1.0)
    _ = bpy.ops.object.mode_set(mode='OBJECT')
    bm = bmesh.new()
    _ = bmesh.ops.create_cube(bm, size=1.0)
    _ = bmesh.ops.scale(bm, vec=(1.0, 0.2, 0.2), verts=list(bm.verts))
    _ = bmesh.ops.translate(bm, vec=(0.5, 0.0, 1.0), verts=list(bm.verts))
    mesh = bpy.data.meshes.new("Bar")
    bm.to_mesh(mesh)
    bm.free()
    bar = bpy.data.objects.new("Bar", mesh)
    scene.collection.objects.link(bar)
    group = bar.vertex_groups.new(name="arm")
    group.add(list(range(len(mesh.vertices))), 1.0, 'REPLACE')
    modifier = bar.modifiers.new("Armature", 'ARMATURE')
    assert isinstance(modifier, bpy.types.ArmatureModifier)
    modifier.object = rig
    bpy.context.view_layer.update()
    return rig, bar


class GymBlenderTest(unittest.TestCase):
    @override
    def setUp(self) -> None:
        _ = bpy.ops.wm.read_factory_settings(use_empty=True)

    def test_blender_side_draws_rest_without_outlines(self) -> None:
        rig, bar = rigged()
        folder = Path(tempfile.mkdtemp())
        centre, radius = (0.5, 0.0, 1.0), 1.2
        sun = (-0.5, -1.0, 0.6)
        # Unreal's shots, stood in for by Blender's own view of the bar at rest, without outlines.
        buffer = snapshot.gbuffer([bar], "front", size=gym.SIZE, attributes=toon.gbuffer_attributes([bar]),
                                  bounds=(centre, radius))
        lit = toon.shade(buffer, light=sun, outlines=False)[::-1].astype(np.float64) / 255.0
        covered = (buffer.tri >= 0)[::-1]
        shots = [{"view": "front", "lit": str(image.write(folder / "lit.png", lit, origin="TOP")),
                  "mask": str(image.write(folder / "mask.png", covered.astype(np.float64), origin="TOP"))}]

        pose = rig.pose
        assert pose is not None
        arm = pose.bones["arm"]
        arm.rotation_mode = 'XYZ'
        arm.rotation_euler = (0.6, 0.0, 0.6)
        bpy.context.view_layer.update()
        posed = snapshot.gbuffer([bar], "front", size=gym.SIZE, bounds=(centre, radius)).tri >= 0
        self.assertFalse(np.array_equal(posed[::-1], covered))  # the pose shows from the front

        manifest = {"name": "Bar", "units": {"per_meter": 100.0},
                    "files": [{"role": "mesh", "meshes": [{"object": "Bar"}]}]}
        sphere = ([float(v) for v in gym.UE_AXES @ np.array(centre) * 100.0], radius * 100.0)
        preset = {"name": "test", "sun": [float(v) for v in gym.UE_AXES @ np.array(sun)]}
        views: list[gym.View] = [("front", (0.0, -1.0, 0.0), (0.0, 0.0, 1.0))]
        compared, sheet = gym._blender_side(manifest, views, shots, sphere, preset, folder)  # pyright: ignore[reportPrivateUsage]
        self.assertEqual(compared[0]["iou"], 1.0)
        self.assertEqual(compared[0]["share_delta"], 0.0)
        self.assertTrue(Path(sheet).is_file())
        data = rig.data
        assert isinstance(data, bpy.types.Armature)
        self.assertEqual(data.pose_position, 'POSE')  # given back
        self.assertTrue(np.allclose([arm.rotation_euler.x, arm.rotation_euler.y, arm.rotation_euler.z], (0.6, 0.0, 0.6)))  # the pose kept (float32)

    def test_strip_plays_the_action_and_gives_the_file_back(self) -> None:
        rig, bar = rigged()
        scene = bpy.context.scene
        assert scene is not None
        pose = rig.pose
        assert pose is not None
        arm = pose.bones["arm"]
        arm.rotation_mode = 'XYZ'
        for frame, angle in ((0, 0.0), (10, 1.2)):
            arm.rotation_euler = (0.0, angle, 0.0)  # the bar swings down, seen from the front
            _ = arm.keyframe_insert("rotation_euler", frame=frame)
        data = rig.animation_data
        assert data is not None and data.action is not None
        action = data.action
        folder = Path(tempfile.mkdtemp())
        centre, radius = (0.5, 0.0, 1.0), 1.2
        sun = (-0.5, -1.0, 0.6)
        times = [0.0, 5.0 / 24.0, 10.0 / 24.0]
        # Unreal's shots, stood in for by Blender's own frames of the action.
        shots: list[dict[str, str]] = []
        coverage: list[npt.NDArray[np.bool_]] = []
        for index, time in enumerate(times):
            scene.frame_set(round(time * 24.0))
            buffer = snapshot.gbuffer([bar], "front", size=gym.SIZE, attributes=toon.gbuffer_attributes([bar]),
                                      bounds=(centre, radius))
            lit = toon.shade(buffer, light=sun, outlines=False)[::-1].astype(np.float64) / 255.0
            covered = (buffer.tri >= 0)[::-1]
            coverage.append(covered)
            shots.append({"view": "front", "time": str(time),
                          "lit": str(image.write(folder / f"lit{index}.png", lit, origin="TOP")),
                          "mask": str(image.write(folder / f"mask{index}.png", covered.astype(np.float64), origin="TOP"))})
        self.assertFalse(np.array_equal(coverage[0], coverage[2]))  # the action shows from the front

        # The file as someone left it: no action, a pose of their own, another frame.
        data.action = None
        arm.rotation_euler = (0.3, 0.0, 0.0)
        scene.frame_set(3)
        manifest = {"name": "Bar", "units": {"per_meter": 100.0}, "fps": 24.0,
                    "files": [{"role": "mesh", "meshes": [{"object": "Bar"}]}]}
        animation = {"action": action.name, "file": "A_Bar.fbx", "frames": 11, "start": 0, "end": 10}
        sphere = ([float(v) for v in gym.UE_AXES @ np.array(centre) * 100.0], radius * 100.0)
        preset = {"name": "test", "sun": [float(v) for v in gym.UE_AXES @ np.array(sun)]}
        view: gym.View = ("front", (0.0, -1.0, 0.0), (0.0, 0.0, 1.0))
        frames, sheet = gym._blender_strip(manifest, animation, view, times, shots, sphere, preset, folder)  # pyright: ignore[reportPrivateUsage]
        self.assertEqual([entry["frame"] for entry in frames], [0.0, 5.0, 10.0])
        self.assertEqual([entry["iou"] for entry in frames], [1.0, 1.0, 1.0])
        self.assertEqual([entry["share_delta"] for entry in frames], [0.0, 0.0, 0.0])
        self.assertTrue(all(entry["passed"] for entry in frames))
        self.assertTrue(Path(sheet).is_file())
        self.assertIsNone(data.action)  # given back
        self.assertTrue(np.allclose([arm.rotation_euler.x, arm.rotation_euler.y, arm.rotation_euler.z], (0.3, 0.0, 0.0)))
        self.assertEqual(scene.frame_current, 3)
        self.assertEqual([entry["unreal_still"] for entry in frames], [False, False, False])

    def test_playing_gives_every_keyed_property_back(self) -> None:
        # The action also keys a custom property of the bone (an IK/FK switch, say) and the rig's own
        # place: after the strip they are as the file had them, not as its last time left them.
        rig, bar = rigged()
        pose = rig.pose
        assert pose is not None
        arm = pose.bones["arm"]
        for frame, value in ((0, 0.0), (10, 1.0)):
            arm["ik"] = value
            _ = arm.keyframe_insert('["ik"]', frame=frame)
            rig.location.x = value * 0.5
            _ = rig.keyframe_insert("location", index=0, frame=frame)
        data = rig.animation_data
        assert data is not None and data.action is not None
        action = data.action
        data.action = None
        arm["ik"] = 0.3
        rig.location.x = 0.25
        with gym._playing([bar], action.name) as at:  # pyright: ignore[reportPrivateUsage]
            at(10.0)
            self.assertAlmostEqual(cast(float, arm["ik"]), 1.0)  # it plays them
            self.assertAlmostEqual(rig.location.x, 0.5)
        self.assertAlmostEqual(cast(float, arm["ik"]), 0.3)
        self.assertAlmostEqual(rig.location.x, 0.25)

    def test_strip_fails_an_unreal_that_holds_still(self) -> None:
        # Unreal shows the first time's pose at every time while Blender's bar moves a little: each
        # IoU is above STRIP_IOU, but the times after the first did not move in Unreal.
        rig, bar = rigged()
        scene = bpy.context.scene
        assert scene is not None
        pose = rig.pose
        assert pose is not None
        arm = pose.bones["arm"]
        arm.rotation_mode = 'XYZ'
        for frame, angle in ((0, 0.0), (10, 0.01)):
            arm.rotation_euler = (angle, 0.0, 0.0)  # a swing seen from the front, not a roll
            _ = arm.keyframe_insert("rotation_euler", frame=frame)
        data = rig.animation_data
        assert data is not None and data.action is not None
        action = data.action
        folder = Path(tempfile.mkdtemp())
        centre, radius = (0.5, 0.0, 1.0), 1.2
        sun = (-0.5, -1.0, 0.6)
        scene.frame_set(0)
        buffer = snapshot.gbuffer([bar], "front", size=gym.SIZE, attributes=toon.gbuffer_attributes([bar]),
                                  bounds=(centre, radius))
        lit = toon.shade(buffer, light=sun, outlines=False)[::-1].astype(np.float64) / 255.0
        covered = (buffer.tri >= 0)[::-1]
        still = {"view": "front", "lit": str(image.write(folder / "lit.png", lit, origin="TOP")),
                 "mask": str(image.write(folder / "mask.png", covered.astype(np.float64), origin="TOP"))}
        times = [0.0, 5.0 / 24.0, 10.0 / 24.0]
        shots = [{**still, "time": str(time)} for time in times]
        manifest = {"name": "Bar", "units": {"per_meter": 100.0}, "fps": 24.0,
                    "files": [{"role": "mesh", "meshes": [{"object": "Bar"}]}]}
        animation = {"action": action.name, "file": "A_Bar.fbx", "frames": 11, "start": 0, "end": 10}
        sphere = ([float(v) for v in gym.UE_AXES @ np.array(centre) * 100.0], radius * 100.0)
        preset = {"name": "test", "sun": [float(v) for v in gym.UE_AXES @ np.array(sun)]}
        view: gym.View = ("front", (0.0, -1.0, 0.0), (0.0, 0.0, 1.0))
        frames, _sheet = gym._blender_strip(manifest, animation, view, times, shots, sphere, preset, folder)  # pyright: ignore[reportPrivateUsage]
        self.assertTrue(all(entry["iou"] >= gym.STRIP_IOU for entry in frames), [entry["iou"] for entry in frames])
        self.assertEqual([entry["unreal_still"] for entry in frames], [False, True, True])
        self.assertEqual([entry["passed"] for entry in frames], [True, False, False])


if __name__ == "__main__":
    _ = unittest.main()
