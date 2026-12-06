# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""The lookdev gym's Blender side (``tools/agent/unreal/gym.py``), with no Unreal: Blender's views
of the export's objects at rest, without outlines, on the sphere both programs frame."""

import sys
import tempfile
import unittest
from pathlib import Path
from typing import override

import bmesh
import bpy
import numpy as np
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


if __name__ == "__main__":
    _ = unittest.main()
