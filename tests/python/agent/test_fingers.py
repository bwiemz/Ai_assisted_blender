# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""``agent.rig.fingers``: a hand's bones lie in its fingers, and each finger goes with its own."""

import math
import unittest
from collections.abc import Mapping
from typing import cast, override

import bpy
import numpy as np
import numpy.typing as npt
from agent import hero, rig, skin
from agent._posing import evaluated_positions, posing
from mathutils import Euler, Vector

Floats = npt.NDArray[np.float64]
FINGERS = ("thumb", "index", "middle", "ring", "pinky")


def bones_of(armature: bpy.types.Object) -> bpy.types.ArmatureBones:
    return cast(bpy.types.Armature, armature.data).bones


def weight(obj: bpy.types.Object, name: str) -> Floats:
    """How much of each vertex goes with a bone."""
    group = obj.vertex_groups[name]
    out = np.zeros(len(cast(bpy.types.Mesh, obj.data).vertices))
    for v in cast(bpy.types.Mesh, obj.data).vertices:
        for entry in v.groups:
            if entry.group == group.index:
                out[v.index] = entry.weight
    return out


class FingersTest(unittest.TestCase):
    @classmethod
    @override
    def setUpClass(cls) -> None:
        _ = bpy.ops.wm.read_homefile(use_empty=True, use_factory_startup=True)
        _ = hero.base_character(name="Figure", height=1.6)

    @property
    def body(self) -> bpy.types.Object:
        return bpy.data.objects["Figure"]

    @property
    def armature(self) -> bpy.types.Object:
        return bpy.data.objects["Figure_rig"]

    def curled(self, degrees: Mapping[str, float]) -> Floats:
        """Where the body's points are with some bones curled."""
        asked = skin.resolve_pose(self.armature, {name: ("curl", much) for name, much in degrees.items()})
        with posing(self.armature, self.body) as pose:
            pose({name: Euler([math.radians(a) for a in turn]).to_matrix() for name, turn in asked.items()})
            return evaluated_positions(self.body)

    def test_each_bone_lies_in_its_finger(self) -> None:
        places = evaluated_positions(self.body)[:len(cast(bpy.types.Mesh, self.body.data).vertices)]
        for side in "lr":
            for finger in FINGERS:
                for joint in (1, 2, 3):
                    name = f"{finger}_{joint:02d}_{side}"
                    bone = bones_of(self.armature)[name]
                    own = weight(self.body, name) > 0.5
                    self.assertGreater(int(own.sum()), 12, name)
                    head, tail = (np.array(self.armature.matrix_world @ at) for at in (bone.head_local, bone.tail_local))
                    along = (tail - head) / np.linalg.norm(tail - head)
                    if (finger, joint) == ("thumb", 1):
                        continue  # the ball of the thumb is thicker on the palm's side
                    off = (places[own] - head) - ((places[own] - head) @ along)[:, None] * along
                    self.assertLess(float(np.linalg.norm(off.mean(axis=0))), 0.005, name)

    def test_a_bent_finger_keeps_its_form(self) -> None:
        """Every finger closed: none is crushed, none takes its neighbour along, the tips come to the palm."""
        mesh = cast(bpy.types.Mesh, self.body.data)
        ends = np.array([edge.vertices[:] for edge in mesh.edges])
        own = {finger: np.sum([weight(self.body, f"{finger}_{joint:02d}_l") for joint in (1, 2, 3)], axis=0) > 0.9 for finger in FINGERS}
        for finger, theirs in own.items():
            for other in FINGERS:
                if other != finger:
                    self.assertFalse((theirs & own[other]).any())
        rest = self.curled({})
        long = np.linalg.norm(rest[ends[:, 0]] - rest[ends[:, 1]], axis=1)
        bent = self.curled({f"{finger}_{joint:02d}_l": 75.0 for finger in FINGERS[1:] for joint in (1, 2, 3)})
        now = np.linalg.norm(bent[ends[:, 0]] - bent[ends[:, 1]], axis=1)
        for finger in FINGERS[1:]:
            mine = own[finger][ends].all(axis=1)
            self.assertGreater(int(mine.sum()), 60)
            self.assertGreater(float(np.median(now[mine] / long[mine])), 0.9, finger)
            self.assertLess(float((now[mine] < 0.3 * long[mine]).mean()), 0.03, finger)
            tip = weight(self.body, f"{finger}_03_l") > 0.9
            palm = np.array(self.armature.matrix_world @ bones_of(self.armature)[f"{finger}_metacarpal_l"].head_local.lerp(
                bones_of(self.armature)[f"{finger}_01_l"].head_local, 0.6))
            self.assertLess(float(np.linalg.norm(bent[tip].mean(axis=0) - palm)), 0.045, finger)
        thumb = own["thumb"]
        self.assertLess(float(np.linalg.norm(bent[thumb] - rest[thumb], axis=1).max()), 0.002)

    def test_a_thumb_curls_over_the_palm(self) -> None:
        bones = bones_of(self.armature)
        ring = np.array(self.armature.matrix_world @ bones["ring_01_l"].head_local)
        tip = weight(self.body, "thumb_03_l") > 0.9
        before = self.curled({})[tip].mean(axis=0)
        after = self.curled({f"thumb_{joint:02d}_l": 25.0 for joint in (1, 2, 3)})[tip].mean(axis=0)
        self.assertLess(float(np.linalg.norm(after - ring)), float(np.linalg.norm(before - ring)) - 0.01)

    def test_weights_still_sum_to_one_and_the_wrist_is_as_it_was(self) -> None:
        names = [bone.name for bone in bones_of(self.armature) if bone.use_deform and bone.name in self.body.vertex_groups]
        total = np.sum([weight(self.body, name) for name in names], axis=0)
        np.testing.assert_allclose(total, 1.0, atol=1e-4)
        arm = weight(self.body, "lowerarm_l")
        told = rig.bind_fingers(self.body, self.armature)
        self.assertEqual(told["hands"], ["hand_l", "hand_r"])
        np.testing.assert_allclose(weight(self.body, "lowerarm_l"), arm, atol=1e-6)

    def test_what_is_no_hand_keeps_the_average_layout(self) -> None:
        markers = {"wrist_l": Vector((0.4, 0.0, 1.0)), "hand_tip_l": Vector((0.6, 0.0, 1.0)),
                   "wrist_r": Vector((-0.4, 0.0, 1.0)), "hand_tip_r": Vector((-0.6, 0.0, 1.0))}
        mesh = bpy.data.meshes.new("Mitten")
        points = [(x / 20.0 * 1.2 - 0.6, 0.05 * np.cos(np.pi * k / 6), 1.0 + 0.03 * np.sin(np.pi * k / 6)) for x in range(21) for k in range(12)]
        mesh.from_pydata(points, [], [(x * 12 + k, x * 12 + (k + 1) % 12, x * 12 + 12 + (k + 1) % 12, x * 12 + 12 + k) for x in range(20) for k in range(12)])
        mitten = bpy.data.objects.new("Mitten", mesh)
        bpy.context.scene.collection.objects.link(mitten)
        self.assertEqual(rig.finger_markers(mitten, markers), {})
        with self.assertRaisesRegex(ValueError, "hand_tip_r missing"):
            _ = rig.finger_markers(mitten, {name: at for name, at in markers.items() if name != "hand_tip_r"})
        with self.assertRaisesRegex(TypeError, "not a mesh"):
            _ = rig.finger_markers(self.armature, markers)
        with self.assertRaisesRegex(TypeError, "not an armature"):
            _ = rig.bind_fingers(self.body, mitten)
        with self.assertRaisesRegex(ValueError, "resolution"):
            _ = rig.bind_fingers(self.body, self.armature, resolution=2)


if __name__ == "__main__":
    _ = unittest.main()
