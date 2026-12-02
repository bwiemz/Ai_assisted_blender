# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# pyright: reportUninitializedInstanceVariable=false

"""Animation layers: ``agent.anim_layers`` stacks NLA tracks and keys poses through their blend."""

import math
import unittest
from collections.abc import Sequence
from typing import Any, override

import bpy
from agent import anim_layers
from mathutils import Quaternion, Vector

BONES = (("root", None, (0.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
         ("spine", "root", (0.0, 0.0, 1.0), (0.0, 0.0, 2.0)),
         ("head", "spine", (0.0, 0.0, 2.0), (0.0, 0.0, 2.5)))


def rig(name: str = "Rig") -> bpy.types.Object:
    """Three bones (quaternion rotation) and a base action keyed on frames 1 and 24."""
    data = bpy.data.armatures.new(name)
    obj = bpy.data.objects.new(name, data)
    bpy.context.scene.collection.objects.link(obj)
    bpy.context.view_layer.objects.active = obj
    _ = bpy.ops.object.mode_set(mode='EDIT')
    for bone, parent, head, tail in BONES:
        edit = data.edit_bones.new(bone)
        edit.head, edit.tail = head, tail
        if parent is not None:
            edit.parent = data.edit_bones[parent]
    _ = bpy.ops.object.mode_set(mode='OBJECT')
    pose = obj.pose
    assert pose is not None
    for frame, turn, lift in ((1, 0.0, 0.0), (24, 0.6, 0.3)):
        spine, head, root = pose.bones["spine"], pose.bones["head"], pose.bones["root"]
        spine.rotation_quaternion = Quaternion((1.0, 0.0, 0.0), turn)
        head.rotation_quaternion = Quaternion((0.0, 0.0, 1.0), -turn)
        root.location = (0.0, lift, 0.0)
        for bone, prop in ((spine, "rotation_quaternion"), (head, "rotation_quaternion"), (root, "location")):
            _ = bone.keyframe_insert(prop, frame=frame)
    for bone in pose.bones:  # the rest pose, so nothing but the animation sets the values read
        bone.location, bone.rotation_quaternion, bone.scale = (0, 0, 0), (1, 0, 0, 0), (1, 1, 1)
    return obj


def wxyz(q: Quaternion) -> tuple[float, float, float, float]:
    return (q.w, q.x, q.y, q.z)


def quat(value: Sequence[float]) -> Quaternion:
    return Quaternion(tuple(value))


def assert_bone(case: unittest.TestCase, got: dict[str, Any], want: dict[str, Any], *, atol: float = 1e-5) -> None:
    for key in ("location", "scale"):
        if key in want:
            for g, w in zip(got[key], want[key], strict=True):
                case.assertAlmostEqual(g, w, delta=atol, msg=key)
    if "rotation" in want:
        case.assertLess(quat(got["rotation"]).rotation_difference(quat(want["rotation"])).angle, 1e-4)


class AnimLayersTest(unittest.TestCase):
    @override
    def setUp(self) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        scene = bpy.context.scene
        scene.frame_start, scene.frame_end = 1, 24

    def test_add_layer_pushes_base(self) -> None:
        obj = rig()
        base = obj.animation_data.action  # pyright: ignore[reportOptionalMemberAccess]
        assert base is not None
        before = {f: anim_layers.evaluate(obj, f) for f in (1, 12)}
        self.assertEqual(anim_layers.add_layer(obj, "Fix"), "Fix")
        found = anim_layers.layers(obj)
        self.assertEqual([(entry["name"], entry["mode"]) for entry in found], [("Base", "OVERRIDE"), ("Fix", "ADDITIVE")])
        self.assertEqual(found[0]["action"], base.name)
        self.assertIsNone(obj.animation_data.action)  # pyright: ignore[reportOptionalMemberAccess]
        for frame, pose in before.items():
            after = anim_layers.evaluate(obj, frame)
            for bone in pose:
                assert_bone(self, after[bone], pose[bone], atol=1e-6)

    def test_key_hits_target(self) -> None:
        target = {"location": (0.1, 0.2, 0.3), "rotation": wxyz(Quaternion((0.3, 1.0, 0.2), 0.8)),
                  "scale": (1.2, 0.9, 1.1)}
        for mode in anim_layers.MODES:
            for weight in (1.0, 0.5):
                with self.subTest(mode=mode, weight=weight):
                    bpy.ops.wm.read_factory_settings(use_empty=True)
                    obj = rig()
                    before = {f: anim_layers.evaluate(obj, f) for f in (1, 20)}
                    _ = anim_layers.add_layer(obj, "L", mode=mode, weight=weight)
                    report = anim_layers.key(obj, "L", 10, {"spine": target})
                    self.assertLess(report["error"], 1e-5)
                    assert_bone(self, anim_layers.evaluate(obj, 10)["spine"], target)
                    for frame, pose in before.items():  # bones the layer does not key play as before
                        after = anim_layers.evaluate(obj, frame)
                        for bone in ("root", "head"):
                            assert_bone(self, after[bone], pose[bone], atol=1e-6)

    def test_layers_above_still_apply(self) -> None:
        obj = rig()
        _ = anim_layers.add_layer(obj, "Low")
        _ = anim_layers.add_layer(obj, "High")
        below = anim_layers.evaluate(obj, 10)["spine"]
        lifted = {"location": (below["location"][0], below["location"][1], below["location"][2] + 0.5)}
        _ = anim_layers.key(obj, "High", 10, {"spine": lifted})
        target = {"location": (0.2, -0.1, 0.4), "rotation": wxyz(Quaternion((0.0, 1.0, 0.0), 0.5))}
        _ = anim_layers.key(obj, "Low", 10, {"spine": target})
        assert_bone(self, anim_layers.evaluate(obj, 10, upto="Low")["spine"], target)
        on_top = {"location": (0.2, -0.1, 0.9), "rotation": target["rotation"]}
        assert_bone(self, anim_layers.evaluate(obj, 10)["spine"], on_top)
        _ = anim_layers.set_layer(obj, "High", mute=True)
        assert_bone(self, anim_layers.evaluate(obj, 10)["spine"], target)

    def test_override_masks_channels(self) -> None:
        obj = rig()
        before = {f: anim_layers.evaluate(obj, f)["head"] for f in (1, 12, 24)}
        _ = anim_layers.add_layer(obj, "Arm", mode="OVERRIDE", bones=["spine"])
        _ = anim_layers.key(obj, "Arm", 12, {"spine": {"rotation": (1.0, 0.0, 0.0, 0.0)}})
        for frame, head in before.items():
            assert_bone(self, anim_layers.evaluate(obj, frame)["head"], head, atol=1e-6)
            assert_bone(self, anim_layers.evaluate(obj, frame)["spine"], {"rotation": (1.0, 0.0, 0.0, 0.0)})
        with self.assertRaisesRegex(ValueError, "head"):
            _ = anim_layers.key(obj, "Arm", 12, {"head": {"rotation": (1.0, 0.0, 0.0, 0.0)}})

    def test_weight_and_solo(self) -> None:
        obj = rig()
        base = {f: anim_layers.evaluate(obj, f)["spine"]["location"] for f in (5, 5.5)}
        _ = anim_layers.add_layer(obj, "Sway")
        moved = Vector(base[5]) + Vector((1.0, 0.0, 0.0))
        _ = anim_layers.key(obj, "Sway", 5, {"spine": {"location": moved.to_tuple()}})
        anim_layers.set_weight(obj, "Sway", 0.0, frame=1)
        anim_layers.set_weight(obj, "Sway", 1.0, frame=10)
        half = anim_layers.evaluate(obj, 5.5)["spine"]["location"]
        self.assertAlmostEqual(half[0] - base[5.5][0], 0.5, delta=1e-3)

        anim_layers.set_weight(obj, "Sway", 1.0)
        _ = anim_layers.add_layer(obj, "Lean")
        leaned = Vector(anim_layers.evaluate(obj, 5)["spine"]["location"]) + Vector((0.0, 0.0, 2.0))
        _ = anim_layers.key(obj, "Lean", 5, {"spine": {"location": leaned.to_tuple()}})
        _ = anim_layers.set_layer(obj, "Lean", solo=True)
        soloed = anim_layers.evaluate(obj, 5)["spine"]["location"]  # Base and Lean, not Sway
        self.assertAlmostEqual(soloed[0] - base[5][0], 0.0, delta=1e-5)
        self.assertAlmostEqual(soloed[2] - base[5][2], 2.0, delta=1e-5)
        self.assertEqual([e["name"] for e in anim_layers.layers(obj) if e["solo"]], ["Lean"])
        _ = anim_layers.set_layer(obj, "Lean", solo=False)
        both = anim_layers.evaluate(obj, 5)["spine"]["location"]
        self.assertAlmostEqual(both[0] - base[5][0], 1.0, delta=1e-5)

    def test_refusals(self) -> None:
        obj = rig()
        _ = anim_layers.add_layer(obj, "Fix")
        with self.assertRaisesRegex(ValueError, "already"):
            _ = anim_layers.add_layer(obj, "Fix")
        with self.assertRaisesRegex(ValueError, "Nope"):
            _ = anim_layers.key(obj, "Nope", 1, {"spine": {"location": (0, 0, 0)}})
        with self.assertRaisesRegex(ValueError, "mode"):
            _ = anim_layers.add_layer(obj, "Odd", mode="MULTIPLY")
        pose = obj.pose
        assert pose is not None
        pose.bones["head"].rotation_mode = 'AXIS_ANGLE'
        with self.assertRaisesRegex(ValueError, "head.*axis-angle"):
            _ = anim_layers.key(obj, "Fix", 1, {"head": {"location": (0, 0, 0)}})
        pose.bones["head"].rotation_mode = 'QUATERNION'
        _ = anim_layers.set_layer(obj, "Fix", lock=True)
        with self.assertRaisesRegex(ValueError, "locked"):
            _ = anim_layers.key(obj, "Fix", 1, {"spine": {"location": (0, 0, 0)}})
        _ = anim_layers.set_layer(obj, "Fix", lock=False, mute=True)
        with self.assertRaisesRegex(ValueError, "muted"):
            _ = anim_layers.key(obj, "Fix", 1, {"spine": {"location": (0, 0, 0)}})
        _ = anim_layers.set_layer(obj, "Fix", mute=False, weight=0.0)
        with self.assertRaisesRegex(ValueError, "weight"):
            _ = anim_layers.key(obj, "Fix", 1, {"spine": {"location": (0, 0, 0)}})
        animation = obj.animation_data
        assert animation is not None
        animation.action = bpy.data.actions.new("Loose")
        with self.assertRaisesRegex(ValueError, "active action"):
            _ = anim_layers.layers(obj)
        animation.action = None

        other = rig("Other")
        animation = other.animation_data
        assert animation is not None
        track = animation.nla_tracks.new()
        track.name = "Mine"
        with self.assertRaisesRegex(ValueError, "Mine"):
            _ = anim_layers.add_layer(other, "Fix")

        tweaked = rig("Tweaked")
        _ = anim_layers.add_layer(tweaked, "Fix")
        animation = tweaked.animation_data
        assert animation is not None
        top = animation.nla_tracks[-1]
        animation.nla_tracks.active = top
        top.strips[0].select = True
        animation.use_tweak_mode = True
        self.assertTrue(animation.use_tweak_mode)
        with self.assertRaisesRegex(ValueError, "tweak"):
            _ = anim_layers.key(tweaked, "Fix", 1, {"spine": {"location": (0, 0, 0)}})
        animation.use_tweak_mode = False
        self.assertTrue(math.isfinite(anim_layers.layers(tweaked)[1]["weight"]))


if __name__ == "__main__":
    unittest.main()
