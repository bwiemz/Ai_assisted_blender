# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# pyright: reportUninitializedInstanceVariable=false

"""Animation layers: ``agent.anim_layers`` stacks NLA tracks and keys poses through their blend."""

import math
import time
import unittest
from collections.abc import Sequence
from typing import Any, override

import bpy
from agent import anim_layers
from bpy_extras import anim_utils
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


def fcurves(action: bpy.types.Action, obj: bpy.types.Object) -> list[Any]:
    slot = next(s for s in action.slots if s.name_display == obj.name)
    bag = anim_utils.action_get_channelbag_for_slot(action, slot)
    return [] if bag is None else list(bag.fcurves)


def layered(obj: bpy.types.Object) -> None:
    """Base, an ADDITIVE "Sway" keyed on frames 4, 8 and 16 and an OVERRIDE "Fix" at half weight on frame 12."""
    _ = anim_layers.add_layer(obj, "Sway")
    _ = anim_layers.add_layer(obj, "Fix", mode="OVERRIDE", weight=0.5)
    for frame, lift, turn in ((4, 0.3, 0.0), (8, 0.0, 0.4), (16, -0.2, -0.3)):
        spine = anim_layers.evaluate(obj, frame, upto="Sway")["spine"]
        location = Vector(spine["location"]) + Vector((lift, 0.0, 0.0))
        rotation = quat(spine["rotation"]) @ Quaternion((0.0, 0.0, 1.0), turn)
        _ = anim_layers.key(obj, "Sway", frame, {"spine": {"location": location.to_tuple(), "rotation": wxyz(rotation)}})
    _ = anim_layers.key(obj, "Fix", 12, {"head": {"rotation": wxyz(Quaternion((1.0, 0.0, 0.0), 0.4)),
                                                  "location": (0.0, 0.1, 0.0)}})


def played(obj: bpy.types.Object, frame: int) -> dict[str, dict[str, tuple[float, ...]]]:
    """Every bone's channels at ``frame``, the object's active action playing from the rest pose."""
    pose = obj.pose
    assert pose is not None
    for bone in pose.bones:
        bone.location, bone.rotation_quaternion, bone.scale = (0, 0, 0), (1, 0, 0, 0), (1, 1, 1)
    bpy.context.scene.frame_set(frame)
    return {bone.name: {"location": bone.location.to_tuple(), "rotation": wxyz(bone.rotation_quaternion),
                        "scale": bone.scale.to_tuple()} for bone in pose.bones}


def assert_bone(case: unittest.TestCase, got: dict[str, Any], want: dict[str, Any], *, atol: float = 1e-5) -> None:
    for key in ("location", "scale"):
        if key in want:
            for g, w in zip(got[key], want[key], strict=True):
                case.assertAlmostEqual(g, w, delta=atol, msg=key)
    if "rotation" in want:  # the same rotation: unit quaternions equal up to sign (acos near 1 is too coarse)
        g, w = quat(got["rotation"]).normalized(), quat(want["rotation"]).normalized()
        sign = 1.0 if g.dot(w) >= 0.0 else -1.0
        for a, b in zip(wxyz(g), wxyz(w), strict=True):
            case.assertAlmostEqual(a, sign * b, delta=atol, msg="rotation")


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

    def test_merge_all_matches_stack(self) -> None:
        obj = rig()
        twin = rig("Twin")  # plays the same action: the merge must leave it alone
        original = obj.animation_data.action  # pyright: ignore[reportOptionalMemberAccess]
        assert original is not None and twin.animation_data is not None
        twin.animation_data.action = original
        curves = [len(curve.keyframe_points) for curve in fcurves(original, obj)]
        layered(obj)
        before = {f: anim_layers.evaluate(obj, f) for f in range(1, 25)}
        merged = anim_layers.merge(obj)
        animation = obj.animation_data
        assert animation is not None
        self.assertEqual(len(animation.nla_tracks), 0)
        self.assertIs(animation.action, merged)
        self.assertIsNot(merged, original)
        self.assertEqual([len(curve.keyframe_points) for curve in fcurves(original, obj)], curves)
        self.assertIsNone(original.get("agent_anim_layer"))
        self.assertIsNone(merged.get("agent_anim_layer"))
        self.assertEqual(anim_layers.layers(obj), [])
        for frame, pose in before.items():
            after = anim_layers.evaluate(obj, frame)
            for bone in pose:
                with self.subTest(frame=frame, bone=bone):
                    assert_bone(self, after[bone], pose[bone])

    def test_merge_some_layers(self) -> None:
        obj = rig()
        base = obj.animation_data.action  # pyright: ignore[reportOptionalMemberAccess]
        assert base is not None
        layered(obj)
        with self.assertRaisesRegex(ValueError, "Sway"):  # Sway plays between them
            _ = anim_layers.merge(obj, ["Base", "Fix"])
        before = {f: anim_layers.evaluate(obj, f) for f in range(1, 25)}
        merged = anim_layers.merge(obj, ["Sway", "Fix"], name="Sway+Fix")
        self.assertEqual(merged.name, "Sway+Fix")
        found = anim_layers.layers(obj)
        self.assertEqual([(e["name"], e["mode"], e["action"]) for e in found],
                         [("Base", "OVERRIDE", base.name), ("Sway", "ADDITIVE", "Sway+Fix")])
        self.assertIsNone(bpy.data.actions.get("Rig|Fix"))
        for frame, pose in before.items():  # an OVERRIDE at half weight over an ADDITIVE, as one ADDITIVE
            after = anim_layers.evaluate(obj, frame)
            for bone in pose:
                with self.subTest(frame=frame, bone=bone):
                    assert_bone(self, after[bone], pose[bone])

    def test_merge_keep_keys(self) -> None:
        obj = rig()
        layered(obj)
        frames = (1, 4, 8, 12, 16, 24)  # Base keys 1 and 24, Sway 4, 8 and 16, Fix 12
        before = {f: anim_layers.evaluate(obj, f) for f in frames}
        merged = anim_layers.merge(obj, keep_keys=True)
        keyed = sorted({round(point.co.x, 3) for curve in fcurves(merged, obj) for point in curve.keyframe_points})
        self.assertEqual(keyed, list(frames))
        for frame, pose in before.items():
            after = anim_layers.evaluate(obj, frame)
            for bone in pose:
                with self.subTest(frame=frame, bone=bone):
                    assert_bone(self, after[bone], pose[bone])

    def test_extract_round_trip(self) -> None:
        obj = rig()
        animation = obj.animation_data
        assert animation is not None and animation.action is not None
        base = animation.action
        take = base.copy()
        assert isinstance(take, bpy.types.Action)
        take.name = "Take"
        animation.action = take
        pose = obj.pose
        assert pose is not None
        edits = ((5, "spine", "rotation_quaternion", Quaternion((0.0, 1.0, 0.0), 0.7)),
                 (12, "root", "location", Vector((0.2, 0.1, -0.1))),
                 (20, "head", "rotation_quaternion", Quaternion((0.0, 0.0, 1.0), 1.0)))
        for frame, bone, prop, value in edits:
            setattr(pose.bones[bone], prop, value)
            _ = pose.bones[bone].keyframe_insert(prop, frame=frame)
        wanted = {f: played(obj, f) for f in range(1, 25)}
        animation.action = base
        self.assertEqual(anim_layers.extract(obj, take, name="Edit"), "Edit")
        self.assertEqual([(e["name"], e["mode"]) for e in anim_layers.layers(obj)],
                         [("Base", "OVERRIDE"), ("Edit", "ADDITIVE")])
        for frame, poses in wanted.items():
            got = anim_layers.evaluate(obj, frame)
            for bone in poses:
                with self.subTest(frame=frame, bone=bone):
                    # 1e-4: the NLA's Combine raises a quaternion to its weight through a float acos,
                    # which turns a small delta (the take close to Base) by up to ~3e-5 rad.
                    assert_bone(self, got[bone], poses[bone], atol=1e-4)
        with self.assertRaisesRegex(ValueError, "already"):
            _ = anim_layers.extract(obj, "Take", name="Edit")

    def test_failed_calls_change_nothing(self) -> None:
        obj = rig()
        animation = obj.animation_data
        assert animation is not None and obj.pose is not None
        base = animation.action
        for call in (lambda: anim_layers.add_layer(obj, "X", index=5), lambda: anim_layers.add_layer(obj, "X", index=0),
                     lambda: anim_layers.add_layer(obj, "Base")):
            with self.assertRaises(ValueError):
                _ = call()
            self.assertEqual(len(animation.nla_tracks), 0)
            self.assertIs(animation.action, base)

        _ = anim_layers.add_layer(obj, "Fix")
        strip = animation.nla_tracks["Fix"].strips[0]
        for call in (lambda: anim_layers.set_layer(obj, "Fix", mode="OVERRIDE", weight=5.0),
                     lambda: anim_layers.set_layer(obj, "Fix", mode="OVERRIDE", bones=["nope"]),
                     lambda: anim_layers.set_layer(obj, "Fix", weight=0.5, mute="x"),  # pyright: ignore[reportArgumentType]
                     lambda: anim_layers.set_layer(obj, "Fix", lock="false")):  # pyright: ignore[reportArgumentType]
            with self.assertRaises((ValueError, TypeError)):
                _ = call()
            entry = anim_layers.layers(obj)[1]
            self.assertEqual((entry["mode"], entry["weight"], entry["mute"], entry["lock"]), ("ADDITIVE", 1.0, False, False))
            self.assertEqual(strip.blend_type, 'COMBINE')

        action = bpy.data.actions[anim_layers.layers(obj)[1]["action"]]
        with self.assertRaisesRegex(ValueError, "head"):  # spine is sound, head is not: nothing is keyed
            _ = anim_layers.key(obj, "Fix", 3, {"spine": {"location": (0.1, 0.0, 0.0)}, "head": {"rotation": (1.0, 0.0, 0.0)}})
        self.assertEqual(fcurves(action, obj), [])

        other = rig("Other")  # Base squashes head to nothing, so no ADDITIVE layer can scale it back
        animation = other.animation_data
        assert animation is not None and other.pose is not None
        base = animation.action
        head = other.pose.bones["head"]
        head.scale = (0.0, 0.0, 0.0)
        _ = head.keyframe_insert("scale", frame=5)
        take = bpy.data.actions.new("Take")
        animation.action = take
        head.scale = (1.0, 1.0, 1.0)
        _ = head.keyframe_insert("scale", frame=5)
        animation.action = base
        with self.assertRaisesRegex(ValueError, "head.scale"):
            _ = anim_layers.extract(other, take, name="Up")
        self.assertEqual(len(animation.nla_tracks), 0)
        self.assertIs(animation.action, base)

    def test_unreachable_keys_raise(self) -> None:
        obj = rig()
        _ = anim_layers.add_layer(obj, "Low", weight=0.25)  # turns at most 90 degrees
        below = quat(anim_layers.evaluate(obj, 10, upto="Base")["spine"]["rotation"])
        with self.assertRaisesRegex(ValueError, "spine.*weight"):
            _ = anim_layers.key(obj, "Low", 10, {"spine": {"rotation": wxyz(below @ Quaternion((0.0, 0.0, 1.0), math.radians(150)))}})
        report = anim_layers.key(obj, "Low", 10, {"spine": {"rotation": wxyz(below @ Quaternion((0.0, 0.0, 1.0), math.radians(80)))}})
        self.assertLess(report["error"], 1e-4)
        for bad in (math.nan, math.inf):
            with self.assertRaisesRegex(ValueError, "finite"):
                _ = anim_layers.key(obj, "Low", 10, {"spine": {"location": (bad, 0.0, 0.0)}})
        _ = anim_layers.set_layer(obj, "Low", weight=1e-3)
        with self.assertRaisesRegex(ValueError, "spine.scale"):
            _ = anim_layers.key(obj, "Low", 10, {"spine": {"scale": (1e3, 1.0, 1.0)}})

    def test_sampling_is_bounded(self) -> None:
        obj = rig()
        layered(obj)
        start = time.monotonic()
        with self.assertRaisesRegex(ValueError, "step"):
            _ = anim_layers.merge(obj, step=1e-6)
        far = bpy.data.actions.new("Far")
        animation = obj.animation_data
        assert animation is not None
        bag = anim_utils.action_ensure_channelbag_for_slot(far, far.slots.new(id_type='OBJECT', name=obj.name))
        curve = bag.fcurves.new('pose.bones["root"].location', index=0)
        _ = curve.keyframe_points.insert(1.0, 0.0)
        _ = curve.keyframe_points.insert(3e7, 1.0)
        with self.assertRaisesRegex(ValueError, "frames"):
            _ = anim_layers.extract(obj, far, name="Far")
        self.assertLess(time.monotonic() - start, 0.5)  # refused before building millions of frames

    def test_evaluate_keeps_pose(self) -> None:
        obj = rig()
        pose = obj.pose
        assert pose is not None
        head, root = pose.bones["head"], pose.bones["root"]
        head.scale = (1.5, 1.5, 1.5)  # nothing animates head scale: a manual pose the calls must leave
        root.rotation_mode = 'AXIS_ANGLE'
        root.rotation_axis_angle.foreach_set((0.5, 0.0, 0.0, 1.0))
        _ = anim_layers.add_layer(obj, "Fix")
        played = anim_layers.evaluate(obj, 5)
        self.assertEqual(played["root"]["rotation"], (0.0, 0.0, 1.0, 0.0))  # axis-angle, as the NLA starts it
        _ = anim_layers.key(obj, "Fix", 5, {"spine": {"location": (0.1, 0.0, 0.0)}})
        _ = anim_layers.merge(obj, ["Fix"])
        self.assertEqual(head.scale.to_tuple(), (1.5, 1.5, 1.5))
        kept = [0.0] * 4
        root.rotation_axis_angle.foreach_get(kept)
        self.assertEqual(kept, [0.5, 0.0, 0.0, 1.0])


if __name__ == "__main__":
    unittest.main()
