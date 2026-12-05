# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# pyright: reportUninitializedInstanceVariable=false

"""``agent.motion.combat``: move timing, events, attacks, root motion, held timing and their export."""

import dataclasses
import json
import math
import tempfile
import unittest
from itertools import pairwise
from pathlib import Path
from typing import Any, cast, override

import bmesh
import bpy
from agent import export
from agent.motion import combat
from mathutils import Vector
from mocap_rigs import Body, armature_bones, build, key_walk, pose_bone, ue


def humanoid(*, root: bool = True) -> tuple[bpy.types.Object, Body]:
    body = Body(arm_angle=45.0, root=root)
    return build("Rig", ue, body), body


def add_sword(obj: bpy.types.Object, length: float = 0.8) -> str:
    """A sword bone held in the right hand, pointing on from it."""
    bpy.context.view_layer.objects.active = obj
    _ = bpy.ops.object.mode_set(mode='EDIT')
    data = obj.data
    assert isinstance(data, bpy.types.Armature)
    hand = data.edit_bones["hand_r"]
    sword = data.edit_bones.new("sword")
    sword.head = hand.tail
    sword.tail = hand.tail + (hand.tail - hand.head).normalized() * length
    sword.parent = hand
    _ = bpy.ops.object.mode_set(mode='OBJECT')
    pose_bone(obj, "sword").rotation_mode = 'QUATERNION'
    return "sword"


def skin_box(obj: bpy.types.Object) -> bpy.types.Object:
    """A box skinned to the hips, for a skeletal export."""
    mesh = bpy.data.meshes.new("Box")
    bm = bmesh.new()
    _ = bm.loops.layers.uv.new("UVMap")
    _ = bmesh.ops.create_cube(bm, size=0.3, calc_uvs=True)
    bmesh.ops.translate(bm, verts=list(bm.verts), vec=(0.0, 0.0, 1.0))
    bm.to_mesh(mesh)
    bm.free()
    box = bpy.data.objects.new("Box", mesh)
    bpy.context.scene.collection.objects.link(box)
    group = box.vertex_groups.new(name="pelvis")
    group.add([v.index for v in mesh.vertices], 1.0, 'REPLACE')
    modifier = box.modifiers.new("Armature", 'ARMATURE')
    assert isinstance(modifier, bpy.types.ArmatureModifier)
    modifier.object = obj
    return box


def world(obj: bpy.types.Object, name: str, frame: int, *, tail: bool = False) -> Vector:
    bpy.context.scene.frame_set(frame)
    bone = pose_bone(obj, name)
    return obj.matrix_world @ (bone.tail if tail else bone.head)


def pose_of(obj: bpy.types.Object, frame: int) -> dict[str, list[float]]:
    bpy.context.scene.frame_set(frame)
    pose = obj.pose
    assert pose is not None
    return {b.name: [*b.matrix.to_translation(), *b.matrix.to_quaternion()] for b in pose.bones}


def markers(action: bpy.types.Action) -> set[tuple[str, int]]:
    return {(m.name, m.frame) for m in action.pose_markers}


def curves(action: bpy.types.Action) -> list[Any]:
    return [c for layer in action.layers for strip in layer.strips for bag in cast(Any, strip).channelbags
            for c in bag.fcurves]


class MoveTest(unittest.TestCase):
    @override
    def setUp(self) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.context.scene.render.fps = 30

    def test_move_json(self) -> None:
        move = combat.Move("Slash", 8, 4, 14, cancel_windows=((14, 26, ("Kick", "Slash2")),), hit_frames=(9,),
                           events=((10, "sfx", {"sound": "swing"}),))
        self.assertEqual(move.length, 26)
        data = move.to_json()
        self.assertEqual(json.loads(json.dumps(data)), data)
        self.assertEqual(combat.Move.from_json(data), move)
        # MCP callers send lists for tuples.
        loose = combat.Move("Slash", 8, 4, 14, cancel_windows=cast(Any, [[14, 26, ["Kick", "Slash2"]]]),
                            hit_frames=cast(Any, [9]), events=cast(Any, [[10, "sfx", {"sound": "swing"}]]))
        self.assertEqual(loose, move)

    def test_move_bad_input(self) -> None:
        cases: list[tuple[dict[str, Any], type[Exception], str]] = [
            ({"name": ""}, ValueError, "name"),
            ({"startup": 1.5}, TypeError, "startup"),
            ({"active": 0}, ValueError, "active"),
            ({"recovery": -1}, ValueError, "recovery"),
            ({"hit_frames": (3,)}, ValueError, r"hit_frames\[0\]"),
            ({"hit_frames": (12,)}, ValueError, r"hit_frames\[0\]"),
            ({"cancel_windows": ((20, 30, ("Kick",)),)}, ValueError, r"cancel_windows\[0\]"),
            ({"cancel_windows": ((10, 5, ("Kick",)),)}, ValueError, r"cancel_windows\[0\]"),
            ({"cancel_windows": ((10, 12, "Kick"),)}, TypeError, r"cancel_windows\[0\]"),
            ({"events": ((40, "sfx", {}),)}, ValueError, r"events\[0\]"),
            ({"events": ((4, "sfx", {"x": math.nan}),)}, ValueError, r"events\[0\]\.data"),
            ({"events": ((4, "sfx", {"x": {1, 2}}),)}, ValueError, r"events\[0\]\.data"),
            ({"events": ((4, "", {}),)}, ValueError, r"events\[0\]"),
        ]
        base: dict[str, Any] = {"name": "Slash", "startup": 8, "active": 4, "recovery": 14}
        for change, error, message in cases:
            with self.subTest(change=change), self.assertRaisesRegex(error, message):
                _ = combat.Move(**{**base, **change})

    def test_mark(self) -> None:
        action = bpy.data.actions.new("Swing")
        obj = bpy.data.objects.new("E", None)
        bpy.context.scene.collection.objects.link(obj)
        for frame in (1, 31):
            obj.location.x = frame
            _ = obj.keyframe_insert("location", index=0, frame=frame)
        assert obj.animation_data is not None
        action = obj.animation_data.action
        assert action is not None
        move = combat.Move("Swing", 6, 3, 10, hit_frames=(7,), events=((2, "whoosh", {}),))
        combat.mark(action, move)
        self.assertEqual(markers(action), {("startup", 1), ("active", 7), ("hit", 8), ("recovery", 10),
                                           ("end", 20), ("ev:whoosh", 3)})
        self.assertEqual(combat.move_of(action), move)
        self.assertEqual(json.loads(action["agent_move"])["start"], 1)
        # Marking again replaces the move's markers, and keeps the others.
        mine = action.pose_markers.new("mine")
        mine.frame = 5
        combat.mark(action, dataclasses.replace(move, events=()))
        self.assertNotIn(("ev:whoosh", 3), markers(action))
        self.assertIn(("mine", 5), markers(action))
        with self.assertRaisesRegex(ValueError, "move"):
            combat.mark(action, combat.Move("Long", 10, 10, 20))  # 40 frames on a 30-frame action
        with self.assertRaisesRegex(TypeError, "action"):
            combat.mark(cast(Any, "Swing"), move)
        self.assertIsNone(combat.move_of(bpy.data.actions.new("Plain")))


class AttackTest(unittest.TestCase):
    @override
    def setUp(self) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.context.scene.render.fps = 30

    def test_attack_windows(self) -> None:
        obj, _ = humanoid()
        sword = add_sword(obj)
        action = combat.attack(obj, "SLASH_H", weapon_bone=sword)
        assert obj.animation_data is not None
        self.assertEqual(obj.animation_data.action, action)
        self.assertEqual(markers(action), {("startup", 0), ("active", 8), ("hit", 8), ("recovery", 12), ("end", 26)})
        self.assertEqual(tuple(round(f) for f in action.frame_range), (0, 26))
        move = combat.move_of(action)
        assert move is not None
        self.assertEqual((move.startup, move.active, move.recovery, move.hit_frames), (8, 4, 14, (8,)))
        # The blade moves fastest while the hit is live.
        tips = [world(obj, sword, f, tail=True) for f in range(27)]
        speeds = [(b - a).length for a, b in pairwise(tips)]
        fastest = max(range(len(speeds)), key=speeds.__getitem__)
        self.assertTrue(8 <= fastest < 12, f"fastest from frame {fastest}: {[round(s, 3) for s in speeds]}")

    def test_every_kind(self) -> None:
        obj, body = humanoid()
        bones = armature_bones(obj)
        hip_height = bones[body.slots["thigh_r"][0]].head_local.z
        for kind in combat.ATTACKS:
            with self.subTest(kind=kind):
                action = combat.attack(obj, kind)
                self.assertEqual(action.name, kind.title())
                self.assertEqual({name for name, _ in markers(action)}, {"startup", "active", "hit", "recovery", "end"})
                hand = body.slots["foot_r" if kind == "KICK" else "hand_r"][0]
                reach = [world(obj, hand, f, tail=True) for f in range(27)]
                travel = max((p - reach[0]).length for p in reach)
                self.assertGreater(travel, 0.3, f"{kind}: the striking limb hardly moves")
                if kind == "KICK":
                    self.assertGreater(world(obj, hand, 12).z, 0.6 * hip_height, "the kick stays low")
                if kind != "SPIN":  # a spin pivots on its feet
                    ankle = body.slots["foot_l"][0]
                    planted = [world(obj, ankle, f) for f in range(27)]
                    self.assertLess(max((p - planted[0]).length for p in planted), 0.01, f"{kind}: the left foot slides")
                for f in (0, 26):  # a move starts and ends standing ready, facing as it started
                    self.assertLess((world(obj, body.slots["hips"][0], f) - world(obj, body.slots["hips"][0], 0)).length,
                                    0.01)

    def test_hitstop_and_rate(self) -> None:
        obj, _ = humanoid()
        plain = combat.attack(obj, "THRUST")
        before = {f: pose_of(obj, f) for f in range(27)}
        held = combat.attack(obj, "THRUST", hitstop=3)
        self.assertEqual(markers(held), {("startup", 0), ("active", 8), ("hit", 8), ("recovery", 15), ("end", 29)})
        move = combat.move_of(held)
        assert move is not None
        self.assertEqual(move.active, 7)
        self.assertNotEqual(plain, held)
        frozen = pose_of(obj, 8)
        for f in (9, 10, 11):  # the first active pose, held
            for bone, values in pose_of(obj, f).items():
                for a, b in zip(values, frozen[bone], strict=True):
                    self.assertAlmostEqual(a, b, places=5, msg=f"{bone} moves at frame {f}")
        for f in (12, 16, 29):  # then on as before, three frames late
            for bone, values in pose_of(obj, f).items():
                for a, b in zip(values, before[f - 3][bone], strict=True):
                    self.assertAlmostEqual(a, b, places=4, msg=f"{bone} at frame {f}")
        # Frames counted at 30 fps in a 60 fps scene.
        bpy.context.scene.render.fps = 60
        fast = combat.attack(obj, "PUNCH", fps=30.0)
        self.assertEqual(markers(fast), {("startup", 0), ("active", 16), ("hit", 16), ("recovery", 24), ("end", 52)})

    def test_attack_bad_input(self) -> None:
        obj, _ = humanoid()
        add_sword(obj)
        count = len(bpy.data.actions)
        cases: list[tuple[dict[str, Any], type[Exception], str]] = [
            ({"kind": "SLAP"}, ValueError, "kind"),
            ({"startup": 1}, ValueError, "startup"),
            ({"active": 0}, ValueError, "active"),
            ({"recovery": 1}, ValueError, "recovery"),
            ({"hitstop": -1}, ValueError, "hitstop"),
            ({"intensity": 0.0}, ValueError, "intensity"),
            ({"fps": "30"}, TypeError, "fps"),
            ({"weapon_bone": "nope"}, ValueError, "weapon_bone"),
            ({"weapon_bone": "spine_01"}, ValueError, "weapon_bone"),
            ({"startup": 2, "fps": 60.0}, ValueError, "startup"),  # 2 frames at 60 are 1 at 30
        ]
        for change, error, message in cases:
            with self.subTest(change=change), self.assertRaisesRegex(error, message):
                _ = combat.attack(obj, **cast(Any, {"kind": "SLASH_H", **change}))
        self.assertEqual(len(bpy.data.actions), count)
        self.assertIsNone(obj.animation_data.action if obj.animation_data else None)
        with self.assertRaisesRegex(TypeError, "armature"):
            _ = combat.attack(cast(Any, None), "SLASH_H")

    def test_left_handed(self) -> None:
        obj, body = humanoid()
        bpy.context.view_layer.objects.active = obj
        _ = bpy.ops.object.mode_set(mode='EDIT')
        data = obj.data
        assert isinstance(data, bpy.types.Armature)
        hand = data.edit_bones["hand_l"]
        sword = data.edit_bones.new("sword_l")
        sword.head, sword.tail, sword.parent = hand.tail, hand.tail + (hand.tail - hand.head).normalized() * 0.8, hand
        _ = bpy.ops.object.mode_set(mode='OBJECT')
        _ = combat.attack(obj, "THRUST", weapon_bone="sword_l")
        left, right = (world(obj, body.slots[f"hand_{side}"][0], 12, tail=True) for side in ("l", "r"))
        front = -1.0  # the rig faces -Y
        self.assertGreater(left.y * front, right.y * front, "the left hand thrusts")


class RootMotionTest(unittest.TestCase):
    @override
    def setUp(self) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.context.scene.render.fps = 24

    def walk(self) -> tuple[bpy.types.Object, Body, bpy.types.Action]:
        obj, body = humanoid()
        _ = key_walk(obj, body, steps=4, half=12)
        assert obj.animation_data is not None and obj.animation_data.action is not None
        return obj, body, obj.animation_data.action

    def test_root_motion_extract(self) -> None:
        obj, body, action = self.walk()
        hips = body.slots["hips"][0]
        frames = range(1, 4 * 12 + 2)
        before = [world(obj, hips, f) for f in frames]
        travel = before[-1] - before[0]
        self.assertGreater(travel.length, 1.0)
        result = combat.root_motion(action, obj)
        self.assertAlmostEqual(result["distance"], Vector((travel.x, travel.y)).length, delta=0.01)
        self.assertAlmostEqual(result["turn"], 0.0, delta=0.5)
        after = [world(obj, hips, f) for f in frames]
        for a, b in zip(before, after, strict=True):  # the body moves as it did
            self.assertLess((a - b).length, 1e-4)
        roots = [world(obj, "root", f) for f in frames]
        self.assertLess(((roots[-1] - roots[0]) - Vector((travel.x, travel.y, 0.0))).length, 0.01)
        def over_root(frame: int) -> Vector:
            bpy.context.scene.frame_set(frame)
            return pose_bone(obj, "root").matrix.inverted() @ pose_bone(obj, hips).head

        start = over_root(frames[0])
        for f in frames:  # over the root, the pelvis stays where it started
            local = over_root(f)
            self.assertLess(Vector((local.x - start.x, local.y - start.y)).length, 0.01, f"frame {f}")
        self.assertEqual(json.loads(action["agent_root_motion"])["mode"], "EXTRACT")

    def test_root_motion_in_place(self) -> None:
        obj, body, action = self.walk()
        hips = body.slots["hips"][0]
        frames = range(1, 4 * 12 + 2)
        heights = [world(obj, hips, f).z for f in frames]
        result = combat.root_motion(action, obj, mode="IN_PLACE")
        self.assertGreater(result["distance"], 1.0)  # the travel taken out
        start = world(obj, hips, frames[0])
        for f, height in zip(frames, heights, strict=True):
            here = world(obj, hips, f)
            self.assertLess(Vector((here.x - start.x, here.y - start.y)).length, 0.01, f"frame {f}")
            self.assertAlmostEqual(here.z, height, delta=1e-4)  # only the travel on X and Y
        self.assertLess((world(obj, "root", frames[-1]) - world(obj, "root", frames[0])).length, 1e-6)

    def test_root_motion_bad_input(self) -> None:
        obj, _, action = self.walk()
        cases: list[tuple[dict[str, Any], type[Exception], str]] = [
            ({"mode": "SLIDE"}, ValueError, "mode"),
            ({"axes": "XW"}, ValueError, "axes"),
            ({"axes": ""}, ValueError, "axes"),
            ({"root": "nope"}, ValueError, "root"),
            ({"root": "thigh_l"}, ValueError, "root"),  # not above the pelvis
        ]
        for change, error, message in cases:
            with self.subTest(change=change), self.assertRaisesRegex(error, message):
                _ = combat.root_motion(action, obj, **change)
        self.assertIsNone(action.get("agent_root_motion"))
        bare, bare_body = humanoid(root=False)
        _ = key_walk(bare, bare_body)
        assert bare.animation_data is not None and bare.animation_data.action is not None
        with self.assertRaisesRegex(ValueError, "root"):
            _ = combat.root_motion(bare.animation_data.action, bare)


class OnTwosTest(unittest.TestCase):
    @override
    def setUp(self) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.context.scene.render.fps = 30

    def test_on_twos(self) -> None:
        obj, _ = humanoid()
        action = combat.attack(obj, "SLASH_V")
        values = {(c.data_path, c.array_index): [c.evaluate(f) for f in range(27)] for c in curves(action)}
        count = combat.on_twos(action)
        self.assertEqual(count, 14)  # frames 0, 2, ..., 26
        for curve in curves(action):
            points = curve.keyframe_points
            self.assertEqual([round(p.co.x) for p in points], list(range(0, 27, 2)), curve.data_path)
            self.assertEqual({p.interpolation for p in points}, {'CONSTANT'})
            original = values[curve.data_path, curve.array_index]
            for f in range(27):
                self.assertAlmostEqual(curve.evaluate(f), original[f - f % 2], places=5)
        self.assertEqual(markers(action), {("startup", 0), ("active", 8), ("hit", 8), ("recovery", 12), ("end", 26)})

    def test_on_threes_for_some_bones(self) -> None:
        obj, _ = humanoid()
        action = combat.attack(obj, "PUNCH")
        others = {(c.data_path, c.array_index): len(c.keyframe_points) for c in curves(action)
                  if "upperarm_r" not in c.data_path}
        self.assertEqual(combat.on_twos(action, step=3, bones=["upperarm_r"]), 10)  # 0, 3, ..., 24, and 26
        for curve in curves(action):
            if "upperarm_r" in curve.data_path:
                self.assertEqual([round(p.co.x) for p in curve.keyframe_points], [*range(0, 27, 3), 26])
            else:
                self.assertEqual(len(curve.keyframe_points), others[curve.data_path, curve.array_index])
        for change, error, message in (({"step": 0}, ValueError, "step"), ({"step": 2.5}, TypeError, "step"),
                                       ({"bones": ["nope"]}, ValueError, "bones"),
                                       ({"bones": "upperarm_r"}, TypeError, "bones")):
            with self.subTest(change=change), self.assertRaisesRegex(error, message):
                _ = combat.on_twos(action, **cast(Any, change))


class ExportEventsTest(unittest.TestCase):
    @override
    def setUp(self) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.context.scene.render.fps = 30

    def test_events_export(self) -> None:
        obj, body = humanoid()
        box = skin_box(obj)
        slash = combat.attack(obj, "SLASH_H")
        move = combat.move_of(slash)
        assert move is not None
        combat.mark(slash, dataclasses.replace(move, events=((10, "sfx", {"sound": "swing"}),),
                                               cancel_windows=((14, 26, ("Kick",)),)))
        slash.use_fake_user = True
        assert obj.animation_data is not None
        obj.animation_data.action = None  # key_walk keys the action that plays
        _ = key_walk(obj, body)
        assert obj.animation_data is not None and obj.animation_data.action is not None
        walk = obj.animation_data.action
        walk.name, walk.use_fake_user = "Walk", True
        _ = combat.root_motion(walk, obj)
        obj.animation_data.action = None
        with tempfile.TemporaryDirectory() as folder:
            manifest = export.export_asset([box], target="UE5", out_dir=folder, lods=False,
                                           animations=["Slash_H", "Walk"])
            by_action = {a["action"]: a for a in manifest["animations"]}
            self.assertEqual(by_action["Slash_H"]["events"], "Box@Slash_H.events.json")
            self.assertNotIn("events", by_action["Walk"])
            self.assertTrue(by_action["Walk"]["root_motion"])
            self.assertNotIn("root_motion", by_action["Slash_H"])
            events = json.loads((Path(folder) / "Box@Slash_H.events.json").read_text())
            self.assertEqual(events["format"], "AGENT_EVENTS")
            self.assertEqual(events["action"], "Slash_H")
            names = {(n["name"], n["frame"]) for n in events["notifies"]}
            self.assertEqual(names, {("startup", 0), ("active", 8), ("hit", 8), ("recovery", 12), ("end", 26),
                                     ("ev:sfx", 10)})
            hit = next(n for n in events["notifies"] if n["name"] == "hit")
            self.assertAlmostEqual(hit["time"], 8 / 30)
            sfx = next(n for n in events["notifies"] if n["name"] == "ev:sfx")
            self.assertEqual(sfx["data"], {"sound": "swing"})
            (window,) = events["windows"]
            self.assertEqual((window["name"], window["into"]), ("cancel:Kick", ["Kick"]))
            self.assertAlmostEqual(window["time"], 14 / 30)
            self.assertAlmostEqual(window["duration"], 12 / 30)
            self.assertEqual(events["move"], combat.Move.from_json(events["move"]).to_json())
            script = (Path(folder) / manifest["script"]).read_text()
            for name in ("startup", "active", "hit", "recovery", "end", "ev:sfx", "cancel:Kick"):
                self.assertIn(repr(name), script)
            self.assertIn("AnimNotify_PlayMontageNotify", script)
            self.assertIn("enable_root_motion", script)
            report = export.verify(manifest["manifest_path"])
            self.assertTrue(report["ok"], report["failed"])
            self.assertTrue(any(c["check"] == "events" and c["ok"] for c in report["checks"]))
            # A second export without the move removes its events file.
            del slash["agent_move"]
            _ = export.export_asset([box], target="UE5", out_dir=folder, lods=False, animations=["Slash_H"])
            self.assertFalse((Path(folder) / "Box@Slash_H.events.json").exists())


if __name__ == "__main__":
    unittest.main()
