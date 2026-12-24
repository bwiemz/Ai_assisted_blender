# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# pyright: reportUninitializedInstanceVariable=false

"""``agent.motion.combat``: move timing, events, attacks, root motion, held timing and their export."""

import ast
import dataclasses
import importlib
import json
import math
import os
import tempfile
import unittest
from itertools import pairwise
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast, override
from unittest import mock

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

    def test_events_outside_frames_make_nothing(self) -> None:
        """A move whose markers lie past its action's frames (keys trimmed after ``mark``) is
        refused before the export makes the LOD levels it asked for."""
        obj, _ = humanoid()
        box = skin_box(obj)
        slash = combat.attack(obj, "SLASH_H")
        slash.use_fake_user = True
        slash.use_frame_range = True
        slash.frame_start, slash.frame_end = 1.0, 4.0
        before = sorted(o.name for o in bpy.data.objects)
        with tempfile.TemporaryDirectory() as folder, self.assertRaisesRegex(ValueError, "mark it again"):
            _ = export.export_asset([box], target="UE5", out_dir=folder, lods=[1.0, 0.5], animations=["Slash_H"])
        self.assertEqual(sorted(o.name for o in bpy.data.objects), before)

    def test_events_export(self) -> None:
        obj, body = humanoid()
        box = skin_box(obj)
        slash = combat.attack(obj, "SLASH_H")
        move = combat.move_of(slash)
        assert move is not None
        # Two events of one name (a sound each), each with its own data.
        combat.mark(slash, dataclasses.replace(move, events=((10, "sfx", {"sound": "swing"}), (20, "sfx", {"sound": "clang"})),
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
                                     ("ev:sfx", 10), ("ev:sfx", 20)})
            hit = next(n for n in events["notifies"] if n["name"] == "hit")
            self.assertAlmostEqual(hit["time"], 8 / 30)
            sfx = {n["frame"]: n["data"] for n in events["notifies"] if n["name"] == "ev:sfx"}
            self.assertEqual(sfx, {10: {"sound": "swing"}, 20: {"sound": "clang"}})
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


def blade(obj: bpy.types.Object, bone: str, width: float = 0.03) -> bpy.types.Object:
    """A flat box along ``bone`` (wider one way than the other), skinned to it alone."""
    data = obj.data
    assert isinstance(data, bpy.types.Armature)
    rest = data.bones[bone]
    head, tail = obj.matrix_world @ rest.head_local, obj.matrix_world @ rest.tail_local
    along = (tail - head).normalized()
    side = along.orthogonal().normalized()
    edge = cast(Vector, along.cross(side)).normalized()  # cross is typed for 2D too
    corners = [head + (tail - head) * t + side * s * width + edge * e * width * 4.0
               for t in (0.0, 1.0) for s in (-1.0, 1.0) for e in (-1.0, 1.0)]
    faces = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    mesh = bpy.data.meshes.new("Blade")
    mesh.from_pydata([(c.x, c.y, c.z) for c in corners], [], faces)
    box = bpy.data.objects.new("Blade", mesh)
    bpy.context.scene.collection.objects.link(box)
    box.vertex_groups.new(name=bone).add(list(range(8)), 1.0, 'REPLACE')
    modifier = box.modifiers.new("Armature", 'ARMATURE')
    assert isinstance(modifier, bpy.types.ArmatureModifier)
    modifier.object = obj
    return box


def bone_motion(obj: bpy.types.Object, bone: str, frame: int) -> Any:
    """World from rest space for what ``bone`` deforms (its skin, the armature and skin unmoved objects)."""
    bpy.context.scene.frame_set(frame)
    data = obj.data
    assert isinstance(data, bpy.types.Armature)
    return obj.matrix_world @ pose_bone(obj, bone).matrix @ data.bones[bone].matrix_local.inverted()


class SmearTrailComboTest(unittest.TestCase):
    obj: bpy.types.Object
    sword: str
    action: bpy.types.Action

    @override
    def setUp(self) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.context.scene.render.fps = 30
        self.obj, _ = humanoid()
        self.sword = add_sword(self.obj)
        self.action = combat.attack(self.obj, "SLASH_H", weapon_bone=self.sword)  # active frames 8 to 11

    def test_smear_on_active_frames(self) -> None:
        box = blade(self.obj, self.sword)
        name = combat.smear(box, self.obj, self.action)
        self.assertEqual(name, "smear")
        mesh = box.data
        assert isinstance(mesh, bpy.types.Mesh) and mesh.shape_keys is not None
        keys = mesh.shape_keys
        self.assertEqual([k.name for k in keys.key_blocks], ["Basis", "smear"])
        # Off where the attack does not play it: the mesh at rest, and a file's default weight.
        self.assertEqual(keys.key_blocks["smear"].value, 0.0)
        # Keyed on the attack, for the shape keys: 1 on the active frames, 0 on every other.
        slot = next(s for s in self.action.slots if s.target_id_type == 'KEY')
        self.assertEqual(slot.name_display, keys.name)
        curve = next(c for c in curves(self.action) if c.data_path == 'key_blocks["smear"].value')
        values = {f: curve.evaluate(f) for f in range(-3, 30)}
        self.assertEqual({f for f, v in values.items() if v != 0.0}, set(range(8, 12)))
        self.assertTrue(all(values[f] == 1.0 for f in range(8, 12)))
        # The trailing side moves back along the motion; the leading side stays.
        rest = [Vector(cast(Any, k).co) for k in keys.key_blocks["Basis"].data]
        offsets = [Vector(cast(Any, k).co) - r for k, r in zip(keys.key_blocks["smear"].data, rest, strict=True)]
        moved = [i for i, d in enumerate(offsets) if d.length > 1e-6]
        self.assertTrue(0 < len(moved) < len(rest), f"moved {moved}")
        for frame in range(8, 12):
            before, now, after = (bone_motion(self.obj, self.sword, f) for f in (frame - 1, frame, frame + 1))
            for i in moved:
                velocity = (after @ rest[i] - before @ rest[i]) / 2.0
                self.assertLess((now.to_3x3() @ offsets[i]).dot(velocity), 0.0, f"vertex {i} on frame {frame}")
        # Again, stretched twice as far: the Blender way's next name, and offsets twice the size.
        self.assertEqual(combat.smear(box, self.obj, self.action, stretch=2.0), "smear.001")
        twice = [Vector(cast(Any, k).co) - r for k, r in zip(keys.key_blocks["smear.001"].data, rest, strict=True)]
        for one, two in zip(offsets, twice, strict=True):
            self.assertLess((two - one * 2.0).length, 1e-5)
        # Chosen frames; and wrong input changes nothing.
        _ = combat.smear(box, self.obj, self.action, frames=[3, 5], name="early")
        early = next(c for c in curves(self.action) if c.data_path == 'key_blocks["early"].value')
        self.assertEqual({f for f in range(-3, 30) if early.evaluate(f) != 0.0}, {3, 5})
        loose = blade(self.obj, self.sword)
        loose.modifiers.clear()
        cases: list[tuple[dict[str, Any], type[Exception], str]] = [
            ({"mesh_obj": self.obj}, TypeError, "mesh_obj"),
            ({"mesh_obj": loose}, ValueError, "not deformed"),
            ({"stretch": 0.0}, ValueError, "stretch"),
            ({"frames": []}, ValueError, "frames"),
            ({"frames": [1.5]}, TypeError, "frames"),
            ({"name": ""}, ValueError, "name"),
        ]
        slots = len(self.action.slots)
        for change, error, word in cases:
            with self.subTest(change=change):
                arguments: dict[str, Any] = {"mesh_obj": box, "armature": self.obj, "action": self.action, **change}
                with self.assertRaisesRegex(error, word):
                    _ = combat.smear(**arguments)
                self.assertEqual(len(keys.key_blocks), 4)
                self.assertEqual(len(self.action.slots), slots)
        unmarked = bpy.data.actions.new("Unmarked")
        with self.assertRaisesRegex(ValueError, "frames"):
            _ = combat.smear(box, self.obj, unmarked)
        # In Edit Mode the mesh's vertices are not the ones being edited: refused, nothing changed.
        bpy.context.view_layer.objects.active = box
        _ = bpy.ops.object.mode_set(mode='EDIT')
        try:
            with self.assertRaisesRegex(ValueError, "Edit Mode"):
                _ = combat.smear(box, self.obj, self.action)
        finally:
            _ = bpy.ops.object.mode_set(mode='OBJECT')
        self.assertEqual(len(keys.key_blocks), 4)
        self.assertEqual(len(self.action.slots), slots)

    def test_smear_frames_bounded(self) -> None:
        """Keys only on the frames the smear shows on and their neighbours, however far apart; no
        frame past Blender's (the frames around it are sampled); no more frames than a call samples."""
        box = blade(self.obj, self.sword)
        _ = combat.smear(box, self.obj, self.action, frames=[3, 400_000], name="far")
        curve = next(c for c in curves(self.action) if c.data_path == 'key_blocks["far"].value')
        self.assertEqual([(round(k.co[0]), k.co[1]) for k in curve.keyframe_points],
                         [(2, 0.0), (3, 1.0), (4, 0.0), (399_999, 0.0), (400_000, 1.0), (400_001, 0.0)])
        mesh = box.data
        assert isinstance(mesh, bpy.types.Mesh) and mesh.shape_keys is not None
        keys = len(mesh.shape_keys.key_blocks)
        pose = importlib.import_module("agent.mocap._pose")
        cases: list[tuple[list[int], dict[str, Any]]] = [
            ([1_048_574], {}), ([-1_048_574], {}), ([1, 2, 3, 4, 5], {"MAX_FRAMES": 4}),
            ([3, 10], {"MAX_SAMPLES": 5}),  # 6 frames sampled for 1 bone
        ]
        for frames, limits in cases:
            with self.subTest(frames=frames[:3], limits=limits), \
                    mock.patch.multiple(pose, **(limits or {"MAX_FRAMES": pose.MAX_FRAMES})):
                with self.assertRaisesRegex(ValueError, "frames"):
                    _ = combat.smear(box, self.obj, self.action, frames=frames)
                self.assertEqual(len(mesh.shape_keys.key_blocks), keys)

    def test_smear_skips_collapsed_bone(self) -> None:
        """A bone scaled to nothing on a frame (a common way to hide a part) gives its vertices no
        motion on the smear's frames that sample it; the rest still count."""
        box = blade(self.obj, self.sword)
        bone = pose_bone(self.obj, self.sword)
        for frame, size in ((0, 1.0), (9, 0.0), (10, 1.0)):
            bone.scale = (size, size, size)
            _ = bone.keyframe_insert("scale", frame=frame)
        name = combat.smear(box, self.obj, self.action)  # active frames 8 to 11: 8, 9 and 10 sample frame 9
        only = combat.smear(box, self.obj, self.action, frames=[11], name="only")
        nothing = combat.smear(box, self.obj, self.action, frames=[10], name="nothing")
        mesh = box.data
        assert isinstance(mesh, bpy.types.Mesh) and mesh.shape_keys is not None
        blocks = mesh.shape_keys.key_blocks
        rest = [Vector(cast(Any, k).co) for k in blocks["Basis"].data]
        found = {n: [Vector(cast(Any, k).co) - r for k, r in zip(blocks[n].data, rest, strict=True)]
                 for n in (name, only, nothing)}
        self.assertTrue(any(d.length > 1e-6 for d in found[only]))
        for got, wanted in zip(found[name], found[only], strict=True):
            self.assertLess((got - wanted).length, 1e-5)
        self.assertTrue(all(d.length == 0.0 for d in found[nothing]))

    def test_trail_follows_blade(self) -> None:
        trail = combat.weapon_trail(self.obj, self.action, bone=self.sword, base=0.25)
        self.assertEqual(trail.name, "Trail")
        mesh = trail.data
        assert isinstance(mesh, bpy.types.Mesh)
        frames = list(range(7, 12))  # the active frames and the one before
        self.assertEqual((len(mesh.vertices), len(mesh.polygons)), (2 * len(frames), len(frames) - 1))
        uv = mesh.uv_layers.active
        assert uv is not None
        alpha = cast(Any, mesh.attributes["trail_alpha"])
        self.assertEqual((alpha.domain, alpha.data_type), ('POINT', 'FLOAT'))
        for column, frame in enumerate(frames):
            head, tail = world(self.obj, self.sword, frame), world(self.obj, self.sword, frame, tail=True)
            for row, along in enumerate((0.25, 1.0)):
                index = 2 * column + row
                got = trail.matrix_world @ mesh.vertices[index].co
                self.assertLess((got - head.lerp(tail, along)).length, 1e-5, f"frame {frame}, row {row}")
                self.assertAlmostEqual(alpha.data[index].value, column / (len(frames) - 1), places=6)
        for loop in mesh.loops:
            column, row = divmod(loop.vertex_index, 2)
            self.assertLess((Vector(cast(Any, uv.data[loop.index]).uv) - Vector((column / (len(frames) - 1), row))).length, 1e-6)
        # Chosen frames, a second trail named the Blender way, the armature still playing as it was.
        again = combat.weapon_trail(self.obj, self.action, bone=self.sword, frames=[2, 4, 10])
        self.assertEqual(again.name, "Trail.001")
        again_mesh = again.data
        assert isinstance(again_mesh, bpy.types.Mesh)
        self.assertLess((again_mesh.vertices[5].co - world(self.obj, self.sword, 10, tail=True)).length, 1e-5)
        assert self.obj.animation_data is not None
        self.assertEqual(self.obj.animation_data.action, self.action)
        objects = len(bpy.data.objects)
        cases: list[tuple[dict[str, Any], type[Exception], str]] = [
            ({"bone": "nope"}, ValueError, "bone"),
            ({"base": 1.0, "tip": 0.5}, ValueError, "base"),
            ({"frames": [4]}, ValueError, "frames"),
            ({"armature": trail}, TypeError, "armature"),
        ]
        for change, error, word in cases:
            with self.subTest(change=change):
                arguments: dict[str, Any] = {"armature": self.obj, "action": self.action, "bone": self.sword, **change}
                with self.assertRaisesRegex(error, word):
                    _ = combat.weapon_trail(**arguments)
                self.assertEqual(len(bpy.data.objects), objects)

    def test_trail_exports(self) -> None:
        """The blade's base and tip on each frame the trail sweeps, as Unreal reads them (its axes,
        centimetres), with each frame's time from the action's start; nothing written when refused."""
        folder = Path(tempfile.mkdtemp())
        path = folder / "Slash.trail.json"
        found = combat.export_trail(self.obj, self.action, bone=self.sword, base=0.25, filepath=path)
        data = json.loads(path.read_text(encoding="utf-8"))
        frames = list(range(7, 12))  # as weapon_trail: the active frames and the one before
        self.assertEqual((data["format"], data["version"], data["target"]), ("AGENT_TRAIL", 1, "UE5"))
        self.assertEqual((data["bone"], data["action"], data["frames"]), (self.sword, self.action.name, frames))
        fps = bpy.context.scene.render.fps / bpy.context.scene.render.fps_base
        start = int(self.action.frame_range[0])
        for got, frame in zip(data["times"], frames, strict=True):
            self.assertAlmostEqual(got, (frame - start) / fps, places=6)
        self.assertEqual(data["units"], {"per_meter": 100.0})
        for index, frame in enumerate(frames):
            head, tail = world(self.obj, self.sword, frame), world(self.obj, self.sword, frame, tail=True)
            for key, along in (("base", 0.25), ("tip", 1.0)):
                point = head.lerp(tail, along)
                want = (100.0 * point.x, -100.0 * point.y, 100.0 * point.z)
                self.assertLess(math.dist(data[key][index], want), 1e-3, f"{key} at frame {frame}")
        self.assertEqual(dict(found), {"path": str(path), "frames": len(frames),
                                       "seconds": (frames[-1] - frames[0]) / fps, "target": "UE5"})
        self.assertEqual(combat.export_trail(self.obj, self.action, bone=self.sword, filepath=folder / "u.json",
                                             target="UNITY")["target"], "UNITY")
        cases: list[tuple[dict[str, Any], type[Exception], str]] = [
            ({"bone": "nope"}, ValueError, "bone"),
            ({"filepath": folder / "trail.txt"}, ValueError, "filepath"),
            ({"filepath": folder / "missing" / "t.json"}, ValueError, "folder"),
            ({"filepath": 3}, TypeError, "filepath"),
            ({"target": "UE4"}, ValueError, "target"),
            ({"target": 5}, TypeError, "target"),
            ({"frames": [4]}, ValueError, "frames"),
        ]
        for change, error, word in cases:
            with self.subTest(change=change):
                arguments: dict[str, Any] = {"armature": self.obj, "action": self.action, "bone": self.sword,
                                             "filepath": folder / "refused.json", **change}
                with self.assertRaisesRegex(error, word):
                    _ = combat.export_trail(**arguments)
                self.assertFalse((folder / "refused.json").exists())

    def test_combo_transitions(self) -> None:
        first = self.action
        second = combat.attack(self.obj, "SLASH_V", weapon_bone=self.sword)
        third = combat.attack(self.obj, "THRUST", weapon_bone=self.sword)
        moves = [combat.move_of(a) for a in (first, second, third)]
        assert moves[0] is not None and moves[1] is not None and moves[2] is not None
        opener = dataclasses.replace(moves[0], cancel_windows=((14, 20, ("Kick",)), (12, 20, ("Slash_V",))))
        follow = dataclasses.replace(moves[1], cancel_windows=((15, 19, ()),))  # into any move
        # Marked on the actions, as the export writes their cancel windows for the engine.
        combat.mark(first, opener)
        combat.mark(second, follow)
        steps = [(first, opener), (second, follow), (third, moves[2])]
        made = combat.combo(steps, blend=4)
        self.assertEqual([s["name"] for s in made["sections"]], ["Slash_H", "Slash_V", "Thrust"])
        self.assertEqual([s["action"] for s in made["sections"]], ["Slash_H", "Slash_V", "Thrust"])
        self.assertEqual(made["sections"][0]["move"], opener.to_json())
        self.assertEqual(made["fps"], 30.0)
        moves_by_name = {"Slash_H": opener, "Slash_V": follow}
        self.assertEqual([(t["from"], t["to"], t["frame"], t["blend"]) for t in made["transitions"]],
                         [("Slash_H", "Slash_V", 12, 4), ("Slash_V", "Thrust", 15, 4)])
        for transition in made["transitions"]:
            source = moves_by_name[transition["from"]]
            self.assertTrue(any(low <= transition["frame"] <= high for low, high, _ in source.cancel_windows))
            self.assertAlmostEqual(transition["time"], transition["frame"] / 30)
        # A step played twice is its own section; a step with no window into the next is refused, by name.
        twice = combat.combo([(second, follow), (second, follow)])
        self.assertEqual([s["name"] for s in twice["sections"]], ["Slash_V", "Slash_V.001"])
        self.assertEqual(combat.combo([(first, opener.to_json()), (second, follow)])["sections"][0]["move"],
                         opener.to_json())
        with self.assertRaisesRegex(ValueError, r"steps\[0\]: move 'Thrust' has no cancel window into 'Slash_H'"):
            _ = combat.combo([(third, moves[2]), (first, opener)])
        # A move other than the one marked on its action: the montage's transitions and the
        # animation's cancel windows would disagree in the engine.
        with self.assertRaisesRegex(ValueError, r"steps\[1\]: move 'Slash_V' is not the one marked on action "
                                                r"'Slash_V'.*mark"):
            _ = combat.combo([(first, opener), (second, moves[1]), (third, moves[2])])
        combat.mark(second, moves[1])
        with self.assertRaisesRegex(ValueError, r"steps\[1\]: move 'Slash_V' has no cancel window into 'Thrust'"):
            _ = combat.combo([(first, opener), (second, moves[1]), (third, moves[2])])
        combat.mark(second, follow)
        with self.assertRaisesRegex(ValueError, "steps"):
            _ = combat.combo([])
        with self.assertRaisesRegex(TypeError, r"steps\[0\]"):
            _ = combat.combo(cast(Any, [("Slash_H", opener)]))
        with self.assertRaisesRegex(ValueError, "blend"):
            _ = combat.combo(steps, blend=-1)
        # Written for the engine: the file, and the Unreal script that makes its montage.
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "Fighter.combo.json"
            written = combat.export_combo(made, path)
            self.assertEqual((written["path"], written["name"], written["montage"]), (str(path), "Fighter", "AM_Fighter"))
            data = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual((data["format"], data["version"], data["name"]), ("AGENT_COMBO", 1, "Fighter"))
            self.assertEqual(data["sections"], json.loads(json.dumps(made["sections"])))
            self.assertEqual(data["transitions"], json.loads(json.dumps(made["transitions"])))
            broken = {**made, "transitions": [{**made["transitions"][0], "to": "Nope"}]}
            with self.assertRaisesRegex(ValueError, "transitions"):
                _ = combat.export_combo(broken, Path(folder) / "Broken.combo.json")
            self.assertFalse((Path(folder) / "Broken.combo.json").exists())
            with self.assertRaisesRegex(ValueError, "filepath"):
                _ = combat.export_combo(made, Path(folder) / "Fighter.txt")
            with self.assertRaisesRegex(TypeError, "filepath"):
                _ = combat.export_combo(made, cast(Any, 3))
            box = skin_box(self.obj)
            manifest = export.export_asset([box], target="UE5", out_dir=folder, lods=False, animations=["Slash_H"])
            script = (Path(folder) / manifest["script"]).read_text()
            for word in ("AGENT_COMBO", "AgentMontageLibrary", "AnimMontageFactory", "make_montages(sequences)"):
                self.assertTrue(word in script, f"{word} is not in the Unreal script")
            # A combo file the script cannot read is passed over with a warning naming it; the rest
            # are still made (here: without the plugin, Fighter's warning says so).
            broken = {"Absent.combo.json": {"name": "Absent"}, "Action.combo.json": {"name": "Odd", "sections": [{"name": "A"}]},
                      "Named.combo.json": {"name": ["x"], "sections": [{"name": "A", "action": "Slash_H"}]},
                      "Text.combo.json": {"name": "Text", "sections": "Slash_H"},
                      "Empty.combo.json": {"name": "Empty", "sections": []}}
            for file, data in broken.items():
                _ = (Path(folder) / file).write_text(json.dumps({"format": "AGENT_COMBO", **data}), encoding="utf-8")
            tree = ast.parse(script)
            kept: list[ast.stmt] = [node for node in tree.body if isinstance(node, ast.FunctionDef)
                                    and node.name in {"_path", "_combo_problem", "_combos", "make_montages"}]
            self.assertEqual(len(kept), 4)
            warnings: list[str] = []
            logged: list[str] = []
            unreal = SimpleNamespace(log_warning=warnings.append, log=logged.append)
            scope: dict[str, Any] = {"unreal": unreal, "os": os, "json": json, "FOLDER": folder,
                                     "DESTINATION": "/Game/Box", "MANIFEST": manifest}
            # The generated script's own code, run against a stand-in for Unreal's API.
            exec(compile(ast.Module(body=kept, type_ignores=[]), "import_Box.py", "exec"), scope)  # noqa: S102
            self.assertEqual(scope["make_montages"]({"Slash_H": object(), "Slash_V": object(), "Thrust": object()}), [])
            for file in broken:
                self.assertTrue(any(file in w for w in warnings), f"no warning names {file}: {warnings}")
            plugin = [w for w in warnings if "BlenderAgentRuntime" in w]
            self.assertEqual(len(plugin), 1, warnings)
            self.assertIn("AM_Fighter", plugin[0])


class CombatMinorsTest(unittest.TestCase):
    """Gap list 5's deferred minors for combat timing (G38)."""

    @override
    def setUp(self) -> None:
        _ = bpy.ops.wm.read_factory_settings(use_empty=True)

    def test_hitstop_keeps_auto_handled_keys(self) -> None:
        """A hold between two keys whose handles are AUTO leaves the curve before it as it was, and
        after it as it was, three frames later: the keys beside the new ones keep their handles."""
        obj = bpy.data.objects.new("Probe", None)
        bpy.context.scene.collection.objects.link(obj)
        for frame, value in ((0, 0.0), (10, 1.0), (20, -1.0), (30, 0.5), (40, 0.0)):
            obj.location.x = value
            _ = obj.keyframe_insert("location", index=0, frame=frame)
        data = obj.animation_data
        assert data is not None and data.action is not None
        action = data.action
        curve = next(iter(combat._curves(action)))  # pyright: ignore[reportPrivateUsage] (the curve the hold changes)
        for point in curve.keyframe_points:
            point.handle_left_type = point.handle_right_type = 'AUTO'
        curve.update()
        before = [curve.evaluate(k / 4) for k in range(161)]
        combat._hold(action, 15, 3)  # pyright: ignore[reportPrivateUsage] (attack's hit-stop, on a curve of its own)
        early = max(abs(curve.evaluate(k / 4) - before[k]) for k in range(60))  # frames 0 to 14.75
        late = max(abs(curve.evaluate(k / 4 + 3.0) - before[k]) for k in range(61, 161))  # 15.25 to 40, 3 later
        self.assertLess(early, 1e-4)
        self.assertLess(late, 1e-4)


if __name__ == "__main__":
    unittest.main()
