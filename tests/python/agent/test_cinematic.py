# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# pyright: reportUninitializedInstanceVariable=false

"""``agent.cinematic``: shots, a timeline of them, dialogue, and their export."""

import ast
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

import bpy
import numpy as np
import opentimelineio as otio  # pyright: ignore[reportMissingImports]
from agent import cinematic, export, eyes
from agent.export._unreal import sequence_script
from agent.retopo import anime_head
from agent.rig import add_arkit_shapes
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Euler, Matrix, Vector
from mocap_rigs import Body, build, pose_bone, ue


def column(height: float = 1.75, name: str = "Column") -> bpy.types.Object:
    """A box ``height`` tall standing on z = 0: its head is its top seventh."""
    mesh = bpy.data.meshes.new(name)
    half = 0.15
    corners = [(x, y, z) for z in (0.0, height) for y in (-half, half) for x in (-half, half)]
    mesh.from_pydata(corners, [], [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)])
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def share(camera: bpy.types.Object, low: Vector, high: Vector) -> float:
    """How much of the frame's height the segment from ``low`` to ``high`` takes."""
    scene = bpy.context.scene
    return abs(world_to_camera_view(scene, camera, high).y - world_to_camera_view(scene, camera, low).y)


def place(camera: bpy.types.Object, frame: int) -> Matrix:
    bpy.context.scene.frame_set(frame)
    return camera.matrix_world.copy()


def forward(matrix: Matrix) -> Vector:
    return (matrix.to_3x3() @ Vector((0.0, 0.0, -1.0))).normalized()


def shape_curves(head: bpy.types.Object) -> dict[str, Any]:
    """The shape-key fcurves of the head's playing action, by shape."""
    mesh = head.data
    assert isinstance(mesh, bpy.types.Mesh) and mesh.shape_keys is not None
    data = mesh.shape_keys.animation_data
    assert data is not None and data.action is not None
    found: dict[str, Any] = {}
    for layer in data.action.layers:
        for strip in layer.strips:
            bag = cast(Any, strip).channelbag(data.action_slot)
            for curve in [] if bag is None else bag.fcurves:
                found[curve.data_path.split('"')[1]] = curve
    return found


class ShotTest(unittest.TestCase):
    @override
    def setUp(self) -> None:
        _ = bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.context.scene.render.fps = 24

    def test_framing_mcu(self) -> None:
        # A mesh: its head is the top seventh of its bounds.
        body = column()
        camera = cinematic.shot(body, framing="MCU")
        self.assertEqual(camera.type, 'CAMERA')
        self.assertEqual(camera.name, "Column_MCU")
        got = share(camera, Vector((0.0, 0.0, 1.5)), Vector((0.0, 0.0, 1.75)))
        self.assertAlmostEqual(got, 0.38, delta=0.04)
        middle = world_to_camera_view(bpy.context.scene, camera, Vector((0.0, 0.0, 1.625)))
        self.assertAlmostEqual(middle.x, 0.5, delta=1e-3)
        self.assertAlmostEqual(middle.y, 0.5, delta=1e-3)
        # From the front, 20 degrees to one side and 5 above: the column faces -Y.
        away = (camera.matrix_world.translation - Vector((0.0, 0.0, 1.625))).normalized()
        self.assertAlmostEqual(math.degrees(math.asin(away.z)), 5.0, places=3)
        self.assertAlmostEqual(math.degrees(math.atan2(away.x, -away.y)), 20.0, places=3)
        record = json.loads(camera["agent_shot"])
        self.assertEqual((record["subject"], record["framing"], record["start"], record["end"]), ("Column", "MCU", 1, 48))
        # A bone of a turned rig: the shot is from the rig's front, the bone filling the share.
        rig = build("Rig", ue, Body())
        rig.rotation_euler = Euler((0.0, 0.0, math.radians(90.0)))
        rig.location = (2.0, 1.0, 0.0)
        bpy.context.view_layer.update()
        for framing, wanted in cinematic.FRAMINGS.items():
            with self.subTest(framing=framing):
                shot = cinematic.shot(rig, bone="head", framing=framing, angle=(0.0, 0.0))
                bone = pose_bone(rig, "head")
                head, tail = rig.matrix_world @ bone.head, rig.matrix_world @ bone.tail
                self.assertAlmostEqual(share(shot, head, tail), wanted, delta=0.04)
                front = rig.matrix_world.to_3x3() @ Vector((0.0, -1.0, 0.0))
                self.assertGreater(forward(shot.matrix_world).dot(-front), 0.999)
        # Shot again: named the Blender way.
        self.assertEqual(cinematic.shot(body, framing="MCU").name, "Column_MCU.001")

    def test_moves(self) -> None:
        body = column()
        centre = Vector((0.0, 0.0, 1.625))
        kwargs: dict[str, Any] = {"framing": "MS", "start": 10, "end": 34}
        still = cinematic.shot(body, **kwargs)
        self.assertIsNone(still.animation_data)
        dolly = cinematic.shot(body, move="DOLLY", **kwargs)
        near, far = (place(dolly, f).translation - centre for f in (34, 10))
        self.assertAlmostEqual(near.length / far.length, 0.9, places=4)
        orbit = cinematic.shot(body, move="ORBIT", **kwargs)
        a, b = (place(orbit, f).translation - centre for f in (10, 34))
        self.assertAlmostEqual(math.degrees(Vector((a.x, a.y)).angle(Vector((b.x, b.y)))), 20.0, places=2)
        crane = cinematic.shot(body, move="CRANE", **kwargs)
        low, high = place(crane, 10), place(crane, 34)
        self.assertAlmostEqual(high.translation.z - low.translation.z, 0.5, places=4)
        self.assertGreater(forward(high).dot((centre - high.translation).normalized()), 0.9999)
        shaken = cinematic.shot(body, move="HANDHELD", seed=3, **kwargs)
        again = cinematic.shot(body, move="HANDHELD", seed=3, **kwargs)
        other = cinematic.shot(body, move="HANDHELD", seed=4, **kwargs)
        base = still.matrix_world.copy()
        moved: list[float] = []
        for frame in range(10, 35):
            got = place(shaken, frame)
            offset = got.translation - base.translation
            self.assertLessEqual(max(abs(v) for v in offset), 0.005 + 1e-6, f"frame {frame}")
            turn = math.degrees(got.to_quaternion().rotation_difference(base.to_quaternion()).angle)
            self.assertLessEqual(turn, 0.5 * math.sqrt(3.0) + 1e-4, f"frame {frame}")
            moved.append(offset.length)
            self.assertLess((place(again, frame).translation - got.translation).length, 1e-9)
        self.assertGreater(max(moved), 1e-3)
        self.assertGreater(max((place(other, f).translation - place(shaken, f).translation).length
                               for f in range(10, 35)), 1e-4)

    def test_shot_bad_input(self) -> None:
        body = column()
        rig = build("Rig", ue, Body())
        objects = len(bpy.data.objects)
        cases: list[tuple[Any, dict[str, Any], type[Exception], str]] = [
            ("Column", {}, TypeError, "subject"),
            (body, {"framing": "XCU"}, ValueError, "framing"),
            (body, {"move": "SPIN"}, ValueError, "move"),
            (body, {"angle": (20.0,)}, ValueError, "angle"),
            (body, {"angle": ("a", 5.0)}, TypeError, "angle"),
            (body, {"start": 10, "end": 5}, ValueError, "end"),
            (body, {"start": 1.5}, TypeError, "start"),
            (body, {"lens": 0.0}, ValueError, "lens"),
            (body, {"bone": "head"}, ValueError, "bone"),
            (rig, {"bone": "nope"}, ValueError, "bone"),
            (body, {"name": ""}, ValueError, "name"),
        ]
        for subject, change, error, word in cases:
            with self.subTest(change=change), self.assertRaisesRegex(error, word):
                _ = cinematic.shot(subject, **change)
            self.assertEqual(len(bpy.data.objects), objects)
        self.assertEqual(len(bpy.data.cameras), 0)


class SequenceTest(unittest.TestCase):
    cameras: list[bpy.types.Object]

    @override
    def setUp(self) -> None:
        _ = bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.context.scene.render.fps = 24
        body = column()
        self.cameras = [cinematic.shot(body, framing="WS", start=1, end=24),
                        cinematic.shot(body, framing="MCU", angle=(-30.0, 0.0), move="DOLLY", start=25, end=60),
                        cinematic.shot(body, framing="CU", start=72, end=90)]

    def test_sequence_switches(self) -> None:
        scene = bpy.context.scene
        made = cinematic.sequence(list(reversed(self.cameras)), name="Talk")
        self.assertEqual((made["name"], made["fps"], made["frames"]), ("Talk", 24.0, [1, 90]))
        self.assertEqual([(s["camera"], s["start"], s["end"]) for s in made["shots"]],
                         [(c.name, json.loads(c["agent_shot"])["start"], json.loads(c["agent_shot"])["end"])
                          for c in self.cameras])
        self.assertEqual((scene.frame_start, scene.frame_end), (1, 90))
        for camera in self.cameras:
            record = json.loads(camera["agent_shot"])
            for frame in (record["start"], record["end"]):
                scene.frame_set(frame)
                self.assertEqual(scene.camera, camera, f"frame {frame}")
        # Overlapping shots are refused by name, the timeline as it was.
        markers = [(m.name, m.frame) for m in scene.timeline_markers]
        late = cinematic.shot(column(name="Other"), start=50, end=70)
        with self.assertRaisesRegex(ValueError, f"{late.name}.*{self.cameras[1].name}|{self.cameras[1].name}.*{late.name}"):
            _ = cinematic.sequence([*self.cameras, late])
        with self.assertRaisesRegex(ValueError, r"shots\[0\]"):
            _ = cinematic.sequence([column(name="Plain")])
        with self.assertRaisesRegex(ValueError, "shots"):
            _ = cinematic.sequence([])
        self.assertEqual([(m.name, m.frame) for m in scene.timeline_markers], markers)

    def test_otio_round_trip(self) -> None:
        made = cinematic.sequence(self.cameras, name="Talk")
        with tempfile.TemporaryDirectory() as folder:
            path = cinematic.export_otio(made, str(Path(folder) / "Talk.otio"))
            self.assertEqual(path, str(Path(folder) / "Talk.otio"))
            timeline = cast(Any, otio).adapters.read_from_file(path)
        self.assertEqual(timeline.name, "Talk")
        (track,) = timeline.tracks
        items = list(track)
        clips = [item for item in items if isinstance(item, otio.schema.Clip)]
        self.assertEqual([c.name for c in clips], [c.name for c in self.cameras])
        self.assertEqual([round(c.source_range.duration.to_frames()) for c in clips], [24, 36, 19])
        self.assertTrue(all(c.source_range.duration.rate == 24.0 for c in clips))
        gaps = [item for item in items if isinstance(item, otio.schema.Gap)]
        self.assertEqual([round(g.source_range.duration.to_frames()) for g in gaps], [11])  # frames 61 to 71
        self.assertEqual(round(timeline.global_start_time.to_frames()), 1)
        with self.assertRaisesRegex(ValueError, "filepath"):
            _ = cinematic.export_otio(made, "/nonexistent-folder/Talk.otio")

    def test_sequence_frames_bounded(self) -> None:
        made = cinematic.sequence(self.cameras, name="Talk")
        pose = importlib.import_module("agent.mocap._pose")
        long = {**made, "shots": [{**made["shots"][0], "start": 1, "end": 60}]}  # one shot past the bound
        many = {**made, "shots": [{"camera": self.cameras[0].name, "start": 10 * k, "end": 10 * k + 8}
                                  for k in range(30)]}  # 270 frames in all
        with tempfile.TemporaryDirectory() as folder:
            for data, most in ((long, 50), (many, 200)):
                with self.subTest(most=most), mock.patch.object(pose, "MAX_FRAMES", most):
                    with self.assertRaisesRegex(ValueError, r"shots"):
                        _ = cinematic.export_sequence(data, folder)
                    with self.assertRaisesRegex(ValueError, r"shots"):
                        _ = cinematic.export_otio(data, str(Path(folder) / "Talk.otio"))
            self.assertEqual(sorted(p.name for p in Path(folder).iterdir()), [])


class DialogueTest(unittest.TestCase):
    heads: list[bpy.types.Object]

    @override
    def setUp(self) -> None:
        _ = bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.context.scene.render.fps = 24
        self.heads = []
        for name, where, turn in (("Aki", (0.0, 0.0, 0.0), 0.0), ("Ren", (0.6, -1.0, 0.0), 180.0)):
            head = anime_head(name=name, subdivisions=1)
            add_arkit_shapes(head)
            head.location = where
            head.rotation_euler = Euler((0.0, 0.0, math.radians(turn)))
            bpy.context.view_layer.update()
            _ = eyes.build(head)
            self.heads.append(head)

    def test_dialogue_keys(self) -> None:
        aki, ren = self.heads
        words = [{"word": "well", "start": 0.0, "end": 0.3}, {"word": "maybe", "start": 0.35, "end": 0.8}]
        lines: list[dict[str, Any]] = [
            {"head": aki, "text": "We should go before the rain comes back", "start": 12},
            {"head": ren, "alignment": words, "start": 120},
            {"head": aki, "text": "Then let us run", "start": 150},
        ]
        made = cinematic.dialogue(lines, blink_every=3.5, seed=2)
        fps = 24.0
        by_head = {h["head"]: h for h in made["heads"]}
        self.assertEqual(set(by_head), {"Aki", "Ren"})
        self.assertEqual(by_head["Aki"]["lines"], 2)
        # Mouth keys only where a line is spoken (eased in 0.05 s before, out a little after).
        spans = {"Aki": [(12, by_head["Aki"]["spans"][0][1]), (150, by_head["Aki"]["spans"][1][1])],
                 "Ren": [(120, 120 + round(0.8 * fps))]}
        for head in self.heads:
            curves = shape_curves(head)
            self.assertIn("jawOpen", curves)
            for shape, curve in curves.items():
                if shape.startswith("eyeBlink"):
                    continue
                for point in curve.keyframe_points:
                    frame, value = point.co
                    if value == 0.0:
                        continue
                    self.assertTrue(any(low - 0.05 * fps - 1 <= frame <= high + 0.15 * fps + 1
                                        for low, high in spans[head.name]),
                                    f"{head.name} {shape} keyed {value} on {frame}")
        # Blinks every 3.5 s, give or take a second, both eyes, all through the dialogue.
        for head in self.heads:
            curves = shape_curves(head)
            peaks = [p.co[0] for p in curves["eyeBlinkLeft"].keyframe_points if p.co[1] == 1.0]
            self.assertEqual(peaks, [p.co[0] for p in curves["eyeBlinkRight"].keyframe_points if p.co[1] == 1.0])
            self.assertGreaterEqual(len(peaks), 2, head.name)
            for a, b in pairwise(peaks):
                self.assertAlmostEqual((b - a) / fps, 3.5, delta=1.0)
        # Each looks at the other: Ren stands in front of Aki and to Aki's left, Aki to Ren's left.
        for head in self.heads:
            for eye in [o for o in bpy.data.objects if o.parent == head and "agent_eye" in o]:
                bpy.context.scene.frame_set(12)
                self.assertGreater(float(eye["look_x"]), 0.2, eye.name)
                self.assertLessEqual(abs(float(eye["look_y"])), 1.0)
        self.assertEqual(made, cinematic.dialogue(lines, blink_every=3.5, seed=2))

    def test_dialogue_bad_input(self) -> None:
        aki, ren = self.heads
        plain = column()
        cases: list[tuple[list[dict[str, Any]], type[Exception], str]] = [
            ([{"head": aki, "start": 1}], ValueError, r"lines\[0\]"),
            ([{"head": aki, "text": "hi", "alignment": [], "start": 1}], ValueError, r"lines\[0\]"),
            ([{"head": "Aki", "text": "hi", "start": 1}], TypeError, r"lines\[0\]"),
            ([{"head": aki, "text": "hi", "start": 1.5}], TypeError, r"lines\[0\]"),
            ([{"head": aki, "text": "one two three four", "start": 1}, {"head": aki, "text": "hi", "start": 5}],
             ValueError, r"lines\[1\]"),
            ([{"head": plain, "text": "hi", "start": 1}], ValueError, "eyeBlink"),
            ([{"head": ren, "text": "hi", "start": 1, "listener": 3}], TypeError, "listener"),
        ]
        for lines, error, word in cases:
            with self.subTest(lines=word), self.assertRaisesRegex(error, word):
                _ = cinematic.dialogue(lines)
            for head in self.heads:
                mesh = head.data
                assert isinstance(mesh, bpy.types.Mesh) and mesh.shape_keys is not None
                self.assertIsNone(mesh.shape_keys.animation_data)
        with self.assertRaisesRegex(ValueError, "blink_every"):
            _ = cinematic.dialogue([{"head": aki, "text": "hi", "start": 1}], blink_every=0.5)

    def test_dialogue_frames_bounded(self) -> None:
        aki, ren = self.heads
        pose = importlib.import_module("agent.mocap._pose")
        cases: list[tuple[list[dict[str, Any]], str]] = [
            ([{"head": aki, "text": "hi", "start": 1}, {"head": aki, "text": "there", "start": 6000}], "lines"),
            ([{"head": aki, "alignment": [{"word": "hi", "start": 0.0, "end": 300.0}], "start": 1}], r"lines\[0\]"),
            ([{"head": ren, "text": " ".join(["word"] * 800), "start": 1}], r"lines\[0\]"),
        ]
        with mock.patch.object(pose, "MAX_FRAMES", 5000):
            for lines, word in cases:
                with self.subTest(lines=word), self.assertRaisesRegex(ValueError, word):
                    _ = cinematic.dialogue(lines)
        for head in self.heads:
            mesh = head.data
            assert isinstance(mesh, bpy.types.Mesh) and mesh.shape_keys is not None
            self.assertIsNone(mesh.shape_keys.animation_data)

    def test_dialogue_keeps_other_keys(self) -> None:
        aki, ren = self.heads
        # Ren already blinks on frame 900 and looks aside on 900, smoothly: the dialogue (frames 1 to
        # about 80) changes neither.
        mesh = ren.data
        assert isinstance(mesh, bpy.types.Mesh) and mesh.shape_keys is not None
        blink = mesh.shape_keys.key_blocks["eyeBlinkLeft"]
        blink.value = 1.0
        _ = blink.keyframe_insert("value", frame=900)
        eye = next(o for o in bpy.data.objects if o.parent == ren and "agent_eye" in o)
        eye["look_x"] = -0.5
        _ = eye.keyframe_insert('["look_x"]', frame=900)
        keys_data = mesh.shape_keys.animation_data
        assert keys_data is not None
        own = keys_data.action
        _ = cinematic.dialogue([{"head": aki, "text": "We should go before the rain comes back", "start": 1,
                                 "listener": ren}], seed=1)
        self.assertIs(keys_data.action, own)
        curves = shape_curves(ren)
        self.assertIn((900.0, 1.0), [tuple(p.co) for p in curves["eyeBlinkLeft"].keyframe_points])
        self.assertTrue(any(p.co[1] == 1.0 and p.co[0] < 100 for p in curves["eyeBlinkLeft"].keyframe_points))
        data = eye.animation_data
        assert data is not None and data.action is not None and data.action_slot is not None
        pose = importlib.import_module("agent.mocap._pose")
        curve = pose.channelbag(data.action, data.action_slot).fcurves.find('["look_x"]')
        by_frame = {round(p.co[0]): p for p in curve.keyframe_points}
        self.assertEqual(by_frame[900].interpolation, 'BEZIER')
        self.assertAlmostEqual(by_frame[900].co[1], -0.5)
        self.assertEqual(by_frame[1].interpolation, 'CONSTANT')

    def test_dialogue_with_an_empty_listener(self) -> None:
        """An Empty, with no bounds of its own, can be a line's listener: the speaker looks at it."""
        aki, ren = self.heads
        marker = bpy.data.objects.new("Marker", None)
        bpy.context.scene.collection.objects.link(marker)
        bpy.context.scene.frame_set(12)  # the eyes placed where the scene shows them
        marker.location = cinematic._gaze_point(ren)  # pyright: ignore[reportPrivateUsage] (where Ren is looked at)
        _ = cinematic.dialogue([{"head": aki, "text": "We should go before the rain comes back", "start": 12,
                                 "listener": marker}], seed=1)
        bpy.context.scene.frame_set(14)
        for eye in [o for o in bpy.data.objects if o.parent == aki and "agent_eye" in o]:
            self.assertGreater(float(eye["look_x"]), 0.2, eye.name)

    def test_empty_subject_is_refused_by_name(self) -> None:
        """An Empty as a shot's subject is refused naming it (it has no height to frame), the scene unchanged."""
        marker = bpy.data.objects.new("Marker", None)
        bpy.context.scene.collection.objects.link(marker)
        count = len(bpy.data.objects)
        with self.assertRaisesRegex(ValueError, "subject: 'Marker'"):
            _ = cinematic.shot(marker, start=1, end=10)
        self.assertEqual(len(bpy.data.objects), count)


class ExportSequenceTest(unittest.TestCase):
    @override
    def setUp(self) -> None:
        _ = bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.context.scene.render.fps = 24

    def test_export_sequence(self) -> None:
        rig = build("Rig", ue, Body())
        body = column()
        group = body.vertex_groups.new(name="pelvis")
        group.add(list(range(8)), 1.0, 'REPLACE')
        modifier = body.modifiers.new("Armature", 'ARMATURE')
        assert isinstance(modifier, bpy.types.ArmatureModifier)
        modifier.object = rig
        pose = pose_bone(rig, "pelvis")
        pose.location = (0.0, 0.0, 0.0)
        _ = pose.keyframe_insert("location", frame=1)
        pose.location = (0.0, 0.1, 0.0)
        _ = pose.keyframe_insert("location", frame=40)
        assert rig.animation_data is not None and rig.animation_data.action is not None
        rig.animation_data.action.name = "Sway"
        cameras = [cinematic.shot(rig, bone="head", framing="MCU", start=1, end=20),
                   cinematic.shot(rig, bone="head", framing="CU", move="ORBIT", start=21, end=40)]
        made = cinematic.sequence(cameras, name="Intro")
        with tempfile.TemporaryDirectory() as folder:
            character = export.export_asset([body], target="UE5", out_dir=str(Path(folder) / "Rig"), lods=False,
                                            animations=["Sway"])
            written = cinematic.export_sequence(made, folder, actors={"Rig": character["manifest_path"]})
            self.assertEqual(Path(written["path"]).name, "Intro.sequence.json")
            data = json.loads(Path(written["path"]).read_text(encoding="utf-8"))
            for file in written["files"]:
                self.assertTrue((Path(folder) / file).is_file(), file)
            self.assertEqual(len(written["files"]), 2)
            script = Path(written["script"]).read_text(encoding="utf-8")
        self.assertEqual((data["format"], data["version"], data["name"], data["fps"]), ("AGENT_SEQUENCE", 1, "Intro", 24.0))
        self.assertEqual(data["rate"], [24, 1])
        self.assertEqual(data["frames"], [1, 40])
        self.assertEqual([s["camera"] for s in data["shots"]], [c.name for c in cameras])
        still, orbit = data["shots"]
        self.assertEqual(len(still["keys"]), 1)
        self.assertEqual(len(orbit["keys"]), 20)
        convert = export.to_engine("UE5")
        for shot, camera in zip(data["shots"], cameras, strict=True):
            for key in shot["keys"][:: max(1, len(shot["keys"]) - 1)]:
                matrix = place(camera, key[0])
                self.assertLess(np.abs(np.array(key[1:4]) - convert @ np.array(matrix.translation)).max(), 1e-3)
                ahead = convert @ np.array(forward(matrix))
                up = convert @ np.array(matrix.to_3x3() @ Vector((0.0, 1.0, 0.0)))
                self.assertLess(np.abs(np.array(key[4:7]) - ahead / np.linalg.norm(ahead)).max(), 1e-5)
                self.assertLess(np.abs(np.array(key[7:10]) - up / np.linalg.norm(up)).max(), 1e-5)
            camera_data = camera.data
            assert isinstance(camera_data, bpy.types.Camera)
            self.assertAlmostEqual(shot["focal_length"], camera_data.lens)
            self.assertAlmostEqual(shot["sensor"][0] / shot["sensor"][1], 1920 / 1080, places=5)
        (actor,) = data["actors"]
        self.assertEqual((actor["name"], actor["destination"], actor["mesh"]), ("Rig", "/Game/Column", "SK_Column"))
        self.assertEqual([(a["action"], a["file"], a["start"], a["end"]) for a in actor["animations"]],
                         [("Sway", "A_Sway", 1, 40)])
        tree = ast.parse(script)  # Unreal's Python: compiled here, run by tools/agent/validate_gap5_ue.py
        self.assertIsNotNone(tree)
        for word in ("LevelSequence", "add_spawnable_from_class", "MovieSceneCameraCutTrack", "CineCameraActor",
                     "MovieScene3DTransformTrack", "MovieSceneSkeletalAnimationTrack", "make_rot_from_xz"):
            self.assertIn(word, script)

    def test_sequence_script_finds_the_exact_clip(self) -> None:
        """Unreal may add a take's name to an imported clip, so a file's asset is also found by
        prefix; a clip whose name extends another's (``A_Walk_Fast`` beside ``A_Walk``) never stands
        in for it, whatever order Unreal lists them in."""
        text = sequence_script("Intro", "Intro.sequence.json", "/tmp")
        kept: list[ast.stmt] = [n for n in ast.parse(text).body if isinstance(n, ast.FunctionDef) and n.name == "find_asset"]
        scope: dict[str, Any] = {}
        exec(compile(ast.Module(body=kept, type_ignores=[]), "sequence.py", "exec"), scope)  # noqa: S102
        listed = ["/Game/Hero/Animations/A_Walk_Fast.A_Walk_Fast", "/Game/Hero/Animations/A_Walk.A_Walk",
                  "/Game/Hero/Animations/A_Run_Take1.A_Run_Take1", "/Game/Hero/Animations/A_Jump_Long.A_Jump_Long"]

        def list_assets(folder: str, recursive: bool = True) -> list[str]:
            del folder, recursive  # one folder's assets, as Unreal lists them
            return listed

        scope["unreal"] = SimpleNamespace(EditorAssetLibrary=SimpleNamespace(list_assets=list_assets), load_asset=Path)
        clips = ["A_Walk", "A_Walk_Fast", "A_Run", "A_Jump"]

        def find(stem: str) -> object:
            return scope["find_asset"]("/Game/Hero/Animations", stem, Path, clips)

        self.assertEqual(find("A_Walk"), Path("/Game/Hero/Animations/A_Walk"))
        self.assertEqual(find("A_Walk_Fast"), Path("/Game/Hero/Animations/A_Walk_Fast"))
        self.assertEqual(find("A_Run"), Path("/Game/Hero/Animations/A_Run_Take1"))  # the take's name added
        self.assertEqual(find("A_Jump"), Path("/Game/Hero/Animations/A_Jump_Long"))  # no clip of its own claims it
        listed.remove("/Game/Hero/Animations/A_Walk.A_Walk")
        self.assertIsNone(find("A_Walk"))  # A_Walk_Fast is its own clip's, not a take of A_Walk

    def test_export_bad_input(self) -> None:
        made = cinematic.sequence([cinematic.shot(column())], name="Solo")
        with tempfile.TemporaryDirectory() as folder:
            cases: list[tuple[dict[str, Any], type[Exception], str]] = [
                ({"sequence": {**made, "shots": [{"camera": "Nope", "start": 1, "end": 2}]}}, ValueError, "Nope"),
                ({"target": "CRYENGINE"}, ValueError, "target"),
                ({"actors": {"Column": str(Path(folder) / "missing.json")}}, ValueError, "actors"),
                ({"actors": {"Nobody": str(Path(folder) / "missing.json")}}, ValueError, "Nobody"),
            ]
            for change, error, word in cases:
                arguments: dict[str, Any] = {"sequence": made, "out_dir": folder, **change}
                with self.subTest(change=sorted(change)), self.assertRaisesRegex(error, word):
                    _ = cinematic.export_sequence(**arguments)
            self.assertEqual(sorted(p.name for p in Path(folder).iterdir()), [])

    def test_export_name_is_safe(self) -> None:
        made = cinematic.sequence([cinematic.shot(column())], name='Act "1" \\N """ x')
        with tempfile.TemporaryDirectory() as folder:
            written = cinematic.export_sequence(made, folder)
            script = Path(written["script"]).read_text(encoding="utf-8")
        tree = ast.parse(script)  # a name never breaks the script
        assets = [ast.literal_eval(node.value) for node in tree.body if isinstance(node, ast.Assign)
                  and any(isinstance(t, ast.Name) and t.id == "ASSET" for t in node.targets)]
        self.assertEqual(assets, ["LS_Act__1___N_____x"])  # a valid Unreal asset name
        docstring = ast.get_docstring(tree)
        assert docstring is not None
        self.assertIn("LS_Act__1___N_____x", docstring)
        self.assertNotIn("\\N", docstring)

    def test_export_keeps_earlier_files(self) -> None:
        cameras = [cinematic.shot(column(), start=1, end=10), cinematic.shot(column(name="Two"), start=11, end=20)]
        made = cinematic.sequence(cameras, name="Pair")
        engines = importlib.import_module("agent.export.engines")
        real = engines._write
        calls: list[int] = []

        def failing(*args: Any, **kwargs: Any) -> None:
            calls.append(1)
            if len(calls) == 2:
                raise RuntimeError("disk full")
            real(*args, **kwargs)

        with tempfile.TemporaryDirectory() as folder:
            _ = cinematic.export_sequence(made, folder)
            before = {p.name: p.read_bytes() for p in Path(folder).iterdir()}
            with mock.patch.object(engines, "_write", failing), self.assertRaisesRegex(RuntimeError, "disk full"):
                _ = cinematic.export_sequence(made, folder)
            self.assertEqual({p.name: p.read_bytes() for p in Path(folder).iterdir()}, before)
        # Two cameras whose files would have one name are refused, naming both.
        clash = [cinematic.shot(column(name="BodyA"), name="Cam A", start=1, end=5),
                 cinematic.shot(column(name="BodyB"), name="Cam_A", start=6, end=9)]
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(ValueError, "Cam A.*Cam_A|Cam_A.*Cam A"):
                _ = cinematic.export_sequence(cinematic.sequence(clash, name="Clash"), folder)
            self.assertEqual(list(Path(folder).iterdir()), [])

    def test_still_camera_on_a_moving_parent_is_keyed(self) -> None:
        """A STATIC shot's camera parented to something that moves is keyed on every frame of its
        shot, where the scene shows it; one that stays put keeps its single key."""
        dolly = bpy.data.objects.new("Dolly", None)
        bpy.context.scene.collection.objects.link(dolly)
        _ = dolly.keyframe_insert("location", frame=1)
        dolly.location.x = 2.0
        _ = dolly.keyframe_insert("location", frame=10)
        riding = cinematic.shot(column(), name="Riding", start=1, end=10)
        riding.parent = dolly
        standing = cinematic.shot(column(name="Other"), name="Standing", start=11, end=20)
        made = cinematic.sequence([riding, standing], name="Moving")
        with tempfile.TemporaryDirectory() as folder:
            written = cinematic.export_sequence(made, folder)
            data = json.loads(Path(written["path"]).read_text(encoding="utf-8"))
        ride, stand = data["shots"]
        self.assertEqual([k[0] for k in ride["keys"]], list(range(1, 11)))
        self.assertGreater(abs(ride["keys"][-1][1] - ride["keys"][0][1]) + abs(ride["keys"][-1][2] - ride["keys"][0][2]),
                           1.0)
        self.assertEqual(len(stand["keys"]), 1)

    def test_camera_cuts_hold_through_a_gap(self) -> None:
        """In Unreal, as in Blender, the earlier camera stays on through a gap between two shots:
        each camera cut runs to the next shot's first frame, the last to the frame after its end."""
        text = sequence_script("Intro", "Intro.sequence.json", "/tmp")
        kept: list[ast.stmt] = [n for n in ast.parse(text).body if isinstance(n, ast.FunctionDef) and n.name == "cut_ranges"]
        scope: dict[str, Any] = {}
        exec(compile(ast.Module(body=kept, type_ignores=[]), "sequence.py", "exec"), scope)  # noqa: S102
        self.assertIn("cut_ranges", scope)
        shots = [{"start": 1, "end": 10}, {"start": 15, "end": 20}, {"start": 21, "end": 30}]
        self.assertEqual(scope["cut_ranges"](shots), [(1, 15), (15, 21), (21, 31)])
        self.assertIn("cut_ranges(data[\"shots\"])", text)

    def test_export_keeps_another_sequences_files(self) -> None:
        """Two sequences whose names clean to one file name ("A B", "A_B") do not overwrite each
        other in one folder: the second is refused naming the first. The same sequence again
        replaces its own files."""
        camera = cinematic.shot(column(), name="Cam", start=1, end=5)
        first = cinematic.sequence([camera], name="A B")
        with tempfile.TemporaryDirectory() as folder:
            _ = cinematic.export_sequence(first, folder)
            _ = cinematic.export_sequence(first, folder)
            before = {p.name: p.read_bytes() for p in Path(folder).iterdir()}
            second = cinematic.sequence([camera], name="A_B")
            with self.assertRaisesRegex(ValueError, "'A B'"):
                _ = cinematic.export_sequence(second, folder)
            self.assertEqual({p.name: p.read_bytes() for p in Path(folder).iterdir()}, before)

    def test_failed_move_keeps_the_old_export(self) -> None:
        """A move that fails part-way through an export over an earlier one (the disk full) takes
        the files moved in out again and puts the earlier ones back: all or nothing."""
        camera = cinematic.shot(column(), name="Cam", start=1, end=5)
        sequence = cinematic.sequence([camera], name="Intro")
        with tempfile.TemporaryDirectory() as folder:
            _ = cinematic.export_sequence(sequence, folder)
            for path in Path(folder).iterdir():
                _ = path.write_bytes(f"old {path.name}".encode())
            before = {p.name: p.read_bytes() for p in Path(folder).iterdir()}
            self.assertEqual(len(before), 3)  # the camera, the sequence and its import script
            arrivals = 0

            def moved(source: Any, target: Any) -> None:
                nonlocal arrivals
                if Path(target).parent == Path(folder) and Path(source).parent.name.startswith(".Intro_"):
                    arrivals += 1
                    if arrivals >= 2:
                        raise OSError("no space left on the disk")
                replace(source, target)

            replace = os.replace
            with mock.patch("os.replace", moved), self.assertRaisesRegex(OSError, "no space"):
                _ = cinematic.export_sequence(sequence, folder)
            self.assertEqual(arrivals, 2)
            self.assertEqual({p.name: p.read_bytes() for p in Path(folder).iterdir()}, before)


def swaying() -> tuple[bpy.types.Object, bpy.types.Object, dict[str, Any]]:
    """test_export_sequence's scene: a rig swaying over frames 1-40 ("Sway"), its body, and a
    two-shot sequence."""
    rig = build("Rig", ue, Body())
    body = column()
    group = body.vertex_groups.new(name="pelvis")
    group.add(list(range(8)), 1.0, 'REPLACE')
    modifier = body.modifiers.new("Armature", 'ARMATURE')
    assert isinstance(modifier, bpy.types.ArmatureModifier)
    modifier.object = rig
    pose = pose_bone(rig, "pelvis")
    pose.location = (0.0, 0.0, 0.0)
    _ = pose.keyframe_insert("location", frame=1)
    pose.location = (0.0, 0.1, 0.0)
    _ = pose.keyframe_insert("location", frame=40)
    assert rig.animation_data is not None and rig.animation_data.action is not None
    rig.animation_data.action.name = "Sway"
    cameras = [cinematic.shot(rig, bone="head", framing="MCU", start=1, end=20),
               cinematic.shot(rig, bone="head", framing="CU", move="ORBIT", start=21, end=40)]
    return rig, body, cinematic.sequence(cameras, name="Intro")


class ExportSequenceMinorsTest(unittest.TestCase):
    """Gap list 5's deferred export_sequence minor (Phase D review)."""

    @override
    def setUp(self) -> None:
        _ = bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.context.scene.render.fps = 24

    def test_out_dir_and_target_taken_as_blender_takes_them(self) -> None:
        _, _, made = swaying()
        here = os.getcwd()
        with tempfile.TemporaryDirectory() as folder:
            os.chdir(folder)
            try:
                with self.assertRaisesRegex(ValueError, "out_dir"):
                    _ = cinematic.export_sequence(made, "")
                self.assertEqual(list(Path(folder).iterdir()), [])
            finally:
                os.chdir(here)
            (Path(folder) / "shots").mkdir()
            _ = bpy.ops.wm.save_as_mainfile(filepath=str(Path(folder) / "shots" / "intro.blend"))
            written = cinematic.export_sequence(made, "//cuts", target="ue5")
            self.assertEqual(Path(written["path"]).parent, Path(folder) / "shots" / "cuts")
            self.assertIsNotNone(written["script"])

    def test_an_actor_needs_an_export_for_the_target(self) -> None:
        _, body, made = swaying()
        with tempfile.TemporaryDirectory() as folder:
            unity = export.export_asset([body], target="UNITY", out_dir=str(Path(folder) / "Rig"), lods=False,
                                        animations=["Sway"])
            with self.assertRaisesRegex(ValueError, r"UNITY.*UE5|UE5.*UNITY"):
                _ = cinematic.export_sequence(made, folder, actors={"Rig": unity["manifest_path"]})
            self.assertFalse(list(Path(folder).glob("Intro*")))

    def test_an_actor_plays_the_frames_it_was_exported_with(self) -> None:
        rig, body, made = swaying()
        with tempfile.TemporaryDirectory() as folder:
            character = export.export_asset([body], target="UE5", out_dir=str(Path(folder) / "Rig"), lods=False,
                                            animations=["Sway"])
            pose = pose_bone(rig, "pelvis")
            pose.location = (0.0, 0.2, 0.0)
            _ = pose.keyframe_insert("location", frame=60)  # keyed after the export: not in its file
            written = cinematic.export_sequence(made, folder, actors={"Rig": character["manifest_path"]})
            data = json.loads(Path(written["path"]).read_text(encoding="utf-8"))
        (actor,) = data["actors"]
        self.assertEqual([(a["action"], a["file"], a["start"], a["end"]) for a in actor["animations"]],
                         [("Sway", "A_Sway", 1, 40)])


if __name__ == "__main__":
    unittest.main()
