# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# pyright: reportPrivateUsage=false

"""``agent.render``: fast settings put back afterwards, stills, resumable frames and studio sheets."""

import os
import tempfile
import unittest
from pathlib import Path
from typing import Any, cast, override
from unittest import mock

import agent
import bpy
import numpy as np
from agent import _cycles


def cube(color: tuple[float, float, float, float] = (0.8, 0.05, 0.05, 1.0)) -> bpy.types.Object:
    _ = bpy.ops.mesh.primitive_cube_add(size=2.0)
    obj = bpy.context.active_object
    assert obj is not None and isinstance(obj.data, bpy.types.Mesh)
    material = bpy.data.materials.new("Paint")
    assert material.node_tree is not None
    cast(Any, material.node_tree.nodes["Principled BSDF"].inputs["Base Color"]).default_value = color
    obj.data.materials.append(material)
    return obj


def camera_and_light() -> bpy.types.Object:
    _ = bpy.ops.object.camera_add(location=(0.0, -8.0, 0.0), rotation=(np.pi / 2.0, 0.0, 0.0))
    camera = bpy.context.active_object
    assert camera is not None
    bpy.context.scene.camera = camera
    _ = bpy.ops.object.light_add(type='SUN', rotation=(0.6, 0.2, 0.0))
    return camera


def counts() -> dict[str, int]:
    return {name: len(getattr(bpy.data, name))
            for name in ("objects", "meshes", "materials", "lights", "cameras", "worlds", "scenes", "images", "node_groups")}


def render_state(scene: bpy.types.Scene) -> dict[str, Any]:
    render, cycles = scene.render, cast(Any, scene).cycles
    names = ("engine", "filepath", "use_persistent_data", "resolution_x", "resolution_y", "resolution_percentage",
             "film_transparent", "use_file_extension")
    kept = {name: getattr(render, name) for name in names}
    kept |= {name: getattr(cycles, name)
             for name in ("device", "samples", "use_denoising", "adaptive_threshold", "max_bounces", "time_limit")}
    kept["format"] = (render.image_settings.file_format, render.image_settings.color_mode, render.image_settings.color_depth)
    kept["camera"], kept["frame"] = scene.camera, scene.frame_current
    return kept


class RenderTest(unittest.TestCase):
    folder: Path = Path()

    @override
    def setUp(self) -> None:
        _ = bpy.ops.wm.read_factory_settings(use_empty=True)
        held = tempfile.TemporaryDirectory()
        self.addCleanup(held.cleanup)
        self.folder = Path(held.name)

    def test_settings_are_put_back(self) -> None:
        scene = bpy.context.scene
        before = render_state(scene)
        with agent.render.settings(scene, "PREVIEW", engine="CYCLES", device="CPU", samples=3) as used:
            self.assertEqual(used, {"engine": "CYCLES", "device": "CPU", "samples": 3})
            self.assertEqual(scene.render.engine, "CYCLES")
            self.assertTrue(scene.render.use_persistent_data)
            self.assertLessEqual(scene.cycles.max_bounces, 4)
        self.assertEqual(render_state(scene), before)
        with self.assertRaises(ZeroDivisionError), agent.render.settings(scene, "FINAL", engine="CYCLES"):
            _ = 1 / 0
        self.assertEqual(render_state(scene), before, "put back after an error too")

    def test_bad_arguments_change_nothing(self) -> None:
        scene = bpy.context.scene
        before, made = render_state(scene), counts()
        cases: tuple[tuple[str, dict[str, Any]], ...] = (
            ("quality", {"quality": "BEST"}), ("engine", {"engine": "ARNOLD"}), ("device", {"device": "TPU"}),
            ("samples", {"samples": 0}), ("time_limit", {"time_limit": -1.0}))
        for word, options in cases:
            with self.subTest(word=word), self.assertRaises(ValueError) as caught, \
                    agent.render.settings(scene, **options):
                pass
            self.assertIn(word, str(caught.exception))
        _ = cube()
        made = counts()
        beauty_cases: tuple[tuple[str, dict[str, Any]], ...] = (
            ("lighting", {"lighting": "NOON"}), ("view", {"views": ["sideways"]}), ("size", {"size": 4}),
            ("lens", {"lens": 0.0}))
        for word, options in beauty_cases:
            with self.subTest(word=word), self.assertRaises(ValueError) as caught:
                _ = agent.render.beauty("Cube", self.folder / "x.png", **options)
            self.assertIn(word, str(caught.exception))
        with self.assertRaises(ValueError) as caught:
            _ = agent.render.still(self.folder / "x.png")
        self.assertIn("camera", str(caught.exception))
        self.assertEqual((render_state(scene), counts()), (before, made))
        self.assertFalse(any(self.folder.iterdir()))

    def test_still(self) -> None:
        _ = cube()
        _ = camera_and_light()
        scene = bpy.context.scene
        scene.render.resolution_x, scene.render.resolution_y = 1920, 1080
        before = render_state(scene)
        path = self.folder / "made" / "still.png"
        report = agent.render.still(path, engine="CYCLES", device="CPU", quality="PREVIEW", samples=4, size=64)
        self.assertEqual((report["path"], report["size"], report["samples"]), (str(path), [64, 36], 4))
        pixels = agent.image.read(path, origin="TOP")
        self.assertEqual(pixels.shape[:2], (36, 64))
        middle = pixels[18, 32]
        self.assertGreater(middle[0], 2.0 * middle[1], "the red cube is in the middle")
        self.assertEqual(render_state(scene), before)

    def test_frames_resume(self) -> None:
        obj = cube()
        _ = camera_and_light()
        scene = bpy.context.scene
        scene.render.resolution_x = scene.render.resolution_y = 24
        scene.frame_start, scene.frame_end = 1, 3
        for frame, x in ((1, -2.0), (3, 2.0)):
            obj.location.x = x
            _ = obj.keyframe_insert("location", frame=frame)
        scene.frame_set(2)
        options: dict[str, Any] = {"engine": "CYCLES", "device": "CPU", "quality": "PREVIEW", "samples": 2}
        first = agent.render.frames(self.folder, end=2, **options)
        self.assertEqual((first["rendered"], first["skipped"]), (2, 0))
        self.assertEqual(sorted(p.name for p in self.folder.iterdir()), ["0001.png", "0002.png"])
        stamp = (self.folder / "0001.png").stat().st_mtime_ns
        rest = agent.render.frames(self.folder, **options)
        self.assertEqual((rest["rendered"], rest["skipped"], len(rest["paths"])), (1, 2, 3))
        self.assertEqual((self.folder / "0001.png").stat().st_mtime_ns, stamp, "a frame already there is kept")
        self.assertEqual(scene.frame_current, 2)
        left, right = (agent.image.read(self.folder / name, origin="TOP")[..., 0].mean(axis=0) for name in ("0001.png", "0003.png"))
        columns = np.arange(24)
        self.assertLess((left * columns).sum() / left.sum(), (right * columns).sum() / right.sum(), "the cube moved")

    def test_a_stopped_frame_is_not_left_behind(self) -> None:
        _ = cube()
        _ = camera_and_light()
        with mock.patch.object(agent.render, "_render", side_effect=RuntimeError("stopped")), \
                self.assertRaises(RuntimeError):
            _ = agent.render.frames(self.folder, start=1, end=2)
        self.assertEqual(list(self.folder.glob("*.png")), [])

    def test_beauty_sheet(self) -> None:
        obj = cube()
        obj.hide_render = True  # Asked for by name: drawn, and hidden again after.
        scene = bpy.context.scene
        before, made = render_state(scene), counts()
        report = agent.render.beauty(obj, self.folder / "sheet.png", views=["front", "right", "top"], size=48,
                                     engine="CYCLES", device="CPU", quality="PREVIEW", samples=4, floor=True)
        self.assertEqual(report["views"], ["front", "right", "top"])
        self.assertEqual(len(report["view_seconds"]), 3)
        pixels = agent.image.read(report["path"], origin="TOP")
        self.assertEqual([pixels.shape[1], pixels.shape[0]], report["size"])
        self.assertGreaterEqual(pixels.shape[1], 3 * 48)
        self.assertGreater(pixels[-24, 24, 0], 2.0 * pixels[-24, 24, 1], "lit, and red")
        self.assertEqual((render_state(scene), counts()), (before, made), "nothing left over")
        self.assertTrue(obj.hide_render)

    def test_beauty_transparent(self) -> None:
        report = agent.render.beauty([cube()], self.folder / "cut.png", views="front", size=40, lens=None,
                                     engine="CYCLES", device="CPU", quality="PREVIEW", samples=2, transparent=True)
        pixels = agent.image.read(report["path"], origin="TOP")
        self.assertEqual(pixels.shape, (40, 40, 4))
        self.assertAlmostEqual(float(pixels[0, 0, 3]), 0.0, places=2)
        self.assertAlmostEqual(float(pixels[20, 20, 3]), 1.0, places=2)

    def test_scene_lights(self) -> None:
        obj = cube((0.8, 0.8, 0.8, 1.0))
        world = bpy.data.worlds.new("Black")
        assert world.node_tree is not None
        for node in world.node_tree.nodes:
            if node.type == 'BACKGROUND':
                cast(Any, node.inputs["Strength"]).default_value = 0.0
        bpy.context.scene.world = world
        options: dict[str, Any] = {"views": "front", "size": 32, "engine": "CYCLES", "device": "CPU", "samples": 2,
                                   "lighting": "SCENE", "quality": "PREVIEW"}
        dark = agent.image.read(agent.render.beauty(obj, self.folder / "dark.png", **options)["path"], origin="TOP")
        self.assertLess(float(dark[16, 16, :3].max()), 0.02, "the scene has no light")
        _ = bpy.ops.object.light_add(type='SUN', rotation=(np.pi / 2.0, 0.0, 0.0))
        lit = agent.image.read(agent.render.beauty(obj, self.folder / "lit.png", **options)["path"], origin="TOP")
        self.assertGreater(float(lit[16, 16, :3].min()), 0.2)


class DeviceTest(unittest.TestCase):
    @override
    def setUp(self) -> None:
        _ = bpy.ops.wm.read_factory_settings(use_empty=True)

    def test_devices(self) -> None:
        report = agent.render.devices()
        self.assertGreaterEqual(report["threads"], 1)
        self.assertEqual(report["usable"], bool(report["gpus"]) or report["backend"] != "NONE")

    def test_the_cpu_when_asked(self) -> None:
        self.assertEqual(_cycles.device_for("CPU"), "CPU")
        with mock.patch.dict(os.environ, {"BLENDER_AGENT_GPU": "0"}), \
                mock.patch.object(_cycles, "use_gpu", side_effect=AssertionError("asked for a GPU")):
            self.assertEqual(_cycles.device_for("AUTO"), "CPU")

    def test_a_build_without_kernels_does_not_try_the_gpu(self) -> None:
        listed = mock.Mock(type="OPTIX", use=False, meets_driver_requirement=True)
        with mock.patch.object(_cycles, "_backends", return_value=["OPTIX"]), \
                mock.patch.object(_cycles, "backend_devices", return_value=[listed]), \
                mock.patch.object(_cycles, "_has_kernels", return_value=False):
            self.assertEqual(_cycles.use_gpu(), "NONE")

    def test_a_virtual_macs_gpu_is_left_alone(self) -> None:
        given = mock.Mock()
        for name, found in (("Apple Paravirtual device (GPU - 0 cores)", "NONE"), ("Apple M4 (GPU - 10 cores)", "METAL")):
            listed = mock.Mock(type="METAL", use=False, meets_driver_requirement=True)
            listed.name = name
            given.get_devices_for_type.return_value = given.devices = [listed]
            with mock.patch.object(_cycles, "_backends", return_value=["METAL"]), \
                    mock.patch.object(_cycles, "preferences", return_value=given), \
                    mock.patch.object(_cycles, "_has_kernels", return_value=True):
                self.assertEqual(_cycles.use_gpu(), found)

    def test_unknown_backend(self) -> None:
        with self.assertRaises(ValueError) as caught:
            _ = agent.render.use_gpu("VOODOO")
        self.assertIn("OPTIX", str(caught.exception))
