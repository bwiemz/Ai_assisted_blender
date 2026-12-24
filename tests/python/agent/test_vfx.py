# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# (tmp is set in setUp, as unittest does)
# pyright: reportUninitializedInstanceVariable=false

"""Game VFX outputs: ``agent.vfx`` vertex animation textures and flipbooks."""

import itertools
import json
import tempfile
import unittest
from pathlib import Path
from typing import override

import bpy
import numpy as np
import numpy.typing as npt
from agent import vfx

F64 = npt.NDArray[np.float64]


def evaluated_positions(obj: bpy.types.Object) -> F64:
    evaluated = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    mesh = evaluated.to_mesh()
    assert mesh is not None
    try:
        co = np.zeros(len(mesh.vertices) * 3, dtype=np.float32)
        mesh.vertices.foreach_get("co", co)
    finally:
        evaluated.to_mesh_clear()
    return co.reshape(-1, 3).astype(np.float64)


def exr_channel_types(path: Path) -> dict[str, int]:
    """The pixel type of each channel in an OpenEXR header: 0 uint, 1 half, 2 float."""
    data = path.read_bytes()
    marker = b"channels\x00chlist\x00"
    i = data.index(marker) + len(marker)
    size = int.from_bytes(data[i:i + 4], "little")
    i += 4
    end = i + size - 1
    types: dict[str, int] = {}
    while i < end:
        j = data.index(b"\x00", i)
        name = data[i:j].decode()
        types[name] = int.from_bytes(data[j + 1:j + 5], "little")
        i = j + 17
    return types


def png_pixels(path: Path) -> npt.NDArray[np.float32]:
    """A PNG's stored values, top row first."""
    image = bpy.data.images.load(str(path), check_existing=False)
    try:
        settings = image.colorspace_settings
        assert settings is not None
        settings.name = 'Non-Color'  # pyright: ignore[reportAttributeAccessIssue]
        size = np.zeros(2, dtype=np.int32)
        image.size.foreach_get(size)
        pixels = np.empty(int(size[0]) * int(size[1]) * 4, dtype=np.float32)
        image.pixels.foreach_get(pixels)
    finally:
        bpy.data.images.remove(image)
    return pixels.reshape(int(size[1]), int(size[0]), 4)[::-1]


class VfxTest(unittest.TestCase):
    tmp: tempfile.TemporaryDirectory[str]

    @override
    def setUp(self) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    @property
    def out(self) -> Path:
        return Path(self.tmp.name, "vfx")

    def waving_grid(self, cuts: int) -> bpy.types.Object:
        _ = bpy.ops.mesh.primitive_grid_add(x_subdivisions=cuts, y_subdivisions=cuts, size=2.0, location=(1.0, 0.0, 0.5))
        obj = bpy.context.object
        assert obj is not None
        obj.name = "Flag"
        wave = obj.modifiers.new("Wave", 'WAVE')
        assert isinstance(wave, bpy.types.WaveModifier)
        wave.height = 0.3
        wave.width = 0.6
        wave.speed = 0.1
        return obj

    def test_vat_roundtrip(self) -> None:
        flag = self.waving_grid(100)  # 101 x 101 = 10201 vertices: two texture rows a frame
        manifest = vfx.export_vat(flag, frame_start=1, frame_end=12, out_dir=self.out, png=True)
        self.assertEqual((manifest["vertex_count"], manifest["frame_count"]), (10201, 12))
        self.assertEqual((manifest["width"], manifest["rows_per_frame"], manifest["height"]), (8192, 2, 24))
        on_disk = json.loads(Path(manifest["manifest"]).read_text())
        self.assertEqual(on_disk["position"], {"exr": "Flag_VAT_pos.exr", "png": "Flag_VAT_pos.png"})
        self.assertEqual(set(exr_channel_types(self.out / "Flag_VAT_pos.exr").values()), {1})  # half float
        expected = []
        for frame in range(1, 13):
            bpy.context.scene.frame_set(frame)
            expected.append(evaluated_positions(flag))
        truth = np.stack(expected)
        size = float(np.max(np.ptp(truth.reshape(-1, 3), axis=0)))
        for source in ("exr", "png"):
            decoded = vfx.decode_vat(manifest["manifest"], source=source)
            self.assertEqual(decoded.shape, truth.shape)
            self.assertLess(float(np.abs(decoded - truth).max()), 1e-3 * size, source)
        self.assertGreater(float(np.abs(truth[6] - truth[0]).max()), 0.05)  # it does move
        # The mesh to play it on: the first frame, with each vertex's texel in its UV map.
        made = bpy.data.objects[manifest["object"]]
        mesh = made.data
        assert isinstance(mesh, bpy.types.Mesh)
        rest = np.zeros(len(mesh.vertices) * 3)
        mesh.vertices.foreach_get("co", rest)
        np.testing.assert_allclose(rest.reshape(-1, 3), truth[0], atol=1e-6)
        self.assertEqual(len(made.modifiers), 0)
        uv_layer = mesh.uv_layers[manifest["uv_map"]]
        uv = np.zeros(len(mesh.loops) * 2, dtype=np.float32)
        uv_layer.data.foreach_get("uv", uv)
        loops = np.zeros(len(mesh.loops), dtype=np.int32)
        mesh.loops.foreach_get("vertex_index", loops)
        uv = uv.reshape(-1, 2)
        np.testing.assert_allclose(uv[:, 0], (loops % 8192 + 0.5) / 8192, atol=1e-6)
        np.testing.assert_allclose(uv[:, 1], 1.0 - (loops // 8192 + 0.5) / 24, atol=1e-6)
        # Exporting again reuses the mesh object.
        again = vfx.export_vat(flag, frame_start=1, frame_end=4, out_dir=self.out)
        self.assertEqual(again["object"], made.name)
        self.assertEqual(len([o for o in bpy.data.objects if o.name.startswith("Flag_VAT")]), 1)

    def test_vat_needs_fixed_topology(self) -> None:
        flag = self.waving_grid(8)
        build = flag.modifiers.new("Build", 'BUILD')
        assert isinstance(build, bpy.types.BuildModifier)
        build.frame_start, build.frame_duration = 1, 10
        with self.assertRaisesRegex(ValueError, "topology"):
            _ = vfx.export_vat(flag, frame_start=4, frame_end=8, out_dir=self.out)
        self.assertFalse(self.out.exists())
        self.assertIsNone(bpy.data.objects.get("Flag_VAT"))
        with self.assertRaises(ValueError):
            _ = vfx.export_vat(flag, frame_start=1, frame_end=6, out_dir=self.out, mode="RIGID")
        with self.assertRaises(ValueError):
            _ = vfx.export_vat(flag, frame_start=6, frame_end=6, out_dir=self.out)
        # A bake that fails after making its mesh (here: out_dir is a file) leaves nothing behind.
        flag.modifiers.remove(build)
        blocker = Path(self.tmp.name, "a_file")
        _ = blocker.write_text("not a folder")
        objects, meshes = len(bpy.data.objects), len(bpy.data.meshes)
        with self.assertRaises(OSError):
            _ = vfx.export_vat(flag, frame_start=1, frame_end=6, out_dir=blocker)
        self.assertIsNone(bpy.data.objects.get("Flag_VAT"))
        self.assertEqual((len(bpy.data.objects), len(bpy.data.meshes)), (objects, meshes))

    def test_flipbook_layout(self) -> None:
        _ = bpy.ops.mesh.primitive_cube_add(size=1.0)
        cube = bpy.context.object
        assert cube is not None
        cube.scale = (0.2, 0.2, 0.2)
        cube.keyframe_insert("scale", frame=1)
        cube.scale = (1.0, 1.0, 1.0)
        cube.keyframe_insert("scale", frame=8)
        counts = {name: len(getattr(bpy.data, name)) for name in ("scenes", "objects", "cameras", "lights", "worlds",
                                                                  "images")}
        report = vfx.render_flipbook(cube, frame_start=1, frame_end=8, columns=4, rows=2, cell=32, samples=1,
                                     out_path=self.out / "grow.png")
        self.assertEqual(report["frames"], list(range(1, 9)))
        pixels = png_pixels(Path(report["path"]))
        self.assertEqual(pixels.shape[:2], (64, 128))
        self.assertEqual(report["size"], [128, 64])
        cells = [pixels[y * 32:(y + 1) * 32, x * 32:(x + 1) * 32, 3] for y in range(2) for x in range(4)]
        coverage = [float((c > 0.5).mean()) for c in cells]
        np.testing.assert_allclose(coverage, report["coverage"], atol=1e-6)
        self.assertTrue(all(b > a for a, b in itertools.pairwise(coverage)), coverage)  # it grows, cell by cell
        self.assertGreater(coverage[-1], 0.3)
        self.assertEqual({name: len(getattr(bpy.data, name)) for name in counts}, counts)  # nothing left over
        self.assertEqual([s.name for s in cube.users_scene], [bpy.context.scene.name])
        # Its manifest for an engine's sprite (AGENT_FLIPBOOK), beside it.
        manifest = self.out / "grow.flipbook.json"
        self.assertEqual(report["manifest"], str(manifest))
        fps = bpy.context.scene.render.fps / bpy.context.scene.render.fps_base
        self.assertEqual(json.loads(manifest.read_text(encoding="utf-8")),
                         {"format": "AGENT_FLIPBOOK", "version": 1, "image": "grow.png", "size": [128, 64],
                          "columns": 4, "rows": 2, "cell": 32, "frames": list(range(1, 9)), "fps": fps,
                          "seconds": 8 / fps, "coverage": report["coverage"]})

    def test_flipbook_of_a_scene_restores_settings(self) -> None:
        scene = bpy.context.scene
        _ = bpy.ops.mesh.primitive_uv_sphere_add(radius=0.3, location=(-1.0, 0.0, 0.0))
        ball = bpy.context.object
        assert ball is not None
        ball.keyframe_insert("location", frame=1)
        ball.location.x = 1.0
        ball.keyframe_insert("location", frame=9)
        camera_data = bpy.data.cameras.new("Camera")
        camera_data.type = 'ORTHO'
        camera_data.ortho_scale = 3.0
        camera = bpy.data.objects.new("Camera", camera_data)
        camera.location = (0.0, -5.0, 0.0)
        camera.rotation_euler = (np.pi / 2, 0.0, 0.0)
        scene.collection.objects.link(camera)
        scene.camera = camera
        scene.render.engine = 'BLENDER_WORKBENCH'
        scene.render.resolution_x, scene.render.resolution_y = 640, 360
        scene.render.filepath = "//keep_me"
        scene.render.image_settings.file_format = 'OPEN_EXR'
        scene.render.image_settings.color_depth = '32'
        scene.render.image_settings.color_mode = 'RGB'
        scene.frame_set(4)
        report = vfx.render_flipbook(scene, frame_start=1, frame_end=9, columns=3, rows=1, cell=24, samples=1,
                                     out_path=self.out / "roll.png")
        self.assertEqual(report["frames"], [1, 5, 9])
        pixels = png_pixels(Path(report["path"]))
        centres = []
        for k in range(3):
            alpha = pixels[:, k * 24:(k + 1) * 24, 3]
            xs = np.nonzero(alpha > 0.5)[1]
            centres.append(float(xs.mean()))
        self.assertLess(centres[0], 10.0)  # left, middle, right
        self.assertTrue(10.0 < centres[1] < 14.0)
        self.assertGreater(centres[2], 14.0)
        self.assertEqual(scene.render.engine, 'BLENDER_WORKBENCH')
        self.assertEqual((scene.render.resolution_x, scene.render.resolution_y), (640, 360))
        self.assertEqual(scene.render.filepath, "//keep_me")
        settings = scene.render.image_settings
        self.assertEqual((settings.file_format, settings.color_depth, settings.color_mode), ('OPEN_EXR', '32', 'RGB'))
        self.assertEqual(scene.frame_current, 4)

    def test_flipbook_bad_input(self) -> None:
        _ = bpy.ops.mesh.primitive_cube_add()
        cube = bpy.context.object
        assert cube is not None
        png = self.out / "x.png"
        bad: list[dict[str, object]] = [
            {"columns": 0}, {"columns": 4, "rows": 4},  # 16 cells, 8 frames
            {"cell": 4}, {"out_path": self.out / "x.jpg"}, {"engine": "NOPE"},
        ]
        for kwargs in bad:
            arguments: dict[str, object] = {"frame_start": 1, "frame_end": 8, "columns": 2, "rows": 2, "cell": 16,
                                            "out_path": png, "samples": 1, **kwargs}
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                _ = vfx.render_flipbook(cube, **arguments)  # pyright: ignore[reportArgumentType]
        with self.assertRaisesRegex(ValueError, "camera"):
            _ = vfx.render_flipbook(bpy.context.scene, frame_start=1, frame_end=4, columns=2, rows=2, out_path=png)
        with self.assertRaises(TypeError):
            _ = vfx.render_flipbook(cube.data, frame_start=1, frame_end=4, columns=2, rows=2, out_path=png)  # pyright: ignore[reportArgumentType]
        self.assertFalse(png.exists())
        self.assertEqual(len(bpy.data.scenes), 1)


if __name__ == "__main__":
    unittest.main()
