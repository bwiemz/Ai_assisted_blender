# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""``agent.ingest`` textures: baking colour onto a retopology, and taking lighting out."""

import tempfile
import unittest
from pathlib import Path
from typing import Any, override

import agent
import bpy
import ingest_fixtures as fx
import numpy as np
import numpy.typing as npt

Floats = npt.NDArray[np.float64]


def mesh_of(obj: bpy.types.Object) -> bpy.types.Mesh:
    mesh = obj.data
    assert isinstance(mesh, bpy.types.Mesh)
    return mesh


def bilinear(image: Floats, uv: Floats) -> Floats:
    """Sample H x W x C ``image`` (bottom row first) at UVs, clamped at the borders."""
    height, width = image.shape[:2]
    x = np.clip(uv[:, 0] * width - 0.5, 0.0, width - 1.0)
    y = np.clip(uv[:, 1] * height - 0.5, 0.0, height - 1.0)
    x0, y0 = np.minimum(x.astype(int), width - 2), np.minimum(y.astype(int), height - 2)
    fx_, fy = (x - x0)[:, None], (y - y0)[:, None]
    return ((image[y0, x0] * (1 - fx_) + image[y0, x0 + 1] * fx_) * (1 - fy)
            + (image[y0 + 1, x0] * (1 - fx_) + image[y0 + 1, x0 + 1] * fx_) * fy)


def face_centres(obj: bpy.types.Object) -> tuple[Floats, Floats]:
    """Each face's centre (world) and UV centre (active UV map)."""
    mesh = mesh_of(obj)
    counts = np.zeros(len(mesh.polygons), dtype=np.int32)
    mesh.polygons.foreach_get("loop_total", counts)
    face_of = np.repeat(np.arange(len(counts)), counts)
    corner_verts = np.zeros(len(mesh.loops), dtype=np.int32)
    mesh.loops.foreach_get("vertex_index", corner_verts)
    co = np.zeros(len(mesh.vertices) * 3, dtype=np.float32)
    mesh.vertices.foreach_get("co", co)
    layer = mesh.uv_layers.active
    assert layer is not None
    uv = np.zeros(len(mesh.loops) * 2, dtype=np.float32)
    layer.uv.foreach_get("vector", uv)
    matrix = np.array(obj.matrix_world)
    points = co.reshape(-1, 3)[corner_verts] @ matrix[:3, :3].T + matrix[:3, 3]
    centres, uv_centres = np.zeros((len(counts), 3)), np.zeros((len(counts), 2))
    np.add.at(centres, face_of, points)
    np.add.at(uv_centres, face_of, uv.reshape(-1, 2))
    return centres / counts[:, None], uv_centres / counts[:, None]


class IngestTextureTest(unittest.TestCase):
    folder: Path = Path()

    @override
    def setUp(self) -> None:
        _ = bpy.ops.wm.read_factory_settings(use_empty=True)
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def test_delight_removes_known_lighting(self) -> None:
        lit = fx.checker_sphere()
        covered = lit.covered
        before = fx.luminance(fx.to_linear(fx.pixels(lit.image)[..., :3]))
        self.assertGreater(np.corrcoef(before[covered], lit.facing[covered])[0, 1], 0.8)

        report = agent.ingest.delight(lit.obj)
        image = report["image"]
        self.assertEqual(image.name, f"{lit.image.name}_delit")
        self.assertIsNone(report["filepath"])
        self.assertEqual(len(report["lighting_fit"]["sh"]), 9)
        self.assertGreater(report["lighting_fit"]["r2"], 0.9)
        albedo = fx.to_linear(fx.pixels(image)[..., :3])[covered]
        after = fx.luminance(albedo)
        self.assertLess(abs(np.corrcoef(after, lit.facing[covered])[0, 1]), 0.1)
        truth = lit.albedo[covered]
        scale = float((albedo * truth).sum() / (albedo * albedo).sum())  # albedo is known up to a scale
        error = np.sqrt(np.mean((scale * albedo - truth) ** 2)) / np.sqrt(np.mean(truth ** 2))
        self.assertLessEqual(error, 0.06)
        # The source image is left as it was.
        np.testing.assert_allclose(fx.luminance(fx.to_linear(fx.pixels(lit.image)[..., :3])), before)

    def test_delight_keeps_flat_albedo(self) -> None:
        flat = fx.checker_sphere(lit=False)
        out = self.folder / "flat_delit.png"
        report = agent.ingest.delight(flat.obj, out=str(out))
        self.assertEqual(report["filepath"], str(out))
        self.assertTrue(out.is_file())
        source = fx.pixels(flat.image)[..., :3][flat.covered]
        result = fx.pixels(report["image"])[..., :3][flat.covered]
        self.assertLessEqual(float(np.abs(result - source).max()), 0.02)

    def test_transfer_colour_to_retopo(self) -> None:
        source = fx.striped_icosphere()
        target = agent.retopo.quad_remesh(source, 1500)
        _ = agent.uv.unwrap(target, texture_size=512)
        report = agent.ingest.transfer(source, target, size=512, out_dir=str(self.folder))
        image = report["image"]
        self.assertTrue(Path(report["base_color"]).is_file())
        self.assertLess(report["missed_texels"], 0.01)

        centres, uv_centres = face_centres(target)
        baked = bilinear(fx.pixels(image)[..., :3], uv_centres)
        delta = np.linalg.norm(fx.lab(baked) - fx.lab(fx.stripes(centres)), axis=1)
        self.assertLess(float(delta.mean()), 5.0)

        # The target's material shows the baked image.
        materials = mesh_of(target).materials
        self.assertEqual(len(materials), 1)
        material = materials[0]
        assert material is not None and material.node_tree is not None
        shader = next(node for node in material.node_tree.nodes if node.type == 'BSDF_PRINCIPLED')
        inputs = shader.inputs
        assert inputs is not None
        links = inputs["Base Color"].links
        assert links is not None
        link = links[0]
        self.assertEqual(getattr(link.from_node, "image", None), image)

    def test_bad_arguments_name_themselves(self) -> None:
        lit = fx.checker_sphere()
        other = fx.checker_sphere(name="Other")
        calls: list[tuple[Any, str]] = [
            (lambda: agent.ingest.delight(lit.obj, image="Nope"), "Nope"),
            (lambda: agent.ingest.delight(lit.obj, uv_map="Nope"), "Nope"),
            (lambda: agent.ingest.delight(lit.obj, strength=-1.0), "strength"),
            (lambda: agent.ingest.delight(lit.obj, out=str(self.folder / "x.jpg")), "out"),
            (lambda: agent.ingest.transfer(lit.obj, lit.obj, out_dir=str(self.folder)), "target"),
            (lambda: agent.ingest.transfer(lit.obj, other.obj, size=0, out_dir=str(self.folder)), "size"),
            (lambda: agent.ingest.transfer(lit.obj, other.obj, cage="FAR", out_dir=str(self.folder)), "cage"),
            (lambda: agent.ingest.transfer(lit.obj, other.obj, uv_map="Nope", out_dir=str(self.folder)), "Nope"),
        ]
        for call, name in calls:
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, name):
                call()
        bare = bpy.data.objects.new("Bare", bpy.data.meshes.new("Bare"))
        bpy.context.scene.collection.objects.link(bare)
        with self.assertRaisesRegex(ValueError, "Bare"):
            _ = agent.ingest.delight(bare)


if __name__ == "__main__":
    _ = unittest.main()
