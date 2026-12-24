# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""``agent.memory``: what a file's memory goes to, and freeing it without changing how anything looks."""

import tempfile
import unittest
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast, override

import agent
import bpy
import numpy as np


def material(name: str = "Wood") -> bpy.types.Material:
    made = bpy.data.materials.new(name)
    assert made.node_tree is not None
    ramp = made.node_tree.nodes.new("ShaderNodeValToRGB")
    ramp.name = "Ramp"
    value = made.node_tree.nodes.new("ShaderNodeValue")
    value.name = "Amount"
    curve = made.node_tree.nodes.new("ShaderNodeRGBCurve")
    curve.name = "Curve"
    texture = made.node_tree.nodes.new("ShaderNodeTexImage")
    texture.name = "Texture"
    mapping = made.node_tree.nodes.new("ShaderNodeMapping")
    mapping.name = "Mapping"
    return made


def node(owner: bpy.types.Material, name: str) -> Any:
    assert owner.node_tree is not None
    return owner.node_tree.nodes[name]


def plane(*materials: bpy.types.Material) -> bpy.types.Object:
    _ = bpy.ops.mesh.primitive_plane_add()
    obj = bpy.context.active_object
    assert obj is not None and isinstance(obj.data, bpy.types.Mesh)
    for item in materials:
        obj.data.materials.append(item)
    return obj


class MemoryTest(unittest.TestCase):
    folder: Path = Path()

    @override
    def setUp(self) -> None:
        _ = bpy.ops.wm.read_factory_settings(use_empty=True)
        agent.checkpoint.clear()
        held = tempfile.TemporaryDirectory()
        self.addCleanup(held.cleanup)
        self.folder = Path(held.name)

    def picture(self, name: str, size: int = 64, shade: float = 0.25) -> Path:
        pixels = np.full((size, size, 3), shade, dtype=np.float32)
        pixels[: size // 2] = 0.75
        return Path(agent.image.write(self.folder / name, pixels, origin="TOP"))

    def test_report(self) -> None:
        image = bpy.data.images.load(str(self.picture("a.png", 256)))
        first = agent.memory.report()
        self.assertFalse(image.has_data, "measuring loads nothing")
        self.assertEqual(first["images_mb"], 0.0)
        _ = image.pixels[0]
        _ = plane()
        _ = agent.checkpoint.push("here")
        report = agent.memory.report(top=1)
        self.assertAlmostEqual(report["images_mb"], 0.25, places=2)
        self.assertEqual([(item["type"], item["name"]) for item in report["heaviest"]], [("IMAGE", "a.png")])
        self.assertGreater(report["meshes_mb"] + report["checkpoints_mb"], -1e-9)
        self.assertEqual(report["unused"], {"IMAGE": 1})
        self.assertTrue(any("slim" in text for text in report["advice"]))

    def test_copies_become_one(self) -> None:
        wood = material()
        copies = [plane(wood), plane(cast(bpy.types.Material, wood.copy())), plane(cast(bpy.types.Material, wood.copy()))]
        other = plane(material("Stone"))
        self.assertEqual(agent.memory.report()["copies"], {"images": 0, "materials": 2})
        result = agent.memory.slim(meshes=False)
        self.assertEqual(result["materials_merged"], 2)
        self.assertEqual({obj.material_slots[0].material for obj in copies}, {wood})
        found = other.material_slots[0].material
        assert found is not None
        self.assertEqual(found.name, "Stone", "set alike under a name of its own: left alone")
        self.assertEqual(sorted(m.name for m in bpy.data.materials), ["Stone", "Wood"])

    def test_materials_that_differ_stay_apart(self) -> None:
        image = bpy.data.images.load(str(self.picture("a.png")))

        def input_changed(m: bpy.types.Material) -> None:
            node(m, "Principled BSDF").inputs["Roughness"].default_value = 0.9

        def value_changed(m: bpy.types.Material) -> None:
            node(m, "Amount").outputs[0].default_value = 0.7

        def ramp_changed(m: bpy.types.Material) -> None:
            node(m, "Ramp").color_ramp.elements[0].color = (1.0, 0.0, 0.0, 1.0)

        def ramp_moved(m: bpy.types.Material) -> None:
            node(m, "Ramp").color_ramp.elements[1].position = 0.4

        def ramp_interpolation(m: bpy.types.Material) -> None:
            node(m, "Ramp").color_ramp.interpolation = 'CONSTANT'

        def curve_changed(m: bpy.types.Material) -> None:
            mapping = node(m, "Curve").mapping
            mapping.curves[3].points[1].location = (1.0, 0.5)
            mapping.update()

        def image_changed(m: bpy.types.Material) -> None:
            node(m, "Texture").image = image

        def extension_changed(m: bpy.types.Material) -> None:
            node(m, "Texture").extension = 'CLIP'

        def mapping_changed(m: bpy.types.Material) -> None:
            node(m, "Mapping").inputs["Scale"].default_value = (2.0, 2.0, 2.0)

        def texture_mapping_changed(m: bpy.types.Material) -> None:
            node(m, "Texture").texture_mapping.scale = (3.0, 1.0, 1.0)

        def image_user_changed(m: bpy.types.Material) -> None:
            node(m, "Texture").image_user.frame_offset = 5

        def link_added(m: bpy.types.Material) -> None:
            assert m.node_tree is not None
            _ = m.node_tree.links.new(node(m, "Ramp").outputs["Color"], node(m, "Principled BSDF").inputs["Base Color"])

        def muted(m: bpy.types.Material) -> None:
            node(m, "Texture").mute = True

        def culled(m: bpy.types.Material) -> None:
            m.use_backface_culling = True

        def viewport_color(m: bpy.types.Material) -> None:
            m.diffuse_color = (1.0, 0.0, 0.0, 1.0)

        changes: tuple[Callable[[bpy.types.Material], None], ...] = (
            input_changed, value_changed, ramp_changed, ramp_moved, ramp_interpolation, curve_changed, image_changed,
            extension_changed, mapping_changed, texture_mapping_changed, image_user_changed, link_added, muted, culled,
            viewport_color)
        for change in changes:
            with self.subTest(change=change.__name__):
                wood = material()
                copy = cast(bpy.types.Material, wood.copy())
                objects = [plane(wood), plane(copy)]
                change(copy)
                merged = agent.memory.slim(unused=False, meshes=False)["materials_merged"]
                bpy.data.batch_remove([*objects, *bpy.data.materials])
                self.assertEqual(merged, 0)

    def test_images_of_one_file_become_one(self) -> None:
        path = str(self.picture("a.png"))
        first, second = bpy.data.images.load(path), bpy.data.images.load(path)
        linear, other = bpy.data.images.load(path), bpy.data.images.load(str(self.picture("b.png")))
        cast(Any, linear.colorspace_settings).name = "Non-Color"
        painted = bpy.data.images.load(path)
        painted.pixels[0] = 1.0
        painted.update()
        users: list[bpy.types.Material] = []
        for image in (first, second, linear, other, painted):
            users.append(material(f"M{len(users)}"))
            node(users[-1], "Texture").image = image
        _ = plane(*users)
        result = agent.memory.slim()
        self.assertEqual(result["images_merged"], 1)
        self.assertEqual([node(m, "Texture").image for m in users], [first, first, linear, other, painted])
        self.assertTrue(painted.is_dirty, "its changes are nowhere else")

    def test_unused_and_kept(self) -> None:
        _ = material("Loose")
        kept = material("Kept")
        kept.use_fake_user = True
        _ = plane()
        chained = bpy.data.materials.new("Chained")
        assert chained.node_tree is not None
        group = bpy.data.node_groups.new("Inner", "ShaderNodeTree")
        cast(Any, chained.node_tree.nodes.new("ShaderNodeGroup")).node_tree = group
        result = agent.memory.slim()
        self.assertEqual(result["unused_removed"], 3)
        self.assertEqual([m.name for m in bpy.data.materials], ["Kept"])
        self.assertEqual(len(bpy.data.node_groups), 0, "what only an unused block used goes with it")
        self.assertEqual(len(bpy.data.objects), 1)

    def test_pixels_are_let_go_and_come_back(self) -> None:
        image = bpy.data.images.load(str(self.picture("a.png", 512)))
        image.use_fake_user = True
        shade = image.pixels[0]
        result = agent.memory.slim()
        self.assertAlmostEqual(result["pixels_freed_mb"], 1.0, places=1)
        self.assertFalse(image.has_data)
        self.assertEqual(image.pixels[0], shade)

    def test_shrink_textures(self) -> None:
        big, small = self.picture("big.png", 256, 0.2), self.picture("small.png", 32)
        images = [bpy.data.images.load(str(path)) for path in (big, small)]
        held = bpy.data.images.new("Float", 256, 256, float_buffer=True)
        out = self.folder / "small"
        result = agent.memory.shrink_textures(64, out_dir=out)
        self.assertEqual([(s["name"], s["from"], s["to"]) for s in result["shrunk"]], [("big.png", [256, 256], [64, 64])])
        self.assertEqual(result["skipped"], [])
        self.assertEqual(tuple(cast(Any, images[0].size)), (64, 64))
        self.assertAlmostEqual(images[0].pixels[0], 0.2, delta=0.01)
        self.assertEqual(agent.image.read(big, origin="TOP").shape[0], 256, "the original stays")
        self.assertEqual(Path(images[0].filepath).parent, out)
        self.assertGreater(result["saved_mb"], 0.1)
        told = agent.memory.shrink_textures(64, out_dir=out, images=[images[1], held])
        self.assertEqual(sorted(item["name"] for item in told["skipped"]), ["Float", "small.png"])
        with self.assertRaises(ValueError) as caught:
            _ = agent.memory.shrink_textures(64, out_dir=out, images=["gone.png"])
        self.assertIn("gone.png", str(caught.exception))
        with self.assertRaises(ValueError):
            _ = agent.memory.shrink_textures(0, out_dir=out)
