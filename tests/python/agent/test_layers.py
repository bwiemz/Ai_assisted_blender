# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# pyright: reportUninitializedInstanceVariable=false

"""Texture layer stacks (``agent.texture.LayerStack``) and one-call channel bakes."""

import math
import tempfile
import unittest
from pathlib import Path
from typing import override
from unittest import mock

import agent
import agent.texture.layers as layers_module
import bpy
import numpy as np
import numpy.typing as npt
from agent.texture import LayerStack, Mask
from agent.texture._png import write_png

Pixels = npt.NDArray[np.float32]

SIZE = 64


def srgb(linear: float) -> float:
    return linear * 12.92 if linear <= 0.0031308 else 1.055 * linear ** (1.0 / 2.4) - 0.055


def plane(name: str = "Plane") -> bpy.types.Object:
    """A 2 x 2 plane in XY whose UVs map x, y in -1..1 to u, v in 0..1, with a material."""
    bpy.ops.mesh.primitive_plane_add(size=2.0)
    obj = bpy.context.active_object
    assert obj is not None and isinstance(obj.data, bpy.types.Mesh)
    obj.name = name
    obj.data.materials.append(bpy.data.materials.new(f"{name}Mat"))
    return obj


def material_of(obj: bpy.types.Object) -> bpy.types.Material:
    material = obj.material_slots[0].material
    assert material is not None
    return material


def read(path: str) -> Pixels:
    """A PNG's stored values (no colour transform), bottom row first, as H x W x 4."""
    image = bpy.data.images.load(path)
    settings = image.colorspace_settings
    assert settings is not None
    settings.name = 'Non-Color'  # pyright: ignore[reportAttributeAccessIssue]
    size = np.zeros(2, dtype=np.int32)
    image.size.foreach_get(size)
    values = np.zeros(int(size[0]) * int(size[1]) * 4, dtype=np.float32)
    image.pixels.foreach_get(values)
    bpy.data.images.remove(image)
    return values.reshape(int(size[1]), int(size[0]), 4)


def column(u: float) -> int:
    return int(u * SIZE)


def u_of(col: int) -> float:
    return (col + 0.5) / SIZE


class LayerTestCase(unittest.TestCase):
    folder: tempfile.TemporaryDirectory[str]
    obj: bpy.types.Object
    stack: LayerStack

    @override
    def setUp(self) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        self.folder = tempfile.TemporaryDirectory()
        self.obj = plane()
        self.stack = LayerStack.create(material_of(self.obj))

    @override
    def tearDown(self) -> None:
        self.folder.cleanup()

    def bake(self, *channels: str, **kwargs: object) -> dict[str, Pixels]:
        files = agent.texture.bake_channels(self.obj, channels=channels or None, size=SIZE,
                                            out_dir=self.folder.name, **kwargs)  # pyright: ignore[reportArgumentType]
        return {channel: read(path) for channel, path in files.items()}


class StackTest(LayerTestCase):
    def test_masked_multiply_compiles_to_one_principled(self) -> None:
        _ = self.stack.add_fill("Red", {"base_color": (1.0, 0.0, 0.0)})
        _ = self.stack.add_fill("Blue", {"base_color": (0.0, 0.0, 1.0)}, blend="MULTIPLY", opacity=0.5,
                                mask=Mask("PROCEDURAL", "GRADIENT"))
        material = material_of(self.obj)
        tree = material.node_tree
        assert tree is not None
        principled = [n for n in tree.nodes if n.bl_idname == "ShaderNodeBsdfPrincipled"]
        self.assertEqual(len(principled), 1)
        base = principled[0].inputs["Base Color"].links[0].from_node  # pyright: ignore[reportOptionalSubscript]
        assert isinstance(base, bpy.types.ShaderNodeGroup)
        self.assertEqual(base.node_tree, bpy.data.node_groups[f"AGT_{material.name}_base_color"])
        loaded = LayerStack.load(material)
        self.assertEqual(loaded.layers(), self.stack.layers())
        self.assertEqual([layer["name"] for layer in loaded.layers()], ["Red", "Blue"])
        self.assertEqual(loaded.layers()[1]["mask"]["source"], "GRADIENT")

        # Red x (1 - f) + red x blue x f, f = 0.5 x the gradient (u across the plane).
        baked = self.bake("base_color", "roughness")
        for col in (3, 20, 45, 60):
            expected = srgb(1.0 - 0.5 * u_of(col))
            np.testing.assert_allclose(baked["base_color"][32, col, :3], (expected, 0.0, 0.0), atol=2 / 255)
        np.testing.assert_allclose(baked["roughness"][..., 0], 0.5, atol=1e-4)  # the default

    def test_move_changes_the_result(self) -> None:
        _ = self.stack.add_fill("Red", {"base_color": (1.0, 0.0, 0.0)})
        _ = self.stack.add_fill("Green", {"base_color": (0.0, 1.0, 0.0)}, opacity=0.5)
        np.testing.assert_allclose(self.bake("base_color")["base_color"][32, 32, :3],
                                   (srgb(0.5), srgb(0.5), 0.0), atol=2 / 255)
        self.stack.move("Green", 0)  # under the opaque red
        self.assertEqual([layer["name"] for layer in self.stack.layers()], ["Green", "Red"])
        np.testing.assert_allclose(self.bake("base_color")["base_color"][32, 32, :3], (1.0, 0.0, 0.0), atol=2 / 255)
        self.stack.move("Red", -2)
        self.assertEqual([layer["name"] for layer in self.stack.layers()], ["Red", "Green"])

    def test_set_remove_and_names(self) -> None:
        name = self.stack.add_fill("Rough", {"roughness": 0.3})
        self.assertEqual(name, "Rough")
        self.assertEqual(self.stack.add_fill("Rough", {"metallic": 1.0}), "Rough.001")
        self.assertAlmostEqual(float(self.bake("roughness")["roughness"][32, 32, 0]), 0.3, delta=0.01)
        self.stack.set("Rough", opacity=0.5)  # over the default 0.5
        self.assertAlmostEqual(float(self.bake("roughness")["roughness"][32, 32, 0]), 0.4, delta=0.01)
        self.stack.set("Rough", enabled=False)
        self.assertAlmostEqual(float(self.bake("roughness")["roughness"][32, 32, 0]), 0.5, delta=0.01)
        self.stack.remove("Rough.001")
        self.assertEqual([layer["name"] for layer in self.stack.layers()], ["Rough"])
        _ = self.stack.add_fill("Bottom", {"metallic": 0.0}, index=0)
        _ = self.stack.add_fill("Top", {"metallic": 0.0}, index=-1)
        _ = self.stack.add_fill("Middle", {"metallic": 0.0}, index=-2)
        self.assertEqual([layer["name"] for layer in self.stack.layers()], ["Bottom", "Rough", "Middle", "Top"])
        with self.assertRaises(IndexError):
            _ = self.stack.add_fill("Far", {"metallic": 0.0}, index=5)
        for name in ("Bottom", "Middle", "Top"):
            self.stack.remove(name)
        with self.assertRaises(ValueError):
            self.stack.set("Rough", colour=1.0)
        with self.assertRaises(ValueError):
            self.stack.set("Rough", blend="BURN")
        with self.assertRaises(TypeError):
            self.stack.set("Rough", enabled="False")
        with self.assertRaises(ValueError):
            _ = self.stack.add_fill("x" * 61, {"metallic": 0.0})
        with self.assertRaises(ValueError):
            self.stack.remove("Nope")
        with self.assertRaises(IndexError):
            self.stack.move("Rough", 3)

    def test_unknown_channels(self) -> None:
        with self.assertRaises(ValueError):
            _ = self.stack.add_fill("Gloss", {"glossiness": 0.5})
        with self.assertRaises(ValueError):  # a real channel this stack does not have
            _ = self.stack.add_fill("Glow", {"emission": (1.0, 1.0, 1.0)})
        with self.assertRaises(ValueError):
            _ = LayerStack.create(material_of(self.obj), ("base_color", "bogus"))
        with self.assertRaises(ValueError):
            _ = agent.texture.bake_channels(self.obj, channels=("bogus",), out_dir=self.folder.name)
        self.assertEqual(self.stack.layers(), [])

    def test_bad_input(self) -> None:
        bad: list[dict[str, object]] = [
            {"values": {"base_color": (1.0, 0.0)}}, {"values": {"roughness": "high"}},
            {"values": {"roughness": math.nan}}, {"values": {"normal": (0.0, 0.0, -1.0)}}, {"values": {}},
            {"values": {"roughness": 0.3}, "opacity": 1.5}, {"values": {"roughness": 0.3}, "blend": "BURN"},
            {"values": {"roughness": 0.3}, "name": " "},
        ]
        for kwargs in bad:
            with self.assertRaises(ValueError, msg=str(kwargs)):
                _ = self.stack.add_fill(**{"name": "Bad", **kwargs})  # pyright: ignore[reportArgumentType]
        with self.assertRaises(ValueError):
            _ = Mask("STENCIL", "x")
        with self.assertRaises(ValueError):
            _ = Mask("PROCEDURAL", "PLAID")
        with self.assertRaises(ValueError):
            _ = Mask("IMAGE", "x", channel="L")
        with self.assertRaises(ValueError):
            _ = Mask("IMAGE", "x", levels=(0.5, 0.5))
        with self.assertRaises(ValueError):  # an unknown procedural input
            _ = self.stack.add_fill("Bad", {"roughness": 0.3}, mask=Mask("PROCEDURAL", "NOISE", params={"Size": 2}))
        with self.assertRaises(ValueError):
            _ = self.stack.add_fill("Bad", {"roughness": 0.3}, mask=Mask("MESH_MAP", "nothing_ao"))
        with self.assertRaises(ValueError):
            _ = self.stack.add_image("Bad", str(Path(self.folder.name) / "missing.png"), {"roughness": "R"})
        with self.assertRaises(ValueError):
            _ = self.stack.add_gradient("Bad", "Z", [(0.0, (0, 0, 0)), (1.0, (1, 1, 1))], space="UV")
        with self.assertRaises(ValueError):
            _ = self.stack.add_gradient("Bad", "X", [(1.5, (0, 0, 0))])
        with self.assertRaises(ValueError):
            _ = self.stack.add_procedural("Bad", "NOISE", {}, {"normal": (0.0, 0.0, 1.0)})
        for size in (0, 8193, 2.5, True):
            with self.assertRaises(ValueError, msg=str(size)):
                _ = self.stack.add_paint("Bad", size=size, channels=("roughness",))  # pyright: ignore[reportArgumentType]
        with self.assertRaises(TypeError):
            _ = LayerStack.create(self.obj)  # pyright: ignore[reportArgumentType]
        with self.assertRaises(ValueError):
            _ = LayerStack.load(bpy.data.materials.new("Plain"))
        self.assertEqual(self.stack.layers(), [])
        self.assertNotIn("AGT_check", bpy.data.node_groups)


class SourcesTest(LayerTestCase):
    def test_image_paint_and_procedural_layers(self) -> None:
        path = str(Path(self.folder.name) / "rough.png")
        pixels = np.zeros((SIZE, SIZE, 3), dtype=np.float32)
        pixels[..., 1] = np.linspace(0.0, 1.0, SIZE)[None, :]  # green rises along u
        _ = write_png(path, pixels)
        _ = self.stack.add_image("Rough", path, {"roughness": "G"})
        roughness = self.bake("roughness")["roughness"][..., 0]
        np.testing.assert_allclose(roughness[32, [4, 32, 60]], np.linspace(0.0, 1.0, SIZE)[[4, 32, 60]], atol=0.01)

        # Paint: alpha is the layer's own factor; unpainted texels show what is below.
        _ = self.stack.add_fill("Half", {"metallic": 0.5})
        _ = self.stack.add_paint("Paint", size=SIZE, channels=("metallic",))
        image = self.stack.paint_image("Paint", "metallic")
        paint = np.zeros((SIZE, SIZE, 4), dtype=np.float32)
        paint[:, : SIZE // 2] = (0.9, 0.9, 0.9, 1.0)
        image.pixels.foreach_set(paint.reshape(-1).tolist())
        metallic = self.bake("metallic")["metallic"][..., 0]
        self.assertAlmostEqual(float(metallic[32, 10]), 0.9, delta=0.01)
        self.assertAlmostEqual(float(metallic[32, 50]), 0.5, delta=0.01)

        # Renaming the material renames its groups (the old ones go) but keeps the paint images.
        material = material_of(self.obj)
        material.name = "Renamed"
        self.stack.compile()
        self.stack.set("Paint", blend="MIX")
        self.assertIn("AGT_Renamed_metallic", bpy.data.node_groups)
        self.assertNotIn("AGT_PlaneMat_metallic", bpy.data.node_groups)
        self.assertEqual(self.stack.paint_image("Paint", "metallic"), image)
        self.assertAlmostEqual(float(self.bake("metallic")["metallic"][32, 10, 0]), 0.9, delta=0.01)

        # A checker ranging metallic over 0..1: both ends present.
        self.stack.remove("Paint")
        self.stack.remove("Half")
        self.assertNotIn("AGT_PlaneMat_Paint_metallic", bpy.data.images)
        _ = self.stack.add_procedural("Checker", "CHECKER", {"Scale": 2.0}, {"metallic": (0.0, 1.0)})
        metallic = self.bake("metallic")["metallic"][..., 0]
        self.assertLess(float(metallic.min()), 0.01)
        self.assertGreater(float(metallic.max()), 0.99)
        # A gradient (u across the plane) ranging metallic from 0.2 to 0.8, and as a factor
        # applying roughness 1.0.
        self.stack.remove("Checker")
        self.stack.remove("Rough")
        _ = self.stack.add_procedural("Ramp", "GRADIENT", {}, {"metallic": (0.2, 0.8), "roughness": 1.0})
        baked = self.bake("metallic", "roughness")
        for col in (4, 32, 60):
            self.assertAlmostEqual(float(baked["metallic"][32, col, 0]), 0.2 + 0.6 * u_of(col), delta=0.01)
            self.assertAlmostEqual(float(baked["roughness"][32, col, 0]), 0.5 + 0.5 * u_of(col), delta=0.01)

        with self.assertRaises(ValueError):  # colour and data from one image's RGB
            _ = self.stack.add_image("Mixed", path, {"base_color": "RGB", "roughness": "R"})

    def test_masks(self) -> None:
        mesh = self.obj.data
        assert isinstance(mesh, bpy.types.Mesh)
        attribute = mesh.color_attributes.new("Paint", 'FLOAT_COLOR', 'POINT')
        assert isinstance(attribute, bpy.types.FloatColorAttribute)
        co = np.zeros(len(mesh.vertices) * 3)
        mesh.vertices.foreach_get("co", co)
        right = (co.reshape(-1, 3)[:, 0] > 0.0).astype(np.float32)
        attribute.data.foreach_set("color", np.repeat(right, 4))
        # Roughness 1 where the vertex colour is: 0.5 + 0.5 u across the plane.
        _ = self.stack.add_fill("Wet", {"roughness": 1.0}, mask=Mask("VERTEX_COLOR", "Paint"))
        roughness = self.bake("roughness")["roughness"][..., 0]
        for col in (4, 32, 60):
            self.assertAlmostEqual(float(roughness[32, col]), 0.5 + 0.5 * u_of(col), delta=0.01)
        # A mesh map (position: u again), inverted and through levels 0.25..0.75.
        position = agent.texture.bake_mesh_maps(self.obj, size=SIZE, maps=("POSITION",))["POSITION"]
        mask = Mask("MESH_MAP", position.name, invert=True, levels=(0.25, 0.75))
        self.stack.set("Wet", mask=mask)
        roughness = self.bake("roughness")["roughness"][..., 0]
        for col in (4, 32, 60):
            factor = 1.0 - min(max((u_of(col) - 0.25) / 0.5, 0.0), 1.0)
            self.assertAlmostEqual(float(roughness[32, col]), 0.5 + 0.5 * factor, delta=0.02)
        # Levels clamp before the opacity scales the mask (it does not reach past 1 at u = 0).
        self.stack.set("Wet", opacity=0.5)
        self.assertAlmostEqual(float(self.bake("roughness")["roughness"][32, 4, 0]), 0.75, delta=0.01)
        self.stack.set("Wet", opacity=1.0)
        # The mask's image removed: changes fail and leave the stack as it was, until it is fixed.
        layers = self.stack.layers()
        bpy.data.images.remove(position)
        with self.assertRaises(ValueError):
            _ = self.stack.add_fill("More", {"metallic": 1.0})
        images = sorted(i.name for i in bpy.data.images)
        with self.assertRaises(ValueError):  # nor are its new paint images kept
            _ = self.stack.add_paint("More", size=8, channels=("metallic",))
        self.assertEqual(sorted(i.name for i in bpy.data.images), images)
        self.assertEqual(self.stack.layers(), layers)
        self.assertEqual(LayerStack.load(material_of(self.obj)).layers(), layers)
        self.stack.set("Wet", mask=None)
        self.assertAlmostEqual(float(self.bake("roughness")["roughness"][32, 4, 0]), 1.0, delta=0.01)


class NormalTest(LayerTestCase):
    stack: LayerStack

    @override
    def setUp(self) -> None:
        super().setUp()
        self.stack = LayerStack.create(material_of(self.obj), ("base_color", "normal", "height"), bump_distance=0.5)

    def test_normal_layers_combine(self) -> None:
        scene = bpy.context.scene
        assert scene is not None
        scene.render.bake.normal_g = 'NEG_Y'  # the scene's own setting does not leak into the bake
        _ = self.stack.add_fill("Tilt X", {"normal": (0.6, 0.0, 0.8)})
        np.testing.assert_allclose(self.bake("normal")["normal"][32, 32, :3], (0.8, 0.5, 0.9), atol=0.01)
        _ = self.stack.add_fill("Tilt Y", {"normal": (0.0, 0.6, 0.8)})
        # Whiteout: (0.6 + 0, 0 + 0.6, 0.8 x 0.8), normalized.
        combined = np.array([0.6, 0.6, 0.64]) / math.sqrt(0.6 ** 2 * 2 + 0.64 ** 2)
        np.testing.assert_allclose(self.bake("normal")["normal"][32, 32, :3], combined * 0.5 + 0.5, atol=0.01)
        # At half opacity: halfway from flat to the layer's normal, normalized.
        self.stack.remove("Tilt Y")
        self.stack.set("Tilt X", opacity=0.5)
        half = np.array([0.3, 0.0, 0.9]) / math.sqrt(0.3 ** 2 + 0.9 ** 2)
        np.testing.assert_allclose(self.bake("normal")["normal"][32, 32, :3], half * 0.5 + 0.5, atol=0.01)

    def test_height_bumps_the_normal(self) -> None:
        _ = self.stack.add_gradient("Ramp", "X", [(0.0, (0, 0, 0)), (1.0, (1, 1, 1))], channels=("height",))
        # Height rises 1 over the plane's 2 m, times the 0.5 m distance: slope 0.25 along +x.
        expected = np.array([-0.25, 0.0, 1.0]) / math.sqrt(1.0625)
        np.testing.assert_allclose(self.bake("normal")["normal"][32, 32, :3], expected * 0.5 + 0.5, atol=0.01)


class OwnershipTest(LayerTestCase):
    stack: LayerStack

    def test_a_new_material_under_an_old_name(self) -> None:
        _ = self.stack.add_fill("Red", {"base_color": (1.0, 0.0, 0.0)})
        first = material_of(self.obj)
        group = first.node_tree.nodes["AGT_base_color"].node_tree  # pyright: ignore[reportOptionalMemberAccess, reportAttributeAccessIssue]
        first.name = "Renamed"  # not recompiled: its groups keep the old name
        other = plane("Other")
        material_of(other).name = "PlaneMat"
        theirs = LayerStack.create(material_of(other))
        _ = theirs.add_fill("Blue", {"base_color": (0.0, 0.0, 1.0)})
        self.assertNotEqual(theirs.group_name("base_color"), group.name)
        np.testing.assert_allclose(self.bake("base_color")["base_color"][32, 32, :3], (1.0, 0.0, 0.0), atol=2 / 255)
        self.stack.compile()
        self.assertEqual(self.stack.group_name("base_color"), "AGT_Renamed_base_color")
        self.assertEqual(bpy.data.node_groups["AGT_Renamed_base_color"], group)  # the same group, renamed

    def test_a_copied_material_gets_its_own_paint(self) -> None:
        _ = self.stack.add_paint("Paint", size=SIZE, channels=("roughness",))
        image = self.stack.paint_image("Paint", "roughness")
        self.assertTrue(image.use_fake_user)
        paint = np.zeros((SIZE, SIZE, 4), dtype=np.float32)
        paint[:, : SIZE // 2] = (0.9, 0.9, 0.9, 1.0)
        image.pixels.foreach_set(paint.reshape(-1).tolist())
        original = material_of(self.obj)
        duplicate = original.copy()
        assert isinstance(duplicate, bpy.types.Material)
        other = plane("Other")
        other.material_slots[0].material = duplicate
        theirs = LayerStack.load(duplicate)
        theirs.compile()
        copied = theirs.paint_image("Paint", "roughness")
        self.assertNotEqual(copied, image)
        pixels = np.zeros(SIZE * SIZE * 4, dtype=np.float32)
        copied.pixels.foreach_get(pixels)
        np.testing.assert_array_equal(pixels, paint.reshape(-1))
        self.assertNotEqual(theirs.group_name("roughness"), self.stack.group_name("roughness"))
        theirs.remove("Paint")
        self.assertIn(image.name, bpy.data.images)
        self.assertEqual(LayerStack.load(original).paint_image("Paint", "roughness"), image)
        self.assertAlmostEqual(float(self.bake("roughness")["roughness"][32, 10, 0]), 0.9, delta=0.01)

    def test_the_original_committing_first_keeps_its_own(self) -> None:
        _ = self.stack.add_paint("Paint", size=SIZE, channels=("roughness",))
        image = self.stack.paint_image("Paint", "roughness")
        original = material_of(self.obj)
        duplicate = original.copy()
        assert isinstance(duplicate, bpy.types.Material)
        _ = LayerStack.load(original).add_fill("More", {"metallic": 1.0})
        self.assertEqual(LayerStack.load(original).paint_image("Paint", "roughness"), image)
        self.assertNotEqual(LayerStack.load(duplicate).paint_image("Paint", "roughness"), image)

    def test_a_copy_removing_a_layer_leaves_the_original_s_image(self) -> None:
        _ = self.stack.add_paint("Paint", size=SIZE, channels=("roughness",))
        image = self.stack.paint_image("Paint", "roughness")
        duplicate = material_of(self.obj).copy()
        assert isinstance(duplicate, bpy.types.Material)
        LayerStack.load(duplicate).remove("Paint")  # before the copy ever compiled
        self.assertIn(image.name, bpy.data.images)
        self.assertEqual(self.stack.paint_image("Paint", "roughness"), image)

    def test_create_on_a_copy_leaves_the_original(self) -> None:
        _ = self.stack.add_paint("Paint", size=SIZE, channels=("roughness",))
        image = self.stack.paint_image("Paint", "roughness")
        paint = np.full((SIZE * SIZE, 4), 0.9, dtype=np.float32)
        paint[:, 3] = 1.0
        image.pixels.foreach_set(paint.reshape(-1).tolist())
        original = material_of(self.obj)
        groups = {c: self.stack.group_name(c) for c in self.stack.channels}
        duplicate = original.copy()
        assert isinstance(duplicate, bpy.types.Material)
        theirs = LayerStack.create(duplicate, ("base_color", "roughness"))
        self.assertIn(image.name, bpy.data.images)
        for channel, name in groups.items():
            self.assertEqual(original.node_tree.nodes[f"AGT_{channel}"].node_tree.name, name)  # pyright: ignore[reportOptionalMemberAccess, reportAttributeAccessIssue]
        self.assertNotEqual(theirs.group_name("roughness"), groups["roughness"])
        self.assertAlmostEqual(float(self.bake("roughness")["roughness"][32, 32, 0]), 0.9, delta=0.01)

    def test_a_renamed_paint_image_is_still_found(self) -> None:
        _ = self.stack.add_paint("Paint", size=SIZE, channels=("roughness",))
        image = self.stack.paint_image("Paint", "roughness")
        image.name = "My painting"
        self.assertEqual(self.stack.paint_image("Paint", "roughness"), image)
        self.assertEqual(self.stack.layers()[0]["images"]["roughness"], "My painting")
        self.stack.remove("Paint")
        self.assertNotIn("My painting", bpy.data.images)

    def test_a_failed_commit_on_a_copy_leaves_the_original(self) -> None:
        position = agent.texture.bake_mesh_maps(self.obj, size=SIZE, maps=("POSITION",))["POSITION"]
        _ = self.stack.add_fill("Wet", {"roughness": 1.0}, mask=Mask("MESH_MAP", position.name))
        groups = {c: self.stack.group_name(c) for c in self.stack.channels}
        duplicate = material_of(self.obj).copy()
        assert isinstance(duplicate, bpy.types.Material)
        count = len(bpy.data.node_groups)
        bpy.data.images.remove(position)
        with self.assertRaises(ValueError):
            _ = LayerStack.load(duplicate).add_fill("More", {"metallic": 1.0})
        self.assertEqual(len(bpy.data.node_groups), count)
        self.assertEqual({c: bpy.data.node_groups[n].name for c, n in groups.items()}, groups)
        self.assertEqual(LayerStack.load(duplicate).layers(), self.stack.layers())

    def test_a_failed_create_leaves_no_stack(self) -> None:
        groups = len(bpy.data.node_groups)
        graph = layers_module._Graph  # pyright: ignore[reportPrivateUsage]
        build = graph.build

        def fail_on_the_material(self: object, tree: bpy.types.NodeTree | bpy.types.Material) -> object:
            if not isinstance(tree, bpy.types.Material):
                return build(self, tree)  # pyright: ignore[reportArgumentType]
            raise RuntimeError("injected")

        # Failing before anything is made, after the groups are, and after the state is stored too.
        cases = {"compile": mock.patch.object(layers_module, "_compile", side_effect=RuntimeError("injected")),
                 "groups": mock.patch.object(graph, "build", side_effect=RuntimeError("injected")),
                 "material": mock.patch.object(graph, "build", fail_on_the_material)}
        for case, patch in cases.items():
            with self.subTest(case):
                material = bpy.data.materials.new(f"Fresh {case}")
                with patch, self.assertRaises(RuntimeError):
                    _ = LayerStack.create(material)
                self.assertFalse(LayerStack.has_stack(material))
                self.assertEqual(len(bpy.data.node_groups), groups)

    def test_a_dropped_channel_s_group_stays_while_a_copy_uses_it(self) -> None:
        dropped = self.stack.group_name("metallic")
        duplicate = material_of(self.obj).copy()
        assert isinstance(duplicate, bpy.types.Material)
        self.stack = LayerStack.create(material_of(self.obj), ("base_color", "roughness"))
        self.assertIn(dropped, bpy.data.node_groups)  # the uncompiled copy still uses it
        LayerStack.load(duplicate).compile()  # now it has its own
        self.stack.compile()
        self.assertNotIn(dropped, bpy.data.node_groups)

    def test_an_uncompiled_copy_keeps_a_painting_the_original_drops(self) -> None:
        _ = self.stack.add_paint("Dirt", size=SIZE, channels=("roughness",))
        image = self.stack.paint_image("Dirt", "roughness")
        paint = np.full((SIZE * SIZE, 4), 0.6, dtype=np.float32)
        image.pixels.foreach_set(paint.reshape(-1).tolist())
        name = image.name
        duplicate = material_of(self.obj).copy()
        assert isinstance(duplicate, bpy.types.Material)
        self.stack.remove("Dirt")
        self.assertIn(name, bpy.data.images)  # the copy's nodes still use it
        copied = LayerStack.load(duplicate).paint_image("Dirt", "roughness")
        pixels = np.zeros(SIZE * SIZE * 4, dtype=np.float32)
        copied.pixels.foreach_get(pixels)
        np.testing.assert_allclose(pixels, paint.reshape(-1), atol=1e-6)
        self.stack.compile()  # no one uses it now
        self.assertNotIn(name, bpy.data.images)

    def test_a_painting_used_elsewhere_stays(self) -> None:
        _ = self.stack.add_paint("Decal", size=SIZE, channels=("roughness",))
        image = self.stack.paint_image("Decal", "roughness")
        other = bpy.data.materials.new("Elsewhere")
        tree = other.node_tree
        assert tree is not None
        node = tree.nodes.new("ShaderNodeTexImage")
        assert isinstance(node, bpy.types.ShaderNodeTexImage)
        node.image = image  # wired in by hand
        name = image.name
        self.stack.remove("Decal")
        self.assertIn(name, bpy.data.images)

    def test_create_over_a_damaged_stack(self) -> None:
        material = material_of(self.obj)
        material["agent_layers"] = "{not json"
        with self.assertRaisesRegex(ValueError, "damaged"):
            _ = LayerStack.load(material)
        with mock.patch.object(layers_module, "_compile", side_effect=RuntimeError("injected")), \
                self.assertRaises(RuntimeError):
            _ = LayerStack.create(material)
        self.assertEqual(material["agent_layers"], "{not json")  # a failed create leaves it as it was
        stack = LayerStack.create(material, ("base_color",))
        self.assertEqual(LayerStack.load(material).channels, stack.channels)

    def test_a_copy_after_a_rename_copies_the_painting(self) -> None:
        _ = self.stack.add_paint("Paint", size=SIZE, channels=("roughness",))
        image = self.stack.paint_image("Paint", "roughness")
        paint = np.full((SIZE * SIZE, 4), 0.7, dtype=np.float32)
        image.pixels.foreach_set(paint.reshape(-1).tolist())
        image.name = "Renamed painting"  # the stored name is now stale
        duplicate = material_of(self.obj).copy()
        assert isinstance(duplicate, bpy.types.Material)
        copied = LayerStack.load(duplicate).paint_image("Paint", "roughness")
        self.assertNotEqual(copied, image)
        pixels = np.zeros(SIZE * SIZE * 4, dtype=np.float32)
        copied.pixels.foreach_get(pixels)
        np.testing.assert_allclose(pixels, paint.reshape(-1), atol=1e-6)

    def test_swapped_paint_image_names(self) -> None:
        _ = self.stack.add_paint("A", size=SIZE, channels=("roughness",))
        _ = self.stack.add_paint("B", size=SIZE, channels=("roughness",))
        a, b = self.stack.paint_image("A", "roughness"), self.stack.paint_image("B", "roughness")
        a_name, b_name = a.name, b.name
        a.name = "swap"
        b.name = a_name
        a.name = b_name
        self.assertEqual(self.stack.paint_image("A", "roughness"), a)
        self.assertEqual(self.stack.paint_image("B", "roughness"), b)
        self.assertEqual(self.stack.layers()[0]["images"]["roughness"], b_name)

    def test_image_paths_are_stored_absolute(self) -> None:
        with self.assertRaisesRegex(ValueError, "not saved"):  # relative to an unsaved file
            _ = self.stack.add_image("Rel", "//albedo.png", {"base_color": "RGB"})
        folder = Path(self.folder.name)
        _ = write_png(folder / "albedo.png", np.full((4, 4, 3), 0.5), bit_depth=8)
        _ = bpy.ops.wm.save_as_mainfile(filepath=str(folder / "scene.blend"))
        _ = self.stack.add_image("Rel", "//albedo.png", {"base_color": "RGB"})
        _ = self.stack.add_fill("Masked", {"roughness": 1.0}, mask=Mask("IMAGE", "//albedo.png"))
        absolute = str((folder / "albedo.png").resolve())
        self.assertEqual(self.stack.layers()[0]["path"], absolute)
        self.assertEqual(self.stack.layers()[1]["mask"]["source"], absolute)
        (folder / "elsewhere").mkdir()
        _ = bpy.ops.wm.save_as_mainfile(filepath=str(folder / "elsewhere" / "scene.blend"))
        self.stack.compile()  # still finds the file

    def test_create_again_cleans_up(self) -> None:
        _ = self.stack.add_paint("Paint", size=SIZE, channels=("roughness",))
        image_name = self.stack.paint_image("Paint", "roughness").name
        kept = bpy.data.node_groups[self.stack.group_name("roughness")]
        dropped = self.stack.group_name("metallic")
        self.stack = LayerStack.create(material_of(self.obj), ("base_color", "roughness"))
        self.assertNotIn(image_name, bpy.data.images)
        self.assertNotIn(dropped, bpy.data.node_groups)
        self.assertEqual(bpy.data.node_groups[self.stack.group_name("roughness")], kept)
        _ = self.stack.add_paint("Paint", size=8, channels=("roughness",))  # a fresh image, of its own size
        size = np.zeros(2, dtype=np.int32)
        self.stack.paint_image("Paint", "roughness").size.foreach_get(size)
        self.assertEqual(size.tolist(), [8, 8])

    def test_colour_and_data_reads_of_one_file(self) -> None:
        path = str(Path(self.folder.name) / "albedo.png")
        stored = np.zeros((SIZE, SIZE, 3), dtype=np.float32)
        stored[...] = (0.8, 0.4, 0.2)
        _ = write_png(path, stored, bit_depth=8)
        _ = self.stack.add_image("Albedo", path, {"base_color": "RGB"})
        _ = self.stack.add_image("Rough", path, {"roughness": "G"})
        colour = [i for i in bpy.data.images if i.filepath and not i.colorspace_settings.is_data]  # pyright: ignore[reportOptionalMemberAccess]
        data = [i for i in bpy.data.images if i.filepath and i.colorspace_settings.is_data]  # pyright: ignore[reportOptionalMemberAccess]
        self.assertEqual((len(colour), len(data)), (1, 1))
        baked = self.bake("base_color", "roughness")
        np.testing.assert_allclose(baked["base_color"][32, 32, :3], (0.8, 0.4, 0.2), atol=2 / 255)  # sRGB through
        self.assertAlmostEqual(float(baked["roughness"][32, 32, 0]), 0.4, delta=0.01)  # the stored value
        self.stack.compile()
        self.assertEqual(len([i for i in bpy.data.images if i.filepath]), 2)  # reused, not loaded again
        # An sRGB image by name cannot be read as data, and is left as it is.
        painted = bpy.data.images.new("Painted", 4, 4)
        with self.assertRaises(ValueError):
            _ = self.stack.add_fill("Masked", {"metallic": 1.0}, mask=Mask("IMAGE", "Painted"))
        self.assertFalse(painted.colorspace_settings.is_data)  # pyright: ignore[reportOptionalMemberAccess]

    def test_alpha_is_a_channel_of_its_own(self) -> None:
        # A texture's alpha is packed data, not coverage: its colour is read as stored, whether or
        # not the alpha is used, and the alpha reads as stored too.
        path = str(Path(self.folder.name) / "packed.png")
        stored = np.zeros((SIZE, SIZE, 4), dtype=np.float32)
        stored[...] = (0.8, 0.4, 0.2, 0.05)
        _ = write_png(path, stored, bit_depth=8)
        theirs = bpy.data.images.load(path)  # the user's own, straight alpha: not used, not changed
        _ = self.stack.add_image("Albedo", path, {"base_color": "RGB"})
        _ = self.stack.add_image("Rough", path, {"roughness": "G"})
        _ = self.stack.add_fill("Metal", {"metallic": 1.0}, mask=Mask("IMAGE", path, channel="A"))
        baked = self.bake("base_color", "roughness", "metallic")
        np.testing.assert_allclose(baked["base_color"][32, 32, :3], (0.8, 0.4, 0.2), atol=2 / 255)
        self.assertAlmostEqual(float(baked["roughness"][32, 32, 0]), 0.4, delta=0.01)
        self.assertAlmostEqual(float(baked["metallic"][32, 32, 0]), 0.05, delta=0.01)
        self.assertEqual(theirs.alpha_mode, 'STRAIGHT')
        self.assertEqual({i.alpha_mode for i in bpy.data.images if i.filepath and i != theirs}, {'CHANNEL_PACKED'})

        # An image named, not a file: one whose alpha Blender would multiply into its colour is
        # refused (and left as it is); with its alpha channel packed, or without alpha, it is read.
        for mode in ('STRAIGHT', 'PREMUL'):
            with self.subTest(mode):
                named = bpy.data.images.new(f"Named{mode}", 4, 4, alpha=True)
                named.alpha_mode = mode
                with self.assertRaisesRegex(ValueError, "Channel Packed"):
                    _ = self.stack.add_image("Named", named.name, {"base_color": "RGB"})
                float_mask = bpy.data.images.new(f"Float{mode}", 4, 4, alpha=True, float_buffer=True)
                float_mask.alpha_mode = mode
                with self.assertRaisesRegex(ValueError, "Channel Packed"):  # a float colour image read as data
                    _ = self.stack.add_fill("Masked", {"metallic": 1.0}, mask=Mask("IMAGE", float_mask.name))
                self.assertEqual(named.alpha_mode, mode)
                named.alpha_mode = 'CHANNEL_PACKED'
                _ = self.stack.add_image(f"Named{mode}", named.name, {"base_color": "RGB"})
        _ = self.stack.add_image("Opaque", bpy.data.images.new("Opaque", 4, 4, alpha=False).name, {"base_color": "RGB"})
        data = bpy.data.images.new("DataMask", 4, 4, alpha=True)  # Non-Color: never multiplied
        data.colorspace_settings.name = 'Non-Color'  # pyright: ignore[reportOptionalMemberAccess, reportAttributeAccessIssue]
        _ = self.stack.add_fill("DataMasked", {"metallic": 1.0}, mask=Mask("IMAGE", "DataMask", channel="A"))

    def test_long_material_names(self) -> None:
        material = material_of(self.obj)
        material.name = "M" * 250
        self.stack = LayerStack.create(material, ("base_color", "shadow_threshold", "specular_mask"))
        _ = self.stack.add_fill("Fill", {"shadow_threshold": 0.25, "specular_mask": 0.75})
        _ = self.stack.add_paint("A" * 59, size=8, channels=("base_color",))
        names = {c: self.stack.group_name(c) for c in self.stack.channels}
        for channel, name in names.items():  # cut to fit, keeping the channel readable
            self.assertLessEqual(len(name.encode()), 255)
            self.assertTrue(name.endswith(f"_{channel}"), name)
        groups = len(bpy.data.node_groups)
        self.stack.compile()
        self.stack.compile()
        self.assertEqual(len(bpy.data.node_groups), groups)
        self.assertEqual({c: self.stack.group_name(c) for c in self.stack.channels}, names)
        baked = self.bake("shadow_threshold", "specular_mask")
        self.assertAlmostEqual(float(baked["shadow_threshold"][32, 32, 0]), 0.25, delta=0.001)
        self.assertAlmostEqual(float(baked["specular_mask"][32, 32, 0]), 0.75, delta=0.001)


class BakeTest(LayerTestCase):
    def test_aov_channels_and_plain_materials(self) -> None:
        stack = LayerStack.create(material_of(self.obj), ("base_color", "ao", "shadow_threshold"))
        _ = stack.add_fill("Cavity", {"ao": 0.25})
        tree = material_of(self.obj).node_tree
        assert tree is not None
        self.assertEqual(sorted(n.aov_name for n in tree.nodes if isinstance(n, bpy.types.ShaderNodeOutputAOV)),
                         ["ao", "shadow_threshold"])
        baked = self.bake()
        self.assertEqual(sorted(baked), ["ao", "base_color", "shadow_threshold"])
        self.assertAlmostEqual(float(baked["ao"][32, 32, 0]), 0.25, delta=0.001)
        self.assertAlmostEqual(float(baked["shadow_threshold"][32, 32, 0]), 0.5, delta=0.001)
        principled = tree.nodes["Principled BSDF"]
        self.assertEqual(getattr(principled.inputs["Emission Strength"], "default_value"), 0.0)  # noqa: B009
        stack = LayerStack.create(material_of(self.obj), ("base_color", "emission"))
        tree = material_of(self.obj).node_tree
        assert tree is not None
        principled = tree.nodes["Principled BSDF"]
        self.assertEqual(getattr(principled.inputs["Emission Strength"], "default_value"), 1.0)  # noqa: B009
        _ = stack.add_fill("Glow", {"emission": (1.0, 0.2, 0.0)})
        np.testing.assert_allclose(self.bake("emission")["emission"][32, 32, :3], (1.0, srgb(0.2), 0.0), atol=2 / 255)

        # A material without a stack bakes its Principled BSDF inputs.
        other = plane("Other")
        principled = material_of(other).node_tree.nodes["Principled BSDF"]  # pyright: ignore[reportOptionalMemberAccess]
        setattr(principled.inputs["Roughness"], "default_value", 0.7)  # noqa: B010
        other_tree = material_of(other).node_tree
        assert other_tree is not None
        rgb = other_tree.nodes.new("ShaderNodeRGB")
        setattr(rgb.outputs[0], "default_value", (0.2, 0.4, 0.6, 1.0))  # noqa: B010
        _ = other_tree.links.new(rgb.outputs[0], principled.inputs["Base Color"])
        files = agent.texture.bake_channels(other, channels=("roughness", "ao", "base_color"), size=SIZE,
                                            out_dir=self.folder.name)
        self.assertAlmostEqual(float(read(files["roughness"])[32, 32, 0]), 0.7, delta=0.001)
        np.testing.assert_allclose(read(files["base_color"])[32, 32, :3], [srgb(v) for v in (0.2, 0.4, 0.6)],
                                   atol=2 / 255)
        self.assertAlmostEqual(float(read(files["ao"])[32, 32, 0]), 1.0, delta=0.001)  # the default
        with self.assertRaises(ValueError):  # nothing to choose channels from
            _ = agent.texture.bake_channels(other, size=SIZE, out_dir=self.folder.name)

    def test_leaves_everything_as_it_was(self) -> None:
        _ = self.stack.add_fill("Rough", {"roughness": 0.3})
        scene = bpy.context.scene
        assert scene is not None
        scene.render.engine = 'BLENDER_EEVEE'
        other = plane("Other")
        other.select_set(True)
        view_layer = bpy.context.view_layer
        assert view_layer is not None
        view_layer.objects.active = other
        tree = material_of(self.obj).node_tree
        assert tree is not None
        nodes = sorted(n.name for n in tree.nodes)
        links = sorted((link.from_socket.identifier, link.from_node.name, link.to_socket.identifier,  # pyright: ignore[reportOptionalMemberAccess]
                        link.to_node.name) for link in tree.links)  # pyright: ignore[reportOptionalMemberAccess]
        images = len(bpy.data.images)
        files = agent.texture.bake_channels(self.obj, size=SIZE, out_dir=self.folder.name)
        self.assertEqual(sorted(files), ["base_color", "metallic", "normal", "roughness"])
        for path in files.values():
            self.assertTrue(Path(path).is_file())
        self.assertEqual(Path(files["roughness"]).name, "Plane_roughness.png")
        # Bit depth and colour type from the PNG header: 8-bit RGB colour, 16-bit RGB normal,
        # 16-bit grey data.
        formats = {channel: tuple(Path(path).read_bytes()[24:26]) for channel, path in files.items()}
        self.assertEqual(formats, {"base_color": (8, 2), "normal": (16, 2), "roughness": (16, 0), "metallic": (16, 0)})
        self.assertEqual(sorted(n.name for n in tree.nodes), nodes)
        self.assertEqual(sorted((link.from_socket.identifier, link.from_node.name, link.to_socket.identifier,  # pyright: ignore[reportOptionalMemberAccess]
                                 link.to_node.name) for link in tree.links), links)  # pyright: ignore[reportOptionalMemberAccess]
        self.assertTrue(getattr(material_of(self.obj), "cycles").use_bump_map_correction)  # noqa: B009
        self.assertEqual(len(bpy.data.images), images)
        self.assertEqual(scene.render.engine, 'BLENDER_EEVEE')
        self.assertEqual(view_layer.objects.active, other)
        self.assertTrue(other.select_get())
        self.assertFalse(self.obj.select_get())

    def test_a_failed_bake_rolls_back(self) -> None:
        _ = self.stack.add_fill("Rough", {"roughness": 0.3})
        mesh = self.obj.data
        assert isinstance(mesh, bpy.types.Mesh)
        uvs = np.zeros(len(mesh.loops) * 2)
        mesh.uv_layers["UVMap"].uv.foreach_get("vector", uvs)
        uvs[0::2] += 1.0  # in tile 1002, so every bake shifts the UVs
        mesh.uv_layers["UVMap"].uv.foreach_set("vector", uvs)
        loops = len(mesh.loops)
        calls = 0
        real = agent.texture.bake._run_bake  # pyright: ignore[reportPrivateUsage]

        def second_fails(*args: object) -> None:
            nonlocal calls
            calls += 1
            if calls == 2:
                raise RuntimeError("injected")
            real(*args)  # pyright: ignore[reportArgumentType]

        with mock.patch.object(agent.texture.bake, "_run_bake", second_fails), \
                self.assertRaises(agent.checkpoint.RolledBack):
            _ = agent.texture.bake_channels(self.obj, size=SIZE, out_dir=self.folder.name, udim=True)
        material = bpy.data.materials["PlaneMat"]
        tree = material.node_tree
        assert tree is not None
        self.assertFalse([n for n in tree.nodes if n.bl_idname in ("ShaderNodeEmission", "ShaderNodeTexImage")])
        self.assertFalse([i for i in bpy.data.images if i.name.startswith("AGT_bake")])
        self.assertEqual(list(Path(self.folder.name).iterdir()), [])  # the first channel's file too
        self.assertTrue(getattr(material, "cycles").use_bump_map_correction)  # noqa: B009
        after = np.zeros(loops * 2)
        bpy.data.meshes["Plane"].uv_layers["UVMap"].uv.foreach_get("vector", after)
        np.testing.assert_array_equal(after, uvs)
        self.assertTrue(bpy.data.objects["Plane"].select_get())  # selected as the test left it

    def test_udim_tiles(self) -> None:
        mesh = self.obj.data
        assert isinstance(mesh, bpy.types.Mesh)
        mesh.uv_layers["UVMap"].uv.foreach_set("vector", [0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0])
        # A second quad to the right, in tile 1002.
        mesh = mesh.copy()
        assert isinstance(mesh, bpy.types.Mesh)
        self.obj.data = mesh
        verts = [(1.0, -1.0, 0.0), (3.0, -1.0, 0.0), (3.0, 1.0, 0.0), (1.0, 1.0, 0.0)]
        import bmesh
        bm = bmesh.new()
        bm.from_mesh(mesh)
        face = bm.faces.new([bm.verts.new(v) for v in verts])
        uv_layer = bm.loops.layers.uv["UVMap"]
        for loop, uv in zip(face.loops, ((1.0, 0.0), (2.0, 0.0), (2.0, 1.0), (1.0, 1.0)), strict=True):
            loop[uv_layer].uv = uv
        bm.to_mesh(mesh)
        bm.free()
        # Roughness along x over the whole object (x from -1 to 3): 0..1.
        _ = self.stack.add_gradient("Ramp", "X", [(0.0, (0, 0, 0)), (1.0, (1, 1, 1))],
                                    channels=("roughness", "metallic"))
        files = agent.texture.bake_channels(self.obj, channels=("roughness", "metallic"), size=SIZE,
                                            out_dir=self.folder.name, udim=True)
        self.assertTrue(files["roughness"].endswith("Plane_roughness.<UDIM>.png"))
        for pattern in files.values():
            left = read(pattern.replace("<UDIM>", "1001"))[..., 0]
            right = read(pattern.replace("<UDIM>", "1002"))[..., 0]
            for col in (4, 60):
                self.assertAlmostEqual(float(left[32, col]), u_of(col) * 0.5, delta=0.01)
                self.assertAlmostEqual(float(right[32, col]), 0.5 + u_of(col) * 0.5, delta=0.01)
        uvs = np.zeros(len(mesh.loops) * 2)
        mesh.uv_layers["UVMap"].uv.foreach_get("vector", uvs)
        self.assertEqual(float(uvs.max()), 2.0)  # restored after shifting the tiles

    def test_bad_input(self) -> None:
        bake = agent.texture.bake_channels
        out = self.folder.name
        with self.assertRaises(TypeError):
            _ = bake(bpy.data.objects.new("Empty", None), out_dir=out)
        for kwargs in ({"size": 0}, {"size": 8193}, {"size": 64.0}, {"margin": -1}, {"device": "TPU"}, {"uv_map": "Nope"},
                       {"channels": ()}, {"channels": ("roughness", "roughness")}):
            with self.assertRaises(ValueError, msg=str(kwargs)):
                _ = bake(self.obj, out_dir=out, **kwargs)  # pyright: ignore[reportArgumentType]
        with self.assertRaises(TypeError):
            _ = bake(self.obj, channels="roughness", out_dir=out)
        bare = plane("Bare")
        assert isinstance(bare.data, bpy.types.Mesh)
        bare.data.materials.clear()
        with self.assertRaises(ValueError):
            _ = bake(bare, out_dir=out)
        self.obj.hide_set(True)
        with self.assertRaises(ValueError):
            _ = bake(self.obj, out_dir=out)


if __name__ == "__main__":
    unittest.main()
