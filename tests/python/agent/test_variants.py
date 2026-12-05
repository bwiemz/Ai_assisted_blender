# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# pyright: reportUninitializedInstanceVariable=false

"""``agent.variants``: outfits on a shared skeleton, recoloured materials, body morphs, variants."""

import colorsys
import json
import unittest
from collections.abc import Sequence
from typing import Any, cast, override

import bmesh
import bpy
import numpy as np
from agent import style, variants
from agent.image import read as read_pixels
from mathutils import Matrix
from mocap_rigs import Body, build, ue
from test_rig_builder import humanoid


def lab(srgb: Any) -> np.ndarray:
    return style._lab(srgb)  # pyright: ignore[reportPrivateUsage] (the package's own conversion)


def encoded(linear: Any) -> np.ndarray:
    """sRGB-encoded values of scene-linear ones (a Base Color value is linear)."""
    c = np.clip(np.asarray(linear, dtype=np.float64), 0.0, 1.0)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * c ** (1.0 / 2.4) - 0.055)


def socket(node: bpy.types.Node, name: str, *, output: bool = False) -> bpy.types.NodeSocket:
    """A node's input (or output) socket ``name``."""
    sockets = node.outputs if output else node.inputs
    assert sockets is not None
    found = sockets.get(name)
    assert found is not None
    return found


def vertex_count(obj: bpy.types.Object) -> int:
    mesh = obj.data
    assert isinstance(mesh, bpy.types.Mesh)
    return len(mesh.vertices)


def key_co(block: bpy.types.ShapeKey) -> np.ndarray:
    """A shape key's vertex places, (vertices, 3)."""
    co = np.empty(len(block.data) * 3, dtype=np.float64)
    block.data.foreach_get("co", co)
    return co.reshape(-1, 3)


def part(name: str, rig: bpy.types.Object, bones: list[str], *, z: float = 1.0, size: float = 0.2) -> bpy.types.Object:
    """A box at height ``z`` skinned to ``bones`` (each vertex in all of them, weights falling)."""
    mesh = bpy.data.meshes.new(name)
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=size, matrix=Matrix.Translation((0.0, 0.0, z)))
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    for k, bone in enumerate(bones):
        obj.vertex_groups.new(name=bone).add(list(range(len(mesh.vertices))), 1.0 / (k + 1), 'REPLACE')
    modifier = obj.modifiers.new("Armature", 'ARMATURE')
    assert isinstance(modifier, bpy.types.ArmatureModifier)
    modifier.object = rig
    return obj


def material(name: str, colour: Any) -> bpy.types.Material:
    """A Principled material whose base colour is ``colour``: an image, or an RGB value."""
    made = bpy.data.materials.new(name)
    made.use_nodes = True
    tree = made.node_tree
    assert tree is not None
    principled = next(n for n in tree.nodes if isinstance(n, bpy.types.ShaderNodeBsdfPrincipled))
    if isinstance(colour, bpy.types.Image):
        texture = tree.nodes.new("ShaderNodeTexImage")
        assert isinstance(texture, bpy.types.ShaderNodeTexImage)
        texture.image = colour
        _ = tree.links.new(socket(texture, "Color", output=True), socket(principled, "Base Color"))
    else:
        cast(Any, socket(principled, "Base Color")).default_value = (*colour, 1.0)
    return made


def image(name: str, pixels: np.ndarray) -> bpy.types.Image:
    """A byte (sRGB) image of ``pixels``, (rows, columns, 4), bottom row first."""
    rows, columns = pixels.shape[:2]
    made = bpy.data.images.new(name, columns, rows, alpha=True)
    made.pixels.foreach_set(cast(Sequence[float], cast(object, pixels.astype(np.float32).ravel())))
    return made


def read(picture: bpy.types.Image) -> np.ndarray:
    return read_pixels(picture, origin="BOTTOM")


def base_of(made: bpy.types.Material) -> Any:
    """A material's base colour: its image, or its RGB value."""
    tree = made.node_tree
    assert tree is not None
    principled = next(n for n in tree.nodes if isinstance(n, bpy.types.ShaderNodeBsdfPrincipled))
    base = socket(principled, "Base Color")
    if base.is_linked:
        node = next(link.from_node for link in tree.links if link.to_socket == base)
        assert isinstance(node, bpy.types.ShaderNodeTexImage) and node.image is not None
        return node.image
    return tuple(float(c) for c in cast(Any, base).default_value[:3])


def id_colour(index: int) -> tuple[float, float, float]:
    """``bake_groups``' ID map colour of ``index``."""
    return colorsys.hsv_to_rgb((index * 0.618034) % 1.0, 0.7, 0.95)


class OutfitTest(unittest.TestCase):
    rig: bpy.types.Object

    @override
    def setUp(self) -> None:
        _ = bpy.ops.wm.read_factory_settings(use_empty=True)
        self.rig = build("Rig", ue, Body())

    def bones(self, count: int) -> list[str]:
        armature = self.rig.data
        assert isinstance(armature, bpy.types.Armature)
        return [b.name for b in armature.bones][:count]

    def outfits(self) -> dict[str, Any]:
        b = self.bones(12)
        parts = {
            "body": [part("Body", self.rig, b[:2], z=1.0, size=0.5)],
            "hair": [part(f"Hair{k}", self.rig, [b[-1]], z=1.7) for k in range(3)],
            "top": [part("Shirt", self.rig, b[2:12], z=1.3), part("Coat", self.rig, b[2:12], z=1.3)],
            "bottom": [part(f"Pants{k}", self.rig, b[:2], z=0.7) for k in range(2)],
        }
        return variants.outfit_set(self.rig, parts)

    def test_outfit_set(self) -> None:
        made = self.outfits()
        self.assertEqual(made["armature"], "Rig")
        self.assertEqual(made["slots"]["hair"], ["Hair0", "Hair1", "Hair2"])
        self.assertEqual(made["combinations"], 12)
        json.dumps(made)  # plain data, for MCP

    def test_bad_part(self) -> None:
        b = self.bones(2)
        hat = part("Hat", self.rig, [*b, "tail_01"], z=1.8)
        with self.assertRaisesRegex(ValueError, "Hat.*tail_01"):
            _ = variants.outfit_set(self.rig, {"hair": [hat]})
        loose = part("Loose", self.rig, b)
        loose.modifiers.clear()
        with self.assertRaisesRegex(ValueError, "Loose"):
            _ = variants.outfit_set(self.rig, {"top": [loose]})
        with self.assertRaisesRegex(ValueError, "cape"):
            _ = variants.outfit_set(self.rig, {"cape": [part("Cape", self.rig, b)]})
        with self.assertRaisesRegex(TypeError, r"parts\['top'\]"):
            _ = variants.outfit_set(self.rig, cast(Any, {"top": ["Shirt"]}))
        with self.assertRaisesRegex(ValueError, "parts"):
            _ = variants.outfit_set(self.rig, {})

    def test_generate_deterministic(self) -> None:
        outfits = self.outfits()

        def chosen(collections: list[bpy.types.Collection]) -> list[tuple[tuple[str, str], ...]]:
            return [tuple(sorted(json.loads(c["agent_variant"])["parts"].items())) for c in collections]

        first = variants.generate(10, outfits, seed=4)
        again = variants.generate(10, outfits, seed=4)
        self.assertEqual(chosen(first), chosen(again))
        self.assertEqual(len(set(chosen(first))), 10)  # no repeats while there are enough
        self.assertNotEqual(chosen(first), chosen(variants.generate(10, outfits, seed=5)))
        more = chosen(variants.generate(14, outfits, seed=4))
        self.assertEqual(len(set(more[:12])), 12)  # all 12, then repeats
        for collection in first:
            meshes = [o for o in collection.objects if o.type == 'MESH']
            self.assertEqual(len(meshes), 4)  # one part a slot
            for obj in meshes:
                modifier = next(m for m in obj.modifiers if isinstance(m, bpy.types.ArmatureModifier))
                self.assertEqual(modifier.object, self.rig)
        before = (len(bpy.data.objects), len(bpy.data.collections))
        for count in (0, -1, 1.5, True, "3"):
            with self.subTest(n=count), self.assertRaisesRegex((TypeError, ValueError), r"^n\b"):
                _ = variants.generate(count, outfits)  # pyright: ignore[reportArgumentType]
        with self.assertRaisesRegex(ValueError, "outfits"):
            _ = variants.generate(2, {"armature": "Rig"})
        self.assertEqual((len(bpy.data.objects), len(bpy.data.collections)), before)

    def test_joined_variant(self) -> None:
        outfits = self.outfits()
        sizes = {o.name: vertex_count(o) for o in bpy.data.objects if o.type == 'MESH'}
        (collection,) = variants.generate(1, outfits, seed=2, join=True)
        meshes = [o for o in collection.objects if o.type == 'MESH']
        self.assertEqual(len(meshes), 1)
        (joined,) = meshes
        record = json.loads(collection["agent_variant"])
        mesh = joined.data
        assert isinstance(mesh, bpy.types.Mesh)
        self.assertEqual(len(mesh.vertices), sum(sizes[name] for name in record["parts"].values()))
        modifier = next(m for m in joined.modifiers if isinstance(m, bpy.types.ArmatureModifier))
        self.assertEqual(modifier.object, self.rig)
        armature = self.rig.data
        assert isinstance(armature, bpy.types.Armature)
        self.assertLessEqual({g.name for g in joined.vertex_groups}, {b.name for b in armature.bones})
        for vertex in mesh.vertices:
            weights = [g.weight for g in vertex.groups if g.weight > 0.0]
            self.assertLessEqual(len(weights), 8)
            self.assertAlmostEqual(sum(weights), 1.0, places=4)
        self.assertTrue(any(len(v.groups) == 8 for v in mesh.vertices))  # the top's 10 bones: the 8 heaviest kept
        # The parts are as they were.
        self.assertEqual({o.name: vertex_count(o) for o in bpy.data.objects
                          if o.type == 'MESH' and o != joined}, sizes)


class PaletteTest(unittest.TestCase):
    shirt: bpy.types.Object
    pixels: np.ndarray

    @override
    def setUp(self) -> None:
        _ = bpy.ops.wm.read_factory_settings(use_empty=True)
        rng = np.random.default_rng(0)
        self.pixels = np.ones((16, 16, 4))
        self.pixels[..., :3] = 0.25 + 0.5 * rng.random((16, 16, 3))
        mesh = bpy.data.meshes.new("Shirt")
        mesh.from_pydata([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)], [], [(0, 1, 2, 3)])
        self.shirt = bpy.data.objects.new("Shirt", mesh)
        bpy.context.scene.collection.objects.link(self.shirt)
        mesh.materials.append(material("Cloth", image("ClothColour", self.pixels)))
        mesh.materials.append(material("Trim", (0.6, 0.55, 0.3)))

    def test_palette_keeps_value(self) -> None:
        made = variants.palette_variants(self.shirt, [{"Cloth": (0.9, 0.1, 0.1), "Trim": (0.1, 0.3, 0.9)}])
        self.assertEqual([m.name for m in made], ["Cloth_V1", "Trim_V1"])
        cloth, trim = made
        recoloured = read(base_of(cloth))
        before, after = lab(self.pixels[..., :3]), lab(recoloured[..., :3])
        self.assertLess(np.abs(after[..., 0] - before[..., 0]).max(), 2.0)
        self.assertGreater(after[..., 1].mean(), before[..., 1].mean() + 20.0)  # redder
        self.assertEqual(base_of(bpy.data.materials["Cloth"]).name, "ClothColour")  # the original stays
        value_before, value_after = lab(encoded((0.6, 0.55, 0.3))), lab(encoded(base_of(trim)))
        self.assertLess(abs(value_after[0] - value_before[0]), 2.0)
        self.assertLess(value_after[2], -20.0)  # blue
        self.assertEqual(json.loads(cloth["agent_variant"])["of"], "Cloth")
        # Generated: harmonious rotations, the same from the same seed; inside a guide's palette.
        three = variants.palette_variants(self.shirt, 3, seed=1)
        self.assertEqual(len(three), 6)
        self.assertEqual([base_of(m) for m in three if m.name.startswith("Trim")],
                         [base_of(m) for m in variants.palette_variants(self.shirt, 3, seed=1)
                          if m.name.startswith("Trim")])
        guide = style.Guide("Muted", palette=((0.2, 0.4, 0.3), (0.5, 0.2, 0.5), (0.7, 0.6, 0.2)))
        for made_one in variants.palette_variants(self.shirt, 2, guide=guide, seed=3):
            if made_one.name.startswith("Trim"):
                ab = lab(encoded(base_of(made_one)))[1:]
                self.assertLess(min(float(np.linalg.norm(ab - lab(np.array(c))[1:])) for c in guide.palette), 1.0)

    def test_palette_id_regions(self) -> None:
        ids = {"": 0, "Skin": 1, "Cloth": 2}
        id_pixels = np.ones((16, 16, 4))
        id_pixels[:, :8, :3] = id_colour(1)
        id_pixels[:, 8:, :3] = id_colour(2)
        id_map = image("bake_id", id_pixels)
        id_map["agent_mesh_map"] = {"map": "ID", "ids": ids}
        cloth = bpy.data.materials["Cloth"]
        (made,) = [m for m in variants.palette_variants(self.shirt, [{"Cloth": (0.1, 0.2, 0.9)}], regions="ID",
                                                        id_map=id_map) if m.name.startswith("Cloth")]
        self.assertIsNot(made, cloth)
        recoloured = read(base_of(made))
        np.testing.assert_allclose(recoloured[:, :8], self.pixels[:, :8], atol=1.0 / 255.0)  # skin as it was
        before, after = lab(self.pixels[:, 8:, :3]), lab(recoloured[:, 8:, :3])
        self.assertLess(np.abs(after[..., 0] - before[..., 0]).max(), 2.0)
        self.assertLess(after[..., 2].mean(), before[..., 2].mean() - 20.0)  # bluer
        with self.assertRaisesRegex(ValueError, "Hat"):
            _ = variants.palette_variants(self.shirt, [{"Hat": (0.1, 0.2, 0.9)}], regions="ID", id_map=id_map)
        with self.assertRaisesRegex(ValueError, "id_map"):
            _ = variants.palette_variants(self.shirt, [{"Cloth": (0.1, 0.2, 0.9)}], regions="ID")

    def test_palette_bad_input(self) -> None:
        count = len(bpy.data.materials), len(bpy.data.images)
        cases: list[tuple[dict[str, Any], type[Exception], str]] = [
            ({"palettes": [{"Sleeve": (1.0, 0.0, 0.0)}]}, ValueError, "Sleeve"),
            ({"palettes": [{"Cloth": (2.0, 0.0, 0.0)}]}, ValueError, "Cloth"),
            ({"palettes": [{"Cloth": "red"}]}, ValueError, "Cloth"),
            ({"palettes": 0}, ValueError, "palettes"),
            ({"palettes": "red"}, TypeError, "palettes"),
            ({"palettes": [{"Cloth": (1.0, 0.0, 0.0)}], "regions": "UV"}, ValueError, "regions"),
            ({"palettes": 2, "seed": -1}, ValueError, "seed"),
        ]
        for arguments, error, word in cases:
            with self.subTest(word=word), self.assertRaisesRegex(error, word):
                _ = variants.palette_variants(self.shirt, **arguments)
        self.assertEqual((len(bpy.data.materials), len(bpy.data.images)), count)


class BodyMorphTest(unittest.TestCase):
    @override
    def setUp(self) -> None:
        _ = bpy.ops.wm.read_factory_settings(use_empty=True)

    def test_body_morphs_symmetric(self) -> None:
        half = humanoid("Half")
        mesh = half.data
        assert isinstance(mesh, bpy.types.Mesh)
        count = len(mesh.vertices)
        bm = bmesh.new()
        bm.from_mesh(mesh)
        copied = bmesh.ops.duplicate(bm, geom=list(bm.verts) + list(bm.edges) + list(bm.faces))
        bmesh.ops.scale(bm, vec=(-1.0, 1.0, 1.0), verts=[g for g in copied["geom"] if isinstance(g, bmesh.types.BMVert)])
        bmesh.ops.reverse_faces(bm, faces=[g for g in copied["geom"] if isinstance(g, bmesh.types.BMFace)])
        bm.to_mesh(mesh)  # the body and its mirror image: exactly symmetric, vertex i + count mirrors i
        bm.free()
        body = half
        names = variants.body_morphs(body)
        self.assertEqual(names, ["height", "weight", "muscle", "shoulders", "hips"])
        keys = mesh.shape_keys
        assert keys is not None
        basis = key_co(keys.key_blocks[0])
        mirror = np.array((-1.0, 1.0, 1.0))
        for name in names:
            moved = key_co(keys.key_blocks[name]) - basis
            with self.subTest(shape=name):
                self.assertGreater(np.abs(moved).max(), 0.01)
                np.testing.assert_allclose(moved[count:], moved[:count] * mirror, atol=1e-4)
                self.assertEqual((keys.key_blocks[name].slider_min, keys.key_blocks[name].slider_max), (-1.0, 1.0))
        tall = key_co(keys.key_blocks["height"])
        top = int(np.argmax(basis[:, 2]))
        self.assertAlmostEqual(float(tall[top, 2] - basis[top, 2]), 0.08 * 1.42, delta=0.03)  # 8 % below the neck
        self.assertLess(float(np.abs(tall[:, 2] - basis[:, 2])[basis[:, 2] < 0.01].max()), 1e-6)  # feet stay down
        # Again: Blender's names; unknown shapes refused, nothing added.
        self.assertEqual(variants.body_morphs(body, shapes=["hips"]), ["hips.001"])
        with self.assertRaisesRegex(ValueError, "belly"):
            _ = variants.body_morphs(body, shapes=["belly"])
        self.assertEqual(len(keys.key_blocks), 7)


if __name__ == "__main__":
    unittest.main()
