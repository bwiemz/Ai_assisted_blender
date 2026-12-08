# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# pyright: reportUninitializedInstanceVariable=false

"""``agent.variants``: outfits on a shared skeleton, recoloured materials, body morphs, variants."""

import colorsys
import json
import math
import os
import shutil
import tempfile
import tracemalloc
import unittest
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal, cast, override
from unittest import mock

import bmesh
import bpy
import numpy as np
from agent import style, variants, vfx
from agent.image import read as read_pixels
from mathutils import Matrix, Quaternion
from mocap_rigs import Body, build, key_rotation, pose_bone, ue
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


def part(name: str, rig: bpy.types.Object, bones: list[str], *, z: float = 1.0, size: float = 0.2,
         sphere: bool = False) -> bpy.types.Object:
    """A box (or a sphere) at height ``z`` skinned to ``bones`` (each vertex in all of them, weights falling)."""
    mesh = bpy.data.meshes.new(name)
    bm = bmesh.new()
    if sphere:
        _ = bmesh.ops.create_uvsphere(bm, u_segments=24, v_segments=12, radius=size / 2.0,
                                      matrix=Matrix.Translation((0.0, 0.0, z)))
    else:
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

    def test_generate_guide_varies(self) -> None:
        outfits = self.outfits()
        for name in ("Shirt", "Coat"):
            mesh = bpy.data.objects[name].data
            assert isinstance(mesh, bpy.types.Mesh)
            mesh.materials.append(material(f"{name}Cloth", (0.6, 0.2, 0.2)))
        guide = style.Guide("Crowd", palette=((0.8, 0.2, 0.2), (0.2, 0.6, 0.3), (0.2, 0.3, 0.8), (0.7, 0.6, 0.2)))
        before = set(bpy.data.materials.keys())
        made = variants.generate(8, outfits, seed=200_000, guide=guide)  # any seed generate takes
        used: set[bpy.types.Material] = set()
        colours: list[tuple[float, ...]] = []
        for collection in made:
            (top,) = [o for o in collection.objects if o.name.startswith(("Shirt", "Coat"))]
            recoloured = top.material_slots[0].material
            assert recoloured is not None and recoloured.name not in before
            used.add(recoloured)
            colours.append(tuple(round(c, 3) for c in base_of(recoloured)))
        self.assertGreater(len(set(colours)), 1)  # the guide's colours vary over the crowd
        # One material a source and colour: variants sharing a colour share it.
        self.assertEqual(set(bpy.data.materials.keys()) - before, {m.name for m in used})
        self.assertEqual(len({(json.loads(m["agent_variant"])["of"], tuple(round(c, 3) for c in base_of(m)))
                              for m in used}), len(used))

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

    def test_palette_reads_only_named_images(self) -> None:
        with mock.patch.object(variants, "_MOST_TEXELS", 100):  # ClothColour (256 texels) is over it
            (trim,) = variants.palette_variants(self.shirt, [{"Trim": (0.1, 0.3, 0.9)}])
            self.assertEqual(trim.name, "Trim_V1")
            with self.assertRaisesRegex(ValueError, "ClothColour"):
                _ = variants.palette_variants(self.shirt, [{"Cloth": (0.1, 0.3, 0.9)}])

    def test_palette_id_regions_memory(self) -> None:
        big = np.ones((512, 512, 4))
        big[..., :3] = 0.5
        mesh = self.shirt.data
        assert isinstance(mesh, bpy.types.Mesh)
        mesh.materials.append(material("Big", image("BigColour", big)))
        id_pixels = np.ones((64, 64, 4))
        id_pixels[..., :3] = id_colour(1)
        id_map = image("bake_id", id_pixels)
        id_map["agent_mesh_map"] = {"map": "ID", "ids": {"": 0, **{f"M{k}": k + 1 for k in range(60)}}}
        tracemalloc.start()
        try:
            _ = variants.palette_variants(self.shirt, [{"M0": (0.1, 0.2, 0.9)}], regions="ID", id_map=id_map)
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        self.assertLess(peak, 200 * 2**20)  # every texel against every ID at once: 384 MB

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


def mirrored(name: str) -> bpy.types.Object:
    """The test humanoid and its mirror image in one mesh: exactly symmetric, vertex i + half mirrors i."""
    body = humanoid(name)
    mesh = body.data
    assert isinstance(mesh, bpy.types.Mesh)
    bm = bmesh.new()
    bm.from_mesh(mesh)
    copied = bmesh.ops.duplicate(bm, geom=list(bm.verts) + list(bm.edges) + list(bm.faces))
    bmesh.ops.scale(bm, vec=(-1.0, 1.0, 1.0), verts=[g for g in copied["geom"] if isinstance(g, bmesh.types.BMVert)])
    bmesh.ops.reverse_faces(bm, faces=[g for g in copied["geom"] if isinstance(g, bmesh.types.BMFace)])
    bm.to_mesh(mesh)
    bm.free()
    return body


class BodyMorphTest(unittest.TestCase):
    @override
    def setUp(self) -> None:
        _ = bpy.ops.wm.read_factory_settings(use_empty=True)

    def test_body_morphs_symmetric(self) -> None:
        body = mirrored("Half")
        mesh = body.data
        assert isinstance(mesh, bpy.types.Mesh)
        count = len(mesh.vertices) // 2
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

    def test_body_morphs_from_the_rest_shape(self) -> None:
        body = mirrored("Body")
        lift = body.modifiers.new("Lift", 'DISPLACE')
        assert isinstance(lift, bpy.types.DisplaceModifier)
        lift.direction, lift.strength = 'Z', 2.0  # (mid level 0.5): the evaluated body 1 m up
        (name,) = variants.body_morphs(body, shapes=["height"])
        mesh = body.data
        assert isinstance(mesh, bpy.types.Mesh) and mesh.shape_keys is not None
        basis, tall = key_co(mesh.shape_keys.key_blocks[0]), key_co(mesh.shape_keys.key_blocks[name])
        top = int(np.argmax(basis[:, 2]))
        self.assertAlmostEqual(float(tall[top, 2] - basis[top, 2]), 0.08 * 1.42, delta=0.03)  # as without it
        # In Edit mode the mesh's vertices are stale: refused.
        bpy.context.view_layer.objects.active = body

        def mode(name: Literal['EDIT', 'OBJECT']) -> None:
            with bpy.context.temp_override(active_object=body, object=body, selected_objects=[body],
                                           selected_editable_objects=[body]):
                _ = bpy.ops.object.mode_set(mode=name)

        mode('EDIT')
        try:
            with self.assertRaisesRegex(ValueError, "Edit"):
                _ = variants.body_morphs(body, shapes=["hips"])
        finally:
            mode('OBJECT')


class CrowdTest(unittest.TestCase):
    rig: bpy.types.Object
    folder: Path

    @override
    def setUp(self) -> None:
        _ = bpy.ops.wm.read_factory_settings(use_empty=True)
        self.rig = build("Rig", ue, Body())
        self.folder = Path(tempfile.mkdtemp(prefix="agent_crowd_"))

    @override
    def tearDown(self) -> None:
        shutil.rmtree(self.folder, ignore_errors=True)

    def clip(self, name: str, bone: str, frames: int, turn: Quaternion) -> bpy.types.Action:
        """An action turning ``bone`` from rest at frame 1 to ``turn`` at ``frames``; unassigned, the bone at rest."""
        key_rotation(self.rig, bone, 1, Quaternion())
        key_rotation(self.rig, bone, frames, turn)
        animation = self.rig.animation_data
        assert animation is not None and animation.action is not None
        action = animation.action
        action.name = name
        animation.action = None
        pose_bone(self.rig, bone).rotation_quaternion = Quaternion()
        return action

    def evaluated(self, obj: bpy.types.Object) -> np.ndarray:
        """``obj``'s evaluated vertex places (object space)."""
        evaluated = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
        mesh = evaluated.to_mesh()
        assert mesh is not None
        co = np.empty(len(mesh.vertices) * 3, dtype=np.float64)
        mesh.vertices.foreach_get("co", co)
        evaluated.to_mesh_clear()
        return co.reshape(-1, 3)

    def rest(self) -> None:
        """Every bone at rest (playing an action writes its values back into the pose bones)."""
        pose = self.rig.pose
        assert pose is not None
        for bone in pose.bones:
            bone.location, bone.rotation_quaternion, bone.scale = (0.0, 0.0, 0.0), Quaternion(), (1.0, 1.0, 1.0)

    def playing(self, action: bpy.types.Action, time: float, obj: bpy.types.Object) -> np.ndarray:
        """``obj``'s evaluated places with ``action`` alone on the rig at frame ``time``, the other bones at rest."""
        animation = self.rig.animation_data
        assert animation is not None
        self.rest()
        animation.action = action
        animation.action_slot = action.slots[0]
        whole_frame = math.floor(time)
        bpy.context.scene.frame_set(whole_frame, subframe=time - whole_frame)
        try:
            return self.evaluated(obj)
        finally:
            animation.action = None

    def test_vat_round_trip(self) -> None:
        shirt = part("Shirt", self.rig, ["spine_01"], z=1.2, size=0.4)
        sleeve = part("Sleeve", self.rig, ["upperarm_l"], z=1.45, size=0.2)
        bend = self.clip("Bend", "spine_01", 12, Quaternion((1.0, 0.0, 0.0), 0.5))
        wave = self.clip("Wave", "upperarm_l", 20, Quaternion((0.0, 1.0, 0.0), 0.8))
        scene = bpy.context.scene
        scene.frame_set(7)
        made = variants.vat_crowd([shirt, sleeve], [bend, wave], out_dir=str(self.folder))
        # From the scene's 24 fps to 30: 11 frames are 13.75 at 30, so 14 samples; 19 are 23.75, so 24.
        self.assertEqual(dict(made["clips"]["Bend"]), {"start_frame": 0, "start_row": 0, "frames": 14})
        self.assertEqual(dict(made["clips"]["Wave"]), {"start_frame": 14, "start_row": 14, "frames": 24})
        self.assertEqual((made["fps"], made["frame_count"], made["armature"]), (30.0, 38, "Rig"))
        self.assertEqual(sorted(p.name for p in self.folder.iterdir()),
                         sorted(["Rig_crowd.json", *(f"{n}_VAT_{s}" for n in ("Shirt", "Sleeve")
                                                     for s in ("pos.exr", "nrm.exr", "vat.json"))]))
        record = json.loads((self.folder / "Rig_crowd.json").read_text(encoding="utf-8"))
        self.assertEqual(record["clips"]["Wave"]["start_frame"], 14)
        self.assertEqual(record["files"], {"Shirt": "Shirt_VAT_vat.json", "Sleeve": "Sleeve_VAT_vat.json"})
        self.assertEqual(bpy.data.objects["Shirt_VAT"]["agent_vat"], str(self.folder / "Shirt_VAT_vat.json"))
        # The rig, the scene's frame and rate are as they were.
        animation = self.rig.animation_data
        assert animation is not None
        self.assertEqual((len(animation.nla_tracks), animation.action), (0, None))
        self.assertEqual((scene.render.fps, scene.render.fps_base, scene.frame_current), (24, 1.0, 7))
        self.assertEqual(sorted(bpy.data.actions.keys()), ["Bend", "Wave"])
        for bone in ("spine_01", "upperarm_l"):  # the pose as it was, not the last clip's
            self.assertAlmostEqual(pose_bone(self.rig, bone).rotation_quaternion.angle, 0.0, places=6)
        # Three frames of each clip decode to where the mesh is with that action alone (the bone
        # the other clip turns at rest), within 1 mm.
        for obj in (shirt, sleeve):
            decoded = vfx.decode_vat(made["files"][obj.name])
            self.assertEqual(decoded.shape[0], 38)
            for action in (bend, wave):
                clip = made["clips"][action.name]
                for j in (0, clip["frames"] // 2, clip["frames"] - 1):
                    with self.subTest(mesh=obj.name, clip=action.name, frame=j):
                        expected = self.playing(action, 1.0 + j * 24.0 / 30.0, obj)
                        np.testing.assert_allclose(decoded[clip["start_frame"] + j], expected, atol=1e-3)

    def test_vat_bad_input(self) -> None:
        shirt = part("Shirt", self.rig, ["spine_01"], z=1.2, size=0.4)
        sleeve = part("Sleeve", self.rig, ["upperarm_l"], z=1.45, size=0.2)
        loose = part("Loose", self.rig, ["spine_01"])
        loose.modifiers.clear()
        bend = self.clip("Bend", "spine_01", 12, Quaternion((1.0, 0.0, 0.0), 0.5))
        objects, actions = sorted(bpy.data.objects.keys()), sorted(bpy.data.actions.keys())
        folder = str(self.folder)
        with self.assertRaisesRegex(ValueError, "Loose"):
            _ = variants.vat_crowd([loose], [bend], out_dir=folder)
        with self.assertRaisesRegex(ValueError, "^actions"):
            _ = variants.vat_crowd([shirt], [], out_dir=folder)
        with self.assertRaisesRegex(TypeError, r"actions\[0\]"):
            _ = variants.vat_crowd([shirt], cast(Any, ["Bend"]), out_dir=folder)
        with self.assertRaisesRegex(ValueError, "^fps"):
            _ = variants.vat_crowd([shirt], [bend], fps=0, out_dir=folder)
        with self.assertRaisesRegex(TypeError, r"variant_meshes\[0\]"):
            _ = variants.vat_crowd(cast(Any, [self.rig]), [bend], out_dir=folder)
        # Too many frames for one texture: refused before anything is written.
        long = self.clip("Long", "upperarm_l", 20000, Quaternion((0.0, 1.0, 0.0), 0.8))
        actions.append("Long")
        with self.assertRaisesRegex(ValueError, "rows"):
            _ = variants.vat_crowd([shirt, sleeve], [bend, long], out_dir=folder)
        # (A failed call rolls the file back: its objects are new Python objects.)
        shirt, sleeve, bend = bpy.data.objects["Shirt"], bpy.data.objects["Sleeve"], bpy.data.actions["Bend"]
        self.rig = bpy.data.objects["Rig"]
        # A bake failing after another was made: nothing is kept, in the file or the folder.
        real, calls = vfx.export_vat, []

        def failing(*args: Any, **kwargs: Any) -> Any:
            if calls:
                raise RuntimeError("the disk is full")
            calls.append(1)
            return real(*args, **kwargs)

        with mock.patch.object(variants, "export_vat", failing), self.assertRaisesRegex(RuntimeError, "disk"):
            _ = variants.vat_crowd([shirt, sleeve], [bend], out_dir=folder)
        self.assertEqual(calls, [1])
        self.assertEqual(list(self.folder.iterdir()), [])
        self.assertEqual((sorted(bpy.data.objects.keys()), sorted(bpy.data.actions.keys())), (objects, sorted(actions)))
        animation = bpy.data.objects["Rig"].animation_data
        assert animation is not None
        self.assertEqual((len(animation.nla_tracks), bpy.context.scene.render.fps), (0, 24))

    def test_vat_failure_keeps_out_dir(self) -> None:
        shirt = part("Shirt", self.rig, ["spine_01"], z=1.2, size=0.4)
        sleeve = part("Sleeve", self.rig, ["upperarm_l"], z=1.45, size=0.2)
        bend = self.clip("Bend", "spine_01", 12, Quaternion((1.0, 0.0, 0.0), 0.5))
        real, calls = vfx.export_vat, []

        def failing(*args: Any, **kwargs: Any) -> Any:
            if calls:
                raise RuntimeError("the disk is full")
            calls.append(1)
            return real(*args, **kwargs)

        fresh = self.folder / "new" / "deeper"
        with mock.patch.object(variants, "export_vat", failing), self.assertRaisesRegex(RuntimeError, "disk"):
            _ = variants.vat_crowd([shirt, sleeve], [bend], out_dir=str(fresh))
        self.assertFalse((self.folder / "new").exists())  # the folders it made are gone
        # An earlier crowd's files: a move failing halfway puts them back.
        shirt, sleeve, bend = bpy.data.objects["Shirt"], bpy.data.objects["Sleeve"], bpy.data.actions["Bend"]
        for name in ("Shirt_VAT_vat.json", "Sleeve_VAT_vat.json"):
            _ = (self.folder / name).write_text("earlier", encoding="utf-8")
        real_replace = os.replace

        def replace(source: Any, target: Any) -> None:
            if Path(target) == self.folder / "Sleeve_VAT_vat.json" and Path(source).parent.name.startswith(".crowd_"):
                raise OSError("the disk is full")
            real_replace(source, target)

        with mock.patch.object(os, "replace", replace), self.assertRaisesRegex(OSError, "disk"):
            _ = variants.vat_crowd([shirt, sleeve], [bend], out_dir=str(self.folder))
        self.assertEqual(sorted(p.name for p in self.folder.iterdir()), ["Shirt_VAT_vat.json", "Sleeve_VAT_vat.json"])
        self.assertEqual({(self.folder / n).read_text(encoding="utf-8") for n in ("Shirt_VAT_vat.json",
                                                                                 "Sleeve_VAT_vat.json")}, {"earlier"})

    def test_crowd_lods_keep_keys(self) -> None:
        body = part("Body", self.rig, ["spine_01", "pelvis"], z=1.0, size=0.5, sphere=True)
        _ = body.shape_key_add(name="Basis", from_mix=False)
        smile = body.shape_key_add(name="Smile", from_mix=False)
        co = key_co(smile)
        co[co[:, 2] > 1.1, 2] += 0.05  # the top of the head
        smile.data.foreach_set("co", cast(Sequence[float], cast(object, co.ravel())))
        hair = part("Hair", self.rig, ["head"], z=1.7)
        outfits = variants.outfit_set(self.rig, {"body": [body], "hair": [hair]})
        (variant,) = variants.generate(1, outfits, join=True)
        levels = variants.crowd_lods(variant)
        self.assertEqual(len(levels), 3)
        triangles = []
        for level in levels:
            mesh = level.data
            assert isinstance(mesh, bpy.types.Mesh)
            mesh.calc_loop_triangles()
            triangles.append(len(mesh.loop_triangles))
            with self.subTest(level=level.name):
                self.assertIn(level.name, variant.objects)
                self.assertTrue(any(isinstance(m, bpy.types.ArmatureModifier) and m.object == self.rig
                                    for m in level.modifiers))
                keys = mesh.shape_keys
                assert keys is not None
                self.assertIn("Smile", keys.key_blocks)
                moved = key_co(keys.key_blocks["Smile"]) - key_co(keys.key_blocks[0])
                self.assertGreater(float(np.abs(moved).max()), 0.04)
        self.assertGreater(triangles[0], triangles[1])
        self.assertGreater(triangles[1], triangles[2])
        # Again: the levels are replaced, not added to.
        _ = variants.crowd_lods(variant)
        self.assertEqual(len(variant.objects), 3)
        # A variant not joined, a collection generate did not make, or no collection: refused.
        (loose,) = variants.generate(1, outfits, seed=1)
        with self.assertRaisesRegex(ValueError, "join"):
            _ = variants.crowd_lods(loose)
        with self.assertRaisesRegex(ValueError, "generate"):
            _ = variants.crowd_lods(bpy.data.collections.new("Other"))
        with self.assertRaisesRegex(TypeError, "variant"):
            _ = variants.crowd_lods(cast(Any, body))


class VariantMinorsTest(unittest.TestCase):
    """Gap list 5's deferred minors for crowds and variants (G40)."""

    rig: bpy.types.Object
    folder: Path

    @override
    def setUp(self) -> None:
        _ = bpy.ops.wm.read_factory_settings(use_empty=True)
        self.rig = build("Rig", ue, Body())
        self.folder = Path(tempfile.mkdtemp(prefix="agent_variant_minors_"))
        self.addCleanup(shutil.rmtree, self.folder, True)

    def shirt(self, base: bpy.types.Image) -> bpy.types.Object:
        """A quad whose one material, Cloth, takes its base colour from ``base``."""
        mesh = bpy.data.meshes.new("Shirt")
        mesh.from_pydata([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)], [], [(0, 1, 2, 3)])
        obj = bpy.data.objects.new("Shirt", mesh)
        bpy.context.scene.collection.objects.link(obj)
        mesh.materials.append(material("Cloth", base))
        return obj

    def test_crowd_bakes_the_slot_the_rig_plays(self) -> None:
        """A rig playing a two-slot action through a slot not named after it bakes that slot, as
        the check before the bake took it; the rig plays it as before afterwards."""
        shirt = part("Shirt", self.rig, ["spine_01"], z=1.2, size=0.4)
        key_rotation(self.rig, "spine_01", 1, Quaternion())
        key_rotation(self.rig, "spine_01", 12, Quaternion((1.0, 0.0, 0.0), 0.5))
        animation = self.rig.animation_data
        assert animation is not None and animation.action is not None
        bend = animation.action
        bend.name = "Bend"
        hero = animation.action_slot
        assert hero is not None
        hero.name_display = "Hero"
        _ = bend.slots.new(id_type='OBJECT', name="Prop")
        animation.action_slot = hero
        made = variants.vat_crowd([shirt], [bend], out_dir=str(self.folder))
        self.assertEqual(made["clips"]["Bend"]["frames"], 14)
        self.assertEqual((animation.action, animation.action_slot), (bend, hero))

    def test_recolour_ignores_transparent_texels(self) -> None:
        """Texels with no alpha (an atlas's padding) do not pull the region's mean: the drawn texels'
        mean lands on the palette's colour."""
        rng = np.random.default_rng(1)
        pixels = np.zeros((16, 16, 4))
        pixels[:, :8, :3] = np.array((0.2, 0.3, 0.7)) + 0.03 * rng.standard_normal((16, 8, 3))
        pixels[:, :8, 3] = 1.0  # the right half: transparent black padding
        obj = self.shirt(image("Padded", pixels))
        target = (0.3, 0.45, 0.6)
        (made,) = variants.palette_variants(obj, [{"Cloth": target}])
        drawn = lab(read(base_of(made))[:, :8, :3].reshape(-1, 3))
        np.testing.assert_allclose(drawn[:, 1:].mean(axis=0), lab(np.array(target))[1:], atol=1.0)

    def test_recolour_reads_a_linear_byte_image(self) -> None:
        """A byte image in Linear Rec.709 holds linear values: recoloured to its own colour, it comes
        back as it was, in its colour space. A colour space recolouring cannot read is refused."""
        colour = np.array((0.2, 0.3, 0.7))
        linear = np.where(colour <= 0.04045, colour / 12.92, ((colour + 0.055) / 1.055) ** 2.4)
        made_image = bpy.data.images.new("LinearColour", 4, 4, alpha=True)
        settings = made_image.colorspace_settings
        assert settings is not None
        settings.name = 'Linear Rec.709'  # pyright: ignore[reportAttributeAccessIssue] (an enum the stubs type as a literal set)
        pixels = np.ones((4, 4, 4))
        pixels[..., :3] = linear
        made_image.pixels.foreach_set(cast(Sequence[float], cast(object, pixels.astype(np.float32).ravel())))
        obj = self.shirt(made_image)
        (made,) = variants.palette_variants(obj, [{"Cloth": tuple(colour)}])
        back = base_of(made)
        np.testing.assert_allclose(read(back)[..., :3], pixels[..., :3], atol=2.0 / 255.0)
        self.assertEqual(back.colorspace_settings.name, "Linear Rec.709")
        settings.name = 'Filmic Log'  # pyright: ignore[reportAttributeAccessIssue]
        with self.assertRaisesRegex(ValueError, "Filmic Log"):
            _ = variants.palette_variants(obj, [{"Cloth": tuple(colour)}])

    def test_join_keeps_each_parts_shape_key_values(self) -> None:
        """Joined, a variant's shape keys hold the values (and slider ranges) they had on their
        parts, not only the first part's."""
        bones = [b.name for b in cast(bpy.types.Armature, self.rig.data).bones][:4]
        body = part("Body", self.rig, bones[:2], z=1.0, size=0.5)
        top = part("Top", self.rig, bones[2:4], z=1.3)
        for obj, key, value in ((body, "Smile", 0.3), (top, "Frown", 1.5)):
            _ = obj.shape_key_add(name="Basis", from_mix=False)
            block = obj.shape_key_add(name=key, from_mix=False)
            block.slider_max = 2.0
            block.value = value
        outfits = variants.outfit_set(self.rig, {"body": [body], "top": [top]})
        (collection,) = variants.generate(1, outfits, seed=0, join=True)
        (joined,) = [o for o in collection.objects if o.type == 'MESH']
        keys = cast(bpy.types.Mesh, joined.data).shape_keys
        assert keys is not None
        self.assertAlmostEqual(keys.key_blocks["Smile"].value, 0.3, places=5)
        self.assertAlmostEqual(keys.key_blocks["Frown"].value, 1.5, places=5)
        self.assertAlmostEqual(keys.key_blocks["Frown"].slider_max, 2.0, places=5)


if __name__ == "__main__":
    unittest.main()
