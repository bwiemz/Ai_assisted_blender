# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""Part ids on the character generators: hair, garments and their details, eyes, the head template,
variants, and parts carried through inserts."""

import unittest
from typing import Any, override

import bmesh
import bpy
import numpy as np
from agent import eyes, garment, hair, insert, parts, shapes, variants
from agent.retopo import anime_head
from mathutils import Matrix
from mocap_rigs import Body, build, ue


def by_name(obj: bpy.types.Object) -> dict[str, dict[str, Any]]:
    return {part["name"]: part for part in parts.summary(obj)["parts"]}


def centre(part: dict[str, Any]) -> np.ndarray:
    return np.mean(np.asarray(part["bbox"], dtype=np.float64), axis=0)


def cylinder(name: str, *, radius: float = 0.15, height: float = 1.0) -> bpy.types.Object:
    """A closed cylinder standing on z = 0, in the scene."""
    mesh = bpy.data.meshes.new(name)
    bm = bmesh.new()
    try:
        _ = bmesh.ops.create_cone(bm, cap_ends=True, segments=24, radius1=radius, radius2=radius, depth=height,
                                  matrix=Matrix.Translation((0.0, 0.0, height / 2.0)))
        bm.to_mesh(mesh)
    finally:
        bm.free()
    obj = bpy.data.objects.new(name, mesh)
    scene = bpy.context.scene
    assert scene is not None
    scene.collection.objects.link(obj)
    bpy.context.view_layer.update()
    return obj


def bone_weights(obj: bpy.types.Object, bones: set[str]) -> np.ndarray:
    """Each vertex's summed weight over the groups named as ``bones``."""
    mesh = obj.data
    assert isinstance(mesh, bpy.types.Mesh)
    names = {g.index: g.name for g in obj.vertex_groups}
    return np.array([sum(g.weight for g in v.groups if names[g.group] in bones) for v in mesh.vertices])


class CharacterPartsTest(unittest.TestCase):
    @override
    def setUp(self) -> None:
        _ = bpy.ops.wm.read_factory_settings(use_empty=True)

    def test_hair_parts(self) -> None:
        head = anime_head(subdivisions=1)
        mesh = head.data
        assert isinstance(mesh, bpy.types.Mesh)
        marks = head["agent_landmarks"]

        def at(name: str, lift: float = 0.0) -> np.ndarray:
            return np.array(mesh.vertices[marks[name]].co, dtype=np.float64) + (0.0, 0.0, lift)

        down = np.array((0.0, 0.0, -1.0))
        roots = {"hair_bangs": at("forehead"), "hair_side_L": at("ear_top_L", 0.03),
                 "hair_side_R": at("ear_top_R", 0.03), "hair_back": at("neck_back", 0.08)}
        guides = [[root, root + 0.05 * down, root + 0.12 * down] for root in roots.values()]
        crown = at("crown")
        guides.append([crown, crown + (0.0, 0.0, 0.05), crown + (0.0, -0.02, 0.09)])  # an ahoge, standing up
        strands = hair.strands(guides, scalp=head)
        named = by_name(strands)
        self.assertEqual(sorted(named), sorted([*roots, "hair_ahoge"]))
        for name in named:
            self.assertGreater(named[name]["faces"], 0, name)
        self.assertGreater(float(centre(named["hair_side_L"])[0]), 0.0)  # the character's left is +X
        self.assertEqual(list(by_name(hair.strands(guides, scalp=head, part="hair"))), ["hair"])

    def test_garment_parts(self) -> None:
        skirt = garment.build_pattern(*garment.skirt(), name="Skirt")
        self.assertEqual(list(by_name(skirt)), ["skirt"])
        body = cylinder("Body")
        belt = garment.details.belt(body, height=0.9)
        self.assertEqual(sorted(by_name(belt)), ["belt", "buckle"])
        outfit = parts.join([skirt, belt], name="Outfit")
        self.assertLessEqual({"skirt", "belt"}, set(by_name(outfit)))
        # Sleeves keep their side; a name that makes no part name falls back to "garment".
        self.assertEqual(list(by_name(garment.build_pattern(*garment.sleeve(), name="Sleeve.L"))), ["sleeve_L"])
        self.assertEqual(list(by_name(garment.build_pattern(*garment.sleeve(), name="Sleeve_R"))), ["sleeve_R"])
        self.assertEqual(list(by_name(garment.build_pattern(*garment.skirt(), name="2 Piece"))), ["garment"])
        self.assertEqual(list(by_name(garment.build_pattern(*garment.skirt(), part="hem"))), ["hem"])

    def test_detail_parts(self) -> None:
        details = garment.details
        path = [(0.0, 0.0, 1.0), (0.3, 0.0, 1.0), (0.6, 0.0, 1.0)]
        self.assertEqual(list(by_name(details.pleated_skirt())), ["pleats"])
        self.assertEqual(list(by_name(details.frill(path))), ["frill"])
        self.assertEqual(list(by_name(details.bow((0.0, 0.0, 1.0)))), ["bow"])
        self.assertEqual(list(by_name(details.lace(path, texture_size=64))), ["lace"])
        skirt = details.pleated_skirt()
        self.assertEqual(list(by_name(details.ruffle_on_edge(skirt))), ["ruffle"])
        self.assertEqual(list(by_name(details.frill(path, part="trim"))), ["trim"])
        # Buttons: their own object, or joined into a target, beside the target's parts.
        body = cylinder("Body")
        _ = parts.stamp(body, "torso")
        loose = details.buttons(body, [(0.0, -0.15, 0.5)], mode="SEPARATE")
        self.assertEqual(list(by_name(loose)), ["button"])
        held = details.buttons(body, [(0.0, -0.15, 0.6), (0.0, -0.15, 0.7)])
        self.assertIs(held, body)
        self.assertEqual(sorted(by_name(body)), ["button", "torso"])

    def test_insert_carries_parts(self) -> None:
        box = cylinder("Box", radius=0.5)
        _ = parts.stamp(box, "hull")
        bolt = shapes.tube([(0.0, 0.0, 0.0), (0.0, 0.0, 0.05)], 0.02, sides=8, cap="NGON", part="bolt")
        result = insert.place(box, bolt, (0.0, -0.5, 0.5))
        self.assertEqual(result["object"], box.name)
        self.assertEqual(sorted(by_name(box)), ["bolt", "hull"])
        self.assertEqual(by_name(box)["bolt"]["faces"], len(bolt.data.polygons))  # pyright: ignore[reportOptionalMemberAccess, reportAttributeAccessIssue]
        apart = insert.place(box, bolt, (0.5, 0.0, 0.5), mode="SEPARATE")
        self.assertEqual(list(by_name(bpy.data.objects[apart["object"]])), ["bolt"])
        # A part without parts adds unassigned faces; a target without parts takes the insert's.
        plain = cylinder("Plain", radius=0.5)
        _ = insert.place(plain, bolt, (0.0, -0.5, 0.5))
        found = parts.summary(plain)
        self.assertEqual([p["name"] for p in found["parts"]], ["bolt"])
        self.assertGreater(found["unassigned"], 0)

    def test_eye_parts(self) -> None:
        head = anime_head(subdivisions=1)
        left, right = eyes.build(head)
        self.assertEqual(list(by_name(left)), ["eye_L"])
        self.assertEqual(list(by_name(right)), ["eye_R"])
        self.assertGreater(float(centre(by_name(left)["eye_L"])[0]), 0.0)  # the character's left: +X
        self.assertLess(float(centre(by_name(right)["eye_R"])[0]), 0.0)

    def test_head_template_parts(self) -> None:
        for levels in (0, 1):
            with self.subTest(subdivisions=levels):
                bpy.ops.wm.read_factory_settings(use_empty=True)
                named = by_name(anime_head(subdivisions=levels))
                self.assertEqual(sorted(named), ["ear_L", "ear_R", "face", "head", "neck"])
                self.assertGreater(float(centre(named["ear_L"])[0]), 0.0)
                self.assertLess(float(centre(named["ear_R"])[0]), 0.0)
                self.assertLess(float(centre(named["face"])[1]), float(centre(named["head"])[1]))  # in front: -Y
                self.assertLess(float(centre(named["neck"])[2]), float(centre(named["face"])[2]))

    def test_variant_keeps_parts(self) -> None:
        rig = build("Rig", ue, Body())
        armature = rig.data
        assert isinstance(armature, bpy.types.Armature)
        bones = [b.name for b in armature.bones][:4]

        def piece(name: str, z: float) -> bpy.types.Object:
            obj = cylinder(name, radius=0.2, height=0.3)
            obj.location.z = z
            mesh = obj.data
            assert isinstance(mesh, bpy.types.Mesh)
            for k, bone in enumerate(bones[:2]):
                obj.vertex_groups.new(name=bone).add(list(range(len(mesh.vertices))), 0.5 / (k + 1), 'REPLACE')
            modifier = obj.modifiers.new("Armature", 'ARMATURE')
            assert isinstance(modifier, bpy.types.ArmatureModifier)
            modifier.object = rig
            _ = parts.stamp(obj, name.lower())
            return obj

        outfits = variants.outfit_set(rig, {"top": [piece("Shirt", 1.3)], "bottom": [piece("Pants", 0.7)]})
        (collection,) = variants.generate(1, outfits, join=True)
        (joined,) = [o for o in collection.objects if o.type == 'MESH']
        self.assertEqual(sorted(by_name(joined)), ["pants", "shirt"])
        # The parts' groups are no bone's: each vertex's bone weights still sum to 1.
        np.testing.assert_allclose(bone_weights(joined, {b.name for b in armature.bones}), 1.0, atol=1e-5)


if __name__ == "__main__":
    _ = unittest.main()
