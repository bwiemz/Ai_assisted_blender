# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""How a character is built (agent.hero.proportions): parts made longer or bigger with the skeleton, the shape keys, the
eyes and the clothes, and taken back exactly."""

import math
import os
import tempfile
import unittest
from typing import Any, ClassVar, cast, override

import bpy
import numpy as np
import numpy.typing as npt
from agent import create, garment, hairstyle, hero, skin
from agent.hero import outfit, proportions, sliders

Floats = npt.NDArray[np.float64]


def key(obj: bpy.types.Object, name: str) -> Floats:
    keys = cast(bpy.types.Mesh, obj.data).shape_keys
    assert keys is not None
    points = keys.key_blocks[name].points
    co = np.empty(len(points) * 3)
    points.foreach_get("co", co)
    return co.reshape(-1, 3)


def shown(obj: bpy.types.Object) -> Floats:
    """The object's points in the scene, its outline left out."""
    mesh = cast(bpy.types.Mesh, obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).data)
    co = np.empty(len(mesh.vertices) * 3)
    mesh.vertices.foreach_get("co", co)
    matrix = np.array(obj.matrix_world, dtype=np.float64)
    return (co.reshape(-1, 3) @ matrix[:3, :3].T + matrix[:3, 3])[:len(cast(bpy.types.Mesh, obj.data).vertices)]


class ProportionsTest(unittest.TestCase):
    path: ClassVar[str] = ""

    @override
    @classmethod
    def setUpClass(cls) -> None:
        _ = bpy.ops.wm.read_homefile(use_empty=True, use_factory_startup=True)
        body = bpy.data.objects[hero.base_character(name="Hero", style="ANIME")["mesh"]]
        _ = sliders.build(body)
        cls.path = os.path.join(tempfile.mkdtemp(prefix="agent_proportions_"), "hero.blend")
        _ = bpy.ops.wm.save_as_mainfile(filepath=cls.path)

    @override
    def setUp(self) -> None:
        _ = bpy.ops.wm.open_mainfile(filepath=self.path)

    @property
    def body(self) -> bpy.types.Object:
        return bpy.data.objects["Hero"]

    @property
    def rig(self) -> bpy.types.Object:
        rig = self.body.parent
        assert rig is not None
        return rig

    def bones(self) -> dict[str, Floats]:
        return {bone.name: np.array(bone.matrix_local) for bone in cast(bpy.types.Armature, self.rig.data).bones}

    def test_how_many_heads(self) -> None:
        for heads in (2.5, 4.0, 8.0):
            told = proportions.set(self.body, heads_tall=heads)
            self.assertAlmostEqual(told["heads_tall"], heads, places=2)
            measured = hero.measure(self.body)
            self.assertAlmostEqual(measured["heads_tall"], heads, delta=0.05 * heads)
            self.assertAlmostEqual(measured["height"], 1.65, delta=0.02)
            self.assertAlmostEqual(shown(self.body)[:, 2].min().item(), 0.0, delta=0.012)  # on the ground
        self.assertEqual(set(told["moved"]), {"Hero", "Hero_Eye_L", "Hero_Eye_R"})
        self.assertAlmostEqual(proportions.set(self.body, height=1.2)["height"], 1.2)
        self.assertAlmostEqual(hero.measure(self.body)["height"], 1.2, delta=0.02)

    def test_only_the_part_named(self) -> None:
        before = hero.measure(self.body)
        _ = proportions.set(self.body, {"legs": 1.3}, height=before["height"] + 0.3 * 0.70)
        after = hero.measure(self.body)
        self.assertAlmostEqual(after["leg_length"] / before["leg_length"], 1.3, delta=0.04)
        for name in ("arm_length", "chest", "waist", "head_height", "shoulder_width"):
            self.assertAlmostEqual(after[name] / before[name], 1.0, delta=0.02, msg=name)

    def test_taken_back_exactly(self) -> None:
        body = self.body
        keys = cast(bpy.types.Mesh, body.data).shape_keys
        assert keys is not None
        names = ("Basis", "head_size", "leg_length", "rbf_knee_l_bent")
        before = {name: key(body, name) for name in names}
        bones, eye = self.bones(), shown(bpy.data.objects["Hero_Eye_L"])
        _ = proportions.set(body, heads_tall=3.0)
        _ = proportions.set(body, {"arms": 1.4, "head": 1.2})
        block = keys.key_blocks["head_size"]  # and work done meanwhile is kept
        self.assertGreater(np.abs(key(body, "Basis") - before["Basis"]).max().item(), 0.1)
        _ = proportions.set(body, dict.fromkeys(proportions.PARTS, 1.0))
        for name in names:
            np.testing.assert_allclose(key(body, name), before[name], atol=2e-6, err_msg=name)
        for name, matrix in self.bones().items():
            np.testing.assert_allclose(matrix, bones[name], atol=1e-4, err_msg=name)
        np.testing.assert_allclose(shown(bpy.data.objects["Hero_Eye_L"]), eye, atol=1e-5)
        self.assertEqual(block.name, "head_size")
        self.assertEqual(set(proportions.get(body).values()), {1.0})

    def test_the_skeleton_fits_the_body(self) -> None:
        """Joints stay inside their limbs, the controls with their joints, and a bent knee bends at the knee."""
        body, rig = self.body, self.rig
        _ = proportions.set(body, heads_tall=3.0)
        marks = cast(dict[str, int], cast(Any, body["agent_landmarks"]).to_dict())
        co = key(body, "Basis")
        bones = cast(bpy.types.Armature, rig.data).bones
        for bone, mark in (("lowerarm_l", "elbow_L"), ("calf_r", "knee_R"), ("foot_l", "ankle_L"), ("hand_r", "wrist_R")):
            self.assertLess(np.linalg.norm(np.array(bones[bone].head_local) - co[marks[mark]]).item(), 0.09, bone)
        self.assertLess((bones["ctrl_ik_hand_l"].head_local - bones["hand_l"].head_local).length, 1e-5)
        self.assertLess((bones["ctrl_ik_foot_r"].head_local - bones["foot_r"].head_local).length, 1e-5)
        bent = skin.check_deformation(body, rig, {"bent": {"calf_l": ("flex", -90.0), "lowerarm_r": ("flex", 90.0)}})
        self.assertLess(bent["poses"]["bent"]["p99_stretch"], 1.6)
        self.assertLess(bent["poses"]["bent"]["collapsed_faces"], 40)

    def test_eyes_stay_in_their_sockets(self) -> None:
        marks = cast(dict[str, int], cast(Any, self.body["agent_landmarks"]).to_dict())

        def share() -> float:
            """The eye's middle from the corner's middle, in openings."""
            co = shown(self.body)
            inner, outer = co[marks["eye_inner_L"]], co[marks["eye_outer_L"]]
            eye = shown(bpy.data.objects["Hero_Eye_L"]).mean(axis=0)
            return np.linalg.norm(eye - (inner + outer) / 2.0).item() / np.linalg.norm(outer - inner).item()

        before = share()
        _ = proportions.set(self.body, heads_tall=3.0)
        self.assertAlmostEqual(share(), before, delta=0.01)
        eye = bpy.data.objects["Hero_Eye_L"]
        np.testing.assert_allclose(eye.matrix_world.to_scale()[:], (1.0, 1.0, 1.0), atol=1e-4)  # in the mesh, not on it

    def test_hair_and_clothes_go_along(self) -> None:
        body = self.body
        _ = hairstyle.build(body, style="SHORT", name="Hair")
        _ = skin.attach(bpy.data.objects["Hair"], self.rig)
        _ = outfit.fit(body, {"garments": [{"template": "pants", "length_scale": 0.6}]})
        told = proportions.set(body, heads_tall=4.5)
        self.assertEqual(set(told["moved"]), {"Hero", "Hair", "Pants", "Hero_Eye_L", "Hero_Eye_R"})
        crown = shown(body)[:, 2].max()
        self.assertLess(abs(shown(bpy.data.objects["Hair"])[:, 2].max() - crown), 0.05)
        self.assertEqual(garment.check(body, [bpy.data.objects["Pants"]])["poses"]["rest"]["through"], 0)

    def test_dressed_when_small(self) -> None:
        body = self.body
        _ = proportions.set(body, heads_tall=3.0)
        _ = outfit.fit(body, {"garments": [{"template": "top"}]})
        top, co = shown(bpy.data.objects["Top"]), shown(body)
        marks = cast(dict[str, int], cast(Any, body["agent_landmarks"]).to_dict())
        self.assertLess(top[:, 2].max().item(), co[marks["chin"], 2].item() + 0.01)  # a collar, up to it
        self.assertGreater(top[:, 2].min().item(), co[marks["hip_L"], 2].item() - 0.02)
        self.assertEqual(garment.check(body, [bpy.data.objects["Top"]])["poses"]["rest"]["through"], 0)

    def test_sliders_made_afterwards_suit_it(self) -> None:
        """Making the sliders on a figure built differently gives the same ones."""
        body = self.body
        _ = proportions.set(body, heads_tall=3.0)
        before = key(body, "head_size")
        self.assertGreater(np.abs(before - key(body, "Basis")).max().item(), 0.04)  # as large as the head has become
        _ = sliders.build(body)
        np.testing.assert_allclose(key(body, "head_size"), before, atol=2e-5)
        self.assertAlmostEqual(hero.measure(body)["heads_tall"], 3.0, delta=0.1)

    def test_a_moved_and_turned_character(self) -> None:
        rig = self.rig
        rig.location, rig.rotation_euler, rig.scale = (3.0, 2.0, 1.0), (0.0, 0.0, 1.0), (2.0, 2.0, 2.0)
        bpy.context.view_layer.update()
        told = proportions.set(self.body, heads_tall=4.0)
        self.assertAlmostEqual(told["height"], 3.3, delta=0.01)
        self.assertAlmostEqual(told["heads_tall"], 4.0, places=2)
        self.assertAlmostEqual(np.ptp(shown(self.body)[:, 2]).item(), 3.3, delta=0.04)
        np.testing.assert_allclose(rig.location[:], (3.0, 2.0, 1.0))

    def test_create(self) -> None:
        told = create.make("CHARACTER", {"heads": 3.0}, name="Small")
        self.assertAlmostEqual(hero.measure(bpy.data.objects[told["object"]])["heads_tall"], 3.0, delta=0.1)

    def test_refuses(self) -> None:
        cases: list[tuple[dict[str, Any], type[Exception], str]] = [
            ({"proportions": {"leg": 1.0}}, ValueError, "legs"),
            ({"proportions": {"legs": 9.0}}, ValueError, "legs"),
            ({"proportions": {"legs": math.nan}}, ValueError, "legs"),
            ({"proportions": [1.0]}, TypeError, "proportions"),
            ({"heads_tall": 1.0}, ValueError, "heads_tall"),
            ({"heads_tall": 11.0, "proportions": {"legs": 0.2, "torso": 0.2, "neck": 0.2}}, ValueError, "heads_tall"),
            ({"height": 0.0}, ValueError, "height")]
        before = key(self.body, "Basis")
        for given, error, text in cases:
            with self.subTest(given=given), self.assertRaisesRegex(error, text):
                _ = proportions.set(self.body, **given)
        np.testing.assert_array_equal(key(self.body, "Basis"), before)
        _ = bpy.ops.mesh.primitive_cube_add()
        cube = bpy.context.object
        assert cube is not None
        with self.assertRaisesRegex(ValueError, "rig"):
            _ = proportions.set(cube, {"legs": 1.2})


if __name__ == "__main__":
    unittest.main()
