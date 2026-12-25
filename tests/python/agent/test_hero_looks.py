# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""The shading of a character (agent.hero.looks): shadows and lines that keep to the colour they belong to, hair shaded as
one round shape with lines as fine as its locks, and the shadow the fringe throws on the face."""

import os
import tempfile
import unittest
from typing import Any, ClassVar, cast, override

import bpy
import numpy as np
import numpy.typing as npt
from agent import create, hairstyle, hero, toon
from agent.hero import looks
from agent.skin import attach
from mathutils import Color

Floats = npt.NDArray[np.float64]
SKIN = (0.85, 0.6, 0.48)
COLOURS = (SKIN, (0.1, 0.2, 0.5), (0.02, 0.02, 0.025), (0.8, 0.75, 0.7), (0.6, 0.05, 0.05), (0.0, 0.0, 0.0), (1.0, 1.0, 1.0))


def pixels(image: bpy.types.Image) -> Floats:
    width, height = image.size
    values = np.empty(width * height * 4, dtype=np.float32)
    image.pixels.foreach_get(values)
    return values.reshape(height, width, 4).astype(np.float64)


class LookTest(unittest.TestCase):
    def test_shadows_and_lines_belong_to_the_colour(self) -> None:
        for role in looks.ROLES:
            for colour in COLOURS:
                with self.subTest(role=role, colour=colour):
                    look = looks.look(role, colour)
                    tint, line = np.array(look["shadow_tint"]), np.array(look["outline_color"])
                    self.assertTrue(((tint >= 0.0) & (tint <= 1.0)).all() and ((line >= 0.0) & (line <= 1.0)).all())
                    shadow = np.array(colour) * tint[:3]
                    self.assertLessEqual(shadow.sum(), sum(colour))
                    self.assertLess(line[:3].max(), 0.2)  # always reads as a line
                    _ = toon.ToonSettings(**look)  # every field is one that agent.toon knows

    def test_the_shadow_of_skin_stays_warm_and_that_of_cloth_turns_cool(self) -> None:
        skin = np.array(SKIN) * np.array(looks.look("SKIN", SKIN)["shadow_tint"])[:3]
        self.assertGreater(skin[0], skin[2])
        self.assertGreater(Color(skin.tolist()).s, Color(SKIN).s)  # richer, not greyer
        grey = looks.look("CLOTH", (0.5, 0.5, 0.5))["shadow_tint"]
        self.assertGreater(grey[2], grey[0])

    def test_lines_are_finer_on_a_small_character(self) -> None:
        self.assertAlmostEqual(looks.look("SKIN", SKIN, height=0.8)["outline_width"] * 2.0,
                               looks.look("SKIN", SKIN, height=1.6)["outline_width"])

    def test_refuses(self) -> None:
        with self.assertRaisesRegex(ValueError, "role"):
            _ = looks.look("GLASS", SKIN)
        with self.assertRaisesRegex(TypeError, "color"):
            _ = looks.look("SKIN", cast(Any, "red"))
        with self.assertRaisesRegex(ValueError, "color"):
            _ = looks.look("SKIN", (2.0, 0.0, 0.0))
        with self.assertRaisesRegex(ValueError, "height"):
            _ = looks.look("SKIN", SKIN, height=0.0)


class ShadedTest(unittest.TestCase):
    path: ClassVar[str] = ""

    @property
    def body(self) -> bpy.types.Object:
        return bpy.data.objects["Hero"]

    @property
    def hair(self) -> bpy.types.Object:
        return bpy.data.objects["Hair"]

    @override
    @classmethod
    def setUpClass(cls) -> None:
        _ = bpy.ops.wm.read_homefile(use_empty=True, use_factory_startup=True)
        body = bpy.data.objects[hero.base_character(name="Hero", style="ANIME", eye_color=(0.05, 0.3, 0.6))["mesh"]]
        _ = hairstyle.build(body, style="SHORT", bangs="FULL", name="Hair", seed=1)
        assert body.parent is not None
        _ = attach(bpy.data.objects["Hair"], body.parent)
        cls.path = os.path.join(tempfile.mkdtemp(prefix="agent_looks_"), "shaded.blend")
        _ = bpy.ops.wm.save_as_mainfile(filepath=cls.path)

    @override
    def setUp(self) -> None:
        _ = bpy.ops.wm.open_mainfile(filepath=self.path)

    def test_hair(self) -> None:
        _ = looks.hair(self.hair, self.body, color=(0.3, 0.12, 0.05))
        mesh = cast(bpy.types.Mesh, self.hair.data)
        lines = cast(bpy.types.FloatColorAttribute, mesh.color_attributes["OutlineNormal"])
        weight = np.empty(len(lines.data) * 4, dtype=np.float32)
        lines.data.foreach_get("color", weight)
        alpha = weight.reshape(-1, 4)[:, 3]
        self.assertGreater(np.ptp(alpha).item(), 0.3)  # wisps have finer lines than locks
        self.assertGreater(alpha.min().item(), 0.1)
        ring = bpy.data.images["Hair_Ring"]
        self.assertGreater(np.ptp(pixels(ring)[..., :3]).item(), 0.1)

    def test_the_fringe_shades_the_face_and_can_be_taken_off(self) -> None:
        name = looks.fringe_shadow(self.body)
        self.assertEqual(name, "Hero_HairShadow")
        shadow = pixels(bpy.data.images["Hero_HairShadow"])[..., :3].mean(axis=2)
        share = float((shadow < 0.5).mean())
        self.assertGreater(share, 0.01)
        self.assertLess(share, 0.6)
        self.assertIsNone(looks.fringe_shadow(self.body, on=False))
        bpy.data.objects.remove(self.hair)
        self.assertIsNone(looks.fringe_shadow(self.body))  # a bald head has none

    def test_shade_does_the_whole_character(self) -> None:
        told = looks.shade(self.body, skin=SKIN, hair_color=(0.1, 0.1, 0.3))
        self.assertEqual((told["skin"], told["hair"], told["cloth"]), ("Hero", ["Hair"], []))
        self.assertEqual(told["hair_shadow"], "Hero_HairShadow")
        self.assertGreaterEqual(len(told["eyes"]), 2)
        materials = {slot.material.name for obj in (self.body, self.hair) for slot in obj.material_slots if slot.material}
        self.assertGreaterEqual(len(materials), 2)
        self.assertIn("Hero_HairShadow", bpy.data.images)


class CreateTest(unittest.TestCase):
    @override
    def setUp(self) -> None:
        _ = bpy.ops.wm.read_homefile(use_empty=True, use_factory_startup=True)

    def test_eyes_have_a_colour_on_the_drawn_head_only(self) -> None:
        with self.assertRaisesRegex(ValueError, "eye_color"):
            _ = hero.base_character(name="Plain", style="BASE", eye_color=(0.1, 0.2, 0.3))
        self.assertNotIn("Plain", bpy.data.objects)

    def test_create_offers_both_heads(self) -> None:
        told = create.make("CHARACTER", {"height": 1.5, "eyes": (0.1, 0.4, 0.2)}, name="Drawn")
        body = bpy.data.objects[told["object"]]
        self.assertAlmostEqual(body.dimensions.z, 1.5, delta=0.05)


if __name__ == "__main__":
    unittest.main()
