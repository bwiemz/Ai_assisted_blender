# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# pyright: reportPrivateUsage=false, reportAttributeAccessIssue=false, reportOptionalMemberAccess=false
# pyright: reportArgumentType=false, reportOptionalSubscript=false

"""``agent.hand``: a picture's view as the file's camera, the air and the sky that go with it, and what stands beside the picture."""

import math
import unittest
from typing import Any

import bpy
import numpy as np
from agent import hand
from agent.hand import _eyes, _sky
from hand_cases import Case, ball, places, plane

FREE: dict[str, Any] = {"stand": (1.0, -8.0, 2.0), "toward": (0, 0, 1.0), "lens": 60, "size": (400, 300)}


def seen(view: str, points: Any) -> Any:
    return _eyes.held(view).view.project(np.asarray(points, dtype=np.float64))[0]


class Camera(Case):
    """The step ``camera``."""

    def agrees(self, view: str, size: int, off: float) -> None:
        """The camera shows places where the view's picture shows them."""
        points = np.random.default_rng(1).uniform(-1.0, 1.0, (30, 3)) + (0.0, 0.0, 1.0)
        again = str(hand.look(view="camera", size=size)["view"])
        # A part of a picture has its height rounded to whole pixels.
        np.testing.assert_allclose(seen(again, points), seen(view, points), atol=off)
        self.assertEqual((_eyes.held(again).view.width, _eyes.held(again).view.height), (_eyes.held(view).view.width, _eyes.held(view).view.height))

    def test_it_shows_what_the_picture_shows(self) -> None:
        _ = ball(at=(0.0, 0.0, 1.0))
        wide = str(hand.look(**FREE)["view"])
        upright = str(hand.look(**{**FREE, "size": (300, 400)})["view"])
        part = str(hand.look(view=wide, box=[220, 30, 390, 160], size=320)["view"])
        level = str(hand.look(view="front", at=(0.3, 0, 1.2), across=3.0, size=360)["view"])
        for name, size, off in ((wide, 400, 0.02), (upright, 400, 0.02), (part, 320, 0.3), (level, 360, 0.02)):
            with self.subTest(view=name):
                told = self.do({"do": "camera"}, view=name)["steps"][0]
                self.assertEqual(told["made"], "Camera")
                self.assertEqual(max(told["size"]), size)
                self.agrees(name, size, off)
        self.assertEqual([obj.name for obj in bpy.data.objects if obj.type == 'CAMERA'], ["Camera"])  # the one moved

    def test_undo_gives_back_the_camera_there_was(self) -> None:
        _ = ball(at=(0.0, 0.0, 1.0))
        scene = bpy.context.scene
        view = str(hand.look(**FREE)["view"])
        before = scene.camera, scene.render.resolution_x, scene.render.resolution_y, len(bpy.data.cameras)
        _ = self.do({"do": "camera"}, view=view)
        first = np.array(scene.camera.matrix_world), scene.camera.data.lens
        other = str(hand.look(**{**FREE, "stand": (5, -5, 3), "lens": 35, "size": (500, 300)})["view"])
        _ = self.do({"do": "camera"}, view=other)
        self.assertEqual((scene.render.resolution_x, scene.render.resolution_y), (500, 300))
        _ = hand.undo()
        np.testing.assert_allclose(np.array(scene.camera.matrix_world), first[0], atol=1e-6)
        self.assertAlmostEqual(scene.camera.data.lens, first[1], places=5)
        self.assertEqual((scene.render.resolution_x, scene.render.resolution_y), (400, 300))
        _ = hand.undo()
        self.assertEqual((scene.camera, scene.render.resolution_x, scene.render.resolution_y, len(bpy.data.cameras)), before)

    def test_a_name_that_is_something_else(self) -> None:
        _ = ball()
        with self.assertRaisesRegex(ValueError, "'Ball' is a mesh already"):
            _ = self.do({"do": "camera", "name": "Ball"}, view=str(hand.look(**FREE)["view"]))


class Air(Case):
    """The air that a render shows, and the sky behind it."""

    def haze(self) -> tuple[float, Any]:
        """How many metres deep the file's air is measured, and its colour."""
        scene = bpy.context.scene
        mixed = next(node for node in scene.compositing_node_group.nodes if node.bl_idname == "ShaderNodeMix")
        return scene.world.mist_settings.depth, np.array([entry for entry in mixed.inputs if entry.type == 'RGBA'][1].default_value)

    def test_a_sky_after_the_light_keeps_the_haze(self) -> None:
        _ = plane()
        view = str(hand.look(**FREE)["view"])
        sky = {"do": "sky", "colours": ["#e0a090", "#4078c0"], "texture": 512}
        _ = self.do({"do": "light", "haze": 140}, sky, view=view)
        depth, colour = self.haze()
        self.assertGreater(depth, 1000.0)  # and not the 25 m of a new world, where all is white
        self.assertGreater(colour[0], colour[2])  # the sky's own at the horizon
        _ = hand.undo()
        _ = self.do(sky, {"do": "light", "haze": 140}, view=view)
        again = self.haze()
        self.assertEqual(again[0], depth)
        np.testing.assert_allclose(again[1], colour, atol=0.01)

    def test_undo_of_the_sky_gives_back_the_air_before(self) -> None:
        _ = plane()
        view = str(hand.look(**FREE)["view"])
        _ = self.do({"do": "light", "haze": 140}, view=view)
        before = self.haze()
        _ = self.do({"do": "sky", "colours": ["#e0a090", "#4078c0"], "texture": 512}, view=view)
        _ = hand.undo()
        after = self.haze()
        self.assertEqual(after[0], before[0])
        np.testing.assert_allclose(after[1], before[1], atol=1e-6)

    def test_a_sky_through_a_long_lens_goes_without_steps(self) -> None:
        view = str(hand.look(**{**FREE, "toward": (0, 0, 6.0)})["view"])
        _ = self.do({"do": "sky", "colours": ["#ffffff", "#000000"], "texture": 1024}, view=view)
        source = _sky.painted_sky()
        ways = np.column_stack([np.zeros(400), np.full(400, 1.0), np.linspace(0.30, 0.34, 400)])
        ways /= np.linalg.norm(ways, axis=1)[:, None]
        spots = _sky._spots(ways, 1024)
        soft = _sky._soft(source, spots)
        hard = _sky._colours(ways, 1.0)
        assert soft is not None and hard is not None
        np.testing.assert_allclose(soft, hard, atol=0.012)  # the same sky
        self.assertLess(len(np.unique(hard[:, 0])), 20)
        self.assertGreater(len(np.unique(np.round(soft[:, 0], 6))), 200)
        self.assertLess(np.abs(np.diff(soft[:, 0])).max(), 0.3 * np.abs(np.diff(hard[:, 0])).max())
        # On either side of where the two halves of the picture meet, neither mixes with the other.
        for way in ((1.0, 1e-4, 0.2), (1.0, -1e-4, 0.2)):
            at = np.array([way]) / np.linalg.norm(way)
            both = _sky._soft(source, _sky._spots(at, 1024)), _sky._colours(at, 1.0)
            np.testing.assert_allclose(np.array(both[0]), np.array(both[1]), atol=0.012)


class Beside(Case):
    """Pixels outside the picture, and pixels nearer."""

    def test_a_tree_stands_beside_the_picture(self) -> None:
        _ = plane(size=60.0)
        view = str(hand.look(**FREE)["view"])
        told = self.do({"do": "fir", "at": [[-60, 200], [200, 200]], "tall": 150, "detail": 0, "name": "Wood"}, view=view)["steps"][0]
        for name, x in zip(told["made"], (-60, 200), strict=True):
            foot = np.array(bpy.data.objects[name].matrix_world)[:3, 3]
            self.assertAlmostEqual(float(foot[2]), 0.0, delta=0.05)
            np.testing.assert_allclose(seen(view, [foot])[0], (x, 200), atol=2.0)
        self.assertAlmostEqual(told["metres"][0], told["metres"][1], delta=0.1 * told["metres"][1])
        on = self.do({"do": "fir", "at": [[470, 200]], "tall": 150, "detail": 0, "on": "Ground"}, view=view)["steps"][0]
        np.testing.assert_allclose(seen(view, [np.array(bpy.data.objects[on["made"][0]].matrix_world)[:3, 3]])[0], (470, 200), atol=2.0)
        with self.assertRaisesRegex(ValueError, r"nothing at \[-60, 5\], which is outside the picture of 400 x 300, to stand on"):
            _ = self.do({"do": "fir", "at": [[-60, 5]]}, view=view)
        with self.assertRaisesRegex(ValueError, r"nothing at \[60, 5\] to stand on"):
            _ = self.do({"do": "fir", "at": [[60, 5]]}, view=view)

    def test_poly_comes_nearer_as_a_whole(self) -> None:
        view = self.canvas()
        corners = [[100, 100], [200, 100], [200, 200]]
        _ = self.do({"do": "poly", "points": corners, "name": "Far"},
                    {"do": "poly", "points": [[*spot, 30] for spot in corners], "name": "Each", "depth": "Far"},
                    {"do": "poly", "points": corners, "nearer": 30, "name": "All", "depth": "Far"}, view=view)
        far, each, all_ = (places(bpy.data.objects[name]) for name in ("Far", "Each", "All"))
        np.testing.assert_allclose(all_, each, atol=1e-6)
        pixel = _eyes.held(view).view.pixel_size(1.0)
        np.testing.assert_allclose(np.linalg.norm(all_ - far, axis=1), 30 * pixel, rtol=1e-3)
        self.assertTrue(math.isfinite(pixel))


if __name__ == "__main__":
    _ = unittest.main(argv=["-"])
