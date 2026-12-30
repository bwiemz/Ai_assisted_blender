# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# pyright: reportPrivateUsage=false, reportAttributeAccessIssue=false, reportOptionalMemberAccess=false
# pyright: reportArgumentType=false

"""
``agent.hand`` where it makes a game's picture: ground, rock, water, clouds and light; what things are made of; trims; and
figures that are posed.
"""

import importlib
import math
import unittest
import unittest.mock
from typing import Any, ClassVar, override

import bmesh
import bpy
import numpy as np
from agent import _eye, face_sdf, hand, hero, image, toon
from agent._links import components
from agent.hand import _bluff, _crag, _eyes, _finish, _lit, _rock, _water, _work
from agent.hand._picture import blurred
from agent.hand._relief import chipped
from agent.hand._sun import light_of
from agent.hand._work import CALM, CAST_ON, LAID_OUT, history
from mathutils import Vector
from mathutils.bvhtree import BVHTree

SIZE = 400


def empty() -> None:
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj)
    for group in (bpy.data.meshes, bpy.data.materials, bpy.data.images, bpy.data.armatures, bpy.data.worlds):
        for entry in list(group):
            group.remove(entry)
    for key in [key for key in dict(bpy.context.scene.items()) if key.startswith("agent_hand")]:
        del bpy.context.scene[key]
    bpy.context.scene.compositing_node_group = None
    history.clear()
    _eyes.forget()


def ball(name: str = "Ball", at: tuple[float, float, float] = (0.0, 0.0, 0.0), radius: float = 1.0) -> bpy.types.Object:
    bpy.ops.mesh.primitive_uv_sphere_add(segments=64, ring_count=32, radius=radius, location=at)
    obj = bpy.context.object
    assert obj is not None
    obj.name = name
    return obj


def plane(name: str = "Ground", size: float = 20.0, cuts: int = 80) -> bpy.types.Object:
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=cuts, y_subdivisions=cuts, size=size)
    obj = bpy.context.object
    assert obj is not None
    obj.name = name
    return obj


def places(obj: bpy.types.Object) -> Any:
    """The vertices in the world."""
    mesh = obj.data
    flat = np.empty(3 * len(mesh.vertices), dtype=np.float32)
    mesh.vertices.foreach_get("co", flat)
    matrix = np.array(obj.matrix_world)
    return flat.reshape(-1, 3) @ matrix[:3, :3].T + matrix[:3, 3]


def shown(told: dict[str, Any]) -> Any:
    """The picture of an answer, rows from the top."""
    return image.read(told["picture"], origin="TOP")


class Case(unittest.TestCase):
    @override
    def setUp(self) -> None:
        empty()

    def do(self, *steps: dict[str, Any], **options: Any) -> dict[str, Any]:
        options.setdefault("draw", False)
        return hand.do(list(steps), **options)

    def canvas(self, across: float = 4.0, view: str = "front", at: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> str:
        return str(hand.look(view=view, at=at, across=across, size=SIZE)["view"])

    def seen(self, view: str | None = None, mode: str = "LIT", **options: Any) -> Any:
        if view is not None:
            options["view"] = view
        return shown(hand.look(mode=mode, grid=False, **options))[..., :3]


class Lit(Case):
    """The step light and the mode LIT."""

    def test_the_sun_stands_where_it_is_put(self) -> None:
        _ = ball()
        view = self.canvas()
        for side, brighter in ((80, slice(260, 285)), (-80, slice(115, 140))):
            with self.subTest(side=side):
                told = self.do({"do": "light", "side": side, "height": 20}, view=view)["steps"][0]
                self.assertEqual(np.sign(told["sun"][0]), np.sign(side))
                seen = self.seen(view)
                darker = slice(400 - brighter.stop, 400 - brighter.start)
                self.assertGreater(seen[195:205, brighter].mean(), seen[195:205, darker].mean() + 0.1)

    def test_a_glowing_sky_parts_the_walls_in_the_shade(self) -> None:
        """With ``fill_colour`` a wall in the shade that faces the glow takes its colour, and one turned from it does not."""
        view = self.canvas(at=(0.0, 0.0, 0.0))
        _ = self.do({"do": "poly", "points": [[60, 100, -70], [200, 100, 70], [340, 100, -70]], "faces": "HULL", "foot": -1.0, "name": "Wedge", "colour": "#808080"},
                    {"do": "finish", "on": "Wedge", "kind": "ROCK", "edges": 0, "corners": 0},
                    {"do": "light", "side": 180, "height": 10, "shade": "#404a70", "fill": 0.8, "fill_side": -60}, view=view)

        def walls() -> tuple[Any, Any]:
            picture = self.seen(view)
            return picture[150:250, 110:160].mean(axis=(0, 1)), picture[150:250, 240:290].mean(axis=(0, 1))

        left, right = walls()
        self.assertGreater(float(left.mean()), float(right.mean()))
        _ = self.do({"do": "light", "fill_colour": "#ffb060"}, view=view)
        lit, unlit = walls()
        self.assertGreater(float(lit[0] / lit[2]), 1.25 * float(left[0] / left[2]))
        self.assertAlmostEqual(float(unlit[0] / unlit[2]), float(right[0] / right[2]), delta=0.12)
        self.assertGreater(float(lit.mean() / unlit.mean()), 1.15 * float(left.mean() / right.mean()))
        _ = self.do({"do": "light", "fill_colour": False}, view=view)
        np.testing.assert_allclose(np.stack(walls()), np.stack([left, right]), atol=1e-6)
        with self.assertRaisesRegex(ValueError, "fill_side"):
            _ = self.do({"do": "light", "fill_height": 20}, view=view)

    def test_a_thing_casts_a_shadow(self) -> None:
        _, _ = plane(size=10.0), ball(at=(0.0, 0.0, 1.5), radius=0.5)
        view = self.canvas(view="top", across=8.0)
        before = self.seen(view)[200, 240:330].mean(axis=-1)
        self.assertLess(np.ptp(before), 0.12)
        _ = self.do({"do": "light", "side": -90, "height": 45}, view=view)  # from the left: the shadow lies to the right
        row = self.seen(view)[200].mean(axis=-1)
        self.assertLess(row[270], row[370] - 0.15)
        self.assertAlmostEqual(row[30], row[370], delta=0.06)

    def test_a_thing_can_be_kept_from_casting_one(self) -> None:
        _, one, other = plane(size=10.0), ball(at=(0.0, 1.5, 1.5), radius=0.5), ball("Other", at=(0.0, -1.5, 1.5), radius=0.5)
        view = self.canvas(view="top", across=8.0)
        _ = self.do({"do": "light", "side": -90, "height": 45}, view=view)
        dark = self.seen(view)[[125, 275], 270].mean(axis=-1)  # beside each of them
        _ = self.do({"do": "light", "shadowless": "Ball"}, view=view)
        self.assertEqual((one.visible_shadow, other.visible_shadow), (False, True))
        seen = self.seen(view)[[125, 275], 270].mean(axis=-1)
        self.assertGreater(seen[0], dark[0] + 0.15)
        self.assertAlmostEqual(seen[1], dark[1], places=4)
        # Another list takes the place of the first; what the file itself keeps from casting one stays so.
        _ = self.do({"do": "light", "shadowless": ["Oth*"]}, view=view)
        self.assertEqual((one.visible_shadow, other.visible_shadow), (True, False))
        _ = hand.undo()
        self.assertEqual((one.visible_shadow, other.visible_shadow), (False, True))
        other.visible_shadow = False
        _ = self.do({"do": "light", "shadowless": []}, view=view)
        self.assertEqual((one.visible_shadow, other.visible_shadow), (True, False))
        with self.assertRaisesRegex(ValueError, "Bal"):
            _ = self.do({"do": "light", "shadowless": ["Bal"]}, view=view)

    def test_little_of_a_shadow_shows_on_cloth(self) -> None:
        """A costume is shaded by its own form, not by what hangs before it; stone takes every shadow."""
        _, _ = plane(size=10.0, cuts=8), ball(at=(0.0, 0.0, 1.5), radius=0.5)
        view = self.canvas(view="top", across=8.0)
        _ = self.do({"do": "light", "side": -90, "height": 45}, view=view)
        depth = {}
        for name, how in (("stone", {"kind": "ROCK"}), ("cloth", {"kind": "CLOTH"}), ("asked", {"kind": "CLOTH", "cast_on": 1})):
            _ = self.do({"do": "finish", "on": "Ground", "corners": 0, "edges": 0, **how}, view=view)
            row = self.seen(view)[200].mean(axis=-1)
            depth[name] = 1.0 - float(row[270] / row[370])
            _ = hand.undo()
            self.assertNotIn("agent_hand_cast_on", bpy.data.objects["Ground"])
        self.assertGreater(depth["stone"], 0.25)
        self.assertLess(depth["cloth"], 0.5 * depth["asked"])
        self.assertGreater(depth["asked"], 0.1)

    def test_clouds_cast_shadows_on_the_land(self) -> None:
        _ = plane(size=10.0)
        view = self.canvas(view="top", across=8.0)
        _ = self.do({"do": "light", "side": -40, "height": 45}, view=view)
        clear = self.seen(view).mean(axis=-1)
        told = self.do({"do": "light", "clouds": 0.5, "cloud_size": 3, "cloud_seed": 2}, view=view)["steps"][0]
        self.assertEqual(told["clouds"], 0.5)
        clouded = self.seen(view).mean(axis=-1)
        dark = clouded < clear - 0.05
        self.assertGreater(float(dark.mean()), 0.15)
        self.assertLess(float(dark.mean()), 0.85)
        self.assertLess(float(np.abs(clouded - clear)[~dark].mean()), 0.02)
        for much, deeper in ((1, True), (0.3, False)):
            _ = self.do({"do": "light", "cloud_dark": much}, view=view)
            change = float((self.seen(view).mean(axis=-1) - clouded)[dark].mean())
            self.assertGreater(-change if deeper else change, 0.02, much)
        _ = self.do({"do": "light", "clouds": 0}, view=view)
        np.testing.assert_allclose(self.seen(view).mean(axis=-1), clear, atol=1e-3)

    def test_the_shadows_of_clouds_lie_where_they_are_wanted(self) -> None:
        _ = plane(size=10.0)
        view = self.canvas(view="top", across=8.0)
        _ = self.do({"do": "light", "side": -40, "height": 45}, view=view)
        clear = self.seen(view).mean(axis=-1)
        sunny, shady = [[100, 100, 100], [300, 300, 60]], [[300, 100, 100], [100, 300, 60]]

        def shadow() -> Any:
            return self.seen(view).mean(axis=-1) < clear - 0.05

        for seed in range(3):
            _ = self.do({"do": "light", "clouds": 0.5, "cloud_size": 3, "cloud_seed": seed, "sunlit": sunny, "shaded": shady}, view=view)
            dark = shadow()
            for spots, wanted in ((sunny, 0.0), (shady, 1.0)):
                for x, y, wide in spots:
                    r = round(0.35 * wide)
                    self.assertEqual(float(dark[y - r:y + r, x - r:x + r].mean()), wanted, (seed, x, y))
        _ = self.do({"do": "light", "clouds": 0}, view=view)  # one cloud alone, where it was asked for
        dark = shadow()
        self.assertTrue(dark[100, 300] and dark[300, 100])
        self.assertLess(float(dark.mean()), 0.35)
        _ = self.do({"do": "light", "sunlit": [], "shaded": []}, view=view)
        self.assertFalse(shadow().any())
        with self.assertRaisesRegex(ValueError, "sunlit must be a list of places"):
            _ = self.do({"do": "light", "sunlit": [100, 100]}, view=view)

    def test_the_shadows_of_clouds_can_be_drawn_out_from_the_sun(self) -> None:
        _ = plane(size=10.0)
        view = self.canvas(view="top", across=8.0)
        _ = self.do({"do": "light", "side": 160, "height": 45}, view=view)
        clear = self.seen(view).mean(axis=-1)
        long: list[float] = []
        for much in (1, 5):
            _ = self.do({"do": "light", "shaded": [[200, 200, 60, much]]}, view=view)
            rows, columns = np.nonzero(self.seen(view).mean(axis=-1) < clear - 0.05)
            self.assertGreater(len(rows), 300)
            spread, axes = np.linalg.eigh(np.cov(np.stack([columns, -rows])))
            long.append(float(math.sqrt(spread[1] / spread[0])))
        toward = np.array(light_of(bpy.context.scene).toward)[:2]
        self.assertLess(long[0], 1.6, long)
        self.assertGreater(long[1], 2.5, long)
        self.assertGreater(abs(float(axes[:, 1] @ toward)) / float(np.linalg.norm(toward)), 0.97)  # away from the sun, not across
        with self.assertRaisesRegex(ValueError, r"shaded\[0\], how long"):
            _ = self.do({"do": "light", "shaded": [[200, 200, 60, 0.5]]}, view=view)

    def test_a_coarse_form_is_not_torn_by_its_own_shadow(self) -> None:
        """Its flat faces lie in the shadow of one another; the round form they stand for does not."""
        from agent._eye import see
        from agent.hand._lit import _on_the_curve
        bpy.ops.mesh.primitive_uv_sphere_add(segments=12, ring_count=8, radius=1.0)
        bpy.ops.object.shade_smooth()
        sight = see(hand._eyes.held(self.canvas()).view)
        rows, columns = np.nonzero(sight.part >= 0)
        part, _face, spots, _normals = sight.at(rows, columns)
        out = _on_the_curve(sight, rows, columns, part, spots, np.zeros(len(rows), dtype=np.bool_))
        before, after = (np.linalg.norm(entry, axis=1) for entry in (spots, out))
        self.assertGreater(float((after - before).min()), -1e-6)
        self.assertLess(float(np.abs(after - 1.0).mean()), 0.4 * float(np.abs(before - 1.0).mean()))

    def test_the_border_of_a_shadow_is_drawn_in_one_line(self) -> None:
        """Teeth finer than the brush are not in it, and it stays where it is."""
        from agent.hand._lit import _drawn
        count = 240
        depth = np.full((count, count), 1.0, dtype=np.float32)  # how high what the sun sees first is, over a ground at 1
        for row in range(count):
            depth[row, :110 + 20 * (row // 6 % 2)] = 5.0
        y, x = (entry.ravel().astype(np.float32) for entry in np.mgrid[60:180, 60:180])
        level = np.zeros((len(x), 2), dtype=np.float32)
        fine = _drawn(depth, x, y, np.ones(len(x), dtype=np.float32), np.full(len(x), 1.5, dtype=np.float32), level, 0.01).reshape(120, 120)
        broad = _drawn(depth, x, y, np.ones(len(x), dtype=np.float32), np.full(len(x), 24.0, dtype=np.float32), level, 0.01).reshape(120, 120)
        border = {name: 180.0 - lit.sum(axis=1) for name, lit in (("fine", fine), ("broad", broad))}
        self.assertGreater(float(np.ptp(border["fine"])), 12.0)
        self.assertLess(float(np.ptp(border["broad"])), 6.0)
        self.assertAlmostEqual(float(border["broad"].mean()), float(border["fine"].mean()), delta=4.0)

    def test_air_takes_what_is_far(self) -> None:
        _, _ = ball("Near", at=(-1.5, 10.0, 0.0)), ball("Far", at=(30.0, 200.0, 0.0), radius=20.0)
        for name in ("Near", "Far"):
            _ = self.do({"do": "paint", "all": True, "on": name, "colour": "#402010"}, view=self.canvas())
        eye = {"stand": (0, 0, 0), "toward": (0, 10, 0), "lens": 35, "size": SIZE}
        view = str(hand.look(**eye)["view"])
        _ = self.do({"do": "sky", "colours": ["#ffffff", "#80a0ff"], "texture": 512}, {"do": "light", "side": 20, "height": 30, "glow": 0}, view=view)
        clear = self.seen(view)
        told = self.do({"do": "light", "haze": 100, "haze_colour": "#c0d0ff"}, view=view)
        self.assertEqual(told["steps"][0]["haze"], 100)
        hazy = self.seen(view)
        near = hand._eyes.held(view).view.project(np.array([[-1.5, 9.0, 0.0], [30.0, 180.0, 0.0]]))[0].astype(int)
        change = [float(np.abs(hazy[y - 3:y + 3, x - 3:x + 3] - clear[y - 3:y + 3, x - 3:x + 3]).mean()) for x, y in near]
        self.assertGreater(change[1], 4 * change[0])
        self.assertGreater(hazy[near[1][1], near[1][0], 2], 0.5)

    def test_what_is_left_out_stays(self) -> None:
        view = self.canvas()
        _ = self.do({"do": "light", "side": 30, "height": 20, "glow": 0.7, "vivid": 0.3}, view=view)
        first = self.do({"do": "light", "colour": "#ffd0a0"}, view=view)["steps"][0]
        self.assertEqual((first["glow"], first["vivid"]), (0.7, 0.3))
        sun = first["sun"]
        self.assertEqual(self.do({"do": "light", "haze": 0}, view=view)["steps"][0]["sun"], sun)

    def test_it_is_in_the_file_and_goes_again(self) -> None:
        scene = bpy.context.scene
        before = scene.view_settings.view_transform, scene.world, len(bpy.data.lights)
        view = self.canvas()
        told = self.do({"do": "light", "side": 30, "height": 20, "glow": 0.5}, view=view)["steps"][0]
        suns = [obj for obj in scene.objects if obj.type == 'LIGHT']
        self.assertEqual(len(suns), 1)
        bpy.context.view_layer.update()
        toward = np.array(suns[0].matrix_world)[:3, 2]
        np.testing.assert_allclose(toward, told["sun"], atol=0.01)
        self.assertIsNotNone(scene.compositing_node_group)
        _ = self.do({"do": "light", "off": True}, view=view)
        self.assertEqual((scene.view_settings.view_transform, len(bpy.data.lights)), (before[0], before[2]))
        self.assertIsNone(scene.compositing_node_group)
        _ = hand.undo(2)
        self.assertEqual((scene.view_settings.view_transform, scene.world, len(bpy.data.lights)), before)
        with self.assertRaisesRegex(ValueError, "no light"):
            _ = self.do({"do": "light", "off": True}, view=view)

    def test_wrong_words(self) -> None:
        view = self.canvas()
        for step, words in (({"at": [10, 10]}, "perspective"), ({"at": [10, 10], "side": 5}, "side"), ({"vivid": 2}, "vivid"), ({"haze": -1}, "haze")):
            with self.subTest(step=step), self.assertRaisesRegex(ValueError, words):
                _ = self.do({"do": "light", **step}, view=view)


    def valley(self, *steps: dict[str, Any]) -> str:
        """A wide flat land under a sky, a tall post on it, and a sun low behind the post."""
        _ = plane(size=2000.0, cuts=8)
        _ = ball("Post", at=(0.0, 60.0, 10.0), radius=8.0)
        view = str(hand.look(stand=(0, 0, 12), toward=(0, 60, 10), lens=35, size=(SIZE, SIZE))["view"])
        _ = self.do({"do": "sky", "colours": ["#ffe0b0", "#80a0d0"], "texture": 512}, {"do": "paint", "all": True, "on": ["Post", "Ground"], "colour": "#506040"},
                    {"do": "light", "at": [200, 170], "colour": "#ffd9a0", "glow": 0}, *steps, view=view)
        return view

    def test_mist_lies_in_the_low_places(self) -> None:
        view = self.valley()
        before = self.seen(view)
        with self.assertRaisesRegex(ValueError, "level"):
            _ = self.do({"do": "mist"}, view=view)
        with self.assertRaisesRegex(ValueError, "sky"):
            _ = self.do({"do": "mist", "at": [20, 20]}, view=view)
        told = self.do({"do": "mist", "level": 1, "fade": 1, "half": 40, "patches": 0, "colour": "#ff00ff"}, view=view)["steps"][0]
        self.assertEqual((told["mist"], told["level"]), ("Mist", 1.0))
        misty = self.seen(view)
        far, near = misty[232:240, 20:60].reshape(-1, 3).mean(axis=0), misty[380:396, 20:60].reshape(-1, 3).mean(axis=0)
        self.assertGreater(far[2] - far[1], 0.25, far)  # thick far off, thin close by
        self.assertLess(near[2] - near[1], 0.6 * (far[2] - far[1]), near)
        np.testing.assert_allclose(misty[150:180, 190:210], before[150:180, 190:210], atol=0.02)  # the post stands out of it
        np.testing.assert_allclose(misty[:60], before[:60], atol=0.02)
        # A change of one thing leaves the rest; a second one lies beside it; each goes by its name.
        _ = self.do({"do": "mist", "half": 4000}, view=view)
        thin = self.seen(view)[232:240, 20:60].reshape(-1, 3).mean(axis=0)
        self.assertLess(thin[2] - thin[1], 0.6 * (far[2] - far[1]))
        _ = self.do({"do": "mist", "level": 1, "name": "Other"}, {"do": "mist", "off": True}, view=view)
        with self.assertRaisesRegex(ValueError, "there are Other"):
            _ = self.do({"do": "mist", "off": True}, view=view)
        _ = self.do({"do": "mist", "off": True, "name": "Other"}, view=view)
        np.testing.assert_allclose(self.seen(view), before, atol=1e-6)

    def test_banks_of_mist_leave_clear_air_between(self) -> None:
        view = self.valley()
        before = self.seen(view)
        spread = []
        for patches in (0, 1):
            _ = self.do({"do": "mist", "level": 2, "half": 150, "patches": patches, "size": 60, "colour": "#ffffff"}, view=view)
            row = (self.seen(view) - before)[260:300].mean(axis=(0, 2))
            spread.append(float(row.std()))
        self.assertGreater(spread[1], 3.0 * spread[0], spread)

    def test_a_sun_behind_a_thing_edges_it_with_light(self) -> None:
        """On the side towards the sun only, and neither its middle nor the land."""
        view = self.valley({"do": "light", "at": [200, 100]})  # above the post, which reaches up to a height of 148
        dull = self.seen(view)
        _ = self.do({"do": "light", "rim": 1}, view=view)
        change = (self.seen(view) - dull).mean(axis=2)
        self.assertGreater(float(change[145:154, 200].max()), 0.05)
        self.assertGreater(float(change[165:168, 150:170].max()), 0.05)
        for part in (change[175:245, 185:215], change[244:256, 190:210], change[300:], change[:130]):
            self.assertLess(float(np.abs(part).max()), 0.01)

    def test_a_thing_close_behind_hides_the_sun_from_an_edge(self) -> None:
        """A line of light is for what stands against the sky: round every slab of a cliff it parts them like tiles. What is worn keeps its lines."""
        shares = []
        for made in ("ROCK", "CLOTH"):
            line = []
            for behind in (0.6, 9.0):
                empty()
                for name, at, size in (("Slab", (0.0, 0.0, 0.0), (1.0, 0.2, 1.0)), ("Wall", (0.0, behind, 0.0), (9.0, 0.2, 9.0))):
                    bpy.ops.mesh.primitive_cube_add(size=1.0, location=at)
                    bpy.context.object.name, bpy.context.object.scale = name, size
                bpy.context.view_layer.update()
                view = hand.look(stand=(0, -6, 0), toward=(0, 0, 0), size=(SIZE, SIZE), grid=False)["view"]
                _ = self.do({"do": "finish", "on": "Slab", "kind": made}, {"do": "light", "side": 160, "height": 25, "rim": 0}, view=view)
                dull = self.seen(view)
                _ = self.do({"do": "light", "rim": 1}, view=view)
                line.append(float((self.seen(view) - dull)[140:165, 180:220].max()))  # the top edge of the slab
            shares.append(line[0] / line[1])
        self.assertLess(shares[0], 0.35, shares)
        self.assertGreater(shares[1], 0.7, shares)

    def test_an_edge_of_light_can_be_a_band(self) -> None:
        """As wide as told on what is worn; on what is far off and is not, no wider than suits its size, or it is an outline."""
        wide = {}
        for made, far in (("CLOTH", 8.0), ("ROCK", 8.0), ("ROCK", 80.0)):
            empty()
            bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.0, 0.0))
            bpy.context.object.name, bpy.context.object.scale = "Slab", (6.0, 0.5, 6.0)
            bpy.context.view_layer.update()
            view = hand.look(stand=(0, -far, 0), toward=(0, 0, 0), lens=35, size=(SIZE, SIZE), grid=False)["view"]
            _ = self.do({"do": "finish", "on": "Slab", "kind": made}, {"do": "light", "side": 180, "height": 25, "rim": 0}, view=view)
            dull = self.seen(view)
            for much in (1, 6):
                _ = self.do({"do": "light", "rim": 1, "rim_width": much}, view=view)
                wide[made, far, much] = int(((self.seen(view) - dull)[:, 195:205].mean(axis=(1, 2)) > 0.02).sum())
        # A scene made before there were bands keeps its line.
        lines = []
        for told in ({}, {"rim_width": 1, "bind": 0, "cloud_dark": 0.8}):
            _ = self.do({"do": "light", "off": True}, {"do": "light", "side": 180, "height": 25, "rim": 1, **told}, view=view)
            lines.append(self.seen(view))
        np.testing.assert_array_equal(lines[0], lines[1])
        self.assertGreater(wide["CLOTH", 8.0, 6], 2 * wide["CLOTH", 8.0, 1], wide)
        self.assertGreater(wide["ROCK", 8.0, 6], wide["ROCK", 8.0, 1], wide)
        self.assertLessEqual(wide["ROCK", 80.0, 6], wide["ROCK", 80.0, 1] + 1, wide)
        with self.assertRaisesRegex(ValueError, "rim_width"):
            _ = self.do({"do": "light", "rim_width": 9})

    def test_a_band_of_light_is_not_as_wide_all_along(self) -> None:
        """Broad where it bulges, thin between: a band of one width round a cliff is an outline."""
        swells = {}
        for made in ("ROCK", "CLOTH"):
            empty()
            bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.0, 0.0))
            bpy.context.object.name, bpy.context.object.scale = "Slab", (6.0, 0.5, 6.0)
            bpy.context.view_layer.update()
            view = hand.look(stand=(0, -8, 0), toward=(0, 0, 0), lens=35, size=(SIZE, SIZE), grid=False)["view"]
            _ = self.do({"do": "finish", "on": "Slab", "kind": made}, {"do": "light", "side": 180, "height": 25, "rim": 0}, view=view)
            dull = self.seen(view)
            _ = self.do({"do": "light", "rim": 1, "rim_width": 6}, view=view)
            much = (self.seen(view) - dull)[:200, 80:320].mean(axis=-1).clip(0.0).sum(axis=0).reshape(-1, 12).mean(axis=1)
            # Towards the sun it swells and then thins again: 1 for once, more for more often.
            swells[made] = float(np.abs(np.diff(much)).sum() / (2.0 * much.max()))
        self.assertLess(swells["CLOTH"], 1.05, swells)
        self.assertGreater(swells["ROCK"], 1.3, swells)

    def test_a_figure_can_stand_in_the_shade_of_its_scene(self) -> None:
        """A toon look has a shade of its own, which knows of no scene: before a low sun it stands there as if cut out."""
        obj = ball()
        _ = toon.setup(obj, base_color=(0.8, 0.8, 0.8, 1.0))
        view = self.canvas()
        middle = (slice(190, 211), slice(190, 211))

        def looked(**light: Any) -> Any:
            _ = self.do({"do": "light", "glow": 0, **light}, view=view)
            return self.seen(view)[middle].reshape(-1, 3).mean(axis=0)

        own = looked(side=180, height=10, shade="#40528c")
        half, whole = looked(bind=0.5), looked(bind=1)
        self.assertLess(float(half.mean()), 0.92 * float(own.mean()))
        self.assertLess(float(whole.mean()), 0.92 * float(half.mean()))
        self.assertGreater(float(whole[2] / whole[0]), float(own[2] / own[0]))  # cooler, and still not blue paint
        self.assertLess(float(whole[2] / whole[0]), 2.0 * float(own[2] / own[0]))
        # The sun side has none of it. Under a common shade it is deeper all the same, by no more than a third of its light.
        np.testing.assert_allclose(looked(side=0, height=10, bind=1), looked(bind=0), atol=0.02)
        plain = tuple(_lit.Light().shade)
        deeper = looked(side=180, height=10, shade=plain, bind=1) / looked(bind=0)
        self.assertLess(float(deeper.max()), 0.92)
        self.assertGreater(float(deeper.min()), 0.7)
        with self.assertRaisesRegex(ValueError, "bind"):
            _ = self.do({"do": "light", "bind": 2}, view=view)

    def test_a_figure_stands_deeper_in_the_shade_than_a_rock(self) -> None:
        """A back turned to us before a low sun that is as light as the stone round it glows of itself."""
        obj = ball()
        _ = toon.setup(obj, base_color=(0.6, 0.6, 0.6, 1.0))
        view = self.canvas()
        left: dict[str, float] = {}
        for kind in ("CLOTH", "ROCK"):
            _ = self.do({"do": "finish", "on": obj.name, "kind": kind}, {"do": "light", "side": 180, "height": 10, "glow": 0, "bind": 0}, view=view)
            before = float(self.seen(view)[190:211, 190:211].mean())
            _ = self.do({"do": "light", "bind": 1}, view=view)
            left[kind] = float(self.seen(view)[190:211, 190:211].mean()) / before
        self.assertLess(left["CLOTH"], 0.92 * left["ROCK"], left)
        self.assertGreater(left["CLOTH"], 0.5, left)

    def test_white_cloth_has_an_edge_of_gold(self) -> None:
        """Light laid over a white sleeve is white: bound into its scene, the sun's colour takes the place of what is there."""
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.0, 0.0))
        slab = bpy.context.object
        slab.name, slab.scale = "Slab", (6.0, 0.5, 6.0)
        bpy.context.view_layer.update()
        _ = toon.setup(slab, base_color=(0.9, 0.9, 0.95, 1.0))
        view = hand.look(stand=(0, -8, 0), toward=(0, 0, 0), lens=35, size=(SIZE, SIZE), grid=False)["view"]
        _ = self.do({"do": "finish", "on": "Slab", "kind": "CLOTH"}, {"do": "light", "side": 180, "height": 25, "colour": "#ffd9a0", "glow": 0}, view=view)
        hue = []
        for bind in (0, 1):
            _ = self.do({"do": "light", "rim": 0, "bind": bind}, view=view)
            dull = self.seen(view)
            _ = self.do({"do": "light", "rim": 2, "rim_width": 3}, view=view)
            seen = self.seen(view)
            edge = np.abs(seen - dull).sum(axis=2) > 0.2
            self.assertGreater(int(edge.sum()), 30)
            hue.append(float((seen[edge][:, 0] / seen[edge][:, 2]).mean()))
        self.assertGreater(hue[1], 1.1 * hue[0], hue)

    def test_the_ground_is_darkest_under_a_foot(self) -> None:
        """What a figure stands on is dark round its feet, in the shade too, a share of the figure's height wide; a stone does without."""
        shade = {}
        for kind in ("CLOTH", "ROCK"):
            empty()
            bpy.ops.mesh.primitive_plane_add(size=8.0, location=(0.0, 0.0, 0.0))
            bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.0, 0.9))
            post = bpy.context.object
            post.name, post.scale = "Post", (0.3, 0.3, 1.8)
            bpy.context.view_layer.update()
            _ = toon.setup(post, base_color=(0.5, 0.5, 0.5, 1.0))
            view = hand.look(stand=(0, -4, 2), toward=(0, 0, 0.6), size=(SIZE, SIZE), grid=False)["view"]
            _ = self.do({"do": "finish", "on": "Post", "kind": kind}, {"do": "light", "side": 180, "height": 20, "glow": 0, "bind": 0}, view=view)
            before = self.seen(view)
            _ = self.do({"do": "light", "bind": 1}, view=view)
            change = self.seen(view).mean(axis=2) / np.maximum(before.mean(axis=2), 1e-6)
            pixel = hand._eyes.held(view).view.project(np.array([[0.0, -0.15 - away, 0.0] for away in (0.03, 0.6)]))[0].astype(int)
            shade[kind] = [float(change[y, x - 4:x + 5].mean()) for x, y in pixel]
        self.assertLess(shade["CLOTH"][0], 0.93, shade)
        self.assertGreater(shade["CLOTH"][1], 0.99, shade)
        self.assertGreater(min(shade["ROCK"]), 0.99, shade)

    def test_the_shade_of_a_crown_has_a_light_and_a_dark_side(self) -> None:
        """With the sun behind it, a crown is lighter and warmer above than beneath, and not a dark middle in a bright outline."""
        _ = ball()
        view = self.canvas()
        _ = self.do({"do": "poly", "points": [[200, 40], [212, 25], [200, 10], [188, 25]], "name": "Leaf"}, view=view)
        _ = self.do({"do": "paint", "on": "Ball", "all": True, "colour": "#4f8a3c"},
                    {"do": "coat", "what": "Leaf", "on": "Ball", "count": 900, "tilt": 0.1, "sheer": 0.2, "under": True, "vary": 0, "name": "Leaves"},
                    {"do": "remove", "on": "Leaf"}, {"do": "light", "side": 180, "height": 5}, view=view)
        picture = self.seen(view)
        above, beneath = picture[125:145, 180:220].reshape(-1, 3).mean(axis=0), picture[255:275, 180:220].reshape(-1, 3).mean(axis=0)
        self.assertGreater(float(above.mean()), 1.5 * float(beneath.mean()))
        self.assertGreater(float(above[0] / above[2]), 1.05 * float(beneath[0] / beneath[2]))
        self.assertGreater(float(beneath[1]), 0.06)  # and not black

    def test_the_sun_shines_through_what_grows(self) -> None:
        """With the sun behind a crown its rim glows and its middle does not, as deep as is told, also once it is one with its trunk."""
        seen = []
        for deep in (0.0, 0.8, 1.4):
            empty()
            _ = ball()
            view = self.canvas()
            _ = self.do({"do": "poly", "points": [[200, 40], [212, 25], [200, 10], [188, 25]], "name": "Leaf"}, view=view)
            _ = self.do({"do": "paint", "on": "Ball", "all": True, "colour": "#4f8a3c"}, {"do": "coat", "what": "Leaf", "on": "Ball", "count": 900, "tilt": 0.1, "sheer": deep, "name": "Leaves"},
                        {"do": "remove", "on": "Leaf"}, {"do": "merge", "op": "JOIN", "on": "Ball", "with": "Leaves"}, {"do": "light", "side": 180, "height": 5}, view=view)
            self.assertEqual(_work.SHEER in bpy.data.objects["Ball"].data.attributes, deep > 0.0)
            seen.append(self.seen(view))
        # From its side to its middle, half way up, where its shade is neither the light one above nor the dark one beneath.
        glow = []
        for picture in seen:
            row = picture[185:215, 101:200, 1].mean(axis=0)
            glow.append(int((row > 1.3 * float(row[-20:].mean())).sum()))
        self.assertLess(glow[0], 2, glow)
        self.assertGreater(glow[1], 1, glow)
        self.assertGreater(glow[2], 2.5 * glow[1], glow)
        self.assertLess(glow[2], 50, glow)
        with self.assertRaisesRegex(ValueError, "sheer"):
            _ = self.do({"do": "poly", "points": [[200, 40], [212, 25], [200, 10], [188, 25]], "name": "Leaf"}, {"do": "coat", "what": "Leaf", "on": "Ball", "sheer": -1})

    def test_a_crown_is_leaves_all_through(self) -> None:
        """What shows between the leaves of a crown lets the sun in as they do: left as it is, it is black flecks in what glows."""
        dark = []
        for under in (False, True):
            empty()
            _ = ball()
            view = self.canvas()
            _ = self.do({"do": "poly", "points": [[200, 40], [212, 25], [200, 10], [188, 25]], "name": "Leaf"}, view=view)
            _ = self.do({"do": "paint", "on": "Ball", "all": True, "colour": "#4f8a3c"},
                        {"do": "coat", "what": "Leaf", "on": "Ball", "count": 500, "tilt": 0.1, "sheer": 0.8, "under": under, "name": "Leaves"},
                        {"do": "light", "side": 125, "height": 20}, view=view)
            self.assertEqual(_work.SHEER in bpy.data.objects["Ball"].data.attributes, under)
            sunny = self.seen(view)[120:280, 215:275, 1]
            about = np.lib.stride_tricks.sliding_window_view(np.pad(sunny, 7, mode="edge"), (15, 15))
            dark.append(float((sunny < 0.7 * np.median(about, axis=(2, 3))).mean()))  # than what is round it: a fleck, and no shade
        self.assertGreater(dark[0], 0.04, dark)
        self.assertLess(dark[1], 0.1 * dark[0], dark)
        with self.assertRaisesRegex(ValueError, "under"):
            _ = self.do({"do": "coat", "what": "Leaves", "on": "Ball", "under": True})

    def test_the_shade_of_leaves_lies_in_masses(self) -> None:
        """Leaves that stand off a crown shade it together, and not each the next: that would be a speckle."""
        _ = ball()
        view = self.canvas()
        _ = self.do({"do": "poly", "points": [[200, 40], [212, 25], [200, 10], [188, 25]], "name": "Leaf"}, view=view)
        _ = self.do({"do": "paint", "on": "Ball", "all": True, "colour": "#4f8a3c"},
                    {"do": "coat", "what": "Leaf", "on": "Ball", "count": 900, "tilt": 0.6, "sheer": 0.4, "under": True, "name": "Leaves"},
                    {"do": "remove", "on": "Leaf"}, {"do": "light", "side": 35, "height": 45}, view=view)
        sunny = self.seen(view)[130:200, 200:270].mean(axis=2)
        self.assertLess(float(np.abs(np.diff(sunny, axis=1)).mean()) / float(sunny.mean()), 0.05)

    def test_what_stands_in_grass_shades_it_from_its_foot(self) -> None:
        """Leaves take of the sun as they lie deeper over a place, but a post is no leaf: its shadow is whole, and begins where it stands."""
        ground = plane(size=6.0)
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.5, 0.5))
        post = bpy.context.object
        assert post is not None
        post.name, post.scale = "Post", (0.4, 0.05, 1.0)
        view = str(hand.look(stand=(0, -5, 3.0), toward=(0, 0, 0.0), lens=35, size=SIZE)["view"])
        blade = str(hand.look(view="front", at=(90, 0, 0.1), across=0.4, size=SIZE)["view"])
        _ = self.do({"do": "poly", "points": [[190, 200], [210, 200], [200, 60]], "name": "Blade"}, view=blade)
        _ = self.do({"do": "paint", "on": "Ground", "all": True, "colour": "#4f8a3c"},
                    {"do": "coat", "what": "Blade", "on": "Ground", "count": 9000, "size": [0.6, 0.9], "tilt": 1, "toward": "UP", "turn": 180, "vary": 0,
                     "shade": 1, "sheer": 0.8, "under": True, "through": True, "area": [[0, 90], [400, 90], [400, 225], [0, 225]], "name": "Grass"},
                    {"do": "remove", "on": "Blade"}, {"do": "light", "side": 180, "height": 40, "glow": 0, "haze": 0}, view=view)
        self.assertIn(_work.GROWN, ground.data)
        eye = _eyes.held(view).view
        picture = self.seen(view)[..., 1]

        def around(x: float, y: float) -> float:
            across, down = (int(v) for v in eye.project(np.array([[x, y, 0.05]]))[0][0])
            return float(picture[down - 3:down + 4, across - 5:across + 6].mean())

        for y in (0.32, 0.0):  # a hand's breadth before it, and further
            self.assertLess(around(0.0, y), 0.8 * around(1.2, y), y)

    def test_what_is_smallest_is_left_out_first(self) -> None:
        """When there is more than can be drawn, the ground under everything stays, though its middle is far off, and it keeps its shadows."""
        ground = plane("Ground", 400.0, 60)
        ground.location.y = 150.0
        for k in range(12):
            _ = ball(f"Ball{k}", (-3.3 + 0.6 * k, 2.0, 0.25), 0.25)
        great = ball("Great", (2.0, 12.0, 2.0), 2.0)
        bpy.context.view_layer.update()
        counts = [sum(len(polygon.vertices) - 2 for polygon in obj.data.polygons) for obj in (ground, great)]
        view = hand.look(stand=(0, -6, 3), toward=(0, 4, 0.5), size=(SIZE, SIZE), grid=False)["view"]
        whole = self.seen(view)
        with unittest.mock.patch.object(_eye, "_MOST_TRIANGLES", sum(counts) + 4 * counts[1]):
            told = hand.look(view=view, mode="LIT", grid=False)
        self.assertTrue(any("8 things, the smallest here, were left out" in note for note in told["notes"]), told["notes"])
        held = shown(told)[..., :3]
        beside = (slice(300, 390), slice(20, 380))  # the ground before the balls
        self.assertLess(float(np.abs(held[beside] - whole[beside]).max()), 0.02)
        with unittest.mock.patch.object(_eye, "_MOST_TRIANGLES", sum(counts)):
            axes = np.array(((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)))
            high = _eye.shadow_maps([(axes, np.array((0.0, 6.0, 0.0)), 9.0)], 90)[0]
        self.assertTrue(np.isfinite(high).all())  # the ground is there
        self.assertAlmostEqual(float(high.max()), 4.0, delta=0.05)  # and so is the great one

    def test_a_fill_light_parts_the_planes_of_stone_in_the_shade(self) -> None:
        """Stone most, what grows by halves, and what a figure wears not at all; and only what lies in the shade."""
        steps = []
        for kind in ("ROCK", None, "CLOTH"):
            empty()
            _ = ball()
            view = self.canvas()
            if kind is not None:
                _ = self.do({"do": "finish", "on": "Ball", "kind": kind, "corners": 0, "edges": 0}, view=view)
            _ = self.do({"do": "light", "side": 180, "height": 5, "shade": "#8080a0"}, view=view)  # from behind it
            before = self.seen(view).mean(axis=2)
            _ = self.do({"do": "light", "fill": 1, "fill_side": -90}, view=view)
            after = self.seen(view).mean(axis=2)
            steps.append(float((after - before)[190:210, 130:150].mean() - (after - before)[190:210, 250:270].mean()))
            np.testing.assert_allclose(after[:40], before[:40], atol=1e-6)
            _ = self.do({"do": "light", "fill": 0}, view=view)
            np.testing.assert_allclose(self.seen(view).mean(axis=2), before, atol=1e-6)
        self.assertGreater(steps[0], 0.12, steps)
        self.assertTrue(0.3 * steps[0] < steps[1] < 0.8 * steps[0], steps)
        self.assertAlmostEqual(steps[2], 0.0, places=4)

    def test_mist_begins_as_far_off_as_it_is_told(self) -> None:
        view = self.valley({"do": "mist", "level": 2, "half": 60, "patches": 0, "colour": "#ff00ff"})
        thick = self.seen(view)
        _ = self.do({"do": "mist", "clear": 60}, view=view)
        clear = self.seen(view)
        purple = [[float((seen[rows, 20:60, 2] - seen[rows, 20:60, 1]).mean()) for rows in (slice(216, 224), slice(330, 350))] for seen in (thick, clear)]
        self.assertLess(purple[1][1], 0.1 * purple[0][1] + 0.01, purple)  # some thirty metres off
        self.assertGreater(purple[1][0], 0.6 * purple[0][0], purple)

    def test_light_streams_from_a_sun_in_the_picture(self) -> None:
        view = self.valley({"do": "light", "haze": 200})
        still = self.seen(view)
        _ = self.do({"do": "light", "beams": 1}, view=view)
        change = (self.seen(view) - still).mean(axis=2)
        self.assertGreaterEqual(float(change.min()), -0.01)  # light is only added
        self.assertGreater(float(change[90:240, 100:300].max()), 0.02)
        for step in ({"beams": 1.2}, {"rim": -1}):
            with self.subTest(step=step), self.assertRaisesRegex(ValueError, next(iter(step))):
                _ = self.do({"do": "light", **step}, view=view)


class Ground(Case):
    """Land, rock, water, falls and clouds."""

    def test_land_goes_up_and_down_where_it_is_told(self) -> None:
        obj = plane()
        view = self.canvas(across=20.0, view="top")
        square = [[100, 100], [300, 100], [300, 300], [100, 300]]
        told = self.do({"do": "land", "area": square, "by": -2, "soft": 20, "on": "Ground"}, view=view)["steps"][0]
        self.assertAlmostEqual(told["height"][0], -2.0, delta=0.02)
        here = places(obj)
        inside, outside = np.abs(here[:, :2]).max(axis=1) < 3.5, np.abs(here[:, :2]).max(axis=1) > 6.5
        np.testing.assert_allclose(here[inside, 2], -2.0, atol=0.05)
        np.testing.assert_allclose(here[outside, 2], 0.0, atol=1e-6)
        _ = self.do({"do": "land", "path": [[200, 0], [200, 400]], "width": 60, "to": [20, 20], "soft": 10, "on": "Ground"}, view=view)
        here = places(obj)
        np.testing.assert_allclose(here[np.abs(here[:, 0]) < 1.0, 2], 0.0, atol=0.05)  # as level as at that pixel, through the hollow too

    def test_land_wants_a_height(self) -> None:
        _ = plane()
        view = self.canvas(across=20.0, view="top")
        for step in ({"path": [[10, 10], [90, 90]]}, {"path": [[10, 10], [90, 90]], "by": 1, "to": [9, 9]}):
            with self.subTest(step=step), self.assertRaisesRegex(ValueError, "by"):
                _ = self.do({"do": "land", "on": "Ground", **step}, view=view)

    def hewn(self, **options: Any) -> bpy.types.Object:
        view = self.canvas(across=40.0)
        _ = self.do({"do": "form", "profile": "FLAT", "outline": [[100, 300], [110, 120], [180, 90], [300, 110], [310, 300]], "thick": 120, "smooth": False, "name": "Cliff"},
                    {"do": "rock", "on": "Cliff", "size": 60, **options}, view=view)
        return bpy.data.objects["Cliff"]

    def test_rock_is_whole_and_has_sharp_edges(self) -> None:
        obj = self.hewn()
        mesh = obj.data
        starts = np.empty(len(mesh.loops), dtype=np.int32)
        mesh.loops.foreach_get("edge_index", starts)
        uses = np.bincount(starts, minlength=len(mesh.edges))
        self.assertEqual(int((uses % 2).sum()), 0)  # closed
        self.assertGreater(float((uses == 2).mean()), 0.95)  # and simple, but where two blocks only touch
        volume = sum(tri.area * float(tri.center.dot(tri.normal)) / 3.0 for tri in self.triangles(mesh))
        self.assertGreater(volume, 0.0)
        # Which way each face looks, and how much two that meet turn.
        normals = np.empty(3 * len(mesh.polygons), dtype=np.float32)
        mesh.polygons.foreach_get("normal", normals)
        pairs = np.full((len(mesh.edges), 2), -1)
        owners = np.repeat(np.arange(len(mesh.polygons)), [len(poly.vertices) for poly in mesh.polygons])
        order = np.argsort(starts, kind="stable")
        first = np.concatenate([[0], np.cumsum(uses)])[:-1]
        good = uses == 2
        pairs[good, 0], pairs[good, 1] = owners[order][first[good]], owners[order][first[good] + 1]
        turned = np.einsum("ij,ij->i", normals.reshape(-1, 3)[pairs[good, 0]], normals.reshape(-1, 3)[pairs[good, 1]])
        # Edges are flat or sharp, and few are in between, of which a melted lump would be full.
        between = (turned < math.cos(math.radians(4))) & (turned > math.cos(math.radians(16)))
        sharp = turned < math.cos(math.radians(30))
        self.assertLess(float(between.mean()), 0.25)
        self.assertGreater(float(sharp.mean()), 0.25)

    def triangles(self, mesh: bpy.types.Mesh) -> Any:
        mesh.calc_loop_triangles()
        return mesh.loop_triangles

    def test_rock_keeps_its_outline_and_is_the_same_again(self) -> None:
        first = places(self.hewn(seed=3))
        for axis, wanted in ((0, (-10.0, 11.0)), (2, (-10.0, 11.0))):  # to about half a block, which is 6 metres
            self.assertAlmostEqual(first[:, axis].min(), wanted[0], delta=4.0)
            self.assertAlmostEqual(first[:, axis].max(), wanted[1], delta=4.0)
        empty()
        np.testing.assert_allclose(places(self.hewn(seed=3)), first, atol=1e-5)
        empty()
        other = places(self.hewn(seed=4))
        self.assertFalse(len(other) == len(first) and np.allclose(other, first, atol=0.1))

    def front(self, obj: bpy.types.Object, heights: Any) -> Any:
        """How far off the front of a thing is, a row for each height; NaN where a ray goes past it."""
        rows = []
        for z in heights:
            row = [obj.ray_cast(obj.matrix_world.inverted() @ Vector((x, -60.0, z)), Vector((0.0, 1.0, 0.0))) for x in np.linspace(-7.0, 8.0, 40)]
            rows.append([hit[1].y if hit[0] else math.nan for hit in row])
        return np.array(rows)

    def test_strata_run_on_through_all_blocks(self) -> None:
        """Where the rock steps out or back, it then does so all along the cliff in one plane, which may lean a little."""
        across, rows = np.linspace(-7.0, 8.0, 40), np.linspace(-6.0, 5.0, 90)
        alike = []
        for strata in (0.0, 1.0):
            told = []
            for seed in range(3):
                empty()
                steps = np.diff(self.front(self.hewn(seed=seed, size=40, strata=strata), rows), axis=0)
                steps[~(np.abs(steps) < 1.2)] = 0.0  # from one block to the next
                line = np.arange(len(steps))
                shares = []
                for lean in np.linspace(-0.2, 0.2, 21) / (rows[1] - rows[0]):
                    level = np.stack([np.interp(line + lean * x, line, steps[:, k]) for k, x in enumerate(across)], axis=1)[10:-10]
                    shares.append(float((level.mean(axis=1) ** 2).sum() / (level ** 2).mean(axis=1).sum()))
                told.append(max(shares))
            alike.append(told)
        self.assertGreater(min(alike[1]), max(alike[0]))
        self.assertGreater(float(np.mean(alike[1])), 1.6 * float(np.mean(alike[0])))

    def test_ledges_are_cut_clean(self) -> None:
        """No row of teeth along them: faces lie in one plane or meet sharply, before the mesh is given fewer of them."""
        for seed in range(2):
            with self.subTest(seed=seed):
                empty()
                mesh = self.hewn(seed=seed, size=40, strata=1.0, faces=200_000).data
                graph = bmesh.new()
                graph.from_mesh(mesh)
                turned = np.degrees([edge.calc_face_angle(0.0) for edge in graph.edges if len(edge.link_faces) == 2])
                graph.free()
                self.assertLess(float(((turned > 8.0) & (turned < 60.0)).mean()), 0.28)

    def test_a_cliff_has_buttresses_and_gullies(self) -> None:
        """What stands out and what lies back does so from its foot to its top, not block by block."""
        found = []
        for seed in range(4):
            empty()
            found.append(float(np.nanstd(np.nanmean(self.front(self.hewn(seed=seed, size=30), np.linspace(-7.0, 6.0, 60)), axis=0))))
        self.assertGreater(float(np.mean(found)), 0.54, found)

    def test_a_cliff_stands_on_a_broad_foot(self) -> None:
        for seed in range(6):
            with self.subTest(seed=seed):
                empty()
                foot = self.front(self.hewn(seed=seed, size=90), [-9.0, -8.0, -7.0])
                self.assertGreater(float(np.isfinite(foot).mean()), 0.85)

    def test_a_rock_is_laid_out_without_drawing_its_paint_out(self) -> None:
        obj = self.hewn()
        _ = self.do({"do": "finish", "on": "Cliff", "kind": "ROCK"}, view=self.canvas(across=40.0))
        mesh = obj.data
        uv = np.empty(2 * len(mesh.loops), dtype=np.float32)
        mesh.uv_layers.active.uv.foreach_get("vector", uv)
        triangles = self.triangles(mesh)
        loops = np.empty(3 * len(triangles), dtype=np.int32)
        triangles.foreach_get("loops", loops)
        verts = np.empty(3 * len(triangles), dtype=np.int32)
        triangles.foreach_get("vertices", verts)
        flat, real = uv.reshape(-1, 2)[loops].reshape(-1, 3, 2), places(obj)[verts].reshape(-1, 3, 3)
        long = np.linalg.norm(np.roll(real, -1, axis=1) - real, axis=2)
        drawn = np.linalg.norm(np.roll(flat, -1, axis=1) - flat, axis=2)
        big = long.min(axis=1) > 0.2
        rates = drawn[big] / long[big]
        self.assertLess(float(np.percentile(rates.max(axis=1) / np.maximum(rates.min(axis=1), 1e-9), 95)), 3.0)

    def test_the_tops_of_blocks_are_level(self) -> None:
        """Grass and trees stand on them: they are no tents, and none is a thin slab that lies there like a hat."""
        level, up = 0.0, 0.0
        for seed in range(4):
            empty()
            mesh: Any = self.hewn(seed=seed, size=80).data
            for poly in mesh.polygons:
                if poly.normal.z > 0.5:
                    up += poly.area
                    level += poly.area * (poly.normal.z > math.cos(math.radians(15.0)))
        self.assertGreater(level / up, 0.32)  # as tents, 0.24

    def test_a_great_face_has_smaller_forms_in_it(self) -> None:
        """Thin flakes are gone from it, their steps clean: of its front, no one plane is a blank wall."""
        found = []
        for seed in range(4):
            empty()
            depth = self.front(self.hewn(seed=seed, size=90, ledges=0.0), np.linspace(-6.0, 6.0, 60))
            bends = np.abs(np.diff(depth, 2, axis=1))
            found.append(float((bends[np.isfinite(bends)] > 0.02).mean()))
        self.assertGreater(float(np.mean(found)), 0.5, found)

    def test_a_boulder_is_one_mass(self) -> None:
        """With blocks asked for as large as itself, a stone has a few broad sides, however low it is, and is no heap of small ones."""
        low = [[50, 250], [62, 220], [130, 196], [250, 190], [340, 212], [360, 250]]
        for seed in range(1, 4):
            with self.subTest(seed=seed):
                empty()
                _ = self.do({"do": "form", "outline": low, "thick": 230, "smooth": False, "name": "Stone", "colour": "#c6b9a2"}, view=self.canvas(across=4.0))
                stone: Any = bpy.data.objects["Stone"]
                was = np.array(stone.dimensions[:])
                _ = self.do({"do": "rock", "on": "Stone", "size": 200, "seed": seed}, view=self.canvas(across=4.0))
                self.assertLess(float(np.abs(np.array(stone.dimensions[:]) / was - 1.0).max()), 0.3)
                mesh = stone.data
                met = np.empty(len(mesh.loops), dtype=np.int32)
                mesh.loops.foreach_get("edge_index", met)
                self.assertEqual(int((np.bincount(met, minlength=len(mesh.edges)) < 2).sum()), 0)  # closed
                ways, sizes = np.empty(3 * len(mesh.polygons)), np.empty(len(mesh.polygons))
                mesh.polygons.foreach_get("normal", ways)
                mesh.polygons.foreach_get("area", sizes)
                ways, whole, broad = ways.reshape(-1, 3), float(sizes.sum()), 0.0
                for _side in range(16):  # the broadest sides, one after the other
                    alike = ways @ ways.T > math.cos(math.radians(8.0))
                    best = int((alike @ sizes).argmax())
                    broad += float(sizes[alike[best]].sum()) / whole
                    sizes[alike[best]] = 0.0
                self.assertGreater(broad, 0.85)

    def test_a_small_stone_has_room_for_its_paint(self) -> None:
        """Of few faces, it is laid out plane by plane like a cliff: unfolded, one piece of it could take up the whole picture."""
        outline = [[50, 250], [64, 180], [130, 80], [200, 70], [250, 140], [290, 200], [300, 250]]
        for seed in range(1, 6):
            with self.subTest(seed=seed):
                empty()
                _ = self.do({"do": "form", "outline": outline, "thick": 210, "smooth": False, "name": "Stone", "colour": "#c6b9a2"},
                            {"do": "rock", "on": "Stone", "size": 110, "ledges": 0.55, "rough": 0.5, "seed": seed},
                            {"do": "finish", "on": "Stone", "kind": "ROCK"},
                            {"do": "paint", "on": "Stone", "all": True, "where": "UP", "colour": "#8fb45c", "opacity": 0.55}, view=self.canvas(across=0.4))
                mesh = bpy.data.objects["Stone"].data
                triangles = self.triangles(mesh)
                loops = np.empty(3 * len(triangles), dtype=np.int32)
                triangles.foreach_get("loops", loops)
                flat = np.empty(2 * len(mesh.loops), dtype=np.float32)
                mesh.uv_layers.active.uv.foreach_get("vector", flat)
                a, b, c = np.moveaxis(flat.reshape(-1, 2)[loops].reshape(-1, 3, 2), 1, 0)
                room = 0.5 * np.abs(np.cross(b - a, c - a)).sum()
                self.assertGreater(float(room), 0.15)

    def test_a_block_that_nothing_holds_is_taken_away(self) -> None:
        """On a thin block it falls, and what it held; on a wide one, or between others, it stays."""
        from agent.hand._rock import _held
        air, base, post, head, hat, beam = range(6)
        owner = np.full((12, 12, 14), air)
        owner[:, :, :5] = base
        owner[2:4, 2:4, 5:8] = post
        owner[0:6, 0:6, 8:11] = head
        owner[0:6, 0:6, 11:13] = hat
        owner[8:12, 2:10, 5:9] = beam
        kept, inside = np.array([False, True, True, True, True, True]), np.zeros(6, dtype=bool)
        np.testing.assert_array_equal(_held(owner, kept, 1, inside), [False, True, True, False, False, True])
        # Where the form itself has nothing under them, as under an arch, they were drawn so.
        np.testing.assert_array_equal(_held(owner, kept, 1, ~kept), kept)
        owner[0:6, 0:6, 5:8] = post
        np.testing.assert_array_equal(_held(owner, kept, 1, inside), kept)

    def test_no_block_hangs_in_the_air(self) -> None:
        """Whatever is under it was drawn so or not: what touches nothing that stands, or that by a corner alone, is taken away."""
        from agent.hand._rock import _held
        air, base, loose, corner = range(4)
        owner = np.full((12, 12, 14), air)
        owner[:, :, :5] = base
        owner[1:4, 1:4, 8:11] = loose
        owner[6:12, 6:12, 5:8] = corner
        owner[:6, 6:, :] = owner[6:, :6, :] = air
        owner[6:, 6:, :5] = air
        owner[6, 6, 4] = base
        kept = np.array([False, True, True, True])
        np.testing.assert_array_equal(_held(owner, kept, 1, ~kept), [False, True, False, False])

    def test_masses_are_few_and_broad(self) -> None:
        """The other kind of rock: closed, true to the outline, the same again, and much of it in broad planes."""
        broad = {}
        for kind in ("BEDS", "MASSES"):
            empty()
            obj = self.hewn(kind=kind, seed=3)
            here, mesh = places(obj), obj.data
            starts = np.empty(len(mesh.loops), dtype=np.int32)
            mesh.loops.foreach_get("edge_index", starts)
            self.assertEqual(int((np.bincount(starts, minlength=len(mesh.edges)) % 2).sum()), 0)
            for axis, wanted in ((0, (-10.0, 11.0)), (2, (-10.0, 11.0))):  # three quarters of a block
                self.assertAlmostEqual(here[:, axis].min(), wanted[0], delta=4.5)
                self.assertAlmostEqual(here[:, axis].max(), wanted[1], delta=4.5)
            depth = self.front(obj, np.linspace(-8.0, 6.0, 90))
            bend = np.abs(np.diff(depth, n=2, axis=0))
            broad[kind] = float(np.nanmean(bend < 0.02))
        self.assertGreater(broad["MASSES"], broad["BEDS"], broad)
        first = places(bpy.data.objects["Cliff"])
        empty()
        np.testing.assert_allclose(places(self.hewn(kind="masses", seed=3)), first, atol=1e-5)

    def test_beds_run_through_masses(self) -> None:
        """All along the cliff the rock steps out and back at the same heights, and stays closed and true to its outline."""
        rows = np.linspace(-7.0, 7.0, 160)
        stepped = []
        for strata in (0.0, 1.0):
            told = []
            for seed in range(2):
                empty()
                obj = self.hewn(kind="MASSES", seed=seed, strata=strata, faces=60_000)
                mesh = obj.data
                starts = np.empty(len(mesh.loops), dtype=np.int32)
                mesh.loops.foreach_get("edge_index", starts)
                self.assertEqual(int((np.bincount(starts, minlength=len(mesh.edges)) % 2).sum()), 0)
                steps = np.abs(np.diff(self.front(obj, rows), axis=0))
                told.append(float(np.nanmean((steps > 0.12) & (steps < 1.2))))
            stepped.append(told)
        self.assertGreater(min(stepped[1]), 1.5 * max(stepped[0]), stepped)

    def test_small_stones_lie_on_masses(self) -> None:
        """Something bears each of them and something is behind it: none floats beside the cliff or stands out of its outline."""
        with unittest.mock.patch.object(_rock, "_wedged", return_value=[]):
            bare = self.hewn(kind="MASSES", seed=2, rough=1.0, faces=60_000)
            without, depth = places(bare), self.front(bare, np.linspace(-7.0, 7.0, 90))
        empty()
        obj = self.hewn(kind="MASSES", seed=2, rough=1.0, faces=60_000)
        here, nearer = places(obj), depth - self.front(obj, np.linspace(-7.0, 7.0, 90))
        for axis in (0, 2):
            self.assertAlmostEqual(here[:, axis].min(), without[:, axis].min(), delta=0.6)
            self.assertAlmostEqual(here[:, axis].max(), without[:, axis].max(), delta=0.6)
        stones = nearer > 0.3
        self.assertTrue(0.005 < float(np.nanmean(stones)) < 0.25, float(np.nanmean(stones)))
        graph = bmesh.new()
        graph.from_mesh(obj.data)
        ahead = [next(iter(graph.verts))]
        seen = set(ahead)
        while ahead:
            for edge in ahead.pop().link_edges:
                for vertex in edge.verts:
                    if vertex not in seen:
                        seen.add(vertex)
                        ahead.append(vertex)
        self.assertEqual(len(seen), len(graph.verts))  # all of it is one piece
        graph.free()

    def test_the_faces_of_hewn_stone_are_broken(self) -> None:
        """In a picture of stone its broad faces have chips in them, in the light and in the shade. A thing of another finish has none."""
        def rough(picture: Any) -> float:
            grey = picture.mean(axis=2)[150:260, 160:260]
            return float(np.abs(np.diff(grey, n=2, axis=0)).mean())

        def whole(_places: Any, normals: Any, *_rest: Any) -> Any:
            return normals

        _ = self.hewn(kind="MASSES", seed=3)
        view = self.canvas(across=40.0)
        _ = self.do({"do": "light", "side": 100, "height": 25}, {"do": "finish", "on": "Cliff", "kind": "ROCK", "edges": 0, "corners": 0}, view=view)
        broken = self.seen(view)
        with unittest.mock.patch.object(_lit, "chipped", side_effect=whole):
            plain = self.seen(view)
        self.assertGreater(rough(broken), 1.3 * rough(plain))
        self.assertAlmostEqual(float(broken[150:260, 160:260].mean()), float(plain[150:260, 160:260].mean()), delta=0.05)
        np.testing.assert_array_equal(broken[:40], plain[:40])  # the sky
        np.testing.assert_array_equal(self.seen(view), broken)
        _ = self.do({"do": "finish", "on": "Cliff", "kind": "CLOTH", "edges": 0, "corners": 0}, view=view)
        with unittest.mock.patch.object(_lit, "chipped", side_effect=AssertionError):
            _ = self.seen(view)

    def test_chips_are_no_smaller_than_can_be_seen(self) -> None:
        dice = np.random.default_rng(4)
        spots, ways = dice.uniform(-20.0, 20.0, (4000, 3)), dice.normal(size=(4000, 3))
        ways /= np.linalg.norm(ways, axis=1)[:, None]
        turned = []
        for pixel in (0.001, 0.1, 4.0):
            out = chipped(spots, ways, 6.0, np.full(4000, pixel))
            np.testing.assert_allclose(np.linalg.norm(out, axis=1), 1.0, atol=1e-9)
            turned.append(float(np.degrees(np.arccos(np.clip((out * ways).sum(axis=1), -1.0, 1.0))).mean()))
        self.assertGreater(turned[0], turned[1])
        self.assertTrue(5.0 < turned[1] < 30.0, turned)
        self.assertAlmostEqual(turned[2], 0.0, delta=1e-5)
        calm = chipped(spots, ways, 6.0, np.full(4000, 0.1), calm=True)
        self.assertLess(float(np.degrees(np.arccos(np.clip((calm * ways).sum(axis=1), -1.0, 1.0))).mean()), 0.7 * turned[1])

    def closed(self, mesh: bpy.types.Mesh) -> bool:
        edges = np.empty(len(mesh.loops), dtype=np.int32)
        mesh.loops.foreach_get("edge_index", edges)
        return not (np.bincount(edges, minlength=len(mesh.edges)) % 2).any()

    def test_crags_keep_the_walls_that_were_drawn(self) -> None:
        """The third kind of rock: closed, never before the wall and mostly close behind it, with gaps that go deep, and the same again."""
        obj = self.hewn(kind="CRAGS", seed=3)
        here = places(obj)
        self.assertTrue(self.closed(obj.data))
        for axis, wanted in ((0, (-10.0, 11.0)), (2, (-10.0, 11.0))):  # a tenth of a block at a corner, not half of one
            self.assertAlmostEqual(here[:, axis].min(), wanted[0], delta=1.2)
            self.assertAlmostEqual(here[:, axis].max(), wanted[1], delta=1.2)
        self.assertGreater(here[:, 1].min(), -6.4)  # it was drawn 12 metres thick, and a corner is right to two cells
        self.assertGreater(here[:, 1].max(), 5.5)
        back = self.front(obj, np.linspace(-8.0, 5.0, 120)) + 6.0
        self.assertLess(float(np.nanmedian(back)), 1.5)  # a quarter of a block
        self.assertTrue(0.01 < float(np.nanmean(back > 1.6)) < 0.3, float(np.nanmean(back > 1.6)))
        empty()
        np.testing.assert_allclose(places(self.hewn(kind="crags", seed=3)), here, atol=1e-5)
        empty()
        rougher = self.front(self.hewn(kind="CRAGS", seed=3, rough=1.0), np.linspace(-8.0, 5.0, 120)) + 6.0
        self.assertGreater(float(np.nanmean(rougher)), float(np.nanmean(back)))

    def test_a_hairs_breadth_changes_no_crag(self) -> None:
        """Opposite walls are as large as each other, and the middle of a plate is as far from one as from the other: such ties are settled
        the same way on every machine, whatever its last digits are."""
        corners = np.array([[x, y, z] for x in (-10.0, 11.0) for y in (-6.0, 6.0) for z in (-10.0, 11.0)])
        sides = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])
        dice = np.random.default_rng(6)
        rocks = [_crag.split(corners + off, sides, 6.0, 0.4, 0.5, 0.3, np.random.default_rng(3))[0] > 0.0
                 for off in (0.0, *dice.normal(scale=1e-5, size=(6, 8, 3)))]
        self.assertTrue(0.2 < float(rocks[0].mean()) < 0.9)
        for other in rocks[1:]:
            self.assertEqual(other.shape, rocks[0].shape)
            self.assertLess(float((other != rocks[0]).mean()), 0.0005)

    def test_a_bluff_stays_one_mass(self) -> None:
        """The calm kind of rock: closed, in one piece, never before the walls that were drawn, with no gaps in them, and the same again."""
        obj = self.hewn(kind="BLUFF", seed=3, rough=0.7)
        here = places(obj)
        self.assertTrue(self.closed(obj.data))
        self.assertEqual(len(np.unique(components(len(here), np.array([edge.vertices[:] for edge in obj.data.edges])))), 1)
        for axis, wanted in ((0, (-10.0, 11.0)), (2, (-10.0, 11.0))):
            self.assertAlmostEqual(here[:, axis].min(), wanted[0], delta=1.5)
            self.assertAlmostEqual(here[:, axis].max(), wanted[1], delta=1.5)
        self.assertGreater(here[:, 1].min(), -6.4)
        heights = np.linspace(-8.0, 5.0, 120)
        back = self.front(obj, heights) + 6.0
        self.assertGreater(float(np.nanstd(back)), 0.12)  # no flat wall either
        self.assertLess(float(np.nanpercentile(back, 98)), 3.2)  # half of a plane
        foot = here[here[:, 2] < -9.0]  # what it stands on is as wide as it was drawn
        self.assertGreater(float(np.ptp(foot[:, 0])), 0.85 * float(np.ptp(here[here[:, 2] < 0.0][:, 0])))
        self.assertIn(CALM, obj.data)
        empty()
        np.testing.assert_allclose(places(self.hewn(kind="bluff", seed=3, rough=0.7)), here, atol=1e-5)
        empty()
        gaps = self.front(self.hewn(kind="CRAGS", seed=3, rough=0.7), heights) + 6.0
        self.assertNotIn(CALM, bpy.data.objects["Cliff"].data)
        steep = [float(np.nanmean(np.abs(np.diff(rows, axis=0)) > 0.5)) for rows in (back, gaps)]
        self.assertLess(steep[0], 0.6 * steep[1])  # much calmer than blocks

    def test_what_is_drawn_on_leaves_a_bluff_as_it_was(self) -> None:
        """How a stone breaks does not depend on what is drawn onto the same thing after it, wherever that is."""
        corners = np.array([[x, y, z] for x in (-10.0, 11.0) for y in (-6.0, 6.0) for z in (-10.0, 11.0)])
        sides = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])
        ways = np.random.default_rng(5).normal(size=(4000, 3))
        spots = np.array((0.5, 0.0, 0.5)) + ways / np.abs(ways / (10.5, 6.0, 10.5)).max(axis=1)[:, None] * 0.97
        one = _bluff.worn(corners, sides, 6.0, 0.4, 0.7, 0.3, np.random.default_rng(3), strata=0.6)[2]
        both = _bluff.worn(np.concatenate([corners, corners + (40.0, 3.0, -25.0)]), np.concatenate([sides, sides + 8]), 6.0, 0.4, 0.7, 0.3, np.random.default_rng(3), strata=0.6)[2]
        (off, way), (off_both, way_both) = one.inside(spots), both.inside(spots)
        self.assertGreater(float(np.std(off)), 0.1)
        np.testing.assert_allclose(off_both, off, atol=1e-5)
        np.testing.assert_allclose(way_both, way, atol=1e-5)
        # And the way in is the way it says: a step along it gains as much.
        near = np.abs(off) < 0.5
        gained = one.inside(spots[near] + 0.1 * way[near])[0] - off[near]
        self.assertAlmostEqual(float(np.median(gained)), 0.1, delta=0.03)

    def test_beds_run_on_through_all_masses_of_a_bluff(self) -> None:
        """Two that stand apart step out and back at the same heights, along beds that lean a little: they are one rock."""
        corners = np.array([[x, y, z] for x in (-9.0, -2.0) for y in (-4.0, 4.0) for z in (-10.0, 12.0)])
        sides = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])
        alike = []
        for strata in (0.0, 1.0):
            rock = _bluff.worn(np.concatenate([corners, corners + (11.0, 0.0, 0.0)]), np.concatenate([sides, sides + 8]), 5.0, 0.3, 0.2, 0.0, np.random.default_rng(4), strata=strata)[2]
            up = rock.grain.up
            self.assertTrue(0.98 < up[2] < 0.999, up)
            depth = []
            for middle in (-5.5, 5.5):
                across, level = np.meshgrid(middle + np.linspace(-1.5, 1.5, 9), np.linspace(-7.0, 9.0, 160), indexing="ij")
                spots = np.stack([across, np.full(across.shape, -3.8), (level - across * up[0] + 3.8 * up[1]) / up[2]], axis=-1).reshape(-1, 3)
                depth.append(np.median(rock.inside(spots)[0].reshape(across.shape), axis=0))
            alike.append(float(np.corrcoef(*(np.diff(one[::4]) for one in depth))[0, 1]))
        self.assertLess(alike[0], 0.35)
        self.assertGreater(alike[1], 0.6)

    def test_each_solid_of_a_crag_is_a_buttress(self) -> None:
        """Two that stand in one another are hewn as one thing, and each keeps its top as a shelf."""
        view = self.canvas(across=40.0)
        for on, points in ({}, [[100, 100, 60], [220, 100, 60], [220, 100, -60], [100, 100, -60]]), ({"on": "Crag"}, [[190, 200, 90], [320, 200, 90], [320, 200, -40], [190, 200, -40]]):
            _ = self.do({"do": "poly", "points": points, "faces": "HULL", "foot": -10.0, "spread": 1.0, "name": "Crag", **on}, view=view)
        _ = self.do({"do": "rock", "on": "Crag", "kind": "CRAGS", "size": 60, "seed": 1}, view=view)
        obj = bpy.data.objects["Crag"]
        self.assertTrue(self.closed(obj.data))
        for x, y, height in ((-5.0, -0.5, 10.0), (8.0, -8.0, 0.0)):
            tops = [obj.ray_cast(obj.matrix_world.inverted() @ Vector((x + dx, y + dy, 60.0)), Vector((0.0, 0.0, -1.0)))
                    for dx in np.linspace(-2.5, 2.5, 9) for dy in np.linspace(-2.5, 2.5, 9)]
            level = np.array([(obj.matrix_world @ top[1]).z for top in tops if top[0]])
            self.assertEqual(len(level), 81)
            self.assertAlmostEqual(float(np.median(level)), height, delta=0.6)

    def test_teeth_are_taken_down_and_edges_stay(self) -> None:
        """A sheet bent at a right angle, with one corner pulled out of each half: only those two move."""
        side = np.arange(12)
        row, column = (part.ravel() for part in np.meshgrid(side, side, indexing="ij"))
        sheet = np.column_stack([np.minimum(row, 6), column, np.maximum(row - 6, 0)]).astype(np.float64)
        first = (row * 12 + column)[(row < 11) & (column < 11)]
        quads = np.column_stack([first, first + 12, first + 13, first + 1])
        pulled = sheet.copy()
        pulled[3 * 12 + 5, 2] += 1.2
        pulled[9 * 12 + 5, 0] -= 1.2
        np.testing.assert_array_equal(_rock._without_teeth(sheet, quads), sheet)
        self.assertLess(float(np.abs(_rock._without_teeth(pulled, quads) - sheet).max()), 0.5)

    def test_stones_drawn_as_one_thing_stay_as_many(self) -> None:
        """What stands apart is hewn apart, small beside large, and nothing else hangs beside it in the air."""
        view = self.canvas(across=40.0)
        stones = (((-8.0, 0.0, 0.0), 5.0), ((3.0, 0.0, 1.0), 2.0), ((9.0, 1.0, -1.0), 1.0))
        dice = np.random.default_rng(4)
        for index, (middle, wide) in enumerate(stones):
            points = (np.array(middle) + wide * dice.uniform(-0.7, 0.7, (12, 3))).tolist()
            _ = self.do({"do": "poly", "points": points, "space": "WORLD", "faces": "HULL", "name": "Stones", **({"on": "Stones"} if index else {})}, view=view)
        _ = self.do({"do": "rock", "on": "Stones", "kind": "CRAGS", "size": 18, "rough": 1.0, "seed": 2}, view=view)
        obj = bpy.data.objects["Stones"]
        self.assertTrue(self.closed(obj.data))
        here, edges = places(obj), np.array([edge.vertices[:] for edge in obj.data.edges])
        label = np.asarray(components(len(here), edges))
        middles = sorted(tuple(here[label == one].mean(axis=0)) for one in np.unique(label))
        self.assertEqual(len(middles), len(stones))
        for found, (middle, wide) in zip(middles, stones, strict=True):
            np.testing.assert_allclose(found, middle, atol=0.5 * wide)

    def test_paint_reaches_the_smallest_faces_of_a_rock(self) -> None:
        """Many faces of what is hewn are smaller than a texel or thinner than one: they get their colour too, or they are white specks."""
        obj = self.hewn(kind="CRAGS", seed=3)
        _ = self.do({"do": "paint", "on": "Cliff", "all": True, "colour": "#336699"}, view=self.canvas(across=40.0))
        mesh = obj.data
        picture = next(node.image for node in mesh.materials[0].node_tree.nodes if node.type == "TEX_IMAGE")
        wide, tall = picture.size
        texels = np.array(picture.pixels[:]).reshape(tall, wide, -1)
        spots = np.empty(2 * len(mesh.loops), dtype=np.float32)
        mesh.uv_layers.active.uv.foreach_get("vector", spots)
        corners = np.array([tri.loops[:] for tri in self.triangles(mesh)])
        middles = spots.reshape(-1, 2)[corners].mean(axis=1) * (wide, tall)
        found = texels[middles[:, 1].astype(int), middles[:, 0].astype(int), :3]
        np.testing.assert_allclose(found, np.broadcast_to((0.2, 0.4, 0.6), found.shape), atol=0.01)

    def test_a_small_rock_far_off_has_room_for_all_its_pieces(self) -> None:
        view = str(hand.look(stand=(0.0, -90.0, 6.0), toward=(0.0, 0.0, 1.0), size=(640, 360), grid=False)["view"])
        dice = np.random.default_rng(3)
        _ = self.do({"do": "poly", "points": dice.uniform(-2.4, 2.4, (12, 3)).tolist(), "space": "WORLD", "faces": "HULL", "name": "Stone"},
                    {"do": "rock", "on": "Stone", "kind": "CRAGS", "size": 12, "faces": 2500, "seed": 2},
                    {"do": "paint", "on": "Stone", "all": True, "colour": "#777777"}, view=view)
        self.assertLessEqual(max(next(node.image for node in bpy.data.objects["Stone"].data.materials[0].node_tree.nodes if node.type == "TEX_IMAGE").size), 512)

    def test_what_kind_of_rock_is_checked(self) -> None:
        with self.assertRaisesRegex(ValueError, "BEDS, MASSES, CRAGS, BLUFF"):
            _ = self.hewn(kind="GRANITE")

    def test_rock_is_not_hewn_from_a_sheet(self) -> None:
        _ = plane()
        with self.assertRaisesRegex(ValueError, "sheet"):
            _ = self.do({"do": "rock", "on": "Ground"}, view=self.canvas(across=20.0, view="top"))

    def lake(self) -> tuple[str, dict[str, Any]]:
        """A ground with a round hollow, two metres deep, looked at from its shore."""
        obj = plane(cuts=120)
        for vertex in obj.data.vertices:
            away = math.hypot(vertex.co.x, vertex.co.y - 2.0)
            vertex.co.z = -2.0 * max(1.0 - (away / 5.0) ** 2, 0.0) + 0.02 * away
        top = self.canvas(across=20.0, view="top")
        told = self.do({"do": "water", "at": [200, 262], "rise": -0.05, "on": "Ground", "texture": 512}, view=top)["steps"][0]
        return top, told

    def test_water_fills_a_hollow(self) -> None:
        _top, told = self.lake()
        self.assertGreater(told["deepest"], 1.5)
        for span in told["metres"]:
            self.assertTrue(8.0 < span < 11.5, told)
        water = places(bpy.data.objects["Water"])
        self.assertLess(np.ptp(water[:, 2]), 1e-5)
        self.assertAlmostEqual(float(water[0, 2]), told["level"], places=3)

    def test_water_mirrors_what_stands_behind_it(self) -> None:
        _ = self.lake()
        _ = ball("Post", at=(0.0, 9.0, 1.0), radius=1.2)
        view = str(hand.look(stand=(0, -7, 1.6), toward=(0, 9, 0.0), lens=35, size=SIZE)["view"])
        _ = self.do({"do": "sky", "colours": ["#e0f0ff", "#4080d0"], "texture": 512}, {"do": "paint", "all": True, "on": "Post", "colour": "#ff0000"},
                    {"do": "light", "side": 20, "height": 40, "glow": 0}, view=view)
        eye = hand._eyes.held(view).view
        level = bpy.data.objects["Water"].location.z + float(bpy.data.objects["Water"].data.vertices[0].co.z)
        x, y = (int(v) for v in eye.project(np.array([[0.0, 9.0, 2.0 * level - 1.0]]))[0][0])  # the post, turned over in the water
        seen = self.seen(view)
        there, beside = seen[y - 2:y + 3, x - 2:x + 3].reshape(-1, 3).mean(axis=0), seen[y - 2:y + 3, x - 150:x - 145].reshape(-1, 3).mean(axis=0)
        self.assertGreater(there[0] - there[2], beside[0] - beside[2] + 0.1)

    def test_a_bright_sky_shows_more_in_water_than_a_dull_one(self) -> None:
        """Not by its brightness alone: more of the water is sky then."""
        _ = self.lake()
        view = str(hand.look(stand=(0, -7, 4.0), toward=(0, 2, 0.0), lens=35, size=SIZE)["view"])
        shares = []

        def told(sight: Any, top: Any, rows: Any, columns: Any, spots: Any, colours: Any, toward: Any, sun: Any, *_seen: Any) -> Any:
            for level in (0.1, 0.2, 0.5):
                def plain(_sight: Any, _top: Any, own: Any, *_rest: Any, level: float = level) -> Any:
                    return np.full((len(own), 3), level), np.ones(len(own))

                with unittest.mock.patch.object(_water, "_mirror", side_effect=plain):
                    out = _water.mirrored(sight, top, rows, columns, spots, np.full_like(colours, 0.05), toward, 0.0 * sun)
                shares.append((float(np.median(out)) - 0.05) / (level - 0.05))
            return colours

        with unittest.mock.patch.object(_lit, "mirrored", side_effect=told):
            _ = self.seen(view)
        self.assertGreater(shares[1], 1.1 * shares[0], shares)
        self.assertGreater(shares[2], 1.1 * shares[1], shares)
        self.assertLess(shares[2], 1.0, shares)

    def test_a_low_sun_lays_its_path_on_the_water(self) -> None:
        """Sparks lie on the water under the sun, in the sun's colour, and nowhere else."""
        _ = self.lake()
        view = str(hand.look(stand=(0, -7, 1.6), toward=(0, 9, 0.0), lens=35, size=SIZE)["view"])
        _ = self.do({"do": "sky", "colours": ["#708090", "#405060"], "texture": 512}, {"do": "light", "at": [200, 60], "colour": "#ff9040", "glow": 0}, view=view)
        eye = hand._eyes.held(view).view
        level = bpy.data.objects["Water"].location.z + float(bpy.data.objects["Water"].data.vertices[0].co.z)
        top, bottom = (int(v) for v in eye.project(np.array([[0.0, 5.0, level], [0.0, -1.0, level]]))[0][:, 1])
        seen = self.seen(view)[min(top, bottom):max(top, bottom)]
        warm = seen[..., 0] - seen[..., 2]
        under, beside = warm[:, 170:230], np.concatenate([warm[:, 60:110], warm[:, 290:340]], axis=1)
        self.assertGreater(float(np.percentile(under, 98)), float(np.percentile(beside, 98)) + 0.1)

    def test_water_can_be_told_to_mirror_less(self) -> None:
        """With ``mirror`` at nothing it has its own colour under a red sky, and only sparks lie on it."""
        _ = self.lake()
        view = str(hand.look(stand=(0, -7, 1.6), toward=(0, 9, 0.0), lens=35, size=SIZE)["view"])
        _ = self.do({"do": "sky", "colours": ["#ff4030", "#d02020"], "texture": 512}, {"do": "light", "side": 20, "height": 60, "glow": 0, "haze": 0}, view=view)
        water = bpy.data.objects["Water"]
        eye = _eyes.held(view).view
        x, y = (int(v) for v in eye.project(np.array([[0.0, 2.0, water.location.z]]))[0][0])
        reds = []
        for much in (1.0, 0.4, 0.0):
            water["agent_hand_mirror"] = much
            spot = self.seen(view)[y - 6:y + 7, x - 40:x + 41]
            reds.append(float(np.median(spot[..., 0] - spot[..., 1])))
        self.assertGreater(reds[0], reds[1] + 0.05, reds)
        self.assertGreater(reds[1], reds[2] + 0.05, reds)
        told = self.do({"do": "water", "at": [200, 262], "rise": -0.05, "on": "Ground", "texture": 64, "mirror": 0.25, "name": "Dull"}, view=self.canvas(across=20.0, view="top"))
        self.assertAlmostEqual(float(bpy.data.objects[told["steps"][0]["made"]]["agent_hand_mirror"]), 0.25)
        with self.assertRaisesRegex(ValueError, "mirror"):
            _ = self.do({"do": "water", "at": [200, 262], "on": "Ground", "mirror": 3.5}, view=self.canvas(across=20.0, view="top"))

    def test_water_far_off_can_have_the_glow_of_the_low_sky(self) -> None:
        """From above it mirrors the sky high up, which is dull in the evening; ``sheen`` gives it what glows over the horizon, but not
        where one looks steeply into it: there gold over blue is mud."""
        _ = self.lake()
        far, steep = (str(hand.look(stand=stand, toward=(0, 2, 0.0), lens=lens, size=SIZE)["view"]) for stand, lens in (((0, -48, 6.5), 135), ((0, -4, 9.0), 35)))
        _ = self.do({"do": "sky", "colours": [[0, "#ff9040"], [0.1, "#ff9040"], [0.14, "#404a60"], [1, "#404a60"]], "texture": 512},
                    {"do": "light", "side": 20, "height": 60, "glow": 0, "haze": 0}, view=far)
        water = bpy.data.objects["Water"]
        self.assertEqual(float(water["agent_hand_sheen"]), 0.0)
        water["agent_hand_mirror"], water["agent_hand_ripples"] = 0.2, 0.0  # nor does the glow need the rest of what it mirrors
        warm: dict[str, list[float]] = {far: [], steep: []}
        for view, got in warm.items():
            x, y = (int(v) for v in _eyes.held(view).view.project(np.array([[0.0, 2.0, water.location.z]]))[0][0])
            for much in (0.0, 0.5, 1.0):
                water["agent_hand_sheen"] = much
                spot = self.seen(view)[y - 4:y + 5, x - 30:x + 31]
                got.append(float(np.mean(spot[..., 0] - spot[..., 2])))
        self.assertGreater(warm[far][1], warm[far][0] + 0.04, warm)
        self.assertGreater(warm[far][2], warm[far][1] + 0.04, warm)
        self.assertAlmostEqual(warm[steep][2], warm[steep][0], delta=0.01)
        water["agent_hand_mirror"], water["agent_hand_ripples"] = 1.7, 1.0  # all at their most, low over the water: still a colour everywhere
        self.assertTrue(np.isfinite(self.seen(str(hand.look(stand=(0, -9, 1.2), toward=(0, 2, 0.0), lens=35, size=SIZE)["view"]))).all())
        with self.assertRaisesRegex(ValueError, "sheen"):
            _ = self.do({"do": "water", "at": [200, 262], "on": "Ground", "sheen": 1.5}, view=self.canvas(across=20.0, view="top"))

    def test_water_can_lie_still(self) -> None:
        """Without ``ripples`` it has no sparks and no lines, only broad shapes."""
        _ = self.lake()
        view = str(hand.look(stand=(0, -7, 3.0), toward=(0, 2, 0.0), lens=35, size=SIZE)["view"])
        _ = self.do({"do": "sky", "colours": ["#708090", "#405060"], "texture": 512},
                    {"do": "light", "side": 180, "height": 25, "colour": "#ff9040", "glow": 0, "haze": 0}, view=view)
        water, lit = bpy.data.objects["Water"], []
        self.assertEqual(float(water["agent_hand_ripples"]), 1.0)
        for much in (1.0, 0.4, 0.0):
            water["agent_hand_ripples"] = much
            seen = self.seen(view)[..., 0]
            lit.append(int((seen > blurred(seen, 12) + 0.12).sum()))
        self.assertGreater(lit[0], 60)
        self.assertGreater(lit[0], lit[1], lit)
        self.assertGreater(lit[1], lit[2], lit)
        with self.assertRaisesRegex(ValueError, "ripples"):
            _ = self.do({"do": "water", "at": [200, 262], "on": "Ground", "ripples": 2}, view=self.canvas(across=20.0, view="top"))

    def test_the_suns_sparks_are_dashes(self) -> None:
        """Far off as close by they lie across the view, wider than they are tall: no blocks that stand on end."""
        _ = self.lake()
        for back, up in ((-7, 3.0), (-60, 24.0)):
            view = str(hand.look(stand=(0, back, up), toward=(0, 2, 0.0), lens=35 if back > -10 else 180, size=SIZE)["view"])
            _ = self.do({"do": "sky", "colours": ["#708090", "#405060"], "texture": 512},
                        {"do": "light", "side": 180, "height": 25, "colour": "#ff9040", "glow": 0, "haze": 0}, view=view)
            corners = _eyes.held(view).view.project(np.array([[x, y, 0.0] for x in (-2.0, 2.0) for y in (0.0, 4.0)]))[0]
            left, top = corners.min(axis=0).astype(int)
            right, bottom = corners.max(axis=0).astype(int)
            seen = self.seen(view)[top:bottom, left:right, 0]  # open water, without its shore
            # What stands out from the water about it: under the sun the whole path is lighter.
            bright = seen > blurred(seen, 12) + 0.12
            self.assertGreater(int(bright.sum()), 60)
            runs = []
            for lines in (bright, bright.T):
                edges = np.diff(np.pad(lines.astype(np.int8), ((0, 0), (1, 1))), axis=1)
                runs.append(np.nonzero(edges == -1)[1] - np.nonzero(edges == 1)[1])
            self.assertGreater(float(runs[0].mean()), 1.6 * float(runs[1].mean()), (back, runs[0].mean(), runs[1].mean()))
            self.assertLess(int(runs[1].max()), 16)

    def test_the_top_of_a_tree_is_mirrored_softer_than_its_foot(self) -> None:
        """A ripple turns the look by an angle: what stands far from the water is a smear in it, or its outline lies there like a patch of paint."""
        _ = self.lake()
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 8.0, 3.5))
        bpy.context.object.name, bpy.context.object.scale = "Trunk", (1.6, 0.4, 7.0)
        bpy.context.view_layer.update()
        view = str(hand.look(stand=(0, -9, 3.0), toward=(0, 6, 0.0), lens=35, size=1000)["view"])
        _ = self.do({"do": "sky", "colours": ["#e0f0ff", "#c0d8f0"], "texture": 512}, {"do": "paint", "all": True, "on": "Trunk", "colour": "#200000"},
                    {"do": "light", "side": 170, "height": 30, "glow": 0, "haze": 0}, view=view)
        eye = _eyes.held(view).view
        water = bpy.data.objects["Water"]
        level = water.location.z + float(water.data.vertices[0].co.z)

        def spread(seen: Any, above: float) -> float:
            """How many pixels of dark lie on the wrong side of a clean border there, on what is mirrored from so high up."""
            x, y = (int(v) for v in eye.project(np.array([[-0.8, 7.8, 2.0 * level - above]]))[0][0])
            rows = seen[y - 8:y + 9, x - 30:x + 45].mean(axis=2)
            high, low = float(rows[:, :15].mean()), float(rows[:, -15:].mean())
            self.assertGreater(high, low + 0.05, (above, low, high))
            dark = np.sort(np.clip((high - rows) / (high - low), 0.0, 1.0), axis=1)
            clean = np.arange(dark.shape[1])[None] >= dark.shape[1] - np.round(dark.sum(axis=1))[:, None]
            return float(np.abs(dark - clean).sum(axis=1).mean())

        def added(*heights: tuple[float, ...]) -> list[float]:
            with unittest.mock.patch.multiple(_water, _SMEARED=(0.0, 0.0), _FINGERS=0.0):
                without = self.seen(view)
            seen = self.seen(view)
            return [float(np.mean([spread(seen, above) - spread(without, above) for above in some])) for some in heights]

        water["agent_hand_ripples"] = 1.0
        foot, top = added((0.4, 0.5), (2.6, 3.0))
        self.assertGreater(top, 1.0, (foot, top))
        self.assertGreater(top, 2.0 * foot, (foot, top))
        water["agent_hand_ripples"] = 0.0
        self.assertAlmostEqual(added((2.6,))[0], 0.0, delta=0.01)  # glass

    def test_a_low_sun_lays_a_lane_of_its_glow_on_the_water(self) -> None:
        """It comes on towards the viewer under the sun alone, in bands; and with no more than the water's ``sheen``."""
        _ = self.lake()
        view = str(hand.look(stand=(0, -9, 4.0), toward=(0, 2, 0.0), lens=28, size=SIZE)["view"])
        _ = self.do({"do": "sky", "colours": [[0, "#ffb060"], [0.1, "#ffb060"], [0.14, "#404a60"], [1, "#404a60"]], "texture": 512},
                    {"do": "light", "side": 180, "height": 12, "glow": 0, "haze": 0}, view=view)
        water = bpy.data.objects["Water"]
        x, y = (int(v) for v in _eyes.held(view).view.project(np.array([[0.0, 1.0, water.location.z]]))[0][0])

        def warm(sheen: float, lane: float) -> tuple[Any, Any]:
            water["agent_hand_sheen"] = sheen
            with unittest.mock.patch.object(_water, "_LANE", (*_water._LANE[:2], lane)):
                seen = self.seen(view)
            return tuple(seen[y - 25:y + 26, x + off - 12:x + off + 13, 0] - seen[y - 25:y + 26, x + off - 12:x + off + 13, 2] for off in (0, 110))

        for sheen, much in ((1.0, 0.1), (0.0, 0.0)):
            (under, beside), (under_was, beside_was) = warm(sheen, 1.0), warm(sheen, 0.0)
            gain = (under - under_was).mean(axis=1)
            if much:
                self.assertGreater(float(gain.max()), much)
                self.assertGreater(float(np.ptp(gain)), 0.5 * float(gain.max()))  # bands
                self.assertLess(float((beside - beside_was).mean()), 0.25 * float(gain.mean()))
            else:
                self.assertEqual(float(np.abs(under - under_was).max()), 0.0)

    def test_what_is_seen_in_water_steeply_has_the_hue_of_the_high_sky(self) -> None:
        """An evening's gold does not end in one step at blue green water: it goes there by way of the blue above it."""
        _ = self.lake()
        low, steep = (str(hand.look(stand=stand, toward=(0, 2, 0.0), lens=35, size=SIZE)["view"]) for stand in ((0, -12, 1.4), (0, -7, 5.0)))
        _ = self.do({"do": "sky", "colours": [[0, "#ff9040"], [0.48, "#ff9040"], [0.52, "#5060b0"], [1, "#5060b0"]], "texture": 512},
                    {"do": "light", "side": 20, "height": 60, "glow": 0, "haze": 0}, view=low)
        warm: dict[str, list[float]] = {}
        for view in (low, steep):
            x, y = (int(v) for v in _eyes.held(view).view.project(np.array([[0.0, 2.0, bpy.data.objects["Water"].location.z]]))[0][0])
            for much in (0.0, _water._COOLED):
                with unittest.mock.patch.object(_water, "_COOLED", much):
                    spot = self.seen(view)[y - 4:y + 5, x - 30:x + 31]
                warm.setdefault(view, []).append(float(np.mean(spot[..., 0] - spot[..., 2])))
        self.assertAlmostEqual(warm[low][1], warm[low][0], delta=0.01)
        self.assertLess(warm[steep][1], warm[steep][0] - 0.05, warm)

    def test_what_far_water_mirrors_can_be_told(self) -> None:
        """Two posts on the far shore stand in the water as two, with a gap between them."""
        _ = self.lake()
        for name, x in (("Left", -1.1), ("Right", 1.1)):
            _ = ball(name, at=(x, 9.0, 1.0), radius=0.7)
        view = str(hand.look(stand=(0, -9, 1.4), toward=(0, 9, 0.0), lens=50, size=SIZE)["view"])
        _ = self.do({"do": "sky", "colours": ["#e0f0ff", "#4080d0"], "texture": 512}, {"do": "paint", "all": True, "on": ["Left", "Right"], "colour": "#ff0000"},
                    {"do": "light", "side": 20, "height": 40, "glow": 0}, view=view)
        eye = hand._eyes.held(view).view
        level = bpy.data.objects["Water"].location.z + float(bpy.data.objects["Water"].data.vertices[0].co.z)
        spots = eye.project(np.array([[x, 9.0, 2.0 * level - 1.0] for x in (-1.1, 0.0, 1.1)]))[0].astype(np.int64)
        seen = self.seen(view)
        red = [float((seen[y - 3:y + 4, x - 3:x + 4, 0] - seen[y - 3:y + 4, x - 3:x + 4, 2]).mean()) for x, y in spots]
        self.assertGreater(min(red[0], red[2]) - red[1], 0.35, red)

    def test_a_shallow_place_is_told_of(self) -> None:
        _ = plane()
        top = self.canvas(across=20.0, view="top")
        _ = self.do({"do": "land", "area": [[100, 100], [300, 100], [300, 300], [100, 300]], "by": -1, "on": "Ground"}, view=top)
        told = self.do({"do": "water", "at": [200, 200], "rise": 0.02, "on": "Ground", "texture": 256}, view=top)
        self.assertIn("shore", " ".join(told["notes"]))

    def test_water_falls_down_the_cliff(self) -> None:
        cliff = self.hewn()
        view = self.canvas(across=40.0)
        told = self.do({"do": "fall", "path": [[200, 108], [205, 200], [200, 296]], "width": [20, 34], "on": "Cliff"}, view=view)["steps"][0]
        self.assertEqual(told["on"], "Cliff")
        fall = places(bpy.data.objects["Fall"])
        self.assertAlmostEqual(np.ptp(fall[:, 2]), 19.0, delta=2.5)
        # In front of the rock everywhere, and not far off it.
        ahead = places(cliff)[:, 1].min()
        self.assertLess(fall[:, 1].min(), ahead + 1.5)
        self.assertTrue(toon.settings_of(bpy.data.objects["Fall"]))
        _ = hand.undo()
        self.assertNotIn("Fall", bpy.data.objects)
        with self.assertRaisesRegex(ValueError, "path"):
            _ = self.do({"do": "fall", "path": [[200, 108], [201, 109]], "on": "Cliff"}, view=view)

    def test_a_fall_begins_at_the_edge_of_the_rock(self) -> None:
        """Drawn from above it, water would hang in the air."""
        view = self.canvas()
        _ = self.do({"do": "add", "kind": "BOX", "at": [200, 200], "metres": [2.0, 1.0, 1.6], "name": "Cliff"}, view=view)
        edge = float(hand._eyes.held(view).view.project(np.array([[0.0, -0.5, 0.8]]))[0][0, 1])
        told = self.do({"do": "fall", "path": [[200, edge - 30], [200, edge + 60], [200, edge + 130]], "width": 30, "on": "Cliff", "foam": 0, "mist": 0, "strands": 0},
                       view=view)
        self.assertAlmostEqual(told["steps"][0]["lip"][1], edge, delta=4.0)
        self.assertIn("edge", " ".join(told["notes"]))
        self.assertLess(float(places(bpy.data.objects["Fall"])[:, 2].max()), 0.9)

    def test_a_fall_is_white_and_blue_with_ragged_sides(self) -> None:
        _ = self.hewn()
        view = self.canvas(across=40.0)
        _ = self.do({"do": "fall", "path": [[200, 108], [200, 200], [200, 296]], "width": 40, "on": "Cliff", "strands": 0, "foam": 0, "mist": 0}, view=view)
        seen = self.seen(view, mode="FLAT")
        inside = seen[130:260, 190:210].reshape(-1, 3)
        blue = (inside[:, 2] - inside[:, 0]) > 0.15
        self.assertGreater(float(blue.mean()), 0.12)
        self.assertGreater(float((inside.min(axis=1) > 0.9).mean()), 0.12)
        fall = places(bpy.data.objects["Fall"]).reshape(-1, 11, 3) if len(bpy.data.objects["Fall"].data.vertices) % 11 == 0 else None
        if fall is not None:
            self.assertGreater(float(np.ptp(fall[:, 0, 0])), 0.1)

    def test_foam_is_white_and_billows(self) -> None:
        """With every puff blue but for its top, their sides ran together into the steps of a stair."""
        _ = self.hewn()
        view = self.canvas(across=40.0)
        white = []
        for seed in range(3):
            _ = self.do({"do": "fall", "path": [[200, 108], [200, 200], [200, 296]], "width": 60, "on": "Cliff", "strands": 0, "mist": 0, "foam": 1.5, "seed": seed}, view=view)
            foot = int(np.ceil(float(hand._eyes.held(view).view.project(places(bpy.data.objects["Fall"]))[0][:, 1].max())))
            inside = self.seen(view, mode="FLAT")[foot - 12:foot - 3, 185:215].reshape(-1, 3)
            white.append(float((inside.min(axis=1) > 0.85).mean()))
            _ = hand.undo()
        self.assertGreater(float(np.mean(white)), 0.6, white)

    def test_a_shore_is_no_dark_fold(self) -> None:
        """Water meets the land at a slant all along its shore; that is not a corner where light is lost."""
        ground = plane(size=40.0)
        for vertex in ground.data.vertices:
            vertex.co.z = -2.0 if vertex.co.xy.length < 12.0 else 0.4
        ground.data.update()
        eye = {"stand": (0.0, -30.0, 6.0), "toward": (0.0, 0.0, 0.0), "lens": 35, "size": (480, 270)}
        view = str(hand.look(**eye)["view"])
        _ = self.do({"do": "water", "at": [240, 135]}, view=view)
        lit: Any = importlib.import_module("agent.hand._lit")
        folds = lit.hollows

        def none(sight: Any, covered: Any, normals: Any) -> Any:
            return np.zeros_like(folds(sight, covered, normals))

        try:
            whole = self.seen(view)
            lit.hollows = none
            without = self.seen(view)
        finally:
            lit.hollows = folds
        flat = self.seen(view, mode="FLAT")
        water = (flat[..., 2] > flat[..., 0] + 0.2) & (np.arange(270)[:, None] > 100)
        self.assertGreater(int(water.sum()), 2000)
        self.assertLess(float(np.abs(whole - without)[water].mean()), 0.004)

    def test_water_breaks_on_what_is_put_into_it_later(self) -> None:
        ground = plane(size=40.0)
        for vertex in ground.data.vertices:
            vertex.co.z = -2.0 if vertex.co.xy.length < 12.0 else 0.4
        ground.data.update()
        view = str(hand.look(view="top", at=(0, 0, 0), across=16.0, size=SIZE)["view"])  # 25 pixels a metre, all of it water
        _ = self.do({"do": "water", "at": [200, 5], "rise": 1.9, "shore": 1.0}, view=view)
        still = self.seen(view)
        bpy.ops.mesh.primitive_cylinder_add(vertices=48, radius=1.5, depth=4.0, location=(0.0, 0.0, 0.0))
        post = bpy.context.object
        assert post is not None

        def ring(change: Any, x: float) -> Any:
            """How much whiter it is just beside the post, in sixteen parts of the way round."""
            turns = np.arange(320) / 320.0 * 2.0 * np.pi
            beside = [change[(200 + away * np.sin(turns)).astype(int), (x + away * np.cos(turns)).astype(int)].mean(axis=-1) for away in (38.5, 39.5, 40.5, 41.5)]
            return np.mean(beside, axis=0).reshape(16, 20).mean(axis=1)

        broken = self.seen(view) - still
        white = ring(broken, 200.0)
        # Foam just beside it, that comes and goes: a ring that is white all the way round is drawn with compasses.
        self.assertGreater(float(white.mean()), 0.1, white)
        self.assertGreater(float(white.max()), 1.6 * float(white.min()), white)
        self.assertLess(float(np.abs(broken[200, 300:380]).mean()), 0.02)  # and nothing further off
        post.location.x += 4.0
        bpy.context.view_layer.update()
        moved = self.seen(view) - still
        self.assertLess(float(np.abs(moved[200, 150:200]).mean()), 0.02)
        self.assertGreater(float(ring(moved, 300.0).mean()), 0.1)

    def basin(self, *, clear: float = 1.0, **more: Any) -> tuple[str, dict[str, Any]]:
        """A round basin whose floor slopes from its middle, two metres deep, to its shore. Seen from above."""
        ground = plane(size=40.0, cuts=160)
        for vertex in ground.data.vertices:
            vertex.co.z = -2.0 + 0.2 * vertex.co.xy.length
        ground.data.update()
        view = str(hand.look(view="top", at=(0, 0, 0), across=24.0, size=SIZE)["view"])  # 17 pixels a metre
        _ = self.do({"do": "paint", "all": True, "on": "Ground", "colour": "#808080"}, {"do": "light", "side": 20, "height": 70, "glow": 0, "haze": 0}, view=view)
        told = self.do({"do": "water", "at": [366, 200], "rise": 0.0, "on": "Ground", "texture": 512, "clear": clear, "mirror": 0, **more}, view=view)["steps"][0]
        return view, told

    def test_the_bed_shows_through_shallow_water_and_not_through_deep(self) -> None:
        view, _told = self.basin(clear=0.6, shore=0.0)
        shown = []
        for colour in ("#808080", "#ff2010"):
            _ = self.do({"do": "paint", "all": True, "on": "Ground", "colour": colour}, view=view)
            shown.append(self.seen(view))
        change = np.abs(shown[1] - shown[0]).max(axis=2)
        shallow, deep = float(change[190:210, 340:352].mean()), float(change[190:210, 190:210].mean())
        self.assertGreater(shallow, 0.12)
        self.assertLess(deep, 0.25 * shallow)

    def test_water_made_before_one_could_see_into_it_looks_as_it_did(self) -> None:
        view, _told = self.basin(clear=0.6, shore=0.0)
        del bpy.data.objects["Water"]["agent_hand_clear"]
        shown = []
        for colour in ("#808080", "#ff2010"):
            _ = self.do({"do": "paint", "all": True, "on": "Ground", "colour": colour}, view=view)
            shown.append(self.seen(view))
        self.assertLess(float(np.abs(shown[1] - shown[0])[190:210, 340:352].max()), 0.02)

    def test_foam_lies_along_as_much_of_the_shore_as_told(self) -> None:
        shares = []
        for surf in (0.0, 0.3, 1.0):
            empty()
            _ = self.basin(shore=1.0, surf=surf)
            picture = next(entry for entry in bpy.data.images if entry.alpha_mode == 'CHANNEL_PACKED')
            values = np.empty(len(picture.pixels), dtype=np.float32)
            picture.pixels.foreach_get(values)
            foam = values.reshape(picture.size[1], picture.size[0], 4)[..., 3]
            down, across = np.mgrid[:foam.shape[0], :foam.shape[1]] + 0.5
            turn = np.arctan2(down - 0.5 * foam.shape[0], across - 0.5 * foam.shape[1])
            shares.append(float(np.mean([foam[np.abs(turn - at) < 0.02].max() > 0.5 for at in np.linspace(-3.0, 3.0, 120)])))
        self.assertLess(shares[0], 0.05, shares)
        self.assertTrue(0.1 < shares[1] < 0.6, shares)
        self.assertGreater(shares[2], 0.9, shares)
        with self.assertRaisesRegex(ValueError, "surf"):
            _ = self.basin(surf=2.0)

    def test_reeds_make_no_foam(self) -> None:
        _ = self.basin(shore=1.0, surf=0.0)
        view = str(hand.look(view="top", at=(0, 0, 0), across=8.0, size=SIZE)["view"])
        bpy.ops.mesh.primitive_cylinder_add(vertices=24, radius=0.6, depth=4.0, location=(0.0, 0.0, 0.0))
        reed = bpy.context.object
        assert reed is not None
        broken = self.seen(view)
        _ = reed.data.attributes.new(_work.SHEER, 'FLOAT', 'POINT')
        calm = self.seen(view)
        ring = slice(190, 211), slice(232, 238)
        self.assertGreater(float((broken - calm)[ring].mean()), 0.1)

    def test_foam_drifts_the_way_water_flows(self) -> None:
        bpy.ops.mesh.primitive_cylinder_add(vertices=24, radius=0.8, depth=4.0, location=(0.0, 0.0, 0.0))
        post = bpy.context.object
        assert post is not None
        view, _told = self.basin(shore=1.0, surf=0.0, flow=[[60, 200], [200, 200], [340, 200]])
        run = self.seen(view)
        post.hide_set(True)
        still = self.seen(view)
        white = (run - still).mean(axis=2)[188:213]
        self.assertGreater(float(white[:, 225:275].mean()), 0.03)
        self.assertLess(float(np.abs(white[:, 125:175]).mean()), 0.2 * float(white[:, 225:275].mean()))
        with self.assertRaisesRegex(ValueError, "flow"):
            _ = self.do({"do": "water", "at": [366, 200], "on": "Ground", "texture": 64, "flow": [[200, 100], [200, 50]]},
                        view=str(hand.look(stand=(0, -7, 1.6), toward=(0, 9, 3.0), lens=35, size=SIZE)["view"]))

    def test_a_river_is_streaked_the_way_it_flows(self) -> None:
        """Sky and its own colour lie in long streaks that go with it, whichever way that is."""
        steps = []
        for flow in ([[60, 200], [200, 200], [340, 200]], [[200, 60], [200, 200], [200, 340]]):
            empty()
            view, _told = self.basin(shore=0.5, surf=0.0, mirror=3.0, texture=256, flow=flow)
            _ = self.do({"do": "sky", "colours": ["#ffd0a0", "#ffd0a0"], "texture": 512}, view=view)
            ruffled = self.seen(view)
            bpy.data.objects["Water"]["agent_hand_ripples"] = 0.0
            streaks = blurred((self.seen(view) - ruffled).mean(axis=2), 10)[120:281, 120:281]  # ripples go, for they lie across the view
            self.assertGreater(float(streaks.std()), 0.01)
            steps.append((float(np.abs(np.diff(streaks, axis=0)).mean()), float(np.abs(np.diff(streaks, axis=1)).mean())))
        # What lies across the view stays when the river is turned; the streaks turn with it.
        (down, along), (down_, along_) = steps
        self.assertGreater(down, 1.2 * along, steps)
        self.assertGreater(along_, 1.2 * down_, steps)
        self.assertGreater(along_ / down_, 1.7 * along / down, steps)

    def test_a_bank_lies_along_the_shore(self) -> None:
        view, told = self.basin(shore=0.0)
        got = self.do({"do": "bank", "width": 1.5, "colour": "#d0c0a0", "earth": "#805030"}, view=view)["steps"][0]
        self.assertEqual((got["along"], got["on"]), ("Water", "Ground"))
        bank = places(bpy.data.objects["Bank"])
        away = np.hypot(bank[:, 0], bank[:, 1])
        self.assertTrue(((away > 10.0 - 8.0) & (away < 10.0 + 4.0)).all(), (away.min(), away.max()))
        # Some of it lies over the water and some under it, and all of it on the ground or a little over that.
        self.assertGreater(float((bank[:, 2] > told["level"]).mean()), 0.15)
        self.assertGreater(float((bank[:, 2] < told["level"]).mean()), 0.15)
        over = bank[:, 2] - (-2.0 + 0.2 * away)
        self.assertGreater(float(over.min()), -0.2)
        self.assertLess(float(over.max()), 1.0)
        turn = np.arctan2(bank[:, 1], bank[:, 0])[bank[:, 2] > told["level"]]
        self.assertGreater(len(np.unique(np.floor(turn / 0.2))), 28)  # all the way round
        _ = hand.undo()
        self.assertNotIn("Bank", bpy.data.objects)

    def test_a_bank_goes_over_into_the_ground(self) -> None:
        """At its upper edge it has the ground's own colour, and is lit as that is: no ribbon on the grass."""
        view, _told = self.basin(shore=0.0)
        _ = self.do({"do": "paint", "all": True, "on": "Ground", "colour": "#40a020"}, view=view)
        ground = bpy.data.objects["Ground"]
        ground.data.attributes.new(_work.SHEER, 'FLOAT', 'POINT').data.foreach_set("value", np.full(len(ground.data.vertices), 0.3, dtype=np.float32))
        _ = self.do({"do": "bank", "width": 1.5, "colour": "#d0c0a0", "earth": "#805030", "stones": 0}, view=view)
        mesh = bpy.data.objects["Bank"].data
        bank = places(bpy.data.objects["Bank"])
        away = np.hypot(bank[:, 0], bank[:, 1])
        deep = np.empty(len(bank), dtype=np.float32)
        values = np.empty(4 * len(bank), dtype=np.float32)
        mesh.color_attributes[0].data.foreach_get("color_srgb", values)
        mesh.attributes[_work.SHEER].data.foreach_get("value", deep)
        green = values.reshape(-1, 4)[:, 1] - values.reshape(-1, 4)[:, 0]
        rim, shore = away > np.quantile(away, 0.99), np.abs(away - 10.0) < 0.2
        self.assertGreater(float(green[rim].mean()), 0.3)
        self.assertLess(float(green[shore].mean()), 0.0)
        self.assertGreater(float(deep[rim].mean()), 0.2)
        self.assertLess(float(deep[shore].mean()), 0.05)

    def test_a_bank_lies_where_told(self) -> None:
        view, _told = self.basin(shore=0.0)
        _ = self.do({"do": "bank", "width": 1.0, "area": [[300, 100], [399, 100], [399, 300], [300, 300]]}, view=view)
        self.assertGreater(float(places(bpy.data.objects["Bank"])[:, 0].min()), 4.0)
        for wrong, why in (({"area": [[190, 190], [210, 190], [200, 210]]}, "area"), ({"water": "Ground"}, "water"), ({"width": -1}, "width"), ({"bars": 2}, "bars"),
                           ({"on": "Nothing"}, "Nothing")):
            with self.subTest(wrong=wrong), self.assertRaisesRegex(ValueError, why):
                _ = self.do({"do": "bank", **wrong}, view=view)
        _ = bpy.data.objects.remove(bpy.data.objects["Water"])
        with self.assertRaisesRegex(ValueError, "water"):
            _ = self.do({"do": "bank"}, view=view)

    def test_gravel_lies_as_much_as_told(self) -> None:
        view, _told = self.basin(shore=0.0)
        shares = []
        for bars in (0.0, 0.5, 1.0):
            shares.append(float(self.do({"do": "bank", "bars": bars}, view=view)["steps"][0]["bars"]))
            _ = hand.undo()
        self.assertLess(shares[0], 0.05, shares)
        self.assertTrue(0.25 < shares[1] < 0.75, shares)
        self.assertGreater(shares[2], 0.95, shares)

    def test_what_stands_just_above_water_is_wet(self) -> None:
        ground = plane(size=40.0)
        for vertex in ground.data.vertices:
            vertex.co.z = -2.0 if vertex.co.xy.length < 12.0 else 0.4
        ground.data.update()
        top = str(hand.look(view="top", at=(0, 0, 0), across=16.0, size=SIZE)["view"])
        told = self.do({"do": "water", "at": [200, 5], "rise": 1.9, "shore": 1.0}, view=top)["steps"][0]
        bpy.ops.mesh.primitive_cube_add(size=4.0, location=(0.0, 0.0, told["level"]))
        view = str(hand.look(view="front", at=(0, 0, told["level"]), across=6.0, size=SIZE)["view"])  # 67 pixels a metre
        seen = self.seen(view).mean(axis=2)
        self.assertLess(float(seen[190:198, 150:250].mean()), 0.85 * float(seen[90:130, 150:250].mean()))

    def test_mist_stands_over_the_foot_of_a_fall(self) -> None:
        _ = self.hewn()
        view = self.canvas(across=40.0)
        step = {"do": "fall", "path": [[200, 108], [205, 200], [200, 296]], "width": [20, 34], "on": "Cliff"}
        _ = self.do({**step, "mist": 0}, view=view)
        clear = self.seen(view)
        _ = hand.undo()
        _ = self.do({**step, "mist": 2}, view=view)
        change = (self.seen(view) - clear).mean(axis=2)
        beside = change[255:300, 150:180]  # rock left of where it lands
        self.assertGreater(float(beside.max()), 0.08)
        self.assertLess(float(np.abs(change[60:150, 60:140]).max()), 0.02)  # nothing of it high up
        fall = bpy.data.objects["Fall"]
        fall.location.x += 6.0  # it goes where the water goes
        bpy.context.view_layer.update()
        self.assertGreater(float((self.seen(view) - clear).mean(axis=2)[255:300, 275:300].max()), 0.05)

    def test_white_water_has_the_colour_of_the_light(self) -> None:
        _ = self.hewn()
        view = self.canvas(across=40.0)
        _ = self.do({"do": "fall", "path": [[200, 108], [205, 200], [200, 296]], "width": [30, 40], "on": "Cliff", "mist": 0},
                    {"do": "light", "side": 20, "height": 40, "colour": "#ffffff"}, view=view)
        warmth = []
        for colour in ("#ffffff", "#ff9040"):
            _ = self.do({"do": "light", "colour": colour}, view=view)
            here = self.seen(view)[150:250, 196:208].reshape(-1, 3).mean(axis=0)
            warmth.append(float(here[0] - here[2]))
        self.assertGreater(warmth[1], warmth[0] + 0.08, warmth)

    def test_a_sweep_streams_along_its_path(self) -> None:
        _ = plane(size=4.0)
        view = str(hand.look(stand=(0, 0, 1.6), toward=(0, 10, 4.0), lens=24, size=(480, 270))["view"])
        _ = self.do({"do": "sky", "colours": ["#4080d0"], "texture": 2048}, view=view)
        before = self.seen(view, mode="FLAT")
        step = {"do": "cloud", "kind": "SWEEP", "path": [[80, 60], [240, 90], [400, 150]], "width": [70, 30]}
        share = []
        for much in (0.3, 0.9):
            _ = self.do({**step, "much": much}, view=view)
            changed = np.abs(self.seen(view, mode="FLAT") - before).max(axis=-1) > 0.05
            share.append(int(changed.sum()))
            rows, columns = np.nonzero(changed)
            line = np.interp(columns, [80, 240, 400], [60, 90, 150])
            self.assertLess(float(np.percentile(np.abs(rows - line), 98)), 70)
            wide = [float(np.ptp(rows[(columns > a) & (columns < a + 60)])) for a in (110, 320)]
            self.assertGreater(wide[0], wide[1])  # narrower where it was asked to be
            _ = hand.undo()
            np.testing.assert_array_equal(self.seen(view, mode="FLAT"), before)
        self.assertGreater(share[1], 1.2 * share[0], share)
        for wrong, word in (({"high": 40}, "high"), ({"width": []}, "width"), ({"kind": "WISP"}, "width"), ({"much": 2}, "much")):
            with self.subTest(wrong=wrong), self.assertRaisesRegex(ValueError, word):
                _ = self.do({**step, **wrong}, view=view)

    def test_a_cloud_with_a_body_is_lit_from_the_sun(self) -> None:
        _ = plane(size=4.0)
        view = str(hand.look(stand=(0, 0, 1.6), toward=(0, 10, 4.0), lens=24, size=(480, 270))["view"])
        step = {"do": "cloud", "kind": "CUMULUS", "path": [[90, 80], [390, 80]], "width": 90, "much": 0.9, "colour": "#ffffff", "shade": "#203060", "seed": 2}
        bright = []
        for sun in ([20, 60], [460, 60]):
            _ = self.do({"do": "light", "at": sun}, {"do": "sky", "colours": ["#4080d0"], "texture": 2048}, view=view)
            before = self.seen(view, mode="FLAT")
            _ = self.do({**step, "melt": 0.0}, view=view)
            after = self.seen(view, mode="FLAT")
            changed = np.abs(after - before).max(axis=-1) > 0.05
            rows, columns = np.nonzero(changed)
            self.assertGreater(len(rows), 4000)
            self.assertLessEqual(float(np.abs(rows - 80.0).max()), 1.5 * 45.0 + 2.0)
            self.assertTrue(60 < columns.min() and columns.max() < 420, (columns.min(), columns.max()))
            light = after[rows, columns].mean(axis=-1)
            bright.append(float(columns[light > np.percentile(light, 75)].mean()))
            _ = hand.undo()
            np.testing.assert_array_equal(self.seen(view, mode="FLAT"), before)
        self.assertLess(bright[0] + 20.0, bright[1])

        # The sun is on the right now. What melts takes the tone of the sky behind it where it lies in the shade, and there alone.
        far = []
        for melt in (0.0, 0.9):
            _ = self.do({**step, "melt": melt}, view=view)
            after = self.seen(view, mode="FLAT")
            dark, light_ = after[changed].mean(axis=-1) < np.percentile(after[changed].mean(axis=-1), 25), after.max()
            far.append((float(np.abs(after - before)[changed].mean()), float(light_), int(dark.sum())))
            _ = hand.undo()
        self.assertLess(far[1][0], 0.9 * far[0][0], far)
        self.assertGreater(far[1][1], far[0][1] - 0.05, far)

        for wrong, word in (({"high": 40}, "high"), ({"lump": 2}, "lump"), ({"crisp": -1}, "crisp"), ({"melt": 2}, "melt"), ({"much": 2}, "much"),
                            ({"kind": "SWEEP", "lump": 0.3}, "CUMULUS"), ({"kind": "SWEEP", "melt": 0.3}, "CUMULUS")):
            with self.subTest(wrong=wrong), self.assertRaisesRegex(ValueError, word):
                _ = self.do({**step, **wrong}, view=view)

    def test_a_cloud_goes_on_beyond_the_picture(self) -> None:
        """What reaches over the border is no other cloud for being seen in part: it is the one a wider picture shows, not cut off there."""
        _ = plane(size=4.0)
        view = str(hand.look(stand=(0, 0, 1.6), toward=(0, 10, 4.0), lens=24, size=(480, 270))["view"])
        _ = self.do({"do": "light", "at": [400, 60]}, {"do": "sky", "colours": ["#4080d0"], "texture": 2048}, view=view)
        before = self.seen(view, mode="FLAT")
        _ = self.do({"do": "cloud", "kind": "CUMULUS", "path": [[-120, 10], [220, 30]], "width": 140, "much": 0.9, "seed": 4}, view=view)
        changed = np.abs(self.seen(view, mode="FLAT") - before).max(axis=-1) > 0.05
        self.assertGreater(float(changed[:60, 0].mean()), 0.3)
        self.assertGreater(float(changed[0, :180].mean()), 0.3)
        wide = str(hand.look(stand=(0, 0, 1.6), toward=(0, 10, 4.0), lens=14, size=(480, 270))["view"])
        full = self.seen(wide, mode="FLAT")
        _ = hand.undo()
        there = np.abs(full - self.seen(wide, mode="FLAT")).max(axis=-1) > 0.05
        rows, columns = np.nonzero(there)
        # It ends by itself, a little at each of its rows and columns, and not all at once.
        self.assertGreater(int(columns.min()), 0)
        self.assertGreater(int(rows.min()), 0)
        self.assertLess(int(there[:, columns.min()].sum()), 0.35 * int(there.sum(axis=0).max()))
        self.assertLess(int(there[rows.min()].sum()), 0.35 * int(there.sum(axis=1).max()))

    def test_a_sky_has_other_colours_round_the_sun(self) -> None:
        _ = plane(size=4.0)
        view = str(hand.look(stand=(0, 0, 1.6), toward=(0, 10, 4.0), lens=24, size=(480, 270))["view"])
        plain = {"do": "sky", "colours": ["#2040a0"], "texture": 2048}
        _ = self.do({"do": "light", "at": [380, 60]}, plain, view=view)
        before = self.seen(view, mode="FLAT")
        _ = self.do({**plain, "sunward": [[0, "#ffd080", 1], [12, "#ffb070", 0.6], [25, "#c08080", 0]]}, view=view)
        after = self.seen(view, mode="FLAT")
        np.testing.assert_allclose(after[60, 380], np.array((0xFF, 0xD0, 0x80)) / 255.0, atol=0.03)
        warm = after[60, 380:60:-1, 0] - after[60, 380:60:-1, 2]
        self.assertLess(float(np.diff(warm).max()), 0.03)  # less and less, with no ring to be seen
        np.testing.assert_allclose(after[:100, :60], before[:100, :60], atol=0.012)
        for wrong in ([[0, "#ffffff", 1]], [[0, "#ffffff"], [9, "#ffffff"]], [[9, "#ffffff", 1], [0, "#ffffff", 0]], [[0, "#ffffff", 2], [9, "#ffffff", 0]], "red"):
            with self.subTest(wrong=wrong), self.assertRaisesRegex((TypeError, ValueError), "sunward"):
                _ = self.do({**plain, "sunward": wrong}, view=view)

    def test_a_cloud_stands_on_its_line(self) -> None:
        eye = {"stand": (0, 0, 1.6), "toward": (0, 10, 4.0), "lens": 24, "size": (480, 270)}
        _ = plane(size=4.0)
        view = str(hand.look(**eye)["view"])
        with self.assertRaisesRegex(ValueError, "sky"):
            _ = self.do({"do": "cloud", "path": [[100, 120], [300, 120]]}, view=view)
        _ = self.do({"do": "sky", "colours": ["#4080d0"], "texture": 2048}, view=view)
        before = self.seen(view, mode="FLAT")
        for kind, high in (("BILLOW", 70), ("WISP", 30)):
            with self.subTest(kind=kind):
                _ = self.do({"do": "cloud", "path": [[100, 120], [300, 120]], "high": high, "kind": kind}, view=view)
                changed = np.abs(self.seen(view, mode="FLAT") - before).max(axis=-1) > 0.1
                self.assertGreater(int(changed.sum()), 600)
                rows, columns = np.nonzero(changed)
                self.assertGreater(int(rows.min()), 120 - 1.5 * high - 6)
                self.assertLess(int(np.percentile(rows, 98)), 134)
                self.assertTrue(70 < columns.min() and columns.max() < 330, (columns.min(), columns.max()))
                _ = hand.undo()
                np.testing.assert_array_equal(self.seen(view, mode="FLAT"), before)


class Finished(Case):
    """What things are made of, and the trims on them."""

    def test_no_seam_shows_through_a_finish(self) -> None:
        """What a finish paints goes on past the edges of the pieces it is laid out in, or the old colour shines through there."""
        from agent.hand import _finish
        view = self.canvas(across=0.6)
        ring_ = [[200 + 90 * math.cos(k * math.pi / 12), 200 + 90 * math.sin(k * math.pi / 12)] for k in range(24)]
        _ = self.do({"do": "form", "outline": ring_, "thick": 60, "name": "Gem", "colour": "#40d0c8"}, {"do": "finish", "on": "Gem", "kind": "GEM"}, view=view)
        obj = bpy.data.objects["Gem"]
        settings = toon.settings_of(obj)
        assert settings is not None and isinstance(settings.base_color, str) and isinstance(settings.ilm, str)
        for name, channels in ((settings.base_color, 3), (settings.ilm, 1)):
            with self.subTest(picture=name):
                image = bpy.data.images[name]
                size = image.size[0]
                values = np.empty(size * size * image.channels, dtype=np.float32)
                image.pixels.foreach_get(values)
                values = values.reshape(size, size, -1)[..., :channels]
                covered = np.zeros((size, size), dtype=np.bool_)
                covered.ravel()[_finish._laid(obj, obj.data.uv_layers.active.name, size).texels] = True
                self.assertLess(float(covered.mean()), 0.99)
                beside = np.zeros_like(covered)
                nearest = np.full((size, size), 9.0)
                for down, right in ((-1, -1), (-1, 1), (1, -1), (1, 1), (0, 1), (0, -1), (1, 0), (-1, 0)):
                    there = np.roll(covered, (down, right), axis=(0, 1)) & ~covered
                    beside |= there
                    off = np.abs(np.roll(values, (down, right), axis=(0, 1)) - values).max(axis=2)
                    nearest[there] = np.minimum(nearest[there], off[there])
                self.assertLess(float(nearest[beside].max()), 0.12)

    def test_each_kind_has_its_own_look(self) -> None:
        from agent.hand._finish import KINDS
        view = self.canvas()
        for kind in KINDS:
            with self.subTest(kind=kind):
                _ = self.do({"do": "add", "kind": "BALL", "at": [200, 200], "size": 200, "name": kind, "colour": "#a06040"}, {"do": "finish", "on": kind, "kind": kind}, view=view)
                settings = toon.settings_of(bpy.data.objects[kind])
                assert settings is not None
                self.assertIsInstance(settings.base_color, str)
                shadow = np.array(settings.shadow_tint[:3])
                if kind == "GLOW":
                    np.testing.assert_allclose(shadow, 1.0)
                else:
                    self.assertLess(float(shadow.min()), 0.9)
                    self.assertGreater(float(np.ptp(shadow)), 0.02)  # a shade has a hue of its own
                _ = self.do({"do": "remove", "on": kind}, view=view)

    def test_metal_shines_and_cloth_does_not(self) -> None:
        view = self.canvas()
        light: dict[str, Any] = {"do": "light", "side": 20, "height": 40, "glow": 0}
        found = {}
        for kind in ("METAL", "CLOTH"):
            _ = self.do({"do": "add", "kind": "BALL", "at": [200, 200], "size": 200, "name": kind, "colour": "#a07830"}, {"do": "finish", "on": kind, "kind": kind}, light, view=view)
            found[kind] = float(np.percentile(self.seen(view)[120:280, 120:280].min(axis=-1), 99.5))
            _ = self.do({"do": "remove", "on": kind}, view=view)
        self.assertGreater(found["METAL"], found["CLOTH"] + 0.15, found)

    def test_folds_are_painted_and_a_smooth_cloth_is_not(self) -> None:
        """The light passes over pleats, so their shade is in the colours: about as dark on blue as on white, and none where they run out."""
        view = self.canvas()
        for name, colour, pleats in (("White", "#f4f0e8", 14), ("Blue", "#3a50c0", 14), ("Plain", "#f4f0e8", 0)):
            with self.subTest(name=name):
                _ = self.do({"do": "revolve", "profile": [[180, 100], [90, 300]], "axis": [[200, 60], [200, 340]], "close": False, "sides": 160, "name": name, "colour": colour,
                             **({"pleats": pleats, "fold": 22} if pleats else {})}, {"do": "finish", "on": name, "kind": "CLOTH", "corners": 1}, view=view)
                seen = self.seen(view, mode="FLAT").mean(axis=-1)
                hem, waist = seen[270:285, 130:270].mean(axis=0), seen[102:105, 190:210].mean(axis=0)
                deep = hem < 0.86 * np.percentile(hem, 90)
                if pleats:
                    self.assertGreater(int((np.diff(deep.astype(int)) == 1).sum()), 2)  # one shade in each pleat
                    self.assertTrue(0.15 < float(deep.mean()) < 0.6, deep.mean())
                    self.assertGreater(float(waist.min() / waist.max()), 0.9)
                else:
                    self.assertFalse(bool(deep.any()))
                bpy.data.objects.remove(bpy.data.objects[name])

    def test_the_shade_of_a_fold_is_a_wedge_with_a_clean_border(self) -> None:
        """It comes to a point where the fold begins and is wide at the hem, and goes from light to dark within a few pixels."""
        view = self.canvas()
        _ = self.do({"do": "revolve", "profile": [[180, 60], [90, 340]], "axis": [[200, 40], [200, 360]], "close": False, "sides": 200, "name": "Cloth", "colour": "#f4f0e8",
                     "pleats": 9, "fold": 30}, {"do": "finish", "on": "Cloth", "kind": "CLOTH", "corners": 1, "width": 0}, view=view)
        seen = self.seen(view, mode="FLAT").mean(axis=-1)
        wide, soft = {}, {}
        for row in range(100, 331, 10):
            half = round(0.8 * (20 + 90 * (row - 60) / 280))
            line = seen[row, 200 - half:200 + half]
            light = float(np.percentile(line, 90))
            deep = (light - line) / (0.24 * light)
            shades = max(int((np.diff((deep > 0.5).astype(int)) == 1).sum()), 1)
            wide[row] = float((deep > 0.5).sum()) / shades / half
            soft[row] = float(((deep > 0.2) & (deep < 0.8)).sum()) / shades
        self.assertGreater(wide[330], 0.05, wide)
        self.assertGreater(wide[330], 2.5 * wide[210], wide)
        self.assertLess(max(soft.values()), 2.5, soft)

    def test_a_line_between_what_is_flush_is_whole(self) -> None:
        """Where a trim sinks into its cloth neither is in front: the line lies all along on one of them, and does not go over pixel by pixel."""
        from agent._eye import see
        from agent.hand._picture import _edges
        for name, way in (("Cloth", 1.0), ("Trim", -1.0)):  # they meet in a groove, a little aslant in the picture
            obj = plane(name, size=1.0, cuts=20)
            for vertex in obj.data.vertices:
                off, up = vertex.co.x + 0.5, 2.0 * vertex.co.y
                vertex.co = (way * off + 0.04 * up, -1.5 * off, up)
        sight = see(hand._eyes.held(self.canvas()).view)
        covered = sight.part >= 0
        rows, columns = np.nonzero(covered)
        _part, _face, spots, normals = sight.at(rows, columns)
        lined = _edges(sight, covered, spots, normals)[130:270, 180:220]
        self.assertGreater(float(lined.any(axis=1).mean()), 0.9)
        self.assertEqual(len(np.unique(sight.part[130:270, 180:220][lined])), 1)

    def test_a_line_along_an_aslant_trim_has_no_gaps(self) -> None:
        """With each step of an aslant border the cloth is found a little nearer or farther behind the trim: the line goes on over them all."""
        from agent._eye import see
        from agent.hand._picture import _edges
        for wide, thick, off in ((8, 3, 15), (20, 4, 15), (20, 3, 30), (20, 4, 8)):
            with self.subTest(wide=wide, thick=thick, off=off):
                empty()
                _ = plane("Cloth", 4.0, 20)
                view = self.canvas(view="top")
                _ = self.do({"do": "trim", "rim": False, "path": [[200 - off, 380], [200 + off, 20]], "width": wide, "thick": thick, "on": "Cloth", "name": "Trim"},
                            view=view)
                sight = see(hand._eyes.held(self.canvas(view="top")).view)
                covered = sight.part >= 0
                rows, columns = np.nonzero(covered)
                _part, _face, spots, normals = sight.at(rows, columns)
                lined = _edges(sight, covered, spots, normals)
                trim = sight.part == next(k for k, entry in enumerate(sight.parts) if entry.owner.name == "Trim")
                first = trim.argmax(axis=1)
                self.assertTrue(all(lined[row, first[row] - 1:first[row] + 2].any() for row in range(60, 340)))

    def test_a_dark_line_on_white_is_as_wide_when_made_smaller(self) -> None:
        """Half a line is half as dark, wherever it falls between the pixels: else an aslant one is a row of steps."""
        from agent.hand._lit import halved
        for at in range(6, 10):
            picture = np.ones((4, 16, 4), dtype=np.float32)
            picture[:, at:at + 2, :3] = 0.0
            small = halved(picture)
            self.assertEqual(small.shape, (2, 8, 4))
            self.assertAlmostEqual(float((1.0 - small[0, :, 0]).sum()), 1.0, places=5)
            self.assertLess(float((1.0 - small[0, :, 0]).max()), 0.8)

    def test_locks_part_softly_within_a_head_of_hair(self) -> None:
        """Its outline is drawn whole; a lock that lies before another one of the same hair has half a line, and a trim a whole one."""
        dark = {}
        for name, kind in (("Hair", "HAIR"), ("Cloth", "CLOTH")):
            empty()
            view = self.canvas()
            _ = self.do({"do": "draw", "section": "LOCK", "path": [[200, 60], [200, 340]], "width": 160, "name": name, "colour": "#c0b0e0"},
                        {"do": "draw", "section": "LOCK", "path": [[200, 60], [200, 340]], "width": 60, "nearer": 60, "name": "Over", "colour": "#c0b0e0"},
                        {"do": "merge", "op": "JOIN", "on": name, "with": ["Over"]}, view=view)
            if kind == "CLOTH":
                del bpy.data.objects[name]["agent_hand_lock"]
            rows = []
            for width in ({"width": 0}, {"width": 0.02}):  # without a line, and with it
                _ = self.do({"do": "finish", "on": name, "kind": kind, "corners": 0, "edges": 0, **width}, view=view)
                rows.append(self.seen(view)[196:204].mean(axis=(0, 2)))
            dark[name] = [float((rows[0] - rows[1])[part].max()) for part in (slice(100, 140), slice(155, 185))]
        self.assertGreater(dark["Hair"][0], 0.8 * dark["Cloth"][0], dark)
        self.assertLess(dark["Hair"][1], 0.7 * dark["Cloth"][1], dark)
        self.assertGreater(dark["Hair"][1], 0.02, dark)

    def test_no_crumbs_of_ink(self) -> None:
        """A dot or a small ring where a fold just covers itself is no line; as short a one that parts two things is."""
        from agent.hand._picture import _crumbs
        lined = np.zeros((400, 400), dtype=bool)
        lined[50, 50:54] = lined[100, 50:54] = lined[150, 50:90] = True
        lined[200:204, 200:204] = np.eye(4, dtype=bool)
        lined[210 + np.arange(20), 300 - np.arange(20)] = True  # aslant it is one line all the same
        lined[300:306, 300:306] = True
        lined[301:305, 301:305] = False  # twenty dots, but they reach no farther than six
        apart = np.zeros_like(lined)
        apart[100, 52] = True
        gone = lined & _crumbs(lined, apart)
        self.assertEqual(sorted(set(np.nonzero(gone)[0].tolist())), [50, *range(200, 204), *range(300, 306)])
        self.assertTrue(_crumbs(lined)[100, 50:54].all())  # where nothing is said to be parted, it is one as well
        np.testing.assert_array_equal(_crumbs(np.zeros_like(lined), apart), False)

    def test_no_dots_of_ink_on_hair(self) -> None:
        """Where another lock of the hair comes through for a moment there is no dot; a bead that is worn there has its outline."""
        dark = {}
        for kind in ("HAIR", "GEM"):
            empty()
            view = self.canvas()
            _ = self.do({"do": "draw", "section": "LOCK", "path": [[200, 60], [200, 340]], "width": 160, "name": "Hair", "colour": "#c0b0e0"},
                        {"do": "draw", "section": "LOCK", "path": [[200, 198], [200, 203]], "width": 5, "nearer": 40, "name": "Bit", "colour": "#c0b0e0"}, view=view)
            if kind == "GEM":
                del bpy.data.objects["Bit"]["agent_hand_lock"]
            rows = []
            for width in ({"width": 0}, {"width": 0.02}):  # without a line, and with it
                _ = self.do({"do": "finish", "on": "Hair", "kind": "HAIR", "corners": 0, "edges": 0, **width},
                            {"do": "finish", "on": "Bit", "kind": kind, "corners": 0, "edges": 0, **width}, view=view)
                rows.append(self.seen(view)[190:212, 188:212].mean(axis=2))
            dark[kind] = float((rows[0] - rows[1]).max())
        self.assertLess(dark["HAIR"], 0.02, dark)
        self.assertGreater(dark["GEM"], 0.1, dark)

    def test_the_shade_in_a_corner_fades(self) -> None:
        """The farther a thing stands before a wall, the less it darkens it: at no distance does the shade end at once, which would be a blotch."""
        from agent._eye import see
        from agent.hand._picture import hollows
        _ = plane("Wall", size=6.0, cuts=4)
        bpy.context.object.rotation_euler.x = math.radians(90.0)
        post = plane("Post", size=1.0, cuts=4)
        post.rotation_euler.x = math.radians(90.0)
        dark = []
        for gap in np.linspace(0.02, 1.0, 50):
            post.location.y = -gap
            bpy.context.view_layer.update()
            sight = see(hand._eyes.held(self.canvas()).view)
            covered = sight.part >= 0
            dark.append(float(hollows(sight, covered, sight.at(*np.nonzero(covered))[3])[180:220, 130:149].max()))
        self.assertGreater(max(dark), 0.08)
        self.assertLess(dark[-1], 0.01)
        self.assertLess(float(-np.diff(dark).min()), 0.4 * max(dark))

    def test_no_dark_line_runs_through_a_bent_face(self) -> None:
        """A face with four corners that do not lie in a plane is drawn as two; the kink between them is not in the smooth surface that is
        seen. The kink where two walls meet is one."""
        from agent._eye import see
        from agent.hand._picture import hollows

        def dark() -> float:
            bpy.context.view_layer.update()
            sight = see(hand._eyes.held(self.canvas()).view)
            covered = sight.part >= 0
            return float(hollows(sight, covered, sight.at(*np.nonzero(covered))[3])[120:280, 120:280].max())

        sheet = plane("Sheet", size=3.0, cuts=2)
        sheet.rotation_euler.x = math.radians(90.0)
        for vertex in sheet.data.vertices:
            vertex.co.z = 0.35 * vertex.co.x * vertex.co.y
        for face in sheet.data.polygons:
            face.use_smooth = True
        self.assertLess(dark(), 0.02)
        for vertex in sheet.data.vertices:
            vertex.co.z = 0.9 * abs(vertex.co.x)
        for face in sheet.data.polygons:
            face.use_smooth = False
        self.assertGreater(dark(), 0.2)

    def test_bands_on_metal_are_not_torn_by_uneven_faces(self) -> None:
        """What turns a little more or less than its neighbours is evened out, and nothing is across a sharp edge."""
        from agent.hand._finish import _corners_of
        noise = np.random.default_rng(2)
        round_ = ball("Round")
        for vertex in round_.data.vertices:
            vertex.co *= 1.0 + 0.006 * float(noise.normal())
        round_.data.shade_smooth()
        off = []
        for calm in (0, 6):
            spots, normals = _corners_of(round_, round_.data, calm=calm)
            true = spots / np.linalg.norm(spots, axis=1)[:, None]
            belt = np.abs(true[:, 2]) < 0.8
            off.append(float(np.degrees(np.arccos(np.clip((normals * true).sum(axis=1) / np.linalg.norm(normals, axis=1), -1.0, 1.0)))[belt].mean()))
        self.assertGreater(off[0], 1.5)
        self.assertLess(off[1], 0.5 * off[0])
        bpy.ops.mesh.primitive_cube_add()
        cube: Any = bpy.context.object
        np.testing.assert_allclose(_corners_of(cube, cube.data, calm=6)[1], _corners_of(cube, cube.data)[1], atol=1e-5)

    def test_a_flat_metal_face_has_dark_and_light(self) -> None:
        """Each piece has its own run from dark to light, however far off the others of the same mesh are."""
        view = self.canvas()
        plates: list[dict[str, Any]] = [{"do": "form", "profile": "FLAT", "outline": [[x, 140], [x + 90, 140], [x + 90, 260], [x, 260]], "thick": 14, "name": name,
                                         "colour": "#d8a040"} for name, x in (("Left", 40), ("Right", 270))]
        _ = self.do(*plates, {"do": "merge", "op": "JOIN", "on": "Left", "with": ["Right"]}, {"do": "finish", "on": "Left", "kind": "METAL"}, view=view)
        seen = self.seen(view, mode="FLAT").mean(axis=-1)
        for x in (40, 270):
            face = seen[160:240, x + 20:x + 70]
            self.assertGreater(float(np.median(face[:15]) - np.median(face[-15:])), 0.12)

    def test_a_thin_metal_rim_keeps_its_colour(self) -> None:
        """The light on its two edges does not meet in its middle."""
        view = self.canvas(across=0.2)  # a rim of 4 millimetres
        _ = self.do({"do": "draw", "section": "FLAT", "path": [[60, 200], [340, 200]], "width": 9, "thick": 6, "name": "Rim", "colour": "#e0a030"},
                    {"do": "finish", "on": "Rim", "kind": "METAL"}, view=view)
        rim = self.seen(view, mode="FLAT")[198:203, 80:320]
        self.assertLess(float(np.median(rim[..., 2])), 0.65)

    def test_the_shade_of_cloth_has_one_clean_border(self) -> None:
        """Small folds do not break it up; `even` 0 leaves the light as it falls."""
        view = self.canvas()
        found: dict[str, float] = {}
        for name, options in (("Folded", {"even": 0}), ("Even", {})):
            obj = ball(name)
            rng = np.random.default_rng(1)
            for vertex in obj.data.vertices:
                vertex.co *= 1.0 + 0.012 * float(rng.random())
            _ = self.do({"do": "surface", "op": "SMOOTH", "on": name, "times": 1}, {"do": "finish", "on": name, "kind": "CLOTH", **options}, view=view)
            normals = np.empty(3 * len(obj.data.loops), dtype=np.float32)
            obj.data.corner_normals.foreach_get("vector", normals)
            verts = np.empty(len(obj.data.loops), dtype=np.int32)
            obj.data.loops.foreach_get("vertex_index", verts)
            out = places(obj)[verts]
            out /= np.linalg.norm(out, axis=1, keepdims=True)
            found[name] = float(np.degrees(np.arccos(np.clip(np.einsum("nk,nk->n", normals.reshape(-1, 3), out), -1.0, 1.0))).mean())
            _ = self.do({"do": "remove", "on": name}, view=view)
        self.assertLess(found["Even"], 0.6 * found["Folded"], found)

    def test_hair_has_strands_along_it(self) -> None:
        view = self.canvas()
        _ = self.do({"do": "draw", "section": "LOCK", "path": [[200, 60], [200, 200], [200, 340]], "width": [90, 110, 60], "name": "Lock", "colour": "#8890d0"},
                    {"do": "finish", "on": "Lock", "kind": "HAIR", "shine": 0}, view=view)
        lock = self.seen(view, mode="FLAT")[190:280, 170:230].mean(axis=-1)
        lock = lock - lock.mean(axis=0, keepdims=True).mean() - (lock.mean(axis=1, keepdims=True) - lock.mean())
        self.assertGreater(float(np.abs(np.diff(lock, axis=1)).mean()), 2.0 * float(np.abs(np.diff(lock, axis=0)).mean()))

    def test_hair_is_drawn_with_few_long_lines(self) -> None:
        """Lines as a brush leaves them, wide apart, and not a comb's: most of a lock is one calm tone, and its side a deeper one."""
        view = self.canvas()
        _ = self.do({"do": "draw", "section": "LOCK", "path": [[200, 40], [200, 200], [200, 360]], "width": [200, 240, 200], "name": "Lock", "colour": "#8890d0"},
                    {"do": "finish", "on": "Lock", "kind": "HAIR", "shine": 0, "corners": 0.75, "ring": -1}, view=view)
        lock = self.seen(view, mode="FLAT")[150:300, 100:300].mean(axis=-1)
        middle = lock[:, 60:140]
        self.assertLess(float((np.abs(middle - np.median(middle)) > 0.05).mean()), 0.2)
        side = min(float(np.median(self.seen(view, mode="FLAT")[150:300, x:x + 10].mean(axis=-1))) for x in (90, 300))
        self.assertGreater(float(np.median(middle)), 1.08 * side)

    def test_the_light_on_hair_has_teeth(self) -> None:
        """A band with crisp points along the strands, no two alike, as it is drawn: not a soft wave."""
        _ = ball("Cap")
        view = self.canvas()
        _ = self.do({"do": "paint", "all": True, "on": "Cap", "colour": "#8890d0"},
                    {"do": "finish", "on": "Cap", "kind": "HAIR", "corners": 0, "edges": 0, "ring": 0.3}, view=view)
        seen = self.seen(view, mode="FLAT")[100:200, 150:250].mean(axis=-1)
        light = seen > np.median(seen) + 0.12
        self.assertTrue(light.any(axis=0).mean() > 0.95, light.any(axis=0).mean())
        foot = light.shape[0] - np.argmax(light[::-1], axis=0)
        self.assertGreater(float(np.abs(np.diff(foot)).mean()), 1.0)  # steep all along; a wave of the same height has 0.4

    def test_corners_leave_the_edge_of_a_faces_picture_alone(self) -> None:
        """A face's picture is laid out from the front: a shade on what turns away from there would be a streak over ear and neck."""
        obj = ball("Face", radius=1.0)
        mesh = obj.data
        layer = mesh.uv_layers.new(name="FaceSDF")
        verts = np.empty(len(mesh.loops), dtype=np.int32)
        mesh.loops.foreach_get("vertex_index", verts)
        layer.uv.foreach_set("vector", (0.5 + 0.45 * places(obj)[verts][:, [0, 2]]).astype(np.float32).ravel())
        obj.vertex_groups.new(name="skin").add(np.flatnonzero(places(obj)[:, 1] < 0.01).tolist(), 1.0, 'REPLACE')
        first = face_sdf.bake(obj, uv_map="FaceSDF", size=64, face_group="skin", image_name="Shadows")
        _ = toon.setup(obj, base_color=(0.9, 0.7, 0.6, 1.0), sdf=first.name, face_group="skin", uv_map="FaceSDF")
        for name, at in (("Ear", (1.12, -0.25, 0.0)), ("Nose", (0.0, -1.12, 0.0))):
            _ = ball(name, at=at, radius=0.16)
        view = self.canvas()
        _ = self.do({"do": "finish", "on": "Face", "kind": "SKIN", "corners": 1, "edges": 0}, view=view)
        settings = toon.settings_of(obj)
        assert settings is not None
        image = bpy.data.images[str(settings.base_color)]
        size = image.size[0]
        drawn = np.array(image.pixels[:]).reshape(size, size, 4)[..., :3].mean(axis=-1)

        def tone(x: float) -> float:
            across, up = round((0.5 + 0.45 * x) * size), size // 2
            return float(drawn[up - 3:up + 3, across - 3:across + 3].mean())

        self.assertGreater(tone(-0.6) - tone(0.0), 0.05)  # beside the nose
        self.assertAlmostEqual(tone(-0.985), tone(0.985), delta=0.005)  # beside the ear, and where there is none

    def test_the_shadows_of_a_face_are_of_the_form_it_has(self) -> None:
        """A face that was given another form since its shadow map was made gets a new one with ``finish``; and has the old one again after ``undo``."""
        from agent.hero.character import FACE_NORMALS_GROUP

        obj = ball("Face", radius=1.0)
        mesh = obj.data
        layer = mesh.uv_layers.new(name="FaceSDF")
        verts = np.empty(len(mesh.loops), dtype=np.int32)
        mesh.loops.foreach_get("vertex_index", verts)
        layer.uv.foreach_set("vector", (0.5 + 0.45 * places(obj)[verts][:, [0, 2]]).astype(np.float32).ravel())
        front = np.flatnonzero(places(obj)[:, 1] < 0.01).tolist()
        for name in ("skin", FACE_NORMALS_GROUP):
            obj.vertex_groups.new(name=name).add(front, 1.0, 'REPLACE')
        first = face_sdf.bake(obj, uv_map="FaceSDF", size=64, face_group="skin", image_name="Shadows")
        _ = toon.setup(obj, sdf=first.name, face_group="skin", uv_map="FaceSDF")

        def drawn() -> Any:
            return np.array(bpy.data.images[str(toon.settings_of(obj).sdf)].pixels[:]).reshape(64, 64, 4)[..., 0]

        was = drawn()
        view = self.canvas()
        _ = self.do({"do": "finish", "on": "Face", "kind": "SKIN"}, view=view)
        np.testing.assert_allclose(drawn(), was, atol=0.06)  # nothing was changed
        _ = hand.undo()
        for vert in obj.data.vertices:
            vert.co.y *= 0.3
        obj.data.update()
        _ = self.do({"do": "finish", "on": "Face", "kind": "SKIN"}, view=view)
        now = drawn()
        self.assertEqual(toon.settings_of(obj).uv_map, "FaceSDF")
        # The sides of a flat face turn dark and light later and sooner than those of a round one: both nearer to the middle.
        self.assertGreater(float(now[32, 8]), float(was[32, 8]) + 0.05)
        self.assertLess(float(now[32, 56]), float(was[32, 56]) - 0.05)
        _ = hand.undo()
        np.testing.assert_allclose(drawn(), was, atol=1e-4)

    def test_only_the_part_of_a_colour(self) -> None:
        view = self.canvas()
        _ = self.do({"do": "add", "kind": "BALL", "at": [200, 200], "size": 300, "name": "Two", "colour": "#3040a0"},
                    {"do": "paint", "area": [[0, 0], [200, 0], [200, 400], [0, 400]], "colour": "#c8a040", "on": "Two", "through": True, "softness": 0.5}, view=view)
        before = self.seen(view, mode="FLAT")
        _ = self.do({"do": "finish", "on": "Two", "kind": "METAL", "part": "#c8a040", "corners": 1, "edges": 1}, view=view)
        after = self.seen(view, mode="FLAT")
        self.assertLess(float(np.abs(after - before)[100:300, 240:320].mean()), 0.01)

    def test_a_joined_mesh_is_not_changed_for_others(self) -> None:
        obj = ball()
        other = obj.copy()
        bpy.context.scene.collection.objects.link(other)
        bpy.context.view_layer.update()
        with self.assertRaisesRegex(ValueError, "shares"):
            _ = self.do({"do": "finish", "on": "Ball"}, view=self.canvas())

    def test_a_cloth_with_a_thickness_takes_paint(self) -> None:
        """What shows of it is off its own faces, on both sides."""
        lines = [[[120, 120], [200, 115], [280, 120]], [[120, 280], [200, 285], [280, 280]]]
        for side in ("front", "back"):
            with self.subTest(side=side):
                empty()
                front = self.canvas()
                _ = self.do({"do": "cloth", "lines": lines, "thick": 8, "name": "Cape", "colour": "#ffffff"}, view=front)
                view = self.canvas(view=side)
                _ = self.do({"do": "paint", "on": "Cape", "area": [[170, 170], [230, 170], [230, 230], [170, 230]], "colour": "#ff0000"}, view=view)
                seen = self.seen(view, mode="FLAT")
                self.assertGreater(float((seen[185:215, 185:215, 0] - seen[185:215, 185:215, 1]).min()), 0.5)
                self.assertLess(float((seen[140:160, 140:160, 0] - seen[140:160, 140:160, 1]).max()), 0.1)

    def test_a_cloth_falls_on_down_from_a_ledge(self) -> None:
        """It does not go back in under what it lies on, and it spans small dents."""
        _ = self.do({"do": "add", "kind": "BOX", "at": [200, 150], "metres": [2.0, 1.2, 1.0], "name": "Ledge"}, view=self.canvas())
        view = self.canvas()
        _ = self.do({"do": "cloth", "lines": [[[140, 105], [200, 105], [260, 105]], [[140, 340], [200, 340], [260, 340]]], "onto": "Ledge", "depth": "Ledge", "nearer": -40,
                     "lift": 4, "thick": 0, "name": "Cape"}, view=view)
        here = places(bpy.data.objects["Cape"])
        middle = np.abs(here[:, 0]) < 0.3
        on = here[middle & (here[:, 2] > 0.2) & (here[:, 2] < 0.7)][:, 1]
        under = here[middle & (here[:, 2] < -0.3)][:, 1]
        self.assertLess(float(on.max()), -0.6)
        self.assertLess(float(under.max()), -0.5)

    def test_brows_show_through_the_hair(self) -> None:
        """What is drawn dark on a face is seen through a lock that falls over it, and nothing else is."""
        head = ball("Head", radius=0.1)
        head.vertex_groups.new(name="face").add(list(range(len(head.data.vertices))), 1.0, 'REPLACE')
        view = self.canvas(across=0.4)
        _ = self.do({"do": "paint", "all": True, "on": "Head", "colour": "#f0d0c0"},
                    {"do": "paint", "path": [[150, 180], [250, 180]], "width": 16, "hardness": 1, "on": "Head", "colour": "#201010"},
                    {"do": "draw", "section": "LOCK", "path": [[200, 110], [200, 200], [200, 290]], "width": 50, "onto": "Head", "lift": 4, "name": "Lock", "colour": "#d0a0f0"},
                    view=view)

        def dip() -> float:
            seen = self.seen(view).mean(axis=-1)[:, 195:205].mean(axis=1)
            return float(0.5 * (seen[160:166].mean() + seen[194:200].mean()) - seen[177:183].mean())

        self.assertLess(abs(dip()), 0.03)
        _ = self.do({"do": "finish", "on": "Head", "kind": "SKIN"}, view=view)
        settings = toon.settings_of(head)
        assert settings is not None
        _ = toon.setup(head, settings, face_group="face")
        self.assertGreater(dip(), 0.1)

    def test_a_live_surface_lies_under_the_outline(self) -> None:
        obj = ball("A")
        view = self.canvas()
        _ = self.do({"do": "finish", "on": "A", "kind": "CLOTH"}, {"do": "surface", "op": "SUBSURF", "on": "A", "levels": 1}, view=view)
        kinds = [entry.type for entry in obj.modifiers]
        self.assertLess(kinds.index('SUBSURF'), [entry.name for entry in obj.modifiers].index("AgentOutline"))

    def test_a_forehead_is_as_clean_as_the_face_below_it(self) -> None:
        """Where hair lies close, a face is kept from the shade of corners: if that ends with the face, a gap in the fringe shows an edge."""
        head = ball("Head")
        head.vertex_groups.new(name="face").add(np.flatnonzero(places(head)[:, 2] < 0.05).tolist(), 1.0, 'REPLACE')
        mesh = head.data
        layer = mesh.uv_layers.new(name="FaceSDF")
        layer.uv.foreach_set("vector", np.full(2 * len(mesh.loops), 0.5, dtype=np.float32))
        shadows = bpy.data.images.new("Shadows", 16, 16, float_buffer=True)
        shadows.pixels.foreach_set(np.ones(16 * 16 * 4, dtype=np.float32))
        _ = toon.setup(head, base_color=(0.9, 0.8, 0.75, 1.0), sdf=shadows.name, uv_map="FaceSDF", face_group="face")
        head[CAST_ON] = 0.0
        view = self.canvas()
        _ = self.do(*({"do": "draw", "section": "ROUND", "path": [[x, 150], [x, 250]], "width": 16, "depth": [200, 200], "nearer": 8, "name": f"Lock{x}",
                       "colour": "#8890d0"} for x in (186, 214)), {"do": "light"}, view=view)
        gap = self.seen(view).mean(axis=-1)[:, 197:203].mean(axis=1)
        self.assertLess(abs(float(gap[180:192].mean() - gap[200:212].mean())), 0.02)

    def test_no_line_is_drawn_round_what_lies_in_a_face(self) -> None:
        """An eye has no outline of its own: else the lines of a small picture close round it, and it stares."""
        head = ball("Head", radius=0.1)
        head.vertex_groups.new(name="face").add(list(range(len(head.data.vertices))), 1.0, 'REPLACE')
        _ = ball("Eye", at=(0.0, -0.09, 0.0), radius=0.014)
        view = self.canvas(across=0.4)
        _ = self.do({"do": "paint", "all": True, "on": "Head", "colour": "#f0d0c0"}, {"do": "paint", "all": True, "on": "Eye", "colour": "#f0d0c0"},
                    {"do": "finish", "on": ["Head", "Eye"], "kind": "SKIN"}, view=view)

        def darkest(rows: slice, columns: slice) -> float:
            return float(self.seen(view).mean(axis=-1)[rows, columns].min())

        inside, border = (slice(180, 220), slice(180, 220)), (slice(195, 205), slice(292, 308))
        lined, outline = darkest(*inside), darkest(*border)
        settings = toon.settings_of(head)
        assert settings is not None
        _ = toon.setup(head, settings, face_group="face")
        self.assertGreater(darkest(*inside), lined + 0.1)
        self.assertLess(darkest(*border), outline + 0.05)  # the head keeps its own

    def test_a_trim_runs_along_the_edge_of_a_cloth(self) -> None:
        view = self.canvas()
        _ = self.do({"do": "revolve", "profile": [[200, 100], [260, 100], [320, 300]], "close": False, "name": "Skirt"}, view=view)
        told = self.do({"do": "trim", "path": [[200, 300]], "width": 10, "on": "Skirt", "name": "Hem"}, view=view)["steps"][0]
        self.assertEqual(told["along"], "Skirt")
        hem, skirt = places(bpy.data.objects["Hem"]), places(bpy.data.objects["Skirt"])
        self.assertAlmostEqual(hem[:, 2].min(), skirt[:, 2].min(), delta=0.06)
        self.assertLess(np.ptp(hem[:, 2]), 0.2)
        self.assertGreater(hem[:, 1].max(), 0.9 * skirt[:, 1].max())  # right round, behind too
        self.assertLess(hem[:, 1].min(), 0.9 * skirt[:, 1].min())
        _ = self.do({"do": "trim", "path": [[120, 300], [200, 300], [280, 300]], "width": 10, "on": "Skirt", "name": "Front"}, view=view)
        front = places(bpy.data.objects["Front"])
        self.assertLess(front[:, 1].max(), 0.0)  # only as far as the line runs
        self.assertAlmostEqual(np.ptp(front[:, 0]), 1.6, delta=0.15)

    def test_shade_is_as_wide_beside_a_cut_as_elsewhere(self) -> None:
        """Where a cut left places close together, the mean round each still has its middle there: else the border of the shade is ragged beside it."""
        line = np.linspace(-1.0, 1.0, 61)
        line = np.sort(np.concatenate([line, line[20:41:2] + 0.004]))
        count = len(line)
        spots = np.array([(x, 0.0, z) for z in line for x in line])
        mesh = bpy.data.meshes.new("Cut")
        mesh.from_pydata(spots.tolist(), [], [(row * count + k, row * count + k + 1, (row + 1) * count + k + 1, (row + 1) * count + k) for row in range(count - 1) for k in range(count - 1)])
        wide = _finish._Wide(mesh, spots).of(spots)
        middle = np.abs(spots).max(axis=1) < 0.5
        self.assertLess(float(np.linalg.norm(wide - spots, axis=1)[middle].max()), 0.02 / 30)  # each neighbour alike, 0.85 of a step

    def test_a_trim_turns_a_corner_with_a_mitre(self) -> None:
        """Along a pennant's point both sides of the strap come to a corner of their own, on one line with the cloth's, and it is as wide before it as behind."""
        view = self.canvas()
        corner = np.array([200.0, 300.0])
        _ = self.do({"do": "poly", "points": [[120, 100], [280, 100], [280, 220], corner.tolist(), [120, 220]], "name": "Pennant"},
                    {"do": "trim", "path": [[200, 298]], "width": 12, "on": "Pennant", "name": "Border"}, view=view)
        pixels = _eyes.held(view).view.project(places(bpy.data.objects["Border"]))[0]
        self.assertGreater(len(pixels), 400)
        legs = [(np.array([120.0, 220.0]), corner), (corner, np.array([280.0, 220.0]))]
        within: list[Any] = []
        for a, b in legs:
            way = (b - a) / np.linalg.norm(b - a)
            within.append((pixels - a) @ np.array([way[1], -way[0]]))  # how far in from the edge
        point = np.hypot(*(pixels - corner).T) < 30.0
        tip = pixels[point]
        self.assertLess(float(np.abs(tip[tip[:, 1].argmax()] - corner)[0]), 0.5)  # the outer corner is below the cloth's, not beside it
        for side, (own, sign) in enumerate(zip(within, (-1.0, 1.0), strict=True)):
            near = point & (sign * (pixels[:, 0] - corner[0]) > 0.0)
            with self.subTest(leg=side):
                self.assertAlmostEqual(float(own[near].min()), -0.96, delta=0.25)  # a twelfth of its width outside
                self.assertAlmostEqual(float(own[near].max()), 11.04, delta=0.25)

    def test_a_long_trim_follows_every_fold_of_its_hem(self) -> None:
        """A step too long cuts across a sharp fold, and the cloth comes through the trim there."""
        def pleat(x: Any) -> Any:
            return 0.1 * np.abs((x / 0.4) % 2.0 - 1.0)

        obj = plane("Cloth", 8.0, 320)
        for vertex in obj.data.vertices:
            vertex.co.z = float(pleat(vertex.co.x))
        _ = self.do({"do": "trim", "path": [[200, 380]], "width": 4, "on": "Cloth", "name": "Hem"}, view=self.canvas(across=9.0, view="top"))
        rings = places(bpy.data.objects["Hem"]).reshape(-1, 16, 3).mean(axis=1)
        front = rings[(rings[:, 1] < -3.9) & (np.abs(rings[:, 0]) < 3.5)]
        front = front[front[:, 0].argsort()]
        at = np.linspace(-3.4, 3.4, 681)
        off = np.interp(at, front[:, 0], front[:, 2]) - pleat(at)
        self.assertLess(float(np.ptp(off)), 0.025)  # of folds a tenth deep

    def test_a_line_laid_on_a_form_has_no_steps(self) -> None:
        """A pixel is large here; the line lies where it was drawn, between them too."""
        _ = ball(radius=1.5)
        view = self.canvas(across=16.0)
        _ = self.do({"do": "trim", "path": [[170, 208], [230, 191]], "rim": False, "section": "ROUND", "width": 1, "on": "Ball", "name": "Piping"}, view=view)
        here = places(bpy.data.objects["Piping"])
        rings = here[:len(here) // 10 * 10].reshape(-1, 10, 3).mean(axis=1)[6:-6]
        wanted = (200.0 - np.interp(200.0 + rings[:, 0] / 0.04, [170, 230], [208, 191])) * 0.04
        np.testing.assert_allclose(rings[:, 2], wanted, atol=0.006)  # an eighth of a pixel
        self.assertLess(float(np.ptp(np.linalg.norm(rings, axis=1))), 0.03)

    def test_piping_is_taut_over_small_folds(self) -> None:
        obj = plane("Cloth", 4.0, 200)
        for vertex in obj.data.vertices:
            vertex.co.z = 0.03 * math.sin(40.0 * vertex.co.x) - 0.1 * vertex.co.x ** 2
        _ = self.do({"do": "trim", "path": [[60, 200], [340, 200]], "rim": False, "section": "ROUND", "width": 4, "on": "Cloth", "name": "Piping"}, view=self.canvas(view="top"))
        here = places(bpy.data.objects["Piping"])
        middle = np.array([here[np.abs(here[:, 0] - at) < 0.02].mean(axis=0) for at in np.linspace(-1.2, 1.2, 120)])
        folds = middle[:, 2] + 0.1 * middle[:, 0] ** 2
        self.assertLess(float(np.ptp(folds)), 0.02)  # of folds six hundredths deep
        self.assertGreater(float(folds.min()), 0.02)  # and it is on them, not in them
        self.assertLess(float(folds.max()), 0.09)

    def test_a_row_of_buttons(self) -> None:
        _ = ball()
        view = self.canvas()
        _ = self.do({"do": "add", "kind": "BALL", "at": [30, 30], "size": 10, "name": "Button", "colour": "#ffd700"}, view=view)
        told = self.do({"do": "trim", "rim": False, "path": [[200, 130], [200, 270]], "what": "Button", "count": 5, "on": "Ball", "name": "Row"}, view=view)["steps"][0]
        self.assertEqual(told["copies"], 5)
        away = np.linalg.norm(places(bpy.data.objects["Row"]), axis=1)
        self.assertTrue(0.9 < away.min() and away.max() < 1.15, (away.min(), away.max()))
        with self.assertRaisesRegex(ValueError, "what"):
            _ = self.do({"do": "trim", "rim": False, "path": [[200, 130], [200, 270]], "count": 5, "on": "Ball"}, view=view)

    def test_a_piece_cut_out_is_painted_sharp(self) -> None:
        """A meadow cut out of a great ground gets a picture of its own size, not its scrap of the great one."""
        top = self.canvas(across=200.0, view="top")
        _ = self.do({"do": "add", "kind": "PLANE", "at": [200, 200], "metres": 200, "cells": 200, "name": "Ground"}, view=top)
        square = [[190, 190], [210, 190], [210, 210], [190, 210]]
        _ = self.do({"do": "paint", "all": True, "on": "Ground", "colour": "#306030"}, {"do": "faces", "op": "SEPARATE", "area": square, "name": "Meadow", "on": "Ground"},
                    {"do": "detail", "how": "SUBDIVIDE", "times": 2, "on": "Meadow"}, view=top)
        near = str(hand.look(view="top", objects=["Meadow"], size=800)["view"])
        _ = self.do({"do": "paint", "path": [[400, 100], [400, 700]], "width": 12, "hardness": 1, "colour": "#ffffff", "on": "Meadow"}, view=near)
        mesh = bpy.data.objects["Meadow"].data
        self.assertNotEqual(mesh.get(LAID_OUT, 0), -1)
        row = self.seen(near, mode="FLAT")[400, 360:440].min(axis=-1)
        self.assertAlmostEqual(int((row > 0.7).sum()), 12, delta=4)


class Pictured(Case):
    def test_a_picture_with_room_for_a_face_alone_says_so(self) -> None:
        """The toon look of a face looks all its pictures up by the face's own UV map, where the rest of the body has no room."""
        from agent import toon

        obj = ball("Head")
        mesh = obj.data
        layer = mesh.uv_layers.new(name="Face", do_init=False)
        spots = np.array([mesh.vertices[loop.vertex_index].co[:] for loop in mesh.loops])
        face = np.array([mesh.polygons[k].center.z > 0.2 and mesh.polygons[k].center.y < 0.0 for k in range(len(mesh.polygons))])
        mine = np.repeat(face, [polygon.loop_total for polygon in mesh.polygons])
        layer.uv.foreach_set("vector", np.where(mine[:, None], 0.5 + 0.45 * spots[:, [0, 2]], 0.0).astype(np.float32).ravel())
        group = obj.vertex_groups.new(name="face")
        group.add([vertex.index for vertex in mesh.vertices if vertex.co.z > 0.2], 1.0, 'REPLACE')
        shadows = bpy.data.images.new("Shadows", 16, 16, float_buffer=True)
        _ = toon.setup(obj, base_color=(0.9, 0.7, 0.6, 1.0), sdf=shadows.name, uv_map="Face", face_group="face")
        view = self.canvas()
        told = self.do({"do": "paint", "on": "Head", "path": [[190, 150], [210, 150]], "width": 20, "colour": "#ff0000"}, view=view)
        self.assertGreater(told["steps"][0]["texels"], 0)
        with self.assertRaisesRegex(ValueError, "'Face', which has room for a part of it alone.*COVER"):
            _ = self.do({"do": "paint", "on": "Head", "path": [[190, 250], [210, 250]], "width": 20, "colour": "#ff0000"}, view=view)


class Shaped(Case):
    """Lines that are moved, cloth drawn taut, thin locks."""

    def test_a_line_is_moved_to_a_line(self) -> None:
        obj = ball()
        view = self.canvas()
        before = places(obj)
        line = [[160, 200], [200, 200], [240, 200]]
        _ = self.do({"do": "move", "from": line, "to": [[x, y - 14] for x, y in line], "width": 60, "on": "Ball"}, view=view)
        step = places(obj) - before
        front = before[:, 1] < -0.5
        on_line = front & (np.abs(before[:, 2]) < 0.03) & (np.abs(before[:, 0]) < 0.35)
        np.testing.assert_allclose(step[on_line, 2], 0.14, atol=0.025)
        self.assertLess(float(np.abs(step[np.abs(before[:, 2]) > 0.6]).max()), 0.01)
        with self.assertRaisesRegex(ValueError, "line"):
            _ = self.do({"do": "move", "from": [200, 200], "to": line, "on": "Ball"}, view=view)

    def test_a_cloth_drawn_taut_spans_what_is_under_it(self) -> None:
        body = ball()
        here = places(body)
        dent = np.exp(-((here[:, 0] ** 2 + here[:, 2] ** 2) / 0.02))
        flat = here - here * (0.15 * dent * (here[:, 1] < 0))[:, None]
        body.data.vertices.foreach_set("co", flat.astype(np.float32).ravel())
        body.data.update()
        view = self.canvas()
        area = [[140, 140], [260, 140], [260, 260], [140, 260]]
        deep = []
        for name, taut in (("Loose", 0.0), ("Taut", 1.0)):
            _ = self.do({"do": "faces", "op": "COVER", "area": area, "by": 3, "taut": taut, "name": name, "on": "Ball"}, view=view)
            cloth = places(bpy.data.objects[name])
            middle = np.hypot(cloth[:, 0], cloth[:, 2]) < 0.06
            deep.append(float(np.linalg.norm(cloth[middle], axis=1).mean()))
        self.assertGreater(deep[1], deep[0] + 0.03, deep)

    def test_a_width_runs_softly_through_its_numbers(self) -> None:
        """Through all of them, with no corner there, and over none of them."""
        from agent.hand._work import through
        known, values = np.array([0.0, 1.0, 3.0, 4.0, 6.0]), np.array([[1.0, 5.0], [4.0, 5.0], [9.0, 5.0], [9.0, 2.0], [0.0, 1.0]])
        np.testing.assert_allclose(through(known, known, values), values, atol=1e-12)
        at = np.linspace(0.0, 6.0, 601)
        found = through(at, known, values)
        np.testing.assert_allclose(found[at <= 3.0, 1], 5.0, atol=1e-12)
        self.assertGreaterEqual(float(np.diff(found[at <= 3.0, 0]).min()), 0.0)
        self.assertLessEqual(float(np.diff(found[at >= 4.0], axis=0).max()), 0.0)
        self.assertLessEqual(float(found[:, 0].max()), 9.0 + 1e-12)
        bend = np.abs(np.diff(found[:, 0], 2)).max()
        self.assertLess(float(bend), 0.1 * float(np.abs(np.diff(np.interp(at, known, values[:, 0]), 2)).max()))
        np.testing.assert_allclose(through(np.array([0.5]), known[:2], values[:2]), [[2.5, 5.0]])

    def test_a_blunt_lock_is_told_of(self) -> None:
        """One that is wide to its last pixels ends like a knife; one that grows slender as a brush leaves it is as it should be."""
        view = self.canvas()
        path = [[200, 60], [204, 120], [196, 200], [200, 260], [206, 320]]
        for width, blunt in (([20, 60, 64, 60, 1], True), ([20, 60, 38, 15, 1], False)):
            with self.subTest(width=width):
                told = self.do({"do": "draw", "section": "LOCK", "ends": ["ROUND", "POINT"], "path": path, "width": width}, view=view)
                self.assertEqual("knife" in str(told), blunt, told)

    def test_thin_locks_beside_one(self) -> None:
        _ = ball("Cap")
        view = self.canvas()
        step = {"do": "draw", "section": "LOCK", "path": [[200, 90], [205, 150], [200, 260]], "width": [20, 40, 4], "ends": ["ROUND", "POINT"], "onto": "Cap"}
        _ = self.do({**step, "name": "Plain"}, {**step, "strands": 2, "name": "Rich"}, view=view)
        plain, rich = (len(bpy.data.objects[name].data.vertices) for name in ("Plain", "Rich"))
        self.assertGreater(rich, 1.5 * plain)
        with self.assertRaisesRegex(ValueError, "LOCK"):
            _ = self.do({**step, "section": "ROUND", "strands": 2}, view=view)


class Hair(Case):
    """Locks that share their borders, so that the head does not show between them."""

    TIPS: ClassVar[list[list[int]]] = [[130, 220], [165, 250], [200, 235], [235, 250], [270, 220]]

    view: str = ""

    def fringe(self, **options: Any) -> dict[str, Any]:
        _ = ball("Head")
        self.view = self.canvas()
        return self.do({"do": "hair", "from": [[180, 104], [220, 104]], "tips": self.TIPS, "onto": "Head", "name": "Fringe", "colour": "#ff0000", **options},
                       view=self.view)["steps"][0]

    def test_a_lock_right_beside_the_head_hangs_from_its_edge(self) -> None:
        """No reason to refuse all of the hair."""
        head = bpy.data.objects["Head"] if "Head" in bpy.data.objects else ball("Head")
        width = SIZE / 4.0
        x = 200 + width * 1.06
        _ = self.do({"do": "draw", "section": "LOCK", "path": [[x, 150], [x + 4, 220], [x, 300]], "width": [10, 20, 2], "onto": head.name, "name": "Beside"}, view=self.canvas())
        here = places(bpy.data.objects["Beside"])
        self.assertLess(float(np.abs(here[:, 1]).max()), 0.6)  # as far off as the head's edge
        with self.assertRaisesRegex(ValueError, "onto"):
            _ = self.do({"do": "draw", "section": "LOCK", "path": [[380, 20], [385, 60], [380, 90]], "width": 10, "onto": head.name}, view=self.canvas())

    def test_broad_leaves_are_told_of(self) -> None:
        """Tips far apart at the end of a layer make one wide, short petal there; closer together they do not."""
        _ = ball("Head")
        view = self.canvas()
        for tips, leaves in (([[90, 200], [165, 330], [200, 320], [235, 330]], True), ([[125, 280], [150, 310], [175, 330], [200, 320], [225, 330]], False)):
            with self.subTest(tips=tips):
                told = self.do({"do": "hair", "from": [[180, 104], [220, 104]], "tips": tips, "part": 0.75 if leaves else 0.6, "onto": "Head"}, view=view)
                self.assertEqual("leaves" in str(told["notes"]), leaves, told["notes"])
                self.assertNotIn("knife", str(told["notes"]))

    def test_a_lock_to_each_tip_in_one_piece(self) -> None:
        told = self.fringe(under=False)
        self.assertEqual((told["made"], told["locks"]), ("Fringe", 5))
        self.assertEqual(sorted(obj.name for obj in bpy.context.view_layer.objects), ["Fringe", "Head"])
        spots = hand._eyes.held(self.view).view.project(places(bpy.data.objects["Fringe"]))[0]
        for tip in self.TIPS:
            self.assertLess(float(np.linalg.norm(spots - tip, axis=1).min()), 6.0, tip)
        self.assertEqual(self.do({"do": "hair", "from": [200, 104], "tips": self.TIPS[:3], "onto": "Head"}, view=self.view)["steps"][0]["locks"], 5)  # and two under them

    def test_left_to_itself_it_falls_in_waves(self) -> None:
        """Not straight, and yet each lock ends at its tip."""
        from agent.hand._hair import _fallen
        roots, tips = np.array([[200.0, 100.0]] * 3), np.array([[150.0, 300.0], [200.0, 320.0], [250.0, 300.0]])
        plain = _fallen(roots, tips, np.zeros(3), np.zeros(3))
        waved = _fallen(roots, tips, np.array([-0.5, 0.1, 0.5]), np.array([-0.8, 0.8, 0.8]))
        np.testing.assert_allclose(waved[:, -1], tips, atol=1e-9)
        np.testing.assert_allclose(waved[:, 0], roots, atol=1e-9)
        off = (waved - plain)[:, :, 0]
        for lock in off:
            self.assertGreater(float(np.ptp(lock)), 6.0)
        self.assertTrue(((off > 0.5).any(axis=1) & (off < -0.5).any(axis=1)).any())  # out one way and back the other

    def test_nothing_shows_between_them_to_where_they_part(self) -> None:
        _ = self.fringe(part=0.7)
        seen = self.seen(self.view, mode="FLAT")
        for y in (125, 145, 165):  # the tips are at 220 and below, so they part at some 185
            half = 0.8 * (18 + 0.55 * (y - 104))
            row = seen[y, round(200 - half):round(200 + half)]
            self.assertGreater(float((row[:, 0] - row[:, 1] > 0.5).mean()), 0.97, y)
        below = seen[215, 130:270]
        self.assertLess(float((below[:, 0] - below[:, 1] > 0.5).mean()), 0.9)  # and further down there are gaps

    def test_it_lies_on_the_head(self) -> None:
        _ = self.fringe()
        away = np.linalg.norm(places(bpy.data.objects["Fringe"]), axis=1)
        self.assertLess(away.max(), 1.35)
        self.assertGreater(away.min(), 0.85)

    def test_light_falls_on_it_as_on_the_head(self) -> None:
        """Its shading is nearer to the head's roundness than its own form is."""
        _ = self.fringe()
        mesh = bpy.data.objects["Fringe"].data
        spots = places(bpy.data.objects["Fringe"])
        out = spots / np.linalg.norm(spots, axis=1, keepdims=True)
        corners = np.array([loop.vertex_index for loop in mesh.loops])
        shaded = np.array([entry.vector[:] for entry in mesh.corner_normals])
        mesh.attributes.remove(mesh.attributes["custom_normal"])
        plain = np.array([entry.vector[:] for entry in mesh.corner_normals])
        front = ((plain * out[corners]).sum(axis=1) > 0.2) & (out[corners, 2] > 0.1)  # below its middle they look aside, away from the neck
        self.assertGreater(float((shaded * out[corners]).sum(axis=1)[front].mean()), float((plain * out[corners]).sum(axis=1)[front].mean()) + 0.02)

    def test_wrong_words(self) -> None:
        for options, words in (({"tips": [[200, 200]] * 61}, "tips"), ({"part": 2}, "part"), ({"bend": 9}, "bend"), ({"vary": 4}, "vary"), ({"name": 3}, "name")):
            with self.subTest(words=words), self.assertRaisesRegex((ValueError, TypeError), words):
                _ = self.fringe(**options)


class Clear(Case):
    """Taking one thing out of another that it passes through."""

    def lock(self, y: float, name: str = "Lock") -> bpy.types.Object:
        """A thin rod straight down at some distance before or behind the middle."""
        turns = np.linspace(0.0, 2.0 * math.pi, 9)[:-1]
        spots = [(0.05 + 0.06 * math.cos(a), y + 0.06 * math.sin(a), z) for z in np.linspace(1.7, -1.7, 60) for a in turns]
        faces = [(8 * k + j, 8 * k + (j + 1) % 8, 8 * k + 8 + (j + 1) % 8, 8 * k + 8 + j) for k in range(59) for j in range(8)]
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata(spots, [], faces)
        obj = bpy.data.objects.new(name, mesh)
        bpy.context.collection.objects.link(obj)
        bpy.context.view_layer.update()
        return obj

    def test_a_lock_comes_out_on_its_own_side(self) -> None:
        _ = ball("Puff")
        for y in (-0.85, 0.85):
            with self.subTest(y=y):
                lock = self.lock(y)
                before = places(lock)
                self.assertLess(float(np.linalg.norm(before, axis=1).min()), 0.9)
                told = self.do({"do": "clear", "on": "Lock", "of": "Puff"}, view=self.canvas())["steps"][0]
                after = places(lock)
                self.assertEqual(told["pieces"], 1)
                self.assertGreater(float(np.linalg.norm(after, axis=1).min()), 1.0)
                moved = after - before
                self.assertGreater(float((moved[:, 1] * np.sign(y)).max()), 0.1)
                np.testing.assert_allclose(moved[[0, -1]], 0.0, atol=0.02)  # its ends hang where they did
                rings = moved.reshape(60, 8, 3)
                self.assertLess(float(np.linalg.norm(np.ptp(rings, axis=1), axis=1).max()), 0.03)  # and it is as thick as it was
                _ = hand.undo()
                np.testing.assert_allclose(places(lock), before, atol=1e-6)
                bpy.data.objects.remove(lock)

    def test_a_skirt_comes_off_a_thigh_and_stays_at_the_waist(self) -> None:
        """It is out of what it is in, and no farther: not past a hand in front of it as well."""
        _ = ball("Body", at=(0.0, 0.0, 1.2), radius=0.75)
        thigh = ball("Thigh", at=(0.0, -0.7, -0.6), radius=0.5)
        _ = ball("Hand", at=(0.0, -1.6, -0.5), radius=0.15)
        _ = self.do({"do": "revolve", "profile": [[260 + 2 * k, 150 + 6 * k] for k in range(26)], "axis": [[200, 100], [200, 300]], "depth": "Body", "close": False, "sides": 96, "name": "Skirt"}, view=self.canvas())
        skirt = bpy.data.objects["Skirt"]
        before = places(skirt)
        self.assertLess(float(np.linalg.norm(before - np.array(thigh.location), axis=1).min()), 0.45)
        _ = self.do({"do": "clear", "on": "Skirt", "of": ["Body", "Thigh", "Hand"]}, view=self.canvas())
        after = places(skirt)
        self.assertGreater(float(np.linalg.norm(after - np.array(thigh.location), axis=1).min()), 0.49)
        self.assertLess(float(np.linalg.norm(after - before, axis=1).max()), 0.35)
        np.testing.assert_allclose(after[before[:, 1] > 0.5], before[before[:, 1] > 0.5], atol=1e-6)  # behind it hangs as it did

    def test_a_waist_comes_out_on_every_side(self) -> None:
        """All round the ways out face away from each other: each place goes its own, and none goes up the middle."""
        _ = self.do({"do": "revolve", "profile": [[260, 40], [256, 100], [235, 160], [250, 220], [265, 280], [255, 360]], "axis": [[200, 40], [200, 360]], "sides": 64,
                     "name": "Body"}, view=self.canvas())
        _ = self.do({"do": "revolve", "profile": [[225 + 3 * k, 160 + 6 * k] for k in range(26)], "axis": [[200, 100], [200, 300]], "depth": "Body",
                     "close": False, "sides": 96, "name": "Skirt"}, view=self.canvas())
        skirt = bpy.data.objects["Skirt"]
        before = places(skirt)
        _ = self.do({"do": "clear", "on": "Skirt", "of": "Body"}, view=self.canvas())
        moved = places(skirt) - before
        self.assertGreater(float(np.linalg.norm(moved, axis=1).max()), 0.03)
        self.assertLess(float(np.linalg.norm(moved, axis=1).max()), 0.3)
        waist = before[:, 2] > before[:, 2].max() - 0.05
        out = np.einsum("nk,nk->n", moved[waist, :2], before[waist, :2]) / np.linalg.norm(before[waist, :2], axis=1)
        self.assertGreater(float(out.min()), 0.0)

    def test_a_lining_goes_with_its_cloth(self) -> None:
        """Each by itself, both would come to lie on the thigh, and into each other."""
        _ = ball("Body", at=(0.0, 0.0, 1.2), radius=0.75)
        _ = ball("Thigh", at=(0.0, -0.7, -0.6), radius=0.5)
        view = self.canvas()
        _ = self.do({"do": "revolve", "profile": [[260 + 2 * k, 150 + 6 * k] for k in range(26)], "axis": [[200, 100], [200, 300]], "depth": "Body", "close": False, "sides": 96, "name": "Skirt"},
                    {"do": "faces", "op": "COVER", "on": "Skirt", "all": True, "by": -1, "name": "Lining"}, view=view)
        names = ("Skirt", "Lining")
        before = [places(bpy.data.objects[name]) for name in names]
        apart = np.linalg.norm(before[0] - before[1], axis=1)
        _ = self.do({"do": "clear", "on": list(names), "of": "Thigh"}, view=view)
        after = [places(bpy.data.objects[name]) for name in names]
        self.assertGreater(float(np.linalg.norm(after[0] - before[0], axis=1).max()), 0.05)
        np.testing.assert_allclose(np.linalg.norm(after[0] - after[1], axis=1), apart, atol=0.012)
        self.assertGreater(float(np.linalg.norm(after[1] - np.array((0.0, -0.7, -0.6)), axis=1).min()), 0.49)

    def test_the_far_rim_of_a_cuff_does_not_go_through_the_sleeve(self) -> None:
        """A cuff runs into its sleeve on one side alone. Its rim over the open end of the sleeve is clear, though its way out leads into it."""
        _ = self.do({"do": "revolve", "profile": [[240, 300], [270, 200]], "axis": [[200, 300], [200, 200]], "sides": 64, "close": False, "name": "Sleeve"}, view=self.canvas())
        _ = self.do({"do": "revolve", "profile": [[260, 260], [272, 235], [285, 200], [297, 170], [305, 150]], "axis": [[205, 260], [205, 150]], "sides": 64, "close": False,
                     "depth": "Sleeve", "name": "Cuff"}, view=self.canvas())
        cuff = bpy.data.objects["Cuff"]
        before = places(cuff)
        told = self.do({"do": "clear", "on": "Cuff", "of": "Sleeve", "lift": 1, "deep": 200}, view=self.canvas())["steps"][0]
        moved = np.linalg.norm(places(cuff) - before, axis=1)
        self.assertEqual(told["pieces"], 1)
        self.assertGreater(float(moved.max()), 0.01)
        self.assertLess(float(moved.max()), 0.15)

    def test_what_does_not_meet_stays(self) -> None:
        _ = ball("Puff")
        lock = self.lock(-1.5)
        before = places(lock)
        told = self.do({"do": "clear", "on": "Lock", "of": "Puff"}, view=self.canvas())
        self.assertEqual(told["steps"][0]["pieces"], 0)
        self.assertIn("passes through", " ".join(told["notes"]))
        np.testing.assert_allclose(places(lock), before, atol=1e-6)
        with self.assertRaisesRegex(ValueError, "of"):
            _ = self.do({"do": "clear", "on": ["Lock", "Puff"], "of": "Puff"}, view=self.canvas())


class Bordered(Case):
    """Painting along the open edge of a cloth, and on the back of one."""

    def cloth(self) -> bpy.types.Object:
        """A curtain 2 wide and 2 long, in folds as deep as they are wide."""
        across = np.linspace(-1.0, 1.0, 161)
        spots = [(x, 0.1 * math.sin(8.0 * math.pi * x), z) for z in np.linspace(1.0, -1.0, 81) for x in across]
        faces = [(161 * r + c, 161 * r + 161 + c, 161 * r + 162 + c, 161 * r + 1 + c) for r in range(80) for c in range(160)]
        mesh = bpy.data.meshes.new("Curtain")
        mesh.from_pydata(spots, [], faces)
        obj = bpy.data.objects.new("Curtain", mesh)
        bpy.context.collection.objects.link(obj)
        bpy.context.view_layer.update()
        _ = self.do({"do": "paint", "on": "Curtain", "all": True, "colour": "#ffffff"}, view=self.canvas())
        return obj

    def red(self, view: str) -> Any:
        seen = self.seen(view, "FLAT")
        return (seen[..., 0] > 0.8) & (seen[..., 1] < 0.4)

    def test_a_border_is_as_wide_on_a_fold_as_beside_it(self) -> None:
        _ = self.cloth()
        view = self.canvas()  # a pixel is a hundredth
        _ = self.do({"do": "paint", "on": "Curtain", "path": [[200, 300]], "rim": True, "width": 20, "colour": "#ff0000", "hardness": 1}, view=view)
        red = self.red(view)
        np.testing.assert_allclose(red[200:300, 130:270].sum(axis=0), 20.0, atol=2.5)  # up from the hem, all along
        self.assertFalse(red[140:260, 130:270].any())
        self.assertTrue(red[105:115, 110:290].all())  # it goes right round
        side = red[200, 100:200].sum()  # along the folds it is measured on them: they are more than twice as long as the picture shows
        self.assertGreater(int(side), 3)
        self.assertLess(int(side), 16)

    def test_a_fine_line_inside_a_stretch_of_it(self) -> None:
        _ = self.cloth()
        view = self.canvas()
        _ = self.do({"do": "paint", "on": "Curtain", "path": [[101, 299], [200, 299], [299, 299]], "rim": True, "width": 6, "inset": 20, "colour": "#ff0000", "hardness": 1}, view=view)
        red = self.red(view)
        rows = np.flatnonzero(red[:, 200])
        self.assertAlmostEqual(float(rows.min()), 274.0, delta=2.5)
        self.assertAlmostEqual(float(rows.max()), 280.0, delta=2.5)
        self.assertFalse(red[:200].any())

    def lies(self, obj: bpy.types.Object) -> Any:
        """Where the cloth is, by rows from the top."""
        return np.array([vertex.co[:] for vertex in obj.data.vertices]).reshape(81, 161, 3)

    def test_an_edge_drawn_even_lies_flat_and_the_folds_run_out_before_it(self) -> None:
        cloth = self.cloth()
        before = self.lies(cloth)
        told = self.do({"do": "edges", "op": "EVEN", "on": "Curtain", "path": [[200, 300]], "by": 50}, view=self.canvas())["steps"][0]
        after = self.lies(cloth)
        self.assertGreater(told["moved"], 400)
        self.assertAlmostEqual(told["moved_px"], 10.0, delta=2.0)  # the waves are a tenth deep, and a pixel is a hundredth
        self.assertLess(float(np.abs(after[-1, 30:-30, 1]).max()), 0.01)
        np.testing.assert_allclose(after[-1, 30:-30, 2], -1.0, atol=0.01)
        deep = np.abs(after[:, 60:101, 1]).max(axis=1)
        self.assertTrue((np.diff(deep[-20:]) < 0.004).all(), deep[-20:])  # shallower and shallower on the way down
        self.assertGreater(float(deep[-20]), 0.05)
        np.testing.assert_array_equal(after[40, 60:101], before[40, 60:101])

    def test_a_stretch_drawn_even_leaves_its_ends_and_the_rest(self) -> None:
        cloth = self.cloth()
        before = self.lies(cloth)
        _ = self.do({"do": "edges", "op": "EVEN", "on": "Curtain", "path": [[101, 299], [200, 299]], "by": 60}, view=self.canvas())
        after = self.lies(cloth)
        self.assertLess(float(np.abs(after[-1, 25:50, 1]).max()), 0.02)
        np.testing.assert_allclose(after[-1, [0, 80]], before[-1, [0, 80]], atol=0.02)
        np.testing.assert_allclose(after[-1, 81:], before[-1, 81:], atol=0.02)

    def test_drawing_even_needs_an_open_edge(self) -> None:
        _ = ball()
        view = self.canvas()
        for step, said in (({"path": [[200, 200]]}, "no open edge"), ({"all": True}, "path"), ({"path": [[200, 200]], "by": 0}, "by")):
            with self.subTest(step=step), self.assertRaisesRegex(ValueError, said):
                _ = self.do({"do": "edges", "op": "EVEN", "on": "Ball", **step}, view=view)

    def test_a_border_needs_an_edge(self) -> None:
        _ = ball()
        view = self.canvas()
        for step, said in (({"path": [[200, 200]], "rim": True}, "no open edge"), ({"all": True, "rim": True}, "rim|one of"), ({"path": [[200, 200]], "inset": 4}, "inset"),
                           ({"path": [[200, 200]], "rim": True, "facing": 60}, "facing")):
            with self.subTest(step=step), self.assertRaisesRegex(ValueError, said):
                _ = self.do({"do": "paint", "on": "Ball", "colour": "#ff0000", **step}, view=view)

    def test_the_inside_of_a_cloth_is_painted_where_it_shows(self) -> None:
        """A lining looks at the wearer: from the front one sees its back."""
        for around in (False, True):
            with self.subTest(turned=around):
                empty()
                cloth = self.cloth()
                if around:
                    cloth.data.flip_normals()
                view = self.canvas()
                _ = self.do({"do": "paint", "on": "Curtain", "area": [[180, 180], [220, 180], [220, 220], [180, 220]], "smooth": False, "colour": "#ff0000", "facing": 85}, view=view)
                red = self.red(view)
                self.assertGreater(float(red[184:216, 184:216].mean()), 0.85)
                self.assertFalse(red[:170].any())


class Settle(Case):
    """Letting cloth fall."""

    def skirt(self, **options: Any) -> bpy.types.Object:
        """A cone with pleats round the middle, open below."""
        _ = self.do({"do": "revolve", "profile": [[228 + 3 * k, 110 + 5 * k] for k in range(26)], "axis": [[200, 100], [200, 300]], "sides": 144, "pleats": 9, "fold": 12, "close": False,
                     "name": "Skirt", **options}, view=self.canvas())
        return bpy.data.objects["Skirt"]

    def sheet(self, name: str = "Sheet", fine: int = 1) -> bpy.types.Object:
        """A curtain that leans back by half a right angle, 1 wide and 1.4 long."""
        down, wide = 28 * fine + 1, 20 * fine + 1
        spots = [(x, 0.7 * (1.0 - z), 1.0 - (1.0 - z)) for z in np.linspace(1.0, 0.0, down) for x in np.linspace(-0.5, 0.5, wide)]
        faces = [(wide * r + c, wide * r + wide + c, wide * r + wide + 1 + c, wide * r + 1 + c) for r in range(down - 1) for c in range(wide - 1)]
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata(spots, [], faces)
        obj = bpy.data.objects.new(name, mesh)
        bpy.context.collection.objects.link(obj)
        bpy.context.view_layer.update()
        return obj

    def lengths(self, obj: bpy.types.Object) -> Any:
        ends = np.array([edge.vertices[:] for edge in obj.data.edges])
        where = places(obj)
        return np.linalg.norm(where[ends[:, 0]] - where[ends[:, 1]], axis=1)

    def test_a_sheet_hangs_down_from_its_top_and_keeps_its_size(self) -> None:
        cloth = self.sheet()
        before, long = places(cloth), self.lengths(cloth)
        told = self.do({"do": "settle", "on": "Sheet"}, view=self.canvas())["steps"][0]
        after = places(cloth)
        np.testing.assert_allclose(after[:21], before[:21], atol=1e-5)  # its top is held
        low = after[-21:]
        self.assertLess(float(np.abs(low[:, 1]).max()), 0.12)  # it leaned back by 0.7
        self.assertAlmostEqual(float(low[:, 2].mean()), 1.0 - math.hypot(1.0, 0.7), delta=0.05)
        self.assertLess(float(np.quantile(np.abs(self.lengths(cloth) / long - 1.0), 0.95)), 0.05)
        self.assertLess(told["stretched"], 0.02)
        self.assertGreater(told["moved_px"], 50)
        _ = hand.undo()
        np.testing.assert_allclose(places(cloth), before, atol=1e-6)

    def test_the_more_it_keeps_the_less_it_falls(self) -> None:
        moved = [self.do({"do": "settle", "on": self.sheet(f"Sheet{k}").name, "keep": keep}, view=self.canvas())["steps"][0]["moved_px"] for k, keep in enumerate((0.0, 0.5, 0.9))]
        self.assertGreater(moved[0], 1.2 * moved[1])
        self.assertGreater(moved[1], 2.0 * moved[2])

    def test_the_stiffer_it_is_the_fewer_small_folds_it_gets(self) -> None:
        """A curtain swings against a row of knobs."""
        for k in range(5):
            _ = ball(f"Knob{k}", at=(0.2 * k - 0.4, 0.0, 0.2), radius=0.05)
        waves = {}
        for stiff in (0.8, 1.0):
            cloth = self.sheet(f"Sheet{stiff}", fine=3)
            before = places(cloth)
            _ = self.do({"do": "settle", "on": cloth.name, "onto": "Knob*", "stiff": stiff, "time": 1.0}, view=self.canvas())
            went = (places(cloth) - before).reshape(85, 61, 3)
            waves[stiff] = float(np.linalg.norm(went[2:] - 2.0 * went[1:-1] + went[:-2], axis=2)[20:].max())  # below where it is held
            bpy.data.objects.remove(cloth)
        self.assertLess(waves[1.0], 0.95 * waves[0.8])

    def test_wind_blows_across_the_picture_and_toward_the_viewer(self) -> None:
        view = self.canvas()
        for wind, axis, way, least in (([-0.4, 0], 0, -1, 0.05), ([0.4, 0], 0, 1, 0.05), ([0, 0, 0.4], 1, -1, 0.3), ([0, 0, -0.4], 1, 1, 0.3)):
            with self.subTest(wind=wind):
                cloth = self.sheet()
                _ = self.do({"do": "settle", "on": cloth.name, "wind": wind}, view=view)
                self.assertGreater(float(way * places(cloth)[-21:, axis].mean()), least)  # held all along its top it hardly gives sideways
                bpy.data.objects.remove(cloth)

    def test_it_comes_to_lie_on_what_is_under_it(self) -> None:
        _ = ball("Body", at=(0.0, 0.0, 0.3), radius=0.55)
        _ = ball("Thigh", at=(0.0, -0.35, -0.5), radius=0.5)
        cloth = self.skirt()
        solid = [np.array((0.0, 0.0, 0.3)), np.array((0.0, -0.35, -0.5))]
        told = self.do({"do": "settle", "on": "Skirt", "onto": ["Body", "Thigh"], "lift": 2}, view=self.canvas())
        after = places(cloth)
        self.assertGreater(told["steps"][0]["moved_px"], 5)
        self.assertGreater(float(np.linalg.norm(after - solid[1], axis=1).min()), 0.49)
        self.assertEqual([note for note in told["notes"] if "inside" in note], [])

    def test_what_is_held_stays(self) -> None:
        cloth = self.sheet()
        before = places(cloth)
        half = [[x, y] for x, y in ((100, 90), (300, 90), (300, 150), (100, 150))]  # a pixel is a hundredth: down to 0.5
        _ = self.do({"do": "settle", "on": "Sheet", "held": half}, view=self.canvas())
        still = before[:, 2] > 0.52
        np.testing.assert_allclose(places(cloth)[still], before[still], atol=1e-5)
        self.assertGreater(float(np.linalg.norm(places(cloth) - before, axis=1)[-21:].min()), 0.1)
        with self.assertRaisesRegex(ValueError, "held"):
            _ = self.do({"do": "settle", "on": "Sheet", "held": [[1, 1], [9, 1], [9, 9]]}, view=self.canvas())

    def test_its_lining_and_its_trim_go_along_and_a_belt_does_not(self) -> None:
        _ = self.skirt()
        view = self.canvas()
        _ = self.do({"do": "faces", "op": "COVER", "on": "Skirt", "all": True, "by": -1, "name": "Lining"}, {"do": "trim", "path": [[200, 236]], "on": "Skirt", "width": 5, "section": "ROUND", "name": "Rim"}, view=view)
        _ = ball("Head", at=(0.0, 0.0, 1.4), radius=0.3)
        names = ("Skirt", "Lining", "Rim")
        before = [places(bpy.data.objects[name]) for name in names]
        gap = BVHTree.FromPolygons(before[0].tolist(), [face.vertices[:] for face in bpy.data.objects["Skirt"].data.polygons])
        off = [gap.find_nearest(Vector(place))[3] for place in before[2].tolist()]
        told = self.do({"do": "settle", "on": "Skirt"}, view=view)["steps"][0]
        self.assertEqual(sorted(told["with"]), ["Lining", "Rim"])
        after = [places(bpy.data.objects[name]) for name in names]
        self.assertGreater(float(np.linalg.norm(after[0] - before[0], axis=1).max()), 0.05)
        np.testing.assert_allclose(np.linalg.norm(after[0] - after[1], axis=1), np.linalg.norm(before[0] - before[1], axis=1), atol=0.02)
        gap = BVHTree.FromPolygons(after[0].tolist(), [face.vertices[:] for face in bpy.data.objects["Skirt"].data.polygons])
        np.testing.assert_allclose(np.array([gap.find_nearest(Vector(place))[3] for place in after[2].tolist()], dtype=np.float64), np.array(off, dtype=np.float64), atol=0.03)
        told = self.do({"do": "settle", "on": "Skirt", "with": []}, view=view)["steps"][0]
        self.assertEqual(told["with"], [])

    def test_what_lies_over_folds_is_not_torn_by_them(self) -> None:
        """A sash round a pleated skirt touches the crests alone: the cloth nearest to it is now one side of a fold, now the other, and these go apart."""
        _ = self.skirt(fold=24)
        view = self.canvas()
        _ = self.do({"do": "revolve", "profile": [[256 + 3 * k, 118 + 5 * k] for k in range(22)], "axis": [[200, 100], [200, 300]], "sides": 144, "close": False, "name": "Sash"}, view=view)
        sash = bpy.data.objects["Sash"]
        ends = np.array([edge.vertices[:] for edge in sash.data.edges])
        before, long = places(sash), self.lengths(sash)
        told = self.do({"do": "settle", "on": "Skirt", "with": "Sash", "keep": 0.35, "time": 0.7}, view=view)["steps"][0]
        self.assertEqual(told["with"], ["Sash"])
        went = places(sash) - before
        self.assertGreater(float(np.linalg.norm(went, axis=1).max()), 0.05)
        apart = np.linalg.norm(went[ends[:, 0]] - went[ends[:, 1]], axis=1) / long
        self.assertLess(float(np.quantile(apart, 0.99)), 0.25)

    def test_wrong_words(self) -> None:
        _ = self.sheet()
        view = self.canvas()
        for step, said in (({"on": "Sheet", "onto": "Sheet"}, "in 'on' too"), ({"on": "Sheet", "wind": 3}, "wind"), ({"on": "Sheet", "keep": 2}, "keep"), ({"on": "Nothing"}, "Nothing")):
            with self.subTest(step=step), self.assertRaisesRegex(Exception, said):
                _ = self.do({"do": "settle", **step}, view=view)


class Posed(unittest.TestCase):
    """A figure with a skeleton, made once and put back after each test."""

    figure: ClassVar[bpy.types.Object]
    body: ClassVar[bpy.types.Object]
    tall: ClassVar[float]
    view: str = ""

    @classmethod
    @override
    def setUpClass(cls) -> None:
        empty()
        _ = hero.base_character()
        cls.figure = next(obj for obj in bpy.data.objects if obj.type == 'ARMATURE')
        cls.body = max((obj for obj in bpy.data.objects if obj.type == 'MESH' and obj.find_armature() == cls.figure), key=lambda obj: len(obj.data.vertices))
        cls.tall = float(cls.body.dimensions.z)

    @override
    def setUp(self) -> None:
        history.clear()
        self.view = str(hand.look(view="front", at=(0, 0, 0.5 * self.tall), across=1.4 * self.tall, size=600)["view"])

    @override
    def tearDown(self) -> None:
        while history:
            _ = hand.undo(force=True)

    def do(self, *steps: dict[str, Any]) -> dict[str, Any]:
        return hand.do(list(steps), view=self.view, draw=False)

    def bases(self) -> Any:
        return np.array([bone.matrix_basis[:] for bone in self.figure.pose.bones]).reshape(-1, 4, 4)

    def test_every_stance_stands_and_goes_again(self) -> None:
        before = self.bases()
        for stance in hand._pose.STANCES:
            with self.subTest(stance=stance):
                told = self.do({"do": "pose", "stance": stance, "on": self.figure.name})["steps"][0]
                self.assertGreater(float(np.abs(self.bases() - before).max()), 0.05)
                self.assertTrue({"head", "hand_l", "hand_r", "foot_l", "foot_r"} <= set(told["joints"]))
                if stance not in {"LEAP", "SIT", "KNEEL"}:  # both feet near the ground, the head above everything
                    ys = {part: at[1] for part, at in told["joints"].items()}
                    self.assertEqual(min(ys, key=lambda part: ys[part]) in {"head", "hand_l", "hand_r"}, True, ys)
                    self.assertGreater(min(ys["foot_l"], ys["foot_r"]), max(ys["knee_l"], ys["knee_r"]))
                _ = hand.undo()
                np.testing.assert_allclose(self.bases(), before, atol=1e-6)

    def test_a_pose_tells_how_the_figure_stands(self) -> None:
        name = self.figure.name
        stands = self.do({"do": "pose", "stance": "POISE", "on": name})["steps"][0]["stands"]
        self.assertEqual(stands["on"], "foot_r")  # the left knee is the free one
        self.assertGreater(stands["knees"]["r"], stands["knees"]["l"] + 15)
        self.assertLess(stands["hips"] * stands["shoulders"], 0)  # they answer one another
        self.assertLess(abs(stands["head_past"]), 0.05 * 600 / 1.4)
        _ = hand.undo()
        level = self.do({"do": "pose", "turn": {"head": ["twist", 0.01]}, "on": name})["steps"][0]["stands"]
        self.assertEqual([level[part] for part in ("hips", "waist", "shoulders")], [0, 0, 0])
        self.assertNotIn("on", level)  # both legs alike
        tipped = self.do({"do": "pose", "turn": {"pelvis": ["tilt", 15]}, "on": name})["steps"][0]["stands"]
        self.assertAlmostEqual(abs(tipped["hips"]), 15, delta=3)
        self.assertAlmostEqual(tipped["waist"], tipped["hips"], delta=2)  # a belt goes with the hips
        # bent back low down the belt is level again, high up it is not, whatever the hips do
        found = {}
        for bone in ("spine_01", "spine_04"):
            found[bone] = self.do({"do": "pose", "turn": {bone: ["tilt", -15]}, "on": name})["steps"][0]["stands"]
            _ = hand.undo()
            self.assertAlmostEqual(found[bone]["hips"], tipped["hips"], delta=1)
        self.assertLess(abs(found["spine_01"]["waist"]), 4)
        self.assertGreater(abs(found["spine_04"]["waist"]), 10)
        self.assertLess(max(abs(entry["shoulders"]) for entry in found.values()), 4)
        side = str(hand.look(view="right", at=(0, 0, 0.5 * self.tall), across=1.4 * self.tall, size=600)["view"])
        ends = hand.do([{"do": "pose", "turn": {"head": ["twist", 0.01]}, "on": name}], view=side, draw=False)["steps"][0]["stands"]
        self.assertFalse({"hips", "waist", "shoulders"} & set(ends))  # seen from the end of those lines
        self.assertIn("knees", ends)

    def test_a_pose_tells_a_forearm_that_looks_short(self) -> None:
        name, scale = self.figure.name, 600 / 1.4  # pixels to the figure's height
        first = self.do({"do": "pose", "turn": {"head": ["twist", 0.01]}, "on": name})["steps"][0]
        hand_, elbow, shoulder = (np.array(first["joints"][part], dtype=float) for part in ("hand_l", "elbow_l", "shoulder_l"))
        out = float(np.sign(hand_[0] - shoulder[0]))
        told = {}
        for way, step in {"beside": {"to": [elbow[0] + out * 0.15 * scale, elbow[1]]}, "ahead": {"to": elbow.tolist(), "nearer": 0.15 * scale}}.items():
            down = [elbow[0], elbow[1] + 0.2 * scale, 0]
            told[way] = self.do({"do": "pose", "at": hand_.tolist(), **step, "toward": down, "on": name})["steps"][0]["stands"]["arms"]["l"]
            _ = hand.undo()
        upper = first["stands"]["arms"]["l"][0]
        self.assertAlmostEqual(upper, 1.0, delta=0.15)
        self.assertGreater(told["beside"][1], told["ahead"][1] + 0.25)  # the same forearm, seen from its side and from its end
        side = str(hand.look(view="right", at=(0, 0, 0.5 * self.tall), across=1.4 * self.tall, size=600)["view"])
        ends = hand.do([{"do": "pose", "turn": {"head": ["twist", 0.01]}, "on": name}], view=side, draw=False)["steps"][0]["stands"]["arms"]["l"]
        self.assertLess(ends[0], upper)  # an arm held out aside is shorter from there

    def test_a_pose_tells_a_knee_that_sticks_out(self) -> None:
        name, scale = self.figure.name, 600 / 1.4  # pixels to the figure's height
        joints = self.do({"do": "pose", "turn": {"head": ["twist", 0.01]}, "on": name})["steps"][0]["joints"]
        foot, knee, other = (np.array(joints[part], dtype=float) for part in ("foot_l", "knee_l", "foot_r"))
        out = float(np.sign(foot[0] - other[0]))  # which way in the picture is away from the other leg
        told = {}
        for way in ("aside", "ahead"):
            to = {"aside": [knee[0] + out * 0.3 * scale, knee[1], 0.02 * scale], "ahead": [foot[0], knee[1], 0.3 * scale]}[way]
            steps = [{"do": "pose", "at": foot.tolist(), "to": [foot[0], foot[1] - 0.08 * scale], "toward": to, "on": name}]
            told[way] = self.do(*steps)["steps"][0]["stands"]
            _ = hand.undo()
        kinks = {way: out * (entry["legs"]["l"][0] - entry["legs"]["l"][1]) for way, entry in told.items()}
        self.assertGreater(kinks["aside"], 40)  # the thigh leans out and the shin comes back
        self.assertLess(abs(kinks["ahead"]), 12)  # bent as far, but to the viewer
        self.assertAlmostEqual(told["aside"]["knees"]["l"], told["ahead"]["knees"]["l"], delta=4)
        self.assertLess(max(abs(lean) for lean in told["aside"]["legs"]["r"]), 12)  # the other leg stands

    def test_a_coat_tail_does_not_bend_with_the_knee(self) -> None:
        across, down = np.meshgrid(np.linspace(0.06, 0.13, 3), np.linspace(0.52, 0.08, 23))
        spots = self.tall * np.stack([across, np.full(across.shape, 0.16), down], axis=-1).reshape(-1, 3)
        index = np.arange(across.size).reshape(across.shape)
        faces = np.stack([index[:-1, :-1], index[1:, :-1], index[1:, 1:], index[:-1, 1:]], axis=-1).reshape(-1, 4)
        mesh = bpy.data.meshes.new("Tail")
        mesh.from_pydata(spots.tolist(), [], faces.tolist())
        tail = bpy.data.objects.new("Tail", mesh)
        bpy.context.collection.objects.link(tail)
        bpy.context.view_layer.update()
        try:
            _ = self.do({"do": "pose", "stance": "KNEEL", "on": self.figure.name})
            bones = self.figure.pose.bones
            bent = min(bones[f"thigh_{side}"].vector.normalized().dot(bones[f"calf_{side}"].vector.normalized()) for side in "lr")
            self.assertLess(bent, 0.5)  # a knee does
            shown_ = tail.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
            rows = np.array([tuple(tail.matrix_world @ vertex.co) for vertex in shown_.vertices]).reshape(23, 3, 3).mean(axis=1)
            steps = np.diff(rows[4:], axis=0)
            steps /= np.linalg.norm(steps, axis=1, keepdims=True)
            self.assertGreater(float((steps[1:] * steps[:-1]).sum(axis=1).min()), 0.9)
            self.assertGreater(float(steps[0] @ steps[-1]), 0.75)
        finally:
            _ = hand.undo(force=True)
            bpy.data.objects.remove(tail)

    def limb(self, obj: bpy.types.Object, bones: tuple[str, str, str]) -> tuple[Any, float, float]:
        """How far out of the bend a posed limb reaches, how far its inner edge is, both from the joint, and the way out of the bend."""
        bpy.context.view_layer.update()
        ends = [np.array((self.figure.matrix_world @ self.figure.pose.bones[name].head)[:]) for name in bones]
        ways = [(end - ends[1]) / np.linalg.norm(end - ends[1]) for end in (ends[0], ends[2])]
        out = -(ways[0] + ways[1]) / np.linalg.norm(ways[0] + ways[1])
        shown_ = obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
        off = np.array([tuple(obj.matrix_world @ vertex.co) for vertex in shown_.vertices]) - ends[1]
        across, axis = off @ (ways[0] - ways[1]), off @ np.cross(ways[0], ways[1])
        height = (off @ out)[(np.linalg.norm(off, axis=1) < 0.07 * self.tall) & (np.abs(across) < 0.015 * self.tall) & (np.abs(axis) < 0.02 * self.tall)]
        return out, float(height.max()), float(height.min())

    def around(self, obj: bpy.types.Object, bones: tuple[str, str], share: float) -> tuple[Any, float]:
        """The vertices round a limb at a place between two joints, from its middle line, as it was built; and how wide it is there."""
        ends = [np.array((self.figure.matrix_world @ self.figure.data.bones[name].head_local)[:]) for name in bones]
        way = ends[1] - ends[0]
        off = places(obj) - ends[0]
        t = off @ way / float(way @ way)
        out = off - t[:, None] * way
        out = out[(np.abs(t - share) < 0.05) & (np.linalg.norm(out, axis=1) < 0.09 * self.tall)]
        return out, float(np.median(np.linalg.norm(out, axis=1)))

    def test_a_limb_gets_its_form(self) -> None:
        """Narrow above the elbow, wide below it and slim at the wrist, on one side or both, and nothing else moves."""
        arm, before = ("upperarm_l", "lowerarm_l", "hand_l"), places(self.body)
        at = (((arm[0], arm[1]), 0.85, 0.85), ((arm[1], arm[2]), 0.25, 1.15), ((arm[1], arm[2]), 0.85, 0.8))
        was = [self.around(self.body, bones, share)[1] for bones, share, _want in at]
        width = [[0.5, 1.0], [0.8, 0.85], [0.9, 0.85], [1.15, 1.15], [1.35, 1.15], [1.8, 0.8], [1.95, 0.8]]
        for turned in (False, True):  # a pose makes no difference to it
            with self.subTest(posed=turned):
                pose = [{"do": "pose", "turn": {"forearm_l": ["flex", 70]}, "on": self.figure.name}] if turned else []
                told = self.do(*pose, {"do": "limb", "at": "arm_l", "width": width, "on": self.body.name})["steps"][-1]
                self.assertEqual((list(told["limbs"]), told["on"]), (["arm_l"], [self.body.name]))
                for (bones, share, want), old in zip(at, was, strict=True):
                    self.assertAlmostEqual(self.around(self.body, bones, share)[1] / old, want, delta=0.04)
                moved = np.linalg.norm(places(self.body) - before, axis=1)
                self.assertLess(float(moved[before[:, 0] < 0.05 * self.tall].max()), 1e-5)
                _ = hand.undo()
                np.testing.assert_allclose(places(self.body), before, atol=1e-6)
        both = self.do({"do": "limb", "at": "arm_l", "width": width, "mirror": "X", "on": self.body.name})["steps"][0]
        self.assertEqual(sorted(both["limbs"]), ["arm_l", "arm_r"])
        self.assertLess(both["limbs"]["arm_r"][-1][1], 0.85 * both["limbs"]["arm_r"][3][1])

    def test_a_limb_swells_to_one_side(self) -> None:
        """A calf is full on its outer side, and a stocking over it goes along; a kneecap lies in front."""
        view = str(hand.look(view="front", at=(0, 0, 0.3 * self.tall), across=0.6 * self.tall, size=600)["view"])
        eye = _eyes.held(view).view
        knee, foot = (eye.project(np.array([(self.figure.matrix_world @ self.figure.pose.bones[name].head)[:]]))[0][0] for name in ("calf_l", "foot_l"))
        area = [[knee[0] - 70, knee[1]], [knee[0] + 70, knee[1]], [foot[0] + 70, foot[1] - 20], [foot[0] - 70, foot[1] - 20]]
        _ = hand.do([{"do": "faces", "op": "COVER", "on": self.body.name, "area": area, "through": True, "by": 2.0, "name": "Stocking"}], view=view, draw=False)
        stocking, bones = bpy.data.objects["Stocking"], ("calf_l", "foot_l")

        def sides(obj: bpy.types.Object, share: float) -> Any:
            out, _wide = self.around(obj, bones, share)
            return np.array([out[:, 0].max(), -out[:, 0].min(), -out[:, 1].min()])  # outer, inner, front

        old = {obj.name: sides(obj, 0.3) for obj in (self.body, stocking)}
        pixel, swells = 0.6 * self.tall / 600, [{"at": 1.3, "side": "OUT", "by": 8}]
        pole = ball("Pole", at=(0.3 * self.tall, 0.0, 0.3 * self.tall), radius=0.02)  # what stands beside the leg is not on it
        try:
            for tied in (False, True):  # it lies on the leg, whether it is tied to the bones by now or not
                pose = [{"do": "pose", "stance": "STAND", "on": self.figure.name, "wear": ["Stocking"]}] if tied else []
                told = hand.do([*pose, {"do": "limb", "at": "leg_l", "swells": swells}], view=view, draw=False)["steps"][-1]
                self.assertEqual(sorted(told["on"]), sorted([self.body.name, "Stocking"]))
                for obj in (self.body, stocking):
                    with self.subTest(on=obj.name, tied=tied):
                        grown = (sides(obj, 0.3) - old[obj.name]) / pixel
                        self.assertGreater(grown[0], 5.5)
                        self.assertLess(abs(grown[1]), 1.0)
                if not tied:
                    _ = hand.undo()
        finally:
            bpy.data.objects.remove(pole)
        knee_was = sides(self.body, 0.0)
        _ = hand.do([{"do": "limb", "at": "leg_l", "swells": [{"at": 1.0, "side": "front", "by": 6, "long": 0.12, "wide": 0.25}]}], view=view, draw=False)
        grown = (sides(self.body, 0.0) - knee_was) / pixel
        self.assertGreater(grown[2], 3.0)
        self.assertLess(float(np.abs(grown[:2]).max()), 1.0)

    def test_a_trunk_gets_its_form(self) -> None:
        """A waist, and ribs that swell to both sides or to one, in front beside the middle; arms, legs and head stay where they are."""
        before, pixel = places(self.body), 1.4 * self.tall / 600
        low, waist, high = (np.array((self.figure.matrix_world @ self.figure.data.bones[name].head_local)[:]) for name in ("pelvis", "spine_03", "neck_01"))
        was = self.around(self.body, ("pelvis", "spine_03"), 0.95)[1]
        told = self.do({"do": "limb", "at": "trunk", "width": [[0.5, 1.0], [0.85, 0.85], [1.05, 0.85], [1.4, 1.0]], "on": self.body.name})["steps"][0]
        self.assertEqual((list(told["limbs"]), told["on"]), (["trunk"], [self.body.name]))
        self.assertAlmostEqual(self.around(self.body, ("pelvis", "spine_03"), 0.95)[1] / was, 0.85, delta=0.04)
        far = (np.abs(before[:, 0]) > 0.2 * self.tall) | (before[:, 2] > high[2] + 0.04 * self.tall) | (before[:, 2] < low[2] - 0.12 * self.tall)
        self.assertLess(float(np.linalg.norm(places(self.body) - before, axis=1)[far].max()), 1e-5)
        _ = hand.undo()
        ribs = np.abs(before[:, 2] - (waist + 0.4 * (high - waist))[2]) < 0.02 * self.tall
        ribs &= np.abs(before[:, 0]) < 0.1 * self.tall
        for swell, both, front in (({"side": "OUT"}, True, False), ({"side": "LEFT"}, False, False), ({"side": "FRONT", "aside": 40, "wide": 0.25}, True, True)):
            with self.subTest(swell=swell):
                _ = self.do({"do": "limb", "at": "trunk", "swells": [{"at": 1.4, "by": 5, "wide": 0.35, **swell}], "on": self.body.name})
                moved = np.linalg.norm(places(self.body) - before, axis=1) / pixel
                _ = hand.undo()
                left, right = moved[ribs & (before[:, 0] > 0.02 * self.tall)].max(), moved[ribs & (before[:, 0] < -0.02 * self.tall)].max()
                middle = moved[ribs & (np.abs(before[:, 0]) < 0.006 * self.tall)].max()
                self.assertGreater(left, 3.5)
                self.assertLess(middle, 0.6 * left)
                if both:
                    self.assertAlmostEqual(right, left, delta=0.5)
                else:
                    self.assertLess(right, 0.1)
                most = before[ribs][moved[ribs].argmax()]
                self.assertEqual(bool(waist[1] - most[1] > abs(most[0])), front)
        for wrong, why in (({"at": "trunk", "swells": [{"at": 1, "side": "IN", "by": 3}]}, "for trunk"), ({"at": "arm_l", "swells": [{"at": 1, "side": "LEFT", "by": 3}]}, "for arm_l"),
                           ({"at": "trunk", "swells": [{"at": 1, "side": "OUT", "aside": 20, "by": 3}]}, "off FRONT or BACK")):
            with self.subTest(why=why), self.assertRaisesRegex(ValueError, why):
                _ = self.do({"do": "limb", "on": self.body.name, **wrong})

    def test_a_limb_says_why_not(self) -> None:
        for step, error in (({"at": "arm"}, "arm_l"), ({"at": [5, 5]}, "no arm or leg is near"), ({"width": [[1.2, 1], [0.9, 1]]}, "go up"), ({"width": [0.9, 0.8]}, "pairs"),
                            ({"swells": [{"at": 1, "side": "LEFT", "by": 3}]}, "side must be"), ({"swells": [{"at": 1, "by": 3}]}, "needs"), ({"swells": [{"at": 1, "side": "IN", "by": 3, "size": 2}]}, "no 'size'")):
            with self.subTest(step=step), self.assertRaisesRegex((ValueError, TypeError), error):
                _ = self.do({"do": "limb", "at": "arm_l", "on": self.body.name, **step})
        before = places(self.body)
        told = self.do({"do": "limb", "at": "leg_r"})["steps"][0]
        self.assertEqual((told["moved_px"], told["limbs"]["leg_r"][0]), (0.0, [0.5, 1.0]))
        np.testing.assert_allclose(places(self.body), before)

    def test_a_bent_joint_gets_its_bone(self) -> None:
        name, before = self.figure.name, places(self.body)
        turns = {"forearm_l": ["flex", 80], "forearm_r": ["flex", 120], "thigh_l": ["flex", 60], "calf_l": ["flex", 85]}
        joints = self.do({"do": "pose", "turn": turns, "on": name})["steps"][0]["joints"]
        for at, bones in (("elbow_l", ("upperarm_l", "lowerarm_l", "hand_l")), ("elbow_r", ("upperarm_r", "lowerarm_r", "hand_r")), ("knee_l", ("thigh_l", "calf_l", "foot_l"))):
            for where in (at, joints[at]):
                with self.subTest(joint=at, where=where):
                    _out, was, inner = self.limb(self.body, bones)
                    told = self.do({"do": "joint", "at": where, "on": self.body.name})["steps"][0]
                    self.assertEqual((told["joint"], told["on"]), (at, [self.body.name]))
                    self.assertGreater(told["moved_px"], 1.0)
                    _out, now, crease = self.limb(self.body, bones)
                    self.assertGreater(now, was + 0.002 * self.tall)  # a point
                    if told["bent"] < 130:  # in a sharper bend the two halves lie side by side there
                        self.assertGreaterEqual(crease, inner - 0.001 * self.tall)
                    moved = np.linalg.norm(places(self.body) - before, axis=1)
                    self.assertLess(int((moved > 1e-5).sum()), 0.2 * len(moved))  # only what is near it
                    _ = hand.undo()
                    np.testing.assert_allclose(places(self.body), before, atol=1e-6)

    def test_a_joint_takes_along_what_lies_on_the_limb(self) -> None:
        """A sleeve over the elbow and a glove that ends below it stay on the arm; a mesh too coarse for a corner gets finer."""
        name = self.figure.name
        view = str(hand.look(view="front", at=(0.25 * self.tall, 0, 0.75 * self.tall), across=0.6 * self.tall, size=600)["view"])
        eye = _eyes.held(view).view
        bones = self.figure.pose.bones
        marks = eye.project(np.array([(self.figure.matrix_world @ bones[f"{part}_l"].head)[:] for part in ("upperarm", "lowerarm", "hand")]))[0]

        def piece(start: Any, end: Any, wide: float = 60.0) -> list[list[float]]:
            way = (end - start) / np.linalg.norm(end - start)
            side = wide * np.array((-way[1], way[0]))
            return [spot.tolist() for spot in (start + side, end + side, end - side, start - side)]

        shoulder, elbow, wrist = marks
        cover = {"do": "faces", "op": "COVER", "on": self.body.name, "through": True}
        _ = hand.do([{**cover, "area": piece(shoulder + 0.5 * (elbow - shoulder), wrist), "by": 1.0, "name": "Sleeve"},
                     {**cover, "area": piece(elbow + 0.4 * (wrist - elbow), wrist), "by": 2.5, "name": "Glove"},
                     {"do": "pose", "turn": {"forearm_l": ["flex", 85]}, "on": name}], view=view, draw=False)
        sleeve, glove = bpy.data.objects["Sleeve"], bpy.data.objects["Glove"]
        count = len(sleeve.data.vertices)
        _out, was, _inner = self.limb(sleeve, ("upperarm_l", "lowerarm_l", "hand_l"))
        old = places(glove)
        told = self.do({"do": "joint", "at": "elbow_l", "on": ["Sleeve", "Glove"], "point": 0.9})["steps"][0]
        self.assertEqual(told["on"], ["Sleeve", "Glove"])
        _out, now, _inner = self.limb(sleeve, ("upperarm_l", "lowerarm_l", "hand_l"))
        self.assertGreater(now, was + 0.004 * self.tall)
        self.assertGreaterEqual(len(sleeve.data.vertices), count)
        self.assertGreater(float(np.abs(places(glove) - old).max()), 1e-4)

    def test_a_joint_says_why_not(self) -> None:
        name = self.figure.name
        for step, error in (({"at": "elbow_l"}, "straight"), ({"at": "elbow"}, "elbow_l"), ({"at": [5, 5]}, "no elbow or knee is near"), ({"at": "knee_l", "point": 2}, "point")):
            with self.subTest(step=step), self.assertRaisesRegex(ValueError, error):
                _ = self.do({"do": "pose", "turn": {"forearm_l": ["flex", -25]}, "on": name}, {"do": "joint", "on": self.body.name, **step})
        stone = ball("Stone", at=(0.6, 0.0, 1.0), radius=0.05)
        try:
            with self.assertRaisesRegex(ValueError, "not a mesh tied"):
                _ = self.do({"do": "pose", "turn": {"forearm_l": ["flex", 80]}, "on": name, "wear": []}, {"do": "joint", "at": "elbow_l", "on": [self.body.name, "Stone"]})
        finally:
            bpy.data.objects.remove(stone)

    def test_long_hair_hangs_down_again(self) -> None:
        """What a tilted head swings aside falls straight below it, as long as it was, and stays where it is held."""
        name, tall = self.figure.name, self.tall
        across, down = np.meshgrid(np.linspace(-0.03, 0.03, 4), np.linspace(0.93, 0.5, 40))
        spots = tall * np.stack([across, np.full(across.shape, 0.14), down], axis=-1).reshape(-1, 3)
        index = np.arange(across.size).reshape(across.shape)
        mesh = bpy.data.meshes.new("Lock")
        mesh.from_pydata(spots.tolist(), [], np.stack([index[:-1, :-1], index[1:, :-1], index[1:, 1:], index[:-1, 1:]], axis=-1).reshape(-1, 4).tolist())
        lock = bpy.data.objects.new("Lock", mesh)
        bpy.context.collection.objects.link(lock)
        bpy.context.view_layer.update()

        def line() -> Any:
            """The middle of each row, as it is seen."""
            bpy.context.view_layer.update()
            shown_ = lock.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
            return np.array([tuple(lock.matrix_world @ vertex.co) for vertex in shown_.vertices]).reshape(40, 4, 3).mean(axis=1)

        def long(rows: Any) -> float:
            return float(np.linalg.norm(np.diff(rows, axis=0), axis=1).sum())

        def aside(rows: Any) -> float:
            """How far from upright its lower third is, in degrees."""
            way = rows[-1] - rows[-14]
            return math.degrees(math.acos(-way[2] / np.linalg.norm(way)))

        try:
            with self.assertRaisesRegex(ValueError, "tied to no skeleton"):
                _ = self.do({"do": "hang", "on": "Lock"})
            _ = self.do({"do": "pose", "turn": {"head": ["tilt", 0.0]}, "on": name, "wear": ["Lock"]})
            self.assertEqual({lock.vertex_groups[entry.group].name for vertex in lock.data.vertices for entry in vertex.groups if entry.weight > 0.5}, {"head"})
            _ = self.do({"do": "pose", "turn": {"head": ["tilt", 25]}, "on": name})
            swung, before = line(), places(lock)
            self.assertGreater(aside(swung), 20.0)
            with self.assertRaisesRegex(ValueError, "nothing of it is below"):
                _ = self.do({"do": "hang", "on": "Lock", "at": [300, 595]})
            for keep, most in ((0.0, 2.0), (0.5, 16.0)):
                with self.subTest(keep=keep):
                    told = self.do({"do": "hang", "on": "Lock", "keep": keep})["steps"][0]
                    self.assertEqual(told["on"], ["Lock"])
                    self.assertAlmostEqual(told["swung"], 25.0, delta=2.0)
                    rows = line()
                    self.assertLess(aside(rows), most)
                    self.assertAlmostEqual(long(rows), long(swung), delta=0.01 * long(swung))
                    np.testing.assert_allclose(rows[0], swung[0], atol=1e-5)
                    _ = hand.undo()
                    np.testing.assert_allclose(places(lock), before, atol=1e-6)
        finally:
            while history:
                _ = hand.undo(force=True)
            bpy.data.objects.remove(lock)

    def test_a_hand_goes_to_the_pixel(self) -> None:
        told = self.do({"do": "pose", "stance": "STAND", "on": self.figure.name})["steps"][0]
        x, y = told["joints"]["hand_l"]
        goal = [x + 20, y - 110]
        told = self.do({"do": "pose", "at": [x, y], "to": goal, "on": self.figure.name})["steps"][0]
        np.testing.assert_allclose(told["joints"]["hand_l"], goal, atol=14)  # the skin there is, its joint is a little behind

    def test_a_hand_points_and_faces_where_it_is_told(self) -> None:
        name = self.figure.name
        joints = self.do({"do": "pose", "turn": {"head": ["twist", 0.01]}, "on": name})["steps"][0]["joints"]
        bones = self.figure.pose.bones
        for side, way in (("l", 1), ("r", -1)):
            x, y = joints[f"hand_{side}"]
            goal = [x + 30 * way, y - 90]
            for fingers, palm in ([[goal[0] - 60 * way, goal[1] - 60], [goal[0], goal[1], 100]], [[goal[0], goal[1] - 100, 40], [goal[0] - 100 * way, goal[1]]]):
                with self.subTest(side=side, fingers=fingers, palm=palm):
                    told = self.do({"do": "pose", "at": [x, y], "to": goal, "toward": [goal[0] + 80 * way, goal[1] + 80], "fingers": fingers, "palm": palm, "on": name})["steps"][0]
                    there = told["joints"][f"hand_{side}"]
                    np.testing.assert_allclose(there, goal, atol=20)
                    wrist, index, middle, pinky = (np.array((self.figure.matrix_world @ bones[f"{part}_{side}"].head)[:]) for part in ("hand", "index_01", "middle_01", "pinky_01"))
                    _ = hand.undo()

                    def toward(spot: list[int], there: Any = there) -> Any:  # right, up and out of a picture from the front
                        way_ = np.array((spot[0] - there[0], -spot[2] if len(spot) > 2 else 0, there[1] - spot[1]), dtype=np.float64)
                        return way_ / np.linalg.norm(way_)

                    along = (middle - wrist) / np.linalg.norm(middle - wrist)
                    self.assertGreater(float(along @ toward(fingers)), 0.99)
                    faces = np.cross(index - pinky, along) * -way  # out of the palm
                    self.assertGreater(float(faces @ toward(palm)), 0.0)
                    level = toward(palm) - along * float(along @ toward(palm))
                    self.assertGreater(float(faces @ level) / float(np.linalg.norm(faces) * np.linalg.norm(level)), 0.95)
        with self.assertRaisesRegex(ValueError, "not on a hand"):
            _ = self.do({"do": "pose", "at": joints["knee_l"], "fingers": [10, 10], "on": name})

    def test_a_joint_is_held_through_what_covers_it(self) -> None:
        """Where a step told that a hand or a foot is, the next one can take hold of it, though a wide sleeve lies over it."""
        name = self.figure.name
        joints = self.do({"do": "pose", "turn": {"head": ["twist", 0.01]}, "on": name})["steps"][0]["joints"]
        for part, way in (("hand_l", (20, -60)), ("foot_r", (-12, -20))):
            with self.subTest(part=part):
                x, y = joints[part]
                _ = self.do({"do": "add", "kind": "BOX", "at": [x, y], "size": 60, "nearer": 60, "name": "Cover"})
                goal = [x + way[0], y + way[1]]
                there = self.do({"do": "pose", "at": [x, y], "to": goal, "on": name})["steps"][0]["joints"][part]
                np.testing.assert_allclose(there, goal, atol=4)
                _ = hand.undo(2)

    def test_a_posed_thing_is_moved_where_it_is_seen(self) -> None:
        """What hangs on a raised arm lies far from where it was made; a touch to it belongs where the picture shows it."""
        x, y = self.do({"do": "pose", "turn": {"head": ["twist", 0.01]}, "on": self.figure.name})["steps"][0]["joints"]["hand_l"]
        _ = hand.undo()
        _ = self.do({"do": "add", "kind": "BOX", "at": [x, y], "size": 36, "nearer": 30, "name": "Cube"})
        cube = bpy.data.objects["Cube"]

        def seen() -> Any:
            shown_ = cube.evaluated_get(bpy.context.evaluated_depsgraph_get())
            corners = np.array([(shown_.matrix_world @ vertex.co)[:] for vertex in shown_.data.vertices])
            return hand._eyes.held(self.view).view.project(corners)[0].mean(axis=0)

        made = seen()
        _ = self.do({"do": "pose", "turn": {"upperarm_l": ["flex", 60]}, "wear": "Cube", "on": self.figure.name})
        there = seen()
        self.assertGreater(float(np.linalg.norm(there - made)), 60.0)
        _ = self.do({"do": "move", "on": "Cube", "from": there.tolist(), "to": (there + (30.0, 12.0)).tolist(), "width": 4000})
        np.testing.assert_allclose(seen() - there, (30.0, 12.0), atol=2.0)

    def test_the_other_side_of_a_posed_thing_goes_too(self) -> None:
        """A rig never lies exactly as it was built, and a figure is touched up in its pose: 'mirror' is not lost for that."""
        before = places(self.body)
        joints = self.do({"do": "pose", "turn": {"upperarm_l": ["flex", 50]}, "on": self.figure.name})["steps"][0]["joints"]
        x, y = joints["knee_l"]
        for mirror, sides in (("", 1), ("X", 2)):
            with self.subTest(mirror=mirror):
                _ = self.do({"do": "move", "on": self.body.name, "from": [x, y], "to": [x + 12, y], "width": 60, "mirror": mirror})
                moved = places(self.body) - before
                far = np.linalg.norm(moved, axis=1)
                self.assertGreater(float(far.max()), 0.01)
                most = [float(far[side].max()) for side in (before[:, 0] > 0.02, before[:, 0] < -0.02)]
                self.assertEqual(sum(value > 0.5 * max(most) for value in most), sides)
                if sides == 2:
                    left, right = moved[before[:, 0] > 0.02].sum(axis=0), moved[before[:, 0] < -0.02].sum(axis=0)
                    np.testing.assert_allclose(left * (-1.0, 1.0, 1.0), right, atol=0.05 * float(np.linalg.norm(left)))
                _ = hand.undo()
                np.testing.assert_allclose(places(self.body), before, atol=1e-6)

    def test_what_is_worn_comes_along(self) -> None:
        told = self.do({"do": "pose", "stance": "STAND", "on": self.figure.name})["steps"][0]
        _ = hand.undo()
        start = self.do({"do": "pose", "turn": {"head": ["twist", 0.01]}, "on": self.figure.name})["steps"][0]["joints"]["head"]
        _ = hand.undo()
        _ = self.do({"do": "add", "kind": "BOX", "at": [start[0], start[1] - 60], "size": 30, "name": "Hat"})
        hat = bpy.data.objects["Hat"]
        before = np.array(hat.matrix_world)[:3, 3]
        told = self.do({"do": "pose", "stance": "CAST", "wear": "Hat", "on": self.figure.name})["steps"][0]
        self.assertEqual(told["tied"], ["Hat"])
        self.assertEqual(hat.find_armature(), self.figure)
        sight = hat.evaluated_get(bpy.context.evaluated_depsgraph_get())
        corners = np.array([(sight.matrix_world @ vertex.co)[:] for vertex in sight.data.vertices])
        rest = np.array([(hat.matrix_world @ vertex.co)[:] for vertex in hat.data.vertices])
        self.assertGreater(float(np.linalg.norm(corners.mean(axis=0) - rest.mean(axis=0))), 0.02)
        # Hard: a box stays a box.
        for places_ in (corners, rest):
            places_ -= places_.mean(axis=0)
        np.testing.assert_allclose(np.linalg.norm(corners, axis=1), np.linalg.norm(rest, axis=1), rtol=0.02)
        _ = hand.undo()
        self.assertIsNone(hat.find_armature())
        np.testing.assert_allclose(np.array(hat.matrix_world)[:3, 3], before, atol=1e-6)

    def test_a_glove_stays_on_the_skin_of_a_bent_arm(self) -> None:
        """What lies on the skin bends just as it does, and swells with it: no skin comes through."""
        joints = self.do({"do": "pose", "stance": "STAND", "rest": True, "on": self.figure.name})["steps"][0]["joints"]
        _ = hand.undo()
        joints = self.do({"do": "pose", "rest": True, "on": self.figure.name})["steps"][0]["joints"]
        a, b = np.array(joints["shoulder_l"], dtype=float), np.array(joints["hand_l"], dtype=float)
        along = (b - a) / np.linalg.norm(b - a)
        aside = np.array([-along[1], along[0]]) * 45.0
        from_, to = a + 0.3 * (b - a), a + 0.9 * (b - a)
        area = [(from_ + aside).tolist(), (to + aside).tolist(), (to - aside).tolist(), (from_ - aside).tolist()]
        _ = self.do({"do": "faces", "op": "COVER", "on": self.body.name, "area": area, "through": True, "by": 0.5, "name": "Glove"})
        glove = bpy.data.objects["Glove"]
        self.assertGreater(len(glove.data.vertices), 50)
        _ = self.do({"do": "pose", "turn": {"forearm_l": ["flex", 75]}, "on": self.figure.name})
        self.assertEqual(glove.find_armature(), self.figure)
        graph = bpy.context.evaluated_depsgraph_get()
        for modifier in self.body.modifiers:  # the skin alone, without the hull that its line is drawn with
            modifier.show_viewport = modifier.type == 'ARMATURE'
        graph.update()
        skin = self.body.evaluated_get(graph)
        tree = BVHTree.FromPolygons([skin.matrix_world @ vertex.co for vertex in skin.data.vertices], [face.vertices[:] for face in skin.data.polygons])
        worn = glove.evaluated_get(graph)
        over = []
        for vertex in worn.data.vertices:
            spot = worn.matrix_world @ vertex.co
            near, normal, _index, _far = tree.find_nearest(spot)
            assert near is not None
            over.append((spot - near).dot(normal))
        for modifier in self.body.modifiers:
            modifier.show_viewport = True
        self.assertGreater(float((np.array(over) > 0.0).mean()), 0.985)

    def test_a_sheet_over_a_bent_arm(self) -> None:
        """It lies where the arm is now, and goes with it from then on; on a figure that stands as it was built it is tied with the rest."""
        name = self.figure.name

        def cover(joints: Any, sheet: str, **more: Any) -> bpy.types.Object:
            a, b = np.array(joints["elbow_l"], dtype=float), np.array(joints["hand_l"], dtype=float)
            aside = np.array([a[1] - b[1], b[0] - a[0]]) / np.linalg.norm(b - a) * 30.0
            ends = [a + 0.3 * (b - a), a + 0.7 * (b - a)]
            area = [(ends[0] + aside).tolist(), (ends[1] + aside).tolist(), (ends[1] - aside).tolist(), (ends[0] - aside).tolist()]
            _ = self.do({"do": "faces", "op": "COVER", "on": self.body.name, "area": area, "through": True, "by": 1, "name": sheet, **more})
            return bpy.data.objects[sheet]

        def off(sheet: bpy.types.Object) -> float:
            graph = bpy.context.evaluated_depsgraph_get()
            skin, worn = self.body.evaluated_get(graph), sheet.evaluated_get(graph)
            tree = BVHTree.FromPolygons([skin.matrix_world @ vertex.co for vertex in skin.data.vertices], [face.vertices[:] for face in skin.data.polygons])
            return max(tree.find_nearest(worn.matrix_world @ vertex.co)[3] for vertex in worn.data.vertices)

        for modifier in self.body.modifiers:
            modifier.show_viewport = modifier.type == 'ARMATURE'
        joints = self.do({"do": "pose", "rest": True, "on": name})["steps"][0]["joints"]
        self.assertIsNone(cover(joints, "Early").find_armature())
        _ = hand.undo()
        joints = self.do({"do": "pose", "turn": {"forearm_l": ["flex", 80]}, "wear": [], "on": name})["steps"][0]["joints"]
        with self.assertRaisesRegex(ValueError, "one side after the other"):
            _ = cover(joints, "Both", mirror="X")
        sheet = cover(joints, "Sleeve")
        self.assertGreater(len(sheet.data.vertices), 20)
        self.assertEqual(sheet.find_armature(), self.figure)
        self.assertLess(off(sheet), 0.006 * self.tall)
        _ = self.do({"do": "pose", "turn": {"forearm_l": ["flex", -50], "upperarm_l": ["abduct", 30]}, "wear": [], "on": name})
        self.assertLess(off(sheet), 0.006 * self.tall)
        for modifier in self.body.modifiers:
            modifier.show_viewport = True

    def test_a_rim_stays_on_its_cuff(self) -> None:
        """What lies on a thing goes as that does where a limb bends: by the skin alone, the two would sink into each other."""
        scale = 600 / (1.4 * self.tall)

        def at(x: float, z: float) -> list[float]:
            return [300 + x * self.tall * scale, 300 - (z - 0.5) * self.tall * scale]

        def off() -> Any:
            graph = bpy.context.evaluated_depsgraph_get()
            rim, cuff = (bpy.data.objects[name].evaluated_get(graph) for name in ("Rim", "Cuff"))
            tree = BVHTree.FromPolygons([cuff.matrix_world @ vertex.co for vertex in cuff.data.vertices], [face.vertices[:] for face in cuff.data.polygons])
            return np.array([tree.find_nearest(rim.matrix_world @ vertex.co)[3] for vertex in rim.data.vertices])

        knee = float(self.figure.matrix_world.to_translation().z + self.figure.data.bones["calf_l"].head_local.z) / self.tall
        _ = self.do({"do": "band", "path": [at(0.0, knee), at(0.2, knee)], "width": 40, "on": self.body.name, "lift": 3, "name": "Cuff"})
        _ = self.do({"do": "band", "path": [at(0.0, knee + 0.02), at(0.2, knee + 0.02)], "width": 5, "on": "Cuff", "lift": 1, "name": "Rim"})
        before = off()
        _ = self.do({"do": "pose", "turn": {"calf_l": ["flex", 60]}, "on": self.figure.name})
        parted = np.abs(off() - before)
        self.assertLess(float(np.percentile(parted, 95)), 0.003 * self.tall)  # tied by the skin alone, 0.0064

    def test_coat_tails_hang_smoothly_with_their_lining(self) -> None:
        """What hangs behind both legs goes with each a little: no jump from one place to the next, and none between a cloth and what lines it."""
        side = str(hand.look(view="right", at=(0, 0, 0.5 * self.tall), across=1.4 * self.tall, size=600)["view"])
        scale = 600 / 1.4

        def at(y: float, z: float) -> list[float]:
            return [300 + y * scale, 300 - (z - 0.5) * scale]

        tails = {"do": "revolve", "profile": [at(0.05, 0.62), at(0.12, 0.52), at(0.20, 0.40), at(0.30, 0.22)], "axis": [at(0.0, 0.62), at(0.05, 0.2)], "sides": 160, "pleats": 12, "fold": 8,
                 "vary": 0.8, "close": False, "depth": self.body.name, "name": "Cone"}
        _ = hand.do([tails, {"do": "faces", "op": "COVER", "on": "Cone", "area": [at(0.02, 0.63), at(0.02, 0.5), at(0.12, 0.3), at(0.2, 0.2), at(0.5, 0.2), at(0.5, 0.63)], "through": True,
                             "by": 0, "name": "Tail"}, {"do": "remove", "on": "Cone"}, {"do": "faces", "op": "COVER", "on": "Tail", "all": True, "by": -1, "name": "Lining"}], view=side, draw=False)
        cloth, lining = bpy.data.objects["Tail"], bpy.data.objects["Lining"]
        rest = places(cloth)
        ends = np.array([edge.vertices[:] for edge in cloth.data.edges])
        long = np.linalg.norm(rest[ends[:, 0]] - rest[ends[:, 1]], axis=1)
        apart = np.linalg.norm(rest - places(lining), axis=1)
        _ = self.do({"do": "pose", "turn": {"thigh_l": [["flex", 35], ["abduct", 12]], "calf_l": ["flex", 60], "thigh_r": ["twist", 20]}, "on": self.figure.name})
        graph = bpy.context.evaluated_depsgraph_get()
        moved = [np.array([(sight.matrix_world @ vertex.co)[:] for vertex in sight.data.vertices]) for sight in (cloth.evaluated_get(graph), lining.evaluated_get(graph))]
        steps = moved[0] - rest
        self.assertGreater(float(np.linalg.norm(steps, axis=1).max()), 0.02 * self.tall)
        jump = np.linalg.norm(steps[ends[:, 0]] - steps[ends[:, 1]], axis=1) / np.maximum(long, 0.002 * self.tall)
        self.assertLess(float(jump.max()), 2.1)  # cut to four bones before a leg's were made one, 2.6
        self.assertLess(float(np.quantile(np.abs(np.linalg.norm(moved[0] - moved[1], axis=1) - apart), 0.99)), 0.0008 * self.tall)  # tied each by itself, 0.0016
        for obj in (cloth, lining):
            self.assertLessEqual(max(sum(entry.weight > 1e-6 for entry in vertex.groups) for vertex in obj.data.vertices), 8)

    def test_a_vest_bends_in_wide_curves(self) -> None:
        """The skin's weights have creases on the trunk, where a bone is one too many for a place: what is worn over it does not take them on."""
        def at(x: float, z: float) -> list[float]:
            return [300 + x * 600 / 1.4, 300 - (z - 0.5) * 600 / 1.4]

        _ = self.do({"do": "faces", "op": "COVER", "on": self.body.name, "area": [at(-0.075, 0.79), at(0.075, 0.79), at(0.075, 0.63), at(-0.075, 0.63)], "by": 3, "name": "Vest"})
        vest = bpy.data.objects["Vest"]
        rest, count = places(vest), len(vest.data.vertices)
        a, b = np.array([edge.vertices[:] for edge in vest.data.edges]).T
        once = np.bincount([loop.edge_index for loop in vest.data.loops], minlength=len(a)) < 2
        inner = np.abs(rest[:, 0]) < 0.055 * self.tall
        inner[np.concatenate([a[once], b[once]])] = False
        _ = self.do({"do": "pose", "turn": {"spine_02": [["flex", 14], ["twist", 12]], "spine_04": ["flex", -10], "upperarm_l": ["abduct", -50], "upperarm_r": ["abduct", -30]}, "on": self.figure.name})
        sight = vest.evaluated_get(bpy.context.evaluated_depsgraph_get())
        moved = np.array([(sight.matrix_world @ vertex.co)[:] for vertex in sight.data.vertices]) - rest
        self.assertGreater(float(np.linalg.norm(moved, axis=1).max()), 0.03 * self.tall)
        near = 1.0 / np.maximum(np.linalg.norm(rest[a] - rest[b], axis=1), 1e-4 * self.tall)
        whole = np.bincount(a, near, count) + np.bincount(b, near, count)
        around = np.column_stack([np.bincount(a, near * moved[b, k], count) + np.bincount(b, near * moved[a, k], count) for k in range(3)]) / whole[:, None]
        long = 2.0 * (np.bincount(a, minlength=count) + np.bincount(b, minlength=count)) / whole
        crease = np.linalg.norm(around - moved, axis=1) / long
        self.assertLess(float(np.quantile(crease[inner], 0.98)), 0.06)  # with the skin's own weights 0.29

    def test_a_hand_takes_hold_of_a_pole(self) -> None:
        name = self.figure.name
        joints = self.do({"do": "pose", "turn": {"head": ["twist", 0.01]}, "on": name})["steps"][0]["joints"]
        x, y = joints["hand_l"]
        goal = [x + 24, y - 60]
        _ = self.do({"do": "revolve", "profile": [[goal[0] + 3.5, 60], [goal[0] + 3.5, 560]], "axis": [[goal[0], 60], [goal[0], 560]], "nearer": 70, "sides": 24, "name": "Pole"})
        pole = bpy.data.objects["Pole"]
        before, middle = places(pole), places(pole).mean(axis=0)
        told = self.do({"do": "pose", "at": [x, y], "to": goal, "holds": "Pole", "toward": [x + 60, y + 80], "on": name})
        step = told["steps"][0]
        self.assertEqual(set(step["touching"]), {"thumb", "index", "middle", "ring", "pinky"}, told["notes"])
        self.assertIsNone(pole.find_armature())  # what is held is not worn
        np.testing.assert_allclose(places(pole), before, atol=1e-6)
        bones = self.figure.pose.bones
        spots = {part: np.array((self.figure.matrix_world @ bones[f"{part}_l"].tail)[:])[:2] - middle[:2] for part in ("index_03", "middle_03", "ring_03", "thumb_03")}
        palm = np.array((self.figure.matrix_world @ bones["middle_01_l"].head)[:])[:2] - middle[:2]
        for part, spot in spots.items():
            self.assertLess(float(np.linalg.norm(spot)), 0.024 * self.tall, part)
        for part in ("index_03", "middle_03", "ring_03"):  # round it, to the other side
            self.assertLess(float(spots[part] @ palm) / float(np.linalg.norm(spots[part]) * np.linalg.norm(palm)), 0.6, part)
        ends = {finger: np.array((self.figure.matrix_world @ bones[f"{finger}_02_l"].tail)[:]) for finger in ("index", "middle", "ring", "pinky")}
        roots = {finger: np.array((self.figure.matrix_world @ bones[f"{finger}_01_l"].head)[:]) for finger in ends}
        for one, other in (("index", "middle"), ("middle", "ring"), ("ring", "pinky")):  # side by side, as in a fist
            apart = np.linalg.norm(ends[one] - ends[other]) / np.linalg.norm(roots[one] - roots[other])
            self.assertLess(float(apart), 1.3, (one, other))
        _ = hand.undo()
        for wrong, why in (({"at": [x, y], "holds": "Pole", "fingers": [10, 10]}, "holds"), ({"holds": "Pole"}, "at"), ({"at": joints["knee_l"], "holds": "Pole"}, "hand")):
            with self.subTest(wrong=wrong), self.assertRaisesRegex(ValueError, why):
                _ = self.do({"do": "pose", **wrong, "on": name})

    def test_a_hand_closes_round_a_thin_staff(self) -> None:
        """Each joint of a finger bends as far as brings its own part against it: none stands off it, as when all bend alike."""
        name = self.figure.name
        joints = self.do({"do": "pose", "turn": {"head": ["twist", 0.01]}, "on": name})["steps"][0]["joints"]
        x, y = joints["hand_l"]
        goal = [x + 24, y - 60]
        _ = self.do({"do": "revolve", "profile": [[goal[0] + 2.2, 60], [goal[0] + 2.2, 560]], "axis": [[goal[0], 60], [goal[0], 560]], "nearer": 70, "sides": 24, "name": "Staff"})
        middle = places(bpy.data.objects["Staff"]).mean(axis=0)
        told = self.do({"do": "pose", "at": [x, y], "to": goal, "holds": "Staff", "toward": [x + 60, y + 80], "on": name})
        self.assertLessEqual({"index", "middle", "ring", "pinky"}, set(told["steps"][0]["touching"]))
        gaps = []
        for finger in ("index", "middle", "ring", "pinky"):
            for k in (2, 3):
                bone = self.figure.pose.bones[f"{finger}_0{k}_l"]
                spot = self.figure.matrix_world @ ((bone.head + bone.tail) / 2.0)
                gaps.append(float(np.linalg.norm(np.array(spot[:])[:2] - middle[:2])) / self.tall)
        self.assertLess(float(np.mean(gaps)), 0.0100)  # 0.0103 for fingers that bend alike in all their joints, 0.0096 so

    def test_what_is_stiff_keeps_its_shape_at_a_joint(self) -> None:
        """A cuff of metal or stiff leather does not bend with the elbow in it, whether it is made stiff as it is tied or later."""
        name = self.figure.name
        joints = self.do({"do": "pose", "rest": True, "on": name})["steps"][0]["joints"]
        _ = hand.undo()
        a, b = (np.array(joints[part], dtype=np.float64) for part in ("elbow_l", "hand_l"))
        along = (b - a) / np.linalg.norm(b - a)
        aside = np.array([-along[1], along[0]]) * 30.0
        bent = {"do": "pose", "turn": {"forearm_l": ["flex", 80]}, "on": name}

        def spans() -> Any:
            shown_ = bpy.data.objects["Cuff"].evaluated_get(bpy.context.evaluated_depsgraph_get())
            spots = np.array([(shown_.matrix_world @ vertex.co)[:] for vertex in shown_.data.vertices])[::7]
            return np.linalg.norm(spots[:, None] - spots[None], axis=2)

        for how in ("soft", "at once", "later"):
            with self.subTest(how=how):
                _ = self.do({"do": "band", "path": [(a - aside).tolist(), (a + aside).tolist()], "width": 60, "on": self.body.name, "lift": 4, "name": "Cuff"})
                before = spans()
                if how == "later":
                    _ = self.do({"do": "pose", "turn": {"head": ["twist", 0.01]}, "wear": "Cuff", "on": name})
                _ = self.do(bent if how == "soft" else {**bent, "stiff": "Cuff"})
                self.assertEqual(bpy.data.objects["Cuff"].find_armature(), self.figure)
                change = float(np.abs(spans() - before).max()) / self.tall
                (self.assertGreater if how == "soft" else self.assertLess)(change, 0.01 if how == "soft" else 1e-4)
                _ = hand.undo(3 if how == "later" else 2)

    def test_a_stiff_cuff_and_its_rim_are_one_piece(self) -> None:
        """Each for itself, the two would go with two bones and part; on the other arm the same things go with that one."""
        name = self.figure.name
        joints = self.do({"do": "pose", "rest": True, "on": name})["steps"][0]["joints"]
        _ = hand.undo()
        a, b = (np.array(joints[part], dtype=np.float64) for part in ("elbow_l", "hand_l"))
        along = (b - a) / np.linalg.norm(b - a)
        aside = np.array([-along[1], along[0]]) * 30.0

        def band(at: Any, what: str) -> dict[str, Any]:
            return {"do": "band", "path": [(at - aside).tolist(), (at + aside).tolist()], "width": 16, "on": self.body.name, "lift": 4, "name": what, "mirror": "X"}

        def spots(what: str) -> Any:
            shown_ = bpy.data.objects[what].evaluated_get(bpy.context.evaluated_depsgraph_get())
            return np.array([(shown_.matrix_world @ vertex.co)[:] for vertex in shown_.data.vertices])[::5]

        _ = self.do(band(a - 22.0 * along, "Upper"), band(a + 22.0 * along, "Lower"))
        left = [spots(what)[:, 0] > 0.0 for what in ("Upper", "Lower")]
        self.assertTrue(all(0 < side.sum() < len(side) for side in left))

        def apart(side: int) -> Any:
            here, there = (spots(what)[own if side else ~own] for what, own in zip(("Upper", "Lower"), left, strict=True))
            return np.linalg.norm(here[:, None] - there[None], axis=2)

        before = apart(0), apart(1)
        for stiff, parts in ((["Upper", "Lower"], True), ([["Upper", "Lower"]], False)):
            with self.subTest(stiff=stiff):
                _ = self.do({"do": "pose", "turn": {"forearm_l": ["flex", 80], "forearm_r": ["flex", 50]}, "stiff": stiff, "on": name})
                for side in (1, 0):
                    change = float(np.abs(apart(side) - before[side]).max()) / self.tall
                    (self.assertGreater if parts else self.assertLess)(change, 0.005 if parts else 1e-4)
                _ = hand.undo()

    def test_what_is_tied_forgets_the_bones_it_had(self) -> None:
        """A sheet laid over a tied glove comes with that one's weights: added to its own, it would follow both."""
        joints = self.do({"do": "pose", "turn": {"head": ["twist", 0.01]}, "on": self.figure.name})["steps"][0]["joints"]
        _ = self.do({"do": "add", "kind": "BOX", "at": joints["hand_l"], "size": 30, "nearer": 20, "name": "Cube"})
        cube = bpy.data.objects["Cube"]
        cube.vertex_groups.new(name="thigh_r").add(range(len(cube.data.vertices)), 0.75, 'REPLACE')

        def shares() -> Any:
            return [{cube.vertex_groups[entry.group].name: round(entry.weight, 3) for entry in vertex.groups if entry.weight > 0.0} for vertex in cube.data.vertices]

        before = shares()
        _ = self.do({"do": "pose", "turn": {"thigh_r": ["flex", 40]}, "wear": "Cube", "on": self.figure.name})
        for entry in shares():
            self.assertNotIn("thigh_r", entry)
            self.assertAlmostEqual(sum(entry.values()), 1.0, places=2)
        _ = hand.undo()
        self.assertEqual(shares(), before)

    def test_under_a_jaw_it_is_dark(self) -> None:
        """The map of a face's shadow is made for light from the side; with the light above, what lies under the jaw is in the shade."""
        from agent._eye import see
        _ = self.do({"do": "light", "side": 0, "height": 55})
        head = 0.9 * self.tall
        near: dict[str, Any] = {"stand": (0.0, -2.0, head - 1.3), "toward": (0.0, 0.0, head - 0.02), "lens": 160, "size": 600, "grid": False}
        lit, plain = (shown(hand.look(mode=mode, **near))[..., :3].mean(axis=-1) for mode in ("LIT", "FLAT"))
        sight = see(hand._eyes.held(str(hand.look(**near)["view"])).view)
        rows, columns = np.nonzero(sight.part >= 0)
        under = sight.at(rows, columns)[3][:, 2] < -0.68
        self.assertGreater(int(under.sum()), 500)
        shade = (lit / np.maximum(plain, 1e-3))[rows[under], columns[under]]
        self.assertLess(float((shade > 0.93).mean()), 0.02)

    def test_skin_under_clothes_is_left_out(self) -> None:
        """What a stocking covers cannot come through it; round its top, and under a skirt, the skin is there."""
        graph = bpy.context.evaluated_depsgraph_get()

        def skin(low: float, high: float) -> int:
            own = self.body.evaluated_get(graph)
            return sum(low < (own.matrix_world @ vertex.co).z < high for vertex in own.data.vertices)

        scale = 600 / (1.4 * self.tall)
        y = [300 - (z - 0.5) * self.tall * scale for z in (0.40, 0.10)]
        knee, thigh = (0.15 * self.tall, 0.35 * self.tall), (0.415 * self.tall, 0.455 * self.tall)
        before = skin(*knee), skin(*thigh)
        _ = self.do({"do": "faces", "op": "COVER", "on": self.body.name, "area": [[180, y[0]], [420, y[0]], [420, y[1]], [180, y[1]]], "through": True, "by": 1.5, "name": "Stockings"},
                    {"do": "revolve", "profile": [[300 + r * self.tall * scale, 300 - (z - 0.5) * self.tall * scale] for r, z in ((0.08, 0.6), (0.17, 0.38))],
                     "axis": [[300, 200], [300, 400]], "close": False, "name": "Skirt"})
        _ = self.do({"do": "pose", "stance": "STAND", "on": self.figure.name})
        self.assertEqual(self.body.modifiers["under clothes"].type, 'MASK')
        graph.update()
        self.assertLess(skin(*knee), 0.1 * before[0])
        self.assertGreater(skin(*thigh), 0.8 * before[1])
        _ = hand.undo()
        self.assertNotIn("under clothes", self.body.modifiers)
        self.assertNotIn("under clothes", self.body.vertex_groups)

    def test_a_short_step_does_not_lift_a_skirt(self) -> None:
        """Its hem hangs from the hips, with the trim on it, and a boot goes with its leg all the same."""
        scale = 600 / (1.4 * self.tall)

        def at(x: float, z: float) -> list[float]:
            return [300 + x * self.tall * scale, 300 - (z - 0.5) * self.tall * scale]

        def moved(name: str) -> Any:
            obj = bpy.data.objects[name]
            own = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
            now = np.array([(own.matrix_world @ vertex.co)[:] for vertex in own.data.vertices])[:len(obj.data.vertices)]
            return now, now - places(obj)

        _ = self.do({"do": "revolve", "profile": [at(0.08, 0.6), at(0.17, 0.42)], "axis": [at(0, 0.6), at(0, 0.4)], "close": False, "name": "Skirt"},
                    {"do": "trim", "path": [at(0.17, 0.42)], "on": "Skirt", "width": 4, "name": "Hem"},
                    {"do": "faces", "op": "COVER", "on": self.body.name, "area": [at(-0.2, 0.2), at(0.2, 0.2), at(0.2, 0.1), at(-0.2, 0.1)], "through": True, "by": 1.5, "name": "Boots"},
                    {"do": "pose", "turn": {"thigh_l": ["flex", 25]}, "on": self.figure.name})
        rest = places(bpy.data.objects["Hem"])
        _now, went = moved("Hem")
        front = rest[:, 1] < rest[:, 1].min() + 0.05 * self.tall
        self.assertLess(float(np.abs(went[front][:, 2]).max()), 0.035 * self.tall)  # with the leg it would go up more than twice as far
        skirt, _went = moved("Skirt")
        hem, _went = moved("Hem")
        tree = BVHTree.FromPolygons([tuple(spot) for spot in skirt], [face.vertices[:] for face in bpy.data.objects["Skirt"].data.polygons])
        self.assertLess(max(tree.find_nearest(tuple(spot))[3] for spot in hem), 0.012 * self.tall)
        _now, went = moved("Boots")
        self.assertGreater(float(np.linalg.norm(went, axis=1).max()), 0.1 * self.tall)

    def test_nothing_is_left_of_a_pose_that_fails(self) -> None:
        before = self.bases()
        with self.assertRaisesRegex(ValueError, "step 2 of 2"):
            _ = self.do({"do": "pose", "stance": "CAST", "on": self.figure.name}, {"do": "remove", "on": "Nobody"})
        np.testing.assert_allclose(self.bases(), before, atol=1e-6)

    def test_hands_and_turns(self) -> None:
        before = self.bases()
        _ = self.do({"do": "pose", "hands": {"L": "FIST"}, "on": self.figure.name})
        moved = np.abs(self.bases() - before).max(axis=(1, 2)) > 0.01
        names = [bone.name for bone, yes in zip(self.figure.pose.bones, moved, strict=True) if yes]
        self.assertGreaterEqual(len(names), 12)
        told = self.do({"do": "pose", "turn": {"forearm_l": ["flex", 60]}, "on": self.figure.name})["steps"][0]
        self.assertEqual(told["figure"], self.figure.name)
        for step, words in (({"turn": {"forearm_l": ["wave", 9]}}, "motion"), ({"turn": {"wing": ["flex", 9]}}, "wing"), ({"stance": "STANT"}, "STAND"),
                            ({"hands": "CLAW"}, "hands"), ({"to": [9, 9]}, "at"), ({}, "stance")):
            with self.subTest(step=step), self.assertRaisesRegex(ValueError, words):
                _ = self.do({"do": "pose", "on": self.figure.name, **step})


if __name__ == "__main__":
    import sys
    sys.argv = [__file__] + (sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    unittest.main()
