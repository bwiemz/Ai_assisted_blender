# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# pyright: reportPrivateUsage=false, reportAttributeAccessIssue=false, reportOptionalMemberAccess=false
# pyright: reportArgumentType=false

"""``agent.hand`` where it lights a picture as a game does: sun, shade, lines, air and sky."""

import math
import unittest
import unittest.mock
from typing import Any

import bpy
import numpy as np
from agent import _eye, hand, toon
from agent.hand import _eyes, _lit, _picture, _work
from agent.hand._sun import light_of
from hand_cases import SIZE, Case, ball, empty, plane, shown
from mathutils import Vector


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

    def test_what_shines_lights_what_is_beside_it(self) -> None:
        """With ``throws`` a lamp's colour lies on the wall round it, less the farther off, and none beyond its reach; without, nowhere."""
        bpy.ops.mesh.primitive_cube_add(size=1.0)
        wall = bpy.context.object
        wall.name, wall.scale = "Wall", (4.0, 0.2, 4.0)
        view = self.canvas()
        turns = np.linspace(0.0, 2.0 * math.pi, 24, endpoint=False)
        _ = self.do({"do": "form", "outline": [[200 + 25 * math.cos(t), 200 + 25 * math.sin(t)] for t in turns], "profile": "FLAT", "thick": 6, "nearer": 3, "name": "Lamp", "colour": "#40f0e0"},
                    {"do": "finish", "on": "Wall", "kind": "ROCK", "corners": 0, "edges": 0}, {"do": "finish", "on": "Lamp", "kind": "GLOW"}, {"do": "light", "side": 180, "height": 10}, view=view)
        dark = self.seen(view)
        _ = self.do({"do": "finish", "on": "Lamp", "kind": "GLOW", "throws": 1.0}, view=view)
        lit = self.seen(view)
        more = (lit - dark)[200, 240:, 2]  # the lamp has no red
        self.assertGreater(float(more[:5].min()), 0.1)
        self.assertTrue((np.diff(more[:80]) < 0.004).all())
        np.testing.assert_allclose(lit[200, 345:395], dark[200, 345:395], atol=0.004)
        self.assertGreater(float(lit[200, 235, 2] - lit[200, 235, 0]), float(dark[200, 235, 2] - dark[200, 235, 0]) + 0.05)  # in its own colour
        np.testing.assert_allclose(lit[195:205, 195:205], dark[195:205, 195:205], atol=0.004)  # and not on itself
        _ = self.do({"do": "finish", "on": "Lamp", "kind": "GLOW", "throws": 0}, view=view)
        np.testing.assert_allclose(self.seen(view), dark, atol=1e-6)
        _ = hand.undo()
        np.testing.assert_allclose(self.seen(view), lit, atol=1e-6)
        with self.assertRaisesRegex(ValueError, "throws: only GLOW"):
            _ = self.do({"do": "finish", "on": "Wall", "kind": "ROCK", "throws": 2}, view=view)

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

    def test_the_sun_skims_a_hewn_wall_without_tearing(self) -> None:
        """The sun grazes a wall with low ribs, whose shadows would be long enough to cover most of it. On a rock hewn with the step ``rock`` they
        do not; what stands well out of it throws a shadow all the same."""
        mesh: Any = plane("Wall", size=8.0, cuts=240).data
        corners = np.empty(3 * len(mesh.vertices), dtype=np.float32)
        mesh.vertices.foreach_get("co", corners)
        x, y, z = (corners[k::3] for k in range(3))
        z += 0.1 * np.exp(-(((x + 0.1 * np.sin(2.0 * y)) % 0.8 - 0.4) / 0.06) ** 2)
        mesh.vertices.foreach_set("co", corners)
        bpy.ops.object.shade_smooth()
        view = self.canvas(view="top", across=6.0)

        def torn() -> float:
            return float((self.seen(view)[100:300, 60:340].mean(axis=-1) < 0.65).mean())

        _ = self.do({"do": "light", "side": -90, "height": 9}, view=view)
        before = torn()
        mesh[_work.HEWN] = 1.0
        self.assertGreater(before, 0.5)
        self.assertLess(torn(), 0.4 * before)
        # And what stands well out of it still throws one.
        _ = ball(at=(0.0, 0.0, 1.5), radius=0.5)
        _ = self.do({"do": "light", "side": -90, "height": 45}, view=view)
        row = self.seen(view)[200].mean(axis=-1)
        self.assertLess(row[290], row[370] - 0.15)

    def test_a_shadow_is_softer_the_farther_it_falls(self) -> None:
        """It is crisp where a thing stands on the ground, and its border grows wide with the way from what casts it: the sun is no point."""
        _ = plane(size=14.0)
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(-4.0, 0.0, 2.0))
        post = bpy.context.object
        assert post is not None
        post.name, post.scale = "Post", (0.1, 1.2, 4.0)
        view = self.canvas(view="top", across=12.0)
        _ = self.do({"do": "light", "side": -90, "height": 30, "glow": 0}, view=view)  # its shadow runs to the right, seven metres long
        borders: dict[float, list[float]] = {}
        for soft in (0.0, 3.0):
            _ = self.do({"do": "light", "soft": soft}, view=view)
            seen = self.seen(view).mean(axis=-1)
            borders[soft] = []
            for column in (90, 280):  # half a metre and more than six from it
                line = seen[120:200, column - 2:column + 3].mean(axis=1)
                line = (line - line.min()) / float(np.ptp(line))
                borders[soft].append(float(((line > 0.1) & (line < 0.9)).sum()))
        self.assertLessEqual(max(borders[0.0]), 4.0, borders)
        self.assertLessEqual(borders[3.0][0], 5.0, borders)
        self.assertGreater(borders[3.0][1], 2.0 * borders[3.0][0], borders)
        with self.assertRaisesRegex(ValueError, "soft"):
            _ = self.do({"do": "light", "soft": -1}, view=view)

    def test_what_is_far_keeps_its_shadow_behind_what_is_near(self) -> None:
        """A tower far off on a wide land has the same shadow whether something stands right before one's eyes or not, in a film, too."""
        _ = plane("Land", size=20000.0)
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 200.0, 6.0))
        bpy.context.object.scale = (4.0, 4.0, 12.0)
        _ = self.do({"do": "light", "side": -90, "height": 40}, view=self.canvas())
        view = _eyes.free(np.array((0.0, 0.0, 60.0)), np.array((0.0, 400.0, 0.0)), 60.0, 320, 180)
        x, y = view.project(np.array([(8.0, 200.0, 0.0), (-20.0, 200.0, 0.0)]))[0].T.round().astype(int)

        def parted() -> float:
            """How much lighter the land in the sun is than in the shadow."""
            picture = _lit.lit(_eye.see(view, extra=_picture.whole_skin), None)[..., :3].mean(axis=2)
            return float(picture[y[1], x[1]] - picture[y[0], x[0]])

        alone = parted()
        self.assertGreater(alone, 0.1)
        for near in (0.7, 1.9, 2.1, 3.9, 4.1):
            self.addCleanup(bpy.data.objects.remove, close := ball(at=(-0.2 * near, near, 60.0 - 0.15 * near), radius=0.05 * near))
            with self.subTest(near=near):
                self.assertAlmostEqual(parted(), alone, delta=0.1 * alone)
                with _eye.keeping(lambda _part: None):
                    self.assertAlmostEqual(parted(), alone, delta=0.1 * alone)
            close.hide_viewport = True

    def test_a_staff_has_a_shadow_on_grass(self) -> None:
        """What is thinner than the brush that shadows are drawn with has one all the same, all along."""
        ground = plane(size=6.0, cuts=20)
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.8, 0.7))
        staff = bpy.context.object
        assert staff is not None
        staff.name, staff.scale = "Staff", (0.03, 0.03, 1.4)
        view = str(hand.look(stand=(0, -5, 4.0), toward=(0, 0, 0.0), lens=35, size=(800, 800))["view"])
        _ = self.do({"do": "paint", "on": "Ground", "all": True, "colour": "#4f8a3c"}, {"do": "light", "side": 180, "height": 35, "glow": 0, "haze": 0}, view=view)
        sheer = ground.data.attributes.new(_work.SHEER, 'FLOAT', 'POINT')
        sheer.data.foreach_set("value", np.full(len(ground.data.vertices), 0.05, dtype=np.float32))
        eye = _eyes.held(view).view
        picture = self.seen(view)[..., 1]
        for y in (0.6, 0.2, -0.2, -0.6):
            across, down = (int(v) for v in eye.project(np.array([[0.0, y, 0.0]]))[0][0])
            self.assertLess(float(picture[down, across - 4:across + 5].min()), 0.85 * float(picture[down, across + 60:across + 80].mean()), y)

    def test_the_shade_of_one_cloud_has_a_soft_border(self) -> None:
        """A patch of shade that nothing casts and that has the border of one that something does is a stain on the ground."""
        _ = plane(size=10.0)
        view = self.canvas(view="top", across=8.0)
        _ = self.do({"do": "light", "side": -40, "height": 45, "glow": 0}, view=view)
        clear = self.seen(view).mean(axis=-1)
        _ = self.do({"do": "light", "shaded": [[200, 200, 160]], "cloud_dark": 1}, view=view)
        dark = clear - self.seen(view).mean(axis=-1)
        dark /= float(dark.max())
        between = float(((dark > 0.15) & (dark < 0.85)).sum())
        self.assertGreater(between, 0.3 * float((dark >= 0.85).sum()))

    def test_the_light_can_come_from_elsewhere_than_the_sun_one_sees(self) -> None:
        """Before a sun that stands low in the picture a figure's shadow is all legs: games let its light come from higher up."""
        _ = plane(size=60.0)
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 6.0, 0.9))
        post = bpy.context.object
        assert post is not None
        post.name, post.scale = "Post", (0.5, 0.2, 1.8)
        view = str(hand.look(stand=(0, 0, 4.0), toward=(0, 6, 1.0), lens=24, size=(SIZE, SIZE))["view"])
        _ = self.do({"do": "light", "side": 180, "height": 12, "glow": 0, "beams": 0.6}, view=view)
        eye = _eyes.held(view).view
        across, down = (int(v) for v in eye.project(np.array([[0.0, 3.0, 0.0]]))[0][0])  # three metres before it
        low = self.seen(view)
        _ = self.do({"do": "light", "cast_side": 180, "cast_height": 45}, view=view)
        kept = light_of(bpy.context.scene)
        high = self.seen(view)
        self.assertGreater(float(high[down, across].mean()), 1.15 * float(low[down, across].mean()))
        self.assertAlmostEqual(math.degrees(math.asin(kept.toward[2])), 12.0, delta=0.1)
        self.assertAlmostEqual(math.degrees(math.asin(kept.comes[2])), 45.0, delta=0.1)
        sun = next(obj for obj in bpy.data.objects if obj.type == 'LIGHT')
        self.assertAlmostEqual(float((sun.matrix_world.to_3x3() @ Vector((0, 0, 1))).z), math.sin(math.radians(45)), delta=0.01)
        _ = self.do({"do": "light", "cast_height": False}, view=view)
        np.testing.assert_allclose(self.seen(view), low, atol=1e-3)
        for wrong in ({"cast_height": 30}, {"cast_side": 20}, {"cast_side": 20, "cast_height": False}):
            with self.assertRaisesRegex(ValueError, "cast_side"):
                _ = self.do({"do": "light", **wrong}, view=view)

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

    def test_mist_does_not_end_in_a_line(self) -> None:
        """An eye close under or over its highest air looks along it for hundreds of metres: what is left there is seen as a straight edge."""
        from agent.hand._mist import Layer, misty

        layer = Layer("Mist", 3.0, 8.0, 150.0, 0.7, 150.0, 3)
        heights = np.arange(10.0, 80.0, 0.01)
        for eye in (24.0, 25.0, 26.0, 28.0, 33.0):
            for across in (-200.0, 0.0, 200.0):
                places = np.column_stack([np.full(len(heights), across), np.full(len(heights), 900.0), heights])
                hidden = misty(np.array([0.0, 0.0, eye]), places, layer)
                with self.subTest(eye=eye, across=across):
                    self.assertLess(float(np.abs(np.diff(hidden)).max()), 0.005)
                    self.assertLess(float(hidden[-1]), 0.04)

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
        """As wide as told on what is worn; on what is far off no wider than suits its size, or it is an outline."""
        wide = {}
        for made, far in (("CLOTH", 8.0), ("CLOTH", 80.0), ("ROCK", 8.0), ("ROCK", 80.0)):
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
        for made in ("ROCK", "CLOTH"):
            self.assertLessEqual(wide[made, 80.0, 6], wide[made, 80.0, 1] + 1, wide)
        with self.assertRaisesRegex(ValueError, "rim_width"):
            _ = self.do({"do": "light", "rim_width": 9})

    def test_a_figures_small_things_have_the_band_of_the_whole_figure(self) -> None:
        """A glove has the same line of light as the coat it touches; the same glove on its own has one of its own size."""
        wide = {}
        for coat in (True, False):
            empty()
            for name, size, height in (("Coat", 3.0, 0.0), ("Glove", 0.5, 1.75))[0 if coat else 1:]:
                bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.0, height))
                bpy.context.object.name, bpy.context.object.scale = name, (size, 0.3, size)
            bpy.context.view_layer.update()
            view = hand.look(stand=(0, -8, 1.75), toward=(0, 0, 1.75), lens=70, size=(SIZE, SIZE), grid=False)["view"]
            given = [{"do": "finish", "on": name, "kind": "CLOTH"} for name in (("Coat", "Glove") if coat else ("Glove",))]
            _ = self.do(*given, {"do": "light", "side": 180, "height": 25, "rim": 0}, view=view)
            dull = self.seen(view)
            _ = self.do({"do": "light", "rim": 1, "rim_width": 6}, view=view)
            wide[coat] = int(((self.seen(view) - dull)[SIZE // 2 - 60:SIZE // 2 + 20, SIZE // 2 - 4:SIZE // 2 + 4].mean(axis=(1, 2)) > 0.02).sum())
        self.assertGreater(wide[True], 1.5 * wide[False], wide)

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

    def test_skin_in_the_shade_stays_warm(self) -> None:
        """Bound into a dark scene like its clothes, a cheek under the hair is nearly black, and a dirty grey."""
        obj = ball()
        obj.vertex_groups.new(name="Face").add(range(8), 1.0, "REPLACE")
        view = self.canvas()
        left: dict[str | None, Any] = {}
        for face in (None, "Face"):
            _ = toon.setup(obj, base_color=(0.95, 0.75, 0.6, 1.0), shadow_tint=(0.86, 0.6, 0.57, 1.0), face_group=face)
            _ = self.do({"do": "finish", "on": obj.name, "kind": "CLOTH"}, {"do": "light", "side": 180, "height": 10, "glow": 0, "shade": "#40528c", "bind": 0}, view=view)
            before = self.seen(view)[190:211, 190:211].reshape(-1, 3).mean(axis=0)
            _ = self.do({"do": "light", "bind": 1}, view=view)
            left[face] = self.seen(view)[190:211, 190:211].reshape(-1, 3).mean(axis=0) / before
        self.assertGreater(float(left["Face"].min()), 0.75, left)
        self.assertLess(float(left["Face"].max()), 0.97, left)  # it stands in the scene's shade all the same
        self.assertGreater(float(left["Face"].min()), 1.2 * float(left[None].max()), left)
        self.assertGreater(float(left["Face"][0] / left["Face"][2]), float(left[None][0] / left[None][2]), left)

    def test_the_shade_of_what_a_figure_wears_has_two_tones(self) -> None:
        """What faces the sky and what faces the ground, with a border between them, as it is drawn: one soft run from light to dark is a balloon."""
        obj = ball()
        _ = toon.setup(obj, base_color=(0.5, 0.5, 0.5, 1.0))
        view = self.canvas()
        step = {}
        with unittest.mock.patch.object(_lit, "_THROWN_UP", 0.0):
            for kind in ("CLOTH", "ROCK"):
                _ = self.do({"do": "finish", "on": obj.name, "kind": kind}, {"do": "light", "side": 180, "height": 10, "glow": 0, "rim": 0, "bind": 1}, view=view)
                down = self.seen(view)[150:281, 195:206].mean(axis=(1, 2))
                step[kind] = float((down[25] - down[70]) / (down[0] - down[130]))
        self.assertGreater(step["CLOTH"], 0.5, step)
        self.assertLess(step["ROCK"], 0.9 * step["CLOTH"], step)

    def test_sunlit_ground_throws_light_up_at_a_figure(self) -> None:
        """Warm, and on what faces down: without it the folds under an arm and a skirt are dead."""
        obj = ball()
        _ = toon.setup(obj, base_color=(0.5, 0.5, 0.5, 1.0))
        view = self.canvas()
        warm = {}
        for bind in (0, 1):
            _ = self.do({"do": "finish", "on": obj.name, "kind": "CLOTH"},
                        {"do": "light", "side": 180, "height": 10, "colour": "#ffc080", "shade": "#7080a0", "glow": 0, "rim": 0, "bind": bind}, view=view)
            down = self.seen(view)[:, 195:206].mean(axis=1)
            warm[bind] = [float(down[row, 0] / down[row, 2]) for row in (180, 270)]
        self.assertAlmostEqual(warm[0][1], warm[0][0], delta=0.05)
        self.assertGreater(warm[1][1], 1.2 * warm[1][0], warm)

    def test_a_sun_behind_a_figure_creeps_round_it(self) -> None:
        """Dark up to its edge, a figure before a low sun is a cut-out: what faces sideways there gets some of it, and a rock does not."""
        obj = ball()
        _ = toon.setup(obj, base_color=(0.5, 0.5, 0.5, 1.0))
        view = self.canvas()
        warmer = {}
        for kind in ("CLOTH", "ROCK"):
            _ = self.do({"do": "finish", "on": obj.name, "kind": kind},
                        {"do": "light", "side": 150, "height": 10, "colour": "#ffc080", "shade": "#7080a0", "glow": 0, "rim": 0, "bind": 1}, view=view)
            row = self.seen(view)[195:206].mean(axis=0)
            sides = [row[near].mean(axis=0) for near in (slice(262, 275), slice(126, 139))]  # towards the sun and away from it, both in the shade
            warmer[kind] = float(sides[0][0] / sides[0][2]) / float(sides[1][0] / sides[1][2])
        self.assertGreater(warmer["CLOTH"], 1.1, warmer)
        self.assertLess(warmer["ROCK"], 1.05, warmer)

    def test_pale_cloth_takes_on_the_colour_of_the_sun(self) -> None:
        """Silver hair keeps its blue in an evening's gold, and the two of them make grey: it has to give up some. A blue coat stays blue."""
        obj = ball()
        view = self.canvas()
        kept = {}
        for name, colour in (("pale", (0.72, 0.76, 0.95, 1.0)), ("blue", (0.08, 0.14, 0.6, 1.0))):
            _ = toon.setup(obj, base_color=colour)
            seen = []
            for bind in (0, 1):
                _ = self.do({"do": "finish", "on": obj.name, "kind": "CLOTH"}, {"do": "light", "side": 0, "height": 30, "colour": "#ffd9a0", "glow": 0, "bind": bind}, view=view)
                seen.append(self.seen(view)[180:201, 190:211].reshape(-1, 3).mean(axis=0))
            kept[name] = float(seen[1][2] / seen[1][0]) / float(seen[0][2] / seen[0][0])
        self.assertLess(kept["pale"], 0.97, kept)
        self.assertAlmostEqual(kept["blue"], 1.0, delta=0.02)

    def test_what_has_no_line_leaves_none_beside_it(self) -> None:
        """A line is widened over what is next to it. What is drawn without one, as a lash is, left its own dark colour there: specks on the hair behind."""
        face, lash = ball(), ball("Lash", at=(0.0, -2.0, 0.0), radius=0.2)
        _ = toon.setup(face, base_color=(0.8, 0.8, 0.8, 1.0), outline_width=0.07)
        _ = toon.setup(lash, base_color=(0.01, 0.01, 0.01, 1.0), outline_width=0.0)
        view = self.canvas()
        _ = self.do({"do": "light", "side": 0, "height": 20, "glow": 0, "rim": 0}, view=view)
        picture = self.seen(view).mean(axis=2)
        self.assertGreater(int((picture[195:205, 90:120].mean(axis=0) < 0.3).sum()), 4)  # the line of the thing behind is a wide one
        dark = (picture < 0.2) & (np.hypot(*(np.indices(picture.shape) - 199.5)) < 80)
        self.assertAlmostEqual(float(np.ptp(np.nonzero(dark)[1])) + 1.0, 40.0, delta=2.0)  # as wide as it is, and no wider
        self.assertAlmostEqual(float(dark.sum()), math.pi * 20.0**2, delta=0.08 * math.pi * 20.0**2)

    def test_a_line_is_as_wide_as_it_is_told(self) -> None:
        """Whatever land lies behind, and by parts of a pixel: in a film all the lines of a face once went from four pixels to two within a second."""
        wide = {}
        for land, widths in ((4.0, [1.75, 2.5]), (300.0, [1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5])):
            empty()
            obj = ball()
            bpy.ops.mesh.primitive_plane_add(size=3.0 * (12.0 + land), location=(0.0, land, 0.0), rotation=(0.5 * math.pi, 0.0, 0.0))
            bpy.context.view_layer.update()
            view = hand.look(stand=(0, -12, 0), toward=(0, 0, 0), lens=50, size=(SIZE, SIZE), grid=False)["view"]
            _ = self.do({"do": "light", "side": 0, "height": 20, "glow": 0, "rim": 0}, view=view)
            pixel = _eyes.held(view).view.pixel_size(11.96)  # as far off as its outline is
            rows = []
            for width in (0.0, *widths):
                _ = toon.setup(obj, base_color=(0.8, 0.8, 0.8, 1.0), outline_width=width * pixel, outline_color=(0.0, 0.0, 0.0, 1.0))
                rows.append(self.seen(view)[198:202, :SIZE // 2].mean(axis=(0, 2)))
            wide[land] = [float((rows[0] - row).clip(0.0).sum()) / float((rows[0] - rows[-1]).max()) for row in rows[1:]]
        np.testing.assert_allclose([wide[300.0][3], wide[300.0][6]], wide[4.0], atol=0.2)
        grows = np.diff(wide[300.0])
        self.assertGreater(float(grows.min()), 0.0, wide)
        self.assertLess(float(grows.max()), 0.6, wide)
        self.assertGreater(float(grows.sum()), 1.0, wide)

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

    def test_the_sun_shines_through_hair(self) -> None:
        """With the sun behind it what is thin glows in its own colour and what is thick does not, nor anything in the shade of a cloud."""
        seen = {}
        for name, sheer in (("dull", None), ("shone", 0.5), ("deeper", 1.0)):
            empty()
            obj = ball()
            view = self.canvas()
            _ = self.do({"do": "paint", "on": "Ball", "all": True, "colour": "#b98ad0"}, {"do": "finish", "on": "Ball", "kind": "HAIR", "corners": 0, "edges": 0, "shine": 0, "width": 0},
                        {"do": "light", "side": 180, "height": 4, "rim": 0, "glow": 0, "bind": 0.8}, view=view)
            self.assertNotIn(_work.THROUGH, obj)
            if sheer is not None:
                _ = self.do({"do": "finish", "on": "Ball", "kind": "HAIR", "sheer": sheer}, view=view)
                self.assertAlmostEqual(obj[_work.THROUGH], sheer)
            seen[name] = self.seen(view)
        rim, middle = np.s_[195:205, 103:109], np.s_[195:205, 190:210]
        self.assertGreater(float(seen["shone"][rim].mean()), 1.15 * float(seen["dull"][rim].mean()))
        np.testing.assert_allclose(seen["shone"][middle], seen["dull"][middle], atol=0.01)
        wide = {name: int((picture[200, 100:200].mean(axis=1) > seen["dull"][200, 100:200].mean(axis=1) + 0.03).sum()) for name, picture in seen.items()}
        self.assertGreater(wide["deeper"], 1.5 * wide["shone"], wide)
        first = seen["shone"][rim].mean(axis=(0, 1)) - seen["dull"][rim].mean(axis=(0, 1))
        self.assertGreater(float(first[0]), float(first[1]), first)  # what comes through is of its own colour, and warm as the sun
        _ = self.do({"do": "light", "shaded": [[200, 296, 300]], "cloud_dark": 1}, view=view)
        clouded = self.seen(view)[rim]
        self.assertLess(float(clouded.mean()), 1.05 * float(seen["dull"][rim].mean()))
        _ = self.do({"do": "light", "sunlit": [[200, 296, 60]]}, view=view)  # its foot is in the sun: so is all of it
        np.testing.assert_allclose(self.seen(view)[rim].mean(axis=(0, 1)), seen["deeper"][rim].mean(axis=(0, 1)), atol=0.03)
        _ = hand.undo(3)
        self.assertNotIn(_work.THROUGH, bpy.data.objects["Ball"])
        with self.assertRaisesRegex(ValueError, "sheer"):
            _ = self.do({"do": "finish", "on": "Ball", "kind": "HAIR", "sheer": -1}, view=view)

    def test_a_petal_that_blows_past_is_no_part_of_a_figure(self) -> None:
        """What a figure is lit with is told at its feet. A petal below them, in the shade of a cloud, once put out the light in all its hair."""
        light = {}

        def low_in_shade(places: Any, *_: Any) -> Any:
            return (places[:, 2] > -1.1).astype(np.float32)

        for petal in ("none", "blown", "worn"):
            empty()
            _ = ball()
            if petal != "none":
                bpy.ops.mesh.primitive_cube_add(size=0.06, location=(0.0, 0.0, -1.2))
                bpy.context.object.name = "Petal"
            view = self.canvas()
            _ = self.do({"do": "paint", "on": "Ball", "all": True, "colour": "#b98ad0"}, {"do": "finish", "on": "Ball", "kind": "HAIR", "sheer": 1, "corners": 0, "edges": 0, "shine": 0, "width": 0},
                        {"do": "light", "side": 180, "height": 4, "rim": 0, "glow": 0, "bind": 0.8, "clouds": 0.5}, view=view)
            if petal != "none":
                _ = self.do({"do": "finish", "on": "Petal", "kind": "CLOTH"}, view=view)
            if petal == "blown":
                _ = self.do({"do": "sway", "on": "Petal", "kind": "BLOWN"}, view=view)
            with unittest.mock.patch.object(_lit, "_clouded", low_in_shade):
                light[petal] = float(self.seen(view)[195:205, 103:109].mean())
        self.assertAlmostEqual(light["blown"], light["none"], delta=0.005, msg=light)
        self.assertLess(light["worn"], 0.9 * light["none"], light)

    def test_a_figure_has_the_light_of_its_feet_in_the_picture_or_not(self) -> None:
        """A cloud shades the whole figure or none of it. By the lowest of it that the picture shows, her hair went dark and light again in a film
        as the camera drew back from her face."""
        light = {}

        def dark_below(places: Any, *_: Any) -> Any:
            return (places[:, 2] > -2.6).astype(np.float32)

        for legs in (0.0, 1.2, 2.4):
            empty()
            _ = ball()
            if legs:
                bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.0, -0.9 - 0.5 * legs))
                bpy.context.object.name, bpy.context.object.scale = "Legs", (0.3, 0.3, legs)
            view = self.canvas()
            _ = self.do({"do": "paint", "on": "Ball", "all": True, "colour": "#b98ad0"}, {"do": "finish", "on": "Ball", "kind": "HAIR", "sheer": 1, "corners": 0, "edges": 0, "shine": 0, "width": 0},
                        {"do": "light", "side": 180, "height": 4, "rim": 0, "glow": 0, "bind": 0.8, "clouds": 0.5}, view=view)
            if legs:
                _ = self.do({"do": "finish", "on": "Legs", "kind": "CLOTH"}, view=view)
            with unittest.mock.patch.object(_lit, "_clouded", dark_below):
                light[legs] = float(self.seen(view)[195:205, 103:109].mean())
        self.assertAlmostEqual(light[1.2], light[0.0], delta=0.005, msg=light)
        self.assertLess(light[2.4], 0.9 * light[0.0], light)  # no picture shows that far down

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


if __name__ == "__main__":
    import sys
    sys.argv = [__file__] + (sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    unittest.main()
