# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# pyright: reportPrivateUsage=false, reportAttributeAccessIssue=false, reportOptionalMemberAccess=false
# pyright: reportArgumentType=false

"""``agent.hand``: rivers, meadows and broad trees in one step each, and the whole valley that the guide gives as a recipe."""

import json
import re
import unittest
from typing import Any
from unittest import mock

import bpy
import numpy as np
from agent import hand, image
from agent._memory_left import memory_left
from agent.hand import _eyes
from agent.hand._ground import in_shade
from agent.hand._water import in_world
from agent.hand._work import GROWN, SHEER
from hand_cases import Case, empty, places, plane

SIZE = (480, 320)
#: A river's way in a picture of that size, from afar to near.
WAY = [[330, 112], [380, 124], [300, 150], [250, 196], [120, 280], [-30, 330]]


def heights(name: str, spots: Any) -> Any:
    """How high a thing is over places on the map, from above."""
    spots = np.asarray(spots, dtype=np.float64)
    top = np.column_stack([spots[:, :2], np.full(len(spots), 500.0)])
    _hit, away = in_world(bpy.data.objects[name]).cast(top, np.broadcast_to((0.0, 0.0, -1.0), top.shape))
    return 500.0 - away


class Valley(Case):
    """What makes a landscape in few steps."""

    def outside(self, cuts: int = 90) -> str:
        _ = plane(size=300.0, cuts=cuts)
        return str(hand.look(stand=(0, -40, 7), toward=(0, 40, 0), lens=30, size=SIZE)["view"])

    def refuses(self, step: dict[str, Any], why: str, view: str) -> None:
        kept = len(bpy.data.objects)
        with self.assertRaisesRegex((ValueError, TypeError), why):
            _ = self.do(step, view=view)
        self.assertEqual(len(bpy.data.objects), kept)

    def test_a_ground_on_nothing_lies_at_height_0(self) -> None:
        view = str(hand.look(stand=(0, -40, 7), toward=(0, 40, 0), lens=30, size=SIZE)["view"])
        told = self.do({"do": "add", "kind": "PLANE", "at": [240, 250], "metres": [100, 100]}, {"do": "add", "kind": "BOX", "at": [240, 250], "metres": 1, "rest": True}, view=view)
        ground, box = (bpy.data.objects[step["made"]] for step in told["steps"])
        self.assertAlmostEqual(float(ground.location.z), 0.0, places=5)
        self.assertAlmostEqual(float(box.location.z), 0.5, places=3)  # and what stands on it, on it
        _eyes.held(view)
        np.testing.assert_allclose(_eyes.held(view).view.project(np.array([ground.location[:]]))[0][0], (240, 250), atol=0.1)

    def test_a_river_runs_downwards_nowhere_and_lies_in_its_bed(self) -> None:
        view = self.outside()
        before = len(bpy.data.objects["Ground"].data.polygons)
        told = self.do({"do": "river", "path": WAY, "width": [7, 6, 5], "on": "Ground", "grass": 0}, view=view)["steps"][0]
        self.assertGreater(len(bpy.data.objects["Ground"].data.polygons), before)  # as fine as it needs
        way = _eyes.held(view).view
        middle = np.array(told["middle"], dtype=np.float64)
        near, far = (_eyes.place_at(way, middle, depth) for depth in (1.0, 2.0))
        on = near + (far - near) * ((told["level"] - near[:, 2]) / (far[:, 2] - near[:, 2]))[:, None]
        bed, water = heights("Ground", on), heights(told["made"], on)
        np.testing.assert_allclose(water, told["level"], atol=0.02)  # one level
        self.assertTrue((bed < told["level"] - 0.5).all(), bed)
        self.assertLess(told["level"], -0.3)
        # Nothing of the land beside it is lower than the water, and far from it all is as it was.
        ground = places(bpy.data.objects["Ground"])
        self.assertLess(float(np.abs(ground[np.abs(ground[:, 0]) > 120.0, 2]).max()), 1e-4)
        self.assertIn(told["bank"], bpy.data.objects)
        self.assertNotIn("grass", told)
        self.assertGreater((np.abs(self.seen(view, mode="FLAT") - self.seen(view, mode="FLAT", without=[told["made"], told["bank"]])).max(axis=2) > 0.03).mean(), 0.04)
        _ = hand.undo()
        self.assertEqual(len(bpy.data.objects["Ground"].data.polygons), before)
        self.assertNotIn("River", bpy.data.objects)

    def test_a_river_levels_a_rise_in_its_way(self) -> None:
        view = self.outside()
        told = self.do({"do": "land", "path": [[180, 170], [380, 160]], "width": 40, "by": 3, "on": "Ground"}, {"do": "river", "path": WAY, "width": 6, "on": "Ground", "bank": False}, view=view)["steps"][1]
        self.assertLess(told["level"], 0.0)
        self.assertGreater(told["metres"], 45.0)
        water = np.ptp(places(bpy.data.objects[told["made"]])[:, :2], axis=0)
        self.assertGreater(float(water.max()), 40.0)  # all of its way is wet, not a pool before the rise

    def test_what_a_river_cannot_be(self) -> None:
        view = self.outside()
        self.refuses({"do": "river", "path": [[100, 20], [300, 20]], "on": "Ground"}, "path", view=view)
        self.refuses({"do": "river", "path": WAY, "width": 0, "on": "Ground"}, "width", view=view)

    def test_grass_grows_where_it_is_level_and_shows_in_its_grounds_colours(self) -> None:
        view = self.outside()
        told = self.do({"do": "paint", "on": "Ground", "all": True, "colour": "#406020"},
                       {"do": "land", "path": [[60, 150], [130, 150]], "width": 50, "by": 12, "soft": 6, "on": "Ground"},
                       {"do": "meadow", "tall": 0.4, "on": "Ground", "seed": 3}, view=view)["steps"][2]
        obj = bpy.data.objects[told["made"]]
        self.assertGreater(told["tufts"], 1500)
        self.assertIn(GROWN, obj.data)
        self.assertIn(SHEER, obj.data.attributes)
        there = places(obj)
        over = there[:, 2] - heights("Ground", there)
        self.assertLess(float(np.nanquantile(over, 0.999)), 1.3)
        self.assertGreater(float(np.nanquantile(over, 0.9)), 0.2)
        rock = in_world(bpy.data.objects["Ground"])
        hit, _away = rock.cast(np.column_stack([there[:, :2], np.full(len(there), 500.0)]), np.broadcast_to((0.0, 0.0, -1.0), there.shape))
        self.assertGreater(float(np.quantile(np.abs(rock.normals(np.maximum(hit, 0))[:, 2]), 0.02)), 0.55)  # none on the steep sides
        shades = np.empty(4 * len(there), dtype=np.float32)
        obj.data.color_attributes[0].data.foreach_get("color_srgb", shades)
        shades = shades.reshape(-1, 4)[:, :3]
        low, high = shades[over < 0.03].mean(axis=0), shades[over > 0.45].mean(axis=0)
        np.testing.assert_allclose(low, np.array((0x40, 0x60, 0x20)) / 255.0, atol=0.09)
        self.assertGreater(float(high.mean()), float(low.mean()) + 0.08)

    def test_grass_is_the_same_again_and_flowers_are_asked_for(self) -> None:
        view = self.outside()
        made = []
        for options in ({}, {}, {"flowers": "#ff00ff", "blooms": 1}):
            told = self.do({"do": "meadow", "on": "Ground", "area": [[150, 200], [330, 200], [330, 310], [150, 310]], **options}, view=view)["steps"][0]
            obj = bpy.data.objects[told["made"]]
            shades = np.empty(4 * len(obj.data.vertices), dtype=np.float32)
            obj.data.color_attributes[0].data.foreach_get("color_srgb", shades)
            made.append((places(obj), shades.reshape(-1, 4)[:, :3]))
            _ = hand.undo()
        np.testing.assert_array_equal(made[0][0], made[1][0])
        pink = [int(((shades[:, 0] > 0.7) & (shades[:, 1] < 0.1)).sum()) for _there, shades in made]
        self.assertEqual(pink[0], 0)
        self.assertGreater(pink[2], 100)
        spots = _eyes.held(view).view.project(made[0][0])[0]
        self.assertTrue(((spots[:, 0] > 130) & (spots[:, 0] < 350)).mean() > 0.99)

    def test_nothing_grows_on_a_path_that_is_to_stay_bare(self) -> None:
        view = self.outside()
        road, wide = [[240, 315], [220, 240], [250, 170]], [70, 40, 16]
        told = self.do({"do": "meadow", "on": "Ground", "bare": road, "bare_width": wide}, {"do": "meadow", "on": "Ground"}, view=view)["steps"]
        look = _eyes.held(view).view
        many = []
        for step in told:
            there = places(bpy.data.objects[step["made"]])
            roots = look.project(there[there[:, 2] < 0.0])[0]  # a blade begins a little under the ground
            many.append(int(((np.abs(roots[:, 0] - 221) < 14) & (np.abs(roots[:, 1] - 240) < 8)).sum()))
        self.assertGreater(many[1], 100)
        self.assertLess(many[0], 0.02 * many[1])
        self.assertGreater(told[0]["tufts"], 0.6 * told[1]["tufts"])
        self.refuses({"do": "meadow", "on": "Ground", "bare": "Road"}, "bare", view=view)

    def test_gravel_closes_no_narrow_river(self) -> None:
        view = self.outside(cuts=150)
        told = self.do({"do": "river", "path": WAY, "width": [9, 8, 7, 6], "on": "Ground", "seed": 1, "bank": False}, {"do": "bank", "on": "Ground", "width": 3, "bars": 1, "grass": 0}, view=view)["steps"]
        look = _eyes.held(view).view
        middle = np.array(told[0]["middle"], dtype=np.float64)
        on = np.array(hand.places_at(middle.tolist(), view, level=told[0]["level"]), dtype=np.float64)
        np.testing.assert_allclose(look.project(on)[0], middle, atol=0.01)
        gravel = places(bpy.data.objects[told[1]["made"]])
        self.assertGreater(float((gravel[:, 2] > told[0]["level"]).mean()), 0.2)
        for place in on:
            near = np.hypot(*(gravel[:, :2] - place[:2]).T) < 0.9
            self.assertLess(float(gravel[near, 2].max(initial=-9.0)), told[0]["level"], place)

    def test_places_and_pixels_go_both_ways(self) -> None:
        view = self.outside()
        bpy.ops.mesh.primitive_cube_add(size=8, location=(0, 0, 4))
        bpy.context.object.name = "Block"
        bpy.context.view_layer.update()
        spots = [[240, 200], [60, 250], [240, 2]]
        front, side, sky = hand.places_at(spots, view)
        assert front is not None and side is not None
        self.assertAlmostEqual(front[1], -4.0, places=2)  # the block's near side
        self.assertAlmostEqual(side[2], 0.0, places=2)
        self.assertIsNone(sky)
        behind = hand.places_at(spots, view, on="Ground")[0]
        assert behind is not None
        self.assertAlmostEqual(behind[2], 0.0, places=2)
        self.assertGreater(behind[1], -4.0)
        for spot, place in zip(spots, (front, side), strict=False):
            at = hand.pixels_at([place], view)[0]
            assert at is not None
            np.testing.assert_allclose(at, spot, atol=0.2)
        self.assertEqual(hand.pixels_at([[0, -80, 0]], view), [None])
        with self.assertRaisesRegex(TypeError, "pixels"):
            _ = hand.places_at([], view)

    def test_a_large_picture_is_drawn_more_coarsely_where_there_is_no_memory_for_it(self) -> None:
        view = self.outside(cuts=4)
        drawn = {}
        for left in (None, 40e9, 0.0):
            with mock.patch.object(hand, "memory_left", return_value=left):
                told = hand.look(view=view, mode="LIT", grid=False)
            drawn[left] = image.read(told["picture"], origin="TOP"), [note for note in told["notes"] if "memory" in note]
        np.testing.assert_array_equal(drawn[None][0], drawn[40e9][0])
        self.assertEqual((drawn[None][1], drawn[40e9][1]), ([], []))
        self.assertEqual(len(drawn[0.0][1]), 1)
        self.assertEqual(drawn[0.0][0].shape, drawn[None][0].shape)
        self.assertLess(float(np.abs(drawn[0.0][0] - drawn[None][0]).mean()), 0.03)
        found = memory_left()
        self.assertTrue(found is None or 1e6 < found < 1e14, found)

    def test_paint_all_over_and_paint_on_level_ground_need_no_warning(self) -> None:
        view = self.outside()
        road = {"do": "paint", "on": "Ground", "path": [[240, 310], [260, 150]], "width": 20, "colour": "#a08050"}
        self.assertEqual([note for note in self.do({"do": "paint", "on": "Ground", "all": True, "colour": "#406020", "into": "VERTICES"}, road, view=view)["notes"] if "steep" in note or "vertices" in note], [])

    def test_scattered_things_say_what_they_stand_on(self) -> None:
        view = self.outside()
        bpy.ops.mesh.primitive_cube_add(size=12, location=(0, 0, 0))
        bpy.context.object.name = "Block"
        bpy.ops.mesh.primitive_cone_add(radius1=0.3, depth=1, location=(0, -90, 0))
        bpy.context.object.name = "Cone"
        bpy.context.view_layer.update()
        step = {"do": "scatter", "what": "Cone", "area": [[60, 120], [420, 120], [420, 300], [60, 300]], "count": 60}
        self.assertTrue(any("'Ground' (" in note and "'Block' (" in note for note in self.do(step, view=view)["notes"]))
        self.assertFalse(any("stand on" in note for note in self.do({**step, "on": "Ground"}, view=view)["notes"]))

    def test_warm_stone_stays_warm(self) -> None:
        for colour, least in (("#e8c890", 1.3), ("#8d8a90", 0.85)):
            empty()
            bpy.ops.mesh.primitive_cube_add(size=2.0)
            bpy.context.object.name = "Stone"
            view = self.canvas()
            _ = self.do({"do": "paint", "on": "Stone", "all": True, "colour": colour}, {"do": "finish", "on": "Stone", "kind": "ROCK"}, view=view)
            seen = self.seen(view, mode="FLAT")[180:220, 180:220].reshape(-1, 3)
            self.assertGreater(float(np.quantile(seen[:, 0] / seen[:, 2], 0.05)), least)

    def test_what_a_meadow_cannot_be(self) -> None:
        view = self.outside()
        self.refuses({"do": "meadow", "tall": 0.02, "on": "Ground"}, "taller", view=view)
        self.refuses({"do": "meadow", "area": [[10, 10], [60, 10], [60, 30]], "on": "Ground"}, "area", view=view)

    def test_trees_stand_where_told_with_a_trunk_and_bushes_lie_on_the_ground(self) -> None:
        view = self.outside()
        told = self.do({"do": "tree", "at": [[120, 260], [360, 240]], "tall": [180, 120], "on": "Ground"}, {"do": "tree", "kind": "BUSH", "at": [[240, 250]], "tall": 40, "on": "Ground"}, view=view)["steps"]
        self.assertEqual(len(told[0]["made"]), 2)
        look = _eyes.held(view).view
        for name, at, tall in zip([*told[0]["made"], *told[1]["made"]], ((120, 260), (360, 240), (240, 250)), (180, 120, 40), strict=True):
            obj = bpy.data.objects[name]
            spots = look.project(places(obj))[0]
            np.testing.assert_allclose(look.project(np.array([obj.location[:]]))[0][0], at, atol=1.5)
            self.assertAlmostEqual(at[1] - float(spots[:, 1].min()), tall, delta=0.1 * tall)
        for name, bare in ((told[0]["made"][0], True), (told[1]["made"][0], False)):
            there = places(bpy.data.objects[name])
            there = there - np.array(bpy.data.objects[name].location[:])
            high = float(there[:, 2].max())
            low = there[(there[:, 2] > 0.05 * high) & (there[:, 2] < 0.14 * high)]
            wide = float(np.hypot(low[:, 0], low[:, 1]).max()) / high
            self.assertTrue(wide < 0.12 if bare else wide > 0.3, (name, wide))  # a trunk alone, and leaves down to the ground

    def test_trees_are_the_same_again_and_differ_by_their_seed(self) -> None:
        view = self.outside()
        made = []
        for seed in (4, 4, 5):
            told = self.do({"do": "tree", "at": [[200, 260]], "tall": 100, "seed": seed, "on": "Ground"}, view=view)["steps"][0]
            made.append(places(bpy.data.objects[told["made"][0]]))
            _ = hand.undo()
        np.testing.assert_array_equal(made[0], made[1])
        self.assertFalse(made[0].shape == made[2].shape and np.allclose(made[0], made[2]))

    def test_what_a_tree_cannot_be(self) -> None:
        view = self.outside()
        self.refuses({"do": "tree", "at": [[200, 260]], "kind": "PALM", "on": "Ground"}, "kind", view=view)
        self.refuses({"do": "tree", "at": [[200, 260]], "colours": "BLUE", "on": "Ground"}, "colours", view=view)

    def test_a_bank_is_grown_over_and_warm_where_no_sun_reaches(self) -> None:
        view = self.outside()
        _ = self.do({"do": "light", "side": 90, "height": 30}, {"do": "river", "path": WAY, "width": 7, "on": "Ground", "bank": False}, view=view)
        colours = []
        for wall in (False, True):
            if wall:
                bpy.ops.mesh.primitive_cube_add(size=1, location=(60, 0, 40))
                bpy.context.object.scale = (4, 400, 80)
                bpy.context.view_layer.update()
            told = self.do({"do": "bank", "on": "Ground", "width": 2, "grass": 1}, view=view)["steps"][0]
            self.assertIn(GROWN, bpy.data.objects[told["grass"]].data)
            obj = bpy.data.objects[told["made"]]
            shades = np.empty(4 * len(obj.data.vertices), dtype=np.float32)
            obj.data.color_attributes[0].data.foreach_get("color_srgb", shades)
            colours.append(shades.reshape(-1, 4)[:, :3])
            _ = hand.undo()
        lit, dark = colours
        self.assertEqual(lit.shape, dark.shape)
        other = np.abs(lit - dark).max(axis=1) > 0.04
        self.assertGreater(float(other.mean()), 0.02)
        ways = dark[other, 0] / np.maximum(dark[other, 2], 0.02) - lit[other, 0] / np.maximum(lit[other, 2], 0.02)
        self.assertGreater(float((ways > 0.0).mean()), 0.9)  # what the shade changes, it makes warmer
        spots = np.array([[x, 0.0, 0.0] for x in np.linspace(-20.0, 20.0, 9)])
        self.assertGreater(float(in_shade(spots, 2.0).min()), 0.9)

    def test_moss_takes_a_colour_or_how_much_of_it(self) -> None:
        green = []
        for moss in (0, 0.2, 0.9, "#6fa040"):
            empty()
            bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=5, radius=1.0)
            bpy.context.object.name = "Ball"
            view = self.canvas(view="az0el60")
            _ = self.do({"do": "finish", "on": "Ball", "kind": "ROCK", "moss": moss}, view=view)
            seen = self.seen(view, mode="FLAT")
            green.append(float((seen[..., 1] > 1.12 * seen[..., 2]).mean()))
        self.assertLess(green[0], 0.02)
        self.assertGreater(green[1], green[0] + 0.02)
        self.assertGreater(green[2], 1.3 * green[1])
        self.assertGreater(green[3], green[1])

    def test_grass_in_the_shade_of_a_crown_is_dark(self) -> None:
        view = self.outside()
        _ = self.do({"do": "paint", "on": "Ground", "all": True, "colour": "#6f9040"}, {"do": "light", "side": 90, "height": 50}, {"do": "sky", "colours": ["#d0e0f0", "#6090d0"]},
                    {"do": "tree", "at": [[330, 250]], "tall": 230, "on": "Ground"}, {"do": "meadow", "on": "Ground", "tall": 0.4}, view=view)
        with_, without = self.seen(view, mode="LIT"), self.seen(view, mode="LIT", without=["Tree"])
        grown = np.abs(self.seen(view, mode="FLAT") - self.seen(view, mode="FLAT", without=["Meadow"])).max(axis=2) > 0.02
        darker = with_.mean(axis=2) < 0.8 * without.mean(axis=2)
        beside = np.zeros(grown.shape, dtype=bool)
        beside[225:310, 60:300] = True  # left of the trunk, where its shadow falls
        self.assertGreater(int((darker & grown & beside).sum()), 400)

    def test_the_guides_valley_runs_as_it_stands(self) -> None:
        blocks = [json.loads(block) for block in re.findall(r"```json\n(.*?)```", hand.guide("valley"), re.DOTALL)]
        self.assertEqual(len(blocks), 6)  # the view, and five parts
        view = str(hand.look(**blocks[0])["view"])
        made: list[str] = []
        landmark, = re.findall(r"```python\n(.*?)```", hand.guide("valley"), re.DOTALL)
        for number, part in enumerate(blocks[1:], 1):
            if number == 5:  # after the river and before what grows, as the guide says
                exec(landmark, {"view": view})  # noqa: S102
            told = hand.do(part, view=view, draw=False)
            self.assertEqual([note for note in told["notes"] if "LIT" not in note], [])
            for step in told["steps"]:
                names = step.get("made", [])
                made += [names] if isinstance(names, str) else names
        for name in ("Ground", "FarPeak", "LeftCliff", "RightCliff", "River", "Fir", "Tree", "Bush", "Meadow"):
            self.assertIn(name, made)
        # Each has its share of the picture.
        shows = {entry["name"]: entry["share"] for entry in hand.look(view=view, mode="FLAT")["shows"]}
        for name, least in (("FarPeak", 0.02), ("LeftCliff", 0.04), ("River", 0.06), ("Tree", 0.08), ("Meadow", 0.1), ("Chapel", 0.005)):
            self.assertGreater(shows.get(name, 0.0), least, (name, shows))


if __name__ == "__main__":
    _ = unittest.main(argv=["-"])
