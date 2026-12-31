# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# pyright: reportPrivateUsage=false, reportAttributeAccessIssue=false, reportOptionalMemberAccess=false
# pyright: reportArgumentType=false

"""``agent.hand`` where it makes water, banks, falls and clouds."""

import importlib
import math
import unittest
import unittest.mock
from typing import Any

import bpy
import numpy as np
from agent import _eye, hand, toon
from agent.hand import _eyes, _lit, _water, _work
from agent.hand._picture import blurred
from hand_cases import SIZE, Case, ball, empty, places, plane


class Water(Case):
    """Water, banks, falls and clouds."""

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
        self.assertAlmostEqual(warm[low][1], warm[low][0], delta=0.04)
        self.assertLess(warm[steep][1], warm[steep][0] - 0.05, warm)

    def test_gold_and_the_waters_own_colour_lie_side_by_side(self) -> None:
        """Far off all is gold, near by nearly nothing; between them are dashes of the one in the other, and no mud of both."""
        _ = self.lake()
        water = bpy.data.objects["Water"]
        water["agent_hand_sheen"] = 1.0
        view = str(hand.look(stand=(0, -11, 2.4), toward=(0, 1, 0.0), lens=40, size=1200)["view"])
        _ = self.do({"do": "sky", "colours": [[0, "#ffb060"], [0.2, "#ffb060"], [0.3, "#404a60"], [1, "#404a60"]], "texture": 512},
                    {"do": "light", "side": 100, "height": 12, "glow": 0, "haze": 0}, view=view)
        eye, seen = _eyes.held(view).view, self.seen(view)
        rows = [int(eye.project(np.array([[0.0, y, water.location.z]]))[0][0, 1]) for y in (1.4, 1.0, 0.4, -2.6, -3.8, -4.4)]
        far, middle, near = ((seen[top:foot, 400:800, 0] - seen[top:foot, 400:800, 2]).ravel() for top, foot in zip(rows[::2], rows[1::2], strict=True))
        gold, cool = float(np.quantile(far, 0.75)), float(np.median(near))
        self.assertGreater(gold, cool + 0.2)
        share = (middle - cool) / (gold - cool)
        parts = [float(part.mean()) for part in (share < 0.35, (share >= 0.35) & (share < 0.65), share >= 0.65)]
        self.assertGreater(parts[0], 0.3, parts)
        self.assertGreater(parts[2], 0.05, parts)
        self.assertLess(parts[1], 0.15, parts)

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
        # In front of the rock nearly everywhere, and not far off it.
        eye = _eyes.held(view).view
        water, rock = (_eye.see(eye, only={obj.session_uid}) for obj in (bpy.data.objects["Fall"], cliff))
        both = (water.part >= 0) & (rock.part >= 0)
        behind = (rock.depth - water.depth)[both]
        self.assertGreater(float((behind > 0.0).mean()), 0.97)
        self.assertLess(float(np.median(behind)), 3.0)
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

    def poured(self, view: str, **options: Any) -> bpy.types.Object:
        """Water down the middle of the rock that :meth:`hewn` makes, and nothing that flies up from it unless told."""
        _ = self.do({"do": "fall", "path": [[200, 108], [200, 200], [200, 296]], "width": 60, "on": "Cliff", "foam": 0, "mist": 0, **options}, view=view)
        return bpy.data.objects["Fall"]

    def alpha(self, fall: bpy.types.Object) -> np.ndarray:
        """How much a fall hides of what is behind it, its lip first."""
        return self.colours(fall)[..., 3]

    def colours(self, fall: bpy.types.Object) -> np.ndarray:
        image = next(node.image for node in fall.material_slots[0].material.node_tree.nodes if node.type == 'TEX_IMAGE' and node.image)
        pixels = np.empty(len(image.pixels), dtype=np.float32)
        image.pixels.foreach_get(pixels)
        return pixels.reshape(image.size[1], image.size[0], 4)[::-1]

    def test_the_lip_of_a_fall_is_the_edge_of_the_rock(self) -> None:
        """Over a sill it runs from side to side; it has tongues of its own only where one sees no edge."""
        view = self.canvas()
        _ = self.do({"do": "add", "kind": "BOX", "at": [200, 200], "metres": [2.0, 1.0, 1.6], "name": "Cliff"}, view=view)
        cliff = bpy.data.objects["Cliff"]
        for vertex in cliff.data.vertices:
            vertex.co.z += 0.12 * vertex.co.x if vertex.co.z > 0.0 else 0.0
        bpy.context.view_layer.update()
        eye = hand._eyes.held(view).view
        middle = eye.project(np.array([[0.0, -0.5, 0.8]]))[0][0]
        _ = self.do({"do": "fall", "path": [middle.tolist(), [middle[0], middle[1] + 130]], "width": 90, "on": "Cliff", "foam": 0, "mist": 0}, view=view)
        lip = places(bpy.data.objects["Fall"])[:15]
        lip = lip[np.abs(lip[:, 0]) < 0.45]
        off = lip[:, 2] - (0.8 + 0.12 * lip[:, 0])
        self.assertGreater(len(lip), 6)
        self.assertLess(float(np.abs(off).max()), 0.05, off)

    def test_water_breaks_over_each_step_of_a_stair(self) -> None:
        """As white lines, where the steps are, with thin water under each; a wall has none."""
        steps, high = 24, 1.0 / 12.0
        spread = []
        for deep in (high, 0.0):
            empty()
            for k in range(steps):
                bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, deep * k, high * k - 1.0))
                bpy.context.object.scale = (3.0, 1.0, high)
                bpy.context.object.name = f"Step{k}"
            bpy.context.view_layer.update()
            view = self.canvas()
            _ = self.do({"do": "merge", "op": "JOIN", "on": "Step0", "with": [f"Step{k}" for k in range(1, steps)]}, view=view)
            eye = hand._eyes.held(view).view
            (top, foot), _far = eye.project(np.array([[0.0, -0.5, 0.86], [0.0, -0.5, -1.1]]))
            _ = self.do({"do": "fall", "path": [top.tolist(), foot.tolist()], "width": 120, "strands": 60, "on": "Step0", "foam": 0.5, "mist": 0}, view=view)
            shown = self.colours(bpy.data.objects["Fall"])
            rows = (shown[..., :3].mean(axis=2) * shown[..., 3])[80:900, 200:-200].mean(axis=1)
            rows -= np.convolve(np.pad(rows, 70, mode="edge"), np.ones(141) / 141, mode="valid")
            spread.append(float(rows[70:-70].std()))
        self.assertGreater(spread[0], 5.0 * spread[1], spread)

    def test_a_fall_without_foam_ends_in_threads(self) -> None:
        """It runs on over an edge there, or into another: cut straight off it is a hem."""
        _ = self.hewn()
        view = self.canvas(across=40.0)
        ends = []
        for foam in (0.0, 0.5):
            fall = self.poured(view, strands=60, foam=foam)
            hides = self.alpha(fall)[:, 150:-150]
            ends.append((float(hides[500:600].mean()), float(hides[-60:].mean()), hides))
            bpy.data.objects.remove(fall)
        self.assertLess(ends[0][1], 0.2 * ends[0][0])
        self.assertGreater(ends[1][1], 0.5 * ends[1][0])
        there = ends[0][2][-250:-60].mean(axis=0)
        self.assertGreater(float(there.std()), 0.05)

    def test_a_fall_can_change_its_colour_on_its_way(self) -> None:
        """Warm where the sun comes through at its lip, cool in the shade below."""
        _ = self.hewn()
        view = self.canvas(across=40.0)
        shown = self.colours(self.poured(view, colour=["#ffd8a0", "#a0c8ff"], deep=["#c08050", "#5080c0"]))
        warm = (shown[..., 0] - shown[..., 2]).mean(axis=1)
        self.assertGreater(float(warm[:100].mean()), 0.15)
        self.assertLess(float(warm[-100:].mean()), -0.15)
        self.assertAlmostEqual(float(warm[480:540].mean()), 0.0, delta=0.12)
        with self.assertRaisesRegex(ValueError, "colour"):
            _ = self.poured(view, colour=["#ffd8a0", "blueish"])

    def test_one_sees_the_rock_between_the_threads_of_a_fall(self) -> None:
        """A sheet that hides all behind it is a strip of cloth."""
        _ = self.hewn()
        view = self.canvas(across=40.0)
        shares = []
        for strands in (8, 60):
            fall = self.poured(view, strands=strands)
            shown = []
            for colour in ("#101010", "#f0f0f0"):
                _ = self.do({"do": "paint", "all": True, "on": "Cliff", "colour": colour}, {"do": "light", "side": 20, "height": 40, "glow": 0, "haze": 0}, view=view)
                shown.append(self.seen(view).mean(axis=2))
            fall.hide_set(True)
            bare = self.seen(view).mean(axis=2)
            fall.hide_set(False)
            seen = (shown[1] - shown[0])[130:270, 175:225] / np.maximum((bare - shown[0])[130:270, 175:225], 0.05)
            shares.append(float(np.clip(seen, 0.0, 1.0).mean()))
            across = np.clip(seen, 0.0, 1.0).mean(axis=0)
            self.assertGreater(float(np.ptp(across)), 0.2, across)  # threads, not an even veil
            bpy.data.objects.remove(fall)
        self.assertTrue(0.1 < shares[1] < shares[0] - 0.1 < 0.9, shares)

    def test_a_fall_shades_nothing_and_a_render_sees_through_it(self) -> None:
        _ = self.hewn()
        view = self.canvas(across=40.0)
        _ = self.do({"do": "light", "side": 60, "height": 30, "glow": 0, "haze": 0}, view=view)
        bare = self.seen(view)
        fall = self.poured(view)
        change = np.abs(self.seen(view) - bare).max(axis=2)
        under = _eye.see(_eyes.held(view).view, only={fall.session_uid}).part >= 0
        self.assertGreater(float(change[under].mean()), 0.05)
        self.assertLess(float(change[blurred(under.astype(np.float64), 3) < 0.001].max()), 0.02)
        tree = fall.material_slots[0].material.node_tree
        into = {(link.from_node.type, link.to_node.type) for link in tree.links}
        self.assertLessEqual({('BSDF_TRANSPARENT', 'MIX_SHADER'), ('MIX_SHADER', 'OUTPUT_MATERIAL')}, into)

    def test_a_fall_in_the_shade_is_no_lamp(self) -> None:
        _ = self.hewn()
        view = self.canvas(across=40.0)
        _ = self.poured(view, strands=60)
        bright = []
        for side in (15, 180):
            _ = self.do({"do": "light", "side": side, "height": 25, "glow": 0, "haze": 0}, view=view)
            bright.append(float(np.quantile(self.seen(view).mean(axis=2)[130:270, 180:220], 0.9)))
        self.assertGreater(bright[0], bright[1] + 0.12, bright)
        self.assertGreater(bright[1], 0.3, bright)

    def test_a_fall_stands_in_the_water_before_it(self) -> None:
        _ = self.lake()
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 9.0, 3.5))
        rock = bpy.context.object
        rock.name, rock.scale = "Cliff", (8.0, 1.0, 7.0)
        bpy.context.view_layer.update()
        view = str(hand.look(stand=(0, -9, 3.0), toward=(0, 6, 1.0), lens=35, size=SIZE)["view"])
        eye, level = _eyes.held(view).view, bpy.data.objects["Water"].location.z + float(bpy.data.objects["Water"].data.vertices[0].co.z)
        (top, foot), (_high, low) = (eye.project(np.array([[0.0, 8.4, z] for z in pair]))[0] for pair in ((6.5, 0.6), (0.0, 2.0 * level - 2.5)))
        _ = self.do({"do": "paint", "all": True, "on": "Cliff", "colour": "#302830"}, {"do": "light", "side": 20, "height": 40, "glow": 0, "haze": 0}, view=view)
        bare = self.seen(view)
        _ = self.do({"do": "fall", "path": [top.tolist(), foot.tolist()], "width": 60, "strands": 80, "on": "Cliff", "foam": 0, "mist": 0}, view=view)
        gain = (self.seen(view) - bare).mean(axis=2)
        x, y = (int(v) for v in low)
        self.assertGreater(float(gain[y - 8:y + 9, x - 12:x + 13].mean()), 0.03)
        self.assertLess(float(np.abs(gain[y - 8:y + 9, x + 75:x + 100]).mean()), 0.01)

    def test_spray_flies_up_where_a_fall_lands(self) -> None:
        """More of it the more it is told, and none up by the lip."""
        _ = self.hewn()
        view = self.canvas(across=40.0)
        _ = self.do({"do": "light", "side": 20, "height": 40, "glow": 0, "haze": 0}, view=view)
        fall = self.poured(view, foam=0.5)
        foot = int(_eyes.held(view).view.project(places(fall))[0][:, 1].max())
        few = self.seen(view)
        fall[_water.MIST] = []
        none = self.seen(view)
        bpy.data.objects.remove(fall)
        fall = self.poured(view, foam=2.0)
        many = self.seen(view)
        fall[_water.MIST] = []
        gains = [(more - less).mean(axis=2) for more, less in ((few, none), (many, self.seen(view)))]
        at_foot = [float(gain[foot - 14:foot + 2, 175:225].mean()) for gain in gains]
        self.assertGreater(at_foot[0], 0.02, at_foot)
        self.assertGreater(at_foot[1], 1.3 * at_foot[0], at_foot)
        self.assertLess(float(np.abs(gains[1][110:160]).max()), 0.02)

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

    def test_behind_a_large_stone_the_water_is_white_for_longer(self) -> None:
        lengths = []
        for radius in (0.3, 1.1):
            empty()
            bpy.ops.mesh.primitive_cylinder_add(vertices=32, radius=radius, depth=4.0, location=(-4.0, 0.0, 0.0))
            stone = bpy.context.object
            assert stone is not None
            view, _told = self.basin(shore=0.3, surf=0.0, flow=[[60, 200], [200, 200], [340, 200]])
            run = self.seen(view)
            stone.hide_set(True)
            white = (run - self.seen(view)).mean(axis=2)[170:231].max(axis=0)
            x = int(_eyes.held(view).view.project(np.array([[-4.0 + radius, 0.0, 0.0]]))[0][0, 0])
            lengths.append(int(np.flatnonzero(white[x + 3:] > 0.06).max(initial=0)))
        self.assertGreater(lengths[1], 1.6 * lengths[0], lengths)

    def test_a_river_runs_white_where_it_is_told(self) -> None:
        flow = [[60, 200], [200, 200], [340, 200]]
        shown = []
        for more in ({}, {"rapids": [[150, 200, 30]]}):
            empty()
            view, _told = self.basin(shore=0.3, surf=0.0, flow=flow, **more)
            shown.append(self.seen(view))
        gain = (shown[1] - shown[0]).mean(axis=2)
        there = gain[180:221, 130:171]
        self.assertGreater(float(there.mean()), 0.02)
        self.assertGreater(float((there > 0.1).mean()), 0.07)  # white in threads
        self.assertGreater(float((there < 0.03).mean()), 0.2)  # with water between them
        self.assertLess(float(np.abs(gain[:, 260:]).max()), 0.02)
        for more, word in (({"rapids": [[150, 200, 30]], "flow": None}, "flow"), ({"rapids": [[20, 20, 30]]}, "20, 20.*lie on"), ({"rapids": [[150, 200]]}, "rapids")):
            with self.subTest(more=more), self.assertRaisesRegex(ValueError, word):
                empty()
                _ = self.basin(**{"flow": flow, **more})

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
        self.assertGreater(along_, 1.1 * down_, steps)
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

    def test_a_bank_is_broad_here_and_gone_there(self) -> None:
        """A strip as wide everywhere is a hem. Where the grass runs down to the water there is none of it above that."""
        view, told = self.basin(shore=0.0)
        spread, most = [], []
        for vary in (0.0, 1.0):
            _ = self.do({"do": "bank", "width": 1.5, "vary": vary}, view=view)
            bank = places(bpy.data.objects["Bank"])
            away, turn = np.hypot(bank[:, 0], bank[:, 1]), np.arctan2(bank[:, 1], bank[:, 0])
            reach = np.array([away[np.abs(turn - way) < 0.06].max() for way in np.linspace(-3.0, 3.0, 40)]) - 10.0
            spread.append(float(reach.std()))
            most.append(float(reach.max()))
            _ = hand.undo()
        self.assertGreater(spread[1], 1.4 * spread[0], (spread, most))
        self.assertGreater(most[1], most[0], (spread, most))
        # Pebbles lie above the water: under it they are specks.
        bare, strewn = [], []
        for stones, found in ((0.0, bare), (1.0, strewn)):
            _ = self.do({"do": "bank", "width": 1.5, "stones": stones}, view=view)
            bank = places(bpy.data.objects["Bank"])
            deep = (np.hypot(bank[:, 0], bank[:, 1]) < 8.5) & (bank[:, 2] < told["level"] - 0.3)
            found += [float(bank[deep, 2].sum()), int(deep.sum()), float(bank[~deep, 2].sum())]
            _ = hand.undo()
        self.assertEqual(bare[1], strewn[1])
        self.assertAlmostEqual(bare[0], strewn[0], delta=0.1)
        self.assertGreater(strewn[2], bare[2])
        with self.assertRaisesRegex(ValueError, "vary"):
            _ = self.do({"do": "bank", "vary": 2}, view=view)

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


if __name__ == "__main__":
    import sys
    sys.argv = [__file__] + (sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    unittest.main()
