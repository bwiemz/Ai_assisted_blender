# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportPrivateUsage=false, reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false, reportAttributeAccessIssue=false

"""How biomes go over into one another, how plants mind their place and neighbours, and the survey of both."""

import json
import unittest
from typing import Any, cast, override

import addon_utils
import bpy
import numpy as np
import numpy.typing as npt
from agent import _mcp, landscape
from agent.landscape import _rules, biomes
from agent.landscape.plants import TREES
from agent.landscape.rivers import LAKE
from agent.terrain import Heightfield, _near

Floats = npt.NDArray[np.float64]
LAND: dict[str, Any] = {"size": 300, "detail": "LOW", "rivers": 0, "lakes": 0, "waterfalls": 0, "seed": 4}
DESERT = [{"what": "DESERT", "at": (40, -30), "radius": 60}]


def flat(side: int = 257, cell: float = 1.5) -> Heightfield:
    return Heightfield(np.zeros((side, side), np.float32), cell)


def disc(side: int, cells: float) -> npt.NDArray[np.float32]:
    y, x = np.mgrid[:side, :side] - 0.5 * (side - 1)
    return (np.hypot(x, y) < cells).astype(np.float32)


def build(kind: str = "HILLS", **settings: Any) -> bpy.types.Collection:
    return bpy.data.collections[landscape.build(kind, **{**LAND, **settings})["collection"]]


def terrain(home: bpy.types.Collection) -> bpy.types.Mesh:
    return cast(bpy.types.Mesh, next(obj for obj in home.all_objects if "agent_field" in obj).data)


def places(mesh: bpy.types.Mesh) -> npt.NDArray[np.float32]:
    out = np.empty(3 * len(mesh.vertices), dtype=np.float32)
    mesh.vertices.foreach_get("co", out)
    return out.reshape(-1, 3)


def colours(mesh: bpy.types.Mesh) -> npt.NDArray[np.float32]:
    out = np.empty(4 * len(mesh.vertices), dtype=np.float32)
    attribute: Any = mesh.attributes["ground_colour"]
    attribute.data.foreach_get("color", out)
    return out.reshape(-1, 4)


def plants(home: bpy.types.Collection) -> dict[str, npt.NDArray[np.float32]]:
    return {str(obj["agent_plants"]["kind"]): places(cast(bpy.types.Mesh, obj.data)) for obj in home.all_objects
            if "agent_plants" in obj}


def by_kind(found: list[biomes.Planting]) -> dict[str, biomes.Planting]:
    return {each.kind: each for each in found}


class TestTransitions(unittest.TestCase):
    def test_what_grows_between(self) -> None:
        hf = flat()
        region = {"DESERT": disc(257, 60.0)}
        cut = biomes.cover(hf, climate="TEMPERATE", regions=region, seed=3)
        eased = biomes.cover(hf, climate="TEMPERATE", regions=region, ecology=1.0, seed=3)
        between = [name for name in eased.weights if name in ("SHRUBLAND", "SAVANNA", "GRASSLAND")]
        gained = sum(eased.shares()[name] - cut.shares().get(name, 0.0) for name in between)
        self.assertGreater(gained, 0.03)
        np.testing.assert_allclose(np.sum(list(eased.weights.values()), axis=0), 1.0, atol=1e-4)
        # The middle is desert still, and far from it nothing is new.
        self.assertGreater(float(eased.weights["DESERT"][120:137, 120:137].min()), 0.95)
        self.assertLess(float(eased.weights["DESERT"][:20].max()), 0.02)

    def test_only_the_named(self) -> None:
        found = biomes.cover(flat(), biomes=["FOREST", "DESERT", "SNOW"], ecology=1.0, seed=3)
        self.assertEqual(set(found.weights), {"FOREST", "DESERT", "SNOW"})
        more = biomes.cover(flat(), biomes=["FOREST", "DESERT", "GRASSLAND", "SHRUBLAND"], ecology=1.0, seed=3)
        self.assertEqual(set(more.weights), {"FOREST", "DESERT", "GRASSLAND", "SHRUBLAND"})

    def test_as_wide_as_asked(self) -> None:
        hf = flat()
        for regions, names in (({"CRYSTAL": disc(257, 70.0)}, {"CRYSTAL"}), (None, None)):
            widths: list[float] = []
            for wide in (0.0, 12.0, 45.0):
                lies = biomes.cover(hf, climate="TEMPERATE", regions=regions, transition=wide, seed=3)
                top = np.sort(np.stack(list(lies.weights.values())), axis=0)[-1]
                if names:
                    share = lies.weights["CRYSTAL"]
                    ring = float(((share > 0.1) & (share < 0.9)).sum()) * hf.cell_size ** 2
                    widths.append(ring / (2.0 * np.pi * 70.0 * hf.cell_size))
                else:
                    widths.append(float((top < 0.9).mean()))
            self.assertEqual(widths, sorted(widths))
            if names:
                self.assertLess(widths[0], 4.0)
                self.assertAlmostEqual(widths[1], 12.0, delta=5.0)
                self.assertAlmostEqual(widths[2], 45.0, delta=15.0)
            else:
                self.assertLess(widths[0], 0.05)
                self.assertGreater(widths[2], 2.0 * widths[1])

    def test_strangeness(self) -> None:
        self.assertGreater(_rules.strangeness((27.0, 0.06), (12.0, 0.65)), 3.0)
        self.assertLess(_rules.strangeness((3.0, 0.55), (-4.0, 0.4)), 1.5)

    def test_wrong_settings(self) -> None:
        for given, said in (({"ecology": 2.0}, "ecology"), ({"ecology": float("nan")}, "ecology"),
                            ({"transition": -1.0}, "transition")):
            with self.subTest(given), self.assertRaisesRegex(ValueError, said):
                _ = biomes.cover(flat(33), **cast(dict[str, Any], given))
        with self.assertRaisesRegex(ValueError, "Plant.shade"):
            _ = biomes.Plant("FERN", 1.0, (1.0, 2.0), shade=2.0)


class TestPlants(unittest.TestCase):
    def test_in_the_shade_and_in_the_light(self) -> None:
        hf = flat()
        lies = biomes.cover(hf, biomes=["FOREST"], ecology=1.0)
        found = by_kind(biomes.plant(hf, lies, ecology=1.0, seed=2))
        site = biomes._site(hf, lies, 1.0)
        site.roof([(found[kind].points, found[kind].heights) for kind in found if kind in TREES])
        shade = {kind: float(site.at(site.crowns, each.points).mean()) for kind, each in found.items()}
        self.assertGreater(shade["FERN"], 1.4 * shade["GRASS"])
        self.assertGreater(shade["FERN"], 1.5 * shade["FLOWERS"])
        # Young trees, and old ones taller within the wood than along its border.
        oak = found["OAK"]
        self.assertGreater(float((oak.heights < 5.0).mean()), 0.08)
        old = oak.heights > 5.5
        inner = site.at(site.within, oak.points)
        self.assertGreater(float(oak.heights[old & (inner > 0.8)].mean()),
                           1.05 * float(oak.heights[old & (inner < 0.4)].mean()))
        self.assertIn("DEAD_TREE", found)
        self.assertNotIn("DEAD_TREE", by_kind(biomes.plant(hf, lies, seed=2)))

    def test_shorter_towards_the_cold(self) -> None:
        y = np.linspace(0.0, 110.0, 257, dtype=np.float32)
        hf = Heightfield(np.repeat(y[:, None], 257, axis=1), 1.5)
        lies = biomes.cover(hf, climate=(6.0, 0.55), ecology=1.0)
        pine = by_kind(biomes.plant(hf, lies, ecology=1.0))["PINE"]
        warm = site_warmth(hf, lies, pine.points)
        cold, mild = pine.heights[warm < 0.0], pine.heights[warm > 3.0]
        self.assertGreater(min(len(cold), len(mild)), 20)
        self.assertGreater(float(mild.mean()), 1.35 * float(cold.mean()))

    def test_reeds_in_the_shallows(self) -> None:
        land = landscape.make_land(painted=[{"what": "LAKE", "at": (0, 0), "radius": 55}], size=250.0, cells=251, seed=2)
        hf, waters = land.hf, land.waters
        self.assertTrue((waters.kind == LAKE).any())
        lies = biomes.cover(hf, waters, biomes=["GRASSLAND"], ecology=1.0)
        found = by_kind(biomes.plant(hf, lies, waters, ecology=1.0))
        reeds = found["REED"].points
        site = biomes._site(hf, lies, 1.0)
        depth, wet = site.at(waters.depth, reeds), (waters.kind > 0)
        self.assertGreater(len(reeds), 40)
        self.assertTrue((depth > 0.02).any())
        self.assertLess(float(depth.max()), 0.6)
        near = _near(wet, 7.0) > 0.0
        self.assertTrue(near[site.cells(reeds)].all())
        for kind, each in found.items():
            if kind != "REED":
                self.assertFalse(wet[site.cells(each.points)].any(), kind)

    def test_kept_clear_and_no_more_than_asked(self) -> None:
        hf = flat()
        lies = biomes.cover(hf, biomes=["FOREST"], ecology=1.0)
        blocked = np.zeros(hf.data.shape, dtype=np.bool_)
        blocked[:, 100:150] = True
        site = biomes._site(hf, lies, 1.0)
        found = biomes.plant(hf, lies, keep_clear=blocked, ecology=1.0)
        self.assertFalse(any(blocked[site.cells(each.points)].any() for each in found))
        fewer = biomes.plant(hf, lies, most=3000, ecology=1.0)
        self.assertLess(sum(len(each.points) for each in fewer), 3300)
        again = biomes.plant(hf, lies, most=3000, ecology=1.0)
        for a, b in zip(fewer, again, strict=True):
            np.testing.assert_array_equal(a.points, b.points)


def site_warmth(hf: Heightfield, lies: biomes.Cover, points: Floats) -> Floats:
    return biomes._site(hf, lies, 1.0).at(lies.temperature, points)


class TestLandscape(unittest.TestCase):
    @override
    def setUp(self) -> None:
        _ = bpy.ops.wm.read_factory_settings(use_empty=True)

    def test_surveyed_and_put_right(self) -> None:
        home = build("ALPINE", rivers=1, lakes=1)
        mesh = terrain(home)
        found = landscape.survey()
        self.assertLess(sum(each["count"] for each in found["misplaced"]), 5)
        self.assertEqual(found["plants"], {kind: len(at) for kind,
                                           at in sorted(plants(home).items(), key=lambda item: -len(item[1]))})
        self.assertGreater(found["woods"]["share"], 0.02)
        self.assertGreater(found["woods"]["tallest"], found["woods"]["height"])
        self.assertAlmostEqual(sum(found["biomes"].values()), 1.0, delta=0.01)
        self.assertTrue(all(each["natural"] for each in found["borders"]))
        # The ground sinks under some of them.
        at = places(mesh)
        at[:, 2] -= 9.0 * np.exp(-((at[:, 0] + 40.0) ** 2 + at[:, 1] ** 2) / 800.0)
        mesh.vertices.foreach_set("co", at.ravel())
        found = landscape.survey()
        hanging = next(each for each in found["misplaced"] if each["why"] == "OFF_GROUND")
        self.assertGreater(hanging["count"], 20)
        self.assertEqual(sum(hanging["kinds"].values()), hanging["count"])
        landscape.lock({"at": (-40, 0), "radius": 12}, name="Mine")
        fixed = landscape.survey(fix=True)
        self.assertIn("locked", fixed["notes"][-1])
        self.assertTrue(0 < fixed["fixed"] < hanging["count"] + 5)
        landscape.unlock("Mine")
        self.assertGreater(landscape.survey(fix=True)["fixed"], 0)
        self.assertEqual([each["why"] for each in landscape.survey()["misplaced"]], [])
        np.testing.assert_array_equal(places(mesh), at)
        self.assertTrue(landscape.sculpted())

    def test_what_never_meets(self) -> None:
        _ = build(painted=DESERT, ecology=0.0, density=0.1)
        found = landscape.survey()
        wrong = [each for each in found["borders"] if not each["natural"]]
        self.assertTrue(wrong and "DESERT" in wrong[0]["between"])
        self.assertTrue(any("ecology=1" in note for note in found["notes"]))
        _ = build(painted=DESERT, density=0.1, replace=True)
        self.assertLess(sum(each["length"] for each in landscape.survey()["borders"] if not each["natural"]),
                        0.2 * sum(each["length"] for each in wrong))

    def test_an_old_land_made_natural(self) -> None:
        home = build(painted=DESERT, ecology=0.0, density=0.5)
        # As it was before there were rules.
        settings = json.loads(home["agent_landscape"]["settings"])
        del settings["ecology"], settings["transition"]
        home["agent_landscape"]["settings"] = json.dumps(settings)
        self.assertEqual(landscape.settings_of()["ecology"], 0.0)
        mesh = terrain(home)
        ground, painted, grew = places(mesh), colours(mesh), plants(home)
        landscape.lock({"at": (-90, 90), "radius": 40}, name="Mine")
        made = landscape.regenerate("PLANTS", ecology=1.0)
        self.assertEqual(landscape.settings_of()["ecology"], 1.0)
        np.testing.assert_array_equal(places(terrain(home)), ground)
        now = plants(home)
        self.assertGreater(len(now["DEAD_TREE"]), 3 + len(grew.get("DEAD_TREE", ())))
        self.assertGreater(made["biomes"].get("SHRUBLAND", 0.0) + made["biomes"].get("GRASSLAND", 0.0), 0.03)
        mine = np.hypot(ground[:, 0] + 90.0, ground[:, 1] - 90.0) < 39.0
        np.testing.assert_array_equal(colours(terrain(home))[mine], painted[mine])
        self.assertGreater(float(np.abs(colours(terrain(home)) - painted).max()), 0.1)
        for kind, at in grew.items():
            inside = [each[np.hypot(each[:, 0] + 90.0, each[:, 1] - 90.0) < 39.0] for each in (at, now.get(kind, at[:0]))]
            np.testing.assert_array_equal(np.sort(inside[0], axis=0), np.sort(inside[1], axis=0), kind)

    def test_one_part_with_other_rules(self) -> None:
        home = build(ecology=0.0, density=0.5)
        _ = landscape.regenerate("PLANTS", {"at": (0, 0), "radius": 60}, ecology=1.0, transition=8.0)
        self.assertEqual((landscape.settings_of()["ecology"], landscape.settings_of()["transition"]), (0.0, None))
        _ = landscape.regenerate("PLANTS", transition=20.0)
        self.assertEqual(landscape.settings_of()["transition"], 20.0)
        _ = landscape.regenerate("PLANTS", transition="CLIMATE")
        self.assertIsNone(landscape.settings_of()["transition"])
        with self.assertRaisesRegex(ValueError, "ecology"):
            _ = landscape.regenerate("PLANTS", ecology=-1.0)
        self.assertIsNotNone(home)

    def test_biomes_not_known(self) -> None:
        table = {"MOON": biomes.Biome(-30.0, 0.0, ((0.3, 0.3, 0.3), (0.4, 0.4, 0.4)),
                                      plants=(biomes.Plant("BOULDER", 60, (0.5, 3.0)),))}
        _ = build(table=table, biomes=["MOON"])
        found = landscape.survey()
        self.assertEqual((found["biomes"], found["borders"]), ({}, []))
        self.assertIn("table", found["notes"][0])
        self.assertEqual(landscape.survey(table=table)["biomes"], {"MOON": 1.0})

    def test_the_next_land_has_the_same_rules(self) -> None:
        _ = build(ecology=0.4, transition=25.0, density=0.2)
        more = landscape.extend("EAST")
        settings = landscape.settings_of(more["collection"])
        self.assertEqual((settings["ecology"], settings["transition"]), (0.4, 25.0))

    def test_beside_another_climate(self) -> None:
        for name in (build()["agent_landscape"]["name"], landscape.extend("EAST", climate="ARID")["collection"]):
            self.assertLess(sum(each["count"] for each in landscape.survey(name)["misplaced"]), 5, name)

    def test_agent_and_panel(self) -> None:
        home = build(ecology=0.0, density=0.4)
        found = _mcp.landscape_survey(False, home.name)
        self.assertEqual(found["collection"], home.name)
        self.assertEqual(found["fixed"], 0)
        _ = addon_utils.enable("agent_bridge")
        ops: Any = cast(Any, bpy.ops).agent_bridge
        assert bpy.context.scene is not None
        given: Any = bpy.context.scene.agent_landscape
        self.assertEqual(given.ecology, 1.0)
        self.assertEqual(ops.landscape_grow(), {'FINISHED'})
        self.assertEqual(landscape.settings_of()["ecology"], 1.0)
        for obj in home.all_objects:
            if "agent_plants" in obj:
                mesh = cast(bpy.types.Mesh, obj.data)
                at = places(mesh)
                at[:3, 2] += 5.0
                mesh.vertices.foreach_set("co", at.ravel())
        self.assertEqual(ops.landscape_survey(), {'FINISHED'})
        self.assertIn("ERROR|", given.surveyed)
        self.assertIn("in the air", given.surveyed)
        self.assertEqual(ops.landscape_survey(fix=True), {'FINISHED'})
        self.assertIn("put right", given.surveyed)
        self.assertEqual(landscape.survey()["misplaced"], [])
        given.ecology, given.transition = 0.2, 5.0
        self.assertEqual(ops.landscape_settings(), {'FINISHED'})
        self.assertEqual((given.ecology, given.transition), (1.0, 0.0))


if __name__ == "__main__":
    unittest.main()
