# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# pyright: reportPrivateUsage=false
# The add-on's operators and properties are not in the stubs:
# pyright: reportAttributeAccessIssue=false

"""
``agent.landscape``: rivers that run down, falls, lakes, biomes, plants, caves, whole landscapes with
their files for an engine, and the Landscape panel.
"""

import json
import math
import tempfile
import unittest
from functools import cache
from pathlib import Path
from typing import Any, override

import addon_utils
import bpy
import numpy as np
from agent import _mcp, landscape, terrain
from agent.landscape import assemble, biomes, plants, rivers
from agent.terrain import Heightfield


@cache
def land(kind: str, seed: int = 3, cells: int = 257) -> Heightfield:
    field = terrain.generate(cells, kind=kind, cell_size=512.0 / (cells - 1), seed=seed)
    return terrain.erode(field, hydraulic={"droplets": 40000}, thermal={"iterations": 20})[0]


def sampled(hf: Heightfield, points: "np.ndarray[Any, Any]") -> "np.ndarray[Any, Any]":
    return terrain._bilinear(hf.data, points[:, 0] / hf.cell_size + 0.5 * (hf.width - 1),
                             points[:, 1] / hf.cell_size + 0.5 * (hf.height - 1))


def blocks() -> dict[str, set[str]]:
    """What is in the file, by type."""
    kinds = ("objects", "collections", "meshes", "materials", "lights", "images", "node_groups", "worlds")
    return {kind: {block.name for block in getattr(bpy.data, kind)} for kind in kinds}


class Clean(unittest.TestCase):
    @override
    def setUp(self) -> None:
        _ = bpy.ops.wm.read_homefile(use_empty=True, use_factory_startup=True)


class RiversTest(unittest.TestCase):
    def test_water_runs_down_in_its_bed(self) -> None:
        for kind, sea in (("ALPINE", None), ("CANYON", None), ("COAST", 0.0)):
            with self.subTest(kind=kind):
                before = land(kind)
                copy = before.data.copy()
                hf, waters = rivers.carve(before, rivers=3, lakes=2, waterfalls=2, sea_level=sea, seed=1)
                np.testing.assert_array_equal(before.data, copy)
                self.assertGreaterEqual(len(waters.rivers), 1)
                for river in waters.rivers:
                    self.assertLessEqual(float(np.diff(river.course[:, 2]).max()), 1e-6, "a river never rises")
                    self.assertGreater(river.length, 40.0)
                    # The ground under its middle is under its surface.
                    bed = sampled(hf, river.course[2:-2])
                    self.assertGreater(float((bed < river.course[2:-2, 2]).mean()), 0.97)
                wet = waters.kind == rivers.RIVER
                self.assertTrue(wet.any())
                self.assertTrue(np.isfinite(waters.level[wet]).all())
                np.testing.assert_array_equal(waters.depth[waters.kind == rivers.DRY], 0.0)
                speed = np.linalg.norm(waters.flow[wet], axis=-1)
                self.assertGreater(float(np.median(speed)), 0.9)
                self.assertEqual((waters.kind == rivers.SEA).any(), sea is not None)

    def test_falls_drop_and_lakes_lie_level(self) -> None:
        hf, waters = rivers.carve(land("ALPINE"), rivers=3, lakes=3, waterfalls=2, seed=1)
        self.assertGreaterEqual(len(waters.falls), 1)
        for fall in waters.falls:
            self.assertGreater(fall.drop, 2.0)
            self.assertAlmostEqual(math.hypot(*fall.direction), 1.0, places=5)
            self.assertLess(math.dist(fall.top[:2], fall.foot[:2]), 1.5 * fall.drop + 4.0 * hf.cell_size)
            river = waters.rivers[fall.river]
            self.assertLess(float(np.linalg.norm(river.course[:, :2] - fall.top[:2], axis=1).min()), 3.0 * hf.cell_size)
        for lake in waters.lakes:
            x, y = lake.middle
            column = round(x / hf.cell_size + 0.5 * (hf.width - 1))
            row = round(y / hf.cell_size + 0.5 * (hf.height - 1))
            self.assertEqual(waters.kind[row, column], rivers.LAKE)
            self.assertAlmostEqual(float(waters.level[row, column]), lake.level, places=2)
            self.assertGreater(lake.deepest, 0.0)

    def test_same_seed_same_waters_and_none_asked_none_made(self) -> None:
        first, one = rivers.carve(land("HILLS"), seed=4)
        second, two = rivers.carve(land("HILLS"), seed=4)
        np.testing.assert_array_equal(first.data, second.data)
        np.testing.assert_array_equal(one.kind, two.kind)
        dry, none = rivers.carve(land("HILLS"), rivers=0, lakes=0, waterfalls=0)
        np.testing.assert_array_equal(dry.data, land("HILLS").data)
        self.assertEqual((len(none.rivers), len(none.lakes), len(none.falls)), (0, 0, 0))
        self.assertFalse(none.kind.any())

    def test_bad_arguments(self) -> None:
        with self.assertRaises(TypeError):
            _ = rivers.carve(land("HILLS").data)  # pyright: ignore[reportArgumentType]
        with self.assertRaisesRegex(ValueError, "rivers"):
            _ = rivers.carve(land("HILLS"), rivers=-1)
        with self.assertRaisesRegex(ValueError, "32 cells"):
            _ = rivers.carve(Heightfield(np.zeros((16, 40), dtype=np.float32)))


class BiomesTest(unittest.TestCase):
    def test_a_climate_lays_belts_by_height(self) -> None:
        hf = land("ALPINE")
        found = biomes.cover(hf, climate="BOREAL", seed=2)
        total = np.sum(list(found.weights.values()), axis=0)
        np.testing.assert_allclose(total, 1.0, atol=1e-4)
        order = np.argsort(hf.data, axis=None)
        low, high = order[:len(order) // 5], order[-len(order) // 20:]
        self.assertGreater(float(found.temperature.flat[low].mean()), float(found.temperature.flat[high].mean()) + 4.0)
        cold = sum(found.weights.get(name, np.zeros_like(hf.data)) for name in ("TUNDRA", "SNOW"))
        self.assertGreater(float(np.asarray(cold).flat[high].mean()), float(np.asarray(cold).flat[low].mean()) + 0.2)
        self.assertGreater(float(found.layers["SNOW"].flat[high].mean()), 0.2)
        self.assertEqual(found.colour.shape, (*hf.data.shape, 3))
        self.assertTrue(((found.colour >= 0.0) & (found.colour <= 1.0)).all())
        self.assertGreater(next(iter(biomes.cover(hf, climate="ARID").shares().values())), 0.3)
        self.assertIn(next(iter(biomes.cover(hf, climate="TROPICAL").shares())), ("JUNGLE", "SWAMP"))

    def test_named_biomes_share_evenly_and_regions_hold(self) -> None:
        hf = land("HILLS")
        names = ["BLOSSOM", "AUTUMN", "CRYSTAL", "MUSHROOM"]
        shares = biomes.cover(hf, biomes=names, seed=5).shares()
        self.assertEqual(set(shares), set(names))
        for name, share in shares.items():
            self.assertAlmostEqual(share, 0.25, delta=0.08, msg=name)
        painted = np.zeros(hf.data.shape, dtype=np.float32)
        painted[40:90, 40:90] = 1.0
        found = biomes.cover(hf, climate="TEMPERATE", regions={"DESERT": painted})
        self.assertGreater(float(found.weights["DESERT"][45:85, 45:85].min()), 0.99)
        self.assertLess(float(found.weights["DESERT"][120:, 120:].max()), 0.05)

    def test_a_biome_of_your_own(self) -> None:
        mine = {"MOON": biomes.Biome(-30.0, 0.0, ((0.3, 0.3, 0.3), (0.4, 0.4, 0.4)),
                                     plants=(biomes.Plant("BOULDER", 60, (0.5, 3.0)),))}
        hf = land("HILLS")
        found = biomes.cover(hf, table=mine, biomes=["MOON"])
        self.assertEqual(found.shares(), {"MOON": 1.0})
        placed = biomes.plant(hf, found)
        self.assertEqual([each.kind for each in placed], ["BOULDER"])

    def test_plants_stand_on_dry_ground_they_can_hold(self) -> None:
        hf, waters = rivers.carve(land("ALPINE"), seed=1)
        found = biomes.cover(hf, waters)
        blocked = np.zeros(hf.data.shape, dtype=np.bool_)
        blocked[100:140, 100:140] = True
        placed = biomes.plant(hf, found, waters, keep_clear=blocked, seed=1)
        self.assertGreater(len(placed), 5)
        for each in placed:
            column = np.rint(each.points[:, 0] / hf.cell_size + 0.5 * (hf.width - 1)).astype(int)
            row = np.rint(each.points[:, 1] / hf.cell_size + 0.5 * (hf.height - 1)).astype(int)
            # A point may stand half a cell into a wet one's corner, never out in it.
            self.assertLess(float((waters.kind[row, column] > 0).mean()), 0.03, each.kind)
            self.assertLess(float(blocked[row, column].mean()), 0.03, each.kind)
            np.testing.assert_allclose(each.points[:, 2], sampled(hf, each.points), atol=1e-3)
            np.testing.assert_allclose(np.linalg.norm(each.normals, axis=1), 1.0, atol=1e-6)
            self.assertEqual(len(each.heights), len(each.points))
        # Trees keep clear of one another, whatever their kinds: here 3.2 m apart at the least.
        trees = np.concatenate([each.points for each in placed if each.kind in ("PINE", "OAK", "BIRCH")])
        self.assertGreater(len(trees), 500)
        gaps = np.linalg.norm(trees[:, None, :2] - trees[None, :, :2], axis=-1) + np.eye(len(trees)) * 99
        self.assertGreaterEqual(float(gaps.min()), 3.199)

    def test_over_the_limit_the_small_ones_go_first(self) -> None:
        hf = land("HILLS")
        found = biomes.cover(hf, biomes=["FOREST"])
        everything = {each.kind: len(each.points) for each in biomes.plant(hf, found)}
        fewer = {each.kind: len(each.points) for each in biomes.plant(hf, found, most=9000)}
        self.assertLess(sum(fewer.values()), 9900)
        self.assertGreater(fewer["OAK"], 0.9 * everything["OAK"])
        self.assertLess(fewer["GRASS"], 0.8 * everything["GRASS"])
        self.assertEqual(biomes.plant(hf, found, density=0.0), [])

    def test_bad_arguments(self) -> None:
        hf = land("HILLS")
        wrong: list[tuple[dict[str, Any], str]] = [
            ({"climate": "MARS"}, "climate"), ({"biomes": ["OCEAN"]}, "unknown biome"), ({"biomes": []}, "list of names"),
            ({"biomes": "FOREST"}, "list of names"), ({"regions": {"DESERT": np.zeros((4, 4))}}, "shape"),
            ({"climate": (10.0, 3.0)}, "moisture")]
        for settings, message in wrong:
            with self.subTest(settings=str(settings)), self.assertRaisesRegex(ValueError, message):
                _ = biomes.cover(hf, **settings)
        with self.assertRaisesRegex(ValueError, "plant kind"):
            _ = biomes.Plant("TRIFFID", 1.0, (1.0, 2.0))
        with self.assertRaisesRegex(ValueError, "height"):
            _ = biomes.Plant("OAK", 1.0, (3.0, 2.0))


class PlantsTest(Clean):
    def test_every_kind_has_light_models_standing_on_the_origin(self) -> None:
        used = {plant.kind for biome in biomes.BIOMES.values() for plant in biome.plants}
        self.assertLessEqual(used, set(plants.KINDS))
        for kind, entry in plants.KINDS.items():
            with self.subTest(kind=kind):
                home = plants.models(kind)
                self.assertEqual(len(home.objects), entry.variants)
                for obj in home.objects:
                    mesh = obj.data
                    assert isinstance(mesh, bpy.types.Mesh)
                    self.assertLess(len(mesh.loop_triangles) or sum(len(p.vertices) - 2 for p in mesh.polygons), 2600)
                    co = np.empty(3 * len(mesh.vertices), dtype=np.float32)
                    mesh.vertices.foreach_get("co", co)
                    self.assertAlmostEqual(float(co[2::3].max()), entry.tall, places=2)
                    self.assertLess(abs(float(co[2::3].min())), 0.35 * entry.tall)
                    self.assertTrue(all(slot is not None for slot in mesh.materials))
                self.assertIs(plants.models(kind), home, "made once")

    def test_instances_stand_where_they_are_put(self) -> None:
        scene = bpy.context.scene
        assert scene is not None
        points = np.array(((0.0, 0.0, 1.0), (10.0, 5.0, 2.0), (-7.0, 3.0, 0.0)))
        up = np.tile((0.0, 0.0, 1.0), (3, 1))
        obj = plants.place("Cacti", "CACTUS", points, np.array((3.0, 6.0, 1.5)), up, scene.collection, seed=2)
        self.assertEqual(obj["agent_plants"]["count"], 3)
        layer = bpy.context.view_layer
        assert layer is not None
        layer.update()
        graph = bpy.context.evaluated_depsgraph_get()
        found = [(item.matrix_world.translation.to_tuple(), item.matrix_world.median_scale) for item in graph.object_instances
                 if item.is_instance]
        self.assertEqual(len(found), 3)
        for (at, scale), point, height in zip(sorted(found), points[np.argsort(points[:, 0])], (1.5, 3.0, 6.0), strict=True):
            self.assertLess(math.dist(at, point), 0.2)
            self.assertAlmostEqual(scale, height / 3.0, places=4)
        shown = [layer_object.name for layer_object in layer.objects]
        self.assertEqual(shown, ["Cacti"], "the models themselves are not in the scene's view")


class CaveTest(Clean):
    def test_a_cave_on_its_own(self) -> None:
        made = landscape.dig(size=30, chambers=3, tunnel=1.6, voxel=0.4, seed=2)
        cave = bpy.data.objects[made["cave"]]
        mesh = cave.data
        assert isinstance(mesh, bpy.types.Mesh)
        self.assertGreaterEqual(made["chambers"], 2)
        self.assertEqual(len(made["mouths"]), 1)
        self.assertGreater(made["length"], 10.0)
        self.assertGreater(len(mesh.polygons), 1000)
        # Seen from inside: from a chamber's middle every wall in the way faces the viewer.
        light = next(bpy.data.objects[name] for name in made["objects"] if "Light" in name)
        for way in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
            hit, _, normal, _ = cave.ray_cast(light.location, way)
            if hit:
                self.assertLess(sum(a * b for a, b in zip(normal, way, strict=True)), 0.0)
        again = landscape.dig(size=30, chambers=3, tunnel=1.6, voxel=0.4, seed=2, name="Again")
        self.assertEqual((made["faces"], made["length"]), (again["faces"], again["length"]))

    def test_nothing_is_left_of_a_cave_that_cannot_be(self) -> None:
        flat = Heightfield(np.zeros((65, 65), dtype=np.float32), 2.0)
        ground = terrain.to_mesh(flat)
        before = blocks()
        with self.assertRaisesRegex(ValueError, "hillside"):
            _ = landscape.dig(ground, flat)
        with self.assertRaises(ValueError):
            _ = landscape.dig(size=-3.0)
        with self.assertRaisesRegex(ValueError, "neither"):
            _ = landscape.dig(ground)
        self.assertEqual(blocks(), before)


class BuildTest(Clean):
    def test_a_whole_landscape(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            made = landscape.build("ALPINE", size=512, detail="LOW", rivers=3, lakes=1, waterfalls=1, caves=1, seed=3,
                                   density=0.4, export_dir=folder, sky=True)
            _ = json.dumps(made)
            files = {what: Path(path) for what, path in made["files"].items()}
            self.assertTrue(all(path.is_file() for path in files.values()))
            points = json.loads(files["plants"].read_text(encoding="utf-8"))
            self.assertEqual(points["count"], sum(made["plants"].values()))
            self.assertEqual(set(points["attributes"]["Kind"]), set(made["plants"]))
            manifest = json.loads(files["heightmap"].with_suffix(".json").read_text(encoding="utf-8"))
            weight = bpy.data.images.load(str(files["water"]))
            self.assertEqual(tuple(weight.size), (manifest["width"], manifest["height"]))
        home = bpy.data.collections[made["collection"]]
        self.assertEqual({obj.name for obj in home.all_objects}, set(made["objects"]))
        self.assertEqual(made["cells"], [257, 257])
        self.assertEqual(len(made["waterfalls"]), 1)
        self.assertEqual(len(made["caves"]), 1)
        self.assertAlmostEqual(sum(made["biomes"].values()), 1.0, delta=0.02)
        self.assertGreater(sum(made["plants"].values()), 500)
        ground = bpy.data.objects[made["terrain"]]
        mesh = ground.data
        assert isinstance(mesh, bpy.types.Mesh)
        self.assertIn("ground_colour", mesh.attributes)
        self.assertLess(len(mesh.polygons), 256 * 256, "the cave opened it")
        # The land read back is the land it was made of, closed over the cave's mouth.
        field = landscape.read(ground)
        self.assertEqual((field.width, field.height, field.cell_size), (257, 257, 2.0))
        co = np.empty(3 * len(mesh.vertices), dtype=np.float32)
        mesh.vertices.foreach_get("co", co)
        np.testing.assert_allclose(sampled(field, co.reshape(-1, 3).astype(np.float64)), co[2::3], atol=1e-3)
        self.assertAlmostEqual(field.height_range[1], made["relief"][1], places=3)
        # Another cave can be dug in it, by the MCP tool's entry point too.
        more = _mcp.landscape_cave(made["terrain"], {"size": 40, "chambers": 2, "seed": 9, "near": [0.0, 0.0]})
        self.assertEqual(len(more["mouths"]), 1)
        self.assertIsNotNone(bpy.context.scene.world)

    def test_replace_takes_the_old_one_and_leaves_what_others_added(self) -> None:
        settings: dict[str, Any] = {"size": 200, "detail": "LOW", "density": 0.3, "rivers": 1, "lakes": 0, "waterfalls": 0}
        first = _mcp.landscape_build("HILLS", {**settings, "climate": "TEMPERATE", "seed": 1})
        mine = bpy.data.objects.new("My House", None)
        bpy.data.collections["Landscape"].objects.link(mine)
        counts = {kind: len(names) for kind, names in blocks().items()}
        second = _mcp.landscape_build("HILLS", {**settings, "climate": "TEMPERATE", "seed": 1, "replace": True})
        self.assertEqual(second["objects"], first["objects"], "the names carry on")
        self.assertEqual({kind: len(names) for kind, names in blocks().items()}, counts, "nothing piles up")
        self.assertIn("My House", bpy.context.scene.collection.objects)
        # Another climate's plants take the place of the old one's.
        third = landscape.build("HILLS", climate="ARID", seed=1, replace=True, **settings)
        self.assertNotIn("Oak Models", bpy.data.collections)
        self.assertIn("CACTUS", third["plants"])
        # Kept apart without ``replace``.
        fourth = landscape.build("HILLS", seed=2, **settings)
        self.assertNotEqual(fourth["collection"], third["collection"])
        self.assertIn(third["terrain"], bpy.data.objects)
        _ = landscape.remove(fourth["collection"])
        self.assertIn(third["terrain"], bpy.data.objects)
        _ = landscape.remove("Landscape")
        left = blocks()
        self.assertEqual(left["objects"], {"My House"})
        self.assertEqual((left["meshes"], left["materials"], left["images"]), (set(), set(), set()))
        with self.assertRaisesRegex(ValueError, "no landscape"):
            _ = landscape.remove("Landscape")

    def test_an_error_leaves_the_file_as_it_was(self) -> None:
        before = blocks()
        wrong: list[tuple[dict[str, Any], str]] = [
            ({"detail": "EPIC"}, "detail"), ({"kind": "SWAMP"}, "kind"), ({"size": 1.0}, "size"), ({"climate": "MARS"}, "climate"),
            ({"caves": 99}, "caves"), ({"engine": "DOOM", "export_dir": "/x"}, "engine")]
        for settings, message in wrong:
            with self.subTest(settings=str(settings)), self.assertRaisesRegex(ValueError, message):
                given: dict[str, Any] = {"detail": "LOW", **settings}
                _ = landscape.build(**given)
        # A folder that cannot be made: found out with everything already in the file.
        with tempfile.NamedTemporaryFile() as file, self.assertRaises(OSError):
            _ = landscape.build(size=100, detail="LOW", density=0.2, export_dir=Path(file.name) / "sub")
        self.assertEqual(blocks(), before)

    def test_a_heightmap_of_your_own_and_a_flood(self) -> None:
        field = land("MOUNTAINS")
        made = landscape.make_land(field=field, erosion=0.0, crags=0.0, rivers=0, lakes=0, waterfalls=0, sea_level=20.0)
        np.testing.assert_array_equal(made.hf.data, field.data)
        self.assertTrue((made.waters.kind[field.data < 20.0] == rivers.SEA).all())
        tall = landscape.make_land("ISLANDS", size=300, cells=129, relief=80.0, erosion=0.0, crags=0.0, rivers=0, lakes=0)
        self.assertAlmostEqual(tall.hf.height_range[1], 80.0, places=2)
        self.assertEqual(tall.waters.sea_level, 0.0)


class PanelTest(Clean):
    def test_the_panel_builds_and_offers_what_there_is(self) -> None:
        _ = addon_utils.enable("agent_bridge")
        self.addCleanup(addon_utils.disable, "agent_bridge")
        from agent_bridge import landscape_panel as panel

        self.assertEqual({name for name, _, _ in panel._KINDS}, set(terrain.KINDS))
        self.assertEqual({name for name, _, _ in panel._CLIMATES}, set(biomes.CLIMATES))
        self.assertEqual({name for name, _, _ in panel._BIOMES}, set(biomes.BIOMES))
        self.assertEqual({name for name, _, _ in panel._DETAIL}, set(assemble.DETAIL))
        given = bpy.context.scene.agent_landscape
        given.kind, given.size, given.detail, given.density, given.caves = "HILLS", 200.0, "LOW", 0.3, 0
        given.choose, given.biomes = True, {"AUTUMN"}
        self.assertEqual(bpy.ops.agent_bridge.landscape(), {'FINISHED'})
        self.assertIn("Landscape Terrain", bpy.context.view_layer.objects)
        self.assertEqual(bpy.ops.agent_bridge.landscape(), {'FINISHED'})
        self.assertEqual([c.name for c in bpy.data.collections if "agent_landscape" in c], ["Landscape"])
        given.biomes = set()
        with self.assertRaisesRegex(RuntimeError, "Pick a biome"):
            _ = bpy.ops.agent_bridge.landscape()
        self.assertEqual(bpy.ops.agent_bridge.cave(size=20, chambers=2, tunnel=1.5), {'FINISHED'})
        self.assertIn("Cave", bpy.context.view_layer.objects)


if __name__ == "__main__":
    unittest.main()
