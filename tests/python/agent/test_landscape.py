# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# pyright: reportPrivateUsage=false
# The add-on's operators and properties are not in the stubs:
# pyright: reportAttributeAccessIssue=false

"""
``agent.landscape``: rivers that run down, falls, lakes, biomes, plants, caves, roads and villages, painted
maps, seasons and hours, whole landscapes, changing them, their files for an engine, and the Landscape panel.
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
from agent.building import STYLES
from agent.landscape import (
    _make,
    assemble,
    biomes,
    painted,
    plants,
    rivers,
    roads,
    seasons,
    sky,
)
from agent.terrain import Heightfield
from agent.themes import THEMES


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
        # The second alpine land has a dip in the ground before a lake, the second canyon one within it.
        for kind, sea, seed in (("ALPINE", None, 3), ("ALPINE", None, 14), ("CANYON", None, 3), ("CANYON", None, 17),
                                ("COAST", 0.0, 3)):
            with self.subTest(kind=kind, seed=seed):
                before = land(kind, seed)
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

    def test_leaves_are_there_from_far_away(self) -> None:
        """
        From far, a renderer sees the leaves' picture made small: every pixel is leaves and gaps, and mostly gaps. With a
        limit at half, all of the wood would be cut away; as opaque as it is painted, as much is seen as there is.
        """
        models: list[Any] = list(plants.models("PINE").all_objects)
        picture = next(node for obj in models for material in obj.data.materials for node in material.node_tree.nodes
                       if node.bl_idname == "ShaderNodeTexImage")
        pixels = np.empty(len(picture.image.pixels), dtype=np.float32)
        picture.image.pixels.foreach_get(pixels)
        self.assertLess(pixels[3::4].mean(), 0.5)  # what the limit would be held against
        used = [link.to_node.bl_idname for link in picture.outputs["Alpha"].links]
        self.assertEqual(used, ["ShaderNodeMixShader"])

    def test_trees_have_bare_models_once_a_month_needs_them(self) -> None:
        oak, pine = plants.models("OAK"), plants.models("PINE")
        plants.undress(7.0)
        self.assertEqual(len(oak.objects), 3)
        plants.undress(1.0)
        plants.undress(1.0)
        self.assertEqual((len(oak.objects), len(pine.objects)), (9, 3), "made once, and only for what sheds")
        counts: list[int] = []
        for i in (0, 3, 6):
            mesh = oak.objects[f"Oak {i}"].data
            assert isinstance(mesh, bpy.types.Mesh)
            leaf: Any = mesh.attributes["leaf"]
            of = np.empty(len(mesh.vertices), dtype=np.int32)
            leaf.data.foreach_get("value", of)
            counts.append(int((of >= 0).sum()))
        self.assertLess(counts[1], 0.6 * counts[0])
        self.assertEqual(counts[2], 0)
        self.assertIs(plants.models("OAK"), oak)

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


class RoadsTest(unittest.TestCase):
    def test_roads_join_villages_on_land_made_level(self) -> None:
        hf, waters = rivers.carve(land("HILLS"), rivers=2, lakes=1, seed=3)
        after, ways = roads.settle(hf, waters, villages=2, roads=2, houses=10, seed=3)
        self.assertEqual(len(ways.villages), 2)
        self.assertGreater(sum(len(v.houses) for v in ways.villages), 6)
        edge = 0.5 * hf.extent[0]
        ends = np.array([p for road in ways.roads for p in (road.course[0][:2], road.course[-1][:2])])
        self.assertGreaterEqual(int((np.abs(ends).max(axis=1) > edge - 3.0).sum()), 2, "two roads leave the land")
        for road in ways.roads:
            run = np.linalg.norm(np.diff(road.course[:, :2], axis=0), axis=1)
            self.assertLess(float((np.abs(np.diff(road.course[:, 2])) / np.maximum(run, 1e-9)).max()), 0.45)
            dry = np.ones(len(road.course), dtype=np.bool_)
            for bridge in road.bridges:
                dry[max(0, bridge[0] - 1):bridge[1] + 2] = False
            self.assertLess(float(np.abs(sampled(after, road.course[dry]) - road.course[dry, 2]).max()), 0.8, "it lies on its bed")
        for village in ways.villages:
            for house in village.houses:
                spot = np.array([house.at[:2]])
                column, row = np.rint(spot[0] / hf.cell_size + 0.5 * (hf.width - 1)).astype(int)
                self.assertEqual(waters.kind[row, column], 0, "no house stands in water")
                self.assertLess(abs(float(sampled(after, spot)[0]) - house.at[2]), 0.3)
        same, again = roads.settle(hf, waters, villages=2, roads=2, houses=10, seed=3)
        np.testing.assert_array_equal(same.data, after.data)
        self.assertEqual([len(v.houses) for v in again.villages], [len(v.houses) for v in ways.villages])

    def test_none_asked_none_made_and_your_own_places(self) -> None:
        hf, waters = rivers.carve(land("HILLS"), rivers=0, lakes=0)
        same, none = roads.settle(hf, waters, villages=0, roads=0)
        self.assertIs(same, hf)
        self.assertEqual((none.roads, none.villages, bool(none.clear.any())), ((), (), False))
        _, ways = roads.settle(hf, waters, villages=0, roads=0, places=[(40.0, -30.0, 40.0)],
                               courses=[[(-200.0, -30.0), (200.0, -30.0)]])
        self.assertLess(math.dist(ways.villages[0].middle[:2], (40.0, -30.0)), 40.0)
        self.assertGreater(max(r.length for r in ways.roads), 180.0)


#: A coast with mountains behind it, a river from them through a lake to the sea, a wood, a road and a village.
PLAN: list[dict[str, Any]] = [
    {"what": "SEA", "area": [(-256, -256), (256, -256), (256, -150), (-256, -170)]},
    {"what": "MOUNTAINS", "at": (-110, 140), "radius": 95},
    {"what": "LAKE", "at": (70, 40), "radius": 32},
    {"what": "RIVER", "path": [(-60, 150), (70, 40), (90, -160)], "width": 9},
    {"what": "FOREST", "at": (-60, -40), "radius": 60},
    {"what": "ROAD", "path": [(-256, 0), (256, 20)], "width": 8},
    {"what": "VILLAGE", "at": (160, 10), "radius": 40},
]


class PaintedTest(Clean):
    def test_shapes_and_pictures_say_the_same(self) -> None:
        drawn = painted.draw(PLAN, 512)
        self.assertEqual(set(drawn.names()), {shape["what"] for shape in PLAN})
        self.assertTrue(drawn.holds("SEA")[2, 256], "south is the first row")
        self.assertTrue(drawn.holds("FOREST")[256 - 40, 256 - 60])
        pair = painted.images(drawn)
        back = painted.read(pair, 512)
        # Reading a painting rubs out the odd pixels a brush leaves.
        self.assertLess(int((back.land != drawn.land).sum() + (back.cover != drawn.cover).sum()), 20)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "map.png"
            pair[0].filepath_raw, pair[0].file_format = str(path), 'PNG'
            pair[0].save()
            count = len(bpy.data.images)
            self.assertEqual(set(painted.read(str(path), 512).names()), {"SEA", "MOUNTAINS", "LAKE", "RIVER"})
            self.assertEqual(len(bpy.data.images), count)
        more = painted.draw([{"what": "ERASE", "at": (-60, -40), "radius": 200}], 512, on=drawn)
        self.assertFalse(more.has("FOREST"))
        self.assertTrue(more.has("SEA", "FOREST"))

    def test_every_colour_is_its_own_and_every_biome_is_there(self) -> None:
        colours = np.array([mark.colour for mark in painted.LEGEND.values()])
        gaps = np.linalg.norm(colours[:, None] - colours[None], axis=2) + np.eye(len(colours))
        self.assertGreater(float(gaps.min()), 0.1)
        covers = {name for name, mark in painted.LEGEND.items() if mark.layer == "COVER"}
        self.assertEqual(covers - {"ROAD", "VILLAGE"}, set(biomes.BIOMES))

    def test_the_land_is_what_was_painted(self) -> None:
        made = landscape.make_land(painted=PLAN, size=512, cells=257, seed=1, houses=8)
        hf, waters = made.hf, made.waters

        def at(x: float, y: float) -> tuple[int, int]:
            return round(y / 2.0) + 128, round(x / 2.0) + 128

        self.assertLess(hf.data[at(0, -230)], -2.0)
        self.assertEqual(waters.kind[at(0, -230)], rivers.SEA)
        peak = np.unravel_index(int(np.argmax(hf.data)), hf.data.shape)
        self.assertLess(math.dist(((peak[1] - 128) * 2.0, (peak[0] - 128) * 2.0), (-110, 140)), 95.0)
        self.assertGreater(hf.height_range[1], 45.0)
        self.assertEqual((len(waters.lakes), waters.kind[at(70, 40)]), (1, rivers.LAKE))
        river = waters.rivers[0].course
        self.assertLess(math.dist(river[0][:2], (-60, 150)), 40.0, "it springs in the mountains")
        self.assertLess(river[-1][1], -120.0, "and ends at the sea")
        self.assertTrue((np.diff(river[:, 2]) <= 1e-4).all(), "running down all the way")
        self.assertEqual(len(made.ways.villages), 1)
        self.assertGreater(len(made.ways.villages[0].houses), 2)
        self.assertEqual(sum(len(road.bridges) for road in made.ways.roads), 1, "over the river")
        self.assertGreater(made.cover.weights["FOREST"][at(-60, -40)], 0.9)

    def test_what_no_map_can_be(self) -> None:
        wrong: list[tuple[Any, str]] = [
            ([{"what": "MOUNTAIN", "at": (0, 0)}], "MOUNTAINS"), ([{"what": "SEA"}], "has no place"),
            ([{"what": "SEA", "at": (0, 0), "width": -1, "size": 3}], "unknown key 'size'"),
            ([{"what": "RIVER", "path": [(0, 0)]}], "path must be 2 or more"),
            ("/no/such/picture.png", "no picture"), (3, "painted must be")]
        for source, message in wrong:
            with self.subTest(source=str(source)), self.assertRaisesRegex(ValueError, message):
                _ = painted.read(source, 512)
        with self.assertRaisesRegex(ValueError, "not both"):
            _ = landscape.make_land(painted=PLAN, field=land("HILLS"))


class SeasonTest(Clean):
    def test_the_sun_goes_round_and_the_scene_has_one(self) -> None:
        noon, evening, night = (landscape.daylight(hour) for hour in (12, 19, 24))
        self.assertGreater(noon["height"], evening["height"])
        self.assertLess(night["height"], 0.0)
        self.assertAlmostEqual(noon["bearing"], 180.0, delta=1.0)
        self.assertAlmostEqual(landscape.daylight(12, latitude=-45)["bearing"] % 360.0, 0.0, delta=1.0)
        self.assertEqual(sum(sky.RECORD in obj for obj in bpy.data.objects), 1)
        with self.assertRaises(ValueError):
            _ = landscape.daylight(25)

    def test_months_have_names(self) -> None:
        self.assertEqual(seasons.month_of("autumn"), seasons.SEASONS["AUTUMN"])
        self.assertEqual(seasons.month_of(13), 1.0)
        with self.assertRaisesRegex(ValueError, "WINTER"):
            _ = seasons.month_of("WINTR")
        with self.assertRaisesRegex(ValueError, "no landscape"):
            _ = landscape.season("WINTER")


class ChangeTest(Clean):
    def test_change_a_landscape(self) -> None:
        settings: dict[str, Any] = {"size": 200, "detail": "LOW", "density": 0.3, "rivers": 1, "lakes": 0, "waterfalls": 0}
        first = _mcp.landscape_build("HILLS", {**settings, "seed": 1, "hour": 10})
        self.assertIsNotNone(bpy.data.objects.get("Landscape Sun"))
        ground = bpy.data.objects[first["terrain"]]
        # The season and the hour change at once, in the land that is there.
        quick = _mcp.landscape_change(None, {"season": "WINTER", "hour": 9}, False, 40)
        self.assertEqual((quick["season"], quick["hour"]), (1.0, 9.0))
        self.assertEqual(bpy.data.objects[first["terrain"]], ground)
        self.assertEqual(seasons.now(), 1.0)
        tree = seasons.group()
        assert tree is not None
        assert tree.animation_data is not None
        self.assertIsNotNone(tree.animation_data.action)
        bare = bpy.data.collections.get("Oak Models")
        if bare is not None:
            self.assertEqual(len(bare.objects), 9)
        # Anything else builds it again in its place, the rest as it was.
        second = _mcp.landscape_change(first["terrain"], {"villages": 1, "houses": 5}, False, None)
        self.assertEqual(second["collection"], first["collection"])
        self.assertEqual(second["relief"][1], first["relief"][1])
        self.assertEqual(len(second["villages"]), 1)
        was = _mcp.landscape_change(None, {}, False, None)
        self.assertEqual((was["seed"], was["villages"], was["density"], was["hour"], was["season"]), (1, 1, 0.3, 9.0, 1.0))
        self.assertEqual(sum(sky.RECORD in obj for obj in bpy.data.objects), 1)
        wrong: list[tuple[dict[str, Any], str]] = [({"river": 3}, "rivers"), ({"climate": "MARS"}, "climate")]
        for bad, message in wrong:
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, message):
                _ = landscape.change(**bad)
        with self.assertRaisesRegex(ValueError, "keyframed"):
            _ = landscape.change(frame=3, seed=4)
        # Sculpting is not undone unasked.
        mesh = bpy.data.objects[second["terrain"]].data
        assert isinstance(mesh, bpy.types.Mesh)
        self.assertFalse(landscape.sculpted())
        mesh.vertices[100].co.z += 3.0
        self.assertTrue(landscape.sculpted())
        with self.assertRaisesRegex(ValueError, "discard_edits"):
            _ = landscape.change(seed=2)
        self.assertEqual(landscape.change(seed=2, discard_edits=True)["collection"], "Landscape")

    def test_a_painted_one_keeps_its_map(self) -> None:
        first = landscape.build(painted=PLAN, size=512, detail="LOW", density=0.1, houses=4)
        self.assertEqual(first["kind"], "PAINTED")
        home = bpy.data.collections[first["collection"]]
        land_map = home[assemble.MAPS[0]]
        self.assertTrue(land_map.packed_file)
        second = landscape.change(seed=3)
        self.assertEqual((second["kind"], len(second["lakes"]), len(second["villages"])), ("PAINTED", 1, 1))
        self.assertEqual(bpy.data.collections[second["collection"]][assemble.MAPS[0]], land_map)
        third = landscape.change(painted=[{"what": "MOUNTAINS", "at": (0, 0), "radius": 100}], rivers=0, lakes=0)
        self.assertEqual((third["lakes"], third["villages"], third["sea_level"]), ([], [], None))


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
        self.assertEqual({name for name, _, _ in panel._HOUSES}, {*STYLES, *THEMES})
        self.assertEqual((panel._RECORD, panel._SUN), (_make.LANDSCAPE, sky.RECORD))
        given = bpy.context.scene.agent_landscape
        given.kind, given.size, given.detail, given.density, given.caves = "HILLS", 200.0, "LOW", 0.3, 0
        given.choose, given.biomes = True, {"AUTUMN"}
        self.assertEqual(bpy.ops.agent_bridge.landscape(), {'FINISHED'})
        self.assertIn("Landscape Terrain", bpy.context.view_layer.objects)
        self.assertEqual(bpy.ops.agent_bridge.landscape(), {'FINISHED'})
        self.assertEqual([c.name for c in bpy.data.collections if "agent_landscape" in c], ["Landscape"])
        # What it was built from comes back into the panel; the month and the hour act at once.
        given.seed, given.density, given.month, given.hour = 7, 2.0, 1.0, 9.0
        self.assertEqual((seasons.now(), landscape.settings_of()["hour"]), (1.0, 9.0))
        self.assertEqual(bpy.ops.agent_bridge.landscape_settings(), {'FINISHED'})
        self.assertEqual((given.seed, round(given.density, 3), given.source, set(given.biomes)), (0, 0.3, "KIND", {"AUTUMN"}))
        self.assertEqual(bpy.ops.agent_bridge.landscape_key(), {'FINISHED'})
        given.biomes = set()
        with self.assertRaisesRegex(RuntimeError, "Pick a biome"):
            _ = bpy.ops.agent_bridge.landscape()
        self.assertEqual(bpy.ops.agent_bridge.cave(size=20, chambers=2, tunnel=1.5), {'FINISHED'})
        self.assertIn("Cave", bpy.context.view_layer.objects)

    def test_a_map_is_painted_and_built_from(self) -> None:
        _ = addon_utils.enable("agent_bridge")
        self.addCleanup(addon_utils.disable, "agent_bridge")
        given = bpy.context.scene.agent_landscape
        given.size, given.detail, given.density, given.caves = 200.0, "LOW", 0.1, 0
        given.source = 'MAP'
        with self.assertRaisesRegex(RuntimeError, "no map"):
            _ = bpy.ops.agent_bridge.landscape()
        self.assertEqual(bpy.ops.agent_bridge.landscape_map(), {'FINISHED'})
        self.assertEqual((bpy.context.mode, bpy.context.object), ('PAINT_TEXTURE', given.map_sheet))
        self.assertEqual(tuple(given.map_sheet.dimensions[:2]), (200.0, 200.0))
        drawn = painted.draw([{"what": "LAKE", "at": (0, 0), "radius": 30}], 200)
        lake = painted.images(drawn)[0]
        given.map_land.pixels.foreach_set(np.array(lake.pixels[:], dtype=np.float32))
        self.assertEqual(bpy.ops.agent_bridge.landscape(), {'FINISHED'}, "it puts the sheet away itself")
        self.assertEqual((bpy.context.mode, given.map_sheet), ('OBJECT', None))
        self.assertNotIn("Landscape Map", bpy.data.objects)
        home = bpy.data.collections["Landscape"]
        self.assertEqual(home["agent_map_land"], given.map_land)
        given.source = 'KIND'
        self.assertEqual(bpy.ops.agent_bridge.landscape_settings(), {'FINISHED'})
        self.assertEqual(given.source, 'MAP')


if __name__ == "__main__":
    unittest.main()
