# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""Tests for agent.geology: rock formations of every kind and stone, and where they go in a land."""

import math
import unittest
from typing import Any, ClassVar, cast, override
from unittest import mock

import addon_utils
import bmesh
import bpy
import numpy as np
import numpy.typing as npt
from agent import create, geology, landscape, parts
from agent.geology import siting
from agent.geology.build import build
from agent.landscape import plants
from agent.landscape.ground import COLOUR

Floats = npt.NDArray[np.float64]


def data(name: str) -> bpy.types.Mesh:
    return cast(bpy.types.Mesh, bpy.data.objects[name].data)


def points(mesh: bpy.types.Mesh) -> Floats:
    co = np.empty(3 * len(mesh.vertices), dtype=np.float32)
    mesh.vertices.foreach_get("co", co)
    return co.reshape(-1, 3).astype(np.float64)


def colours(mesh: bpy.types.Mesh) -> Floats:
    values = np.empty(4 * len(mesh.vertices), dtype=np.float32)
    layer: Any = mesh.color_attributes[COLOUR]
    layer.data.foreach_get("color", values)
    return values.reshape(-1, 4).astype(np.float64)


def upward(mesh: bpy.types.Mesh) -> npt.NDArray[np.bool_]:
    normals = np.empty(3 * len(mesh.vertices), dtype=np.float32)
    mesh.vertex_normals.foreach_get("vector", normals)
    return normals.reshape(-1, 3)[:, 2] > 0.85


def loose(mesh: bpy.types.Mesh) -> int:
    """How many edges do not have a face on both sides."""
    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        return sum(not edge.is_manifold for edge in bm.edges)
    finally:
        bm.free()


def volume(mesh: bpy.types.Mesh) -> float:
    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        return bm.calc_volume(signed=True)
    finally:
        bm.free()


def pieces_above(mesh: bpy.types.Mesh, height: float) -> list[Floats]:
    """The vertices of each piece that is left of a rock when all below a height is cut away."""
    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        left = {vertex for vertex in bm.verts if vertex.co.z > height}
        found: list[Floats] = []
        while left:
            piece = [left.pop()]
            for here in piece:
                near = {edge.other_vert(here) for edge in here.link_edges} & left
                left -= near
                piece += near
            found.append(np.array([vertex.co[:] for vertex in piece]))
        return found
    finally:
        bm.free()


def ground() -> bpy.types.Object:
    return next(obj for obj in bpy.data.objects if "agent_field" in obj)


def growing() -> dict[str, int]:
    """How many of each plant the landscape has."""
    return {obj.name: len(data(obj.name).vertices) for obj in bpy.data.objects if "agent_plants" in obj and obj.parent is None}


def blocks() -> dict[str, set[str]]:
    kinds = ("objects", "collections", "meshes", "materials")
    return {kind: {block.name for block in getattr(bpy.data, kind)} for kind in kinds}


class Case(unittest.TestCase):
    @override
    def setUp(self) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)


class TestRock(Case):
    def test_every_kind_is_whole(self) -> None:
        for kind, entry in geology.KINDS.items():
            with self.subTest(kind=kind):
                mesh = build(kind, detail=0.4, seed=4, grown=0.3)
                co = points(mesh)
                self.assertFalse(mesh.validate())
                self.assertEqual(loose(mesh), 0)
                self.assertGreater(volume(mesh), 0.0, "its faces look outward")
                self.assertTrue(np.isfinite(co).all())
                self.assertTrue(np.isfinite(colours(mesh)).all())
                self.assertLess(co[:, 2].min().item(), 0.0, "its foot is in the ground")
                self.assertGreater(co[:, 2].max().item(), 0.4 * entry.tall)
                self.assertLess(np.abs(co[:, 0]).max().item(), entry.wide + 1.0)
                self.assertLess(len(mesh.polygons), 60_000)

    def test_no_number_is_lost(self) -> None:
        # Noise pushed the distance from a formation's middle below 0, whose power is no number: black rocks.
        for kind in ("TOR", "PINNACLES", "HOGBACK", "MUSHROOM_ROCK"):
            for seed in range(4, 40, 12):
                self.assertTrue(np.isfinite(colours(build(kind, detail=0.2, seed=seed))).all(), f"{kind} {seed}")

    def test_an_arch_is_open_and_hoodoos_stand_apart(self) -> None:
        def through(obj: bpy.types.Object, x: float, z: float) -> bool:
            return not obj.ray_cast((x, -100.0, z), (0.0, 1.0, 0.0))[0]

        arch = bpy.data.objects[geology.make("ARCH", detail=0.5, seed=2)["object"]]
        across = np.linspace(-0.6, 0.6, 25) * geology.KINDS["ARCH"].wide
        open_low = [through(arch, float(x), 3.0) for x in across]
        self.assertGreater(sum(open_low), 4, "one can look, and go, through it")
        self.assertFalse(open_low[0] and not any(not o for o in open_low), "it stands on something")
        middle = [float(x) for x, o in zip(across, open_low, strict=True) if o]
        over = float(np.mean(middle))
        self.assertTrue(any(not through(arch, over, float(z)) for z in np.linspace(3.0, 14.0, 30)), "and there is rock over that")
        self.assertGreater(len(pieces_above(build("HOODOOS", detail=0.6, seed=2), 4.5)), 2)

    def test_an_arch_holds(self) -> None:
        # Half of the old ones were worn through at a leg, as the hole leaned out of the rock.
        for seed in range(0, 24, 3):
            spans = [piece for piece in pieces_above(build("ARCH", detail=0.35, weathered=1.0, seed=seed), 1.5)
                     if piece[:, 0].min() < -5.0 and piece[:, 0].max() > 5.0]
            self.assertEqual(len(spans), 1, f"seed {seed}: it stands on both feet")

    def test_the_same_seed_is_the_same_rock(self) -> None:
        one, same, other = (build("TOR", detail=0.3, seed=seed) for seed in (7, 7, 8))
        np.testing.assert_array_equal(points(one), points(same))
        np.testing.assert_array_equal(colours(one), colours(same))
        self.assertFalse(len(points(one)) == len(points(other)) and np.allclose(points(one), points(other)))

    def test_stone_weather_size_and_detail(self) -> None:
        def mean(stone: str | None) -> Floats:
            return colours(build("BUTTE", detail=0.2, stone=stone))[:, :3].mean(axis=0)

        red, chalk, basalt = mean(None), mean("CHALK"), mean("basalt")
        self.assertGreater(red[0], 1.8 * red[2])
        self.assertGreater(chalk.min().item(), 3.0 * basalt.max().item())
        fresh, old = (volume(build("HOODOOS", detail=0.4, weathered=w, seed=1)) for w in (0.0, 1.0))
        self.assertLess(old, 0.92 * fresh)
        small, large = (points(build("STACK", detail=0.3, size=size)) for size in (0.5, 2.0))
        self.assertAlmostEqual(np.ptp(large[:, 2]).item() / np.ptp(small[:, 2]).item(), 4.0, delta=1.0)
        self.assertGreater(len(build("STACK", detail=1.0).polygons), 1.7 * len(build("STACK", detail=0.5).polygons))

    def test_grown_over(self) -> None:
        bare, green = (build("MESA", detail=0.4, grown=grown) for grown in (0.0, 1.0))
        tops = upward(green) & (points(green)[:, 2] > 10.0)
        self.assertTrue((colours(green)[tops, 1] > colours(green)[tops, 0]).mean() > 0.9, "its top is green")
        self.assertTrue((colours(bare)[tops, 0] > colours(bare)[tops, 1]).all(), "and rock without")
        made = geology.make("MESA", detail=0.4, grown=1.0, size=0.4)
        obj = bpy.data.objects[made["object"]]
        kinds = sorted(child["agent_plants"]["kind"] for child in obj.children)
        self.assertEqual(kinds, ["BUSH", "FERN", "GRASS"])
        for child in obj.children:
            self.assertGreater(points(data(child.name))[:, 2].min().item(), 0.1 * made["height"])
        # They go when it is bare again.
        _ = create.change(obj, {"grown": 0.0})
        self.assertEqual(len(obj.children), 0)

    def test_made_turned_and_changed(self) -> None:
        made = geology.make("HOGBACK", at=(5, 6, 1), turn=90, detail=0.3, seed=3)
        obj = bpy.data.objects[made["object"]]
        self.assertEqual((obj.name, made["kind"], made["faces"]), ("Hogback", "HOGBACK", len(data("Hogback").polygons)))
        self.assertEqual(obj.location[:], (5.0, 6.0, 1.0))
        self.assertAlmostEqual(math.degrees(obj.rotation_euler.z), 90.0, places=4)
        self.assertAlmostEqual(made["height"], points(data("Hogback"))[:, 2].max().item(), places=1)
        self.assertEqual(list(parts.names(obj).values()), ["rock"])
        mine = bpy.data.materials.new("Mine")
        data("Hogback").materials[0] = mine
        self.assertEqual(create.settings(obj)["stone"], "AUTO")
        _ = create.change(obj, {"kind": "TOR", "weathered": 0.9})
        self.assertEqual((obj.name, obj.location[:]), ("Tor", (5.0, 6.0, 1.0)))
        self.assertEqual(data("Tor").materials[0], mine, "a material of one's own stays")

    def test_refused(self) -> None:
        before = blocks()
        with self.assertRaisesRegex(ValueError, "ARCH"):
            _ = geology.make("ARCHE")
        with self.assertRaisesRegex(ValueError, "stones: "):
            _ = geology.make("ARCH", stone="CHEESE")
        for wrong in ({"size": 0}, {"weathered": 1.2}, {"grown": -0.1}, {"detail": 9}, {"seed": -1}, {"turn": math.nan}):
            with self.assertRaises(ValueError, msg=str(wrong)):
                _ = geology.make("ARCH", **cast("dict[str, Any]", wrong))
        with self.assertRaises(TypeError):
            _ = geology.make("ARCH", size=cast(Any, "big"))
        self.assertEqual(blocks(), before)


class Land(unittest.TestCase):
    """A coast with a village, read again for each test."""

    file: ClassVar[str] = ""

    @classmethod
    @override
    def setUpClass(cls) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        _ = landscape.build("COAST", size=400, detail="LOW", villages=1, houses=5, roads=1, rivers=1, lakes=0, caves=0,
                            waterfalls=0, seed=5, sky=False)
        cls.file = bpy.app.tempdir + "geology_land.blend"
        bpy.ops.wm.save_as_mainfile(filepath=cls.file)

    @override
    def setUp(self) -> None:
        bpy.ops.wm.open_mainfile(filepath=self.file)

    def above(self, obj: bpy.types.Object, every: int = 1) -> Floats:
        """How far each vertex of a thing is over the ground, metres."""
        land = ground()
        frame = land.matrix_world.inverted() @ obj.matrix_world
        found: list[float] = []
        for vertex in list(data(obj.name).vertices)[::every]:
            at = frame @ vertex.co
            hit, there, *_ = land.ray_cast((at.x, at.y, 1000.0), (0.0, 0.0, -1.0))
            found.append(at.z - there.z if hit else 0.0)
        return np.array(found)


class TestInALandscape(Land):
    def test_sites_suit_the_kind(self) -> None:
        lay = points(data(ground().name))
        land = lay[lay[:, 2] > 0.0, 2]
        found = {kind: geology.sites(kind, 4, size=0.6)["sites"] for kind in geology.KINDS}
        for kind, places in found.items():
            if kind in ("MESA", "BUTTE"):  # too large for so small a land
                continue
            self.assertTrue(places, kind)
            worth = [each["worth"] for each in places]
            self.assertEqual(worth, sorted(worth, reverse=True))
            for one in places:
                self.assertLess(max(map(abs, one["at"])), 200.0 - 0.6 * geology.KINDS[kind].wide)
                self.assertEqual(one["height"] < 0.0, kind == "STACK", f"{kind} at {one}")
            for a in range(len(places)):
                for b in range(a):
                    self.assertGreater(math.dist(places[a]["at"], places[b]["at"]), 1.2 * geology.KINDS[kind].wide)
        for one in found["TOR"][:2]:  # higher than what is about it
            about = np.hypot(lay[:, 0] - one["at"][0], lay[:, 1] - one["at"][1]) < 50.0
            self.assertGreater(one["height"], np.percentile(lay[about, 2], 75).item())
        self.assertLess(found["PINNACLES"][0]["height"], np.percentile(land, 50).item())
        self.assertLess(found["COLUMNS"][0]["height"], np.percentile(land, 30).item())

    def test_place(self) -> None:
        land, before = data(ground().name), growing()
        lay, looked = points(land), colours(land)
        best = geology.sites("TOR", 1)["sites"][0]
        made = geology.place("TOR", detail=0.5, seed=2)
        obj = bpy.data.objects[made["object"]]
        self.assertEqual((made["at"][:2], made["why"]), (best["at"], "on a height"))
        self.assertIn(obj, bpy.data.collections["Landscape"].all_objects.values())
        for child in obj.children:
            self.assertIn(child, bpy.data.collections["Landscape"].all_objects.values())
        # The ground is as it was, and the rock goes into it all round, not far.
        np.testing.assert_array_equal(points(land), lay)
        np.testing.assert_array_equal(colours(land), looked)
        above = self.above(obj)
        self.assertGreater(above.max().item(), 3.0)
        self.assertLess(above.min().item(), -0.1)
        self.assertGreater(above.min().item(), -2.5)
        # Only what stood in it is gone.
        after = growing()
        self.assertEqual(sum(before.values()) - sum(after.values()), made["cleared"])
        for name in after:
            left = points(data(name))[:, :2] - made["at"][:2]
            self.assertGreater(np.hypot(left[:, 0], left[:, 1]).min().item(), 2.0, name)
        # At its foot it has the ground's colour.
        looks, foot = colours(data(obj.name))[:, :3], np.abs(above) < 0.1
        column = np.abs(lay[:, :2] - made["at"][:2]).max(axis=1) < 8.0
        near, high = looks[foot].mean(axis=0), looks[above > 2.0].mean(axis=0)
        under = looked[column, :3].mean(axis=0)
        self.assertLess(np.linalg.norm(near - under).item(), np.linalg.norm(high - under).item())
        # The next one stands beside it, not in it.
        second = geology.place("TOR", detail=0.3)
        self.assertGreater(math.dist(made["at"][:2], second["at"][:2]), geology.KINDS["TOR"].wide)

    def test_a_stack_stands_in_the_sea(self) -> None:
        made = geology.place("STACK", detail=0.3, seed=1)
        obj = bpy.data.objects[made["object"]]
        above = self.above(obj, 5)
        self.assertLess(above.min().item(), 0.0, "it reaches the sea's floor")
        self.assertGreater(obj.matrix_world.translation.z + made["height"], 8.0)

    def test_on_a_steep_slope_none_of_it_hangs_out(self) -> None:
        lay = points(data(ground().name))
        side = math.isqrt(len(lay))
        south, east = np.gradient(lay[:, 2].reshape(side, side), 400.0 / (side - 1))
        steep = np.hypot(south, east) * (lay[:, 2].reshape(side, side) > 4.0)
        steep[:12], steep[-12:], steep[:, :12], steep[:, -12:] = 0.0, 0.0, 0.0, 0.0
        for kind, size in (("TOR", 1.5), ("HOODOOS", 1.0), ("COLUMNS", 0.8), ("BUTTE", 0.25)):
            free = np.argsort(-steep.ravel())
            for index in free[::7]:  # the steepest that is not taken
                try:
                    made = geology.place(kind, at=lay[index, :2].tolist(), size=size, detail=0.4)
                except ValueError:
                    continue
                break
            else:
                self.fail("no steep place is free")
            obj = bpy.data.objects[made["object"]]
            # Whatever of its underside shows is an overhang of the rock, with more rock under it farther in.
            mesh, land = data(obj.name), ground()
            lowest: dict[tuple[int, int], float] = {}
            for vertex in mesh.vertices:
                at = obj.matrix_world @ vertex.co
                cell = (round(vertex.co.x / 0.8), round(vertex.co.y / 0.8))
                hit, there, *_ = land.ray_cast((at.x, at.y, 1000.0), (0.0, 0.0, -1.0))
                lowest[cell] = min(lowest.get(cell, np.inf), at.z - there.z if hit else 0.0)
            if kind == "COLUMNS":  # those behind others end where they are hidden: only the outer ones show
                lowest = {(a, b): low for (a, b), low in lowest.items()
                          if not {(a - 1, b), (a + 1, b), (a, b - 1), (a, b + 1)} <= lowest.keys()}
            hanging = sum(low > 0.3 for low in lowest.values()) / len(lowest)
            self.assertLess(hanging, 0.12, f"{kind} at {made['at']}")

    def test_changed_and_moved(self) -> None:
        made = geology.place("ARCH", detail=0.4)
        obj = bpy.data.objects[made["object"]]
        # Its settings change where it stands, and its foot still follows the ground.
        _ = create.change(obj, {"weathered": 0.9, "size": 0.8})
        self.assertLess(self.above(obj, 3).min().item(), -0.05)
        self.assertGreater(self.above(obj, 3).min().item(), -3.0)
        # Moved, it hangs over the ground or is in it until it is settled.
        x, y = geology.sites("MUSHROOM_ROCK", 1)["sites"][0]["at"]
        obj.location = (x, y, 90.0)
        bpy.context.view_layer.update()
        self.assertGreater(self.above(obj, 3).min().item(), 20.0)
        before = sum(growing().values())
        settled = geology.settle(obj)
        self.assertEqual((settled["object"], settled["at"][:2]), (obj.name, [x, y]))
        self.assertLess(self.above(obj, 3).min().item(), 0.0)
        self.assertGreater(self.above(obj, 3).min().item(), -3.0)
        self.assertEqual(before - sum(growing().values()), settled["cleared"])
        # One made by itself takes root where it is set.
        lone = bpy.data.objects[geology.make("TOR", at=(-x, y, 0), detail=0.3)["object"]]
        _ = geology.settle(lone)
        self.assertIn(lone, bpy.data.collections["Landscape"].all_objects.values())
        lone.location.x = 5000.0
        with self.assertRaisesRegex(ValueError, "no landscape"):
            _ = geology.settle(lone)
        with self.assertRaisesRegex(ValueError, "no rock formation"):
            _ = geology.settle(ground())
        with self.assertRaises(TypeError):
            _ = geology.settle(cast(Any, "Tor"))

    def test_places_that_are_taken(self) -> None:
        house = next(obj for obj in bpy.data.collections["Landscape"].all_objects if "House" in obj.name)
        before, grown = blocks(), growing()
        for at, says in ((house.location[:2], "house"), ((900, 0), "off the land"), ("here", "place")):
            with self.assertRaisesRegex(ValueError, says):
                _ = geology.place("TOR", at=cast(Any, at))
        with self.assertRaisesRegex(ValueError, "no place"):
            _ = geology.place("MESA", size=8)
        with self.assertRaisesRegex(ValueError, "no landscape named"):
            _ = geology.place("TOR", "Nowhere")
        self.assertEqual((blocks(), growing()), (before, grown))
        spot = geology.sites("TOR", 1)["sites"][0]["at"]
        _ = landscape.lock({"at": spot, "radius": 40}, name="Approved")
        with self.assertRaisesRegex(ValueError, "locked"):
            _ = geology.place("TOR", at=spot)
        self.assertGreater(math.dist(geology.sites("TOR", 1)["sites"][0]["at"], spot), 40.0)

    def test_the_land_is_made_anew_round_it(self) -> None:
        made = geology.place("TOR", detail=0.3)
        obj, land = bpy.data.objects[made["object"]], ground()
        before, rock = points(data(land.name)), points(data(obj.name))
        area = {"at": made["at"][:2], "radius": 60.0}
        _ = landscape.regenerate(["LAND", "PLANTS"], area, seed=9)
        after = points(data(land.name))
        away = np.hypot(before[:, 0] - made["at"][0], before[:, 1] - made["at"][1])
        np.testing.assert_array_equal(after[away < 3.0], before[away < 3.0])
        self.assertGreater(np.abs(after[away < 60.0, 2] - before[away < 60.0, 2]).max().item(), 0.5)
        np.testing.assert_array_equal(points(data(obj.name)), rock)
        for name in growing():
            left = points(data(name))[:, :2] - made["at"][:2]
            # A kind of which there were few may have none left.
            self.assertFalse((np.hypot(left[:, 0], left[:, 1]) <= 2.0).any(), f"{name} grows in the rock")
        _ = landscape.layer("Hill", "RAISE", area, height=6.0)
        np.testing.assert_array_equal(points(data(land.name))[away < 3.0], before[away < 3.0])

    def test_fill(self) -> None:
        before = sum(growing().values())
        made = geology.fill(count=5, detail=0.3, seed=1)
        self.assertEqual(len(made["formations"]), 5)
        kinds = {each["kind"] for each in made["formations"]}
        self.assertGreaterEqual(len(kinds), 3)
        self.assertLessEqual(kinds, {"STACK", "COLUMNS", "TOR", "HOGBACK"}, "what a mild coast has")
        self.assertEqual(before - sum(growing().values()), sum(each["cleared"] for each in made["formations"]))
        # None stands in another.
        for a in made["formations"]:
            for b in made["formations"]:
                if a is not b:
                    self.assertGreater(math.dist(a["at"][:2], b["at"][:2]), 4.0)
        only = geology.fill(count=2, kinds=["ARCH"], size=0.5, detail=0.2)
        self.assertEqual({each["kind"] for each in only["formations"]}, {"ARCH"})

    def test_fill_is_all_or_nothing(self) -> None:
        before, grown = blocks(), growing()
        real: Any = siting._put  # pyright: ignore[reportPrivateUsage]
        calls: list[int] = []

        def fails(*args: Any) -> dict[str, Any]:
            calls.append(len(args))
            if len(calls) == 3:
                raise MemoryError("no more")
            return real(*args)

        with mock.patch.object(siting, "_put", fails), self.assertRaises(MemoryError):
            _ = geology.fill(count=4, detail=0.2)
        self.assertEqual(growing(), grown)
        # The models that plants are copies of stay for the next ones.
        kept = {obj.name for home in bpy.data.collections if home.name == plants.MODELS for obj in home.all_objects}
        self.assertEqual(blocks()["objects"] - kept, before["objects"] - kept)
        with self.assertRaisesRegex(ValueError, "at least one"):
            _ = geology.fill(kinds=[])
        _ = landscape.build("HILLS", size=200, detail="LOW", rivers=0, lakes=0, most_plants=200, name="Dry", at=(2000, 0, 0))
        with self.assertRaisesRegex(ValueError, "no place for any"):
            _ = geology.fill("Dry", kinds=["STACK"])

    def test_a_landscape_that_was_moved(self) -> None:
        for obj in bpy.data.collections["Landscape"].all_objects:
            if obj.parent is None:
                obj.location.x += 1000.0
        bpy.context.view_layer.update()
        made = geology.place("TOR", detail=0.3)
        obj = bpy.data.objects[made["object"]]
        self.assertAlmostEqual(obj.matrix_world.translation.x, made["at"][0] + 1000.0, places=1)
        self.assertLess(self.above(obj, 3).min().item(), 0.0)


class TestPanel(Land):
    @override
    def setUp(self) -> None:
        super().setUp()
        _ = addon_utils.enable("agent_bridge")
        self.addCleanup(addon_utils.disable, "agent_bridge")

    def test_place_and_fit(self) -> None:
        given, ops = bpy.context.scene.agent_formation, cast(Any, bpy.ops).agent_bridge
        self.assertEqual(given.bl_rna.properties["kind"].enum_items.keys(), ["FITTING", *geology.KINDS])
        x, y = geology.sites("MUSHROOM_ROCK", 1)["sites"][0]["at"]
        bpy.context.scene.cursor.location = (x, y, 500.0)
        given.kind, given.where = "MUSHROOM_ROCK", "CURSOR"
        self.assertEqual(ops.formations(), {'FINISHED'})
        obj = cast(bpy.types.Object, bpy.context.object)
        self.assertEqual(create.settings(obj)["kind"], "MUSHROOM_ROCK")
        self.assertLess(math.dist(obj.matrix_world.translation[:2], (x, y)), 0.1)
        obj.location.z += 30.0
        self.assertEqual(ops.settle_formation(), {'FINISHED'})
        self.assertLess(self.above(obj, 5).min().item(), 0.0)
        given.kind, given.count = "FITTING", 2
        bpy.context.view_layer.objects.active = ground()
        self.assertFalse(ops.settle_formation.poll())
        self.assertEqual(ops.formations(), {'FINISHED'})
        self.assertEqual(len(bpy.context.selected_objects), 2)


if __name__ == "__main__":
    unittest.main()
