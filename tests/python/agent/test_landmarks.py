# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""Tests for agent.landmarks: landmarks that stand, ruins of them and of other buildings, and where they go in a land."""

import math
import unittest
from typing import Any, ClassVar, cast, override

import addon_utils
import bmesh
import bpy
import numpy as np
import numpy.typing as npt
from agent import create, landmarks, landscape, parts
from agent._things import THINGS
from agent.landmarks import _breaking, _masonry
from agent.landscape import plants

Floats = npt.NDArray[np.float64]


def data(name: str) -> bpy.types.Mesh:
    return cast(bpy.types.Mesh, bpy.data.objects[name].data)


def points(mesh: bpy.types.Mesh) -> Floats:
    co = np.empty(3 * len(mesh.vertices), dtype=np.float32)
    mesh.vertices.foreach_get("co", co)
    return co.reshape(-1, 3).astype(np.float64)


def area(mesh: bpy.types.Mesh) -> float:
    return sum(face.area for face in mesh.polygons)


def loose(mesh: bpy.types.Mesh) -> int:
    """How many edges do not have a face on both sides."""
    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        return sum(not edge.is_manifold for edge in bm.edges)
    finally:
        bm.free()


def hanging(mesh: bpy.types.Mesh) -> list[float]:
    """How high above the ground the lowest point is of each group of solids that touches no other."""
    held = _breaking._held_up(mesh, 0.0, np.random.default_rng(1))  # pyright: ignore[reportPrivateUsage]
    return points(mesh)[~held, 2].tolist()


def there() -> list[bpy.types.Object]:
    """The objects in the file but for the models that plants are copies of, which stay for the next ones."""
    models = bpy.data.collections.get(plants.MODELS)
    return [obj for obj in bpy.data.objects if models is None or models.all_objects.get(obj.name) != obj]


def ground() -> bpy.types.Mesh:
    return cast(bpy.types.Mesh, next(obj for obj in bpy.data.objects if "agent_field" in obj).data)


class Case(unittest.TestCase):
    @override
    def setUp(self) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)


class TestKinds(Case):
    def test_every_kind_stands_whole(self) -> None:
        for kind, entry in landmarks.KINDS.items():
            with self.subTest(kind=kind):
                made = landmarks.make(kind, at=(0, 0, 0))
                mesh, co = data(made["object"]), points(data(made["object"]))
                self.assertEqual(loose(mesh), 0)
                self.assertEqual(hanging(mesh), [])
                self.assertAlmostEqual(co[:, 2].max().item(), entry.tall, delta=0.1 * entry.tall + 0.3)
                self.assertLessEqual(np.hypot(co[:, 0], co[:, 1]).max().item(), entry.wide * 1.02 + 0.1)
                self.assertGreater(np.hypot(co[:, 0], co[:, 1]).max().item(), 0.8 * entry.wide)
                self.assertTrue(-1.0 <= co[:, 2].min().item() < 0.0, "it reaches a little into the ground")
                self.assertEqual(made["about"], [])
                used = {face.material_index for face in mesh.polygons}
                self.assertTrue(all(mesh.materials[slot] is not None for slot in used))
                self.assertLessEqual(set(parts.names(bpy.data.objects[made["object"]]).values()), set(_masonry.SLOTS))

    def test_turned_sized_and_named(self) -> None:
        made = landmarks.make("GATE", at=(5, 6, 7), turn=90, size=0.5, name="Old Gate")
        obj = bpy.data.objects["Old Gate"]
        self.assertEqual((made["object"], made["size"]), ("Old Gate", 0.5))
        self.assertEqual(obj.matrix_world.translation[:], (5.0, 6.0, 7.0))
        self.assertAlmostEqual(made["height"], 0.5 * landmarks.KINDS["GATE"].tall, delta=0.4)
        front = obj.matrix_world.to_3x3() @ cast(Any, type(obj.location)((0.0, -1.0, 0.0)))
        self.assertAlmostEqual(front.x, 1.0, places=5)

    def test_openings_are_open(self) -> None:
        # A walk through the middle of the gate and of the castle's gate meets nothing.
        for kind, start, far in (("GATE", (0.0, -20.0, 1.5), 40.0), ("AQUEDUCT", (4.0, -20.0, 1.5), 40.0)):
            made = landmarks.make(kind, at=(0, 0, 0))
            hit, *_ = bpy.data.objects[made["object"]].ray_cast(start, (0.0, 1.0, 0.0), distance=far)
            self.assertFalse(hit, kind)

    def test_refused(self) -> None:
        for call, says in ((lambda: landmarks.make("CASTEL"), "CASTLE"),
                           (lambda: landmarks.make("CASTLE", size=0), "size"),
                           (lambda: landmarks.make("CASTLE", ruin=2), "ruin"),
                           (lambda: landmarks.build("GATE", name=" "), "name")):
            with self.assertRaisesRegex(ValueError, says):
                _ = call()
        self.assertEqual((len(bpy.data.objects), len(bpy.data.meshes), len(bpy.data.collections)), (0, 0, 0))


class TestRuins(Case):
    def test_more_ruin_leaves_less(self) -> None:
        for kind in ("WATCHTOWER", "TEMPLE", "CHAPEL"):
            left = [area(data(landmarks.make(kind, at=(0, 0, 0), ruin=amount, seed=4)["object"]))
                    for amount in (0.0, 0.25, 0.5, 0.75, 1.0)]
            self.assertEqual(left, sorted(left, reverse=True), kind)
            self.assertLess(left[2], 0.9 * left[0], kind)
            self.assertLess(left[4], 0.5 * left[0], kind)
            self.assertGreater(left[4], 0.0, kind)

    def test_what_stands_is_closed_and_held(self) -> None:
        for kind in landmarks.KINDS:
            for amount in (0.3, 0.7):
                with self.subTest(kind=kind, amount=amount):
                    made = landmarks.make(kind, at=(0, 0, 0), ruin=amount, seed=2)
                    mesh = data(made["object"])
                    self.assertEqual(loose(mesh), 0)
                    self.assertEqual(hanging(mesh), [])
                    self.assertLessEqual(points(mesh)[:, 2].max().item(), landmarks.KINDS[kind].tall * 1.1 + 0.3)

    def test_stones_lie_on_the_ground_about_it(self) -> None:
        made = landmarks.make("CASTLE", at=(0, 0, 0), ruin=0.6)
        self.assertEqual(made["about"], ["Castle Rubble"])
        heap = data("Castle Rubble")
        co, wide = points(heap), landmarks.KINDS["CASTLE"].wide
        self.assertLess(np.hypot(co[:, 0], co[:, 1]).max().item(), wide + 12.0)
        solid = _masonry.solids_of(heap)
        slot = np.zeros(len(co), dtype=np.int64)
        for face in heap.polygons:
            slot[list(face.vertices)] = face.material_index
        low = np.array([co[solid == k, 2].min() for k in np.unique(solid[slot == 0])])
        self.assertGreater(len(low), 100)
        self.assertLess(np.quantile(low, 0.9).item(), 2.5, "in heaps, not in towers")
        self.assertLess(low.min().item(), 0.05)

    def test_timber_leaves_no_stones(self) -> None:
        made = landmarks.make("TORII", at=(0, 0, 0), ruin=0.6, seed=1)
        mesh = data(made["object"])
        broken = {parts.names(bpy.data.objects[made["object"]])[k] for k in parts.names(bpy.data.objects[made["object"]])}
        self.assertIn("paint", broken)
        stone = _masonry.SLOTS.index("stone")
        self.assertLess(max(mesh.vertices[v].co.z for face in mesh.polygons if face.material_index == stone
                            for v in face.vertices), 0.6,
                        "its broken posts are red wood, not stone")

    def test_overgrown(self) -> None:
        bare, green = (landmarks.make("WATCHTOWER", at=(0, 0, 0), ruin=0.4, overgrown=share, name=name)
                       for share, name in ((0.0, "Bare"), (0.8, "Green")))
        self.assertEqual(bare["about"], ["Bare Rubble"])
        self.assertLessEqual({"Green Rubble", "Green Ivy", "Green Grass", "Green Bush"}, set(green["about"]))
        leaves = points(data("Green Ivy"))
        tree = bpy.data.objects["Green"]
        near = [tree.closest_point_on_mesh(co) for co in leaves[::40].tolist()]
        far = [(found[1] - type(found[1])(co)).length for found, co in zip(near, leaves[::40].tolist(), strict=True)]
        self.assertLess(max(far), 1.6, "it grows on the walls")
        few = len(data(landmarks.make("WATCHTOWER", at=(0, 0, 0), ruin=0.4, overgrown=0.3,
                                      name="Few")["about"][1]).vertices)
        self.assertGreater(len(leaves), 2 * few)

    def test_the_same_numbers_make_the_same_ruin(self) -> None:
        one, two, other = (points(data(landmarks.make("CHAPEL", at=(0, 0, 0), ruin=0.5, seed=seed)["object"]))
                           for seed in (3, 3, 4))
        np.testing.assert_array_equal(one, two)
        self.assertFalse(one.shape == other.shape and np.allclose(one, other))

    def test_any_building_and_back(self) -> None:
        # Joined from what the building tools make, so not one of agent.create's own.
        made = create.make("BUILDING", {"style": "COTTAGE", "floors": 2}, at=(10, 0, 0))
        house = bpy.data.objects[made["object"]]
        del house[create.RECORD]
        whole, looks = house.data, [each.name for each in data(house.name).materials if each]
        before = points(data(house.name))
        for amount in (0.4, 0.7):
            fell = landmarks.ruin(house, amount, overgrown=0.5, seed=2)
            self.assertEqual(loose(data(house.name)), 0)
            self.assertIn(f"{house.name} Rubble", fell["about"])
            self.assertTrue(all(bpy.data.objects[name].parent == house for name in fell["about"]))
        again = landmarks.ruin(house.name, 0.0, overgrown=0.0)
        self.assertEqual((again["about"], house.data), ([], whole))
        np.testing.assert_array_equal(points(data(house.name)), before)
        self.assertEqual([each.name for each in data(house.name).materials if each], looks)
        self.assertNotIn(landmarks.WHOLE, house)
        self.assertEqual([obj.name for obj in there()], [house.name])

    def test_a_ruin_that_was_edited(self) -> None:
        bpy.ops.mesh.primitive_cube_add(size=8.0)
        cube, other = bpy.data.objects["Cube"], bpy.data.objects.new("Sign", None)
        bpy.context.collection.objects.link(other)
        other.parent = cube  # yours, so it stays
        _ = landmarks.ruin(cube, 0.5)
        data("Cube").vertices[0].co.x += 0.5
        with self.assertRaisesRegex(ValueError, "edited by hand"):
            _ = landmarks.ruin(cube, 0.7)
        with self.assertRaisesRegex(ValueError, "edited by hand"):
            _ = landmarks.ruin(cube, 0.0, overgrown=0.0)
        _ = landmarks.ruin(cube, 0.7, force=True)
        _ = landmarks.ruin(cube, 0.0, overgrown=0.0)
        self.assertEqual((len(data("Cube").vertices), [each.name for each in cube.children]), (8, ["Sign"]))
        self.assertIsNone(cube.get("agent_ruin_mark"))

    def test_by_the_settings_of_a_thing(self) -> None:
        name = create.make("BUILDING", {"style": "GOTHIC", "floors": 2}, at=(0, 0, 0))["object"]
        house = bpy.data.objects[name]
        full = area(data(name))
        fell = landmarks.ruin(house, 0.5, overgrown=0.3)
        self.assertEqual({key: create.settings(house)[key] for key in ("ruin", "overgrown", "floors")},
                         {"ruin": 0.5, "overgrown": 0.3, "floors": 2})
        self.assertIn(f"{name} Rubble", fell["about"])
        self.assertLess(area(data(name)), full)
        _ = create.change(house, {"floors": 3})
        self.assertEqual(create.settings(house)["ruin"], 0.5)
        with self.assertRaisesRegex(ValueError, "its own seed"):
            _ = landmarks.ruin(house, 0.5, seed=1)
        _ = landmarks.ruin(house, 0.0, overgrown=0.0)
        self.assertEqual((len(house.children), len(there())), (0, 1))
        _ = create.change(house, {"floors": 2})
        self.assertAlmostEqual(area(data(name)), full, places=2)

    def test_nothing_is_left_behind(self) -> None:
        name = create.make("LANDMARK", {"kind": "TEMPLE", "ruin": 0.5, "overgrown": 0.6}, at=(0, 0, 0))["object"]
        counts: list[tuple[int, int, int, int]] = []
        for amount in (0.3, 0.6, 0.3, 0.6, 0.3):
            _ = create.change(bpy.data.objects[name], {"ruin": amount})
            counts.append((len(bpy.data.objects), len(bpy.data.meshes), len(bpy.data.collections), len(bpy.data.scenes)))
        self.assertEqual(counts[-1], counts[-3])
        self.assertLess(sum("agent_landmark" in each for each in bpy.data.materials), 25)
        self.assertFalse([each.name for each in bpy.data.materials if each.name.startswith("agent_cut")])

    def test_refused(self) -> None:
        lamp = bpy.data.objects.new("Lamp", bpy.data.lights.new("Lamp", 'POINT'))
        bpy.context.collection.objects.link(lamp)
        with self.assertRaisesRegex(ValueError, "no object 'Nobody'"):
            _ = landmarks.ruin("Nobody")
        with self.assertRaisesRegex(TypeError, "mesh object"):
            _ = landmarks.ruin(lamp)
        bpy.ops.mesh.primitive_cube_add(size=4.0)
        with self.assertRaisesRegex(ValueError, "amount"):
            _ = landmarks.ruin("Cube", 1.5)
        bpy.ops.mesh.primitive_grid_add()
        with self.assertRaisesRegex(ValueError, "open edges"):
            _ = landmarks.ruin("Grid")


class TestThing(Case):
    def test_the_table_has_every_kind(self) -> None:
        kind = next(setting for setting in THINGS["LANDMARK"].settings if setting.key == "kind")
        self.assertEqual(kind.choices, tuple(landmarks.KINDS))

    def test_another_kind_where_it_stands(self) -> None:
        made = create.make("LANDMARK", {"kind": "OBELISK", "ruin": 0.5, "overgrown": 0.5}, at=(3, 4, 0))
        self.assertEqual(made["object"], "Obelisk")
        obj = bpy.data.objects["Obelisk"]
        obj.rotation_euler.z = 1.0
        bpy.context.view_layer.update()
        self.assertFalse(create.edited(obj))
        changed = create.change(obj, {"kind": "GATE"})
        self.assertEqual((changed["object"], obj.name), ("Gate", "Gate"))
        self.assertIn("Gate Rubble", [each.name for each in obj.children])
        self.assertAlmostEqual(obj.rotation_euler.z, 1.0)
        rubble = bpy.data.objects["Gate Rubble"]
        self.assertAlmostEqual((rubble.matrix_world.translation - obj.matrix_world.translation).length, 0.0, places=4)


class Land(unittest.TestCase):
    """A coast with a village, read again for each test."""

    file: ClassVar[str] = ""

    @classmethod
    @override
    def setUpClass(cls) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        _ = landscape.build("COAST", size=400, detail="LOW", villages=1, houses=5, roads=1, rivers=1, lakes=0, caves=0,
                            waterfalls=0,
                            seed=5, sky=False)
        cls.file = bpy.app.tempdir + "landmarks_land.blend"
        bpy.ops.wm.save_as_mainfile(filepath=cls.file)

    @override
    def setUp(self) -> None:
        bpy.ops.wm.open_mainfile(filepath=self.file)


class TestInALandscape(Land):
    def test_sites_suit_the_kind(self) -> None:
        low = points(ground())[:, 2].min().item()
        found = {kind: landmarks.sites(kind, 4)["sites"] for kind in landmarks.KINDS}
        for kind, places in found.items():
            self.assertTrue(places, kind)
            worth = [each["worth"] for each in places]
            self.assertEqual(worth, sorted(worth, reverse=True))
            for one in places:
                self.assertLessEqual(max(map(abs, one["at"])), 200.0 - landmarks.KINDS[kind].wide)
                self.assertGreater(one["height"], max(0.0, low), "not in the water")
            for a in range(len(places)):
                for b in range(a):
                    self.assertGreater(math.dist(places[a]["at"], places[b]["at"]), 2.0 * landmarks.KINDS[kind].wide)
        self.assertGreater(found["WATCHTOWER"][0]["height"], 3.0 * max(0.5, found["LIGHTHOUSE"][0]["height"]))
        roads = [obj for obj in bpy.data.collections["Landscape"].all_objects if "Road" in obj.name]
        self.assertTrue(roads)
        near = min(math.dist((obj.matrix_world @ v.co)[:2], found["OBELISK"][0]["at"]) for obj in roads
                   for v in data(obj.name).vertices)
        self.assertLess(near, 45.0)
        self.assertGreater(near, landmarks.KINDS["OBELISK"].wide)

    def test_place(self) -> None:
        before = points(ground())
        grown = {obj.name: len(data(obj.name).vertices) for obj in bpy.data.objects if "agent_plants" in obj}
        best = landmarks.sites("WATCHTOWER", 1)["sites"][0]
        made = landmarks.place("WATCHTOWER", ruin=0.4, overgrown=0.4)
        obj = bpy.data.objects[made["object"]]
        self.assertEqual(made["at"][:2], best["at"])
        self.assertIn(obj, bpy.data.collections["Landscape"].all_objects.values())
        self.assertAlmostEqual(obj.matrix_world.translation.z, made["at"][2], places=1)
        # The ground is level where it stands, and as it was farther off.
        after = points(ground())
        far = np.hypot(after[:, 0] - made["at"][0], after[:, 1] - made["at"][1])
        self.assertLess(np.abs(after[far < landmarks.KINDS["WATCHTOWER"].wide, 2] - made["at"][2]).max().item(), 0.05)
        np.testing.assert_array_equal(after[far > 30.0], before[far > 30.0])
        for name, count in grown.items():
            left = points(data(name))
            self.assertLessEqual(len(left), count)
            self.assertGreater(np.hypot(left[:, 0] - made["at"][0], left[:, 1] - made["at"][1]).min().item(), 4.5)
        self.assertEqual([each["what"] for each in landscape.layers()], ["LEVEL"])
        # The next is not beside it, and does not stand in it.
        second = landmarks.place("WATCHTOWER")
        self.assertGreater(math.dist(made["at"][:2], second["at"][:2]), 60.0)
        # Taking the layer away gives the ground back.
        _ = landscape.remove_layer(second["layer"])
        _ = landscape.remove_layer(made["layer"])
        np.testing.assert_array_equal(points(ground()), before)

    def test_places_that_are_taken(self) -> None:
        house = next(obj for obj in bpy.data.collections["Landscape"].all_objects if "House" in obj.name)
        before = len(bpy.data.objects)
        for at, says in ((house.location[:2], "house"), ((900, 0), "off the land"), ("here", "place")):
            with self.assertRaisesRegex(ValueError, says):
                _ = landmarks.place("OBELISK", at=cast(Any, at))
        with self.assertRaisesRegex(ValueError, "no place"):
            _ = landmarks.place("CASTLE", size=8)
        spot = landmarks.sites("OBELISK", 1)["sites"][0]["at"]
        _ = landscape.lock({"at": spot, "radius": 40}, name="Approved")
        with self.assertRaisesRegex(ValueError, "locked"):
            _ = landmarks.place("OBELISK", at=spot)
        self.assertGreater(math.dist(landmarks.sites("OBELISK", 1)["sites"][0]["at"], spot), 40.0)
        self.assertEqual((len(bpy.data.objects), landscape.layers()), (before, []))

    def test_a_landscape_that_was_moved(self) -> None:
        for obj in bpy.data.collections["Landscape"].all_objects:
            if obj.parent is None:
                obj.location.x += 1000.0
        bpy.context.view_layer.update()
        made = landmarks.place("OBELISK", at=landmarks.sites("OBELISK", 1)["sites"][0]["at"])
        self.assertAlmostEqual(bpy.data.objects[made["object"]].matrix_world.translation.x, made["at"][0] + 1000.0,
                               places=1)


class TestPanels(Land):
    @override
    def setUp(self) -> None:
        super().setUp()
        _ = addon_utils.enable("agent_bridge")
        self.addCleanup(addon_utils.disable, "agent_bridge")

    def test_every_kind_is_there(self) -> None:
        kinds = bpy.context.scene.agent_landmark.bl_rna.properties["kind"].enum_items.keys()
        self.assertEqual(kinds, list(landmarks.KINDS))

    def test_place_and_ruin(self) -> None:
        given, ops = bpy.context.scene.agent_landmark, cast(Any, bpy.ops).agent_bridge
        given.kind, given.ruin, given.where = "OBELISK", 0.3, "CURSOR"
        x, y = landmarks.sites("OBELISK", 1)["sites"][0]["at"]
        bpy.context.scene.cursor.location = (x, y, 500.0)
        self.assertEqual(ops.landmark(), {'FINISHED'})
        obj = cast(bpy.types.Object, bpy.context.object)
        self.assertEqual((obj.name, create.settings(obj)["ruin"]), ("Obelisk", 0.3))
        self.assertLess(math.dist(obj.matrix_world.translation[:2], (x, y)), 0.1)
        # The buttons of the Ruins panel, on it and on a house of the village.
        self.assertEqual(ops.ruin(amount=0.8, overgrown=0.9), {'FINISHED'})
        self.assertAlmostEqual(create.settings(obj)["ruin"], 0.8, places=5)
        house = next(each for each in bpy.data.collections["Landscape"].all_objects if "House" in each.name)
        bpy.context.view_layer.objects.active = house
        whole = area(data(house.name))
        self.assertEqual(ops.ruin(amount=0.6, overgrown=0.3), {'FINISHED'})
        self.assertLess(area(data(house.name)), whole)
        self.assertEqual(ops.ruin(amount=0.0, overgrown=0.0), {'FINISHED'})
        self.assertAlmostEqual(area(data(house.name)), whole, places=2)
        bpy.context.view_layer.objects.active = next(each for each in bpy.data.objects if "agent_field" in each)
        self.assertFalse(ops.ruin.poll())


if __name__ == "__main__":
    _ = unittest.main()
