# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""``agent.contact``: what floats, intersects, nearly touches and flickers, and setting things down."""

import math
import time
import unittest
from collections.abc import Sequence
from typing import Any, override

import agent
import bpy
import numpy as np
from mathutils import Matrix


def box(name: str, size: Sequence[float], location: Sequence[float], rotation: Sequence[float] = (0.0, 0.0, 0.0)
        ) -> bpy.types.Object:
    _ = bpy.ops.mesh.primitive_cube_add(size=1.0, location=location, rotation=rotation)
    obj = bpy.context.active_object
    assert obj is not None
    obj.name = name
    obj.scale = size
    bpy.context.view_layer.update()
    return obj


def ball(name: str, radius: float, location: Sequence[float], segments: int = 64) -> bpy.types.Object:
    _ = bpy.ops.mesh.primitive_uv_sphere_add(segments=segments, ring_count=segments // 2, radius=radius, location=location)
    obj = bpy.context.active_object
    assert obj is not None
    obj.name = name
    return obj


def plane(size: float = 10.0) -> bpy.types.Object:
    _ = bpy.ops.mesh.primitive_plane_add(size=size)
    obj = bpy.context.active_object
    assert obj is not None
    obj.name = "Floor"
    return obj


def lowest(obj: bpy.types.Object) -> float:
    bpy.context.view_layer.update()
    return float(agent.snapshot.bounds([obj])[0][2])


class ContactTest(unittest.TestCase):
    @override
    def setUp(self) -> None:
        _ = bpy.ops.wm.read_factory_settings(use_empty=True)

    def relation(self, a: str, b: str, **options: Any) -> dict[str, Any]:
        found = [c for c in agent.contact.report(**options)["contacts"] if {c["a"], c["b"]} == {a, b}]
        self.assertEqual(len(found), 1, f"{a} and {b} are listed once")
        return dict(found[0])

    def test_touching_and_near(self) -> None:
        _ = box("Table", (2, 2, 1), (0, 0, 0.5))
        cup = box("Cup", (0.2, 0.2, 0.2), (0, 0, 1.1))
        self.assertEqual(self.relation("Cup", "Table")["relation"], "TOUCHING")
        report = agent.contact.report()
        self.assertEqual((report["floating"], report["z_fighting"]), ([], []))
        cup.location.z += 0.002
        near = self.relation("Cup", "Table")
        self.assertEqual(near["relation"], "NEAR")
        self.assertAlmostEqual(near["gap"], 0.002, places=5)
        self.assertAlmostEqual(near["at"][2], 1.001, places=4)
        self.assertEqual(agent.contact.report(reach=0.001)["contacts"], [])
        self.assertEqual(self.relation("Cup", "Table", tolerance=0.003)["relation"], "TOUCHING")

    def test_intersecting_depth(self) -> None:
        _ = box("Table", (2, 2, 1), (0, 0, 0.5))
        _ = box("Cup", (0.2, 0.2, 0.2), (0, 0, 1.07))
        found = self.relation("Cup", "Table")
        self.assertEqual(found["relation"], "INTERSECTING")
        self.assertAlmostEqual(found["depth"], 0.03, places=5)
        self.assertEqual(found["gap"], 0.0)

    def test_crossed_beams_have_no_vertex_near_each_other(self) -> None:
        _ = box("Low", (4, 0.2, 0.2), (0, 0, 0))
        high = box("High", (0.2, 4, 0.2), (0, 0, 0.2))
        self.assertEqual(self.relation("High", "Low")["relation"], "TOUCHING")
        high.location.z = 0.21
        self.assertAlmostEqual(self.relation("High", "Low")["gap"], 0.01, places=5)
        high.location.z = 0.12
        found = self.relation("High", "Low")
        self.assertEqual(found["relation"], "INTERSECTING")
        self.assertGreater(found["depth"], 0.02)
        self.assertLessEqual(found["depth"], 0.1 + 1e-5)

    def test_edges_across_each_other(self) -> None:
        # The nearest points are on two edges, at an angle to each other.
        _ = box("Low", (2, 1, 1), (0, 0, 0), (math.pi / 4, 0, 0))
        _ = box("High", (1, 2, 1), (0, 0, math.sqrt(2.0) + 0.013), (0, math.pi / 4, 0))
        self.assertAlmostEqual(self.relation("High", "Low", reach=0.05)["gap"], 0.013, places=5)

    def test_inside(self) -> None:
        _ = ball("Shell", 1.0, (0, 0, 0))
        _ = ball("Pea", 0.1, (0.2, 0, 0))
        found = self.relation("Pea", "Shell")
        self.assertEqual((found["a"], found["b"], found["relation"]), ("Pea", "Shell", "INSIDE"))
        self.assertAlmostEqual(found["depth"], 0.9, delta=0.02)

    def test_open_surfaces(self) -> None:
        floor = plane()
        crate = box("Crate", (1, 1, 1), (0, 0, 0.5))
        self.assertEqual(self.relation("Crate", "Floor")["relation"], "TOUCHING")
        for flip in (False, True):  # Which way the floor faces does not matter.
            crate.location.z = 0.45
            found = self.relation("Crate", "Floor")
            self.assertEqual((found["relation"], round(found["depth"], 5)), ("INTERSECTING", 0.05), f"flipped {flip}")
            assert isinstance(floor.data, bpy.types.Mesh)
            floor.data.flip_normals()

    def test_floating(self) -> None:
        _ = plane()
        _ = box("Table", (1, 1, 1), (0, 0, 0.5))
        _ = box("Cup", (0.2, 0.2, 0.2), (0, 0, 1.4))
        _ = box("Handle", (0.1, 0.05, 0.1), (0.15, 0, 1.4))
        _ = box("Lamp", (0.2, 0.2, 0.2), (3, 0, 2.0))
        _ = box("Kite", (0.2, 0.2, 0.2), (30, 0, 2.0))
        report = agent.contact.report()
        found = {tuple(entry["objects"]): (entry["above"], entry["gap"]) for entry in report["floating"]}
        self.assertEqual(set(found), {("Cup", "Handle"), ("Lamp",), ("Kite",)}, "the cup and handle hold each other")
        self.assertEqual(found[("Cup", "Handle")][0], "Table")
        self.assertAlmostEqual(found[("Cup", "Handle")][1], 0.3, places=5)
        self.assertEqual(found[("Lamp",)][0], "Floor")
        self.assertEqual(found[("Kite",)][0], "GROUND", "past the floor's edge")
        only = agent.contact.report("Handle")
        self.assertEqual((only["objects"], [entry["objects"] for entry in only["floating"]]), (1, [["Cup", "Handle"]]))
        self.assertEqual({(c["a"], c["b"]) for c in only["contacts"]}, {("Cup", "Handle")})
        self.assertEqual(len(agent.contact.report(ground=-1.0)["floating"]), 4, "all of it is above a lower ground")

    def test_z_fighting(self) -> None:
        _ = box("Wall", (2, 1, 1), (0, 0, 0))
        panel = box("Panel", (0.5, 0.2, 0.5), (0, -0.4, 0))
        report = agent.contact.report()
        self.assertEqual([(entry["a"], entry["b"]) for entry in report["z_fighting"]], [("Panel", "Wall")])
        self.assertAlmostEqual(report["z_fighting"][0]["area"], 0.25, places=4)
        self.assertAlmostEqual(report["z_fighting"][0]["at"][1], -0.5, places=4)
        panel.location.y = -0.6  # Back to back: its hidden back lies on the wall.
        self.assertEqual(agent.contact.report()["z_fighting"], [])

    def test_a_copy_in_the_same_place(self) -> None:
        for name in ("Post", "Post copy"):
            _ = box(name, (0.2, 0.4, 1), (0, 0, 0))
        found = self.relation("Post", "Post copy")
        self.assertEqual(found["relation"], "INTERSECTING")
        self.assertAlmostEqual(found["depth"], 0.1, places=4)
        self.assertAlmostEqual(agent.contact.report()["z_fighting"][0]["area"], 2 * (0.08 + 0.2 + 0.4), places=4)

    def test_far_from_the_origin(self) -> None:
        _ = box("Table", (2, 2, 1), (5000, -3000, 0.5))
        _ = box("Cup", (0.2, 0.2, 0.2), (5000, -3000, 1.102))
        self.assertAlmostEqual(self.relation("Cup", "Table")["gap"], 0.002, delta=5e-4)

    def test_modifiers_mirrors_and_instances_count(self) -> None:
        _ = box("Post", (0.2, 0.2, 1), (0, 0, 0))
        far = box("Arrayed", (0.2, 0.2, 1), (1.0, 0, 0))
        mirror = far.modifiers.new("Mirror", 'MIRROR')
        assert isinstance(mirror, bpy.types.MirrorModifier)
        mirror.mirror_object = bpy.data.objects["Post"]
        mirrored = box("Mirrored", (-0.2, 0.2, 1), (0.15, 0, 0))
        self.assertEqual(self.relation("Mirrored", "Post")["relation"], "INTERSECTING")
        mirrored.location.x = -1.0
        bpy.context.view_layer.update()
        self.assertEqual(self.relation("Arrayed", "Mirrored")["relation"], "INTERSECTING")

        group = bpy.data.collections.new("Kit")
        stone = box("Stone", (0.2, 0.2, 0.2), (0, 0, 0))
        for held in stone.users_collection:
            held.objects.unlink(stone)
        group.objects.link(stone)
        empty = bpy.data.objects.new("Placed", None)
        empty.instance_type, empty.instance_collection = 'COLLECTION', group
        empty.location = (0, 0.2, 0)
        bpy.context.scene.collection.objects.link(empty)
        bpy.context.view_layer.update()
        self.assertEqual(self.relation("Placed", "Post")["relation"], "TOUCHING")

    def test_what_is_only_drawn_as_wires_is_left_out(self) -> None:
        _ = box("Block", (1, 1, 1), (0, 0, 0))
        cutter = box("Cutter", (0.5, 0.5, 2), (0, 0, 0))
        cutter.display_type = 'WIRE'
        self.assertEqual(agent.contact.report()["contacts"], [])
        self.assertEqual(self.relation("Block", "Cutter", objects=["Cutter"])["relation"], "INTERSECTING")

    def test_triangle_counts(self) -> None:
        block = box("Block", (1, 1, 1), (0, 0, 0))
        array = block.modifiers.new("Array", 'ARRAY')
        assert isinstance(array, bpy.types.ArrayModifier)
        array.count = 3
        bpy.context.view_layer.update()
        self.assertEqual(agent.contact.triangle_counts([block]), {block: 36})

    def test_drop(self) -> None:
        _ = plane()
        _ = box("Table", (1, 1, 1), (0, 0, 0.5))
        cup = ball("Cup", 0.1, (0.2, 0.2, 3.0))
        handle = box("Handle", (0.02, 0.02, 0.02), (0.3, 0.2, 3.0))
        handle.parent = cup
        handle.matrix_parent_inverse = cup.matrix_world.inverted()
        report = agent.contact.drop(cup)
        self.assertEqual(report["onto"], "Table")
        self.assertAlmostEqual(report["moved"], 1.9, places=4)
        self.assertAlmostEqual(lowest(cup), 1.0, places=4)
        self.assertAlmostEqual(handle.matrix_world.translation.z, 1.1, places=4)
        self.assertEqual(self.relation("Cup", "Table")["relation"], "TOUCHING")
        self.assertAlmostEqual(agent.contact.drop(cup)["moved"], 0.0, places=5)

        past = box("Past", (0.2, 0.2, 0.2), (2.0, 0, 2.0))
        self.assertEqual(agent.contact.drop(past)["onto"], "Floor")
        self.assertAlmostEqual(lowest(past), 0.0, places=5)
        outside = box("Outside", (0.2, 0.2, 0.2), (50.0, 0, 2.0))
        with self.assertRaises(ValueError) as caught:
            _ = agent.contact.drop(outside)
        self.assertIn("Outside", str(caught.exception))
        self.assertEqual(agent.contact.drop(outside, ground=0.0, gap=0.01)["onto"], "GROUND")
        self.assertAlmostEqual(lowest(outside), 0.01, places=5)

    def test_drop_lifts_out_what_is_sunk_a_little(self) -> None:
        _ = box("Table", (1, 1, 1), (0, 0, 0.5))
        cup = box("Cup", (0.2, 0.2, 0.2), (0, 0, 1.09))
        self.assertAlmostEqual(agent.contact.drop(cup)["moved"], -0.01, places=5)
        self.assertAlmostEqual(lowest(cup), 1.0, places=5)

    def test_drop_on_edges_only(self) -> None:
        _ = box("Rail", (4, 0.2, 0.2), (0, 0, 0))
        beam = box("Beam", (0.2, 4, 0.2), (0, 0, 2.0), (0.0, 0.3, 0.0))
        _ = agent.contact.drop(beam)
        found = self.relation("Beam", "Rail")
        self.assertEqual(found["relation"], "TOUCHING")

    def test_push_against_a_wall(self) -> None:
        _ = plane()
        _ = box("Wall", (0.2, 4, 3), (2.0, 0, 1.5))
        trim = box("Trim", (0.3, 4, 0.1), (2.0, 0, 1.0))
        shelf = box("Shelf", (0.4, 1, 2), (0.0, 0, 1.0))
        report = agent.contact.drop([shelf], direction=(3.0, 0.0, 0.0), onto=["Wall"])
        self.assertEqual(report["onto"], "Wall")
        self.assertAlmostEqual(shelf.location.x, 1.7, places=5)
        bpy.data.objects.remove(trim)
        high = box("High", (0.4, 1, 0.5), (1.7, 0, 2.6))  # Flush with the wall: it slides down it.
        self.assertEqual(agent.contact.drop(high)["onto"], "Shelf")
        with self.assertRaises(ValueError):
            _ = agent.contact.drop(shelf, direction=(1.0, 0.0, 0.0), ground=0.0)

    def test_moved_by_a_parent_with_a_transform(self) -> None:
        _ = plane(30.0)
        holder = bpy.data.objects.new("Holder", None)
        holder.matrix_world = Matrix.Rotation(0.7, 4, 'X') @ Matrix.Scale(2.0, 4)
        bpy.context.scene.collection.objects.link(holder)
        crate = box("Crate", (1, 1, 1), (0, 0, 4.0))
        crate.parent = holder
        bpy.context.view_layer.update()
        _ = agent.contact.drop(crate)
        self.assertAlmostEqual(lowest(crate), 0.0, places=4)

    def test_against_brute_force(self) -> None:
        """Random boxes: the gap is the least distance of points sampled densely on both."""
        rng = np.random.default_rng(1)
        for trial in range(12):
            _ = bpy.ops.wm.read_factory_settings(use_empty=True)
            _ = box("A", rng.uniform(0.2, 1.0, 3).tolist(), (0, 0, 0), rng.uniform(0, 3, 3).tolist())
            offset = rng.normal(size=3)
            offset *= rng.uniform(1.0, 2.0) / np.linalg.norm(offset)
            _ = box("B", rng.uniform(0.2, 1.0, 3).tolist(), offset.tolist(), rng.uniform(0, 3, 3).tolist())
            contacts = agent.contact.report(reach=5.0)["contacts"]
            samples = []
            for name in ("A", "B"):
                grid = np.linspace(-0.5, 0.5, 41)
                u, v = (axis.ravel() for axis in np.meshgrid(grid, grid))
                faces = [np.roll(np.column_stack((u, v, np.full(len(u), side))), k, axis=1)
                         for side in (-0.5, 0.5) for k in range(3)]
                world = np.array(bpy.data.objects[name].matrix_world)
                samples.append(np.concatenate(faces) @ world[:3, :3].T + world[:3, 3])
            sampled = min(float(np.linalg.norm(samples[1] - point, axis=1).min()) for point in samples[0][::3])
            gap = contacts[0]["gap"] if contacts[0]["relation"] in {"NEAR", "TOUCHING"} else 0.0
            self.assertLessEqual(gap, sampled + 1e-5, f"trial {trial}")
            self.assertGreaterEqual(gap, sampled - 0.06, f"trial {trial}")

    def test_dense_meshes_are_quick(self) -> None:
        _ = bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=8, radius=0.5)
        first = bpy.context.active_object
        assert first is not None
        for k in range(1, 4):
            other = bpy.data.objects.new(f"Ball{k}", first.data)
            other.location.x = k * 1.001
            bpy.context.scene.collection.objects.link(other)
        start = time.perf_counter()
        report = agent.contact.report()
        seconds = time.perf_counter() - start
        self.assertEqual(report["counts"]["NEAR"], 3)
        self.assertLess(seconds, 5.0, f"1,310,720 triangles took {seconds:.2f} s")

    def test_errors(self) -> None:
        _ = box("Table", (1, 1, 1), (0, 0, 0.5))
        empty = bpy.data.objects.new("Empty", None)
        bpy.context.scene.collection.objects.link(empty)
        for call, word in ((lambda: agent.contact.report("Tabel"), "'Table'"), (lambda: agent.contact.report([empty]), "Empty"),
                           (lambda: agent.contact.report([]), "objects"), (lambda: agent.contact.report(reach=-1.0), "reach"),
                           (lambda: agent.contact.drop("Table", direction=(0, 0, 0)), "direction"),
                           (lambda: agent.contact.drop("Table", onto="Table"), "onto"),
                           (lambda: agent.contact.drop("Table"), "Table")):
            with self.subTest(word=word), self.assertRaises(ValueError) as caught:
                _ = call()
            self.assertIn(word, str(caught.exception))
        bpy.data.objects.remove(bpy.data.objects["Table"])
        self.assertEqual(agent.contact.report()["contacts"], [])
