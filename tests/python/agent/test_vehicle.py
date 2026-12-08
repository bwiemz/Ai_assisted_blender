# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""Vehicles (``agent.vehicle``): wheels found on a model, a rig for an engine's wheeled vehicle,
and the numbers its setup needs."""

import json
import math
import tempfile
import time
import unittest
import warnings
from pathlib import Path
from typing import Any, cast, override
from unittest import mock

import bmesh
import bpy
import numpy as np
import numpy.typing as npt
from agent import parts as part_ids
from agent import shapes, vehicle
from mathutils import Matrix, Vector

Floats = npt.NDArray[np.float64]

RADIUS = 0.33
WIDTH = 0.22
#: Wheel centres (x, y) of the test car, which faces -Y: its left is +X.
CENTRES = {"FL": (0.85, -1.35), "FR": (-0.85, -1.35), "RL": (0.85, 1.35), "RR": (-0.85, 1.35)}
#: Its six-wheeled version adds a middle axle.
MIDDLE = {"ML": (0.85, 0.2), "MR": (-0.85, 0.2)}
RIGHT = np.array((-1.0, 0.0, 0.0))  # the car's right (facing -Y, Z up)


def mesh_of(obj: bpy.types.Object) -> bpy.types.Mesh:
    return cast(bpy.types.Mesh, obj.data)


def wheel(slot: str, x: float, y: float) -> bpy.types.Object:
    """A tube wheel along X, its centre at (x, y, RADIUS)."""
    return shapes.tube([(x - 0.5 * WIDTH, y, RADIUS), (x + 0.5 * WIDTH, y, RADIUS)], RADIUS, sides=24, cap="NGON",
                       name=f"Wheel{slot}")


def car(centres: dict[str, tuple[float, float]] = CENTRES) -> list[bpy.types.Object]:
    """The test car: a closed box body 1.8 x 4.2 x 1.2 m from z 0.3, and tube wheels."""
    def section(z: float) -> list[tuple[float, float, float]]:
        return [(-0.9, -2.1, z), (0.9, -2.1, z), (0.9, 2.1, z), (-0.9, 2.1, z)]

    body = shapes.loft([section(0.3), section(1.5)], name="Body")
    return [body, *(wheel(slot, x, y) for slot, (x, y) in centres.items())]


def joined(parts: list[bpy.types.Object], name: str = "Car") -> bpy.types.Object:
    """``parts`` (all at the origin) as one mesh of loose parts; the parts are removed."""
    points: list[list[float]] = []
    faces: list[list[int]] = []
    for part in parts:
        mesh = mesh_of(part)
        start = len(points)
        co = np.zeros(len(mesh.vertices) * 3)
        mesh.vertices.foreach_get("co", co)
        corners = np.zeros(len(mesh.loops), dtype=np.int64)
        mesh.loops.foreach_get("vertex_index", corners)
        totals = np.zeros(len(mesh.polygons), dtype=np.int64)
        mesh.polygons.foreach_get("loop_total", totals)
        points.extend(co.reshape(-1, 3).tolist())
        faces.extend((face + start).tolist() for face in np.split(corners, np.cumsum(totals)[:-1]))
        bpy.data.objects.remove(part)
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(points, [], faces)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    return obj


def prism_volume() -> float:
    """A 24-sided tube wheel's volume."""
    return 12.0 * RADIUS ** 2 * math.sin(math.radians(15.0)) * WIDTH


def bone_groups(obj: bpy.types.Object) -> list[str]:
    """``obj``'s vertex group names but the parts' (``part:<name>``, which no bone deforms)."""
    return [g.name for g in obj.vertex_groups if not g.name.startswith(part_ids.GROUP_PREFIX)]


def weights(obj: bpy.types.Object, group: str) -> Floats:
    """Each vertex's weight in ``group`` (0 where it is not in it)."""
    index = obj.vertex_groups[group].index
    found = np.zeros(len(mesh_of(obj).vertices))
    for vert in mesh_of(obj).vertices:
        for element in vert.groups:
            if element.group == index:
                found[vert.index] = element.weight
    return found


def evaluated(obj: bpy.types.Object) -> Floats:
    """``obj``'s evaluated vertices in world space."""
    source = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    mesh = source.to_mesh()
    assert mesh is not None
    try:
        co = np.zeros(len(mesh.vertices) * 3)
        mesh.vertices.foreach_get("co", co)
    finally:
        source.to_mesh_clear()
    world = np.array(obj.matrix_world, dtype=np.float64)
    return co.reshape(-1, 3) @ world[:3, :3].T + world[:3, 3]


class VehicleTest(unittest.TestCase):
    @override
    def setUp(self) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)

    def assert_wheels(self, found: list[dict[str, Any]], centres: dict[str, Floats], right: Floats) -> None:
        self.assertEqual(sorted(w["slot"] for w in found), sorted(centres))
        for item in found:
            self.assertEqual(set(item), {"part", "center", "radius", "width", "axle", "slot"})
            np.testing.assert_allclose(item["center"], centres[item["slot"]], atol=1e-3)
            self.assertAlmostEqual(item["radius"], RADIUS, delta=1e-3)
            self.assertAlmostEqual(item["width"], WIDTH, delta=1e-3)
            axle = np.array(item["axle"])
            self.assertAlmostEqual(float(np.linalg.norm(axle)), 1.0, places=6)
            # Every axle points to the vehicle's right, within 1 degree.
            self.assertGreater(float(axle @ right), math.cos(math.radians(1.0)))

    def test_find_four_wheels(self) -> None:
        centres = {slot: np.array((x, y, RADIUS)) for slot, (x, y) in CENTRES.items()}
        parts = car()
        found = vehicle.find_wheels(parts)
        self.assert_wheels(found, centres, RIGHT)
        self.assertEqual({w["slot"]: w["part"] for w in found}, {slot: f"Wheel{slot}" for slot in CENTRES})
        self.assertEqual(vehicle.find_wheels(["Body", "WheelFL", "WheelFR", "WheelRL", "WheelRR"]), found)
        # One mesh of loose parts: the same wheels.
        one = joined(parts)
        self.assert_wheels(vehicle.find_wheels(one), centres, RIGHT)
        # Facing +Y instead: front and back, left and right swap.
        flipped = vehicle.find_wheels(one, forward=(0.0, 1.0, 0.0))
        swap = {"FL": "RR", "FR": "RL", "RL": "FR", "RR": "FL"}
        self.assert_wheels(flipped, {swap[slot]: centre for slot, centre in centres.items()}, -RIGHT)
        # Six wheels: a middle axle.
        bpy.ops.wm.read_factory_settings(use_empty=True)
        six = car({**CENTRES, **MIDDLE})
        middle = {slot: np.array((x, y, RADIUS)) for slot, (x, y) in {**CENTRES, **MIDDLE}.items()}
        self.assert_wheels(vehicle.find_wheels(six), middle, RIGHT)
        # A disc high up (a steering wheel) and a flat box are not wheels.
        _ = shapes.tube([(0.4, -0.6, 1.1), (0.4, -0.65, 1.1)], 0.18, sides=24, cap="NGON", name="Steering")
        self.assertEqual(len(vehicle.find_wheels(list(bpy.data.objects))), 6)

    def test_find_wheels_refuses(self) -> None:
        parts = car()
        cases: list[tuple[Any, dict[str, Any], str]] = [
            ("Body", {}, "obj_or_parts"), ([parts[0], 3], {}, "obj_or_parts"), (["Missing"], {}, "obj_or_parts"),
            ([], {}, "obj_or_parts"), (parts, {"forward": (0.0, 0.0, 1.0)}, "forward"),
            (parts, {"forward": "ahead"}, "forward"), (parts, {"forward": (1.0, 0.0, 0.0)}, "forward"),
        ]
        for value, options, message in cases:
            with self.subTest(value=value, options=options), self.assertRaisesRegex((TypeError, ValueError), message):
                _ = vehicle.find_wheels(value, **options)
        # Three wheels cannot be slotted: the error says what was found.
        bpy.data.objects.remove(bpy.data.objects["WheelRR"])
        with self.assertRaisesRegex(ValueError, "3 wheels"):
            _ = vehicle.find_wheels(list(bpy.data.objects))
        self.assertEqual(vehicle.find_wheels([bpy.data.objects["Body"]]), [])  # none at all

    def test_rig_weights(self) -> None:
        parts = car()
        door = shapes.loft([[(0.9, -0.8, z), (0.95, -0.8, z), (0.95, 0.4, z), (0.9, 0.4, z)] for z in (0.5, 1.2)],
                           name="Door")
        objects = len(bpy.data.objects)
        before = {part.name: evaluated(part) for part in [*parts, door]}
        armature = vehicle.rig(parts, doors=[door])
        self.assertEqual(armature.type, 'ARMATURE')
        self.assertEqual(armature.name, "Body_Rig")
        self.assertEqual(len(bpy.data.objects), objects + 1)
        bones = cast(bpy.types.Armature, armature.data).bones
        self.assertEqual(sorted(b.name for b in bones),
                         sorted(["root", "body", "wheel_FL", "wheel_FR", "wheel_RL", "wheel_RR", "door_0"]))
        parent = bones["body"].parent
        self.assertEqual(None if parent is None else parent.name, "root")
        world = np.array(armature.matrix_world, dtype=np.float64)

        def at(point: Any) -> Floats:
            return np.array(point, dtype=np.float64) @ world[:3, :3].T + world[:3, 3]

        for slot, (x, y) in CENTRES.items():
            bone = bones[f"wheel_{slot}"]
            np.testing.assert_allclose(at(bone.head_local), (x, y, RADIUS), atol=1e-3)
            axis = at(bone.tail_local) - at(bone.head_local)
            self.assertGreater(float(axis @ RIGHT) / float(np.linalg.norm(axis)), math.cos(math.radians(1.0)))
        # The door's hinge: its forward-most outer vertical edge, bottom to top.
        np.testing.assert_allclose(at(bones["door_0"].head_local), (0.95, -0.8, 0.5), atol=1e-3)
        np.testing.assert_allclose(at(bones["door_0"].tail_local), (0.95, -0.8, 1.2), atol=1e-3)
        # Each part is weighted 1.0 to its bone alone.
        for part, group in ((parts[0], "body"), *((parts[i + 1], f"wheel_{s}") for i, s in enumerate(CENTRES)),
                            (door, "door_0")):
            with self.subTest(part=part.name):
                self.assertIs(part.parent, armature)
                self.assertTrue(any(isinstance(m, bpy.types.ArmatureModifier) and m.object is armature for m in part.modifiers))
                np.testing.assert_array_equal(weights(part, group), 1.0)
                for other in bone_groups(part):
                    if other != group:
                        np.testing.assert_array_equal(weights(part, other), 0.0)
        # Parenting kept every part where it was; spinning a wheel bone turns that wheel only.
        for part in [*parts, door]:
            np.testing.assert_allclose(evaluated(part), before[part.name], atol=1e-5)
        assert armature.pose is not None
        pose = armature.pose.bones["wheel_FL"]
        pose.rotation_mode = 'XYZ'
        pose.rotation_euler = (0.0, math.radians(90.0), 0.0)  # about the bone's own axis: the axle
        bpy.context.view_layer.update()
        spun = evaluated(parts[1])
        self.assertGreater(float(np.abs(spun - before["WheelFL"]).max()), 0.1)
        np.testing.assert_allclose(spun.mean(axis=0), before["WheelFL"].mean(axis=0), atol=1e-4)
        np.testing.assert_allclose(np.linalg.norm(spun - (0.85, -1.35, RADIUS), axis=1),
                                   np.linalg.norm(before["WheelFL"] - (0.85, -1.35, RADIUS), axis=1), atol=1e-5)
        for part in [parts[0], *parts[2:], door]:
            np.testing.assert_allclose(evaluated(part), before[part.name], atol=1e-5)
        # One mesh of loose parts is weighted part by part.
        bpy.ops.wm.read_factory_settings(use_empty=True)
        one = joined(car())
        rig = vehicle.rig(one, name="Single")
        self.assertEqual(rig.name, "Single")
        co = evaluated(one)
        wheeled = np.zeros(len(co), dtype=bool)
        for slot, (x, y) in CENTRES.items():
            near = np.linalg.norm(co[:, [0, 1]] - (x, y), axis=1) < RADIUS + WIDTH
            low = co[:, 2] <= 2.0 * RADIUS + 1e-6
            inside = near & low & (np.abs(co[:, 0] - x) <= 0.5 * WIDTH + 1e-6)
            np.testing.assert_array_equal(weights(one, f"wheel_{slot}") == 1.0, inside, slot)
            wheeled |= inside
        np.testing.assert_array_equal(weights(one, "body") == 1.0, ~wheeled)

    def test_rig_refuses(self) -> None:
        parts = car()
        objects, armatures = len(bpy.data.objects), len(bpy.data.armatures)
        groups = {part.name: len(part.vertex_groups) for part in parts}
        good = vehicle.find_wheels(parts)
        cases: list[tuple[dict[str, Any], str]] = [
            ({"wheels": [{**good[0], "radius": -1.0}, *good[1:]]}, "wheels"),
            ({"wheels": [{**good[0], "slot": "XX"}, *good[1:]]}, "wheels"),
            ({"wheels": [good[0], good[0], *good[2:]]}, "wheels"),  # a slot twice
            ({"wheels": [{**good[0], "center": "here"}, *good[1:]]}, "wheels"),
            ({"doors": [parts[1]]}, "doors"),  # a wheel is no door
            ({"doors": ["Missing"]}, "doors"),
            ({"name": ""}, "name"),
        ]
        for options, message in cases:
            with self.subTest(options=options), self.assertRaisesRegex((TypeError, ValueError), message):
                _ = vehicle.rig(parts, **options)
        with self.assertRaisesRegex(ValueError, "wheels"):  # none found: say how to rig one without
            _ = vehicle.rig([parts[0]])
        # Nothing was made or changed.
        self.assertEqual((len(bpy.data.objects), len(bpy.data.armatures)), (objects, armatures))
        self.assertEqual({part.name: len(part.vertex_groups) for part in parts}, groups)
        self.assertTrue(all(part.parent is None and not part.modifiers for part in parts))
        # A vehicle without wheels is rigged when asked for in so many words; a re-rig names the Blender way.
        boat = vehicle.rig([parts[0]], wheels=[])
        self.assertEqual(sorted(b.name for b in cast(bpy.types.Armature, boat.data).bones), ["body", "root"])
        again = vehicle.rig(parts)
        self.assertEqual(again.name, "Body_Rig.001")
        self.assertEqual(sum(m.type == 'ARMATURE' for m in parts[0].modifiers), 1)  # moved on, not stacked
        self.assertIs(parts[0].parent, again)

    def test_report_wheelbase(self) -> None:
        parts = car()
        report = vehicle.report(vehicle.rig(parts), density=150.0)
        self.assertEqual(set(report), {"wheelbase", "track_front", "track_rear", "wheel_radius", "wheel_width", "mass",
                                       "center_of_mass"})
        self.assertAlmostEqual(report["wheelbase"], 2.7, delta=1e-3)
        self.assertAlmostEqual(report["track_front"], 1.7, delta=1e-3)
        self.assertAlmostEqual(report["track_rear"], 1.7, delta=1e-3)
        self.assertAlmostEqual(report["wheel_radius"], RADIUS, delta=1e-3)
        self.assertAlmostEqual(report["wheel_width"], WIDTH, delta=1e-3)
        body = 1.8 * 4.2 * 1.2
        volume = body + 4.0 * prism_volume()
        self.assertAlmostEqual(report["mass"], volume * 150.0, delta=1e-3 * volume * 150.0)
        height = (body * 0.9 + 4.0 * prism_volume() * RADIUS) / volume
        np.testing.assert_allclose(report["center_of_mass"], (0.0, 0.0, height), atol=1e-3)
        self.assertAlmostEqual(vehicle.report(bpy.data.objects["Body_Rig"], density=300.0)["mass"],
                               2.0 * report["mass"], delta=1e-6 * report["mass"])
        refused: list[tuple[Any, dict[str, Any], str]] = [
            (parts[0], {}, "armature"), ("Body_Rig", {"density": 0.0}, "density"),
            ("Body_Rig", {"density": "heavy"}, "density"),
        ]
        for value, options, message in refused:
            with self.subTest(value=value, options=options), self.assertRaisesRegex((TypeError, ValueError), message):
                _ = vehicle.report(value if not isinstance(value, str) else bpy.data.objects[value], **options)
        plain = bpy.data.objects.new("Plain", bpy.data.armatures.new("Plain"))
        with self.assertRaisesRegex(ValueError, "armature"):
            _ = vehicle.report(plain)

    def test_rig_rotated_car(self) -> None:
        parts = car()
        straight = vehicle.report(vehicle.rig(parts))
        bpy.ops.wm.read_factory_settings(use_empty=True)
        parts = car()
        pivot = bpy.data.objects.new("Pivot", None)
        bpy.context.collection.objects.link(pivot)
        pivot.location = (5.0, 2.0, 0.0)
        pivot.rotation_euler = (0.0, 0.0, math.radians(30.0))
        for part in parts:
            part.parent = pivot
        bpy.context.view_layer.update()
        turn = Matrix.Rotation(math.radians(30.0), 3, 'Z')
        centres = {slot: np.array((turn @ Vector((x, y, RADIUS)))[:]) + (5.0, 2.0, 0.0)
                   for slot, (x, y) in CENTRES.items()}
        right = np.array((turn @ Vector(RIGHT.tolist()))[:])
        found = vehicle.find_wheels(parts)
        self.assert_wheels(found, centres, right)
        armature = vehicle.rig(parts, wheels=found)
        self.assertIs(armature.parent, pivot)  # the rig takes the parts' place in the hierarchy
        world = np.array(armature.matrix_world, dtype=np.float64)
        for slot, centre in centres.items():
            head = np.array(cast(bpy.types.Armature, armature.data).bones[f"wheel_{slot}"].head_local)
            np.testing.assert_allclose(head @ world[:3, :3].T + world[:3, 3], centre, atol=1e-3)
        turned = vehicle.report(armature)
        for key in ("wheelbase", "track_front", "track_rear", "wheel_radius", "wheel_width", "mass"):
            self.assertAlmostEqual(turned[key], straight[key], delta=1e-3 * max(1.0, abs(straight[key])), msg=key)
        # In the rig's own space the centre of mass is where the straight car's is.
        np.testing.assert_allclose(turned["center_of_mass"], straight["center_of_mass"], atol=1e-3)


    def test_find_wheels_beside_lamps(self) -> None:
        # Round fog lamps low at the front, and a spare wheel on the back, face along the car: not wheels.
        centres = {slot: np.array((x, y, RADIUS)) for slot, (x, y) in CENTRES.items()}
        parts = car()
        lamps = [shapes.tube([(x, -2.1, 0.45), (x, -2.16, 0.45)], 0.08, sides=24, cap="NGON", name=f"Lamp{i}")
                 for i, x in enumerate((0.6, -0.6))]
        self.assert_wheels(vehicle.find_wheels([*parts, *lamps]), centres, RIGHT)
        spare = shapes.tube([(0.0, 2.1, 0.5), (0.0, 2.32, 0.5)], RADIUS, sides=24, cap="NGON", name="Spare")
        self.assert_wheels(vehicle.find_wheels([*parts, *lamps, spare]), centres, RIGHT)
        armature = vehicle.rig([*parts, *lamps, spare])
        self.assertEqual(sorted(b.name for b in cast(bpy.types.Armature, armature.data).bones),
                         sorted(["root", "body", "wheel_FL", "wheel_FR", "wheel_RL", "wheel_RR"]))
        for part in [*lamps, spare]:
            np.testing.assert_array_equal(weights(part, "body"), 1.0)

    def test_rig_shared_meshes(self) -> None:
        # Wheels and doors that are linked duplicates (one mesh) are each weighted to their own bone.
        body = car({})[0]
        first = wheel("FL", 0.0, 0.0)
        shared = mesh_of(first)
        wheels = [first]
        for slot in ("FR", "RL", "RR"):
            twin = bpy.data.objects.new(f"Wheel{slot}", shared)
            bpy.context.collection.objects.link(twin)
            wheels.append(twin)
        for part, (x, y) in zip(wheels, CENTRES.values(), strict=True):
            part.location = (x, y, 0.0)
        spare = bpy.data.objects.new("Spare", shared)  # not part of the car
        bpy.context.collection.objects.link(spare)
        spare.location = (8.0, 8.0, 0.0)
        left = shapes.loft([[(0.9, -0.8, z), (0.95, -0.8, z), (0.95, 0.4, z), (0.9, 0.4, z)] for z in (0.5, 1.2)],
                           name="DoorL")
        right = bpy.data.objects.new("DoorR", left.data)
        bpy.context.collection.objects.link(right)
        right.scale.x = -1.0  # the mirror image, on the other side
        bpy.context.view_layer.update()
        armature = vehicle.rig([body, *wheels], doors=[left, right])
        for part, slot in zip(wheels, CENTRES, strict=True):
            with self.subTest(part=part.name):
                self.assertEqual(bone_groups(part), [f"wheel_{slot}"])
                np.testing.assert_array_equal(weights(part, f"wheel_{slot}"), 1.0)
        for door, group in ((left, "door_0"), (right, "door_1")):
            with self.subTest(part=door.name):
                self.assertEqual(bone_groups(door), [group])
        # What is not rigged keeps the shared mesh, untouched.
        self.assertIs(spare.data, shared)
        self.assertEqual(bone_groups(spare), [])
        before = {part.name: evaluated(part) for part in wheels}
        assert armature.pose is not None
        pose = armature.pose.bones["wheel_FL"]
        pose.rotation_mode = 'XYZ'
        pose.rotation_euler = (0.0, math.radians(90.0), 0.0)
        bpy.context.view_layer.update()
        self.assertGreater(float(np.abs(evaluated(first) - before["WheelFL"]).max()), 0.1)
        for part in wheels[1:]:
            np.testing.assert_allclose(evaluated(part), before[part.name], atol=1e-5)

    def test_rig_many_parts(self) -> None:
        # Trim of 20,000 loose parts (bolts on the roof) is searched and rigged in seconds, all to the body.
        parts = car()
        count = 20000
        corners = np.array([(x, y, z) for z in (0, 1) for y in (0, 1) for x in (0, 1)], dtype=np.float64) * 0.01
        grid = np.stack(np.meshgrid(np.arange(200), np.arange(100), indexing="ij"), axis=-1).reshape(-1, 2)
        origins = np.column_stack((-0.8 + grid[:, 1] * 0.016, -2.0 + grid[:, 0] * 0.02, np.full(count, 1.5)))
        points = (origins[:, None, :] + corners[None, :, :]).reshape(-1, 3)
        cube = np.array([(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)])
        faces = (cube[None, :, :] + 8 * np.arange(count)[:, None, None]).reshape(-1, 4)
        mesh = bpy.data.meshes.new("Trim")
        mesh.from_pydata(points.tolist(), [], faces.tolist())
        trim = bpy.data.objects.new("Trim", mesh)
        bpy.context.collection.objects.link(trim)
        start = time.perf_counter()
        self.assertEqual(len(vehicle.find_wheels([*parts, trim])), 4)
        _ = vehicle.rig([*parts, trim])
        took = time.perf_counter() - start
        self.assertLess(took, 8.0)
        np.testing.assert_array_equal(weights(trim, "body"), 1.0)

    def test_rig_empty_mesh(self) -> None:
        # An empty mesh among the parts rides along; an empty door is refused by name.
        parts = car()
        empty = bpy.data.objects.new("Placeholder", bpy.data.meshes.new("Placeholder"))
        bpy.context.collection.objects.link(empty)
        with self.assertRaisesRegex(ValueError, "Placeholder"):
            _ = vehicle.rig(parts, doors=[empty])
        with self.assertRaisesRegex(ValueError, "body"):
            _ = vehicle.rig([empty], wheels=[])
        self.assertEqual(len(vehicle.find_wheels([*parts, empty])), 4)
        armature = vehicle.rig([*parts, empty])
        self.assertIs(empty.parent, armature)
        self.assertGreater(vehicle.report(armature)["mass"], 0.0)

    def test_report_open_body(self) -> None:
        # A body without an underside weighs the same wherever the car stands.
        def weigh(offset: tuple[float, float, float]) -> dict[str, Any]:
            parts = car()
            body = mesh_of(parts[0])
            bm = bmesh.new()
            bm.from_mesh(body)
            bottom: list[bmesh.types.BMVert | bmesh.types.BMEdge | bmesh.types.BMFace] = [
                f for f in bm.faces if f.normal.z < -0.9 and f.calc_center_median().z < 0.31]
            self.assertEqual(len(bottom), 1)
            bmesh.ops.delete(bm, geom=bottom, context='FACES_ONLY')
            bm.to_mesh(body)
            bm.free()
            for part in parts:
                part.location = offset
            bpy.context.view_layer.update()
            return vehicle.report(vehicle.rig(parts))

        here = weigh((0.0, 0.0, 0.0))
        bpy.ops.wm.read_factory_settings(use_empty=True)
        there = weigh((100.0, -50.0, 10.0))
        self.assertAlmostEqual(there["mass"], here["mass"], delta=1e-4 * here["mass"])
        np.testing.assert_allclose(there["center_of_mass"], here["center_of_mass"], atol=1e-3)

    def test_report_refuses_damage(self) -> None:
        # A damaged record, a lost bone or a rig scaled to nothing is refused by the armature's name.
        armature = vehicle.rig(car())
        record = cast(str, armature[vehicle.RECORD])
        good = json.loads(record)
        damaged = ["{", json.dumps([1, 2]), json.dumps({**good, "wheels": None}),
                   json.dumps({k: v for k, v in good.items() if k != "forward"}),
                   json.dumps({**good, "forward": [0.0, "x", 0.0]}), json.dumps({**good, "parts": [3]}),
                   json.dumps({**good, "wheels": [{"slot": "FL"}]})]
        for text in damaged:
            armature[vehicle.RECORD] = text
            with self.subTest(record=text), self.assertRaisesRegex(ValueError, "Body_Rig.*record"):
                _ = vehicle.report(armature)
        armature[vehicle.RECORD] = record
        _ = vehicle.report(armature)
        bones = cast(bpy.types.Armature, armature.data).bones
        bones["wheel_FL"].name = "Spin"
        with self.assertRaisesRegex(ValueError, "Body_Rig.*wheel_FL"):
            _ = vehicle.report(armature)
        bones["Spin"].name = "wheel_FL"
        armature.scale = (0.0, 0.0, 0.0)
        bpy.context.view_layer.update()
        with self.assertRaisesRegex(ValueError, "Body_Rig.*scale"):
            _ = vehicle.report(armature)

    def test_export_vehicle(self) -> None:
        """AGENT_VEHICLE: the wheels' bones, centres and sizes, the mass and the centre of mass, in the
        armature's own space converted for the engine, the same wherever the vehicle stands."""
        armature = vehicle.rig(car())
        report = vehicle.report(armature)
        with tempfile.TemporaryDirectory() as name:
            path = Path(name) / "out" / "car.vehicle.json"
            written = vehicle.export_vehicle(armature, str(path))
            self.assertEqual(json.loads(path.read_text(encoding="utf-8")), written)
            self.assertEqual(written["filepath"], str(path))
            self.assertEqual(
                list(written), ["format", "target", "units", "armature", "forward", "wheels", "wheelbase", "track_front",
                                "track_rear", "mass", "center_of_mass", "filepath"])
            self.assertEqual((written["format"], written["target"], written["units"], written["armature"]),
                             ("AGENT_VEHICLE", "UE5", {"per_meter": 100.0}, "Body_Rig"))
            # UE5: (x, -y, z) in centimetres; the car faces Blender's -Y, so Unreal's +Y.
            np.testing.assert_allclose(written["forward"], (0.0, 1.0, 0.0), atol=1e-9)
            self.assertEqual([w["slot"] for w in written["wheels"]], ["FL", "FR", "RL", "RR"])
            for item in written["wheels"]:
                x, y = CENTRES[item["slot"]]
                self.assertEqual(set(item), {"slot", "bone", "position", "radius", "width"})
                self.assertEqual(item["bone"], f"wheel_{item['slot']}")
                np.testing.assert_allclose(item["position"], (100.0 * x, -100.0 * y, 100.0 * RADIUS), atol=0.1)
                self.assertAlmostEqual(item["radius"], 100.0 * RADIUS, delta=0.1)
                self.assertAlmostEqual(item["width"], 100.0 * WIDTH, delta=0.1)
            for key in ("wheelbase", "track_front", "track_rear"):
                self.assertAlmostEqual(written[key], 100.0 * report[key], delta=1e-6, msg=key)
            self.assertAlmostEqual(written["mass"], report["mass"], delta=1e-9)
            x, y, z = report["center_of_mass"]
            np.testing.assert_allclose(written["center_of_mass"], (100.0 * x, -100.0 * y, 100.0 * z), atol=1e-6)

            # Godot: metres, Y up; its own axes.
            godot = vehicle.export_vehicle(armature, str(Path(name) / "car_godot.json"), target="godot")
            self.assertEqual((godot["target"], godot["units"]), ("GODOT", {"per_meter": 1.0}))
            x, y = CENTRES["FL"]
            np.testing.assert_allclose(godot["wheels"][0]["position"], (x, RADIUS, -y), atol=1e-3)
            self.assertAlmostEqual(godot["wheels"][0]["radius"], RADIUS, delta=1e-3)

            # Moved and turned, the vehicle writes the same numbers.
            armature.location = (5.0, 2.0, 1.0)
            armature.rotation_euler = (0.0, 0.0, math.radians(30.0))
            bpy.context.view_layer.update()
            moved = vehicle.export_vehicle(armature, str(Path(name) / "moved.json"))
            for key in ("forward", "wheelbase", "track_front", "track_rear", "mass", "center_of_mass"):
                np.testing.assert_allclose(moved[key], written[key], atol=1e-6, err_msg=key)
            for before, after in zip(written["wheels"], moved["wheels"], strict=True):
                np.testing.assert_allclose(after["position"], before["position"], atol=1e-6)

            refused: list[tuple[Any, dict[str, Any], str]] = [
                ("Body", {}, "armature"), (None, {}, "armature"),
                ("Body_Rig", {"target": "CRYENGINE"}, "target"), ("Body_Rig", {"filepath": "car.txt"}, "filepath"),
                ("Body_Rig", {"filepath": ""}, "filepath"),
            ]
            for value, options, message in refused:
                target = bpy.data.objects.get(value) if isinstance(value, str) else value
                where = str(Path(name) / "refused" / "car.json")
                with self.subTest(value=value, options=options), \
                        self.assertRaisesRegex((TypeError, ValueError), message):
                    _ = vehicle.export_vehicle(cast(bpy.types.Object, target), **{"filepath": where, **options})
                self.assertFalse((Path(name) / "refused").exists())

    def test_export_vehicle_unfit(self) -> None:
        """No file for a vehicle an engine's wheeled-vehicle setup refuses: one of no mass (its parts'
        triangles gone) or one without wheels."""
        armature = vehicle.rig(car())
        boat = vehicle.rig([car()[0]], wheels=[])
        for part in armature.children:
            if part.type == 'MESH':
                mesh_of(part).clear_geometry()
        self.assertEqual(vehicle.report(armature)["mass"], 0.0)
        with tempfile.TemporaryDirectory() as name:
            for rigged, message in ((armature, "mass"), (boat, "wheels")):
                path = Path(name) / f"{rigged.name}.json"
                with self.subTest(armature=rigged.name), self.assertRaisesRegex(ValueError, message):
                    _ = vehicle.export_vehicle(rigged, str(path))
                self.assertFalse(path.exists())

def heads(armature: bpy.types.Object) -> dict[str, Floats]:
    """Each wheel bone's head in world space, by slot."""
    world = np.array(armature.matrix_world, dtype=np.float64)
    bones = cast(bpy.types.Armature, armature.data).bones
    return {bone.name.removeprefix("wheel_"): np.array(bone.head_local) @ world[:3, :3].T + world[:3, 3]
            for bone in bones if bone.name.startswith("wheel_")}


class VehicleMinorsTest(unittest.TestCase):
    """Gap list 5's deferred vehicle minors (G44)."""

    @override
    def setUp(self) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)

    def test_rig_under_a_parent_scaled_along_the_axles(self) -> None:
        # Turned from the parent's axes, the armature would need a shear: the bones go where the
        # armature Blender keeps puts them.
        parts = car()
        pivot = bpy.data.objects.new("Pivot", None)
        bpy.context.collection.objects.link(pivot)
        pivot.scale = (2.0, 1.0, 1.0)
        for part in parts:
            part.parent = pivot
        bpy.context.view_layer.update()
        forward = (0.5, -math.sqrt(0.75), 0.0)
        armature = vehicle.rig(parts, wheels=vehicle.find_wheels(parts, forward=forward), forward=forward)
        for slot, head in heads(armature).items():
            x, y = CENTRES[slot]
            np.testing.assert_allclose(head, (2.0 * x, y, RADIUS), atol=1e-3, err_msg=slot)

    def test_report_follows_a_scaled_armature(self) -> None:
        armature = vehicle.rig(car())
        first = vehicle.report(armature)
        armature.scale = (2.0, 2.0, 2.0)
        bpy.context.view_layer.update()
        grown = vehicle.report(armature)
        for key in ("wheelbase", "track_front", "track_rear", "wheel_radius", "wheel_width"):
            self.assertAlmostEqual(grown[key], 2.0 * first[key], delta=1e-4, msg=key)
        self.assertAlmostEqual(grown["mass"], 8.0 * first["mass"], delta=1e-4 * first["mass"])
        np.testing.assert_allclose(grown["center_of_mass"], first["center_of_mass"], atol=1e-4)
        with tempfile.TemporaryDirectory() as folder:
            written = vehicle.export_vehicle(armature, str(Path(folder) / "car.json"), target="GODOT")
        wheels = {w["slot"]: w for w in written["wheels"]}
        apart = np.linalg.norm(np.array(wheels["FL"]["position"]) - np.array(wheels["RL"]["position"]))
        self.assertAlmostEqual(float(apart), written["wheelbase"], delta=1e-4)
        self.assertAlmostEqual(written["wheelbase"], 2.0 * 2.7, delta=1e-3)
        self.assertAlmostEqual(wheels["FL"]["radius"], 2.0 * RADIUS, delta=1e-3)
        np.testing.assert_allclose(np.linalg.norm(written["center_of_mass"]),
                                   2.0 * np.linalg.norm(first["center_of_mass"]), atol=1e-3)

    def test_forward_and_wheels_take_vectors_and_arrays(self) -> None:
        parts = car()
        found = vehicle.find_wheels(parts, forward=Vector((0.0, -1.0, 0.0)))
        given = [{**w, "center": np.array(w["center"]), "axle": Vector(w["axle"])} for w in found]
        armature = vehicle.rig(parts, wheels=given, forward=np.array((0.0, -1.0, 0.0)))
        self.assertEqual(sorted(heads(armature)), sorted(CENTRES))
        for bad in ("abc", {"x": 1.0, "y": 0.0, "z": 0.0}, b"xyz"):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "forward"):
                _ = vehicle.find_wheels(parts, forward=cast(Any, bad))

    def test_upright_axles_refused(self) -> None:
        parts = car()
        upright = [{**w, "axle": (0.0, 0.0, 1.0)} for w in vehicle.find_wheels(parts)]
        with self.assertRaisesRegex(ValueError, "upright"):
            _ = vehicle.rig(parts, wheels=upright)
        self.assertEqual(len(bpy.data.armatures), 0)

    def test_edit_mode_mesh_read_as_edited(self) -> None:
        parts = car()
        wheel_fl = parts[1]
        bpy.context.view_layer.objects.active = wheel_fl
        _ = bpy.ops.object.mode_set(mode='EDIT')
        self.addCleanup(lambda: bpy.ops.object.mode_set(mode='OBJECT') if wheel_fl.mode == 'EDIT' else None)
        bm = bmesh.from_edit_mesh(mesh_of(wheel_fl))
        for vert in bm.verts:
            vert.co.y += 0.2
        bmesh.update_edit_mesh(mesh_of(wheel_fl))
        found = {w["slot"]: w for w in vehicle.find_wheels(parts)}
        np.testing.assert_allclose(found["FL"]["center"], (0.85, -1.15, RADIUS), atol=1e-3)
        with self.assertRaisesRegex(ValueError, "Edit Mode"):
            _ = vehicle.rig(parts)
        self.assertEqual(len(bpy.data.armatures), 0)

    def test_report_with_a_part_outside_the_view_layer(self) -> None:
        parts = car()
        armature = vehicle.rig(parts)
        first = vehicle.report(armature)
        hidden = bpy.data.collections.new("Hidden")
        bpy.context.scene.collection.children.link(hidden)
        for collection in list(parts[0].users_collection):
            collection.objects.unlink(parts[0])
        hidden.objects.link(parts[0])
        bpy.context.view_layer.layer_collection.children["Hidden"].exclude = True
        again = vehicle.report(armature)
        for key in ("wheelbase", "track_front", "track_rear", "wheel_radius", "wheel_width", "mass"):
            self.assertAlmostEqual(again[key], first[key], delta=1e-6 * max(1.0, first[key]), msg=key)

    def test_messages_count_and_name_the_wheel(self) -> None:
        with self.assertRaisesRegex(ValueError, r"found 1 wheel in 1 axle \("):
            _ = vehicle.find_wheels(car({"FL": CENTRES["FL"]}))
        bpy.ops.wm.read_factory_settings(use_empty=True)
        parts = car()
        with self.assertRaisesRegex(ValueError, r"doors: 'WheelFL' is a wheel \(it lies inside the FL wheel\), not a door"):
            _ = vehicle.rig(parts, doors=[parts[1]])

    def test_failed_rig_leaves_everything(self) -> None:
        names = [part.name for part in car()]
        objects, armatures = sorted(o.name for o in bpy.data.objects), len(bpy.data.armatures)
        with mock.patch.object(vehicle, "assign", side_effect=RuntimeError("assign failed")), \
                self.assertRaisesRegex(RuntimeError, "assign failed"):
            _ = vehicle.rig([bpy.data.objects[name] for name in names])
        self.assertEqual((sorted(o.name for o in bpy.data.objects), len(bpy.data.armatures)), (objects, armatures))
        for part in [bpy.data.objects[name] for name in names]:  # the rollback restored the file's data
            self.assertIsNone(part.parent)
            self.assertEqual((len(part.modifiers), bone_groups(part)), (0, []))

    def test_rig_again_keeps_other_groups_and_modifiers(self) -> None:
        parts = car()
        body = parts[0]
        paint = body.vertex_groups.new(name="Paint")
        paint.add([0, 1], 0.5, 'REPLACE')
        _ = body.modifiers.new("Smooth", 'SUBSURF')
        _ = vehicle.rig(parts)
        again = vehicle.rig(parts)
        self.assertIn("Paint", [g.name for g in body.vertex_groups])
        np.testing.assert_allclose(weights(body, "Paint")[:2], 0.5)
        self.assertEqual([m.type for m in body.modifiers].count('SUBSURF'), 1)
        self.assertEqual([m.type for m in body.modifiers].count('ARMATURE'), 1)
        self.assertIs(body.parent, again)

    def test_rig_warns_when_it_replaces_hand_stamped_parts(self) -> None:
        """Rigging puts every face in its bone's part: a part stamped by hand is replaced, with a
        warning naming the object and the part; rigging again (its own parts) does not warn (D4)."""
        made = car()
        body = made[0]
        _ = part_ids.stamp(body, "chassis")
        with self.assertWarnsRegex(UserWarning, "'Body'.*chassis"):
            _ = vehicle.rig(made)
        self.assertNotIn("chassis", part_ids.labels(body))
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            _ = vehicle.rig(made)

    def test_rig_three_axles(self) -> None:
        armature = vehicle.rig(car(CENTRES | MIDDLE))
        found = heads(armature)
        self.assertEqual(sorted(found), sorted([*CENTRES, *MIDDLE]))
        for slot, (x, y) in (CENTRES | MIDDLE).items():
            np.testing.assert_allclose(found[slot], (x, y, RADIUS), atol=1e-3, err_msg=slot)
        self.assertAlmostEqual(vehicle.report(armature)["wheelbase"], 2.7, delta=1e-3)

    def test_rig_cars_turned_and_mirrored(self) -> None:
        straight = vehicle.report(vehicle.rig(car()))
        for degrees, mirror in ((90.0, 1.0), (180.0, 1.0), (0.0, -1.0)):
            with self.subTest(degrees=degrees, mirror=mirror):
                bpy.ops.wm.read_factory_settings(use_empty=True)
                parts = car()
                pivot = bpy.data.objects.new("Pivot", None)
                bpy.context.collection.objects.link(pivot)
                pivot.rotation_euler = (0.0, 0.0, math.radians(degrees))
                pivot.scale = (mirror, 1.0, 1.0)
                for part in parts:
                    part.parent = pivot
                bpy.context.view_layer.update()
                before = {part.name: evaluated(part) for part in parts}
                turn = np.array(pivot.matrix_world, dtype=np.float64)[:3, :3]
                forward = turn @ np.array((0.0, -1.0, 0.0))
                armature = vehicle.rig(parts, forward=forward.tolist())
                expected = {(turn @ np.array((x, y, RADIUS))).round(3).tobytes() for x, y in CENTRES.values()}
                self.assertEqual({head.round(3).tobytes() for head in heads(armature).values()}, expected)
                for part in parts:
                    np.testing.assert_allclose(evaluated(part), before[part.name], atol=1e-5)
                turned = vehicle.report(armature)
                for key in ("wheelbase", "track_front", "track_rear", "wheel_radius", "wheel_width", "mass"):
                    self.assertAlmostEqual(turned[key], straight[key], delta=1e-3 * max(1.0, straight[key]), msg=key)


if __name__ == "__main__":
    _ = unittest.main()
