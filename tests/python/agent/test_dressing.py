# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""Set dressing: ``agent.dressing``'s placement candidates, prop placement and blend masks."""

import math
import time
import unittest
from typing import Any, cast, override

import bmesh
import bpy
import numpy as np
import numpy.typing as npt
from agent import dressing
from mathutils import Matrix, kdtree

Floats = npt.NDArray[np.float64]

ROOM = (6.0, 4.0, 3.0)  # x, y, z: a room from (-3, -2, 0) to (3, 2, 3)
TABLE = ((1.0, 0.5), (1.2, 0.8), 0.75)  # the top's centre (x, y), its size and its height


def mesh_of(obj: bpy.types.Object) -> bpy.types.Mesh:
    mesh = obj.data
    assert isinstance(mesh, bpy.types.Mesh)
    return mesh


def reds(obj: bpy.types.Object, name: str) -> Floats:
    """A colour attribute's R channel."""
    attribute = mesh_of(obj).color_attributes[name]
    assert isinstance(attribute, bpy.types.FloatColorAttribute)
    rgba = np.zeros(len(attribute.data) * 4)
    attribute.data.foreach_get("color", rgba)
    return rgba.reshape(-1, 4)[:, 0]


def mesh_object(name: str, bm: bmesh.types.BMesh) -> bpy.types.Object:
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    return obj


def box(bm: bmesh.types.BMesh, low: tuple[float, float, float], high: tuple[float, float, float]) -> None:
    centre = [(a + b) / 2.0 for a, b in zip(low, high, strict=True)]
    size = [b - a for a, b in zip(low, high, strict=True)]
    _ = bmesh.ops.create_cube(bm, size=1.0, matrix=Matrix.Translation(centre) @ Matrix.Diagonal((*size, 1.0)))


def room() -> bpy.types.Object:
    """A closed box whose faces face in: floor, four walls, ceiling."""
    bm = bmesh.new()
    x, y, z = ROOM
    box(bm, (-x / 2, -y / 2, 0.0), (x / 2, y / 2, z))
    bmesh.ops.reverse_faces(bm, faces=list(bm.faces))
    return mesh_object("Room", bm)


def table() -> bpy.types.Object:
    (cx, cy), (sx, sy), height = TABLE
    bm = bmesh.new()
    box(bm, (cx - sx / 2, cy - sy / 2, height - 0.05), (cx + sx / 2, cy + sy / 2, height))
    for ex in (-1, 1):
        for ey in (-1, 1):
            lx, ly = cx + ex * (sx / 2 - 0.05), cy + ey * (sy / 2 - 0.05)
            box(bm, (lx - 0.03, ly - 0.03, 0.0), (lx + 0.03, ly + 0.03, height - 0.05))
    return mesh_object("Table", bm)


def crate(size: float = 0.5) -> bpy.types.Object:
    bm = bmesh.new()
    box(bm, (-size / 2, -size / 2, 0.0), (size / 2, size / 2, size))
    obj = mesh_object("Crate", bm)
    obj.hide_set(True)
    return obj


def positions(found: list[dressing.Candidate]) -> Floats:
    return np.array([c.position for c in found], dtype=np.float64).reshape(-1, 3)


def footprint(obj: bpy.types.Object) -> Floats:
    """An upright box's four bottom corners in world (x, y)."""
    corners = np.array([obj.matrix_world @ v.co for v in mesh_of(obj).vertices])
    low = corners[corners[:, 2] < corners[:, 2].min() + 1e-4]
    centre = low[:, :2].mean(axis=0)
    angles = np.arctan2(low[:, 1] - centre[1], low[:, 0] - centre[0])
    return low[np.argsort(angles), :2]


def overlap_2d(a: Floats, b: Floats) -> bool:
    """Whether two convex polygons overlap by more than a hair (separating axis test)."""
    for poly in (a, b):
        for i in range(len(poly)):
            edge = poly[(i + 1) % len(poly)] - poly[i]
            axis = np.array([-edge[1], edge[0]]) / np.linalg.norm(edge)
            pa, pb = a @ axis, b @ axis
            if pa.max() <= pb.min() + 1e-4 or pb.max() <= pa.min() + 1e-4:
                return False
    return True


class CandidateTest(unittest.TestCase):
    @override
    def setUp(self) -> None:
        _ = bpy.ops.wm.read_factory_settings(use_empty=True)

    def test_top_candidates(self) -> None:
        walls, top = room(), table()
        found = dressing.candidates([walls, top], "TOP")
        self.assertGreater(len(found), 5)
        (cx, cy), (sx, sy), height = TABLE
        at = positions(found)
        np.testing.assert_allclose(at[:, 2], height, atol=1e-4)  # only the table's top: not the floor or anything else
        self.assertTrue((np.abs(at[:, 0] - cx) <= sx / 2 + 1e-4).all() and (np.abs(at[:, 1] - cy) <= sy / 2 + 1e-4).all())
        for c in found:
            self.assertEqual((c.object, c.kind), ("Table", "TOP"))
            np.testing.assert_allclose(c.normal, (0.0, 0.0, 1.0), atol=1e-6)
            self.assertAlmostEqual(float(np.dot(c.normal, c.tangent)), 0.0, places=6)
        gaps = np.linalg.norm(at[:, None] - at[None], axis=2) + np.eye(len(at)) * 1e9
        self.assertGreaterEqual(float(gaps.min()), 0.3 - 1e-9)  # Poisson-disc spaced
        self.assertEqual(found, dressing.candidates([walls, top], "TOP"))  # the same seed, the same candidates

    def test_floor_wall(self) -> None:
        found = dressing.candidates([room()], "FLOOR_WALL", wall_distance=0.3)
        self.assertGreater(len(found), 20)
        x, y, _z = ROOM
        for c in found:
            px, py, pz = c.position
            to_wall = min(x / 2 - abs(px), y / 2 - abs(py))
            self.assertLessEqual(to_wall, 0.3 + 1e-6)
            self.assertAlmostEqual(pz, 0.0, places=6)
            wall = np.array((np.sign(px), 0.0, 0.0) if x / 2 - abs(px) < y / 2 - abs(py) else (0.0, np.sign(py), 0.0))
            self.assertAlmostEqual(abs(float(np.dot(c.tangent, wall))), 0.0, places=5)  # along the nearer wall
            away = np.cross(c.normal, c.tangent)  # normal x tangent points away from the wall
            self.assertLess(float(np.dot(away, wall)), -0.99)
        corners = dressing.candidates([room()], "CORNER", wall_distance=0.3)
        self.assertGreaterEqual(len(corners), 4)
        for c in corners:  # near two walls at once
            px, py, _pz = c.position
            self.assertLessEqual(max(x / 2 - abs(px), y / 2 - abs(py)), 0.3 + 1e-6)

    def test_wall_and_ceiling(self) -> None:
        walls = dressing.candidates([room()], "WALL")
        self.assertGreater(len(walls), 20)
        np.testing.assert_allclose(positions(walls)[:, 2], 1.2, atol=1e-6)
        for c in walls:
            self.assertAlmostEqual(c.normal[2], 0.0, places=6)
            np.testing.assert_allclose(np.cross(c.normal, c.tangent), (0.0, 0.0, 1.0), atol=1e-6)
        above = dressing.candidates([room()], "CEILING")
        self.assertGreater(len(above), 20)
        np.testing.assert_allclose(positions(above)[:, 2], ROOM[2], atol=1e-6)
        np.testing.assert_allclose(np.array([c.normal for c in above]), [(0.0, 0.0, -1.0)] * len(above), atol=1e-6)

    def test_candidates_on_scaled_room(self) -> None:
        walls, top = room(), table()
        top.parent = walls
        walls.scale = (2.0, 2.0, 2.0)
        walls.rotation_euler = (0.0, 0.0, math.radians(30.0))
        walls.location = (10.0, -5.0, 1.0)
        found = dressing.candidates([walls, top], "TOP")
        self.assertGreater(len(found), 5)
        (cx, cy), (sx, sy), height = TABLE
        world = np.array(walls.matrix_world)
        inverse = np.linalg.inv(world)
        local = (inverse @ np.c_[positions(found), np.ones(len(found))].T).T[:, :3]
        np.testing.assert_allclose(local[:, 2], height, atol=1e-4)
        self.assertTrue((np.abs(local[:, 0] - cx) <= sx / 2 + 1e-4).all() and (np.abs(local[:, 1] - cy) <= sy / 2 + 1e-4).all())
        at = positions(found)
        gaps = np.linalg.norm(at[:, None] - at[None], axis=2) + np.eye(len(at)) * 1e9
        self.assertGreaterEqual(float(gaps.min()), 0.3 - 1e-9)  # spaced in world metres
        on_walls = dressing.candidates([walls], "WALL")
        np.testing.assert_allclose(positions(on_walls)[:, 2], 1.0 + 1.2, atol=1e-6)  # 1.2 m over the world floor

    def test_many_candidates(self) -> None:
        bm = bmesh.new()
        _ = bmesh.ops.create_grid(bm, x_segments=4, y_segments=4, size=30.0)
        plane = mesh_object("Plane", bm)
        plane.location.z = 1.0
        start = time.perf_counter()
        found = dressing.candidates([plane], "TOP", floor_z=0.0, spacing=0.3)
        elapsed = time.perf_counter() - start
        print(f"{len(found)} candidates in {elapsed:.2f} s")
        self.assertGreaterEqual(len(found), 10_000)
        self.assertLess(elapsed, 5.0)
        tree = kdtree.KDTree(len(found))
        for k, c in enumerate(found):
            tree.insert(c.position, k)
        tree.balance()
        for c in found[::7]:
            self.assertEqual(len(tree.find_range(c.position, 0.3 - 1e-6)), 1)

    def test_candidate_errors(self) -> None:
        walls = room()
        with self.assertRaisesRegex(ValueError, "kind"):
            _ = dressing.candidates([walls], "SHELF")
        with self.assertRaisesRegex(TypeError, "spacing"):
            _ = dressing.candidates([walls], "TOP", spacing=cast(Any, "0.3"))
        with self.assertRaisesRegex(ValueError, "spacing"):
            _ = dressing.candidates([walls], "CEILING", spacing=1e-6)  # too many points to try
        for tiny in (1e-300, 5e-324):  # squared, these are 0: no division by zero, no overflow
            with self.assertRaisesRegex(ValueError, "spacing"):
                _ = dressing.candidates([walls], "CEILING", spacing=tiny)
            with self.assertRaisesRegex(ValueError, "spacing"):
                _ = dressing.candidates([walls], "WALL", spacing=tiny)
        with self.assertRaisesRegex(TypeError, "objects"):
            _ = dressing.candidates([walls, bpy.data.objects.new("Empty", None)], "TOP")
        with self.assertRaisesRegex(TypeError, "objects"):
            _ = dressing.candidates(cast(Any, 42), "TOP")


class PlaceTest(unittest.TestCase):
    @override
    def setUp(self) -> None:
        _ = bpy.ops.wm.read_factory_settings(use_empty=True)

    def layout(self, seed: int) -> list[bpy.types.Object]:
        floor = dressing.candidates([bpy.data.objects["Room"]], "TOP", floor_z=-1.0)
        rules = [{"prop": "crate", "count": 20, "align": "RANDOM_YAW", "scale": [0.8, 1.2]}]
        return dressing.place({"crate": bpy.data.objects["Crate"]}, floor, rules, seed=seed)

    def test_place_no_overlap(self) -> None:
        _ = room(), table()
        prop = crate()
        placed = self.layout(seed=3)
        self.assertEqual(len(placed), 20)
        for obj in placed:
            self.assertIs(obj.data, prop.data)  # linked duplicates
            self.assertAlmostEqual(min((obj.matrix_world @ v.co).z for v in mesh_of(obj).vertices), 0.0, places=5)
        feet = [footprint(obj) for obj in placed]
        (cx, cy), (sx, sy), _height = TABLE
        square = np.array([(-0.03, -0.03), (0.03, -0.03), (0.03, 0.03), (-0.03, 0.03)])
        legs = [square + (cx + ex * (sx / 2 - 0.05), cy + ey * (sy / 2 - 0.05)) for ex in (-1, 1) for ey in (-1, 1)]
        for i, a in enumerate(feet):  # crates are at most 0.6 m tall: they fit under the table's top, not its legs
            self.assertFalse(any(overlap_2d(a, leg) for leg in legs))
            self.assertTrue((np.abs(a[:, 0]) <= ROOM[0] / 2 + 1e-4).all() and (np.abs(a[:, 1]) <= ROOM[1] / 2 + 1e-4).all())
            for b in feet[i + 1:]:
                self.assertFalse(overlap_2d(a, b))
        first = [np.array(obj.matrix_world) for obj in placed]
        for obj in placed:
            bpy.data.objects.remove(obj)
        again = [np.array(obj.matrix_world) for obj in self.layout(seed=3)]
        np.testing.assert_allclose(again, first)  # the same seed, the same layout

    def test_place_density_and_wall_align(self) -> None:
        walls = room()
        prop = crate(0.4)
        found = dressing.candidates([walls], "FLOOR_WALL")
        area = sum(c.area for c in found)
        self.assertGreater(area, 0.5 * 2 * (ROOM[0] + ROOM[1]) * 0.3)
        placed = dressing.place({"crate": prop}, found, [{"prop": "crate", "density": 0.5, "align": "WALL"}])
        self.assertGreater(len(placed), 0)
        self.assertLessEqual(len(placed), round(0.5 * area))  # density: props per square metre of the candidates' area
        for obj in placed:  # upright, its front (-Y) turned away from the nearer wall
            front = -np.array(obj.matrix_world.to_3x3())[:, 1]
            x, y = obj.matrix_world.translation.x, obj.matrix_world.translation.y
            inward = np.array((-np.sign(x), 0.0, 0.0) if ROOM[0] / 2 - abs(x) < ROOM[1] / 2 - abs(y)
                              else (0.0, -np.sign(y), 0.0))
            self.assertGreater(float(np.dot(front / np.linalg.norm(front), inward)), 0.99)
            np.testing.assert_allclose(np.array(obj.matrix_world.to_3x3())[:, 2], (0.0, 0.0, 1.0), atol=1e-6)

    def test_place_cluster(self) -> None:
        walls = room()
        prop = crate(0.2)
        found = dressing.candidates([walls], "TOP", floor_z=-1.0, spacing=0.25)
        placed = dressing.place({"crate": prop}, found, [{"prop": "crate", "count": 12, "cluster": 0.8}], seed=5)
        self.assertEqual(len(placed), 12)
        at = np.array([obj.matrix_world.translation for obj in placed])
        groups = 0
        for k in range(len(at)):  # each starts a cluster or lies within 0.8 m of one started before it
            if not any(np.linalg.norm(at[k] - at[j]) <= 0.8 + 1e-6 for j in range(k)):
                groups += 1
        self.assertLessEqual(groups, 2)  # 12 crates of 0.2 m fit in one or two clusters of 0.8 m
        spread = dressing.place({"crate": prop}, found, [{"prop": "crate", "count": 12}], seed=5)
        far = np.array([obj.matrix_world.translation for obj in spread])
        self.assertGreater(float(np.ptp(far[:, 0])), float(np.ptp(at[:, 0])))  # without clusters they spread out

    def test_failed_place_leaves_nothing(self) -> None:
        walls = room()
        prop = crate()
        found = dressing.candidates([walls], "TOP", floor_z=-1.0)
        before = len(bpy.data.objects)
        with self.assertRaisesRegex(ValueError, r"rules\[1\]"):
            _ = dressing.place({"crate": prop}, found, [{"prop": "crate", "count": 3}, {"prop": "barrel", "count": 1}])
        with self.assertRaisesRegex(ValueError, "align"):
            _ = dressing.place({"crate": prop}, found, [{"prop": "crate", "count": 3, "align": "SIDEWAYS"}])
        with self.assertRaisesRegex(ValueError, "count"):
            _ = dressing.place({"crate": prop}, found, [{"prop": "crate", "count": 3, "density": 1.0}])
        self.assertEqual(len(bpy.data.objects), before)


class BlendMaskTest(unittest.TestCase):
    @override
    def setUp(self) -> None:
        _ = bpy.ops.wm.read_factory_settings(use_empty=True)

    def test_blend_mask_moss(self) -> None:
        bm = bmesh.new()
        _ = bmesh.ops.create_cube(bm, size=2.0)
        _ = bmesh.ops.subdivide_edges(bm, edges=list(bm.edges), cuts=7, use_grid_fill=True)
        cube = mesh_object("Cube", bm)
        name = dressing.blend_mask(cube, "MOSS")
        self.assertEqual(name, "blend_moss")
        attribute = mesh_of(cube).color_attributes[name]
        self.assertEqual((attribute.domain, attribute.data_type), ("POINT", "FLOAT_COLOR"))
        red = reds(cube, name)
        co = np.array([v.co for v in mesh_of(cube).vertices])
        inside = (np.abs(co[:, 0]) < 0.99) & (np.abs(co[:, 1]) < 0.99)
        self.assertGreater(float(red[inside & (co[:, 2] > 0.99)].min()), 0.9)  # the top
        self.assertLess(float(red[co[:, 2] < -0.99].max()), 0.05)  # the bottom
        self.assertEqual(dressing.blend_mask(cube, "SNOW", attribute="snow"), "snow")
        self.assertEqual(dressing.blend_mask(cube, "MOSS"), "blend_moss")  # a re-run rewrites its attribute
        self.assertEqual(len([a for a in mesh_of(cube).color_attributes if a.name == "blend_moss"]), 1)

    def test_blend_mask_kinds(self) -> None:
        bm = bmesh.new()
        _ = bmesh.ops.create_cube(bm, size=2.0)
        _ = bmesh.ops.subdivide_edges(bm, edges=list(bm.edges), cuts=7, use_grid_fill=True)
        cube = mesh_object("Cube", bm)
        cube.rotation_euler = (math.pi, 0.0, 0.0)  # upside down: world up is the mesh's -Z
        co = np.array([v.co for v in mesh_of(cube).vertices])
        reads = {}
        for kind in ("MOSS", "SNOW", "DIRT", "WET"):
            name = dressing.blend_mask(cube, kind, noise_scale=0.0)
            reads[kind] = reds(cube, name)
        world_top, world_bottom = co[:, 2] < -0.99, co[:, 2] > 0.99
        inside = (np.abs(co[:, 0]) < 0.99) & (np.abs(co[:, 1]) < 0.99)  # off the bevelled edges' normals
        self.assertGreater(float(reads["SNOW"][world_top & inside].min()), 0.9)  # world space: the mesh's bottom is on top
        self.assertLess(float(reads["SNOW"][world_bottom].max()), 0.05)
        self.assertGreater(float(reads["WET"][world_bottom].mean()), 0.9)  # low z
        self.assertLess(float(reads["WET"][world_top].max()), 0.05)
        with self.assertRaisesRegex(ValueError, "kind"):
            _ = dressing.blend_mask(cube, "RUST")
        with self.assertRaisesRegex(TypeError, "obj"):
            _ = dressing.blend_mask(bpy.data.objects.new("Empty", None), "MOSS")
