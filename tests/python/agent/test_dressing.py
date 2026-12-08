# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""Set dressing: ``agent.dressing``'s placement candidates, prop placement and blend masks."""

import dataclasses
import json
import math
import shutil
import tempfile
import time
import unittest
from pathlib import Path
from typing import Any, cast, override

import bmesh
import bpy
import numpy as np
import numpy.typing as npt
from agent import building, dressing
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


def walled() -> bpy.types.Object:
    """A floor running under four walls 0.2 m thick (boxes facing out), as floor plans build rooms."""
    bm = bmesh.new()
    x, y, z = ROOM
    _ = bm.faces.new([bm.verts.new(co) for co in ((-x / 2, -y / 2, 0.0), (x / 2, -y / 2, 0.0), (x / 2, y / 2, 0.0),
                                                  (-x / 2, y / 2, 0.0))])  # counter-clockwise from above: up
    t = 0.1
    box(bm, (-x / 2 - t, -y / 2 - t, 0.0), (x / 2 + t, -y / 2 + t, z))
    box(bm, (-x / 2 - t, y / 2 - t, 0.0), (x / 2 + t, y / 2 + t, z))
    box(bm, (-x / 2 - t, -y / 2 + t, 0.0), (-x / 2 + t, y / 2 - t, z))
    box(bm, (x / 2 - t, -y / 2 + t, 0.0), (x / 2 + t, y / 2 - t, z))
    return mesh_object("Walled", bm)


def doorway(at: float) -> bpy.types.Object:
    """``walled``'s room with a doorway 0.9 m wide through its south wall, centred at x = ``at``."""
    bm = bmesh.new()
    x, y, z = ROOM
    _ = bm.faces.new([bm.verts.new(co) for co in ((-x / 2, -y / 2, 0.0), (x / 2, -y / 2, 0.0), (x / 2, y / 2, 0.0),
                                                  (-x / 2, y / 2, 0.0))])
    t = 0.1
    box(bm, (-x / 2 - t, -y / 2 - t, 0.0), (at - 0.45, -y / 2 + t, z))
    box(bm, (at + 0.45, -y / 2 - t, 0.0), (x / 2 + t, -y / 2 + t, z))
    box(bm, (-x / 2 - t, y / 2 - t, 0.0), (x / 2 + t, y / 2 + t, z))
    box(bm, (-x / 2 - t, -y / 2 + t, 0.0), (-x / 2 + t, y / 2 - t, z))
    box(bm, (x / 2 - t, -y / 2 + t, 0.0), (x / 2 + t, y / 2 - t, z))
    return mesh_object("Doorway", bm)


def door_zone(at: float) -> Floats:
    """``doorway(at)``'s opening and 0.6 m in front of it, inside the room, in (x, y)."""
    y = ROOM[1]
    return np.array([(at - 0.45, -y / 2 - 0.1), (at + 0.45, -y / 2 - 0.1), (at + 0.45, -y / 2 + 0.7),
                     (at - 0.45, -y / 2 + 0.7)])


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

    def test_corners_of_dense_walls(self) -> None:
        bm = bmesh.new()
        x, y, z = ROOM
        box(bm, (-x / 2, -y / 2, 0.0), (x / 2, y / 2, z))
        _ = bmesh.ops.subdivide_edges(bm, edges=list(bm.edges), cuts=30, use_grid_fill=True)
        bmesh.ops.reverse_faces(bm, faces=list(bm.faces))
        dense = mesh_object("Dense", bm)  # about 7,700 wall triangles
        start = time.perf_counter()
        found = dressing.candidates([dense], "CORNER", wall_distance=3.0)
        elapsed = time.perf_counter() - start
        print(f"{len(found)} corners of dense walls in {elapsed:.2f} s")
        self.assertGreaterEqual(len(found), 4)
        self.assertLess(elapsed, 15.0)  # each point's nearby walls are sorted out at once, not one by one

    def test_candidates_not_under_walls(self) -> None:
        walls = walled()
        x, y, _z = ROOM
        inner = np.array([x / 2 - 0.1, y / 2 - 0.1])  # the walls' inner faces
        for kind, least in (("FLOOR_WALL", 20), ("CORNER", 4)):
            found = dressing.candidates([walls], kind)
            self.assertGreaterEqual(len(found), least)
            self.assertTrue((np.abs(positions(found)[:, :2]) <= inner + 1e-6).all(), kind)  # none inside a wall

    def test_wall_distance_limit(self) -> None:
        with self.assertRaisesRegex(ValueError, "wall_distance"):
            _ = dressing.candidates([room()], "FLOOR_WALL", wall_distance=1e5)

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

    def test_place_world_transform(self) -> None:
        _ = room()
        prop = crate(0.25)  # 0.25 m in its own space, 0.5 m in the world
        holder = bpy.data.objects.new("Holder", None)
        bpy.context.collection.objects.link(holder)
        holder.scale = (2.0, 2.0, 2.0)
        holder.rotation_euler = (0.0, 0.0, math.radians(90.0))
        prop.parent = holder
        bpy.context.view_layer.update()
        floor = dressing.candidates([bpy.data.objects["Room"]], "TOP", floor_z=-1.0)
        placed = dressing.place({"crate": prop}, floor, [{"prop": "crate", "count": 6}], seed=2)
        self.assertEqual(len(placed), 6)
        for obj in placed:  # the prop's world size, its bottom on the floor
            np.testing.assert_allclose(np.array(obj.matrix_world.to_scale()), (2.0, 2.0, 2.0), atol=1e-6)
            corners = np.array([obj.matrix_world @ v.co for v in mesh_of(obj).vertices])
            self.assertAlmostEqual(float(corners[:, 2].min()), 0.0, places=5)
            self.assertAlmostEqual(float(np.ptp(corners[:, 2])), 0.5, places=5)

    def kit(self, name: str, low: tuple[float, float, float], high: tuple[float, float, float]) -> bpy.types.Object:
        """An empty showing a collection (not in the scene) that holds one box."""
        bm = bmesh.new()
        box(bm, low, high)
        mesh = bpy.data.meshes.new(name)
        bm.to_mesh(mesh)
        bm.free()
        group = bpy.data.collections.new(name)
        group.objects.link(bpy.data.objects.new(f"{name}Part", mesh))
        holder = bpy.data.objects.new(name, None)
        holder.instance_type = 'COLLECTION'
        holder.instance_collection = group
        bpy.context.collection.objects.link(holder)
        return holder

    def test_place_instanced_props(self) -> None:
        _ = room()
        prop = self.kit("Barrel", (-0.3, -0.3, -0.45), (0.3, 0.3, 0.45))  # centred on its origin
        prop.hide_set(True)
        floor = dressing.candidates([bpy.data.objects["Room"]], "TOP", floor_z=-1.0)
        placed = dressing.place({"barrel": prop}, floor, [{"prop": "barrel", "count": 8, "align": "RANDOM_YAW"}],
                                seed=4)
        self.assertEqual(len(placed), 8)
        square = np.array([(-0.3, -0.3), (0.3, -0.3), (0.3, 0.3), (-0.3, 0.3)])
        feet: list[Floats] = []
        for obj in placed:
            matrix = np.array(obj.matrix_world)
            self.assertAlmostEqual(float(matrix[2, 3]), 0.45, places=5)  # what it shows stands on the floor
            feet.append(square @ matrix[:2, :2].T + matrix[:2, 3])
        for i, a in enumerate(feet):  # sized by what they show: none overlap
            for b in feet[i + 1:]:
                self.assertFalse(overlap_2d(a, b))

    def test_place_around_instances(self) -> None:
        _ = room()
        _ = self.kit("Pillar", (-1.0, -1.0, 0.0), (1.0, 1.0, 3.0))  # in the scene, as an instance
        prop = crate(0.3)
        floor = dressing.candidates([bpy.data.objects["Room"]], "TOP", floor_z=-1.0, spacing=0.2)
        placed = dressing.place({"crate": prop}, floor, [{"prop": "crate", "count": 60}], seed=6)
        self.assertGreater(len(placed), 30)
        pillar = np.array([(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)])
        self.assertEqual(sum(overlap_2d(footprint(obj), pillar) for obj in placed), 0)

    def test_place_in_mirrored_room(self) -> None:
        walls = room()
        walls.scale = (-1.0, 1.0, 1.0)  # mirrored: the same room, its triangles wound the other way in world space
        bpy.context.view_layer.update()
        floor = dressing.candidates([walls], "TOP", floor_z=-1.0)
        placed = dressing.place({"crate": crate(0.3)}, floor, [{"prop": "crate", "count": 10}], seed=1)
        self.assertEqual(len(placed), 10)  # the room is around them, not a solid they stand in

    def test_place_around_mirrored_pillar(self) -> None:
        _ = room()
        pillar = self.kit("Pillar", (-1.0, -1.0, 0.0), (1.0, 1.0, 3.0))
        pillar.scale = (-1.0, 1.0, 1.0)  # the same place, mirrored
        bpy.context.view_layer.update()
        floor = dressing.candidates([bpy.data.objects["Room"]], "TOP", floor_z=-1.0, spacing=0.2)
        placed = dressing.place({"crate": crate(0.3)}, floor, [{"prop": "crate", "count": 60}], seed=6)
        self.assertGreater(len(placed), 30)
        inside = np.array([(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)])
        self.assertEqual(sum(overlap_2d(footprint(obj), inside) for obj in placed), 0)

    def test_place_against_walls(self) -> None:
        walls = room()
        x, y, _z = ROOM
        along = dressing.candidates([walls], "FLOOR_WALL")
        corners = dressing.candidates([walls], "CORNER")
        big, small = crate(0.8), crate(0.1)
        placed = dressing.place({"big": big, "small": small}, along + corners, [
            {"prop": "big", "count": 4, "kinds": ["CORNER"], "align": "RANDOM_YAW"},
            {"prop": "big", "count": 4, "kinds": ["FLOOR_WALL"], "align": "WALL"},
            {"prop": "small", "count": 6, "kinds": ["FLOOR_WALL"], "align": "WALL"}], seed=2)
        shown = [obj.data for obj in placed]
        self.assertEqual(shown.count(big.data), 8)  # wider than the band by the walls, and still placed
        self.assertEqual(shown.count(small.data), 6)
        for obj in placed:
            foot = footprint(obj)
            gaps = np.concatenate([x / 2 - np.abs(foot[:, 0]), y / 2 - np.abs(foot[:, 1])])
            self.assertGreaterEqual(float(gaps.min()), 0.0)  # inside the room
            self.assertLess(float(gaps.min()), 0.01)  # and against a wall
        feet = [footprint(obj) for obj in placed]
        for i, a in enumerate(feet):
            for b in feet[i + 1:]:
                self.assertFalse(overlap_2d(a, b))

    def test_place_refuses_spots_inside_walls(self) -> None:
        walls = walled()
        x, _y, _z = ROOM
        # Inside the east wall, facing out of the room (as a floor under the wall gave before).
        spot = dressing.Candidate(position=(x / 2 - 0.03, 0.0, 0.0), normal=(0.0, 0.0, 1.0), tangent=(0.0, -1.0, 0.0),
                                  object=walls.name, kind="FLOOR_WALL", area=0.1)
        placed = dressing.place({"big": crate(0.8)}, [spot], [{"prop": "big", "count": 1, "align": "WALL"}])
        self.assertEqual(placed, [])  # not slid out through the wall's far side

    def test_place_keeps_doorways_clear(self) -> None:
        walls = doorway(0.0)
        _x, y, _z = ROOM
        shelf = crate(0.5)
        mesh_of(shelf).transform(Matrix.Diagonal((3.2, 0.8, 3.6, 1.0)))  # 1.6 m wide, 0.4 m deep, 1.8 m tall
        found = dressing.candidates([walls], "FLOOR_WALL", spacing=0.15)
        by_door = [c for c in found if math.hypot(c.position[0], c.position[1] + y / 2) < 1.2]  # in it and beside it
        self.assertGreater(len(by_door), 5)
        rule = [{"prop": "shelf", "count": 4, "align": "WALL"}]
        placed = dressing.place({"shelf": shelf}, by_door, rule, seed=1)
        self.assertEqual([obj.name for obj in placed if overlap_2d(footprint(obj), door_zone(0.0))], [])
        for obj in placed:
            bpy.data.objects.remove(obj)
        placed = dressing.place({"shelf": shelf}, found, rule, seed=1)
        self.assertEqual(len(placed), 4)  # along the walls elsewhere
        self.assertEqual([obj.name for obj in placed if overlap_2d(footprint(obj), door_zone(0.0))], [])

    def test_corner_props_keep_doorways_clear(self) -> None:
        x, y, _z = ROOM
        at = x / 2 - 0.1 - 0.15 - 0.45  # a doorway 15 cm from the south-east corner
        walls = doorway(at)
        h = math.sqrt(0.5)

        def corner(cx: float) -> dressing.Candidate:  # 5 cm out of a south corner, normal x tangent out of it
            away = (-math.copysign(h, cx), h, 0.0)
            return dressing.Candidate(position=(cx - math.copysign(0.05, cx), -y / 2 + 0.15, 0.0), normal=(0.0, 0.0, 1.0),
                                      tangent=(away[1], -away[0], 0.0), object=walls.name, kind="CORNER", area=0.1)

        spots = [corner(x / 2 - 0.1), corner(-x / 2 + 0.1)]  # by the doorway, and a corner with walls all along
        placed = dressing.place({"barrel": crate(0.6)}, spots, [{"prop": "barrel", "count": 2, "align": "RANDOM_YAW"}],
                                seed=1)
        self.assertEqual([obj.name for obj in placed if overlap_2d(footprint(obj), door_zone(at))], [])
        self.assertEqual(len(placed), 1)
        self.assertLess(float(footprint(placed[0])[:, 0].mean()), 0.0)  # in the west corner

    def test_place_in_floor_plan(self) -> None:
        plan = building.floor_plan([(0.0, 0.0), (12.0, 0.0), (12.0, 9.0), (0.0, 9.0)], rooms=4, seed=3)
        record = json.loads(plan[building.PLAN_RECORD])
        shelf, box_ = crate(0.5), crate(0.6)
        mesh_of(shelf).transform(Matrix.Diagonal((3.2, 0.8, 3.6, 1.0)))
        found = (dressing.candidates(plan, "FLOOR_WALL", spacing=0.5, seed=3)
                 + dressing.candidates(plan, "CORNER", spacing=0.5, seed=3))
        placed = dressing.place({"shelf": shelf, "crate": box_}, found, seed=3, rules=[
            {"prop": "shelf", "count": 6, "kinds": ["FLOOR_WALL"], "align": "WALL"},
            {"prop": "crate", "count": 4, "kinds": ["CORNER"], "align": "RANDOM_YAW"},
            {"prop": "crate", "count": 12, "kinds": ["FLOOR_WALL"], "cluster": 1.5, "align": "RANDOM_YAW"}])
        self.assertGreater(len(placed), 15)
        half = record["wall"] / 2.0
        for obj in placed:
            foot = footprint(obj)
            self.assertTrue(((foot >= -1e-3) & (foot <= np.array([12.0, 9.0]) + 1e-3)).all(), obj.name)  # in the outline
            for door in record["doors"]:
                centre, normal = np.array(door["centre"])[:2], np.array(door["normal"])[:2]
                along = np.array([-normal[1], normal[0]]) * door["width"] / 2.0
                opening = np.array([centre - along - normal * half, centre + along - normal * half,
                                    centre + along + normal * half, centre - along + normal * half])
                self.assertFalse(overlap_2d(foot, opening), f"{obj.name} in a doorway")

    def test_place_ignores_far_scenery(self) -> None:
        walls = room()
        prop = crate(0.3)
        floor = dressing.candidates([walls], "TOP", floor_z=-1.0)

        def timed() -> float:
            best = math.inf
            for _ in range(3):
                start = time.perf_counter()
                made = dressing.place({"crate": prop}, floor, [{"prop": "crate", "count": 10}], seed=1)
                best = min(best, time.perf_counter() - start)
                for obj in made:
                    bpy.data.objects.remove(obj)
            return best

        near = timed()
        bm = bmesh.new()
        _ = bmesh.ops.create_grid(bm, x_segments=1000, y_segments=1000, size=50.0)
        far = mesh_object("FarCity", bm)  # two million triangles, 5 km off
        far.location = (5000.0, 0.0, 0.0)
        bpy.context.view_layer.update()
        far_time = timed()
        print(f"10 props in {near:.3f} s, with far scenery {far_time:.3f} s")
        self.assertLess(far_time, 3.0 * near + 0.2)  # what is far from the candidates is not read

    def test_place_limits(self) -> None:
        walls = room()
        prop = crate(0.2)
        floor = dressing.candidates([walls], "TOP", floor_z=-1.0)
        objects = len(bpy.data.objects)
        with self.assertRaisesRegex(ValueError, r"rules\[0\]\.density"):  # 10,000 a square metre of 24 m^2
            _ = dressing.place({"crate": prop}, floor, [{"prop": "crate", "density": 1e4}])
        self.assertEqual(len(bpy.data.objects), objects)

    def test_place_scale(self) -> None:
        bm = bmesh.new()
        box(bm, (-40.0, -40.0, -0.1), (40.0, 40.0, 0.0))
        floor = mesh_object("Floor", bm)
        prop = crate(0.2)
        found = dressing.candidates([floor], "TOP", floor_z=-1.0, spacing=0.4)

        def timed(count: int, cluster: float) -> float:
            best = math.inf
            for _ in range(3):  # the best of three: small times, steadied
                start = time.perf_counter()
                made = dressing.place({"crate": prop}, found, [{"prop": "crate", "count": count, "cluster": cluster}],
                                      seed=1)
                best = min(best, time.perf_counter() - start)
                self.assertEqual(len(made), count)
                for obj in made:
                    bpy.data.objects.remove(obj)
            return best

        few, many = timed(200, 0.0), timed(800, 0.0)
        wide = timed(200, 1e6)
        print(f"{len(found)} candidates: 200 props in {few:.2f} s, 800 in {many:.2f} s, 200 in one wide cluster "
              f"in {wide:.2f} s")
        self.assertLess(many / few, 8.0)  # 4x the props, about 4x the time: not 16x
        self.assertLess(wide / few, 3.0)  # a cluster over everything costs about what none does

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

    def test_dirt_gathers_by_walls(self) -> None:
        bm = bmesh.new()
        x, y, z = ROOM
        box(bm, (-x / 2, -y / 2, 0.0), (x / 2, y / 2, z))
        _ = bmesh.ops.subdivide_edges(bm, edges=list(bm.edges), cuts=29, use_grid_fill=True)
        bmesh.ops.reverse_faces(bm, faces=list(bm.faces))
        shell = mesh_object("Shell", bm)  # a room seen from inside, a vertex every 0.2 m
        co = np.array([v.co for v in mesh_of(shell).vertices])
        floor = co[:, 2] < 1e-6
        to_wall = np.minimum(x / 2 - np.abs(co[:, 0]), y / 2 - np.abs(co[:, 1]))
        red = reds(shell, dressing.blend_mask(shell, "DIRT", noise_scale=0.0))
        self.assertGreater(float(red[floor & (to_wall < 0.25)].mean()), 0.5)  # along the walls
        self.assertLess(float(red[floor & (to_wall > 1.0)].mean()), 0.1)  # not across the room
        tight = reds(shell, dressing.blend_mask(shell, "DIRT", noise_scale=0.0, ao_distance=0.3))
        band = floor & (to_wall > 0.3) & (to_wall < 0.6)
        self.assertLess(float(tight[band].mean()), float(red[band].mean()))  # a shorter look, a narrower band
        with self.assertRaisesRegex(ValueError, "ao_distance"):
            _ = dressing.blend_mask(shell, "DIRT", ao_distance=0.0)

    def test_blend_mask_refuses_edit_mode(self) -> None:
        bm = bmesh.new()
        _ = bmesh.ops.create_cube(bm, size=2.0)
        cube = mesh_object("Cube", bm)
        self.assertEqual(dressing.blend_mask(cube, "MOSS"), "blend_moss")
        bpy.context.view_layer.objects.active = cube
        _ = bpy.ops.object.mode_set(mode='EDIT')
        try:
            for kind in ("MOSS", "DIRT"):  # one to replace, one to make
                with self.assertRaisesRegex(ValueError, "obj.*Edit Mode"):
                    _ = dressing.blend_mask(cube, kind)
        finally:
            _ = bpy.ops.object.mode_set(mode='OBJECT')
        self.assertEqual([a.name for a in mesh_of(cube).color_attributes], ["blend_moss"])  # left as it was
        with self.assertRaisesRegex(TypeError, "obj"):
            _ = dressing.blend_mask(bpy.data.objects.new("Empty", None), "MOSS")


class DressingMinorsTest(unittest.TestCase):
    """Gap list 5's deferred minors for dressing (G36, Phase C)."""

    @override
    def setUp(self) -> None:
        _ = bpy.ops.wm.read_factory_settings(use_empty=True)

    def test_place_refuses_a_linked_collection(self) -> None:
        """A collection linked from a library cannot take objects: refused up front, leaving no
        copy behind."""
        folder = Path(tempfile.mkdtemp(prefix="agent_place_library_"))
        self.addCleanup(shutil.rmtree, folder, True)
        shelf = bpy.data.collections.new("Shelf")
        library = folder / "shelf.blend"
        bpy.data.libraries.write(str(library), {shelf})
        bpy.data.collections.remove(shelf)
        libraries: Any = bpy.data.libraries  # The type stubs give `load` no context-manager type.
        with libraries.load(str(library), link=True) as (_source, target):
            target.collections = ["Shelf"]
        # The load swaps the names it was given for the linked collections.
        linked = cast(bpy.types.Collection, cast(object, target.collections[0]))
        self.assertIsNotNone(linked.library)
        walls = room()
        spots = dressing.candidates([walls], "FLOOR_WALL", spacing=0.5)
        box_ = crate(0.3)
        objects = len(bpy.data.objects)
        with self.assertRaisesRegex(ValueError, "collection.*Shelf"):
            _ = dressing.place({"crate": box_}, spots, [{"prop": "crate", "count": 1}], collection=linked)
        self.assertEqual(len(bpy.data.objects), objects)

    def test_place_refuses_bad_candidates(self) -> None:
        """A candidate's numbers are checked where place takes them: inf, nan and strings are
        named errors."""
        box_ = crate(0.3)
        for value, error in ((math.inf, ValueError), (math.nan, ValueError), ("1", TypeError)):
            spot = dressing.Candidate(position=cast(Any, (value, 0.0, 0.0)), normal=(0.0, 0.0, 1.0),
                                      tangent=(1.0, 0.0, 0.0), object="Room", kind="TOP", area=1.0)
            with self.subTest(value=value), self.assertRaisesRegex(error, r"candidates\[0\]\.position"):
                _ = dressing.place({"crate": box_}, [spot], [{"prop": "crate", "count": 1}])

    def test_slide_stays_within_the_wall_distance(self) -> None:
        """A FLOOR_WALL candidate whose wall has an opening straight behind it does not slide
        through it to a wall beyond: the ray back reaches only its wall_distance, and finding
        nothing there it places nothing."""
        walls = doorway(0.0)
        _x, y, z = ROOM
        bm = bmesh.new()
        box(bm, (-2.0, -y / 2 - 2.2, 0.0), (2.0, -y / 2 - 2.0, z))  # a wall 2 m past the doorway
        _ = mesh_object("Far", bm)
        found = dressing.candidates([walls], "FLOOR_WALL", spacing=0.15)
        south = [c for c in found if float(np.cross(c.normal, c.tangent)[1]) > 0.99]  # away from the south wall
        self.assertTrue(south)
        spot = dataclasses.replace(south[0], position=(0.0, -y / 2 + 0.1 + 0.26, 0.0))  # in the doorway's middle
        placed = dressing.place({"crate": crate(0.2)}, [spot], [{"prop": "crate", "count": 1, "align": "WALL"}])
        for obj in placed:
            self.assertGreater(float(footprint(obj)[:, 1].min()), -y / 2 - 0.1 - 1e-3, "slid out of the room")
        self.assertEqual(placed, [])

    def test_noise_scale_has_a_floor(self) -> None:
        """A noise feature size near 0 (but not 0) is refused: it gives garbage noise."""
        bm = bmesh.new()
        box(bm, (-1.0, -1.0, 0.0), (1.0, 1.0, 2.0))
        cube = mesh_object("Cube", bm)
        with self.assertRaisesRegex(ValueError, "noise_scale"):
            _ = dressing.blend_mask(cube, "MOSS", noise_scale=1e-300)
        self.assertEqual(dressing.blend_mask(cube, "MOSS", noise_scale=0.0), "blend_moss")
