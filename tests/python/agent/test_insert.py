# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""Insert mesh (IMM) and curve inserts: ``agent.insert.place`` and ``along``."""

import math
import unittest
from typing import override

import _agent
import bmesh
import bpy
import numpy as np
from agent import insert
from mathutils import Euler
from mathutils.bvhtree import BVHTree


def mesh_object(name: str, bm: bmesh.types.BMesh) -> bpy.types.Object:
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def box_part(name: str, size: tuple[float, float, float] = (0.1, 0.3, 0.05)) -> bpy.types.Object:
    """A closed box: its origin is the centre of its base (z = 0), +Z out, +Y its length."""
    bm = bmesh.new()
    _ = bmesh.ops.create_cube(bm, size=1.0)
    for v in bm.verts:
        v.co.x *= size[0]
        v.co.y *= size[1]
        v.co.z = (v.co.z + 0.5) * size[2]
    return mesh_object(name, bm)


def uv_sphere(name: str) -> bpy.types.Object:
    bm = bmesh.new()
    _ = bmesh.ops.create_uvsphere(bm, u_segments=64, v_segments=32, radius=1.0)
    return mesh_object(name, bm)


def cylinder(name: str, segments: int = 256) -> bpy.types.Object:
    bm = bmesh.new()
    _ = bmesh.ops.create_cone(bm, cap_ends=True, segments=segments, radius1=1.0, radius2=1.0, depth=4.0)
    return mesh_object(name, bm)


def cube(name: str) -> bpy.types.Object:
    bm = bmesh.new()
    _ = bmesh.ops.create_cube(bm, size=2.0)
    return mesh_object(name, bm)


def mesh_of(obj: bpy.types.Object) -> bpy.types.Mesh:
    mesh = obj.data
    assert isinstance(mesh, bpy.types.Mesh)
    return mesh


def positions(obj: bpy.types.Object) -> np.ndarray:
    mesh = mesh_of(obj)
    co = np.zeros(len(mesh.vertices) * 3)
    mesh.vertices.foreach_get("co", co)
    return co.reshape(-1, 3)


def world_matrix(obj: bpy.types.Object) -> np.ndarray:
    bpy.context.view_layer.update()
    return np.array(obj.matrix_world)


def world_positions(obj: bpy.types.Object) -> np.ndarray:
    m = world_matrix(obj)
    return positions(obj) @ m[:3, :3].T + m[:3, 3]


def face_values(obj: bpy.types.Object, name: str) -> np.ndarray:
    mesh = mesh_of(obj)
    attribute = next(a for a in mesh.attributes if a.name == name)
    assert isinstance(attribute, bpy.types.IntAttribute)
    values = np.zeros(len(mesh.polygons), dtype=np.int32)
    attribute.data.foreach_get("value", values)
    return values


def polygons(mesh: bpy.types.Mesh) -> list[np.ndarray]:
    """Each face's vertex indices."""
    starts = np.zeros(len(mesh.polygons), dtype=np.int32)
    mesh.polygons.foreach_get("loop_start", starts)
    corner_verts = np.zeros(len(mesh.loops), dtype=np.int32)
    mesh.loops.foreach_get("vertex_index", corner_verts)
    return np.split(corner_verts, starts[1:]) if len(starts) else []


def face_vertices(obj: bpy.types.Object, faces: np.ndarray) -> np.ndarray:
    corners = polygons(mesh_of(obj))
    return np.unique(np.concatenate([corners[int(f)] for f in faces]))


def surface_distance(target: bpy.types.Object, points: np.ndarray) -> np.ndarray:
    """Distance of world points to the target's world surface."""
    mesh = mesh_of(target)
    world = world_positions(target)
    tree = BVHTree.FromPolygons(world.tolist(), [f.tolist() for f in polygons(mesh)])
    out: list[float] = []
    for p in points:
        _, _, _, distance = tree.find_nearest(p.tolist())
        assert distance is not None
        out.append(distance)
    return np.array(out)


def components(obj: bpy.types.Object, faces: np.ndarray) -> int:
    """Connected components of the given faces (sharing vertices)."""
    corners = polygons(mesh_of(obj))
    parent: dict[int, int] = {}

    def find(v: int) -> int:
        while parent.setdefault(v, v) != v:
            parent[v] = parent[parent[v]]
            v = parent[v]
        return v

    for f in faces:
        verts = corners[int(f)].tolist()
        for v in verts[1:]:
            parent[find(v)] = find(verts[0])
    return len({find(v) for v in parent})


def signed_volume(co: np.ndarray, faces: list[np.ndarray]) -> float:
    """The volume a closed mesh encloses: positive when its faces wind outward."""
    total = 0.0
    for face in faces:
        a = co[face[0]]
        for i in range(1, len(face) - 1):
            total += float(a @ np.cross(co[face[i]], co[face[i + 1]]))
    return total / 6.0


def key_positions(key: bpy.types.ShapeKey) -> np.ndarray:
    co = np.zeros(len(key.data) * 3)
    key.data.foreach_get("co", co)
    return co.reshape(-1, 3)


def angle(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    return math.atan2(float(np.linalg.norm(np.cross(a, b))), float(a @ b))


class InsertTest(unittest.TestCase):
    @override
    def setUp(self) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)

    def test_place_on_sphere(self) -> None:
        sphere, part = uv_sphere("Ball"), box_part("Stud")
        co = positions(sphere)
        vertex = int(np.argmax(co[:, 0]))
        self.assertLess(float(np.abs(co[vertex, 1:]).max()), 1e-6)  # on the equator, on +X
        p = co[vertex]
        result = insert.place(sphere, part, (1.3 * p).tolist(), mode="SEPARATE")
        made = bpy.data.objects[result["object"]]
        self.assertIs(made.parent, sphere)
        m = world_matrix(made)
        self.assertLess(angle(m[:3, 2], p), 1e-3)  # +Z along the sphere's normal
        np.testing.assert_allclose(m[:3, 3], p, atol=1e-6)  # the attach point on the surface
        self.assertEqual((result["faces_added"], result["face_set"]), (6, None))
        self.assertTrue(result["manifold"])

        faces_before, verts_before = len(mesh_of(sphere).polygons), len(mesh_of(sphere).vertices)
        joined = insert.place(sphere, part, (1.3 * p).tolist(), mode="JOIN")
        self.assertEqual(joined["object"], "Ball")
        self.assertNotEqual(joined["id"], result["id"])
        ids, sets = face_values(sphere, "agent_insert"), face_values(sphere, ".sculpt_face_set")
        self.assertEqual(np.flatnonzero(ids == joined["id"]).tolist(), list(range(faces_before, faces_before + 6)))
        self.assertTrue(np.all(sets[faces_before:] == joined["face_set"]))
        self.assertNotIn(joined["face_set"], set(sets[:faces_before].tolist()))  # a new polygroup
        np.testing.assert_allclose(world_positions(sphere)[verts_before:], world_positions(made), atol=1e-6)
        self.assertTrue(joined["manifold"])

    def test_place_on_toon_target(self) -> None:
        """toon.setup's outline shell lies outside the surface, facing in: place reads the surface
        (Phase B review Ib)."""
        import agent

        sphere, part = uv_sphere("Ball"), box_part("Stud")
        co = positions(sphere)
        p = co[int(np.argmax(co[:, 0]))]
        plain = insert.place(sphere, part, (1.3 * p).tolist(), mode="SEPARATE")
        expected = world_matrix(bpy.data.objects[plain["object"]])
        _ = agent.toon.setup(sphere, base_color=(0.5, 0.5, 0.5, 1.0), outline_width=0.01)
        toon = insert.place(sphere, part, (1.3 * p).tolist(), mode="SEPARATE")
        np.testing.assert_allclose(world_matrix(bpy.data.objects[toon["object"]]), expected, atol=1e-6)
        modifier = agent.toon.outline_modifier(sphere)
        assert modifier is not None
        self.assertTrue(modifier.show_viewport, "the outline is shown again")

    def test_place_on_transformed_target(self) -> None:
        parent = bpy.data.objects.new("Rig", None)
        bpy.context.scene.collection.objects.link(parent)
        parent.rotation_euler = Euler((0.3, -0.5, 1.1))
        parent.location = (2.0, 1.0, -1.0)
        sphere = uv_sphere("Ellipsoid")
        sphere.parent = parent
        sphere.scale = (1.5, 0.8, 1.2)
        sphere.rotation_euler = Euler((0.0, 0.4, 0.0))
        part = box_part("Bolt")
        co = positions(sphere)
        vertex = int(np.argmax(co[:, 0]))
        m = world_matrix(sphere)
        p = m[:3, :3] @ co[vertex] + m[:3, 3]
        normal = np.linalg.inv(m[:3, :3]).T @ np.array([1.0, 0.0, 0.0])  # the ellipsoid's, at its +X tip
        normal /= np.linalg.norm(normal)
        separate = insert.place(sphere, part, (p + 0.3 * normal).tolist(), mode="SEPARATE", scale=2.0, offset=0.01)
        m = world_matrix(bpy.data.objects[separate["object"]])
        np.testing.assert_allclose(m[:3, 3], p + 0.01 * normal, atol=1e-5)  # the attach point, lifted
        self.assertLess(angle(m[:3, 2], normal), 1e-3)
        np.testing.assert_allclose(m[:3, :3].T @ m[:3, :3], 4.0 * np.eye(3), atol=1e-5)  # scale 2, no shear

        old = len(co)
        result = insert.place(sphere, part, (p + 0.3 * normal).tolist(), mode="JOIN", scale=2.0, offset=0.01)
        added = world_positions(sphere)[old:]
        local = positions(part)
        base, top = added[local[:, 2] < 1e-9].mean(axis=0), added[local[:, 2] > 1e-9].mean(axis=0)
        self.assertLess(angle(top - base, normal), 1e-3)  # +Z along the world normal
        np.testing.assert_allclose(base, p + 0.01 * normal, atol=1e-5)
        self.assertAlmostEqual(float(np.linalg.norm(top - base)), 2.0 * 0.05, places=5)  # world size, unsheared
        ends = [added[np.isclose(local[:, 1], y)].mean(axis=0) for y in (-0.15, 0.15)]
        self.assertAlmostEqual(float(np.linalg.norm(ends[1] - ends[0])), 2.0 * 0.3, places=5)
        self.assertEqual(result["faces_added"], 6)

    def test_union_is_manifold(self) -> None:
        target, part = cube("Hull"), box_part("Vent", (0.6, 0.8, 0.3))
        faces_before = len(mesh_of(target).polygons)
        result = insert.place(target, part, (0.2, 0.1, 1.5), mode="UNION", offset=-0.1)  # sunk in the top
        mesh = mesh_of(target)
        health = _agent.mesh_health(mesh, uv_map=None, self_intersections=False)
        self.assertEqual((health["non_manifold_edges"], health["boundary_edges"]), (0, 0))
        self.assertTrue(result["manifold"])
        self.assertEqual(result["faces_added"], len(mesh.polygons) - faces_before)
        self.assertGreater(result["faces_added"], 0)
        ids = face_values(target, "agent_insert")
        self.assertGreater(int((ids == result["id"]).sum()), 0)
        self.assertTrue(np.all(face_values(target, ".sculpt_face_set")[ids == result["id"]] == result["face_set"]))
        self.assertEqual(len(bpy.data.objects), 2)  # the cutter is gone
        self.assertEqual(len(target.modifiers), 0)

    def test_along_cylinder(self) -> None:
        tube, part = cylinder("Tube"), box_part("Stitch", (0.06, 0.3, 0.04))
        theta = np.linspace(0.0, math.pi, 60)
        points = np.stack([1.3 * np.cos(theta), 1.3 * np.sin(theta), np.full_like(theta, 0.5)], axis=1)
        length = math.pi * math.sin(math.pi / 256) / (math.pi / 256)  # the half 256-gon the path projects onto
        result = insert.along(tube, part, points.tolist())
        self.assertEqual(result["copies"], math.floor(length / 0.3) + 1)
        self.assertEqual(len(result["ids"]), result["copies"])
        ids = face_values(tube, "agent_insert")
        world = world_positions(tube)
        for copy in result["ids"]:
            verts = world[face_vertices(tube, np.flatnonzero(ids == copy))]
            centre = verts.mean(axis=0)
            axis = np.linalg.svd(verts - centre)[2][0]  # the box's long axis: its +Y
            at = math.atan2(centre[1], centre[0])
            tangent = np.array([-math.sin(at), math.cos(at), 0.0])
            self.assertLess(math.degrees(min(angle(axis, tangent), angle(-axis, tangent))), 1.0, copy)
        self.assertEqual(result["faces_added"], 6 * result["copies"])

        lifted = cylinder("Lifted")
        raised = insert.along(lifted, part, points.tolist(), offset=0.02)
        ids, world = face_values(lifted, "agent_insert"), world_positions(lifted)
        for copy in raised["ids"]:
            verts = world[face_vertices(lifted, np.flatnonzero(ids == copy))]
            radius = np.hypot(verts[:, 0], verts[:, 1])
            base = verts[np.argsort(radius)[:4]].mean(axis=0)  # the base's centre, on the plane under it
            self.assertAlmostEqual(float(np.hypot(base[0], base[1])), 1.02, delta=2e-3, msg=copy)

        belt = cylinder("Belt")
        chain = insert.along(belt, part, points.tolist(), deform=True, offset=0.005)
        self.assertEqual(len(chain["ids"]), 1)
        faces = np.flatnonzero(face_values(belt, "agent_insert") == chain["ids"][0])
        self.assertEqual(components(belt, faces), 1)  # one continuous chain
        health = _agent.mesh_health(mesh_of(belt), uv_map=None, self_intersections=False)
        self.assertEqual((health["non_manifold_edges"], health["boundary_edges"]), (0, 0))  # no walls inside
        self.assertLessEqual(chain["max_surface_gap"], 0.005 + 1e-3)
        plain = cylinder("Plain")  # the belt's surface before the chain
        gaps = surface_distance(plain, world_positions(belt)[face_vertices(belt, faces)])
        self.assertAlmostEqual(float(gaps.min()), 0.005, delta=1e-3)  # its base rides at the offset
        self.assertLessEqual(float(gaps.max()), 0.005 + 0.04 + 1e-3)  # and nothing stands above its height

    def test_chain_fits_curved_surface(self) -> None:
        ball, part = uv_sphere("Ball"), box_part("Strap", (0.4, 0.3, 0.04))  # wide: its sides curve down
        theta = np.linspace(0.0, math.pi, 60)
        points = np.stack([1.3 * np.cos(theta), 1.3 * np.sin(theta), np.zeros_like(theta)], axis=1)
        chain = insert.along(ball, part, points.tolist(), deform=True)
        self.assertLessEqual(chain["max_surface_gap"], 1e-3)
        faces = np.flatnonzero(face_values(ball, "agent_insert") == chain["ids"][0])
        gaps = surface_distance(uv_sphere("Plain"), world_positions(ball)[face_vertices(ball, faces)])
        self.assertLessEqual(float(gaps.max()), 0.04 + 1e-3)

    def test_mirrored_target(self) -> None:
        hull, part = cube("Hull"), box_part("Stud")
        hull.scale = (-1.0, 1.0, 1.0)  # mirrored: its top still faces +Z
        old_verts, old_faces = len(mesh_of(hull).vertices), len(mesh_of(hull).polygons)
        _ = insert.place(hull, part, (0.2, 0.1, 5.0), mode="JOIN")
        added = world_positions(hull)[old_verts:]
        self.assertAlmostEqual(float(added[:, 2].min()), 1.0, places=5)  # standing on the top face
        self.assertAlmostEqual(float(added[:, 2].max()), 1.05, places=5)  # and out of it
        self.assertGreater(signed_volume(positions(hull), polygons(mesh_of(hull))[old_faces:]), 0.0)  # faces out

        vent = cube("Vent")
        vent.scale = (-1.0, 1.0, 1.0)
        result = insert.place(vent, box_part("Box", (0.6, 0.8, 0.3)), (0.2, 0.1, 1.5), mode="UNION", offset=-0.1)
        self.assertTrue(result["manifold"])
        self.assertAlmostEqual(signed_volume(positions(vent), polygons(mesh_of(vent))), 8.0 + 0.6 * 0.8 * 0.2, places=4)

        tube = cylinder("Tube")
        tube.scale = (-1.0, 1.0, 1.0)
        theta = np.linspace(0.0, math.pi, 60)
        points = np.stack([1.3 * np.cos(theta), 1.3 * np.sin(theta), np.full_like(theta, 0.5)], axis=1)
        faces_before = len(mesh_of(tube).polygons)
        chain = insert.along(tube, box_part("Strap", (0.06, 0.3, 0.04)), points.tolist(), deform=True, offset=0.005)
        self.assertLessEqual(chain["max_surface_gap"], 0.005 + 1e-3)
        self.assertGreater(signed_volume(positions(tube), polygons(mesh_of(tube))[faces_before:]), 0.0)

    def test_chain_closes_any_part(self) -> None:
        theta = np.linspace(0.0, math.pi, 60)
        points = np.stack([1.3 * np.cos(theta), 1.3 * np.sin(theta), np.full_like(theta, 0.5)], axis=1)
        triangulated = box_part("Tris", (0.06, 0.3, 0.04))  # its end walls are two triangles each
        mesh = mesh_of(triangulated)
        bm = bmesh.new()
        bm.from_mesh(mesh)
        _ = bmesh.ops.triangulate(bm, faces=bm.faces[:])
        bm.to_mesh(mesh)
        bm.free()
        mirrored = box_part("Mirrored", (0.06, 0.3, 0.04))
        mirrored.scale = (-1.0, 1.0, 1.0)
        for part in (triangulated, mirrored):
            belt = cylinder(f"Belt{part.name}")
            faces_before = len(mesh_of(belt).polygons)
            chain = insert.along(belt, part, points.tolist(), deform=True)
            health = _agent.mesh_health(mesh_of(belt), uv_map=None, self_intersections=False)
            self.assertEqual((health["non_manifold_edges"], health["boundary_edges"]), (0, 0), part.name)
            faces = polygons(mesh_of(belt))[faces_before:]
            self.assertEqual(len(faces), chain["faces_added"])
            self.assertGreater(signed_volume(positions(belt), faces), 0.0, part.name)  # facing out

    def test_join_keeps_shape_keys(self) -> None:
        target, part = cube("Face"), box_part("Nose")
        _ = target.shape_key_add(name="Basis")
        smile = target.shape_key_add(name="Smile", from_mix=False)
        assert smile is not None
        old = len(mesh_of(target).vertices)
        moved = key_positions(smile)
        moved[moved[:, 2] > 0.9, 2] += 0.3
        smile.data.foreach_set("co", moved.ravel())
        keys = mesh_of(target).shape_keys
        assert keys is not None
        before = {k.name: key_positions(k) for k in keys.key_blocks}
        _ = insert.place(target, part, (0.0, 0.0, 1.5), mode="JOIN")
        keys = mesh_of(target).shape_keys
        assert keys is not None
        count = len(mesh_of(target).vertices)
        self.assertEqual(count, old + len(positions(part)))
        basis = key_positions(keys.key_blocks["Basis"])
        for key in keys.key_blocks:
            co = key_positions(key)
            self.assertEqual(len(co), count, key.name)
            np.testing.assert_allclose(co[:old], before[key.name], err_msg=key.name)  # old points as they were
            np.testing.assert_allclose(co[old:], basis[old:], err_msg=key.name)  # the part at its basis place
        with self.assertRaisesRegex(ValueError, "Basis, Smile"):
            _ = insert.place(target, part, (0.0, 0.0, 1.5), mode="UNION")
        self.assertEqual(len(mesh_of(target).vertices), count)
        self.assertEqual(len(bpy.data.objects), 2)


if __name__ == "__main__":
    unittest.main()
