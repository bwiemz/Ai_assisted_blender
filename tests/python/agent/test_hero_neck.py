# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false

"""Joining the hero's head to its body at the neck (agent.hero.base.join_neck)."""

import math
import unittest
from typing import Any, cast, override

import bmesh
import bpy
import numpy as np
import numpy.typing as npt
from agent import hero, parts

Floats = npt.NDArray[np.float64]


def mesh_of(obj: bpy.types.Object) -> bpy.types.Mesh:
    mesh = obj.data
    assert isinstance(mesh, bpy.types.Mesh)
    return mesh


def positions(obj: bpy.types.Object, key: str | None = None) -> Floats:
    mesh = mesh_of(obj)
    co = np.zeros(len(mesh.vertices) * 3)
    if key is None:
        mesh.vertices.foreach_get("co", co)
    else:
        keys = mesh.shape_keys
        assert keys is not None
        keys.key_blocks[key].data.foreach_get("co", co)
    return co.reshape(-1, 3)


def add_object(name: str, bm: bmesh.types.BMesh) -> bpy.types.Object:
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    scene = bpy.context.scene
    assert scene is not None
    scene.collection.objects.link(obj)
    return obj


def cylinder(segments: int, *, rows: int = 4, radius: float = 0.5, height: float = 1.0) -> bpy.types.Object:
    """A body: a tube of ``segments`` around and ``rows`` high, capped at z = 0 and open at the top."""
    bm = bmesh.new()
    ring = bmesh.ops.create_circle(bm, segments=segments, radius=radius, cap_ends=False)["verts"]
    edges = list({edge for vert in ring for edge in vert.link_edges})
    for _ in range(rows):
        made = bmesh.ops.extrude_edge_only(bm, edges=edges)["geom"]
        verts = [item for item in made if isinstance(item, bmesh.types.BMVert)]
        _ = bmesh.ops.translate(bm, verts=verts, vec=(0.0, 0.0, height / rows))
        edges = [item for item in made if isinstance(item, bmesh.types.BMEdge)
                 and all(vert in set(verts) for vert in item.verts)]
    bottom = [edge for edge in bm.edges if edge.is_boundary and all(abs(v.co.z) < 1e-6 for v in edge.verts)]
    _ = bmesh.ops.holes_fill(bm, edges=bottom, sides=0)
    _ = bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    return add_object("Body", bm)


def dome(segments: int, *, radius: float = 0.6, bands: int = 24, open_bands: int = 10) -> bpy.types.Object:
    """A head: a UV sphere of ``segments`` around, its bottom ``open_bands`` bands removed (a neck
    loop of ``segments`` vertices, 75 degrees up from the bottom pole), sitting well above the body."""
    bm = bmesh.new()
    _ = bmesh.ops.create_uvsphere(bm, u_segments=segments, v_segments=bands, radius=radius)
    cut = -radius * math.cos(math.pi * open_bands / bands) + 1e-6
    _ = bmesh.ops.delete(bm, geom=[f for f in bm.faces if all(v.co.z < cut for v in f.verts)], context='FACES')
    _ = bmesh.ops.translate(bm, verts=list(bm.verts), vec=(0.1, 0.05, 2.0))
    return add_object("Head", bm)


def neck_rings(obj: bpy.types.Object, loop: set[int]) -> npt.NDArray[np.int64]:
    """Each vertex's distance in edges from ``loop``."""
    mesh = mesh_of(obj)
    edges = np.zeros(len(mesh.edges) * 2, dtype=np.int64)
    mesh.edges.foreach_get("vertices", edges)
    links: dict[int, list[int]] = {}
    for a, b in edges.reshape(-1, 2).tolist():
        links.setdefault(a, []).append(b)
        links.setdefault(b, []).append(a)
    far = np.full(len(mesh.vertices), 10**6, dtype=np.int64)
    front = sorted(loop)
    far[front] = 0
    while front:
        step: list[int] = []
        for vert in front:
            for other in links.get(vert, ()):
                if far[other] > far[vert] + 1:
                    far[other] = far[vert] + 1
                    step.append(other)
        front = step
    return far


def boundary_verts(obj: bpy.types.Object) -> set[int]:
    bm = bmesh.new()
    try:
        bm.from_mesh(mesh_of(obj))
        return {v.index for e in bm.edges if e.is_boundary for v in e.verts}
    finally:
        bm.free()


def similarity(source: Floats, target: Floats) -> tuple[float, Floats, Floats]:
    """The least-squares scale, rotation and translation taking ``source`` to ``target`` (Umeyama)."""
    mean_s, mean_t = source.mean(axis=0), target.mean(axis=0)
    s, t = source - mean_s, target - mean_t
    u, sigma, vt = np.linalg.svd(t.T @ s / len(source))
    sign = np.diag([1.0, 1.0, float(np.sign(np.linalg.det(u @ vt)))])
    rotation = u @ sign @ vt
    scale = float(np.trace(np.diag(sigma) @ sign) / (s * s).sum(axis=1).mean())
    return scale, rotation, mean_t - scale * rotation @ mean_s


def topology(obj: bpy.types.Object) -> dict[str, Any]:
    bm = bmesh.new()
    try:
        bm.from_mesh(mesh_of(obj))
        return {
            "boundary": sum(e.is_boundary for e in bm.edges),
            "non_manifold": sum(not e.is_manifold for e in bm.edges),
            "flipped": sum(not e.is_contiguous for e in bm.edges if e.is_manifold),
            "sides": sorted({len(f.verts) for f in bm.faces}),
            "islands": _islands(bm),
        }
    finally:
        bm.free()


def triangles(obj: bpy.types.Object) -> int:
    return sum(face.loop_total == 3 for face in mesh_of(obj).polygons)


def face_verts(obj: bpy.types.Object) -> list[list[int]]:
    """Each face's vertices."""
    mesh = mesh_of(obj)
    starts = np.zeros(len(mesh.polygons), dtype=np.int64)
    mesh.polygons.foreach_get("loop_start", starts)
    corners = np.zeros(len(mesh.loops), dtype=np.int64)
    mesh.loops.foreach_get("vertex_index", corners)
    ends = [*starts[1:].tolist(), len(corners)]
    return [corners[a:b].tolist() for a, b in zip(starts.tolist(), ends, strict=True)]


def _islands(bm: bmesh.types.BMesh) -> int:
    seen: set[int] = set()
    count = 0
    for start in bm.verts:
        if start.index in seen:
            continue
        count += 1
        seen.add(start.index)
        stack = [start]
        while stack:
            for edge in stack.pop().link_edges:
                for vert in edge.verts:
                    if vert.index not in seen:
                        seen.add(vert.index)
                        stack.append(vert)
    return count


class JoinNeckTest(unittest.TestCase):
    @override
    def setUp(self) -> None:
        _ = bpy.ops.wm.read_factory_settings(use_empty=True)

    def joined(self, result: dict[str, Any]) -> bpy.types.Object:
        obj = bpy.data.objects[cast(str, result["object"])]
        self.assertEqual(obj.type, "MESH")
        return obj

    def test_join_mismatched_loops(self) -> None:
        """A 16-vertex tube and a 24-vertex dome (and the other way round, and an odd difference)
        join into one closed, consistently wound island whose seam shades smoothly; only the body
        and head parts and a neck between them, and the weights blend across the neck."""
        for body_n, head_n in ((16, 24), (24, 16), (16, 21)):
            with self.subTest(body=body_n, head=head_n):
                _ = bpy.ops.wm.read_factory_settings(use_empty=True)
                body, head = cylinder(body_n), dome(head_n)
                body.vertex_groups.new(name="spine").add(list(range(len(mesh_of(body).vertices))), 1.0, 'REPLACE')
                head.vertex_groups.new(name="head").add(list(range(len(mesh_of(head).vertices))), 1.0, 'REPLACE')
                result = hero.base.join_neck(body, head)
                self.assertEqual(sorted(result), ["gap", "loop_count", "max_normal_angle", "object"])
                obj = self.joined(result)
                self.assertEqual(obj.name, "Hero")
                self.assertEqual(result["loop_count"], max(body_n, head_n))
                found = topology(obj)
                self.assertEqual((found["boundary"], found["non_manifold"], found["flipped"], found["islands"]),
                                 (0, 0, 0, 1), found)
                self.assertEqual(found["sides"], [3, 4, body_n])  # the dome's pole, quads, the tube's cap
                # The cuts make quads only, but for an odd difference's one triangle.
                self.assertEqual(triangles(obj), triangles(head) + (head_n - body_n) % 2)
                self.assertLess(result["max_normal_angle"], 10.0)
                self.assertLess(result["gap"], 1e-4)
                summary = {p["name"]: p["faces"] for p in parts.summary(obj)["parts"]}
                self.assertEqual(sorted(summary), ["body", "head", "neck"])
                self.assertEqual(summary["neck"], max(body_n, head_n) * 3)  # rings=2: three rows
                # The neck's vertices blend the two sides' groups: weights in (0, 1) summing to 1.
                mesh = mesh_of(obj)
                spine, head_group = obj.vertex_groups["spine"].index, obj.vertex_groups["head"].index
                neck = set(cast(list[int], parts.faces_of(obj, "neck").tolist()))
                faces = face_verts(obj)
                inner = {v for f in neck for v in faces[f]} - {
                    v for f, verts in enumerate(faces) if f not in neck for v in verts}
                self.assertEqual(len(inner), max(body_n, head_n) * 2)
                for vert in inner:
                    weights = {g.group: g.weight for g in mesh.vertices[vert].groups}
                    self.assertAlmostEqual(weights.get(spine, 0.0) + weights.get(head_group, 0.0), 1.0, places=5)
                    self.assertTrue(0.0 < weights.get(spine, 0.0) < 1.0, weights)
                # The inputs are left as they were.
                self.assertEqual(len(mesh_of(body).vertices), body_n * 5)
                self.assertIn(body.name, bpy.data.objects)
                self.assertIn(head.name, bpy.data.objects)

    def test_join_keeps_head_shape(self) -> None:
        """The head's vertices more than 3 rings from its neck move only by one scale, rotation
        and translation; so do they in every body key, which also carries the neck ring's motion
        onto the head."""
        for body_n, head_n in ((16, 24), (24, 16)):
            with self.subTest(body=body_n, head=head_n):
                _ = bpy.ops.wm.read_factory_settings(use_empty=True)
                body, head = cylinder(body_n), dome(head_n)
                _ = body.shape_key_add(name="Basis")
                lift = body.shape_key_add(name="build_height")
                co = positions(body)
                lift.data.foreach_set("co", (co + np.outer(co[:, 2], (0.0, 0.0, 0.2))).ravel())
                original = positions(head)
                far = neck_rings(head, boundary_verts(head)) > 3
                self.assertGreater(int(far.sum()), 100)
                mesh = mesh_of(head)
                stored = mesh.attributes.new("probe_co", 'FLOAT_VECTOR', 'POINT')
                assert isinstance(stored, bpy.types.FloatVectorAttribute)
                stored.data.foreach_set("vector", original.ravel())
                marked = mesh.attributes.new("probe_far", 'FLOAT', 'POINT')
                assert isinstance(marked, bpy.types.FloatAttribute)
                marked.data.foreach_set("value", far.astype(np.float64))
                obj = self.joined(hero.base.join_neck(body, head))
                joined = mesh_of(obj)
                was = np.zeros(len(joined.vertices) * 3)
                cast(Any, joined.attributes["probe_co"]).data.foreach_get("vector", was)
                mark = np.zeros(len(joined.vertices))
                cast(Any, joined.attributes["probe_far"]).data.foreach_get("value", mark)
                keep = mark > 0.999
                self.assertEqual(int(keep.sum()), int(far.sum()))
                source = was.reshape(-1, 3)[keep]
                now = positions(obj)
                scale, rotation, move = similarity(source, now[keep])
                self.assertGreater(scale, 0.5)
                np.testing.assert_allclose(source @ (scale * rotation).T + move, now[keep], atol=1e-5)
                # The key moves the neck ring up by 0.2 (it is at z = 1): the head goes with it.
                keys = mesh_of(obj).shape_keys
                assert keys is not None
                self.assertEqual([k.name for k in keys.key_blocks], ["Basis", "build_height"])
                np.testing.assert_allclose(positions(obj, "Basis"), now, atol=1e-6)
                np.testing.assert_allclose(positions(obj, "build_height")[keep], now[keep] + (0.0, 0.0, 0.2), atol=1e-5)

    def test_join_real_base(self) -> None:
        """The bundled MPFB2 body and Human Base Meshes head join with a smooth, closed neck, and
        every build key carries the head with the neck ring."""
        body, head = hero.base.load("BODY"), hero.base.load("HEAD")
        result = hero.base.join_neck(body, head, name="RealHero")
        obj = self.joined(result)
        self.assertEqual(obj.name, "RealHero")
        self.assertEqual(result["loop_count"], 42)
        self.assertLess(result["max_normal_angle"], 10.0)
        self.assertLess(result["gap"], 1e-4)
        found = topology(obj)
        self.assertEqual((found["boundary"], found["non_manifold"], found["flipped"], found["islands"]),
                         (0, 0, 0, 1), found)
        self.assertEqual(found["sides"], [4])
        keys = mesh_of(obj).shape_keys
        assert keys is not None
        body_keys = mesh_of(body).shape_keys
        assert body_keys is not None
        self.assertEqual([k.name for k in keys.key_blocks], [k.name for k in body_keys.key_blocks])
        faces = face_verts(obj)
        head_verts = sorted({v for f in cast(list[int], parts.faces_of(obj, "head").tolist()) for v in faces[f]})
        basis = positions(obj)
        for block in keys.key_blocks[1:]:
            with self.subTest(key=block.name):
                moved = positions(obj, block.name)[head_verts] - basis[head_verts]
                np.testing.assert_allclose(moved, np.broadcast_to(moved[0], moved.shape), atol=1e-6)

    def test_join_refuses(self) -> None:
        """Wrong inputs are refused naming the argument, and leave the scene as it was."""
        body, head = cylinder(16), dome(24)
        closed = add_object("Closed", _sphere())
        empty = bpy.data.objects.new("Empty", None)
        counts = (len(bpy.data.objects), len(bpy.data.meshes))
        cases: list[tuple[dict[str, Any], type[Exception], str]] = [
            ({"body": empty, "head": head}, TypeError, "body"),
            ({"body": body, "head": "Head"}, TypeError, "head"),
            ({"body": body, "head": body}, ValueError, "head"),
            ({"body": body, "head": closed}, ValueError, "head.*open"),
            ({"body": closed, "head": head}, ValueError, "body.*open"),
            ({"body": body, "head": head, "rings": -1}, ValueError, "rings"),
            ({"body": body, "head": head, "rings": 1.5}, TypeError, "rings"),
            ({"body": body, "head": head, "name": ""}, TypeError, "name"),
        ]
        for kwargs, error, pattern in cases:
            with self.subTest(case=pattern), self.assertRaisesRegex(error, pattern):
                _ = hero.base.join_neck(**kwargs)
        _ = head.shape_key_add(name="Basis")
        with self.assertRaisesRegex(ValueError, "head.*shape keys"):
            _ = hero.base.join_neck(body, head)
        self.assertEqual((len(bpy.data.objects), len(bpy.data.meshes)), counts)


def _sphere() -> bmesh.types.BMesh:
    bm = bmesh.new()
    _ = bmesh.ops.create_uvsphere(bm, u_segments=12, v_segments=6, radius=0.5)
    return bm


if __name__ == "__main__":
    _ = unittest.main()
