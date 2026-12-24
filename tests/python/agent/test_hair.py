# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""``agent.hair``: anime hair ribbons and clumps from guides, their check and their bone chains."""

import contextlib
import io
import math
import shutil
import tempfile
import unittest
from collections import deque
from pathlib import Path
from typing import override
from unittest import mock

import agent
import bpy
import numpy as np
from agent import rig
from mathutils import Vector
from test_skin import armature

CENTER = np.array([0.0, 0.0, 1.6])
RADIUS = 0.1


def guide_points(count: int = 30, points: int = 12) -> list[np.ndarray]:
    """``count`` world-space guides rooted on a sphere of ``RADIUS`` around ``CENTER``: each leaves
    the scalp and sweeps 90 degrees down its side, 0.12 farther out at the tip."""
    out: list[np.ndarray] = []
    for i in range(count):
        theta0 = math.radians(15.0 + 60.0 * (i + 0.5) / count)
        phi = math.radians(137.5 * i)
        s = np.linspace(0.0, 1.0, points)
        theta = theta0 + math.radians(90.0) * s
        rho = RADIUS + 0.12 * s
        out.append(CENTER + rho[:, None] * np.stack(
            [np.sin(theta) * math.cos(phi), np.sin(theta) * math.sin(phi), np.cos(theta)], axis=1))
    return out


def hair_curves(world: list[np.ndarray], scale: float = 2.0) -> bpy.types.Object:
    """A hair ``Curves`` object holding ``world`` guides, with its object scaled ``scale`` times."""
    curves = bpy.data.hair_curves.new("Guides")
    curves.add_curves([len(g) for g in world])
    co = np.concatenate(world) / scale
    curves.position_data.foreach_set("vector", co.astype(np.float32).ravel())
    obj = bpy.data.objects.new("Guides", curves)
    bpy.context.collection.objects.link(obj)
    obj.scale = (scale, scale, scale)
    bpy.context.view_layer.update()
    return obj


def scalp() -> bpy.types.Object:
    bpy.ops.mesh.primitive_uv_sphere_add(segments=32, ring_count=16, radius=RADIUS, location=tuple(CENTER))
    obj = bpy.context.active_object
    assert obj is not None
    obj.name = "Head"
    return obj



def image_values(image: bpy.types.Image) -> np.ndarray:
    size = np.zeros(2, dtype=np.int32)
    image.size.foreach_get(size)
    values = np.zeros(int(size[0]) * int(size[1]) * image.channels, dtype=np.float32)
    image.pixels.foreach_get(values)
    return values


def reloaded_pixels(images: list[bpy.types.Image]) -> dict[str, np.ndarray]:
    """Each image's pixels after the file is saved and opened again: what the user gets back."""
    names = [image.name for image in images]
    with tempfile.TemporaryDirectory() as folder:
        path = str(Path(folder) / "saved.blend")
        _ = bpy.ops.wm.save_as_mainfile(filepath=path)
        _ = bpy.ops.wm.open_mainfile(filepath=path)
        return {name: image_values(bpy.data.images[name]) for name in names}

def mesh_of(obj: bpy.types.Object) -> bpy.types.Mesh:
    mesh = obj.data
    assert isinstance(mesh, bpy.types.Mesh)
    return mesh


def world_co(obj: bpy.types.Object) -> np.ndarray:
    mesh = mesh_of(obj)
    co = np.zeros(len(mesh.vertices) * 3)
    mesh.vertices.foreach_get("co", co)
    m = np.array(obj.matrix_world)
    return co.reshape(-1, 3) @ m[:3, :3].T + m[:3, 3]


def point_float(obj: bpy.types.Object, name: str) -> np.ndarray:
    attribute = mesh_of(obj).attributes[name]
    assert isinstance(attribute, bpy.types.FloatAttribute)
    assert attribute.domain == 'POINT'
    out = np.zeros(len(attribute.data))
    attribute.data.foreach_get("value", out)
    return out


def point_vector(obj: bpy.types.Object, name: str) -> np.ndarray:
    attribute = mesh_of(obj).attributes[name]
    assert isinstance(attribute, bpy.types.FloatVectorAttribute)
    assert attribute.domain == 'POINT'
    out = np.zeros(len(attribute.data) * 3)
    attribute.data.foreach_get("vector", out)
    return out.reshape(-1, 3)


def face_strand(obj: bpy.types.Object) -> np.ndarray:
    attribute = mesh_of(obj).attributes["hair_strand"]
    assert isinstance(attribute, bpy.types.IntAttribute)
    assert attribute.domain == 'FACE'
    out = np.zeros(len(attribute.data), dtype=np.int32)
    attribute.data.foreach_get("value", out)
    return out


def edges_of(obj: bpy.types.Object) -> np.ndarray:
    mesh = mesh_of(obj)
    edges = np.zeros(len(mesh.edges) * 2, dtype=np.int32)
    mesh.edges.foreach_get("vertices", edges)
    return edges.reshape(-1, 2)


def corner_uvs(obj: bpy.types.Object, uv_map: str = "UVMap") -> tuple[np.ndarray, np.ndarray]:
    """Each corner's UV in ``uv_map``, and its vertex."""
    mesh = mesh_of(obj)
    layer = mesh.uv_layers[uv_map]
    uv = np.zeros(len(mesh.loops) * 2)
    layer.uv.foreach_get("vector", uv)
    verts = np.zeros(len(mesh.loops), dtype=np.int32)
    mesh.loops.foreach_get("vertex_index", verts)
    return uv.reshape(-1, 2), verts


def face_sizes(obj: bpy.types.Object) -> np.ndarray:
    mesh = mesh_of(obj)
    sizes = np.zeros(len(mesh.polygons), dtype=np.int32)
    mesh.polygons.foreach_get("loop_total", sizes)
    return sizes


def vertex_strand(obj: bpy.types.Object) -> np.ndarray:
    """Each vertex's strand, from the faces around it."""
    mesh = mesh_of(obj)
    corners = np.zeros(len(mesh.loops), dtype=np.int32)
    mesh.loops.foreach_get("vertex_index", corners)
    out = np.full(len(mesh.vertices), -1)
    out[corners] = np.repeat(face_strand(obj), face_sizes(obj))
    return out


def strand_roots(obj: bpy.types.Object) -> list[np.ndarray]:
    """Each strand's root: the middle of its vertices at root distance 0, in strand order."""
    co = world_co(obj)
    distance = point_float(obj, "hair_root_distance")
    strand = vertex_strand(obj)
    return [co[(strand == s) & (distance < 1e-6)].mean(axis=0) for s in range(strand.max() + 1)]


def polyline_length(points: np.ndarray) -> float:
    return float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())


class GuidesTest(unittest.TestCase):
    @override
    def setUp(self) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)

    def test_guides_world_space_root_first(self) -> None:
        world = guide_points(3)
        got = agent.hair.guides(hair_curves(world, scale=2.0))
        self.assertEqual(len(got), 3)
        for g, w in zip(got, world, strict=True):
            np.testing.assert_allclose(g, w, atol=1e-5)
        # A legacy curve object: each spline, evaluated (a Bezier at its resolution), in world space.
        curve = bpy.data.curves.new("Bez", 'CURVE')
        curve.dimensions = '3D'
        for x in (0.0, 0.2):
            spline = curve.splines.new('BEZIER')
            spline.bezier_points.add(1)
            top, bottom = spline.bezier_points
            top.co, top.handle_left, top.handle_right = (x, 0.0, 2.0), (x, 0.0, 7 / 3), (x, 0.0, 5 / 3)
            bottom.co, bottom.handle_left, bottom.handle_right = (x, 0.0, 1.0), (x, 0.0, 4 / 3), (x, 0.0, 2 / 3)
            spline.resolution_u = 6
        legacy = bpy.data.objects.new("Bez", curve)
        bpy.context.collection.objects.link(legacy)
        legacy.location = (0.5, 0.0, 0.0)
        bpy.context.view_layer.update()
        got = agent.hair.guides(legacy)
        self.assertEqual(len(got), 2)
        for g, x in zip(got, (0.5, 0.7), strict=True):
            self.assertEqual(g.shape, (7, 3))
            np.testing.assert_allclose(g[0], (x, 0.0, 2.0), atol=1e-5)
            np.testing.assert_allclose(g[-1], (x, 0.0, 1.0), atol=1e-5)
        # Point lists, as given.
        got = agent.hair.guides([[(0, 0, 1), (0, 0, 0.5)], [(1, 0, 1), (1, 0, 0.8), (1, 0, 0.6)]])
        self.assertEqual([g.shape for g in got], [(2, 3), (3, 3)])

    def test_bad_guides_name_themselves(self) -> None:
        with self.assertRaisesRegex(ValueError, "guide 1 .*at least 2"):
            agent.hair.guides([[(0, 0, 1), (0, 0, 0)], [(1, 0, 0)]])
        with self.assertRaisesRegex(ValueError, "guide 0 .*no length"):
            agent.hair.guides([[(0, 0, 1), (0, 0, 1)]])
        with self.assertRaisesRegex(ValueError, "no guides"):
            agent.hair.guides([])
        bpy.ops.mesh.primitive_cube_add()
        cube = bpy.context.active_object
        assert cube is not None
        with self.assertRaisesRegex(TypeError, "source"):
            agent.hair.guides(cube)

    def test_cyclic_spline_keeps_its_closing_segment(self) -> None:
        curve = bpy.data.curves.new("Loop", 'CURVE')
        curve.dimensions = '3D'
        spline = curve.splines.new('POLY')
        spline.points.add(3)
        square = [(0.0, 0.0, 1.0), (0.1, 0.0, 1.0), (0.1, 0.0, 0.9), (0.0, 0.0, 0.9)]
        for point, co in zip(spline.points, square, strict=True):
            point.co = (*co, 1.0)
        spline.use_cyclic_u = True
        obj = bpy.data.objects.new("Loop", curve)
        bpy.context.collection.objects.link(obj)
        (got,) = agent.hair.guides(obj)
        np.testing.assert_allclose(got, [*square, square[0]], atol=1e-6)

    def test_an_objects_curves_of_one_point_are_skipped_with_a_note(self) -> None:
        curve = bpy.data.curves.new("Some", 'CURVE')
        curve.dimensions = '3D'
        lone = curve.splines.new('POLY')
        lone.points[0].co = (1.0, 0.0, 1.0, 1.0)
        pair = curve.splines.new('POLY')
        pair.points.add(1)
        pair.points[0].co, pair.points[1].co = (0.0, 0.0, 1.0, 1.0), (0.0, 0.0, 0.5, 1.0)
        legacy = bpy.data.objects.new("Some", curve)
        bpy.context.collection.objects.link(legacy)
        hairs = hair_curves([np.array([(0.0, 0.0, 1.0), (0.0, 0.0, 0.9), (0.0, 0.0, 0.8)]),
                             np.array([(1.0, 0.0, 1.0)])], scale=1.0)
        for obj, tip in ((legacy, (0.0, 0.0, 0.5)), (hairs, (0.0, 0.0, 0.8))):
            with self.subTest(obj=obj.name):
                with contextlib.redirect_stdout(io.StringIO()) as out:
                    got = agent.hair.guides(obj)
                self.assertEqual(len(got), 1)
                np.testing.assert_allclose(got[0][-1], tip, atol=1e-6)
                self.assertIn(f"skipped 1 of the 2 curves of {obj.name!r}", out.getvalue())
        curve.splines.remove(pair)
        with contextlib.redirect_stdout(io.StringIO()), self.assertRaisesRegex(ValueError, "no guides.*'Some'"):
            agent.hair.guides(legacy)


class StrandsTest(unittest.TestCase):
    @override
    def setUp(self) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)

    def test_an_objects_strands_keep_their_curves_indices(self) -> None:
        """``hair_strand`` is each strand's curve in the object: a curve ``guides`` skips leaves a gap."""
        hairs = hair_curves([np.array([(1.0, 0.0, 1.0)]),  # one point: skipped
                             np.array([(0.0, 0.0, 1.0), (0.0, 0.0, 0.9), (0.0, 0.0, 0.8)])], scale=1.0)
        with contextlib.redirect_stdout(io.StringIO()):
            hair = agent.hair.strands(hairs)
        self.assertEqual(sorted(set(face_strand(hair).tolist())), [1])

    def test_ribbons_from_curves(self) -> None:
        world = guide_points(30)
        head = scalp()
        guides_obj = hair_curves(world, scale=2.0)
        bpy.context.view_layer.objects.active = guides_obj
        selected = sorted(o.name for o in bpy.context.selected_objects)
        hair = agent.hair.strands(agent.hair.guides(guides_obj), scalp=head)
        # The scene's selection and active object are left as they were.
        self.assertEqual(sorted(o.name for o in bpy.context.selected_objects), selected)
        self.assertEqual(bpy.context.view_layer.objects.active, guides_obj)

        strand = face_strand(hair)
        self.assertEqual(sorted(set(strand.tolist())), list(range(30)))
        segments = [math.ceil(polyline_length(w) / 0.02) for w in world]
        self.assertEqual(len(mesh_of(hair).polygons), sum(segments))
        self.assertEqual(np.bincount(strand).tolist(), segments)
        sizes = face_sizes(hair)
        self.assertEqual(int((sizes == 3).sum()), 30, "a zero tip width ends each strand in one triangle")

        co = world_co(hair)
        tangent = point_vector(hair, "hair_tangent")
        distance = point_float(hair, "hair_root_distance")
        np.testing.assert_allclose(np.linalg.norm(tangent, axis=1), 1.0, atol=1e-5)
        self.assertAlmostEqual(float(distance.min()), 0.0)
        self.assertAlmostEqual(float(distance.max()), 1.0)
        edges = edges_of(hair)
        along = distance[edges[:, 1]] - distance[edges[:, 0]]
        rising = np.where(along[:, None] > 0, edges, edges[:, ::-1])[np.abs(along) > 1e-6]
        step = co[rising[:, 1]] - co[rising[:, 0]]
        step /= np.linalg.norm(step, axis=1)[:, None]
        self.assertGreater(float(np.einsum("ij,ij->i", tangent[rising[:, 0]], step).min()), 0.99)
        uv, verts = corner_uvs(hair)
        np.testing.assert_allclose(uv[:, 1], distance[verts], atol=1e-5)  # v runs root (0) to tip (1)
        self.assertGreaterEqual(float(uv[:, 0].min()), -1e-6)
        self.assertLessEqual(float(uv[:, 0].max()), 1.0 + 1e-6)

        report = agent.hair.check(hair, head)
        self.assertEqual(report["penetrating_vertices"], 0)
        self.assertEqual(report["strands_affected"], 0)
        self.assertEqual(agent.hair.check(hair, head, min_offset=0.0015)["penetrating_vertices"], 0)
        # The roots sit on the scalp, offset along its normal (the head is unscaled: object-space
        # distances are world ones).
        to_head = head.matrix_world.inverted()
        for root in strand_roots(hair):
            local = to_head @ Vector(root.tolist())
            found, nearest, _normal, _index = head.closest_point_on_mesh(local)
            self.assertTrue(found)
            self.assertAlmostEqual((local - nearest).length, 0.002, delta=2e-4)

    def test_ribbon_faces_away_from_scalp(self) -> None:
        head = scalp()
        hair = agent.hair.strands(guide_points(30), scalp=head)
        mesh = mesh_of(hair)
        normals = np.zeros(len(mesh.polygons) * 3)
        mesh.polygons.foreach_get("normal", normals)
        centers = np.zeros(len(mesh.polygons) * 3)
        mesh.polygons.foreach_get("center", centers)
        out = centers.reshape(-1, 3) - CENTER
        out /= np.linalg.norm(out, axis=1)[:, None]
        facing = np.einsum("ij,ij->i", normals.reshape(-1, 3), out)
        self.assertGreater(float(np.median(facing)), 0.8, "ribbons lie along the head, front side out")

    def test_clump_closed_and_tiles(self) -> None:
        guides = guide_points(30)

        def tiles_of(hair: bpy.types.Object) -> list[tuple[int, int]]:
            uv, verts = corner_uvs(hair)
            strand = vertex_strand(hair)[verts]
            out: list[tuple[int, int]] = []
            for s in range(30):
                mine = uv[strand == s]
                col, row = np.floor(mine.min(axis=0) * (4, 2) + 1e-6).astype(int).tolist()
                self.assertTrue(np.all(mine >= (col / 4 - 1e-6, row / 2 - 1e-6)), f"strand {s}")
                self.assertTrue(np.all(mine <= ((col + 1) / 4 + 1e-6, (row + 1) / 2 + 1e-6)), f"strand {s}")
                out.append((col, row))
            return out

        first = agent.hair.strands(guides, kind="CLUMP", sides=6, tiles=(4, 2), seed=3)
        mesh = mesh_of(first)
        edges = edges_of(first)
        key_index = {tuple(sorted(e)): i for i, e in enumerate(edges.tolist())}
        faces_per_edge = np.zeros(len(edges), dtype=np.int32)
        for poly in mesh.polygons:
            for key in poly.edge_keys:
                faces_per_edge[key_index[tuple(sorted(key))]] += 1
        self.assertEqual(int(faces_per_edge.max()), 2, "no edge has more than two faces")
        boundary = edges[faces_per_edge == 1]
        strand = vertex_strand(first)
        distance = point_float(first, "hair_root_distance")
        self.assertEqual(np.bincount(strand[boundary[:, 0]], minlength=30).tolist(), [6] * 30)
        self.assertTrue(np.all(distance[boundary] < 1e-6), "only the root ring is open")
        tiles = tiles_of(first)
        self.assertGreater(len(set(tiles)), 1, "strands are spread over the tiles")
        again = agent.hair.strands(guides, kind="CLUMP", sides=6, tiles=(4, 2), seed=3)
        self.assertEqual(tiles_of(again), tiles)
        self.assertNotEqual(tiles_of(agent.hair.strands(guides, kind="CLUMP", tiles=(4, 2), seed=4)), tiles)

    def test_thick_and_twisted_strands_stay_out_of_the_scalp(self) -> None:
        # The offset holds for the strand's surface, not only its middle: a clump's lens reaches
        # half its thickness towards the scalp, a ribbon twisted on edge half its width.
        head = scalp()
        for kwargs in ({"kind": "CLUMP", "width": 0.03}, {"kind": "CLUMP", "width": 0.03, "twist": 90.0},
                       {"width": 0.03, "twist": 90.0}):
            with self.subTest(**{k: str(v) for k, v in kwargs.items()}):
                hair = agent.hair.strands(guide_points(30), scalp=head, **kwargs)  # pyright: ignore[reportArgumentType]
                self.assertEqual(agent.hair.check(hair, head, min_offset=0.0015)["penetrating_vertices"], 0)

    def test_mirrored_scalp(self) -> None:
        # A head mirrored by a negative scale: its faces wind the other way in world space.
        head = scalp()
        head.scale = (-1.0, 1.0, 1.0)
        bpy.context.view_layer.update()
        hair = agent.hair.strands(guide_points(30), scalp=head)
        self.assertEqual(agent.hair.check(hair, head, min_offset=0.0015)["penetrating_vertices"], 0)
        # The strands keep their shape: the tips stay where the guides end, 0.22 from the middle.
        co = world_co(hair)
        tips = co[point_float(hair, "hair_root_distance") > 1.0 - 1e-6]
        self.assertGreater(float(np.linalg.norm(tips - CENTER, axis=1).min()), 0.21)
        through = agent.hair.strands([np.array([(0.0, 0.0, 1.75), (0.0, 0.0, 1.45)])], width=0.01)
        self.assertEqual(agent.hair.check(through, head)["strands_affected"], 1)

    def test_strand_crossing_the_scalp_normal_keeps_its_side(self) -> None:
        # Leaving a flat scalp leaning 10 degrees one way and ending leaning 10 degrees the other:
        # across the normal, the ribbon must not flip over (a bow-tie quad, a pinch).
        bpy.ops.mesh.primitive_plane_add(size=2.0)
        ground = bpy.context.active_object
        assert ground is not None
        z = np.linspace(0.0, 0.3, 12)
        lean = math.tan(math.radians(10.0))
        guide = np.stack((-lean * z + lean / 0.3 * z * z, np.zeros_like(z), z), axis=1)
        for kwargs in ({}, {"scalp": ground}):
            with self.subTest(scalp="scalp" in kwargs):
                hair = agent.hair.strands([guide], width=0.02, segment_length=0.01, **kwargs)  # pyright: ignore[reportArgumentType]
                mesh = mesh_of(hair)
                normals = np.zeros(len(mesh.polygons) * 3)
                mesh.polygons.foreach_get("normal", normals)
                normals = normals.reshape(-1, 3)
                self.assertGreater(float((normals[1:] * normals[:-1]).sum(axis=1).min()), 0.5)

    def test_width_profile_and_twist(self) -> None:
        # Two straight guides 0.2 apart, hanging 0.4: without a scalp each faces away from their
        # middle, so its width runs along y at the root.
        guides = [np.array([(x, 0.0, 1.0), (x, 0.0, 0.6)]) for x in (-0.1, 0.1)]
        hair = agent.hair.strands(guides, width=0.04, width_profile=(1.0, 0.5, 0.25), segment_length=0.02,
                                  twist=90.0)
        co = world_co(hair)
        distance = point_float(hair, "hair_root_distance")
        strand = vertex_strand(hair)
        sizes = set(face_sizes(hair).tolist())
        self.assertEqual(sizes, {4}, "a tip of non-zero width ends in an edge")
        for s in range(2):
            for at, width, axis in ((0.0, 0.04, 1), (0.5, 0.02, None), (1.0, 0.01, 0)):
                ring = co[(strand == s) & (np.abs(distance - at) < 1e-6)]
                self.assertEqual(len(ring), 2)
                across = ring[1] - ring[0]
                self.assertAlmostEqual(float(np.linalg.norm(across)), width, delta=1e-5)
                if axis is not None:  # twisted a quarter turn from root to tip
                    self.assertGreater(abs(across[axis]) / np.linalg.norm(across), 0.999)
        # A zero tip ends in one triangle; segment_length defaults to the width.
        tip = agent.hair.strands(guides[:1], width=0.05)
        sizes = face_sizes(tip).tolist()
        self.assertEqual(len(sizes), 8)
        self.assertEqual(sizes.count(3), 1)

    def test_root_distance_is_the_length_share(self) -> None:
        # The root, 0.1 above a flat scalp, is put on it, so the first segment is ten times the
        # others: hair_root_distance (and v) follow the length along the strand, not the index.
        bpy.ops.mesh.primitive_plane_add(size=2.0)
        ground = bpy.context.active_object
        assert ground is not None
        guide = np.array([(0.0, 0.0, 0.1), (0.0, 0.0, 0.4)])
        hair = agent.hair.strands([guide], width=0.01, width_profile=(1.0, 1.0), segment_length=0.01, scalp=ground)
        z = world_co(hair)[:, 2]
        distance = point_float(hair, "hair_root_distance")
        self.assertAlmostEqual(float(z.min()), 0.002, delta=1e-6)
        np.testing.assert_allclose(distance, (z - z.min()) / (z.max() - z.min()), atol=1e-4)
        uv, verts = corner_uvs(hair)
        np.testing.assert_allclose(uv[:, 1], distance[verts], atol=1e-5)

    def test_a_units_slip_in_segment_length_is_refused(self) -> None:
        guide = [np.array([(0.0, 0.0, 2.0), (0.0, 0.0, 0.0)])]
        before = len(bpy.data.objects)
        for kwargs, pattern in (({"segment_length": 1e-6}, r"segment_length 1e-06 m .* 2 m of guides .*segments"),
                                ({"width": 1e-6}, r"segment_length \(default: width\) 1e-06 m"),
                                ({"segment_length": 3e-308}, "segment_length")):
            with self.subTest(**{k: str(v) for k, v in kwargs.items()}), self.assertRaisesRegex(ValueError, pattern):
                agent.hair.strands(guide, **kwargs)  # pyright: ignore[reportArgumentType]
        self.assertEqual(len(bpy.data.objects), before, "nothing is made")

    def test_nearest_queries_agree_with_blender(self) -> None:
        # Mirrored, turned and uniformly scaled: the nearest point in world space is the object's
        # own nearest point, moved.
        head = scalp()
        head.scale = (-1.3, 1.3, 1.3)
        head.rotation_euler = (0.3, 0.2, 0.1)
        bpy.context.view_layer.update()
        surface = agent.hair._Scalp(head, "scalp")  # pyright: ignore[reportPrivateUsage]
        points = CENTER + np.random.default_rng(1).normal(size=(300, 3)) * 0.13
        ratio = np.linalg.norm(points - CENTER, axis=1) / (1.3 * RADIUS)
        points = points[(ratio < 0.85) | (ratio > 1.15)]
        q, normal, signed = surface.nearest(points)
        self.assertEqual((q.shape, normal.shape, signed.shape), (points.shape, points.shape, (len(points),)))
        np.testing.assert_allclose(surface.signed_distance(points), signed, atol=1e-9)
        matrix = head.matrix_world
        inverse = matrix.inverted()
        for p, at, n, d in zip(points, q, normal, signed, strict=True):
            found, local, _normal, _index = head.closest_point_on_mesh(inverse @ Vector(p.tolist()))
            self.assertTrue(found)
            expected = np.array(matrix @ local)
            np.testing.assert_allclose(at, expected, atol=1e-5)
            self.assertAlmostEqual(abs(d), float(np.linalg.norm(p - expected)), delta=1e-5)
            self.assertEqual(d < 0.0, bool(np.linalg.norm(p - CENTER) < 1.3 * RADIUS))
            self.assertAlmostEqual(float(np.linalg.norm(n)), 1.0, delta=1e-6)
            self.assertGreater(float(n @ (at - CENTER)) / float(np.linalg.norm(at - CENTER)), 0.95)

    def test_flat_or_unevaluated_scalp_is_named(self) -> None:
        head = scalp()
        hair = agent.hair.strands(guide_points(2), width=0.01)
        head.scale = (1.0, 0.0, 1.0)
        bpy.context.view_layer.update()
        with self.assertRaisesRegex(ValueError, "scalp 'Head' has a zero scale"):
            agent.hair.strands(guide_points(2), scalp=head)
        with self.assertRaisesRegex(ValueError, "head_obj 'Head' has a zero scale"):
            agent.hair.check(hair, head)
        # Out of the view layer an object is not evaluated: it is read without its modifiers, and
        # a note says so.
        head.scale = (1.0, 1.0, 1.0)
        _ = head.modifiers.new("Smooth", 'SUBSURF')
        bpy.context.view_layer.update()
        bpy.context.collection.objects.unlink(head)
        with contextlib.redirect_stdout(io.StringIO()) as out:
            _ = agent.hair.check(hair, head)
        self.assertIn("head_obj 'Head' is not in the view layer", out.getvalue())

    def test_check_counts_hair_inside_head(self) -> None:
        head = scalp()
        through = np.array([(0.0, 0.0, 1.75), (0.0, 0.0, 1.45)])  # straight through the head
        beside = np.array([(0.13, 0.0, 1.7), (0.13, 0.0, 1.5)])  # 3 cm off its side
        hair = agent.hair.strands([through, beside], width=0.01)
        report = agent.hair.check(hair, head)
        co = world_co(hair)
        depth = RADIUS - np.linalg.norm(co - CENTER, axis=1)
        self.assertGreaterEqual(report["penetrating_vertices"], int((depth > 0.01).sum()))
        self.assertLessEqual(report["penetrating_vertices"], int((depth > -1e-3).sum()))
        self.assertEqual(report["strands_affected"], 1)
        self.assertAlmostEqual(report["worst_depth"], RADIUS, delta=0.01)
        self.assertEqual(agent.hair.check(hair, head, min_offset=0.05)["strands_affected"], 2)

    def test_bad_arguments_name_themselves(self) -> None:
        guides = guide_points(2)
        for kwargs, pattern in (({"kind": "BRAID"}, "kind"), ({"width": 0.0}, "width"),
                                ({"width_profile": ()}, "width_profile"), ({"thickness": 0.0}, "thickness"),
                                ({"kind": "CLUMP", "sides": 2}, "sides"), ({"segment_length": -1.0}, "segment_length"),
                                ({"offset": -0.1}, "offset"), ({"tiles": (0, 2)}, "tiles")):
            with self.subTest(**{k: str(v) for k, v in kwargs.items()}), self.assertRaisesRegex(ValueError, pattern):
                agent.hair.strands(guides, **kwargs)  # pyright: ignore[reportArgumentType]
        bpy.ops.mesh.primitive_cube_add()
        cube = bpy.context.active_object
        assert cube is not None
        with self.assertRaisesRegex(TypeError, "scalp"):
            agent.hair.strands(guides, scalp=bpy.data.objects.new("Empty", None))
        before = len(bpy.data.objects)
        with self.assertRaises(ValueError):
            agent.hair.strands(guides, width=-1.0)
        with self.assertRaisesRegex(ValueError, "width"):
            agent.hair.strands(guides, width=10**400)  # an int past the float range
        self.assertEqual(len(bpy.data.objects), before, "nothing is left behind")


def ring_guides(count: int = 30, points: int = 12) -> list[np.ndarray]:
    """``count`` guides rooted 20 degrees from the top of the sphere, evenly round it, each sweeping
    90 degrees down its side (a bob)."""
    out: list[np.ndarray] = []
    for i in range(count):
        phi = 2.0 * math.pi * i / count
        s = np.linspace(0.0, 1.0, points)
        theta = math.radians(20.0) + math.radians(90.0) * s
        rho = RADIUS + 0.12 * s
        out.append(CENTER + rho[:, None] * np.stack(
            [np.sin(theta) * math.cos(phi), np.sin(theta) * math.sin(phi), np.cos(theta)], axis=1))
    return out


def components(mask: np.ndarray) -> list[np.ndarray]:
    """The 4-connected components of ``mask``, largest first, each as (n, 2) rows and columns."""
    seen = np.zeros_like(mask, dtype=bool)
    found: list[np.ndarray] = []
    height, width = mask.shape
    for start in zip(*np.nonzero(mask), strict=True):
        if seen[start]:
            continue
        seen[start] = True
        queue, cells = deque([start]), []
        while queue:
            r, c = queue.popleft()
            cells.append((r, c))
            for nr, nc in ((r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)):
                if 0 <= nr < height and 0 <= nc < width and mask[nr, nc] and not seen[nr, nc]:
                    seen[nr, nc] = True
                    queue.append((nr, nc))
        found.append(np.array(cells))
    return sorted(found, key=len, reverse=True)


def float_image(name: str, pixels: np.ndarray) -> bpy.types.Image:
    """A float image of ``pixels`` (H x W x 4, linear, bottom row first)."""
    height, width = pixels.shape[:2]
    image = bpy.data.images.new(name, width, height, alpha=True, float_buffer=True)
    image.pixels.foreach_set(pixels.astype(np.float32).ravel())  # pyright: ignore[reportArgumentType]
    return image


def card_and_wall() -> tuple[bpy.types.Object, bpy.types.Object]:
    """A 1 m card at y = 0 (its float point attribute ``card_alpha`` 1 on its top edge, 0 on its
    bottom one) in front of a 2 m wall at y = 0.05, both facing -Y (the front view)."""
    bpy.ops.mesh.primitive_plane_add(size=2.0, location=(0.0, 0.05, 0.0), rotation=(math.radians(90.0), 0.0, 0.0))
    wall = bpy.context.active_object
    assert wall is not None
    wall.name = "Wall"
    bpy.ops.mesh.primitive_plane_add(size=1.0, location=(0.0, 0.0, 0.0), rotation=(math.radians(90.0), 0.0, 0.0))
    card = bpy.context.active_object
    assert card is not None
    card.name = "Card"
    bpy.context.view_layer.update()
    alpha = mesh_of(card).attributes.new("card_alpha", 'FLOAT', 'POINT')
    assert isinstance(alpha, bpy.types.FloatAttribute)
    alpha.data.foreach_set("value", (world_co(card)[:, 2] > 0.0).astype(np.float32))
    return card, wall


def card_behind() -> bpy.types.Object:
    """A 1.6 m x 1 m card at y = 0.02, between ``card_and_wall``'s card and wall, a grid of 0.1 m
    cells, with float point attributes ``edge`` (0 right of x = 0.6, out beside the front card)
    and ``hidden`` (0 in its lower left quarter, behind the front card's cut half)."""
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=16, y_subdivisions=10, size=1.0, location=(0.0, 0.02, 0.0),
                                    rotation=(math.radians(90.0), 0.0, 0.0))
    card = bpy.context.active_object
    assert card is not None
    card.name = "Behind"
    card.scale = (1.6, 1.0, 1.0)
    bpy.context.view_layer.update()
    co = world_co(card)
    for name, keep in (("edge", co[:, 0] < 0.6), ("hidden", ~((co[:, 0] < -0.05) & (co[:, 2] < -0.05)))):
        attribute = mesh_of(card).attributes.new(name, 'FLOAT', 'POINT')
        assert isinstance(attribute, bpy.types.FloatAttribute)
        attribute.data.foreach_set("value", keep.astype(np.float32))
    return card


def fringe() -> bpy.types.Object:
    """A fringe card in front of ``scalp()``'s forehead: 13 cm in front of its centre, 14 cm wide,
    from 3 cm to 15 cm above the centre, facing -Y."""
    y = float(CENTER[1]) - 0.13
    co = [(x, y, float(CENTER[2]) + z) for z in (0.03, 0.15) for x in (-0.07, 0.07)]
    mesh = bpy.data.meshes.new("Fringe")
    mesh.from_pydata(co, [], [(0, 1, 3, 2)])
    obj = bpy.data.objects.new("Fringe", mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def head_texels(head: bpy.types.Object, size: int) -> tuple[np.ndarray, np.ndarray]:
    """Which of the head's texels lie on its forehead (in the fringe's shadow for a light from the
    front at 45 degrees up) and on its left cheek (well below that shadow's edge)."""
    samples = agent.texture.texel_samples(head, size=size)
    p = samples["position"] - CENTER
    front = samples["mask"] & (p[..., 1] < 0.0)
    forehead = front & (np.abs(p[..., 0]) < 0.03) & (p[..., 2] > 0.025) & (p[..., 2] < 0.055)
    cheek = front & (p[..., 0] > 0.03) & (p[..., 0] < 0.055) & (p[..., 2] > -0.08) & (p[..., 2] < -0.055)
    return forehead, cheek


def red(image: bpy.types.Image) -> np.ndarray:
    """An image's red channel, (height, width), bottom row first."""
    size = np.zeros(2, dtype=np.int32)
    image.size.foreach_get(size)
    width, height = int(size[0]), int(size[1])
    pixels = np.zeros(width * height * 4, dtype=np.float32)
    image.pixels.foreach_get(pixels)
    return pixels.reshape(height, width, 4)[..., 0]


class HairShadingTest(unittest.TestCase):
    @override
    def setUp(self) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)

    def test_highlight_uvs_ring(self) -> None:
        head = scalp()
        hair = agent.hair.strands(ring_guides(), width=0.06, scalp=head)  # strands that overlap, as hair does
        self.assertEqual(agent.hair.highlight_uvs(hair, head), "HighlightUV")
        mesh = mesh_of(hair)
        self.assertEqual([layer.name for layer in mesh.uv_layers], ["UVMap", "HighlightUV"])
        self.assertEqual(mesh.uv_layers.active.name, "UVMap")  # pyright: ignore[reportOptionalMemberAccess]
        uv, verts = corner_uvs(hair, "HighlightUV")
        z = world_co(hair)[verts, 2]
        self.assertGreater(float(np.corrcoef(uv[:, 1], z)[0, 1]), 0.99)
        self.assertAlmostEqual(float(uv[:, 1].min()), 0.0, places=5)
        self.assertAlmostEqual(float(uv[:, 1].max()), 1.0, places=5)
        # u is the azimuth round the head over a turn; no face's corners straddle the seam.
        co = world_co(hair)[verts] - np.array(head.matrix_world.translation)
        azimuth = (np.arctan2(co[:, 1], co[:, 0]) / (2.0 * math.pi)) % 1.0
        np.testing.assert_allclose(np.abs(((uv[:, 0] - azimuth) + 0.5) % 1.0 - 0.5), 0.0, atol=1e-4)
        sides = np.zeros(len(mesh.polygons), dtype=np.int32)
        mesh.polygons.foreach_get("loop_total", sides)
        faces = np.repeat(np.arange(len(sides)), sides)
        spread = np.zeros(len(sides))
        np.maximum.at(spread, faces, uv[:, 0])
        low = np.full(len(sides), np.inf)
        np.minimum.at(low, faces, uv[:, 0])
        self.assertLess(float((spread - low).max()), 0.25)

        # In the toon view the texture's band is one ring across the strands, on lit pixels.
        ring = float_image("Ring", agent.hair.highlight_texture(256))
        look = {"base_color": (0.05, 0.04, 0.06, 1.0), "outline_width": 0.0}

        def view(light: tuple[float, float, float], highlight: str | None) -> np.ndarray:
            _ = agent.toon.setup(hair, {**look, "highlight": highlight})
            return agent.snapshot.view_pixels([hair, head], "front", "TOON", size=256, light=light).astype(np.int64)

        front = (0.0, -1.0, 0.4)
        band = (view(front, ring.name) - view(front, None))[..., :3].sum(axis=2) > 60
        parts = components(band)
        self.assertGreater(len(parts), 0)
        largest = parts[0]
        self.assertGreater(len(largest), 0.95 * int(band.sum()))
        buffer = agent.snapshot.gbuffer([hair, head], "front", size=256)
        on_hair = buffer.object == buffer.names.index(hair.name)
        rows = np.unique(largest[:, 0])
        hair_cols = np.nonzero(on_hair[rows].any(axis=0))[0]
        self.assertGreater(int(np.ptp(largest[:, 1])), 0.8 * int(np.ptp(hair_cols)))
        behind = (0.0, 1.0, -0.3)
        dark = (view(behind, ring.name) - view(behind, None))[..., :3].sum(axis=2) > 60
        self.assertLess(int(dark.sum()), 0.05 * int(band.sum()))

        # The contract hands the engine the highlight and its UV channel.
        _ = agent.toon.setup(hair, {**look, "highlight": ring.name})
        contract = agent.toon.contract(hair)
        self.assertIn("Highlight", contract["textures"])
        self.assertEqual(contract["scalars"]["HighlightUV"], 1.0)

    def test_highlight_uvs_options_and_errors(self) -> None:
        hair = agent.hair.strands(ring_guides(6))
        # Without a head, round the hair's own bounding-box centre; a map of the same name is
        # rewritten, not added again.
        self.assertEqual(agent.hair.highlight_uvs(hair, uv_map="Ring"), "Ring")
        self.assertEqual(agent.hair.highlight_uvs(hair, uv_map="Ring", center=(0.0, 0.0, 1.6), up=(0.0, 0.0, 2.0)),
                         "Ring")
        self.assertEqual([layer.name for layer in mesh_of(hair).uv_layers], ["UVMap", "Ring"])
        with self.assertRaisesRegex(ValueError, "up"):
            _ = agent.hair.highlight_uvs(hair, up=(0.0, 0.0, 0.0))
        with self.assertRaisesRegex(ValueError, "center"):
            _ = agent.hair.highlight_uvs(hair, center=(0.0, math.nan, 0.0))
        with self.assertRaisesRegex(ValueError, "uv_map"):
            _ = agent.hair.highlight_uvs(hair, uv_map="")
        with self.assertRaises(TypeError):
            _ = agent.hair.highlight_uvs(bpy.data.objects.new("Empty", None))
        self.assertEqual([layer.name for layer in mesh_of(hair).uv_layers], ["UVMap", "Ring"])

    def test_highlight_texture(self) -> None:
        texture = agent.hair.highlight_texture(256, seed=3)
        self.assertEqual((texture.shape, texture.dtype), ((256, 256, 4), np.dtype(np.float32)))
        grey = texture[..., 0]
        np.testing.assert_array_equal(texture[..., 1], grey)
        np.testing.assert_array_equal(texture[..., 2], grey)
        np.testing.assert_array_equal(texture[..., 3], 1.0)
        v = (np.arange(256) + 0.5) / 256.0
        self.assertGreater(float(grey[(v > 0.655) & (v < 0.685)].min()), 0.5)  # the band's middle rows
        self.assertLess(float(grey[(v < 0.5) | (v > 0.85)].max()), 0.02)  # rows well outside it
        # The strands break its edges up along u, the same for the same seed.
        edge = grey[(v > 0.6) & (v < 0.64)].mean(axis=0)
        self.assertGreater(float(edge.std()), 0.05)
        np.testing.assert_array_equal(agent.hair.highlight_texture(256, seed=3), texture)
        self.assertFalse(np.array_equal(agent.hair.highlight_texture(256, seed=4), texture))
        smooth = agent.hair.highlight_texture(64, breakup=0.0)[..., 0]
        np.testing.assert_allclose(smooth, smooth[:, :1].repeat(64, axis=1))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "ring.png"
            _ = agent.hair.highlight_texture(32, filepath=str(path))
            self.assertTrue(path.is_file())
        for kwargs, name in (({"size": 4}, "size"), ({"band": (0.7, 0.6)}, "band"), ({"band": (0.5, 1.2)}, "band"),
                             ({"softness": -0.1}, "softness"), ({"breakup": 1.5}, "breakup"), ({"filepath": " "}, "filepath")):
            with self.assertRaisesRegex(ValueError, name, msg=str(kwargs)):
                _ = agent.hair.highlight_texture(**kwargs)  # pyright: ignore[reportArgumentType]

    def test_tip_alpha(self) -> None:
        hair = agent.hair.strands(guide_points(30))
        self.assertEqual(agent.hair.tip_alpha(hair), "hair_alpha")
        alpha, distance = point_float(hair, "hair_alpha"), point_float(hair, "hair_root_distance")
        np.testing.assert_allclose(alpha[distance == 0.0], 1.0)
        np.testing.assert_allclose(alpha[np.isclose(distance, 1.0)], 0.0, atol=1e-6)
        np.testing.assert_allclose(alpha[distance <= 0.75], 1.0)
        np.testing.assert_allclose(alpha, np.clip((1.0 - distance) / 0.25, 0.0, 1.0), atol=1e-6)
        _ = agent.hair.tip_alpha(hair, start=0.5)  # again: rewritten
        np.testing.assert_allclose(point_float(hair, "hair_alpha"), np.clip((1.0 - distance) / 0.5, 0.0, 1.0),
                                   atol=1e-6)
        with self.assertRaisesRegex(ValueError, "start"):
            _ = agent.hair.tip_alpha(hair, start=1.0)
        with self.assertRaisesRegex(ValueError, "name"):
            _ = agent.hair.tip_alpha(hair, name="")
        # An attribute of that name of another type or domain is refused, not replaced.
        for taken in ("hair_strand", "UVMap"):
            with self.assertRaisesRegex(ValueError, "name"):
                _ = agent.hair.tip_alpha(hair, name=taken)
        self.assertEqual(len(face_strand(hair)), len(mesh_of(hair).polygons))
        self.assertEqual(mesh_of(hair).uv_layers.keys(), ["UVMap"])
        bpy.ops.mesh.primitive_cube_add()
        cube = bpy.context.active_object
        assert cube is not None
        with self.assertRaisesRegex(ValueError, "hair_root_distance"):
            _ = agent.hair.tip_alpha(cube)
        self.assertIsNone(mesh_of(cube).attributes.get("hair_alpha"))

    def test_alpha_cuts_in_the_toon_view(self) -> None:
        # Below alpha 0.5 the card is cut: the view shows the wall behind it there.
        card, wall = card_and_wall()
        _ = agent.toon.setup(wall, base_color=(0.8, 0.05, 0.05, 1.0), outline_width=0.0)
        _ = agent.toon.setup(card, base_color=(0.05, 0.05, 0.8, 1.0), alpha_attribute="card_alpha", outline_width=0.0)
        self.assertEqual(agent.toon.gbuffer_attributes([card, wall]), [agent.toon.FACE_ATTRIBUTE, "card_alpha"])
        px = agent.snapshot.view_pixels([card, wall], "front", "TOON", size=64, light=(0.0, -1.0, 0.3)).astype(int)
        top, bottom = px[40, 32], px[24, 32]  # rows bottom first: the card spans rows 16 to 48
        self.assertGreater(top[2], top[0] + 50, "the card's top half is drawn")
        self.assertGreater(bottom[0], bottom[2] + 50, "its bottom half is cut, showing the wall")
        _ = agent.toon.setup(card, base_color=(0.05, 0.05, 0.8, 1.0), outline_width=0.0)
        bottom = agent.snapshot.view_pixels([card, wall], "front", "TOON", size=64,
                                            light=(0.0, -1.0, 0.3)).astype(int)[24, 32]
        self.assertGreater(bottom[2], bottom[0] + 50, "without the alpha attribute nothing is cut")

        # EEVEE's material and the outline's cut the same pixels; the contract tells the engine to.
        _ = agent.toon.setup(card, base_color=(0.05, 0.05, 0.8, 1.0), alpha_attribute="card_alpha")
        for material in (bpy.data.materials["AgentToon_Card"], bpy.data.materials["AgentOutline_Card"]):
            tree = material.node_tree
            assert tree is not None
            kinds = {node.bl_idname for node in tree.nodes}
            self.assertIn("ShaderNodeBsdfTransparent", kinds, material.name)
            self.assertIn("card_alpha", [getattr(node, "attribute_name", "") for node in tree.nodes], material.name)
        contract = agent.toon.contract(card)
        self.assertTrue(contract["flags"]["AlphaFromAttribute"])
        self.assertEqual(contract["scalars"]["AlphaUV"], 1.0)  # after its one UV map
        self.assertFalse(agent.toon.contract(wall)["flags"]["AlphaFromAttribute"])
        self.assertEqual(agent.toon.contract(wall)["scalars"]["AlphaUV"], -1.0)

    def test_base_colour_alpha_cuts(self) -> None:
        """Lace or a cut-out card: where the base colour image's alpha is under 0.5 the surface is
        cut, in the toon view and in EEVEE's material and the outline's, and the contract tells the
        engine to (Phase B review Id: toon.setup made lace an opaque strip)."""
        card, wall = card_and_wall()
        pixels = np.zeros((8, 8, 4))
        pixels[..., 2] = 0.8
        pixels[4:, :, 3] = 1.0  # rows bottom first: the top half is kept, the bottom half cut
        cutout = float_image("Cutout", pixels)
        _ = agent.toon.setup(wall, base_color=(0.8, 0.05, 0.05, 1.0), outline_width=0.0)
        _ = agent.toon.setup(card, base_color=cutout.name, alpha_from_base_color=True, outline_width=0.0)
        px = agent.snapshot.view_pixels([card, wall], "front", "TOON", size=64, light=(0.0, -1.0, 0.3)).astype(int)
        top, bottom = px[40, 32], px[24, 32]  # rows bottom first: the card spans rows 16 to 48
        self.assertGreater(top[2], top[0] + 50, "the card's top half is drawn")
        self.assertGreater(bottom[0], bottom[2] + 50, "its bottom half is cut, showing the wall")

        _ = agent.toon.setup(card, base_color=cutout.name, alpha_from_base_color=True)
        for material in (bpy.data.materials["AgentToon_Card"], bpy.data.materials["AgentOutline_Card"]):
            tree = material.node_tree
            assert tree is not None
            self.assertIn("ShaderNodeBsdfTransparent", {node.bl_idname for node in tree.nodes}, material.name)
            images = [getattr(node, "image", None) for node in tree.nodes if node.bl_idname == "ShaderNodeTexImage"]
            self.assertIn(cutout, images, material.name)
        flags = agent.toon.contract(card)["flags"]
        self.assertEqual((flags["AlphaFromBaseColor"], flags["AlphaFromAttribute"]), (True, False))
        self.assertFalse(agent.toon.contract(wall)["flags"]["AlphaFromBaseColor"])
        with self.assertRaisesRegex(ValueError, "alpha_from_base_color"):
            _ = agent.toon.setup(card, base_color=(0.1, 0.1, 0.1, 1.0), alpha_from_base_color=True)

    def test_alpha_cuts_through_several_cut_objects(self) -> None:
        # Where the front card is cut, what shows is whatever is behind it there, itself tested:
        # the card behind (green) when its alpha is 1 there, even though it is cut elsewhere; the
        # wall (red) where the card behind is cut too.
        card, wall = card_and_wall()
        behind = card_behind()
        _ = agent.toon.setup(wall, base_color=(0.8, 0.05, 0.05, 1.0), outline_width=0.0)
        _ = agent.toon.setup(card, base_color=(0.05, 0.05, 0.8, 1.0), alpha_attribute="card_alpha", outline_width=0.0)
        objects = [card, behind, wall]

        def view(alpha: str) -> np.ndarray:
            _ = agent.toon.setup(behind, base_color=(0.05, 0.8, 0.05, 1.0), alpha_attribute=alpha, outline_width=0.0)
            return agent.snapshot.view_pixels(objects, "front", "TOON", size=64, light=(0.0, -1.0, 0.3)).astype(int)

        def green(pixel: np.ndarray) -> bool:
            return bool(pixel[1] > pixel[0] + 50 and pixel[1] > pixel[2] + 50)

        def red(pixel: np.ndarray) -> bool:
            return bool(pixel[0] > pixel[1] + 50 and pixel[0] > pixel[2] + 50)

        # The view frames the 2 m wall in columns 10 to 53: pixel 31.5 + 22 x (or z), rows bottom first.
        edge = view("edge")
        self.assertTrue(red(edge[32, 47]), "the card behind is cut right of x = 0.6, showing the wall")
        self.assertTrue(green(edge[24, 32]), "under the front card's cut, the card behind")
        hidden = view("hidden")
        self.assertTrue(red(hidden[24, 26]), "under both cuts, the wall")
        self.assertTrue(green(hidden[24, 37]), "under the front card's cut only, the card behind")

    def test_hair_settings_are_checked(self) -> None:
        card, _wall = card_and_wall()
        with self.assertRaisesRegex(ValueError, "alpha_attribute"):
            _ = agent.toon.setup(card, alpha_attribute="nope")
        colour = mesh_of(card).attributes.new("tint", 'FLOAT_COLOR', 'POINT')
        assert colour is not None
        with self.assertRaisesRegex(ValueError, "alpha_attribute"):
            _ = agent.toon.setup(card, alpha_attribute="tint")
        ring = float_image("Ring", agent.hair.highlight_texture(16))
        with self.assertRaisesRegex(ValueError, "highlight_uv"):
            _ = agent.toon.setup(card, highlight=ring.name)  # no HighlightUV map
        self.assertIsNone(agent.toon.settings_of(card))

    def test_shadow_from_fringe(self) -> None:
        head, hair = scalp(), fringe()
        forehead, cheek = head_texels(head, 256)
        self.assertGreater(int(forehead.sum()), 100)
        self.assertGreater(int(cheek.sum()), 100)
        image = agent.hair.shadow_mask(head, hair, size=256, light=(0.0, -1.0, 1.0))
        mask = red(image)
        self.assertEqual((image.name, mask.shape), ("HairShadow", (256, 256)))
        self.assertLess(float(mask[forehead].max()), 0.3)
        self.assertGreater(float(mask[cheek].min()), 0.9)
        # Lit from below, the light passes under the fringe.
        below = red(agent.hair.shadow_mask(head, hair, size=256, light=(0.0, -1.0, -1.0), image_name="Below"))
        self.assertGreater(float(below[forehead].min()), 0.9)
        # The edge is soft over softness (world units), hard without.
        covered = agent.texture.texel_samples(head, size=256)["mask"]

        def between(values: np.ndarray) -> int:
            return int(((values > 0.05) & (values < 0.95) & covered).sum())

        hard = red(agent.hair.shadow_mask(head, hair, size=256, light=(0.0, -1.0, 1.0), softness=0.0, image_name="Hard"))
        soft = red(agent.hair.shadow_mask(head, hair, size=256, light=(0.0, -1.0, 1.0), softness=0.02,
                                          image_name="Soft"))
        self.assertLess(between(hard), between(mask))
        self.assertLess(between(mask), between(soft))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "shadow.png"
            saved = agent.hair.shadow_mask(head, hair, size=64, light=(0.0, -1.0, 1.0), filepath=str(path),
                                           image_name="Saved")
            self.assertTrue(path.is_file())
            self.assertEqual(saved.source, 'FILE')

    def test_shadow_needs_uvs(self) -> None:
        hair = fringe()
        bpy.ops.mesh.primitive_ico_sphere_add(radius=RADIUS, location=tuple(CENTER))
        bare = bpy.context.active_object
        assert bare is not None
        for layer in list(mesh_of(bare).uv_layers):
            mesh_of(bare).uv_layers.remove(layer)
        with self.assertRaisesRegex(ValueError, "uv_map"):
            _ = agent.hair.shadow_mask(bare, hair, size=64)
        with self.assertRaisesRegex(ValueError, "size"):
            _ = agent.hair.shadow_mask(bare, hair, size=4097)  # at most 4096: the cost grows with its square
        head = scalp()
        with self.assertRaisesRegex(ValueError, "uv_map"):
            _ = agent.hair.shadow_mask(head, hair, size=64, uv_map="Nope")
        for kwargs, name in (({"size": 4}, "size"), ({"light": (0.0, 0.0, 0.0)}, "light"),
                             ({"light": (0.0, math.nan, 1.0)}, "light"), ({"softness": -0.01}, "softness"),
                             ({"image_name": ""}, "image_name"), ({"filepath": " "}, "filepath")):
            with self.assertRaisesRegex(ValueError, name, msg=str(kwargs)):
                _ = agent.hair.shadow_mask(head, hair, **kwargs)  # pyright: ignore[reportArgumentType]
        with self.assertRaises(TypeError):
            _ = agent.hair.shadow_mask(head, bpy.data.objects.new("Empty", None))
        self.assertEqual(len(bpy.data.images), 0, "a refused call makes no image")

    def test_shadow_notes_overlapping_islands(self) -> None:
        # Islands that share texels (a mirrored layout) hold one side's shadow for both: the image
        # records how much of the layout overlaps, and a note says so.
        head, hair = scalp(), fringe()
        plain = agent.hair.shadow_mask(head, hair, size=128)
        self.assertLess(float(plain["agent_hair_shadow"]["overlap"]), 0.05)
        layer = mesh_of(head).uv_layers["UVMap"]
        uv = np.zeros(len(layer.uv) * 2, dtype=np.float32)
        layer.uv.foreach_get("vector", uv)
        uv = uv.reshape(-1, 2)
        uv[:, 0] = np.minimum(uv[:, 0], 1.0 - uv[:, 0])  # both halves round the head on one
        layer.uv.foreach_set("vector", uv.ravel())
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            folded = agent.hair.shadow_mask(head, hair, size=128, image_name="Folded")
        record = folded["agent_hair_shadow"]
        self.assertGreater(float(record["overlap"]), 0.4)
        self.assertIn("overlap", out.getvalue())
        self.assertEqual((record["uv_map"], record["softness"]), ("UVMap", 0.004))
        np.testing.assert_allclose(record["light"], np.array([0.0, -1.0, 0.35]) / np.hypot(1.0, 0.35))

    def test_hair_shadow_darkens_the_toon(self) -> None:
        head, hair = scalp(), fringe()
        shadow = agent.hair.shadow_mask(head, hair, size=256, light=(0.0, -1.0, 1.0))
        look = {"base_color": (0.8, 0.7, 0.6, 1.0), "shadow_tint": (0.3, 0.3, 0.4, 1.0), "outline_width": 0.0}

        def view(hair_shadow: str | None) -> np.ndarray:
            _ = agent.toon.setup(head, {**look, "hair_shadow": hair_shadow})
            return agent.snapshot.view_pixels([head], "front", "TOON", size=128, light=(0.0, -1.0, 1.0)).astype(int)

        darker = (view(None) - view(shadow.name))[..., :3].sum(axis=2) > 60
        self.assertGreater(int(darker.sum()), 20)
        buffer = agent.snapshot.gbuffer([head], "front", size=128)
        rows = np.nonzero(buffer.object == 0)[0]
        self.assertGreater(float(np.nonzero(darker)[0].mean()), float(rows.mean()), "the forehead, above the middle")

        # EEVEE multiplies lit by the mask's red too; the contract hands the engine the mask.
        tree = bpy.data.materials["AgentToon_Head"].node_tree
        assert tree is not None
        toon_node = next(node for node in tree.nodes if node.bl_idname == "ShaderNodeGroup")
        links = toon_node.inputs["Hair Shadow"].links
        self.assertEqual(len(links or ()), 1)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "shadow.png"
            saved = agent.hair.shadow_mask(head, hair, size=64, light=(0.0, -1.0, 1.0), filepath=str(path),
                                           image_name="Saved")
            _ = agent.toon.setup(head, {**look, "hair_shadow": saved.name})
            entry = agent.toon.contract(head)["textures"]["HairShadow"]
            self.assertEqual((Path(entry["file"]).resolve(), entry["srgb"]), (path.resolve(), False))

    def test_shadow_survives_saving(self) -> None:
        """A generated image's pixels are not saved with the file: the mask came back black, the
        whole face in shadow (Phase B review C2). Made again under its name, the new one is kept."""
        head, hair = scalp(), fringe()
        _ = agent.hair.shadow_mask(head, hair, size=64, light=(0.0, -1.0, 1.0), image_name="Shadow")
        shadow = agent.hair.shadow_mask(head, hair, size=64, light=(1.0, -1.0, 0.2), image_name="Shadow")
        self.assertEqual(shadow.name, "Shadow")
        shadow.use_fake_user = True
        before = image_values(shadow)
        self.assertLess(float(before.min()), 0.5, "some of the head is in the fringe's shadow")
        np.testing.assert_allclose(reloaded_pixels([shadow])["Shadow"], before, atol=1e-6)

    def test_shadow_to_a_file_after_a_packed_one(self) -> None:
        """Made again under its name into a file, the mask loads from the file, not the pixels an
        earlier call packed."""
        head, hair = scalp(), fringe()
        packed = agent.hair.shadow_mask(head, hair, size=64, light=(1.0, -1.0, 0.2), image_name="Shadow")
        self.assertIsNotNone(packed.packed_file)
        with tempfile.TemporaryDirectory() as folder:
            filed = agent.hair.shadow_mask(head, hair, size=64, light=(0.0, -1.0, 1.0), image_name="Shadow",
                                           filepath=str(Path(folder) / "shadow.png"))
            self.assertEqual(filed.name, "Shadow")
            self.assertIsNone(filed.packed_file)
            from_file = agent.image.read(str(Path(folder) / "shadow.png"), origin="BOTTOM")
            np.testing.assert_allclose(image_values(filed).reshape(64, 64, 4)[..., 0], from_file[..., 0], atol=1e-6)

    def test_shadow_after_toon_setup(self) -> None:
        """toon.setup's outline shell is a flipped copy of the mesh on the same UVs: a bake that read
        it saw the head facing away from the light and its layout twice (Phase B review C1)."""
        head, hair = scalp(), fringe()
        light = (0.0, -1.0, 1.0)
        plain = agent.hair.shadow_mask(head, hair, size=128, light=light, image_name="Plain")
        for obj in (head, hair):
            _ = agent.toon.setup(obj, base_color=(0.8, 0.7, 0.6, 1.0), outline_width=0.01)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            toon = agent.hair.shadow_mask(head, hair, size=128, light=light, image_name="Toon")
        np.testing.assert_allclose(image_values(toon), image_values(plain), atol=1e-6)
        self.assertAlmostEqual(float(toon["agent_hair_shadow"]["overlap"]),
                               float(plain["agent_hair_shadow"]["overlap"]), places=6)
        self.assertNotIn("overlap", out.getvalue())
        for obj in (head, hair):
            modifier = agent.toon.outline_modifier(obj)
            assert modifier is not None
            self.assertTrue(modifier.show_viewport, "the outline is shown again")


class ChainsTest(unittest.TestCase):
    @override
    def setUp(self) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)

    def test_chains_from_hair(self) -> None:
        head = scalp()
        hair = agent.hair.strands(guide_points(30), scalp=head)
        arm = armature("Rig", [("head", None, (0.0, 0.0, 1.55), (0.0, 0.0, 1.75))])
        chains = agent.hair.chains(hair, arm, "head")
        self.assertEqual(len(chains), 30)
        self.assertTrue(all(len(c) == 4 for c in chains))
        data = arm.data
        assert isinstance(data, bpy.types.Armature)
        for chain, root in zip(chains, strand_roots(hair), strict=True):
            head_world = arm.matrix_world @ data.bones[chain[0]].head_local
            self.assertLess((head_world - Vector(root.tolist())).length, 1e-4)

    def test_strips_root_attribute(self) -> None:
        hair = agent.hair.strands(guide_points(2))
        arm = armature("Rig", [("head", None, (0.0, 0.0, 1.55), (0.0, 0.0, 1.75))])
        with self.assertRaisesRegex(ValueError, "root_hint"):
            rig.chains_from_strips(arm, hair, "head")
        with self.assertRaisesRegex(ValueError, "'nope'"):
            rig.chains_from_strips(arm, hair, "head", root_attribute="nope")
        with self.assertRaisesRegex(ValueError, "root_hint or root_attribute, not both"):
            rig.chains_from_strips(arm, hair, "head", root_hint=(0.0, 0.0, 1.7), root_attribute="hair_root_distance")
        chains = rig.chains_from_strips(arm, hair, "head", root_attribute="hair_root_distance", bones_per_chain=3)
        self.assertEqual(len(chains), 2)


class HairMinorsTest(unittest.TestCase):
    """Gap list 5's deferred minors for hair's textures (G31)."""

    @override
    def setUp(self) -> None:
        _ = bpy.ops.wm.read_factory_settings(use_empty=True)

    def test_highlight_texture_saves_into_a_new_folder(self) -> None:
        """filepath in a folder that does not exist yet is written (the folder made), holding the
        texture's values as they are."""
        folder = tempfile.mkdtemp(prefix="agent_ring_")
        self.addCleanup(shutil.rmtree, folder, True)
        path = Path(folder) / "new" / "ring.png"
        texture = agent.hair.highlight_texture(16, filepath=str(path))
        self.assertTrue(path.is_file())
        saved = agent.image.read(str(path), origin="BOTTOM")
        np.testing.assert_allclose(saved[..., 0], texture[..., 0], atol=0.5 / 255.0 + 1e-6)

    def test_failed_shadow_file_keeps_the_image(self) -> None:
        """A shadow mask whose file cannot be written leaves the image of that name as it was."""
        head, hair = scalp(), fringe()
        image = agent.hair.shadow_mask(head, hair, size=64, light=(0.0, -1.0, 1.0))
        before = red(image).copy()
        folder = tempfile.mkdtemp(prefix="agent_shadow_")
        self.addCleanup(shutil.rmtree, folder, True)
        path = Path(folder) / "shadow.png"
        with mock.patch.object(agent.hair, "write_png", side_effect=OSError("disk full")), self.assertRaises(OSError):
            _ = agent.hair.shadow_mask(head, hair, size=32, light=(0.0, -1.0, -1.0), filepath=str(path))
        np.testing.assert_array_equal(red(image), before)

    def test_shadow_mask_refuses_a_shared_mesh(self) -> None:
        """Hair that is the head's own mesh under another object is refused, as the head itself is."""
        head = scalp()
        twin = head.copy()
        assert twin is not None
        bpy.context.scene.collection.objects.link(twin)
        with self.assertRaisesRegex(ValueError, "mesh"):
            _ = agent.hair.shadow_mask(head, twin, size=32)


if __name__ == "__main__":
    unittest.main()
