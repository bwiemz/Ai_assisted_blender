# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# pyright: reportPrivateUsage=false

"""``agent.uv.auto_seams``, ``visibility`` and ``unwrap``: seams cut to a distortion target."""

import math
import unittest
from typing import override
from unittest import mock

import _agent
import agent
import agent._seams
import bmesh
import bpy
import numpy as np
from mathutils import Matrix


def active() -> bpy.types.Object:
    obj = bpy.context.active_object
    assert obj is not None
    return obj


def mesh_of(obj: bpy.types.Object) -> bpy.types.Mesh:
    mesh = obj.data
    assert isinstance(mesh, bpy.types.Mesh)
    return mesh


def seam_flags(obj: bpy.types.Object) -> np.ndarray:
    mesh = mesh_of(obj)
    flags = np.zeros(len(mesh.edges), dtype=np.bool_)
    mesh.edges.foreach_get("use_seam", flags)
    return flags


def edge_verts(mesh: bpy.types.Mesh) -> np.ndarray:
    verts = np.zeros(len(mesh.edges) * 2, dtype=np.int32)
    mesh.edges.foreach_get("vertices", verts)
    return verts.reshape(-1, 2)


def positions(mesh: bpy.types.Mesh) -> np.ndarray:
    co = np.zeros(len(mesh.vertices) * 3)
    mesh.vertices.foreach_get("co", co)
    return co.reshape(-1, 3)


def plain_unwrap(obj: bpy.types.Object) -> np.ndarray:
    """The scene's own unwrap of ``obj`` (every option left to the scene's last unwrap)."""
    with bpy.context.temp_override(active_object=obj, object=obj, selected_objects=[obj],
                                   selected_editable_objects=[obj]):
        _ = bpy.ops.object.mode_set(mode='EDIT')
        _ = bpy.ops.mesh.select_all(action='SELECT')
        _ = bpy.ops.uv.unwrap()
        _ = bpy.ops.object.mode_set(mode='OBJECT')
    mesh = mesh_of(obj)
    layer = mesh.uv_layers.active
    assert layer is not None
    uvs = np.zeros(len(mesh.loops) * 2, dtype=np.float32)
    layer.uv.foreach_get("vector", uvs)
    return uvs


def scaled_and_applied() -> tuple[bpy.types.Object, bpy.types.Object]:
    """Suzanne scaled 3 x 1 x 1 on her object, and a copy with that scale applied to the mesh."""
    _ = bpy.ops.mesh.primitive_monkey_add()
    scaled = active()
    scaled.scale = (3.0, 1.0, 1.0)
    applied = scaled.copy()
    mesh = mesh_of(scaled).copy()
    assert applied is not None and mesh is not None
    applied.data = mesh
    bpy.context.scene.collection.objects.link(applied)
    mesh.transform(Matrix.Diagonal((3.0, 1.0, 1.0, 1.0)))
    applied.scale = (1.0, 1.0, 1.0)
    applied.location.x = 10.0
    bpy.context.view_layer.update()
    return scaled, applied


def slit_ellipsoid(slit_edges: int) -> bpy.types.Object:
    """A long closed ellipsoid (z from -8 to 8) cut only by a short seam down from its top pole."""
    _ = bpy.ops.mesh.primitive_uv_sphere_add(segments=24, ring_count=32)
    obj = active()
    mesh = mesh_of(obj)
    mesh.transform(Matrix.Diagonal((1.0, 1.0, 8.0, 1.0)))
    co, ends = positions(mesh), edge_verts(mesh)
    a, b = co[ends[:, 0]], co[ends[:, 1]]
    meridian = (np.abs(a[:, 1]) < 1e-4) & (np.abs(b[:, 1]) < 1e-4) & (a[:, 0] > -1e-4) & (b[:, 0] > -1e-4)
    heights = np.unique(np.round(co[:, 2], 5))[::-1]
    seams = meridian & (np.minimum(a[:, 2], b[:, 2]) > heights[slit_edges] - 1e-4)
    assert int(seams.sum()) == slit_edges
    mesh.edges.foreach_set("use_seam", seams)
    return obj


Key = tuple[int, int, int]


def _root(parent: dict[Key, Key], p: Key) -> Key:
    while parent.setdefault(p, p) != p:
        p = parent[p]
    return p


def island_topology(obj: bpy.types.Object) -> list[tuple[int, int]]:
    """Per island, (Euler characteristic, boundary loops) of the surface its UVs lay out."""
    mesh = mesh_of(obj)
    layer = mesh.uv_layers.active
    assert layer is not None
    uvs = np.zeros(len(mesh.loops) * 2, dtype=np.float32)
    layer.uv.foreach_get("vector", uvs)
    uvs = np.round(uvs.reshape(-1, 2) / 1e-5).astype(np.int64)
    result: list[tuple[int, int]] = []
    for island in agent.uv.islands(obj):
        points: set[tuple[int, int, int]] = set()
        sides: dict[frozenset[tuple[int, int, int]], int] = {}
        for face in island.faces.tolist():
            polygon = mesh.polygons[face]
            keys = [(mesh.loops[c].vertex_index, int(uvs[c, 0]), int(uvs[c, 1])) for c in polygon.loop_indices]
            points.update(keys)
            for a, b in zip(keys, keys[1:] + keys[:1], strict=True):
                side = frozenset((a, b))
                sides[side] = sides.get(side, 0) + 1
        euler = len(points) - len(sides) + len(island.faces)
        # Boundary loops: components of the sides used once.
        parent: dict[Key, Key] = {}
        border = [tuple(side) for side, uses in sides.items() if uses == 1]
        for a, b in border:
            parent[_root(parent, a)] = _root(parent, b)
        loops = len({_root(parent, p) for side in border for p in side})
        result.append((euler, loops))
    return result


def reference_charts(mesh_graph: agent._seams.Graph, seams: np.ndarray) -> np.ndarray:
    """The union-find charts() replaced by a vectorized one: the oracle for its partition."""
    parent = list(range(len(mesh_graph.starts)))

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for f0, f1 in mesh_graph.edge_faces[mesh_graph.interior(seams)].tolist():
        parent[root(f0)] = root(f1)
    return np.unique([root(f) for f in range(len(parent))], return_inverse=True)[1].ravel()


def reference_crossing(a: np.ndarray, b: np.ndarray) -> bool:
    """Every pair of segments tested: the oracle for the grid-pruned _agent.uv_borders_cross."""
    orient = agent._seams._orient
    d1 = orient(a[:, None], b[:, None], a[None]) * orient(a[:, None], b[:, None], b[None])
    d2 = orient(a[None], b[None], a[:, None]) * orient(a[None], b[None], b[:, None])
    return bool(np.any((d1 < 0.0) & (d2 < 0.0)))


def crossing(a: np.ndarray, b: np.ndarray) -> bool:
    return _agent.uv_borders_cross(a.astype(np.float64), b.astype(np.float64), np.array([0, len(a)], np.int32)) == b"\1"


class ChartsAndCrossingsTest(unittest.TestCase):
    def test_charts_match_the_union_find(self) -> None:
        _ = bpy.ops.wm.read_factory_settings(use_empty=True)
        _ = bpy.ops.mesh.primitive_uv_sphere_add(segments=24, ring_count=12)
        mesh_graph = agent._seams.graph(active())
        rng = np.random.default_rng(7)
        for _trial in range(30):
            seams = rng.random(len(mesh_graph.edge_faces)) < rng.uniform(0.02, 0.7)
            found, oracle = agent._seams.charts(mesh_graph, seams), reference_charts(mesh_graph, seams)
            pairs = set(zip(found.tolist(), oracle.tolist(), strict=True))
            self.assertEqual(len(pairs), len(set(found.tolist())))  # the same partition
            self.assertEqual(len(pairs), len(set(oracle.tolist())))
            lowest = [int(np.flatnonzero(found == label)[0]) for label in range(int(found.max()) + 1)]
            self.assertEqual(lowest, sorted(lowest))  # numbered by each chart's lowest face

    def test_crossings_match_every_pair_tested(self) -> None:
        rng = np.random.default_rng(11)
        outcomes: list[bool] = []
        for _trial in range(300):
            count = int(rng.integers(3, 400))
            angles = np.sort(rng.uniform(0.0, 2.0 * math.pi, count))
            radii = rng.uniform(0.5, 1.0, count) if rng.random() < 0.5 else np.ones(count)
            points = np.stack([np.cos(angles) * radii, np.sin(angles) * radii], axis=1) * rng.uniform(1e-3, 1e3)
            if rng.random() < 0.5:  # two corners swapped: the outline crosses itself (most of the time)
                k = int(rng.integers(0, count - 1))
                points[[k, k + 1]] = points[[k + 1, k]]
            a, b = points, np.roll(points, -1, axis=0)
            expected = reference_crossing(a, b)
            outcomes.append(expected)
            self.assertEqual(crossing(a, b), expected, count)
        self.assertGreater(sum(outcomes), 50)
        self.assertGreater(len(outcomes) - sum(outcomes), 50)
        # A collapsed island (every point in one cell), and a star of long segments over many cells.
        same = np.zeros((900, 2))
        self.assertFalse(crossing(same, same))
        star = np.array([[math.cos(t), math.sin(t)] for t in np.linspace(0.0, 4.0 * math.pi, 701)[:-1] * 2.2])
        self.assertEqual(crossing(star, np.roll(star, -1, axis=0)), reference_crossing(star, np.roll(star, -1, axis=0)))
        crowded = np.vstack([rng.random((600, 2)) * 1e-6, [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]])
        self.assertTrue(crossing(crowded, np.roll(crowded, -1, axis=0)))  # 600 in one cell: tested pair by pair
        squeezed = rng.random((1500, 2)) * 1e-9
        self.assertEqual(crossing(squeezed, np.roll(squeezed, -1, axis=0)),
                         reference_crossing(squeezed, np.roll(squeezed, -1, axis=0)))
        # Groups are told apart, an empty one among them.
        a, b = np.concatenate((star, same[:9], crowded)), np.concatenate(
            [np.roll(each, -1, axis=0) for each in (star, same[:9], crowded)])
        ends = np.cumsum([0, len(star), 0, 9, len(crowded)]).astype(np.int32)
        self.assertEqual(list(_agent.uv_borders_cross(a, b, ends)), [int(crossing(star, np.roll(star, -1, axis=0))), 0, 0, 1])
        for offsets in ([0, 5], [1, len(a)], [0, 9, 5, len(a)], []):
            with self.assertRaises(ValueError):
                _ = _agent.uv_borders_cross(a, b, np.array(offsets, np.int32))


class UvSeamsTest(unittest.TestCase):
    @override
    def setUp(self) -> None:
        _ = bpy.ops.wm.read_factory_settings(use_empty=True)

    def test_sphere(self) -> None:
        _ = bpy.ops.mesh.primitive_uv_sphere_add(segments=32, ring_count=16)
        obj = active()
        report = agent.uv.auto_seams(obj)
        self.assertTrue(report["met"], report)
        self.assertLessEqual(report["islands"], 12)
        self.assertLessEqual(report["stretch"]["p95"], 0.08)
        self.assertEqual(len(agent.uv.islands(obj)), report["islands"])
        self.assertEqual(int(seam_flags(obj).sum()), report["seam_edges"])

    def test_scale_set_in_the_same_script_counts(self) -> None:
        _ = bpy.ops.mesh.primitive_grid_add(x_subdivisions=8, y_subdivisions=8, size=1.0)
        obj = active()
        obj.scale = (4.0, 1.0, 1.0)  # No view_layer.update(): matrix_world is still the old one.
        _ = agent.uv.auto_seams(obj)
        mesh = obj.data
        assert isinstance(mesh, bpy.types.Mesh)
        layer = mesh.uv_layers.active
        assert layer is not None
        uvs = np.zeros(len(mesh.loops) * 2)
        layer.uv.foreach_get("vector", uvs)
        width, height = np.ptp(uvs.reshape(-1, 2), axis=0)
        self.assertAlmostEqual(max(width, height) / min(width, height), 4.0, delta=0.1)

    def test_cylinder(self) -> None:
        _ = bpy.ops.mesh.primitive_cylinder_add(vertices=32)
        obj = active()
        report = agent.uv.auto_seams(obj)
        self.assertTrue(report["met"], report)
        self.assertEqual(report["islands"], 3)
        mesh = mesh_of(obj)
        ends, co = edge_verts(mesh), positions(mesh)
        side = seam_flags(obj) & (np.abs(co[ends[:, 0], 2] - co[ends[:, 1], 2]) > 1e-4)
        self.assertGreaterEqual(int(side.sum()), 1)
        columns = {(round(x, 4), round(y, 4)) for x, y, _z in co[np.unique(ends[side])].tolist()}
        self.assertEqual(len(columns), 1, "the side seam is one straight line of edges")

    def test_creases_do_not_cut_off_tiny_islands(self) -> None:
        # 60 thin spikes on a sphere: every wall and tip meets its neighbours at over 60 degrees,
        # 220 pieces each under 1/256 of the surface (a generated character's ruffles and hair
        # tips). Cut off, they spent max_islands before any cut was tried.
        bm = bmesh.new()
        _ = bmesh.ops.create_uvsphere(bm, u_segments=24, v_segments=12, radius=1.0)
        bm.faces.ensure_lookup_table()
        chosen = [face for face in bm.faces if len(face.verts) == 4][::3][:60]
        for top in bmesh.ops.extrude_discrete_faces(bm, faces=chosen)["faces"]:
            assert isinstance(top, bmesh.types.BMFace)
            centre, normal = top.calc_center_median(), top.normal.copy()
            for vert in top.verts:
                vert.co = centre + (vert.co - centre) * 0.3 + normal * 0.25
        mesh = bpy.data.meshes.new("Spiky")
        bm.to_mesh(mesh)
        bm.free()
        obj = bpy.data.objects.new("Spiky", mesh)
        bpy.context.scene.collection.objects.link(obj)
        report = agent.uv.auto_seams(obj)
        self.assertLessEqual(report["islands"], 64, report)
        self.assertNotIn("max_islands", report.get("warning", ""))

    def test_torus_cut_to_disc(self) -> None:
        _ = bpy.ops.mesh.primitive_torus_add()
        obj = active()
        report = agent.uv.auto_seams(obj)
        self.assertTrue(report["met"], report)
        self.assertEqual(island_topology(obj), [(1, 1)] * report["islands"])

    def test_seams_hide_at_back(self) -> None:
        # A closed sphere must be slit open, and (no stretch target to meet) that is its only seam:
        # with a wall beside it (+Y), the slit goes behind the wall, where it is seen least.
        _ = bpy.ops.mesh.primitive_uv_sphere_add(segments=32, ring_count=16)
        sphere = active()
        _ = bpy.ops.mesh.primitive_plane_add(size=6.0, location=(0.0, 1.3, 0.0), rotation=(math.pi / 2, 0.0, 0.0))
        wall = active()
        with bpy.context.temp_override(active_object=sphere, selected_editable_objects=[sphere, wall]):
            _ = bpy.ops.object.join()
        report = agent.uv.auto_seams(sphere, max_stretch=10.0, hide=True)
        self.assertLess(report["seam_visibility_mean"], 0.8 * report["edge_visibility_mean"])
        mesh = mesh_of(sphere)
        slit = positions(mesh)[np.unique(edge_verts(mesh)[seam_flags(sphere)])]
        self.assertGreater(float(slit[:, 1].mean()), 0.3, "the slit is behind the wall")

    def test_scaled_object(self) -> None:
        scaled, applied = scaled_and_applied()
        first = agent.uv.auto_seams(scaled)
        second = agent.uv.auto_seams(applied)
        np.testing.assert_array_equal(seam_flags(scaled), seam_flags(applied))
        self.assertEqual(first["islands"], second["islands"])

    def test_beats_smart_project(self) -> None:
        _ = bpy.ops.mesh.primitive_monkey_add()
        ours = active()
        report = agent.uv.auto_seams(ours)
        _ = bpy.ops.mesh.primitive_monkey_add(location=(4.0, 0.0, 0.0))
        smart = active()
        _ = bpy.ops.object.mode_set(mode='EDIT')
        _ = bpy.ops.mesh.select_all(action='SELECT')
        _ = bpy.ops.uv.smart_project(angle_limit=math.radians(66.0), island_margin=0.0)
        _ = bpy.ops.object.mode_set(mode='OBJECT')
        smart_islands = len(agent.uv.islands(smart))
        smart_p95 = agent._seams.stretch(smart)["p95"]
        assert smart_p95 is not None
        self.assertLessEqual(report["islands"], smart_islands)
        self.assertLessEqual(report["stretch"]["p95"], smart_p95)

    def test_unwrap_packs_and_density(self) -> None:
        _ = bpy.ops.mesh.primitive_monkey_add()
        obj = active()
        result = agent.uv.unwrap(obj, px_per_m=512)
        # Suzanne is 2 m across: at 512 px/m her islands reach past a 2048 px texture, and say so.
        self.assertIn("do not fit", result.get("warning", ""))
        self.assertEqual(agent.uv.overlaps(obj)["overlapping_faces"], 0)
        mean = agent.uv.texel_density(obj, 2048)["mean"]
        self.assertLess(abs(mean - 512.0) / 512.0, 0.02)
        self.assertAlmostEqual(result["texel_density"], mean, delta=0.01 * mean)

    def test_unwrap_puts_seams_and_uvs_back_when_it_fails(self) -> None:
        _ = bpy.ops.mesh.primitive_cube_add()
        obj = active()
        mesh = obj.data
        assert isinstance(mesh, bpy.types.Mesh)

        def uvs() -> np.ndarray:
            out = np.zeros(len(mesh.loops) * 2)
            mesh.uv_layers["UVMap"].uv.foreach_get("vector", out)
            return out

        seams, before = seam_flags(obj), uvs()
        with mock.patch.object(agent.uv, "pack", side_effect=RuntimeError("pack failed")), \
                self.assertRaisesRegex(RuntimeError, "pack failed"):
            _ = agent.uv.unwrap(obj)
        np.testing.assert_array_equal(seam_flags(obj), seams)
        np.testing.assert_array_equal(uvs(), before)
        # Without a UV map, none is left behind.
        mesh.uv_layers.remove(mesh.uv_layers["UVMap"])
        with mock.patch.object(agent.uv, "pack", side_effect=RuntimeError("pack failed")), \
                self.assertRaises(RuntimeError):
            _ = agent.uv.unwrap(obj, seams="KEEP")
        self.assertEqual(len(mesh.uv_layers), 0)

    def test_visibility(self) -> None:
        # A cube's edges are all on the outside: each is seen from most directions; inside a box, none.
        _ = bpy.ops.mesh.primitive_cube_add()
        cube = active()
        seen = agent.uv.visibility(cube, weights="UNIFORM")
        mesh = cube.data
        assert isinstance(mesh, bpy.types.Mesh)
        self.assertEqual(seen.shape, (len(mesh.edges),))
        self.assertTrue(np.all((seen > 0.3) & (seen <= 1.0)), seen)
        _ = bpy.ops.mesh.primitive_cube_add(size=0.5)
        inner = active()
        _ = bpy.ops.mesh.primitive_cube_add(size=3.0)
        outer = active()
        with bpy.context.temp_override(active_object=outer, selected_editable_objects=[outer, inner]):
            _ = bpy.ops.object.join()
        joined = active()
        seen = agent.uv.visibility(joined, weights="UNIFORM")
        mesh = mesh_of(joined)
        hidden = np.abs(positions(mesh)[edge_verts(mesh)].mean(axis=1)).max(axis=1) < 0.3
        self.assertTrue(hidden.any())
        self.assertEqual(float(seen[hidden].max()), 0.0)

    def test_visibility_of_a_scaled_object(self) -> None:
        # Blender splits a quad along the diagonal its shape picks: with the scale left on the
        # object, the unscaled shape would pick it, and the silhouettes drawn would differ.
        scaled, applied = scaled_and_applied()
        np.testing.assert_array_equal(agent.uv.visibility(scaled), agent.uv.visibility(applied))

    def test_leaves_the_scene_as_it_was(self) -> None:
        _ = bpy.ops.mesh.primitive_cube_add(location=(3.0, 0.0, 0.0))
        other = active()
        before = plain_unwrap(other)
        _ = plain_unwrap(other)  # Blender's unwrap of a cube alternates between two layouts: the next is as before
        _ = bpy.ops.mesh.primitive_monkey_add()
        obj = active()
        other.select_set(True)
        counts = len(bpy.data.objects), len(bpy.data.meshes), len(bpy.data.scenes)
        report = agent.uv.auto_seams(obj, uv_map="Seams")
        self.assertEqual((len(bpy.data.objects), len(bpy.data.meshes), len(bpy.data.scenes)), counts)
        self.assertIs(bpy.context.view_layer.objects.active, obj)
        self.assertTrue(other.select_get() and obj.select_get())
        self.assertEqual(bpy.context.mode, 'OBJECT')
        mesh = obj.data
        assert isinstance(mesh, bpy.types.Mesh)
        self.assertIn("Seams", mesh.uv_layers)
        self.assertGreater(report["islands"], 0)
        # Blender's unwrap keeps the options it is given as the scene's, for its next: not ours.
        obj.select_set(False)  # as for the first: the scene's unwrap edits the active and selected
        bpy.context.view_layer.objects.active = other
        np.testing.assert_allclose(plain_unwrap(other), before, atol=1e-6)

    def test_negative_scale_keeps_faces_unflipped(self) -> None:
        # A mirrored copy (scale -1 on X) must not get mirrored UVs (they break tangent-space normal maps).
        _ = bpy.ops.mesh.primitive_monkey_add()
        obj = active()
        obj.scale = (-1.0, 1.0, 1.0)
        bpy.context.view_layer.update()  # matrix_world follows scale only then
        _ = agent.uv.auto_seams(obj)
        self.assertEqual(agent.uv.overlaps(obj)["flipped_faces"], 0)

    def test_mend_keeps_closed_parts_cut(self) -> None:
        # A closed sphere's seams are a tree, every edge of which ends somewhere: taking back the
        # dead ends of a folded island must not close it up (Blender skips a closed chart).
        _ = bpy.ops.mesh.primitive_uv_sphere_add(segments=16, ring_count=8)
        graph = agent._seams.graph(active())
        weights = graph.lengths.copy()
        none = np.zeros(len(graph.edges), dtype=np.bool_)
        slit = agent._seams.cut_to_discs(graph, none, weights)
        middle = int(np.bincount(graph.edges[slit].ravel()).argmax())
        branch = int(next(e for e in np.flatnonzero(~slit) if middle in graph.edges[e]))
        seams = slit.copy()
        seams[branch] = True
        self.assertFalse(agent._seams.prune_slits(graph, seams, none).any(), "pruning alone closes it")
        mended = agent._seams.mend(graph, seams, np.arange(len(graph.starts)), none, weights)
        assert mended is not None
        self.assertFalse(mended[branch])
        self.assertTrue(mended.any(), "the sphere is still cut open")

    def test_folded_counts_a_flipped_triangle(self) -> None:
        # A quad made concave in UV, a corner pushed in past a diagonal: across Blender's
        # diagonal, one of the triangles it is drawn with (agent.health, bakers, exporters) flips
        # over the other, though the quad's area is positive and its boundary crosses nowhere;
        # across the other one, the triangles still lie flat.
        _ = bpy.ops.mesh.primitive_plane_add()
        obj = active()
        mesh = mesh_of(obj)
        graph = agent._seams.graph(obj)
        corner_verts = np.zeros(len(mesh.loops), dtype=np.int32)
        mesh.loops.foreach_get("vertex_index", corner_verts)
        flat = (positions(mesh)[corner_verts, :2] + 1.0) / 2.0
        labels, seams = np.zeros(1, dtype=np.int64), np.zeros(len(graph.edges), dtype=np.bool_)
        self.assertFalse(agent._seams.folded(graph, flat, labels, seams)[0])
        mesh.calc_loop_triangles()
        tri_corners = np.zeros(len(mesh.loop_triangles) * 3, dtype=np.int32)
        mesh.loop_triangles.foreach_get("loops", tri_corners)
        on_diagonal = set(tri_corners[:3].tolist()) & set(tri_corners[3:].tolist())
        for corner in range(4):
            with self.subTest(corner=corner):
                bent = flat.copy()
                bent[corner] = 0.6 * flat[(corner + 2) % 4] + 0.2 * flat[(corner + 1) % 4] + 0.2 * flat[(corner + 3) % 4]
                x, y = bent[:, 0], bent[:, 1]
                self.assertGreater(float(np.dot(x, np.roll(y, -1)) - np.dot(np.roll(x, -1), y)), 0.0, "not flipped")
                self.assertEqual(bool(agent._seams.folded(graph, bent, labels, seams)[0]), corner not in on_diagonal)
                self.assertFalse(agent._seams.folded(graph, bent, labels, seams, [])[0], "only the charts asked about")

    def test_lengthen_opens_a_long_part_slit_at_one_end(self) -> None:
        # An arm cut only at the shoulder: every cut across it is a ring that meets no boundary.
        # The slit is lengthened from its boundary to the point furthest from it, the far end.
        obj = slit_ellipsoid(2)
        graph = agent._seams.graph(obj)
        seams = seam_flags(obj)
        path = agent._seams.lengthen(graph, seams, np.arange(len(graph.starts)), graph.lengths.copy())
        assert path is not None
        self.assertFalse(seams[path].any(), "only new edges")
        cut = seams.copy()
        cut[path] = True
        verts = np.unique(graph.edges[cut])
        degree = np.bincount(graph.edges[cut].ravel(), minlength=len(graph.positions))
        self.assertEqual(int((degree[verts] == 1).sum()), 2, "one unbranched slit, top pole to its tip")
        self.assertLess(float(graph.positions[verts][:, 2].min()), -7.5, "down to the far end")
        self.assertEqual(int(agent._seams.charts(graph, cut).max()), 0, "still one island")
        self.assertIsNone(agent._seams.lengthen(graph, seams, np.array([0]), graph.lengths.copy()))

    def test_a_lone_seam_edge_does_not_open_a_closed_part(self) -> None:
        # One seam edge touching no other cut makes a slit of two sides, which Blender's unwrap
        # cannot lay out: the sphere must still be slit open, not left unwrapped and called met.
        _ = bpy.ops.mesh.primitive_uv_sphere_add(segments=16, ring_count=8)
        obj = active()
        mesh = mesh_of(obj)
        co, ends = positions(mesh), edge_verts(mesh)
        lone = int(np.argmin(np.abs(co[ends].mean(axis=1)[:, 2]) + 10.0 * (np.abs(co[ends[:, 0], 2] - co[ends[:, 1], 2]) < 1e-4)))
        seams = np.zeros(len(mesh.edges), dtype=np.bool_)
        seams[lone] = True
        mesh.edges.foreach_set("use_seam", seams)
        report = agent.uv.auto_seams(obj, keep_existing=True)
        self.assertTrue(report["met"], report)
        self.assertIsNotNone(report["stretch"]["p95"])
        self.assertTrue(seam_flags(obj)[lone], "the seam is kept")
        self.assertEqual(island_topology(obj), [(1, 1)] * report["islands"])

    def test_islands_no_cut_betters_are_tried_once(self) -> None:
        # Once per pass: the full unwraps judge afresh what the quick ones gave up on.
        _ = bpy.ops.mesh.primitive_monkey_add()
        obj = active()
        tried: list[tuple[int, bytes, bytes]] = []
        passes: list[int] = []
        original = agent._seams.split_candidates
        unwrap = agent._seams.Unwrapper.unwrap

        def counting(unwrapper: agent._seams.Unwrapper, seams: np.ndarray,
                     iterations: int = agent._seams.FULL_ITERATIONS) -> tuple[np.ndarray, np.ndarray]:
            passes.append(iterations)
            return unwrap(unwrapper, seams, iterations)

        def recording(mesh_graph: agent._seams.Graph, seams: np.ndarray, faces: np.ndarray,
                      weights: np.ndarray) -> list[list[int]]:
            # The island alone, as a mesh of its own: where it is tells it from its mirror image.
            self.assertEqual(len(faces), len(mesh_graph.starts))
            tried.append((len(passes), mesh_graph.positions.tobytes(), seams.tobytes()))
            return original(mesh_graph, seams, faces, weights)

        with mock.patch.object(agent.uv, "split_candidates", recording), \
                mock.patch.object(agent._seams.Unwrapper, "unwrap", counting):
            _ = agent.uv.auto_seams(obj)
        self.assertEqual(passes[:2], [agent._seams.QUICK_ITERATIONS, agent._seams.FULL_ITERATIONS])
        self.assertEqual(len(tried), len(set(tried)), "an island no cut betters is tried again unchanged")

    def test_hard_end_is_parted_from_the_rest(self) -> None:
        # Every way to cut Suzanne's head leaves a worse end (an ear, an eye socket) than the whole
        # was: a search that wants the worst piece better stops there, at a stretch of 0.25.
        _ = bpy.ops.mesh.primitive_monkey_add()
        obj = active()
        _ = obj.modifiers.new("Subdivision", 'SUBSURF')
        _ = bpy.ops.object.convert(target='MESH')
        obj = active()
        report = agent.uv.auto_seams(obj)
        self.assertLess(report["stretch"]["p95"], 0.08)
        self.assertEqual(agent.uv.overlaps(obj)["overlapping_faces"], 0)

    def test_minimum_stretch_moves_with_its_pins(self) -> None:
        # Five pins of a square laid out askew: Blender's solver once stopped far from the flattest
        # map through them, stuck on how exactly a step met the pins.
        _ = bpy.ops.mesh.primitive_grid_add(x_subdivisions=30, y_subdivisions=30)
        obj = active()
        mesh = mesh_of(obj)
        corners = np.zeros(len(mesh.loops), dtype=np.int32)
        mesh.loops.foreach_get("vertex_index", corners)
        flat = positions(mesh)[corners, :2]
        pinned = np.isin(corners, np.random.default_rng(1).choice(len(mesh.vertices), 5, replace=False))
        # The pins on a turned, moved copy of the square; the other corners squashed and bent.
        turn = np.array(((math.cos(0.4), -math.sin(0.4)), (math.sin(0.4), math.cos(0.4))))
        goal = flat @ turn.T * 0.3 + 0.5
        start = np.column_stack((flat[:, 0] * 0.25 + 0.05 * flat[:, 1] ** 2, flat[:, 1] * 0.4)) + 0.5
        layer = mesh.uv_layers.active
        assert layer is not None
        layer.uv.foreach_set("vector", np.where(pinned[:, None], goal, start).astype(np.float32).ravel())
        _ = layer.pin_ensure()
        layer.pin.foreach_set("value", pinned)
        _ = bpy.ops.object.mode_set(mode='EDIT')
        _ = bpy.ops.mesh.select_all(action='SELECT')
        _ = bpy.ops.uv.unwrap(method='MINIMUM_STRETCH', iterations=50, no_flip=False)
        _ = bpy.ops.object.mode_set(mode='OBJECT')
        layer = mesh.uv_layers.active
        assert layer is not None
        uvs = np.zeros(len(mesh.loops) * 2, dtype=np.float32)
        layer.uv.foreach_get("vector", uvs)
        np.testing.assert_allclose(uvs.reshape(-1, 2)[pinned], goal[pinned], atol=1e-6)
        np.testing.assert_allclose(uvs.reshape(-1, 2), goal, atol=5e-6)

    def test_empty_mesh_and_errors_leave_uv_maps_alone(self) -> None:
        mesh = bpy.data.meshes.new("Empty")
        empty = bpy.data.objects.new("Empty", mesh)
        bpy.context.scene.collection.objects.link(empty)
        self.assertEqual(agent.uv.visibility(empty).shape, (0,))
        with self.assertRaises(ValueError) as caught:
            _ = agent.uv.auto_seams(empty)
        self.assertIn("faces", str(caught.exception))
        self.assertEqual(len(mesh.uv_layers), 0)
        _ = bpy.ops.mesh.primitive_monkey_add()
        obj = active()
        with mock.patch.object(agent._seams.Unwrapper, "unwrap", side_effect=RuntimeError("stopped")):
            for call in (lambda: agent.uv.auto_seams(obj, uv_map="New"),
                         lambda: agent.uv.unwrap(obj, seams="KEEP", uv_map="Kept")):
                with self.assertRaises(RuntimeError):
                    _ = call()
        self.assertEqual([layer.name for layer in mesh_of(obj).uv_layers], ["UVMap"])

    def test_pinned_uvs_do_not_steer(self) -> None:
        _ = bpy.ops.mesh.primitive_uv_sphere_add(segments=32, ring_count=16)
        plain = active()
        _ = bpy.ops.mesh.primitive_uv_sphere_add(segments=32, ring_count=16)  # visibility sees each mesh alone
        pinned = active()
        mesh = mesh_of(pinned)
        layer = mesh.uv_layers.active
        assert layer is not None
        name = layer.name
        _ = mesh.attributes.new(f".pn.{name}", "BOOLEAN", "CORNER")  # Blender keeps the pins there; `pin` is empty until then
        chosen = np.zeros(len(mesh.loops), dtype=np.bool_)
        chosen[::97] = True
        uv = np.zeros((len(mesh.loops), 2), dtype=np.float32)
        mesh.uv_layers[name].uv.foreach_get("vector", uv.ravel())
        uv[chosen] = np.column_stack((5.0 + 0.5 * np.arange(chosen.sum()), np.full(chosen.sum(), -3.0)))
        mesh.uv_layers[name].uv.foreach_set("vector", uv.ravel())
        mesh.uv_layers[name].pin.foreach_set("value", chosen)
        first, second = agent.uv.auto_seams(plain), agent.uv.auto_seams(pinned)
        # Held, the pins collapsed the whole unwrap to a point (1 island, no stretch measurable).
        # Not the seams themselves: the sphere's near-ties go either way on any change to its data.
        self.assertEqual(second["islands"], first["islands"])
        self.assertIsNotNone(second["stretch"]["p95"])
        self.assertAlmostEqual(second["stretch"]["p95"], first["stretch"]["p95"], places=4)

    def test_degenerate_faces_do_not_make_islands(self) -> None:
        # A flat strip whose middle row of 80 quads has no area (its two rows of vertices coincide).
        columns = 80
        verts = [(i * 0.1, y, 0.0) for y in (0.0, 1.0, 1.0, 2.0) for i in range(columns + 1)]
        faces = [(r * (columns + 1) + i, r * (columns + 1) + i + 1, (r + 1) * (columns + 1) + i + 1,
                  (r + 1) * (columns + 1) + i) for r in range(3) for i in range(columns)]
        mesh = bpy.data.meshes.new("Strip")
        mesh.from_pydata(verts, [], faces)
        obj = bpy.data.objects.new("Strip", mesh)
        bpy.context.scene.collection.objects.link(obj)
        report = agent.uv.auto_seams(obj)
        self.assertLessEqual(report["islands"], 3, report.get("warning"))
        self.assertNotIn("max_islands", report.get("warning", ""))
        # Blender's solver gives such an island up, and once left all of it on one point.
        self.assertNotIn("no room", report.get("warning", ""))
        whole = np.zeros(len(mesh.edges), dtype=np.bool_)
        with agent._seams.Unwrapper(obj, "UVMap", "MINIMUM_STRETCH") as unwrapper:
            uvs, islands = unwrapper.unwrap(whole)
        self.assertEqual(islands.max(), 0)
        self.assertGreater(np.ptp(uvs, axis=0).min(), 0.1)
        self.assertFalse(agent._seams.squeezed(agent._seams.graph(obj), uvs, islands).any())
        self.assertTrue(agent._seams.squeezed(agent._seams.graph(obj), np.zeros_like(uvs), islands).any())

    def test_a_deep_pocket_unwraps_the_same_each_time(self) -> None:
        """A glove's finger: the faces at its end start out almost collapsed, and the solver's system is singular to rounding."""
        for sides, rings, seed, step, rough in ((5, 41, 537219, 0.4, 0.0), (8, 46, 660050, 0.2, 0.15), (8, 28, 180323, 1.5, 0.4)):
            around = np.arange(sides) * 2.0 * np.pi / sides
            spots = np.array([(np.cos(turn), np.sin(turn), step * ring) for ring in range(rings) for turn in around] + [(0.0, 0.0, step * rings)])
            spots += rough * np.random.default_rng(seed).normal(size=spots.shape)
            faces: list[tuple[int, ...]] = [(ring * sides + k, ring * sides + (k + 1) % sides, (ring + 1) * sides + (k + 1) % sides, (ring + 1) * sides + k)
                                            for ring in range(rings - 1) for k in range(sides)]
            faces += [((rings - 1) * sides + k, (rings - 1) * sides + (k + 1) % sides, rings * sides) for k in range(sides)]
            mesh = bpy.data.meshes.new("Pocket")
            mesh.from_pydata((0.01 * spots).tolist(), [], faces)
            _ = mesh.uv_layers.new(name="UVMap")
            obj = bpy.data.objects.new("Pocket", mesh)
            bpy.context.collection.objects.link(obj)
            with self.subTest(sides=sides, rings=rings):
                uncut = np.zeros(len(mesh.edges), dtype=np.bool_)
                with agent._seams.Unwrapper(obj, "UVMap", "MINIMUM_STRETCH") as unwrapper:
                    maps = [np.array(unwrapper.unwrap(uncut)[0]) for _ in range(8)]
                self.assertTrue(np.isfinite(maps[0]).all())
                for other in maps[1:]:
                    np.testing.assert_array_equal(other, maps[0])
                # Few faces are folded over, and those at the very end.
                corners = np.array([triangle.loops[:] for triangle in mesh.loop_triangles])
                a, b = maps[0][corners[:, 1]] - maps[0][corners[:, 0]], maps[0][corners[:, 2]] - maps[0][corners[:, 0]]
                turned = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
                self.assertLess(min(np.mean(turned < 0.0), np.mean(turned > 0.0)), 0.2)

    def test_many_large_pieces_unwrap_the_same_each_time(self) -> None:
        """They are solved at the same time, and none may work with what another one has written."""
        size = 60
        across, along = np.meshgrid(np.arange(size + 1.0), np.arange(size + 1.0))
        index = np.arange(across.size).reshape(across.shape)
        quads = np.stack([index[:-1, :-1], index[:-1, 1:], index[1:, 1:], index[1:, :-1]], axis=-1).reshape(-1, 4)
        spots = [np.stack([across + 1.2 * size * k, along, 3.0 * (4 + k % 5) * np.exp(-((across - 25.0) ** 2 + (along - 20.0) ** 2) / 40.0)], axis=-1).reshape(-1, 3)
                 for k in range(24)]
        mesh = bpy.data.meshes.new("Hills")
        mesh.from_pydata((0.01 * np.concatenate(spots)).tolist(), [], np.concatenate([quads + k * across.size for k in range(24)]).tolist())
        _ = mesh.uv_layers.new(name="UVMap")
        obj = bpy.data.objects.new("Hills", mesh)
        bpy.context.collection.objects.link(obj)
        bpy.context.view_layer.objects.active = obj
        obj.select_set(True)
        maps: list[np.ndarray] = []
        for _ in range(2):
            _ = bpy.ops.object.mode_set(mode='EDIT')
            _ = bpy.ops.mesh.select_all(action='SELECT')
            _ = bpy.ops.uv.reset()
            _ = bpy.ops.uv.unwrap(method='MINIMUM_STRETCH', iterations=16, margin=0.0)
            _ = bpy.ops.object.mode_set(mode='OBJECT')
            uvs = np.zeros(len(mesh.loops) * 2, dtype=np.float32)
            mesh.uv_layers[0].uv.foreach_get("vector", uvs)
            maps.append(uvs)
        np.testing.assert_array_equal(maps[1], maps[0])

    def test_lay_flat_gives_every_face_a_place(self) -> None:
        """The search for seams stops with islands that still lie over themselves: they are parted."""
        _ = bpy.ops.mesh.primitive_monkey_add()
        obj = active()
        folded = agent.uv.auto_seams(obj, max_islands=4)
        before = agent.health.report(obj, self_intersections=False)["uv"]
        self.assertGreater(before["overlapping_faces"], 0, folded)
        report = agent.uv.auto_seams(obj, max_islands=4, lay_flat=True)
        after = agent.health.report(obj, self_intersections=False)["uv"]
        self.assertEqual((after["overlapping_faces"], after["zero_area_faces"], after["flipped_faces"]), (0, 0, 0))
        self.assertEqual(after["out_of_bounds_faces"], 0)
        self.assertGreater(report["islands"], folded["islands"])
        self.assertEqual(report["islands"], after["islands"])
        self.assertNotIn("overlap", report.get("warning", ""))
        # Its seams are the islands' borders, so another unwrap by them has the same islands.
        self.assertEqual(int(seam_flags(obj).sum()), report["seam_edges"])
        for bad in (1, "yes", None):
            with self.assertRaisesRegex(TypeError, "lay_flat"):
                _ = agent.uv.auto_seams(obj, lay_flat=bad)  # pyright: ignore[reportArgumentType]

    def test_bad_arguments_name_themselves(self) -> None:
        _ = bpy.ops.mesh.primitive_monkey_add()
        obj = active()
        cases: list[tuple[str, type[Exception], str]] = [
            ("auto_seams(obj, max_stretch=0)", ValueError, "max_stretch"),
            ("auto_seams(obj, hard_angle=200)", ValueError, "hard_angle"),
            ("auto_seams(obj, max_islands=0)", ValueError, "max_islands"),
            ("auto_seams(obj, iterations=-1)", ValueError, "iterations"),
            ("auto_seams(obj, method='MINIMUM')", ValueError, "MINIMUM_STRETCH"),
            ("auto_seams(bpy.data.objects.new('E', None))", TypeError, "mesh"),
            ("visibility(obj, weights='ground')", ValueError, "GROUND"),
            ("visibility(obj, directions=0)", ValueError, "directions"),
            ("unwrap(obj, seams='SMART')", ValueError, "seams"),
            ("unwrap(obj, seams='KEEP', hide=False)", TypeError, "AUTO"),
            ("unwrap(obj, px_per_m=-1)", ValueError, "px_per_m"),
        ]
        namespace = {"obj": obj, "bpy": bpy, **{name: getattr(agent.uv, name)
                                                for name in ("auto_seams", "visibility", "unwrap")}}
        for code, kind, word in cases:
            with self.subTest(code=code):
                with self.assertRaises(kind) as caught:
                    eval(code, namespace)  # The literal calls above; strings, so bad types get past the type checker.
                self.assertIn(word, str(caught.exception))


if __name__ == "__main__":
    unittest.main()
