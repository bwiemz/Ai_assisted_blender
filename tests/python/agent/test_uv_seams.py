# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# pyright: reportPrivateUsage=false

"""``agent.uv.auto_seams``, ``visibility`` and ``unwrap``: seams cut to a distortion target."""

import math
import unittest
from typing import override

import agent
import agent._seams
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
        np.testing.assert_array_equal(plain_unwrap(other), before)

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
