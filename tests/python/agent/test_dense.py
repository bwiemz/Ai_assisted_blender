# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# pyright: reportUninitializedInstanceVariable=false, reportMissingImports=false, reportAny=false
# pyright: reportUnknownParameterType=false

"""Region editing and bulk operations on dense meshes: ``agent.dense``."""

import math
import time
import unittest
from collections.abc import Callable
from typing import Any, cast, override

import bmesh
import bpy
import numpy as np
from agent import dense, health
from mathutils import Matrix


def link(obj: bpy.types.Object) -> bpy.types.Object:
    bpy.context.scene.collection.objects.link(obj)
    return obj


def uv_of(points: np.ndarray) -> np.ndarray:
    """A linear projection: interpolating positions interpolates these UVs exactly."""
    return np.stack((0.3 * points[:, 0] + 0.5 * points[:, 1],
                     0.7 * points[:, 2] - 0.2 * points[:, 1]), axis=1)


def closed_box(name: str, cuts: int = 6) -> bpy.types.Object:
    """A closed all-quad box (manifold, no boundary) with a UV map, a float attribute, a vertex
    group and a material."""
    mesh = bpy.data.meshes.new(name)
    bm = bmesh.new()
    _ = bmesh.ops.create_cube(bm, size=2.0)
    _ = bmesh.ops.subdivide_edges(bm, edges=list(bm.edges), cuts=cuts, use_grid_fill=True)
    bm.to_mesh(mesh)
    bm.free()
    obj = link(bpy.data.objects.new(name, mesh))
    add_layers(obj)
    return obj


def grid(name: str, n: int, size: float = 1.0) -> bpy.types.Object:
    """An open n x n quad grid from -size to size, built from arrays."""
    axis = np.linspace(-size, size, n + 1)
    x, y = np.meshgrid(axis, axis, indexing="xy")
    positions = np.stack((x, y, np.zeros_like(x)), axis=-1).reshape(-1, 3).astype(np.float32)
    corner = (np.arange(n)[:, None] * (n + 1) + np.arange(n)[None, :]).ravel()
    quads = np.stack((corner, corner + 1, corner + n + 2, corner + n + 1), axis=-1).ravel().astype(np.int32)
    mesh = bpy.data.meshes.new(name)
    mesh.vertices.add(len(positions))
    mesh.vertices.foreach_set("co", positions.ravel())
    mesh.loops.add(len(quads))
    mesh.loops.foreach_set("vertex_index", quads)
    mesh.polygons.add(n * n)
    mesh.polygons.foreach_set("loop_start", np.arange(0, 4 * n * n, 4, dtype=np.int32))
    mesh.update(calc_edges=True)
    return link(bpy.data.objects.new(name, mesh))


def add_layers(obj: bpy.types.Object) -> None:
    mesh = obj.data
    assert isinstance(mesh, bpy.types.Mesh)
    p = positions(obj)
    uv = mesh.uv_layers.new(name="UVMap")
    assert uv is not None
    corner_verts = np.zeros(len(mesh.loops), dtype=np.int32)
    mesh.loops.foreach_get("vertex_index", corner_verts)
    uv.data.foreach_set("uv", uv_of(p[corner_verts]).astype(np.float32).ravel())
    heat = mesh.attributes.new("heat", 'FLOAT', 'POINT')
    assert isinstance(heat, bpy.types.FloatAttribute)
    heat.data.foreach_set("value", p[:, 0].astype(np.float32))
    group = obj.vertex_groups.new(name="group")
    for i, co in enumerate(p):
        group.add([i], float(0.5 + 0.25 * co[0]), 'REPLACE')
    mesh.materials.append(bpy.data.materials.new(f"{obj.name}_mat"))


def positions(obj: bpy.types.Object) -> np.ndarray:
    mesh = obj.data
    assert isinstance(mesh, bpy.types.Mesh)
    out = np.zeros(len(mesh.vertices) * 3, dtype=np.float32)
    mesh.vertices.foreach_get("co", out)
    return out.reshape(-1, 3).astype(np.float64)


def set_positions(obj: bpy.types.Object, values: np.ndarray) -> None:
    mesh = obj.data
    assert isinstance(mesh, bpy.types.Mesh)
    mesh.vertices.foreach_set("co", values.astype(np.float32).ravel())
    mesh.update()


def point_ints(obj: bpy.types.Object, name: str) -> np.ndarray:
    mesh = obj.data
    assert isinstance(mesh, bpy.types.Mesh)
    attribute = mesh.attributes[name]
    assert isinstance(attribute, bpy.types.IntAttribute)
    out = np.zeros(len(mesh.vertices), dtype=np.int32)
    attribute.data.foreach_get("value", out)
    return out


def floats(obj: bpy.types.Object, name: str) -> np.ndarray:
    mesh = obj.data
    assert isinstance(mesh, bpy.types.Mesh)
    attribute = mesh.attributes[name]
    assert isinstance(attribute, bpy.types.FloatAttribute)
    out = np.zeros(len(attribute.data), dtype=np.float32)
    attribute.data.foreach_get("value", out)
    return out


def corner_uvs(obj: bpy.types.Object) -> tuple[np.ndarray, np.ndarray]:
    """(uv per corner, position of each corner's vertex)."""
    mesh = obj.data
    assert isinstance(mesh, bpy.types.Mesh)
    uv = np.zeros(len(mesh.loops) * 2, dtype=np.float32)
    mesh.uv_layers["UVMap"].data.foreach_get("uv", uv)
    corner_verts = np.zeros(len(mesh.loops), dtype=np.int32)
    mesh.loops.foreach_get("vertex_index", corner_verts)
    return uv.reshape(-1, 2).astype(np.float64), positions(obj)[corner_verts]


def seams(obj: bpy.types.Object) -> dict[str, Any]:
    return health.report(obj, evaluated=False, check_uv=False, self_intersections=False)


def in_edit_mode(obj: bpy.types.Object, edit: Callable[[bmesh.types.BMesh], object]) -> None:
    """Run ``edit`` on the object's edit-mode BMesh, entering and leaving edit mode."""
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    _ = bpy.ops.object.mode_set(mode='EDIT')
    mesh = obj.data
    assert isinstance(mesh, bpy.types.Mesh)
    bm = bmesh.from_edit_mesh(mesh)
    _ = edit(bm)
    bmesh.update_edit_mesh(mesh)
    _ = bpy.ops.object.mode_set(mode='OBJECT')


class DenseTest(unittest.TestCase):
    @override
    def setUp(self) -> None:
        _ = bpy.ops.wm.read_homefile(use_empty=True)

    def test_roundtrip_positions(self) -> None:
        obj = closed_box("src")
        obj.location = (3.0, 0.0, 0.0)
        bpy.context.view_layer.update()
        mesh = obj.data
        assert isinstance(mesh, bpy.types.Mesh)
        before = positions(obj)
        heat_before = floats(obj, "heat")
        counts = (len(mesh.vertices), len(mesh.edges), len(mesh.polygons), len(mesh.loops))

        patch = dense.extract_region(obj, sphere=((4.0, 0.0, 0.0), 0.6))  # world space: the +X side
        pm = patch.data
        assert isinstance(pm, bpy.types.Mesh)
        self.assertEqual(patch.name, "src_patch")
        self.assertTrue(0 < len(pm.polygons) < len(mesh.polygons))
        self.assertEqual(patch.matrix_world, obj.matrix_world)
        self.assertEqual(list(pm.materials), list(mesh.materials))
        self.assertIn("group", patch.vertex_groups)
        src = point_ints(patch, "agent_src_vert")
        np.testing.assert_allclose(positions(patch), before[src])
        self.assertTrue(np.all(before[src][:, 0] > 0.3))

        # Edit: move, reheat, reweight; the topology stays.
        offset = np.array([0.1, 0.0, 0.05])
        set_positions(patch, positions(patch) + offset)
        patch_heat = pm.attributes["heat"]
        assert isinstance(patch_heat, bpy.types.FloatAttribute)
        patch_heat.data.foreach_set("value", np.full(len(pm.vertices), 7.0, dtype=np.float32))
        patch.vertex_groups["group"].add([0], 0.125, 'REPLACE')
        result = dense.merge_region(patch)
        self.assertEqual(result["mode"], "values")
        self.assertNotIn("src_patch", bpy.data.objects)
        self.assertNotIn("src_patch", bpy.data.meshes)

        after = positions(obj)
        moved = np.zeros(len(after), dtype=bool)
        moved[src] = True
        np.testing.assert_allclose(after[moved], before[moved] + offset, atol=1e-6)
        np.testing.assert_allclose(after[~moved], before[~moved])
        heat = floats(obj, "heat")
        np.testing.assert_allclose(heat[moved], 7.0)
        np.testing.assert_allclose(heat[~moved], heat_before[~moved])
        self.assertAlmostEqual(obj.vertex_groups["group"].weight(int(src[0])), 0.125, places=6)
        self.assertEqual((len(mesh.vertices), len(mesh.edges), len(mesh.polygons), len(mesh.loops)), counts)
        self.assertEqual(seams(obj)["boundary_edges"], 0)

        # A merged patch kept around can't merge again; a changed source refuses the merge.
        patch = dense.extract_region(obj, faces=[0, 1, 2])
        _ = dense.merge_region(patch, delete_patch=False)
        with self.assertRaisesRegex(ValueError, "merged already"):
            _ = dense.merge_region(patch)
        patch = dense.extract_region(obj, faces=[0, 1, 2])
        doomed = np.zeros(len(mesh.vertices), dtype=bool)
        doomed[-1] = True
        _ = dense.delete(obj, doomed)
        with self.assertRaisesRegex(ValueError, "changed since"):
            _ = dense.merge_region(patch)

        with self.assertRaisesRegex(ValueError, "exactly one"):
            _ = dense.extract_region(obj, faces=[0], sphere=((0, 0, 0), 1.0))
        with self.assertRaisesRegex(ValueError, "out of range"):
            _ = dense.extract_region(obj, faces=[10**6])
        with self.assertRaisesRegex(ValueError, "no face"):
            _ = dense.extract_region(obj, sphere=((100.0, 0.0, 0.0), 0.1))
        self.assertEqual(sum(1 for m in bpy.data.meshes if m.name.startswith("src_patch")), 2)

    def test_topology_change_merges_watertight(self) -> None:
        obj = closed_box("box")
        mesh = obj.data
        assert isinstance(mesh, bpy.types.Mesh)
        self.assertEqual(seams(obj)["boundary_edges"], 0)
        faces_before = len(mesh.polygons)

        patch = dense.extract_region(obj, box=((0.4, -2.0, -2.0), (2.0, 2.0, 2.0)))
        pm = patch.data
        assert isinstance(pm, bpy.types.Mesh)
        region = len(pm.polygons)
        self.assertGreater(seams(patch)["boundary_edges"], 0)  # the patch is open

        def subdivide(bm: bmesh.types.BMesh) -> None:
            _ = bmesh.ops.subdivide_edges(bm, edges=list(bm.edges), cuts=1, use_grid_fill=True)

        in_edit_mode(patch, subdivide)
        self.assertEqual(len(pm.polygons), 4 * region)
        result = dense.merge_region(patch)
        self.assertEqual(result["mode"], "replace")
        self.assertEqual(result["edges_unmatched"], 0)
        self.assertGreater(result["edges_spliced"], 0)
        self.assertEqual(result["verts_spliced"], result["edges_spliced"])  # one cut per edge
        self.assertEqual(result["health"]["boundary_edges"], 0)
        self.assertEqual(result["health"]["non_manifold_edges"], 0)
        self.assertEqual(len(mesh.polygons), faces_before - region + 4 * region)
        report = seams(obj)
        self.assertEqual((report["boundary_edges"], report["non_manifold_edges"], report["loose_verts"]), (0, 0, 0))
        self.assertEqual(report["islands"], 1)

        # UVs were linear in position: every corner, spliced or new, still is.
        uv, where = corner_uvs(obj)
        np.testing.assert_allclose(uv, uv_of(where), atol=1e-5)
        # Weights and the float attribute came through for every vertex (patch or source).
        p = positions(obj)
        np.testing.assert_allclose(floats(obj, "heat"), p[:, 0], atol=1e-5)
        group = obj.vertex_groups["group"]
        for i in range(0, len(p), 7):
            self.assertAlmostEqual(group.weight(i), 0.5 + 0.25 * p[i, 0], places=5)
        self.assertEqual(len(mesh.materials), 1)

    def test_extrude_welds_the_border_not_the_copy(self) -> None:
        obj = closed_box("box", cuts=4)
        mesh = obj.data
        assert isinstance(mesh, bpy.types.Mesh)
        patch = dense.extract_region(obj, box=((0.6, -2.0, -2.0), (2.0, 2.0, 2.0)))
        border = seams(patch)["boundary_edges"]

        def extrude(bm: bmesh.types.BMesh) -> None:
            # As edit mode's Extrude Region: the originals go, side walls join the moved copy.
            originals: list[bmesh.types.BMVert | bmesh.types.BMEdge | bmesh.types.BMFace] = list(bm.faces)
            made = bmesh.ops.extrude_face_region(bm, geom=originals)
            moved = [e for e in made["geom"] if isinstance(e, bmesh.types.BMVert)]
            bmesh.ops.delete(bm, geom=originals, context='FACES')
            bmesh.ops.translate(bm, vec=(0.3, 0.0, 0.0), verts=moved)

        in_edit_mode(patch, extrude)
        before = len(mesh.polygons)
        result = dense.merge_region(patch)
        self.assertEqual(result["mode"], "replace")
        self.assertEqual(result["edges_unmatched"], 0)
        self.assertEqual(result["edges_spliced"], 0)
        self.assertEqual(result["health"]["boundary_edges"], 0)
        self.assertEqual(result["health"]["non_manifold_edges"], 0)
        self.assertEqual(len(mesh.polygons), before + border)  # the region's faces plus side walls
        self.assertGreater(positions(obj)[:, 0].max(), 1.25)  # the cap moved out

    def test_select_and_bulk_ops(self) -> None:
        obj = grid("grid", 20)
        mesh = obj.data
        assert isinstance(mesh, bpy.types.Mesh)
        p = positions(obj)
        heat = mesh.attributes.new("heat", 'FLOAT', 'POINT')
        assert isinstance(heat, bpy.types.FloatAttribute)
        heat.data.foreach_set("value", (p[:, 0] + 1.0).astype(np.float32))

        mask = dense.select(obj, where="@P.x > 0.5 and @heat < 1.9")
        np.testing.assert_array_equal(mask, (p[:, 0] > 0.5) & (p[:, 0] + 1.0 < 1.9))
        near = dense.select(obj, where="distance(@P, vector(0.2, 0, 0)) < 0.3")
        np.testing.assert_array_equal(near, np.linalg.norm(p - [0.2, 0.0, 0.0], axis=1) < 0.3)
        self.assertEqual(int(dense.select(obj, where="@ptnum % 2 == 0").sum()), (len(p) + 1) // 2)
        self.assertTrue(dense.select(obj, where="@N.z > 0.99").all())
        self.assertTrue(dense.select(obj, where="1 if @P.x < 0 else 0 if @P.x > 0 else 1")[p[:, 0] < 0].all())
        rand = dense.select(obj, where="rand(@ptnum) < 0.5")
        self.assertTrue(0.3 < rand.mean() < 0.7)
        np.testing.assert_array_equal(rand, dense.select(obj, where="rand(@ptnum) < 0.5"))  # stable
        for bad, message in (("@P > 1", "vector"), ("foo(1)", "unknown function"),
                             ("__import__('os')", "unknown function"), ("@nope > 0", "no attribute"),
                             ("1 +", "syntax"), ("x > 1", "unknown name"), ("@P", "vector"),
                             ("length(@P.x)", "vector"), ("'a' < 'b'", "numbers")):
            with self.subTest(bad=bad), self.assertRaisesRegex(dense.SelectError, message):
                _ = dense.select(obj, where=bad)

        # Transform: local and world.
        moved = dense.transform(obj, mask, Matrix.Translation((0.0, 0.0, 1.0)))
        self.assertEqual(moved, int(mask.sum()))
        after = positions(obj)
        np.testing.assert_allclose(after[mask, 2], 1.0)
        np.testing.assert_allclose(after[~mask, 2], 0.0)
        obj.scale = (2.0, 2.0, 2.0)
        bpy.context.view_layer.update()
        _ = dense.transform(obj, None, Matrix.Translation((0.0, 0.0, 1.0)), space="WORLD")
        np.testing.assert_allclose(positions(obj)[~mask, 2], 0.5, atol=1e-6)

        # Smooth: a spike in the middle flattens; vertices outside the mask stay.
        spiky = positions(obj)
        spiky[:, 2] = 0.0
        centre = int(np.argmin(np.linalg.norm(spiky[:, :2], axis=1)))
        spiky[centre, 2] = 1.0
        set_positions(obj, spiky)
        inner = np.linalg.norm(spiky[:, :2], axis=1) < 0.5
        self.assertEqual(dense.smooth(obj, inner, iterations=10, factor=0.5), int(inner.sum()))
        smoothed = positions(obj)
        self.assertLess(smoothed[centre, 2], 0.2)
        np.testing.assert_allclose(smoothed[~inner], spiky[~inner])

        # Fill: an existing attribute, a new color, a face attribute (faces with all vertices in).
        self.assertEqual(dense.fill_attribute(obj, "heat", mask, 3.0), int(mask.sum()))
        np.testing.assert_allclose(floats(obj, "heat")[mask], 3.0)
        _ = dense.fill_attribute(obj, "tint", mask, (1.0, 0.5, 0.25, 1.0))
        self.assertEqual(mesh.attributes["tint"].data_type, 'FLOAT_COLOR')
        faces = dense.fill_attribute(obj, "flag", mask, 1, domain='FACE', type='BOOLEAN')
        flag = mesh.attributes["flag"]
        assert isinstance(flag, bpy.types.BoolAttribute)
        flags = np.zeros(len(mesh.polygons), dtype=bool)
        flag.data.foreach_get("value", flags)
        self.assertEqual(int(flags.sum()), faces)
        self.assertGreater(faces, 0)
        with self.assertRaisesRegex(ValueError, "takes 3"):
            _ = dense.fill_attribute(obj, "position", None, 1.0)

        # Delete, then shape keys refused.
        verts = len(mesh.vertices)
        removed = dense.delete(obj, mask)
        self.assertEqual(removed["verts"], int(mask.sum()))
        self.assertEqual(len(mesh.vertices), verts - int(mask.sum()))
        self.assertEqual(dense.delete(obj, np.zeros(len(mesh.vertices), dtype=bool)),
                         {"verts": 0, "edges": 0, "faces": 0})
        with self.assertRaisesRegex(ValueError, "one value per vertex"):
            _ = dense.delete(obj, [True])
        _ = obj.shape_key_add(name="Basis")
        with self.assertRaisesRegex(ValueError, "shape keys"):
            _ = dense.transform(obj, None, Matrix())
        with self.assertRaisesRegex(ValueError, "shape keys"):
            _ = dense.extract_region(obj, faces=[0])

    def test_merge_from_edit_mode_and_refusals(self) -> None:
        obj = closed_box("src")
        mesh = obj.data
        assert isinstance(mesh, bpy.types.Mesh)
        before = positions(obj)

        # Merged straight from edit mode: the edits are read, the patch leaves edit mode and goes.
        patch = dense.extract_region(obj, faces=[0, 1, 2, 3])
        src = point_ints(patch, "agent_src_vert")
        bpy.context.view_layer.objects.active = patch
        patch.select_set(True)
        _ = bpy.ops.object.mode_set(mode='EDIT')
        pm = patch.data
        assert isinstance(pm, bpy.types.Mesh)
        bm = bmesh.from_edit_mesh(pm)
        for vert in bm.verts:
            vert.co.z += 0.25
        bmesh.update_edit_mesh(pm)
        result = dense.merge_region(patch)
        self.assertEqual(result["mode"], "values")
        self.assertNotIn("src_patch", bpy.data.objects)
        self.assertEqual(bpy.context.mode, 'OBJECT')
        np.testing.assert_allclose(positions(obj)[src], before[src] + [0.0, 0.0, 0.25], atol=1e-6)

        # A refused merge leaves the source as it was and the patch mergeable (its record kept).
        groups, slots = [g.name for g in obj.vertex_groups], len(mesh.materials)
        patch = dense.extract_region(obj, faces=[0, 1, 2])
        _ = patch.vertex_groups.new(name="added")
        assert isinstance(patch.data, bpy.types.Mesh)
        patch.data.materials.append(bpy.data.materials.new("Added"))
        doomed = np.zeros(len(mesh.vertices), dtype=bool)
        doomed[-1] = True
        _ = dense.delete(obj, doomed)
        with self.assertRaisesRegex(ValueError, "changed since"):
            _ = dense.merge_region(patch)
        self.assertEqual([g.name for g in obj.vertex_groups], groups)
        self.assertEqual(len(mesh.materials), slots)
        self.assertIsNotNone(patch.get("agent_region"))

        # Expressions that fail inside numbers or the parser are SelectErrors, not other errors.
        self.assertEqual(len(dense.select(obj, where="log(@P.x, 0) > 0")), len(mesh.vertices))
        for bad in ("@P[True] > 0", "1" + "0" * 400 + " > 0", "-" * 1500 + "1 > 0", "1 > \x00"):
            with self.subTest(bad=bad[:20]), self.assertRaises(dense.SelectError):
                _ = dense.select(obj, where=bad)
        with self.assertRaisesRegex(ValueError, "out of range"):
            _ = dense.extract_region(obj, faces=np.array([2**33], dtype=np.int64))

    def test_speed_vs_edit_mode(self) -> None:
        """On 1 M faces, extract -> edit -> merge of a ~5 k face region against one full edit-mode
        round trip (enter and leave)."""
        obj = grid("dense", 1000)
        mesh = obj.data
        assert isinstance(mesh, bpy.types.Mesh)
        self.assertEqual(len(mesh.polygons), 1_000_000)
        radius = math.sqrt(5000 * (2.0 / 1000) ** 2 / math.pi)

        def full_round_trip() -> float:
            bpy.context.view_layer.objects.active = obj
            start = time.perf_counter()
            _ = bpy.ops.object.mode_set(mode='EDIT')
            _ = bpy.ops.object.mode_set(mode='OBJECT')
            return time.perf_counter() - start

        def lift(bm: bmesh.types.BMesh) -> None:
            for vert in bm.verts:
                vert.co.z += 0.01

        def region_trip() -> tuple[float, int, str]:
            start = time.perf_counter()
            patch = dense.extract_region(obj, sphere=((0.0, 0.0, 0.0), radius))
            pm = patch.data
            assert isinstance(pm, bpy.types.Mesh)
            faces = len(pm.polygons)
            in_edit_mode(patch, lift)
            mode = dense.merge_region(patch)["mode"]
            return time.perf_counter() - start, faces, mode

        edit = min(full_round_trip() for _ in range(2))
        trips = [region_trip() for _ in range(3)]
        region, faces, mode = min(trips)
        print(f"dense speed: full edit-mode round trip {edit * 1000:.0f} ms; extract -> edit -> merge of "
              f"{faces} faces {region * 1000:.1f} ms ({100.0 * region / edit:.1f}%)")
        self.assertEqual(mode, "values")
        self.assertTrue(4000 < faces < 6000, faces)
        self.assertLess(region, 0.25 * edit)
        self.assertAlmostEqual(float(positions(obj)[:, 2].max()), 0.03, places=5)


def signed_volume(mesh: bpy.types.Mesh) -> float:
    """Volume enclosed by a quad mesh's faces: positive when they face out."""
    co = np.zeros(len(mesh.vertices) * 3, dtype=np.float64)
    mesh.vertices.foreach_get("co", co)
    corner_verts = np.zeros(len(mesh.loops), dtype=np.int32)
    mesh.loops.foreach_get("vertex_index", corner_verts)
    quads = co.reshape(-1, 3)[corner_verts.reshape(-1, 4)]
    a, b, c, d = quads[:, 0], quads[:, 1], quads[:, 2], quads[:, 3]
    return float((np.einsum("ij,ij->i", a, np.cross(b, c)) + np.einsum("ij,ij->i", a, np.cross(c, d))).sum() / 6.0)


class MakeDenseTest(unittest.TestCase):
    """``_agent.make_dense``: the quad cube-sphere the 50-100M sculpting benchmarks run on."""

    @override
    def setUp(self) -> None:
        _ = bpy.ops.wm.read_homefile(use_empty=True)

    def make(self, faces: int, **options: Any) -> tuple[bpy.types.Object, dict[str, Any]]:
        import _agent

        mesh = bpy.data.meshes.new("Dense")
        found = _agent.make_dense(mesh, faces, **options)
        return link(bpy.data.objects.new("Dense", mesh)), found

    def test_sphere_is_a_closed_unit_quad_sphere(self) -> None:
        obj, found = self.make(9600)  # 6 x 40 x 40
        mesh = obj.data
        assert isinstance(mesh, bpy.types.Mesh)
        self.assertEqual(found, {"verts": 9602, "faces": 9600, "spatial_order": True})
        self.assertEqual((len(mesh.vertices), len(mesh.polygons), len(mesh.loops)), (9602, 9600, 38400))
        sizes = np.zeros(len(mesh.polygons), dtype=np.int32)
        mesh.polygons.foreach_get("loop_total", sizes)
        self.assertTrue((sizes == 4).all())
        np.testing.assert_allclose(np.linalg.norm(positions(obj), axis=1), 1.0, atol=1e-6)
        report = seams(obj)
        self.assertEqual((report["boundary_edges"], report["non_manifold_edges"]), (0, 0))
        # Faces out (positive), and close to the unit ball's volume.
        self.assertAlmostEqual(signed_volume(mesh) / (4.0 / 3.0 * math.pi), 1.0, delta=0.01)

    def test_cube_order_and_replacing(self) -> None:
        cube, found = self.make(10_000, shape="CUBE")  # n = round(sqrt(10000 / 6)) = 41
        self.assertEqual(found["faces"], 6 * 41 * 41)
        np.testing.assert_allclose(np.abs(positions(cube)).max(axis=1), 1.0, atol=1e-6)
        mesh = cube.data
        assert isinstance(mesh, bpy.types.Mesh)
        self.assertGreater(signed_volume(mesh), 7.99)  # the 2 x 2 x 2 cube, facing out
        # Spatial order only reorders: the same points, in another order.
        ordered, _found = self.make(9600, spatial_order=True)
        plain, found = self.make(9600, spatial_order=False)
        self.assertFalse(found["spatial_order"])
        a, b = positions(ordered), positions(plain)
        self.assertFalse(np.array_equal(a, b))
        np.testing.assert_array_equal(a[np.lexsort(a.T)], b[np.lexsort(b.T)])
        # It replaces what the mesh held.
        import _agent

        _ = _agent.make_dense(mesh, 600)
        self.assertEqual((len(mesh.vertices), len(mesh.polygons)), (602, 600))

    def test_refusals(self) -> None:
        import _agent

        mesh = bpy.data.meshes.new("Dense")
        for faces in (5, 500_000_001):
            with self.assertRaisesRegex(ValueError, "faces must be from 6 to 500000000"):
                _ = _agent.make_dense(mesh, faces)
        with self.assertRaisesRegex(ValueError, "shape must be SPHERE or CUBE"):
            _ = _agent.make_dense(mesh, 600, shape="TORUS")
        with self.assertRaises(TypeError):
            _ = _agent.make_dense(cast(Any, bpy.data.curves.new("Curve", 'CURVE')), 600)  # the wrong type on purpose
        self.assertEqual(len(mesh.vertices), 0)


if __name__ == "__main__":
    unittest.main()
