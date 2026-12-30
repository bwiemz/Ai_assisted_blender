# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Sculpting dense meshes (gap list 3, G15): the persistent index that strokes and stamps use at or
above ``agent.sculpt.DENSE_FACES``. The index path must give the per-call path's results; the
tests lower the threshold to compare them on small meshes, and use 2M-face meshes only where the
threshold itself is the point.
"""

import math
import time
import unittest
from collections.abc import Generator
from contextlib import contextmanager
from typing import Any, override

import _agent
import bmesh
import bpy
import numpy as np
from agent import checkpoint, dense, sculpt, snapshot
from mathutils import Vector

#: Brush settings per brush for the comparison: symmetry, front faces only, invert, pressure.
VARIANTS: dict[str, dict[str, Any]] = {
    "DRAW": {"symmetry": "X"},
    "CLAY": {"front_faces_only": True},
    "CLAY_STRIPS": {},
    "INFLATE": {"invert": True},
    "CREASE": {"symmetry": "XZ"},
    "PINCH": {},
    "SMOOTH": {"symmetry": "X"},
    "FLATTEN": {"front_faces_only": True},
    "FILL": {},
    "SCRAPE": {"invert": True},
    "GRAB": {"front_faces_only": True, "symmetry": "X"},
    "SNAKE_HOOK": {"symmetry": "X"},
    "LAYER": {"pressure": True},
    "MASK": {"symmetry": "X"},
}


def link(mesh: bpy.types.Mesh) -> bpy.types.Object:
    obj = bpy.data.objects.new(mesh.name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def positions(obj: bpy.types.Object) -> np.ndarray:
    mesh = obj.data
    assert isinstance(mesh, bpy.types.Mesh)
    out = np.zeros(len(mesh.vertices) * 3, dtype=np.float32)
    mesh.vertices.foreach_get("co", out)
    return out.reshape(-1, 3)


def set_positions(obj: bpy.types.Object, values: np.ndarray) -> None:
    mesh = obj.data
    assert isinstance(mesh, bpy.types.Mesh)
    mesh.vertices.foreach_set("co", values.astype(np.float32).ravel())
    mesh.update()


def key_positions(obj: bpy.types.Object, name: str) -> np.ndarray:
    mesh = obj.data
    assert isinstance(mesh, bpy.types.Mesh) and mesh.shape_keys is not None
    out = np.zeros(len(mesh.vertices) * 3, dtype=np.float32)
    mesh.shape_keys.key_blocks[name].data.foreach_get("co", out)
    return out.reshape(-1, 3)


def mask(obj: bpy.types.Object) -> np.ndarray:
    mesh = obj.data
    assert isinstance(mesh, bpy.types.Mesh)
    attribute = mesh.attributes[".sculpt_mask"]
    assert isinstance(attribute, bpy.types.FloatAttribute)
    out = np.zeros(len(mesh.vertices), dtype=np.float32)
    attribute.data.foreach_get("value", out)
    return out


def bumpy_sphere(name: str, faces: int = 24_000) -> bpy.types.Object:
    """A quad sphere with ripples (so brush normals and planes vary), a partial mask and a loose
    vertex just above the surface where the strokes pass."""
    mesh = bpy.data.meshes.new(name)
    _ = _agent.make_dense(mesh, faces)
    obj = link(mesh)
    co = positions(obj).astype(np.float64)
    ripple = 1.0 + 0.04 * np.sin(9.0 * co[:, 0]) * np.cos(7.0 * co[:, 1]) + 0.02 * np.sin(13.0 * co[:, 2])
    set_positions(obj, co * ripple[:, None])
    mesh.vertices.add(1)
    mesh.vertices[-1].co = (0.62, 0.48, 0.66)
    attribute = mesh.attributes.new(".sculpt_mask", 'FLOAT', 'POINT')
    assert isinstance(attribute, bpy.types.FloatAttribute)
    co = positions(obj)
    attribute.data.foreach_set("value", np.clip((co[:, 2] - 0.55) * 4.0, 0.0, 0.8).astype(np.float32))
    mesh.update()
    return obj


def ngon_sphere(name: str) -> bpy.types.Object:
    """A UV sphere: triangle fans at the poles, quads, and n-gons where edges were dissolved."""
    mesh = bpy.data.meshes.new(name)
    bm = bmesh.new()
    _ = bmesh.ops.create_uvsphere(bm, u_segments=48, v_segments=24, radius=1.0)
    bm.edges.ensure_lookup_table()
    upper = [e for e in bm.edges
             if all(v.co.z > 0.5 for v in e.verts) and abs(e.verts[0].co.z - e.verts[1].co.z) > 1e-4][::5]
    _ = bmesh.ops.dissolve_edges(bm, edges=upper)
    bm.to_mesh(mesh)
    bm.free()
    assert max(p.loop_total for p in mesh.polygons) > 4
    return link(mesh)


def arc(start: float, end: float, z: float, lift: float = 1.06, points: int = 9) -> list[list[float]]:
    """Stroke points a little above the unit sphere, along a circle of latitude ``z``."""
    ring = math.sqrt(1.0 - z * z)
    return [[lift * ring * math.cos(a), lift * ring * math.sin(a), lift * z]
            for a in np.linspace(start, end, points)]


def small_vdm(side: int = 32) -> np.ndarray:
    """A 32 x 32 VDM: a dome, with some sideways push so the frame's axes matter."""
    centres = (np.arange(side) + 0.5) / side * 2.0 - 1.0
    x, y = np.meshgrid(centres, centres)
    return np.stack([0.1 * x, 0.05 * y, 0.3 * np.exp(-(x * x + y * y) / 0.2)], axis=-1).astype(np.float32)


#: A's z and B's x in ``crossing_grids``: off every grid line, so no contact is degenerate.
GRID_A_Z, GRID_B_X = 0.0071, 0.0133


def crossing_grids(n: int, b_shift: float = 0.0) -> tuple[bpy.types.Object, list[tuple[int, int]]]:
    """Two n x n quad grids over [-1, 1]: A in the plane z = GRID_A_Z, B in the plane
    x = GRID_B_X + b_shift with its faces half a face along +y from A's. Returns the object and,
    for b_shift 0, its intersecting face pairs: face j of A's column holding x = GRID_B_X crosses
    faces j - 1 and j of B's row holding z = GRID_A_Z."""
    t = np.linspace(-1.0, 1.0, n + 1)
    i, j = np.meshgrid(np.arange(n + 1), np.arange(n + 1), indexing="ij")
    a_co = np.stack([t[i], t[j], np.full(i.shape, GRID_A_Z)], axis=-1).reshape(-1, 3)
    b_co = np.stack([np.full(i.shape, GRID_B_X + b_shift), t[i] + 1.0 / n, t[j]], axis=-1).reshape(-1, 3)
    fi, fj = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    corner = (fi * (n + 1) + fj).ravel()
    quads = np.stack([corner, corner + n + 1, corner + n + 2, corner + 1], axis=-1)
    mesh = bpy.data.meshes.new("Grids")
    mesh.from_pydata(np.concatenate([a_co, b_co]).tolist(), [],
                     np.concatenate([quads, quads + (n + 1) ** 2]).tolist())
    mesh.update()
    column = int((GRID_B_X + 1.0) * n / 2.0)
    row = int((GRID_A_Z + 1.0) * n / 2.0)
    pairs = [(column * n + j, n * n + jb * n + row)
             for j in range(n) for jb in (j - 1, j) if 0 <= jb < n]
    return link(mesh), sorted(pairs)


def flat_grids(name: str, *sizes: int) -> bpy.types.Mesh:
    """One mesh of n x n quad grids over [-0.9, 0.9] in the plane z = 0, one per size, in that
    order (not linked to the scene)."""
    co_parts: list[np.ndarray] = []
    quad_parts: list[np.ndarray] = []
    offset = 0
    for n in sizes:
        t = np.linspace(-0.9, 0.9, n + 1)
        i, j = np.meshgrid(np.arange(n + 1), np.arange(n + 1), indexing="ij")
        co_parts.append(np.stack([t[i], t[j], np.zeros(i.shape)], axis=-1).reshape(-1, 3))
        fi, fj = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
        corner = (fi * (n + 1) + fj).ravel() + offset
        quad_parts.append(np.stack([corner, corner + n + 1, corner + n + 2, corner + 1], axis=-1))
        offset += (n + 1) ** 2
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(np.concatenate(co_parts).tolist(), [], np.concatenate(quad_parts).tolist())
    mesh.update()
    return mesh


@contextmanager
def dense_faces(value: int) -> Generator[None]:
    """Run with ``sculpt.DENSE_FACES`` set to ``value``."""
    old = sculpt.DENSE_FACES
    sculpt.DENSE_FACES = value
    try:
        yield
    finally:
        sculpt.DENSE_FACES = old


class SculptDenseTest(unittest.TestCase):
    @override
    def setUp(self) -> None:
        _ = bpy.ops.wm.read_homefile(use_empty=True)

    def stroke_both(self, make: Any, brush: str, options: dict[str, Any], *,
                    layer_key: str | None = None) -> tuple[bpy.types.Object, bpy.types.Object]:
        """The same stroke on two copies, the per-call path then the index path."""
        objects = []
        for threshold in (10**12, 0):
            obj = make(f"{brush}_{threshold}")
            if layer_key is not None:
                _ = sculpt.layer(obj, layer_key)
            settings = dict(options)
            points = arc(0.2, 1.4, 0.55)
            if settings.pop("pressure", False):
                settings["pressure"] = np.linspace(0.3, 1.0, len(points)).tolist()
            with dense_faces(threshold):
                found = [sculpt.stroke(obj, brush, points, 0.28, 0.6, layer_key=layer_key, **settings),
                         sculpt.stroke(obj, brush, arc(1.0, 2.2, 0.35), 0.22, 0.5, layer_key=layer_key,
                                       **settings)]
            objects.append((obj, found))
        (small, small_found), (dense, dense_found) = objects
        for a, b in zip(small_found, dense_found, strict=True):
            self.assertEqual((a["dabs"], a["verts_moved"]), (b["dabs"], b["verts_moved"]), brush)
            self.assertAlmostEqual(a["max_displacement"], b["max_displacement"], places=6, msg=brush)
        self.assertGreater(small_found[0]["verts_moved"], 0, brush)
        return small, dense

    def test_dense_stroke_matches_small_path(self) -> None:
        for brush, options in VARIANTS.items():
            with self.subTest(brush=brush):
                small, dense = self.stroke_both(bumpy_sphere, brush, options)
                if brush == "MASK":
                    np.testing.assert_array_equal(mask(small), mask(dense))
                np.testing.assert_allclose(positions(small), positions(dense), rtol=0.0, atol=1e-6)
                # The loose vertex sits in the first stroke's path: both paths move it alike.
                np.testing.assert_allclose(positions(small)[-1], positions(dense)[-1], rtol=0.0, atol=1e-6)
        # A sculpt layer (shape key) as the target, and a mesh with triangles and n-gons.
        small, dense = self.stroke_both(bumpy_sphere, "CLAY_STRIPS", {"symmetry": "X"}, layer_key="Layer")
        np.testing.assert_allclose(key_positions(small, "Layer"), key_positions(dense, "Layer"), rtol=0.0, atol=1e-6)
        np.testing.assert_allclose(positions(small), positions(dense), rtol=0.0, atol=1e-6)
        for brush in ("DRAW", "SMOOTH", "LAYER"):
            with self.subTest(mesh="ngons", brush=brush):
                small, dense = self.stroke_both(ngon_sphere, brush, {"symmetry": "X"})
                np.testing.assert_allclose(positions(small), positions(dense), rtol=0.0, atol=1e-6)

    def test_concave_quad_splits_as_tessellated(self) -> None:
        """A dart-shaped quad splits along its inside diagonal (Blender's quad flip), so a dab over
        the notch snaps onto the dart, not onto the notch the other split would fill."""
        results = []
        for threshold in (10**12, 0):
            mesh = bpy.data.meshes.new(f"Dart_{threshold}")
            mesh.from_pydata([(-1.0, 1.0, 0.0), (-0.3, 0.0, 0.0), (-1.0, -1.0, 0.0), (1.0, 0.0, 0.0)], [],
                             [(0, 1, 2, 3)])
            obj = link(mesh)
            with dense_faces(threshold):
                # Off the dart's axis: on it, the two notch edges are equally near.
                found = sculpt.stroke(obj, "DRAW", [[-0.8, 0.1, 0.05]], 1.5, 1.0)
            results.append((positions(obj), found))
        (small, small_found), (dense, dense_found) = results
        self.assertEqual(small_found["verts_moved"], 3)  # the tip lies beyond the falloff
        self.assertEqual(small_found["verts_moved"], dense_found["verts_moved"])
        np.testing.assert_allclose(small, dense, rtol=0.0, atol=1e-6)

    def test_index_cached_across_strokes(self) -> None:
        mesh = bpy.data.meshes.new("Dense")
        # A quad sphere has 6 k^2 faces: ask for a little more so it lands above the threshold.
        _ = _agent.make_dense(mesh, int(sculpt.DENSE_FACES * 1.01), spatial_order=False)
        self.assertGreaterEqual(len(mesh.polygons), sculpt.DENSE_FACES)
        obj = link(mesh)
        self.assertFalse(sculpt.index_info(obj)["built"])
        times, built = [], []
        for k in range(2):
            start = time.perf_counter()
            found = sculpt.stroke(obj, "DRAW", arc(0.3 + k, 0.4 + k, 0.2), 0.02, 0.5)
            times.append(time.perf_counter() - start)
            self.assertGreater(found["verts_moved"], 0)
            built.append(sculpt.index_info(obj)["build_seconds"])
        info = sculpt.index_info(obj)
        print(f"sculpt index: first stroke {times[0] * 1e3:.1f} ms, second {times[1] * 1e3:.1f} ms, {info}")
        self.assertTrue(info["built"])
        self.assertEqual((info["faces"], info["verts"]), (len(mesh.polygons), len(mesh.vertices)))
        self.assertGreater(info["nodes"], 100)
        self.assertGreater(info["bytes"], 0)
        self.assertGreater(info["build_seconds"], 0.0)
        # The second stroke took the index of the first: one built anew would have taken another time to the last digit.
        self.assertEqual(built[0], built[1])
        # Below the threshold no index is made; dropping frees it.
        sculpt.drop_index(obj)
        self.assertFalse(sculpt.index_info(obj)["built"])
        small_mesh = bpy.data.meshes.new("Small")
        _ = _agent.make_dense(small_mesh, 600)
        small = link(small_mesh)
        _ = sculpt.stroke(small, "DRAW", arc(0.3, 0.4, 0.2), 0.2, 0.5)
        self.assertFalse(sculpt.index_info(small)["built"])

    def test_index_invalidates_on_topology_change(self) -> None:
        obj = bumpy_sphere("Extrude")
        mesh = obj.data
        assert isinstance(mesh, bpy.types.Mesh)
        with dense_faces(0):
            _ = sculpt.stroke(obj, "DRAW", arc(0.2, 0.6, 0.0), 0.2, 0.5)
            self.assertEqual(sculpt.index_info(obj)["faces"], len(mesh.polygons))
            # Extrude the face nearest (1, 0, 0) by 0.3 in edit mode.
            bpy.context.view_layer.objects.active = obj
            obj.select_set(True)
            _ = bpy.ops.object.mode_set(mode='EDIT')
            bm = bmesh.from_edit_mesh(mesh)
            face = max(bm.faces, key=lambda f: f.calc_center_median().x)
            extruded = bmesh.ops.extrude_discrete_faces(bm, faces=[face])["faces"][0]
            bmesh.ops.translate(bm, vec=(0.3, 0.0, 0.0), verts=list(extruded.verts))
            bmesh.update_edit_mesh(mesh)
            _ = bpy.ops.object.mode_set(mode='OBJECT')
            before = positions(obj)
            tip = np.flatnonzero(before[:, 0] > 1.2)
            self.assertEqual(len(tip), 4)
            found = sculpt.stroke(obj, "DRAW", [[1.4, 0.0, 0.0]], 0.2, 1.0)
            info = sculpt.index_info(obj)
        self.assertEqual((info["faces"], info["verts"]), (len(mesh.polygons), len(mesh.vertices)))
        self.assertGreater(found["verts_moved"], 0)
        self.assertTrue(np.any(positions(obj)[tip] != before[tip]))

    def test_index_freed_with_its_mesh(self) -> None:
        """An index lets go of its mesh's arrays at the next stroke on any mesh once that mesh is
        removed or its topology replaced, instead of holding them until newer indexes push it out."""
        first, second = bumpy_sphere("First", 600), bumpy_sphere("Second", 600)
        with dense_faces(0):
            for obj in (first, second):
                _ = sculpt.stroke(obj, "DRAW", arc(0.2, 0.6, 0.0), 0.2, 0.5)
        self.assertEqual(sculpt.index_info(second)["held"], 2)
        mesh = first.data
        assert isinstance(mesh, bpy.types.Mesh)
        bpy.data.objects.remove(first)
        bpy.data.meshes.remove(mesh)
        _ = sculpt.stroke(second, "DRAW", arc(0.2, 0.6, 0.0), 0.2, 0.5)  # small: no index used
        self.assertEqual(sculpt.index_info(second)["held"], 1)
        # A bmesh round trip keeps every count but replaces the topology arrays.
        second_mesh = second.data
        assert isinstance(second_mesh, bpy.types.Mesh)
        bm = bmesh.new()
        bm.from_mesh(second_mesh)
        bm.to_mesh(second_mesh)
        bm.free()
        self.assertFalse(sculpt.index_info(second)["built"])
        third = bumpy_sphere("Third", 600)
        _ = sculpt.stroke(third, "DRAW", arc(0.2, 0.6, 0.0), 0.2, 0.5)
        self.assertEqual(sculpt.index_info(third)["held"], 0)

    def test_file_load_drops_indexes(self) -> None:
        """Loading a file lets go of every index at once: the old file's meshes are gone, and their
        arrays (GBs at 100M faces) must not stay held until something sculpts again."""
        obj = bumpy_sphere("Held", 600)
        with dense_faces(0):
            _ = sculpt.stroke(obj, "DRAW", arc(0.2, 0.6, 0.0), 0.2, 0.5)
        self.assertEqual(sculpt.index_info(obj)["held"], 1)
        _ = bpy.ops.wm.read_homefile(use_empty=True)
        self.assertEqual(sculpt.index_info(bumpy_sphere("After", 600))["held"], 0)

    def test_index_refreshes_after_outside_edit(self) -> None:
        obj = bumpy_sphere("Moved")
        with dense_faces(0):
            _ = sculpt.stroke(obj, "DRAW", arc(0.2, 0.6, 0.0), 0.2, 0.5)
            # Move the whole mesh 5 units along X, outside any stroke.
            set_positions(obj, positions(obj) + np.array([5.0, 0.0, 0.0], dtype=np.float32))
            before = positions(obj)
            found = sculpt.stroke(obj, "DRAW", [[5.0 + p[0], p[1], p[2]] for p in arc(2.0, 2.6, -0.3)], 0.2, 0.5)
        self.assertGreater(found["verts_moved"], 100)
        moved = np.flatnonzero(np.any(positions(obj) != before, axis=1))
        # What moved is where the stroke went, on the moved mesh.
        self.assertTrue(np.all(np.linalg.norm(before[moved] - [5.0, 0.0, 0.0], axis=1) < 1.2))
        centre = np.array([5.0 + math.sqrt(1 - 0.09) * math.cos(2.3), math.sqrt(1 - 0.09) * math.sin(2.3), -0.3])
        self.assertLess(float(np.linalg.norm(before[moved].mean(axis=0) - centre)), 0.3)

    def test_stamp_dense_matches_small_path(self) -> None:
        vdm = small_vdm()
        results = []
        for threshold in (10**12, 0):
            obj = bumpy_sphere(f"Stamp_{threshold}")
            obj.scale = (1.5, 1.5, 1.5)
            obj.rotation_euler = (0.3, -0.2, 0.5)
            bpy.context.view_layer.update()
            with dense_faces(threshold):
                found = sculpt.vdm_stamp(obj, vdm, (obj.matrix_world @ Vector((0.4, 0.6, 0.7))).to_tuple(), 0.3,
                                         densify=False, angle=20.0)
                # Far from the surface: the normal falls back to the nearest face's.
                far = sculpt.vdm_stamp(obj, vdm, [0.0, 0.0, 6.0], 0.2, densify=False)
            far_warning = str(far.get("warning", "")).replace(repr(obj.name), "OBJECT")
            results.append((positions(obj), found, far_warning))
        (small, small_found, small_far), (dense, dense_found, dense_far) = results
        self.assertGreater(small_found["verts_moved"], 50)
        self.assertEqual(small_found["verts_moved"], dense_found["verts_moved"])
        self.assertAlmostEqual(small_found["max_displacement"], dense_found["max_displacement"], places=6)
        self.assertIn("no vertex falls", small_far)
        self.assertEqual(small_far, dense_far)
        np.testing.assert_allclose(small, dense, rtol=0.0, atol=1e-6)


    def test_stamp_dense_on_keys_matches_small_path(self) -> None:
        """On a mesh with a sculpt layer, the index stamp writes a key and what follows it as the
        per-call stamp does: the basis carries the mesh positions and the layer relative to it."""
        vdm = small_vdm()
        results = []
        for threshold in (10**12, 0):
            obj = bumpy_sphere(f"Keys_{threshold}")
            _ = sculpt.layer(obj, "Layer")
            mesh = obj.data
            assert isinstance(mesh, bpy.types.Mesh) and mesh.shape_keys is not None
            basis = mesh.shape_keys.reference_key.name
            with dense_faces(threshold):
                found = [sculpt.vdm_stamp(obj, vdm, (0.4, 0.6, 0.7), 0.3, densify=False, layer_key="Layer"),
                         sculpt.vdm_stamp(obj, vdm, (0.6, -0.4, 0.6), 0.3, densify=False, layer_key=basis)]
            arrays = [positions(obj), key_positions(obj, basis), key_positions(obj, "Layer")]
            results.append((arrays, found))
        (small, small_found), (dense, dense_found) = results
        for a, b in zip(small_found, dense_found, strict=True):
            self.assertGreater(a["verts_moved"], 50)
            self.assertEqual(a["verts_moved"], b["verts_moved"])
        for a, b in zip(small, dense, strict=True):
            np.testing.assert_allclose(a, b, rtol=0.0, atol=1e-6)


    def test_checkpoint_dense_round_trip(self) -> None:
        """A stroke on a dense mesh inside a transaction that raises is undone exactly, and the
        checkpoint holds one positions array: the one the stroke replaced."""
        mesh = bpy.data.meshes.new("Dense")
        _ = _agent.make_dense(mesh, int(sculpt.DENSE_FACES * 1.01))
        obj = link(mesh)
        _ = bpy.context.evaluated_depsgraph_get()
        before = positions(obj)
        pushed = held = -1
        with self.assertRaises(checkpoint.RolledBack), checkpoint.transaction() as name:
            pushed = dict(checkpoint.list())[name]
            found = sculpt.stroke(obj, "DRAW", arc(0.3, 1.2, 0.2), 0.2, 0.8)
            self.assertGreater(found["verts_moved"], 1000)
            self.assertTrue(sculpt.index_info(obj)["built"])
            bpy.context.view_layer.update()  # the evaluated mesh lets go of the old positions
            held = dict(checkpoint.list())[name]
            raise ValueError("undo the stroke")
        # While the file used every array the checkpoint held nothing but its own written data;
        # once the stroke wrote the positions it held the old ones too, and nothing else.
        self.assertLess(pushed, before.nbytes // 10)
        self.assertEqual(held - pushed, before.nbytes)
        np.testing.assert_array_equal(positions(bpy.data.objects["Dense"]), before)

    def test_checkpoint_limit_counts_shared_once(self) -> None:
        """Checkpoints sharing an array count it once between them, and only once the file no
        longer uses it: their sizes (what the 4 GiB limit sums) split it. Records two checkpoints
        have in common are the earlier one's until it is dropped."""
        # The file's own records (window manager, screens and so on) without the mesh.
        _ = checkpoint.push("empty")
        empty = dict(checkpoint.list())["empty"]
        checkpoint.drop("empty")
        mesh = bpy.data.meshes.new("Shared")
        _ = _agent.make_dense(mesh, 200_000)
        obj = link(mesh)
        _ = bpy.context.evaluated_depsgraph_get()
        array_bytes = positions(obj).nbytes
        names = [checkpoint.push(f"shared_{k}") for k in range(3)]
        try:
            pushed = dict(checkpoint.list())
            # The mesh's and object's own records, none of their arrays; then only what changed since.
            self.assertGreater(pushed[names[0]], empty)
            self.assertLess(pushed[names[0]] - empty, 16 * 1024)
            for n in names[1:]:
                self.assertLess(pushed[n], empty // 4)
            found = sculpt.stroke(obj, "DRAW", arc(0.3, 1.2, 0.2), 0.2, 0.8)
            self.assertGreater(found["verts_moved"], 100)
            bpy.context.view_layer.update()
            held = dict(checkpoint.list())
            grown = [held[n] - pushed[n] for n in names]
            self.assertAlmostEqual(sum(grown), array_bytes, delta=len(names))  # shares round down
            for share in grown:
                self.assertAlmostEqual(share, array_bytes / 3, delta=1)
            # Dropping two leaves the third holding the whole array, and every record.
            for n in names[:2]:
                checkpoint.drop(n)
            self.assertAlmostEqual(dict(checkpoint.list())[names[2]] - pushed[names[0]], array_bytes, delta=1024)
        finally:
            checkpoint.clear()

    def test_self_intersections_across_leaves(self) -> None:
        """Self-intersections are found leaf by leaf over a paint BVH: with a tree made for the
        call, with the sculpt index, and after an edit the index has not seen."""
        n = 400
        obj, expected = crossing_grids(n, b_shift=3.0)
        mesh = obj.data
        assert isinstance(mesh, bpy.types.Mesh)

        def found() -> list[tuple[int, int]]:
            result = _agent.mesh_health(mesh, max_pairs=10**6)["self_intersections"]
            self.assertEqual(result["pairs"], len(result["sample"]))
            return [(a, b) for a, b in result["sample"]]

        self.assertEqual(found(), [])
        with dense_faces(0):  # a mask stroke builds the index and moves nothing
            _ = sculpt.stroke(obj, "MASK", [[1.0, 1.0, 0.0]], 0.05, 0.5)
        info = sculpt.index_info(obj)
        self.assertTrue(info["built"])
        self.assertGreater(info["nodes"], 100)
        co = positions(obj)
        co[(n + 1) ** 2:, 0] -= 3.0  # B onto A, outside agent strokes
        set_positions(obj, co)
        self.assertEqual(len(expected), 2 * n - 1)
        self.assertEqual(found(), expected)
        sculpt.drop_index(obj)
        self.assertEqual(found(), expected)

    def test_snapshot_skips_wire_too_dense_to_see(self) -> None:
        """A mesh with more edges than a cell has pixels is drawn without its wire (it would
        cover the whole surface) and the result names it; a light mesh, its edges well over
        ``WIRE_MIN_EDGE_PX`` on screen, keeps its wire."""
        meshes = [bpy.data.meshes.new(name) for name in ("Dense", "Light")]
        _ = _agent.make_dense(meshes[0], 6_000)  # about 12k edges, over 64 x 64 pixels
        _ = _agent.make_dense(meshes[1], 60)  # 600 faces: edges under 4 px in a 64 px cell, now skipped too
        dense, light = (link(mesh) for mesh in meshes)
        size, out = 64, bpy.app.tempdir or "/tmp"
        for obj, skipped in ((dense, ["Dense"]), (light, [])):
            sheets = []
            for wire in (True, False):
                found = snapshot.multiview([obj], views=("front",), size=size, wire=wire,
                                           filepath=f"{out}/wire_{obj.name}_{wire}.png")
                self.assertEqual(found["wire_skipped"], skipped if wire else [])
                image = bpy.data.images.load(found["filepath"])
                pixels = np.empty(found["width"] * found["height"] * 4, dtype=np.float32)
                image.pixels.foreach_get(pixels)
                bpy.data.images.remove(image)
                sheets.append(pixels)
            self.assertEqual(np.array_equal(sheets[0], sheets[1]), bool(skipped), obj.name)

    def test_raster_ties_keep_mesh_order(self) -> None:
        """Where triangles tie exactly in depth the earlier one stays drawn, however the work is
        split: two coplanar grids flattened to depth 0 show only the first grid's island."""
        first = flat_grids("First", 300)
        both = flat_grids("Both", 300, 401)  # then other triangles over the same square
        flatten = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
        drawn = [_agent.raster_view(mesh, flatten, 256, 256, "ISLANDS")
                 for mesh in (first, both)]
        self.assertEqual(len(both.loop_triangles), 2 * (300 * 300 + 401 * 401))
        self.assertEqual(drawn[0], drawn[1])

    def test_remesh_output_is_spatially_organized(self) -> None:
        """The tools that make dense meshes leave them in Blender's spatial groups, which sculpt
        mode's tree (and the sculpt index) is built from fastest: ``make_dense``, ``sculpt.remesh``,
        and a merge that rebuilds the mesh, at or above ``sculpt.DENSE_FACES``."""
        def made(name: str, **options: Any) -> bpy.types.Object:
            mesh = bpy.data.meshes.new(name)
            _ = _agent.make_dense(mesh, 4_000, **options)
            return link(mesh)

        self.assertTrue(sculpt.index_info(made("Default"))["spatially_organized"])
        unordered = made("Unordered", spatial_order=False)
        self.assertFalse(sculpt.index_info(unordered)["spatially_organized"])
        sculpt.remesh(unordered, 0.05)
        self.assertTrue(sculpt.index_info(unordered)["spatially_organized"])

        merged: dict[int, bpy.types.Object] = {}
        for threshold in (10**12, 0):
            obj = made(f"Merged{threshold}")
            group = obj.vertex_groups.new(name="Weight")  # linear in x, so subdividing keeps it so
            half = obj.vertex_groups.new(name="Half")  # members on one side only, some at weight 0
            for i, co in enumerate(positions(obj)):
                group.add([i], 0.5 + 0.25 * float(co[0]), 'REPLACE')
                if co[0] < 0.0:
                    half.add([i], 0.0 if co[0] > -0.2 else 0.25, 'REPLACE')
            patch = dense.extract_region(obj, box=((0.3, -2.0, -2.0), (2.0, 2.0, 2.0)))
            patch_mesh = patch.data
            assert isinstance(patch_mesh, bpy.types.Mesh)
            bm = bmesh.new()
            bm.from_mesh(patch_mesh)
            _ = bmesh.ops.subdivide_edges(bm, edges=list(bm.edges), cuts=1, use_grid_fill=True)
            bm.to_mesh(patch_mesh)
            bm.free()
            with dense_faces(threshold):
                self.assertEqual(dense.merge_region(patch)["mode"], "replace")
            merged[threshold] = obj
        self.assertFalse(sculpt.index_info(merged[10**12])["spatially_organized"])  # below the threshold
        self.assertTrue(sculpt.index_info(merged[0])["spatially_organized"])
        # Reordered, not changed: the same vertices, and a valid mesh.
        kept, ordered = (positions(merged[t]) for t in (10**12, 0))
        self.assertEqual(kept.shape, ordered.shape)
        np.testing.assert_array_equal(kept[np.lexsort(kept.T)], ordered[np.lexsort(ordered.T)])
        mesh = merged[0].data
        assert isinstance(mesh, bpy.types.Mesh)
        self.assertFalse(mesh.validate())
        group = merged[0].vertex_groups["Weight"]
        for i, co in enumerate(ordered):  # the weights moved with their vertices
            self.assertAlmostEqual(group.weight(i), 0.5 + 0.25 * float(co[0]), places=5)

        def memberships(obj: bpy.types.Object) -> dict[tuple[float, ...], tuple[tuple[int, float], ...]]:
            data = obj.data
            assert isinstance(data, bpy.types.Mesh)
            return {(v.co.x, v.co.y, v.co.z): tuple(sorted((g.group, round(g.weight, 6)) for g in v.groups)) for v in data.vertices}

        # And so did the memberships, weight-0 members included: the same as the unordered merge's.
        self.assertEqual(memberships(merged[0]), memberships(merged[10**12]))

        # A merge that keeps the topology writes values in place and keeps the groups.
        obj = made("Values")
        patch = dense.extract_region(obj, box=((0.3, -2.0, -2.0), (2.0, 2.0, 2.0)))
        set_positions(patch, positions(patch) * 1.01)
        with dense_faces(0):
            self.assertEqual(dense.merge_region(patch)["mode"], "values")
        self.assertTrue(sculpt.index_info(obj)["spatially_organized"])


if __name__ == "__main__":
    unittest.main()
