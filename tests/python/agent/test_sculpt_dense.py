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
from agent import sculpt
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
        times = []
        for k in range(2):
            start = time.perf_counter()
            found = sculpt.stroke(obj, "DRAW", arc(0.3 + k, 0.4 + k, 0.2), 0.02, 0.5)
            times.append(time.perf_counter() - start)
            self.assertGreater(found["verts_moved"], 0)
        info = sculpt.index_info(obj)
        print(f"sculpt index: first stroke {times[0] * 1e3:.1f} ms, second {times[1] * 1e3:.1f} ms, {info}")
        self.assertTrue(info["built"])
        self.assertEqual((info["faces"], info["verts"]), (len(mesh.polygons), len(mesh.vertices)))
        self.assertGreater(info["nodes"], 100)
        self.assertGreater(info["bytes"], 0)
        self.assertGreater(info["build_seconds"], 0.0)
        self.assertLess(times[1], 0.25 * times[0])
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


if __name__ == "__main__":
    unittest.main()
