# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""Vector-displacement stamps and local densify: ``agent.sculpt.vdm_stamp`` and ``densify``."""

import math
import tempfile
import unittest
from pathlib import Path
from typing import override

import bpy
import numpy as np
from agent import sculpt
from mathutils import Euler

RADIUS = 0.5
SIDE = 64  # VDM pixels per side


def analytic(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """A dome (B, along the normal) with an overhang leaning along the tangent (R), in radius units."""
    dome = 0.4 * np.exp(-(x * x + y * y) / 0.18)
    lean = 0.15 * np.exp(-(x * x + (y - 0.2) ** 2) / 0.1)
    return np.stack([lean, np.zeros_like(x), dome], axis=-1)


def vdm_array() -> np.ndarray:
    """The analytic VDM at pixel centres; row 0 is the bottom (y = -1), as Blender stores images."""
    centres = (np.arange(SIDE) + 0.5) / SIDE * 2.0 - 1.0
    x, y = np.meshgrid(centres, centres)
    return analytic(x, y).astype(np.float32)


def grid(name: str, n: int = 161, half: float = 1.0) -> bpy.types.Object:
    """A flat n x n vertex grid over [-half, half]^2 at z = 0, faces up (+Z), with a UV map."""
    t = np.linspace(-half, half, n)
    x, y = np.meshgrid(t, t)
    verts = np.stack([x.ravel(), y.ravel(), np.zeros(n * n)], axis=1)
    i, j = np.meshgrid(np.arange(n - 1), np.arange(n - 1), indexing="ij")
    a = (i * n + j).ravel()
    faces = np.stack([a, a + 1, a + n + 1, a + n], axis=1)
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts.tolist(), [], faces.tolist())
    uv = mesh.uv_layers.new(name="UVMap")
    assert uv is not None
    corner_verts = np.zeros(len(mesh.loops), dtype=np.int32)
    mesh.loops.foreach_get("vertex_index", corner_verts)
    uv.data.foreach_set("uv", (verts[corner_verts, :2] / (2 * half) + 0.5).ravel())
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def positions(obj: bpy.types.Object) -> np.ndarray:
    mesh = obj.data
    assert isinstance(mesh, bpy.types.Mesh)
    co = np.zeros(len(mesh.vertices) * 3)
    mesh.vertices.foreach_get("co", co)
    return co.reshape(-1, 3)


def key_positions(obj: bpy.types.Object, name: str) -> np.ndarray:
    mesh = obj.data
    assert isinstance(mesh, bpy.types.Mesh) and mesh.shape_keys is not None
    key = mesh.shape_keys.key_blocks[name]
    co = np.zeros(len(key.data) * 3)
    key.data.foreach_get("co", co)
    return co.reshape(-1, 3)


def world(obj: bpy.types.Object, local: np.ndarray) -> np.ndarray:
    bpy.context.view_layer.update()
    m = np.array(obj.matrix_world)
    return local @ m[:3, :3].T + m[:3, 3]


def expected_world(rest_world: np.ndarray, centre: np.ndarray, t: np.ndarray, b: np.ndarray,
                   n: np.ndarray) -> np.ndarray:
    """Each rest point's analytic displacement in the world (zero outside the brush square)."""
    d = rest_world - centre
    x, y = d @ t / RADIUS, d @ b / RADIUS
    inside = (np.abs(x) <= 1.0) & (np.abs(y) <= 1.0) & (np.abs(d @ n) <= RADIUS)
    rgb = analytic(x, y) * inside[:, None]
    return RADIUS * (rgb[:, :1] * t + rgb[:, 1:2] * b + rgb[:, 2:] * n)


class SculptVDMTest(unittest.TestCase):
    @override
    def setUp(self) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)

    def test_stamp_matches_vdm(self) -> None:
        obj = grid("Grid")
        mesh = obj.data
        assert isinstance(mesh, bpy.types.Mesh)
        self.assertGreater(mesh.polygons[0].normal.z, 0.99)
        rest = positions(obj)
        centre = np.array([0.1, -0.2, 0.0])
        result = sculpt.vdm_stamp(obj, vdm_array(), centre.tolist(), RADIUS, up=(0.0, 1.0, 0.0), densify=False)
        want = expected_world(rest, centre, np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), np.array([0, 0, 1.0]))
        moved = positions(obj) - rest
        np.testing.assert_allclose(moved, want, atol=0.02 * RADIUS)
        d = rest - centre
        outside = (np.abs(d[:, 0]) > RADIUS) | (np.abs(d[:, 1]) > RADIUS)
        self.assertTrue(np.all(moved[outside] == 0.0))  # exactly still
        self.assertEqual(result["target"], "positions")
        self.assertEqual(result["verts_added"], 0)
        self.assertEqual(result["verts_moved"], int(np.count_nonzero(np.abs(moved).max(axis=1))))
        self.assertAlmostEqual(result["max_displacement"], float(np.linalg.norm(moved, axis=1).max()), places=5)
        self.assertNotIn("warning", result)

        # The same VDM as an image file, and turned 90 degrees about the normal.
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "dome.exr")
            image = bpy.data.images.new("dome", SIDE, SIDE, alpha=True, float_buffer=True)
            pixels = np.ones((SIDE, SIDE, 4), dtype=np.float32)
            pixels[..., :3] = vdm_array()
            image.pixels.foreach_set(pixels.ravel())  # pyright: ignore[reportArgumentType] (the stub wants a Sequence; numpy arrays are read directly)
            image.filepath_raw = path
            image.file_format = 'OPEN_EXR'
            image.save()
            bpy.data.images.remove(image)
            turned = grid("Turned")
            _ = sculpt.vdm_stamp(turned, path, centre.tolist(), RADIUS, up=(0.0, 1.0, 0.0), angle=90.0, densify=False)
            self.assertFalse([i.name for i in bpy.data.images])  # what it loaded, it let go
        # Turned +90 degrees about +Z, the tangent is +Y and the bitangent -X.
        want = expected_world(rest, centre, np.array([0, 1.0, 0]), np.array([-1.0, 0, 0]), np.array([0, 0, 1.0]))
        np.testing.assert_allclose(positions(turned) - rest, want, atol=0.02 * RADIUS)

        # Vertices farther than the radius from the brush plane stay put, as the far side of a
        # thin part would.
        below = grid("Below")
        far = sculpt.vdm_stamp(below, vdm_array(), [0.0, 0.0, 1.2 * RADIUS], RADIUS, densify=False)
        self.assertEqual(far["verts_moved"], 0)
        self.assertIn("'Below'", far["warning"])
        np.testing.assert_allclose(positions(below), rest)

    def test_stamp_on_scaled_rotated_target(self) -> None:
        parent = bpy.data.objects.new("Parent", None)
        bpy.context.scene.collection.objects.link(parent)
        parent.rotation_euler = Euler((math.radians(90.0), 0.0, math.radians(30.0)))
        parent.location = (3.0, -1.0, 2.0)
        obj = grid("Wall", n=121)
        obj.parent = parent
        obj.scale = (1.5, 2.5, 1.0)  # not uniform: the footprint is still in world units
        rest_world = world(obj, positions(obj))
        linear = np.array(obj.matrix_world)[:3, :3]
        normal = np.linalg.inv(linear).T @ np.array([0.0, 0.0, 1.0])  # normals take the inverse transpose
        normal /= np.linalg.norm(normal)
        up = np.array([0.0, 0.0, 1.0])
        b = up - (up @ normal) * normal
        b /= np.linalg.norm(b)
        t = np.cross(b, normal)
        centre = rest_world[len(rest_world) // 2] + 0.05 * t
        result = sculpt.vdm_stamp(obj, vdm_array(), centre.tolist(), RADIUS, densify=False)
        moved_world = world(obj, positions(obj)) - rest_world
        np.testing.assert_allclose(moved_world, expected_world(rest_world, centre, t, b, normal), atol=0.02 * RADIUS)
        self.assertAlmostEqual(result["max_displacement"], float(np.linalg.norm(moved_world, axis=1).max()), places=4)
        self.assertAlmostEqual(result["max_displacement"], 0.4 * RADIUS, delta=0.02 * RADIUS)

    def test_densify_local(self) -> None:
        obj = grid("Coarse", n=9)  # 0.25 m edges
        mesh = obj.data
        assert isinstance(mesh, bpy.types.Mesh)
        centre, radius, length = np.array([0.3, 0.2, 0.0]), 0.4, 0.05
        rest = positions(obj)

        def edges_of(o: bpy.types.Object) -> tuple[np.ndarray, np.ndarray]:
            m = o.data
            assert isinstance(m, bpy.types.Mesh)
            ends = np.zeros(len(m.edges) * 2, dtype=np.int32)
            m.edges.foreach_get("vertices", ends)
            co = positions(o)
            return co[ends.reshape(-1, 2)], ends.reshape(-1, 2)

        before, _ = edges_of(obj)
        far = np.all(np.linalg.norm(before - centre, axis=2) > radius, axis=1)
        added = sculpt.densify(obj, centre.tolist(), radius, length)
        self.assertEqual(added, len(mesh.vertices) - len(rest))
        self.assertGreater(added, 50)
        after, _ = edges_of(obj)
        np.testing.assert_allclose(positions(obj)[:len(rest)], rest)  # old vertices stay put
        pairs = {tuple(np.round(np.sort(e, axis=0), 6).ravel()) for e in after}
        for edge in before[far]:  # edges with no end in the sphere stay whole
            self.assertIn(tuple(np.round(np.sort(edge, axis=0), 6).ravel()), pairs)
        near = np.any(np.linalg.norm(after - centre, axis=2) < radius, axis=1)
        lengths = np.linalg.norm(after[:, 0] - after[:, 1], axis=1)
        self.assertLessEqual(float(lengths[near].max()), length + 1e-6)
        uv = np.zeros(len(mesh.loops) * 2)
        mesh.uv_layers["UVMap"].data.foreach_get("uv", uv)
        self.assertTrue(np.all(np.isfinite(uv)))
        self.assertTrue(np.all(np.abs(positions(obj)[:, 2]) < 1e-9))  # still flat

        # In world units: the same call on the object scaled 2 splits to 0.05 m in the world.
        scaled = grid("Scaled", n=9)
        scaled.scale = (2.0, 2.0, 2.0)
        bpy.context.view_layer.update()
        _ = sculpt.densify(scaled, (0.0, 0.0, 0.0), 0.4, 0.05)
        after, _ = edges_of(scaled)
        near = np.any(np.linalg.norm(2.0 * after, axis=2) < 0.4, axis=1)
        self.assertLessEqual(float(2.0 * np.linalg.norm(after[near, 0] - after[near, 1], axis=1).max()), 0.05 + 1e-6)

        # A stamp densifies a coarse mesh by itself, and warns when told not to.
        coarse = grid("Stamped", n=9)
        result = sculpt.vdm_stamp(coarse, vdm_array(), (0.0, 0.0, 0.0), RADIUS)
        self.assertGreater(result["verts_added"], 1000)
        self.assertNotIn("warning", result)
        sparse = sculpt.vdm_stamp(grid("Sparse", n=9), vdm_array(), (0.0, 0.0, 0.0), RADIUS, densify=False)
        self.assertIn("'Sparse'", sparse["warning"])
        with self.assertRaisesRegex(ValueError, "vertices"):
            _ = sculpt.densify(grid("Huge", n=3), (0.0, 0.0, 0.0), 10.0, 1e-4)  # far too many

    def test_stamp_into_layer(self) -> None:
        obj = grid("Layered", n=81)
        _ = obj.shape_key_add(name="Basis")
        _ = sculpt.layer(obj, "Detail")
        mesh = obj.data
        assert isinstance(mesh, bpy.types.Mesh) and mesh.shape_keys is not None
        keys = mesh.shape_keys.key_blocks
        follower = obj.shape_key_add(name="OnDetail", from_mix=False)
        assert follower is not None
        follower.relative_key = keys["Detail"]
        free = obj.shape_key_add(name="Free", from_mix=False)
        assert free is not None
        free.relative_key = keys["Basis"]
        rest = positions(obj)
        result = sculpt.vdm_stamp(obj, vdm_array(), (0.0, 0.0, 0.0), RADIUS, up=(0.0, 1.0, 0.0), densify=False,
                                  layer_key="Detail")
        self.assertEqual(result["target"], "Detail")
        moved = key_positions(obj, "Detail") - rest
        self.assertGreater(float(np.abs(moved).max()), 0.1 * RADIUS)
        np.testing.assert_allclose(key_positions(obj, "Basis"), rest)  # the layer, not the basis
        np.testing.assert_allclose(positions(obj), rest)
        np.testing.assert_allclose(key_positions(obj, "OnDetail") - rest, moved)  # keys relative to it follow
        np.testing.assert_allclose(key_positions(obj, "Free"), rest)

        # The mask holds what it covers; use_mask=False ignores it.
        masked = grid("Masked", n=81)
        masked_mesh = masked.data
        assert isinstance(masked_mesh, bpy.types.Mesh)
        mask = masked_mesh.attributes.new(".sculpt_mask", 'FLOAT', 'POINT')
        assert isinstance(mask, bpy.types.FloatAttribute)
        held = positions(masked)[:, 0] < 0.0
        mask.data.foreach_set("value", held.astype(np.float32))
        _ = sculpt.vdm_stamp(masked, vdm_array(), (0.0, 0.0, 0.0), RADIUS, densify=False)
        shift = np.abs(positions(masked) - rest).max(axis=1)
        self.assertTrue(np.all(shift[held] == 0.0))
        self.assertGreater(float(shift[~held].max()), 0.1 * RADIUS)
        _ = sculpt.vdm_stamp(masked, vdm_array(), (0.0, 0.0, 0.0), RADIUS, densify=False, use_mask=False)
        self.assertGreater(float(np.abs(positions(masked) - rest).max(axis=1)[held].max()), 0.1 * RADIUS)

        # Densifying a mesh with keys carries every key: old points keep their place in each.
        coarse = grid("KeyedCoarse", n=9)
        _ = coarse.shape_key_add(name="Basis")
        _ = sculpt.layer(coarse, "Detail")
        before = {name: key_positions(coarse, name) for name in ("Basis", "Detail")}
        result = sculpt.vdm_stamp(coarse, vdm_array(), (0.0, 0.0, 0.0), RADIUS)
        coarse_mesh = coarse.data
        assert isinstance(coarse_mesh, bpy.types.Mesh)
        count = len(coarse_mesh.vertices)
        self.assertEqual(count, 81 + result["verts_added"])
        np.testing.assert_allclose(key_positions(coarse, "Basis")[:81], before["Basis"])
        self.assertEqual(len(key_positions(coarse, "Detail")), count)
        self.assertGreater(float(np.abs(key_positions(coarse, "Detail") - key_positions(coarse, "Basis")).max()),
                           0.1 * RADIUS)


if __name__ == "__main__":
    unittest.main()
