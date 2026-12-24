# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""Vector-displacement stamps and local densify: ``agent.sculpt.vdm_stamp`` and ``densify``."""

import math
import tempfile
import unittest
from pathlib import Path
from typing import Any, override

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


def size_of(image: bpy.types.Image) -> tuple[int, int]:
    size = np.zeros(2, dtype=np.int32)
    image.size.foreach_get(size)
    return int(size[0]), int(size[1])


def _exr_spec(path: Path) -> tuple[str, str] | None:
    """The EXR's pixel type and compression, when OpenImageIO's module is there to read them."""
    try:
        import OpenImageIO as oiio  # pyright: ignore[reportMissingImports]  # bundled with Blender, not in the typing venv
    except ImportError:
        return None
    reader: Any = oiio.ImageInput.open(str(path))
    try:
        spec = reader.spec()
        return str(spec.format), str(spec.get_string_attribute("compression"))
    finally:
        reader.close()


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

    def test_stamp_on_mirrored_target(self) -> None:
        obj = grid("Mirrored", n=121)
        obj.scale = (-1.0, 1.0, 1.0)  # mirrored: the world winding turns, its outside stays +Z
        rest_world = world(obj, positions(obj))
        centre = np.array([0.1, 0.2, 0.0])
        _ = sculpt.vdm_stamp(obj, vdm_array(), centre.tolist(), RADIUS, densify=False)
        moved_world = world(obj, positions(obj)) - rest_world
        t, b, n = np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0])
        self.assertGreater(float(moved_world[:, 2].max()), 0.3 * RADIUS)  # the dome stands out, not in
        np.testing.assert_allclose(moved_world, expected_world(rest_world, centre, t, b, n), atol=0.02 * RADIUS)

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

        def reach(edges: np.ndarray) -> np.ndarray:
            """How near each edge comes to the centre."""
            ab = edges[:, 1] - edges[:, 0]
            t = np.clip(np.einsum("ij,ij->i", centre - edges[:, 0], ab) / np.einsum("ij,ij->i", ab, ab), 0.0, 1.0)
            return np.linalg.norm(edges[:, 0] + t[:, None] * ab - centre, axis=1)

        before, _ = edges_of(obj)
        far = reach(before) > radius
        added = sculpt.densify(obj, centre.tolist(), radius, length)
        self.assertEqual(added, len(mesh.vertices) - len(rest))
        self.assertGreater(added, 50)
        after, _ = edges_of(obj)
        np.testing.assert_allclose(positions(obj)[:len(rest)], rest)  # old vertices stay put
        pairs = {tuple(np.round(np.sort(e, axis=0), 6).ravel()) for e in after}
        for edge in before[far]:  # edges clear of the sphere stay whole
            self.assertIn(tuple(np.round(np.sort(edge, axis=0), 6).ravel()), pairs)
        near = reach(after) < radius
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

    def test_stamp_inside_one_large_face(self) -> None:
        """A stamp in the middle of one big face, every edge and corner far out of its reach, as on
        a low-poly prop: densify must still give the square vertices to move."""
        obj = grid("Wall", n=2, half=2.0)  # one 4 m quad: its edges 2 m from the centre, reach 0.71 m
        rest = positions(obj)
        result = sculpt.vdm_stamp(obj, vdm_array(), (0.0, 0.0, 0.0), RADIUS)
        self.assertNotIn("warning", result)
        self.assertGreater(result["verts_moved"], 1000)
        co = positions(obj)
        np.testing.assert_allclose(co[:len(rest)], rest)  # the corners stay put
        self.assertAlmostEqual(float(co[:, 2].max()), 0.4 * RADIUS, delta=0.02 * RADIUS)  # the dome's top
        far = np.linalg.norm(co[:, :2], axis=1) > RADIUS * math.sqrt(2.0) + 0.5
        self.assertLess(int(far.sum()), 64)  # only the reach is densified

    def test_stamp_across_an_edge(self) -> None:
        """A stamp centred on the edge between two big faces, its ends far away: both sides move."""
        verts = [(-2.0, -2.0, 0.0), (0.0, -2.0, 0.0), (2.0, -2.0, 0.0), (-2.0, 2.0, 0.0), (0.0, 2.0, 0.0), (2.0, 2.0, 0.0)]
        mesh = bpy.data.meshes.new("Seam")
        mesh.from_pydata(verts, [], [(0, 1, 4, 3), (1, 2, 5, 4)])
        mesh.update()
        obj = bpy.data.objects.new("Seam", mesh)
        bpy.context.scene.collection.objects.link(obj)
        result = sculpt.vdm_stamp(obj, vdm_array(), (0.0, 0.0, 0.0), RADIUS)
        self.assertNotIn("warning", result)
        co = positions(obj)
        for side in (co[co[:, 0] < -0.05], co[co[:, 0] > 0.05]):
            self.assertGreater(float(side[:, 2].max()), 0.3 * RADIUS)

    def test_dense_mesh_densifies_only_when_asked(self) -> None:
        """At DENSE_FACES faces a stamp does not densify unless asked: densify reads every edge and
        splits through bmesh over the whole mesh, far too much at 100M faces. A square left too
        sparse says so; asked for, densify still runs."""
        old = sculpt.DENSE_FACES
        sculpt.DENSE_FACES = 1  # these small grids count as dense
        try:
            obj = grid("Dense", n=3, half=0.4)  # 9 vertices, all in the square
            result = sculpt.vdm_stamp(obj, vdm_array(), (0.0, 0.0, 0.0), RADIUS)
            self.assertEqual((result["verts_added"], len(positions(obj))), (0, 9))
            self.assertIn("densify=True", result.get("warning", ""))
            asked = sculpt.vdm_stamp(grid("Asked", n=3, half=0.4), vdm_array(), (0.0, 0.0, 0.0), RADIUS,
                                     densify=True)
            self.assertGreater(asked["verts_added"], 1000)
            self.assertNotIn("warning", asked)
        finally:
            sculpt.DENSE_FACES = old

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


    def test_bake_round_trip(self) -> None:
        sculpted = sculpt.vdm_grid("Bump", resolution=64)
        mesh = sculpted.data
        assert isinstance(mesh, bpy.types.Mesh)
        self.assertEqual(len(mesh.vertices), 65 * 65)
        rest = positions(sculpted)
        self.assertLess(float(np.abs(rest[:, :2]).max()), 1.0)  # texel centres of the [-1, 1] square
        self.assertTrue(np.all(rest[:, 2] == 0.0))
        uv = np.zeros(len(mesh.loops) * 2)
        mesh.uv_layers["UVMap"].data.foreach_get("uv", uv)
        self.assertTrue(np.all((uv > 0.0) & (uv < 1.0)))
        mesh.vertices.foreach_set("co", (rest + analytic(rest[:, 0], rest[:, 1])).ravel())  # an overhanging bump
        mesh.update()
        image = sculpt.bake_vdm(sculpted)
        settings = image.colorspace_settings
        assert settings is not None
        self.assertEqual((size_of(image), settings.name), ((65, 65), 'Non-Color'))
        fresh = sculpt.vdm_grid("Fresh", resolution=64)
        _ = sculpt.vdm_stamp(fresh, image, (0.0, 0.0, 0.0), 1.0, densify=False)  # default frame on a floor
        np.testing.assert_allclose(positions(fresh), positions(sculpted), atol=1e-3)

        small = sculpt.bake_vdm(sculpted, resolution=32)  # resampled
        self.assertEqual(size_of(small), (32, 32))
        coarse = sculpt.vdm_grid("Coarse", resolution=64)
        _ = sculpt.vdm_stamp(coarse, small, (0.0, 0.0, 0.0), 1.0, densify=False)
        np.testing.assert_allclose(positions(coarse), positions(sculpted), atol=0.01)

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bump.exr"
            saved = sculpt.bake_vdm(sculpted, path=str(path))
            spec = _exr_spec(path)
            if spec is not None:
                self.assertEqual(spec, ("float", "zip"))
            on_disk = grid("OnDisk", n=65, half=1.0 - 1.0 / 65)
            _ = sculpt.vdm_stamp(on_disk, str(path), (0.0, 0.0, 0.0), 1.0, densify=False)
            np.testing.assert_allclose(positions(on_disk), positions(sculpted), atol=1e-3)
            self.assertEqual(bpy.path.abspath(saved.filepath), str(path))

    def test_bake_refuses_changed_grid(self) -> None:
        cut = sculpt.vdm_grid("Cut", resolution=8)
        _ = sculpt.densify(cut, (0.0, 0.0, 0.0), 0.3, 0.05)
        with self.assertRaisesRegex(ValueError, "re-make the grid"):
            _ = sculpt.bake_vdm(cut)
        bare = sculpt.vdm_grid("Bare", resolution=8)
        bare_mesh = bare.data
        assert isinstance(bare_mesh, bpy.types.Mesh)
        bare_mesh.attributes.remove(bare_mesh.attributes["agent_vdm_rest"])
        with self.assertRaisesRegex(ValueError, "re-make the grid"):
            _ = sculpt.bake_vdm(bare)
        with self.assertRaisesRegex(ValueError, "re-make the grid"):
            _ = sculpt.bake_vdm(grid("Plain", n=9))
        with self.assertRaises(ValueError):
            _ = sculpt.bake_vdm(sculpt.vdm_grid("Ok", resolution=8), resolution=1)
        self.assertFalse([i.name for i in bpy.data.images])

    def test_vdm_brush_settings(self) -> None:
        sculpted = sculpt.vdm_grid("Bump", resolution=16)
        image = sculpt.bake_vdm(sculpted)
        brush = sculpt.vdm_brush(image, "Bump", radius=0.25)
        self.assertEqual(brush.sculpt_brush_type, 'DRAW')
        self.assertTrue(brush.use_color_as_displacement)
        slot = brush.texture_slot
        assert slot is not None
        texture = slot.texture
        assert isinstance(texture, bpy.types.ImageTexture)
        self.assertEqual(texture.image, image)
        self.assertEqual(brush.curve_distance_falloff_preset, 'CONSTANT')  # as vdm_stamp: no falloff
        self.assertEqual((brush.use_locked_size, round(brush.unprojected_size, 6)), ('SCENE', 0.5))
        self.assertIsNotNone(brush.asset_data)  # in the sculpt brush shelf
        self.assertEqual(bpy.context.view_layer.objects.active, None)  # nothing left active
        self.assertEqual(len(bpy.data.objects), 1)
        # Map modes other than View Plane only read back in sculpt mode, as a user sees them.
        bpy.context.view_layer.objects.active = sculpted
        with bpy.context.temp_override(object=sculpted, active_object=sculpted):
            _ = bpy.ops.object.mode_set(mode='SCULPT')
        self.assertEqual(slot.map_mode, 'AREA_PLANE')
        again = sculpt.vdm_brush(image, "Again")  # set from sculpt mode too
        again_slot = again.texture_slot
        assert again_slot is not None
        self.assertEqual(again_slot.map_mode, 'AREA_PLANE')
        self.assertEqual(sculpted.mode, 'SCULPT')

if __name__ == "__main__":
    unittest.main()
