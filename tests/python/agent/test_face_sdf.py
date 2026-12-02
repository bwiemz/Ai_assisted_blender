# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""UV-space rasterizer, exact distance transform and face shadow threshold maps."""

import math
import tempfile
import unittest
from pathlib import Path
from typing import override

import _agent
import agent
import bmesh
import bpy
import numpy as np
import numpy.typing as npt

Image = npt.NDArray[np.float32]


def mesh_of(obj: bpy.types.Object) -> bpy.types.Mesh:
    assert isinstance(obj.data, bpy.types.Mesh)
    return obj.data


def corner_uvs(mesh: bpy.types.Mesh, name: str = "UVMap") -> npt.NDArray[np.float64]:
    values = np.zeros(len(mesh.loops) * 2)
    mesh.uv_layers[name].uv.foreach_get("vector", values)
    return values.reshape(-1, 2)


def set_corner_uvs(mesh: bpy.types.Mesh, uvs: npt.NDArray[np.float64], name: str = "UVMap") -> None:
    mesh.uv_layers[name].uv.foreach_set("vector", uvs.reshape(-1))
    mesh.update()


def grid(subdivisions: int = 8) -> bpy.types.Object:
    """A 2 x 2 grid in XY whose UVs cover the unit square (u along x, v along y)."""
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=subdivisions, y_subdivisions=subdivisions, size=2.0)
    obj = bpy.context.active_object
    assert obj is not None
    return obj


def raster(obj: bpy.types.Object, values: npt.ArrayLike, channels: int, size: int, *, padding: int,
           face_mask: npt.NDArray[np.uint8] | None = None,
           face_priority: npt.NDArray[np.float32] | None = None) -> tuple[Image, npt.NDArray[np.uint8]]:
    image, coverage = _agent.uv_rasterize(mesh_of(obj), "UVMap", np.asarray(values, dtype=np.float32), channels,
                                          size, size, padding=padding, face_mask=face_mask,
                                          face_priority=face_priority)
    return (np.frombuffer(image, dtype=np.float32).reshape(size, size, channels),
            np.frombuffer(coverage, dtype=np.uint8).reshape(size, size))


def signed_distance(mask: npt.NDArray[np.bool_]) -> Image:
    height, width = mask.shape
    raw = _agent.distance_transform(mask.astype(np.uint8), width, height)
    return np.frombuffer(raw, dtype=np.float32).reshape(height, width)


def hemisphere(*, whole: bool = False) -> bpy.types.Object:
    """The front (-Y) half of a smooth unit sphere, UVs projected from the front:
    u = (x + 1) / 2, v = (z + 1) / 2. With ``whole``, the back half too, its UVs on the front's
    (as a head's back is often stacked on its face)."""
    bpy.ops.mesh.primitive_uv_sphere_add(segments=96, ring_count=48, radius=1.0)
    obj = bpy.context.active_object
    assert obj is not None
    mesh = mesh_of(obj)
    if not whole:
        bm = bmesh.new()
        bm.from_mesh(mesh)
        back: list[bmesh.types.BMVert | bmesh.types.BMEdge | bmesh.types.BMFace] = [
            f for f in bm.faces if f.calc_center_median().y > 0.0]
        bmesh.ops.delete(bm, geom=back, context='FACES')
        bm.to_mesh(mesh)
        bm.free()
    bpy.ops.object.shade_smooth()
    co = np.zeros(len(mesh.vertices) * 3)
    mesh.vertices.foreach_get("co", co)
    verts = np.zeros(len(mesh.loops), dtype=np.int32)
    mesh.loops.foreach_get("vertex_index", verts)
    p = co.reshape(-1, 3)[verts]
    set_corner_uvs(mesh, np.stack([(p[:, 0] + 1.0) / 2.0, (p[:, 2] + 1.0) / 2.0], axis=1))
    return obj


def image_size(image: bpy.types.Image) -> tuple[int, int]:
    size = np.zeros(2, dtype=np.int32)
    image.size.foreach_get(size)
    return int(size[0]), int(size[1])


def image_values(image: bpy.types.Image) -> Image:
    width, height = image_size(image)
    pixels = np.zeros(width * height * 4, dtype=np.float32)
    image.pixels.foreach_get(pixels)
    return pixels.reshape(height, width, 4)[..., 0]


def column_of(u: float, size: int) -> int:
    return int(u * size)


class DistanceTransformTest(unittest.TestCase):
    def test_disk(self) -> None:
        y, x = np.mgrid[0:64, 0:64]
        disk = (x - 32) ** 2 + (y - 32) ** 2 <= 100  # radius 10 about the centre of pixel (32, 32)
        d = signed_distance(disk)
        self.assertAlmostEqual(float(d[32, 32]), -10.0, delta=1.0)
        self.assertAlmostEqual(float(d[32, 52]), 10.0, delta=1.0)  # 20 px from the centre
        self.assertAlmostEqual(float(d[52, 32]), 10.0, delta=1.0)

    def test_exact_against_brute_force(self) -> None:
        rng = np.random.default_rng(3)
        # Not square (rows and columns must not swap), and single rows and columns.
        for shape, density in (((24, 37), 0.08), ((1, 17), 0.2), ((13, 1), 0.2)):
            mask = rng.random(shape) < density
            mask.flat[0], mask.flat[-1] = True, False  # both kinds present
            d = signed_distance(mask)
            inside = np.argwhere(mask)
            outside = np.argwhere(~mask)
            for (r, c), value in np.ndenumerate(d):
                other = outside if mask[r, c] else inside
                nearest = float(np.sqrt(((other - (r, c)) ** 2).sum(axis=1)).min()) - 0.5
                self.assertAlmostEqual(float(value), -nearest if mask[r, c] else nearest, places=4,
                                       msg=(shape, r, c))

    def test_masks_without_an_edge(self) -> None:
        self.assertTrue(np.all(signed_distance(np.zeros((4, 5), dtype=bool)) == np.inf))
        self.assertTrue(np.all(signed_distance(np.ones((4, 5), dtype=bool)) == -np.inf))

    def test_bad_input(self) -> None:
        with self.assertRaises(ValueError):
            _ = _agent.distance_transform(np.zeros(4, dtype=np.uint8), 0, 4)
        with self.assertRaises(ValueError):
            _ = _agent.distance_transform(np.zeros(5, dtype=np.uint8), 2, 3)  # 6 pixels
        with self.assertRaises(TypeError):
            _ = _agent.distance_transform(np.zeros(6, dtype=np.float32), 2, 3)


class UVRasterizeTest(unittest.TestCase):
    @override
    def setUp(self) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)

    def test_values_follow_the_uvs(self) -> None:
        obj = grid()
        uv = corner_uvs(mesh_of(obj))
        size = 64
        image, coverage = raster(obj, np.column_stack([uv, np.ones(len(uv))]), 3, size, padding=0)
        centres = (np.arange(size) + 0.5) / size
        # Every row ramps along u; v ramps up the rows (bottom row first). Sampled at texel
        # centres, a linear function comes back exactly.
        np.testing.assert_allclose(image[..., 0], np.tile(centres, (size, 1)), atol=1e-5)
        np.testing.assert_allclose(image[..., 1], np.tile(centres[:, None], (1, size)), atol=1e-5)
        np.testing.assert_allclose(image[..., 2], 1.0, atol=1e-6)
        self.assertTrue(np.all(coverage == 255))

    def test_padding_takes_the_nearest_covered_texel(self) -> None:
        obj = grid()
        mesh = mesh_of(obj)
        uv = corner_uvs(mesh)
        set_corner_uvs(mesh, uv * 0.5)  # the bottom-left quarter only
        size = 32
        image, coverage = raster(obj, uv[:, 0] + 10.0 * uv[:, 1], 1, size, padding=3)  # varies both ways
        covered = coverage == 255
        self.assertTrue(np.all(covered[:16, :16]))
        self.assertEqual(int(covered.sum()), 16 * 16)
        sources = np.argwhere(covered)
        for (r, c), value in np.ndenumerate(image[..., 0]):
            if covered[r, c]:
                continue
            distance = np.sqrt(((sources - (r, c)) ** 2).sum(axis=1))
            if distance.min() > 3.0:
                self.assertEqual(float(value), 0.0, (r, c))  # beyond the padding
                continue
            # The value of a nearest covered texel (any one of them, on a tie).
            candidates = {float(image[a, b, 0]) for a, b in sources[distance - distance.min() < 1e-9]}
            self.assertIn(float(value), candidates, (r, c))

    def test_face_mask_and_overlaps(self) -> None:
        obj = grid(subdivisions=3)  # 3 x 3 faces
        mesh = mesh_of(obj)
        starts = np.zeros(len(mesh.polygons), dtype=np.int32)
        mesh.polygons.foreach_get("loop_start", starts)
        face = np.repeat(np.arange(len(mesh.polygons)), 4)
        # Every face mapped over the whole square: the last face drawn wins, every time.
        square = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
        set_corner_uvs(mesh, np.tile(square, (len(mesh.polygons), 1)))
        image, _coverage = raster(obj, face.astype(np.float32), 1, 16, padding=0)
        self.assertTrue(np.all(image == len(mesh.polygons) - 1))
        mask = np.zeros(len(mesh.polygons), dtype=np.uint8)
        mask[1] = 1
        image, _coverage = raster(obj, face.astype(np.float32), 1, 16, padding=0, face_mask=mask)
        self.assertTrue(np.all(image == 1))
        # With priorities the highest wins, then the last drawn; masked faces are not drawn.
        faces = len(mesh.polygons)

        def priorities(base: float, **at: float) -> npt.NDArray[np.float32]:
            values = np.full(faces, base, dtype=np.float32)
            for key, value in at.items():
                values[int(key[1:])] = value
            return values

        everywhere = np.ones(faces, dtype=np.uint8)
        not_1 = everywhere.copy()
        not_1[1] = 0
        for priority, drawn, winner in ((priorities(0.0, f2=3.0, f6=3.0), everywhere, 6),
                                        (priorities(-1.0, f1=2.0, f7=1.0), everywhere, 1),
                                        (priorities(-6.0, f1=-4.0, f5=-5.0), everywhere, 1),
                                        (priorities(0.0, f1=2.0, f3=1.0, f8=1.0), not_1, 8)):
            with self.subTest(priority=priority.tolist(), drawn=drawn.tolist()):
                image, _coverage = raster(obj, face.astype(np.float32), 1, 16, padding=0, face_mask=drawn,
                                          face_priority=priority)
                self.assertTrue(np.all(image == winner))

    def test_uvs_that_are_not_finite_or_slivers_are_skipped(self) -> None:
        obj = grid(subdivisions=5)  # 4 x 4 faces
        mesh = mesh_of(obj)
        uv = corner_uvs(mesh)
        values = uv[:, 0]
        bad = uv.copy()
        bad[0] = (math.nan, 0.5)  # face 0
        bad[4] = (math.inf, 0.0)  # face 1
        bad[8:12] = bad[8]  # face 2 collapsed to a point
        bad[13] = bad[12] + (bad[14] - bad[12]) * 0.5  # face 3: a corner on its own diagonal
        set_corner_uvs(mesh, bad)
        image, coverage = raster(obj, values, 1, 32, padding=0)
        skip = np.ones(len(mesh.polygons), dtype=np.uint8)
        skip[:3] = 0  # face 3 keeps one healthy triangle
        expected_image, expected_coverage = raster(obj, values, 1, 32, padding=0, face_mask=skip)
        self.assertFalse(np.isnan(image).any())
        np.testing.assert_array_equal(coverage, expected_coverage)
        np.testing.assert_array_equal(image, expected_image)
        padded, _coverage = raster(obj, values, 1, 32, padding=64)
        self.assertTrue(np.isfinite(padded).all())

    def test_bad_input(self) -> None:
        obj = grid()
        mesh = mesh_of(obj)
        values = np.zeros(len(mesh.loops), dtype=np.float32)
        with self.assertRaises(ValueError):  # 8192^2 x 64 floats is 16 GiB
            _ = _agent.uv_rasterize(mesh, "UVMap", np.zeros(len(mesh.loops) * 64, dtype=np.float32), 64, 8192,
                                    8192)
        with self.assertRaises(ValueError):
            _ = _agent.uv_rasterize(mesh, "missing", values, 1, 8, 8)
        with self.assertRaises(ValueError):
            _ = _agent.uv_rasterize(mesh, "UVMap", values[:-1], 1, 8, 8)
        with self.assertRaises(ValueError):
            _ = _agent.uv_rasterize(mesh, "UVMap", values, 0, 8, 8)
        with self.assertRaises(ValueError):
            _ = _agent.uv_rasterize(mesh, "UVMap", values, 1, 0, 8)
        with self.assertRaises(ValueError):
            _ = _agent.uv_rasterize(mesh, "UVMap", values, 1, 8, 8, padding=-1)
        with self.assertRaises(ValueError):
            _ = _agent.uv_rasterize(mesh, "UVMap", values, 1, 8, 8, face_mask=np.ones(3, dtype=np.uint8))
        faces = len(mesh.polygons)
        for priority, error in ((np.ones(faces - 1, dtype=np.float32), ValueError), (np.ones(faces), TypeError),
                                (np.full(faces, np.nan, dtype=np.float32), ValueError),
                                (np.full(faces, -np.inf, dtype=np.float32), ValueError)):
            with self.subTest(priority=priority), self.assertRaisesRegex(error, "face_priority"):
                _ = _agent.uv_rasterize(mesh, "UVMap", values, 1, 8, 8, face_priority=priority)
        with self.assertRaises(TypeError):
            _ = _agent.uv_rasterize(mesh, "UVMap", values.astype(np.float64), 1, 8, 8)


class CombineMasksTest(unittest.TestCase):
    def test_edges_moving_evenly_give_a_ramp(self) -> None:
        # Five masks whose edge steps left 12 px a time: T falls linearly across the sweep.
        x = np.arange(64)
        masks = [np.tile(x < 56 - 12 * i, (4, 1)) for i in range(5)]
        t = agent.face_sdf.combine_masks(masks)
        self.assertEqual(t.dtype, np.float32)
        np.testing.assert_allclose(t[:, 8:56], np.tile((55.5 - x[8:56]) / 48.0, (4, 1)), atol=1e-6)
        self.assertTrue(np.all(t[:, :8] == 1.0))  # lit at every step
        self.assertTrue(np.all(t[:, 56:] == 0.0))  # never lit

    def test_masks_without_an_edge(self) -> None:
        # Lit everywhere, then half, then nowhere: with no edge to measure from, texels change at
        # the step itself (all 0.5 here), and nothing is NaN.
        full = np.ones((6, 8), dtype=bool)
        half = full.copy()
        half[:, 4:] = False
        t = agent.face_sdf.combine_masks([full, half, np.zeros_like(full)])
        np.testing.assert_allclose(t, 0.5)
        self.assertTrue(np.all(agent.face_sdf.combine_masks([full, full]) == 1.0))
        self.assertTrue(np.all(agent.face_sdf.combine_masks([~full, ~full]) == 0.0))

    def test_a_texel_that_went_dark_stays_dark(self) -> None:
        first = np.zeros((8, 8), dtype=bool)
        first[:, :4] = True
        second = first.copy()
        second[0, 6] = True  # lit again: ignored
        t = agent.face_sdf.combine_masks([first, second.astype(np.float32)])
        self.assertEqual(float(t[0, 6]), 0.0)
        self.assertTrue(np.all(t[:, :4] == 1.0))

    def test_bad_input(self) -> None:
        with self.assertRaises(ValueError):
            _ = agent.face_sdf.combine_masks([np.ones((4, 4))])
        with self.assertRaises(ValueError):
            _ = agent.face_sdf.combine_masks([np.ones((4, 4)), np.ones((4, 5))])
        with self.assertRaises(ValueError):
            _ = agent.face_sdf.combine_masks([np.ones(4), np.ones(4)])


SIZE = 256


class FaceSDFTest(unittest.TestCase):

    @override
    def setUp(self) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)

    def bake(self, obj: bpy.types.Object, *, forward: tuple[float, float, float] = (0.0, -1.0, 0.0),
             face_group: str | None = None, image_name: str = "FaceSDF") -> Image:
        image = agent.face_sdf.bake(obj, size=SIZE, forward=forward, face_group=face_group, image_name=image_name)
        self.assertEqual(image_size(image), (SIZE, SIZE))
        return image_values(image)

    def test_hemisphere(self) -> None:
        t = self.bake(hemisphere())
        row = t[SIZE // 2]
        # Inside the projected disc, T rises toward +X: lit from the front until the light is
        # 90 degrees past the normal.
        inside = slice(column_of(0.03, SIZE), column_of(0.97, SIZE))
        self.assertGreater(float(np.diff(row[inside]).min()), -0.01)
        self.assertAlmostEqual(float(row[column_of(0.5, SIZE)]), 0.5, delta=0.03)
        phi = math.radians(45.0)
        self.assertAlmostEqual(float(row[column_of((math.sin(phi) + 1.0) / 2.0, SIZE)]), 0.75, delta=0.03)
        self.assertAlmostEqual(float(row[column_of((1.0 - math.sin(phi)) / 2.0, SIZE)]), 0.25, delta=0.03)
        # Near the rim too: beyond the UV island the map is filled from the island's edge, so the
        # island border is not mistaken for a shadow edge.
        phi = math.radians(75.0)
        self.assertAlmostEqual(float(row[column_of((math.sin(phi) + 1.0) / 2.0, SIZE)]), 165.0 / 180.0, delta=0.03)

    def test_full_turn_and_two_steps(self) -> None:
        obj = hemisphere()
        row = agent.face_sdf.bake(obj, size=SIZE, sweep_degrees=360.0, image_name="Turn")
        t = image_values(row)
        self.assertTrue(np.isfinite(t).all())
        # Over a full turn the front goes dark a quarter of the way round.
        self.assertAlmostEqual(float(t[SIZE // 2, column_of(0.5, SIZE)]), 0.25, delta=0.02)
        t = image_values(agent.face_sdf.bake(obj, size=SIZE, steps=2, image_name="Two"))
        self.assertTrue(np.isfinite(t).all())
        self.assertTrue(np.all((t >= 0.0) & (t <= 1.0)))

    def test_custom_normals_drive_the_map(self) -> None:
        obj = hemisphere()
        mesh = mesh_of(obj)
        mesh.normals_split_custom_set([(0.0, -1.0, 0.0)] * len(mesh.loops))
        mesh.update()
        # Every texel faces front: all go dark together at 90 degrees.
        np.testing.assert_allclose(self.bake(obj), 0.5, atol=1e-6)

    def test_world_directions(self) -> None:
        plain = self.bake(hemisphere(), image_name="Plain")
        turned = hemisphere()
        turned.rotation_euler = (0.0, 0.0, math.radians(90.0))  # now facing +X, left is +Y
        bpy.context.view_layer.update()
        np.testing.assert_allclose(self.bake(turned, forward=(1.0, 0.0, 0.0), image_name="Turned"), plain,
                                   atol=1e-4)

    def test_overlapping_islands_take_the_face_turned_to_the_front(self) -> None:
        # The back half's UVs lie on the front's, its faces interleaved with them: the map is the
        # front's alone, wherever the back's faces come in the face order.
        front = self.bake(hemisphere(), image_name="Front")
        whole = self.bake(hemisphere(whole=True), image_name="Whole")
        u, v = np.meshgrid((np.arange(SIZE) + 0.5) / SIZE, (np.arange(SIZE) + 0.5) / SIZE)
        disc = np.hypot(u * 2.0 - 1.0, v * 2.0 - 1.0) < 0.95
        np.testing.assert_allclose(whole[disc], front[disc], atol=0.02)

    def test_overlap_goes_by_direction_not_corner_count(self) -> None:
        # A triangle turned a little further toward the front than a quad over it wins its texels.
        mesh = bpy.data.meshes.new("Overlap")
        mesh.from_pydata([(0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1), (0, 0, 0), (1, 0, 0), (0, 0, 1)], [],
                         [(0, 1, 2, 3), (4, 5, 6)])
        uv = mesh.uv_layers.new(name="UVMap")
        assert uv is not None
        uv.uv.foreach_set("vector", [0, 0, 1, 0, 1, 1, 0, 1, 0, 0, 1, 0, 0, 1])
        quad, tri = math.acos(0.3), math.acos(0.35)  # from the front (-Y): to the right, to the left
        mesh.normals_split_custom_set([(-math.sin(quad), -0.3, 0.0)] * 4 + [(math.sin(tri), -0.35, 0.0)] * 3)
        obj = bpy.data.objects.new("Overlap", mesh)
        bpy.context.collection.objects.link(obj)
        t = self.bake(obj)
        self.assertGreater(float(t[column_of(0.25, SIZE), column_of(0.25, SIZE)]), 0.7)  # the triangle's
        self.assertLess(float(t[column_of(0.75, SIZE), column_of(0.75, SIZE)]), 0.3)  # the quad's alone

    def test_face_group_limits_the_bake(self) -> None:
        obj = hemisphere()
        group = obj.vertex_groups.new(name="right_half")
        group.add([v.index for v in mesh_of(obj).vertices if v.co.x <= 0.0], 1.0, 'REPLACE')
        row = self.bake(obj, face_group="right_half")[SIZE // 2]
        # The left half is not drawn: it takes the values next to the middle.
        self.assertLess(float(row[column_of(0.85, SIZE)]), 0.56)
        self.assertAlmostEqual(float(row[column_of(0.15, SIZE)]), 0.25, delta=0.03)

    def test_saves_a_16_bit_png_and_reuses_the_image(self) -> None:
        obj = hemisphere()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "maps" / "face_sdf.png"
            image = agent.face_sdf.bake(obj, size=64, filepath=str(path))
            with path.open("rb") as f:
                header = f.read(26)
            self.assertEqual(header[24], 16)  # bit depth
            baked = image_values(image)
            loaded = bpy.data.images.load(str(path))
            loaded.colorspace_settings.name = 'Non-Color'  # pyright: ignore[reportOptionalMemberAccess, reportAttributeAccessIssue]
            np.testing.assert_allclose(image_values(loaded), baked, atol=1.0 / 65535.0)
        again = agent.face_sdf.bake(obj, size=32)
        self.assertEqual(again, image)
        self.assertEqual(image_size(again), (32, 32))
        self.assertEqual(len([i for i in bpy.data.images if i.name.startswith("FaceSDF")]), 1)

    def test_bad_input(self) -> None:
        obj = hemisphere()
        with self.assertRaises(ValueError):
            _ = agent.face_sdf.bake(obj, uv_map="missing")
        with self.assertRaises(ValueError):
            _ = agent.face_sdf.bake(obj, size=4)
        with self.assertRaises(ValueError):
            _ = agent.face_sdf.bake(obj, steps=1)
        with self.assertRaises(ValueError):
            _ = agent.face_sdf.bake(obj, sweep_degrees=0.0)
        with self.assertRaises(ValueError):
            _ = agent.face_sdf.bake(obj, forward=(0.0, 0.0, 2.0))  # parallel to up
        with self.assertRaises(ValueError):
            _ = agent.face_sdf.bake(obj, face_group="missing")
        lone = obj.vertex_groups.new(name="one_vertex")
        lone.add([0], 1.0, 'REPLACE')
        with self.assertRaises(ValueError):  # no face lies entirely in it
            _ = agent.face_sdf.bake(obj, face_group="one_vertex")
        mesh = mesh_of(obj)
        mesh.uv_layers.remove(mesh.uv_layers["UVMap"])
        with self.assertRaises(ValueError):  # no UV map at all
            _ = agent.face_sdf.bake(obj)
        with self.assertRaises(TypeError):
            _ = agent.face_sdf.bake(bpy.data.objects.new("Empty", None))
        self.assertEqual(len(bpy.data.images), 0)


if __name__ == "__main__":
    unittest.main()
