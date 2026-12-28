# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# unittest builds fixtures in setUp(), not __init__, so instance attributes set there are expected:
# pyright: reportUninitializedInstanceVariable=false

"""Guided quad remesh: QuadriFlow with loop guides, density weights and X symmetry."""

import math
import unittest
import warnings
from typing import override

import _agent
import agent
import bmesh
import bpy
import numpy as np
import numpy.typing as npt
from agent._apart import face_outward, pull_apart
from mathutils import Matrix, Vector, kdtree

Positions = npt.NDArray[np.float64]


def add_icosphere() -> bpy.types.Object:
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=5, radius=1.0)
    obj = bpy.context.active_object
    assert obj is not None and isinstance(obj.data, bpy.types.Mesh)
    return obj


def mesh_of(obj: bpy.types.Object) -> bpy.types.Mesh:
    assert isinstance(obj.data, bpy.types.Mesh)
    return obj.data


def positions(mesh: bpy.types.Mesh) -> Positions:
    co = np.zeros(len(mesh.vertices) * 3, dtype=np.float64)
    mesh.vertices.foreach_get("co", co)
    return co.reshape(-1, 3)


def face_sizes(mesh: bpy.types.Mesh) -> npt.NDArray[np.int32]:
    sizes = np.zeros(len(mesh.polygons), dtype=np.int32)
    mesh.polygons.foreach_get("loop_total", sizes)
    return sizes


def face_centers(mesh: bpy.types.Mesh) -> Positions:
    centers = np.zeros(len(mesh.polygons) * 3, dtype=np.float64)
    mesh.polygons.foreach_get("center", centers)
    return centers.reshape(-1, 3)


def edge_vertices(mesh: bpy.types.Mesh) -> npt.NDArray[np.int32]:
    verts = np.zeros(len(mesh.edges) * 2, dtype=np.int32)
    mesh.edges.foreach_get("vertices", verts)
    return verts.reshape(-1, 2)


def equator(points: int = 96, radius: float = 1.0) -> list[Vector]:
    return [Vector((radius * math.cos(2 * math.pi * i / points),
                    radius * math.sin(2 * math.pi * i / points), 0.0)) for i in range(points)]


def length_along_plane(mesh: bpy.types.Mesh, normal: Vector) -> float:
    """Total length of edges lying in the plane through the origin and running along it."""
    n = np.array(normal.normalized())
    co = positions(mesh)
    edges = edge_vertices(mesh)
    a, b = co[edges[:, 0]], co[edges[:, 1]]
    d = b - a
    length = np.linalg.norm(d, axis=1)
    on_plane = (np.abs(a @ n) < 0.02) & (np.abs(b @ n) < 0.02)
    flat = np.abs(d @ n) < 0.1 * np.maximum(length, 1e-12)
    return float(length[on_plane & flat].sum())


def length_along_equator(mesh: bpy.types.Mesh) -> float:
    return length_along_plane(mesh, Vector((0.0, 0.0, 1.0)))


def lump(cells: int, seed: int) -> bmesh.types.BMesh:
    """A ragged lump of blocks, rounded a little: a surface that touches itself along edges and at corners, as those of
    generated models do."""
    grid = np.stack(np.meshgrid(*[np.arange(cells)] * 3, indexing="ij"), -1)
    out = np.linalg.norm(grid - (cells - 1) / 2.0, axis=-1) / (cells / 2.0)
    solid = np.zeros((cells + 2,) * 3, dtype=bool)
    solid[1:-1, 1:-1, 1:-1] = out + np.random.default_rng(seed).normal(0.0, 0.2, out.shape) < 0.8
    sides: list[npt.NDArray[np.int64]] = []
    for axis in range(3):
        right, up = (np.eye(3, dtype=np.int64)[each] for each in range(3) if each != axis)
        for far in (0, 1):
            corner = np.argwhere(solid & ~np.roll(solid, -1 if far else 1, axis=axis))
            corner[:, axis] += far
            side = np.stack([corner, corner + right, corner + right + up, corner + up], 1)
            sides.append(side if (far == 1) == (axis != 1) else side[:, ::-1])
    points, index = np.unique(np.concatenate(sides).reshape(-1, 3), axis=0, return_inverse=True)
    quads = index.reshape(-1, 4)
    beside, many = np.zeros(points.shape), np.zeros(len(points))
    for a, b in ((0, 1), (1, 2), (2, 3), (3, 0)):
        for one, other in ((a, b), (b, a)):
            np.add.at(beside, quads[:, one], points[quads[:, other]])
            np.add.at(many, quads[:, one], 1.0)
    mesh = bpy.data.meshes.new("Lump")
    mesh.from_pydata((0.5 * points + 0.5 * beside / many[:, None]).tolist(), [],
                     np.concatenate([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]]).tolist())
    bm = bmesh.new()
    bm.from_mesh(mesh)
    bpy.data.meshes.remove(mesh)
    return bm


class QuadRemeshTest(unittest.TestCase):
    @override
    def setUp(self) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)

    def test_quads_and_face_count(self) -> None:
        source = add_icosphere()
        result = agent.retopo.quad_remesh(source, 1500)
        mesh = mesh_of(result)
        sizes = face_sizes(mesh)
        self.assertEqual(result.name, f"{source.name}_retopo")
        self.assertGreaterEqual(float(np.mean(sizes == 4)), 0.95)
        self.assertTrue(1000 <= len(sizes) <= 2200, len(sizes))
        self.assert_outward(mesh)
        # Projected back onto the source surface (an icosphere is within 0.5% of the unit sphere).
        radii = np.linalg.norm(positions(mesh), axis=1)
        self.assertLess(float(np.abs(radii - 1.0).max()), 0.01)
        # The source is untouched and the result sits where it does.
        self.assertEqual(len(mesh_of(source).polygons), 5120)
        self.assertEqual(result.matrix_world, source.matrix_world)

    def test_equator_guide_becomes_an_edge_loop(self) -> None:
        source = add_icosphere()
        unguided = length_along_equator(mesh_of(agent.retopo.quad_remesh(source, 1500)))
        self.assertLess(unguided, 0.5 * 2 * math.pi)
        with warnings.catch_warnings():
            warnings.simplefilter("error")  # every guide edge must be used
            result = agent.retopo.quad_remesh(source, 1500, guides=[equator()])
        along = length_along_equator(mesh_of(result))
        self.assertGreaterEqual(along, 0.8 * 2 * math.pi, f"only {along:.3f} along the guide")

    def test_guides_in_world_space_on_a_transformed_object(self) -> None:
        source = add_icosphere()
        source.location = (1.0, 2.0, 3.0)
        source.rotation_euler = (0.0, 0.0, math.radians(30.0))
        source.scale = (2.0, 2.0, 2.0)
        bpy.context.view_layer.update()
        world_loop = [Vector((1.0, 2.0, 3.0)) + 2.0 * p for p in equator()]
        result = agent.retopo.quad_remesh(source, 1500, guides=[world_loop])
        self.assertEqual(result.matrix_world, source.matrix_world)
        along = length_along_equator(mesh_of(result))  # object space: the unit equator
        self.assertGreaterEqual(along, 0.8 * 2 * math.pi, f"only {along:.3f} along the guide")

    def test_rerun_replaces_the_previous_result(self) -> None:
        source = add_icosphere()
        first = agent.retopo.quad_remesh(source, 800)
        old_mesh_name = mesh_of(first).name
        second = agent.retopo.quad_remesh(source, 1200)
        self.assertEqual(first, second)
        self.assertEqual([o.name for o in bpy.data.objects if o.name.startswith(source.name + "_retopo")],
                         [f"{source.name}_retopo"])
        self.assertEqual(mesh_of(second).name, old_mesh_name)
        self.assertEqual(len([m for m in bpy.data.meshes if m.name.startswith(old_mesh_name)]), 1)

    def test_decimates_large_sources_first(self) -> None:
        source = add_icosphere()
        result = agent.retopo.quad_remesh(source, 600, decimate_to=1000)
        self.assertGreaterEqual(float(np.mean(face_sizes(mesh_of(result)) == 4)), 0.95)
        radii = np.linalg.norm(positions(mesh_of(result)), axis=1)
        self.assertLess(float(np.abs(radii - 1.0).max()), 0.01)  # projected onto the full surface

    def test_materials_follow_the_source_faces(self) -> None:
        source = add_icosphere()
        mesh = mesh_of(source)
        mesh.materials.append(bpy.data.materials.new("Bottom"))
        mesh.materials.append(bpy.data.materials.new("Top"))
        centers = face_centers(mesh)
        mesh.polygons.foreach_set("material_index", (centers[:, 2] > 0.0).astype(np.int32))
        result = mesh_of(agent.retopo.quad_remesh(source, 1500))
        self.assertEqual([m.name for m in result.materials if m is not None], ["Bottom", "Top"])
        indices = np.zeros(len(result.polygons), dtype=np.int32)
        result.polygons.foreach_get("material_index", indices)
        z = face_centers(result)[:, 2]
        self.assertTrue(bool(np.all(indices[z > 0.1] == 1)))
        self.assertTrue(bool(np.all(indices[z < -0.1] == 0)))

    def test_open_mesh_without_boundary_preservation(self) -> None:
        source = add_icosphere()
        mesh = mesh_of(source)
        bm = bmesh.new()
        bm.from_mesh(mesh)
        bmesh.ops.delete(bm, geom=[f for f in bm.faces if f.calc_center_median().z < -0.5], context='FACES')
        bm.to_mesh(mesh)
        bm.free()
        result = agent.retopo.quad_remesh(source, 1000, guides=[equator()], preserve_boundary=False)
        self.assertGreaterEqual(float(np.mean(face_sizes(mesh_of(result)) == 4)), 0.95)

    def test_fin_gets_edges_of_its_own(self) -> None:
        # Three square sheets on one edge: QuadriFlow itself takes no such mesh. (Not triangles: quads leave out some of
        # a sharp corner, how much differs from one computer to another.)
        mesh = bpy.data.meshes.new("Fin")
        mesh.from_pydata([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, -1, 0), (1, -1, 0), (1, 0, 1), (0, 0, 1)], [],
                         [(0, 1, 2, 3), (1, 0, 4, 5), (0, 1, 6, 7)])
        obj = bpy.data.objects.new("Fin", mesh)
        bpy.context.scene.collection.objects.link(obj)
        with self.assertRaisesRegex(ValueError, "non-manifold"):
            _ = _agent.quad_remesh(mesh, 500)
        for seed in range(3):
            with self.subTest(seed=seed):
                made = mesh_of(agent.retopo.quad_remesh(obj, 500, seed=seed))
                self.assertAlmostEqual(sum(face.area for face in made.polygons), 3.0, delta=0.06)
                np.testing.assert_allclose((positions(made).min(axis=0), positions(made).max(axis=0)),
                                           ((0.0, -1.0, 0.0), (1.0, 1.0, 1.0)), atol=0.02)

    def test_edges_with_more_than_two_faces(self) -> None:
        """Generated meshes have edges that several surfaces share: each surface gets an edge of its own."""
        bm = bmesh.new()
        for x in (0.0, 1.0):  # two blocks that touch along an edge
            _ = bmesh.ops.create_cube(bm, size=1.0, matrix=Matrix.Translation((x, x, 0.0)))
        _ = bmesh.ops.subdivide_edges(bm, edges=bm.edges[:], cuts=5, use_grid_fill=True)
        _ = bmesh.ops.remove_doubles(bm, verts=bm.verts[:], dist=1e-5)
        self.assertGreater(sum(len(edge.link_faces) > 2 for edge in bm.edges), 0)
        mesh = bpy.data.meshes.new("Blocks")
        bm.to_mesh(mesh)
        bm.free()
        obj = bpy.data.objects.new("Blocks", mesh)
        bpy.context.scene.collection.objects.link(obj)
        faces, edges = len(mesh.polygons), len(mesh.edges)
        for made in (agent.retopo.quad_remesh(obj, 600), agent.retopo.simplify(obj, 100)):
            bm = bmesh.new()
            bm.from_mesh(mesh_of(made))
            self.assertEqual({len(edge.link_faces) for edge in bm.edges}, {2}, made.name)
            self.assertAlmostEqual(bm.calc_volume(signed=True), 2.0, delta=0.15)
            bm.free()
        self.assertEqual((len(mesh.polygons), len(mesh.edges)), (faces, edges), "the source stays as it is")

    def test_surface_that_touches_itself(self) -> None:
        for cells, seed in ((10, 0), (12, 1), (14, 22)):
            bm = lump(cells, seed)
            self.assertFalse(all(vert.is_manifold for vert in bm.verts))
            volume = bm.calc_volume(signed=True)
            obj = bpy.data.objects.new("Lump", bpy.data.meshes.new("Lump"))
            bm.to_mesh(mesh_of(obj))
            bm.free()
            bpy.context.scene.collection.objects.link(obj)
            made = mesh_of(agent.retopo.quad_remesh(obj, 2000))
            self.assertEqual(set(face_sizes(made).tolist()), {4}, (cells, seed))
            self.assertAlmostEqual(len(made.polygons) / 2000.0, 1.0, delta=0.4)
            bm = bmesh.new()
            bm.from_mesh(made)
            self.assertAlmostEqual(bm.calc_volume(signed=True) / volume, 1.0, delta=0.1)  # and not inside out
            bm.free()

    def test_same_seed_same_layout(self) -> None:
        """Where a solve inside QuadriFlow fails, memory nobody had written became positions, some of them no numbers."""
        bm = lump(14, 22)
        _ = pull_apart(bm, wound=True, touching=True)
        mesh = bpy.data.meshes.new("Lump")
        bm.to_mesh(mesh)
        bm.free()
        for seed in (1, 6, 7):
            made = [positions(_agent.quad_remesh(mesh, 2000, seed=seed)["mesh"]) for _ in range(2)]
            self.assertTrue(np.isfinite(made[0]).all(), seed)
            self.assertTrue(np.array_equal(made[0], made[1]), seed)

    def test_pulled_apart(self) -> None:
        """Nothing is shared any more, neither by the faces nor by the triangles they are cut into."""
        bm = lump(12, 1)
        area = sum(face.calc_area() for face in bm.faces)
        self.assertGreater(pull_apart(bm), 0)
        self.assertFalse(all(vert.is_manifold for vert in bm.verts))
        _ = pull_apart(bm, wound=True, touching=True)
        self.assertTrue(all(vert.is_manifold for vert in bm.verts))
        self.assertAlmostEqual(sum(face.calc_area() for face in bm.faces), area, places=3)
        mesh = bpy.data.meshes.new("Apart")
        bm.to_mesh(mesh)
        bm.free()
        mesh.calc_loop_triangles()
        corners = np.empty(3 * len(mesh.loop_triangles), dtype=np.int32)
        mesh.loop_triangles.foreach_get("vertices", corners)
        cut = corners.reshape(-1, 3)
        sides = np.sort(np.concatenate([cut[:, [0, 1]], cut[:, [1, 2]], cut[:, [2, 0]]]), axis=1)
        self.assertEqual(int(np.unique(sides, axis=0, return_counts=True)[1].max()), 2)
        areas = np.empty(len(mesh.loop_triangles), dtype=np.float32)
        mesh.loop_triangles.foreach_get("area", areas)
        self.assertGreater(float(areas.min()), 1e-4)

    def test_faces_outward(self) -> None:
        """What was wound alike stays so where surfaces touch; the rest is turned, and what is inside out as a whole."""
        bm = lump(14, 22)
        volume = bm.calc_volume(signed=True)
        self.assertEqual(face_outward(bm), 24)  # the walls of a hollow in it
        self.assertAlmostEqual(bm.calc_volume(signed=True) / volume, 1.0, delta=0.01)
        volume = bm.calc_volume(signed=True)
        self.assertEqual(face_outward(bm), 0)
        some = bm.faces[:40]
        bmesh.ops.reverse_faces(bm, faces=some)
        self.assertEqual(face_outward(bm), len(some))
        self.assertAlmostEqual(bm.calc_volume(signed=True), volume, places=3)
        bmesh.ops.reverse_faces(bm, faces=bm.faces[:])
        self.assertEqual(face_outward(bm), len(bm.faces))
        self.assertAlmostEqual(bm.calc_volume(signed=True), volume, places=3)
        bm.free()
        bowl = bmesh.new()  # open, and nothing touches it
        _ = bmesh.ops.create_icosphere(bowl, subdivisions=3, radius=1.0)
        bmesh.ops.delete(bowl, geom=[vert for vert in bowl.verts if vert.co.z > 0.1], context='VERTS')
        bmesh.ops.reverse_faces(bowl, faces=bowl.faces[:])
        self.assertEqual(face_outward(bowl), len(bowl.faces))
        self.assertTrue(all(face.normal.dot(face.calc_center_median()) > 0.0 for face in bowl.faces))
        bowl.free()

    def test_native_gives_up(self) -> None:
        """Surfaces that touch at a vertex, as they are: it splits their edges no more than there is use in, rather than
        until the memory is full, and comes back from every walk around a vertex."""
        for cells, seed in ((14, 19), (16, 6)):
            bm = lump(cells, seed)
            for wound in (False, True):
                _ = pull_apart(bm, wound=wound)
            mesh = bpy.data.meshes.new("Touching")
            bm.to_mesh(mesh)
            bm.free()
            try:
                made = _agent.quad_remesh(mesh, 200)["mesh"]
            except RuntimeError as error:
                self.assertIn("another seed", str(error))
            else:
                self.assertGreater(len(made.polygons), 0)  # with so few, the seed alone makes it 75 to 200

    def test_simplify(self) -> None:
        source = add_icosphere()
        result = agent.retopo.simplify(source, 200)
        self.assertEqual(result.name, f"{source.name}_retopo")
        sizes = face_sizes(mesh_of(result))
        self.assertEqual(set(sizes.tolist()), {3})
        self.assertLessEqual(abs(len(sizes) - 400), 8)
        self.assertAlmostEqual(float(np.linalg.norm(positions(mesh_of(result)), axis=1).mean()), 1.0, delta=0.02)
        with self.assertRaisesRegex(ValueError, "target_faces"):
            _ = agent.retopo.simplify(source, 0)

    def test_vertices_one_merge_pass_leaves_close(self) -> None:
        # A row of vertices this many native limits (5e-5 of the diagonal) from the first: one
        # merge pass welds each cluster into its most central vertex and leaves an edge of 0.97
        # limits beside one (found by search; a Meshy character's symmetry cut did the same).
        size = 21
        co = [(x * 0.05, y * 0.05, 0.0) for y in range(size) for x in range(size)]
        limit = 5e-5 * math.sqrt(2.0)
        first = 10 * size + 5
        for k, offset in enumerate((0.3, 0.75, 1.4, 1.72, 2.52), start=1):
            co[first + k] = (co[first][0] + offset * limit, co[first][1], 0.0)
        faces = [(y * size + x, y * size + x + 1, (y + 1) * size + x + 1, (y + 1) * size + x)
                 for y in range(size - 1) for x in range(size - 1)]
        mesh = bpy.data.meshes.new("Squeezed")
        mesh.from_pydata(co, [], faces)
        obj = bpy.data.objects.new("Squeezed", mesh)
        bpy.context.scene.collection.objects.link(obj)
        result = agent.retopo.quad_remesh(obj, 200)
        self.assertGreaterEqual(float(np.mean(face_sizes(mesh_of(result)) == 4)), 0.9)

    def test_guide_off_the_existing_edges(self) -> None:
        # Tilted 25 degrees, the circle crosses the icosphere's edges instead of following them.
        source = add_icosphere()
        tilt = Matrix.Rotation(math.radians(25.0), 3, 'X')
        loop = [tilt @ p for p in equator()]
        result = agent.retopo.quad_remesh(source, 1500, guides=[loop])
        along = length_along_plane(mesh_of(result), tilt @ Vector((0.0, 0.0, 1.0)))
        self.assertGreaterEqual(along, 0.8 * 2 * math.pi, f"only {along:.3f} along the guide")
        unguided = agent.retopo.quad_remesh(source, 1500, seed=0)
        self.assertLess(length_along_plane(mesh_of(unguided), tilt @ Vector((0.0, 0.0, 1.0))),
                        0.5 * 2 * math.pi)

    def test_curve_object_guide(self) -> None:
        source = add_icosphere()
        bpy.ops.curve.primitive_bezier_circle_add(radius=1.0)
        circle = bpy.context.active_object
        assert circle is not None
        result = agent.retopo.quad_remesh(source, 1500, guides=[circle])
        along = length_along_equator(mesh_of(result))
        self.assertGreaterEqual(along, 0.8 * 2 * math.pi, f"only {along:.3f} along the guide")

    def test_density_group_concentrates_faces(self) -> None:
        source = add_icosphere()
        group = source.vertex_groups.new(name="detail")
        co = positions(mesh_of(source))
        # Painted with a soft falloff: 0 below z = -0.5, 1 above z = 0.5.
        for i, z in enumerate(co[:, 2].tolist()):
            group.add([i], min(max(z + 0.5, 0.0), 1.0), 'REPLACE')

        def ratio(group: str | None, seed: int) -> float:
            mesh = mesh_of(agent.retopo.quad_remesh(source, 1500, density_group=group, seed=seed))
            self.assert_outward(mesh)  # QuadriFlow folds a few faces over in about one layout of four
            centers = face_centers(mesh)
            # Density moves faces around; the total stays near the target.
            self.assertTrue(800 <= len(centers) <= 2200, len(centers))
            return float(np.count_nonzero(centers[:, 2] > 0.1) / np.count_nonzero(centers[:, 2] < -0.1))

        # A hint, not an exact ratio (see the docstring), and one layout heeds it more than another: 1.04 to
        # 1.37 times the faces where painted, and each system's random numbers give others for the same seeds.
        gains = [ratio("detail", seed) / ratio(None, seed) for seed in range(6)]
        self.assertGreater(float(np.mean(gains)), 1.1, gains)
        self.assertGreater(min(gains), 0.97, gains)

    def test_symmetry_x(self) -> None:
        source = add_icosphere()
        result = agent.retopo.quad_remesh(source, 1500, symmetry_x=True)
        co = positions(mesh_of(result))
        tree = kdtree.KDTree(len(co))
        for i, p in enumerate(co.tolist()):
            tree.insert(p, i)
        tree.balance()
        worst = 0.0
        for x, y, z in co.tolist():
            found = tree.find((-x, y, z))
            distance = found[2]
            assert distance is not None
            worst = max(worst, distance)
        self.assertLess(worst, 1e-4)
        self.assertGreaterEqual(float(np.mean(face_sizes(mesh_of(result)) == 4)), 0.95)
        self.assert_outward(mesh_of(result))
        # Welded at the seam: a closed surface.
        report = agent.health.report(result, check_uv=False, self_intersections=False)
        self.assertEqual(report["boundary_edges"], 0)

    def assert_outward(self, mesh: bpy.types.Mesh) -> None:
        normals = np.zeros(len(mesh.polygons) * 3, dtype=np.float64)
        mesh.polygons.foreach_get("normal", normals)
        normals = normals.reshape(-1, 3)
        outward = np.einsum("ij,ij->i", normals, face_centers(mesh)) > 0.0
        self.assertTrue(bool(outward.all()), f"{int((~outward).sum())} faces point inward")

    def test_project_to_surface(self) -> None:
        source = add_icosphere()
        bpy.ops.mesh.primitive_cube_add(size=1.0)
        cube = bpy.context.active_object
        assert cube is not None
        agent.retopo.project_to_surface(cube, source, offset=0.05)
        radii = np.linalg.norm(positions(mesh_of(cube)), axis=1)
        self.assertLess(float(np.abs(radii - 1.05).max()), 0.01)

    def test_project_to_surface_moves_shape_keys_with_the_basis(self) -> None:
        source = add_icosphere()
        bpy.ops.mesh.primitive_cube_add(size=1.0)
        cube = bpy.context.active_object
        assert cube is not None
        _ = cube.shape_key_add(name="Basis")
        up = cube.shape_key_add(name="Up")
        up.value = 0.0  # Shown: the Basis alone.
        lift = np.zeros(len(up.data) * 3)
        up.data.foreach_get("co", lift)
        up.data.foreach_set("co", (lift.reshape(-1, 3) + (0.0, 0.0, 0.2)).reshape(-1))
        agent.retopo.project_to_surface(cube, source, offset=0.05)

        # What Blender shows (evaluated from the key blocks), not only mesh.vertices.
        depsgraph = bpy.context.evaluated_depsgraph_get()
        shown = cube.evaluated_get(depsgraph).to_mesh()
        assert shown is not None
        try:
            radii = np.linalg.norm(positions(shown), axis=1)
        finally:
            cube.evaluated_get(depsgraph).to_mesh_clear()
        self.assertLess(float(np.abs(radii - 1.05).max()), 0.01)
        keys = mesh_of(cube).shape_keys
        assert keys is not None
        basis, moved = (np.zeros(len(up.data) * 3) for _ in range(2))
        keys.key_blocks["Basis"].data.foreach_get("co", basis)
        keys.key_blocks["Up"].data.foreach_get("co", moved)
        np.testing.assert_allclose(moved.reshape(-1, 3) - basis.reshape(-1, 3),
                                   np.tile((0.0, 0.0, 0.2), (len(up.data), 1)), atol=1e-6)

    def test_native_returns_an_unused_mesh(self) -> None:
        source = add_icosphere()
        result = _agent.quad_remesh(mesh_of(source), 600)
        mesh = result["mesh"]
        self.assertIsInstance(mesh, bpy.types.Mesh)
        self.assertEqual(result["guide_edges_applied"], 0)
        self.assertEqual(mesh.users, 0)
        self.assertGreater(len(mesh.polygons), 300)
        bpy.data.meshes.remove(mesh)

    def test_native_rejects_bad_input(self) -> None:
        source = add_icosphere()
        mesh = mesh_of(source)
        with self.assertRaises(ValueError):
            _ = _agent.quad_remesh(mesh, 0)
        with self.assertRaises(ValueError):
            _ = _agent.quad_remesh(mesh, 500, guide_edges=np.array([0, 999999], dtype=np.int32))
        with self.assertRaises(ValueError):
            _ = _agent.quad_remesh(mesh, 500, guide_edges=np.array([0, 1, 2], dtype=np.int32))
        with self.assertRaises(ValueError):
            _ = _agent.quad_remesh(mesh, 500, density=np.ones(3, dtype=np.float32))
        with self.assertRaises(ValueError):
            density = np.ones(len(mesh.vertices), dtype=np.float32)
            density[0] = -1.0
            _ = _agent.quad_remesh(mesh, 500, density=density)
        with self.assertRaises(TypeError):
            _ = agent.retopo.quad_remesh(bpy.data.objects.new("Empty", None), 500)
        with self.assertRaises(ValueError):
            _ = agent.retopo.quad_remesh(source, 500, density_group="missing")

    def test_stock_operator_still_works(self) -> None:
        source = add_icosphere()
        result = bpy.ops.object.quadriflow_remesh(target_faces=800)
        self.assertEqual(result, {'FINISHED'})
        sizes = face_sizes(mesh_of(source))
        self.assertGreaterEqual(float(np.mean(sizes == 4)), 0.95)


if __name__ == "__main__":
    unittest.main()
