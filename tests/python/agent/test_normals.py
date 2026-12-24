# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""Stylized custom normals (proxy shapes, transfer) and outline-normal / mask vertex data."""

import math
import unittest
from typing import override

import agent
import bmesh
import bpy
import numpy as np
import numpy.typing as npt
from mathutils import Matrix, Vector

Positions = npt.NDArray[np.float64]

RADII = np.array([1.0, 1.2, 1.1])
#: Blender stores custom normals compressed: they read back up to about 0.4 degrees off what
#: was set (measured; and not always the same corners from run to run).
STORED = 0.5


def mesh_of(obj: bpy.types.Object) -> bpy.types.Mesh:
    assert isinstance(obj.data, bpy.types.Mesh)
    return obj.data


def corner_normals(mesh: bpy.types.Mesh) -> Positions:
    normals = np.zeros(len(mesh.loops) * 3, dtype=np.float64)
    mesh.corner_normals.foreach_get("vector", normals)
    return normals.reshape(-1, 3)


def corner_positions(mesh: bpy.types.Mesh) -> Positions:
    co = np.zeros(len(mesh.vertices) * 3, dtype=np.float64)
    mesh.vertices.foreach_get("co", co)
    verts = np.zeros(len(mesh.loops), dtype=np.int32)
    mesh.loops.foreach_get("vertex_index", verts)
    return co.reshape(-1, 3)[verts]


def angles(a: Positions, b: Positions) -> npt.NDArray[np.float64]:
    a = a / np.linalg.norm(a, axis=1)[:, None]
    b = b / np.linalg.norm(b, axis=1)[:, None]
    return np.degrees(np.arccos(np.clip((a * b).sum(axis=1), -1.0, 1.0)))


def noisy_ellipsoid(seed: int = 0) -> bpy.types.Object:
    """A UV sphere stretched to RADII with small radial noise (flat shaded)."""
    bpy.ops.mesh.primitive_uv_sphere_add(segments=48, ring_count=24, radius=1.0)
    obj = bpy.context.active_object
    assert obj is not None
    mesh = mesh_of(obj)
    co = np.zeros(len(mesh.vertices) * 3)
    mesh.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    rng = np.random.default_rng(seed)
    co *= (1.0 + rng.uniform(-0.004, 0.004, len(co)))[:, None]
    co *= RADII
    mesh.vertices.foreach_set("co", co.reshape(-1))
    mesh.update()
    return obj


def ellipsoid_normal(p: Positions) -> Positions:
    n = p / RADII**2
    return n / np.linalg.norm(n, axis=1)[:, None]


def color_attribute(mesh: bpy.types.Mesh, name: str) -> Positions:
    attribute = mesh.attributes[name]
    assert isinstance(attribute, bpy.types.FloatColorAttribute)
    values = np.zeros(len(attribute.data) * 4)
    attribute.data.foreach_get("color", values)
    return values.reshape(-1, 4)


def uv_values(mesh: bpy.types.Mesh, name: str) -> Positions:
    layer = mesh.uv_layers[name]
    values = np.zeros(len(mesh.loops) * 2)
    layer.uv.foreach_get("vector", values)
    return values.reshape(-1, 2)


def split_cube() -> bpy.types.Object:
    """The default cube with every edge split (24 vertices, 8 positions)."""
    bpy.ops.mesh.primitive_cube_add(size=2.0)
    obj = bpy.context.active_object
    assert obj is not None
    bm = bmesh.new()
    bm.from_mesh(mesh_of(obj))
    _ = bmesh.ops.split_edges(bm, edges=list(bm.edges))
    bm.to_mesh(mesh_of(obj))
    bm.free()
    assert len(mesh_of(obj).vertices) == 24
    return obj


class ProxyNormalsTest(unittest.TestCase):
    @override
    def setUp(self) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)

    def test_ellipsoid_fitted_to_the_mesh(self) -> None:
        obj = noisy_ellipsoid()
        mesh = mesh_of(obj)
        changed = agent.normals.from_proxy(obj)
        self.assertEqual(changed, len(mesh.loops))
        self.assertTrue(mesh.has_custom_normals)
        error = angles(corner_normals(mesh), ellipsoid_normal(corner_positions(mesh)))
        self.assertLess(float(error.max()), 1.0)

    def test_ellipsoid_fitted_to_a_face_shell(self) -> None:
        # A face is a shell: an ellipsoid fitted to its bounding box sits in the shell and turns
        # the face's sides backward (39% of its corners on this head). The fitted centre lies
        # behind the face, so every face corner still faces forward (-Y).
        head = agent.retopo.anime_head(name="Head", subdivisions=1)
        mesh = mesh_of(head)
        # Read before: once custom normals are set, vertex_normals reports them.
        surface = np.zeros(len(mesh.vertices) * 3)
        mesh.vertex_normals.foreach_get("vector", surface)
        changed = agent.normals.from_proxy(head, mask_group="face")
        verts = np.zeros(len(mesh.loops), dtype=np.int32)
        mesh.loops.foreach_get("vertex_index", verts)
        face = head.vertex_groups["face"].index
        in_face = np.array([any(g.group == face and g.weight > 0.0 for g in v.groups) for v in mesh.vertices])
        corners = in_face[verts]
        self.assertEqual(changed, int(corners.sum()))
        after = corner_normals(mesh)
        self.assertEqual(int((after[corners, 1] >= 0.0).sum()), 0)
        # And it follows the face's own shape, only smoother (24 degrees off with radii from
        # the face's bounding box, which is far too shallow).
        self.assertLess(float(angles(after[corners], surface.reshape(-1, 3)[verts][corners]).mean()), 15.0)

    def test_ellipsoid_fitted_to_part_of_it(self) -> None:
        # The top half alone fixes the whole ellipsoid (its bounding box is half as tall).
        obj = noisy_ellipsoid()
        mesh = mesh_of(obj)
        top = obj.vertex_groups.new(name="top")
        top.add([v.index for v in mesh.vertices if v.co.z > 0.0], 1.0, 'REPLACE')
        # A stray loose vertex in the group, far off: it has no surface, so it must not count.
        mesh.vertices.add(1)
        mesh.vertices[-1].co = (0.0, 0.0, 6.0)
        mesh.update()
        top.add([len(mesh.vertices) - 1], 1.0, 'REPLACE')
        _ = agent.normals.from_proxy(obj, mask_group="top")
        co = corner_positions(mesh)
        upper = co[:, 2] > 0.0
        self.assertLess(float(angles(corner_normals(mesh)[upper], ellipsoid_normal(co)[upper]).max()), 1.0)

    def test_given_ellipsoid_and_strength(self) -> None:
        obj = noisy_ellipsoid()
        mesh = mesh_of(obj)
        before = corner_normals(mesh)
        _ = agent.normals.from_proxy(obj, center=(0.0, 0.0, 0.0), radii=tuple(RADII), strength=0.5)
        target = ellipsoid_normal(corner_positions(mesh))
        # Half way along the arc from the flat normals to the ellipsoid's.
        np.testing.assert_allclose(angles(corner_normals(mesh), before), 0.5 * angles(target, before), atol=STORED)

    def test_weight_zero_region_is_unchanged(self) -> None:
        obj = noisy_ellipsoid()
        mesh = mesh_of(obj)
        top = [v.index for v in mesh.vertices if v.co.z > 0.0]
        group = obj.vertex_groups.new(name="top")
        group.add(top, 1.0, 'REPLACE')
        before = corner_normals(mesh)
        verts = np.zeros(len(mesh.loops), dtype=np.int32)
        mesh.loops.foreach_get("vertex_index", verts)
        masked = np.isin(verts, top)
        # Left alone, the proxy would be fitted to the masked top half: give the whole one.
        changed = agent.normals.from_proxy(obj, mask_group="top", center=(0.0, 0.0, 0.0), radii=tuple(RADII))
        self.assertEqual(changed, int(masked.sum()))
        after = corner_normals(mesh)
        self.assertLess(float(angles(after[~masked], before[~masked]).max()), 0.05)
        self.assertLess(float(angles(after[masked], ellipsoid_normal(corner_positions(mesh))[masked]).max()), 1.0)

    def test_sphere_and_object_proxies(self) -> None:
        bpy.ops.mesh.primitive_cube_add(size=2.0)
        cube = bpy.context.active_object
        assert cube is not None
        _ = agent.normals.from_proxy(cube, "SPHERE")
        radial = corner_positions(mesh_of(cube))
        self.assertLess(float(angles(corner_normals(mesh_of(cube)), radial).max()), STORED)
        # A proxy object: the nearest point's normal of a big sphere around the cube.
        bpy.ops.mesh.primitive_uv_sphere_add(segments=64, ring_count=32, radius=3.0, location=(0.0, 0.0, 0.0))
        sphere = bpy.context.active_object
        assert sphere is not None
        bpy.ops.object.shade_smooth()
        bpy.ops.mesh.primitive_cube_add(size=2.0, location=(5.0, 0.0, 0.0))
        moved = bpy.context.active_object
        assert moved is not None
        sphere.location = (5.0, 0.0, 0.0)
        bpy.context.view_layer.update()
        _ = agent.normals.from_proxy(moved, "OBJECT", proxy_object=sphere)
        self.assertLess(float(angles(corner_normals(mesh_of(moved)), corner_positions(mesh_of(moved))).max()), 2.0)

    def test_object_proxy_in_transformed_spaces(self) -> None:
        # A rotated, unevenly scaled sphere under a rotated, unevenly scaled flat plane: every
        # corner takes the plane's world normal, carried into the sphere's object space.
        bpy.ops.mesh.primitive_uv_sphere_add(segments=16, ring_count=8, radius=0.5, location=(0.3, -0.2, 0.1),
                                             rotation=(0.5, 0.0, 0.8))
        obj = bpy.context.active_object
        assert obj is not None
        obj.scale = (1.0, 2.0, 0.5)  # the operator's scale= would go into the mesh, not the object
        bpy.ops.object.shade_smooth()
        bpy.ops.mesh.primitive_plane_add(size=10.0, location=(0.0, 0.0, 3.0), rotation=(0.35, -0.6, 0.2))
        plane = bpy.context.active_object
        assert plane is not None
        plane.scale = (3.0, 0.5, 1.0)
        # Tilt the plane inside its mesh, so its normal is off the scale axes (where M and its
        # inverse transpose would agree).
        tilt = Matrix.Rotation(0.8, 4, 'X')
        mesh_of(plane).transform(tilt)
        bpy.context.view_layer.update()
        changed = agent.normals.from_proxy(obj, "OBJECT", proxy_object=plane)
        self.assertEqual(changed, len(mesh_of(obj).loops))
        plane_m = np.array(plane.matrix_world)[:3, :3]
        world = np.linalg.inv(plane_m).T @ (np.array(tilt)[:3, :3] @ np.array([0.0, 0.0, 1.0]))
        expected = np.array(obj.matrix_world)[:3, :3].T @ world
        error = angles(corner_normals(mesh_of(obj)), np.tile(expected, (len(mesh_of(obj).loops), 1)))
        self.assertLess(float(error.max()), STORED)

    def test_object_proxy_keeps_flat_shading(self) -> None:
        # Near the middle of the +X face of a flat cube, the proxy normal is the face's, not the
        # smooth corner normals interpolated (up to 11 degrees off here).
        bpy.ops.mesh.primitive_cube_add(size=2.0)
        cube = bpy.context.active_object
        assert cube is not None
        bpy.ops.mesh.primitive_uv_sphere_add(segments=16, ring_count=8, radius=0.2, location=(0.7, 0.0, 0.0))
        ball = bpy.context.active_object
        assert ball is not None
        bpy.ops.object.shade_smooth()
        bpy.context.view_layer.update()
        _ = agent.normals.from_proxy(ball, "OBJECT", proxy_object=cube)
        normals = corner_normals(mesh_of(ball))
        self.assertLess(float(angles(normals, np.tile([1.0, 0.0, 0.0], (len(normals), 1))).max()), STORED)

    def test_cylinder_proxy(self) -> None:
        # A bumpy open tube, turned and moved off the origin: CYLINDER points every corner straight
        # away from the axis it fits (the direction the normals are most square to), or from the
        # axis given.
        bpy.ops.mesh.primitive_cylinder_add(vertices=48, radius=0.5, depth=3.0, end_fill_type='NOTHING')
        obj = bpy.context.active_object
        assert obj is not None
        mesh = mesh_of(obj)
        co = np.zeros(len(mesh.vertices) * 3)
        mesh.vertices.foreach_get("co", co)
        co = co.reshape(-1, 3)
        co[:, :2] *= (1.0 + np.random.default_rng(3).uniform(-0.004, 0.004, len(co)))[:, None]
        mesh.vertices.foreach_set("co", co.reshape(-1))
        turn = Matrix.Rotation(0.6, 4, 'X') @ Matrix.Rotation(0.3, 4, 'Z')
        mesh.transform(Matrix.Translation((0.2, -0.1, 0.4)) @ turn)
        mesh.update()
        bpy.ops.object.shade_smooth()
        axis = np.array(turn.to_3x3() @ Vector((0.0, 0.0, 1.0)))
        centre = np.array([0.2, -0.1, 0.4])

        def radial(about: npt.NDArray[np.float64], along: npt.NDArray[np.float64]) -> Positions:
            p = corner_positions(mesh) - about
            return p - np.outer(p @ along, along)

        changed = agent.normals.from_proxy(obj, "CYLINDER")
        self.assertEqual(changed, len(mesh.loops))
        self.assertLess(float(angles(corner_normals(mesh), radial(centre, axis)).max()), 1.0)
        # A given axis and centre: the tube's own x axis through the origin.
        x_axis = np.array([1.0, 0.0, 0.0])
        _ = agent.normals.from_proxy(obj, "CYLINDER", center=(0.0, 0.0, 0.0), axis=(2.0, 0.0, 0.0))
        found = corner_normals(mesh)
        clear = np.linalg.norm(radial(np.zeros(3), x_axis), axis=1) > 0.05
        self.assertLess(float(angles(found[clear], radial(np.zeros(3), x_axis)[clear]).max()), STORED)
        for bad in ((0.0, 0.0, 0.0), (math.nan, 1.0, 0.0)):
            with self.assertRaises(ValueError) as caught:
                _ = agent.normals.from_proxy(obj, "CYLINDER", axis=bad)
            self.assertIn("axis", str(caught.exception))
        with self.assertRaises(ValueError) as caught:  # an axis is the cylinder's alone
            _ = agent.normals.from_proxy(obj, "SPHERE", axis=(0.0, 0.0, 1.0))
        self.assertIn("axis", str(caught.exception))

    def test_starts_from_existing_custom_normals(self) -> None:
        obj = noisy_ellipsoid()
        mesh = mesh_of(obj)
        up = np.tile([0.0, 0.0, 1.0], (len(mesh.loops), 1))
        mesh.normals_split_custom_set(up.tolist())
        mesh.update()
        _ = agent.normals.from_proxy(obj, center=(0.0, 0.0, 0.0), radii=tuple(RADII), strength=0.5)
        target = ellipsoid_normal(corner_positions(mesh))
        arc = angles(target, up)
        clear = arc < 170.0  # nearly opposite normals have no well-defined arc
        np.testing.assert_allclose(angles(corner_normals(mesh), up)[clear], 0.5 * arc[clear], atol=STORED)
        # The default proxy is fitted to the surface, not to the custom normals already there.
        _ = agent.normals.from_proxy(obj)
        self.assertLess(float(angles(corner_normals(mesh), target).max()), 1.0)

    def test_bad_input(self) -> None:
        obj = noisy_ellipsoid()
        with self.assertRaises(ValueError):
            _ = agent.normals.from_proxy(obj, "CONE")
        with self.assertRaises(ValueError):
            _ = agent.normals.from_proxy(obj, "OBJECT")  # no proxy_object
        with self.assertRaises(ValueError):
            _ = agent.normals.from_proxy(obj, mask_group="missing")
        with self.assertRaises(ValueError):
            _ = agent.normals.from_proxy(obj, radii=(1.0, 0.0, 1.0))
        with self.assertRaises(ValueError):
            _ = agent.normals.from_proxy(obj, strength=1.5)
        bpy.ops.mesh.primitive_grid_add(x_subdivisions=4, y_subdivisions=4, size=2.0)
        flat = bpy.context.active_object
        assert flat is not None
        with self.assertRaises(ValueError):  # parallel normals point to no centre
            _ = agent.normals.from_proxy(flat)
        with self.assertRaises(TypeError):
            _ = agent.normals.from_proxy(bpy.data.objects.new("Empty", None))
        self.assertFalse(mesh_of(obj).has_custom_normals)


class TransferTest(unittest.TestCase):
    @override
    def setUp(self) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)

    def test_transfer_from_a_smooth_source(self) -> None:
        target = noisy_ellipsoid()
        bpy.ops.mesh.primitive_uv_sphere_add(segments=96, ring_count=48, radius=1.0)
        source = bpy.context.active_object
        assert source is not None
        source.scale = tuple(RADII)
        bpy.ops.object.shade_smooth()
        bpy.context.view_layer.update()
        group = target.vertex_groups.new(name="front")
        front = [v.index for v in mesh_of(target).vertices if v.co.y < 0.0]
        group.add(front, 1.0, 'REPLACE')
        mesh = mesh_of(target)
        before = corner_normals(mesh)
        agent.normals.transfer(source, target, mask_group="front")
        after = corner_normals(mesh)
        verts = np.zeros(len(mesh.loops), dtype=np.int32)
        mesh.loops.foreach_get("vertex_index", verts)
        masked = np.isin(verts, front)
        self.assertLess(float(angles(after[masked], ellipsoid_normal(corner_positions(mesh))[masked]).max()), 3.0)
        self.assertLess(float(angles(after[~masked], before[~masked]).max()), 0.05)
        self.assertEqual(len(target.modifiers), 0)
        self.assertEqual(len(bpy.data.objects), 2)

    def test_transfer_into_a_transformed_posed_target(self) -> None:
        # The target is rotated and unevenly scaled, and a shape key bends it out of shape; the
        # source is the same ellipsoid placed in the target's space. Normals come from the rest
        # shape, in the target's object space.
        target = noisy_ellipsoid()
        target.location = (2.0, -1.0, 0.5)
        target.rotation_euler = (0.3, 0.2, 0.9)
        target.scale = (1.0, 0.6, 1.4)
        mesh = mesh_of(target)
        _ = target.shape_key_add(name="Basis", from_mix=False)
        posed = target.shape_key_add(name="squash", from_mix=False)
        co = np.zeros(len(mesh.vertices) * 3)
        mesh.vertices.foreach_get("co", co)
        squashed = co.reshape(-1, 3) * np.array([1.6, 1.0, 0.4])
        posed.data.foreach_set("co", squashed.reshape(-1))
        posed.value = 1.0
        bpy.ops.mesh.primitive_uv_sphere_add(segments=96, ring_count=48, radius=1.0)
        source = bpy.context.active_object
        assert source is not None
        bpy.ops.object.shade_smooth()
        bpy.context.view_layer.update()
        source.matrix_world = target.matrix_world @ Matrix.Diagonal((*RADII.tolist(), 1.0))
        bpy.context.view_layer.update()
        agent.normals.transfer(source, target)
        error = angles(corner_normals(mesh), ellipsoid_normal(corner_positions(mesh)))
        self.assertLess(float(error.max()), 3.0)
        self.assertEqual(posed.value, 1.0)


class OutlineNormalsTest(unittest.TestCase):
    @override
    def setUp(self) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)

    def test_object_encoding_shares_normals_across_split_vertices(self) -> None:
        cube = split_cube()
        name = agent.normals.smooth_normals_to_attribute(cube, encoding="OBJECT")
        self.assertEqual(name, "OutlineNormal")
        mesh = mesh_of(cube)
        colors = color_attribute(mesh, name)
        self.assertEqual(mesh.attributes[name].domain, 'CORNER')
        decoded = colors[:, :3] * 2.0 - 1.0
        expected = np.sign(corner_positions(mesh)) / math.sqrt(3.0)
        np.testing.assert_allclose(decoded, expected, atol=1e-5)
        np.testing.assert_allclose(colors[:, 3], 1.0)
        # Shader data, not a vertex colour: the mesh's active and render colour stay unset.
        self.assertEqual(mesh.color_attributes.active_color_name, "")
        self.assertEqual(mesh.color_attributes.default_color_name, "")

    def test_normals_are_angle_weighted(self) -> None:
        # Poking the top face puts it into every top corner twice (two triangles of 45 degrees):
        # counted per face it would tilt those corners up; weighted by angle it must not.
        cube = split_cube()
        mesh = mesh_of(cube)
        bm = bmesh.new()
        bm.from_mesh(mesh)
        top = [f for f in bm.faces if f.normal.z > 0.5]
        _ = bmesh.ops.poke(bm, faces=top)
        bm.to_mesh(mesh)
        bm.free()
        name = agent.normals.smooth_normals_to_attribute(cube, encoding="OBJECT")
        decoded = color_attribute(mesh, name)[:, :3] * 2.0 - 1.0
        co = corner_positions(mesh)
        corners = np.all(np.abs(np.abs(co) - 1.0) < 1e-6, axis=1)
        self.assertEqual(int(corners.sum()), 6 * 4 + 4)  # five quads and the poked face's 8 corners
        np.testing.assert_allclose(decoded[corners], np.sign(co[corners]) / math.sqrt(3.0), atol=1e-5)

    def test_tangent_encoding_decodes_with_the_mesh_tangents(self) -> None:
        bpy.ops.mesh.primitive_uv_sphere_add(segments=24, ring_count=12, radius=1.0)
        obj = bpy.context.active_object
        assert obj is not None
        bpy.ops.object.shade_flat()
        mesh = mesh_of(obj)
        name = agent.normals.smooth_normals_to_attribute(obj)  # TANGENT into a colour
        encoded = color_attribute(mesh, name)[:, :3] * 2.0 - 1.0
        smooth = agent.normals.smooth_normals_to_attribute(obj, name="Smooth", encoding="OBJECT")
        expected = color_attribute(mesh, smooth)[:, :3] * 2.0 - 1.0
        mesh.calc_tangents(uvmap="UVMap")
        count = len(mesh.loops)
        tangent, bitangent, normal = (np.zeros(count * 3) for _ in range(3))
        mesh.loops.foreach_get("tangent", tangent)
        mesh.loops.foreach_get("bitangent", bitangent)
        mesh.loops.foreach_get("normal", normal)
        basis = np.stack([tangent.reshape(-1, 3), bitangent.reshape(-1, 3), normal.reshape(-1, 3)], axis=1)
        decoded = np.einsum("ci,cij->cj", encoded, basis)
        np.testing.assert_allclose(decoded, expected, atol=1e-3)

    def test_uv_target_and_unreal_flip(self) -> None:
        cube = split_cube()
        mesh = mesh_of(cube)
        second = mesh.uv_layers.new(name="Second")
        assert second is not None
        mesh.uv_layers.active = second  # active "Second", render "UVMap"
        name = agent.normals.smooth_normals_to_attribute(cube, encoding="OBJECT", target="UV", for_unreal=False)
        self.assertEqual(name, "OutlineNormal_XY")
        expected = np.sign(corner_positions(mesh)) / math.sqrt(3.0)
        np.testing.assert_allclose(uv_values(mesh, "OutlineNormal_XY"), expected[:, :2], atol=1e-5)
        np.testing.assert_allclose(uv_values(mesh, "OutlineNormal_Z")[:, 0], expected[:, 2], atol=1e-5)
        _ = agent.normals.smooth_normals_to_attribute(cube, encoding="OBJECT", target="UV")  # for Unreal
        np.testing.assert_allclose(uv_values(mesh, "OutlineNormal_XY")[:, 1], 1.0 - expected[:, 1], atol=1e-5)
        self.assertEqual(len(mesh.uv_layers), 4)  # UVMap, Second and the two, rewritten in place
        active = mesh.uv_layers.active
        assert active is not None
        self.assertEqual(active.name, "Second")
        self.assertEqual([uv.name for uv in mesh.uv_layers if uv.active_render], ["UVMap"])

    def test_rerun_keeps_the_alpha_channel(self) -> None:
        cube = split_cube()
        name = agent.normals.smooth_normals_to_attribute(cube, encoding="OBJECT")
        agent.normals.paint_attribute(cube, name, {}, default=0.25)
        _ = agent.normals.smooth_normals_to_attribute(cube, encoding="OBJECT")
        np.testing.assert_allclose(color_attribute(mesh_of(cube), name)[:, 3], 0.25)

    def test_bad_input(self) -> None:
        cube = split_cube()
        with self.assertRaises(ValueError):
            _ = agent.normals.smooth_normals_to_attribute(cube, encoding="WORLD")
        with self.assertRaises(ValueError):
            _ = agent.normals.smooth_normals_to_attribute(cube, target="TEXTURE")
        with self.assertRaises(ValueError):
            _ = agent.normals.smooth_normals_to_attribute(cube, uv_map="missing")
        mesh = mesh_of(cube)
        for i in range(6):
            _ = mesh.uv_layers.new(name=f"Extra{i}")
        with self.assertRaises(ValueError):  # 7 maps: no room for two more
            _ = agent.normals.smooth_normals_to_attribute(cube, encoding="OBJECT", target="UV")
        self.assertEqual(len(mesh.uv_layers), 7)


class PaintAttributeTest(unittest.TestCase):
    @override
    def setUp(self) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)

    def test_groups_paint_a_channel(self) -> None:
        bpy.ops.mesh.primitive_grid_add(x_subdivisions=4, y_subdivisions=1, size=4.0)
        grid = bpy.context.active_object
        assert grid is not None
        mesh = mesh_of(grid)
        xs = [v.co.x for v in mesh.vertices]
        left = grid.vertex_groups.new(name="left")
        right = grid.vertex_groups.new(name="right")
        for v in mesh.vertices:
            if v.co.x < -0.5:
                left.add([v.index], 1.0, 'REPLACE')
            if v.co.x > 0.5:
                right.add([v.index], 0.5, 'REPLACE')
            if abs(v.co.x + 1.0) < 0.1:  # in both groups: the higher weight wins
                right.add([v.index], 0.2, 'REPLACE')
        agent.normals.paint_attribute(grid, "Mask", {"left": 0.0, "right": 0.6}, channel="G", default=1.0)
        colors = color_attribute(mesh, "Mask")
        verts = np.zeros(len(mesh.loops), dtype=np.int32)
        mesh.loops.foreach_get("vertex_index", verts)
        x = np.array(xs)[verts]
        np.testing.assert_allclose(colors[x < -0.5, 1], 0.0)
        np.testing.assert_allclose(colors[x > 0.5, 1], 1.0 + 0.5 * (0.6 - 1.0))  # half way at weight 0.5
        np.testing.assert_allclose(colors[np.abs(x) < 0.5, 1], 1.0)
        np.testing.assert_allclose(colors[:, 0], 0.0)  # other channels untouched (new attribute: 0)
        with self.assertRaises(ValueError):
            agent.normals.paint_attribute(grid, "Mask", {"missing": 1.0})
        with self.assertRaises(ValueError):
            agent.normals.paint_attribute(grid, "Mask", {"left": 1.0}, channel="Q")


if __name__ == "__main__":
    unittest.main()
