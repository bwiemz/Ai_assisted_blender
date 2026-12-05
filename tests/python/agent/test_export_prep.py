# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""Game export preparation: ``agent.export`` checks and fixes, LODs, collision, sockets; ``_agent.voxelize``."""

import math
import unittest
from collections.abc import Callable
from itertools import pairwise
from typing import override

import _agent
import bmesh
import bpy
import numpy as np
from agent import export
from mathutils import Matrix, Vector


def link(obj: bpy.types.Object) -> bpy.types.Object:
    bpy.context.scene.collection.objects.link(obj)
    return obj


def mesh_of(obj: bpy.types.Object) -> bpy.types.Mesh:
    data = obj.data
    assert isinstance(data, bpy.types.Mesh)
    return data


def bones_of(obj: bpy.types.Object) -> bpy.types.ArmatureBones:
    data = obj.data
    assert isinstance(data, bpy.types.Armature)
    return data.bones


def mesh_object(name: str, build: Callable[[bmesh.types.BMesh], object]) -> bpy.types.Object:
    mesh = bpy.data.meshes.new(name)
    bm = bmesh.new()
    build(bm)
    bm.to_mesh(mesh)
    bm.free()
    return link(bpy.data.objects.new(name, mesh))


def l_shape(bm: bmesh.types.BMesh) -> None:
    """An L: three 1 m squares (two along X, one up Y from the corner), 0.5 m thick, edges cut in four."""
    outline = [(0, 0), (2, 0), (2, 1), (1, 1), (1, 2), (0, 2)]
    verts = [bm.verts.new((x, y, 0.0)) for x, y in outline]
    face = bm.faces.new(verts)
    extruded = bmesh.ops.extrude_face_region(bm, geom=[face])
    top = [g for g in extruded["geom"] if isinstance(g, bmesh.types.BMVert)]
    bmesh.ops.translate(bm, verts=top, vec=(0.0, 0.0, 0.5))
    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    _ = bmesh.ops.subdivide_edges(bm, edges=list(bm.edges), cuts=3, use_grid_fill=True)


def positions(obj: bpy.types.Object) -> np.ndarray:
    mesh = obj.data
    assert isinstance(mesh, bpy.types.Mesh)
    co = np.zeros(len(mesh.vertices) * 3)
    mesh.vertices.foreach_get("co", co)
    return co.reshape(-1, 3)


def planes(obj: bpy.types.Object) -> list[tuple[np.ndarray, float]]:
    """Each face's outward normal and offset (n . p <= d inside), object space."""
    mesh = obj.data
    assert isinstance(mesh, bpy.types.Mesh)
    out: list[tuple[np.ndarray, float]] = []
    for polygon in mesh.polygons:
        n = np.array(polygon.normal[:])
        out.append((n, float(n @ np.array(mesh.vertices[mesh.loops[polygon.loop_start].vertex_index].co[:]))))
    return out


def inside(point: np.ndarray, hull: list[tuple[np.ndarray, float]], tolerance: float) -> bool:
    return all(float(n @ point) <= d + tolerance for n, d in hull)


class ExportPrepTest(unittest.TestCase):
    @override
    def setUp(self) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)

    def _rig(self) -> tuple[bpy.types.Object, bpy.types.Object]:
        """A rig (off the origin, two roots, an end bone) and a mesh it skins (mirrored, over-weighted)."""
        data = bpy.data.armatures.new("Rig")
        rig = link(bpy.data.objects.new("Rig", data))
        bpy.context.view_layer.objects.active = rig
        _ = bpy.ops.object.mode_set(mode='EDIT')
        root = data.edit_bones.new("Root")
        root.head, root.tail = (0, 0, 0), (0, 0, 0.2)
        spine = data.edit_bones.new("Spine")
        spine.head, spine.tail, spine.parent = (0, 0, 0.2), (0, 0, 1), root
        for k in range(6):
            bone = data.edit_bones.new(f"B{k + 1}")
            bone.head, bone.tail, bone.parent = (0.1 * k, 0, 1), (0.1 * k, 0, 1.3), spine
        end = data.edit_bones.new("B1_end")
        end.head, end.tail, end.parent = (0, 0, 1.3), (0, 0, 1.4), data.edit_bones["B1"]
        prop = data.edit_bones.new("Prop")
        prop.head, prop.tail = (1, 0, 0), (1, 0, 0.2)
        _ = bpy.ops.object.mode_set(mode='OBJECT')
        rig.location = (1.0, 0.0, 0.0)
        body = mesh_object("Body", lambda bm: bmesh.ops.create_grid(bm, x_segments=3, y_segments=3, size=1.0))
        groups = [body.vertex_groups.new(name=f"B{k + 1}") for k in range(6)]
        for weight, group in zip((0.3, 0.25, 0.2, 0.1, 0.1, 0.05), groups, strict=True):
            group.add([0], weight, 'REPLACE')
        count = len(mesh_of(body).vertices)
        groups[0].add(list(range(1, count - 1)), 1.0, 'REPLACE')  # the last vertex: no weight
        modifier = body.modifiers.new("Armature", 'ARMATURE')
        assert isinstance(modifier, bpy.types.ArmatureModifier)
        modifier.object = rig
        body.scale = (-1.0, 1.0, 1.0)
        return rig, body

    def test_checks_find_and_fix(self) -> None:
        def crate_mesh(bm: bmesh.types.BMesh) -> None:
            _ = bmesh.ops.create_circle(bm, cap_ends=True, segments=8, radius=1.0)  # one 8-sided face

        crate = mesh_object("Crate", crate_mesh)
        crate.scale = (2.0, 2.0, 2.0)
        material = bpy.data.materials.new("Wood")
        material.use_nodes = True
        tree = material.node_tree
        assert tree is not None
        texture = tree.nodes.new("ShaderNodeTexImage")
        assert isinstance(texture, bpy.types.ShaderNodeTexImage)
        texture.image = bpy.data.images.new("wood", 300, 200)
        mesh_of(crate).materials.append(material)
        rig, body = self._rig()
        objects = [crate, rig, body]
        bpy.context.view_layer.update()

        def codes(issues: list[export.Issue], name: str) -> set[str]:
            return {i.code for i in issues if i.object == name}

        ue = export.check(objects, target="UE5")
        self.assertEqual(codes(ue, "Crate"), {"SCALE_UNAPPLIED", "NGONS", "NO_UVS", "NAMING",
                                              "TEXTURE_NOT_POWER_OF_TWO"})
        self.assertEqual(len([i for i in ue if i.code == "NAMING" and i.object == "Crate"]), 3)  # mesh, material, image
        self.assertEqual(codes(ue, "Rig"), {"ARMATURE_NOT_AT_ORIGIN", "MULTIPLE_ROOT_BONES", "LEAF_BONES"})
        self.assertEqual(codes(ue, "Body"), {"SCALE_NEGATIVE", "NO_UVS", "UNWEIGHTED_VERTICES", "NAMING"})  # 6 <= 8
        unity = export.check(objects, target="unity")
        self.assertIn("TOO_MANY_INFLUENCES", codes(unity, "Body"))
        self.assertNotIn("NAMING", {i.code for i in unity})  # Unity has no prefixes to keep
        self.assertTrue(all(isinstance(i.as_dict()["message"], str) for i in unity))

        left = export.fix(unity)
        manual = {"NO_UVS", "ARMATURE_NOT_AT_ORIGIN", "MULTIPLE_ROOT_BONES", "UNWEIGHTED_VERTICES",
                  "TEXTURE_NOT_POWER_OF_TWO"}
        self.assertEqual({i.code for i in left}, manual)
        self.assertTrue(all(i.fix is None for i in left))
        # What was fixed: the scale applied (the vertices moved instead), the n-gon cut, the end
        # bone gone, at most 4 weights a vertex, summing to 1.
        self.assertAlmostEqual(crate.scale.x, 1.0)
        self.assertAlmostEqual(float(np.abs(positions(crate)).max()), 2.0, places=5)
        self.assertTrue(all(p.loop_total <= 4 for p in mesh_of(crate).polygons))
        self.assertNotIn("B1_end", bones_of(rig))
        self.assertIn("B1", bones_of(rig))
        weights = [g.weight for g in mesh_of(body).vertices[0].groups]
        self.assertEqual(len(weights), 4)
        self.assertAlmostEqual(sum(weights), 1.0, places=5)
        self.assertGreater(body.matrix_world.determinant(), 0.0)
        # Unreal's names.
        left = export.fix(export.check(objects, target="UE5"))
        self.assertEqual((crate.name, body.name), ("SM_Crate", "SK_Body"))
        self.assertIn("M_Wood", bpy.data.materials)
        self.assertIn("T_wood", bpy.data.images)
        self.assertNotIn("NAMING", {i.code for i in left})
        with self.assertRaises(ValueError):
            _ = export.check(objects, target="CRYENGINE")
        with self.assertRaises(TypeError):
            _ = export.check(["Crate"])  # pyright: ignore[reportArgumentType]

    def test_lods_decrease(self) -> None:
        _ = bpy.ops.mesh.primitive_uv_sphere_add(segments=32, ring_count=16, calc_uvs=True)
        sphere = bpy.context.active_object
        assert sphere is not None
        sphere.name = "Ball"
        sphere.location = (2.0, 0.0, 1.0)
        chain = export.make_lods(sphere)
        self.assertEqual([o.name for o in chain], ["Ball", "Ball_LOD1", "Ball_LOD2", "Ball_LOD3"])
        base = export.triangle_count(mesh_of(sphere))
        counts = [export.triangle_count(mesh_of(o)) for o in chain]
        self.assertTrue(all(b < a for a, b in pairwise(counts)), counts)
        for lod, ratio in zip(chain, (1.0, 0.5, 0.25, 0.125), strict=True):
            record = export.lod_record(lod)
            assert record is not None
            self.assertEqual(record["triangles"], export.triangle_count(mesh_of(lod)))
            self.assertLessEqual(record["triangles"], base * ratio * 1.1 + 2)
            self.assertGreaterEqual(record["triangles"], base * ratio * 0.5)
            self.assertAlmostEqual(record["screen_size"], math.sqrt(ratio))
            self.assertEqual(lod.matrix_world, sphere.matrix_world)
        # The UV seam stays put: every vertex of LOD0 on it is still a vertex of LOD1.
        mesh = sphere.data
        assert isinstance(mesh, bpy.types.Mesh)
        seam = {tuple(round(c, 5) for c in mesh.vertices[loop.vertex_index].co)
                for loop in mesh.loops if mesh.uv_layers.active.uv[loop.index].vector.x in (0.0, 1.0)}  # pyright: ignore[reportOptionalMemberAccess]
        self.assertGreater(len(seam), 10)
        lod1 = {tuple(round(c, 5) for c in v) for v in positions(chain[1]).tolist()}
        self.assertTrue(seam <= lod1, len(seam - lod1))
        self.assertEqual(export.lod_record(chain[1])["seams"], "kept")  # pyright: ignore[reportOptionalSubscript]
        # Again: the earlier levels are replaced, not added to.
        again = export.make_lods(sphere, ratios=(1.0, 0.3), screen_sizes=(1.0, 0.4))
        self.assertEqual(len(again), 2)
        self.assertEqual(sorted(o.name for o in bpy.data.objects), ["Ball", "Ball_LOD1"])
        self.assertAlmostEqual(export.lod_record(again[1])["screen_size"], 0.4)  # pyright: ignore[reportOptionalSubscript]
        for bad in ({"ratios": (1.0, 0.6, 0.7)}, {"ratios": (0.9, 0.5)}, {"ratios": (1.0, 0.5), "screen_sizes": (1.0,)},
                    {"ratios": "1,0.5"}):
            with self.subTest(bad=bad), self.assertRaises((ValueError, TypeError)):
                _ = export.make_lods(sphere, **bad)  # pyright: ignore[reportArgumentType]

    def test_voxelize(self) -> None:
        _ = bpy.ops.mesh.primitive_cube_add(size=2.0)
        cube = bpy.context.active_object
        assert cube is not None
        grid = _agent.voxelize(mesh_of(cube), Matrix.Identity(4), 16)
        self.assertEqual(tuple(grid["dims"]), (20, 20, 20))
        self.assertAlmostEqual(grid["cell"], 2.0 / 16, places=6)
        solid = np.frombuffer(grid["occupancy"], dtype=np.uint8).reshape(20, 20, 20)
        self.assertTrue(16**3 <= int(solid.sum()) <= 18**3)
        self.assertEqual(int(solid[10, 10, 10]), 1)
        self.assertEqual(int(solid[0, 0, 0]), 0)
        scaled = _agent.voxelize(mesh_of(cube), Matrix.Scale(2.0, 4), 16)
        self.assertAlmostEqual(scaled["cell"], 4.0 / 16, places=6)
        with self.assertRaises(ValueError):
            _ = _agent.voxelize(mesh_of(cube), Matrix.Identity(4), 2)

    def test_hulls_are_convex_and_cover(self) -> None:
        shape = mesh_object("L", l_shape)
        shape.matrix_world = Matrix.LocRotScale((3.0, 1.0, 0.0), Matrix.Rotation(0.5, 3, 'Z').to_quaternion(),
                                                (1.0, 1.5, 1.0))
        hulls = export.make_collision(shape, kind="CONVEX", max_hulls=8)
        self.assertGreaterEqual(len(hulls), 2)
        self.assertLessEqual(len(hulls), 8)
        self.assertEqual([h.name for h in hulls], [f"UCX_L_{k:02d}" for k in range(len(hulls))])
        vertices = positions(shape)
        covered = np.zeros(len(vertices), dtype=bool)
        volume = 0.0
        for hull in hulls:
            self.assertEqual(hull.matrix_world, shape.matrix_world)
            self.assertLessEqual(len(mesh_of(hull).vertices), 32)
            faces = planes(hull)
            for point in positions(hull):
                self.assertTrue(inside(point, faces, 1e-5), hull.name)  # convex: no vertex beyond a face
            covered |= np.array([inside(p, faces, 1e-4) for p in vertices])
            bm = bmesh.new()
            bm.from_mesh(mesh_of(hull))
            volume += bm.calc_volume()
            bm.free()
        self.assertGreaterEqual(float(covered.mean()), 0.97)
        self.assertTrue(1.5 * 0.97 < volume < 1.5 * 1.15, volume)  # the L's own volume, not a voxel coat
        # Again: replaced; with replace=False, added to.
        self.assertEqual(len(export.make_collision(shape)), len(hulls))
        self.assertEqual(len([o for o in bpy.data.objects if o.name.startswith("UCX_")]), len(hulls))

    def test_collision_leaves_out_toon_outline(self) -> None:
        """toon.setup's outline (a flipped copy pushed out along the normals) is not the surface:
        it grew the box and, inside out, hollowed the voxels the hulls come from (gap list 5's
        Phase B fix-pass review)."""
        from agent import toon
        shape = mesh_object("L", l_shape)
        _ = toon.setup(shape, outline_width=0.05)
        vertices = positions(shape)
        (box,) = export.make_collision(shape, kind="BOX")
        np.testing.assert_allclose(positions(box).min(axis=0), vertices.min(axis=0), atol=1e-6)
        np.testing.assert_allclose(positions(box).max(axis=0), vertices.max(axis=0), atol=1e-6)
        hulls = export.make_collision(shape, kind="CONVEX", max_hulls=8)
        volume = 0.0
        for hull in hulls:
            bm = bmesh.new()
            bm.from_mesh(mesh_of(hull))
            volume += bm.calc_volume()
            bm.free()
        self.assertTrue(1.5 * 0.97 < volume < 1.5 * 1.15, volume)
        self.assertTrue(shape.modifiers["AgentOutline"].show_viewport)

    def test_box_sphere_capsule_fit(self) -> None:
        _ = bpy.ops.mesh.primitive_cylinder_add(vertices=24, radius=0.5, depth=3.0, location=(1.0, 2.0, 0.0))
        rod = bpy.context.active_object
        assert rod is not None
        rod.name = "Rod"
        points = positions(rod)
        (box,) = export.make_collision(rod, kind="BOX")
        self.assertEqual(box.name, "UBX_Rod_00")
        box_points = positions(box)
        np.testing.assert_allclose(box_points.min(axis=0), points.min(axis=0), atol=1e-6)
        np.testing.assert_allclose(box_points.max(axis=0), points.max(axis=0), atol=1e-6)
        (ball,) = export.make_collision(rod, kind="SPHERE", replace=False)
        self.assertEqual(ball.name, "USP_Rod_00")
        centre = positions(ball).mean(axis=0)
        radius = float(np.linalg.norm(positions(ball) - centre, axis=1).max())
        self.assertAlmostEqual(radius, math.hypot(1.5, 0.5), places=4)
        self.assertLessEqual(float(np.linalg.norm(points - centre, axis=1).max()), radius + 1e-5)
        (capsule,) = export.make_collision(rod, kind="CAPSULE", replace=False)
        self.assertEqual(capsule.name, "UCP_Rod_00")
        cap = positions(capsule)
        cap_radius = float(np.linalg.norm(cap[:, :2], axis=1).max())
        self.assertAlmostEqual(cap_radius, 0.5, places=4)
        half = float(cap[:, 2].max()) - cap_radius  # the segment's end, along z
        for p in points:  # every vertex within the capsule
            nearest = np.array([0.0, 0.0, min(max(p[2], -half), half)])
            self.assertLessEqual(float(np.linalg.norm(p - nearest)), cap_radius + 1e-5)
        self.assertEqual(len(export.make_collision(rod, kind="BOX", replace=False)), 1)
        self.assertIn("UBX_Rod_01", bpy.data.objects)
        modifier = rod.modifiers.new("Armature", 'ARMATURE')
        assert modifier is not None
        with self.assertRaisesRegex(ValueError, "skinned"):
            _ = export.make_collision(rod)
        rod.modifiers.remove(modifier)
        for bad in ({"kind": "MESH"}, {"max_hulls": 0}, {"resolution": 4}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                _ = export.make_collision(rod, **bad)  # pyright: ignore[reportArgumentType]

    def test_socket_names(self) -> None:
        _ = bpy.ops.mesh.primitive_cube_add(size=1.0, location=(2.0, 0.0, 0.0))
        gun = bpy.context.active_object
        assert gun is not None
        gun.name = "Gun"
        gun.rotation_euler = (0.0, 0.0, math.pi / 2)
        socket = export.add_socket(gun, "Muzzle", location=(0.5, 0.0, 0.0))
        bpy.context.view_layer.update()
        self.assertEqual(socket.name, "SOCKET_Muzzle")
        self.assertEqual(socket.parent, gun)
        self.assertLess((socket.matrix_world.translation - gun.matrix_world @ Vector((0.5, 0.0, 0.0))).length, 1e-6)
        again = export.add_socket(gun, "Muzzle", location=(0.0, 0.0, 0.5))
        self.assertIs(again, socket)
        self.assertEqual(len([o for o in bpy.data.objects if o.name.startswith("SOCKET_")]), 1)
        rig, _ = self._rig()
        hand = export.add_socket(rig, "Hand", bone="B2", location=(0.0, 0.1, 0.0))
        bpy.context.view_layer.update()
        bone = bones_of(rig)["B2"]
        want = rig.matrix_world @ (bone.matrix_local @ Vector((0.0, 0.1, 0.0)))
        self.assertLess((hand.matrix_world.translation - want).length, 1e-5)
        self.assertEqual((hand.parent_type, hand.parent_bone), ('BONE', "B2"))
        _ = link(bpy.data.objects.new("SOCKET_Taken", None))
        for args, kwargs in ((("bad name",), {}), (("x" * 51,), {}), (("Taken",), {}),
                             (("Grip",), {"bone": "B2"}), (("Grip",), {"location": (1.0, 2.0)})):
            with self.subTest(args=args, kwargs=kwargs), self.assertRaises(ValueError):
                _ = export.add_socket(gun, *args, **kwargs)  # pyright: ignore[reportArgumentType]
        with self.assertRaises(ValueError):
            _ = export.add_socket(rig, "Grip", bone="Nope")


if __name__ == "__main__":
    unittest.main()
