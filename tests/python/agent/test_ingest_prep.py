# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""``agent.ingest`` preparation: import, clean, symmetry, normalize, symmetrize."""

import itertools
import math
import tempfile
import unittest
from pathlib import Path
from typing import override
from unittest import mock

import agent
import bmesh
import bpy
import ingest_fixtures as fx
import numpy as np
import numpy.typing as npt
from agent.ingest import prep
from mathutils import Matrix, Vector

Points = npt.NDArray[np.float64]


def mesh_of(obj: bpy.types.Object) -> bpy.types.Mesh:
    mesh = obj.data
    assert isinstance(mesh, bpy.types.Mesh)
    return mesh


def positions(obj: bpy.types.Object, world: bool = False) -> Points:
    mesh = mesh_of(obj)
    co = np.zeros(len(mesh.vertices) * 3, dtype=np.float64)
    mesh.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    if world:
        matrix = np.array(obj.matrix_world)
        co = co @ matrix[:3, :3].T + matrix[:3, 3]
    return co


def set_positions(obj: bpy.types.Object, co: Points) -> None:
    mesh_of(obj).vertices.foreach_set("co", co.astype(np.float32).ravel())
    mesh_of(obj).update()


def turn_between(before: Points, after: Points) -> Points:
    """The rotation taking ``before`` to ``after`` (same vertices, any scale and offset)."""
    a, b = before - before.mean(axis=0), after - after.mean(axis=0)
    u, _s, vt = np.linalg.svd(a.T @ b)
    flip = np.diag([1.0, 1.0, float(np.sign(np.linalg.det(vt.T @ u.T)))])
    return vt.T @ flip @ u.T


def degrees_between(a: npt.ArrayLike, b: npt.ArrayLike) -> float:
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    cosine = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
    return math.degrees(math.acos(max(-1.0, min(1.0, cosine))))


def axis_name(direction: npt.ArrayLike) -> str:
    vector = np.asarray(direction, dtype=np.float64)
    index = int(np.abs(vector).argmax())
    return ("+" if vector[index] > 0 else "-") + "XYZ"[index]


def axis_turns() -> list[Matrix]:
    """The 24 rotations taking axes to axes."""
    turns: list[Matrix] = []
    for order in itertools.permutations(range(3)):
        for signs in itertools.product((1.0, -1.0), repeat=3):
            matrix = np.zeros((3, 3))
            for row, (column, sign) in enumerate(zip(order, signs, strict=True)):
                matrix[row, column] = sign
            if np.linalg.det(matrix) > 0:
                turns.append(Matrix(matrix.tolist()).to_4x4())
    return turns


class IngestPrepTest(unittest.TestCase):
    folder: Path = Path()

    @override
    def setUp(self) -> None:
        _ = bpy.ops.wm.read_factory_settings(use_empty=True)
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def test_normalize_recovers_orientation(self) -> None:
        rng = np.random.default_rng(7)
        others = axis_turns()
        turns = [Matrix.Rotation(math.pi, 4, "X"), Matrix.Rotation(math.pi / 2, 4, "X")]
        turns += [others[int(i)] for i in rng.choice(len(others), 3, replace=False)]
        for turn, scale in zip(turns, (0.01, 0.1, 1.0, 10.0, 100.0), strict=True):
            with self.subTest(turn=np.array(turn.to_3x3()).round().astype(int).tolist(), scale=scale):
                _ = bpy.ops.wm.read_factory_settings(use_empty=True)
                obj = fx.humanoid()
                original = positions(obj)
                mesh_of(obj).transform(turn)
                obj.scale = (scale, scale, scale)
                obj.location = (1.0, -2.0, 3.0)
                bpy.context.view_layer.update()
                report = agent.ingest.normalize(obj, height=1.7)
                self.assertNotIn("warning", report)
                self.assertGreaterEqual(report["confidence"], 0.6)
                self.assertEqual(report["up_from"], axis_name(np.array(turn.to_3x3()) @ (0.0, 0.0, 1.0)))
                self.assertEqual(report["forward_from"], axis_name(np.array(turn.to_3x3()) @ (0.0, -1.0, 0.0)))
                final = positions(obj)
                rotation = turn_between(original, final)
                self.assertLess(degrees_between(rotation @ (0.0, 0.0, 1.0), (0.0, 0.0, 1.0)), 5.0)
                self.assertLess(degrees_between(rotation @ (0.0, -1.0, 0.0), (0.0, -1.0, 0.0)), 10.0)
                self.assertAlmostEqual(float(np.ptp(final[:, 2])), 1.7, delta=1e-6)
                self.assertAlmostEqual(float(final[:, 2].min()), 0.0, delta=1e-6)
                self.assertAlmostEqual(report["height_m"], 1.7, delta=1e-6)
                self.assertEqual(obj.matrix_world, Matrix.Identity(4))

    def test_normalize_warns_when_unsure(self) -> None:
        report = agent.ingest.normalize(fx.blob())
        self.assertLess(report["confidence"], 0.6)
        self.assertRegex(report["warning"], r"(up|forward)='[+-][XYZ]'")

    def test_normalize_prop_turns_given_up_only(self) -> None:
        _ = bpy.ops.mesh.primitive_cone_add(depth=2.0, location=(0.0, 0.0, 0.0))
        cone = bpy.context.active_object
        assert cone is not None
        mesh_of(cone).transform(Matrix.Rotation(-math.pi / 2, 4, "X"))  # tip to +Y
        report = agent.ingest.normalize(cone, kind="PROP", up="+Y")
        self.assertEqual((report["up_from"], report["forward_from"]), ("+Y", "+Z"))
        self.assertEqual(report["scale"], 1.0)
        final = positions(cone)
        tip = final[final[:, 2].argmax()]
        self.assertAlmostEqual(float(tip[2]), 2.0, places=5)
        np.testing.assert_allclose(tip[:2], 0.0, atol=1e-5)
        self.assertAlmostEqual(float(final[:, 2].min()), 0.0, delta=1e-6)
        kept = agent.ingest.normalize(cone, kind="PROP")
        self.assertEqual((kept["up_from"], kept["forward_from"]), ("+Z", "-Y"))
        np.testing.assert_allclose(positions(cone), final, atol=1e-6)

    def test_symmetry_detects_plane(self) -> None:
        upright = agent.ingest.symmetry(fx.humanoid(name="Upright"))
        self.assertEqual(upright["axis"], "X")
        turned = fx.humanoid(name="Turned")
        turned.rotation_euler = (0.0, 0.0, math.radians(30.0))
        bpy.context.view_layer.update()
        report = agent.ingest.symmetry(turned)
        expected = Matrix.Rotation(math.radians(30.0), 3, "Z") @ Vector((1.0, 0.0, 0.0))
        self.assertLess(min(degrees_between(report["plane_normal"], expected[:]),
                            degrees_between(report["plane_normal"], (-expected)[:])), 2.0)
        self.assertGreaterEqual(report["score"], 0.95)
        self.assertIsNone(report["axis"])
        self.assertAlmostEqual(float(np.asarray(report["plane_point"]) @ np.asarray(expected[:])), 0.0, delta=0.01)
        self.assertLess(agent.ingest.symmetry(fx.blob())["score"], 0.6)

    def test_clean_messy_inputs(self) -> None:
        bm = bmesh.new()
        _ = bmesh.ops.create_uvsphere(bm, u_segments=16, v_segments=8, radius=1.0)
        intact = bm.calc_volume(signed=True)
        bm.free()
        for scale, distance in ((1.0, 1e-5), (100.0, 1e-3)):
            with self.subTest(scale=scale):
                messy = fx.messy_sphere(f"Messy{scale:g}")
                messy.obj.scale = (scale, scale, scale)
                bpy.context.view_layer.update()
                report = agent.ingest.clean(messy.obj, merge_distance=distance)
                self.assertEqual({key: report[key] for key in messy.expected}, messy.expected)
                volume = fx.signed_volume(messy.obj)
                self.assertGreater(volume, 0.97 * intact)
                self.assertLessEqual(volume, intact + 1e-6)
                health = agent.health.report(messy.obj, self_intersections=False, check_uv=False)
                self.assertEqual((health["non_manifold_edges"], health["boundary_edges"], health["loose_verts"]),
                                 (0, 0, 0))

    def test_clean_pulls_surfaces_apart(self) -> None:
        """Surfaces grown together along an edge, as a generator makes them, are parted; nothing moves or opens."""
        bm = bmesh.new()
        for x in (0.0, 1.0):
            _ = bmesh.ops.create_cube(bm, size=1.0, matrix=Matrix.Translation((x, x, 0.0)))
        _ = bmesh.ops.remove_doubles(bm, verts=bm.verts[:], dist=1e-5)
        mesh = bpy.data.meshes.new("Blocks")
        bm.to_mesh(mesh)
        bm.free()
        obj = bpy.data.objects.new("Blocks", mesh)
        bpy.context.scene.collection.objects.link(obj)
        self.assertEqual(agent.health.report(obj, check_uv=False)["non_manifold_edges"], 1)
        report = agent.ingest.clean(obj)
        self.assertEqual(report["pulled_apart"], 1)
        health = agent.health.report(obj, check_uv=False)
        self.assertEqual((health["non_manifold_edges"], health["boundary_edges"]), (0, 0))
        self.assertAlmostEqual(fx.signed_volume(obj), 2.0, places=5)

    def test_upright(self) -> None:
        """A house pictured from above leans to its front; a ball has no way up to tell."""
        def house(lean: float, yaw: float) -> bpy.types.Object:
            bm = bmesh.new()
            _ = bmesh.ops.create_cube(bm, size=1.0, matrix=Matrix.Diagonal((3.0, 2.0, 2.0, 1.0)))
            top = [face for face in bm.faces if face.normal.z > 0.9]
            ridge = bmesh.ops.extrude_face_region(bm, geom=[*top])["geom"]
            for vert in ridge:
                if isinstance(vert, bmesh.types.BMVert):
                    vert.co = (vert.co.x, 0.1 * vert.co.y, 2.2)
            bm.transform(Matrix.Rotation(math.radians(lean), 4, 'X') @ Matrix.Rotation(math.radians(yaw), 4, 'Z'))
            mesh = bpy.data.meshes.new("House")
            bm.to_mesh(mesh)
            bm.free()
            obj = bpy.data.objects.new("House", mesh)
            bpy.context.scene.collection.objects.link(obj)
            return obj

        for lean, yaw in ((0.0, 30.0), (20.0, 0.0), (35.0, 30.0), (50.0, 200.0)):
            with self.subTest(lean=lean, yaw=yaw):
                obj = house(lean, yaw)
                obj.location, obj.scale = (1.0, 2.0, 3.0), (2.0, 2.0, 2.0)
                bpy.context.view_layer.update()
                told = agent.ingest.upright(obj)
                self.assertAlmostEqual(told["turned"], lean, delta=0.3)
                self.assertAlmostEqual(np.ptp(positions(obj, world=True)[:, 2]), 2.0 * 3.2, delta=0.06)
        _ = bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=4)
        ball = bpy.context.active_object
        assert ball is not None
        self.assertEqual(agent.ingest.upright(ball)["turned"], 0.0)
        self.assertEqual(agent.ingest.upright(fx.humanoid(texture=False))["turned"], 0.0)
        with self.assertRaisesRegex(ValueError, "most"):
            _ = agent.ingest.upright(ball, most=90.0)

    def test_clean_leaves_a_clean_mesh_alone(self) -> None:
        # Marching cubes leaves slivers thinner than merge_distance beside their neighbours: thin,
        # but not lying on another face.
        obj = fx.humanoid(resolution=0.008, texture=False)
        faces = len(mesh_of(obj).polygons)
        report = agent.ingest.clean(obj)
        self.assertEqual((report["z_fighting_faces"], report["removed_duplicate_faces"], report["holes_filled"],
                          report["flipped_fixed"], report["components"]), (0, 0, 0, 0, 1))
        self.assertGreaterEqual(len(mesh_of(obj).polygons), faces - report["removed_degenerate"] - 2 * 8)

    def test_import_glb(self) -> None:
        body = fx.humanoid()
        root = bpy.data.objects.new("Root", None)
        bpy.context.scene.collection.objects.link(root)
        root.location = (0.0, 0.0, 1.0)
        root.rotation_euler = (0.0, 0.0, math.radians(90.0))
        body.parent = root
        body.scale = (2.0, 2.0, 2.0)
        _ = bpy.ops.mesh.primitive_cube_add(size=0.2, location=(2.0, 0.0, 0.0))
        cube = bpy.context.active_object
        assert cube is not None
        camera = bpy.data.objects.new("Camera", bpy.data.cameras.new("Camera"))
        bpy.context.scene.collection.objects.link(camera)
        bpy.context.view_layer.update()
        world = np.vstack([positions(body, world=True), positions(cube, world=True)])
        path = self.folder / "generated.glb"
        fx.export_glb([root, body, cube, camera], path)

        _ = bpy.ops.wm.read_factory_settings(use_empty=True)
        imported = agent.ingest.import_mesh(path, name="Lyra")
        self.assertEqual([obj.name for obj in bpy.data.objects], ["Lyra"])
        self.assertEqual(imported.name, "Lyra")
        self.assertEqual(imported.matrix_world, Matrix.Identity(4))
        co = positions(imported)
        np.testing.assert_allclose(co.min(axis=0), world.min(axis=0), atol=1e-4)
        np.testing.assert_allclose(co.max(axis=0), world.max(axis=0), atol=1e-4)
        images = [node.image for material in mesh_of(imported).materials if material and material.node_tree
                  for node in material.node_tree.nodes if isinstance(node, bpy.types.ShaderNodeTexImage) and node.image]
        self.assertEqual(len(images), 1)
        size = np.zeros(2, dtype=np.int32)
        images[0].size.foreach_get(size)
        self.assertEqual(size.tolist(), [128, 128])
        self.assertTrue(images[0].packed_file is not None or Path(bpy.path.abspath(images[0].filepath)).is_file())

    def test_import_leaves_no_data_behind(self) -> None:
        _ = bpy.ops.mesh.primitive_cube_add(size=0.5)
        cube = bpy.context.active_object
        assert cube is not None
        rig_data = bpy.data.armatures.new("Rig")
        rig = bpy.data.objects.new("Rig", rig_data)
        bpy.context.scene.collection.objects.link(rig)
        bpy.context.view_layer.objects.active = rig
        _ = bpy.ops.object.mode_set(mode='EDIT')
        bone = rig_data.edit_bones.new("bone")
        bone.tail = (0.0, 0.0, 1.0)
        _ = bpy.ops.object.mode_set(mode='OBJECT')
        pose = rig.pose
        assert pose is not None
        _ = pose.bones["bone"].keyframe_insert("location", frame=1)
        pose.bones["bone"].location = (0.0, 0.0, 1.0)
        _ = pose.bones["bone"].keyframe_insert("location", frame=10)
        light = bpy.data.objects.new("Lamp", bpy.data.lights.new("Lamp", 'POINT'))
        bpy.context.scene.collection.objects.link(light)
        path = self.folder / "rigged.glb"
        fx.export_glb([cube, rig, light], path)

        def counts() -> dict[str, int]:
            return {kind: len(getattr(bpy.data, kind)) for kind in
                    ("actions", "armatures", "lights", "meshes", "materials", "images", "objects", "cameras")}

        _ = bpy.ops.wm.read_factory_settings(use_empty=True)
        empty = counts()
        with mock.patch.object(prep, "_gather", side_effect=RuntimeError("failed after importing")), \
                self.assertRaises(RuntimeError):
            _ = agent.ingest.import_mesh(path)
        self.assertEqual(counts(), empty)
        imported = agent.ingest.import_mesh(path, name="Prop")
        self.assertEqual([obj.name for obj in bpy.data.objects], ["Prop"])
        left = counts()
        self.assertEqual((left["actions"], left["armatures"], left["lights"]), (0, 0, 0))
        self.assertEqual(left["meshes"], 1)
        self.assertIs(imported.data, bpy.data.meshes[0])

    def test_symmetrize_mirrors_kept_side(self) -> None:
        obj = fx.humanoid(texture=False)
        co = positions(obj)
        co[co[:, 0] > 0.2, 0] += 0.05  # the +X arm pushed out
        set_positions(obj, co)
        bm = bmesh.new()
        bm.from_mesh(mesh_of(obj))
        _ = bmesh.ops.subdivide_edges(bm, edges=[e for e in bm.edges if all(v.co.x < -0.2 for v in e.verts)], cuts=1)
        bm.to_mesh(mesh_of(obj))
        bm.free()
        report = agent.ingest.symmetrize(obj)
        self.assertEqual(report["kept"], "-X")
        self.assertLess(report["score_before"], 0.99)
        after = positions(obj)
        self.assertAlmostEqual(float(after[:, 0].max()), -float(after[:, 0].min()), delta=1e-4)
        self.assertGreaterEqual(agent.ingest.symmetry(obj)["score"], 0.99)
        self.assertEqual(report["vertices"], len(mesh_of(obj).vertices))
        pushed = agent.ingest.symmetrize(fx.humanoid(name="Right", texture=False), side="+X")
        self.assertEqual(pushed["kept"], "+X")

    def test_shared_mesh_is_refused(self) -> None:
        # A linked duplicate shares the mesh: editing it would move and reshape the other copy.
        obj = fx.messy_sphere("Shared").obj
        twin = obj.copy()
        assert twin is not None
        bpy.context.scene.collection.objects.link(twin)
        obj.rotation_euler.x = math.radians(90.0)
        bpy.context.view_layer.update()
        before = positions(twin, world=True)
        for call in (lambda: agent.ingest.clean(obj), lambda: agent.ingest.normalize(obj, kind="PROP"),
                     lambda: agent.ingest.symmetrize(obj)):
            with self.assertRaisesRegex(ValueError, r"'Shared' shares its mesh with 1 other"):
                call()
        np.testing.assert_array_equal(positions(twin, world=True), before)
        self.assertIs(twin.data, obj.data)
        self.assertGreater(agent.ingest.symmetry(obj)["score"], 0.0)  # reading it is fine

    def test_bad_arguments_name_themselves(self) -> None:
        obj = fx.humanoid(texture=False)
        for call, name in (
            (lambda: agent.ingest.normalize(obj, kind="CREATURE"), "kind"),
            (lambda: agent.ingest.normalize(obj, up="+W"), "up"),
            (lambda: agent.ingest.normalize(obj, up="+Z", forward="-Z"), "forward"),
            (lambda: agent.ingest.normalize(obj, height=-1.0), "height"),
            (lambda: agent.ingest.clean(obj, merge_distance=-1.0), "merge_distance"),
            (lambda: agent.ingest.clean(obj, fill_holes=2.5), "fill_holes"),  # pyright: ignore[reportArgumentType] (a wrong type on purpose)
            (lambda: agent.ingest.symmetry(obj, tolerance=0.0), "tolerance"),
            (lambda: agent.ingest.symmetrize(obj, side="+Y"), "side"),
            (lambda: agent.ingest.import_mesh(self.folder / "missing.glb"), "missing.glb"),
            (lambda: agent.ingest.import_mesh(self.folder / "model.stl"), ".stl"),
        ):
            with self.subTest(name=name), self.assertRaises(ValueError) as caught:
                _ = call()
            self.assertIn(name, str(caught.exception))
        camera = bpy.data.objects.new("Camera", bpy.data.cameras.new("Camera"))
        with self.assertRaises(TypeError):
            _ = agent.ingest.clean(camera)


if __name__ == "__main__":
    _ = unittest.main()
