# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""Anime eyes (``agent.eyes``): the eye texture, eyes that close the head template's eye holes,
gaze through ``look_x`` / ``look_y``, and highlight cards."""

import tempfile
import unittest
from pathlib import Path
from typing import override

import bmesh
import bpy
import numpy as np
import numpy.typing as npt
from agent import eyes, snapshot, toon
from agent.retopo import anime_head
from mathutils import Vector
from test_hair import image_values, reloaded_pixels

LUMA = np.array([0.2126, 0.7152, 0.0722])


def ring_segments(head: bpy.types.Object, side: str) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """The head's eye hole on ``side``: its boundary edges' end points (object space)."""
    mesh = head.data
    assert isinstance(mesh, bpy.types.Mesh)
    group = head.vertex_groups[f"eye_ring_{side}"].index
    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        deform = bm.verts.layers.deform.active
        assert deform is not None
        edges = [e for e in bm.edges if e.is_boundary and all(group in v[deform] for v in e.verts)]
        a = np.array([tuple(e.verts[0].co) for e in edges], dtype=np.float64)
        b = np.array([tuple(e.verts[1].co) for e in edges], dtype=np.float64)
    finally:
        bm.free()
    return a, b


def distance_to_segments(points: npt.NDArray[np.float64], a: npt.NDArray[np.float64],
                         b: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    ab = b - a
    t = np.clip(np.einsum("pij,ij->pi", points[:, None, :] - a[None], ab) / np.einsum("ij,ij->i", ab, ab), 0.0, 1.0)
    nearest = a[None] + t[..., None] * ab[None]
    return np.linalg.norm(points[:, None, :] - nearest, axis=2).min(axis=1)


def in_head_space(eye: bpy.types.Object, head: bpy.types.Object) -> npt.NDArray[np.float64]:
    """The eye's vertices in the head's object space."""
    mesh = eye.data
    assert isinstance(mesh, bpy.types.Mesh)
    to_head = head.matrix_world.inverted() @ eye.matrix_world
    return np.array([(to_head @ v.co)[:] for v in mesh.vertices], dtype=np.float64)


def boundary(eye: bpy.types.Object) -> list[int]:
    mesh = eye.data
    assert isinstance(mesh, bpy.types.Mesh)
    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        return sorted({v.index for e in bm.edges if e.is_boundary for v in e.verts})
    finally:
        bm.free()


def vertex_uvs(eye: bpy.types.Object) -> npt.NDArray[np.float64]:
    mesh = eye.data
    assert isinstance(mesh, bpy.types.Mesh)
    uv = np.zeros((len(mesh.vertices), 2), dtype=np.float64)
    layer = mesh.uv_layers.active
    assert layer is not None
    for loop in mesh.loops:
        uv[loop.vertex_index] = layer.uv[loop.index].vector[:]
    return uv


def pupil_column(eye: bpy.types.Object) -> float:
    """The mean column of the darkest drawn pixels of a front TOON view of ``eye`` at 256 px."""
    px = snapshot.view_pixels([eye], "front", "TOON", size=256)[..., :3].astype(np.float64)
    drawn = np.any(px != px[0, 0], axis=-1)
    luma = px @ LUMA
    darkest = drawn & (luma <= luma[drawn].min() + 6.0)
    return float(np.nonzero(darkest)[1].mean())


class EyeTextureTest(unittest.TestCase):
    def test_eye_texture(self) -> None:
        px = eyes.texture(128)
        self.assertEqual(px.shape, (128, 128, 4))
        self.assertEqual(px.dtype, np.float32)
        luma = px[..., :3] @ LUMA
        self.assertAlmostEqual(float(luma[64, 64]), float(luma.min()), places=6)  # the pupil at the centre
        for u, v, _ in ((0.64, 0.7, 0.11), (0.4, 0.38, 0.05)):  # rows bottom first
            np.testing.assert_allclose(px[int(v * 128), int(u * 128)], (1.0, 1.0, 1.0, 1.0))
        self.assertLess(float(luma[int(0.9 * 128), 64]), float(luma[int(0.1 * 128), 64]))  # the lid's shadow on top

        size = 256
        centres = (np.arange(size) + 0.5) / size
        v_grid, u_grid = np.meshgrid(centres, centres, indexing="ij")
        iris = int(np.count_nonzero((u_grid - 0.5) ** 2 + (v_grid - 0.5) ** 2 <= 0.45 ** 2))

        def pupil(shape: str) -> npt.NDArray[np.bool_]:
            shaded = eyes.texture(size, pupil_shape=shape, highlights=())[..., :3] @ LUMA
            return shaded <= shaded.min() + 1e-6

        round_pupil = pupil("ROUND")
        for shape in ("SLIT", "STAR", "HEART"):
            with self.subTest(shape=shape):
                self.assertGreaterEqual(np.count_nonzero(pupil(shape) ^ round_pupil), 0.05 * iris)

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "eye.png"
            _ = eyes.texture(32, filepath=str(path))
            self.assertTrue(path.is_file())
        with self.assertRaisesRegex(ValueError, "pupil_shape"):
            _ = eyes.texture(32, pupil_shape="SQUARE")
        with self.assertRaisesRegex(ValueError, "size"):
            _ = eyes.texture(0)


class EyeBuildTest(unittest.TestCase):
    @override
    def setUp(self) -> None:
        _ = bpy.ops.wm.read_factory_settings(use_empty=True)

    def test_eyes_on_template(self) -> None:
        head = anime_head(subdivisions=1)
        made = eyes.build(head, depth=0.004)
        self.assertEqual([eye.name for eye in made], [f"{head.name}_Eye_L", f"{head.name}_Eye_R"])
        for eye, side in zip(made, ("L", "R"), strict=True):
            with self.subTest(side=side):
                a, b = ring_segments(head, side)
                self.assertGreater(len(a), 8)
                points = in_head_space(eye, head)
                edge = boundary(eye)
                self.assertGreater(len(edge), 8)
                self.assertLessEqual(float(distance_to_segments(points[edge], a, b).max()), 0.001)
                ring = np.vstack([a, b])
                middle = ring.mean(axis=0)
                normal = np.linalg.svd(ring - middle)[2][2]
                if normal[1] > 0.0:  # facing the front (-Y)
                    normal = -normal
                behind = (middle - points) @ normal
                deepest = int(np.argmax(behind))
                self.assertAlmostEqual(float(behind[deepest]), 0.004, delta=0.0005)
                np.testing.assert_allclose(vertex_uvs(eye)[deepest], (0.5, 0.5), atol=0.02)
                self.assertIs(eye.parent, head)
                settings = toon.settings_of(eye)
                assert settings is not None
                self.assertFalse(settings.draw_over)
                self.assertEqual((eye["look_x"], eye["look_y"]), (0.0, 0.0))

    def test_eye_textures_survive_saving(self) -> None:
        """A generated image's pixels are not saved with the file: the eyes came back black (Phase B
        review C2)."""
        head = anime_head(subdivisions=1)
        _ = eyes.build(head, depth=0.004)
        made = [image for image in bpy.data.images if image.users]
        self.assertTrue(made)
        before = {image.name: image_values(image) for image in made}
        for name, values in reloaded_pixels(made).items():
            np.testing.assert_allclose(values, before[name], atol=1e-6, err_msg=name)

    def test_look_moves_iris(self) -> None:
        head = anime_head(subdivisions=1)
        left, right = eyes.build(head)
        for eye in (left, right):
            with self.subTest(eye=eye.name):
                ahead = pupil_column(eye)
                eyes.look(eye, x=1.0)
                self.assertEqual(eye["look_x"], 1.0)
                # The character's left (+X) is the front view's right: both eyes look that way.
                self.assertGreaterEqual(pupil_column(eye) - ahead, 2.0)
                eyes.look(eye, x=0.0)
        with self.assertRaisesRegex(ValueError, "look_x"):
            eyes.look(left, x=2.0)
        with self.assertRaisesRegex(ValueError, "eye_obj"):
            eyes.look(head, x=0.5)

    def test_eyes_follow_the_head_bone(self) -> None:
        head = anime_head(subdivisions=0)
        data = bpy.data.armatures.new("Rig")
        rig = bpy.data.objects.new("Rig", data)
        bpy.context.scene.collection.objects.link(rig)
        bpy.context.view_layer.objects.active = rig
        _ = bpy.ops.object.mode_set(mode='EDIT')
        neck = data.edit_bones.new("neck")
        neck.head, neck.tail = (0.0, 0.0, -0.1), (0.0, 0.0, 0.05)
        skull = data.edit_bones.new("skull")
        skull.head, skull.tail, skull.parent = (0.0, 0.0, 0.05), (0.0, 0.0, 0.25), neck
        _ = bpy.ops.object.mode_set(mode='OBJECT')
        group = head.vertex_groups.new(name="skull")
        mesh = head.data
        assert isinstance(mesh, bpy.types.Mesh)
        group.add([v.index for v in mesh.vertices], 1.0, 'REPLACE')
        modifier = head.modifiers.new("Armature", 'ARMATURE')
        assert isinstance(modifier, bpy.types.ArmatureModifier)
        modifier.object = rig
        left, _ = eyes.build(head)
        self.assertIs(left.parent, rig)
        self.assertEqual((left.parent_type, left.parent_bone), ('BONE', "skull"))
        bpy.context.view_layer.update()
        a, b = ring_segments(head, "L")  # the head's own space is the world's here
        self.assertLessEqual(float(distance_to_segments(in_head_space(left, head)[boundary(left)], a, b).max()), 0.001)
        rest = left.matrix_world.copy()
        pose = rig.pose
        assert pose is not None
        pose.bones["skull"].location = (0.0, 0.1, 0.0)  # the bone's y is its length: up the head
        bpy.context.view_layer.update()
        moved = left.matrix_world.translation - rest.translation
        self.assertAlmostEqual(moved.length, 0.1, delta=1e-4)
        self.assertAlmostEqual(moved.dot(Vector((0.0, 0.0, 1.0))), 0.1, delta=1e-4)

    def test_highlights(self) -> None:
        head = anime_head(subdivisions=1)
        left, _ = eyes.build(head)
        spots = eyes.highlights(left, ((0.64, 0.7, 0.11), (0.4, 0.38, 0.05)), offset=0.0008)
        self.assertIs(spots.parent, left)
        mesh = spots.data
        assert isinstance(mesh, bpy.types.Mesh)
        self.assertEqual(len(mesh.polygons), 2)
        settings = toon.settings_of(spots)
        assert settings is not None
        self.assertTrue(settings.draw_over)
        # Each card floats `offset` in front of the eye surface.
        eye_mesh = left.data
        assert isinstance(eye_mesh, bpy.types.Mesh)
        to_eye = left.matrix_world.inverted() @ spots.matrix_world
        bpy.context.view_layer.update()
        into = -Vector(left["agent_eye"]["normal"])
        for polygon in mesh.polygons:
            centre = to_eye @ polygon.center
            hit, location, _, _ = left.ray_cast(centre, into)
            self.assertTrue(hit)
            self.assertAlmostEqual((location - centre).length, 0.0008, delta=0.0003)
        with self.assertRaisesRegex(ValueError, "eye_obj"):
            _ = eyes.highlights(head)

    def test_eyes_need_landmarks(self) -> None:
        _ = bpy.ops.mesh.primitive_uv_sphere_add()
        sphere = bpy.context.active_object
        assert sphere is not None
        objects, materials, images = set(bpy.data.objects), set(bpy.data.materials), set(bpy.data.images)
        with self.assertRaisesRegex(ValueError, "agent_landmarks"):
            _ = eyes.build(sphere)
        self.assertEqual((set(bpy.data.objects), set(bpy.data.materials), set(bpy.data.images)),
                         (objects, materials, images))
        head = anime_head(subdivisions=0)
        for bad, field in (({"sides": ("L", "X")}, "sides"), ({"depth": -0.001}, "depth"),
                           ({"segments": 3}, "segments")):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, field):
                _ = eyes.build(head, **bad)  # pyright: ignore[reportArgumentType]


if __name__ == "__main__":
    _ = unittest.main()
