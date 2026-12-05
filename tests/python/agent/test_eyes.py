# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""Anime eyes (``agent.eyes``): the eye texture, eyes that close the head template's eye holes,
gaze through ``look_x`` / ``look_y``, and highlight cards."""

import math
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
from agent.rig import face_shapes
from mathutils import Vector
from mathutils.bvhtree import BVHTree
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


def inside(points: npt.NDArray[np.float64], a: npt.NDArray[np.float64], b: npt.NDArray[np.float64]
           ) -> npt.NDArray[np.bool_]:
    """Whether each 2D point is inside the closed outline the 2D segments a -> b make (in any order)."""
    px, py = points[:, 0:1], points[:, 1:2]
    ax, ay, bx, by = a[None, :, 0], a[None, :, 1], b[None, :, 0], b[None, :, 1]
    spans = (ay > py) != (by > py)
    with np.errstate(divide="ignore", invalid="ignore"):
        crossing = px < ax + (py - ay) * (bx - ax) / (by - ay)
    return ((spans & crossing).sum(axis=1) % 2) == 1


def tree_of(co: npt.NDArray[np.float64], mesh: bpy.types.Mesh) -> BVHTree:
    """A BVH of ``mesh``'s triangles on the points ``co``."""
    mesh.calc_loop_triangles()
    tris = np.zeros(len(mesh.loop_triangles) * 3, dtype=np.int32)
    mesh.loop_triangles.foreach_get("vertices", tris)
    return BVHTree.FromPolygons(co.tolist(), tris.reshape(-1, 3).tolist(), all_triangles=True)


def head_tree(head: bpy.types.Object) -> BVHTree:
    """The head as evaluated now (its shape keys' values), in its object space."""
    bpy.context.view_layer.update()
    evaluated = head.evaluated_get(bpy.context.evaluated_depsgraph_get())
    mesh = evaluated.to_mesh()
    assert mesh is not None
    try:
        co = np.zeros(len(mesh.vertices) * 3, dtype=np.float64)
        mesh.vertices.foreach_get("co", co)
        return tree_of(co.reshape(-1, 3), mesh)
    finally:
        evaluated.to_mesh_clear()


def first_hit(tree: BVHTree, start: Vector, into: Vector) -> tuple[float, float]:
    """The distance to the first face along ``into`` and how far its normal points along
    ``into`` (below 0: it faces the ray's start); (inf, 0) when the ray hits nothing."""
    _, normal, _, far = tree.ray_cast(start, into)
    if normal is None or far is None:
        return math.inf, 0.0
    return far, normal.dot(into)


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
                # The rim (24 segments by default) follows the hole; the skirt beyond it is the
                # eye's open edge, behind the hole's plane.
                self.assertEqual(int((distance_to_segments(points, a, b) <= 0.001).sum()), 24)
                edge = boundary(eye)
                self.assertEqual(len(edge), 24)
                ring = np.vstack([a, b])
                middle = ring.mean(axis=0)
                normal = np.linalg.svd(ring - middle)[2][2]
                if normal[1] > 0.0:  # facing the front (-Y)
                    normal = -normal
                behind = (middle - points) @ normal
                self.assertGreater(float(behind[edge].min()), 0.004)
                uvs = vertex_uvs(eye)
                middle_of_eye = int(np.argmin(np.linalg.norm(uvs - 0.5, axis=1)))
                self.assertAlmostEqual(float(behind[middle_of_eye]), 0.004, delta=0.0005)
                np.testing.assert_allclose(uvs[middle_of_eye], (0.5, 0.5), atol=0.02)
                self.assertIs(eye.parent, head)
                settings = toon.settings_of(eye)
                assert settings is not None
                self.assertFalse(settings.draw_over)
                self.assertEqual((eye["look_x"], eye["look_y"]), (0.0, 0.0))

    def test_open_lids_show_eye(self) -> None:
        """Lids opened by shape keys (eyeWide, eyeLook*) show more eye, never the inside of the
        head; at rest, what of the eye lies outside its hole stays behind the skin (gap list 5's
        Phase B review, Ia: the eye's rim was the hole's, so a lifted lid opened a gap)."""
        head = anime_head(subdivisions=1)
        made = eyes.build(head)
        words = {"L": "Left", "R": "Right"}
        _ = face_shapes.add_arkit_shapes(head, only=[f"eye{kind}{word}" for word in words.values()
                                                      for kind in ("Wide", "LookUp", "LookDown", "LookIn", "LookOut")])
        _ = face_shapes.add_anime_shapes(head, only=["eyeWideL", "eyeWideR"])
        mesh = head.data
        assert isinstance(mesh, bpy.types.Mesh) and mesh.shape_keys is not None
        keys = mesh.shape_keys.key_blocks
        for eye, side in zip(made, ("L", "R"), strict=True):
            record = eye["agent_eye"]
            centre, normal = np.array(record["centre"]), np.array(record["normal"])
            u_axis, v_axis = np.array(record["u"]), np.array(record["v"])
            eye_mesh = eye.data
            assert isinstance(eye_mesh, bpy.types.Mesh)
            eye_tree = tree_of(in_head_space(eye, head), eye_mesh)
            a, b = ring_segments(head, side)
            a2, b2 = (np.stack([(x - centre) @ u_axis, (x - centre) @ v_axis], axis=1) for x in (a, b))
            low, high = np.minimum(a2, b2).min(axis=0), np.maximum(a2, b2).max(axis=0)
            reach = 0.5 * float(high[1] - low[1])
            grid = np.stack(np.meshgrid(np.linspace(low[0] - reach, high[0] + reach, 48),
                                        np.linspace(low[1] - reach, high[1] + reach, 40)), axis=-1).reshape(-1, 2)
            in_hole = inside(grid, a2, b2)
            clear = distance_to_segments(grid, a2, b2) > 0.0005
            word = words[side]
            cases: dict[str, dict[str, float]] = {
                "rest": {}, "eyeWide": {f"eyeWide{side}": 1.0},
                "eyeWide + eyeLookUp": {f"eyeWide{side}": 1.0, f"eyeLookUp{word}": 1.0},
                "eyeLookDown": {f"eyeLookDown{word}": 1.0}, "eyeLookIn": {f"eyeLookIn{word}": 1.0},
                "eyeLookOut": {f"eyeLookOut{word}": 1.0}}
            for case, values in cases.items():
                with self.subTest(side=side, case=case):
                    for key in keys:
                        key.value = values.get(key.name, 0.0)
                    skin = head_tree(head)
                    into = Vector((-normal).tolist())
                    gaps, eye_shown, eye_back = 0, 0, 0
                    for (x, y), hole, away in zip(grid, in_hole, clear, strict=True):
                        start = Vector((centre + x * u_axis + y * v_axis + normal * 0.05).tolist())
                        head_far, head_facing = first_hit(skin, start, into)
                        eye_far, eye_facing = first_hit(eye_tree, start, into)
                        if eye_far < head_far:
                            eye_back += int(eye_facing > 0.0)
                            eye_shown += int(case == "rest" and not hole and away)
                        elif head_far == math.inf or head_facing > 0.0:
                            gaps += 1  # through the hole into the head, or out of its back
                    self.assertEqual(gaps, 0, "rays see the inside of the head")
                    self.assertEqual(eye_back, 0, "rays see the back of the eye")
                    self.assertEqual(eye_shown, 0, "the eye shows outside its hole at rest")
        for key in keys:
            key.value = 0.0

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
        self.assertEqual(int((distance_to_segments(in_head_space(left, head), a, b) <= 0.001).sum()), 24)  # the rim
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
