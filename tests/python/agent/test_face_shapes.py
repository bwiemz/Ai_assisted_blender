# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""ARKit-52 face shapes on template heads."""

import unittest
from typing import ClassVar, override

import _agent
import agent
import bpy
import numpy as np
import numpy.typing as npt
from mathutils import kdtree

Positions = npt.NDArray[np.float64]

#: Template head height (chin to crown), metres.
HEAD = 0.25

#: Apple's ARFaceAnchor.BlendShapeLocation names, in the order of Apple's documentation.
APPLE_52 = (
    "eyeBlinkLeft", "eyeLookDownLeft", "eyeLookInLeft", "eyeLookOutLeft", "eyeLookUpLeft",
    "eyeSquintLeft", "eyeWideLeft",
    "eyeBlinkRight", "eyeLookDownRight", "eyeLookInRight", "eyeLookOutRight", "eyeLookUpRight",
    "eyeSquintRight", "eyeWideRight",
    "jawForward", "jawLeft", "jawRight", "jawOpen",
    "mouthClose", "mouthFunnel", "mouthPucker", "mouthLeft", "mouthRight",
    "mouthSmileLeft", "mouthSmileRight", "mouthFrownLeft", "mouthFrownRight",
    "mouthDimpleLeft", "mouthDimpleRight", "mouthStretchLeft", "mouthStretchRight",
    "mouthRollLower", "mouthRollUpper", "mouthShrugLower", "mouthShrugUpper",
    "mouthPressLeft", "mouthPressRight", "mouthLowerDownLeft", "mouthLowerDownRight",
    "mouthUpperUpLeft", "mouthUpperUpRight",
    "browDownLeft", "browDownRight", "browInnerUp", "browOuterUpLeft", "browOuterUpRight",
    "cheekPuff", "cheekSquintLeft", "cheekSquintRight",
    "noseSneerLeft", "noseSneerRight",
    "tongueOut",
)

#: Left shapes that move both halves of the face (the whole jaw or mouth sideways).
WHOLE_FACE_SIDEWAYS = ("jawLeft", "mouthLeft")


def mesh_of(obj: bpy.types.Object) -> bpy.types.Mesh:
    assert isinstance(obj.data, bpy.types.Mesh)
    return obj.data


def positions(mesh: bpy.types.Mesh) -> Positions:
    co = np.zeros(len(mesh.vertices) * 3, dtype=np.float64)
    mesh.vertices.foreach_get("co", co)
    return co.reshape(-1, 3)


def key_positions(obj: bpy.types.Object, name: str) -> Positions:
    keys = mesh_of(obj).shape_keys
    assert keys is not None
    block = keys.key_blocks[name]
    co = np.zeros(len(block.data) * 3, dtype=np.float64)
    block.data.foreach_get("co", co)
    return co.reshape(-1, 3)


def delta(obj: bpy.types.Object, name: str) -> Positions:
    return key_positions(obj, name) - key_positions(obj, "Basis")


def mirror_map(co: Positions) -> list[int]:
    tree = kdtree.KDTree(len(co))
    for i, p in enumerate(co.tolist()):
        tree.insert((p[0], p[1], p[2]), i)
    tree.balance()
    result: list[int] = []
    for p in co.tolist():
        _co, index, distance = tree.find((-p[0], p[1], p[2]))
        assert index is not None and distance is not None and distance < 1e-6
        result.append(index)
    return result


def intersections(obj: bpy.types.Object, co: Positions) -> int:
    """Self-intersecting face pairs of the head's mesh with its vertices at ``co``."""
    mesh = mesh_of(obj).copy()
    assert mesh is not None
    try:
        mesh.vertices.foreach_set("co", co.reshape(-1))
        mesh.update()
        return int(_agent.mesh_health(mesh, self_intersections=True)["self_intersections"]["pairs"])
    finally:
        bpy.data.meshes.remove(mesh)


def partner(name: str) -> str:
    return name[:-4] + "Right" if name.endswith("Left") else name[:-5] + "Left"


class FaceShapesTest(unittest.TestCase):
    head: ClassVar[bpy.types.Object]
    added: ClassVar[list[str]]
    mirror: ClassVar[list[int]]

    @classmethod
    @override
    def setUpClass(cls) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        cls.head = agent.retopo.anime_head(name="Head", subdivisions=1)
        cls.added = agent.rig.face_shapes.add_arkit_shapes(cls.head)
        cls.mirror = mirror_map(positions(mesh_of(cls.head)))

    def landmark(self, name: str, co: Positions) -> Positions:
        return co[int(self.head["agent_landmarks"][name])]

    def test_names_are_apples(self) -> None:
        self.assertEqual(agent.rig.face_shapes.ARKIT_52, APPLE_52)
        self.assertEqual(agent.rig.ARKIT_52, APPLE_52)
        self.assertEqual(len(set(APPLE_52)), 52)

    def test_every_shape_is_a_key(self) -> None:
        self.assertEqual(self.added, list(APPLE_52))
        keys = mesh_of(self.head).shape_keys
        assert keys is not None
        self.assertEqual([k.name for k in keys.key_blocks], ["Basis", *APPLE_52])
        np.testing.assert_array_equal(key_positions(self.head, "Basis"), positions(mesh_of(self.head)))

    def test_every_shape_moves_the_face(self) -> None:
        for name in APPLE_52:
            moved = float(np.linalg.norm(delta(self.head, name), axis=1).max())
            self.assertGreater(moved, 0.005 * HEAD, name)
            self.assertLess(moved, 0.15 * HEAD, name)

    def test_left_and_right_shapes_mirror(self) -> None:
        flip = np.array([-1.0, 1.0, 1.0])
        for name in APPLE_52:
            if name.endswith("Left"):
                left, right = delta(self.head, name), delta(self.head, partner(name))
                mirrored = right[self.mirror] * flip
                self.assertLess(float(np.abs(left - mirrored).max()), 1e-5 * HEAD, name)
            elif not name.endswith("Right"):
                d = delta(self.head, name)
                self.assertLess(float(np.abs(d - d[self.mirror] * flip).max()), 1e-5 * HEAD, f"{name} is lopsided")

    def test_left_shapes_leave_the_right_side_alone(self) -> None:
        right_side = positions(mesh_of(self.head))[:, 0] < -0.02
        for name in APPLE_52:
            if name.endswith("Left") and name not in WHOLE_FACE_SIDEWAYS:
                moved = float(np.linalg.norm(delta(self.head, name)[right_side], axis=1).max())
                self.assertLess(moved, 1e-6, name)

    def test_blink_closes_the_eye(self) -> None:
        rest = key_positions(self.head, "Basis")
        closed = key_positions(self.head, "eyeBlinkLeft")
        # The lid gap in the middle of the eye, up and down (the template's up is +Z).
        gap = self.landmark("eye_top_L", closed)[2] - self.landmark("eye_bottom_L", closed)[2]
        rest_gap = self.landmark("eye_top_L", rest)[2] - self.landmark("eye_bottom_L", rest)[2]
        self.assertLess(abs(float(gap)), 0.15 * float(rest_gap))
        # The lid comes down; the lower lid moves less.
        top_drop = rest[:, 2] - closed[:, 2]
        self.assertGreater(float(top_drop[int(self.head["agent_landmarks"]["eye_top_L"])]),
                           2.0 * -float(top_drop[int(self.head["agent_landmarks"]["eye_bottom_L"])]))

    def test_jaw_open_drops_the_chin(self) -> None:
        rest = key_positions(self.head, "Basis")
        opened = key_positions(self.head, "jawOpen")
        chin = self.landmark("chin", opened) - self.landmark("chin", rest)
        self.assertLess(float(chin[2]), -0.05 * HEAD)  # down
        self.assertGreater(float(chin[1]), 0.0)        # and back (forward is -Y)
        lip_top = self.landmark("lip_top", opened) - self.landmark("lip_top", rest)
        self.assertLess(float(np.linalg.norm(lip_top)), 0.1 * float(np.linalg.norm(chin)))
        lip_gap = self.landmark("lip_top", opened)[2] - self.landmark("lip_bottom", opened)[2]
        self.assertGreater(float(lip_gap), 0.03 * HEAD)  # the mouth opens

    def test_mouth_close_cancels_the_jaw_at_the_lips(self) -> None:
        both = key_positions(self.head, "Basis") + delta(self.head, "jawOpen") + delta(self.head, "mouthClose")
        lip_gap = self.landmark("lip_top", both)[2] - self.landmark("lip_bottom", both)[2]
        rest = key_positions(self.head, "Basis")
        rest_gap = self.landmark("lip_top", rest)[2] - self.landmark("lip_bottom", rest)[2]
        self.assertLess(abs(float(lip_gap - rest_gap)), 0.005 * HEAD)

    def test_smile_lifts_the_corner(self) -> None:
        d = delta(self.head, "mouthSmileLeft")[int(self.head["agent_landmarks"]["mouth_corner_L"])]
        self.assertGreater(float(d[2]), 0.005 * HEAD)  # up
        self.assertGreater(float(d[0]), 0.0)           # and out
        frown = delta(self.head, "mouthFrownLeft")[int(self.head["agent_landmarks"]["mouth_corner_L"])]
        self.assertLess(float(frown[2]), -0.005 * HEAD)

    def test_no_shape_folds_the_surface(self) -> None:
        rest = key_positions(self.head, "Basis")
        baseline = intersections(self.head, rest)
        for name in APPLE_52:
            self.assertLessEqual(intersections(self.head, key_positions(self.head, name)), baseline, name)


class FaceShapesOptionsTest(unittest.TestCase):
    @override
    def setUp(self) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)

    def test_only_and_intensity(self) -> None:
        head = agent.retopo.anime_head(name="Head", subdivisions=0)
        self.assertEqual(agent.rig.add_arkit_shapes(head, only=["jawOpen"]), ["jawOpen"])
        full = delta(head, "jawOpen")
        _ = agent.rig.add_arkit_shapes(head, only=["eyeBlinkLeft", "jawOpen"], intensity=0.5)
        keys = mesh_of(head).shape_keys
        assert keys is not None
        self.assertEqual([k.name for k in keys.key_blocks], ["Basis", "jawOpen", "eyeBlinkLeft"])
        np.testing.assert_allclose(delta(head, "jawOpen"), 0.5 * full, atol=1e-7)

    def test_works_on_a_fitted_head(self) -> None:
        template = agent.retopo.anime_head(name="Template", subdivisions=1)
        sculpt = agent.retopo.anime_head(name="Sculpt", subdivisions=2)
        mesh = mesh_of(sculpt)
        co = positions(mesh) * np.array([1.15, 0.95, 1.05])  # a wider, flatter, taller head
        mesh.vertices.foreach_set("co", co.reshape(-1))
        mesh.update()
        sculpt.location = (0.0, 0.0, 1.5)
        bpy.context.view_layer.update()
        index = sculpt["agent_landmarks"]
        landmarks = {name: sculpt.matrix_world @ mesh.vertices[int(i)].co for name, i in index.items()}
        fitted = agent.retopo.fit_template(template, sculpt, landmarks, iterations=10)
        _ = agent.rig.add_arkit_shapes(fitted, only=["eyeBlinkRight", "jawOpen"])
        lm = {name: int(i) for name, i in fitted["agent_landmarks"].items()}
        closed = key_positions(fitted, "eyeBlinkRight")
        rest = key_positions(fitted, "Basis")
        gap = closed[lm["eye_top_R"], 2] - closed[lm["eye_bottom_R"], 2]
        rest_gap = rest[lm["eye_top_R"], 2] - rest[lm["eye_bottom_R"], 2]
        self.assertLess(abs(float(gap)), 0.15 * float(rest_gap))
        self.assertLess(float(delta(fitted, "jawOpen")[lm["chin"], 2]), -0.05 * HEAD)

    def test_refuses_bad_input(self) -> None:
        head = agent.retopo.anime_head(name="Head", subdivisions=0)
        with self.assertRaises(ValueError):
            _ = agent.rig.add_arkit_shapes(head, only=["eyeBlink_L"])
        with self.assertRaises(ValueError):
            _ = agent.rig.add_arkit_shapes(head, intensity=0.0)
        bpy.ops.mesh.primitive_cube_add()
        cube = bpy.context.active_object
        assert cube is not None
        with self.assertRaises(ValueError):
            _ = agent.rig.add_arkit_shapes(cube)
        self.assertIsNone(mesh_of(cube).shape_keys)
        with self.assertRaises(TypeError):
            _ = agent.rig.add_arkit_shapes(bpy.data.objects.new("Empty", None))
        self.assertIsNone(mesh_of(head).shape_keys)


if __name__ == "__main__":
    unittest.main()
