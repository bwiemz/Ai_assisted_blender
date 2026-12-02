# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""ARKit-52 face shapes on template heads."""

import math
import unittest
from typing import ClassVar, override

import _agent
import agent
import bpy
import numpy as np
import numpy.typing as npt
from mathutils import Matrix, kdtree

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


#: Which way each shape moves the face (template frame: +X the character's left, -Y forward,
#: +Z up): shape -> (probe, axis, sign). The probe is a landmark, or "*" for the vertex that
#: moves most (one-sided lip shapes leave the midline landmarks still); "normal" checks the move
#: against the surface normal there.
DIRECTIONS: dict[str, tuple[str, str, float]] = {
    "eyeBlinkLeft": ("eye_top_L", "z", -1.0),
    "eyeLookDownLeft": ("eye_top_L", "z", -1.0),
    "eyeLookInLeft": ("eye_top_L", "x", -1.0),
    "eyeLookOutLeft": ("eye_top_L", "x", 1.0),
    "eyeLookUpLeft": ("eye_top_L", "z", 1.0),
    "eyeSquintLeft": ("eye_bottom_L", "z", 1.0),
    "eyeWideLeft": ("eye_top_L", "z", 1.0),
    "jawForward": ("chin", "y", -1.0),
    "jawLeft": ("chin", "x", 1.0),
    "jawRight": ("chin", "x", -1.0),
    "jawOpen": ("chin", "z", -1.0),
    "mouthClose": ("lip_bottom", "z", 1.0),
    "mouthFunnel": ("mouth_corner_L", "x", -1.0),
    "mouthPucker": ("lip_top", "y", -1.0),
    "mouthLeft": ("lip_top", "x", 1.0),
    "mouthRight": ("lip_top", "x", -1.0),
    "mouthSmileLeft": ("mouth_corner_L", "z", 1.0),
    "mouthFrownLeft": ("mouth_corner_L", "z", -1.0),
    "mouthDimpleLeft": ("mouth_corner_L", "y", 1.0),
    "mouthStretchLeft": ("mouth_corner_L", "x", 1.0),
    "mouthRollLower": ("lip_bottom", "y", 1.0),
    "mouthRollUpper": ("lip_top", "y", 1.0),
    "mouthShrugLower": ("lip_bottom", "z", 1.0),
    "mouthShrugUpper": ("lip_top", "z", 1.0),
    "mouthPressLeft": ("*", "y", 1.0),
    "mouthLowerDownLeft": ("*", "z", -1.0),
    "mouthUpperUpLeft": ("*", "z", 1.0),
    "browDownLeft": ("*", "z", -1.0),
    "browInnerUp": ("*", "z", 1.0),
    "browOuterUpLeft": ("*", "z", 1.0),
    "cheekPuff": ("*", "normal", 1.0),
    "cheekSquintLeft": ("*", "z", 1.0),
    "noseSneerLeft": ("*", "z", 1.0),
    "tongueOut": ("chin", "z", -1.0),
}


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

    def test_every_shape_moves_the_right_way(self) -> None:
        # Right shapes are covered by the mirror test.
        self.assertEqual(sorted(DIRECTIONS), sorted(n for n in APPLE_52 if not n.endswith("Right") or
                                                   n in ("jawRight", "mouthRight")))
        mesh = mesh_of(self.head)
        normals = np.zeros(len(mesh.vertices) * 3)
        mesh.vertex_normals.foreach_get("vector", normals)
        normals = normals.reshape(-1, 3)
        for name, (probe, axis, sign) in DIRECTIONS.items():
            with self.subTest(name):
                d = delta(self.head, name)
                v = int(np.argmax(np.linalg.norm(d, axis=1))) if probe == "*" else \
                    int(self.head["agent_landmarks"][probe])
                along = float(d[v] @ normals[v]) if axis == "normal" else float(d[v, "xyz".index(axis)])
                self.assertGreater(sign * along, 1e-4 * HEAD, f"{probe} moves {along:+.5f} along {axis}")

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

    def test_works_on_a_fitted_head_in_another_space(self) -> None:
        # A wider, flatter, taller sculpt, fitted twice: as built, and with its mesh Y-up and
        # turned (its object is not), so the second fitted head's object space is not the
        # template's. The shapes must be the same shapes, turned.
        turn = np.array(Matrix.Rotation(math.radians(30.0), 3, 'Y') @ Matrix.Rotation(math.radians(-90.0), 3, 'X'))
        shapes = ["eyeBlinkRight", "jawOpen", "jawLeft", "mouthPucker", "mouthSmileLeft", "browInnerUp"]
        plain = self.fitted_head("Plain", np.eye(3), shapes)
        turned = self.fitted_head("Turned", turn, shapes)
        np.testing.assert_allclose(key_positions(turned, "Basis"), key_positions(plain, "Basis") @ turn.T,
                                   atol=1e-5 * HEAD)
        for name in shapes:
            np.testing.assert_allclose(delta(turned, name), delta(plain, name) @ turn.T, atol=1e-5 * HEAD,
                                       err_msg=name)

        # And they do what they say along the turned head's own axes.
        lm = {name: int(i) for name, i in turned["agent_landmarks"].items()}
        rest = key_positions(turned, "Basis")
        up = rest[lm["crown"]] - rest[lm["chin"]]
        up /= np.linalg.norm(up)
        left = rest[lm["eye_outer_L"]] - rest[lm["eye_outer_R"]]
        left -= (left @ up) * up
        left /= np.linalg.norm(left)
        forward = np.cross(left, up)
        closed = key_positions(turned, "eyeBlinkRight")
        gap = (closed[lm["eye_top_R"]] - closed[lm["eye_bottom_R"]]) @ up
        rest_gap = (rest[lm["eye_top_R"]] - rest[lm["eye_bottom_R"]]) @ up
        self.assertLess(abs(float(gap)), 0.15 * float(rest_gap))
        # The chin swings down and forward: 4% of the head along crown-to-chin.
        self.assertLess(float(delta(turned, "jawOpen")[lm["chin"]] @ up), -0.04 * HEAD)
        self.assertGreater(float(delta(turned, "jawLeft")[lm["chin"]] @ left), 0.02 * HEAD)
        self.assertGreater(float(delta(turned, "mouthPucker")[lm["lip_top"]] @ forward), 0.005 * HEAD)

    @staticmethod
    def fitted_head(name: str, turn: Positions, shapes: list[str]) -> bpy.types.Object:
        template = agent.retopo.anime_head(name=f"{name}Template", subdivisions=1)
        sculpt = agent.retopo.anime_head(name=f"{name}Sculpt", subdivisions=2)
        mesh = mesh_of(sculpt)
        co = (positions(mesh) * np.array([1.15, 0.95, 1.05])) @ turn.T
        mesh.vertices.foreach_set("co", co.reshape(-1))
        mesh.update()
        sculpt.location = (0.0, 0.0, 1.5)
        bpy.context.view_layer.update()
        index = sculpt["agent_landmarks"]
        landmarks = {n: sculpt.matrix_world @ mesh.vertices[int(i)].co for n, i in index.items()}
        fitted = agent.retopo.fit_template(template, sculpt, landmarks, iterations=10)
        _ = agent.rig.add_arkit_shapes(fitted, only=shapes)
        return fitted

    def test_keys_follow_the_basis_key_and_keep_others(self) -> None:
        head = agent.retopo.anime_head(name="Head", subdivisions=0)
        _ = head.shape_key_add(name="Basis", from_mix=False)
        mine = head.shape_key_add(name="mine", from_mix=False)
        keys = mesh_of(head).shape_keys
        assert keys is not None
        # The basis key differs from the plain vertex positions: shapes must be made from it.
        basis = key_positions(head, "Basis") + np.array([0.0, 0.0, 0.01])
        keys.key_blocks["Basis"].data.foreach_set("co", basis.reshape(-1))
        mine.data.foreach_set("co", (basis + 0.001).reshape(-1))
        _ = agent.rig.add_arkit_shapes(head, only=["jawOpen"])
        crown = int(head["agent_landmarks"]["crown"])
        self.assertLess(float(np.abs(delta(head, "jawOpen")[crown]).max()), 1e-7)
        self.assertLess(float(delta(head, "jawOpen")[int(head["agent_landmarks"]["chin"]), 2]), -0.05 * HEAD)
        np.testing.assert_allclose(key_positions(head, "mine"), basis + 0.001, atol=1e-7)
        self.assertEqual([k.name for k in keys.key_blocks], ["Basis", "mine", "jawOpen"])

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
        landmarks = dict(head["agent_landmarks"])
        del landmarks["jaw_angle_L"]
        head["agent_landmarks"] = landmarks
        with self.assertRaises(ValueError):  # a head missing template data
            _ = agent.rig.add_arkit_shapes(head)
        self.assertIsNone(mesh_of(head).shape_keys)


if __name__ == "__main__":
    unittest.main()
