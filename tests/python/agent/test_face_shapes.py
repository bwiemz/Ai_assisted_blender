# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""ARKit-52 and anime face shapes on template heads."""

import math
import unittest
from typing import ClassVar, override

import _agent
import agent
import bpy
import numpy as np
import numpy.typing as npt
from agent import _result
from bpy_extras import anim_utils
from mathutils import Matrix, Vector, kdtree
from test_rbf import ELBOW_POSES
from test_skin import TWO_BONES, armature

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

    def test_new_keys_start_off(self) -> None:
        # Blender adds a shape key at value 1: a head given its shapes must still look as it did.
        head = agent.retopo.anime_head(name="Head", subdivisions=0)
        rest = positions(mesh_of(head))
        _ = agent.rig.add_arkit_shapes(head)
        _ = agent.rig.add_anime_shapes(head)
        keys = mesh_of(head).shape_keys
        assert keys is not None
        self.assertEqual([k.name for k in keys.key_blocks if k.value != 0.0 and k != keys.reference_key], [])
        evaluated = head.evaluated_get(bpy.context.evaluated_depsgraph_get())
        shown = evaluated.to_mesh()
        assert shown is not None
        try:
            np.testing.assert_allclose(positions(shown), rest, atol=1e-6, err_msg="the head looks as it did")
        finally:
            evaluated.to_mesh_clear()
        # A key made again keeps the value it was set to.
        keys.key_blocks["jawOpen"].value = 0.4
        _ = agent.rig.add_arkit_shapes(head, only=["jawOpen"])
        self.assertAlmostEqual(keys.key_blocks["jawOpen"].value, 0.4, places=6)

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



#: The anime shapes, as Task 94 names them.
ANIME_16 = (
    "mouthTriangle", "mouthCat", "mouthWavy", "mouthSmallO", "mouthGrinWide", "mouthPout",
    "eyeHappyL", "eyeHappyR", "eyeClosedFlatL", "eyeClosedFlatR", "eyeWideL", "eyeWideR",
    "browSadL", "browSadR", "browAngryL", "browAngryR",
)


def head_up(obj: bpy.types.Object, co: Positions) -> Positions:
    """The head's up: chin to crown (on the template it leans back from +Z a little)."""
    landmarks = obj["agent_landmarks"]
    up = co[int(landmarks["crown"])] - co[int(landmarks["chin"])]
    return up / np.linalg.norm(up)


def mouth_border(obj: bpy.types.Object, co: Positions) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.bool_]]:
    """The mouth hole's border vertices, and which are the upper lip's (above the line through
    the corners; the corners are not)."""
    mesh = mesh_of(obj)
    corner_edges = np.zeros(len(mesh.loops), dtype=np.int32)
    mesh.loops.foreach_get("edge_index", corner_edges)
    edges = np.zeros(len(mesh.edges) * 2, dtype=np.int32)
    mesh.edges.foreach_get("vertices", edges)
    open_edges = edges.reshape(-1, 2)[np.bincount(corner_edges, minlength=len(mesh.edges)) == 1]
    group = obj.vertex_groups["mouth_ring"].index
    ring = {v.index for v in mesh.vertices if any(g.group == group and g.weight >= 0.99 for g in v.groups)}
    border = np.array(sorted(set(open_edges.ravel().tolist()) & ring), dtype=np.int64)
    landmarks = obj["agent_landmarks"]
    left, right = co[int(landmarks["mouth_corner_L"])], co[int(landmarks["mouth_corner_R"])]
    points = co[border]
    t = (points[:, 0] - right[0]) / (left[0] - right[0])
    chord = right[2] + t * (left[2] - right[2])
    upper = points[:, 2] > chord + 1e-6
    return border, upper


class AnimeShapesTest(unittest.TestCase):
    head: ClassVar[bpy.types.Object]
    added: ClassVar[list[str]]
    mirror: ClassVar[list[int]]

    @classmethod
    @override
    def setUpClass(cls) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        cls.head = agent.retopo.anime_head(name="Head", subdivisions=1)
        cls.added = agent.rig.face_shapes.add_anime_shapes(cls.head)
        cls.mirror = mirror_map(positions(mesh_of(cls.head)))

    def test_anime_shapes_exist_and_mirror(self) -> None:
        self.assertEqual(agent.rig.ANIME_SHAPES, ANIME_16)
        self.assertEqual(self.added, list(ANIME_16))
        keys = mesh_of(self.head).shape_keys
        assert keys is not None
        self.assertEqual([k.name for k in keys.key_blocks], ["Basis", *ANIME_16])
        flip = np.array([-1.0, 1.0, 1.0])
        for name in ANIME_16:
            with self.subTest(name):
                d = delta(self.head, name)
                self.assertGreater(float(np.linalg.norm(d, axis=1).max()), 0.005 * HEAD)
                if name.endswith("L"):
                    mirrored = delta(self.head, name[:-1] + "R")[self.mirror] * flip
                    self.assertLess(float(np.abs(d - mirrored).max()), 1e-4)
                    # A left shape leaves the right side alone.
                    right_side = positions(mesh_of(self.head))[:, 0] < -0.02
                    self.assertLess(float(np.linalg.norm(d[right_side], axis=1).max()), 1e-6)
                elif not name.endswith("R"):
                    self.assertLess(float(np.abs(d - d[self.mirror] * flip).max()), 1e-4, f"{name} is lopsided")

    def test_mouth_triangle(self) -> None:
        rest = key_positions(self.head, "Basis")
        border, upper = mouth_border(self.head, rest)
        shaped = key_positions(self.head, "mouthTriangle")
        height = shaped @ head_up(self.head, rest)
        self.assertLess(float(np.ptp(height[border[upper]])), 0.001)
        lower = border[~upper]
        s = rest[lower, 0]
        middle = lower[int(np.argmin(np.abs(s)))]
        corners = lower[[int(np.argmin(s)), int(np.argmax(s))]]
        self.assertGreaterEqual(float(height[corners].min() - height[middle]), 0.006)

    def test_mouth_cat(self) -> None:
        rest = key_positions(self.head, "Basis")
        border, upper = mouth_border(self.head, rest)
        shaped = key_positions(self.head, "mouthCat")
        lm = self.head["agent_landmarks"]
        half = 0.5 * float(rest[int(lm["mouth_corner_L"]), 0] - rest[int(lm["mouth_corner_R"]), 0])
        lip = border[upper]
        order = np.argsort(rest[lip, 0])
        s, z = rest[lip, 0][order], (shaped[lip] @ head_up(self.head, rest))[order]

        def at(x: float) -> float:
            return float(np.interp(x, s, z))

        for sign in (1.0, -1.0):
            dip = at(sign * 0.25 * half)
            self.assertGreater(at(0.0), dip)
            self.assertGreater(at(sign * 0.5 * half), dip)

    def test_anime_shapes_do_not_fold(self) -> None:
        rest = key_positions(self.head, "Basis")
        baseline = intersections(self.head, rest)
        for name in ANIME_16:
            self.assertLessEqual(intersections(self.head, key_positions(self.head, name)), baseline, name)

    def test_eye_happy_arcs_up(self) -> None:
        # ^: the lids meet on a line higher in the middle of the eye than at its corners.
        lm = self.head["agent_landmarks"]
        shaped = key_positions(self.head, "eyeHappyL")
        top, bottom = shaped[int(lm["eye_top_L"])], shaped[int(lm["eye_bottom_L"])]
        rest = key_positions(self.head, "Basis")
        rest_gap = float(rest[int(lm["eye_top_L"]), 2] - rest[int(lm["eye_bottom_L"]), 2])
        self.assertLess(abs(float(top[2] - bottom[2])), 0.15 * rest_gap)  # closed
        corners = min(float(shaped[int(lm["eye_inner_L"]), 2]), float(shaped[int(lm["eye_outer_L"]), 2]))
        self.assertGreater(float(bottom[2]) - corners, 0.1 * rest_gap)


class AnimeShapesOptionsTest(unittest.TestCase):
    @override
    def setUp(self) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)

    def test_existing_keys_kept(self) -> None:
        # ARKit keys and an RBF pose driver's key and driver made first are left as they were.
        head = agent.retopo.anime_head(name="Head", subdivisions=0)
        _ = agent.rig.add_arkit_shapes(head, only=["jawOpen", "eyeBlinkLeft"])
        rig = armature("Rig", TWO_BONES)
        _ = agent.rig.rbf.add_pose_driver(rig, head, "elbow", ["upper"], ELBOW_POSES)
        keys = mesh_of(head).shape_keys
        assert keys is not None
        fix = key_positions(head, "elbow_fix") + np.array([0.0, 0.001, 0.0])
        keys.key_blocks["elbow_fix"].data.foreach_set("co", fix.reshape(-1))
        before = {k.name: key_positions(head, k.name) for k in keys.key_blocks}
        animation = keys.animation_data
        assert animation is not None
        drivers = [(c.data_path, c.driver.expression if c.driver is not None else "") for c in animation.drivers]
        self.assertGreater(len(drivers), 0)

        _ = agent.rig.add_anime_shapes(head, only=["mouthCat", "eyeHappyL"])
        for name, co in before.items():
            np.testing.assert_array_equal(key_positions(head, name), co, err_msg=name)
        self.assertEqual([k.name for k in keys.key_blocks], [*before, "mouthCat", "eyeHappyL"])
        self.assertEqual([(c.data_path, c.driver.expression if c.driver is not None else "")
                          for c in animation.drivers], drivers)

    def test_overlays_leave_the_shapes_alone(self) -> None:
        # Overlay pieces' free edges, weighted like the eye ring beneath them, are not an eye's or
        # the mouth's border: the head's own vertices move as they do on a head without overlays.
        plain = agent.retopo.anime_head(name="Plain", subdivisions=1)
        head = agent.retopo.anime_head(name="Head", subdivisions=1)
        count = len(mesh_of(head).vertices)
        for kind in ("TEARS", "BLUSH"):
            _ = agent.expressions.overlay(head, kind)
        names = ["eyeClosedFlatL", "eyeHappyR", "mouthTriangle"]
        for obj in (plain, head):
            _ = agent.rig.add_anime_shapes(obj, only=names)
            _ = agent.rig.add_arkit_shapes(obj, only=["eyeBlinkLeft"])
        for name in [*names, "eyeBlinkLeft"]:
            np.testing.assert_allclose(delta(head, name)[:count], delta(plain, name), atol=1e-7, err_msg=name)

    def test_anime_only_intensity_and_errors(self) -> None:
        head = agent.retopo.anime_head(name="Head", subdivisions=0)
        self.assertEqual(agent.rig.add_anime_shapes(head, only=["mouthCat"]), ["mouthCat"])
        full = delta(head, "mouthCat")
        _ = agent.rig.add_anime_shapes(head, only=["mouthCat"], intensity=0.5)
        np.testing.assert_allclose(delta(head, "mouthCat"), 0.5 * full, atol=1e-7)
        with self.assertRaisesRegex(ValueError, "eyeBlinkLeft"):
            _ = agent.rig.add_anime_shapes(head, only=["eyeBlinkLeft"])
        with self.assertRaises(ValueError):
            _ = agent.rig.add_anime_shapes(head, intensity=0.0)
        bpy.ops.mesh.primitive_uv_sphere_add()
        sculpt = bpy.context.active_object
        assert sculpt is not None
        with self.assertRaisesRegex(ValueError, "agent_landmarks"):
            _ = agent.rig.add_anime_shapes(sculpt)
        self.assertIsNone(mesh_of(sculpt).shape_keys)
        with self.assertRaises(TypeError):
            _ = agent.rig.add_anime_shapes(bpy.data.objects.new("Empty", None))

    def test_lipsync_anime(self) -> None:
        # shapes="ANIME" keys the anime mouths, and nothing else.
        head = agent.retopo.anime_head(name="Head", subdivisions=0)
        _ = agent.rig.add_arkit_shapes(head)
        _ = agent.rig.add_anime_shapes(head)
        words = [{"word": "papa", "start": 0.0, "end": 0.5}, {"word": "we", "start": 0.5, "end": 0.8},
                 {"word": "love", "start": 0.8, "end": 1.2}, {"word": "you", "start": 1.2, "end": 1.6}]
        track = agent.lipsync.track_from_alignment(words)
        result = agent.lipsync.key(head, track, shapes="ANIME")
        mouths = {"mouthTriangle", "mouthSmallO", "mouthGrinWide"}
        self.assertEqual(set(result["shapes"]), mouths)
        keys = mesh_of(head).shape_keys
        assert keys is not None and keys.animation_data is not None
        action = keys.animation_data.action
        assert action is not None
        bag = anim_utils.action_get_channelbag_for_slot(action, keys.animation_data.action_slot)
        assert bag is not None
        animated = {c.data_path for c in bag.fcurves}
        self.assertEqual(animated, {f'key_blocks["{name}"].value' for name in mouths})
        self.assertEqual(agent.lipsync.ANIME_VISEMES["AA"], {"mouthTriangle": 1.0})
        self.assertEqual(agent.lipsync.ANIME_VISEMES["MBP"], {})

    def test_lipsync_anime_errors(self) -> None:
        head = agent.retopo.anime_head(name="Head", subdivisions=0)
        _ = agent.rig.add_arkit_shapes(head)
        track = [{"start": 0.0, "end": 0.2, "viseme": "AA"}]
        with self.assertRaisesRegex(ValueError, "add_anime_shapes"):
            _ = agent.lipsync.key(head, track, shapes="ANIME")
        with self.assertRaisesRegex(ValueError, "shapes"):
            _ = agent.lipsync.key(head, track, shapes="VRM")
        with self.assertRaisesRegex(ValueError, "mapping"):
            _ = agent.lipsync.key(head, track, shapes="ANIME", mapping={"AA": {"jawOpen": 1.0}})
        with self.assertRaises(TypeError):
            _ = agent.lipsync.key(head, track, shapes=1)  # pyright: ignore[reportArgumentType]
        self.assertIsNone(mesh_of(head).shape_keys.animation_data)  # pyright: ignore[reportOptionalMemberAccess]


VIEW_5 = ("viewNose3QL", "viewNose3QR", "viewJaw3QL", "viewJaw3QR", "viewNoseProfile")


def trapezoid(yaw: float, ramp: list[float]) -> float:
    a0, a1, a2, a3 = ramp
    return max(0.0, min(1.0, (yaw - a0) / (a1 - a0), (a3 - yaw) / (a3 - a2)))


def look_from(camera: bpy.types.Object, head: bpy.types.Object, yaw: float, *, pitch: float = 10.0) -> None:
    """Put ``camera`` 1.5 m from the head at ``yaw`` degrees (positive: the head's left, +X when
    it is not turned) round from its front, ``pitch`` degrees above, looking at it."""
    centre = head.matrix_world.translation + Vector((0.0, 0.0, 0.1))
    turn = math.radians(yaw) + head.matrix_world.to_euler().z
    p = math.radians(pitch)
    camera.location = centre + 1.5 * Vector((math.sin(turn) * math.cos(p), -math.cos(turn) * math.cos(p), math.sin(p)))
    camera.rotation_euler = (centre - camera.location).to_track_quat('-Z', 'Y').to_euler()


def driven(head: bpy.types.Object, name: str) -> float:
    bpy.context.view_layer.update()
    evaluated = head.evaluated_get(bpy.context.evaluated_depsgraph_get())
    assert isinstance(evaluated.data, bpy.types.Mesh) and evaluated.data.shape_keys is not None
    return float(evaluated.data.shape_keys.key_blocks[name].value)


class ViewCorrectivesTest(unittest.TestCase):
    @staticmethod
    def head_and_camera() -> tuple[bpy.types.Object, bpy.types.Object]:
        """A template head, and a camera that is the scene's."""
        bpy.ops.wm.read_factory_settings(use_empty=True)
        head = agent.retopo.anime_head(name="Head", subdivisions=1)
        camera = bpy.data.objects.new("Cam", bpy.data.cameras.new("Cam"))
        scene = bpy.context.scene
        assert scene is not None
        scene.collection.objects.link(camera)
        scene.camera = camera
        return head, camera

    def test_view_drivers(self) -> None:
        head, camera = self.head_and_camera()
        self.assertEqual(agent.rig.add_view_correctives(head), list(VIEW_5))
        self.assertIsNone(agent.rig.drive_view_correctives(head))
        look_from(camera, head, 45.0)
        self.assertAlmostEqual(driven(head, "viewNose3QL"), 1.0, delta=0.01)
        self.assertEqual(driven(head, "viewNose3QR"), 0.0)
        look_from(camera, head, 0.0)
        for name in VIEW_5:
            self.assertEqual(driven(head, name), 0.0, name)
        look_from(camera, head, 90.0)
        self.assertAlmostEqual(driven(head, "viewNoseProfile"), 1.0, delta=0.01)
        # The head turned 30 degrees: the yaw is the head's own.
        head.rotation_euler = (0.0, 0.0, math.radians(30.0))
        bpy.context.view_layer.update()
        look_from(camera, head, -45.0)
        self.assertAlmostEqual(driven(head, "viewJaw3QR"), 1.0, delta=0.01)
        self.assertEqual(driven(head, "viewJaw3QL"), 0.0)
        # The drivers are simple expressions (no Python, no Auto Run needed), and a second
        # call replaces them.
        agent.rig.drive_view_correctives(head, camera=camera)
        keys = mesh_of(head).shape_keys
        assert keys is not None and keys.animation_data is not None
        paths = [c.data_path for c in keys.animation_data.drivers]
        self.assertEqual(sorted(paths), sorted(f'key_blocks["{name}"].value' for name in VIEW_5))
        for curve in keys.animation_data.drivers:
            assert curve.driver is not None
            self.assertTrue(curve.driver.is_simple_expression, curve.data_path)

    def test_view_table_round_trip(self) -> None:
        head, camera = self.head_and_camera()
        _ = agent.rig.add_view_correctives(head)
        agent.rig.drive_view_correctives(head)
        table = agent.rig.view_corrective_table(head)
        self.assertEqual(list(table), list(VIEW_5))
        self.assertEqual(table["viewNose3QL"], {"yaw": [15.0, 35.0, 55.0, 75.0], "side": "L"})
        self.assertEqual(table["viewJaw3QR"]["side"], "R")
        self.assertEqual(table["viewNoseProfile"]["side"], "BOTH")
        for yaw in range(-120, 125, 5):
            look_from(camera, head, float(yaw))
            for name, entry in table.items():
                side = {"L": yaw, "R": -yaw, "BOTH": abs(yaw)}[entry["side"]]
                self.assertAlmostEqual(driven(head, name), trapezoid(float(side), entry["yaw"]), delta=1e-3,
                                       msg=f"{name} at {yaw}")
        # The toon contract carries it for an engine to drive from the camera's yaw.
        _ = agent.toon.setup(head)
        self.assertEqual(agent.toon.contract(head)["view_correctives"], table)
        plain = agent.retopo.anime_head(name="Plain", subdivisions=0)
        _ = agent.toon.setup(plain)
        self.assertNotIn("view_correctives", agent.toon.contract(plain))
        self.assertEqual(agent.rig.view_corrective_table(plain), {})

    def test_view_deltas_local(self) -> None:
        head, _camera = self.head_and_camera()
        _ = agent.rig.add_view_correctives(head)
        mesh = mesh_of(head)
        allowed = np.zeros(len(mesh.vertices), dtype=bool)
        groups = {head.vertex_groups[name].index for name in ("nose", "cheek_L", "cheek_R", "jaw")}
        for v in mesh.vertices:
            allowed[v.index] = any(g.group in groups and g.weight > 0.0 for g in v.groups)
        for name in VIEW_5:
            moved = np.linalg.norm(delta(head, name), axis=1) > 1e-9
            self.assertTrue(moved.any(), name)
            self.assertFalse((moved & ~allowed).any(), f"{name} moves {int((moved & ~allowed).sum())} vertices outside")
        lm = {name: int(i) for name, i in head["agent_landmarks"].items()}
        # Seen from the left the tip slides right (toward the far cheek), and the far (right) jaw
        # angle comes in 4 mm; in profile the tip lifts 2 mm.
        self.assertLess(float(delta(head, "viewNose3QL")[lm["nose_tip"], 0]), -0.002)
        np.testing.assert_allclose(delta(head, "viewJaw3QL")[lm["jaw_angle_R"]], [0.004, 0.0, 0.0], atol=2e-4)
        self.assertLess(float(np.linalg.norm(delta(head, "viewJaw3QL")[lm["jaw_angle_L"]])), 1e-9)
        rest = key_positions(head, "Basis")
        lift = float(delta(head, "viewNoseProfile")[lm["nose_tip"]] @ head_up(head, rest))
        self.assertAlmostEqual(lift, 0.002, delta=2e-4)
        self.assertLessEqual(intersections(head, rest + delta(head, "viewNose3QL")), intersections(head, rest))

    def test_view_correctives_errors(self) -> None:
        head, _camera = self.head_and_camera()
        with self.assertRaisesRegex(ValueError, "add_view_correctives"):
            agent.rig.drive_view_correctives(head)
        _ = agent.rig.add_view_correctives(head, strength=0.5)
        with self.assertRaisesRegex(ValueError, "forward"):
            agent.rig.drive_view_correctives(head, forward=(0.0, 0.0, 1.0))
        with self.assertRaises(TypeError):
            agent.rig.drive_view_correctives(head, camera="Cam")  # pyright: ignore[reportArgumentType]
        scene = bpy.context.scene
        assert scene is not None
        scene.camera = None
        with self.assertRaisesRegex(ValueError, "camera"):
            agent.rig.drive_view_correctives(head)
        keys = mesh_of(head).shape_keys
        assert keys is not None
        self.assertIsNone(keys.animation_data)
        with self.assertRaisesRegex(ValueError, "strength"):
            _ = agent.rig.add_view_correctives(head, strength=0.0)
        bpy.ops.mesh.primitive_uv_sphere_add()
        sculpt = bpy.context.active_object
        assert sculpt is not None
        with self.assertRaisesRegex(ValueError, "agent_landmarks"):
            _ = agent.rig.add_view_correctives(sculpt)
        self.assertIsNone(mesh_of(sculpt).shape_keys)

    def test_view_correctives_check_the_groups(self) -> None:
        # The groups the correctives stay inside are checked first, by name.
        for group in ("nose", "cheek_L"):
            head, _camera = self.head_and_camera()
            head.vertex_groups.remove(head.vertex_groups[group])
            with self.assertRaisesRegex(ValueError, f"group {group}"):
                _ = agent.rig.add_view_correctives(head)
            self.assertIsNone(mesh_of(head).shape_keys)
        # A nose group painted only at full weight has no soft edge on the face to measure the
        # nose's depth from.
        head, _camera = self.head_and_camera()
        nose = head.vertex_groups["nose"]
        soft = [v.index for v in mesh_of(head).vertices
                if any(g.group == nose.index and g.weight <= 0.25 for g in v.groups)]
        self.assertGreater(len(soft), 0)
        nose.remove(soft)
        with self.assertRaisesRegex(ValueError, "nose"):
            _ = agent.rig.add_view_correctives(head)
        self.assertIsNone(mesh_of(head).shape_keys)

    def test_shapes_that_are_not_finite_are_refused(self) -> None:
        head, _camera = self.head_and_camera()
        recipes = agent.rig.face_shapes._VIEW_RECIPES  # pyright: ignore[reportPrivateUsage]
        real = recipes["viewNoseProfile"]
        recipes["viewNoseProfile"] = lambda f: np.full_like(f.co, np.nan)
        try:
            with self.assertRaisesRegex(ValueError, "viewNoseProfile"):
                _ = agent.rig.add_view_correctives(head)
        finally:
            recipes["viewNoseProfile"] = real
        self.assertIsNone(mesh_of(head).shape_keys)
        self.assertIsNone(head.get(agent.rig.face_shapes.VIEW_RECORD))


class ViewCorrectiveMinorsTest(unittest.TestCase):
    """Gap list 5's deferred minor for the view table's declaration (G30)."""

    def test_view_table_declares_its_entries(self) -> None:
        """view_corrective_table declares each entry's keys (yaw, side), as the contract does."""
        described = _result.describe(agent.rig.view_corrective_table)
        self.assertIn("yaw", described)
        self.assertIn("side", described)


if __name__ == "__main__":
    unittest.main()
