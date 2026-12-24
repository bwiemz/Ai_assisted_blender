# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# pyright: reportUninitializedInstanceVariable=false

"""RBF pose drivers, pose-space corrective shapes and their export."""

import json
import math
import tempfile
import unittest
from pathlib import Path
from typing import Any, override
from unittest import mock

import bpy
import numpy as np
from agent import _posing, skin
from agent.rig import rbf
from mathutils import Matrix, Quaternion, Vector
from test_skin import TWO_BONES, armature, mesh_object, place, pose_bones

REST = (1.0, 0.0, 0.0, 0.0)


def bend(degrees: float) -> tuple[float, float, float, float]:
    q = Quaternion((1.0, 0.0, 0.0), math.radians(degrees))
    return (q.w, q.x, q.y, q.z)


ELBOW_POSES: list[dict[str, Any]] = [
    {"name": "rest", "rotations": {}, "shape_key": None},
    {"name": "bent90", "rotations": {"upper": bend(90.0)}, "shape_key": "elbow_fix"},
]


def shape_value(obj: bpy.types.Object, name: str) -> float:
    """A shape key's value as evaluated (driven)."""
    bpy.context.view_layer.update()
    evaluated = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    assert isinstance(evaluated.data, bpy.types.Mesh) and evaluated.data.shape_keys is not None
    return evaluated.data.shape_keys.key_blocks[name].value


def key_of(obj: bpy.types.Object) -> bpy.types.Key:
    assert isinstance(obj.data, bpy.types.Mesh) and obj.data.shape_keys is not None
    return obj.data.shape_keys


def world_positions(obj: bpy.types.Object) -> np.ndarray:
    bpy.context.view_layer.update()
    return _posing.evaluated_positions(obj, world=True)


def volume(obj: bpy.types.Object, co: np.ndarray) -> float:
    assert isinstance(obj.data, bpy.types.Mesh)
    obj.data.calc_loop_triangles()
    tris = np.zeros(len(obj.data.loop_triangles) * 3, dtype=np.int32)
    obj.data.loop_triangles.foreach_get("vertices", tris)
    a, b, c = (co[tris.reshape(-1, 3)[:, k]] for k in range(3))
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0)


class PoseDriverTest(unittest.TestCase):
    body: bpy.types.Object
    arm: bpy.types.Object

    @override
    def setUp(self) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        self.body = mesh_object("Tube", [(0.2, 0.0, 2.0, 33, True)])
        self.arm = armature("Rig", TWO_BONES)
        skin.bind(self.body, self.arm)

    def set_upper(self, degrees: float, *, euler: bool = False) -> None:
        bone = pose_bones(self.arm)["upper"]
        if euler:
            bone.rotation_mode = 'XYZ'
            bone.rotation_euler = (math.radians(degrees), 0.0, 0.0)
        else:
            bone.rotation_mode = 'QUATERNION'
            bone.rotation_quaternion = bend(degrees)

    def test_driver_follows_the_elbow(self) -> None:
        result = rbf.add_pose_driver(self.arm, self.body, "elbow", ["upper"], ELBOW_POSES)
        self.assertEqual(result["shape_keys"], ["elbow_fix"])
        self.assertAlmostEqual(result["radius"], math.pi / 2, places=5)  # The mean distance between poses.
        key = key_of(self.body)
        assert key.animation_data is not None
        for curve in key.animation_data.drivers:
            assert curve.driver is not None
            self.assertTrue(curve.driver.is_simple_expression, curve.data_path)  # No Python needed.
            self.assertTrue(curve.driver.is_valid, curve.data_path)
        self.set_upper(0.0)
        self.assertAlmostEqual(shape_value(self.body, "elbow_fix"), 0.0, delta=0.02)
        self.set_upper(90.0)
        self.assertAlmostEqual(shape_value(self.body, "elbow_fix"), 1.0, delta=0.02)
        self.set_upper(45.0)
        # Half way, each pose's kernel is exp(-(pi/4 / radius)^2).
        weights = np.array(result["weights"])
        expected = float(weights[:, 1].sum()) * math.exp(-((math.pi / 4) / result["radius"]) ** 2)
        self.assertAlmostEqual(shape_value(self.body, "elbow_fix"), expected, delta=0.01)
        self.assertTrue(0.2 < expected < 0.8)
        self.set_upper(90.0, euler=True)  # Any rotation mode.
        self.assertAlmostEqual(shape_value(self.body, "elbow_fix"), 1.0, delta=0.02)
        pose_bones(self.arm)["upper"].rotation_quaternion = [-c for c in bend(90.0)]  # The same rotation.
        self.assertAlmostEqual(shape_value(self.body, "elbow_fix"), 1.0, delta=0.02)
        self.set_upper(-90.0)  # The other way is as far from bent90 as rest is.
        self.assertLess(shape_value(self.body, "elbow_fix"), 0.2)

    def test_pose_quaternion_sign_does_not_matter(self) -> None:
        flipped = [ELBOW_POSES[0], {**ELBOW_POSES[1], "rotations": {"upper": [-c for c in bend(90.0)]}}]
        rbf.add_pose_driver(self.arm, self.body, "elbow", ["upper"], flipped)
        self.set_upper(90.0)
        self.assertAlmostEqual(shape_value(self.body, "elbow_fix"), 1.0, delta=0.02)
        self.set_upper(0.0)
        self.assertAlmostEqual(shape_value(self.body, "elbow_fix"), 0.0, delta=0.02)

    def test_constraints_drive_too(self) -> None:
        rbf.add_pose_driver(self.arm, self.body, "elbow", ["upper"], ELBOW_POSES)
        data = self.arm.data
        assert isinstance(data, bpy.types.Armature)
        bpy.context.view_layer.objects.active = self.arm
        bpy.ops.object.mode_set(mode='EDIT')
        ctrl = data.edit_bones.new("ctrl")
        ctrl.head, ctrl.tail = (1.0, 0.0, 1.0), (1.0, 0.0, 2.0)
        ctrl.use_deform = False
        bpy.ops.object.mode_set(mode='OBJECT')
        bones = pose_bones(self.arm)
        copy = bones["upper"].constraints.new('COPY_ROTATION')
        assert isinstance(copy, bpy.types.CopyRotationConstraint)
        copy.target, copy.subtarget = self.arm, "ctrl"
        copy.target_space = copy.owner_space = 'LOCAL'
        bones["ctrl"].rotation_quaternion = bend(90.0)
        self.assertAlmostEqual(shape_value(self.body, "elbow_fix"), 1.0, delta=0.02)

    def test_two_bones_and_three_poses(self) -> None:
        poses = [
            {"name": "rest", "rotations": {}, "shape_key": None},
            {"name": "upper", "rotations": {"upper": bend(90.0)}, "shape_key": "a"},
            {"name": "both", "rotations": {"upper": bend(90.0), "lower": bend(-45.0)}, "shape_key": "b"},
        ]
        rbf.add_pose_driver(self.arm, self.body, "pair", ["lower", "upper"], poses,
                            kernel="INVERSE_MULTIQUADRIC")
        bones = pose_bones(self.arm)
        bones["upper"].rotation_quaternion = bend(90.0)
        self.assertAlmostEqual(shape_value(self.body, "a"), 1.0, delta=0.02)
        self.assertAlmostEqual(shape_value(self.body, "b"), 0.0, delta=0.02)
        bones["lower"].rotation_quaternion = bend(-45.0)
        self.assertAlmostEqual(shape_value(self.body, "a"), 0.0, delta=0.02)
        self.assertAlmostEqual(shape_value(self.body, "b"), 1.0, delta=0.02)

    def test_replacing_a_driver(self) -> None:
        rbf.add_pose_driver(self.arm, self.body, "elbow", ["upper"], ELBOW_POSES)
        key = key_of(self.body)
        assert key.animation_data is not None
        def state() -> tuple[list[str], list[str], int]:
            assert key.animation_data is not None
            drivers = key.animation_data.drivers
            return (sorted(c.data_path for c in drivers),
                    sorted(p for p in key.keys() if p.startswith("agent_rbf:")),  # noqa: SIM118
                    sum(len(c.driver.variables) for c in drivers if c.driver is not None))

        expected = state()
        self.assertEqual(expected[1], ["agent_rbf:elbow:p0", "agent_rbf:elbow:p0:b0", "agent_rbf:elbow:p1",
                                       "agent_rbf:elbow:p1:b0"])
        # Broken by hand (its first angle driver and its properties deleted): what is left is
        # replaced, not added to.
        first = key.animation_data.drivers.find('["agent_rbf:elbow:p0:b0"]')
        assert first is not None
        key.animation_data.drivers.remove(first)
        for prop in expected[1]:
            del key[prop]
        rbf.add_pose_driver(self.arm, self.body, "elbow", ["upper"], ELBOW_POSES)
        self.assertEqual(state(), expected)
        renamed = [ELBOW_POSES[0], {**ELBOW_POSES[1], "name": "bent"}]
        rbf.add_pose_driver(self.arm, self.body, "elbow", ["upper"], renamed, radius=1.0)
        self.assertEqual(state(), expected)  # Replaced: nothing left over from either version.
        self.assertEqual(json.loads(self.arm["agent_rbf"]["elbow"])["radius"], 1.0)
        self.set_upper(90.0)
        self.assertAlmostEqual(shape_value(self.body, "elbow_fix"), 1.0, delta=0.02)
        # Found by its drivers even when the mesh and the shape key were renamed.
        self.body.name = "Renamed"
        key.key_blocks["elbow_fix"].name = "fix_renamed"
        with tempfile.TemporaryDirectory() as folder:
            (driver,) = rbf.export_pose_drivers(self.arm, Path(folder) / "d.json")["drivers"]
        self.assertEqual((driver["mesh"], [p["curve"] for p in driver["poses"]]), ("Renamed", [None, "fix_renamed"]))
        # Replacing it then removes all of it, the renamed shape key's driver too, and drives the
        # shape key the poses name (made again).
        rbf.add_pose_driver(self.arm, self.body, "elbow", ["upper"], renamed)
        self.assertEqual(state(), expected)
        self.assertAlmostEqual(shape_value(self.body, "elbow_fix"), 1.0, delta=0.02)
        self.assertAlmostEqual(shape_value(self.body, "fix_renamed"), 0.0, delta=1e-6)

    def test_moving_a_driver_to_another_mesh(self) -> None:
        rbf.add_pose_driver(self.arm, self.body, "elbow", ["upper"], ELBOW_POSES)
        self.set_upper(90.0)
        self.assertAlmostEqual(shape_value(self.body, "elbow_fix"), 1.0, delta=0.02)
        other = mesh_object("Other", [(0.2, 0.0, 2.0, 9, True)])
        skin.bind(other, self.arm)
        rbf.add_pose_driver(self.arm, other, "elbow", ["upper"], ELBOW_POSES)
        key = key_of(self.body)
        self.assertEqual([p for p in key.keys() if p.startswith("agent_rbf")], [])  # noqa: SIM118
        self.assertTrue(key.animation_data is None or len(key.animation_data.drivers) == 0)
        self.assertAlmostEqual(shape_value(self.body, "elbow_fix"), 0.0, delta=1e-6)  # Off, not stuck on.
        self.assertAlmostEqual(shape_value(other, "elbow_fix"), 1.0, delta=0.02)

    def test_names(self) -> None:
        """Names of any length or with quotes: properties are named by index."""
        long_bones = [("l" * 60, None, (0.0, 0.0, 0.0), (0.0, 0.0, 1.0)), ("u" * 60, "l" * 60, (0.0, 0.0, 1.0),
                                                                          (0.0, 0.0, 2.0))]
        arm = armature("Long", long_bones)
        body = mesh_object("Body", [(0.2, 0.0, 2.0, 9, True)])
        skin.bind(body, arm)
        shape = 'fix "quoted" \\ back'
        poses = [ELBOW_POSES[0], {"name": "p" * 80, "rotations": {"u" * 60: bend(90.0)}, "shape_key": shape}]
        rbf.add_pose_driver(arm, body, "n" * 40, ["u" * 60], poses)
        pose_bones(arm)["u" * 60].rotation_quaternion = bend(90.0)
        self.assertAlmostEqual(shape_value(body, shape), 1.0, delta=0.02)
        with self.assertRaisesRegex(ValueError, "too long"):
            rbf.add_pose_driver(arm, body, "n" * 50, ["u" * 60], poses)
        with self.assertRaisesRegex(ValueError, "':'"):
            rbf.add_pose_driver(arm, body, "a:b", ["u" * 60], poses)
        with self.assertRaisesRegex(ValueError, "longer than 63"):
            rbf.add_pose_driver(arm, body, "x", ["u" * 60], [poses[0], {**poses[1], "shape_key": "s" * 64}])

    def test_shape_keys_have_one_driver(self) -> None:
        rbf.add_pose_driver(self.arm, self.body, "elbow", ["upper"], ELBOW_POSES)
        key = key_of(self.body)
        with self.assertRaisesRegex(ValueError, "already driven"):  # By another pose driver.
            rbf.add_pose_driver(self.arm, self.body, "other", ["upper"], ELBOW_POSES)
        self.body.shape_key_add(name="mine", from_mix=False)
        key.driver_add('key_blocks["mine"].value')
        with self.assertRaisesRegex(ValueError, "already driven"):  # By the user.
            rbf.add_pose_driver(self.arm, self.body, "other", ["upper"],
                                [ELBOW_POSES[0], {**ELBOW_POSES[1], "shape_key": "mine"}])
        with self.assertRaisesRegex(ValueError, "repeated shape keys"):
            rbf.add_pose_driver(self.arm, self.body, "other", ["upper"], [
                {**ELBOW_POSES[0], "shape_key": "a"}, {**ELBOW_POSES[1], "shape_key": "a"}])
        other = armature("Other", TWO_BONES)
        with self.assertRaisesRegex(ValueError, "already has a pose driver 'elbow' of 'Rig'"):
            rbf.add_pose_driver(other, self.body, "elbow", ["upper"], [ELBOW_POSES[0], {**ELBOW_POSES[1],
                                                                                        "shape_key": "b"}])
        self.assertEqual(sorted(key.key_blocks.keys()), ["Basis", "elbow_fix", "mine"])
        self.assertEqual(list(self.arm["agent_rbf"].keys()), ["elbow"])
        self.assertIsNone(other.get("agent_rbf"))

    def test_a_failure_while_building_leaves_nothing(self) -> None:
        self.body.shape_key_add(name="Basis", from_mix=False)
        calls = 0

        def failing(*args: Any) -> None:
            nonlocal calls
            calls += 1
            if calls == 3:
                raise RuntimeError("injected")
            original(*args)

        original = rbf._prop_variable  # pyright: ignore[reportPrivateUsage]
        with mock.patch.object(rbf, "_prop_variable", failing), self.assertRaisesRegex(RuntimeError, "injected"):
            rbf.add_pose_driver(self.arm, self.body, "elbow", ["upper"], ELBOW_POSES)
        key = key_of(self.body)
        self.assertEqual(list(key.key_blocks.keys()), ["Basis"])
        self.assertEqual([p for p in key.keys() if p.startswith("agent_rbf")], [])  # noqa: SIM118
        self.assertTrue(key.animation_data is None or len(key.animation_data.drivers) == 0)
        self.assertIsNone(self.arm.get("agent_rbf"))
        # And on a mesh without shape keys, not even the basis stays.
        bare = mesh_object("Bare", [(0.2, 0.0, 2.0, 9, True)])
        calls = 0
        with mock.patch.object(rbf, "_prop_variable", failing), self.assertRaises(RuntimeError):
            rbf.add_pose_driver(self.arm, bare, "elbow", ["upper"], ELBOW_POSES)
        assert isinstance(bare.data, bpy.types.Mesh)
        self.assertIsNone(bare.data.shape_keys)

    def test_a_failure_keeps_the_old_driver(self) -> None:
        rbf.add_pose_driver(self.arm, self.body, "elbow", ["upper"], ELBOW_POSES)
        with self.assertRaisesRegex(ValueError, "basis"):
            rbf.add_pose_driver(self.arm, self.body, "elbow", ["upper"],
                                [ELBOW_POSES[0], {**ELBOW_POSES[1], "shape_key": "Basis"}])
        self.set_upper(90.0)
        self.assertAlmostEqual(shape_value(self.body, "elbow_fix"), 1.0, delta=0.02)
        self.assertEqual(json.loads(self.arm["agent_rbf"]["elbow"])["poses"][1]["shape_key"], "elbow_fix")

    def test_bad_input(self) -> None:
        def add(poses: list[dict[str, Any]], **kwargs: Any) -> None:
            rbf.add_pose_driver(self.arm, self.body, "x", ["upper"], poses, **kwargs)

        with self.assertRaisesRegex(ValueError, "no bones nope"):
            rbf.add_pose_driver(self.arm, self.body, "x", ["nope"], ELBOW_POSES)
        with self.assertRaisesRegex(ValueError, "at least two"):
            add(ELBOW_POSES[:1])
        with self.assertRaisesRegex(ValueError, "the same"):
            add([*ELBOW_POSES, {"name": "again", "rotations": {"upper": bend(90.0)}, "shape_key": "s"}])
        with self.assertRaisesRegex(ValueError, "repeated"):
            add([ELBOW_POSES[0], {**ELBOW_POSES[1], "name": "rest"}])
        with self.assertRaisesRegex(ValueError, "name"):
            add([ELBOW_POSES[0], {k: v for k, v in ELBOW_POSES[1].items() if k != "name"}])
        with self.assertRaisesRegex(TypeError, "mapping"):
            add([ELBOW_POSES[0], ("bent", {"upper": bend(90.0)})])  # pyright: ignore[reportArgumentType]
        with self.assertRaisesRegex(ValueError, "no pose has a shape key"):
            add([ELBOW_POSES[0], {**ELBOW_POSES[1], "shape_key": None}])
        with self.assertRaisesRegex(ValueError, "not driver bones"):
            add([ELBOW_POSES[0], {**ELBOW_POSES[1], "rotations": {"lower": REST}}])
        with self.assertRaisesRegex(ValueError, "quaternion"):
            add([ELBOW_POSES[0], {**ELBOW_POSES[1], "rotations": {"upper": (1.0, 0.0)}}])
        with self.assertRaisesRegex(ValueError, "kernel"):
            add(ELBOW_POSES, kernel="CUBIC")
        with self.assertRaisesRegex(ValueError, "radius"):
            add(ELBOW_POSES, radius=0.0)
        many = [{"name": f"p{i}", "rotations": {"upper": bend(9.0 * i)}, "shape_key": f"s{i}"} for i in range(30)]
        with self.assertRaisesRegex(ValueError, "characters"):
            add(many)
        with self.assertRaises(TypeError):
            rbf.add_pose_driver(self.body, self.body, "x", ["upper"], ELBOW_POSES)
        with self.assertRaisesRegex(ValueError, "basis"):  # The name the basis would get.
            add([ELBOW_POSES[0], {**ELBOW_POSES[1], "shape_key": "Basis"}])
        # Nothing was made.
        assert isinstance(self.body.data, bpy.types.Mesh)
        self.assertIsNone(self.body.data.shape_keys)
        self.assertIsNone(self.arm.get("agent_rbf"))


class CorrectiveTest(unittest.TestCase):

    @override
    def setUp(self) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)

    def posed(self, body: bpy.types.Object, arm: bpy.types.Object, degrees: float) -> tuple[np.ndarray, np.ndarray]:
        with _posing.posing(arm, body) as apply:
            apply({"upper": Quaternion((1.0, 0.0, 0.0), math.radians(degrees)).to_matrix()})
            return (_posing.evaluated_positions(body, world=True), _posing.evaluated_normals(body, world=True))

    def test_lands_on_the_target(self) -> None:
        for moved in (False, True):
            with self.subTest(moved=moved):
                bpy.ops.wm.read_factory_settings(use_empty=True)
                body = mesh_object("Tube", [(0.2, 0.0, 2.0, 33, True)])
                arm_matrix = None
                if moved:
                    place(body, Matrix.Translation((0.5, 0.0, 0.0)) @ Matrix.Rotation(0.3, 4, 'Z') @ Matrix.Scale(2.0, 4))
                    arm_matrix = Matrix.Translation((0.0, 1.0, 0.0)) @ Matrix.Rotation(-0.4, 4, 'X') @ Matrix.Scale(0.5, 4)
                arm = armature("Rig", TWO_BONES, matrix=arm_matrix)
                skin.bind(body, arm)
                co, normals = self.posed(body, arm, 60.0)
                target = co + 0.01 * normals
                block = rbf.make_corrective(body, arm, {"upper": bend(60.0)}, "fix", target)
                self.assertEqual(block.name, "fix")
                block.value = 1.0
                after, _normals = self.posed(body, arm, 60.0)
                np.testing.assert_allclose(after, target, atol=1e-4)
                self.assertNotIn("agent_probe", key_of(body).key_blocks)
                # Remaking it (while it is on) gives the same shape, not a doubled one.
                rbf.make_corrective(body, arm, {"upper": bend(60.0)}, "fix", target)
                after, _normals = self.posed(body, arm, 60.0)
                np.testing.assert_allclose(after, target, atol=1e-4)

    def test_the_active_shape_key_stays(self) -> None:
        # sculpt.stroke paints the active key: making correctives must not move it.
        body = mesh_object("Tube", [(0.2, 0.0, 2.0, 33, True)])
        arm = armature("Rig", TWO_BONES)
        skin.bind(body, arm)
        _ = body.shape_key_add(name="Basis", from_mix=False)
        _ = body.shape_key_add(name="Smile", from_mix=False)
        _ = body.shape_key_add(name="Frown", from_mix=False)
        body.active_shape_key_index = 1
        co, normals = self.posed(body, arm, 60.0)
        _ = rbf.make_corrective(body, arm, {"upper": bend(60.0)}, "fix", co + 0.01 * normals)
        self.assertEqual(body.active_shape_key_index, 1)
        rbf.add_pose_driver(arm, body, "elbow", ["upper"], ELBOW_POSES)
        self.assertEqual(body.active_shape_key_index, 1)

    def test_with_the_pose_driver(self) -> None:
        body = mesh_object("Tube", [(0.2, 0.0, 2.0, 33, True)])
        arm = armature("Rig", TWO_BONES)
        skin.bind(body, arm)
        rbf.add_pose_driver(arm, body, "elbow", ["upper"], ELBOW_POSES)
        rest = world_positions(body)
        bent, _normals = self.posed(body, arm, 90.0)  # The driven shape is still empty.
        lift = np.array([0.0, 0.0, 0.05])
        block = rbf.make_corrective(body, arm, {"upper": bend(90.0)}, "elbow_fix", lambda p: p + lift)
        self.assertFalse(block.mute)
        np.testing.assert_allclose(world_positions(body), rest, atol=1e-3)  # Driven to 0 at rest.
        pose_bones(arm)["upper"].rotation_quaternion = bend(90.0)
        self.assertAlmostEqual(shape_value(body, "elbow_fix"), 1.0, delta=0.02)
        np.testing.assert_allclose(world_positions(body), bent + lift, atol=2e-3)

    def test_volume_fix(self) -> None:
        body = mesh_object("Tube", [(0.2, 0.0, 2.0, 65, True)])
        arm = armature("Rig", TWO_BONES)
        skin.bind(body, arm)
        assert isinstance(body.data, bpy.types.Mesh)
        group = body.vertex_groups.new(name="elbow")
        for v in body.data.vertices:
            if abs(v.co.z - 1.0) < 0.4:
                group.add([v.index], 1.0, 'REPLACE')
        half = mesh_object("Half", [(0.2, 0.0, 2.0, 65, True)])  # The group on one side only.
        skin.bind(half, arm)
        half_group = half.vertex_groups.new(name="elbow")
        assert isinstance(half.data, bpy.types.Mesh)
        outside = [v.index for v in half.data.vertices if not (abs(v.co.z - 1.0) < 0.4 and v.co.x > 0.0)]
        half_group.add([v.index for v in half.data.vertices if v.index not in set(outside)], 1.0, 'REPLACE')
        shape, basis = np.zeros(len(half.data.vertices) * 3), np.zeros(len(half.data.vertices) * 3)
        rbf.volume_fix(half, arm, {"upper": bend(100.0)}, "elbow").data.foreach_get("co", shape)
        key_of(half).reference_key.data.foreach_get("co", basis)
        moved = np.linalg.norm((shape - basis).reshape(-1, 3)[outside], axis=1)
        self.assertLess(float(moved.max()), 1e-6)  # Outside the group nothing moves.
        rest_volume = volume(body, world_positions(body))
        bent, _normals = self.posed(body, arm, 100.0)
        block = rbf.volume_fix(body, arm, {"upper": bend(100.0)}, "elbow")
        self.assertEqual(block.name, "elbow_volume")
        block.value = 1.0
        fixed, _normals = self.posed(body, arm, 100.0)
        lost, after = rest_volume - volume(body, bent), rest_volume - volume(body, fixed)
        self.assertGreater(lost, 0.05 * rest_volume)  # Linear blend skinning collapses the joint.
        self.assertLess(abs(after), 0.2 * lost)
        # Again (with the fix on): measured without it, so the same shape, not a doubled one.
        first, again = np.zeros(len(body.data.vertices) * 3), np.zeros(len(body.data.vertices) * 3)
        block.data.foreach_get("co", first)
        rbf.volume_fix(body, arm, {"upper": bend(100.0)}, "elbow").data.foreach_get("co", again)
        np.testing.assert_allclose(again, first, atol=1e-5)

    def test_bad_input(self) -> None:
        body = mesh_object("Tube", [(0.2, 0.0, 2.0, 9, True)])
        arm = armature("Rig", TWO_BONES)
        skin.bind(body, arm)
        co, _normals = self.posed(body, arm, 30.0)
        upper = {"upper": bend(30.0)}

        def wrong(p: np.ndarray) -> np.ndarray:
            return p[:-1]

        with self.assertRaisesRegex(ValueError, "no bones nope"):
            rbf.make_corrective(body, arm, {"nope": REST}, "fix", co)
        with self.assertRaisesRegex(ValueError, "positions"):
            rbf.make_corrective(body, arm, upper, "fix", co[:-1])
        with self.assertRaisesRegex(ValueError, "positions"):  # Found once posed.
            rbf.make_corrective(body, arm, upper, "fix", wrong)
        with self.assertRaisesRegex(ValueError, "not finite"):
            rbf.make_corrective(body, arm, upper, "fix", co * np.nan)
        with self.assertRaisesRegex(ValueError, "basis"):
            rbf.make_corrective(body, arm, upper, "Basis", co)
        with self.assertRaisesRegex(ValueError, "no vertex group"):
            rbf.volume_fix(body, arm, upper, "nope")
        with self.assertRaises(TypeError):
            rbf.make_corrective(arm, arm, {}, "fix", co)
        assert isinstance(body.data, bpy.types.Mesh)
        self.assertIsNone(body.data.shape_keys)  # Nothing was made, not even a basis.
        # Nor with shape keys, and existing ones keep their settings.
        body.shape_key_add(name="Basis", from_mix=False)
        other = body.shape_key_add(name="other", from_mix=False)
        relative = body.shape_key_add(name="relative", from_mix=False)
        relative.relative_key = other
        limited = body.shape_key_add(name="limited", from_mix=False)
        limited.vertex_group = body.vertex_groups[0].name
        with self.assertRaisesRegex(ValueError, "positions"):
            rbf.make_corrective(body, arm, upper, "fix", wrong)
        with self.assertRaisesRegex(ValueError, "relative to 'other'"):
            rbf.make_corrective(body, arm, upper, "relative", co)
        with self.assertRaisesRegex(ValueError, "vertex group"):
            rbf.make_corrective(body, arm, upper, "limited", co)
        self.assertEqual(list(key_of(body).key_blocks.keys()), ["Basis", "other", "relative", "limited"])
        self.assertFalse(any(block.mute for block in key_of(body).key_blocks))


class ExportTest(unittest.TestCase):

    def test_export(self) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        body = mesh_object("Tube", [(0.2, 0.0, 2.0, 9, True)])
        arm = armature("Rig", TWO_BONES)
        skin.bind(body, arm)
        rbf.add_pose_driver(arm, body, "elbow", ["upper"], ELBOW_POSES)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "drivers.json"
            result = rbf.export_pose_drivers(arm, path)
            self.assertEqual(json.loads(path.read_text()), result)
        self.assertEqual((result["format"], result["version"], result["armature"]), ("agent_rbf", 1, "Rig"))
        self.assertIn("ue_rotations", result["conventions"])
        (driver,) = result["drivers"]
        self.assertEqual((driver["name"], driver["mesh"], driver["driver_bones"]), ("elbow", "Tube", ["upper"]))
        self.assertEqual([p["curve"] for p in driver["poses"]], [None, "elbow_fix"])
        np.testing.assert_allclose(driver["poses"][1]["rotations"]["upper"], bend(90.0), atol=1e-6)
        # 90 degrees about the bone's X axis, which for this upright bone is world +X. Mirroring Y
        # (Blender to UE) makes it -90 degrees about X: (X, Y, Z, W) = (-sin 45, 0, 0, cos 45).
        x, y, z, w = driver["poses"][1]["ue_rotations"]["upper"]
        self.assertAlmostEqual(x, -math.sin(math.pi / 4), places=5)
        self.assertAlmostEqual(w, math.cos(math.pi / 4), places=5)
        self.assertAlmostEqual(y, 0.0, places=5)
        self.assertAlmostEqual(z, 0.0, places=5)
        self.assertEqual(len(driver["weights"]), 2)

    def test_export_generic_bone(self) -> None:
        """A bone in no special direction, rolled: its local X axis (the axis of the posed
        rotation) in armature space, mirrored in Y: (X, Y, Z, W) = (-s ax, s ay, -s az, c)."""
        bpy.ops.wm.read_factory_settings(use_empty=True)
        body = mesh_object("Tube", [(0.2, 0.0, 2.0, 9, True)])
        arm = armature("Rig", [("bone", None, (0.0, 0.0, 0.0), (0.3, 0.5, 0.8))])
        data = arm.data
        assert isinstance(data, bpy.types.Armature)
        bpy.context.view_layer.objects.active = arm
        bpy.ops.object.mode_set(mode='EDIT')
        data.edit_bones["bone"].roll = 0.7
        bpy.ops.object.mode_set(mode='OBJECT')
        rbf.add_pose_driver(arm, body, "elbow", ["bone"], [
            {"name": "rest", "rotations": {}, "shape_key": None},
            {"name": "bent", "rotations": {"bone": bend(90.0)}, "shape_key": "fix"}])
        with tempfile.TemporaryDirectory() as folder:
            (driver,) = rbf.export_pose_drivers(arm, Path(folder) / "d.json")["drivers"]
        ax, ay, az = (data.bones["bone"].matrix_local.to_3x3() @ Vector((1.0, 0.0, 0.0))).normalized().to_tuple()
        self.assertGreater(min(abs(ax), abs(ay), abs(az)), 0.1)  # No axis is trivially zero.
        s, c = math.sin(math.pi / 4), math.cos(math.pi / 4)
        np.testing.assert_allclose(driver["poses"][1]["ue_rotations"]["bone"], [-s * ax, s * ay, -s * az, c],
                                   atol=1e-5)


if __name__ == "__main__":
    unittest.main()
