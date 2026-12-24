# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# pyright: reportUninitializedInstanceVariable=false

"""UE5 skeletons in centimetres with unit-scale bones: ``agent.export.export_asset(unit_bones=True)``."""

import importlib
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from typing import Any, cast, override
from unittest import mock

import bpy
import numpy as np
from agent import export
from agent.export import engines
from agent.export._read import read  # the files' own nodes, as verify reads them
from test_export_engines import checks_of, crate, rig_and_body


def lift(rig: bpy.types.Object) -> bpy.types.Action:
    """An action raising ``root`` 0.2 m and turning ``arm`` about X over frames 1-21, then unassigned:
    translation keys as well as rotation ones (on the root: Blender's FBX importer connects a bone
    whose head is on its parent's tail, which then ignores its location)."""
    data = rig.animation_data or rig.animation_data_create()
    assert data is not None and rig.pose is not None
    action = bpy.data.actions.new("Lift")
    action.use_fake_user = True
    data.action = action
    root, arm = rig.pose.bones["root"], rig.pose.bones["arm"]
    arm.rotation_mode = 'XYZ'
    for frame, rise, angle in ((1, 0.0, 0.0), (11, 0.2, 0.6), (21, 0.0, 0.0)):
        root.location = (0.0, rise, 0.0)  # bone space: +Y along the bone (up)
        arm.rotation_euler = (angle, 0.0, 0.0)
        _ = root.keyframe_insert("location", frame=frame)
        _ = arm.keyframe_insert("rotation_euler", frame=frame)
    data.action = None
    root.location = (0.0, 0.0, 0.0)
    arm.rotation_euler = (0.0, 0.0, 0.0)
    return action


def bone_places(path: Path, frames: tuple[int, ...]) -> dict[tuple[int, str], np.ndarray]:
    """Import ``path`` with Blender's FBX importer into an empty scene: each bone's head and tail in
    world space at each of ``frames`` (the importer starts an animation on frame 2)."""
    _ = bpy.ops.wm.read_factory_settings(use_empty=True)
    _ = bpy.ops.import_scene.fbx(filepath=str(path))
    armature = next(o for o in bpy.context.scene.objects if o.type == 'ARMATURE')
    assert armature.pose is not None
    places: dict[tuple[int, str], np.ndarray] = {}
    for frame in frames:
        bpy.context.scene.frame_set(frame)
        posed = armature.evaluated_get(bpy.context.evaluated_depsgraph_get())
        assert posed.pose is not None
        for bone in posed.pose.bones:
            places[frame, bone.name] = np.array([posed.matrix_world @ bone.head, posed.matrix_world @ bone.tail])
    return places


def action_keys(action: bpy.types.Action) -> list[tuple[float, ...]]:
    """Every key of ``action``, as stored."""
    return [p.co.to_tuple() for layer in action.layers for strip in layer.strips
            for bag in cast(Any, strip).channelbags for c in bag.fcurves for p in c.keyframe_points]


def fbx_utils() -> Any:
    """The FBX exporter's ``fbx_utils``, whose object wrapper the export patches for a while."""
    return importlib.import_module("io_scene_fbx.fbx_utils")


class UnitBonesTest(unittest.TestCase):
    folder: Path

    @override
    def setUp(self) -> None:
        _ = bpy.ops.wm.read_factory_settings(use_empty=True)
        self.folder = Path(tempfile.mkdtemp(prefix="agent_unit_bones_test_"))
        self.addCleanup(shutil.rmtree, self.folder, True)

    def export_both(self) -> tuple[dict[str, Any], dict[str, Any]]:
        """The same rig, body and Lift exported as before and with unit bones."""
        rig, body = rig_and_body()
        _ = lift(rig)
        plain = export.export_asset([body], target="UE5", out_dir=str(self.folder / "plain"), lods=False,
                                    animations=["Lift"])
        unit = export.export_asset([body], target="UE5", out_dir=str(self.folder / "unit"), lods=False,
                                   animations=["Lift"], unit_bones=True)
        return plain, unit

    def test_manifest_and_verify(self) -> None:
        """The manifest says so (units.unit_bones) and records the armature node's scale as 1, which
        the import script gives the animations; verify reads every bone at scale 1 from the files."""
        plain, unit = self.export_both()
        self.assertEqual(unit["units"], {"per_meter": 100.0, "unit_bones": True})
        self.assertEqual(plain["units"], {"per_meter": 100.0})
        for item in unit["files"]:
            self.assertAlmostEqual(item["armature_scale"], 1.0, places=6)
        report = export.verify(unit["manifest_path"])
        self.assertTrue(report["ok"], report["failed"])
        for item in unit["files"]:
            check = checks_of(report, item["path"], "unit bones")
            self.assertTrue(check["ok"], check)
            self.assertAlmostEqual(checks_of(report, item["path"], "armature scale")["found"], 1.0, places=4)
        self.assertFalse([c for c in export.verify(plain["manifest_path"])["checks"] if c["check"] == "unit bones"])

    def test_verify_fails_a_scaled_skeleton_said_to_be_unit(self) -> None:
        """A manifest claiming unit bones for a file whose root carries the unit scale fails verify."""
        plain, _ = self.export_both()
        path = Path(plain["manifest_path"])
        held = json.loads(path.read_text())
        held["units"]["unit_bones"] = True
        _ = path.write_text(json.dumps(held))
        report = export.verify(str(path))
        check = checks_of(report, plain["files"][0]["path"], "unit bones")
        self.assertFalse(check["ok"])
        self.assertAlmostEqual(check["found"], 100.0, places=3)

    def test_bones_hold_centimetres_in_the_file(self) -> None:
        """Every bone keeps its place in the file's scene; its translations are 100 times the plain
        file's and no node above or in the skeleton is scaled."""
        plain, unit = self.export_both()
        before = read(self.folder / "plain" / plain["files"][0]["path"])
        after = read(self.folder / "unit" / unit["files"][0]["path"])
        self.assertEqual(before.unit_scale, after.unit_scale)
        for index in before.bones():
            name = before.nodes[index].name
            (other,) = after.named(name)
            np.testing.assert_allclose(after.world(other)[:3, 3], before.world(index)[:3, 3], atol=1e-3)
            np.testing.assert_allclose(after.nodes[other].local[:3, 3], 100.0 * before.nodes[index].local[:3, 3],
                                       atol=1e-3)
            scale = np.linalg.norm(after.world(other)[:3, :3], axis=0)
            np.testing.assert_allclose(scale, 1.0, atol=1e-6)
        (node,) = after.named("Armature")
        np.testing.assert_allclose(np.linalg.norm(after.nodes[node].local[:3, :3], axis=0), 1.0, atol=1e-6)

    def test_animation_plays_as_before(self) -> None:
        """Blender's own importer poses both skeletons alike on every keyed frame: the animation's
        translation keys moved into centimetres with the rest pose."""
        plain, _ = self.export_both()
        frames = (2, 7, 12, 22)
        clip = plain["animations"][0]["file"]
        before = bone_places(self.folder / "plain" / clip, frames)
        after = bone_places(self.folder / "unit" / clip, frames)
        self.assertEqual(sorted(before), sorted(after))
        for key, place in before.items():
            np.testing.assert_allclose(after[key], place, atol=1e-4, err_msg=str(key))
        self.assertGreater(float(np.linalg.norm(before[12, "spine"][0] - before[2, "spine"][0])), 0.15)
        self.assertGreater(float(np.linalg.norm(before[12, "arm"][1] - before[2, "arm"][1])), 0.1)

    def test_mesh_binds_as_before(self) -> None:
        """The mesh file's rest skeleton and skinned mesh import into the same places."""
        plain, unit = self.export_both()
        before = bone_places(self.folder / "plain" / plain["files"][0]["path"], (1,))
        after = bone_places(self.folder / "unit" / unit["files"][0]["path"], (1,))
        for key, place in before.items():
            np.testing.assert_allclose(after[key], place, atol=1e-4, err_msg=str(key))

    def test_scene_and_exporter_unchanged(self) -> None:
        """The rig's bones, pose and action are as they were, and the exporter is put back, also when
        writing a file fails."""
        original = fbx_utils().ObjectWrapper.fbx_object_matrix
        rig, body = rig_and_body()
        action = lift(rig)
        assert isinstance(rig.data, bpy.types.Armature)
        heads = [b.head_local.to_tuple() for b in rig.data.bones]
        keys = action_keys(action)
        _ = export.export_asset([body], target="UE5", out_dir=str(self.folder / "unit"), lods=False,
                                animations=["Lift"], unit_bones=True)
        self.assertIs(fbx_utils().ObjectWrapper.fbx_object_matrix, original)
        self.assertEqual([b.head_local.to_tuple() for b in rig.data.bones], heads)
        self.assertEqual(rig.scale.to_tuple(), (1.0, 1.0, 1.0))
        self.assertEqual(action_keys(action), keys)
        self.assertTrue(keys)
        with (mock.patch.object(engines, "_wrote", side_effect=RuntimeError("the disk is full")),
              self.assertRaises(RuntimeError)):
            _ = export.export_asset([body], target="UE5", out_dir=str(self.folder / "failed"), lods=False,
                                    animations=False, unit_bones=True)
        self.assertIs(fbx_utils().ObjectWrapper.fbx_object_matrix, original)

    def test_refusals(self) -> None:
        """Only a bool, only UE5, only a skeleton, only a uniformly scaled rig; nothing is written."""
        rig, body = rig_and_body()
        with self.assertRaisesRegex(TypeError, "unit_bones"):
            _ = export.export_asset([body], target="UE5", out_dir=str(self.folder / "a"), lods=False,
                                    unit_bones=cast_any("yes"))
        with self.assertRaisesRegex(ValueError, "unit_bones"):
            _ = export.export_asset([body], target="UNITY", out_dir=str(self.folder / "b"), lods=False,
                                    unit_bones=True)
        with self.assertRaisesRegex(ValueError, "unit_bones"):
            _ = export.export_asset([crate()], target="UE5", out_dir=str(self.folder / "c"), lods=False,
                                    unit_bones=True)
        rig.scale = (1.0, 1.0, 2.0)
        with self.assertRaisesRegex(ValueError, "uniform"):
            _ = export.export_asset([body], target="UE5", out_dir=str(self.folder / "d"), lods=False,
                                    unit_bones=True)
        self.assertFalse([p for p in self.folder.iterdir() if p.name in {"a", "b", "c", "d"}])


def cast_any(value: object) -> Any:
    """``value`` as any type: a wrong input, as an MCP caller could send it."""
    return value


if __name__ == "__main__":
    unittest.main()
