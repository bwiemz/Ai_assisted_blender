# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""A rig's retarget chains for an engine's IK rig and Control Rig (``agent.rig.export_chains``)."""

import json
import tempfile
import unittest
from pathlib import Path
from typing import Any, cast, override

import bpy
from agent import export, rig
from mathutils import Vector
from test_rig_physics import mannequin


def chain(data: dict[str, Any], name: str) -> dict[str, Any]:
    """The chain ``name`` of ``export_chains``' ``data``."""
    return next(c for c in cast(list[dict[str, Any]], data["chains"]) if c["name"] == name)


class ExportChainsTest(unittest.TestCase):

    @override
    def setUp(self) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)

    def test_export_chains_of_the_mannequin(self) -> None:
        arm, _ = mannequin()
        data = rig.export_chains(arm)
        self.assertEqual((data["format"], data["version"], data["target"], data["root"]),
                         ("agent.chains", 1, "UE5", "pelvis"))
        names = [c["name"] for c in data["chains"]]
        self.assertEqual(names[:4], ["Spine", "Neck", "Head", "LeftClavicle"])
        for name in ("LeftArm", "RightArm", "LeftLeg", "RightLeg", "LeftToe", "RightToe", "LeftThumb", "RightPinky"):
            self.assertIn(name, names)
        self.assertEqual(len(names), len(set(names)))
        self.assertEqual(chain(data, "Spine"), {"name": "Spine", "kind": "body", "start": "spine_01", "end": "spine_05"})
        self.assertEqual(chain(data, "Head"), {"name": "Head", "kind": "body", "start": "head", "end": "head"})
        self.assertEqual(chain(data, "LeftArm"), {"name": "LeftArm", "kind": "limb", "start": "upperarm_l",
                                                  "mid": "lowerarm_l", "end": "hand_l", "goal": "hand_l"})
        self.assertEqual(chain(data, "RightLeg"), {"name": "RightLeg", "kind": "limb", "start": "thigh_r",
                                                   "mid": "calf_r", "end": "foot_r", "goal": "foot_r"})
        self.assertEqual(chain(data, "LeftIndex"), {"name": "LeftIndex", "kind": "finger", "start": "index_01_l",
                                                    "end": "index_03_l"})
        bones = cast(bpy.types.Armature, arm.data).bones
        for item in data["chains"]:
            for key in ("start", "mid", "end"):
                if key in item:
                    self.assertTrue(bones[item[key]].use_deform, f"{item['name']}.{key}")
        # Each chain's start is its end or one of its end's parents.
        for item in data["chains"]:
            end = bones[item["end"]]
            self.assertIn(item["start"], [end.name, *(b.name for b in end.parent_recursive)])

    def test_export_chains_writes_the_file(self) -> None:
        arm, _ = mannequin()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "Hero.chains.json"
            data = rig.export_chains(arm, str(path))
            self.assertEqual(json.loads(path.read_text(encoding="utf-8")), data)

    def test_export_chains_with_springs(self) -> None:
        arm, _ = mannequin()
        world = arm.matrix_world
        head = world @ cast(bpy.types.Armature, arm.data).bones["head"].head_local
        bones = rig.add_chain(arm, "tail", [head + Vector((0.0, 0.1, 0.0)), head + Vector((0.0, 0.2, -0.1)),
                                            head + Vector((0.0, 0.3, -0.2))], "head")
        # The spring's joints: its bones and the tip joint marking where it ends (written as bones too).
        joints = rig.set_spring(arm, bones, rig.SpringSettings(), name="tail")
        data = rig.export_chains(arm)
        self.assertEqual(chain(data, "Spring_tail"), {"name": "Spring_tail", "kind": "spring", "start": joints[0],
                                                      "end": joints[-1]})
        self.assertEqual((joints[0], joints[-1]), (bones[0], f"{bones[-1]}_tip"))
        self.assertNotIn("Spring_tail", [c["name"] for c in rig.export_chains(arm, springs=False)["chains"]])

    def test_export_chains_refuses(self) -> None:
        arm, body = mannequin()
        with self.assertRaisesRegex(TypeError, "armature"):
            _ = rig.export_chains(body)
        with self.assertRaisesRegex(TypeError, "filepath"):
            _ = rig.export_chains(arm, cast(Any, 3))
        with self.assertRaisesRegex(TypeError, "springs"):
            _ = rig.export_chains(arm, springs=cast(Any, "yes"))
        # A chain bone the export leaves out (not a deform bone) is named, and nothing is written.
        cast(bpy.types.Armature, arm.data).bones["hand_l"].use_deform = False
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "Hero.chains.json"
            with self.assertRaisesRegex(ValueError, "hand_l"):
                _ = rig.export_chains(arm, str(path))
            self.assertFalse(path.exists())

    def test_export_asset_chains(self) -> None:
        arm, body = mannequin()
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(ValueError, "chains"):
                _ = export.export_asset([body], target="UNITY", out_dir=folder, lods=False, chains=True)
            with self.assertRaisesRegex(TypeError, "chains"):
                _ = export.export_asset([body], target="UE5", out_dir=folder, lods=False, chains=cast(Any, "yes"))
            manifest = export.export_asset([body], target="UE5", out_dir=folder, lods=False, chains=True)
            self.assertEqual(manifest["chains"], f"{manifest['name']}.chains.json")
            written = json.loads((Path(folder) / manifest["chains"]).read_text(encoding="utf-8"))
            self.assertEqual(written, rig.export_chains(arm, springs=False))
            self.assertTrue(export.verify(manifest["manifest_path"])["ok"])
            # A manifest whose chains file is outside its folder is refused, as its other files are.
            path = Path(manifest["manifest_path"])
            listed = json.loads(path.read_text(encoding="utf-8"))
            _ = path.write_text(json.dumps({**listed, "chains": "../Hero.chains.json"}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "chains"):
                _ = export.verify(str(path))
            _ = path.write_text(json.dumps(listed), encoding="utf-8")
            # Exported again without chains: neither the key nor the file is left.
            again = export.export_asset([body], target="UE5", out_dir=folder, lods=False)
            self.assertNotIn("chains", again)
            self.assertFalse((Path(folder) / manifest["chains"]).exists())

    def test_export_asset_chains_of_a_static_mesh(self) -> None:
        bpy.ops.mesh.primitive_cube_add()
        cube = cast(bpy.types.Object, bpy.context.active_object)
        with tempfile.TemporaryDirectory() as folder, self.assertRaisesRegex(ValueError, "chains"):
            _ = export.export_asset([cube], target="UE5", out_dir=folder, lods=False, chains=True)


if __name__ == "__main__":
    unittest.main()
