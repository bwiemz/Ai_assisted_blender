# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""``agent.ingest.ingest``: a generated mesh to a rigged, textured game character in one call."""

import json
import math
import tempfile
import time
import unittest
from pathlib import Path
from typing import Any, override
from unittest import mock

import agent
import bpy
import ingest_fixtures as fx
import numpy as np
import numpy.typing as npt
from agent.ingest import pipeline
from mathutils import Matrix

#: Bones of the UE5 mannequin every rig must have.
MANNEQUIN = {"root", "pelvis", "spine_01", "spine_05", "neck_01", "head", "clavicle_l", "upperarm_r", "lowerarm_l",
             "hand_r", "thigh_l", "calf_r", "foot_l", "ball_r"}


def mesh_of(obj: bpy.types.Object) -> bpy.types.Mesh:
    mesh = obj.data
    assert isinstance(mesh, bpy.types.Mesh)
    return mesh


def positions(obj: bpy.types.Object) -> npt.NDArray[np.float64]:
    mesh = mesh_of(obj)
    co = np.zeros(len(mesh.vertices) * 3, dtype=np.float64)
    mesh.vertices.foreach_get("co", co)
    return co.reshape(-1, 3)


def face_values(obj: bpy.types.Object, name: str) -> npt.NDArray[np.int32]:
    attribute = next(a for a in mesh_of(obj).attributes if a.name == name)
    assert isinstance(attribute, bpy.types.IntAttribute)
    values = np.zeros(len(mesh_of(obj).polygons), dtype=np.int32)
    attribute.data.foreach_get("value", values)
    return values


class IngestPipelineTest(unittest.TestCase):
    folder: Path = Path()

    @override
    def setUp(self) -> None:
        _ = bpy.ops.wm.read_factory_settings(use_empty=True)
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def generated_glb(self) -> Path:
        """The fixture humanoid as a generator might send it: lying down, turned, in centimetres."""
        body = fx.humanoid(resolution=0.008)
        body.matrix_world = (Matrix.Rotation(math.radians(90.0), 4, "X") @ Matrix.Rotation(math.radians(30.0), 4, "Z")
                             @ Matrix.Scale(100.0, 4))
        path = self.folder / "generated.glb"
        fx.export_glb([body], path)
        _ = bpy.ops.wm.read_factory_settings(use_empty=True)
        return path

    def test_pipeline_on_synthetic_generated_mesh(self) -> None:
        source = self.generated_glb()
        predicted: set[str] = set()
        writes = pipeline._writes  # pyright: ignore[reportPrivateUsage]

        def spy(step: str, run: Any) -> set[str]:
            names = writes(step, run)
            predicted.update(names)
            return names

        start = time.perf_counter()
        with mock.patch.object(pipeline, "_writes", spy):
            result = agent.ingest.ingest(source, out_dir=str(self.folder / "out"), height=1.7, target_faces=4000,
                                         name="Hero")
        seconds = time.perf_counter() - start
        # A failed step deletes only the files _writes names: every file the steps wrote must be one.
        self.assertEqual({path.name for path in (self.folder / "out").iterdir()}, predicted)
        self.assertIsNone(result["failed_step"], result["steps"].get(result["failed_step"] or "", {}))
        self.assertEqual(list(result["steps"]), list(agent.ingest.STEPS))
        for step in agent.ingest.STEPS:
            self.assertIn("seconds", result["steps"][step], step)
        _ = json.dumps(result["steps"])  # plain data, for MCP callers

        obj = result["object"]
        self.assertEqual(obj.name, "Hero_retopo")
        self.assertEqual(result["parts"], [obj])
        sizes = np.zeros(len(mesh_of(obj).polygons), dtype=np.int32)
        mesh_of(obj).polygons.foreach_get("loop_total", sizes)
        self.assertGreaterEqual(float((sizes == 4).mean()), 0.95)
        self.assertLessEqual(abs(len(sizes) - 4000), 1000)
        self.assertAlmostEqual(obj.dimensions.z, 1.7, delta=0.03)

        health = result["health"]
        self.assertEqual(health["non_manifold_edges"], 0)
        self.assertEqual(health["uv"]["overlapping_faces"], 0, result["steps"]["uv"]["result"])
        self.assertLess(result["steps"]["transfer"]["result"]["Hero_retopo"]["missed_texels"], 0.02)
        self.assertTrue(Path(result["snapshot"]["filepath"]).is_file())

        rig = bpy.data.objects["Hero_rig"]
        assert isinstance(rig.data, bpy.types.Armature)
        self.assertLessEqual(MANNEQUIN, {bone.name for bone in rig.data.bones})
        self.assertEqual(agent.skin.check_weights(obj, rig)["unnormalized_verts"], 0)

        # The material shows the de-lit colour; the generated mesh is kept, hidden.
        material = mesh_of(obj).materials[0]
        assert material is not None and material.node_tree is not None
        images = [getattr(node, "image", None) for node in material.node_tree.nodes if node.type == 'TEX_IMAGE']
        self.assertEqual([image.name for image in images if image is not None], ["Hero_retopo_base_color_delit"])
        self.assertTrue(bpy.data.objects["Hero"].hide_get())
        self.assertLess(seconds, 120.0)

    def test_failed_step_rolls_back(self) -> None:
        out = str(self.folder / "out")
        after_segment = agent.ingest.ingest(fx.humanoid(name="A"), out_dir=out,
                                            steps=("clean", "normalize", "symmetry", "segment"))
        self.assertIsNone(after_segment["failed_step"])
        objects = {obj.name for obj in bpy.data.objects}

        def failing(run: Any) -> Any:
            _ = pipeline._retopo(run)  # pyright: ignore[reportPrivateUsage]
            raise RuntimeError("it went wrong")

        with mock.patch.dict(pipeline._RUN, {"retopo": failing}):  # pyright: ignore[reportPrivateUsage]
            failed = agent.ingest.ingest(fx.humanoid(name="B"), out_dir=out, target_faces=1000)
        self.assertEqual(failed["failed_step"], "retopo")
        self.assertRegex(failed["steps"]["retopo"]["error"], "it went wrong")
        for step in agent.ingest.STEPS[agent.ingest.STEPS.index("retopo") + 1:-1]:
            self.assertIn("skipped", failed["steps"][step], step)
        self.assertTrue(any("retopo" in warning for warning in failed["warnings"]))
        # The check still reports on what was made before the failure: a refused rig, say, after
        # minutes of seams, comes back with its health and sheet.
        self.assertEqual(agent.ingest.STEPS[-1], "check")
        self.assertIn("result", failed["steps"]["check"])
        self.assertIsNotNone(failed["health"])
        self.assertTrue(Path(failed["snapshot"]["filepath"]).is_file())

        b = failed["object"]
        self.assertEqual(b.name, "B")
        self.assertEqual(failed["parts"], [b])
        self.assertEqual({obj.name for obj in bpy.data.objects}, objects | {"B"})
        np.testing.assert_allclose(positions(b), positions(bpy.data.objects["A"]), atol=1e-6)
        np.testing.assert_array_equal(face_values(b, "segment"), face_values(bpy.data.objects["A"], "segment"))
        self.assertFalse(b.hide_get())

    def test_simplified_where_quadriflow_fails(self) -> None:
        """Without quads there is still a light model with its texture, and a warning."""
        with mock.patch.object(pipeline, "quad_remesh", side_effect=RuntimeError("QuadriFlow made nothing")) as tried:
            made = agent.ingest.ingest(fx.humanoid(name="A"), out_dir=str(self.folder / "out"), target_faces=1000,
                                       kind="PROP", steps=("clean", "normalize", "symmetry", "retopo", "uv", "transfer"),
                                       texture_size=512)
        self.assertIsNone(made["failed_step"])
        self.assertEqual({call.kwargs["seed"] for call in tried.call_args_list}, {0, 1, 2})
        self.assertLessEqual(abs(len(mesh_of(made["object"]).polygons) - 2000), 40)
        self.assertTrue(any("QuadriFlow made nothing" in warning for warning in made["warnings"]), made["warnings"])
        self.assertLess(made["steps"]["transfer"]["result"]["A_retopo"]["missed_texels"], 0.02)

    def test_failed_step_removes_the_files_it_wrote(self) -> None:
        """A failed step's new files are deleted, by the names it writes them under; one it wrote
        over stays so, and one something else put in out_dir meanwhile is left alone."""
        out = self.folder / "out"
        out.mkdir()

        def failing(run: Any) -> Any:
            _ = (run.out_dir / "C_check.png").write_bytes(b"x")  # the check sheet's name
            _ = (run.out_dir / "dropped.png").write_bytes(b"another process's")
            raise RuntimeError("failed after writing")

        with mock.patch.dict(pipeline._RUN, {"check": failing}):  # pyright: ignore[reportPrivateUsage]
            failed = agent.ingest.ingest(fx.humanoid(name="C"), out_dir=str(out), steps=("check",))
        self.assertEqual(failed["failed_step"], "check")
        self.assertEqual(sorted(path.name for path in out.iterdir()), ["dropped.png"])
        warning = next(w for w in failed["warnings"] if w.startswith("check failed"))
        self.assertIn("removed the files it wrote (C_check.png)", warning)
        self.assertNotIn("dropped.png", warning)

        _ = (out / "C_check.png").write_bytes(b"before")
        with mock.patch.dict(pipeline._RUN, {"check": failing}):  # pyright: ignore[reportPrivateUsage]
            failed = agent.ingest.ingest(bpy.data.objects["C"], out_dir=str(out), steps=("check",))
        self.assertEqual((out / "C_check.png").read_bytes(), b"x")
        warning = next(w for w in failed["warnings"] if w.startswith("check failed"))
        self.assertIn("the files it rewrote stay rewritten (C_check.png)", warning)

    def test_check_without_objects_is_skipped(self) -> None:
        run = pipeline._Run(out_dir=self.folder, kind="CHARACTER", height=None, target_faces=100,  # pyright: ignore[reportPrivateUsage]
                            texture_size=64, symmetrize=False, separate=False, name="x", path=None)
        self.assertEqual(pipeline._skipped("check", run, {"check"}), "no object to check")  # pyright: ignore[reportPrivateUsage]

    def test_steps_subset(self) -> None:
        obj = fx.humanoid()
        result = agent.ingest.ingest(obj, out_dir=str(self.folder), steps=("clean", "normalize"))
        self.assertIsNone(result["failed_step"])
        self.assertEqual(result["object"], obj)
        self.assertEqual(result["parts"], [obj])
        self.assertIsNone(result["health"])
        self.assertIsNone(result["snapshot"])
        for step in agent.ingest.STEPS:
            if step in ("clean", "normalize"):
                self.assertIn("result", result["steps"][step])
            else:
                self.assertIn("skipped", result["steps"][step], step)
        self.assertAlmostEqual(min(v[2] for v in (obj.matrix_world @ c.co for c in mesh_of(obj).vertices)), 0.0,
                               places=4)

    def test_symmetrize_only_a_symmetric_centred_mesh(self) -> None:
        def symmetry_step(obj: bpy.types.Object) -> dict[str, Any]:
            result = agent.ingest.ingest(obj, out_dir=str(self.folder), steps=("symmetry",), symmetrize=True)
            self.assertIsNone(result["failed_step"])
            return result["steps"]["symmetry"]["result"]

        # A symmetric body standing at x = 0.3: mirroring it about x = 0 would throw half away.
        off = fx.humanoid(name="Off")
        off.location.x = 0.3
        bpy.context.view_layer.update()
        before = positions(off)
        report = symmetry_step(off)
        self.assertNotIn("symmetrize", report)
        self.assertRegex(report["warning"], r"not mirrored: .*x = 0\.3")
        np.testing.assert_array_equal(positions(off), before)
        # An X plane through x = 0 that scores under 0.9 (a shield in one hand) is not mirrored.
        lopsided = fx.humanoid(name="Lopsided")
        before = positions(lopsided)
        low = {"axis": "X", "score": 0.5, "plane_point": [0.0, 0.0, 0.9], "plane_normal": [1.0, 0.0, 0.0]}
        with mock.patch.object(agent.ingest.pipeline, "symmetry", return_value=low):
            report = symmetry_step(lopsided)
        self.assertNotIn("symmetrize", report)
        self.assertRegex(report["warning"], r"not mirrored: .*0\.50")
        np.testing.assert_array_equal(positions(lopsided), before)
        # A symmetric body at x = 0 is.
        self.assertIn("symmetrize", symmetry_step(fx.humanoid(name="Centred")))

    def test_one_sided_accessory_survives_retopo(self) -> None:
        # A pouch on one thigh barely moves the symmetry score (still over 0.9). Without
        # symmetrize the mesh is not mirrored, so neither is its retopology: the pouch is neither
        # cut away (on -X) nor doubled (on +X).
        body = fx.humanoid(name="Pouch")
        _ = bpy.ops.mesh.primitive_cube_add(size=0.08, location=(-0.2, 0.0, 0.55))
        pouch = bpy.context.active_object
        assert pouch is not None
        with bpy.context.temp_override(active_object=body, selected_editable_objects=[body, pouch]):
            _ = bpy.ops.object.join()
        result = agent.ingest.ingest(body, out_dir=str(self.folder), target_faces=3000,
                                     steps=("clean", "normalize", "symmetry", "retopo"))
        self.assertIsNone(result["failed_step"])
        self.assertGreaterEqual(result["steps"]["symmetry"]["result"]["score"], 0.9)
        low = result["object"]
        self.assertFalse(result["steps"]["retopo"]["result"][low.name]["symmetry_x"])
        points = positions(low)
        scale = low.dimensions.z / 1.63
        band = points[(points[:, 2] > 0.47 * scale) & (points[:, 2] < 0.63 * scale)]
        reach_left, reach_right = -float(band[:, 0].min()), float(band[:, 0].max())
        self.assertGreater(abs(reach_left - reach_right), 0.03 * scale, f"{reach_left:.3f} vs {reach_right:.3f}")

    def test_separate_remeshes_each_part(self) -> None:
        obj = fx.humanoid(name="Split")
        result = agent.ingest.ingest(obj, out_dir=str(self.folder), separate=True, target_faces=3000,
                                     steps=("clean", "normalize", "segment", "retopo"))
        self.assertIsNone(result["failed_step"])
        segments = result["steps"]["segment"]["result"]["segments"]
        parts = result["parts"]
        self.assertEqual(len(parts), len(segments))
        self.assertEqual(result["object"], parts[0])
        faces = [len(mesh_of(part).polygons) for part in parts]
        self.assertTrue(all(name.endswith("_retopo") for name in (part.name for part in parts)))
        self.assertGreater(faces[0], faces[-1])  # shared out by area, largest segment first
        self.assertLessEqual(abs(sum(faces) - 3000), 750)
        self.assertTrue(obj.hide_get())

    def test_bad_arguments_name_themselves(self) -> None:
        obj = fx.humanoid()
        calls: list[tuple[Any, str]] = [
            (lambda: agent.ingest.ingest(obj, out_dir=str(self.folder), steps=("clean", "nope")), "nope"),
            (lambda: agent.ingest.ingest(obj, out_dir=str(self.folder), kind="ROBOT"), "kind"),
            (lambda: agent.ingest.ingest(obj, out_dir=str(self.folder), target_faces=0), "target_faces"),
            (lambda: agent.ingest.ingest(obj, out_dir=str(self.folder), texture_size=0), "texture_size"),
            (lambda: agent.ingest.ingest(obj, out_dir=str(self.folder), height=-1.0), "height"),
            (lambda: agent.ingest.ingest(obj, out_dir=str(self.folder), height=10**400), "height"),
            (lambda: agent.ingest.ingest(self.folder / "none.glb", out_dir=str(self.folder)), "none.glb"),
            (lambda: agent.ingest.ingest(self.folder / "none.glb", out_dir=str(self.folder), steps=("clean",)),
             "import"),
        ]
        for call, name in calls:
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, name):
                call()
        self.assertEqual(len(bpy.data.objects), 1)


if __name__ == "__main__":
    _ = unittest.main()
