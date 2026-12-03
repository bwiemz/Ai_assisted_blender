# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# unittest sets attributes up in setUp, not __init__:
# pyright: reportUninitializedInstanceVariable=false

"""``agent.job``: progress lines, and saving objects from a job and loading them live."""

import contextlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from typing import override
from unittest import mock

import agent
import bpy


def make_object(name: str, material: str) -> bpy.types.Object:
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata([(0, 0, 0), (1, 0, 0), (0, 1, 0)], [], [(0, 1, 2)])
    mesh.materials.append(bpy.data.materials.new(material))
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj


class JobTest(unittest.TestCase):
    folder: str

    @override
    def setUp(self) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        self.folder = self.enterContext(tempfile.TemporaryDirectory())
        # Outside a job, whatever the test runner's environment holds.
        _ = self.enterContext(mock.patch.dict(os.environ))
        for key in ("AGENT_JOB_ID", "AGENT_JOB_DIR"):
            _ = os.environ.pop(key, None)

    def in_job(self) -> contextlib.AbstractContextManager[object]:
        return mock.patch.dict(os.environ, {"AGENT_JOB_ID": "job_test", "AGENT_JOB_DIR": self.folder})

    def test_progress_does_nothing_outside_a_job(self) -> None:
        with contextlib.redirect_stdout(io.StringIO()) as out:
            agent.job.progress(0.5, "half way")
        self.assertEqual(out.getvalue(), "")

    def test_progress_in_a_job_prints_a_marker(self) -> None:
        with self.in_job(), contextlib.redirect_stdout(io.StringIO()) as out:
            agent.job.progress(0.5, "half way")
        prefix = "__AGENT_JOB_PROGRESS__ "
        [line] = out.getvalue().splitlines()
        self.assertTrue(line.startswith(prefix), line)
        self.assertEqual(json.loads(line[len(prefix):]), {"fraction": 0.5, "message": "half way"})

    def test_progress_rejects_fractions_out_of_range(self) -> None:
        for fraction in (-0.1, 1.5, float("nan")):
            with self.subTest(fraction=fraction), self.assertRaises(ValueError):
                agent.job.progress(fraction)

    def test_save_delete_load_round_trip(self) -> None:
        _ = make_object("JobMade", "M_Job")
        path = agent.job.save(["JobMade"], str(Path(self.folder) / "made.blend"))
        self.assertTrue(Path(path).is_file())
        obj = bpy.data.objects["JobMade"]
        mesh = obj.data
        assert isinstance(mesh, bpy.types.Mesh)
        bpy.data.objects.remove(obj)
        bpy.data.meshes.remove(mesh)
        bpy.data.materials.remove(bpy.data.materials["M_Job"])

        self.assertEqual(agent.job.load(path), ["JobMade"])
        loaded = bpy.data.objects["JobMade"]
        self.assertIn(loaded.name, bpy.context.collection.objects)
        self.assertIsNotNone(loaded.active_material)
        assert loaded.active_material is not None
        self.assertEqual(loaded.active_material.name, "M_Job")

    def test_load_replace(self) -> None:
        obj = make_object("JobMade", "M_Job")
        path = agent.job.save([obj], str(Path(self.folder) / "made.blend"))
        obj.location.x = 5.0
        self.assertEqual(agent.job.load(path, replace=True), ["JobMade"])
        self.assertEqual([o.name for o in bpy.data.objects], ["JobMade"])
        self.assertEqual(bpy.data.objects["JobMade"].location.x, 0.0)

    def test_save_in_a_job_numbers_and_announces_outputs(self) -> None:
        obj = make_object("JobMade", "M_Job")
        with self.in_job(), contextlib.redirect_stdout(io.StringIO()) as out:
            first = agent.job.save([obj])
            second = agent.job.save([obj])
        self.assertEqual(Path(first), Path(self.folder) / "out_1.blend")
        self.assertEqual(Path(second), Path(self.folder) / "out_2.blend")
        self.assertIn(f"__AGENT_JOB_OUTPUT__ {first}", out.getvalue().splitlines())

    def test_save_needs_a_path_outside_a_job(self) -> None:
        obj = make_object("JobMade", "M_Job")
        with self.assertRaises(ValueError):
            _ = agent.job.save([obj])

    def test_save_rejects_unknown_objects(self) -> None:
        _ = make_object("JobMade", "M_Job")
        with self.assertRaises(ValueError) as caught:
            _ = agent.job.save(["JobMad"], str(Path(self.folder) / "x.blend"))
        self.assertIn("JobMade", str(caught.exception))


if __name__ == "__main__":
    unittest.main()
