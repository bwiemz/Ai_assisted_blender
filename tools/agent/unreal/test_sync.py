# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
Taking a sync folder into Unreal without a window (``sync.py``): what it refuses, what it asks of the editor and how it
judges what comes back, with Unreal stubbed and no Blender::

    python3 tools/agent/unreal/test_sync.py
"""

import json
import os
import shutil
import sys
import tempfile
import unittest
from collections.abc import Mapping
from pathlib import Path
from typing import Any
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))

import gym
import sync
import ue


class TakeTest(unittest.TestCase):
    def folder(self) -> Path:
        folder = Path(tempfile.mkdtemp(prefix="agent_sync_run_test_"))
        self.addCleanup(shutil.rmtree, folder, True)
        return folder

    def test_refused_before_unreal_starts(self) -> None:
        folder = self.folder()
        with mock.patch.object(ue, "run_script", side_effect=AssertionError("Unreal was started")):
            with self.assertRaisesRegex(ValueError, "holds no sync"):
                _ = sync.take(folder, "/Game/Maps/Harbour")
            _ = (folder / "sync.json").write_text('{"name": "Harbour"}')
            for level in ("Harbour", "/Game/Maps/", "/Game/Maps/Harbour.Harbour"):
                with self.assertRaisesRegex(ValueError, "level's package"):
                    _ = sync.take(folder, level)

    def test_run_and_verdict(self) -> None:
        folder = self.folder()
        _ = (folder / "sync.json").write_text('{"name": "Harbour"}')
        old: dict[str, object] = {"revision": 1, "problems": []}
        asked: list[dict[str, Any]] = []

        def taking(answer: Mapping[str, Any] | None, returncode: int = 0) -> dict[str, Any]:
            def run(_project: Path, script: Path, *, args: Mapping[str, str], render: bool, **_more: object) -> ue.UERun:
                self.assertFalse((folder / "unreal.json").exists())  # an answer from before is not taken for this one
                asked.append({"script": script.name, "render": render, **args})
                if answer is not None:
                    _ = (folder / "unreal.json").write_text(json.dumps(answer))
                return ue.UERun(returncode, folder / "log.txt", ["Error: x"] if returncode else [], [], 1.0)

            _ = (folder / "unreal.json").write_text(json.dumps(old))
            with (mock.patch.dict(os.environ, {"BLENDER_AGENT_LABELS": str(folder / "labels")}),
                  mock.patch.object(gym, "_unload_critic"), mock.patch.object(ue, "make_project"),
                  mock.patch.object(ue, "run_script", run)):
                return sync.take(folder, "/Game/Maps/Harbour", project=folder / "project", overwrite=bool(asked))

        good = taking({"revision": 2, "problems": [], "placed": ["Hut"]})
        self.assertEqual((good["passed"], good["revision"], good["placed"]), (True, 2, ["Hut"]))
        self.assertFalse(taking({"revision": 2, "problems": ["Hut: no such file"]})["passed"])
        self.assertFalse(taking({"revision": 2, "problems": []}, returncode=1)["passed"])
        failed = taking(None, returncode=1)
        self.assertEqual((failed["passed"], failed["errors"]), (False, ["Error: x"]))
        self.assertEqual(asked[0], {"script": "sync_Harbour.py", "render": True, "level": "/Game/Maps/Harbour",
                                    "words": "save"})
        self.assertEqual(asked[1]["words"], "save overwrite")


if __name__ == "__main__":
    _ = unittest.main()
