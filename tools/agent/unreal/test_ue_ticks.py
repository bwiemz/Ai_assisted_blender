# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later
# pyright: reportUninitializedInstanceVariable=false

"""
How the editor-side scripts end a run whatever raises: the ones that shoot on editor ticks
(``gym_ue.py``, ``check_toon_import.py``, ``roundtrip_ue.py``) and ``check_layout_import.py``, with
a stand-in ``unreal`` and no Unreal or Blender::

    python3 tools/agent/unreal/test_ue_ticks.py
"""

import json
import os
import shutil
import sys
import tempfile
import types
import unittest
from collections.abc import Callable
from pathlib import Path
from typing import Any, override
from unittest import mock

HERE = Path(__file__).resolve().parent
#: Where ``gym_ue.py`` and ``roundtrip_ue.py`` start their run once loaded.
RUN_OUT = '\n_out = argument("out")'
#: Where ``check_toon_import.py`` starts its run once loaded.
RUN_SHOTS = "\ntry:\n    _shots = main()"

Calls = list[tuple[str, object]]


def editor(calls: Calls, *, refuse_unregister: bool = False) -> Any:
    """A stand-in ``unreal`` recording, in ``calls``, the editor kept alive or let quit, ticks
    unregistered and messages logged; with ``refuse_unregister``, unregistering a tick raises."""
    fake: Any = types.ModuleType("unreal")

    def keep_alive(alive: bool) -> None:
        calls.append(("alive", alive))

    def off_tick(handle: object) -> None:
        calls.append(("unregister", handle))
        if refuse_unregister:
            raise RuntimeError("no such tick")

    def logger(kind: str) -> Callable[[object], None]:
        def log(text: object) -> None:
            calls.append((kind, text))

        return log

    fake.EditorPythonScripting = types.SimpleNamespace(set_keep_python_script_alive=keep_alive)
    fake.unregister_slate_post_tick_callback = off_tick
    fake.log, fake.log_warning, fake.log_error = logger("log"), logger("warning"), logger("error")
    fake.MaterialEditingLibrary = types.SimpleNamespace()
    return fake


def loaded(name: str, fake: Any, until: str | None) -> types.SimpleNamespace:
    """``<name>.py``'s definitions with ``fake`` as its ``unreal``: its source up to ``until``, where
    it starts its run, or all of it when None."""
    path = HERE / f"{name}.py"
    source = path.read_text(encoding="utf-8")
    if until is not None:
        source = source[:source.index(until)]
    namespace: dict[str, Any] = {"__name__": name, "__file__": str(path)}
    with mock.patch.dict(sys.modules, {"unreal": fake}):
        exec(compile(source, str(path), "exec"), namespace)  # noqa: S102 (this checkout's script)
    return types.SimpleNamespace(**namespace)


def reports(calls: Calls) -> list[dict[str, Any]]:
    """The ``AGENT_UE`` lines logged in ``calls``, as objects."""
    return [json.loads(str(text).removeprefix("AGENT_UE ")) for kind, text in calls
            if kind == "log" and str(text).startswith("AGENT_UE ")]


class EndTest(unittest.TestCase):
    folder: Path

    @override
    def setUp(self) -> None:
        self.folder = Path(tempfile.mkdtemp(prefix="agent_ue_ticks_test_"))
        self.addCleanup(shutil.rmtree, self.folder, True)

    def unwritable(self) -> str:
        """A record file whose folder is missing: writing it raises."""
        return str(self.folder / "missing" / "record.json")

    def assert_ended(self, calls: Calls, ticking: Any) -> None:
        """``ticking``'s tick unregistered and the editor let quit last; a tick after that does nothing."""
        self.assertIn(("unregister", "handle"), calls)
        self.assertEqual(calls[-1], ("alive", False))
        done = len(calls)
        ticking.tick(0.0)
        self.assertEqual(len(calls), done)

    def test_gym_shots_end_whatever_raises(self) -> None:
        """``gym_ue.Shots.done`` lets the editor quit, and unregisters its tick, even when writing the
        record and unregistering raise; on a clean end it writes the record and reports first."""
        calls: Calls = []
        gym_ue = loaded("gym_ue", editor(calls, refuse_unregister=True), RUN_OUT)
        shots = object.__new__(gym_ue.Shots)
        shots.handle, shots.jobs, shots.files, shots.out = "handle", [], {}, self.unwritable()
        shots.rig = types.SimpleNamespace(staged=None)
        with self.assertRaises((OSError, RuntimeError)):
            shots.done("")
        self.assert_ended(calls, shots)

        calls.clear()
        gym_ue = loaded("gym_ue", editor(calls), RUN_OUT)
        shots = object.__new__(gym_ue.Shots)
        out = self.folder / "gym.json"
        shots.handle, shots.jobs, shots.out = "handle", [{"view": "FRONT", "time": None}], str(out)
        shots.files, shots.rig = {("lit", 0): "lit_00.png", ("mask", 0): "mask_00.png"}, types.SimpleNamespace(staged={})
        shots.done("")
        record = json.loads(out.read_text(encoding="utf-8"))
        self.assertEqual(record["shots"], [{"view": "FRONT", "time": None, "lit": "lit_00.png", "mask": "mask_00.png"}])
        self.assertEqual(reports(calls), [{"step": "gym", "ok": True, "error": "", "shots": 1}])
        self.assert_ended(calls, shots)

    def test_toon_import_shots_end_whatever_raises(self) -> None:
        """``check_toon_import.Shots.finish`` lets the editor quit even when unregistering its tick raises."""
        calls: Calls = []
        toon = loaded("check_toon_import", editor(calls, refuse_unregister=True), RUN_SHOTS)
        shots = object.__new__(toon.Shots)
        shots.handle = "handle"
        with self.assertRaisesRegex(RuntimeError, "no such tick"):
            shots.finish()
        self.assert_ended(calls, shots)

    def test_roundtrip_shot_ends_whatever_raises(self) -> None:
        """``roundtrip_ue.Shot.done`` lets the editor quit, and unregisters its tick, even when writing
        the readback and unregistering raise."""
        calls: Calls = []
        roundtrip_ue = loaded("roundtrip_ue", editor(calls, refuse_unregister=True), RUN_OUT)
        shot = object.__new__(roundtrip_ue.Shot)
        shot.handle, shot.record, shot.out = "handle", {"format": "AGENT_ROUNDTRIP"}, self.unwritable()
        with self.assertRaises((OSError, RuntimeError)):
            shot.done(None, "RuntimeError: boom")
        self.assert_ended(calls, shot)

    def test_roundtrip_reports_its_render(self) -> None:
        """``roundtrip_ue.Shot.done`` reports the screenshot as its own ``render`` step, failed when it
        failed; the ``roundtrip`` step stays ok, its readback written."""
        failed = "RuntimeError: no offscreen device: front.png was not written in 120 s (task done: False)"
        for file, error in ((None, failed), ("front.png", "")):
            with self.subTest(error=error):
                calls: Calls = []
                roundtrip_ue = loaded("roundtrip_ue", editor(calls), RUN_OUT)
                shot = object.__new__(roundtrip_ue.Shot)
                out = self.folder / "roundtrip.json"
                shot.handle, shot.record, shot.out = "handle", {"format": "AGENT_ROUNDTRIP"}, str(out)
                shot.done(file, error)
                render = {"file": file, "error": error}
                self.assertEqual(json.loads(out.read_text(encoding="utf-8"))["render"], render)
                by_step = {r["step"]: r for r in reports(calls)}
                self.assertEqual(by_step["roundtrip"], {"step": "roundtrip", "ok": True, "render": render})
                self.assertEqual(by_step["render"], {"step": "render", "ok": not error, **render})
                self.assert_ended(calls, shot)

    def test_layout_import_logs_its_failure(self) -> None:
        """``check_layout_import.py`` logs an error and reports an ``error`` step when its run raises,
        then raises again (the runner's exit code 1)."""
        calls: Calls = []
        layout = self.folder / "import_Blocks.py"
        _ = layout.write_text('raise RuntimeError("no such asset")\n', encoding="utf-8")
        environment = {k: v for k, v in os.environ.items() if not k.startswith("AGENT_UE_ARG_")}
        environment["AGENT_UE_ARG_LAYOUT"] = str(layout)
        with mock.patch.dict(os.environ, environment, clear=True), \
                self.assertRaisesRegex(RuntimeError, "no such asset"):
            _ = loaded("check_layout_import", editor(calls), None)
        self.assertIn(("error", "check_layout_import failed: RuntimeError: no such asset"), calls)
        self.assertEqual(reports(calls)[-1], {"step": "error", "ok": False, "error": "RuntimeError: no such asset"})


if __name__ == "__main__":
    _ = unittest.main()
