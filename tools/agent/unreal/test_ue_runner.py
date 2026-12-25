# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
The Unreal runner's command line, arguments, Zen check and log parsing, with no Unreal or
Blender::

    python3 tools/agent/unreal/test_ue_runner.py
"""

import ast
import fcntl
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from typing import override
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))

import ue

_LOG = """\
LogInit: Display: Running engine for game: AgentCheck
LogPython: Warning: the toon master has no ToonProfile: using the default
LogMaterial: Warning: [AssetLog] M_AgentToon: a texture sampler is unused
LogPython: Error: Traceback (most recent call last):
LogMaterial: Error: [SM6] M_AgentOutline: Failed to compile Material for platform SF_VULKAN_SM6
LogInit: Display: Engine is initialized. Leaving FEngineLoop::PreInit.
"""


def _alive(pid: int) -> bool:
    """Whether process ``pid`` runs (one that was killed does not, not yet reaped (Z) or just now being (X))."""
    try:
        state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
    except (FileNotFoundError, ProcessLookupError):  # gone before the open, or between it and the read
        return False
    return state not in {"Z", "X"}


class UERunnerTest(unittest.TestCase):
    @override
    def setUp(self) -> None:
        # Runs here take a lock of their own: the machine's would stop, or be stopped by, a real
        # Unreal run of another session.
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        lock = mock.patch.dict(os.environ, {"BLENDER_AGENT_UE_LOCK": str(Path(folder.name) / "ue.lock")})
        # Whatever this machine's bwrap and kernel can do.
        overlays = mock.patch.object(ue, "_overlays", return_value=True)
        for patch in (lock, overlays):
            _ = patch.start()
            self.addCleanup(patch.stop)

    def test_runs_never_take_the_machines_lock(self) -> None:
        machines = Path(os.environ.get("XDG_RUNTIME_DIR") or tempfile.gettempdir()) / "blender_agent_ue.lock"
        self.assertNotEqual(ue._lock_path(), machines)  # pyright: ignore[reportPrivateUsage] (the lock under test)

    def test_command_line(self) -> None:
        editor, project, script = Path("/ue/UnrealEditor"), Path("/p/AgentCheck.uproject"), Path("/s/x.py")
        line = ue.command(editor, project, script)
        self.assertEqual(line[:3], ["/ue/UnrealEditor", "/p/AgentCheck.uproject", "-ExecutePythonScript=/s/x.py"])
        for flag in ("-unattended", "-nosplash", "-nopause", "-stdout", "-log", "-nullrhi",
                     "-NoZenAutoLaunch=127.0.0.1:8559"):
            self.assertIn(flag, line)
        self.assertNotIn("-RenderOffscreen", line)
        rendered = ue.command(editor, project, script, render=True)
        self.assertIn("-RenderOffscreen", rendered)
        self.assertNotIn("-nullrhi", rendered)

    def test_commandlet_command(self) -> None:
        """A commandlet runs headless on the engine's own Zen with no source control; rendered, it
        is allowed to render (offscreen), else it has no renderer."""
        editor, project = Path("/ue/UnrealEditor"), Path("/p/AgentCheck.uproject")
        line = ue.commandlet_command(editor, project, "WorldPartitionBuilderCommandlet",
                                     ["/Game/World/District/District", "-Builder=WorldPartitionHLODsBuilder"],
                                     render=True)
        self.assertEqual(line[:5], ["/ue/UnrealEditor", "/p/AgentCheck.uproject", "-run=WorldPartitionBuilderCommandlet",
                                    "/Game/World/District/District", "-Builder=WorldPartitionHLODsBuilder"])
        for flag in ("-unattended", "-nosplash", "-nopause", "-stdout", "-log", "-NoZenAutoLaunch=127.0.0.1:8559",
                     "-SCCProvider=None", "-AllowCommandletRendering", "-RenderOffscreen"):
            self.assertIn(flag, line)
        self.assertNotIn("-nullrhi", line)
        plain = ue.commandlet_command(editor, project, "ResavePackages", [])
        self.assertIn("-nullrhi", plain)
        self.assertNotIn("-AllowCommandletRendering", plain)
        for bad in ("World Partition", "-run=X", "", "A;Quit"):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "commandlet"):
                _ = ue.commandlet_command(editor, project, bad, [])
        with self.assertRaisesRegex(TypeError, "args"):
            _ = ue.commandlet_command(editor, project, "ResavePackages", [5])  # pyright: ignore[reportArgumentType]

    def test_memory_cap(self) -> None:
        line = ["/ue/UnrealEditor", "x"]
        with mock.patch("shutil.which", return_value="/usr/bin/systemd-run"):
            capped = ue.capped(line, memory="20G")
        self.assertEqual(capped[:2], ["systemd-run", "--user"])
        self.assertIn("MemoryMax=20G", capped)
        self.assertEqual(capped[-2:], line)
        with mock.patch("shutil.which", return_value=None):
            self.assertEqual(ue.capped(line), line)

    def test_refuses_without_its_own_zen(self) -> None:
        with tempfile.TemporaryDirectory() as root, mock.patch.object(ue, "zen_listening", return_value=False), \
                mock.patch.object(ue, "find_editor", return_value=Path("/ue/UnrealEditor")), \
                mock.patch("shutil.which", return_value="/usr/bin/bwrap"), mock.patch("subprocess.Popen") as popen:
            with self.assertRaisesRegex(RuntimeError, "Zen"):
                _ = ue.run_script(Path(root) / "P.uproject", Path(root) / "x.py")
            with self.assertRaisesRegex(RuntimeError, "Zen"):
                _ = ue.run_commandlet(Path(root) / "P.uproject", "ResavePackages")
            popen.assert_not_called()

    def test_editor_runs_never_write_the_engine(self) -> None:
        """The editor writes in its engine (Python bytecode, saved config, UBT's target queries and
        their log rotation, which deletes old backups): every run is in the engine's overlay."""
        with tempfile.TemporaryDirectory() as root:
            engine = Path(root) / "UE"
            project = ue.make_project(Path(root) / "AgentCheck")

            def which(name: str) -> str:
                return f"/usr/bin/{name}"

            with mock.patch.dict(os.environ, {"BLENDER_AGENT_UE_ROOT": str(engine)}), \
                    mock.patch.object(ue, "zen_listening", return_value=True), \
                    mock.patch.object(ue, "find_editor", return_value=Path("/ue/UnrealEditor")), \
                    mock.patch("shutil.which", side_effect=which), \
                    mock.patch("subprocess.Popen") as popen:
                popen.return_value.wait.return_value = 0
                _ = ue.run_script(project, Path(root) / "x.py")
                _ = ue.run_automation(project, "BlenderAgent.Springs")
                _ = ue.run_commandlet(project, "WorldPartitionBuilderCommandlet", ["/Game/M"], render=True)
            self.assertEqual(len(popen.call_args_list), 3)
            for call in popen.call_args_list:
                line = call.args[0]
                bwrap = line.index("bwrap")
                self.assertEqual(line[bwrap + 1:bwrap + 10], ["--die-with-parent", "--dev-bind", "/", "/",
                                                              "--overlay-src", str(engine.resolve()),
                                                              "--tmp-overlay", str(engine.resolve()), "--"])
                self.assertLess(bwrap, line.index("/ue/UnrealEditor"))
            with mock.patch.object(ue, "zen_listening", return_value=True), \
                    mock.patch.object(ue, "find_editor", return_value=Path("/ue/UnrealEditor")), \
                    mock.patch("shutil.which", return_value=None), mock.patch("subprocess.Popen") as popen, \
                    self.assertRaisesRegex(RuntimeError, "bwrap"):
                _ = ue.run_script(project, Path(root) / "x.py")
            popen.assert_not_called()

    def test_arguments_reach_the_environment(self) -> None:
        env = ue.environment({"export": "/tmp/out", "name": "Head"}, base={"PATH": "/bin"})
        self.assertEqual(env, {"PATH": "/bin", "AGENT_UE_ARG_EXPORT": "/tmp/out", "AGENT_UE_ARG_NAME": "Head"})
        with self.assertRaises(ValueError):
            _ = ue.environment({"bad key": "x"})

    def test_log_parsing(self) -> None:
        errors, warnings = ue.parse_log(_LOG.splitlines())
        self.assertEqual(errors, ["LogPython: Error: Traceback (most recent call last):",
                                  ("LogMaterial: Error: [SM6] M_AgentOutline: Failed to compile Material for "
                                   "platform SF_VULKAN_SM6")])
        self.assertEqual(len(warnings), 2)

    def test_results(self) -> None:
        lines = ['LogPython: AGENT_UE {"step": "master", "ok": true}', "LogPython: AGENT_UE not json",
                 'LogInit: AGENT_UE {"step": "elsewhere"}', 'LogPython: AGENT_UE {"step": "check", "pins": ["A"]}']
        self.assertEqual(ue.results(lines), [{"step": "master", "ok": True}, {"step": "check", "pins": ["A"]}])

    def test_find_editor_and_project(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            with mock.patch.dict(os.environ, {"BLENDER_AGENT_UE_ROOT": root}):
                with self.assertRaises(FileNotFoundError):
                    _ = ue.find_editor()
                editor = Path(root) / "Engine" / "Binaries" / "Linux" / "UnrealEditor"
                editor.parent.mkdir(parents=True)
                editor.write_text("")
                self.assertEqual(ue.find_editor(), editor)
            project = ue.make_project(Path(root) / "AgentCheck")
            self.assertEqual(project.name, "AgentCheck.uproject")
            plugins = {p["Name"] for p in json.loads(project.read_text())["Plugins"] if p["Enabled"]}
            self.assertEqual(plugins, {"PythonScriptPlugin", "EditorScriptingUtilities"})
            self.assertIn("r.Substrate=True", (project.parent / "Config" / "DefaultEngine.ini").read_text())
            self.assertTrue((project.parent / "Content" / "BlenderAgent").is_dir())
            self.assertEqual(ue.make_project(project.parent), project)  # kept as it is

    def test_plugins_are_copied_in(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            source = Path(root) / "Plugins" / "Springy"
            (source / "Source" / "Springy" / "Private").mkdir(parents=True)
            (source / "Springy.uplugin").write_text("{}")
            (source / "Source" / "Springy" / "Private" / "A.cpp").write_text("int a;")
            (source / "Binaries").mkdir()
            (source / "Binaries" / "lib.so").write_text("built")
            existing = ue.make_project(Path(root) / "AgentCheck")
            with mock.patch.object(ue, "PLUGINS", Path(root) / "Plugins"):
                project = ue.make_project(existing.parent, plugins=("Springy",))
                copied = project.parent / "Plugins" / "Springy"
                self.assertEqual((copied / "Source" / "Springy" / "Private" / "A.cpp").read_text(), "int a;")
                self.assertTrue((copied / "Springy.uplugin").is_file())
                self.assertFalse((copied / "Binaries").exists())  # build products are not source
                enabled = {p["Name"] for p in json.loads(project.read_text())["Plugins"] if p["Enabled"]}
                self.assertEqual(enabled, {"PythonScriptPlugin", "EditorScriptingUtilities", "Springy"})
                target = (project.parent / "Source" / "AgentCheckEditor.Target.cs").read_text()
                self.assertIn("class AgentCheckEditorTarget : TargetRules", target)
                self.assertIn("Type = TargetType.Editor;", target)
                # A second run brings the copy up to date: changed and removed files, built files kept.
                (source / "Source" / "Springy" / "Private" / "A.cpp").write_text("int b;")
                (source / "Source" / "Springy" / "Private" / "B.cpp").write_text("int c;")
                (copied / "Source" / "Springy" / "Private" / "Old.cpp").write_text("gone")
                (copied / "Binaries").mkdir()
                (copied / "Binaries" / "UnrealEditor-Springy.so").write_text("built")
                unchanged = (copied / "Springy.uplugin").stat().st_mtime_ns
                self.assertEqual(ue.make_project(project.parent, plugins=("Springy",)), project)
                private = copied / "Source" / "Springy" / "Private"
                self.assertEqual(sorted(f.name for f in private.iterdir()), ["A.cpp", "B.cpp"])
                self.assertEqual((private / "A.cpp").read_text(), "int b;")
                self.assertTrue((copied / "Binaries" / "UnrealEditor-Springy.so").is_file())
                self.assertEqual((copied / "Springy.uplugin").stat().st_mtime_ns, unchanged)  # not rewritten
                self.assertEqual(len(json.loads(project.read_text())["Plugins"]), 3)  # listed once
                with self.assertRaisesRegex(ValueError, "plugins: no plugin 'Nope'"):
                    _ = ue.make_project(project.parent, plugins=("Nope",))
            with self.assertRaisesRegex(ValueError, "a C# name"):
                _ = ue.make_project(Path(root) / "Agent Check", plugins=("Springy",))

    def test_stale_engine_plugins_are_built_in_the_project(self) -> None:
        # An engine plugin ours needs, all the way down, whose binaries are of another engine build
        # (or of none) will not load, and building it would write the engine: it is copied into the
        # project (Unreal favours a project plugin over the engine's of that name) and built there.
        with tempfile.TemporaryDirectory() as root:
            engine = Path(root) / "UE" / "Engine"

            def plugin(folder: Path, needs: tuple[str, ...], build: str | None) -> None:
                (folder / "Source" / folder.name).mkdir(parents=True, exist_ok=True)
                (folder / "Source" / folder.name / f"{folder.name}.cpp").write_text("int x;")
                (folder / f"{folder.name}.uplugin").write_text(json.dumps(
                    {"Plugins": [{"Name": n, "Enabled": True} for n in needs] + [{"Name": "Off", "Enabled": False}]}))
                if build is not None:
                    (folder / "Binaries" / "Linux").mkdir(parents=True, exist_ok=True)
                    (folder / "Binaries" / "Linux" / "UnrealEditor.modules").write_text(json.dumps({"BuildId": build}))
                    (folder / "Binaries" / "Linux" / f"libUnrealEditor-{folder.name}.so").write_text("built")

            (engine / "Binaries" / "Linux").mkdir(parents=True)
            (engine / "Binaries" / "Linux" / "UnrealEditor.modules").write_text(json.dumps({"BuildId": "now"}))
            plugin(engine / "Plugins" / "Animation" / "Posey", ("Choosy", "Fresh"), "old")
            plugin(engine / "Plugins" / "Choosy", ("Unbuilt",), "old")
            plugin(engine / "Plugins" / "Fresh", ("Deep",), "now")
            plugin(engine / "Plugins" / "Deep", (), "old")
            plugin(engine / "Plugins" / "Unbuilt", (), None)
            plugin(engine / "Plugins" / "Off", (), "old")
            plugin(Path(root) / "Plugins" / "Springy", ("Posey", "Missing"), None)
            with (mock.patch.object(ue, "PLUGINS", Path(root) / "Plugins"),
                  mock.patch.object(ue, "engine_root", return_value=engine.parent)):
                project = ue.make_project(Path(root) / "AgentCheck", plugins=("Springy",))
                copies = project.parent / "Plugins"
                self.assertEqual(sorted(p.name for p in copies.iterdir()),
                                 ["Choosy", "Deep", "Posey", "Springy", "Unbuilt"])
                self.assertEqual((copies / "Posey" / "Source" / "Posey" / "Posey.cpp").read_text(), "int x;")
                self.assertTrue((copies / "Posey" / "Posey.uplugin").is_file())
                self.assertFalse((copies / "Posey" / "Binaries").exists())  # built in the project
                enabled = {p["Name"] for p in json.loads(project.read_text())["Plugins"]}
                self.assertEqual(enabled, {"PythonScriptPlugin", "EditorScriptingUtilities", "Springy"})
                # Once the engine's own are of its build, nothing more is copied.
                for name in ("Animation/Posey", "Choosy", "Deep", "Unbuilt"):
                    plugin(engine / "Plugins" / name, (), "now")
                self.assertEqual(ue.stale_engine_plugins(("Springy",)), [])
            with (mock.patch.object(ue, "PLUGINS", Path(root) / "Plugins"),
                  mock.patch.object(ue, "engine_root", return_value=Path(root) / "Nowhere")):
                self.assertEqual(ue.stale_engine_plugins(("Springy",)), [])  # no engine there: none

    def test_engine_plugin_copies_follow_the_engine(self) -> None:
        """An engine plugin is copied under its descriptor's name, whatever its folder is called; a
        copy whose engine plugin is now of the engine's build is taken out of the project, so that
        it no longer shadows the engine's (nor holds old source after an engine update); a project
        plugin BlenderAgent did not copy there is left alone."""
        with tempfile.TemporaryDirectory() as root:
            engine = Path(root) / "UE" / "Engine"

            def plugin(folder: Path, name: str, needs: tuple[str, ...], build: str | None) -> None:
                (folder / "Source" / name).mkdir(parents=True, exist_ok=True)
                (folder / "Source" / name / f"{name}.cpp").write_text("int x;")
                (folder / f"{name}.uplugin").write_text(json.dumps({"Plugins": [{"Name": n, "Enabled": True}
                                                                                 for n in needs]}))
                if build is not None:
                    (folder / "Binaries" / "Linux").mkdir(parents=True, exist_ok=True)
                    (folder / "Binaries" / "Linux" / "UnrealEditor.modules").write_text(json.dumps({"BuildId": build}))

            (engine / "Binaries" / "Linux").mkdir(parents=True)
            (engine / "Binaries" / "Linux" / "UnrealEditor.modules").write_text(json.dumps({"BuildId": "now"}))
            plugin(engine / "Plugins" / "Animation" / "PoseSearchFolder", "Posey", ("Choosy",), "old")
            plugin(engine / "Plugins" / "Choosy", "Choosy", (), "old")
            plugin(Path(root) / "Plugins" / "Springy", "Springy", ("Posey",), None)
            with (mock.patch.object(ue, "PLUGINS", Path(root) / "Plugins"),
                  mock.patch.object(ue, "engine_root", return_value=engine.parent)):
                project = ue.make_project(Path(root) / "AgentCheck", plugins=("Springy",))
                copies = project.parent / "Plugins"
                self.assertEqual(sorted(p.name for p in copies.iterdir()), ["Choosy", "Posey", "Springy"])
                # The editor target is the project's, whatever engine plugins were copied.
                self.assertEqual([p.name for p in (project.parent / "Source").iterdir()], ["AgentCheckEditor.Target.cs"])
                self.assertIn("class AgentCheckEditorTarget", (project.parent / "Source" / "AgentCheckEditor.Target.cs").read_text())
                self.assertEqual((copies / "Posey" / "Source" / "Posey" / "Posey.cpp").read_text(), "int x;")
                self.assertTrue((copies / "Posey" / "Posey.uplugin").is_file())
                (copies / "Choosy" / "Binaries").mkdir()  # built in the project
                plugin(copies / "Handmade", "Handmade", (), None)
                plugin(engine / "Plugins" / "Choosy", "Choosy", (), "now")  # the engine's own rebuilt
                _ = ue.make_project(project.parent, plugins=("Springy",))
                self.assertEqual(sorted(p.name for p in copies.iterdir()), ["Handmade", "Posey", "Springy"])

    def test_engine_plugin_copies_stay_for_the_project_s_other_plugins(self) -> None:
        """A project made with two plugins, then again with one of them (validate_gap6_ue's
        plugin_tests, then build_and_test): the engine plugin copies the other one needs stay while
        the engine has not built its own, or Unreal skips their old binaries and will not start."""
        with tempfile.TemporaryDirectory() as root:
            engine = Path(root) / "UE" / "Engine"
            (engine / "Binaries" / "Linux").mkdir(parents=True)
            (engine / "Binaries" / "Linux" / "UnrealEditor.modules").write_text(json.dumps({"BuildId": "now"}))
            for folder, name, needs, build in ((engine / "Plugins" / "Choosy", "Choosy", (), "old"),
                                               (Path(root) / "Plugins" / "Springy", "Springy", (), None),
                                               (Path(root) / "Plugins" / "Movey", "Movey", ("Choosy",), None)):
                (folder / "Source" / name).mkdir(parents=True)
                (folder / f"{name}.uplugin").write_text(json.dumps({"Plugins": [{"Name": n, "Enabled": True}
                                                                                 for n in needs]}))
                if build is not None:
                    (folder / "Binaries" / "Linux").mkdir(parents=True)
                    (folder / "Binaries" / "Linux" / "UnrealEditor.modules").write_text(json.dumps({"BuildId": build}))
            with (mock.patch.object(ue, "PLUGINS", Path(root) / "Plugins"),
                  mock.patch.object(ue, "engine_root", return_value=engine.parent)):
                project = ue.make_project(Path(root) / "AgentCheck", plugins=("Springy", "Movey"))
                copies = project.parent / "Plugins"
                self.assertEqual(sorted(p.name for p in copies.iterdir()), ["Choosy", "Movey", "Springy"])
                _ = ue.make_project(project.parent, plugins=("Springy",))
                self.assertEqual(sorted(p.name for p in copies.iterdir()), ["Choosy", "Movey", "Springy"])

    def test_an_older_build_s_engine_plugin_copy_is_replaced(self) -> None:
        """Before copies were named after their descriptors and marked, an engine plugin was copied
        under its engine folder's name: that copy, holding the same plugin, would sit beside the new
        one (two plugins of one name), so it goes; a project plugin of another name stays."""
        with tempfile.TemporaryDirectory() as root:
            engine = Path(root) / "UE" / "Engine"
            (engine / "Binaries" / "Linux").mkdir(parents=True)
            (engine / "Binaries" / "Linux" / "UnrealEditor.modules").write_text(json.dumps({"BuildId": "now"}))
            held = Path(root) / "AgentCheck" / "Plugins"  # the project's, as an older build left them
            for folder, name, needs, build in (
                    (engine / "Plugins" / "Animation" / "PoseSearchFolder", "Posey", (), "old"),
                    (Path(root) / "Plugins" / "Springy", "Springy", ("Posey",), None),
                    (held / "PoseSearchFolder", "Posey", (), None), (held / "Handmade", "Handmade", (), None)):
                (folder / "Source" / name).mkdir(parents=True)
                (folder / f"{name}.uplugin").write_text(json.dumps({"Plugins": [{"Name": n, "Enabled": True}
                                                                                 for n in needs]}))
                if build is not None:
                    (folder / "Binaries" / "Linux").mkdir(parents=True)
                    (folder / "Binaries" / "Linux" / "UnrealEditor.modules").write_text(json.dumps({"BuildId": build}))
            with (mock.patch.object(ue, "PLUGINS", Path(root) / "Plugins"),
                  mock.patch.object(ue, "engine_root", return_value=engine.parent)):
                project = ue.make_project(Path(root) / "AgentCheck", plugins=("Springy",))
                copies = project.parent / "Plugins"
                self.assertEqual(sorted(p.name for p in copies.iterdir()), ["Handmade", "Posey", "Springy"])
                self.assertTrue((copies / "Posey" / ".blender_agent_engine_copy").is_file())

    def test_a_changed_plugin_file_is_newer_than_the_last_build(self) -> None:
        # UBT rebuilds what is newer than its build: a changed file copied in from a worktree made
        # before that build must not keep the worktree's older time.
        with tempfile.TemporaryDirectory() as root:
            source = Path(root) / "Plugins" / "Springy"
            cpp = source / "Source" / "Springy" / "Private" / "A.cpp"
            cpp.parent.mkdir(parents=True)
            (source / "Springy.uplugin").write_text("{}")
            cpp.write_text("int a;")
            with mock.patch.object(ue, "PLUGINS", Path(root) / "Plugins"):
                project = ue.make_project(Path(root) / "AgentCheck", plugins=("Springy",))
                cpp.write_text("int b;")
                os.utime(cpp, (946684800, 946684800))  # 2000-01-01: older than any build
                before = time.time() - 1.0
                _ = ue.make_project(project.parent, plugins=("Springy",))
            copied = project.parent / "Plugins" / "Springy" / "Source" / "Springy" / "Private" / "A.cpp"
            self.assertEqual(copied.read_text(), "int b;")
            self.assertGreaterEqual(copied.stat().st_mtime, before)

    def test_a_timed_out_run_takes_what_it_started(self) -> None:
        # UBT's dotnet and the editor under bwrap are children of the process the runner starts:
        # a timeout kills them too, or a hung editor keeps its memory beside the next run.
        with tempfile.TemporaryDirectory() as root:
            started = Path(root) / "child.pid"
            line = ["sh", "-c", f'sleep 60 & echo $! > "{started}"; wait']
            run = ue._run(line, Path(root) / "run.log", 1.0, os.environ)  # pyright: ignore[reportPrivateUsage]
            self.assertEqual(run.returncode, -9)
            child = int(started.read_text())
            deadline = time.monotonic() + 5.0
            while _alive(child) and time.monotonic() < deadline:
                time.sleep(0.05)
            self.assertFalse(_alive(child), "the run's child outlived its timeout")

    def test_build_command_overlays_the_engine(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            engine = Path(root) / "UE"
            script = engine / "Engine" / "Build" / "BatchFiles" / "Linux" / "Build.sh"
            script.parent.mkdir(parents=True)
            script.write_text("")
            with mock.patch.dict(os.environ, {"BLENDER_AGENT_UE_ROOT": str(engine)}), \
                    mock.patch("shutil.which", return_value="/usr/bin/bwrap"):
                line = ue.build_command(Path("/p/AgentCheck.uproject"), log=Path("/p/Saved/Logs/ubt.log"), jobs=6)
                dry = ue.build_command(Path("/p/AgentCheck.uproject"), log=Path("/p/ubt.log"),
                                       outdated=Path("/p/outdated.json"))
            self.assertEqual(line[0], "bwrap")
            # The sandbox ends with the runner: a killed or crashed runner leaves no Unreal behind.
            self.assertIn("--die-with-parent", line[:line.index("--")])
            # The engine is the lower layer of an overlay whose writes go to a throwaway tmpfs.
            source = line.index("--overlay-src")
            self.assertEqual(line[source + 1], str(engine))
            self.assertEqual(line[source + 2:source + 4], ["--tmp-overlay", str(engine)])
            build = line.index(str(script))
            self.assertLess(source, build)  # the build runs inside the sandbox
            self.assertEqual(line[build + 1:build + 4], ["AgentCheckEditor", "Linux", "Development"])
            for flag in ("-Project=/p/AgentCheck.uproject", "-Log=/p/Saved/Logs/ubt.log", "-MaxParallelActions=6"):
                self.assertIn(flag, line)
            # Not -NoEngineChanges: Unreal 5.9's patch then regroups the engine's unity files.
            self.assertNotIn("-NoEngineChanges", line)
            self.assertFalse(any(arg.startswith("-WriteOutdatedActions") for arg in line))
            self.assertIn("-WriteOutdatedActions=/p/outdated.json", dry)
            with mock.patch.dict(os.environ, {"BLENDER_AGENT_UE_ROOT": str(engine)}), \
                    mock.patch("shutil.which", return_value=None), self.assertRaisesRegex(RuntimeError, "bwrap"):
                _ = ue.build_command(Path("/p/AgentCheck.uproject"), log=Path("/p/ubt.log"))

    def test_without_an_overlay_the_engine_is_read_only(self) -> None:
        """Where the kernel has no overlays, Unreal gets throwaway copies of the folders it must write in, and
        can write nowhere else in the engine."""
        if shutil.which("bwrap") is None or subprocess.run(["bwrap", "--dev-bind", "/", "/", "true"],
                                                           capture_output=True, check=False).returncode != 0:
            self.skipTest("bwrap does not run here")
        with tempfile.TemporaryDirectory() as root:
            engine = Path(root) / "The engine"
            saved, tool = engine / "Engine" / "Saved", engine / "Engine" / "Programs" / "UnrealBuildTool"
            for folder in (saved, tool, engine / "Engine" / "Content"):
                (folder / "in").mkdir(parents=True)
                _ = (folder / "in" / "its.txt").write_text("the engine's")
            script = """
                cd "$0" && cat Engine/Saved/in/its.txt && echo mine > Engine/Saved/in/its.txt && cat Engine/Saved/in/its.txt
                echo log > Engine/Programs/UnrealBuildTool/Log.txt && echo "$1"
                echo no > Engine/Content/in/its.txt || echo refused; exit 7"""
            with mock.patch.dict(os.environ, {"BLENDER_AGENT_UE_ROOT": str(engine)}), \
                    mock.patch.object(ue, "_overlays", return_value=False):
                line = ue.sandboxed(["sh", "-c", script, str(engine), "an argument, as it was"])
            run = subprocess.run(line, capture_output=True, text=True, check=False)
            self.assertEqual(run.stdout.splitlines(), ["the engine'smine", "an argument, as it was", "refused"], run.stderr)
            self.assertEqual(run.returncode, 7)
            self.assertEqual({path.name for path in engine.rglob("*.txt")}, {"its.txt"})
            self.assertEqual({path.read_text() for path in engine.rglob("*.txt")}, {"the engine's"})
            self.assertEqual([path.name for path in saved.iterdir()], ["in"])

    def test_engine_outputs(self) -> None:
        outdated: dict[str, object] = {"Environment": {}, "Actions": [
            {"Type": "Compile", "ProducedItems": ["/p/Plugins/X/Intermediate/a.o", "/p/Plugins/X/Intermediate/a.d"]},
            {"Type": "Link", "ProducedItems": ["/ue/Engine/Binaries/Linux/libUnrealEditor-Engine.so"]},
            {"Type": "Compile", "ProducedItems": ["/ue/Engine/Plugins/Y/Intermediate/b.o", "/ue2/c.o"]},
        ]}
        self.assertEqual(ue.engine_outputs(outdated, Path("/ue")),
                         ["/ue/Engine/Binaries/Linux/libUnrealEditor-Engine.so", "/ue/Engine/Plugins/Y/Intermediate/b.o"])
        self.assertEqual(ue.engine_outputs({"Actions": []}, Path("/ue")), [])

    def test_a_dry_run_without_its_listing_is_an_error(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            project = ue.make_project(Path(root) / "AgentCheck")
            engine = Path(root) / "UE"
            with mock.patch.dict(os.environ, {"BLENDER_AGENT_UE_ROOT": str(engine)}), \
                    mock.patch("shutil.which", return_value="/usr/bin/bwrap"):
                def answering(code: int) -> mock.Mock:
                    """A run that writes nothing and ends with ``code``."""
                    def run(_line: list[str], log: Path, _timeout: float, _env: object) -> ue.UERun:
                        return ue.UERun(code, log, [], [], 1.0)

                    return mock.Mock(side_effect=run)

                quiet = answering(0)
                with mock.patch.object(ue, "_run", quiet), self.assertRaisesRegex(RuntimeError, "listing"):
                    _ = ue.build_plugins(project)
                self.assertEqual(quiet.call_count, 1)  # no build after it
                failed = answering(6)
                with mock.patch.object(ue, "_run", failed):
                    self.assertEqual(ue.build_plugins(project).returncode, 6)  # a failed dry run, as it is
                self.assertEqual(failed.call_count, 1)

    def test_build_refuses_to_change_the_engine(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            project = ue.make_project(Path(root) / "AgentCheck")
            engine = Path(root) / "UE"

            def fake(*dries: list[str]) -> mock.Mock:
                """A run whose dry runs list, in turn, each of ``dries`` as the items they would make."""
                calls: list[list[str]] = []

                def run(line: list[str], log: Path, _timeout: float, _env: object) -> ue.UERun:
                    calls.append(line)
                    dry = next((a for a in line if a.startswith("-WriteOutdatedActions=")), None)
                    if dry is not None:
                        produced = dries[sum(any(a.startswith("-WriteOutdatedActions=") for a in c) for c in calls) - 1]
                        Path(dry.split("=", 1)[1]).write_text(json.dumps({"Actions": [{"ProducedItems": produced}]}))
                    return ue.UERun(0, log, [], [], 1.0)

                return mock.Mock(side_effect=run, calls=calls)

            engine_item = str(engine / "Engine" / "Intermediate" / "x.o")
            plugin_item = str(project.parent / "y.o")
            with mock.patch.dict(os.environ, {"BLENDER_AGENT_UE_ROOT": str(engine)}), \
                    mock.patch("shutil.which", return_value="/usr/bin/bwrap"):
                refused = fake([engine_item, plugin_item], [engine_item, plugin_item])
                with mock.patch.object(ue, "_run", refused), self.assertRaisesRegex(RuntimeError, "x.o"):
                    _ = ue.build_plugins(project)
                self.assertEqual(refused.call_count, 2)  # two dry runs, no build
                allowed = fake([plugin_item])
                with mock.patch.object(ue, "_run", allowed):
                    run = ue.build_plugins(project)
                self.assertEqual(allowed.call_count, 2)  # one dry run, then the build
                self.assertEqual(run.log.name, "agent_build.log")
                # UHT, run by the first dry run, rewrites an engine module's init.gen.cpp (another package
                # CRC): its second, with UHT's output up to date, lists only the plugin. The build goes on.
                settled = fake([engine_item, plugin_item], [plugin_item])
                with mock.patch.object(ue, "_run", settled):
                    run = ue.build_plugins(project)
                self.assertEqual(settled.call_count, 3)
                self.assertFalse(any(a.startswith("-WriteOutdatedActions=") for a in settled.calls[2]))
                self.assertEqual(run.log.name, "agent_build.log")

    def test_a_crashed_ubt_runs_once_more(self) -> None:
        """UBT's dotnet can segfault in the Build Accelerator's trace code (exit code 139, or -11 when
        the signal reaches the runner): that dry run or build runs once more, and a second crash is
        returned as it is. Other failures are not retried."""
        with tempfile.TemporaryDirectory() as root:
            project = ue.make_project(Path(root) / "AgentCheck")
            engine = Path(root) / "UE"

            def fake(*codes: int) -> mock.Mock:
                """A run ending, call by call, with ``codes``; a dry run lists one plugin file."""
                def run(line: list[str], log: Path, _timeout: float, _env: object) -> ue.UERun:
                    dry = next((a for a in line if a.startswith("-WriteOutdatedActions=")), None)
                    if dry is not None:
                        Path(dry.split("=", 1)[1]).write_text(json.dumps(
                            {"Actions": [{"ProducedItems": [str(project.parent / "y.o")]}]}))
                    return ue.UERun(codes[run_mock.call_count - 1], log, [], [], 1.0)

                run_mock = mock.Mock(side_effect=run)
                return run_mock

            with mock.patch.dict(os.environ, {"BLENDER_AGENT_UE_ROOT": str(engine)}), \
                    mock.patch("shutil.which", return_value="/usr/bin/bwrap"):
                for crash in (139, -11):
                    with self.subTest(crash=crash):
                        both = fake(crash, 0, crash, 0)  # the dry run crashes, then the build
                        with mock.patch.object(ue, "_run", both):
                            self.assertEqual(ue.build_plugins(project).returncode, 0)
                        self.assertEqual(both.call_count, 4)
                        twice = fake(0, crash, crash)
                        with mock.patch.object(ue, "_run", twice):
                            self.assertEqual(ue.build_plugins(project).returncode, crash)
                        self.assertEqual(twice.call_count, 3)
                failed = fake(0, 6)
                with mock.patch.object(ue, "_run", failed):
                    self.assertEqual(ue.build_plugins(project).returncode, 6)
                self.assertEqual(failed.call_count, 2)

    def test_a_crashed_ubt_keeps_its_log(self) -> None:
        """The crashed attempt's log is kept beside the retry's (``<name>.crashed.log``) and the run
        says it was retried, so a crash that keeps coming back is seen; a run that did not crash
        says not, and leaves no crashed log of an earlier run beside its own."""
        with tempfile.TemporaryDirectory() as root:
            log = Path(root) / "agent_build.log"
            codes: list[int] = [139, 0, 0]

            def run(_line: list[str], log_path: Path, _timeout: float, _env: object) -> ue.UERun:
                code = codes.pop(0)
                _ = log_path.write_text(f"exit {code}\n")
                return ue.UERun(code, log_path, [], [], 1.0)

            with mock.patch.object(ue, "_run", run):
                again = ue._ubt(["ubt"], log, 10.0)  # pyright: ignore[reportPrivateUsage] (the retry under test)
                self.assertEqual((again.returncode, again.retried), (0, True))
                self.assertEqual(log.read_text(), "exit 0\n")
                self.assertEqual(log.with_name("agent_build.crashed.log").read_text(), "exit 139\n")
                once = ue._ubt(["ubt"], log, 10.0)  # pyright: ignore[reportPrivateUsage] (the retry under test)
                self.assertEqual((once.returncode, once.retried), (0, False))
                self.assertFalse(log.with_name("agent_build.crashed.log").exists())

    def test_automation_command_and_results(self) -> None:
        line = ue.automation_command(Path("/ue/UnrealEditor"), Path("/p/AgentCheck.uproject"), "BlenderAgent.Springs")
        self.assertEqual(line[:2], ["/ue/UnrealEditor", "/p/AgentCheck.uproject"])
        self.assertIn("-ExecCmds=Automation RunTests BlenderAgent.Springs;Quit", line)
        for flag in ("-unattended", "-nullrhi", "-NoZenAutoLaunch=127.0.0.1:8559", "-stdout"):
            self.assertIn(flag, line)
        log = [
            ("LogAutomationController: Display: Test Completed. Result={Success} Name={Settle} "
             "Path={BlenderAgent.Springs.Settle}"),
            ("LogAutomationController: Display: Test Completed. Result={Fail} Name={Json} "
             "Path={BlenderAgent.Springs.Json}"),
            "LogAutomationCommandLine: Display: **** TEST COMPLETE. EXIT CODE: -1 ****",
        ]
        self.assertEqual(ue.automation_results(log), {"BlenderAgent.Springs.Settle": "Success",
                                                      "BlenderAgent.Springs.Json": "Fail"})
        with self.assertRaisesRegex(ValueError, "tests"):
            _ = ue.automation_command(Path("/ue/UnrealEditor"), Path("/p/A.uproject"), "A;Quit")


    def test_a_timeout_is_told_from_a_kill(self) -> None:
        """A run killed from outside (as the OOM killer's -9) is not reported as timed out."""
        with tempfile.TemporaryDirectory() as root:
            killed = ue._run(["sh", "-c", "kill -9 $$"], Path(root) / "killed.log", 30.0, os.environ)  # pyright: ignore[reportPrivateUsage]
            self.assertEqual(killed.returncode, -9)
            self.assertFalse(killed.timed_out)
            slow = ue._run(["sleep", "30"], Path(root) / "slow.log", 0.5, os.environ)  # pyright: ignore[reportPrivateUsage]
            self.assertEqual(slow.returncode, -9)
            self.assertTrue(slow.timed_out)

    def test_unreal_runs_alone(self) -> None:
        """A run while another holds the lock is refused, naming the lock."""
        with tempfile.TemporaryDirectory() as root:
            lock = Path(root) / "ue.lock"
            with mock.patch.dict(os.environ, {"BLENDER_AGENT_UE_LOCK": str(lock)}):
                with lock.open("w") as held:
                    fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    with self.assertRaisesRegex(RuntimeError, "ue.lock"):
                        _ = ue._run(["true"], Path(root) / "run.log", 5.0, os.environ)  # pyright: ignore[reportPrivateUsage]
                done = ue._run(["true"], Path(root) / "run.log", 5.0, os.environ)  # pyright: ignore[reportPrivateUsage]
                self.assertEqual(done.returncode, 0)


class UEScriptTest(unittest.TestCase):
    """The scripts the runner hands Unreal (every module here that imports ``unreal``)."""

    def test_scripts_unreal_runs_have_docstrings(self) -> None:
        """Every function, method and class in them has a docstring, as the toolkit's do; a dunder
        method is covered by its class's."""
        here = Path(__file__).resolve().parent
        scripts = [path for path in sorted(here.glob("*.py"))
                   if any(isinstance(node, ast.Import) and any(alias.name == "unreal" for alias in node.names)
                          for node in ast.parse(path.read_text(encoding="utf-8")).body)]
        self.assertGreaterEqual(len(scripts), 13, [path.name for path in scripts])
        missing: list[str] = []
        for path in scripts:
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                if (isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                        and not (node.name.startswith("__") and node.name.endswith("__"))
                        and ast.get_docstring(node) is None):
                    missing.append(f"{path.name}:{node.lineno} {node.name}")
        self.assertEqual(missing, [])


if __name__ == "__main__":
    _ = unittest.main()
