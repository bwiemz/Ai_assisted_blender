# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
The Unreal runner's command line, arguments, Zen check and log parsing, with no Unreal or
Blender::

    python3 tools/agent/unreal/test_ue_runner.py
"""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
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


class UERunnerTest(unittest.TestCase):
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
                mock.patch("subprocess.Popen") as popen:
            with self.assertRaisesRegex(RuntimeError, "Zen"):
                _ = ue.run_script(Path(root) / "P.uproject", Path(root) / "x.py")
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


if __name__ == "__main__":
    _ = unittest.main()
