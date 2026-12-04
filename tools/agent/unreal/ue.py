# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
Unreal Editor, headless, for BlenderAgent's engine checks: find the editor, make the scratch
project, run a Python script in it and read its log. Blender-free: the checks run it from any
Python 3.11+.

Unreal runs alone (never next to the Blender test suite, a validation or another Unreal), capped
at 20 GB of memory. Its first start compiles the global shaders, about 9 minutes.

The engine is isolated from the machine's shared Zen server (port 8558): an editor that
auto-launched its own, newer Zen would replace that one under every other session. It only talks
to its own Zen server on ``ZEN_PORT``, which must already run (``run_script`` refuses otherwise).
"""

from __future__ import annotations

import json
import os
import re
import shutil
import socket
import subprocess
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import cast

__all__ = ("UERun", "capped", "command", "environment", "find_editor", "make_project", "parse_log", "results",
           "run_script", "zen_listening")

#: Where Unreal is built when ``BLENDER_AGENT_UE_ROOT`` does not say.
DEFAULT_ROOT = Path("~/UE5.9-src")
#: The content folder the toon masters and exports go to.
CONTENT_FOLDER = "BlenderAgent"
#: The port of the engine's own Zen server (``BLENDER_AGENT_UE_ZEN_PORT``).
ZEN_PORT = int(os.environ.get("BLENDER_AGENT_UE_ZEN_PORT", "8559"))
#: The most memory an Unreal run may take.
MEMORY_MAX = "20G"

_ERROR = re.compile(r"\bError:|LogPython: Error")
_RESULT = re.compile(r"LogPython: AGENT_UE (\{.*\})\s*$")
_WARNING = re.compile(r"\bWarning:|LogPython: Warning")


@dataclass(frozen=True)
class UERun:
    """One Unreal run: its exit code, its log, the error and warning lines in it, and how long it
    took."""

    returncode: int
    log: Path
    errors: list[str]
    warnings: list[str]
    seconds: float


def find_editor() -> Path:
    """
    ``UnrealEditor`` of the Unreal build at ``BLENDER_AGENT_UE_ROOT`` (default ``~/UE5.9-src``):
    the full editor, which ``-ExecutePythonScript`` quits once the script returns.

    :raises FileNotFoundError: If it is not there.
    """
    root = Path(os.environ.get("BLENDER_AGENT_UE_ROOT", str(DEFAULT_ROOT))).expanduser()
    editor = root / "Engine" / "Binaries" / "Linux" / "UnrealEditor"
    if not editor.is_file():
        raise FileNotFoundError(f"no UnrealEditor at {editor}: build Unreal or set BLENDER_AGENT_UE_ROOT")
    return editor


_ENGINE_INI = """[/Script/Engine.RendererSettings]
r.Substrate=True
r.Substrate.ProjectGBufferFormat=0

[/Script/EngineSettings.GameMapsSettings]
EditorStartupMap=/Engine/Maps/Entry
GameDefaultMap=/Engine/Maps/Entry
"""


def make_project(path: Path) -> Path:
    """
    A blank content-only project in folder ``path`` (made if missing), named after it: Python and
    the editor scripting utilities on, Substrate on, and a ``/Game/BlenderAgent`` folder. An
    existing project there is kept as it is.

    :return: The ``.uproject`` file.
    """
    path = path.expanduser().resolve()
    project = path / f"{path.name}.uproject"
    if project.is_file():
        return project
    (path / "Config").mkdir(parents=True, exist_ok=True)
    (path / "Content" / CONTENT_FOLDER).mkdir(parents=True, exist_ok=True)
    descriptor = {
        "FileVersion": 3,
        "EngineAssociation": "",
        "Category": "",
        "Description": "BlenderAgent's scratch project for engine checks",
        "Plugins": [{"Name": "PythonScriptPlugin", "Enabled": True},
                    {"Name": "EditorScriptingUtilities", "Enabled": True}],
    }
    (path / "Config" / "DefaultEngine.ini").write_text(_ENGINE_INI, encoding="utf-8")
    project.write_text(json.dumps(descriptor, indent=1) + "\n", encoding="utf-8")
    return project


def zen_listening(port: int = ZEN_PORT) -> bool:
    """Whether something listens on ``port`` on this machine (the engine's own Zen server)."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.settimeout(1.0)
        return probe.connect_ex(("127.0.0.1", port)) == 0


def command(editor: Path, project: Path, script: Path, *, render: bool = False) -> list[str]:
    """The command line that runs ``script`` (made absolute) in ``project``, on the engine's own Zen."""
    return [str(editor), str(project.resolve()), f"-ExecutePythonScript={script.resolve()}", "-unattended",
            "-nosplash", "-nopause", "-stdout", "-FullStdOutLogOutput", "-log",
            f"-NoZenAutoLaunch=127.0.0.1:{ZEN_PORT}", "-RenderOffscreen" if render else "-nullrhi"]


def capped(line: Sequence[str], *, memory: str = MEMORY_MAX) -> list[str]:
    """``line`` run in a systemd scope of at most ``memory`` (as it is without ``systemd-run``)."""
    if shutil.which("systemd-run") is None:
        return list(line)
    return ["systemd-run", "--user", "--scope", "--quiet", "--collect", "-p", f"MemoryMax={memory}",
            "-p", "MemorySwapMax=4G", "--", *line]


def environment(args: Mapping[str, str], base: Mapping[str, str] | None = None) -> dict[str, str]:
    """``base`` (default this process's environment) with each argument as ``AGENT_UE_ARG_<KEY>``."""
    env = dict(os.environ if base is None else base)
    for key, value in args.items():
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key):
            raise ValueError(f"args: {key!r} is not a usable name")
        env[f"AGENT_UE_ARG_{key.upper()}"] = str(value)
    return env


def parse_log(lines: Sequence[str]) -> tuple[list[str], list[str]]:
    """The error lines (``Error:`` or ``LogPython: Error``) and the warning lines of a log."""
    errors = [line.rstrip("\n") for line in lines if _ERROR.search(line)]
    warnings = [line.rstrip("\n") for line in lines if _WARNING.search(line) and not _ERROR.search(line)]
    return errors, warnings


def results(lines: Sequence[str]) -> list[dict[str, object]]:
    """What a script reported: each ``unreal.log("AGENT_UE " + json.dumps(...))`` line's object, in
    order (lines that are not a JSON object are skipped)."""
    found: list[dict[str, object]] = []
    for line in lines:
        match = _RESULT.search(line)
        if match is None:
            continue
        try:
            value = json.loads(match.group(1))
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            found.append(cast(dict[str, object], value))
    return found


def run_script(project: Path, script: Path, *, args: Mapping[str, str] | None = None, render: bool = False,
               timeout: float = 3600.0) -> UERun:
    """
    Run ``script`` in ``project`` with Unreal Editor headless and wait for it. The editor quits on
    the tick after the script returns, with exit code 1 when it raised. A script that goes on
    working on later ticks keeps it open with
    ``unreal.EditorPythonScripting.set_keep_python_script_alive(True)`` and sets that back to False
    when done; otherwise the run ends at ``timeout``.

    :param args: Reach the script as environment variables ``AGENT_UE_ARG_<KEY>``.
    :param render: Render offscreen (a GPU is needed); else no renderer at all (``-nullrhi``),
        where materials do not compile (``recompile_material`` raises).
    :param timeout: Seconds before the run is killed (its return code is then -9).
    :return: The run; its log is ``Saved/Logs/agent_<script>.log`` in the project.
    :raises RuntimeError: If the engine's own Zen server is not running.
    :raises FileNotFoundError: If there is no editor (``find_editor``).
    """
    editor = find_editor()
    if not zen_listening():
        raise RuntimeError(f"nothing listens on Zen port {ZEN_PORT}: start the engine's own Zen server first (it is "
                           "isolated and never auto-launches one, so as not to replace the machine's shared Zen)")
    logs = project.resolve().parent / "Saved" / "Logs"
    logs.mkdir(parents=True, exist_ok=True)
    log = logs / f"agent_{script.stem}.log"
    start = time.monotonic()
    with log.open("w", encoding="utf-8", errors="replace") as out:
        process = subprocess.Popen(capped(command(editor, project, script, render=render)), stdout=out,
                                   stderr=subprocess.STDOUT, env=environment(args or {}))
        try:
            returncode = process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            process.kill()
            returncode = -9
            _ = process.wait()
    errors, warnings = parse_log(log.read_text(encoding="utf-8", errors="replace").splitlines())
    return UERun(returncode, log, errors, warnings, time.monotonic() - start)
