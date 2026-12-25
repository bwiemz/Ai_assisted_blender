# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
Unreal Editor, headless, for BlenderAgent's engine checks: find the editor, make the scratch
project (with this folder's code plugins copied in), build those plugins, run a Python script,
automation tests or a commandlet in it and read its log. Blender-free: the checks run it from any Python 3.11+.

Nothing here writes in the engine's folder: every Unreal process (the editor, UBT) runs in a
sandbox (``bwrap``, ``sandboxed``) where that folder is the read-only lower layer of an overlay
whose writes go to a throwaway tmpfs, or without overlays is read-only itself. Left alone, the editor writes there: Python bytecode of the
engine's plugins, saved editor settings, and for a project with code UBT's target queries, whose
log rotation deletes older backups. Plugins are built by UBT for the project's own editor target,
after a dry run that refuses a build that would make or remake any file in the engine.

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
import signal
import socket
import subprocess
import sys
import tempfile
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from functools import cache
from pathlib import Path
from typing import cast

MODULES = Path(__file__).resolve().parents[3] / "scripts" / "modules"
if str(MODULES) not in sys.path:  # agent_labels, when Blender's own modules do not have it first
    sys.path.append(str(MODULES))

from agent_labels import locks  # scripts/modules

__all__ = ("UERun", "automation_command", "automation_results", "build_command", "build_plugins", "capped",
           "command", "engine_outputs", "engine_root", "environment", "find_editor", "make_project", "parse_log",
           "results", "run_automation", "run_script", "sandboxed", "zen_listening")

#: Where Unreal is built when ``BLENDER_AGENT_UE_ROOT`` does not say.
DEFAULT_ROOT = Path("~/UE5.9-src")
#: The content folder the toon masters and exports go to.
CONTENT_FOLDER = "BlenderAgent"
#: The port of the engine's own Zen server (``BLENDER_AGENT_UE_ZEN_PORT``).
ZEN_PORT = int(os.environ.get("BLENDER_AGENT_UE_ZEN_PORT", "8559"))
#: The engine's folders that Unreal must be able to write in, where no overlay can be mounted: the editor's settings and
#: logs, the shader code it writes, and UBT's own log, without which UBT crashes at its start.
WRITTEN = ("Engine/Saved", "Engine/Intermediate/ShaderAutogen", "Engine/Programs/UnrealBuildTool")
#: The most memory an Unreal run may take.
MEMORY_MAX = "20G"
#: UBT's exit codes when its dotnet segfaults: the shell's 128 + SIGSEGV, or the signal itself.
UBT_CRASHED = (128 + signal.SIGSEGV, -signal.SIGSEGV)
#: The code plugins ``make_project`` can copy into a project (``Plugins/<name>`` beside this file).
PLUGINS = Path(__file__).resolve().parent / "Plugins"
#: What of a plugin is source, and copied: the rest (Binaries, Intermediate) is built in the project.
_PLUGIN_PARTS = ("Source", "Resources", "Config", "Content", "Shaders")

_ERROR = re.compile(r"\bError:|LogPython: Error")
_RESULT = re.compile(r"LogPython: AGENT_UE (\{.*\})\s*$")
_WARNING = re.compile(r"\bWarning:|LogPython: Warning")
_TEST = re.compile(r"Test Completed\. Result=\{(\w+)\} Name=\{[^}]*\} Path=\{([^}]*)\}")


@dataclass(frozen=True)
class UERun:
    """One Unreal run: its exit code, its log, the error and warning lines in it, and how long it
    took."""

    returncode: int
    log: Path
    errors: list[str]
    warnings: list[str]
    seconds: float
    #: Whether the runner killed it at its timeout (-9 then), not something else (the OOM killer).
    timed_out: bool = False
    #: Whether UBT crashed (``UBT_CRASHED``) and this is its second run; the crashed run's log is
    #: kept beside ``log`` as ``<name>.crashed<suffix>``.
    retried: bool = False


def engine_root() -> Path:
    """The Unreal build's folder: ``BLENDER_AGENT_UE_ROOT``, default ``~/UE5.9-src``."""
    return Path(os.environ.get("BLENDER_AGENT_UE_ROOT", str(DEFAULT_ROOT))).expanduser()


def find_editor() -> Path:
    """
    ``UnrealEditor`` of the Unreal build at ``BLENDER_AGENT_UE_ROOT`` (default ``~/UE5.9-src``):
    the full editor, which ``-ExecutePythonScript`` quits once the script returns.

    :raises FileNotFoundError: If it is not there.
    """
    editor = engine_root() / "Engine" / "Binaries" / "Linux" / "UnrealEditor"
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


_TARGET = """using UnrealBuildTool;

// Made by BlenderAgent's ue.py: the editor target that builds the project's code plugins.
public class @NAME@EditorTarget : TargetRules
{
	public @NAME@EditorTarget(TargetInfo Target) : base(Target)
	{
		Type = TargetType.Editor;
		DefaultBuildSettings = BuildSettingsVersion.Latest;
		IncludeOrderVersion = EngineIncludeOrderVersion.Latest;
	}
}
"""


def _same(a: Path, b: Path) -> bool:
    return b.is_file() and a.stat().st_size == b.stat().st_size and a.read_bytes() == b.read_bytes()


def _descriptor(folder: Path) -> Path:
    """The plugin's descriptor in ``folder``: its ``.uplugin`` (the first by name, as
    ``_engine_plugins`` finds it), named after the plugin whatever the folder is called."""
    found = sorted(folder.glob("*.uplugin"))
    if not found:
        raise FileNotFoundError(f"no .uplugin in {folder}")
    return found[0]


def _copy_plugin(source: Path, destination: Path) -> None:
    """Bring ``destination``'s copy of plugin ``source`` up to date: its descriptor and source
    folders, files rewritten only when they differ, files gone from the source removed. The built
    folders are left as they are. A rewritten file gets the current time, not its source's: UBT
    rebuilds what is newer than its build, and a worktree's file can be older than the last build
    from another one."""
    descriptor = _descriptor(source)
    wanted: dict[Path, Path] = {Path(descriptor.name): descriptor}
    for part in _PLUGIN_PARTS:
        if (source / part).is_dir():
            wanted.update({f.relative_to(source): f for f in (source / part).rglob("*") if f.is_file()})
    for relative, original in wanted.items():
        copy = destination / relative
        if not _same(original, copy):
            copy.parent.mkdir(parents=True, exist_ok=True)
            _ = shutil.copyfile(original, copy)
    for part in _PLUGIN_PARTS:
        folder = destination / part
        if not folder.is_dir():
            continue
        for f in sorted(folder.rglob("*"), reverse=True):  # files before their folders
            if f.is_file() and f.relative_to(destination) not in wanted:
                f.unlink()
            elif f.is_dir() and not any(f.iterdir()):
                f.rmdir()


def _build_id(folder: Path) -> str | None:
    """The build of ``folder``'s Linux editor binaries (``Binaries/Linux/UnrealEditor.modules``), or
    None when it has none."""
    try:
        return str(json.loads((folder / "Binaries" / "Linux" / "UnrealEditor.modules").read_text(encoding="utf-8"))["BuildId"])
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _needs(descriptor: Path) -> list[str]:
    """The plugins a ``.uplugin`` enables (its ``Plugins``); none when it cannot be read."""
    try:
        entries = cast(list[object], json.loads(descriptor.read_text(encoding="utf-8")).get("Plugins", []))
    except (OSError, ValueError, AttributeError):
        return []
    named: list[str] = []
    for entry in entries:
        if isinstance(entry, dict) and cast(dict[str, object], entry).get("Enabled") is True:
            named.append(str(cast(dict[str, object], entry).get("Name")))
    return named


def _engine_plugins() -> dict[str, Path]:
    """The engine's plugins by name: each one's folder (the first ``.uplugin`` on each branch)."""
    found: dict[str, Path] = {}
    for folder, dirs, files in os.walk(engine_root() / "Engine" / "Plugins"):
        named = sorted(f for f in files if f.endswith(".uplugin"))
        if named:
            _ = found.setdefault(named[0][: -len(".uplugin")], Path(folder))
            dirs.clear()
    return found


def stale_engine_plugins(plugins: Sequence[str]) -> list[Path]:
    """
    The engine plugins that ``plugins`` (of ``PLUGINS``) need, through their descriptors' enabled
    ``Plugins`` all the way down, whose editor binaries are of another build than the engine's, or
    are not built: Unreal skips their modules, and building them would write the engine.
    ``make_project`` copies them into the project, where Unreal favours them over the engine's.

    :return: Their folders in the engine; none when the engine has no build there.
    """
    engine = _build_id(engine_root() / "Engine")
    if engine is None:
        return []
    known = _engine_plugins()
    stale: list[Path] = []
    seen: set[str] = set()
    queue = [PLUGINS / p / f"{p}.uplugin" for p in plugins]
    while queue:
        for name in _needs(queue.pop(0)):
            if name in seen or name not in known or (PLUGINS / name).is_dir():
                continue
            seen.add(name)
            if _build_id(known[name]) != engine:
                stale.append(known[name])
            queue.append(known[name] / f"{name}.uplugin")
    return stale


#: The file ``_link_plugins`` leaves in its copy of an engine plugin: the engine's folder of it.
_ENGINE_COPY = ".blender_agent_engine_copy"


def _link_plugins(project: Path, plugins: Sequence[str]) -> None:
    """Copy ``plugins`` into ``project``, with the engine plugins they need that the engine has not
    built (``stale_engine_plugins``), each under its descriptor's name; take out the copies of
    engine plugins it made before that the engine has built since (they would shadow the engine's),
    and an older build's unmarked copy of one under its engine folder's name; enable ``plugins`` and
    give the project an editor target to build them."""
    name = project.stem
    if not name.isidentifier():
        raise ValueError(f"plugins: the project name {name!r} must be a C# name to build plugins (its target class)")
    missing = [p for p in plugins if not (PLUGINS / p / f"{p}.uplugin").is_file()]
    if missing:
        raise ValueError(f"plugins: no plugin {missing[0]!r} in {PLUGINS}")
    for plugin in plugins:
        _copy_plugin(PLUGINS / plugin, project.parent / "Plugins" / plugin)
    copies = project.parent / "Plugins"
    stale = {_descriptor(folder).stem: folder for folder in stale_engine_plugins(plugins)}
    for plugin, folder in stale.items():
        _copy_plugin(folder, copies / plugin)
        _ = (copies / plugin / _ENGINE_COPY).write_text(f"{folder}\n", encoding="utf-8")
        # An older build copied it unmarked under its engine folder's name: that copy is the same
        # plugin, which Unreal would find twice.
        legacy = copies / folder.name
        if (folder.name != plugin and folder.name not in plugins and not (legacy / _ENGINE_COPY).exists()
                and (legacy / f"{plugin}.uplugin").is_file()):
            shutil.rmtree(legacy)
    # Only a copy whose engine plugin is now of the engine's build goes: one this call's plugins do not
    # need may be another enabled plugin's (a project made with fewer plugins than it holds).
    engine = _build_id(engine_root() / "Engine")
    for copy in sorted(copies.iterdir()) if copies.is_dir() else []:
        marker = copy / _ENGINE_COPY
        if (marker.is_file() and copy.name not in stale and engine is not None
                and _build_id(Path(marker.read_text(encoding="utf-8").strip())) == engine):
            shutil.rmtree(copy)
    descriptor = cast(dict[str, object], json.loads(project.read_text(encoding="utf-8")))
    entries = cast(list[dict[str, object]], descriptor.setdefault("Plugins", []))
    changed = False
    for plugin in plugins:
        entry = next((e for e in entries if e.get("Name") == plugin), None)
        if entry is None:
            entries.append({"Name": plugin, "Enabled": True})
            changed = True
        elif entry.get("Enabled") is not True:
            entry["Enabled"] = True
            changed = True
    if changed:
        _ = project.write_text(json.dumps(descriptor, indent=1) + "\n", encoding="utf-8")
    target = project.parent / "Source" / f"{name}Editor.Target.cs"
    text = _TARGET.replace("@NAME@", name)
    if not target.is_file() or target.read_text(encoding="utf-8") != text:
        target.parent.mkdir(parents=True, exist_ok=True)
        _ = target.write_text(text, encoding="utf-8")


def make_project(path: Path, *, plugins: Sequence[str] = ()) -> Path:
    """
    A blank content-only project in folder ``path`` (made if missing), named after it: Python and
    the editor scripting utilities on, Substrate on, and a ``/Game/BlenderAgent`` folder. An
    existing project there is kept as it is.

    :param plugins: Code plugins of this folder's ``Plugins`` to copy into the project's
        ``Plugins`` (brought up to date on every call: a copy, so their build products stay in
        the project) and enable, with an editor target ``<name>Editor`` to build them
        (``build_plugins``). The engine plugins they need whose binaries are not of the engine's
        build are copied in too, under their descriptors' names, to be built there
        (``stale_engine_plugins``); such a copy is taken out again once the engine's own is of
        its build, so that it no longer shadows it.
    :return: The ``.uproject`` file.
    :raises ValueError: For an unknown plugin, or with plugins a project name that is not a C# name.
    """
    path = path.expanduser().resolve()
    project = path / f"{path.name}.uproject"
    if project.is_file():
        if plugins:
            _link_plugins(project, plugins)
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
    if plugins:
        _link_plugins(project, plugins)
    return project


def zen_listening(port: int = ZEN_PORT) -> bool:
    """Whether something listens on ``port`` on this machine (the engine's own Zen server)."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.settimeout(1.0)
        return probe.connect_ex(("127.0.0.1", port)) == 0


def command(editor: Path, project: Path, script: Path, *, render: bool = False,
            cvars: Mapping[str, str] | None = None) -> list[str]:
    """
    The command line that runs ``script`` (made absolute) in ``project``, on the engine's own Zen.

    :param cvars: Console variables set from the start (``-dpcvars=name=value,...``), such as
        ``{"r.Streaming.PoolSize": "2048"}``.
    :raises ValueError: For a console variable name or value that is empty or holds a space, a
        comma or (in a name) an equals sign.
    """
    line = [str(editor), str(project.resolve()), f"-ExecutePythonScript={script.resolve()}", "-unattended",
            "-nosplash", "-nopause", "-stdout", "-FullStdOutLogOutput", "-log",
            f"-NoZenAutoLaunch=127.0.0.1:{ZEN_PORT}", "-RenderOffscreen" if render else "-nullrhi"]
    pairs = [f"{name}={value}" for name, value in _cvars(cvars).items()]
    return [*line, "-dpcvars=" + ",".join(pairs)] if pairs else line


def _cvars(cvars: Mapping[str, str] | None) -> dict[str, str]:
    if cvars is None:
        return {}
    if not isinstance(cast(object, cvars), Mapping):
        raise TypeError(f"cvars must map console variable names to values, not {type(cvars).__name__}")
    for name, value in cvars.items():
        if not isinstance(cast(object, name), str) or not isinstance(cast(object, value), str):
            raise TypeError(f"cvars: names and values must be strings, not {name!r}: {value!r}")
        if not re.fullmatch(r"[A-Za-z][\w.]*", name) or not re.fullmatch(r"[^\s,]+", value):
            raise ValueError(f"cvars: {name!r}={value!r} is not a console variable setting (a name of letters, "
                             "digits, _ and ., and a value with no space or comma)")
    return dict(cvars)


def automation_command(editor: Path, project: Path, tests: str) -> list[str]:
    """The command line that runs the automation tests whose names start with ``tests`` in
    ``project`` (no renderer, on the engine's own Zen) and quits."""
    if not tests or not re.fullmatch(r"[\w.+ -]+", tests):
        raise ValueError(f"tests: expected a test name or prefix, not {tests!r}")
    return [str(editor), str(project.resolve()), f"-ExecCmds=Automation RunTests {tests};Quit", "-unattended",
            "-nosplash", "-nopause", "-stdout", "-FullStdOutLogOutput", "-log", f"-NoZenAutoLaunch=127.0.0.1:{ZEN_PORT}",
            "-nullrhi"]


def commandlet_command(editor: Path, project: Path, commandlet: str, args: Sequence[str], *,
                       render: bool = False) -> list[str]:
    """
    The command line that runs ``commandlet`` (``-run=<commandlet>``) in ``project`` with ``args``
    after it, on the engine's own Zen and without source control (``-SCCProvider=None``).

    :param args: The commandlet's own arguments (a map's package path, ``-Builder=...``), as given.
    :param render: Let the commandlet render, offscreen (``-AllowCommandletRendering
        -RenderOffscreen``), as the HLOD builder must to bake merged meshes; else it has no
        renderer at all (``-nullrhi``).
    :raises ValueError: For a ``commandlet`` that is not a name (letters, digits and _).
    :raises TypeError: For ``args`` that are not all strings.
    """
    if not isinstance(cast(object, commandlet), str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", commandlet):
        raise ValueError(f"commandlet: expected a commandlet's name (letters, digits and _), not {commandlet!r}")
    if isinstance(cast(object, args), str) or not all(isinstance(cast(object, arg), str) for arg in args):
        raise TypeError(f"args: expected a sequence of strings, not {args!r}")
    shown = ["-AllowCommandletRendering", "-RenderOffscreen"] if render else ["-nullrhi"]
    return [str(editor), str(project.resolve()), f"-run={commandlet}", *args, "-unattended", "-nosplash", "-nopause",
            "-stdout", "-FullStdOutLogOutput", "-log", f"-NoZenAutoLaunch=127.0.0.1:{ZEN_PORT}", "-SCCProvider=None",
            *shown]


def build_command(project: Path, *, log: Path, jobs: int = 8, outdated: Path | None = None) -> list[str]:
    """
    The command line that builds ``project``'s editor target (its code plugins) with UBT, in
    Development, in a sandbox where the engine's folder is the read-only lower layer of an overlay
    whose writes (UBT's action history, logs and traces) go to a throwaway tmpfs: the engine is
    never written. Not ``-NoEngineChanges``: Unreal 5.9's patch then leaves engine files out of the
    adaptive unity working set, which regroups the unity files of engine modules the shared engine
    built otherwise. ``build_plugins`` checks with a dry run instead.

    :param outdated: Only list the actions the build would run, as JSON in this file (UBT's
        ``-WriteOutdatedActions``), and build nothing.
    :raises RuntimeError: Without ``bwrap`` (no sandbox: no build).
    """
    script = engine_root().resolve() / "Engine" / "Build" / "BatchFiles" / "Linux" / "Build.sh"
    line = [str(script), f"{project.stem}Editor", "Linux", "Development", f"-Project={project}", f"-Log={log}",
            f"-MaxParallelActions={jobs}", "-WaitMutex"]
    if outdated is not None:
        line.append(f"-WriteOutdatedActions={outdated}")
    return sandboxed(line)


def sandboxed(line: Sequence[str]) -> list[str]:
    """
    ``line`` run where the engine's folder (``engine_root``) is the read-only lower layer of an
    overlay whose writes go to a throwaway tmpfs (``bwrap``): what it writes there is gone when
    it ends, and the engine is never written. Where no overlay can be mounted (the kernel's module
    is missing, as after a kernel update until the computer restarts, or ``bwrap`` is older than
    0.11), the engine's folder is read-only, but for throwaway copies in memory of the folders
    Unreal cannot do without writing in (``WRITTEN``). The rest of the machine is as it is
    (devices, the GPU and the network included). The sandbox ends with the process that started it.

    :raises RuntimeError: Without ``bwrap``: nothing Unreal runs unsandboxed.
    """
    if shutil.which("bwrap") is None:
        raise RuntimeError("bwrap is not installed: Unreal only runs with its engine folder kept unwritten")
    root = engine_root().resolve()
    machine = ["bwrap", "--die-with-parent", "--dev-bind", "/", "/"]
    if _overlays(root):
        return [*machine, "--overlay-src", str(root), "--tmp-overlay", str(root), "--", *line]
    machine += ["--ro-bind", str(root), str(root)]
    folders = [str(root / name) for name in WRITTEN if (root / name).is_dir()]
    for folder in folders:  # what is bound comes from outside the sandbox: the engine's own folder, not the empty one
        machine += ["--tmpfs", folder, "--ro-bind", folder, f"{folder}/{_ORIGINAL}"]
    copy = f'while [ "$1" != -- ]; do cp -a "$1/{_ORIGINAL}/." "$1/" || exit 1; shift; done; shift; exec "$@"'
    return [*machine, "--", "sh", "-c", copy, "sh", *folders, "--", *line]


#: Where a folder of ``WRITTEN`` has the engine's own files, read-only, beside their copies.
_ORIGINAL = ".agent_original"


@cache
def _overlays(root: Path) -> bool:
    """Whether ``bwrap`` can lay an overlay over ``root``."""
    tried = subprocess.run(["bwrap", "--dev-bind", "/", "/", "--overlay-src", str(root), "--tmp-overlay", str(root),
                            "--", "true"], capture_output=True, text=True, check=False)
    if tried.returncode != 0:
        print(f"no overlay over the engine's folder, which is read-only instead: {tried.stderr.strip()}",
              file=sys.stderr)
    return tried.returncode == 0


def engine_outputs(outdated: Mapping[str, object], root: Path) -> list[str]:
    """The files under ``root`` (the engine) that the actions of a UBT ``-WriteOutdatedActions``
    listing would make or remake."""
    actions = cast(list[dict[str, object]], outdated.get("Actions", []))
    produced = (cast(list[str], action.get("ProducedItems", [])) for action in actions)
    return [item for items in produced for item in items if Path(item).is_relative_to(root)]


def automation_results(lines: Sequence[str]) -> dict[str, str]:
    """Each finished automation test's result (``Success``, ``Fail``, ...) by its full name."""
    found: dict[str, str] = {}
    for line in lines:
        match = _TEST.search(line)
        if match is not None:
            found[match.group(2)] = match.group(1)
    return found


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
               timeout: float = 3600.0, cvars: Mapping[str, str] | None = None) -> UERun:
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
    :param cvars: Console variables set from the start (``command``).
    :return: The run; its log is ``Saved/Logs/agent_<script>.log`` in the project.
    :raises RuntimeError: If the engine's own Zen server is not running, or without ``bwrap``
        (``sandboxed``).
    :raises FileNotFoundError: If there is no editor (``find_editor``).
    """
    editor = find_editor()
    _need_zen()
    line = sandboxed(command(editor, project, script, render=render, cvars=cvars))
    log = _log(project, f"agent_{script.stem}.log")
    return _run(capped(line), log, timeout, environment(args or {}))


def run_automation(project: Path, tests: str, *, timeout: float = 3600.0) -> UERun:
    """
    Run the automation tests whose names start with ``tests`` in ``project`` with Unreal Editor
    headless (no renderer) and wait for it; ``automation_results`` reads each test's result from
    the log. The editor quits when they are done, with exit code 0 only when all passed.

    :return: The run; its log is ``Saved/Logs/agent_tests.log`` in the project.
    :raises RuntimeError: If the engine's own Zen server is not running, or without ``bwrap``.
    :raises FileNotFoundError: If there is no editor (``find_editor``).
    :raises ValueError: For a ``tests`` that is not a test name or prefix.
    """
    line = sandboxed(automation_command(find_editor(), project, tests))
    _need_zen()
    return _run(capped(line), _log(project, "agent_tests.log"), timeout, dict(os.environ))


def run_commandlet(project: Path, commandlet: str, args: Sequence[str] = (), *, render: bool = False,
                   timeout: float = 3600.0) -> UERun:
    """
    Run ``commandlet`` in ``project`` with Unreal Editor headless (``commandlet_command``) and wait
    for it, sandboxed and capped in memory like a script run.

    :param render: Let it render offscreen (a GPU is needed), as the World Partition HLOD builder
        must.
    :param timeout: Seconds before the run is killed (its return code is then -9).
    :return: The run; its log is ``Saved/Logs/agent_<commandlet>.log`` in the project.
    :raises RuntimeError: If the engine's own Zen server is not running, or without ``bwrap``.
    :raises FileNotFoundError: If there is no editor (``find_editor``).
    :raises ValueError: For a ``commandlet`` that is not a name.
    :raises TypeError: For ``args`` that are not all strings.
    """
    line = sandboxed(commandlet_command(find_editor(), project, commandlet, args, render=render))
    _need_zen()
    return _run(capped(line), _log(project, f"agent_{commandlet}.log"), timeout, dict(os.environ))


def build_plugins(project: Path, *, jobs: int = 8, timeout: float = 3600.0) -> UERun:
    """
    Build ``project``'s code plugins (``make_project(..., plugins=...)``) with UBT
    (``build_command``: the engine never written), capped in memory like an editor run. A dry run
    first lists what the build would do; the build is refused if any of it is in the engine (the
    engine's build products are not those of this target: another project's build changed them,
    or the engine needs building). The binaries go to ``Plugins/<name>/Binaries`` in the project.

    A dry run that lists engine files is run once more before refusing. UnrealHeaderTool runs
    in a dry run when a plugin header changed. It then rewrites NetCore's ``NetCore.init.gen.cpp``
    in the sandbox with a package CRC other than the engine's, so NetCore looks outdated. The
    second dry run finds the header tool's output up to date, and it lists only what the build
    really needs.

    A dry run or build whose UBT crashed (``UBT_CRASHED``) runs once more. UBT's dotnet can
    segfault in the Build Accelerator's trace code (``libUbaHost.so``, ``Trace_TaskEnd``); 5.9
    runs every action through that executor (``-NoUBA`` only turns its detouring off), and the
    crash comes and goes. A second crash is returned as it is. The build that ran twice says so
    (``retried``), its crashed run's log kept as ``agent_build.crashed.log``.

    :return: The build; its log (UBT's output) is ``Saved/Logs/agent_build.log`` in the project,
        UBT's own ``Saved/Logs/agent_ubt.log``. A failed dry run is returned as it is.
    :raises RuntimeError: Without ``bwrap``, when the build would make or remake engine files, or
        when a dry run ends well but writes no listing of what the build would do.
    """
    project = project.resolve()
    log = _log(project, "agent_build.log")
    listing = project.parent / "Saved" / "agent_outdated.json"
    changes: list[str] = []
    for _ in range(2):
        listing.unlink(missing_ok=True)
        dry = _ubt(build_command(project, log=log.with_name("agent_ubt_dry.log"), jobs=jobs, outdated=listing),
                   log.with_name("agent_build_dry.log"), timeout)
        if dry.returncode != 0:
            return dry
        if not listing.is_file():
            raise RuntimeError(f"UBT's dry run ended well but wrote no listing of what the build would do "
                               f"({listing}): see {dry.log}")
        changes = engine_outputs(json.loads(listing.read_text(encoding="utf-8")), engine_root().resolve())
        if not changes:
            break
    if changes:
        raise RuntimeError(f"the build would make or remake {len(changes)} files in the engine, so it was not run "
                           f"(see {listing}): {', '.join(changes[:5])}")
    return _ubt(build_command(project, log=log.with_name("agent_ubt.log"), jobs=jobs), log, timeout)


def _ubt(line: list[str], log: Path, timeout: float) -> UERun:
    """UBT's ``line`` run capped, and once more if it crashed (``build_plugins``): the crashed
    run's log kept beside ``log`` (``<name>.crashed<suffix>``, an earlier run's removed first),
    the second run marked ``retried``."""
    crashed = log.with_name(f"{log.stem}.crashed{log.suffix}")
    crashed.unlink(missing_ok=True)
    run = _run(capped(line), log, timeout, dict(os.environ))
    if run.returncode in UBT_CRASHED:
        if log.is_file():
            _ = log.replace(crashed)
        run = replace(_run(capped(line), log, timeout, dict(os.environ)), retried=True)
    return run


def _need_zen() -> None:
    if not zen_listening():
        raise RuntimeError(f"nothing listens on Zen port {ZEN_PORT}: start the engine's own Zen server first (it is "
                           "isolated and never auto-launches one, so as not to replace the machine's shared Zen)")


def _log(project: Path, name: str) -> Path:
    logs = project.resolve().parent / "Saved" / "Logs"
    logs.mkdir(parents=True, exist_ok=True)
    return logs / name


def _lock_path() -> Path:
    """The lock every Unreal run holds: ``BLENDER_AGENT_UE_LOCK``, else one in the user's runtime
    folder (or the temporary folder)."""
    named = os.environ.get("BLENDER_AGENT_UE_LOCK")
    if named:
        return Path(named)
    return Path(os.environ.get("XDG_RUNTIME_DIR") or tempfile.gettempdir()) / "blender_agent_ue.lock"


def _kill(process: subprocess.Popen[bytes]) -> None:
    """End a process of ``_run`` and all that it started."""
    if sys.platform == "win32":
        _ = subprocess.run(["taskkill", "/T", "/F", "/PID", str(process.pid)], capture_output=True, check=False)
    else:
        os.killpg(process.pid, signal.SIGKILL)


def _run(line: Sequence[str], log: Path, timeout: float, env: Mapping[str, str]) -> UERun:
    start = time.monotonic()
    lock_path = _lock_path()
    with lock_path.open("a") as held:
        if not locks.lock(held.fileno()):  # Unreal runs alone: it takes 10-20 GB, and two editors on one project collide
            raise RuntimeError(f"another Unreal run holds {lock_path}: Unreal runs alone; wait for it to end")
        timed_out = False
        with log.open("w", encoding="utf-8", errors="replace") as out:
            # Its own process group, so that a timeout kills what it started too (UBT's dotnet, the
            # editor under bwrap), not only the first process.
            process = subprocess.Popen(list(line), stdout=out, stderr=subprocess.STDOUT, env=dict(env),
                                       start_new_session=True)
            try:
                returncode = process.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                _kill(process)
                returncode, timed_out = -9, True
                _ = process.wait()
    errors, warnings = parse_log(log.read_text(encoding="utf-8", errors="replace").splitlines())
    return UERun(returncode, log, errors, warnings, time.monotonic() - start, timed_out)
