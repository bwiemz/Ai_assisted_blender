#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
Claude Code's PreToolUse hook on ``Bash``, ``Write``, ``Edit``, ``MultiEdit``, ``NotebookEdit`` and
every MCP tool (``mcp__.*``): keeps the agent away from the spend gate's own parts.

It denies:

- shell commands, and MCP tool inputs (``execute_blender_code``'s code, a shell tool's command,
  …), whose text runs ``spend.py unlock`` or ``spend.py install``, names ``spend.sqlite`` or the
  installed ``install/spend`` folder, says ``disableAllHooks``, imports ``ledger``, or opens a
  pseudo-terminal (``script -c``, ``unbuffer``, ``socat``, ``pty.*``, ``forkpty``) to pass the
  terminal check;
- shell commands and MCP tool inputs that would spend credits outside the gated MCP tools: the
  Tripo command line's paid subcommands (``tripo make``, ``ai``, ``redo``, ``generate``,
  ``model``, ``anim``, ``mesh``, ``batch``, ``files``, ``topup``; its free ones, such as
  ``balance``, ``usage``, ``task`` and ``history``, pass) and any text naming the services' HTTP
  APIs (``api.meshy.ai``, ``api.tripo3d.ai``);
- writes to any ``spend.sqlite*`` file or into ``~/BlenderAgent/install/spend``;
- edits of a Claude Code settings file (the user's, or any ``.claude/settings*.json``) that
  would change or drop the spend hooks' entries, switch every hook off (``disableAllHooks``), or
  leave a file holding those entries unreadable. The edit is applied to a copy and the result
  parsed as strictly as Claude Code's ``JSON.parse`` (no ``NaN`` or ``Infinity``), so renaming a
  key away or editing a neighbouring line counts too; an edit the guard cannot replay exactly (the
  Edit tool normalises quotes) is refused on a file holding the entries.

Everything else passes untouched. It matches text, so it stops the agent's ordinary routes,
not a determined adversary (a script written to a file and run later is not read); the paid
calls themselves are gated by ``hook.py``, which fails closed, and :meth:`ledger.Ledger.unlock`
and :func:`spend.install` refuse to run without a terminal. A fault here lets the tool call
through (and says so on stderr), so a guard bug can never stop every tool call in every
session; the one exception is a write to a settings file, which a fault refuses.
"""

from __future__ import annotations

import json
import os
import re
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, cast

__all__ = ("HOOK_FILES", "decide", "main")

#: The spend hooks' scripts, which mark their entries in Claude Code's settings.
HOOK_FILES = ("spend/hook.py", "spend/guard.py")
_COMMAND = re.compile(r"spend\.py\b[^\n;&|]*\b(unlock|install)\b")
_PTY = re.compile(r"\b(unbuffer|socat|forkpty|openpty)\b|\bpty\.\w+"
                  r"|(^|[\s;&|(])script\b[^\n;&|]*\s(-[A-Za-z]*c|--c[a-z]*\b)")
_LEDGER_IMPORT = re.compile(r"\b(import|from)\s+ledger\b|\b(import_module|__import__)\s*\(\s*['\"]ledger\b")
# The Tripo CLI's paid subcommands, after any options, as a shell word or a list item: neither
# word inside a longer word (``tripo`` may follow an option letter: ``env -Stripo``), the
# subcommand not an option's (``--model``). Matched case-folded with line continuations joined, on
# the text as it is and with the quotes, backslashes and backticks the shell would remove taken out
# (a quote may be the only boundary).
_TRIPO_CLI = re.compile(r"(?:(?<!\w)|(?<!\S)-[a-z]+?)tripo(-cli)?\b[^\n;&|]*?(?<![\w-])"
                        r"(make|ai|redo|generate|model|anim|mesh|batch|files|topup)\b")
_QUOTING = re.compile(r"[\\'\"`]")
# Matched case-folded: host names and the settings key are case-insensitive to their readers.
_TEXT_MARKERS = ("spend.sqlite", "install/spend", "disableallhooks", "api.meshy.ai", "api.tripo3d.ai")
_WRITERS = ("Write", "Edit", "MultiEdit", "NotebookEdit")
_SETTINGS_NAMES = ("settings.json", "settings.local.json")


def _deny(reason: str) -> dict[str, Any]:
    return {"hookSpecificOutput": {"hookEventName": "PreToolUse", "permissionDecision": "deny",
                                   "permissionDecisionReason": f"BlenderAgent spend guard: {reason}"}}


def _installed() -> Path:
    root = Path(os.environ.get("BLENDER_AGENT_ROOT") or Path.home() / "BlenderAgent").expanduser()
    return (root / "install" / "spend").resolve()


def _settings() -> tuple[Path, ...]:
    home = Path.home() / ".claude"
    return home / "settings.json", home / "settings.local.json"


def _strings(value: object) -> list[str]:
    """Every string in ``value``: itself, or the keys and values of its mappings and lists."""
    if isinstance(value, str):
        return [value]
    if isinstance(value, Mapping):
        found: list[str] = []
        for key, item in cast("Mapping[object, object]", value).items():
            found += _strings(key) + _strings(item)
        return found
    if isinstance(value, (list, tuple)):
        return [text for item in cast("Sequence[object]", value) for text in _strings(item)]
    return []


def _risky(text: str) -> bool:
    folded = text.casefold().replace("\\\n", " ")
    return (any(pattern.search(text) for pattern in (_COMMAND, _PTY, _LEDGER_IMPORT))
            or any(_TRIPO_CLI.search(each) is not None for each in (folded, _QUOTING.sub("", folded)))
            or any(marker in folded for marker in _TEXT_MARKERS))


def _items(value: object) -> list[object]:
    return list(cast("list[object]", value)) if isinstance(value, list) else []


def _no_constant(name: str) -> object:
    raise ValueError(f"{name} is not JSON")


def _parse(text: str) -> Mapping[str, Any] | None:
    """A settings file's JSON object, or None when ``JSON.parse`` would not read one."""
    try:
        document: object = json.loads(text, parse_constant=_no_constant)
    except ValueError:
        return None
    return cast("Mapping[str, Any]", document) if isinstance(document, Mapping) else None


def _spend_entries(settings: Mapping[str, Any] | None) -> list[str]:
    """The hook entries in ``settings`` that run the spend hook or guard, each as canonical JSON."""
    hooks = settings.get("hooks") if settings is not None else None
    if not isinstance(hooks, Mapping):
        return []
    found: list[str] = []
    for event, groups in cast("Mapping[str, object]", hooks).items():
        for group in _items(groups):
            if not isinstance(group, Mapping):
                continue
            matcher = cast("Mapping[str, Any]", group).get("matcher")
            for entry in _items(cast("Mapping[str, Any]", group).get("hooks")):
                command = cast("Mapping[str, Any]", entry).get("command") if isinstance(entry, Mapping) else None
                if isinstance(command, str) and any(name in command for name in HOOK_FILES):
                    found.append(json.dumps({"event": event, "matcher": matcher, "hook": entry}, sort_keys=True))
    return sorted(found)


def _edited(tool: str, current: str, tool_input: Mapping[str, Any]) -> str | None:
    """The file's text after the tool call, or None when the call cannot apply (the tool then fails)."""
    if tool == "Write":
        content = tool_input.get("content")
        return content if isinstance(content, str) else None
    if tool == "Edit":
        edits: list[object] = [tool_input]
    elif tool == "MultiEdit":
        edits = _items(tool_input.get("edits"))
    else:
        return None
    text = current
    for edit in edits:
        if not isinstance(edit, Mapping):
            return None
        fields = cast("Mapping[str, Any]", edit)
        old, new = fields.get("old_string"), fields.get("new_string")
        if not isinstance(old, str) or not isinstance(new, str) or not old or old not in text:
            return None
        text = text.replace(old, new) if fields.get("replace_all") is True else text.replace(old, new, 1)
    return text


def _settings_refusal(tool: str, path: Path, tool_input: Mapping[str, Any]) -> str | None:
    """
    Why a write to a settings file is refused, or None to allow it.

    Unlike the rest of the guard this fails closed: any fault while checking (nesting too deep
    for Python's parser, an unreadable file, …) refuses the write, since the parser Claude Code
    uses might read the same text and lose the spend hooks.
    """
    try:
        return _settings_check(tool, path, tool_input)
    except Exception as error:  # noqa: BLE001 (fail closed on settings files: see the docstring)
        return f"the guard could not check this edit ({type(error).__name__}), so it is refused"


def _settings_check(tool: str, path: Path, tool_input: Mapping[str, Any]) -> str | None:
    current = path.read_text(encoding="utf-8") if path.is_file() else ""
    before = _spend_entries(_parse(current))
    text = _edited(tool, current, tool_input)
    if text is None:
        return "the guard cannot replay this edit exactly, so it cannot check the spend hooks" if before else None
    after = _parse(text)
    if after is None:
        return "it would leave the file unreadable, which switches off every hook in it" if before else None
    if after.get("disableAllHooks"):
        return "it would switch off every hook (disableAllHooks)"
    if _spend_entries(after) != before:
        return "it would change or drop the spend hooks' entries"
    return None


def decide(payload: object, *, settings: Sequence[Path] | None = None) -> dict[str, Any] | None:
    """
    The guard's answer to one PreToolUse event.

    :param payload: The event (``tool_name``, ``tool_input``, …).
    :param settings: Claude Code's user settings files to protect; default the user's. Any
        ``.claude/settings*.json`` is checked as well.
    :returns: A deny, or None to let the call through.
    """
    if not isinstance(payload, Mapping):
        return None
    event = cast("Mapping[str, Any]", payload)
    tool, raw = event.get("tool_name"), event.get("tool_input")
    tool_input: Mapping[str, Any] = cast("Mapping[str, Any]", raw) if isinstance(raw, Mapping) else {}
    if tool == "Bash" or (isinstance(tool, str) and tool.startswith("mcp__")):
        texts = _strings(tool_input.get("command")) if tool == "Bash" else _strings(tool_input)
        if any(_risky(text) for text in texts):
            return _deny("the agent may not unlock or reinstall the spend gate, touch its ledger or installed "
                         "files, or switch hooks off, and spends credits only through the gated MCP tools "
                         "(never the tripo command line or the services' HTTP APIs); Brandon does the rest in "
                         "his own terminal")
        return None
    if tool not in _WRITERS:
        return None
    raw_path = tool_input.get("file_path") or tool_input.get("notebook_path")
    if not isinstance(raw_path, str) or not raw_path:
        return None
    path = Path(raw_path).expanduser().resolve()
    if path.name.startswith("spend.sqlite") or path.is_relative_to(_installed()):
        return _deny(f"{path} belongs to the spend gate; only Brandon changes it")
    protected = {Path(p).expanduser().resolve() for p in (_settings() if settings is None else settings)}
    if path in protected or (path.name in _SETTINGS_NAMES and path.parent.name == ".claude"):
        reason = _settings_refusal(str(tool), path, tool_input)
        if reason is not None:
            return _deny(f"this edit of {path} is refused: {reason}; only Brandon changes the spend hooks")
    return None


def main() -> int:
    """Read the event from stdin and print a deny when there is one; always exit 0."""
    try:
        out = decide(json.load(sys.stdin))
    except Exception as error:  # noqa: BLE001 (fail open: a guard fault must not stop every tool call)
        print(f"BlenderAgent spend guard failed open: {type(error).__name__}: {error}", file=sys.stderr)
        return 0
    if out is not None:
        print(json.dumps(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
