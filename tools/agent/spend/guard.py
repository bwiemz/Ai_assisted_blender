#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
Claude Code's PreToolUse hook on ``Bash``, ``Write``, ``Edit`` and ``MultiEdit``: keeps the agent
away from the spend gate's own parts.

It denies:

- shell commands that run ``spend.py unlock`` or ``spend.py install``, or name ``spend.sqlite``
  or the installed ``install/spend`` folder;
- writes to any ``spend.sqlite*`` file or into ``~/BlenderAgent/install/spend``;
- edits of Claude Code's settings that touch the spend hooks' entries.

Everything else passes untouched. It matches text, so it stops the agent's ordinary routes,
not a determined adversary; the paid calls themselves are gated by ``hook.py``, which fails
closed. A fault here lets the tool call through (and says so on stderr), so a guard bug can
never stop every shell command in every session.
"""

from __future__ import annotations

import json
import os
import re
import sys
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, cast

__all__ = ("decide", "main")

#: Text that marks the spend hooks' entries in Claude Code's settings.
MARKERS = ("spend/hook.py", "spend/guard.py", "mcp__meshy__", "mcp__tripo__")
_COMMAND = re.compile(r"spend\.py\b[^\n;&|]*\b(unlock|install)\b")
_WRITERS = ("Write", "Edit", "MultiEdit", "NotebookEdit")


def _deny(reason: str) -> dict[str, Any]:
    return {"hookSpecificOutput": {"hookEventName": "PreToolUse", "permissionDecision": "deny",
                                   "permissionDecisionReason": f"BlenderAgent spend guard: {reason}"}}


def _installed() -> Path:
    root = Path(os.environ.get("BLENDER_AGENT_ROOT") or Path.home() / "BlenderAgent").expanduser()
    return (root / "install" / "spend").resolve()


def _settings() -> tuple[Path, ...]:
    home = Path.home() / ".claude"
    return home / "settings.json", home / "settings.local.json"


def _marked(texts: Iterable[object]) -> bool:
    return any(isinstance(text, str) and any(marker in text for marker in MARKERS) for text in texts)


def _old_strings(edits: object) -> list[object]:
    """The ``old_string`` of each of a MultiEdit's edits."""
    found: list[object] = []
    for item in cast("list[object]", edits) if isinstance(edits, list) else []:
        if isinstance(item, Mapping):
            found.append(cast("Mapping[str, Any]", item).get("old_string"))
    return found


def _settings_edit(tool: str, path: Path, tool_input: Mapping[str, Any]) -> bool:
    """Whether an edit of a settings file would change or drop the spend hooks."""
    if tool == "Edit":
        return _marked([tool_input.get("old_string")])
    if tool == "MultiEdit":
        return _marked(_old_strings(tool_input.get("edits")))
    if tool == "Write":
        current = path.read_text(encoding="utf-8") if path.is_file() else ""
        content = tool_input.get("content")
        new = content if isinstance(content, str) else ""
        return "spend/hook.py" in current and not ("spend/hook.py" in new and "spend/guard.py" in new)
    return False


def decide(payload: object, *, settings: Sequence[Path] | None = None) -> dict[str, Any] | None:
    """
    The guard's answer to one PreToolUse event.

    :param payload: The event (``tool_name``, ``tool_input``, …).
    :param settings: Claude Code's settings files to protect; default the user's.
    :returns: A deny, or None to let the call through.
    """
    if not isinstance(payload, Mapping):
        return None
    event = cast("Mapping[str, Any]", payload)
    tool, raw = event.get("tool_name"), event.get("tool_input")
    tool_input: Mapping[str, Any] = cast("Mapping[str, Any]", raw) if isinstance(raw, Mapping) else {}
    if tool == "Bash":
        command = tool_input.get("command")
        if isinstance(command, str) and (_COMMAND.search(command) or "spend.sqlite" in command
                                         or "install/spend" in command):
            return _deny("the agent may not unlock or reinstall the spend gate, or touch its ledger or installed "
                         "files; Brandon does that in his own terminal")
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
    if path in protected and _settings_edit(str(tool), path, tool_input):
        return _deny(f"this edit would change the spend hooks in {path}; only Brandon changes them")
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
