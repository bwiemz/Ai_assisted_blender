#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
Claude Code's PreToolUse hook on ``mcp__meshy__*`` and ``mcp__tripo__*``: the paid-call gate.

Reads the hook's JSON from stdin. A call the spend ledger allows gets no decision, so Claude
Code's own permission flow runs as before; any other call is denied with the reason, and so is
every fault (bad input, a corrupt ledger, a missing or broken ``ledger.py``, an exception): the
gate fails closed. The ledger is imported inside that guard, never at the top of this file, since
a crash (exit 1) is a non-blocking error to Claude Code. The settings entry adds
``"onFailure": "block"`` for the faults this file cannot catch (no Python, no file, a timeout).
"""

from __future__ import annotations

import json
import sys
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    import ledger  # pyright: ignore[reportImplicitRelativeImport] (Claude Code runs this file beside ledger.py)

__all__ = ("decide", "deny", "main")


def deny(reason: str) -> dict[str, Any]:
    """The hook output that stops a tool call, with ``reason`` shown to the agent."""
    return {"hookSpecificOutput": {"hookEventName": "PreToolUse", "permissionDecision": "deny",
                                   "permissionDecisionReason": f"BlenderAgent spend gate: {reason}"}}


def _real_ledger() -> ledger.Ledger:
    """The ledger in its default place, imported here so that an import fault denies the call."""
    import ledger  # pyright: ignore[reportImplicitRelativeImport] (see the module docstring)

    return ledger.Ledger()


def decide(payload: object, *, book: ledger.Ledger | None = None) -> dict[str, Any] | None:
    """
    The hook's answer to one PreToolUse event.

    :param payload: The event (``tool_name``, ``tool_input``, …).
    :param book: The ledger to ask; default the real one.
    :returns: A deny, or None to let the call through to the normal permission flow.
    """
    try:
        if not isinstance(payload, Mapping):
            return deny("the hook received no tool call")
        event = cast("Mapping[str, Any]", payload)
        name, tool_input = event.get("tool_name"), event.get("tool_input", {})
        if not isinstance(name, str) or not isinstance(tool_input, Mapping):
            return deny("the hook received no tool name or input")
        decision = (_real_ledger() if book is None else book).consume(name, cast("Mapping[str, Any]", tool_input))
    except Exception as error:  # noqa: BLE001 (fail closed: any fault denies the paid call)
        return deny(f"the spend ledger failed ({type(error).__name__}: {error}), so the call is denied")
    return None if decision.allow else deny(decision.reason)


def main() -> int:
    """Read the event from stdin, print a deny when there is one; always exit 0."""
    try:
        payload: object = json.load(sys.stdin)
    except Exception as error:  # noqa: BLE001 (fail closed on any unreadable event)
        out: dict[str, Any] | None = deny(f"unreadable hook input ({type(error).__name__})")
    else:
        out = decide(payload)
    if out is not None:
        print(json.dumps(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
