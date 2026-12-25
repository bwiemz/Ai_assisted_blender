# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
What an agent ran in this Blender since it started: the bridge notes every request that worked, so
``agent.recipes`` can keep some of them without the agent sending its code again.
"""

from __future__ import annotations

__all__ = ("MAKERS", "Step", "record", "steps")

import ast
from collections import deque
from dataclasses import dataclass

#: The bridge's own functions (``agent._mcp``) that make or change something; the rest only look.
MAKERS = frozenset({"animal", "break_thing", "build_node_tree", "create", "find_space", "furnish", "generate_load",
                    "landscape_build", "landscape_cave", "landscape_change", "landscape_extend", "landscape_layer",
                    "landscape_lock", "landscape_path", "landscape_regenerate", "landscape_survey", "recipe_make",
                    "town_district"})
#: How much is kept: this many requests, and this much code.
_MOST_STEPS, _MOST_CODE = 300, 4_000_000
#: How the MCP server's ``call_agent`` writes a call.
_CALL = "import agent._mcp as _agent_mcp\n"


@dataclass(frozen=True)
class Step:
    """One request that worked."""

    number: int
    code: str
    seconds: float

    @property
    def title(self) -> str:
        """The line that says most about it: its first comment, else its first line that does something."""
        lines = [line.strip() for line in self.code.splitlines() if line.strip()]
        said = next((line.lstrip("# ") for line in lines[:10] if line.startswith("#") and line.strip("# ")), None)
        done = next((line for line in lines if not line.startswith(("import ", "from ", "#", '"""', "'''"))), "")
        return (said or done)[:90]


_kept: deque[Step] = deque()
_last = 0


def _call(code: str) -> str | None:
    """A call of one of the bridge's functions, written as a person would; None for one that only looks."""
    try:
        done = ast.parse(code).body[1]
    except (IndexError, SyntaxError, ValueError):
        return None
    if not isinstance(done, ast.Assign) or not isinstance(done.value, ast.Dict) or not done.value.values:
        return None
    call = done.value.values[0]
    if not isinstance(call, ast.Call) or not isinstance(call.func, ast.Attribute) or call.func.attr not in MAKERS:
        return None
    given = call.keywords[0].value if call.keywords else ast.Dict([], [])
    if not isinstance(given, ast.Dict):
        return None
    if any(call.func.attr == name and f"'{key}': True" not in ast.unparse(given)
           for name, key in (("find_space", "place"), ("landscape_survey", "fix"))):
        return None
    said = ", ".join(f"{ast.literal_eval(key)}={ast.unparse(value)}" for key, value in zip(given.keys, given.values, strict=True)
                     if key is not None)
    return f"from agent import _mcp\n\nresult = _mcp.{call.func.attr}({said})\n"


def record(code: str, seconds: float) -> None:
    """Note a request that worked, unless it only looked."""
    global _last
    if code.startswith(_CALL):
        written = _call(code)
        if written is None:
            return
        code = written
    if not code.strip() or len(code) > _MOST_CODE:
        return
    _last += 1
    _kept.append(Step(_last, code if code.endswith("\n") else code + "\n", round(seconds, 3)))
    while len(_kept) > _MOST_STEPS or sum(len(step.code) for step in _kept) > _MOST_CODE:
        _ = _kept.popleft()


def steps() -> list[Step]:
    """The requests kept, oldest first."""
    return list(_kept)
