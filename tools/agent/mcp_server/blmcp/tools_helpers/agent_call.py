# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""
Call a function of ``agent._mcp`` inside the connected BlenderAgent build.

Arguments travel as a Python literal (``repr`` of JSON values), so strings from the client
are always quoted data, never code.
"""

__all__ = (
    "AgentToolError",
    "call_agent",
)

import math
import re
from collections.abc import Mapping, Sequence
from typing import cast

from blmcp.tools_helpers.connection import send_code

# Only these functions of `agent._mcp` may be called.
_FUNCTIONS: frozenset[str] = frozenset((
    "animal",
    "api_reference",
    "break_export",
    "break_thing",
    "build_node_tree",
    "checkpoint",
    "checkup",
    "composition",
    "contact",
    "create",
    "critique_packet",
    "critique_submit",
    "diagnostic_sheet",
    "encoder_panels",
    "film_strip",
    "find_space",
    "furnish",
    "generate_cancel",
    "generate_load",
    "generate_start",
    "generate_status",
    "formation",
    "hand_do",
    "hand_film",
    "hand_guide",
    "hand_look",
    "hand_undo",
    "image_framing",
    "landmark",
    "landscape_build",
    "landscape_cave",
    "landscape_change",
    "landscape_extend",
    "landscape_layer",
    "landscape_lock",
    "landscape_path",
    "landscape_regenerate",
    "landscape_survey",
    "landscape_walk",
    "library_search",
    "light",
    "look",
    "loop_abandon",
    "loop_begin",
    "loop_decide",
    "loop_rebase",
    "loop_step",
    "loop_take_regeneration",
    "material",
    "memory",
    "mesh_health",
    "node_schema",
    "pairwise_packet",
    "pairwise_resolve",
    "people",
    "play",
    "pointed_at",
    "qa_sheet",
    "recipe_make",
    "recipe_save",
    "recipes",
    "reference_match",
    "render",
    "rna_schema",
    "ruin",
    "scene_map",
    "shots",
    "snapshot",
    "style_check",
    "styles",
    "sync",
    "take_shot",
    "talk",
    "toon_snapshot",
    "town_district",
    "video_motion_cancel",
    "video_motion_load",
    "video_motion_start",
    "video_motion_status",
    "walk",
    "weather",
))

_JSON_SCALARS = (str, int, float, bool, type(None))

# The last line of a Python traceback: "module.ErrorType: message".
_EXCEPTION_LINE = re.compile(r"^[A-Za-z_][\w.]*(?:Error|Exception|Warning|Interrupt): .*$")


class AgentToolError(RuntimeError):
    """An error raised in Blender by an agent tool, reduced to its message."""


def _check_json(value: object, path: str) -> None:
    if isinstance(value, float) and not math.isfinite(value):
        # repr() would give `nan` / `inf`, which are not Python literals.
        raise TypeError(f"{path:s}: {value!r} is not a finite number")
    if isinstance(value, _JSON_SCALARS):
        return
    if isinstance(value, (list, tuple)):
        for i, item in enumerate(cast("Sequence[object]", value)):
            _check_json(item, f"{path:s}[{i:d}]")
        return
    if isinstance(value, dict):
        for key, item in cast("Mapping[object, object]", value).items():
            if not isinstance(key, str):
                raise TypeError(f"{path:s}: keys must be strings, not {key!r}")
            _check_json(item, f"{path:s}.{key:s}")
        return
    raise TypeError(f"{path:s}: unsupported value of type {type(value).__name__:s}")


def _error_message(message: str) -> str:
    lines = [line for line in message.strip().splitlines() if line.strip()]
    if lines and _EXCEPTION_LINE.match(lines[-1]):
        # "agent.schema.SchemaError: ..." -> "SchemaError: ..."
        kind, _, text = lines[-1].partition(": ")
        return "{:s}: {:s}".format(kind.rsplit(".", 1)[-1], text)
    return message[-4000:]


def call_agent(function: str, kwargs: dict[str, object]) -> object:
    """
    Run ``agent._mcp.<function>(**kwargs)`` in Blender and return its value.

    :raises AgentToolError: With the Blender exception's message when the call fails there.
    :raises ConnectionError: When Blender is not reachable.
    """
    if function not in _FUNCTIONS:
        raise ValueError(f"unknown agent function {function!r}")
    _check_json(kwargs, "arguments")
    code = (
        "import agent._mcp as _agent_mcp\n"
        f"result = {{'value': _agent_mcp.{function:s}(**{kwargs!r})}}\n"
    )
    response = send_code(code, strict_json=True)
    if response.get("status") != "ok":
        raise AgentToolError(_error_message(str(response.get("message", "unknown error"))))
    result = response.get("result")
    if not isinstance(result, dict) or "value" not in result:
        raise AgentToolError(f"malformed response from Blender: {result!r}"[:500])
    value = cast("dict[str, object]", result)["value"]
    notice = response.get("notice")
    if notice is not None and isinstance(value, dict):
        # A bridge was just started for this call: say so where the caller looks.
        value = {**cast("dict[str, object]", value), "notice": notice}
    return value
