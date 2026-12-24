# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-3.0-or-later

# pylint: disable=C0114  # See tool doc-string.

__all__ = (
    "register",
)

from blmcp.tools_helpers.blender_cli import run_blender_cli, synced_blend_for_cli
from blmcp.tools_helpers.connection import send_code
from mcp.server.fastmcp import FastMCP  # pylint: disable=import-error,no-name-in-module
from mcp.types import ToolAnnotations  # pylint: disable=import-error,no-name-in-module


def register(mcp: FastMCP) -> None:
    @mcp.tool(
        annotations=ToolAnnotations(
            title="Execute Python Code",
            destructiveHint=True,
        )
    )
    def execute_blender_code(code: str, checkpoint: bool = False) -> dict[str, object]:
        """
        Execute Python code in the connected Blender instance.

        The code runs in Blender's Python environment with full access to ``bpy`` and the
        ``agent`` toolkit (see ``agent_api_reference``).
        To return data, assign a JSON-serialisable dict to a variable named ``result``.
        Deferred completion via ``check_is_finished`` is only supported by the
        interactive addon server, and is rejected in background mode.

        With ``checkpoint`` true the whole file is snapshotted first and, if the code raises,
        restored: the response then has ``rolled_back`` true and the file is exactly as it
        was. Use it for multi-step edits that must not be left half done. When the code
        succeeds, the response has ``changes`` instead: the data-blocks it added, removed and
        changed (see ``agent_checkpoint`` diff; at most 50 entries).

        Every ``bpy.ops`` call is recorded. When any ran, the response has
        ``operators_total`` (all calls) and ``operators``: the calls that did not just finish
        or that made reports, as ``{"op", "result": ["CANCELLED"] or "ERROR", "reports":
        [{"type": "WARNING", "message"}], "seconds"}`` (at most 50). ``warnings`` names each
        operator that returned CANCELLED without a reason: usually the wrong mode, active
        object or selection.
        """
        # Not strict: LLM-generated code may return non-JSON-serializable values
        # (e.g. Blender objects). Use `repr` as a fallback instead of erroring.
        return send_code(code, strict_json=False, checkpoint=checkpoint)

    @mcp.tool(
        annotations=ToolAnnotations(
            title="Execute Python Code for Command-Line",
            destructiveHint=True,
        )
    )
    def execute_blender_code_for_cli(blend_file: str, code: str) -> dict[str, object]:
        """
        Execute Python code in a background Blender process.

        Opens *blend_file* with ``blender --background`` and runs *code*.
        Assign a dict to ``result`` to return data.
        """
        # LLM-generated code may return non-JSON-serializable values
        # (e.g. Blender objects), handled by `run_blender_cli` via `default=repr`.
        with synced_blend_for_cli(blend_file) as synced_path:
            value = run_blender_cli(synced_path, code)
            assert isinstance(value, dict), "Expected dict from `run_blender_cli`, got {!r}".format(type(value))
            return value
