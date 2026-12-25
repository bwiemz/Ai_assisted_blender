# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""
Keep a level in Unreal the same as the scene in the connected Blender (``agent.export.sync``).
"""

__all__ = (
    "register",
)

from typing import Any, Literal, cast

from mcp.server.fastmcp import FastMCP  # pylint: disable=import-error,no-name-in-module
from mcp.types import ToolAnnotations  # pylint: disable=import-error,no-name-in-module

from blmcp.tools_helpers.agent_call import call_agent


def register(mcp: FastMCP) -> None:
    @mcp.tool(annotations=ToolAnnotations(title="Agent: Send to Unreal", destructiveHint=False))
    def agent_sync(
        action: Literal["SEND", "PREVIEW", "STATUS"] = "SEND",
        folder: str | None = None,
        name: str | None = None,
        collection: str | None = None,
        terrain: Literal["LANDSCAPE", "MESH"] | None = None,
        cell_size: float | None = None,
        options: dict[str, dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """
        Keep a level in Unreal the same as the scene: writes only what changed since the last time to a folder, with a
        script that brings the open level up to date. For a whole scene that is still being worked on; a single
        finished asset is better exported by itself (``agent.export.export_asset``).

        ``action``: SEND writes; PREVIEW only says what SEND would; STATUS says what the folder holds and what Unreal
        last made of it (``unreal``: its ``problems``, and what it ``kept`` because someone changed it there).

        ``folder``: "//" at its start is beside the .blend file. ``name``: what the level is called in Unreal.
        ``collection``: only what is in it; "" is all that is seen. ``terrain``: what a landscape's ground becomes.
        ``cell_size``: metres. ``options``: how to export one thing, by the name of its mesh, object or armature, as
        ``export_asset`` takes it. What is left out stays as it was the last time.

        The person runs the answer's ``command`` in Unreal's Output Log with the level open; with " watch" after it,
        Unreal takes every later SEND by itself. Tell them that the first time, and what ``failed`` and what is
        ``approximate`` (materials whose nodes only Blender draws: Unreal gets one colour; bake those that matter).
        """
        given: dict[str, Any] = {"folder": folder, "name": name, "collection": collection, "terrain": terrain,
                                 "cell_size": cell_size, "options": options}
        return cast("dict[str, Any]", call_agent("sync", {
            "action": action, "options": {key: value for key, value in given.items() if value is not None}}))
