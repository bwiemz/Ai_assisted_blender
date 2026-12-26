# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""
Keep a level in Unreal, Godot or Unity the same as the scene in the connected Blender (``agent.export.sync``).
"""

__all__ = (
    "register",
)

from typing import Any, Literal, cast

from mcp.server.fastmcp import FastMCP  # pylint: disable=import-error,no-name-in-module
from mcp.types import ToolAnnotations  # pylint: disable=import-error,no-name-in-module

from blmcp.tools_helpers.agent_call import call_agent


def register(mcp: FastMCP) -> None:
    @mcp.tool(annotations=ToolAnnotations(title="Agent: Send to Game Engine", destructiveHint=False))
    def agent_sync(
        action: Literal["SEND", "PREVIEW", "STATUS"] = "SEND",
        engine: Literal["UNREAL", "GODOT", "UNITY"] | None = None,
        folder: str | None = None,
        name: str | None = None,
        collection: str | None = None,
        terrain: Literal["LANDSCAPE", "MESH"] | None = None,
        solid: bool | None = None,
        cell_size: float | None = None,
        options: dict[str, dict[str, Any]] | None = None,
        overwrite: bool = False,
        detail: Literal["LOW", "NORMAL", "HIGH", "NONE"] | None = None,
        patience: float = 60.0,
    ) -> dict[str, Any]:
        """
        Keep a level in Unreal, Godot or Unity the same as the scene: writes only what changed since the last time, for
        the engine to take up while it is open. For a whole scene that is still being worked on; a single finished
        asset is better exported by itself (``agent.export.export_asset``).

        ``action``: SEND writes; PREVIEW only says what SEND would; STATUS says what was sent and what the engine last
        made of it (``answer``: its ``problems``, and what Unreal ``kept`` because someone changed it there).

        ``engine``: UNREAL the first time by default. ``folder``: for GODOT and UNITY the project's folder, for UNREAL
        any; "//" at its start is beside the .blend file. ``name``: what the level is called in the engine.
        ``collection``: only what is in it; "" is all that is seen. ``terrain``: what a landscape's ground becomes in
        Unreal. ``solid``: whether one can bump into the models in Godot and Unity (by default yes). ``cell_size``:
        metres. ``options``: how to export one thing, by the name of its mesh, object or armature, as ``export_asset``
        takes it. ``overwrite``: also write the materials somebody changed in Godot (``kept``). ``detail``: how finely
        materials that only Blender can draw (wood grain, noise, wear) are drawn onto pictures for Godot and Unity;
        NONE gives them one colour. What is left out stays as it was the last time.

        Drawing takes seconds for each model, once: ``patience`` is the most to spend on it in this call. While
        ``waiting`` is not empty, SEND again; what waits looks as it did, or has one colour, until then.

        Tell the person what ``next`` says (what to do in the engine the first time; for Unreal its ``command``, which
        with " watch" after it takes every later SEND by itself), what ``failed`` and what is ``approximate``
        (materials the engine gets in one colour, as their nodes are only drawn by Blender: in Unreal bake those that
        matter).
        """
        given: dict[str, Any] = {
            "engine": engine, "folder": folder, "name": name, "collection": collection, "terrain": terrain,
            "solid": solid, "cell_size": cell_size, "options": options, "overwrite": overwrite or None,
            "detail": detail, "patience": patience if action == "SEND" else None}
        return cast("dict[str, Any]", call_agent("sync", {
            "action": action, "options": {key: value for key, value in given.items() if value is not None}}))
