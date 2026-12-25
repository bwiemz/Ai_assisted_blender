# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""
Look over the models in the connected Blender and mend what is wrong with them (``agent.checkup``).
"""

__all__ = (
    "register",
)

from typing import Any, Literal, cast

from mcp.server.fastmcp import FastMCP  # pylint: disable=import-error,no-name-in-module
from mcp.types import ToolAnnotations  # pylint: disable=import-error,no-name-in-module

from blmcp.tools_helpers.agent_call import call_agent


def register(mcp: FastMCP) -> None:
    @mcp.tool(annotations=ToolAnnotations(title="Agent: Check and Fix", destructiveHint=False))
    def agent_checkup(
        objects: list[str] | None = None,
        use: Literal["RENDER", "GAME", "PRINT"] = "RENDER",
        fix: str | list[str] | None = None,
        ignore: list[str] | None = None,
        budget: int | None = None,
        engine: Literal["UE5", "UNITY", "GODOT"] = "UE5",
        least_wall: float = 0.8,
    ) -> dict[str, Any]:
        """
        Everything that is wrong with the models, in plain words, worst first, and mend it: holes, faces inside out
        or there twice, loose points, unjoined seams, smeared shading, missing pictures and UVs, scale, size in the
        wrong unit, floating and flickering objects, copies in the same place, too many triangles. Call it when models
        were imported, before a model is called finished, or when the user says that something looks wrong.

        ``objects``: names; by default all that is seen, and whether there is a camera and light. ``use``: what it is
        for. GAME adds what ``engine``'s importer has trouble with and a ``budget`` of triangles per object; PRINT
        whether it is one closed solid, with walls of ``least_wall`` millimetres or more.

        ``fix``: "SAFE" mends all whose fix takes nothing away that could have been meant; a code such as "NGONS" all
        of its kind; ids from an earlier answer only those. Without it nothing is changed. What has an empty ``fix``
        needs work by hand. Look at the others before you fix them: a gap, a small part or a floating object may be
        meant. ``ignore``: ids that are, left out from now on.

        The answer has ``findings`` by kind, with the ``ids`` of each (``CODE:object``), and after a fix what was
        ``fixed`` and why the rest ``failed``.
        """
        options: dict[str, Any] = {"objects": objects, "use": use, "budget": budget, "engine": engine,
                                   "least_wall": least_wall}
        return cast("dict[str, Any]", call_agent("checkup", {
            "which": fix, "ignore": ignore or [],
            "options": {key: value for key, value in options.items() if value is not None}}))
