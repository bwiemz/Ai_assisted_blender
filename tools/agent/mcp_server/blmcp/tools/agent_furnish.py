# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""
Furnish the rooms of a floor plan in the connected Blender (``agent.interior``).
"""

__all__ = (
    "register",
)

from typing import Any, Literal, cast

from mcp.server.fastmcp import FastMCP  # pylint: disable=import-error,no-name-in-module
from mcp.types import ToolAnnotations  # pylint: disable=import-error,no-name-in-module

from blmcp.tools_helpers.agent_call import call_agent


_Room = Literal["LIVING_ROOM", "KITCHEN", "DINING_ROOM", "BEDROOM", "BATHROOM", "STUDY", "LIBRARY", "HALL", "TAVERN",
                "SHOP", "CLASSROOM", ""]


def register(mcp: FastMCP) -> None:
    @mcp.tool(annotations=ToolAnnotations(title="Agent: Furnish", destructiveHint=False))
    def agent_furnish(
        plan: str,
        kinds: list[_Room] | None = None,
        style: Literal["MODERN", "CLASSIC", "RUSTIC", "INDUSTRIAL"] = "MODERN",
        things: float = 1.0,
        lamps: bool = True,
        seed: int = 0,
    ) -> dict[str, Any]:
        """
        Put furniture and lamps in the rooms of a floor plan that ``agent.building.floor_plan`` made, its walls staying
        as they are and its doors kept clear. For a room or a home with walls of its own use ``agent_create`` with
        ROOM or HOME; for one table or chair, FURNITURE.

        ``plan``: the plan's object. ``kinds``: what each of its rooms is, in the plan's order, "" for one left empty;
        left out, their sizes decide. ``things``: how much stands about, 0 to 2. ``seed``: another gives other furniture.

        Returns the collection made, what each room is and how many of each thing there are.
        """
        return cast("dict[str, Any]", call_agent("furnish", {"plan": plan, "options": {
            "kinds": kinds, "style": style, "things": things, "lamps": lamps, "seed": seed}}))
