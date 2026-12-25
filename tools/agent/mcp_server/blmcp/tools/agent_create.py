# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""
Things to make and change in the connected Blender (``agent.create``): what its Create panel makes.
"""

__all__ = (
    "register",
)

from typing import Any, Literal, cast

from mcp.server.fastmcp import FastMCP  # pylint: disable=import-error,no-name-in-module
from mcp.types import ToolAnnotations  # pylint: disable=import-error,no-name-in-module

from blmcp.tools_helpers.agent_call import call_agent

_Kind = Literal["TOWN", "BUILDING", "MODULAR_BUILDING", "BUILDING_KIT", "LANDMARK", "ROOF", "STAIRS", "ARCH", "TREE", "ROCK",
                "FORMATION", "RAILING", "BRIDGE", "TRACK", "TUBE", "CHARACTER", "ANIMAL", "HAIR", "GARMENT", "ROOM", "HOME",
                "FURNITURE"]


def register(mcp: FastMCP) -> None:
    @mcp.tool(annotations=ToolAnnotations(title="Agent: Create", destructiveHint=False))
    def agent_create(
        kind: _Kind | None = None,
        settings: dict[str, Any] | None = None,
        at: tuple[float, float, float] | None = None,
        on: str | None = None,
        name: str | None = None,
        object_name: str | None = None,
        force: bool = False,
    ) -> dict[str, Any]:
        """
        Make a finished thing from a few settings, or change one made this way: a town with streets,
        houses, trees and lamps, alike throughout or with ``districts`` (a market, shops, homes, works, fields:
        ``agent_town_district`` then makes one of them anew); a building, one of wall pieces it shares with others
        (MODULAR_BUILDING, and BUILDING_KIT for the pieces alone), roof, stairs, arch, tree or plant, rock; a rock FORMATION
        (natural arch, hoodoos, basalt columns, sea stack ...); a LANDMARK (castle, temple, lighthouse ...); a railing,
        bridge, railway or pipe along a curve; a furnished ROOM (kitchen, tavern, bedroom ...), a whole HOME of them, or
        one piece of FURNITURE; a rigged character, and hair and clothes for it; a rigged animal (``agent_animal`` does more).
        The user has the same things, with the same settings, in the Create panel: either of you
        can change what the other made.

        A TOWN's or building's ``style`` can be a whole place's (``agent_styles``): the settings you do
        not give then follow it, as how the streets run and which trees stand there.

        With nothing given: every kind's settings, with defaults, ranges and choices. ``kind``: make
        one, with ``settings`` (setting -> value; the rest keep their defaults), ``at`` (x, y, z;
        default the 3D cursor), ``name`` and ``on``: the curve that RAILING, BRIDGE, TRACK and TUBE
        follow (without one a curve to bend is made), or the character HAIR and GARMENT go on.

        ``object_name``: change that thing instead, giving only the settings that differ (none: make
        it again, along its edited curve). It keeps its name, place, modifiers and your materials. One
        whose mesh was edited by hand is refused unless ``force``, which loses the edits: ask
        first. A CHARACTER keeps its settings; change it with ``agent.hero``: ``proportions`` (2 to 10 heads tall,
        longer legs), ``sliders``, ``marks`` (points marked on drawings) and ``looks``. An ANIMAL by ``agent_animal``.

        Returns the object's name, its settings, what it is on and the seconds it took: under one for
        most, a few for a TOWN, CHARACTER or GARMENT.
        """
        made = call_agent("create", {"kind": kind, "object_name": object_name, "settings": settings,
                                     "at": None if at is None else list(at), "on": on, "name": name, "force": force})
        if not isinstance(made, dict):
            raise TypeError(f"expected a dict from Blender, got {type(made).__name__}")
        return cast("dict[str, Any]", made)
