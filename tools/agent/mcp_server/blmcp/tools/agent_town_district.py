# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""
The districts of a town in the connected Blender: list them, make one anew, lock one (``agent.city.renew``).
"""

__all__ = (
    "register",
)

from typing import Any, Literal, cast

from mcp.server.fastmcp import FastMCP  # pylint: disable=import-error,no-name-in-module
from mcp.types import ToolAnnotations  # pylint: disable=import-error,no-name-in-module

from blmcp.tools_helpers.agent_call import call_agent

_District = Literal["MARKET", "CIVIC", "SHOPS", "TOWERS", "HOMES", "VILLAS", "PARK", "WORKS", "FARMS"]
_Style = Literal["VICTORIAN", "MODERN", "EAST_ASIAN", "GOTHIC", "INDUSTRIAL", "COTTAGE", "MIXED"]


def register(mcp: FastMCP) -> None:
    @mcp.tool(annotations=ToolAnnotations(title="Agent: Town District", destructiveHint=True))
    def agent_town_district(
        town: str | None = None,
        district: str | None = None,
        kind: _District | None = None,
        style: _Style | None = None,
        floors: tuple[int, int] | None = None,
        seed: int | None = None,
        lock: bool | None = None,
        force: bool = False,
    ) -> dict[str, Any]:
        """
        One part of a town made anew while all the rest stays as it is, with what the user changed in it by hand.
        For a town made with districts: ``agent_create`` kind TOWN with ``districts``: MARKET_TOWN, VILLAGE, CITY or
        FACTORY_TOWN.

        With no ``district``: lists them, each with its name, kind, middle, area, houses and whether it is locked.
        ``district`` alone: another of the same kind. ``kind``: another kind of place on the same land (the district is
        called by it then). ``style``, ``floors`` (fewest, most), ``seed``: other houses. ``lock``: True keeps it from
        being made anew, False lets it again; nothing is made then. A locked one is refused unless ``force``: ask the
        user first. What was changed by hand inside the district is lost.

        ``town``: its ground's name, or anything in it; needed only when there are several towns.

        Returns ``districts``, and ``made``: the one made anew, or None.
        """
        return cast("dict[str, Any]", call_agent("town_district", {"town": town, "district": district, "options": {
            "kind": kind, "style": style, "floors": None if floors is None else list(floors), "seed": seed, "force": force},
            "lock": lock}))
