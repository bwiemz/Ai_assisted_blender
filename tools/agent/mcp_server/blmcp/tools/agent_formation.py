# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""
Rock formations in the landscapes of the connected Blender (``agent.geology``).
"""

__all__ = (
    "register",
)

from typing import Any, Literal, cast

from mcp.server.fastmcp import FastMCP  # pylint: disable=import-error,no-name-in-module
from mcp.types import ToolAnnotations  # pylint: disable=import-error,no-name-in-module

from blmcp.tools_helpers.agent_call import call_agent

_Kind = Literal["ARCH", "HOODOOS", "BUTTE", "MESA", "PINNACLES", "COLUMNS", "STACK", "TOR", "HOGBACK", "MUSHROOM_ROCK"]
_Stone = Literal["SANDSTONE", "YELLOW_SANDSTONE", "LIMESTONE", "CHALK", "BASALT", "GRANITE", "SLATE", "LAND"]


def register(mcp: FastMCP) -> None:
    @mcp.tool(annotations=ToolAnnotations(title="Agent: Rock Formations", destructiveHint=False))
    def agent_formation(
        kind: _Kind | None = None,
        count: int = 6,
        kinds: list[_Kind] | None = None,
        at: tuple[float, float] | None = None,
        turn: float | None = None,
        size: float = 1.0,
        stone: _Stone | None = None,
        weathered: float = 0.5,
        grown: float | None = None,
        seed: int = 0,
        only_sites: int | None = None,
        settle: str | None = None,
        landscape: str | None = None,
        name: str | None = None,
    ) -> dict[str, Any]:
        """
        Rock formations in a landscape: a natural ARCH, HOODOOS, a BUTTE or MESA, limestone PINNACLES, basalt COLUMNS, a sea
        STACK, a TOR, tilted beds (HOGBACK), a MUSHROOM_ROCK. The ground is not changed: the rock comes out of it, and the
        plants in its way go. Without a landscape, make one with ``agent_create`` (``FORMATION``), which also changes the
        settings of one that stands.

        Without ``kind``: ``count`` of what the climate, the shape of the land and its sea would have made (or of ``kinds``),
        where they would be found. With ``kind``: one, ``at`` a place (metres from the land's middle) or by default the best;
        ``only_sites`` only tells so many of the best places. ``turn``: which way its front looks, degrees (0: -Y, 90: +X).
        ``size``: times its own (arches and hoodoos are some 11 m tall, buttes 45 m). ``stone``: by default the land's own
        rock. ``weathered`` and ``grown`` (plants on its ledges; by default as the climate has it): 0 to 1. ``settle``: the
        name of a formation that was moved, or whose ground changed, to fit to the ground again. ``landscape``: which, if
        there are several.

        Returns the object, where it is, its height and faces and how many plants were ``cleared``, or a list of these as
        ``formations``, or the ``sites``.
        """
        made = call_agent("formation", {
            "kind": kind, "at": None if at is None else list(at), "turn": turn, "size": size, "stone": stone,
            "weathered": weathered, "grown": grown, "seed": seed, "count": count, "kinds": kinds, "only_sites": only_sites,
            "settle": settle, "landscape": landscape, "name": name})
        if not isinstance(made, dict):
            raise TypeError(f"expected a dict from Blender, got {type(made).__name__}")
        return cast("dict[str, Any]", made)
