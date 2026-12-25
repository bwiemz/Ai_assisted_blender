# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""
Landmarks and ruins in the connected Blender (``agent.landmarks``).
"""

__all__ = (
    "register",
)

from typing import Any, Literal, cast

from mcp.server.fastmcp import FastMCP  # pylint: disable=import-error,no-name-in-module
from mcp.types import ToolAnnotations  # pylint: disable=import-error,no-name-in-module

from blmcp.tools_helpers.agent_call import call_agent

_Kind = Literal["WATCHTOWER", "CASTLE", "TEMPLE", "CHAPEL", "STONE_CIRCLE", "AQUEDUCT", "OBELISK", "LIGHTHOUSE",
                "WINDMILL", "TORII",
                "PAGODA", "GATE", "PYRAMID"]


def _as_dict(made: object) -> dict[str, Any]:
    if not isinstance(made, dict):
        raise TypeError(f"expected a dict from Blender, got {type(made).__name__}")
    return cast("dict[str, Any]", made)


def register(mcp: FastMCP) -> None:
    @mcp.tool(annotations=ToolAnnotations(title="Agent: Landmark", destructiveHint=False))
    def agent_landmark(
        kind: _Kind,
        at: tuple[float, float] | None = None,
        turn: float | None = None,
        size: float = 1.0,
        ruin: float = 0.0,
        overgrown: float = 0.0,
        seed: int = 0,
        only_sites: int | None = None,
        landscape: str | None = None,
        name: str | None = None,
    ) -> dict[str, Any]:
        """
        Put a landmark into a landscape: something to see from afar and find one's way by. The ground is levelled for it,
        in a layer of its own, and the plants in its way go. Without a landscape, make one with ``agent_create``
        (``LANDMARK``), which also changes the settings of one that stands.

        ``at``: metres from the land's middle; by default where it stands best: on a height, by the water, in the open or
        at a road, as its kind does, where most of the land sees it, away from other landmarks. ``only_sites``: only tell
        the best so many places. ``turn``: which way its front looks, degrees (0: -Y, 90: +X; by default to the nearest
        road or house). ``size``: times its own. ``ruin``, 0 to 1: how much has come down; ``overgrown``, 0 to 1: ivy and
        plants on it. ``landscape``: which, if there are several.

        Returns the object, where it is and how much of the land has it ``seen`` (0 to 1), or the ``sites``.
        """
        return _as_dict(call_agent("landmark", {
            "kind": kind, "at": None if at is None else list(at), "turn": turn, "size": size, "ruin": ruin,
                                                "overgrown": overgrown,
            "seed": seed, "only_sites": only_sites, "landscape": landscape, "name": name}))

    @mcp.tool(annotations=ToolAnnotations(title="Agent: Ruin", destructiveHint=False))
    def agent_ruin(
        object_name: str,
        amount: float = 0.5,
        overgrown: float = 0.4,
        seed: int | None = None,
        force: bool = False,
    ) -> dict[str, Any]:
        """
        Let a building fall into ruin: a house of a town or a village, one of ``agent_create``, a landmark, or any mesh made
        of closed solids (join one of several objects first). The roof goes first, then the walls in courses of stone; the
        stones lie where they fell, and ivy, grass and bushes grow over it.

        ``amount``: 0.2 has holes in its roof, 0.5 is walls and rubble, 1 little more than its plan. ``overgrown``: 0 to 1.
        The whole building is kept: another amount starts from it again, and 0 for both brings it back. ``seed``: another
        ruin (not for what ``agent_create`` made: it falls by its own). One that was edited by hand since it was made is
        refused unless ``force``, which loses the edits: ask first.

        Returns the object and what lies ``about`` it, its children.
        """
        return _as_dict(call_agent("ruin", {"object_name": object_name, "amount": amount, "overgrown": overgrown,
                                            "seed": seed,
                                            "force": force}))
