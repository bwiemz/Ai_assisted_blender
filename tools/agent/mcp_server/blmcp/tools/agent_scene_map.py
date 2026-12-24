# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""
Where everything is in the connected Blender's scene, and where there is room (``agent.scenemap``).
"""

__all__ = (
    "register",
)

import base64
import json
from typing import Any, cast

from mcp.server.fastmcp import FastMCP, Image  # pylint: disable=import-error,no-name-in-module
from mcp.types import ToolAnnotations  # pylint: disable=import-error,no-name-in-module

from blmcp.tools_helpers.agent_call import call_agent


def register(mcp: FastMCP) -> None:
    @mcp.tool(annotations=ToolAnnotations(title="Agent: Scene Map", readOnlyHint=True), structured_output=False)
    def agent_scene_map(
        near: str | list[float] | None = None,
        reach: float | None = None,
        ground: float | None = None,
        cut: float | None = None,
        most: int = 40,
        size: int = 1000,
        picture: bool = True,
    ) -> list[Image | str]:
        """
        What is where in the scene and what is free, in one answer: a numbered plan from above, and
        the numbers. Use it before placing or moving things, instead of asking object by object.

        The plan: x to the right, y up, metres along the sides, cut open under a ceiling; numbers are the items'
        ``n``, blue is free floor, blue frames the largest free places, an orange wedge the camera.

        Then JSON. ``items``, largest first: ``at`` is the middle of the base, ``size`` along its own axes
        (``turned`` degrees about Z), ``on`` what it stands on, or ``above`` what with which ``gap`` (it floats,
        unless it ``hangs_from`` something); ``near``: neighbours, the gap in metres and the way to them. Alike
        ones are one entry with ``count``, ``names`` and ``others_at``. ``floors``: everything that can be stood on
        (floors, table tops, shelves) with height ``z``, ``area``, ``free`` area and ``places``: free rectangles with the
        free ``height`` above (null: open sky). ``camera``, ``lights``, ``notes``.

        ``near`` (an object's name or a point) and ``reach`` (metres) look at a part, closer up: do this for a table
        or a shelf. ``cut``: show the plan below this height (another storey). ``ground``: the height of a ground that
        is not modelled. To find where something fits, use ``agent_find_space``.
        """
        options = {"near": near, "reach": reach, "ground": ground, "cut": cut, "most": most, "size": size, "picture": picture}
        found = call_agent("scene_map", {"options": {key: value for key, value in options.items() if value is not None}})
        if not isinstance(found, dict):
            raise TypeError(f"expected a dict from Blender, got {type(found).__name__}")
        seen = cast("dict[str, Any]", found)
        png = seen.pop("png_base64", None)
        text = json.dumps(seen, ensure_ascii=False)
        return [text] if png is None else [Image(data=base64.b64decode(str(png)), format="png"), text]

    @mcp.tool(annotations=ToolAnnotations(title="Agent: Find Space", destructiveHint=False))
    def agent_find_space(
        object: str | None = None,  # pylint: disable=redefined-builtin
        size: tuple[float, float, float] | None = None,
        on: str | None = None,
        near: str | list[float] | None = None,
        reach: float | None = None,
        against: str | None = None,
        facing: str | list[float] | None = None,
        front: float = 0.0,
        clearance: float = 0.0,
        turned_by: float | None = None,
        uneven: float | None = None,
        ground: float | None = None,
        count: int = 3,
        place: bool = False,
    ) -> dict[str, Any]:
        """
        Where a thing fits: places where it stands level, touches nothing and has room above it. With
        ``place`` it is put in the best one. Use it to furnish, dress or build up a scene without overlaps.

        Give an ``object`` (its children come along; its own place counts as free), or for something not made
        yet its ``size``: across its front, front to back, high, in metres. A thing's front is its -Y side.

        ``on``: only on this object ("Table"), or "FLOOR". ``near``: as close as it goes to an object or a point.
        ``against``: its back to "WALL" or to an object. ``facing``: its front towards an object or a point.
        ``front``: metres to keep free before it (doors, a chair); ``clearance``: on every side. ``turned_by``: fixed
        degrees about Z; by default square to the walls. ``uneven``: metres the ground may differ under it (more for a
        house on a hill). ``ground``: height of a ground that is not modelled.

        Returns ``spots``, best first: ``at`` (middle of the base), ``turned`` (degrees), ``on``, the ``gaps`` in metres
        to what is ``next_to`` it on each side, and for an object the ``location`` for its origin and how far to
        ``turn_by``. Without any, ``why``: the largest place there is.
        """
        if (object is None) == (size is None):
            raise ValueError("give either object or size")
        options = {"on": on, "near": near, "reach": reach, "against": against, "facing": facing, "front": front,
                   "clearance": clearance, "turned_by": turned_by, "uneven": uneven, "ground": ground, "count": count,
                   "place": place}
        return cast("dict[str, Any]", call_agent("find_space", {
            "thing": object if size is None else list(size),
            "options": {key: value for key, value in options.items() if value is not None}}))
