# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""
What the person at the connected Blender means by "this" (``agent.pointing``).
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
    @mcp.tool(annotations=ToolAnnotations(title="Agent: What The User Points At", readOnlyHint=True),
              structured_output=False)
    def agent_pointed_at(picture: bool = True, size: int = 1024) -> list[Image | str]:
        """
        What the user has selected, is looking at and has drawn on their model. Use it first when a
        request says "this", "here", "that part", "what I circled" or "the selected faces" ("make
        this part rounder"), or when it is unclear which object they mean.

        Returns their 3D view as a picture (without ``picture``, none; ``size``: its longer side in
        pixels), with the selection in orange and each drawn note in its colour with its number, then
        JSON: "summary" (all of it in a few sentences), "selection" (faces, edges, vertices,
        points or bones by index or name, with their centre, size, normal, parts), "notes" (CIRCLE,
        SCRIBBLE, CROSS and WRITING with the objects and faces they are "on"; ARROW, LINE, CURVE and
        DOT with what they go "from" and "to"; read words in the picture), and "view" (the eye,
        its direction, what is in the middle and every object in it).

        In code, ``agent.pointing.target()`` gives the faces meant as (object, all face indices)
        pairs, ``target(2)`` those of note 2, and ``agent.pointing.clear_notes()`` rubs the notes out
        once what they ask for is done: do that, or they are taken for new ones. The user
        draws with the Draw button of the Show the AI panel or Blender's Annotate tool. Notes and
        selections are of the moment: call this again when they say they changed them.
        """
        found = call_agent("pointed_at", {"picture": picture, "size": size})
        if not isinstance(found, dict):
            raise TypeError(f"expected a dict from Blender, got {type(found).__name__}")
        seen = cast("dict[str, Any]", found)
        png = seen.pop("png_base64", None)
        text = json.dumps(seen)
        return [text] if png is None else [Image(data=base64.b64decode(str(png)), format="png"), text]
