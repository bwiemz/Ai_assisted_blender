# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""
Judge how the connected Blender's landscape, town or room looks from its camera and along a path
(``agent.composition``).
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


def _told(found: object) -> list[Image | str]:
    """What Blender answered, its picture before the rest."""
    if not isinstance(found, dict):
        raise TypeError(f"expected a dict from Blender, got {type(found).__name__}")
    seen = cast("dict[str, Any]", found)
    png = seen.pop("png_base64", None)
    text = json.dumps(seen, ensure_ascii=False)
    return [text] if png is None else [Image(data=base64.b64decode(str(png)), format="png"), text]


def register(mcp: FastMCP) -> None:
    @mcp.tool(annotations=ToolAnnotations(title="Agent: Composition", destructiveHint=False), structured_output=False)
    def agent_composition(
        camera: str | None = None,
        subject: str | list[str] | None = None,
        reframe: bool = False,
        picture: bool = True,
    ) -> list[Image | str]:
        """
        Is this view of a landscape, a town or a room a good picture? What is wrong with it, the worst first, each with
        what helps and where in the picture it is; and a sheet to judge by eye: the picture, its lights and darks, what
        draws the eye, and what is near and far. Use it after building a scene and before showing it.

        It finds a tilted or empty view, the end of the ground, something in the way, too bright, dark or pale light,
        things that melt into what is behind them, nothing or several things that draw the eye, and, with ``subject``,
        one that is hidden, cut off, small, faint or outshone. ``score`` is 100 without any: that is not yet
        beautiful, so look at the picture too.

        ``camera``: its name; by default the scene's (``agent_shots`` suggests some). ``subject``: what the picture is
        of, an object's name or several. ``reframe``: first turn the camera a little, level it and choose its lens
        where that helps; it stays where it stands. ``picture``: false for only the text.
        """
        return _told(call_agent("composition", {"camera": camera, "subject": subject, "reframe": reframe,
                                                "picture": picture}))

    @mcp.tool(annotations=ToolAnnotations(title="Agent: Walk", readOnlyHint=True), structured_output=False)
    def agent_walk(
        path: str | list[tuple[float, float, float]],
        watch: str | list[str] | None = None,
        dull: float = 90.0,
        height: float = 1.7,
        picture: bool = False,
    ) -> list[Image | str]:
        """
        What someone walking along a path gets to see: ``stretches`` where nothing new comes into sight for long,
        where one is shut in, or where a landmark is long out of sight, each with what helps and the place; the
        ``landmarks`` with how much of the way each shows; and the ``reveals``, where a view opens or a landmark shows
        for the first time.

        ``path``: the name of a curve or of a landscape's road, or points (x, y, z) on the ground. ``watch``: the
        landmarks to look out for; by default up to three things that stand taller than the rest. ``dull``: how many
        metres may pass with nothing new. ``height``: of the eye above the ground. ``picture``: also show views of the
        places that are told about; they take some seconds each.
        """
        given = {"watch": watch, "dull": dull, "height": height}
        return _told(call_agent("walk", {"path": path, "options": {key: value for key, value in given.items()
                                                                   if value is not None},
                                         "picture": picture}))
