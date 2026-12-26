# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""
Playing the connected Blender's scene as a small game (``agent.play``).
"""

__all__ = (
    "register",
)

import base64
import json
from typing import Any, Literal, cast

from mcp.server.fastmcp import FastMCP, Image  # pylint: disable=import-error,no-name-in-module
from mcp.types import ToolAnnotations  # pylint: disable=import-error,no-name-in-module

from blmcp.tools_helpers.agent_call import call_agent

_Do = Literal["START", "WALK", "STAND", "LOOK", "USE", "HIT", "WAIT", "RESTART", "PICTURE", "MARK", "STOP"]


def register(mcp: FastMCP) -> None:
    @mcp.tool(annotations=ToolAnnotations(title="Agent: Play the Scene", destructiveHint=False), structured_output=False)
    def agent_play(
        do: _Do | None = None,
        thing: str | None = None,
        to: str | list[float] | None = None,
        look: str | list[float] | None = None,
        near: float | None = None,
        seconds: float | None = None,
        where: Literal["AUTO", "VIEW", "CURSOR", "OBJECT"] | None = None,
        detail: Literal["LOW", "NORMAL", "HIGH", "NONE"] | None = None,
        objects: list[str] | None = None,
        does: Literal["AUTO", "STAYS", "OPENS", "MOVES", "BREAKS", "PASSES", "START"] | None = None,
        picture: bool = True,
    ) -> list[Image | str]:
        """
        Play the scene: a window opens in which one walks about in it as in a small game (through Godot). Walls are
        solid, doors open, small things can be pushed, picked up and thrown, glass and crockery break. The person plays
        with the keyboard and mouse; you can walk in it too, which shows a place at eye level and proves that one gets
        through it: doors too narrow, steps too high, things in the way. The scene itself is not changed.

        START begins it (``where``; the first time takes a minute, as materials are drawn for it), or brings the game
        that runs up to date with the scene, the player staying where they are. STOP closes it: leave it open when the
        person is to play. Then, each with a small picture of what the player sees unless ``picture`` is false:

        - WALK ``to`` an object or a point [x, y, z], opening doors on the way (``near``: how near is enough, metres):
          says whether it got there, and if not ``why`` and what it was ``stuck_at``.
        - STAND at a point at once, looking along ``look``, or at the object it names; LOOK ``to`` an object or a point.
        - USE ``thing``: open or shut a door, pick something up, put it down. HIT ``thing``: break it, or throw what is
          held. Within 2.4 m; without ``thing``: what is before the player.
        - WAIT ``seconds``; RESTART: back to where it began; PICTURE: only look.

        What a thing does follows from its name, shape and material; MARK says otherwise of ``objects``: what each
        ``does`` ("START": the game begins there). START again to see it.

        ``detail``: how finely materials only Blender can draw are drawn (NONE: one colour, quick). With nothing given:
        how things stand, and what each of these is. If Godot is missing, tell the person where to get it: the
        "Play Your Scene" panel has a button for it. Do not download it yourself.
        """
        given: dict[str, Any] = {"thing": thing, "to": to, "look": look, "near": near, "seconds": seconds, "where": where,
                                 "detail": detail, "objects": objects, "does": does}
        if do == "START":
            given |= {"patience": 45.0, "wait": 90.0}
        found = call_agent("play", {"do": do, "picture": picture,
                                    "options": {key: value for key, value in given.items() if value is not None}})
        if not isinstance(found, dict):
            raise TypeError(f"expected a dict from Blender, got {type(found).__name__}")
        seen = cast("dict[str, Any]", found)
        png = seen.pop("png_base64", None)
        text = json.dumps(seen, ensure_ascii=False)
        return [text] if png is None else [Image(data=base64.b64decode(str(png)), format="png"), text]
