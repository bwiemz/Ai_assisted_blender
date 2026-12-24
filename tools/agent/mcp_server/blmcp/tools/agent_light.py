# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""
Light the connected Blender's scene in a mood, and find good places for its camera (``agent.lighting``,
``agent.shots``).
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

_Mood = Literal["GOLDEN_HOUR", "BRIGHT_DAY", "OVERCAST", "MISTY", "BLUE_HOUR", "MOONLIGHT", "COZY", "DRAMATIC",
                "HORROR",
                "NEON", "PRODUCT", "PORTRAIT", "NONE"]


def _told(found: object) -> list[Image | str]:
    """What Blender answered, its picture before the rest."""
    if not isinstance(found, dict):
        raise TypeError(f"expected a dict from Blender, got {type(found).__name__}")
    seen = cast("dict[str, Any]", found)
    png = seen.pop("png_base64", None)
    text = json.dumps(seen, ensure_ascii=False)
    return [text] if png is None else [Image(data=base64.b64decode(str(png)), format="png"), text]


def register(mcp: FastMCP) -> None:
    @mcp.tool(annotations=ToolAnnotations(title="Agent: Light", destructiveHint=False), structured_output=False)
    def agent_light(
        mood: _Mood | None = None,
        subject: str | list[str] | None = None,
        direction: float = 0.0,
        brightness: float = 0.0,
        warmth: float = 0.0,
        haze: float | None = None,
        lamps: float | None = None,
        backdrop: bool | None = None,
        picture: bool = True,
    ) -> list[Image | str]:
        """
        Light the whole scene in a mood that fits it, and see it rendered small: sun, sky or lamps, haze,
        exposure and colour. Use it instead of placing lamps one by one.

        GOLDEN_HOUR, BRIGHT_DAY, OVERCAST, MISTY, BLUE_HOUR, MOONLIGHT are skies; COZY, DRAMATIC, HORROR, NEON,
        PRODUCT (studio with a backdrop), PORTRAIT are lamps round the subject, or in a room its own lamps, windows and
        a few more. In a room the sun is turned to shine in at the windows. It is made for the scene's camera: place
        that first (``agent_shots``), and call this again when it moved to another side.

        ``subject``: an object's name or several; by default what the scene is about. ``direction`` turns the light, in
        degrees counterclockwise from above; ``brightness`` in stops; ``warmth`` -1 to 1; ``haze`` 0 to 1 (renders
        slower); ``lamps``: how brightly the room's own lamps burn, 1 as made, 0 out; ``picture``: false to skip the
        render.

        A mood replaces the last. Lamps the user placed are only put out: "NONE" takes the mood away and brings back
        the world, lamps and view there were. With no mood: the list of them, and the current one.
        """
        given = {"subject": subject, "direction": direction, "brightness": brightness, "warmth": warmth, "haze": haze,
                 "lamps": lamps, "backdrop": backdrop}
        # Without a mood nothing is lit, so only what was asked for beside it is worth an error.
        options = {key: value for key, value in given.items() if value is not None and (mood or value != 0.0)}
        return _told(call_agent("light", {"mood": mood, "options": options, "picture": picture}))

    @mcp.tool(annotations=ToolAnnotations(title="Agent: Camera Shots", destructiveHint=False), structured_output=False)
    def agent_shots(
        subject: str | list[str] | None = None,
        count: int = 6,
        seed: int = 0,
        picture: bool = True,
    ) -> list[Image | str]:
        """
        Good camera angles for whatever the scene is, as numbered pictures to choose from: an object (three-quarter,
        low hero, front, above, detail ...), a character (full figure, close-up, waist up, profile ...), a room or home
        (across each room, a detail, dollhouse, plan) or a landscape (vista, eye level, from the air, over the water).
        Thousands of places are tried; those kept show the subject unhidden, with nothing before the lens.

        Nothing is changed: ``agent_take_shot`` puts the camera at the one you choose. ``subject``: an object's name
        or several; by default what the scene is about. ``count``: up to 12. ``seed``: another gives other places in a
        landscape. ``picture``: false for only the list, at once; the pictures take some seconds each in a full scene.
        """
        given = {"subject": subject, "count": count, "seed": seed}
        return _told(call_agent("shots", {"options": {key: value for key, value in given.items() if value is not None},
                                          "picture": picture}))

    @mcp.tool(annotations=ToolAnnotations(title="Agent: Take Shot", destructiveHint=False))
    def agent_take_shot(shot: int | str = 1, new: bool = False, name: str | None = None) -> dict[str, Any]:
        """
        Look through one of the shots ``agent_shots`` suggested last: its number, or its name. The camera an earlier
        shot made is moved there; the user's own is left and another made. ``new``: always another, called ``name``.
        """
        return cast("dict[str, Any]", call_agent("take_shot", {"shot": shot, "new": new, "name": name}))
