# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""
Rain, storms, snow and fog over the connected Blender's scene (``agent.weather``).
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

_Kind = Literal["CLEAR", "OVERCAST", "RAIN", "STORM", "SNOW", "BLIZZARD", "FOG", "AFTER_RAIN", "NONE"]


def register(mcp: FastMCP) -> None:
    @mcp.tool(annotations=ToolAnnotations(title="Agent: Weather", destructiveHint=False), structured_output=False)
    def agent_weather(
        kind: _Kind | None = None,
        strength: float | None = None,
        wind: float | None = None,
        wind_from: float | None = None,
        settings: dict[str, float] | None = None,
        frame: int | None = None,
        picture: bool = True,
    ) -> list[Image | str]:
        """
        Give the scene a weather, and see it rendered small: drops or flakes before the camera that stop at roofs, wet
        ground with puddles or snow lying on it, clouds over the sky there is, a dimmer sun, fog, lightning. For any
        scene, indoors too (it stays outside). Use it instead of particles or simulations of your own.

        ``strength``: 0 to 1 (0.6). ``wind``: metres a second. ``wind_from``: degrees clockwise from north (Y).
        ``settings``: single numbers set otherwise than the kind has them, 0 to 1: rain, snowfall, wet, puddles,
        settled_snow, clouds, darkness, fog, lightning. Without ``kind``, only these change.

        ``frame`` keyframes it there, and it changes evenly between such frames: CLEAR at 1 and STORM at 120 is a storm
        that comes up. Rain and snow move in any animation by themselves.

        Call it again after adding things, for them to get wet or keep the rain off. "NONE" takes the weather
        away: every material, the sky and the sun are as they were. With nothing given: the kinds, the settings
        and the current weather.
        """
        given = {"strength": strength, "wind": wind, "wind_from": wind_from, "settings": settings, "frame": frame}
        found = call_agent("weather", {"kind": kind, "picture": picture,
                                       "options": {key: value for key, value in given.items() if value is not None}})
        if not isinstance(found, dict):
            raise TypeError(f"expected a dict from Blender, got {type(found).__name__}")
        seen = cast("dict[str, Any]", found)
        png = seen.pop("png_base64", None)
        text = json.dumps(seen, ensure_ascii=False)
        return [text] if png is None else [Image(data=base64.b64decode(str(png)), format="png"), text]
