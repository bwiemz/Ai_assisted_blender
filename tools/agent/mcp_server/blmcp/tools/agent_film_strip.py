# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""
An animation in one picture, and measured (``agent.filmstrip``).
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
    @mcp.tool(annotations=ToolAnnotations(title="Agent: Film Strip", readOnlyHint=True), structured_output=False)
    def agent_film_strip(
        objects: list[str],
        frames: int | list[int] = 12,
        action: str | None = None,
        frame_range: tuple[int, int] | None = None,
        view: str | None = None,
        feet: list[str] | None = None,
        ground: float | None = None,
        loop: bool | None = None,
        size: int = 260,
        picture: bool = True,
    ) -> list[Image | str]:
        """
        See a whole animation in one picture, and have it measured. Use it after making or changing any
        animation, before saying it is done: single screenshots do not show sliding feet or jitter.

        ``objects``: the rig, a model on it, or objects that move by themselves. Every frame is measured as the
        scene plays it (constraints, NLA and physics count); ``action`` plays that action alone. ``frames``: how
        many to draw, or which: ask again with the frames of a problem ([14, 15, 16, 17]) to look closely.
        ``frame_range`` defaults to the action's. ``view`` ("front", "az90el8") defaults to the side it moves past.

        The picture: a cell a frame with its number, over floor lines that stay put, so a standing foot stays by
        its line; blue dots are feet that stand, orange ones slide; an orange ring marks a joint that jumps or
        shakes; below, a time line of when each foot stands and what goes wrong.

        Then JSON: ``problems``, the worst first, each with ``says`` in words and its kind: SLIDE (a foot moves
        while it stands; ``agent.mocap.foot_lock`` holds it), TWITCH (one frame out of line: look for a stray
        key), JUMP (between two frames: a flipped rotation or knee, a missing key), SHAKE
        (``agent.mocap.smooth`` calms it), STEPS (constant interpolation), UNDER (the ground), LOOP (the last
        frame of a cycle is not its first). ``ok`` without any. ``feet``: when each was planted and how far it slid at most, in metres.
        ``in_place`` and ``speed``: what the floor would pass at under a figure walking on the spot.

        ``feet``: the bones that stand on the ground, for a rig that is no humanoid or ``agent_animal``;
        ``ground``: its height (0); ``loop``: whether the last frame should be the first (known for cyclic
        actions); without ``picture`` it only measures.
        """
        options = {"frames": frames, "action": action, "frame_range": frame_range, "view": view, "feet": feet,
                   "ground": ground, "loop": loop, "size": size}
        found = call_agent("film_strip", {
            "objects": objects, "picture": picture,
            "options": {key: list(value) if isinstance(value, tuple) else value
                        for key, value in options.items() if value is not None}})
        if not isinstance(found, dict):
            raise TypeError(f"expected a dict from Blender, got {type(found).__name__}")
        seen = cast("dict[str, Any]", found)
        png = seen.pop("png_base64", None)
        text = json.dumps(seen, ensure_ascii=False)
        return [text] if png is None else [Image(data=base64.b64decode(str(png)), format="png"), text]
