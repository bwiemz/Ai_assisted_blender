# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""
Things that break, in the connected Blender's scene and for a game engine (``agent.breaking``).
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

_Way = Literal["HIT", "BLAST", "DROP", "COLLAPSE", "RAM", "SHATTER", "MEND"]
_Material = Literal["STONE", "CONCRETE", "BRICKS", "GLASS", "CERAMIC", "WOOD", "ICE", "METAL", "SOFT"]
_Held = Literal["AUTO", "GROUND", "TOUCHING", "EDGES", "NOTHING"]
_Place = tuple[float, float, float]


def register(mcp: FastMCP) -> None:
    @mcp.tool(annotations=ToolAnnotations(title="Agent: Break", destructiveHint=False), structured_output=False)
    def agent_break(
        objects: list[str] | None = None,
        way: _Way | None = None,
        pieces: int | None = None,
        material: _Material | None = None,
        at: _Place | None = None,
        direction: _Place | None = None,
        strength: float | None = None,
        frame: int | None = None,
        seconds: float | None = None,
        by: list[str] | None = None,
        held: _Held | None = None,
        height: float | None = None,
        seed: int | None = None,
        same_pieces: bool = False,
        picture: bool = True,
    ) -> list[Image | str]:
        """
        Break objects into closed pieces that fit each other, have them come down as keyframes, and see a few frames
        of it. An empty stands for all that is under it, such as a whole building. With no ``objects``: the ways,
        the materials, and what is broken already.

        ``way``: "HIT" at one place (default), "BLAST" from one place outward, "DROP" to the floor, "COLLAPSE" from
        the bottom, "RAM" by the animated objects in ``by``; "SHATTER": only the pieces, which stay where they are;
        "MEND": the original back, as it was.

        ``pieces``: about how many (150; a building 300 to 700). ``material``: how it breaks; without it, what its
        materials are called decides. ``at``: where the blow is, in the world; pieces are smaller there.
        ``strength``: 1 suits its size. ``frame``: when (the current one); ``seconds``: how long it is followed (4).
        ``held``: what keeps it up: its lowest pieces ("GROUND"), whatever it touches, its edges as of a pane, or nothing.
        ``height``: how high a drop starts. ``seed``: another number breaks it another way.

        The whole is seen until the break. ``same_pieces``: one broken thing moves another way, in the pieces it has,
        which is quicker. ``loose`` says how many came off: with few, raise ``strength``.
        """
        given = {"pieces": pieces, "material": material, "at": at, "direction": direction, "strength": strength,
                 "frame": frame, "seconds": seconds, "by": by, "held": held, "height": height, "seed": seed}
        found = call_agent("break_thing", {
            "objects": objects, "way": way, "same_pieces": same_pieces, "picture": picture,
            "options": {key: value for key, value in given.items() if value is not None}})
        if not isinstance(found, dict):
            raise TypeError(f"expected a dict from Blender, got {type(found).__name__}")
        seen = cast("dict[str, Any]", found)
        png = seen.pop("png_base64", None)
        text = json.dumps(seen, ensure_ascii=False)
        return [text] if png is None else [Image(data=base64.b64decode(str(png)), format="png"), text]

    @mcp.tool(annotations=ToolAnnotations(title="Agent: Break Export", destructiveHint=False))
    def agent_break_export(
        broken: str,
        out_dir: str,
        target: Literal["UE5", "UNITY", "GODOT"] = "UE5",
        what: Literal["ANIMATION", "PIECES"] = "ANIMATION",
        name: str | None = None,
        pictures: int | None = 2048,
    ) -> dict[str, Any]:
        """
        Write something ``agent_break`` broke for a game engine, in a folder of its own on Blender's computer.

        ``what``: "ANIMATION" plays the break as it was simulated, one skeletal mesh with a bone for each piece;
        "PIECES" has every piece as an object with a collider, for the game's own physics. ``<name>.pieces.json``
        beside them has each piece's mass, friction and joints. ``pictures``: the side in pixels its materials are
        baked at; null leaves them to the engine. ``notes`` says what is left to do there.
        """
        written = call_agent("break_export", {"broken": broken, "out_dir": out_dir, "options": {
            "target": target, "what": what, "name": name, "pictures": pictures}})
        if not isinstance(written, dict):
            raise TypeError(f"expected a dict from Blender, got {type(written).__name__}")
        return cast("dict[str, Any]", written)
