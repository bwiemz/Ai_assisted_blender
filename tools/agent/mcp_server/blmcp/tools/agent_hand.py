# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""
Model, sculpt and paint by hand in the connected Blender, at the pixels of its pictures (``agent.hand``).
"""

__all__ = (
    "register",
)

import base64
import json
from typing import Any, Literal, cast

from mcp.server.fastmcp import (  # pylint: disable=import-error,no-name-in-module
    FastMCP,
    Image,
)
from mcp.types import ToolAnnotations  # pylint: disable=import-error,no-name-in-module

from blmcp.tools_helpers.agent_call import call_agent


def _answer(found: object) -> list[Image | str]:
    """The picture, then the rest as JSON."""
    if not isinstance(found, dict):
        raise TypeError(f"expected a dict from Blender, got {type(found).__name__}")
    told = cast("dict[str, Any]", found)
    png = told.pop("png_base64", None)
    text = json.dumps(told)
    return [text] if png is None else [Image(data=base64.b64decode(str(png)), format="png"), text]


def register(mcp: FastMCP) -> None:
    @mcp.tool(annotations=ToolAnnotations(title="Agent: Look, To Work By Hand", readOnlyHint=True), structured_output=False)
    def agent_hand_look(
            view: str = "three_quarter", objects: list[str] | None = None, without: list[str] | None = None, at: list[float] | str | None = None,
            across: float | None = None, box: list[float] | None = None, stand: list[float] | None = None,
            toward: list[float] | str | None = None, lens: float = 50.0, size: int | list[int] = 768,
            mode: Literal["COLOUR", "CLAY", "FLAT", "TOON", "LIT", "NORMAL", "SILHOUETTE"] = "COLOUR", wire: bool = False,
            grid: bool = True, light: list[float] | None = None, reference: dict[str, Any] | str | None = None,
            also: list[str] | None = None) -> list[Image | str]:
        """
        A picture to model, sculpt and paint in with agent_hand_do: pixel numbers along its edges, and
        a view that is kept, so that its pixels keep their meaning. Read agent_hand_guide first.

        view: "front", "back", "left", "right", "top", "bottom", "three_quarter", "az30el20", "camera",
        "person" (what the user sees), or a view had before ("v3"). at (a place or an object's name) and
        across (metres) frame it; on an empty scene they give an empty canvas. box [left, top, right,
        bottom] looks closer at part of the view. stand and toward look with perspective, for
        landscapes. mode: CLAY for the form alone, FLAT for the colours alone, TOON for the cel look, LIT
        for all of it as a game shows it, with sun, shadows, air and glow. reference (a file's path, or {"path", "how": "OVER"|"OUTLINE"|"BESIDE", "fit":
        "FRAME"|"SUBJECT", "opacity", "crop"}) lays a picture to work from over it and measures where
        the outlines part. also: up to 4 more views drawn small beside it, such as ["right", "back"],
        each with a name to work in ("also" in the answer). objects: show just these; without: leave these
        out ("Hair*" is all whose names begin so). Returns the picture, then JSON: "view", "shows" (what is where), "notes".
        """
        return _answer(call_agent("hand_look", {"options": {
            "view": view, "objects": objects, "without": without, "at": at, "across": across, "box": box, "stand": stand, "toward": toward,
            "lens": lens, "size": size, "mode": mode, "wire": wire, "grid": grid, "light": light, "reference": reference,
            "also": also}}))

    @mcp.tool(annotations=ToolAnnotations(title="Agent: Work By Hand", readOnlyHint=False, destructiveHint=False),
              structured_output=False)
    def agent_hand_do(steps: list[dict[str, Any]], view: str | None = None, on: str | None = None, mirror: str | None = None,
                      marks: bool = False, also: list[str] | None = None) -> list[Image | str]:
        """
        Model, sculpt, cut and paint at the pixels [x, y] of an agent_hand_look view, then see it again
        from there. All or nothing: if a step fails, the error names it and nothing is changed.

        steps: a list of {"do": verb, ...}. Verbs: sculpt, move, bend (an elbow, a knee), outline (bring the
        silhouette to a drawn line), detail (a finer mesh), draw (limbs, ribbons, one lock along a line), hair (a fringe, a side
        or the back, by the tips of its locks), form (a solid from its outline), block (from its front and side outlines), revolve (pots, skirts with pleats), add,
        poly, band (belt, cuff, hem: fitted right round), trim (a strap or a row of small things along an edge),
        cloth (a cape in folds), ridge (hills by their skyline), land (raise, lower, level a ground), rock (hew a
        form into a cliff), water (fill a hollow), fall (a waterfall), faces (extrude, inset, COVER with cloth ...),
        edges, slice, surface, merge, paint, gradient, sky, cloud, light (sun, haze, glow), finish (skin, silk,
        metal, hair, rock ... as such games shade them), toon (the plain cel look), pose (a figure with a skeleton),
        place, scatter, coat (a crown with leaves, a meadow with grass), remove; for films wind, sway (what the wind
        does to grass, trees, hair, cloth) and idle (a figure that breathes, looks about and blinks).
        agent_hand_guide("steps") says what each takes. Lengths are pixels. Example:
        [{"do": "draw", "path": [[300, 80], [280, 200], [310, 330]], "width": [30, 44, 4],
        "section": "LOCK", "ends": ["ROUND", "POINT"], "onto": "Head", "name": "Lock", "mirror": "X"}]

        view: default the latest. on: the object, where a step does not say ("Hair*" for a group). mirror: "X" does each
        step on both sides. marks: draw where the steps went. also: other views to draw small beside the
        picture, such as ["right", "back"]: a mistake there shows at once.
        """
        return _answer(call_agent("hand_do", {"steps": steps, "options": {"view": view, "on": on, "mirror": mirror, "marks": marks, "also": also}}))

    @mcp.tool(annotations=ToolAnnotations(title="Agent: Film Of The Scene", readOnlyHint=False, destructiveHint=False),
              structured_output=False)
    def agent_hand_film(way: list[dict[str, Any]], folder: str, size: list[int] | None = None, fps: float = 24.0, finer: float = 1.5,
                        focus: list[float] | str | None = None, stop: float = 4.0, until: float | None = None,
                        seconds: float = 200.0) -> list[Image | str]:
        """
        A film of the scene in its own light, as mode LIT shows it, along a camera's way: water flows, clouds
        go, and what the steps wind, sway and idle were done to moves. Read agent_hand_guide("film") first.
        Each picture takes seconds: this draws for about "seconds" (at most 240) and stops; call it again with the same
        arguments as long as "left" is not 0. Pictures that are there are kept.

        way: [{"at": 0, "stand": [x, y, z], "toward": [x, y, z], "lens": 28}, {"at": 6, ...}], the first at second 0;
        places in metres or objects' names; between them it goes on a smooth line. folder: on Blender's machine,
        one for one film; film.mp4 is made there of all pictures when the machine has ffmpeg. size: [width, height],
        both even, default [1280, 720]; look at a small one first ([480, 270] with fps 2). finer: drawn so many times as fine, then made
        smaller. focus: a place or an object the lens is focused on, with stop its f-number: what lies well behind it
        is blurred. until: only the pictures before this second. Returns a sheet of a dozen of its pictures, then
        JSON: "pictures", "drawn", "left", "each" (seconds for one), "film" (its path once it is whole), "notes".
        """
        return _answer(call_agent("hand_film", {"way": way, "folder": folder, "options": {
            "size": size or [1280, 720], "fps": fps, "finer": finer, "focus": focus, "stop": stop, "until": until,
            "seconds": min(seconds, 240.0)}}))

    @mcp.tool(annotations=ToolAnnotations(title="Agent: Undo Hand Work", readOnlyHint=False, destructiveHint=True))
    def agent_hand_undo(count: int = 1) -> dict[str, Any]:
        """
        Take back the last calls of agent_hand_do (up to 8), whole, as if they had not been. Better than
        repairing a stroke that went wrong.
        """
        return cast("dict[str, Any]", call_agent("hand_undo", {"count": count}))

    @mcp.tool(annotations=ToolAnnotations(title="Agent: How To Work By Hand", readOnlyHint=True), structured_output=False)
    def agent_hand_guide(topic: str | None = None) -> str:
        """
        How to make a character, prop or landscape by hand so that it looks right: the order to work in,
        proportions, hair, faces, painting, and what to check. Without a topic: how to go about it, and
        which topics there are; read those of what you make. "steps" lists every step agent_hand_do takes
        with its arguments, and a step's name gives that one. Read it before starting. "valley" is a whole
        landscape and "portrait" a finished character, as steps that run as they are: begin with those, and change them.
        """
        return str(call_agent("hand_guide", {"topic": topic}))
