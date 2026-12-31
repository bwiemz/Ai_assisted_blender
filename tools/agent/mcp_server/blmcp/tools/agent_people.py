# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""
People who do things and talk in the connected Blender's scene (``agent.people`` and ``agent.speech``).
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


def _shown(found: object) -> list[Image | str]:
    """The picture, if there is one, and the rest of an answer as JSON."""
    if not isinstance(found, dict):
        raise TypeError(f"expected a dict from Blender, got {type(found).__name__}")
    seen = cast("dict[str, Any]", found)
    png = seen.pop("png_base64", None)
    text = json.dumps(seen, ensure_ascii=False)
    return [text] if png is None else [Image(data=base64.b64decode(str(png)), format="png"), text]


def register(mcp: FastMCP) -> None:
    @mcp.tool(annotations=ToolAnnotations(title="Agent: People Do Things", destructiveHint=False), structured_output=False)
    def agent_people(
        person: str | None = None,
        steps: list[dict[str, Any]] | None = None,
        add: bool = False,
        start: int | None = None,
        picture: bool = True,
    ) -> list[Image | str]:
        """
        Have a character with a human skeleton do things in the scene, and see a few frames of it. They find their way
        round what is there, up stairs and through doors, which they open; they pull a chair out from its table, bend
        down for what lies low and carry it along. Use it instead of keyframing a walk, a reach or a gesture.

        ``steps``, done one after another: ``{"do": "GO", "at": [2, 1, 0]}``, ``{"do": "SIT", "target": "Armchair"}``,
        ``{"do": "WAVE", "target": "Ben_rig"}``. Each has ``do`` and what it is for: ``target`` (an object or a person,
        by name) or ``at`` (a place in the world). ``together``: begins with the step before it (wave while walking).
        ``settings``: such as pace (STROLL, WALK, HURRY, RUN), seconds, hand. The steps: GO, SIT, STAND, TURN, LOOK, WAVE,
        POINT, PICK_UP, PUT_DOWN, NOD, SHAKE, BOW, SHRUG, CHEER, SAY (settings: text), CLAP, WAIT.

        They are in place of what the person did, or after it with ``add``; an empty list takes it all away. ``start``: the
        frame it begins at. Each step comes back with its ``frames``, or a ``problem`` when it cannot be done, and is
        then left out: move the furniture, or choose another place.

        With only ``person``: what they do, made anew if something was moved since. With nothing: the people there are
        and every step with its settings. For a conversation use agent_talk.
        """
        return _shown(call_agent("people", {"person": person, "steps": steps, "add": add, "start": start, "picture": picture}))

    @mcp.tool(annotations=ToolAnnotations(title="Agent: People Talk", destructiveHint=False), structured_output=False)
    def agent_talk(
        lines: list[dict[str, Any]] | None = None,
        voices: dict[str, str] | None = None,
        add: bool = False,
        picture: bool = True,
    ) -> list[Image | str]:
        """
        Have characters talk to each other out loud: each line is spoken by a voice made on this computer, with the sound
        in the scene, lips, blinking, eyes on whoever is spoken to, and gestures. Each waits for the one before.

        ``lines``, in order: ``{"person": "Anna_rig", "text": "Good morning!"}``; ``to`` says whom to, if it is not who
        spoke last. Also ``sound`` (a recording of the line, a file, in place of a voice), ``voice``, ``language``, ``speed``
        (0.5 to 2) and ``gestures`` (0 to 1.5). ``voices``: whose voice is which, ``{"Anna_rig": "Serena"}``; else each
        gets one of their own.

        A line comes after all that its person does already (agent_people): have them walk up or sit down first. The lines are
        in place of what these people said before, or after it with ``add``.

        With nothing given: the voices, how they sound and the languages they speak. ``missing`` in an answer says that no
        voice is set up on this computer: the lips move, and nothing is heard until the person sets it up in the
        People panel.
        """
        return _shown(call_agent("talk", {"lines": lines, "voices": voices, "add": add, "picture": picture}))
