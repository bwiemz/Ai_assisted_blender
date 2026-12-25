# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""
Movement from a video, on this computer: ``agent.video_motion`` in the connected Blender follows the
person in a program of its own and puts the movement on a character.
"""

__all__ = (
    "register",
)

import json
import time
from pathlib import Path
from typing import Any, Literal, cast

from mcp.server.fastmcp import FastMCP, Image  # pylint: disable=import-error,no-name-in-module
from mcp.types import ToolAnnotations  # pylint: disable=import-error,no-name-in-module

from blmcp.tools_helpers.agent_call import call_agent

_ENDED = ("DONE", "FAILED", "CANCELLED")
_LONGEST_WAIT = 240.0  # clients give up on a call that takes longer


def _as_dict(value: object) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise TypeError(f"expected a dict from Blender, got {type(value).__name__}")
    return cast("dict[str, Any]", value)


def register(mcp: FastMCP) -> None:
    @mcp.tool(annotations=ToolAnnotations(title="Agent: Movement from a Video", destructiveHint=False))
    def agent_video_motion(
        video: str,
        who: Literal["MAIN", "LEFT", "MIDDLE", "RIGHT"] = "MAIN",
        start: float | None = None,
        end: float | None = None,
        quality: Literal["BEST", "FAST"] = "BEST",
        name: str | None = None,
    ) -> dict[str, Any]:
        """
        Start following how somebody in a video moves, to have a character move like that: no suit, no
        markers, no paid service; the video stays on this computer. Takes about twice as long as the video
        plays, in the background; Blender stays free.

        ``video``: the file's absolute path. ``start`` and ``end`` in seconds pick a part of it. ``who``: the
        one who fills the picture most, or of several the one at that place where it starts. Works best with the
        whole body in the picture and the camera held still. Fingers and faces are not followed.

        Returns ``job``; follow it with ``agent_video_motion_status``, then ``agent_video_motion_load``. An
        error saying the tracker is not set up is for the person: only they can agree to its licence and start
        the download, where the message says.
        """
        return _as_dict(call_agent("video_motion_start", {
            "video": video, "options": {"who": who, "start": start, "end": end, "quality": quality, "name": name}}))

    @mcp.tool(annotations=ToolAnnotations(title="Agent: Movement from a Video Status", readOnlyHint=True),
              structured_output=False)
    def agent_video_motion_status(job: str | None = None, wait: float = 0.0) -> list[Image | str]:
        """
        How far following a video is: ``state`` (QUEUED, RUNNING, DONE, FAILED, CANCELLED), ``progress``
        (0 to 1), ``message``, ``error``, ``warnings``. When DONE also a picture: some frames of the video
        with what was followed drawn on them. Look whether it is the right person all the way through; if
        not, start again with another ``who`` or part of the video.

        ``wait``: seconds (at most 240) to wait for it to end before answering. Without ``job``: whether the
        tracker is set up (``ready``, ``reason``) and the latest ``jobs``.
        """
        deadline = time.monotonic() + min(max(0.0, wait), _LONGEST_WAIT)
        while True:
            found = _as_dict(call_agent("video_motion_status", {"job": job}))
            if job is None or found["state"] in _ENDED or time.monotonic() >= deadline:
                break
            time.sleep(min(2.0, max(0.0, deadline - time.monotonic())))
        text = json.dumps(found, ensure_ascii=False)
        sheet = Path(str(found["sheet"])) if found.get("sheet") else None
        if sheet is None or not sheet.is_file():
            return [text]
        return [Image(data=sheet.read_bytes(), format="jpeg"), text]

    @mcp.tool(annotations=ToolAnnotations(title="Agent: Put a Video's Movement on a Character", destructiveHint=False))
    def agent_video_motion_load(
        job: str,
        character: str | None = None,
        smoothing: float = 0.5,
        path: Literal["SCALED", "IN_PLACE", "NONE"] = "SCALED",
        lock_feet: bool = True,
        moving_camera: bool = False,
        lens: float = 28.0,
        speed: float = 1.0,
        first_frame: int = 1,
        simplify: bool = False,
        name: str | None = None,
    ) -> dict[str, Any]:
        """
        Put a DONE video's movement on ``character``: the name of a rig or of the character's mesh, whatever its
        bones are called; or, without one, on a stick figure with the person's proportions. It becomes a new
        action, which it then plays. Quick, so other settings can be tried.

        ``smoothing`` 0 (as followed, trembling) to 1 (soft). ``path``: SCALED goes where the person went,
        IN_PLACE stays on the spot (games, loops), NONE holds the hips still. ``lock_feet`` holds standing feet to
        the floor. ``moving_camera`` when the camera was carried or turned. ``lens`` in mm (phones 24 to 28) only
        changes how far it goes to and from the camera. ``speed`` for slow motion: 4 for a quarter-speed video.
        ``simplify`` keeps fewer keys, easier to edit.

        Returns the ``action``, ``armature``, ``frames``, how many times each foot ``stands``, ``foot_slide``
        in metres and ``warnings``. Then look at it with ``agent_film_strip``.
        """
        return _as_dict(call_agent("video_motion_load", {"job": job, "armature": character, "options": {
            "smoothing": smoothing, "path": path, "lock_feet": lock_feet, "moving_camera": moving_camera, "lens": lens,
            "speed": speed, "first_frame": first_frame, "simplify": simplify, "name": name}}))

    @mcp.tool(annotations=ToolAnnotations(title="Agent: Cancel Following a Video", destructiveHint=True))
    def agent_video_motion_cancel(job: str) -> dict[str, Any]:
        """Stop following a video; one that has ended is left as it is. Returns its status."""
        return _as_dict(call_agent("video_motion_cancel", {"job": job}))
