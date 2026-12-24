# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""
Pictures to 3D models on this computer's graphics card, free of charge: ``agent.generate`` in the
connected Blender starts and follows them; the work is done by programs of their own.
"""

__all__ = (
    "register",
)

import time
from typing import Any, Literal, cast

from mcp.server.fastmcp import FastMCP  # pylint: disable=import-error,no-name-in-module
from mcp.types import ToolAnnotations  # pylint: disable=import-error,no-name-in-module

from blmcp.tools_helpers.agent_call import call_agent

_ENDED = ("DONE", "FAILED", "CANCELLED")
_LONGEST_WAIT = 240.0  # clients give up on a call that takes longer


def _as_dict(value: object) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise TypeError(f"expected a dict from Blender, got {type(value).__name__}")
    return cast("dict[str, Any]", value)


def register(mcp: FastMCP) -> None:
    @mcp.tool(annotations=ToolAnnotations(title="Agent: Picture to 3D", destructiveHint=False))
    def agent_generate_3d(
        pictures: str | dict[Literal["front", "left", "back", "right"], str],
        quality: Literal["DRAFT", "STANDARD"] = "STANDARD",
        finish: Literal["RAW", "GAME_READY"] = "RAW",
        kind: Literal["PROP", "CHARACTER"] = "PROP",
        height: float | None = None,
        faces: int | None = None,
        target_faces: int = 12000,
        seed: int = 0,
        name: str | None = None,
    ) -> dict[str, Any]:
        """
        Start making a textured 3D model of a picture on this computer's graphics card: no paid
        service, nothing leaves the computer. Takes minutes, in the background; Blender stays free.

        ``pictures``: one picture's absolute path (or the name of an image in the file), or two to
        four pictures of the same object by the side each shows ({"front": ..., "back": ...},
        ``left`` and ``right`` being the object's own): what no picture shows is guessed, so more
        sides are better. One whole object, seen straight on or slightly from above, works best.

        ``finish``: RAW, dense triangles upright on the ground; GAME_READY, rebuilt with clean
        quads, UVs and textures to ``target_faces``, and with ``kind`` CHARACTER rigged and skinned
        (use a T or A pose). ``quality`` DRAFT is a quick look. ``height`` in metres. ``faces``:
        the most triangles of the raw mesh. Another ``seed`` makes another model; the same pictures,
        quality, faces and seed reuse the model made before, so finishing it another way is quick.

        Returns ``job``; follow it with ``agent_generate_status``, then ``agent_generate_load``. An
        error saying the generator is not set up is for the person: only they can agree to its
        licences and start the download, where the message says.
        """
        options: dict[str, object] = {"quality": quality, "finish": finish, "kind": kind, "height": height,
                                      "faces": faces, "target_faces": target_faces, "seed": seed, "name": name}
        return _as_dict(call_agent("generate_start", {"pictures": pictures, "options": options}))

    @mcp.tool(annotations=ToolAnnotations(title="Agent: Picture to 3D Status", readOnlyHint=True))
    def agent_generate_status(job: str | None = None, wait: float = 0.0) -> dict[str, Any]:
        """
        How far a generation is: ``state`` (QUEUED, WAITING for the graphics card, RUNNING, DONE,
        FAILED, CANCELLED), ``progress`` (0 to 1), ``message``, ``seconds_left`` (an estimate, once
        one like it has run), ``error``, ``warnings``, ``glb``, ``faces`` and ``size``.

        ``wait``: seconds (at most 240) to wait for it to end before answering. Without ``job``:
        whether the generator is set up (``ready``, ``reason``) and the latest ``jobs``.
        """
        deadline = time.monotonic() + min(max(0.0, wait), _LONGEST_WAIT)
        while True:
            found = _as_dict(call_agent("generate_status", {"job": job}))
            if job is None or found["state"] in _ENDED or time.monotonic() >= deadline:
                return found
            time.sleep(min(2.0, max(0.0, deadline - time.monotonic())))

    @mcp.tool(annotations=ToolAnnotations(title="Agent: Load a Generated Model", destructiveHint=False))
    def agent_generate_load(job: str, location: tuple[float, float, float] | None = None) -> dict[str, Any]:
        """
        Put a DONE generation's model into the open file, its bottom centre at ``location``
        (default the origin). Returns ``objects`` added, the main ``object``, its ``faces`` and
        ``size``. Look at it from every side (``agent_snapshot``) before relying on it.
        """
        return _as_dict(call_agent("generate_load", {"job": job,
                                                     "location": None if location is None else list(location)}))

    @mcp.tool(annotations=ToolAnnotations(title="Agent: Cancel a Generation", destructiveHint=True))
    def agent_generate_cancel(job: str) -> dict[str, Any]:
        """Stop a generation; one that has ended is left as it is. Returns its status."""
        return _as_dict(call_agent("generate_cancel", {"job": job}))
