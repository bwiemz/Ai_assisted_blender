# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""
Four-legged animals in the connected Blender (``agent.animal``).
"""

__all__ = (
    "register",
)

from typing import Any, Literal, cast

from mcp.server.fastmcp import FastMCP  # pylint: disable=import-error,no-name-in-module
from mcp.types import ToolAnnotations  # pylint: disable=import-error,no-name-in-module

from blmcp.tools_helpers.agent_call import call_agent


def register(mcp: FastMCP) -> None:
    @mcp.tool(annotations=ToolAnnotations(title="Agent: Animal", destructiveHint=False))
    def agent_animal(
        name: str | None = None,
        kind: Literal["DOG", "CAT", "HORSE", "COW", "DEER", "BEAR"] | None = None,
        gait: Literal["STAND", "WALK", "TROT", "PACE", "CANTER", "GALLOP"] | None = "WALK",
        speed: float | None = None,
        stride: float | None = None,
        frames: int | None = None,
        in_place: bool = True,
        height: float | None = None,
        colour: tuple[float, float, float] | None = None,
        at: tuple[float, float, float] | None = None,
        forward: tuple[float, float, float] | None = None,
    ) -> dict[str, Any]:
        """
        A four-legged animal that walks and runs: rig one's mesh, make a plain new one, or change how
        one moves.

        ``name``: a mesh of an animal (any size, facing any way, standing on four feet with its legs
        apart, all in one object): it gets a skeleton with controls, is bound to it, and moves. ``kind`` is
        the most like it (told from its legs by default); ``forward``, the way it faces, if that comes out
        wrong. Or the name of an animal rigged before, to give it another ``gait``. Without a ``name`` a new
        animal is made to start from: ``height`` at the withers in metres, coat ``colour`` (linear), ``at``.

        ``gait``: one stride as a loop, which goes on for ever; None leaves it still. ``speed`` (m/s),
        ``stride`` (m) and ``frames`` make each other, by default what suits its size. ``in_place``: it stays
        where it is (for games); otherwise its root bone carries it on, its feet planted.

        Returns the armature and, when it was rigged now: the joints found (check them), the controls to pose it
        by, and vertices no bone reached (0 is good); and the action, its frames and speed.
        """
        options: dict[str, Any] = {"name": name, "height": height, "colour": colour, "at": at, "forward": forward}
        moving = {"gait": gait, "speed": speed, "stride": stride, "frames": frames, "in_place": in_place}
        made = call_agent("animal", {
            "kind": kind, "options": {k: list(v) if isinstance(v, tuple) else v for k, v in options.items() if v is not None},
            "moving": {} if gait is None else {k: v for k, v in moving.items() if v is not None}})
        if not isinstance(made, dict):
            raise TypeError(f"expected a dict from Blender, got {type(made).__name__}")
        return cast("dict[str, Any]", made)
