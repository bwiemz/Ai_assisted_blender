# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""
Materials to make, put on things and change in the connected Blender (``agent.materials``), as its Materials
panel does.
"""

__all__ = (
    "register",
)

from typing import Any, cast

from mcp.server.fastmcp import FastMCP  # pylint: disable=import-error,no-name-in-module
from mcp.types import ToolAnnotations  # pylint: disable=import-error,no-name-in-module

from blmcp.tools_helpers.agent_call import call_agent


def register(mcp: FastMCP) -> None:
    @mcp.tool(annotations=ToolAnnotations(title="Agent: Material", destructiveHint=False))
    def agent_material(
        kind: str | None = None,
        settings: dict[str, Any] | None = None,
        objects: list[str] | None = None,
        material: str | None = None,
        photo: str | None = None,
        width: float = 1.0,
        corners: list[tuple[float, float]] | None = None,
        slot: int | None = None,
        faces: list[int] | None = None,
        name: str | None = None,
    ) -> dict[str, Any]:
        """
        Put a finished material on objects, or change one: worn or rusty metal, chipped paint, mossy
        stone, wet wood, planks, bricks, cobbles, tiles, concrete, plaster, cloth, leather, glass, ice,
        earth, sand, lava. No UV map or picture is needed, sizes are in metres, and they show the same in
        EEVEE and Cycles. The user has the same materials, with the same settings, in the Materials panel.

        With nothing given: every kind with its settings, and the ready ones. Any kind takes ``dirt``,
        ``dust``, ``moss``, ``wet`` and ``snow`` (0 to 1), ``size``, ``depth`` (its relief) and ``seed``.

        ``kind``: make one, ready (``MOSSY_STONE``, ``WORN_PAINT``, ``WET_WOOD``, ``OLD_BRICKS`` ...) or plain
        (``STONE``, ``METAL``, ``PLANKS`` ...), with ``settings`` over its own, on ``objects``: all of each, or only a
        ``slot`` (its number) or some ``faces`` (of one mesh). ``name``: what to call it.

        ``photo``: make one of a photo of a surface instead (a file on Blender's computer): its light is evened out, its
        edges made to meet, its relief guessed. ``width``: how many metres it shows across. ``corners``:
        look at the photo, and if it was taken from the side give four places (x, y; 0 to 1 from its top left) that
        are a rectangle in life, clockwise from the top left. ``notes`` says what a better photo would mend.

        ``material``: change that one by ``settings`` wherever it is in use, or put it on ``objects`` too; with
        neither, its settings as they are.

        For a game engine, bake it to pictures: ``agent.materials.to_pictures(obj, out_dir=...)``.
        """
        made = call_agent("material", {"kind": kind, "settings": settings, "objects": objects, "material": material,
                                       "photo": photo, "width": width, "corners": corners, "slot": slot, "faces": faces,
                                       "name": name})
        if not isinstance(made, dict):
            raise TypeError(f"expected a dict from Blender, got {type(made).__name__}")
        return cast("dict[str, Any]", made)
