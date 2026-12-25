# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""
Styles of whole places in the connected Blender (``agent.themes``): what a town, its buildings and a
landscape's villages are made in.
"""

__all__ = (
    "register",
)

from typing import Any, Literal, cast

from mcp.server.fastmcp import FastMCP  # pylint: disable=import-error,no-name-in-module
from mcp.types import ToolAnnotations  # pylint: disable=import-error,no-name-in-module

from blmcp.tools_helpers.agent_call import call_agent


def register(mcp: FastMCP) -> None:
    @mcp.tool(annotations=ToolAnnotations(title="Agent: Styles", destructiveHint=False))
    def agent_styles(
        name: str | None = None,
        style: dict[str, Any] | None = None,
        things: list[str] | None = None,
        about: str | None = None,
        where: Literal["FOLDER", "FILE"] = "FOLDER",
        replace: bool = False,
    ) -> dict[str, Any]:
        """
        The styles places are made in, to use one everywhere in a project or to keep one of the user's own.
        A style's name is the ``style`` of ``agent_create``'s TOWN, BUILDING, MODULAR_BUILDING and BUILDING_KIT and
        the ``house_style`` of ``agent_landscape``.

        With nothing given: every style, what it is like and what it says something of. ``name`` alone: that one as
        it is written, and the settings it gives each kind of thing (``settings``: for LANDSCAPE, what to give
        ``agent_landscape``).

        To keep one, give ``name`` and either:

        - ``things``: names of a town, building, landscape or their collections in the file, whose settings and present
          colours and materials it takes. Make one, change it until the user likes it, then keep it.
        - ``style``: written out. The shortest is based on another:
          ``{"based_on": "TIMBER_FRAMED", "colours": {"wall": ["#5B5754", "#6B6460"], "roof": "#2B2624"}, "floors":
          [1, 2], "town": {"tree": "DEAD_TREE"}, "land": {"kind": "VOLCANO"}}``. ``colours`` may name wall, trim, glass,
          frame, sign, roof, street, pavement and yard: a colour, several that houses pick from, a material's name
          (``agent_material``), or ``{"colour": "#FF2D7E", "glow": 5}``. A new sort of facade has ``start`` and
          ``rules`` too (``agent.building.evaluate``; look at another's first).

        ``about``: what it is like, in a line. ``where``: FOLDER keeps it for every file, FILE in this .blend file alone.
        ``replace``: put it in the place of the user's own one of that name: ask first. Its facades are tried before it
        is kept, so an error says what cannot be built, and ``too_narrow`` lists the house widths it cannot have.
        """
        made = call_agent("styles", {"name": name, "style": style, "things": things, "about": about, "where": where,
                                     "replace": replace})
        if not isinstance(made, dict):
            raise TypeError(f"expected a dict from Blender, got {type(made).__name__}")
        return cast("dict[str, Any]", made)
