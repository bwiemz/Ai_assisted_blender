# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
Styles of whole places, kept to be used again: how the houses are built and coloured, how the
streets run, and the land it all stands in.

A place's style is a building's style (``agent.building.styles``) that knows more, so its name goes
wherever a building's style does: ``building.facade`` and ``mass``, ``city.town`` and ``populate``,
a landscape's ``house_style``, and the Create panel. ``THEMES`` are there from the start. Your own
are JSON files in a folder (``folder``), one each, to be shared as files; one that was used is also
kept in the .blend file, for whoever opens that without your folder.

Typical use::

    agent.create.make("TOWN", {"style": "MEDITERRANEAN"})   # its streets, trees and heights with it
    agent.landscape.build(**agent.themes.settings("MEDITERRANEAN", "LANDSCAPE"), size=800)

    # From something made, its colours and settings changed until they were right:
    agent.themes.capture(bpy.context.object, "Harbour", about="Blue shutters, white walls")
    # Or written out, on top of another:
    agent.themes.save({"name": "Ash Town", "based_on": "TIMBER_FRAMED", "floors": [1, 2],
                       "colours": {"wall": ["#5B5754", "#6B6460"], "roof": "#2B2624"},
                       "town": {"tree": "DEAD_TREE"}, "land": {"kind": "VOLCANO", "biomes": ["VOLCANIC"]}})
"""

from __future__ import annotations

__all__ = ("FOR", "KEEPS", "THEMES", "capture", "carry", "describe", "find", "folder", "names", "remove", "save", "settings", "take",
           "write")

from .._styles import THEMES, carry, find, folder, names
from .capture import capture
from .library import FOR, KEEPS, describe, remove, save, settings, take, write
