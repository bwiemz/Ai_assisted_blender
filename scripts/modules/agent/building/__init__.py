# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
Buildings: facades from a split grammar (``evaluate``, rules as JSON-able dicts), built as mesh by
``facade`` in a style from ``STYLES`` or one of your own; whole buildings on a footprint
(``mass``), or ones put together from pieces they share (``modular``, ``pieces``), with interior
cards behind their windows (``interior_cards``); floor plans of rooms and doors (``floor_plan``).

Typical use::

    obj = agent.building.facade(12.0, 14.4, style="VICTORIAN", seed=2)
    cells = json.loads(obj["agent_facade"])["cells"]  # each terminal's rule, rectangle and path
    block = agent.building.mass([(0, 0), (10, 0), (10, 8), (0, 8)], floors=3, roof="MANSARD")
    cards = agent.building.interior_cards(block, depth=3.0)
"""

from __future__ import annotations

from .facade import (
    CELL_ATTRIBUTE,
    MOST_PROJECTION,
    RECORD,
    SLOTS,
    TEXEL_DENSITY,
    TEXTURE_SIZE,
    WALL_DEPTH,
    facade,
)
from .grammar import SPLITS, TERMINALS, Cell, evaluate
from .interior import (
    CARD_ATTRIBUTE,
    CARDS_RECORD,
    DOOR_HEIGHT,
    GLAZED,
    PLAN_RECORD,
    ROOM_ATTRIBUTE,
    WALL_HEIGHT,
    floor_plan,
    interior_cards,
)
from .mass import BUILDING_RECORD, ROOF_KINDS, mass
from .modules import MODULE_RECORD, modular, pieces
from .styles import CORNERS, STYLES

__all__ = (
    "BUILDING_RECORD",
    "CARDS_RECORD",
    "CARD_ATTRIBUTE",
    "CELL_ATTRIBUTE",
    "CORNERS",
    "DOOR_HEIGHT",
    "GLAZED",
    "MODULE_RECORD",
    "MOST_PROJECTION",
    "PLAN_RECORD",
    "RECORD",
    "ROOF_KINDS",
    "ROOM_ATTRIBUTE",
    "SLOTS",
    "SPLITS",
    "STYLES",
    "TERMINALS",
    "TEXEL_DENSITY",
    "TEXTURE_SIZE",
    "WALL_DEPTH",
    "WALL_HEIGHT",
    "Cell",
    "evaluate",
    "facade",
    "floor_plan",
    "interior_cards",
    "mass",
    "modular",
    "pieces",
)
