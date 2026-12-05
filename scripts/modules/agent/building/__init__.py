# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
Buildings: facades from a split grammar (``evaluate``, rules as JSON-able dicts), built as mesh by
``facade`` in a style from ``STYLES`` or one of your own.

Typical use::

    obj = agent.building.facade(12.0, 14.4, style="VICTORIAN", seed=2)
    cells = json.loads(obj["agent_facade"])["cells"]  # each terminal's rule, rectangle and path
"""

from __future__ import annotations

from .facade import (
    CELL_ATTRIBUTE,
    MOST_PROJECTION,
    RECORD,
    SLOTS,
    TEXEL_DENSITY,
    TEXTURE_SIZE,
    facade,
)
from .grammar import SPLITS, TERMINALS, Cell, evaluate
from .styles import STYLES

__all__ = (
    "CELL_ATTRIBUTE",
    "MOST_PROJECTION",
    "RECORD",
    "SLOTS",
    "SPLITS",
    "STYLES",
    "TERMINALS",
    "TEXEL_DENSITY",
    "TEXTURE_SIZE",
    "Cell",
    "evaluate",
    "facade",
)
