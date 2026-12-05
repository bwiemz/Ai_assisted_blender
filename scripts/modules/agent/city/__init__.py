# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
Cities: road networks (``road_network``: a grid, rings and spokes, or an organic grid, as a
``RoadGraph`` kept as JSON by ``to_dict`` and ``from_dict``), the blocks between their roads
(``blocks``) and the lots a block is cut into (``lots``).

Typical use::

    graph = agent.city.road_network((0, 0, 800, 600), kind="ORGANIC", jitter=0.2, seed=4)
    for k, block in enumerate(agent.city.blocks(graph)):
        for lot in agent.city.lots(block, frontage=12.0, seed=k):
            ...  # a building's footprint, for agent.building.mass(lot, floors=4)
"""

from __future__ import annotations

from .layout import blocks, lots
from .roads import ROAD_KINDS, ROAD_WIDTHS, Road, RoadGraph, road_network

__all__ = ("ROAD_KINDS", "ROAD_WIDTHS", "Road", "RoadGraph", "blocks", "lots", "road_network")
