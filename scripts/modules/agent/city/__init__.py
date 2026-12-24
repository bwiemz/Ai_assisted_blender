# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
Cities: road networks (``road_network``: a grid, rings and spokes, or streets grown from the
centre, as a ``RoadGraph`` kept as JSON by ``to_dict`` and ``from_dict``), the blocks between their roads
(``blocks``) and the lots a block is cut into (``lots``); terrain levelled for the roads
(``conform_terrain``), road, sidewalk and marking meshes (``road_mesh``), street furniture
(``furniture``), bridges and railways (``bridge``, ``rail``) and a building on every lot
(``populate``).

Typical use::

    graph = agent.city.road_network((0, 0, 800, 600), kind="ORGANIC", seed=4)
    for k, block in enumerate(agent.city.blocks(graph)):
        for lot in agent.city.lots(block, frontage=12.0, seed=k):
            ...  # a building's footprint, for agent.building.mass(lot, floors=4)
    roads, sidewalks, markings = agent.city.road_mesh(graph)
"""

from __future__ import annotations

from .layout import blocks, lots
from .meshes import (
    CITY_RECORD,
    FURNITURE_RULES,
    RAIL_SLOTS,
    bridge,
    conform_terrain,
    furniture,
    populate,
    rail,
    road_mesh,
)
from .roads import ROAD_KINDS, ROAD_WIDTHS, Road, RoadGraph, road_network

__all__ = (
    "CITY_RECORD",
    "FURNITURE_RULES",
    "RAIL_SLOTS",
    "ROAD_KINDS",
    "ROAD_WIDTHS",
    "Road",
    "RoadGraph",
    "blocks",
    "bridge",
    "conform_terrain",
    "furniture",
    "lots",
    "populate",
    "rail",
    "road_mesh",
    "road_network",
)
