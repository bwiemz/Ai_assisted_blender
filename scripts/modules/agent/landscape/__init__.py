# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
Landscapes: mountains, canyons, volcanoes, islands and coasts, with rivers, waterfalls, lakes,
caves, biomes and what grows in them.

``build`` makes a whole one in a call::

    made = agent.landscape.build("ALPINE", size=800, climate="BOREAL", rivers=4, waterfalls=3, caves=2, seed=7)

The steps are there to use alone, on grids (``terrain.Heightfield``) until the last:

- ``terrain.generate`` and ``terrain.erode`` shape the land; ``ground.crags`` breaks up its steeps.
- ``rivers.carve`` works rivers, lakes and waterfalls into it; ``water.build`` makes their surfaces.
- ``biomes.cover`` lays the biomes of a climate on it, or those you name; ``biomes.plant`` says what
  stands where; ``plants.place`` puts it there.
- ``caves.dig`` digs a cave under it, or one that stands alone.
- ``make_land`` does all but making it in the file; ``export`` writes that for a game engine.
"""

from . import assemble, biomes, caves, ground, plants, rivers, water
from .assemble import DETAIL, Land, build, export, make_land, read, remove
from .biomes import BIOMES, CLIMATES, Biome, Plant
from .caves import dig
from .rivers import carve

__all__ = (
    "BIOMES",
    "CLIMATES",
    "DETAIL",
    "Biome",
    "Land",
    "Plant",
    "assemble",
    "biomes",
    "build",
    "carve",
    "caves",
    "dig",
    "export",
    "ground",
    "make_land",
    "plants",
    "read",
    "remove",
    "rivers",
    "water",
)
