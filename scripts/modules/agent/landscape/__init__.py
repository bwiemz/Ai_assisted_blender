# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
Landscapes: mountains, canyons, volcanoes, islands and coasts, with rivers, waterfalls, lakes,
caves, biomes and what grows in them, roads, villages and footpaths, seasons and the time of day.

``build`` makes a whole one in a call::

    made = agent.landscape.build("ALPINE", size=800, climate="BOREAL", rivers=4, waterfalls=3, caves=2, seed=7)

or one after a map (``painted``), what is where as shapes or a picture::

    agent.landscape.build(painted=[{"what": "MOUNTAINS", "at": (-120, 150), "radius": 95},
                                   {"what": "RIVER", "path": [(-60, 150), (70, 40), (90, -130)]},
                                   {"what": "VILLAGE", "at": (110, -40), "radius": 40}])

``regenerate`` makes one part of it anew and leaves the rest exactly as it is; what you ``lock`` stays too::

    agent.landscape.lock({"at": (40, 60), "radius": 50}, name="Old wood")
    agent.landscape.regenerate("MOUNTAINS", {"at": (-120, 150), "radius": 95})

``layer`` lays hills, valleys or terraces over the ground, or what you sculpt, to turn off, weaken or take away later::

    agent.landscape.layer("Crater", "LOWER", {"at": (60, 80), "radius": 45}, height=12)
    agent.landscape.change_layer("Crater", strength=0.5)

``path`` lays footpaths over it, to its caves, falls and summits or where you say, with steps, stepping stones and
footbridges where they need them; ``walk`` tells where a character can walk, and what is cut off::

    agent.landscape.path(count=4)
    agent.landscape.path("Old Tower", start="Village")
    agent.landscape.walk()["cut_off"]

``extend`` builds another at its side, edge to edge with it, that runs on from it: ground, rivers, roads and sea::

    agent.landscape.extend("EAST", "HILLS")

``survey`` says which biomes meet that never do in nature and which plants stand where they cannot, and puts them right::

    agent.landscape.survey(fix=True)["misplaced"]

``change`` builds it again with other settings; ``season`` and ``daylight`` set the time of the year and
the day at once, and can be keyframed.

The steps are there to use alone, on grids (``terrain.Heightfield``) until the last:

- ``terrain.generate`` and ``terrain.erode`` shape the land; ``ground.crags`` breaks up its steeps.
- ``rivers.carve`` works rivers, lakes and waterfalls into it; ``water.build`` makes their surfaces.
- ``biomes.cover`` lays the biomes of a climate on it, or those you name; ``biomes.plant`` says what
  stands where; ``plants.place`` puts it there. With ``ecology`` they mind their neighbours.
- ``roads.settle`` lays out villages and roads and levels the land for them; ``roads.build`` makes them.
- ``painted.sketch`` makes the land a map shows.
- ``caves.dig`` digs a cave under it, or one that stands alone.
- ``make_land`` does all but making it in the file; ``export`` writes that for a game engine.
"""

from . import (
    assemble,
    biomes,
    caves,
    footpaths,
    ground,
    layering,
    painted,
    plants,
    regions,
    rivers,
    roads,
    seasons,
    sky,
    surveying,
    tiling,
    walking,
    water,
)
from .assemble import (
    DETAIL,
    Land,
    at_stake,
    build,
    change,
    export,
    make_land,
    read,
    remove,
    replaced,
    sculpted,
    settings_of,
)
from .biomes import BIOMES, CLIMATES, Biome, Plant
from .caves import dig
from .footpaths import path, paths, places, remove_path
from .layering import change_layer, layer, layers, remove_layer
from .painted import LEGEND
from .regions import lock, locks, regenerate, unlock
from .rivers import carve
from .roads import settle
from .seasons import SEASONS
from .sky import daylight, season
from .surveying import survey
from .tiling import extend, tiles
from .walking import walk

__all__ = (
    "BIOMES",
    "CLIMATES",
    "DETAIL",
    "LEGEND",
    "SEASONS",
    "Biome",
    "Land",
    "Plant",
    "assemble",
    "at_stake",
    "biomes",
    "build",
    "carve",
    "caves",
    "change",
    "change_layer",
    "daylight",
    "dig",
    "export",
    "extend",
    "footpaths",
    "ground",
    "layer",
    "layering",
    "layers",
    "lock",
    "locks",
    "make_land",
    "painted",
    "path",
    "paths",
    "places",
    "plants",
    "read",
    "regenerate",
    "regions",
    "remove",
    "remove_layer",
    "remove_path",
    "replaced",
    "rivers",
    "roads",
    "sculpted",
    "season",
    "seasons",
    "settings_of",
    "settle",
    "sky",
    "survey",
    "surveying",
    "tiles",
    "tiling",
    "unlock",
    "walk",
    "walking",
    "water",
)
