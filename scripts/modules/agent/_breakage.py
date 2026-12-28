# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""What things are made of when they break (``KINDS``), and the ways to break them (``WAYS``)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

__all__ = (
    "KINDS",
    "MADE_OF",
    "PIECE",
    "RECORD",
    "WAYS",
    "WHOLE",
    "Kind",
    "Way",
    "kind_of_words",
)

#: On the empty that holds something broken: how it was broken, as JSON.
RECORD = "agent_broken"
#: On each piece: its number.
PIECE = "agent_broken_piece"
#: On the copy of a thing that is seen until it breaks.
WHOLE = "agent_broken_whole"
#: On a material: the kind it is, where that is known; "" for one that says nothing.
MADE_OF = "agent_made_of"


@dataclass(frozen=True)
class Kind:
    """
    What something is made of.

    :ivar density: Kilograms in a cubic metre.
    :ivar tough: The blow (N s) that breaks a square metre of it.
    :ivar hold: The weight (N) a square metre of it carries before it gives way.
    :ivar pattern: How it breaks: ``LUMPS``, ``WEB`` (cracks that run out from where it was hit, for sheets),
        ``BRICKS`` (along the joints of a wall), ``SPLINTERS`` (along the grain), or ``WHOLE`` (not at all: it
        only comes apart into the parts it was made of).
    :ivar rough: How uneven the broken faces are, 0 to 1.
    :ivar inside: How much of the broken face's colour is ``colour``, and not that of the outside.
    :ivar solid: A surface of it that is not closed is of something solid, and not of something hollow.
    :ivar words: Words in the name of a material that mean this.
    """

    label: str
    note: str
    icon: str
    density: float
    tough: float
    hold: float
    pattern: str = "LUMPS"
    rough: float = 0.0
    friction: float = 0.7
    bounce: float = 0.1
    inside: float = 0.0
    colour: tuple[float, float, float] = (0.5, 0.5, 0.5)
    solid: bool = False
    words: tuple[str, ...] = ()


KINDS: dict[str, Kind] = {
    "STONE": Kind("Stone", "Rock and masonry: rough lumps of every size", 'MESH_ICOSPHERE', 2600.0, 9000.0, 1.8e6,
                  rough=0.75, inside=0.25, colour=(0.42, 0.4, 0.37), solid=True,
                  words=("stone", "rock", "boulder", "granite", "marble", "basalt", "sandstone", "cliff", "cobbles",
                         "cobblestones", "statue")),
    "CONCRETE": Kind("Concrete", "Concrete and plaster: slabs and lumps, grey inside", 'MESH_CUBE', 2400.0, 8000.0, 2.2e6,
                     rough=0.5, inside=0.7, colour=(0.33, 0.32, 0.3), solid=True,
                     words=("concrete", "cement", "plaster", "stucco", "facade", "wall", "pavement", "asphalt", "roof",
                            "render")),
    "BRICKS": Kind("Bricks", "A wall that breaks along its bricks, with toothed edges", 'MOD_BUILD', 1900.0, 5000.0,
                   9.0e5, "BRICKS", inside=0.6, colour=(0.38, 0.14, 0.08), solid=True,
                   words=("brick", "bricks", "brickwork")),
    "GLASS": Kind("Glass", "Panes crack in a web around the blow, the rest breaks into sharp shards", 'MOD_THICKNESS',
                  2500.0, 900.0, 4.0e5, "WEB", friction=0.35, bounce=0.15,
                  words=("glass", "window", "windows", "pane", "panes", "windscreen", "mirror", "crystal")),
    "CERAMIC": Kind("Ceramic", "Pots, vases, plates and tiles: shards with clean edges", 'MESH_UVSPHERE', 2300.0, 1100.0,
                    6.0e5, rough=0.12, friction=0.5, bounce=0.15, inside=0.85, colour=(0.62, 0.5, 0.4),
                    words=("ceramic", "porcelain", "china", "clay", "pottery", "terracotta", "earthenware", "pot", "vase",
                           "tile", "tiles", "plate")),
    "WOOD": Kind("Wood", "Boards and beams snap across the grain into splinters", 'OUTLINER_OB_FORCE_FIELD', 600.0,
                 11000.0, 2.0e6, "SPLINTERS", rough=1.0, friction=0.6, bounce=0.15, inside=0.65, colour=(0.52, 0.33, 0.17), solid=True,
                 words=("wood", "wooden", "oak", "pine", "walnut", "birch", "teak", "mahogany", "ash", "beech", "cherry",
                        "plank", "planks", "board", "boards", "timber", "crate", "barrel", "log", "bark", "plywood",
                        "frame", "frames", "door", "furniture")),
    "ICE": Kind("Ice", "Clear blocks with smooth faces that slide far", 'FREEZE', 920.0, 1500.0, 4.0e5, rough=0.1,
                friction=0.08, bounce=0.1, solid=True, words=("ice", "icicle", "frozen")),
    "METAL": Kind("Metal", "Does not shatter: comes apart into the parts it was made of", 'META_CUBE', 3000.0, 4.0e4,
                  2.0e7, "WHOLE", friction=0.45, bounce=0.2,
                  words=("metal", "steel", "iron", "copper", "brass", "bronze", "gold", "silver", "chrome", "aluminium",
                         "aluminum", "zinc", "lead", "tin", "sign", "rail", "railing", "car")),
    "SOFT": Kind("Soft", "Cloth, leather and rubber: does not shatter, only comes off", 'MATCLOTH', 150.0, 2.0e4, 1.0e6,
                 "WHOLE", friction=0.9, bounce=0.05,
                 words=("cloth", "fabric", "wool", "linen", "cotton", "leather", "rubber", "velvet", "silk", "carpet",
                        "cushion", "paper", "pages", "leaf", "leaves", "plant", "soil", "plastic", "skin", "hair")),
}


@dataclass(frozen=True)
class Way:
    """A way to break something."""

    label: str
    note: str
    icon: str


WAYS: dict[str, Way] = {
    "HIT": Way("Hit", "Something strikes it at one place: a hole, and whatever that held up comes down", 'PARTICLE_POINT'),
    "BLAST": Way("Blast", "It is blown apart from one place outward", 'FORCE_FORCE'),
    "DROP": Way("Drop", "It falls and breaks where it lands", 'SORT_ASC'),
    "COLLAPSE": Way("Collapse", "It gives way at the bottom and comes down on itself", 'TRIA_DOWN_BAR'),
    "RAM": Way("Ram", "An animated object drives through it, such as a ball or a car", 'AUTO'),
}


def kind_of_words(words: Sequence[str]) -> str | None:
    """
    The kind that the words of a name, in their order, speak of; None when they do not. The last one that says
    anything counts: a "wall glass" is glass, and a "glass wall" a wall.
    """
    return next((name for word in reversed(words) for name, kind in KINDS.items() if word in kind.words), None)
