# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Which landscape is meant, and what in the file is its own, to be taken away with it.

A landscape's own are the objects and collections its record refers to (``_make.keep``), never those that
happen to be called alike: Blender keeps a reference through renaming, saving and appending to another
file, and a copy of an object is not the object referred to. Everything else in its collection is someone
else's, whatever its name, and so is every other landscape.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from typing import Any

import bpy

from ._make import LANDSCAPE, PARTS, parts

__all__ = ("ANEW", "LAYERS", "LOCKS", "MAPS", "PATH", "PATHS", "PATH_OF", "bare", "deleted", "holders", "kept_list",
           "landscapes", "meant", "move_out", "owned", "replaced",
           "terrain_of")

#: The properties of a landscape's collection that hold its locked areas, what was made anew in it (``regions``), and
#: its ground's layers (``layering``).
LOCKS, ANEW, LAYERS = "agent_locks", "agent_regions", "agent_layers"
#: The property of a landscape's collection that says paths were laid or taken away since it was built (``footpaths``); of a
#: footpath, that says how it runs; and of what stands on it, that refers to it.
PATHS, PATH, PATH_OF = "agent_paths", "agent_path", "agent_path_of"
#: The properties that hold the images of the map it was painted from.
MAPS = ("agent_map_land", "agent_map_cover")


def bare(name: str) -> str:
    """A name without the number Blender gives a second one of it."""
    stem, dot, tail = name.rpartition(".")
    return stem if dot and tail.isdigit() and len(tail) == 3 else name


def landscapes() -> list[bpy.types.Collection]:
    """The collections of the file's landscapes."""
    return [c for c in bpy.data.collections if LANDSCAPE in c and c.library is None]


def kept_list(home: bpy.types.Collection, key: str) -> list[dict[str, Any]]:
    """What a landscape's collection holds under ``LOCKS``, ``ANEW`` or ``LAYERS``, the first first."""
    found = json.loads(str(home.get(key, "[]")))
    return found if isinstance(found, list) else []


def holders(home: bpy.types.Collection) -> list[bpy.types.Collection]:
    """The collections, scenes' own among them, that ``home`` is directly in."""
    every = (*(scene.collection for scene in bpy.data.scenes), *bpy.data.collections)
    return [c for c in every if home in c.children.values()]


def meant(which: str | bpy.types.Collection | bpy.types.Object | None) -> bpy.types.Collection:
    """The landscape meant: by its collection, its name, an object of it, or the only one there is."""
    if which is None:
        there = landscapes()
        if len(there) != 1:
            raise ValueError("the file has no landscape" if not there else
                             f"which landscape? The file has {', '.join(repr(c.name) for c in there)}")
        return there[0]
    if isinstance(which, str) and which not in bpy.data.collections:
        which = bpy.data.objects.get(which) or which
    if isinstance(which, bpy.types.Object):
        around = [c for c in landscapes() if which in c.all_objects.values()]
        if not around:
            raise ValueError(f"{which.name!r} is not part of a landscape")
        # One landscape's collection can be inside another's: the one that made it, or the inner.
        return min(around, key=lambda c: (which not in parts(c), len(c.all_objects)))
    home = bpy.data.collections.get(which) if isinstance(which, str) else which
    if home is None or LANDSCAPE not in home:
        raise ValueError(f"no landscape named {which!r}" if home is None else f"{home.name!r} is not a landscape")
    return home


def replaced(name: str) -> bpy.types.Collection | None:
    """
    The one landscape that a new one of ``name`` takes the place of: that of the very name, or else the only
    one that was built as ``name`` and that Blender numbered, the name being taken. None when there is none.

    :raises ValueError: When several were numbered, and none has the name itself.
    """
    named = bpy.data.collections.get(name)
    if named is not None and LANDSCAPE in named and named.library is None:
        return named
    there = [c for c in landscapes() if bare(c.name) == name and c[LANDSCAPE].get("name", name) == name]
    if len(there) > 1:
        raise ValueError(f"which landscape is to be replaced? None is named {name!r}, but there are "
                         f"{', '.join(repr(c.name) for c in there)}; give replace the name of one")
    return there[0] if there else None


def _marked(obj: bpy.types.Object) -> bool:
    """Whether this package left a mark on an object or its data."""
    return any(key.startswith("agent_") for block in (obj, obj.data) if block is not None
               for key in block.keys())  # noqa: SIM118 (a data-block is not iterable)


def _listed(home: bpy.types.Collection) -> tuple[list[bpy.types.Object], list[bpy.types.Collection]]:
    """What is own of a landscape from before records held references, when they held the objects' names: of
    those of a listed name the ones with a mark, as a name alone can have passed to another's object."""
    names = set(home[LANDSCAPE].get("objects", ()))
    objects = [obj for obj in home.all_objects if obj.name in names and _marked(obj)]
    moons = [obj.get("agent_moon") for obj in objects]
    objects += [obj for obj in home.all_objects if obj in moons and obj not in objects]
    groups = [c for c in home.children_recursive
              if LANDSCAPE not in c and len(c.all_objects) and all(obj in objects for obj in c.all_objects)]
    return objects, groups


def owned(home: bpy.types.Collection) -> tuple[list[bpy.types.Object], list[bpy.types.Collection]]:
    """
    The objects and the collections in a landscape that are its own. Not one that was moved out of it, which
    somebody wanted elsewhere, nor one that another landscape has too (a copy of its collection holds the
    same objects).
    """
    if PARTS not in home[LANDSCAPE]:
        return _listed(home)
    others = {part for other in landscapes() if other != home for part in parts(other)}
    own = set(parts(home)) - others
    return [obj for obj in home.all_objects if obj in own], [c for c in home.children_recursive if c in own]


def deleted(home: bpy.types.Collection) -> list[bpy.types.Object]:
    """The landscape's objects somebody deleted: in no collection, and kept in the file only by its record."""
    return [part for part in parts(home) if isinstance(part, bpy.types.Object) and not part.users_collection]


def terrain_of(home: bpy.types.Collection) -> bpy.types.Object | None:
    """A landscape's terrain, whatever it is called now."""
    named = home[LANDSCAPE].get("terrain")  # from before records held references
    if isinstance(named, str):
        return bpy.data.objects.get(named)
    return next((part for part in parts(home) if isinstance(part, bpy.types.Object) and "agent_field" in part), None)


def move_out(home: bpy.types.Collection, own: Iterable[bpy.types.Object], groups: Iterable[bpy.types.Collection]) -> None:
    """Before a landscape goes, with ``own`` and ``groups``: put what others added to it in the collection it is
    in, or the scene's. What is in another collection as well stays there."""
    mine, going = set(own), {home, *groups}
    scene = bpy.context.scene
    to = next((c for c in holders(home) if c not in going), None if scene is None else scene.collection)
    if to is None:
        return
    objects = {obj for group in going for obj in group.objects if obj not in mine and going.issuperset(obj.users_collection)}
    inner = {c for group in going for c in group.children if c not in going and going.issuperset(holders(c))}
    for obj in objects:
        to.objects.link(obj)
    for c in inner:
        to.children.link(c)
