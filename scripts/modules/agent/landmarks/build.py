# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Making a landmark: built whole, then as old and as overgrown as is wanted.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any, cast

import bpy
import numpy as np
from mathutils import Matrix

from .._numbers import number, shown, whole
from .._result import returns
from ..landscape._make import all_or_nothing
from ..schema import suggest
from ._breaking import broken
from ._down import settle_down
from ._looks import USUAL, drop_unused, for_slots
from ._masonry import Masonry, dressed, slots_of
from .kinds import KINDS

__all__ = ("build", "kind_of", "make")


def build(kind: str, *, size: float = 1.0, ruin: float = 0.0, overgrown: float = 0.0, seed: int = 0,
          name: str | None = None) -> bpy.types.Collection:
    """
    A landmark standing on the world's origin, its front to -Y, in a new collection that is in no other yet. Its first
    object is the landmark; the others, its children, are what lies about it and grows on it.

    The settings are ``make``'s.
    """
    label = kind_of(kind)
    entry = KINDS[label]
    times = number(size, "size", low=0.1, high=10.0)
    old, green = number(ruin, "ruin", low=0.0, high=1.0), number(overgrown, "overgrown", low=0.0, high=1.0)
    start = whole(seed, "seed", low=0)
    title = label.replace("_", " ").title() if name is None else name
    if not isinstance(cast(object, title), str) or not title.strip():
        raise ValueError(f"name must be a non-empty string, not {shown(name)}")
    with all_or_nothing():
        drop_unused()
        collection = bpy.data.collections.new(title)
        b = Masonry()
        try:
            entry.build(b, np.random.default_rng((start, 70)))
        except BaseException:
            b.free()
            raise
        obj = b.finish(collection.name, (), collection)
        mesh: Any = obj.data
        if times != 1.0:
            mesh.transform(Matrix.Scale(times, 4))
        looks = {**USUAL, **entry.looks}
        fell = broken(mesh, old, start, masonry=[slot for slot, (look, _) in looks.items()
                                                 if look in ("BRICKS", "STONE", "PLASTER")])
        obj.data = fell.mesh
        bpy.data.meshes.remove(mesh)
        fell.mesh.name = collection.name
        used = np.unique(slots_of(fell.mesh)).tolist()
        for material in for_slots(label.replace("_", " ").title(), entry.looks, old, green, used):
            fell.mesh.materials.append(material)
        _ = dressed(obj)
        for each in settle_down(fell.mesh, collection.name, fell, old, green, start, collection, fell.mesh.materials[0]):
            each.parent = obj
    return collection


@returns("object", "kind", "size", "height", "about", "seconds")
def make(kind: str, *, at: Sequence[float] | None = None, turn: float = 0.0, size: float = 1.0, ruin: float = 0.0,
         overgrown: float = 0.0, seed: int = 0, name: str | None = None) -> dict[str, Any]:
    """
    Make a landmark, in a collection of its own. ``agent.create.change`` changes its settings later.

    :param kind: One of ``KINDS``: WATCHTOWER, CASTLE, TEMPLE, CHAPEL, STONE_CIRCLE, AQUEDUCT, OBELISK, LIGHTHOUSE, WINDMILL,
        TORII, PAGODA, GATE or PYRAMID.
    :param at: Where it stands; by default at the 3D cursor.
    :param turn: Which way its front looks, degrees: 0 is to -Y, 90 to +X.
    :param size: Times its own size (``KINDS`` has how tall and wide each is).
    :param ruin: How much of it has come down, 0 to 1 (see ``ruin``).
    :param overgrown: How much grows on it, 0 to 1.
    :param seed: Another number, another one of the kind, and another ruin.
    :param name: The collection's and the object's name.
    :return: The ``object``, its ``height`` as it stands (metres), and the names of what lies ``about`` it, its children.
    :raises TypeError: For an argument of the wrong type.
    :raises ValueError: For an unknown kind or a number out of range. Nothing is made then.
    """
    from ..create import make as create  # which loads this package's builders

    label = kind_of(kind)
    heading = number(turn, "turn")
    made = create("LANDMARK", {"kind": label, "size": size, "ruin": ruin, "overgrown": overgrown, "seed": seed}, at=at,
                  name=name)
    obj = bpy.data.objects[made["object"]]
    obj.rotation_euler.z = math.radians(heading)
    bpy.context.view_layer.update()
    return {"object": obj.name, "kind": label, "size": made["settings"]["size"], "height": round(_height(obj), 2),
            "about": [each.name for each in obj.children], "seconds": made["seconds"]}


def _height(obj: bpy.types.Object) -> float:
    return max((corner[2] for corner in obj.bound_box), default=0.0)


def kind_of(kind: object) -> str:
    """The name of a kind in ``KINDS``, checked."""
    label = str(kind).upper()
    if label not in KINDS:
        raise ValueError(f"unknown landmark {shown(kind)}{suggest(label, KINDS)}; kinds: {', '.join(KINDS)}")
    return label
