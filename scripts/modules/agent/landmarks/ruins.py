# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Ruins: of a landmark, or of any building there is. What falls lies where it fell, and things grow over it.
"""

from __future__ import annotations

import time
import zlib
from typing import Any, cast

import bpy
import numpy as np

from .._numbers import number, shown, whole
from .._result import returns
from .._things import PIECE, THINGS, read, thing_of
from ..landscape._make import all_or_nothing
from ._down import called_after, come_down
from ._looks import drop_unused

__all__ = ("WHOLE", "ruin")

#: The property of a ruined object that holds the mesh it had when it was whole.
WHOLE = "agent_whole"
#: On what lies about a ruin and grows on it: the ruined object.
OF = "agent_ruin_of"
#: On a ruined object: what its mesh was like when it was made, to tell whether it was edited since.
_MARK = "agent_ruin_mark"


def _open_edges(mesh: bpy.types.Mesh) -> int:
    """How many edges have an odd number of faces: a solid's edges have two."""
    edge = np.empty(len(mesh.loops), dtype=np.int32)
    mesh.loops.foreach_get("edge_index", edge)
    return int((np.bincount(edge, minlength=len(mesh.edges)) % 2 == 1).sum())


def _mark(mesh: bpy.types.Mesh) -> str:
    co = np.empty(3 * len(mesh.vertices), dtype=np.float32)
    mesh.vertices.foreach_get("co", co)
    return f"{len(mesh.vertices)}/{len(mesh.polygons)}/{zlib.crc32(co.tobytes()):08x}"


@returns("object", "ruin", "overgrown", "about", "seconds")
def ruin(obj: bpy.types.Object | str, amount: float = 0.5, *, overgrown: float = 0.4, seed: int | None = None,
         force: bool = False) -> dict[str, Any]:
    """
    Let a building fall into ruin: its roof goes first, then its walls, in courses of stone; the stones lie where they fell,
    and ivy, grass and bushes grow over it.

    Works on what the building tools make, a town's or a village's house too, and on any mesh made of closed solids. The
    whole building is kept: another ``amount`` starts from it again, and 0 with ``overgrown`` 0 brings it back as it was. A
    BUILDING or a LANDMARK of ``agent.create`` keeps these as its settings ``ruin`` and ``overgrown``.

    :param obj: The building, an object or its name. Join one of several objects first (``agent.parts.join``).
    :param amount: How much of it has come down: 0.2 has holes in its roof, 0.5 is walls and rubble, 1 little more than its
        plan on the ground.
    :param overgrown: How much grows on it, 0 to 1; its stones are as mossy.
    :param seed: Another number, another ruin; by default 0. A thing of ``agent.create`` falls by its own.
    :param force: Make a ruin anew though its mesh was edited by hand since, which loses those edits.
    :return: The ``object``, and the names of what lies and grows ``about`` it, its children.
    :raises TypeError: For something that is no mesh object.
    :raises ValueError: For an unknown object, one that is being edited or not made of closed solids, a ruin that you
        edited (without ``force``), or a number out of range. On an error nothing is changed.
    """
    began = time.perf_counter()
    found = bpy.data.objects.get(obj) if isinstance(obj, str) else obj
    if found is None:
        raise ValueError(f"obj: there is no object {obj!r}")
    if not isinstance(cast(object, found), bpy.types.Object) or not isinstance(found.data, bpy.types.Mesh):
        raise TypeError(f"obj must be a mesh object or its name, not {shown(obj)}")
    much, green = number(amount, "amount", low=0.0, high=1.0), number(overgrown, "overgrown", low=0.0, high=1.0)
    start = 0 if seed is None else whole(seed, "seed", low=0)
    root = thing_of(found)
    record = None if root is None else read(root)
    if root is not None and record is not None and any(each.key == "ruin" for each in THINGS[record["kind"]].settings):
        if seed is not None:
            raise ValueError(f"seed: {root.name!r} falls by its own seed; agent.create.change sets it")
        from ..create import change  # which loads this package's builders

        name = change(root, {"ruin": much, "overgrown": green}, force=force)["object"]
        about = [each.name for each in bpy.data.objects[name].children if each.get(PIECE) is not None]
        return {"object": name, "ruin": much, "overgrown": green, "about": about,
                "seconds": round(time.perf_counter() - began, 2)}
    if found.mode != 'OBJECT':
        mode = found.mode.replace("_", " ").title()
        raise ValueError(f"obj: {found.name!r} is in {mode} Mode; go to Object Mode first")
    kept = found.get(WHOLE)
    last = found.data
    before = kept if isinstance(kept, bpy.types.Mesh) else last
    if before != last and not force and found.get(_MARK) != _mark(last):
        raise ValueError(f"obj: {found.name!r} was edited by hand since it fell; making it anew loses that "
                         "(force=True does it)")
    holes = _open_edges(before)
    if holes:
        raise ValueError(f"obj: {found.name!r} has {holes} open edges, and only closed solids fall into ruin: a wall needs "
                         "its thickness. agent.checkup closes holes")
    old = [each for each in found.children if OF in each]
    made: list[bpy.types.Object] = []
    with all_or_nothing():
        if much > 0.0 or green > 0.0:
            home = next(iter(found.users_collection), None) or bpy.context.collection
            mesh, made = come_down(found.name, before, much, green, start, home)
            for each in made:
                each[OF] = found
                each.parent = found
            found.data = mesh
            found[WHOLE], found[_MARK] = before, _mark(mesh)
        else:
            found.data = before
            for key in (WHOLE, _MARK):
                if key in found:
                    del found[key]
    data = [each.data for each in old if each.data is not None]
    bpy.data.batch_remove(old)
    bpy.data.batch_remove([block for block in {*data, *([] if last == before else [last])} if block.users == 0])
    called_after(made, found.name, found.name)
    drop_unused()
    return {"object": found.name, "ruin": much, "overgrown": green, "about": [each.name for each in made],
            "seconds": round(time.perf_counter() - began, 2)}
