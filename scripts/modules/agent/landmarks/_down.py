# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
A building come down: what stands of it, and what lies about it and grows on it.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from typing import cast

import bpy
import numpy as np
from mathutils import Matrix

from ._breaking import Broken, broken, rubble, sampled
from ._growing import ivy, undergrowth
from ._looks import USUAL, aged
from ._masonry import SLOTS, Floats, bared, dressed, slot_of, slots_of

__all__ = ("called_after", "come_down", "settle_down")

#: What the ground of dust and earth between the stones is.
_DUST = ("EARTH", {"colour": (0.2, 0.17, 0.13), "dark": (0.1, 0.082, 0.06), "stones": 0.6, "lumps": 0.6})


def settle_down(mesh: bpy.types.Mesh, name: str, fell: Broken, amount: float, overgrown: float, seed: int,
                collection: bpy.types.Collection, stone: bpy.types.Material | None) -> list[bpy.types.Object]:
    """
    What lies about a thing that has come down and grows on it, as new objects in the frame of its ``mesh``, which stands on
    z = 0: the rubble, ivy, and what plants there are.
    """
    made: list[bpy.types.Object] = []
    heap = rubble(f"{name} Rubble", fell, amount, 0.0, seed) if amount > 0.0 else None
    if heap is not None:
        heap.name = f"{name} Rubble"
        stones = bpy.data.objects.new(f"{name} Rubble", heap)
        collection.objects.link(stones)
        look = stone or aged("Rubble Stone", USUAL["stone"], amount, overgrown)
        heap.materials.append(look)
        heap.materials.append(aged("Rubble Earth", _DUST, 0.0, overgrown))
        made.append(stones)
    if overgrown > 0.0:
        leaves = ivy(f"{name} Ivy", mesh, overgrown, 0.0, seed, collection)
        if leaves is not None:
            made.append(leaves)
        made += undergrowth(name, _soil(mesh, heap, seed), overgrown, seed, collection)
    return made


def called_after(about: Iterable[bpy.types.Object], was: str, name: str) -> None:
    """Call what lies about a ruin that was called ``was`` after its ``name``, now that no older ones have those names."""
    for obj in about:
        for block in (obj, obj.data):
            if block is not None and block.name.startswith(f"{was} "):
                block.name = name + re.sub(r"\.\d{3,}$", "", block.name[len(was):])


def _soil(mesh: bpy.types.Mesh, heap: bpy.types.Mesh | None, seed: int) -> Floats:
    """Where plants find earth: on the heaps, and along the foot of the walls."""
    rng = np.random.default_rng((seed, 83))
    found: list[Floats] = []
    if heap is not None:
        points, normals, slot, _, _ = sampled(heap, 0.4, 6000, rng)
        found.append(points[(slot == 1) & (normals[:, 2] > 0.5) & (points[:, 2] > 0.0)])
    points, normals, _, _, _ = sampled(mesh, 0.3, 60_000, rng)
    foot = (np.abs(points[:, 2] - 0.5) < 0.6) & (np.abs(normals[:, 2]) < 0.5)
    beside = points[foot] + normals[foot] * rng.gamma(1.6, 0.45, (int(foot.sum()), 1))
    beside[:, 2] = 0.0
    found.append(beside)
    return np.concatenate(found)


def _slotted(mesh: bpy.types.Mesh) -> tuple[bpy.types.Mesh, dict[int, bpy.types.Material | None]]:
    """A copy of a mesh with its faces in our slots, by what its materials are called, and what material was in each."""
    copy = cast(bpy.types.Mesh, mesh.copy())
    bared(copy)
    names = [slot_of("" if each is None else each.name) for each in mesh.materials] or ["stone"]
    slots = np.array([SLOTS.index(name) for name in names], dtype=np.int32)
    copy.polygons.foreach_set("material_index", slots[np.minimum(slots_of(mesh), len(slots) - 1)])
    copy.update()
    first: dict[int, bpy.types.Material | None] = {}
    for k, slot in enumerate(slots.tolist()):
        _ = first.setdefault(slot, mesh.materials[k] if k < len(mesh.materials) else None)
    return copy, first


def weathered(slot: str, was: bpy.types.Material | None, amount: float, overgrown: float) -> bpy.types.Material | None:
    """A plain material's old self: plaster flaking off a painted wall, mossy stone, slates. One with a look of its own
    stays."""
    if was is not None and not _plain(was):
        return was
    if was is None:
        return aged(f"Old {slot.title()}", USUAL.get(slot, USUAL["stone"]), amount, overgrown)
    colour = tuple(round(float(v), 3) for v in was.diffuse_color[:3])
    kind, given = USUAL.get(slot, USUAL["stone"])
    if slot == "stone" and max(colour) - min(colour) > 0.12 or kind == "PLASTER":
        kind, given = "PLASTER", {"worn": 0.2}  # painted
    if slot == "stone" and kind == "BRICKS":
        given = {**given, "second": tuple(round(0.72 * v, 3) for v in colour)}
    if slot not in ("glass", "light", "metal"):
        given = {**given, "colour": colour}
    return aged(f"Old {slot.title()}", (kind, given), amount, overgrown)


def _plain(material: bpy.types.Material) -> bool:
    """Whether a material is one colour and no more, as buildings are made with."""
    tree = material.node_tree
    return tree is None or len(tree.nodes) <= 2


def come_down(name: str, before: bpy.types.Mesh, amount: float, overgrown: float, seed: int,
              collection: bpy.types.Collection
              ) -> tuple[bpy.types.Mesh, list[bpy.types.Object]]:
    """
    A building's mesh as a ruin, and what lies about it and grows on it: new objects in ``collection``, in the frame of the
    mesh. ``before`` stays as it is.
    """
    slotted, was = _slotted(before)
    low = min((v.co.z for v in before.vertices), default=0.0)
    ground = max(low, min(0.0, low + 1.0))  # a building may reach a little under it
    slotted.transform(Matrix.Translation((0.0, 0.0, -ground)))
    fell = broken(slotted, amount, seed)
    bpy.data.meshes.remove(slotted)
    mesh = fell.mesh
    there = set(np.unique(slots_of(mesh)).tolist())
    for k, slot in enumerate(SLOTS):
        mesh.materials.append(weathered(slot, was.get(k), amount, overgrown) if k in there else None)
    holder = bpy.data.objects.new(name, mesh)
    _ = dressed(holder)
    bpy.data.objects.remove(holder)
    about = settle_down(mesh, name, fell, amount, overgrown, seed, collection, mesh.materials[0])
    lift = Matrix.Translation((0.0, 0.0, ground))
    mesh.transform(lift)
    for each in about:
        each.matrix_basis = lift
    mesh.name = before.name
    return mesh, about
