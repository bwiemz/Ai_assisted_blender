# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
Materials of pieces. The outside keeps its own: where that lies by the object's or the world's coordinates, a copy of
it reads them from the piece instead, as they were before it moved. The broken faces get one of their own.
"""

from __future__ import annotations

from typing import Any, cast

import bpy
import numpy as np

from .._breakage import KINDS
from ..ingest._colors import base_color, display_pixels, principled_of
from ..landscape._make import Nodes

__all__ = ("GRAIN", "LOCAL", "METRES", "RANDOM", "WORLD", "Paint", "colour_of", "random_of")

#: Attributes of a piece's vertices, as they were before it broke: in the object's own space, in that without its
#: scale, in the world; and in metres along the sides of the solid it is of, the longest first.
LOCAL, METRES, WORLD, GRAIN = "agent_rest_local", "agent_rest", "agent_rest_world", "agent_grain"
#: The property of a piece with the random number materials saw on the object it is of.
RANDOM = "agent_random"
_MASK = 0xFFFFFFFF


def random_of(obj: bpy.types.Object) -> float:
    """The Random of Object Info for an object: made of its name, so a copy of it has another."""
    name = 0
    for byte in obj.name.encode():
        name = (name * 37 + byte) & _MASK
    a = b = c = 0xDEADBEEF + (2 << 2) + 13
    a = (a + name) & _MASK
    for turn in (14, 11, 25, 16, 4, 14, 24):  # Bob Jenkins' final mix, whose three numbers take turns
        c ^= b
        c = (c - ((b << turn | b >> (32 - turn)) & _MASK)) & _MASK
        a, b, c = b, c, a
    # Seven turns on, the number that was last changed is the second.
    return b / _MASK


def _reads(tree: bpy.types.NodeTree) -> dict[str, list[bpy.types.NodeSocket]]:
    """The outputs in use of a node tree that change when the object moves, by the attribute to read instead."""
    out: dict[str, list[bpy.types.NodeSocket]] = {}
    # ``agent.materials`` makes metres of the object's coordinates by its scale, which pieces do not have.
    metres = any(node.bl_idname == "ShaderNodeVectorTransform"
                 and cast(Any, node).vector_type == 'VECTOR' and cast(Any, node).convert_from == 'OBJECT'
                 for node in tree.nodes)
    for node in tree.nodes:
        if node.bl_idname == "ShaderNodeTexCoord" and cast(Any, node).object is None:
            socket, name = node.outputs["Object"], METRES if metres else LOCAL
        elif node.bl_idname == "ShaderNodeNewGeometry":
            socket, name = node.outputs["Position"], WORLD
        elif node.bl_idname == "ShaderNodeObjectInfo":
            socket, name = node.outputs["Random"], RANDOM
        else:
            continue
        if socket.is_linked:
            out.setdefault(name, []).append(socket)
    return out


def _groups(tree: bpy.types.NodeTree) -> list[Any]:
    return [node for node in tree.nodes if node.bl_idname == "ShaderNodeGroup" and cast(Any, node).node_tree is not None]


class Paint:
    """The materials of one break; each is made once."""

    def __init__(self) -> None:
        self._outside: dict[int, tuple[bpy.types.Material, frozenset[str]]] = {}
        self._wholes: dict[int, bpy.types.Material] = {}
        self._trees: dict[int, frozenset[str]] = {}
        self._copies: dict[tuple[int, bool], bpy.types.NodeTree] = {}
        self._inside: dict[tuple[str, int], bpy.types.Material] = {}

    def _needs(self, tree: bpy.types.NodeTree) -> frozenset[str]:
        """The attributes a node tree has to read, with those of the groups in it."""
        key = tree.session_uid
        if key not in self._trees:
            self._trees[key] = frozenset()  # a group cannot be in itself, but a broken file may say so
            found = set(_reads(tree))
            for node in _groups(tree):
                found |= self._needs(node.node_tree)
            self._trees[key] = frozenset(found)
        return self._trees[key]

    def _settle(self, tree: bpy.types.NodeTree, moving: bool) -> None:
        """Make a node tree read the object's random number from ``RANDOM``, and with ``moving`` places too."""
        for name, sockets in _reads(tree).items():
            if name != RANDOM and not moving:
                continue
            node: Any = tree.nodes.new("ShaderNodeAttribute")
            node.attribute_name = name
            node.attribute_type = 'OBJECT' if name == RANDOM else 'GEOMETRY'
            source = node.outputs["Factor" if name == RANDOM else "Vector"]
            node.location = (cast(Any, sockets[0].node).location[0], cast(Any, sockets[0].node).location[1] - 260.0)
            for socket in sockets:
                for target in [link.to_socket for link in socket.links or () if link.to_socket is not None]:
                    _ = tree.links.new(target, source)
        for node in _groups(tree):
            group = cast(bpy.types.NodeTree, node.node_tree)
            needs = self._needs(group)
            if not needs or (not moving and RANDOM not in needs):
                continue
            key = (group.session_uid, moving)
            if key not in self._copies:
                copy = cast(bpy.types.NodeTree, group.copy())
                self._copies[key] = copy
                self._settle(copy, moving)
            node.node_tree = self._copies[key]

    def _copy(self, material: bpy.types.Material, moving: bool) -> bpy.types.Material:
        copy = cast(bpy.types.Material, material.copy())
        copy.name = f"{material.name} Broken"
        assert copy.node_tree is not None
        self._settle(copy.node_tree, moving)
        return copy

    def whole(self, material: bpy.types.Material | None) -> bpy.types.Material | None:
        """What to put on the copy that is seen before it breaks, for it to look like the original."""
        if material is None or material.node_tree is None or RANDOM not in self._needs(material.node_tree):
            return material
        if material.session_uid not in self._wholes:
            self._wholes[material.session_uid] = self._copy(material, False)
        return self._wholes[material.session_uid]

    def outside(self, material: bpy.types.Material | None) -> tuple[bpy.types.Material | None, frozenset[str]]:
        """What to put on the outside of pieces for a material, and the attributes it reads."""
        if material is None or material.node_tree is None:
            return material, frozenset()
        key = material.session_uid
        if key not in self._outside:
            needs = self._needs(material.node_tree)
            if needs:
                self._outside[key] = (self._copy(material, True), needs - {RANDOM})
            else:
                self._outside[key] = (material, frozenset())
        return self._outside[key]

    def inside(self, kind: str, material: bpy.types.Material | None) -> bpy.types.Material | None:
        """What to put on broken faces of something of a kind, whose outside is ``material``."""
        made_of = KINDS[kind]
        if made_of.inside <= 0.0 and material is not None:
            return material  # glass and ice are one thing through and through
        key = (kind, 0 if material is None else material.session_uid)
        if key not in self._inside:
            name = made_of.label if material is None else material.name
            self._inside[key] = _broken(kind, f"{name} Inside", colour_of(material))
        return self._inside[key]


def colour_of(material: bpy.types.Material | None) -> tuple[float, float, float]:
    """About what colour a material is, as light."""
    if material is None:
        return 0.6, 0.6, 0.6
    found = base_color(material)
    shader = principled_of(material)
    if found.image is not None and found.image.has_data:
        shown = display_pixels(found.image)[::8, ::8, :3].reshape(-1, 3).mean(axis=0)
        light = np.clip(shown, 0.0, 1.0) ** 2.2
    elif found.image is None and shader is not None and not shader.inputs["Base Color"].is_linked:
        light = np.clip(np.array(found.color), 0.0, 1.0) ** 2.2
    else:  # made of nodes: what a view without materials shows
        light = np.array(material.diffuse_color[:3])
    return float(light[0]), float(light[1]), float(light[2])


def _broken(kind: str, name: str, outside: tuple[float, float, float]) -> bpy.types.Material:
    """A material for the broken faces of a kind: its own colour with some of the outside's, uneven like it."""
    made_of = KINDS[kind]
    material = bpy.data.materials.new(name)
    assert material.node_tree is not None
    material.node_tree.nodes.clear()
    g = Nodes(material.node_tree)
    share = made_of.inside
    colour = np.array(made_of.colour) * share + np.array(outside) * (1.0 - share)
    material.diffuse_color = (*(float(c) for c in colour), 1.0)
    at = g.attribute(GRAIN, "Vector")
    wood = made_of.pattern == "SPLINTERS"
    if wood:  # fibres: long along the grain
        at = g.vector('MULTIPLY', at, (0.06, 1.0, 1.0))
    coarse, fine, deep = {"WOOD": (28.0, 160.0, 0.0025), "CERAMIC": (30.0, 400.0, 0.0004),
                          "BRICKS": (14.0, 120.0, 0.003)}.get(kind, (5.0, 38.0, 0.012))
    broad, small = g.noise(at, coarse), g.noise(at, fine, 4.0, Roughness=0.65)
    uneven = g.math('ADD', g.math('MULTIPLY', broad, 0.55), g.math('MULTIPLY', small, 0.45))
    strength = 0.25 if kind == "CERAMIC" else 0.75
    tint = g.math('ADD', g.math('MULTIPLY', g.math('SUBTRACT', uneven, 0.5), 2.0 * strength), 1.0)
    paint = g.vector('SCALE', tuple(float(c) for c in colour), scale=tint)
    bump = g.add("ShaderNodeBump", {"Height": uneven, "Distance": deep, "Strength": 1.0})
    shader = g.add("ShaderNodeBsdfPrincipled", {"Base Color": paint, "Roughness": 0.75 if kind == "CERAMIC" else 0.92,
                                                "Normal": bump.outputs[0]})
    out = g.add("ShaderNodeOutputMaterial")
    _ = material.node_tree.links.new(out.inputs["Surface"], shader.outputs[0])
    return material
