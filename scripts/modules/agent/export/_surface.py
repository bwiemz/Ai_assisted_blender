# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# The bpy stubs leave nodes and their sockets untyped.
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
What a material's shaders come to: one surface with a colour, a roughness and so on, each of them a number, something
fed by nodes, or two of those mixed. ``_looks`` reads it to give an engine the material, and ``_drawn`` to have
Blender draw what no engine can.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass, replace
from typing import Any, override

import bpy

__all__ = ("GLASS", "Fed", "Mixed", "Numbers", "Surface", "Value", "fed_by", "feeds", "principled", "product", "read", "wire")

#: How see-through glass is, seen as a plain surface; and a thin pane, which bends nothing.
GLASS = 0.75
_PANE = 0.88

Numbers = tuple[float, ...]


@dataclass(frozen=True)
class Fed:
    """What nodes feed into the input ``socket``."""

    socket: Any

    @override
    def __eq__(self, other: object) -> bool:
        return isinstance(other, Fed) and feeds(self.socket) == feeds(other.socket)

    @override
    def __hash__(self) -> int:
        return hash(Fed)


@dataclass(frozen=True)
class Mixed:
    """``first`` where ``share`` is 0, ``second`` where it is 1. With ``times``, the two multiplied."""

    first: Value
    second: Value
    share: Value = (0.0,)
    times: bool = False


#: What a channel is: numbers (one, or a linear colour's three), or what nodes make of it.
Value = Numbers | Fed | Mixed


@dataclass(frozen=True)
class Surface:
    """Shaders as one surface."""

    color: Value = (0.0, 0.0, 0.0)
    roughness: Value = (1.0,)
    metallic: Value = (0.0,)
    opacity: Value = (1.0,)
    #: What it gives off, before ``strength``.
    glow: Value = (0.0, 0.0, 0.0)
    strength: Value = (0.0,)
    normal: Fed | None = None
    #: It is nothing but what is behind it, or nothing but light.
    clear: bool = False
    light: bool = False
    #: A shader group that does more than its inputs say.
    guessed: bool = False


def feeds(socket: Any) -> tuple[Any, Any] | None:
    """The node and output feeding the input ``socket``, through reroutes."""
    while socket.is_linked and socket.links:
        link = socket.links[0]
        if link.is_muted:
            return None
        if link.from_node.bl_idname != "NodeReroute":
            return link.from_node, link.from_socket
        socket = link.from_node.inputs[0]
    return None


def fed_by(value: Value) -> Iterator[Any]:
    """The input sockets that nodes feed ``value`` through."""
    if isinstance(value, Fed):
        yield value.socket
    elif isinstance(value, Mixed):
        for part in (value.first, value.second, value.share):
            yield from fed_by(part)


def _value(socket: Any) -> Value:
    if feeds(socket) is not None:
        return Fed(socket)
    held = socket.default_value
    return tuple(float(each) for each in held[:3]) if hasattr(held, "__len__") else (float(held),)


def _normal(node: Any) -> Fed | None:
    socket = node.inputs.get("Normal")
    return Fed(socket) if socket is not None and feeds(socket) is not None else None


def _wide(numbers: Numbers, like: Numbers) -> Numbers:
    return numbers * len(like) if len(numbers) == 1 else numbers


def _between(first: Value, second: Value, share: Value) -> Value:
    """``first`` and ``second`` mixed: a number where it can be."""
    if first == second or share == (0.0,):
        return first
    if share == (1.0,):
        return second
    if isinstance(first, tuple) and isinstance(second, tuple):
        a, b = _wide(first, second), _wide(second, first)
        if a == b:
            return a
        if isinstance(share, tuple):
            return tuple(x + (y - x) * share[0] for x, y in zip(a, b, strict=True))
        if a == (0.0,) and b == (1.0,):
            return share
    return Mixed(first, second, share)


def product(first: Value, second: Value) -> Value:
    for one, other in ((first, second), (second, first)):
        if isinstance(one, tuple) and all(each == 1.0 for each in one):
            return other
    if isinstance(first, tuple) and isinstance(second, tuple):
        return tuple(x * y for x, y in zip(_wide(first, second), _wide(second, first), strict=True))
    return Mixed(first, second, times=True)


#: Outputs that say from where, or by what kind of ray, a surface is seen.
_SIDES: dict[str, tuple[str, ...] | None] = {
    "ShaderNodeNewGeometry": ("Backfacing", "Incoming"), "ShaderNodeLightPath": None,
    "ShaderNodeCameraData": None}


#: Nodes that say how slanted one looks at it.
_SLANTS: dict[str, tuple[str, ...] | None] = {"ShaderNodeFresnel": None, "ShaderNodeLayerWeight": None}


def _fed_by_one_of(socket: Any, kinds: Mapping[str, tuple[str, ...] | None], depth: int = 6) -> bool:
    """Whether what feeds ``socket`` comes from one of some outputs of nodes; None: of any."""
    found = feeds(socket)
    if found is None:
        return False
    node, output = found
    names = kinds.get(node.bl_idname, ())
    if names is None or output.name in names:
        return True
    return depth > 0 and any(_fed_by_one_of(each, kinds, depth - 1) for each in node.inputs)


def _pane(clear: Surface, shine: Surface) -> Surface:
    """Thin glass: a clear shader that shines the more, the more slanted one looks at it."""
    tint = clear.color if isinstance(clear.color, tuple) else (1.0,)
    lets = min(max(tint), 1.0)
    # What little of it is seen is dark, or the light that falls on it would lie before what is behind like fog.
    return replace(shine, color=product(clear.color, (1.0 - 0.8 * lets,)), metallic=(0.0,), opacity=(1.0 - _PANE * lets,))


def _mix(node: Any) -> Surface | None:
    first, second = _shader(node.inputs[1]), _shader(node.inputs[2])
    if first is None or second is None:
        return None
    share = _value(node.inputs[0])
    if isinstance(share, Fed) and first.clear and second.metallic == (1.0,) and _fed_by_one_of(share.socket, _SLANTS):
        return _pane(first, second)
    if isinstance(share, Fed) and _fed_by_one_of(share.socket, _SIDES):
        # Seen from the front by somebody: what is there and not what lets them look past it.
        return first if not first.clear else second
    if first.clear and second.clear:
        return first
    if first.clear:
        return replace(second, opacity=product(second.opacity, share))
    if second.clear:
        return replace(first, opacity=product(first.opacity, _between((1.0,), (0.0,), share)))
    return _both(first, second, share)


def _both(first: Surface, second: Surface, share: Value) -> Surface:
    dark = (0.0,)
    if first.strength == second.strength:
        glow, strength = _between(first.glow, second.glow, share), first.strength
    elif first.strength == dark:
        glow, strength = _between((0.0, 0.0, 0.0), second.glow, share), second.strength
    elif second.strength == dark:
        glow, strength = _between(first.glow, (0.0, 0.0, 0.0), share), first.strength
    else:
        glow, strength = _between(product(first.glow, first.strength), product(second.glow, second.strength),
                                  share), (1.0,)
    return Surface(_between(first.color, second.color, share), _between(first.roughness, second.roughness, share),
                   _between(first.metallic, second.metallic, share), _between(first.opacity, second.opacity, share),
                   glow, strength, first.normal or second.normal, light=first.light and second.light,
                   guessed=first.guessed or second.guessed)


def _add(node: Any) -> Surface | None:
    first, second = _shader(node.inputs[0]), _shader(node.inputs[1])
    if first is None or second is None:
        return None
    if first.clear or second.clear:
        return second if first.clear else first
    if first.light and not second.light:
        first, second = second, first
    if not second.light or first.strength != (0.0,):
        return replace(first, guessed=True)
    return replace(first, glow=second.glow, strength=second.strength)


def _group(node: Any) -> Surface | None:
    """A shader somebody made of others: by what its inputs are called, where that says."""
    named = {socket.name.lower(): socket for socket in node.inputs}

    def given(*names: str) -> Any:
        return next((named[name] for name in names if name in named), None)

    color = given("base color", "color", "albedo", "diffuse", "diffuse color")
    if color is None:
        return None
    rough, metal, alpha = given("roughness"), given("metallic", "metalness"), given("alpha", "opacity")
    normal = given("normal")
    return Surface(_value(color), (1.0,) if rough is None else _value(rough),
                   (0.0,) if metal is None else _value(metal), (1.0,) if alpha is None else _value(alpha),
                   normal=Fed(normal) if normal is not None and feeds(normal) is not None else None, guessed=True)


def principled(node: Any) -> Surface:
    """What a Principled BSDF shows."""
    of = node.inputs
    glass = of["Transmission Weight"].default_value
    return Surface(_value(of["Base Color"]), _value(of["Roughness"]), _value(of["Metallic"]),
                   product(_value(of["Alpha"]), (1.0 - GLASS * float(glass),)), _value(of["Emission Color"]),
                   _value(of["Emission Strength"]), _normal(node))


def _shader(socket: Any) -> Surface | None:
    """What the shader input ``socket`` shows; None where that cannot be told."""
    found = feeds(socket)
    if found is None:
        return Surface(clear=True, opacity=(0.0,))
    node: Any = found[0]
    of = node.inputs
    match node.bl_idname:
        case "ShaderNodeBsdfPrincipled":
            return principled(node)
        case "ShaderNodeMixShader":
            return _mix(node)
        case "ShaderNodeAddShader":
            return _add(node)
        case "ShaderNodeBsdfTransparent":
            return Surface(_value(of["Color"]), clear=True, opacity=(0.0,))
        case "ShaderNodeHoldout":
            return Surface(clear=True, opacity=(0.0,))
        case "ShaderNodeBsdfDiffuse" | "ShaderNodeBsdfTranslucent" | "ShaderNodeSubsurfaceScattering" | (
                "ShaderNodeBsdfSheen") | "ShaderNodeBsdfToon":
            return Surface(_value(of["Color"]), normal=_normal(node))
        case "ShaderNodeBsdfAnisotropic" | "ShaderNodeBsdfGlossy" | "ShaderNodeBsdfMetallic":
            color = of.get("Color") or of["Base Color"]
            return Surface(_value(color), _value(of["Roughness"]), (1.0,), normal=_normal(node))
        case "ShaderNodeBsdfGlass" | "ShaderNodeBsdfRefraction":
            return Surface(_value(of["Color"]), _value(of["Roughness"]), opacity=(1.0 - GLASS,), normal=_normal(node))
        case "ShaderNodeEmission":
            return Surface(glow=_value(of["Color"]), strength=_value(of["Strength"]), light=True)
        case "ShaderNodeGroup":
            return _group(node)
        case _:
            return None


def read(material: bpy.types.Material) -> Surface | None:
    """What ``material`` shows; None where that cannot be told, or it shows nothing."""
    tree: Any = material.node_tree
    if tree is None:
        return None
    output = next((node for node in tree.nodes if node.bl_idname == "ShaderNodeOutputMaterial"
                   and node.is_active_output), None)
    found = None if output is None else _shader(output.inputs["Surface"])
    return None if found is None or found.clear else found


def wire(tree: Any, value: Value, into: Any) -> None:
    """``value`` fed into the input ``into`` of a node of ``tree``, the one it was read from."""
    if isinstance(value, Fed):
        found = feeds(value.socket)
        assert found is not None
        _ = tree.links.new(found[1], into)
        return
    if isinstance(value, tuple):
        if hasattr(into.default_value, "__len__"):
            into.default_value = (*_wide(value, (0.0,) * 3), 1.0)[:len(into.default_value)]
        else:
            into.default_value = sum(value) / len(value)
        return
    mix = tree.nodes.new("ShaderNodeMix")
    mix.data_type = 'RGBA'
    mix.clamp_factor = False
    mix.blend_type = 'MULTIPLY' if value.times else 'MIX'
    factor, first, second = (next(each for each in mix.inputs if each.identifier == name)
                             for name in ("Factor_Float", "A_Color", "B_Color"))
    wire(tree, (1.0,) if value.times else value.share, factor)
    wire(tree, value.first, first)
    wire(tree, value.second, second)
    _ = tree.links.new(next(each for each in mix.outputs if each.identifier == "Result_Color"), into)
