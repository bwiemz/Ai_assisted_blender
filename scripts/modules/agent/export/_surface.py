# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# The bpy stubs leave nodes and their sockets untyped.
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
What a material's shaders come to: one surface with a colour, a roughness and so on, each of them a number, something
fed by nodes, or two of those mixed. ``_looks`` reads it to give an engine the material, and ``_drawn`` to have
Blender draw what no engine can.

Node groups are looked into. What is fed by a node inside one is known by its socket and by the group nodes it lies in,
the outermost first (``inside``), as the same group may be used twice.
"""

from __future__ import annotations

from collections.abc import Generator, Iterable, Iterator, Mapping
from dataclasses import dataclass, replace
from typing import Any, override

import bpy

from .._stage import OWN

__all__ = ("GLASS", "Fed", "Mixed", "Numbers", "Surface", "Value", "fed_by", "feeds", "is_weather", "own_groups",
           "principled", "product", "read", "upstream", "wire")

#: How see-through glass is, seen as a plain surface; and a thin pane, which bends nothing.
GLASS = 0.75
_PANE = 0.88

Numbers = tuple[float, ...]
#: The group nodes that something lies in, the outermost first.
Inside = tuple[Any, ...]


@dataclass(frozen=True)
class Fed:
    """What nodes feed into the input ``socket``."""

    socket: Any
    inside: Inside = ()

    @override
    def __eq__(self, other: object) -> bool:
        return isinstance(other, Fed) and feeds(self.socket) == feeds(other.socket) and self.inside == other.inside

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
    #: Its back is not there.
    culled: bool = False


def is_weather(node: Any) -> bool:
    """Whether a group node is the weather's: how wet something is, or white, from one moment to the next."""
    return node.bl_idname == "ShaderNodeGroup" and node.node_tree is not None and node.node_tree.get(OWN) == "WEATHER"


def feeds(socket: Any) -> tuple[Any, Any] | None:
    """The node and output feeding the input ``socket``, through reroutes, and through the weather, which is no part of
    what something is."""
    while socket.is_linked and socket.links:
        link = socket.links[0]
        if link.is_muted:
            return None
        if link.from_node.bl_idname != "NodeReroute" and not is_weather(link.from_node):
            return link.from_node, link.from_socket
        socket = link.from_node.inputs[0]
    return None


def _group_end(node: Any, output: Any) -> Any:
    """The socket in a group node's own tree that its ``output`` comes from; None where there is none."""
    end = None if node.node_tree is None else next(
        (each for each in node.node_tree.nodes if each.bl_idname == "NodeGroupOutput" and each.is_active_output), None)
    return None if end is None else next((each for each in end.inputs if each.identifier == output.identifier), None)


def _given_to(inside: Inside, output: Any) -> Any:
    """The socket of the innermost group node that an ``output`` of a Group Input stands for."""
    return next((each for each in inside[-1].inputs if each.identifier == output.identifier), None) if inside else None


def _from_outside(socket: Any, inside: Inside) -> tuple[Any, Inside]:
    """``socket``, or, where it takes what its group is given, the group node's: that one may have a plain number."""
    while (found := feeds(socket)) is not None and found[0].bl_idname == "NodeGroupInput":
        outer = _given_to(inside, found[1])
        if outer is None:
            break
        socket, inside = outer, inside[:-1]
    return socket, inside


def upstream(sockets: Iterable[tuple[Any, Inside]]) -> Generator[tuple[Any, Any, Any]]:
    """Each node output that is used to make what comes into ``sockets``, in groups too, and the node it goes into."""
    waiting = list(sockets)
    seen: set[tuple[Any, ...]] = set()
    while waiting:
        socket, inside = waiting.pop()
        found = feeds(socket)
        if found is None:
            continue
        node, output = found
        key = (*(group.as_pointer() for group in inside), node.as_pointer(), output.identifier)
        yield node, output, socket.node
        if key in seen:
            continue
        seen.add(key)
        if node.bl_idname == "ShaderNodeGroup":
            if (end := _group_end(node, output)) is not None:
                waiting.append((end, (*inside, node)))
        elif node.bl_idname == "NodeGroupInput":
            if (outer := _given_to(inside, output)) is not None:
                waiting.append((outer, inside[:-1]))
        else:
            waiting += [(each, inside) for each in node.inputs]


def fed_by(value: Value) -> Iterator[tuple[Any, Inside]]:
    """The input sockets that nodes feed ``value`` through, and where they lie."""
    if isinstance(value, Fed):
        yield value.socket, value.inside
    elif isinstance(value, Mixed):
        for part in (value.first, value.second, value.share):
            yield from fed_by(part)


def _value(socket: Any, inside: Inside) -> Value:
    socket, inside = _from_outside(socket, inside)
    if feeds(socket) is not None:
        return Fed(socket, inside)
    held = socket.default_value
    return tuple(float(each) for each in held[:3]) if hasattr(held, "__len__") else (float(held),)


def _normal(node: Any, inside: Inside) -> Fed | None:
    socket = node.inputs.get("Normal")
    if socket is None:
        return None
    socket, inside = _from_outside(socket, inside)
    return Fed(socket, inside) if feeds(socket) is not None else None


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


def _fed_by_one_of(socket: Any, inside: Inside, kinds: Mapping[str, tuple[str, ...] | None], depth: int = 6) -> bool:
    """Whether what feeds ``socket`` comes from one of some outputs of nodes; None: of any."""
    socket, inside = _from_outside(socket, inside)
    found = feeds(socket)
    if found is None:
        return False
    node, output = found
    names = kinds.get(node.bl_idname, ())
    if names is None or output.name in names:
        return True
    if node.bl_idname == "ShaderNodeGroup":
        end = _group_end(node, output)
        return end is not None and _fed_by_one_of(end, (*inside, node), kinds, depth)
    return depth > 0 and any(_fed_by_one_of(each, inside, kinds, depth - 1) for each in node.inputs)


def _pane(clear: Surface, shine: Surface) -> Surface:
    """Thin glass: a clear shader that shines the more, the more slanted one looks at it."""
    tint = clear.color if isinstance(clear.color, tuple) else (1.0,)
    lets = min(max(tint), 1.0)
    # What little of it is seen is dark, or the light that falls on it would lie before what is behind like fog.
    return replace(shine, color=product(clear.color, (1.0 - 0.8 * lets,)), metallic=(0.0,), opacity=(1.0 - _PANE * lets,))


def _mix(node: Any, inside: Inside) -> Surface | None:
    first, second = _shader(node.inputs[1], inside), _shader(node.inputs[2], inside)
    if first is None or second is None:
        return None
    share = _value(node.inputs[0], inside)
    if isinstance(share, Fed) and first.clear and second.metallic == (1.0,) and _fed_by_one_of(*_place(share), _SLANTS):
        return _pane(first, second)
    if isinstance(share, Fed) and second.clear and not first.clear and _is_back(share):
        return replace(first, culled=True)
    if isinstance(share, Fed) and _fed_by_one_of(*_place(share), _SIDES):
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
                   guessed=first.guessed or second.guessed, culled=first.culled and second.culled)


def _is_back(fed: Fed) -> bool:
    """Whether it is nothing but which side is seen."""
    found = feeds(fed.socket)
    return found is not None and found[0].bl_idname == "ShaderNodeNewGeometry" and found[1].name == "Backfacing"


def _place(fed: Fed) -> tuple[Any, Inside]:
    return fed.socket, fed.inside


def _add(node: Any, inside: Inside) -> Surface | None:
    first, second = _shader(node.inputs[0], inside), _shader(node.inputs[1], inside)
    if first is None or second is None:
        return None
    if first.clear or second.clear:
        return second if first.clear else first
    if first.light and not second.light:
        first, second = second, first
    if not second.light or first.strength != (0.0,):
        return replace(first, guessed=True)
    return replace(first, glow=second.glow, strength=second.strength)


#: Nodes that take what light has fallen on a surface: no picture of the surface alone shows what is made of that.
_LIT = frozenset({"ShaderNodeShaderToRGB", "ShaderNodeRaycast"})
#: What a colour is called that light falls on.
_OF_A_SURFACE = frozenset({"base color", "albedo", "diffuse", "diffuse color"})


def _group(node: Any, output: Any, inside: Inside) -> Surface | None:
    """A shader somebody made of others: what is in it, or else what its inputs are called, where that says. One that
    makes nothing but light of what a surface has does its own lighting, as a toon shader does: that is no part of it."""
    named = {socket.name.lower(): socket for socket in node.inputs}
    end = _group_end(node, output)
    if end is not None and not any(each.bl_idname in _LIT for each in node.node_tree.nodes):
        found = _shader(end, (*inside, node))
        if found is not None and not (found.light and named.keys() & _OF_A_SURFACE):
            return found

    def given(*names: str) -> Any:
        return next((named[name] for name in names if name in named), None)

    color = given("base color", "color", "albedo", "diffuse", "diffuse color")
    if color is None:
        return None
    rough, metal, alpha = given("roughness"), given("metallic", "metalness"), given("alpha", "opacity")
    normal = given("normal")
    return Surface(_value(color, inside), (1.0,) if rough is None else _value(rough, inside),
                   (0.0,) if metal is None else _value(metal, inside), (1.0,) if alpha is None else _value(alpha, inside),
                   normal=None if normal is None else _normal(node, inside), guessed=True)


def principled(node: Any, inside: Inside = ()) -> Surface:
    """What a Principled BSDF shows."""
    def of(name: str) -> Value:
        return _value(node.inputs[name], inside)

    through = of("Transmission Weight")
    glass = through[0] if isinstance(through, tuple) else float(node.inputs["Transmission Weight"].default_value)
    return Surface(of("Base Color"), of("Roughness"), of("Metallic"), product(of("Alpha"), (1.0 - GLASS * glass,)),
                   of("Emission Color"), of("Emission Strength"), _normal(node, inside))


def _shader(socket: Any, inside: Inside) -> Surface | None:
    """What the shader input ``socket`` shows; None where that cannot be told."""
    socket, inside = _from_outside(socket, inside)
    found = feeds(socket)
    if found is None:
        return Surface(clear=True, opacity=(0.0,))
    node: Any = found[0]

    def of(name: str) -> Value:
        return _value(node.inputs[name], inside)

    match node.bl_idname:
        case "ShaderNodeBsdfPrincipled":
            return principled(node, inside)
        case "ShaderNodeMixShader":
            return _mix(node, inside)
        case "ShaderNodeAddShader":
            return _add(node, inside)
        case "ShaderNodeBsdfTransparent":
            return Surface(of("Color"), clear=True, opacity=(0.0,))
        case "ShaderNodeHoldout":
            return Surface(clear=True, opacity=(0.0,))
        case "ShaderNodeBsdfDiffuse" | "ShaderNodeBsdfTranslucent" | "ShaderNodeSubsurfaceScattering" | (
                "ShaderNodeBsdfSheen") | "ShaderNodeBsdfToon":
            return Surface(of("Color"), normal=_normal(node, inside))
        case "ShaderNodeBsdfAnisotropic" | "ShaderNodeBsdfMetallic":
            color = of("Color" if "Color" in node.inputs else "Base Color")
            return Surface(color, of("Roughness"), (1.0,), normal=_normal(node, inside))
        case "ShaderNodeBsdfGlass" | "ShaderNodeBsdfRefraction":
            return Surface(of("Color"), of("Roughness"), opacity=(1.0 - GLASS,), normal=_normal(node, inside))
        case "ShaderNodeEmission":
            return Surface(glow=of("Color"), strength=of("Strength"), light=True)
        case "ShaderNodeGroup":
            return _group(node, found[1], inside)
        case _:
            return None


def read(material: bpy.types.Material) -> Surface | None:
    """What ``material`` shows; None where that cannot be told, or it shows nothing."""
    tree: Any = material.node_tree
    if tree is None:
        return None
    output = next((node for node in tree.nodes if node.bl_idname == "ShaderNodeOutputMaterial"
                   and node.is_active_output), None)
    found = None if output is None else _shader(output.inputs["Surface"], ())
    return None if found is None or found.clear else found


def own_groups(tree: Any) -> list[bpy.types.NodeTree]:
    """Give the shaders of ``tree`` that are groups a copy of their nodes each, which ``wire`` may change.

    :return: The copies.
    """
    made: list[bpy.types.NodeTree] = []
    waiting = [tree]
    while waiting:
        for node in waiting.pop().nodes:
            if node.bl_idname == "ShaderNodeGroup" and node.node_tree is not None and not is_weather(node) and any(
                    each.type == 'SHADER' for each in node.outputs):
                node.node_tree = node.node_tree.copy()
                made.append(node.node_tree)
                waiting.append(node.node_tree)
    return made


#: What a socket that takes an output of some type is.
_SOCKETS = {"VALUE": "NodeSocketFloat", "VECTOR": "NodeSocketVector"}


def _led_out(output: Any, inside: Inside) -> Any:
    """``output``, of a node that lies in groups, led out of them: the last group node's."""
    for group in reversed(inside):
        tree = group.node_tree
        new = tree.interface.new_socket("Agent", in_out='OUTPUT', socket_type=_SOCKETS.get(output.type, "NodeSocketColor"))
        end = next(each for each in tree.nodes if each.bl_idname == "NodeGroupOutput" and each.is_active_output)
        _ = tree.links.new(output, next(each for each in end.inputs if each.identifier == new.identifier))
        output = next(each for each in group.outputs if each.identifier == new.identifier)
    return output


def wire(tree: Any, value: Value, into: Any) -> None:
    """``value`` fed into the input ``into`` of a node of ``tree``, the one it was read from. The groups it lies in have
    to be ``own_groups``."""
    if isinstance(value, Fed):
        found = feeds(value.socket)
        assert found is not None
        _ = tree.links.new(_led_out(found[1], value.inside), into)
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
