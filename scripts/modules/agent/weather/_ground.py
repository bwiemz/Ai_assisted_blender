# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
What the weather does to what it falls on. One node group is put between each material and its output:
it darkens and shines what is wet, lays puddles where the ground is level and snow where it faces up, and
leaves alone what is under a roof. Nothing else of a material is touched, whatever it is made of, so taking
the node out again gives back the material as it was.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from typing import Any

import bpy

from .._stage import OWN
from ..landscape._make import Nodes
from ._dials import Dials
from ._roofs import Roofs

__all__ = ("PLAIN", "bare", "ground_group", "ripple_group", "soak", "soaked", "unsoak", "worn_by")

#: The name of the group's node in a material, and that of the node that ruffles water.
_NODE, _RUFFLE = "Agent Weather", "Agent Weather Ripples"
#: Marks the plain material that is put on what has none.
PLAIN = "agent_weather_plain"
#: Shaders that light does not fall on.
_ONLY_LIGHT = {"ShaderNodeEmission", "ShaderNodeBsdfTransparent", "ShaderNodeHoldout", "ShaderNodeBackground"}
#: Words in the names of materials: water, what water does not stand on, and leaves, on which snow clings.
_WATER = {"water", "sea", "ocean", "lake", "river", "pond"}
_SOFT = {"grass", "lawn", "moss", "meadow", "yard", "garden", "soil", "earth", "dirt", "ground", "land", "sand", "mud", "hay",
         "straw", "carpet", "cloth", "fabric", "wool", "fur", "hair", "bark"}
_LEAVES = {"leaf", "leaves", "foliage", "needles", "fern", "ferns", "hedge", "bush", "shrub", "ivy", "canopy", "blossom"}


def _sheltered(n: Nodes, roofs: Roofs, place: Any, facing: Any) -> Any:
    """0 where a point is under a roof, 1 under the open sky."""
    # A wall is looked at from a little way off it, or its own top would be its roof.
    away = n.vector('MULTIPLY', facing, (max(1.3 * roofs.cell, 0.12),) * 2 + (0.0,))
    at = n.vector('SUBTRACT', n.vector('ADD', place, away), (*roofs.corner, 0.0))
    seen = n.add("ShaderNodeTexImage", {0: n.vector('SCALE', at, scale=1.0 / roofs.side)}, image=roofs.image,
                 interpolation='Linear', extension='EXTEND').outputs["Color"]
    top = n.add("ShaderNodeSeparateColor", {0: seen}).outputs[0]
    height = n.math('SUBTRACT', n.add("ShaderNodeSeparateXYZ", {0: place}).outputs[2], roofs.base)
    return n.ramp(n.math('SUBTRACT', top, height), 0.1, 0.45, 1.0, 0.0)


def _rings(n: Nodes, place: Any, rain: Any, time: Any) -> Any:
    """The height of the rings that drops make on water, up close; far off they would only flicker."""
    parts = n.add("ShaderNodeSeparateXYZ", {0: place}).outputs
    level = n.add("ShaderNodeCombineXYZ", {0: parts[0], 1: parts[1], 2: 0.0}).outputs[0]
    total: Any = None
    for scale, seed, rate in ((5.0, 0.0, 1.3), (8.5, 3.7, 1.7)):
        cells = n.add("ShaderNodeTexVoronoi", {"Vector": n.vector('ADD', level, (seed, 2.0 * seed, 0.0)), "Scale": scale},
                      voronoi_dimensions='2D').outputs
        own = n.add("ShaderNodeSeparateColor", {0: cells["Color"]}).outputs
        beat = n.math('FRACT', n.math('MULTIPLY_ADD', time, rate, own[0]))
        off = n.math('SUBTRACT', cells["Distance"], n.math('MULTIPLY', beat, 0.42))
        wave = n.math('MULTIPLY', n.math('SINE', n.math('MULTIPLY', off, 75.0)),
                      n.ramp(n.math('ABSOLUTE', off), 0.0, 0.1, 1.0, 0.0))
        falls = n.math('MULTIPLY', n.math('LESS_THAN', own[1], rain), n.math('SUBTRACT', 1.0, beat))
        wave = n.math('MULTIPLY', wave, falls)
        total = wave if total is None else n.math('ADD', total, wave)
    far = n.add("ShaderNodeCameraData").outputs["View Distance"]
    return n.math('MULTIPLY', n.math('MULTIPLY', total, n.ramp(far, 5.0, 22.0, 1.0, 0.0)), n.ramp(rain, 0.0, 0.02))


def _given_normal(n: Nodes, given: Any, own: Any) -> Any:
    """The normal a material hands in; the surface's own when it has none to give."""
    size = n.add("ShaderNodeVectorMath", {0: given}, operation='LENGTH').outputs["Value"]
    return n.add("ShaderNodeMix", {0: n.math('GREATER_THAN', size, 0.5), 4: own, 5: given}, data_type='VECTOR').outputs[1]


def _group(name: str) -> tuple[Any, Nodes]:
    tree: Any = bpy.data.node_groups.new(name, 'ShaderNodeTree')
    tree[OWN] = "WEATHER"
    return tree, Nodes(tree)


def ground_group(control: bpy.types.Object, roofs: Roofs) -> bpy.types.ShaderNodeTree:
    """The node group that wets a surface and lays snow on it."""
    tree, n = _group("Weather Surface")
    face = tree.interface
    face.new_socket("Surface", in_out='INPUT', socket_type='NodeSocketShader')
    face.new_socket("Normal", in_out='INPUT', socket_type='NodeSocketVector').default_value = (0.0, 0.0, 0.0)
    drinks = face.new_socket("Soaks", in_out='INPUT', socket_type='NodeSocketFloat')
    drinks.default_value, drinks.min_value, drinks.max_value = 1.0, 0.0, 1.0
    drinks.description = "How much darker it is when wet: cloth, earth and stone are, glass and metal are not"
    solid = face.new_socket("Solid", in_out='INPUT', socket_type='NodeSocketFloat')
    solid.default_value, solid.min_value, solid.max_value = 1.0, 0.0, 1.0
    solid.description = "0 where there is nothing: between the leaves of a picture of leaves"
    firm = face.new_socket("Firm", in_out='INPUT', socket_type='NodeSocketFloat')
    firm.default_value, firm.min_value, firm.max_value = 1.0, 0.0, 1.0
    firm.description = "How well water stands on it: stone and paint shine when wet, grass and cloth hardly do"
    leafy = face.new_socket("Leafy", in_out='INPUT', socket_type='NodeSocketFloat')
    leafy.default_value, leafy.min_value, leafy.max_value = 0.0, 0.0, 1.0
    leafy.description = "1 for leaves: snow clings to them in clumps, whichever way each of them faces"
    face.new_socket("Surface", in_out='OUTPUT', socket_type='NodeSocketShader')
    given = n.add("NodeGroupInput").outputs
    dials = Dials(n, control)
    about = n.add("ShaderNodeNewGeometry").outputs
    place, own = about["Position"], about["Normal"]
    normal = _given_normal(n, given["Normal"], own)
    up = n.add("ShaderNodeSeparateXYZ", {0: own}).outputs[2]
    open_ = n.math('MULTIPLY', _sheltered(n, roofs, place, own), given["Solid"])
    wet, puddles, snow = dials("wet"), dials("puddles"), dials("settled_snow")

    # Wet: in spots at first, then all over; less on what stands upright, none on what faces down.
    spots = n.math('MULTIPLY', n.noise(place, 1.3, 4.0), 0.62)
    soaked = n.add("ShaderNodeMapRange", {"Value": wet, "From Min": spots, "From Max": n.math('ADD', spots, 0.38)},
                   interpolation_type='SMOOTHSTEP').outputs["Result"]
    soaked = n.math('MULTIPLY', n.math('MULTIPLY', soaked, open_), n.ramp(up, -0.35, 0.35))
    soaked = n.math('MULTIPLY', soaked, n.ramp(wet, 0.0, 0.04))  # at 0, all that follows is left out of a render
    soaked = n.math('MULTIPLY', soaked, n.ramp(up, -0.1, 0.9, 0.6, 1.0))
    # Puddles: where the ground is level, in the low places a noise makes up.
    flat = n.vector('MULTIPLY', place, (1.0, 1.0, 0.0))
    low = n.math('ADD', n.math('MULTIPLY', n.noise(flat, 0.42, 2.5), 0.86), n.math('MULTIPLY', n.noise(flat, 2.3, 3.0), 0.14))
    edge = n.math('MULTIPLY_ADD', puddles, -0.145, 0.655)  # at 1, nearly half of the ground
    edge = n.math('ADD', edge, n.math('MULTIPLY_ADD', given["Firm"], -0.05, 0.05))  # and a tenth where it soaks away
    pool = n.add("ShaderNodeMapRange", {"Value": low, "From Min": edge, "From Max": n.math('ADD', edge, 0.02)},
                 interpolation_type='SMOOTHSTEP').outputs["Result"]
    pool = n.math('MULTIPLY', n.math('MULTIPLY', pool, n.ramp(up, 0.982, 0.996)), open_)
    pool = n.math('MULTIPLY', pool, n.ramp(puddles, 0.0, 0.04))

    dark = n.add("ShaderNodeBsdfDiffuse", {"Color": (0.0, 0.0, 0.0, 1.0)}).outputs[0]
    share = n.math('MULTIPLY', n.math('MAXIMUM', n.math('MULTIPLY', soaked, 0.52), n.math('MULTIPLY', pool, 0.68)),
                   given["Soaks"])
    drenched = n.add("ShaderNodeMixShader", {0: share, 1: given["Surface"], 2: dark}).outputs[0]
    # The film of water lies smoother than what is under it, and a puddle lies level.
    level = n.math('MAXIMUM', n.math('MULTIPLY', soaked, 0.55), pool)
    lies = n.add("ShaderNodeMix", {0: level, 4: normal, 5: own}, data_type='VECTOR').outputs[1]
    rings = _rings(n, place, dials("rain"), dials("t"))
    ruffled = n.add("ShaderNodeBump", {"Height": rings, "Distance": 0.0035, "Strength": n.math('MULTIPLY', pool, 1.0),
                                       "Normal": lies}).outputs[0]
    fresnel = n.add("ShaderNodeFresnel", {"IOR": 1.33, "Normal": ruffled}).outputs[0]
    coat = n.math('MULTIPLY', soaked, n.math('MULTIPLY_ADD', given["Firm"], 0.5, 0.08))
    film = n.math('MULTIPLY', fresnel, n.math('MAXIMUM', coat, pool), clamp=True)
    rough = n.add("ShaderNodeMix", {0: pool, 2: 0.24, 3: 0.015}, data_type='FLOAT').outputs[0]
    shine = n.add("ShaderNodeBsdfAnisotropic", {"Color": (1.0, 1.0, 1.0, 1.0), "Roughness": rough, "Normal": ruffled}
                  ).outputs[0]
    drenched = n.add("ShaderNodeMixShader", {0: film, 1: drenched, 2: shine}).outputs[0]

    # Snow: on what faces up first, in drifts, and at last on all but walls and undersides.
    leaning = n.math('ADD', n.math('MULTIPLY', up, 0.6),
                     n.math('MULTIPLY', n.add("ShaderNodeSeparateXYZ", {0: normal}).outputs[2], 0.4))
    drift = n.noise(place, 0.9, 6.0)
    faces = n.add("ShaderNodeMix", {0: given["Leafy"], 2: n.ramp(leaning, 0.12, 0.92), 3: 0.55}, data_type='FLOAT').outputs[0]
    drift = n.add("ShaderNodeMix", {0: given["Leafy"], 2: drift, 3: n.ramp(n.noise(place, 5.0, 2.0), 0.3, 0.7)}, data_type='FLOAT'
                  ).outputs[0]
    catches = n.math('ADD', n.math('MULTIPLY', faces, 0.62), n.math('MULTIPLY', drift, 0.38))
    line = n.math('MULTIPLY_ADD', snow, -0.74, 0.97)
    lain = n.add("ShaderNodeMapRange", {"Value": catches, "From Min": line, "From Max": n.math('ADD', line, 0.09)},
                 interpolation_type='SMOOTHSTEP').outputs["Result"]
    lain = n.math('MULTIPLY', n.math('MULTIPLY', lain, open_), n.ramp(snow, 0.0, 0.04))
    # Never from below; leaves show some of what lies on them there.
    lain = n.math('MULTIPLY', lain, n.add("ShaderNodeMix", {0: given["Leafy"], 2: n.ramp(up, 0.0, 0.3), 3: n.ramp(
        up, -0.6, 0.1, 0.25, 1.0)}, data_type='FLOAT').outputs[0])
    grains = n.math('ADD', n.math('MULTIPLY', n.noise(place, 3.1, 3.0), 0.05), n.math('MULTIPLY', n.noise(place, 60.0, 2.0), 0.003))
    piled = n.add("ShaderNodeBump", {"Height": n.math('ADD', n.math('MULTIPLY', lain, 0.05), grains), "Distance": 1.0,
                                     "Strength": 0.55, "Normal": own}).outputs[0]
    white = n.add("ShaderNodeBsdfPrincipled", {"Base Color": (0.84, 0.88, 0.94, 1.0), "Roughness": 0.55,
                                               "Specular IOR Level": 0.35, "Normal": piled}).outputs[0]
    covered = n.add("ShaderNodeMixShader", {0: lain, 1: drenched, 2: white}).outputs[0]
    _ = n.add("NodeGroupOutput", {0: covered})
    return tree


def ripple_group(control: bpy.types.Object, roofs: Roofs) -> bpy.types.ShaderNodeTree:
    """The node group that ruffles the normal of water that rain falls on."""
    tree, n = _group("Weather Ripples")
    tree.interface.new_socket("Normal", in_out='INPUT', socket_type='NodeSocketVector').default_value = (0.0, 0.0, 0.0)
    tree.interface.new_socket("Normal", in_out='OUTPUT', socket_type='NodeSocketVector')
    given = n.add("NodeGroupInput").outputs
    dials = Dials(n, control)
    about = n.add("ShaderNodeNewGeometry").outputs
    normal = _given_normal(n, given["Normal"], about["Normal"])
    rings = _rings(n, about["Position"], dials("rain"), dials("t"))
    ruffled = n.add("ShaderNodeBump", {"Height": rings, "Distance": 0.0045, "Normal": normal, "Strength": _sheltered(
        n, roofs, about["Position"], about["Normal"])}).outputs[0]
    _ = n.add("NodeGroupOutput", {0: ruffled})
    return tree


# -- In and out of the materials ------------------------------------------------------------------


def worn_by(scene: bpy.types.Scene) -> list[bpy.types.Material]:
    """The materials of everything that is to be seen, copies included."""
    del scene
    found: dict[int, bpy.types.Material] = {}
    seen: set[int] = set()
    for instance in bpy.context.evaluated_depsgraph_get().object_instances:
        obj = instance.object
        if obj is None or obj.type == 'EMPTY' or OWN in obj or obj.as_pointer() in seen:
            continue
        seen.add(obj.as_pointer())
        slots = [slot.material for slot in obj.material_slots]
        data = getattr(obj.data, "materials", None)  # what a modifier put on
        for material in (*slots, *(data or ())):
            if material is not None:
                original = material.original
                if isinstance(original, bpy.types.Material) and OWN not in original:
                    found[original.session_uid] = original
    return list(found.values())


def bare(scene: bpy.types.Scene) -> list[bpy.types.Object]:
    """What is to be seen and has no material at all."""
    del scene
    return [obj for obj in bpy.context.view_layer.objects if obj.type == 'MESH' and OWN not in obj and obj.library is None
            and isinstance(obj.data, bpy.types.Mesh) and obj.data.library is None and not len(obj.data.materials)
            and obj.display_type not in {'WIRE', 'BOUNDS'} and not obj.hide_render and len(obj.data.polygons)]


def _value(socket: Any, otherwise: float) -> float:
    return otherwise if socket is None or socket.is_linked else float(socket.default_value)


def _words(material: bpy.types.Material) -> set[str]:
    """The words of a material's name: ``AgentCity_yard.001`` has agent, city, yard and 001."""
    return {word.lower() for word in re.findall(r"[A-Z]?[a-z]+|[A-Z]+|[0-9]+", material.name)}


def _shader(node: Any) -> Any:
    """The first Principled BSDF that a node's shader comes from."""
    waiting, seen = [node], set()
    while waiting:
        node = waiting.pop(0)
        if node.name in seen:
            continue
        seen.add(node.name)
        if node.bl_idname == "ShaderNodeBsdfPrincipled":
            return node
        waiting += [link.from_node for socket in node.inputs if socket.type == 'SHADER' for link in socket.links]
    return None


def _scatters(node: Any) -> bool:
    """
    Whether light falls on what a node's shader comes from. Not on a lamp, on nothing at all, or on a character that is
    drawn rather than lit (``agent.toon``): a look like that is all light, and its outline is a dark skin around it
    that snow and water would mirror.
    """
    waiting, seen = [node], set()
    while waiting:
        node = waiting.pop()
        if node is None or node in seen:
            continue
        seen.add(node)
        inner = getattr(node, "node_tree", None)
        if inner is not None:
            waiting += [out for out in inner.nodes if out.bl_idname == "NodeGroupOutput"]
        above = [socket for socket in node.inputs if socket.type == 'SHADER']
        waiting += [link.from_node for socket in above for link in socket.links]
        if inner is None and not above and node.bl_idname not in {*_ONLY_LIGHT, "NodeGroupInput", "NodeGroupOutput"}:
            return True
    return False


def _wears(tree: Any, into: Any, group: bpy.types.ShaderNodeTree, words: set[str], cut_out: bool = False) -> bool:
    """Put the group in front of a shader socket; not where there is only light or air."""
    if not into.is_linked:
        return False
    link = into.links[0]
    source, kind = link.from_socket, link.from_node.bl_idname
    if link.from_node.name.startswith(_NODE):
        link.from_node.node_tree = group
        return True
    if not _scatters(link.from_node):
        return False
    if kind == "ShaderNodeMixShader":
        # A picture cut out by mixing with nothing: the something is what gets wet.
        sides = [socket for socket in link.from_node.inputs if socket.type == 'SHADER']
        clear = [socket.is_linked and socket.links[0].from_node.bl_idname == "ShaderNodeBsdfTransparent" for socket in sides]
        if clear.count(True) == 1:
            return _wears(tree, sides[clear.index(False)], group, words, cut_out=True)
    at = link.to_node.location
    node = tree.nodes.new("ShaderNodeGroup")
    node.name = node.label = _NODE
    node.node_tree = group
    node.location = (at[0] - 10.0, at[1] - 180.0)
    leafy = bool(words & _LEAVES)
    node.inputs["Leafy"].default_value = float(leafy)
    node.inputs["Firm"].default_value = 0.0 if leafy or cut_out or words & _SOFT else 1.0
    shader = _shader(link.from_node)
    if shader is not None:
        inputs = shader.inputs
        metal, clear_ = _value(inputs.get("Metallic"), 0.0), _value(inputs.get("Transmission Weight"), 0.0)
        smooth = 1.0 - min(_value(inputs.get("Roughness"), 0.6) / 0.35, 1.0)
        node.inputs["Soaks"].default_value = (1.0 - metal) * (1.0 - clear_) * (1.0 - 0.8 * smooth)
        for ours, theirs in (("Normal", "Normal"), ("Solid", "Alpha")):
            socket = inputs.get(theirs)
            if socket is not None and socket.is_linked:
                _ = tree.links.new(socket.links[0].from_socket, node.inputs[ours])
            elif socket is not None and theirs == "Alpha":
                node.inputs[ours].default_value = socket.default_value
    _ = tree.links.new(source, node.inputs["Surface"])
    _ = tree.links.new(node.outputs[0], into)
    return True


def _ruffles(tree: Any, group: bpy.types.ShaderNodeTree) -> bool:
    """Put the ripples in front of the normal of water's shader."""
    shader = next((node for node in tree.nodes if node.bl_idname == "ShaderNodeBsdfPrincipled"), None)
    if shader is None:
        return False
    into = shader.inputs["Normal"]
    if into.is_linked and into.links[0].from_node.name.startswith(_RUFFLE):
        into.links[0].from_node.node_tree = group
        return True
    node = tree.nodes.new("ShaderNodeGroup")
    node.name = node.label = _RUFFLE
    node.node_tree = group
    node.location = (shader.location[0] - 220.0, shader.location[1] - 420.0)
    if into.is_linked:
        _ = tree.links.new(into.links[0].from_socket, node.inputs[0])
    _ = tree.links.new(node.outputs[0], into)
    return True


def soak(materials: Iterable[bpy.types.Material], ground: bpy.types.ShaderNodeTree, ripples: bpy.types.ShaderNodeTree
         ) -> tuple[int, list[str]]:
    """Have materials follow the weather. How many do, and the names of those that cannot: linked from other files."""
    count, left = 0, []
    for material in materials:
        tree = material.node_tree
        if material.library is not None:
            left.append(material.name)
            continue
        if tree is None:
            continue
        words = _words(material)
        if words & _WATER:
            count += _ruffles(tree, ripples)
            continue
        if words & {"waterfall", "mist", "foam"}:
            continue
        done = False
        for node in tree.nodes:
            if node.bl_idname == "ShaderNodeOutputMaterial":
                done |= _wears(tree, node.inputs["Surface"], ground, words)
        count += done
    return count, left


def soaked() -> int:
    """How many materials follow the weather."""
    return sum(material.node_tree is not None and any(node.name.startswith(_NODE) for node in material.node_tree.nodes)
               for material in bpy.data.materials if material.library is None)


def unsoak() -> None:
    """Take the weather out of every material of the file, its links as they were."""
    for material in bpy.data.materials:
        tree: Any = None if material.library is not None else material.node_tree
        if tree is None:
            continue
        for node in [node for node in tree.nodes if node.name.startswith(_NODE)]:
            before = node.inputs[0].links[0].from_socket if node.inputs[0].is_linked else None
            after = [link.to_socket for link in node.outputs[0].links]
            tree.nodes.remove(node)
            if before is not None:
                for socket in after:
                    _ = tree.links.new(before, socket)
