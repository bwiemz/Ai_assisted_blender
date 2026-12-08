# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Material polish operators, each on one part: edge wear, a shadow tint from AO, breakup and a
top-down value gradient. They write strengths on the part's corners only, into the
``MASK_ATTRIBUTE`` corner vector (x wear, y AO tint, z breakup) and the ``GRADIENT_ATTRIBUTE``
corner value (the value multiplier less 1), 0 (no effect) on every other corner; record their
parameters in the object's ``RECORD_KEY`` record; and show them:

- on a toon object (``agent.toon.setup``), its material is made again: the ``AgentToon`` group
  reads the attributes and the scalars ``agent.toon.contract`` gives from the record, as an
  engine's material instance does (``agent.export`` bakes the attributes to ``PolishMask``);
- on each Principled BSDF in its materials, nodes put in once mix them into Base Color (wear
  toward white, the AO tint, the value gradient) and Roughness (the breakup). A mesh without the
  attributes reads 0 there, so a material shared with other objects shades them as before; the
  AO tint colour is read from the object (its ``agent_polish_tint`` property), so objects
  sharing a material each keep their own.

An object with neither (no toon material, no Principled BSDF) is refused: nothing would show the
polish. The record and tint go on every object using the mesh (linked duplicates show what it
holds).

The masks come from ``bake_masks`` (``mask_curvature``, ``mask_ao``), which runs first, with its
defaults, when the mesh lacks them.

- ``edge_wear``: ``amount`` where the part curves out most: its vertices' ``mask_curvature``
  quantile 1 - ``width`` (``width`` the share of its vertices worn; never below 0.5, flat) is
  the threshold, and the wear ramps up over a quarter of the rest. Nothing where
  ``mask_curvature`` is 0.5 or less.
- ``shadow_tint_from_ao``: ``strength`` × (1 - ``mask_ao``), toward the base colour times the
  tint (``tint_r``, ``tint_g``, ``tint_b``: one colour per object, the last given).
- ``roughness_breakup``: ``amount`` × Perlin noise in -1..1 with cells ``scale`` × the part's
  size across: the toon shadow's threshold, or a Principled roughness, moves by it.
- ``top_down_gradient``: a value multiplier from ``bottom`` at the part's lowest point (world Z)
  to ``top`` at its highest, changing over ``falloff`` of its height about the middle.
"""

from __future__ import annotations

__all__ = ("GRADIENT_ATTRIBUTE", "MASK_ATTRIBUTE", "RECORD_KEY")

import hashlib
import json
from collections.abc import Mapping
from typing import Any, cast

import bpy
import numpy as np
import numpy.typing as npt
from mathutils import Vector, noise

from ..toon import POLISH_ATTRIBUTE, POLISH_GRADIENT, POLISH_KEY, settings_of, setup
from ._core import OPERATORS, Operator, Param, Region, register

Floats = npt.NDArray[np.float64]

#: The corner vector the operators write: x edge wear, y AO tint, z breakup (``agent.toon.POLISH_ATTRIBUTE``).
MASK_ATTRIBUTE = POLISH_ATTRIBUTE
#: The corner value they write: the value multiplier less 1 (``agent.toon.POLISH_GRADIENT``).
GRADIENT_ATTRIBUTE = POLISH_GRADIENT
#: The object's JSON record of each part's operators and parameters (``agent.toon.POLISH_KEY``).
RECORD_KEY = POLISH_KEY

_MASKS = ("mask_curvature", "mask_cavity", "mask_ao")
#: Prefix of the nodes put in a Principled material.
_NODE = "agent_polish"
#: The object's custom property holding its AO tint colour (RGB), which the Principled nodes read.
_TINT_PROPERTY = "agent_polish_tint"
#: The most bytes a node's name holds in Blender.
_NAME_BYTES = 63
#: The share of the curvature above edge wear's threshold over which the wear ramps up.
_RAMP = 0.25
_WHITE = (1.0, 1.0, 1.0, 1.0)


def _point_floats(mesh: bpy.types.Mesh, name: str) -> Floats:
    found = np.zeros(len(mesh.vertices))
    cast(Any, mesh.attributes[name]).data.foreach_get("value", found)
    return found


def _principled(material: bpy.types.Material | None) -> bool:
    """Whether ``material`` has a Principled BSDF."""
    tree = material.node_tree if material is not None else None
    return tree is not None and any(node.bl_idname == "ShaderNodeBsdfPrincipled" for node in tree.nodes)


def _need_masks(obj: bpy.types.Object, region: Region, op: str) -> None:
    """Refuse an object nothing would show the polish on; run ``bake_masks`` (its defaults) when a
    mask is missing or not a point float."""
    if settings_of(obj) is None and not any(_principled(slot.material) for slot in obj.material_slots):
        raise ValueError(f"{op}: {obj.name!r} has no toon material (agent.toon.setup) and no Principled BSDF in its "
                         "materials, so nothing would show the polish: give it one first")
    mesh = region.mesh
    if all((found := mesh.attributes.get(name)) is not None and found.domain == 'POINT' and found.data_type == 'FLOAT'
           for name in _MASKS):
        return
    bake = OPERATORS["bake_masks"]
    bake.run(obj, region, {param.name: param.default for param in bake.params})


def _attribute(mesh: bpy.types.Mesh, name: str, data_type: str) -> Any:
    """Corner attribute ``name`` of ``data_type``, made (0 everywhere) when missing."""
    found = mesh.attributes.get(name)
    if found is None:
        return cast(Any, mesh.attributes).new(name, data_type, 'CORNER')
    if found.domain != 'CORNER' or found.data_type != data_type:
        raise ValueError(f"{mesh.name!r} has an attribute {name!r} that is a {found.data_type} on {found.domain}, "
                         f"not agent.polish's ({data_type} on CORNER): rename or remove it first")
    return found


def _write(region: Region, channel: int, values: Floats) -> None:
    """Put ``values`` (one per vertex) on the part's corners: the mask vector's ``channel`` (0-2), or the gradient (3)."""
    mesh = region.mesh
    _ = _attribute(mesh, MASK_ATTRIBUTE, 'FLOAT_VECTOR')
    _ = _attribute(mesh, GRADIENT_ATTRIBUTE, 'FLOAT')
    # Looked up once both exist: adding an attribute may move the others' layers.
    vector: Any = mesh.attributes[MASK_ATTRIBUTE]
    gradient: Any = mesh.attributes[GRADIENT_ATTRIBUTE]
    ours = region.in_part[region.corner_faces]
    if channel < 3:
        current = np.zeros(len(mesh.loops) * 3)
        vector.data.foreach_get("vector", current)
        current = current.reshape(-1, 3)
        current[ours, channel] = values[region.corner_verts[ours]]
        vector.data.foreach_set("vector", current.ravel())
    else:
        current = np.zeros(len(mesh.loops))
        gradient.data.foreach_get("value", current)
        current[ours] = values[region.corner_verts[ours]]
        gradient.data.foreach_set("value", current)
    mesh.update()


def _stored(obj: bpy.types.Object) -> dict[str, Any]:
    """The object's record (empty without one, or for one that is not a JSON object)."""
    stored = obj.get(RECORD_KEY)
    try:
        record = json.loads(stored) if isinstance(stored, str) else {}
    except json.JSONDecodeError:
        record = {}
    return cast(dict[str, Any], record) if isinstance(record, dict) else {}


def _tint_of(record: Mapping[str, Any]) -> list[float]:
    """The AO tint colour ``record`` holds (white without one)."""
    tint = record.get("tint")
    return [float(c) for c in cast(list[float], tint)] if isinstance(tint, list) and len(cast(list[Any], tint)) == 3 \
        else list(_WHITE[:3])


def _record(obj: bpy.types.Object, part: str, op: str, params: Mapping[str, Any]) -> list[float]:
    """Store ``params`` as ``op``'s on ``part`` in the object's record; the AO tint colour now (white without one)."""
    record = _stored(obj)
    found = record.get("parts")
    parts = cast(dict[str, Any], found) if isinstance(found, dict) else {}
    own = parts.get(part)
    ops = cast(dict[str, Any], own) if isinstance(own, dict) else {}
    ops[op] = {name: value for name, value in params.items()}
    parts[part] = ops
    record["parts"] = parts
    if op == "shadow_tint_from_ao":
        record["tint"] = [float(params["tint_r"]), float(params["tint_g"]), float(params["tint_b"])]
    obj[RECORD_KEY] = json.dumps(record)
    return _tint_of(record)


def _input(node: bpy.types.Node, identifier: str) -> bpy.types.NodeSocket:
    return next(socket for socket in node.inputs if socket.identifier == identifier)


def _output(node: bpy.types.Node, identifier: str) -> bpy.types.NodeSocket:
    return next(socket for socket in node.outputs if socket.identifier == identifier)


def _feed(tree: bpy.types.NodeTree, socket: bpy.types.NodeSocket, target: bpy.types.NodeSocket) -> None:
    """Give ``target`` what ``socket`` reads now: its link's source, else its value."""
    links = socket.links if socket.is_linked else None
    source = links[0].from_socket if links else None
    if source is not None:
        _ = tree.links.new(source, target)
    else:
        cast(Any, target).default_value = cast(Any, socket).default_value


#: The longest of the polish nodes' name suffixes (``_insert``'s).
_LONGEST_SUFFIX = "ao colour"


def _key(bsdf: bpy.types.Node) -> str:
    """The prefix of the polish nodes' names for ``bsdf``: shortened (a digest of its name) when
    the longest of their names would pass Blender's 63 bytes, so each is kept whole."""
    key = f"{_NODE} {bsdf.name}"
    if len(f"{key} {_LONGEST_SUFFIX}".encode()) <= _NAME_BYTES:
        return key
    return f"{_NODE} {hashlib.sha1(bsdf.name.encode()).hexdigest()[:16]}"


def _tint_node(tree: bpy.types.NodeTree, bsdf: bpy.types.Node) -> bpy.types.Node | None:
    """The tint node of ``bsdf``'s polish, if it has one: under ``_key``, or under the BSDF's own
    name where an older build kept that whole name for a name with room only for ``tint``."""
    found = tree.nodes.get(f"{_key(bsdf)} tint")
    return found if found is not None else tree.nodes.get(f"{_NODE} {bsdf.name} tint")


def _tint(tree: bpy.types.NodeTree, name: str, location: tuple[float, float]) -> bpy.types.Node:
    """The node reading the object's AO tint colour (``_TINT_PROPERTY``)."""
    node = tree.nodes.new("ShaderNodeAttribute")
    node.name = node.label = name
    node.location = location
    cast(Any, node).attribute_type = 'OBJECT'
    cast(Any, node).attribute_name = _TINT_PROPERTY
    return node


def _retint(material: bpy.types.Material, tree: bpy.types.NodeTree, old: bpy.types.Node) -> None:
    """Put the object's tint (``_tint``) where ``old``, a colour node of an earlier polish, was;
    each object using ``material`` without a tint of its own gets the one its record holds."""
    name, location = old.name, (float(old.location.x), float(old.location.y))
    targets: list[bpy.types.NodeSocket] = [link.to_socket for link in cast(Any, old.outputs[0]).links]
    tree.nodes.remove(old)
    node = _tint(tree, name, location)
    for socket in targets:
        _ = tree.links.new(_output(node, "Color"), socket)
    for user in bpy.data.objects:
        if _TINT_PROPERTY not in user and any(slot.material == material for slot in user.material_slots):
            user[_TINT_PROPERTY] = _tint_of(_stored(user))


def _insert(tree: bpy.types.NodeTree, bsdf: bpy.types.Node, key: str) -> None:
    """Put the polish nodes before ``bsdf``'s Base Color and Roughness."""
    nodes, links = tree.nodes, tree.links
    x, y = bsdf.location.x - 1000.0, bsdf.location.y

    def new(kind: str, name: str, dx: float, dy: float, **props: Any) -> bpy.types.Node:
        node = nodes.new(kind)
        node.name = node.label = f"{key} {name}"
        node.location = (x + dx, y + dy)
        for prop, value in props.items():
            setattr(node, prop, value)
        return node

    mask = new("ShaderNodeAttribute", "mask", 0.0, -300.0, attribute_type='GEOMETRY', attribute_name=MASK_ATTRIBUTE)
    gradient = new("ShaderNodeAttribute", "gradient", 0.0, -550.0, attribute_type='GEOMETRY',
                   attribute_name=GRADIENT_ATTRIBUTE)
    split = new("ShaderNodeSeparateXYZ", "split", 200.0, -300.0)
    _ = links.new(_output(mask, "Vector"), split.inputs[0])
    base = bsdf.inputs["Base Color"]
    worn = new("ShaderNodeMix", "wear", 400.0, 0.0, data_type='RGBA')
    _feed(tree, base, _input(worn, "A_Color"))
    cast(Any, _input(worn, "B_Color")).default_value = _WHITE
    _ = links.new(split.outputs["X"], _input(worn, "Factor_Float"))
    tint = _tint(tree, f"{key} tint", (x + 400.0, y - 250.0))
    ao_colour = new("ShaderNodeMix", "ao colour", 600.0, -150.0, data_type='RGBA', blend_type='MULTIPLY')
    cast(Any, _input(ao_colour, "Factor_Float")).default_value = 1.0
    _ = links.new(_output(worn, "Result_Color"), _input(ao_colour, "A_Color"))
    _ = links.new(_output(tint, "Color"), _input(ao_colour, "B_Color"))
    occluded = new("ShaderNodeMix", "ao", 800.0, 0.0, data_type='RGBA')
    _ = links.new(split.outputs["Y"], _input(occluded, "Factor_Float"))
    _ = links.new(_output(worn, "Result_Color"), _input(occluded, "A_Color"))
    _ = links.new(_output(ao_colour, "Result_Color"), _input(occluded, "B_Color"))
    multiplier = new("ShaderNodeMath", "value", 600.0, -550.0, operation='ADD')
    _ = links.new(_output(gradient, "Fac"), multiplier.inputs[0])
    cast(Any, multiplier.inputs[1]).default_value = 1.0
    graded = new("ShaderNodeVectorMath", "graded", 1000.0, 0.0, operation='SCALE')
    _ = links.new(_output(occluded, "Result_Color"), _input(graded, "Vector"))
    _ = links.new(multiplier.outputs[0], _input(graded, "Scale"))
    _ = links.new(_output(graded, "Vector"), base)
    roughness = bsdf.inputs["Roughness"]
    breakup = new("ShaderNodeMath", "breakup", 1000.0, -350.0, operation='ADD', use_clamp=True)
    _feed(tree, roughness, breakup.inputs[0])
    _ = links.new(split.outputs["Z"], breakup.inputs[1])
    _ = links.new(breakup.outputs[0], roughness)


def _show_principled(material: bpy.types.Material) -> None:
    """Mix the polish into each Principled BSDF of ``material`` (nodes put in once)."""
    tree = material.node_tree
    if tree is None:
        return
    for bsdf in [node for node in tree.nodes if node.bl_idname == "ShaderNodeBsdfPrincipled"]:
        found = _tint_node(tree, bsdf)
        if found is None:
            _insert(tree, bsdf, _key(bsdf))
        elif found.bl_idname != "ShaderNodeAttribute":  # an earlier polish's one colour for every object
            _retint(material, tree, found)


def _apply(obj: bpy.types.Object, region: Region, op: str, channel: int, values: Floats,
           params: Mapping[str, Any]) -> None:
    """Write ``values``, record ``params`` on every object using the mesh, and show the result in
    their materials."""
    _write(region, channel, values)
    users = [obj, *(other for other in bpy.data.objects if other.data == obj.data and other != obj)]
    for user in users:
        user[_TINT_PROPERTY] = _record(user, region.part, op, params)
    settings = settings_of(obj)
    if settings is not None:  # the toon material reads the record's scalars: make it again
        _ = setup(obj, settings)
    for user in users:
        for slot in user.material_slots:
            if slot.material is not None:
                _show_principled(slot.material)


def _edge_wear(obj: bpy.types.Object, region: Region, params: Mapping[str, Any]) -> None:
    _need_masks(obj, region, "edge_wear")
    curvature = _point_floats(region.mesh, "mask_curvature")
    width = float(params["width"])
    threshold = max(0.5, float(np.quantile(curvature[region.verts], 1.0 - width)))
    if threshold >= 1.0 or not (curvature[region.verts] > threshold).any():
        raise ValueError(f"edge_wear: no vertex of part {region.part!r} curves out (mask_curvature over 0.5) to wear")
    ramp = (1.0 - threshold) * _RAMP
    wear = float(params["amount"]) * np.clip((curvature - threshold) / ramp, 0.0, 1.0)
    _apply(obj, region, "edge_wear", 0, wear, params)


def _ao_tint(obj: bpy.types.Object, region: Region, params: Mapping[str, Any]) -> None:
    _need_masks(obj, region, "shadow_tint_from_ao")
    occlusion = 1.0 - np.clip(_point_floats(region.mesh, "mask_ao"), 0.0, 1.0)
    _apply(obj, region, "shadow_tint_from_ao", 1, float(params["strength"]) * occlusion, params)


def _breakup(obj: bpy.types.Object, region: Region, params: Mapping[str, Any]) -> None:
    _need_masks(obj, region, "roughness_breakup")
    cell = float(params["scale"]) * max(region.size, 1e-6)
    found = np.zeros(len(region.co))
    for vertex in np.flatnonzero(region.verts).tolist():
        found[vertex] = noise.noise(Vector((region.co[vertex] / cell).tolist()), noise_basis='PERLIN_ORIGINAL')
    _apply(obj, region, "roughness_breakup", 2, float(params["amount"]) * np.clip(found, -1.0, 1.0), params)


def _gradient(obj: bpy.types.Object, region: Region, params: Mapping[str, Any]) -> None:
    _need_masks(obj, region, "top_down_gradient")
    matrix = np.array(obj.matrix_world, dtype=np.float64)
    height = region.co @ matrix[2, :3] + matrix[2, 3]
    ours = height[region.verts]
    low, high = float(ours.min()), float(ours.max())
    along = (height - low) / (high - low) if high > low else np.full(len(height), 0.5)
    t = np.clip((along - 0.5) / float(params["falloff"]) + 0.5, 0.0, 1.0)
    top, bottom = float(params["top"]), float(params["bottom"])
    _apply(obj, region, "top_down_gradient", 3, bottom + (top - bottom) * t - 1.0, params)


_TINT = (("tint_r", 0.55), ("tint_g", 0.45), ("tint_b", 0.7))

_ = register(Operator("edge_wear", ("plastic", "flat_material"),
                      (Param("amount", 0.0, 1.0, 0.3, "fraction"), Param("width", 0.05, 0.5, 0.15, "fraction")),
                      "MATERIAL", _edge_wear))
_ = register(Operator("shadow_tint_from_ao", ("plastic", "flat_material"),
                      (Param("strength", 0.0, 1.0, 0.5, "fraction"),
                       *(Param(name, 0.0, 1.0, default, "fraction", stronger="none") for name, default in _TINT)),
                      "MATERIAL", _ao_tint))
_ = register(Operator("roughness_breakup", ("plastic",),
                      (Param("amount", 0.0, 0.5, 0.15, "fraction"),
                       Param("scale", 0.01, 0.5, 0.1, "size", stronger="none")),
                      "MATERIAL", _breakup))
_ = register(Operator("top_down_gradient", ("flat_material",),
                      (Param("top", 0.7, 1.3, 1.1, "factor"), Param("bottom", 0.7, 1.3, 0.85, "factor", stronger="low"),
                       Param("falloff", 0.1, 1.0, 1.0, "fraction", stronger="none")),
                      "MATERIAL", _gradient))
