# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Toon look-dev: anime cel shading on any mesh, in EEVEE and (``shade``) on the CPU, the same way
the engine material shades it.

``setup`` gives an object a toon material built around one shared shader group, ``AgentToon``,
and an inverted-hull outline (the ``AgentOutline`` Geometry Nodes modifier). Its settings
(``ToonSettings``) are stored on the object as JSON, so any later step reads them back with
``settings_of``. ``light`` makes the one sun every toon material follows.

The shading, in world space (N the shading normal, L toward the light, V toward the viewer;
``smoothstep(a, b, x)`` as GLSL's, ILM channels from the ``ANIME_LIGHTMAP`` packing):

- **Lit:** ``smoothstep(t - s, t + s, 0.5 N·L + 0.5)``, t the ILM green (0.5 without an ILM
  map) and s ``shadow_softness``.
- **Face:** on the ``face_group`` with an ``sdf`` map, lit is ``smoothstep(θ - s, θ + s, T)``
  instead: θ is the light's angle from ``forward`` toward the character's left (``up`` ×
  ``forward``) in the plane of the two, over 180°, and T the map at the UV, or at (1 - u, v)
  when the light is on the right (``agent.face_sdf``'s convention).
- **Ramp tint:** ILM alpha k / (n - 1) picks ``ramp_tints[k]`` of n (white without tints).
- **Colour:** base × tint × mix(``shadow_tint``, 1, lit), plus white × ILM red where
  N·H > 1 - ``specular_size`` (H halfway between L and V), plus ``rim`` × lit colour ×
  smoothstep(0.55, 0.75, 1 - N·V).
"""

from __future__ import annotations

import dataclasses
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, cast

import bpy
from mathutils import Vector

from ._numbers import number, shown
from .schema import build_node_tree, suggest

__all__ = (
    "FACE_ATTRIBUTE",
    "MOST_RAMP_TINTS",
    "ToonSettings",
    "light",
    "remove",
    "settings_of",
    "setup",
)

RGBA = tuple[float, float, float, float]
Vec3 = tuple[float, float, float]

#: Most ``ramp_tints``.
MOST_RAMP_TINTS = 4

_GROUP = "AgentToon"
_OUTLINE_GROUP = "AgentOutline"
_MODIFIER = "AgentOutline"
_LIGHT_NODE = "Light"
_SETTINGS_KEY = "agent_toon"
_ORIGINAL_KEY = "agent_toon_original"
#: Point attribute the outline modifier writes from ``face_group``, read by the toon material.
FACE_ATTRIBUTE = "agent_toon_face"
#: Bumped when a shared group's nodes change, so an older group in a file is rebuilt.
_GROUP_VERSION = 1
_DEFAULT_LIGHT: Vec3 = (0.4, -0.6, 0.7)
_IMAGE_FIELDS = ("base_color", "ilm", "sdf", "highlight", "hair_shadow")


def _rgba(value: object, field: str) -> RGBA:
    if isinstance(value, str) or not isinstance(value, Sequence) or len(value) != 4:
        raise TypeError(f"{field} must be 4 numbers (linear RGBA), not {shown(value)}")
    items: Sequence[object] = value
    return cast(RGBA, tuple(number(c, f"{field}[{i}]", low=0.0) for i, c in enumerate(items)))


def _vec3(value: object, field: str) -> Vec3:
    if isinstance(value, str) or not isinstance(value, Sequence) or len(value) != 3:
        raise TypeError(f"{field} must be 3 numbers, not {shown(value)}")
    items: Sequence[object] = value
    result = cast(Vec3, tuple(number(c, f"{field}[{i}]") for i, c in enumerate(items)))
    if Vector(result).length < 1e-9:
        raise ValueError(f"{field} must not be the zero vector")
    return result


def _name(value: object, field: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value:
        raise TypeError(f"{field} must be a name (a non-empty string) or None, not {shown(value)}")
    return value


@dataclass(frozen=True)
class ToonSettings:
    """
    How ``setup`` shades an object. Colours are linear RGBA; image fields name images in
    ``bpy.data.images``. Checked when made: wrong types raise TypeError and values out of range
    ValueError, each naming the field.
    """

    #: Image name or a colour.
    base_color: str | RGBA = (0.8, 0.8, 0.8, 1.0)
    #: ``ANIME_LIGHTMAP`` image: R specular mask, G shadow threshold, B metallic, A ramp id.
    ilm: str | None = None
    #: Face shadow threshold map (``agent.face_sdf.bake``), used on ``face_group``.
    sdf: str | None = None
    #: UV map for the images; default the active one.
    uv_map: str | None = None
    #: Vertex group of the face, shaded from ``sdf``.
    face_group: str | None = None
    #: The face's forward and up, in object space.
    forward: Vec3 = (0.0, -1.0, 0.0)
    up: Vec3 = (0.0, 0.0, 1.0)
    shadow_tint: RGBA = (0.62, 0.56, 0.72, 1.0)
    #: Half-width of the shadow edge, in 0.5·N·L + 0.5 units (0 to 0.5).
    shadow_softness: float = 0.02
    #: Specular where N·H > 1 - this (0 to 1).
    specular_size: float = 0.08
    #: Rim light strength (0 to 1).
    rim: float = 0.0
    #: Up to 4 tints picked by the ILM ramp id.
    ramp_tints: tuple[RGBA, ...] = ()
    #: Outline thickness in world metres (0 to 1), scaled by the outline attribute's alpha.
    outline_width: float = 0.002
    outline_color: RGBA = (0.12, 0.09, 0.1, 1.0)
    #: Colour attribute whose alpha scales the outline width (``agent.normals.paint_attribute``);
    #: ``setup`` records None when the mesh has no such attribute.
    outline_attribute: str | None = "OutlineNormal"
    #: Hair highlight texture and its UV map (gap 31).
    highlight: str | None = None
    highlight_uv: str = "HighlightUV"
    #: Colour attribute whose alpha is the coverage of strand tips (gap 31).
    alpha_attribute: str | None = None
    #: Hair shadow mask image (Task 97).
    hair_shadow: str | None = None
    #: Drawn over hair, for eyebrows and eyes (Task 93).
    draw_over: bool = False

    def __post_init__(self) -> None:
        # The fields as given: anything, until checked here.
        given: dict[str, object] = {f.name: getattr(self, f.name) for f in dataclasses.fields(self)}
        fix: dict[str, object] = {}
        base = given["base_color"]
        fix["base_color"] = base if isinstance(base, str) and base else _rgba(base, "base_color")
        for field in ("ilm", "sdf", "uv_map", "face_group", "outline_attribute", "highlight",
                      "alpha_attribute", "hair_shadow"):
            fix[field] = _name(given[field], field)
        highlight_uv = given["highlight_uv"]
        if not isinstance(highlight_uv, str) or not highlight_uv:
            raise TypeError(f"highlight_uv must be a non-empty string, not {shown(highlight_uv)}")
        forward, up = _vec3(given["forward"], "forward"), _vec3(given["up"], "up")
        if abs(Vector(forward).normalized().dot(Vector(up).normalized())) > 1.0 - 1e-9:
            raise ValueError(f"forward {forward} and up {up} must not be parallel")
        fix["forward"], fix["up"] = forward, up
        fix["shadow_tint"] = _rgba(given["shadow_tint"], "shadow_tint")
        fix["outline_color"] = _rgba(given["outline_color"], "outline_color")
        fix["shadow_softness"] = number(given["shadow_softness"], "shadow_softness", low=0.0, high=0.5)
        fix["specular_size"] = number(given["specular_size"], "specular_size", low=0.0, high=1.0)
        fix["rim"] = number(given["rim"], "rim", low=0.0, high=1.0)
        fix["outline_width"] = number(given["outline_width"], "outline_width", low=0.0, high=1.0)
        tints = given["ramp_tints"]
        if isinstance(tints, str) or not isinstance(tints, Sequence):
            raise TypeError(f"ramp_tints must be a list of colours, not {shown(tints)}")
        items: Sequence[object] = tints
        if len(items) > MOST_RAMP_TINTS:
            raise ValueError(f"ramp_tints takes at most {MOST_RAMP_TINTS} colours, not {len(items)}")
        fix["ramp_tints"] = tuple(_rgba(t, f"ramp_tints[{i}]") for i, t in enumerate(items))
        if not isinstance(given["draw_over"], bool):
            raise TypeError(f"draw_over must be True or False, not {shown(given['draw_over'])}")
        for field, value in fix.items():
            object.__setattr__(self, field, value)

    def to_dict(self) -> dict[str, Any]:
        """The settings as plain JSON types (tuples become lists)."""
        def plain(value: object) -> object:
            if isinstance(value, tuple):
                return [plain(v) for v in cast(tuple[object, ...], value)]
            return value
        return {f.name: plain(getattr(self, f.name)) for f in dataclasses.fields(self)}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ToonSettings:
        """
        Settings from ``to_dict``'s output (or any subset of the fields; the rest take defaults).

        :raises TypeError: If ``data`` is not a mapping.
        :raises ValueError: For an unknown field, naming the closest.
        """
        given = cast(object, data)
        if not isinstance(given, Mapping):
            raise TypeError(f"settings must be a mapping of field names, not {type(given).__name__}")
        names = [f.name for f in dataclasses.fields(cls)]
        for key in data:
            if key not in names:
                raise ValueError(f"unknown toon setting {key!r}{suggest(str(key), names)}")
        return cls(**{key: _tuples(value) for key, value in data.items()})


def _tuples(value: Any) -> Any:
    """JSON lists (nested too) back to the tuples the settings hold."""
    if isinstance(value, list):
        return tuple(_tuples(v) for v in cast(list[Any], value))
    return value


def _mesh_object(obj: object) -> bpy.types.Object:
    if not isinstance(obj, bpy.types.Object) or not isinstance(obj.data, bpy.types.Mesh):
        what = f"a {obj.type} object" if isinstance(obj, bpy.types.Object) else type(obj).__name__
        raise TypeError(f"obj must be a mesh object, not {what}")
    return obj


def _materials(obj: bpy.types.Object) -> list[bpy.types.Material | None]:
    return [slot.material for slot in obj.material_slots]


def _original_materials(obj: bpy.types.Object) -> list[bpy.types.Material | None]:
    """The materials before ``setup`` (they are recorded by name on the object while set up)."""
    recorded = obj.get(_ORIGINAL_KEY)
    if recorded is None:
        return _materials(obj)
    return [bpy.data.materials.get(name) if name else None for name in cast(Sequence[str], recorded)]


def _base_color_of(material: bpy.types.Material | None) -> str | RGBA | None:
    """A Principled BSDF's Base Color: the image linked into it, else its value."""
    tree = material.node_tree if material is not None else None
    if tree is None:
        return None
    for node in tree.nodes:
        if node.bl_idname != "ShaderNodeBsdfPrincipled":
            continue
        base = node.inputs.get("Base Color")
        if base is None:
            return None
        for link in tree.links:
            source = link.from_node
            if link.to_socket == base and isinstance(source, bpy.types.ShaderNodeTexImage) \
                    and source.image is not None:
                return source.image.name
        # Defined per socket subclass, so the NodeSocket stub does not have it.
        value = cast(Sequence[float], getattr(base, "default_value"))  # noqa: B009
        return cast(RGBA, tuple(float(c) for c in value))
    return None


def _resolve(obj: bpy.types.Object, settings: ToonSettings | Mapping[str, Any] | None,
             overrides: Mapping[str, Any]) -> ToonSettings:
    if settings is None:
        fields: dict[str, Any] = {}
        originals = _original_materials(obj)
        base = _base_color_of(next((m for m in originals if m is not None), None))
        if base is not None and "base_color" not in overrides:
            fields["base_color"] = base
        result = ToonSettings.from_dict({**fields, **overrides})
    else:
        result = settings if isinstance(settings, ToonSettings) else ToonSettings.from_dict(settings)
        if overrides:
            result = ToonSettings.from_dict({**result.to_dict(), **overrides})
    return result


def _image(name: str, field: str) -> bpy.types.Image:
    image = bpy.data.images.get(name)
    if image is None:
        raise ValueError(f"{field}: there is no image {name!r}{suggest(name, bpy.data.images.keys())}")
    return image


def _outline_modifier(obj: bpy.types.Object) -> bpy.types.Modifier | None:
    return next((m for m in obj.modifiers if m.name == _MODIFIER), None)


def _check(obj: bpy.types.Object, settings: ToonSettings) -> ToonSettings:
    """Names in ``settings`` that must exist; the outline attribute dropped when the mesh lacks it."""
    mesh = cast(bpy.types.Mesh, obj.data)
    for field in _IMAGE_FIELDS:
        value = getattr(settings, field)
        if isinstance(value, str):
            _ = _image(value, field)
    if settings.uv_map is not None and mesh.uv_layers.get(settings.uv_map) is None:
        raise ValueError(f"uv_map: {mesh.name!r} has no UV map {settings.uv_map!r}"
                         f"{suggest(settings.uv_map, mesh.uv_layers.keys())}")
    if settings.face_group is not None and obj.vertex_groups.get(settings.face_group) is None:
        raise ValueError(f"face_group: {obj.name!r} has no vertex group {settings.face_group!r}"
                         f"{suggest(settings.face_group, obj.vertex_groups.keys())}")
    existing = _outline_modifier(obj)
    if existing is not None and not isinstance(existing, bpy.types.NodesModifier):
        raise ValueError(f"{obj.name!r} has a {existing.type} modifier named {_MODIFIER!r}; rename it first")
    attribute = mesh.attributes.get(settings.outline_attribute) if settings.outline_attribute else None
    if settings.outline_attribute is not None and (
            attribute is None or attribute.data_type not in {'FLOAT_COLOR', 'BYTE_COLOR'}):
        return dataclasses.replace(settings, outline_attribute=None)
    return settings


class _Graph:
    """A ``build_node_tree`` spec, written a node at a time."""

    def __init__(self) -> None:
        self.nodes: dict[str, dict[str, Any]] = {}
        self.links: list[list[str]] = []

    def add(self, key: str, node_type: str, props: Mapping[str, Any] | None = None,
            inputs: Mapping[str, Any] | None = None) -> str:
        """Add a node; ``inputs`` values that are ``"node.socket"`` strings are links."""
        constants: dict[str, Any] = {}
        for socket, value in (inputs or {}).items():
            if isinstance(value, str) and "." in value:
                self.links.append([value, f"{key}.{socket}"])
            else:
                constants[socket] = value
        self.nodes[key] = {"type": node_type, "props": dict(props or {}), "inputs": constants}
        return key

    def math(self, key: str, operation: str, *args: float | str) -> str:
        names = ("Value", "Value_001", "Value_002")
        _ = self.add(key, "ShaderNodeMath", {"operation": operation}, dict(zip(names, args, strict=False)))
        return f"{key}.Value"

    def vector(self, key: str, operation: str, *args: Any, out: str = "Vector") -> str:
        names = ("Vector", "Vector_001", "Vector_002") if operation != "SCALE" else ("Vector", "Scale")
        _ = self.add(key, "ShaderNodeVectorMath", {"operation": operation}, dict(zip(names, args, strict=False)))
        return f"{key}.{out}"

    def smoothstep(self, key: str, low: str, high: str, value: str) -> str:
        _ = self.add(key, "ShaderNodeMapRange", {"interpolation_type": 'SMOOTHSTEP'},
                     {"Value": value, "From Min": low, "From Max": high, "To Min": 0.0, "To Max": 1.0})
        return f"{key}.Result"

    def mix(self, key: str, factor: str | float, a: Any, b: Any, data_type: str = 'RGBA') -> str:
        suffix = "Color" if data_type == 'RGBA' else "Float"
        _ = self.add(key, "ShaderNodeMix", {"data_type": data_type},
                     {"Factor_Float": factor, f"A_{suffix}": a, f"B_{suffix}": b})
        return f"{key}.Result_{suffix}"

    def spec(self) -> dict[str, Any]:
        return {"nodes": self.nodes, "links": self.links}


_TreeType = Literal['ShaderNodeTree', 'GeometryNodeTree']


def _new_group(name: str, tree_type: _TreeType, sockets: Sequence[tuple[str, str, str, Any]]) -> bpy.types.NodeTree:
    """A node group with the interface ``sockets``: (name, INPUT/OUTPUT, socket type, default)."""
    tree = bpy.data.node_groups.new(name, tree_type)
    assert tree is not None
    interface = tree.interface
    assert interface is not None
    for socket_name, in_out, socket_type, default in sockets:
        # socket_type takes any socket idname; the stub lists only 'DEFAULT'.
        item = interface.new_socket(socket_name, in_out=in_out, socket_type=socket_type)  # pyright: ignore[reportArgumentType]
        if default is not None:
            item.default_value = default  # pyright: ignore[reportAttributeAccessIssue]
    tree[_SETTINGS_KEY] = _GROUP_VERSION
    return tree


def _ours(name: str, tree_type: _TreeType) -> bpy.types.NodeTree | None:
    """
    This module's group ``name`` if the file has a current one (an outdated one stays for what
    uses it, and a new one is made beside it).
    """
    for tree in bpy.data.node_groups:
        if tree.bl_idname == tree_type and tree.name.startswith(name) and tree.get(_SETTINGS_KEY) == _GROUP_VERSION:
            return tree
    return None


_TOON_SOCKETS: tuple[tuple[str, str, str, Any], ...] = (
    ("Base Color", 'INPUT', "NodeSocketColor", (0.8, 0.8, 0.8, 1.0)),
    ("ILM", 'INPUT', "NodeSocketColor", (0.0, 0.5, 0.0, 1.0)),
    ("Ramp ID", 'INPUT', "NodeSocketFloat", 0.0),
    ("Ramp Count", 'INPUT', "NodeSocketFloat", 0.0),
    ("Tint 1", 'INPUT', "NodeSocketColor", (1.0, 1.0, 1.0, 1.0)),
    ("Tint 2", 'INPUT', "NodeSocketColor", (1.0, 1.0, 1.0, 1.0)),
    ("Tint 3", 'INPUT', "NodeSocketColor", (1.0, 1.0, 1.0, 1.0)),
    ("Tint 4", 'INPUT', "NodeSocketColor", (1.0, 1.0, 1.0, 1.0)),
    ("Shadow Tint", 'INPUT', "NodeSocketColor", (0.62, 0.56, 0.72, 1.0)),
    ("Softness", 'INPUT', "NodeSocketFloat", 0.02),
    ("Specular Size", 'INPUT', "NodeSocketFloat", 0.08),
    ("Rim", 'INPUT', "NodeSocketFloat", 0.0),
    ("Face", 'INPUT', "NodeSocketFloat", 0.0),
    ("SDF", 'INPUT', "NodeSocketFloat", 0.0),
    ("SDF Mirrored", 'INPUT', "NodeSocketFloat", 0.0),
    ("Forward", 'INPUT', "NodeSocketVector", (0.0, -1.0, 0.0)),
    ("Up", 'INPUT', "NodeSocketVector", (0.0, 0.0, 1.0)),
    ("Shader", 'OUTPUT', "NodeSocketShader", None),
    ("Color", 'OUTPUT', "NodeSocketColor", None),
)


def _toon_spec() -> dict[str, Any]:
    """The ``AgentToon`` shader group's nodes: the shading in the module docstring."""
    g = _Graph()
    light = Vector(_DEFAULT_LIGHT).normalized()
    _ = g.add("in", "NodeGroupInput")
    _ = g.add(_LIGHT_NODE, "ShaderNodeCombineXYZ", inputs={"X": light.x, "Y": light.y, "Z": light.z})
    _ = g.add("geo", "ShaderNodeNewGeometry")
    l_dir = g.vector("l", 'NORMALIZE', f"{_LIGHT_NODE}.Vector")
    ndl = g.vector("ndl", 'DOT_PRODUCT', "geo.Normal", l_dir, out="Value")
    half = g.math("half", 'MULTIPLY_ADD', ndl, 0.5, 0.5)
    _ = g.add("ilm", "ShaderNodeSeparateColor", inputs={"Color": "in.ILM"})
    soft = g.math("soft", 'MAXIMUM', "in.Softness", 1e-4)
    lit_n = g.smoothstep("lit_n", g.math("t_lo", 'SUBTRACT', "ilm.Green", soft),
                         g.math("t_hi", 'ADD', "ilm.Green", soft), half)

    # Face: the light's angle from forward toward the left, over 180 degrees, against the map.
    for key, socket in (("fwd", "in.Forward"), ("upw", "in.Up")):
        _ = g.add(f"{key}_w", "ShaderNodeVectorTransform",
                  {"vector_type": 'VECTOR', "convert_from": 'OBJECT', "convert_to": 'WORLD'}, {"Vector": socket})
    fwd = g.vector("fwd", 'NORMALIZE', "fwd_w.Vector")
    left = g.vector("left", 'NORMALIZE', g.vector("left_x", 'CROSS_PRODUCT', g.vector("upn", 'NORMALIZE', "upw_w.Vector"),
                                                  fwd))
    lf = g.vector("lf", 'DOT_PRODUCT', l_dir, fwd, out="Value")
    ll = g.vector("ll", 'DOT_PRODUCT', l_dir, left, out="Value")
    theta = g.math("theta", 'DIVIDE', g.math("angle", 'ARCTAN2', g.math("ll_abs", 'ABSOLUTE', ll), lf), math.pi)
    on_left = g.math("on_left", 'GREATER_THAN', ll, 0.0)
    sdf = g.mix("sdf", on_left, "in.SDF Mirrored", "in.SDF", 'FLOAT')
    lit_f = g.smoothstep("lit_f", g.math("a_lo", 'SUBTRACT', theta, soft), g.math("a_hi", 'ADD', theta, soft), sdf)
    face = g.math("face", 'GREATER_THAN', "in.Face", 0.5)
    lit = g.mix("lit", face, lit_n, lit_f, 'FLOAT')

    # Ramp tint: Tint k+1 from ramp id k / (n - 1); the material repeats the last tint.
    index = g.math("index", 'ROUND', g.math("id_scaled", 'MULTIPLY', "in.Ramp ID",
                                            g.math("count", 'MAXIMUM', g.math("count_1", 'SUBTRACT', "in.Ramp Count", 1.0),
                                                   0.0)))
    tint = "in.Tint 1"
    for k in (2, 3, 4):
        tint = g.mix(f"tint{k}", g.math(f"pick{k}", 'GREATER_THAN', index, k - 1.5), tint, f"in.Tint {k}")
    colour = g.mix("base_tint", 1.0, "in.Base Color", tint)
    _ = g.nodes["base_tint"]["props"].update(blend_type='MULTIPLY')
    shadow = g.mix("shadowed", 1.0, colour, "in.Shadow Tint")
    _ = g.nodes["shadowed"]["props"].update(blend_type='MULTIPLY')
    shaded = g.mix("shaded", lit, shadow, colour)

    # Specular and rim.
    h = g.vector("h", 'NORMALIZE', g.vector("lv", 'ADD', l_dir, "geo.Incoming"))
    ndh = g.vector("ndh", 'DOT_PRODUCT', "geo.Normal", h, out="Value")
    spec = g.math("spec", 'MULTIPLY', "ilm.Red",
                  g.math("spec_on", 'GREATER_THAN', ndh, g.math("spec_edge", 'SUBTRACT', 1.0, "in.Specular Size")))
    ndv = g.vector("ndv", 'DOT_PRODUCT', "geo.Normal", "geo.Incoming", out="Value")
    _ = g.add("rim_edge", "ShaderNodeMapRange", {"interpolation_type": 'SMOOTHSTEP'},
              {"Value": g.math("fresnel", 'SUBTRACT', 1.0, ndv), "From Min": 0.55, "From Max": 0.75})
    rim = g.math("rim", 'MULTIPLY', g.math("rim_lit", 'MULTIPLY', "rim_edge.Result", lit), "in.Rim")
    with_rim = g.mix("with_rim", rim, shaded, colour)
    _ = g.nodes["with_rim"]["props"].update(blend_type='ADD')
    final = g.mix("final", spec, with_rim, (1.0, 1.0, 1.0, 1.0))
    _ = g.nodes["final"]["props"].update(blend_type='ADD', clamp_result=True)
    _ = g.add("emit", "ShaderNodeEmission", inputs={"Color": final, "Strength": 1.0})
    _ = g.add("out", "NodeGroupOutput", inputs={"Shader": "emit.Emission", "Color": final})
    return g.spec()


def _drive(group: bpy.types.NodeTree, sun: bpy.types.Object) -> None:
    """Point the group's light vector at ``sun``'s +Z axis (the direction toward a sun)."""
    node = group.nodes[_LIGHT_NODE]
    for k, axis in enumerate("XYZ"):
        socket = node.inputs[axis]
        _ = socket.driver_remove("default_value")
        curve = socket.driver_add("default_value")
        assert isinstance(curve, bpy.types.FCurve)  # one curve: default_value is a single float
        driver = curve.driver
        assert driver is not None
        driver.type = 'SUM'
        variable = driver.variables.new()
        variable.type = 'SINGLE_PROP'
        target = variable.targets[0]
        target.id_type = 'OBJECT'
        target.id = sun
        # matrix_world is stored column by column: [2] is the +Z axis.
        target.data_path = f"matrix_world[2][{k}]"


def _is_sun(obj: bpy.types.Object) -> bool:
    data = obj.data
    return isinstance(data, bpy.types.Light) and data.type == 'SUN'


def _light_object(name: str) -> bpy.types.Object | None:
    obj = bpy.data.objects.get(name)
    return obj if obj is not None and _is_sun(obj) else None


def _toon_group(created: list[bpy.types.ID]) -> bpy.types.NodeTree:
    group = _ours(_GROUP, "ShaderNodeTree")
    if group is not None:
        return group
    group = _new_group(_GROUP, "ShaderNodeTree", _TOON_SOCKETS)
    created.append(group)
    _ = build_node_tree(group, _toon_spec())
    sun = _light_object("AgentToonLight")
    if sun is not None:
        _drive(group, sun)
    return group


_OUTLINE_SOCKETS: tuple[tuple[str, str, str, Any], ...] = (
    ("Geometry", 'INPUT', "NodeSocketGeometry", None),
    ("Width", 'INPUT', "NodeSocketFloat", 0.002),
    ("Attribute", 'INPUT', "NodeSocketString", None),
    ("Face Group", 'INPUT', "NodeSocketString", None),
    ("Material", 'INPUT', "NodeSocketMaterial", None),
    ("Geometry", 'OUTPUT', "NodeSocketGeometry", None),
)


def _outline_spec() -> dict[str, Any]:
    """
    The inverted hull: the mesh, plus a copy pushed out along normals smoothed across split
    vertices (those of the mesh welded by position) by Width (world metres, so divided by the
    object's mean scale) × the attribute's alpha, flipped, in the outline material.
    """
    g = _Graph()
    _ = g.add("in", "NodeGroupInput")
    _ = g.add("face_attr", "GeometryNodeInputNamedAttribute", {"data_type": 'FLOAT'}, {"Name": "in.Face Group"})
    _ = g.add("store", "GeometryNodeStoreNamedAttribute", {"data_type": 'FLOAT', "domain": 'POINT'},
              {"Geometry": "in.Geometry", "Name": FACE_ATTRIBUTE, "Value": "face_attr.Attribute"})
    _ = g.add("weld", "GeometryNodeMergeByDistance", inputs={"Geometry": "in.Geometry", "Distance": 1e-5})
    _ = g.add("position", "GeometryNodeInputPosition")
    _ = g.add("normal", "GeometryNodeInputNormal")
    _ = g.add("nearest", "GeometryNodeSampleNearest", {"domain": 'POINT'},
              {"Geometry": "weld.Geometry", "Sample Position": "position.Position"})
    _ = g.add("smooth", "GeometryNodeSampleIndex", {"data_type": 'FLOAT_VECTOR', "domain": 'POINT'},
              {"Geometry": "weld.Geometry", "Value": "normal.Normal", "Index": "nearest.Index"})
    direction = g.vector("direction", 'NORMALIZE', "smooth.Value")
    _ = g.add("attr", "GeometryNodeInputNamedAttribute", {"data_type": 'FLOAT_COLOR'}, {"Name": "in.Attribute"})
    _ = g.add("rgba", "FunctionNodeSeparateColor", inputs={"Color": "attr.Attribute"})
    _ = g.add("alpha", "GeometryNodeSwitch", {"input_type": 'FLOAT'},
              {"Switch": "attr.Exists", "False": 1.0, "True": "rgba.Alpha"})
    _ = g.add("self", "GeometryNodeSelfObject")
    _ = g.add("info", "GeometryNodeObjectInfo", {"transform_space": 'ORIGINAL'}, {"Object": "self.Self Object"})
    scale = g.vector("scale", 'DOT_PRODUCT', "info.Scale", (1.0 / 3.0,) * 3, out="Value")
    width = g.math("width", 'DIVIDE', "in.Width", g.math("scale_abs", 'ABSOLUTE', scale))
    amount = g.math("amount", 'MULTIPLY', width, "alpha.Output")
    offset = g.vector("offset", 'SCALE', direction, amount)
    _ = g.add("push", "GeometryNodeSetPosition", inputs={"Geometry": "in.Geometry", "Offset": offset})
    _ = g.add("flip", "GeometryNodeFlipFaces", inputs={"Mesh": "push.Geometry"})
    _ = g.add("material", "GeometryNodeSetMaterial", inputs={"Geometry": "flip.Mesh", "Material": "in.Material"})
    _ = g.add("join", "GeometryNodeJoinGeometry")
    # A new link goes to the top of a multi-input: the mesh's link last puts it first.
    g.links += [["material.Geometry", "join.Geometry"], ["store.Geometry", "join.Geometry"]]
    _ = g.add("out", "NodeGroupOutput", inputs={"Geometry": "join.Geometry"})
    return g.spec()


def _outline_group(created: list[bpy.types.ID]) -> bpy.types.NodeTree:
    group = _ours(_OUTLINE_GROUP, "GeometryNodeTree")
    if group is not None:
        return group
    group = _new_group(_OUTLINE_GROUP, "GeometryNodeTree", _OUTLINE_SOCKETS)
    created.append(group)
    _ = build_node_tree(group, _outline_spec())
    cast(bpy.types.GeometryNodeTree, group).is_modifier = True
    return group


def _material(name: str, created: list[bpy.types.ID]) -> bpy.types.Material:
    """Material ``name``, emptied, made when missing."""
    material = bpy.data.materials.get(name)
    if material is None:
        material = bpy.data.materials.new(name)
        created.append(material)
    return material


def _toon_material(obj: bpy.types.Object, settings: ToonSettings, group: bpy.types.NodeTree,
                   created: list[bpy.types.ID]) -> bpy.types.Material:
    material = _material(f"{_GROUP}_{obj.name}", created)
    g = _Graph()
    tints = list(settings.ramp_tints) or [(1.0, 1.0, 1.0, 1.0)]
    tints += [tints[-1]] * (MOST_RAMP_TINTS - len(tints))
    inputs: dict[str, Any] = {
        "Shadow Tint": settings.shadow_tint, "Softness": settings.shadow_softness,
        "Specular Size": settings.specular_size, "Rim": settings.rim,
        "Ramp Count": float(len(settings.ramp_tints)), "Forward": settings.forward, "Up": settings.up,
        **{f"Tint {k + 1}": tint for k, tint in enumerate(tints)},
    }
    _ = g.add("uv", "ShaderNodeUVMap", {"uv_map": settings.uv_map or ""})

    def texture(key: str, image_name: str, vector: str = "uv.UV") -> str:
        _ = g.add(key, "ShaderNodeTexImage", {"image": _image(image_name, key)}, {"Vector": vector})
        return key

    if isinstance(settings.base_color, str):
        inputs["Base Color"] = f"{texture('base_color', settings.base_color)}.Color"
    else:
        inputs["Base Color"] = settings.base_color
    if settings.ilm is not None:
        inputs["ILM"] = f"{texture('ilm', settings.ilm)}.Color"
        inputs["Ramp ID"] = "ilm.Alpha"
    if settings.sdf is not None and settings.face_group is not None:
        _ = g.add("uv_split", "ShaderNodeSeparateXYZ", inputs={"Vector": "uv.UV"})
        _ = g.add("uv_mirror", "ShaderNodeCombineXYZ",
                  inputs={"X": g.math("flip_u", 'SUBTRACT', 1.0, "uv_split.X"), "Y": "uv_split.Y"})
        inputs["SDF"] = f"{texture('sdf', settings.sdf)}.Color"
        inputs["SDF Mirrored"] = f"{texture('sdf_mirrored', settings.sdf, 'uv_mirror.Vector')}.Color"
        _ = g.add("face", "ShaderNodeAttribute", {"attribute_type": 'GEOMETRY', "attribute_name": FACE_ATTRIBUTE})
        inputs["Face"] = "face.Fac"
    _ = g.add("toon", "ShaderNodeGroup", {"node_tree": group}, inputs)
    _ = g.add("output", "ShaderNodeOutputMaterial", inputs={"Surface": "toon.Shader"})
    _ = build_node_tree(material, g.spec())
    return material


def _outline_material(obj: bpy.types.Object, settings: ToonSettings,
                      created: list[bpy.types.ID]) -> bpy.types.Material:
    material = _material(f"{_OUTLINE_GROUP}_{obj.name}", created)
    material.use_backface_culling = True
    g = _Graph()
    _ = g.add("emit", "ShaderNodeEmission", inputs={"Color": settings.outline_color, "Strength": 1.0})
    _ = g.add("output", "ShaderNodeOutputMaterial", inputs={"Surface": "emit.Emission"})
    _ = build_node_tree(material, g.spec())
    return material


def _modifier_input(modifier: bpy.types.NodesModifier, identifier: str) -> Any:
    """The modifier's input socket ``identifier`` (its ``value`` is the input's value)."""
    properties = modifier.properties
    assert properties is not None
    return getattr(getattr(properties, "inputs"), identifier)  # noqa: B009 (missing from the stub)


def _socket_ids(group: bpy.types.NodeTree) -> dict[str, str]:
    interface = group.interface
    assert interface is not None
    return {item.name: item.identifier for item in interface.items_tree
            if isinstance(item, bpy.types.NodeTreeInterfaceSocket) and item.in_out == 'INPUT'}


def setup(obj: bpy.types.Object, settings: ToonSettings | Mapping[str, Any] | None = None,
          **overrides: Any) -> ToonSettings:
    """
    Give ``obj`` the toon look: material ``AgentToon_<obj>`` (around the shared ``AgentToon``
    group) in every material slot (one is added to a mesh without any), and the ``AgentOutline``
    modifier, an inverted hull in material ``AgentOutline_<obj>`` (emission, back faces
    culled). Calling it again updates the look; the original materials are kept for ``remove``.

    The settings are stored on the object (``settings_of`` reads them). ILM and SDF images
    should be non-colour data. The hull moves points along normals smoothed across split
    vertices, so it does not tear at UV seams or hard edges.

    :param settings: ``ToonSettings``, a mapping of its fields, or None: the defaults, with the
        base colour taken from the first material's Principled Base Color (its image, else
        its colour).
    :param overrides: Fields to change, e.g. ``outline_width=0.004``.
    :return: The settings used: ``outline_attribute`` is None when the mesh has no colour
        attribute of that name.
    :raises TypeError: If ``obj`` is not a mesh object, or for a field of the wrong type.
    :raises ValueError: For a value out of range, or an image, UV map or vertex group that does not
        exist, naming the field. Nothing is changed then.
    """
    obj = _mesh_object(obj)
    resolved = _check(obj, _resolve(obj, settings, overrides))
    mesh = cast(bpy.types.Mesh, obj.data)
    created: list[bpy.types.ID] = []
    before = _materials(obj)
    modifier: bpy.types.NodesModifier | None = None
    try:
        group = _toon_group(created)
        outline = _outline_group(created)
        toon_material = _toon_material(obj, resolved, group, created)
        outline_material = _outline_material(obj, resolved, created)
        existing = _outline_modifier(obj)
        if isinstance(existing, bpy.types.NodesModifier):
            found = existing
        else:
            modifier = cast(bpy.types.NodesModifier, obj.modifiers.new(_MODIFIER, 'NODES'))
            found = modifier
        found.node_group = outline
        ids = _socket_ids(outline)
        for socket, value in (("Width", resolved.outline_width), ("Attribute", resolved.outline_attribute or ""),
                              ("Face Group", resolved.face_group or ""), ("Material", outline_material)):
            _modifier_input(found, ids[socket]).value = value
        if _ORIGINAL_KEY not in obj:
            obj[_ORIGINAL_KEY] = [m.name if m is not None else "" for m in before]
        if not obj.material_slots:
            mesh.materials.append(toon_material)
        for slot in obj.material_slots:
            slot.material = toon_material
        obj[_SETTINGS_KEY] = json.dumps(resolved.to_dict())
    except BaseException:
        if modifier is not None:
            obj.modifiers.remove(modifier)
        if len(before) == 0:
            mesh.materials.clear()
        for slot, material in zip(obj.material_slots, before, strict=False):
            slot.material = material
        for datablock in reversed(created):
            if isinstance(datablock, bpy.types.Material):
                bpy.data.materials.remove(datablock)
            elif isinstance(datablock, bpy.types.NodeTree):
                bpy.data.node_groups.remove(datablock)
        raise
    return resolved


def settings_of(obj: bpy.types.Object) -> ToonSettings | None:
    """The settings ``setup`` stored on ``obj``, or None when it is not set up."""
    stored = obj.get(_SETTINGS_KEY)
    if not isinstance(stored, str):
        return None
    return ToonSettings.from_dict(json.loads(stored))


def remove(obj: bpy.types.Object) -> None:
    """
    Undo ``setup``: the original materials back in their slots (a slot ``setup`` added is
    removed), the outline modifier and the stored settings removed, and the object's toon and
    outline materials deleted once nothing uses them. The shared groups stay. Does nothing on an
    object that is not set up.

    :raises TypeError: If ``obj`` is not a mesh object.
    """
    obj = _mesh_object(obj)
    if _SETTINGS_KEY not in obj and _ORIGINAL_KEY not in obj:
        return
    mesh = cast(bpy.types.Mesh, obj.data)
    originals = _original_materials(obj)
    toon_materials = {m for m in _materials(obj) if m is not None and m.name.startswith(_GROUP)}
    if not originals:
        # setup added the one slot. (clear, not pop: pop leaves the object's slot count stale.)
        mesh.materials.clear()
    for slot, material in zip(obj.material_slots, originals, strict=False):
        slot.material = material
    outline = _outline_modifier(obj)
    if isinstance(outline, bpy.types.NodesModifier):
        ids = _socket_ids(outline.node_group) if outline.node_group is not None else {}
        material = _modifier_input(outline, ids["Material"]).value if "Material" in ids else None
        obj.modifiers.remove(outline)
        if isinstance(material, bpy.types.Material):
            toon_materials.add(material)
    for key in (_SETTINGS_KEY, _ORIGINAL_KEY):
        if key in obj:
            del obj[key]
    for material in toon_materials:
        if material.users == 0:
            bpy.data.materials.remove(material)


def light(direction: Sequence[float] = _DEFAULT_LIGHT, *, name: str = "AgentToonLight") -> bpy.types.Object:
    """
    The sun every toon material shades with: made (or re-aimed) so it shines from ``direction``,
    and wired by drivers into the shared ``AgentToon`` group, so moving it relights every toon
    object. Drivers on a group take effect once a material in the scene uses it.

    :param direction: Toward the light, in world space.
    :raises ValueError: For a zero or non-finite direction, an empty name, or if an object ``name``
        exists and is not a sun.
    """
    aim = Vector(_vec3(direction, "direction")).normalized()
    if not name:
        raise ValueError("name must not be empty")
    sun = bpy.data.objects.get(name)
    if sun is not None and not _is_sun(sun):
        raise ValueError(f"name: object {name!r} exists and is not a sun light")
    if sun is None:
        data = bpy.data.lights.new(name, 'SUN')
        sun = bpy.data.objects.new(name, data)
        scene = bpy.context.scene
        assert scene is not None
        scene.collection.objects.link(sun)
    sun.rotation_mode = 'XYZ'
    sun.rotation_euler = aim.to_track_quat('Z', 'Y').to_euler()
    _drive(_toon_group([]), sun)
    return sun
