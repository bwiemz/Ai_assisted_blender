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
``settings_of``. ``light`` makes the one sun every toon material follows. ``contract`` is what
an engine's toon material needs to shade the object the same way, by parameter name
(``agent.export.export_asset(toon=True)`` writes it beside the asset).

The shading, in world space (N the shading normal, L toward the light, V toward the viewer;
``smoothstep(a, b, x)`` as GLSL's, ILM channels from the ``ANIME_LIGHTMAP`` packing):

- **Lit:** ``smoothstep(t - s, t + s, 0.5 N·L + 0.5)``, t the ILM green (0.5 without an ILM
  map) and s ``shadow_softness``.
- **Face:** on the ``face_group`` with an ``sdf`` map, lit is ``smoothstep(θ - s, θ + s, T)``
  instead: θ is the light's angle from ``forward`` toward the character's left (``up`` ×
  ``forward``) in the plane of the two, over 180°, and T the map at the UV, or at
  (2 · ``sdf_mirror_u`` - u, v) when the light is on the right (``agent.face_sdf``'s convention).
- **Hair shadow:** with a ``hair_shadow`` mask (``agent.hair.shadow_mask``), lit (either of
  the above) is multiplied by its red at the UV.
- **Ramp tint:** ILM alpha k / (n - 1) picks ``ramp_tints[k]`` of n (white without tints).
- **Colour:** base × tint × mix(``shadow_tint``, 1, lit), plus white × ILM red where
  N·H > 1 - ``specular_size`` (H halfway between L and V), plus ``rim`` × lit colour ×
  smoothstep(0.55, 0.75, 1 - N·V), plus white × lit × the ``highlight`` image's red at UV map
  ``highlight_uv`` (hair's angel ring: ``agent.hair.highlight_uvs``).
- **Polish** (``agent.polish``'s material operators): with W, A and B the ``POLISH_ATTRIBUTE``
  corner vector's components, G the ``POLISH_GRADIENT`` corner value and the scalars
  ``contract`` gives from the ``POLISH_KEY`` record, t gains 2 B × ``RoughBreakup``, and the
  base × tint colour c becomes mix(c, white, W × ``EdgeWear``), then mix(that, that ×
  ``AOTintColor``, A × ``AOTint``), times ``GradientBottom`` + (``GradientTop`` -
  ``GradientBottom``) × (0.3 + G) / 0.6. Without the attributes (read as 0) nothing changes.
- **Alpha:** with an ``alpha_attribute``, the surface is not drawn where it is under 0.5 (an
  alpha test: hair tips, ``agent.hair.tip_alpha``), the outline neither; with
  ``alpha_from_base_color``, likewise where the base colour image's alpha is (lace,
  ``agent.garment.details.lace``), times the attribute's with both.

Records other modules leave for the toon look to honour:

- ``EXPRESSIONS_KEY`` on an object (``agent.expressions.texture_swap``): its base colour image
  is an atlas of cells, and the toon material samples the cell its index property picks
  (through the ``MAPPING_NODE`` node, moved by drivers).
- ``OVERLAY_KEY`` on a material (``agent.expressions.overlay``): an overlay slot, which
  ``setup`` leaves alone and ``shade`` draws flat, in its image's colour where its alpha is at
  least 0.5 (the overlay's UV map) and as the object elsewhere.
- ``DRAW_OVER_KEY`` on a material, or ``draw_over`` in the settings: ``shade`` draws the slot (the
  object) at 50 % over hair, any object with the ``HAIR_ATTRIBUTE`` face attribute, where the
  hair hides it.
- ``VIEW_CORRECTIVES_KEY`` on an object (``agent.rig.add_view_correctives``): shape keys an
  engine drives from its camera's yaw, which ``contract`` passes on.
- ``POLISH_KEY`` on an object (``agent.polish``'s material operators): each part's operators and
  their parameters, from which ``contract`` takes the polish scalars; the strengths themselves
  are in the ``POLISH_ATTRIBUTE`` and ``POLISH_GRADIENT`` corner attributes, which the material
  and ``shade`` read.
"""

from __future__ import annotations

import dataclasses
import json
import math
import os
import tempfile
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, cast

import bpy
import numpy as np
import numpy.typing as npt
from mathutils import Vector

from . import _weights
from ._numbers import number, shown, whole
from ._outline import OUTLINE_MODIFIER
from ._result import returns
from .export import EXPORT_SETTINGS, TARGETS, to_engine
from .schema import build_node_tree, suggest
from .snapshot import (
    BACKGROUND,
    SKIP_ATTRIBUTE,
    GBuffer,
    MeshTables,
    bounds,
    sheet,
    view_matrices,
)

__all__ = (
    "ALPHA_UV",
    "CONTRACT_SCHEMA",
    "DRAW_OVER_KEY",
    "EXPRESSIONS_KEY",
    "FACE_ATTRIBUTE",
    "FACE_MASK_UV",
    "HAIR_ATTRIBUTE",
    "MAPPING_NODE",
    "MOST_RAMP_TINTS",
    "OVERLAY_KEY",
    "POLISH_ATTRIBUTE",
    "POLISH_GRADIENT",
    "POLISH_KEY",
    "VIEW_CORRECTIVES_KEY",
    "ToonSettings",
    "contract",
    "feature_flags",
    "gbuffer_attributes",
    "light",
    "light_sweep",
    "outline_modifier",
    "remove",
    "render_eevee",
    "settings_of",
    "setup",
    "shade",
)

RGBA = tuple[float, float, float, float]
Vec3 = tuple[float, float, float]

#: Most ``ramp_tints``.
MOST_RAMP_TINTS = 4

_GROUP = "AgentToon"
#: The mark on the materials ``setup`` makes (``remove`` deletes only those).
_MATERIAL_KEY = "agent_toon_material"
_OUTLINE_GROUP = "AgentOutline"
_MODIFIER = OUTLINE_MODIFIER
_LIGHT_NODE = "Light"
_SETTINGS_KEY = "agent_toon"
_ORIGINAL_KEY = "agent_toon_original"
#: On a material ``setup`` replaced and gave a fake user (``remove`` takes it away again).
_KEPT_KEY = "agent_toon_kept"
#: On suns ``light`` made: the toon light a new ``AgentToon`` group follows.
_LIGHT_KEY = "agent_toon_light"
#: Point attribute the outline modifier writes from ``face_group``, read by the toon material.
FACE_ATTRIBUTE = "agent_toon_face"
#: Corner vector ``agent.polish``'s material operators write on a part's corners: x edge wear
#: (0-1), y AO tint (0-1), z the shadow threshold's (a Principled material's roughness's)
#: breakup, signed. All 0, no effect, where nothing is polished, so a mesh without it shades as
#: before (a vector, not a colour attribute: exporters leave it out of the files).
POLISH_ATTRIBUTE = "agent_polish_mask"
#: Corner value beside it: the value multiplier less 1 (-0.3 to 0.3), 0 where nothing is polished.
POLISH_GRADIENT = "agent_polish_gradient"
#: On an object: JSON of ``agent.polish``'s material operators' parameters,
#: ``{"parts": {part: {op: params}}, "tint": [r, g, b]}`` (the last AO tint's colour).
POLISH_KEY = "agent_polish"
#: The polish scalars with no effect, and those an operator of each kind turns on anywhere: the
#: per-corner strengths are in ``POLISH_ATTRIBUTE`` and ``POLISH_GRADIENT``, and these scale them
#: as an engine's ``PolishMask`` texture holds them (``agent.export``: x, y, 0.5 + z and
#: (0.3 + gradient) / 0.6).
_POLISH_OFF: dict[str, float] = {"EdgeWear": 0.0, "AOTint": 0.0, "RoughBreakup": 0.0, "GradientTop": 1.0,
                                 "GradientBottom": 1.0}
_POLISH_ON: dict[str, dict[str, float]] = {
    "edge_wear": {"EdgeWear": 1.0}, "shadow_tint_from_ao": {"AOTint": 1.0}, "roughness_breakup": {"RoughBreakup": 0.5},
    "top_down_gradient": {"GradientTop": 1.3, "GradientBottom": 0.7}}
#: Bumped when a shared group's nodes change, so an older group in a file is rebuilt.
_GROUP_VERSION = 4
_DEFAULT_LIGHT: Vec3 = (0.4, -0.6, 0.7)
_IMAGE_FIELDS = ("base_color", "ilm", "sdf", "highlight", "hair_shadow")
#: Face attribute marking hair (``agent.hair`` writes it): ``shade`` draws ``draw_over`` over it.
HAIR_ATTRIBUTE = "hair_strand"
#: Material custom property: its slot draws over hair in ``shade``, as ``draw_over`` does an object.
DRAW_OVER_KEY = "agent_draw_over"
#: Material custom property (JSON ``{"image", "uv_map"}``): an overlay slot (``agent.expressions``).
OVERLAY_KEY = "agent_overlay"
#: Object custom property (JSON ``{"property", "columns", "rows", "layout", "image"}``): the base
#: colour image is an atlas whose cell ``obj[property]`` picks (``agent.expressions.texture_swap``).
EXPRESSIONS_KEY = "agent_expressions"
#: The Mapping node a material samples an expression atlas through.
MAPPING_NODE = "AgentExpression"
#: Object custom property (JSON ``{shape: {"yaw", "side"}}``): the head's view correctives and
#: their yaw ramps (``agent.rig.add_view_correctives``; ``agent.rig.face_shapes.VIEW_RECORD``).
VIEW_CORRECTIVES_KEY = "agent_view_correctives"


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
    #: The u of the face island's mirror line: for a light on the character's right the map is
    #: read at (2 · this - u, v). None: ``setup`` measures it (the face group's corners on the
    #: mirror plane); 0.5 is ``agent.face_sdf``'s (1 - u, v).
    sdf_mirror_u: float | None = None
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
    #: Hair highlight texture (``agent.hair.highlight_texture``), its red added on lit pixels,
    #: sampled through UV map ``highlight_uv`` (``agent.hair.highlight_uvs``).
    highlight: str | None = None
    highlight_uv: str = "HighlightUV"
    #: Float attribute (point or corner) whose value under 0.5 cuts the surface: strand tips
    #: (``agent.hair.tip_alpha``).
    alpha_attribute: str | None = None
    #: Hair shadow mask (``agent.hair.shadow_mask``): lit is multiplied by its red, sampled through
    #: ``uv_map``.
    hair_shadow: str | None = None
    #: Drawn over hair, for eyebrows and eyes (Task 93).
    draw_over: bool = False
    #: Cut the surface where the ``base_color`` image's alpha is under 0.5 (lace, a cut-out card),
    #: times the ``alpha_attribute``'s with both; needs ``base_color`` to be an image.
    alpha_from_base_color: bool = False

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
        mirror = given["sdf_mirror_u"]
        fix["sdf_mirror_u"] = None if mirror is None else number(mirror, "sdf_mirror_u", low=0.0, high=1.0)
        fix["outline_width"] = number(given["outline_width"], "outline_width", low=0.0, high=1.0)
        tints = given["ramp_tints"]
        if isinstance(tints, str) or not isinstance(tints, Sequence):
            raise TypeError(f"ramp_tints must be a list of colours, not {shown(tints)}")
        items: Sequence[object] = tints
        if len(items) > MOST_RAMP_TINTS:
            raise ValueError(f"ramp_tints takes at most {MOST_RAMP_TINTS} colours, not {len(items)}")
        fix["ramp_tints"] = tuple(_rgba(t, f"ramp_tints[{i}]") for i, t in enumerate(items))
        for flag in ("draw_over", "alpha_from_base_color"):
            if not isinstance(given[flag], bool):
                raise TypeError(f"{flag} must be True or False, not {shown(given[flag])}")
        if given["alpha_from_base_color"] and not isinstance(fix["base_color"], str):
            raise ValueError("alpha_from_base_color needs base_color to be an image, whose alpha cuts the "
                             f"surface, not the colour {shown(fix['base_color'])}")
        for field, value in fix.items():
            object.__setattr__(self, field, value)

    @returns("base_color", "ilm", "sdf", "uv_map", "face_group", "sdf_mirror_u", "forward", "up", "shadow_tint",
             "shadow_softness", "specular_size", "rim", "ramp_tints", "outline_width", "outline_color",
             "outline_attribute", "highlight", "highlight_uv", "alpha_attribute", "hair_shadow", "draw_over",
             "alpha_from_base_color")
    def to_dict(self) -> dict[str, Any]:
        """The settings as plain JSON types (tuples become lists): every field, by name."""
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


def _object_named(name: str) -> bpy.types.Object | None:
    """Object ``name``, or None (the bpy stub types ``objects.get`` as returning only None)."""
    index = bpy.data.objects.find(name)
    return bpy.data.objects[index] if index >= 0 else None


def _is_overlay(material: bpy.types.Material | None) -> bool:
    return material is not None and OVERLAY_KEY in material


def _json_record(owner: bpy.types.ID | None, key: str) -> dict[str, Any] | None:
    """The JSON object stored as ``owner[key]``, or None."""
    stored = owner.get(key) if owner is not None else None
    if not isinstance(stored, str):
        return None
    try:
        record = json.loads(stored)
    except ValueError:
        return None
    return cast(dict[str, Any], record) if isinstance(record, dict) else None


def _polish_parameters(obj: bpy.types.Object | None) -> tuple[dict[str, float], list[float]]:
    """The polish scalars (``_POLISH_OFF``'s keys) and ``AOTintColor`` (RGBA) ``obj``'s
    ``POLISH_KEY`` record gives: no effect without one."""
    scalars = dict(_POLISH_OFF)
    tint = [1.0, 1.0, 1.0, 1.0]
    record = _json_record(obj, POLISH_KEY) if obj is not None else None
    found = record.get("parts") if record is not None else None
    for ops in cast(dict[str, Any], found).values() if isinstance(found, dict) else ():
        for op in cast(dict[str, Any], ops) if isinstance(ops, dict) else ():
            scalars.update(_POLISH_ON.get(str(op), {}))
    given = record.get("tint") if record is not None else None
    if isinstance(given, list) and len(cast(list[Any], given)) == 3:
        tint = [float(c) for c in cast(list[float], given)] + [1.0]
    return scalars, tint


def _cell_offsets(record: Mapping[str, Any]) -> list[tuple[float, float]]:
    """Each cell's UV offset in an expression atlas, in layout order (row 0 is the top row)."""
    columns, rows = int(record["columns"]), int(record["rows"])
    return [(float(cell[0]) / columns, float(rows - 1 - int(cell[1])) / rows)
            for cell in cast(dict[str, Sequence[int]], record["layout"]).values()]


def _cell_index(obj: bpy.types.Object, record: Mapping[str, Any]) -> int:
    """The cell ``obj``'s index property picks, rounded and clamped as the drivers do."""
    value = obj.get(str(record["property"]), 0)
    count = len(cast(dict[str, Any], record["layout"]))
    picked = math.floor(float(value) + 0.5) if isinstance(value, (int, float)) else 0
    return min(max(picked, 0), count - 1)


def _cell_expression(values: Sequence[float], variable: str) -> str:
    """A driver expression picking ``values[round(variable)]`` (clamped), simple enough for Blender
    to evaluate without Python (``Driver.is_simple_expression``)."""
    expression = repr(float(values[-1]))
    for k in range(len(values) - 2, -1, -1):
        expression = f"({float(values[k])!r} if {variable} < {k + 0.5} else {expression})"
    return expression


def _clear_expression_drivers(tree: bpy.types.NodeTree) -> None:
    animation = tree.animation_data
    if animation is None:
        return
    for curve in [c for c in animation.drivers if f'nodes["{MAPPING_NODE}"]' in c.data_path]:
        animation.drivers.remove(curve)


def _drive_expression(tree: bpy.types.NodeTree, obj: bpy.types.Object, record: Mapping[str, Any]) -> None:
    """Drivers moving ``tree``'s ``MAPPING_NODE`` to the cell ``obj[record["property"]]`` picks."""
    _clear_expression_drivers(tree)
    location = tree.nodes[MAPPING_NODE].inputs["Location"]
    offsets = _cell_offsets(record)
    for axis in (0, 1):
        curve = cast(bpy.types.FCurve, location.driver_add("default_value", axis))
        driver = curve.driver
        assert driver is not None
        driver.type = 'SCRIPTED'
        variable = driver.variables.new()
        variable.name = "cell"
        variable.type = 'SINGLE_PROP'
        target = variable.targets[0]
        target.id_type = 'OBJECT'
        target.id = obj
        target.data_path = f'["{record["property"]}"]'
        driver.expression = _cell_expression([offset[axis] for offset in offsets], "cell")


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
        base = _base_color_of(next((m for m in originals if m is not None and not _is_overlay(m)), None))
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


def _mirror_u(obj: bpy.types.Object, settings: ToonSettings) -> float:
    """
    The u of the face's mirror line: the median u of the face group's corners whose points lie
    on the mirror plane (through the origin, across the left axis ``up`` × ``forward``); 0.5
    when there are none.
    """
    mesh = cast(bpy.types.Mesh, obj.data)
    layer = (mesh.uv_layers.get(settings.uv_map) if settings.uv_map
             else next((uv for uv in mesh.uv_layers if uv.active_render), None))  # as the material's UV node reads
    group = obj.vertex_groups.get(settings.face_group) if settings.face_group else None
    if layer is None or group is None or not mesh.vertices:
        return 0.5
    co = np.empty(len(mesh.vertices) * 3, dtype=np.float64)
    mesh.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    left = np.cross(np.array(settings.up), np.array(settings.forward))
    left /= np.linalg.norm(left)
    offset = np.abs(co @ left)
    size = float(np.ptp(co, axis=0).max()) or 1.0
    index = group.index
    in_face = _weights.of_group(mesh, index) > 0.5
    on_plane = in_face & (offset < 1e-4 * size)
    corner_verts = np.empty(len(mesh.loops), dtype=np.int32)
    mesh.loops.foreach_get("vertex_index", corner_verts)
    uvs = np.empty(len(mesh.loops) * 2, dtype=np.float64)
    layer.uv.foreach_get("vector", uvs)
    picked = uvs.reshape(-1, 2)[on_plane[corner_verts], 0]
    return float(np.median(picked)) if len(picked) else 0.5


def outline_modifier(obj: bpy.types.Object) -> bpy.types.Modifier | None:
    """
    The outline modifier ``setup`` gave ``obj`` (``AgentOutline``), or None. It also writes the
    face group's weight the face shadow (``sdf``) reads, so hiding it hides that shadow as well:
    to draw no outline, set ``outline_width`` to 0 instead.
    """
    return next((m for m in obj.modifiers if m.name == _MODIFIER), None)


def _float_attribute(mesh: bpy.types.Mesh, name: str) -> bool:
    """Whether ``mesh`` has a float attribute ``name`` on its points or corners."""
    found = next((a for a in mesh.attributes if a.name == name), None)
    return found is not None and found.data_type == 'FLOAT' and found.domain in {'POINT', 'CORNER'}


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
    if settings.highlight is not None and mesh.uv_layers.get(settings.highlight_uv) is None:
        raise ValueError(f"highlight_uv: {mesh.name!r} has no UV map {settings.highlight_uv!r} for the highlight "
                         f"(agent.hair.highlight_uvs makes one){suggest(settings.highlight_uv, mesh.uv_layers.keys())}")
    if settings.alpha_attribute is not None and not _float_attribute(mesh, settings.alpha_attribute):
        raise ValueError(f"alpha_attribute: {mesh.name!r} has no float point or corner attribute "
                         f"{settings.alpha_attribute!r} (agent.hair.tip_alpha makes one)"
                         f"{suggest(settings.alpha_attribute, mesh.attributes.keys())}")
    if settings.face_group is not None and obj.vertex_groups.get(settings.face_group) is None:
        raise ValueError(f"face_group: {obj.name!r} has no vertex group {settings.face_group!r}"
                         f"{suggest(settings.face_group, obj.vertex_groups.keys())}")
    if settings.sdf is not None and settings.face_group is not None and settings.sdf_mirror_u is None:
        settings = dataclasses.replace(settings, sdf_mirror_u=_mirror_u(obj, settings))
    existing = outline_modifier(obj)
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
    ("Highlight", 'INPUT', "NodeSocketFloat", 0.0),
    ("Hair Shadow", 'INPUT', "NodeSocketFloat", 1.0),
    ("Polish Mask", 'INPUT', "NodeSocketColor", (0.0, 0.0, 0.0, 1.0)),
    ("Gradient", 'INPUT', "NodeSocketFloat", 0.0),
    ("Edge Wear", 'INPUT', "NodeSocketFloat", 0.0),
    ("AO Tint", 'INPUT', "NodeSocketFloat", 0.0),
    ("AO Tint Color", 'INPUT', "NodeSocketColor", (1.0, 1.0, 1.0, 1.0)),
    ("Breakup", 'INPUT', "NodeSocketFloat", 0.0),
    ("Gradient Bottom", 'INPUT', "NodeSocketFloat", 1.0),
    ("Gradient Top", 'INPUT', "NodeSocketFloat", 1.0),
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
    _ = g.add("polish", "ShaderNodeSeparateColor", inputs={"Color": "in.Polish Mask"})
    threshold = g.math("threshold", 'MULTIPLY_ADD', "polish.Blue", g.math("breakup", 'MULTIPLY', "in.Breakup", 2.0),
                       "ilm.Green")
    soft = g.math("soft", 'MAXIMUM', "in.Softness", 1e-4)
    lit_n = g.smoothstep("lit_n", g.math("t_lo", 'SUBTRACT', threshold, soft), g.math("t_hi", 'ADD', threshold, soft), half)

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
    lit = g.math("hair_lit", 'MULTIPLY', g.mix("lit", face, lit_n, lit_f, 'FLOAT'), "in.Hair Shadow")

    # Ramp tint: Tint k+1 from ramp id k / (n - 1); the material repeats the last tint.
    index = g.math("index", 'ROUND', g.math("id_scaled", 'MULTIPLY', "in.Ramp ID",
                                            g.math("count", 'MAXIMUM', g.math("count_1", 'SUBTRACT', "in.Ramp Count", 1.0),
                                                   0.0)))
    tint = "in.Tint 1"
    for k in (2, 3, 4):
        tint = g.mix(f"tint{k}", g.math(f"pick{k}", 'GREATER_THAN', index, k - 1.5), tint, f"in.Tint {k}")
    tinted = g.mix("base_tint", 1.0, "in.Base Color", tint)
    _ = g.nodes["base_tint"]["props"].update(blend_type='MULTIPLY')

    # Polish: wear toward white, AO tint, then the value gradient.
    worn = g.mix("worn", g.math("wear", 'MULTIPLY', "in.Edge Wear", "polish.Red"), tinted, (1.0, 1.0, 1.0, 1.0))
    ao_colour = g.mix("ao_colour", 1.0, worn, "in.AO Tint Color")
    _ = g.nodes["ao_colour"]["props"].update(blend_type='MULTIPLY')
    occluded = g.mix("occluded", g.math("ao", 'MULTIPLY', "in.AO Tint", "polish.Green"), worn, ao_colour)
    along = g.math("gradient_at", 'DIVIDE', g.math("gradient_shift", 'ADD', "in.Gradient", 0.3), 0.6)
    multiplier = g.math("gradient", 'MULTIPLY_ADD', g.math("gradient_span", 'SUBTRACT', "in.Gradient Top",
                                                           "in.Gradient Bottom"), along, "in.Gradient Bottom")
    colour = g.vector("graded", 'SCALE', occluded, multiplier)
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
    highlight = g.math("highlight", 'MULTIPLY', "in.Highlight", lit)
    final = g.mix("final", g.math("spec_highlight", 'ADD', spec, highlight), with_rim, (1.0, 1.0, 1.0, 1.0))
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


def _made_sun() -> bpy.types.Object | None:
    """A sun ``light`` made (``AgentToonLight`` first, then by name), or None."""
    suns = [o for o in bpy.data.objects if _is_sun(o) and (o.get(_LIGHT_KEY) or o.name == "AgentToonLight")]
    return min(suns, key=lambda o: (o.name != "AgentToonLight", o.name), default=None)


def _toon_sun() -> bpy.types.Object | None:
    """The sun the toon materials follow: the one the ``AgentToon`` group's drivers read (the
    current group's, else an outdated one's, as a file from before a version bump has it), else
    one ``light`` made, or None."""
    groups = [tree for tree in bpy.data.node_groups
              if tree.bl_idname == "ShaderNodeTree" and tree.name.startswith(_GROUP) and tree.get(_SETTINGS_KEY) is not None]
    groups.sort(key=lambda tree: tree.get(_SETTINGS_KEY) != _GROUP_VERSION)  # the current group first
    for group in groups:
        data = group.animation_data
        for curve in data.drivers if data is not None else ():
            driver = curve.driver
            target = driver.variables[0].targets[0].id if driver is not None and len(driver.variables) else None
            if isinstance(target, bpy.types.Object) and _is_sun(target):
                return target
    return _made_sun()


def _toon_light_direction() -> Vec3:
    """Toward the toon sun (its +Z axis, as the drivers read it), or the default direction."""
    sun = _toon_sun()
    if sun is None:
        return _DEFAULT_LIGHT
    evaluated = sun.evaluated_get(bpy.context.evaluated_depsgraph_get())
    axis = (evaluated.matrix_world.to_3x3() @ Vector((0.0, 0.0, 1.0))).normalized()
    return (axis.x, axis.y, axis.z) if axis.length > 0.5 else _DEFAULT_LIGHT


def _toon_group(created: list[bpy.types.ID]) -> bpy.types.NodeTree:
    group = _ours(_GROUP, "ShaderNodeTree")
    if group is not None:
        return group
    sun = _toon_sun()  # an outdated group's, else a made one's
    group = _new_group(_GROUP, "ShaderNodeTree", _TOON_SOCKETS)
    created.append(group)
    _ = build_node_tree(group, _toon_spec())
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
    object's mean scale) × the attribute's alpha, flipped, in the outline material, its points
    flagged ``snapshot.SKIP_ATTRIBUTE`` so CPU snapshots leave it out.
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
    _ = g.add("flag", "GeometryNodeStoreNamedAttribute", {"data_type": 'BOOLEAN', "domain": 'POINT'},
              {"Geometry": "flip.Mesh", "Name": SKIP_ATTRIBUTE, "Value": True})
    _ = g.add("material", "GeometryNodeSetMaterial", inputs={"Geometry": "flag.Geometry", "Material": "in.Material"})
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
    """Material ``name``, emptied, made when missing, and marked as ``setup``'s (``remove`` deletes
    only those)."""
    material = bpy.data.materials.get(name)
    if material is None:
        material = bpy.data.materials.new(name)
        created.append(material)
    material[_MATERIAL_KEY] = True
    return material


def _setup_made(material: bpy.types.Material, obj: bpy.types.Object) -> bool:
    """Whether ``setup`` made ``material`` for ``obj``: marked so, or (in a file older than the
    mark) named as ``setup`` names its materials."""
    return bool(material.get(_MATERIAL_KEY)) or material.name in (f"{_GROUP}_{obj.name}", f"{_OUTLINE_GROUP}_{obj.name}")


def _alpha_cut(g: _Graph, settings: ToonSettings, shader: str, base_alpha: str | None = None) -> str:
    """``shader``, see-through where the alpha is under 0.5: the ``alpha_attribute``'s, times the
    base colour image's (``base_alpha``, its socket) with ``alpha_from_base_color`` (EEVEE's
    dithered surfaces make a 0-or-1 mix a clean cut); ``shader`` itself without either."""
    terms: list[str] = []
    if settings.alpha_attribute is not None:
        _ = g.add("alpha", "ShaderNodeAttribute",
                  {"attribute_type": 'GEOMETRY', "attribute_name": settings.alpha_attribute})
        terms.append("alpha.Fac")
    if settings.alpha_from_base_color and base_alpha is not None:
        terms.append(base_alpha)
    if not terms:
        return shader
    alpha = terms[0] if len(terms) == 1 else g.math("alpha_both", 'MULTIPLY', terms[0], terms[1])
    _ = g.add("clear", "ShaderNodeBsdfTransparent")
    _ = g.add("cut", "ShaderNodeMixShader", inputs={"Fac": g.math("alpha_under", 'LESS_THAN', alpha, 0.5),
                                                    "Shader": shader, "Shader_001": "clear.BSDF"})
    return "cut.Shader"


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

    record = _json_record(obj, EXPRESSIONS_KEY)
    swapped = record is not None and record.get("image") == settings.base_color
    if isinstance(settings.base_color, str):
        vector = "uv.UV"
        if record is not None and swapped:
            _ = g.add(MAPPING_NODE, "ShaderNodeMapping", {"vector_type": 'POINT'},
                      {"Vector": "uv.UV", "Scale": (1.0 / int(record["columns"]), 1.0 / int(record["rows"]), 1.0)})
            vector = f"{MAPPING_NODE}.Vector"
        inputs["Base Color"] = f"{texture('base_color', settings.base_color, vector)}.Color"
    else:
        inputs["Base Color"] = settings.base_color
    if settings.ilm is not None:
        inputs["ILM"] = f"{texture('ilm', settings.ilm)}.Color"
        inputs["Ramp ID"] = "ilm.Alpha"
    if settings.sdf is not None and settings.face_group is not None:
        _ = g.add("uv_split", "ShaderNodeSeparateXYZ", inputs={"Vector": "uv.UV"})
        axis = 0.5 if settings.sdf_mirror_u is None else settings.sdf_mirror_u
        _ = g.add("uv_mirror", "ShaderNodeCombineXYZ",
                  inputs={"X": g.math("flip_u", 'SUBTRACT', 2.0 * axis, "uv_split.X"), "Y": "uv_split.Y"})
        inputs["SDF"] = f"{texture('sdf', settings.sdf)}.Color"
        inputs["SDF Mirrored"] = f"{texture('sdf_mirrored', settings.sdf, 'uv_mirror.Vector')}.Color"
        _ = g.add("face", "ShaderNodeAttribute", {"attribute_type": 'GEOMETRY', "attribute_name": FACE_ATTRIBUTE})
        inputs["Face"] = "face.Fac"
    if settings.highlight is not None:
        _ = g.add("highlight_uv", "ShaderNodeUVMap", {"uv_map": settings.highlight_uv})
        _ = g.add("highlight_rgb", "ShaderNodeSeparateColor",
                  inputs={"Color": f"{texture('highlight', settings.highlight, 'highlight_uv.UV')}.Color"})
        inputs["Highlight"] = "highlight_rgb.Red"
    if settings.hair_shadow is not None:
        _ = g.add("hair_shadow_rgb", "ShaderNodeSeparateColor",
                  inputs={"Color": f"{texture('hair_shadow', settings.hair_shadow)}.Color"})
        inputs["Hair Shadow"] = "hair_shadow_rgb.Red"
    scales, tint = _polish_parameters(obj)
    _ = g.add("polish", "ShaderNodeAttribute", {"attribute_type": 'GEOMETRY', "attribute_name": POLISH_ATTRIBUTE})
    _ = g.add("polish_gradient", "ShaderNodeAttribute",
              {"attribute_type": 'GEOMETRY', "attribute_name": POLISH_GRADIENT})
    inputs.update({"Polish Mask": "polish.Color", "Gradient": "polish_gradient.Fac", "Edge Wear": scales["EdgeWear"],
                   "AO Tint": scales["AOTint"], "AO Tint Color": tuple(tint), "Breakup": scales["RoughBreakup"],
                   "Gradient Bottom": scales["GradientBottom"], "Gradient Top": scales["GradientTop"]})
    _ = g.add("toon", "ShaderNodeGroup", {"node_tree": group}, inputs)
    base_alpha = "base_color.Alpha" if isinstance(settings.base_color, str) else None
    _ = g.add("output", "ShaderNodeOutputMaterial",
              inputs={"Surface": _alpha_cut(g, settings, "toon.Shader", base_alpha)})
    tree = material.node_tree
    if tree is not None:
        _clear_expression_drivers(tree)
    _ = build_node_tree(material, g.spec())
    tree = material.node_tree
    if record is not None and swapped and tree is not None:
        _drive_expression(tree, obj, record)
    return material


def _outline_material(obj: bpy.types.Object, settings: ToonSettings,
                      created: list[bpy.types.ID]) -> bpy.types.Material:
    material = _material(f"{_OUTLINE_GROUP}_{obj.name}", created)
    material.use_backface_culling = True
    g = _Graph()
    _ = g.add("emit", "ShaderNodeEmission", inputs={"Color": settings.outline_color, "Strength": 1.0})
    # Cycles does not cull back faces: there the near side of the hull is see-through instead.
    _ = g.add("side", "ShaderNodeNewGeometry")
    _ = g.add("near", "ShaderNodeBsdfTransparent")
    _ = g.add("far_only", "ShaderNodeMixShader", inputs={"Fac": "side.Backfacing", "Shader": "emit.Emission",
                                                           "Shader_001": "near.BSDF"})
    base_alpha = None
    record = _json_record(obj, EXPRESSIONS_KEY)
    swapped = record is not None and record.get("image") == settings.base_color
    if settings.alpha_from_base_color and isinstance(settings.base_color, str):  # cut where the surface is
        _ = g.add("uv", "ShaderNodeUVMap", {"uv_map": settings.uv_map or ""})
        vector = "uv.UV"
        if record is not None and swapped:  # the cell shown, as the surface samples it
            _ = g.add(MAPPING_NODE, "ShaderNodeMapping", {"vector_type": 'POINT'},
                      {"Vector": "uv.UV", "Scale": (1.0 / int(record["columns"]), 1.0 / int(record["rows"]), 1.0)})
            vector = f"{MAPPING_NODE}.Vector"
        _ = g.add("base_color", "ShaderNodeTexImage", {"image": _image(settings.base_color, "base_color")},
                  {"Vector": vector})
        base_alpha = "base_color.Alpha"
    _ = g.add("output", "ShaderNodeOutputMaterial",
              inputs={"Surface": _alpha_cut(g, settings, "far_only.Shader", base_alpha)})
    tree = material.node_tree
    if tree is not None:
        _clear_expression_drivers(tree)
    _ = build_node_tree(material, g.spec())
    tree = material.node_tree
    if record is not None and swapped and base_alpha is not None and tree is not None:
        _drive_expression(tree, obj, record)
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
    group) in every material slot but overlay slots (``OVERLAY_KEY``; one slot is added to a mesh
    without any), sampling the cell of an expression atlas (``EXPRESSIONS_KEY``), and the ``AgentOutline``
    modifier, an inverted hull in material ``AgentOutline_<obj>`` (emission, back faces
    culled). Calling it again updates the look; the original materials are kept for ``remove``.

    The settings are stored on the object (``settings_of`` reads them). The ILM, SDF, highlight
    and hair shadow images are data: an 8-bit one in a colour space is set to Non-Color, as the
    contract has the engine read them. The materials replaced get a fake user while the object
    is set up (``remove`` brings them back, after a save too, and takes it away). The hull moves
    points along normals smoothed across split vertices, so it does not tear at UV seams or
    hard edges.

    :param settings: ``ToonSettings``, a mapping of its fields, or None: the defaults, with the
        base colour taken from the first material's Principled Base Color (its image, else
        its colour).
    :param overrides: Fields to change, e.g. ``outline_width=0.004``.
    :return: The settings used: ``outline_attribute`` is None when the mesh has no colour
        attribute of that name.
    :raises TypeError: If ``obj`` is not a mesh object, or for a field of the wrong type.
    :raises ValueError: For a value out of range, an image, UV map or vertex group that does not
        exist, naming the field, or a mesh other objects share (its materials are theirs too).
        Nothing is changed then.
    """
    obj = _mesh_object(obj)
    sharing = sorted(o.name for o in bpy.data.objects if o.data is obj.data and o is not obj)
    if sharing:
        raise ValueError(f"obj: {obj.name!r} shares its mesh with {', '.join(map(repr, sharing))}, whose materials "
                         "setup would change too: make it single user first")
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
        existing = outline_modifier(obj)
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
        recorded = _ORIGINAL_KEY not in obj
        if recorded:
            obj[_ORIGINAL_KEY] = [m.name if m is not None else "" for m in before]
        if not obj.material_slots:
            mesh.materials.append(toon_material)
        for slot in obj.material_slots:
            if not _is_overlay(slot.material):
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
    if recorded:
        _keep_originals(before)
    for image_name in (resolved.ilm, resolved.sdf, resolved.highlight, resolved.hair_shadow):
        _as_data(image_name)
    return resolved


def _keep_originals(materials: Iterable[bpy.types.Material | None]) -> None:
    """Give the materials ``setup`` replaced a fake user, so a save keeps them for ``remove`` to
    bring back: ``_KEPT_KEY`` counts the set-up objects that need it (two objects may share one),
    and ``remove`` takes the fake user away with the last. One that had a fake user of its own is
    left as it is."""
    for material in materials:
        if material is None:
            continue
        if _KEPT_KEY in material:
            material[_KEPT_KEY] = int(material[_KEPT_KEY]) + 1  # an older file's True counts one
        elif not material.use_fake_user:
            material.use_fake_user = True
            material[_KEPT_KEY] = 1


def _as_data(name: str | None) -> None:
    """Image ``name`` (a data map: ILM, SDF, highlight, hair shadow) in the Non-Color colour
    space, as the toon contract has the engine read it; one already data is left alone. Pixels
    painted in memory and not saved are kept (the switch reads the image again: a generated
    one blank, a file as saved)."""
    image = bpy.data.images.get(name) if name is not None else None
    settings = image.colorspace_settings if image is not None else None
    if image is None or settings is None or image.is_float or settings.is_data:
        return
    kept: npt.NDArray[np.float32] | None = None
    if image.is_dirty:
        kept = np.empty(len(image.pixels), dtype=np.float32)
        image.pixels.foreach_get(kept)
    settings.name = 'Non-Color'
    if kept is not None:
        image.pixels.foreach_set(kept)


def settings_of(obj: bpy.types.Object) -> ToonSettings | None:
    """The settings ``setup`` stored on ``obj``, or None when it is not set up."""
    stored = obj.get(_SETTINGS_KEY)
    if not isinstance(stored, str):
        return None
    return ToonSettings.from_dict(json.loads(stored))


def remove(obj: bpy.types.Object) -> None:
    """
    Undo ``setup``: the original materials back in their slots (a slot ``setup`` added is
    removed, or left empty when ``agent.expressions.overlay`` slots follow it), the outline modifier and the stored settings removed, and the object's toon and
    outline materials deleted once nothing uses them. The shared groups stay. Does nothing on an
    object that is not set up.

    :raises TypeError: If ``obj`` is not a mesh object.
    """
    obj = _mesh_object(obj)
    if _SETTINGS_KEY not in obj and _ORIGINAL_KEY not in obj:
        return
    mesh = cast(bpy.types.Mesh, obj.data)
    originals = _original_materials(obj)
    toon_materials = {m for m in _materials(obj) if m is not None and _setup_made(m, obj)}
    if not originals:
        # setup added the one slot. (clear, not pop: pop leaves the object's slot count stale.)
        if any(_is_overlay(slot.material) for slot in obj.material_slots):
            obj.material_slots[0].material = None  # overlay slots after it keep their faces
        else:
            mesh.materials.clear()
    for slot, material in zip(obj.material_slots, originals, strict=False):
        slot.material = material
    outline = outline_modifier(obj)
    if isinstance(outline, bpy.types.NodesModifier):
        ids = _socket_ids(outline.node_group) if outline.node_group is not None else {}
        material = _modifier_input(outline, ids["Material"]).value if "Material" in ids else None
        obj.modifiers.remove(outline)
        if isinstance(material, bpy.types.Material) and _setup_made(material, obj):
            toon_materials.add(material)
    for key in (_SETTINGS_KEY, _ORIGINAL_KEY):
        if key in obj:
            del obj[key]
    for material in originals:  # back on the object: setup's fake user goes with the last object needing it
        if material is None or _KEPT_KEY not in material:
            continue
        # Counted afresh from the set-up objects still recording it, not from the stored count: an
        # older file stored True for any number of them.
        left = sum(1 for other in bpy.data.objects
                   if _ORIGINAL_KEY in other and material in _original_materials(other))
        if left > 0:
            material[_KEPT_KEY] = left
        else:
            material.use_fake_user = False
            del material[_KEPT_KEY]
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
    made = sun is None
    if sun is None:
        data = bpy.data.lights.new(name, 'SUN')
        sun = bpy.data.objects.new(name, data)
        scene = bpy.context.scene
        assert scene is not None
        scene.collection.objects.link(sun)
    mode, turn, marked = sun.rotation_mode, sun.rotation_euler.copy(), sun.get(_LIGHT_KEY)
    created: list[bpy.types.ID] = []
    try:
        sun[_LIGHT_KEY] = True
        sun.rotation_mode = 'XYZ'
        sun.rotation_euler = aim.to_track_quat('Z', 'Y').to_euler()
        _drive(_toon_group(created), sun)
    except BaseException:  # leave the file as it was: no new sun or group, an old sun as it was
        if made:
            data = sun.data
            bpy.data.objects.remove(sun)
            if isinstance(data, bpy.types.Light) and data.users == 0:
                bpy.data.lights.remove(data)
        else:
            sun.rotation_mode = mode
            sun.rotation_euler = turn
            if marked is None:
                if _LIGHT_KEY in sun:
                    del sun[_LIGHT_KEY]
            else:
                sun[_LIGHT_KEY] = marked
        for datablock in reversed(created):
            if isinstance(datablock, bpy.types.NodeTree):
                bpy.data.node_groups.remove(datablock)
        raise
    return sun


# --- The engine contract -----------------------------------------------------------------------

#: The schema ``contract`` writes: later versions add keys and never rename one.
CONTRACT_SCHEMA = "agent_toon/1"
#: The UV map ``export_asset(toon=True)`` puts the face group's weight in (as u).
FACE_MASK_UV = "FaceMask"
#: The UV map ``export_asset(toon=True)`` puts the ``alpha_attribute`` in (as u).
ALPHA_UV = "AlphaMask"


def _image_file(name: str) -> str:
    """The file of image ``name``, absolute, or "" when it has none."""
    image = bpy.data.images.get(name)
    if image is None or not image.filepath:
        return ""
    return bpy.path.abspath(image.filepath, library=image.library)


def _engine_direction(obj: bpy.types.Object, direction: Vec3, target: str) -> list[float]:
    """An object-space direction in the engine's axes, as a unit vector with w = 0."""
    world = obj.matrix_world.to_3x3() @ Vector(direction)
    engine = to_engine(target) @ np.array(world, dtype=np.float64)
    length = float(np.linalg.norm(engine))
    unit = engine / length if length > 0.0 else engine
    return [float(unit[0]), float(unit[1]), float(unit[2]), 0.0]


@returns("UseILM", "UseRamp", "UseRim", "UseHighlight", "UseHairShadow", "UsePolish")
def feature_flags(textures: Collection[str], scalars: Mapping[str, float]) -> dict[str, bool]:
    """
    The parts of the toon shading an asset uses, by the static switch of the engine's master that
    compiles each in: those its shader can do without look the same left out. ``contract`` and the
    export put them among the contract's ``flags``.

    - ``UseILM``: an ``ILM`` texture (its threshold, its specular mask, its ramp row);
    - ``UseRamp``: more than one ramp tint, and the ILM that picks between them;
    - ``UseRim``: a ``Rim`` above 0;
    - ``UseHighlight`` and ``UseHairShadow``: that texture;
    - ``UsePolish``: a polish scale that is not its no-effect value.

    :param textures: The names of the asset's own textures. An export leaves ``ILM`` out when the
        file it writes holds only the defaults.
    :param scalars: The contract's ``scalars``.
    """
    ilm = "ILM" in textures
    return {"UseILM": ilm, "UseRamp": ilm and scalars["RampCount"] > 1.0, "UseRim": scalars["Rim"] > 0.0,
            "UseHighlight": "Highlight" in textures, "UseHairShadow": "HairShadow" in textures,
            "UsePolish": any(scalars[key] != off for key, off in _POLISH_OFF.items())}


@returns("schema", "textures", "scalars", "vectors", "flags", "expressions?", "view_correctives?", "polish?",
         nested={"textures": ("*",), "scalars": ("*",), "vectors": ("*",), "flags": ("*",),
                 "expressions": ("property", "columns", "rows", "layout"), "expressions.layout": ("*",),
                 "view_correctives": ("*",), "view_correctives.*": ("yaw", "side"), "polish": ("parts", "tint?"),
                 "polish.parts": ("*",)})
def contract(obj: bpy.types.Object, *, target: str = "UE5") -> dict[str, Any]:
    """
    What an engine's toon material needs to shade ``obj`` as ``setup`` does, by parameter name:
    the shared shape of ``agent_toon/1`` (``CONTRACT_SCHEMA``). ``agent.export.export_asset``
    with ``toon=True`` writes it as ``<name>.toon.json`` with its own texture files (each other
    toon mesh's under ``materials``), and its Unreal script sets every parameter on
    ``MI_<name>`` (each other mesh's slots on its own instance). Later versions add keys and
    never rename one.

    - ``textures``: ``BaseColor`` (when the base colour is an image), ``ILM``, ``SDF`` (with a
      face group), ``Highlight`` and ``HairShadow`` when set, and ``ExpressionAtlas`` (the base
      colour image, when it is an expression atlas); each ``{"file", "srgb"}``: the image's file
      (absolute; "" when it has none) and whether it holds sRGB colour (BaseColor and
      ExpressionAtlas; the rest are data).
    - ``scalars``: ``ShadowSoftness``, ``SpecularSize``, ``Rim``; ``OutlineWidth`` in engine
      units; ``RampCount`` (ILM alpha k / (RampCount - 1) picks ``RampTint<k>``);
      ``SDFMirrorU`` (the face island's mirror line); ``FaceMaskUV``, the UV channel the export
      puts the face group's weight in (u), -1 without a face SDF; ``HighlightUV``, the UV channel
      of ``highlight_uv``, -1 without a highlight; ``AlphaUV``, the UV channel the export puts
      the ``alpha_attribute`` in (u; ``ALPHA_UV``), after the face mask's, -1 without one;
      ``EdgeWear``, ``AOTint``, ``RoughBreakup``, ``GradientTop`` and ``GradientBottom``, the
      polish's scales (the module docstring): 0, 0, 0, 1 and 1, no effect, until an
      ``agent.polish`` material operator runs, then 1, 1, 0.5, 1.3 and 0.7 for those of its
      kinds (the strengths, by part, are in the export's ``PolishMask`` texture).
    - ``vectors``, four numbers each: ``ShadowTint``, ``OutlineColor`` and ``RampTint0`` to
      ``RampTint3`` (linear RGBA; white without tints, the last repeated); ``FaceForward`` and
      ``FaceUp``, unit directions in the engine's axes with the object's rotation applied, w 0;
      ``AOTintColor``, the polish's AO tint colour (white without one).
    - ``flags``: ``FaceSDF`` (an SDF map and a face group), ``DrawOverHair``,
      ``OutlineFromVertexColor`` (the vertex colour holds the outline normal, rgb = 0.5 n + 0.5
      in the corner's tangent frame, and the width scale in alpha; an export always bakes it),
      ``AlphaFromAttribute`` (cut where ``AlphaUV``'s u is under 0.5: an alpha test),
      ``AlphaFromBaseColor`` (cut where the base colour's alpha is under 0.5, times the
      attribute's with both); and ``feature_flags``' ``Use…``: a part of the shading whose flag is
      off changes nothing for this asset, so the engine need not compile it.
    - ``expressions``, only for an expression atlas (``agent.expressions.texture_swap``):
      ``property`` (the object's int custom property picking the cell), ``columns``, ``rows``
      and ``layout`` (cell name -> [column, row], row 0 the top row, in index order).
    - ``view_correctives``, only for a head with them (``agent.rig.add_view_correctives``): each
      shape key (a morph target) to drive from the camera's yaw round the head, ``{"yaw": [a0,
      a1, a2, a3], "side"}``: 0 up to a0 degrees, 1 from a1 to a2, 0 from a3, of the yaw (side
      ``L``: positive when the camera sees the head's left), minus it (``R``) or its size
      (``BOTH``), as ``agent.rig.view_corrective_table`` gives.
    - ``polish``, only for an object polished (``agent.polish``'s material operators): its
      ``POLISH_KEY`` record, ``parts`` (each part's operators and their parameters) and ``tint``.

    :param target: ``UE5``, ``UNITY`` or ``GODOT``: the axes and units (``EXPORT_SETTINGS``).
    :raises TypeError: If ``obj`` is not a mesh object.
    :raises ValueError: For an unknown target, or an object ``setup`` has not set up.
    """
    obj = _mesh_object(obj)
    if not isinstance(cast(object, target), str) or target.upper() not in TARGETS:
        raise ValueError(f"target must be one of {', '.join(TARGETS)}, not {target!r}")
    target = target.upper()
    settings = settings_of(obj)
    if settings is None:
        raise ValueError(f"obj: {obj.name!r} has no toon settings: agent.toon.setup it first")
    face_sdf = settings.sdf is not None and settings.face_group is not None
    textures: dict[str, dict[str, Any]] = {}
    record = _json_record(obj, EXPRESSIONS_KEY)
    atlas = record.get("image") if record is not None else None
    for key, value in (("BaseColor", settings.base_color), ("ILM", settings.ilm),
                       ("SDF", settings.sdf if face_sdf else None), ("Highlight", settings.highlight),
                       ("HairShadow", settings.hair_shadow),
                       ("ExpressionAtlas", atlas if atlas == settings.base_color else None)):
        if isinstance(value, str):
            textures[key] = {"file": _image_file(value), "srgb": key in ("BaseColor", "ExpressionAtlas")}
    tints = list(settings.ramp_tints) or [(1.0, 1.0, 1.0, 1.0)]
    tints += [tints[-1]] * (MOST_RAMP_TINTS - len(tints))
    mesh = cast(bpy.types.Mesh, obj.data)
    scalars = {
        "ShadowSoftness": settings.shadow_softness,
        "SpecularSize": settings.specular_size,
        "Rim": settings.rim,
        "OutlineWidth": settings.outline_width * float(EXPORT_SETTINGS[target]["per_meter"]),
        "RampCount": float(len(settings.ramp_tints)),
        "SDFMirrorU": settings.sdf_mirror_u if settings.sdf_mirror_u is not None else 0.5,
        "FaceMaskUV": float(len(mesh.uv_layers)) if face_sdf else -1.0,
        "HighlightUV": float(mesh.uv_layers.find(settings.highlight_uv)) if settings.highlight is not None else -1.0,
        "AlphaUV": float(len(mesh.uv_layers) + int(face_sdf)) if settings.alpha_attribute is not None else -1.0,
    }
    vectors: dict[str, list[float]] = {"ShadowTint": list(settings.shadow_tint),
                                       "OutlineColor": list(settings.outline_color)}
    for k, tint in enumerate(tints):
        vectors[f"RampTint{k}"] = list(tint)
    vectors["FaceForward"] = _engine_direction(obj, settings.forward, target)
    vectors["FaceUp"] = _engine_direction(obj, settings.up, target)
    polish_scalars, tint = _polish_parameters(obj)
    scalars.update(polish_scalars)
    vectors["AOTintColor"] = tint
    flags = {"FaceSDF": face_sdf, "DrawOverHair": settings.draw_over,
             "OutlineFromVertexColor": settings.outline_attribute is not None,
             "AlphaFromAttribute": settings.alpha_attribute is not None,
             "AlphaFromBaseColor": settings.alpha_from_base_color, **feature_flags(textures, scalars)}
    result: dict[str, Any] = {"schema": CONTRACT_SCHEMA, "textures": textures, "scalars": scalars,
                              "vectors": vectors, "flags": flags}
    if record is not None and "ExpressionAtlas" in textures:
        result["expressions"] = {"property": str(record["property"]), "columns": int(record["columns"]),
                                 "rows": int(record["rows"]),
                                 "layout": {str(name): [int(cell[0]), int(cell[1])] for name, cell
                                            in cast(dict[str, Sequence[int]], record["layout"]).items()}}
    views = _view_correctives(obj)
    if views:
        result["view_correctives"] = views
    polished = _json_record(obj, POLISH_KEY)
    if polished is not None:
        result["polish"] = polished
    return result


def _view_correctives(obj: bpy.types.Object) -> dict[str, dict[str, Any]]:
    """The ``VIEW_CORRECTIVES_KEY`` record's entries for shape keys the object still has."""
    record = _json_record(obj, VIEW_CORRECTIVES_KEY)
    keys = cast(bpy.types.Mesh, obj.data).shape_keys
    if record is None or keys is None:
        return {}
    views: dict[str, dict[str, Any]] = {}
    for name, entry in record.items():
        if name in keys.key_blocks and isinstance(entry, dict):
            fields = cast(dict[str, Any], entry)
            ramp, side = fields.get("yaw"), fields.get("side")
            if isinstance(ramp, list) and len(cast(list[object], ramp)) == 4 and side in ("L", "R", "BOTH") \
                    and all(isinstance(a, (int, float)) and not isinstance(a, bool) for a in cast(list[object], ramp)):
                views[str(name)] = {"yaw": [float(a) for a in cast(list[float], ramp)], "side": str(side)}
    return views


# --- Shading on the CPU ------------------------------------------------------------------------

#: Luma weights of Blender's colour-to-float conversion in shader nodes (scene linear Rec. 709).
_LUMA = np.array([0.2126, 0.7152, 0.0722])


def _smoothstep(low: npt.ArrayLike, high: npt.ArrayLike, x: npt.ArrayLike) -> npt.NDArray[np.float64]:
    """GLSL's smoothstep, as the Map Range node's SMOOTHSTEP computes it."""
    lo, hi, value = np.asarray(low, np.float64), np.asarray(high, np.float64), np.asarray(x, np.float64)
    span = np.where(hi - lo == 0.0, 1.0, hi - lo)
    t = np.clip((value - lo) / span, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _to_srgb8(linear: npt.NDArray[np.float64]) -> npt.NDArray[np.uint8]:
    """Linear colours to 8-bit sRGB, as Blender's Standard view shows them."""
    c = np.clip(linear, 0.0, 1.0)
    encoded = np.where(c <= 0.0031308, 12.92 * c, 1.055 * np.power(c, 1.0 / 2.4) - 0.055)
    return np.round(encoded * 255.0).astype(np.uint8)


def _from_srgb(encoded: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """sRGB colours (0 to 1) to linear."""
    return np.where(encoded <= 0.04045, encoded / 12.92, np.power((encoded + 0.055) / 1.055, 2.4))


def _box_filter(linear: npt.NDArray[np.float64], covered: npt.NDArray[np.bool_],
                factor: int) -> npt.NDArray[np.uint8]:
    """
    The picture ``linear`` (linear colours where ``covered``; it is overwritten with the background
    elsewhere) a ``factor`` times smaller, as 8-bit sRGB: each block of ``factor`` x ``factor``
    pixels averaged in linear light.
    """
    linear[~covered] = _from_srgb(np.array(BACKGROUND[:3], dtype=np.float64))
    total = np.zeros((linear.shape[0] // factor, linear.shape[1] // factor, 3))
    for row in range(factor):
        for column in range(factor):
            total += linear[row::factor, column::factor]
    out = np.empty((*total.shape[:2], 4), dtype=np.uint8)
    out[..., :3] = _to_srgb8(total / (factor * factor))
    if BACKGROUND[3] == 1.0:
        out[..., 3] = 255
    else:  # a block's alpha: its covered share opaque, the rest the background's
        coverage = np.zeros(total.shape[:2])
        for row in range(factor):
            for column in range(factor):
                coverage += covered[row::factor, column::factor]
        coverage /= factor * factor
        out[..., 3] = np.round(255.0 * (coverage + (1.0 - coverage) * BACKGROUND[3])).astype(np.uint8)
    return out


def _unit(vectors: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    squares = vectors * vectors
    if vectors.ndim == 1 or vectors.shape[-1] != 3:
        length = np.sqrt(squares.sum(axis=-1, keepdims=True))
    else:  # numpy sums a short last axis row by row; three columns at once are several times faster
        length = np.sqrt(squares[..., 0] + squares[..., 1] + squares[..., 2])[..., None]
    return vectors / np.where(length > 1e-12, length, 1.0)


class _Images:
    """
    Images as Blender stores them (float32; sRGB-encoded where the image is sRGB colour), read
    once per ``shade``; bilinear, repeating samples in linear float64, each texel decoded before
    the blend, as decoding the whole image first would (at half its memory: a 4K map is 268 MB,
    not 537).
    """

    def __init__(self) -> None:
        self._cache: dict[str, tuple[npt.NDArray[np.float32], bool] | None] = {}

    def _read(self, name: str) -> tuple[npt.NDArray[np.float32], bool] | None:
        """The image's pixels (H, W, 4) as stored and whether they are sRGB-encoded; None for no
        image or one without pixels."""
        if name not in self._cache:
            image = bpy.data.images.get(name)
            width, height = (int(image.size[0]), int(image.size[1])) if image is not None else (0, 0)
            if image is None or width * height == 0:
                self._cache[name] = None
            else:
                buffer = np.empty(width * height * 4, dtype=np.float32)
                image.pixels.foreach_get(buffer)
                srgb = not image.is_float and image.colorspace_settings.name == 'sRGB'
                self._cache[name] = (buffer.reshape(height, width, 4), srgb)
        return self._cache[name]

    def pixels(self, name: str | None) -> npt.NDArray[np.float32] | None:
        """The image's pixels (H, W, 4) as Blender stores them; None for no image (or one without
        pixels)."""
        found = None if name is None else self._read(name)
        return None if found is None else found[0]

    def sample(self, name: str | None, uv: npt.NDArray[np.float64]) -> npt.NDArray[np.float64] | None:
        """Linear RGBA at each UV, (n, 4); None for no image (or one without pixels)."""
        found = None if name is None else self._read(name)
        if found is None:
            return None
        px, srgb = found
        height, width = px.shape[:2]
        x = uv[:, 0] * width - 0.5
        y = uv[:, 1] * height - 0.5
        x0, y0 = np.floor(x), np.floor(y)
        fx, fy = (x - x0)[:, None], (y - y0)[:, None]
        x0i, y0i = x0.astype(np.int64) % width, y0.astype(np.int64) % height
        x1i, y1i = (x0i + 1) % width, (y0i + 1) % height
        c00, c01, c10, c11 = (_linear_texels(px[rows, columns], srgb)
                              for rows, columns in ((y0i, x0i), (y0i, x1i), (y1i, x0i), (y1i, x1i)))
        return (c00 * (1.0 - fx) + c01 * fx) * (1.0 - fy) + (c10 * (1.0 - fx) + c11 * fx) * fy


def _linear_texels(texels: npt.NDArray[np.float32], srgb: bool) -> npt.NDArray[np.float64]:
    """Texels (n, 4) as stored, in linear float64: sRGB-decoded colour when ``srgb``, alpha as is."""
    out = texels.astype(np.float64)
    if srgb:
        rgb = out[:, :3]
        out[:, :3] = np.where(rgb <= 0.04045, rgb / 12.92, np.power((rgb + 0.055) / 1.055, 2.4))
    return out


def _settings_for(name: str) -> ToonSettings:
    """An object's stored settings, else the defaults with its first material's base colour."""
    obj = bpy.data.objects.get(name)
    if obj is None:
        return ToonSettings()
    stored = settings_of(obj)
    if stored is not None:
        return stored
    first = next((m for m in _materials(obj) if m is not None and not _is_overlay(m)), None)
    base = _base_color_of(first)
    try:
        return ToonSettings() if base is None else ToonSettings(base_color=base)
    except (TypeError, ValueError):
        return ToonSettings()


def _shift(a: npt.NDArray[Any], dr: int, dc: int, fill: Any) -> npt.NDArray[Any]:
    """``a`` moved ``dr`` rows and ``dc`` columns; uncovered cells take ``fill``."""
    out = np.full_like(a, fill)
    height, width = a.shape[:2]
    out[max(dr, 0):height + min(dr, 0), max(dc, 0):width + min(dc, 0)] = \
        a[max(-dr, 0):height + min(-dr, 0), max(-dc, 0):width + min(-dc, 0)]
    return out


def _back_facing(buffer: GBuffer, index: int, mask: npt.NDArray[np.bool_], normal_matrix: npt.NDArray[np.float64],
                 view_dir: npt.NDArray[np.float64]) -> npt.NDArray[np.bool_]:
    """
    Which of object ``index``'s pixels (``mask``) show a triangle's back, its winding turned from
    the viewer: EEVEE turns the normal toward the viewer there and only there, so a front face
    whose smooth or custom normal points away keeps it.
    """
    tables = buffer.meshes[index]
    shown, inverse = np.unique(buffer.tri[mask], return_inverse=True)
    points = tables.positions[tables.corner_verts[tables.corner_tris[shown]]].astype(np.float64)  # (n, 3, 3)
    winding = np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0]) @ normal_matrix.T
    return ((winding @ view_dir) < 0.0)[inverse.ravel()]


def _shade_object(buffer: GBuffer, index: int, settings: ToonSettings, images: _Images, light_dir: npt.NDArray[np.float64],
                  view_dir: npt.NDArray[np.float64]
                  ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.bool_]]:
    """
    Linear colours and world normals (toward the viewer; NaN on an overlay) of object ``index``'s pixels, and which
    of them draw over hair (the object's ``draw_over``, or a ``DRAW_OVER_KEY`` slot's, where an
    overlay is drawn).
    """
    tables = buffer.meshes[index]
    mask = buffer.mask(index)
    count = int(mask.sum())
    obj = _object_named(tables.name)
    rotation = tables.matrix_world[:3, :3]
    if len(tables.corner_normals):
        normal_matrix = np.linalg.pinv(rotation).T
        normals = _unit(buffer.corner_values(index, tables.corner_normals)[mask] @ normal_matrix.T)
        normals[_back_facing(buffer, index, mask, normal_matrix, view_dir)] *= -1.0  # shaded from the side seen
    else:
        normals = np.tile(view_dir, (count, 1))
    uv_name = settings.uv_map if settings.uv_map in tables.uv_maps else tables.render_uv
    uv = (buffer.corner_values(index, tables.uv_maps[uv_name])[mask] if uv_name is not None
          else np.zeros((count, 2)))

    base_color = settings.base_color
    sampled = images.sample(base_color, _base_uv(obj, base_color, uv)) if isinstance(base_color, str) else None
    base = sampled[:, :3] if sampled is not None else np.tile(
        np.array(base_color[:3] if not isinstance(base_color, str) else ToonSettings().base_color[:3]), (count, 1))
    ilm = images.sample(settings.ilm, uv)
    specular_mask = ilm[:, 0] if ilm is not None else np.zeros(count)
    threshold = ilm[:, 1] if ilm is not None else np.full(count, 0.5)
    ramp_id = ilm[:, 3] if ilm is not None else np.zeros(count)
    strengths = np.zeros((count, 4))
    polished, gradient = buffer.attribute(index, POLISH_ATTRIBUTE), buffer.attribute(index, POLISH_GRADIENT)
    if polished is not None and polished.ndim == 3 and polished.shape[2] == 3:
        strengths[:, :3] = np.nan_to_num(polished[mask])
    if gradient is not None and gradient.ndim == 2:
        strengths[:, 3] = np.nan_to_num(gradient[mask])
    scales, ao_tint = _polish_parameters(obj)
    threshold = threshold + 2.0 * scales["RoughBreakup"] * strengths[:, 2]

    softness = max(settings.shadow_softness, 1e-4)
    lit = _smoothstep(threshold - softness, threshold + softness, 0.5 * (normals @ light_dir) + 0.5)
    if settings.sdf is not None and settings.face_group is not None:
        weights = buffer.attribute(index, FACE_ATTRIBUTE)
        sdf = images.pixels(settings.sdf)
        if weights is not None and sdf is not None:
            face = weights[mask] > 0.5
            forward = _unit(rotation @ np.array(settings.forward))
            left = _unit(np.cross(_unit(rotation @ np.array(settings.up)), forward))
            along, across = float(light_dir @ forward), float(light_dir @ left)
            theta = math.atan2(abs(across), along) / math.pi
            axis = 0.5 if settings.sdf_mirror_u is None else settings.sdf_mirror_u
            lookup = uv if across > 0.0 else np.column_stack((2.0 * axis - uv[:, 0], uv[:, 1]))
            values = images.sample(settings.sdf, lookup)
            assert values is not None
            lit_face = _smoothstep(theta - softness, theta + softness, values[:, :3] @ _LUMA)
            lit = np.where(face, lit_face, lit)
    hair_shadow = images.sample(settings.hair_shadow, uv)
    if hair_shadow is not None:
        lit = lit * hair_shadow[:, 0]

    tints = [t[:3] for t in settings.ramp_tints] or [(1.0, 1.0, 1.0)]
    tints += [tints[-1]] * (MOST_RAMP_TINTS - len(tints))
    pick = np.floor(ramp_id * max(len(settings.ramp_tints) - 1, 0) + 0.5).astype(np.int64)
    colour = base * np.array(tints)[np.clip(pick, 0, MOST_RAMP_TINTS - 1)]
    colour = colour + (1.0 - colour) * np.clip(scales["EdgeWear"] * strengths[:, 0], 0.0, 1.0)[:, None]
    colour = colour + (colour * np.array(ao_tint[:3]) - colour) * np.clip(scales["AOTint"] * strengths[:, 1], 0.0, 1.0)[:, None]
    span = scales["GradientTop"] - scales["GradientBottom"]
    colour = colour * (scales["GradientBottom"] + span * (0.3 + strengths[:, 3]) / 0.6)[:, None]
    shadow_tint = np.array(settings.shadow_tint[:3])
    shaded = colour * (shadow_tint + (1.0 - shadow_tint) * lit[:, None])
    rim = _smoothstep(0.55, 0.75, 1.0 - normals @ view_dir) * lit * settings.rim
    shaded += rim[:, None] * colour
    half = _unit(light_dir + view_dir)
    shaded += (specular_mask * ((normals @ half) > 1.0 - settings.specular_size))[:, None]
    ring_uvs = tables.uv_maps.get(settings.highlight_uv) if settings.highlight is not None else None
    ring = images.sample(settings.highlight, buffer.corner_values(index, ring_uvs)[mask]) if ring_uvs is not None else None
    if ring is not None:
        shaded += (ring[:, 0] * lit)[:, None]

    over = np.full(count, settings.draw_over)
    slots = obj.material_slots if obj is not None else []
    if len(slots) and len(tables.material_indices) and count:
        pixel_slots = tables.material_indices[tables.tri_faces[buffer.tri[mask]]]
        for k, slot in enumerate(slots):
            material = slot.material
            here = np.nonzero(pixel_slots == k)[0]
            if material is None or not len(here):
                continue
            flagged = bool(material.get(DRAW_OVER_KEY, False))
            overlay = _json_record(material, OVERLAY_KEY)
            uvs = tables.uv_maps.get(str(overlay.get("uv_map"))) if overlay is not None else None
            if overlay is None or uvs is None:
                over[here] |= flagged
                continue
            drawn = images.sample(str(overlay.get("image")), buffer.corner_values(index, uvs)[mask][here])
            if drawn is None:
                continue
            opaque = drawn[:, 3] >= 0.5
            shaded[here[opaque]] = drawn[opaque, :3]  # overlays are drawn flat, unlit
            normals[here[opaque]] = np.nan  # and are no edge of the surface: nothing to outline
            over[here[opaque]] |= flagged
    return np.clip(shaded, 0.0, 1.0), normals, over


def gbuffer_attributes(objects: Iterable[bpy.types.Object | str]) -> list[str]:
    """
    The attributes ``shade`` reads from a buffer of ``objects`` (``snapshot.gbuffer``'s
    ``attributes``): ``FACE_ATTRIBUTE``, ``POLISH_ATTRIBUTE`` and ``POLISH_GRADIENT`` where a
    mesh among them has it (without them the polish has no effect), and each object's
    ``alpha_attribute``, once each.

    :raises TypeError: If ``objects`` is not objects or names.
    """
    given = cast(object, objects)
    if isinstance(given, (str, bytes)) or not isinstance(given, Iterable):
        raise TypeError(f"objects must be a list of objects or names, not {shown(objects)}")
    names = [FACE_ATTRIBUTE]
    for item in given:
        if not isinstance(item, (bpy.types.Object, str)):
            raise TypeError(f"objects must be objects or names, not {shown(item)}")
        obj = item if isinstance(item, bpy.types.Object) else bpy.data.objects.get(item)
        data = obj.data if obj is not None else None
        if isinstance(data, bpy.types.Mesh):
            names += [n for n in (POLISH_ATTRIBUTE, POLISH_GRADIENT) if n not in names and data.attributes.get(n) is not None]
        alpha = _settings_for(item.name if isinstance(item, bpy.types.Object) else item).alpha_attribute
        if alpha is not None and alpha not in names:
            names.append(alpha)
    return names


def _base_uv(obj: bpy.types.Object | None, base_color: object, uv: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Where ``base_color`` is sampled at ``uv``: within the cell shown, when it is the object's
    expression atlas (``texture_swap``); ``uv`` itself otherwise."""
    record = _json_record(obj, EXPRESSIONS_KEY)
    if obj is not None and record is not None and record.get("image") == base_color:
        offset = _cell_offsets(record)[_cell_index(obj, record)]
        return uv / np.array([float(record["columns"]), float(record["rows"])]) + np.array(offset)
    return uv


def _object_alpha(buffer: GBuffer, index: int, own: ToonSettings, images: _Images) -> npt.NDArray[np.float64] | None:
    """Object ``index``'s alpha at each pixel (H, W; NaN off it): its ``alpha_attribute``'s, times
    its base colour image's with ``alpha_from_base_color``; None with neither."""
    alpha: npt.NDArray[np.float64] | None = None
    if own.alpha_attribute is not None:
        values = buffer.attribute(index, own.alpha_attribute)
        if values is not None and values.ndim == 2:
            alpha = values
    if own.alpha_from_base_color and isinstance(own.base_color, str):
        tables, mask = buffer.meshes[index], buffer.mask(index)
        uv_name = own.uv_map if own.uv_map in tables.uv_maps else tables.render_uv
        if uv_name is not None and mask.any():
            uv = buffer.corner_values(index, tables.uv_maps[uv_name])[mask]
            sampled = images.sample(own.base_color, _base_uv(_object_named(tables.name), own.base_color, uv))
            if sampled is not None:
                base = np.full(mask.shape, np.nan)
                base[mask] = sampled[:, 3]
                alpha = base if alpha is None else alpha * base
    return alpha


def _alpha_tested(gbuffer: GBuffer, settings: Sequence[ToonSettings], images: _Images) -> GBuffer:
    """
    ``gbuffer`` with each pixel an alpha under 0.5 cuts (an ``alpha_attribute``'s, the base colour
    image's with ``alpha_from_base_color``) showing what is behind it, as an alpha test does:
    there the view is drawn again without the object that cut (its own surfaces behind are not
    seen), and what shows is tested again, until a pixel shows a surface that is not cut or
    nothing (each view without a set of objects drawn once).
    """
    alphas = {index: own for index, own in enumerate(settings)
              if own.alpha_attribute is not None or own.alpha_from_base_color}
    if not alphas:
        return gbuffer
    shown = gbuffer
    tri, bary, ids, depth = gbuffer.tri.copy(), gbuffer.bary.copy(), gbuffer.object.copy(), gbuffer.depth.copy()
    removed = np.zeros(gbuffer.tri.shape, dtype=np.int64)  # each pixel's set of objects left out, by number
    sets: list[frozenset[int]] = [frozenset()]
    views: dict[int, GBuffer] = {}
    for _ in range(len(alphas)):  # each pass leaves out one more object at a pixel
        dropped = np.full(gbuffer.tri.shape, -1, dtype=np.int64)
        for index, own in alphas.items():
            alpha = _object_alpha(shown, index, own, images)
            if alpha is None:
                continue
            with np.errstate(invalid="ignore"):
                dropped[shown.mask(index) & (alpha < 0.5)] = index
        cut = dropped >= 0
        if not cut.any():
            break
        for before, index in {(int(r), int(d)) for r, d in zip(removed[cut], dropped[cut], strict=True)}:
            left_out = sets[before] | {index}
            if left_out not in sets:
                sets.append(left_out)
            number = sets.index(left_out)
            if number not in views:
                views[number] = gbuffer.without(sorted(gbuffer.names[k] for k in left_out))
            under = views[number]
            to_ours = np.array([gbuffer.names.index(n) for n in under.names] + [-1], dtype=np.int32)
            here = cut & (removed == before) & (dropped == index)
            tri[here], bary[here], depth[here] = under.tri[here], under.bary[here], under.depth[here]
            ids[here] = to_ours[under.object[here]]
            removed[here] = number
        shown = dataclasses.replace(gbuffer, tri=tri.copy(), bary=bary.copy(), object=ids.copy(), depth=depth.copy())
    return shown


def _is_hair(tables: MeshTables) -> bool:
    if HAIR_ATTRIBUTE in tables.attributes:
        return True
    obj = _object_named(tables.name)
    data = obj.data if obj is not None else None
    return isinstance(data, bpy.types.Mesh) and data.attributes.get(HAIR_ATTRIBUTE) is not None


def _may_draw_over(name: str, settings: ToonSettings) -> bool:
    obj = _object_named(name)
    return settings.draw_over or (obj is not None and any(
        slot.material is not None and bool(slot.material.get(DRAW_OVER_KEY, False)) for slot in obj.material_slots))


def _draw_over_hair(gbuffer: GBuffer, settings: Sequence[ToonSettings], linear: npt.NDArray[np.float64],
                    images: _Images, light_dir: npt.NDArray[np.float64], view_dir: npt.NDArray[np.float64]) -> None:
    """Where hair hides what draws over it, ``linear`` becomes half the hair and half that."""
    hair = [index for index, tables in enumerate(gbuffer.meshes) if _is_hair(tables)]
    if not hair or not any(_may_draw_over(tables.name, own) for index, (tables, own)
                           in enumerate(zip(gbuffer.meshes, settings, strict=True)) if index not in hair):
        return
    covered = np.isin(gbuffer.object, hair)
    if not covered.any():
        return
    under = gbuffer.without([gbuffer.names[index] for index in hair])
    for index, tables in enumerate(under.meshes):
        own = _settings_for(tables.name)
        mask = under.mask(index) & covered
        if not mask.any() or not _may_draw_over(tables.name, own):
            continue
        colours, _, over = _shade_object(under, index, own, images, light_dir, view_dir)
        picked = np.zeros(gbuffer.tri.shape, dtype=np.bool_)
        picked[under.mask(index)] = over
        picked &= covered
        hidden = np.zeros((*gbuffer.tri.shape, 3))
        hidden[under.mask(index)] = colours
        linear[picked] = 0.5 * linear[picked] + 0.5 * hidden[picked]


def shade(gbuffer: GBuffer, *, light: Sequence[float] | None = None, outlines: bool = True,
          aa: int = 1) -> npt.NDArray[np.uint8]:
    """
    Shade a visibility buffer (``snapshot.gbuffer``) as the toon material does in EEVEE (the
    formulas in this module's docstring), each object from ``settings_of`` or, when it is not
    set up, the defaults with its first material's base colour; then outline it, unless
    ``outlines`` is False (the surface alone, as for measuring its colours).

    Outlines are drawn on the object's side of every pixel where the object, the depth (a jump
    of over 2 %) or the normal (over 60°) changes from a neighbour, ``outline_width`` wide (at
    least a pixel) in ``outline_color``. Face shading and alpha tests need the buffer made with
    ``attributes=gbuffer_attributes(objects)``; without them faces shade by N·L and nothing is
    cut. Where an ``alpha_attribute`` is under 0.5 the view is drawn again without that object
    to see what is behind (another object; not the object's own surface behind). The highlight is
    added where it is lit. Missing images are left out.

    An expression atlas is sampled at the cell its object's index property picks; overlay slots
    are drawn flat in their image's colour where its alpha is at least 0.5; and where hair (an
    object with the ``HAIR_ATTRIBUTE`` face attribute) hides an object with ``draw_over``, or a
    slot whose material has ``DRAW_OVER_KEY`` (only where an overlay is drawn, for an overlay),
    the pixel is half the hair and half that (the view is drawn again without the hair to see it).

    :param light: Toward the light, in world space. Default: toward the sun the toon materials
        follow (``light``), else ``(0.4, -0.6, 0.7)``.
    :param aa: Anti-aliasing, 1 to 4: the buffer is drawn at ``aa`` times the picture's size,
        shaded at that size (outlines as wide in metres) and each ``aa`` x ``aa`` block averaged
        in linear light into one pixel. 1, the default, shades pixel for pixel, as ever.
    :return: (H / aa, W / aa, 4) 8-bit sRGB, rows bottom first, ``snapshot.BACKGROUND`` where
        nothing is drawn.
    :raises ValueError: For an ``aa`` out of range, or one the buffer's sides are not a multiple of.
    """
    if not isinstance(cast(object, outlines), bool):  # MCP callers send any JSON type
        raise TypeError(f"outlines must be true or false, not {shown(outlines)}")
    factor = whole(aa, "aa", low=1, high=4)
    if gbuffer.tri.shape[0] % factor or gbuffer.tri.shape[1] % factor:
        raise ValueError(f"aa: a {gbuffer.tri.shape[1]} x {gbuffer.tri.shape[0]} buffer does not split into "
                         f"{factor} x {factor} blocks; draw it at a multiple of {factor}")
    light_dir = _unit(np.array(_vec3(_toon_light_direction() if light is None else light, "light"), dtype=np.float64))
    height, width = gbuffer.tri.shape
    # The camera's +Z, toward the viewer, in world space.
    view_dir = _unit(np.array(gbuffer.view_matrix.inverted(), dtype=np.float64)[:3, 2])
    linear = np.zeros((height, width, 3))
    normals = np.zeros((height, width, 3))
    images = _Images()
    settings = [_settings_for(tables.name) for tables in gbuffer.meshes]
    gbuffer = _alpha_tested(gbuffer, settings, images)
    for index, own in enumerate(settings):
        mask = gbuffer.mask(index)
        if mask.any():
            linear[mask], normals[mask], _ = _shade_object(gbuffer, index, own, images, light_dir, view_dir)
    _draw_over_hair(gbuffer, settings, linear, images, light_dir, view_dir)

    # Outlines: where the object, the distance or the normal changes between neighbours.
    covered = gbuffer.object >= 0
    projection = np.array(gbuffer.projection, dtype=np.float64)
    distance = np.where(covered, -(gbuffer.depth.astype(np.float64) - projection[2, 3]) / projection[2, 2], np.inf)
    edge = np.zeros((height, width), dtype=np.bool_)
    flat = np.isnan(normals[..., 0])  # overlays' pixels: drawn on the surface, no edge of it
    for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        other = _shift(gbuffer.object, dr, dc, -1)
        other_distance = _shift(distance, dr, dc, np.inf)
        same = other == gbuffer.object
        with np.errstate(invalid="ignore"):
            jump = np.abs(distance - other_distance) > 0.02 * np.minimum(distance, other_distance)
        along = normals * _shift(normals, dr, dc, 0.0)
        bend = along[..., 0] + along[..., 1] + along[..., 2] < 0.5
        edge |= ~same | (same & (jump | bend) & ~_shift(flat, dr, dc, False))
    edge &= covered & ~flat
    pixel_size = 2.0 / (projection[0, 0] * width)
    for index, own in enumerate(settings):
        if not outlines or own.outline_width <= 0.0:
            continue
        mask = gbuffer.mask(index)
        lines = edge & mask
        for _ in range(max(factor, round(own.outline_width / pixel_size)) - 1):  # at least a pixel of the picture
            grown = lines.copy()
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    grown |= _shift(lines, dr, dc, False)
            lines = grown & mask
        lines &= ~flat
        linear[lines] = own.outline_color[:3]

    if factor > 1:
        return _box_filter(linear, covered, factor)
    out = np.empty((height, width, 4), dtype=np.uint8)
    out[..., :3] = _to_srgb8(linear)
    out[..., 3] = 255
    out[~covered] = [round(c * 255) for c in BACKGROUND]
    return out


def _direction(azimuth: float, elevation: float) -> Vec3:
    """Toward a light ``azimuth`` degrees from the front (-Y) toward the character's left (+X)."""
    a, e = math.radians(azimuth), math.radians(elevation)
    return (math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e))


@returns("filepath", "width", "height", "panels")
def light_sweep(objects: Iterable[bpy.types.Object | str], *, azimuths: Sequence[float] = (-90.0, -45.0, 0.0, 45.0, 90.0),
                elevation: float = 30.0, view: str = "front", size: int = 256,
                filepath: str | None = None) -> dict[str, Any]:
    """
    A labelled sheet of TOON views, one per light direction: how an AI checks a face's shadow
    shapes (a face SDF) and the terminator on a body as the light moves.

    :param azimuths: Light angles in degrees from the front (the -Y side the character faces),
        positive toward the character's left (+X); at most 24.
    :param elevation: Light angle above the horizon, in degrees (-90 to 90).
    :return: As ``snapshot.sheet``; labels read ``"light <azimuth>°"``.
    :raises TypeError: If ``objects`` is a name rather than a list of them.
    :raises ValueError: For no azimuths or more than 24, or a value out of range.
    """
    if isinstance(azimuths, str) or not isinstance(azimuths, Sequence):  # pyright: ignore[reportUnnecessaryIsInstance] (callers send any JSON)
        raise TypeError(f"azimuths must be a list of angles, not {shown(azimuths)}")
    angles = [number(a, f"azimuths[{i}]") for i, a in enumerate(cast(Sequence[object], azimuths))]
    if not 1 <= len(angles) <= 24:
        raise ValueError(f"azimuths must have 1 to 24 angles, not {len(angles)}")
    up = number(elevation, "elevation", low=-90.0, high=90.0)
    if isinstance(objects, (str, bytes)) or not isinstance(objects, Iterable):  # pyright: ignore[reportUnnecessaryIsInstance] (callers send any JSON)
        raise TypeError(f"objects must be a list of objects or names, not {shown(objects)}")
    objs = list(objects)
    panels = [{"objects": objs, "view": view, "mode": "TOON", "light": _direction(a, up), "label": f"light {a:g}°"}
              for a in angles]
    return sheet(panels, columns=min(len(panels), 5), size=size, title="Light sweep", filepath=filepath)


def _geometry_objects(objects: Iterable[bpy.types.Object | str]) -> list[bpy.types.Object]:
    if isinstance(objects, (str, bytes)) or not isinstance(objects, Iterable):  # pyright: ignore[reportUnnecessaryIsInstance] (callers send any JSON)
        raise TypeError(f"objects must be a list of objects or names, not {shown(objects)}")
    result: list[bpy.types.Object] = []
    for item in cast(Iterable[object], objects):
        if not isinstance(item, (str, bpy.types.Object)):
            raise TypeError(f"objects must hold objects or names, not {shown(item)}")
        obj = bpy.data.objects.get(item) if isinstance(item, str) else item
        if obj is None:
            raise ValueError(f"objects: there is no object {item!r}")
        if obj.type in {'MESH', 'CURVE', 'SURFACE', 'META', 'FONT', 'CURVES', 'POINTCLOUD'}:
            result.append(obj)
    if not result:
        raise ValueError("objects: none has geometry to render")
    return result


def render_eevee(objects: Iterable[bpy.types.Object | str], *, view: str = "front", size: int = 512,
                 light: Sequence[float] | None = None, filepath: str | None = None) -> npt.NDArray[np.uint8] | None:
    """
    Render the objects' toon materials with EEVEE (outline shells included), framed as
    ``snapshot.view_pixels`` frames them, through a temporary scene and orthographic camera that
    are removed afterwards. The Standard view transform and a transparent film are used.

    Returns None when EEVEE cannot render here (no GPU context, as in some headless setups).

    :param light: Toward the light, in world space: the toon sun is turned there for the render
        and back afterwards. Default: as it is.
    :param filepath: Also keep the PNG here (this path, with no extension added).
    :return: (size, size, 4) 8-bit sRGB with alpha, rows bottom first, or None.
    """
    objs = _geometry_objects(objects)
    if filepath is not None and not isinstance(cast(object, filepath), str):
        raise TypeError(f"filepath must be a path or None, not {shown(filepath)}")
    pixels = whole(size, "size", low=16, high=4096)
    aim = None if light is None else Vector(_vec3(light, "light")).normalized()
    lo, hi = bounds(objs)
    view_matrix, projection = view_matrices(lo, hi, view)

    sun = _toon_sun()
    group = _ours(_GROUP, "ShaderNodeTree")
    restore: list[tuple[Any, str, Any]] = []
    images_before = set(bpy.data.images.keys())
    scene: bpy.types.Scene | None = None
    camera: bpy.types.Object | None = None
    camera_data: bpy.types.Camera | None = None
    own_file = filepath is None
    path = "" if filepath is None else filepath
    try:  # whatever fails, the finally turns the light back and removes what was made
        if aim is not None and sun is not None:
            restore += [(sun, "rotation_mode", sun.rotation_mode), (sun, "rotation_euler", sun.rotation_euler.copy())]
            sun.rotation_mode = 'XYZ'
            sun.rotation_euler = aim.to_track_quat('Z', 'Y').to_euler()
        elif aim is not None and group is not None:
            node = group.nodes[_LIGHT_NODE]
            for k, axis in enumerate("XYZ"):
                socket = node.inputs[axis]
                restore.append((socket, "default_value", getattr(socket, "default_value")))  # noqa: B009 (per subclass)
                setattr(socket, "default_value", aim[k])  # noqa: B010
        if filepath is None:
            handle, path = tempfile.mkstemp(suffix=".png", prefix="agent_toon_")
            os.close(handle)
        scene = bpy.data.scenes.new("AgentToonRender")
        camera_data = bpy.data.cameras.new("AgentToonRender")
        camera = bpy.data.objects.new("AgentToonRender", camera_data)
        scene.collection.objects.link(camera)
        for obj in objs:
            scene.collection.objects.link(obj)
        if sun is not None:
            scene.collection.objects.link(sun)
        scene.camera = camera
        scene.world = None
        camera_data.type = 'ORTHO'
        p = np.array(projection, dtype=np.float64)
        camera_data.ortho_scale = 2.0 / p[0, 0]
        near_far = -2.0 / p[2, 2]  # far - near
        camera_data.clip_start = (-p[2, 3] * near_far - near_far) / 2.0
        camera_data.clip_end = (-p[2, 3] * near_far + near_far) / 2.0
        camera.matrix_world = view_matrix.inverted()
        render = scene.render
        render.engine = 'BLENDER_EEVEE'
        render.resolution_x = render.resolution_y = pixels
        render.resolution_percentage = 100
        render.film_transparent = True
        render.image_settings.file_format = 'PNG'
        render.image_settings.color_mode = 'RGBA'
        render.image_settings.color_depth = '8'
        render.filepath = path
        render.use_file_extension = False  # the file is the path given, .png or not
        view_settings = scene.view_settings
        assert view_settings is not None
        # The stub lists only some view transforms and looks.
        setattr(view_settings, "view_transform", 'Standard')  # noqa: B010
        setattr(view_settings, "look", 'None')  # noqa: B010
        try:
            _ = bpy.ops.render.render(write_still=True, scene=scene.name)
        except RuntimeError:
            return None
        loaded = bpy.data.images.load(path, check_existing=False)
        try:
            buffer = np.empty(pixels * pixels * 4, dtype=np.float32)
            loaded.pixels.foreach_get(buffer)
        finally:
            bpy.data.images.remove(loaded)
        return np.round(buffer.reshape(pixels, pixels, 4) * 255.0).astype(np.uint8)
    finally:
        if scene is not None:
            bpy.data.scenes.remove(scene)
        if camera is not None:
            bpy.data.objects.remove(camera)
        if camera_data is not None:
            bpy.data.cameras.remove(camera_data)
        for target, attr, value in restore:
            setattr(target, attr, value)
        for name in set(bpy.data.images.keys()) - images_before:
            image = bpy.data.images.get(name)
            if image is not None and image.type == 'RENDER_RESULT':
                bpy.data.images.remove(image)
        if own_file and path and os.path.exists(path):
            os.remove(path)
