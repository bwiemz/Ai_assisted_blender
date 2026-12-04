# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
A texture layer stack on a material: fills, images, procedurals, gradients and paint layers,
blended per channel with masks, compiled to one node group per channel feeding a Principled
BSDF (and AOV outputs for the channels a Principled BSDF has no input for).
"""

from __future__ import annotations

import contextlib
import copy
import hashlib
import json
import math
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TypeGuard

import bpy
import numpy as np

from .._numbers import as_float, finite, shown
from .._result import returns
from ..schema import SchemaError, build_node_tree, suggest

__all__ = (
    "BLENDS",
    "CHANNELS",
    "PROCEDURALS",
    "LayerStack",
    "Mask",
)

CHANNELS: dict[str, tuple[str, object]] = {
    "base_color": ("COLOR", (0.8, 0.8, 0.8, 1.0)),
    "roughness": ("FLOAT", 0.5),
    "metallic": ("FLOAT", 0.0),
    "height": ("FLOAT", 0.5),
    "normal": ("NORMAL", None),
    "emission": ("COLOR", (0.0, 0.0, 0.0, 1.0)),
    "ao": ("FLOAT", 1.0),
    "specular_mask": ("FLOAT", 0.0),
    "shadow_threshold": ("FLOAT", 0.5),
    "ramp_id": ("FLOAT", 0.0),
    "outline_width": ("FLOAT", 1.0),
}
"""Channel name to (type, default): COLOR (linear RGBA), FLOAT, or NORMAL (tangent space)."""

BLENDS: tuple[str, ...] = (
    "MIX", "MULTIPLY", "SCREEN", "OVERLAY", "ADD", "SUBTRACT", "DARKEN", "LIGHTEN", "SOFT_LIGHT",
    "LINEAR_LIGHT", "DIFFERENCE",
)

PROCEDURALS: dict[str, tuple[str, str]] = {
    "NOISE": ("ShaderNodeTexNoise", "Fac"),
    "VORONOI": ("ShaderNodeTexVoronoi", "Distance"),
    "WAVE": ("ShaderNodeTexWave", "Fac"),
    "MAGIC": ("ShaderNodeTexMagic", "Fac"),
    "CHECKER": ("ShaderNodeTexChecker", "Fac"),
    "GRADIENT": ("ShaderNodeTexGradient", "Fac"),
}
"""Procedural kind to (texture node, output used as 0..1 value). GRADIENT runs over the object's
bounding box (generated coordinates); the others use object coordinates."""

# Principled BSDF inputs of the PBR channels; the others become AOV outputs.
PBR_INPUTS: dict[str, str] = {
    "base_color": "Base Color",
    "roughness": "Roughness",
    "metallic": "Metallic",
    "emission": "Emission Color",
}

_STATE = "agent_layers"
_VERSION = 1
# The stack id tagged on the node groups and paint images a stack made: only those are its own.
_OWNER = "agent_layers_owner"
_SLOT = "agent_layers_slot"  # on paint images: "<layer>\n<channel>", so a renamed one is still found
_MAX_NAME = 255  # bytes in an ID name (MAX_ID_NAME less the type code and the terminator)
_MAX_LAYER_NAME = 64  # bytes
_MAX_SIZE = 8192  # paint images: 8192^2 RGBA floats are 1 GiB
_MASK_KINDS = ("IMAGE", "VERTEX_COLOR", "MESH_MAP", "PROCEDURAL")
_COMPONENTS = ("R", "G", "B", "A")
_KINDS = ("FILL", "IMAGE", "PROCEDURAL", "GRADIENT", "PAINT")
_COMMON = ("name", "kind", "blend", "opacity", "mask", "enabled")
_SETTABLE: dict[str, tuple[str, ...]] = {
    "FILL": ("values",),
    "IMAGE": ("channels", "projection", "scale"),
    "PROCEDURAL": ("procedural", "params", "channels"),
    "GRADIENT": ("axis", "stops", "channels", "space"),
    "PAINT": (),
}


@dataclass
class Mask:
    """
    What limits a layer, as a 0..1 factor multiplying its opacity.

    :param kind: ``IMAGE`` (an image's path or name, by the material's UV map, read as
        ``LayerStack.add_image`` reads data), ``VERTEX_COLOR`` (a colour attribute's name),
        ``MESH_MAP`` (the name of an image from ``bake_mesh_maps``, read by the UV map it was
        baked for) or ``PROCEDURAL`` (a kind from ``PROCEDURALS``, its node's inputs and
        properties in ``params``).
    :param channel: Which component of the source: R, G, B or A (ignored for PROCEDURAL).
    :param invert: Use 1 - the factor.
    :param levels: Source values mapped to 0 and 1 (clamped), before ``invert``.
    """

    kind: str
    source: str
    channel: str = "R"
    invert: bool = False
    levels: tuple[float, float] = (0.0, 1.0)
    params: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.kind not in _MASK_KINDS:
            raise ValueError(f"unknown mask kind {self.kind!r}{suggest(self.kind, _MASK_KINDS)}; "
                             f"kinds: {', '.join(_MASK_KINDS)}")
        if self.channel not in _COMPONENTS:
            raise ValueError(f"mask channel must be one of R, G, B, A, not {self.channel!r}")
        if self.kind == "PROCEDURAL" and self.source not in PROCEDURALS:
            raise ValueError(f"unknown procedural {self.source!r}{suggest(self.source, PROCEDURALS)}")
        low, high = (as_float(v) for v in self.levels)
        if not (finite(low) and finite(high) and low != high):
            raise ValueError(f"mask levels must be two different finite values, not {self.levels}")
        self.levels = (low, high)

    @returns("kind", "source", "channel", "invert", "levels", "params")
    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "source": self.source, "channel": self.channel, "invert": self.invert,
                "levels": list(self.levels), "params": dict(self.params)}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Mask:
        return cls(data["kind"], data["source"], data.get("channel", "R"), bool(data.get("invert", False)),
                   tuple(data.get("levels", (0.0, 1.0))), dict(data.get("params", {})))


# ---------------------------------------------------------------------------------------------
# Values


def _numbers(value: object, counts: tuple[int, ...]) -> list[float] | None:
    """``value`` as floats if it is a sequence of ``counts`` numbers, else None."""
    if isinstance(value, str) or not isinstance(value, Sequence):
        return None
    items: Sequence[Any] = value
    if len(items) not in counts or not all(isinstance(v, int | float) and not isinstance(v, bool) for v in items):
        return None
    return [as_float(v) for v in items]


def _color(value: object, what: str) -> list[float]:
    numbers = _numbers(value, (3, 4))
    if numbers is None:
        raise ValueError(f"{what} must be 3 or 4 numbers (linear RGB[A]), not {value!r}")
    rgba = numbers + ([1.0] if len(numbers) == 3 else [])
    if not all(finite(v) for v in rgba):
        raise ValueError(f"{what} must be finite, not {value!r}")
    return rgba


def _float(value: object, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float) or not finite(value):
        raise ValueError(f"{what} must be a finite number, not {shown(value)}")
    return float(value)


def _normal(value: object, what: str) -> list[float]:
    xyz = _numbers(value, (3,))
    if xyz is None:
        raise ValueError(f"{what} must be a tangent-space normal (x, y, z), not {value!r}")
    length = math.sqrt(sum(v * v for v in xyz))
    if not (finite(length) and length > 0.0 and xyz[2] > 0.0):
        raise ValueError(f"{what} must be finite, non-zero and point out of the surface (z > 0), not {value!r}")
    return [v / length for v in xyz]


def _value(channel: str, value: object, what: str) -> object:
    kind = CHANNELS[channel][0]
    if kind == "COLOR":
        return _color(value, what)
    if kind == "FLOAT":
        return _float(value, what)
    return _normal(value, what)


# ---------------------------------------------------------------------------------------------
# The stack


class LayerStack:
    """
    A material's layer stack. Layers are listed bottom first; each mutating method validates its
    arguments, stores the stack as JSON in ``material["agent_layers"]`` and recompiles, so the
    material always shows the stack. The stack owns the material's node tree: compiling replaces
    it. Node groups are named ``AGT_<material>_<channel>`` and paint images
    ``AGT_<material>_<layer>_<channel>`` (shortened with a hash past 255 bytes; ``.001`` if
    taken), each tagged with the stack's id: a stack only reuses, renames or deletes its own.
    After copying a material, call ``LayerStack.load(copy).compile()`` to give the copy its own
    node groups and copies of its paint images.

    Blending: COLOR and FLOAT channels mix each layer over the result below with its blend mode,
    by ``opacity`` x mask (x the layer's own factor: a procedural's value, a paint image's alpha).
    NORMAL layers combine as ``normalize(n1.xy + n2.xy, n1.z * n2.z)`` whatever their blend
    mode. ``height`` feeds a Bump node and ``normal`` a Normal Map node, both into the Principled
    BSDF's normal; channels the BSDF has no input for go to AOV outputs named after them.
    """

    def __init__(self, material: bpy.types.Material, state: dict[str, Any]) -> None:
        self._material: bpy.types.Material = material
        self._state: dict[str, Any] = state

    # -- construction ------------------------------------------------------------------------

    @classmethod
    def create(
        cls,
        material: bpy.types.Material,
        channels: Sequence[str] = ("base_color", "roughness", "metallic", "normal"),
        *,
        uv_map: str = "",
        bump_distance: float = 0.02,
    ) -> LayerStack:
        """
        Start a stack on ``material`` (replacing its node tree and any stack it had, even one
        this version cannot read; if this fails, the material is left as it was).

        :param channels: From ``CHANNELS``.
        :param uv_map: The UV map image, paint and normal layers use ("": the active one).
        :param bump_distance: World-space height of the ``height`` channel's 0..1 range.
        :raises TypeError: For a non-material.
        :raises ValueError: For an unknown or repeated channel, or a bad distance.
        """
        _check_material(material)
        if isinstance(channels, str):
            raise TypeError("channels must be a sequence of channel names, not a string")
        names = list(channels)
        if not names:
            raise ValueError("a stack needs at least one channel")
        for name in names:
            _check_channel(name)
        if len(set(names)) != len(names):
            raise ValueError(f"channels lists a channel twice: {names}")
        raw = material.get(_STATE)
        try:
            previous = cls.load(material) if cls.has_stack(material) else None
        except ValueError:  # damaged, or from another version: replaced like no stack at all
            previous = None
        # The old stack's groups are reused (and its paint images swept) unless this material is a
        # copy, whose old stack is the original's.
        inherit = previous is not None and not _is_copy(material, previous._state)
        state = {"version": _VERSION, "id": previous._state["id"] if previous and inherit else uuid.uuid4().hex,
                 "material": material.name, "channels": names, "uv_map": str(uv_map),
                 "bump_distance": _float(bump_distance, "bump_distance"), "layers": [],
                 "groups": dict(previous._state["groups"]) if previous and inherit else {}}
        stack = cls(material, previous._state if previous else state)
        try:
            stack._commit(state, fresh=previous is None)
        except BaseException:
            if previous is None and isinstance(raw, str):
                material[_STATE] = raw  # an unreadable stack stays as it was
            raise
        return stack

    @classmethod
    def load(cls, material: bpy.types.Material) -> LayerStack:
        """
        The stack stored on ``material``.

        :raises ValueError: If it has none, or one this version cannot read.
        """
        _check_material(material)
        if not cls.has_stack(material):
            raise ValueError(f"material {material.name!r} has no layer stack")
        raw = str(material[_STATE])
        try:
            state = json.loads(raw)
        except json.JSONDecodeError as ex:
            raise ValueError(f"material {material.name!r} has a damaged layer stack: {ex}") from ex
        if (not isinstance(state, dict) or state.get("version") != _VERSION or not isinstance(state.get("id"), str)
                or not isinstance(state.get("groups"), dict)):
            raise ValueError(f"material {material.name!r} has a layer stack of an unknown version")
        return cls(material, state)

    @staticmethod
    def has_stack(material: bpy.types.Material) -> bool:
        """Whether ``material`` carries a layer stack."""
        return isinstance(material.get(_STATE), str)

    # -- reading -----------------------------------------------------------------------------

    @property
    def material(self) -> bpy.types.Material:
        return self._material

    @property
    def channels(self) -> tuple[str, ...]:
        return tuple(self._state["channels"])

    @property
    def uv_map(self) -> str:
        return str(self._state["uv_map"])

    def layers(self) -> list[dict[str, Any]]:
        """The layers, bottom first, as plain dicts (copies: change them with ``set``)."""
        return [dict(copy.deepcopy(layer), index=i) for i, layer in enumerate(self._state["layers"])]

    def group_name(self, channel: str) -> str:
        """The name of the node group computing ``channel``."""
        if channel not in self._state["groups"]:
            raise ValueError(f"channel {channel!r} is not in this stack; its channels: {', '.join(self.channels)}")
        return str(self._state["groups"][channel])

    # -- adding ------------------------------------------------------------------------------

    def add_fill(self, name: str, values: Mapping[str, object], *, blend: str = "MIX", opacity: float = 1.0,
                 mask: Mask | None = None, index: int | None = None) -> str:
        """
        A layer of constant values: ``{"base_color": (r, g, b[, a]), "roughness": 0.3, "normal":
        (x, y, z)}`` (linear colours; tangent-space normals).

        :return: The layer's name (``name``, or with ``.001`` and so on if taken).
        """
        return self._add({"kind": "FILL", "values": dict(values)}, name, blend, opacity, mask, index)

    def add_image(self, name: str, path: str, channels: Mapping[str, str], *, projection: str = "UV",
                  scale: float = 1.0, blend: str = "MIX", opacity: float = 1.0, mask: Mask | None = None,
                  index: int | None = None) -> str:
        """
        An image file (or the name of a loaded image) feeding channels: ``{"base_color": "RGB",
        "roughness": "G", "normal": "RGB"}``. COLOR channels take ``RGB``; FLOAT channels one
        component (R, G, B or A); ``normal`` takes ``RGB`` as an OpenGL tangent-space normal map.
        An image that feeds a COLOR channel keeps its colour space, so its R, G and B cannot also
        feed data channels (A can); any other image is read as Non-Color. Channels are read as
        stored: alpha is a channel of its own, never applied to the colour (a file is loaded with
        its alpha mode Channel Packed; a loaded image named instead must have its alpha channel
        packed, or no alpha, unless it is Non-Color).

        :param projection: ``UV`` (the stack's UV map) or ``BOX`` (triplanar in object space).
        :param scale: Tiling: texture coordinates are multiplied by it.
        """
        return self._add({"kind": "IMAGE", "path": str(path), "channels": dict(channels),
                          "projection": projection, "scale": scale}, name, blend, opacity, mask, index)

    def add_procedural(self, name: str, kind: str, params: Mapping[str, object],
                       channels: Mapping[str, object], *, blend: str = "MIX", opacity: float = 1.0,
                       mask: Mask | None = None, index: int | None = None) -> str:
        """
        A procedural texture (a kind from ``PROCEDURALS``; ``params`` set its node's inputs and
        properties by name, e.g. ``{"Scale": 8.0, "Detail": 4.0}``). Each channel takes either a
        value, applied where the procedural is high (its 0..1 value scales the opacity), or a pair
        ``(value_at_0, value_at_1)`` it ranges over.
        """
        return self._add({"kind": "PROCEDURAL", "procedural": kind, "params": dict(params),
                          "channels": dict(channels)}, name, blend, opacity, mask, index)

    def add_gradient(self, name: str, axis: str, stops: Sequence[tuple[float, Sequence[float]]], *,
                     channels: Sequence[str] = ("base_color",), space: str = "OBJECT", blend: str = "MIX",
                     opacity: float = 1.0, mask: Mask | None = None, index: int | None = None) -> str:
        """
        A colour ramp along ``axis`` (X, Y or Z of the object's bounding box with ``space=
        "OBJECT"``, 0 to 1 from its low to its high side; X = U and Y = V with ``space="UV"``).
        ``stops`` are ``(position, (r, g, b[, a]))``; FLOAT channels take the stops' red.
        """
        return self._add({"kind": "GRADIENT", "axis": axis, "space": space, "channels": list(channels),
                          "stops": [[pos, list(color)] for pos, color in stops]}, name, blend, opacity, mask, index)

    def add_paint(self, name: str, *, size: int = 2048, channels: Sequence[str] | None = None,
                  blend: str = "MIX", opacity: float = 1.0, mask: Mask | None = None,
                  index: int | None = None) -> str:
        """
        A paint layer: a blank float image per channel (``paint_image``), transparent until
        written to (e.g. ``image.pixels.foreach_set`` from numpy); its alpha is the layer's own
        factor. Default channels: the stack's, except ``normal``. The images have a fake user, but
        Blender keeps a generated image's pixels only while the file is open: ``pack()`` them (or
        save them to files) before saving the .blend. A copy of one (``image.copy()``) carries the
        stack's tags and goes when its layer does, unless something uses it: delete its
        ``agent_layers_owner`` property to keep it as your own.
        """
        chosen = [c for c in self.channels if c != "normal"] if channels is None else list(channels)
        if isinstance(size, bool) or not isinstance(size, int) or not 1 <= size <= _MAX_SIZE:  # pyright: ignore[reportUnnecessaryIsInstance] (MCP callers send any JSON type)
            raise ValueError(f"size must be a whole number from 1 to {_MAX_SIZE}, not {size!r}")
        return self._add({"kind": "PAINT", "size": size, "channels": chosen}, name, blend, opacity, mask, index)

    def paint_image(self, name: str, channel: str) -> bpy.types.Image:
        """The image of paint layer ``name`` for ``channel``."""
        layer = self._layer(name)
        if layer["kind"] != "PAINT" or channel not in layer["channels"]:
            raise ValueError(f"layer {name!r} has no paint image for {channel!r}")
        image = bpy.data.images.get(layer["images"][channel])
        # Renamed or removed since, or this is a copied material still sharing the original's:
        # claim one.
        if (not _owned(image, self._state["id"]) or image.get(_SLOT) != _slot(name, channel)
                or _is_copy(self._material, self._state)):
            self.compile()
            image = bpy.data.images.get(self._layer(name)["images"][channel])
        assert image is not None
        return image

    # -- editing -----------------------------------------------------------------------------

    def remove(self, name: str) -> None:
        """Remove layer ``name`` (and its paint images)."""
        _ = self._layer(name)
        state = copy.deepcopy(self._state)
        state["layers"] = [entry for entry in state["layers"] if entry["name"] != name]
        self._commit(state)  # its paint images go with it (``_sweep``)

    def move(self, name: str, index: int) -> None:
        """Move layer ``name`` to ``index`` (0 is the bottom; negative counts from the top)."""
        layer = self._layer(name)
        state = copy.deepcopy(self._state)
        layers = [entry for entry in state["layers"] if entry["name"] != name]
        count = len(state["layers"])
        if not -count <= index < count:
            raise IndexError(f"index {index} is out of range for {count} layers")
        layers.insert(index if index >= 0 else count + index, copy.deepcopy(layer))
        state["layers"] = layers
        self._commit(state)

    def set(self, name: str, **props: Any) -> None:
        """
        Change layer ``name``: ``blend``, ``opacity``, ``mask`` (a ``Mask`` or None), ``enabled``,
        and what its kind takes (FILL ``values``; IMAGE ``channels``, ``projection``, ``scale``;
        PROCEDURAL ``procedural``, ``params``, ``channels``; GRADIENT ``axis``, ``stops``,
        ``channels``, ``space``).
        """
        layer = copy.deepcopy(self._layer(name))
        allowed = ("blend", "opacity", "mask", "enabled", *_SETTABLE[layer["kind"]])
        for key, value in props.items():
            if key not in allowed:
                raise ValueError(f"a {layer['kind']} layer has no setting {key!r}{suggest(key, allowed)}; "
                                 f"settings: {', '.join(allowed)}")
            if key == "mask":
                layer[key] = None if value is None else _mask_dict(value)
            elif key == "stops":
                layer[key] = [[pos, list(color)] for pos, color in value]
            else:
                layer[key] = copy.deepcopy(value)
        validated = self._validate(layer)
        state = copy.deepcopy(self._state)
        state["layers"] = [validated if entry["name"] == name else entry for entry in state["layers"]]
        self._commit(state)

    def compile(self) -> None:
        """Rebuild the node groups and the material's node tree from the stored stack (after a
        rename or a copy of the material, say)."""
        self._commit(copy.deepcopy(self._state))

    # -- internals ---------------------------------------------------------------------------

    def _layer(self, name: str) -> dict[str, Any]:
        for layer in self._state["layers"]:
            if layer["name"] == name:
                return layer
        names = [layer["name"] for layer in self._state["layers"]]
        raise ValueError(f"no layer {name!r}{suggest(name, names)}; layers: {names}")

    def _add(self, layer: dict[str, Any], name: str, blend: str, opacity: float, mask: Mask | None,
             index: int | None) -> str:
        if not isinstance(name, str) or not name.strip():  # pyright: ignore[reportUnnecessaryIsInstance] (MCP callers send any JSON type)
            raise ValueError(f"a layer needs a name, not {name!r}")
        if len(name.encode()) > _MAX_LAYER_NAME - 4:  # room for a ".001"
            raise ValueError(f"layer names are at most {_MAX_LAYER_NAME - 4} bytes, not {name!r}")
        taken = {entry["name"] for entry in self._state["layers"]}
        unique, number = name, 0
        while unique in taken:
            number += 1
            unique = f"{name}.{number:03d}"
        layer.update(name=unique, blend=blend, opacity=opacity, enabled=True,
                     mask=None if mask is None else _mask_dict(mask))
        validated = self._validate(layer)
        state = copy.deepcopy(self._state)
        count = len(state["layers"])
        if index is None:
            index = count
        elif not -count - 1 <= index <= count:
            raise IndexError(f"index {index} is out of range for {count} layers")
        state["layers"].insert(index if index >= 0 else count + 1 + index, validated)
        self._commit(state)
        return unique

    def _validate(self, layer: dict[str, Any]) -> dict[str, Any]:
        """A checked, normalized copy of a layer; resources it needs (images) are loaded."""
        kind = layer["kind"]
        if layer["blend"] not in BLENDS:
            raise ValueError(f"unknown blend {layer['blend']!r}{suggest(str(layer['blend']), BLENDS)}; "
                             f"blends: {', '.join(BLENDS)}")
        opacity = _float(layer["opacity"], "opacity")
        if not 0.0 <= opacity <= 1.0:
            raise ValueError(f"opacity must be between 0 and 1, not {opacity}")
        enabled = layer.get("enabled", True)
        if not isinstance(enabled, bool):
            raise TypeError(f"enabled must be True or False, not {enabled!r}")
        out: dict[str, Any] = {"name": layer["name"], "kind": kind, "blend": layer["blend"], "opacity": opacity,
                               "enabled": enabled, "mask": layer.get("mask")}
        if out["mask"] is not None:
            out["mask"] = _mask_dict(Mask.from_dict(out["mask"]))
            if out["mask"]["kind"] == "IMAGE":
                out["mask"]["source"] = _image_source(out["mask"]["source"])
        if kind == "FILL":
            values = layer["values"]
            if not values:
                raise ValueError("a fill layer needs at least one channel value")
            out["values"] = {ch: _value(self._own(ch), v, f"{ch} value") for ch, v in values.items()}
        elif kind == "IMAGE":
            out.update(self._validate_image(layer))
        elif kind == "PROCEDURAL":
            out.update(self._validate_procedural(layer))
        elif kind == "GRADIENT":
            out.update(self._validate_gradient(layer))
        else:  # PAINT
            channels = [self._own(ch) for ch in layer["channels"]]
            if not channels or len(set(channels)) != len(channels):
                raise ValueError(f"a paint layer needs distinct channels, not {channels}")
            # Image names are filled in on commit (``_claim_paint``).
            images = {ch: str(n) for ch, n in dict(layer.get("images") or {}).items() if ch in channels}
            out.update(size=layer["size"], channels=channels, images=images)
        return out

    def _own(self, channel: str) -> str:
        _check_channel(channel)
        if channel not in self._state["channels"]:
            raise ValueError(f"channel {channel!r} is not in this stack; its channels: "
                             f"{', '.join(self._state['channels'])}")
        return channel

    def _validate_image(self, layer: Mapping[str, Any]) -> dict[str, Any]:
        mapping: dict[str, str] = {}
        for channel, component in dict(layer["channels"]).items():
            kind = CHANNELS[self._own(channel)][0]
            allowed = ("RGB",) if kind in ("COLOR", "NORMAL") else _COMPONENTS
            if component not in allowed:
                raise ValueError(f"{channel} takes {' or '.join(allowed)} from an image, not {component!r}")
            mapping[channel] = component
        if not mapping:
            raise ValueError("an image layer needs at least one channel")
        colour = [c for c in mapping if CHANNELS[c][0] == "COLOR"]
        data = [c for c, comp in mapping.items() if CHANNELS[c][0] != "COLOR" and comp != "A"]
        if colour and data:
            raise ValueError(f"one image cannot feed colour ({', '.join(colour)}) and data channels "
                             f"({', '.join(data)}) from its RGB: load the data from a separate image")
        if layer["projection"] not in ("UV", "BOX"):
            raise ValueError(f"projection must be 'UV' or 'BOX', not {layer['projection']!r}")
        scale = _float(layer["scale"], "scale")
        if scale <= 0.0:
            raise ValueError(f"scale must be positive, not {scale}")
        source = _image_source(str(layer["path"]))
        _ = _image(source, data=not colour)  # readable now, not at compile time
        return {"path": source, "channels": mapping, "projection": layer["projection"], "scale": scale}

    def _validate_procedural(self, layer: Mapping[str, Any]) -> dict[str, Any]:
        kind = layer["procedural"]
        if kind not in PROCEDURALS:
            raise ValueError(f"unknown procedural {kind!r}{suggest(str(kind), PROCEDURALS)}; "
                             f"kinds: {', '.join(PROCEDURALS)}")
        values: dict[str, Any] = {}
        for channel, value in dict(layer["channels"]).items():
            if CHANNELS[self._own(channel)][0] == "NORMAL":
                raise ValueError("procedural layers cannot feed the normal channel")
            ranged = (isinstance(value, Sequence) and not isinstance(value, str) and len(value) == 2
                      and (CHANNELS[channel][0] == "FLOAT" or isinstance(value[0], Sequence)))
            if ranged:
                values[channel] = {"range": [_value(channel, v, f"{channel} range") for v in value]}
            else:
                values[channel] = {"value": _value(channel, value, f"{channel} value")}
        if not values:
            raise ValueError("a procedural layer needs at least one channel")
        _check_params(PROCEDURALS[kind][0], dict(layer["params"]))
        return {"procedural": kind, "params": _json_params(dict(layer["params"])), "channels": values}

    def _validate_gradient(self, layer: Mapping[str, Any]) -> dict[str, Any]:
        if layer["space"] not in ("OBJECT", "UV"):
            raise ValueError(f"space must be 'OBJECT' or 'UV', not {layer['space']!r}")
        axes = ("X", "Y", "Z") if layer["space"] == "OBJECT" else ("X", "Y")
        if layer["axis"] not in axes:
            raise ValueError(f"axis must be one of {', '.join(axes)} in {layer['space']} space, not {layer['axis']!r}")
        channels = [self._own(ch) for ch in layer["channels"]]
        if not channels or any(CHANNELS[ch][0] == "NORMAL" for ch in channels):
            raise ValueError(f"a gradient needs COLOR or FLOAT channels, not {channels}")
        stops: list[tuple[float, list[float]]] = sorted(
            ((_float(pos, "stop position"), _color(color, "stop colour")) for pos, color in layer["stops"]),
            key=lambda stop: stop[0])
        if not 1 <= len(stops) <= 32 or not all(0.0 <= pos <= 1.0 for pos, _color_ in stops):
            raise ValueError("a gradient needs 1 to 32 stops at positions from 0 to 1")
        return {"axis": layer["axis"], "space": layer["space"], "channels": channels,
                "stops": [[pos, color] for pos, color in stops]}

    def _commit(self, state: dict[str, Any], *, fresh: bool = False) -> None:
        """
        Store and compile ``state``, then sweep away what the stack no longer uses. If compiling
        fails, the previous stack stays (``fresh``: the material had none, and is left with none).
        """
        previous = self._state
        self._state = state
        created: list[bpy.types.Image] = []
        try:
            source_owner = _identify(self._material, state)
            _claim_paint(self._material, state, created, source_owner)
            _compile(self)
        except BaseException:
            for image in created:
                bpy.data.images.remove(image)
            self._state = previous
            if fresh or state["id"] != previous["id"]:
                # A new id (a fresh stack, or a copy's first commit): what it made goes, and the
                # previous stack is not recompiled, as its datablocks may be the original's.
                _remove_all_owned(state["id"])
                if fresh:
                    if _STATE in self._material:
                        del self._material[_STATE]
                else:
                    self._material[_STATE] = json.dumps(previous)
            else:
                self._material[_STATE] = json.dumps(previous)
                with contextlib.suppress(Exception):  # e.g. a mask image removed since: the first error says
                    _compile(self)
            raise
        _sweep(state)


# ---------------------------------------------------------------------------------------------
# Helpers


def _check_material(material: object) -> None:
    if not isinstance(material, bpy.types.Material):
        raise TypeError(f"expected a material, not {type(material).__name__}")


def _check_channel(name: str) -> None:
    if name not in CHANNELS:
        raise ValueError(f"unknown channel {name!r}{suggest(str(name), CHANNELS)}; channels: {', '.join(CHANNELS)}")


def _mask_dict(mask: object) -> dict[str, Any]:
    if not isinstance(mask, Mask):
        raise TypeError(f"mask must be a Mask or None, not {type(mask).__name__}")
    if mask.kind == "PROCEDURAL":
        _check_params(PROCEDURALS[mask.source][0], mask.params)
    return {**mask.to_dict(), "params": _json_params(mask.params)}


def _json_params(params: Mapping[str, Any]) -> dict[str, Any]:
    try:
        return json.loads(json.dumps(dict(params)))
    except (TypeError, ValueError) as ex:
        raise ValueError(f"params must be plain numbers, strings and lists: {ex}") from ex


def _check_params(node_type: str, params: Mapping[str, Any]) -> None:
    """Fail now, with the valid names, rather than at compile time."""
    tree = bpy.data.node_groups.new("AGT_check", 'ShaderNodeTree')
    assert tree is not None
    try:
        build_node_tree(tree, {"nodes": {"tex": {"type": node_type, **_split_params(node_type, params)}}})
    except SchemaError as ex:
        raise ValueError(str(ex)) from ex
    finally:
        bpy.data.node_groups.remove(tree)


def _split_params(node_type: str, params: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """Node properties (lower-case RNA names) apart from input values (socket names)."""
    cls = getattr(bpy.types, node_type, None)
    names = set() if cls is None else set(cls.bl_rna.properties.keys())
    props = {k: v for k, v in params.items() if k in names}
    return {"props": props, "inputs": {k: v for k, v in params.items() if k not in props}}


def _is_data(image: bpy.types.Image) -> bool:
    settings = image.colorspace_settings
    return settings is not None and bool(settings.is_data)


def _has_alpha(image: bpy.types.Image) -> bool:
    """Whether the image has an alpha channel (``depth`` is bits per pixel, x 4 for float)."""
    return image.depth // (4 if image.is_float else 1) == 32


def _image(source: str, *, data: bool) -> bpy.types.Image:
    """
    The image ``source`` names, to read as data (Non-Color) or as colour, its channels as stored:
    its alpha is a channel of its own, never multiplied into its colour. A file path gets an image
    of its own per use (an already loaded one of that file and use, its alpha channel packed, or a
    new one), so a colour and a data read of one file never change each other's colour space; an
    image's name is used as it is, if its colour space and alpha mode suit.
    """
    path = Path(bpy.path.abspath(source)).resolve()
    for image in bpy.data.images:
        if (image.source == 'FILE' and image.filepath and _is_data(image) == data
                and image.alpha_mode == 'CHANNEL_PACKED'
                and Path(bpy.path.abspath(image.filepath, library=image.library)).resolve() == path):
            return image
    if path.is_file():
        try:
            image = bpy.data.images.load(str(path), check_existing=False)
        except RuntimeError as ex:
            raise ValueError(f"cannot load image {str(path)!r}: {ex}") from ex
        image.alpha_mode = 'CHANNEL_PACKED'
        if data:
            settings = image.colorspace_settings
            assert settings is not None
            settings.name = 'Non-Color'  # pyright: ignore[reportAttributeAccessIssue]
        return image
    image = bpy.data.images.get(source)
    if image is None:
        raise ValueError(f"no file at {str(path)!r} and no image named {source!r}")
    if data and not _is_data(image) and not image.is_float:
        space = getattr(image.colorspace_settings, "name", "?")
        raise ValueError(f"image {source!r} is read as data but its colour space is {space}: set it to Non-Color, "
                         "or give the file's path")
    # Blender multiplies a colour image's colour by its alpha (straight alpha) or divides it out
    # (premultiplied alpha, where the alpha is read too), unless the alpha is packed data.
    if not _is_data(image) and image.alpha_mode in ('STRAIGHT', 'PREMUL') and _has_alpha(image):
        raise ValueError(f"image {source!r} has alpha that Blender would apply to its colour ({image.alpha_mode} "
                         "alpha): set its alpha mode to Channel Packed, or give the file's path")
    return image


def _owned[T: bpy.types.ID](block: T | None, owner: str) -> TypeGuard[T]:
    return block is not None and block.get(_OWNER) == owner


def _slot(layer: str, channel: str) -> str:
    return f"{layer}\n{channel}"


def _remove_all_owned(owner: str) -> None:
    """Remove every node group and image ``owner`` made."""
    for group in [g for g in bpy.data.node_groups if g.get(_OWNER) == owner]:
        bpy.data.node_groups.remove(group)
    for image in [i for i in bpy.data.images if i.get(_OWNER) == owner]:
        bpy.data.images.remove(image)


def _sweep(state: Mapping[str, Any]) -> None:
    """
    Remove the stack's node groups it no longer uses, and its paint images of layers that neither
    it nor a copy of its material (one not compiled since, so still under its id) has, unless
    something else uses them. A later commit takes those once they are free.
    """
    owner = state["id"]
    groups = set(state["groups"].values())
    for group in [g for g in bpy.data.node_groups if g.get(_OWNER) == owner and g.name not in groups and g.users == 0]:
        bpy.data.node_groups.remove(group)
    slots = _paint_slots(state)
    for material in bpy.data.materials:
        raw = material.get(_STATE)
        if isinstance(raw, str) and owner in raw:  # cheap test first; a copy's stack carries the id
            with contextlib.suppress(ValueError, TypeError, KeyError, AttributeError):
                other = json.loads(raw)
                if other["id"] == owner:
                    slots |= _paint_slots(other)
    for image in [i for i in bpy.data.images
                  if i.get(_OWNER) == owner and i.get(_SLOT) not in slots and i.users == int(i.use_fake_user)]:
        bpy.data.images.remove(image)


def _paint_slots(state: Mapping[str, Any]) -> set[str]:
    return {_slot(layer["name"], ch) for layer in state["layers"] if layer["kind"] == "PAINT" for ch in layer["channels"]}


def _image_source(source: str) -> str:
    """An image source as stored: a file's absolute path (so the stack survives Save As), or an
    image's name."""
    if source.startswith("//") and not bpy.data.filepath:
        raise ValueError(f"{source!r} is relative to the .blend file, which is not saved: give an absolute path")
    path = Path(bpy.path.abspath(source))
    return str(path.resolve()) if path.is_file() else source


def _id_name(material: str, suffix: str) -> str:
    """``AGT_<material>_<suffix>``, with the material's name cut and hashed to fit an ID name."""
    name = f"AGT_{material}_{suffix}"
    if len(name.encode()) <= _MAX_NAME - 4:  # room for a ".001"
        return name
    digest = hashlib.sha1(material.encode()).hexdigest()[:8]
    room = _MAX_NAME - 4 - len(f"AGT__{digest}_{suffix}".encode())
    head = material.encode()[:max(room, 0)].decode(errors="ignore")
    return f"AGT_{head}_{digest}_{suffix}"


def _stack_id(material: bpy.types.Material) -> str | None:
    raw = material.get(_STATE)
    if not isinstance(raw, str):
        return None
    try:
        state = json.loads(raw)
    except json.JSONDecodeError:
        return None
    return state.get("id") if isinstance(state, dict) else None


def _is_copy(material: bpy.types.Material, state: Mapping[str, Any]) -> bool:
    """Whether another material carries this stack's id and this one is the copy (its name is not
    the one the stack was stored under)."""
    return state.get("material") != material.name and any(
        other != material and _stack_id(other) == state["id"] for other in bpy.data.materials)


def _identify(material: bpy.types.Material, state: dict[str, Any]) -> str:
    """Give a copied material's stack an id of its own, so it makes its own groups and images.
    Returns the id it had (whose paint images a copy's are copied from)."""
    old = str(state["id"])
    if _is_copy(material, state):
        state["id"] = uuid.uuid4().hex
    state["material"] = material.name
    return old


def _claim_paint(material: bpy.types.Material, state: dict[str, Any], created: list[bpy.types.Image],
                 source_owner: str) -> None:
    """
    Give every paint layer channel an image of the stack's own, found by its tags (it may have
    been renamed), else a new one: a copy of the pixels of ``source_owner``'s (the original of a
    copied material), or transparent. New images are added to ``created`` as they are made.
    """
    owner = state["id"]
    mine: dict[str, bpy.types.Image] = {}
    sources: dict[str, bpy.types.Image] = {}
    for image in bpy.data.images:
        slot = image.get(_SLOT)
        if isinstance(slot, str):
            if image.get(_OWNER) == owner:
                _ = mine.setdefault(slot, image)
            elif image.get(_OWNER) == source_owner:
                _ = sources.setdefault(slot, image)
    for layer in state["layers"]:
        if layer["kind"] != "PAINT":
            continue
        size = int(layer["size"])
        for channel in layer["channels"]:
            slot = _slot(layer["name"], channel)
            current = bpy.data.images.get(layer["images"].get(channel, ""))
            if _owned(current, owner) and current.get(_SLOT) == slot:
                continue
            if slot in mine:  # renamed
                layer["images"][channel] = mine[slot].name
                continue
            source = sources.get(slot)  # by its tags: a name may now be another image's
            image = bpy.data.images.new(_id_name(material.name, f"{layer['name']}_{channel}"), size, size,
                                        alpha=True, float_buffer=True)
            created.append(image)
            image[_OWNER], image[_SLOT] = owner, slot
            image.use_fake_user = True  # often the only copy of the painting
            if source is not None and _image_size(source) == (size, size):
                pixels = np.zeros(size * size * 4, dtype=np.float32)
                source.pixels.foreach_get(pixels)
                image.pixels.foreach_set(pixels)  # pyright: ignore[reportArgumentType] (takes any buffer; a list would cost GBs)
            else:
                # Transparent: unpainted texels leave the layers below. (Missing from the Image stub.)
                setattr(image, "generated_color", (0.0, 0.0, 0.0, 0.0))  # noqa: B010
            layer["images"][channel] = image.name


def _image_size(image: bpy.types.Image) -> tuple[int, int]:
    size = np.zeros(2, dtype=np.int32)
    image.size.foreach_get(size)
    return int(size[0]), int(size[1])


def _mask_source(mask: Mask) -> bpy.types.Image | None:
    if mask.kind == "IMAGE":
        return _image(mask.source, data=True)
    if mask.kind == "MESH_MAP":
        image = bpy.data.images.get(mask.source)
        if image is None or "agent_mesh_map" not in image:
            maps = [i.name for i in bpy.data.images if "agent_mesh_map" in i]
            raise ValueError(f"no mesh map image {mask.source!r}{suggest(mask.source, maps)}; mesh maps: {maps}")
        return image
    return None


# ---------------------------------------------------------------------------------------------
# Compiling


_SOCKET_TYPES = {"COLOR": "NodeSocketColor", "FLOAT": "NodeSocketFloat", "NORMAL": "NodeSocketVector"}


class _Graph:
    """A node-tree spec under construction, for ``schema.build_node_tree``."""

    def __init__(self) -> None:
        self.nodes: dict[str, dict[str, Any]] = {}
        self.links: list[list[str]] = []
        self.ramps: dict[str, list[list[Any]]] = {}

    def add(self, key: str, node_type: str, x: float, y: float, **spec: Any) -> str:
        self.nodes[key] = {"type": node_type, "location": [x, y], **spec}
        return key

    def link(self, source: str, target: str) -> None:
        self.links.append([source, target])

    def build(self, tree: bpy.types.NodeTree | bpy.types.Material) -> dict[str, bpy.types.Node]:
        nodes = build_node_tree(tree, {"nodes": self.nodes, "links": self.links})
        for key, stops in self.ramps.items():
            node = nodes[key]
            assert isinstance(node, bpy.types.ShaderNodeValToRGB)
            ramp = node.color_ramp
            assert ramp is not None
            elements = ramp.elements
            while len(elements) > len(stops):
                elements.remove(elements[-1])
            while len(elements) < len(stops):
                _ = elements.new(1.0)
            # Set positions in order, each before the next, so elements do not re-sort underneath.
            for element, (pos, color) in zip(elements, stops, strict=True):
                element.position = pos
                element.color = color
        return nodes


def _coordinates(g: _Graph, key: str, uv_map: str, space: str, x: float, y: float, scale: float = 1.0) -> str:
    """A texture-coordinate socket: the UV map, object or generated coordinates, scaled."""
    if space == "UV":
        source = g.add(f"{key}_uv", "ShaderNodeUVMap", x, y, props={"uv_map": uv_map}) + ".UV"
    else:
        source = g.add(f"{key}_co", "ShaderNodeTexCoord", x, y) + (".Object" if space == "OBJECT" else ".Generated")
    if scale == 1.0:
        return source
    g.add(f"{key}_scale", "ShaderNodeVectorMath", x + 120, y, props={"operation": 'SCALE'}, inputs={"Scale": scale})
    g.link(source, f"{key}_scale.Vector")
    return f"{key}_scale.Vector"


def _component(g: _Graph, key: str, color: str, alpha: str | None, component: str, x: float, y: float) -> str:
    if component == "RGB":
        return color
    if component == "A":
        if alpha is None:
            raise ValueError(f"{key}: this source has no alpha")
        return alpha
    g.add(f"{key}_split", "ShaderNodeSeparateColor", x, y)
    g.link(color, f"{key}_split.Color")
    return f"{key}_split." + {"R": "Red", "G": "Green", "B": "Blue"}[component]


def _procedural(g: _Graph, key: str, kind: str, params: Mapping[str, Any], x: float, y: float) -> str:
    node_type, output = PROCEDURALS[kind]
    co = _coordinates(g, key, "", "GENERATED" if kind == "GRADIENT" else "OBJECT", x - 400, y)
    g.add(key, node_type, x - 200, y, **_split_params(node_type, params))
    g.link(co, f"{key}.Vector")
    return f"{key}.{output}"


def _mask_factor(g: _Graph, key: str, stack: LayerStack, mask: Mask, x: float, y: float) -> str:
    if mask.kind == "PROCEDURAL":
        value = _procedural(g, key, mask.source, mask.params, x, y)
    elif mask.kind == "VERTEX_COLOR":
        g.add(key, "ShaderNodeVertexColor", x - 200, y, props={"layer_name": mask.source})
        value = _component(g, key, f"{key}.Color", f"{key}.Alpha", mask.channel, x - 100, y)
    else:
        image = _mask_source(mask)
        assert image is not None
        info = image.get("agent_mesh_map")
        uv_map = str(info["uv_map"]) if mask.kind == "MESH_MAP" and info is not None else stack.uv_map
        g.add(f"{key}_uv", "ShaderNodeUVMap", x - 400, y, props={"uv_map": uv_map})
        g.add(key, "ShaderNodeTexImage", x - 200, y, props={"image": image})
        g.link(f"{key}_uv.UV", f"{key}.Vector")
        value = _component(g, key, f"{key}.Color", f"{key}.Alpha", mask.channel, x - 100, y)
    low, high = mask.levels
    to_min, to_max = (1.0, 0.0) if mask.invert else (0.0, 1.0)
    g.add(f"{key}_levels", "ShaderNodeMapRange", x, y, props={"clamp": True},
          inputs={"From Min": low, "From Max": high, "To Min": to_min, "To Max": to_max})
    g.link(value, f"{key}_levels.Value")
    return f"{key}_levels.Result"


def _multiply(g: _Graph, key: str, a: str | None, b: str | None, x: float, y: float) -> str | None:
    if a is None or b is None:
        return a if b is None else b
    g.add(key, "ShaderNodeMath", x, y, props={"operation": 'MULTIPLY'})
    g.link(a, f"{key}.Value")
    g.link(b, f"{key}.Value_001")
    return f"{key}.Value"


def _scaled(g: _Graph, key: str, factor: str, opacity: float, x: float, y: float) -> str:
    """``factor`` x ``opacity`` (the factor itself at full opacity)."""
    if opacity == 1.0:
        return factor
    g.add(key, "ShaderNodeMath", x, y, props={"operation": 'MULTIPLY'}, inputs={"Value_001": opacity})
    g.link(factor, f"{key}.Value")
    return f"{key}.Value"


def _grey(value: object) -> list[float]:
    return [float(value), float(value), float(value), 1.0]  # pyright: ignore[reportArgumentType]


def _layer_source(g: _Graph, key: str, stack: LayerStack, layer: Mapping[str, Any], channel: str,
                  x: float, y: float) -> tuple[str | list[float], str | None]:
    """The layer's value for the channel (a socket, or a constant colour) and its own factor."""
    kind = CHANNELS[channel][0]
    if layer["kind"] == "FILL":
        value = layer["values"][channel]
        if kind == "NORMAL":
            return [v * 0.5 + 0.5 for v in value] + [1.0], None
        return (value if kind == "COLOR" else _grey(value)), None
    if layer["kind"] == "IMAGE":
        image = _image(layer["path"], data=not any(CHANNELS[c][0] == "COLOR" for c in layer["channels"]))
        projection = "UV" if layer["projection"] == "UV" else "OBJECT"
        co = _coordinates(g, key, stack.uv_map, projection, x - 600, y, layer["scale"])
        props: dict[str, Any] = {"image": image}
        if layer["projection"] == "BOX":
            props.update(projection='BOX', projection_blend=0.2)
        g.add(key, "ShaderNodeTexImage", x - 300, y, props=props)
        g.link(co, f"{key}.Vector")
        return _component(g, key, f"{key}.Color", f"{key}.Alpha", layer["channels"][channel], x - 150, y), None
    if layer["kind"] == "PROCEDURAL":
        fac = _procedural(g, key, layer["procedural"], layer["params"], x - 200, y)
        entry = layer["channels"][channel]
        if "value" in entry:
            value = entry["value"]
            return (value if kind == "COLOR" else _grey(value)), fac
        low, high = (v if kind == "COLOR" else _grey(v) for v in entry["range"])
        g.add(f"{key}_range", "ShaderNodeMix", x - 100, y, props={"data_type": 'RGBA'}, inputs={"A": low, "B": high})
        g.link(fac, f"{key}_range.Factor")
        return f"{key}_range.Result", None
    if layer["kind"] == "GRADIENT":
        co = _coordinates(g, key, stack.uv_map, "GENERATED" if layer["space"] == "OBJECT" else "UV", x - 500, y)
        g.add(f"{key}_axis", "ShaderNodeSeparateXYZ", x - 350, y)
        g.link(co, f"{key}_axis.Vector")
        g.add(key, "ShaderNodeValToRGB", x - 250, y)
        g.ramps[key] = layer["stops"]
        g.link(f"{key}_axis.{layer['axis']}", f"{key}.Fac")
        if kind == "COLOR":
            return f"{key}.Color", None
        return _component(g, key, f"{key}.Color", None, "R", x - 100, y), None
    # PAINT
    image = bpy.data.images[layer["images"][channel]]  # claimed on commit
    co = _coordinates(g, key, stack.uv_map, "UV", x - 500, y)
    g.add(key, "ShaderNodeTexImage", x - 300, y, props={"image": image})
    g.link(co, f"{key}.Vector")
    value = f"{key}.Color" if kind != "FLOAT" else _component(g, key, f"{key}.Color", None, "R", x - 150, y)
    return value, f"{key}.Alpha"


def _touches(layer: Mapping[str, Any], channel: str) -> bool:
    if not layer["enabled"]:
        return False
    if layer["kind"] == "FILL":
        return channel in layer["values"]
    return channel in layer["channels"]


def _channel_group(stack: LayerStack, channel: str) -> bpy.types.NodeTree:
    owner = stack._state["id"]  # pyright: ignore[reportPrivateUsage]
    name = _id_name(stack.material.name, channel)
    stored = stack._state["groups"].get(channel)  # pyright: ignore[reportPrivateUsage]
    group: bpy.types.NodeTree | None = None
    for candidate in (stored, name):
        found = bpy.data.node_groups.get(candidate) if candidate else None
        if found is not None and found.bl_idname == 'ShaderNodeTree' and _owned(found, owner):
            group = found
            break
    if group is None:
        group = bpy.data.node_groups.new(name, 'ShaderNodeTree')
        assert group is not None
        group[_OWNER] = owner
    elif group.name != name and bpy.data.node_groups.get(name) is None:
        group.name = name  # follow a rename of the material
    interface = group.interface
    assert interface is not None
    interface.clear()
    # socket_type takes any socket idname; the stub lists only 'DEFAULT'.
    _ = interface.new_socket("Value", in_out='OUTPUT',
                             socket_type=_SOCKET_TYPES[CHANNELS[channel][0]])  # pyright: ignore[reportArgumentType]

    kind, default = CHANNELS[channel]
    g = _Graph()
    if kind == "NORMAL":
        current = g.add("base", "ShaderNodeCombineXYZ", 0, 0, inputs={"Z": 1.0}) + ".Vector"
    else:
        rgba = default if kind == "COLOR" else _grey(default)
        current = g.add("base", "ShaderNodeCombineColor", 0, 0,
                        inputs={"Red": rgba[0], "Green": rgba[1], "Blue": rgba[2]}) + ".Color"  # pyright: ignore[reportIndexIssue]
    x = 0.0
    for i, layer in enumerate(stack.layers()):
        if not _touches(layer, channel):
            continue
        x += 900.0
        key = f"l{i}"
        y = 0.0
        value, own = _layer_source(g, key, stack, layer, channel, x, y - 300)
        mask = None if layer["mask"] is None else _mask_factor(g, f"{key}_mask", stack, Mask.from_dict(layer["mask"]),
                                                                  x, y - 600)
        factor = _multiply(g, f"{key}_fac", own, mask, x + 100, y - 450)
        if kind == "NORMAL":
            current = _normal_blend(g, key, current, value, factor, layer["opacity"], x + 200, y)
            continue
        g.add(f"{key}_mix", "ShaderNodeMix", x + 300, y,
              props={"data_type": 'RGBA', "blend_type": layer["blend"], "clamp_result": False},
              inputs={"Factor": layer["opacity"], **({"B": value} if isinstance(value, list) else {})})
        if factor is not None:
            g.link(_scaled(g, f"{key}_opacity", factor, layer["opacity"], x + 200, y - 450), f"{key}_mix.Factor")
        g.link(current, f"{key}_mix.A")
        if isinstance(value, str):
            g.link(value, f"{key}_mix.B")
        current = f"{key}_mix.Result"
    if kind == "NORMAL":
        g.add("encode", "ShaderNodeVectorMath", x + 900, 0, props={"operation": 'MULTIPLY_ADD'},
              inputs={"Vector_001": [0.5, 0.5, 0.5], "Vector_002": [0.5, 0.5, 0.5]})
        g.link(current, "encode.Vector")
        current = "encode.Vector"
    g.add("out", "NodeGroupOutput", x + 1100, 0)
    g.link(current, "out.Value")
    g.build(group)
    return group


def _normal_blend(g: _Graph, key: str, current: str, value: str | list[float], factor: str | None,
                  opacity: float, x: float, y: float) -> str:
    """Whiteout-combine a layer's normal (0..1 encoded) onto ``current`` (-1..1), by the factor."""
    g.add(f"{key}_decode", "ShaderNodeVectorMath", x, y - 200, props={"operation": 'MULTIPLY_ADD'},
          inputs={"Vector_001": [2.0, 2.0, 2.0], "Vector_002": [-1.0, -1.0, -1.0],
                  **({"Vector": value[:3]} if isinstance(value, list) else {})})
    if isinstance(value, str):
        g.link(value, f"{key}_decode.Vector")
    g.add(f"{key}_a", "ShaderNodeSeparateXYZ", x + 150, y)
    g.add(f"{key}_b", "ShaderNodeSeparateXYZ", x + 150, y - 200)
    g.link(current, f"{key}_a.Vector")
    g.link(f"{key}_decode.Vector", f"{key}_b.Vector")
    for axis, operation in (("X", 'ADD'), ("Y", 'ADD'), ("Z", 'MULTIPLY')):
        g.add(f"{key}_{axis}", "ShaderNodeMath", x + 300, y - {"X": 0, "Y": 150, "Z": 300}[axis],
              props={"operation": operation})
        g.link(f"{key}_a.{axis}", f"{key}_{axis}.Value")
        g.link(f"{key}_b.{axis}", f"{key}_{axis}.Value_001")
    g.add(f"{key}_join", "ShaderNodeCombineXYZ", x + 450, y)
    for axis in "XYZ":
        g.link(f"{key}_{axis}.Value", f"{key}_join.{axis}")
    g.add(f"{key}_mix", "ShaderNodeMix", x + 600, y, props={"data_type": 'VECTOR'}, inputs={"Factor": opacity})
    g.link(current, f"{key}_mix.A")
    g.link(f"{key}_join.Vector", f"{key}_mix.B")
    if factor is not None:
        g.link(_scaled(g, f"{key}_opacity", factor, opacity, x + 450, y - 450), f"{key}_mix.Factor")
    g.add(f"{key}_unit", "ShaderNodeVectorMath", x + 750, y, props={"operation": 'NORMALIZE'})
    g.link(f"{key}_mix.Result", f"{key}_unit.Vector")
    return f"{key}_unit.Vector"


def _compile(stack: LayerStack) -> None:
    material = stack.material
    groups = {channel: _channel_group(stack, channel) for channel in stack.channels}
    stack._state["groups"] = {channel: group.name for channel, group in groups.items()}  # pyright: ignore[reportPrivateUsage]
    material[_STATE] = json.dumps(stack._state)  # pyright: ignore[reportPrivateUsage]

    g = _Graph()
    g.add("Material Output", "ShaderNodeOutputMaterial", 600, 0)
    g.add("Principled BSDF", "ShaderNodeBsdfPrincipled", 200, 0,
          inputs={"Emission Strength": 1.0} if "emission" in groups else {})
    g.link("Principled BSDF.BSDF", "Material Output.Surface")
    for i, (channel, group) in enumerate(groups.items()):
        key = f"AGT_{channel}"
        g.add(key, "ShaderNodeGroup", -400, -i * 160, props={"node_tree": group})
        if channel in PBR_INPUTS:
            g.link(f"{key}.Value", f"Principled BSDF.{PBR_INPUTS[channel]}")
        elif channel not in ("normal", "height"):
            g.add(f"AOV {channel}", "ShaderNodeOutputAOV", 200, -700 - i * 120, props={"aov_name": channel})
            g.link(f"{key}.Value", f"AOV {channel}.Value")
    normal = None
    if "normal" in groups:
        g.add("Normal Map", "ShaderNodeNormalMap", -150, -500, props={"space": 'TANGENT', "uv_map": stack.uv_map})
        g.link("AGT_normal.Value", "Normal Map.Color")
        normal = "Normal Map.Normal"
    if "height" in groups:
        g.add("Bump", "ShaderNodeBump", 0, -600, inputs={"Distance": stack._state["bump_distance"]})  # pyright: ignore[reportPrivateUsage]
        g.link("AGT_height.Value", "Bump.Height")
        if normal is not None:
            g.link(normal, "Bump.Normal")
        normal = "Bump.Normal"
    if normal is not None:
        g.link(normal, "Principled BSDF.Normal")
    g.build(material)

