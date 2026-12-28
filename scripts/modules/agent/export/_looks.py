# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# The bpy stubs leave sockets' values and links untyped.
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Materials as an engine's plain surface takes them: a colour, how rough, how metallic, what it gives off, how much shows
through it, and the images that feed those. Cut-out leaves stay cut out, and a toon material gives its colour or picture,
to be lit like the rest. What only Blender's nodes can draw (noise, ramps, mixes) comes out as the picture under it, else
as the colour the material shows in the viewport, and is named in ``approximate``.
"""

from __future__ import annotations

import hashlib
from collections.abc import Container
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, cast

import bpy

from ._surface import Fed, Mixed, Numbers, Surface, Value, feeds, principled, read

__all__ = ("PLAIN", "Look", "Picture", "is_volume", "laid", "look", "stamp")

#: The viewport colour of a material nobody gave one.
_UNSET = (0.8, 0.8, 0.8)
#: Image files Unreal imports as they are.
_SUFFIXES = (".png", ".jpg", ".jpeg", ".tga", ".bmp", ".exr", ".hdr", ".psd")
_CHANNELS = ("Red", "Green", "Blue")
#: Nodes that only shift the colours of what goes in as Color.
_TINTS = ("ShaderNodeHueSaturation", "ShaderNodeGamma", "ShaderNodeBrightContrast", "ShaderNodeRGBCurve")
#: Marks of materials drawn in flat colours, that no light of theirs is meant by: ``agent.toon``'s, and what lies over them.
_DRAWN = ("agent_toon_material", "agent_overlay")
#: Whose UV map is the material's, where its pictures are laid by several: an engine's plain surface has one.
_FIRST = ("color", "opacity", "emission", "normal", "roughness", "metallic")


@dataclass
class Picture:
    """An image feeding a surface."""

    image: bpy.types.Image
    #: The channel read, 0 to 3; None: its colour.
    channel: int | None = None
    #: How often it repeats over the UV map.
    repeats: tuple[float, float] = (1.0, 1.0)
    #: The UV map it is laid by; "": the mesh's active one.
    uv_map: str = ""

    @property
    def srgb(self) -> bool:
        """Whether its values are colours to be made linear."""
        settings: Any = self.image.colorspace_settings
        return settings is not None and not settings.is_data and not self.image.is_float

    def contents(self, folder: Path, takes: Container[str] = _SUFFIXES) -> tuple[bytes, str]:
        """The image as a file an engine reads: its bytes and suffix. One that is painted on and not saved, or
        that no file holds, or in a format the engine does not take (``takes``: those it does, by default Unreal's),
        is written to ``folder`` as a PNG or EXR first."""
        image = self.image
        path = Path(bpy.path.abspath(image.filepath, library=image.library)) if image.filepath else None
        suffix = path.suffix.lower() if path is not None else ""
        if not image.is_dirty and suffix in takes:
            if image.packed_file is not None:
                return bytes(image.packed_file.data), suffix
            if path is not None and path.is_file():
                return path.read_bytes(), suffix
        if not image.has_data and not len(image.pixels):
            raise ValueError(f"image {image.name!r} has no pixels (is its file missing?)")
        copy = cast(bpy.types.Image, image.copy())
        try:
            copy.file_format = 'OPEN_EXR' if image.is_float else 'PNG'
            suffix = ".exr" if image.is_float else ".png"
            target = folder / f"picture{suffix}"
            copy.save(filepath=str(target), save_copy=True)
            return target.read_bytes(), suffix
        finally:
            bpy.data.images.remove(copy)


@dataclass
class Look:
    """A material as a plain surface (linear colours)."""

    color: tuple[float, float, float] = _UNSET
    roughness: float = 0.5
    metallic: float = 0.0
    emission: tuple[float, float, float] = (0.0, 0.0, 0.0)
    opacity: float = 1.0
    #: Whether faces are left out seen from behind.
    culled: bool = False
    #: ``OPAQUE``, ``MASKED`` (cut out by its opacity) or ``TRANSLUCENT``.
    blend: str = "OPAQUE"
    #: ``color``, ``normal``, ``roughness``, ``metallic``, ``emission`` and ``opacity``: the image feeding each.
    pictures: dict[str, Picture] = field(default_factory=dict[str, Picture])
    #: The inputs of the material that only Blender can draw as they are.
    approximate: list[str] = field(default_factory=list[str])
    #: What all that was read from; None when only the viewport tells.
    surface: Surface | None = field(default=None, repr=False, compare=False)

    @property
    def uv_map(self) -> str | None:
        """The UV map its pictures are laid by; "": the mesh's active one; None: it has no pictures."""
        first = next((self.pictures[what] for what in _FIRST if what in self.pictures), None)
        return None if first is None else first.uv_map


#: What faces without a material look like.
PLAIN = Look()


def _is_uv(node: Any, output: Any) -> bool:
    return node.bl_idname == "ShaderNodeUVMap" or (node.bl_idname == "ShaderNodeTexCoord" and output.name == "UV")


def _map_of(node: Any) -> str:
    return str(node.uv_map) if node.bl_idname == "ShaderNodeUVMap" else ""


def laid(node: Any) -> tuple[tuple[float, float], str] | None:
    """How often an Image Texture node repeats its image over the mesh's UV map, and which map that is ("": the active
    one); None when it is laid some other way (by position, projected, or by nodes)."""
    if node.projection != 'FLAT':
        return None
    found = feeds(node.inputs["Vector"])
    if found is None or _is_uv(*found):
        return (1.0, 1.0), "" if found is None else _map_of(found[0])
    if found[0].bl_idname != "ShaderNodeMapping" or found[0].vector_type != 'POINT':
        return None
    mapping = found[0]
    before = feeds(mapping.inputs["Vector"])
    if before is None or not _is_uv(*before):
        return None
    if any(mapping.inputs[name].is_linked for name in ("Location", "Rotation", "Scale")):
        return None
    if any(abs(each) > 1e-6 for name in ("Location", "Rotation") for each in mapping.inputs[name].default_value):
        return None
    scale = mapping.inputs["Scale"].default_value
    return (float(scale[0]), float(scale[1])), _map_of(before[0])


def _picture(socket: Any) -> Picture | None:
    """The image feeding ``socket``: straight, through one channel of Separate Color, or through a Normal Map."""
    found = feeds(socket)
    if found is None:
        return None
    node, output = found
    if node.bl_idname == "ShaderNodeTexImage" and node.image is not None and node.image.source in ('FILE', 'GENERATED'):
        lies = laid(node)
        return None if lies is None else Picture(node.image, 3 if output.name == "Alpha" else None, *lies)
    if node.bl_idname == "ShaderNodeSeparateColor" and node.mode == 'RGB' and output.name in _CHANNELS:
        inner = _picture(node.inputs[0])
        if inner is not None and inner.channel is None:
            inner.channel = _CHANNELS.index(output.name)
            return inner
    if node.bl_idname == "ShaderNodeNormalMap" and node.space == 'TANGENT':
        return _picture(node.inputs["Color"])
    return None


def _beneath(value: Value) -> Picture | None:
    """The picture that a colour's nodes only change a little: through tints, and under what is mixed over it."""
    if isinstance(value, Mixed):
        if value.times:
            return _beneath(value.first) or _beneath(value.second)
        return _beneath(value.second if isinstance(value.share, tuple) and value.share[0] > 0.5 else value.first)
    if not isinstance(value, Fed):
        return None
    socket = value.socket
    for _ in range(32):
        found = feeds(socket)
        if found is None:
            return None
        picture = _picture(socket)
        if picture is not None:
            return picture if picture.channel is None else None
        node = found[0]
        if node.bl_idname in _TINTS:
            socket = node.inputs["Color"]
        elif node.bl_idname == "ShaderNodeMix" and node.data_type == 'RGBA':
            share, under, over = (next(each for each in node.inputs if each.identifier == name)
                                  for name in ("Factor_Float", "A_Color", "B_Color"))
            if node.blend_type == 'MIX':
                socket = under if share.is_linked or float(share.default_value) <= 0.5 else over
            else:
                socket = under if under.is_linked else over
        else:
            return None
    return None


def _mask(value: Value) -> tuple[Picture, bool] | None:
    """The picture that says where something shows, and whether it does where that is dark; also through one comparison
    with a number."""
    if not isinstance(value, Fed):
        return None
    picture = _picture(value.socket)
    if picture is not None:
        return picture, False
    found = feeds(value.socket)
    if found is None or found[0].bl_idname != "ShaderNodeMath" or found[0].operation not in ('GREATER_THAN', 'LESS_THAN'):
        return None
    first, second = found[0].inputs[0], found[0].inputs[1]
    if first.is_linked == second.is_linked:
        return None
    picture = _picture(first if first.is_linked else second)
    return None if picture is None else (picture, (found[0].operation == 'LESS_THAN') == bool(first.is_linked))


def _there(value: Value) -> tuple[float, Picture | None] | None:
    """How much of a surface is there: a number, and the picture it is multiplied with; None for what is neither."""
    if isinstance(value, tuple):
        return value[0], None
    if isinstance(value, Mixed) and value.times:
        first, second = _there(value.first), _there(value.second)
        if first is None or second is None or (first[1] is not None and second[1] is not None):
            return None
        return first[0] * second[0], first[1] or second[1]
    turned = isinstance(value, Mixed) and (value.first, value.second) == ((1.0,), (0.0,))
    found = _mask(value.share if isinstance(value, Mixed) and turned else value)
    return (1.0, found[0]) if found is not None and found[1] == turned else None


def _principled(material: bpy.types.Material) -> Any:
    """The Principled BSDF the material shows, as the ``ingest`` modules find it."""
    from ..ingest import _colors

    return _colors.principled_of(material)


def is_volume(material: bpy.types.Material | None) -> bool:
    """Whether a material shows no surface, only what is inside: fog, smoke."""
    tree = None if material is None else material.node_tree
    if tree is None:
        return False
    ends: list[Any] = [node for node in tree.nodes if node.bl_idname == "ShaderNodeOutputMaterial"]
    return any(end.inputs["Volume"].is_linked for end in ends) and not any(end.inputs["Surface"].is_linked for end in ends)


def look(material: bpy.types.Material | None) -> Look:
    """What ``material`` looks like as a plain surface."""
    if material is None:
        return Look()
    shown: Any = material.diffuse_color
    seen = (float(shown[0]), float(shown[1]), float(shown[2]))
    made = Look(color=seen, roughness=float(material.roughness), metallic=float(material.metallic),
                culled=bool(material.use_backface_culling), opacity=float(shown[3]))
    made.surface = read(material)
    if made.surface is None and (shader := _principled(material)) is not None:
        made.surface = principled(shader)
    if made.surface is not None and made.surface.light and any(material.get(mark) is not None for mark in _DRAWN):
        made.surface = replace(made.surface, color=made.surface.glow, glow=(0.0, 0.0, 0.0), strength=(0.0,), light=False)
    if made.surface is None:  # a shader of its own: what the viewport shows is all there is to go by
        made.approximate.append("Surface")
    else:
        _take(made, made.surface, seen, float(shown[3]))
    if made.opacity < 0.999:
        made.blend = "TRANSLUCENT"
    if "opacity" in made.pictures:
        made.blend = "TRANSLUCENT" if material.surface_render_method == 'BLENDED' else "MASKED"
    for what, picture in list(made.pictures.items()):
        if picture.uv_map and made.uv_map and picture.uv_map != made.uv_map:
            del made.pictures[what]
            made.approximate.append(what.capitalize())
    return made


def _usual(value: Value) -> Numbers | None:
    """What an input says beside what is fed into it."""
    if not isinstance(value, Fed):
        return None
    held: Any = getattr(value.socket, "default_value", None)
    return None if held is None else tuple(float(each) for each in held[:3]) if hasattr(held, "__len__") else (float(held),)


def _take(made: Look, surface: Surface, seen: tuple[float, float, float], through: float) -> None:
    """``surface`` into ``made``; ``seen`` and ``through``: the material's colour and opacity in the viewport."""
    if surface.guessed:
        made.approximate.append("Surface")
    made.culled = made.culled or surface.culled

    def numbers(value: Value, name: str, what: str) -> Numbers | None:
        """A channel's numbers, or None when something feeds it (an image: noted; nodes: ``name`` approximate)."""
        if isinstance(value, tuple):
            return value
        picture = _picture(value.socket) if isinstance(value, Fed) else None
        if picture is None:
            made.approximate.append(name)
        else:
            made.pictures[what] = picture
        return None

    color = numbers(surface.color, "Base Color", "color")
    if color is None and "color" not in made.pictures and (under := _beneath(surface.color)) is not None:
        made.pictures["color"] = under
    if color is not None:
        made.color = (color[0], color[1], color[2])
    elif "color" in made.pictures:
        made.color = (1.0, 1.0, 1.0)
    elif all(abs(a - b) < 1e-4 for a, b in zip(seen, _UNSET, strict=True)):  # never given one: the nodes' own fallback
        fallback = _usual(surface.color) or seen
        made.color = (fallback[0], fallback[1], fallback[2]) if len(fallback) == 3 else seen
    for value, name, what in ((surface.roughness, "Roughness", "roughness"), (surface.metallic, "Metallic", "metallic")):
        number = numbers(value, name, what)
        setattr(made, what, number[0] if number is not None else 1.0 if what in made.pictures
                else (_usual(value) or (getattr(made, what),))[0])
    there = _there(surface.opacity)
    if there is None:
        made.approximate.append("Alpha")
    made.opacity, cut = there or (through, None)
    if cut is not None:
        made.pictures["opacity"] = cut
    strength = surface.strength[0] if isinstance(surface.strength, tuple) else (_usual(surface.strength) or (1.0,))[0]
    if strength > 0.0 or not isinstance(surface.strength, tuple):
        given = numbers(surface.glow, "Emission Color", "emission")
        if not isinstance(surface.strength, tuple):
            made.approximate.append("Emission Strength")
        if given is not None:
            made.emission = (given[0] * strength, given[1] * strength, given[2] * strength)
        elif "emission" in made.pictures:
            made.emission = (strength, strength, strength)
    if surface.normal is not None:
        _ = numbers(surface.normal, "Normal", "normal")


def stamp(contents: bytes) -> str:
    """A file's fingerprint."""
    return hashlib.blake2b(contents, digest_size=12).hexdigest()
