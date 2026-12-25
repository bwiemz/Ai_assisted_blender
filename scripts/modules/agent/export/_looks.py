# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# The bpy stubs leave sockets' values and links untyped.
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Materials as an engine's plain surface takes them: a colour, how rough, how metallic, what it gives off, how much shows
through it, and the images that feed those. What only Blender's nodes can draw (noise, ramps, mixes) comes out as the
colour the material shows in the viewport, and is named in ``approximate``.
"""

from __future__ import annotations

import hashlib
from collections.abc import Container
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

import bpy

__all__ = ("PLAIN", "Look", "Picture", "is_volume", "look", "stamp")

#: The viewport colour of a material nobody gave one.
_UNSET = (0.8, 0.8, 0.8)
#: Image files Unreal imports as they are.
_SUFFIXES = (".png", ".jpg", ".jpeg", ".tga", ".bmp", ".exr", ".hdr", ".psd")
#: How much of the light glass keeps, of what is behind it.
_GLASS = 0.75
_CHANNELS = ("Red", "Green", "Blue")


@dataclass
class Picture:
    """An image feeding a surface."""

    image: bpy.types.Image
    #: The channel read, 0 to 3; None: its colour.
    channel: int | None = None
    #: How often it repeats over the UV map.
    repeats: tuple[float, float] = (1.0, 1.0)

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


#: What faces without a material look like.
PLAIN = Look()


def _source(socket: Any) -> tuple[Any, Any] | None:
    """The node and output feeding ``socket``, through reroutes."""
    while socket.is_linked and socket.links:
        link = socket.links[0]
        if link.is_muted:
            return None
        if link.from_node.bl_idname != "NodeReroute":
            return link.from_node, link.from_socket
        socket = link.from_node.inputs[0]
    return None


def _repeats(node: Any) -> tuple[float, float] | None:
    """How often an Image Texture node repeats its image over the mesh's UV map; None when it is laid some other
    way (by position, projected, or by nodes)."""
    if node.projection != 'FLAT':
        return None
    found = _source(node.inputs["Vector"])
    if found is None or found[0].bl_idname == "ShaderNodeUVMap" or found[1].name == "UV":
        return 1.0, 1.0
    if found[0].bl_idname != "ShaderNodeMapping" or found[0].vector_type != 'POINT':
        return None
    mapping = found[0]
    before = _source(mapping.inputs["Vector"])
    if before is None or not (before[0].bl_idname == "ShaderNodeUVMap" or before[1].name == "UV"):
        return None
    if any(mapping.inputs[name].is_linked for name in ("Location", "Rotation", "Scale")):
        return None
    if any(abs(each) > 1e-6 for name in ("Location", "Rotation") for each in mapping.inputs[name].default_value):
        return None
    scale = mapping.inputs["Scale"].default_value
    return float(scale[0]), float(scale[1])


def _picture(socket: Any) -> Picture | None:
    """The image feeding ``socket``: straight, through one channel of Separate Color, or through a Normal Map."""
    found = _source(socket)
    if found is None:
        return None
    node, output = found
    if node.bl_idname == "ShaderNodeTexImage" and node.image is not None and node.image.source in ('FILE', 'GENERATED'):
        repeats = _repeats(node)
        return None if repeats is None else Picture(node.image, 3 if output.name == "Alpha" else None, repeats)
    if node.bl_idname == "ShaderNodeSeparateColor" and node.mode == 'RGB' and output.name in _CHANNELS:
        inner = _picture(node.inputs[0])
        if inner is not None and inner.channel is None:
            inner.channel = _CHANNELS.index(output.name)
            return inner
    if node.bl_idname == "ShaderNodeNormalMap" and node.space == 'TANGENT':
        return _picture(node.inputs["Color"])
    return None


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
    shader = _principled(material)
    if shader is None:  # a shader of its own: what the viewport shows is all there is to go by
        made.approximate.append("Surface")
    else:
        _take(made, shader, seen, float(shown[3]))
    if made.opacity < 0.999:
        made.blend = "TRANSLUCENT"
    if "opacity" in made.pictures:
        made.blend = "TRANSLUCENT" if material.surface_render_method == 'BLENDED' else "MASKED"
    return made


def _take(made: Look, shader: Any, seen: tuple[float, float, float], through: float) -> None:
    """The inputs of the Principled BSDF ``shader`` into ``made``; ``seen`` and ``through``: the material's colour and
    opacity in the viewport."""
    def value(name: str, what: str) -> Any:
        """The input's own value, or None when something feeds it (an image: noted; nodes: named approximate)."""
        socket = shader.inputs[name]
        if _source(socket) is None:
            return socket.default_value
        picture = _picture(socket)
        if picture is None:
            made.approximate.append(name)
        else:
            made.pictures[what] = picture
        return None

    color = value("Base Color", "color")
    if color is not None:
        made.color = (float(color[0]), float(color[1]), float(color[2]))
    elif "color" in made.pictures:
        made.color = (1.0, 1.0, 1.0)
    elif all(abs(a - b) < 1e-4 for a, b in zip(seen, _UNSET, strict=True)):  # never given one: the nodes' own fallback
        fallback = shader.inputs["Base Color"].default_value
        made.color = (float(fallback[0]), float(fallback[1]), float(fallback[2]))
    for name, what in (("Roughness", "roughness"), ("Metallic", "metallic")):
        number = value(name, what)
        setattr(made, what, float(number) if number is not None else 1.0 if what in made.pictures
                else float(shader.inputs[name].default_value))
    opacity = value("Alpha", "opacity")
    made.opacity = float(opacity) if opacity is not None else 1.0 if "opacity" in made.pictures else through
    glass = shader.inputs["Transmission Weight"].default_value
    made.opacity *= 1.0 - _GLASS * float(glass)
    strength = float(shader.inputs["Emission Strength"].default_value)
    given = value("Emission Color", "emission") if strength > 0.0 else None
    if given is not None:
        made.emission = (float(given[0]) * strength, float(given[1]) * strength, float(given[2]) * strength)
    elif "emission" in made.pictures:
        made.emission = (strength, strength, strength)
    _ = value("Normal", "normal")


def stamp(contents: bytes) -> str:
    """A file's fingerprint."""
    return hashlib.blake2b(contents, digest_size=12).hexdigest()
