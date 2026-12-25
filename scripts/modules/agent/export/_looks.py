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
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

import bpy

__all__ = ("PLAIN", "Look", "Picture", "is_volume", "laid_by", "look", "stamp")

#: The viewport colour of a material nobody gave one.
_UNSET = (0.8, 0.8, 0.8)
#: Image files Unreal imports as they are.
_SUFFIXES = (".png", ".jpg", ".jpeg", ".tga", ".bmp", ".exr", ".hdr", ".psd")
#: How much of the light glass keeps, of what is behind it.
_GLASS = 0.75
_CHANNELS = ("Red", "Green", "Blue")
#: Nodes that only shift the colours of what goes in as Color.
_TINTS = ("ShaderNodeHueSaturation", "ShaderNodeGamma", "ShaderNodeBrightContrast", "ShaderNodeRGBCurve")
#: Marks of materials drawn in flat colours, that no light of theirs is meant by: ``agent.toon``'s, and what lies over them.
_DRAWN = ("agent_toon_material", "agent_overlay")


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


#: What faces without a material look like.
PLAIN = Look()
#: Whose UV map is the material's, where its pictures are laid by several: an engine's plain surface has one.
_FIRST = ("color", "opacity", "emission", "normal", "roughness", "metallic")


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


def _laid(node: Any) -> tuple[tuple[float, float], str] | None:
    """How often an Image Texture node repeats its image over the mesh's UV map, and which map that is; None when it is
    laid some other way (by position, projected, or by nodes)."""
    if node.projection != 'FLAT':
        return None
    found = _source(node.inputs["Vector"])
    if found is None:
        return (1.0, 1.0), ""
    if found[0].bl_idname == "ShaderNodeUVMap":
        return (1.0, 1.0), str(found[0].uv_map)
    if found[1].name == "UV":
        return (1.0, 1.0), ""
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
    return (float(scale[0]), float(scale[1])), str(before[0].uv_map) if before[0].bl_idname == "ShaderNodeUVMap" else ""


def _picture(socket: Any) -> Picture | None:
    """The image feeding ``socket``: straight, through one channel of Separate Color, or through a Normal Map."""
    found = _source(socket)
    if found is None:
        return None
    node, output = found
    if node.bl_idname == "ShaderNodeTexImage" and node.image is not None and node.image.source in ('FILE', 'GENERATED'):
        laid = _laid(node)
        return None if laid is None else Picture(node.image, 3 if output.name == "Alpha" else None, *laid)
    if node.bl_idname == "ShaderNodeSeparateColor" and node.mode == 'RGB' and output.name in _CHANNELS:
        inner = _picture(node.inputs[0])
        if inner is not None and inner.channel is None:
            inner.channel = _CHANNELS.index(output.name)
            return inner
    if node.bl_idname == "ShaderNodeNormalMap" and node.space == 'TANGENT':
        return _picture(node.inputs["Color"])
    return None


def _beneath(socket: Any) -> Picture | None:
    """The picture that the nodes feeding a colour only change a little: through tints, and under what is mixed over
    it."""
    for _ in range(32):
        found = _source(socket)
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


def _mask(socket: Any) -> tuple[Picture, bool] | None:
    """The picture that says where a mix shows its second shader, and whether it does where the picture is dark; also
    through one comparison with a number."""
    picture = _picture(socket)
    if picture is not None:
        return picture, False
    found = _source(socket)
    if found is None or found[0].bl_idname != "ShaderNodeMath" or found[0].operation not in ('GREATER_THAN', 'LESS_THAN'):
        return None
    first, second = found[0].inputs[0], found[0].inputs[1]
    if first.is_linked == second.is_linked:
        return None
    picture = _picture(first if first.is_linked else second)
    return None if picture is None else (picture, (found[0].operation == 'LESS_THAN') == bool(first.is_linked))


def _is_clear(socket: Any) -> bool:
    """Whether what feeds a shader's input is nothing but see-through."""
    found = _source(socket)
    return found is not None and found[0].bl_idname == "ShaderNodeBsdfTransparent"


@dataclass
class _Shown:
    """What a material's output comes to, the parts that are see-through taken off."""

    shader: Any = None
    #: What shows of it: a number and a picture.
    opacity: float = 1.0
    picture: Picture | None = None
    #: Whether its back is left out, and whether where it shows is more than an engine can be told.
    culled: bool = False
    lost: bool = False


def _shown_by(material: bpy.types.Material) -> _Shown:
    """What the material's active output shows: a shader, cut out by a picture or by which side is seen."""
    out, tree = _Shown(), material.node_tree
    if tree is None:
        return out
    end: Any = next((node for node in tree.nodes if node.bl_idname == "ShaderNodeOutputMaterial"
                     and cast(Any, node).is_active_output), None)
    found = None if end is None else _source(end.inputs["Surface"])
    while found is not None and found[0].bl_idname == "ShaderNodeMixShader":
        share, *both = found[0].inputs
        clear = [_is_clear(each) for each in both]
        if clear[0] == clear[1]:
            break
        by, side = _mask(share), _source(share)
        if side is None:
            out.opacity *= float(share.default_value) if clear[0] else 1.0 - float(share.default_value)
        elif side[1].name == "Backfacing" and clear[1]:
            out.culled = True
        elif by is not None and by[1] == clear[1] and out.picture is None:
            out.picture = by[0]
        else:
            out.lost = True
        found = _source(both[1] if clear[0] else both[0])
    out.shader = None if found is None else found[0]
    known = out.shader is not None and (out.shader.bl_idname in ("ShaderNodeBsdfPrincipled", "ShaderNodeEmission")
                                        or _is_toon(out.shader))
    if not known:  # surfaces mixed, or none this knows: the Principled BSDF among them stands for all
        out.shader = _principled(material) or out.shader
    return out


def _is_toon(node: Any) -> bool:
    """Whether a node is a group that shades a colour in a way of its own, as ``agent.toon``'s does."""
    return node.bl_idname == "ShaderNodeGroup" and "Base Color" in node.inputs


def laid_by(material: bpy.types.Material | None) -> str | None:
    """The UV map the pictures of ``material`` are laid by; "": the mesh's active one; None: it has none."""
    pictures = look(material).pictures
    first = next((pictures[what] for what in _FIRST if what in pictures), None)
    return None if first is None else first.uv_map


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
    found = _shown_by(material)
    kind = "" if found.shader is None else found.shader.bl_idname
    if kind == "ShaderNodeBsdfPrincipled":
        _take(made, found.shader, seen, float(shown[3]))
    elif kind == "ShaderNodeEmission":
        _glow(made, found.shader, drawn=any(material.get(mark) is not None for mark in _DRAWN))
    else:  # a shader of its own: its colour, if it has one, and else what the viewport shows
        made.approximate.append("Surface")
        if found.shader is not None and _is_toon(found.shader):
            _colour(made, found.shader.inputs["Base Color"])
            made.roughness = 1.0
    made.culled = made.culled or found.culled
    made.opacity *= found.opacity
    if found.picture is not None:
        made.pictures["opacity"] = found.picture
    if found.lost:
        made.approximate.append("Alpha")
    if made.opacity < 0.999:
        made.blend = "TRANSLUCENT"
    if "opacity" in made.pictures:
        made.blend = "TRANSLUCENT" if material.surface_render_method == 'BLENDED' else "MASKED"
    first = next((made.pictures[what] for what in _FIRST if what in made.pictures), None)
    for what, picture in list(made.pictures.items()):
        if first is not None and picture.uv_map and first.uv_map and picture.uv_map != first.uv_map:
            del made.pictures[what]
            made.approximate.append(what.capitalize())
    return made


def _colour(made: Look, socket: Any) -> bool:
    """What feeds ``socket`` as the surface's colour, or its own; False when that is no more than something like it."""
    if _source(socket) is None:
        made.color = (float(socket.default_value[0]), float(socket.default_value[1]), float(socket.default_value[2]))
        return True
    picture = _picture(socket)
    straight = picture is not None
    picture = picture or _beneath(socket)
    if picture is not None:
        made.pictures["color"] = picture
        made.color = (1.0, 1.0, 1.0)
    return straight


def _glow(made: Look, shader: Any, *, drawn: bool) -> None:
    """An Emission shader into ``made``: light of its own, or, ``drawn``, a flat colour that the engine's light falls
    on as on all around it."""
    strength = 1.0 if drawn or shader.inputs["Strength"].is_linked else float(shader.inputs["Strength"].default_value)
    if not _colour(made, shader.inputs["Color"]):
        made.approximate.append("Emission Color")
    made.roughness, made.metallic = 1.0, 0.0
    if not drawn:
        made.emission = (made.color[0] * strength, made.color[1] * strength, made.color[2] * strength)
        made.color = (0.0, 0.0, 0.0)
        if "color" in made.pictures:
            made.pictures["emission"] = made.pictures.pop("color")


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

    if not _colour(made, shader.inputs["Base Color"]):
        made.approximate.append("Base Color")
        if "color" not in made.pictures and all(abs(a - b) < 1e-4 for a, b in zip(seen, _UNSET, strict=True)):
            fallback = shader.inputs["Base Color"].default_value  # never given one: the nodes' own fallback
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
