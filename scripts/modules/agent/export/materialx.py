# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
MaterialX documents (``standard_surface`` reading image files) from a Principled BSDF material or
from a texture set, validated against MaterialX's standard libraries.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import bpy

from ..texgraph.package import validate_materialx

__all__ = ("TEXTURE_KEYS", "export_materialx")

#: Texture set keys: what each feeds. ``BC`` and ``N`` are Unreal's names (``N`` is DirectX,
#: green down); ``ORM`` packs ambient occlusion, roughness and metalness in R, G and B.
#: standard_surface has no ambient occlusion input: ``ao`` and ORM's R are not used.
TEXTURE_KEYS: dict[str, str] = {
    "base_color": "base colour (sRGB)",
    "BC": "base colour (sRGB)",
    "roughness": "specular roughness",
    "metallic": "metalness",
    "ORM": "roughness (G) and metalness (B)",
    "normal": "tangent-space normal, OpenGL (green up)",
    "N": "tangent-space normal, DirectX (green down)",
    "emission": "emission colour (sRGB)",
    "opacity": "opacity",
    "ao": "not used (standard_surface has no occlusion)",
}


@dataclass
class _Image:
    """An image file feeding an input: its whole colour, or one component."""

    path: str
    srgb: bool
    component: int | None = None  # 0, 1, 2 for R, G, B
    directx: bool = False


# Principled BSDF input -> (standard_surface input, MaterialX type).
_PRINCIPLED: dict[str, tuple[str, str]] = {
    "Base Color": ("base_color", "color3"),
    "Metallic": ("metalness", "float"),
    "Roughness": ("specular_roughness", "float"),
    "Normal": ("normal", "vector3"),
    "Emission Color": ("emission_color", "color3"),
    "Alpha": ("opacity", "float"),
}


def _image_path(image: bpy.types.Image) -> str:
    if image.packed_file is not None or not image.filepath:
        raise ValueError(f"image {image.name!r} has no file (packed or generated): save it to a file first")
    return bpy.path.abspath(image.filepath)


def _source(socket: bpy.types.NodeSocket) -> tuple[bpy.types.Node, bpy.types.NodeSocket] | None:
    """The node and output linked into ``socket``, if any."""
    links = socket.links
    if not socket.is_linked or not links:
        return None
    link = links[0]
    if link.from_node is None or link.from_socket is None:
        return None
    return link.from_node, link.from_socket


def _inputs(node: bpy.types.Node) -> Mapping[str | int, bpy.types.NodeSocket]:
    return cast(Mapping[str | int, bpy.types.NodeSocket], cast(object, node.inputs))


def _traced(socket: bpy.types.NodeSocket) -> _Image | None:
    """The image file feeding ``socket`` directly, through a Separate Color node (one component),
    or through a Normal Map node; None for anything else."""
    source = _source(socket)
    if source is None:
        return None
    node, output = source
    if isinstance(node, bpy.types.ShaderNodeTexImage) and node.image is not None:
        image = node.image
        colorspace = image.colorspace_settings
        return _Image(_image_path(image), colorspace is not None and str(cast(object, colorspace.name)) == "sRGB")
    if isinstance(node, bpy.types.ShaderNodeSeparateColor) and node.mode == 'RGB':
        inner = _traced(_inputs(node)[0])
        if inner is not None and inner.component is None:
            inner.component = ("Red", "Green", "Blue").index(output.name)
            inner.srgb = False
            return inner
        return None
    if isinstance(node, bpy.types.ShaderNodeNormalMap) and node.space == 'TANGENT':
        inner = _traced(_inputs(node)["Color"])
        if inner is not None and inner.component is None:
            inner.srgb = False
            return inner
    return None


def _principled(material: bpy.types.Material) -> bpy.types.ShaderNodeBsdfPrincipled:
    tree = material.node_tree
    if tree is None:
        raise ValueError(f"material {material.name!r} uses no nodes")
    output = next((n for n in tree.nodes if isinstance(n, bpy.types.ShaderNodeOutputMaterial) and n.is_active_output),
                  None)
    if output is not None:
        source = _source(_inputs(output)["Surface"])
        if source is not None and isinstance(source[0], bpy.types.ShaderNodeBsdfPrincipled):
            return source[0]
    found = next((n for n in tree.nodes if isinstance(n, bpy.types.ShaderNodeBsdfPrincipled)), None)
    if found is None:
        raise ValueError(f"material {material.name!r} has no Principled BSDF")
    return found


def _from_material(material: bpy.types.Material, strict: bool) -> tuple[dict[str, _Image], dict[str, Any]]:
    bsdf = _principled(material)
    images: dict[str, _Image] = {}
    values: dict[str, Any] = {}
    unsupported: list[str] = []
    inputs = _inputs(bsdf)
    for name, (target, kind) in _PRINCIPLED.items():
        socket = inputs[name]
        traced = _traced(socket)
        source = _source(socket)
        if traced is not None:
            images[target] = traced
        elif source is not None:
            unsupported.append(f"{name} (from {source[0].bl_idname})")
        if traced is None and kind != "vector3":
            values[target] = cast(Any, socket).default_value
    emission = cast(Any, inputs["Emission Strength"]).default_value
    values["emission"] = float(emission)
    if unsupported and strict:
        raise ValueError(f"material {material.name!r}: MaterialX gets image files only (directly, through Separate "
                         f"Color, or through a tangent-space Normal Map), not {', '.join(unsupported)}; pass "
                         "strict=False to write their unlinked values instead")
    return images, values


def _from_set(textures: Mapping[str, str]) -> dict[str, _Image]:
    images: dict[str, _Image] = {}
    for key, value in textures.items():
        if key not in TEXTURE_KEYS:
            raise ValueError(f"unknown texture key {key!r}; keys: {', '.join(TEXTURE_KEYS)}")
        if not isinstance(value, str):  # pyright: ignore[reportUnnecessaryIsInstance] (MCP callers send any JSON type)
            raise TypeError(f"texture {key!r} must be a file path, not {type(value).__name__}")
        path = bpy.path.abspath(value)
        if key in ("base_color", "BC"):
            images["base_color"] = _Image(path, True)
        elif key == "roughness":
            images["specular_roughness"] = _Image(path, False)
        elif key == "metallic":
            images["metalness"] = _Image(path, False)
        elif key == "ORM":
            images.setdefault("specular_roughness", _Image(path, False, 1))
            images.setdefault("metalness", _Image(path, False, 2))
        elif key in ("normal", "N"):
            images["normal"] = _Image(path, False, directx=key == "N")
        elif key == "emission":
            images["emission_color"] = _Image(path, True)
        elif key == "opacity":
            images["opacity"] = _Image(path, False)
    if not images:
        raise ValueError("the texture set feeds nothing (only ao?)")
    return images


def _document(name: str, images: Mapping[str, _Image], values: Mapping[str, Any], folder: Path) -> Any:
    import MaterialX as mx  # pyright: ignore[reportMissingImports]

    doc = mx.createDocument()
    name = mx.createValidName(name)
    graph = doc.addNodeGraph(f"NG_{name}")
    shader = doc.addNode("standard_surface", f"SR_{name}", "surfaceshader")
    shader.addInput("base", "float").setValueString("1")  # Principled has no base weight

    def file_of(path: str) -> str:
        try:
            relative = os.path.relpath(path, folder)
        except ValueError:  # another drive
            return Path(path).as_posix()
        return Path(relative).as_posix()

    nodes: dict[tuple[str, int | None, bool], Any] = {}

    def image(source: _Image, kind: str) -> Any:
        whole = "color3" if source.component is not None else kind
        key = (source.path, source.component, source.directx)
        if key in nodes:
            return nodes[key]
        node = graph.addNode("image", f"image_{len(nodes)}", whole)
        file = node.addInput("file", "filename")
        file.setValueString(file_of(source.path))
        if source.srgb and whole == "color3":
            file.setColorSpace("srgb_texture")
        out = node
        if source.component is not None:
            out = graph.addNode("extract", f"extract_{len(nodes)}", "float")
            out.addInput("in", "color3").setConnectedNode(node)
            out.addInput("index", "integer").setValueString(str(source.component))
        elif source.directx:
            flipped = graph.addNode("multiply", f"green_down_{len(nodes)}", "vector3")
            flipped.addInput("in1", "vector3").setConnectedNode(node)
            flipped.addInput("in2", "vector3").setValueString("1, -1, 1")
            out = graph.addNode("add", f"green_up_{len(nodes)}", "vector3")
            out.addInput("in1", "vector3").setConnectedNode(flipped)
            out.addInput("in2", "vector3").setValueString("0, 1, 0")
        nodes[key] = out
        return out

    def connect(target: str, kind: str, node: Any) -> None:
        port = graph.addOutput(f"{target}_out", kind)
        port.setConnectedNode(node)
        shader.addInput(target, kind).setConnectedOutput(port)

    for target, kind in (("base_color", "color3"), ("metalness", "float"), ("specular_roughness", "float"),
                         ("emission_color", "color3")):
        if target in images:
            connect(target, kind, image(images[target], kind))
        elif target in values:
            value = values[target]
            text = ", ".join(f"{float(v):g}" for v in list(value)[:3]) if kind == "color3" else f"{float(value):g}"
            shader.addInput(target, kind).setValueString(text)
    if "normal" in images:
        mapped = graph.addNode("normalmap", "normal_mapped", "vector3")
        mapped.addInput("in", "vector3").setConnectedNode(image(images["normal"], "vector3"))
        connect("normal", "vector3", mapped)
    if "opacity" in images:
        opacity = graph.addNode("convert", "opacity_color", "color3")
        opacity.addInput("in", "float").setConnectedNode(image(images["opacity"], "float"))
        connect("opacity", "color3", opacity)
    elif "opacity" in values and float(values["opacity"]) < 1.0:
        alpha = float(values["opacity"])
        shader.addInput("opacity", "color3").setValueString(f"{alpha:g}, {alpha:g}, {alpha:g}")
    if "emission_color" in images:
        shader.addInput("emission", "float").setValueString(f"{float(values.get('emission', 1.0)):g}")
    elif "emission" in values and float(values["emission"]) > 0.0 and "emission_color" in values:
        shader.addInput("emission", "float").setValueString(f"{float(values['emission']):g}")
    doc.addMaterialNode(f"M_{name}", shader)
    return doc


def export_materialx(source: bpy.types.Material | Mapping[str, str], path: str, *, strict: bool = True) -> Path:
    """
    Write ``source`` as a MaterialX document at ``path`` (``.mtlx``): a ``standard_surface``
    material ``M_<name>`` whose inputs read the image files, through a node graph ``NG_<name>``,
    with file names relative to the document. The document is validated against MaterialX's
    standard libraries.

    :param source: A material whose Principled BSDF reads image textures (directly, one component
        through Separate Color, or through a tangent-space Normal Map), its unlinked inputs written
        as values; or a texture set: ``TEXTURE_KEYS`` to image file paths (as ``bake_channels`` or
        ``export_texture_set`` write them; an ``N`` map is flipped back to green up).
    :param strict: Refuse a material input fed by anything else (else write its unlinked value).
    :return: The path written.
    :raises ValueError: For an unknown key, an image without a file, a material without a
        Principled BSDF, an unsupported input (``strict``), or a document MaterialX finds invalid
        (nothing is left at ``path`` then).
    """
    if not isinstance(path, str) or not path.lower().endswith(".mtlx"):  # pyright: ignore[reportUnnecessaryIsInstance] (MCP callers send any JSON type)
        raise ValueError(f"path must name a .mtlx file, not {path!r}")
    target = Path(bpy.path.abspath(path))
    given = cast(object, source)  # MCP callers send any JSON type
    if isinstance(given, bpy.types.Material):
        images, values = _from_material(given, strict)
        name = given.name
    elif isinstance(given, Mapping):
        images, values = _from_set(cast(Mapping[str, str], given)), {}
        name = target.stem
    else:
        raise TypeError(f"source must be a material or a texture set (key to path), not {type(source).__name__}")
    import MaterialX as mx  # pyright: ignore[reportMissingImports]

    doc = _document(name, images, values, target.parent)
    target.parent.mkdir(parents=True, exist_ok=True)
    staged = target.with_name(f".{target.name}.tmp")
    try:
        mx.writeToXmlFile(doc, str(staged))
        valid, message = validate_materialx(staged)
        if not valid:
            raise ValueError(f"MaterialX finds the document invalid: {message}")
        os.replace(staged, target)
    finally:
        staged.unlink(missing_ok=True)
    return target
