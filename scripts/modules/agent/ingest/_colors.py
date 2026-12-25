# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Colour for the ``ingest`` modules: sRGB, linear and CIELAB values, a material's base colour
(its image and UV map, or its flat colour), image pixels and bilinear sampling.

Display values are sRGB-encoded, as 8-bit textures store them; linear values are what shading
multiplies.
"""

from __future__ import annotations

__all__ = (
    "BaseColor",
    "base_color",
    "base_color_texture",
    "color_image",
    "display_pixels",
    "lab",
    "luminance",
    "principled_of",
    "sample",
    "to_display",
    "to_linear",
    "uv_layer",
)

from collections import deque
from dataclasses import dataclass

import bpy
import numpy as np
import numpy.typing as npt

Floats = npt.NDArray[np.float64]
F32 = npt.NDArray[np.float32]

_XYZ = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
_WHITE = np.array([0.95047, 1.0, 1.08883])
_LUMINANCE = np.array([0.2126, 0.7152, 0.0722])
#: Grey for faces without a material.
_DEFAULT = (0.8, 0.8, 0.8)


def to_linear(rgb: npt.ArrayLike) -> Floats:
    """sRGB-encoded values to linear."""
    c = np.asarray(rgb, dtype=np.float64)
    return np.where(c <= 0.04045, c / 12.92, ((np.maximum(c, 0.0) + 0.055) / 1.055) ** 2.4)


def to_display(rgb: npt.ArrayLike) -> Floats:
    """Linear values to sRGB-encoded."""
    c = np.maximum(np.asarray(rgb, dtype=np.float64), 0.0)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1.0 / 2.4) - 0.055)


def luminance(linear: npt.ArrayLike) -> Floats:
    """Rec. 709 luminance of linear RGB (last axis)."""
    return np.asarray(linear, dtype=np.float64) @ _LUMINANCE


def lab(rgb: npt.ArrayLike) -> Floats:
    """CIELAB (D65) of display colours (last axis RGB): L 0..100, a difference of 1 just visible."""
    t = (to_linear(rgb) @ _XYZ.T) / _WHITE
    edge = 6.0 / 29.0
    f = np.where(t > edge ** 3, np.cbrt(t), t / (3.0 * edge * edge) + 4.0 / 29.0)
    return np.stack((116.0 * f[..., 1] - 16.0, 500.0 * (f[..., 0] - f[..., 1]), 200.0 * (f[..., 1] - f[..., 2])),
                    axis=-1)


@dataclass
class BaseColor:
    """A material's base colour: an image read through a UV map, or one flat display colour."""

    image: bpy.types.Image | None
    uv_map: str | None  # None: the mesh's active render UV map
    color: tuple[float, float, float]


def principled_of(material: bpy.types.Material | None) -> bpy.types.Node | None:
    """The Principled BSDF a material shows, or None."""
    tree = None if material is None else material.node_tree
    if tree is None:
        return None
    output = next((node for node in tree.nodes if isinstance(node, bpy.types.ShaderNodeOutputMaterial)
                   and node.is_active_output), None)
    if output is not None:
        # The Principled BSDF the active output shows, through mix shaders.
        queue: deque[bpy.types.Node] = deque([output])
        while queue:
            node = queue.popleft()
            if node.bl_idname == "ShaderNodeBsdfPrincipled":
                return node
            queue.extend(_feeding(node))
    return next((node for node in tree.nodes if node.bl_idname == "ShaderNodeBsdfPrincipled"), None)


def _feeding(node: bpy.types.Node) -> list[bpy.types.Node]:
    """The nodes linked into ``node``'s inputs."""
    return [link.from_node for socket in node.inputs or () for link in socket.links or ()
            if link.from_node is not None]


def _texture_upstream(socket: bpy.types.NodeSocket) -> bpy.types.ShaderNodeTexImage | None:
    """The nearest image texture feeding ``socket`` (through mixes and colour adjustments)."""
    queue: deque[bpy.types.Node] = deque(link.from_node for link in socket.links or ()
                                         if link.from_node is not None)
    seen: set[str] = set()
    while queue:
        node = queue.popleft()
        if node.name in seen:
            continue
        seen.add(node.name)
        if isinstance(node, bpy.types.ShaderNodeTexImage) and node.image is not None:
            return node
        queue.extend(_feeding(node))
    return None


def _uv_map_of(texture: bpy.types.ShaderNodeTexImage) -> str | None:
    vector = next((socket for socket in texture.inputs or () if socket.identifier == "Vector"), None)
    if vector is None or not vector.links:
        return None
    node = vector.links[0].from_node
    if isinstance(node, bpy.types.ShaderNodeUVMap) and node.uv_map:
        return node.uv_map
    return None


def base_color_texture(material: bpy.types.Material | None) -> bpy.types.ShaderNodeTexImage | None:
    """The image texture node feeding ``material``'s base colour, if one does."""
    principled = principled_of(material)
    if principled is None:
        return None
    socket = next((s for s in principled.inputs or () if s.identifier == "Base Color"), None)
    return _texture_upstream(socket) if socket is not None else None


def base_color(material: bpy.types.Material | None) -> BaseColor:
    """
    ``material``'s base colour: the image texture feeding its Principled BSDF's Base Color
    (and the UV map a UV Map node gives it), else that input's colour, else the viewport colour.
    """
    if material is None:
        return BaseColor(None, None, _DEFAULT)
    viewport = np.zeros(4, dtype=np.float32)
    material.diffuse_color.foreach_get(viewport)
    flat = tuple(float(c) for c in to_display(viewport[:3]))
    principled = principled_of(material)
    if principled is None:
        return BaseColor(None, None, (flat[0], flat[1], flat[2]))
    socket = next((s for s in principled.inputs or () if s.identifier == "Base Color"), None)
    if socket is None:
        return BaseColor(None, None, (flat[0], flat[1], flat[2]))
    texture = _texture_upstream(socket)
    if texture is not None:
        return BaseColor(texture.image, _uv_map_of(texture), (flat[0], flat[1], flat[2]))
    value = getattr(socket, "default_value", None)
    if value is not None:
        flat = tuple(float(c) for c in to_display(list(value)[:3]))
    return BaseColor(None, None, (flat[0], flat[1], flat[2]))


def uv_layer(mesh: bpy.types.Mesh, name: str | None) -> bpy.types.MeshUVLoopLayer | None:
    """The UV map ``name``, or for None the one image textures read (active render, else active)."""
    if name is not None:
        return mesh.uv_layers.get(name)
    return next((layer for layer in mesh.uv_layers if layer.active_render), mesh.uv_layers.active)


def display_pixels(image: bpy.types.Image) -> F32:
    """
    ``image``'s pixels as display values, H x W x 4, bottom row first. Float images hold
    linear values (Blender converts them on load) and are encoded; byte images are taken as
    stored.

    :raises ValueError: If the image has no pixels (a missing file).
    """
    size = np.zeros(2, dtype=np.int32)
    image.size.foreach_get(size)
    width, height = int(size[0]), int(size[1])
    if width == 0 or height == 0:
        raise ValueError(f"image {image.name!r} has no pixels (is its file missing?)")
    values = np.zeros(width * height * 4, dtype=np.float32)
    image.pixels.foreach_get(values)
    pixels = values.reshape(height, width, 4)
    settings = image.colorspace_settings
    data = settings is not None and settings.is_data
    if image.is_float and not data:
        pixels[..., :3] = to_display(pixels[..., :3])
    return pixels


def sample(pixels: F32, uv: Floats) -> Floats:
    """Bilinear samples of ``pixels`` (H x W x C) at UVs (N x 2), repeating outside 0..1."""
    height, width = pixels.shape[:2]
    x = np.mod(uv[:, 0], 1.0) * width - 0.5
    y = np.mod(uv[:, 1], 1.0) * height - 0.5
    x0, y0 = np.floor(x).astype(np.int64), np.floor(y).astype(np.int64)
    fx, fy = (x - x0)[:, None], (y - y0)[:, None]
    x1, y1 = np.mod(x0 + 1, width), np.mod(y0 + 1, height)
    x0, y0 = np.mod(x0, width), np.mod(y0, height)
    return ((pixels[y0, x0] * (1.0 - fx) + pixels[y0, x1] * fx) * (1.0 - fy)
            + (pixels[y1, x0] * (1.0 - fx) + pixels[y1, x1] * fx) * fy).astype(np.float64)


def color_image(name: str, width: int, height: int) -> bpy.types.Image:
    """
    A blank 8-bit sRGB image ``name`` with alpha: a new one, or the existing image of that name
    reset to a generated one of that size (no longer tied to a file), so materials using it stay
    linked.
    """
    image = bpy.data.images.get(name)
    if image is None:
        return bpy.data.images.new(name, width, height, alpha=True)
    image.source = 'GENERATED'
    image.generated_type = 'BLANK'
    image.use_generated_float = False
    image.generated_width = width
    image.generated_height = height
    image.filepath_raw = ""
    settings = image.colorspace_settings
    assert settings is not None
    settings.name = 'sRGB'
    return image
