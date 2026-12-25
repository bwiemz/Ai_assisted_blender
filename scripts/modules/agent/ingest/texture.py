# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Textures of a generated mesh: its base colour baked onto another mesh's UVs (its retopology),
and the lighting a generator paints into base colours taken back out.
"""

from __future__ import annotations

__all__ = ("delight", "transfer")

import math
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import _agent
import bpy
import numpy as np
import numpy.typing as npt

from .._result import returns
from ..schema import suggest
from ..texture._png import write_png
from ..texture.mesh_maps import auto_cage, distance_arg, evaluated_mesh
from ._args import attribute, mesh_object, number, whole, with_faces
from ._colors import (
    base_color,
    color_image,
    display_pixels,
    luminance,
    sample,
    to_display,
    to_linear,
    uv_layer,
)

Floats = npt.NDArray[np.float64]
F32 = npt.NDArray[np.float32]

_MAX_SIZE = 16384
#: De-lighting: AO rays per texel, the texels the fit samples, and its robust rounds.
_AO_SAMPLES = 32
_FIT_TEXELS = 200_000
_IRLS_ROUNDS = 3
_HUBER = 1.345
#: Added to AO before its log, so fully enclosed texels stay finite.
_AO_FLOOR = 0.05
#: Darker texels (luminance) carry no lighting to measure.
_DARK = 1e-4
_PADDING = 2
_TEXELS_AT_ONCE = 1 << 18


def _uv_name(obj: bpy.types.Object, mesh: bpy.types.Mesh, uv_map: object) -> str:
    if uv_map is None:
        layer = mesh.uv_layers.active
        if layer is None:
            raise ValueError(f"{obj.name!r} has no UV map: unwrap it first (agent.uv.unwrap)")
        return layer.name
    if not isinstance(uv_map, str) or mesh.uv_layers.get(uv_map) is None:
        names = ", ".join(layer.name for layer in mesh.uv_layers) or "none"
        raise ValueError(f"{obj.name!r} has no UV map {uv_map!r} (UV maps: {names})")
    return uv_map


def base_color_file(target: str) -> str:
    """The name of the file ``transfer`` writes the base colour of the mesh ``target`` to."""
    return f"{bpy.path.clean_name(f'{target}_base_color')}.png"


def _folder(out_dir: object) -> Path:
    if not isinstance(out_dir, str | Path) or not str(out_dir):
        raise ValueError(f"out_dir must be a folder path, not {out_dir!r}")
    return Path(bpy.path.abspath(str(out_dir)))


def _file_image(name: str, path: Path) -> bpy.types.Image:
    """Image ``name`` loading from ``path`` (an existing image of that name is pointed at it)."""
    image = bpy.data.images.get(name)
    if image is None:
        image = bpy.data.images.load(str(path), check_existing=False)
        image.name = name
    else:
        image.source = 'FILE'
        image.filepath = str(path)
        image.reload()
    settings = image.colorspace_settings
    assert settings is not None
    # A runtime enum (OpenColorIO's spaces): the stub lists only its static items.
    settings.name = 'sRGB'  # pyright: ignore[reportAttributeAccessIssue]
    return image


# ---------------------------------------------------------------------------------------------
# Transfer


@dataclass
class _Slot:
    pixels: F32 | None
    color: tuple[float, float, float]


def _source_colors(source: bpy.types.Object, mesh: bpy.types.Mesh) -> tuple[F32, list[_Slot]]:
    """
    What to bake from the source: per corner (u, v, material slot, 1), u and v in the UV map
    the slot's base-colour image reads, and per slot its image's pixels or flat colour.
    """
    found = [base_color(slot.material) for slot in source.material_slots] or [base_color(None)]
    counts = np.zeros(len(mesh.polygons), dtype=np.int32)
    materials = np.zeros(len(mesh.polygons), dtype=np.int32)
    mesh.polygons.foreach_get("loop_total", counts)
    mesh.polygons.foreach_get("material_index", materials)
    corner_slot = np.repeat(np.clip(materials, 0, len(found) - 1), counts)
    corner_uv = np.zeros((len(mesh.loops), 2), dtype=np.float32)
    read: dict[str, F32] = {}
    slots: list[_Slot] = []
    for index, color in enumerate(found):
        layer = uv_layer(mesh, color.uv_map) if color.image is not None else None
        if color.image is None or layer is None:
            slots.append(_Slot(None, color.color))
            continue
        if color.image.name not in read:
            read[color.image.name] = display_pixels(color.image)
        slots.append(_Slot(read[color.image.name], color.color))
        uv = np.zeros(len(mesh.loops) * 2, dtype=np.float32)
        layer.uv.foreach_get("vector", uv)
        where = corner_slot == index
        corner_uv[where] = uv.reshape(-1, 2)[where]
    values = np.column_stack((corner_uv, corner_slot.astype(np.float32), np.ones(len(corner_slot), np.float32)))
    return np.ascontiguousarray(values, dtype=np.float32), slots


def _transfer_material(target: bpy.types.Object, mesh: bpy.types.Mesh, image: bpy.types.Image,
                       uv_name: str) -> bpy.types.Material:
    """Material ``<target>_base_color`` showing ``image`` through ``uv_name``, as the target's only one."""
    name = f"{target.name}_base_color"
    material = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    material.use_nodes = True
    tree = material.node_tree
    assert tree is not None
    tree.nodes.clear()
    output = tree.nodes.new("ShaderNodeOutputMaterial")
    shader = tree.nodes.new("ShaderNodeBsdfPrincipled")
    texture = tree.nodes.new("ShaderNodeTexImage")
    coordinates = tree.nodes.new("ShaderNodeUVMap")
    assert isinstance(texture, bpy.types.ShaderNodeTexImage) and isinstance(coordinates, bpy.types.ShaderNodeUVMap)
    texture.image = image
    coordinates.uv_map = uv_name
    for node, x in ((coordinates, -700.0), (texture, -450.0), (shader, -100.0), (output, 250.0)):
        node.location = (x, 0.0)
    texture_in, texture_out, coordinates_out = texture.inputs, texture.outputs, coordinates.outputs
    shader_in, shader_out, output_in = shader.inputs, shader.outputs, output.inputs
    assert texture_in is not None and texture_out is not None and coordinates_out is not None
    assert shader_in is not None and shader_out is not None and output_in is not None
    _ = tree.links.new(coordinates_out["UV"], texture_in["Vector"])
    _ = tree.links.new(texture_out["Color"], shader_in["Base Color"])
    _ = tree.links.new(shader_out["BSDF"], output_in["Surface"])
    mesh.materials.clear()
    mesh.materials.append(material)
    mesh.polygons.foreach_set("material_index", np.zeros(len(mesh.polygons), dtype=np.int32))
    mesh.update()
    return material


@returns("base_color", "image", "material", "missed_texels")
def transfer(
    source: bpy.types.Object,
    target: bpy.types.Object,
    *,
    size: int = 2048,
    uv_map: str | None = None,
    out_dir: str,
    cage: float | str = "AUTO",
) -> dict[str, Any]:
    """
    Bake ``source``'s base colour into ``target``'s UV layout (a retopology of it): each texel
    takes the colour where a ray from the target's cage (its surface pushed out along its
    normals) back along the normal meets the source, read from that face's material's
    base-colour image (bilinear), or its flat colour where it has no image.
    The source's UVs are carried to each texel exactly, so the image is sampled once, at full
    resolution. Texels whose ray misses, and the space around the UV islands, take the nearest
    baked colour. ``target`` gets one material, ``<target>_base_color``, showing the result.

    :param size: Image width and height in pixels.
    :param uv_map: The target's UV map (default: its active one).
    :param out_dir: Folder the image is written to as ``<target>_base_color.png`` (8-bit sRGB;
        the name cleaned by ``bpy.path.clean_name``); the image ``<target>_base_color`` loads from
        it.
    :param cage: How far out rays start, in world units, or ``"AUTO"``: 1.25 x the farthest
        either surface gets from the other. Rays reach as far inside.
    :return: {"base_color": the PNG's path, "image", "material", "missed_texels": the share of
        the target's texels whose ray met nothing (filled from their neighbours)}.
    :raises TypeError: If either is not a mesh object.
    :raises ValueError: For bad arguments, ``target`` the same as ``source``, a mesh without
        faces, a missing UV map, Edit Mode, or when no ray meets the source.
    """
    source, _source_mesh = mesh_object(source, "source")
    target, target_mesh = mesh_object(target, "target")
    if source == target:
        raise ValueError(f"target is source ({source.name!r}): bake onto another mesh, such as its retopology")
    pixels_size = whole("size", size, low=1, high=_MAX_SIZE)
    extrusion = distance_arg(cage, "cage")
    folder = _folder(out_dir)
    uv_name = _uv_name(target, target_mesh, uv_map)

    with ExitStack() as cleanup:
        for obj in (source, target):
            obj.update_tag(refresh={'DATA'})
        depsgraph = bpy.context.evaluated_depsgraph_get()
        low, low_matrix = evaluated_mesh(target, depsgraph, cleanup)
        high, high_matrix = evaluated_mesh(source, depsgraph, cleanup)
        for obj, mesh in ((target, low), (source, high)):
            if not len(mesh.polygons):
                raise ValueError(f"{obj.name!r} has no faces")
        if low.uv_layers.get(uv_name) is None:
            raise ValueError(f"{target.name!r}'s modifiers drop its UV map {uv_name!r}")
        corner_colors, slots = _source_colors(source, high)
        if extrusion is None:
            extrusion = auto_cage(low, low_matrix, [(high, high_matrix)])
        baked = _agent.bake_mesh_maps(
            low, uv_name, pixels_size, pixels_size, ["COLOR", "MISSED"], low_matrix=low_matrix, high=high,
            high_matrix=high_matrix, cage_extrusion=extrusion, max_distance=2.0 * extrusion, colors=corner_colors,
            padding=0, uncovered=math.nan)

    shape = (pixels_size, pixels_size, 4)
    found = np.frombuffer(baked["COLOR"], dtype=np.float32).reshape(shape)
    missed = np.frombuffer(baked["MISSED"], dtype=np.float32).reshape(shape)
    hit = found[..., 3] > 0.0
    if not hit.any():
        raise ValueError(f"no ray from {target.name!r} met {source.name!r}: they do not overlap, or the cage "
                         f"({extrusion:g}) is too small")
    covered = missed[..., 3] > 0.0
    share = float((covered & (missed[..., 0] > 0.5)).sum()) / max(int(covered.sum()), 1)

    rgba = np.full(shape, np.nan, dtype=np.float32)
    slot_of = np.clip(np.rint(np.nan_to_num(found[..., 2])).astype(np.int64), 0, len(slots) - 1)
    for index, slot in enumerate(slots):
        where = hit & (slot_of == index)
        if not where.any():
            continue
        if slot.pixels is not None:
            rgba[where] = sample(slot.pixels, found[where][:, :2].astype(np.float64))
        else:
            rgba[where] = (*slot.color, 1.0)
    filled = np.frombuffer(_agent.uv_dilate(np.ascontiguousarray(rgba), pixels_size, pixels_size, 4,
                                            2 * pixels_size), dtype=np.float32).reshape(shape)

    name = f"{target.name}_base_color"
    path = write_png(folder / base_color_file(target.name), np.nan_to_num(filled), bit_depth=8)
    image = _file_image(name, path)
    material = _transfer_material(target, target_mesh, image, uv_name)
    return {"base_color": str(path), "image": image, "material": material, "missed_texels": share}


# ---------------------------------------------------------------------------------------------
# De-lighting


def _linear_of_bytes(values: F32) -> Floats:
    """``to_linear`` of an 8-bit image's values, of which there are only 256."""
    table = to_linear(np.arange(256, dtype=np.float32) * np.float32(1.0 / 255.0))
    return table[np.rint(values * 255.0).astype(np.uint8)]


def _sh8(n: Floats) -> Floats:
    """Real spherical harmonics of bands 1 and 2 (the constant left out), up to scale."""
    x, y, z = n[:, 0], n[:, 1], n[:, 2]
    return np.column_stack((y, z, x, x * y, y * z, 3.0 * z * z - 1.0, x * z, x * x - y * y))


def _huber_fit(design: Floats, values: Floats) -> Floats:
    """Least squares, then ``_IRLS_ROUNDS`` refits with Huber weights from the residuals."""
    weights = np.ones(len(values))
    beta = np.zeros(design.shape[1])
    for round_ in range(_IRLS_ROUNDS + 1):
        root = np.sqrt(weights)
        beta = np.linalg.lstsq(design * root[:, None], values * root, rcond=None)[0]
        if round_ == _IRLS_ROUNDS:
            break
        residual = values - design @ beta
        scale = 1.4826 * float(np.median(np.abs(residual - np.median(residual))))
        if scale <= 1e-12:
            break
        weights = np.minimum(1.0, _HUBER * scale / np.maximum(np.abs(residual), 1e-12))
    return beta


def _delight_image(obj: bpy.types.Object, image: object) -> tuple[bpy.types.Image, str | None]:
    if image is None:
        material = next((slot.material for slot in obj.material_slots if slot.material is not None), None)
        found = base_color(material)
        if found.image is None:
            raise ValueError(f"{obj.name!r}'s first material has no base-colour image: pass image=")
        return found.image, found.uv_map
    if not isinstance(image, str):
        raise TypeError(f"image must be an image name, not {image!r}")
    named = bpy.data.images.get(image)
    if named is None:
        raise ValueError(f"no image {image!r}{suggest(image, [i.name for i in bpy.data.images])}")
    return named, None


def _png_path(out: object) -> Path:
    if not isinstance(out, str | Path) or Path(out).suffix.lower() != ".png":
        raise ValueError(f"out must be the path of a .png file to write, not {out!r}")
    return Path(bpy.path.abspath(str(out)))


def _texel_segments(mesh: bpy.types.Mesh, uv_name: str, width: int, height: int) -> F32 | None:
    """Each texel's segment (the ``segment`` face attribute), row after row; None without one."""
    found = attribute(mesh, "segment")
    if not isinstance(found, bpy.types.IntAttribute) or found.domain != 'FACE':
        return None
    values = np.zeros(len(mesh.polygons), dtype=np.int32)
    found.data.foreach_get("value", values)
    counts = np.zeros(len(mesh.polygons), dtype=np.int32)
    mesh.polygons.foreach_get("loop_total", counts)
    corners = np.repeat(values, counts).astype(np.float32)
    drawn, _coverage = _agent.uv_rasterize(mesh, uv_name, corners, 1, width, height, padding=_PADDING)
    return np.frombuffer(drawn, dtype=np.float32)


def _unit(encoded: F32) -> Floats:
    """The unit normals of a normal map's texels (N x 4)."""
    normals = encoded[:, :3].astype(np.float64) * 2.0 - 1.0
    normals /= np.maximum(np.linalg.norm(normals, axis=1), 1e-12)[:, None]
    return normals


@returns("image", "filepath", "lighting_fit", "ao_exponent", nested={"lighting_fit": ("r2", "sh")})
def delight(
    obj: bpy.types.Object,
    *,
    image: str | None = None,
    uv_map: str | None = None,
    strength: float = 1.0,
    out: str | None = None,
) -> dict[str, Any]:
    """
    Take the lighting a generator painted into a base-colour texture back out, giving the
    albedo as image ``<image>_delit`` (the source image is left as it is).

    Each texel's world normal and ambient occlusion are baked from ``obj`` (native, no Cycles),
    and its luminance fitted as ``log Y = c[segment] + SH(n) . a + k * log(AO + 0.05)``: one
    lighting (second-order spherical harmonics and an AO exponent) for the whole object, and one
    constant per segment (the ``segment`` face attribute, if ``ingest.segment`` wrote one) for
    parts that differ in albedo. Least squares, refitted 3 times with Huber weights so that
    painted detail does not pull the lighting. The albedo is the colour divided by the fitted
    shading (to ``strength``), rescaled to keep the mean luminance, clamped to 0..1.

    :param image: The image to de-light (default: the base-colour image of ``obj``'s first
        material).
    :param uv_map: The UV map the image is laid out in (default: the one the material reads, else
        the active one).
    :param strength: How much of the fitted shading to take out (0: none, 1: all).
    :param out: A ``.png`` path to write the result to (8-bit sRGB); the image then loads from
        it. Without, it lives only in memory: pack or save it to keep it.
    :return: {"image", "filepath": the PNG written, or None, "lighting_fit": {"r2": the share of
        the log-luminance variance the fit explains, "sh": nine coefficients in the order 1, y,
        z, x, xy, yz, 3z^2 - 1, xz, x^2 - y^2 (the first 0: the constant is the albedo's)},
        "ao_exponent": k (0 where AO does not vary)}.
    :raises TypeError: If ``obj`` is not a mesh object.
    :raises ValueError: For bad arguments, a missing image or UV map, a mesh without faces, Edit
        Mode, or a UV layout covering too little of the image to fit.
    """
    obj, mesh = mesh_object(obj)
    with_faces(obj, mesh)
    source, material_uv = _delight_image(obj, image)
    power = number("strength", strength)
    path = None if out is None else _png_path(out)
    uv_name = _uv_name(obj, mesh, uv_map if uv_map is not None or material_uv is None else material_uv)
    pixels = display_pixels(source)
    height, width = pixels.shape[:2]

    with ExitStack() as cleanup:
        obj.update_tag(refresh={'DATA'})
        depsgraph = bpy.context.evaluated_depsgraph_get()
        low, matrix = evaluated_mesh(obj, depsgraph, cleanup)
        if low.uv_layers.get(uv_name) is None:
            raise ValueError(f"{obj.name!r}'s modifiers drop its UV map {uv_name!r}")
        baked = _agent.bake_mesh_maps(low, uv_name, width, height, ["AO", "WORLD_NORMAL"], low_matrix=matrix,
                                      samples=_AO_SAMPLES, padding=_PADDING, uncovered=math.nan)
        segments = _texel_segments(low, uv_name, width, height)

    # Texel by texel in 64 bits, but never the whole picture at once: a 4096 x 4096 one would take gigabytes.
    flat = pixels.reshape(-1, 4)
    linear_of = to_linear if source.is_float else _linear_of_bytes
    ao = np.frombuffer(baked.pop("AO"), dtype=np.float32)[::4].copy()
    normal_map = np.frombuffer(baked.pop("WORLD_NORMAL"), dtype=np.float32).reshape(-1, 4)
    covered = normal_map[:, 3] > 0.0
    parts = [np.s_[start:start + _TEXELS_AT_ONCE] for start in range(0, len(flat), _TEXELS_AT_ONCE)]
    usable = np.zeros(len(flat), dtype=np.bool_)
    total = 0.0
    for part in parts:
        here = covered[part]
        y = luminance(linear_of(flat[part][here, :3]))
        usable[part][here] = y > _DARK
        total += float(y.sum())
    texels = np.flatnonzero(usable)
    del usable
    if len(texels) < 64:
        raise ValueError(f"{obj.name!r}'s UV map {uv_name!r} covers too little of {source.name!r} to fit its lighting")
    before = total / np.count_nonzero(covered)

    rng = np.random.default_rng(0)
    if len(texels) > _FIT_TEXELS:
        texels = np.sort(rng.choice(texels, _FIT_TEXELS, replace=False))
    log_ao = np.log(ao[texels].astype(np.float64) + _AO_FLOOR)
    ao_mean = float(log_ao.mean())
    use_ao = float(log_ao.std()) > 1e-6
    of_segment = np.zeros(len(texels), dtype=np.int64) if segments is None else np.rint(segments[texels]).astype(np.int64)
    del segments
    groups, group_of = np.unique(of_segment, return_inverse=True)
    columns = [np.eye(len(groups))[group_of.ravel()], _sh8(_unit(normal_map[texels]))]
    if use_ao:
        columns.append((log_ao - ao_mean)[:, None])
    design = np.hstack(columns)
    values = np.log(luminance(linear_of(flat[texels, :3])))
    beta = _huber_fit(design, values)
    residual = values - design @ beta
    spread = float(((values - values.mean()) ** 2).sum())
    r2 = 1.0 - float((residual ** 2).sum()) / spread if spread > 0.0 else 0.0
    sh = beta[len(groups):len(groups) + 8]
    k = float(beta[-1]) if use_ao else 0.0

    # The shading of each texel that is covered or in the padding around the islands, then the colours without it.
    shading = np.full(len(flat), np.nan)
    after = 0.0
    for part in parts:
        reach = np.isfinite(normal_map[part][:, 0])
        shade = np.exp(power * (_sh8(_unit(normal_map[part][reach])) @ sh
                                + k * (np.log(ao[part][reach].astype(np.float64) + _AO_FLOOR) - ao_mean)))
        shading[part][reach] = shade
        inside = covered[part]
        after += float((luminance(linear_of(flat[part][inside, :3])) / shading[part][inside]).sum())
    after /= np.count_nonzero(covered)
    del normal_map, ao
    scale = before / after if after > 0.0 else 1.0
    for part in parts:
        reach = np.isfinite(shading[part])
        colours = linear_of(flat[part][reach, :3]) / shading[part][reach, None] * scale
        flat[part][reach, :3] = to_display(np.clip(colours, 0.0, 1.0))

    delit = color_image(f"{source.name}_delit", width, height)
    delit.pixels.foreach_set(flat.ravel())  # pyright: ignore[reportArgumentType] (takes any buffer)
    delit.update()
    if path is not None:
        _ = write_png(path, pixels, bit_depth=8)
        delit.source = 'FILE'
        delit.filepath = str(path)  # frees the buffer: it loads from the file
    return {
        "image": delit,
        "filepath": None if path is None else str(path),
        "lighting_fit": {"r2": r2, "sh": [0.0, *(float(c) for c in sh)]},
        "ao_exponent": k,
    }
