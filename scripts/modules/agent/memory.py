# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Where a file's memory goes, and getting it back.

``report`` measures it (loaded images, meshes, checkpoints, data nothing uses) without loading
anything. ``slim`` frees what costs nothing to lose: copies of one mesh, image or material become
one, data nothing uses is removed, and pixels that can be read from their file again are let go.
``shrink_textures`` gives up resolution: it writes smaller copies and points the images at them.
"""

from __future__ import annotations

import hashlib
import re
import sys
from collections import defaultdict
from collections.abc import Hashable, Iterable
from pathlib import Path
from typing import Any, cast

import bpy
import numpy as np

from ._file_summary import node_tree_fingerprint, settings_fingerprint
from ._numbers import shown, whole
from ._result import returns
from .checkpoint import list as list_checkpoints
from .image import read, write
from .scene_scale import dedupe_meshes

__all__ = (
    "report",
    "shrink_textures",
    "slim",
)

_MB = 1024.0 * 1024.0
#: ``Material.001`` is the name Blender gives a copy of ``Material``.
_COPY = re.compile(r"\.\d{3,}$")
#: Collections whose data-blocks are the interface's or always there, not the file's to clean.
_KEPT = frozenset({"screens", "window_managers", "workspaces", "scenes", "libraries", "texts", "brushes",
                   "palettes", "paint_curves", "linestyles", "masks", "movieclips", "all_ids"})


def _resident() -> float | None:
    """The process's memory in megabytes (its resident set); None where the system does not tell."""
    if sys.platform != "linux":
        return None
    try:
        text = Path("/proc/self/status").read_text(encoding="ascii")
    except OSError:
        return None
    found = re.search(r"^VmRSS:\s+(\d+) kB", text, re.MULTILINE)
    return round(int(found.group(1)) / 1024.0, 1) if found else None


def _pixels_bytes(image: bpy.types.Image) -> int:
    """What the image's loaded pixels take. Never asks an unloaded image its size: that would load it."""
    if not image.has_data:
        return 0
    size: Any = image.size
    return int(size[0]) * int(size[1]) * max(int(image.channels), 1) * (4 if image.is_float else 1)


#: Bytes of one value of each attribute type.
_TYPE_BYTES = {
    "FLOAT": 4, "INT": 4, "BOOLEAN": 1, "INT8": 1, "FLOAT2": 8, "FLOAT_VECTOR": 12, "FLOAT4": 16, "FLOAT_COLOR": 16,
    "BYTE_COLOR": 4, "INT16_2D": 4, "INT32_2D": 8, "QUATERNION": 16, "FLOAT4X4": 64, "STRING": 256,
}


def _mesh_bytes(mesh: bpy.types.Mesh) -> int:
    """What the mesh's arrays take when none is shared with another data-block."""
    sizes = {"POINT": len(mesh.vertices), "EDGE": len(mesh.edges), "FACE": len(mesh.polygons), "CORNER": len(mesh.loops)}
    # Edges, corner vertices and edges, and face offsets are listed apart from the attributes.
    named = {attribute.name for attribute in mesh.attributes}
    total = 4 * (sizes["FACE"] + 1)
    for name, count in ((".edge_verts", 2 * sizes["EDGE"]), (".corner_vert", sizes["CORNER"]),
                        (".corner_edge", sizes["CORNER"])):
        total += 0 if name in named else 4 * count
    for attribute in mesh.attributes:
        total += sizes.get(attribute.domain, 0) * _TYPE_BYTES.get(attribute.data_type, 4)
    keys = mesh.shape_keys
    if keys is not None:
        total += 12 * sizes["POINT"] * len(keys.key_blocks)
    return total


def _unused() -> list[bpy.types.ID]:
    """Data-blocks nothing uses and no fake user keeps: saving the file would leave them out."""
    found: list[bpy.types.ID] = []
    for prop in bpy.data.bl_rna.properties:
        if prop.type != 'COLLECTION' or prop.identifier in _KEPT:
            continue
        for block in getattr(bpy.data, prop.identifier):
            if (block.users == 0 and not block.use_fake_user and block.library is None
                    and not (isinstance(block, bpy.types.Image) and block.type in {'RENDER_RESULT', 'COMPOSITING'})):
                found.append(block)
    return found


@returns("resident_mb", "images_mb", "meshes_mb", "checkpoints_mb", "unused", "copies", "heaviest", "advice",
         nested={"copies": ("images", "materials"), "heaviest": ("type", "name", "mb", "detail")})
def report(*, top: int = 10) -> dict[str, Any]:
    """
    Where this Blender's memory goes. Reads sizes only: no image is loaded, no mesh evaluated.

    :param top: How many of the heaviest data-blocks to list.
    :return: ``resident_mb`` (the whole process; None where the system does not tell),
        ``images_mb`` (loaded pixels), ``meshes_mb`` (mesh arrays, as if none were shared),
        ``checkpoints_mb`` (``agent.checkpoint``), ``unused`` (data-blocks nothing uses, by type),
        ``copies`` (``{"images", "materials"}`` that ``slim`` would merge), ``heaviest``
        (``[{"type", "name", "mb", "detail"}]``) and ``advice`` (sentences naming the function
        that helps, most memory first).
    """
    top = whole(top, "top", low=0)
    blocks: list[tuple[int, str, str, str]] = []
    images = meshes = 0
    for image in bpy.data.images:
        size = _pixels_bytes(image)
        if size:
            images += size
            pixels: Any = image.size
            blocks.append((size, "IMAGE", image.name_full, (
                f"{pixels[0]} x {pixels[1]}, {image.channels} {'float' if image.is_float else 'byte'} channels")))
    for mesh in bpy.data.meshes:
        size = _mesh_bytes(mesh)
        meshes += size
        blocks.append((size, "MESH", mesh.name_full, f"{len(mesh.polygons)} faces, {mesh.users} users"))
    kept = sum(size for _name, size in list_checkpoints())
    unused: dict[str, int] = defaultdict(int)
    for block in _unused():
        unused[block.id_type] += 1
    copies = {"images": sum(len(group) - 1 for group in _image_copies()),
              "materials": sum(len(group) - 1 for group in _material_copies())}
    blocks.sort(key=lambda block: (-block[0], block[1], block[2]))
    advice: list[tuple[float, str]] = []
    if kept > 64 * _MB:
        advice.append((kept, "checkpoints hold much of it: agent.checkpoint.drop the ones you will not restore"))
    reloadable = sum(_pixels_bytes(image) for image in bpy.data.images if _reloadable(image))
    if reloadable > 16 * _MB:
        advice.append((reloadable, "loaded pixels can be read from their files again: agent.memory.slim()"))
    if copies["images"] or copies["materials"] or unused:
        advice.append((1.0, "copies and unused data can go: agent.memory.slim()"))
    large = [image for image in bpy.data.images if image.has_data and max(cast(Any, image.size)) > 4096]
    if large:
        advice.append((sum(_pixels_bytes(image) for image in large) * 0.75,
                       f"{len(large)} images are over 4096 pixels: agent.memory.shrink_textures(4096, out_dir=...)"))
    return {"resident_mb": _resident(), "images_mb": round(images / _MB, 2), "meshes_mb": round(meshes / _MB, 2),
            "checkpoints_mb": round(kept / _MB, 2), "unused": dict(sorted(unused.items())), "copies": copies,
            "heaviest": [{"type": kind, "name": name, "mb": round(size / _MB, 3), "detail": detail}
                         for size, kind, name, detail in blocks[:top]],
            "advice": [text for _weight, text in sorted(advice, key=lambda item: -item[0])]}


def _reloadable(image: bpy.types.Image) -> bool:
    """Its pixels are loaded, unchanged, and in a file or packed in this one."""
    if not image.has_data or image.is_dirty or image.source not in {'FILE', 'TILED'}:
        return False
    return image.packed_file is not None or Path(bpy.path.abspath(image.filepath, library=image.library)).exists()


def _image_key(image: bpy.types.Image) -> Hashable | None:
    """What two images must share to be the same picture, read the same way; None: leave it alone."""
    if image.source not in {'FILE', 'SEQUENCE', 'MOVIE', 'TILED'} or image.is_dirty or image.library is not None:
        return None
    if image.keys():
        return None  # Someone's own data hangs on it.
    if image.packed_file is not None:
        if image.source != 'FILE' or len(image.packed_files) != 1:
            return None
        content: Hashable = hashlib.blake2b(image.packed_file.data, digest_size=16).digest()
    elif image.filepath:
        content = str(Path(bpy.path.abspath(image.filepath)).resolve())
    else:
        return None
    colorspace: Any = image.colorspace_settings
    return (image.source, content, colorspace.name, image.alpha_mode, image.use_view_as_render, image.use_half_precision,
            image.use_deinterlace, image.use_fake_user)


def _material_key(material: bpy.types.Material) -> Hashable | None:
    if material.library is not None or material.override_library is not None or material.animation_data is not None:
        return None
    tree = material.node_tree
    if tree is not None and tree.animation_data is not None:
        return None
    return (_COPY.sub("", material.name), settings_fingerprint(material), node_tree_fingerprint(tree))


def _grouped(blocks: Iterable[Any], key: Any) -> list[list[Any]]:
    """The blocks alike under ``key``, in groups of two or more, the one to keep first."""
    groups: dict[Hashable, list[Any]] = defaultdict(list)
    for block in blocks:
        found = key(block)
        if found is not None:
            groups[found].append(block)
    # "Wood" before "Wood.001".
    return [sorted(group, key=lambda b: (bool(_COPY.search(b.name)), b.name)) for group in groups.values()
            if len(group) > 1]


def _image_copies() -> list[list[bpy.types.Image]]:
    return _grouped(bpy.data.images, _image_key)


def _material_copies() -> list[list[bpy.types.Material]]:
    # Only named as copies of one another: two materials set alike under names of their own are
    # often meant to change apart.
    named: dict[str, int] = defaultdict(int)
    for material in bpy.data.materials:
        named[_COPY.sub("", material.name)] += 1
    return _grouped((m for m in bpy.data.materials if named[_COPY.sub("", m.name)] > 1), _material_key)


def _merge(groups: Iterable[list[Any]], collection: Any) -> int:
    merged = 0
    for keep, *copies in groups:
        for copy in copies:
            copy.user_remap(keep)
            collection.remove(copy)
            merged += 1
    return merged


@returns("images_merged", "materials_merged", "meshes_shared", "unused_removed", "pixels_freed_mb", "before_mb", "after_mb")
def slim(*, images: bool = True, materials: bool = True, meshes: bool = True, unused: bool = True,
         pixels: bool = True) -> dict[str, Any]:
    """
    Free memory without changing how anything looks or renders.

    :param images: Make images read from the same file (or packed with the same bytes) in the same
        way one image.
    :param materials: Make a material and its untouched copies (``Wood``, ``Wood.001``) one.
    :param meshes: Make objects whose meshes are identical share one
        (``agent.scene_scale.dedupe_meshes``).
    :param unused: Remove data-blocks nothing uses. Saving the file would leave them out too; ones
        with a fake user, linked data, texts and brushes stay.
    :param pixels: Let go of loaded pixels that are unchanged and still in their file: they are
        read again when next needed.
    :return: ``{"images_merged", "materials_merged", "meshes_shared", "unused_removed",
        "pixels_freed_mb", "before_mb", "after_mb"}``: the last two are the process's resident
        memory (None where the system does not tell), which falls only as far as freed blocks
        go back to the system.
    """
    before = _resident()
    merged_images = _merge(_image_copies(), bpy.data.images) if images else 0
    # After the images, so materials that differed only by which copy they showed are alike now.
    merged_materials = _merge(_material_copies(), bpy.data.materials) if materials else 0
    shared = dedupe_meshes(bpy.data.objects) if meshes else 0
    removed = 0
    if unused:
        while blocks := _unused():  # What only an unused block used is unused next.
            bpy.data.batch_remove(blocks)
            removed += len(blocks)
    freed = 0
    if pixels:
        for image in bpy.data.images:
            if _reloadable(image):
                freed += _pixels_bytes(image)
                image.buffers_free()
    return {"images_merged": merged_images, "materials_merged": merged_materials, "meshes_shared": shared,
            "unused_removed": removed, "pixels_freed_mb": round(freed / _MB, 2), "before_mb": before,
            "after_mb": _resident()}


def _halved(pixels: np.ndarray) -> np.ndarray:
    """Each two by two pixels averaged; an odd last row or column is left out."""
    height, width = pixels.shape[0] // 2 * 2, pixels.shape[1] // 2 * 2
    p = pixels[:height, :width]
    return (p[0::2, 0::2] + p[1::2, 0::2] + p[0::2, 1::2] + p[1::2, 1::2]) * 0.25


@returns("shrunk", "skipped", "saved_mb", nested={"shrunk": ("name", "from", "to", "path"), "skipped": ("name", "reason")})
def shrink_textures(max_size: int, *, out_dir: str | Path, images: Iterable[bpy.types.Image | str] | None = None
                    ) -> dict[str, Any]:
    """
    Give images over ``max_size`` pixels smaller copies: each is halved until its longer side
    fits, written as a PNG in ``out_dir``, and the image pointed at it. The original files stay.

    :param images: Default: every image read from a file or packed.
    :return: ``{"shrunk": [{"name", "from", "to", "path"}], "skipped": [{"name", "reason"}],
        "saved_mb"}``: ``saved_mb`` is how much less the shrunk images take loaded.
    :raises ValueError: For an unknown image or a bad ``max_size``.
    """
    limit = whole(max_size, "max_size", low=1)
    if not isinstance(out_dir, (str, Path)) or not str(out_dir):  # pyright: ignore[reportUnnecessaryIsInstance]
        raise TypeError(f"out_dir must be a folder, not {shown(out_dir)}")
    folder = Path(bpy.path.abspath(str(out_dir))).absolute()
    chosen: list[bpy.types.Image] = []
    for item in bpy.data.images if images is None else images:
        found = bpy.data.images.get(item) if isinstance(item, str) else item
        if not isinstance(found, bpy.types.Image):
            raise ValueError(f"images: there is no image {shown(item)}")  # noqa: TRY004
        if images is not None or found.source == 'FILE':
            chosen.append(found)
    shrunk: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []
    saved = 0
    for image in chosen:
        loaded = image.has_data
        size: Any = image.size  # Loads it.
        width, height = int(size[0]), int(size[1])
        reason = ("linked from another file" if image.library is not None else
                  "tiled, a sequence or generated" if image.source != 'FILE' else
                  "not found" if width == 0 or height == 0 else
                  "has unsaved changes" if image.is_dirty else
                  "float pixels, which a PNG would clip" if image.is_float else None)
        if reason is None and max(width, height) <= limit:
            if not loaded:
                image.buffers_free()
            if images is None:
                continue
            reason = f"already {width} x {height}"
        if reason is not None:
            skipped.append({"name": image.name_full, "reason": reason})
            continue
        before = _pixels_bytes(image)
        # A byte image's pixels are its file's values: averaged as the image's mip levels are.
        pixels = read(image, origin="BOTTOM")
        while max(pixels.shape[:2]) > limit and min(pixels.shape[:2]) > 1:
            pixels = _halved(pixels)
        path = write(_free_name(folder, image), pixels if image.channels == 4 else pixels[..., :3], origin="BOTTOM")
        if image.packed_file is not None:
            image.unpack(method='REMOVE')
        image.filepath = str(path)
        image.reload()
        after = pixels.shape[0] * pixels.shape[1] * max(int(image.channels), 1)
        saved += before - after
        shrunk.append({"name": image.name_full, "from": [width, height], "to": [pixels.shape[1], pixels.shape[0]],
                       "path": str(path)})
    return {"shrunk": shrunk, "skipped": skipped, "saved_mb": round(saved / _MB, 2)}


def _free_name(folder: Path, image: bpy.types.Image) -> Path:
    """A file in ``folder`` named after the image that is not there yet."""
    stem = bpy.path.clean_name(Path(image.filepath).stem or image.name)
    path = folder / f"{stem}.png"
    count = 1
    while path.exists():
        path = folder / f"{stem}_{count}.png"
        count += 1
    return path
