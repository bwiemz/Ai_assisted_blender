# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Anime expressions drawn as textures: the eye's expression cells (``eye_cells``, packed into one
texture with ``agent.image.atlas``), a texture swap that shows one cell at a time
(``texture_swap``, ``show``), and overlays a shape key brings onto a head (``overlay``: blush,
gloom lines, a sweat drop, an anger mark, tears).

The toon look honours both: ``agent.toon`` samples the cell an object's index property picks,
in EEVEE and in its CPU view, and draws overlay slots flat in their image's colour, over hair at
50 % (``agent.toon.shade``). The toon contract carries the atlas and its layout for an engine.
"""

from __future__ import annotations

import inspect
import json
import math
from collections.abc import Mapping, Sequence
from typing import Any, cast

import bmesh
import bpy
import numpy as np
import numpy.typing as npt
from mathutils.bvhtree import BVHTree

from ._images import keep
from ._numbers import number, shown, whole
from ._result import returns
from .eyes import IRIS_RADIUS
from .eyes import texture as eye_texture
from .schema import suggest
from .toon import (
    DRAW_OVER_KEY,
    EXPRESSIONS_KEY,
    MAPPING_NODE,
    OVERLAY_KEY,
    _base_color_of,  # pyright: ignore[reportPrivateUsage]
    _drive_expression,  # pyright: ignore[reportPrivateUsage]
    _is_overlay,  # pyright: ignore[reportPrivateUsage]
    _json_record,  # pyright: ignore[reportPrivateUsage]
    settings_of,
)
from .toon import setup as toon_setup

__all__ = (
    "EYE_CELLS",
    "MAPPING_NODE",
    "MOST_CELLS",
    "OVERLAY_KINDS",
    "OVERLAY_UV",
    "eye_cells",
    "overlay",
    "show",
    "texture_swap",
)

#: The cells ``eye_cells`` makes, in order.
EYE_CELLS = ("NORMAL", "CLOSED", "CLOSED_HAPPY", "STAR", "HEART", "SWIRL", "WIDE", "TEARY")
#: The overlays ``overlay`` makes.
OVERLAY_KINDS = ("BLUSH", "SHADOW_LINES", "SWEAT", "ANGER_MARK", "TEARS")
#: The UV map overlays sample their images with (0..1 across each piece).
OVERLAY_UV = "OverlayUV"
#: Most cells a texture swap takes.
MOST_CELLS = 64

_LID: tuple[float, float, float] = (0.93, 0.66, 0.55)  # linear: a light skin
_LASH = np.array((0.04, 0.025, 0.03))
_OFFSET = 0.0005  # overlays float this far off the surface (metres, object space)
_GRID = 6  # quads along each side of an overlay piece
_OVERLAY_SIZE = 256
_MOST_SCALE = 4.0


# --- Eye cells --------------------------------------------------------------------------------


def _uv_grid(size: int) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Pixel centres in texture space: (v, u), rows bottom first."""
    centres = (np.arange(size, dtype=np.float64) + 0.5) / size
    v, u = np.meshgrid(centres, centres, indexing="ij")
    return v, u


def _lid(size: int, lid_color: npt.NDArray[np.float64], arch: float) -> npt.NDArray[np.float32]:
    """A closed eye: the lid all over, its lash line across, arching up (``arch`` > 0) or sagging."""
    v, u = _uv_grid(size)
    px = np.ones((size, size, 4), dtype=np.float64)
    px[..., :3] = lid_color
    x = (u - 0.5) / 0.46
    curve = 0.5 + arch * 0.12 * (1.0 - x * x)
    px[(np.abs(x) <= 1.0) & (np.abs(v - curve) <= 0.035), :3] = _LASH
    return px.astype(np.float32)


def _darkest(px: npt.NDArray[np.float32]) -> npt.NDArray[np.float64]:
    flat = px[..., :3].reshape(-1, 3).astype(np.float64)
    return flat[int(np.argmin(flat @ np.array((0.2126, 0.7152, 0.0722))))]


def _swirl(px: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
    """``px`` with a dark spiral over its iris: dizzy."""
    size = px.shape[0]
    v, u = _uv_grid(size)
    r = np.hypot(u - 0.5, v - 0.5)
    turn = np.mod(np.arctan2(v - 0.5, u - 0.5), 2.0 * math.pi) / (2.0 * math.pi)
    spacing = 0.075
    along = np.mod(r - spacing * turn, spacing)
    line = (r <= IRIS_RADIUS * 0.95) & (np.minimum(along, spacing - along) <= 0.012)
    out = px.copy()
    out[line, :3] = _darkest(px)
    return out


def _teary(px: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
    """``px`` with a wavering light along the bottom of its iris: about to cry."""
    size = px.shape[0]
    v, u = _uv_grid(size)
    r = np.hypot(u - 0.5, v - 0.5)
    wave = 0.5 - IRIS_RADIUS * 0.62 + 0.018 * np.sin(u * 38.0)
    band = (r <= IRIS_RADIUS * 0.92) & (np.abs(v - wave) <= 0.022)
    out = px.copy()
    out[band, :3] = (0.82, 0.9, 1.0)
    return out


def _colour(value: object, field: str) -> npt.NDArray[np.float64]:
    items: Sequence[object] = value if isinstance(value, Sequence) and not isinstance(value, str) else ()
    if len(items) not in (3, 4):
        raise TypeError(f"{field} must be 3 or 4 numbers (linear RGB(A)), not {shown(value)}")
    return np.array([number(c, f"{field}[{i}]", low=0.0, high=1.0) for i, c in enumerate(items[:3])])


@returns(*EYE_CELLS)
def eye_cells(size: int = 256, *, lid_color: Sequence[float] = _LID, **texture_args: Any
              ) -> dict[str, npt.NDArray[np.float32]]:
    """
    The eye's expression cells, for an expression atlas: ``EYE_CELLS`` in order, each
    ``agent.eyes.texture``'s kind of RGBA float32 (linear colour), ``size`` × ``size``, bottom row
    first (pack them with ``agent.image.atlas(cells, origin="BOTTOM")``, and save the atlas with
    its ``filepath`` and ``srgb=True``, as a colour texture is saved).

    - ``NORMAL``: ``agent.eyes.texture`` as ``texture_args`` give it.
    - ``CLOSED``: the lid (``lid_color``) with the lash line sagging across it (a relaxed lid);
      ``CLOSED_HAPPY``: the line arched (^).
    - ``STAR`` and ``HEART``: those pupils; ``WIDE``: a small pupil (shock).
    - ``SWIRL``: a dark spiral over the iris, without highlights (dizzy).
    - ``TEARY``: three more highlights and a wavering light along the iris's bottom.

    :param size: Width and height in pixels (4 to 8192).
    :param lid_color: The closed lid's colour, linear RGB(A).
    :param texture_args: ``agent.eyes.texture``'s keyword arguments but ``filepath`` (save the
        atlas instead, with ``srgb=True``); a cell's own pupil or highlights replace those given.
    :raises TypeError: For an argument of the wrong type, naming it.
    :raises ValueError: For a value out of range, naming it.
    """
    size = whole(size, "size", low=4, high=8192)
    lid = _colour(lid_color, "lid_color")
    if "filepath" in texture_args:
        raise ValueError("texture_args: eye_cells takes no filepath; save the atlas instead")
    args: dict[str, Any] = dict(texture_args)
    default_spots = cast(Sequence[tuple[float, float, float]],
                         inspect.signature(eye_texture).parameters["highlights"].default)
    spots = tuple(cast(Sequence[tuple[float, float, float]], args.get("highlights", default_spots)))

    def cell(**changes: Any) -> npt.NDArray[np.float32]:
        merged: dict[str, Any] = {**args, **changes}
        return eye_texture(size, **merged)

    return {
        "NORMAL": cell(),
        "CLOSED": _lid(size, lid, -1.0),
        "CLOSED_HAPPY": _lid(size, lid, 1.0),
        "STAR": cell(pupil_shape="STAR"),
        "HEART": cell(pupil_shape="HEART"),
        "SWIRL": _swirl(cell(highlights=())),
        "WIDE": cell(pupil_scale=0.12),
        "TEARY": _teary(cell(highlights=(*spots, (0.3, 0.62, 0.05), (0.7, 0.6, 0.04), (0.57, 0.3, 0.06)))),
    }


# --- Texture swap -----------------------------------------------------------------------------


def _mesh_object(value: object, field: str) -> bpy.types.Object:
    if not isinstance(value, bpy.types.Object) or not isinstance(value.data, bpy.types.Mesh):
        what = f"a {value.type} object" if isinstance(value, bpy.types.Object) else type(value).__name__
        raise TypeError(f"{field} must be a mesh object, not {what}")
    return value


def _layout(layout: object, columns: int, rows: int) -> dict[str, list[int]]:
    if not isinstance(layout, Mapping):
        raise TypeError(f"layout must map cell names to (column, row), not {type(layout).__name__}")
    cells = cast(Mapping[object, object], layout)
    if not cells:
        raise ValueError("layout must name at least one cell")
    if len(cells) > MOST_CELLS:
        raise ValueError(f"layout has {len(cells)} cells; a texture swap takes at most {MOST_CELLS}")
    out: dict[str, list[int]] = {}
    for name, cell in cells.items():
        if not isinstance(name, str) or not name:
            raise TypeError(f"layout: cell names must be non-empty strings, not {shown(name)}")
        pair: Sequence[object] = cell if isinstance(cell, Sequence) and not isinstance(cell, str) else ()
        if len(pair) != 2:
            raise TypeError(f"layout[{name!r}] must be a (column, row) pair, not {shown(cell)}")
        column = whole(pair[0], f"layout[{name!r}] column", low=0)
        row = whole(pair[1], f"layout[{name!r}] row", low=0)
        if column >= columns or row >= rows:
            raise ValueError(f"layout[{name!r}] = ({column}, {row}) is outside the {columns} x {rows} atlas")
        out[name] = [column, row]
    return out


def _atlas_image(obj: bpy.types.Object) -> str:
    """The image ``obj``'s base colour comes from: its toon settings', else its first material's."""
    settings = settings_of(obj)
    if settings is not None:
        found: object = settings.base_color
    else:
        found = _base_color_of(next((s.material for s in obj.material_slots
                                     if s.material is not None and not _is_overlay(s.material)), None))
    if isinstance(found, str):
        return found
    raise ValueError(f"obj: {obj.name!r} has no base colour image to swap cells of: give its material the atlas")


def _atlas_nodes(material: bpy.types.Material, image_name: str) -> list[bpy.types.Node]:
    """The image nodes of ``material`` that sample the atlas ``image_name``."""
    tree = material.node_tree
    if tree is None:
        return []
    return [node for node in tree.nodes if node.bl_idname == "ShaderNodeTexImage"
            and isinstance(image := getattr(node, "image", None), bpy.types.Image) and image.name == image_name]


def _map_material(material: bpy.types.Material, obj: bpy.types.Object, record: Mapping[str, Any]) -> None:
    """A Mapping node (``MAPPING_NODE``, driven to the picked cell) in front of the material's
    image nodes that sample the atlas."""
    tree = material.node_tree
    targets = _atlas_nodes(material, str(record["image"]))
    if tree is None or not targets:
        return
    mapping = tree.nodes.get(MAPPING_NODE)
    if mapping is None:
        mapping = tree.nodes.new("ShaderNodeMapping")
        mapping.name = MAPPING_NODE
        feeding = next((link.from_socket for link in tree.links
                        if link.to_socket == targets[0].inputs["Vector"]), None)
        if feeding is None:
            coordinates = tree.nodes.new("ShaderNodeUVMap")
            feeding = coordinates.outputs["UV"]
        _ = tree.links.new(feeding, mapping.inputs["Vector"])
    mapping.vector_type = 'POINT'  # pyright: ignore[reportAttributeAccessIssue]
    mapping.inputs["Scale"].default_value = (  # pyright: ignore[reportAttributeAccessIssue]
        1.0 / int(record["columns"]), 1.0 / int(record["rows"]), 1.0)
    for target in targets:
        _ = tree.links.new(mapping.outputs["Vector"], target.inputs["Vector"])
    _drive_expression(tree, obj, record)


def texture_swap(obj: bpy.types.Object, layout: Mapping[str, tuple[int, int]], *, columns: int, rows: int,
                 property: str = "expr_eye") -> None:
    """
    Show one cell at a time of ``obj``'s base colour image, an atlas laid out as ``layout`` says
    (``agent.image.atlas``'s second result): the int custom property ``obj[property]``, the
    cell's index in ``layout`` order (set to 0, the first), picks it through drivers on a
    Mapping node (``MAPPING_NODE``) in front of the image. A toon object's material
    (``agent.toon.setup``) is rebuilt with it and keeps it when set up again; any other
    material sampling the atlas gets one. ``show`` sets the property by the cell's name.

    The atlas comes from the toon settings' base colour, else the first material's Principled
    Base Color image. ``agent.toon.contract`` then carries it as ``ExpressionAtlas`` and the
    layout as ``expressions``.

    :param layout: Cell name -> (column, row), row 0 the top row; at most ``MOST_CELLS``.
    :param columns: The atlas's columns (1 to 64).
    :param rows: The atlas's rows (1 to 64).
    :param property: The custom property's name, a Python identifier.
    :raises TypeError: If ``obj`` is not a mesh object, or for an argument of the wrong type.
    :raises ValueError: For an empty or oversized layout, a cell outside the atlas, a bad
        property name, an object without a base colour image, or a material sampling the atlas
        that another object uses too (its Mapping node follows one object: give it a material of
        its own; LOD levels of ``obj`` may share it; materials the swap leaves alone may be
        shared). Nothing is changed then.
    """
    obj = _mesh_object(obj, "obj")
    columns = whole(columns, "columns", low=1, high=64)
    rows = whole(rows, "rows", low=1, high=64)
    cells = _layout(layout, columns, rows)
    if not isinstance(cast(object, property), str) or not property.isidentifier():
        raise ValueError(f"property must be a Python identifier, not {shown(property)}")
    record = {"property": property, "columns": columns, "rows": rows, "layout": cells, "image": _atlas_image(obj)}
    for material in {slot.material for slot in obj.material_slots
                     if slot.material is not None and not _is_overlay(slot.material)
                     and _atlas_nodes(slot.material, str(record["image"]))}:
        sharing = sorted(o.name for o in bpy.data.objects if o is not obj and not _level_of(o, obj)
                         and any(s.material is material for s in o.material_slots))
        if sharing:
            raise ValueError(f"obj: {obj.name!r}'s material {material.name!r} is used by "
                             f"{', '.join(map(repr, sharing))} too: its Mapping node can follow one object; "
                             "give it a material of its own")
    settings = settings_of(obj)
    old_record, old_value = obj.get(EXPRESSIONS_KEY), obj.get(property)
    obj[EXPRESSIONS_KEY] = json.dumps(record)
    obj[property] = 0
    rebuilt = False
    try:
        if settings is not None:
            _ = toon_setup(obj, settings)
            rebuilt = True
        for slot in obj.material_slots:
            if slot.material is not None and not _is_overlay(slot.material):
                _map_material(slot.material, obj, record)
    except BaseException:
        for key, value in ((EXPRESSIONS_KEY, old_record), (property, old_value)):
            if value is None:
                del obj[key]
            else:
                obj[key] = value
        if rebuilt:  # the toon material again as it was, without this swap's Mapping node
            _ = toon_setup(obj, settings)
        raise
    ui = obj.id_properties_ui(property)
    assert ui is not None
    ui.update(min=0, max=len(cells) - 1, soft_min=0, soft_max=len(cells) - 1,
              description=f"Expression cell: {', '.join(f'{k} {name}' for k, name in enumerate(cells))}")
    obj.update_tag()


def _level_of(other: bpy.types.Object, obj: bpy.types.Object) -> bool:
    """Whether ``other`` is an LOD level of ``obj`` (``agent.export.make_lods``: it shares its look)."""
    record = other.get("agent_lod")
    return record is not None and hasattr(record, "get") and record.get("of") == obj.name


def show(obj: bpy.types.Object, cell: str) -> None:
    """
    Show cell ``cell`` of ``obj``'s expression atlas (``texture_swap``): sets its index property
    and tags ``obj``, so the drivers move the Mapping node at the next depsgraph update.

    :raises TypeError: If ``obj`` is not a mesh object.
    :raises ValueError: If ``obj`` has no texture swap, or for a cell its layout does not name.
    """
    obj = _mesh_object(obj, "obj")
    record = _json_record(obj, EXPRESSIONS_KEY)
    if record is None:
        raise ValueError(f"obj: {obj.name!r} has no expression atlas: agent.expressions.texture_swap it first")
    names = list(cast(dict[str, Any], record["layout"]))
    if not isinstance(cast(object, cell), str) or cell not in names:
        raise ValueError(f"cell must be one of {', '.join(names)}, not {shown(cell)}"
                         f"{suggest(cell, names) if isinstance(cast(object, cell), str) else ''}")
    obj[str(record["property"])] = names.index(cell)
    obj.update_tag()


# --- Overlays ---------------------------------------------------------------------------------


def _overlay_pixels(kind: str, size: int = _OVERLAY_SIZE) -> npt.NDArray[np.float32]:
    """The default picture of overlay ``kind``: RGBA float32 (linear), bottom row first,
    transparent around it."""
    v, u = _uv_grid(size)
    px = np.zeros((size, size, 4), dtype=np.float64)

    def paint(where: npt.NDArray[np.bool_], colour: tuple[float, float, float]) -> None:
        px[where, :3] = colour
        px[where, 3] = 1.0

    if kind == "BLUSH":
        inside = ((u - 0.5) / 0.44) ** 2 + ((v - 0.5) / 0.38) ** 2
        paint(inside <= 1.0, (0.95, 0.36, 0.42))
        hatch = np.mod((u - 0.5) * 0.8 + (v - 0.5) * 0.6, 0.16)
        paint((inside <= 0.6) & (hatch <= 0.035), (0.8, 0.12, 0.2))
    elif kind == "SHADOW_LINES":
        for k in range(7):
            centre = 0.1 + k * 0.8 / 6
            end = 0.55 - 0.3 * abs(math.sin(k * 1.7))
            paint((np.abs(u - centre) <= 0.022) & (v >= end) & (v <= 0.96), (0.24, 0.2, 0.55))
    elif kind == "SWEAT":
        drop = (np.hypot(u - 0.5, v - 0.36) <= 0.28) | (
            (v >= 0.36) & (v <= 0.95) & (np.abs(u - 0.5) <= 0.28 * (0.95 - v) / 0.59))
        paint(drop, (0.12, 0.32, 0.7))
        inner = (np.hypot(u - 0.5, v - 0.37) <= 0.23) | (
            (v >= 0.37) & (v <= 0.86) & (np.abs(u - 0.5) <= 0.23 * (0.86 - v) / 0.49))
        paint(inner, (0.55, 0.8, 1.0))
        paint(((u - 0.42) / 0.05) ** 2 + ((v - 0.36) / 0.08) ** 2 <= 1.0, (1.0, 1.0, 1.0))
    elif kind == "ANGER_MARK":
        for cu, cv in ((0.08, 0.08), (0.92, 0.08), (0.08, 0.92), (0.92, 0.92)):
            ring = np.hypot(u - cu, v - cv)
            quadrant = ((u - 0.5) * (cu - 0.5) > 0.0) & ((v - 0.5) * (cv - 0.5) > 0.0)
            paint(quadrant & (ring >= 0.3) & (ring <= 0.39), (0.9, 0.04, 0.04))
    else:  # TEARS: a streak from the lid ending in a drop, a darker rim around a light middle
        paint(((np.abs(u - 0.5) <= 0.26) & (v >= 0.24) & (v <= 0.98)) | (np.hypot(u - 0.5, v - 0.22) <= 0.24),
              (0.12, 0.32, 0.7))
        paint(((np.abs(u - 0.5) <= 0.18) & (v >= 0.24) & (v <= 0.94)) | (np.hypot(u - 0.5, v - 0.22) <= 0.17),
              (0.55, 0.8, 1.0))
        paint((np.abs(u - 0.43) <= 0.05) & (v >= 0.3) & (v <= 0.86), (0.92, 0.97, 1.0))
    return px.astype(np.float32)


def _landmark_positions(head: bpy.types.Object, mesh: bpy.types.Mesh) -> dict[str, npt.NDArray[np.float64]]:
    raw = head.get("agent_landmarks")
    found: dict[str, int] = {}
    if raw is not None and hasattr(raw, "to_dict"):
        found = {str(k): int(v) for k, v in raw.to_dict().items()}
    elif isinstance(raw, dict):
        found = {str(k): int(v) for k, v in cast(dict[Any, Any], raw).items()}
    return {name: np.array(mesh.vertices[index].co, dtype=np.float64)
            for name, index in found.items() if 0 <= index < len(mesh.vertices)}


_NEEDS: dict[str, tuple[str, ...]] = {
    "BLUSH": ("eye_inner_L", "eye_outer_L", "eye_bottom_L", "mouth_corner_L",
              "eye_inner_R", "eye_outer_R", "eye_bottom_R", "mouth_corner_R"),
    "TEARS": ("eye_inner_L", "eye_outer_L", "eye_bottom_L", "eye_inner_R", "eye_outer_R", "eye_bottom_R"),
    "SHADOW_LINES": ("eye_inner_L", "eye_outer_L", "eye_top_L", "eye_inner_R", "eye_outer_R", "eye_top_R",
                     "brow_mid_L", "brow_mid_R", "forehead"),
    "SWEAT": ("eye_inner_L", "eye_outer_L", "eye_inner_R", "eye_outer_R", "brow_mid_L", "ear_top_L"),
    "ANGER_MARK": ("eye_inner_L", "eye_outer_L", "eye_inner_R", "eye_outer_R", "brow_mid_R", "forehead"),
}


def _pieces(kind: str, at: Mapping[str, npt.NDArray[np.float64]], scale: float
            ) -> list[tuple[npt.NDArray[np.float64], float, float]]:
    """Overlay ``kind``'s pieces on the head: (a point near its centre, width, height)."""
    eye = float(np.mean([np.linalg.norm(at[f"eye_outer_{s}"] - at[f"eye_inner_{s}"]) for s in ("L", "R")]))
    pieces: list[tuple[npt.NDArray[np.float64], float, float]] = []
    if kind == "BLUSH":
        for side in ("L", "R"):
            bottom, outer, mouth = at[f"eye_bottom_{side}"], at[f"eye_outer_{side}"], at[f"mouth_corner_{side}"]
            centre = np.array((0.5 * (bottom[0] + outer[0]), bottom[1], bottom[2] - 0.45 * (bottom[2] - mouth[2])))
            pieces.append((centre, 1.3 * eye * scale, 0.6 * eye * scale))
    elif kind == "TEARS":
        for side in ("L", "R"):
            bottom, outer = at[f"eye_bottom_{side}"], at[f"eye_outer_{side}"]
            height = eye * scale
            centre = np.array((0.7 * bottom[0] + 0.3 * outer[0], bottom[1], bottom[2] - 0.08 * eye - 0.5 * height))
            pieces.append((centre, 0.35 * eye * scale, height))
    elif kind == "SHADOW_LINES":
        brow = 0.5 * (at["brow_mid_L"] + at["brow_mid_R"])
        low = max(at["eye_top_L"][2], at["eye_top_R"][2]) + 0.15 * eye
        high = brow[2] + 0.8 * (at["forehead"][2] - brow[2])
        width = 0.9 * abs(at["eye_outer_L"][0] - at["eye_outer_R"][0]) * scale
        pieces.append((np.array((0.0, brow[1], 0.5 * (low + high))), width, max(high - low, 0.3 * eye) * scale))
    elif kind == "SWEAT":
        brow, ear = at["brow_mid_L"], at["ear_top_L"]
        centre = brow + 0.55 * (ear - brow)
        centre[2] = brow[2] + 0.4 * eye
        pieces.append((centre, 0.55 * eye * scale, 0.8 * eye * scale))
    else:  # ANGER_MARK
        brow, top = at["brow_mid_R"], at["forehead"]
        centre = np.array((1.1 * brow[0], 0.5 * (brow[1] + top[1]), brow[2] + 0.55 * (top[2] - brow[2])))
        pieces.append((centre, 0.8 * eye * scale, 0.8 * eye * scale))
    return pieces


class _Surface:
    """The head's surface (its basis, overlays left out) for placing overlays: nearest points,
    their face normals, UVs and the nearest vertex."""

    co: npt.NDArray[np.float64]  # vertex positions, object space
    verts: npt.NDArray[np.int64]  # each kept triangle's vertices
    loops: npt.NDArray[np.int64]  # each kept triangle's corners
    tree: BVHTree
    uv_maps: dict[str, npt.NDArray[np.float64]]  # name -> per-corner UVs

    def __init__(self, mesh: bpy.types.Mesh, overlay_slots: set[int]) -> None:
        mesh.calc_loop_triangles()
        count = len(mesh.loop_triangles)
        verts = np.empty(count * 3, dtype=np.int64)
        loops = np.empty(count * 3, dtype=np.int64)
        polygons = np.empty(count, dtype=np.int64)
        mesh.loop_triangles.foreach_get("vertices", verts)
        mesh.loop_triangles.foreach_get("loops", loops)
        mesh.loop_triangles.foreach_get("polygon_index", polygons)
        slots = np.zeros(len(mesh.polygons), dtype=np.int64)
        mesh.polygons.foreach_get("material_index", slots)
        kept = ~np.isin(slots[polygons], sorted(overlay_slots))
        co = np.empty(len(mesh.vertices) * 3, dtype=np.float64)
        mesh.vertices.foreach_get("co", co)
        self.co = co.reshape(-1, 3)
        self.verts = verts.reshape(-1, 3)[kept]
        self.loops = loops.reshape(-1, 3)[kept]
        if not len(self.verts):
            raise ValueError("head_obj has no faces to place an overlay on")
        self.tree = BVHTree.FromPolygons(self.co.tolist(), self.verts.tolist(), all_triangles=True)
        self.uv_maps = {}
        for layer in mesh.uv_layers:
            uv = np.empty(len(mesh.loops) * 2, dtype=np.float64)
            layer.uv.foreach_get("vector", uv)
            self.uv_maps[layer.name] = uv.reshape(-1, 2)

    def place(self, point: npt.NDArray[np.float64]) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], int]:
        """The nearest surface point to ``point``, its face normal and its triangle."""
        location, normal, index, _ = self.tree.find_nearest(point.tolist())
        if location is None or normal is None or index is None:
            raise ValueError("head_obj: no surface near an overlay")
        return np.array(location, dtype=np.float64), np.array(normal, dtype=np.float64), int(index)

    def weights(self, triangle: int, point: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        a, b, c = self.co[self.verts[triangle]]
        v0, v1, v2 = b - a, c - a, point - a
        d00, d01, d11 = v0 @ v0, v0 @ v1, v1 @ v1
        d20, d21 = v2 @ v0, v2 @ v1
        denominator = d00 * d11 - d01 * d01
        if abs(denominator) < 1e-20:
            return np.array((1.0, 0.0, 0.0))
        wb = (d11 * d20 - d01 * d21) / denominator
        wc = (d00 * d21 - d01 * d20) / denominator
        return np.clip(np.array((1.0 - wb - wc, wb, wc)), 0.0, 1.0)


def _frame(normal: npt.NDArray[np.float64]) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Right and up in the plane across ``normal``, as a viewer facing the surface sees them."""
    up = np.array((0.0, 0.0, 1.0)) - normal * normal[2]
    if float(np.linalg.norm(up)) < 1e-6:
        up = np.array((0.0, 1.0, 0.0)) - normal * normal[1]
    up /= np.linalg.norm(up)
    return np.asarray(np.cross(up, normal), dtype=np.float64), up


def _overlay_image(image: object, name: str, kind: str) -> bpy.types.Image:
    if image is None:
        pixels = _overlay_pixels(kind)
    elif isinstance(image, str):
        found = bpy.data.images.get(image)
        if found is None:
            raise ValueError(f"image: there is no image {image!r}{suggest(image, bpy.data.images.keys())}")
        return found
    elif isinstance(image, np.ndarray):
        pixels = np.asarray(image, dtype=np.float32)
        if pixels.ndim != 3 or pixels.shape[2] not in (3, 4) or min(pixels.shape[:2]) < 1:
            raise ValueError(f"image: pixels must be H x W x 3 or 4, not shape {pixels.shape}")
        if pixels.shape[2] == 3:
            pixels = np.concatenate([pixels, np.ones((*pixels.shape[:2], 1), dtype=np.float32)], axis=2)
    else:
        raise TypeError(f"image must be an image name, pixels or None, not {type(image).__name__}")
    height, width = pixels.shape[:2]
    made = bpy.data.images.new(name, width, height, alpha=True, float_buffer=True)
    made.pixels.foreach_set(cast(Sequence[float], cast(object, np.ascontiguousarray(pixels).ravel())))
    return keep(made)  # saved with the blend file


def _overlay_material(name: str, image: bpy.types.Image, kind: str) -> bpy.types.Material:
    """Flat colour where the image's alpha is at least 0.5, see-through elsewhere (EEVEE dithered)."""
    material = bpy.data.materials.new(name)
    material.use_nodes = True
    tree = material.node_tree
    assert tree is not None
    nodes, links = tree.nodes, tree.links
    nodes.clear()
    uv = nodes.new("ShaderNodeUVMap")
    uv.uv_map = OVERLAY_UV  # pyright: ignore[reportAttributeAccessIssue]
    picture = nodes.new("ShaderNodeTexImage")
    picture.image = image  # pyright: ignore[reportAttributeAccessIssue]
    picture.extension = 'CLIP'  # pyright: ignore[reportAttributeAccessIssue]
    clip = nodes.new("ShaderNodeMath")
    clip.operation = 'GREATER_THAN'  # pyright: ignore[reportAttributeAccessIssue]
    clip.inputs[1].default_value = 0.4999  # pyright: ignore[reportAttributeAccessIssue]
    flat = nodes.new("ShaderNodeEmission")
    clear = nodes.new("ShaderNodeBsdfTransparent")
    mix = nodes.new("ShaderNodeMixShader")
    output = nodes.new("ShaderNodeOutputMaterial")
    _ = links.new(uv.outputs["UV"], picture.inputs["Vector"])
    _ = links.new(picture.outputs["Color"], flat.inputs["Color"])
    _ = links.new(picture.outputs["Alpha"], clip.inputs[0])
    _ = links.new(clip.outputs["Value"], mix.inputs["Fac"])
    _ = links.new(clear.outputs["BSDF"], mix.inputs[1])
    _ = links.new(flat.outputs["Emission"], mix.inputs[2])
    _ = links.new(mix.outputs["Shader"], output.inputs["Surface"])
    material.surface_render_method = 'DITHERED'
    material[OVERLAY_KEY] = json.dumps({"image": image.name, "uv_map": OVERLAY_UV, "kind": kind})
    material[DRAW_OVER_KEY] = True
    return material


def overlay(head_obj: bpy.types.Object, kind: str, *, image: str | np.ndarray | None = None,
            scale: float = 1.0) -> str:
    """
    An expression overlay on a head (``agent.retopo.anime_head`` or a head fitted from it),
    brought in by a shape key: ``BLUSH`` (both cheeks), ``SHADOW_LINES`` (gloom lines down the
    forehead), ``SWEAT`` (a drop on the left temple), ``ANGER_MARK`` (on the right of the
    forehead) or ``TEARS`` (under both eyes).

    Its pieces are grids of quads added to the head's mesh, placed from ``agent_landmarks``,
    lying 0.5 mm off the surface, in a new material slot ``AgentOverlay_<head>_<kind>``: the
    image in UV map ``OVERLAY_UV``, flat and see-through where its alpha is under 0.5, drawn
    over hair (``agent.toon.DRAW_OVER_KEY``); ``agent.toon.setup`` leaves the slot alone. A head
    with no material slot first gets an empty one for its own faces, and a head with no UV map
    an empty ``UVMap``, so ``OVERLAY_UV`` is not the map its textures (or a later unwrap) use.
    Their corners in the head's other UV maps take the surface's UVs beneath them, and their
    vertices the nearest vertex's weights, so they follow the head's bones. In the basis each
    piece is collapsed to its centre (no area); in every other shape key it stays collapsed and
    moves as that key moves the surface under its centre, so a blush rides a cheek squint (keys
    added later leave it where it is). The key ``ovl_<kind>`` grows it to full size, one morph
    target for an engine. A head without shape keys gets a ``Basis`` first.

    :param image: The overlay's picture: an image's name, pixels (H x W x 3 or 4, linear RGBA,
        bottom row first) or None for the kind's own (a 256 px drawing); pixels become an image
        packed into the blend file.
    :param scale: The pieces' size, times the default (0.1 to 4).
    :return: The shape key's name, ``ovl_<kind>``.
    :raises TypeError: If ``head_obj`` is not a mesh object, or for an argument of the wrong type.
    :raises ValueError: For an unknown kind, a head without the landmarks the kind needs
        (naming ``agent_landmarks``), a kind the head already has, a head in Edit mode, or a bad
        image or scale. Nothing is changed then.
    """
    head = _mesh_object(head_obj, "head_obj")
    mesh = cast(bpy.types.Mesh, head.data)
    if head.mode == 'EDIT' or mesh.is_editmode:
        raise ValueError(f"head_obj: {head.name!r} is in Edit mode: leave it first (the overlay is added to its mesh)")
    if not isinstance(cast(object, kind), str) or kind.upper() not in OVERLAY_KINDS:
        raise ValueError(f"kind must be one of {', '.join(OVERLAY_KINDS)}, not {shown(kind)}")
    kind = kind.upper()
    size = number(scale, "scale", low=0.1, high=_MOST_SCALE)
    at = _landmark_positions(head, mesh)
    missing = [name for name in _NEEDS[kind] if name not in at]
    if missing:
        raise ValueError(f"head_obj: {head.name!r} lacks agent_landmarks {', '.join(missing)} that a {kind} "
                         "overlay is placed from (agent.retopo.anime_head records them)")
    key_name = f"ovl_{kind}"
    keys = mesh.shape_keys
    if keys is not None and key_name in keys.key_blocks:
        raise ValueError(f"kind: {head.name!r} already has the {key_name} overlay")
    sharing = sorted(o.name for o in bpy.data.objects if o.data is mesh and o is not head)
    if sharing:
        raise ValueError(f"head_obj: {head.name!r} shares its mesh with {', '.join(map(repr, sharing))}: "
                         "make it single user first")
    overlay_slots = {k for k, slot in enumerate(head.material_slots) if _is_overlay(slot.material)}
    surface = _Surface(mesh, overlay_slots)

    # Every piece's grid, placed on the surface: positions, normals, nearest triangles, and how
    # far each other shape key moves the surface under its centre.
    placed: list[_Piece] = []
    shifts = _key_shifts(mesh)
    steps = np.linspace(-0.5, 0.5, _GRID + 1)
    for hint, width, height in _pieces(kind, at, size):
        middle, normal, centre = surface.place(hint)
        weights = surface.weights(centre, middle)
        moves = {name: weights @ shift[surface.verts[centre]] for name, shift in shifts.items()}
        right, up = _frame(normal)
        middle = middle + normal * _OFFSET
        points, triangles = [], []
        for b in steps:
            for a in steps:
                location, face_normal, triangle = surface.place(middle + right * (a * width) + up * (b * height))
                points.append(location + face_normal * _OFFSET)
                triangles.append(triangle)
        placed.append((middle, np.array(points), triangles, moves))

    images_before, materials_before = set(bpy.data.images), set(bpy.data.materials)
    slots_before = list(mesh.materials)
    uv_maps_before = {layer.name for layer in mesh.uv_layers}
    had_keys = keys is not None
    count = len(mesh.vertices)
    try:
        picture = _overlay_image(image, f"AgentOverlay_{head.name}_{kind}", kind)
        material = _overlay_material(f"AgentOverlay_{head.name}_{kind}", picture, kind)
        if not mesh.materials:
            # The head's faces (material index 0) keep an empty slot of their own, as before.
            mesh.materials.append(None)
        slot = len(mesh.materials)
        mesh.materials.append(material)
        _add_pieces(head, mesh, surface, placed, slot)
        if not had_keys:
            _ = head.shape_key_add(name="Basis", from_mix=False)
        key = head.shape_key_add(name=key_name, from_mix=False)
        grown = np.empty(len(key.data) * 3, dtype=np.float64)
        key.data.foreach_get("co", grown)
        grown = grown.reshape(-1, 3)
        grown[count:] = np.vstack([points for _, points, _, _ in placed])
        key.data.foreach_set("co", grown.ravel())
        key.value = 0.0
    except BaseException:
        _undo_overlay(head, mesh, count, slots_before, uv_maps_before, had_keys, key_name)
        for made in set(bpy.data.materials) - materials_before:
            bpy.data.materials.remove(made)
        for made in set(bpy.data.images) - images_before:
            bpy.data.images.remove(made)
        raise
    mesh.update()
    head.update_tag()
    return key_name


#: An overlay piece placed on the head: its centre, its grid's points, the triangle under each,
#: and each other shape key's move of the surface under the centre (key name -> xyz).
_Piece = tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], list[int], dict[str, npt.NDArray[np.float64]]]


def _key_shifts(mesh: bpy.types.Mesh) -> dict[str, npt.NDArray[np.float64]]:
    """Each shape key's points minus its reference key's (V, 3), by key name; empty without keys."""
    keys = mesh.shape_keys
    if keys is None:
        return {}

    def points(block: bpy.types.ShapeKey) -> npt.NDArray[np.float64]:
        co = np.empty(len(block.data) * 3, dtype=np.float64)
        block.data.foreach_get("co", co)
        return co.reshape(-1, 3)

    reference = keys.reference_key
    base = points(reference)
    return {block.name: points(block) - base for block in keys.key_blocks if block != reference}


def _add_pieces(head: bpy.types.Object, mesh: bpy.types.Mesh, surface: _Surface, placed: Sequence[_Piece],
                slot: int) -> None:
    """The pieces' grids as faces in ``slot``, collapsed to their centres in every shape key and
    moved there as each key moves the surface under them."""
    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        shapes = list(bm.verts.layers.shape.items())
        deform = bm.verts.layers.deform.verify() if head.vertex_groups else None
        if not bm.loops.layers.uv.keys():  # the head's own faces keep a map of their own, first and active
            _ = bm.loops.layers.uv.new("UVMap")
        overlay_uv = bm.loops.layers.uv.get(OVERLAY_UV) or bm.loops.layers.uv.new(OVERLAY_UV)
        # The head's own UV maps: an overlay's corners take the UVs of the surface beneath.
        others = [(name, layer) for name, layer in bm.loops.layers.uv.items()
                  if name != OVERLAY_UV and name in surface.uv_maps]
        weights_of: dict[int, list[tuple[int, float]]] = {}
        side = _GRID + 1
        for middle, points, triangles, moves in placed:
            verts: list[bmesh.types.BMVert] = []
            corner_uvs: list[dict[str, npt.NDArray[np.float64]]] = []
            for point, triangle in zip(points, triangles, strict=True):
                vert = bm.verts.new(tuple(middle))
                for key_name, layer in shapes:
                    vert[layer] = tuple(middle + moves[key_name]) if key_name in moves else tuple(middle)
                weights = surface.weights(triangle, point)
                corners = surface.loops[triangle]
                corner_uvs.append({name: weights @ surface.uv_maps[name][corners] for name, _ in others})
                if deform is not None:
                    nearest = int(surface.verts[triangle][int(np.argmax(weights))])
                    if nearest not in weights_of:
                        weights_of[nearest] = [(g.group, g.weight) for g in mesh.vertices[nearest].groups]
                    for group, weight in weights_of[nearest]:
                        vert[deform][group] = weight
                verts.append(vert)
            for j in range(_GRID):
                for i in range(_GRID):
                    quad = (j * side + i, j * side + i + 1, (j + 1) * side + i + 1, (j + 1) * side + i)
                    face = bm.faces.new([verts[k] for k in quad])
                    face.material_index = slot
                    face.smooth = True
                    for loop, k in zip(face.loops, quad, strict=True):
                        loop[overlay_uv].uv = ((k % side) / _GRID, (k // side) / _GRID)
                        for name, layer in others:
                            loop[layer].uv = tuple(corner_uvs[k][name])
        bm.to_mesh(mesh)
    finally:
        bm.free()


def _undo_overlay(head: bpy.types.Object, mesh: bpy.types.Mesh, count: int,
                  slots: Sequence[bpy.types.Material | None], uv_maps: set[str], had_keys: bool,
                  key_name: str) -> None:
    """Take back what ``overlay`` added: its key (and a Basis it made), vertices, UV map and
    slots (``slots`` and ``uv_maps`` are the head's before the call)."""
    keys = mesh.shape_keys
    if keys is not None:
        if not had_keys:
            head.shape_key_clear()
        elif key_name in keys.key_blocks:
            head.shape_key_remove(keys.key_blocks[key_name])
    if len(mesh.vertices) > count:
        bm = bmesh.new()
        try:
            bm.from_mesh(mesh)
            bm.verts.ensure_lookup_table()
            bmesh.ops.delete(bm, geom=[v for v in bm.verts if v.index >= count], context='VERTS')
            bm.to_mesh(mesh)
        finally:
            bm.free()
    for layer in [layer for layer in mesh.uv_layers if layer.name not in uv_maps]:
        mesh.uv_layers.remove(layer)
    if len(mesh.materials) != len(slots):
        # clear and refill, not pop: pop leaves the object's slot count stale. (clear gives every face the first slot.)
        slot_of = np.zeros(len(mesh.polygons), dtype=np.int32)
        mesh.polygons.foreach_get("material_index", slot_of)
        mesh.materials.clear()
        for material in slots:
            mesh.materials.append(material)
        mesh.polygons.foreach_set("material_index", slot_of)
