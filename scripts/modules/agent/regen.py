# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false

"""
Part regeneration: when the local polish operators cannot fix a part, one paid image-to-3D call
regenerates it, and the result takes the part's place.

1. :func:`request` crops the concept to the part: the part as the model's camera, lined up with
   the concept view (``reference.align``), sees it, keyed out of the concept onto transparency
   with a margin, square and at least 1024 px, checked by ``agent.image.framing``. It calls no
   service.
2. The agent reserves the call with ``agent_spend_reserve`` (``tier`` 1, ``asset`` the hero's
   id, ``part``, ``loop``), makes it (``meshy_image_to_3d`` or ``tripo_make``, with the crop: the
   spend hook lets one reserved call through), downloads the mesh and records it with
   ``agent_spend_result``. A paid service only generates: the retopology, UVs, texture and
   skinning that follow all run here.
3. :func:`integrate` puts the downloaded mesh in the part's place, in one transaction.
"""

from __future__ import annotations

__all__ = ("integrate", "request")

import math
from collections.abc import Iterable, Sequence
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import _agent
import bmesh
import bpy
import numpy as np
import numpy.typing as npt
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

from ._numbers import number, shown, whole
from ._outline import outline_off
from ._result import returns
from .checkpoint import transaction
from .image import framing
from .image import write as image_write
from .ingest._colors import base_color, display_pixels, sample, uv_layer
from .ingest.prep import FORMATS, clean, import_mesh
from .ingest.texture import transfer
from .parts import GROUP_PREFIX, PART_ATTRIBUTE, check_name, names, stamp
from .parts import _ids as _part_ids  # pyright: ignore[reportPrivateUsage]  (parts' checked read of the face ids)
from .reference import (
    _foreground,  # pyright: ignore[reportPrivateUsage] (keys the concept's background as align does)
    _objects,  # pyright: ignore[reportPrivateUsage] (objects or names, as align takes them)
    _pixels,  # pyright: ignore[reportPrivateUsage] (the concept read as align reads it)
    _turned,  # pyright: ignore[reportPrivateUsage] (align's camera turn)
    _view_name,  # pyright: ignore[reportPrivateUsage] (align's view names)
    align,
)
from .retopo import quad_remesh
from .snapshot import (
    _draw_gbuffer,  # pyright: ignore[reportPrivateUsage] (draws the part in the crop's own framing)
    _look,  # pyright: ignore[reportPrivateUsage] (align's camera)
    _resolve,  # pyright: ignore[reportPrivateUsage] (the objects align draws)
    _world_bounds,  # pyright: ignore[reportPrivateUsage] (align's framing)
)
from .texture._png import write_png
from .uv import set_texel_density, texel_density, unwrap

Floats = npt.NDArray[np.float64]
Ints = npt.NDArray[np.int64]

#: The spend tier of a part regeneration: Tier 1, hero parts (at most 3 part calls per hero).
TIER = 1

_ALIGN_SIZE = 512  # align's silhouette renders: the crop is mapped through them
_LEAST_CROP = 1024
_MOST_CROP = 2048
_ICP_ROUNDS = 30
_MOST_RINGS = 16
_MOST_FACES = 1_000_000
_SEEDS = 3  # QuadriFlow seeds tried before giving up
_RAISES = 4  # times a remesh that lost its open edge is redone with more faces
_UNWRAP_SIZE = 2048
_DEFAULT_TEXTURE = 2048  # the body's texture size when it has no base-colour image
_LEAST_TEXTURE = 64
_MOST_TEXTURE = 8192
_PADDING = 8


# ---------------------------------------------------------------------------------------------
# The request


@dataclass(frozen=True)
class _Mapping:
    """Between the aligned camera's view plane (object-free units) and the concept's pixels (as fitted)."""

    scale: float
    offset: tuple[float, float]
    reach: float  # half the framed width, in view units
    size: int  # align's render size

    def to_concept(self, u: Floats, v: Floats) -> tuple[Floats, Floats]:
        x = (u / self.reach + 1.0) * self.size / 2.0
        y = (1.0 - v / self.reach) * self.size / 2.0
        return self.scale * x + self.offset[0], self.scale * y + self.offset[1]

    def to_view(self, x: float, y: float) -> tuple[float, float]:
        px = (x - self.offset[0]) / self.scale
        py = (y - self.offset[1]) / self.scale
        return (2.0 * px / self.size - 1.0) * self.reach, (1.0 - 2.0 * py / self.size) * self.reach


def _part_id(obj: bpy.types.Object, part: str) -> int | None:
    return next((pid for pid, name in names(obj).items() if name == part), None)


def _part_faces(obj: bpy.types.Object, part: str) -> Ints:
    """
    The faces of mesh object ``obj`` in ``part`` (none when its table does not name it).

    :raises ValueError: For part ids (``agent_part``) that are not an integer face attribute.
    """
    pid = _part_id(obj, part)
    if pid is None:
        return np.zeros(0, dtype=np.int64)
    return np.flatnonzero(_part_ids(cast(bpy.types.Mesh, obj.data)) == pid).astype(np.int64)


def _faceless(part: str, objs: Sequence[bpy.types.Object]) -> str:
    return (f"part {part!r} holds no faces on {', '.join(repr(o.name) for o in objs)}: its part table names it, "
            "but no face is stamped with it")


def _png_path(out: object, part: str) -> Path:
    if out is None:
        return Path(bpy.app.tempdir or ".") / f"regen_{part}.png"
    if not isinstance(out, str | Path):
        raise TypeError(f"out must be the path of a .png file to write, not {shown(out)}")
    path = Path(bpy.path.abspath(str(out)))
    if path.suffix.lower() != ".png":
        raise ValueError(f"out must be the path of a .png file to write, not {str(out)!r}")
    return path


def _part_points(obj: bpy.types.Object, part: str, depsgraph: bpy.types.Depsgraph) -> Floats:
    """The world positions of the vertices of ``obj``'s faces in ``part``, as evaluated."""
    pid = _part_id(obj, part)
    evaluated = obj.evaluated_get(depsgraph)
    mesh = evaluated.to_mesh()
    try:
        if mesh is None:
            return np.zeros((0, 3))
        found = cast(object, mesh.attributes.get(PART_ATTRIBUTE))
        if not isinstance(found, bpy.types.IntAttribute) or found.domain != 'FACE':
            raise ValueError(f"{obj.name!r}'s modifiers drop its part ids ({PART_ATTRIBUTE!r})")
        ids = np.zeros(len(mesh.polygons), dtype=np.int32)
        found.data.foreach_get("value", ids)
        counts = np.zeros(len(mesh.polygons), dtype=np.int32)
        mesh.polygons.foreach_get("loop_total", counts)
        corner_verts = np.zeros(len(mesh.loops), dtype=np.int32)
        mesh.loops.foreach_get("vertex_index", corner_verts)
        chosen = np.unique(corner_verts[np.repeat(ids == pid, counts)])
        co = np.zeros(len(mesh.vertices) * 3)
        mesh.vertices.foreach_get("co", co)
        matrix = np.array(evaluated.matrix_world, dtype=np.float64)
        return co.reshape(-1, 3)[chosen] @ matrix[:3, :3].T + matrix[:3, 3]
    finally:
        evaluated.to_mesh_clear()


def _crop_projection(projection: Matrix, mapping: _Mapping, x0: float, y0: float, side: float) -> Matrix:
    """An orthographic projection whose frame is the concept square at ``(x0, y0)``, ``side`` wide."""
    u0, top = mapping.to_view(x0, y0)
    u1, bottom = mapping.to_view(x0 + side, y0 + side)
    return Matrix((
        (2.0 / (u1 - u0), 0.0, 0.0, -(u1 + u0) / (u1 - u0)),
        (0.0, 2.0 / (top - bottom), 0.0, -(top + bottom) / (top - bottom)),
        (projection[2][0], projection[2][1], projection[2][2], projection[2][3]),
        (0.0, 0.0, 0.0, 1.0),
    ))


def _part_mask(drawn: Sequence[bpy.types.Object], depsgraph: bpy.types.Depsgraph, view_matrix: Matrix,
               projection: Matrix, size: int, part: str) -> npt.NDArray[np.bool_]:
    """Where ``part`` shows (in front of everything else), top row first."""
    buffer = _draw_gbuffer(drawn, depsgraph, view_matrix, projection, size, (PART_ATTRIBUTE,))
    mask = np.zeros((size, size), dtype=np.bool_)
    for index, name in enumerate(buffer.names):
        drawn_obj = bpy.data.objects[name]  # a curve or text is drawn too, and holds no parts
        pid = _part_id(drawn_obj, part) if drawn_obj.type == 'MESH' else None
        values = buffer.attribute(index, PART_ATTRIBUTE) if pid is not None else None
        if values is not None:
            mask |= np.nan_to_num(values, nan=-1.0) == pid
    return mask[::-1]


def _resample(pixels: npt.NDArray[np.float32], figure: npt.NDArray[np.bool_], x0: float, y0: float, side: float,
              size: int) -> npt.NDArray[np.float32]:
    """
    The concept (top row first) over the square at ``(x0, y0)``, ``side`` pixels wide, as ``size``
    pixels a side: bilinear, transparent outside it, and its background (not ``figure``) clear.
    """
    height, width = figure.shape
    centres = (np.arange(size, dtype=np.float64) + 0.5) * (side / size) - 0.5
    gx, gy = np.meshgrid(x0 + centres, y0 + centres)
    padded = np.zeros((height + 2, width + 2, 4), dtype=np.float32)
    padded[1:-1, 1:-1] = pixels
    x = np.clip(gx + 1.0, 0.0, width + 1.0)
    y = np.clip(gy + 1.0, 0.0, height + 1.0)
    xa = np.minimum(np.floor(x).astype(np.int64), width)
    ya = np.minimum(np.floor(y).astype(np.int64), height)
    fx = (x - xa)[..., None].astype(np.float32)
    fy = (y - ya)[..., None].astype(np.float32)
    crop = ((padded[ya, xa] * (1 - fx) + padded[ya, xa + 1] * fx) * (1 - fy)
            + (padded[ya + 1, xa] * (1 - fx) + padded[ya + 1, xa + 1] * fx) * fy)
    column = np.floor(gx + 0.5).astype(np.int64)
    row = np.floor(gy + 0.5).astype(np.int64)
    inside = (column >= 0) & (column < width) & (row >= 0) & (row < height)
    keyed = np.zeros((size, size), dtype=np.bool_)
    keyed[inside] = figure[row[inside], column[inside]]
    crop[..., 3] *= keyed
    return crop.astype(np.float32)


@returns("crop", "bbox", "framing", "tier", "part", "yaw", "iou")
def request(objects: bpy.types.Object | Iterable[bpy.types.Object | str], part: str,
            concept: str | Path | npt.ArrayLike, *, view: str = "front", margin: float = 0.12,
            origin: str | None = None, out: str | None = None, yaw_range: float = 15.0,
            steps: int = 31) -> dict[str, Any]:
    """
    The input for regenerating ``part`` with a paid image-to-3D call: the part cut out of the
    concept. The model's camera is lined up with the concept view (``reference.align``: turned
    about +Z, scaled and moved onto the concept's figure); the part's vertices, seen through it,
    give its box on the concept; the crop is the square about that box, ``margin`` of its larger
    side wider on every side, and holds the concept's pixels where the part shows (in front of
    everything else, as the model is drawn), transparent elsewhere and over the concept's
    background. It is written as a PNG at least 1024 pixels a side (at most 2048) and checked by
    ``agent.image.framing``, as the spend gate will check it. No service is called, and the scene
    is not changed. A part :func:`integrate` would refuse whatever the regeneration (any part of a
    hero's own mesh; one meeting the rest along more than one loop) is refused first, before any
    money is spent on it.

    :param objects: The asset's objects (or names), drawn together, as ``align`` draws them.
    :param part: The part (on at least one of them).
    :param concept: The concept's image of ``view``: a file, or an array in ``origin`` order.
    :param view: The view the concept shows ("side" means "right").
    :param margin: The space around the part on every side, as a share of its larger side (0 to 1).
    :param origin: Row order of ``concept`` when it is an array: 'TOP' or 'BOTTOM'.
    :param out: The PNG to write (default ``regen_<part>.png`` in Blender's temporary folder).
    :param yaw_range: The most ``align`` turns the model either way, in degrees (0 to 180); 0 holds
        the view straight on, at one render, for a concept drawn without a turn.
    :param steps: How many turns ``align`` tries (1 to 721) when ``yaw_range`` is above 0.
    :return: ``crop`` (the PNG's path); ``bbox`` (the part's box on the concept, ``[x0, y0, x1,
        y1]`` in pixels, top row first); ``framing`` (``agent.image.framing`` of the crop);
        ``tier`` (:data:`TIER`, to reserve the call under); ``part``; ``yaw`` and ``iou`` (the
        alignment's turn and its silhouette IoU: a poor one crops other parts of the concept in).
    :raises TypeError: For arguments of the wrong type.
    :raises ValueError: For a part none of the objects has (or holds no faces on), one
        :func:`integrate` would refuse, a bad margin, view, ``out``, ``yaw_range`` or ``steps``, a
        concept that cannot be read, or a part too small to see on it.
    """
    objs = _objects(cast(Any, objects))
    label = check_name(part)
    holders = [obj for obj in objs if obj.type == 'MESH' and _part_id(obj, label) is not None]
    if not holders:
        raise ValueError(f"part {label!r} is on none of {', '.join(repr(o.name) for o in objs)}")
    named = holders
    holders = [obj for obj in named if len(_part_faces(obj, label))]
    if not holders:
        raise ValueError(_faceless(label, named))
    for holder in holders:
        why = _refusal(holder, label)
        if why is not None:
            raise ValueError(why)
    gap = number(margin, "margin", low=0.0, high=1.0)
    turn = number(yaw_range, "yaw_range", low=0.0, high=180.0)
    count = whole(steps, "steps", low=1, high=721)
    name = _view_name(view)
    path = _png_path(out, label)
    fitted = align(objs, cast(Any, concept), name, yaw_range=turn, steps=count if turn > 0.0 else 1,
                   size=_ALIGN_SIZE, origin=origin)
    pixels = _pixels(cast(Any, concept), origin or "TOP")
    if fitted["mirrored"]:
        pixels = np.ascontiguousarray(pixels[:, ::-1])
    figure = _foreground(pixels, "AUTO", 0.08)

    depsgraph = bpy.context.evaluated_depsgraph_get()
    drawn = _resolve(objs)
    centre, radius = _world_bounds(drawn, depsgraph)
    direction, up = _turned(name, float(fitted["yaw"]))
    view_matrix, projection = _look(direction, up, centre, radius)
    mapping = _Mapping(float(fitted["scale"]), (float(fitted["offset"][0]), float(fitted["offset"][1])),
                       1.0 / float(projection[0][0]), _ALIGN_SIZE)
    with ExitStack() as cleanup:
        hidden = [outline_off(obj, cleanup) for obj in drawn]  # every outline, not just up to the first
        if any(hidden):
            depsgraph = bpy.context.evaluated_depsgraph_get()
        points = np.concatenate([_part_points(obj, label, depsgraph) for obj in holders])
        matrix = np.array(view_matrix, dtype=np.float64)
        seen = points @ matrix[:3, :3].T + matrix[:3, 3]
        xs, ys = mapping.to_concept(seen[:, 0], seen[:, 1])
        box = [float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())]
        side = max(box[2] - box[0], box[3] - box[1]) * (1.0 + 2.0 * gap)
        if side < 1.0:
            raise ValueError(f"part {label!r} covers under a pixel of the concept in the {name} view")
        size = min(_MOST_CROP, max(_LEAST_CROP, math.ceil(side)))
        x0 = (box[0] + box[2] - side) / 2.0
        y0 = (box[1] + box[3] - side) / 2.0
        mask = _part_mask(drawn, depsgraph, view_matrix, _crop_projection(projection, mapping, x0, y0, side), size,
                          label)
    crop = _resample(pixels, figure, x0, y0, side, size)
    crop[..., 3] *= mask
    if fitted["mirrored"]:
        crop = np.ascontiguousarray(crop[:, ::-1])
        width = pixels.shape[1]
        box = [width - box[2], box[1], width - box[0], box[3]]
    written = image_write(path, crop, origin="TOP")
    return {"crop": str(written), "bbox": [round(v, 2) for v in box], "framing": framing(written), "tier": TIER,
            "part": label, "yaw": float(fitted["yaw"]), "iou": float(fitted["iou"])}


# ---------------------------------------------------------------------------------------------
# Integration


@dataclass
class _Old:
    """The part as it was, in object space, read before anything changes."""

    faces: Ints  # its faces
    opening: Ints | None  # its border with the rest, in the order its faces run along it; None: none
    co: Floats  # every vertex's position
    normals: Floats  # every vertex's shading normal (its corners' mean)
    inside: Floats  # per opening vertex, the part's shading normal there (its corners' mean)
    outside: tuple[Ints, Ints, Floats]  # the rest's corners at the opening: face, vertex, shading normal
    rim: Ints  # the vertices outside the part next to the opening
    triangles: Ints  # the part's corner triangles, by vertex
    uvs: dict[str, Floats]  # per UV map but the active one, the part's corner triangles' UVs
    weights: dict[str, Floats]  # per vertex group (not the parts'), each vertex's weight
    keys: dict[str, Floats]  # per shape key, each vertex's offset from its position
    colors: Floats | None  # per opening vertex, the base colour (display RGBA) of the rest there
    smooth: bool  # whether its faces were shaded smooth


def _unit(vectors: Floats) -> Floats:
    lengths = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return vectors / np.maximum(lengths, 1e-12)


def _polygons(mesh: bpy.types.Mesh, faces: Ints | None = None) -> list[list[int]]:
    """The vertices of each face (of ``faces``, default all), in order."""
    starts = np.zeros(len(mesh.polygons), dtype=np.int64)
    counts = np.zeros(len(mesh.polygons), dtype=np.int64)
    mesh.polygons.foreach_get("loop_start", starts)
    mesh.polygons.foreach_get("loop_total", counts)
    corner_verts = np.zeros(len(mesh.loops), dtype=np.int64)
    mesh.loops.foreach_get("vertex_index", corner_verts)
    chosen = range(len(starts)) if faces is None else faces.tolist()
    return [corner_verts[starts[f]:starts[f] + counts[f]].tolist() for f in chosen]


def _co(mesh: bpy.types.Mesh) -> Floats:
    co = np.zeros(len(mesh.vertices) * 3)
    mesh.vertices.foreach_get("co", co)
    return co.reshape(-1, 3)


def _vertex_normals(mesh: bpy.types.Mesh) -> Floats:
    """Each vertex's shading normal: its corners' normals, averaged."""
    normals = np.zeros(len(mesh.loops) * 3)
    mesh.corner_normals.foreach_get("vector", normals)
    verts = np.zeros(len(mesh.loops), dtype=np.int64)
    mesh.loops.foreach_get("vertex_index", verts)
    summed = np.zeros((len(mesh.vertices), 3))
    np.add.at(summed, verts, normals.reshape(-1, 3))
    return _unit(summed)


def _chains(after: dict[int, int], what: str) -> list[list[int]]:
    """The closed loops ``after`` (vertex to the next) makes, else a ValueError naming ``what``."""
    loops: list[list[int]] = []
    seen: set[int] = set()
    for start in after:
        if start in seen:
            continue
        chain: list[int] = []
        vert: int | None = start
        while vert is not None and vert not in seen:
            seen.add(vert)
            chain.append(vert)
            vert = after.get(vert)
        if vert != start:
            raise ValueError(f"{what} is not closed (it runs into the mesh's own edge near vertex {start})")
        loops.append(chain)
    return loops


def _rest_colors(mesh: bpy.types.Mesh, bm: bmesh.types.BMesh, opening: list[int],
                 in_part: npt.NDArray[np.bool_]) -> Floats:
    """The base colour (display RGBA) of the faces outside the part at each opening vertex, averaged."""
    read: dict[str, npt.NDArray[np.float32]] = {}
    colors = np.zeros((len(opening), 4))
    for j, index in enumerate(opening):
        found: list[Floats] = []
        for corner in bm.verts[index].link_loops:
            face = corner.face
            if in_part[face.index]:
                continue
            material = cast(bpy.types.Material | None, mesh.materials[face.material_index]) \
                if face.material_index < len(mesh.materials) else None
            color = base_color(material)
            layer = uv_layer(mesh, color.uv_map) if color.image is not None else None
            corner_uv = None if layer is None else bm.loops.layers.uv.get(layer.name)
            if color.image is None or corner_uv is None:
                found.append(np.array([*color.color, 1.0]))
                continue
            if color.image.name not in read:
                read[color.image.name] = display_pixels(color.image)
            uv = np.array([corner[corner_uv].uv[:]], dtype=np.float64)
            found.append(sample(read[color.image.name], uv)[0])
        colors[j] = np.mean(found, axis=0) if found else (1.0, 1.0, 1.0, 1.0)
    return colors


def _border_loops(bm: bmesh.types.BMesh, in_part: npt.NDArray[np.bool_], part: str) -> list[list[int]]:
    """The part's borders with the rest of the mesh, each a closed loop of vertex indices in the
    order the part's faces run along it."""
    after: dict[int, int] = {}
    for edge in bm.edges:
        inside = [f for f in edge.link_faces if in_part[f.index]]
        if len(inside) != 1 or len(inside) == len(edge.link_faces):
            continue
        corner = next(c for c in edge.link_loops if c.face == inside[0])
        start, end = corner.vert.index, corner.link_loop_next.vert.index
        if start in after:
            raise ValueError(f"part {part!r}: its border with the rest of the mesh meets itself at vertex {start}")
        after[start] = end
    return _chains(after, f"part {part!r}'s border with the rest of the mesh")


def _too_many_loops(part: str, count: int) -> str:
    return (f"part {part!r} meets the rest of the mesh along {count} loops: integrate replaces a part with one "
            "opening (a hand, a foot, an eye) or none")


def _refusal(obj: bpy.types.Object, part: str) -> str | None:
    """
    Why :func:`integrate` would refuse ``part`` of ``obj`` whatever the regeneration, or None: a
    hero's own mesh (``obj["agent_hero"]``: replacing a part renumbers the vertices its landmarks
    name and breaks its topology lock), or a part whose border with the rest is not one loop.
    Read only: the scene is not changed.
    """
    if obj.get("agent_hero") is not None:
        return (f"{obj.name!r} is a hero's own mesh (agent_hero): replacing its part {part!r} would renumber the "
                "vertices its landmarks name and break its topology lock; regenerate a garment or accessory instead")
    mesh = cast(bpy.types.Mesh, obj.data)
    pid = _part_id(obj, part)
    found = cast(object, mesh.attributes.get(PART_ATTRIBUTE))
    if pid is None or not isinstance(found, bpy.types.IntAttribute) or found.domain != 'FACE':
        return None  # integrate names what is missing itself
    ids = np.zeros(len(mesh.polygons), dtype=np.int32)
    found.data.foreach_get("value", ids)
    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        loops = _border_loops(bm, ids == pid, part)
    except ValueError as error:
        return str(error)
    finally:
        bm.free()
    return _too_many_loops(part, len(loops)) if len(loops) > 1 else None


def _read_old(obj: bpy.types.Object, mesh: bpy.types.Mesh, part: str) -> _Old:
    in_part = _part_ids(mesh) == _part_id(obj, part)
    faces = np.flatnonzero(in_part).astype(np.int64)
    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        bm.verts.ensure_lookup_table()
        bm.faces.ensure_lookup_table()
        loops = _border_loops(bm, in_part, part)
        if len(loops) > 1:
            raise ValueError(_too_many_loops(part, len(loops)))
        opening = loops[0] if loops else None
        rim: set[int] = set()
        colors = None
        if opening is not None:
            for index in opening:
                for edge in bm.verts[index].link_edges:
                    other = edge.other_vert(bm.verts[index])
                    if not any(in_part[f.index] for f in other.link_faces):
                        rim.add(other.index)
            colors = _rest_colors(mesh, bm, opening, in_part)
    finally:
        bm.free()
    mesh.calc_loop_triangles()
    triangles = np.zeros(len(mesh.loop_triangles) * 3, dtype=np.int64)
    mesh.loop_triangles.foreach_get("vertices", triangles)
    owners = np.zeros(len(mesh.loop_triangles), dtype=np.int64)
    mesh.loop_triangles.foreach_get("polygon_index", owners)
    triangle_corners = np.zeros(len(mesh.loop_triangles) * 3, dtype=np.int64)
    mesh.loop_triangles.foreach_get("loops", triangle_corners)
    triangle_corners = triangle_corners.reshape(-1, 3)[in_part[owners]]
    active = mesh.uv_layers.active
    uvs: dict[str, Floats] = {}
    for layer in mesh.uv_layers:
        if active is not None and layer.name == active.name:
            continue
        values = np.zeros(len(mesh.loops) * 2)
        layer.uv.foreach_get("vector", values)
        uvs[layer.name] = values.reshape(-1, 2)[triangle_corners]
    co = _co(mesh)
    inside, outside = _opening_shading(mesh, opening or [], in_part)
    smooth = np.zeros(len(mesh.polygons), dtype=np.bool_)
    mesh.polygons.foreach_get("use_smooth", smooth)
    part_verts = np.unique(triangles.reshape(-1, 3)[in_part[owners]])
    weights: dict[str, Floats] = {}
    groups = {g.index: g.name for g in obj.vertex_groups if not g.name.startswith(GROUP_PREFIX)}
    for index in part_verts.tolist():
        for element in cast(Iterable[bpy.types.VertexGroupElement], mesh.vertices[index].groups):
            name = groups.get(element.group)
            if name is not None:
                weights.setdefault(name, np.zeros(len(co)))[index] = element.weight
    keys: dict[str, Floats] = {}
    if mesh.shape_keys is not None:
        for block in mesh.shape_keys.key_blocks:
            values = np.zeros(len(block.data) * 3)
            block.data.foreach_get("co", values)
            keys[block.name] = values.reshape(-1, 3) - co
    return _Old(faces, None if opening is None else np.array(opening, dtype=np.int64), co, _vertex_normals(mesh),
                inside, outside, np.array(sorted(rim), dtype=np.int64), triangles.reshape(-1, 3)[in_part[owners]],
                uvs, weights, keys, colors, bool(smooth[in_part].mean() >= 0.5) if len(faces) else True)


def _corner_faces(mesh: bpy.types.Mesh) -> Ints:
    """Each corner's face."""
    counts = np.zeros(len(mesh.polygons), dtype=np.int64)
    mesh.polygons.foreach_get("loop_total", counts)
    return np.repeat(np.arange(len(counts), dtype=np.int64), counts)


def _corner_normals(mesh: bpy.types.Mesh) -> Floats:
    normals = np.zeros(len(mesh.loops) * 3)
    mesh.corner_normals.foreach_get("vector", normals)
    return normals.reshape(-1, 3)


def _opening_shading(mesh: bpy.types.Mesh, opening: list[int],
                     in_part: npt.NDArray[np.bool_]) -> tuple[Floats, tuple[Ints, Ints, Floats]]:
    """
    The shading at the opening, either side of it: per opening vertex, the part's corners'
    normals averaged; and the rest's corners there (face, vertex, normal), kept as they are.
    """
    position = np.full(len(mesh.vertices), -1, dtype=np.int64)
    position[np.array(opening, dtype=np.int64)] = np.arange(len(opening))
    verts = np.zeros(len(mesh.loops), dtype=np.int64)
    mesh.loops.foreach_get("vertex_index", verts)
    faces = _corner_faces(mesh)
    normals = _corner_normals(mesh)
    at = position[verts] >= 0
    part_side = at & in_part[faces]
    summed = np.zeros((len(opening), 3))
    np.add.at(summed, position[verts[part_side]], normals[part_side])
    rest_side = at & ~in_part[faces]
    return _unit(summed), (faces[rest_side], verts[rest_side], normals[rest_side])


def _kabsch(source: Floats, target: Floats) -> tuple[Floats, Floats]:
    """The rotation and move taking ``source`` points onto ``target`` points best (least squares)."""
    a, b = source.mean(axis=0), target.mean(axis=0)
    u, _s, vt = np.linalg.svd((source - a).T @ (target - b))
    flip = np.diag([1.0, 1.0, float(np.sign(np.linalg.det(vt.T @ u.T))) or 1.0])
    rotation = vt.T @ flip @ u.T
    return rotation, b - rotation @ a


def _align(mesh: bpy.types.Mesh, target: Floats) -> None:
    """
    Move ``mesh`` onto ``target`` (points, the same space): centroid onto centroid, scaled by the
    bounding boxes' diagonals, then rigid ICP: ``_ICP_ROUNDS`` rounds pairing each target point
    with the nearest point of the mesh's surface.
    """
    co = _co(mesh)
    middle = co.mean(axis=0)
    spread = float(np.linalg.norm(np.ptp(co, axis=0)))
    if spread <= 0.0:
        raise ValueError("mesh_path: the mesh is a single point")
    co = (co - middle) * (float(np.linalg.norm(np.ptp(target, axis=0))) / spread) + target.mean(axis=0)
    tree = BVHTree.FromPolygons(co.tolist(), _polygons(mesh))
    rotation, move = np.eye(3), np.zeros(3)
    for _round in range(_ICP_ROUNDS):
        local = (target - move) @ rotation  # the targets in the mesh's frame: R^T (p - t)
        nearest = np.array([tree.find_nearest(point)[0] or point for point in local.tolist()], dtype=np.float64)
        rotation, move = _kabsch(nearest, target)
    mesh.vertices.foreach_set("co", (co @ rotation.T + move).ravel())
    mesh.update()


def _plane(old: _Old) -> tuple[Floats, Floats]:
    """The opening's best-fit plane: its centre, and its normal toward the part."""
    assert old.opening is not None
    ring = old.co[old.opening]
    centre = ring.mean(axis=0)
    normal = np.linalg.svd(ring - centre)[2][2]
    inside = np.unique(old.triangles)
    toward = float(((old.co[inside] - centre) @ normal).mean() - ((old.co[old.rim] - centre) @ normal).mean()) \
        if len(old.rim) else float(((old.co[inside] - centre) @ normal).mean())
    return centre, normal if toward >= 0.0 else -normal


def _boundary_loops(bm: bmesh.types.BMesh, what: str) -> list[list[bmesh.types.BMVert]]:
    """``bm``'s open boundary loops, each in the order its faces run along it."""
    after: dict[int, int] = {}
    bm.verts.index_update()
    bm.verts.ensure_lookup_table()
    for edge in bm.edges:
        if edge.is_boundary:
            corner = edge.link_loops[0]
            if corner.vert.index in after:
                raise ValueError(f"{what}: its open edge meets itself at vertex {corner.vert.index}")
            after[corner.vert.index] = corner.link_loop_next.vert.index
    return [[bm.verts[i] for i in loop] for loop in _chains(after, f"{what}'s open edge")]


def _loop_length(loop: Sequence[bmesh.types.BMVert]) -> float:
    return sum((a.co - b.co).length for a, b in zip(loop, [*loop[1:], loop[0]], strict=True))


def _faces_components(bm: bmesh.types.BMesh) -> list[set[bmesh.types.BMFace]]:
    unseen = set(bm.faces)
    components: list[set[bmesh.types.BMFace]] = []
    while unseen:
        stack = [unseen.pop()]
        component = set(stack)
        while stack:
            face = stack.pop()
            for edge in face.edges:
                for other in edge.link_faces:
                    if other in unseen:
                        unseen.discard(other)
                        component.add(other)
                        stack.append(other)
        components.append(component)
    return components


def _cut(source: bpy.types.Object, centre: Floats, normal: Floats, name: str) -> bpy.types.Object:
    """
    A new object: ``source``'s surface on the part's side of the opening's plane, the piece with
    the longest open edge there, its other holes filled.
    """
    mesh = cast(bpy.types.Mesh, cast(bpy.types.Mesh, source.data).copy())
    obj = bpy.data.objects.new(name, mesh)
    obj.matrix_world = source.matrix_world.copy()
    cast(bpy.types.Scene, bpy.context.scene).collection.objects.link(obj)
    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        geometry = [*bm.verts, *bm.edges, *bm.faces]
        _ = bmesh.ops.bisect_plane(bm, geom=geometry, dist=1e-7, plane_co=centre.tolist(), plane_no=normal.tolist(),
                                   clear_inner=True)
        if not bm.faces:
            raise ValueError("mesh_path: once aligned, the regenerated mesh lies wholly behind the part's opening")
        best: tuple[float, set[bmesh.types.BMFace]] | None = None
        for component in _faces_components(bm):
            edges = {e for f in component for e in f.edges if e.is_boundary}
            length = sum(e.calc_length() for e in edges)
            if length > 0.0 and (best is None or length > best[0]):
                best = (length, component)
        if best is None:
            raise ValueError("mesh_path: once aligned, the regenerated mesh does not reach the part's opening")
        _ = bmesh.ops.delete(bm, geom=[f for f in bm.faces if f not in best[1]], context='FACES')
        loops = sorted(_boundary_loops(bm, "the regenerated mesh"), key=_loop_length, reverse=True)
        for loop in loops[1:]:
            ring = set(loop)
            _ = bmesh.ops.holes_fill(bm, edges=[e for v in loop for e in v.link_edges if e.is_boundary
                                                and e.other_vert(v) in ring], sides=0)
        bm.to_mesh(mesh)
    finally:
        bm.free()
    return obj


def _trim_crowded(mesh: bpy.types.Mesh) -> None:
    """
    At each of ``mesh``'s edges with more than two faces, keep the two that continue each other
    best (wound opposite ways along it, then the closest normals) and delete the others, with
    the edges and vertices only they used; the holes that opens in a closed surface (two
    surfaces welded along a line, a strap along a garment's edge) are filled again.
    """
    corner_edges = np.zeros(len(mesh.loops), dtype=np.int64)
    mesh.loops.foreach_get("edge_index", corner_edges)
    crowded = np.flatnonzero(np.bincount(corner_edges, minlength=len(mesh.edges)) > 2)
    if not len(crowded):
        return
    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        bm.edges.ensure_lookup_table()
        bm.normal_update()
        doomed: set[bmesh.types.BMFace] = set()
        for index in crowded.tolist():
            loops = list(bm.edges[index].link_loops)
            pairs = [(a, b) for i, a in enumerate(loops) for b in loops[i + 1:]]
            first, second = max(pairs, key=lambda p: (p[0].vert != p[1].vert, p[0].face.normal.dot(p[1].face.normal)))
            doomed.update(loop.face for loop in loops if loop.face not in (first.face, second.face))
        exposed = {edge for face in doomed for edge in face.edges}
        geom: list[bmesh.types.BMVert | bmesh.types.BMEdge | bmesh.types.BMFace] = list(doomed)
        _ = bmesh.ops.delete(bm, geom=geom, context='FACES')
        opened = [edge for edge in exposed if edge.is_valid and edge.is_boundary]
        if opened:
            _ = bmesh.ops.holes_fill(bm, edges=opened, sides=0)
        bm.to_mesh(mesh)
    finally:
        bm.free()


def _quadriflow(obj: bpy.types.Object, target: int) -> bpy.types.Object:
    """``retopo.quad_remesh`` of ``obj``, keeping its open edge, trying seeds until QuadriFlow succeeds."""
    error: RuntimeError | None = None
    for seed in range(_SEEDS):
        try:
            return quad_remesh(obj, target, preserve_boundary=True, seed=seed)
        except RuntimeError as ex:
            error = ex
    assert error is not None
    raise error


def _remesh(obj: bpy.types.Object, target: int, open_edge: bool) -> bpy.types.Object:
    """
    ``obj`` remeshed near ``target`` faces. QuadriFlow closes a small patch's open edge (below
    about 100 faces): with ``open_edge``, a result without one is remeshed again at half as many
    faces more, up to ``_RAISES`` times.
    """
    count = target
    for _attempt in range(_RAISES + 1):
        patch = _quadriflow(obj, count)
        if not open_edge or _rim_count(patch):
            return patch
        count = math.ceil(count * 1.5)
    raise ValueError(f"mesh_path: QuadriFlow closes the regeneration's open edge at every face count up to "
                     f"{math.ceil(count / 1.5)}")


def _rim_count(obj: bpy.types.Object) -> int:
    bm = bmesh.new()
    try:
        bm.from_mesh(cast(bpy.types.Mesh, obj.data))
        loops = _boundary_loops(bm, "the remeshed regeneration")
        return max((len(loop) for loop in loops), default=0)
    finally:
        bm.free()


def _turning(co: Floats, normal: Floats) -> float:
    centred = co - co.mean(axis=0)
    return float((np.cross(centred, np.roll(centred, -1, axis=0)) @ normal).sum())


@dataclass
class _Fitted:
    """The patch's open edge welded to the opening: per patch vertex, its ring from the edge and the edge vertex it hangs from."""

    boundary: list[int]  # patch vertex of opening vertex j
    ring: Ints  # -1 beyond the blend
    source: Ints  # the opening vertex (j) each blended vertex follows


def _monotone(cost: Floats) -> list[int]:
    """
    For each row of ``cost`` (rows at most columns), the column it pairs with: strictly
    increasing, row 0 with column 0, the pairs' total cost least.
    """
    rows, columns = cost.shape
    best = np.full(columns, np.inf)
    best[0] = cost[0, 0]
    came = np.zeros((rows, columns), dtype=np.int32)
    every = np.arange(columns, dtype=np.int32)
    fresh = np.zeros(columns, dtype=np.bool_)
    fresh[0] = True
    for i in range(1, rows):
        lowest = np.minimum.accumulate(best)
        # Where each prefix of the row before is least: the first column of its lowest cost.
        fresh[1:] = best[1:] < lowest[:-1]
        where = np.maximum.accumulate(np.where(fresh, every, 0))
        best = np.full(columns, np.inf)
        best[1:] = cost[i, 1:] + lowest[:-1]
        came[i, 1:] = where[:-1]
    pick = [int(np.argmin(best))]
    for i in range(rows - 1, 0, -1):
        pick.append(int(came[i, pick[-1]]))
    return pick[::-1]


def _match_rim(bm: bmesh.types.BMesh, loop: list[bmesh.types.BMVert], ring_co: Floats
               ) -> list[bmesh.types.BMVert]:
    """
    The rim vertex for each opening vertex, in order. The rim's vertices pair with the opening's
    in order, each with a near one (``_monotone`` on their distances, the rim starting at the
    vertex nearest the opening's first); an opening vertex left over gets a new rim vertex,
    splitting the rim edge between its neighbours' partners; a rim vertex left over is welded
    into the nearer partnered neighbour.
    """
    count, have = len(ring_co), len(loop)
    co: Floats = np.array([v.co[:] for v in loop], dtype=np.float64)
    gaps: Floats = np.sqrt(((co - ring_co[0]) ** 2).sum(axis=1))
    start = int(np.argmin(gaps))
    loop = loop[start:] + loop[:start]
    co = np.roll(co, -start, axis=0)
    distance = np.linalg.norm(co[:, None, :] - ring_co[None, :, :], axis=2)
    if have <= count:
        pick = _monotone(distance)
        found: list[bmesh.types.BMVert | None] = [None] * count
        for i, j in enumerate(pick):
            found[j] = loop[i]
        for i, j in enumerate(pick):
            extra = (pick[i + 1] if i + 1 < have else count) - j - 1
            if extra <= 0:
                continue
            a, b = loop[i], loop[(i + 1) % have]
            for k in range(extra):  # evenly from a to b: each split a share of what is left
                edge = next(e for e in a.link_edges if e.other_vert(a) == b)
                _edge, a = bmesh.utils.edge_split(edge, a, 1.0 / (extra - k + 1))
                found[j + 1 + k] = a
        if any(v is None for v in found):
            raise ValueError("mesh_path: the remeshed regeneration's open edge could not be matched to the part's "
                             "opening")
        return cast(list[bmesh.types.BMVert], found)
    pick = _monotone(distance.T)
    welds: dict[bmesh.types.BMVert | bmesh.types.BMEdge | bmesh.types.BMFace,
                bmesh.types.BMVert | bmesh.types.BMEdge | bmesh.types.BMFace] = {}
    for j, i in enumerate(pick):
        after = pick[j + 1] if j + 1 < count else have
        run = list(range(i + 1, after))
        for k, extra in enumerate(run):
            welds[loop[extra]] = loop[i] if k < (len(run) + 1) // 2 else loop[after % have]
    kept = [loop[i] for i in pick]
    _ = bmesh.ops.weld_verts(bm, targetmap=welds)
    return kept


def _fit_rim(patch: bpy.types.Object, ring_co: Floats, normal: Floats, rings: int) -> _Fitted:
    """
    Turn the patch's open edge the opening's way, give it the opening's vertices one for one
    (``_match_rim``), and move it onto the opening: its vertices exactly, ``rings`` rings in less
    and less.
    """
    mesh = cast(bpy.types.Mesh, patch.data)
    count = len(ring_co)
    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        loops = _boundary_loops(bm, "the remeshed regeneration")
        if not loops:
            raise ValueError("mesh_path: the remeshed regeneration has no open edge to meet the part's opening")
        loop = max(loops, key=_loop_length)
        if _turning(np.array([v.co[:] for v in loop]), normal) * _turning(ring_co, normal) < 0.0:
            _ = bmesh.ops.reverse_faces(bm, faces=list(bm.faces))
            loop = max(_boundary_loops(bm, "the remeshed regeneration"), key=_loop_length)
        loop = _match_rim(bm, loop, ring_co)
        rim = max(_boundary_loops(bm, "the remeshed regeneration"), key=_loop_length)
        if len(rim) != count or set(rim) != set(loop):
            raise ValueError(f"mesh_path: the remeshed regeneration's open edge ({len(rim)} vertices) could not be "
                             f"matched to the part's opening ({count})")
        co = np.array([v.co[:] for v in loop])
        bm.verts.index_update()
        bm.verts.ensure_lookup_table()
        ring = np.full(len(bm.verts), -1, dtype=np.int64)
        source = np.full(len(bm.verts), -1, dtype=np.int64)
        frontier = [v.index for v in loop]
        for j, vert in enumerate(loop):
            ring[vert.index], source[vert.index] = 0, j
        for depth in range(1, rings + 2):
            reached: list[int] = []
            for index in frontier:
                for edge in bm.verts[index].link_edges:
                    other = edge.other_vert(bm.verts[index]).index
                    if ring[other] < 0:
                        ring[other], source[other] = depth, source[index]
                        reached.append(other)
            frontier = reached
        bm.faces.ensure_lookup_table()
        bm.normal_update()
        before = np.array([f.normal[:] for f in bm.faces])
        moved = ring_co - co
        for vert in bm.verts:
            depth = int(ring[vert.index])
            if 0 < depth <= rings:
                vert.co += Vector(((1.0 - depth / (rings + 1)) * moved[source[vert.index]]).tolist())
        for j, vert in enumerate(loop):
            vert.co = Vector(ring_co[j].tolist())
        bm.normal_update()
        after = np.array([f.normal[:] for f in bm.faces])
        if ((before * after).sum(axis=1) < 0.0).any():
            raise ValueError("mesh_path: the regeneration's edge lies too far from the part's opening to meet it "
                             "without folding: give more blend_rings")
        _ = bmesh.ops.triangulate(bm, faces=[f for f in bm.faces if len(f.verts) > 4])
        bm.verts.index_update()
        bm.to_mesh(mesh)
        boundary = [v.index for v in loop]
    finally:
        bm.free()
    return _Fitted(boundary, ring, source)


def _texture_size(obj: bpy.types.Object) -> int:
    """The width of the body's first base-colour image, else ``_DEFAULT_TEXTURE``."""
    size = np.zeros(2, dtype=np.int32)
    for slot in obj.material_slots:
        found = base_color(slot.material)
        if found.image is not None:
            found.image.size.foreach_get(size)
            if size[0] > 0:
                return int(size[0])
    return _DEFAULT_TEXTURE


def _texture(patch: bpy.types.Object, source: bpy.types.Object, uv_name: str, mean: float, folder: Path
             ) -> dict[str, Any]:
    """
    Unwrap the patch, scale its islands to ``mean`` px per metre on an image of its own (the
    smallest power of two they fit at that density) and bake the regeneration's base colour
    into it (``ingest.texture.transfer``).
    """
    mesh = cast(bpy.types.Mesh, patch.data)
    if mesh.uv_layers.get(uv_name) is None:
        layer = mesh.uv_layers.new(name=uv_name)
        assert layer is not None
        mesh.uv_layers.active = layer
    packed = unwrap(patch, seams="AUTO", texture_size=_UNWRAP_SIZE, uv_map=uv_name)
    density = packed["texel_density"]
    if not density:
        raise ValueError("mesh_path: the remeshed regeneration has no area to texture")
    needed = mean * _UNWRAP_SIZE / float(density)
    size = max(_LEAST_TEXTURE, 1 << max(0, math.ceil(math.log2(needed))))
    if size > _MOST_TEXTURE:
        raise ValueError(f"mesh_path: the regeneration needs a {size} px texture to match the asset's texel density "
                         f"({mean:.0f} px per metre); at most {_MOST_TEXTURE}")
    _ = set_texel_density(patch, mean, size, uv_map=uv_name)
    baked = transfer(source, patch, size=size, uv_map=uv_name, out_dir=str(folder))
    return {**baked, "size": size, "density": texel_density(patch, size, uv_name)["mean"]}


def _blend_color(patch: bpy.types.Object, uv_name: str, baked: dict[str, Any], fitted: _Fitted, colors: Floats,
                 rings: int) -> None:
    """Blend the baked colour toward the rest's at the opening: fully at the edge, not at all ``rings`` + 1 in."""
    mesh = cast(bpy.types.Mesh, patch.data)
    corner_verts = np.zeros(len(mesh.loops), dtype=np.int64)
    mesh.loops.foreach_get("vertex_index", corner_verts)
    weight = np.where(fitted.ring >= 0, 1.0 - fitted.ring / (rings + 1), 0.0).clip(0.0, 1.0)
    color = colors[np.maximum(fitted.source, 0), :3]
    values = np.column_stack((color[corner_verts], weight[corner_verts])).astype(np.float32)
    size = int(baked["size"])
    drawn, _coverage = _agent.uv_rasterize(mesh, uv_name, np.ascontiguousarray(values).ravel(), 4, size, size,
                                           padding=_PADDING)
    raster = np.frombuffer(drawn, dtype=np.float32).reshape(size, size, 4)
    image = cast(bpy.types.Image, baked["image"])
    pixels = display_pixels(image)
    share = raster[..., 3:4]
    pixels[..., :3] = pixels[..., :3] * (1.0 - share) + raster[..., :3] * share
    _ = write_png(baked["base_color"], pixels, bit_depth=8)
    image.reload()


def _nearest(old: _Old, points: Floats) -> tuple[Ints, Floats]:
    """For each point, the old part's triangle nearest it and the barycentric weights of the nearest point on it."""
    tree = BVHTree.FromPolygons(old.co.tolist(), old.triangles.tolist())
    bary = np.zeros((len(points), 3))
    found = np.zeros(len(points), dtype=np.int64)
    for i, point in enumerate(points.tolist()):
        location, _normal, index, _distance = tree.find_nearest(point)
        assert location is not None and index is not None
        a, b, c = old.co[old.triangles[index]]
        v0, v1, v2 = b - a, c - a, np.array(location[:]) - a
        d00, d01, d11, d20, d21 = v0 @ v0, v0 @ v1, v1 @ v1, v2 @ v0, v2 @ v1
        denominator = d00 * d11 - d01 * d01
        v = (d11 * d20 - d01 * d21) / denominator if denominator else 0.0
        w = (d00 * d21 - d01 * d20) / denominator if denominator else 0.0
        weights = np.clip(np.array([1.0 - v - w, v, w]), 0.0, 1.0)
        bary[i] = weights / max(float(weights.sum()), 1e-12)
        found[i] = index
    return found, bary


def _carried(old: _Old, found: Ints, bary: Floats) -> tuple[dict[str, Floats], dict[str, Floats], dict[str, Floats]]:
    """
    The old part's vertex weights, shape-key offsets and other UV maps at the nearest points
    ``_nearest`` found.
    """
    corners = old.triangles[found]
    weights_at = {name: (values[corners] * bary).sum(axis=1) for name, values in old.weights.items()}
    keys_at = {name: (values[corners] * bary[..., None]).sum(axis=1) for name, values in old.keys.items()}
    uvs_at = {name: (values[found] * bary[..., None]).sum(axis=1) for name, values in old.uvs.items()}
    return weights_at, keys_at, uvs_at


@dataclass
class _Placed:
    """Where the patch went: the new faces, and the mesh's vertices and faces renumbered."""

    faces: Ints  # the new faces
    patch: Ints  # each patch vertex's vertex in the mesh
    vertex: Ints  # each old vertex's index now (-1: deleted with the part)
    face: Ints  # each old face's index now (-1: deleted with the part)


def _replace(obj: bpy.types.Object, mesh: bpy.types.Mesh, old: _Old, patch: bpy.types.Object, fitted: _Fitted | None,
             material: bpy.types.Material, uv_name: str) -> _Placed:
    """
    Delete the part's faces and put the patch's in their place, its open edge on the opening's
    vertices; the new vertices take the old part's weights and shape-key offsets, and the new
    corners its UVs on every UV map but ``uv_name`` (the patch's own).
    """
    if material.name not in mesh.materials:
        mesh.materials.append(material)
    slot = list(mesh.materials).index(material)
    source = cast(bpy.types.Mesh, patch.data)
    pco = _co(source)
    puv = np.zeros(len(source.loops) * 2)
    layer = source.uv_layers.get(uv_name)
    assert layer is not None
    layer.uv.foreach_get("vector", puv)
    puv = puv.reshape(-1, 2)
    on_opening = {} if fitted is None or old.opening is None else {
        patch_index: int(old.opening[j]) for j, patch_index in enumerate(fitted.boundary)}
    if old.weights or old.keys or old.uvs:
        weights, keys, carried_uvs = _carried(old, *_nearest(old, pco))
    else:
        weights, keys, carried_uvs = {}, {}, {}
    groups = {name: obj.vertex_groups[name].index for name in weights if name in obj.vertex_groups}
    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        bm.faces.ensure_lookup_table()
        bm.verts.ensure_lookup_table()
        opening = {patch_index: bm.verts[index] for patch_index, index in on_opening.items()}
        # Deleting the part's vertices renumbers the rest's: keep each old one to read its index after.
        held_verts, held_faces = list(bm.verts), list(bm.faces)
        _ = bmesh.ops.delete(bm, geom=[bm.faces[int(f)] for f in old.faces], context='FACES')
        shapes = dict(bm.verts.layers.shape.items())
        deform = bm.verts.layers.deform.active if groups else None
        if groups and deform is None:
            deform = bm.verts.layers.deform.new()
        verts: list[bmesh.types.BMVert] = []
        for i in range(len(pco)):
            if i in opening:
                verts.append(opening[i])
                continue
            vert = bm.verts.new(pco[i].tolist())
            for name, shape in shapes.items():
                vert[shape] = (pco[i] + keys[name][i]).tolist() if name in keys else pco[i].tolist()
            if deform is not None:
                blend = vert[deform]
                for name, index in groups.items():
                    if weights[name][i] > 0.0:
                        blend[index] = float(weights[name][i])
            verts.append(vert)
        uv = bm.loops.layers.uv.get(uv_name)
        others = [(layer, carried_uvs[name]) for name, layer in bm.loops.layers.uv.items() if name in carried_uvs]
        created: list[bmesh.types.BMFace] = []
        starts = np.zeros(len(source.polygons), dtype=np.int64)
        source.polygons.foreach_get("loop_start", starts)
        for start, polygon in zip(starts.tolist(), _polygons(source), strict=True):
            face = bm.faces.new([verts[i] for i in polygon])
            face.material_index = slot
            face.smooth = old.smooth
            if uv is not None:
                for offset, corner in enumerate(face.loops):
                    corner[uv].uv = puv[start + offset].tolist()
            for layer, values in others:
                for i, corner in zip(polygon, face.loops, strict=True):
                    corner[layer].uv = values[i].tolist()
            created.append(face)
        bm.verts.index_update()
        bm.faces.index_update()
        placed = _Placed(np.array([f.index for f in created], dtype=np.int64),
                         np.array([v.index for v in verts], dtype=np.int64),
                         np.array([v.index if v.is_valid else -1 for v in held_verts], dtype=np.int64),
                         np.array([f.index if f.is_valid else -1 for f in held_faces], dtype=np.int64))
        bm.to_mesh(mesh)
    finally:
        bm.free()
    mesh.update()
    return placed


def _seam_normals(mesh: bpy.types.Mesh, old: _Old, fitted: _Fitted, placed: _Placed, rings: int) -> float:
    """
    Shade the seam smoothly: the rest keeps its shading at the opening as it was, the new faces
    take the old part's there, and each of the patch's ``rings`` rings turns from it toward its
    own; the largest angle between the shading normals of two joined vertices about the seam,
    in degrees.
    """
    assert old.opening is not None
    opening = placed.vertex[old.opening]
    normals = _corner_normals(mesh)
    verts = np.zeros(len(mesh.loops), dtype=np.int64)
    mesh.loops.foreach_get("vertex_index", verts)
    faces = _corner_faces(mesh)
    own = _vertex_normals(mesh)
    count = len(mesh.vertices)
    # The rest's corners at the opening, as they were.
    rest_faces, rest_verts, rest_normals = old.outside
    was = dict(zip((placed.face[rest_faces] * count + placed.vertex[rest_verts]).tolist(), rest_normals, strict=True))
    for corner in np.flatnonzero(np.isin(verts, opening)).tolist():
        kept = was.get(int(faces[corner]) * count + int(verts[corner]))
        if kept is not None:
            normals[corner] = kept
    # The new faces' corners: the part's side at the opening, then the blend over the rings.
    wanted = np.full((count, 3), np.nan)
    wanted[opening] = old.inside
    for patch_index, depth in enumerate(fitted.ring.tolist()):
        if 0 < depth <= rings:
            t = depth / (rings + 1)
            anchor = old.inside[fitted.source[patch_index]]
            at = placed.patch[patch_index]
            wanted[at] = _unit((1.0 - t) * anchor + t * own[at])
    new_face = np.zeros(len(mesh.polygons), dtype=np.bool_)
    new_face[placed.faces] = True
    chosen = new_face[faces] & ~np.isnan(wanted[verts, 0])
    normals[chosen] = wanted[verts[chosen]]
    mesh.normals_split_custom_set(normals.tolist())
    shown_normals = _vertex_normals(mesh)
    band = np.zeros(count, dtype=np.bool_)
    band[opening] = True
    band[placed.vertex[old.rim]] = True
    band[placed.patch[(fitted.ring >= 0) & (fitted.ring <= rings + 1)]] = True
    edges = np.zeros(len(mesh.edges) * 2, dtype=np.int64)
    mesh.edges.foreach_get("vertices", edges)
    edges = edges.reshape(-1, 2)
    edges = edges[band[edges[:, 0]] & band[edges[:, 1]]]
    if not len(edges):
        return 0.0
    cosines = (shown_normals[edges[:, 0]] * shown_normals[edges[:, 1]]).sum(axis=1)
    return float(np.degrees(np.arccos(np.clip(cosines.min(), -1.0, 1.0))))


def _seam_gap(mesh: bpy.types.Mesh, old: _Old, placed: _Placed) -> float:
    """The largest distance from an opening vertex to the new faces (0 when they are welded to it)."""
    if old.opening is None:
        return 0.0
    co = _co(mesh)
    tree = BVHTree.FromPolygons(co.tolist(), _polygons(mesh, placed.faces))
    gap = 0.0
    for point in co[placed.vertex[old.opening]].tolist():
        hit = tree.find_nearest(point)
        gap = max(gap, math.inf if hit[3] is None else float(hit[3]))
    return gap


def _remove(obj: bpy.types.Object | None) -> None:
    """Delete a work object, its mesh, and the materials and images (every map) only it used."""
    if obj is None or obj.name not in bpy.data.objects:
        return
    mesh = cast(bpy.types.Mesh, obj.data)
    materials = [m for m in mesh.materials if m is not None]
    bpy.data.objects.remove(obj)
    if mesh.users == 0:
        bpy.data.meshes.remove(mesh)
    for material in materials:
        if material.users == 0:
            images = _images_of(material)
            bpy.data.materials.remove(material)
            for image in images:
                if image.users == 0:
                    bpy.data.images.remove(image)


def _images_of(material: bpy.types.Material) -> list[bpy.types.Image]:
    """The images ``material``'s image texture nodes read (its base colour's among them), each once."""
    found: list[bpy.types.Image] = []
    tree = material.node_tree
    nodes = [] if tree is None else list(tree.nodes)
    for image in (base_color(material).image,
                  *(n.image for n in nodes if isinstance(n, bpy.types.ShaderNodeTexImage))):
        if image is not None and image not in found:
            found.append(image)
    return found


def _mesh_path(value: object) -> Path:
    if not isinstance(value, str | Path):
        raise TypeError(f"mesh_path must be the path of a {', '.join(FORMATS)} file, not {shown(value)}")
    path = Path(bpy.path.abspath(str(value)))
    if path.suffix.lower() not in FORMATS:
        raise ValueError(f"mesh_path must be a {', '.join(FORMATS)} file, not {str(value)!r}")
    if not path.is_file():
        raise ValueError(f"mesh_path {str(value)!r} is not a file")
    return path


def _out_dir(value: object) -> Path | None:
    if value is None:
        return None
    if not isinstance(value, str | Path) or not str(value):
        raise TypeError(f"out_dir must be a folder path or None, not {shown(value)}")
    return Path(bpy.path.abspath(str(value)))


@returns("faces_before", "faces_after", "texel_density", "seam_gap", "max_normal_angle")
def integrate(obj: bpy.types.Object, part: str, mesh_path: str | Path, *, target_faces: int | None = None,
              blend_rings: int = 2, out_dir: str | None = None) -> dict[str, Any]:
    """
    Put a regenerated mesh (the downloaded result of the paid call :func:`request` prepared) in
    ``part``'s place on ``obj``, in one transaction:

    1. import it (``ingest.import_mesh``) and repair it (``ingest.clean``); at an edge its weld
       leaves with more than two faces (generated surfaces touching at a seam), the two faces
       that continue each other are kept and the rest deleted, as QuadriFlow takes no such edge
       (and its merge would weld a split one shut);
    2. align it to the part: centroid onto the part's, scaled by the bounding boxes' diagonals,
       then rigid ICP on the part's vertices (30 rounds);
    3. for a part with an opening (its border with the rest of the mesh, one closed loop): keep
       the regeneration's surface on the part's side of the opening's best-fit plane;
    4. retopologise it with ``retopo.quad_remesh`` near ``target_faces`` (default: the part's own
       face count), keeping its open edge; QuadriFlow closes a small patch's open edge (below
       about 100 faces), and then it is remeshed at half as many faces more, up to 4 times;
    5. meet the opening: the edge's vertex count made the opening's (splitting its longest edges
       or merging its shortest; faces left with more than four corners are triangulated), paired
       with it, and welded onto it, the ``blend_rings`` rings within it following less and less;
    6. unwrap it and set its texel density to the asset's mean (``uv.set_texel_density``) on an
       image of its own, the smallest power of two its islands fit at that density, and bake the
       regeneration's base colour into it (``ingest.texture.transfer``); the colour blends toward
       the rest's at the opening over the same rings;
    7. replace the part's faces, the new vertices taking the old part's vertex weights and
       shape-key offsets at the nearest point of its surface; the seam's shading normals blend
       from the opening's (as they were) over the rings (custom normals, as ``hero.base.join_neck``
       sets them);
    8. stamp the new faces as the part again.

    A part with no opening (an island: an eye's own object, a hat) is replaced whole by the
    remeshed regeneration. A part meeting the rest along more than one loop, and any part of a hero's
    own mesh (``obj["agent_hero"]``), are refused before anything changes. The other
    parts' vertices, faces and UVs are left exactly as they were.

    :param mesh_path: The regenerated mesh: a glTF/GLB, FBX or OBJ file, facing as the view the
        crop came from (an image-to-3D service returns its input's front facing -Y).
    :param target_faces: The faces wanted (8 to 1,000,000; QuadriFlow lands near it).
    :param blend_rings: The rings within the opening that blend into it (0 to 16).
    :param out_dir: Where the part's texture PNG is written; None writes it to Blender's
        temporary folder and packs it into the file.
    :return: ``faces_before`` and ``faces_after`` (the part's); ``texel_density`` (the new
        part's, px per metre at its image's size); ``seam_gap`` (the largest distance from an
        opening vertex to the new faces: 0 when welded all round; None for an island, which has
        no seam); ``max_normal_angle`` (degrees: the largest angle between the shading normals of
        two joined vertices about the seam; None for an island).
    :raises TypeError: For arguments of the wrong type.
    :raises ValueError: For a part ``obj`` lacks or holds no faces of, part ids (``agent_part``)
        that are not an integer face attribute, a hero's own mesh (``obj["agent_hero"]``), a part
        meeting the rest along more than one loop, a missing or unreadable ``mesh_path``, bad
        numbers, ``obj`` without a UV map, a mesh other objects share, or outside Object Mode.
    :raises agent.checkpoint.RolledBack: When a step fails (a regeneration that does not reach
        the opening, a retopology QuadriFlow cannot make...): the file is as it was.
    """
    if not isinstance(cast(object, obj), bpy.types.Object) or obj.type != 'MESH':
        raise TypeError(f"obj must be a mesh object, not {shown(obj)}")
    mesh = cast(bpy.types.Mesh, obj.data)
    label = check_name(part)
    if _part_id(obj, label) is None:
        raise ValueError(f"part {label!r} is not on {obj.name!r}; its parts: {', '.join(names(obj).values()) or 'none'}")
    if not len(_part_faces(obj, label)):
        raise ValueError(_faceless(label, [obj]))
    why = _refusal(obj, label)
    if why is not None:
        raise ValueError(why)
    path = _mesh_path(mesh_path)
    wanted = None if target_faces is None else whole(target_faces, "target_faces", low=8, high=_MOST_FACES)
    rings = whole(blend_rings, "blend_rings", low=0, high=_MOST_RINGS)
    folder = _out_dir(out_dir)
    if bpy.context.mode != 'OBJECT':
        raise ValueError(f"integrate needs Object Mode, not {bpy.context.mode}: switch first")
    if mesh.users > 1:
        raise ValueError(f"{obj.name!r}'s mesh is shared by {mesh.users} users: make it single-user first")
    uv_name = mesh.uv_layers.active.name if mesh.uv_layers.active is not None else None
    if uv_name is None:
        raise ValueError(f"obj {obj.name!r} has no UV map: integrate matches the part's texel density to the asset's")
    mean = texel_density(obj, _texture_size(obj), uv_name)["mean"]
    if not mean:
        raise ValueError(f"obj {obj.name!r}'s UV map {uv_name!r} has no area: its texel density is unknown")
    with transaction(), ExitStack() as cleanup:
        return _integrate(obj, mesh, label, path, wanted, rings, folder, uv_name, float(mean), cleanup)


def _integrate(obj: bpy.types.Object, mesh: bpy.types.Mesh, part: str, path: Path, wanted: int | None, rings: int,
               folder: Path | None, uv_name: str, mean: float, cleanup: ExitStack) -> dict[str, Any]:
    old = _read_old(obj, mesh, part)
    imported = import_mesh(path, name=f"{obj.name}_{part}_regenerated")
    cleanup.callback(_remove, imported)
    imported_mesh = cast(bpy.types.Mesh, imported.data)
    imported_mesh.transform(obj.matrix_world.inverted() @ imported.matrix_world)
    imported.matrix_world = obj.matrix_world.copy()
    _ = clean(imported)
    _trim_crowded(imported_mesh)
    _align(imported_mesh, old.co[np.unique(old.triangles)])
    target = wanted or len(old.faces)
    fitted: _Fitted | None = None
    if old.opening is None:
        patch = _remesh(imported, target, False)
        cleanup.callback(_remove, patch)
    else:
        centre, normal = _plane(old)
        cut = _cut(imported, centre, normal, f"{obj.name}_{part}_cut")
        cleanup.callback(_remove, cut)
        patch = _remesh(cut, target, True)
        cleanup.callback(_remove, patch)
        fitted = _fit_rim(patch, old.co[old.opening], normal, rings)
    patch.name = f"{obj.name}_{part}"
    temporary = folder is None
    baked = _texture(patch, imported, uv_name, mean, Path(bpy.app.tempdir or ".") if folder is None else folder)
    if fitted is not None and old.colors is not None:
        _blend_color(patch, uv_name, baked, fitted, old.colors, rings)
    image = cast(bpy.types.Image, baked["image"])
    if temporary:
        image.pack()
    placed = _replace(obj, mesh, old, patch, fitted, cast(bpy.types.Material, baked["material"]), uv_name)
    angle = None if fitted is None else _seam_normals(mesh, old, fitted, placed, rings)
    _ = stamp(obj, part, placed.faces)
    return {"faces_before": len(old.faces), "faces_after": len(placed.faces),
            "texel_density": float(baked["density"]),
            "seam_gap": None if old.opening is None else _seam_gap(mesh, old, placed), "max_normal_angle": angle}
