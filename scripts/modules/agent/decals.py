# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Mesh decals: decal pictures (``textures``: grime, cracks, puddles, posters, graffiti), decals
projected onto a mesh (``project``: its faces inside a box, clipped to it, lifted off the surface,
with UVs into an atlas cell and an alpha-clipped material) and decals scattered over a mesh by
rules (``scatter``: on its convex edges, wall bases, walls or ground). The target is never changed.

Typical use::

    sheet, layout = agent.image.atlas({"grime": agent.decals.textures("GRIME"),
                                       "crack": agent.decals.textures("CRACK")}, origin="BOTTOM")
    agent.decals.scatter(building, (sheet, layout),
                         rules=[{"kind": "grime", "count": 20, "where": "BASE", "size": [0.5, 1.5]}])
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping, Sequence
from typing import Any, cast

import bpy
import numpy as np
import numpy.typing as npt
from mathutils.bvhtree import BVHTree

from ._images import keep
from ._numbers import number, shown, whole
from .parts import check_name, stamp
from .shapes.core import choice
from .terrain import _fbm  # pyright: ignore[reportPrivateUsage]  # one noise for the package

__all__ = ("DECAL_KINDS", "DECAL_RECORD", "PLACES", "project", "scatter", "textures")

Floats = npt.NDArray[np.float64]
Ints = npt.NDArray[np.int64]
F32 = npt.NDArray[np.float32]

#: The pictures ``textures`` makes.
DECAL_KINDS = ("GRIME", "CRACK", "PUDDLE", "POSTER", "GRAFFITI")
#: Where ``scatter`` puts decals: convex edges, the foot of walls, walls, and upward faces.
PLACES = ("EDGES", "BASE", "WALLS", "GROUND")
#: The custom property each decal object keeps: target, location, normal, size, angle and kind.
DECAL_RECORD = "agent_decal"

_MOST_TEXTURE = 4096
_MOST_SIZE = 1e5  # metres
_MOST_DECALS = 10_000
_MOST_NEAR = 2_000_000  # triangles one scatter call's decals may clip in all (about 10 us each)
_ATLAS_RECORD = "agent_decal_atlas"  # on scatter's atlas image: a hash of the sheet it holds
_MOST_MITRE = 6.0  # a vertex where faces meet moves at most this many offsets, to clear them all
_SIDE = 0.2  # faces whose normal's z is within this of 0 are walls
_UP = 0.9  # and at least this, ground
_EDGE = math.radians(30.0)  # convex edges turning at least this much get EDGES decals
_BASE = 0.5  # metres over the target's foot that BASE decals keep under
_TRIES = 8  # tries per decal before a rule gives up on it
_OFFSET, _ANGLE = 0.002, 80.0  # project's offset and max_angle, for scatter's decals


# -- Pictures --------------------------------------------------------------------------------------


def _grid(size: int) -> tuple[Floats, Floats]:
    """Pixel centres in 0..1, x across and y up (row 0 the bottom)."""
    centres = (np.arange(size) + 0.5) / size
    x, y = np.meshgrid(centres, centres)
    return x, y


def _smooth(edge0: float, edge1: float, x: Floats) -> Floats:
    t = np.clip((x - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _strokes(size: int, segments: Floats, widths: Floats) -> Floats:
    """Coverage (0..1) of line segments (x0, y0, x1, y1 in 0..1) of the given widths (in 0..1)."""
    x, y = _grid(size)
    cover = np.zeros((size, size))
    pixel = 1.0 / size
    for (ax, ay, bx, by), width in zip(segments.tolist(), widths.tolist(), strict=True):
        reach = width / 2.0 + 2.0 * pixel
        c0 = max(int((min(ax, bx) - reach) * size), 0)
        c1 = min(int((max(ax, bx) + reach) * size) + 1, size)
        r0 = max(int((min(ay, by) - reach) * size), 0)
        r1 = min(int((max(ay, by) + reach) * size) + 1, size)
        if c0 >= c1 or r0 >= r1:
            continue
        px, py = x[r0:r1, c0:c1], y[r0:r1, c0:c1]
        dx, dy = bx - ax, by - ay
        t = np.clip(((px - ax) * dx + (py - ay) * dy) / max(dx * dx + dy * dy, 1e-12), 0.0, 1.0)
        gap = np.hypot(px - (ax + t * dx), py - (ay + t * dy))
        here = np.clip((width / 2.0 - gap) / pixel + 0.5, 0.0, 1.0)
        cover[r0:r1, c0:c1] = np.maximum(cover[r0:r1, c0:c1], here)
    return cover


def _crack(size: int, rng: np.random.Generator) -> F32:
    segments: list[tuple[float, float, float, float]] = []
    widths: list[float] = []
    start = float(rng.uniform(0.0, 2.0 * math.pi))  # three arms from the middle, then branches
    todo = [(0.5, 0.5, start + k * 2.0 * math.pi / 3.0 + float(rng.normal(0.0, 0.3)), 0.028, 0) for k in range(3)]
    while todo and len(segments) < 400:
        x, y, heading, width, depth = todo.pop()
        for _ in range(int(rng.integers(6, 14))):
            heading += float(rng.normal(0.0, 0.35))
            step = float(rng.uniform(0.02, 0.045))
            nx, ny = x + step * math.cos(heading), y + step * math.sin(heading)
            if not (0.04 < nx < 0.96 and 0.04 < ny < 0.96):
                break
            segments.append((x, y, nx, ny))
            widths.append(width)
            x, y, width = nx, ny, width * 0.93
            if depth < 3 and rng.random() < 0.25:
                todo.append((x, y, heading + float(rng.choice((-1.0, 1.0))) * float(rng.uniform(0.4, 1.0)),
                             width * 0.8, depth + 1))
    line_width = np.maximum(np.array(widths), 2.0 / size)
    cover = _strokes(size, np.array(segments).reshape(-1, 4), line_width)
    pixels = np.zeros((size, size, 4))
    pixels[..., :3] = 0.03
    pixels[..., 3] = cover
    return pixels.astype(np.float32)


def _grime(size: int, rng: np.random.Generator) -> F32:
    x, y = _grid(size)
    seed = int(rng.integers(1 << 30))
    noise = _fbm(size, 4, 6, seed).astype(np.float64)
    radius = np.hypot(x - 0.5, y - 0.5) * 2.0
    alpha = np.clip((noise - 0.3) * 2.5, 0.0, 1.0) * _smooth(1.0, 0.55, radius)
    pixels = np.zeros((size, size, 4))
    pixels[..., :3] = np.array([0.06, 0.045, 0.03])[None, None] * (0.6 + 0.8 * noise)[..., None]
    pixels[..., 3] = alpha
    return np.clip(pixels, 0.0, 1.0).astype(np.float32)


def _puddle(size: int, rng: np.random.Generator) -> F32:
    x, y = _grid(size)
    seed = int(rng.integers(1 << 30))
    wobble = _fbm(size, 3, 4, seed).astype(np.float64)
    detail = _fbm(size, 16, 3, seed + 1).astype(np.float64)
    stretch = float(rng.uniform(0.7, 1.0))
    radius = np.hypot((x - 0.5) / stretch, y - 0.5) * 2.0 + 0.5 * (wobble - 0.5)
    alpha = _smooth(0.85, 0.7, radius) * 0.92
    pixels = np.zeros((size, size, 4))
    pixels[..., :3] = np.array([0.04, 0.05, 0.065])[None, None] + 0.08 * (detail > 0.62)[..., None]
    pixels[..., 3] = alpha
    return np.clip(pixels, 0.0, 1.0).astype(np.float32)


def _poster(size: int, rng: np.random.Generator) -> F32:
    x, y = _grid(size)
    seed = int(rng.integers(1 << 30))
    wear = _fbm(size, 8, 4, seed).astype(np.float64)
    left, right, bottom, top = 0.14, 0.86, 0.06, 0.94
    inside = (x > left) & (x < right) & (y > bottom) & (y < top)
    edge = np.minimum.reduce([x - left, right - x, y - bottom, top - y])
    pixels = np.zeros((size, size, 4))
    pixels[..., :3] = np.array([0.82, 0.78, 0.68])
    border = inside & (edge < 0.035)
    hue = rng.random(3)
    pixels[border, :3] = 0.15 + 0.5 * hue
    for _ in range(int(rng.integers(3, 6))):  # the poster's blocks: a title, a picture, some lines
        bx0, by0 = rng.uniform(left + 0.06, right - 0.25), rng.uniform(bottom + 0.06, top - 0.2)
        bx1 = min(float(bx0 + rng.uniform(0.1, 0.5)), right - 0.06)
        by1 = min(float(by0 + rng.uniform(0.04, 0.3)), top - 0.06)
        block = (x > bx0) & (x < bx1) & (y > by0) & (y < by1)
        pixels[block, :3] = rng.random(3) * 0.8 + 0.1
    torn = inside & ((edge > 0.02) | (wear > 0.35))
    pixels[..., 3] = torn.astype(np.float64)
    pixels[..., :3] *= (0.8 + 0.3 * wear)[..., None]
    return np.clip(pixels, 0.0, 1.0).astype(np.float32)


def _graffiti(size: int, rng: np.random.Generator) -> F32:
    colour = np.array([rng.uniform(0.6, 1.0), rng.uniform(0.0, 0.5), rng.uniform(0.2, 1.0)])
    rng.shuffle(colour)
    fill = np.zeros((size, size))
    outline = np.zeros((size, size))
    for _ in range(int(rng.integers(2, 5))):
        controls = rng.uniform(0.15, 0.85, size=(int(rng.integers(4, 8)), 2))
        t = np.linspace(0.0, 1.0, 60)
        curve = np.zeros((len(t), 2))
        for k in range(len(controls) - 1):  # Catmull-Rom through the control points
            p0, p1 = controls[max(k - 1, 0)], controls[k]
            p2, p3 = controls[k + 1], controls[min(k + 2, len(controls) - 1)]
            part = (k / (len(controls) - 1) <= t) & (t <= (k + 1) / (len(controls) - 1))
            s = (t[part] * (len(controls) - 1) - k)[:, None]
            curve[part] = 0.5 * (2 * p1 + (-p0 + p2) * s + (2 * p0 - 5 * p1 + 4 * p2 - p3) * s * s
                                 + (-p0 + 3 * p1 - 3 * p2 + p3) * s * s * s)
        segments = np.c_[curve[:-1], curve[1:]]
        width = float(rng.uniform(0.04, 0.08))
        fill = np.maximum(fill, _strokes(size, segments, np.full(len(segments), width)))
        outline = np.maximum(outline, _strokes(size, segments, np.full(len(segments), width + 0.03)))
    pixels = np.zeros((size, size, 4))
    pixels[..., :3] = colour[None, None] * fill[..., None] + 0.02 * (1.0 - fill)[..., None]
    pixels[..., 3] = outline
    return np.clip(pixels, 0.0, 1.0).astype(np.float32)


def textures(kind: str, size: int = 512, *, seed: int = 0) -> np.ndarray:
    """
    A decal picture, RGBA (straight alpha, colours linear), size x size x 4 float32 in 0..1, row
    0 the bottom (as ``Image.pixels``): noise-built grime fading out from the middle, branching
    cracks, a puddle, a poster (paper, border and blocks, worn at the edges) or graffiti strokes
    with an outline. The same seed gives the same picture.

    :param kind: One of ``DECAL_KINDS``.
    :param size: Width and height in pixels, 8 to 4096.
    :param seed: Random seed.
    :return: The pixels.
    :raises TypeError: For arguments of the wrong type.
    :raises ValueError: For an unknown kind or a size out of range.
    """
    look = cast(str, choice(kind, "kind", DECAL_KINDS))
    side = whole(size, "size", low=8, high=_MOST_TEXTURE)
    rng = np.random.default_rng(whole(seed, "seed", low=0))
    make = {"GRIME": _grime, "CRACK": _crack, "PUDDLE": _puddle, "POSTER": _poster, "GRAFFITI": _graffiti}[look]
    return make(side, rng)


# -- Projecting ------------------------------------------------------------------------------------


def _target(value: object, arg: str = "target") -> bpy.types.Object:
    if not isinstance(value, bpy.types.Object) or value.type != 'MESH':
        raise TypeError(f"{arg} must be a mesh object, not {shown(value)}")
    return value


def _vector(value: object, arg: str, *, unit: bool = False) -> Floats:
    if isinstance(value, (str, bytes)) or not isinstance(value, (Sequence, np.ndarray)):
        raise TypeError(f"{arg} must be three numbers, not {shown(value)}")
    items = list(cast(Sequence[object], value))
    if len(items) != 3:
        raise ValueError(f"{arg} must be three numbers, not {len(items)}")
    vector = np.array([number(item, arg, low=-_MOST_SIZE, high=_MOST_SIZE) for item in items])
    if unit:
        length = float(np.linalg.norm(vector))
        if length < 1e-9:
            raise ValueError(f"{arg} must not be zero")
        vector /= length
    return vector


def _world_mesh(obj: bpy.types.Object) -> tuple[Floats, Ints, Floats]:
    """The object as the scene shows it, in world space: vertices, triangles, unit triangle normals."""
    depsgraph = bpy.context.evaluated_depsgraph_get()
    evaluated = obj.evaluated_get(depsgraph)
    mesh = evaluated.to_mesh()
    assert mesh is not None  # a mesh object always gives one
    try:
        co = np.zeros(len(mesh.vertices) * 3)
        mesh.vertices.foreach_get("co", co)
        mesh.calc_loop_triangles()
        tris = np.zeros(len(mesh.loop_triangles) * 3, dtype=np.int64)
        mesh.loop_triangles.foreach_get("vertices", tris)
    finally:
        evaluated.to_mesh_clear()
    matrix = np.array(evaluated.matrix_world, dtype=np.float64)
    points = co.reshape(-1, 3) @ matrix[:3, :3].T + matrix[:3, 3]
    tris = tris.reshape(-1, 3)
    if np.linalg.det(matrix[:3, :3]) < 0.0:  # mirrored: wind the triangles to face out again
        tris = tris[:, ::-1]
    corners = points[tris]
    normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    normals /= np.maximum(np.linalg.norm(normals, axis=1), 1e-300)[:, None]
    return points, tris, normals


def _frame(normal: Floats, angle: float) -> Floats:
    """Decal space's axes as rows (u across, v up, n out): v is world up laid into the plane (+Y facing up or down)."""
    up = np.array([0.0, 1.0, 0.0]) if abs(float(normal[2])) > 0.999 else np.array([0.0, 0.0, 1.0])
    v = up - normal * float(up @ normal)
    v /= float(np.linalg.norm(v))
    u = np.cross(v, normal)
    c, s = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    return np.array([u * c + v * s, v * c - u * s, normal])


def _clip(polygon: list[tuple[float, float, float]], axis: int, limit: float, sign: float
          ) -> list[tuple[float, float, float]]:
    """Sutherland-Hodgman: the part of a polygon where sign * p[axis] <= limit."""
    out: list[tuple[float, float, float]] = []
    count = len(polygon)
    for k in range(count):
        p, q = polygon[k], polygon[(k + 1) % count]
        dp, dq = sign * p[axis] - limit, sign * q[axis] - limit
        if dp <= 0.0:
            out.append(p)
        if (dp < 0.0 < dq) or (dq < 0.0 < dp):
            t = dp / (dp - dq)
            out.append((p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1]), p[2] + t * (q[2] - p[2])))
    return out


def _pieces(points: Floats, tris: Ints, normals: Floats, location: Floats, axes: Floats, half: Floats,
            offset: float, max_angle: float) -> list[list[tuple[float, float, float]]]:
    """
    The target's faces facing within ``max_angle`` of the decal, each corner moved off the surface
    (by ``offset`` along the face's normal; where faces meet, far enough along their mitre to
    clear each by ``offset``), clipped to the decal box: polygons in decal space.
    """
    facing = normals @ axes[2] >= math.cos(math.radians(max_angle)) - 1e-12
    local = (points - location) @ axes.T
    reach = half + _MOST_MITRE * offset
    corner = local[tris]
    near = facing & (corner.min(axis=1) <= reach).all(axis=1) & (corner.max(axis=1) >= -reach).all(axis=1)
    chosen = np.flatnonzero(near)
    if not len(chosen):
        return []
    used = tris[chosen]
    total = np.zeros((len(points), 3))
    np.add.at(total, used.ravel(), np.repeat(normals[chosen], 3, axis=0))
    mitre = total / np.maximum(np.linalg.norm(total, axis=1), 1e-12)[:, None]
    least = np.ones(len(points))
    np.minimum.at(least, used.ravel(), np.sum(mitre[used.ravel()] * np.repeat(normals[chosen], 3, axis=0), axis=1))
    lift = mitre * (offset / np.clip(least, 1.0 / _MOST_MITRE, 1.0))[:, None]
    moved = (points + lift - location) @ axes.T
    pieces: list[list[tuple[float, float, float]]] = []
    for tri in used.tolist():
        polygon = [cast(tuple[float, float, float], tuple(moved[i].tolist())) for i in tri]
        for axis in range(3):
            for sign in (1.0, -1.0):
                polygon = _clip(polygon, axis, float(half[axis]), sign)
                if len(polygon) < 3:
                    break
            if len(polygon) < 3:
                break
        if len(polygon) >= 3:
            flat = np.array(polygon)
            area = np.linalg.norm(np.sum(np.cross(flat, np.roll(flat, -1, axis=0)), axis=0))
            if area > 1e-12:
                pieces.append(polygon)
    return pieces


def _cell(value: object) -> tuple[int, int, int, int] | None:
    if value is None:
        return None
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence) or len(value) != 4:
        raise TypeError(f"cell must be (columns, rows, column, row) or None, not {shown(value)}")
    columns, rows, column, row = (whole(item, "cell", low=0, high=1 << 16) for item in value)
    if columns < 1 or rows < 1 or column >= columns or row >= rows:
        raise ValueError(f"cell must have at least one column and row, and column < columns and row < rows, "
                         f"not {shown(value)}")
    return columns, rows, column, row


def _image(value: object, name: str, created: list[bpy.types.ID]) -> bpy.types.Image | None:
    """The decal's picture: an image's name, a file, or pixels (H x W x 3 or 4, row 0 the bottom)."""
    if value is None:
        return None
    if isinstance(value, str):
        found = bpy.data.images.get(value)
        if found is not None:
            return found
        known = {item.as_pointer() for item in bpy.data.images}
        try:
            loaded = bpy.data.images.load(value, check_existing=True)
        except RuntimeError as error:
            raise ValueError(f"image: {value!r} is no image and no file Blender can read") from error
        if loaded.as_pointer() not in known:  # one already loaded from the file is the caller's
            created.append(loaded)
        return loaded
    if isinstance(value, np.ndarray):
        pixels = np.asarray(value, dtype=np.float32)
        if pixels.ndim != 3 or pixels.shape[2] not in (3, 4) or min(pixels.shape[:2]) < 1:
            raise ValueError(f"image: pixels must be H x W x 3 or 4, not shape {pixels.shape}")
        if pixels.shape[2] == 3:
            pixels = np.concatenate([pixels, np.ones((*pixels.shape[:2], 1), dtype=np.float32)], axis=2)
        height, width = pixels.shape[:2]
        made = bpy.data.images.new(name, width, height, alpha=True, float_buffer=True)
        created.append(made)
        made.pixels.foreach_set(cast(Sequence[float], cast(object, np.ascontiguousarray(pixels).ravel())))
        return keep(made)  # saved with the blend file
    raise TypeError(f"image must be an image name, a file, pixels or None, not {type(value).__name__}")


def _material(picture: bpy.types.Image | None, created: list[bpy.types.ID]) -> bpy.types.Material:
    """The decal material for a picture: its colour, cut where its alpha is under 0.5 (one per picture)."""
    tag = picture.name if picture is not None else ""
    name = f"AgentDecal_{tag}" if tag else "AgentDecal"
    for existing in bpy.data.materials:
        if existing.name.startswith(name) and existing.get(DECAL_RECORD) == tag:
            return existing
    material = bpy.data.materials.new(name)
    created.append(material)
    material.use_nodes = True
    tree = material.node_tree
    assert tree is not None
    nodes, links = tree.nodes, tree.links
    nodes.clear()
    shader = nodes.new("ShaderNodeBsdfPrincipled")
    output = nodes.new("ShaderNodeOutputMaterial")
    _ = links.new(shader.outputs["BSDF"], output.inputs["Surface"])
    if picture is not None:
        texture = nodes.new("ShaderNodeTexImage")
        texture.image = picture  # pyright: ignore[reportAttributeAccessIssue]
        clip = nodes.new("ShaderNodeMath")
        clip.operation = 'GREATER_THAN'  # pyright: ignore[reportAttributeAccessIssue]
        clip.inputs[1].default_value = 0.4999  # pyright: ignore[reportAttributeAccessIssue]
        _ = links.new(texture.outputs["Color"], shader.inputs["Base Color"])
        _ = links.new(texture.outputs["Alpha"], clip.inputs[0])
        _ = links.new(clip.outputs["Value"], shader.inputs["Alpha"])
    material.surface_render_method = 'DITHERED'
    material[DECAL_RECORD] = tag
    return material


def project(target: bpy.types.Object, location: Sequence[float], normal: Sequence[float], *,
            size: tuple[float, float] = (1.0, 1.0), angle: float = 0.0, image: str | np.ndarray | None = None,
            cell: tuple[int, int, int, int] | None = None, offset: float = 0.002, max_angle: float = 80.0,
            name: str | None = None, part: str | None = None) -> bpy.types.Object:
    """
    A decal on ``target``: a new mesh of the target's faces (as the scene shows them, in world
    space) inside the decal box that face within ``max_angle`` of ``normal``, clipped to the box
    (Sutherland-Hodgman in decal space) and lifted ``offset`` off them (along each face's normal;
    where faces meet, along their mitre far enough to clear each by ``offset``).

    Decal space: u across, v up, n along ``normal``. v is world up laid into the decal's plane
    (+Y for a decal facing straight up or down), and ``angle`` turns u and v about n
    (counterclockwise seen from the front). The box is ``size`` (u, v) metres across and as deep
    as its larger side, centred on ``location``.

    UVs map the box onto 0..1, or into ``cell`` of an atlas: (columns, rows, column, row), row 0
    the top row as ``image.atlas`` lays it out. The material shows ``image`` cut where its alpha
    is under 0.5 (one material per picture, made once). The object is parented to the target,
    keeps its place in the world, goes in the target's collection, and records
    ``agent_decal`` (target, location, normal, size, angle). The target is not changed.

    :param target: The mesh object the decal lies on.
    :param location: The decal's centre in world space.
    :param normal: The direction it faces (world space; any length but zero).
    :param size: Width and height in metres.
    :param angle: Degrees it turns about its normal.
    :param image: An image's name or file, pixels (H x W x 3 or 4 floats, row 0 the bottom, as
        ``textures`` gives), or None for a plain grey decal.
    :param cell: The atlas cell its UVs fill, or None for the whole picture.
    :param offset: Metres off the surface.
    :param max_angle: The most degrees a face may turn from ``normal`` and still be covered.
    :param name: The object's name; None is "<target>_decal". Blender adds ``.001`` if it is taken.
    :param part: The part (``agent.parts``) its faces are in; None is ``decal``.
    :return: The decal object.
    :raises TypeError: For a target that is not a mesh object, or arguments of the wrong type.
    :raises ValueError: For a zero normal, values out of range, a bad cell or picture, or a box
        that holds no faces facing the decal. A failure leaves the scene as it was.
    """
    obj = _target(target)
    centre = _vector(location, "location")
    facing = _vector(normal, "normal", unit=True)
    size_value = cast(object, size)
    if isinstance(size_value, (str, bytes)) or not isinstance(size_value, Sequence) \
            or len(size_value) != 2:
        raise TypeError(f"size must be (width, height) in metres, not {shown(size_value)}")
    width, height = (number(item, "size", low=0.0, high=_MOST_SIZE, above=True)
                     for item in size_value)
    turn = number(angle, "angle", low=-1e6, high=1e6)
    atlas_cell = _cell(cell)
    lift = number(offset, "offset", low=0.0, high=1.0)
    widest = number(max_angle, "max_angle", low=0.0, high=180.0, above=True)
    if name is not None and (not isinstance(cast(object, name), str) or not name):
        raise TypeError(f"name must be a non-empty string or None, not {shown(name)}")
    label = name if name is not None else f"{obj.name}_decal"
    own_part = "decal" if part is None else check_name(part)
    return _project(obj, _world_mesh(obj), centre, facing, (width, height), turn, image, atlas_cell, lift, widest,
                    label, own_part)


def _near(tree: BVHTree | None, mesh: tuple[Floats, Ints, Floats], centre: Floats, radius: float
          ) -> tuple[Floats, Ints, Floats]:
    """The mesh's triangles with a point within ``radius`` of ``centre``, in their order, corners renumbered."""
    points, tris, normals = mesh
    found = [] if tree is None else sorted(index for _co, _normal, index, _distance
                                           in tree.find_nearest_range(centre.tolist(), radius))
    if not found:
        return np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64), np.zeros((0, 3))
    chosen = np.array(found, dtype=np.int64)
    used, renumbered = np.unique(tris[chosen], return_inverse=True)
    return points[used], renumbered.reshape(-1, 3), normals[chosen]


class _NoSurface(ValueError):
    """A decal box holding no faces that face the decal: ``scatter`` tries elsewhere."""


def _project(obj: bpy.types.Object, mesh: tuple[Floats, Ints, Floats], centre: Floats, facing: Floats,
             size: tuple[float, float], turn: float, image: bpy.types.Image | str | np.ndarray | None,
             cell: tuple[int, int, int, int] | None, lift: float, widest: float, label: str, part: str,
             ) -> bpy.types.Object:
    """``project`` with its arguments checked, given the target's world mesh (or its part near the decal)."""
    width, height = size
    axes = _frame(facing, turn)
    half = np.array([width / 2.0, height / 2.0, max(width, height) / 2.0])
    points, tris, normals = mesh
    pieces = _pieces(points, tris, normals, centre, axes, half, lift, widest)
    if not pieces:
        raise _NoSurface(f"the decal box at {centre.round(4).tolist()} holds no faces of {obj.name!r} facing within "
                         f"{widest:g} degrees of {facing.round(4).tolist()}")
    created: list[bpy.types.ID] = []
    try:
        picture = image if isinstance(image, bpy.types.Image) else _image(image, f"{label}_image", created)
        material = _material(picture, created)
        decal = _build(label, pieces, centre, axes, half, cell, created)
        decal.data.materials.append(material)  # pyright: ignore[reportAttributeAccessIssue,reportOptionalMemberAccess]
        collection = obj.users_collection[0] if obj.users_collection else bpy.context.collection
        collection.objects.link(decal)
        decal.parent = obj
        decal.matrix_parent_inverse = obj.matrix_world.inverted()
        decal[DECAL_RECORD] = {"target": obj.name, "location": centre.tolist(), "normal": facing.tolist(),
                               "size": [width, height], "angle": turn, "kind": ""}
        _ = stamp(decal, part)
    except BaseException:
        for item in reversed(created):
            _remove(item)
        raise
    return decal


def _build(label: str, pieces: list[list[tuple[float, float, float]]], centre: Floats, axes: Floats,
           half: Floats, cell: tuple[int, int, int, int] | None, created: list[bpy.types.ID]) -> bpy.types.Object:
    """The decal object from its polygons (decal space): world positions, welded, UVs from u and v."""
    flat = np.array([p for polygon in pieces for p in polygon])
    sizes = [len(polygon) for polygon in pieces]
    world = centre + flat @ axes
    keys = np.round(world / 1e-6).astype(np.int64)  # weld the corners clipping made twice
    _unique, first, index = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    index = index.ravel()
    uv = (flat[:, :2] / half[:2] + 1.0) / 2.0
    if cell is not None:
        columns, rows, column, row = cell
        uv = (uv + np.array([column, rows - 1 - row])) / np.array([columns, rows])
    mesh = bpy.data.meshes.new(label)
    created.append(mesh)
    mesh.vertices.add(len(first))
    mesh.vertices.foreach_set("co", world[first].ravel())
    mesh.loops.add(len(flat))
    mesh.loops.foreach_set("vertex_index", index.astype(np.int32))
    mesh.polygons.add(len(pieces))
    starts = np.concatenate([[0], np.cumsum(sizes)[:-1]]).astype(np.int32)
    mesh.polygons.foreach_set("loop_start", starts)
    layer = mesh.uv_layers.new(name="UVMap")
    assert layer is not None
    layer.data.foreach_set("uv", uv.ravel())
    mesh.update(calc_edges=True)
    mesh.validate()
    decal = bpy.data.objects.new(label, mesh)
    created.append(decal)
    return decal


def _remove(item: bpy.types.ID) -> None:
    if isinstance(item, bpy.types.Object):
        bpy.data.objects.remove(item)
    elif isinstance(item, bpy.types.Mesh):
        bpy.data.meshes.remove(item)
    elif isinstance(item, bpy.types.Material):
        bpy.data.materials.remove(item)
    elif isinstance(item, bpy.types.Image):
        bpy.data.images.remove(item)


# -- Scattering ------------------------------------------------------------------------------------


_RULE_KEYS = ("kind", "count", "where", "size")


def _rules(value: object, layout: Mapping[str, tuple[int, int]]) -> list[tuple[str, int, str, float, float]]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise TypeError(f"rules must be a list of dicts, not {shown(value)}")
    found: list[tuple[str, int, str, float, float]] = []
    for k, rule in enumerate(value):
        where = f"rules[{k}]"
        if not isinstance(rule, Mapping):
            raise TypeError(f"{where} must be a dict, not {shown(rule)}")
        given = cast(Mapping[object, object], rule)
        unknown = [key for key in given if key not in _RULE_KEYS]
        if unknown:
            raise ValueError(f"{where} has unknown keys {unknown!r}; known are {', '.join(_RULE_KEYS)}")
        kind = given.get("kind")
        if not isinstance(kind, str) or kind not in layout:
            raise ValueError(f"{where}.kind must name a cell of the atlas ({', '.join(layout)}), not {shown(kind)}")
        count = whole(given.get("count", 1), f"{where}.count", low=0, high=_MOST_DECALS)
        place = cast(str, choice(given.get("where", "WALLS"), f"{where}.where", PLACES))
        sizes = given.get("size", (0.5, 1.0))
        if isinstance(sizes, (str, bytes)) or not isinstance(sizes, Sequence) or len(sizes) != 2:
            raise TypeError(f"{where}.size must be [smallest, largest] in metres, not {shown(sizes)}")
        low, high = (number(item, f"{where}.size", low=0.0, high=_MOST_SIZE, above=True)
                     for item in sizes)
        if low > high:
            raise ValueError(f"{where}.size must go from small to large, not {shown(sizes)}")
        found.append((kind, count, place, low, high))
    return found


def _atlas(value: object) -> tuple[F32, dict[str, tuple[int, int]], int, int]:
    """The sheet (row 0 the bottom), its layout, and its columns and rows."""
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence) or len(value) != 2:
        raise TypeError(f"atlas must be (sheet, layout) as image.atlas gives it, not {shown(value)}")
    sheet_value, layout_value = value
    if not isinstance(sheet_value, np.ndarray) or sheet_value.ndim != 3 or sheet_value.shape[2] != 4:
        raise ValueError("atlas: the sheet must be an H x W x 4 array")
    if not isinstance(layout_value, Mapping) or not layout_value:
        raise ValueError("atlas: the layout must map cell names to (column, row)")
    layout: dict[str, tuple[int, int]] = {}
    for key, place in cast(Mapping[object, object], layout_value).items():
        if not isinstance(key, str) or isinstance(place, (str, bytes)) or not isinstance(place, Sequence) \
                or len(place) != 2:
            raise ValueError(f"atlas: layout entries must be name: (column, row), not {shown(key)}: {shown(place)}")
        column, row = (whole(item, "atlas", low=0, high=1 << 16) for item in place)
        layout[key] = (column, row)
    rows = max(row for _column, row in layout.values()) + 1
    cell_size = sheet_value.shape[0] // rows
    if cell_size < 1 or cell_size * rows != sheet_value.shape[0] or sheet_value.shape[1] % cell_size:
        raise ValueError(f"atlas: a sheet of {sheet_value.shape[1]} x {sheet_value.shape[0]} px does not hold "
                         f"{rows} rows of square cells")
    columns = sheet_value.shape[1] // cell_size
    if max(column for column, _row in layout.values()) >= columns:
        raise ValueError(f"atlas: the layout has a column past the sheet's {columns}")
    return np.asarray(sheet_value, dtype=np.float32), layout, columns, rows


def _edges(obj: bpy.types.Object) -> tuple[Floats, Floats, Floats]:
    """The convex edges (turning at least 30 degrees) in world space: starts, ends, mean normals."""
    depsgraph = bpy.context.evaluated_depsgraph_get()
    evaluated = obj.evaluated_get(depsgraph)
    mesh = evaluated.to_mesh()
    assert mesh is not None  # a mesh object always gives one
    try:
        co = np.zeros(len(mesh.vertices) * 3)
        mesh.vertices.foreach_get("co", co)
        ends = np.zeros(len(mesh.edges) * 2, dtype=np.int64)
        mesh.edges.foreach_get("vertices", ends)
        corner_edges = np.zeros(len(mesh.loops), dtype=np.int64)
        mesh.loops.foreach_get("edge_index", corner_edges)
        corner_verts = np.zeros(len(mesh.loops), dtype=np.int64)
        mesh.loops.foreach_get("vertex_index", corner_verts)
        totals = np.zeros(len(mesh.polygons), dtype=np.int64)
        mesh.polygons.foreach_get("loop_total", totals)
        starts = np.zeros(len(mesh.polygons), dtype=np.int64)
        mesh.polygons.foreach_get("loop_start", starts)
    finally:
        evaluated.to_mesh_clear()
    matrix = np.array(evaluated.matrix_world, dtype=np.float64)
    points = co.reshape(-1, 3) @ matrix[:3, :3].T + matrix[:3, 3]
    ends = ends.reshape(-1, 2)
    corner_faces = np.zeros(len(corner_edges), dtype=np.int64)
    within = np.arange(len(corner_edges)) - np.repeat(np.cumsum(totals) - totals, totals)
    corner_faces[np.repeat(starts, totals) + within] = np.repeat(np.arange(len(totals)), totals)
    following = np.repeat(starts, totals) + (within + 1) % np.repeat(totals, totals)
    here = points[corner_verts[np.repeat(starts, totals) + within]]
    there = points[corner_verts[following]]
    area = np.zeros((len(totals), 3))
    np.add.at(area, corner_faces[np.repeat(starts, totals) + within], np.cross(here, there))
    if np.linalg.det(matrix[:3, :3]) < 0.0:
        area = -area
    normals = area / np.maximum(np.linalg.norm(area, axis=1), 1e-300)[:, None]
    centres = np.zeros((len(totals), 3))
    np.add.at(centres, corner_faces, points[corner_verts])
    centres /= np.maximum(totals, 1)[:, None]
    order = np.argsort(corner_edges, kind="stable")
    pair = corner_edges[order][1:] == corner_edges[order][:-1]
    edge = corner_edges[order][:-1][pair]
    a, b = corner_faces[order][:-1][pair], corner_faces[order][1:][pair]
    turn = np.arccos(np.clip(np.sum(normals[a] * normals[b], axis=1), -1.0, 1.0))
    convex = np.sum((centres[b] - centres[a]) * normals[a], axis=1) < 0.0
    keep = convex & (turn >= _EDGE)
    mean = normals[a][keep] + normals[b][keep]
    mean /= np.maximum(np.linalg.norm(mean, axis=1), 1e-12)[:, None]
    return points[ends[edge[keep], 0]], points[ends[edge[keep], 1]], mean


def _band(corners: Floats, top: float) -> tuple[Floats, Floats]:
    """Triangles clipped to z <= top, fanned back into triangles: (corners, areas)."""
    out: list[list[tuple[float, float, float]]] = []
    for tri in corners.tolist():
        polygon = _clip([cast(tuple[float, float, float], tuple(p)) for p in tri], 2, top, 1.0)
        out.extend([[polygon[0], polygon[i], polygon[i + 1]] for i in range(1, len(polygon) - 1)])
    if not out:
        return np.zeros((0, 3, 3)), np.zeros(0)
    fan = np.array(out)
    return fan, 0.5 * np.linalg.norm(np.cross(fan[:, 1] - fan[:, 0], fan[:, 2] - fan[:, 0]), axis=1)


def _reach(side: float) -> float:
    """How far from its centre a scattered decal of ``side`` metres looks: its box, lifted, and a hair."""
    return side * math.sqrt(3.0) / 2.0 + _MOST_MITRE * _OFFSET + 0.01


def scatter(target: bpy.types.Object, atlas: tuple[np.ndarray, Mapping[str, tuple[int, int]]], *,
            rules: Sequence[Mapping[str, Any]], seed: int = 0, part: str | None = None) -> list[bpy.types.Object]:
    """
    Decals scattered over ``target`` by rules, in order, all from one atlas: one image and one
    material, made by the first call given this sheet and shared by every later one. A rule is a
    dict:

    - ``kind``: the atlas cell to show (a name of its layout);
    - ``count``: how many (default 1; at most 10,000 over all the rules);
    - ``where``: one of ``PLACES`` (default ``WALLS``): EDGES on convex edges turning at least 30
      degrees, facing between their faces (like the CURVATURE mesh map's convex edges); BASE on
      walls (faces within about 12 degrees of vertical) within 0.5 m over the target's lowest
      point; WALLS on walls anywhere; GROUND on faces turned up;
    - ``size``: [smallest, largest] side in metres of the square decals (default [0.5, 1]).

    Places are picked at random by area (by length on edges), turned at random (walls by up to
    15 degrees). A decal that finds no faces is tried elsewhere, 8 times at most. Each decal is
    ``project``'s, its ``agent_decal`` record also naming its ``kind``. One call clips at most
    2,000,000 of the target's triangles in all (each decal those within its reach): rules asking
    for more, by the target's mean triangle, are refused before any is made.

    :param target: The mesh object (a collection instance, as ``kit.assemble``'s cells are, is
        not one: make it real first).
    :param atlas: (sheet, layout) as ``image.atlas(..., origin="BOTTOM")`` gives it: an H x W x 4
        array, row 0 the bottom, and cell name -> (column, row), row 0 the top row.
    :param rules: The rules.
    :param seed: Random seed: the same seed, target and rules give the same decals.
    :param part: The part (``agent.parts``) every decal's faces are in; None is ``decal``.
    :return: The decal objects.
    :raises TypeError: For arguments of the wrong type.
    :raises ValueError: For a rule naming no cell of the atlas or an unknown place, values out of
        range, over 10,000 decals in all, decals meeting over 2,000,000 triangles in all (named
        by the rule whose sizes ask the most), or a target with no faces of a rule's place. A
        failure leaves the scene as it was, and so does a call that lands no decal (it returns []).
    """
    obj = _target(target)
    own_part = "decal" if part is None else check_name(part)
    sheet, layout, columns, rows = _atlas(atlas)
    plans = _rules(rules, layout)
    total = sum(count for _kind, count, _place, _low, _high in plans)
    if total > _MOST_DECALS:
        raise ValueError(f"rules: {total} decals in all, over {_MOST_DECALS}")
    rng = np.random.default_rng(whole(seed, "seed", low=0))
    points, tris, normals = _world_mesh(obj)  # read once: each decal looks at the part near it
    tree = BVHTree.FromPolygons(points.tolist(), tris.tolist(), all_triangles=True) if len(tris) else None
    corners = points[tris]
    areas = 0.5 * np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1)
    mean = float(areas.sum()) / len(areas) if len(areas) else 0.0
    guesses = [count * min(float(len(tris)), math.pi * _reach(high) ** 2 / mean) if mean > 0.0 else 0.0
               for _kind, count, _place, _low, high in plans]  # triangles within reach of each rule's decals
    if sum(guesses) > _MOST_NEAR:
        k = int(np.argmax(guesses))
        raise ValueError(f"rules[{k}].size: {plans[k][1]} decals up to {plans[k][4]:g} m would clip about "
                         f"{guesses[k]:.3g} of {obj.name!r}'s triangles ({sum(guesses):.3g} for the call), over the "
                         f"{_MOST_NEAR} one call may; give smaller decals, fewer of them, or a coarser target")
    walls = np.abs(normals[:, 2]) <= _SIDE
    foot = float(points[:, 2].min()) if len(points) else 0.0
    surfaces: dict[str, tuple[Floats, Floats, Floats]] = {}
    for _kind, _count, place, _low, _high in plans:
        if place in surfaces:
            continue
        if place == "EDGES":
            starts, ends, mean = _edges(obj)
            surfaces[place] = (np.stack([starts, ends], axis=1), np.linalg.norm(ends - starts, axis=1), mean)
        elif place == "BASE":
            pieces, weights = [], []
            for k in np.flatnonzero(walls):
                fan, fan_areas = _band(corners[k][None], foot + _BASE)
                pieces.append((fan, np.repeat(normals[k][None], len(fan), axis=0)))
                weights.append(fan_areas)
            fans = np.concatenate([p[0] for p in pieces]) if pieces else np.zeros((0, 3, 3))
            fan_normals = np.concatenate([p[1] for p in pieces]) if pieces else np.zeros((0, 3))
            surfaces[place] = (fans, np.concatenate(weights) if weights else np.zeros(0), fan_normals)
        else:
            chosen = walls if place == "WALLS" else normals[:, 2] >= _UP
            surfaces[place] = (corners[chosen], areas[chosen], normals[chosen])
        if not len(surfaces[place][1]) or float(surfaces[place][1].sum()) <= 0.0:
            raise ValueError(f"rules: {obj.name!r} has no {place} faces to put decals on")
    created: list[bpy.types.ID] = []
    made: list[bpy.types.Object] = []
    try:
        pixels = np.ascontiguousarray(sheet)
        digest = hashlib.sha256(str(pixels.shape).encode() + pixels.tobytes()).hexdigest()
        picture = next((item for item in bpy.data.images if item.get(_ATLAS_RECORD) == digest), None)
        if picture is None:  # the first call with this sheet
            picture = bpy.data.images.new("AgentDecalAtlas", sheet.shape[1], sheet.shape[0], alpha=True,
                                          float_buffer=True)
            created.append(picture)
            picture.pixels.foreach_set(cast(Sequence[float], cast(object, pixels.ravel())))
            picture[_ATLAS_RECORD] = digest
            _ = keep(picture)
        met = 0  # triangles the decals have clipped
        _ = _material(picture, created)  # made here, so the decals share it and a failure takes it away
        for kind, count, place, low, high in plans:
            shapes, weights, faces_normal = surfaces[place]
            cdf = (weights / weights.sum()).cumsum()  # as rng.choice(p=...) draws, once per rule
            cdf /= cdf[-1]
            column, row = layout[kind]
            for _ in range(count):
                for _attempt in range(_TRIES):
                    pick = int(np.searchsorted(cdf, rng.random(), side="right"))
                    if place == "EDGES":
                        t = float(rng.random())
                        at = shapes[pick][0] + (shapes[pick][1] - shapes[pick][0]) * t
                    else:
                        r1, r2 = math.sqrt(float(rng.random())), float(rng.random())
                        tri = shapes[pick]
                        at = (1.0 - r1) * tri[0] + r1 * (1.0 - r2) * tri[1] + r1 * r2 * tri[2]
                    side = float(rng.uniform(low, high))
                    turn = float(rng.uniform(-15.0, 15.0)) if place in ("WALLS", "BASE") else float(rng.uniform(0, 360))
                    length = float(np.linalg.norm(faces_normal[pick]))
                    if not length > 0.0:  # a face with no area faces nowhere
                        continue
                    near = _near(tree, (points, tris, normals), at, _reach(side))
                    met += len(near[1])
                    if met > _MOST_NEAR:  # denser where they go than the mean triangle told
                        raise ValueError(f"rules: the decals met over {_MOST_NEAR} of {obj.name!r}'s triangles, the "
                                         "most one call may clip; give smaller decals, fewer of them, or a coarser target")
                    try:
                        decal = _project(obj, near, at,
                                         faces_normal[pick] / length, (side, side), turn, picture,
                                         (columns, rows, column, row), _OFFSET, _ANGLE, f"{obj.name}_decal",
                                         own_part)
                    except _NoSurface:
                        continue
                    made.append(decal)
                    record = dict(decal[DECAL_RECORD])
                    record["kind"] = kind
                    decal[DECAL_RECORD] = record
                    break
    except BaseException:
        for decal in made:
            mesh = decal.data
            bpy.data.objects.remove(decal)
            if isinstance(mesh, bpy.types.Mesh) and mesh.users == 0:
                bpy.data.meshes.remove(mesh)
        for item in reversed(created):
            _remove(item)
        raise
    if not made:  # no decal landed: the image and material this call made go too
        for item in reversed(created):
            _remove(item)
    return made
