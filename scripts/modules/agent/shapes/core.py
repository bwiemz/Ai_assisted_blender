# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Shape builders: lofts, sweeps, lathes and tubes as clean quad meshes, their UVs laid as they are
built (straight strips in metres), seams and sharp edges marked, each remembering its arguments
so ``rebuild`` can make it again with some changed.

UVs: the side is one straight strip, u along the profile and v along the path, each the
average arc length in metres times ``uv_scale`` (so a texture's grain runs straight and its
density is even where the sections are alike in size; a section twice the size gets half the
density, as with cylindrical mapping); each cap is laid flat beside it, in metres too.
"""

from __future__ import annotations

__all__ = (
    "CAPS",
    "lathe",
    "loft",
    "rebuild",
    "sweep",
    "tube",
)

import inspect
import json
import math
import warnings
from collections.abc import Callable, Hashable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, cast

import bmesh
import bpy
import numpy as np
import numpy.typing as npt
from mathutils import Vector, geometry

from .._numbers import number, real, shown, whole
from ..parts import GROUP_PREFIX, check_name, stamp

Array = npt.NDArray[np.float64]

#: Ways to close a ring's end: one n-gon, a triangle fan, or quads round a centre vertex.
CAPS: tuple[str, ...] = ("NGON", "FAN", "QUAD")
#: The most steps round a lathe, a tube or an arch.
MOST_AROUND = 1024
#: UV units left between islands.
_GAP = 0.1

#: Builder name -> function, for ``rebuild`` (``BUILDERS`` lists the names).
REGISTRY: dict[str, Callable[..., bpy.types.Object]] = {}


def builder(function: Callable[..., bpy.types.Object]) -> Callable[..., bpy.types.Object]:
    """Register a builder for ``rebuild`` under its function name."""
    REGISTRY[function.__name__] = function
    return function


# -- Arguments ---------------------------------------------------------------------------------


def flag(value: object, arg: str) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{arg} must be True or False, not {value!r}")
    return value


def choice(value: object, arg: str, options: Sequence[str], *, none: bool = False) -> str | None:
    if value is None and none:
        return None
    if not isinstance(value, str) or value not in options:
        allowed = ", ".join(options) + (" or None" if none else "")
        raise ValueError(f"{arg} must be one of {allowed}, not {value!r}")
    return value


def points(value: object, arg: str, dims: int, *, least: int) -> Array:
    """A list of ``dims``-D points (at least ``least``) as an array, else an error naming ``arg``."""
    if isinstance(value, (str, bytes)) or not isinstance(value, (Sequence, np.ndarray)):
        raise TypeError(f"{arg} must be a list of {dims}D points, not {type(value).__name__}")
    _no_text(value, arg)
    try:
        array = np.array(value, dtype=np.float64)
    except OverflowError:
        raise ValueError(f"{arg} has a coordinate too large for a float") from None
    except (TypeError, ValueError) as error:
        raise ValueError(f"{arg} must be a list of {dims}D points (numbers): {error}") from error
    if array.ndim != 2 or array.shape[1] != dims:
        raise ValueError(f"{arg} must be a list of {dims}D points, not an array of shape {array.shape}")
    if len(array) < least:
        raise ValueError(f"{arg} needs at least {least} points, not {len(array)}")
    if not np.isfinite(array).all():
        raise ValueError(f"{arg} has a coordinate that is not finite")
    return array


def _no_text(value: Sequence[object] | np.ndarray, arg: str) -> None:
    """Refuse strings and bools among points' coordinates, which numpy would take as numbers."""
    rows = [value] if isinstance(value, np.ndarray) else list(value)
    for k, row in enumerate(rows):
        if isinstance(row, np.ndarray):
            if row.dtype.kind in "bUS":
                raise TypeError(f"{arg} must hold numbers, not an array of {row.dtype}")
        elif isinstance(row, Sequence) and not isinstance(row, (str, bytes)):
            for item in row:
                if type(item) is not float and isinstance(item, (str, bytes, bool, np.bool_)):
                    raise TypeError(f"{arg}[{k}] must be numbers, not {shown(item)}")


def unrepeated(array: Array, least: int) -> Array:
    """``array`` without a last point that repeats its first (an outline given closed), if more than ``least`` remain."""
    if len(array) > least and float(np.linalg.norm(array[0] - array[-1])) < 1e-9:
        return array[:-1]
    return array


def name_arg(value: object) -> str:
    if not isinstance(value, str) or not value:
        raise TypeError(f"name must be a non-empty string, not {value!r}")
    return value


def stored(value: Any) -> Any:
    """An argument as JSON: arrays as lists, objects as {"object": name}."""
    if isinstance(value, bpy.types.Object):
        return {"object": value.name}
    if isinstance(value, np.ndarray):
        return cast(Array, value).tolist()
    if isinstance(value, Mapping):
        return {str(k): stored(v) for k, v in cast(Mapping[object, object], value).items()}
    if isinstance(value, (list, tuple)):
        return [stored(v) for v in cast(Sequence[object], value)]
    return value


# -- Building ----------------------------------------------------------------------------------


@dataclass
class Grid:
    """
    Rows of points, a row per place along the path and its points along the profile; quads join
    neighbouring rows. A row whose points all coincide is a pole (one vertex, triangles round it).
    """

    rows: Array  # (rows, points, 3)
    closed_profile: bool  # each row is a ring
    closed_path: bool  # the last row joins the first
    cap: str | None = None  # how the first and last rows are closed (a closed profile, an open path)
    lathe: Array | None = None  # a lathe's axis: its profile runs down the columns (u along them)
    round_profile: bool = False  # the profile is a circle: its corners are never sharp


class Layout:
    """UV islands side by side, left to right."""

    def __init__(self) -> None:
        self.u: float = 0.0

    def place(self, width: float) -> float:
        start = self.u
        self.u += width + _GAP
        return start


Key = Hashable


def _turns(line: Array, closed: bool) -> Array:
    """The angle (degrees) the polyline turns at each point (0 at an open line's ends)."""
    count = len(line)
    out = np.zeros(count)
    for k in range(count):
        if not closed and k in (0, count - 1):
            continue
        a, b = line[k] - line[k - 1], line[(k + 1) % count] - line[k]
        la, lb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
        if la > 1e-12 and lb > 1e-12:
            out[k] = math.degrees(math.acos(max(-1.0, min(1.0, float(a @ b) / (la * lb)))))
    return out


def _cap_uvs(ring: Array, order: Sequence[int], centre: Array) -> Array:
    """Planar UVs (metres) for a cap whose corners run in ``order``, counter-clockwise as seen from its front."""
    loop = ring[list(order)]
    normal = np.zeros(3)
    for k in range(len(loop)):  # Newell's method
        a, b = loop[k], loop[(k + 1) % len(loop)]
        normal += np.array([(a[1] - b[1]) * (a[2] + b[2]), (a[2] - b[2]) * (a[0] + b[0]), (a[0] - b[0]) * (a[1] + b[1])])
    length = float(np.linalg.norm(normal))
    normal = normal / length if length > 1e-12 else np.array([0.0, 0.0, 1.0])
    e1 = ring[0] - centre
    e1 = e1 - float(e1 @ normal) * normal
    e1 = e1 / max(float(np.linalg.norm(e1)), 1e-12)
    e2 = np.cross(normal, e1)
    offset = ring - centre
    return np.asarray(np.column_stack([offset @ e1, offset @ e2]), dtype=np.float64)


def add_grid(bm: bmesh.types.BMesh, grid: Grid, layout: Layout, uv_scale: float, smooth_angle: float) -> None:
    """Add ``grid`` to ``bm``: faces wound outward when it is closed, UVs, seams and sharp profile corners."""
    rows = grid.rows
    count, n = rows.shape[0], rows.shape[1]
    size = max(float(np.ptp(rows.reshape(-1, 3), axis=0).max()), 1e-6)
    pole = [float(np.linalg.norm(rows[r] - rows[r].mean(axis=0), axis=1).max()) <= 1e-7 * size for r in range(count)]
    columns = n if grid.closed_profile else n - 1
    steps = count if grid.closed_path else count - 1

    def key(r: int, j: int) -> Key:
        r %= count
        return ("pole", r) if pole[r] else (r, j % n)

    position: dict[Key, Array] = {}
    for r in range(count):
        for j in range(n):
            position[key(r, j)] = rows[r].mean(axis=0) if pole[r] else rows[r, j]

    # Arc lengths along each row and down each column, averaged: straight UV strips (no shear),
    # their density even where the sections are alike in size.
    along = np.zeros((count, columns + 1))
    for r in range(count):
        seg = np.linalg.norm(rows[r][(np.arange(columns) + 1) % n] - rows[r][:columns], axis=1)
        along[r, 1:] = np.cumsum(seg)
    down = np.zeros((n, steps + 1))
    for j in range(n):
        seg = np.linalg.norm(rows[(np.arange(steps) + 1) % count, j] - rows[:steps, j], axis=1)
        down[j, 1:] = np.cumsum(seg)

    solid = [r for r in range(count) if not pole[r]] or [0]
    across = along[solid].mean(axis=0)
    lengthwise = down.mean(axis=0)

    polygons: list[tuple[list[Key], list[tuple[float, float]], str]] = []
    for r in range(steps):
        for j in range(columns):
            corners = [(r, j), (r, j + 1), (r + 1, j + 1), (r + 1, j)]
            keys: list[Key] = []
            uvs: list[tuple[float, float]] = []
            for rr, jj in corners:
                k = key(rr, jj)
                if k in keys:
                    continue
                u = float(across[jj])
                if pole[rr % count]:  # a pole's corner sits above the middle of its face's other edge
                    u = 0.5 * float(across[j] + across[j + 1])
                keys.append(k)
                uvs.append((u, float(lengthwise[rr])))
            if len(keys) >= 3:
                polygons.append((keys, uvs, "side"))

    rims: list[int] = []
    if grid.cap is not None and grid.closed_profile and not grid.closed_path:
        for r, first in ((0, True), (count - 1, False)):
            if pole[r]:
                continue
            rims.append(r)
            order = list(range(n))[::-1] if first else list(range(n))
            centre = rows[r].mean(axis=0)
            flat = _cap_uvs(rows[r], order, centre)
            ring = [key(r, j) for j in order]
            if grid.cap == "NGON":
                polygons.append((ring, [tuple(flat[j]) for j in order], f"cap{r}"))
                continue
            middle: Key = ("centre", r)
            position[middle] = centre
            step = 1 if grid.cap == "FAN" else 2
            for start in range(0, n, step):
                span = [order[(start + d) % n] for d in range(step + 1)]
                if start + step > n:  # an odd ring's last piece is a triangle
                    span = span[:2]
                polygons.append(([key(r, j) for j in span] + [middle],
                                 [tuple(flat[j]) for j in span] + [(0.0, 0.0)], f"cap{r}"))

    # Wind it outward: by the sign of the volume it closes (open ends closed for the count), or
    # for a part-turned lathe, away from its axis.
    flip = False
    if grid.closed_profile:
        loops = [[position[k] for k in keys] for keys, _, _ in polygons]
        if not grid.closed_path:
            for r, first in ((0, True), (count - 1, False)):
                if r not in rims and not pole[r]:
                    loops.append(list(rows[r][::-1] if first else rows[r]))
        volume = 0.0
        for p in loops:
            for k in range(1, len(p) - 1):
                volume += float(np.dot(p[0], np.cross(p[k], p[k + 1])))
        flip = volume < 0.0
    elif grid.lathe is not None:
        outward = 0.0
        for keys, _, _ in polygons:
            face = np.array([position[k] for k in keys])
            normal = np.cross(face[1] - face[0], face[-1] - face[0])
            at = face.mean(axis=0)
            outward += float(normal @ (at - float(at @ grid.lathe) * grid.lathe))
        flip = outward < 0.0
    if flip:
        polygons = [(keys[::-1], [(-u, v) for u, v in uvs[::-1]], kind) for keys, uvs, kind in polygons]
    if grid.lathe is not None:  # u along the lathe's profile: turn the side's UVs a quarter (no mirror)
        polygons = [(keys, [(v, -u) for u, v in uvs] if kind == "side" else uvs, kind)
                    for keys, uvs, kind in polygons]

    # UVs: the side's island, then each cap's, left to right (metres x uv_scale).
    islands: dict[str, list[tuple[float, float]]] = {}
    for _, uvs, kind in polygons:
        islands.setdefault(kind, []).extend(uvs)
    shift: dict[str, tuple[float, float]] = {}
    for kind, uvs in islands.items():
        at = np.array(uvs)
        low = at.min(axis=0)
        width = float(at[:, 0].max() - low[0])
        shift[kind] = (layout.place(width * uv_scale) - low[0] * uv_scale, -low[1] * uv_scale)

    verts = {k: bm.verts.new(p.tolist()) for k, p in position.items()}
    layer = bm.loops.layers.uv.get("UVMap") or bm.loops.layers.uv.new("UVMap")
    for keys, uvs, kind in polygons:
        face = bm.faces.new([verts[k] for k in keys])
        face.smooth = True
        du, dv = shift[kind]
        for corner, (u, v) in zip(face.loops, uvs, strict=True):
            corner[layer].uv = (u * uv_scale + du, v * uv_scale + dv)

    def mark(a: Key, b: Key, *, seam: bool = False, sharp: bool = False) -> None:
        if a == b or a not in verts or b not in verts:
            return
        edge = bm.edges.get((verts[a], verts[b]))
        if edge is not None:
            edge.seam |= seam
            if sharp:
                edge.smooth = False

    if grid.closed_profile:  # the seam where each ring wraps
        for r in range(steps):
            mark(key(r, 0), key(r + 1, 0), seam=True)
    if grid.closed_path:  # and where the path does
        for j in range(columns):
            mark(key(0, j), key(0, j + 1), seam=True)
    for r in rims:
        for j in range(n):
            mark(key(r, j), key(r, j + 1), seam=True)
            edge = bm.edges.get((verts[key(r, j)], verts[key(r, (j + 1) % n)]))
            if edge is not None and len(edge.link_faces) == 2 and math.degrees(edge.calc_face_angle(0.0)) > smooth_angle:
                edge.smooth = False

    # Profile corners sharper than smooth_angle: the edges along the path through them.
    if grid.lathe is not None:
        turns = np.max([_turns(rows[:, j], grid.closed_path) for j in range(n)], axis=0)
        for r in np.flatnonzero(turns > smooth_angle).tolist():
            for j in range(columns):
                mark(key(r, j), key(r, j + 1), sharp=True)
    elif not grid.round_profile and not all(pole):
        turns = np.max([_turns(rows[r], grid.closed_profile) for r in range(count) if not pole[r]], axis=0)
        for j in np.flatnonzero(turns > smooth_angle).tolist():
            for r in range(steps):
                mark(key(r, j), key(r + 1, j), sharp=True)


def finish(bm: bmesh.types.BMesh, *, name: str, builder_name: str, args: Mapping[str, Any]) -> bpy.types.Object:
    """
    ``bm`` as a new mesh object in the active collection, its arguments in ``agent_shape``, every
    face in part ``args["part"]`` (``agent.parts``), or ``builder_name`` when that is None.
    """
    given = args.get("part")
    own_part = builder_name if given is None else check_name(given)
    record = json.dumps({"builder": builder_name, "args": stored(dict(args))})
    mesh = bpy.data.meshes.new(name)
    try:
        bm.to_mesh(mesh)
        mesh.update()
        obj = bpy.data.objects.new(name, mesh)
    except BaseException:
        bpy.data.meshes.remove(mesh)
        raise
    try:
        bpy.context.collection.objects.link(obj)  # refused when the active collection is linked from a library
        obj["agent_shape"] = record
        _ = stamp(obj, own_part)
    except BaseException:
        bpy.data.objects.remove(obj)
        bpy.data.meshes.remove(mesh)
        raise
    return obj


def build(grids: Sequence[Grid], *, name: str, builder_name: str, args: Mapping[str, Any], uv_scale: float,
          smooth_angle: float) -> bpy.types.Object:
    bm = bmesh.new()
    try:
        layout = Layout()
        for grid in grids:
            add_grid(bm, grid, layout, uv_scale, smooth_angle)
        return finish(bm, name=name, builder_name=builder_name, args=args)
    finally:
        bm.free()


# -- Paths and frames --------------------------------------------------------------------------


def path_points(path: object, arg: str = "path") -> tuple[Array, bool]:
    """A path's points (world space) and whether it closes: a list of 3D points or a curve object."""
    if isinstance(path, bpy.types.Object):
        bpy.context.view_layer.update()  # its world matrix, and its parents', may lag a move made this script
        curve = path.data
        if not isinstance(curve, bpy.types.Curve) or path.type != 'CURVE' or not curve.splines:
            raise TypeError(f"{arg} must be a list of 3D points or a curve object with a spline, not {path.name!r}")
        spline = curve.splines[0]
        if spline.type == 'BEZIER':
            knots = list(spline.bezier_points)
            pairs = list(zip(knots, knots[1:] + knots[:1], strict=True))[: None if spline.use_cyclic_u else -1]
            line: list[Vector] = []
            for a, b in pairs:
                part = geometry.interpolate_bezier(a.co, a.handle_right, b.handle_left, b.co,
                                                   max(2, spline.resolution_u + 1))
                line += part[:-1]
            if not spline.use_cyclic_u:
                line.append(knots[-1].co)
            local = np.array([v[:] for v in line], dtype=np.float64)
        elif spline.type == 'POLY':
            local = np.array([p.co[:3] for p in spline.points], dtype=np.float64)
        else:
            raise ValueError(f"{arg}: {path.name!r} is a {spline.type} spline; make it Bezier or Poly")
        matrix = np.array(path.matrix_world, dtype=np.float64)
        line_points = local @ matrix[:3, :3].T + matrix[:3, 3]
        if len(line_points) < 2:
            raise ValueError(f"{arg}: {path.name!r} has fewer than 2 points")
        return line_points, bool(spline.use_cyclic_u)
    return points(path, arg, 3, least=2), False


def _rotate(v: Array, axis: Array, angle: float) -> Array:
    """``v`` turned by ``angle`` radians about the unit ``axis`` (Rodrigues)."""
    c, s = math.cos(angle), math.sin(angle)
    return v * c + np.cross(axis, v) * s + axis * float(axis @ v) * (1.0 - c)


def frames(line: Array, closed: bool, up: Array | None) -> tuple[Array, Array, Array]:
    """
    Tangents and rotation-minimising normals (double reflection, Wang et al. 2008) along a path;
    with ``up``, each normal is instead ``up`` made square to the tangent. Also each point's arc
    length. A closed path spreads the normals' mismatch where it joins over its length.
    """
    count = len(line)
    seg = np.array([line[(k + 1) % count] - line[k] for k in range(count if closed else count - 1)])
    lengths = np.linalg.norm(seg, axis=1)
    if (lengths < 1e-12).any():
        k = int(np.argmax(lengths < 1e-12))
        raise ValueError(f"path: points {k} and {(k + 1) % count} are in the same place")
    unit = seg / lengths[:, None]
    tangent = np.zeros((count, 3))
    for k in range(count):
        before = unit[k - 1] if (closed or k > 0) else None
        after = unit[k] if (closed or k < count - 1) else None
        if before is None and after is not None:
            tangent[k] = after
        elif after is None and before is not None:
            tangent[k] = before
        elif before is not None and after is not None:
            both = before + after
            norm = float(np.linalg.norm(both))
            tangent[k] = both / norm if norm > 1e-9 else after
    arc = np.concatenate([[0.0], np.cumsum(lengths)])

    reference = np.array([0.0, 0.0, 1.0]) if up is None else up
    if float(np.linalg.norm(np.cross(reference, tangent[0]))) < 1e-6:
        reference = np.array([0.0, 1.0, 0.0])
    normal = np.zeros((count, 3))
    normal[0] = reference - float(reference @ tangent[0]) * tangent[0]
    normal[0] /= np.linalg.norm(normal[0])

    def reflect(r: Array, t: Array, a: Array, b: Array, t_next: Array) -> Array:
        v1 = b - a
        c1 = float(v1 @ v1)
        r_l = r - (2.0 / c1) * float(v1 @ r) * v1
        t_l = t - (2.0 / c1) * float(v1 @ t) * v1
        v2 = t_next - t_l
        c2 = float(v2 @ v2)
        out = r_l - (2.0 / c2) * float(v2 @ r_l) * v2 if c2 > 1e-18 else r_l
        out = out - float(out @ t_next) * t_next
        return out / max(float(np.linalg.norm(out)), 1e-12)

    for k in range(count - 1):
        normal[k + 1] = reflect(normal[k], tangent[k], line[k], line[k + 1], tangent[k + 1])
    if closed:
        back = reflect(normal[-1], tangent[-1], line[-1], line[0], tangent[0])
        mismatch = math.atan2(float(np.cross(back, normal[0]) @ tangent[0]), float(back @ normal[0]))
        total = float(arc[-1])
        for k in range(count):
            normal[k] = _rotate(normal[k], tangent[k], mismatch * float(arc[k]) / total)
    if up is not None:
        for k in range(count):
            square = up - float(up @ tangent[k]) * tangent[k]
            norm = float(np.linalg.norm(square))
            if norm > 1e-6:
                normal[k] = square / norm
    return tangent, normal, arc[:count] if not closed else arc[:-1]


def sweep_rows(profile: Array, line: Array, closed_path: bool, *, twist: float = 0.0, scale: Array | None = None,
               up: Array | None = None) -> Array:
    """The profile (2D, its X and Y) placed square to the path at each point: (points, profile, 3)."""
    tangent, normal, arc = frames(line, closed_path, up)
    count = len(line)
    total = float(arc[-1]) if not closed_path else float(arc[-1] + np.linalg.norm(line[0] - line[-1]))
    rows = np.zeros((count, len(profile), 3))
    for k in range(count):
        t, r = tangent[k], normal[k]
        if twist:
            r = _rotate(r, t, math.radians(twist) * float(arc[k]) / max(total, 1e-12))
        side = np.cross(r, t)
        offsets = profile[:, :1] * side + profile[:, 1:2] * r
        if scale is not None:
            offsets = offsets * float(scale[k])
        # Mitre: at a bend the section stretches across it, so the sweep keeps its thickness.
        if closed_path or 0 < k < count - 1:
            d0 = line[k] - line[k - 1]
            d1 = line[(k + 1) % count] - line[k]
            d0, d1 = d0 / np.linalg.norm(d0), d1 / np.linalg.norm(d1)
            bend = d1 - d0
            length = float(np.linalg.norm(bend))
            if length > 1e-9:
                bend /= length
                stretch = 1.0 / max(float(t @ d1), 0.25) - 1.0
                offsets = offsets + stretch * (offsets @ bend)[:, None] * bend
        rows[k] = line[k] + offsets
    return rows


# -- Builders ----------------------------------------------------------------------------------


@builder
def loft(sections: Sequence[Sequence[Sequence[float]]], *, closed: bool = True, cap: str | None = "NGON",
         name: str = "Loft", uv_scale: float = 1.0, smooth_angle: float = 30.0,
         part: str | None = None) -> bpy.types.Object:
    """
    A surface through ``sections`` in order: quads between each section's points and the next's.
    Closed sections make faces that point out. An open sheet (``closed=False``) faces the cross
    product of the direction along a section and the direction to the next one: reverse every
    section's points to turn it over.

    :param sections: Two or more sections, each a list of 3D points (world space), all the same
        number of points, in matching order. A closed section may repeat its first point last.
    :param closed: Each section is a closed ring (the last point joins the first).
    :param cap: Close the first and last sections (closed ones only): "NGON" (one face), "FAN"
        (triangles round a centre vertex), "QUAD" (quads round a centre vertex, a triangle left
        over for an odd count) or None.
    :param uv_scale: UVs are metres times this: u round the sections, v from one to the next.
    :param smooth_angle: Section corners turning more than this (degrees) are sharp edges.
    :param part: The part (``agent.parts``) every face is in; default ``loft``, the builder's
        name.
    :return: The new object, in the active collection.
    :raises ValueError: For fewer than 2 sections, sections of different point counts (naming
        them) or other bad values.
    """
    is_closed = flag(closed, "closed")
    kind = choice(cap, "cap", CAPS, none=True)
    scale = number(uv_scale, "uv_scale", low=0.0, above=True)
    angle = number(smooth_angle, "smooth_angle", low=0.0, high=180.0)
    label = name_arg(name)
    if isinstance(sections, (str, bytes)) or not isinstance(sections, (Sequence, np.ndarray)):  # pyright: ignore[reportUnnecessaryIsInstance] (MCP callers send any JSON type)
        raise TypeError(f"sections must be a list of sections (lists of 3D points), not {type(sections).__name__}")
    if len(sections) < 2:
        raise ValueError(f"sections: a loft needs at least 2, not {len(sections)}")
    rings = [points(section, f"sections[{k}]", 3, least=3 if is_closed else 2) for k, section in enumerate(sections)]
    if is_closed:
        rings = [unrepeated(ring, 3) for ring in rings]
    counts = [len(ring) for ring in rings]
    if len(set(counts)) > 1:
        raise ValueError(f"sections have {', '.join(map(str, counts))} points: give each the same number")
    grid = Grid(np.stack(rings), closed_profile=is_closed, closed_path=False, cap=kind if is_closed else None)
    return build([grid], name=label, builder_name="loft", uv_scale=scale, smooth_angle=angle,
                 args={"part": part, "sections": rings, "closed": is_closed, "cap": kind, "name": label, "uv_scale": scale,
                       "smooth_angle": angle})


def _scale(value: object, count: int, arg: str, *, repeated: bool = False) -> Array:
    """
    ``value`` as one size per path point: one number for them all or a list. ``repeated``: the path
    came closed with its first point repeated last (since dropped), so the list may give that point
    a value too, the first one's.
    """
    if real(value):
        return np.full(count, number(value, arg, low=0.0, above=True))
    if isinstance(value, (str, bytes)) or not isinstance(value, (Sequence, np.ndarray)):
        raise TypeError(f"{arg} must be a number or one per path point, not {value!r}")
    values = [number(v, f"{arg}[{k}]", low=0.0, above=True) for k, v in enumerate(cast(Sequence[object], value))]
    if repeated and len(values) == count + 1:
        if not math.isclose(values[-1], values[0], rel_tol=1e-9):
            raise ValueError(f"{arg}[{count}] is for the closing point, the first one repeated: give it "
                             f"{arg}[0]'s {values[0]:g}, not {values[-1]:g}")
        values = values[:-1]
    if len(values) != count:
        closing = f" ({count + 1} with its repeated closing point)" if repeated else ""
        raise ValueError(f"{arg} has {len(values)} values for a path of {count} points{closing}")
    return np.array(values)


@builder
def sweep(profile: Sequence[Sequence[float]], path: Sequence[Sequence[float]] | bpy.types.Object, *,
          closed_profile: bool = True, closed_path: bool = False, twist: float = 0.0,
          scale: float | Sequence[float] = 1.0, up: Sequence[float] | None = None, cap: str | None = "NGON",
          name: str = "Sweep", uv_scale: float = 1.0, smooth_angle: float = 30.0,
          part: str | None = None) -> bpy.types.Object:
    """
    A 2D profile swept along a path.

    At each path point the profile (its X and Y) stands square to the path, turned by
    rotation-minimising frames (double reflection), so it does not twist on its own however the
    path winds; on a closed path the small leftover turn is spread over its length. At a bend
    the profile stretches across it (a mitre), keeping the sweep's thickness. A closed profile
    makes faces that point out; an open one faces the cross product of the profile's direction
    (first point to last) and the path's: reverse the profile to turn it over.

    :param profile: 2D points; its origin follows the path. A closed one may repeat its first point last.
    :param path: 3D points (world space), or a curve object (its first spline, Bezier or Poly,
        in world space; a cyclic spline closes the path).
    :param closed_profile: The profile is a closed outline.
    :param closed_path: The path's last point joins its first (a ring).
    :param twist: Degrees the profile turns about the path over its whole length.
    :param scale: The profile's scale, one number or one per path point (a closed path given with
        its first point repeated last may give that point one too, the first one's).
    :param up: Turn each frame so the profile's Y stays as near this direction as it can.
    :param cap: Close the ends (closed profile, open path): "NGON", "FAN", "QUAD" or None.
    :param uv_scale: UVs are metres times this: u round the profile, v along the path.
    :param smooth_angle: Profile corners turning more than this (degrees) are sharp edges.
    :param part: The part (``agent.parts``) every face is in; default ``sweep``, the builder's
        name.
    :return: The new object, in the active collection.
    :raises TypeError: For a path that is neither points nor a curve object.
    :raises ValueError: For a path of fewer than 2 points or two in the same place, a profile of
        too few points, or other bad values.
    """
    line, cyclic = path_points(path)
    is_closed_path = flag(closed_path, "closed_path") or cyclic
    repeated = is_closed_path and len(line) > 2 and float(np.linalg.norm(line[0] - line[-1])) < 1e-9
    if repeated:
        line = line[:-1]
    is_closed = flag(closed_profile, "closed_profile")
    shape = points(profile, "profile", 2, least=3 if is_closed else 2)
    if is_closed:
        shape = unrepeated(shape, 3)
    turn = number(twist, "twist")
    sizes = _scale(scale, len(line), "scale", repeated=repeated)
    direction: Array | None = None
    if up is not None:
        given = points([up], "up", 3, least=1)[0]
        length = float(np.linalg.norm(given))
        if length < 1e-12:
            raise ValueError("up must not be the zero vector")
        direction = given / length
    kind = choice(cap, "cap", CAPS, none=True)
    uvs = number(uv_scale, "uv_scale", low=0.0, above=True)
    angle = number(smooth_angle, "smooth_angle", low=0.0, high=180.0)
    label = name_arg(name)
    rows = sweep_rows(shape, line, is_closed_path, twist=turn, scale=sizes, up=direction)
    grid = Grid(rows, closed_profile=is_closed, closed_path=is_closed_path,
                cap=kind if is_closed and not is_closed_path else None)
    return build([grid], name=label, builder_name="sweep", uv_scale=uvs, smooth_angle=angle,
                 args={"part": part, "profile": shape, "path": path if isinstance(path, bpy.types.Object) else line,
                       "closed_profile": is_closed, "closed_path": flag(closed_path, "closed_path"), "twist": turn,
                       "scale": float(sizes[0]) if real(scale) else sizes, "up": direction, "cap": kind,
                       "name": label, "uv_scale": uvs, "smooth_angle": angle})


@builder
def lathe(profile: Sequence[Sequence[float]], *, segments: int = 32, angle: float = 360.0, axis: str = "Z",
          cap: str | None = "FAN", name: str = "Lathe", uv_scale: float = 1.0,
          smooth_angle: float = 30.0,
          part: str | None = None) -> bpy.types.Object:
    """
    A profile turned about an axis through the origin.

    Points on the axis (radius 0) become one vertex with triangles round it; a profile whose
    first and last points meet is a closed outline (a ring, like a torus).

    :param profile: (radius, height) points, radius 0 or more.
    :param segments: Steps round the axis (over ``angle``), 3 to 1024.
    :param angle: Degrees turned: 360 closes it round; less leaves it open at the two ends.
    :param axis: "X", "Y" or "Z".
    :param cap: Close the profile's open ends (full turns only): "NGON", "FAN", "QUAD" or None.
    :param uv_scale: UVs are metres times this: u along the profile, v round the axis.
    :param smooth_angle: Profile corners turning more than this (degrees) are sharp edges.
    :param part: The part (``agent.parts``) every face is in; default ``lathe``, the builder's
        name.
    :return: The new object, in the active collection.
    :raises ValueError: For a negative radius, fewer than 3 segments, an angle outside 0-360 or
        other bad values.
    """
    shape = points(profile, "profile", 2, least=2)
    if (shape[:, 0] < 0.0).any():
        raise ValueError(f"profile: radius must be 0 or more, not {float(shape[:, 0].min()):g}")
    steps = whole(segments, "segments", low=3, high=MOST_AROUND)
    turn = number(angle, "angle", low=0.0, high=360.0, above=True)
    about = choice(axis, "axis", ("X", "Y", "Z"))
    kind = choice(cap, "cap", CAPS, none=True)
    uvs = number(uv_scale, "uv_scale", low=0.0, above=True)
    sharp = number(smooth_angle, "smooth_angle", low=0.0, high=180.0)
    label = name_arg(name)
    full = turn >= 360.0 - 1e-9
    ring_closed = len(shape) > 3 and float(np.linalg.norm(shape[0] - shape[-1])) < 1e-9
    outline = shape[:-1] if ring_closed else shape
    phis = np.radians(turn) * np.arange(steps if full else steps + 1) / steps
    radius, height = outline[:, :1], outline[:, 1:2]
    a, b, h = radius * np.cos(phis)[None], radius * np.sin(phis)[None], np.broadcast_to(height, (len(outline), len(phis)))
    stacked = {"Z": (a, b, h), "X": (h, a, b), "Y": (b, h, a)}[str(about)]
    rows = np.stack(stacked, axis=-1)
    grid = Grid(rows, closed_profile=full, closed_path=ring_closed, cap=kind if full and not ring_closed else None,
                lathe=np.array({"X": (1.0, 0.0, 0.0), "Y": (0.0, 1.0, 0.0), "Z": (0.0, 0.0, 1.0)}[str(about)]))
    return build([grid], name=label, builder_name="lathe", uv_scale=uvs, smooth_angle=sharp,
                 args={"part": part, "profile": shape, "segments": steps, "angle": turn, "axis": about, "cap": kind, "name": label,
                       "uv_scale": uvs, "smooth_angle": sharp})


@builder
def tube(path: Sequence[Sequence[float]] | bpy.types.Object, radius: float | Sequence[float], *, sides: int = 12,
         closed_path: bool = False, cap: str | None = "FAN", name: str = "Tube",
         uv_scale: float = 1.0,
         part: str | None = None) -> bpy.types.Object:
    """
    A round tube along a path (a ``sweep`` of a circle), its radius one number or one per path
    point.

    :param path: 3D points (world space) or a curve object, as for ``sweep``.
    :param radius: Over 0: one for the whole tube or one per path point (as ``scale`` is for ``sweep``).
    :param sides: Points round the tube, 3 to 1024.
    :param closed_path: The path's last point joins its first (a ring).
    :param cap: Close the ends (open path): "NGON", "FAN", "QUAD" or None.
    :param uv_scale: UVs are metres times this: u round the tube, v along it.
    :param part: The part (``agent.parts``) every face is in; default ``tube``, the builder's
        name.
    :return: The new object, in the active collection.
    :raises ValueError: For a radius that is not over 0 or not one per point, fewer than 3 sides,
        a path of fewer than 2 points, or other bad values.
    """
    line, cyclic = path_points(path)
    is_closed_path = flag(closed_path, "closed_path") or cyclic
    repeated = is_closed_path and len(line) > 2 and float(np.linalg.norm(line[0] - line[-1])) < 1e-9
    if repeated:
        line = line[:-1]
    sizes = _scale(radius, len(line), "radius", repeated=repeated)
    count = whole(sides, "sides", low=3, high=MOST_AROUND)
    kind = choice(cap, "cap", CAPS, none=True)
    uvs = number(uv_scale, "uv_scale", low=0.0, above=True)
    label = name_arg(name)
    around = np.radians(360.0) * np.arange(count) / count
    circle = np.column_stack([np.cos(around), np.sin(around)])
    rows = sweep_rows(circle, line, is_closed_path, scale=sizes)
    grid = Grid(rows, closed_profile=True, closed_path=is_closed_path, cap=None if is_closed_path else kind,
                round_profile=True)
    return build([grid], name=label, builder_name="tube", uv_scale=uvs, smooth_angle=30.0,
                 args={"part": part, "path": path if isinstance(path, bpy.types.Object) else line,
                       "radius": float(sizes[0]) if real(radius) else sizes, "sides": count,
                       "closed_path": flag(closed_path, "closed_path"), "cap": kind, "name": label, "uv_scale": uvs})


# -- Rebuild -----------------------------------------------------------------------------------


def _restored(value: Any, arg: str) -> Any:
    if isinstance(value, dict) and set(cast(dict[str, Any], value)) == {"object"}:
        name = cast(dict[str, Any], value)["object"]
        found = bpy.data.objects.get(name)
        if found is None:
            raise ValueError(f"{arg}: the object {name!r} it was built from is gone; pass {arg}")
        return found
    return value


def rebuild(obj: bpy.types.Object, **changes: Any) -> bpy.types.Object:
    """
    Make a builder's object again with some arguments changed, in place: the same object, its
    transform, modifiers and material slots (by index) kept, its mesh replaced.

    Vertex groups cannot carry over to the new mesh: they are removed, with a warning naming
    them. Shape keys and edits made to the mesh by hand are lost.

    :param obj: An object a builder in ``BUILDERS`` made (it has ``agent_shape``).
    :param changes: Arguments of that builder to change.
    :return: ``obj``.
    :raises TypeError: For an object that is not a mesh object.
    :raises ValueError: For an object no builder made, an argument the builder does not take
        (naming it), or bad values (as the builder raises them).
    """
    if not isinstance(obj, bpy.types.Object) or not isinstance(obj.data, bpy.types.Mesh):  # pyright: ignore[reportUnnecessaryIsInstance] (MCP callers send any JSON type)
        raise TypeError(f"obj must be a mesh object a shape builder made, not {obj!r}")
    raw = obj.get("agent_shape")
    try:
        record = json.loads(raw) if isinstance(raw, str) else None
    except json.JSONDecodeError:
        record = None
    if not isinstance(record, dict) or cast(dict[str, Any], record).get("builder") not in REGISTRY:
        raise ValueError(f"obj: {obj.name!r} has no agent_shape from a builder in {', '.join(REGISTRY)}")
    entry = cast(dict[str, Any], record)
    function = REGISTRY[entry["builder"]]
    accepted = set(inspect.signature(function).parameters)
    unknown = sorted(set(changes) - accepted)
    if unknown:
        raise ValueError(f"{entry['builder']} takes no argument {', '.join(unknown)}; it takes "
                         f"{', '.join(sorted(accepted))}")
    args = {k: _restored(v, k) for k, v in cast(dict[str, Any], entry.get("args", {})).items()}
    args.update(changes)
    # Their names live on the mesh being replaced; the parts' groups come back with the new mesh.
    groups = [group.name for group in obj.vertex_groups if not group.name.startswith(GROUP_PREFIX)]
    made = function(**args)
    old = obj.data
    new = made.data
    assert isinstance(new, bpy.types.Mesh)
    try:
        for material in old.materials:
            new.materials.append(material)
        obj.data = new
        obj["agent_shape"] = made["agent_shape"]
    finally:
        bpy.data.objects.remove(made)
    if groups:
        warnings.warn(f"rebuild dropped {obj.name!r}'s vertex groups {', '.join(groups)}: the new mesh has "
                      "other vertices", stacklevel=2)
    if old.users == 0:
        old_name = old.name
        bpy.data.meshes.remove(old)
        new.name = old_name
    return obj
