# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Architecture builders: arches, roofs, stairs and railings, each a set of closed shells of quads
(where a roof's hips meet at a point, triangles), remembering its arguments for ``rebuild``.

UVs are metres times ``uv_scale``: a flat region is projected square onto its own plane, u
level and v up it (up the slope, for a roof), so bricks and tiles run true; a curved strip (an
arch's soffit, a stair's curved face, a rail) is laid straight. Islands sit side by side, seams
where they part; edges whose faces meet at over 30 degrees are sharp.
"""

from __future__ import annotations

__all__ = (
    "ARCHES",
    "ROOFS",
    "STAIRS",
    "arch",
    "railing",
    "roof",
    "stairs",
)

import itertools
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, cast

import bmesh
import bpy
import numpy as np
from mathutils import Vector, kdtree

from .._numbers import number, whole
from ._skeleton import Skeleton, crosses, offset, skeleton, squared
from .core import (
    MOST_AROUND,
    Array,
    Grid,
    Layout,
    add_grid,
    builder,
    choice,
    finish,
    flag,
    name_arg,
    path_points,
    points,
    sweep_rows,
    unrepeated,
)

#: Arch shapes: a semicircle; two arcs meeting in a point (equilateral); an arc flatter than a
#: semicircle (its ``rise`` given); an S-curved point; a flat lintel.
ARCHES: tuple[str, ...] = ("ROUND", "POINTED", "SEGMENTAL", "OGEE", "FLAT")
#: Roof shapes: two slopes and open gable ends; slopes on every side; stacked hip roofs; a steep
#: lower slope to a curb, then a low hip.
ROOFS: tuple[str, ...] = ("GABLE", "HIP", "PAGODA", "MANSARD")
#: Stair shapes: a straight flight; steps round a vertical axis.
STAIRS: tuple[str, ...] = ("STRAIGHT", "SPIRAL")

_SHARP = 30.0  # degrees between two faces that make their edge sharp
_RISER = 0.18  # the tallest riser ``stairs`` picks by itself (metres)
_OGEE = (math.radians(70.0), math.radians(40.0))  # an ogee's lower arc turns in, then its upper arc turns back
_TIER = 0.7  # a pagoda tier's size against the one below
_MANSARD = (70.0, 20.0, 0.7)  # a mansard's lower and upper slopes (degrees), its curb's share of the roof's height
_PITCH = 35.0  # roof's default pitch; a MANSARD takes no other
_MOST_SIDES = 256  # a roof footprint's
_SLOPE_ROWS = 8  # rows of quads from a roof's wall line to its top
_STRING = 1.5  # a stringer's depth in risers
_MOST_TIERS = 32  # a pagoda's most tiers (each 0.7 x the one below: the 32nd is 1e-5 of the first)
_MOST_BALUSTERS = 100  # bars between two posts
_MOST_STEPS = 300  # a flight's most steps: a straight one's sides grow as their square (300: ~90,000 quads)
_FIT = 1e-3  # how far a footprint may stray from regular or square (relative length, radians) before it is refused
_X = np.array([1.0, 0.0, 0.0])
_Z = np.array([0.0, 0.0, 1.0])


# -- Meshing -----------------------------------------------------------------------------------


@dataclass
class _Face:
    corners: list[Array]
    island: str
    uvs: list[tuple[float, float]] | None  # metres; None projects the island onto its plane


@dataclass
class _Part:
    """One closed shell: its faces share a vertex wherever their corners meet."""

    faces: list[_Face] = field(default_factory=list[_Face])

    def face(self, corners: Sequence[Array], island: str, uvs: Sequence[tuple[float, float]] | None = None) -> None:
        self.faces.append(_Face([np.asarray(c, dtype=np.float64) for c in corners], island,
                                None if uvs is None else [(float(u), float(v)) for u, v in uvs]))

    def strip(self, a: Array, b: Array, island: str | Sequence[str], *, mapped: bool = False) -> None:
        """
        Quads between matching polylines ``a`` and ``b``, in one island or one named per quad;
        ``mapped`` lays them as one straight UV strip (u from ``a`` to ``b``, v along them).
        """
        ua, ub = _strip_uvs(a, b)
        for k in range(len(a) - 1):
            name = island if isinstance(island, str) else island[k]
            self.face([a[k], a[k + 1], b[k + 1], b[k]], name, [ua[k], ua[k + 1], ub[k + 1], ub[k]] if mapped else None)

    def prism(self, bottom: Array, top: Array) -> None:
        """A closed prism between two matching rings: its sides one UV strip, its ends flat."""
        self.strip(_closed(bottom), _closed(top), "sides", mapped=True)
        self.face(list(top), "top")
        self.face(list(bottom[::-1]), "bottom")


def _closed(ring: Array) -> Array:
    return np.vstack([ring, ring[:1]])


def _strip_uvs(a: Array, b: Array) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    """A straight strip's UVs (metres): u across from ``a`` to ``b``, v along their mean length."""
    steps = 0.5 * (np.linalg.norm(np.diff(a, axis=0), axis=1) + np.linalg.norm(np.diff(b, axis=0), axis=1))
    along = np.concatenate([[0.0], np.cumsum(steps)]).tolist()
    width = float(np.linalg.norm(b - a, axis=1).mean())
    return [(0.0, v) for v in along], [(width, v) for v in along]


def _welded(corners: list[Array], tolerance: float) -> list[int]:
    """For each corner, the first corner within ``tolerance`` of it (itself if none)."""
    tree = kdtree.KDTree(len(corners))
    for i, c in enumerate(corners):
        tree.insert(c.tolist(), i)
    tree.balance()
    same = list(range(len(corners)))
    for i, c in enumerate(corners):
        same[i] = min([same[j] for _, j, _ in tree.find_range(c.tolist(), tolerance) if j < i], default=i)
    return same


def _realise(parts: Sequence[_Part], bm: bmesh.types.BMesh, layout: Layout, uv_scale: float) -> None:
    """
    Add ``parts`` to ``bm``: each welded and wound outward, every island laid out in UV beside
    the last, seams where islands part and sharp edges where faces meet at over ``_SHARP``.
    """
    every = [c for part in parts for f in part.faces for c in f.corners]
    if not every:
        return
    tolerance = 1e-6 * max(float(np.ptp(np.array(every), axis=0).max()), 1e-3)
    layer = bm.loops.layers.uv.get("UVMap") or bm.loops.layers.uv.new("UVMap")
    made: list[tuple[bmesh.types.BMFace, tuple[int, str], dict[bmesh.types.BMVert, tuple[float, float]] | None]] = []
    for index, part in enumerate(parts):
        corners = [c for f in part.faces for c in f.corners]
        same = _welded(corners, tolerance)
        verts: dict[int, bmesh.types.BMVert] = {}
        at = 0
        for f in part.faces:
            ring: list[bmesh.types.BMVert] = []
            uv_of: dict[bmesh.types.BMVert, tuple[float, float]] = {}
            for k in range(len(f.corners)):
                key = same[at + k]
                vert = verts.get(key)
                if vert is None:
                    vert = verts[key] = bm.verts.new(corners[key].tolist())
                if f.uvs is not None:
                    uv_of.setdefault(vert, f.uvs[k])
                if not ring or ring[-1] is not vert:
                    ring.append(vert)
            at += len(f.corners)
            if len(ring) > 1 and ring[0] is ring[-1]:
                ring.pop()
            if len(ring) < 3:  # collapsed where hips meet
                continue
            face = bm.faces.new(ring)
            face.smooth = True
            made.append((face, (index, f.island), uv_of if f.uvs is not None else None))
    faces = [face for face, _, _ in made]
    bmesh.ops.recalc_face_normals(bm, faces=faces)

    islands: dict[tuple[int, str], list[tuple[bmesh.types.BMFace, dict[bmesh.types.BMVert, tuple[float, float]] | None]]] = {}
    for face, key, given in made:
        islands.setdefault(key, []).append((face, given))
    for members in islands.values():
        placed: list[tuple[bmesh.types.BMLoop, float, float]] = []
        if members[0][1] is None:  # flat: square onto its plane, u level and v up it
            total = Vector((0.0, 0.0, 0.0))
            for face, _ in members:
                total += face.normal * face.calc_area()
            normal = total.normalized() if total.length > 1e-12 else Vector((0.0, 0.0, 1.0))
            up = Vector((0.0, 0.0, 1.0)) - normal * normal.z
            if up.length < 1e-6:  # level: v along +Y
                up = Vector((0.0, 1.0, 0.0)) - normal * normal.y
            up.normalize()
            across = up.cross(normal)
            for face, _ in members:
                for loop in face.loops:
                    placed.append((loop, loop.vert.co.dot(across), loop.vert.co.dot(up)))
        else:  # laid out already: mirrored if the faces wind against it
            area = 0.0
            for face, given in members:
                assert given is not None
                corner_uvs = [given[loop.vert] for loop in face.loops]
                area += sum(corner_uvs[k - 1][0] * corner_uvs[k][1] - corner_uvs[k][0] * corner_uvs[k - 1][1]
                            for k in range(len(corner_uvs)))
            mirror = -1.0 if area < 0.0 else 1.0
            for face, given in members:
                assert given is not None
                for loop in face.loops:
                    u, v = given[loop.vert]
                    placed.append((loop, mirror * u, v))
        low_u = min(u for _, u, _ in placed)
        low_v = min(v for _, _, v in placed)
        width = max(u for _, u, _ in placed) - low_u
        du = layout.place(width * uv_scale) - low_u * uv_scale
        for loop, u, v in placed:
            loop[layer].uv = (u * uv_scale + du, (v - low_v) * uv_scale)

    edges = {edge for face in faces for edge in face.edges}
    for edge in edges:
        linked = list(edge.link_faces)
        if len(linked) != 2:
            continue
        if math.degrees(edge.calc_face_angle(0.0)) > _SHARP:
            edge.smooth = False
        first, second = linked
        for vert in edge.verts:
            a = next(loop for loop in first.loops if loop.vert == vert)[layer].uv
            b = next(loop for loop in second.loops if loop.vert == vert)[layer].uv
            if (a - b).length > 1e-9:
                edge.seam = True
                break


def _build(parts: Sequence[_Part], grids: Sequence[Grid], *, name: str, builder_name: str, args: dict[str, Any],
           uv_scale: float) -> bpy.types.Object:
    bm = bmesh.new()
    try:
        layout = Layout()
        _realise(parts, bm, layout, uv_scale)
        for grid in grids:
            add_grid(bm, grid, layout, uv_scale, _SHARP)
        return finish(bm, name=name, builder_name=builder_name, args=args)
    finally:
        bm.free()


# -- Arches ------------------------------------------------------------------------------------


def _ogee_radius(width: float) -> float:
    """The radius of both of an ogee's arcs (the upper one curves the other way)."""
    turn_in, turn_out = _OGEE
    meet = math.pi / 2.0 - turn_in
    return 0.5 * width / (1.0 - 2.0 * math.sin(meet) + math.sin(meet + turn_out))


def _ogee(width: float, count: int) -> Array:
    """An ogee's left half, springing to apex, as (x, z): an arc turning in, then one turning back."""
    turn_in, turn_out = _OGEE
    meet = math.pi / 2.0 - turn_in  # the direction of travel where the two arcs meet
    radius = _ogee_radius(width)
    lower = max(1, round(count * turn_in / (turn_in + turn_out)))
    upper = max(1, count - lower)
    first = np.array([-0.5 * width + radius, 0.0])
    out = [first + radius * np.array([math.cos(math.pi - turn_in * k / lower), math.sin(math.pi - turn_in * k / lower)])
           for k in range(lower + 1)]
    second = out[-1] + radius * np.array([-math.sin(meet), math.cos(meet)])
    for k in range(1, upper + 1):
        angle = -turn_in + turn_out * k / upper
        out.append(second + radius * np.array([math.cos(angle), math.sin(angle)]))
    return np.array(out)


def _half_arch(kind: str, width: float, rise: float | None, segments: int) -> Array:
    """The left half of an arch's curve from its springing to its apex, as (x, z above the springing)."""
    half = 0.5 * width
    count = segments // 2
    if kind == "ROUND":
        angles = np.linspace(math.pi, math.pi / 2.0, count + 1)
        out = np.column_stack([half * np.cos(angles), half * np.sin(angles)])
    elif kind == "POINTED":  # each arc centred on the other springing
        angles = np.linspace(math.pi, 2.0 * math.pi / 3.0, count + 1)
        out = np.column_stack([half + width * np.cos(angles), width * np.sin(angles)])
    elif kind == "SEGMENTAL":
        assert rise is not None
        big = (rise * rise + half * half) / (2.0 * rise)
        spread = math.asin(min(1.0, half / big))
        angles = np.linspace(math.pi / 2.0 + spread, math.pi / 2.0, count + 1)
        out = np.column_stack([big * np.cos(angles), rise - big + big * np.sin(angles)])
        out[-1, 1] = rise
    elif kind == "OGEE":
        out = _ogee(width, count)
    else:  # FLAT
        out = np.array([[-half, 0.0], [0.0, 0.0]])
    out[0] = (-half, 0.0)
    out[-1, 0] = 0.0
    return out


def _mirrored(left: Array) -> Array:
    """A left half (ending on x = 0) and its mirror image, left to right."""
    return np.vstack([left, left[-2::-1] * np.array([-1.0, 1.0])])


def _offset(line: Array, distance: float) -> Array:
    """A 2D polyline moved ``distance`` to its left, mitred at its corners."""
    seg = np.diff(line, axis=0)
    seg = seg / np.linalg.norm(seg, axis=1)[:, None]
    normal = np.column_stack([-seg[:, 1], seg[:, 0]])
    out = line.copy()
    out[0] = line[0] + distance * normal[0]
    out[-1] = line[-1] + distance * normal[-1]
    for k in range(1, len(line) - 1):
        a, b = normal[k - 1], normal[k]
        out[k] = line[k] + distance * (a + b) / (1.0 + float(a @ b))
    return out


def _folds(inner: Array, outer: Array) -> bool:
    """Whether a quad between matching 2D polylines (``outer`` on the left) turns over or caves in."""
    size = max(float(np.ptp(np.vstack([inner, outer]), axis=0).max()), 1e-9)
    for k in range(len(inner) - 1):
        quad = [inner[k], inner[k + 1], outer[k + 1], outer[k]]
        for i in range(4):
            a, b, c = quad[i], quad[(i + 1) % 4], quad[(i + 2) % 4]
            turn = (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0])
            if turn < -1e-9 * size * size:
                return True
        area = sum(quad[i][0] * quad[(i + 1) % 4][1] - quad[(i + 1) % 4][0] * quad[i][1] for i in range(4))
        if area <= 1e-12 * size * size:
            return True
    return False


def _wall_outline(left: Array, spring: float, flat: bool, wall_width: float, wall_height: float) -> tuple[Array, Array]:
    """
    The left half of an arched opening and, for each of its points, the point of the wall's
    outline it is joined to: level along the jamb, along rays from the springing line's middle
    over the arch, with a point added where a ray meets the wall's top corner.
    """
    edge = 0.5 * wall_width
    if flat:
        return left, np.array([[-edge, 0.0], [-edge, wall_height], [0.0, wall_height]])
    origin = np.array([0.0, spring])
    corner = np.array([-edge, wall_height])

    def hit(point: Array) -> Array:
        d = point - origin
        if d[1] <= 1e-12:
            return np.array([-edge, point[1]])
        reach = (wall_height - spring) / d[1]
        if d[0] < -1e-12:
            reach = min(reach, edge / -d[0])
        return origin + reach * d

    def angle(point: Array) -> float:
        return math.atan2(point[1] - spring, point[0])

    opening = list(left)
    first = next(k for k, p in enumerate(opening) if p[1] >= spring - 1e-12)
    target = angle(corner)
    for k in range(first, len(opening) - 1):
        a, b = angle(opening[k]), angle(opening[k + 1])
        if b + 1e-12 < target < a - 1e-12:
            step = opening[k + 1] - opening[k]
            system = np.column_stack([corner - origin, -step])
            _, mu = np.linalg.solve(system, opening[k] - origin)
            opening.insert(k + 1, opening[k] + float(mu) * step)
            break
    return np.array(opening), np.array([hit(p) for p in opening])


def _xz(line: Array, y: float) -> Array:
    return np.column_stack([line[:, 0], np.full(len(line), y), line[:, 1]])


@builder
def arch(width: float, height: float, depth: float, *, kind: str = "ROUND", rise: float | None = None,
         thickness: float | None = None, wall: Sequence[float] | None = None, segments: int = 12, name: str = "Arch",
         uv_scale: float = 1.0,
         part: str | None = None) -> bpy.types.Object:
    """
    An arch standing on z = 0, centred on x = 0 and ``depth`` deep along Y: a band round an
    opening ``width`` wide and ``height`` tall (to the curve's apex), its jambs down to the
    ground, or with ``wall`` a wall with that opening through it.

    :param width: The opening's width.
    :param height: The opening's height at its apex; it must reach the curve's rise.
    :param depth: The arch's depth (a wall's thickness) along Y.
    :param kind: "ROUND", "POINTED" (equilateral), "SEGMENTAL", "OGEE" or "FLAT" (see ``ARCHES``).
    :param rise: SEGMENTAL only: how far the arc rises above its springing, over 0 and at most
        half the width (a semicircle); None is a quarter of the width.
    :param thickness: The band's width round the opening (no ``wall``); None is 0.15 x width. An
        OGEE's must be under 0.42 x width, the radius of its upper arcs.
    :param wall: (wall_width, wall_height): make a wall, wider and taller than the opening.
    :param segments: Steps along the curve, 4 to 1024, rounded up to an even number (so one point is the apex).
    :param name: The new object's name.
    :param uv_scale: UVs are metres times this.
    :param part: The part (``agent.parts``) every face is in; default ``arch``, the builder's
        name.
    :return: The new object, in the active collection.
    :raises TypeError: For a ``wall`` that is not two numbers, or arguments of the wrong type.
    :raises ValueError: For an opening lower than its kind of arch rises, a ``rise`` given to
        another kind, a wall no bigger than the opening, a band too thick for its curve, or
        other bad values (each naming its argument).
    """
    wide = number(width, "width", low=0.0, above=True)
    tall = number(height, "height", low=0.0, above=True)
    deep = number(depth, "depth", low=0.0, above=True)
    form = cast(str, choice(kind, "kind", ARCHES))
    if rise is not None and form != "SEGMENTAL":
        raise ValueError(f"rise is for SEGMENTAL arches only, not {form}")
    arc_rise = None
    if form == "SEGMENTAL":
        arc_rise = 0.25 * wide if rise is None else number(rise, "rise", low=0.0, high=0.5 * wide, above=True)
    band = 0.15 * wide if thickness is None else number(thickness, "thickness", low=0.0, above=True)
    steps = whole(segments, "segments", low=4, high=MOST_AROUND)
    steps += steps % 2
    label = name_arg(name)
    scale = number(uv_scale, "uv_scale", low=0.0, above=True)
    outside: tuple[float, float] | None = None
    if wall is not None:
        if isinstance(wall, (str, bytes)) or not isinstance(wall, (Sequence, np.ndarray)) or len(wall) != 2:  # pyright: ignore[reportUnnecessaryIsInstance] (MCP callers send any JSON type)
            raise TypeError(f"wall must be (wall_width, wall_height), not {wall!r}")
        outside = (number(wall[0], "wall[0] (its width)", low=wide, above=True),
                   number(wall[1], "wall[1] (its height)", low=tall, above=True))

    curve = _half_arch(form, wide, arc_rise, steps)
    curve_rise = float(curve[-1, 1])
    spring = tall - curve_rise
    if spring < -1e-9 * tall:
        raise ValueError(f"height: a {form} arch {wide:g} wide rises {curve_rise:.4g}; height {tall:g} is lower")
    spring = max(spring, 0.0)
    left = curve + np.array([0.0, spring])
    left[-1, 1] = tall
    if spring > 1e-9:
        left = np.vstack([[[-0.5 * wide, 0.0]], left])

    if outside is None:
        if form == "OGEE" and band >= _ogee_radius(wide):  # past its upper arc's radius the band would fold
            raise ValueError(f"thickness: {band:g} is too thick for an OGEE arch {wide:g} wide; keep it under "
                             f"{_ogee_radius(wide):.4g}")
        opening = _mirrored(left)
        rim = _offset(opening, band)
        for end, sign in ((0, -1.0), (-1, 1.0)):  # the feet stand level on the ground
            step = opening[1] - opening[0] if end == 0 else opening[-1] - opening[-2]
            across = abs(float(step[1])) / max(float(np.linalg.norm(step)), 1e-12)
            rim[end] = opening[end] + np.array([sign * band / max(across, 0.25), 0.0])
        if _folds(opening, rim):
            raise ValueError(f"thickness: {band:g} is too thick for a {form} arch {wide:g} wide")
        rim_islands: str | list[str] = "outer"
    else:
        half_opening, half_rim = _wall_outline(left, spring, form == "FLAT", *outside)
        opening, rim = _mirrored(half_opening), _mirrored(half_rim)
        if _folds(opening, rim):
            raise ValueError(f"wall: {outside[0]:g} x {outside[1]:g} leaves too little round the opening")
        edge = 0.5 * outside[0]
        rim_islands = ["left" if max(abs(rim[k, 0] + edge), abs(rim[k + 1, 0] + edge)) < 1e-9 else
                       "right" if max(abs(rim[k, 0] - edge), abs(rim[k + 1, 0] - edge)) < 1e-9 else "top"
                       for k in range(len(rim) - 1)]

    front, back = -0.5 * deep, 0.5 * deep
    piece = _Part()
    piece.strip(_xz(opening, front), _xz(rim, front), "front")
    piece.strip(_xz(opening, back), _xz(rim, back), "back")
    piece.strip(_xz(opening, front), _xz(opening, back), "inner", mapped=True)
    piece.strip(_xz(rim, front), _xz(rim, back), rim_islands, mapped=outside is None)
    for end in (0, -1):
        piece.face([_xz(opening, front)[end], _xz(rim, front)[end], _xz(rim, back)[end], _xz(opening, back)[end]],
                   f"foot{end}")
    return _build([piece], [], name=label, builder_name="arch", uv_scale=scale,
                  args={"part": part, "width": wide, "height": tall, "depth": deep, "kind": form, "rise": rise,
                        "thickness": thickness, "wall": None if outside is None else list(outside),
                        "segments": segments, "name": label, "uv_scale": scale})


# -- Roofs -------------------------------------------------------------------------------------


@dataclass
class _Footprint:
    corners: Array  # (N, 2), counter-clockwise
    level: float  # its height
    rectangle: bool
    regular: bool
    centre: Array
    along: Array  # a rectangle's longer side's direction
    across: Array  # its shorter side's, to the left of ``along``
    half: tuple[float, float]  # a rectangle's half length and half width
    apothem: float  # a regular polygon's distance from its centre to each side
    given: Array  # the points as given (2D or 3D), for ``rebuild``
    spread: float  # how much its sides' lengths differ, relative to the longest
    bend: float  # how much its corners' angles differ (radians)

    def inset(self, d: float) -> Array:
        """The outline moved ``d`` inward (outward for d < 0); sides that shrink away meet in a point."""
        if self.rectangle:
            a, b = self.half[0] - d, self.half[1] - d
            local = np.array([[-a, -b], [a, -b], [a, b], [-a, b]])
            return self.centre + local[:, :1] * self.along + local[:, 1:] * self.across
        return self.centre + (self.corners - self.centre) * (1.0 - d / self.apothem)

    def sides(self) -> Array:
        """The lengths of the sides, in ``inset``'s order."""
        ring = self.inset(0.0)
        return np.linalg.norm(np.roll(ring, -1, axis=0) - ring, axis=1)


def _dims(value: object) -> int:
    if isinstance(value, (Sequence, np.ndarray)) and not isinstance(value, (str, bytes)) and len(value) > 0:
        first = cast(Sequence[object], value)[0]
        if isinstance(first, (Sequence, np.ndarray)) and not isinstance(first, (str, bytes)) and len(first) == 3:
            return 3
    return 2


def _footprint(value: object) -> _Footprint:
    array = points(value, "footprint", _dims(value), least=3)
    size = max(float(np.ptp(array[:, :2], axis=0).max()), 1e-9)
    level = 0.0
    if array.shape[1] == 3:
        if float(np.ptp(array[:, 2])) > 1e-6 * size:
            raise ValueError("footprint: its points must be level (all at one height)")
        level = float(array[0, 2])
    corners = array[:, :2]
    if len(corners) > 3 and float(np.linalg.norm(corners[0] - corners[-1])) < 1e-9 * size:
        corners = corners[:-1]
    area = 0.5 * float(np.sum(corners[:, 0] * np.roll(corners[:, 1], -1) - np.roll(corners[:, 0], -1) * corners[:, 1]))
    if abs(area) < 1e-9 * size * size:
        raise ValueError("footprint: its points enclose no area")
    if area < 0.0:
        corners = corners[::-1].copy()
    edges = np.roll(corners, -1, axis=0) - corners
    lengths = np.linalg.norm(edges, axis=1)
    if (lengths < 1e-9 * size).any():
        raise ValueError("footprint: two of its points are in the same place")
    unit = edges / lengths[:, None]
    before = np.roll(unit, 1, axis=0)
    turns = np.arctan2(before[:, 0] * unit[:, 1] - before[:, 1] * unit[:, 0], np.sum(before * unit, axis=1))
    convex = bool((turns > 1e-9).all())
    spread = float(np.ptp(lengths)) / float(lengths.max())
    bend = float(np.ptp(turns))
    regular = convex and spread < _FIT and bend < _FIT
    rectangle = convex and len(corners) == 4 and float(np.abs(turns - math.pi / 2.0).max()) < _FIT
    centre = corners.mean(axis=0)
    if regular:  # typed coordinates are rounded: make it exactly regular, keeping its centre, size and first corner
        radius = float(np.linalg.norm(corners - centre, axis=1).mean())
        start = math.atan2(float(corners[0, 1] - centre[1]), float(corners[0, 0] - centre[0]))
        angles = start + 2.0 * math.pi * np.arange(len(corners)) / len(corners)
        corners = centre + radius * np.column_stack([np.cos(angles), np.sin(angles)])
    along, across, half = np.array([1.0, 0.0]), np.array([0.0, 1.0]), (0.0, 0.0)
    if rectangle:  # its frame, from both pairs of sides
        longer = 0 if lengths[0] + lengths[2] >= lengths[1] + lengths[3] else 1
        direction = unit[longer] - unit[longer + 2]
        along = direction / float(np.linalg.norm(direction))
        across = np.array([-along[1], along[0]])
        half = (0.25 * float(lengths[longer] + lengths[longer + 2]), 0.25 * float(lengths[1 - longer] + lengths[3 - longer]))
    apothem = float(np.linalg.norm(0.5 * (corners[0] + corners[1]) - centre))
    return _Footprint(corners, level, rectangle, regular, centre, along, across, half, apothem, array, spread, bend)


def _ring(corners: Array, counts: Sequence[int]) -> Array:
    """A closed outline with side i cut into counts[i] pieces: its points, corner first on each side."""
    out: list[Array] = []
    for i, count in enumerate(counts):
        a, b = corners[i], corners[(i + 1) % len(corners)]
        out += [a + (b - a) * (j / count) for j in range(count)]
    return np.array(out)


def _eaves(counts: Sequence[int]) -> tuple[Array, list[int]]:
    """For each point of ``_ring``, s squared (s runs -1 to 1 along its side) and its side."""
    lift = [((2.0 * j / count - 1.0) ** 2, i) for i, count in enumerate(counts) for j in range(count)]
    return np.array([s for s, _ in lift]), [i for _, i in lift]


def _counts(lengths: Array, curved: bool) -> list[int]:
    """Pieces per side: an even number, more where the eaves curve."""
    fine = 4.0 if curved else 1.0
    return [2 * max(1, math.ceil(fine * float(length) / float(lengths.max()) - 1e-9)) for length in lengths]


def _hip_slab(part: _Part, inset: Callable[[float], Array], counts: Sequence[int], *, overhang: float, top: float,
              closed: bool, rows: int, tan: float, rise: float, lift: float, base: float,
              crease: tuple[float, float, float] | None = None) -> None:
    """
    One hip roof slab from its eave (``overhang`` outside the wall line) up to ``top`` inside it:
    to the ridge or apex when ``closed``, else to an open ring closed by an edge face. Its top is
    ``rise`` above its underside; its eaves' corners are lifted by ``lift``. With ``crease``
    (inset, tan, rise) the slope turns at that inset to the second tan and rise (a mansard's
    curb), the top surface's two slopes meeting mitred above it.
    """
    lower = rows  # the ring at the crease, counted from the wall line
    if crease is None:
        inner = np.linspace(0.0, top, rows + 1).tolist()
    else:
        lower = min(rows - 1, max(1, round(rows * crease[0] / top)))
        inner = np.linspace(0.0, crease[0], lower + 1).tolist() + np.linspace(crease[0], top, rows - lower + 1)[1:].tolist()
    reach = ([-overhang, -0.5 * overhang] if overhang > 0.0 else []) + inner
    weight = [1.0, 0.25] if overhang > 0.0 else []
    along, side = _eaves(counts)

    def height(d: float) -> float:
        """The underside's height above ``base`` at inset ``d``."""
        if crease is None or d <= crease[0]:
            return d * tan
        return crease[0] * tan + (d - crease[0]) * crease[1]

    def over(crease: tuple[float, float, float], k: int, d: float) -> tuple[float, float]:
        """The top surface's inset and height above the underside's ring ``k`` (at inset ``d``)."""
        if k != len(reach) - len(inner) + lower:
            return d, height(d) + (rise if d < crease[0] else crease[2])
        shift = (crease[2] - rise) / (tan - crease[1])  # where the two slopes' offset lines meet
        return d + shift, (d + shift) * tan + rise

    under: list[Array] = []
    upper: list[Array] = []
    for k, d in enumerate(reach):
        eave = lift * weight[k] * along if k < len(weight) else np.zeros(len(along))
        ring = np.column_stack([_ring(inset(d), counts), base + height(d) + eave])
        under.append(ring)
        if crease is None:
            upper.append(ring + np.array([0.0, 0.0, rise]))
        else:
            d_over, h_over = over(crease, k, d)
            upper.append(np.column_stack([_ring(inset(d_over), counts), base + h_over + eave]))

    def named(word: str) -> list[str]:
        return [f"{word}{i}" for i in side]

    for k in range(len(reach) - 1):
        part.strip(_closed(under[k]), _closed(under[k + 1]), named("under"))
        part.strip(_closed(upper[k]), _closed(upper[k + 1]), named("top"))
    part.strip(_closed(under[0]), _closed(upper[0]), named("fascia"))
    if not closed:
        part.strip(_closed(under[-1]), _closed(upper[-1]), named("edge"))


def _gable_slab(part: _Part, shape: _Footprint, along_count: int, *, overhang: float, tan: float, rise: float,
                lift: float) -> None:
    """A gable roof slab: two slopes meeting at a ridge along the rectangle's length, open ends."""
    length, half = shape.half
    side = ([-(half + overhang), -(half + 0.5 * overhang)] if overhang > 0.0 else []) + \
        np.linspace(-half, 0.0, _SLOPE_ROWS + 1).tolist()
    across = np.array(side + [-b for b in side[-2::-1]])
    weight = np.where(np.abs(np.abs(across) - (half + overhang)) < 1e-12, 1.0,
                      np.where(np.abs(np.abs(across) - (half + 0.5 * overhang)) < 1e-12, 0.25, 0.0))
    if overhang <= 0.0:
        weight = np.zeros(len(across))
    reach = length + overhang
    along = np.linspace(-reach, reach, along_count + 1)
    under = np.zeros((len(along), len(across), 3))
    for ia, a in enumerate(along):
        flat = shape.centre + a * shape.along + across[:, None] * shape.across
        z = shape.level + (half - np.abs(across)) * tan + lift * (a / reach) ** 2 * weight
        under[ia] = np.column_stack([flat, z])
    upper = under + np.array([0.0, 0.0, rise])
    names = [0 if across[k] + across[k + 1] < 0.0 else 1 for k in range(len(across) - 1)]
    for ia in range(len(along) - 1):
        part.strip(under[ia], under[ia + 1], [f"under{n}" for n in names])
        part.strip(upper[ia], upper[ia + 1], [f"top{n}" for n in names])
    part.strip(under[:, 0], upper[:, 0], "fascia0")
    part.strip(under[:, -1], upper[:, -1], "fascia1")
    part.strip(under[0], upper[0], "end0")
    part.strip(under[-1], upper[-1], "end1")


def _outline(shape: _Footprint) -> Array:
    """The footprint's outline: its corners that turn, with sides square to each other made exactly so."""
    if len(shape.corners) > _MOST_SIDES:
        raise ValueError(f"footprint: a roof takes at most {_MOST_SIDES} sides, not {len(shape.corners)}")
    if crosses(shape.corners):
        raise ValueError("footprint: its sides cross each other")
    return squared(shape.corners, _FIT)


def _eave_skeleton(outline: Array, overhang: float) -> tuple[Array, Skeleton]:
    """The outline ``overhang`` out from ``outline``, and its straight skeleton."""
    wide = offset(outline, overhang)
    before, after = np.roll(outline, -1, axis=0) - outline, np.roll(wide, -1, axis=0) - wide
    if (np.sum(before * after, axis=1) <= 0.0).any() or crosses(wide):
        raise ValueError(f"overhang: with {overhang:g} the eaves run into each other across a gap in the footprint")
    try:
        return wide, skeleton(wide, merge=_FIT * float(np.ptp(wide, axis=0).max()))
    except ValueError as error:
        raise ValueError(f"footprint: {error} (do its sides touch?)") from error


def _gables(outline: Array, found: Skeleton) -> dict[int, int]:
    """
    The sides of ``outline`` a gable can stand on, between two parallel sides, and the node its
    ridge ends in: where the hips from its two corners meet, and nothing else does but the ridge.
    """
    along = np.roll(outline, -1, axis=0) - outline
    along /= np.linalg.norm(along, axis=1)[:, None]
    met = np.bincount(np.concatenate([np.asarray(ring, dtype=np.int64) for ring in found.faces]))
    count = len(outline)
    return {k: ring[2] for k, ring in enumerate(found.faces) if len(ring) == 3 and met[ring[2]] == 3 and
            float(along[k - 1] @ along[(k + 1) % count]) < _FIT**2 - 1.0}


def gable_ends(footprint: Sequence[Sequence[float]], overhang: float) -> list[tuple[Array, Array]]:
    """
    The sides of ``footprint`` that a GABLE ``roof`` with ``overhang`` leaves open, each from its
    first corner to its second, counter-clockwise: its ridge ends above their middle, half their
    length x tan(pitch) up.
    """
    shape = _footprint(footprint)
    if shape.rectangle:
        ring = shape.inset(0.0)
        return [(ring[1], ring[2]), (ring[3], ring[0])]
    outline = _outline(shape)
    wide, found = _eave_skeleton(outline, overhang)
    return [(outline[k], outline[(k + 1) % len(outline)]) for k in _gables(wide, found)]


def _quads(ring: Array) -> list[list[int]]:
    """A flat face as convex quads and triangles between its corners (indices into ``ring``)."""
    bm = bmesh.new()
    try:
        face = bm.faces.new([bm.verts.new(corner.tolist()) for corner in ring])
        bm.verts.index_update()
        faces = bmesh.ops.triangulate(bm, faces=[face])["faces"]
        _ = bmesh.ops.join_triangles(bm, faces=faces, angle_face_threshold=math.pi, angle_shape_threshold=math.pi)
        return [[vert.index for vert in face.verts] for face in bm.faces]
    finally:
        bm.free()


def _skeleton_slab(part: _Part, shape: _Footprint, *, gable: bool, overhang: float, tan: float, rise: float) -> None:
    """
    A roof slab on an outline of any shape: a slope up from every side, meeting in the hips, valleys
    and ridges of its straight skeleton. With ``gable`` the ridges run out to every end they can.
    """
    outline = _outline(shape)
    wide, found = _eave_skeleton(outline, overhang)
    under = np.column_stack([found.points, shape.level + (found.inset - overhang) * tan])
    ends = _gables(wide, found) if gable else {}
    if gable and not ends:
        raise ValueError("footprint: a GABLE roof needs an end between two parallel sides, as a rectangle or an L has; "
                         "HIP takes any footprint")
    for side, node in ends.items():
        under[node, :2] = 0.5 * (wide[side] + wide[(side + 1) % len(wide)])
    upper = under + np.array([0.0, 0.0, rise])
    for side, ring in enumerate(found.faces):
        if side in ends:
            rake = [ring[0], ring[2], ring[1]]  # up one slope's edge and down the other's
            part.strip(under[rake], upper[rake], f"end{side}")
            continue
        part.strip(under[ring[:2]], upper[ring[:2]], f"fascia{side}")
        pieces = [ring] if len(ring) == 3 else [[ring[k] for k in piece] for piece in _quads(under[ring])]
        for piece in pieces:
            part.face(list(under[piece]), f"under{side}")
            part.face(list(upper[piece]), f"top{side}")


@builder
def roof(footprint: Sequence[Sequence[float]], *, kind: str = "GABLE", pitch: float = _PITCH, overhang: float = 0.3,
         thickness: float = 0.12, eave_curve: float = 0.0, tiers: int = 1, tier_height: float | None = None,
         name: str = "Roof", uv_scale: float = 1.0,
         part: str | None = None) -> bpy.types.Object:
    """
    A roof slab on a footprint: its underside meets the footprint's outline (the eaves line, at
    the footprint's height) and rises inward at ``pitch``; its eaves overhang outward, running on
    down the slope; its top is ``thickness`` above the underside, square to the slope.

    A HIP roof's ridge is the rectangle's length less its width, half the width x tan(pitch)
    above the eaves line; on a square or regular polygon the hips meet at a point.

    On any other outline (an L, a T, a courtyard's U, slanted sides) a slope rises from every side
    and they meet in hips, valleys and ridges, each in one flat piece from eave to ridge. A GABLE
    roof there runs its ridges out to every end between two parallel sides and hips the rest.

    :param footprint: The outline the roof sits on, as (x, y) points, or level (x, y, z) points to
        set its height: any that does not cross itself, of up to 256 sides, for GABLE and HIP; a
        rectangle or regular polygon for MANSARD; a regular polygon for PAGODA. Rounded
        coordinates are fine: within 0.1 % of regular (or square) it is made exact.
    :param kind: "GABLE" (ridge along the rectangle's length, open ends), "HIP", "PAGODA" or
        "MANSARD" (hipped: a 70 degree slope from the eaves to a curb at 70 % of the roof's height,
        then a 20 degree one to the ridge or apex; the eaves overhang runs on down the steep slope).
    :param pitch: The slope in degrees, over 0 and at most 75. A MANSARD's slopes are fixed: leave
        it at 35.
    :param overhang: How far the eaves reach past the footprint (and a gable's ends past its own).
    :param thickness: The slab's thickness, square to the slope.
    :param eave_curve: 0 to 1: lift the eaves' corners by eave_curve x overhang x 1.5, rising
        quadratically from the middle of each eave. Rectangles and regular polygons only.
    :param tiers: PAGODA only, 1 to 32: hip roofs stacked, each 0.7 x the one below, all but the top one
        a skirt ending where the next tier's walls stand.
    :param tier_height: PAGODA only: the height from one tier's eaves line to the next; None
        leaves 0.3 x the footprint's apothem between a skirt's top and the next tier.
    :param name: The new object's name.
    :param uv_scale: UVs are metres times this.
    :param part: The part (``agent.parts``) every face is in; default ``roof``, the builder's
        name.
    :return: The new object, in the active collection.
    :raises TypeError: For arguments of the wrong type.
    :raises ValueError: For a footprint that crosses itself or is not one ``kind`` takes, an
        overhang that would run eaves into each other, tiers on a roof other than PAGODA, a
        tier_height so small the tiers would meet, or other bad values.
    """
    shape = _footprint(footprint)
    form = cast(str, choice(kind, "kind", ROOFS))
    slope = number(pitch, "pitch", low=0.0, high=75.0, above=True)
    out = number(overhang, "overhang", low=0.0)
    thick = number(thickness, "thickness", low=0.0, above=True)
    curve = number(eave_curve, "eave_curve", low=0.0, high=1.0)
    count = whole(tiers, "tiers", low=1, high=_MOST_TIERS)
    spacing = None if tier_height is None else number(tier_height, "tier_height", low=0.0, above=True)
    label = name_arg(name)
    scale = number(uv_scale, "uv_scale", low=0.0, above=True)
    free = not (shape.rectangle or shape.regular)
    if free and (form not in ("GABLE", "HIP") or curve > 0.0):
        what = f"a {form} roof" if form not in ("GABLE", "HIP") else "eave_curve"
        raise ValueError(f"footprint: {what} needs a rectangle or regular polygon; this one is neither: its "
                         f"sides differ by {100.0 * shape.spread:.2g} % and its corners by "
                         f"{math.degrees(shape.bend):.2g} degrees (each must be under {100.0 * _FIT:g} % and "
                         f"{math.degrees(_FIT):.2g} degrees, a rectangle's corners that near square)")
    if form == "GABLE" and shape.regular and not shape.rectangle:
        raise ValueError("footprint: a GABLE roof needs an end between two parallel sides, as a rectangle or an L has; "
                         "HIP takes any footprint")
    if form == "PAGODA" and not shape.regular:
        raise ValueError("footprint: a PAGODA roof needs a regular polygon")
    if form != "PAGODA" and (count != 1 or spacing is not None):
        raise ValueError(f"tiers and tier_height are for PAGODA roofs only, not {form}")
    if form == "MANSARD" and slope != _PITCH:
        raise ValueError(f"pitch: a MANSARD's slopes are fixed at {_MANSARD[0]:g} and {_MANSARD[1]:g} degrees; leave "
                         f"pitch at {_PITCH:g}, not {slope:g}")
    tan = math.tan(math.radians(slope))
    rise = thick / math.cos(math.radians(slope))

    parts: list[_Part] = []
    if free:
        piece = _Part()
        _skeleton_slab(piece, shape, gable=form == "GABLE", overhang=out, tan=tan, rise=rise)
        parts.append(piece)
    elif form == "GABLE":
        piece = _Part()
        _gable_slab(piece, shape, _counts(shape.sides()[:1], curve > 0.0)[0], overhang=out, tan=tan, rise=rise,
                    lift=curve * out * 1.5)
        parts.append(piece)
    elif form == "HIP":
        piece = _Part()
        top = shape.half[1] if shape.rectangle else shape.apothem
        _hip_slab(piece, shape.inset, _counts(shape.sides(), curve > 0.0), overhang=out, top=top, closed=True,
                  rows=_SLOPE_ROWS, tan=tan, rise=rise, lift=curve * out * 1.5, base=shape.level)
        parts.append(piece)
    elif form == "MANSARD":
        steep, low = (math.tan(math.radians(angle)) for angle in _MANSARD[:2])
        top = shape.half[1] if shape.rectangle else shape.apothem
        tall = top / (_MANSARD[2] / steep + (1.0 - _MANSARD[2]) / low)  # both slopes together reach ``top``
        piece = _Part()
        _hip_slab(piece, shape.inset, _counts(shape.sides(), curve > 0.0), overhang=out, top=top, closed=True,
                  rows=_SLOPE_ROWS, tan=steep, rise=thick / math.cos(math.radians(_MANSARD[0])),
                  lift=curve * out * 1.5, base=shape.level,
                  crease=(_MANSARD[2] * tall / steep, low, thick / math.cos(math.radians(_MANSARD[1]))))
        parts.append(piece)
    else:  # PAGODA (a regular polygon)
        skirt = (1.0 - _TIER) * shape.apothem
        least = skirt * tan + rise
        if spacing is not None and spacing <= least:
            raise ValueError(f"tier_height must be over {least:.4g} so each tier clears the one below, not {spacing:g}")
        step = least + 0.3 * shape.apothem if spacing is None else spacing
        for tier in range(count):
            size = _TIER**tier
            tier_shape = _Footprint(shape.centre + (shape.corners - shape.centre) * size, shape.level, False, True,
                                    shape.centre, shape.along, shape.across, shape.half, shape.apothem * size,
                                    shape.given, shape.spread, shape.bend)
            last = tier == count - 1
            top = tier_shape.apothem if last else (1.0 - _TIER) * tier_shape.apothem
            piece = _Part()
            _hip_slab(piece, tier_shape.inset, _counts(tier_shape.sides(), curve > 0.0), overhang=out * size, top=top,
                      closed=last, rows=_SLOPE_ROWS if last else max(1, math.ceil(_SLOPE_ROWS * (1.0 - _TIER))),
                      tan=tan, rise=rise, lift=curve * out * size * 1.5, base=shape.level + tier * step)
            parts.append(piece)
    return _build(parts, [], name=label, builder_name="roof", uv_scale=scale,
                  args={"part": part, "footprint": shape.given, "kind": form, "pitch": slope, "overhang": out, "thickness": thick,
                        "eave_curve": curve, "tiers": count, "tier_height": tier_height, "name": label,
                        "uv_scale": scale})


# -- Stairs ------------------------------------------------------------------------------------


def _string(inner: float, outer: float, angles: Array, bottom: Array, depth: float, *, spiral: bool) -> Grid:
    """A stringer: a board from ``inner`` to ``outer`` (x, or radius round Z), its bottom edge at ``bottom``."""
    rows = []
    for angle, z in zip(angles, bottom, strict=True):
        if spiral:
            direction = np.array([math.cos(angle), math.sin(angle), 0.0])
            a, b = inner * direction, outer * direction
        else:  # ``angles`` are positions along Y
            a, b = np.array([inner, angle, 0.0]), np.array([outer, angle, 0.0])
        rows.append([a + z * _Z, b + z * _Z, b + (z + depth) * _Z, a + (z + depth) * _Z])
    return Grid(np.array(rows), closed_profile=True, closed_path=False, cap="NGON")


@builder
def stairs(width: float, height: float, run: float, *, steps: int | None = None, kind: str = "STRAIGHT",
           inner_radius: float = 0.3, turn: float = 360.0, stringers: bool = True, name: str = "Stairs",
           uv_scale: float = 1.0,
           part: str | None = None) -> bpy.types.Object:
    """
    A flight of steps from z = 0 up to ``height``: STRAIGHT climbs along +Y from y = 0, ``width``
    wide across x = 0; SPIRAL climbs counter-clockwise round the Z axis from +X, its steps from
    ``inner_radius`` out to ``inner_radius + width``.

    A straight flight is one solid block down to z = 0. A spiral's steps are wedges one riser
    thick, side by side round the axis and held only by the stringers (no newel post). Stringers
    are boards along both sides (both edges of a spiral), 1.5 risers deep, their lower edge on
    the line through the steps' back corners; the steps fit between them.

    :param width: The steps' width (with the stringers).
    :param height: The total rise.
    :param run: STRAIGHT: the total going (horizontal length); SPIRAL ignores it.
    :param steps: How many steps, 1 to 300; None picks the fewest whose risers are at most 0.18 m.
    :param kind: "STRAIGHT" or "SPIRAL".
    :param inner_radius: SPIRAL: the steps' inner radius, over 0.
    :param turn: SPIRAL: degrees turned from the bottom step to the top one.
    :param stringers: Add the stringers.
    :param name: The new object's name.
    :param uv_scale: UVs are metres times this.
    :param part: The part (``agent.parts``) every face is in; default ``stairs``, the builder's
        name.
    :return: The new object, in the active collection.
    :raises TypeError: For arguments of the wrong type.
    :raises ValueError: For a STRAIGHT run that is not over 0, a SPIRAL inner_radius that is not
        over 0, over 300 steps (given, or needed for the height), or other bad values.
    """
    wide = number(width, "width", low=0.0, above=True)
    tall = number(height, "height", low=0.0, above=True)
    form = cast(str, choice(kind, "kind", STAIRS))
    length = number(run, "run", low=0.0, above=form == "STRAIGHT")
    if steps is None:
        count = max(1, math.ceil(tall / _RISER - 1e-9))
        if count > _MOST_STEPS:
            raise ValueError(f"height {tall:g} m needs {count} steps of risers at most {_RISER:g} m, over the "
                             f"{_MOST_STEPS} a flight may have: is it in metres? Give steps, or build several flights")
    else:
        count = whole(steps, "steps", low=1)
        if count > _MOST_STEPS:
            raise ValueError(f"steps: {count} is over the {_MOST_STEPS} a flight may have; build several flights")
    inner = number(inner_radius, "inner_radius", low=0.0, above=form == "SPIRAL")
    angle = number(turn, "turn", low=0.0, high=3600.0, above=True)
    boxed = flag(stringers, "stringers")
    label = name_arg(name)
    scale = number(uv_scale, "uv_scale", low=0.0, above=True)
    riser = tall / count
    board = min(0.05, 0.1 * wide)
    heights = np.linspace(0.0, tall, count + 1)
    parts: list[_Part] = []
    grids: list[Grid] = []
    if form == "STRAIGHT":
        x0, x1 = (-0.5 * wide + board, 0.5 * wide - board) if boxed else (-0.5 * wide, 0.5 * wide)
        ys = np.linspace(0.0, length, count + 1)
        zs = heights
        piece = _Part()

        def at(x: float, y: float, z: float) -> Array:
            return np.array([x, y, z])

        for side, x in (("side0", x0), ("side1", x1)):
            for i in range(count):
                for j in range(i + 1):
                    piece.face([at(x, ys[i], zs[j]), at(x, ys[i + 1], zs[j]), at(x, ys[i + 1], zs[j + 1]),
                               at(x, ys[i], zs[j + 1])], side)
        for i in range(count):
            piece.face([at(x0, ys[i], zs[i + 1]), at(x1, ys[i], zs[i + 1]), at(x1, ys[i + 1], zs[i + 1]),
                       at(x0, ys[i + 1], zs[i + 1])], f"tread{i}")
            piece.face([at(x0, ys[i], zs[i]), at(x1, ys[i], zs[i]), at(x1, ys[i], zs[i + 1]), at(x0, ys[i], zs[i + 1])],
                      f"riser{i}")
            piece.face([at(x0, ys[i], 0.0), at(x1, ys[i], 0.0), at(x1, ys[i + 1], 0.0), at(x0, ys[i + 1], 0.0)], "bottom")
            piece.face([at(x0, length, zs[i]), at(x1, length, zs[i]), at(x1, length, zs[i + 1]),
                       at(x0, length, zs[i + 1])], "back")
        parts.append(piece)
        if boxed:
            ends = np.array([0.0, length])
            for a, b in ((-0.5 * wide, x0), (x1, 0.5 * wide)):
                grids.append(_string(a, b, ends, np.array([0.0, tall]), _STRING * riser, spiral=False))
    else:
        if angle / count >= 360.0 - 1e-9:
            raise ValueError(f"turn: {count} step(s) turning {angle:g} degrees would each turn a whole circle; give "
                             "more steps or less turn")
        outer = inner + wide
        a_in, a_out = (inner + board, outer - board) if boxed else (inner, outer)
        each = math.radians(angle) / count
        pieces = max(1, math.ceil(math.degrees(each) / 15.0 - 1e-9))
        for k in range(count):
            phis = k * each + each * np.arange(pieces + 1) / pieces
            ring = np.column_stack([np.cos(phis), np.sin(phis), np.zeros(pieces + 1)])
            low, high = float(heights[k]), float(heights[k + 1])
            low_in, low_out = a_in * ring + low * _Z, a_out * ring + low * _Z
            high_in, high_out = a_in * ring + high * _Z, a_out * ring + high * _Z
            piece = _Part()
            piece.strip(high_in, high_out, "top")
            piece.strip(low_in, low_out, "bottom")
            piece.strip(low_in, high_in, "inner", mapped=True)
            piece.strip(low_out, high_out, "outer", mapped=True)
            piece.face([low_in[0], low_out[0], high_out[0], high_in[0]], "riser")
            piece.face([low_in[-1], low_out[-1], high_out[-1], high_in[-1]], "back")
            parts.append(piece)
        if boxed:
            samples = max(2, math.ceil(angle / 10.0 - 1e-9) + 1)
            angles = np.linspace(0.0, math.radians(angle), samples)
            bottom = tall * angles / math.radians(angle)
            for a, b in ((inner, a_in), (a_out, outer)):
                grids.append(_string(a, b, angles, bottom, _STRING * riser, spiral=True))
    return _build(parts, grids, name=label, builder_name="stairs", uv_scale=scale,
                  args={"part": part, "width": wide, "height": tall, "run": length, "steps": steps, "kind": form,
                        "inner_radius": inner, "turn": angle, "stringers": boxed, "name": label, "uv_scale": scale})


# -- Railings ----------------------------------------------------------------------------------


def _rounded(width: float, height: float, radius: float, pieces: int = 3) -> Array:
    """A rounded rectangle centred on the origin, counter-clockwise from its lower right corner."""
    out: list[tuple[float, float]] = []
    for k, (sx, sy) in enumerate(((1.0, -1.0), (1.0, 1.0), (-1.0, 1.0), (-1.0, -1.0))):
        cx, cy = sx * (0.5 * width - radius), sy * (0.5 * height - radius)
        for j in range(pieces + 1):
            angle = math.radians(-90.0 + 90.0 * k + 90.0 * j / pieces)
            out.append((cx + radius * math.cos(angle), cy + radius * math.sin(angle)))
    return np.array(out)


#: The default rail: a rounded rectangle 0.06 wide and 0.04 tall.
_RAIL = _rounded(0.06, 0.04, 0.01)


def _post_places(line: Array, closed: bool, spacing: float) -> list[float]:
    """
    Arc lengths along a path for posts, in order: at its ends, at corners turning over 30
    degrees, and evenly between them at most ``spacing`` apart. Round a closed path they may run
    past its length (``_point_at`` wraps them).
    """
    loop = np.vstack([line, line[:1]]) if closed else line
    arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(loop, axis=0), axis=1))])
    total = float(arc[-1])
    count = len(line)
    corners: list[int] = []
    for k in range(count):
        if not closed and k in (0, count - 1):
            continue
        a, b = line[k] - line[k - 1], line[(k + 1) % count] - line[k]
        cosine = float(a @ b) / (float(np.linalg.norm(a)) * float(np.linalg.norm(b)))
        if math.degrees(math.acos(max(-1.0, min(1.0, cosine)))) > 30.0:
            corners.append(k)
    if closed:
        anchors = [float(arc[k]) for k in corners] or [0.0]
        anchors.append(anchors[0] + total)
    else:
        anchors = [0.0] + [float(arc[k]) for k in corners] + [total]
    places: list[float] = []
    for start, end in itertools.pairwise(anchors):
        pieces = max(1, math.ceil((end - start) / spacing - 1e-9))
        places += [start + (end - start) * i / pieces for i in range(pieces)]
    if not closed:
        places.append(total)
    return places


def _point_at(line: Array, closed: bool, place: float) -> tuple[Array, Array]:
    """The point at an arc length along a path (wrapping round a closed one) and the path's level direction there (at a corner, the next side's)."""
    loop = np.vstack([line, line[:1]]) if closed else line
    seg = np.diff(loop, axis=0)
    lengths = np.linalg.norm(seg, axis=1)
    arc = np.concatenate([[0.0], np.cumsum(lengths)])
    if closed:
        place %= float(arc[-1])
    k = int(min(np.searchsorted(arc, place, side="right") - 1, len(seg) - 1))
    k = max(k, 0)
    t = (place - float(arc[k])) / float(lengths[k])
    point = loop[k] + seg[k] * t
    level = seg[k] * np.array([1.0, 1.0, 0.0])  # at a corner, the side leaving it (square to both at a right angle)
    norm = float(np.linalg.norm(level))
    return point, level / norm if norm > 1e-9 else _X


def _box(part: _Part, base: Array, along: Array, size: float, tall: float) -> None:
    """A square upright post ``size`` wide, faces square to ``along``, from ``base`` up ``tall``."""
    side = np.cross(_Z, along)
    h = 0.5 * size
    bottom = np.array([base - h * along - h * side, base + h * along - h * side, base + h * along + h * side,
                       base - h * along + h * side])
    part.prism(bottom, bottom + tall * _Z)


@builder
def railing(path: Sequence[Sequence[float]] | bpy.types.Object, *, height: float = 1.0, post_spacing: float = 1.2,
            post_size: float = 0.06, rail_profile: Sequence[Sequence[float]] | None = None, balusters: int = 0,
            name: str = "Railing", uv_scale: float = 1.0,
            part: str | None = None) -> bpy.types.Object:
    """
    A railing along a path: square posts at its ends, at corners turning over 30 degrees and
    evenly between, at most ``post_spacing`` apart; a rail swept along the path with its top
    ``height`` above it (kept upright); ``balusters`` thinner bars between each pair of posts.

    :param path: 3D points (world space) or a curve object (its first spline, Bezier or Poly). A
        cyclic spline, or points whose last repeats the first, makes a closed loop of railing.
    :param height: The rail's top above the path.
    :param post_spacing: The most distance between posts along the path.
    :param post_size: The posts' width (balusters are half as wide).
    :param rail_profile: The rail's section, 2D points round a closed outline (X across, Y up; it
        may repeat its first point last); None is a rounded rectangle 0.06 wide and 0.04 tall.
    :param balusters: Bars between each pair of neighbouring posts, 0 to 100.
    :param name: The new object's name.
    :param uv_scale: UVs are metres times this.
    :param part: The part (``agent.parts``) every face is in; default ``railing``, the builder's
        name.
    :return: The new object, in the active collection.
    :raises TypeError: For a path that is neither points nor a curve object, or arguments of the
        wrong type.
    :raises ValueError: For a path of fewer than 2 points or two in the same place, a profile of
        fewer than 3 points, or other bad values.
    """
    line, cyclic = path_points(path)
    given = line
    if len(line) > 3 and float(np.linalg.norm(line[0] - line[-1])) < 1e-9:  # back to its start: a loop
        cyclic = True
    if cyclic and len(line) > 2 and float(np.linalg.norm(line[0] - line[-1])) < 1e-9:
        line = line[:-1]
    tall = number(height, "height", low=0.0, above=True)
    spacing = number(post_spacing, "post_spacing", low=0.0, above=True)
    size = number(post_size, "post_size", low=0.0, above=True)
    profile = _RAIL if rail_profile is None else unrepeated(points(rail_profile, "rail_profile", 2, least=3), 3)
    between = whole(balusters, "balusters", low=0, high=_MOST_BALUSTERS)
    label = name_arg(name)
    scale = number(uv_scale, "uv_scale", low=0.0, above=True)

    top, bottom = float(profile[:, 1].max()), float(profile[:, 1].min())
    rail_line = line + np.array([0.0, 0.0, tall - top])
    rows = sweep_rows(profile, rail_line, cyclic, up=_Z)  # raises for two points in the same place
    rail = Grid(rows, closed_profile=True, closed_path=cyclic, cap=None if cyclic else "QUAD")
    reach = tall - top + 0.5 * (top + bottom)  # posts end inside the rail
    places = _post_places(line, cyclic, spacing)
    parts: list[_Part] = []
    for place in places:
        point, along = _point_at(line, cyclic, place)
        piece = _Part()
        _box(piece, point, along, size, reach)
        parts.append(piece)
    if between:
        total = float(np.sum(np.linalg.norm(np.diff(np.vstack([line, line[:1]]) if cyclic else line, axis=0), axis=1)))
        for start, end in itertools.pairwise([*places, places[0] + total] if cyclic else places):
            for i in range(between):
                point, along = _point_at(line, cyclic, start + (end - start) * (i + 1) / (between + 1))
                piece = _Part()
                _box(piece, point, along, 0.5 * size, reach)
                parts.append(piece)
    return _build(parts, [rail], name=label, builder_name="railing", uv_scale=scale,
                  args={"part": part, "path": path if isinstance(path, bpy.types.Object) else given, "height": tall,
                        "post_spacing": spacing, "post_size": size,
                        "rail_profile": None if rail_profile is None else profile,
                        "balusters": between, "name": label, "uv_scale": scale})
