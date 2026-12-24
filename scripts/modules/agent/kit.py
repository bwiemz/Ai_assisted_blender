# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Modular building kits: pieces made to one grid, checked against it and assembled cell by cell.

A ``KitSpec`` sets the grid: cells ``length`` square and ``height`` tall, walls ``thickness``
thick, every size a whole number of ``snap``. ``piece`` makes one of ``KINDS`` to it. A piece's
origin is its pivot, its corner at the least x, y and z. A wall runs along +X with its outer face
at y = 0, so it stands with that face on a grid line and its thickness inside the building. All
walls have vertices at the same heights up their ends (the floor, every opening's edges and the
top), so any two meet vertex to vertex.

UVs are world-aligned: each face is projected square onto its own plane, u level and v up it, at
``texel_density`` texture pixels per metre of a ``texture_size`` texture, so a tiling texture runs
on across neighbouring pieces. Trims (the frames round openings, ``TRIM`` and ``ROOF_EDGE``) are
strips swept along their path, marked 1 in the face attribute ``agent_kit_trim``; given
``trim_rows`` they are laid onto those rows of a trim sheet by ``agent.uv.trim_align``.

``check`` measures pieces against the spec where they stand (world space: rotated, scaled and
parented pieces count as placed). ``assemble`` places pieces on the grid as collection instances.

Typical use::

    spec = agent.kit.KitSpec(length=4.0, height=3.5, thickness=0.25)
    pieces = {kind: agent.kit.piece(kind, spec) for kind in ("WALL", "WALL_DOOR", "CORNER_OUT")}
    agent.kit.check(pieces, spec)  # {"passed": True, "issues": []}
    agent.kit.assemble({(0, 0, 0): ("CORNER_OUT", 0), (1, 0, 0): ("WALL_DOOR", 0)}, pieces, spec=spec)
"""

from __future__ import annotations

__all__ = (
    "CELL",
    "DEFAULT_SPEC",
    "KINDS",
    "PIVOTS",
    "RECORD",
    "SIDES",
    "STEP_PROFILE",
    "STYLE_KEYS",
    "TRIM_ATTRIBUTE",
    "KitSpec",
    "Opening",
    "assemble",
    "check",
    "edge_signature",
    "piece",
)

import json
import math
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, fields
from typing import Any, cast

import bmesh
import bpy
import numpy as np
import numpy.typing as npt
from mathutils import Matrix

from ._numbers import MOST_INT, number, shown, whole
from ._result import returns
from ._surface import world_matrix
from ._uvproject import UV_MAP, world_aligned
from .health import report
from .parts import assign, check_name, stamp
from .schema import suggest
from .shapes import stairs
from .shapes.core import Grid, Layout, add_grid, choice, name_arg, points, unrepeated
from .uv import TrimRow, TrimSheet, islands, trim_align

Floats = npt.NDArray[np.float64]

#: The pieces ``piece`` makes, each fitting one grid cell (``length`` square, ``height`` tall)
#: from its pivot corner. WALL runs along +X, its outer face at y = 0. WALL_DOOR and WALL_WINDOW
#: are walls with that opening (centred, ``KitSpec.opening``) and a frame round it. WALL_HALF is
#: half a wall's length (in whole snaps). CORNER_OUT is the L of two walls round a building's
#: outside corner, its outer faces at x = 0 and y = 0. CORNER_IN is the ``thickness``-square post
#: that fills a re-entrant corner, where two walls' inner faces leave a gap. FLOOR and CEILING
#: are a cell's slab, ``thickness`` thick (a CEILING closes the cell below its own: put it in the
#: cell above the room). PILLAR is a ``snap``-square column. STAIR is a solid straight flight
#: climbing +Y, half a cell wide. TRIM is a molding along +X. ROOF_EDGE is a coping along +X that
#: caps a wall's top (put it in the cell above the wall).
KINDS = ("WALL", "WALL_DOOR", "WALL_WINDOW", "WALL_HALF", "CORNER_OUT", "CORNER_IN", "FLOOR", "CEILING", "PILLAR",
         "STAIR", "TRIM", "ROOF_EDGE")
#: Where a piece's origin is: its least x, y (a wall's outer face) and z.
PIVOTS = ("CORNER",)
#: The connection planes ``edge_signature`` reads: a piece's least and greatest x and z.
SIDES = ("-X", "+X", "-Z", "+Z")
#: The profiles ``piece``'s ``style`` may give, each a list of 2D points (a closed outline).
STYLE_KEYS = ("frame_profile", "trim_profile", "edge_profile")
#: The default frame and trim profile: a 6 cm step, 6 cm out for 4 cm, then 3 cm for 4 cm more.
STEP_PROFILE: tuple[tuple[float, float], ...] = ((0.0, 0.0), (0.06, 0.0), (0.06, 0.04), (0.03, 0.04), (0.03, 0.08),
                                                 (0.0, 0.08))
#: The custom property holding a piece's kind, spec and style (JSON).
RECORD = "agent_kit"
#: The custom property on an ``assemble`` placement: [ix, iy, iz, quarter turns].
CELL = "agent_kit_cell"
#: The face attribute marking a piece's trims (1) apart from its body (0).
TRIM_ATTRIBUTE = "agent_kit_trim"

_WALLS = ("WALL", "WALL_DOOR", "WALL_WINDOW", "WALL_HALF")
_PROTOTYPE = "agent_kit_prototype"  # marks a collection holding one piece for ``assemble`` to instance
_TOLERANCE = 1e-4  # metres (0.1 mm): how near a bound, pivot or end vertex must be to where it belongs
_UV_TOLERANCE = 1e-4  # UV units a trim may stray past its row
_DENSITY = 0.1  # the share a piece's texel density may stray from the spec's
_WELD = 1e-6  # metres: corners of one shell this close are one vertex
_LEAST_SNAP = 0.01  # metres
_MOST_SNAPS = 10_000  # a size's most grid steps
_LEAST_WALL = 0.05  # metres of wall an opening leaves on every side
_LEAST_THICKNESS = 0.001  # metres: a wall or slab any thinner is too thin to build
_LEAST_OPENING = 0.01  # metres: an opening's least size each way
_MOST_TEXTURE = 65536  # pixels
_MOST_PLACEMENTS = 100_000
_EDGE_RISE = (0.1, 0.15)  # metres: the default coping's height at its outer face and at its inner one
_WHOLE = re.compile(r"[+-]?[0-9]+")  # ASCII digits only: no '1_0', no other scripts' digits
_QUARTERS = ((1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0))  # cos and sin of 0, 90, 180 and 270 degrees


# -- The spec ----------------------------------------------------------------------------------


@dataclass(frozen=True)
class Opening:
    """
    The openings of ``WALL_DOOR`` and ``WALL_WINDOW``, in metres, each centred along its wall.

    :param door_width: The door's width.
    :param door_height: The door's height, from the floor.
    :param window_width: The window's width.
    :param window_height: The window's height.
    :param sill: The window's bottom, above the floor.
    :raises TypeError: For a value that is not a number.
    :raises ValueError: For a value under 1 cm.
    """

    door_width: float = 1.2
    door_height: float = 2.4
    window_width: float = 1.4
    window_height: float = 1.6
    sill: float = 1.0

    def __post_init__(self) -> None:
        for field in fields(self):
            object.__setattr__(self, field.name, number(getattr(self, field.name), f"opening.{field.name}",
                                                        low=_LEAST_OPENING))


def _on_grid(value: float, snap: float) -> bool:
    steps = value / snap
    return abs(steps - round(steps)) * snap <= _TOLERANCE


@dataclass(frozen=True)
class KitSpec:
    """
    A kit's grid and the sizes its pieces share, in metres.

    :param length: A wall's length and a cell's width, a whole number of ``snap``.
    :param height: A wall's height and a storey's, a whole number of ``snap``.
    :param thickness: A wall's and a slab's thickness, at least 1 mm, at most ``snap`` and under
        ``length``.
    :param snap: The grid step, at least 0.01. Every piece's bounds and pivot lie on it, a side
        thinner than it with one face on it.
    :param pivot: Where a piece's origin is (``PIVOTS``): ``CORNER``, its least x, y and z.
    :param texel_density: Texture pixels per metre, over 0.
    :param trim_rows: Rows of a trim sheet (``agent.uv.TrimRow``, or dicts of their fields) the
        trims are laid onto; none leaves them at ``texel_density``.
    :param opening: The door and the window (an ``Opening``, or a dict of its fields).
    :param texture_size: The texture's size in pixels, at which ``texel_density`` is measured
        (and the trim sheet's height).
    :raises TypeError: For a value of the wrong type.
    :raises ValueError: For a size off the grid, an opening that leaves under 5 cm of wall on a
        side, a trim row under a pixel tall at ``texture_size``, or another bad value.
    """

    length: float = 4.0
    height: float = 4.0
    thickness: float = 0.25
    snap: float = 0.5
    pivot: str = "CORNER"
    texel_density: float = 512.0
    trim_rows: Sequence[TrimRow] = ()
    opening: Opening = Opening()
    texture_size: int = 2048

    def __post_init__(self) -> None:
        snap = number(self.snap, "snap", low=_LEAST_SNAP)
        sizes: dict[str, float] = {}
        for arg in ("length", "height"):
            value = number(getattr(self, arg), arg, low=0.0, above=True)
            if not _on_grid(value, snap) or round(value / snap) < 1:
                raise ValueError(f"{arg} must be a whole number of snaps ({snap:g} m), not {value:g}")
            if round(value / snap) > _MOST_SNAPS:
                raise ValueError(f"{arg}: {value:g} m is over {_MOST_SNAPS} snaps of {snap:g} m; is it in metres?")
            sizes[arg] = round(value / snap) * snap
        thickness = number(self.thickness, "thickness", low=_LEAST_THICKNESS, high=snap)
        if thickness >= sizes["length"]:
            raise ValueError(f"thickness: {thickness:g} m must be under length ({sizes['length']:g} m)")
        pivot = cast(str, choice(self.pivot, "pivot", PIVOTS))
        density = number(self.texel_density, "texel_density", low=0.0, above=True)
        size = whole(self.texture_size, "texture_size", low=1, high=_MOST_TEXTURE)
        given = cast(object, self.opening)  # MCP callers send any JSON type
        if isinstance(given, Mapping):
            opening = Opening(**cast(Mapping[str, Any], given))
        elif isinstance(given, Opening):
            opening = given
        else:
            raise TypeError(f"opening must be an Opening or a dict of its fields, not {shown(given)}")
        length, height = sizes["length"], sizes["height"]
        for arg, width in (("door_width", opening.door_width), ("window_width", opening.window_width)):
            if width > length - 2.0 * _LEAST_WALL:
                raise ValueError(f"opening.{arg}: {width:g} m leaves under {_LEAST_WALL:g} m of a {length:g} m wall "
                                 "on each side")
        for arg, top in (("door_height", opening.door_height), ("window_height", opening.sill + opening.window_height)):
            if top > height - _LEAST_WALL:
                raise ValueError(f"opening.{arg}: its top, {top:g} m up, leaves under {_LEAST_WALL:g} m of a "
                                 f"{height:g} m wall above it")
        if opening.sill < _LEAST_WALL:
            raise ValueError(f"opening.sill must be at least {_LEAST_WALL:g} m, not {opening.sill:g}")
        rows = _trim_rows(self.trim_rows, size)
        for name, value in (("length", length), ("height", height), ("thickness", thickness), ("snap", snap),
                            ("pivot", pivot), ("texel_density", density), ("trim_rows", rows), ("opening", opening),
                            ("texture_size", size)):
            object.__setattr__(self, name, value)


def _trim_rows(value: object, size: int) -> tuple[TrimRow, ...]:
    if isinstance(value, str | bytes | Mapping) or not isinstance(value, Sequence):
        raise TypeError(f"trim_rows must be a list of trim rows, not {shown(value)}")
    if not value:
        return ()
    sheet = TrimSheet("kit", size, list(cast(Sequence[Any], value)))  # checks each row and their names
    for row in sheet.rows:
        tall = (row.v1 - row.v0) * size
        if tall < 1.0:
            raise ValueError(f"trim_rows: row {row.name!r} is {tall:.3g} px tall at texture_size {size}; a row needs "
                             "at least 1 px")
    return tuple(TrimRow(**asdict(row)) for row in sheet.rows)  # copies: the spec is frozen


#: The spec ``piece`` and ``assemble`` take by default: every ``KitSpec`` field at its default.
DEFAULT_SPEC = KitSpec()


def _spec(value: object) -> KitSpec:
    if isinstance(value, KitSpec):
        return value
    if isinstance(value, Mapping):
        return KitSpec(**cast(Mapping[str, Any], value))
    raise TypeError(f"spec must be a KitSpec or a dict of its fields, not {shown(value)}")


def _wall_rows(spec: KitSpec) -> list[float]:
    """The heights every wall has vertices at up its ends: the floor, every opening's edges and the top."""
    o = spec.opening
    return sorted({round(z, 9) for z in (0.0, spec.height, o.door_height, o.sill, o.sill + o.window_height)})


def _half(spec: KitSpec) -> float:
    """Half a wall's length, rounded down to whole snaps (at least one)."""
    return max(1, math.floor(spec.length / 2.0 / spec.snap + 1e-9)) * spec.snap


# -- Style -------------------------------------------------------------------------------------


def _fitted(profile: Sequence[tuple[float, float]], most_x: float, most_y: float) -> tuple[tuple[float, float], ...]:
    """A default profile shrunk, alike both ways, to at most ``most_x`` by ``most_y``."""
    factor = min(1.0, most_x / max(x for x, _y in profile), most_y / max(y for _x, y in profile))
    return tuple((x * factor, y * factor) for x, y in profile)


def _profiles(style: object, spec: KitSpec) -> dict[str, Floats]:
    given = {} if style is None else style
    if not isinstance(given, Mapping):
        raise TypeError(f"style must be a dict of profiles, not {shown(style)}")
    unknown = [str(key) for key in cast(Mapping[object, object], given) if key not in STYLE_KEYS]
    if unknown:
        raise ValueError(f"style: unknown key {unknown[0]!r}{suggest(unknown[0], STYLE_KEYS)}; keys: "
                         f"{', '.join(STYLE_KEYS)}")
    t, o = spec.thickness, spec.opening
    # The defaults shrink to fit a small spec (a thin wall, a fine snap, a small opening), so it builds.
    reach = min(o.door_width / 2.0, o.door_height, o.window_width / 2.0, o.window_height / 2.0) / 2.0
    rise = min(1.0, spec.snap / max(_EDGE_RISE))
    defaults: dict[str, object] = {
        "frame_profile": _fitted(STEP_PROFILE, reach, t), "trim_profile": _fitted(STEP_PROFILE, spec.snap, spec.snap),
        "edge_profile": ((0.0, 0.0), (t, 0.0), (t, _EDGE_RISE[1] * rise), (0.0, _EDGE_RISE[0] * rise))}
    found: dict[str, Floats] = {}
    for key, default in defaults.items():
        arg = f"style[{key!r}]"
        profile = unrepeated(points(cast(Mapping[str, object], given).get(key, default), arg, 2, least=3), 3)
        x, y = profile[:, 0], profile[:, 1]
        if abs(float(np.dot(x, np.roll(y, -1)) - np.dot(np.roll(x, -1), y))) < 1e-12:
            raise ValueError(f"{arg} encloses no area")
        found[key] = profile
    return found


def _check_frame(profile: Floats, spec: KitSpec, width: float, height: float, *, door: bool) -> None:
    """
    A frame's profile (reach into the opening, depth into the wall) must keep inside the wall and
    the opening: its side bars and a window's sill bar and head bar must not meet.
    """
    reach, depth = profile[:, 0], profile[:, 1]
    if float(reach.min()) < -_WELD or float(depth.min()) < -_WELD or float(depth.max()) > spec.thickness + _WELD:
        raise ValueError(f"style['frame_profile'] must reach from 0 into the opening and lie from 0 to "
                         f"{spec.thickness:g} m (the thickness) deep, not reach {float(reach.min()):g} to "
                         f"{float(reach.max()):g} and depth {float(depth.min()):g} to {float(depth.max()):g}")
    if float(reach.max()) >= min(width / 2.0, height if door else height / 2.0):
        raise ValueError(f"style['frame_profile'] reaches {float(reach.max()):g} m into a {width:g} x {height:g} m "
                         "opening, closing it")


def _strip_profile(profile: Floats, key: str, spec: KitSpec) -> Floats:
    """A trim's profile (out from its wall, up), moved so its least coordinates are 0; at most a snap each way."""
    moved = profile - profile.min(axis=0)
    if float(moved.max()) > spec.snap + _WELD:
        raise ValueError(f"style[{key!r}] is {float(moved[:, 0].max()):g} x {float(moved[:, 1].max()):g} m; a trim "
                         f"stays within one snap ({spec.snap:g} m) each way")
    return moved


# -- Meshing -----------------------------------------------------------------------------------


class _Shell:
    """Faces welded where their corners meet: one closed part of a piece."""

    def __init__(self, bm: bmesh.types.BMesh) -> None:
        self.bm: bmesh.types.BMesh = bm
        self.verts: dict[tuple[int, int, int], bmesh.types.BMVert] = {}

    def face(self, *corners: Sequence[float]) -> None:
        ring: list[bmesh.types.BMVert] = []
        for c in corners:
            key = (round(c[0] / _WELD), round(c[1] / _WELD), round(c[2] / _WELD))
            vert = self.verts.get(key)
            if vert is None:
                vert = self.verts[key] = self.bm.verts.new((float(c[0]), float(c[1]), float(c[2])))
            ring.append(vert)
        _ = self.bm.faces.new(ring)


def _box(shell: _Shell, xs: Sequence[float], zs: Sequence[float], depth: float,
         hole: tuple[int, int, int, int] | None) -> None:
    """
    A box from ``xs[0]`` to ``xs[-1]``, y 0 to ``depth`` and ``zs[0]`` to ``zs[-1]``: its front and
    back a grid of ``xs`` by ``zs`` with the hole's cells (columns i0 to i1, rows k0 to k1, ends
    excluded) left out, its ends strips by ``zs``, its top and bottom strips by ``xs``, and the
    hole's sides joining front and back (none where the hole reaches the bottom or top).
    """
    columns, rows = len(xs) - 1, len(zs) - 1

    def open_cell(i: int, k: int) -> bool:
        return hole is not None and hole[0] <= i < hole[1] and hole[2] <= k < hole[3]

    def across(x0: float, x1: float, z: float) -> None:  # a quad through the thickness, along x
        shell.face((x0, 0.0, z), (x1, 0.0, z), (x1, depth, z), (x0, depth, z))

    def upright(x: float, z0: float, z1: float) -> None:  # a quad through the thickness, up z
        shell.face((x, 0.0, z0), (x, depth, z0), (x, depth, z1), (x, 0.0, z1))

    for i in range(columns):
        for k in range(rows):
            if not open_cell(i, k):
                for y in (0.0, depth):
                    shell.face((xs[i], y, zs[k]), (xs[i + 1], y, zs[k]), (xs[i + 1], y, zs[k + 1]), (xs[i], y, zs[k + 1]))
    for x in (xs[0], xs[-1]):
        for k in range(rows):
            upright(x, zs[k], zs[k + 1])
    for i in range(columns):
        if not open_cell(i, 0):
            across(xs[i], xs[i + 1], zs[0])
        if not open_cell(i, rows - 1):
            across(xs[i], xs[i + 1], zs[-1])
    if hole is not None:
        i0, i1, k0, k1 = hole
        for x in (xs[i0], xs[i1]):
            for k in range(k0, k1):
                upright(x, zs[k], zs[k + 1])
        for k in (k0, k1):
            if 0 < k < rows:
                for i in range(i0, i1):
                    across(xs[i], xs[i + 1], zs[k])


def _prism(shell: _Shell, outline: Sequence[tuple[float, float]], zs: Sequence[float],
           caps: Sequence[Sequence[int]]) -> None:
    """``outline`` (x, y) stood up through ``zs``: a quad per outline edge per row, and ``caps`` (outline indices) at both ends."""
    count = len(outline)
    for j in range(count):
        (x0, y0), (x1, y1) = outline[j], outline[(j + 1) % count]
        for k in range(len(zs) - 1):
            shell.face((x0, y0, zs[k]), (x1, y1, zs[k]), (x1, y1, zs[k + 1]), (x0, y0, zs[k + 1]))
    for cap in caps:
        for z in (zs[0], zs[-1]):
            shell.face(*[(outline[i][0], outline[i][1], z) for i in cap])


def _frame(profile: Floats, a: float, b: float, bottom: float, top: float, *, door: bool) -> Grid:
    """
    The frame round an opening from x = ``a`` to ``b`` and z = ``bottom`` to ``top``: the profile
    (reach into the opening, depth into the wall from its outer face) swept round it and mitred at
    its corners. A window's goes all round; a door's runs from the floor up one side, across and
    down the other, closed at both ends.
    """
    if door:
        path = (((a, bottom), (1.0, 0.0)), ((a, top), (1.0, -1.0)), ((b, top), (-1.0, -1.0)), ((b, bottom), (-1.0, 0.0)))
    else:
        path = (((a, bottom), (1.0, 1.0)), ((b, bottom), (-1.0, 1.0)), ((b, top), (-1.0, -1.0)), ((a, top), (1.0, -1.0)))
    rows = np.array([[(x + r * dx, d, z + r * dz) for r, d in profile] for (x, z), (dx, dz) in path], dtype=np.float64)
    return Grid(rows, closed_profile=True, closed_path=not door, cap="NGON" if door else None)


def _strip(profile: Floats, length: float) -> Grid:
    """``profile`` (out along +Y, up along +Z) swept along x from 0 to ``length``, closed at both ends."""
    rows = np.array([[(x, p, q) for p, q in profile] for x in (0.0, length)], dtype=np.float64)
    return Grid(rows, closed_profile=True, closed_path=False, cap="NGON")


def _stair(body: bmesh.types.BMesh, spec: KitSpec, label: str) -> None:
    """A solid straight flight up +Y, half a cell wide and one cell long, from x = 0, added to ``body``."""
    width = _half(spec)
    # No stringers: they rise above the top step (~0.26 m on a 4 m flight), off the grid.
    made = stairs(width, spec.height, spec.length, stringers=False, name=f"{label}_flight")
    mesh = cast(bpy.types.Mesh, made.data)
    try:
        body.from_mesh(mesh)
    finally:
        bpy.data.objects.remove(made)
        bpy.data.meshes.remove(mesh)
    _ = bmesh.ops.translate(body, vec=(width / 2.0, 0.0, 0.0), verts=list(body.verts))


def _shape(form: str, spec: KitSpec, profiles: dict[str, Floats], body: bmesh.types.BMesh,
           trims: bmesh.types.BMesh, label: str) -> None:
    """Build the piece: its body (closed shells) into ``body``, its trims (swept strips) into ``trims``."""
    length, height, thick = spec.length, spec.height, spec.thickness
    o = spec.opening
    rows = _wall_rows(spec)
    shell = _Shell(body)
    uv_scale = spec.texel_density / spec.texture_size
    layout = Layout()
    if form in ("WALL", "WALL_HALF"):
        _box(shell, (0.0, length if form == "WALL" else _half(spec)), rows, thick, None)
    elif form in ("WALL_DOOR", "WALL_WINDOW"):
        door = form == "WALL_DOOR"
        width = o.door_width if door else o.window_width
        bottom, top = (0.0, o.door_height) if door else (o.sill, o.sill + o.window_height)
        frame = profiles["frame_profile"]
        _check_frame(frame, spec, width, top - bottom, door=door)
        a = (length - width) / 2.0
        b = a + width
        _box(shell, (0.0, a, b, length), rows, thick, (1, 2, rows.index(round(bottom, 9)), rows.index(round(top, 9))))
        add_grid(trims, _frame(frame, a, b, bottom, top, door=door), layout, uv_scale, 0.0)
    elif form == "CORNER_OUT":
        outline = ((0.0, 0.0), (thick, 0.0), (length, 0.0), (length, thick), (thick, thick), (thick, length),
                   (0.0, length), (0.0, thick))
        _prism(shell, outline, rows, ((0, 1, 4, 7), (1, 2, 3, 4), (7, 4, 5, 6)))
    elif form == "CORNER_IN":
        _prism(shell, ((0.0, 0.0), (thick, 0.0), (thick, thick), (0.0, thick)), rows, ((0, 1, 2, 3),))
    elif form in ("FLOOR", "CEILING"):
        _prism(shell, ((0.0, 0.0), (length, 0.0), (length, length), (0.0, length)), (0.0, thick), ((0, 1, 2, 3),))
    elif form == "PILLAR":
        side = spec.snap
        _prism(shell, ((0.0, 0.0), (side, 0.0), (side, side), (0.0, side)), (0.0, height), ((0, 1, 2, 3),))
    elif form == "STAIR":
        _stair(body, spec, label)
    else:
        key = "trim_profile" if form == "TRIM" else "edge_profile"
        add_grid(trims, _strip(_strip_profile(profiles[key], key, spec), length), layout, uv_scale, 0.0)


def _sheet(spec: KitSpec) -> TrimSheet:
    return TrimSheet("kit", spec.texture_size, list(spec.trim_rows))


def _join_trims(body: bmesh.types.BMesh, trims: bmesh.types.BMesh, spec: KitSpec, label: str) -> None:
    """Add the trims to ``body``, laid onto the spec's trim rows if it has any, and mark them in ``TRIM_ATTRIBUTE``."""
    layer = body.faces.layers.int.get(TRIM_ATTRIBUTE) or body.faces.layers.int.new(TRIM_ATTRIBUTE)
    if not trims.faces:
        return
    _ = bmesh.ops.recalc_face_normals(trims, faces=list(trims.faces))
    mesh = bpy.data.meshes.new(f"{label}_trims")
    try:
        trims.to_mesh(mesh)
        if spec.trim_rows:
            holder = bpy.data.objects.new(mesh.name, mesh)  # trim_align reads an object; this one is in no scene
            try:
                _ = trim_align(holder, _sheet(spec), px_per_m=spec.texel_density, uv_map=UV_MAP)
            finally:
                bpy.data.objects.remove(holder)
        for face in body.faces:
            face.tag = True
        body.from_mesh(mesh)  # appends
    finally:
        bpy.data.meshes.remove(mesh)
    for face in body.faces:
        if not face.tag:
            face[layer] = 1
        face.tag = False


def _finish(body: bmesh.types.BMesh, *, label: str, record: str) -> bpy.types.Object:
    mesh = bpy.data.meshes.new(label)
    try:
        body.to_mesh(mesh)
        mesh.update()
        obj = bpy.data.objects.new(label, mesh)
    except BaseException:
        bpy.data.meshes.remove(mesh)
        raise
    try:
        bpy.context.collection.objects.link(obj)  # refused when the active collection is linked from a library
        obj[RECORD] = record
    except BaseException:
        bpy.data.objects.remove(obj)
        bpy.data.meshes.remove(mesh)
        raise
    return obj


#: Each kind's part (``agent.parts``) for its body; walls and corners are ``wall``.
_BODY_PARTS = {"FLOOR": "floor", "STAIR": "floor", "CEILING": "panel", "PILLAR": "pillar"}


def _stamp_parts(obj: bpy.types.Object, form: str, part: str | None) -> None:
    """Every face in a part: ``part`` when given, else by role (body, frame or trim)."""
    if part is not None:
        _ = stamp(obj, part)
        return
    mesh = cast(bpy.types.Mesh, obj.data)
    marked = np.zeros(len(mesh.polygons), dtype=np.int32)
    found = next((a for a in mesh.attributes if a.name == TRIM_ATTRIBUTE), None)
    if isinstance(found, bpy.types.IntAttribute):
        found.data.foreach_get("value", marked)
    body = _BODY_PARTS.get(form, "wall")
    strip = "frame" if form in ("WALL_DOOR", "WALL_WINDOW") else "trim"
    _ = assign(obj, [strip if mark else body for mark in marked.tolist()])


def piece(kind: str, spec: KitSpec | Mapping[str, Any] = DEFAULT_SPEC, *, style: Mapping[str, Any] | None = None,
          name: str | None = None, part: str | None = None) -> bpy.types.Object:
    """
    Make one kit piece: a mesh object in the active collection, its origin at its pivot (its least
    x, y and z), its kind, spec and style in ``obj["agent_kit"]`` (JSON).

    Walls are boxes whose faces are a grid through every opening's edges, an opening's cells left
    out, with vertices up their ends at the heights every wall shares; a WALL_DOOR's or
    WALL_WINDOW's frame sweeps ``style["frame_profile"]`` round the opening, inside it and inside
    the wall's thickness. The other kinds are listed with ``KINDS``. Faces are flat-shaded, UVs
    world-aligned at the spec's texel density (``UVMap``), trims marked in ``agent_kit_trim``
    and laid onto ``spec.trim_rows`` when it has any. Parts (``agent.parts``) by face role:
    ``wall`` (walls and corners), ``floor`` (floors and stairs), ``panel`` (ceilings) or
    ``pillar`` for the body; ``frame`` for a door's or window's frame, ``trim`` for TRIM and
    ROOF_EDGE strips.

    :param kind: One of ``KINDS``.
    :param spec: The kit's ``KitSpec`` (or a dict of its fields).
    :param style: Profiles, each a closed outline of 2D points in metres:
        ``frame_profile`` (default ``STEP_PROFILE``): x reaching into the opening from its edge, y
        deep into the wall from its outer face (0 to the thickness);
        ``trim_profile`` (default ``STEP_PROFILE``): TRIM's, x out along +Y and y up;
        ``edge_profile`` (default a coping ``thickness`` wide, 0.1 m tall at the outer face and
        0.15 m at the inner): ROOF_EDGE's, likewise. A trim or edge profile is moved so its least
        coordinates are 0, and may be at most a snap each way.
    :param name: The object's name (default ``Kit_<kind>``); Blender adds ``.001`` if it is taken.
    :param part: One part (``agent.parts``) for every face instead of the parts by role.
    :return: The new object.
    :raises TypeError: For arguments of the wrong type.
    :raises ValueError: For an unknown kind or style key, a profile enclosing no area, a frame
        outside the wall or closing its opening, a trim over a snap, or a bad spec.
    """
    form = cast(str, choice(kind, "kind", KINDS))
    kit_spec = _spec(spec)
    profiles = _profiles(style, kit_spec)
    label = name_arg(f"Kit_{form}" if name is None else name)
    own_part = None if part is None else check_name(part)
    body, trims = bmesh.new(), bmesh.new()
    try:
        _shape(form, kit_spec, profiles, body, trims, label)
        _ = bmesh.ops.recalc_face_normals(body, faces=list(body.faces))
        world_aligned(body, kit_spec.texel_density / kit_spec.texture_size)
        _join_trims(body, trims, kit_spec, label)
        for face in body.faces:
            face.smooth = False
        record = json.dumps({"kind": form, "spec": asdict(kit_spec),
                             "style": {key: value.tolist() for key, value in profiles.items()}})
        obj = _finish(body, label=label, record=record)
        try:
            _stamp_parts(obj, form, own_part)
        except BaseException:
            mesh = obj.data
            bpy.data.objects.remove(obj)
            if isinstance(mesh, bpy.types.Mesh):
                bpy.data.meshes.remove(mesh)
            raise
        return obj
    finally:
        body.free()
        trims.free()


# -- Checks ------------------------------------------------------------------------------------


def _mesh(obj: object, arg: str) -> bpy.types.Mesh:
    if not isinstance(obj, bpy.types.Object) or obj.type != 'MESH':
        shown_name = obj.name if isinstance(obj, bpy.types.ID) else shown(obj)
        raise TypeError(f"{arg}: {shown_name!s} is not a mesh object")
    return cast(bpy.types.Mesh, obj.data)


def _co(mesh: bpy.types.Mesh) -> Floats:
    co = np.zeros(len(mesh.vertices) * 3)
    mesh.vertices.foreach_get("co", co)
    return co.reshape(-1, 3)


def _rounded(points_2d: Floats) -> tuple[tuple[float, float], ...]:
    flat = np.round(points_2d, 4) + 0.0  # 0.1 mm; + 0.0 turns -0.0 into 0.0
    return tuple(sorted((float(a), float(b)) for a, b in flat))


def edge_signature(obj: bpy.types.Object, side: str) -> tuple[tuple[float, float], ...]:
    """
    The vertices of ``obj`` on one of its connection planes, its least or greatest x or z (in its
    own space, lengths in world units by its scale), each given in the plane's own coordinates
    from the piece's least corner ((y, z) on an X plane, (x, y) on a Z plane), rounded to 0.1 mm,
    sorted. Two pieces whose signatures on facing sides are equal meet vertex to vertex.

    :param side: One of ``SIDES``: ``-X``, ``+X``, ``-Z``, ``+Z``.
    :raises TypeError: For an object that is not a mesh.
    :raises ValueError: For an unknown side.
    """
    which = cast(str, choice(side, "side", SIDES))
    co = _co(_mesh(obj, "obj"))
    if not len(co):
        return ()
    co = co * np.linalg.norm(world_matrix(obj)[:3, :3], axis=0)
    axis = 0 if which[1] == "X" else 2
    low, high = co.min(axis=0), co.max(axis=0)
    plane = low[axis] if which[0] == "-" else high[axis]
    others = [1, 2] if axis == 0 else [0, 1]
    on = np.abs(co[:, axis] - plane) <= _TOLERANCE
    return _rounded(co[on][:, others] - low[others])


def _wall_signature(spec: KitSpec) -> tuple[tuple[float, float], ...]:
    """A WALL's signature on either end: its outer and inner face at every row."""
    return _rounded(np.array([(y, z) for y in (0.0, spec.thickness) for z in _wall_rows(spec)], dtype=np.float64))


def _kind(obj: bpy.types.Object) -> str | None:
    record = obj.get(RECORD)
    if not isinstance(record, str):
        return None
    try:
        kind = cast(object, json.loads(record).get("kind"))
    except (ValueError, AttributeError):
        return None
    return kind if isinstance(kind, str) else None


def _trim_mask(mesh: bpy.types.Mesh) -> npt.NDArray[np.bool_]:
    found = next((attribute for attribute in mesh.attributes if attribute.name == TRIM_ATTRIBUTE), None)
    if not isinstance(found, bpy.types.IntAttribute) or found.domain != 'FACE':
        return np.zeros(len(mesh.polygons), dtype=bool)
    values = np.zeros(len(found.data), dtype=np.int32)
    found.data.foreach_get("value", values)
    return values != 0


def _volume(mesh: bpy.types.Mesh) -> float:
    """The signed volume of a closed mesh in its own space: negative when its faces look inward."""
    mesh.calc_loop_triangles()
    tris = np.zeros(len(mesh.loop_triangles) * 3, dtype=np.int32)
    mesh.loop_triangles.foreach_get("vertices", tris)
    corners = _co(mesh)[tris.reshape(-1, 3)]
    return float(np.einsum("ij,ij->i", corners[:, 0], np.cross(corners[:, 1], corners[:, 2])).sum()) / 6.0


def _issues(obj: bpy.types.Object, spec: KitSpec) -> list[dict[str, Any]]:
    mesh = _mesh(obj, "pieces")
    found: list[dict[str, Any]] = []

    def add(code: str, detail: str) -> None:
        found.append({"object": obj.name, "code": code, "detail": detail})

    co = _co(mesh)
    if not len(co):
        add("NON_MANIFOLD", "the mesh is empty")
        return found
    matrix = world_matrix(obj)
    world = co @ matrix[:3, :3].T + matrix[:3, 3]
    low, high = world.min(axis=0), world.max(axis=0)
    snap = spec.snap
    for axis, label in enumerate("xyz"):
        a, b = float(low[axis]), float(high[axis])
        if _on_grid(b - a, snap):
            fits = _on_grid(a, snap) and _on_grid(b, snap)
        else:  # a side thinner than a snap has one face on the grid
            fits = b - a < snap and (_on_grid(a, snap) or _on_grid(b, snap))
        if not fits:
            add("OFF_GRID_BOUNDS", f"{label} runs from {a:.4f} to {b:.4f} m, off the {snap:g} m grid")
    origin = matrix[:3, 3]
    if not all(_on_grid(float(c), snap) for c in origin):
        add("OFF_GRID_BOUNDS", f"its origin, at ({', '.join(f'{float(c):.4f}' for c in origin)}), is off the "
                               f"{snap:g} m grid")
    offset = co.min(axis=0) * np.linalg.norm(matrix[:3, :3], axis=0)
    if float(np.abs(offset).max()) > _TOLERANCE:
        add("PIVOT", f"its origin is ({', '.join(f'{-float(c):.4f}' for c in offset)}) m from its least corner, "
                     "the pivot")
    if _kind(obj) in _WALLS:
        expected = _wall_signature(spec)
        for side in ("-X", "+X"):
            got = edge_signature(obj, side)
            if got != expected:
                extra = sorted(set(got) - set(expected))[:3]
                missing = sorted(set(expected) - set(got))[:3]
                add("EDGE_MISMATCH", f"{side}: {len(got)} vertices where a WALL has {len(expected)} (extra (y, z) "
                                     f"{extra}, missing {missing})")
    health = report(obj, evaluated=False, check_uv=False, self_intersections=False)
    counts = {key: int(health[key]) for key in ("boundary_edges", "non_manifold_edges", "wire_edges",
                                                "inconsistent_winding_edges")}
    if any(counts.values()):
        add("NON_MANIFOLD", ", ".join(f"{value} {key.replace('_', ' ')}" for key, value in counts.items() if value))
    else:
        volume = _volume(mesh)
        if volume < 0.0:
            add("INSIDE_OUT", f"its faces look inward: a closed mesh of signed volume {volume:.4g} m^3 (its own units)")
    if not mesh.uv_layers:
        add("TEXEL_DENSITY", "it has no UV map")
        return found
    trims = _trim_mask(mesh)
    target = spec.texel_density
    found_islands = islands(obj)
    off: list[tuple[int, float]] = []
    astray: list[tuple[int, float, float]] = []
    for island in found_islands:
        if spec.trim_rows and bool(trims[island.faces].all()):
            _u0, v0, _u1, v1 = island.bbox
            if not any(row.v0 - _UV_TOLERANCE <= v0 and v1 <= row.v1 + _UV_TOLERANCE for row in spec.trim_rows):
                astray.append((island.index, v0, v1))
            continue
        if island.uv_area <= 0.0 or island.area_3d <= 0.0:
            continue
        density = math.sqrt(island.uv_area / island.area_3d) * spec.texture_size
        if abs(density / target - 1.0) > _DENSITY:
            off.append((island.index, density))
    if off:
        index, density = max(off, key=lambda entry: abs(entry[1] / target - 1.0))
        add("TEXEL_DENSITY", f"{len(off)} of {len(found_islands)} UV islands are over {_DENSITY:.0%} off "
                             f"{target:g} px/m (island {index}: {density:.0f})")
    if astray:
        index, v0, v1 = astray[0]
        add("UV_OUT_OF_TRIM", f"{len(astray)} trim island(s) leave the trim sheet's rows (island {index}: v from "
                              f"{v0:.4f} to {v1:.4f})")
    return found


def _objects(pieces: object) -> list[bpy.types.Object]:
    given = cast(Mapping[object, object], pieces).values() if isinstance(pieces, Mapping) else pieces
    if isinstance(given, str | bytes | bpy.types.ID) or not isinstance(given, Iterable):
        raise TypeError(f"pieces must be a list (or dict) of mesh objects, not {shown(pieces)}")
    found = list(cast(Iterable[object], given))
    for obj in found:
        _ = _mesh(obj, "pieces")
    return cast(list[bpy.types.Object], found)


@returns("passed", "issues", nested={"issues": ("object", "code", "detail")})
def check(pieces: Iterable[bpy.types.Object] | Mapping[str, bpy.types.Object],
          spec: KitSpec | Mapping[str, Any]) -> dict[str, Any]:
    """
    Check kit pieces against ``spec`` where they stand: world space, so rotated, scaled and
    parented pieces count as placed.

    Issue codes:

    - ``OFF_GRID_BOUNDS``: a world bound is not a multiple of ``snap`` (a side thinner than a
      snap needs one face on the grid), or the origin is off the grid.
    - ``PIVOT``: the origin is not at the piece's least corner (in its own space).
    - ``EDGE_MISMATCH``: a wall's (a WALL* kind's, by ``obj["agent_kit"]``) -X or +X
      ``edge_signature`` differs from a WALL's of the spec.
    - ``TEXEL_DENSITY``: UV islands over 10 % off ``texel_density``, or no UV map; with
      ``trim_rows``, trims are left to the next code.
    - ``NON_MANIFOLD``: boundary, non-manifold, wire or inconsistently wound edges, or no mesh.
    - ``INSIDE_OUT``: a closed piece (no NON_MANIFOLD) whose faces all look inward: its signed
      volume, in its own space, is negative.
    - ``UV_OUT_OF_TRIM``: with ``trim_rows``, a trim island (``agent_kit_trim``) not within one row.

    :param pieces: Mesh objects, or a dict whose values are.
    :param spec: The kit's ``KitSpec`` (or a dict of its fields).
    :return: ``{"passed", "issues": [{"object", "code", "detail"}]}``: passed when there are none.
    :raises TypeError: For a piece that is not a mesh object, or a bad spec.
    """
    kit_spec = _spec(spec)
    issues = [issue for obj in _objects(pieces) for issue in _issues(obj, kit_spec)]
    return {"passed": not issues, "issues": issues}


# -- Assembly ----------------------------------------------------------------------------------


def _cell(key: object) -> tuple[int, int, int]:
    """A layout's cell: (ix, iy, iz), or a string such as ``"1,0,0"`` (a JSON object's key)."""
    if isinstance(key, str):
        parts = [part.strip() for part in key.strip().strip("()[]").split(",")]
        if len(parts) != 3 or not all(_WHOLE.fullmatch(part) for part in parts):
            raise ValueError(f"layout: a cell is three whole numbers, such as '1,0,0', not {key!r}")
        for axis, part in zip("xyz", parts, strict=True):
            if len(part.lstrip("+-")) > 10:  # past MOST_INT; Python's int() refuses over 4300 digits
                raise ValueError(f"layout cell i{axis} must be within {MOST_INT} of 0, not a number of "
                                 f"{len(part.lstrip('+-'))} digits")
        values: list[object] = [int(part) for part in parts]
    elif isinstance(key, Sequence) and not isinstance(key, bytes):
        values = list(key)
        if len(values) != 3:
            raise ValueError(f"layout: a cell is (ix, iy, iz), not {len(values)} values")
    else:
        raise TypeError(f"layout: a cell is (ix, iy, iz), not {shown(key)}")
    ix, iy, iz = (whole(value, f"layout cell i{axis}", low=-MOST_INT) for axis, value in zip("xyz", values, strict=True))
    return ix, iy, iz


def _placements(layout: object, pieces: Mapping[str, object]) -> list[tuple[tuple[int, int, int], str, int]]:
    if not isinstance(layout, Mapping):
        raise TypeError(f"layout must be a dict of cell -> (kind, quarter turns), not {shown(layout)}")
    entries = cast(Mapping[object, object], layout)
    if not entries:
        raise ValueError("layout is empty")
    if len(entries) > _MOST_PLACEMENTS:
        raise ValueError(f"layout has {len(entries)} cells, over the {_MOST_PLACEMENTS} one assembly places")
    placed: dict[tuple[int, int, int], tuple[str, int]] = {}
    for key, value in entries.items():
        cell = _cell(key)
        if cell in placed:
            raise ValueError(f"layout: cell {cell} is given twice")
        if isinstance(value, str | bytes) or not isinstance(value, Sequence) or len(value) != 2:
            raise TypeError(f"layout[{key!r}] must be (kind, quarter turns), not {shown(value)}")
        kind, turns = value
        if not isinstance(kind, str) or kind not in pieces:
            names = [str(name) for name in pieces]
            raise ValueError(f"layout[{key!r}]: no piece for kind {kind!r}{suggest(str(kind), names)}; pieces: "
                             f"{', '.join(names)}")
        placed[cell] = (kind, whole(turns, f"layout[{key!r}] quarter turns", low=-MOST_INT) % 4)
    return sorted((cell, kind, turns) for cell, (kind, turns) in placed.items())


def _cell_matrix(cell: tuple[int, int, int], turns: int, spec: KitSpec) -> Matrix:
    """A piece's pivot to the cell's corner, the piece turned about the cell's centre by quarter turns."""
    c, s = _QUARTERS[turns]
    half = spec.length / 2.0
    x = cell[0] * spec.length + half - (c - s) * half
    y = cell[1] * spec.length + half - (s + c) * half
    return Matrix(((c, -s, 0.0, x), (s, c, 0.0, y), (0.0, 0.0, 1.0, cell[2] * spec.height), (0.0, 0.0, 0.0, 1.0)))


def _prototype(obj: bpy.types.Object, created: list[bpy.types.ID]) -> bpy.types.Collection:
    """The collection holding only ``obj`` that assemblies instance: an earlier one, or a new one in no scene."""
    for collection in bpy.data.collections:
        if collection.get(_PROTOTYPE) and len(collection.objects) == 1 and collection.objects[0] == obj:
            return collection
    collection = bpy.data.collections.new(f"{obj.name}_kit")
    created.append(collection)
    collection[_PROTOTYPE] = True
    collection.objects.link(obj)
    return collection


def assemble(layout: Mapping[tuple[int, int, int], tuple[str, int]], pieces: Mapping[str, bpy.types.Object], *,
             spec: KitSpec | Mapping[str, Any] = DEFAULT_SPEC, name: str = "Kit") -> bpy.types.Collection:
    """
    Place pieces on the grid: each cell (ix, iy, iz) gets a collection instance of its kind's
    piece, its pivot at the cell's corner (ix * length, iy * length, iz * height) and the piece
    turned about the cell's centre by its quarter turns (counter-clockwise from above), so it stays
    in the cell: a WALL at turn 0 stands on the cell's -Y edge, at 1 on its +X edge, at 2 on +Y and
    at 3 on -X, its outer face out. A piece is placed as it is in its own space times its object's
    scale (lengths in world units, as ``check`` reads them), whatever its location and rotation. Each piece's collection (``<piece>_kit``, in no scene) is made once and
    shared by later assemblies. The cells are collection instances: ``dressing.place`` sees them
    as obstacles, but ``dressing.candidates`` and ``decals.scatter`` read mesh objects only, so make
    the instances real (``bpy.ops.object.duplicates_make_real``) to dress them or put decals on them.

    :param layout: Cell (ix, iy, iz) -> (kind, quarter turns). A cell may also be a string such as
        ``"1,0,0"`` (JSON object keys are strings).
    :param pieces: Kind -> the object to place for it (usually ``piece(kind, spec)``).
    :param spec: The kit's ``KitSpec`` (or a dict of its fields): its cell size.
    :param name: The new collection's name; Blender adds ``.001`` if it is taken.
    :return: A new collection, in the active collection, holding one empty per cell, named
        ``<name>_<kind>_<ix>_<iy>_<iz>``, with ``CELL``: [ix, iy, iz, quarter turns].
    :raises TypeError: For arguments of the wrong type.
    :raises ValueError: For an empty layout, a bad or repeated cell, a kind without a piece, or a
        piece whose transform cannot be undone (a zero scale).
    """
    kit_spec = _spec(spec)
    label = name_arg(name)
    if not isinstance(cast(object, pieces), Mapping):  # MCP callers send any JSON type
        raise TypeError(f"pieces must be a dict of kind -> object, not {shown(pieces)}")
    placements = _placements(layout, cast(Mapping[str, object], pieces))
    bpy.context.view_layer.update()  # a piece's world matrix may lag a move made this script
    undo: dict[str, Matrix] = {}
    for kind in {kind for _cell_, kind, _turns in placements}:
        obj = cast(object, pieces[kind])
        if not isinstance(obj, bpy.types.Object):
            raise TypeError(f"pieces[{kind!r}] must be an object, not {shown(obj)}")
        matrix = obj.matrix_world
        try:  # undo the piece's transform but its scale
            undo[kind] = Matrix.Diagonal((*matrix.to_scale(), 1.0)) @ matrix.inverted()
        except ValueError:
            raise ValueError(f"pieces[{kind!r}]: {obj.name!r} has a zero scale; its transform cannot be undone") from None
    created: list[bpy.types.ID] = []
    try:
        collection = bpy.data.collections.new(label)
        created.append(collection)
        bpy.context.collection.children.link(collection)
        prototypes = {kind: _prototype(pieces[kind], created) for kind in undo}
        for cell, kind, turns in placements:
            empty = bpy.data.objects.new(f"{label}_{kind}_{cell[0]}_{cell[1]}_{cell[2]}", None)
            created.append(empty)
            empty.instance_type = 'COLLECTION'
            empty.instance_collection = prototypes[kind]
            empty.empty_display_size = kit_spec.snap
            collection.objects.link(empty)
            empty.matrix_world = _cell_matrix(cell, turns, kit_spec) @ undo[kind]
            empty[CELL] = [*cell, turns]
    except BaseException:
        for data in reversed(created):
            if isinstance(data, bpy.types.Object):
                bpy.data.objects.remove(data)
            elif isinstance(data, bpy.types.Collection):
                bpy.data.collections.remove(data)
        raise
    return collection
