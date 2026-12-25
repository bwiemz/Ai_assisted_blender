# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# The stubs give foreach_get/foreach_set an ndarray of unknown dtype:
# pyright: reportUnknownMemberType=false

"""
What is drawn on an anime face: lashes, the crease over each eye, brows, the line of the mouth, and what an open mouth shows.

:func:`lines` lays them on a head as thin strips of its own mesh, in a material slot of their own (an overlay's,
``agent.toon.OVERLAY_KEY``: flat colour, drawn over hair, left alone by ``agent.toon.setup``). They take the bones' weights
and the shape keys of the skin they lie on, so the lashes close with the eyes and the brows frown with the face, in
Blender and in an engine alike. :func:`mouth` puts the inside of the mouth behind the lips in the same way: dark red, with
teeth and a tongue, flat as they are drawn. :func:`follow` moves all of it along in shape keys made since, and
:func:`erase` takes either off again. The head needs
``agent_landmarks`` and open eyes and mouth, as ``agent.hero.anime.head`` and ``agent.retopo.anime_head`` have them; add face
shapes before or after.
"""

from __future__ import annotations

__all__ = ("erase", "follow", "lines", "mouth")

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, cast

import bmesh
import bpy
import numpy as np
import numpy.typing as npt

from .._hung import ROOTS, SHARES, slot_of
from .._hung import follow as hung_follow
from .._images import keep
from .._numbers import number, shown
from .._result import returns
from ..expressions import (
    OVERLAY_UV,
    _key_shifts,  # pyright: ignore[reportPrivateUsage]  (the pieces added to a head follow its keys as an overlay's do)
    _overlay_material,  # pyright: ignore[reportPrivateUsage]
    _Surface,  # pyright: ignore[reportPrivateUsage]
)
from ..toon import DRAW_OVER_KEY, OVERLAY_KEY, settings_of
from ..toon import setup as _toon_setup
from ._skull import curve
from .base import (
    _landmarks_of,  # pyright: ignore[reportPrivateUsage]  (the hero modules' one landmark reader)
    _mesh_object,  # pyright: ignore[reportPrivateUsage]  (the hero modules' one mesh-object check)
    topology_hash,
)

Floats = npt.NDArray[np.float64]
Ints = npt.NDArray[np.int64]

_KIND, _MOUTH = "LINES", "MOUTH"  # what the overlays are
_OUTLINE = "OutlineNormal"  # ``agent.toon``'s usual ``outline_attribute``
_ROWS = ("mouth", "crease", "brow", "lash")  # the picture's rows of colour, from the bottom
_MOUTH_ROWS = ("inside", "tongue", "teeth")
_BEHIND, _TUCKED = 0.0004, 0.0007  # how far behind the lips the mouth's edge lies, and how far past theirs it goes
_DEEP = 0.008  # how far back the mouth goes
_TEETH = (0.13, 0.0012, 0.2)  # how far from the corners they end (a share), how far back they are, their share of the opening
_TONGUE = (0.17, 0.003, 0.36)
_SIZE = 64
_OFF = 0.0005  # how far the strips stand off the skin, for a head of _TALL
_TALL = 0.235
_NEEDS = ("eye_inner_L", "eye_outer_L", "eye_top_L", "eye_bottom_L", "eye_inner_R", "eye_outer_R", "eye_top_R",
          "eye_bottom_R", "brow_mid_L", "brow_mid_R", "mouth_corner_L", "mouth_corner_R", "lip_top", "chin", "crown")


@dataclass
class _Strip:
    """
    A strip of quads: ``points`` (along x across x 3), the place on the skin each hangs on (``roots``), and its colour's row.
    ``held`` are the three vertices and the share in each to hang on, where that is not one place.
    """

    points: Floats
    roots: Floats
    row: str
    held: tuple[Ints, Floats] | None = None


def _colour(value: object, arg: str) -> tuple[float, float, float]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence) or len(cast(Sequence[Any], value)) != 3:
        raise TypeError(f"{arg} must be three numbers (linear RGB), not {shown(value)}")
    red, green, blue = (number(c, arg, low=0.0, high=1.0) for c in cast(Sequence[Any], value))
    return red, green, blue


def _picture(name: str, rows: Sequence[str], colours: dict[str, tuple[float, float, float]],
             tint: tuple[float, float, float] | None = None) -> bpy.types.Image:
    """A row of flat colour for each kind of piece; the lashes' turns to ``tint`` towards both ends."""
    pixels = np.ones((_SIZE, _SIZE, 4), dtype=np.float32)
    row_of = np.arange(_SIZE) * len(rows) // _SIZE
    for k, row in enumerate(rows):
        pixels[row_of == k, :, :3] = colours[row]
    if tint is not None:
        along = (np.arange(_SIZE) + 0.5) / _SIZE
        share = np.clip(1.0 - np.minimum(along, 1.0 - along) / 0.22, 0.0, 1.0)[:, None] ** 1.5
        pixels[row_of == rows.index("lash"), :, :3] = np.array(colours["lash"]) * (1.0 - share) + np.array(tint) * share
    image = bpy.data.images.new(name, _SIZE, _SIZE, alpha=True, float_buffer=True)
    image.pixels.foreach_set(cast(Sequence[float], cast(object, pixels.ravel())))
    return keep(image)


def _rims(obj: bpy.types.Object, co: Floats, overlays: set[int]) -> dict[str, Floats]:
    """
    The front edge of each eye's lids and of the mouth's lips, in order round it (closed). Lids that go back from their
    front edge to the open one (``agent.hero.anime``'s) are followed at the front.
    """
    mesh = cast(bpy.types.Mesh, obj.data)
    rims: dict[str, Floats] = {}
    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        bm.verts.ensure_lookup_table()
        deform = bm.verts.layers.deform.active
        for name, group_name in (("eye_L", "eye_ring_L"), ("eye_R", "eye_ring_R"), ("mouth", "mouth_ring")):
            group = obj.vertex_groups.get(group_name)
            if group is None or deform is None:
                raise ValueError(f"obj: {obj.name!r} has no vertex group {group_name!r}, as an anime head has")
            open_edges = [e for e in bm.edges if e.is_boundary and e.link_faces[0].material_index not in overlays
                          and all(v[deform].get(group.index, 0.0) > 0.99 for v in e.verts)]
            beside: dict[bmesh.types.BMVert, list[bmesh.types.BMVert]] = {}
            for edge in open_edges:
                a, b = edge.verts
                beside.setdefault(a, []).append(b)
                beside.setdefault(b, []).append(a)
            if len(open_edges) < 6 or any(len(two) != 2 for two in beside.values()):
                raise ValueError(f"obj: {obj.name!r} has no open {name.replace('_', ' ')} to draw round")
            start = min(beside, key=lambda v: v.index)
            loop, before = [start], start
            here = beside[start][0]
            while here != start:
                loop.append(here)
                before, here = here, next(v for v in beside[here] if v != before)
            points: list[Floats] = []
            for vert in loop:
                at = co[vert.index]
                inward = [co[e.other_vert(vert).index] for e in vert.link_edges if not e.is_boundary]
                back = [p for p in inward if float(at[1] - p[1]) > 0.9 * math.dist(p, at)]
                points.append(back[0] if len(back) == 1 else at)
            rims[name] = np.array(points)
    finally:
        bm.free()
    return rims


def _halves(rim: Floats, first: Floats, last: Floats) -> tuple[Floats, Floats]:
    """The upper and the lower part of a closed rim, each from the corner nearest ``first`` to that nearest ``last``."""
    a = int(np.argmin(np.linalg.norm(rim - first, axis=1)))
    b = int(np.argmin(np.linalg.norm(rim - last, axis=1)))
    turned = np.roll(rim, -a, axis=0)
    split = (b - a) % len(rim)
    one = turned[:split + 1]
    other = np.vstack((turned[split:], turned[:1]))[::-1]
    return (one, other) if float(one[:, 2].mean()) > float(other[:, 2].mean()) else (other, one)


def _along(line: Floats, shares: Floats) -> Floats:
    """Points at ``shares`` (0 to 1) of a line's length, smoothly between its own."""
    gaps = np.linalg.norm(np.diff(line, axis=0), axis=1)
    kept = np.concatenate(([True], gaps > 1e-9))
    line = line[kept]
    at = np.concatenate(([0.0], np.cumsum(gaps[gaps > 1e-9])))
    at /= at[-1]
    return np.stack([curve(shares, at.tolist(), line[:, axis].tolist()) for axis in range(3)], axis=1)


def _eye_strips(rim: Floats, inner: Floats, outer: Floats, brow: Floats, unit: float, lash: float, brow_size: float,
                tilt: float) -> list[_Strip]:
    """The left eye's lines, flat, before they are laid on the skin."""
    upper, lower = _halves(rim, inner, outer)
    middle = rim.mean(axis=0)
    strips: list[_Strip] = []

    def away(points: Floats) -> Floats:
        """Straight out from the eye, seen from the front."""
        way = points - middle
        way[:, 1] = 0.0
        # Out of an ellipse, not out of its middle: up along most of the lid.
        way[:, 0] *= 0.55
        return np.asarray(way / np.linalg.norm(way, axis=1, keepdims=True), dtype=np.float64)

    # The upper lashes: a band on the lid's edge, thickest towards its outer end, that runs out in a wing. It hangs a little
    # over the opening, and so over the hair's breadth closed lids stay apart.
    shares = np.linspace(0.0, 1.0, 21)
    roots = _along(upper, shares)
    out = away(roots)
    wide = lash * unit * curve(shares, (0.0, 0.12, 0.45, 0.78, 1.0), (0.0003, 0.0011, 0.0024, 0.0036, 0.0030))
    under = lash * unit * curve(shares, (0.0, 0.12, 0.35, 1.0), (0.0002, 0.0012, 0.0018, 0.0014))
    band = np.stack((roots - under[:, None] * out, roots + 0.5 * wide[:, None] * out, roots + wide[:, None] * out), axis=1)
    hung = np.repeat(roots[:, None], 3, axis=1)
    steps = np.array((0.35, 0.7, 1.0))[:, None]
    end, way = roots[-1], np.array((0.92, 0.0, 0.40)) / math.hypot(0.92, 0.40)
    across = np.array((-way[2], 0.0, way[0]))
    tip = 0.0075 * lash * unit
    wing_middle = end + 0.0012 * unit * across + steps * tip * way + np.array((0.0, 0.0, 0.0012 * unit)) * steps ** 2
    half = (0.5 * wide[-1] * np.array((0.72, 0.36, 0.03)))[:, None]
    wing = np.stack((wing_middle - half * across, wing_middle, wing_middle + half * across), axis=1)
    strips.append(_Strip(np.concatenate((band, wing)), np.concatenate((hung, np.tile(end, (3, 3, 1)))), "lash"))
    # Two locks of lash that stand off the band before the wing.
    for share, long, rise in ((0.70, 0.0042, 0.95), (0.86, 0.0050, 0.70)):
        root = _along(upper, np.array([share]))[0]
        base = root + 0.6 * float(np.interp(share, shares, wide)) * away(root[None])[0]
        way = np.array((math.cos(rise), 0.0, math.sin(rise)))
        across = np.array((-way[2], 0.0, way[0]))
        steps = np.array((0.0, 0.5, 1.0))[:, None]
        middle_line = base + steps * long * lash * unit * way
        half = 0.0012 * lash * unit * np.array((1.0, 0.62, 0.04))[:, None]
        points = np.stack((middle_line - half * across, middle_line + half * across), axis=1)
        strips.append(_Strip(points, np.tile(root, (3, 2, 1)), "lash"))
    # The lower lashes: a hair line from the outer corner, gone before the inner one.
    shares = np.linspace(0.36, 1.0, 13)
    roots = _along(lower, shares)
    out = away(roots)
    wide = lash * unit * curve(shares, (0.36, 0.7, 0.93, 1.0), (0.00004, 0.0005, 0.0009, 0.0007))
    strips.append(_Strip(np.stack((roots, roots + wide[:, None] * out), axis=1), np.repeat(roots[:, None], 2, axis=1),
                         "lash"))
    # The crease of the lid.
    shares = np.linspace(0.20, 0.92, 15)
    roots = _along(upper, shares)
    out = away(roots)
    high = unit * curve(shares, (0.20, 0.55, 0.92), (0.0040, 0.0066, 0.0070))
    half = 0.5 * unit * curve(shares, (0.20, 0.45, 0.75, 0.92), (0.00004, 0.0006, 0.0006, 0.00004))
    centre = roots + high[:, None] * out
    strips.append(_Strip(np.stack((centre - half[:, None] * out, centre + half[:, None] * out), axis=1),
                         np.repeat(centre[:, None], 2, axis=1), "crease"))
    # The brow: an arch over the eye, round at its inner end and drawn out to a point.
    if brow_size > 0.0:
        shares = np.linspace(0.0, 1.0, 15)
        long = 0.0365 * unit
        x = brow[0] + (shares - 0.47) * long
        z = brow[2] + unit * (curve(shares, (0.0, 0.62, 1.0), (-0.0020, 0.0016, -0.0030)) + 0.0050 * tilt * (shares - 0.5))
        half = 0.5 * brow_size * unit * curve(shares, (0.0, 0.05, 0.25, 0.65, 1.0), (0.0016, 0.0034, 0.0040, 0.0030, 0.0001))
        centre = np.stack((x, np.full(len(x), brow[1]), z), axis=1)
        slope = np.gradient(z, x)
        across = np.stack((-slope, 0.0 * slope, np.ones(len(x))), axis=1) / np.hypot(slope, 1.0)[:, None]
        points = np.stack((centre - half[:, None] * across, centre, centre + half[:, None] * across), axis=1)
        # Hung by its middle line: the skin stretches there as the lids close, and a drawn brow must not swell.
        strips.append(_Strip(points, np.repeat(centre[:, None], 3, axis=1), "brow"))
    return strips


def _mouth_strip(rim: Floats, left: Floats, right: Floats, unit: float) -> _Strip:
    """The line of the closed mouth: along the upper lip's edge, a little past the corners."""
    upper, _ = _halves(rim, right, left)
    shares = np.linspace(0.0, 1.0, 13)
    line = _along(upper, shares)
    line = 0.5 * (line + line[::-1] * (-1.0, 1.0, 1.0))
    past = np.array((0.0014, 0.0, 0.0004)) * unit
    points = np.concatenate((line[:1] - past * (1.0, 1.0, -1.0), line, line[-1:] + past))
    roots = np.concatenate((line[:1], line, line[-1:]))
    half = unit * np.array((0.00005, 0.0004, *([0.00042] * 11), 0.0004, 0.00005))[:, None]
    up = np.array((0.0, 0.0, 1.0))
    return _Strip(np.stack((points - 0.4 * half * up, points + 1.4 * half * up), axis=1),
                  np.repeat(roots[:, None], 2, axis=1), "mouth")


def _thinned(line: Floats, count: int) -> Floats:
    """``count`` of a line's points, both ends among them, evenly spread and the same from either end."""
    last = len(line) - 1
    picked = np.floor(np.linspace(0, last, count) + 0.5).astype(np.int64)
    half = count // 2
    picked[count - half:] = last - picked[:half][::-1]
    return line[picked]


def _mouth_inside(rim: Floats, right: Floats, left: Floats, surface: _Surface, unit: float, *, teeth: bool, tongue: bool
                  ) -> list[_Strip]:
    """The hollow behind the lips, the teeth and the tongue: each point behind a place between the lips, and hung on both."""
    upper, lower = _halves(rim, right, left)
    count = min(len(upper), len(lower))  # of the lip with more points some are left out, the same ones on both sides
    upper, lower = _thinned(upper, count), _thinned(lower, count)
    skin = np.unique(surface.verts)
    ends = [skin[np.linalg.norm(surface.co[skin][:, None] - line, axis=2).argmin(axis=0)] for line in (upper, lower)]
    share = np.linspace(0.0, 1.0, len(upper))

    round_off = np.sqrt(np.maximum(1.0 - (2.0 * share - 1.0) ** 2, 0.0))  # 0 at the corners, 1 in the middle

    def strip(row: str, edges: Sequence[tuple[Floats | float, float, Floats | float, Floats | float]], past: float) -> _Strip:
        """
        Between the places ``past`` the corners, a line along the mouth for each of ``edges``: how far it goes with the upper
        lip as the mouth opens (0: with the lower), where it is between them until then, how far back, and how far above that.
        """
        kept = np.flatnonzero((share >= past - 1e-9) & (share <= 1.0 - past + 1e-9))
        points, roots = np.empty((len(kept), len(edges), 3)), np.empty((len(kept), len(edges), 3))
        verts, shares = np.empty((len(kept), len(edges), 3), dtype=np.int64), np.zeros((len(kept), len(edges), 3))
        for j, (up, at, back, above) in enumerate(edges):
            high, deep, over = (np.broadcast_to(np.asarray(value, dtype=np.float64), share.shape)[kept]
                                for value in (up, back, above))
            roots[:, j] = lower[kept]
            points[:, j] = lower[kept] + at * (upper - lower)[kept]
            points[:, j, 1] += unit * deep
            points[:, j, 2] += unit * over
            verts[:, j] = np.stack((ends[0][kept], ends[1][kept], ends[1][kept]), axis=1)
            shares[:, j, 0], shares[:, j, 1] = high, 1.0 - high
        return _Strip(points, roots, row, (verts, shares))

    # A bowl, closed at the corners: there the skin bends back, so its edge lies closer to the lips' and farther behind them.
    edge, tuck = _BEHIND * (3.0 - 2.0 * round_off), _TUCKED * (0.3 + 0.7 * round_off)
    back = edge + (_DEEP - edge) * round_off
    hollow = strip("inside", ((0.0, 0.0, edge, -tuck), (0.1, 0.1, back, -0.5 * tuck), (0.9, 0.9, back, 0.5 * tuck),
                              (1.0, 1.0, edge, tuck)), 0.0)
    for end, way in ((0, -1.0), (-1, 1.0)):  # and past the corners, for who looks in from the side
        hollow.points[end, :, 0] += way * 1.4 * _TUCKED * unit
    made = [hollow]
    # Behind the lips while those are closed: they come in sight as the mouth opens.
    if tongue:
        past, behind, tall = _TONGUE
        across = np.clip((share - 0.5) / (0.5 - past), -1.0, 1.0)
        made.append(strip("tongue", ((0.0, 0.0, behind, -2.0 * _TUCKED),
                                     (tall * np.sqrt(1.0 - across ** 2), 0.0, behind, -0.5 * _TUCKED)), past))
    if teeth:
        past, behind, tall = _TEETH
        made.append(strip("teeth", ((1.0 - tall, 1.0, behind, 0.5 * _TUCKED), (1.0, 1.0, behind, 2.0 * _TUCKED)), past))
    return made


def _mirrored(strip: _Strip) -> _Strip:
    flip = np.array((-1.0, 1.0, 1.0))
    return _Strip(strip.points[:, ::-1] * flip, strip.roots[:, ::-1] * flip, strip.row)


def _laid(strip: _Strip, surface: _Surface, off: float) -> _Strip:
    """The strip on the skin, ``off`` in front of it."""
    points = strip.points.copy()
    for index in np.ndindex(points.shape[:2]):
        point = points[index]
        hit = surface.tree.ray_cast((float(point[0]), float(point[1]) - 0.05, float(point[2])), (0.0, 1.0, 0.0), 0.1)
        if hit[0] is not None and hit[1] is not None and abs(hit[0][1] - point[1]) < 60.0 * off:
            points[index] = np.array(hit[0]) + off * np.array(hit[1])
        else:  # over the opening
            points[(*index, 1)] -= off
    return _Strip(points, strip.roots, strip.row)


def _bone_groups(obj: bpy.types.Object) -> set[int]:
    """The vertex groups of ``obj`` that bones move."""
    names = {bone.name for modifier in obj.modifiers if isinstance(modifier, bpy.types.ArmatureModifier) and modifier.object
             for bone in cast(bpy.types.Armature, modifier.object.data).bones}
    return {group.index for group in obj.vertex_groups if group.name in names}


def follow(obj: bpy.types.Object) -> int:
    """
    Move ``obj``'s drawn lines as the skin under them moves, in every shape key: call it after making keys of your own on a
    head that has its lines already (``agent.hero.sliders.build`` and the face shapes of ``agent.rig`` do it themselves).

    :return: How many points of the lines moved with the skin; 0 for a head without lines.
    :raises TypeError: For an ``obj`` that is not a mesh object.
    :raises ValueError: For one in Edit mode, or whose lines hang on points it no longer has.
    """
    return hung_follow(cast(bpy.types.Mesh, _mesh_object(obj, "obj").data))


def _add(obj: bpy.types.Object, surface: _Surface, strips: list[_Strip], slot: int, rows: Sequence[str] = _ROWS) -> int:
    """The strips as faces of ``obj``'s mesh in ``slot``, moved by its bones and keys as the skin under their roots is."""
    mesh = cast(bpy.types.Mesh, obj.data)
    shifts = _key_shifts(mesh)
    bm = bmesh.new()
    made = 0
    try:
        bm.from_mesh(mesh)
        bm.verts.ensure_lookup_table()
        bm.faces.ensure_lookup_table()
        shapes = [(name, layer) for name, layer in bm.verts.layers.shape.items()]
        deform = bm.verts.layers.deform.active
        bones = _bone_groups(obj)
        vectors = bm.verts.layers.float_vector
        hangs = vectors.get(ROOTS) or vectors.new(ROOTS)
        shares = vectors.get(SHARES) or vectors.new(SHARES)
        skin = list(bm.verts)
        uv = bm.loops.layers.uv.get(OVERLAY_UV) or bm.loops.layers.uv.new(OVERLAY_UV)
        others = [(name, layer) for name, layer in bm.loops.layers.uv.items() if name != OVERLAY_UV and name in surface.uv_maps]
        for strip in strips:
            long, wide = strip.points.shape[:2]
            row = (rows.index(strip.row) + 0.5) / len(rows)
            verts: list[list[bmesh.types.BMVert]] = []
            uvs: list[list[dict[str, Floats]]] = []
            for i in range(long):
                verts.append([])
                uvs.append([])
                for j in range(wide):
                    root, _, triangle = surface.place(strip.roots[i, j])
                    weights = surface.weights(triangle, root)
                    corners = surface.verts[triangle]
                    uvs[-1].append({name: weights @ surface.uv_maps[name][surface.loops[triangle]] for name, _ in others})
                    if strip.held is not None:
                        corners, weights = strip.held[0][i, j], strip.held[1][i, j]
                    point = strip.points[i, j]
                    vert = bm.verts.new(point.tolist())
                    vert[hangs], vert[shares] = corners.tolist(), weights.tolist()
                    for name, layer in shapes:
                        vert[layer] = (point + weights @ shifts[name][corners] if name in shifts else point).tolist()
                    if deform is not None:
                        nearest = skin[int(corners[int(np.argmax(weights))])]
                        for group, weight in nearest[deform].items():
                            if group in bones:  # not the loops round the eyes, say: those are the skin's
                                vert[deform][group] = weight
                    verts[-1].append(vert)
            _, _, triangle = surface.place(strip.roots[0, 0])
            example = next(f for f in skin[int(surface.verts[triangle][0])].link_faces
                           if {int(v) for v in surface.verts[triangle]} <= {v.index for v in f.verts})
            for i in range(long - 1):
                for j in range(wide - 1):
                    quad = ((i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1))
                    face = bm.faces.new([verts[a][b] for a, b in quad], example)
                    face.material_index = slot
                    face.smooth = True
                    made += 1
                    for loop, (a, b) in zip(face.loops, quad, strict=True):
                        loop[uv].uv = (0.02 + 0.96 * a / (long - 1), row)
                        for name, layer in others:
                            loop[layer].uv = uvs[a][b][name].tolist()
        bm.to_mesh(mesh)
    finally:
        bm.free()
    return made


def _not_outlined(obj: bpy.types.Object, slot: int) -> None:
    """The outline's width 0 on the faces in ``slot``, in the colour attribute whose alpha the outline is scaled by."""
    mesh = cast(bpy.types.Mesh, obj.data)
    own = settings_of(obj)
    name = own.outline_attribute if own is not None and own.outline_attribute is not None else _OUTLINE
    found = mesh.color_attributes.get(name)
    if found is None:
        shown_colour = mesh.color_attributes.active_color_index
        found = mesh.color_attributes.new(name, 'FLOAT_COLOR', 'CORNER')
        if shown_colour is not None and shown_colour >= 0:
            mesh.color_attributes.active_color_index = shown_colour
        rgba = np.tile(np.array((0.5, 0.5, 1.0, 1.0), dtype=np.float32), (len(mesh.loops), 1))
    else:
        kept = cast(bpy.types.FloatColorAttribute, found).data
        rgba = np.empty(len(kept) * 4, dtype=np.float32)
        kept.foreach_get("color", rgba)
        rgba = rgba.reshape(-1, 4)
    slots = np.zeros(len(mesh.polygons), dtype=np.int64)
    mesh.polygons.foreach_get("material_index", slots)
    sides = np.zeros(len(mesh.polygons), dtype=np.int64)
    mesh.polygons.foreach_get("loop_total", sides)
    corners = np.repeat(slots == slot, sides)
    if found.domain == 'CORNER':
        rgba[corners, 3] = 0.0
    else:
        verts = np.zeros(len(mesh.loops), dtype=np.int64)
        mesh.loops.foreach_get("vertex_index", verts)
        rgba[verts[corners], 3] = 0.0
    cast(bpy.types.FloatColorAttribute, found).data.foreach_set("color", rgba.ravel())
    if own is not None and own.outline_attribute is None:
        _ = _toon_setup(obj, own, outline_attribute=name)


def _taken_off(obj: bpy.types.Object, slot: int) -> None:
    """The head without the faces in ``slot``."""
    bm = bmesh.new()
    mesh = cast(bpy.types.Mesh, obj.data)
    try:
        bm.from_mesh(mesh)
        bmesh.ops.delete(bm, geom=[f for f in bm.faces if f.material_index == slot], context='FACES')
        bm.to_mesh(mesh)
    finally:
        bm.free()


def _single(obj: object) -> bpy.types.Object:
    found = _mesh_object(obj, "obj")
    if cast(bpy.types.Mesh, found.data).users > 1:
        raise ValueError(f"obj: {found.name!r} shares its mesh with another object: make it single user first")
    return found


def _known(obj: bpy.types.Object) -> dict[str, Any] | None:
    """A character's record of how its faces are numbered (for the gate), when they still are."""
    record = obj.get("agent_hero")
    known = record.to_dict() if record is not None and hasattr(record, "to_dict") else None
    return known if known is not None and known.get("topology") == topology_hash(obj) else None


class _Canvas:
    """A head to draw on, without what was drawn of ``kind`` before."""

    def __init__(self, obj: bpy.types.Object, kind: str) -> None:
        self.obj: bpy.types.Object = obj
        self.marks: dict[str, int] = _landmarks_of(obj, _NEEDS)
        self.known: dict[str, Any] | None = _known(obj)
        self.slot: int | None = slot_of(obj, kind)
        if self.slot is not None:
            _taken_off(obj, self.slot)
        overlays = {k for k, slot in enumerate(obj.material_slots)
                    if slot.material is not None and OVERLAY_KEY in slot.material}
        self.surface: _Surface = _Surface(cast(bpy.types.Mesh, obj.data), overlays)
        co = self.surface.co
        self.unit: float = float(co[self.marks["crown"], 2] - co[self.marks["chin"], 2]) / _TALL
        if not self.unit > 0.0:
            raise ValueError(f"obj: {obj.name!r} is not upright: its crown is not above its chin")
        self.rims: dict[str, Floats] = _rims(obj, co, overlays)

    def draw(self, material: bpy.types.Material, strips: list[_Strip], rows: Sequence[str]) -> dict[str, Any]:
        """The strips on the head in the material, in the slot of what was drawn before if there was one."""
        obj = self.obj
        mesh = cast(bpy.types.Mesh, obj.data)
        if self.slot is None:
            if not mesh.materials:
                mesh.materials.append(None)  # the head's own faces keep a slot of their own
            self.slot = len(mesh.materials)
            mesh.materials.append(material)
        else:
            obj.material_slots[self.slot].material = material
        faces = _add(obj, self.surface, strips, self.slot, rows)
        _not_outlined(obj, self.slot)
        mesh.update()
        if self.known is not None:
            obj["agent_hero"] = {**self.known, "topology": topology_hash(obj)}
        obj.update_tag()
        return {"material": material.name, "faces": faces}


@returns("material", "faces")
def lines(obj: bpy.types.Object, *, lash_color: Sequence[float] = (0.022, 0.012, 0.016),
          lash_tint: Sequence[float] = (0.17, 0.045, 0.035), brow_color: Sequence[float] = (0.10, 0.055, 0.045),
          crease_color: Sequence[float] = (0.50, 0.235, 0.20), mouth_color: Sequence[float] = (0.30, 0.085, 0.075),
          lash: float = 1.0, brow: float = 1.0, brow_tilt: float = 0.0) -> dict[str, Any]:
    """
    Draw the lines of an anime face on head ``obj``: upper and lower lashes, the crease over each eye, a brow over each and
    the line of the mouth, mirror images of each other. Lines it has already are drawn anew. Colours are linear RGB.

    :param obj: A head (or a character with one) standing upright and facing -Y, with ``agent_landmarks``, open eyes and
        mouth, and the vertex groups ``eye_ring_L``, ``eye_ring_R`` and ``mouth_ring``.
    :param lash_tint: What the lashes' colour turns to at their ends.
    :param lash: How heavy the lashes are, 0.3 to 2.
    :param brow: How heavy the brows are, 0 (none) to 2.
    :param brow_tilt: -1 for brows that droop outward to 1 for ones that rise.
    :return: ``material`` (the lines' material) and ``faces`` (how many the lines have).
    :raises TypeError: For an ``obj`` that is not a mesh object, or a value of the wrong type.
    :raises ValueError: For a head that lacks what the lines hang on, one in Edit mode or sharing its mesh, or a value out
        of its range.
    """
    obj = _single(obj)
    colours = {"lash": _colour(lash_color, "lash_color"), "brow": _colour(brow_color, "brow_color"),
               "crease": _colour(crease_color, "crease_color"), "mouth": _colour(mouth_color, "mouth_color")}
    tint = _colour(lash_tint, "lash_tint")
    heavy = number(lash, "lash", low=0.3, high=2.0)
    brow_size = number(brow, "brow", low=0.0, high=2.0)
    tilt = number(brow_tilt, "brow_tilt", low=-1.0, high=1.0)
    canvas = _Canvas(obj, _KIND)
    co, marks, unit, rims = canvas.surface.co, canvas.marks, canvas.unit, canvas.rims
    left = _eye_strips(rims["eye_L"], co[marks["eye_inner_L"]], co[marks["eye_outer_L"]], co[marks["brow_mid_L"]], unit,
                       heavy, brow_size, tilt)
    off = _OFF * unit
    strips = [_laid(strip, canvas.surface, off) for strip in left]
    strips += [_mirrored(strip) for strip in strips]
    line = _laid(_mouth_strip(rims["mouth"], co[marks["mouth_corner_L"]], co[marks["mouth_corner_R"]], unit), canvas.surface,
                 0.6 * off)
    # Its two halves too are mirror images, whichever way the skin's quads are split.
    line.points[:] = 0.5 * (line.points + line.points[::-1] * (-1.0, 1.0, 1.0))
    strips.append(line)
    name = f"AgentLines_{obj.name}"
    return canvas.draw(_overlay_material(name, _picture(name, _ROWS, colours, tint), _KIND), strips, _ROWS)


@returns("material", "faces")
def mouth(obj: bpy.types.Object, *, inside_color: Sequence[float] = (0.17, 0.018, 0.025),
          tongue_color: Sequence[float] = (0.62, 0.14, 0.15), teeth_color: Sequence[float] = (0.93, 0.89, 0.86),
          teeth: bool = True, tongue: bool = True) -> dict[str, Any]:
    """
    Put the inside of the mouth behind the lips of head ``obj``: what one sees when it opens, instead of the inside of its
    head. It is drawn, not modelled: a dark hollow, a white band under the upper lip, and a tongue on the lower one, both a
    share of how far the mouth is open. Between closed lips only the dark shows, as their line. One it has already is made
    anew. Colours are linear RGB.

    :param obj: A head as :func:`lines` takes it.
    :return: ``material`` (its material) and ``faces`` (how many it has).
    :raises TypeError: For an ``obj`` that is not a mesh object, or a value of the wrong type.
    :raises ValueError: For a head that lacks what it hangs on, one in Edit mode or sharing its mesh, or a colour out of range.
    """
    obj = _single(obj)
    colours = {"inside": _colour(inside_color, "inside_color"), "tongue": _colour(tongue_color, "tongue_color"),
               "teeth": _colour(teeth_color, "teeth_color")}
    for value, arg in ((teeth, "teeth"), (tongue, "tongue")):
        if not isinstance(cast(object, value), bool):
            raise TypeError(f"{arg} must be True or False, not {shown(value)}")
    canvas = _Canvas(obj, _MOUTH)
    co, marks = canvas.surface.co, canvas.marks
    strips = _mouth_inside(canvas.rims["mouth"], co[marks["mouth_corner_R"]], co[marks["mouth_corner_L"]], canvas.surface,
                           canvas.unit, teeth=teeth, tongue=tongue)
    name = f"AgentMouth_{obj.name}"
    material = _overlay_material(name, _picture(name, _MOUTH_ROWS, colours), _MOUTH)
    del material[DRAW_OVER_KEY]  # a lock that hangs over the mouth hides it
    return canvas.draw(material, strips, _MOUTH_ROWS)


def erase(obj: bpy.types.Object, kind: str = "MOUTH") -> int:
    """
    Take the inside of the mouth (``MOUTH``) or the drawn lines (``LINES``) off head ``obj`` again, with their material slot:
    before ``agent.lipsync.mouth_interior`` models a mouth, say.

    :return: How many faces went; 0 for a head that has none of the kind.
    :raises TypeError: For an ``obj`` that is not a mesh object.
    :raises ValueError: For one in Edit mode or sharing its mesh, or another ``kind``.
    """
    obj = _single(obj)
    if kind not in (_KIND, _MOUTH):
        raise ValueError(f"kind must be {_MOUTH!r} or {_KIND!r}, not {shown(kind)}")
    slot = slot_of(obj, kind)
    if slot is None:
        return 0
    known = _known(obj)
    mesh = cast(bpy.types.Mesh, obj.data)
    count = len(mesh.polygons)
    _taken_off(obj, slot)
    material = mesh.materials.pop(index=slot)
    if material is not None and not material.users:
        bpy.data.materials.remove(material)
    mesh.update()
    if known is not None:
        obj["agent_hero"] = {**known, "topology": topology_hash(obj)}
    obj.update_tag()
    return count - len(mesh.polygons)
