# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
The step of ``agent.hand.do`` that raises a whole cliff from the line of its foot and its skyline.

It is built as rock stands: terraces of a few upright blocks, wide and unlike, each set back from the one below, so that their tops are
ledges to plant on; one broad slanting piece gone from the corner of each, where the sun comes round while its front stays in shade; and
only what reaches the sky slopes. Out of that have broken blocks along the same joints, whose floors stay as smaller ledges, and crevices,
wide in one place and shut in another; no long edge has stayed whole, and what fell lies at the foot. All of it is flat cuts: each plane is
known by its number (the attribute ``FACET``), is laid out flat in the picture and is painted in one tone.

A cut that goes wrong can swallow the rock whole, so there are few at a time, and the room the rock takes is looked at after each.
"""

from __future__ import annotations

__all__ = ("cliff",)

import math
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from functools import partial
from itertools import pairwise
from typing import Any, cast

import bmesh
import bpy
import numpy as np
import numpy.typing as npt
from mathutils import Vector

from .._links import components
from .._nearest import Surface
from .._numbers import number, shown, whole
from ._coat import filled
from ._eyes import place_at
from ._paint import noise_at, own_material
from ._sun import light_of
from ._work import CALM, FACET, HEWN, LAID_OUT, Work, check_colour, path_arg, resampled

Floats = npt.NDArray[np.float64]
Ints = npt.NDArray[np.int64]
Make = Callable[[], bmesh.types.BMesh]

_AT_ONCE = 5  # cuts
_FINE = 0.085  # how long an edge of its triangles may be at most, in half widths of a great mass
_RIM = 0.25  # an edge that faces up more than this is an upper rim of a wall
_LEDGES = 8  # places to plant on that the answer names


def cliff(work: Work, *, foot: object, top: object, tiers: int = 3, masses: int = 10, breaks: int = 16, cracks: int = 3, chips: int = 40,
          rubble: int = 8, lean: float = 0.05, colour: object = "#8d8a90", on: str | None = None, name: str = "Cliff", seed: int = 0) -> dict[str, Any]:
    """Raise a cliff of rock on the line of its foot, up to its skyline."""
    line, sky = path_arg(foot, "foot", 2)[:, :2], path_arg(top, "top", 2)[:, :2]
    many, high = whole(masses, "masses", low=1, high=60), whole(tiers, "tiers", low=1, high=8)
    counts = {key: whole(value, key, low=0, high=200) for key, value in (("breaks", breaks), ("cracks", cracks), ("chips", chips), ("rubble", rubble))}
    leans, chance = number(lean, "lean", low=0.0, high=0.6), whole(seed, "seed", low=0, high=10**6)
    if not isinstance(cast(object, name), str) or not name:
        raise TypeError(f"name must be a name, not {shown(name)}")
    stone = check_colour(colour)
    host = None if on is None else work.named(on)
    drawn = resampled(line, 8.0)[0]
    places, _normals = work.places(drawn, host)
    good = np.isfinite(places).all(axis=1)
    if good.sum() < 2 or good.mean() < 0.5:
        raise ValueError("foot: draw it on the ground that the cliff stands on" + ("" if host is None else f" ({host.name!r})") + ", where the picture shows it")
    ground = places[good]
    rng = np.random.default_rng(chance)
    plan, wide = _planned(work, ground, sky[np.argsort(sky[:, 0], kind="stable")], high, many, leans, rng)
    joints = np.unique(np.round([(mass.facing + turn) % math.pi for mass in plan for turn in (0.0, 0.5 * math.pi)], 6))
    lowest = float(ground[:, 2].min())
    base = lowest - 0.4 * wide
    # Each stands a little deeper than the one before: planes that lie in one another do not join cleanly.
    whole_ = _put_together([partial(_mass, mass, base - 0.017 * wide * k, np.random.default_rng([chance, k])) for k, mass in enumerate(plan)])
    cuts = _cuts(work, whole_, wide, lowest, joints, counts, rng)
    rock, left = _cut_safely(whole_, cuts, wide)
    fallen = [partial(_mass, mass, mass.top - 1.7 * mass.half, np.random.default_rng([chance, 977, k])) for k, mass in enumerate(_fallen(ground, work, wide, counts["rubble"], rng))]
    mesh, sides, room = _worn(rock, fallen, name, wide, base, chance)
    middle = np.array([v.co[:] for v in mesh.vertices]).reshape(-1, 3)
    middle = np.append(0.5 * (middle[:, :2].min(axis=0) + middle[:, :2].max(axis=0)), lowest)
    mesh.transform(_moved(-middle))
    mesh[HEWN], mesh[CALM], mesh[LAID_OUT] = 0.45 * wide, 1, 0
    obj = bpy.data.objects.new(name, mesh)
    obj.location = middle.tolist()
    collection = bpy.context.collection
    assert collection is not None
    collection.objects.link(obj)
    bpy.context.view_layer.update()
    _ = work.made(obj)
    _ = own_material(work, obj, 0, stone)
    if left:
        work.note(f"cliff: {left} of its {len(cuts)} cuts would have harmed the rock and were left out")
    tallest = max(mass.top for mass in plan) - lowest
    return {"made": obj.name, "faces": len(mesh.polygons), "planes": len(sides), "cuts": len(cuts) - left, "metres": [float(f"{float(np.ptp(ground[:, :2], axis=0).max()):.3g}"), float(f"{tallest:.3g}")],
            "ledges": _ledges(work, obj, sides, room, wide)}


def _moved(by: Floats) -> Any:
    from mathutils import Matrix

    return Matrix.Translation(by.tolist())


def _off_the_sun(facing: float) -> float:
    """A wall's way out, turned a little if the sun would only graze it: such a wall is all blotches, for there each swell of the stone is
    lit by itself."""
    sun = light_of(bpy.context.scene).comes
    # 0 where the sun runs along it, or along the walls at its sides.
    off = (facing - math.atan2(sun[1], sun[0]) + 0.25 * math.pi) % (0.5 * math.pi) - 0.25 * math.pi
    least = math.radians(11.0)
    return facing if abs(off) >= least else facing + math.copysign(least, off) - off


# -- Where its masses stand -----------------------------------------------------------------------

@dataclass(frozen=True)
class _Mass:
    """One solid of the cliff, an upright block."""

    place: Floats  # its middle on the ground, x and y
    facing: float  # which way its front looks, an angle on the ground
    half: float  # half its width
    deep: float  # half its depth
    low: float  # from what height on it is seen; its walls are as far apart there as told
    top: float  # the height of its top
    slope: float  # how far its top falls aslant, an angle
    lean: float  # how far its walls lean back as they rise, metres by the metre
    worn: int  # how many more corners it has lost


#: Where something has broken out, which way is out there, how large it was, and what is left: a "LEDGE" where a block stood, a "SCAR"
#: where a piece came off an edge, a "FLAKE" where a thin one came off a wall, or a "CREVICE" from a rim downwards.
_Broken = tuple[Floats, Floats, float, str]
#: Long edges that stand out: where each begins and ends, and which way is out there.
_Edges = tuple[Floats, Floats, Floats]


def _planned(work: Work, ground: Floats, sky: Floats, tiers: int, many: int, lean: float, rng: np.random.Generator) -> tuple[list[_Mass], float]:
    """Terraces of upright blocks, each set back from the one below it, in widths and heights that are unlike, as far up as the skyline
    is over each place; and a few low blocks before them. And how large a middling block is, half across."""
    flat = ground[:, :2]
    steps = np.linalg.norm(np.diff(flat, axis=0), axis=1)
    along = np.concatenate([[0.0], np.cumsum(steps)])
    long = float(along[-1])
    if long <= 0.0:
        raise ValueError("foot: its points are all in one place")
    eye = work.view.eye[:2] if work.view.perspective else flat.mean(axis=0) - 1e4 * work.view.direction[:2]

    def at(share: float) -> tuple[Floats, Floats, float]:
        spot = np.array([np.interp(share * long, along, ground[:, k]) for k in range(3)])
        before, after = (np.array([np.interp(np.clip(share + off, 0.0, 1.0) * long, along, flat[:, k]) for k in range(2)]) for off in (-0.08, 0.08))
        way = (after - before) / max(float(np.linalg.norm(after - before)), 1e-9)
        inward = np.array((-way[1], way[0]))
        return spot[:2], inward if inward @ (spot[:2] - eye) > 0.0 else -inward, float(spot[2])

    def height(place: Floats, level: float) -> float:
        """How high the skyline is over a place on the ground: the ray to it meets the upright there."""
        spot = np.append(place, level)[None]
        shown_ = work.view.project(spot)[0][0]
        line = float(np.interp(shown_[0], sky[:, 0], sky[:, 1]))
        low, high = 0.0, 1.0
        while float(work.view.project(spot + (0.0, 0.0, high))[0][0, 1]) > line and high < 1e6:
            high *= 2.0
        for _ in range(40):
            half = 0.5 * (low + high)
            low, high = (half, high) if float(work.view.project(spot + (0.0, 0.0, half))[0][0, 1]) > line else (low, half)
        return high

    level = float(np.median(ground[:, 2]))
    tall = max(height(at(share)[0], level) for share in np.linspace(0.05, 0.95, 19))
    if tall < 0.04 * long:
        raise ValueError("top: the skyline is hardly above the foot; draw it where the cliff's upper edge is to be")
    great = max(tiers, round(0.8 * many))
    share = np.linspace(1.3, 0.7, tiers) / tiers
    each = np.maximum(1, np.round(great * share)).astype(int)
    wide = 0.25 * (long / each[0] + 1.2 * tall / tiers)
    rises = np.cumsum(rng.uniform(0.7, 1.35, tiers))
    levels = np.concatenate([[0.0], rises / rises[-1]]) * tall
    back = 0.9 * wide * (tiers - 1) + 1.6 * wide
    out: list[_Mass] = []
    for tier, count in enumerate(each.tolist()):
        parts = np.exp(rng.normal(0.0, 0.42, count))
        ends = np.concatenate([[0.0], np.cumsum(parts)]) / parts.sum()
        side = 1.0 if rng.random() < 0.5 else -1.0
        for k in range(count):
            middle, half = 0.5 * (ends[k] + ends[k + 1]), 0.5 * (ends[k + 1] - ends[k]) * long
            spot, inward, _level = at(middle)
            set_back = wide * (0.9 * tier + rng.uniform(-0.3, 0.45))
            over = height(spot + inward * set_back, level)
            rise = levels[tier + 1] - levels[tier]
            if tier and over < levels[tier] + 0.25 * rise:
                continue
            last = over < levels[tier + 1] + 0.3 * rise or tier == tiers - 1
            up = over if last else levels[tier + 1] + rise * (rng.uniform(-0.38, -0.18) if rng.random() < 0.3 else rng.uniform(-0.08, 0.08))
            # One looks a little to the left and the next to the right, so that the light parts them.
            side = -side
            facing = _off_the_sun(math.atan2(-inward[1], -inward[0]) + side * rng.uniform(0.04, 0.26))
            deep = 0.5 * max(back - set_back, 1.2 * wide)
            slope = math.radians(rng.uniform(7.0, 24.0) if last and tier else rng.uniform(0.0, 5.0))
            middle_ = spot + inward * set_back - deep * np.array((math.cos(facing), math.sin(facing)))
            out.append(_Mass(middle_, facing, 1.08 * half, deep, level + levels[tier], level + up, slope, lean * rng.uniform(-0.4, 1.8), 2))
    for _ in range(many - great):
        spot, inward, low = at(rng.uniform(0.04, 0.96))
        half = wide * rng.uniform(0.35, 0.7)
        deep = half * rng.uniform(0.8, 1.2)
        rise = min(levels[1] * rng.uniform(0.25, 0.7), 1.5 * half)
        out.append(_Mass(spot + inward * deep * rng.uniform(0.2, 0.9), _off_the_sun(math.atan2(-inward[1], -inward[0]) + rng.uniform(-0.5, 0.5)), half, deep, low, low + rise, math.radians(rng.uniform(2.0, 10.0)), lean, 3))
    return out, wide


def _fallen(ground: Floats, work: Work, wide: float, many: int, rng: np.random.Generator) -> list[_Mass]:
    """What has come down: a few stones in groups before the foot, half in the ground."""
    out: list[_Mass] = []
    heaps = rng.uniform(0.05, 0.95, max(1, many // 3))
    toward = -work.view.direction[:2]
    toward = toward / max(float(np.linalg.norm(toward)), 1e-9)
    for k in range(many):
        spot = ground[round(float(np.clip(heaps[k % len(heaps)] + rng.normal(0.0, 0.05), 0.0, 1.0)) * (len(ground) - 1))]
        half = wide * (rng.uniform(0.14, 0.26) if k < len(heaps) else rng.uniform(0.05, 0.12))
        place = spot[:2] + toward * wide * rng.uniform(0.02, 0.4) + rng.normal(0.0, 0.08, 2) * wide
        out.append(_Mass(place, rng.uniform(0.0, 2.0 * math.pi), half, half * rng.uniform(0.7, 1.3), float(spot[2]), float(spot[2]) + half * rng.uniform(0.7, 1.2), math.radians(rng.uniform(5.0, 25.0)), 0.15, 7))
    return out


# -- Solids, all of them flat cuts ----------------------------------------------------------------


def _cut(graph: bmesh.types.BMesh, way: Iterable[float], far: float) -> None:
    """Take off a convex solid what lies farther out than a plane, and close it."""
    normal = Vector(list(way)).normalized()
    told = bmesh.ops.bisect_plane(graph, geom=[*graph.verts, *graph.edges, *graph.faces], plane_co=(normal * far)[:], plane_no=normal[:], clear_outer=True)
    rim: list[Any] = [entry for entry in told["geom_cut"] if isinstance(entry, bmesh.types.BMEdge)]
    if len(rim) > 2:
        _ = bmesh.ops.contextual_create(graph, geom=rim)


def _mass(mass: _Mass, base: float, rng: np.random.Generator) -> bmesh.types.BMesh:
    """One upright block: four walls that lean a little, a top that is nearly level, a broad slanting piece gone from its upright corners,
    where the light comes round it, and some smaller corners."""
    high, low, half, deep = mass.top - base, mass.low - base, mass.half, mass.deep
    graph = bmesh.new()
    _ = bmesh.ops.create_cube(graph, size=2.0)
    for vert in graph.verts:
        vert.co = Vector((vert.co.x * 3.0 * deep, vert.co.y * 3.0 * half, (0.5 * vert.co.z + 0.5) * 1.6 * high))
    ways = np.array((0.0, 0.5, 1.0, 1.5)) * math.pi + np.append(0.0, rng.normal(0.0, 0.1, 3))
    reach = np.array((deep, half, deep, half))
    for way, far in zip(ways, reach, strict=True):
        up = math.atan(mass.lean * rng.uniform(0.5, 1.5))
        _cut(graph, (math.cos(way) * math.cos(up), math.sin(way) * math.cos(up), math.sin(up)), far * math.cos(up) + low * math.sin(up))
    around = rng.uniform(0.0, 2.0 * math.pi)
    _cut(graph, (math.cos(around) * math.sin(mass.slope), math.sin(around) * math.sin(mass.slope), math.cos(mass.slope)), high * math.cos(mass.slope))
    small = min(half, deep, 0.7 * (high - low))
    # The corners between its front and its sides, seldom those behind.
    for corner, likely in ((0.25, 0.9), (1.75, 0.9), (0.75, 0.35), (1.25, 0.35)):
        if rng.random() > likely:
            continue
        way, up = corner * math.pi + rng.normal(0.0, 0.3), rng.normal(0.04, 0.14)
        out = Vector((math.cos(way) * math.cos(up), math.sin(way) * math.cos(up), math.sin(up)))
        there = [vert.co.dot(out) for vert in graph.verts if vert.co.z > 0.5 * high]
        if there:
            _cut(graph, out[:], max(there) - small * rng.uniform(0.14, 0.55))
    for k in range(mass.worn):
        graph.normal_update()
        free = [vert for vert in graph.verts if vert.co.z > low + 0.2 * (high - low) and (k % 2 or vert.co.x > 0.0)]
        if not free:
            break
        vert = free[int(rng.integers(len(free)))]
        way_, spot = sum((face.normal for face in vert.link_faces), Vector()), vert.co.copy()
        way_ = (way_.normalized() + Vector(rng.normal(0.0, 0.25, 3).tolist())).normalized()
        _cut(graph, way_[:], spot.dot(way_) - small * rng.uniform(0.08, 0.3))
    ahead, aside = np.array((math.cos(mass.facing), math.sin(mass.facing))), np.array((-math.sin(mass.facing), math.cos(mass.facing)))
    for vert in graph.verts:
        flat = mass.place + vert.co.x * ahead + vert.co.y * aside
        vert.co = Vector((flat[0], flat[1], vert.co.z + base))
    return _outward(graph)


def _outward(graph: bmesh.types.BMesh) -> bmesh.types.BMesh:
    """A closed solid whose faces look out of it. Turned inside out a block is a hole in the others, and a cut adds rock."""
    _ = bmesh.ops.recalc_face_normals(graph, faces=list(graph.faces))
    if graph.calc_volume(signed=True) < 0.0:
        bmesh.ops.reverse_faces(graph, faces=list(graph.faces))
    return graph


def _block(broken: _Broken, joints: Floats, rng: np.random.Generator) -> bmesh.types.BMesh:
    """What has broken out, as a solid to cut away: see ``_Broken``."""
    place, out, size, kind = broken
    if kind == "CREVICE":
        return _crevice(place, out, size, rng)
    facing = math.atan2(out[1], out[0])
    rim = out[2] > _RIM  # on the edge between a wall and the top above it: what breaks there takes that edge along
    if kind == "LEDGE":  # along the joint that is nearest
        ways = np.concatenate([joints, joints + math.pi])
        facing = ways[int(np.argmin(np.abs((ways - facing + math.pi) % (2.0 * math.pi) - math.pi)))] + rng.normal(0.0, 0.05)
    u, w, z = np.array((math.cos(facing), math.sin(facing), 0.0)), np.array((-math.sin(facing), math.cos(facing), 0.0)), np.array((0.0, 0.0, 1.0))
    side = np.array([(x, y, h) for x in (-1.0, 1.0) for y in (-1.0, 1.0) for h in (-1.0, 1.0)])
    outer, upper = side[:, 0] > 0.0, side[:, 2] > 0.0
    if kind != "LEDGE":
        # Deep at its foot and running out above, so that it has a floor and no ceiling.
        wide, high, deep = size * rng.uniform(0.7, 1.3) * (2.2 if rim else 1.0), size * (rng.uniform(0.4, 0.9) if rim else rng.uniform(1.1, 2.3)), size * (rng.uniform(0.08, 0.15) if kind == "FLAKE" else rng.uniform(0.35, 0.6))
        x = np.where(outer, 2.0 * deep, np.where(upper, rng.uniform(0.02, 0.2), -1.0) * deep)
        y = side[:, 1] * wide * np.where(outer, 1.6, 1.0) + rng.normal(0.0, 0.2) * side[:, 2] * high
        h = side[:, 2] * high + np.where(upper, 0.0, rng.uniform(-0.25, 0.1) * x + rng.normal(0.0, 0.3) * y)
    else:
        wide, high, deep = size * rng.uniform(0.6, 1.15), size * rng.uniform(0.7, 1.5), size * rng.uniform(0.38, 0.62)
        opens = rng.uniform(0.0, 0.55, 2)  # wider without than within
        x = side[:, 0] * deep + np.where(outer, 0.9 * deep, 0.0)
        y = side[:, 1] * wide * (1.0 + np.where(side[:, 1] > 0.0, opens[0], opens[1]) * np.where(outer, 0.8, 0.0))
        h = np.where(upper, (2.5 if rim else 0.65) * high + rng.uniform(0.35, 1.0) * x + rng.normal(0.0, 0.35) * y, rng.uniform(-0.22, 0.1) * x + rng.normal(0.0, 0.13) * y - 0.35 * high)
    corners = place + x[:, None] * u + y[:, None] * w + h[:, None] * z
    graph = bmesh.new()
    verts = [graph.verts.new(corner) for corner in corners.tolist()]
    for face in ((0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)):
        _ = graph.faces.new([verts[k] for k in face])
    return _outward(graph)


def _crevice(rim: Floats, out: Floats, long: float, rng: np.random.Generator) -> bmesh.types.BMesh:
    """What water and frost take out of a wall from its upper rim downwards: a wedge that swerves and closes."""
    facing = math.atan2(out[1], out[0])
    ahead, aside = np.array((math.cos(facing), math.sin(facing), 0.0)), np.array((-math.sin(facing), math.cos(facing), 0.0))
    down = np.concatenate([[-0.3], np.cumsum(rng.uniform(0.5, 1.5, 4))])
    down = down / down[-1] * long
    swerve = np.cumsum(np.append(0.0, rng.normal(0.0, 0.055, 4))) * long
    open_ = long * rng.uniform(0.035, 0.075) * np.array((1.25, 1.0, 0.5, 0.75, 0.04)) * rng.uniform(0.8, 1.25, 5)
    deep = long * rng.uniform(0.16, 0.26) * np.array((1.0, 1.0, 0.8, 0.6, 0.15))
    before = 0.12 * long  # out of the wall, for that may lean
    graph = bmesh.new()
    rows = []
    for k in range(5):
        spread = open_[k] * (1.0 + before / deep[k])  # as wide at the wall as told
        at = rim + swerve[k] * aside - np.array((0.0, 0.0, down[k]))
        rows.append([graph.verts.new(corner.tolist()) for corner in (at + before * ahead - spread * aside, at + before * ahead + spread * aside, at - deep[k] * ahead)])
    for upper, lower in pairwise(rows):
        for k in range(3):
            _ = graph.faces.new((upper[k], upper[(k + 1) % 3], lower[(k + 1) % 3]))
            _ = graph.faces.new((upper[k], lower[(k + 1) % 3], lower[k]))
    _ = graph.faces.new(rows[0])
    _ = graph.faces.new(rows[-1])
    return _outward(graph)


# -- Joining and cutting --------------------------------------------------------------------------


def _checked(mesh: bpy.types.Mesh, weld: float) -> float:
    """The room a solid takes; NaN when it is none, for a cut has torn it. Corners closer than ``weld`` are made one first."""
    graph = bmesh.new()
    try:
        graph.from_mesh(mesh)
        if any(len(edge.link_faces) != 2 for edge in graph.edges):
            _ = bmesh.ops.remove_doubles(graph, verts=list(graph.verts), dist=weld)
            _ = bmesh.ops.dissolve_degenerate(graph, dist=weld, edges=list(graph.edges))
            if any(len(edge.link_faces) != 2 for edge in graph.edges):
                return math.nan
            graph.to_mesh(mesh)
        return float(graph.calc_volume(signed=True))
    finally:
        graph.free()


def _combined(mesh: bpy.types.Mesh, others: list[bmesh.types.BMesh], how: str) -> bpy.types.Mesh:
    """A new mesh: one solid with others added to it or taken from it, in a scene of its own that nobody sees."""
    scene, group = bpy.data.scenes.new(".hand_cut"), bpy.data.collections.new(".hand_cut")
    made: list[bpy.types.Object] = []
    parts: list[bpy.types.Mesh] = []
    try:
        solid = bpy.data.objects.new(".hand_cut", mesh)
        made.append(solid)
        scene.collection.objects.link(solid)
        scene.collection.children.link(group)
        for graph in others:
            part = bpy.data.meshes.new(".hand_cut")
            graph.to_mesh(part)
            parts.append(part)
            thing = bpy.data.objects.new(".hand_cut", part)
            made.append(thing)
            group.objects.link(thing)
        modifier = cast(bpy.types.BooleanModifier, solid.modifiers.new("Cut", 'BOOLEAN'))
        modifier.operation, modifier.operand_type, modifier.collection, modifier.solver = cast(Any, how), 'COLLECTION', group, 'MANIFOLD'
        layer = scene.view_layers[0]
        layer.update()
        return bpy.data.meshes.new_from_object(solid.evaluated_get(cast(bpy.types.Depsgraph, layer.depsgraph)))
    finally:
        for graph in others:
            graph.free()
        bpy.data.scenes.remove(scene)
        for thing in made:
            bpy.data.objects.remove(thing)
        for part in parts:
            bpy.data.meshes.remove(part)
        bpy.data.collections.remove(group)


def _put_together(make: list[Make]) -> bpy.types.Mesh:
    first = make[0]()
    mesh = bpy.data.meshes.new(".hand_cliff")
    first.to_mesh(mesh)
    first.free()
    if len(make) == 1:
        return mesh
    try:
        return _combined(mesh, [entry() for entry in make[1:]], 'UNION')
    finally:
        bpy.data.meshes.remove(mesh)


def _cut_safely(mesh: bpy.types.Mesh, make: list[Make], wide: float) -> tuple[bpy.types.Mesh, int]:
    """A few cuts at a time, looked at each time: one that takes too much, adds, or tears the rock is tried once more, a little
    beside, and then left out. A torn solid is no solid any more: the next cut would swallow it. The mesh is used up."""
    room, left = _checked(mesh, 1e-4 * wide), 0

    def tried(some: list[Make], beside: float, least: float) -> bool:
        nonlocal mesh, room
        cutters = [entry() for entry in some]
        if beside:
            for graph in cutters:
                bmesh.ops.translate(graph, vec=(beside, 0.7 * beside, 0.4 * beside), verts=list(graph.verts))
        new = _combined(mesh, cutters, 'DIFFERENCE')
        now = _checked(new, 1e-4 * wide)
        good = least * room < now <= 1.006 * room  # never so with NaN; faces of many corners are not quite flat, so it is not known better
        bpy.data.meshes.remove(mesh if good else new)
        if good:
            mesh, room = new, now
        return good

    for start in range(0, len(make), _AT_ONCE):
        group = make[start:start + _AT_ONCE]
        if not tried(group, 0.0, 0.93):
            left += sum(not (tried([entry], 0.0, 0.96) or tried([entry], 0.013 * wide, 0.96)) for entry in group)
    return mesh, left


def _apart(place: Floats, others: list[_Broken]) -> Floats:
    return np.linalg.norm(np.array([entry[0] for entry in others]).reshape(-1, 3) - place, axis=1)


def _free(surface: Surface, broken: _Broken) -> bool:
    """Whether there is air before it: at the back rim of a low block it would hollow out the block that stands behind."""
    place, out, size, _ = broken
    ahead = np.array((out[0], out[1], 0.0)) / max(math.hypot(out[0], out[1]), 1e-9)
    starts = place + 0.15 * size * out + np.outer((0.0, 0.8 * size), (0.0, 0.0, 1.0))
    return bool((surface.cast(starts, np.repeat(ahead[None], 2, axis=0))[1] > 2.5 * size).all())


def _cuts(work: Work, mesh: bpy.types.Mesh, wide: float, lowest: float, joints: Floats, counts: dict[str, int], rng: np.random.Generator) -> list[Make]:
    """What has broken out, where the view shows it: great pieces apart from each other with small ones beside them, chips along
    the long edges, and crevices."""
    surface = Surface.of(mesh)
    corners = surface.positions
    box = np.array([[x, y, z] for x in (corners[:, 0].min(), corners[:, 0].max()) for y in (corners[:, 1].min(), corners[:, 1].max()) for z in (lowest, corners[:, 2].max())])
    seen = work.view.project(box)[0]
    low, high = np.nanmin(seen, axis=0), np.nanmax(seen, axis=0)
    pixels = rng.uniform(np.maximum(low, 0.0), np.minimum(np.maximum(high, 1.0), (work.view.width, work.view.height)), (4000, 2))
    near, far = place_at(work.view, pixels, 1.0), place_at(work.view, pixels, 2.0)
    ways = (far - near) / np.maximum(np.linalg.norm(far - near, axis=1, keepdims=True), 1e-12)
    triangle, away = surface.cast(near, ways)
    hit = np.flatnonzero(triangle >= 0)
    spots, outs = near[hit] + ways[hit] * away[hit, None], surface.normals(triangle[hit])
    outs = np.where(np.einsum("nk,nk->n", outs, ways[hit])[:, None] > 0.0, -outs, outs)
    wall = (np.abs(outs[:, 2]) < 0.75) & (spots[:, 2] > lowest + 0.25 * wide)
    spots, outs = spots[wall], outs[wall]
    # Rock breaks at its edges: a hole in the middle of a wall is a window. What comes off a wall is a flake.
    edges = _edges(mesh, wide, lowest)
    chosen: list[_Broken] = []
    great = -(-counts["breaks"] // 3)
    for place, out in zip(spots, outs, strict=True):
        if len(chosen) >= counts["breaks"]:
            break
        many = len(chosen)
        size = wide * (rng.uniform(0.25, 0.5) if many < great else rng.uniform(0.1, 0.24))
        at, way, off = _at_edge(place, edges)
        kind = "FLAKE"
        if off < 0.8 * wide:
            place, out = at, way
            kind = "LEDGE" if rng.random() < (0.85 if out[2] > _RIM else 0.3) else "SCAR"
        apart = _apart(place, chosen)
        beside = many < great or float((apart[:great] / np.array([entry[2] for entry in chosen[:great]])).min()) < 2.2
        broken = (place, out, size, kind)
        if beside and (apart > (0.6 * wide if many < great else 0.7 * size)).all() and _free(surface, broken):
            chosen.append(broken)
    chosen += [broken for broken in _along_edges(edges, wide, counts["chips"], rng) if _free(surface, broken)]
    crevices: list[_Broken] = []
    rims = edges[2][:, 2] > _RIM
    upper = (edges[0][rims], edges[1][rims], edges[2][rims])
    for place in spots[::-1]:
        if len(crevices) >= counts["cracks"]:
            break
        at, way, off = _at_edge(place, upper)
        broken = (at, way, wide * rng.uniform(0.5, 1.7), "CREVICE")
        if off < 2.0 * wide and (_apart(at, crevices) > 0.4 * wide).all() and _free(surface, broken):
            crevices.append(broken)
    seeds = rng.integers(0, 1 << 30, len(chosen) + len(crevices)).tolist()
    return [lambda broken=broken, own=own: _block(broken, joints, np.random.default_rng(own)) for broken, own in zip([*chosen, *crevices], seeds, strict=True)]


def _edges(mesh: bpy.types.Mesh, wide: float, lowest: float) -> _Edges:
    starts, ends, ways = [np.zeros((0, 3))], [np.zeros((0, 3))], [np.zeros((0, 3))]
    graph = bmesh.new()
    try:
        graph.from_mesh(mesh)
        graph.normal_update()
        for edge in graph.edges:
            if len(edge.link_faces) != 2 or edge.calc_length() < 0.35 * wide or not edge.is_convex or edge.calc_face_angle(0.0) < 0.7:
                continue
            way = (edge.link_faces[0].normal + edge.link_faces[1].normal).normalized()
            if way.z < 0.8 and max(vert.co.z for vert in edge.verts) > lowest + 0.3 * wide:
                for kept, value in ((starts, edge.verts[0].co), (ends, edge.verts[1].co), (ways, way)):
                    kept.append(np.array(value[:])[None])
    finally:
        graph.free()
    return np.concatenate(starts), np.concatenate(ends), np.concatenate(ways)


def _at_edge(place: Floats, edges: _Edges) -> tuple[Floats, Floats, float]:
    """The nearest place on a long edge, which way is out there, and how far off it is."""
    starts, ends, ways = edges
    if not len(starts):
        return place, place, math.inf
    long = ends - starts
    share = np.clip(np.einsum("nk,nk->n", place - starts, long) / np.maximum(np.einsum("nk,nk->n", long, long), 1e-12), 0.1, 0.9)
    spots = starts + long * share[:, None]
    off = np.linalg.norm(spots - place, axis=1)
    k = int(off.argmin())
    return spots[k], ways[k], float(off[k])


def _along_edges(edges: _Edges, wide: float, many: int, rng: np.random.Generator) -> list[_Broken]:
    """No long edge has stayed whole: something has come off it every few metres."""
    out: list[_Broken] = []
    for start, end, way in zip(*edges, strict=True):
        long = float(np.linalg.norm(end - start))
        at = wide * rng.uniform(0.08, 0.33)
        while at < long - 0.08 * wide:
            out.append((start + (end - start) * (at / long), way, wide * (rng.uniform(0.07, 0.17) if rng.random() < 0.65 else rng.uniform(0.17, 0.3)), "SCAR"))
            at += wide * rng.uniform(0.22, 0.6)
    return [out[k] for k in rng.permutation(len(out))[:many]]


# -- The mesh it becomes --------------------------------------------------------------------------


def _worn(rock: bpy.types.Mesh, stones: list[Make], name: str, wide: float, base: float, seed: int) -> tuple[bpy.types.Mesh, Floats, Floats]:
    """The rock with the fallen stones, in fine triangles that know which plane they are of, a little worn; and each plane's
    side and size. The mesh is used up."""
    graph = bmesh.new()
    try:
        graph.from_mesh(rock)
        bpy.data.meshes.remove(rock)
        # What the cuts have left hanging in the air goes.
        graph.verts.index_update()
        links = np.array([[v.index for v in edge.verts] for edge in graph.edges], dtype=np.int64).reshape(-1, 2)
        piece, heights = components(len(graph.verts), links), np.array([v.co.z for v in graph.verts])
        many, low = np.bincount(piece), np.full(int(piece.max()) + 1, np.inf)
        np.minimum.at(low, piece, heights)
        loose = (many < 0.5 * len(piece)) & (low > base + 0.5 * wide)
        bmesh.ops.delete(graph, geom=[v for v, k in zip(graph.verts, piece.tolist(), strict=True) if loose[k]], context='VERTS')
        for stone in stones:
            own = stone()
            part = bpy.data.meshes.new(".hand_cut")
            own.to_mesh(part)
            own.free()
            graph.from_mesh(part)
            bpy.data.meshes.remove(part)
        _ = bmesh.ops.dissolve_limit(graph, angle_limit=math.radians(1.0), verts=list(graph.verts), edges=list(graph.edges))
        graph.normal_update()
        # It stands in the ground: what it stands on is not seen, and would take the most room in its picture.
        bmesh.ops.delete(graph, geom=[face for face in graph.faces if face.normal.z < -0.8 and face.calc_center_median().z < base + 0.2 * wide], context='FACES_ONLY')
        of_face = graph.faces.layers.int.new(FACET)
        sides, room = np.empty((len(graph.faces), 3)), np.empty(len(graph.faces))
        for k, face in enumerate(graph.faces):
            face[of_face] = k
            sides[k], room[k] = face.normal[:], face.calc_area()
        _ = bmesh.ops.triangulate(graph, faces=list(graph.faces))
        graph.verts.index_update()
        places = np.array([v.co[:] for v in graph.verts])
        corners = np.array([[v.index for v in face.verts] for face in graph.faces], dtype=np.int64)
        of_plane = np.array([face[of_face] for face in graph.faces], dtype=np.int64)
    finally:
        graph.free()
    places, corners, of_plane = _finer(places, corners, of_plane, _FINE * wide)
    for size, much, first in ((0.17, 0.012, 20), (0.05, 0.0055, 30)):
        places += much * wide * np.stack([2.0 * noise_at(places / (size * wide), seed + first + k) - 1.0 for k in range(3)], axis=1)
    count = len(corners)
    mesh = filled(name, places, corners.ravel(), 3 * np.arange(count), np.ones(count, dtype=np.bool_), np.zeros(count, dtype=np.int64))
    cast(Any, mesh.attributes.new(FACET, 'INT', 'FACE')).data.foreach_set("value", of_plane.astype(np.int32))
    # The light sees the planes, calm, with a little of their wear.
    own = np.empty(3 * count, dtype=np.float32)
    mesh.polygons.foreach_get("normal", cast(Any, own))
    ways = 0.85 * sides[of_plane] + 0.15 * own.reshape(-1, 3)
    ways /= np.maximum(np.linalg.norm(ways, axis=1, keepdims=True), 1e-9)
    mesh.normals_split_custom_set(cast(Any, np.repeat(ways, 3, axis=0).astype(np.float32)))
    return mesh, sides, room


def _finer(places: Floats, corners: Ints, of_plane: Ints, longest: float) -> tuple[Floats, Ints, Ints]:
    """The same surface in triangles with no edge longer than told. Both sides of an edge part it at the same place, so no gap opens."""
    while True:
        ends = np.sort(corners[:, ((0, 1), (1, 2), (2, 0))], axis=2)
        keys, which = np.unique(ends[..., 0] * len(places) + ends[..., 1], return_inverse=True)
        pairs = np.stack([keys // len(places), keys % len(places)], axis=1)
        long = np.linalg.norm(places[pairs[:, 0]] - places[pairs[:, 1]], axis=1) > longest
        if not long.any():
            return places, corners, of_plane
        middle = np.where(long, len(places) + np.cumsum(long) - 1, -1)[which.reshape(-1, 3)]
        places = np.concatenate([places, 0.5 * (places[pairs[long, 0]] + places[pairs[long, 1]])])
        many = (middle >= 0).sum(axis=1)
        # Turned so that the one edge that is parted is the first, or the one that is not is the last.
        first = np.where(many == 1, (middle >= 0).argmax(axis=1), np.where(many == 2, ((middle < 0).argmax(axis=1) + 1) % 3, 0))
        turned = (first[:, None] + np.arange(3)) % 3
        (a, b, c), (ab, bc, ca) = np.take_along_axis(corners, turned, axis=1).T, np.take_along_axis(middle, turned, axis=1).T
        one, two, three = many == 1, many == 2, many == 3
        # Of the four corners two parted edges leave, the nearer two are joined.
        near = two & (np.linalg.norm(places[ab] - places[c], axis=1) <= np.linalg.norm(places[a] - places[bc], axis=1))
        far = two & ~near
        parts = ((many == 0, (a, b, c)), (one, (a, ab, c)), (one, (ab, b, c)), (two, (ab, b, bc)), (near, (a, ab, c)), (near, (ab, bc, c)),
                 (far, (a, ab, bc)), (far, (a, bc, c)), (three, (a, ab, ca)), (three, (ab, b, bc)), (three, (ca, bc, c)), (three, (ab, bc, ca)))
        corners = np.concatenate([np.stack([side[here] for side in sides], axis=1) for here, sides in parts])
        of_plane = np.concatenate([of_plane[here] for here, _sides in parts])


def _ledges(work: Work, obj: bpy.types.Object, sides: Floats, room: Floats, wide: float) -> list[list[int]]:
    """Pixels on the widest level places that show: there things can grow."""
    mesh = cast(bpy.types.Mesh, obj.data)
    of_plane, middles = np.empty(len(mesh.polygons), dtype=np.int32), np.empty(3 * len(mesh.polygons), dtype=np.float32)
    cast(Any, mesh.attributes[FACET]).data.foreach_get("value", of_plane)
    mesh.polygons.foreach_get("center", cast(Any, middles))
    middles = middles.reshape(-1, 3).astype(np.float64) + np.array(obj.location[:])
    surface = Surface.of(mesh, work.world(obj, mesh))
    out: list[list[int]] = []
    for k in np.argsort(-room):
        if sides[k, 2] < 0.85 or room[k] < 0.004 * wide ** 2 or len(out) >= _LEDGES:
            if len(out) >= _LEDGES or room[k] < 0.004 * wide ** 2:
                break
            continue
        spots = middles[of_plane == k]
        if not len(spots):
            continue
        spot = spots[np.argmin(np.linalg.norm(spots - spots.mean(axis=0), axis=1))]
        pixel, _depth = work.view.project(spot[None])
        if not np.isfinite(pixel).all() or (pixel[0] < 0.0).any() or pixel[0, 0] >= work.view.width or pixel[0, 1] >= work.view.height:
            continue
        # What is told of is whole pixels: beside a narrow ledge they are of no use.
        told = np.round(pixel)
        near = place_at(work.view, told, 1.0 if work.view.perspective else 0.0)
        way = place_at(work.view, told, 2.0 if work.view.perspective else 1.0) - near
        triangle, away = surface.cast(near, way / np.maximum(np.linalg.norm(way, axis=1, keepdims=True), 1e-9))
        if triangle[0] >= 0 and float(np.linalg.norm(spot - near[0])) < away[0] + 0.1 * wide and surface.normals(triangle)[0, 2] > 0.8:
            out.append([int(told[0, 0]), int(told[0, 1])])
    return out
