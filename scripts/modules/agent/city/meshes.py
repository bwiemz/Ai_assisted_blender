# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
A city's meshes: terrain conformed to its roads (``conform_terrain``), the roads, sidewalks and
markings themselves (``road_mesh``), street furniture along the sidewalks (``furniture``),
bridges and railways along paths (``bridge``, ``rail``) and a building on every lot
(``populate``).
"""

from __future__ import annotations

__all__ = ("CITY_RECORD", "FURNITURE_RULES", "RAIL_SLOTS", "bridge", "conform_terrain", "furniture", "populate",
           "rail", "road_mesh")

import heapq
import itertools
import json
import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any, cast

import bpy
import numpy as np
import numpy.typing as npt

from .._numbers import number, seeded, shown, whole
from ..building._plan import PLAIN, Colour, Faces, footprint, materials
from ..building.mass import mass
from ..building.styles import resolve
from ..parts import assign, check_name, stamp
from ..shapes.architecture import railing as make_railing
from ..shapes.core import choice, flag, frames, name_arg, path_points, sweep_rows
from ..terrain import (
    Heightfield,
    _bilinear,  # pyright: ignore[reportPrivateUsage]  # the terrain's own sampler
)
from ._near import following, length_of, lengths_of
from .layout import faced_blocks, inner_sides
from .roads import Road, RoadGraph, checked

Floats = npt.NDArray[np.float64]
Sampler = Callable[[Floats], Floats]

#: ``furniture``'s rules unless given others: lamps every 25 m on both sides, 0.6 m from the kerb.
FURNITURE_RULES: dict[str, dict[str, Any]] = {"lamp": {"spacing": 25.0, "side": "BOTH", "offset": 0.6}}
#: ``rail``'s material slots, in order.
RAIL_SLOTS: tuple[str, ...] = ("rail", "sleeper", "ballast")
#: The custom property ``populate`` puts on its collection: JSON ``{"lots", "built", "skipped"}``.
CITY_RECORD = "agent_city"

_SIDES = ("LEFT", "RIGHT", "BOTH")
_COLOURS: dict[str, Colour] = {
    "asphalt": PLAIN["street"][1], "pavement": PLAIN["pavement"][1], "curb": (0.7, 0.7, 0.68, 1.0),
    "paint": (0.95, 0.95, 0.9, 1.0), "concrete": (0.62, 0.6, 0.57, 1.0), "metal": (0.25, 0.27, 0.3, 1.0),
    "rail": (0.35, 0.33, 0.32, 1.0), "sleeper": (0.32, 0.22, 0.14, 1.0), "ballast": (0.42, 0.4, 0.38, 1.0)}
_PAINT = (0.12, 0.01)  # a marking's width, and how far it stands above the road
_DOUBLE = 0.12  # a MAIN road's two centre lines, each this far from the middle
_DASH = (3.0, 6.0)  # a STREET's centre line: dashes this long, gaps this long
_PIER = (0.3, 0.6)  # a pier's width as a share of the deck's, its length along the bridge in metres
_RAILING = (1.0, 0.15)  # a bridge railing's height, and how far in from the deck's edge
_RAIL_HEAD = 0.035  # half a rail head's width: the head's inner face is half the gauge from the middle
_RAIL = np.array([(-0.075, 0.0), (0.075, 0.0), (0.075, 0.012), (0.008, 0.03), (0.008, 0.13), (0.035, 0.14),
                  (0.035, 0.172), (-0.035, 0.172), (-0.035, 0.14), (-0.008, 0.13), (-0.008, 0.03),
                  (-0.075, 0.012)])  # a flat-bottomed rail's section, its foot on the sleepers
_SLEEPER = (2.6, 0.25, 0.2)  # length across the track, width along it, depth below the rails
_BALLAST = (1.6, 0.05, 1.5, 0.5)  # the bed's top half width, top below the rails, side slope (run per rise), depth without ground
_MOST_PIECES = 200_000  # sleepers, piers, railing posts (a side) or furniture one call may make
_MOST_STATIONS = 500_000  # places along roads or a track sampled for the ground's height
_MOST_CELLS = 200_000_000  # heightfield cells conform_terrain visits, counting each road's reach
_STRIP = 1 << 22  # heightfield cells levelled at a time
_MOST_BUILDINGS = 50_000  # lots one populate call builds on
_MOST_WALL = 4_000_000.0  # square metres of facade one populate call builds, as building.mass allows one building
_POSTS = 1.2  # metres between a bridge railing's posts, at most
_GENTLE = math.cos(math.radians(45.0))  # a road turning less than this leads on
_PROP_CLEAR = 0.5  # metres a prop stands past a crossing's surface (beyond its offset)
_MOST_MARCH = 1024  # samples along a ballast slope looking for the ground
_MOST_SAMPLES = 2_000_000  # ground samples per batch while looking
_LEAST_SIDE = 1.5  # metres: populate merges a lot's shorter sides before building on it
_Z = np.array([0.0, 0.0, 1.0])


def _field(value: object, arg: str) -> Heightfield | None:
    if value is None:
        return None
    if not isinstance(value, Heightfield):
        raise TypeError(f"{arg} must be a terrain.Heightfield or None, not {shown(value)}")
    return value


def _sampler(field: Heightfield | None) -> Sampler:
    """Ground heights at world (x, y) points: the heightfield's (centred on the origin), else 0."""
    if field is None:
        return lambda xy: np.zeros(len(xy))
    east, north = field.extent
    size = field.cell_size

    def sample(xy: Floats) -> Floats:
        xy = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
        return _bilinear(field.data, (xy[:, 0] + east / 2.0) / size, (xy[:, 1] + north / 2.0) / size)

    return sample


def _stations(start: float, end: float, step: float | None) -> Floats:
    """Distances from ``start`` to ``end``, at most ``step`` apart (just the two without one)."""
    pieces = 1 if step is None else max(1, math.ceil((end - start) / step - 1e-9))
    return np.linspace(start, end, pieces + 1)


# -- Terrain ------------------------------------------------------------------------------------


def _node_heights(ground: Floats, roads: Sequence[Road], nodes: Floats, grade: float) -> Floats:
    """
    Crossing heights near the ground's whose roads climb at most ``grade``: the mean of the
    highest such heights at or under the ground and the lowest at or over it (each a shortest-
    path spread over the roads).
    """
    links: list[list[tuple[int, float]]] = [[] for _ in range(len(nodes))]
    for road in roads:
        length = length_of(nodes[road.b] - nodes[road.a])
        links[road.a].append((road.b, length))
        links[road.b].append((road.a, length))

    def spread(start: Floats) -> Floats:  # min over crossings u of start[u] + grade * distance(u, v)
        best = start.copy()
        heap = [(float(value), k) for k, value in enumerate(best)]
        heapq.heapify(heap)
        while heap:
            value, here = heapq.heappop(heap)
            if value > best[here]:
                continue
            for there, length in links[here]:
                reached = value + grade * length
                if reached < best[there]:
                    best[there] = reached
                    heapq.heappush(heap, (reached, there))
        return best

    return (spread(ground) - spread(-ground)) / 2.0


def _profile(sample: Sampler, a: Floats, b: Floats, za: float, zb: float, grade: float,
             step: float) -> tuple[Floats, Floats]:
    """
    A road's heights along it (distances, heights): the ground's, kept within ``grade`` of its
    ends' and of each other, as near the ground as that allows.
    """
    length = length_of(b - a)
    s = _stations(0.0, length, step)
    ground = sample(a + (s / length)[:, None] * (b - a))
    low = np.maximum(za - grade * s, zb - grade * (length - s))
    high = np.minimum(za + grade * s, zb + grade * (length - s))
    t = np.clip(ground, low, high)
    t[0], t[-1] = za, zb
    # The highest heights under t, and the lowest over it, that climb at most ``grade``; both keep the ends.
    under = np.minimum(np.minimum.accumulate(t - grade * s) + grade * s,
                       (np.minimum.accumulate((t + grade * s)[::-1]) - grade * s[::-1])[::-1])
    over = np.maximum(np.maximum.accumulate(t + grade * s) - grade * s,
                      (np.maximum.accumulate((t - grade * s)[::-1]) + grade * s[::-1])[::-1])
    return s, (under + over) / 2.0


def conform_terrain(hf: Heightfield, graph: RoadGraph, *, margin: float = 4.0, max_grade: float = 0.08,
                    sidewalk: float = 3.0) -> Heightfield:
    """
    The terrain levelled for ``graph``'s roads, as a new heightfield (``hf`` is unchanged).

    Each crossing gets a height near the ground's such that no road between two crossings climbs
    over ``max_grade``; each road's centreline follows the ground sampled along it, kept within
    ``max_grade`` (as near the ground as that allows). The terrain under a road and its sidewalks
    (``sidewalk`` metres beyond each edge), and one cell beyond, is set to the road's height across
    it, so ``road_mesh``'s pavement lies on level ground; the next ``margin`` metres blend back to
    the ground (smoothstep). Where roads' reaches overlap, the road a cell is most inside wins.

    :param hf: The terrain (``terrain.Heightfield``, centred on the origin; the roads' crossings
        are in the same metres). Roads off it see its edge heights.
    :param graph: The roads (``road_network``'s or ``RoadGraph.from_dict``'s).
    :param margin: Metres beyond a road's edge over which the terrain blends back.
    :param max_grade: The steepest a road may climb, rise over run, over 0.
    :param sidewalk: Metres beyond each road's edge kept level with it: the width given to
        ``road_mesh`` (0 for roads without sidewalks).
    :return: The levelled terrain, the same size as ``hf``.
    :raises TypeError: For arguments of the wrong type.
    :raises ValueError: For a margin or sidewalk under 0, a grade not over 0, a graph ``blocks`` refuses, an
        ``hf`` so fine its roads need over 500,000 samples, or a margin whose reach covers over
        200,000,000 cells (counting each road's).
    """
    field = _field(hf, "hf")
    if field is None:
        raise TypeError("hf must be a terrain.Heightfield, not None")
    nodes, roads = checked(graph)
    blend = number(margin, "margin", low=0.0, high=10_000.0)
    grade = number(max_grade, "max_grade", low=0.0, high=100.0, above=True)
    walk = number(sidewalk, "sidewalk", low=0.0, high=1000.0)
    sample = _sampler(field)
    heights = _node_heights(sample(nodes), roads, nodes, grade)
    size = field.cell_size
    east, north = field.extent
    ends_a, ends_b = nodes[[road.a for road in roads]], nodes[[road.b for road in roads]]
    if float(lengths_of(ends_b - ends_a).sum()) / (size / 2.0) > _MOST_STATIONS:
        raise ValueError(f"hf: its {size:g} m cells sample the roads every half cell, at over {_MOST_STATIONS} places; "
                         "give a coarser heightfield")
    original = field.data.astype(np.float64)
    rows, columns = original.shape
    reach = np.array([road.width for road in roads]) / 2.0 + walk + size + blend
    centre = np.array([east / 2.0, north / 2.0])
    first = np.maximum(0.0, np.ceil((np.minimum(ends_a, ends_b) - reach[:, None] + centre) / size))  # (column, row)
    last = np.minimum((columns - 1.0, rows - 1.0), np.floor((np.maximum(ends_a, ends_b) + reach[:, None] + centre) / size))
    cells = float(np.prod(np.maximum(0.0, last - first + 1.0), axis=1).sum())
    if cells > _MOST_CELLS:
        raise ValueError(f"margin: the roads' reach, {blend:g} m past their sidewalks ({walk:g} m), covers {cells:.0f} heightfield cells "
                         f"(counting each road's), over the {_MOST_CELLS} one call may level; give a smaller margin")
    result = original.copy()
    inside = np.full(original.shape, np.inf)  # how far each cell is outside the edge of the road it follows
    for k, road in enumerate(roads):
        if not bool((first[k] <= last[k]).all()):  # off the heightfield
            continue
        (c0, r0), (c1, r1) = first[k].astype(np.int64).tolist(), last[k].astype(np.int64).tolist()
        a, b = nodes[road.a], nodes[road.b]
        s, z = _profile(sample, a, b, float(heights[road.a]), float(heights[road.b]), grade, size / 2.0)
        flat = road.width / 2.0 + walk + size  # a cell beyond the sidewalk too, so its edge samples the road's height
        length = float(s[-1])
        unit = (b - a) / length
        xs = np.arange(c0, c1 + 1) * size - east / 2.0
        band = max(1, _STRIP // (c1 - c0 + 1))
        for top in range(r0, r1 + 1, band):
            bottom = min(r1, top + band - 1)
            x, y = np.meshgrid(xs, np.arange(top, bottom + 1) * size - north / 2.0)
            along = np.clip((x - a[0]) * unit[0] + (y - a[1]) * unit[1], 0.0, length)
            outside = np.hypot(x - a[0] - along * unit[0], y - a[1] - along * unit[1]) - flat
            level = np.interp(along, s, z)
            share = np.clip(outside / blend, 0.0, 1.0) if blend > 0.0 else (outside > 0.0).astype(np.float64)
            share = share * share * (3.0 - 2.0 * share)
            window = (slice(top, bottom + 1), slice(c0, c1 + 1))
            wins = (outside <= blend) & (outside < inside[window])
            result[window][wins] = (level + (original[window] - level) * share)[wins]
            inside[window][wins] = outside[wins]
    return Heightfield(result.astype(np.float32), cell_size=size)


# -- Roads ---------------------------------------------------------------------------------------


def _junctions(nodes: Floats, roads: Sequence[Road]) -> tuple[Floats, list[tuple[int, Floats]]]:
    """
    Where each road's surface stops short of its crossings (setbacks, (roads, 2): from a, from b)
    and each crossing's own surface: (crossing, outline counter-clockwise), the road ends meeting
    there joined at their kerbs' corners.
    """
    around: list[list[tuple[float, int, int]]] = [[] for _ in range(len(nodes))]  # angle, road, end
    direction = np.zeros((len(roads), 2, 2))
    for k, road in enumerate(roads):
        d = nodes[road.b] - nodes[road.a]
        d /= length_of(d)
        direction[k, 0], direction[k, 1] = d, -d
        around[road.a].append((math.atan2(d[1], d[0]), k, 0))
        around[road.b].append((math.atan2(-d[1], -d[0]), k, 1))
    width = np.array([road.width for road in roads])
    setback = np.zeros((len(roads), 2))
    meetings: list[list[tuple[str, Floats] | None]] = [[] for _ in range(len(nodes))]
    fronts: list[tuple[int, int, int, int, int, int, float, float]] = []  # crossing, meeting, ki, ei, kj, ej, t, u
    for node, ends in enumerate(around):
        ends.sort()
        count = len(ends)
        for i in range(count if count > 1 else 0):
            (angle_i, ki, ei), (angle_j, kj, ej) = ends[i], ends[(i + 1) % count]
            gap = (angle_j - angle_i) % (2.0 * math.pi)
            di, dj = direction[ki, ei], direction[kj, ej]
            left_i = nodes[node] + np.array([-di[1], di[0]]) * width[ki] / 2.0  # i's left kerb at the crossing
            right_j = nodes[node] - np.array([-dj[1], dj[0]]) * width[kj] / 2.0  # j's right kerb
            turn = float(di[0] * dj[1] - di[1] * dj[0])
            if abs(turn) < 1e-9:  # parallel kerbs: nothing to meet
                meetings[node].append(None)
                continue
            gapv = right_j - left_i
            t = float(gapv[0] * dj[1] - gapv[1] * dj[0]) / turn
            u = float(gapv[0] * di[1] - gapv[1] * di[0]) / turn
            corner = left_i + t * di
            if gap < math.pi and t >= 0.0 and u >= 0.0:  # the kerbs meet in front: each road stops past the corner
                setback[ki, ei] = max(setback[ki, ei], t)
                setback[kj, ej] = max(setback[kj, ej], u)
                fronts.append((node, len(meetings[node]), ki, ei, kj, ej, t, u))
                meetings[node].append(("front", corner))
            elif gap < math.pi:  # behind one road's end (a wide road going on as a narrow one): kerb to kerb
                meetings[node].append(None)
            elif length_of(corner - nodes[node]) <= 2.0 * max(width[ki], width[kj]):
                meetings[node].append(("behind", corner))  # the outside of a bend or a corner of the network
            else:
                meetings[node].append(("bevel", np.vstack([left_i, right_j])))
    lengths = lengths_of(nodes[[r.b for r in roads]] - nodes[[r.a for r in roads]])
    over = setback.sum(axis=1) > 0.9 * lengths  # two crossings' surfaces would meet: share the road
    setback[over] *= (0.9 * lengths[over] / setback[over].sum(axis=1))[:, None]
    for node, place, ki, ei, kj, ej, t, u in fronts:  # a corner past a setback cut short: kerb to kerb
        if t > setback[ki, ei] + 1e-6 or u > setback[kj, ej] + 1e-6:
            meetings[node][place] = None
    surfaces: list[tuple[int, Floats]] = []
    for node, ends in enumerate(around):
        if len(ends) < 2:
            continue
        outline: list[Floats] = []
        for (_angle, k, end), meeting in zip(ends, meetings[node], strict=True):
            d = direction[k, end]
            side = np.array([-d[1], d[0]]) * width[k] / 2.0
            reach = nodes[node] + d * setback[k, end]
            outline += [reach - side, reach + side]
            if meeting is not None and meeting[0] != "bevel":
                outline.append(meeting[1])
            elif meeting is not None:
                outline += list(meeting[1])
        kept = [outline[0]]
        for point in outline[1:]:
            if length_of(point - kept[-1]) > 1e-6:
                kept.append(point)
        if len(kept) > 2 and length_of(kept[0] - kept[-1]) <= 1e-6:
            kept.pop()
        poly = np.array(kept)
        if len(poly) >= 3:
            area = 0.5 * float(np.sum(poly[:, 0] * following(poly[:, 1]) - following(poly[:, 0]) * poly[:, 1]))
            if area > 1e-6:
                surfaces.append((node, poly))
    return setback, surfaces


def _strip_points(a: Floats, b: Floats, start: float, end: float, step: float | None) -> tuple[Floats, Floats, Floats]:
    """Stations along a road from ``start`` to ``end`` metres: their distances, centreline points, and the left normal."""
    length = length_of(b - a)
    unit = (b - a) / length
    s = _stations(start, end, step)
    return s, a + s[:, None] * unit, np.array([-unit[1], unit[0]])


def road_mesh(graph: RoadGraph, *, heightfield: Heightfield | None = None, sidewalk: float = 3.0, curb: float = 0.15,
              markings: bool = True, name: str = "Roads", part: str | None = None) -> list[bpy.types.Object]:
    """
    Meshes for ``graph``'s roads: the road surfaces, the sidewalks and the road markings.

    - Roads (``name``): each road's surface between its crossings, level across, following the
      ground along its centreline (sampled every half cell of ``heightfield``), and each crossing's
      surface joining the road ends at their kerbs' corners. UVs: u across the road from 0 (its
      right kerb) to 1, v along it in metres / the road's width; crossings are mapped flat.
    - Sidewalks (``<name>_sidewalks``): a ring ``sidewalk`` metres wide inside each block's kerb
      (``blocks``), raised by ``curb``, with the curb's face down to the road and a step down
      into the block, its inner edge ``blocks(graph, sidewalk=sidewalk)``'s outline (a side too
      short for the ring narrows to a point); a block too small for the ring is paved whole.
    - Markings (``<name>_markings``, unless ``markings`` is False): MAIN roads get two solid
      centre lines, STREETs a dashed one (3 m on, 6 m off), other classes none; 0.12 m wide,
      1 cm above the road.

    Materials ``AgentCity_asphalt``, ``AgentCity_pavement`` and ``AgentCity_curb``, and
    ``AgentCity_paint``, are made once and shared. Parts (``agent.parts``): ``road``;
    ``sidewalk`` and ``curb`` (by material); ``marking``.

    :param graph: The roads (``road_network``'s or ``RoadGraph.from_dict``'s).
    :param heightfield: The ground (``conform_terrain``'s, so roads keep their grade); None is flat at z = 0.
    :param sidewalk: The sidewalks' width in metres, over 0.
    :param curb: How far the sidewalks stand above the road, in metres.
    :param markings: Make the markings.
    :param name: The roads' object's name; Blender adds ``.001`` (to each) if taken.
    :param part: Put every face of the three in this one part instead.
    :return: The new objects, roads, sidewalks and (with ``markings``) markings, in the active collection.
    :raises TypeError: For arguments of the wrong type.
    :raises ValueError: For a sidewalk not over 0, a curb under 0, a graph ``blocks`` refuses, a
        heightfield so fine its roads need over 500,000 samples, or a part name that is not one.
    """
    nodes, roads = checked(graph)
    own_part = None if part is None else check_name(part)
    field = _field(heightfield, "heightfield")
    if field is not None:
        lengths = lengths_of(nodes[[road.b for road in roads]] - nodes[[road.a for road in roads]])
        if float(lengths.sum()) / (field.cell_size / 2.0) > _MOST_STATIONS:
            raise ValueError(f"heightfield: its {field.cell_size:g} m cells sample the roads every half cell, at over "
                             f"{_MOST_STATIONS} places; give a coarser heightfield")
    walk = number(sidewalk, "sidewalk", low=0.0, high=1000.0, above=True)
    rise = number(curb, "curb", low=0.0, high=100.0)
    paint = flag(markings, "markings")
    label = name_arg(name)
    sample = _sampler(field)
    step = None if field is None else field.cell_size / 2.0
    setback, surfaces = _junctions(nodes, roads)
    built = [Faces(), Faces(), Faces()]
    try:
        _roads(built[0], nodes, roads, setback, surfaces, sample, step)
        _sidewalks(built[1], nodes, roads, walk, rise, sample, step)
        if paint:
            _markings(built[2], nodes, roads, setback, sample, step)
    except BaseException:
        for faces in built:
            faces.free()
        raise
    created: list[bpy.types.Material] = []
    made: list[bpy.types.Object] = []
    parts = [(label, [("AgentCity_asphalt", _COLOURS["asphalt"])], False),
             (f"{label}_sidewalks", [("AgentCity_pavement", _COLOURS["pavement"]), ("AgentCity_curb", _COLOURS["curb"])],
              True)]
    if paint:
        parts.append((f"{label}_markings", [("AgentCity_paint", _COLOURS["paint"])], True))
    else:
        built[2].free()
    try:
        for k, (title, specs, uvs) in enumerate(parts):
            made.append(built[k].finish(title, materials(specs, created), bpy.context.collection, uvs=uvs))
        for obj, by_slot in zip(made, (["road"], ["sidewalk", "curb"], ["marking"]), strict=False):
            _stamp_parts(obj, by_slot, own_part)
    except BaseException:
        for faces in built[len(made) + 1:len(parts)]:
            faces.free()
        _remove(made, created)
        raise
    return made


def _stamped(obj: bpy.types.Object, by_slot: Sequence[str], part: str | None,
             created: Sequence[bpy.types.Material]) -> bpy.types.Object:
    """``obj`` with its parts stamped (``_stamp_parts``); on a failure it and ``created`` are removed."""
    try:
        _stamp_parts(obj, by_slot, part)
    except BaseException:
        _remove([obj], created)
        raise
    return obj


def _stamp_parts(obj: bpy.types.Object, by_slot: Sequence[str], part: str | None) -> None:
    """Put ``obj``'s faces in ``part``, or each in its material slot's part in ``by_slot``."""
    if part is not None:
        _ = stamp(obj, part)
        return
    mesh = cast(bpy.types.Mesh, obj.data)
    slots = np.zeros(len(mesh.polygons), dtype=np.int64)
    mesh.polygons.foreach_get("material_index", slots)
    _ = assign(obj, [by_slot[min(i, len(by_slot) - 1)] for i in slots.tolist()])


def _remove(objects: Sequence[bpy.types.Object], created: Sequence[bpy.types.Material]) -> None:
    """Remove objects with their meshes, and materials a failed call made."""
    for obj in objects:
        mesh = obj.data
        bpy.data.objects.remove(obj)
        if isinstance(mesh, bpy.types.Mesh) and mesh.users == 0:
            bpy.data.meshes.remove(mesh)
    for material in created:
        bpy.data.materials.remove(material)


def _roads(faces: Faces, nodes: Floats, roads: Sequence[Road], setback: Floats, surfaces: Sequence[tuple[int, Floats]],
           sample: Sampler, step: float | None) -> None:
    uv = faces.bm.loops.layers.uv.new("UVMap")
    for k, road in enumerate(roads):
        a, b = nodes[road.a], nodes[road.b]
        length = length_of(b - a)
        s, centre, left = _strip_points(a, b, float(setback[k, 0]), length - float(setback[k, 1]), step)
        z = sample(centre)
        half = left * road.width / 2.0
        for i in range(len(s) - 1):
            corners = [(*(centre[i] - half), z[i]), (*(centre[i + 1] - half), z[i + 1]),
                       (*(centre[i + 1] + half), z[i + 1]), (*(centre[i] + half), z[i])]
            made = faces.add(corners, 0, (0.0, 0.0, 1.0))
            for loop in made.loops:  # u across from the right kerb, v along in widths
                point = np.array(loop.vert.co[:2])
                across = float((point - a) @ left) / road.width + 0.5
                loop[uv].uv = (min(1.0, max(0.0, across)), float((point - a) @ ((b - a) / length)) / road.width)
    widths = np.zeros(len(nodes))
    ends: list[list[tuple[int, int]]] = [[] for _ in range(len(nodes))]  # each crossing's road ends: (road, end)
    for k, road in enumerate(roads):
        widths[road.a] = max(widths[road.a], road.width)
        widths[road.b] = max(widths[road.b], road.width)
        ends[road.a].append((k, 0))
        ends[road.b].append((k, 1))
    for node, outline in surfaces:
        heights = _crossing_heights(nodes, roads, ends[node], node, outline, setback, sample)
        made = faces.add([(*p, h) for p, h in zip(outline, heights, strict=True)], 0, (0.0, 0.0, 1.0))
        for loop in made.loops:
            loop[uv].uv = tuple(((np.array(loop.vert.co[:2]) - nodes[node]) / widths[node]).tolist())


def _crossing_heights(nodes: Floats, roads: Sequence[Road], ends: Sequence[tuple[int, int]], node: int, outline: Floats,
                      setback: Floats, sample: Sampler) -> Floats:
    """
    A crossing surface's corner heights: the corners of a road end there (``ends``: (road, end))
    take its centreline's height (as its strip does), others the crossing's.
    """
    heights = np.full(len(outline), float(sample(nodes[node : node + 1])[0]))
    for k, end in ends:
        road = roads[k]
        here, there = (road.a, road.b) if end == 0 else (road.b, road.a)
        d = nodes[there] - nodes[here]
        d /= length_of(d)
        reach = nodes[here] + d * setback[k, end]
        kerbs = reach + np.outer((-1.0, 1.0), np.array([-d[1], d[0]]) * road.width / 2.0)
        level = float(sample(reach[None])[0])
        for corner in kerbs:
            heights[lengths_of(outline - corner) < 1e-6] = level
    return heights


def _sidewalks(faces: Faces, nodes: Floats, roads: Sequence[Road], walk: float, rise: float, sample: Sampler,
               step: float | None) -> None:
    for _corners, _sides, block in faced_blocks(nodes, roads):
        inner = inner_sides(block, walk)
        count = len(block)
        if inner is None:  # paved whole
            z = sample(block) + rise
            faces.add([(*p, h) for p, h in zip(block, z, strict=True)], 0, (0.0, 0.0, 1.0))
        for k in range(count):
            a, b = block[k], block[(k + 1) % count]
            shares = _stations(0.0, 1.0, None if step is None else step / max(length_of(b - a), 1e-9))
            outer = a + shares[:, None] * (b - a)
            ground = sample(outer)
            out = (float(b[1] - a[1]), -float(b[0] - a[0]), 0.0)  # right of a counter-clockwise side: toward the road
            for i in range(len(shares) - 1):
                p, q = outer[i], outer[i + 1]
                faces.add(((*p, ground[i]), (*q, ground[i + 1]), (*q, ground[i + 1] + rise), (*p, ground[i] + rise)), 1, out)
            if inner is None:
                continue
            c, d = inner[0][k], inner[1][k]
            gap = inner[1][k - 1]  # where the ring's inner edge left off, at this side's start
            if length_of(c - gap) > 1e-9:  # a step between the sides: close it
                low = sample(np.array([a, gap, c]))
                faces.add(((*a, low[0] + rise), (*gap, low[1] + rise), (*c, low[2] + rise)), 0, (0.0, 0.0, 1.0))
                faces.add(((*gap, low[1] + rise), (*c, low[2] + rise), (*c, low[2]), (*gap, low[1])), 1,
                          (float(gap[1] - c[1]), float(c[0] - gap[0]), 0.0))
            if length_of(d - c) < 1e-9:  # a side the ring closes over: down to the point its neighbours meet
                point = float(sample(c[None])[0]) + rise
                for i in range(len(shares) - 1):
                    faces.add(((*outer[i], ground[i] + rise), (*outer[i + 1], ground[i + 1] + rise), (*c, point)), 0,
                              (0.0, 0.0, 1.0))
                continue
            inside = c + shares[:, None] * (d - c)
            floor = sample(inside)
            for i in range(len(shares) - 1):
                faces.add(((*outer[i], ground[i] + rise), (*outer[i + 1], ground[i + 1] + rise),
                           (*inside[i + 1], floor[i + 1] + rise), (*inside[i], floor[i] + rise)), 0, (0.0, 0.0, 1.0))
                faces.add(((*inside[i], floor[i] + rise), (*inside[i + 1], floor[i + 1] + rise),
                           (*inside[i + 1], floor[i + 1]), (*inside[i], floor[i])), 1, (-out[0], -out[1], 0.0))


def _markings(faces: Faces, nodes: Floats, roads: Sequence[Road], setback: Floats, sample: Sampler,
              step: float | None) -> None:
    wide, up = _PAINT
    for k, road in enumerate(roads):
        if road.klass == "MAIN":
            lines, pattern = (-_DOUBLE, _DOUBLE), None
        elif road.klass == "STREET":
            lines, pattern = (0.0,), _DASH
        else:
            continue
        a, b = nodes[road.a], nodes[road.b]
        length = length_of(b - a)
        start, end = float(setback[k, 0]), length - float(setback[k, 1])
        runs = [(start, end)] if pattern is None else [
            (s, min(s + pattern[0], end)) for s in np.arange(start + pattern[1] / 2.0, end, sum(pattern)).tolist()
            if min(s + pattern[0], end) - s > 0.1]
        for first, last in runs:
            s, centre, left = _strip_points(a, b, first, last, step)
            z = sample(centre) + up
            for offset in lines:
                low, high = left * (offset - wide / 2.0), left * (offset + wide / 2.0)
                for i in range(len(s) - 1):
                    faces.add(((*(centre[i] + low), z[i]), (*(centre[i + 1] + low), z[i + 1]),
                               (*(centre[i + 1] + high), z[i + 1]), (*(centre[i] + high), z[i])), 0, (0.0, 0.0, 1.0))


# -- Furniture -----------------------------------------------------------------------------------


def _rules(value: object, props: Mapping[str, bpy.types.Object]) -> list[tuple[str, float, str, float, float]]:
    if not isinstance(value, Mapping):
        raise TypeError(f"rules must be a dict of prop name -> rule, not {shown(value)}")
    found: list[tuple[str, float, str, float, float]] = []
    for key, rule in cast(Mapping[object, object], value).items():
        where = f"rules[{key!r}]"
        if not isinstance(key, str) or key not in props:
            raise ValueError(f"{where}: no prop of that name in props ({', '.join(props) or 'none'})")
        if not isinstance(rule, Mapping):
            raise TypeError(f"{where} must be a dict with 'spacing' and optionally 'side', 'offset', 'chance', not {shown(rule)}")
        given = cast(Mapping[str, object], rule)
        unknown = sorted(set(given) - {"spacing", "side", "offset", "chance"})
        if unknown:
            raise ValueError(f"{where}: unknown key {unknown[0]!r}; a rule has 'spacing', 'side', 'offset' and 'chance'")
        found.append((key, number(given.get("spacing"), f"{where} spacing", low=0.0, high=100_000.0, above=True),
                      cast(str, choice(given.get("side", "BOTH"), f"{where} side", _SIDES)),
                      number(given.get("offset", 0.5), f"{where} offset", low=0.0, high=1000.0),
                      number(given.get("chance", 1.0), f"{where} chance", low=0.0, high=1.0)))
    return found


def _to_segments(points: Floats, a: Floats, b: Floats) -> Floats:
    """Each point's distance (rows) to each segment ab (columns)."""
    ab = b - a
    t = np.clip(np.einsum("pmk,mk->pm", points[:, None, :] - a[None], ab) / np.sum(ab * ab, axis=1), 0.0, 1.0)
    return np.linalg.norm(points[:, None, :] - (a[None] + t[..., None] * ab[None]), axis=2)


def _runs(nodes: Floats, roads: Sequence[Road], touching: Sequence[set[int]]) -> list[list[tuple[int, bool]]]:
    """The roads in the order they lead on through gentle bends, each with whether it is met from its end."""
    def onward(road: int, node: int) -> int | None:
        """The road that carries on from ``road`` past ``node``; None at a crossing, a sharp corner or an end."""
        if len(touching[node]) != 2:
            return None
        other = next(iter(touching[node] - {road}))
        ways = [nodes[roads[k].b if roads[k].a == node else roads[k].a] - nodes[node] for k in (road, other)]
        turn = float(ways[0] @ ways[1]) / (length_of(ways[0]) * length_of(ways[1]))
        return other if turn < -_GENTLE else None

    runs: list[list[tuple[int, bool]]] = []
    seen: set[int] = set()
    for start in range(len(roads)):
        if start in seen:
            continue
        first, node = start, roads[start].a  # back to where the run begins, or once round a ring
        while (before := onward(first, node)) is not None and before != start:
            first, node = before, roads[before].b if roads[before].a == node else roads[before].a
        run: list[tuple[int, bool]] = []
        at: int | None = first
        while at is not None and at not in seen:
            seen.add(at)
            run.append((at, roads[at].b == node))
            node = roads[at].a if roads[at].b == node else roads[at].b
            at = onward(at, node)
        runs.append(run)
    return runs


def furniture(graph: RoadGraph, props: Mapping[str, bpy.types.Object], *,
              rules: Mapping[str, Mapping[str, Any]] = FURNITURE_RULES, heightfield: Heightfield | None = None,
              curb: float = 0.15, seed: int = 0, name: str = "Furniture") -> bpy.types.Collection:
    """
    Street furniture along ``graph``'s sidewalks: copies of ``props`` sharing their data (linked
    duplicates), each standing ``offset`` metres in from a road's kerb, ``spacing`` metres apart
    along it, on its left, right or both sides wherever a block (``blocks``) lines it: at least
    ``max(widths)`` metres from every crossing (a bend of under 45 degrees is none: they run on round it) and 0.5 m (plus ``offset``) past the end of its
    surface, and never within ``offset`` of the kerb of another road at the road's crossings (a
    place that would be is left empty). Each faces the road: its local -Y points at it.

    :param graph: The roads (``road_network``'s or ``RoadGraph.from_dict``'s).
    :param props: Prop name -> the object to copy (its data, scale and, for an empty, its instancing).
    :param rules: Prop name -> ``{"spacing": m, "side": "LEFT" | "RIGHT" | "BOTH", "offset": m,
        "chance": 0..1}`` (side BOTH, offset 0.5 m and chance 1 unless given); with ``chance`` under
        1 each place is filled at random by ``seed``.
    :param heightfield: The ground (``conform_terrain``'s); None is flat at z = 0.
    :param curb: The sidewalks' height above the road, which the props stand on.
    :param seed: Picks the places a chance under 1 leaves empty.
    :param name: The new collection's name; Blender adds ``.001`` if it is taken.
    :return: A new collection, in the active collection, holding the copies.
    :raises TypeError: For arguments of the wrong type.
    :raises ValueError: For a rule naming no prop, a spacing not over 0, an unknown side, or over
        200,000 copies.
    """
    nodes, roads = checked(graph)
    if not isinstance(cast(object, props), Mapping) or not all(
            isinstance(k, str) and isinstance(v, bpy.types.Object) for k, v in cast(Mapping[object, object], props).items()):
        raise TypeError(f"props must be a dict of name -> object, not {shown(props)}")
    wanted = _rules(rules, props)
    sample = _sampler(_field(heightfield, "heightfield"))
    rise = number(curb, "curb", low=0.0, high=100.0)
    chance = seeded(seed)
    label = name_arg(name)
    lined = {(corners[k], corners[(k + 1) % len(corners)]) for corners, _sides, _block in faced_blocks(nodes, roads)
             for k in range(len(corners))}  # a crossing pair with a block on its left
    clear = max(road.width for road in roads)
    setback, _surfaces = _junctions(nodes, roads)
    touching: list[set[int]] = [set() for _ in range(len(nodes))]
    for k, road in enumerate(roads):
        touching[road.a].add(k)
        touching[road.b].add(k)
    starts, stops = nodes[[road.a for road in roads]], nodes[[road.b for road in roads]]
    halves = np.array([road.width for road in roads]) / 2.0
    places: list[tuple[bpy.types.Object, Floats, float]] = []
    lengths: Floats = np.linalg.norm(stops - starts, axis=1).astype(np.float64)
    runs = _runs(nodes, roads, touching)
    for prop_name, spacing, side, offset, fill in wanted:
        steps: dict[int, Floats] = {}  # road -> how far along it the places are
        for run in runs:
            ends = [max(clear, float(setback[k, int(which)]) + offset + _PROP_CLEAR)
                    for (k, _backwards), which in ((run[0], run[0][1]), (run[-1], not run[-1][1]))]
            first, last = ends[0], float(lengths[[k for k, _backwards in run]].sum()) - ends[1]
            if last < first:
                continue
            count = math.floor((last - first) / spacing + 1e-9) + 1
            if count > _MOST_PIECES:  # before the places are made
                raise ValueError(f"rules: over {_MOST_PIECES} props; give a wider spacing")
            along, passed = first + spacing * np.arange(count), 0.0
            for k, backwards in run:
                here = along[(along >= passed) & (along < passed + lengths[k])] - passed if len(run) > 1 else along
                steps[k] = (lengths[k] - here if backwards else here).astype(np.float64)
                passed += float(lengths[k])
        for k, road in enumerate(roads):
            along = steps.get(k)
            if along is None or not len(along):
                continue
            a, b = nodes[road.a], nodes[road.b]
            unit = (b - a) / lengths[k]
            left = np.array([-unit[1], unit[0]])
            others = sorted((touching[road.a] | touching[road.b]) - {k})  # the roads sharing its crossings
            for sign, pair in ((1.0, (road.a, road.b)), (-1.0, (road.b, road.a))):
                if side != "BOTH" and (side == "LEFT") != (sign > 0.0):
                    continue
                if pair not in lined:
                    continue
                toward = -sign * left  # from the sidewalk to the road
                turn = math.atan2(float(toward[0]), -float(toward[1]))  # turning by it takes local -Y, (sin, -cos), onto ``toward``
                spots = a + along[:, None] * unit - toward * (road.width / 2.0 + offset)
                room = np.full(len(spots), np.inf)  # how far in from the nearest other road's kerb
                if others:
                    room = (_to_segments(spots, starts[others], stops[others]) - halves[others]).min(axis=1)
                for spot, free in zip(spots, (room >= offset - 1e-9).tolist(), strict=True):
                    if fill < 1.0 and chance.random() >= fill:
                        continue
                    if free:
                        places.append((props[prop_name], spot, turn))
                    if len(places) > _MOST_PIECES:
                        raise ValueError(f"rules: over {_MOST_PIECES} props; give a wider spacing")
    heights = sample(np.array([p for _prop, p, _turn in places]).reshape(-1, 2)) + rise
    collection = bpy.data.collections.new(label)
    made: list[bpy.types.Object] = []
    try:
        bpy.context.collection.children.link(collection)
        for (prop, point, turn), height in zip(places, heights.tolist(), strict=True):
            copy = bpy.data.objects.new(prop.name, prop.data)
            made.append(copy)
            copy.scale = prop.scale
            copy.rotation_euler = (0.0, 0.0, turn)
            copy.location = (float(point[0]), float(point[1]), height)
            if prop.data is None:
                copy.instance_type = prop.instance_type
                copy.instance_collection = prop.instance_collection
                copy.empty_display_type = prop.empty_display_type
                copy.empty_display_size = prop.empty_display_size
            collection.objects.link(copy)
    except BaseException:
        for copy in made:
            bpy.data.objects.remove(copy)
        bpy.data.collections.remove(collection)
        raise
    return collection


# -- Bridges and railways ------------------------------------------------------------------------


_STEEPEST = 60.0  # degrees: the most a bridge's or a rail's path may rise in a segment


def _open_path(path: object) -> Floats:
    line, cyclic = path_points(path)
    if cyclic:
        raise ValueError("path: it must run between two ends, not round a loop")
    steps = np.diff(line, axis=0)
    rises = np.degrees(np.arctan2(np.abs(steps[:, 2]), lengths_of(steps[:, :2])))
    steep = np.flatnonzero(rises > _STEEPEST)
    if len(steep):
        k = int(steep[0])
        raise ValueError(f"path: segment {k} rises {float(rises[k]):.3g} degrees, over the {_STEEPEST:g} a deck or "
                         "track can follow (a steeper one would twist its sweep)")
    return line


def _sweep(faces: Faces, profile: Floats, line: Floats, slot: int, *, caps: bool = True) -> Floats:
    """``profile`` (counter-clockwise, x across and y up) swept along ``line``, upright and mitred, its sides facing out; its rows."""
    rows = sweep_rows(profile, line, False, up=_Z)
    tangent, normal, _arc = frames(line, False, _Z)
    count = len(profile)
    for k in range(len(line) - 1):
        side = np.cross(normal[k], tangent[k])
        for j in range(count):
            p, q = profile[j], profile[(j + 1) % count]
            out = float(q[1] - p[1]) * side - float(q[0] - p[0]) * normal[k]  # right of a counter-clockwise side
            faces.add([rows[k, j], rows[k + 1, j], rows[k + 1, (j + 1) % count], rows[k, (j + 1) % count]], slot, out)
    if caps:
        faces.add(list(rows[0]), slot, -tangent[0])
        faces.add(list(rows[-1]), slot, tangent[-1])
    return rows


def _box(faces: Faces, centre: Floats, along: Floats, size: tuple[float, float], z0: float, z1: float, slot: int) -> None:
    """An upright box from ``z0`` to ``z1``, ``size`` (across, along) metres, turned to ``along`` (horizontal unit)."""
    across = np.array([-along[1], along[0]])
    ends = [centre + sa * across * size[0] / 2.0 + sb * along * size[1] / 2.0
            for sa, sb in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    faces.add([(*p, z1) for p in ends], slot, (0.0, 0.0, 1.0))
    faces.add([(*p, z0) for p in ends], slot, (0.0, 0.0, -1.0))
    for i in range(4):
        p, q = ends[i], ends[(i + 1) % 4]
        out = (p + q) / 2.0 - centre
        faces.add(((*p, z0), (*q, z0), (*q, z1), (*p, z1)), slot, (float(out[0]), float(out[1]), 0.0))


def _along(line: Floats, places: Floats) -> tuple[Floats, Floats]:
    """Points at ``places`` metres along a polyline, and the horizontal direction there."""
    steps = np.diff(line, axis=0)
    arc = np.concatenate([[0.0], np.cumsum(lengths_of(steps))])
    piece = np.clip(np.searchsorted(arc, places, side="right") - 1, 0, len(steps) - 1)
    share = (places - arc[piece]) / (arc[piece + 1] - arc[piece])
    points = line[piece] + share[:, None] * steps[piece]
    flat = steps[piece][:, :2]
    return points, flat / np.maximum(lengths_of(flat), 1e-12)[:, None]


def _length(line: Floats) -> float:
    return float(lengths_of(np.diff(line, axis=0)).sum())


def bridge(path: Sequence[Sequence[float]] | bpy.types.Object, *, width: float = 10.0, deck: float = 0.6,
           supports_every: float = 20.0, railing: bool = True, ground: Heightfield | None = None,
           name: str = "Bridge", part: str | None = None) -> bpy.types.Object:
    """
    A bridge along ``path``: a deck ``width`` wide and ``deck`` deep swept along it (its top on the
    path), piers every ``supports_every`` metres between its ends down to the ground (or z = 0),
    and railings 1 m tall along both edges (``shapes.railing``). Material slots
    ``AgentCity_concrete`` (deck and piers) and ``AgentCity_metal`` (railings); world-aligned UVs.
    Parts (``agent.parts``): ``deck`` (with the piers) and ``railing``, or every face ``part``.

    :param path: 3D points (world space) or a curve object; it must have two ends.
    :param width: The deck's width in metres.
    :param deck: The deck's depth in metres.
    :param supports_every: The piers' spacing in metres; each reaches the lowest ground under it,
        and none stands where the ground reaches the deck.
    :param railing: Add the railings.
    :param ground: The ground the piers stand on (``terrain.Heightfield``); None is z = 0.
    :param name: The object's name; Blender adds ``.001`` if it is taken.
    :param part: Put every face in this one part instead.
    :return: The new object, in the active collection.
    :raises TypeError: For arguments of the wrong type.
    :raises ValueError: For a path that loops, has two points in one place or a segment rising
        over 60 degrees, sizes not over 0, or over 200,000 piers or (with ``railing``) railing posts a side, one every 1.2 m.
    """
    line = _open_path(path)
    wide = number(width, "width", low=0.0, high=1000.0, above=True)
    thick = number(deck, "deck", low=0.0, high=100.0, above=True)
    every = number(supports_every, "supports_every", low=0.0, high=100_000.0, above=True)
    rails = flag(railing, "railing")
    sample = _sampler(_field(ground, "ground"))
    label = name_arg(name)
    own_part = None if part is None else check_name(part)
    total = _length(line)
    if total / every > _MOST_PIECES:
        raise ValueError(f"supports_every: {every:g} m along {total:g} m is over {_MOST_PIECES} piers")
    if rails and total / _POSTS > _MOST_PIECES:
        raise ValueError(f"path: {total:g} m of bridge needs over {_MOST_PIECES} railing posts a side (one every "
                         f"{_POSTS:g} m); give railing=False or build it in parts")
    faces = Faces()
    try:
        _ = _sweep(faces, np.array([(-wide / 2.0, -thick), (wide / 2.0, -thick), (wide / 2.0, 0.0), (-wide / 2.0, 0.0)]),
                   line, 0)
        places = np.arange(every, total - 1e-6, every)
        if len(places):
            points, along = _along(line, places)
            size = (wide * _PIER[0], _PIER[1])
            for point, direction in zip(points, along, strict=True):
                across = np.array([-direction[1], direction[0]])
                corners = np.array([point[:2] + sa * across * size[0] / 2.0 + sb * direction * size[1] / 2.0
                                    for sa in (-1.0, 1.0) for sb in (-1.0, 1.0)])
                base = float(sample(corners).min())  # down to the lowest ground under it: no corner hangs
                top = float(point[2]) - thick
                if base < top - 0.01:
                    _box(faces, point[:2], direction, size, base, top, 0)
        if rails:
            for sign in (-1.0, 1.0):
                edge = sweep_rows(np.array([(sign * (wide / 2.0 - _RAILING[1]), 0.0)]), line, False, up=_Z)[:, 0, :]
                temporary = make_railing(edge.tolist(), height=_RAILING[0], post_spacing=_POSTS, name=f"{label}_railing")
                _adopt(faces, temporary, 1)
    except BaseException:
        faces.free()
        raise
    created: list[bpy.types.Material] = []
    try:
        specs = [("AgentCity_concrete", _COLOURS["concrete"]), ("AgentCity_metal", _COLOURS["metal"])]
        made = faces.finish(label, materials(specs, created), bpy.context.collection)
    except BaseException:
        _remove([], created)
        raise
    return _stamped(made, ["deck", "railing"], own_part, created)


def _adopt(faces: Faces, obj: bpy.types.Object, slot: int) -> None:
    """An object's mesh added to ``faces`` in ``slot``; the object and its mesh are removed."""
    mesh = cast(bpy.types.Mesh, obj.data)
    before = len(faces.bm.faces)
    try:
        faces.bm.from_mesh(mesh)
    finally:
        bpy.data.objects.remove(obj)
        bpy.data.meshes.remove(mesh)
    faces.bm.faces.ensure_lookup_table()
    for k in range(before, len(faces.bm.faces)):
        faces.bm.faces[k].material_index = slot


def rail(path: Sequence[Sequence[float]] | bpy.types.Object, *, gauge: float = 1.435, sleeper_spacing: float = 0.6,
         ballast: bool = True, ground: Heightfield | None = None, name: str = "Rail",
         part: str | None = None) -> bpy.types.Object:
    """
    A railway track along ``path`` (the rails' foot, on the sleepers' tops): two flat-bottomed
    rails 0.172 m tall whose heads' inner faces are ``gauge`` apart, sleepers 2.6 x 0.25 x 0.2 m
    every ``sleeper_spacing`` metres along the path from its start, square to it, and a ballast bed
    under them (3.2 m wide on top, sloping 1.5 : 1 down to the ground, or 0.5 m deep without one).
    Material slots in ``RAIL_SLOTS`` order: ``AgentRail_rail``, ``AgentRail_sleeper``,
    ``AgentRail_ballast``; world-aligned UVs. Curves keep the gauge as well as the path is fine:
    give points a degree or two of turn apart.

    :param path: 3D points (world space) or a curve object; it must have two ends.
    :param gauge: The track's gauge in metres (1.435 is standard).
    :param sleeper_spacing: Metres between sleepers.
    :param ballast: Add the ballast bed.
    :param ground: The ground the bed stands on (``terrain.Heightfield``); None makes it 0.5 m deep.
    :param name: The object's name; Blender adds ``.001`` if it is taken.
    :param part: Put every face in this one part (``agent.parts``) instead of ``rail``, ``sleeper``
        and ``ballast``, by material slot.
    :return: The new object, in the active collection.
    :raises TypeError: For arguments of the wrong type.
    :raises ValueError: For a path that loops, has two points in one place or a segment rising
        over 60 degrees, a gauge or spacing not over 0, over 200,000 sleepers, or (with ``ballast``) over 500,000 places the bed is
        sampled at (every ``ground`` cell, or every 2 m without one).
    """
    line = _open_path(path)
    wide = number(gauge, "gauge", low=0.0, high=10.0, above=True)
    spacing = number(sleeper_spacing, "sleeper_spacing", low=0.0, high=1000.0, above=True)
    bed = flag(ballast, "ballast")
    field = _field(ground, "ground")
    label = name_arg(name)
    own_part = None if part is None else check_name(part)
    total = _length(line)
    if total / spacing > _MOST_PIECES:
        raise ValueError(f"sleeper_spacing: {spacing:g} m along {total:g} m is over {_MOST_PIECES} sleepers")
    step = _ballast_step(field)
    if bed and total / step > _MOST_STATIONS:
        raise ValueError(f"{'path' if field is None else 'ground'}: the ballast is sampled every {step:g} m, at over "
                         f"{_MOST_STATIONS} places along {total:g} m; give a coarser ground, a shorter path or ballast=False")
    faces = Faces()
    try:
        for sign in (-1.0, 1.0):
            centre = sign * (wide / 2.0 + _RAIL_HEAD)
            _ = _sweep(faces, _RAIL + np.array([centre, 0.0]), line, 0)
        points, along = _along(line, np.arange(0.0, total + 1e-9, spacing))
        for point, direction in zip(points, along, strict=True):
            _box(faces, point[:2], np.array([-direction[1], direction[0]]), (_SLEEPER[1], _SLEEPER[0]),
                 float(point[2]) - _SLEEPER[2], float(point[2]), 1)
        if bed:
            _ballast(faces, line, field)
    except BaseException:
        faces.free()
        raise
    created: list[bpy.types.Material] = []
    try:
        specs = [(f"AgentRail_{slot}", _COLOURS[slot]) for slot in RAIL_SLOTS]
        made = faces.finish(label, materials(specs, created), bpy.context.collection)
    except BaseException:
        _remove([], created)
        raise
    return _stamped(made, list(RAIL_SLOTS), own_part, created)


def _ballast_step(field: Heightfield | None) -> float:
    """Metres between the places the ballast bed is sampled at: a ground cell, else 2 m."""
    return 2.0 if field is None else field.cell_size


def _ballast(faces: Faces, line: Floats, field: Heightfield | None) -> None:
    """The bed under a track: its top just under the sleepers' tops, its sides sloping to the ground."""
    half, below, slope, depth = _BALLAST
    step = _ballast_step(field)
    fine = [line[0]]
    for a, b in itertools.pairwise(line):
        pieces = max(1, math.ceil(length_of(b - a) / step))
        fine += [a + (b - a) * (i / pieces) for i in range(1, pieces + 1)]
    top = sweep_rows(np.array([(-half, -below), (half, -below)]), np.array(fine), False, up=_Z)  # (stations, 2, 3)
    left, right = top[:, 0], top[:, 1]
    across = right[:, :2] - left[:, :2]
    across /= np.maximum(lengths_of(across), 1e-12)[:, None]
    sections = np.stack([_feet(field, left, -across, slope, depth), left, right,
                         _feet(field, right, across, slope, depth)], axis=1)  # (stations, 4, 3): foot, top, top, foot
    for k in range(len(sections) - 1):
        here, there, (x, y) = sections[k], sections[k + 1], across[k]
        for j, facing in ((0, (-x, -y, 0.5)), (1, (0.0, 0.0, 1.0)), (2, (x, y, 0.5))):
            faces.add([here[j], there[j], there[j + 1], here[j + 1]], 2, facing)


def _feet(field: Heightfield | None, edges: Floats, outs: Floats, slope: float, depth: float) -> Floats:
    """
    Where side slopes falling 1 in ``slope`` outward (``outs``, unit 2D) from ``edges`` (n, 3) first
    meet the ground, at least 0.05 m down: (n, 3). Without ground they end ``depth`` down.
    """
    levels = edges[:, 2]
    if field is None:
        drops = np.full(len(edges), depth)
    else:
        sample = _sampler(field)
        least = 0.05
        # Past ``reach`` every slope is under the lowest ground, so each meets it before there.
        reach = float((slope * (levels - float(field.data.min()))).max())
        span = max(reach - slope * least, 0.0) + field.cell_size
        count = min(_MOST_MARCH, max(2, math.ceil(span / (field.cell_size / 2.0)) + 1))
        ds = slope * least + np.linspace(0.0, span, count)
        drops = np.empty(len(edges))
        rows = max(1, _MOST_SAMPLES // count)
        for start in range(0, len(edges), rows):
            part = slice(start, start + rows)
            points = edges[part, None, :2] + outs[part, None, :] * ds[None, :, None]  # (rows, count, 2)
            over = levels[part, None] - ds[None, :] / slope - sample(points.reshape(-1, 2)).reshape(points.shape[:2])
            first = (over <= 0.0).argmax(axis=1)  # the first sample at or under the ground (the last always is)
            before = np.maximum(first - 1, 0)
            at = np.arange(len(first))
            high, low = over[at, before], over[at, first]
            t = np.where(first > 0, high / np.where(first > 0, high - low, 1.0), 0.0)
            drops[part] = (ds[before] + t * (ds[first] - ds[before])) / slope
    return np.column_stack([edges[:, :2] + outs * (drops * slope)[:, None], levels - drops])


# -- Buildings -----------------------------------------------------------------------------------


def _simple(poly: Floats) -> bool:
    count = len(poly)
    for i in range(count):
        a, b = poly[i], poly[(i + 1) % count]
        for j in range(i + 2, count - (1 if i == 0 else 0)):
            c, d = poly[j], poly[(j + 1) % count]
            side = [float((q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0]))
                    for p, q, r in ((c, d, a), (c, d, b), (a, b, c), (a, b, d))]
            if side[0] * side[1] < 0.0 and side[2] * side[3] < 0.0:
                return False
    return True


def _simplified(corners: Floats) -> Floats:
    """A lot's outline without corners that barely turn, its sides under 1.5 m merged where it stays simple."""
    points = [np.asarray(p, dtype=np.float64) for p in corners]
    while len(points) > 3:
        count = len(points)
        straight = None
        for i in range(count):
            before, after = points[i] - points[i - 1], points[(i + 1) % count] - points[i]
            sine = float(before[0] * after[1] - before[1] * after[0]) / (length_of(before) * length_of(after))
            if abs(sine) < math.sin(math.radians(2.0)) and float(before @ after) > 0.0:
                straight = i
                break
        if straight is not None:
            _ = points.pop(straight)
            continue
        lengths = [length_of(points[(i + 1) % count] - points[i]) for i in range(count)]
        shortest = int(np.argmin(lengths))
        if lengths[shortest] >= _LEAST_SIDE:
            break
        ends = (shortest, (shortest + 1) % count)
        losses = [abs(float((points[i][0] - points[i - 1][0]) * (points[(i + 1) % count][1] - points[i - 1][1])
                            - (points[i][1] - points[i - 1][1]) * (points[(i + 1) % count][0] - points[i - 1][0])))
                  for i in ends]  # the area each end's removal changes, twice over
        dropped = False
        for i in sorted(ends, key=lambda i: losses[ends.index(i)]):
            trial = points[:i] + points[i + 1:]
            poly = np.array(trial)
            area = 0.5 * float(np.sum(poly[:, 0] * following(poly[:, 1]) - following(poly[:, 0]) * poly[:, 1]))
            if area > 0.0 and _simple(poly):
                points = trial
                dropped = True
                break
        if not dropped:
            break
    return np.array(points)


def populate(lots: Sequence[Floats | Sequence[Sequence[float]]], *, style: str | Mapping[str, Any] = "VICTORIAN",
             floors: tuple[int, int] = (2, 6), seed: int = 0, heightfield: Heightfield | None = None,
             name: str = "Buildings") -> bpy.types.Collection:
    """
    A building on every lot: ``building.mass`` on its outline (corners that barely turn dropped,
    sides under 1.5 m merged), a seeded number of floors from ``floors``, each building's
    collection inside a new one. A lot ``building.mass`` refuses (too narrow for the style's
    facades) is skipped, and named with the reason in the record; any other failure removes
    everything this call made.

    :param lots: Outlines, (x, y) points each (``lots`` gives them), or level (x, y, z) points to
        set a building's ground height.
    :param style: A name in ``building.STYLES`` or a style dict.
    :param floors: The fewest and most floors, 1 to 200.
    :param seed: Picks each building's floors and seeds its facades.
    :param heightfield: The ground (``conform_terrain``'s): each building stands at the lowest
        ground under its lot's corners, so none hangs over a slope (the uphill side goes into
        it). None keeps each lot's own height: a level outline's z, else 0.
    :param name: The new collection's name; Blender adds ``.001`` if it is taken. Buildings are
        ``<name>_<lot>``.
    :return: A new collection, in the active collection, with a child collection per building and
        ``CITY_RECORD``: ``{"lots": count, "built": [lot index, ...], "skipped": [{"lot", "reason"}]}``.
    :raises TypeError: For arguments of the wrong type.
    :raises ValueError: For a lot that crosses itself or encloses nothing (naming it), a style
        without a floor height, over 50,000 lots, buildings whose facades would make over 4,000,000 m^2 in all (each lot's perimeter
        times its floors' height), floors out of order or range, or an unknown style.
    """
    if isinstance(lots, str | bytes) or not isinstance(cast(object, lots), Sequence | np.ndarray):
        raise TypeError(f"lots must be a list of outlines, not {shown(lots)}")
    if len(lots) > _MOST_BUILDINGS:
        raise ValueError(f"lots: {len(lots)} lots, over the {_MOST_BUILDINGS} one call builds on; populate them in parts")
    if isinstance(floors, str | bytes) or not isinstance(cast(object, floors), Sequence) or len(floors) != 2:
        raise TypeError(f"floors must be (fewest, most), not {shown(floors)}")
    fewest, most = (whole(value, f"floors[{k}]", low=1, high=200) for k, value in enumerate(floors))
    if fewest > most:
        raise ValueError(f"floors: the fewest ({fewest}) must not be over the most ({most})")
    storey = resolve(style).floor_height
    if storey is None:
        raise ValueError("style: it gives no floor_height, which populate builds every lot's floors with")
    chance = seeded(seed)
    parsed: list[tuple[Floats, float]] = []
    draws: list[tuple[int, int]] = []  # floors, facade seed
    wall = 0.0
    for k, lot in enumerate(lots):
        parsed.append(footprint(lot, f"lots[{k}]"))
        draws.append((chance.randint(fewest, most), chance.randrange(2**31)))
        corners = cast("list[tuple[float, float]]", parsed[-1][0].tolist())
        wall += sum(map(math.dist, corners, corners[1:] + corners[:1])) * draws[-1][0] * storey
        if wall > _MOST_WALL:
            raise ValueError(f"lots: buildings on the first {k + 1} of these {len(lots)} lots would already have {wall:.3g} m^2 "
                             f"of facade, over the {_MOST_WALL:.0f} one call builds; populate them in parts or give fewer floors")
    outlines = [corners for corners, _level in parsed]
    field = _field(heightfield, "heightfield")
    levels = [level for _corners, level in parsed] if field is None else \
        [float(_sampler(field)(corners).min()) for corners in outlines]
    label = name_arg(name)
    known = set(bpy.data.materials)
    parent = bpy.data.collections.new(label)
    built: list[int] = []
    skipped: list[dict[str, Any]] = []
    try:
        bpy.context.collection.children.link(parent)
        for k, (outline, (count, facades)) in enumerate(zip(outlines, draws, strict=True)):
            try:
                made = mass([(x, y, levels[k]) for x, y in _simplified(outline).tolist()], floors=count, style=style,
                            seed=facades, name=f"{label}_{k}")
            except ValueError as error:
                skipped.append({"lot": k, "reason": str(error)})
                continue
            parent.children.link(made)
            bpy.context.collection.children.unlink(made)
            built.append(k)
        parent[CITY_RECORD] = json.dumps({"lots": len(outlines), "built": built, "skipped": skipped})
    except BaseException:
        for child in list(parent.children):
            for obj in list(child.objects):
                data = obj.data
                bpy.data.objects.remove(obj)
                if isinstance(data, bpy.types.Mesh) and data.users == 0:
                    bpy.data.meshes.remove(data)
            bpy.data.collections.remove(child)
        bpy.data.collections.remove(parent)
        for material in set(bpy.data.materials) - known:
            bpy.data.materials.remove(material)
        raise
    return parent

