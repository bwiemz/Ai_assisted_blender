# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
A whole town in one call: roads, pavements, ground, houses, street trees and lamps.

``populate`` builds every lot a building of its own, which takes a third of a second and ten
thousand faces each. A street does not need that: houses of one builder repeat. ``town`` builds a
few different houses in the sizes its lots ask for and stands each on every lot of its size,
sharing the mesh, so a town of hundreds takes seconds and the memory of a dozen buildings.
"""

from __future__ import annotations

__all__ = ("TOWN_LAYOUTS", "TOWN_RECORD", "TOWN_ROOFS", "town", "town_trees")

import itertools
import json
import math
import random
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from typing import Any, cast

import bpy
import numpy as np
import numpy.typing as npt
from mathutils import Matrix

from .._numbers import number, shown, whole
from ..building import STYLES, mass
from ..building._plan import look_material, mark_slots, materials
from ..building.styles import Look, resolve
from ..parts import join, stamp
from ..schema import suggest
from ..shapes.core import flag
from .layout import blocks, lots
from .meshes import furniture, road_mesh
from .roads import Road, RoadGraph, road_network

Floats = npt.NDArray[np.float64]
_Size = tuple[int, int]  # a house's front and depth, in metres
_Spot = tuple[Floats, float, float]  # a house's front middle, the way it faces, the width there is for it

#: The custom property ``town`` puts on its collection: JSON ``{"lots", "houses", "models", "empty", "styles"}``.
TOWN_RECORD = "agent_town"
#: How a town's streets can run.
TOWN_LAYOUTS: tuple[str, ...] = ("GRID", "CROOKED", "RADIAL", "ORGANIC")
#: The roofs a town's houses take, by style.
TOWN_ROOFS: dict[str, tuple[str, ...]] = {name: tuple(style["roofs"]) for name, style in STYLES.items()}

_SIDEWALK, _CURB = 3.0, 0.15
_VERGE, _BELOW = 20.0, 0.03  # how far the land reaches past the roads, and how far under them it lies
_LEAST = (5, 6)  # the smallest house worth building: front, depth
_MOST = (18, 14)  # the largest
_MOST_SIDE = 2000.0
_MOST_HOUSES = 20_000
_STRETCH = 1.125  # the most a house is widened to meet its neighbour
_JOINED = 0.45  # an ORGANIC town's share of the roads between blocks to try leaving out
_BEND = 20.0  # metres: how long its streets run straight
_STREET_TREE = 5.5  # metres: a street tree is kept smaller than one in the open


def _name_in(value: object, what: str, known: Sequence[str]) -> str:
    if not isinstance(value, str) or value not in known:
        raise ValueError(f"{what}: unknown {shown(value)}{suggest(str(value), known)}; one of {', '.join(known)}")
    return value


def _room(lot: Floats, block: Floats, setback: float, gap: float) -> tuple[_Size, _Spot] | None:
    """The biggest house of whole metres that stands on a lot, ``setback`` in from its street, and where."""
    ends = np.roll(lot, -1, axis=0)
    middles = 0.5 * (lot + ends)
    starts, sides = block, np.roll(block, -1, axis=0) - block
    along = np.clip(((middles[:, None] - starts) * sides).sum(-1) / np.maximum((sides * sides).sum(-1), 1e-12), 0.0, 1.0)
    from_street = np.linalg.norm(middles[:, None] - starts - along[..., None] * sides, axis=-1).min(axis=1)
    lengths = np.linalg.norm(ends - lot, axis=1)
    streets = np.where((from_street < 0.01) & (lengths > 1e-6), lengths, 0.0)
    front = int(np.argmax(streets))
    if streets[front] < _LEAST[0]:
        return None
    across = (ends[front] - lot[front]) / lengths[front]
    inward = np.array([-across[1], across[0]])
    local = np.column_stack(((lot - lot[front]) @ across, (lot - lot[front]) @ inward))
    edges = np.roll(local, -1, axis=0) - local
    normals = np.column_stack((-edges[:, 1], edges[:, 0]))  # inward: the lots run counter-clockwise
    keep = np.linalg.norm(normals, axis=1) > 1e-9
    normals, limits = normals[keep], (normals[keep] * local[keep]).sum(axis=1)
    best: tuple[int, _Size, float, float] | None = None
    for depth in range(_MOST[1], _LEAST[1] - 1, -1):
        # The house's corners must be on the inner side of every side of the lot: bounds on x.
        needed = limits - normals[:, 1] * np.where(normals[:, 1] > 0.0, setback, setback + depth)
        steep = np.abs(normals[:, 0]) > 1e-9
        if (needed[~steep] > 1e-6).any():
            continue
        bounds = needed[steep] / normals[steep, 0]
        low = float(bounds[normals[steep, 0] > 0.0].max()) + 0.5 * gap
        high = float(bounds[normals[steep, 0] < 0.0].min()) - 0.5 * gap
        wide = min(_MOST[0], math.floor(high - low + 1e-6))
        if wide >= _LEAST[0] and (best is None or wide * depth > best[0]):
            best = (wide * depth, (wide, depth), low, high)
    if best is None:
        return None
    _area, (wide, depth), low, high = best
    place = lot[front] + 0.5 * (low + high) * across + setback * inward
    return (wide, depth), (place, math.atan2(float(across[1]), float(across[0])), high - low)


def _shared_sizes(wanted: Counter[_Size], most: int) -> dict[_Size, _Size]:
    """
    Each size -> the size built for it, of at most ``most``: the ones that together fill the lots
    best, each lot taking the largest that fits.
    """
    sizes = sorted(wanted)
    if not sizes:
        return {}
    front, depth = np.array(sizes).T
    count = np.array([wanted[size] for size in sizes])
    # What a lot of size i gains from a house of size j; standing at all is worth a small house more.
    gain = np.where((front <= front[:, None]) & (depth <= depth[:, None]), front * depth + 60, 0)
    held = np.zeros(len(sizes), dtype=gain.dtype)
    kept: list[int] = []
    for _ in range(min(most, len(sizes))):
        better = np.maximum(gain, held[:, None])
        best = int(np.argmax(count @ better))
        if (better[:, best] == held).all():
            break
        kept.append(best)
        held = better[:, best]
    best_of = np.array(kept)[np.argmax(gain[:, kept], axis=1)]
    return {size: sizes[best_of[i]] for i, size in enumerate(sizes) if held[i] > 0}


def _house(size: _Size, floors: int, style: str | Mapping[str, Any], roof: str, seed: int, name: str) -> bpy.types.Mesh:
    """One house as a single mesh: its front's middle at the origin, facing -Y."""
    wide, depth = size
    outline = [(-0.5 * wide, 0.0), (0.5 * wide, 0.0), (0.5 * wide, float(depth)), (-0.5 * wide, float(depth))]
    built = mass(outline, floors=floors, style=style, roof=roof, seed=seed, name=name)
    house = join(list(built.objects), name=name)
    mesh = cast(bpy.types.Mesh, house.data)
    mesh.name = name
    mark_slots(mesh)
    bpy.data.objects.remove(house)
    bpy.data.collections.remove(built)
    return mesh


def _ground(outlines: Sequence[Floats], x: float, y: float, look: Look | None, name: str, home: bpy.types.Collection
            ) -> bpy.types.Object:
    """The blocks' ground, level with the pavements, and the land round about, under the roads."""
    outlines = [*outlines, np.array([(-x, -y), (x, -y), (x, y), (-x, y)])]
    corners = np.concatenate(outlines)
    heights = np.full(len(corners), _CURB)
    heights[-4:] = -_BELOW
    mesh = bpy.data.meshes.new(name)
    first, faces = 0, []
    for outline in outlines:
        faces.append(list(range(first, first + len(outline))))
        first += len(outline)
    mesh.from_pydata(np.column_stack((corners, heights)).tolist(), [], faces)
    layer = mesh.uv_layers.new(name="UVMap")
    assert layer is not None
    layer.uv.foreach_set("vector", corners.astype(np.float32).ravel())  # one corner of a face to a vertex
    mesh.materials.append(look_material("yard", look, []))
    mark_slots(mesh)
    obj = bpy.data.objects.new(name, mesh)
    home.objects.link(obj)
    _ = stamp(obj, "ground")
    return obj


def _lamp(name: str) -> bpy.types.Object:
    """A street lamp, 4.6 m tall, its arm out over the road (-Y)."""
    points: list[tuple[float, float, float]] = []
    faces: list[tuple[int, ...]] = []
    slots: list[int] = []

    def box(low: tuple[float, float, float], high: tuple[float, float, float], slot: int) -> None:
        k = len(points)
        points.extend((x, y, z) for z in (low[2], high[2]) for x, y in (
            (low[0], low[1]), (high[0], low[1]), (high[0], high[1]), (low[0], high[1])))
        faces.extend(tuple(k + i for i in face) for face in (
            (0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)))
        slots.extend([slot] * 6)

    box((-0.11, -0.11, 0.0), (0.11, 0.11, 0.7), 0)
    box((-0.05, -0.05, 0.7), (0.05, 0.05, 4.5), 0)
    box((-0.04, -1.0, 4.5), (0.04, 0.05, 4.6), 0)
    box((-0.13, -1.25, 4.42), (0.13, -0.75, 4.5), 1)
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(points, [], faces)
    glow = bpy.data.materials.get("AgentCity_lamp")
    for each in materials([("AgentCity_metal", (0.25, 0.27, 0.3, 1.0)), ("AgentCity_lamp", (1.0, 0.86, 0.6, 1.0))], []):
        mesh.materials.append(each)
    if glow is None:  # made just now
        lit = mesh.materials[1]
        assert lit is not None
        shader: Any = next(node for node in cast(Any, lit.node_tree).nodes if node.bl_idname == "ShaderNodeBsdfPrincipled")
        shader.inputs["Emission Color"].default_value = (1.0, 0.86, 0.6, 1.0)
        shader.inputs["Emission Strength"].default_value = 1.5
    mesh.polygons.foreach_set("material_index", np.array(slots, dtype=np.int32))
    obj = bpy.data.objects.new(name, mesh)
    _ = stamp(obj, "lamp")
    return obj


def _tree(kind: str, name: str) -> bpy.types.Object:
    """A street tree of a kind, sharing the landscapes' model of it."""
    from ..landscape import plants  # the landscapes load with the first tree

    model = plants.models(kind).objects[0]
    mesh = cast(bpy.types.Mesh, model.data)
    obj = bpy.data.objects.new(name, mesh)
    tall = max(float(corner[2]) for corner in model.bound_box)
    obj.scale = (min(1.0, _STREET_TREE / tall),) * 3
    return obj


def town_trees() -> tuple[str, ...]:
    """The kinds of tree a town's streets can have."""
    from ..landscape import plants

    return plants.TREES


def town(size: Sequence[float] = (240.0, 200.0), *, layout: str = "GRID", block: Sequence[float] = (80.0, 60.0),
         frontage: float = 12.0, style: str | Mapping[str, Any] | Sequence[str | Mapping[str, Any]] = "VICTORIAN",
         floors: Sequence[int] = (2, 4), gap: float = 0.0,
         setback: float = 0.0, variety: int = 12, tree: str | None = "OAK", greenery: float = 0.5, lamps: bool = True,
         markings: bool = True, seed: int = 0, name: str = "Town") -> bpy.types.Collection:
    """
    A town centred on the origin, on flat ground: ``road_network``'s roads with their pavements and
    markings (``road_mesh``), the blocks' ground, a house on every lot (``lots``) with room for one,
    its front to the street, and trees and lamps along the pavements (``furniture``).

    The houses (``building.mass``, each one mesh) are ``variety`` different ones: every lot has its
    own object, to move or take away, sharing its mesh with the others like it.

    :param size: The roads' extent along x and y in metres, up to 2000 a side.
    :param layout: One of ``TOWN_LAYOUTS``: GRID, CROOKED (a grid whose crossings wander, as in an
        old town), RADIAL (rings and spokes) or ORGANIC (winding streets, some ending on another).
    :param block: A block's length and depth in metres, about.
    :param frontage: A lot's width along its street in metres, about.
    :param style: A name in ``building.STYLES``, or MIXED for all of them; that of a place's style (``agent.themes``;
        its ``town`` settings are for ``agent.create``, which gives them); a style dict; or a list of these,
        the ground in the first one's colours.
    :param floors: The fewest and most floors, 1 to 40.
    :param gap: Metres between neighbouring houses; at 0 they stand wall to wall, stretched up to an
        eighth to meet.
    :param setback: Metres of front garden between the pavement and the houses.
    :param variety: How many different houses to build, 1 to 64: each costs about a third of a second.
    :param tree: The street trees' kind (``landscape.plants.TREES``), or None.
    :param greenery: How much of the pavements' places for trees to fill, 0 to 1.
    :param lamps: Put street lamps along the pavements.
    :param markings: Paint lines on the streets.
    :param seed: Picks the streets' wander, the cuts between lots, the houses and the trees.
    :param name: The new collection's name; Blender adds ``.001`` if it is taken.
    :return: A new collection, in the active collection, with every object in it and ``TOWN_RECORD``:
        ``{"lots", "houses", "models", "empty"}`` (counts; ``empty`` lots had no room for a house) and ``styles``.
    :raises TypeError: For arguments of the wrong type.
    :raises ValueError: For an unknown name, a number out of range, or a town with no room for a
        block or over 20,000 lots. Nothing is left behind.
    """
    if isinstance(size, str) or not isinstance(cast(object, size), Sequence) or len(size) != 2:
        raise TypeError(f"size must be (length, depth), not {shown(size)}")
    if isinstance(block, str) or not isinstance(cast(object, block), Sequence) or len(block) != 2:
        raise TypeError(f"block must be (length, depth), not {shown(block)}")
    if isinstance(floors, str) or not isinstance(cast(object, floors), Sequence) or len(floors) != 2:
        raise TypeError(f"floors must be (fewest, most), not {shown(floors)}")
    if not isinstance(cast(object, name), str) or not name:
        raise TypeError(f"name must be a non-empty string, not {shown(name)}")
    long, deep = (number(value, f"size[{k}]", low=20.0, high=_MOST_SIDE) for k, value in enumerate(size))
    kind = _name_in(layout, "layout", TOWN_LAYOUTS)
    looks: list[str | Mapping[str, Any]] = [*STYLES] if style == "MIXED" else [style] if isinstance(
        style, str | Mapping) else list(style)
    if not looks:
        raise ValueError("style: no styles given")
    chosen = [resolve(look) for look in looks]  # and each is a style
    roofs = [each.roofs or ("FLAT",) for each in chosen]
    fewest, most = (whole(value, f"floors[{k}]", low=1, high=40) for k, value in enumerate(floors))
    if fewest > most:
        raise ValueError(f"floors: the fewest ({fewest}) must not be over the most ({most})")
    between = number(gap, "gap", low=0.0, high=20.0)
    back = number(setback, "setback", low=0.0, high=20.0)
    wide = number(frontage, "frontage", low=5.0, high=100.0)
    different = whole(variety, "variety", low=1, high=64)
    green = number(greenery, "greenery", low=0.0, high=1.0)
    planted = None if tree is None else _name_in(tree, "tree", town_trees())
    lines = flag(markings, "markings")
    start = whole(seed, "seed", low=0)
    ground = chosen[0].picked(start)

    graph = road_network((-0.5 * long, -0.5 * deep, 0.5 * long, 0.5 * deep), seed=start,
                         kind="RADIAL" if kind == "RADIAL" else "GRID", jitter=0.22 if kind == "CROOKED" else 0.0,
                         block=(float(block[0]), float(block[1])))
    if kind == "ORGANIC":
        graph = _winding(graph, (float(block[0]), float(block[1])), random.Random(start))
    outlines = blocks(graph, sidewalk=_SIDEWALK) if graph.edges else []
    if not outlines:
        raise ValueError("size: no block fits between the roads; give a larger town or smaller blocks")
    chance = random.Random(start)
    count, spots = 0, cast("list[tuple[_Size, _Spot]]", [])
    for k, outline in enumerate(outlines):
        try:
            cut = lots(outline, frontage=wide, seed=start + k)
        except ValueError:  # bent into a shape that cannot be cut: a green
            continue
        count += len(cut)
        if count > _MOST_HOUSES:
            raise ValueError(f"size: over {_MOST_HOUSES} lots; give a smaller town or a wider frontage")
        spots += [spot for lot in cut if (spot := _room(lot, outline, back, between)) is not None]
    sizes = Counter(size for size, _spot in spots)
    shared = _shared_sizes(sizes, max(1, (different + 1) // 2))

    from ..landscape._make import all_or_nothing

    with all_or_nothing():
        home = bpy.data.collections.new(name)
        bpy.context.collection.children.link(home)
        prefix = home.name
        _ = _ground(outlines, 0.5 * long + _VERGE, 0.5 * deep + _VERGE, ground.get("yard"), f"{prefix} Ground", home)
        streets: defaultdict[_Size, list[_Spot]] = defaultdict(list)
        for size_wanted, spot in spots:
            if size_wanted in shared:
                streets[shared[size_wanted]].append(spot)
        places = sum(map(len, streets.values()))
        # Each size gets one model, then more by how many lots take it.
        share = {key: 1 for key in streets}
        for _ in range(different - len(streets)):
            most_repeated = max(streets, key=lambda key: (len(streets[key]) / share[key], key))
            if len(streets[most_repeated]) <= share[most_repeated]:
                break
            share[most_repeated] += 1
        # The houses are joined while the town is still empty: each join has Blender look at all there is.
        models: dict[_Size, list[bpy.types.Mesh]] = {}
        made, span = 0, most - fewest + 1
        for key in sorted(streets):
            models[key] = []
            for _ in range(share[key]):
                look, tops = looks[made % len(looks)], roofs[made % len(looks)]
                tall = fewest + (made % span if different >= span else chance.randrange(span))
                models[key].append(_house(key, tall, look, tops[chance.randrange(len(tops))],
                                          chance.randrange(2**31), f"{prefix} House {made}"))
                made += 1
        for obj, on in zip(road_mesh(graph, sidewalk=_SIDEWALK, curb=_CURB, markings=lines, name=f"{prefix} Roads"),
                           (("street",), ("pavement", "pavement"), ()), strict=False):
            paved = cast(bpy.types.Mesh, obj.data)
            for index, slot in enumerate(on):  # a style's paving goes for the kerbs too
                if slot in ground:
                    paved.materials[index] = look_material(slot, ground[slot], [])
            mark_slots(paved)
            _move(obj, home)

        for key in sorted(streets):
            order: list[bpy.types.Mesh] = []
            last: bpy.types.Mesh | None = None
            for place, facing, room in streets[key]:
                if not order:  # a shuffled round of the models, so neighbours differ
                    order = chance.sample(models[key], len(models[key]))
                    if len(order) > 1 and order[-1] == last:
                        order.reverse()
                last = order.pop()
                obj = bpy.data.objects.new(f"{prefix} House", last)
                stretch = 1.0 if between > 0.0 else min(room / key[0], _STRETCH)  # a terrace's houses meet
                obj.matrix_world = (Matrix.Translation((float(place[0]), float(place[1]), _CURB))
                                    @ Matrix.Rotation(facing, 4, 'Z') @ Matrix.Diagonal((stretch, 1.0, 1.0, 1.0)))
                home.objects.link(obj)

        props: dict[str, bpy.types.Object] = {}
        rules: dict[str, dict[str, Any]] = {}
        if lamps:
            props["lamp"], rules["lamp"] = _lamp(f"{prefix} Lamp"), {"spacing": 26.0, "offset": 0.5}
        if planted is not None and green > 0.0:
            props["tree"] = _tree(planted, f"{prefix} Tree")
            rules["tree"] = {"spacing": 9.0, "offset": 1.1, "chance": green}
        if props:
            _furnish(graph, props, rules, start, home)
        home[TOWN_RECORD] = json.dumps({"lots": count, "houses": places, "models": made, "empty": count - places,
                                        "styles": [each.name for each in chosen]})
    return home


def _furnish(graph: RoadGraph, props: dict[str, bpy.types.Object], rules: dict[str, dict[str, Any]], seed: int,
             home: bpy.types.Collection) -> None:
    """Stand the props along the pavements, in a collection of their own; where a lamp and a tree would
    crowd each other, the lamp stays."""
    placed = furniture(graph, props, rules=rules, curb=_CURB, seed=seed, name=f"{home.name} Street")
    bpy.context.collection.children.unlink(placed)
    home.children.link(placed)
    if len(props) > 1:
        lamp = props["lamp"].data
        found = list(placed.objects)
        lit = np.array([obj.data == lamp for obj in found], dtype=np.bool_)
        places = np.array([obj.location[:2] for obj in found]).reshape(-1, 2)
        crowded: list[bpy.types.ID] = []
        for k in np.flatnonzero(~lit):
            if lit.any() and float(np.abs(places[lit] - places[k]).sum(axis=1).min()) < 3.0:
                crowded.append(found[k])
        bpy.data.batch_remove(crowded)
    for prop in props.values():
        bpy.data.objects.remove(prop)


def _winding(graph: RoadGraph, block: tuple[float, float], chance: random.Random) -> RoadGraph:
    """A grid of roads made into winding streets: some blocks joined to the one beside, which leaves
    streets that end on another, and all of it bent by slow waves."""
    nodes = graph.nodes
    # The two blocks by a road are known by the sides of it they are on: their middles, about.
    across: dict[int, tuple[tuple[int, int], tuple[int, int]]] = {}
    origin = nodes.min(axis=0)
    apart = np.array([np.diff(np.unique(np.round(nodes[:, k], 3))).min() for k in (0, 1)])
    end = np.round((nodes.max(axis=0) - origin) / apart).astype(int)
    for k, road in enumerate(graph.edges):
        a, b = (np.round((nodes[n] - origin) / apart).astype(int) for n in (road.a, road.b))
        low = np.minimum(a, b)
        side = 1 if a[0] != b[0] else 0  # the way across it
        if 0 < low[side] < end[side]:
            beside = low.copy()
            beside[side] -= 1
            across[k] = (int(low[0]), int(low[1])), (int(beside[0]), int(beside[1]))
    order = list(across)
    chance.shuffle(order)
    joined: set[tuple[int, int]] = set()
    gone: set[int] = set()
    for k in order[:round(_JOINED * len(order))]:
        if not joined.intersection(across[k]):  # two blocks at most, so every street leads on
            joined.update(across[k])
            gone.add(k)

    points = [(float(node[0]), float(node[1])) for node in nodes]
    roads: list[Road] = []
    for k, road in enumerate(graph.edges):
        if k in gone:
            continue
        a, b = np.array(points[road.a]), np.array(points[road.b])
        parts = max(1, round(float(np.linalg.norm(b - a)) / _BEND))
        chain = [road.a]
        for part in range(1, parts):
            between = a + (b - a) * part / parts
            chain.append(len(points))
            points.append((float(between[0]), float(between[1])))
        chain.append(road.b)
        roads += [Road(u, v, road.width, road.klass) for u, v in itertools.pairwise(chain)]
    co = np.array(points, dtype=np.float64)
    moved = co.copy()
    for wave, slope in ((3.4, 0.24), (2.1, 0.16)):  # in blocks; how steeply each bends the streets
        for k in (0, 1):
            angle, phase = chance.uniform(0.0, 2.0 * math.pi), chance.uniform(0.0, 2.0 * math.pi)
            turn = 2.0 * math.pi / (wave * 0.5 * (block[0] + block[1]))
            moved[:, k] += slope / turn * np.sin(turn * (co @ (math.cos(angle), math.sin(angle))) + phase)
    size, span = co.max(axis=0) - co.min(axis=0), moved.max(axis=0) - moved.min(axis=0)
    return RoadGraph((moved - moved.min(axis=0) - 0.5 * span) * size / span, roads)  # as large as it was


def _move(obj: bpy.types.Object, home: bpy.types.Collection) -> None:
    """Put an object in ``home`` alone."""
    for used in obj.users_collection:
        if used != home:
            used.objects.unlink(obj)
    if obj.name not in home.objects:
        home.objects.link(obj)
