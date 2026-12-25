# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Buildings from footprints: ``mass`` stands a facade on every side of a footprint, dresses its
corners and puts a roof on top.
"""

from __future__ import annotations

__all__ = ("BUILDING_RECORD", "ROOF_KINDS", "mass")

import json
import math
import re
from collections.abc import Mapping, Sequence
from typing import Any, cast

import bpy
import numpy as np
from mathutils import Matrix

from .._numbers import number, seeded, whole
from ..parts import check_name, stamp
from ..shapes import roof as shapes_roof
from ..shapes.architecture import gable_ends
from ..shapes.core import choice, name_arg
from ._plan import (
    TEXEL_DENSITY,
    TEXTURE_SIZE,
    Faces,
    Floats,
    inset,
    look_material,
    mark_slots,
    named,
    slot_materials,
)
from ._plan import footprint as outline_of
from .facade import RECORD, WALL_DEPTH, cornice_profile, eave_profile, facade
from .styles import ROOFS, Look, Style, resolve

#: The roofs ``mass`` puts on (``styles.ROOFS``).
ROOF_KINDS: tuple[str, ...] = ROOFS
#: The custom property on a building's collection: its footprint, floors, style, roof and parts (JSON).
BUILDING_RECORD = "agent_building"

_MOST_FLOORS = 200
_MOST_WALL = 4_000_000.0  # square metres of facade one call builds (about 50 million triangles)
_OVERHANG = {"GABLE": 0.3, "HIP": 0.3, "MANSARD": 0.1}  # metres: a MANSARD's eaves run on down its steep slope
_PITCH = 35.0  # GABLE and HIP roofs' pitch (``shapes.roof``'s default)
_PARAPET = 0.9  # a FLAT roof's parapet's height (it is as thick as the walls)
_COPING = (0.05, 0.1)  # its coping: how far it comes out each side, its height
_DECK = 0.1  # a FLAT roof's deck's thickness
_QUOIN = (0.45, 0.25, 0.3, 0.03, 0.04)  # a long and a short block, a course's height, the joint, how far out
_PILLAR = (0.3, 0.12)  # a corner pilaster's width along each side, how far out
_METRES = re.compile(r"\s*(~?)(\d+(?:\.\d*)?|\.\d+)m\s*")


def _restoreyed(rules: Mapping[str, Any], old: float, new: float) -> dict[str, Any]:
    """``rules`` with every split part sized exactly ``old`` metres (fixed or repeated) sized ``new``."""
    found: dict[str, Any] = {}
    for name, rule in rules.items():
        parts = rule.get("parts") if isinstance(rule, Mapping) else None
        if isinstance(parts, Sequence) and not isinstance(parts, str | bytes):
            changed: list[object] = []
            for part in parts:
                size = part.get("size") if isinstance(part, Mapping) else None
                matched = _METRES.fullmatch(size) if isinstance(size, str) else None
                if matched is not None and abs(float(matched.group(2)) - old) < 1e-9:
                    exact = np.format_float_positional(new, trim="-")  # rounded, 20 floors could fit only 19
                    part = {**cast(Mapping[str, object], part), "size": f"{matched.group(1)}{exact}m"}
                changed.append(part)
            rule = {**cast(Mapping[str, object], rule), "parts": changed}
        found[name] = rule
    return found


def _cap(style: Style, rules: Mapping[str, Any]) -> float:
    """The metres a facade has above its floors: its start rule's fixed parts that are not floors (a parapet)."""
    start = rules.get(style.start)
    parts = start.get("parts") if isinstance(start, Mapping) and start.get("split") == "Y" else None
    if not isinstance(parts, Sequence) or isinstance(parts, str | bytes):
        return 0.0
    total = 0.0
    for part in parts:
        if not isinstance(part, Mapping):
            continue
        size, rule = part.get("size"), part.get("rule")
        matched = _METRES.fullmatch(size) if isinstance(size, str) else None
        if matched is not None and not matched.group(1) and isinstance(rule, str) and rule not in style.floor_rules:
            total += float(matched.group(2))
    return total


def _placed(a: Floats, b: Floats, level: float) -> Matrix:
    """A facade's matrix: its x along a -> b, its face (-Y) out of a counter-clockwise footprint."""
    u = (b - a) / float(np.linalg.norm(b - a))
    return Matrix(((u[0], -u[1], 0.0, a[0]), (u[1], u[0], 0.0, a[1]), (0.0, 0.0, 1.0, level), (0.0, 0.0, 0.0, 1.0)))


def _corner_block(faces: Faces, c: Floats, back: Floats, ahead: Floats, lengths: tuple[float, float], out: float,
                  z0: float, z1: float) -> None:
    """A block wrapping a convex corner ``c``: ``lengths`` back along the side before and ahead along the one after."""
    n1 = np.array([back[1], -back[0]])  # the sides' outward normals (``back`` and ``ahead`` point along the outline)
    n2 = np.array([ahead[1], -ahead[0]])
    tip = c + out * (n1 + n2) / (1.0 + float(np.dot(n1, n2)))
    outline = np.array([c - back * lengths[0], c - back * lengths[0] + n1 * out, tip, c + ahead * lengths[1] + n2 * out,
                        c + ahead * lengths[1], c])
    faces.prism(outline, z0, z1, 1)


def _dressed(faces: Faces, corner: Floats, back: Floats, ahead: Floats, room: float, level: float, height: float,
             dressing: str, *, courses: int = 0) -> None:
    """
    A convex corner's dressing from ``level`` up.

    :param back, ahead: The ways the sides before and after it run, along the outline.
    :param room: The most it may take of each side.
    :param courses: How many courses of quoins; 0 for as many as have about their usual height.
    """
    if dressing == "NONE":
        return
    if dressing == "PILLAR":
        width, out = _PILLAR
        _corner_block(faces, corner, back, ahead, (min(width, room), min(width, room)), out, level, level + height)
        return
    long, short, course, joint, out = _QUOIN
    rows = courses or max(1, round(height / course))
    step = height / rows
    for row in range(rows):
        sizes = (long, short) if row % 2 == 0 else (short, long)
        _corner_block(faces, corner, back, ahead, (min(sizes[0], room), min(sizes[1], room)), out,
                      level + row * step + joint / 2.0, level + (row + 1) * step - joint / 2.0)


def _corners(faces: Faces, corners: Floats, level: float, height: float, dressing: str) -> None:
    edges = np.roll(corners, -1, axis=0) - corners
    lengths = np.linalg.norm(edges, axis=1)
    unit = edges / lengths[:, None]
    for k in range(len(corners)):
        back, ahead = unit[k - 1], unit[k]
        if back[0] * ahead[1] - back[1] * ahead[0] <= 1e-9:
            continue  # a concave (or straight) corner: nothing to wrap
        _dressed(faces, corners[k], back, ahead, 0.45 * min(float(lengths[k - 1]), float(lengths[k])), level, height, dressing)


#: The bands turned round a building's convex corners: terminal -> its profile (as (y, z), clockwise).
_TURNED = {"CORNICE": cornice_profile, "EAVE": eave_profile}


def _turned(faces: Faces, corner: Floats, back: Floats, ahead: Floats, rule: str, z0: float, height: float) -> None:
    """A band (one of ``_TURNED``) from ``z0`` up, turned round a convex corner through its mitre."""
    n1, n2 = np.array([back[1], -back[0]]), np.array([ahead[1], -ahead[0]])
    directions = (n1, (n1 + n2) / (1.0 + float(np.dot(n1, n2))), n2)  # out of the side before, the mitre, the side after
    profile = _TURNED[rule](height)
    points: list[tuple[float, float, float]] = []
    rows: list[list[int]] = [[], [], []]  # each row's point for each of the profile's
    for p, z in profile:
        if p == 0.0:  # on the wall: the corner itself, one point for all three rows
            points.append((float(corner[0]), float(corner[1]), z0 + z))
            for row in rows:
                row.append(len(points) - 1)
            continue
        for row, d in zip(rows, directions, strict=True):
            out = corner - d * p
            row.append(len(points))
            points.append((float(out[0]), float(out[1]), z0 + z))
    polygons = [rows[0], rows[2]]  # the ends, against each facade's own band
    for r in range(2):
        for j in range(len(profile)):
            j1 = (j + 1) % len(profile)
            around = list(dict.fromkeys((rows[r][j], rows[r + 1][j], rows[r + 1][j1], rows[r][j1])))
            if len(around) >= 3:  # a side on the wall has none: the band turns on the corner
                polygons.append(around)
    faces.solid(points, polygons, 1)


def _bands(side: bpy.types.Object, x: float) -> set[tuple[str, float, float]]:
    """The bands of a facade that reach ``x`` along it, one of its ends: each its rule, bottom and height."""
    cells = cast(list[dict[str, Any]], json.loads(str(side[RECORD]))["cells"])
    return {(str(c["rule"]), round(float(c["y"]), 6), round(float(c["h"]), 6)) for c in cells if c["rule"] in _TURNED
            and min(abs(float(c["x"]) - x), abs(float(c["x"]) + float(c["w"]) - x)) < 1e-6}


def _cornice_corners(faces: Faces, corners: Floats, sides: Sequence[bpy.types.Object], level: float) -> None:
    """
    At each convex corner, the cornices and eaves both facades end in there turned round it:
    their profile swept from one facade's end to the other's start through the mitre.
    """
    count = len(corners)
    edges = np.roll(corners, -1, axis=0) - corners
    lengths = np.linalg.norm(edges, axis=1)
    unit = edges / lengths[:, None]
    bands: list[set[tuple[str, float, float]]] = []
    for k, side in enumerate(sides):
        bands += [_bands(side, 0.0), _bands(side, float(lengths[k]))]
    for k in range(count):
        back, ahead = unit[k - 1], unit[k]
        if back[0] * ahead[1] - back[1] * ahead[0] <= 1e-9:
            continue  # at a concave corner the cornices run into each other, a mitre of their own
        for rule, y, h in sorted(bands[2 * ((k - 1) % count) + 1] & bands[2 * k]):
            _turned(faces, corners[k], back, ahead, rule, level + y, h)


def _gables(faces: Faces, corners: Floats, base: float) -> None:
    """
    The walls filling a GABLE roof's open ends: triangles as thick as the walls under them.
    """
    for a, b in gable_ends(cast(list[list[float]], corners.tolist()), _OVERHANG["GABLE"]):
        length = float(np.linalg.norm(b - a))
        rise = 0.5 * length * math.tan(math.radians(_PITCH))
        inward = np.array((a[1] - b[1], b[0] - a[0])) / length * WALL_DEPTH  # left of a counter-clockwise side
        triangle = [(a, base), (b, base), ((a + b) / 2.0, base + rise)]
        points = [(*map(float, at + shift), z) for shift in (np.zeros(2), inward) for at, z in triangle]
        faces.solid(points, [[0, 1, 2], [3, 4, 5], [0, 1, 4, 3], [1, 2, 5, 4], [2, 0, 3, 5]], 0)


def _flat(faces: Faces, corners: Floats, base: float, cap: float) -> None:
    """
    A FLAT roof: a deck from ``base`` up, inside the facades' walls; when the facades end at the
    deck (``cap`` 0, else they are their own parapet), a parapet as thick as the walls under a
    coping, which comes out past it each side (only outward on a footprint with no room inside).
    Each a closed solid.
    """
    inner = inset(corners, WALL_DEPTH)
    faces.prism(inner, base, base + _DECK, 2)
    if cap == 0.0:
        out, height = _COPING
        faces.prism(corners, base, base + _PARAPET, 0, hole=inner)
        try:
            hole = inset(corners, WALL_DEPTH + out)
        except ValueError:  # a footprint the deck fits but the coping's inner overhang does not
            hole = inner
        faces.prism(inset(corners, -out), base + _PARAPET, base + _PARAPET + height, 1, hole=hole)


def _covering(corners: Floats, kind: str, base: float, cap: float, looks: Mapping[str, Look], name: str, part: str
              ) -> bpy.types.Object:
    """
    A building's roof, one of ``ROOF_KINDS``, on its outline at ``base``, as an object of its own.

    :param cap: How far the facades go on above it (``_flat``).
    """
    roofing = look_material("roof", looks.get("roof"), [])
    if kind == "FLAT":
        faces = Faces()
        try:
            _flat(faces, corners, base, cap)
        except BaseException:
            faces.free()
            raise
        made = faces.finish(name, [*slot_materials([], looks)[:2], roofing], bpy.context.collection, weld=False)
        _ = stamp(made, part)
    else:
        made = shapes_roof([(float(x), float(y), base) for x, y in corners], kind=kind, overhang=_OVERHANG[kind], name=name,
                           uv_scale=TEXEL_DENSITY / TEXTURE_SIZE, part=part)
        cast(bpy.types.Mesh, made.data).materials.append(roofing)
    mark_slots(cast(bpy.types.Mesh, made.data))
    return made


def mass(footprint: Sequence[Sequence[float]], *, floors: int, floor_height: float | None = None,
         style: str | Mapping[str, Any] = "VICTORIAN", roof: str = "FLAT", seed: int = 0,
         name: str = "Building", part: str | None = None) -> bpy.types.Collection:
    """
    Build a building on a footprint: a ``facade`` on each side (its x along the side, its face
    out), the sides' ends meeting at the footprint's corners, their walls' backs mitred to meet
    there too; the style's corner dressing (quoins or a pilaster) round each convex corner; a
    roof at the top of the floors. Every object is closed (Gate 1's ``manifold``).

    The facades are ``floors`` x ``floor_height`` tall plus whatever their start rule has above
    the floors (MODERN's parapet). A ``floor_height`` other than the style's resizes the rules'
    parts sized exactly the style's floor height, so the facades keep ``floors`` floors.

    :param footprint: The outline, counter-clockwise or not, as (x, y) points or level
        (x, y, z) points to set the ground's height. Any outline that does not cross itself
        for FLAT and HIP; GABLE also needs an end between two parallel sides, and MANSARD a
        rectangle or regular polygon.
    :param floors: How many floors, 1 to 200.
    :param floor_height: A floor's height in metres; None takes the style's.
    :param style: A name in ``STYLES``, that of a place's style (``agent.themes``) or a style dict (see ``facade``).
    :param roof: One of ``ROOF_KINDS``: FLAT (a deck inside the walls, with a parapet and
        coping when the facades have none), GABLE (with its end walls filled; on an L or a T, one at each
        end), HIP or MANSARD.
    :param seed: Seeds each side's facade (each side gets its own), and picks among a style's several ``colours``.
    :param name: The collection's name; Blender adds ``.001`` if it is taken. Its objects are
        ``<collection>_facade_<side>``, ``<collection>_roof`` and ``<collection>_corners`` (the
        collection's name cut where they would pass Blender's 255 bytes).
    :param part: One part (``agent.parts``) for every face of every object; by default the
        facades' own parts, ``roof`` on the roof and ``trim`` on the corners.
    :return: A new collection, in the active collection, holding the building's objects, with
        ``BUILDING_RECORD``: ``{"footprint", "level", "floors", "floor_height", "height", "style",
        "roof", "seed"}``.
    :raises TypeError: For arguments of the wrong type.
    :raises ValueError: For a footprint that crosses itself or encloses nothing, a roof its
        footprint cannot take, a style without a floor height when none is given, a side too
        short for its facade's rules (naming the rule), or facades over 4,000,000 m^2 in all (its
        perimeter times their height). Nothing is left behind.
    """
    corners, level = outline_of(footprint)
    count = whole(floors, "floors", low=1, high=_MOST_FLOORS)
    own_part = None if part is None else check_name(part)
    chosen = resolve(style)
    kind = cast(str, choice(roof, "roof", ROOF_KINDS))
    if floor_height is None:
        if chosen.floor_height is None:
            raise ValueError("floor_height: the style gives none; pass floor_height")
        storey = chosen.floor_height
    else:
        storey = number(floor_height, "floor_height", low=0.0, above=True)
    seeds = seeded(seed)
    label = name_arg(name)
    rules = chosen.rules
    if chosen.floor_height is not None and abs(storey - chosen.floor_height) > 1e-9:
        rules = _restoreyed(rules, chosen.floor_height, storey)
    cap = _cap(chosen, rules)
    top = count * storey
    perimeter = float(np.linalg.norm(np.roll(corners, -1, axis=0) - corners, axis=1).sum())
    if perimeter * (top + cap) > _MOST_WALL:
        raise ValueError(f"footprint: its {perimeter:.4g} m of sides, {count} floors ({top + cap:.4g} m) tall, make "
                         f"{perimeter * (top + cap):.3g} m^2 of facade, over the {_MOST_WALL:.0f} one call builds; give "
                         "fewer floors or a smaller footprint")
    looks = chosen.picked(seed)  # one look for all its sides
    sides = {"name": chosen.name, "start": chosen.start, "rules": rules, "floor_height": storey,
             "floor_rules": list(chosen.floor_rules), "corner": chosen.corner, "colours": looks}
    known = set(bpy.data.materials.keys())
    created: list[bpy.types.Object] = []
    collection = bpy.data.collections.new(label)
    try:
        bpy.context.collection.children.link(collection)
        prefix = collection.name

        def adopt(obj: bpy.types.Object) -> bpy.types.Object:
            created.append(obj)
            collection.objects.link(obj)
            for owner in list(obj.users_collection):
                if owner != collection:
                    owner.objects.unlink(obj)
            return obj

        # The roof first: it refuses a footprint it cannot take before anything else is built.
        made_materials: list[bpy.types.Material] = []
        _ = adopt(_covering(corners, kind, level + top, cap, looks, named(prefix, "_roof"), own_part or "roof"))
        # Each corner's mitre: how far the walls' backs stop short of it (convex) or run past it (concave).
        unit = np.roll(corners, -1, axis=0) - corners
        unit /= np.linalg.norm(unit, axis=1)[:, None]
        before = np.roll(unit, 1, axis=0)
        mitres = WALL_DEPTH * np.tan(np.arctan2(before[:, 0] * unit[:, 1] - before[:, 1] * unit[:, 0],
                                                np.sum(before * unit, axis=1)) / 2.0)
        placed: list[bpy.types.Object] = []
        for k in range(len(corners)):
            a, b = corners[k], corners[(k + 1) % len(corners)]
            side = adopt(facade(float(np.linalg.norm(b - a)), top + cap, style=sides, seed=seeds.randrange(2**31),
                                name=named(prefix, f"_facade_{k}"), part=own_part,
                                ends=(float(mitres[k]), float(mitres[(k + 1) % len(corners)]))))
            side.matrix_world = _placed(a, b, level)
            placed.append(side)
        dressing = Faces()
        try:
            _corners(dressing, corners, level, top + cap, chosen.corner)
            _cornice_corners(dressing, corners, placed, level)
            if kind == "GABLE":
                _gables(dressing, corners, level + top)
        except BaseException:
            dressing.free()
            raise
        if len(dressing.bm.faces):
            dressed = dressing.finish(named(prefix, "_corners"), slot_materials(made_materials, looks)[:2],
                                      collection, weld=False)
            created.append(dressed)
            mark_slots(cast(bpy.types.Mesh, dressed.data))
            _ = stamp(dressed, own_part or "trim")
        else:
            dressing.free()
        collection[BUILDING_RECORD] = json.dumps({
            "footprint": corners.tolist(), "level": level, "floors": count, "floor_height": storey,
            "height": top + cap, "style": chosen.name, "roof": kind, "seed": seed})
    except BaseException:
        for obj in created:
            data = obj.data
            bpy.data.objects.remove(obj)
            if isinstance(data, bpy.types.Mesh) and data.users == 0:
                bpy.data.meshes.remove(data)
        bpy.data.collections.remove(collection)
        for material_name in set(bpy.data.materials.keys()) - known:
            bpy.data.materials.remove(bpy.data.materials[material_name])
        raise
    return collection
