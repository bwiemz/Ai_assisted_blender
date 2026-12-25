# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Buildings put together from pieces they share: ``modular`` builds one, ``pieces`` lays all those of a
style side by side. (``agent.kit`` has plain walls, floors and stairs, to put on a grid yourself.)

A style's rules (``building.styles``) already cut a facade into storeys and those into bays. A piece
is one storey tall and one bay wide, cut by the same rules, so any style there is, a place's too,
gives a set of them. A building is then a grid of objects that share the pieces' meshes:

- Many buildings, of any size and height, take the memory of one set, and export as instances.
- Changing a piece's mesh changes it in every building of the file. A new building takes the changed
  piece as well.

What does not repeat is made for its building alone: the roof, and a GABLE's end walls.

The first and the last piece of a side are their own meshes: their walls' backs are mitred to meet the
next side's, and they have what the rules put at the ends of a storey (the last post of a row).
Outlines must have right angles, and are fitted to whole bays.

Typical use::

    block = agent.building.modular([(0, 0), (12, 0), (12, 9), (0, 9)], floors=4, style="ART_DECO")
    all_of_them = agent.building.pieces("ART_DECO")
"""

from __future__ import annotations

__all__ = ("MODULE_RECORD", "modular", "pieces")

import hashlib
import json
import math
import random
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, cast

import bpy
import numpy as np
from mathutils import Matrix

from .._numbers import number, seeded, whole
from ..parts import stamp
from ..shapes.core import choice, name_arg
from ._plan import Faces, Floats, mark_slots, named, slot_materials
from ._plan import footprint as outline_of
from .facade import RECORD, WALL_DEPTH, facade
from .grammar import TERMINALS, Cell, evaluate
from .grammar import _Choice as Choice  # pyright: ignore[reportPrivateUsage]
from .grammar import _compiled as compiled  # pyright: ignore[reportPrivateUsage]
from .grammar import _Part as Part  # pyright: ignore[reportPrivateUsage]
from .grammar import _sizes as slices  # pyright: ignore[reportPrivateUsage]
from .grammar import _Split as Split  # pyright: ignore[reportPrivateUsage]
from .mass import _TURNED as TURNED  # pyright: ignore[reportPrivateUsage]
from .mass import BUILDING_RECORD, ROOF_KINDS
from .mass import _cap as cap_of  # pyright: ignore[reportPrivateUsage]
from .mass import _covering as covering  # pyright: ignore[reportPrivateUsage]
from .mass import _dressed as dressed  # pyright: ignore[reportPrivateUsage]
from .mass import _gables as gables  # pyright: ignore[reportPrivateUsage]
from .mass import _restoreyed as restoreyed  # pyright: ignore[reportPrivateUsage]
from .mass import _turned as turned  # pyright: ignore[reportPrivateUsage]
from .styles import Look, Style, resolve

#: The custom property on a piece's mesh: what it is and the key it is found by (JSON).
MODULE_RECORD = "agent_module"

_MOST_FLOORS = 200
_MOST_PIECES = 20_000  # objects one building may be made of
_BAY = 3.0  # a bay's width in metres where the rules repeat none
_PICKS = 8  # how many seeds a piece's choices are drawn with: what bounds how many pieces a style has
_MULLIONS = 1.5  # metres between a glass front's mullions where its rule does not say (``facade``)
_QUOIN = 0.3  # metres a course of quoins is tall, about: two make a pattern
_LEAST = 1e-6  # metres: a storey any lower is none, as in ``evaluate``
_ROW = "storey"  # the rule a storey starts as where the style's own is a terminal
_APART = 1.0  # metres between pieces laid side by side

_Ends = tuple[float, float]


@dataclass(frozen=True)
class _Storey:
    """
    One storey of a building (or the band above them), its choices made as far down as its bays.

    :ivar rule: The rule it starts as.
    :ivar height: Its height in metres.
    :ivar picked: The option taken of each choice above the bays, as the option's rule and its ``args``.
    :ivar splits: The rules that cut it along the wall.
    """

    rule: str
    height: float
    picked: Mapping[str, tuple[str, Mapping[str, Any]]]
    splits: tuple[str, ...]


@dataclass(frozen=True)
class _Bays:
    """A split along the wall, as pieces are cut from it: ``lead`` and ``tail`` go to the ends of the side."""

    lead: tuple[Part, ...]
    parts: tuple[tuple[Part, ...], ...]  # each a part that takes whole bays, then the narrow ones after it
    tail: tuple[Part, ...]


@dataclass(frozen=True)
class _Made:
    """A piece's mesh with the cells it was cut into, and the bands that reach its ends."""

    mesh: bpy.types.Mesh
    cells: tuple[Cell, ...]
    record: str


@dataclass
class _Workshop:
    """What is made for one call, so that it can be taken back, and the pieces it found or made."""

    chosen: Style
    rules: Mapping[str, Any]
    found: Mapping[str, Split | Choice]
    bay: float
    looks: Mapping[str, Look]
    held: dict[str, bpy.types.Mesh]
    collection: bpy.types.Collection
    meshes: list[bpy.types.Mesh] = field(default_factory=list["bpy.types.Mesh"])
    done: dict[object, _Made] = field(default_factory=dict[object, "_Made"])

    def mesh(self, what: object, name: str, told: Mapping[str, object], make: Callable[[], bpy.types.Object]
             ) -> bpy.types.Mesh:
        """The mesh for ``what`` (any JSON), as it is in the file already or as ``make`` makes it."""
        looks = {slot: repr(look) for slot, look in sorted(self.looks.items())}
        key = hashlib.sha1(json.dumps([what, looks], sort_keys=True, default=list).encode()).hexdigest()
        if key in self.held:
            return self.held[key]
        obj = make()
        mesh = cast(bpy.types.Mesh, obj.data)
        self.meshes.append(mesh)
        bpy.data.objects.remove(obj)
        mesh.name = named(name, "")
        mesh[MODULE_RECORD] = json.dumps({"key": key, "style": self.chosen.name, **told})
        self.held[key] = mesh
        return mesh

    def put(self, mesh: bpy.types.Mesh, name: str, matrix: Matrix) -> bpy.types.Object:
        obj = bpy.data.objects.new(name, mesh)
        self.collection.objects.link(obj)
        obj.matrix_world = matrix
        return obj


def _is_edge(part: Part) -> bool:
    """Whether a part of a split along the wall is a narrow one between bays (a post), not a bay."""
    return part.kind == "m" and all(rule in TERMINALS for rule in part.rules)


def _bays(split: Split) -> _Bays:
    parts = list(split.parts)
    lead: list[Part] = []
    while len(parts) > 1 and _is_edge(parts[0]):
        lead.append(parts.pop(0))
    tail: list[Part] = []
    while len(parts) > 1 and _is_edge(parts[-1]):
        tail.insert(0, parts.pop())
    groups: list[list[Part]] = []
    for part in parts:
        if groups and _is_edge(part):
            groups[-1].append(part)
        else:
            groups.append([part])
    return _Bays(tuple(lead), tuple(tuple(group) for group in groups), tuple(tail))


def _taken(bays: _Bays, count: int) -> list[tuple[int, int]]:
    """
    Which part of a split each of ``count`` pieces along a side is, and which repeat of it: a part of
    a fixed size once (a door), the others sharing what is left by their sizes.
    """
    kinds = [group[0].kind for group in bays.parts]
    fixed = [k for k, kind in enumerate(kinds) if kind == "m"][:count]
    growing = [k for k, kind in enumerate(kinds) if kind != "m"]
    shares = dict.fromkeys(fixed, 1)
    left = count - len(fixed)
    if left and not growing:  # only parts of a fixed size: they go round again
        for extra in range(left):
            shares[fixed[extra % len(fixed)]] += 1
    elif left:
        total = sum(bays.parts[k][0].amount for k in growing)
        ideal = {k: left * bays.parts[k][0].amount / total for k in growing}
        shares.update({k: math.floor(ideal[k] + 1e-9) for k in growing})
        for k in sorted(growing, key=lambda k: (shares[k] - ideal[k], k))[:count - sum(shares.values())]:
            shares[k] += 1
    return [(k, n) for k in range(len(kinds)) for n in range(shares.get(k, 0))]


def _written(part: Part, size: str, rule: str) -> dict[str, Any]:
    return {"size": size, "rule": rule, **({"args": dict(part.args)} if part.args else {})}


def _cut(bays: _Bays, at: tuple[int, int], first: bool, last: bool, bay: float) -> dict[str, Any]:
    """The split along the wall, cut down to the one piece ``at`` (``_taken``)."""
    group, index = bays.parts[at[0]], at[1]
    part = group[0]
    parts = [_written(p, f"{p.amount!r}m", p.rules[0]) for p in bays.lead] if first else []
    if part.kind == "m":  # as wide as it is, in the middle
        side = {"size": "1r", "rule": "WALL"}
        parts += [side, _written(part, f"{min(part.amount, bay)!r}m", part.rules[0]), side] if part.amount < bay - 1e-6 else [
            _written(part, "1r", part.rules[0])]
    else:
        each = max(1, math.floor(bay / part.amount + 1e-9)) if part.kind == "~" else 1
        parts += [_written(part, "1r", part.rules[(index * each + k) % len(part.rules)]) for k in range(each)]
    parts += [_written(p, f"{p.amount!r}m", p.rules[0]) for p in group[1:]]
    if last:
        parts += [_written(p, f"{p.amount!r}m", p.rules[0]) for p in bays.tail]
    return {"split": "X", "parts": parts}


def _storey(found: Mapping[str, Split | Choice], rule: str, height: float, chance: random.Random) -> _Storey:
    """A storey that starts as ``rule``, each choice above its bays made by ``chance``."""
    picked: dict[str, tuple[str, Mapping[str, Any]]] = {}
    splits: list[str] = []
    todo = [rule]
    seen: set[str] = set()
    while todo:
        name = todo.pop()
        if name in seen or name not in found:
            continue
        seen.add(name)
        cut = found[name]
        if isinstance(cut, Choice):
            target, _weight, args = chance.choices(cut.options, [weight for _t, weight, _a in cut.options])[0]
            picked[name] = (target, args)
            todo.append(target)
        elif cut.axis == "X":
            splits.append(name)
        else:
            todo += [target for part in cut.parts for target in part.rules]
    return _Storey(rule, height, picked, tuple(splits))


def _spaced(rules: Mapping[str, Any], bay: float) -> dict[str, Any]:
    """``rules`` with their glass fronts' mullions so far apart that they meet from piece to piece."""
    spaced: dict[str, Any] = {}
    for name, rule in rules.items():
        parts: list[object] = []
        for part in rule.get("parts", ()):
            if part["rule"] == "CURTAIN_WALL":
                pitch = number(part.get("args", {}).get("mullion", _MULLIONS), "mullion", low=0.0, above=True)
                part = {**part, "args": {**part.get("args", {}), "mullion": bay / max(1, round(bay / pitch))}}
            parts.append(part)
        spaced[name] = {**rule, "parts": parts} if parts else rule
    return spaced


def _name(cells: Sequence[Cell], storey: _Storey, style: str) -> str:
    """A piece's name: the style's, and the rule all of its bay came from (``ART_DECO shop_bay``)."""
    paths = [cell.path.split("/")[:-1] for cell in cells]
    paths = [path for path in paths if path[-1] not in storey.splits and any(split in path for split in storey.splits)]
    shared = [each[0] for each in zip(*paths, strict=False) if len(set(each)) == 1]
    return f"{style} {(shared[-1] if shared else storey.rule).split('#')[0]}"


def _piece(shop: _Workshop, storey: _Storey, at: tuple[tuple[int, int], ...], pick: int, ends: tuple[float | None, float | None]
           ) -> _Made:
    """
    The piece of a storey: ``at`` says which part of each of its splits (``_taken``), ``pick`` seeds the
    choices in it, and ``ends`` are the walls' mitres where a side begins and ends, None inside it.
    """
    key = repr((storey.rule, storey.height, storey.picked, at, pick, ends))
    if key in shop.done:
        return shop.done[key]
    first, last = ends[0] is not None, ends[1] is not None
    rules = dict(shop.rules)
    for name, (target, args) in storey.picked.items():
        rules[name] = {"choose": [{"rule": target, "weight": 1.0, **({"args": dict(args)} if args else {})}]}
    for name, where in zip(storey.splits, at, strict=True):
        rules[name] = _cut(_bays(cast(Split, shop.found[name])), where, first, last, shop.bay)
    mitres: _Ends = (ends[0] or 0.0, ends[1] or 0.0)
    try:
        cells = tuple(evaluate(rules, storey.rule, shop.bay, storey.height, seed=pick))
        what = ["wall", shop.bay, round(storey.height, 6), [round(end, 6) for end in mitres],
                [[c.rule, *(round(v, 6) for v in (c.x, c.y, c.w, c.h)), dict(c.args)] for c in cells]]
        side = "".join(letter for letter, end in zip("LR", ends, strict=True) if end is not None)
        name = _name(cells, storey, shop.chosen.name) + (f" {side}" if side else "")

        def make() -> bpy.types.Object:
            return facade(shop.bay, storey.height, style={
                "name": shop.chosen.name, "start": storey.rule, "rules": rules, "colours": shop.looks,
                "floor_rules": list(shop.chosen.floor_rules)}, seed=pick, name=name, ends=mitres)

        mesh = shop.mesh(what, name, {"piece": "wall", "width": shop.bay, "height": storey.height}, make)
    except ValueError as error:
        raise ValueError(f"bay: the style's rules do not fit a piece {shop.bay:g} m wide and {storey.height:g} m tall: "
                         f"{error}") from error
    record = json.dumps({"style": shop.chosen.name, "seed": pick, "width": shop.bay, "height": storey.height, "floors": 1,
                         "cells": [{"rule": c.rule, "x": c.x, "y": c.y, "w": c.w, "h": c.h, "path": c.path} for c in cells]})
    shop.done[key] = made = _Made(mesh, cells, record)
    return made


def _bands(cells: Sequence[Cell], x: float) -> frozenset[tuple[str, float, float]]:
    """The bands a piece ends in at ``x``: each its rule, bottom and height."""
    return frozenset((c.rule, round(c.y, 6), round(c.h, 6)) for c in cells
                     if c.rule in TURNED and min(abs(c.x - x), abs(c.x + c.w - x)) < 1e-6)


def _corner(shop: _Workshop, height: float, bands: frozenset[tuple[str, float, float]]) -> bpy.types.Mesh | None:
    """
    What goes round a corner of a storey: the style's dressing, and the bands that meet there. The side
    before it comes along +X, the one after goes along +Y. None when there is nothing.
    """
    if shop.chosen.corner == "NONE" and not bands:
        return None

    def make() -> bpy.types.Object:
        faces = Faces()
        try:
            corner, back, ahead = np.zeros(2), np.array([1.0, 0.0]), np.array([0.0, 1.0])
            courses = 2 * max(1, round(0.5 * height / _QUOIN))  # even, so the next storey's go on from them
            dressed(faces, corner, back, ahead, 0.45 * shop.bay, 0.0, height, shop.chosen.corner, courses=courses)
            for rule, y, h in sorted(bands):
                turned(faces, corner, back, ahead, rule, y, h)
        except BaseException:
            faces.free()
            raise
        obj = faces.finish("corner", slot_materials([], shop.looks)[:2], bpy.context.collection, weld=False)
        mark_slots(cast(bpy.types.Mesh, obj.data))
        _ = stamp(obj, "trim")
        return obj

    return shop.mesh(["corner", shop.chosen.corner, round(height, 6), sorted(bands), shop.bay], f"{shop.chosen.name} corner",
                     {"piece": "corner", "width": 0.0, "height": height}, make)


def _default_bay(found: Mapping[str, Split | Choice], storeys: Sequence[str]) -> float:
    """The widest bay the rules of ``storeys`` repeat."""
    widest = 0.0
    todo, seen = list(storeys), set[str]()
    while todo:
        name = todo.pop()
        cut = found.get(name)
        if cut is None or name in seen:
            continue
        seen.add(name)
        if isinstance(cut, Split) and cut.axis == "X":
            widest = max([widest, *(part.amount for part in cut.parts if part.kind == "~")])
        else:
            todo += [target for part in cut.parts for target in part.rules] if isinstance(cut, Split) else [
                target for target, _weight, _args in cut.options]
    return widest or _BAY


def _workshop(style: str | Mapping[str, Any], floor_height: float | None, bay: float | None, seed: int, what: str
              ) -> tuple[_Workshop, float]:
    """What a call needs to make pieces with, but its collection (the scene's); and a floor's height."""
    chosen = resolve(style)
    if floor_height is None and chosen.floor_height is None:
        raise ValueError("floor_height: the style gives none; pass floor_height")
    storey = cast(float, chosen.floor_height) if floor_height is None else number(floor_height, "floor_height", low=0.0,
                                                                                 above=True)
    rules = dict(chosen.rules)
    if chosen.floor_height is not None and abs(storey - chosen.floor_height) > 1e-9:
        rules = restoreyed(rules, chosen.floor_height, storey)
    found = compiled(rules)
    start = found.get(chosen.start)
    if not isinstance(start, Split) or start.axis != "Y":
        raise ValueError(f"style: {chosen.name} cannot be made of pieces: its start rule {chosen.start!r} must split "
                         "'Y' into storeys")
    for k, part in enumerate(start.parts):  # a storey that is a terminal gets a rule, to start as one
        if any(rule in TERMINALS for rule in part.rules):
            for rule in part.rules:
                if rule in TERMINALS:
                    rules[f"{_ROW}{k}_{rule}"] = {"split": "Y", "parts": [_written(part, "1r", rule)]}
    found = compiled(rules)
    wide = _default_bay(found, [rule for part in start.parts for rule in part.rules]) if bay is None else number(
        bay, "bay", low=0.5, high=50.0)
    rules = _spaced(rules, wide)
    held: dict[str, bpy.types.Mesh] = {}
    for mesh in bpy.data.meshes:
        if MODULE_RECORD in mesh:
            try:
                key = json.loads(str(mesh[MODULE_RECORD]))["key"]
            except (ValueError, KeyError, TypeError):
                continue  # not one of these, or written over
            _ = held.setdefault(str(key), mesh)
    label = name_arg(what)
    return _Workshop(chosen, rules, compiled(rules), wide, chosen.picked(seed), held, bpy.data.collections.new(label)), storey


def _storeys(shop: _Workshop, count: int, storey: float, chance: random.Random) -> list[_Storey]:
    """The storeys of a building of ``count`` floors, from the ground up, with what is above them."""
    start = cast(Split, shop.found[shop.chosen.start])
    tall = count * storey + cap_of(shop.chosen, shop.rules)
    made: list[_Storey] = []
    for part, index, size in slices(start, tall, shop.chosen.start):
        if size < _LEAST:  # a building of one floor has none of the upper ones
            continue
        rule = part.rules[index % len(part.rules)]
        if rule in TERMINALS:
            rule = f"{_ROW}{start.parts.index(part)}_{rule}"
        made.append(_storey(shop.found, rule, round(size, 9), chance))
    return made


def _undo(shop: _Workshop, materials: set[str]) -> None:
    for obj in list(shop.collection.objects):
        data = obj.data
        bpy.data.objects.remove(obj)
        if isinstance(data, bpy.types.Mesh) and data.users == 0 and data not in shop.meshes:
            bpy.data.meshes.remove(data)
    for mesh in shop.meshes:
        bpy.data.meshes.remove(mesh)
    bpy.data.collections.remove(shop.collection)
    for name in set(bpy.data.materials.keys()) - materials:
        bpy.data.materials.remove(bpy.data.materials[name])


def _fitted(corners: Floats, bay: float) -> tuple[Floats, Floats, Floats]:
    """
    An outline fitted to whole bays: its corners in bays, whole numbers, and the frame they are in, as
    its middle and the way its first side runs.
    """
    edges = np.roll(corners, -1, axis=0) - corners
    along = edges[int(np.argmax(np.linalg.norm(edges, axis=1)))]
    along = along / float(np.linalg.norm(along))
    frame = np.array([along, [-along[1], along[0]]])
    local = corners @ frame.T
    ways = (edges / np.linalg.norm(edges, axis=1)[:, None]) @ frame.T
    if float(np.abs(ways).min(axis=1).max()) > 0.02:  # about a degree
        raise ValueError("footprint: pieces need right angles at every corner, and this outline has others; "
                         "building.mass takes any")
    middle = 0.5 * (local.min(axis=0) + local.max(axis=0))
    grid = np.rint((local - local.min(axis=0)) / bay)
    keep = [k for k in range(len(grid)) if np.any(grid[k] != grid[k - 1])]
    grid = grid[keep]
    before, after = grid - np.roll(grid, 1, axis=0), np.roll(grid, -1, axis=0) - grid
    grid = grid[np.abs(before[:, 0] * after[:, 1] - before[:, 1] * after[:, 0]) > 0.0] if len(grid) else grid
    if len(grid) < 4:
        raise ValueError(f"footprint: it is under half a bay ({bay:g} m) across; make it larger or give a narrower bay")
    try:
        fitted, _level = outline_of(grid.tolist())
    except ValueError as error:
        raise ValueError(f"footprint: fitted to bays of {bay:g} m it does not hold together ({error}); make it "
                         "larger or give a narrower bay") from error
    return fitted - 0.5 * (fitted.min(axis=0) + fitted.max(axis=0)), middle @ frame, along


def modular(footprint: Sequence[Sequence[float]], *, floors: int, floor_height: float | None = None,
            bay: float | None = None, style: str | Mapping[str, Any] = "VICTORIAN", roof: str = "FLAT", seed: int = 0,
            name: str = "Building") -> bpy.types.Collection:
    """
    Build a building on a footprint from pieces one bay wide and one storey tall, which it shares
    with every other in the file that has the same ones (see the module's description).

    Each piece's mesh has ``MODULE_RECORD``. A piece is found again by what it was made from, not
    by its shape: one changed by hand is used by new buildings as it is now.

    :param footprint: The outline as ``building.mass`` takes it, with right angles only. It is
        fitted to whole bays about its middle, so a side may turn out up to a bay longer or shorter.
    :param floors: How many floors, 1 to 200.
    :param floor_height: A floor's height in metres; None takes the style's.
    :param bay: The pieces' width in metres, 0.5 to 50; None takes the widest bay the style's rules
        repeat (3 m where they repeat none).
    :param style: As ``building.mass`` takes it. Its start rule must split ``Y`` into storeys.
    :param roof: One of ``ROOF_KINDS``.
    :param seed: Picks each storey's and each bay's part where the rules choose, and among a style's
        several ``colours``.
    :param name: The collection's name; Blender adds ``.001`` if it is taken. Its objects are
        ``<collection>_<storey>_<side>_<bay>``, ``<collection>_<storey>_corner_<corner>``,
        ``<collection>_roof`` and ``<collection>_gables``.
    :return: A new collection, in the active collection, with ``BUILDING_RECORD`` as ``building.mass``
        gives it and ``"bay"``.
    :raises TypeError: For arguments of the wrong type.
    :raises ValueError: For what ``building.mass`` refuses, an outline without right angles or less
        than half a bay across, a style whose rules are not cut into storeys or do not fit the bay, or
        over 20,000 pieces. Nothing is left behind.
    """
    corners, level = outline_of(footprint)
    count = whole(floors, "floors", low=1, high=_MOST_FLOORS)
    kind = cast(str, choice(roof, "roof", ROOF_KINDS))
    chance = seeded(seed)
    materials = set(bpy.data.materials.keys())
    shop, storey = _workshop(style, floor_height, bay, seed, name)
    try:
        grid, middle, along = _fitted(corners, shop.bay)
        edges = np.roll(grid, -1, axis=0) - grid
        counts = np.rint(np.abs(edges).sum(axis=1)).astype(int).tolist()
        storeys = _storeys(shop, count, storey, random.Random(chance.randrange(2**31)))
        if sum(counts) * len(storeys) > _MOST_PIECES:
            raise ValueError(f"footprint: {sum(counts)} bays round it and {len(storeys)} storeys make "
                             f"{sum(counts) * len(storeys)} pieces, over the {_MOST_PIECES} one building may have")
        bpy.context.collection.children.link(shop.collection)
        prefix = shop.collection.name
        frame = Matrix(((along[0], -along[1], 0.0, middle[0]), (along[1], along[0], 0.0, middle[1]), (0.0, 0.0, 1.0, level),
                        (0.0, 0.0, 0.0, 1.0)))
        ways = edges / np.abs(edges).sum(axis=1)[:, None]
        before = np.roll(ways, 1, axis=0)
        turns = before[:, 0] * ways[:, 1] - before[:, 1] * ways[:, 0]  # 1 at a convex corner, -1 at a concave one
        local = grid * shop.bay
        top = count * storey
        _roofed(shop, local, kind, top, frame, prefix)

        ground = 0.0
        for row, each in enumerate(storeys):
            cut = [_bays(cast(Split, shop.found[split])) for split in each.splits]
            closes: list[tuple[_Made, _Made]] = []
            for k, bays in enumerate(counts):
                taken = [_taken(split, bays) for split in cut]
                turn = _turned_to(ways[k])
                row_pieces: list[_Made] = []
                for n in range(bays):
                    ends = (float(turns[k]) * WALL_DEPTH if n == 0 else None,
                            float(turns[(k + 1) % len(grid)]) * WALL_DEPTH if n == bays - 1 else None)
                    made = _piece(shop, each, tuple(split[n] for split in taken), chance.randrange(_PICKS), ends)
                    at = local[k] + ways[k] * n * shop.bay
                    obj = shop.put(made.mesh, named(prefix, f"_{row}_{k}_{n}"),
                                   frame @ Matrix.Translation((float(at[0]), float(at[1]), ground)) @ turn)
                    obj[RECORD] = made.record
                    row_pieces.append(made)
                closes.append((row_pieces[0], row_pieces[-1]))
            for k in range(len(grid)):
                if turns[k] <= 0.0:
                    continue  # nothing goes round a concave corner
                bands = _bands(closes[k - 1][1].cells, shop.bay) & _bands(closes[k][0].cells, 0.0)
                mesh = _corner(shop, each.height, bands)
                if mesh is not None:
                    _ = shop.put(mesh, named(prefix, f"_{row}_corner_{k}"), frame @ Matrix.Translation(
                        (float(local[k][0]), float(local[k][1]), ground)) @ _turned_to(before[k]))
            ground += each.height
        world = [(frame @ Matrix.Translation((float(x), float(y), 0.0))).translation[:2] for x, y in local]
        shop.collection[BUILDING_RECORD] = json.dumps({
            "footprint": [[float(v) for v in point] for point in world], "level": level, "floors": count,
            "floor_height": storey, "height": ground, "style": shop.chosen.name, "roof": kind, "seed": seed,
            "bay": shop.bay})
    except BaseException:
        _undo(shop, materials)
        raise
    return shop.collection


def _turned_to(way: Floats) -> Matrix:
    """The turn about Z that takes +X to ``way``, exactly: sides run along the frame's axes."""
    x, y = round(float(way[0])), round(float(way[1]))
    return Matrix(((x, -y, 0.0, 0.0), (y, x, 0.0, 0.0), (0.0, 0.0, 1.0, 0.0), (0.0, 0.0, 0.0, 1.0)))


def _roofed(shop: _Workshop, outline: Floats, kind: str, top: float, frame: Matrix, prefix: str) -> None:
    """The roof on a building's outline, and a GABLE's end walls."""
    cap = cap_of(shop.chosen, shop.rules)
    points = [[round(float(v), 6) for v in point] for point in outline]
    at = frame @ Matrix.Translation((0.0, 0.0, top))
    told = {"width": float(np.ptp(outline[:, 0])), "height": 0.0}
    roof = shop.mesh(["roof", kind, points, cap], f"{shop.chosen.name} roof", {"piece": "roof", **told},
                     lambda: covering(outline, kind, 0.0, cap, shop.looks, "roof", "roof"))
    _ = shop.put(roof, named(prefix, "_roof"), at)
    if kind != "GABLE":
        return

    def make() -> bpy.types.Object:
        faces = Faces()
        try:
            gables(faces, outline, 0.0)
        except BaseException:
            faces.free()
            raise
        obj = faces.finish("gables", slot_materials([], shop.looks)[:2], bpy.context.collection, weld=False)
        mark_slots(cast(bpy.types.Mesh, obj.data))
        _ = stamp(obj, "wall")
        return obj

    ends = shop.mesh(["gables", points], f"{shop.chosen.name} gables", {"piece": "gables", **told}, make)
    _ = shop.put(ends, named(prefix, "_gables"), at)


def pieces(style: str | Mapping[str, Any] = "VICTORIAN", *, floor_height: float | None = None, bay: float | None = None,
           seed: int = 0, name: str = "Pieces") -> bpy.types.Collection:
    """
    Lay a style's pieces side by side, a row to each sort of storey from the ground up: every piece
    ``modular`` uses inside a side, at its left end (``L``) and its right end (``R``), and what goes
    round the corner. These are the very meshes its buildings share: change one here and it changes
    in all of them. Those for a side of one bay and for the inside corners of an L are only made when
    a building needs them.

    :param style: As ``modular`` takes it.
    :param floor_height: A floor's height in metres; None takes the style's.
    :param bay: The pieces' width in metres; None as for ``modular``.
    :param seed: Picks among a style's several ``colours``, as it does for a building.
    :param name: The collection's name; Blender adds ``.001`` if it is taken.
    :return: A new collection, in the active collection: the pieces' objects, named as their meshes,
        their bottom left corners at their origins, facing -Y.
    :raises TypeError: For arguments of the wrong type.
    :raises ValueError: For a style whose rules are not cut into storeys or do not fit the bay.
        Nothing is left behind.
    """
    materials = set(bpy.data.materials.keys())
    shop, storey = _workshop(style, floor_height, bay, seed, name)
    try:
        bpy.context.collection.children.link(shop.collection)
        start = cast(Split, shop.found[shop.chosen.start])
        spread = max([1, *(len(part.rules) for part in start.parts)])
        seen: set[tuple[str, float]] = set()
        deep = 0.0
        for each in _storeys(shop, 1 + spread * sum(part.kind != "m" for part in start.parts), storey, random.Random(0)):
            if (each.rule, each.height) in seen:
                continue
            seen.add((each.rule, each.height))
            shown: dict[str, _Made] = {}
            corners: dict[str, bpy.types.Mesh] = {}
            for pick in range(_PICKS):
                one = _storey(shop.found, each.rule, each.height, random.Random(pick))
                cut = [_bays(cast(Split, shop.found[split])) for split in one.splits]
                longest = max([1, *(_turns(split, shop.bay) for split in cut)])
                taken = [_taken(split, longest) for split in cut]
                for n in range(longest):
                    for ends in ((None, None), (WALL_DEPTH, None), (None, WALL_DEPTH)):
                        made = _piece(shop, one, tuple(split[n] for split in taken), pick, ends)
                        _ = shown.setdefault(made.mesh.name, made)
                        if ends[0] is not None:
                            bands = _bands(made.cells, 0.0)
                            mesh = _corner(shop, one.height, bands)
                            if mesh is not None:
                                _ = corners.setdefault(mesh.name, mesh)
            across = 0.0
            for made in shown.values():
                obj = shop.put(made.mesh, made.mesh.name, Matrix.Translation((across, deep, 0.0)))
                obj[RECORD] = made.record
                across += shop.bay + _APART
            for mesh in corners.values():
                _ = shop.put(mesh, mesh.name, Matrix.Translation((across + _APART, deep, 0.0)))
                across += 2.0 * _APART
            deep += each.height + 2.0 * _APART
    except BaseException:
        _undo(shop, materials)
        raise
    return shop.collection


def _turns(bays: _Bays, bay: float) -> int:
    """How many pieces it takes along a side for every part of a split to have had its turn."""
    fixed = sum(group[0].kind == "m" for group in bays.parts)
    growing = [group[0] for group in bays.parts if group[0].kind != "m"]
    if not growing:
        return max(1, fixed)
    turns = max(math.lcm(len(part.rules), max(1, math.floor(bay / part.amount + 1e-9)) if part.kind == "~" else 1)
                for part in growing)
    total = sum(part.amount for part in growing)
    return fixed + math.ceil(max(turns * total / part.amount for part in growing))
