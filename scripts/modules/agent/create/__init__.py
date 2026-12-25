# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Towns, buildings, trees, rocks, stairs, characters and more, each from a few settings that can be
changed after: what the Create panel's sliders move.

``THINGS`` is the table of what there is to make. A thing remembers its kind and settings, so
``change`` makes it again where it stands with some of them different, keeping its name, place,
modifiers and the materials you gave it. A mesh you edited by hand is not made again unless you
say so. The builders behind it (``agent.city``, ``agent.building``, ``agent.shapes`` ...) take
more settings than these.

Typical use::

    made = agent.create.make("BUILDING", {"style": "GOTHIC", "floors": 5}, at=(0, 0, 0))
    house = bpy.data.objects[made["object"]]
    agent.create.change(house, {"floors": 7, "roof": "GABLE"})
    agent.create.settings(house)   # {"style": "GOTHIC", "floors": 7, ...}

    path = bpy.data.objects["BezierCurve"]
    agent.create.make("RAILING", on=path)      # follow the curve; change it after editing the curve
    agent.create.describe("TOWN")              # its settings, with their ranges
"""

from __future__ import annotations

__all__ = ("RECORD", "THINGS", "Setting", "Thing", "change", "describe", "edited", "make", "pieces_of",
           "settings", "thing_of")

import json
import time
import zlib
from collections.abc import Mapping, Sequence
from contextlib import nullcontext
from typing import Any, cast

import bpy
import numpy as np
from mathutils import Matrix, Vector

from .._fallen import with_ruins
from .._numbers import number, shown
from .._result import returns
from .._settings import checked
from .._things import (
    AGAIN,
    ON,
    PIECE,
    RECORD,
    THINGS,
    Setting,
    Thing,
    Value,
    read,
    thing_of,
)
from .._things import GARMENT as GARMENT_MARK
from ..landscape._make import all_or_nothing
from ..schema import suggest

#: Where a piece was put, relative to its thing.
_PLACE = "agent_create_place"


def _thing(kind: object) -> tuple[str, Thing]:
    if not isinstance(kind, str) or kind not in THINGS:
        raise ValueError(f"kind: unknown {shown(kind)}{suggest(str(kind), THINGS)}; kinds: {', '.join(THINGS)}")
    return kind, THINGS[kind]


def _filled(kind: str, thing: Thing, given: Mapping[str, object] | None, base: Mapping[str, Value] | None = None
            ) -> dict[str, Value]:
    """Every setting: ``given``'s, else ``base``'s, else the default."""
    if given is not None and not isinstance(cast(object, given), Mapping):
        raise TypeError(f"settings must be a dict of setting -> value, not {shown(given)}")
    known = {setting.key: setting for setting in thing.settings}
    for key in given or ():
        if key not in known:
            raise ValueError(f"{kind} has no setting {shown(key)}{suggest(str(key), known)}; it has {', '.join(known)}")
    values = dict(base or {})
    for key, setting in known.items():
        if given is not None and key in given:
            values[key] = checked(kind, setting, given[key])
        elif key not in values:
            values[key] = setting.default
    return values


def _of_style(kind: str, thing: Thing, given: Mapping[str, object] | None) -> dict[str, Value]:
    """What the style of a place (``agent.themes``) says of the settings that are not given."""
    setting = next((setting for setting in thing.settings if setting.styles), None)
    if setting is None or not isinstance(given, Mapping) or setting.key not in given:
        return {}
    style = checked(kind, setting, given[setting.key])
    from .._styles import find
    from ..themes.library import settings as said_of

    if find(str(style)) is None:  # MIXED
        return {}
    known = {each.key: each for each in thing.settings}
    return {key: checked(kind, known[key], value) for key, value in said_of(str(style), kind).items()}


def _choices(setting: Setting) -> list[str]:
    if not setting.styles:
        return list(setting.choices)
    from .._styles import names

    return [*setting.choices, *(name for name in names() if name not in setting.choices)]


@returns(dynamic=True)
def describe(kind: str | None = None) -> dict[str, Any]:
    """
    What there is to make: kind -> ``label``, ``note``, ``needs`` (``""``, ``PATH``: a curve, or
    ``CHARACTER``) and ``settings``: setting -> ``default`` with ``low``, ``high``, ``choices``,
    ``only`` (it matters for these values of another) and ``note`` where it has them.

    :param kind: One kind only.
    :raises ValueError: For an unknown kind.
    """
    chosen = THINGS if kind is None else dict([_thing(kind)])
    return {name: {"label": thing.label, "note": thing.note, "needs": thing.needs, "settings": {
        setting.key: {"default": setting.default, **{key: value for key, value in (
            ("low", setting.low), ("high", setting.high), ("choices", _choices(setting)),
            ("only", {k: list(v) for k, v in setting.only.items()}), ("note", setting.note)) if value not in (None, [], {}, "")}}
        for setting in thing.settings}} for name, thing in chosen.items()}


# -- What a thing remembers -----------------------------------------------------------------------


def pieces_of(obj: bpy.types.Object | str) -> list[bpy.types.Object]:
    """
    All the objects of a made thing, its own first: a town's ground, then its roads, houses, trees
    and lamps. Select them all to move it.

    :raises TypeError: For something that is not an object.
    :raises ValueError: For an object ``make`` did not make.
    """
    root = _made(obj)[0]
    return [root, *_pieces(root)]


def _object(given: object, what: str) -> bpy.types.Object:
    """An object given as itself or by its name, as ``make`` returns it."""
    found = bpy.data.objects.get(given) if isinstance(given, str) else given
    if found is None:
        raise ValueError(f"{what}: there is no object {given!r}")
    if not isinstance(found, bpy.types.Object):
        raise TypeError(f"{what} must be an object or its name, not {shown(given)}")
    return found


def _made(obj: object) -> tuple[bpy.types.Object, dict[str, Any], str, Thing]:
    obj = _object(obj, "obj")
    root = thing_of(obj)
    if root is None:
        raise ValueError(f"obj: {obj.name!r} was not made by agent.create")
    record = read(root)
    assert record is not None  # thing_of saw it
    return root, record, record["kind"], THINGS[record["kind"]]


@returns(dynamic=True)
def settings(obj: bpy.types.Object | str) -> dict[str, Any]:
    """
    A made thing's settings, as ``make`` and ``change`` left them.

    :raises TypeError: For something that is not an object.
    :raises ValueError: For an object ``make`` did not make.
    """
    _root, record, kind, thing = _made(obj)
    return dict(_filled(kind, thing, None, _known(thing, record)))


def _known(thing: Thing, record: Mapping[str, Any]) -> dict[str, Value]:
    """A record's settings that the thing still has, as they were given."""
    kept: dict[str, Value] = {}
    held = cast("Mapping[str, Any]", record.get("settings", {}))
    for setting in thing.settings:
        if setting.key in held:
            value = held[setting.key]
            try:
                kept[setting.key] = checked("", setting, value)
            except (TypeError, ValueError):  # a file from another version: the default
                continue
    return kept


def _pieces(root: bpy.types.Object) -> list[bpy.types.Object]:
    """The objects a thing of many is made of, but its own."""
    homes = {c.session_uid: c for c in root.users_collection}
    found = {obj.session_uid: obj for home in homes.values() for obj in home.all_objects if obj.get(PIECE) == root}
    return list(found.values())


def _mark(root: bpy.types.Object) -> str:
    """What a thing's mesh is now, to tell later whether it was edited by hand."""
    mesh = cast(bpy.types.Mesh, root.data)
    co = np.empty(3 * len(mesh.vertices), dtype=np.float32)
    mesh.vertices.foreach_get("co", co)
    return f"{len(mesh.vertices)}/{len(mesh.polygons)}/{zlib.crc32(co.tobytes()):08x}"


def _changed(root: bpy.types.Object, record: Mapping[str, Any]) -> bool:
    """Whether a thing's mesh was edited, or any of its pieces moved, let fall into ruin, added or taken away, by hand."""
    if record.get("mark") != _mark(root):
        return True
    if not record.get("pieces"):
        return False
    pieces = _pieces(root)
    if len(pieces) != record["pieces"] or len(with_ruins(pieces)) > len(pieces):  # one of them fell into ruin since
        return True
    now = np.array([obj.matrix_world.translation for obj in pieces])
    put = np.array([obj.get(_PLACE, (0.0, 0.0, 0.0)) for obj in pieces])
    turn = np.array(cast(Any, root.matrix_world))
    return bool(np.abs(put @ turn[:3, :3].T + turn[:3, 3] - now).max() > 0.02)


def edited(obj: bpy.types.Object | str) -> bool:
    """
    Whether a made thing's mesh, or the places of a town's houses, were changed by hand since it
    was made: making it again would lose that. Moving, turning or painting the thing does not count.

    :raises TypeError: For something that is not an object.
    :raises ValueError: For an object ``make`` did not make.
    """
    root, record, _kind, thing = _made(obj)
    return not thing.fixed and _changed(root, record)


def _remember(root: bpy.types.Object, kind: str, values: Mapping[str, Value], on: bpy.types.Object | None,
              seconds: float, pieces: int) -> None:
    slots = [None if m is None else m.name for m in cast(bpy.types.Mesh, root.data).materials]
    root[RECORD] = json.dumps({"kind": kind, "settings": dict(values), "materials": slots, "mark": _mark(root),
                               "seconds": round(seconds, 3), "pieces": pieces})
    if on is not None:
        root[ON] = on
    if "style" in values and any(setting.styles for setting in THINGS[kind].settings):
        from .._styles import carry

        carry(str(values["style"]))


# -- Making ---------------------------------------------------------------------------------------


def _curve(points: Sequence[Sequence[float]], at: Vector, name: str) -> bpy.types.Object:
    """A smooth curve through points, to be edited."""
    data = bpy.data.curves.new(name, 'CURVE')
    data.dimensions = '3D'
    spline = data.splines.new('BEZIER')
    spline.bezier_points.add(len(points) - 1)
    for point, co in zip(spline.bezier_points, points, strict=True):
        point.co = Vector(co)
        point.handle_left_type = point.handle_right_type = 'AUTO'
    obj = bpy.data.objects.new(name, data)
    obj.location = at
    bpy.context.collection.objects.link(obj)
    bpy.context.view_layer.update()
    return obj


def _base(kind: str, thing: Thing, on: object, at: Vector, name: str) -> bpy.types.Object | None:
    """What a thing is made on, checked."""
    if not thing.needs:
        if on is not None:
            raise ValueError(f"on: a {kind} is not made on anything; leave it out")
        return None
    if on is not None:
        on = _object(on, "on")
    if thing.needs == "PATH":
        if on is None:
            return _curve(thing.path, at, f"{name} Path")
        if on.type != 'CURVE':
            raise ValueError(f"on: a {kind} follows a curve, and {on.name!r} is a {on.type.lower()}")
        return on
    if on is not None and on.type == 'ARMATURE':
        on = thing_of(on)
    elif on is not None and "agent_hero" not in on and on.parent is not None:  # its hair, say
        on = next((obj for obj in on.parent.children if "agent_hero" in obj), on)
    if on is None or "agent_hero" not in on:
        raise ValueError(f"on: a {kind} goes on a character; make one first (CHARACTER) and give or select it")
    return on


def _gather(built: bpy.types.Collection, root: bpy.types.Object, own: bpy.types.Object, place: Matrix) -> int:
    """Put a new collection's objects, laid out about the origin, at ``place``, as pieces of ``root``; ``own``
    is the one that is (or gives its mesh to) ``root`` itself. How many there are."""
    pieces = [obj for obj in built.all_objects if obj != own]
    for obj in pieces:
        obj[PIECE] = root
        # Not evaluated yet: where it is by its own channels and those of what it stands on.
        spot, holder = obj.matrix_basis, obj.parent
        while holder is not None and holder != own:
            spot, holder = holder.matrix_basis @ spot, holder.parent
        obj[_PLACE] = spot.translation[:]
        if obj.parent is None:
            obj.matrix_world = place @ spot
    if own != root:
        for obj in pieces:
            if obj.parent == own:
                obj.parent = root
    return len(pieces)


def adopt(root: bpy.types.Object, fresh: Sequence[bpy.types.Object], gone: int) -> None:
    """
    Count new objects among a made thing's pieces, in place of ``gone`` of them that were taken away: a town's
    district made anew (``agent.city.renew``). Nothing happens for an object ``make`` did not make.
    """
    record = read(root)
    if record is None:
        return
    back = root.matrix_world.inverted()
    for obj in fresh:
        obj[PIECE] = root
        obj[_PLACE] = (back @ obj.matrix_basis).translation[:]
    record["pieces"] = record.get("pieces", 0) + len(fresh) - gone
    root[RECORD] = json.dumps(record)
    bpy.context.view_layer.update()  # ``edited`` goes by where they are


def _titled(thing: Thing, values: Mapping[str, Value]) -> str:
    """What a thing is called when nobody says: some by a setting, as a room is a Tavern."""
    return str(values[thing.named]).replace("_", " ").title() if thing.named else thing.label


def _spill(built: bpy.types.Collection) -> None:
    """Put a collection's objects in the active one instead."""
    for obj in list(built.objects):
        bpy.context.collection.objects.link(obj)
    bpy.data.collections.remove(built)


def _own(built: bpy.types.Collection) -> bpy.types.Object:
    """The object of a collection that stands for all of it: the first made (a town's ground)."""
    return min(built.objects, key=lambda obj: obj.session_uid)


@returns("object", "kind", "settings", "on", "objects", "seconds")
def make(kind: str, settings: Mapping[str, Any] | None = None, *, at: Sequence[float] | None = None,
         on: bpy.types.Object | str | None = None, name: str | None = None) -> dict[str, Any]:
    """
    Make a thing from ``THINGS``.

    :param kind: Its name in ``THINGS``, such as ``TOWN``.
    :param settings: The settings to give it (``describe`` lists them). The others are what the style of a place says
        of them, if ``style`` is one (``agent.themes``: how a MEDITERRANEAN town's streets run), else their defaults.
    :param at: Where, in world space; None is the 3D cursor. What follows a curve or goes on a
        character is where that is.
    :param on: For what needs one, the curve it follows or the character it goes on, or its name. Without a curve
        a short bend is made at ``at``, to be edited (then ``change`` the thing to follow it).
    :param name: The object's name; None is the thing's own (a room is called by its kind).
    :return: ``object`` (its name: a town's is its ground), ``kind``,
        ``settings``, ``on`` (the curve's or character's name, or None), ``objects`` (how many) and
        ``seconds``.
    :raises TypeError: For an argument of the wrong type.
    :raises ValueError: For an unknown kind or setting, a value out of range, a missing character,
        or settings that do not go together. Nothing is made then.
    """
    kind, thing = _thing(kind)
    values = _filled(kind, thing, settings, _of_style(kind, thing, settings))
    label = _titled(thing, values) if name is None else name
    if not isinstance(cast(object, label), str) or not label:
        raise TypeError(f"name must be a non-empty string, not {shown(name)}")
    scene = bpy.context.scene
    assert scene is not None
    if at is None:
        place = scene.cursor.location.copy()
    elif isinstance(at, str) or len(at) != 3:
        raise TypeError(f"at must be a point (x, y, z), not {shown(at)}")
    else:
        place = Vector([number(v, f"at[{k}]") for k, v in enumerate(at)])
    started = time.perf_counter()
    # What restores the whole file when it fails must not be tidied up after: every id is new then.
    with nullcontext() if thing.undoes else all_or_nothing():
        base = _base(kind, thing, on, place, label)
        built = thing.build(values, label, base)
        pieces = 0
        if isinstance(built, bpy.types.Collection):
            root = _own(built)
            root.name = label
            pieces = _gather(built, root, root, Matrix.Translation(place[:]))
            if thing.loose:
                _spill(built)
        else:
            root = built
        if thing.dress is not None:
            thing.dress(root, values, base)
        if not thing.needs:
            carrier = root.parent if thing.fixed and root.parent is not None else root
            carrier.location = place
        _remember(root, kind, values, base, time.perf_counter() - started, pieces)
        bpy.context.view_layer.update()
    return {"object": root.name, "kind": kind, "settings": dict(values), "on": None if base is None else base.name,
            "objects": 1 + pieces,
            "seconds": round(time.perf_counter() - started, 3)}


# -- Changing -------------------------------------------------------------------------------------


def _drop(blocks: Sequence[bpy.types.ID | None]) -> None:
    """Remove the data nothing uses any more."""
    unique = {block.session_uid: block for block in blocks if block is not None}
    bpy.data.batch_remove([block for block in unique.values() if block.users == 0])


def _take_mesh(root: bpy.types.Object, made: bpy.types.Object, record: Mapping[str, Any]) -> None:
    """Give a thing the mesh of one made anew, keeping the materials that were changed by hand."""
    old, new = cast(bpy.types.Mesh, root.data), cast(bpy.types.Mesh, made.data)
    first = cast("list[str | None]", record.get("materials", []))
    for slot, material in enumerate(old.materials):
        yours = slot < len(first) and (None if material is None else material.name) != first[slot]
        if yours and slot < len(new.materials):
            new.materials[slot] = material
        elif yours:
            new.materials.append(material)
    if len(new.materials) == 0:  # a look the thing was dressed in after
        for material in old.materials:
            new.materials.append(material)
    root.data = new
    bpy.data.objects.remove(made)
    name = old.name
    _drop([old])
    new.name = name


def _take_pieces(root: bpy.types.Object, fresh: bpy.types.Collection, record: Mapping[str, Any], *, loose: bool) -> int:
    """Give a thing of many the mesh and pieces of one made anew, where it stands. How many pieces. ``loose`` ones
    are among other things in their collection."""
    home = next((c for c in root.users_collection if c.name in bpy.data.collections), bpy.context.collection)
    old = with_ruins(_pieces(root))
    data = [obj.data for obj in old]
    folders = {c.session_uid: c for obj in old for c in obj.users_collection if c != home}
    bpy.data.batch_remove(old)
    _drop(data)
    for folder in folders.values():
        if not folder.all_objects:
            bpy.data.collections.remove(folder)
    own = _own(fresh)
    count = _gather(fresh, root, own, root.matrix_world.copy())
    _take_mesh(root, own, record)
    before, after = fresh.name, home.name
    pieces, inner = list(fresh.all_objects), list(fresh.children)
    for obj in list(fresh.objects):
        home.objects.link(obj)
    for folder in inner:
        home.children.link(folder)
    for key, value in list(fresh.items()):
        home[key] = value
    bpy.data.collections.remove(fresh)
    if before != after and not loose:
        meshes = {obj.data.session_uid: obj.data for obj in pieces if obj.data is not None}
        for block in (*pieces, *inner, *meshes.values()):
            if block.name.startswith(before):
                block.name = after + block.name[len(before):]
    return count


@returns("object", "kind", "settings", "on", "objects", "seconds")
def change(obj: bpy.types.Object | str, settings: Mapping[str, Any] | None = None, *,
           on: bpy.types.Object | str | None = None, force: bool = False) -> dict[str, Any]:
    """
    Make a thing again with some settings different: the same object, its name, place, modifiers
    and children kept, and the materials you gave it; a new mesh. Shape keys, vertex groups and the
    like on the old mesh go with it.

    With no settings it is made as it was, which follows a curve that has been edited.

    :param obj: The thing, or an object that is part of it (``thing_of``); or its name, as ``make`` returns it.
    :param settings: The settings to change.
    :param on: Another curve or character for what is made on one.
    :param force: Make it again though its mesh, or its houses' places, were edited by hand
        (``edited``), or its streets run otherwise, which loses the districts that were made anew or locked by
        themselves (``agent.city.renew``). All that is lost then.
    :return: What ``make`` returns.
    :raises TypeError: For an argument of the wrong type.
    :raises ValueError: For an object ``make`` did not make, a thing that is made once (a
        character: use its shape keys), one edited by hand (without ``force``) or being edited, an
        unknown setting, or settings that do not go together. The thing is left as it was then.
    """
    root, record, kind, thing = _made(obj)
    before = _known(thing, record)
    values = _filled(kind, thing, settings, before)
    if thing.fixed:
        raise ValueError(f"obj: a {kind} is made once; its shape keys change it (agent.hero.sliders)")
    if root.mode != 'OBJECT':
        raise ValueError(f"obj: {root.name!r} is in {root.mode.replace('_', ' ').title()} Mode; go to Object Mode first")
    if not force and _changed(root, record):
        raise ValueError(f"obj: {root.name!r} was edited by hand since it was made; making it again loses that "
                         "(force=True does it)")
    kept = {} if thing.keeps is None else thing.keeps(root, before, values, force)
    started = time.perf_counter()
    place = root.matrix_world.translation.copy()
    given = _object(on, "on") if on is not None else cast("bpy.types.Object | None", root.get(ON))
    if thing.needs and (given is None or not given.users_scene):
        raise ValueError(f"obj: the {'curve' if thing.needs == 'PATH' else 'character'} {root.name!r} was made on is gone; "
                         "give another (on)")
    base = _base(kind, thing, given, place, root.name)
    name = root.name
    if cast(object, root.get(GARMENT_MARK)) == 1:
        del root[GARMENT_MARK]  # it does not go over itself
    again = AGAIN.set(root)
    try:
        with nullcontext() if thing.undoes else all_or_nothing():
            built = thing.build({**values, **kept}, name, base)
    except BaseException:
        if kind == "GARMENT" and name in bpy.data.objects:  # ``root`` is gone if the file was restored
            bpy.data.objects[name][GARMENT_MARK] = 1
        raise
    finally:
        AGAIN.reset(again)
    pieces = 0
    if isinstance(built, bpy.types.Collection):
        pieces = _take_pieces(root, built, record, loose=thing.loose)
    else:
        if GARMENT_MARK in built:
            root[GARMENT_MARK] = 1
        _take_mesh(root, built, record)
    if thing.dress is not None:
        thing.dress(root, values, base)
    was = _titled(thing, _filled(kind, thing, None, before))
    if thing.named and root.name.split(".")[0] == was:  # a Kitchen made a Tavern; one named by hand stays that
        for home in root.users_collection:
            if home.name.split(".")[0] == was:
                home.name = _titled(thing, values)
        root.name = _titled(thing, values)
    if "ruin" in values:
        from ..landmarks._down import called_after

        called_after(_pieces(root), name, root.name)
    _remember(root, kind, values, base, time.perf_counter() - started, pieces)
    bpy.context.view_layer.update()
    return {"object": root.name, "kind": kind, "settings": dict(values), "on": None if base is None else base.name,
            "objects": 1 + pieces,
            "seconds": round(time.perf_counter() - started, 3)}
