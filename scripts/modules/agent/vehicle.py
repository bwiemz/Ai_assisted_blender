# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Wheeled vehicles for game engines: the wheels found on a model (``find_wheels``), an armature with
a bone per wheel and door, each part skinned to its bone (``rig``), and the numbers an engine's
wheeled-vehicle setup asks for (``report``: wheelbase, tracks, wheel size, mass, centre of mass),
and those written for an engine (``export_vehicle``, the ``AGENT_VEHICLE`` file).

A vehicle is one mesh of loose parts or a list of objects, in world space (parents, rotation and
scale count). Up is world +Z; ``forward`` says which way the vehicle faces.
"""

from __future__ import annotations

import json
import math
import re
import warnings
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import bpy
import numpy as np
import numpy.typing as npt
from mathutils import Matrix, Vector

from ._numbers import as_float, finite, number, real, shown
from ._result import returns
from ._seams import components as _components
from .checkpoint import RolledBack, transaction
from .export import EXPORT_SETTINGS, TARGETS, to_engine
from .export.layout import _write  # pyright: ignore[reportPrivateUsage] (its all-or-nothing writes)
from .parts import assign, check_name, has_parts, labels, stamp
from .rig.builder import (
    _editing,  # pyright: ignore[reportPrivateUsage] (the rig builder's Edit mode)
    _object_mode,  # pyright: ignore[reportPrivateUsage] (and its Object mode)
)

__all__ = ("RECORD", "SLOTS", "VEHICLE_FORMAT", "export_vehicle", "find_wheels", "report", "rig")

#: Wheel slots, front to rear, left before right.
SLOTS: tuple[str, ...] = ("FL", "FR", "ML", "MR", "RL", "RR")
#: The armature record ``rig`` leaves (JSON): its wheels, parts, doors and forward.
RECORD = "agent_vehicle"
#: ``export_vehicle``'s "format".
VEHICLE_FORMAT = "AGENT_VEHICLE"

_ROUND = 0.10  # a wheel's two wide extents agree within this share
_THIN = 0.90  # ... and its width is at most this share of them
_LOW = 0.40  # a wheel's centre lies in this lowest share of the vehicle's height
_LEVEL = 0.5  # a wheel's axle rises at most this (sin 30°)
_SHARED = math.cos(math.radians(45.0))  # wheels' axles lie within 45° of the direction most share
_ACROSS = 0.5  # forward must lie within 60° of the vehicle's own forward or backward
_MODIFIER = "Vehicle"  # the parts' Armature modifier
_OURS = re.compile(r"root|body|wheel_(FL|FR|ML|MR|RL|RR)|door_\d+")

Floats = npt.NDArray[np.float64]
_UP = np.array((0.0, 0.0, 1.0))


@dataclass
class _Part:
    """A loose part of a mesh object, or the whole object, in world space."""

    name: str  # the object's name, or "<object>[<index>]" for one of several loose parts
    obj: bpy.types.Object
    indices: npt.NDArray[np.int64]  # its vertices in the object's mesh
    co: Floats  # their world positions
    whole: bool  # the whole object


@dataclass
class _Wheel:
    part: str
    center: Floats
    radius: float
    width: float
    axle: Floats
    slot: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {"part": self.part, "center": self.center.tolist(), "radius": self.radius, "width": self.width,
                "axle": self.axle.tolist(), "slot": self.slot}

    def holds(self, co: Floats) -> bool:
        """Whether every point of ``co`` lies in this wheel's cylinder (a little widened)."""
        offset = co - self.center
        along = offset @ self.axle
        radial = np.linalg.norm(offset - np.outer(along, self.axle), axis=1)
        return bool(np.all(np.abs(along) <= 0.625 * self.width + 0.01) and np.all(radial <= 1.02 * self.radius + 0.005))


def _objects(value: object, arg: str) -> list[bpy.types.Object]:
    """The objects ``value`` names (an object, a collection or a list of objects or their names),
    in the order given, each once."""
    if isinstance(value, bpy.types.Object):
        items: list[object] = [value]
    elif isinstance(value, bpy.types.Collection):
        items = list(value.all_objects)
    elif isinstance(value, str | bytes) or not isinstance(value, Iterable):
        raise TypeError(f"{arg} must be an object, a collection or a list of objects (or their names), not "
                        f"{shown(value)}")
    else:
        items = list(value)
    found: dict[str, bpy.types.Object] = {}
    for item in items:
        if isinstance(item, str):
            obj = bpy.data.objects.get(item)
            if obj is None:
                raise ValueError(f"{arg} names {item!r}, which is no object")
        elif isinstance(item, bpy.types.Object):
            obj = item
        else:
            raise TypeError(f"{arg} must hold objects or their names, not {shown(item)}")
        _ = found.setdefault(obj.name, obj)
    return list(found.values())


def _meshes(objects: Sequence[bpy.types.Object]) -> list[bpy.types.Object]:
    return [obj for obj in objects if obj.type == 'MESH']


def _world(obj: bpy.types.Object) -> Floats:
    """``obj``'s mesh vertices in world space (the mesh itself: modifiers are not applied; in Edit
    Mode, as edited)."""
    if obj.mode == 'EDIT':
        _ = obj.update_from_editmode()
    mesh = cast(bpy.types.Mesh, obj.data)
    co = np.zeros(len(mesh.vertices) * 3)
    mesh.vertices.foreach_get("co", co)
    world = np.array(obj.matrix_world, dtype=np.float64)
    return co.reshape(-1, 3) @ world[:3, :3].T + world[:3, 3]


def _loose(obj: bpy.types.Object) -> list[_Part]:
    """``obj``'s loose parts (vertices joined by edges), in order of their first vertex; and the
    whole object as well when it has several."""
    mesh = cast(bpy.types.Mesh, obj.data)
    co = _world(obj)
    if not len(co):
        return []
    edges = np.zeros(len(mesh.edges) * 2, dtype=np.int64)
    mesh.edges.foreach_get("vertices", edges)
    edges = edges.reshape(-1, 2)
    labels = _components(len(co), edges[:, 0], edges[:, 1])  # each part's first vertex
    order = np.argsort(labels, kind="stable")  # each part's vertices together, in index order
    ranked = labels[order]
    starts = np.flatnonzero(np.concatenate(([True], ranked[1:] != ranked[:-1])))
    whole = _Part(obj.name, obj, np.arange(len(co)), co, True)
    if len(starts) == 1:
        return [whole]
    parts = [_Part(f"{obj.name}[{n}]", obj, indices, co[indices], False)
             for n, indices in enumerate(np.split(order, starts[1:]))]
    return [*parts, whole]


def _cylinder(part: _Part) -> _Wheel | None:
    """``part`` as a wheel if it is a near-cylinder: two principal extents within 10 % of each
    other, round between them, the third at most 90 % of them (its width, along its axle)."""
    co = part.co
    if len(co) < 6:
        return None
    mean = co.mean(axis=0)
    _, axes = np.linalg.eigh(np.cov((co - mean).T))
    local = (co - mean) @ axes
    low, high = local.min(axis=0), local.max(axis=0)
    extents = high - low
    order = np.argsort(extents)
    thin, middle, wide = (float(extents[i]) for i in order)
    if wide <= 1e-6 or wide - middle > _ROUND * wide or thin > _THIN * middle:
        return None
    axle = axes[:, order[0]]
    center = mean + axes @ (0.5 * (low + high))
    offset = co - center
    radial = np.linalg.norm(offset - np.outer(offset @ axle, axle), axis=1)
    radius = float(radial.max())
    if radius > 1.1 * 0.25 * (middle + wide):  # a square plate's corners stand out; a disc's do not
        return None
    return _Wheel(part.name, center, radius, thin, axle / float(np.linalg.norm(axle)))


def _three(value: object) -> list[object] | None:
    """``value``'s items if it is 3 of them (a list, a tuple, a mathutils.Vector, a numpy array),
    else None."""
    if isinstance(value, str | bytes | Mapping):
        return None
    try:  # a Vector iterates by index, not as an Iterable
        items = list(cast(Iterable[object], value))
    except TypeError:
        return None
    return items if len(items) == 3 else None


def _forward(value: object) -> Floats:
    """``forward`` as a unit level direction."""
    items = _three(value)
    if items is None:
        raise ValueError(f"forward must be 3 numbers (a direction), not {shown(value)}")
    if not all(real(v) and finite(v) for v in items):
        raise ValueError(f"forward must be 3 finite numbers, not {shown(value)}")
    level = np.array([float(cast(float, items[0])), float(cast(float, items[1])), 0.0])
    size = float(np.linalg.norm(level))
    if size <= 1e-6:
        raise ValueError(f"forward must point along the ground (not straight up or down), not {shown(value)}")
    return level / size


def _frame(axles: Sequence[Floats], given: Floats) -> tuple[Floats, Floats]:
    """The vehicle's (forward, right), level and unit: right along its axles (on the whole), forward
    square to them on the side ``given`` points to."""
    first = axles[0]
    total = np.sum([axle if float(axle @ first) >= 0.0 else -axle for axle in axles], axis=0)
    total[2] = 0.0
    if float(np.linalg.norm(total)) <= 1e-6:
        raise ValueError("wheels: their axles stand upright, but a wheel's axle runs across the vehicle, near "
                         "level")
    right = total / float(np.linalg.norm(total))
    ahead = np.cross(_UP, right)
    lined = float(ahead @ given)
    if abs(lined) < _ACROSS:
        raise ValueError(f"forward {given.round(3).tolist()} runs across the vehicle: its axles run along "
                         f"{right.round(3).tolist()}, so forward is {ahead.round(3).tolist()} or its opposite")
    return (ahead, right) if lined > 0.0 else (-ahead, -right)


def _slotted(wheels: list[_Wheel], given: Floats) -> list[_Wheel]:
    """``wheels`` with their slots, axles turned to the vehicle's right, in slot order."""
    if not wheels:
        return []
    ahead, right = _frame([w.axle for w in wheels], given)
    middle = np.mean([w.center for w in wheels], axis=0)
    gap = float(np.mean([w.radius for w in wheels]))
    ordered = sorted(wheels, key=lambda w: -float((w.center - middle) @ ahead))
    axles: list[list[_Wheel]] = []
    for wheel in ordered:
        if axles and float((axles[-1][-1].center - wheel.center) @ ahead) <= gap:
            axles[-1].append(wheel)
        else:
            axles.append([wheel])
    paired = all(len(a) == 2 and float((a[0].center - a[1].center) @ right) != 0.0 for a in axles)
    if len(axles) not in (2, 3) or not paired:
        where = ", ".join(f"{w.part} at {w.center.round(3).tolist()}" for w in wheels)
        raise ValueError(f"found {_count(len(wheels), 'wheel')} in {_count(len(axles), 'axle')} ({where}); slots "
                         f"need 2 or 3 axles of a left and a right wheel: pass wheels yourself")
    names = ("F", "R") if len(axles) == 2 else ("F", "M", "R")
    for letter, pair in zip(names, axles, strict=True):
        for wheel in pair:
            wheel.slot = letter + ("R" if float((wheel.center - middle) @ right) > 0.0 else "L")
            wheel.axle = wheel.axle if float(wheel.axle @ right) >= 0.0 else -wheel.axle
        if pair[0].slot == pair[1].slot:
            raise ValueError(f"found two wheels on one side of the {letter} axle: pass wheels yourself")
    return sorted(wheels, key=lambda w: SLOTS.index(w.slot))


def _count(number: int, noun: str) -> str:
    """``number`` and ``noun``, plural unless it is 1."""
    return f"{number} {noun}{'' if number == 1 else 's'}"


def _across(wheels: list[_Wheel]) -> list[_Wheel]:
    """The ``wheels`` whose axles lie within 45° of the direction most of them share (the widest
    break a tie): round fog lamps or a spare wheel facing ahead are not wheels."""
    if not wheels:
        return wheels
    axles = np.array([wheel.axle for wheel in wheels])
    near = np.abs(axles @ axles.T) >= _SHARED
    best = max(range(len(wheels)), key=lambda i: (int(near[i].sum()), wheels[i].radius))
    return [wheel for wheel, keep in zip(wheels, near[best].tolist(), strict=True) if keep]


def _found(objects: Sequence[bpy.types.Object], loose: Mapping[str, list[_Part]] | None = None) -> list[_Wheel]:
    """Near-cylinders in the lowest 40 % of ``objects``, their axles near level and across the
    vehicle as most of theirs are; one per wheel (the widest round part, so a rim inside a tyre
    does not count again). ``loose`` holds each object's ``_loose`` parts when they are known."""
    parts = [part for obj in _meshes(objects) for part in (_loose(obj) if loose is None else loose[obj.name])]
    if not parts:
        return []
    heights = np.concatenate([part.co[:, 2] for part in parts if part.whole])
    bottom, top = float(heights.min()), float(heights.max())
    limit = bottom + _LOW * (top - bottom)
    found: list[_Wheel] = []
    for part in parts:
        if float(part.co[:, 2].min()) > limit:  # its centre cannot lie low enough
            continue
        wheel = _cylinder(part)
        if wheel is None or abs(float(wheel.axle[2])) > _LEVEL or wheel.center[2] > limit:
            continue
        found.append(wheel)
    by_size = sorted(_across(found), key=lambda w: (-round(w.radius, 6), "[" in w.part, w.part))
    kept: list[_Wheel] = []
    for wheel in by_size:
        if not any(float(np.linalg.norm(wheel.center - other.center)) <= 0.5 * other.radius for other in kept):
            kept.append(wheel)
    return kept


def find_wheels(obj_or_parts: object, *,
                forward: Sequence[float] | Vector | Floats = (0.0, -1.0, 0.0)) -> list[dict[str, Any]]:
    """
    Find a vehicle's wheels: loose parts or objects shaped like a wheel (a near-cylinder: two
    principal extents within 10 % of each other and round between them, the third, its width,
    smaller) whose centres lie in the lowest 40 % of the vehicle, axles within 30° of level and
    within 45° of the direction most such parts' axles share (round fog lamps or a spare wheel
    facing ahead are not wheels). A rim or hub inside a tyre is one wheel with it. Each gets a slot from where it stands: ``FL``,
    ``FR``, ``RL``, ``RR`` (front/rear, left/right), and ``ML``, ``MR`` for a middle axle.

    Front and rear come from the vehicle itself: its axles fix the line it drives along, and
    ``forward`` only says which way along it is ahead, so a car turned on the ground keeps its
    slots. Meshes are read as they are (modifiers not applied: a wheel a Mirror modifier makes
    is not seen); a mesh in Edit Mode is read as edited.

    :param obj_or_parts: The vehicle: a mesh of loose parts, or its objects (a list of objects
        or their names, or a collection); other objects are ignored.
    :param forward: The way the vehicle faces, roughly (world space; Blender's convention for
        a vehicle is -Y): 3 numbers (a list, a tuple, a ``mathutils.Vector`` or a numpy array).
        It must lie within 60° of the vehicle's line.
    :return: One dict per wheel, in slot order: "part" (its object's name, or ``Name[i]`` for
        loose part i of an object), "center" (world [x, y, z]), "radius", "width" (metres),
        "axle" (unit, toward the vehicle's right) and "slot". Empty if there are no wheels.
    :raises TypeError: For ``obj_or_parts`` that is not objects or names.
    :raises ValueError: For an unknown name, nothing given, a ``forward`` that is not a level
        direction or runs across the vehicle, or wheels that do not make 2 or 3 axles of a left
        and a right wheel (the message lists them).
    """
    objects = _objects(obj_or_parts, "obj_or_parts")
    given = _forward(forward)
    if not objects:
        raise ValueError("obj_or_parts holds nothing: give the vehicle's mesh or parts")
    return [wheel.as_dict() for wheel in _slotted(_found(objects), given)]


def _wheels(value: object, given: Floats) -> list[_Wheel]:
    """``wheels`` as ``find_wheels`` gives them (any JSON a caller sends), checked."""
    if isinstance(value, str | bytes | Mapping) or not isinstance(value, Sequence):
        raise TypeError(f"wheels must be a list of wheels as find_wheels gives them, not {shown(value)}")
    wheels: list[_Wheel] = []
    for i, item in enumerate(value):
        where = f"wheels[{i}]"
        if not isinstance(item, Mapping):
            raise TypeError(f"{where} must be a dict as find_wheels gives, not {shown(item)}")
        entry = cast(Mapping[str, object], item)
        points: dict[str, Floats] = {}
        for key in ("center", "axle"):
            raw = entry.get(key)
            items = _three(raw)
            if items is None:
                raise ValueError(f"{where}['{key}'] must be 3 numbers, not {shown(raw)}")
            for v in items:
                if not (real(v) and finite(v)):
                    raise ValueError(f"{where}['{key}'] must be 3 finite numbers, not {shown(raw)}")
            points[key] = np.array([float(cast(float, v)) for v in items])
        size = float(np.linalg.norm(points["axle"]))
        if size <= 1e-9:
            raise ValueError(f"{where}['axle'] must be a direction, not zero")
        radius = number(entry.get("radius"), f"{where}['radius']", low=0.0, above=True)
        width = number(entry.get("width"), f"{where}['width']", low=0.0, above=True)
        slot = entry.get("slot")
        if slot not in SLOTS:
            raise ValueError(f"{where}['slot'] must be one of {', '.join(SLOTS)}, not {shown(slot)}")
        if any(w.slot == slot for w in wheels):
            raise ValueError(f"wheels hold slot {slot!r} twice")
        part = entry.get("part", "")
        wheels.append(_Wheel(part if isinstance(part, str) else "", points["center"], radius, width,
                             points["axle"] / size, cast(str, slot)))
    if wheels:
        _ = _frame([w.axle for w in wheels], given)
    return wheels


def _bounds(points: Floats, ahead: Floats, right: Floats) -> tuple[Floats, Floats]:
    """The low and high (ahead, right, up) coordinates of ``points``."""
    local = np.column_stack((points @ ahead, points @ right, points[:, 2]))
    return local.min(axis=0), local.max(axis=0)


def _hinge(door: bpy.types.Object, ahead: Floats, right: Floats, middle: float) -> tuple[Floats, Floats]:
    """A door's hinge: its bounds' forward-most vertical edge on the outside, bottom and top
    (world)."""
    low, high = _bounds(_world(door), ahead, right)
    side = high[1] if abs(high[1] - middle) >= abs(low[1] - middle) else low[1]
    base = ahead * high[0] + right * side
    return base + _UP * low[2], base + _UP * high[2]


def rig(body: object, wheels: Sequence[Mapping[str, Any]] | None = None, *, doors: Sequence[bpy.types.Object] = (),
        forward: Sequence[float] | Vector | Floats = (0.0, -1.0, 0.0), name: str | None = None,
        part: str | None = None) -> bpy.types.Object:
    """
    Rig a vehicle for an engine's wheeled-vehicle setup: an armature with ``root`` on the ground
    under the vehicle's middle, ``body`` at its middle, ``wheel_<slot>`` at each wheel's centre
    along its axle (toward the right; Z up, so the bone spins about its own Y), and ``door_<i>``
    at each door's hinge (its bounds' forward-most vertical edge on the outside, bottom to top).
    Every part is weighted 1.0 to its bone: a wheel's loose parts (everything inside its
    cylinder: tyre, rim, hub) to it, each door to its bone, the rest to ``body``. Parts are
    parented to the armature where they stand and get an Armature modifier ("Vehicle"; a re-rig
    moves it to the new armature); vertex groups named as the bones are replaced. A part whose
    mesh other objects use too (a linked duplicate) is given its own copy first, since weights
    live on the mesh; what is not rigged keeps the shared one. The armature
    takes the parts' common parent and faces ``forward`` in its own space, so ``report`` gives
    the same numbers wherever the vehicle stands. Each face is put in a part (``agent.parts``,
    replacing the parts it had) named for its bone: ``body``, ``door_<i>``, and ``wheel_f_L``,
    ``wheel_r_R`` and so on for ``wheel_FL``, ``wheel_RR`` (part names end in ``_L`` or ``_R``);
    a UserWarning names the objects and parts stamped by hand that this replaced.

    :param body: The vehicle, as ``find_wheels`` takes it.
    :param wheels: As ``find_wheels`` gives them; found when None. ``[]`` rigs a vehicle without
        wheels.
    :param doors: Door objects (or their names), each a separate mesh; door_0, door_1... in order.
    :param forward: As for ``find_wheels``.
    :param name: The armature's name; ``<body>_Rig`` by default (the largest part not a wheel or
        door), numbered the Blender way if taken.
    :param part: Put every face in this one part instead.
    :return: The armature object, in the body's collection.
    :raises TypeError: For ``body``, ``wheels`` or ``doors`` of the wrong kind.
    :raises ValueError: For an unknown name, no mesh, no wheels found (pass ``wheels=[]`` for a
        vehicle without), a wheel holding no loose part, bad wheel values, a door that is a wheel,
        a part in Edit Mode, a bad ``forward``, ``name`` or ``part``. Nothing is changed then.
    """
    own_part = None if part is None else check_name(part)
    parts = _meshes(_objects(body, "body"))
    if not parts:
        raise ValueError(f"body holds no mesh: give the vehicle's mesh or parts, not {shown(body)}")
    if not any(len(cast(bpy.types.Mesh, obj.data).vertices) for obj in parts):
        raise ValueError(f"body holds only empty meshes: give the vehicle's mesh or parts, not {shown(body)}")
    gates = _objects(doors, "doors")
    for obj in [*parts, *gates]:
        if obj.mode == 'EDIT':
            raise ValueError(f"body: {obj.name!r} is in Edit Mode, which would drop the weights rig gives its "
                             f"mesh when it leaves: leave Edit Mode first")
    for door in gates:
        if door.type != 'MESH':
            raise ValueError(f"doors must be mesh objects, not {door.name!r} ({door.type})")
        if not len(cast(bpy.types.Mesh, door.data).vertices):
            raise ValueError(f"doors holds {door.name!r}, an empty mesh (a door's shape gives its hinge)")
    given = _forward(forward)
    if name is not None and (not isinstance(cast(object, name), str) or not name.strip()):
        raise ValueError(f"name must be a non-empty name, not {shown(name)}")
    everything = [*parts, *(door for door in gates if door not in parts)]
    loose = {obj.name: _loose(obj) for obj in everything}
    if wheels is None:
        found = _found(everything, loose)
        if not found:
            raise ValueError("found no wheels on body (wheels are loose parts or objects shaped like one): "
                             "pass wheels, or wheels=[] for a vehicle without")
        rolling = _slotted(found, given)
    else:
        rolling = _wheels(wheels, given)
    for door in gates:
        inside = next((wheel for wheel in rolling if wheel.holds(_world(door))), None)
        if inside is not None:
            raise ValueError(f"doors: {door.name!r} is a wheel (it lies inside the {inside.slot} wheel), not a door")
    # Each object's vertices to their bones.
    names = {door.name: f"door_{i}" for i, door in enumerate(gates)}
    groups: dict[str, dict[str, list[int]]] = {}
    claimed = {wheel.slot: 0 for wheel in rolling}
    for obj in everything:
        own: dict[str, list[int]] = {}
        if obj.name in names:
            own[names[obj.name]] = list(range(len(cast(bpy.types.Mesh, obj.data).vertices)))
        else:
            pieces = loose[obj.name]
            for piece in [p for p in pieces if not p.whole] or pieces:
                bone = "body"
                for wheel in rolling:
                    if wheel.holds(piece.co):
                        bone = f"wheel_{wheel.slot}"
                        claimed[wheel.slot] += 1
                        break
                own.setdefault(bone, []).extend(piece.indices.tolist())
        groups[obj.name] = own
    for wheel in rolling:
        if not claimed[wheel.slot]:
            raise ValueError(f"wheels: the {wheel.slot} wheel at {wheel.center.round(3).tolist()} holds no loose part "
                             f"(a wheel must be its own loose part or object)")
    # The vehicle's frame and where its bones go.
    ahead, right = _frame([w.axle for w in rolling], given) if rolling else (given, np.cross(given, _UP))
    for wheel in rolling:  # every axle toward the right, as find_wheels gives them
        wheel.axle = wheel.axle if float(wheel.axle @ right) >= 0.0 else -wheel.axle
    points = np.concatenate([_world(obj) for obj in everything])
    low, high = _bounds(points, ahead, right)
    middle = 0.5 * (low + high)
    root = ahead * middle[0] + right * middle[1] + _UP * low[2]
    turn = math.atan2(float(ahead[1]), float(ahead[0])) - math.atan2(float(given[1]), float(given[0]))
    placed = Matrix.Translation(root.tolist()) @ Matrix.Rotation(turn, 4, 'Z')
    inverse = np.array(placed.inverted(), dtype=np.float64)  # the armature's own matrix, once it has one

    def local(point: Floats) -> Vector:
        return Vector((inverse[:3, :3] @ point + inverse[:3, 3]).tolist())

    length = max(0.25 * float(high[0] - low[0]), 0.1)
    wheel_only = {o.name for o in everything if groups[o.name] and all(n.startswith("wheel_") for n in groups[o.name])}
    rest = [o for o in everything if o.name not in names and o.name not in wheel_only]

    def extent(obj: bpy.types.Object) -> float:
        co = _world(obj)
        return float(np.prod(np.ptp(co, axis=0) + 1e-9)) if len(co) else -1.0

    reference = max(rest or everything, key=extent)
    label = name if name is not None else f"{reference.name}_Rig"
    parent = reference.parent if all(obj.parent == reference.parent for obj in everything) else None
    while parent is not None and parent.type == 'ARMATURE' and RECORD in parent:
        parent = parent.parent
    collection = reference.users_collection[0] if reference.users_collection else bpy.context.collection
    record = {"forward": given.tolist(), "parts": [obj.name for obj in everything],
              "doors": [door.name for door in gates],
              "wheels": [{"slot": w.slot, "radius": w.radius, "width": w.width} for w in rolling]}
    armature: bpy.types.Object | None = None
    replaced: dict[str, list[str]] = {}  # each object's parts, stamped by hand, that its bones' replaced
    try:
        with transaction():
            data = bpy.data.armatures.new(label)
            armature = bpy.data.objects.new(label, data)
            collection.objects.link(armature)
            armature.parent = parent
            armature.matrix_world = placed
            # Under a parent scaled unevenly and turned, ``placed`` would need a shear, which an
            # object's location, rotation and scale cannot hold: the bones go where the matrix
            # Blender keeps puts them.
            outer = np.identity(4) if parent is None else np.array(parent.matrix_world, dtype=np.float64)
            held = outer @ np.array(armature.matrix_parent_inverse, dtype=np.float64) @ np.array(
                armature.matrix_basis, dtype=np.float64)
            inverse = np.linalg.inv(held)
            record["scale"] = abs(float(np.linalg.det(held[:3, :3]))) ** (1.0 / 3.0)
            turn_back = inverse[:3, :3]
            upward = Vector((turn_back @ _UP).tolist())
            heading = Vector((turn_back @ ahead).tolist()) * length
            own_forward = turn_back @ ahead
            own_forward[2] = 0.0
            record["forward"] = (own_forward / max(float(np.linalg.norm(own_forward)), 1e-12)).tolist()
            with _object_mode(), _editing(armature) as editing:
                base = editing.edit_bones.new("root")
                base.head = local(root)
                base.tail = base.head + heading
                base.align_roll(upward)
                hull = editing.edit_bones.new("body")
                centre = local(ahead * middle[0] + right * middle[1] + _UP * middle[2])
                hull.head, hull.tail = centre, centre + heading
                hull.align_roll(upward)
                hull.parent = base
                for wheel in rolling:
                    bone = editing.edit_bones.new(f"wheel_{wheel.slot}")
                    head = local(wheel.center)
                    bone.head = head
                    bone.tail = head + Vector((turn_back @ wheel.axle).tolist()) * max(wheel.radius, 0.05)
                    bone.align_roll(upward)
                    bone.parent = base
                for i, door in enumerate(gates):
                    bottom, top = _hinge(door, ahead, right, float(middle[1]))
                    bone = editing.edit_bones.new(f"door_{i}")
                    bone.head, bone.tail = local(bottom), local(top)
                    if (bone.tail - bone.head).length < 1e-4:
                        bone.tail = bone.head + Vector((0.0, 0.0, 0.1))
                    bone.parent = hull
            armature[RECORD] = json.dumps(record)
            # Weights live on the mesh: a part sharing its mesh (a linked duplicate) gets its own.
            users = Counter(cast(bpy.types.Mesh, o.data).name_full for o in bpy.data.objects if o.type == 'MESH')
            for obj in everything:
                mesh = cast(bpy.types.Mesh, obj.data)
                if users[mesh.name_full] > 1:
                    users[mesh.name_full] -= 1
                    obj.data = mesh.copy()
            for obj in everything:
                for group in [g for g in obj.vertex_groups if _OURS.fullmatch(g.name)]:
                    obj.vertex_groups.remove(group)
                for bone_name, indices in groups[obj.name].items():
                    obj.vertex_groups.new(name=bone_name).add(indices, 1.0, 'REPLACE')
                if own_part is not None:
                    _ = stamp(obj, own_part)
                else:
                    wanted = _face_parts(obj, groups[obj.name])
                    if has_parts(obj):
                        had = labels(obj, strict=False)
                        lost = sorted({old for old, new in zip(had, wanted, strict=True) if old is not None and old != new})
                        if lost:
                            replaced[obj.name] = lost
                    _ = assign(obj, wanted)
                modifier = next((m for m in obj.modifiers if m.type == 'ARMATURE' and m.name == _MODIFIER), None)
                if modifier is None:
                    modifier = obj.modifiers.new(_MODIFIER, 'ARMATURE')
                cast(bpy.types.ArmatureModifier, modifier).object = armature
                where = obj.matrix_world.copy()
                obj.parent = armature
                obj.matrix_parent_inverse = Matrix.Identity(4)
                obj.matrix_world = where
    except RolledBack as rolled:
        raise rolled.original from None
    assert armature is not None
    if replaced:
        warnings.warn("rig put every face in its bone's part, replacing parts stamped by hand: "
                      + "; ".join(f"{name!r} ({', '.join(lost)})" for name, lost in replaced.items()), stacklevel=2)
    return armature


def _face_parts(obj: bpy.types.Object, groups: Mapping[str, list[int]]) -> list[str | None]:
    """Each face's part name, from the bone its first vertex is weighted to (None if none)."""
    mesh = cast(bpy.types.Mesh, obj.data)
    bone_of = np.full(len(mesh.vertices), -1, dtype=np.int64)
    names: list[str] = []
    for i, (bone, indices) in enumerate(groups.items()):
        bone_of[np.asarray(indices, dtype=np.int64)] = i
        names.append(f"wheel_{bone[6].lower()}_{bone[7]}" if bone.startswith("wheel_") else bone)
    starts = np.zeros(len(mesh.polygons), dtype=np.int64)
    mesh.polygons.foreach_get("loop_start", starts)
    loops = np.zeros(len(mesh.loops), dtype=np.int64)
    mesh.loops.foreach_get("vertex_index", loops)
    return [None if b < 0 else names[b] for b in bone_of[loops[starts]].tolist()]


def _volume(obj: bpy.types.Object) -> tuple[float, Floats]:
    """``obj``'s volume (as evaluated, world space) and its centroid. Each loose part is measured
    from its own middle and counts whichever way its faces turn: an open part (a body without an
    underside) weighs the same wherever it stands, and a part turned inside out (mirrored, its
    normals not recalculated) does not cancel another."""
    source = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    mesh = source.to_mesh()
    if mesh is None:  # no geometry to weigh
        source.to_mesh_clear()
        return 0.0, np.array(obj.matrix_world.translation[:], dtype=np.float64)
    try:
        mesh.calc_loop_triangles()
        co = np.zeros(len(mesh.vertices) * 3)
        mesh.vertices.foreach_get("co", co)
        tris = np.zeros(len(mesh.loop_triangles) * 3, dtype=np.int64)
        mesh.loop_triangles.foreach_get("vertices", tris)
    finally:
        source.to_mesh_clear()
    world = np.array(obj.matrix_world, dtype=np.float64)
    co = co.reshape(-1, 3) @ world[:3, :3].T + world[:3, 3]
    if not len(tris):
        return 0.0, co.mean(axis=0) if len(co) else world[:3, 3]
    tris = tris.reshape(-1, 3)
    labels = _components(len(co), np.concatenate((tris[:, 0], tris[:, 1])), np.concatenate((tris[:, 1], tris[:, 2])))
    _, piece = np.unique(labels, return_inverse=True)
    count = int(piece.max()) + 1
    middles = np.column_stack([np.bincount(piece, weights=co[:, k], minlength=count) for k in range(3)])
    middles /= np.bincount(piece, minlength=count)[:, None]
    owner = piece[tris[:, 0]]
    r = middles[owner]
    a, b, c = (co[tris[:, k]] for k in range(3))
    signed = np.einsum("ij,ij->i", a - r, np.cross(b - r, c - r)) / 6.0
    volumes = np.bincount(owner, weights=signed, minlength=count)
    weighted = signed[:, None] * (r + a + b + c) / 4.0
    moments = np.column_stack([np.bincount(owner, weights=weighted[:, k], minlength=count) for k in range(3)])
    total = float(np.abs(volumes).sum())
    if total <= 1e-12:
        return 0.0, co.mean(axis=0)
    return total, (np.sign(volumes)[:, None] * moments).sum(axis=0) / total


def _record(armature: bpy.types.Object) -> tuple[Floats, list[tuple[str, float, float]], list[str]]:
    """``armature``'s ``rig`` record, checked: forward (unit, level), its wheels (slot, radius,
    width) and its parts' names."""
    stored = armature.get(RECORD) if armature.type == 'ARMATURE' else None
    text = stored if isinstance(stored, str) else ""
    if not text:
        raise ValueError(f"armature {armature.name!r} was not made by vehicle.rig")

    def damaged(what: str) -> ValueError:
        return ValueError(f"armature {armature.name!r} has a damaged vehicle.rig record (its {what}): rig the "
                          f"vehicle again")

    try:
        loaded: object = json.loads(text)
    except ValueError:
        raise damaged("text is not JSON") from None
    if not isinstance(loaded, dict):
        raise damaged("text is not a dict")
    record = cast(dict[str, object], loaded)
    raw = record.get("forward")
    if isinstance(raw, str | bytes) or not isinstance(raw, Sequence) or len(raw) != 3 \
            or not all(real(v) and finite(v) for v in raw):
        raise damaged("forward")
    ahead = np.array([as_float(cast(float, raw[0])), as_float(cast(float, raw[1])), 0.0])
    size = float(np.linalg.norm(ahead))
    if size <= 1e-9:
        raise damaged("forward")
    listed = record.get("wheels")
    if not isinstance(listed, list):
        raise damaged("wheels")
    wheels: list[tuple[str, float, float]] = []
    for item in cast(list[object], listed):
        entry = cast(dict[str, object], item) if isinstance(item, dict) else {}
        slot, radius, width = entry.get("slot"), entry.get("radius"), entry.get("width")
        if not isinstance(slot, str) or slot not in SLOTS or not real(radius) or not real(width) \
                or not finite(radius) or not finite(width) or float(radius) <= 0.0 or float(width) <= 0.0:
            raise damaged("wheels")
        wheels.append((slot, float(radius), float(width)))
    names = record.get("parts")
    if not isinstance(names, list) or not all(isinstance(n, str) for n in cast(list[object], names)):
        raise damaged("parts")
    return ahead / size, wheels, cast(list[str], names)


def _grown(armature: bpy.types.Object) -> float:
    """How many times larger ``armature`` stands than when ``rig`` made it: the cube root of its
    volume scale over the one its record kept (1 for a record from before one was kept)."""
    loaded = cast(dict[str, object], json.loads(cast(str, armature[RECORD])))
    kept = loaded.get("scale", 1.0)
    if not (real(kept) and finite(kept)) or float(kept) <= 0.0:
        raise ValueError(f"armature {armature.name!r} has a damaged vehicle.rig record (its scale): rig the "
                         f"vehicle again")
    now = abs(float(np.linalg.det(np.array(armature.matrix_world, dtype=np.float64)[:3, :3]))) ** (1.0 / 3.0)
    return now / float(kept)


@returns("wheelbase", "track_front", "track_rear", "wheel_radius", "wheel_width", "mass", "center_of_mass")
def report(armature: bpy.types.Object, *, density: float = 150.0) -> dict[str, Any]:
    """
    The numbers an engine's wheeled vehicle (Unreal's ChaosWheeledVehicle and the like) is set up
    with, from a ``rig``: wheelbase (front to rear axle, along forward), the front and rear
    tracks (between the left and right wheels' centres, across), the wheels' mean radius and
    width, the mass (every part's volume times ``density``: each loose part measured from its own
    middle, so an open one, a body without an underside, weighs the same wherever it stands, if
    less than closed) and the centre of mass. Write it next to the vehicle's export. All are of
    the vehicle as it stands: an armature scaled since ``rig`` scales the lengths with it (a
    wheel's radius and width by the cube root of its volume scale) and the mass with the parts.

    :param armature: An armature ``rig`` made.
    :param density: Kilograms per cubic metre, over 0 (150 is a car's mass over its volume).
    :return: "wheelbase", "track_front", "track_rear", "wheel_radius", "wheel_width" (metres; 0
        without such wheels), "mass" (kg) and "center_of_mass" ([x, y, z] metres in the
        armature's own space: from its root, with forward as ``rig`` was given it).
    :raises TypeError: If ``armature`` is not an object.
    :raises ValueError: For an object ``rig`` did not make, a damaged record, a wheel bone or a
        part gone since, an armature scaled to nothing, or ``density`` not over 0.
    """
    if not isinstance(cast(object, armature), bpy.types.Object):
        raise TypeError(f"armature must be an object, not {shown(armature)}")
    weight = number(density, "density", low=0.0, above=True)
    ahead, wheels, names = _record(armature)
    bones = cast(bpy.types.Armature, armature.data).bones
    heads: dict[str, Floats] = {}
    for slot, _radius, _width in wheels:
        bone = bones.get(f"wheel_{slot}")
        if bone is None:
            raise ValueError(f"armature {armature.name!r} has lost its bone 'wheel_{slot}': rig the vehicle again")
        heads[slot] = np.array(bone.head_local, dtype=np.float64)
    world = np.array(armature.matrix_world, dtype=np.float64)
    volume_scale = abs(float(np.linalg.det(world[:3, :3])))
    if volume_scale <= 1e-12:
        raise ValueError(f"armature {armature.name!r} is scaled to nothing (its scale is "
                         f"{[round(s, 6) for s in armature.scale]}): its own space has no size")
    # Lengths where the vehicle stands: the armature's forward and right, and its bones, in the world.
    ahead = world[:3, :3] @ ahead
    ahead /= float(np.linalg.norm(ahead))
    right = np.cross(ahead, world[:3, :3] @ _UP)
    right /= max(float(np.linalg.norm(right)), 1e-12)
    heads = {slot: world[:3, :3] @ head + world[:3, 3] for slot, head in heads.items()}
    scale = _grown(armature)

    def axle(letter: str) -> Floats | None:
        found = [heads[s] for s in (letter + "L", letter + "R") if s in heads]
        return np.mean(found, axis=0) if found else None

    def track(letter: str) -> float:
        left, rightmost = heads.get(letter + "L"), heads.get(letter + "R")
        return 0.0 if left is None or rightmost is None else abs(float((rightmost - left) @ right))

    front, rear = axle("F"), axle("R")
    wheelbase = 0.0 if front is None or rear is None else abs(float((front - rear) @ ahead))
    total = 0.0
    moment = np.zeros(3)
    for part_name in names:
        part = bpy.data.objects.get(part_name)
        if part is None:
            raise ValueError(f"armature {armature.name!r}: its part {part_name!r} is gone")
        volume, centroid = _volume(part)
        total += volume
        moment += volume * centroid
    centre = moment / total if total > 0.0 else world[:3, 3]
    inverse = np.linalg.inv(world)
    return {
        "wheelbase": wheelbase, "track_front": track("F"), "track_rear": track("R"),
        "wheel_radius": scale * float(np.mean([radius for _slot, radius, _width in wheels])) if wheels else 0.0,
        "wheel_width": scale * float(np.mean([width for _slot, _radius, width in wheels])) if wheels else 0.0,
        "mass": total * weight, "center_of_mass": (inverse[:3, :3] @ centre + inverse[:3, 3]).tolist(),
    }


@returns("format", "target", "units", "armature", "forward", "wheels", "wheelbase", "track_front", "track_rear", "mass",
         "center_of_mass", "filepath",
         nested={"units": ("per_meter",), "wheels": ("slot", "bone", "position", "radius", "width")})
def export_vehicle(armature: bpy.types.Object, filepath: str, *, target: str = "UE5") -> dict[str, Any]:
    """
    Write a ``rig``'s vehicle for an engine's wheeled-vehicle setup (Unreal's
    ChaosWheeledVehicleMovementComponent and the like), in the engine's axes and units
    (``export.to_engine``): a contract for game code, which BlenderAgent's Unreal plugin imports as
    a ``UAgentVehicleData``. The file is JSON:

    - "format": ``"AGENT_VEHICLE"``; "target": ``UE5``, ``UNITY`` or ``GODOT``; "units":
      {"per_meter"} (engine units in a metre; every position and length is in them); "armature":
      its name.
    - "forward": the way the vehicle faces, a unit direction. Unreal's Chaos vehicles drive along
      +X, so for UE5 rig the vehicle facing Blender's +X (``rig(..., forward=(1, 0, 0))``); the
      plugin warns of any other.
    - "wheels": per wheel, front to rear and left before right: {"slot" (``SLOTS``), "bone"
      (``wheel_<slot>``, where the engine's wheel setup attaches it), "position" (its centre),
      "radius", "width"}.
    - "wheelbase", "track_front", "track_rear": as ``report`` gives them, in engine units.
    - "mass": kilograms (``report``'s, at its default density), over 0; "center_of_mass": a
      position.
    - "filepath": where it was written.

    Positions are in the armature's own space (from its origin, where ``rig`` put the root bone on
    the ground under the vehicle's middle), converted as points: the space of the vehicle's
    skeletal mesh when it is exported standing at the origin. So the file is the same wherever the
    vehicle stands; an armature scaled since ``rig`` scales its positions and lengths with it, as
    ``report``'s.

    :param armature: An armature ``rig`` made.
    :param filepath: The ``.json`` file to write (its folder is made; a file there is replaced; on
        failure nothing is left).
    :param target: ``UE5``, ``UNITY`` or ``GODOT``.
    :return: What was written.
    :raises TypeError: If ``armature`` is not an object.
    :raises ValueError: As ``report`` for ``armature``; for a vehicle without wheels, or of no
        mass (its parts without volume), which an engine's wheeled vehicle cannot be; or for a bad
        target or file path.
    """
    if not isinstance(cast(object, armature), bpy.types.Object):
        raise TypeError(f"armature must be an object, not {shown(armature)}")
    if not isinstance(cast(object, target), str) or target.upper() not in TARGETS:
        raise ValueError(f"target must be one of {', '.join(TARGETS)}, not {shown(target)}")
    target = target.upper()
    if not isinstance(cast(object, filepath), str) or not filepath.strip():
        raise ValueError(f"filepath must name a .json file, not {shown(filepath)}")
    path = Path(bpy.path.abspath(filepath))
    if path.suffix.lower() != ".json":
        raise ValueError(f"filepath must name a .json file, not {filepath!r}")
    numbers = report(armature)
    ahead, wheels, _names = _record(armature)
    if not wheels:
        raise ValueError(f"armature {armature.name!r} has no wheels: an engine's wheeled vehicle needs one "
                         "(report gives a vehicle's numbers without)")
    if numbers["mass"] <= 0.0:
        raise ValueError(f"armature {armature.name!r} has no mass (its parts have no volume): an engine's vehicle "
                         "needs a mass over 0")
    engine = to_engine(target)
    per_meter = float(EXPORT_SETTINGS[target]["per_meter"])
    bones = cast(bpy.types.Armature, armature.data).bones
    grown = _grown(armature)

    def point(value: Sequence[float]) -> list[float]:
        return (engine @ np.array(value, dtype=np.float64)).tolist()

    result: dict[str, Any] = {
        "format": VEHICLE_FORMAT, "target": target, "units": {"per_meter": per_meter}, "armature": armature.name,
        "forward": ((engine / per_meter) @ ahead).tolist(),
        "wheels": [{"slot": slot, "bone": f"wheel_{slot}",
                    "position": point([grown * v for v in bones[f"wheel_{slot}"].head_local]),
                    "radius": grown * radius * per_meter, "width": grown * width * per_meter}
                   for slot, radius, width in wheels],
        "wheelbase": numbers["wheelbase"] * per_meter, "track_front": numbers["track_front"] * per_meter,
        "track_rear": numbers["track_rear"] * per_meter, "mass": numbers["mass"],
        "center_of_mass": point([grown * v for v in numbers["center_of_mass"]]), "filepath": str(path),
    }
    _write([(path, json.dumps(result, indent=2))])
    return result
