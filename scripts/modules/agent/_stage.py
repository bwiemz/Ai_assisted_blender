# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
What a scene is about, and what stands round it: for ``agent.lighting`` and ``agent.shots``, which both ask
where the subject is, which way it faces, whether it is indoors, and what is in the way.
"""

from __future__ import annotations

__all__ = ("Stage", "Subject", "room_at", "sphere", "stage", "subject_of")

import math
from collections.abc import Collection, Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any, cast

import bpy
import numpy as np
import numpy.typing as npt
from mathutils import Vector

from ._nearest import Surface
from ._numbers import shown

Floats = npt.NDArray[np.float64]
Ints = npt.NDArray[np.int64]
Bools = npt.NDArray[np.bool_]

_SURFACES = frozenset({"MESH", "CURVE", "SURFACE", "META", "FONT"})
#: Marks what a mood or a shot put into the scene: no subject, and in nobody's way.
OWN = "agent_stage"
_MOST_TRIANGLES = 6_000_000
_MOST_COPIES = 400_000


@dataclass(eq=False)
class Stage:
    """The surfaces of a scene, for rays."""

    surface: Surface
    owners: list[bpy.types.Object]
    #: The index into ``owners`` of each triangle's object.
    owner: npt.NDArray[np.int32]
    #: Things many times over (trees): the middle of each one's foot, how wide and how tall it is, n x 5.
    copies: Floats = field(default_factory=lambda: np.zeros((0, 5)))

    def cast(self, origins: Floats, directions: Floats) -> tuple[npt.NDArray[np.int32], Ints, Floats]:
        """The object each ray meets first (-1 for none), the triangle, and how far that is."""
        triangle, distance = self.surface.cast(origins, directions)
        return np.where(triangle >= 0, self.owner[triangle], -1).astype(np.int32), triangle, distance

    def index(self, objects: Collection[bpy.types.Object]) -> Bools:
        """Which of ``owners`` are among ``objects``."""
        wanted = {obj.session_uid for obj in objects}
        return np.array([obj.session_uid in wanted for obj in self.owners], dtype=np.bool_)


def _clear(obj: bpy.types.Object) -> bool:
    """Whether light goes through a thing: a window pane, and with it its frame."""
    for material in cast(Any, obj.data).materials:
        if material is not None and (material.get("agent_look") == "GLASS" or "glass" in material.name.lower()):
            return True
    return False


def _box(obj: bpy.types.Object) -> Floats:
    matrix = np.array(cast(Any, obj.matrix_world), dtype=np.float64)
    return np.array([corner[:] for corner in obj.bound_box], dtype=np.float64) @ matrix[:3, :3].T + matrix[:3, 3]


def stage(scene: bpy.types.Scene, *, glass: bool = True) -> Stage:
    """
    Read a scene as it is drawn now.

    :param glass: Whether windows are in it: what is looked at has them, what light passes has not.
    """
    layer = bpy.context.view_layer
    layer.update()
    depsgraph = bpy.context.evaluated_depsgraph_get()
    points: list[npt.NDArray[np.float32]] = []
    faces: list[npt.NDArray[np.int32]] = []
    owner: list[npt.NDArray[np.int32]] = []
    owners: list[bpy.types.Object] = []
    count = total = 0
    read: dict[int, tuple[npt.NDArray[np.float32], npt.NDArray[np.int32]]] = {}

    def add(obj: bpy.types.Object, original: bpy.types.Object, matrix: Floats, key: int) -> None:
        nonlocal count, total
        held = read.get(key)
        if held is None:
            mesh = obj.to_mesh()
            if mesh is None:
                return
            co = np.empty(3 * len(mesh.vertices), dtype=np.float32)
            mesh.vertices.foreach_get("co", co)
            tris = np.empty(3 * len(mesh.loop_triangles), dtype=np.int32)
            mesh.loop_triangles.foreach_get("vertices", tris)
            obj.to_mesh_clear()
            held = read[key] = co.reshape(-1, 3), tris.reshape(-1, 3)
        co, tris = held
        if not len(tris) or total + len(tris) > _MOST_TRIANGLES:
            return
        points.append(co @ matrix[:3, :3].T.astype(np.float32) + matrix[:3, 3].astype(np.float32))
        faces.append(tris + count)
        if not owners or owners[-1] != original:
            owners.append(original)
        owner.append(np.full(len(tris), len(owners) - 1, dtype=np.int32))
        count += len(co)
        total += len(tris)

    for obj in layer.objects:
        if obj.type not in _SURFACES or OWN in obj or obj.display_type in {'WIRE', 'BOUNDS'}:
            continue
        if obj.hide_render or not obj.visible_get():
            continue
        if not glass and obj.type == 'MESH' and _clear(obj):
            continue
        evaluated = obj.evaluated_get(depsgraph)
        plain = isinstance(evaluated.data, bpy.types.Mesh)
        add(evaluated, obj, np.array(cast(Any, evaluated.matrix_world), dtype=np.float64), evaluated.data.as_pointer()
            if plain else evaluated.as_pointer())
    # What is there many times over is only looked at by its outline: a wood has more leaves than can be read.
    boxes: dict[int, Floats] = {}
    rows: list[tuple[float, float, float, float, float]] = []
    for instance in depsgraph.object_instances:
        if not instance.is_instance or instance.object is None or instance.object.type not in _SURFACES:
            continue
        copied = instance.object
        key = copied.as_pointer()
        if key not in boxes:
            boxes[key] = np.array([corner[:] for corner in copied.bound_box], dtype=np.float64)
        matrix = np.array(cast(Any, instance.matrix_world), dtype=np.float64)
        box = boxes[key] @ matrix[:3, :3].T + matrix[:3, 3]
        low, high = box.min(axis=0), box.max(axis=0)
        rows.append((float(low[0] + high[0]) / 2.0, float(low[1] + high[1]) / 2.0, float(low[2]),
                     float(max(high[0] - low[0], high[1] - low[1])) / 2.0,
                     float(high[2] - low[2])))
        if len(rows) >= _MOST_COPIES:
            break
    if not points:
        points, faces, owner = [np.zeros((3, 3), dtype=np.float32)
                                - 1e7], [np.array([[0, 1, 2]], dtype=np.int32)], [np.array([-1], dtype=np.int32)]
    return Stage(Surface(np.concatenate(points), np.concatenate(faces)), owners, np.concatenate(owner),
                 np.array(rows, dtype=np.float64).reshape(-1, 5))


def sphere(count: int, *, low: float = -1.0) -> Floats:
    """Ways spread evenly over the sphere, or over the part of it above ``low`` (the sine of a height)."""
    k = np.arange(count) + 0.5
    z = 1.0 - (1.0 - low) * k / count
    r, turn = np.sqrt(np.maximum(1.0 - z * z, 0.0)), math.pi * (1.0 + math.sqrt(5.0)) * k
    return np.column_stack((r * np.cos(turn), r * np.sin(turn), z))


@dataclass(eq=False)
class Subject:
    """What a scene, or the part of it that was asked for, is about."""

    #: OBJECT, CHARACTER, ROOM (seen from inside) or LAND (all of a landscape).
    kind: str
    objects: list[bpy.types.Object]
    low: Floats
    high: Floats
    #: The way it faces, level.
    front: Floats
    #: The room it is in or is: ``low`` and ``high`` of its inside; None out of doors.
    inside: tuple[Floats, Floats] | None = None
    #: As ``interior.rooms_in`` tells them, the one this is about first.
    rooms: list[dict[str, Any]] = field(default_factory=list[dict[str, Any]])
    #: A character's head: its middle, and its height in metres.
    head: tuple[Floats, float] | None = None

    @property
    def centre(self) -> Floats:
        return (self.low + self.high) / 2.0

    @property
    def radius(self) -> float:
        return max(float(np.linalg.norm(self.high - self.low)) / 2.0, 1e-4)


def _bounds(objects: Iterable[bpy.types.Object]) -> tuple[Floats, Floats] | None:
    depsgraph = bpy.context.evaluated_depsgraph_get()
    boxes = [_box(obj.evaluated_get(depsgraph)) for obj in objects if obj.type in _SURFACES]
    if not boxes:
        return None
    corners = np.concatenate(boxes)
    return corners.min(axis=0), corners.max(axis=0)


def _front(obj: bpy.types.Object) -> Floats:
    ahead = obj.matrix_world.to_3x3() @ Vector((0.0, -1.0, 0.0))
    ahead.z = 0.0
    way = ahead.normalized() if ahead.length > 1e-6 else Vector((0.0, -1.0, 0.0))
    return np.array(way[:], dtype=np.float64)


def _shown(scene: bpy.types.Scene) -> list[bpy.types.Object]:
    """What there is to look at, without what a mood put there."""
    del scene
    return [obj for obj in bpy.context.view_layer.objects if obj.type in _SURFACES and OWN not in obj
            and obj.visible_get() and not obj.hide_render
            and obj.display_type not in {'WIRE', 'BOUNDS'}]


def _without_ground(objects: Sequence[bpy.types.Object]) -> list[bpy.types.Object]:
    """Without the flat, wide things that the others stand on."""
    if len(objects) < 2:
        return list(objects)
    sizes = [np.ptp(_box(obj), axis=0) for obj in objects]
    kept = []
    for i, (obj, size) in enumerate(zip(objects, sizes, strict=True)):
        wide = float(max(size[0], size[1]))
        others = max((float(max(each)) for j, each in enumerate(sizes) if j != i and float(each[2]) > 0.02
                      * float(max(each[0], each[1]))), default=0.0)
        if others > 0.0 and float(size[2]) < 0.02 * wide and wide > 1.5 * others:
            continue
        kept.append(obj)
    return kept or list(objects)


def room_at(rooms: Sequence[dict[str, Any]], point: Sequence[float] | Floats) -> dict[str, Any] | None:
    """The room a point is in."""
    for room in rooms:
        corners = np.array(room["corners"], dtype=np.float64)
        a, u, v = corners[0], corners[1] - corners[0], corners[3] - corners[0]
        off = np.asarray(point, dtype=np.float64) - a
        s, t = float(off[:2] @ u[:2]) / float(u[:2] @ u[:2]), float(off[:2] @ v[:2]) / float(v[:2] @ v[:2])
        if -0.02 <= s <= 1.02 and -0.02 <= t <= 1.02 and -0.3 <= float(off[2]) <= room["height"] + 0.1:
            return room
    return None


def _inside(room: dict[str, Any]) -> tuple[Floats, Floats]:
    corners = np.array(room["corners"], dtype=np.float64)
    high = corners.max(axis=0)
    high[2] += room["height"]
    return corners.min(axis=0), high


def _enclosed(where: Stage, point: Floats) -> tuple[Floats, Floats] | None:
    """The room about a point as rays find it: None where the sky shows."""
    ways = sphere(400)
    _, _, far = where.cast(np.tile(point, (len(ways), 1)), ways)
    if np.isinf(far).mean() > 0.2 or np.isinf(far[ways[:, 2] > 0.6]).mean() > 0.25:
        return None
    hits = point + ways * np.where(np.isinf(far), 0.0, far)[:, None]
    low, high = np.percentile(hits, 4.0, axis=0), np.percentile(hits, 96.0, axis=0)
    return low, high


def _character(obj: bpy.types.Object) -> bpy.types.Object | None:
    """The rig of a character or an animal that an object is, or is part of."""
    at: bpy.types.Object | None = obj
    while at is not None:
        if at.type == 'ARMATURE' and any(child.type == 'MESH' for child in at.children):
            return at
        at = at.parent
    return None


def _head(rig: bpy.types.Object, low: Floats, high: Floats) -> tuple[Floats, float]:
    pose = rig.pose
    bone = None if pose is None else next((b for b in pose.bones if b.name.lower().split(".")[0].rsplit(":", 1)[-1]
                                           == "head"), None)
    if bone is not None:
        a, b = rig.matrix_world @ bone.head, rig.matrix_world @ bone.tail
        size = max((b - a).length, 0.08 * float(high[2] - low[2]))
        return np.array(((a + b) / 2.0)[:], dtype=np.float64), size
    size = float(high[2] - low[2]) / 7.0
    return np.array([(low[0] + high[0]) / 2.0, (low[1] + high[1]) / 2.0, high[2] - size / 2.0]), size


def _resolved(subject: object) -> list[bpy.types.Object]:
    given = [subject] if isinstance(subject, (str, bpy.types.Object)) else subject
    if not isinstance(given, Iterable):
        raise TypeError(f"subject must be an object, its name, or several of them, not {shown(subject)}")
    found: list[bpy.types.Object] = []
    for one in cast("Iterable[object]", given):
        obj = bpy.data.objects.get(one) if isinstance(one, str) else one
        if obj is None:
            raise ValueError(f"subject: there is no object {shown(one)}")
        if not isinstance(cast(object, obj), bpy.types.Object):
            raise TypeError(f"subject must be an object or its name, not {shown(one)}")
        found.append(obj)
    if not found:
        raise ValueError("subject: no objects were given")
    return found


def subject_of(scene: bpy.types.Scene, subject: object = None, where: Stage | None = None) -> Subject:
    """
    What a scene is about, or of what was asked for: a landscape, the room the camera is in (else the largest),
    a character, or everything but the ground.

    :raises TypeError: For something that is no object.
    :raises ValueError: For an unknown object, one without a surface, or a scene with nothing in it.
    """
    from ._things import PIECE, thing_of
    from .interior import ROOM_RECORD, rooms_in
    from .landscape._make import LANDSCAPE
    from .landscape._own import terrain_of

    rooms = rooms_in(scene)
    camera = scene.camera
    eye = None if camera is None else np.array(camera.matrix_world.translation[:], dtype=np.float64)

    def of_room(room: dict[str, Any]) -> Subject:
        low, high = _inside(room)
        others = [other for other in rooms if other is not room and other["object"] == room["object"]]
        shell = bpy.data.objects[room["object"]]
        return Subject("ROOM", [shell, *cast("Sequence[bpy.types.Object]", shell.children_recursive)], low, high,
                       _front(shell), (low, high), [room, *others])

    def largest(among: Sequence[dict[str, Any]]) -> dict[str, Any]:
        def rank(room: dict[str, Any]) -> tuple[bool, float]:
            low, high = _inside(room)
            return room["kind"] not in ("HALL", "BATHROOM"), float(np.prod((high - low)[:2]))
        return max(among, key=rank)

    if subject is None:
        lands = [c for c in scene.collection.children_recursive if LANDSCAPE in c]
        here = room_at(rooms, eye) if eye is not None else None
        if here is not None:
            return of_room(here)
        terrain = terrain_of(lands[0]) if lands else None
        if terrain is not None:
            box = _bounds([terrain])
            assert box is not None
            return Subject("LAND", [terrain], *box, np.array((0.0, -1.0, 0.0)))
        if rooms:
            return of_room(largest(rooms))
        objects = _without_ground(_shown(scene))
        if not objects:
            raise ValueError("there is nothing in the scene to look at")
        rigs = {rig.session_uid: rig for obj in objects if (rig := _character(obj)) is not None}
        if len(rigs) == 1 and len(objects) < 12:
            objects = [*rigs.values()]
        elif where is not None:
            box = _bounds(objects)
            assert box is not None
            about = _enclosed(where, np.array([*((box[0] + box[1]) / 2.0)[:2],
                                               min(box[0][2] + 1.5, (box[0][2] + box[1][2]) / 2.0)]))
            if about is not None and float((about[1] - about[0]).min()) > 1.2:
                return Subject("ROOM", objects, *about, np.array((0.0, -1.0, 0.0)), about)
    else:
        objects = _resolved(subject)
    first = objects[0]
    if first.type == 'MESH' and first.data is not None and ROOM_RECORD in cast(Any, first.data):
        its = [room for room in rooms if room["object"] == first.name]
        if its:
            here = room_at(its, eye) if eye is not None else None
            return of_room(here or largest(its))
    rig = _character(first)
    if rig is not None:
        body = [child for child in cast("Sequence[bpy.types.Object]", rig.children_recursive) if child.type in _SURFACES
                and child.visible_get()]
        box = _bounds(body)
        if box is not None:
            return Subject("CHARACTER", body, *box, _front(rig), _around(rooms, where, box), rooms, _head(rig, *box))
    whole: dict[int, bpy.types.Object] = {}
    for obj in objects:
        thing = thing_of(obj)
        its_own = [obj, *cast("Sequence[bpy.types.Object]", obj.children_recursive)]
        if thing is not None and thing == obj:
            its_own += [other for other in scene.objects if other.get(PIECE) == thing]
        for one in its_own:
            if one.type in _SURFACES and one.visible_get():
                whole[one.session_uid] = one
    box = _bounds(whole.values())
    if box is None:
        raise ValueError(f"subject: {first.name!r} has no surface to look at")
    return Subject("OBJECT", list(whole.values()), *box, _front(first) if len(objects) == 1 or subject is not None
                   else np.array((0.0, -1.0, 0.0)),
                   _around(rooms, where, box), rooms)


def _around(rooms: list[dict[str, Any]], where: Stage | None,
            box: tuple[Floats, Floats]) -> tuple[Floats, Floats] | None:
    """The inside of the room a thing is in."""
    middle = (box[0] + box[1]) / 2.0
    room = room_at(rooms, middle)
    if room is not None:
        rooms.remove(room)
        rooms.insert(0, room)
        return _inside(room)
    if where is None:
        return None
    about = _enclosed(where, np.array([middle[0], middle[1], box[1][2] + 0.25]))
    return about if about is not None and float((about[1]
                                                 - about[0]).max()) > 1.5 * float((box[1] - box[0]).max()) else None
