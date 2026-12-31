# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
What is round the people of a scene, as it is at a frame: doors that somebody has opened, a chair that was
pulled out, a cup that was carried off. And the keys on those things.
"""

from __future__ import annotations

__all__ = ("KEPT", "Doorway", "Track", "World", "adopt", "moved_by_hand", "person_at", "put_back", "release", "rest_of", "spare",
           "strays", "write_tracks")

import hashlib
import math
from collections import OrderedDict
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, cast

import bpy
import numpy as np
import numpy.typing as npt
from mathutils import Euler, Matrix, Quaternion

from .. import _space
from ..mocap import _pose
from ..mocap._pose import xyz
from ..play._roles import MARK, Door, hinged
from ._follow import drifts
from ._own import MOVES, own
from ._steps import read
from ._ways import Ground, blockers, family, is_water

Floats = npt.NDArray[np.float64]

#: What people move: from which frame to which.
type Claims = Mapping[bpy.types.Object, Sequence[tuple[int, int]]]

REST = "agent_people_rest"  # on what is moved: where it is without being moved
KEPT = "agent_people_kept"  # on what is moved: the first and last frames of keys that somebody kept, one after another
_KNOWN = 6  # grounds that are remembered from one planning to the next
_MOST = 3_000_000  # triangles in all of them
_OPEN = 62.0  # a door that stands open this far is walked through


@dataclass
class Track:
    """Where a thing goes: its matrix in the world for each frame from ``start``."""

    thing: bpy.types.Object
    start: int
    matrices: Floats

    @property
    def end(self) -> int:
        return self.start + len(self.matrices) - 1


@dataclass
class Doorway:
    """A door in the world, on its hinge."""

    thing: bpy.types.Object
    hinge: Floats
    #: The way from the hinge to the leaf's other edge as it is shut, one long, and as it stands.
    shut: Floats
    now: Floats
    width: float
    bottom: float
    top: float
    #: The way it opens (1 to the left about up, -1 to the right), or 0 for either.
    sign: float

    @property
    def open(self) -> float:
        """How far it stands open, in degrees."""
        return math.degrees(math.acos(float(np.clip(self.shut @ self.now, -1.0, 1.0))))


_grounds: OrderedDict[bytes, Ground] = OrderedDict()


def _array(matrix: Matrix) -> Floats:
    return np.array(matrix, dtype=np.float64)


def _outer(obj: bpy.types.Object) -> Matrix:
    """What an object's own matrix is in."""
    if obj.parent is None:
        return Matrix.Identity(4)
    if obj.parent_type != 'OBJECT':
        return obj.matrix_world @ obj.matrix_basis.inverted_safe()
    return obj.parent.matrix_world @ obj.matrix_parent_inverse


def rest_of(obj: bpy.types.Object) -> Matrix:
    """A thing's own matrix when nobody has moved it."""
    kept = obj.get(REST)
    if kept is not None and len(kept) == 16:
        return Matrix([[float(kept[4 * row + column]) for column in range(4)] for row in range(4)])
    return obj.matrix_basis.copy()


def _rotation(obj: bpy.types.Object) -> tuple[str, int]:
    return {'QUATERNION': ("rotation_quaternion", 4), 'AXIS_ANGLE': ("rotation_axis_angle", 4)}.get(
        obj.rotation_mode, ("rotation_euler", 3))


def person_at(rig: bpy.types.Object, frame: float) -> Floats | None:
    """Where the head of somebody with a list is at a frame."""
    record = read(rig)
    if record is None or not record.track[2]:
        return None
    first, step, places = record.track
    at = np.array(places, dtype=np.float64)
    where = (frame - first) / step
    return np.array([np.interp(where, np.arange(len(at)), at[:, axis]) for axis in range(3)])


class World:
    """All there is but the people, for the planning of one of them."""

    def __init__(self, me: bpy.types.Object, people: Collection[bpy.types.Object]) -> None:
        self.me: bpy.types.Object = me
        self.people: list[bpy.types.Object] = list(people)
        self.bodies: dict[bpy.types.Object, set[bpy.types.Object]] = {rig: family(rig) for rig in people}
        # What someone holds or wears belongs to them, but not what they only touch.
        self.copies: list[_space.Copy] = blockers(set().union(*self.bodies.values()))
        self.tracks: dict[bpy.types.Object, list[Track]] = {}
        self._doors: dict[bpy.types.Object, Door] = {}
        self._digests: dict[int, tuple[object, bytes]] = {}
        seen: set[bpy.types.Object] = set()
        for copy in self.copies:
            obj = copy.owner
            if obj in seen:
                continue
            seen.add(obj)
            if obj.type != 'MESH' or obj.get(MARK) not in (None, "AUTO", "OPENS"):
                continue
            box = np.array([corner[:] for corner in obj.bound_box], dtype=np.float64)
            door = hinged(obj, box.min(axis=0), box.max(axis=0), said=obj.get(MARK) == "OPENS")
            if door is not None and copy.shape.uses < 20:
                self._doors[obj] = door

    # Where things are ---------------------------------------------------------------------------

    def matrix(self, obj: bpy.types.Object, frame: float) -> Floats:
        """Where a thing is at a frame: moved by this person, by another, or not at all."""
        tracks = [track for track in self.tracks.get(obj, ()) if track.start <= frame]
        if tracks:
            track = max(tracks, key=lambda one: one.start)
            return track.matrices[min(int(frame - track.start), len(track.matrices) - 1)]
        rest = rest_of(obj)
        mine = own(obj)
        if mine is not None:
            bag = _pose.channelbag(*mine)
            curves = {(curve.data_path, curve.array_index): curve for curve in bag.fcurves} if bag is not None else {}
            # Before anybody touches it, it is where it was.
            if not curves or frame < min(curve.range()[0] for curve in curves.values()):
                return _array(_outer(obj) @ rest)
            place = [curve.evaluate(frame) if (curve := curves.get(("location", k))) is not None else rest.translation[k]
                     for k in range(3)]
            path, many = _rotation(obj)
            if all((path, k) in curves for k in range(many)):
                values = [curves[path, k].evaluate(frame) for k in range(many)]
                turn = _turn(path, values, obj.rotation_mode)
            else:
                turn = rest.to_quaternion()
            rest = Matrix.LocRotScale(place, turn, xyz(rest.to_scale()))
        return _array(_outer(obj) @ rest)

    def lead(self, obj: bpy.types.Object) -> bpy.types.Object | None:
        """What people move a thing by: itself, or what it hangs on; None when they do not."""
        lead: bpy.types.Object | None = obj
        while lead is not None and lead not in self.tracks and REST not in lead:
            lead = lead.parent
        return lead

    def _moved(self, obj: bpy.types.Object, frame: float) -> Floats | None:
        """What brings a thing from where it is shown now to where it is at ``frame``; None when that is the same."""
        lead = self.lead(obj)
        if lead is None:
            return None
        now, then = _array(lead.matrix_world), self.matrix(lead, frame)
        return None if np.allclose(now, then, atol=1e-6) else then @ np.linalg.inv(now)

    def at(self, frame: float, without: Collection[bpy.types.Object] = ()) -> list[_space.Copy]:
        """What there is at a frame, but for ``without`` and what hangs on it."""
        out: list[_space.Copy] = []
        known: dict[bpy.types.Object, tuple[bool, Floats | None]] = {}
        for copy in self.copies:
            obj = copy.owner
            if obj not in known:
                lead, left = obj, False
                while lead is not None:
                    left = left or lead in without
                    lead = lead.parent
                known[obj] = (left, None if left else self._moved(obj, frame))
            left, move = known[obj]
            if left:
                continue
            if move is not None:
                copy = _space.Copy(obj, copy.shape, move @ copy.matrix, copy.corners @ move[:3, :3].T + move[:3, 3])
            out.append(copy)
        return out

    def of(self, obj: bpy.types.Object, frame: float) -> list[_space.Copy]:
        """What is seen of a thing and what hangs on it, at a frame."""
        kin = {obj, *obj.children_recursive}
        return [copy for copy in self.at(frame) if copy.owner in kin]

    # Doors --------------------------------------------------------------------------------------

    def doors(self, frame: float) -> list[Doorway]:
        """The doors as they stand at a frame."""
        out: list[Doorway] = []
        for obj, door in self._doors.items():
            rest, now = _array(_outer(obj) @ rest_of(obj)), self.matrix(obj, frame)
            size = np.linalg.norm(rest[:3, 2])
            tall = 2.0 * (door.middle[2] - door.hinge[2]) * float(size)
            hinge = rest[:3, :3] @ door.hinge + rest[:3, 3]
            leaf = rest[:3, :3] @ (door.middle - door.hinge)
            stands = now[:3, :3] @ (door.middle - door.hinge)
            width = 2.0 * float(np.linalg.norm(leaf[:2]))
            angle = math.radians(door.shut)
            c, s = math.cos(angle), math.sin(angle)
            shut = np.array((c * leaf[0] - s * leaf[1], s * leaf[0] + c * leaf[1])) * 2.0 / max(width, 1e-9)
            out.append(Doorway(obj, hinge, shut, stands[:2] * 2.0 / max(width, 1e-9), width, float(hinge[2]), float(hinge[2]) + tall,
                               0.0 if door.both else math.copysign(1.0, door.wide)))
        return out

    # The ground ---------------------------------------------------------------------------------

    def ground(self, frame: float, low: Floats, high: Floats, size: float, level: float | None,
               without: Collection[bpy.types.Object] = ()) -> Ground:
        """What there is to stand on and to walk round at a frame, doors that are not open left out."""
        shut = {door.thing for door in self.doors(frame) if door.open < _OPEN}
        copies = self.at(frame, {*without, *shut})
        copies += [body for rig in self.people if rig != self.me and (body := self._body(rig, frame)) is not None]
        # The parts are rounded outwards, so that a small change of the goal finds the same ground again.
        low, high = np.floor(low * 2.0) / 2.0, np.ceil(high * 2.0) / 2.0
        copies = [copy for copy in copies if np.all((copy.corners.max(axis=0) >= low) & (copy.corners.min(axis=0) <= high))]
        what = hashlib.blake2b(np.array((*low, *high, size, math.nan if level is None else level)).tobytes(), digest_size=16)
        for copy in copies:
            what.update(self._digest(copy))
            what.update(copy.matrix.tobytes())
        key = what.digest()
        ground = _grounds.pop(key, None)
        if ground is None:
            ground = Ground(copies, low, high, size, level)
        _grounds[key] = ground
        while len(_grounds) > 1 and (len(_grounds) > _KNOWN or sum(len(one.water) for one in _grounds.values()) > _MOST):
            _ = _grounds.popitem(last=False)
        return ground

    def _digest(self, copy: _space.Copy) -> bytes:
        """What tells a copy's surface from others, wherever it is."""
        shape = copy.shape
        found = self._digests.get(id(shape))
        if found is None:
            what = hashlib.blake2b(np.ascontiguousarray(shape.co).tobytes(), digest_size=16)
            what.update(np.ascontiguousarray(shape.tris).tobytes())
            found = shape, what.digest()  # with the shape, so that nothing else gets its number
            self._digests[id(shape)] = found
        return found[1] + (b"w" if is_water(copy.owner) else b"d")

    def _body(self, rig: bpy.types.Object, frame: float) -> _space.Copy | None:
        """Someone else who stands or sits there for a while, as a post."""
        now = person_at(rig, frame)
        if now is None and drifts(rig):
            return None
        if now is None:
            top = max((obj.matrix_world.translation.z + obj.dimensions.z for obj in self.bodies[rig] if obj.type == 'MESH'),
                      default=rig.matrix_world.translation.z + 1.6)
            foot = rig.matrix_world.translation
            now, low = np.array((foot.x, foot.y, top)), float(foot.z)
        else:
            later = [person_at(rig, frame + k * 24.0) for k in range(1, 7)]
            if any(one is not None and float(np.linalg.norm((one - now)[:2])) > 0.3 for one in later):
                return None  # they are on their way
            low = float(now[2]) - 1.75
        ring = [(math.cos(a) * 0.14, math.sin(a) * 0.14) for a in np.arange(6) * math.pi / 3.0]
        points = np.array([(now[0] + x, now[1] + y, z) for z in (low, float(now[2]) + 0.1) for x, y in ring])
        faces = [(k, (k + 1) % 6, 6 + k) for k in range(6)] + [((k + 1) % 6, 6 + (k + 1) % 6, 6 + k) for k in range(6)]
        shape = _space._Shape(points.astype(np.float32), np.array(faces, dtype=np.int32), 1)  # pyright: ignore[reportPrivateUsage]
        box = np.array([(x, y, z) for x in (points[:, 0].min(), points[:, 0].max()) for y in (points[:, 1].min(), points[:, 1].max())
                        for z in (points[:, 2].min(), points[:, 2].max())])
        return _space.Copy(rig, shape, np.eye(4), box)


# Keys -------------------------------------------------------------------------------------------


def moves_itself(obj: bpy.types.Object) -> bool:
    """Whether something else than the people moves a thing."""
    return bool(obj.rigid_body and obj.rigid_body.type == 'ACTIVE') or drifts(obj)


def _shown(obj: bpy.types.Object) -> Matrix | None:
    """A thing's own matrix as its keys have it at the scene's frame; None without keys of ours."""
    mine = own(obj)
    bag = _pose.channelbag(*mine) if mine is not None else None
    if bag is None or REST not in obj:
        return None
    frame = bpy.context.scene.frame_current_final
    path, many = _rotation(obj)
    values = {(curve.data_path, curve.array_index): curve.evaluate(frame) for curve in bag.fcurves}
    if len(values) != 3 + many:
        return None
    place = [values["location", k] for k in range(3)]
    turn = _turn(path, [values[path, k] for k in range(many)], obj.rotation_mode)
    return Matrix.LocRotScale(place, turn, xyz(rest_of(obj).to_scale()))


def _turn(path: str, values: list[float], mode: str) -> Quaternion:
    if path == "rotation_quaternion":
        return Quaternion(values).normalized()
    if path == "rotation_axis_angle":
        return Quaternion(values[1:], values[0])
    return Euler(values, mode).to_quaternion()


def moved_by_hand(obj: bpy.types.Object) -> bool:
    """Whether a thing that people move has since been put somewhere else."""
    shown = _shown(obj)
    if shown is None:
        return False
    return float(np.abs(_array(shown) - _array(obj.matrix_basis)).max()) > 2e-3


def adopt(obj: bpy.types.Object) -> None:
    """When someone has moved a thing by hand that people move, it now starts from there."""
    shown = _shown(obj)
    if shown is not None and moved_by_hand(obj):
        rest = obj.matrix_basis @ shown.inverted_safe() @ rest_of(obj)
        obj[REST] = [float(value) for row in rest for value in row]


def write_tracks(tracks: Iterable[Track]) -> None:
    """Key things along their tracks."""
    for track in tracks:
        obj = track.thing
        if REST not in obj:
            obj[REST] = [float(value) for row in obj.matrix_basis for value in row]
        mine = own(obj)
        if mine is None:
            action = bpy.data.actions.new(f"{obj.name} moved")
            action[MOVES] = True
            slot = action.slots.new(id_type='OBJECT', name=obj.name)
            _pose.assign(obj, action, slot)
        else:
            action, slot = mine
        bag = _pose.channelbag(action, slot, create=True)
        inverse = _outer(obj).inverted_safe()
        frames = [float(track.start + k) for k in range(len(track.matrices))]
        path, many = _rotation(obj)
        columns: list[list[float]] = [[] for _ in range(3 + many)]
        before: Quaternion | Euler | None = None
        for matrix in track.matrices:
            local = inverse @ Matrix(matrix.tolist())
            place, turn, _scale = local.decompose()
            if path == "rotation_quaternion":
                if isinstance(before, Quaternion) and before.dot(turn) < 0.0:
                    turn.negate()
                before, values = turn, [turn.w, turn.x, turn.y, turn.z]
            elif path == "rotation_axis_angle":
                axis, angle = turn.to_axis_angle()
                values = [angle, *axis]
            else:
                order = cast(Any, obj.rotation_mode)
                euler = turn.to_euler(order, before) if isinstance(before, Euler) else turn.to_euler(order)
                before, values = euler, [euler.x, euler.y, euler.z]
            for column, value in zip(columns, (*place, *values), strict=True):
                column.append(value)
        for k, column in enumerate(columns):
            name, index = ("location", k) if k < 3 else (path, k - 3)
            curve = bag.fcurves.find(name, index=index)
            if curve is None:
                curve = bag.fcurves.new(name, index=index, group_name="Moved")
            kept = _thinned(column)
            first = len(curve.keyframe_points)
            curve.keyframe_points.add(len(kept))
            for point, at in zip(curve.keyframe_points[first:], kept, strict=True):
                point.co = (frames[at], column[at])
                point.interpolation = 'LINEAR'
            curve.update()


def _thinned(values: list[float]) -> list[int]:
    """The keys a line through ``values`` needs: not those in the middle of a stretch that stays the same."""
    last = len(values) - 1
    return [k for k in range(len(values)) if k in (0, last) or abs(values[k] - values[k - 1]) > 1e-7
            or abs(values[k + 1] - values[k]) > 1e-7]


def release(moved: Iterable[tuple[bpy.types.Object, int, int]]) -> None:
    """Take the keys off things that somebody moved, from one frame to another; what nobody moves any more is back
    where it was."""
    for obj, first, last in moved:
        _unkey(obj, [(first, last)], inside=True)


def _unkey(obj: bpy.types.Object, spans: Sequence[tuple[int, int]], *, inside: bool) -> None:
    """Take the keys off a thing that are inside of ``spans``, or that are in none of them."""
    mine = own(obj)
    if mine is None:
        return
    action, slot = mine
    bag = _pose.channelbag(action, slot)
    left = 0
    for curve in list(bag.fcurves) if bag is not None else ():
        for point in reversed([point for point in curve.keyframe_points if _within(point.co.x, spans) is inside]):
            curve.keyframe_points.remove(point, fast=True)
        curve.update()
        left += len(curve.keyframe_points)
    if not left:
        animation = obj.animation_data
        assert animation is not None
        animation.action = None
        if not animation.nla_tracks and not animation.drivers:
            obj.animation_data_clear()
        bpy.data.actions.remove(action)
        obj.matrix_basis = rest_of(obj)
        for key in (REST, KEPT):
            if key in obj:
                del obj[key]


def _within(frame: float, spans: Sequence[tuple[int, int]]) -> bool:
    return any(first - 0.5 < frame < last + 0.5 for first, last in spans)


def spare(obj: bpy.types.Object, first: int, last: int) -> None:
    """These keys are the user's own from now on, although somebody still moves the thing at another time."""
    obj[KEPT] = [*_kept(obj), first, last]


def _kept(obj: bpy.types.Object) -> list[int]:
    held = obj.get(KEPT)
    return [] if held is None else [int(value) for value in held]


def _spans(obj: bpy.types.Object, claims: Claims) -> list[tuple[int, int]]:
    """When somebody moves a thing, or did and it was kept."""
    kept = _kept(obj)
    return [*claims.get(obj, ()), *zip(kept[::2], kept[1::2], strict=True)]


def strays(claims: Claims) -> list[bpy.types.Object]:
    """
    What is still moved by somebody who has been deleted.

    :param claims: What the people who are there move, and when.
    """
    out: list[bpy.types.Object] = []
    for obj in bpy.context.scene.objects:
        mine = own(obj) if REST in obj else None
        bag = _pose.channelbag(*mine) if mine is not None else None
        if bag is None or not bag.fcurves:
            continue
        spans, points = _spans(obj, claims), bag.fcurves[0].keyframe_points
        frames = np.empty(2 * len(points), dtype=np.float32)
        points.foreach_get("co", frames)
        inside = np.zeros(len(points), dtype=bool)
        for first, last in spans:
            inside |= (frames[::2] > first - 0.5) & (frames[::2] < last + 0.5)
        if not inside.all():
            out.append(obj)
    return out


def put_back(claims: Claims) -> set[bpy.types.Object]:
    """Nobody moves the ``strays`` any more. Which these were."""
    out = strays(claims)
    for obj in out:
        adopt(obj)
        _unkey(obj, _spans(obj, claims), inside=False)
    return set(out)
