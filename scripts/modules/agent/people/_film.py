# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""What people do in a few pictures beside each other, each from where nothing is in the way, inside a room too."""

from __future__ import annotations

__all__ = ("strip", "telling")

import math
from collections.abc import Collection, Mapping, Sequence
from pathlib import Path

import bpy
import numpy as np
import numpy.typing as npt
from mathutils import Matrix, Vector

from .. import _strip
from ..mocap import _pose, character
from ._steps import Did, Record
from ._ways import family

type Floats = npt.NDArray[np.float64]

#: When a step shows what it is, as a share of its frames.
_TELLS = {"GO": 0.55, "SIT": 1.0, "STAND": 0.5, "PICK_UP": 0.8, "PUT_DOWN": 0.6}
_PARTS = ("head", "spine", "hips", "hand_l", "hand_r", "foot_l", "foot_r")
_CLOSE = ("head", "spine", "hand_l", "hand_r")  # when they do no more than talk
_TALKS = ("SAY", "NOD", "SHAKE", "LOOK", "SHRUG")
_ACROSS = tuple(range(0, 360, 20))  # degrees from where they look
_OVER = (6.0, 20.0, 38.0, 62.0)
_NEARER = (1.0, 0.72, 0.5)  # with a wider lens, for a room


def telling(records: Mapping[bpy.types.Object, Record], count: int) -> list[int]:
    """The frames that show the most of what they do: one in each step, evenly less when there are many."""
    found: set[int] = set()
    for record in records.values():
        for step in record.steps:
            if step.span is not None and not step.problem:
                first, last = step.span
                found.add(first + round((last - first) * _TELLS.get(step.kind, 0.5)))
    frames = sorted(found)
    if len(frames) > count:
        frames = [frames[round(k)] for k in np.linspace(0, len(frames) - 1, count)]
    return frames


def _parts(rig: bpy.types.Object, named: Sequence[str] = _PARTS) -> Floats:
    """Where the parts of somebody are now that one wants to see."""
    ch = character.characterize(rig)
    world, bones = rig.matrix_world, _pose.pose(rig).bones
    out: list[Sequence[float]] = []
    for part in named:
        name = ch.bone(part)
        if name is not None and name in bones:
            bone = bones[name]
            out.append(tuple((world @ (bone.tail if part == "head" else bone.head))[:]))
    return np.array(out or [tuple(rig.matrix_world.translation[:])], dtype=np.float64)


def _free(a: Floats, b: Floats, without: Collection[bpy.types.Object]) -> bool:
    """Whether nothing but the people themselves is between two places."""
    scene = bpy.context.scene
    assert scene is not None
    deps = bpy.context.evaluated_depsgraph_get()
    at, goal = Vector(a.tolist()), Vector(b.tolist())
    for _again in range(12):
        way = goal - at
        if way.length < 1e-3:
            return True
        hit, place, _normal, _face, obj, _matrix = scene.ray_cast(deps, at, way.normalized(), distance=way.length)
        if not hit:
            return True
        if obj is None or (obj.original not in without and obj.original.visible_get()):
            return False
        at = place + way.normalized() * 1e-3
    return True


def _away(seen: Floats, way: Floats, margin: float, wide: float, high: float) -> float:
    """
    How far a camera has to be so that all is in its picture.

    :param seen: What it is to see, from the place it looks at.
    :param way: From there to the camera.
    :param wide: Half of what it sees from side to side a metre away; ``high``: from top to bottom.
    """
    side = np.array((-way[1], way[0], 0.0)) / max(math.hypot(way[0], way[1]), 1e-9)
    across, up = np.abs(seen @ side) + margin, np.abs(seen @ np.cross(way, side)) + margin
    return float(np.max(seen @ way + np.maximum(across / wide, up / high)))


def _busy(records: Mapping[bpy.types.Object, Record], frame: int) -> tuple[list[bpy.types.Object], list[Did]]:
    """Who does something at a frame, and what."""
    who: list[bpy.types.Object] = []
    what: list[Did] = []
    for rig, record in records.items():
        steps = [step for step in record.steps if step.span is not None and step.span[0] <= frame <= step.span[1]
                 and step.span[1] > step.span[0]]
        if steps:
            who.append(rig)
            what += steps
    return who or list(records), what


class _Views:
    """A camera of our own that finds a place for each frame, near the one it had before."""

    def __init__(self, camera: bpy.types.Object, records: Mapping[bpy.types.Object, Record]) -> None:
        self.camera: bpy.types.Object = camera
        self.records: Mapping[bpy.types.Object, Record] = records
        self.bodies: set[bpy.types.Object] = set().union(*(family(rig) for rig in records))
        self.last: Floats | None = None

    def at(self, frame: int) -> bpy.types.Object:
        """The camera for the scene as it is, at a frame."""
        who, what = _busy(self.records, frame)
        named = _CLOSE if what and all(step.kind in _TALKS for step in what) else _PARTS
        whole = _parts(who[0])
        first = whole.mean(axis=0)
        parts = [_parts(rig, named) for rig in who]
        seen = np.concatenate([some for some in parts if np.linalg.norm(some.mean(axis=0) - first) < 6.0])  # the others are elsewhere
        things = {step.thing for step in what if step.thing is not None}
        for thing in things - set(who):
            place = _parts(thing, named) if thing.type == 'ARMATURE' else np.array(
                (thing.matrix_world @ (sum((Vector(c) for c in thing.bound_box), Vector()) / 8.0))[:])[None]
            if np.linalg.norm(place.mean(axis=0) - first) < 3.0:
                seen = np.concatenate((seen, place))
        margin = (0.35 if any(step.kind == "GO" for step in what) else 0.14) * max(float(np.ptp(whole[:, 2])), 0.4)
        self._stand(margin, seen, who[0], self.bodies | {thing for thing in things if thing.type == 'ARMATURE'})
        return self.camera

    def _stand(self, margin: float, seen: Floats, rig: bpy.types.Object, without: Collection[bpy.types.Object]) -> None:
        """Put the camera where all of ``seen`` is in the picture, with some room round it."""
        ch = character.characterize(rig)
        _left, ahead, _up = character.axes(character.canonical_frame(rig, ch))
        hips = _pose.pose(rig).bones[ch.bone("hips") or ""]  # as they are turned now, not as the skeleton stands
        turned = rig.matrix_world.to_3x3() @ hips.matrix.to_3x3() @ hips.bone.matrix_local.to_3x3().inverted() @ ahead
        front = math.atan2(turned.y, turned.x)
        scene = bpy.context.scene
        assert scene is not None
        wide = scene.render.resolution_x / max(scene.render.resolution_y, 1)
        data = self.camera.data
        assert isinstance(data, bpy.types.Camera)
        lens = 42.0
        half = data.sensor_width * 0.5 / lens
        middle = (seen.min(axis=0) + seen.max(axis=0)) / 2.0
        best, spot, share, last = -math.inf, middle, 1.0, self.last
        for nearer in _NEARER:
            for over in _OVER:
                for across in _ACROSS:
                    a, e = front + math.radians(across), math.radians(over)
                    way = np.array((math.cos(a) * math.cos(e), math.sin(a) * math.cos(e), math.sin(e)))
                    far = _away(seen - middle, way, margin, half, half / wide)
                    place = middle + way * far * nearer
                    off = abs((across + 180) % 360 - 180)
                    value = -0.9 * abs(off - 40.0) / 140.0 - 0.3 * abs(over - 14.0) / 50.0 - 0.9 * (1.0 - nearer)
                    if self.last is not None:
                        value -= 0.35 * (1.0 - float(way @ self.last))
                    if value + 2.5 <= best:
                        continue
                    free = sum(_free(part, place, without) for part in seen) / len(seen)
                    if (value := value + 2.5 * free) > best:
                        best, spot, share, last = value, place, nearer, way
        self.last = last
        data.type, data.lens, data.sensor_fit = 'PERSP', max(lens * share, 14.0), 'HORIZONTAL'
        away = max(float(np.linalg.norm(spot - middle)), 0.1)
        data.clip_start, data.clip_end = 0.01 * away, 200.0 * away
        turn = Vector((spot - middle).tolist()).to_track_quat('Z', 'Y')
        self.camera.matrix_world = Matrix.LocRotScale(spot.tolist(), turn, None)


def strip(records: Mapping[bpy.types.Object, Record], path: Path, frames: Sequence[int], size: int, samples: int) -> None:
    """Draw some frames of what people do into one PNG."""
    scene = bpy.context.scene
    assert scene is not None
    data = bpy.data.cameras.new(".agent_people")
    try:
        camera = bpy.data.objects.new(".agent_people", data)
        scene.collection.objects.link(camera)
        views = _Views(camera, records)
        _strip.draw(path, frames, views.at, view="three_quarter", size=size, samples=samples)
    finally:
        bpy.data.cameras.remove(data)
