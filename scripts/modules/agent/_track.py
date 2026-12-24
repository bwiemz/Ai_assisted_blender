# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Animation as arrays, and what is wrong with it: feet that slide while they stand, joints that jump or
shake, a figure under the ground (for ``agent.filmstrip``).

Every frame is read from the scene as it plays, so constraints, drivers, NLA strips and physics count.
"""

from __future__ import annotations

__all__ = (
    "Fault",
    "Foot",
    "Shot",
    "Track",
    "extent",
    "faults",
    "feet_of",
    "read",
    "stands",
)

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

import bpy
import numpy as np
import numpy.typing as npt

Floats = npt.NDArray[np.float64]
Flags = npt.NDArray[np.bool_]

_LOW = 0.02  # a foot this near the ground (in figure sizes) may be standing on it
_TOUCH = 0.004  # and within this of the lowest it gets, it does
_STILL = 0.09  # and moving less than this (sizes a second) is
_SWING = 0.3  # over this share of its fastest, a low foot is swinging through
_SLIDE = 0.01  # sizes: less movement than this while standing does not show
_UNDER = 0.006  # sizes under the ground that show
_SETTLE = 0.085  # seconds a foot may take to come to rest, and to leave
_POP = (0.006, math.radians(5.0))  # one frame out of line: sizes, radians
_SNAP = (0.03, math.radians(30.0))  # a jump from one frame to the next
_SHAKE = (0.0012, math.radians(1.2))  # each swing of a shake
_SWINGS = 4  # reversals in a row that make a shake
_LOOP = (0.006, math.radians(2.0))  # the last frame this near the first is the same


@dataclass
class Shot:
    """One frame of the drawn meshes: their bounds in the world."""

    low: Floats
    high: Floats


@dataclass
class Track:
    """
    What moved, frame by frame. ``moving`` names each bone (or object); ``place`` and ``turn`` are
    each one's way from what carries it, ``head`` and ``tail`` where it is in the world.
    """

    frames: list[int]
    fps: float
    names: list[str]
    parent: list[int]
    head: Floats  # frames, movers, 3
    tail: Floats
    place: Floats  # frames, movers, 3
    turn: Floats  # frames, movers, 9
    shots: list[Shot | None]
    size: float
    rest: dict[str, float] = field(default_factory=dict[str, float])  # each bone end's height over the rest pose's feet

    def middle(self) -> Floats:
        """The way of the whole figure: the mean of its joints, a frame each."""
        return np.asarray(self.head.mean(axis=1), dtype=np.float64)


@dataclass
class Foot:
    """When a foot stands, and how far it slides meanwhile. ``sliding`` flags the frames it slides in."""

    name: str
    planted: list[tuple[int, int]]
    slides: list[tuple[int, int, float]]
    slide: float
    down: Flags
    sliding: Flags
    points: Floats  # frames, 3: where it touches the ground


@dataclass(frozen=True)
class Fault:
    """Something wrong at ``first`` to ``last``; ``amount`` in metres, or in radians with ``turned``."""

    kind: str
    where: str
    first: int
    last: int
    amount: float
    turned: bool = False
    others: int = 0

    @property
    def weight(self) -> float:
        """How bad it is, to sort by: metres, and radians at a third of a metre."""
        return self.amount * (0.33 if self.turned else 1.0) * (1.0 + self.others)


# --- Reading -----------------------------------------------------------------------------------


def extent(objects: Sequence[bpy.types.Object], graph: bpy.types.Depsgraph,
           glance: Callable[[Floats], None] | None = None) -> Shot | None:
    """The bounds of the evaluated meshes; every point (in the world) also goes to ``glance``."""
    low, high = np.full(3, np.inf), np.full(3, -np.inf)
    for obj in objects:
        ready = obj.evaluated_get(graph)
        mesh = ready.data
        if not isinstance(mesh, bpy.types.Mesh) or not len(mesh.vertices):
            continue
        points = np.empty(len(mesh.vertices) * 3, dtype=np.float32)
        mesh.vertices.foreach_get("co", points)
        matrix = np.array(ready.matrix_world, dtype=np.float64)
        world = points.reshape(-1, 3).astype(np.float64) @ matrix[:3, :3].T + matrix[:3, 3]
        low, high = np.minimum(low, world.min(axis=0)), np.maximum(high, world.max(axis=0))
        if glance is not None:
            glance(world)
    return Shot(low, high) if np.isfinite(low).all() else None


def _tracked(rig: bpy.types.Object) -> list[bpy.types.Bone]:
    """The bones that move the model (all of them on a rig without such), parents first."""
    data = rig.data
    assert isinstance(data, bpy.types.Armature)
    chosen = [bone for bone in data.bones if bone.use_deform] or list(data.bones)
    return sorted(chosen, key=lambda bone: len(bone.parent_recursive))


def _unit(matrices: Floats) -> Floats:
    """3 x 3 matrices with their scale taken out."""
    lengths = np.linalg.norm(matrices, axis=-2, keepdims=True)
    return np.asarray(matrices / np.where(lengths > 1e-12, lengths, 1.0), dtype=np.float64)


def read(rig: bpy.types.Object | None, movers: Sequence[bpy.types.Object], meshes: Sequence[bpy.types.Object],
         frames: Sequence[int], extra: Sequence[str] = ()) -> Track:
    """
    Play ``frames`` and read ``rig``'s bones (or, without one, ``movers`` themselves) and the bounds
    of ``meshes``. ``extra``: more bones to read.
    """
    scene = bpy.context.scene
    was, part = scene.frame_current, scene.frame_subframe
    names: list[str] = []
    parent: list[int] = []
    picked: npt.NDArray[np.int64] = np.empty(0, dtype=np.int64)
    lengths: Floats = np.empty(0)
    rest: dict[str, float] = {}
    if rig is not None:
        data = rig.data
        assert isinstance(data, bpy.types.Armature) and rig.pose is not None
        bones = _tracked(rig)
        bones += [data.bones[name] for name in extra if data.bones[name] not in bones]
        names = [bone.name for bone in bones]
        at = {name: index for index, name in enumerate(names)}
        parent = [next((at[up.name] for up in bone.parent_recursive if up.name in at), -1) for bone in bones]
        order = {bone.name: index for index, bone in enumerate(rig.pose.bones)}
        picked = np.array([order[name] for name in names], dtype=np.int64)
        lengths = np.array([bone.length for bone in bones], dtype=np.float64)
    else:
        names, parent = [obj.name for obj in movers], [-1] * len(movers)
    count = len(names)
    world = np.empty((len(frames), count, 4, 4), dtype=np.float64)
    shots: list[Shot | None] = []
    try:
        for index, frame in enumerate(frames):
            scene.frame_set(frame)
            graph = bpy.context.evaluated_depsgraph_get()
            if rig is not None:
                ready = rig.evaluated_get(graph)
                assert ready.pose is not None
                flat = np.empty(len(ready.pose.bones) * 16, dtype=np.float32)
                ready.pose.bones.foreach_get("matrix", flat)
                local = flat.reshape(-1, 4, 4).transpose(0, 2, 1)[picked].astype(np.float64)
                world[index] = np.array(ready.matrix_world, dtype=np.float64) @ local
            else:
                world[index] = [np.array(obj.evaluated_get(graph).matrix_world) for obj in movers]
            shots.append(extent(meshes, graph))
    finally:
        scene.frame_set(was, subframe=part)

    head = world[:, :, :3, 3]
    tail = head + (world[:, :, :3, 1] * lengths[None, :, None] if rig is not None else 0.0)
    turns = _unit(world[:, :, :3, :3])
    place, turn = head.copy(), turns.copy()
    for index, up in enumerate(parent):
        if up >= 0:
            place[:, index] = np.einsum("fji,fj->fi", turns[:, up], head[:, index] - head[:, up])
            turn[:, index] = np.einsum("fji,fjk->fik", turns[:, up], turns[:, index])
    if rig is not None:
        size, rest = _rest(rig, names)
    else:
        spans = [float(np.linalg.norm(shot.high - shot.low)) for shot in shots if shot is not None]
        size = float(np.median(spans)) if spans else 1.0
    render = scene.render
    return Track(list(frames), render.fps / render.fps_base, names, parent, head, tail, place,
                 turn.reshape(len(frames), count, 9), shots, max(size, 1e-6), rest)


def _rest(rig: bpy.types.Object, names: Sequence[str]) -> tuple[float, dict[str, float]]:
    """How large a rig is at rest, and how high the head and tail of each of ``names`` are over its lowest."""
    data = rig.data
    assert isinstance(data, bpy.types.Armature)
    matrix = np.array(rig.matrix_world, dtype=np.float64)
    ends = np.array([[*data.bones[name].head_local, *data.bones[name].tail_local] for name in names],
                    dtype=np.float64).reshape(-1, 3)
    world = ends @ matrix[:3, :3].T
    size = float((world.max(axis=0) - world.min(axis=0)).max())
    heights = world[:, 2] - world[:, 2].min()
    return size, {f"{name}/{end}": float(heights[2 * index + place])
                  for index, name in enumerate(names) for place, end in enumerate(("head", "tail"))}


# --- Feet --------------------------------------------------------------------------------------


def feet_of(rig: bpy.types.Object) -> dict[str, list[str]]:
    """
    A rig's feet: name -> the bone ends that touch the ground (``"<bone>/head"`` or ``"/tail"``). An
    ``agent.animal``'s, or a humanoid's feet and toes; {} for another rig.
    """
    data = rig.data
    assert isinstance(data, bpy.types.Armature)
    from .animal import MARK
    from .animal import feet as paws

    if rig.get(MARK):
        return {name: [f"{name}/head", f"{name}/tail"] for name in paws(rig)}
    from .mocap.character import characterize

    try:
        found = characterize(rig)
    except ValueError:
        return {}
    feet: dict[str, list[str]] = {}
    for side in "lr":
        foot, toe = found.bone(f"foot_{side}"), found.bone(f"toe_{side}")
        if foot is not None:
            feet[foot] = [f"{foot}/tail"] + ([f"{toe}/tail"] if toe is not None else [])
    return feet


def _runs(flags: Flags) -> list[tuple[int, int]]:
    """First and last index of every run of True."""
    edge = np.diff(np.concatenate(([0], flags.astype(np.int8), [0])))
    return [(int(a), int(b) - 1) for a, b in zip(np.flatnonzero(edge == 1), np.flatnonzero(edge == -1), strict=True)]


def _speed(points: Floats, fps: float) -> Floats:
    """How fast points (frames, 2) move, taking the slower side at a start and a stop."""
    if len(points) < 2:
        return np.zeros(len(points))
    step = np.linalg.norm(np.diff(points, axis=0), axis=1) * fps
    return np.asarray(np.minimum(np.r_[step[0], step], np.r_[step, step[-1]]), dtype=np.float64)


def _belt(track: Track, points: Mapping[str, Floats], clear: Mapping[str, Floats]) -> Floats:
    """
    The way the ground runs under a figure that walks on the spot (metres a second, x and y): how
    its lowest feet move, when they keep one speed and the figure stays; else zero.
    """
    keys = list(points)
    if not keys or len(track.frames) < 4:
        return np.zeros(2)
    span = (len(track.frames) - 1) / track.fps
    gaps = np.stack([clear[key] for key in keys])
    both = np.maximum(gaps[:, 1:], gaps[:, :-1])  # how near the ground each stays from a frame to the next
    lowest = both.argmin(axis=0)
    steps = np.stack([np.diff(points[key][:, :2], axis=0) for key in keys]) * track.fps
    at = np.flatnonzero(both.min(axis=0) < _LOW * track.size)
    if len(at) < 3:
        return np.zeros(2)
    moves = steps[lowest[at], at]
    usual = np.median(moves, axis=0)
    speed = float(np.linalg.norm(usual))
    middle = track.middle()[:, :2]
    travel = float(np.linalg.norm(middle[-1] - middle[0])) / span
    apart = float(np.median(np.linalg.norm(moves - usual, axis=1)))
    if speed < 0.1 * track.size or travel > 0.25 * speed or apart > 0.35 * speed:
        return np.zeros(2)
    return np.asarray(usual, dtype=np.float64)


def _pivot(points: Floats, low: Flags) -> Floats:
    """
    How a foot goes over the ground: the way (frames, 2) of whichever of its points (points, frames,
    2) on the ground moves least from each frame to the next. One that rolls from heel to toe goes nowhere.
    """
    step = np.diff(points, axis=1)
    length = np.linalg.norm(step, axis=2)
    both = low[:, 1:] & low[:, :-1]
    length = np.where(both | ~both.any(axis=0), length, np.inf)
    least = step[length.argmin(axis=0), np.arange(step.shape[1])]
    return np.concatenate((points[0, :1], points[0, 0] + np.cumsum(least, axis=0)))


def _standing(speed: Floats, low: Flags, still: float, settle: int) -> list[tuple[int, int, int, int]]:
    """
    The runs a point stands for: (first, last, and the part of it to measure). A run ends where the
    point swings; coming to rest and leaving, up to ``settle`` frames each, are not slides.
    """
    fast = max(still, _SWING * float(np.percentile(speed, 95.0)) if len(speed) else 0.0)
    found: list[tuple[int, int, int, int]] = []
    for first, last in _runs(low & (speed < fast)):
        if last == first:
            continue
        a, b = first, last
        while a < min(first + settle, last) and speed[a] >= still:
            a += 1
        while b > max(last - settle, a) and speed[b] >= still:
            b -= 1
        found.append((first, last, a, b))
    return found


def stands(track: Track, feet: Mapping[str, Sequence[str]], ground: float | None
           ) -> tuple[list[Foot], float, Floats]:
    """
    When each of ``feet`` stands and how far it slides, the ground's height, and the way the ground
    runs under a figure that walks on the spot.
    """
    index = {name: at for at, name in enumerate(track.names)}
    points: dict[str, Floats] = {}
    for ends in feet.values():
        for key in ends:
            name, _, end = key.rpartition("/")
            points[key] = np.asarray((track.head if end == "head" else track.tail)[:, index[name]], dtype=np.float64)
    size = track.size
    sole = min((track.rest.get(key, 0.0) for key in points), default=0.0)
    above = {key: line[:, 2] - (track.rest.get(key, 0.0) - sole) for key, line in points.items()}
    if ground is None:
        lowest = min((float(np.percentile(line, 5.0)) for line in above.values()), default=0.0)
        ground = 0.0 if abs(lowest) < 0.08 * size else lowest
    clear = {key: line - ground for key, line in above.items()}
    belt = _belt(track, points, clear)
    still, settle = _STILL * size, max(1, math.floor(_SETTLE * track.fps))
    seconds = np.arange(len(track.frames), dtype=np.float64)[:, None] / track.fps
    found: list[Foot] = []
    for name, ends in feet.items():
        down, sliding = np.zeros(len(track.frames), dtype=bool), np.zeros(len(track.frames), dtype=bool)
        slides: list[tuple[int, int, float]] = []
        worst = 0.0
        moved = {key: points[key][:, :2] - belt * seconds for key in ends}
        low = np.stack([clear[key] < _LOW * size for key in ends])
        path = _pivot(np.stack([moved[key] for key in ends]), low)
        for first, last, a, b in _standing(_speed(path, track.fps), low.any(axis=0), still, settle):
            down[first:last + 1] = True
            # What still comes down, or lifts already, does not slide.
            over = np.min([clear[key][a:b + 1] for key in ends], axis=0)
            touch = np.flatnonzero(over < over.min() + _TOUCH * size) + a
            a, b = int(touch[0]), int(touch[-1])
            way = path[a:b + 1]
            far = float(np.linalg.norm(way - way[:1], axis=1).max())
            worst = max(worst, far)
            if far > _SLIDE * size:
                sliding[a:b + 1] = True
                slides.append((track.frames[a], track.frames[b], far))
        touching = min(ends, key=lambda key: float(np.median(clear[key])))
        found.append(Foot(name, [(track.frames[a], track.frames[b]) for a, b in _runs(down)], slides, worst,
                          down, sliding, points[touching]))
    return found, ground, belt


# --- Jumps, shakes, the ground and the loop ----------------------------------------------------


def _jolts(way: Floats, pop: float, snap: float, shake: float
           ) -> tuple[Floats, Floats, Floats]:
    """
    For movers (frames, movers, n): how far each frame is out of line, how far each step to the
    next frame jumps, and each frame's swing in a shake; 0 where there is none.
    """
    count, movers = way.shape[:2]
    pops, snaps, shakes = np.zeros((count, movers)), np.zeros((count, movers)), np.zeros((count, movers))
    if count < 4:
        return pops, snaps, shakes
    step = np.diff(way, axis=0)
    length = np.linalg.norm(step, axis=2)
    none = np.zeros((1, movers))
    before, after = np.concatenate((none, length[:-1])), np.concatenate((length[1:], none))
    beside = np.maximum(before, after)
    usual = np.percentile(length, 80.0, axis=0)  # what is fast all along jumps nowhere
    snaps[:-1] = np.where((length > snap) & (length > 4.0 * beside) & (length > 3.0 * usual), length, 0.0)
    turned = (step[1:] * step[:-1]).sum(axis=2) < -0.3 * length[1:] * length[:-1]
    size = np.minimum(length[1:], length[:-1])
    around = np.maximum(np.concatenate((none, length[:-2])), np.concatenate((length[2:], none)))
    pops[1:-1] = np.where(turned & (size - around > pop) & (size > 2.0 * np.maximum(around, usual)), size, 0.0)
    swings = turned & (size > shake)
    for mover in np.flatnonzero(swings.sum(axis=0) >= _SWINGS):
        for a, b in _runs(np.asarray(swings[:, mover])):
            if b - a + 1 >= _SWINGS:
                shakes[a:b + 3, mover] = float(size[a:b + 1, mover].mean())
    # A swing of a shake is out of line too, but it is not a jolt of its own.
    pops[shakes > 0.0] = 0.0
    return pops, snaps, shakes


def _gathered(kind: str, track: Track, sizes: Floats, turned: Flags) -> list[Fault]:
    """One fault for each frame that something jumps in, at the worst mover, counting the others."""
    out: list[Fault] = []
    for frame in np.flatnonzero((sizes > 0.0).any(axis=1)):
        row = sizes[frame] * np.where(turned[frame], 0.33, 1.0)
        worst = int(row.argmax())
        first = track.frames[int(frame)]
        out.append(Fault(kind, track.names[worst], first, first + 1 if kind == "JUMP" else first,
                         float(sizes[frame, worst]), bool(turned[frame, worst]), int((row > 0.0).sum()) - 1))
    return out


def _stops(track: Track, turns: Floats) -> float:
    """The share of frames that nothing moves in, when it stops and goes over and over; else 0."""
    moved = (np.linalg.norm(np.diff(track.place, axis=0), axis=2) / track.size
             + np.linalg.norm(np.diff(turns, axis=0), axis=2)).max(axis=1)
    moving = moved > 1e-5
    if len(moved) < 8 or not moving.any():
        return 0.0
    still = moved < 0.02 * float(np.median(moved[moving]))
    share, turns_ = float(still.mean()), int(np.count_nonzero(np.diff(still.astype(np.int8)) == 1))
    return share if share > 0.2 and turns_ > 0.12 * len(moved) else 0.0


def faults(track: Track, feet: Sequence[Foot], ground: float, *, loops: bool) -> list[Fault]:
    """
    What is wrong, the worst first: SLIDE, TWITCH (one frame out of line), JUMP (between two
    frames), SHAKE, STEPS (moves on every other frame), UNDER (the ground) and LOOP (``loops``: the
    last frame should be the first).
    """
    found = [Fault("SLIDE", foot.name, first, last, far) for foot in feet for first, last, far in foot.slides]
    size = track.size
    turns = track.turn / math.sqrt(2.0)  # a small turn's length is its angle
    placed = _jolts(track.place, _POP[0] * size, _SNAP[0] * size, _SHAKE[0] * size)
    turned = _jolts(turns, _POP[1], _SNAP[1], _SHAKE[1])

    def both(which: int) -> tuple[Floats, Flags]:
        by_turn = turned[which] * 0.33 > placed[which]
        return np.where(by_turn, turned[which], placed[which]), by_turn

    jumps, by_turn = both(1)
    stops = _stops(track, turns)
    if stops:
        found.append(Fault("STEPS", "", track.frames[0], track.frames[-1], stops))
    else:
        found += _gathered("JUMP", track, jumps, by_turn)
        # What jumps and stays is not a twitch as well.
        pops, pop_turned = both(0)
        near = (jumps > 0.0).any(axis=1)
        near |= np.r_[False, near[:-1]]
        pops[near] = 0.0
        found += _gathered("TWITCH", track, pops, pop_turned)
    shakes, shake_turned = both(2)
    for first, last in _runs(np.asarray((shakes > 0.0).any(axis=1))):
        part = shakes[first:last + 1] * np.where(shake_turned[first:last + 1], 0.33, 1.0)
        worst = int(part.max(axis=0).argmax())
        at = int(part[:, worst].argmax())
        found.append(Fault("SHAKE", track.names[worst], track.frames[first], track.frames[last],
                           float(shakes[first + at, worst]), bool(shake_turned[first + at, worst]),
                           int((part.max(axis=0) > 0.0).sum()) - 1))
    depth = np.array([0.0 if shot is None else ground - shot.low[2] for shot in track.shots])
    for first, last in _runs(np.asarray(depth > _UNDER * size)):
        at = first + int(depth[first:last + 1].argmax())
        found.append(Fault("UNDER", "", track.frames[first], track.frames[last], float(depth[at])))
    if loops and len(track.frames) > 2:
        found += _seam(track)
    return sorted(found, key=lambda fault: -fault.weight)


def _seam(track: Track) -> list[Fault]:
    """How far the last frame is from the first, the way travelled aside."""
    turned = np.linalg.norm(track.turn[-1] - track.turn[0], axis=1) / math.sqrt(2.0)
    apart = track.place[-1] - track.place[0]
    apart[[up < 0 for up in track.parent], :2] = 0.0
    placed = np.linalg.norm(apart, axis=1)
    by_turn, by_place = int(turned.argmax()), int(placed.argmax())
    first, last = track.frames[0], track.frames[-1]
    if turned[by_turn] > _LOOP[1] and turned[by_turn] * 0.33 >= placed[by_place]:
        return [Fault("LOOP", track.names[by_turn], first, last, float(turned[by_turn]), turned=True)]
    if placed[by_place] > _LOOP[0] * track.size:
        return [Fault("LOOP", track.names[by_place], first, last, float(placed[by_place]))]
    return []
