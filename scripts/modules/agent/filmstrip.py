# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
An animation in one picture, and measured: many frames side by side over a floor whose lines stay
put, a time line of when each foot stands, and what is wrong, each with its frames.

``strip("Hero")`` draws and measures what the scene plays, ``measure("Hero")`` measures alone.
Seen are SLIDE (a foot moves while it stands), TWITCH (one frame out of line), JUMP (from one frame
to the next), SHAKE, STEPS (moves on every other frame), UNDER (the ground) and LOOP (a cycle whose
last frame is not its first). A figure that walks on the spot is measured against the floor that
would run under it.
"""

from __future__ import annotations

__all__ = (
    "FAULTS",
    "measure",
    "strip",
)

import math
import os
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, cast

import bpy
import numpy as np
import numpy.typing as npt

from . import _track
from ._numbers import number, shown, whole
from ._result import returns
from .image import grid as _image_grid
from .image import text as _image_text
from .image import write as _image_write
from .schema import suggest
from .snapshot import BACKGROUND, MODES, view_pixels, view_vectors

Floats = npt.NDArray[np.float64]
Picture = npt.NDArray[np.float32]

#: What ``problems`` can name, and what each means.
FAULTS: dict[str, str] = {
    "SLIDE": "a foot moves while it stands",
    "TWITCH": "one frame is out of line with those around it",
    "JUMP": "a joint jumps from one frame to the next",
    "SHAKE": "a joint goes back and forth frame after frame",
    "STEPS": "the pose holds and jumps (constant interpolation, or keys at another frame rate)",
    "UNDER": "the model is under the ground",
    "LOOP": "the last frame of a cycle is not its first",
}

_MOST_FRAMES = 1200  # that one call measures
_FIRST_FRAMES = 300  # measured of a long animation when no range is given
_MOST_SHOWN = 48
_MOST_PROBLEMS = 20
_WIDE = 1560  # pixels: a wider picture is scaled down by most readers
_PAPER = (0.098, 0.098, 0.098, 1.0)
_INK = (0.94, 0.94, 0.94, 1.0)
_SOFT = (0.61, 0.61, 0.61, 1.0)
_HAIR = (0.24, 0.24, 0.24)
_FLOOR = (0.40, 0.40, 0.40)
_STANDS = (0.200, 0.549, 0.929)
_WRONG = (0.906, 0.400, 0.141)
_KEYS = ("name", "range", "fps", "ok", "problems", "notes", "feet", "ground", "in_place", "speed")
_SHAPES: dict[str, Sequence[str]] = {"problems": ("kind", "where", "first", "last", "amount", "unit", "says"),
                                     "feet.*": ("planted", "slide")}
_count = 0


# --- What to look at ---------------------------------------------------------------------------


@dataclass
class _Cast:
    """The figure: its rig (if any), what moves by itself without one, and the meshes to draw."""

    name: str
    rig: bpy.types.Object | None
    movers: list[bpy.types.Object]
    meshes: list[bpy.types.Object]

    @property
    def lead(self) -> bpy.types.Object:
        return self.rig if self.rig is not None else self.movers[0]


def _found(value: object) -> list[bpy.types.Object]:
    """Objects or names, one or a list, as objects."""
    items: list[object] = list(cast("Sequence[object]", value)) if isinstance(value, (list, tuple)) else [value]
    out: list[bpy.types.Object] = []
    for item in items:
        if isinstance(item, bpy.types.Object):
            out.append(item)
            continue
        if not isinstance(item, str):
            raise TypeError(f"objects must be objects or their names, not {type(item).__name__}")
        obj = bpy.data.objects.get(item)
        if obj is None:
            raise ValueError(f"no object {item!r}{suggest(item, bpy.data.objects.keys())}")
        out.append(obj)
    if not out:
        raise ValueError("objects is empty: name the animated figure")
    return out


def _rig_of(obj: bpy.types.Object) -> bpy.types.Object | None:
    if obj.type == 'ARMATURE':
        return obj
    for modifier in obj.modifiers:
        if isinstance(modifier, bpy.types.ArmatureModifier) and modifier.object is not None:
            return modifier.object
    up = obj.parent
    return up if up is not None and up.type == 'ARMATURE' else None


def _cast_of(objects: object) -> _Cast:
    """Who is meant: the first rig named (or that a named mesh hangs on) with all it carries, or the objects."""
    given = _found(objects)
    rig = next((found for obj in given if (found := _rig_of(obj)) is not None), None)
    meshes = [obj for obj in given if obj.type == 'MESH']
    if rig is None:
        inside = [child for obj in given for child in obj.children_recursive if child.type == 'MESH']
        return _Cast(given[0].name, None, given, list(dict.fromkeys(meshes + inside)))
    if not meshes:
        scene = bpy.context.scene.objects
        meshes = [obj for obj in scene if obj.type == 'MESH' and _rig_of(obj) == rig and obj.visible_get()]
    return _Cast(rig.name, rig, [rig], meshes)


def _curves(action: bpy.types.Action) -> list[bpy.types.FCurve]:
    return [curve for layer in action.layers for strip_ in layer.strips
            if isinstance(strip_, bpy.types.ActionKeyframeStrip) for bag in strip_.channelbags for curve in bag.fcurves]


def _cyclic(action: bpy.types.Action | None) -> bool:
    if action is None:
        return False
    return bool(action.use_cyclic) or any(modifier.type == 'CYCLES' for curve in _curves(action)
                                          for modifier in curve.modifiers)


def _action_of(cast_: _Cast, action: object) -> bpy.types.Action | None:
    """The action asked for (or its name), or the one that plays."""
    if action is None:
        data = cast_.lead.animation_data
        return None if data is None else data.action
    if isinstance(action, str):
        found = bpy.data.actions.get(action)
        if found is None:
            raise ValueError(f"no action {action!r}{suggest(action, bpy.data.actions.keys())}")
        return found
    if not isinstance(action, bpy.types.Action):
        raise TypeError(f"action must be an action or its name, not {type(action).__name__}")
    return action


def _range_of(cast_: _Cast, action: bpy.types.Action | None, given: Sequence[int] | None) -> tuple[int, int, bool]:
    """The first and last frame, and whether a long animation was cut to them."""
    if given is not None:
        if isinstance(given, str) or not isinstance(given, Sequence) or len(given) != 2:  # pyright: ignore[reportUnnecessaryIsInstance] (callers send any JSON)
            raise TypeError(f"frame_range must be (first, last), not {shown(given)}")
        first, last = (whole(value, f"frame_range[{at}]", low=-1000000, high=1000000) for at, value in enumerate(given))
        if last <= first:
            raise ValueError(f"frame_range must run forward, not {first} to {last}")
        if last - first >= _MOST_FRAMES:
            raise ValueError(f"at most {_MOST_FRAMES} frames at a time, not {last - first + 1}")
        return first, last, False
    data = cast_.lead.animation_data
    strips = [item for track in data.nla_tracks if not track.mute for item in track.strips] if data else []
    if action is not None:
        first, last = math.floor(action.frame_range[0]), math.ceil(action.frame_range[1])
    elif strips:
        first = math.floor(min(item.frame_start for item in strips))
        last = math.ceil(max(item.frame_end for item in strips))
    else:
        first, last = bpy.context.scene.frame_start, bpy.context.scene.frame_end
    if last <= first:
        last = first + 1
    return first, min(last, first + _FIRST_FRAMES - 1), last - first >= _FIRST_FRAMES


@contextmanager
def _playing(cast_: _Cast, action: bpy.types.Action | None, asked: bool) -> Generator[None]:
    """The action that was asked for playing alone, else the scene as it is."""
    if not asked or action is None:
        yield
        return
    from .mocap._pose import playing

    with playing(cast_.lead, action):
        yield


# --- Measuring ---------------------------------------------------------------------------------


@dataclass
class _Report:
    track: _track.Track
    feet: list[_track.Foot]
    faults: list[_track.Fault]
    ground: float
    belt: Floats
    answer: dict[str, Any]


def _long(metres: float) -> str:
    """A length as one would say it."""
    if metres < 0.01:
        return f"{metres * 1000.0:.1f} mm"
    return f"{metres * 100.0:.1f} cm" if metres < 1.0 else f"{metres:.2f} m"


def _size_of(fault: _track.Fault) -> str:
    return f"{math.degrees(fault.amount):.0f}°" if fault.turned else _long(fault.amount)


def _when(fault: _track.Fault) -> str:
    return f"frame {fault.first}" if fault.first == fault.last else f"frames {fault.first} to {fault.last}"


def _says(fault: _track.Fault) -> str:
    """A fault in words."""
    amount, when, more = _size_of(fault), _when(fault), f", with {fault.others} more" if fault.others else ""
    match fault.kind:
        case "SLIDE":
            return f"{fault.where} slides {amount} while it stands, {when}"
        case "TWITCH":
            return f"{fault.where} is {amount} out of line at {when}{more}"
        case "JUMP":
            return f"{fault.where} jumps {amount} between frames {fault.first} and {fault.last}{more}"
        case "SHAKE":
            return f"{fault.where} shakes by {amount}, {when}{more}"
        case "STEPS":
            return (f"the pose holds and jumps instead of moving ({fault.amount:.0%} of the frames): constant "
                    "interpolation, or keys at another frame rate")
        case "UNDER":
            return f"{amount} under the ground, {when}"
        case _:
            return f"the last frame ({fault.last}) is not the first ({fault.first}) again: {fault.where} is {amount} off"


def _problem(fault: _track.Fault) -> dict[str, Any]:
    if fault.kind == "STEPS":
        amount, unit = round(fault.amount, 3), "share"
    elif fault.turned:
        amount, unit = round(math.degrees(fault.amount), 2), "degrees"
    else:
        amount, unit = round(fault.amount, 5), "m"
    return {"kind": fault.kind, "where": fault.where, "first": fault.first, "last": fault.last, "amount": amount,
            "unit": unit, "says": _says(fault)}


def _feet_named(cast_: _Cast, feet: object) -> dict[str, list[str]]:
    """The feet to watch: the bones asked for, or those the rig is known by."""
    if cast_.rig is None:
        if feet:
            raise ValueError(f"feet are bones, and {cast_.name!r} has no armature")
        return {}
    if feet is None:
        return _track.feet_of(cast_.rig)
    if isinstance(feet, str) or not isinstance(feet, Sequence):
        raise TypeError(f"feet must be a list of bone names, not {shown(feet)}")
    data = cast_.rig.data
    assert isinstance(data, bpy.types.Armature)
    for name in feet:
        if not isinstance(name, str) or name not in data.bones:
            raise ValueError(f"feet: {cast_.name!r} has no bone {name!r}{suggest(str(name), data.bones.keys())}")
    return {str(name): [f"{name}/head", f"{name}/tail"] for name in feet}


def _measured(cast_: _Cast, action: bpy.types.Action | None, frame_range: Sequence[int] | None, feet: object,
              ground: object, loop: object) -> _Report:
    first, last, cut = _range_of(cast_, action, frame_range)
    if loop is not None and not isinstance(loop, bool):
        raise TypeError(f"loop must be True, False or None, not {shown(loop)}")
    level = None if ground is None else number(ground, "ground")
    named = _feet_named(cast_, feet)
    extra = list(dict.fromkeys(key.rpartition("/")[0] for ends in named.values() for key in ends))
    track = _track.read(cast_.rig, cast_.movers, cast_.meshes, range(first, last + 1), extra)
    stood, height, belt = _track.stands(track, named, level)
    full = frame_range is None and not cut
    loops = bool(loop) if loop is not None else full and _cyclic(action)
    # Only what walks, or was given a floor, has one to be under.
    if not named and level is None:
        track.shots = [None] * len(track.shots) if cast_.rig is None else track.shots
    wrong = _track.faults(track, stood, height, loops=loops)
    speed = float(np.linalg.norm(belt))
    middle = track.middle()[:, :2]
    if not speed:
        speed = float(np.linalg.norm(middle[-1] - middle[0])) * track.fps / (len(track.frames) - 1)
    notes: list[str] = []
    if belt.any():
        notes.append(f"moves on the spot: the floor would pass at {speed:.2f} m/s, and the feet are measured against it")
    if cut:
        notes.append(f"a long animation: frames {first} to {last} were measured; give frame_range for others")
    if cast_.rig is not None and not named:
        notes.append("no feet known on this rig: name their bones with feet=[...] to have their sliding measured")
    if named and not any(foot.planted for foot in stood):
        notes.append(f"no foot stands on the ground (at {height:.3g} m); give its height with ground= if it is elsewhere")
    if len(wrong) > _MOST_PROBLEMS:
        notes.append(f"{len(wrong) - _MOST_PROBLEMS} smaller problems are left out")
    answer: dict[str, Any] = {
        "name": cast_.name, "range": [first, last], "fps": round(track.fps, 3), "ok": not wrong,
        "problems": [_problem(fault) for fault in wrong[:_MOST_PROBLEMS]], "notes": notes,
        "feet": {foot.name: {"planted": [list(run) for run in foot.planted], "slide": round(foot.slide, 5)}
                 for foot in stood},
        "ground": round(height, 5), "in_place": bool(belt.any()), "speed": round(speed, 4)}
    return _Report(track, stood, wrong, height, belt, answer)


@returns(*_KEYS, nested=_SHAPES)
def measure(objects: bpy.types.Object | str | Sequence[bpy.types.Object | str], *,
            action: bpy.types.Action | str | None = None, frame_range: Sequence[int] | None = None,
            feet: Sequence[str] | None = None, ground: float | None = None, loop: bool | None = None) -> dict[str, Any]:
    """
    What is wrong with an animation, frame by frame.

    :param objects: The rig, a model that hangs on it, or objects that move by themselves.
    :param action: Play this action (or name) alone; default the scene as it plays, with its
        constraints, drivers, NLA strips and physics.
    :param frame_range: First and last frame; default the action's, or else the scene's (the first
        300 frames of a longer one).
    :param feet: Bones whose ends stand on the ground; default a humanoid's or an ``agent.animal``'s feet.
    :param ground: The ground's height; default 0, or where the feet come down when that is elsewhere.
    :param loop: Whether the last frame should be the first again; default for a cyclic action.
    :return: ``problems``, the worst first: each its ``kind`` (:data:`FAULTS`), ``where`` (a bone or
        object), ``first`` and ``last`` frame, ``amount`` in ``unit`` ("m", "degrees" or "share" of
        the frames) and ``says`` in words; ``ok`` without any. ``feet``: for each, the frames it is
        ``planted`` and the farthest it slides meanwhile. ``in_place`` with the ``speed`` the
        floor would pass at (else the speed it travels at).
    """
    cast_ = _cast_of(objects)
    played = _action_of(cast_, action)
    with _playing(cast_, played, action is not None):
        return _measured(cast_, played, frame_range, feet, ground, loop).answer


# --- Drawing -----------------------------------------------------------------------------------


@dataclass
class _Camera:
    """One flat view for every cell. ``centres``: what each shown frame looks at; ``scale``: pixels a metre."""

    view: str
    right: Floats
    up: Floats
    near: Floats  # level, toward the camera
    centres: Floats
    radius: float
    scale: float
    square: int
    width: int
    height: int

    def pixel(self, at: int, point: Floats) -> tuple[float, float]:
        """Column and row (from the top left of cell ``at``) of a point."""
        way = point - self.centres[at]
        return (self.width / 2.0 + float(way @ self.right) * self.scale,
                self.height / 2.0 - float(way @ self.up) * self.scale)


def _facing(report: _Report) -> str:
    """The view to take: from the side of the way it goes, or a three-quarter one."""
    middle = report.track.middle()[:, :2]
    way = -report.belt if report.belt.any() else middle[-1] - middle[0]
    if np.linalg.norm(way) < 0.3 * report.track.size:
        return "three_quarter"
    return f"az{round(math.degrees(math.atan2(float(way[0]), -float(way[1])))) + 90}el8"


def _path(report: _Report, shown_: Sequence[int], follow: bool) -> Floats:
    """The place each shown frame looks at, level: one place, or along the figure's way with its bobbing left out."""
    middle = report.track.middle()
    middle[:, 2] = 0.0
    if not follow:
        return np.repeat((middle.min(axis=0, keepdims=True) + middle.max(axis=0, keepdims=True)) / 2.0, len(shown_), axis=0)
    reach = min(len(middle) - 1, max(2, round(report.track.fps / 2.0)))
    ahead = 2.0 * middle[-1] - middle[-2:-reach - 2:-1]
    behind = 2.0 * middle[0] - middle[reach:0:-1]
    line = np.concatenate((behind, middle, ahead))
    weights = np.hanning(2 * reach + 3)[1:-1]
    smooth = np.stack([np.convolve(line[:, axis], weights / weights.sum(), mode="valid") for axis in range(3)], axis=1)
    first = report.track.frames[0]
    return np.asarray(smooth[[frame - first for frame in shown_]], dtype=np.float64)


def _camera(cast_: _Cast, report: _Report, shown_: Sequence[int], view: str, size: int, follow: bool) -> _Camera:
    """Fit all shown frames in cells ``size`` pixels tall."""
    towards, hint = view_vectors(view)
    toward = np.array(towards, dtype=np.float64)
    right = np.cross(np.array(hint, dtype=np.float64), toward)
    right /= np.linalg.norm(right)
    axes = np.array([right, np.cross(toward, right), toward], dtype=np.float64)
    level = np.array([towards.x, towards.y, 0.0]) if math.hypot(towards.x, towards.y) > 1e-3 else -axes[1]
    level /= np.linalg.norm(level)
    centres = _path(report, shown_, follow)
    low, high = np.full(3, np.inf), np.full(3, -np.inf)
    for at, frame in enumerate(shown_):
        bpy.context.scene.frame_set(frame)
        graph = bpy.context.evaluated_depsgraph_get()

        def glance(points: Floats, centre: Floats = centres[at]) -> None:
            flat = (points - centre) @ axes.T
            np.minimum(low, flat.min(axis=0), out=low)
            np.maximum(high, flat.max(axis=0), out=high)

        if _track.extent(cast_.meshes, graph, glance) is None:
            index = report.track.frames.index(frame)
            glance(np.concatenate((report.track.head[index], report.track.tail[index])))
        # A little of the floor, when it is near.
        floor = np.array([*centres[at][:2], report.ground])
        if abs((floor - centres[at]) @ axes[1] - low[1]) < 0.6 * report.track.size:
            half = 0.3 * report.track.size * level
            glance(np.stack((floor - half, floor + half)))
    spare = 0.04 * float((high - low)[:2].max()) + 1e-6
    halves = (high - low) / 2.0 + spare
    halves[1] = max(halves[1], halves[0] / 2.2)
    halves[0] = max(halves[0], halves[1] * 0.35)
    scale = size / (2.0 * float(halves[1]))
    width = 2 * math.ceil(float(halves[0]) * scale)
    radius = max(float(halves[0]), float(halves[1]), float(halves[2]) / 1.4) / 1.05
    square = 2 * math.ceil(1.05 * radius * scale)
    if square > 4096:
        raise ValueError(f"size: cells {size} pixels tall need a picture {square} pixels wide; give a smaller size")
    radius = square / (2.1 * scale)
    centres = centres + ((low + high) / 2.0) @ axes
    return _Camera(view, axes[0], axes[1], level, centres, radius, scale, square, width, size)


def _nice(length: float) -> float:
    """The round number (1, 2 or 5 times a power of ten) under ``length``."""
    power = 10.0 ** math.floor(math.log10(length))
    return power * max(step for step in (1.0, 2.0, 5.0) if step * power <= length * 1.0001)


def _draw_floor(cell: Picture, free: npt.NDArray[np.bool_], camera: _Camera, at: int, seconds: float,
                report: _Report, step: float) -> None:
    """Lines that lie still on the ground (and run with it under a figure on the spot), behind the figure."""
    drift = np.array([*(report.belt * seconds), 0.0])
    centre = np.array([*camera.centres[at][:2], report.ground])
    deep = max(0.3 * report.track.size, step)
    height, width = free.shape
    ink = np.zeros((height, width), dtype=np.float32)
    across, along = float((centre - drift) @ camera.right), float((centre - drift) @ camera.near)
    ends = sorted(camera.pixel(at, centre + camera.near * way)[1] for way in (-deep, deep))
    if ends[1] - ends[0] < 8.0:  # seen from the side: ticks under the ground's line
        middle = (ends[0] + ends[1]) / 2.0
        ends = [middle, middle + max(6.0, height / 36.0)]
        rows = [middle]
    else:
        lines = range(math.ceil((along - deep) / step), math.floor((along + deep) / step) + 1)
        rows = [camera.pixel(at, centre + camera.near * (line * step - along))[1] for line in lines]
    top, bottom = max(0, round(ends[0])), min(height, round(ends[1]) + 1)
    reach = width / camera.scale / 2.0
    for line in range(math.floor((across - reach) / step), math.ceil((across + reach) / step) + 1):
        column = width / 2.0 + (line * step - across) * camera.scale
        left = math.floor(column - 0.5)
        for x, share in ((left, 1.0 - (column - 0.5 - left)), (left + 1, column - 0.5 - left)):
            if 0 <= x < width and top < bottom:
                ink[top:bottom, x] = np.maximum(ink[top:bottom, x], share)
    for row in rows:
        if 0 <= round(row) < height:
            ink[round(row)] = 1.0
    shade = (ink * free)[..., None]
    cell[..., :3] = cell[..., :3] * (1.0 - shade) + np.asarray(_FLOOR, dtype=np.float32) * shade


def _dot(cell: Picture, column: float, row: float, radius: float, colour: Sequence[float], *, hollow: bool = False) -> None:
    """A disc (or ring) with a dark rim."""
    height, width = cell.shape[:2]
    reach = math.ceil(radius + 3.0)
    x0, x1 = max(0, int(column) - reach), min(width, int(column) + reach + 1)
    y0, y1 = max(0, int(row) - reach), min(height, int(row) + reach + 1)
    if x0 >= x1 or y0 >= y1:
        return
    ys, xs = np.mgrid[y0:y1, x0:x1]
    far = np.hypot(xs + 0.5 - column, ys + 0.5 - row)
    part = cell[y0:y1, x0:x1, :3]
    layers = [(radius + 2.0, _PAPER[:3]), (radius, colour)]
    for edge, ink in layers:
        cover = np.clip(edge - far + 0.5, 0.0, 1.0)
        if hollow:
            cover *= np.clip(far - (2.0 * radius - edge - 2.0) + 0.5, 0.0, 1.0)
        part[...] = part * (1.0 - cover[..., None]) + np.asarray(ink, dtype=np.float32) * cover[..., None]


_WORDS = {"SLIDE": "slides", "TWITCH": "twitch", "JUMP": "jump", "SHAKE": "shakes", "UNDER": "under", "LOOP": "loop"}


def _cell(cast_: _Cast, report: _Report, camera: _Camera, at: int, frame: int, mode: str, step: float) -> Picture:
    """One frame, drawn as the scene stands now, under its number."""
    index = report.track.frames.index(frame)
    if cast_.meshes:
        pixels = view_pixels(cast_.meshes, camera.view, mode, size=camera.square,
                             bounds=(tuple(float(v) for v in camera.centres[at]), camera.radius))
    else:
        pixels = np.empty((camera.square, camera.square, 4), dtype=np.uint8)
        pixels[...] = [round(value * 255) for value in BACKGROUND]
    x, y = (camera.square - camera.width) // 2, (camera.square - camera.height) // 2
    part = pixels[::-1][y:y + camera.height, x:x + camera.width]
    free = (part[..., :3] == [round(value * 255) for value in BACKGROUND[:3]]).all(axis=-1)
    cell: Picture = part.astype(np.float32) / 255.0
    cell[..., 3] = 1.0
    _draw_floor(cell, free, camera, at, index / report.track.fps, report, step)
    if not cast_.meshes:
        for head, tail in zip(report.track.head[index], report.track.tail[index], strict=True):
            for share in np.linspace(0.0, 1.0, 24):
                column, row = camera.pixel(at, head + (tail - head) * share)
                if 1 <= row < camera.height - 1 and 1 <= column < camera.width - 1:
                    cell[int(row) - 1:int(row) + 1, int(column) - 1:int(column) + 1, :3] = 0.8
    radius = max(4.0, camera.height / 56.0)
    names = report.track.names
    here = [fault for fault in report.faults if fault.first <= frame <= fault.last
            and fault.kind not in ("STEPS", "LOOP")]
    for fault in here:
        if fault.where in names and fault.kind != "SLIDE":
            _dot(cell, *camera.pixel(at, report.track.tail[index, names.index(fault.where)]), radius + 2.0, _WRONG,
                 hollow=True)
    for foot in report.feet:
        if foot.down[index]:
            _dot(cell, *camera.pixel(at, foot.points[index]), radius, _WRONG if foot.sliding[index] else _STANDS)
    strip_ = max(16, camera.height // 13)
    label = np.empty((strip_, camera.width, 4), dtype=np.float32)
    label[...] = _PAPER
    height = round(strip_ * 0.75)
    label = _image_text(label, str(frame), (4, (strip_ - math.ceil(height * 1.3)) // 2), origin="TOP", size_px=height,
                        color=_INK)
    words = list(dict.fromkeys(_WORDS[fault.kind] for fault in here))
    if words:
        left = 12 + round(height * 0.62) * len(str(frame))
        side = max(6, strip_ // 3)
        label[(strip_ - side) // 2:(strip_ + side) // 2, left:left + side, :3] = _WRONG
        label = _image_text(label, ", ".join(words), (left + side + 5, (strip_ - math.ceil(height * 1.3)) // 2),
                            origin="TOP", size_px=height, color=_INK)
    return np.concatenate((label, cell))


def _bar(panel: Picture, x0: float, x1: float, y0: int, y1: int, colour: Sequence[float]) -> None:
    left, right = max(0, round(x0)), min(panel.shape[1], max(round(x0) + 2, round(x1)))
    panel[y0:y1, left:right, :3] = colour


def _timeline(report: _Report, shown_: Sequence[int], width: int, text: int) -> Picture | None:
    """When each foot stands (and where it slides), and when the rest goes wrong, over the frames."""
    others = [fault for fault in report.faults if fault.kind in ("TWITCH", "JUMP", "SHAKE", "UNDER")]
    rows = [foot.name for foot in report.feet]
    for name, kinds in (("jolts", ("TWITCH", "JUMP", "SHAKE")), ("under ground", ("UNDER",))):
        if any(fault.kind in kinds for fault in others):
            rows.append(name)
    if not rows:
        return None
    tall, thick = round(text * 1.9), round(text * 1.0)
    gutter = min(width // 4, 14 + round(text * 0.62) * max(len(row) for row in rows))
    head = round(text * 2.0)
    panel = np.empty((head + tall * len(rows) + round(text * 2.2), width, 4), dtype=np.float32)
    panel[...] = _PAPER
    frames = report.track.frames
    first, last = frames[0], frames[-1]
    unit = (width - gutter - 12) / (last - first + 1)

    def across(frame: float) -> float:
        return gutter + (frame - first) * unit

    bottom = head + tall * len(rows)
    for frame in shown_:  # where the pictures above are
        column = round(across(frame + 0.5))
        panel[head:bottom + 5, column:column + 1, :3] = _HAIR

    def write(words: str, x: float, y: float, colour: Sequence[float]) -> None:
        nonlocal panel
        panel = _image_text(panel, words, (round(x), round(y)), origin="TOP", size_px=text, color=colour)

    spot = gutter
    for words, colour in (("stands", _STANDS), ("slides or goes wrong", _WRONG)):
        if not (report.feet if colour == _STANDS else others or any(foot.slides for foot in report.feet)):
            continue
        side = round(text * 0.8)
        top = round(text * 0.55)
        panel[top:top + side, spot:spot + side, :3] = colour
        write(words, spot + side + 6, text * 0.3, _SOFT)
        spot += side + 26 + round(text * 0.55 * len(words))
    for row, name in enumerate(rows):
        y0 = head + row * tall + (tall - thick) // 2
        write(name, 8, y0 - text * 0.15, _INK)
        room = 0.0  # the end of the last label
        if row < len(report.feet):
            foot = report.feet[row]
            for a, b in foot.planted:
                _bar(panel, across(a), across(b + 1), y0, y0 + thick, _STANDS)
            marks = [(a, b, _long(far)) for a, b, far in foot.slides]
        else:
            chosen = ("UNDER",) if name == "under ground" else ("TWITCH", "JUMP", "SHAKE")
            marks = [(fault.first, fault.last, f"{fault.where} {_size_of(fault)}".strip())
                     for fault in sorted(others, key=lambda fault: fault.first) if fault.kind in chosen]
        for a, b, words in marks:
            _bar(panel, across(a), across(b + 1), y0, y0 + thick, _WRONG)
        for a, b, words in marks:
            long = text * 0.56 * len(words)
            inside = across(b + 1) - across(a) > long + 10
            x = across(a) + 5 if inside else across(b + 1) + 5
            clear = not any(across(c) < x + long and x < across(d + 1) for c, d, _ in marks if (c, d) != (a, b))
            if row < len(report.feet) and not inside:
                clear = clear and not any(across(c) < x + long and x < across(d + 1)
                                          for c, d in report.feet[row].planted if not c <= b <= d or d > b)
            if x > room and x + long < width and clear:
                write(words, x, y0 - text * 0.15, _INK)
                room = x + long + 6
    step = max(1, round(_nice(max(1.0, 56.0 / unit))))
    for frame in range(math.ceil(first / step) * step, last + 1, step):
        words = str(frame)
        write(words, across(frame + 0.5) - text * 0.28 * len(words), bottom + 6, _SOFT)
    return panel


def _shown(frames: object, first: int, last: int) -> list[int]:
    """The frames to draw: so many of them evenly, or those listed."""
    if isinstance(frames, (list, tuple, range)):
        picked = [whole(value, f"frames[{at}]", low=-1000000, high=1000000)
                  for at, value in enumerate(cast("Sequence[object]", frames))]
        if not 1 <= len(picked) <= _MOST_SHOWN:
            raise ValueError(f"frames: list 1 to {_MOST_SHOWN} of them, not {len(picked)}")
        outside = [frame for frame in picked if not first <= frame <= last]
        if outside:
            raise ValueError(f"frames: {outside[0]} is outside {first} to {last}; give a wider frame_range")
        return sorted(set(picked))
    count = whole(frames, "frames", low=1, high=_MOST_SHOWN)
    if count == 1:
        return [(first + last) // 2]
    return sorted({round(first + (last - first) * at / (count - 1)) for at in range(count)})


@returns(*_KEYS, "filepath", "width", "height", "frames", "view", nested=_SHAPES)
def strip(objects: bpy.types.Object | str | Sequence[bpy.types.Object | str], *, frames: int | Sequence[int] = 12,
          action: bpy.types.Action | str | None = None, frame_range: Sequence[int] | None = None,
          view: str | None = None, mode: str = "CLAY", size: int = 260, columns: int | None = None,
          follow: bool | None = None, feet: Sequence[str] | None = None, ground: float | None = None,
          loop: bool | None = None, filepath: str | None = None) -> dict[str, Any]:
    """
    An animation as one picture, and measured (:func:`measure`, whose answer this returns with the
    picture's). Each cell is a frame, its number over it; floor lines stay put on the ground, so a
    standing foot stays by its line. A blue dot is a foot that stands, an orange one a foot that
    slides, an orange ring a joint that jumps or shakes. Under the cells, a time line: when each
    foot stands and slides, and when the rest goes wrong.

    :param frames: How many frames to draw, evenly spread (1 to 48), or the ones to draw. Every
        frame of the range is measured, whichever are drawn.
    :param view: ``agent.snapshot`` view (a name or ``"az<deg>el<deg>"``); default from the side of
        the way the figure goes, or ``"three_quarter"``.
    :param mode: ``agent.snapshot`` mode, such as CLAY or TOON.
    :param size: The cells' height in pixels; they are as wide as the figure needs.
    :param columns: Cells a row; default as many as fit in about 1560 pixels.
    :param follow: Keep the figure in the middle of its cell; default when it goes farther than its size.
    :param filepath: PNG path; default ``<bpy.app.tempdir>/agent_film_<n>.png``.
    :return: :func:`measure`'s keys, and ``filepath``, ``width``, ``height``, ``frames`` (drawn) and ``view``.
    """
    global _count
    tall = whole(size, "size", low=64, high=1024)
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}{suggest(mode, MODES)}; modes: {', '.join(MODES)}")
    if view is not None:
        _ = view_vectors(view)
    if columns is not None:
        columns = whole(columns, "columns", low=1, high=_MOST_SHOWN)
    if follow is not None and not isinstance(follow, bool):  # pyright: ignore[reportUnnecessaryIsInstance] (callers send any JSON)
        raise TypeError(f"follow must be True, False or None, not {shown(follow)}")
    cast_ = _cast_of(objects)
    played = _action_of(cast_, action)
    scene = bpy.context.scene
    was, part = scene.frame_current, scene.frame_subframe
    with _playing(cast_, played, action is not None):
        first, last, _cut = _range_of(cast_, played, frame_range)
        drawn = _shown(frames, first, last)
        report = _measured(cast_, played, frame_range, feet, ground, loop)
        middle = report.track.middle()[:, :2]
        if follow is None:
            follow = float(np.linalg.norm(middle.max(axis=0) - middle.min(axis=0))) > report.track.size
        try:
            camera = _camera(cast_, report, drawn, view or _facing(report), tall, follow)
            step = _nice(report.track.size / 3.0)
            cells: list[Picture] = []
            for at, frame in enumerate(drawn):
                scene.frame_set(frame)
                cells.append(_cell(cast_, report, camera, at, frame, mode, step))
        finally:
            scene.frame_set(was, subframe=part)
    per_row = min(len(cells), columns or max(1, (_WIDE - 4) // (camera.width + 4)))
    if columns is None and per_row < len(cells) and len(cells) % per_row:  # rows of even length
        rows = math.ceil(len(cells) / per_row)
        per_row = math.ceil(len(cells) / rows)
    sheet = _image_grid(cells, columns=per_row, origin="TOP", pad=4, background=_PAPER)
    if sheet.shape[1] < 720:  # room for the words under it
        spare = np.empty((sheet.shape[0], 720 - sheet.shape[1], 4), dtype=np.float32)
        spare[...] = _PAPER
        sheet = np.concatenate((sheet, spare), axis=1)
    text = 14
    heading = np.empty((26, sheet.shape[1], 4), dtype=np.float32)
    heading[...] = _PAPER
    title = (f"{cast_.name}{'' if played is None else f' - {played.name}'}: frames {first} to {report.answer['range'][1]} at "
             f"{report.track.fps:g} fps, a floor line every {_long(step)}")
    parts = [_image_text(heading, title, (8, 4), origin="TOP", size_px=text, color=_SOFT), sheet]
    below = _timeline(report, drawn, sheet.shape[1], text)
    if below is not None:
        parts.append(below)
    picture = np.concatenate(parts)
    if filepath is None:
        _count += 1
        filepath = os.path.join(bpy.app.tempdir or "/tmp", f"agent_film_{_count}.png")
    written = _image_write(filepath, picture, origin="TOP")
    return {**report.answer, "filepath": str(written), "width": int(picture.shape[1]), "height": int(picture.shape[0]),
            "frames": drawn, "view": camera.view}

