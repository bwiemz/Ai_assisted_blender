# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
Cutscenes: camera shots framed on a subject's head by shot size (``FRAMINGS``), with a move
(``MOVES``: a dolly, an orbit, a crane or a handheld shake); a timeline of shots, the scene's camera
switching at each one's start; dialogue keyed on heads (lip sync, blinks, and eyes on whoever
listens); and their export: an OpenTimelineIO timeline, and for an engine the shots' cameras with
a sequence file (``AGENT_SEQUENCE``), from which Unreal's script builds a Level Sequence with its
cameras, camera cuts and the characters' animations.
"""

from __future__ import annotations

import json
import math
import shutil
import tempfile
from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from fractions import Fraction
from itertools import pairwise
from pathlib import Path
from typing import Any, cast

import bpy
import numpy as np
from mathutils import Euler, Matrix, Vector

from ._numbers import finite, number, shown, whole
from ._result import returns
from ._staged import move_in
from .checkpoint import RolledBack, transaction
from .export import engines
from .export._unreal import sequence_script
from .lipsync import key, phonemes, track_from_alignment
from .mocap import _pose
from .motion._body import check_name, scene_fps

__all__ = ("FRAMINGS", "LENSES", "MOVES", "dialogue", "export_otio", "export_sequence", "sequence", "shot")

#: Shot sizes: the share of the frame's height the subject's head fills.
FRAMINGS: dict[str, float] = {"ECU": 0.9, "CU": 0.6, "MCU": 0.38, "MS": 0.25, "FS": 0.12, "WS": 0.05}
#: Each shot size's lens (focal length, mm) when ``shot`` is given none: longer the closer.
LENSES: dict[str, float] = {"ECU": 100.0, "CU": 85.0, "MCU": 50.0, "MS": 35.0, "FS": 28.0, "WS": 24.0}
#: Camera moves over a shot (``shot``).
MOVES = ("STATIC", "DOLLY", "ORBIT", "CRANE", "HANDHELD")

_RECORD = "agent_shot"
_FORMAT = "AGENT_SEQUENCE"
_LAST_FRAME = 1048574  # Blender's last frame (and minus it, its first)
_DOLLY = 0.1  # a dolly ends this share of the way in
_ORBIT = 20.0  # degrees an orbit turns about the head
_CRANE = 0.5  # metres a crane rises
_SHAKE_TURN = 0.5  # degrees a handheld camera turns, at most, about each of its axes
_SHAKE_MOVE = 0.005  # metres it moves, at most, along each world axis
_LOOK = (35.0, 25.0)  # degrees an eye turns at look_x, look_y = ±1: side to side, up and down
_BLINK = ("eyeBlinkLeft", "eyeBlinkRight")
_BLINK_JITTER = 0.75  # seconds a blink comes early or late
_BLINK_CLOSE, _BLINK_OPEN = 0.07, 0.12  # seconds to shut and to open again
_LINE_KEYS = frozenset({"head", "text", "alignment", "start", "listener"})
_CONSTANT, _LINEAR = 0, 1  # Keyframe.interpolation's values


def _object(value: object, arg: str) -> bpy.types.Object:
    if not isinstance(value, bpy.types.Object):
        raise TypeError(f"{arg} must be an object, not {shown(value)}")
    return value


def _frame(value: object, arg: str) -> int:
    return whole(value, arg, low=-_LAST_FRAME, high=_LAST_FRAME)


@contextmanager
def _frame_kept() -> Generator[bpy.types.Scene]:
    """The scene, its frame put back afterwards."""
    scene = bpy.context.scene
    was, subframe = scene.frame_current, scene.frame_subframe
    try:
        yield scene
    finally:
        if (scene.frame_current, scene.frame_subframe) != (was, subframe):
            scene.frame_set(was, subframe=subframe)


def _sensor(camera: bpy.types.Camera) -> tuple[float, float]:
    """The width and height (mm) of the sensor area the scene's render frame shows."""
    render = bpy.context.scene.render
    aspect = (render.resolution_x * render.pixel_aspect_x) / (render.resolution_y * render.pixel_aspect_y)
    fit = camera.sensor_fit
    if fit == 'AUTO':  # the sensor width spans the frame's longer side
        size = camera.sensor_width
        return (size, size / aspect) if aspect >= 1.0 else (size * aspect, size)
    if fit == 'HORIZONTAL':
        return camera.sensor_width, camera.sensor_width / aspect
    return camera.sensor_height * aspect, camera.sensor_height


def _top(obj: bpy.types.Object) -> tuple[Vector, float]:
    """The centre and height of the top seventh of ``obj``'s world bounds, as evaluated."""
    evaluated = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    corners = np.array([(evaluated.matrix_world @ Vector(c)).to_tuple() for c in evaluated.bound_box])
    low, high = corners.min(axis=0), corners.max(axis=0)
    height = float(high[2] - low[2]) / 7.0
    return Vector((float(low[0] + high[0]) / 2.0, float(low[1] + high[1]) / 2.0, float(high[2]) - height / 2.0)), height


def _head(subject: bpy.types.Object, bone: str | None) -> tuple[Vector, float]:
    """The subject's head as the scene shows it now: its centre and height."""
    if bone is None:
        return _top(subject)
    pose = subject.pose
    assert pose is not None
    posed = pose.bones[bone]
    head, tail = subject.matrix_world @ posed.head, subject.matrix_world @ posed.tail
    return (head + tail) / 2.0, (tail - head).length


def _front(subject: bpy.types.Object) -> Vector:
    """Where the subject faces (its -Y), level; -Y when it faces straight up or down."""
    ahead = subject.matrix_world.to_3x3() @ Vector((0.0, -1.0, 0.0))
    ahead.z = 0.0
    return ahead.normalized() if ahead.length > 1e-6 else Vector((0.0, -1.0, 0.0))


def _aim(location: Vector, centre: Vector) -> Matrix:
    """A camera at ``location`` looking at ``centre``, upright."""
    turn = (centre - location).to_track_quat('-Z', 'Y').to_matrix().to_4x4()
    return Matrix.Translation(location.to_tuple()) @ turn


def _around(centre: Vector, front: Vector, distance: float, yaw: float, pitch: float) -> Vector:
    level = Matrix.Rotation(math.radians(yaw), 3, 'Z') @ front
    up = math.radians(pitch)
    return centre + (level * math.cos(up) + Vector((0.0, 0.0, 1.0)) * math.sin(up)) * distance


def _shake(rng: np.random.Generator, count: int, frames: np.ndarray, fps: float) -> np.ndarray:
    """``count`` smooth noises over ``frames`` (seconds from the first), each within ±1: three
    sines a channel, of random rates (0.3 to 2.2 Hz) and phases, weighted 0.6, 0.3 and 0.1."""
    seconds = (frames - frames[0]) / fps
    out = np.zeros((count, len(frames)))
    for k in range(count):
        rates = rng.uniform((0.3, 0.7, 1.3), (0.6, 1.2, 2.2))
        phases = rng.uniform(0.0, 2.0 * math.pi, 3)
        for weight, rate, phase in zip((0.6, 0.3, 0.1), rates, phases, strict=True):
            out[k] += weight * np.sin(2.0 * math.pi * rate * seconds + phase)
    return out


def _check_angle(angle: object) -> tuple[float, float]:
    if isinstance(angle, (str, bytes)) or not isinstance(angle, Sequence) or len(angle) != 2:
        raise ValueError(f"angle must be (yaw, pitch) in degrees, not {shown(angle)}")
    yaw, pitch = angle
    return number(yaw, "angle[0]", low=-180.0, high=180.0), number(pitch, "angle[1]", low=-85.0, high=85.0)


def _key(camera: bpy.types.Object, frames: np.ndarray, placements: Sequence[Matrix]) -> None:
    """Key ``camera``'s location and rotation on each of ``frames`` (LINEAR), in an action of its own."""
    action = bpy.data.actions.new(f"{camera.name}Action")
    slot = action.slots.new(id_type='OBJECT', name=camera.name)
    data = camera.animation_data_create()
    assert data is not None
    data.action = action
    data.action_slot = slot
    bag = _pose.channelbag(action, slot, create=True)
    locations = np.array([m.translation.to_tuple() for m in placements])
    eulers: list[Euler] = []
    for matrix in placements:
        eulers.append(matrix.to_euler('XYZ', eulers[-1]) if eulers else matrix.to_euler('XYZ'))
    rotations = np.array([(e.x, e.y, e.z) for e in eulers])
    for path, values in (("location", locations), ("rotation_euler", rotations)):
        for index in range(3):
            curve = bag.fcurves.new(path, index=index)
            curve.keyframe_points.add(len(frames))
            curve.keyframe_points.foreach_set("co", np.column_stack((frames, values[:, index])).ravel().tolist())
            curve.keyframe_points.foreach_set("interpolation", [_LINEAR] * len(frames))
            curve.update()


def shot(subject: bpy.types.Object, *, bone: str | None = None, framing: str = "MCU",
         angle: Sequence[float] = (20.0, 5.0), move: str = "STATIC", start: int = 1, end: int = 48,
         lens: float | None = None, seed: int = 0, name: str | None = None) -> bpy.types.Object:
    """
    A camera framing ``subject``'s head as ``framing`` says: the head fills ``FRAMINGS[framing]``
    of the frame's height (the scene's render size and the camera's sensor fit), centred, seen from
    ``angle`` off the subject's front, from frame ``start`` to ``end``.

    The head is ``bone`` of an armature (its length, centred between its head and tail), else the
    top seventh of the subject's bounds, as the scene shows them on ``start``. The subject's front
    is its -Y, level. Moves, eased in and out over the shot (keyed every frame, LINEAR):

    * ``STATIC``: no animation.
    * ``DOLLY``: in by a tenth of the distance.
    * ``ORBIT``: 20 degrees about the head, the way positive yaw turns.
    * ``CRANE``: up 0.5 m, still looking at the head.
    * ``HANDHELD``: shaking by smooth noise (``seed``): at most 5 mm along each world axis and
      0.5 degrees about each of the camera's axes.

    The camera is linked to the scene's collection, named the Blender way (``Column_MCU.001`` for
    another shot of one name), and records its shot as JSON in ``camera["agent_shot"]``.

    :param bone: A bone of ``subject`` (an armature) to frame.
    :param framing: A key of ``FRAMINGS``: ``ECU``, ``CU``, ``MCU``, ``MS``, ``FS`` or ``WS``.
    :param angle: Yaw (-180 to 180, positive toward the subject's left) and pitch (-85 to 85,
        positive above), in degrees from the subject's front.
    :param move: One of ``MOVES``.
    :param start: The shot's first frame.
    :param end: Its last frame (``start`` or later; at most ``agent.mocap._pose``'s
        ``MAX_FRAMES`` frames in all).
    :param lens: Focal length in mm (1 to 5000); default ``LENSES[framing]``.
    :param seed: The handheld shake's.
    :param name: The camera's name; default ``<subject>_<framing>``.
    :return: The camera object.
    :raises TypeError: For a subject that is not an object, or an argument of the wrong type.
    :raises ValueError: For an unknown framing or move, a bone the subject lacks (or a bone of a
        subject that is not an armature), an angle that is not two numbers in range, an end before
        the start, a lens out of range, a subject with no height, or an empty name. Nothing is
        made then.
    """
    target = _object(subject, "subject")
    if bone is not None:
        if not isinstance(cast(object, bone), str):
            raise TypeError(f"bone must be a bone's name, not {shown(bone)}")
        if target.type != 'ARMATURE' or target.pose is None or bone not in target.pose.bones:
            raise ValueError(f"bone: {target.name!r} has no bone {bone!r}"
                             + ("" if target.type == 'ARMATURE' else " (it is not an armature)"))
    if not isinstance(cast(object, framing), str) or framing not in FRAMINGS:
        raise ValueError(f"framing must be one of {', '.join(FRAMINGS)}, not {shown(framing)}")
    if not isinstance(cast(object, move), str) or move not in MOVES:
        raise ValueError(f"move must be one of {', '.join(MOVES)}, not {shown(move)}")
    yaw, pitch = _check_angle(angle)
    first, last = _frame(start, "start"), _frame(end, "end")
    if last < first:
        raise ValueError(f"end ({last}) must not be before start ({first})")
    if last - first + 1 > _pose.MAX_FRAMES:
        raise ValueError(f"end: a shot is at most {_pose.MAX_FRAMES} frames, not {last - first + 1}")
    focal = LENSES[framing] if lens is None else number(lens, "lens", low=1.0, high=5000.0)
    shake = whole(seed, "seed", low=0)
    label = check_name(name, f"{target.name}_{framing}")
    with _frame_kept() as scene:
        scene.frame_set(first)
        centre, height = _head(target, bone)
        front = _front(target)
    if height <= 1e-9:
        raise ValueError(f"subject: {target.name!r} has no height to frame")

    data = bpy.data.cameras.new(label)
    camera: bpy.types.Object | None = None
    try:
        data.lens = focal
        data.clip_start = 0.05
        _, sensor_height = _sensor(data)
        distance = height * focal / (FRAMINGS[framing] * sensor_height)
        data.clip_end = max(100.0, 10.0 * distance)
        camera = bpy.data.objects.new(label, data)
        bpy.context.scene.collection.objects.link(camera)
        home = _aim(_around(centre, front, distance, yaw, pitch), centre)
        camera.matrix_world = home
        if move != "STATIC":
            frames = np.arange(first, last + 1, dtype=np.float64)
            span = max(last - first, 1)
            eased = [3.0 * u * u - 2.0 * u * u * u for u in ((frames - first) / span).tolist()]
            if move == "DOLLY":
                placements = [_aim(_around(centre, front, distance * (1.0 - _DOLLY * u), yaw, pitch), centre)
                              for u in eased]
            elif move == "ORBIT":
                placements = [_aim(_around(centre, front, distance, yaw + _ORBIT * u, pitch), centre) for u in eased]
            elif move == "CRANE":
                placements = [_aim(home.translation + Vector((0.0, 0.0, _CRANE * u)), centre) for u in eased]
            else:  # HANDHELD
                noise = _shake(np.random.default_rng(shake), 6, frames, scene_fps())
                placements = [Matrix.Translation((home.translation + Vector((_SHAKE_MOVE * noise[:3, k]).tolist())).to_tuple())
                              @ home.to_quaternion().to_matrix().to_4x4()
                              @ Euler(np.radians(_SHAKE_TURN * noise[3:, k]).tolist(), 'XYZ').to_matrix().to_4x4()
                              for k in range(len(frames))]
            _key(camera, frames, placements)
        camera[_RECORD] = json.dumps({"subject": target.name, "bone": bone, "framing": framing, "angle": [yaw, pitch],
                                      "move": move, "start": first, "end": last, "lens": focal, "seed": shake})
    except BaseException:
        if camera is not None:
            action = camera.animation_data.action if camera.animation_data is not None else None
            bpy.data.objects.remove(camera)
            if action is not None:
                bpy.data.actions.remove(action)
        bpy.data.cameras.remove(data)
        raise
    return camera


# ---------------------------------------------------------------------------------------------
# The timeline


@dataclass(frozen=True)
class _Shot:
    index: int
    camera: str
    start: int
    end: int
    record: Mapping[str, Any]


def _record(camera: object, index: int) -> _Shot:
    arg = f"shots[{index}]"
    obj = _object(camera, arg)
    raw = obj.get(_RECORD)
    try:
        record = cast(object, json.loads(str(raw))) if obj.type == 'CAMERA' and raw is not None else None
    except ValueError:
        record = None
    fields = cast(dict[str, Any], record) if isinstance(record, dict) else None
    if fields is None:  # a camera without the record, or another object: not a shot (a wrong value)
        raise ValueError(f"{arg}: {obj.name!r} is not a shot (agent.cinematic.shot makes them)")
    first, last = _frame(fields.get("start"), f"{arg}'s start"), _frame(fields.get("end"), f"{arg}'s end")
    return _Shot(index, obj.name, first, last, fields)


def _laid_out(shots: Sequence[_Shot]) -> list[_Shot]:
    """``shots`` in time order, refusing two that overlap."""
    ordered = sorted(shots, key=lambda s: (s.start, s.index))
    for before, after in pairwise(ordered):
        if after.start <= before.end:
            raise ValueError(f"shots[{after.index}]: {after.camera!r} (frames {after.start} to {after.end}) overlaps "
                             f"shots[{before.index}] {before.camera!r} (frames {before.start} to {before.end})")
    return ordered


@returns("name", "fps", "frames", "shots", nested={"shots": ("camera", "start", "end", "subject", "framing", "move")})
def sequence(shots: Sequence[bpy.types.Object], *, name: str = "Sequence") -> dict[str, Any]:
    """
    A timeline of ``shots`` (cameras ``shot`` made), in the order of their frames: a timeline
    marker on each one's first frame, bound to its camera, so the scene's camera switches there.
    Markers bound to other cameras are removed (they would switch to those); other markers stay.
    The scene's frame range becomes the first shot's start to the last one's end, and its camera
    the first shot's.

    :param shots: Cameras ``shot`` made, in any order; none may overlap another in time (a gap
        between two holds the earlier one's camera).
    :param name: The sequence's name, for ``export_otio`` and ``export_sequence``.
    :return: ``name``, ``fps`` (the scene's), ``frames`` (first and last) and ``shots``: each
        one's ``camera``, ``start``, ``end``, ``subject``, ``framing`` and ``move``, in time order.
    :raises TypeError: For a shot that is not an object.
    :raises ValueError: For no shots, an object ``shot`` did not make, two shots that overlap
        (naming both), or an empty name. The scene is not changed then.
    """
    supplied = cast(object, shots)  # MCP callers send any JSON type
    given = list(supplied) if isinstance(supplied, Sequence) and not isinstance(supplied, (str, bytes)) else None
    if not given:
        raise ValueError(f"shots must hold a shot or more (cameras agent.cinematic.shot made), not {shown(shots)}")
    found = [_record(camera, k) for k, camera in enumerate(given)]
    ordered = _laid_out(found)
    label = check_name(name, "Sequence")
    scene = bpy.context.scene
    markers = scene.timeline_markers
    for marker in [m for m in markers if m.camera is not None]:
        markers.remove(marker)
    cameras = {s.camera: bpy.data.objects[s.camera] for s in ordered}
    for item in ordered:
        marker = markers.new(item.camera, frame=item.start)
        marker.camera = cameras[item.camera]
    scene.camera = cameras[ordered[0].camera]
    scene.frame_start, scene.frame_end = ordered[0].start, max(s.end for s in ordered)
    return {"name": label, "fps": scene_fps(), "frames": [ordered[0].start, max(s.end for s in ordered)],
            "shots": [{"camera": s.camera, "start": s.start, "end": s.end, "subject": s.record.get("subject"),
                       "framing": s.record.get("framing"), "move": s.record.get("move")} for s in ordered]}


def _checked_sequence(value: object) -> tuple[str, float, list[_Shot]]:
    """A ``sequence`` result's name, frame rate and shots (in time order)."""
    if not isinstance(value, Mapping):
        raise TypeError(f"sequence must be a dict (agent.cinematic.sequence makes it), not {shown(value)}")
    data = cast(Mapping[str, Any], value)
    label = data.get("name")
    if not isinstance(label, str) or not label.strip():
        raise ValueError(f"sequence: its name must be a non-empty string, not {shown(label)}")
    fps = number(data.get("fps"), "sequence's fps", low=0.0, high=1000.0, above=True)
    items = data.get("shots")
    if isinstance(items, (str, bytes)) or not isinstance(items, Sequence) or not items:
        raise ValueError("sequence: its shots must be a list of one or more")
    most = _pose.MAX_FRAMES
    if len(items) > most:
        raise ValueError(f"sequence: at most {most} shots, not {len(items)}")
    shots: list[_Shot] = []
    for k, item in enumerate(items):
        if not isinstance(item, Mapping):
            raise TypeError(f"sequence's shots[{k}] must be a dict, not {shown(item)}")
        entry = cast(Mapping[str, Any], item)
        camera = entry.get("camera")
        if not isinstance(camera, str) or not camera:
            raise ValueError(f"sequence's shots[{k}]: its camera must be a name, not {shown(camera)}")
        first, last = _frame(entry.get("start"), f"sequence's shots[{k}].start"), _frame(entry.get("end"),
                                                                                        f"sequence's shots[{k}].end")
        if last < first:
            raise ValueError(f"sequence's shots[{k}]: it ends ({last}) before it starts ({first})")
        if last - first + 1 > most:
            raise ValueError(f"sequence's shots[{k}]: {last - first + 1} frames ({first} to {last}), at most {most}")
        shots.append(_Shot(k, camera, first, last, entry))
    total = sum(s.end - s.start + 1 for s in shots)
    if total > most:
        raise ValueError(f"sequence's shots: {total} frames in all, at most {most}")
    return label, fps, _laid_out(shots)


def export_otio(sequence: Mapping[str, Any], filepath: str | Path) -> str:
    """
    Write ``sequence`` (``sequence``'s result) as an OpenTimelineIO timeline (``.otio``) for an
    editing tool: one video track named "Shots", a clip per shot named after its camera, its
    source range the shot's frames at the sequence's frame rate (metadata ``agent``: camera, start
    and end), with a gap wherever no shot plays; the timeline's global start time is the first
    shot's start.

    :param filepath: Where to write it: a ``.otio`` file in a folder that exists.
    :return: ``filepath``, as a string.
    :raises TypeError: For a sequence or filepath of the wrong type.
    :raises ValueError: For a sequence that is not ``sequence``'s (naming what is wrong), or a
        filepath that is not a ``.otio`` file in a folder that exists.
    """
    import opentimelineio as otio  # pyright: ignore[reportMissingImports] (bundled with Blender's Python)

    label, fps, shots = _checked_sequence(sequence)
    if not isinstance(cast(object, filepath), (str, Path)):
        raise TypeError(f"filepath must be a path, not {shown(filepath)}")
    path = Path(filepath)
    if path.suffix.lower() != ".otio":
        raise ValueError(f"filepath must name a .otio file, not {str(path)!r}")
    if not path.parent.is_dir():
        raise ValueError(f"filepath: its folder {str(path.parent)!r} does not exist")
    schema, time = cast(Any, otio).schema, cast(Any, otio).opentime
    timeline = schema.Timeline(name=label)
    timeline.global_start_time = time.RationalTime(shots[0].start, fps)
    track = schema.Track(name="Shots", kind=schema.TrackKind.Video)
    cursor = shots[0].start
    for item in shots:
        if item.start > cursor:
            track.append(schema.Gap(source_range=time.TimeRange(time.RationalTime(0, fps),
                                                                time.RationalTime(item.start - cursor, fps))))
        clip = schema.Clip(name=item.camera, source_range=time.TimeRange(time.RationalTime(item.start, fps),
                                                                         time.RationalTime(item.end - item.start + 1, fps)))
        clip.metadata["agent"] = {"camera": item.camera, "start": item.start, "end": item.end}
        track.append(clip)
        cursor = item.end + 1
    timeline.tracks.append(track)
    cast(Any, otio).adapters.write_to_file(timeline, str(path))
    return str(path)


# ---------------------------------------------------------------------------------------------
# Dialogue


@dataclass(frozen=True)
class _Line:
    index: int
    head: bpy.types.Object
    start: int
    end: int
    track: list[dict[str, Any]]
    listener: bpy.types.Object | None


def _words(text: object, arg: str) -> list[dict[str, Any]]:
    """Timed words for ``text`` spoken at an even pace: 0.09 s a phoneme (at least 0.18 s a word),
    0.08 s between words."""
    if not isinstance(text, str):
        raise TypeError(f"{arg} must be a string, not {shown(text)}")
    timed: list[dict[str, Any]] = []
    cursor = 0.0
    for word in text.split():
        sounds = sum(len(p) for p in phonemes(word))
        if not sounds:
            continue
        length = max(0.18, 0.09 * sounds)
        timed.append({"word": word, "start": cursor, "end": cursor + length})
        cursor += length + 0.08
    if not timed:
        raise ValueError(f"{arg} says nothing: {text!r}")
    return timed


def _line(item: object, k: int, fps: float) -> _Line:
    where = f"lines[{k}]"
    if not isinstance(item, Mapping):
        raise TypeError(f"{where} must be a dict (head, start and text or alignment), not {shown(item)}")
    line = cast(Mapping[str, Any], item)
    unknown = sorted(str(key) for key in line if key not in _LINE_KEYS)
    if unknown:
        raise ValueError(f"{where}: unknown keys {', '.join(unknown)} (known: {', '.join(sorted(_LINE_KEYS))})")
    head = line.get("head")
    if not isinstance(head, bpy.types.Object) or head.type != 'MESH':
        raise TypeError(f"{where}.head must be a mesh object, not {shown(head)}")
    start = _frame(line.get("start"), f"{where}.start")
    if ("text" in line) == ("alignment" in line):
        raise ValueError(f"{where} must have a text or an alignment, one of them")
    listener = line.get("listener")
    if listener is not None and not isinstance(listener, bpy.types.Object):
        raise TypeError(f"{where}.listener must be an object, not {shown(listener)}")
    try:
        alignment = _words(line["text"], f"{where}.text") if "text" in line else line["alignment"]
        track = track_from_alignment(alignment)
    except (TypeError, ValueError) as ex:
        raise type(ex)(f"{where}: {ex}") from ex
    seconds = float(track[-1]["end"]) if track else 0.0
    if seconds <= 0.0:
        raise ValueError(f"{where} says nothing")
    if not finite(seconds) or seconds * fps >= _pose.MAX_FRAMES or start + seconds * fps > _LAST_FRAME:
        raise ValueError(f"{where} lasts {seconds:g} s from frame {start}: at most {_pose.MAX_FRAMES} frames, "
                         f"ending by frame {_LAST_FRAME}")
    return _Line(k, head, start, start + round(seconds * fps), track, listener)


def _shape_names(head: bpy.types.Object) -> set[str]:
    mesh = head.data
    keys = mesh.shape_keys if isinstance(mesh, bpy.types.Mesh) else None
    return set() if keys is None else {k.name for k in keys.key_blocks}


def _eyes_of(head: bpy.types.Object) -> list[bpy.types.Object]:
    """The eyes ``agent.eyes.build`` made for ``head``: parented to it, or to a bone of its armature."""
    rigs = {m.object for m in head.modifiers if isinstance(m, bpy.types.ArmatureModifier) and m.object is not None}
    return sorted((o for o in bpy.data.objects if "agent_eye" in o and o.parent is not None
                   and (o.parent == head or o.parent in rigs)), key=lambda o: o.name)


def _eye_frame(eye: bpy.types.Object) -> tuple[Vector, Vector, Vector, Vector]:
    """An eye's centre and the head's left (+X), up (+Z) and front (-Y), in the world: the eye is
    made in its head's object space (``agent.eyes.build``), and an iris drawn in the middle looks
    to the head's front (each eye's own surface turns out with the face)."""
    record = cast(Any, eye["agent_eye"]).to_dict()
    turn = eye.matrix_world.to_3x3()
    left, up, front = ((turn @ Vector(axis)).normalized() for axis in ((1.0, 0.0, 0.0), (0.0, 0.0, 1.0),
                                                                        (0.0, -1.0, 0.0)))
    return eye.matrix_world @ Vector(record["centre"]), left, up, front


def _gaze_point(obj: bpy.types.Object) -> Vector:
    """Where to look at ``obj``: between its eyes, else the top seventh of its bounds."""
    found = _eyes_of(obj)
    if found:
        return sum((_eye_frame(e)[0] for e in found), Vector()) / len(found)
    return _top(obj)[0]


def _look(eye: bpy.types.Object, point: Vector) -> tuple[float, float]:
    """``look_x`` and ``look_y`` turning ``eye`` toward ``point`` (±1 at ``_LOOK`` degrees)."""
    centre, u, v, out = _eye_frame(eye)
    way = point - centre
    x, y, z = way.dot(u), way.dot(v), way.dot(out)
    side = math.degrees(math.atan2(x, z))
    rise = math.degrees(math.atan2(y, math.hypot(x, z)))
    return max(-1.0, min(1.0, side / _LOOK[0])), max(-1.0, min(1.0, rise / _LOOK[1]))


def _key_look(eye: bpy.types.Object, frame: int, values: tuple[float, float]) -> None:
    for prop, value in zip(("look_x", "look_y"), values, strict=True):
        eye[prop] = value
        _ = eye.keyframe_insert(f'["{prop}"]', frame=frame)
    data = eye.animation_data
    assert data is not None and data.action is not None and data.action_slot is not None
    bag = _pose.channelbag(data.action, data.action_slot)
    for prop in ("look_x", "look_y"):
        curve = bag.fcurves.find(f'["{prop}"]')
        for point in curve.keyframe_points:
            if abs(point.co[0] - frame) < 0.5:  # this key only: the eye's other keys stay as they are
                point.interpolation = 'CONSTANT'  # the eyes jump from one to the other


def _key_blinks(head: bpy.types.Object, times: Sequence[float], first: int, last: int) -> int:
    """Blink keys on ``head``'s eyeBlink shapes at ``times`` (frames), in its shape keys' action,
    in place of its keys from ``first`` to the end of a blink on ``last`` (its others stay)."""
    if not times:
        return 0
    mesh = head.data
    assert isinstance(mesh, bpy.types.Mesh) and mesh.shape_keys is not None
    keys = mesh.shape_keys
    data = keys.animation_data or keys.animation_data_create()
    assert data is not None
    if data.action is None:
        data.action = bpy.data.actions.new(f"{keys.name}Dialogue")
    action = data.action
    if data.action_slot is None:
        data.action_slot = action.slots.new(id_type='KEY', name=keys.name)
    slot = data.action_slot
    assert slot is not None
    bag = _pose.channelbag(action, slot, create=True)
    fps = scene_fps()
    high = last + _BLINK_OPEN * fps
    for shape in _BLINK:
        path = f'key_blocks["{shape}"].value'
        curve = bag.fcurves.find(path) or bag.fcurves.new(path)
        points = curve.keyframe_points
        for index in reversed([i for i, p in enumerate(points) if first <= p.co[0] <= high]):
            points.remove(points[index], fast=True)  # from the last, so the indices before stay
        for peak in times:
            for frame, value in ((peak - _BLINK_CLOSE * fps, 0.0), (peak, 1.0), (peak + _BLINK_OPEN * fps, 0.0)):
                _ = curve.keyframe_points.insert(frame, value, options={'FAST'})
        curve.update()
    return len(times)


@returns("frames", "heads", nested={"heads": ("head", "lines", "spans", "frames", "shapes", "blinks", "looks")})
def dialogue(lines: Sequence[Mapping[str, Any]], *, blink_every: float = 3.5, seed: int = 0,
             shapes: str = "ARKIT") -> dict[str, Any]:
    """
    Key a dialogue: each head's lines lip-synced (``agent.lipsync``), its eyes blinking, and the
    eyes of whoever speaks and whoever listens on each other.

    * **Lines:** ``{"head": mesh, "start": frame, "text": str}`` or ``{..., "alignment": ...}``
      (``lipsync.track_from_alignment``'s: ElevenLabs' character alignment or ``[{"word",
      "start", "end"}]``, seconds from ``start``), with an optional ``"listener"`` (an object).
      Text is timed at an even pace (0.09 s a phoneme, at least 0.18 s a word, 0.08 s between
      words). A head's lines are keyed together (``lipsync.key``, one new action on its shape
      keys, with ``shapes``' mapping); they must not overlap.
    * **Blinks:** ``eyeBlinkLeft`` and ``eyeBlinkRight`` shut and open (0.07 s and 0.12 s) every
      ``blink_every`` seconds, a random 0.75 s early or late (``seed``), from the dialogue's
      first frame to its last, on every speaking head and on each listener that has the shapes,
      in its shape keys' action.
    * **Eyes:** from each line's first frame, the speaker's eyes (``agent.eyes.build``'s) look at
      the listener's, and the listener's at the speaker's (``look_x`` and ``look_y``, ±1 at 35
      degrees across and 25 up or down from the head's front, its -Y, keyed CONSTANT). The listener is the line's, else the other
      head when two heads speak; a line with neither moves no eyes.

    :param blink_every: Seconds between blinks, on average (1 to 60).
    :param seed: The blinks' timing.
    :param shapes: ``lipsync.key``'s: ``"ARKIT"`` or ``"ANIME"`` mouths.
    :return: ``frames`` (the dialogue's first and last) and ``heads``: each one's ``head``,
        ``lines``, ``spans`` (each line's first and last frame), ``frames`` (keyed, from
        ``lipsync.key``; empty for a listener), ``shapes`` (the mouth shapes keyed), ``blinks`` and
        ``looks`` (eye keys).
    :raises TypeError: For lines, a line or a value in it of the wrong type (naming the line).
    :raises ValueError: For no lines, a line with both or neither of text and alignment, unknown
        keys, nothing said, two lines of one head that overlap, a speaking head without the blink
        shapes or the mouth shapes, or a blink_every out of range. Nothing is keyed then.
    """
    if isinstance(lines, (str, bytes)) or not isinstance(cast(object, lines), Sequence) or not lines:
        raise ValueError(f"lines must hold a line or more, not {shown(lines)}")
    every = number(blink_every, "blink_every", low=1.0, high=60.0)
    chance = whole(seed, "seed", low=0)
    fps = scene_fps()
    parsed = [_line(item, k, fps) for k, item in enumerate(lines)]
    by_head: dict[bpy.types.Object, list[_Line]] = {}
    for line in parsed:
        by_head.setdefault(line.head, []).append(line)
    for head, own in by_head.items():
        own.sort(key=lambda line: line.start)
        for before, after in pairwise(own):
            if after.start < before.end:
                raise ValueError(f"lines[{after.index}]: {head.name!r} starts on frame {after.start}, before its "
                                 f"lines[{before.index}] ends on frame {before.end}")
        missing = [s for s in _BLINK if s not in _shape_names(head)]
        if missing:
            raise ValueError(f"lines[{own[0].index}].head: {head.name!r} has no shape keys {', '.join(missing)} to "
                             "blink with (agent.rig.add_arkit_shapes makes them)")
    first, last = min(line.start for line in parsed), max(line.end for line in parsed)
    if last - first + 1 > _pose.MAX_FRAMES:
        raise ValueError(f"lines: the dialogue spans frames {first} to {last}, {last - first + 1} frames: at most "
                         f"{_pose.MAX_FRAMES}")
    speakers = list(by_head)
    listeners = [line.listener for line in parsed if line.listener is not None and line.listener not in by_head]
    blinking = speakers + [h for h in dict.fromkeys(listeners) if all(s in _shape_names(h) for s in _BLINK)]
    heads: list[dict[str, Any]] = []
    keyed: dict[bpy.types.Object, dict[str, Any]] = {}
    blinks: dict[bpy.types.Object, int] = {}
    looks: dict[bpy.types.Object, int] = {}
    try:
        with transaction(), _frame_kept() as scene:
            for head, own in by_head.items():
                track: list[dict[str, Any]] = []
                for line in own:
                    offset = (line.start - own[0].start) / fps
                    if track and offset > track[-1]["end"]:
                        track.append({"start": track[-1]["end"], "end": offset, "viseme": "REST", "phoneme": ""})
                    track += [{**entry, "start": float(entry["start"]) + offset, "end": float(entry["end"]) + offset}
                              for entry in line.track]
                keyed[head] = key(head, track, start_frame=own[0].start, fps=fps, shapes=shapes)
            for k, head in enumerate(blinking):
                rng = np.random.default_rng([chance, k])
                times: list[float] = []
                moment = float(rng.uniform(0.3, min(every, 2.0)))
                while first + moment * fps <= last:
                    times.append(first + moment * fps)
                    moment += every + float(rng.uniform(-_BLINK_JITTER, _BLINK_JITTER))
                blinks[head] = _key_blinks(head, times, first, last)
            for line in parsed:
                listener = line.listener or (next(h for h in speakers if h != line.head) if len(speakers) == 2 else None)
                if listener is None:
                    continue
                scene.frame_set(line.start)
                for looker, seen in ((line.head, listener), (listener, line.head)):
                    point = _gaze_point(seen)
                    for eye in _eyes_of(looker):
                        _key_look(eye, line.start, _look(eye, point))
                        looks[looker] = looks.get(looker, 0) + 2
    except RolledBack as rolled:
        raise rolled.original from None
    for head in dict.fromkeys(blinking + [h for h in looks if h not in blinking]):
        own = by_head.get(head, [])
        result = keyed.get(head)
        heads.append({"head": head.name, "lines": len(own), "spans": [[line.start, line.end] for line in own],
                      "frames": list(result["frames"]) if result else [], "shapes": list(result["shapes"]) if result else [],
                      "blinks": blinks.get(head, 0), "looks": looks.get(head, 0)})
    return {"frames": [first, last], "heads": heads}


# ---------------------------------------------------------------------------------------------
# Export


def _rate(fps: float) -> list[int]:
    """The scene's frame rate as a fraction (24/1, 30000/1001), as Unreal's FrameRate takes it."""
    render = bpy.context.scene.render
    rate = Fraction(render.fps) / Fraction(render.fps_base).limit_denominator(10000)
    if abs(float(rate) - fps) > 1e-6:
        rate = Fraction(fps).limit_denominator(10000)
    return [rate.numerator, rate.denominator]


def _axes(convert: np.ndarray, matrix: Matrix, ahead: Vector, up: Vector) -> list[float]:
    """``matrix``'s place and the directions ``ahead`` and ``up`` (its own axes) in the engine."""
    turn = matrix.to_3x3()
    values = [convert @ np.array(matrix.translation)]
    for axis in (ahead, up):
        way = convert @ np.array(turn @ axis)
        values.append(way / np.linalg.norm(way))
    return [float(v) for part in values for v in part]


def _actor(name: object, manifest: object, first: int, convert: np.ndarray, target: str) -> dict[str, Any]:
    """An ``actors`` entry: the armature, where its character was imported (its export for
    ``target``), and what it plays: its action, over the frames its manifest gives."""
    if not isinstance(name, str):
        raise TypeError(f"actors' keys must be armature names, not {shown(name)}")
    armature = cast('bpy.types.Object | None', bpy.data.objects.get(name))  # the stubs type get(name) as None
    if armature is None or armature.type != 'ARMATURE':
        raise ValueError(f"actors: {name!r} is not an armature in this file")
    if not isinstance(manifest, (str, Path)):
        raise TypeError(f"actors[{name!r}] must be a manifest's path, not {shown(manifest)}")
    try:
        data = cast(object, json.loads(Path(manifest).read_text(encoding="utf-8")))
    except (OSError, UnicodeDecodeError, ValueError) as ex:
        raise ValueError(f"actors[{name!r}]: {str(manifest)!r} is not an export manifest (export_asset's "
                         f"manifest_path): {ex}") from ex
    fields = cast(dict[str, Any], data) if isinstance(data, dict) else {}

    def entries(key: str) -> list[dict[str, Any]]:
        found = fields.get(key)
        items = cast(list[object], found) if isinstance(found, list) else []
        return [cast(dict[str, Any], item) for item in items if isinstance(item, dict)]

    mesh = next((f for f in entries("files") if f.get("role") == "mesh"), None)
    if fields.get("kind") != "skeletal" or mesh is None or not isinstance(fields.get("name"), str):
        raise ValueError(f"actors[{name!r}]: {str(manifest)!r} is not a skinned character's export manifest")
    if fields.get("target") != target:
        raise ValueError(f"actors[{name!r}]: {str(manifest)!r} is the {fields.get('target')} export of the "
                         f"character, and the sequence is for {target}: export the character for {target}")
    animations: list[dict[str, Any]] = []
    action = armature.animation_data.action if armature.animation_data is not None else None
    if action is not None:
        entry = next((a for a in entries("animations") if a.get("action") == action.name), None)
        if entry is None:
            raise ValueError(f"actors[{name!r}]: its action {action.name!r} is not among the manifest's animations: "
                             "export it with animations=[...]")
        start, end = entry.get("start"), entry.get("end")
        if not all(isinstance(f, int) and not isinstance(f, bool) for f in (start, end)):
            low, high = action.frame_range  # a manifest written before animations held their frames
            start, end = math.floor(low + 1e-6), math.ceil(high - 1e-6)
        animations.append({"action": action.name, "file": Path(str(entry["file"])).stem,
                           "start": start, "end": end})
    with _frame_kept() as scene:
        scene.frame_set(first)
        place = armature.matrix_world.copy()
    transform = _axes(convert, place, Vector((1.0, 0.0, 0.0)), Vector((0.0, 0.0, 1.0)))
    return {"name": name, "destination": "/Game/" + fields["name"], "mesh": Path(str(mesh["path"])).stem,
            "location": transform[:3], "forward": transform[3:6], "up": transform[6:], "animations": animations}


def _sequence_name(path: Path) -> str | None:
    """The name of the sequence whose file ``path`` is, or None (no such file, or not a sequence's)."""
    try:
        data = cast(object, json.loads(path.read_text(encoding="utf-8")))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    record = cast(dict[str, object], data)
    name = record.get("name")
    return name if record.get("format") == _FORMAT and isinstance(name, str) else None


@returns("path", "script", "files", "shots", "actors")
def export_sequence(sequence: Mapping[str, Any], out_dir: str | Path, *, target: str = "UE5",
                    actors: Mapping[str, str] | None = None) -> dict[str, Any]:
    """
    Export ``sequence`` (``sequence``'s result) for an engine, into ``out_dir``:

    * each shot's camera as its own file (``<camera>.fbx``, or ``.glb`` for Godot), animated over
      its shot as the engine's other exports are (``agent.export``'s axes and units);
    * ``<name>.sequence.json`` (``AGENT_SEQUENCE``): ``fps`` and ``rate`` (its fraction),
      ``frames``, and per shot its camera, frames, file, ``focal_length`` and ``sensor`` (width
      and height, mm, of the area the render frame shows) and ``keys``: ``[frame, x, y, z,
      forward (3), up (3)]`` in the engine's axes and units (``agent.export.to_engine``), every
      frame for a camera that moves (by its own keys, a parent, a constraint or a driver), once
      for one that stays put; and per actor (``actors``) where its
      character's assets are and what it plays;
    * for UE5, ``import_<name>_sequence.py``: run in Unreal Editor after the characters' own
      import scripts, it builds the Level Sequence ``/Game/Cinematics/LS_<name>`` (any character
      of the name but a letter, digit or ``_`` becomes ``_``, as in the file names): a spawnable
      CineCameraActor per shot (its focal length and filmback, keyed from ``keys``), a camera cut
      per shot (on through a gap to the next shot's, as Blender keeps the earlier camera), and per
      actor a spawnable SkeletalMeshActor with its skeletal mesh, placed, and a
      skeletal animation section per action.

    :param out_dir: The folder (made if missing); ``//`` starts it at the .blend file's folder.
    :param target: ``UE5``, ``UNITY`` or ``GODOT`` (any case).
    :param actors: Armature names to the export manifest for ``target`` of the character each one
        drives (``agent.export.export_asset``'s ``manifest_path``); the armature's action at
        export (it must be among the manifest's animations) plays over the frames its file
        holds (the manifest's ``start`` and ``end``).
    :return: ``path`` (the sequence file), ``script`` (Unreal's, or None), ``files`` (the
        cameras', names in ``out_dir``), and the counts of ``shots`` and ``actors``.
    :raises TypeError: For a sequence, out_dir or actors of the wrong type.
    :raises ValueError: For a sequence that is not ``sequence``'s or names a camera this file
        lacks, two cameras whose files would have one name, a shot longer than
        ``agent.mocap._pose.MAX_FRAMES`` frames or shots longer than that in all, an unknown
        target, an empty ``out_dir`` or one starting ``//`` in a file never saved, or an actor
        that is not an armature, has no readable skinned character's manifest for ``target``, or
        plays an action the manifest lacks, or for ``out_dir`` holding another
        sequence's file of this one's file name (two names that clean to one: "A B", "A_B").
        Nothing is written then, and a call
        that fails while writing leaves ``out_dir`` as it was (the files are written aside and
        moved in at the end).
    """
    label, fps, shots = _checked_sequence(sequence)
    if not isinstance(cast(object, target), str) or target.upper() not in engines.EXPORT_SETTINGS:
        raise ValueError(f"target must be one of {', '.join(engines.EXPORT_SETTINGS)}, not {shown(target)}")
    target = target.upper()
    if not isinstance(cast(object, out_dir), (str, Path)):
        raise TypeError(f"out_dir must be a folder's path, not {shown(out_dir)}")
    if not str(out_dir).strip():
        raise ValueError("out_dir must name a folder, not be empty (the working directory)")
    if str(out_dir).startswith("//") and not bpy.data.filepath:
        raise ValueError(f"out_dir {str(out_dir)!r} starts at the .blend file's folder, and this file was "
                         "never saved: save it, or give a full path")
    cameras: list[bpy.types.Object] = []
    for item in shots:
        camera = bpy.data.objects.get(item.camera)
        if camera is None or camera.type != 'CAMERA':
            raise ValueError(f"sequence's shots[{item.index}]: {item.camera!r} is not a camera in this file")
        cameras.append(camera)
    if actors is not None and not isinstance(cast(object, actors), Mapping):
        raise TypeError(f"actors must map armature names to manifest paths, not {shown(actors)}")
    extension = ".glb" if engines.EXPORT_SETTINGS[target]["format"] == "GLTF" else ".fbx"
    files: dict[str, _Shot] = {}
    for item in shots:
        file = f"{bpy.path.clean_name(item.camera)}{extension}"
        other = files.setdefault(file, item)
        if other is not item:
            raise ValueError(f"sequence's shots[{other.index}] {other.camera!r} and shots[{item.index}] {item.camera!r} "
                             f"would both be written to {file}: rename one camera")
    convert = engines.to_engine(target)
    first, last = shots[0].start, max(s.end for s in shots)
    cast_list = [_actor(name, manifest, first, convert, target) for name, manifest in (actors or {}).items()]
    folder = Path(bpy.path.abspath(str(out_dir)))
    stem = bpy.path.clean_name(label)
    sequence_file = folder / f"{stem}.sequence.json"
    other = _sequence_name(sequence_file)
    if other is not None and other != label:
        raise ValueError(f"name: sequence {label!r} would be written over sequence {other!r}'s files in {folder} "
                         f"({sequence_file.name}): rename one, or export it to another folder")
    entries: list[dict[str, Any]] = []
    folder.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{stem}_", dir=folder))  # moved in once all is written
    session = engines._Session()  # pyright: ignore[reportPrivateUsage] (the package's own exporter)
    try:
        for item, camera in zip(shots, cameras, strict=True):
            keys: list[list[float]] = []
            for frame in range(item.start, item.end + 1):
                session.scene.frame_set(frame)
                keys.append([frame, *_axes(convert, camera.matrix_world, Vector((0.0, 0.0, -1.0)), Vector((0.0, 1.0, 0.0)))])
            # Moved by its own keys, a parent, a constraint or a driver, a camera moves: it is still
            # only when every frame of its shot shows it in one place.
            moving = any(not np.allclose(key[1:], keys[0][1:], rtol=0.0, atol=1e-6) for key in keys[1:])
            if not moving:
                keys = keys[:1]
            camera_data = camera.data
            assert isinstance(camera_data, bpy.types.Camera)
            path = staging / f"{bpy.path.clean_name(camera.name)}{extension}"
            session.scene.frame_start, session.scene.frame_end = item.start, item.end
            engines._write(session, target, path, [camera], animate=moving)  # pyright: ignore[reportPrivateUsage]
            entries.append({"camera": camera.name, "start": item.start, "end": item.end, "file": path.name,
                            "focal_length": camera_data.lens, "sensor": list(_sensor(camera_data)), "keys": keys})
        data = {"format": _FORMAT, "version": 1, "name": label, "target": target, "fps": fps, "rate": _rate(fps),
                "frames": [first, last], "shots": entries, "actors": cast_list}
        _ = (staging / sequence_file.name).write_text(json.dumps(data, indent=1), encoding="utf-8")
        script: Path | None = None
        if target == "UE5":
            script = folder / f"import_{stem}_sequence.py"
            _ = (staging / script.name).write_text(sequence_script(label, sequence_file.name, str(folder)),
                                                   encoding="utf-8")
        # The shots' files, the script, then the sequence: all or nothing, a sequence never newer than its files.
        move_in(staging, folder, [*(e["file"] for e in entries), *([] if script is None else [script.name]),
                                  sequence_file.name])
    finally:
        session.restore()
        shutil.rmtree(staging, ignore_errors=True)
    return {"path": str(sequence_file), "script": None if script is None else str(script),
            "files": [e["file"] for e in entries], "shots": len(entries), "actors": len(cast_list)}
