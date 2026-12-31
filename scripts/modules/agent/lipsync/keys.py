# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""A viseme track keyed onto a head's shape keys, each mouth shape blending into the next."""

from __future__ import annotations

__all__ = (
    "ANIME_VISEMES",
    "ARKIT_VISEMES",
    "key",
    "reduced",
    "weights",
)

import math
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import bpy
import numpy as np

from .._numbers import finite, shown
from .._result import returns
from ..mocap import _pose
from .g2p import VISEMES

#: Each viseme as ARKit face shapes (``rig.add_arkit_shapes``) and their weights.
ARKIT_VISEMES: dict[str, dict[str, float]] = {
    "REST": {},
    "AA": {"jawOpen": 0.7, "mouthFunnel": 0.1},
    "E": {"jawOpen": 0.4, "mouthStretchLeft": 0.3, "mouthStretchRight": 0.3, "mouthSmileLeft": 0.2,
          "mouthSmileRight": 0.2},
    "I": {"jawOpen": 0.2, "mouthSmileLeft": 0.45, "mouthSmileRight": 0.45, "mouthStretchLeft": 0.25,
          "mouthStretchRight": 0.25},
    "O": {"jawOpen": 0.5, "mouthFunnel": 0.6, "mouthPucker": 0.2},
    "U": {"jawOpen": 0.2, "mouthPucker": 0.75, "mouthFunnel": 0.35},
    "MBP": {"mouthClose": 0.35, "mouthPressLeft": 0.4, "mouthPressRight": 0.4},
    "FV": {"jawOpen": 0.1, "mouthRollLower": 0.6, "mouthUpperUpLeft": 0.2, "mouthUpperUpRight": 0.2},
    "L": {"jawOpen": 0.35, "mouthStretchLeft": 0.1, "mouthStretchRight": 0.1},
    "WQ": {"jawOpen": 0.15, "mouthPucker": 0.85, "mouthFunnel": 0.25},
    "TH": {"jawOpen": 0.2, "tongueOut": 0.3},
    "CH": {"jawOpen": 0.25, "mouthFunnel": 0.45, "mouthShrugUpper": 0.2},
    "KS": {"jawOpen": 0.2, "mouthStretchLeft": 0.15, "mouthStretchRight": 0.15},
}

#: Each viseme as anime mouths (``rig.add_anime_shapes``): drawn mouths open on the vowels, and
#: shut (no shape) for lip closures.
ANIME_VISEMES: dict[str, dict[str, float]] = {
    "REST": {},
    "AA": {"mouthTriangle": 1.0},
    "E": {"mouthGrinWide": 0.8},
    "I": {"mouthGrinWide": 0.6},
    "O": {"mouthSmallO": 1.0},
    "U": {"mouthSmallO": 0.7},
    "MBP": {},
    "FV": {"mouthGrinWide": 0.2},
    "L": {"mouthTriangle": 0.5},
    "WQ": {"mouthSmallO": 0.8},
    "TH": {"mouthTriangle": 0.3},
    "CH": {"mouthSmallO": 0.5},
    "KS": {"mouthGrinWide": 0.3},
}

#: ``key``'s ``shapes``: its default mapping, and what makes the shape keys.
_SHAPE_SETS: dict[str, tuple[dict[str, dict[str, float]], str]] = {
    "ARKIT": (ARKIT_VISEMES, "rig.add_arkit_shapes"),
    "ANIME": (ANIME_VISEMES, "rig.add_anime_shapes"),
}

_TOLERANCE = 0.01  # a key within this of the line through its neighbours is dropped
_LINEAR = 1  # Keyframe.interpolation, as foreach_set takes it
_LAST_FRAME = 1048574  # Blender's last frame (and minus it, its first)


def _number(value: object, arg: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{arg} must be a number, not {value!r}")
    if not finite(value):
        raise ValueError(f"{arg} must be finite, not {shown(value)}")
    return float(value)


def _positive(value: object, arg: str, *, zero: bool = False) -> float:
    number = _number(value, arg)
    if number < 0.0 or (number == 0.0 and not zero):
        raise ValueError(f"{arg} must be {'0 or more' if zero else 'over 0'}, not {value!r}")
    return number


def _mapping(mapping: object, default: Mapping[str, Mapping[str, float]]) -> dict[str, dict[str, float]]:
    if mapping is None:
        return {v: dict(w) for v, w in default.items()}
    if not isinstance(mapping, Mapping):
        raise TypeError(f"mapping must map visemes to {{shape: weight}}, not {type(mapping).__name__}")
    table: dict[str, dict[str, float]] = {}
    given: Mapping[object, object] = mapping
    for viseme, weights in given.items():
        if not isinstance(viseme, str) or not isinstance(weights, Mapping):
            raise TypeError(f"mapping[{viseme!r}] must be a {{shape: weight}} dict, not {weights!r}")
        shapes: Mapping[object, object] = weights
        table[viseme] = {}
        for shape, weight in shapes.items():
            if not isinstance(shape, str):
                raise TypeError(f"mapping[{viseme!r}] has a shape name that is not a string: {shape!r}")
            table[viseme][shape] = _number(weight, f"mapping[{viseme!r}][{shape!r}]")
    return table


def _track(track: object, table: Mapping[str, object]) -> list[tuple[float, float, str]]:
    if not isinstance(track, Sequence) or isinstance(track, (str, bytes)):
        raise TypeError(f"track must be a list of {{start, end, viseme}} dicts, not {type(track).__name__}")
    out: list[tuple[float, float, str]] = []
    entries: Sequence[object] = track
    for k, entry in enumerate(entries):
        if not isinstance(entry, Mapping):
            raise TypeError(f"track[{k}] must be a dict with start, end and viseme, not {entry!r}")
        item: Mapping[str, Any] = entry
        missing = [field for field in ("start", "end", "viseme") if field not in item]
        if missing:
            raise ValueError(f"track[{k}] has no {', '.join(missing)}")
        start, end = _number(item["start"], f"track[{k}].start"), _number(item["end"], f"track[{k}].end")
        viseme = item["viseme"]
        if end < start:
            raise ValueError(f"track[{k}] ends at {end:g} s, before it starts at {start:g} s")
        if not isinstance(viseme, str) or (viseme not in VISEMES and viseme not in table):
            raise ValueError(f"track[{k}].viseme must be one of {', '.join(VISEMES)} (or the mapping's), not {viseme!r}")
        out.append((start, end, viseme))
    if not out:
        raise ValueError("track is empty: nothing to key")
    return sorted(out)


def _smooth(u: np.ndarray) -> np.ndarray:
    u = np.clip(u, 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def _envelope(t: np.ndarray, start: float, end: float, ramp: float) -> np.ndarray:
    """1 from ``start`` to ``end``, easing in over ``ramp`` before and out over ``ramp`` after."""
    return np.minimum(_smooth((t - (start - ramp)) / ramp), _smooth(((end + ramp) - t) / ramp))


def reduced(values: np.ndarray, tolerance: float = _TOLERANCE) -> list[int]:
    """The keys to keep: every other is within ``tolerance`` of the line between the kept ones
    either side of it (Ramer-Douglas-Peucker, measured in value)."""
    n = len(values)
    if n <= 2:
        return list(range(n))
    keep = {0, n - 1}
    spans = [(0, n - 1)]
    while spans:
        a, b = spans.pop()
        if b - a < 2:
            continue
        inside = np.arange(a + 1, b)
        line = values[a] + (values[b] - values[a]) * (inside - a) / (b - a)
        off = np.abs(values[a + 1:b] - line)
        worst = int(np.argmax(off))
        if off[worst] > tolerance:
            middle = a + 1 + worst
            keep.add(middle)
            spans += [(a, middle), (middle, b)]
    return sorted(keep)


def _weights(intervals: Sequence[tuple[float, float, str]], table: Mapping[str, Mapping[str, float]], start_frame: int,
             rate: float, strength: float, ramp: float, hold: float) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """For each shape ``table`` names its frames and its weight at each of them (see ``key``)."""
    keyed = list(dict.fromkeys(shape for weights in table.values() for shape in weights))
    spans: list[tuple[float, float, str]] = []
    for start, end, viseme in intervals:
        if end - start < hold:
            centre = (start + end) / 2.0
            start, end = centre - hold / 2.0, centre + hold / 2.0
        spans.append((start, end, viseme))
    first = start_frame + math.floor((min(s for s, _, _ in spans) - ramp) * rate)
    # Past the last ease out, frames for the change limit to bring every weight back to 0.
    last = start_frame + math.ceil((max(e for _, e, _ in spans) + 2.0 * ramp) * rate) + 1
    frames = np.arange(first, last + 1, dtype=np.float64)
    t = (frames - start_frame) / rate

    together = np.zeros_like(t)
    open_mouth = {shape: np.zeros_like(t) for shape in keyed}
    closed = np.zeros_like(t)
    for start, end, viseme in spans:
        envelope = _envelope(t, start, end, ramp)
        if viseme == "MBP":
            closed = np.maximum(closed, envelope)
            continue
        together += envelope
        for shape, weight in table.get(viseme, {}).items():
            open_mouth[shape] += envelope * weight
    closure = table.get("MBP", {})
    step = 1.0 / (ramp * rate)  # the most a weight may change in a frame
    curves: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for shape in keyed:
        blended = open_mouth[shape] / np.maximum(together, 1.0)
        value = np.clip((closed * closure.get(shape, 0.0) + (1.0 - closed) * blended) * strength, 0.0, 1.0)
        for k in range(1, len(value)):
            value[k] = min(max(value[k], value[k - 1] - step), value[k - 1] + step)
        curves[shape] = (frames, value)
    return curves


def weights(track: Sequence[Mapping[str, Any]], mapping: Mapping[str, Mapping[str, float]], start_frame: int, fps: float
            ) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """
    What ``key`` would key, thinned: for each shape ``mapping`` names its frames and its weight at each of them.

    :param track: As ``key`` takes it.
    :param start_frame: The frame the track's 0 s falls on.
    :raises ValueError: For an empty track, or one with an unknown viseme.
    """
    found = _weights(_track(track, mapping), mapping, start_frame, fps, 1.0, 0.05, 0.05)
    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for shape, (frames, values) in found.items():
        kept = reduced(values)
        out[shape] = frames[kept], values[kept]
    return out


def _play(owner: bpy.types.Key, action: bpy.types.Action, slot: bpy.types.ActionSlot) -> None:
    """Make the shape keys play ``action`` through ``slot``."""
    animation = owner.animation_data or owner.animation_data_create()
    assert animation is not None
    animation.action = action
    animation.action_slot = slot


def _replay(owner: bpy.types.Key, had: bool, action: bpy.types.Action | None,
            slot: bpy.types.ActionSlot | None) -> None:
    """Put back what the shape keys played before (``action`` through ``slot``), or no animation
    data at all if they ``had`` none."""
    animation = owner.animation_data
    if not had:
        if animation is not None:
            owner.animation_data_clear()
        return
    if animation is None:
        return
    if animation.action != action:
        animation.action = action
    if action is not None and slot is not None and animation.action_slot != slot:
        animation.action_slot = slot


def _undoing(error: BaseException, what: str, step: Callable[[], object]) -> None:
    """Run ``step``, a part of undoing a failed ``key``. If it fails too, a note on ``error`` (the
    call's own, still the one raised) says so, and the rest of the undoing goes on."""
    try:
        _ = step()
    except Exception as failure:  # noqa: BLE001 (the call's own error is the one to raise)
        error.add_note(f"lipsync.key could not {what} after that: {type(failure).__name__}: {failure}")


@returns("frames", "shapes", "visemes", "keys")
def key(obj: bpy.types.Object, track: Sequence[Mapping[str, Any]], *, start_frame: int = 1, fps: float | None = None,
        intensity: float = 1.0, smoothing: float = 0.05, min_hold: float = 0.05,
        mapping: Mapping[str, Mapping[str, float]] | None = None, sound: str | None = None,
        shapes: str = "ARKIT") -> dict[str, Any]:
    """
    Key a viseme track (``track_from_alignment``, ``track_from_audio``; seconds from
    ``start_frame``) onto the mesh's shape keys, in a new action on its shape keys.

    Mouth shapes run into each other as speech does: each interval eases its shapes in over
    ``smoothing`` seconds before it starts and out over ``smoothing`` after it ends, overlapping
    neighbours blending (their weights shared where together they pass 1); an interval shorter
    than ``min_hold`` is widened to it about its centre. Lip closures win: in an MBP interval its
    shapes (``mouthClose`` and the presses) reach their full mapped value at the centre, the other
    shapes giving way. Weights are scaled by ``intensity``, kept to 0..1, and change by at most
    1/``smoothing`` a second. The keys (LINEAR) start ``smoothing`` before the track (the mouth
    forms before the sound) and end at rest a little over twice ``smoothing`` after it, every
    frame first, then thinned: a key within 0.01 of the line
    through the keys kept either side goes.

    The default mapping, ``ARKIT_VISEMES``, uses ARKit shapes (``rig.add_arkit_shapes`` makes
    them); ``shapes="ANIME"`` picks ``ANIME_VISEMES`` instead, the drawn mouths of
    ``rig.add_anime_shapes``: AA mouthTriangle 1; E mouthGrinWide 0.8, I 0.6; O mouthSmallO 1,
    U 0.7; MBP and REST none (shut); FV mouthGrinWide 0.2; L mouthTriangle 0.5; WQ mouthSmallO
    0.8; TH mouthTriangle 0.3; CH mouthSmallO 0.5; KS mouthGrinWide 0.3. ARKit weights:

    * REST: none
    * AA: jawOpen 0.7, mouthFunnel 0.1
    * E: jawOpen 0.4, mouthStretch 0.3, mouthSmile 0.2 (left and right alike, below)
    * I: jawOpen 0.2, mouthSmile 0.45, mouthStretch 0.25
    * O: jawOpen 0.5, mouthFunnel 0.6, mouthPucker 0.2
    * U: jawOpen 0.2, mouthPucker 0.75, mouthFunnel 0.35
    * MBP: mouthClose 0.35, mouthPress 0.4
    * FV: jawOpen 0.1, mouthRollLower 0.6, mouthUpperUp 0.2
    * L: jawOpen 0.35, mouthStretch 0.1
    * WQ: jawOpen 0.15, mouthPucker 0.85, mouthFunnel 0.25
    * TH: jawOpen 0.2, tongueOut 0.3
    * CH: jawOpen 0.25, mouthFunnel 0.45, mouthShrugUpper 0.2
    * KS: jawOpen 0.2, mouthStretch 0.15

    :param obj: A mesh object with the mapping's shape keys.
    :param track: ``[{"start", "end", "viseme"}]``, seconds; a viseme the mapping leaves out
        keys nothing (the mouth rests there).
    :param start_frame: The frame the track's 0 s falls on.
    :param fps: Frames a second (default the scene's).
    :param intensity: Scales every weight (over 0; the weights are then kept to 0..1).
    :param smoothing: Seconds each interval eases in before it starts and out after it ends
        (over 0); it also limits how fast a weight changes.
    :param min_hold: Shortest interval, seconds (0 or more): a shorter one is widened about its
        centre.
    :param mapping: Viseme to ``{shape: weight}`` (default ``ARKIT_VISEMES``). Every shape it
        names is keyed.
    :param sound: A sound file to add to the scene's sequencer at ``start_frame``.
    :param shapes: The default mapping's shape set: ``"ARKIT"`` (``ARKIT_VISEMES``) or
        ``"ANIME"`` (``ANIME_VISEMES``). A ``mapping`` replaces it, so it is only given with
        ``"ARKIT"``.
    :return: ``frames`` ([first, last] keyed), ``shapes`` (the keyed shape names), ``visemes``
        (the track's intervals other than REST), ``keys`` (keyframes written).
    :raises TypeError: For a non-mesh object, a start_frame that is not a whole number, an fps,
        intensity, smoothing or min_hold that is not a number, a sound that is not a path, a
        shapes that is not a string, or a track or mapping of the wrong shape.
    :raises ValueError: For shape keys the mapping names that the mesh lacks (listing them), an
        empty or unknown track entry, a smoothing, intensity or fps that is not over 0, a
        negative min_hold, a sound file that is missing or cannot be read, an unknown shapes,
        or shapes="ANIME" with a mapping.
    """
    if not isinstance(obj, bpy.types.Object) or obj.type != 'MESH':  # pyright: ignore[reportUnnecessaryIsInstance] (MCP callers send any JSON type)
        raise TypeError(f"obj must be a mesh object, not {obj!r}")
    given_shapes = cast(object, shapes)  # MCP callers send any JSON type
    if not isinstance(given_shapes, str):
        raise TypeError(f"shapes must be one of {', '.join(_SHAPE_SETS)}, not {shapes!r}")
    if shapes not in _SHAPE_SETS:
        raise ValueError(f"shapes must be one of {', '.join(_SHAPE_SETS)}, not {shapes!r}")
    if mapping is not None and shapes != "ARKIT":
        raise ValueError(f"shapes={shapes!r} picks the mapping ({shapes}_VISEMES): give shapes or a mapping, "
                         "not both")
    default, maker = _SHAPE_SETS[shapes]
    table = _mapping(mapping, default)
    intervals = _track(track, table)
    if isinstance(start_frame, bool) or not isinstance(start_frame, int):  # pyright: ignore[reportUnnecessaryIsInstance] (MCP callers send any JSON type)
        raise TypeError(f"start_frame must be a whole number, not {start_frame!r}")
    if not -_LAST_FRAME <= start_frame <= _LAST_FRAME:
        raise ValueError(f"start_frame must be one of Blender's frames, {-_LAST_FRAME} to {_LAST_FRAME}, "
                         f"not {shown(start_frame)}")
    scene = bpy.context.scene
    rate = scene.render.fps / scene.render.fps_base if fps is None else _positive(fps, "fps")
    strength = _positive(intensity, "intensity")
    ramp = _positive(smoothing, "smoothing")
    hold = _positive(min_hold, "min_hold", zero=True)
    audio: Path | None = None
    if sound is not None:
        given = cast(object, sound)  # MCP callers send any JSON type
        if not isinstance(given, str):
            raise TypeError(f"sound must be a file path, not {sound!r}")
        audio = Path(bpy.path.abspath(sound))
        if not audio.is_file():
            raise ValueError(f"sound: no file {sound!r}")
    keyed = list(dict.fromkeys(shape for weights in table.values() for shape in weights))
    if not keyed:
        raise ValueError("mapping names no shapes to key")
    mesh = obj.data
    assert isinstance(mesh, bpy.types.Mesh)
    owner = mesh.shape_keys
    have = {block.name for block in owner.key_blocks} if owner is not None else set[str]()
    missing = [shape for shape in keyed if shape not in have]
    if owner is None or missing:
        raise ValueError(f"{obj.name!r} lacks the shape keys {', '.join(missing)}: add them with "
                         f"{maker}, or pass a mapping to the ones it has")

    curves = _weights(intervals, table, start_frame, rate, strength, ramp, hold)
    frames = next(iter(curves.values()))[0]

    action = bpy.data.actions.new(f"{obj.name}_lipsync")
    editor_made = scene.sequence_editor is None
    strip: Any = None
    written = 0
    before = owner.animation_data
    had_animation = before is not None
    replaced = before.action if before is not None else None
    replaced_slot = before.action_slot if before is not None else None
    try:
        slot = action.slots.new(id_type='KEY', name=owner.name)
        bag = _pose.channelbag(action, slot, create=True)
        for shape, (when, value) in curves.items():
            kept = reduced(value)
            curve = bag.fcurves.new(f'key_blocks["{bpy.utils.escape_identifier(shape)}"].value')
            points = curve.keyframe_points
            points.add(len(kept))
            points.foreach_set("co", np.column_stack([when[kept], value[kept]]).ravel().tolist())
            points.foreach_set("interpolation", [_LINEAR] * len(kept))
            curve.update()
            written += len(kept)
        if audio is not None:
            editor = scene.sequence_editor_create()
            channel = min(128, 1 + max((s.channel for s in editor.strips), default=0))
            try:
                strip = editor.strips.new_sound(audio.stem or "voice", str(audio), channel, start_frame)
            except RuntimeError as error:
                raise ValueError(f"sound: {sound!r} could not be read ({error})") from error
        _play(owner, action, slot)
    except BaseException as error:
        # Each part is undone even if one before it fails: the call's own error is the one raised.
        sequences = scene.sequence_editor
        _undoing(error, "put back the shape keys' animation",
                 lambda: _replay(owner, had_animation, replaced, replaced_slot))
        if strip is not None and sequences is not None:
            _undoing(error, "remove the sound strip", lambda: sequences.strips.remove(strip))
        if editor_made and sequences is not None:
            _undoing(error, "remove the sequence editor", scene.sequence_editor_clear)
        _undoing(error, "remove the action", lambda: bpy.data.actions.remove(action))
        raise
    if replaced is not None and replaced.users == 0 and not replaced.use_fake_user:
        replaced.use_fake_user = True  # only these shape keys used it: keep it through a save
    return {"frames": [int(frames[0]), int(frames[-1])], "shapes": keyed, "visemes": sum(v != "REST" for _, _, v in intervals),
            "keys": written}
