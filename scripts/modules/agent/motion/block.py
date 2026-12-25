# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Blocking: poses keyed on frames, as an animator blocks a shot. Each move can ease in and out,
wind up first (anticipation), go past its pose and settle back (overshoot), and hold the pose.
"""

from __future__ import annotations

__all__ = (
    "EASES",
    "INTERPOLATIONS",
    "block",
)

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, cast

import bpy
import numpy as np
from mathutils import Quaternion

from .._numbers import finite, shown
from ..mocap import _pose
from .poses import (
    Pose,
    Transform,
    blend,
    check_name,
    from_quaternion,
    read,
    resolve,
    rotation_prop,
    rotation_values,
    transform,
)

#: How a key's pose is reached and left: IN arrives slowly, OUT leaves slowly, IN_OUT both;
#: LINEAR arrives at a steady speed.
EASES: tuple[str, ...] = ("IN", "OUT", "IN_OUT", "LINEAR")
#: Keyframe interpolation for the whole action; BEZIER follows each key's ease.
INTERPOLATIONS: tuple[str, ...] = ("BEZIER", "LINEAR", "CONSTANT")

_FIELDS = ("frame", "pose", "ease", "hold", "anticipation", "overshoot")
_FLATS = {"IN": (True, False), "OUT": (False, True), "IN_OUT": (True, True), "LINEAR": (False, False)}
_INTERPOLATION = {"CONSTANT": 0, "LINEAR": 1, "BEZIER": 2}  # Keyframe.interpolation, as foreach_set takes it
_FREE, _ALIGNED = 0, 3  # Keyframe.handle_*_type
_STILL = 1e-9  # a change smaller than this between keys is none: the channel holds


@dataclass
class _Key:
    frame: float
    pose: Pose
    ease: str
    hold: int
    anticipation: float | None  # None: the call's
    overshoot: float | None


@dataclass
class _Mark:
    """One keyed frame of the result: the pose there, and how the curve meets it."""

    frame: float
    state: dict[str, Transform]
    flat_left: bool = False
    flat_right: bool = False
    linear_into: bool = False  # the segment arriving here runs at a steady speed


def _number(value: object, arg: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{arg} must be a number, not {value!r}")
    if not finite(value):
        raise ValueError(f"{arg} must be a finite number, not {shown(value)}")
    return float(value)


def _share(value: object, arg: str) -> float:
    """A share of the move, 0 to 1 (1 is the whole move again)."""
    share = _number(value, arg)
    if not 0.0 <= share <= 1.0:
        raise ValueError(f"{arg} must be from 0 to 1 (a share of the move), not {share!r}")
    return share


def _frames(value: object, arg: str, least: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{arg} must be a whole number of frames, not {value!r}")
    if value < least:
        raise ValueError(f"{arg} must be {least} frames or more, not {value}")
    return value


def _keys(obj: bpy.types.Object, keys: object) -> list[_Key]:
    if isinstance(keys, (str, bytes)) or not isinstance(keys, Sequence):
        raise TypeError(f"keys must be a list of {{frame, pose, ...}} dicts, not {type(keys).__name__}")
    items = keys
    if not items:
        raise ValueError("keys must hold one key or more, not none")
    out: list[_Key] = []
    for k, item in enumerate(items):
        where = f"keys[{k}]"
        if not isinstance(item, Mapping):
            raise TypeError(f"{where} must be a {{frame, pose, ...}} dict, not {type(item).__name__}")
        given = cast(Mapping[str, object], item)
        unknown = sorted(str(f) for f in given if f not in _FIELDS)
        if unknown:
            raise ValueError(f"{where}: unknown fields {', '.join(unknown)} (known: {', '.join(_FIELDS)})")
        if "frame" not in given:
            raise ValueError(f"{where} has no frame")
        frame = _number(given["frame"], f"{where}.frame")
        if out and frame <= out[-1].frame:
            raise ValueError(f"{where}.frame {frame:g} is not after the frame before it, {out[-1].frame:g}: "
                             "frames must rise")
        if "pose" not in given:
            raise ValueError(f"{where} has no pose")
        ease = given.get("ease", "IN_OUT")
        if ease not in EASES:
            raise ValueError(f"{where}.ease must be one of {', '.join(EASES)}, not {ease!r}")
        out.append(_Key(
            frame=frame,
            pose=resolve(obj, given["pose"], f"{where}.pose"),
            ease=cast(str, ease),
            hold=_frames(given.get("hold", 0), f"{where}.hold", 0),
            anticipation=_share(given["anticipation"], f"{where}.anticipation") if "anticipation" in given else None,
            overshoot=_share(given["overshoot"], f"{where}.overshoot") if "overshoot" in given else None,
        ))
    return out


def _states(obj: bpy.types.Object, keys: list[_Key]) -> tuple[dict[str, set[str]], list[dict[str, Transform]]]:
    """The channels any key gives, and each key's whole pose: a bone a key leaves out keeps its pose
    from the key before (from the armature's current pose at the first)."""
    pose_bones = _pose.pose(obj).bones
    wanted: dict[str, set[str]] = {}
    for key in keys:
        for name, channels in key.pose.items():
            wanted.setdefault(name, set()).update(channels)
    previous = {name: transform(pose_bones[name], read(pose_bones[name])) for name in wanted}
    states: list[dict[str, Transform]] = []
    for key in keys:
        state = {name: transform(pose_bones[name], key.pose[name], previous[name]) if name in key.pose
                 else previous[name] for name in wanted}
        states.append(state)
        previous = state
    return wanted, states


def _blend(a: dict[str, Transform], b: dict[str, Transform], t: float) -> dict[str, Transform]:
    return {name: blend(a[name], b[name], t) for name in a}


def _marks(keys: list[_Key], states: list[dict[str, Transform]], *, anticipation: float, overshoot: float,
           settle_frames: int) -> list[_Mark]:
    """Every keyed frame, in the keys' own frames: the keys and their anticipation, overshoot,
    settle and hold keys."""
    marks: list[_Mark] = []
    for k, key in enumerate(keys):
        this = states[k]
        left, right = _FLATS[key.ease]
        linear = key.ease == "LINEAR"
        upcoming = keys[k + 1].frame if k + 1 < len(keys) else math.inf
        if k == 0:
            for what, share in (("anticipation", key.anticipation), ("overshoot", key.overshoot)):
                if share:
                    raise ValueError(f"keys[0].{what}: the first key has no move before it to take it from")
            marks.append(_Mark(key.frame, this, left, right, linear))
        else:
            previous = states[k - 1]
            begin = marks[-1].frame
            wind = key.anticipation if key.anticipation is not None else anticipation
            if wind > 0.0:
                at = key.frame - max(2, round(0.25 * (key.frame - begin)))
                if at > begin:
                    marks.append(_Mark(at, _blend(previous, this, -wind)))
                elif key.anticipation is not None:
                    raise ValueError(f"keys[{k}].anticipation: no room between frame {begin:g} and {key.frame:g} "
                                     "(it needs 3 frames or more)")
            past = key.overshoot if key.overshoot is not None else overshoot
            settled = key.frame + settle_frames
            if past > 0.0 and settled + key.hold < upcoming:
                marks.append(_Mark(key.frame, this, linear_into=linear))  # passed through, at speed
                marks.append(_Mark(key.frame + max(1, settle_frames // 2), _blend(previous, this, 1.0 + past)))
                marks.append(_Mark(settled, this, left, right))
            elif past > 0.0 and key.overshoot is not None:
                raise ValueError(f"keys[{k}].overshoot: settling takes until frame {settled + key.hold:g}, "
                                 f"past the next key at frame {upcoming:g} (shorten settle_frames or hold)")
            else:
                marks.append(_Mark(key.frame, this, left, right, linear))
        if key.hold:
            end = marks[-1].frame + key.hold
            if end >= upcoming:
                raise ValueError(f"keys[{k}].hold: {key.hold} frames from frame {marks[-1].frame:g} reach the "
                                 f"next key at frame {upcoming:g}")
            marks.append(_Mark(end, this, left, right))
    return marks


def _slopes(x: np.ndarray, v: np.ndarray) -> np.ndarray:
    """
    The curve's slope at each key: none at the ends, at a turn or where it holds; else the slope
    from the key before to the key after, kept to three times each side's (so a segment never
    goes past the keys at its ends).
    """
    out = np.zeros(len(x))
    if len(x) < 3:
        return out
    step = np.diff(v)
    secant = step / np.diff(x)
    into, out_of = step[:-1], step[1:]
    through = (np.abs(into) > _STILL) & (np.abs(out_of) > _STILL) & (into * out_of > 0.0)
    central = (v[2:] - v[:-2]) / (x[2:] - x[:-2])
    limit = 3.0 * np.minimum(np.abs(secant[:-1]), np.abs(secant[1:]))
    out[1:-1] = np.where(through, np.sign(central) * np.minimum(np.abs(central), limit), 0.0)
    return out


def _write(curve: Any, x: np.ndarray, v: np.ndarray, marks: list[_Mark], interpolation: str) -> None:
    """The keys, with handles a third of the way to each neighbour, flat where a key eases."""
    _pose.write_keys(curve, x.tolist(), v.tolist())
    slope = _slopes(x, v)
    left = np.where([m.flat_left for m in marks], 0.0, slope)
    right = np.where([m.flat_right for m in marks], 0.0, slope)
    third = np.diff(x) / 3.0 if len(x) > 1 else np.ones(1)
    reach_left = np.concatenate([third[:1], third])[: len(x)]
    reach_right = np.concatenate([third, third[-1:]])[: len(x)]
    handle_left = np.column_stack([x - reach_left, v - left * reach_left])
    handle_right = np.column_stack([x + reach_right, v + right * reach_right])
    kinds = np.where(np.abs(left - right) < 1e-12, _ALIGNED, _FREE).astype(np.int32)
    if interpolation == "BEZIER":
        linear_next = [m.linear_into for m in marks[1:]] + [False]
        modes = np.where(linear_next, _INTERPOLATION["LINEAR"], _INTERPOLATION["BEZIER"]).astype(np.int32)
    else:
        modes = np.full(len(x), _INTERPOLATION[interpolation], dtype=np.int32)
    points = curve.keyframe_points
    points.foreach_set("handle_left_type", kinds.tolist())
    points.foreach_set("handle_right_type", kinds.tolist())
    points.foreach_set("interpolation", modes.tolist())
    points.foreach_set("handle_left", handle_left.ravel().tolist())
    points.foreach_set("handle_right", handle_right.ravel().tolist())
    curve.update()


def _channel_values(bone: bpy.types.PoseBone, channels: set[str], marks: list[_Mark],
                    first: Pose) -> dict[tuple[str, int], list[float]]:
    """Each (property, index) channel's value at every mark; quaternions keep one sign, Euler
    angles stay near the mark before."""
    out: dict[tuple[str, int], list[float]] = {}

    def put(prop: str, numbers: Sequence[float]) -> None:
        for index, value in enumerate(numbers):
            out.setdefault((prop, index), []).append(float(value))

    given = first.get(bone.name, {}).get("rotation")
    near: Sequence[float] | None = given if given is not None and len(given) == 3 else rotation_values(bone)
    previous: Quaternion | None = None
    for mark in marks:
        value = mark.state[bone.name]
        if "location" in channels:
            put("location", _pose.xyz(value.location))
        if "rotation" in channels:
            q = value.rotation
            if bone.rotation_mode == 'QUATERNION':
                if previous is not None and previous.dot(q) < 0.0:
                    q = Quaternion((-q.w, -q.x, -q.y, -q.z))  # the nearer of the two: no flips between keys
                previous = q
                put(rotation_prop(bone), (q.w, q.x, q.y, q.z))
            else:
                near = from_quaternion(bone, q, near)
                put(rotation_prop(bone), near)
        if "scale" in channels:
            put("scale", _pose.xyz(value.scale))
    return out


def block(armature: bpy.types.Object, keys: Sequence[Mapping[str, Any]], *, name: str, fps: float | None = None,
          anticipation: float = 0.0, overshoot: float = 0.0, settle_frames: int = 3,
          interpolation: str = "BEZIER") -> bpy.types.Action:
    """
    Key poses on frames into a new action and play it on the armature.

    Each key is ``{"frame", "pose", "ease", "hold", "anticipation", "overshoot"}``; only frame and
    pose are needed. ``pose`` is a pose dict (``{bone: {"location", "rotation", "scale"}}``), a
    pose action or an action's name (see ``save_pose``). A bone a key leaves out keeps its pose
    from the key before (the armature's current pose at the first key); only the channels some
    key gives are keyed. Frames must rise.

    * ``ease`` (default IN_OUT): IN arrives slowly, OUT leaves slowly, IN_OUT both; LINEAR
      arrives at a steady speed.
    * ``hold``: frames to hold the pose once reached (a key there too); it must end before the
      next key.
    * ``anticipation`` (0 to 1): a wind-up key at ``frame - max(2, round(gap / 4))``, ``gap`` the
      frames since the key before ended, posed that share of the move back from the pose before.
    * ``overshoot`` (0 to 1): the move goes on through its pose by that share of itself, keyed at
      ``frame + max(1, settle_frames // 2)``, and settles back on the pose at
      ``frame + settle_frames`` (a hold starts there).

    A key's own anticipation or overshoot that does not fit before its neighbours raises
    ValueError (on the first key too, which has no move before it); the call's own values are
    left out where they do not fit. Rotations turn the shorter way between keys (a whole turn between two keys is lost).

    :param name: The new action's name.
    :param fps: The frame rate the keys' frames (and holds and settle_frames) count at, rescaled
        to the scene's from the first key (default: the scene's own).
    :param anticipation: For every key with none of its own.
    :param overshoot: For every key with none of its own.
    :param settle_frames: Frames from a key to settling after its overshoot, 2 or more.
    :param interpolation: BEZIER (follows the eases), LINEAR or CONSTANT (stepped, for blocking
        passes) for every key.
    :return: The new action, now the armature's (an action it replaces keeps a fake user, so it is
        not lost on save).
    :raises TypeError: For a non-armature or arguments of the wrong type.
    :raises ValueError: For no keys, falling frames, unknown fields or eases, a negative hold, a
        share outside 0 to 1, an unknown pose action or bone, a hold or a key's own anticipation
        or overshoot without room, or an unknown interpolation. Nothing is made then.
    """
    obj = _pose.armature(armature, "armature")
    label = check_name(name)
    if interpolation not in INTERPOLATIONS:
        raise ValueError(f"interpolation must be one of {', '.join(INTERPOLATIONS)}, not {interpolation!r}")
    wind, past = _share(anticipation, "anticipation"), _share(overshoot, "overshoot")
    settle = _frames(settle_frames, "settle_frames", 2)
    scene = bpy.context.scene
    rate = scene.render.fps / scene.render.fps_base
    if fps is not None and _number(fps, "fps") <= 0.0:
        raise ValueError(f"fps must be over 0, not {fps!r}")
    checked = _keys(obj, keys)
    wanted, states = _states(obj, checked)
    if not wanted:
        raise ValueError(f"keys: no key's pose sets any of {obj.name!r}'s bones")
    marks = _marks(checked, states, anticipation=wind, overshoot=past, settle_frames=settle)
    first = checked[0].frame
    scale = rate / float(fps) if fps is not None else 1.0
    x = np.array([first + (mark.frame - first) * scale for mark in marks], dtype=np.float64)
    pose_bones = _pose.pose(obj).bones
    values = {bone: _channel_values(pose_bones[bone], channels, marks, checked[0].pose)
              for bone, channels in wanted.items()}
    action, slot = _pose.new_action(label, obj)
    try:
        bag = _pose.channelbag(action, slot, create=True)
        for bone, curves in values.items():
            group = bag.groups.new(bone)
            for (prop, index), numbers in sorted(curves.items()):
                curve = bag.fcurves.new(_pose.bone_path(bone, prop), index=index)
                curve.group = group
                _write(curve, x, np.asarray(numbers, dtype=np.float64), marks, interpolation)
        turned = [bone for bone, curves in values.items() if any(prop in _pose.ROTATION_PROPS for prop, _ in curves)]
        _pose.free(bag, obj, turned, float(x[0]))
    except BaseException:
        bpy.data.actions.remove(action)
        raise
    replaced = obj.animation_data.action if obj.animation_data is not None else None
    if replaced is not None and replaced.users == 1 and not replaced.use_fake_user:
        replaced.use_fake_user = True  # only the armature used it: keep it through a save
    _pose.assign(obj, action, slot)
    return action
