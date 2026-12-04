# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Animation layers on an armature, as Maya has them: a Base layer with OVERRIDE and ADDITIVE layers
over it, each with a weight (flat or keyed), mute, solo, lock and an optional bone mask. Poses are
keyed into a layer through its blend, so the stack plays what was asked.

Built on the NLA, since an Action in Blender 5.3 holds one layer: a layer is an NLA track with one
strip, whose action carries the record ``agent_anim_layer``. OVERRIDE is the NLA's Replace blend
and ADDITIVE its Combine blend (location adds, rotation and scale multiply). The first layer added
moves the armature's active action into the bottom track, ``Base``.

Mute and solo go through ``set_layer``: a solo layer plays with Base, as in Maya (the NLA's own
track solo would silence Base too). The NLA starts every channel from its default (location 0,
identity rotation, scale 1), not from the pose, so ``evaluate`` and ``key`` read the pose with
nothing else setting it.

``merge`` bakes layers into one (all of them: back to a plain action, which is what engines take),
``extract`` makes the layer that turns the stack into another take, and ``unmerged`` tells the
engine export which actions it must not ship as they are.
"""

from __future__ import annotations

import math
from collections.abc import Generator, Mapping, Sequence
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass
from typing import Any, Literal, cast

import bpy
import numpy as np
from mathutils import Quaternion

from ._numbers import as_float, finite, shown
from ._result import returns
from .mocap import _pose

__all__ = (
    "BASE",
    "MODES",
    "add_layer",
    "evaluate",
    "extract",
    "key",
    "layer_of",
    "layers",
    "merge",
    "remove_layer",
    "set_layer",
    "set_weight",
    "unmerged",
)

#: Layer blend modes: OVERRIDE replaces what is below (by its weight), ADDITIVE adds to it.
MODES: tuple[str, ...] = ("OVERRIDE", "ADDITIVE")
#: The bottom layer, holding the armature's own animation.
BASE = "Base"
_BLEND: dict[str, Literal['REPLACE', 'COMBINE']] = {"OVERRIDE": 'REPLACE', "ADDITIVE": 'COMBINE'}
#: The record on a layer's action.
_RECORD = "agent_anim_layer"
_IDENTITY = (1.0, 0.0, 0.0, 0.0)
#: Pose bone properties a layer blends, and the channel each is.
_TRANSFORMS = {"location": "location", "rotation_quaternion": "rotation", "rotation_euler": "rotation",
               "rotation_axis_angle": "rotation", "scale": "scale"}


@dataclass
class _Layer:
    track: bpy.types.NlaTrack
    strip: bpy.types.NlaStrip
    action: bpy.types.Action
    record: dict[str, Any]

    @property
    def name(self) -> str:
        return str(self.record["layer"])

    @property
    def mode(self) -> str:
        return str(self.record["mode"])

    @property
    def bones(self) -> list[str] | None:
        mask = self.record.get("bones")
        return None if mask is None else [str(b) for b in mask]


def _record(action: bpy.types.Action | None) -> dict[str, Any] | None:
    value = None if action is None else action.get(_RECORD)
    if value is None or not hasattr(value, "to_dict"):
        return None
    return dict(value.to_dict())


def _save(layer: _Layer) -> None:
    layer.action[_RECORD] = layer.record


def _tracks(obj: bpy.types.Object) -> tuple[list[_Layer], list[str]]:
    """The layer tracks (bottom first) and the names of NLA tracks that are not layers."""
    animation = obj.animation_data
    if animation is None:
        return [], []
    if animation.use_tweak_mode:
        raise ValueError(f"{obj.name!r} is in NLA tweak mode: leave it (Tab in the NLA editor) first")
    found: list[_Layer] = []
    foreign: list[str] = []
    for track in animation.nla_tracks:
        strips = list(track.strips)
        action = strips[0].action if len(strips) == 1 else None
        record = _record(action)
        if record is None or action is None:
            foreign.append(track.name)
        else:
            found.append(_Layer(track, strips[0], action, record))
    return found, foreign


def _stack(obj: bpy.types.Object) -> list[_Layer]:
    """The armature's layers, bottom first ([] when it has none), checked to be a sound stack."""
    found, foreign = _tracks(obj)
    if not found:
        return found
    if foreign:
        raise ValueError(f"{obj.name!r} has NLA tracks agent.anim_layers does not manage: {', '.join(foreign)}; "
                         "remove them or bake them into a layer")
    animation = obj.animation_data
    assert animation is not None
    if animation.action is not None:
        raise ValueError(f"{obj.name!r} has an active action ({animation.action.name!r}) that would play over its "
                         "layers: clear it (animation_data.action = None) or merge the layers first")
    if found[0].name != BASE:
        raise ValueError(f"{obj.name!r}'s bottom layer is {found[0].name!r}, not {BASE!r}")
    return found


def _find(obj: bpy.types.Object, name: object) -> tuple[list[_Layer], _Layer]:
    stack = _stack(obj)
    for layer in stack:
        if layer.name == name:
            return stack, layer
    known = ", ".join(layer.name for layer in stack) or "none"
    raise ValueError(f"{obj.name!r} has no layer {name!r} (layers: {known})")


def _check_name(name: object) -> str:
    if not isinstance(name, str) or not name.strip():
        raise TypeError(f"a layer name must be a non-empty string, not {name!r}")
    return name


def _check_mode(mode: object) -> str:
    if mode not in MODES:
        raise ValueError(f"mode must be one of {', '.join(MODES)}, not {mode!r}")
    return cast(str, mode)


def _check_weight(weight: object) -> float:
    if isinstance(weight, bool) or not isinstance(weight, (int, float)) or not 0.0 <= weight <= 1.0:
        raise ValueError(f"weight must be a number from 0 to 1, not {weight!r}")
    return float(weight)


def _check_bones(obj: bpy.types.Object, bones: object) -> list[str] | None:
    if bones is None:
        return None
    if isinstance(bones, (str, bytes)) or not isinstance(bones, Sequence):
        raise TypeError(f"bones must be a list of bone names, not {type(bones).__name__}")
    names = [str(b) for b in bones]
    pose = _pose.pose(obj)
    missing = [n for n in names if pose.bones.get(n) is None]
    if missing:
        raise ValueError(f"{obj.name!r} has no bones {', '.join(missing)}")
    return names


def _apply_mutes(stack: Sequence[_Layer]) -> None:
    """Each track muted as its layer's mute and the stack's solo say (a solo keeps Base playing)."""
    solo = any(layer.record.get("solo") for layer in stack)
    for layer in stack:
        silenced = solo and not layer.record.get("solo") and layer.name != BASE
        layer.track.mute = bool(layer.record.get("mute")) or silenced


def _keys_span(action: bpy.types.Action) -> tuple[float, float] | None:
    low, high = math.inf, -math.inf
    for slot in action.slots:
        bag = _pose.channelbag(action, slot)
        if bag is None:
            continue
        for curve in bag.fcurves:
            if len(curve.keyframe_points):
                first, last = curve.range()
                low, high = min(low, first), max(high, last)
    return None if low > high else (low, high)


def _sync(layer: _Layer) -> None:
    """The strip spans the scene's range and every key of its action, mapping frames 1:1."""
    scene = bpy.context.scene
    low, high = float(scene.frame_start), float(scene.frame_end)
    keys = _keys_span(layer.action)
    if keys is not None:
        low, high = min(low, keys[0]), max(high, keys[1])
    high = max(high, low + 1.0)
    strip = layer.strip
    if (strip.action_frame_start, strip.action_frame_end, strip.frame_start) == (low, high, low):
        return
    strip.action_frame_start, strip.action_frame_end = low, high
    strip.frame_start_ui = low


def _influence(strip: bpy.types.NlaStrip) -> Any:
    """The strip's influence curve, made on first use."""
    strip.use_animated_influence = True
    curve = strip.fcurves.find("influence")
    assert curve is not None
    return curve


def _set_flat(strip: bpy.types.NlaStrip, weight: float) -> None:
    curve = _influence(strip)
    points = curve.keyframe_points
    points.clear()
    _ = points.insert(strip.frame_start, weight)
    curve.update()
    strip.influence = weight


def _weight_at(strip: bpy.types.NlaStrip, frame: float) -> float:
    curve = strip.fcurves.find("influence") if strip.use_animated_influence else None
    if curve is None or not len(curve.keyframe_points):
        return 1.0
    return float(curve.evaluate(frame))


def _push_base(obj: bpy.types.Object) -> _Layer:
    """Move the armature's active action (or a new, empty one) into the bottom track."""
    animation = obj.animation_data or obj.animation_data_create()
    assert animation is not None
    action = animation.action
    if action is None:
        action, slot = _pose.new_action(f"{obj.name}|{BASE}", obj)
    else:
        slot = _pose.action_slot(action, obj)
    track = animation.nla_tracks.new()
    track.name = BASE
    strip = track.strips.new(BASE, int(bpy.context.scene.frame_start), action)
    strip.action_slot = slot
    strip.blend_type = 'REPLACE'
    strip.extrapolation = 'HOLD'
    animation.action = None
    animation.use_nla = True
    layer = _Layer(track, strip, action, {"layer": BASE, "mode": "OVERRIDE", "mute": False, "solo": False})
    _save(layer)
    _sync(layer)
    _set_flat(strip, 1.0)
    return layer


def layers(obj: bpy.types.Object) -> list[dict[str, Any]]:
    """
    The armature's layers, bottom (Base) first: name, mode, weight (at the scene's frame),
    weight_keyed, mute, solo, lock, bones (the mask, or None) and the layer's action name.
    """
    obj = _pose.armature(obj, "obj")
    frame = bpy.context.scene.frame_current
    return [{
        "name": layer.name,
        "mode": layer.mode,
        "weight": _weight_at(layer.strip, frame),
        "weight_keyed": bool(layer.record.get("weight_keyed")),
        "mute": bool(layer.record.get("mute")),
        "solo": bool(layer.record.get("solo")),
        "lock": bool(layer.track.lock),
        "bones": layer.bones,
        "action": layer.action.name,
    } for layer in _stack(obj)]


def add_layer(obj: bpy.types.Object, name: str, *, mode: str = "ADDITIVE", weight: float = 1.0,
              bones: Sequence[str] | None = None, index: int | None = None) -> str:
    """
    Add a layer over the armature's animation. The first one moves the active action (or a new,
    empty action) into the bottom layer, ``Base``.

    :param mode: OVERRIDE (replaces what is below, by its weight; only the channels it keys) or
        ADDITIVE (adds location and multiplies rotation and scale onto what is below).
    :param weight: 0..1, flat; ``set_weight`` keys it.
    :param bones: Only these bones may be keyed in the layer (default: any).
    :param index: Position in ``layers()`` (1 is just above Base; default: the top).
    :return: The layer's name.
    """
    obj = _pose.armature(obj, "obj")
    name, mode, weight = _check_name(name), _check_mode(mode), _check_weight(weight)
    mask = _check_bones(obj, bones)
    found, foreign = _tracks(obj)
    if foreign:
        raise ValueError(f"{obj.name!r} has NLA tracks agent.anim_layers does not manage: {', '.join(foreign)}; "
                         "remove them or bake them into a layer")
    stack = _stack(obj) if found else []
    names = [layer.name for layer in stack] or [BASE]  # checked before the first layer moves Base in
    if name in names:
        raise ValueError(f"{obj.name!r} already has a layer {name!r}")
    position = len(names) if index is None else index
    if isinstance(position, bool) or not isinstance(position, int) or not 1 <= position <= len(names):  # pyright: ignore[reportUnnecessaryIsInstance] (MCP callers send any JSON type)
        raise ValueError(f"index must be 1 to {len(names)} (above Base), not {index!r}")
    stack = stack or [_push_base(obj)]
    animation = obj.animation_data
    assert animation is not None
    track = animation.nla_tracks.new(prev=stack[position - 1].track)
    track.name = name
    action, slot = _pose.new_action(f"{obj.name}|{name}", obj)
    _ = _pose.channelbag(action, slot, create=True)
    strip = track.strips.new(name, int(bpy.context.scene.frame_start), action)
    strip.action_slot = slot
    strip.blend_type = _BLEND[mode]
    strip.extrapolation = 'NOTHING'
    record: dict[str, Any] = {"layer": name, "mode": mode, "mute": False, "solo": False}
    if mask is not None:
        record["bones"] = mask
    layer = _Layer(track, strip, action, record)
    _save(layer)
    _sync(layer)
    _set_flat(strip, weight)
    _apply_mutes([*stack, layer])
    return name


@returns("name", "mode", "weight", "weight_keyed", "mute", "solo", "lock", "bones", "action")
def set_layer(obj: bpy.types.Object, name: str, *, mode: str | None = None, weight: float | None = None,
              mute: bool | None = None, solo: bool | None = None, lock: bool | None = None,
              bones: Sequence[str] | None = None) -> dict[str, Any]:
    """
    Change a layer: its mode, its weight (flat; drops keyed weights), mute, solo (only soloed
    layers and Base play), lock (no keys go in) or bone mask (an empty list clears it).

    :return: The layer as ``layers`` lists it.
    """
    obj = _pose.armature(obj, "obj")
    stack, layer = _find(obj, name)
    # Every argument checked before anything changes: a refused call leaves the layer as it was.
    new_mode = None if mode is None else _check_mode(mode)
    new_weight = None if weight is None else _check_weight(weight)
    flags: dict[str, bool] = {}
    for key, value in (("mute", mute), ("solo", solo), ("lock", lock)):
        if value is not None:
            if not isinstance(value, bool):  # pyright: ignore[reportUnnecessaryIsInstance] (MCP callers send any JSON type)
                raise TypeError(f"{key} must be true or false, not {value!r}")
            flags[key] = value
    mask = None if bones is None else _check_bones(obj, bones)
    if new_mode is not None:
        layer.record["mode"] = new_mode
        layer.strip.blend_type = _BLEND[new_mode]
    if new_weight is not None:
        _set_flat(layer.strip, new_weight)
        layer.record["weight_keyed"] = False
    for key in ("mute", "solo"):
        if key in flags:
            layer.record[key] = flags[key]
    if "lock" in flags:
        layer.track.lock = flags["lock"]
    if bones is not None:
        if mask:
            layer.record["bones"] = mask
        else:
            _ = layer.record.pop("bones", None)
    _save(layer)
    _apply_mutes(stack)
    return next(entry for entry in layers(obj) if entry["name"] == layer.name)


def remove_layer(obj: bpy.types.Object, name: str) -> None:
    """
    Remove a layer and its action (when nothing else uses it). Base goes last: removing it, the
    only layer left, makes its action the armature's active action again.
    """
    obj = _pose.armature(obj, "obj")
    stack, layer = _find(obj, name)
    animation = obj.animation_data
    assert animation is not None
    if layer.name == BASE:
        if len(stack) > 1:
            raise ValueError(f"{BASE!r} is the bottom layer: remove or merge the others first")
        slot = layer.strip.action_slot
        action = layer.action
        del action[_RECORD]
        animation.nla_tracks.remove(layer.track)
        animation.action = action
        if slot is not None:
            animation.action_slot = slot
        return
    action = layer.action
    animation.nla_tracks.remove(layer.track)
    if action.users == 0:
        bpy.data.actions.remove(action)
    _apply_mutes([entry for entry in stack if entry is not layer])


def _rotation_prop(bone: bpy.types.PoseBone) -> str:
    if bone.rotation_mode == 'QUATERNION':
        return "rotation_quaternion"
    if bone.rotation_mode == 'AXIS_ANGLE':
        raise ValueError(f"bone {bone.name!r} rotates in axis-angle, which layers do not blend: set its rotation "
                         "mode to quaternion or an Euler order")
    return "rotation_euler"


def _wxyz(q: Quaternion) -> tuple[float, float, float, float]:
    return (q.w, q.x, q.y, q.z)


def _read(bone: bpy.types.PoseBone) -> dict[str, tuple[float, ...]]:
    if bone.rotation_mode == 'QUATERNION':
        rotation: tuple[float, ...] = _wxyz(bone.rotation_quaternion)
    elif bone.rotation_mode == 'AXIS_ANGLE':  # read as it is; only keying refuses it
        values = [0.0] * 4
        bone.rotation_axis_angle.foreach_get(values)
        rotation = tuple(values)
    else:
        euler = bone.rotation_euler
        rotation = (euler.x, euler.y, euler.z)
    return {"location": _pose.xyz(bone.location), "rotation": rotation, "scale": _pose.xyz(bone.scale)}


def _reset(bones: Sequence[bpy.types.PoseBone]) -> None:
    """The NLA's starting values: what a pose bone holds where nothing animates it."""
    for bone in bones:
        bone.location = (0.0, 0.0, 0.0)
        bone.rotation_quaternion = _IDENTITY
        bone.rotation_euler = (0.0, 0.0, 0.0)
        bone.rotation_axis_angle.foreach_set((0.0, 0.0, 1.0, 0.0))
        bone.scale = (1.0, 1.0, 1.0)


@contextmanager
def _mutes(stack: Sequence[_Layer], mutes: Sequence[bool]) -> Generator[None]:
    """Each layer's track muted as ``mutes`` says, and as it was afterwards."""
    saved = [layer.track.mute for layer in stack]
    try:
        for layer, mute in zip(stack, mutes, strict=True):
            layer.track.mute = mute
        yield
    finally:
        for layer, muted in zip(stack, saved, strict=True):
            layer.track.mute = muted


def _index(stack: Sequence[_Layer], layer: _Layer) -> int:
    return next(i for i, entry in enumerate(stack) if entry is layer)


def _playing(stack: Sequence[_Layer], upto: _Layer | None) -> AbstractContextManager[None]:
    """Only the layers up to ``upto`` (all with None) play, mutes as they were afterwards."""
    top = len(stack) if upto is None else _index(stack, upto) + 1
    return _mutes(stack, [layer.track.mute or i >= top for i, layer in enumerate(stack)])


def _pose_at(obj: bpy.types.Object, frame: float, names: Sequence[str]) -> dict[str, dict[str, tuple[float, ...]]]:
    """The pose of ``names`` the animation gives at ``frame`` (the scene left on that frame)."""
    pose = _pose.pose(obj)
    bones = [pose.bones[n] for n in names]
    _reset(bones)
    whole = math.floor(frame)
    bpy.context.scene.frame_set(whole, subframe=frame - whole)
    return {bone.name: _read(bone) for bone in bones}


def _check_frame(frame: object) -> float:
    if isinstance(frame, bool) or not isinstance(frame, (int, float)) or not finite(frame):
        raise TypeError(f"frame must be a number, not {shown(frame)}")
    return float(frame)


_POSE_PROPS = ("location", "rotation_quaternion", "rotation_euler", "rotation_axis_angle", "scale")


@contextmanager
def _scene_frame(obj: bpy.types.Object) -> Generator[None]:
    """
    The scene's frame, and every pose bone's own values, as they were afterwards: sampling resets
    bones, and a channel nothing animates keeps what the user posed (the frame then sets the rest).
    """
    scene = bpy.context.scene
    current, subframe = scene.frame_current, scene.frame_subframe
    kept = [(bone, [tuple(getattr(bone, prop)) for prop in _POSE_PROPS]) for bone in _pose.pose(obj).bones]
    try:
        yield
    finally:
        for bone, values in kept:
            for prop, value in zip(_POSE_PROPS, values, strict=True):
                setattr(bone, prop, value)
        scene.frame_set(current, subframe=subframe)


@returns(dynamic=True, nested={"*": ("location", "rotation", "scale")})
def evaluate(obj: bpy.types.Object, frame: float, *, upto: str | None = None) -> dict[str, dict[str, tuple[float, ...]]]:
    """
    The pose the layers play at ``frame``: {bone: {"location", "rotation" (quaternion wxyz, or
    Euler xyz in the bone's order), "scale"}}. The scene stays on its frame.

    :param upto: Only this layer and those below it play (default: all, as muted and soloed).
    """
    obj = _pose.armature(obj, "obj")
    frame = _check_frame(frame)
    stack, limit = (_stack(obj), None) if upto is None else _find(obj, upto)
    names = [bone.name for bone in _pose.pose(obj).bones]
    with _scene_frame(obj), _playing(stack, limit):
        return _pose_at(obj, frame, names)


def _target(obj: bpy.types.Object, pose: object, bones: Sequence[str] | None,
            mask: list[str] | None) -> dict[str, dict[str, tuple[float, ...]]]:
    """The pose to key: as given, or the pose bones' current values."""
    pose_bones = _pose.pose(obj).bones
    if pose is None:
        names = list(bones) if bones is not None else mask if mask is not None else [b.name for b in pose_bones]
        missing = [n for n in names if pose_bones.get(n) is None]
        if missing:
            raise ValueError(f"{obj.name!r} has no bones {', '.join(missing)}")
        return {n: _read(pose_bones[n]) for n in names}
    if not isinstance(pose, Mapping):
        raise TypeError(f"pose must map bone names to {{location, rotation, scale}}, not {type(pose).__name__}")
    out: dict[str, dict[str, tuple[float, ...]]] = {}
    for name, values in cast(Mapping[object, object], pose).items():
        if not isinstance(name, str) or pose_bones.get(name) is None:
            raise ValueError(f"{obj.name!r} has no bone {name!r}")
        if bones is not None and name not in bones:
            continue
        if not isinstance(values, Mapping):
            raise TypeError(f"the pose of {name!r} must be {{location, rotation, scale}}, not {type(values).__name__}")
        channels = cast(Mapping[str, object], values)
        unknown = set(channels) - {"location", "rotation", "scale"}
        if unknown:
            raise ValueError(f"unknown channels for {name!r}: {', '.join(sorted(unknown))}")
        wanted: dict[str, tuple[float, ...]] = {}
        for channel, value in channels.items():
            if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
                raise TypeError(f"{name}.{channel} must be numbers, not {value!r}")
            items = cast(Sequence[float], value)
            numbers = tuple(as_float(v) for v in items)
            if not all(finite(v) for v in numbers):
                raise ValueError(f"{name}.{channel} must be finite numbers, not ({', '.join(shown(v) for v in items)})")
            wanted[channel] = numbers
        out[name] = wanted
    return out


def _inverse(mode: str, channel: str, quaternion: bool, target: tuple[float, ...], below: tuple[float, ...],
             weight: float) -> tuple[float, ...]:
    """The layer value that blends with ``below`` at ``weight`` into ``target``."""
    if mode == "OVERRIDE":
        if channel == "rotation" and quaternion and sum(t * b for t, b in zip(target, below, strict=True)) < 0.0:
            target = tuple(-t for t in target)  # the same rotation, on the side the blend reaches straight
        return tuple((t - (1.0 - weight) * b) / weight for t, b in zip(target, below, strict=True))
    if channel == "scale":
        out: list[float] = []
        for t, b in zip(target, below, strict=True):
            ratio = t / b if b != 0.0 else math.nan
            try:
                if not finite(ratio) or (ratio <= 0.0 and weight != 1.0):
                    raise OverflowError
                out.append(ratio ** (1.0 / weight))
            except OverflowError:
                raise ValueError(f"an ADDITIVE layer cannot scale {b:g} to {t:g} at weight {weight:g}") from None
        return tuple(out)
    if channel == "rotation" and quaternion:
        delta = _product(_conjugate(_unit(below)), _unit(target))
        half = math.atan2(math.sqrt(sum(c * c for c in delta[1:])), abs(delta[0]))
        if half > math.pi * weight + 1e-9:  # the NLA raises the key to the weight: a half-turn of pi at most
            raise ValueError(f"an ADDITIVE layer at weight {weight:g} turns at most {math.degrees(2 * math.pi * weight):.0f} "
                             f"degrees, not {math.degrees(2 * half):.1f}: raise its weight")
        return _power(delta, 1.0 / weight)
    return tuple((t - b) / weight for t, b in zip(target, below, strict=True))


# Quaternion arithmetic in doubles: mathutils works in floats, and its axis-angle of a small turn
# (acos of a w near 1) is off by ~3e-4 radians, more than a key may miss by.
def _unit(q: Sequence[float]) -> tuple[float, ...]:
    size = math.sqrt(sum(c * c for c in q))
    if size == 0.0:
        raise ValueError("a rotation quaternion of length 0 is no rotation")
    return tuple(c / size for c in q)


def _conjugate(q: Sequence[float]) -> tuple[float, ...]:
    return (q[0], -q[1], -q[2], -q[3])


def _product(a: Sequence[float], b: Sequence[float]) -> tuple[float, ...]:
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw)


def _power(q: Sequence[float], exponent: float) -> tuple[float, ...]:
    """The unit quaternion ``q``'s turn scaled by ``exponent``, the short way round."""
    w, x, y, z = q if q[0] >= 0.0 else tuple(-c for c in q)
    if exponent == 1.0:
        return (w, x, y, z)
    sine = math.sqrt(x * x + y * y + z * z)
    if sine < 1e-12:
        return _IDENTITY
    half = math.atan2(sine, w) * exponent
    scale = math.sin(half) / sine
    return (math.cos(half), x * scale, y * scale, z * scale)


def _slot(layer: _Layer, obj: bpy.types.Object) -> bpy.types.ActionSlot:
    return layer.strip.action_slot or _pose.action_slot(layer.action, obj)


def _curve(bag: Any, name: str, prop: str, index: int) -> Any:
    path = _pose.bone_path(name, prop)
    curve = bag.fcurves.find(path, index=index)
    if curve is None:
        curve = bag.fcurves.new(path, index=index)
        group = bag.groups.get(name) or bag.groups.new(name)
        curve.group = group
    return curve


@returns("layer", "frame", "bones", "channels", "error")
def key(obj: bpy.types.Object, layer: str, frame: float, pose: Mapping[str, Mapping[str, Sequence[float]]] | None = None,
        *, bones: Sequence[str] | None = None) -> dict[str, Any]:
    """
    Key a pose into ``layer`` at ``frame`` so the layers up to and including it play that pose
    there; layers above still apply on top, as in Maya.

    :param pose: {bone: {"location", "rotation", "scale"}}, any of the three; rotation is a
        quaternion (w, x, y, z) or Euler angles in the bone's own mode. Default: the pose bones'
        current values (of ``bones``, else the layer's mask, else every bone).
    :param bones: Only these bones of ``pose``.
    :return: {"layer", "frame", "bones", "channels", "error" (largest difference between the
        pose asked for and the one the layers now play)}.
    """
    obj = _pose.armature(obj, "obj")
    frame = _check_frame(frame)
    stack, target_layer = _find(obj, layer)
    if target_layer.track.lock:
        raise ValueError(f"layer {target_layer.name!r} is locked")
    if target_layer.record.get("mute"):
        raise ValueError(f"layer {target_layer.name!r} is muted: a key in it would not show")
    weight = _weight_at(target_layer.strip, frame)
    if weight <= 0.0:
        raise ValueError(f"layer {target_layer.name!r} has weight {weight:g} at frame {frame:g}: a key would not show")
    mask = target_layer.bones
    wanted = _target(obj, pose, None if bones is None else _check_bones(obj, bones), mask)
    if mask is not None:
        outside = [n for n in wanted if n not in mask]
        if outside:
            raise ValueError(f"layer {target_layer.name!r} keys only {', '.join(mask)}, not {', '.join(outside)}")
    pose_bones = _pose.pose(obj).bones
    props = {name: _rotation_prop(pose_bones[name]) for name in wanted}
    for name, values in wanted.items():
        for channel, value in values.items():
            size = 4 if channel == "rotation" and props[name] == "rotation_quaternion" else 3
            if len(value) != size:
                raise ValueError(f"{name}.{channel} needs {size} numbers, not {len(value)}")
    position = stack.index(target_layer)
    below_layer = stack[position - 1] if position > 0 else None
    with _scene_frame(obj):
        if below_layer is None:  # Base: nothing below but the NLA's starting values
            below = {name: {"location": (0.0, 0.0, 0.0), "scale": (1.0, 1.0, 1.0),
                            "rotation": _IDENTITY if props[name] == "rotation_quaternion" else (0.0, 0.0, 0.0)}
                     for name in wanted}
        else:
            with _playing(stack, below_layer):
                below = _pose_at(obj, frame, list(wanted))
        solved: list[tuple[str, str, tuple[float, ...]]] = []  # every value solved before any is written
        for name, values in wanted.items():
            for channel, value in values.items():
                quaternion = channel == "rotation" and props[name] == "rotation_quaternion"
                try:
                    found = _inverse(target_layer.mode, channel, quaternion, value, below[name][channel], weight)
                except ValueError as ex:
                    raise ValueError(f"{name}.{channel}: {ex}") from None
                solved.append((name, props[name] if channel == "rotation" else channel, found))
        bag = _pose.channelbag(target_layer.action, _slot(target_layer, obj), create=True)
        channels = 0
        for name, prop, found in solved:
            for index, component in enumerate(found):
                _pose.write_keys(_curve(bag, name, prop, index), [frame], [component])
                channels += 1
        _sync(target_layer)
        with _playing(stack, target_layer):
            played = _pose_at(obj, frame, list(wanted))
    error = 0.0
    for name, values in wanted.items():
        for channel, value in values.items():
            got = played[name][channel]
            if channel == "rotation" and props[name] == "rotation_quaternion":
                turn = _product(_conjugate(_unit(value)), _unit(got))
                error = max(error, 2.0 * math.atan2(math.sqrt(sum(c * c for c in turn[1:])), abs(turn[0])))
            else:
                error = max(error, *(abs(g - v) for g, v in zip(got, value, strict=True)))
    return {"layer": target_layer.name, "frame": frame, "bones": len(wanted), "channels": channels, "error": error}


def set_weight(obj: bpy.types.Object, layer: str, weight: float, *, frame: float | None = None) -> None:
    """
    A layer's weight: flat (``frame`` None; drops keyed weights) or keyed at ``frame`` (the first
    key replaces a flat weight).
    """
    obj = _pose.armature(obj, "obj")
    weight = _check_weight(weight)
    _, found = _find(obj, layer)
    if frame is None:
        _set_flat(found.strip, weight)
        found.record["weight_keyed"] = False
    else:
        at = _check_frame(frame)
        curve = _influence(found.strip)
        if not found.record.get("weight_keyed"):
            curve.keyframe_points.clear()
        _pose.write_keys(curve, [at], [weight])
        found.record["weight_keyed"] = True
    _save(found)


def _paths(obj: bpy.types.Object) -> dict[str, tuple[str, str]]:
    """F-curve path to (bone, channel) for every transform of the armature's pose bones."""
    return {_pose.bone_path(bone.name, prop): (bone.name, channel)
            for bone in _pose.pose(obj).bones for prop, channel in _TRANSFORMS.items()}


def _channels(bag: Any, paths: Mapping[str, tuple[str, str]]) -> dict[str, set[str]]:
    """{bone: channels} that ``bag``'s F-curves move."""
    out: dict[str, set[str]] = {}
    for curve in () if bag is None else bag.fcurves:
        found = paths.get(curve.data_path)
        if found is not None:
            out.setdefault(found[0], set()).add(found[1])
    return out


def _times(curve: Any) -> list[float]:
    points = curve.keyframe_points
    co = np.zeros(len(points) * 2, dtype=np.float64)
    if len(points):
        points.foreach_get("co", co)
    return co[0::2].tolist()


def _key_frames(layer: _Layer, obj: bpy.types.Object) -> set[float]:
    """The frames of the layer's keys, and of its keyed weight."""
    bag = _pose.channelbag(layer.action, _slot(layer, obj))
    curves = [] if bag is None else list(bag.fcurves)
    if layer.record.get("weight_keyed"):
        curves.append(_influence(layer.strip))
    return {round(t, 4) for curve in curves for t in _times(curve)}


def _sampled(keys: set[float], step: float, keep_keys: bool) -> list[float]:
    """Every ``step`` frames from the first key to the last (the last always in), or the keys only."""
    if not keys or keep_keys:
        return sorted(keys)
    low, high = min(keys), max(keys)
    count = math.floor((high - low) / step + 1e-6) + 1  # counted before a list of them is built
    if count > _pose.MAX_FRAMES:
        raise ValueError(f"{count} frames to sample is too many (at most {_pose.MAX_FRAMES}): raise step")
    frames = [low + i * step for i in range(count)]
    if frames[-1] < high - 1e-4:
        frames.append(high)
    return frames


def _default(channel: str, quaternion: bool) -> tuple[float, ...]:
    if channel == "location":
        return (0.0, 0.0, 0.0)
    if channel == "scale":
        return (1.0, 1.0, 1.0)
    return _IDENTITY if quaternion else (0.0, 0.0, 0.0)


def _choose(obj: bpy.types.Object, stack: Sequence[_Layer], names: object) -> list[_Layer]:
    """The layers ``names`` asks for (None: those that play), bottom first, checked to be adjacent."""
    if names is None:
        chosen = [layer for layer in stack if not layer.track.mute]
    else:
        if isinstance(names, (str, bytes)) or not isinstance(names, Sequence):
            raise TypeError(f"layers must be a list of layer names, not {type(names).__name__}")
        wanted = [str(n) for n in names]
        unknown = [n for n in wanted if all(layer.name != n for layer in stack)]
        if unknown:
            raise ValueError(f"{obj.name!r} has no layers {', '.join(unknown)} "
                             f"(layers: {', '.join(layer.name for layer in stack)})")
        chosen = [layer for layer in stack if layer.name in wanted]
    if not chosen:
        raise ValueError(f"{obj.name!r} has no layers to merge (every layer is muted)")
    first, last = _index(stack, chosen[0]), _index(stack, chosen[-1])
    between = [layer.name for layer in stack[first:last + 1]
               if not layer.track.mute and all(layer is not c for c in chosen)]
    if between:
        raise ValueError(f"the layers to merge must be adjacent: {', '.join(between)} plays between them; "
                         "merge it too or mute it")
    return chosen


def _layer_owner(action: bpy.types.Action) -> bpy.types.Object | None:
    """The object whose NLA plays ``action``, if any."""
    for obj in bpy.data.objects:
        animation = obj.animation_data
        if animation is not None and any(strip.action == action for track in animation.nla_tracks
                                         for strip in track.strips):
            return obj
    return None


def merge(obj: bpy.types.Object, layers: Sequence[str] | None = None, *, name: str | None = None, step: float = 1,
          keep_keys: bool = False) -> bpy.types.Action:
    """
    Bake what layers play into one layer, in place of the lowest of them (keeping its name and mode;
    weight 1). Merging every layer leaves no layers: the result is the armature's active action, as
    an engine export wants it.

    The layers below the merged ones play while it samples, the others are muted; the result is
    keyed through the lowest layer's blend over what is below, as ``key`` does, so the stack plays
    the same at every sampled frame. It samples from the first key of these layers (merged or
    below) to their last. Bone transforms are baked; the lowest layer's other F-curves
    stay. Its action takes the keys (a copy, when something else uses it); the other layers'
    actions go when nothing else uses them.

    :param layers: Names of adjacent layers (muted ones between may be left out). Default: every
        layer that plays.
    :param name: A new name for the merged action (default: the lowest layer's action's name).
    :param step: Sample every ``step`` frames.
    :param keep_keys: Sample only at the frames those layers have keys on (Maya's smart bake).
    :return: The merged action.
    """
    obj = _pose.armature(obj, "obj")
    stack = _stack(obj)
    if not stack:
        raise ValueError(f"{obj.name!r} has no layers to merge")
    chosen = _choose(obj, stack, layers)
    if name is not None:
        name = _check_name(name)
    if isinstance(step, bool) or not isinstance(step, (int, float)) or not (finite(step) and step > 0):  # pyright: ignore[reportUnnecessaryIsInstance] (MCP callers send any JSON type)
        raise ValueError(f"step must be a positive number of frames, not {shown(step)}")
    if not isinstance(cast(object, keep_keys), bool):
        raise TypeError(f"keep_keys must be true or false, not {keep_keys!r}")
    lowest, low = chosen[0], _index(stack, chosen[0])
    paths = _paths(obj)
    channels: dict[str, set[str]] = {}
    for layer in chosen:
        for bone, found in _channels(_pose.channelbag(layer.action, _slot(layer, obj)), paths).items():
            channels.setdefault(bone, set()).update(found)
    pose_bones = _pose.pose(obj).bones
    props = {bone: _rotation_prop(pose_bones[bone]) for bone in channels}
    keys: set[float] = set()  # where what is below changes too: an OVERRIDE under weight 1 blends with it
    for layer in stack[:_index(stack, chosen[-1]) + 1]:
        if any(layer is c for c in chosen) or not layer.track.mute:
            keys |= _key_frames(layer, obj)
    frames = _sampled(keys, float(step), keep_keys)
    names = sorted(channels)

    muted = [layer.track.mute if i < low else all(layer is not c for c in chosen) for i, layer in enumerate(stack)]
    targets: list[dict[str, dict[str, tuple[float, ...]]]] = []
    belows: list[dict[str, dict[str, tuple[float, ...]]]] = []
    with _scene_frame(obj):
        with _mutes(stack, muted):
            targets = [_pose_at(obj, frame, names) for frame in frames]
        if low > 0:
            with _mutes(stack, [layer.track.mute or i >= low for i, layer in enumerate(stack)]):
                belows = [_pose_at(obj, frame, names) for frame in frames]
    series: dict[tuple[str, str], list[tuple[float, ...]]] = {}
    for i, target in enumerate(targets):
        for bone in names:
            for channel in sorted(channels[bone]):
                quaternion = channel == "rotation" and props[bone] == "rotation_quaternion"
                below = belows[i][bone][channel] if belows else _default(channel, quaternion)
                try:
                    value = _inverse(lowest.mode, channel, quaternion, target[bone][channel], below, 1.0)
                except ValueError as ex:
                    raise ValueError(f"{bone}.{channel} at frame {frames[i]:g}: {ex}") from None
                done = series.setdefault((bone, channel), [])
                if quaternion and done and sum(a * b for a, b in zip(value, done[-1], strict=True)) < 0.0:
                    value = tuple(-v for v in value)  # the same rotation (weight 1), without a flip between keys
                done.append(value)

    animation = obj.animation_data
    assert animation is not None
    slot = _slot(lowest, obj)
    action = lowest.action
    if action.users - int(action.use_fake_user) > 1:  # something else plays it: bake into a copy
        action = action.copy()
        assert isinstance(action, bpy.types.Action)
        copied = next((s for s in action.slots if s.identifier == slot.identifier), None)
        assert copied is not None
        lowest.strip.action = action
        lowest.strip.action_slot = copied
        if _layer_owner(lowest.action) is None:
            del lowest.action[_RECORD]
        lowest.action, slot = action, copied
    bag = _pose.channelbag(action, slot, create=True)
    for curve in list(bag.fcurves):
        found = paths.get(curve.data_path)
        if found is not None and found[1] in channels.get(found[0], ()):
            bag.fcurves.remove(curve)
    for (bone, channel), values in series.items():
        prop = props[bone] if channel == "rotation" else channel
        for index in range(len(values[0])):
            _pose.write_keys(_curve(bag, bone, prop, index), frames, [v[index] for v in values])
    if name is not None:
        action.name = name
    for layer in chosen[1:]:
        animation.nla_tracks.remove(layer.track)
        if layer.action.users == 0:
            bpy.data.actions.remove(layer.action)
    if len(chosen) == len(stack):
        del action[_RECORD]
        animation.nla_tracks.remove(lowest.track)
        animation.action = action
        animation.action_slot = slot
        return action
    lowest.record = {"layer": lowest.name, "mode": lowest.mode, "mute": False,
                     "solo": any(bool(layer.record.get("solo")) for layer in chosen)}
    _save(lowest)
    _sync(lowest)
    _set_flat(lowest.strip, 1.0)
    _apply_mutes([layer for layer in stack if all(layer is not c for c in chosen[1:])])
    return action


def extract(obj: bpy.types.Object, take: bpy.types.Action | str, *, name: str, mode: str = "ADDITIVE",
            frames: Sequence[float] | None = None) -> str:
    """
    A new layer, on top, that turns what the layers play into ``take`` at ``frames``: keyed with
    ``key`` at each, on the bones and channels ``take`` animates.

    :param take: An action (or its name) animating this armature, such as an edited copy of Base.
    :param frames: The frames to key (default: every whole frame of ``take``'s keys).
    :return: The layer's name.
    """
    obj = _pose.armature(obj, "obj")
    if isinstance(take, str):
        found = bpy.data.actions.get(take)
        if found is None:
            raise ValueError(f"no action {take!r}")
        take = found
    take = _pose.check_action(take)
    name, mode = _check_name(name), _check_mode(mode)
    if any(layer.name == name for layer in _stack(obj)):
        raise ValueError(f"{obj.name!r} already has a layer {name!r}")
    bag = _pose.channelbag(take, _pose.action_slot(take, obj))
    channels = _channels(bag, _paths(obj))
    if not channels:
        raise ValueError(f"action {take.name!r} moves no bone of {obj.name!r}")
    if frames is None:
        keys = [t for curve in bag.fcurves for t in _times(curve)]
        first, last = math.floor(min(keys)), math.ceil(max(keys))
        if last - first >= _pose.MAX_FRAMES:  # counted before a list of them is built
            raise ValueError(f"{last - first + 1} frames to key is too many (at most {_pose.MAX_FRAMES}): pass frames")
        sampled = [float(f) for f in range(first, last + 1)]
    else:
        if isinstance(frames, (str, bytes)) or not isinstance(frames, Sequence):  # pyright: ignore[reportUnnecessaryIsInstance] (MCP callers send any JSON type)
            raise TypeError(f"frames must be a list of frame numbers, not {type(frames).__name__}")
        sampled = sorted({_check_frame(f) for f in frames})
        if not sampled:
            raise ValueError("frames is empty: give the frames to key")
    if len(sampled) > _pose.MAX_FRAMES:
        raise ValueError(f"{len(sampled)} frames to key is too many (at most {_pose.MAX_FRAMES})")
    pose_bones = _pose.pose(obj).bones
    for bone in channels:
        _ = _rotation_prop(pose_bones[bone])
    names = sorted(channels)
    with _scene_frame(obj), _pose.playing(obj, take):
        played = [_pose_at(obj, frame, names) for frame in sampled]
    poses = [{bone: {channel: pose[bone][channel] for channel in channels[bone]} for bone in names} for pose in played]
    animation = obj.animation_data
    previous = None if animation is None else animation.action  # the active action, when Base is not in yet
    pushed = not _tracks(obj)[0]
    _ = add_layer(obj, name, mode=mode)
    try:
        for frame, pose in zip(sampled, poses, strict=True):
            _ = key(obj, name, frame, pose)
    except BaseException:
        remove_layer(obj, name)
        if pushed:  # as it was: no layers, and the same active action
            remove_layer(obj, BASE)
            animation = obj.animation_data
            assert animation is not None
            made = animation.action
            if previous is None and made is not None:
                animation.action = None
                if made.users == 0:
                    bpy.data.actions.remove(made)
        raise
    return name


def layer_of(action: bpy.types.Action) -> str | None:
    """The layer ``action`` holds (Base or another) as its record says, copies included; else None."""
    record = _record(action)
    return None if record is None else str(record["layer"])


def unmerged(action: bpy.types.Action, armature: bpy.types.Object) -> str | None:
    """
    Why exporting ``action`` as a take of ``armature`` would not ship what plays, or None: it holds
    a layer's keys (a layer over another, or a copy of one), or it is the armature's Base under NLA
    tracks that play. Either way it wants ``merge`` first.
    """
    record = _record(action)
    if record is None:
        return None
    if record["layer"] != BASE:
        owner = _layer_owner(action)
        what = (f"an animation layer of {owner.name!r}" if owner is not None
                else f"a copy of animation layer {record['layer']!r}")
        return f"{action.name!r} is {what}: merge it with agent.anim_layers.merge first"
    animation = armature.animation_data
    tracks = [] if animation is None else list(animation.nla_tracks)
    if not any(strip.action == action for track in tracks for strip in track.strips):
        return None  # not this armature's Base: it plays here as it is
    playing = [track.name for track in tracks
               if not track.mute and all(strip.action != action for strip in track.strips)]
    if not playing:
        return None
    return (f"{action.name!r} is the {BASE} layer of {armature.name!r}, under tracks that play "
            f"({', '.join(playing)}): merge them with agent.anim_layers.merge first")
