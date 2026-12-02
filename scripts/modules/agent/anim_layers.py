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
"""

from __future__ import annotations

import math
from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Literal, cast

import bpy
from mathutils import Quaternion

from .mocap import _pose

__all__ = (
    "BASE",
    "MODES",
    "add_layer",
    "evaluate",
    "key",
    "layers",
    "remove_layer",
    "set_layer",
    "set_weight",
)

#: Layer blend modes: OVERRIDE replaces what is below (by its weight), ADDITIVE adds to it.
MODES: tuple[str, ...] = ("OVERRIDE", "ADDITIVE")
#: The bottom layer, holding the armature's own animation.
BASE = "Base"
_BLEND: dict[str, Literal['REPLACE', 'COMBINE']] = {"OVERRIDE": 'REPLACE', "ADDITIVE": 'COMBINE'}
#: The record on a layer's action.
_RECORD = "agent_anim_layer"
_IDENTITY = (1.0, 0.0, 0.0, 0.0)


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
    stack = _stack(obj) if found else [_push_base(obj)]
    if any(layer.name == name for layer in stack):
        raise ValueError(f"{obj.name!r} already has a layer {name!r}")
    position = len(stack) if index is None else index
    if isinstance(position, bool) or not isinstance(position, int) or not 1 <= position <= len(stack):  # pyright: ignore[reportUnnecessaryIsInstance] (MCP callers send any JSON type)
        raise ValueError(f"index must be 1 to {len(stack)} (above Base), not {index!r}")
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
    if mode is not None:
        layer.record["mode"] = _check_mode(mode)
        layer.strip.blend_type = _BLEND[layer.record["mode"]]
    if weight is not None:
        _set_flat(layer.strip, _check_weight(weight))
        layer.record["weight_keyed"] = False
    for key, value in (("mute", mute), ("solo", solo)):
        if value is not None:
            if not isinstance(value, bool):  # pyright: ignore[reportUnnecessaryIsInstance] (MCP callers send any JSON type)
                raise TypeError(f"{key} must be true or false, not {value!r}")
            layer.record[key] = value
    if lock is not None:
        layer.track.lock = bool(lock)
    if bones is not None:
        mask = _check_bones(obj, bones)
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
        bone.scale = (1.0, 1.0, 1.0)


@contextmanager
def _playing(stack: Sequence[_Layer], upto: _Layer | None) -> Generator[None]:
    """Only the layers up to ``upto`` (all with None) play, mutes as they were afterwards."""
    saved = [layer.track.mute for layer in stack]
    try:
        if upto is not None:
            above = False
            for layer in stack:
                if above:
                    layer.track.mute = True
                above = above or layer is upto
        yield
    finally:
        for layer, muted in zip(stack, saved, strict=True):
            layer.track.mute = muted


def _pose_at(obj: bpy.types.Object, frame: float, names: Sequence[str]) -> dict[str, dict[str, tuple[float, ...]]]:
    """The pose of ``names`` the animation gives at ``frame`` (the scene left on that frame)."""
    pose = _pose.pose(obj)
    bones = [pose.bones[n] for n in names]
    _reset(bones)
    whole = math.floor(frame)
    bpy.context.scene.frame_set(whole, subframe=frame - whole)
    return {bone.name: _read(bone) for bone in bones}


def _check_frame(frame: object) -> float:
    if isinstance(frame, bool) or not isinstance(frame, (int, float)) or not math.isfinite(frame):
        raise TypeError(f"frame must be a number, not {frame!r}")
    return float(frame)


@contextmanager
def _scene_frame() -> Generator[None]:
    scene = bpy.context.scene
    current, subframe = scene.frame_current, scene.frame_subframe
    try:
        yield
    finally:
        scene.frame_set(current, subframe=subframe)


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
    with _scene_frame(), _playing(stack, limit):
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
            wanted[channel] = tuple(float(v) for v in cast(Sequence[float], value))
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
            if not math.isfinite(ratio) or (ratio <= 0.0 and weight != 1.0):
                raise ValueError(f"an ADDITIVE layer cannot scale {b:g} to {t:g} at weight {weight:g}")
            out.append(ratio ** (1.0 / weight))
        return tuple(out)
    if channel == "rotation" and quaternion:
        lower = Quaternion(below).normalized()
        delta = lower.inverted() @ Quaternion(target).normalized()
        if delta.w < 0.0:
            delta.negate()
        axis, angle = delta.to_axis_angle()
        return _wxyz(Quaternion(axis, angle / weight))
    return tuple((t - b) / weight for t, b in zip(target, below, strict=True))


def _curve(bag: Any, name: str, prop: str, index: int) -> Any:
    path = _pose.bone_path(name, prop)
    curve = bag.fcurves.find(path, index=index)
    if curve is None:
        curve = bag.fcurves.new(path, index=index)
        group = bag.groups.get(name) or bag.groups.new(name)
        curve.group = group
    return curve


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
    position = stack.index(target_layer)
    below_layer = stack[position - 1] if position > 0 else None
    with _scene_frame():
        if below_layer is None:  # Base: nothing below but the NLA's starting values
            below = {name: {"location": (0.0, 0.0, 0.0), "scale": (1.0, 1.0, 1.0),
                            "rotation": _IDENTITY if props[name] == "rotation_quaternion" else (0.0, 0.0, 0.0)}
                     for name in wanted}
        else:
            with _playing(stack, below_layer):
                below = _pose_at(obj, frame, list(wanted))
        slot = target_layer.strip.action_slot or _pose.action_slot(target_layer.action, obj)
        bag = _pose.channelbag(target_layer.action, slot, create=True)
        channels = 0
        for name, values in wanted.items():
            for channel, value in values.items():
                quaternion = props[name] == "rotation_quaternion"
                size = 4 if channel == "rotation" and quaternion else 3
                if len(value) != size:
                    raise ValueError(f"{name}.{channel} needs {size} numbers, not {len(value)}")
                solved = _inverse(target_layer.mode, channel, quaternion, value, below[name][channel], weight)
                prop = props[name] if channel == "rotation" else channel
                for index, component in enumerate(solved):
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
                error = max(error, Quaternion(got).rotation_difference(Quaternion(value)).angle)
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
