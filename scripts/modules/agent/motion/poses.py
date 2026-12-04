# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Poses as data and as pose assets: save an armature's pose as a one-frame action in Blender's
pose-library format, read one back, and move the armature towards one (part way, on some bones,
or mirrored left to right).

A pose is ``{bone: {"location": (x, y, z), "rotation": ..., "scale": (x, y, z)}}``, the format
``anim_layers`` uses: each bone's own (parent-relative) channels; rotation a quaternion (w, x, y,
z), Euler angles (x, y, z) in the bone's rotation order, or (angle, x, y, z) for an axis-angle
bone. A bone may give only some channels.
"""

from __future__ import annotations

__all__ = (
    "apply_pose",
    "pose",
    "save_pose",
)

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, cast

import bpy
from mathutils import Euler, Matrix, Quaternion, Vector

from .._numbers import finite, shown
from .._result import returns
from ..mocap import _pose
from ..schema import suggest

Channels = dict[str, tuple[float, ...]]
Pose = dict[str, Channels]

CHANNELS: tuple[str, ...] = ("location", "rotation", "scale")
_PATH = re.compile(r'^pose\.bones\["((?:[^"\\]|\\.)*)"\]\.(location|rotation_quaternion|rotation_euler|'
                   r'rotation_axis_angle|scale)$')
_ESCAPED = re.compile(r"\\(.)")
_MIRROR = Matrix.Diagonal((-1.0, 1.0, 1.0, 1.0))


@dataclass
class Transform:
    """A bone's channels as values, parent-relative as the pose bone holds them."""

    location: Vector
    rotation: Quaternion
    scale: Vector


def rest() -> Transform:
    """The rest pose's channels."""
    return Transform(Vector((0.0, 0.0, 0.0)), Quaternion(), Vector((1.0, 1.0, 1.0)))


def euler_order(bone: bpy.types.PoseBone) -> _pose.EulerOrder:
    """The bone's Euler order (XYZ for a quaternion or axis-angle bone)."""
    mode = bone.rotation_mode
    return 'XYZ' if mode in ('QUATERNION', 'AXIS_ANGLE') else mode


def rotation_prop(bone: bpy.types.PoseBone) -> str:
    """The pose bone property its rotation mode keeps the rotation in."""
    if bone.rotation_mode == 'QUATERNION':
        return "rotation_quaternion"
    if bone.rotation_mode == 'AXIS_ANGLE':
        return "rotation_axis_angle"
    return "rotation_euler"


def rotation_values(bone: bpy.types.PoseBone) -> tuple[float, ...]:
    """The bone's rotation now, in its rotation mode."""
    if bone.rotation_mode == 'QUATERNION':
        q = bone.rotation_quaternion
        return (q.w, q.x, q.y, q.z)
    if bone.rotation_mode == 'AXIS_ANGLE':
        values = [0.0] * 4
        bone.rotation_axis_angle.foreach_get(values)
        return tuple(values)
    euler = bone.rotation_euler
    return (euler.x, euler.y, euler.z)


def read(bone: bpy.types.PoseBone) -> Channels:
    """The pose bone's channels now."""
    return {"location": _pose.xyz(bone.location), "rotation": rotation_values(bone), "scale": _pose.xyz(bone.scale)}


def to_quaternion(bone: bpy.types.PoseBone, rotation: Sequence[float]) -> Quaternion:
    """``rotation``, as a pose gives it for ``bone``, as a unit quaternion."""
    if len(rotation) == 3:
        return Euler(rotation, euler_order(bone)).to_quaternion()
    if bone.rotation_mode == 'AXIS_ANGLE':
        angle, x, y, z = rotation
        axis = Vector((x, y, z))
        return Quaternion(axis.normalized(), angle) if axis.length > 1e-12 else Quaternion()
    q = Quaternion(rotation)
    return q.normalized() if q.magnitude > 1e-12 else Quaternion()


def from_quaternion(bone: bpy.types.PoseBone, rotation: Quaternion, near: Sequence[float] | None = None
                    ) -> tuple[float, ...]:
    """``rotation`` in ``bone``'s rotation mode (Euler angles the nearest to ``near``, and an
    axis-angle on ``near``'s side of its axis and angle, if given: values that interpolate
    channel by channel the short way)."""
    if bone.rotation_mode == 'QUATERNION':
        return (rotation.w, rotation.x, rotation.y, rotation.z)
    if bone.rotation_mode == 'AXIS_ANGLE':
        axis, angle = rotation.to_axis_angle()
        if near is not None and len(near) == 4 and Vector(near[1:]).length > 1e-9:
            before = Vector(near[1:]).normalized()
            if abs(angle) < 1e-9:
                axis = before  # no turn: any axis, so the one before
            elif axis.dot(before) < 0.0:
                axis, angle = -axis, -angle
            angle += math.tau * round((near[0] - angle) / math.tau)
        return (angle, axis.x, axis.y, axis.z)
    order = euler_order(bone)
    if near is not None and len(near) == 3:
        euler = rotation.to_euler(order, Euler(near, order))
    else:
        euler = rotation.to_euler(order)
    return (euler.x, euler.y, euler.z)


def transform(bone: bpy.types.PoseBone, channels: Mapping[str, Sequence[float]], base: Transform | None = None
              ) -> Transform:
    """``channels`` as values; those not given from ``base`` (default the rest pose)."""
    under = base if base is not None else rest()
    return Transform(
        Vector(channels["location"]) if "location" in channels else under.location.copy(),
        to_quaternion(bone, channels["rotation"]) if "rotation" in channels else under.rotation.copy(),
        Vector(channels["scale"]) if "scale" in channels else under.scale.copy(),
    )


def channels_of(bone: bpy.types.PoseBone, value: Transform, given: Sequence[str] = CHANNELS,
                near: Sequence[float] | None = None) -> Channels:
    """``value``'s channels named in ``given``, rotation in ``bone``'s rotation mode."""
    out: Channels = {}
    if "location" in given:
        out["location"] = _pose.xyz(value.location)
    if "rotation" in given:
        out["rotation"] = from_quaternion(bone, value.rotation, near)
    if "scale" in given:
        out["scale"] = _pose.xyz(value.scale)
    return out


def blend_rotation(a: Quaternion, b: Quaternion, t: float) -> Quaternion:
    """
    From ``a`` towards ``b`` by ``t`` along the shorter arc; outside 0..1 the turn carries on
    along the same arc (before ``a``, or past ``b``).
    """
    if a.dot(b) < 0.0:
        b = Quaternion((-b.w, -b.x, -b.y, -b.z))
    axis, angle = (a.inverted() @ b).normalized().to_axis_angle()
    return (a @ Quaternion(axis, angle * t)).normalized()


def blend(a: Transform, b: Transform, t: float) -> Transform:
    """From ``a`` towards ``b`` by ``t``: locations and scales linearly, rotations spherically."""
    return Transform(a.location.lerp(b.location, t), blend_rotation(a.rotation, b.rotation, t),
                     a.scale.lerp(b.scale, t))


def check_name(name: object, arg: str = "name") -> str:
    """``name`` as a non-empty string."""
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"{arg} must be a non-empty string, not {name!r}")
    return name


def check_bones(obj: bpy.types.Object, bones: object) -> list[str] | None:
    """``bones`` as a list of the armature's bone names (None stays None)."""
    if bones is None:
        return None
    if isinstance(bones, (str, bytes)) or not isinstance(bones, Sequence):
        raise TypeError(f"bones must be a list of bone names, not {bones!r}")
    pose_bones = _pose.pose(obj).bones
    names: list[str] = []
    for name in bones:
        if not isinstance(name, str) or pose_bones.get(name) is None:
            raise ValueError(f"bones: {obj.name!r} has no bone {name!r}{suggest(str(name), [b.name for b in pose_bones])}")
        names.append(name)
    return names


def check_pose(obj: bpy.types.Object, value: object, arg: str = "pose") -> Pose:
    """A pose dict checked against the armature: its bones, known channels, finite numbers of the right count."""
    if not isinstance(value, Mapping):
        raise TypeError(f"{arg} must map bone names to {{location, rotation, scale}}, not {type(value).__name__}")
    pose_bones = _pose.pose(obj).bones
    out: Pose = {}
    for name, channels in cast(Mapping[object, object], value).items():
        if not isinstance(name, str) or pose_bones.get(name) is None:
            raise ValueError(f"{arg}: {obj.name!r} has no bone {name!r}{suggest(str(name), [b.name for b in pose_bones])}")
        if not isinstance(channels, Mapping):
            raise TypeError(f"{arg}: the pose of {name!r} must be {{location, rotation, scale}}, "
                            f"not {type(channels).__name__}")
        given = cast(Mapping[object, object], channels)
        unknown = sorted(str(c) for c in given if c not in CHANNELS)
        if unknown:
            raise ValueError(f"{arg}: unknown channels for {name!r}: {', '.join(unknown)} (known: {', '.join(CHANNELS)})")
        checked: Channels = {}
        for channel, numbers in given.items():
            assert isinstance(channel, str)
            if isinstance(numbers, (str, bytes)) or not isinstance(numbers, Sequence):
                raise TypeError(f"{arg}: {name}.{channel} must be numbers, not {numbers!r}")
            items = numbers
            if not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in items):
                raise TypeError(f"{arg}: {name}.{channel} must be numbers, not {numbers!r}")
            # An int too large to be a float (10**400) is refused below as inf would be.
            floats = tuple(float(cast(float, v)) if finite(cast(float, v)) else math.inf for v in items)
            sizes = (3, 4) if channel == "rotation" else (3,)
            if len(floats) not in sizes or not all(finite(v) for v in floats):
                raise ValueError(f"{arg}: {name}.{channel} must be {' or '.join(map(str, sizes))} finite numbers, "
                                 f"not ({', '.join(shown(v) for v in items)})")
            if (channel == "rotation" and len(floats) == 4 and pose_bones[name].rotation_mode != 'AXIS_ANGLE'
                    and sum(v * v for v in floats) < 1e-12):
                raise ValueError(f"{arg}: {name}.rotation is a zero quaternion, which is no rotation")
            checked[channel] = floats
        out[name] = checked
    return out


def find_action(source: object, arg: str = "pose") -> bpy.types.Action:
    """``source`` (an action, or an action's name) as the action."""
    if isinstance(source, bpy.types.Action):
        return source
    if isinstance(source, str):
        found = bpy.data.actions.get(source)
        if found is None:
            raise ValueError(f"{arg}: no action {source!r}{suggest(source, [a.name for a in bpy.data.actions])}")
        return found
    raise TypeError(f"{arg} must be an action, an action's name or a pose dict, not {type(source).__name__}")


def resolve(obj: bpy.types.Object, source: object, arg: str = "pose") -> Pose:
    """A pose given as a dict, an action or an action's name, as a checked dict."""
    if isinstance(source, Mapping):
        return check_pose(obj, source, arg)
    action = find_action(source, arg)
    read = _read_action(obj, action)
    if not read:
        raise ValueError(f"{arg}: action {action.name!r} keys none of {obj.name!r}'s bones")
    return read


def _read_action(obj: bpy.types.Object, action: bpy.types.Action) -> Pose:
    bag = _pose.channelbag(action, _pose.action_slot(action, obj))
    if bag is None:
        return {}
    pose_bones = _pose.pose(obj).bones
    curves: dict[str, dict[str, dict[int, Any]]] = {}  # bone, property, index: F-curve
    for curve in bag.fcurves:
        match = _PATH.match(curve.data_path)
        if match is None:
            continue
        name = _ESCAPED.sub(r"\1", match.group(1))
        if pose_bones.get(name) is not None:
            curves.setdefault(name, {}).setdefault(match.group(2), {})[curve.array_index] = curve
    frames = [key.co.x for props in curves.values() for by_index in props.values() for curve in by_index.values()
              for key in curve.keyframe_points]
    if not frames:
        return {}
    frame = min(frames)
    out: Pose = {}
    for name, props in curves.items():
        bone = pose_bones[name]

        def values(prop: str, defaults: Sequence[float], props: dict[str, dict[int, Any]] = props) -> tuple[float, ...]:
            by_index = props[prop]
            return tuple(float(by_index[i].evaluate(frame)) if i in by_index else d for i, d in enumerate(defaults))

        channels: Channels = {}
        if "location" in props:
            channels["location"] = values("location", (0.0, 0.0, 0.0))
        mine = rotation_prop(bone)
        stored = mine if mine in props else next((p for p in _pose.ROTATION_PROPS if p in props), None)
        if stored == mine:
            channels["rotation"] = values(mine, (1.0, 0.0, 0.0, 0.0) if mine == "rotation_quaternion"
                                          else (0.0, 0.0, 1.0, 0.0) if mine == "rotation_axis_angle"
                                          else (0.0, 0.0, 0.0))
        elif stored == "rotation_quaternion":
            channels["rotation"] = from_quaternion(bone, to_quaternion_wxyz(values(stored, (1.0, 0.0, 0.0, 0.0))))
        elif stored == "rotation_euler":
            q = Euler(values(stored, (0.0, 0.0, 0.0)), euler_order(bone)).to_quaternion()
            channels["rotation"] = from_quaternion(bone, q)
        elif stored == "rotation_axis_angle":
            angle, x, y, z = values(stored, (0.0, 0.0, 1.0, 0.0))
            axis = Vector((x, y, z))
            channels["rotation"] = from_quaternion(bone, Quaternion(axis.normalized(), angle) if axis.length > 1e-12
                                                   else Quaternion())
        if "scale" in props:
            channels["scale"] = values("scale", (1.0, 1.0, 1.0))
        if channels:
            out[name] = channels
    return out


def to_quaternion_wxyz(values: Sequence[float]) -> Quaternion:
    """(w, x, y, z) as a unit quaternion (the identity for a zero one)."""
    q = Quaternion(values)
    return q.normalized() if q.magnitude > 1e-12 else Quaternion()


def save_pose(armature: bpy.types.Object, name: str, *, bones: Sequence[str] | None = None,
              asset: bool = True) -> bpy.types.Action:
    """
    The armature's current pose as a pose asset: a new action ``name`` keying each bone's
    location, rotation (in its rotation mode) and scale on frame 1 alone, as Blender's pose
    library stores a pose, in a slot named after the armature. It keeps a fake user, so saving the
    file keeps it; the armature's own animation is left alone.

    :param bones: The bones to keep (default all).
    :param asset: Mark the action as an asset, so the asset browser's pose library lists it.
    :return: The new action.
    :raises TypeError: For a non-armature, ``bones`` that is not a list, or an ``asset`` that is
        not True or False.
    :raises ValueError: For an empty name or an unknown bone.
    """
    obj = _pose.armature(armature, "armature")
    if not isinstance(cast(object, asset), bool):  # MCP callers send any JSON type
        raise TypeError(f"asset must be True or False, not {asset!r}")
    label = check_name(name)
    names = check_bones(obj, bones)
    pose_bones = _pose.pose(obj).bones
    chosen = [pose_bones[n] for n in names] if names is not None else list(pose_bones)
    action, slot = _pose.new_action(label, obj)
    try:
        bag = _pose.channelbag(action, slot, create=True)
        for bone in chosen:
            group = bag.groups.new(bone.name)
            for prop, numbers in (("location", _pose.xyz(bone.location)), (rotation_prop(bone), rotation_values(bone)),
                                  ("scale", _pose.xyz(bone.scale))):
                for index, value in enumerate(numbers):
                    curve = bag.fcurves.new(_pose.bone_path(bone.name, prop), index=index)
                    curve.group = group
                    _pose.write_keys(curve, [1.0], [value])
        action.use_fake_user = True
        if asset:
            action.asset_mark()
    except BaseException:
        bpy.data.actions.remove(action)
        raise
    return action


@returns(dynamic=True, nested={"*": ("location?", "rotation?", "scale?")})
def pose(armature: bpy.types.Object, source: str | bpy.types.Action) -> dict[str, Any]:
    """
    The pose an action holds at its first keyed frame (a pose asset's only frame):
    ``{bone: {"location", "rotation", "scale"}}`` for the armature's bones it keys (others are
    left out), with the channels it keys, rotation in each bone's rotation mode.

    :param source: The action, or its name.
    :raises TypeError: For a non-armature, or a source that is not an action or a name.
    :raises ValueError: For an unknown action name, or an action with several slots and none for
        the armature.
    """
    obj = _pose.armature(armature, "armature")
    return dict(_read_action(obj, find_action(source, "source")))


def partners(obj: bpy.types.Object) -> dict[str, str]:
    """
    Each bone's mirror image across the armature's X = 0 plane: the bone in the same humanoid slot
    on the other side (``mocap.character.characterize``), else the bone Blender's name flip gives
    (``.L``/``.R``, ``_l``/``_r``, ``Left``/``Right`` ...), else the bone itself.
    """
    from ..mocap import character

    names = [b.name for b in _pose.pose(obj).bones]
    out: dict[str, str] = {}
    try:
        found = character.characterize(obj)
    except ValueError:  # not a humanoid: names alone
        found = None
    if found is not None:
        for slot, chain in found.slots.items():
            parts = slot.split("_")
            if len(parts) < 2 or parts[1] not in ("l", "r"):
                continue
            other = "_".join([parts[0], "r" if parts[1] == "l" else "l", *parts[2:]])
            for mine, theirs in zip(chain, found.chain(other), strict=False):
                out[mine] = theirs
    present = set(names)
    for name in names:
        if name not in out:
            flipped = bpy.utils.flip_name(name)
            out[name] = flipped if flipped in present else name
    return out


def mirrored(obj: bpy.types.Object, target: Pose) -> Pose:
    """
    ``target`` mirrored across the armature's X = 0 plane: each bone's turn, as the armature sees
    it, given mirrored to its partner (``partners``), in the partner's own axes; bones keep the
    channels they gave.
    """
    pose_bones = _pose.pose(obj).bones
    pairs = partners(obj)
    out: Pose = {}
    for name, channels in target.items():
        bone, other = pose_bones[name], pose_bones[pairs.get(name, name)]
        value = transform(bone, channels)
        basis = Matrix.LocRotScale(_pose.xyz(value.location), value.rotation, _pose.xyz(value.scale))
        here, there = bone.bone.matrix_local, other.bone.matrix_local
        # The turn in armature space, mirrored, then in the partner's rest axes.
        moved = there.inverted() @ _MIRROR @ here @ basis @ here.inverted() @ _MIRROR @ there
        location, rotation, scale = moved.decompose()
        out[other.name] = channels_of(other, Transform(location, rotation, scale), tuple(channels))
    return out


def apply_pose(armature: bpy.types.Object, pose: str | bpy.types.Action | Mapping[str, Any], *,
               weight: float = 1.0, bones: Sequence[str] | None = None, mirror: bool = False) -> None:
    """
    Move the armature's pose towards ``pose`` by ``weight``: locations and scales linearly,
    rotations along the shorter arc. 1 reaches it and 0.5 goes half way; under 0 it moves away,
    over 1 past it. Only the bones and channels ``pose`` gives move.

    :param pose: A pose dict, a pose action (its first keyed frame), or an action's name.
    :param bones: Only these bones (named after mirroring; default all the pose gives).
    :param mirror: Mirror the pose left to right first: each bone's turn goes to its partner on
        the other side (the same humanoid slot, else a name pair such as ``.L``/``.R``,
        ``_l``/``_r`` or ``Left``/``Right``); bones in the middle turn the mirrored way.
    :raises TypeError: For a non-armature, a pose of the wrong type, or a weight that is not a
        number.
    :raises ValueError: For a weight that is not finite, unknown bones or channels, or an unknown
        action.
    """
    obj = _pose.armature(armature, "armature")
    if isinstance(weight, bool) or not isinstance(weight, (int, float)):  # pyright: ignore[reportUnnecessaryIsInstance] (MCP callers send any JSON type)
        raise TypeError(f"weight must be a number, not {weight!r}")
    if not finite(weight):
        raise ValueError(f"weight must be a finite number, not {shown(weight)}")
    target = resolve(obj, pose)
    names = check_bones(obj, bones)
    if mirror:
        target = mirrored(obj, target)
    pose_bones = _pose.pose(obj).bones
    for name, channels in target.items():
        if names is not None and name not in names:
            continue
        bone = pose_bones[name]
        now = transform(bone, read(bone))
        moved = blend(now, transform(bone, channels, now), float(weight))
        if "location" in channels:
            bone.location = moved.location
        if "scale" in channels:
            bone.scale = moved.scale
        if "rotation" in channels:
            values = from_quaternion(bone, moved.rotation, rotation_values(bone))
            if bone.rotation_mode == 'QUATERNION':
                bone.rotation_quaternion = values
            elif bone.rotation_mode == 'AXIS_ANGLE':
                bone.rotation_axis_angle.foreach_set(values)
            else:
                bone.rotation_euler = values
