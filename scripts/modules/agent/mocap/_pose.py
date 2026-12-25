# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
What the mocap modules share: playing an action on an armature and sampling its pose, posing
bones from armature-space rotations, two-bone IK, and writing per-frame keys into an action.
"""

from __future__ import annotations

import math
from collections.abc import Collection, Generator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Literal, cast

import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector

MAX_FRAMES = 100_000
#: Most bone poses ``sample`` keeps at once (frames times bones): about a gigabyte of matrices.
MAX_SAMPLES = 4_000_000
EulerOrder = Literal['XYZ', 'XZY', 'YXZ', 'YZX', 'ZXY', 'ZYX']
#: The transform properties of a pose bone, by its rotation mode's.
ROTATION_PROPS: tuple[str, ...] = ("rotation_quaternion", "rotation_euler", "rotation_axis_angle")


def xyz(v: Vector) -> tuple[float, float, float]:
    return (v.x, v.y, v.z)


def cross(a: Vector, b: Vector) -> Vector:
    """``a x b`` (typed: the stubs give ``Vector.cross`` a float result too)."""
    return Vector((a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x))


def armature(obj: object, arg: str) -> bpy.types.Object:
    """``obj`` (typed loosely: MCP callers send anything) as an armature object with a pose."""
    if not isinstance(obj, bpy.types.Object) or not isinstance(obj.data, bpy.types.Armature):
        raise TypeError(f"{arg} must be an armature object, not {getattr(obj, 'name', type(obj).__name__)!r}")
    if obj.pose is None:
        raise ValueError(f"{obj.name!r} has no pose")
    return obj


def bones(obj: bpy.types.Object) -> bpy.types.ArmatureBones:
    data = obj.data
    assert isinstance(data, bpy.types.Armature)
    return data.bones


def pose(obj: bpy.types.Object) -> bpy.types.Pose:
    found = obj.pose
    assert found is not None
    return found


def check_action(action: object) -> bpy.types.Action:
    if not isinstance(action, bpy.types.Action):
        raise TypeError(f"action must be an action, not {type(action).__name__}")
    return action


def frames_of(action: bpy.types.Action, frame_range: Sequence[int] | None) -> tuple[int, int]:
    """(start, end) whole frames: ``frame_range`` checked, or the action's range."""
    if frame_range is None:
        low, high = action.frame_range
        start, end = math.floor(low), math.ceil(high)
    else:
        if isinstance(frame_range, (str, bytes)) or not isinstance(frame_range, Sequence) or len(frame_range) != 2:  # pyright: ignore[reportUnnecessaryIsInstance] (MCP callers send any JSON type)
            raise ValueError(f"frame_range must be (start, end), not {frame_range!r}")
        start, end = frame_range
        for value in (start, end):
            if not isinstance(value, int) or isinstance(value, bool):  # pyright: ignore[reportUnnecessaryIsInstance] (MCP callers send any JSON type)
                raise TypeError(f"frame_range must hold ints, not {type(value).__name__}")
    if not start <= end:
        raise ValueError(f"frame_range must run forward, not {start} to {end}")
    if end - start >= MAX_FRAMES:
        raise ValueError(f"at most {MAX_FRAMES} frames, not {end - start + 1}")
    return start, end


def action_slot(action: bpy.types.Action, obj: bpy.types.Object) -> bpy.types.ActionSlot:
    """The slot of ``action`` that animates ``obj``: the one it uses, one named after it, or the first."""
    animation = obj.animation_data
    if animation is not None and animation.action == action and animation.action_slot is not None:
        return animation.action_slot
    slots = [s for s in action.slots if s.target_id_type == 'OBJECT'] or list(action.slots)
    if not slots:
        raise ValueError(f"action {action.name!r} animates nothing (it has no slots)")
    named = next((s for s in slots if s.name_display == obj.name), None)
    if named is not None:
        return named
    if len(slots) > 1:
        raise ValueError(f"action {action.name!r} has several slots ({', '.join(s.name_display for s in slots)}) and "
                         f"none is named {obj.name!r}: assign it to {obj.name!r} with the slot to use")
    return slots[0]


def channelbag(action: bpy.types.Action, slot: bpy.types.ActionSlot, *, create: bool = False) -> Any:
    """The action's F-curves for ``slot`` (layered actions), or None."""
    from bpy_extras import anim_utils

    if create:
        return anim_utils.action_ensure_channelbag_for_slot(action, slot)
    return anim_utils.action_get_channelbag_for_slot(action, slot)


def bone_path(name: str, prop: str) -> str:
    return f'pose.bones["{bpy.utils.escape_identifier(name)}"].{prop}'


@contextmanager
def playing(obj: bpy.types.Object, action: bpy.types.Action) -> Generator[None]:
    """``action`` alone (no NLA) playing on ``obj``; its animation and the scene frame as they were afterwards."""
    scene = bpy.context.scene
    created = obj.animation_data is None
    slot = action_slot(action, obj)
    animation = obj.animation_data or obj.animation_data_create()
    assert animation is not None
    saved = (animation.action, animation.action_slot, animation.use_nla, animation.action_influence,
             animation.action_blend_type)
    current, subframe = scene.frame_current, scene.frame_subframe
    influences = [(c, c.influence) for b in pose(obj).bones for c in b.constraints]
    try:
        if animation.action != action:
            animation.action = action
        if animation.action_slot != slot:
            animation.action_slot = slot
        animation.use_nla = False
        animation.action_influence = 1.0
        animation.action_blend_type = 'REPLACE'
        yield
    finally:
        if created:
            obj.animation_data_clear()
        else:
            animation.action = saved[0]
            if saved[0] is not None and saved[1] is not None:
                animation.action_slot = saved[1]
            animation.use_nla, animation.action_influence = saved[2], saved[3]
            animation.action_blend_type = saved[4]
        for constraint, influence in influences:  # ``action`` may key them (see ``free``)
            constraint.influence = influence
        scene.frame_set(current, subframe=subframe)


@dataclass
class Frame:
    """An armature's pose at one frame: bone matrices (armature space), bases, and the object's world matrix."""

    matrices: dict[str, Matrix]
    bases: dict[str, Matrix]
    world: Matrix


def sample(obj: bpy.types.Object, action: bpy.types.Action, frames: Sequence[float],
           names: Sequence[str] | None = None) -> list[Frame]:
    """The pose of ``names`` (default every bone) at each of ``frames`` (sub-frames allowed), ``action`` playing."""
    names = [b.name for b in pose(obj).bones] if names is None else list(names)
    if len(frames) * max(len(names), 1) > MAX_SAMPLES:
        raise ValueError(f"{len(frames)} frames of {len(names)} bones is too many poses to hold (at most "
                         f"{MAX_SAMPLES}); pass a shorter frame_range")
    out: list[Frame] = []
    with playing(obj, action), _alone(obj) as scene:
        for frame in frames:
            whole = math.floor(frame)
            scene.frame_set(whole, subframe=frame - whole)
            graph = scene.view_layers[0].depsgraph
            assert graph is not None
            posed = obj.evaluated_get(graph)
            bones_ = pose(posed).bones
            out.append(Frame({n: bones_[n].matrix.copy() for n in names},
                             {n: bones_[n].matrix_basis.copy() for n in names}, posed.matrix_world.copy()))
    return out


@contextmanager
def _alone(obj: bpy.types.Object) -> Generator[bpy.types.Scene]:
    """
    A scene with only ``obj`` (and so what moves it) in it: another frame there costs a fraction of one
    in the open scene, where every character's skin is deformed for it.
    """
    scene = bpy.data.scenes.new("Agent Poses")
    try:
        scene.collection.objects.link(obj)
        yield scene
    finally:
        bpy.data.scenes.remove(scene)


class Solver:
    """An armature's pose matrices from its bones' bases, some bones turned or moved in armature space."""

    def __init__(self, obj: bpy.types.Object) -> None:
        ordered = sorted(bones(obj), key=lambda b: (len(b.parent_recursive), b.name))
        self.order: list[str] = [b.name for b in ordered]
        self.relative: dict[str, Matrix] = {
            b.name: (b.parent.matrix_local.inverted() @ b.matrix_local) if b.parent else b.matrix_local.copy()
            for b in ordered}
        self.parent: dict[str, str | None] = {b.name: b.parent.name if b.parent else None for b in ordered}

    def solve(self, bases: dict[str, Matrix], rotations: dict[str, Quaternion],
              heads: dict[str, Vector] | None = None) -> tuple[dict[str, Matrix], dict[str, Matrix]]:
        """
        Pose matrices (armature space) and the new bases of the bones in ``rotations`` (each its
        armature-space rotation; with an entry in ``heads``, also its head's position). Other bones
        keep their basis; so do the turned ones' location (unless moved) and scale.
        """
        heads = heads or {}
        matrices: dict[str, Matrix] = {}
        changed: dict[str, Matrix] = {}
        for name in self.order:
            parent = self.parent[name]
            above = (matrices[parent] @ self.relative[name]) if parent is not None else self.relative[name]
            basis = bases[name]
            if name in rotations:
                location, _, scale = basis.decompose()
                if name in heads:
                    local = above.inverted() @ Matrix.LocRotScale(xyz(heads[name]), rotations[name], None)
                    location, rotation, _ = local.decompose()
                else:
                    rotation = above.to_quaternion().inverted() @ rotations[name]
                rotation.normalize()
                basis = Matrix.LocRotScale(xyz(location), rotation, xyz(scale))
                changed[name] = basis
            matrices[name] = above @ basis
        return matrices, changed


def two_bone_ik(hip: Vector, knee: Vector, ankle: Vector, goal: Vector, forward: Vector
                ) -> tuple[Quaternion, Quaternion]:
    """
    Swings for the upper bone and (after it) the lower that put ``ankle`` at ``goal`` (as near as
    the limb reaches), the middle joint bending the way it bends now (turned with the limb onto its
    new line), with a slight lean to ``forward`` so a straight limb bends that way, not some arbitrary one.
    """
    upper, lower = (knee - hip).length, (ankle - knee).length
    reach = goal - hip
    distance = reach.length
    if upper < 1e-9 or lower < 1e-9 or distance < 1e-9:
        return Quaternion(), Quaternion()
    axis = reach / distance
    distance = min(max(distance, abs(upper - lower) + 1e-6), upper + lower - 1e-6)
    # The bend is off the limb's own line: off the new one, a straight leg put ahead would bend backwards.
    line = ankle - hip
    if line.length > 1e-6 * (upper + lower):
        line.normalize()
        bend = line.rotation_difference(axis) @ ((knee - hip) - line * (knee - hip).dot(line))
    else:
        bend = (knee - hip) - axis * (knee - hip).dot(axis)
    lean = forward - axis * forward.dot(axis)
    pole = bend + lean.normalized() * (0.05 * upper)
    if pole.length < 1e-9:
        return Quaternion(), Quaternion()
    pole.normalize()
    cos_hip = (upper * upper + distance * distance - lower * lower) / (2.0 * upper * distance)
    sin_hip = math.sqrt(max(0.0, 1.0 - cos_hip * cos_hip))
    new_knee = hip + axis * (upper * cos_hip) + pole * (upper * sin_hip)
    upper_swing = (knee - hip).rotation_difference(new_knee - hip)
    moved_ankle = hip + upper_swing @ (ankle - hip)
    lower_swing = (moved_ankle - new_knee).rotation_difference(hip + axis * distance - new_knee)
    return upper_swing, lower_swing


def keyed_rotation(bag: Any, name: str) -> str | None:
    """The rotation property ``bag`` keys for bone ``name``, if any."""
    if bag is None:
        return None
    for prop in ROTATION_PROPS:
        if bag.fcurves.find(bone_path(name, prop), index=0) is not None:
            return prop
    return None


_BEZIER = 2  # Keyframe.interpolation, as foreach_get gives it (DNA BEZT_IPO_BEZ)
_AUTO_CLAMPED = 4  # Keyframe.handle_*_type (DNA HD_AUTO_ANIM)
_COMPUTED_HANDLES = (1, 2, 4)  # AUTO, VECTOR, AUTO_CLAMPED: positions Blender works out


def write_keys(curve: Any, frames: Sequence[float], values: Sequence[float]) -> None:
    """
    Set ``curve``'s keys at ``frames`` (rising) to ``values``. Its keys from the first frame to the
    last are replaced; keys outside them stay as they were (interpolation, handles and all). Each
    new key takes the interpolation and easing of the key it replaces or follows (Bezier if none),
    and its handle types if Blender computes them (auto-clamped if not).
    """
    points = curve.keyframe_points
    n = len(points)
    old: dict[str, np.ndarray] = {}
    for name in ("co", "handle_left", "handle_right"):
        array = np.zeros(n * 2, dtype=np.float64)
        if n:
            points.foreach_get(name, array)
        old[name] = array.reshape(n, 2)
    for name in ("interpolation", "easing", "type", "handle_left_type", "handle_right_type"):
        array = np.zeros(n, dtype=np.int32)
        if n:
            points.foreach_get(name, array)
        old[name] = array
    new_x = np.asarray(frames, dtype=np.float64)
    if len(new_x) == 0:
        return
    x = old["co"][:, 0]
    eps = 1e-4
    keep = (x < new_x[0] - eps) | (x > new_x[-1] + eps)
    # The old key each new one replaces or follows: its interpolation carries over.
    ref = np.clip(np.searchsorted(x, new_x + eps, side="right") - 1, 0, max(n - 1, 0))

    def carried(name: str, fallback: int) -> np.ndarray:
        return old[name][ref] if n else np.full(len(new_x), fallback, dtype=np.int32)

    left, right = carried("handle_left_type", _AUTO_CLAMPED), carried("handle_right_type", _AUTO_CLAMPED)
    co = np.column_stack([new_x, np.asarray(values, dtype=np.float64)])
    new: dict[str, np.ndarray] = {
        "co": co, "handle_left": co, "handle_right": co,
        "interpolation": carried("interpolation", _BEZIER), "easing": carried("easing", 0),
        "type": np.zeros(len(new_x), dtype=np.int32),
        "handle_left_type": np.where(np.isin(left, _COMPUTED_HANDLES), left, _AUTO_CLAMPED),
        "handle_right_type": np.where(np.isin(right, _COMPUTED_HANDLES), right, _AUTO_CLAMPED),
    }
    order = np.argsort(np.concatenate([x[keep], new_x]), kind="stable")
    points.clear()
    points.add(len(order))
    for name, array in new.items():
        points.foreach_set(name, np.concatenate([old[name][keep], array])[order].ravel().tolist())
    curve.update()


def check_ranges(name: str, ranges: object) -> list[tuple[int, int]]:
    """``ranges`` (typed loosely: MCP callers send anything) as inclusive (first, last) int frame pairs."""
    if isinstance(ranges, (str, bytes)) or not isinstance(ranges, Sequence):
        raise TypeError(f"{name} must be a list of (first, last) frame pairs, not {type(ranges).__name__}")
    out: list[tuple[int, int]] = []
    for item in ranges:
        if isinstance(item, (str, bytes)) or not isinstance(item, Sequence) or len(item) != 2:
            raise ValueError(f"{name} must hold (first, last) frame pairs, not {item!r}")
        first, last = item[0], item[1]
        for value in (first, last):
            if not isinstance(value, int) or isinstance(value, bool):
                raise TypeError(f"{name}: frames must be ints, not {type(value).__name__}")
        assert isinstance(first, int) and isinstance(last, int)
        if last < first:
            raise ValueError(f"{name}: {first}-{last} runs backwards")
        out.append((first, last))
    return out


def check_contacts(obj: bpy.types.Object, contacts: object) -> dict[str, list[tuple[int, int]]]:
    """``contacts`` (bone to frame ranges, as ``detect_contacts`` gives them) checked against ``obj``'s bones."""
    if not isinstance(contacts, Mapping):
        raise TypeError(f"contacts must map bones to frame ranges, not {type(contacts).__name__}")
    known = bones(obj)
    out: dict[str, list[tuple[int, int]]] = {}
    for bone, ranges in contacts.items():
        if not isinstance(bone, str) or bone not in known:
            raise ValueError(f"contacts: {obj.name!r} has no bone {bone!r}")
        out[bone] = check_ranges(f"contacts[{bone!r}]", ranges)
    return out


def overriding(obj: bpy.types.Object, names: Collection[str]) -> list[tuple[str, str]]:
    """
    (bone, constraint) of the IK controls that hold the bones ``names``, so their own rotation does
    not show: IK whose chain has one of them, and a bone of theirs copying a control's (a bone that
    does not deform) rotation. Constraints between deform bones, as twist bones have, are none.
    """
    found: list[tuple[str, str]] = []
    deform = {b.name for b in bones(obj) if b.use_deform}
    for bone in pose(obj).bones:
        for c in bone.constraints:
            if isinstance(c, bpy.types.KinematicConstraint):
                chain = [bone, *bone.parent_recursive] if c.use_tail else list(bone.parent_recursive)
                held = {b.name for b in (chain[:c.chain_count] if c.chain_count else chain)}
            elif c.type in {'COPY_ROTATION', 'COPY_TRANSFORMS', 'CHILD_OF', 'ARMATURE'}:
                control = getattr(c, "subtarget", "")
                held = {bone.name} if getattr(c, "target", None) == obj and control and control not in deform else set()
            else:
                continue
            if not held.isdisjoint(names):
                found.append((bone.name, c.name))
    return found


def free(bag: Any, obj: bpy.types.Object, names: Collection[str], start: float) -> None:
    """
    Key the influence of the controls ``overriding`` the bones ``names`` to 0 in ``bag``, whose
    action turns those bones: they follow it while it plays (``rig.controls`` hands them back).
    """
    for bone, constraint in overriding(obj, names):
        path = bone_path(bone, f'constraints["{bpy.utils.escape_identifier(constraint)}"].influence')
        if bag.fcurves.find(path) is None:
            write_keys(bag.fcurves.new(path), [float(start)], [0.0])


class Keys:
    """
    Per-frame channel values, consecutive frames from a start, written as F-curves; IK controls
    holding the bones turned let go of them (see ``free``).
    """

    def __init__(self, obj: bpy.types.Object, modes: dict[str, str] | None = None) -> None:
        self.obj: bpy.types.Object = obj
        self.bones: Any = pose(obj).bones
        #: Bone to rotation mode, where it differs from the pose bone's (an action keying another property).
        self.modes: dict[str, str] = modes or {}
        self.values: dict[tuple[str, str, int], list[float]] = {}
        self.previous: dict[str, Any] = {}

    def rotation(self, name: str, rotation: Quaternion) -> None:
        mode = self.modes.get(name, self.bones[name].rotation_mode)
        if mode == 'QUATERNION':
            last = self.previous.get(name)
            if isinstance(last, Quaternion) and last.dot(rotation) < 0.0:
                rotation = rotation.copy()
                rotation.negate()  # the nearer of the two: no flips between keys
            self.previous[name] = rotation
            self._put(name, "rotation_quaternion", (rotation.w, rotation.x, rotation.y, rotation.z))
        elif mode == 'AXIS_ANGLE':
            axis, angle = rotation.to_axis_angle()
            self._put(name, "rotation_axis_angle", (angle, *xyz(axis)))
        else:
            last = self.previous.get(name)
            order = cast(EulerOrder, mode)
            euler = rotation.to_euler(order, last) if last is not None else rotation.to_euler(order)
            self.previous[name] = euler
            self._put(name, "rotation_euler", (euler.x, euler.y, euler.z))

    def location(self, name: str, location: Vector) -> None:
        self._put(name, "location", xyz(location))

    def scale(self, name: str, scale: Vector) -> None:
        self._put(name, "scale", xyz(scale))

    def basis(self, name: str, basis: Matrix, *, location: bool = False, scale: bool = False) -> None:
        moved, turned, sized = basis.decompose()
        self.rotation(name, turned)
        if location:
            self.location(name, moved)
        if scale:
            self.scale(name, sized)

    def _put(self, name: str, prop: str, values: Sequence[float]) -> None:
        for index, value in enumerate(values):
            self.values.setdefault((name, prop, index), []).append(float(value))

    def write(self, action: bpy.types.Action, slot: bpy.types.ActionSlot, start: int) -> None:
        """Each channel's keys over the frames gathered (one a frame from ``start``) replaced by them; keys outside kept."""
        bag = channelbag(action, slot, create=True)
        groups = {group.name: group for group in bag.groups}
        for (name, prop, index), values in self.values.items():
            path = bone_path(name, prop)
            curve = bag.fcurves.find(path, index=index)
            if curve is None:
                curve = bag.fcurves.new(path, index=index)
                if name not in groups:
                    groups[name] = bag.groups.new(name)
                curve.group = groups[name]
            write_keys(curve, [float(start + k) for k in range(len(values))], values)
        free(bag, self.obj, {name for name, prop, _ in self.values if prop in ROTATION_PROPS}, start)


def new_action(name: str, obj: bpy.types.Object) -> tuple[bpy.types.Action, bpy.types.ActionSlot]:
    action = bpy.data.actions.new(name)
    return action, action.slots.new(id_type='OBJECT', name=obj.name)


def assign(obj: bpy.types.Object, action: bpy.types.Action, slot: bpy.types.ActionSlot) -> None:
    """Make ``action`` the object's active action, playing ``slot``."""
    animation = obj.animation_data or obj.animation_data_create()
    assert animation is not None
    animation.action = action
    animation.action_slot = slot

