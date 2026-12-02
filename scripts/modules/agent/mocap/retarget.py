# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Retargeting: one humanoid armature's motion onto another, whatever their bone names, rest poses
(T or A), proportions, spine lengths or bone rolls.

Both rigs are characterised (``character.characterize``) and given a common T-pose
(``character.t_pose_rotations``). Each frame, every source bone's rotation away from its T-pose
is taken in its character's own axes (``character.canonical_frame``) and applied to the target's
bone from the target's T-pose. Spine and neck chains of different lengths share the rotation out
along the chain. The hips move by the source's displacement, scaled by the ratio of leg lengths;
then, optionally, two-bone IK puts each foot where the source's foot is, scaled the same way, with
the knee bending the way the source's does.

Displacements are measured from where each point rests, with heights taken above the floor: the
plane through the armature's origin. A rest skeleton need not stand on it (a BVH file's rests
with the hips at the origin, its motion lifting them): the rest feet and toes give the sole, and a
skeleton standing at its sole's height above the floor has not moved.

Motion is matched in each character's own space: a target turned or scaled at the object level
moves the same way relative to itself.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, cast

import bpy
from mathutils import Matrix, Quaternion, Vector

from .character import (
    CHAIN_SLOTS,
    FINGERS,
    Characterization,
    axes,
    canonical_frame,
    characterize,
    t_pose_rotations,
)

__all__ = (
    "ROOT_MOTION",
    "retarget",
)

#: How the hips travel: ``SCALED`` (the source's displacement times the ratio of leg lengths),
#: ``IN_PLACE`` (only up and down) or ``NONE`` (they stay where they rest).
ROOT_MOTION: tuple[str, ...] = ("SCALED", "IN_PLACE", "NONE")

_MAX_FRAMES = 100_000


def _xyz(v: Vector) -> tuple[float, float, float]:
    return (v.x, v.y, v.z)


def _parent_slot(slot: str) -> str | None:
    """The slot a slot hangs from: what a slot the source lacks follows instead."""
    if slot == "hips":
        return None
    if slot in ("spine",):
        return "hips"
    if slot == "neck":
        return "spine"
    if slot == "head":
        return "neck"
    part, _, rest = slot.partition("_")
    side = rest[:1]
    if part in FINGERS:
        joint = int(rest[2:])
        return f"hand_{side}" if joint == 1 else f"{part}_{side}_{joint - 1}"
    return {"clavicle": "spine", "upperarm": f"clavicle_{side}", "forearm": f"upperarm_{side}",
            "hand": f"forearm_{side}", "thigh": "hips", "calf": f"thigh_{side}", "foot": f"calf_{side}",
            "toe": f"foot_{side}"}[part]


@dataclass
class _Sample:
    """One frame of the source, in its armature space."""

    rotations: dict[str, Quaternion]
    hips: Vector
    feet: dict[str, Vector]


def _armature(obj: object, arg: str) -> bpy.types.Object:
    if not isinstance(obj, bpy.types.Object) or not isinstance(obj.data, bpy.types.Armature):
        raise TypeError(f"{arg} must be an armature object, not {getattr(obj, 'name', type(obj).__name__)!r}")
    if obj.pose is None:
        raise ValueError(f"{obj.name!r} has no pose")
    return obj


def _bones(obj: bpy.types.Object) -> bpy.types.ArmatureBones:
    data = obj.data
    assert isinstance(data, bpy.types.Armature)
    return data.bones


def _pose(obj: bpy.types.Object) -> bpy.types.Pose:
    pose = obj.pose
    assert pose is not None
    return pose


def _leg_length(obj: bpy.types.Object, ch: Characterization) -> float:
    bones = _bones(obj)
    total = 0.0
    for side in ("l", "r"):
        hip, knee, ankle = (bones[ch.bone(f"{part}_{side}") or ""].head_local for part in ("thigh", "calf", "foot"))
        total += (knee - hip).length + (ankle - knee).length
    return total / 2.0


def _floor(obj: bpy.types.Object, ch: Characterization, up: Vector) -> float:
    """How high the rest skeleton's sole (its lowest foot or toe joint) is above the floor."""
    bones = _bones(obj)
    heights = [point.dot(up) for side in ("l", "r") for part in ("foot", "toe") if ch.bone(f"{part}_{side}")
               for bone in (bones[ch.bone(f"{part}_{side}") or ""],) for point in (bone.head_local, bone.tail_local)]
    return min(heights)


def _frames(action: bpy.types.Action, frame_range: Sequence[int] | None) -> tuple[int, int]:
    if frame_range is None:
        low, high = action.frame_range
        start, end = math.floor(low), math.ceil(high)
    else:
        if len(frame_range) != 2:
            raise ValueError(f"frame_range must be (start, end), not {frame_range!r}")
        start, end = frame_range
        for value in (start, end):
            if not isinstance(value, int) or isinstance(value, bool):  # pyright: ignore[reportUnnecessaryIsInstance] (MCP callers send any JSON type)
                raise TypeError(f"frame_range must hold ints, not {type(value).__name__}")
    if not start <= end:
        raise ValueError(f"frame_range must run forward, not {start} to {end}")
    if end - start >= _MAX_FRAMES:
        raise ValueError(f"at most {_MAX_FRAMES} frames, not {end - start + 1}")
    return start, end


def _sample(source: bpy.types.Object, action: bpy.types.Action, ch: Characterization, start: int, end: int
            ) -> list[_Sample]:
    """The source's mapped bones each frame, with ``action`` playing (then put back as it was)."""
    scene = bpy.context.scene
    created = source.animation_data is None
    animation = source.animation_data or source.animation_data_create()
    assert animation is not None
    saved = (animation.action, animation.action_slot)
    current, subframe = scene.frame_current, scene.frame_subframe
    pose = _pose(source)
    names = list(ch.bones())
    samples: list[_Sample] = []
    try:
        if animation.action != action:
            animation.action = action
        if animation.action_slot is None or animation.action_slot.handle not in {s.handle for s in action.slots}:
            slots = [s for s in action.slots if s.target_id_type == 'OBJECT'] or list(action.slots)
            if not slots:
                raise ValueError(f"action {action.name!r} animates nothing (it has no slots)")
            animation.action_slot = next((s for s in slots if s.name_display == source.name), slots[0])
        for frame in range(start, end + 1):
            scene.frame_set(frame)
            matrices = {name: pose.bones[name].matrix for name in names}
            samples.append(_Sample(
                {name: m.to_quaternion() for name, m in matrices.items()},
                matrices[ch.bone("hips") or ""].to_translation(),
                {side: matrices[ch.bone(f"foot_{side}") or ""].to_translation() for side in ("l", "r")}))
    finally:
        if created:
            source.animation_data_clear()
        else:
            animation.action = saved[0]
            if saved[0] is not None and saved[1] is not None:
                animation.action_slot = saved[1]
        scene.frame_set(current, subframe=subframe)
    return samples


def _deltas(sample: _Sample, ch_s: Characterization, t_s: dict[str, Quaternion], to_target: Quaternion
            ) -> dict[str, list[Quaternion]]:
    """Each source slot's rotation away from its T-pose, in the target's armature space (one per
    chain bone for chain slots)."""
    inverse = to_target.inverted()
    out: dict[str, list[Quaternion]] = {}
    for slot, chain in ch_s.slots.items():
        out[slot] = [to_target @ (sample.rotations[name] @ t_s[name].inverted()) @ inverse for name in chain]
    return out


def _chain_deltas(start: Quaternion, deltas: list[Quaternion], count: int) -> list[Quaternion]:
    """``count`` rotations spread along a chain whose root's parent turns by ``start`` and whose
    bones turn by ``deltas``: bone ``j`` takes the source chain's rotation at fraction (j+1)/count."""
    if not deltas:
        return [start] * count
    points = [start, *deltas]
    out: list[Quaternion] = []
    for j in range(count):
        position = (j + 1) / count * len(deltas)
        k = min(math.floor(position), len(deltas) - 1)
        out.append(points[k].slerp(points[k + 1], position - k))
    return out


def _target_rotations(deltas: dict[str, list[Quaternion]], ch_t: Characterization, t_t: dict[str, Quaternion]
                      ) -> dict[str, Quaternion]:
    """Each mapped target bone's armature-space rotation."""
    identity = Quaternion()

    def delta(slot: str) -> Quaternion:
        found = deltas.get(slot)
        if found:
            return found[-1]  # a chain slot's last bone stands for the whole chain
        parent = _parent_slot(slot)
        return delta(parent) if parent is not None else identity

    rotations: dict[str, Quaternion] = {}
    for slot, chain in ch_t.slots.items():
        if slot in CHAIN_SLOTS:
            parent = _parent_slot(slot)
            start = delta(parent) if parent is not None else identity
            spread = _chain_deltas(start, deltas.get(slot, []), len(chain))
        else:
            spread = [delta(slot)]
        for name, turn in zip(chain, spread, strict=True):
            rotations[name] = turn @ t_t[name]
    return rotations


class _Solver:
    """The target's pose from armature-space rotations: bases, and bone matrices for IK."""

    def __init__(self, target: bpy.types.Object, ch: Characterization) -> None:
        self.bones: bpy.types.ArmatureBones = _bones(target)
        self.pose: bpy.types.Pose = _pose(target)
        self.hips: str = ch.bone("hips") or ""
        ordered = sorted(self.bones, key=lambda b: (len(b.parent_recursive), b.name))
        self.order: list[str] = [b.name for b in ordered]
        self.relative: dict[str, Matrix] = {
            b.name: (b.parent.matrix_local.inverted() @ b.matrix_local) if b.parent else b.matrix_local.copy()
            for b in ordered}
        self.parent: dict[str, str | None] = {b.name: b.parent.name if b.parent else None for b in ordered}
        self.basis: dict[str, Matrix] = {name: self.pose.bones[name].matrix_basis.copy() for name in self.order}

    def solve(self, rotations: dict[str, Quaternion], hips: Vector
              ) -> tuple[dict[str, Matrix], dict[str, Quaternion], Vector]:
        """Pose matrices (armature space), mapped bones' basis rotations and the hips' basis location."""
        matrices: dict[str, Matrix] = {}
        bases: dict[str, Quaternion] = {}
        hips_location = Vector()
        for name in self.order:
            parent = self.parent[name]
            above = (matrices[parent] @ self.relative[name]) if parent is not None else self.relative[name]
            basis = self.basis[name]
            if name in rotations:
                location, _, scale = basis.decompose()
                if name == self.hips:
                    local = above.inverted() @ Matrix.LocRotScale(_xyz(hips), rotations[name], None)
                    location, rotation, _ = local.decompose()
                    hips_location = location
                else:
                    rotation = above.to_quaternion().inverted() @ rotations[name]
                rotation.normalize()
                bases[name] = rotation
                basis = Matrix.LocRotScale(_xyz(location), rotation, _xyz(scale))
            matrices[name] = above @ basis
        return matrices, bases, hips_location


def _two_bone_ik(hip: Vector, knee: Vector, ankle: Vector, goal: Vector, forward: Vector
                 ) -> tuple[Quaternion, Quaternion]:
    """
    Swings for the thigh and (after it) the calf that put ``ankle`` at ``goal``, the knee bending
    the way it bends now, with a slight lean to ``forward`` so a straight leg bends forward, not
    some arbitrary way. Armature space.
    """
    upper, lower = (knee - hip).length, (ankle - knee).length
    reach = goal - hip
    distance = reach.length
    if upper < 1e-9 or lower < 1e-9 or distance < 1e-9:
        return Quaternion(), Quaternion()
    axis = reach / distance
    distance = min(max(distance, abs(upper - lower) + 1e-6), upper + lower - 1e-6)
    bend = (knee - hip) - axis * (knee - hip).dot(axis)
    lean = forward - axis * forward.dot(axis)
    pole = bend + lean.normalized() * (0.05 * upper)
    if pole.length < 1e-9:
        return Quaternion(), Quaternion()
    pole.normalize()
    cos_hip = (upper * upper + distance * distance - lower * lower) / (2.0 * upper * distance)
    sin_hip = math.sqrt(max(0.0, 1.0 - cos_hip * cos_hip))
    new_knee = hip + axis * (upper * cos_hip) + pole * (upper * sin_hip)
    thigh_swing = (knee - hip).rotation_difference(new_knee - hip)
    moved_ankle = hip + thigh_swing @ (ankle - hip)
    calf_swing = (moved_ankle - new_knee).rotation_difference(hip + axis * distance - new_knee)
    return thigh_swing, calf_swing


class _Keys:
    """Per-frame values of the target's channels, written as F-curves into one action."""

    def __init__(self, target: bpy.types.Object, names: Sequence[str], hips: str) -> None:
        self.pose: bpy.types.Pose = _pose(target)
        self.names: Sequence[str] = names
        self.hips: str = hips
        self.values: dict[tuple[str, str, int], list[float]] = {}
        self.previous: dict[str, Any] = {}

    def add(self, bases: dict[str, Quaternion], hips_location: Vector) -> None:
        for name in self.names:
            bone = self.pose.bones[name]
            rotation = bases[name]
            mode = bone.rotation_mode
            if mode == 'QUATERNION':
                last = self.previous.get(name)
                if isinstance(last, Quaternion) and last.dot(rotation) < 0.0:
                    rotation = rotation.copy()
                    rotation.negate()  # the nearer of the two: no flips between keys
                self.previous[name] = rotation
                self._put(name, "rotation_quaternion", (rotation.w, rotation.x, rotation.y, rotation.z))
            elif mode == 'AXIS_ANGLE':
                axis, angle = rotation.to_axis_angle()
                self._put(name, "rotation_axis_angle", (angle, *_xyz(axis)))
            else:
                last = self.previous.get(name)
                euler = rotation.to_euler(mode, last) if last is not None else rotation.to_euler(mode)
                self.previous[name] = euler
                self._put(name, "rotation_euler", (euler.x, euler.y, euler.z))
        self._put(self.hips, "location", _xyz(hips_location))

    def _put(self, name: str, prop: str, values: Sequence[float]) -> None:
        for index, value in enumerate(values):
            self.values.setdefault((name, prop, index), []).append(float(value))

    def write(self, action: bpy.types.Action, target: bpy.types.Object, start: int) -> None:
        from bpy_extras import anim_utils

        slot = action.slots.new(id_type='OBJECT', name=target.name)
        bag = anim_utils.action_ensure_channelbag_for_slot(action, slot)
        groups: dict[str, Any] = {}
        for (name, prop, index), values in self.values.items():
            curve = bag.fcurves.new(f'pose.bones["{bpy.utils.escape_identifier(name)}"].{prop}', index=index)
            if name not in groups:
                groups[name] = bag.groups.new(name)
            curve.group = groups[name]
            curve.keyframe_points.add(len(values))
            co = [c for k, v in enumerate(values) for c in (float(start + k), v)]
            curve.keyframe_points.foreach_set("co", co)
            curve.update()
        animation = target.animation_data or target.animation_data_create()
        assert animation is not None
        animation.action = action
        animation.action_slot = slot


def retarget(
    source: bpy.types.Object,
    target: bpy.types.Object,
    action: bpy.types.Action | None = None,
    *,
    frame_range: Sequence[int] | None = None,
    root_motion: str = "SCALED",
    foot_ik: bool = True,
    name: str | None = None,
    source_map: Characterization | None = None,
    target_map: Characterization | None = None,
) -> bpy.types.Action:
    """
    Retarget ``action`` (default: the source's current action) from the ``source`` armature onto
    ``target``: a new action, keyed every frame on the target's mapped bones (their rotations, and
    the hips' location), made the target's active action.
    Bones neither rig maps (twist, props, face) are not keyed.

    :param frame_range: (start, end) frames to sample; default the action's range.
    :param root_motion: One of ``ROOT_MOTION``.
    :param foot_ik: Put the feet where the source's are (scaled), by two-bone IK on the legs;
        else the legs only copy the source's rotations, and feet can slide or float when the
        proportions differ.
    :param name: The new action's name (default ``<action>_<target>``).
    :param source_map: A characterisation of ``source`` to use instead of ``characterize``'s.
    :param target_map: The same for ``target``.
    :return: The new action. Its ``agent_retarget`` property records the mapping used.
    :raises ValueError: If either rig cannot be characterised, or for a bad frame range or mode.
    """
    source = _armature(source, "source")
    target = _armature(target, "target")
    if source == target:
        raise ValueError("source and target are the same armature")
    if root_motion not in ROOT_MOTION:
        raise ValueError(f"root_motion must be one of {', '.join(ROOT_MOTION)}, not {root_motion!r}")
    if action is None:
        action = source.animation_data.action if source.animation_data is not None else None
        if action is None:
            raise ValueError(f"{source.name!r} has no action: pass one")
    if not isinstance(cast(object, action), bpy.types.Action):  # (MCP callers send any JSON type)
        raise TypeError(f"action must be an action, not {type(action).__name__}")
    start, end = _frames(action, frame_range)
    ch_s = source_map if source_map is not None else characterize(source)
    ch_t = target_map if target_map is not None else characterize(target)
    for ch, obj in ((ch_s, source), (ch_t, target)):
        if ch.armature != obj.name:
            raise ValueError(f"the characterisation is of {ch.armature!r}, not {obj.name!r}")

    frame_s, frame_t = canonical_frame(source, ch_s), canonical_frame(target, ch_t)
    to_target = frame_t.to_quaternion() @ frame_s.to_quaternion().inverted()
    t_s, t_t = t_pose_rotations(source, ch_s), t_pose_rotations(target, ch_t)
    ratio = _leg_length(target, ch_t) / max(_leg_length(source, ch_s), 1e-9)
    bones_s, bones_t = _bones(source), _bones(target)
    hips_rest_s = bones_s[ch_s.bone("hips") or ""].head_local
    hips_rest_t = bones_t[ch_t.bone("hips") or ""].head_local
    feet_rest_s = {side: bones_s[ch_s.bone(f"foot_{side}") or ""].head_local for side in ("l", "r")}
    feet_rest_t = {side: bones_t[ch_t.bone(f"foot_{side}") or ""].head_local for side in ("l", "r")}
    up_s, up_t = axes(frame_s)[2], axes(frame_t)[2]
    forward_t = axes(frame_t)[1]
    # Standing on the floor is no displacement, for either rig (see the module notes).
    lift_s, lift_t = up_s * _floor(source, ch_s, up_s), up_t * _floor(target, ch_t, up_t)

    samples = _sample(source, action, ch_s, start, end)
    solver = _Solver(target, ch_t)
    mapped = [name for name in solver.order if name in ch_t.bones()]
    keys = _Keys(target, mapped, solver.hips)
    for sample in samples:
        moved = sample.hips - hips_rest_s + lift_s
        if root_motion == "SCALED":
            used = moved
        elif root_motion == "IN_PLACE":
            used = up_s * moved.dot(up_s)
        else:
            used = Vector()
        removed = moved - used
        rotations = _target_rotations(_deltas(sample, ch_s, t_s, to_target), ch_t, t_t)
        hips = hips_rest_t + (to_target @ used) * ratio - lift_t
        matrices, bases, hips_location = solver.solve(rotations, hips)
        if foot_ik:
            for side in ("l", "r"):
                thigh, calf, foot = (ch_t.bone(f"{part}_{side}") or "" for part in ("thigh", "calf", "foot"))
                moved_foot = sample.feet[side] - feet_rest_s[side] + lift_s - removed
                goal = feet_rest_t[side] + (to_target @ moved_foot) * ratio - lift_t
                thigh_swing, calf_swing = _two_bone_ik(matrices[thigh].to_translation(), matrices[calf].to_translation(),
                                                       matrices[foot].to_translation(), goal, forward_t)
                rotations[thigh] = thigh_swing @ matrices[thigh].to_quaternion()
                rotations[calf] = calf_swing @ thigh_swing @ matrices[calf].to_quaternion()
            matrices, bases, hips_location = solver.solve(rotations, hips)
        keys.add(bases, hips_location)

    made = bpy.data.actions.new(name if name is not None else f"{action.name}_{target.name}")
    try:
        keys.write(made, target, start)
    except BaseException:
        bpy.data.actions.remove(made)
        raise
    made["agent_retarget"] = {"source": source.name, "action": action.name, "frames": [start, end],
                              "root_motion": root_motion, "foot_ik": foot_ik, "leg_ratio": ratio,
                              "source_method": ch_s.method, "target_method": ch_t.method}
    return made
