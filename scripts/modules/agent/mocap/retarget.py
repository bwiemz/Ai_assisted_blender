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

import bpy
from mathutils import Quaternion, Vector

from ._pose import (
    Frame,
    Keys,
    Solver,
    armature,
    assign,
    check_action,
    frames_of,
    new_action,
    pose,
    sample,
    two_bone_ik,
)
from ._pose import bones as armature_bones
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


def _parent_slot(slot: str) -> str | None:
    """The slot a slot hangs from: what a slot the source lacks follows instead."""
    if slot == "hips":
        return None
    if slot == "spine":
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


def _leg_length(obj: bpy.types.Object, ch: Characterization) -> float:
    bones = armature_bones(obj)
    total = 0.0
    for side in ("l", "r"):
        hip, knee, ankle = (bones[ch.bone(f"{part}_{side}") or ""].head_local for part in ("thigh", "calf", "foot"))
        total += (knee - hip).length + (ankle - knee).length
    return total / 2.0


def _floor(obj: bpy.types.Object, ch: Characterization, up: Vector) -> float:
    """
    How high the rest skeleton's sole is above the floor: 0 for a skeleton standing on it (its
    foot and toe joints at or above it, or less than a quarter of a leg below); otherwise, for
    one resting below it (a BVH file's, hips at the origin), its lowest foot or toe joint or bone
    end. Bone ends count only there: an imported rig's tails can point anywhere (the right side
    of an Unreal skeleton points its toes' tails down through the floor).
    """
    bones = armature_bones(obj)
    feet = [bones[name] for side in ("l", "r") for part in ("foot", "toe")
            if (name := ch.bone(f"{part}_{side}"))]
    lowest = min(bone.head_local.dot(up) for bone in feet)
    if lowest > -0.25 * _leg_length(obj, ch):
        return 0.0
    return min(lowest, *(bone.tail_local.dot(up) for bone in feet))


def _deltas(frame: Frame, ch_s: Characterization, t_s: dict[str, Quaternion], to_target: Quaternion
            ) -> dict[str, list[Quaternion]]:
    """Each source slot's rotation away from its T-pose, in the target's armature space (one per
    chain bone for chain slots)."""
    inverse = to_target.inverted()
    return {slot: [to_target @ (frame.matrices[name].to_quaternion() @ t_s[name].inverted()) @ inverse
                   for name in chain] for slot, chain in ch_s.slots.items()}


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
    the hips' location), made the target's active action. Bones neither rig maps (twist, props,
    face) are not keyed.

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
    source = armature(source, "source")
    target = armature(target, "target")
    if source == target:
        raise ValueError("source and target are the same armature")
    if root_motion not in ROOT_MOTION:
        raise ValueError(f"root_motion must be one of {', '.join(ROOT_MOTION)}, not {root_motion!r}")
    if action is None:
        action = source.animation_data.action if source.animation_data is not None else None
        if action is None:
            raise ValueError(f"{source.name!r} has no action: pass one")
    action = check_action(action)
    start, end = frames_of(action, frame_range)
    for arg, given in (("source_map", source_map), ("target_map", target_map)):
        if given is not None and not isinstance(given, Characterization):  # pyright: ignore[reportUnnecessaryIsInstance] (MCP callers send any JSON type)
            raise TypeError(f"{arg} must be a mocap.Characterization (from characterize), not {type(given).__name__}")
    ch_s = source_map if source_map is not None else characterize(source)
    ch_t = target_map if target_map is not None else characterize(target)
    for ch, obj in ((ch_s, source), (ch_t, target)):
        if ch.armature != obj.name:
            raise ValueError(f"the characterisation is of {ch.armature!r}, not {obj.name!r}")

    frame_s, frame_t = canonical_frame(source, ch_s), canonical_frame(target, ch_t)
    to_target = frame_t.to_quaternion() @ frame_s.to_quaternion().inverted()
    t_s, t_t = t_pose_rotations(source, ch_s), t_pose_rotations(target, ch_t)
    ratio = _leg_length(target, ch_t) / max(_leg_length(source, ch_s), 1e-9)
    bones_s, bones_t = armature_bones(source), armature_bones(target)
    hips_s, hips_t = ch_s.bone("hips") or "", ch_t.bone("hips") or ""
    feet_s = {side: ch_s.bone(f"foot_{side}") or "" for side in ("l", "r")}
    feet_rest_t = {side: bones_t[ch_t.bone(f"foot_{side}") or ""].head_local for side in ("l", "r")}
    up_s, up_t = axes(frame_s)[2], axes(frame_t)[2]
    forward_t = axes(frame_t)[1]
    # Standing on the floor is no displacement, for either rig (see the module notes).
    lift_s, lift_t = up_s * _floor(source, ch_s, up_s), up_t * _floor(target, ch_t, up_t)

    frames = sample(source, action, range(start, end + 1), list(ch_s.bones()))
    solver = Solver(target)
    bases = {name: bone.matrix_basis.copy() for name, bone in pose(target).bones.items()}
    targets = ch_t.bones()
    mapped = [name for name in solver.order if name in targets]
    keys = Keys(target)
    for frame in frames:
        moved = frame.matrices[hips_s].to_translation() - bones_s[hips_s].head_local + lift_s
        if root_motion == "SCALED":
            used = moved
        elif root_motion == "IN_PLACE":
            used = up_s * moved.dot(up_s)
        else:
            used = Vector()
        removed = moved - used
        rotations = _target_rotations(_deltas(frame, ch_s, t_s, to_target), ch_t, t_t)
        heads = {hips_t: bones_t[hips_t].head_local + (to_target @ used) * ratio - lift_t}
        matrices, changed = solver.solve(bases, rotations, heads)
        if foot_ik:
            for side in ("l", "r"):
                thigh, calf, foot = (ch_t.bone(f"{part}_{side}") or "" for part in ("thigh", "calf", "foot"))
                moved_foot = (frame.matrices[feet_s[side]].to_translation() - bones_s[feet_s[side]].head_local
                              + lift_s - removed)
                goal = feet_rest_t[side] + (to_target @ moved_foot) * ratio - lift_t
                thigh_swing, calf_swing = two_bone_ik(
                    matrices[thigh].to_translation(), matrices[calf].to_translation(),
                    matrices[foot].to_translation(), goal, forward_t)
                rotations[thigh] = thigh_swing @ matrices[thigh].to_quaternion()
                rotations[calf] = calf_swing @ thigh_swing @ matrices[calf].to_quaternion()
            matrices, changed = solver.solve(bases, rotations, heads)
        for bone in mapped:
            keys.basis(bone, changed[bone], location=bone == hips_t)

    made, slot = new_action(name if name is not None else f"{action.name}_{target.name}", target)
    try:
        keys.write(made, slot, start)
    except BaseException:
        bpy.data.actions.remove(made)
        raise
    assign(target, made, slot)
    made["agent_retarget"] = {"source": source.name, "action": action.name, "frames": [start, end],
                              "root_motion": root_motion, "foot_ik": foot_ik, "leg_ratio": ratio,
                              "source_method": ch_s.method, "target_method": ch_t.method}
    return made
