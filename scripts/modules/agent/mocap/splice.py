# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Take splicing: join clips of one armature's actions (a walk, a turn, a run) into one action.
Each clip picks up where the last left off: its root is moved and turned about the vertical so it
starts where, and facing the way, the previous clip is at that moment. Overlapping frames
cross-fade (rotations by slerp). Clips can be sped up or slowed down.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import cast

import bpy
from mathutils import Matrix, Quaternion, Vector

from .._numbers import finite, shown
from ._pose import (
    Frame,
    Keys,
    action_slot,
    armature,
    assign,
    bone_path,
    channelbag,
    check_action,
    cross,
    new_action,
    sample,
    xyz,
)
from ._pose import bones as armature_bones
from .character import axes, canonical_frame, characterize

__all__ = (
    "Clip",
    "splice",
)

_MAX_LENGTH = 100_000


@dataclass(frozen=True)
class Clip:
    """Frames ``start`` to ``end`` of ``action``, played at ``speed`` (2.0: twice as fast, half the frames)."""

    action: bpy.types.Action
    start: int
    end: int
    speed: float = 1.0

    @property
    def length(self) -> int:
        """Frames the clip lasts in the result."""
        return math.floor((self.end - self.start) / self.speed + 1e-9) + 1


def _check(clip: object, index: int) -> Clip:
    if not isinstance(clip, Clip):
        raise TypeError(f"clips[{index}] must be a mocap.Clip, not {type(clip).__name__}")
    _ = check_action(clip.action)
    for name in ("start", "end"):
        value = cast(object, getattr(clip, name))
        if not isinstance(value, int) or isinstance(value, bool):
            raise TypeError(f"clips[{index}].{name} must be an int, not {type(value).__name__}")
    if clip.end <= clip.start:
        raise ValueError(f"clips[{index}] must end after it starts, not {clip.start} to {clip.end}")
    speed = cast(object, clip.speed)
    if not isinstance(speed, (int, float)) or isinstance(speed, bool) or not (finite(speed) and 0.01 <= speed <= 100):
        raise ValueError(f"clips[{index}].speed must be from 0.01 to 100, not {shown(speed)}")
    return clip


def _keyed(obj: bpy.types.Object, clips: Sequence[Clip]) -> dict[str, set[str]]:
    """Each bone any clip animates, with the transforms it keys (location, rotation, scale)."""
    names = {b.name for b in armature_bones(obj)}
    keyed: dict[str, set[str]] = {}
    for clip in clips:
        bag = channelbag(clip.action, action_slot(clip.action, obj))
        if bag is None:
            continue
        for curve in bag.fcurves:
            for name in names:
                prefix = bone_path(name, "")
                if curve.data_path.startswith(prefix):
                    prop = curve.data_path[len(prefix):]
                    kind = "rotation" if prop.startswith("rotation") else prop
                    if kind in ("location", "rotation", "scale"):
                        keyed.setdefault(name, set()).add(kind)
                    break
    return keyed


def _facing(frame: Frame, root: str, rest: Quaternion, forward: Vector, up: Vector) -> float:
    """The root's heading about ``up``, radians: the character's forward, turned as the root is, on the ground."""
    turned = (frame.matrices[root].to_quaternion() @ rest.inverted()) @ forward
    flat = turned - up * turned.dot(up)
    if flat.length < 1e-6:
        return 0.0
    side = cross(up, forward)
    return math.atan2(flat.dot(side), flat.dot(forward))


def _smoothstep(x: float) -> float:
    x = min(max(x, 0.0), 1.0)
    return x * x * (3.0 - 2.0 * x)


def splice(
    armature_obj: bpy.types.Object,
    clips: Sequence[Clip],
    *,
    blend: int = 8,
    align_root: bool = True,
    name: str | None = None,
    as_nla: bool = False,
    root: str | None = None,
) -> bpy.types.Action:
    """
    Join ``clips`` into one action, keyed every frame from the first clip's start: each clip
    begins ``blend`` frames before the previous one ends, and over those frames the two
    cross-fade.

    :param blend: Frames each pair of clips overlaps (0: one straight after the other).
    :param align_root: Move and turn each clip about the vertical so its root starts where the
        previous clip's is at that frame, facing the same way (heights are left as they are).
        The root's parent, if any, should not move.
    :param name: The action's name (default ``Splice``).
    :param as_nla: Also lay the clips out as NLA strips on two new tracks of the armature (each
        its own aligned, retimed action, on alternating tracks, blending in and out over the
        overlaps), for editing, instead of making the spliced action active. The armature's
        active action is unassigned so that the strips play; its other tracks stay.
    :param root: The bone that carries the motion (default the characterised hips).
    :return: The spliced action.
    :raises ValueError: For a clip too short for its blends (it would overlap two others).
    """
    obj = armature(armature_obj, "armature_obj")
    if not clips:
        raise ValueError("give at least one clip")
    checked = [_check(clip, k) for k, clip in enumerate(clips)]
    if not isinstance(blend, int) or isinstance(blend, bool) or blend < 0:  # pyright: ignore[reportUnnecessaryIsInstance] (MCP callers send any JSON type)
        raise ValueError(f"blend must be an int >= 0, not {blend!r}")
    for k, clip in enumerate(checked):
        neighbours = (k > 0) + (k < len(checked) - 1)
        if clip.length <= blend * neighbours:
            raise ValueError(f"clips[{k}] lasts {clip.length} frames, too few to blend {blend} frames with each of "
                             f"its {neighbours} neighbours; use a shorter blend or a longer clip")
    total = sum(c.length for c in checked) - blend * (len(checked) - 1)
    if total > _MAX_LENGTH:
        raise ValueError(f"the splice would last {total} frames, over {_MAX_LENGTH}")
    ch = characterize(obj) if root is None else None
    root = root if root is not None else (ch.bone("hips") if ch is not None else None)
    bones = armature_bones(obj)
    if root is None or root not in bones:
        raise ValueError(f"{obj.name!r} has no bone {root!r} to carry the motion")
    frame_axes = axes(canonical_frame(obj, ch)) if ch is not None else (Vector((1, 0, 0)), Vector((0, -1, 0)),
                                                                         Vector((0, 0, 1)))
    forward, up = frame_axes[1], frame_axes[2]
    keyed = _keyed(obj, checked)
    keyed.setdefault(root, set()).update(("location", "rotation"))

    # Each clip sampled, then its root moved and turned to carry on from the previous one.
    takes: list[list[Frame]] = []
    root_bone = bones[root]
    rest = root_bone.matrix_local.to_quaternion()
    above_rest = root_bone.parent.matrix_local.inverted() @ root_bone.matrix_local if root_bone.parent else \
        root_bone.matrix_local.copy()
    offsets: list[int] = []
    for k, clip in enumerate(checked):
        take = sample(obj, clip.action, [clip.start + i * clip.speed for i in range(clip.length)])
        if align_root and k > 0:
            anchor = takes[-1][len(takes[-1]) - blend if blend else len(takes[-1]) - 1]
            first = take[0]
            turn = Quaternion(xyz(up), _facing(anchor, root, rest, forward, up) - _facing(first, root, rest, forward, up))
            start_at = turn @ first.matrices[root].to_translation()
            shift = anchor.matrices[root].to_translation() - start_at
            shift -= up * shift.dot(up)
            moved = Matrix.Translation(xyz(shift)) @ turn.to_matrix().to_4x4()
            for frame in take:
                parent = root_bone.parent
                above = (frame.matrices[parent.name] @ above_rest) if parent is not None else above_rest
                frame.matrices[root] = moved @ frame.matrices[root]
                frame.bases[root] = above.inverted() @ frame.matrices[root]
        offsets.append(0 if k == 0 else offsets[-1] + len(takes[-1]) - blend)
        takes.append(take)

    def blended(index: int) -> dict[str, Matrix]:
        """The bases at frame ``index`` of the result: one clip's, or two cross-fading."""
        active = [(k, index - offsets[k]) for k in range(len(takes)) if 0 <= index - offsets[k] < len(takes[k])]
        if len(active) == 1:
            k, j = active[0]
            return takes[k][j].bases
        (k0, j0), (k1, j1) = active[-2], active[-1]
        weight = _smoothstep((j1 + 1) / (blend + 1))
        out: dict[str, Matrix] = {}
        for bone in keyed:
            a, b = takes[k0][j0].bases[bone], takes[k1][j1].bases[bone]
            (la, ra, sa), (lb, rb, sb) = a.decompose(), b.decompose()
            out[bone] = Matrix.LocRotScale(xyz(la.lerp(lb, weight)), ra.slerp(rb, weight), xyz(sa.lerp(sb, weight)))
        return out

    keys = Keys(obj)
    order = [b for b in (bone.name for bone in sorted(bones, key=lambda b: len(b.parent_recursive))) if b in keyed]
    for index in range(total):
        bases = blended(index)
        for bone in order:
            keys.basis(bone, bases[bone], location="location" in keyed[bone], scale="scale" in keyed[bone])
    made, slot = new_action(name if name is not None else "Splice", obj)
    start = checked[0].start
    try:
        keys.write(made, slot, start)
        if as_nla:
            _lay_out(obj, made.name, takes, offsets, keyed, order, blend, start)
    except BaseException:
        bpy.data.actions.remove(made)
        raise
    if not as_nla:
        assign(obj, made, slot)
    made["agent_splice"] = {
        "clips": [{"action": c.action.name, "start": c.start, "end": c.end, "speed": float(c.speed)} for c in checked],
        "blend": blend, "align_root": align_root, "root": root,
    }
    return made


def _lay_out(obj: bpy.types.Object, name: str, takes: list[list[Frame]], offsets: list[int],
             keyed: dict[str, set[str]], order: list[str], blend: int, start: int) -> None:
    """
    The aligned, retimed clips as NLA strips on two new tracks, cross-fading over their overlaps
    (clip k's last ``blend`` frames are clip k+1's first). All or nothing: on an error the tracks
    and actions made so far are removed.
    """
    animation = obj.animation_data or obj.animation_data_create()
    assert animation is not None
    tracks: list[bpy.types.NlaTrack] = []
    actions: list[bpy.types.Action] = []
    ramp = float(max(blend - 1, 0))  # the overlap spans blend frames: blend - 1 frames long
    try:
        for k in range(2):
            track = animation.nla_tracks.new()
            track.name = f"{name} {'AB'[k]}"
            tracks.append(track)
        for k, take in enumerate(takes):
            keys = Keys(obj)
            for frame in take:
                for bone in order:
                    keys.basis(bone, frame.bases[bone], location="location" in keyed[bone],
                               scale="scale" in keyed[bone])
            action, slot = new_action(f"{name}.{k + 1:02d}", obj)
            actions.append(action)
            keys.write(action, slot, 1)
            strip = tracks[k % 2].strips.new(action.name, start + offsets[k], action)
            strip.action_slot = slot
            strip.blend_in = ramp if k > 0 else 0.0
            strip.blend_out = ramp if k < len(takes) - 1 else 0.0
            strip.extrapolation = 'NOTHING' if k > 0 else 'HOLD_FORWARD'
    except BaseException:
        for track in tracks:
            animation.nla_tracks.remove(track)
        for action in actions:
            bpy.data.actions.remove(action)
        raise
    animation.action = None
