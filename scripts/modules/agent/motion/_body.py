# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""A characterised rig posed procedurally: its parts and axes, arm and leg poses, and keys."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import bpy
from mathutils import Matrix, Quaternion, Vector

from .._numbers import finite, shown
from ..mocap import _pose, character


@dataclass
class Leg:
    """A leg's bones and rest points (armature space)."""

    thigh: str
    calf: str
    foot: str
    toe: str | None
    hip: Vector
    ankle: Vector
    heel: Vector  # on the floor under the ankle
    ball: Vector  # where the foot bends: the toe's head, or the foot's tail
    length: float  # hip to knee to ankle
    straight: float  # hip to ankle
    tip: Vector | None  # the toe's tip, or None without a toe bone


@dataclass
class Arm:
    upper: str
    fore: str
    hand: str


def smoothstep(x: float) -> float:
    x = min(max(x, 0.0), 1.0)
    return x * x * (3.0 - 2.0 * x)


class Rig:
    """
    A humanoid armature (``mocap.character.characterize``) in its character axes: ``left``,
    ``forward`` and ``up`` in armature space, the floor under its feet, ``length`` its legs.
    """

    def __init__(self, obj: bpy.types.Object) -> None:
        self.obj: bpy.types.Object = obj
        ch = character.characterize(obj)  # ValueError naming the slots it cannot find
        self.ch: character.Characterization = ch
        axes = character.axes(character.canonical_frame(obj, ch))
        self.left: Vector = axes[0]
        self.forward: Vector = axes[1]
        self.up: Vector = axes[2]
        bones = _pose.bones(obj)
        self.rest: dict[str, Matrix] = {b.name: b.matrix_local.copy() for b in bones}
        self.solver: _pose.Solver = _pose.Solver(obj)
        self.modes: dict[str, str] = {b.name: b.rotation_mode for b in _pose.pose(obj).bones}

        def need(slot: str) -> str:
            name = ch.bone(slot)
            if name is None or name not in bones:
                raise ValueError(f"{obj.name!r} has no {slot} bone (characterize finds none)")
            return name

        self.hips: str = need("hips")
        ancestors = list(bones[self.hips].parent_recursive)
        self.root: str | None = ancestors[-1].name if ancestors else None
        self.spine: list[str] = [b for b in ch.chain("spine") if b in bones]
        self.neck: list[str] = [b for b in ch.chain("neck") if b in bones]
        self.head: str = need("head")
        sole: list[float] = []
        parts: dict[str, tuple[str, str, str, str | None]] = {}
        for side in ("l", "r"):
            toe = ch.bone(f"toe_{side}")
            parts[side] = (need(f"thigh_{side}"), need(f"calf_{side}"), need(f"foot_{side}"),
                           toe if toe is not None and toe in bones else None)
            for name in parts[side][2:]:
                if name is not None:
                    sole += [bones[name].head_local.dot(self.up), bones[name].tail_local.dot(self.up)]
        floor = min(sole)
        self.legs: dict[str, Leg] = {}
        for side, (thigh, calf, foot, toe) in parts.items():
            hip, knee, ankle = (bones[n].head_local.copy() for n in (thigh, calf, foot))
            ball = bones[toe].head_local.copy() if toe is not None else bones[foot].tail_local.copy()
            heel = ankle - self.up * (ankle.dot(self.up) - floor)
            self.legs[side] = Leg(thigh, calf, foot, toe, hip, ankle, heel, ball,
                                  (knee - hip).length + (ankle - knee).length, (ankle - hip).length,
                                  bones[toe].tail_local.copy() if toe is not None else None)
        self.length: float = sum(leg.length for leg in self.legs.values()) / 2.0
        self.arms: dict[str, Arm] = {}
        for side in ("l", "r"):
            names = [ch.bone(f"{part}_{side}") for part in ("upperarm", "forearm", "hand")]
            if all(n is not None and n in bones for n in names):
                upper, fore, hand = cast_names(names)
                self.arms[side] = Arm(upper, fore, hand)

    # Turns in character axes ----------------------------------------------------------------

    def yaw(self, degrees: float) -> Quaternion:
        """About up: positive turns the character to its left."""
        return Quaternion(self.up, math.radians(degrees))

    def lean(self, degrees: float) -> Quaternion:
        """About the left axis: positive tips up towards forward (a bow); negative swings a
        hanging limb forward and lifts the toes."""
        return Quaternion(self.left, math.radians(degrees))

    def roll(self, degrees: float) -> Quaternion:
        """About forward: positive tips up towards the character's right."""
        return Quaternion(self.forward, math.radians(degrees))

    def rest_rotation(self, name: str) -> Quaternion:
        return self.rest[name].to_quaternion()

    def position(self, name: str) -> Vector:
        """The bone's rest head."""
        return self.rest[name].to_translation()

    # Poses -------------------------------------------------------------------------------

    def arm(self, side: str, swing: float, elbow: float, out: float = 10.0, base: Quaternion | None = None
            ) -> dict[str, Quaternion]:
        """
        Armature-space rotations hanging ``side``'s arm ``out`` degrees from the body, swung
        ``swing`` degrees forward and bent ``elbow`` degrees forward at the elbow (all then
        turned by ``base``, the chest's turn).
        """
        arm = self.arms[side]
        outward = self.left if side == "l" else -self.left
        hanging = (-self.up * math.cos(math.radians(out)) + outward * math.sin(math.radians(out)))
        turn = base if base is not None else Quaternion()
        direction = turn @ self.lean(-swing) @ hanging
        rest = (self.rest[arm.upper].to_3x3() @ Vector((0.0, 1.0, 0.0))).normalized()
        delta = rest.rotation_difference(direction)
        bend = Quaternion(turn @ self.left, math.radians(-elbow))
        return {arm.upper: delta @ self.rest_rotation(arm.upper),
                arm.fore: bend @ delta @ self.rest_rotation(arm.fore),
                arm.hand: bend @ delta @ self.rest_rotation(arm.hand)}

    def foot(self, side: str, pitch: float, turn: float = 0.0, toe_bend: float = 0.0) -> dict[str, Quaternion]:
        """Armature-space rotations of ``side``'s foot pitched ``pitch`` degrees toe-up and turned
        ``turn`` degrees left, its toe bent up ``toe_bend`` more."""
        leg = self.legs[side]
        out = {leg.foot: self.yaw(turn) @ self.lean(-pitch) @ self.rest_rotation(leg.foot)}
        if leg.toe is not None:
            out[leg.toe] = self.yaw(turn) @ self.lean(-(pitch + toe_bend)) @ self.rest_rotation(leg.toe)
        return out

    def pivot(self, side: str, pitch: float) -> Vector:
        """How far the ankle moves when the foot pitches ``pitch`` degrees toe-up about its heel
        (or toe-down about its ball, for a negative pitch)."""
        leg = self.legs[side]
        centre = leg.heel if pitch > 0.0 else leg.ball
        return (centre + self.lean(-pitch) @ (leg.ankle - centre)) - leg.ankle

    def toe_floor(self, side: str, pitch: float, lift: float) -> float:
        """The least ``side``'s toe may point up, degrees from its rest (``foot``'s ``pitch + toe_bend``),
        for its tip to stay on or above the floor while the foot is pitched ``pitch`` about ``pivot``'s
        centre and lifted ``lift`` metres. Minus infinity (no bound) without a toe bone, for a toe
        bone that does not point forward (its tail then says nothing about where the toes reach), and
        while the tip cannot reach the floor."""
        leg = self.legs[side]
        if leg.tip is None:
            return -math.inf
        centre = leg.heel if pitch > 0.0 else leg.ball
        ball = centre + self.lean(-pitch) @ (leg.ball - centre)
        height = (ball - leg.heel).dot(self.up) + lift
        toe = leg.tip - leg.ball
        rise, ahead = toe.dot(self.up), toe.dot(self.forward)
        length = math.hypot(rise, ahead)
        if ahead <= 1e-3 * leg.length or height >= length:
            return -math.inf
        # Pointed up by an angle a, the tip rises length * sin(a + atan2(rise, ahead)) over the ball; with
        # the toe pointing forward, atan2 is within 90 degrees of level, the branch the rest pose is on.
        return math.degrees(math.asin(min(1.0, -height / length)) - math.atan2(rise, ahead))

    def solve(self, bases: Mapping[str, Matrix], rotations: Mapping[str, Quaternion],
              heads: Mapping[str, Vector] | None = None) -> tuple[dict[str, Matrix], dict[str, Matrix]]:
        """Pose matrices and new bases, as ``mocap._pose.Solver.solve``."""
        return self.solver.solve(dict(bases), dict(rotations), dict(heads or {}))

    def legs_to(self, matrices: Mapping[str, Matrix], goals: Mapping[str, Vector]) -> dict[str, Quaternion]:
        """Armature-space thigh and calf rotations putting each ``goals`` side's ankle at its goal,
        from the pose ``matrices`` (the knee bending the way it bends there, else forward)."""
        out: dict[str, Quaternion] = {}
        for side, goal in goals.items():
            leg = self.legs[side]
            hip, knee, ankle = (matrices[n].to_translation() for n in (leg.thigh, leg.calf, leg.foot))
            upper, lower = _pose.two_bone_ik(hip, knee, ankle, goal, self.forward)
            out[leg.thigh] = upper @ matrices[leg.thigh].to_quaternion()
            out[leg.calf] = lower @ upper @ matrices[leg.calf].to_quaternion()
        return out

    def identity(self) -> dict[str, Matrix]:
        return {name: Matrix.Identity(4) for name in self.rest}


def cast_names(names: Sequence[str | None]) -> tuple[str, str, str]:
    a, b, c = names
    assert a is not None and b is not None and c is not None
    return a, b, c


def new_action(obj: bpy.types.Object, name: str, frames: Sequence[Mapping[str, Matrix]],
               moved: Sequence[str], *, start: int = 1, cyclic: bool = False) -> bpy.types.Action:
    """
    A new action keying, one frame each from ``start``, the bones in ``frames`` (each frame's
    bases): rotations, and locations for ``moved``; made the armature's (an action it replaces
    keeps a fake user if the armature was its only user). Removed again if keying fails.
    """
    keys = _pose.Keys(obj)
    for bases in frames:
        for bone, basis in bases.items():
            keys.basis(bone, basis, location=bone in moved)
    action, slot = _pose.new_action(name, obj)
    try:
        keys.write(action, slot, start)
        if cyclic:
            action.use_frame_range = True
            action.frame_start, action.frame_end = start, start + len(frames) - 1
            action.use_cyclic = True
    except BaseException:
        bpy.data.actions.remove(action)
        raise
    play(obj, action, slot)
    return action


def play(obj: bpy.types.Object, action: bpy.types.Action, slot: bpy.types.ActionSlot) -> None:
    """Make ``action`` the armature's; one it replaces keeps a fake user if only the armature used it."""
    replaced = obj.animation_data.action if obj.animation_data is not None else None
    if replaced is not None and replaced != action and replaced.users == 1 and not replaced.use_fake_user:
        replaced.use_fake_user = True
    _pose.assign(obj, action, slot)


class Playing:
    """What an armature plays now (its action, slot and that action's fake-user flag), to put back."""

    def __init__(self, obj: bpy.types.Object) -> None:
        self.obj: bpy.types.Object = obj
        animation = obj.animation_data
        self.had: bool = animation is not None
        self.action: bpy.types.Action | None = animation.action if animation is not None else None
        self.slot: bpy.types.ActionSlot | None = animation.action_slot if animation is not None else None
        self.kept: bool = self.action.use_fake_user if self.action is not None else False

    def restore(self) -> None:
        """Play it again, as it was."""
        animation = self.obj.animation_data
        if self.action is not None:
            self.action.use_fake_user = self.kept
            animation = animation or self.obj.animation_data_create()
            assert animation is not None
            animation.action = self.action
            if self.slot is not None:
                animation.action_slot = self.slot
        elif not self.had:
            self.obj.animation_data_clear()
        elif animation is not None:
            animation.action = None


def check_name(name: object, default: str) -> str:
    if name is None:
        return default
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"name must be a non-empty string, not {name!r}")
    return name


def check_number(value: object, arg: str, *, low: float = 0.0, high: float = math.inf, inclusive: bool = False
                 ) -> float:
    """``value`` as a finite number above ``low`` (or at it, if ``inclusive``) and at most ``high``."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{arg} must be a number, not {value!r}")
    number = float(value) if finite(value) else math.nan
    if not finite(number) or number > high or (number < low if inclusive else number <= low):
        bound = f"{'at least' if inclusive else 'over'} {low:g}" + (f" and at most {high:g}" if high < math.inf else "")
        raise ValueError(f"{arg} must be {bound}, not {shown(value)}")
    return number


def check_flag(value: object, arg: str) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{arg} must be True or False, not {value!r}")
    return value


def scene_fps() -> float:
    scene = bpy.context.scene
    return scene.render.fps / scene.render.fps_base
