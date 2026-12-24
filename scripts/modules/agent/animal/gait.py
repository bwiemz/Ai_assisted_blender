# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Four-legged gaits: a walk, trot, pace, canter and gallop, and standing, as loops keyed on a rig's controls.

A gait is when each foot comes down and for how much of the stride it stays there. How long a stride is at a
speed follows from the legs' length: animals of any size that move alike have the same Froude number, speed
squared over gravity times hip height, and a stride of about 2.4 hip heights times its 0.3rd power (R. McN.
Alexander). The feet's paths follow from that; the trunk rises and falls on them; the legs are solved to them.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import NamedTuple

import bpy
import numpy as np
import numpy.typing as npt
from mathutils import Matrix, Quaternion, Vector

from .._numbers import shown
from ..mocap import _pose
from ..motion import _body
from ..schema import suggest
from .rig import LEGS, MARK

__all__ = ("GAITS", "gait")

Floats = npt.NDArray[np.float64]

_GRAVITY = 9.81
_REACH = 0.985  # how straight the upper two bones of a leg get
_HEEL = 40  # how far a heel turns, degrees, for a leg to reach
_EASY = 12  # and how far before the trunk sinks instead
_PUSH = 0.11  # how long a foot rolls over its toes before it leaves, in strides (half its time down at most)
_ROLL = 38.0  # how far it has by the end, degrees
_DEEPEST = 0.22  # how far the trunk may sink for the legs to reach, in hip heights
_SOFT = 0.08  # how long the trunk takes to sink and rise again, in strides
_FEET = ("hind_l", "fore_l", "hind_r", "fore_r")


@dataclass(frozen=True)
class _Gait:
    """
    :ivar down: When each foot of ``_FEET`` lands, in strides.
    :ivar duty: How much of the stride a foot is down.
    :ivar froude: The usual speed.
    :ivar lift: How high the feet go, in hip heights: hind, front.
    :ivar bob: How far each end of the trunk rises over its standing feet (a walk: over straight legs) or sinks
        onto them (a run: onto springs, under 0), in hip heights.
    :ivar flex: How far the back bends as the legs gather and reach, as a share of what the kind's can.
    :ivar nod: The head's nod, degrees.
    """

    down: tuple[float, float, float, float]
    duty: float
    froude: float
    lift: tuple[float, float]
    bob: float
    flex: float
    nod: float
    sway: float = 0.0
    yaw: float = 0.0


GAITS: Mapping[str, _Gait] = {
    "WALK": _Gait((0.0, 0.25, 0.5, 0.75), 0.64, 0.16, (0.13, 0.17), 0.018, 0.0, 4.0, sway=0.02, yaw=4.0),
    "TROT": _Gait((0.0, 0.5, 0.5, 0.0), 0.44, 0.9, (0.2, 0.25), -0.045, 0.0, 1.0, yaw=2.0),
    "PACE": _Gait((0.0, 0.0, 0.5, 0.5), 0.46, 0.8, (0.18, 0.22), -0.04, 0.0, 1.5, sway=0.045, yaw=2.0),
    "CANTER": _Gait((0.28, 0.58, 0.0, 0.3), 0.38, 1.8, (0.24, 0.3), -0.06, 0.5, 5.0),
    "GALLOP": _Gait((0.1, 0.58, 0.0, 0.47), 0.26, 4.5, (0.3, 0.38), -0.07, 1.0, 5.0),
}
_NAMES = (*GAITS, "STAND")


def _ease(x: Floats) -> Floats:
    return x * x * (3.0 - 2.0 * x)


class _Rig:
    """An animal's rig read at rest, in armature space."""

    def __init__(self, obj: bpy.types.Object) -> None:
        self.obj: bpy.types.Object = obj
        bones = _pose.bones(obj) if MARK in obj else []
        needed = {"root", "body", "pelvis", *(bone for leg in LEGS.values() for bone in leg)}
        if not needed <= {bone.name for bone in bones}:
            raise ValueError(f"{obj.name!r} is not an animal's rig: make one with animal.rig")
        self.rest: dict[str, Matrix] = {bone.name: bone.matrix_local.copy() for bone in bones}
        self.solver: _pose.Solver = _pose.Solver(obj)
        self.up: Vector = (obj.matrix_world.to_3x3().inverted() @ Vector((0.0, 0.0, 1.0))).normalized()
        self.scale: float = obj.matrix_world.median_scale  # metres of the scene to one of the armature
        balls = {foot: self.at(f"{foot[:4]}_toes_{foot[-1]}") for foot in _FEET}
        ahead = balls["fore_l"] + balls["fore_r"] - balls["hind_l"] - balls["hind_r"]
        ahead -= self.up * ahead.dot(self.up)
        self.trunk: float = 0.5 * ahead.length
        self.forward: Vector = ahead.normalized()
        self.left: Vector = _pose.cross(self.up, self.forward)
        self.balls: dict[str, Vector] = balls
        self.toes: dict[str, Vector] = {foot: _tail(obj, LEGS[foot][4]) for foot in _FEET}
        self.ankles: dict[str, Vector] = {foot: self.at(LEGS[foot][3]) for foot in _FEET}
        self.floor: float = self.at("root").dot(self.up)
        self.hips: float = 0.5 * sum(self.at(f"thigh_{s}").dot(self.up) for s in "lr") - self.floor
        self.limbs: dict[str, tuple[float, float]] = {}
        for foot in _FEET:
            top, middle, low = (self.at(LEGS[foot][k]) for k in (1, 2, 3))
            self.limbs[foot] = (middle - top).length, (low - middle).length
        #: How far a foot is one whose sole goes to its heel: 0 a dog's, 1 a bear's.
        self.flat: dict[str, float] = {}
        for foot in _FEET:
            heel = self.ankles[foot] - balls[foot]
            self.flat[foot] = min(1.0, max(0.0, (-heel.dot(self.forward) / max(heel.dot(self.up), 1e-9) - 0.75) / 0.2))
        self.reach: dict[str, float] = {foot: _REACH * sum(limb) for foot, limb in self.limbs.items()}
        #: The bones to key: the controls, and those turned themselves.
        solved = {bone for leg in LEGS.values() for bone in leg[1:]} | {name for name in self.rest if name.startswith("mch_")}
        self.keyed: list[str] = [name for name in self.rest if name not in solved]
        self.tail: list[str] = sorted(name for name in self.rest if name.startswith("tail_"))
        self.ears: list[str] = [name for name in ("ear_l", "ear_r") if name in self.rest]

    def at(self, bone: str) -> Vector:
        return self.rest[bone].to_translation()

    def turn(self, name: str) -> Quaternion:
        return self.rest[name].to_quaternion()

    def lean(self, degrees: float) -> Quaternion:
        """About its left side: positive tips what is up towards the front."""
        return Quaternion(self.left, math.radians(degrees))

    def yaw(self, degrees: float) -> Quaternion:
        return Quaternion(self.up, math.radians(degrees))

    def roll(self, degrees: float) -> Quaternion:
        return Quaternion(self.forward, math.radians(degrees))


def _tail(obj: bpy.types.Object, bone: str) -> Vector:
    return _pose.bones(obj)[bone].tail_local.copy()


@dataclass
class _Paths:
    """Each foot over the stride, one value a frame: how far ahead of its place, how high, and how it is held."""

    ahead: dict[str, Floats]
    height: dict[str, Floats]
    down: dict[str, Floats]  # 0 in the air to 1 with the whole weight on it
    swing: dict[str, Floats]  # how far through the air, 0 to 1; 0 on the ground
    near: dict[str, Floats]  # 1 on the ground, falling to 0 as it leaves and before it lands
    roll: dict[str, Floats]  # how far it has rolled over its toes, 0 to 1: up to 1 as it leaves, back through the air


def _paths(model: _Gait, count: int, stance: float, lift: tuple[float, float], places: Mapping[str, float]) -> _Paths:
    phase = np.arange(count) / count
    push = min(0.5, _PUSH / model.duty)
    out = _Paths({}, {}, {}, {}, {}, {})
    for foot, lands in zip(_FEET, model.down, strict=True):
        at = (phase - lands) % 1.0
        on = at < model.duty
        t = np.clip(at / model.duty, 0.0, 1.0)
        u = np.clip((at - model.duty) / (1.0 - model.duty), 0.0, 1.0)
        # On the ground it goes back with the ground; through the air it leaves and comes down at the
        # ground's own speed.
        slope = -stance * (1.0 - model.duty) / model.duty
        a, b = -0.5 * stance, 0.5 * stance
        through = ((2.0 * u ** 3 - 3.0 * u ** 2 + 1.0) * a + (u ** 3 - 2.0 * u ** 2 + u) * slope
                   + (3.0 * u ** 2 - 2.0 * u ** 3) * b + (u ** 3 - u ** 2) * slope)
        out.ahead[foot] = np.where(on, b - stance * t, through) + places[foot]
        rise = np.sin(np.pi * u ** 0.8) ** 1.5
        out.height[foot] = np.where(on, 0.0, rise * lift[0 if foot.startswith("hind") else 1])
        out.down[foot] = np.where(on, np.sin(np.pi * t), 0.0)
        out.swing[foot] = np.where(on, 0.0, u)
        out.near[foot] = np.where(on, 1.0, _ease(np.clip(np.maximum(1.0 - u / 0.3, (u - 0.7) / 0.3), 0.0, 1.0)))
        out.roll[foot] = np.where(on, np.clip((t - 1.0) / push + 1.0, 0.0, 1.0) ** 2, 1.0 - _ease(np.minimum(u / 0.85, 1.0)))
    return out


class _Goal(NamedTuple):
    """Where a foot goes: the ball's place, the toes' pitch and the cannon's turn (degrees, positive to the front), and
    the ``least`` it may turn: under 0 the heel goes down, which a flat foot's on the ground does not."""

    ball: Vector
    pitch: float
    cannon: float
    least: float = -90.0


def _smooth(values: Floats, harmonics: int) -> Floats:
    """A loop's first few harmonics, its mean taken off."""
    waves = np.fft.rfft(values)
    waves[0] = 0.0
    waves[harmonics + 1:] = 0.0
    return np.fft.irfft(waves, len(values))


def _over(needs: Floats, reach: int) -> Floats:
    """A smooth loop that is nowhere under ``needs``: the highest within ``reach`` frames, softened over as many."""
    if reach < 1:
        return needs
    shifts = range(-reach, reach + 1)
    wide = np.max([np.roll(needs, shift) for shift in shifts], axis=0)
    weights = np.hanning(2 * reach + 3)[1:-1]
    soft = np.sum([np.roll(wide, shift) * weight for shift, weight in zip(shifts, weights, strict=True)], axis=0)
    return np.asarray(soft / weights.sum(), dtype=np.float64)


def _heel(ankle: Vector, ball: Vector, hip: Vector, want: float, left: Vector, most: int = _HEEL, down: float = _HEEL
          ) -> tuple[float, float]:
    """The least turn about the ball (degrees, positive towards the front) that brings the ankle within ``want`` of
    the hip, and how far off it still is with the ``most`` it may turn (``down`` with the heel to the ground)."""

    def off(degrees: float) -> float:
        return (ball + Quaternion(left, math.radians(degrees)) @ (ankle - ball) - hip).length - want

    if off(0.0) <= 0.0:
        return 0.0, 0.0
    sign = 1.0 if off(0.5) < off(-0.5) else -1.0
    if sign < 0.0:
        most = min(most, max(0, int(down)))
    last = off(0.0)
    for step in range(1, most + 1):
        now = off(sign * step)
        if now <= 0.0:
            near, far = step - 1.0, float(step)
            for _ in range(10):
                middle = 0.5 * (near + far)
                near, far = (near, middle) if off(sign * middle) <= 0.0 else (middle, far)
            return sign * far, 0.0
        if now >= last:
            return sign * (step - 1.0), last
        last = now
    return sign * most, last


def _timed(model: _Gait, rig: _Rig, speed: float | None, stride: float | None, frames: int | None, fps: float
           ) -> tuple[int, float]:
    """The stride's frames, and its length in the armature's own metres."""
    tall = rig.hips * rig.scale
    if speed is not None and stride is not None and frames is not None:
        raise ValueError("give two of speed, stride and frames: they make the third")
    if frames is not None:
        if isinstance(frames, bool) or not isinstance(frames, int):  # pyright: ignore[reportUnnecessaryIsInstance] (MCP callers send any JSON type)
            raise TypeError(f"frames must be a whole number, not {shown(frames)}")
        if not 6 <= frames <= 1000:
            raise ValueError(f"frames must be 6 to 1000, not {frames}")
    weight = _GRAVITY * tall
    froude = model.froude if stride is None else (stride / (2.4 * tall)) ** (1.0 / 0.3)
    pace: float = math.sqrt(froude * weight) if speed is None else speed  # metres a second
    if stride is None:
        stride = 2.4 * tall * float((pace * pace / weight) ** 0.3)
    if frames is None:
        exact = fps * stride / pace
        if exact > 1000.0:
            raise ValueError(f"a stride of {stride:.3g} m at {pace:.3g} m/s takes {exact:.0f} frames: give a higher speed")
        frames = max(6, round(exact))
        if speed is None:
            return frames, stride / rig.scale
    return frames, (stride if speed is None else speed * frames / fps) / rig.scale


def gait(armature: bpy.types.Object, gait: str = "WALK", *, speed: float | None = None, stride: float | None = None,
         frames: int | None = None, in_place: bool = True, lift: float = 1.0, bounce: float = 1.0, tail: float = 1.0,
         name: str | None = None) -> bpy.types.Action:
    """
    Make one of ``rig``'s animals walk, trot, pace, canter, gallop or stand breathing: one stride keyed on
    its controls into a new action it then plays, which loops (its last frame is its first).

    Speed, stride and the stride's frames make each other; by default they are what suits an animal of its
    size. The standing feet do not slide over the ground, which moves by at the gait's speed. After its last
    frame, and before its first, the action goes round again, or on for another stride.

    :param gait: WALK (each foot by itself), TROT (diagonal pairs), PACE (both feet of a side, as a camel),
        CANTER (three beats), GALLOP or STAND.
    :param speed: Metres a second.
    :param stride: Metres a stride, all four feet once.
    :param frames: The stride's length in frames.
    :param in_place: It stays where it is, its feet going back under it, as games want; otherwise the ``root`` bone
        carries it on a stride a loop.
    :param lift: How high the feet go, 1 the usual.
    :param bounce: How much the trunk moves, 1 the usual.
    :param tail: How much the tail swings, 1 the usual.
    :param name: The action's name; by default the gait's.
    :return: The new action. Its ``agent_speed`` is its speed in metres a second.
    :raises TypeError: For a non-armature or an argument of the wrong type.
    :raises ValueError: For an armature ``rig`` did not make, an unknown gait, or a stride too long for its legs.
    """
    obj = _pose.armature(armature, "armature")
    key = str(gait).upper()
    if key not in _NAMES:
        raise ValueError(f"gait must be one of {', '.join(_NAMES)}, not {shown(gait)}{suggest(key, _NAMES)}")
    speed = None if speed is None else _body.check_number(speed, "speed")
    stride = None if stride is None else _body.check_number(stride, "stride")
    _ = _body.check_flag(in_place, "in_place")
    lift, bounce, tail = (_body.check_number(value, what, high=3.0, inclusive=True)
                          for value, what in ((lift, "lift"), (bounce, "bounce"), (tail, "tail")))
    label = _body.check_name(name, key.title())
    rig = _Rig(obj)
    fps = _body.scene_fps()
    if key == "STAND":
        if speed is not None or stride is not None:
            raise ValueError("standing has no speed or stride")
        count = round(4.0 * fps) if frames is None else _timed(GAITS["WALK"], rig, None, None, frames, fps)[0]
        poses, length = _standing(rig, count, bounce, tail), 0.0
    else:
        model = GAITS[key]
        count, length = _timed(model, rig, speed, stride, frames, fps)
        if length * model.duty > 1.75 * rig.hips:
            raise ValueError(f"a stride of {length * rig.scale:.2f} m is too long for legs of {rig.hips * rig.scale:.2f} m in a "
                             f"{key.lower()}: lower the speed or the stride")
        poses = _moving(rig, model, count, length, 0.0 if in_place else length, lift, bounce, tail)
    moved = ["root", "body", *(f"ctrl_{foot[:4]}_foot_{foot[-1]}" for foot in _FEET)]
    action = _body.new_action(obj, label, poses, moved, start=1, cyclic=True)
    _go_on(obj, action, None if in_place else "root")
    action["agent_speed"] = length * rig.scale * fps / count
    return action


def _go_on(obj: bpy.types.Object, action: bpy.types.Action, carrier: str | None) -> None:
    """Loop an action's curves for ever, the carrier's place going on from where it got to."""
    animation = obj.animation_data
    assert animation is not None and animation.action_slot is not None
    path = None if carrier is None else _pose.bone_path(carrier, "location")
    for curve in _pose.channelbag(action, animation.action_slot).fcurves:
        cycles = curve.modifiers.new('CYCLES')
        cycles.mode_before = cycles.mode_after = 'REPEAT_OFFSET' if curve.data_path == path else 'REPEAT'


def _standing(rig: _Rig, count: int, bounce: float, tail: float) -> list[dict[str, Matrix]]:
    """Breathing, its weight going from side to side, looking about a little."""
    out: list[dict[str, Matrix]] = []
    for k in range(count + 1):
        a = 2.0 * math.pi * k / count
        breath = math.sin(2.0 * a)
        turns = {"body": rig.roll(0.5 * bounce * math.sin(a)) @ rig.turn("body")}
        heads = {"body": rig.at("body") + rig.left * (0.012 * rig.hips * bounce * math.sin(a))
                 + rig.up * (0.006 * rig.hips * bounce * (breath - 1.0))}
        held = Quaternion()
        for bone, pitch, side in (("spine_02", 0.5 * breath, 0.0), ("neck_01", -1.2 * breath, 1.5 * math.sin(a + 0.6)),
                                  ("neck_02", -1.0 * breath, 2.5 * math.sin(a + 0.4)), ("head", 1.5 * breath, 3.0 * math.sin(a + 0.2))):
            held = rig.yaw(side * bounce) @ rig.lean(pitch * bounce) @ held
            turns[bone] = held @ rig.turn(bone)
        _wag(rig, turns, Quaternion(), a, 5.0 * tail, 0.0, 1)
        for i, ear in enumerate(rig.ears):
            flick = max(0.0, math.sin(a + 2.2 * i)) ** 24
            turns[ear] = held @ rig.lean(-14.0 * bounce * flick) @ rig.turn(ear)
        out.append(_solved(rig, turns, heads, {}))
    return out


def _wag(rig: _Rig, turns: dict[str, Quaternion], carried: Quaternion, a: float, side: float, updown: float, beats: int) -> None:
    """The tail after the hips, each bone later than the one before."""
    held = carried
    for i, bone in enumerate(rig.tail):
        late = beats * a - 0.75 * (i + 1)
        held = carried.slerp(Quaternion(), 0.5) @ rig.yaw(side * (i + 1) * 0.6 * math.sin(late)) @ rig.lean(
            updown * (i + 1) * 0.6 * math.sin(late))
        turns[bone] = held @ rig.turn(bone)


def _solved(rig: _Rig, turns: dict[str, Quaternion], heads: dict[str, Vector], goals: Mapping[str, _Goal]) -> dict[str, Matrix]:
    """The bases of a pose: its trunk by ``turns`` and ``heads``, each foot at its goal, the heel lifted where the leg
    would not reach."""
    identity = {name: Matrix.Identity(4) for name in rig.rest}
    if goals:
        matrices, _ = rig.solver.solve(identity, turns, heads)
        for foot, goal in goals.items():
            foot_bone, heel_bone = (f"ctrl_{foot[:4]}_{what}_{foot[-1]}" for what in ("foot", "heel"))
            hip = matrices[LEGS[foot][1]].to_translation()
            more, short = _heel(_ankle(rig, foot, goal), goal.ball, hip, rig.reach[foot], rig.left,
                                down=goal.cannon - goal.least)
            heads[foot_bone] = goal.ball + (hip - goal.ball).normalized() * short
            turns[foot_bone] = rig.lean(goal.pitch) @ rig.turn(foot_bone)
            turns[heel_bone] = rig.lean(goal.cannon + more) @ rig.turn(heel_bone)
    _, bases = rig.solver.solve(identity, turns, heads)
    # Every control is keyed, so nothing of what it did before stays.
    return {**{name: Matrix.Identity(4) for name in rig.keyed}, **bases}


def _ankle(rig: _Rig, foot: str, goal: _Goal) -> Vector:
    return goal.ball + rig.lean(goal.cannon) @ (rig.ankles[foot] - rig.balls[foot])


def _sinking(rig: _Rig, foot: str, goal: _Goal, hip: Vector) -> float:
    """How far a hip must sink for the leg to reach a foot on the ground."""
    ankle, reach, deepest = _ankle(rig, foot, goal), rig.reach[foot], _DEEPEST * rig.hips

    def reaches(down: float) -> bool:
        return _heel(ankle, goal.ball, hip - rig.up * down, reach, rig.left, _EASY, goal.cannon - goal.least)[1] <= 0.0

    if reaches(0.0):
        return 0.0
    if not reaches(deepest):
        return deepest
    low, high = 0.0, deepest
    for _ in range(12):
        middle = 0.5 * (low + high)
        low, high = (low, middle) if reaches(middle) else (middle, high)
    return high


def _moving(rig: _Rig, model: _Gait, count: int, stride: float, travel: float, lift: float, bounce: float, tail: float
            ) -> list[dict[str, Matrix]]:
    tall = rig.hips
    stance = stride * model.duty
    # The feet stand about under the hips and the shoulders.
    places = {foot: 0.35 * (rig.at(LEGS[foot][1]) - rig.balls[foot]).dot(rig.forward) for foot in _FEET}
    paths = _paths(model, count, stance, (lift * model.lift[0] * tall, lift * model.lift[1] * tall), places)
    phase = np.arange(count) / count
    # Each end of the trunk over its feet.
    ends = {end: _smooth(paths.down[f"{end}_l"] + paths.down[f"{end}_r"], 2) * model.bob * tall * bounce for end in ("hind", "fore")}
    # The legs gathered under it, or reaching out.
    apart = sum(paths.ahead[f"fore_{s}"] - paths.ahead[f"hind_{s}"] for s in "lr")
    gather = -_smooth(np.asarray(apart), 1)
    gather = gather / max(float(np.abs(gather).max()), 1e-9)
    supple = float(rig.obj.get("agent_supple", 10.0)) * model.flex * bounce
    side = 2.0 * np.pi * phase
    beats = 1 if model.flex > 0.0 else 2
    lengths = {foot: (rig.at(LEGS[foot][1]) - rig.balls[foot]).length for foot in _FEET}
    identity = {name: Matrix.Identity(4) for name in rig.rest}

    def pose(i: int) -> tuple[dict[str, Quaternion], dict[str, Vector], dict[str, _Goal]]:
        fore, hind = float(ends["fore"][i]), float(ends["hind"][i])
        pitch = -math.degrees(math.atan2(fore - hind, rig.trunk * 2.0))  # nose up is under 0
        swing = {foot: (float(paths.ahead[foot][i]) - places[foot]) / max(0.5 * stance, 1e-9) for foot in _FEET}
        hips = model.yaw * bounce * 0.5 * (swing["hind_r"] - swing["hind_l"])
        chest = model.yaw * bounce * 0.5 * (swing["fore_r"] - swing["fore_l"])
        sway = model.sway * tall * bounce * math.cos(float(side[i]) - 2.0 * math.pi * 0.5 * model.duty)
        bend = supple * float(gather[i])
        body = rig.lean(pitch)
        heads = {"body": rig.at("body") + rig.left * sway + rig.up * 0.5 * (fore + hind)}
        turns = {"body": body @ rig.turn("body")}
        # Gathered, the hips tuck under and the back arches between them and the shoulders.
        turns["pelvis"] = body @ rig.yaw(hips) @ rig.lean(-bend) @ rig.turn("pelvis")
        for bone, share in (("spine_01", 0.45), ("spine_02", -0.15), ("spine_03", -0.5)):
            t = (share + 0.5) / 0.95
            turns[bone] = body @ rig.yaw(hips * t + chest * (1.0 - t)) @ rig.lean(-bend * (2.0 * share if share > 0 else share)) @ rig.turn(bone)
        nod = model.nod * bounce * math.sin(beats * float(side[i]) + 0.8)
        for bone, share in (("neck_01", 0.5), ("neck_02", 0.8), ("head", 1.0)):
            level = body.slerp(Quaternion(), share)
            turns[bone] = level @ rig.yaw(chest * (1.0 - share)) @ rig.lean(nod * (share if bone != "head" else 0.4)) @ rig.turn(bone)
        for ear in rig.ears:
            turns[ear] = rig.lean(-0.8 * model.nod * bounce * math.sin(beats * float(side[i]) - 0.4) - (12.0 if model.flex else 0.0)) @ rig.turn(ear)
        _wag(rig, turns, body, float(side[i]), 7.0 * tail if not model.flex else 2.0 * tail, 5.0 * tail * (1.0 if beats == 1 else 0.5), beats if model.flex else 1)
        goals: dict[str, _Goal] = {}
        for foot in _FEET:
            front = foot.startswith("fore")
            if front:
                blade = f"scapula_{foot[-1]}"
                turns[blade] = body @ rig.lean(-9.0 * max(-1.4, min(1.4, swing[foot]))) @ rig.turn(blade)
            ahead, height, u, over = (float(v[foot][i]) for v in (paths.ahead, paths.height, paths.swing, paths.roll))
            # The leg's own lean from the hip to the ball, which the cannon goes along with.
            leg = math.degrees(math.atan2(ahead - places[foot], lengths[foot]))
            fold = math.sin(math.pi * u ** 0.75) ** 1.2 if u > 0.0 else 0.0
            if front:
                cannon = -0.85 * leg + 58.0 * lift * fold * (model.lift[1] / 0.3) ** 0.5
                curl = 50.0 * fold + _ROLL * over
            else:
                cannon = -0.75 * leg - 14.0 * lift * fold * (model.lift[0] / 0.25) ** 0.5
                curl = 30.0 * fold + _ROLL * over
            # Leaving the ground it rolls over its toes, whose tips stay.
            toe = rig.toes[foot] - rig.balls[foot]
            tip = rig.lean(_ROLL * over) @ toe
            ball = rig.balls[foot] + rig.forward * ahead + (toe - tip)
            dropped = (rig.lean(curl) @ toe - tip).dot(rig.up)
            least = -_HEEL * (1.0 - rig.flat[foot] * float(paths.near[foot][i]))
            goals[foot] = _Goal(ball + rig.up * max(height, -dropped), curl, max(cannon, least), least)
        return turns, heads, goals

    def lacking(end: str) -> Floats:
        """How far an end of the trunk must sink, frame by frame, for its legs to reach where they stand."""
        needs = np.zeros(count)
        for i in range(count):
            turns, heads, goals = pose(i)
            matrices, _ = rig.solver.solve(identity, turns, heads)
            for foot in (f"{end}_l", f"{end}_r"):
                if paths.swing[foot][i] == 0.0:
                    needs[i] = max(needs[i], _sinking(rig, foot, goals[foot], matrices[LEGS[foot][1]].to_translation()))
        return needs

    # Each end sinks as its legs land and leave, and rises between; what is still lacking then, all along.
    sinks = {end: _over(lacking(end), max(1, round(_SOFT * count))) for end in ("hind", "fore")}
    ends = {end: ends[end] - sinks[end] for end in ends}
    sink = max(0.01 * tall, *(float(lacking(end).max()) for end in ends))
    poses = [pose(i) for i in range(count)]
    # A heel turns for its leg to reach before it must, and back after.
    for foot in _FEET:
        turned = np.zeros(count)
        for i, (turns, heads, goals) in enumerate(poses):
            matrices, _ = rig.solver.solve(identity, turns, {"body": heads["body"] - rig.up * sink})
            hip = matrices[LEGS[foot][1]].to_translation()
            goal = goals[foot]
            turned[i] = _heel(_ankle(rig, foot, goal), goal.ball, hip, rig.reach[foot], rig.left, down=goal.cannon - goal.least)[0]
        soft = max(1, round(0.5 * _SOFT * count))
        more = _over(np.maximum(turned, 0.0), soft) - _over(np.maximum(-turned, 0.0), soft)
        for i, (_turns, _heads, goals) in enumerate(poses):
            goals[foot] = goals[foot]._replace(cannon=max(goals[foot].cannon + float(more[i]), goals[foot].least))
    out: list[dict[str, Matrix]] = []
    for k in range(count + 1):
        turns, heads, goals = poses[k % count]
        gone = rig.forward * (travel * k / count)
        heads = {"body": heads["body"] - rig.up * sink + gone, "root": rig.at("root") + gone}
        turns = {**turns, "root": rig.turn("root")}
        out.append(_solved(rig, turns, heads, {foot: goal._replace(ball=goal.ball + gone) for foot, goal in goals.items()}))
    return out


def feet(armature: bpy.types.Object) -> Sequence[str]:
    """The names of the bones of an animal's feet, whose heads are where they stand."""
    _ = _Rig(armature)
    return [LEGS[foot][4] for foot in _FEET]
