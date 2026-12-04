# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Walk and run cycles for any humanoid rig: each foot planted for its stance and lifted through
its swing, the legs solved to the feet, the hips rising and falling and swaying over the
standing leg, the spine and arms swinging against the legs. One cycle that loops (its last
frame is its first), in place or travelling.
"""

from __future__ import annotations

__all__ = (
    "GAITS",
    "locomotion",
)

import math
from dataclasses import dataclass

import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector

from .._numbers import finite
from ..mocap import _pose
from ._body import (
    Rig,
    check_flag,
    check_name,
    check_number,
    new_action,
    scene_fps,
    smoothstep,
)

#: The gaits ``locomotion`` makes.
GAITS: tuple[str, ...] = ("WALK", "RUN")


@dataclass(frozen=True)
class _Gait:
    speed: float  # metres a second
    cadence: float  # steps a minute
    duty: float  # the share of the cycle each foot is down
    lift: float  # the swinging ankle's lift, of the leg length
    bob: float  # the hips' rise and fall at the least, of the leg length
    sway: float  # the hips' side to side, of the leg length
    swing: float  # arm swing each way, degrees
    elbow: float  # elbow bend, degrees
    yaw: float  # pelvis turn each way, degrees
    lean: float  # the torso's forward lean, degrees
    soft: float  # the least the standing knee bends, degrees (where the hips are highest)
    low: float  # when the hips are lowest, as a share of the cycle after the left heel strikes


_GAITS = {
    "WALK": _Gait(1.4, 110.0, 0.6, 0.12, 0.02, 0.025, 20.0, 15.0, 5.0, 2.0, 15.0, (0.6 - 0.5) / 2.0),
    "RUN": _Gait(3.5, 170.0, 0.35, 0.25, 0.05, 0.01, 35.0, 70.0, 3.0, 8.0, 25.0, 0.35 / 2.0),
}
_STRIKE = 15.0  # the toes up at heel strike, degrees
_PUSH = 45.0  # the heel up at push-off, degrees: the foot rolls over the ball, the toes stay down
_HEEL = 0.15  # the share of the stance from heel strike to a flat foot
_RISE = 0.5  # the share of the stance when the heel starts to rise
_REACH = 0.985  # the most a leg straightens, as a share of its length
_HARMONICS = 8  # the hips' height path: a sum of this many harmonics of the cycle
_MAX_FRAMES = 10_000


def _timing(gait: _Gait, speed: float | None, stride: float | None, cadence: float | None, frames: int | None,
            fps: float) -> tuple[int, float]:
    """Frames a cycle, and the stride (metres a cycle: two steps)."""
    given = [n for n, v in (("speed", speed), ("stride", stride), ("cadence", cadence), ("frames", frames))
             if v is not None]
    if cadence is not None and frames is not None:
        raise ValueError("give cadence or frames, not both: they both set the cycle's length")
    if len(given) > 2:
        raise ValueError(f"give at most two of speed, stride and cadence (or frames), not {', '.join(given)}: "
                         "the third follows (speed = stride × cadence / 120)")
    if frames is not None:
        # An int too large to be a float (10**400) is as far out of range as inf.
        length = float(frames) if finite(frames) else math.inf if frames > 0 else -math.inf
        cause = f"frames {frames}"
    elif cadence is not None:
        length, cause = fps * 120.0 / cadence, f"cadence {cadence:g}"
    elif speed is not None and stride is not None:
        length, cause = fps * stride / speed, f"stride {stride:g} at speed {speed:g}"
    else:
        length, cause = fps * 120.0 / gait.cadence, f"the gait's cadence {gait.cadence:g}"
    # A tiny cadence or speed can make the length overflow to inf, which round() refuses.
    count = round(length) if math.isfinite(length) else _MAX_FRAMES + 1
    if not 4 <= count <= _MAX_FRAMES:
        raise ValueError(f"{cause} makes a cycle of {length:.4g} frames at {fps:g} fps, out of range (4 to "
                         f"{_MAX_FRAMES}): change the cadence, frames or speed")
    if stride is None:
        stride = (speed if speed is not None else gait.speed) * count / fps
    return count, stride


class _Cycle:
    """Where each foot and the hips are through one cycle (phase 0: the left heel strikes)."""

    def __init__(self, rig: Rig, gait: _Gait, count: int, stride: float, lift: float) -> None:
        self.rig: Rig = rig
        self.gait: _Gait = gait
        self.count: int = count
        self.stride: float = stride
        self.lift: float = lift
        self.span: float = stride * gait.duty  # how far the body passes over a standing foot
        self.ahead: float = 0.5  # the share of that span the foot lands ahead of the hip (set by plan)
        # The highest the hips go (from rest): where a leg under them bends its knee gait.soft degrees.
        bent = math.cos(math.radians(gait.soft))
        self.cap: float = min(0.0, *(math.sqrt(a * a + b * b + 2.0 * a * b * bent) - rig.legs[side].straight
                                     for side in ("l", "r") for a, b in (leg_parts(rig, side),)))

    def foot(self, p: float) -> tuple[float, float, float, float]:
        """(forward of its rest place, relative to the hips' travel; lift; pitch, degrees toe-up;
        toe bend, degrees) of a foot ``p`` of the cycle after its heel strike."""
        beta = self.gait.duty
        p %= 1.0
        if p < beta:
            u = p / beta
            forward = self.span * (self.ahead - u)
            if u < _HEEL:
                pitch = _STRIKE * (1.0 + math.cos(math.pi * u / _HEEL)) / 2.0
            elif u < _RISE:
                pitch = 0.0
            else:
                pitch = -_PUSH * (1.0 - math.cos(math.pi * (u - _RISE) / (1.0 - _RISE))) / 2.0
            return forward, 0.0, pitch, max(-pitch, 0.0)
        u = (p - beta) / (1.0 - beta)
        # In the world the foot goes one stride, starting and stopping gently; the hips go on meanwhile.
        forward = (self.span * (self.ahead - 1.0) + self.stride * (1.0 - math.cos(math.pi * u)) / 2.0
                   - self.stride * (1.0 - beta) * u)
        lift = self.lift * (1.0 - math.cos(2.0 * math.pi * u)) / 2.0
        pitch = -_PUSH + (_PUSH + _STRIKE) * (1.0 - math.cos(math.pi * u)) / 2.0
        return forward, lift, pitch, _PUSH * (1.0 - smoothstep(u / 0.3))

    def ankle(self, side: str, phase: float) -> tuple[Vector, float, float]:
        """The ankle's goal (relative to the hips' travel), the foot's pitch and the toe's bend."""
        rig = self.rig
        leg = rig.legs[side]
        forward, lift, pitch, bend = self.foot(phase + (0.0 if side == "l" else 0.5))
        goal = leg.ankle + rig.forward * forward + rig.up * lift + rig.pivot(side, pitch)
        # The toe unbends on a schedule that can outrun the lift: never so far that its tip dips under the floor.
        return goal, pitch, max(bend, rig.toe_floor(side, pitch, lift) - pitch)

    def turn(self, phase: float) -> float:
        """The pelvis's yaw, degrees: the hip of the leg that is ahead goes ahead."""
        return -self.gait.yaw * math.cos(2.0 * math.pi * phase)

    def sway(self, phase: float) -> float:
        """Metres to the left: over the standing foot."""
        return self.gait.sway * self.rig.length / 2.0 * math.cos(2.0 * math.pi * (phase - self.gait.duty / 2.0))

    def _hip_joint(self, side: str, phase: float) -> Vector:
        rig = self.rig
        centre = rig.position(rig.hips)
        return centre + rig.left * self.sway(phase) + rig.yaw(self.turn(phase)) @ (rig.legs[side].hip - centre)

    def _ceiling(self, ahead: float) -> np.ndarray | None:
        """The highest each frame's hips may go (metres from rest) with this landing place, or None
        if a foot is out of reach."""
        self.ahead = ahead
        rig, gait = self.rig, self.gait
        bob = gait.bob * rig.length
        out = np.empty(self.count)
        for k in range(self.count):
            phase = k / self.count
            highest = self.cap - bob * (1.0 + math.cos(4.0 * math.pi * (phase - gait.low))) / 2.0
            for side in ("l", "r"):
                goal, _, _ = self.ankle(side, phase)
                apart = self._hip_joint(side, phase) - goal
                rise = apart.dot(rig.up)
                across = (apart - rig.up * rise).length
                reach = _REACH * rig.legs[side].length
                if across >= reach:
                    return None
                highest = min(highest, math.sqrt(reach * reach - across * across) - rise)
            out[k] = highest
        return out

    def plan(self) -> np.ndarray:
        """
        The hips' height (metres from rest) each frame: as high as the legs reach and the
        softest knee allows, falling the gait's bob at the least, as a smooth loop; the feet land
        where that is highest.
        """
        best: tuple[float, float, np.ndarray] | None = None
        for ahead in np.linspace(0.3, 0.6, 31):
            ceiling = self._ceiling(float(ahead))
            if ceiling is not None and (best is None or ceiling.min() > best[0]):
                best = (float(ceiling.min()), float(ahead), ceiling)
        if best is None:
            raise ValueError(f"a stride of {self.stride:.2f} m is too long for legs of {self.rig.length:.2f} m: "
                             "lower the speed or raise the cadence")
        self.ahead = best[1]
        return _smooth_below(best[2])


def leg_parts(rig: Rig, side: str) -> tuple[float, float]:
    """The thigh's and the shin's lengths (hip to knee, knee to ankle)."""
    leg = rig.legs[side]
    knee = rig.position(leg.calf)
    return (knee - leg.hip).length, (leg.ankle - knee).length


def _smooth_below(values: np.ndarray) -> np.ndarray:
    """A loop of a few harmonics fitted to ``values`` (one a frame), lowered to stay under them."""
    n = len(values)
    phase = np.arange(n) / n
    harmonics = min(_HARMONICS, (n - 1) // 2)
    columns = [np.ones(n)]
    for j in range(1, harmonics + 1):
        columns += [np.cos(2.0 * np.pi * j * phase), np.sin(2.0 * np.pi * j * phase)]
    basis = np.column_stack(columns)
    coefficients, *_ = np.linalg.lstsq(basis, values, rcond=None)
    fitted = basis @ coefficients
    return fitted - max(0.0, float((fitted - values).max()))


def locomotion(armature: bpy.types.Object, *, gait: str = "WALK", speed: float | None = None,
               stride: float | None = None, cadence: float | None = None, frames: int | None = None,
               in_place: bool = True, lift: float | None = None, arm_swing: float = 1.0,
               name: str | None = None) -> bpy.types.Action:
    """
    One walk or run cycle for a humanoid rig (``mocap.character.characterize`` finds its
    parts), keyed on every frame from 1 into a new action the armature then plays. The cycle
    loops: its last frame is its first (the action is marked cyclic over them), so it is
    ``frames`` + 1 frames long. The left heel strikes on frame 1.

    Speed, stride (metres a cycle: two steps) and cadence (steps a minute) give each other
    (speed = stride × cadence / 120); give at most two. Defaults: walk 1.4 m/s at 110 steps a
    minute, run 3.5 m/s at 170. The cycle is ``round(fps × 120 / cadence)`` frames, and the
    stride is fitted to it.

    Each foot is down for 60 % of the cycle walking (both feet down twice a cycle) and 35 %
    running (both up twice): it lands heel first, toes up 15°, rolls flat, then over its ball,
    the heel rising to 45° while the toes stay down; it swings through a raised arc ``lift``
    high. The legs are solved to the feet. The hips sway over the standing foot and turn with
    the legs, the spine turning back against them and the head kept facing forward; the arms
    swing against the legs. The hips are as high as the legs reach, a soft knee allows and the
    gait's bob leaves: walking they are lowest with both feet down, running at mid-stance.

    :param gait: WALK or RUN.
    :param speed: Metres a second.
    :param stride: Metres a cycle.
    :param cadence: Steps a minute.
    :param frames: The cycle's length in frames, in place of a cadence.
    :param in_place: The feet slide back under the body, which stays put (for game engines that
        move the character); otherwise the root bone (the top of the hips' parents) or, without
        one, the hips carry the body forward a stride a cycle, and the standing feet are fixed.
    :param lift: Metres the swinging ankle rises (default 0.12 of the leg's length walking,
        0.25 running).
    :param arm_swing: The arms' swing, as a share of the gait's (±20° walking, ±35° running).
    :param name: The action's name (default ``Walk`` or ``Run``).
    :return: The new action.
    :raises TypeError: For a non-armature or an argument of the wrong type.
    :raises ValueError: For an unknown gait, a rig ``characterize`` cannot read (naming the
        missing slot), conflicting or out-of-range speed, stride, cadence or frames, or a stride
        too long for the legs.
    """
    obj = _pose.armature(armature, "armature")
    if gait not in GAITS:
        raise ValueError(f"gait must be one of {', '.join(GAITS)}, not {gait!r}")
    model = _GAITS[gait]
    speed = None if speed is None else check_number(speed, "speed")
    stride = None if stride is None else check_number(stride, "stride")
    cadence = None if cadence is None else check_number(cadence, "cadence")
    if frames is not None and (isinstance(frames, bool) or not isinstance(frames, int)):  # pyright: ignore[reportUnnecessaryIsInstance] (MCP callers send any JSON type)
        raise TypeError(f"frames must be a whole number, not {frames!r}")
    check_flag(in_place, "in_place")
    swing = check_number(arm_swing, "arm_swing", low=0.0, high=3.0, inclusive=True)
    label = check_name(name, gait.title())
    fps = scene_fps()
    count, stride = _timing(model, speed, stride, cadence, frames, fps)
    rig = Rig(obj)
    height = model.lift * rig.length if lift is None else check_number(lift, "lift", inclusive=True)
    cycle = _Cycle(rig, model, count, stride, height)
    rise = cycle.plan()

    carrier = None if in_place else (rig.root or rig.hips)
    identity = rig.identity()
    upper_body = [*rig.spine, *rig.neck, rig.head]
    poses: list[dict[str, Matrix]] = []
    for k in range(count + 1):
        phase = k / count
        travel = rig.forward * (0.0 if in_place else stride * phase)
        turn = cycle.turn(phase)
        rotations: dict[str, Quaternion] = {rig.hips: rig.yaw(turn) @ rig.rest_rotation(rig.hips)}
        hips = rig.position(rig.hips) + rig.left * cycle.sway(phase) + rig.up * float(rise[k % count])
        heads = {rig.hips: hips + travel}  # armature space: under a root that carries it, the hips' own move is none
        if carrier is not None and carrier != rig.hips:
            rotations[carrier] = rig.rest_rotation(carrier)
            heads[carrier] = rig.position(carrier) + travel
        for i, bone in enumerate(rig.spine):
            share = (i + 1) / len(rig.spine)
            rotations[bone] = rig.yaw(turn * (1.0 - 1.5 * share)) @ rig.lean(model.lean * share) @ rig.rest_rotation(bone)
        for bone in upper_body[len(rig.spine):]:
            rotations[bone] = rig.rest_rotation(bone)  # the head faces forward, level
        chest = rig.yaw(-0.5 * turn)
        for side, arm_sign in (("l", -1.0), ("r", 1.0)):
            if side in rig.arms:
                angle = arm_sign * swing * model.swing * math.cos(2.0 * math.pi * phase)
                rotations.update(rig.arm(side, angle, model.elbow, base=chest))
        goals: dict[str, Vector] = {}
        for side in ("l", "r"):
            goal, pitch, bend = cycle.ankle(side, phase)
            goals[side] = goal + travel
            rotations.update(rig.foot(side, pitch, toe_bend=bend))
        matrices, _ = rig.solve(identity, rotations, heads)
        rotations.update(rig.legs_to(matrices, goals))
        _, bases = rig.solve(identity, rotations, heads)
        poses.append(bases)
    moved = [rig.hips] + ([carrier] if carrier is not None else [])
    return new_action(obj, label, poses, moved, start=1, cyclic=True)
