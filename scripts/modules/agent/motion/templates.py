# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Ready-made actions for any humanoid rig (idle, attack, hit, jump, turns), posed in the
character's own axes and keyed with ``block``, the feet kept planted; and follow-through, an
action played again with the rig's spring bones swinging after it.
"""

from __future__ import annotations

__all__ = (
    "TEMPLATES",
    "follow_through",
    "template",
)

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from itertools import pairwise
from typing import Any

import bpy
from mathutils import Matrix, Quaternion, Vector

from ..mocap import _pose
from ._body import Playing, Rig, check_name, check_number, play, scene_fps, smoothstep
from .block import block
from .poses import Transform, channels_of

#: The templates ``template`` makes.
TEMPLATES: tuple[str, ...] = ("IDLE", "ATTACK", "HIT", "JUMP", "TURN_L", "TURN_R")

_RATE = 30.0  # the templates' frames are counted at 30 fps
_GRAVITY = 9.81  # m/s²: a jump's flight falls as anything does
_APEX = 0.3  # a jump's top over its take-off, of the leg length (times the intensity)
_STEP_LIFT = 0.08  # a turning step's lift, of the leg length
_LEAST_FRAMES = 8

Arm = tuple[float, float, float]  # swing forward, out from the body, elbow bend: degrees
_HANG: Arm = (0.0, 8.0, 10.0)


@dataclass(frozen=True)
class _Shape:
    """A pose in the character's axes."""

    hips: tuple[float, float, float] = (0.0, 0.0, 0.0)  # forward, left, up: of the leg length
    turn: tuple[float, float, float] = (0.0, 0.0, 0.0)  # the hips' yaw (left), lean (forward), roll (right): degrees
    spine: tuple[float, float, float] = (0.0, 0.0, 0.0)  # the same over the hips, spread up the spine
    head: tuple[float, float] = (0.0, 0.0)  # yaw and lean over the chest, spread over the neck and head
    arms: tuple[Arm, Arm] = (_HANG, _HANG)  # left, right
    legs: tuple[float, float] | None = None  # thighs swung forward, knees bent (in the air); None: on the feet
    kick: tuple[str, float, float] | None = None  # one leg ("l" or "r") swung so, the other standing


@dataclass(frozen=True)
class _Place:
    """Where a foot stands: turned about the body's centre on the ground, moved, lifted."""

    turn: float = 0.0  # degrees left
    forward: float = 0.0  # of the leg length
    left: float = 0.0
    lift: float = 1.0  # a step's lift arriving here, of _STEP_LIFT (0: the foot pivots on the ground)


@dataclass
class _Plan:
    length: int  # frames at 30 fps (a loop's last key is length + 1, the first again)
    loop: bool
    keys: list[tuple[int, _Shape, dict[str, Any]]]
    steps: dict[str, list[tuple[int, int, _Place, _Place]]] = field(default_factory=dict[str, list[tuple[int, int, _Place, _Place]]])
    flight: tuple[int, int] | None = None  # take-off and landing frames


def _plan(kind: str, i: float) -> _Plan:
    """The template's keys at 30 fps, ``i`` its intensity."""
    stand = _Shape()
    if kind == "IDLE":
        exhale = _Shape(hips=(0.0, -0.01 * i, -0.004 * i), spine=(0.0, 2.0 * i, 0.0), head=(0.0, -1.0 * i))
        inhale = _Shape(hips=(0.0, 0.01 * i, 0.0), spine=(0.0, -2.0 * i, 0.0), head=(0.0, 1.0 * i),
                        arms=((0.0, 10.0, 12.0), (0.0, 10.0, 12.0)))
        return _Plan(120, True, [(1, exhale, {}), (61, inhale, {}), (121, exhale, {})])
    if kind == "ATTACK":
        ready = _Shape(hips=(0.0, 0.0, -0.04 * i), spine=(0.0, 8.0 * i, 0.0),
                       arms=((45.0 * i, 20.0, 100.0 * i), (35.0 * i, 20.0, 110.0 * i)))
        strike = _Shape(hips=(0.03 * i, 0.0, -0.06 * i), turn=(18.0 * i, 0.0, 0.0), spine=(25.0 * i, 12.0 * i, 0.0),
                        head=(-40.0 * i, -5.0 * i), arms=((10.0 * i, 15.0, 120.0 * i), (85.0 * i, 5.0, 5.0)))
        return _Plan(30, False, [(1, ready, {}), (14, strike, {"anticipation": 0.4, "overshoot": 0.15}),
                                 (30, ready, {})])
    if kind == "HIT":
        hit = _Shape(hips=(-0.04 * i, 0.0, -0.02 * i), spine=(0.0, -14.0 * i, 0.0), head=(0.0, -18.0 * i),
                     arms=((-20.0 * i, 25.0, 35.0), (-20.0 * i, 25.0, 35.0)))
        return _Plan(20, False, [(1, stand, {"ease": "IN"}), (4, hit, {"ease": "OUT"}), (20, stand, {})])
    if kind == "JUMP":
        down = (-50.0 * i, 15.0, 20.0)
        crouch = _Shape(hips=(0.03, 0.0, -0.16 * i), spine=(0.0, 25.0 * i, 0.0), head=(0.0, -15.0 * i), arms=(down, down))
        up = (150.0 * i, 15.0, 10.0)
        launch = _Shape(hips=(0.01, 0.0, 0.0), spine=(0.0, 5.0, 0.0), arms=(up, up))
        tuck_arms = (100.0 * i, 20.0, 40.0)
        tuck = _Shape(spine=(0.0, 15.0 * i, 0.0), arms=(tuck_arms, tuck_arms), legs=(55.0 * i, 90.0 * i))
        reach = (30.0 * i, 20.0, 30.0)
        land = _Shape(hips=(0.02, 0.0, -0.13 * i), spine=(0.0, 22.0 * i, 0.0), head=(0.0, -10.0), arms=(reach, reach))
        return _Plan(40, False, [(1, stand, {}), (10, crouch, {}), (14, launch, {"ease": "LINEAR"}), (21, tuck, {}),
                                 (28, land, {"ease": "OUT"}), (40, stand, {})], flight=(14, 28))
    sign = 1.0 if kind == "TURN_L" else -1.0
    lead, trail = ("l", "r") if sign > 0 else ("r", "l")

    def turning(hips: float, spine: float, head: float) -> _Shape:
        return _Shape(hips=(0.0, 0.0, -0.02 * i), turn=(sign * hips, 0.0, 0.0), spine=(sign * spine * i, 0.0, 0.0),
                      head=(sign * head * i, 0.0))

    start, end = _Place(), _Place(turn=sign * 90.0)
    return _Plan(24, False, [(1, stand, {}), (6, turning(25.0, 12.0, 15.0), {}), (12, turning(55.0, 15.0, 10.0), {}),
                             (18, turning(80.0, 8.0, 4.0), {}), (24, _Shape(turn=(sign * 90.0, 0.0, 0.0)), {})],
                 steps={lead: [(3, 11, start, end)], trail: [(11, 19, start, end)]})


class _Feet:
    """Where each foot is on each frame: planted, stepping, or (in flight) wherever the legs take it."""

    def __init__(self, rig: Rig, plan: _Plan, frame: Any) -> None:
        self.rig: Rig = rig
        self.steps: dict[str, list[tuple[int, int, _Place, _Place]]] = {side: [(frame(a), frame(b), p, q) for a, b, p, q in plan.steps.get(side, [])] for side in ("l", "r")}
        self.flight: tuple[int, int] | None = (frame(plan.flight[0]), frame(plan.flight[1])) if plan.flight is not None else None
        centre = rig.position(rig.hips)
        self.ground: Vector = centre - rig.up * (centre - rig.legs["l"].heel).dot(rig.up)

    def airborne(self, frame: float) -> bool:
        return self.flight is not None and self.flight[0] < frame < self.flight[1]

    def at(self, side: str, frame: float) -> tuple[Vector, float]:
        """The ankle's goal and the foot's turn (degrees)."""
        rig = self.rig
        place, lift = _Place(), 0.0
        for first, last, before, after in self.steps[side]:
            if frame <= first:
                place = before
                break
            if frame < last:
                u = (frame - first) / (last - first)
                s = smoothstep(u)
                place = _Place(before.turn + (after.turn - before.turn) * s, before.forward + (after.forward - before.forward) * s,
                               before.left + (after.left - before.left) * s)
                lift = _STEP_LIFT * after.lift * math.sin(math.pi * u)
                break
            place = after
        leg = rig.legs[side]
        goal = (self.ground + rig.yaw(place.turn) @ (leg.ankle - self.ground)
                + (rig.forward * place.forward + rig.left * place.left + rig.up * lift) * rig.length)
        return goal, place.turn


def _rotations(rig: Rig, shape: _Shape) -> tuple[dict[str, Quaternion], dict[str, Vector]]:
    """Armature-space rotations of the body (not the legs, unless in the air) and the hips' head."""
    hips_turn = rig.yaw(shape.turn[0]) @ rig.lean(shape.turn[1]) @ rig.roll(shape.turn[2])
    rotations = {rig.hips: hips_turn @ rig.rest_rotation(rig.hips)}
    forward, left, up = shape.hips
    heads = {rig.hips: rig.position(rig.hips) + (rig.forward * forward + rig.left * left + rig.up * up) * rig.length}

    def spread(share: float, yaw: float, lean: float, roll: float = 0.0) -> Quaternion:
        return rig.yaw(yaw * share) @ rig.lean(lean * share) @ rig.roll(roll * share)

    for k, bone in enumerate(rig.spine):
        rotations[bone] = hips_turn @ spread((k + 1) / len(rig.spine), *shape.spine) @ rig.rest_rotation(bone)
    chest = hips_turn @ spread(1.0, *shape.spine)
    top = [*rig.neck, rig.head]
    for k, bone in enumerate(top):
        rotations[bone] = chest @ spread((k + 1) / len(top), *shape.head) @ rig.rest_rotation(bone)
    for side, (swing, out, elbow) in zip(("l", "r"), shape.arms, strict=True):
        if side in rig.arms:
            rotations.update(rig.arm(side, swing, elbow, out, base=chest))
    swung = [(leg, *shape.legs) for leg in rig.legs.values()] if shape.legs is not None else []
    if shape.kick is not None:
        side, thigh, knee = shape.kick
        swung.append((rig.legs[side], thigh, knee))
    for leg, thigh, knee in swung:
        rotations[leg.thigh] = hips_turn @ rig.lean(-thigh) @ rig.rest_rotation(leg.thigh)
        for bone in (leg.calf, leg.foot, leg.toe):
            if bone is not None:
                rotations[bone] = hips_turn @ rig.lean(knee - thigh) @ rig.rest_rotation(bone)
    return rotations, heads


def _standing_sides(shape: _Shape) -> tuple[str, ...]:
    """The legs ``shape`` stands on."""
    if shape.legs is not None:
        return ()
    return tuple(side for side in ("l", "r") if shape.kick is None or side != shape.kick[0])


def _standing(rig: Rig, feet: _Feet, frame: float, matrices: dict[str, Matrix],
              sides: Sequence[str] = ("l", "r")) -> dict[str, Quaternion]:
    """Leg and foot rotations putting the ``sides`` feet where they stand on ``frame``."""
    goals: dict[str, Vector] = {}
    rotations: dict[str, Quaternion] = {}
    for side in sides:
        goals[side], turn = feet.at(side, frame)
        rotations.update(rig.foot(side, 0.0, turn))
    rotations.update(rig.legs_to(matrices, goals))
    return rotations


def _pose_of(rig: Rig, shape: _Shape, feet: _Feet, frame: float) -> dict[str, dict[str, tuple[float, ...]]]:
    """``shape`` on ``frame`` as a pose dict for ``block``."""
    rotations, heads = _rotations(rig, shape)
    identity = rig.identity()
    sides = _standing_sides(shape)
    if sides:
        matrices, _ = rig.solve(identity, rotations, heads)
        rotations.update(_standing(rig, feet, frame, matrices, sides))
    _, bases = rig.solve(identity, rotations, heads)
    pose_bones = _pose.pose(rig.obj).bones
    out: dict[str, dict[str, tuple[float, ...]]] = {}
    for bone, basis in bases.items():
        location, rotation, scale = basis.decompose()
        given = ("location", "rotation") if bone == rig.hips else ("rotation",)
        out[bone] = channels_of(pose_bones[bone], Transform(location, rotation, scale), given)
    return out


def _plant(rig: Rig, action: bpy.types.Action, feet: _Feet, last: int, *, first: int = 1,
           sides: Sequence[str] = ("l", "r")) -> None:
    """Key the ``sides`` legs on every frame from ``first`` to ``last`` so their feet stand where
    they should (not in flight)."""
    obj = rig.obj
    legs = [b for side in sides for leg in (rig.legs[side],) for b in (leg.thigh, leg.calf, leg.foot, leg.toe)
            if b is not None]
    frames = list(range(first, last + 1))
    keys = _pose.Keys(obj)
    for frame, sample in zip(frames, _pose.sample(obj, action, frames), strict=True):
        bases = sample.bases
        if not feet.airborne(frame):
            _, bases = rig.solve(sample.bases, _standing(rig, feet, frame, sample.matrices, sides))
            bases = {**sample.bases, **bases}
        for bone in legs:
            keys.basis(bone, bases[bone])
    keys.write(action, _pose.action_slot(action, obj), first)


def template(armature: bpy.types.Object, kind: str, *, intensity: float = 1.0, frames: int | None = None,
             name: str | None = None) -> bpy.types.Action:
    """
    A ready-made action for a humanoid rig (``mocap.character.characterize`` finds its parts),
    posed in its own axes so any rig works, keyed with ``block`` from frame 1 into a new action
    the armature then plays. The feet stay planted except where a template steps or jumps.

    Lengths are at 30 fps (rescaled to the scene's rate):

    * IDLE: a 4 s breathing loop (120 frames; frame 121 is frame 1 again, the action marked
      cyclic): the spine and chest ±2°, the weight shifting a little from foot to foot.
    * ATTACK: 30 frames: ready, a wind-up (anticipation), the strike on frame 14 (the right arm,
      the torso turning into it, overshooting 15 %), recovery to ready.
    * HIT: 20 frames: the head and chest snap back by frame 4, then recover.
    * JUMP: 40 frames: a crouch, take-off, a tuck at the top, landing and standing again. The
      flight is a ballistic arc 0.3 leg lengths × ``intensity`` high falling at real gravity
      (``mocap.physics.jump_arc``), as long as that height takes (about half a second at
      intensity 1, the landing crouch adding to the fall); the frames on the ground share the
      rest, and the top is the height to within the rounding to whole frames (a few %).
    * TURN_L, TURN_R: 24 frames: a quarter turn on the spot, the feet stepping round.

    :param kind: One of ``TEMPLATES``.
    :param intensity: How big the motion is (1 as described; angles and distances scale).
    :param frames: The length in the scene's frames, in place of the template's.
    :param name: The action's name (default the kind's, e.g. ``Attack``).
    :return: The new action.
    :raises TypeError: For a non-armature or an argument of the wrong type.
    :raises ValueError: For an unknown kind, an intensity that is not over 0 (up to 3), too few
        frames (for a jump, too few for its flight), or a rig ``characterize`` cannot read
        (naming the missing slot). Nothing is left behind: the armature plays what it played.
    """
    obj = _pose.armature(armature, "armature")
    if kind not in TEMPLATES:
        raise ValueError(f"kind must be one of {', '.join(TEMPLATES)}, not {kind!r}")
    strength = check_number(intensity, "intensity", high=3.0)
    if frames is not None and (isinstance(frames, bool) or not isinstance(frames, int)):  # pyright: ignore[reportUnnecessaryIsInstance] (MCP callers send any JSON type)
        raise TypeError(f"frames must be a whole number, not {frames!r}")
    if frames is not None and frames < _LEAST_FRAMES:
        raise ValueError(f"frames must be {_LEAST_FRAMES} or more, not {frames}")
    label = check_name(name, kind.title())
    rig = Rig(obj)
    plan = _plan(kind, strength)
    length = frames if frames is not None else max(_LEAST_FRAMES, round(plan.length * scene_fps() / _RATE))
    span = plan.length if plan.loop else plan.length - 1
    reach = length if plan.loop else length - 1
    playing = Playing(obj)

    def undo(action: bpy.types.Action) -> None:
        """Remove ``action`` and play again what the armature played before."""
        bpy.data.actions.remove(action)
        playing.restore()

    def build(anchors: list[tuple[float, float]]) -> tuple[bpy.types.Action, _Feet]:
        """The action, with the plan's frames ``anchors`` (plan frame, scene frame) put where
        they say and the frames between spread evenly."""

        def frame(f: float) -> int:
            for (a, x), (b, y) in pairwise(anchors):
                if f <= b or (b, y) == anchors[-1]:
                    return round(x + (f - a) * (y - x) / (b - a))
            return round(anchors[0][1])

        keyed = [frame(f) for f, _, _ in plan.keys]
        if any(b <= a for a, b in pairwise(keyed)):
            raise ValueError(f"frames: {length} is too few for {kind}'s {len(keyed)} keys"
                             + (" and the flight its height takes" if plan.flight is not None else ""))
        feet = _Feet(rig, plan, frame)
        keys = [{"frame": at, "pose": _pose_of(rig, shape, feet, at), **extra}
                for at, (_, shape, extra) in zip(keyed, plan.keys, strict=True)]
        action = block(obj, keys, name=label, settle_frames=max(2, round(4 * reach / span)))
        try:
            _plant(rig, action, feet, keyed[-1])
        except BaseException:
            undo(action)
            raise
        return action, feet

    ends = [(1.0, 1.0), (1.0 + span, 1.0 + reach)]
    made: bpy.types.Action | None = None
    made, feet = build(ends)
    try:
        if feet.flight is not None:
            from ..mocap import physics

            anchors = _flight(rig, plan, made, feet.flight, ends, _APEX * rig.length * strength)
            undo(made)
            made = None
            made, feet = build(anchors)
            assert feet.flight is not None
            physics.jump_arc(obj, made, feet.flight[0], feet.flight[1], gravity=_GRAVITY)
        if plan.loop:
            made.use_frame_range = True
            made.frame_start, made.frame_end = 1, 1 + reach
            made.use_cyclic = True
    except BaseException:
        if made is not None:
            undo(made)
        raise
    return made


def _flight(rig: Rig, plan: _Plan, action: bpy.types.Action, flight: tuple[int, int],
            ends: list[tuple[float, float]], height: float) -> list[tuple[float, float]]:
    """
    Where a jump's keys go (plan frame, scene frame) for a flight ``height`` metres up over its
    take-off: as long as a ballistic arc that high takes, falling at real gravity, from the take-off
    pose's centre of mass to the landing pose's (measured on ``action``, keyed with the plan's own
    timing, its ``flight`` frames), the top in the middle key; the frames before and after the
    flight share the rest as the plan shares them. With the arc falling at real gravity over whole
    frames, the top is the height to within the rounding.
    """
    from ..mocap import physics

    assert plan.flight is not None
    track = physics.com_track(rig.obj, action, frame_range=flight)
    drop = float(track[-1, 2] - track[0, 2])  # the landing pose's centre of mass over the take-off's
    rate = scene_fps()
    rising = math.sqrt(2.0 * height / _GRAVITY)
    falling = math.sqrt(2.0 * max(height - drop, 0.0) / _GRAVITY)
    frames = max(2, round((rising + falling) * rate))
    top = min(max(round(rising * rate), 1), frames - 1)
    (first, start), (last, end) = ends
    up, down = plan.flight
    ground = (end - start) - frames
    before = start + round(ground * (up - first) / ((up - first) + (last - down)))
    return [(first, start), (up, before), ((up + down) / 2.0, before + top), (down, before + frames), (last, end)]


def follow_through(armature: bpy.types.Object, action: bpy.types.Action, *, name: str | None = None
                   ) -> bpy.types.Action:
    """
    ``action`` played again with the armature's spring bones (``rig.set_spring``) swinging after
    the body: a copy of it with the springs' rotations baked on every frame of its range
    (``rig.simulate_springs(bake=True)``), which the armature then plays. ``action`` is left as it
    was (with a fake user, if it had no other user to keep it).

    :param name: The copy's name (default ``<action>_follow``).
    :return: The baked copy.
    :raises TypeError: For a non-armature or a non-action.
    :raises ValueError: For an armature with no springs: add springs with rig.set_spring first.
    """
    from ..rig import springbone

    obj = _pose.armature(armature, "armature")
    source = _pose.check_action(action)
    label = check_name(name, f"{source.name}_follow")
    if not springbone._springs(obj):  # pyright: ignore[reportPrivateUsage]
        raise ValueError(f"{obj.name!r} has no springs to follow through: add springs with rig.set_spring first")
    start, end = _pose.frames_of(source, None)
    slot = _pose.action_slot(source, obj)
    playing = Playing(obj)
    scene = bpy.context.scene
    current, subframe = scene.frame_current, scene.frame_subframe
    try:
        play(obj, source, slot)
        scene.frame_set(start)
        result = springbone.simulate_springs(obj, frames=end - start + 1, bake=True)
    except BaseException:
        playing.restore()
        raise
    finally:
        scene.frame_set(current, subframe=subframe)
    baked = bpy.data.actions[result["action"]]
    baked.name = label
    if source.users == 0:
        source.use_fake_user = True
    return baked
