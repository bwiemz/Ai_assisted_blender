# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
What a person does with their arms, head and eyes on top of what the legs do: look at something, wave, point,
nod, bow, carry. Each act counts from one frame to another, comes in and goes out softly, and whatever it
leaves alone goes on: one waves walking, and speaks sitting.
"""

from __future__ import annotations

__all__ = ("EYES", "GESTURES", "Act", "Grip", "Looks", "compose")

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from ._figure import Figure, Moves, Reach
from ._legs import Part
from ._turns import (
    FORWARD,
    LEFT,
    UP,
    aim,
    blend,
    ease,
    leaned,
    posture,
    rolled,
    rotate,
    smooth,
    span,
    then,
    undone,
    unit,
    yawed,
)

Floats = npt.NDArray[np.float64]

#: Acts that need nothing but the person, and how long each takes by itself, in seconds.
GESTURES = {"NOD": 1.1, "SHAKE": 1.4, "BOW": 2.0, "SHRUG": 1.5, "CHEER": 2.2, "CLAP": 2.4}
_FIST = np.array((0.75, 1.0, 1.0, 1.0, 1.0))
_OPEN = np.array((0.0, 0.03, 0.03, 0.05, 0.08))
_INDEX = np.array((0.7, 0.0, 0.85, 0.95, 0.95))
#: How far an eye turns (``agent.eyes``) at look_x and look_y of 1, in degrees.
EYES = (35.0, 25.0)


@dataclass
class Act:
    """Something done from frame ``start`` to ``end`` (counted from the first)."""

    kind: str
    start: int
    end: int
    #: What it is for, a row for each of its frames or one for all, in the world.
    at: Floats | None = None
    side: str = "r"
    times: int = 2
    amount: float = 1.0
    #: How loud speech is over the act's frames, 0 to 1.
    loud: Floats | None = None
    seed: int = 0
    #: It goes on until something else is looked at.
    endless: bool = False


@dataclass
class Grip:
    """Something in the hands: where the middle of it is, and which way it has been turned, for each frame."""

    start: int  # the hands begin to reach
    taken: int  # it is held from here
    left: int  # to here
    end: int  # the hands are back
    sides: str  # "l", "r" or "lr"
    middle: Floats  # frames x 3, in the world, for all frames
    turn: Floats  # degrees, how the hands and the thing are turned, for all frames
    half: float  # how far the hands are from the middle
    back: float  # how far the wrists are behind the middle
    curl: float = 0.5


@dataclass
class Looks:
    """How the eyes stand: -1 to 1, to the left and up."""

    x: Floats
    y: Floats


@dataclass
class _Weights:
    """How much acts count over all frames."""

    count: int
    fps: float

    def of(self, act: Act, into: float = 0.35, out: float = 0.4) -> Floats:
        time = np.arange(self.count) / self.fps
        length = (act.end - act.start) / self.fps
        into, out = min(into, 0.45 * length), min(out, 0.45 * length)
        return span(time, act.start / self.fps, act.end / self.fps, into, out)


def _sign(side: str) -> float:
    return 1.0 if side == "l" else -1.0


def _tile(vector: Sequence[float], count: int) -> Floats:
    return np.tile(np.array(vector, dtype=np.float64), (count, 1))


def _swung(way: Floats, degrees: Floats) -> Floats:
    """A direction swung forward about the left."""
    angle = np.radians(degrees)
    c, s = np.cos(angle), np.sin(angle)
    return np.stack((np.broadcast_to(way[..., 0], c.shape), way[..., 1] * c + way[..., 2] * s, way[..., 2] * c - way[..., 1] * s),
                    axis=-1)


def compose(figure: Figure, part: Part, acts: Sequence[Act], grips: Sequence[Grip], fps: float,
            default_look: Floats | None = None) -> tuple[Moves, Looks]:
    """
    All of the person's movement.

    :param default_look: Degrees to the left for each frame that the eyes look when they look at nothing:
        where the way goes.
    """
    n = len(part)
    time = np.arange(n) / fps
    count = _Weights(n, fps)
    size = figure.leg_length / 0.8
    moves = Moves(part.ground, part.heading, part.hips.copy(), part.pelvis, part.chest, part.head,
                  {"l": part.ankle_l, "r": part.ankle_r}, {}, {}, {}, {}, {}, {})
    # Breathing, and never quite still.
    calm = smooth((np.linalg.norm(np.gradient(part.ground, axis=0), axis=1) * fps < 0.1).astype(np.float64), 0.2 * fps) if n > 1 \
        else np.ones(n)
    breath = np.sin(2.0 * np.pi * time / 3.9)
    drift = np.sin(2.0 * np.pi * time / 7.3 + 1.0)
    moves.chest = then(moves.chest, posture(0.5 * drift * calm, -0.7 * breath * calm, 0.35 * drift * calm))
    standing = calm * (1.0 - part.sits)
    # The weight goes from one leg to the other a little; the feet stay.
    moves.hips[:, 0] += 0.006 * size * drift * standing
    for k, side in enumerate("lr"):
        sign = _sign(side)
        moves.foot_heading[side] = part.foot_heading[:, k]
        moves.foot_pitch[side] = part.foot_pitch[:, k]
        moves.toe_bend[side] = part.toe_bend[:, k]
        forward = sign * part.swing
        hang = _swung(Figure.hanging(side), forward + 0.6 * drift * calm)
        moves.arms[side] = figure.arm(side, hang, part.elbow + 0.45 * np.maximum(forward, 0.0) + 0.8 * breath * calm)
        moves.curls[side] = np.tile(np.array((0.15, 0.22, 0.26, 0.3, 0.33)), (n, 1))
        moves.spreads[side] = np.zeros(n)
        moves.shrugs[side] = 0.9 * breath * calm
        if part.sits.max() > 0.5:
            moves.reaches[side] = _at_rest(figure, part, side)
    looks = _gaze(figure, moves, part, acts, fps, default_look)
    for act in acts:
        weight = count.of(act)
        if not weight.any():
            continue
        if act.kind == "WAVE":
            _wave(figure, moves, act, weight, time, fps)
        elif act.kind == "POINT":
            _point(figure, moves, act, weight)
        elif act.kind in ("NOD", "SHAKE"):
            into = np.clip((time - act.start / fps) / ((act.end - act.start) / fps), 0.0, 1.0)
            swing = np.sin(2.0 * np.pi * act.times * into) * np.sin(np.pi * into) ** 0.5 * act.amount
            turn = leaned(11.0 * swing + 4.0 * np.abs(swing)) if act.kind == "NOD" else yawed(17.0 * swing)
            moves.head = then(moves.head, turn)
        elif act.kind == "BOW":
            _bow(figure, moves, act, count.of(act, 0.75, 0.75))
        elif act.kind == "SHRUG":
            _shrug(figure, moves, count.of(act, 0.3, 0.45))
        elif act.kind == "CHEER":
            _cheer(figure, moves, act, weight, time, fps)
        elif act.kind == "CLAP":
            _clap(figure, moves, act, weight, time, fps)
        elif act.kind == "TALK":
            _talk(figure, moves, act, weight, time, fps, grips, acts)
        elif act.kind == "LISTEN":
            _listen(moves, act, weight, time, fps)
    for grip in grips:
        _hold(figure, moves, grip, n, fps)
    return moves, looks


def _mix(moves: Moves, side: str, arm: tuple[Floats, Floats, Floats], weight: Floats) -> None:
    """An arm as an act has it, as much as that counts."""
    now = moves.arms[side]
    upper, fore, hand = (blend(a, b, weight) for a, b in zip(now, arm, strict=True))
    moves.arms[side] = (upper, fore, hand)
    if side in moves.reaches:
        moves.reaches[side].share = moves.reaches[side].share * (1.0 - weight)


def _curl(moves: Moves, side: str, curls: Floats, weight: Floats, spread: float = 0.0) -> None:
    share = weight[:, None]
    moves.curls[side] = moves.curls[side] * (1.0 - share) + curls * share
    moves.spreads[side] = moves.spreads[side] * (1.0 - weight) + spread * weight


# Looking ----------------------------------------------------------------------------------------


def _eyes_at(figure: Figure, part: Part) -> Floats:
    """About where the eyes are."""
    head = figure.heads[figure.head]
    up = np.array((0.0, -0.05, 0.35 * (figure.height - head[2])))
    # The trunk carries the head along when it is bent.
    hips = figure.heads[figure.hips]
    facing = yawed(part.heading)
    return part.ground + rotate(facing, hips + part.hips + rotate(part.chest, head + up - hips))


def _gaze(figure: Figure, moves: Moves, part: Part, acts: Sequence[Act], fps: float,
          default_look: Floats | None) -> Looks:
    """Turn the head, a little of the chest, and the eyes to what is looked at."""
    n = len(part)
    eyes = _eyes_at(figure, part)
    side = np.zeros(n) if default_look is None else default_look.copy()
    up = np.full(n, -2.0)
    whole = np.zeros(n)
    for act in acts:
        if act.at is None or act.kind not in ("LOOK", "WAVE", "POINT", "SAY", "LISTEN", "REACH"):
            continue
        rows = np.arange(max(act.start, 0), min(act.end, n))
        if not len(rows):
            continue
        at = np.broadcast_to(act.at, (act.end - act.start, 3))[rows - act.start] if len(act.at) != 1 else act.at
        way = rotate(undone(yawed(part.heading[rows])), at - eyes[rows])
        flat = np.hypot(way[:, 0], way[:, 1])
        turn = np.degrees(np.arctan2(way[:, 0], -way[:, 1]))
        # Someone behind is not looked at through one's own head.
        seen = np.clip((160.0 - np.abs(turn)) / 40.0, 0.0, 1.0)
        side[rows] = np.clip(turn, -100.0, 100.0) * seen
        up[rows] = np.degrees(np.arctan2(way[:, 2], np.maximum(flat, 1e-6))) * seen
        whole[rows] = 1.0
    side, up = np.clip(side, -100.0, 100.0), np.clip(up, -65.0, 55.0)
    slow, quick = 0.12 * fps, 0.025 * fps
    small = np.abs(side) < 12.0  # small turns are the eyes' alone
    head_side = smooth(np.where(small, 0.5, 0.78) * side, slow)
    head_up = smooth(0.7 * up, slow)
    chest = smooth(np.sign(side) * np.clip(np.abs(side) - 30.0, 0.0, 25.0), 1.4 * slow)
    moves.chest = then(yawed(chest), moves.chest)
    moves.head = then(posture(head_side, -head_up, np.zeros(n)), moves.head)
    # The eyes are there before the head is, and stay on it as the head follows; on nothing they wander.
    chance = np.random.default_rng(11)
    spots = max(2, round(n / fps / 1.3))
    when = np.sort(chance.uniform(0.0, n, spots))
    index = np.searchsorted(when, np.arange(n))
    stray = chance.normal(0.0, 1.0, (spots + 1, 2))[index] * np.where(whole > 0.0, 0.8, 3.0)[:, None]
    x = smooth(side + stray[:, 0], quick) - head_side
    y = smooth(up + 0.6 * stray[:, 1], quick) - head_up
    return Looks(np.clip(x / EYES[0], -1.0, 1.0), np.clip(y / EYES[1], -1.0, 1.0))


# Arms -------------------------------------------------------------------------------------------


def _wave(figure: Figure, moves: Moves, act: Act, weight: Floats, time: Floats, fps: float) -> None:
    n, sign = len(moves), _sign(act.side)
    into = time - act.start / fps
    swing = np.sin(2.0 * np.pi * 1.9 * into)
    upper = unit(_tile((0.86 * sign, -0.42, 0.12), n))
    fore = unit(np.column_stack((sign * (0.12 + 0.34 * swing), np.full(n, -0.22), np.ones(n))))
    palm = _tile((-0.1 * sign, -1.0, 0.1), n)
    _mix(moves, act.side, figure.arm(act.side, upper, 90.0, fore=fore, palm=palm, hand=fore), weight)
    _curl(moves, act.side, _OPEN, weight, 0.6)
    moves.chest = then(moves.chest, rolled(-2.5 * sign * weight))


def _toward(figure: Figure, moves: Moves, side: str, at: Floats) -> Floats:
    """The way from a shoulder to a place, in the chest's frame."""
    hips = figure.heads[figure.hips]
    facing = yawed(moves.heading)
    chest = then(facing, moves.chest)
    shoulder = moves.ground + rotate(facing, hips + moves.hips) + rotate(chest, figure.arms[side].shoulder - hips)
    return unit(rotate(undone(chest), at - shoulder))


def _point(figure: Figure, moves: Moves, act: Act, weight: Floats) -> None:
    if act.at is None:
        return
    sign = _sign(act.side)
    if len(act.at) == 1:
        at = np.broadcast_to(act.at, (len(moves), 3))
    else:
        rows = np.clip(np.arange(len(moves)) - act.start, 0, len(act.at) - 1)
        at = act.at[rows]
    way = _toward(figure, moves, act.side, at)
    # No arm goes through the chest, or far behind.
    way = unit(np.column_stack((np.where(sign * way[:, 0] < -0.6, -0.6 * sign, way[:, 0]), np.minimum(way[:, 1], 0.25), way[:, 2])))
    upper = unit(way + np.array((0.06 * sign, 0.0, -0.1)))
    palm = _tile((-0.55 * sign, 0.1, -0.8), len(moves))
    _mix(moves, act.side, figure.arm(act.side, upper, 8.0, fore=way, palm=palm, hand=way), weight)
    _curl(moves, act.side, _INDEX, weight)


def _bow(figure: Figure, moves: Moves, act: Act, weight: Floats) -> None:
    deep = 42.0 * act.amount * weight
    zero = np.zeros(len(weight))
    moves.pelvis = then(moves.pelvis, leaned(0.55 * deep))
    moves.chest = then(moves.chest, leaned(deep))
    moves.head = then(moves.head, leaned(1.15 * deep))
    moves.hips[:, 1] += 0.0024 * figure.leg_length / 0.8 * deep
    for side in "lr":
        upper, fore, hand = moves.arms[side]  # the arms go on hanging, before the thighs
        back = posture(zero, -0.8 * deep, zero)
        moves.arms[side] = (then(back, upper), then(back, fore), then(back, hand))


def _shrug(figure: Figure, moves: Moves, weight: Floats) -> None:
    n = len(moves)
    for side in "lr":
        sign = _sign(side)
        arm = figure.arm(side, unit(_tile((0.42 * sign, 0.02, -1.0), n)), 80.0, fore=unit(_tile((0.75 * sign, -0.72, 0.22), n)),
                         palm=_tile((0.1 * sign, -0.25, 1.0), n), hand=unit(_tile((0.9 * sign, -0.55, 0.05), n)))
        _mix(moves, side, arm, weight)
        _curl(moves, side, _OPEN + 0.1, weight, 0.5)
        moves.shrugs[side] = moves.shrugs[side] + 13.0 * weight
    moves.head = then(moves.head, posture(0.0 * weight, -3.0 * weight, 7.0 * weight))


def _cheer(figure: Figure, moves: Moves, act: Act, weight: Floats, time: Floats, fps: float) -> None:
    n = len(moves)
    pump = np.sin(2.0 * np.pi * 1.6 * (time - act.start / fps))
    for side in "lr":
        sign = _sign(side)
        upper = unit(np.column_stack((np.full(n, 0.62 * sign), np.full(n, -0.3), 0.55 + 0.16 * pump)))
        fore = unit(np.column_stack((np.full(n, 0.1 * sign), np.full(n, -0.12), np.ones(n))))
        _mix(moves, side, figure.arm(side, upper, 60.0, fore=fore, palm=_tile((-0.5 * sign, -0.8, 0.0), n), hand=fore), weight)
        _curl(moves, side, _FIST, weight)
    moves.chest = then(moves.chest, leaned(-5.0 * weight))
    moves.head = then(moves.head, leaned(-9.0 * weight))


def _chest_reach(figure: Figure, moves: Moves, side: str, wrist: Floats, along: Floats, palm: Floats, share: Floats) -> Reach:
    """A hand at a place that goes along with the chest: ``wrist`` from the middle between the shoulders."""
    arm = figure.arms[side]
    hips = figure.heads[figure.hips]
    middle = (figure.arms["l"].shoulder + figure.arms["r"].shoulder) / 2.0
    facing = yawed(moves.heading)
    chest = then(facing, moves.chest)
    place = moves.ground + rotate(facing, hips + moves.hips) + rotate(chest, middle + wrist - hips)
    turn = then(chest, aim(unit(arm.knuckles - arm.wrist), arm.palm, unit(along), unit(palm)))
    return Reach(place, turn, share)


def _into(moves: Moves, side: str, reach: Reach) -> None:
    """Hold a hand at ``reach`` in place of where another hold has it, as much as it counts."""
    now = moves.reaches.get(side)
    if now is None:
        moves.reaches[side] = reach
        return
    share = reach.share
    moves.reaches[side] = Reach(now.wrist + (reach.wrist - now.wrist) * np.where(now.share > 1e-6, share, 1.0)[:, None],
                                blend(now.turn, reach.turn, np.where(now.share > 1e-6, share, 1.0)),
                                now.share + (1.0 - now.share) * share)


def _clap(figure: Figure, moves: Moves, act: Act, weight: Floats, time: Floats, fps: float) -> None:
    n = len(moves)
    size = figure.leg_length / 0.8
    beat = 0.5 - 0.5 * np.cos(2.0 * np.pi * 2.6 * (time - act.start / fps))
    for side in "lr":
        sign = _sign(side)
        arm = figure.arms[side]
        long = float(np.linalg.norm(arm.knuckles - arm.wrist))
        apart = (0.018 + 0.11 * beat) * size
        wrist = np.column_stack((sign * apart, np.full(n, -0.26 * size), np.full(n, -0.2 * size)))
        along = _tile((0.0, -0.72, 0.72), n)
        reach = _chest_reach(figure, moves, side, wrist - 0.4 * long * unit(along), along, _tile((-sign, 0.0, 0.0), n), weight)
        _into(moves, side, reach)
        _curl(moves, side, _OPEN, weight)


def _talk(figure: Figure, moves: Moves, act: Act, weight: Floats, time: Floats, fps: float, grips: Sequence[Grip],
          acts: Sequence[Act]) -> None:
    """The hands and the head go along with what is said, more where it is louder."""
    n = len(moves)
    chance = np.random.default_rng(act.seed + 17)
    loud = np.zeros(n)
    if act.loud is not None:
        rows = np.arange(act.start, min(act.end, n))
        loud[rows] = act.loud[:len(rows)]
    soft = smooth(loud, 0.09 * fps)
    nods = soft - smooth(loud, 0.45 * fps)
    sway = np.sin(2.0 * np.pi * time / 2.9 + chance.uniform(0.0, 6.0))
    moves.head = then(moves.head, posture(3.0 * sway * weight, 9.0 * nods * weight * act.amount, 2.2 * np.sin(
        2.0 * np.pi * time / 3.7 + chance.uniform(0.0, 6.0)) * weight))
    if act.amount <= 0.0:
        return
    length = (act.end - act.start) / fps
    busy = np.zeros(n, dtype=np.bool_)
    for other in acts:
        if other.kind in ("WAVE", "POINT", "SHRUG", "CHEER", "CLAP"):
            busy[max(0, other.start - round(0.2 * fps)):other.end] = True
    at, last = 0.15, ""
    while at + 0.7 < length:
        long = float(chance.uniform(0.9, 1.7))
        side = str(chance.choice(("l", "r", "lr"), p=(0.3, 0.42, 0.28)))
        if side == last:
            side = "lr"
        first, end = act.start + round(at * fps), act.start + round(min(at + long, length) * fps)
        held = any(grip.start < end and grip.end > first and set(grip.sides) & set(side) for grip in grips)
        if not held and not busy[max(first, 0):min(end, n)].any() and chance.uniform() < 0.8:
            beat = Act("BEAT", first, end)
            share = _Weights(n, fps).of(beat, 0.32, 0.42) * min(1.0, act.amount)
            for one in side:
                sign = _sign(one)
                out, up = chance.uniform(0.15, 0.6), chance.uniform(-0.05, 0.35)
                lift = 0.2 * nods
                fore = unit(np.column_stack((np.full(n, out * sign), np.full(n, -0.85), up + lift)))
                upper = unit(_tile((0.3 * sign, -0.12, -1.0), n))
                palm = _tile((-0.55 * sign, -0.1, float(chance.uniform(0.1, 0.9))), n)
                _mix(moves, one, figure.arm(one, upper, 80.0, fore=fore, palm=palm), share)
                _curl(moves, one, np.array((0.1, 0.12, 0.2, 0.28, 0.32)), share, 0.3)
            last = side
        at += long + float(chance.uniform(0.1, 0.8))


def _listen(moves: Moves, act: Act, weight: Floats, time: Floats, fps: float) -> None:
    """A nod now and then, to what somebody else says."""
    chance = np.random.default_rng(act.seed + 29)
    at = act.start / fps + float(chance.uniform(0.8, 2.6))
    nods = np.zeros(len(moves))
    while at + 0.7 < act.end / fps:
        into = np.clip((time - at) / 0.75, 0.0, 1.0)
        nods += float(chance.uniform(2.5, 6.0)) * np.sin(np.pi * into) ** 2 * (1.0 + 0.4 * np.sin(4.0 * np.pi * into))
        at += float(chance.uniform(2.0, 5.5))
    moves.head = then(moves.head, leaned(nods * weight))


# Hands on things --------------------------------------------------------------------------------


def _at_rest(figure: Figure, part: Part, side: str) -> Reach:
    """The hands of someone who sits, on their thighs or on the table before them."""
    sign = _sign(side)
    leg, arm = figure.legs[side], figure.arms[side]
    size = figure.leg_length / 0.8
    facing = yawed(part.heading)
    hip = part.ground + rotate(facing, figure.heads[figure.hips] + part.hips) + rotate(
        then(facing, part.pelvis), leg.hip - figure.heads[figure.hips])
    ankles = part.ankle_l if side == "l" else part.ankle_r
    ahead = rotate(facing, FORWARD)
    # The knee is about over the ankle; the hand lies on the line to it.
    knee = ankles.copy()
    knee[:, 2] = hip[:, 2] + np.clip(ankles[:, 2] + 0.96 * leg.lower - hip[:, 2], -0.5 * leg.upper, 0.8 * leg.upper)
    line = unit(knee - hip, ahead)
    long = float(np.linalg.norm(arm.knuckles - arm.wrist))
    wrist = hip + line * (0.78 * leg.upper - long) + np.array((0.0, 0.0, 0.105 * size)) + rotate(facing, LEFT) * (0.02 * sign * size)
    along = unit(line + rotate(facing, LEFT) * (-0.22 * sign) + np.array((0.0, 0.0, -0.12)))
    turn = aim(unit(arm.knuckles - arm.wrist), arm.palm, along, np.broadcast_to(-UP, along.shape))
    out = rotate(facing, unit(np.array((0.95 * sign, 0.55, -0.6))))
    if part.table.max() > 0.0:
        middle = part.ground + rotate(facing, figure.heads[figure.hips] + part.hips)
        inward = 0.1 if side == "l" else 0.13  # one hand lies a little before the other
        there = middle + rotate(facing, np.array((sign * inward * size, -(0.3 if side == "l" else 0.27) * size, 0.0)))
        there[:, 2] = part.top + 0.035 * size
        flat = aim(unit(arm.knuckles - arm.wrist), arm.palm, rotate(facing, unit(np.array((-0.75 * sign, -1.0, -0.06)))),
                     np.broadcast_to(-UP, along.shape))
        wrist = wrist + (there - wrist) * part.table[:, None]
        # Over the edge of the table, not through it.
        wrist[:, 2] += 0.12 * size * np.sin(np.pi * part.table)
        turn = blend(turn, flat, part.table)
        out = unit(out + UP * (0.5 * part.table)[:, None])
    return Reach(wrist, turn, ease((part.sits - 0.5) / 0.5), out)


def _hold(figure: Figure, moves: Moves, grip: Grip, n: int, fps: float) -> None:
    """The hands at what they hold, and on the way there and back."""
    share = np.zeros(n)
    rows = np.arange(n)
    into = ease((rows - grip.start) / max(grip.taken - grip.start, 1))
    out = ease((grip.end - rows) / max(grip.end - grip.left, 1)) if grip.end < n else np.ones(n)
    share[:] = into * out
    closed = ease((rows - (grip.taken - 0.18 * fps)) / (0.2 * fps)) * (ease((grip.left + 0.2 * fps - rows) / (0.2 * fps))
                                                                      if grip.end < n else 1.0)
    turn = yawed(grip.turn)
    for side in grip.sides:
        sign = _sign(side)
        arm = figure.arms[side]
        ready = 1.0 - closed  # a hand opens before it takes hold
        aside = grip.half + 0.03 * ready * figure.leg_length / 0.8
        wrist = grip.middle + rotate(turn, np.column_stack((sign * aside, np.full(n, grip.back), np.zeros(n))))
        hand = then(turn, aim(unit(arm.knuckles - arm.wrist), arm.palm, unit(np.array((-0.15 * sign, -1.0, 0.0))),
                                  np.array((-sign, 0.0, 0.0))))
        _into(moves, side, Reach(wrist, hand, share.copy()))
        curls = _OPEN * ready[:, None] + np.array((0.35, 0.8, 0.85, 0.85, 0.85)) * grip.curl * closed[:, None]
        _curl(moves, side, curls, share)
