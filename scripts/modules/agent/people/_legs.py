# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
What a person's legs and trunk do over time: go along a way, turn, sit down, get up, stand and sit still.

Each foot is put down where the body will be over it and stays there until it is lifted, so nothing slides
however the way bends, starts, stops or climbs; how high the hips are follows from how far the legs reach.
"""

from __future__ import annotations

__all__ = ("PACES", "Legs", "Pace", "Part", "Spot")

import math
from collections.abc import Callable
from dataclasses import dataclass, field, fields

import numpy as np
import numpy.typing as npt

from ._figure import Figure
from ._turns import (
    FORWARD,
    LEFT,
    ease,
    leaned,
    posture,
    rotate,
    smooth,
    smooth_below,
    then,
    undone,
    unwrapped,
    yawed,
)

Floats = npt.NDArray[np.float64]
Heights = Callable[[Floats], Floats]

_TURNING = 125.0  # degrees a second on the spot
_PUSH_OFF = 1.7  # m/s2
_ROUND_BENDS = 1.6  # m/s2
_CREEP = 0.25  # the slowest anybody moves on, m/s


@dataclass(frozen=True)
class Pace:
    """A way to get along, for a person whose legs are 0.8 m long."""

    speed: float  # m/s
    step: float  # seconds for one
    duty: float  # the share of the time each foot is on the ground
    lift: float  # how high the feet are lifted, m
    bounce: float
    sway: float
    swing: float  # of the arms, degrees
    elbow: float
    yaw: float
    lean: float
    strike: float  # how far the toes are up when the heel comes down, degrees
    push: float  # how far the heel is up when the toes leave


PACES = {
    "STROLL": Pace(0.85, 0.62, 0.64, 0.05, 0.0, 0.026, 12.0, 14.0, 4.0, 0.0, 12.0, 34.0),
    "WALK": Pace(1.35, 0.53, 0.60, 0.06, 0.0, 0.022, 20.0, 16.0, 6.0, 2.0, 18.0, 44.0),
    "HURRY": Pace(1.95, 0.45, 0.56, 0.08, 0.0, 0.018, 28.0, 32.0, 7.0, 5.0, 20.0, 50.0),
    "RUN": Pace(3.6, 0.36, 0.36, 0.20, 0.035, 0.01, 38.0, 78.0, 8.0, 9.0, 8.0, 55.0),
}


@dataclass
class Part:
    """What legs and trunk do for some frames; as in ``Moves``, and how the arms swing with it."""

    ground: Floats
    heading: Floats
    hips: Floats
    pelvis: Floats
    chest: Floats
    head: Floats
    ankle_l: Floats
    ankle_r: Floats
    foot_heading: Floats  # frames x 2, left and right
    foot_pitch: Floats
    toe_bend: Floats
    #: How far the left arm is forward in degrees (the right one is as far back), and how far elbows are bent.
    swing: Floats
    elbow: Floats
    #: How much the person sits, 0 to 1.
    sits: Floats
    #: How much their hands are on a table before them, 0 to 1, and how high that is.
    table: Floats
    top: Floats

    def __len__(self) -> int:
        return len(self.ground)

    @classmethod
    def joined(cls, parts: list[Part]) -> Part:
        return cls(*(np.concatenate([getattr(part, one.name) for part in parts]) for one in fields(cls)))


@dataclass
class Spot:
    """Where someone sits: the middle between their hip joints, which way they look, and what is under it."""

    hips: Floats
    heading: float
    #: The ground the feet are on, or None when they do not reach it.
    floor: float
    #: How far the back leans on something behind it, in degrees.
    back: float = 0.0


@dataclass
class _Foot:
    place: Floats  # on the ground, under the ankle
    heading: float
    tilt: float = 0.0  # of the ground there, toes up


@dataclass
class Legs:
    """Builds the parts one after another."""

    figure: Figure
    fps: float
    heights: Heights
    place: Floats
    heading: float
    parts: list[Part] = field(default_factory=list[Part])
    feet: dict[str, _Foot] = field(default_factory=dict[str, _Foot])
    seat: Spot | None = None

    def __post_init__(self) -> None:
        if not self.feet:
            self.feet = {side: self._foot(side, self.place, self.heading) for side in "lr"}
        self.parts.append(self._still(1))

    @property
    def count(self) -> int:
        """How many frames there are."""
        return sum(len(part) for part in self.parts)

    @property
    def size(self) -> float:
        """The person's legs over 0.8 m."""
        return self.figure.leg_length / 0.8

    def frames(self, seconds: float) -> int:
        return max(1, round(seconds * self.fps))

    # Feet ---------------------------------------------------------------------------------------

    def _foot(self, side: str, place: Floats, heading: float, narrow: float = 0.0) -> _Foot:
        """Where a foot belongs under a body, moved a little so that all of it is on a step, or tilted as the
        ground is."""
        leg = self.figure.legs[side]
        turn = yawed(heading)
        offset = leg.under * np.array((1.0 - narrow, 1.0, 0.0))
        spot = place + rotate(turn, offset)
        ahead = rotate(turn, FORWARD)
        length = max(float(leg.under[1] - leg.ball[1]), 0.05)
        shifts = np.array((0.0, 0.03, -0.03, 0.06, -0.06, 0.09, -0.09, 0.12, -0.12, 0.15, -0.15)) * self.size
        under = np.array((-0.25, 0.4, 1.0)) * length
        points = spot + ahead * (shifts[:, None, None] + under[None, :, None])
        points[..., 2] = place[2]
        z = self.heights(points.reshape(-1, 3)).reshape(len(shifts), 3)
        level = np.ptp(z, axis=1) < 0.025 * self.size  # comparing with NaN is False
        if level.any():
            best = int(np.flatnonzero(level)[0])
            spot = spot + ahead * shifts[best]
            spot[2] = float(z[best].mean())
            return _Foot(spot, heading)
        rise = float(z[0, 2] - z[0, 0]) if np.isfinite(z[0]).all() else 0.0
        middle = z[0, 1] if np.isfinite(z[0, 1]) else place[2]
        tilt = math.degrees(math.atan2(rise, 1.25 * length)) if abs(rise) < 0.7 * length else 0.0
        spot[2] = float(np.nanmax(z[0])) if tilt == 0.0 and np.isfinite(z[0]).any() else float(middle - 0.4 * math.tan(
            math.radians(tilt)) * length)
        return _Foot(spot, heading, tilt)

    def _planted(self, side: str, foot: _Foot, pitch: Floats) -> Floats:
        """Where the ankle is over a planted foot whose toes are up (it is on its heel) or whose heel is (on its
        ball)."""
        leg = self.figure.legs[side]
        turn = yawed(foot.heading)
        pivot = np.where((pitch >= 0.0)[:, None], leg.heel, leg.ball)
        base = rotate(then(turn, leaned(-foot.tilt)), pivot - leg.under)
        arm = rotate(then(turn, leaned(-(foot.tilt + pitch))), leg.ankle - pivot)
        return foot.place + base + arm

    # Going --------------------------------------------------------------------------------------

    def turn(self, heading: float) -> None:
        """Turn on the spot."""
        apart = (heading - self.heading + 180.0) % 360.0 - 180.0
        if abs(apart) < 2.0:
            return
        n = self.frames(max(0.55, abs(apart) / _TURNING + 0.25))
        time = np.arange(1, n + 1) / n
        self._travel(np.tile(self.place, (n, 1)), self.heading + apart * ease(time), PACES["WALK"], turning=apart)

    def go(self, points: Floats, pace: Pace, heading: float | None = None, *, facing: bool = False) -> None:
        """
        Go along ``points`` and end up looking along ``heading`` (by itself the way one came).

        :param facing: Do not turn into the way: step sideways or back, already turning to ``heading``.
        """
        if self.seat is not None:
            raise RuntimeError("a sitting person cannot walk")
        length = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(points[:, :2], axis=0), axis=1))))
        total = float(length[-1])
        if total < 0.02 * self.size:
            if heading is not None:
                self.turn(heading)
            return
        speed = pace.speed * math.sqrt(self.size) * (0.45 if facing else 1.0)
        at = np.linspace(0.0, total, max(12, math.ceil(total / (0.03 * self.size))) + 1)
        line = np.column_stack([np.interp(at, length, points[:, axis]) for axis in range(3)])
        gap = at[1]
        # The way the path goes at each place, looking a little ahead.
        reach = max(1, round(0.22 * self.size / gap))
        ahead = line[np.minimum(np.arange(len(line)) + reach, len(line) - 1)] - line[np.maximum(
            np.arange(len(line)) - reach, 0)]
        toward = unwrapped(np.degrees(np.arctan2(ahead[:, 0], -ahead[:, 1])))
        toward = smooth(toward, 0.5 * reach)
        bend = np.abs(np.gradient(np.radians(toward), gap))
        slope = np.abs(ahead[:, 2]) / np.maximum(np.linalg.norm(ahead[:, :2], axis=1), 1e-9)
        fast = np.minimum(speed, np.sqrt(_ROUND_BENDS * self.size / np.maximum(bend, 1e-6)))
        fast = np.minimum(fast, min(speed, 1.45 * self.size) / (1.0 + 3.0 * smooth(slope, 0.5 * reach)) + (
            speed - min(speed, 1.45 * self.size)) * np.clip(1.0 - 4.0 * slope, 0.0, 1.0))
        creep = min(_CREEP * self.size, speed)
        square = np.maximum(fast, creep) ** 2
        square[0] = square[-1] = creep ** 2
        most = 2.0 * _PUSH_OFF * self.size * gap * (1.6 if pace.speed > 3.0 else 1.0)
        for k in range(1, len(square)):
            square[k] = min(square[k], square[k - 1] + most)
        for k in range(len(square) - 2, -1, -1):
            square[k] = min(square[k], square[k + 1] + most)
        pass_ = np.sqrt(square)
        when = np.concatenate(([0.0], np.cumsum(2.0 * gap / (pass_[1:] + pass_[:-1]))))
        start = self.heading
        if facing:
            first, before = 0.0, 0.0
        else:
            first = (start - toward[0] + 180.0) % 360.0 - 180.0
            before = 0.0 if abs(first) < 50.0 else 0.55 * abs(first) / _TURNING
        over = float(when[-1])
        last = 0.0
        if facing:
            heading = start if heading is None else heading
        elif heading is not None:
            last = (heading - toward[-1] + 180.0) % 360.0 - 180.0
        settle = 0.18
        turned = abs(last) / _TURNING + 0.2 if abs(last) > 2.0 else 0.0
        end = max(before + over + settle, before + over + turned - 0.35)
        n = self.frames(end)
        time = np.arange(1, n + 1) / self.fps
        along = np.interp(time - before, when, at)
        body = np.column_stack([np.interp(along, at, line[:, axis]) for axis in range(3)])
        whole = smooth(np.concatenate((self.place[None], body)), 0.07 * self.fps)[1:]
        body[:, :2] = whole[:, :2]
        body[:, 2] = smooth(np.concatenate((self.place[None], body)), 0.16 * self.fps)[1:, 2]
        tail = ease((time - (time[-1] - 0.3)) / 0.3)[:, None]
        body = body + tail * (line[-1] - body[-1])
        if facing:
            assert heading is not None
            apart = (heading - start + 180.0) % 360.0 - 180.0
            facing_to = start + apart * ease(time / max(time[-1] - 0.1, 0.1))
        else:
            facing_to = np.interp(along, at, toward)
            facing_to = facing_to + first * (1.0 - ease(time / max(abs(first) / _TURNING, 0.35)))
            if turned:
                facing_to = facing_to + last * ease((time - (time[-1] - turned)) / turned)
            facing_to = facing_to + (start - (toward[0] + first))
        self._travel(body, facing_to, pace, turning=first if abs(first) > 50.0 else 0.0)

    def _travel(self, body: Floats, heading: Floats, pace: Pace, *, turning: float = 0.0) -> None:
        """Put the feet along the body's path."""
        n = len(body)
        whole = np.concatenate((self.place[None], body))
        speed = np.linalg.norm(np.gradient(whole[:, :2], 1.0 / self.fps, axis=0), axis=1)[1:]
        root = math.sqrt(self.size)
        rate = np.clip(speed / (pace.speed * root), 0.0, 1.0)
        rate = smooth(rate, 0.1 * self.fps)
        length = n / self.fps
        lead = min(0.4 * pace.step * root, 0.25 * length)  # the first heel comes up before the foot does
        count = max(2, round((length - lead) / (pace.step * root)))
        beat = (length - lead) / count
        time = np.arange(1, n + 1) / self.fps

        def at(when: float) -> tuple[Floats, float, float]:
            index = float(np.clip(when * self.fps - 1.0, 0.0, n - 1.0))
            low = int(index)
            share, high = index - low, min(low + 1, n - 1)
            return ((1.0 - share) * body[low] + share * body[high], float((1.0 - share) * heading[low] + share * heading[high]),
                    float(rate[round(index)]))

        # The foot on the side one turns or steps to goes first, or the one that is behind.
        ahead = rotate(yawed(self.heading), FORWARD)
        to_left = rotate(yawed(self.heading), LEFT)
        way = body[min(n - 1, round(1.2 * beat * self.fps))] - self.place
        if abs(turning) > 20.0:
            left_first = turning > 0.0 if not np.linalg.norm(way) else (heading[-1] > self.heading)
            left_first = heading[min(n - 1, round(1.5 * beat * self.fps))] > self.heading
        elif abs(float(way @ to_left)) > abs(float(way @ ahead)):
            left_first = float(way @ to_left) > 0.0
        else:
            behind = float((self.feet["l"].place - self.feet["r"].place) @ ahead) * (1.0 if way @ ahead >= 0.0 else -1.0)
            left_first = behind < -0.01 * self.size
        sides = ["lr"[(k + (0 if left_first else 1)) % 2] for k in range(count)]
        duty = [1.0 - (1.0 - pace.duty) * (0.75 + 0.25 * at(lead + (k + 0.5) * beat)[2]) for k in range(count)]
        if pace.duty < 0.5:  # a run begins and ends with steps
            duty = [0.62 + (pace.duty - 0.62) * at(lead + (k + 0.7) * beat)[2] for k in range(count)]
        lifts = [lead + k * beat for k in range(count)]
        lands = [min(lifts[k] + 2.0 * beat * (1.0 - duty[k]), length) for k in range(count)]
        ankles = {side: np.zeros((n, 3)) for side in "lr"}
        turns = {side: np.zeros(n) for side in "lr"}
        pitch = {side: np.zeros(n) for side in "lr"}
        toes = {side: np.zeros(n) for side in "lr"}
        for side in "lr":
            mine = [k for k in range(count) if sides[k] == side]
            foot = self.feet[side]
            struck, begin = 0.0, 0.0
            for place, k in enumerate([*mine, -1]):
                off = lifts[k] if k >= 0 else length + 1.0
                if k >= 0:
                    after = lifts[mine[place + 1]] if place + 1 < len(mine) else length
                    if k >= count - 2:
                        target = self._foot(side, body[-1], float(heading[-1]))
                    else:
                        middle, facing, quick = at((lands[k] + after) / 2.0)
                        target = self._foot(side, middle, facing, 0.5 * quick)
                    step = target.place - foot.place
                    if k >= count - 2 and np.linalg.norm(step) < 0.012 * self.size and abs(target.heading - foot.heading) < 2.0:
                        target = foot
                    onward = float(step @ rotate(yawed(target.heading), FORWARD))
                    stride = float(np.clip(onward / (1.6 * pace.speed * beat * self.size), 0.0, 1.0))
                    stairs = float(np.clip(1.0 - abs(step[2]) / (0.1 * self.size), 0.0, 1.0))
                    push = pace.push * max(stride, 0.25 if target is not foot else 0.0)
                    strike = pace.strike * stride * stairs - (12.0 if step[2] < -0.08 * self.size else 0.0)
                else:
                    target, push, strike = foot, 0.0, 0.0
                # On the ground: off the heel, flat, and up on the ball.
                here = (time > begin) & (time <= off) if begin else time <= off
                if here.any():
                    since, until = time[here] - begin, off - time[here]
                    rolls = struck * (1.0 - ease(since / (0.22 * beat))) if begin else np.zeros(len(since))
                    rises = -push * np.clip(1.0 - until / (0.62 * beat), 0.0, 1.0) ** 1.7 if push else np.zeros(len(since))
                    angle = np.where(rises < -1e-6, rises, rolls)
                    ankles[side][here] = self._planted(side, foot, angle)
                    turns[side][here] = foot.heading
                    pitch[side][here] = angle + foot.tilt
                    toes[side][here] = np.where(angle < 0.0, -angle, 0.0)
                if k < 0:
                    break
                landing = lands[k]
                air = (time > off) & (time < landing)
                if air.any():
                    u = (time[air] - off) / (landing - off)
                    self._swing(side, foot, target, u, push, strike, pace, float(at((off + landing) / 2.0)[2]),
                                ankles[side], turns[side], pitch[side], toes[side], np.flatnonzero(air))
                foot, struck, begin = target, strike, landing
            self.feet[side] = foot
        self._over(body, heading, ankles, turns, pitch, toes, pace, rate, lands, sides, beat, time)
        self.place, self.heading = body[-1].copy(), float(heading[-1])

    def _swing(self, side: str, foot: _Foot, target: _Foot, u: Floats, push: float, strike: float, pace: Pace, quick: float,
               ankles: Floats, turns: Floats, pitch: Floats, toes: Floats, rows: npt.NDArray[np.int64]) -> None:
        """A foot in the air, from where it was to where it comes down."""
        if target is foot:
            ankles[rows] = self._planted(side, foot, np.zeros(len(rows)))
            turns[rows], pitch[rows] = foot.heading, foot.tilt
            return
        first, last = self._planted(side, foot, np.array((-push,)))[0], self._planted(side, target, np.array((strike,)))[0]
        along = u + (ease(u) - u) * 0.75
        line = first + (last - first) * along[:, None]
        rise = float(last[2] - first[2])
        # Up a step the foot goes up first, and down one last.
        line[:, 2] = first[2] + rise * (ease(1.7 * u) if rise > 0.0 else ease(1.7 * u - 0.7))
        bump = np.sin(np.pi * u ** 0.85)
        far = math.dist(first[:2], last[:2])
        lift = (0.35 + 0.65 * quick) * pace.lift * self.size + 0.03 * far
        leg = self.figure.legs[side]
        toward = foot.heading + (target.heading - foot.heading) * ease(u)
        if abs(rise) > 0.05 * self.size:  # over the edges of the steps
            for reach in (leg.ball - leg.under, np.zeros(3), leg.heel - leg.under):
                under = line + rotate(yawed(toward), reach * np.array((1.0, 1.0, 0.0)))
                under[:, 2] = max(foot.place[2], target.place[2])
                floor = self.heights(under)
                free = line[:, 2] - leg.ankle[2] - floor - 0.03 * self.size
                want = np.where(np.isfinite(free) & (u > 0.15) & (u < 0.85), -free / np.maximum(bump, 0.2), 0.0)
                lift = max(lift, min(float(want.max()), 0.4 * self.size))
        line[:, 2] += lift * bump
        ankles[rows] = line
        turns[rows] = toward
        a, b = foot.tilt - push, target.tilt + strike
        hang = -0.35 * push * np.sin(np.pi * np.clip(u / 0.5, 0.0, 1.0))
        pitch[rows] = a + (b - a) * ease(np.clip(u * 1.15, 0.0, 1.0)) + hang
        toes[rows] = push * (1.0 - ease(u / 0.35))

    def _over(self, body: Floats, heading: Floats, ankles: dict[str, Floats], turns: dict[str, Floats],
              pitch: dict[str, Floats], toes: dict[str, Floats], pace: Pace, rate: Floats, lands: list[float],
              sides: list[str], beat: float, time: Floats) -> None:
        """What the trunk does over those feet."""
        n = len(body)
        # A full circle for two steps: 0 when the left foot comes down.
        base = 0.0 if sides[0] == "l" else math.pi
        when = [lands[0] - beat, *lands, lands[-1] + beat]
        circle = np.interp(time, when, base + math.pi * np.arange(-1, len(lands) + 1))
        soon = np.minimum(1.0, (time[-1] - time) / (0.8 * beat))
        amount = rate * np.clip(soon, 0.0, 1.0)
        amount = smooth(amount, 0.06 * self.fps)
        cosine, sine = np.cos(circle) * amount, np.sin(circle) * amount
        speed = np.linalg.norm(np.gradient(np.concatenate((self.place[None], body))[:, :2], 1.0 / self.fps, axis=0), axis=1)[1:]
        veer = np.radians(np.gradient(heading, 1.0 / self.fps)) if n > 1 else np.zeros(n)
        into = np.clip(-np.degrees(np.arctan2(speed * smooth(veer, 0.12 * self.fps), 9.81)), -9.0, 9.0)
        gain = smooth(np.gradient(speed, 1.0 / self.fps), 0.1 * self.fps) if n > 1 else np.zeros(n)
        lean = pace.lean * amount + np.clip(1.6 * gain, -4.0, 6.0)
        pelvis = posture(-pace.yaw * cosine, 0.5 * lean, 3.0 * sine + 0.4 * into)
        chest = posture(0.8 * pace.yaw * cosine, lean, -1.2 * sine + into)
        head = posture(0.1 * pace.yaw * cosine, 0.35 * lean, 0.35 * into)
        hips = np.zeros((n, 3))
        hips[:, 0] = pace.sway * self.size * sine
        hips[:, 1] = -0.012 * self.size * lean / 5.0
        if pace.bounce:  # a run is highest in the air and lowest over the foot
            hips[:, 2] = amount * self.size * (pace.bounce * np.cos(2.0 * circle - 0.5) - 0.035)
        part = Part(body, heading, hips, pelvis, chest, head, ankles["l"], ankles["r"],
                    np.column_stack((turns["l"], turns["r"])), np.column_stack((pitch["l"], pitch["r"])),
                    np.column_stack((toes["l"], toes["r"])), -pace.swing * cosine,
                    14.0 + (pace.elbow - 14.0) * amount, np.zeros(n), np.zeros(n), np.zeros(n))
        self._lower(part, amount)
        self.parts.append(part)

    def _lower(self, part: Part, amount: Floats) -> None:
        """Bring the hips down to where both legs reach their feet."""
        figure = self.figure
        facing = yawed(part.heading)
        centre = part.ground + rotate(facing, figure.heads[figure.hips] + part.hips)
        pelvis = then(facing, part.pelvis)
        room = np.full(len(part), np.inf)
        for side, ankles in (("l", part.ankle_l), ("r", part.ankle_r)):
            leg = figure.legs[side]
            hip = centre + rotate(pelvis, leg.hip - figure.heads[figure.hips])
            rest = float(np.linalg.norm(leg.ankle - leg.hip))
            reach = min(rest, 0.994 * leg.length) - 0.009 * leg.length * np.minimum(amount * 1.5, 1.0)
            flat = np.sum((hip - ankles)[:, :2] ** 2, axis=1)
            top = ankles[:, 2] + np.sqrt(np.maximum(reach ** 2 - flat, (0.35 * leg.length) ** 2))
            room = np.minimum(room, top - hip[:, 2])
        before = self.parts[-1].hips[-1, 2] + self.parts[-1].ground[-1, 2]
        wide = max(1, round(0.045 * self.fps))
        soft = smooth_below(room, wide)
        level = np.minimum(soft, 0.0) if np.all(part.hips[:, 2] == 0.0) else np.minimum(soft, 0.02 * self.size)
        # On from where the hips were, not with a jump.
        jump = before - (part.ground[0, 2] + part.hips[0, 2] + level[0])
        level = np.minimum(level + jump * (1.0 - ease(np.arange(1, len(part) + 1) / (0.3 * self.fps))), np.maximum(room, level))
        part.hips[:, 2] += level

    # Standing and sitting -----------------------------------------------------------------------

    def _still(self, n: int) -> Part:
        """As the person is, for ``n`` frames."""
        if self.parts:
            last = self.parts[-1]
            held = Part(*(np.repeat(getattr(last, one.name)[-1:], n, axis=0) for one in fields(Part)))
            return held
        none = np.tile(np.array((1.0, 0.0, 0.0, 0.0)), (n, 1))
        feet = self.feet
        ankles = {side: self._planted(side, foot, np.zeros(1)).repeat(n, axis=0) for side, foot in feet.items()}
        part = Part(np.tile(self.place, (n, 1)), np.full(n, self.heading), np.zeros((n, 3)), none, none.copy(), none.copy(),
                    ankles["l"], ankles["r"], np.tile([feet["l"].heading, feet["r"].heading], (n, 1)),
                    np.tile([feet["l"].tilt, feet["r"].tilt], (n, 1)), np.zeros((n, 2)), np.zeros(n), np.full(n, 14.0),
                    np.zeros(n), np.zeros(n), np.zeros(n))
        self.parts.append(part)
        self._lower(part, np.zeros(n))
        self.parts.pop()
        return part

    def wait(self, seconds: float) -> None:
        """Stay as one is."""
        if round(seconds * self.fps) > 0:
            self.parts.append(self._still(round(seconds * self.fps)))

    def before_seat(self, spot: Spot) -> Floats:
        """Where to stand, one's back to a seat, to sit down on it."""
        ahead = rotate(yawed(spot.heading), FORWARD)
        place = spot.hips + ahead * (self._shin(spot)[0] + float(self.figure.legs["l"].under[1]))
        place[2] = spot.floor
        return place

    def _shin(self, spot: Spot) -> tuple[float, float]:
        """How far before the hips and how high the ankles are when sitting."""
        legs = self.figure.legs.values()
        thigh, calf = (sum(getattr(leg, one) for leg in legs) / 2.0 for one in ("upper", "lower"))
        ankle = float(sum(leg.ankle[2] for leg in legs) / 2.0)
        knee = spot.floor + ankle + 0.985 * calf
        drop = float(np.clip((spot.hips[2] - knee) / thigh, -0.9, 0.5))
        ahead = thigh * math.sqrt(1.0 - drop * drop)
        if spot.hips[2] - drop * thigh - knee > 0.02:  # the feet do not reach the ground
            return ahead + 0.12 * calf, spot.hips[2] - 0.12 * thigh - 0.97 * calf
        return ahead + 0.14 * calf, spot.floor + ankle

    def sit(self, spot: Spot) -> None:
        """Sit down on what is right behind."""
        n = self.frames(1.15 * math.sqrt(self.size))
        part = self._still(n)
        u = np.arange(1, n + 1) / n
        self._seated(part, spot, u)
        self.parts.append(part)
        self.seat = spot

    def rise(self) -> None:
        """Get up from the seat, to where one stood before it."""
        if self.seat is None:
            return
        n = self.frames(1.05 * math.sqrt(self.size))
        part = self._still(n)
        u = 1.0 - np.arange(1, n + 1) / n
        self._seated(part, self.seat, u)
        self.parts.append(part)
        self.seat = None

    def _seated(self, part: Part, spot: Spot, u: Floats) -> None:
        """``part`` as far into sitting (1) as ``u`` says."""
        figure = self.figure
        turn = yawed(part.heading)
        middle = (figure.legs["l"].hip + figure.legs["r"].hip) / 2.0 - figure.heads[figure.hips]
        slouch = 12.0 + 0.6 * spot.back
        to = rotate(undone(turn), spot.hips - part.ground) - rotate(leaned(-slouch), middle) - figure.heads[figure.hips]
        stands = self._standing_hips()
        back, down = ease(u / 0.85), ease((u - 0.1) / 0.9)
        share = np.column_stack((back, back, down))
        part.hips[:] = stands + (to - stands) * share
        bow = np.sin(np.pi * np.clip(u, 0.0, 1.0) ** 0.9) ** 1.3
        part.pelvis[:] = posture(np.zeros(len(u)), 26.0 * bow - slouch * ease((u - 0.45) / 0.55), np.zeros(len(u)))
        part.chest[:] = posture(np.zeros(len(u)), 38.0 * bow - spot.back * ease((u - 0.5) / 0.5), np.zeros(len(u)))
        part.head[:] = posture(np.zeros(len(u)), 14.0 * bow, np.zeros(len(u)))
        part.swing[:] = 0.0
        part.elbow[:] = 14.0
        part.sits[:] = u
        _ahead, height = self._shin(spot)
        for side, ankles in (("l", part.ankle_l), ("r", part.ankle_r)):
            up = height - spot.floor - float(figure.legs[side].ankle[2])
            if up > 0.01:
                ankles[:, 2] += up * ease((u - 0.55) / 0.45) - float(ankles[0, 2] - self._planted(
                    side, self.feet[side], np.zeros(1))[0, 2]) * 1.0
        rows = np.flatnonzero(u < 0.75)
        if len(rows):  # the legs reach the feet all the way down
            piece = Part(*(getattr(part, one.name)[rows] for one in fields(Part)))
            room = self._room(piece)
            part.hips[rows, 2] += np.minimum(room, 0.0)

    def _standing_hips(self) -> Floats:
        for part in reversed(self.parts):
            up = np.flatnonzero(part.sits == 0.0)
            if len(up):
                return part.hips[up[-1]].copy()
        return np.zeros(3)

    def _room(self, part: Part) -> Floats:
        """How much higher the hips could be for the legs still to reach the feet."""
        figure = self.figure
        facing = yawed(part.heading)
        centre = part.ground + rotate(facing, figure.heads[figure.hips] + part.hips)
        pelvis = then(facing, part.pelvis)
        room = np.full(len(part), np.inf)
        for side, ankles in (("l", part.ankle_l), ("r", part.ankle_r)):
            leg = figure.legs[side]
            hip = centre + rotate(pelvis, leg.hip - figure.heads[figure.hips])
            flat = np.sum((hip - ankles)[:, :2] ** 2, axis=1)
            top = ankles[:, 2] + np.sqrt(np.maximum((0.994 * leg.length) ** 2 - flat, (0.2 * leg.length) ** 2))
            room = np.minimum(room, top - hip[:, 2])
        return room

    def stoop(self, bow: float, bend: float, down: float, hold: float, up: float) -> None:
        """Bow by ``bow`` degrees and bend the knees by ``bend`` metres over ``down`` seconds, stay, and come up."""
        n, a, b = self.frames(down) + self.frames(hold) + self.frames(up), self.frames(down), self.frames(down) + self.frames(hold)
        part = self._still(n)
        k = np.arange(1, n + 1)
        share = ease(k / a) * (1.0 - ease((k - b) / (n - b)))
        zero = np.zeros(n)
        part.pelvis = then(part.pelvis, posture(zero, 0.6 * bow * share, zero))
        part.chest = then(part.chest, posture(zero, bow * share, zero))
        part.head = then(part.head, posture(zero, 0.55 * bow * share, zero))
        part.hips[:, 1] += (0.0026 * self.size * bow + 0.16 * bend) * share
        part.hips[:, 2] -= bend * share
        if self.seat is None:
            part.hips[:, 2] += np.minimum(self._room(part), 0.0)
        self.parts.append(part)

    def slide(self, by: Floats, seconds: float, table: float | None = None) -> None:
        """Move with the seat one sits on, up to a table (the hands go onto it, ``table`` metres high) or away."""
        n = self.frames(seconds)
        part = self._still(n)
        share = ease(np.arange(1, n + 1) / n)[:, None]
        part.ground = part.ground + share * by
        part.ankle_l, part.ankle_r = part.ankle_l + share * by, part.ankle_r + share * by
        if table is None:
            part.table = part.table * (1.0 - share[:, 0])
        else:
            part.table, part.top = part.table + (1.0 - part.table) * share[:, 0], np.full(n, table)
        # The feet are lifted a little to go along.
        for ankles, late in ((part.ankle_l, 0.0), (part.ankle_r, 0.25)):
            ankles[:, 2] += 0.02 * self.size * np.sin(np.pi * np.clip((share[:, 0] - late) / 0.75, 0.0, 1.0))
        self.parts.append(part)
        self.place = self.place + by
        for foot in self.feet.values():
            foot.place = foot.place + by
        if self.seat is not None:
            self.seat = Spot(self.seat.hips + by, self.seat.heading, self.seat.floor, self.seat.back)
