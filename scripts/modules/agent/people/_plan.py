# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""Turn somebody's list of steps into a movement: where they go, when, and what they move on the way."""

from __future__ import annotations

__all__ = ("Heard", "Plan", "plan")

import math
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field, replace

import bpy
import numpy as np
import numpy.typing as npt

from .._doings import STEPS
from ..speech._lines import EACH, Line
from ._acts import GESTURES, Act, Grip, Looks, compose
from ._figure import Figure, Solved
from ._follow import drifts, followed
from ._legs import PACES, Legs, Pace, Part, Spot
from ._seats import ROOM, Seat, find, thickness, turned_to
from ._steps import Did, read
from ._talk import line, waited
from ._turns import LEFT, ease, leaned, rotate, smooth, undone, yawed
from ._ways import Ground, NoWay, Way
from ._world import Doorway, Track, World, moves_itself, person_at

Floats = npt.NDArray[np.float64]
#: Somebody who speaks to them, with the first and the last frame.
Heard = tuple[bpy.types.Object, int, int]

_TRACK = 4  # frames between the places the head is kept at
_CHAIR = 0.95  # what is wider than this (m) is not pulled out from a table
_BENCH = 2.0  # but for a bench without a back
_HEAVY = 0.75  # nor is what is larger picked up
_TRIES = 5  # to meet what is on its way


@dataclass
class Plan:
    """A movement, and all that goes with it."""

    figure: Figure
    start: int
    part: Part
    solved: Solved
    looks: Looks
    acts: list[Act]
    tracks: list[Track]
    #: Lines that are said: the second one begins, and the mouth and the sound of it.
    said: list[tuple[float, Line]]
    #: The last frame of the steps. The movement goes on breathing after it.
    end: int
    #: Where the head is: every few frames.
    head: list[list[float]] = field(default_factory=list[list[float]])
    every: int = _TRACK

    @property
    def last(self) -> int:
        return self.start + len(self.part) - 1


@dataclass
class _Held:
    """Something that is carried."""

    thing: bpy.types.Object
    matrix: Floats  # where it was when it was taken
    middle: Floats  # its middle then, and how high its foot was
    foot: float
    size: Floats  # across, along, up: as the person stood
    grip: Grip
    legs_at: int  # the frame of the legs it was taken at
    heading: float
    #: Where the middle is carried: left of the body, before it, up from the hips.
    carry: Floats
    path: list[tuple[int, int, Floats, Floats]] = field(default_factory=list[tuple[int, int, Floats, Floats]])


@dataclass
class _Sat:
    """A chair that was pulled out from a table to sit on it."""

    thing: bpy.types.Object
    out: Floats  # how far it is out beyond where one sits
    aside: Floats  # where to step out to, beside it


class _Planner:
    def __init__(self, figure: Figure, world: World, start: int, fps: float) -> None:
        self.world: World = world
        self.start: int = start
        self.fps: float = fps
        self.figure: Figure = figure
        self.size: float = self.figure.leg_length / 0.8
        self.tall: float = 1.04 * self.figure.height
        self.acts: list[Act] = []
        self.grips: list[Grip] = []
        self.held: _Held | None = None
        self.carried: list[_Held] = []
        self.sat: _Sat | None = None
        self.bare: float | None = None
        self.said: list[tuple[int, Line]] = []
        place = self.figure.place.copy()
        around = self._around(place, place, 1.0, start)
        z = around.heights(place[None], up=0.6, down=3.0)  # who floats comes down to it
        if np.isfinite(z[0]):
            place[2] = float(z[0])
        else:
            self.bare = float(place[2])
            around = self._around(place, place, 1.0, start)
        self.legs: Legs = Legs(self.figure, fps, around.steps, place, self.figure.heading)

    # Time ---------------------------------------------------------------------------------------

    @property
    def frame(self) -> int:
        """The scene's frame the legs have come to."""
        return self.start + self.legs.count - 1

    def frames(self, seconds: float) -> int:
        return max(1, round(seconds * self.fps))

    def keep(self) -> Callable[[], None]:
        """What brings all back to how it is now, after a step that could not be done."""
        legs = self.legs
        place, heading, feet, seat, held, sat = legs.place.copy(), legs.heading, dict(legs.feet), legs.seat, self.held, self.sat
        parts, acts, grips, carried, said = (
            len(entries) for entries in (legs.parts, self.acts, self.grips, self.carried, self.said))
        tracks = {thing: list(entries) for thing, entries in self.world.tracks.items()}

        def restore() -> None:
            legs.place, legs.heading, legs.feet, legs.seat, self.held, self.sat = place, heading, feet, seat, held, sat
            self.world.tracks = tracks
            del legs.parts[parts:], self.acts[acts:], self.grips[grips:], self.carried[carried:], self.said[said:]

        return restore

    # The ground ---------------------------------------------------------------------------------

    def _around(self, a: Floats, b: Floats, wide: float, frame: int | None = None) -> Ground:
        apart = float(np.linalg.norm((a - b)[:2]))
        margin = min((2.5 + 0.35 * apart) * wide, max(40.0, 0.5 * apart))
        up = (3.0 + 0.4 * apart) * wide
        low, high = np.minimum(a, b) - (margin, margin, up), np.maximum(a, b) + (margin, margin, up)
        without = [] if self.held is None else [self.held.thing]
        level = self.bare
        if level is None and not np.isfinite(b[2]):
            level = 0.0
        return self.world.ground(self.frame if frame is None else frame, low, high, self.size, level, without)

    def _way(self, *, to: Floats | None = None, near: Floats | None = None, reach: float = 0.0, what: str = "there"
             ) -> tuple[Way, Ground]:
        """The way from where the person stands; the part of the scene looked at grows until there is one."""
        goal = to if to is not None else near
        assert goal is not None
        error: NoWay | None = None
        for wide in (1.0, 3.0, 9.0):
            ground = self._around(self.legs.place, goal, wide)
            try:
                return ground.way(self.legs.place, self.tall, to=to, near=near, reach=reach, what=what), ground
            except NoWay as wrong:
                error = wrong
                if wrong.final:
                    break
        assert error is not None
        raise error

    # Going --------------------------------------------------------------------------------------

    def go(self, pace: Pace, *, to: Floats | None = None, near: Floats | None = None, reach: float = 0.0,
           heading: float | None = None, face: Floats | None = None, what: str = "there") -> None:
        """
        Walk to a point, or to within ``reach`` of one, opening doors that are shut.

        :param heading: Which way to look in the end; ``face``: what to look at.
        """
        self._up()
        for _door in range(12):
            way, ground = self._way(to=to, near=near, reach=reach, what=what)
            self.legs.heights = ground.steps
            door = self._first_door(way.points)
            if door is None:
                last = way.points[-1]
                if face is not None and np.linalg.norm((face - last)[:2]) > 0.05:
                    heading = _heading(face - last)
                self.legs.go(way.points, pace, heading)
                return
            self._through(door, way, pace, ground)
        raise NoWay(f"there are too many doors on the way to {what}")

    def _first_door(self, points: Floats) -> Doorway | None:
        """The first door in a way that is not open."""
        best: tuple[float, Doorway] | None = None
        a, b = points[:-1, :2], points[1:, :2]
        for door in self.world.doors(self.frame):
            if door.open >= 62.0:
                continue
            for leaf in (door.shut, door.now):
                start, end = door.hinge[:2], door.hinge[:2] + leaf * door.width
                along, across = b - a, end - start
                bottom = along[:, 0] * across[1] - along[:, 1] * across[0]
                safe = np.where(np.abs(bottom) < 1e-12, 1.0, bottom)
                away = start - a
                s = (away[:, 0] * across[1] - away[:, 1] * across[0]) / safe
                u = (away[:, 0] * along[:, 1] - away[:, 1] * along[:, 0]) / safe
                z = points[:-1, 2]
                hits = np.flatnonzero((np.abs(bottom) > 1e-12) & (s >= 0.0) & (s <= 1.0) & (u >= -0.05) & (u <= 1.05)
                                      & (z > door.bottom - 0.4) & (z < door.top - 0.5))
                if len(hits):
                    at = float(hits[0] + s[hits[0]])
                    if best is None or at < best[0]:
                        best = (at, door)
        return None if best is None else best[1]

    def _through(self, door: Doorway, way: Way, pace: Pace, ground: Ground) -> None:
        """Go up to a door and open it."""
        if moves_itself(door.thing):
            raise NoWay(f"{door.thing.name!r} is in the way, and it moves by itself")
        # Which side of the door the person comes from.
        normal = np.array((-door.shut[1], door.shut[0]))
        line = way.points[:, :2] - door.hinge[:2]
        crossing = int(np.abs(line @ normal).argmin())
        before = line[: max(crossing, 1)] @ normal
        side = math.copysign(1.0, float(before[-min(8, len(before)):].mean()))
        normal = normal * side
        # Turning the leaf to the left moves it to the side ``(-y, x)`` of itself.
        away = -side
        sign = door.sign or away
        toward = sign == side
        sticks = max(0.0, float(door.now @ normal)) * door.width
        knob = door.width - 0.07
        stand2 = door.hinge[:2] + door.shut * (knob - 0.02) + normal * (0.46 * self.size + sticks + (0.08 if toward else 0.0))
        stand = np.array((*stand2, door.bottom))
        closed = ground.way(self.legs.place, self.tall, to=stand, what=f"the door {door.thing.name!r}")
        apart = float(np.linalg.norm(closed.points[-1, :2] - self.legs.place[:2]))
        faces = _heading(np.array((*(-normal), 0.0)))
        if apart > 0.12 * self.size:
            self.legs.go(closed.points, pace, faces)
        else:
            self.legs.turn(faces)
        # The hand on the side of the hinge, so as not to stand in the way of the arm.
        ahead = np.array((*(-normal), 0.0))
        left = np.array((-ahead[1], ahead[0]))
        hand = "l" if float(-door.shut @ left) > 0.0 else "r"
        if self.held is not None and hand in self.held.grip.sides:
            hand = "r" if hand == "l" else "l"
        free = self.held is None or hand not in self.held.grip.sides
        reach, turning = self.frames(0.4), self.frames(0.95)
        first = self.legs.count - 1
        final = math.radians(96.0) * sign
        across = door.shut[0] * door.now[1] - door.shut[1] * door.now[0]
        now = math.atan2(across, float(door.shut @ door.now)) if door.open > 0.5 else 0.0
        share = ease(np.arange(turning + 1) / turning)
        angles = now + (final - now) * share
        matrix = self.world.matrix(door.thing, self.frame)
        matrices = np.stack([_about(door.hinge, angle - now) @ matrix for angle in angles])
        self.world.tracks.setdefault(door.thing, []).append(Track(door.thing, self.start + first + reach, matrices))
        self.legs.wait((reach + 0.62 * turning) / self.fps)
        if free:
            angle = np.arctan2(door.shut[1], door.shut[0]) + np.concatenate((np.full(first + reach, now), angles))
            total = len(angle)
            height = door.bottom + min(0.98 * self.size, 0.62 * (door.top - door.bottom))
            leaf = np.column_stack((np.cos(angle), np.sin(angle)))
            face = np.column_stack((-leaf[:, 1], leaf[:, 0])) * side
            spot = np.column_stack((door.hinge[:2] + leaf * knob + face * 0.055, np.full(total, height)))
            turn = np.degrees(np.arctan2(-face[:, 0], face[:, 1]))
            stop = first + reach + round(0.6 * turning)
            self.grips.append(Grip(first, first + reach, stop, stop + self.frames(0.35), hand, spot, turn, 0.0, 0.085 * self.size,
                                   0.75))
        self.acts.append(Act("LOOK", first, first + reach + turning // 2, np.array(((*(door.hinge[:2] + door.shut * knob), door.bottom
                                                                                   + 1.05 * self.size),))))

    # Sitting ------------------------------------------------------------------------------------

    def sit(self, thing: bpy.types.Object, at: Floats | None, pace: Pace) -> None:
        self._up()
        lead = _lead_of(thing)
        copies = self.world.of(thing, self.frame)
        if not copies:
            raise ValueError(f"{thing.name!r} has no surface that is seen")
        box = np.concatenate([copy.corners for copy in copies])
        middle = (box.min(axis=0) + box.max(axis=0)) / 2.0
        near = middle if at is None else at
        reach = float(np.ptp(box, axis=0)[:2].max()) / 2.0 if at is None else 0.6
        low, high = near - reach - 1.6 * self.size, near + reach + 1.6 * self.size
        low[2], high[2] = float(box[:, 2].min()) - 1.0, max(float(box[:, 2].max()), float(box[:, 2].min()) + self.tall) + 0.5
        without = {thing, *([] if self.held is None else [self.held.thing])}
        around = self.world.ground(self.frame, low, high, self.size, self.bare, without)
        fixed = moves_itself(lead) or not self._light(lead, np.ptp(box, axis=0))
        seat = find(thing, copies, self.figure, around, at, self.legs.place, fixed=fixed)
        ahead = turned_to(seat.heading)
        spot = Spot(seat.at + np.array((0.0, 0.0, thickness(self.figure))), seat.heading, seat.floor,
                    7.0 if seat.back is not None and seat.back < 0.24 * self.size else 0.0)
        before = self.legs.before_seat(spot)
        need = ROOM * self.size
        if seat.room >= need:
            clear = before + ahead * min(0.26 * self.size, max(seat.room - 0.2 * self.size, 0.0))
            self.go(pace, to=clear, heading=seat.heading, what=repr(thing.name))
            self._straight(before, seat.heading, pace)
            self.legs.sit(spot)
            return
        if fixed:
            raise ValueError(f"there is no room before {thing.name!r} to sit down on it")
        self._pull_out(lead, seat, spot, before, ahead, need, around, pace)

    def _light(self, thing: bpy.types.Object, extent: Floats) -> bool:
        """Whether one pulls it out from a table: a chair, or a bench that nobody else sits on."""
        if max(extent[:2]) <= _CHAIR * self.size:
            return True
        if max(extent[:2]) > _BENCH or min(extent[:2]) > 0.5 * self.size or extent[2] > 0.6 * self.size:
            return False
        return not any(step.kind == "SIT" and step.thing is not None and _lead_of(step.thing) == thing
                       for other in self.world.people if other != self.figure.obj and (record := read(other)) is not None
                       for step in record.steps)

    def _pull_out(self, chair: bpy.types.Object, seat: Seat, spot: Spot, before: Floats, ahead: Floats, need: float,
                  around: Ground, pace: Pace) -> None:
        """Take a chair out from under a table, get in before it, sit down and move up."""
        left = rotate(yawed(seat.heading), LEFT)
        out = -ahead * float(np.clip(need - seat.room + 0.1 * self.size, 0.25 * self.size, 0.6 * self.size))
        beside = seat.size[0] / 2.0 + 0.24 * self.size
        behind = seat.at + ahead * (seat.edge - seat.size[1])
        choices: list[tuple[float, float, Floats]] = []
        for sign in (1.0, -1.0):
            place = seat.at + left * sign * beside + ahead * (seat.edge - 0.55 * seat.size[1])
            place[2] = seat.floor
            stops = np.array([place, place + out, place + out + ahead * float((before - place) @ ahead)])
            room = float(around.clear(stops, self.tall).min())
            if room < 0.12 * self.size or not np.isfinite(around.heights(stops)).all():
                continue
            choices.append((float(np.linalg.norm((place - self.legs.place)[:2])) - 2.0 * min(room, 0.3), sign, place))
        backwards = around.clear((behind + out + np.array((0.0, 0.0, seat.floor - behind[2])))[None], self.tall)[0]
        if not choices or backwards < 0.02:
            raise ValueError(f"there is no room round {chair.name!r} to pull it out and sit down on it")
        error: Exception | None = None
        for _far, sign, place in sorted(choices, key=lambda one: one[0]):
            try:
                self.go(pace, to=place, heading=seat.heading, what=repr(chair.name))
            except NoWay as wrong:
                error = wrong
                continue
            break
        else:
            assert error is not None
            raise error
        # One hand on the chair, step back with it.
        hand = "r" if sign > 0.0 else "l"
        first = self.legs.count - 1
        reach = self.frames(0.35)
        self.legs.wait(reach / self.fps)
        begin = self.legs.count - 1
        self.legs.go(np.stack((self.legs.place, self.legs.place + out)), PACES["WALK"], seat.heading, facing=True)
        moved = self.legs.count - 1 - begin
        self._move(chair, begin, out, moved)
        if self.held is None or hand not in self.held.grip.sides:
            total = self.legs.count
            share = np.concatenate((np.zeros(begin + 1), ease(np.arange(1, moved + 1) / moved)))[:total]
            grab = seat.at + left * sign * (0.36 * seat.size[0])
            grab = grab + ahead * (seat.edge - seat.size[1] + 0.05)
            high = max(self._top_of(chair, grab), seat.at[2] + 0.02)
            grab[2] = min(high, seat.floor + 1.0 * self.size) + 0.015
            spots = grab + share[:, None] * out
            self.grips.append(Grip(first, first + reach, total - 1, total - 1 + self.frames(0.3), hand, spots,
                                   np.full(total, seat.heading), 0.0, 0.07 * self.size, 0.6))
        # Forward past the edge, and sideways in before the seat.
        ready = replace(spot, hips=spot.hips + out)
        stand = before + out
        turn_in = self.legs.place + ahead * float((stand - self.legs.place) @ ahead)
        self.legs.go(_line(self.legs.place, turn_in), PACES["WALK"], seat.heading, facing=True)
        self.legs.go(_line(self.legs.place, stand), PACES["WALK"], seat.heading, facing=True)
        self.legs.sit(ready)
        # Up to the table again, as far as the belly lets one.
        gap = seat.edge + seat.room - 0.17 * self.size
        far = float(np.linalg.norm(out))
        back_in = -out * float(np.clip((far + min(gap, 0.0)) / far, 0.0, 1.0))
        if float(np.linalg.norm(back_in)) < 0.04:
            back_in = np.zeros(3)
        if seat.table is not None or np.any(back_in):
            self.legs.wait(0.15)
            self._slide(chair, back_in, seat.table)
        self.sat = _Sat(chair, back_in, turn_in)

    def _slide(self, chair: bpy.types.Object, by: Floats, table: float | None = None) -> None:
        begin = self.legs.count - 1
        self.legs.slide(by, 0.6, table)
        if np.any(by):
            self._move(chair, begin, by, self.legs.count - 1 - begin)

    def _move(self, thing: bpy.types.Object, begin: int, by: Floats, count: int) -> None:
        """Slide a thing over the floor from the ``begin``th frame on."""
        frame = self.start + begin
        matrix = self.world.matrix(thing, frame)
        matrices = np.repeat(matrix[None], count + 1, axis=0)
        matrices[:, :3, 3] += ease(np.arange(count + 1) / count)[:, None] * by
        self.world.tracks.setdefault(thing, []).append(Track(thing, frame, matrices))

    def _top_of(self, thing: bpy.types.Object, at: Floats) -> float:
        """How high a thing is somewhere."""
        copies = self.world.of(thing, self.frame)
        box = np.concatenate([copy.corners for copy in copies])
        ground = Ground(copies, box.min(axis=0) - 0.1, box.max(axis=0) + 0.1, self.size)
        z, _hit = ground.down(np.array(((at[0], at[1], float(box[:, 2].max()) + 0.05),)), 3.0)
        return float(z[0]) if np.isfinite(z[0]) else -math.inf

    def _up(self) -> None:
        """Stand, whatever the person does now."""
        if self.legs.seat is None:
            return
        sat = self.sat
        self.sat = None
        if sat is not None:
            self._slide(sat.thing, -sat.out)
        self.legs.rise()
        if sat is not None:  # out sideways, as they came
            heading = self.legs.heading
            self.legs.go(_line(self.legs.place, sat.aside), PACES["WALK"], heading, facing=True)

    def _straight(self, to: Floats, heading: float, pace: Pace) -> None:
        """The last bit without turning."""
        if np.linalg.norm((to - self.legs.place)[:2]) > 0.02:
            self.legs.go(_line(self.legs.place, to), pace, heading, facing=True)

    # Hands --------------------------------------------------------------------------------------

    def _hand(self, said: object, at: Floats | None) -> str:
        """Which hand to use for something: the free one, or the one that is nearer."""
        if said in ("LEFT", "RIGHT"):
            return "l" if said == "LEFT" else "r"
        busy: set[str] = set() if self.held is None else set(self.held.grip.sides)
        if len(busy) == 1:
            return "l" if "r" in busy else "r"
        if at is None:
            return "r"
        way = rotate(undone(yawed(self.legs.heading)), at - self.body)
        return "l" if way[0] > 0.25 * abs(way[1]) else "r"

    def _stoop(self, at: Floats, sides: str, half: float, back: float) -> tuple[float, float, float]:
        """How far to bow (degrees) and to bend the knees (m) to reach a place in the world, and how far the hands are
        from it even so."""
        goal = rotate(undone(yawed(self.legs.heading)), at - self.legs.place)
        if self.legs.seat is not None:
            goal = goal - self.legs.parts[-1].hips[-1]
        figure = self.figure
        hips = figure.heads[figure.hips]
        bows, bends = np.meshgrid(np.arange(0.0, 86.0, 3.0), np.linspace(0.0, 0.62 * figure.leg_length, 14), indexing="ij")
        if self.legs.seat is not None:
            bends = np.zeros_like(bends)
        deep = bends / figure.leg_length
        worst = np.zeros(bows.shape)
        for side in sides:
            sign = 1.0 if side == "l" else -1.0
            wrist = goal + np.array((sign * half, back, 0.0))
            shoulder = figure.arms[side].shoulder - hips
            turn = leaned(bows)
            place = hips + np.stack((np.zeros_like(bows), 0.0026 * self.size * bows + 0.16 * bends, -bends), axis=-1) + rotate(
                turn, np.broadcast_to(shoulder, (*bows.shape, 3)))
            far = np.linalg.norm(place - wrist, axis=-1)
            worst = np.maximum(worst, np.maximum(far - 0.93 * figure.arms[side].length, 0.0))
        cost = (bows / 70.0) ** 2 + 1.4 * deep ** 2 / 0.3 + 90.0 * worst / self.size
        best = np.unravel_index(int(cost.argmin()), cost.shape)
        return float(bows[best]), float(bends[best]), float(worst[best])

    def _reach_for(self, goal: Floats, sides: str, half: float, back: float, down: float, hold: float, up: float) -> tuple[int, int, int]:
        """Bend to ``goal`` (in the world) and come up again: when the hands are there, when they leave, the end."""
        bow, bend, short = self._stoop(goal, sides, half, back)
        if short > 0.09 * self.size:
            far = float(np.linalg.norm((goal - self.body)[:2]))
            raise ValueError(f"it is out of reach: they get no nearer to it than {far:.2f} m")
        first = self.legs.count - 1
        self.legs.stoop(bow, bend, down, hold, up)
        return first + self.frames(down), first + self.frames(down) + self.frames(hold), self.legs.count - 1

    def pick_up(self, thing: bpy.types.Object, said: object, pace: Pace) -> None:
        if self.held is not None:
            raise ValueError(f"their hands are full: they carry {self.held.thing.name!r}")
        if thing in self.world.people:
            raise ValueError("people are not picked up")
        lead = _lead_of(thing)
        if moves_itself(lead):
            raise ValueError(f"{lead.name!r} moves by itself, so it cannot be picked up")
        copies = self.world.of(lead, self.frame)
        if not copies:
            raise ValueError(f"{thing.name!r} has no surface that is seen")
        points = np.concatenate([copy.shape.co.astype(np.float64) @ copy.matrix[:3, :3].T + copy.matrix[:3, 3] for copy in copies])
        low, high = points.min(axis=0), points.max(axis=0)
        middle = (low + high) / 2.0
        if float(np.sort(high - low)[1]) > _HEAVY * self.size:
            raise ValueError(f"{thing.name!r} is too large to be picked up")
        self._near(middle, max(0.33 * self.size, 0.2 * self.size + float(np.max((high - low)[:2])) / 2.0), pace, thing.name)
        turn = yawed(self.legs.heading)
        local = rotate(undone(turn), points - middle)
        size = np.ptp(local, axis=0)
        middle = middle + rotate(turn, (local.min(axis=0) + local.max(axis=0)) / 2.0)
        one = said != "BOTH" and (said in ("LEFT", "RIGHT") or size[0] < 0.2 * self.size)
        sides = self._hand(said, middle) if one else "lr"
        # Taken a little over its middle when it is tall, and by the edge when it is wide.
        take = middle.copy()
        take[2] = low[2] + min(max(0.55 * size[2], 0.03), size[2] * 0.9) if size[2] < 0.5 * self.size else low[2] + 0.4 * size[2]
        half = min(float(size[0]) / 2.0, 0.42 * self.size) + 0.012 * self.size
        back = 0.085 * self.size
        if one:
            half = min(half, 0.075 * self.size)
        there, _leave, end = self._reach_for(take, sides, half, back, 0.75, 0.25, 0.7)
        first = self.legs.count - 1 - (end - there) - self.frames(0.75)
        total = self.legs.count
        grip = Grip(max(first, 0), there, total, total + 10 ** 6, sides, np.zeros((0, 3)), np.zeros(0), half, back,
                    float(np.clip(1.0 - (2.0 * half if one else 0.12) / (0.17 * self.size), 0.2, 0.95)))
        shoulder = self.figure.arms["r"].shoulder[2] - self.figure.heads[self.figure.hips][2]
        carry = np.array(((0.13 if sides == "l" else -0.13) * self.size, -0.34 * self.size, 0.44 * shoulder)) if one else np.array(
            (0.0, -max(0.3 * self.size, 0.2 * self.size + size[1] / 2.0), 0.36 * shoulder))
        # A thing that hangs down is held higher.
        held = _Held(lead, self.world.matrix(lead, self.start + there), take, float(low[2]), size, grip, there, self.legs.heading, carry)
        held.path.append((there, self.legs.count - 1, take, np.zeros(3)))
        self.held = held
        self.acts.append(Act("REACH", max(first - self.frames(0.3), 0), there + self.frames(0.3), take[None].copy()))

    def put_down(self, thing: bpy.types.Object | None, at: Floats | None, pace: Pace) -> None:
        held = self.held
        if held is None:
            raise ValueError("there is nothing in their hands to put down")
        if at is None:
            assert thing is not None
            copies = self.world.of(thing, self.frame)
            if not copies:
                raise ValueError(f"{thing.name!r} has no surface that is seen")
            box = np.concatenate([copy.corners for copy in copies])
            low, high = box.min(axis=0), box.max(axis=0)
            at = (low + high) / 2.0
            at[2] = float(high[2])
            top = self._top_of(thing, at)
            at[2] = top if top > -math.inf else at[2]  # it has a top there
        rise = held.middle[2] - held.foot
        self._near(at, max(0.36 * self.size, 0.2 * self.size + held.size[1] / 2.0), pace, "there" if thing is None else thing.name)
        goal = at + np.array((0.0, 0.0, rise))
        there, leave, end = self._reach_for(goal, held.grip.sides, held.grip.half, held.grip.back, 0.8, 0.3, 0.7)
        held.path.append((there - self.frames(0.8), there, goal, np.zeros(3)))
        held.grip.left = there + (leave - there) // 2
        held.grip.end = end
        self.acts.append(Act("REACH", there - self.frames(0.9), leave, at[None].copy()))
        self._let_go(held)

    @property
    def body(self) -> Floats:
        """Where the trunk is, on the ground: over the feet, or on the seat."""
        if self.legs.seat is None:
            return self.legs.place
        return np.array((*self.legs.seat.hips[:2], self.legs.place[2]))

    def _near(self, at: Floats, reach: float, pace: Pace, name: str) -> None:
        """Go to within an arm's length of a place, and face it."""
        way = at - self.body
        flat = float(np.linalg.norm(way[:2]))
        turn = (_heading(way) - self.legs.heading + 180.0) % 360.0 - 180.0
        if self.legs.seat is not None:
            if abs(turn) < 60.0 and self._stoop(at, "r", 0.0, 0.08 * self.size)[2] < 0.03 * self.size:
                return
        elif flat <= reach + 0.14 * self.size:
            self.legs.turn(self.legs.heading + turn)
            return
        self.go(pace, near=at, reach=reach, face=at, what=repr(name) if name != "there" else name)

    def _let_go(self, held: _Held) -> None:
        self.carried.append(held)
        self.held = None

    def carry(self, part: Part, held: _Held) -> None:
        """Where something is while it is carried, now that all of the way is known."""
        n = len(part)
        facing = yawed(part.heading)
        body = part.ground + rotate(facing, self.figure.heads[self.figure.hips] + part.hips * np.array((1.0, 1.0, 1.0)) + held.carry)
        body = smooth(body, 0.05 * self.fps)
        middle, turn = body.copy(), part.heading.copy()
        rows = np.arange(n)
        first = held.path[0]
        taken, up = first[0], first[1]
        raised = ease((rows - taken - 0.12 * self.fps) / max(up - taken - 0.12 * self.fps, 1))[:, None]
        middle = first[2] + (body - first[2]) * raised
        middle[:, 2] = first[2][2] + (body[:, 2] - first[2][2]) * ease((rows - taken) / max(0.8 * (up - taken), 1))
        if len(held.path) > 1:
            begin, there, goal, _none = held.path[1]
            down = ease((rows - begin) / max(there - begin, 1))[:, None]
            middle = middle + (goal - middle) * down
            middle[:, 2] += 0.03 * self.size * np.sin(np.pi * down[:, 0])
            turn = np.where(rows > there, turn[min(there, n - 1)], turn)
        turn = np.where(rows < taken, held.heading, turn)
        held.grip.middle, held.grip.turn = middle, turn
        if held.grip.end > 10 ** 6:
            held.grip.left = held.grip.end = n + 10 ** 6
        last = min(held.grip.left, n - 1)
        rows = np.arange(taken, last + 1)
        matrices = np.empty((len(rows), 4, 4))
        matrices[:] = np.eye(4)
        angle = np.radians(turn[rows] - held.heading)
        c, s = np.cos(angle), np.sin(angle)
        spin = np.zeros((len(rows), 3, 3))
        spin[:, 0, 0], spin[:, 0, 1], spin[:, 1, 0], spin[:, 1, 1], spin[:, 2, 2] = c, -s, s, c, 1.0
        matrices[:, :3, :3] = spin @ held.matrix[:3, :3]
        matrices[:, :3, 3] = middle[rows] + np.einsum("nij,j->ni", spin, held.matrix[:3, 3] - held.middle)
        self.world.tracks.setdefault(held.thing, []).append(Track(held.thing, self.start + taken, matrices))

    # Steps --------------------------------------------------------------------------------------

    def _where(self, step: Did, first: int, last: int) -> Floats:
        """What a step looks at, for the frames from ``first`` to ``last``, or one place."""
        thing = step.thing
        if thing is not None and thing in self.world.people:
            if person_at(thing, self.start + first) is not None:
                return np.stack([_known(person_at(thing, self.start + k)) for k in range(first, max(last, first + 1))])
            other = Figure(thing)
            up = other.heads[other.head]
            over = 0.35 * (other.height - up[2])
            if drifts(thing):
                return followed(thing, self.start + first, self.start + max(last - 1, first), (0.0, 0.0, over),
                                bone=other.ch.bone("head") or "")
            return (other.place + np.array((0.0, 0.0, up[2] + over)))[None]
        if step.at is not None:
            return np.array(step.at, dtype=np.float64)[None]
        assert thing is not None
        copies = self.world.of(thing, self.start + first)
        if not copies:
            return np.array(thing.matrix_world.translation[:], dtype=np.float64)[None]
        box = np.concatenate([copy.corners for copy in copies])
        middle = (box.min(axis=0) + box.max(axis=0)) / 2.0
        if drifts(thing):
            home = np.linalg.inv(np.array(thing.matrix_world, dtype=np.float64))
            return followed(thing, self.start + first, self.start + max(last - 1, first),
                            (home[:3, :3] @ middle + home[:3, 3]).tolist())
        lead = self.world.lead(thing)
        if lead is None:
            return middle[None]
        home = np.linalg.inv(self.world.matrix(lead, self.start + first))
        local = home[:3, :3] @ middle + home[:3, 3]
        return np.stack([(m := self.world.matrix(lead, self.start + k))[:3, :3] @ local + m[:3, 3]
                         for k in range(first, max(last, first + 1))])

    def legs_step(self, step: Did) -> None:
        """A step that takes the legs."""
        pace = PACES[str(step.values.get("pace", "WALK"))]
        at = None if step.at is None else np.array(step.at, dtype=np.float64)
        if step.kind == "GO":
            if step.thing is None or (step.at is not None and step.thing not in self.world.people):
                assert at is not None
                self.go(pace, to=at)
            else:
                self._go_after(step.thing, pace)
        elif step.kind == "SIT":
            assert step.thing is not None
            self.sit(step.thing, at, pace)
        elif step.kind == "STAND":
            if self.legs.seat is None:
                raise ValueError("they stand already")
            self._up()
        elif step.kind == "TURN":
            self._up()
            goal = self._where(step, self.legs.count - 1, 0)[0]
            self.legs.turn(self.legs.heading + self._apart(goal))
        elif step.kind == "PICK_UP":
            assert step.thing is not None
            self.pick_up(step.thing, step.values.get("hand", "AUTO"), pace)
        elif step.kind == "PUT_DOWN":
            self.put_down(step.thing, at, pace)

    def _go_after(self, thing: bpy.types.Object, pace: Pace) -> None:
        """Up to a thing or to somebody, where that is by the time they get there."""
        when = self.legs.count - 1
        for tries in range(1, _TRIES + 1):
            goal = self._where(Did("GO", {}, thing), when, when)[0]
            restore = self.keep()
            self._go_to_thing(thing, goal, pace)
            when = self.legs.count - 1
            if tries == _TRIES or math.dist(self._where(Did("GO", {}, thing), when, when)[0, :2], goal[:2]) < 0.25 * self.size:
                return
            restore()

    def _go_to_thing(self, thing: bpy.types.Object, goal: Floats, pace: Pace) -> None:
        """Up to a thing or to somebody, and face them."""
        if thing in self.world.people:
            foot = goal.copy()
            foot[2] = self.legs.place[2] if abs(goal[2] - 1.5 - self.legs.place[2]) < 1.0 else goal[2] - 1.5
            self.go(pace, near=foot, reach=0.95 * self.size, face=goal, what=repr(thing.name))
            return
        copies = self.world.of(thing, self.frame)
        if not copies:
            self.go(pace, to=goal, what=repr(thing.name))
            return
        # The nearest place of it to where the person is, about as high as they are.
        points = np.concatenate([copy.shape.co.astype(np.float64) @ copy.matrix[:3, :3].T + copy.matrix[:3, 3] for copy in copies])
        low, high = points.min(axis=0), points.max(axis=0)
        if drifts(thing):  # they are seen where they are now
            low, high = low + goal - (low + high) / 2.0, high + goal - (low + high) / 2.0
        goal = (low + high) / 2.0
        goal[2] = low[2]
        half = (high - low)[:2] / 2.0
        way = self.legs.place[:2] - goal[:2]
        apart = float(np.linalg.norm(way))
        if apart > 1e-6:
            unit = way / apart
            out = float(np.min(np.where(np.abs(unit) > 1e-9, half / np.maximum(np.abs(unit), 1e-9), np.inf)))
        else:
            out = float(half.max())
        if min(half) < 0.02 and max(high - low) < 0.05:
            out = 0.0
        side = goal.copy()
        side[:2] += (way / max(apart, 1e-6)) * out
        self.go(pace, near=side, reach=0.45 * self.size, face=(low + high) / 2.0, what=repr(thing.name))

    def _apart(self, at: Floats) -> float:
        """How far to turn to face a place."""
        return (_heading(at - self.body) - self.legs.heading + 180.0) % 360.0 - 180.0

    def other_step(self, step: Did, begin: int, *, together: bool) -> int:
        """A step of the arms or the head from the ``begin``th frame on; its last frame."""
        kind = step.kind
        seconds = step.line.seconds if step.line is not None else float(str(step.values.get("seconds", GESTURES.get(kind, 1.0))))
        if kind in ("NOD", "SHAKE"):
            times = int(str(step.values.get("times", 2)))
            end = begin + self.frames(GESTURES[kind] * (0.4 + 0.3 * times))
            self.acts.append(Act(kind, begin, end, times=times))
            return end
        if kind == "BOW":
            end = begin + self.frames(GESTURES[kind])
            self.acts.append(Act(kind, begin, end, amount=float(str(step.values.get("depth", 1.0)))))
            return end
        end = begin + self.frames(seconds)
        if kind == "LOOK":
            if seconds == 0.0:
                self.acts.append(Act(kind, begin, 10 ** 7, self._where(step, begin, begin + self.frames(60.0)), endless=True))
                return begin + (self.frames(0.4) if not together else 0)
            self.acts.append(Act(kind, begin, end, self._where(step, begin, end)))
            return end
        at = None
        if step.thing is not None or step.at is not None:
            at = self._where(step, begin, end)
            if not together and self.legs.seat is None and self.held is None and abs(self._apart(at[0])) > 55.0:
                self.wait_to(begin)
                self.legs.turn(self.legs.heading + self._apart(at[0]) * 0.92)
                began, begin = begin, max(begin, self.legs.count - 1 - self.frames(0.35))
                end = begin + self.frames(seconds)
                self.acts.append(Act("LOOK", began, begin + 1, at[:1]))
                at = self._where(step, begin, end)
        if kind == "SAY":
            self._say(step, begin, end, at)
            return end
        side = self._hand(step.values.get("hand"), None if at is None else at[0])
        self.acts.append(Act(kind, begin, end, at, side))
        return end

    def _say(self, step: Did, begin: int, end: int, at: Floats | None) -> None:
        line = step.line
        assert line is not None
        rows = np.clip(((np.arange(end - begin) + 0.5) / self.fps / EACH).astype(np.int64), 0, max(len(line.loud) - 1, 0))
        loud = np.array(line.loud or [0.5])[rows]
        seed = sum(step.key.encode())
        self.acts.append(Act("TALK", begin, end, None, amount=float(str(step.values.get("gestures", 1.0))), loud=loud, seed=seed))
        if at is not None:
            self.acts.append(Act("SAY", begin, end, at))
        self.said.append((begin, line))

    def listen(self, heard: Sequence[Heard]) -> None:
        """Look at who speaks to them, while they do nothing else with their eyes."""
        for who, first, last in heard:
            begin = max(first - self.start, 0)
            end = last - self.start
            if end > begin:
                at = self._where(Did("LISTEN", {}, who), begin, end)
                self.acts.append(Act("LISTEN", begin, end, at, seed=first))

    def wait_to(self, frame: int) -> None:
        if self.legs.count - 1 < frame:
            self.legs.wait((frame - (self.legs.count - 1)) / self.fps)


def _known(place: Floats | None) -> Floats:
    assert place is not None
    return place


def _heading(way: Floats) -> float:
    return math.degrees(math.atan2(float(way[0]), -float(way[1])))


def _line(a: Floats, b: Floats) -> Floats:
    count = max(2, math.ceil(float(np.linalg.norm((b - a)[:2])) / 0.05) + 1)
    return a + (b - a) * np.linspace(0.0, 1.0, count)[:, None]


def _about(hinge: Floats, angle: float) -> Floats:
    c, s = math.cos(angle), math.sin(angle)
    out = np.eye(4)
    out[:2, :2] = ((c, -s), (s, c))
    out[:3, 3] = hinge - out[:3, :3] @ hinge
    return out


def _lead_of(obj: bpy.types.Object) -> bpy.types.Object:
    """The object that is moved to move a thing: itself, or the Empty all of whose parts are this thing."""
    parent = obj.parent
    while parent is not None and parent.type == 'EMPTY' and len(parent.children) == 1:
        obj, parent = parent, parent.parent
    return obj


def plan(figure: Figure, steps: Sequence[Did], start: int, people: Collection[bpy.types.Object], fps: float,
         waits: Mapping[str, int], heard: Sequence[Heard], until: int, after: float) -> Plan:
    """
    Plan what somebody does. A step that cannot be done is left out; each says what came of it.

    :param people: Everybody in the scene, them too.
    :param waits: The lines of others that some of theirs wait for, by their keys: the frames to begin at.
    :param heard: Who speaks to them, with the first and the last frame.
    :param until: The frame up to which they go on breathing when they are done, but no longer than ``after`` seconds.
    """
    planner = _Planner(figure, World(figure.obj, people), start, fps)
    now = last_begin = 0
    for step in steps:
        begin = last_begin if step.together else now
        ready = waits.get(waited(step))
        if ready is not None:
            begin = max(begin, ready - start)
        could = begin
        step.problem, step.late = "", 0
        restore = planner.keep()
        try:
            if step.lost or (step.thing is None and step.at is None and STEPS[step.kind].target not in ("", "MAY")):
                raise ValueError("what it was for is not there any more" if step.lost else "it needs something to be for")
            if step.kind == "SAY":
                step.line, step.problem = line(figure.obj, step, people)
            if STEPS[step.kind].legs:
                planner.wait_to(begin)
                begin = planner.legs.count - 1
                planner.legs_step(step)
                end = planner.legs.count - 1
            elif step.kind == "WAIT":
                end = begin + planner.frames(float(str(step.values.get("seconds", 1.0))))
            else:
                end = planner.other_step(step, begin, together=step.together)
                if step.kind == "SAY":
                    begin = planner.said[-1][0]
        except (ValueError, NoWay) as wrong:
            restore()
            step.problem, step.line, step.span = str(wrong), None, (start + could, start + could)
            continue
        step.span, step.late = (start + begin, start + end), begin - could
        now = max(now, end) if step.together else end
        last_begin = begin
    planner.listen(heard)
    planner.wait_to(max(now, min(until - start, now + planner.frames(after)), 1))
    part = Part.joined(planner.legs.parts)
    for held in [*planner.carried, *([] if planner.held is None else [planner.held])]:
        planner.carry(part, held)
        planner.grips.append(held.grip)
    for grip in planner.grips:
        if len(grip.middle) < len(part):
            short = len(part) - len(grip.middle)
            grip.middle = np.concatenate((grip.middle, np.repeat(grip.middle[-1:], short, axis=0)))
            grip.turn = np.concatenate((grip.turn, np.repeat(grip.turn[-1:], short)))
        grip.middle, grip.turn = grip.middle[:len(part)], grip.turn[:len(part)]
    acts = _ends(planner.acts, len(part))
    moves, looks = compose(planner.figure, part, acts, planner.grips, fps, _ahead(part, fps))
    solved = planner.figure.solve(moves)
    head = solved.heads[planner.figure.head] + rotate(solved.turns[planner.figure.head], np.array(
        (0.0, -0.05, 0.35 * (planner.figure.height - planner.figure.heads[planner.figure.head][2]))))
    rows = [*range(0, len(part), _TRACK)]
    if rows[-1] != len(part) - 1:
        rows.append(rows[-1] + _TRACK)
    places = [[round(float(v), 4) for v in head[min(row, len(part) - 1)]] for row in rows]
    tracks = [track for tracks in planner.world.tracks.values() for track in tracks]
    return Plan(planner.figure, start, part, solved, looks, acts, tracks, [(begin / fps, one) for begin, one in planner.said],
                start + now, places)


def _ends(acts: list[Act], count: int) -> list[Act]:
    """Looks without an end last until the next one begins."""
    looks = sorted((act for act in acts if act.at is not None and act.kind == "LOOK"), key=lambda act: act.start)
    out: list[Act] = []
    for act in acts:
        if act.endless:
            later = [other.start for other in looks if other.start > act.start]
            end = max(min([count, *later]), act.start + 1)
            at = act.at
            assert at is not None
            if len(at) != 1:
                rows = np.minimum(np.arange(end - act.start), len(at) - 1)
                at = at[rows]
            act = replace(act, end=end, at=at)
        out.append(act)
    # What comes later in the list has the eyes: what was asked for, before whoever speaks to them.
    return sorted(out, key=lambda act: (0 if act.endless else 1 if act.kind == "LISTEN" else 2, act.start))


def _ahead(part: Part, fps: float) -> Floats:
    """Where the eyes go by themselves: a little ahead on the way round a bend."""
    later = np.minimum(np.arange(len(part)) + round(0.45 * fps), len(part) - 1)
    return np.clip(part.heading[later] - part.heading, -45.0, 45.0)
