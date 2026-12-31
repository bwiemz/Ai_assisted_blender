# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
A person's skeleton in metres, looking along -Y from the origin, and all frames of a movement put on it at once.

A movement (``Moves``) says for each frame where on the ground the person is and which way they face, how the
body is held, where the feet are, and how the arms and fingers are. ``Figure.solve`` works out the turn of
every bone from that, and ``Figure.write`` keys them.
"""

from __future__ import annotations

__all__ = (
    "FINGERS",
    "Arm",
    "Figure",
    "Leg",
    "Moves",
    "Reach",
    "Solved",
)

import math
from collections.abc import Collection
from dataclasses import dataclass, field

import bpy
import numpy as np
import numpy.typing as npt
from mathutils import Matrix, Quaternion, Vector

from ..mocap import _pose, character
from ..mocap._pose import xyz
from ._own import curve
from ._turns import (
    FORWARD,
    LEFT,
    UP,
    about,
    aim,
    between,
    blend,
    cross,
    from_matrix,
    leaned,
    rolled,
    rotate,
    then,
    undone,
    unit,
    yawed,
)

Floats = npt.NDArray[np.float64]

#: The fingers, the thumb first.
FINGERS = character.FINGERS
_NONE = np.array((1.0, 0.0, 0.0, 0.0))
_STRAIGHT = 0.996  # the most a leg or an arm is stretched, as a share of its length
_CURL = {1: 62.0, 2: 85.0, 3: 55.0}  # how far each joint of a finger bends in a fist, degrees
_THUMB = {1: 18.0, 2: 32.0, 3: 45.0}


@dataclass
class Leg:
    """A leg at rest, in metres."""

    thigh: str
    calf: str
    foot: str
    toe: str | None
    hip: Floats
    knee: Floats
    ankle: Floats
    under: Floats  # on the ground under the ankle
    heel: Floats  # where the heel ends, on the ground
    ball: Floats  # where the foot bends
    upper: float
    lower: float

    @property
    def length(self) -> float:
        return self.upper + self.lower


@dataclass
class Arm:
    """An arm at rest, in metres."""

    clavicle: str | None
    upper: str
    fore: str
    hand: str
    shoulder: Floats
    elbow: Floats
    wrist: Floats
    knuckles: Floats  # the middle of the hand's end
    upper_length: float
    fore_length: float
    #: The way the elbow's hinge points, and the way the palm faces.
    hinge: Floats
    palm: Floats
    #: For each finger its bones, and for each of them its joint (1 to 3) and the hinge it curls about.
    fingers: dict[str, list[tuple[str, int, Floats]]]

    @property
    def length(self) -> float:
        return self.upper_length + self.fore_length


@dataclass
class Reach:
    """A hand held at a place."""

    wrist: Floats  # frames x 3, in the world
    turn: Floats  # frames x 4: the hand bone's turn from its rest, in the world
    share: Floats  # frames: how much this counts
    out: Floats | None = None  # frames x 3: the way the elbow points; by itself down and outward


@dataclass
class Moves:
    """A movement: arrays with a row for each frame. Turns of the body are from how the person faces."""

    #: Where the person is on the ground, and which way they face (degrees, 0 looks along -Y).
    ground: Floats
    heading: Floats
    #: How far the hips are from where they are at rest over ``ground``: left, back, up.
    hips: Floats
    pelvis: Floats
    chest: Floats
    head: Floats
    #: For each foot where its ankle is in the world, how the foot is turned (heading), how far its toes point
    #: up and how far they bend more, in degrees.
    ankles: dict[str, Floats]
    foot_heading: dict[str, Floats]
    foot_pitch: dict[str, Floats]
    toe_bend: dict[str, Floats]
    #: Turns from rest of the upper arm, the forearm and the hand, from how the chest is turned.
    arms: dict[str, tuple[Floats, Floats, Floats]]
    #: How far each finger is curled, 0 to 1: frames x 5, the thumb first; and how far they are spread.
    curls: dict[str, Floats]
    spreads: dict[str, Floats]
    reaches: dict[str, Reach] = field(default_factory=dict[str, Reach])
    #: How far the shoulders are up, in degrees.
    shrugs: dict[str, Floats] = field(default_factory=dict[str, Floats])

    def __len__(self) -> int:
        return len(self.ground)


@dataclass
class Solved:
    """Where the bones are, in the world: heads and turns, a row for each frame."""

    heads: dict[str, Floats]
    turns: dict[str, Floats]


def _array(vector: Vector) -> Floats:
    return np.array((vector.x, vector.y, vector.z), dtype=np.float64)


class Figure:
    """An armature with a human shape. ``character.characterize`` finds its parts."""

    def __init__(self, obj: bpy.types.Object) -> None:
        self.obj: bpy.types.Object = obj
        ch = character.characterize(obj)  # ValueError naming the bones it cannot find
        self.ch: character.Characterization = ch
        bones = _pose.bones(obj)
        frame = character.canonical_frame(obj, ch)
        left, forward, up = character.axes(frame)
        world = obj.matrix_world
        size = xyz(world.to_scale())
        if min(size) <= 0.0 or max(size) > 1.03 * min(size):
            raise ValueError(f"{obj.name!r} is scaled unevenly or mirrored: apply its scale first")
        #: Metres in the world for a unit of the armature.
        self.scale: float = float(sum(size) / 3.0)
        standing = (world.to_quaternion() @ up).normalized()
        if standing.z < 0.996:
            raise ValueError(f"{obj.name!r} does not stand upright: turn it so that its head is up")
        # From the armature into how the person stands here: left +X, back +Y, up +Z, in metres.
        basis = np.array((_array(left), -_array(forward), _array(up)))
        self.hips: str = self._need("hips", bones)
        self.head: str = self._need("head", bones)
        names = [b.name for b in bones]
        self.order: list[str] = [b.name for b in sorted(bones, key=lambda b: (len(b.parent_recursive), b.name))]
        self.parent: dict[str, str | None] = {b.name: b.parent.name if b.parent else None for b in bones}
        soles: list[float] = []
        for side in "lr":
            for slot in (f"foot_{side}", f"toe_{side}"):
                name = ch.bone(slot)
                if name is not None and name in bones:
                    soles += [float(bones[name].head_local.dot(up)), float(bones[name].tail_local.dot(up))]
        middle = bones[self.hips].head_local
        origin = basis @ _array(middle)
        # The soles are the skin's or the shoes', or as low as the bones of the feet when those have none.
        skin = _skin(obj, basis)
        origin[2] = min(soles)
        tall = float(basis[2] @ _array(bones[self.head].head_local)) - min(soles)
        if len(skin) and abs(float(skin[:, 2].min()) - min(soles)) <= 0.08 * tall:
            origin[2] = float(skin[:, 2].min())
        self._origin: Floats = origin
        self._basis: Floats = basis
        heads = (np.array([_array(bones[name].head_local) for name in names]) @ basis.T - origin) * self.scale
        tails = (np.array([_array(bones[name].tail_local) for name in names]) @ basis.T - origin) * self.scale
        turns = from_matrix(basis @ np.array([bones[name].matrix_local.to_3x3() for name in names], dtype=np.float64))
        #: Where the bones begin and end at rest, and how they are turned.
        self.heads: dict[str, Floats] = dict(zip(names, heads, strict=True))
        self.tails: dict[str, Floats] = dict(zip(names, tails, strict=True))
        self.turns: dict[str, Floats] = dict(zip(names, turns, strict=True))
        ancestors = list(bones[self.hips].parent_recursive)
        self.root: str | None = ancestors[-1].name if ancestors else None
        self.spine: list[str] = [b for b in ch.chain("spine") if b in bones]
        self.neck: list[str] = [b for b in ch.chain("neck") if b in bones]
        self.skin: Floats = (skin - origin) * self.scale
        self.legs: dict[str, Leg] = {side: self._leg(side, bones) for side in "lr"}
        self.arms: dict[str, Arm] = {side: self._arm(side) for side in "lr"}
        self.leg_length: float = sum(leg.length for leg in self.legs.values()) / 2.0
        self.height: float = float(max(tails[:, 2].max(), heads[:, 2].max()))
        #: Where the person stands and which way they face, in the world, by the object alone.
        spot = world @ Vector((np.linalg.inv(basis) @ origin).tolist())
        self.place: Floats = _array(spot)
        ahead = world.to_quaternion() @ forward
        self.heading: float = math.degrees(math.atan2(ahead.x, -ahead.y))
        self._world_turn: Floats = from_matrix(np.array(world.to_quaternion().to_matrix(), dtype=np.float64) @ basis.T)
        self._world: Matrix = world.copy()
        self._modes: dict[str, str] = {b.name: b.rotation_mode for b in _pose.pose(obj).bones}

    def _need(self, slot: str, bones: bpy.types.ArmatureBones) -> str:
        name = self.ch.bone(slot)
        if name is None or name not in bones:
            raise ValueError(f"{self.obj.name!r} has no {slot} bone")
        return name

    def _leg(self, side: str, bones: bpy.types.ArmatureBones) -> Leg:
        thigh, calf, foot = (self._need(f"{part}_{side}", bones) for part in ("thigh", "calf", "foot"))
        toe = self.ch.bone(f"toe_{side}")
        toe = toe if toe is not None and toe in bones else None
        hip, knee, ankle = (self.heads[name] for name in (thigh, calf, foot))
        ball = self.heads[toe] if toe is not None else self.tails[foot]
        under = np.array((ankle[0], ankle[1], 0.0))
        heel = under + np.array((0.0, 0.25 * (ankle[1] - ball[1]), 0.0))
        near = self.skin[(self.skin[:, 2] < 0.3 * ankle[2]) & (np.linalg.norm(self.skin[:, :2] - ankle[:2], axis=1) < 1.5 * ankle[2])]
        if len(near):
            heel[1] = float(near[:, 1].max()) - 0.1 * ankle[2]
        return Leg(thigh, calf, foot, toe, hip, knee, ankle, under, heel, ball,
                   float(np.linalg.norm(knee - hip)), float(np.linalg.norm(ankle - knee)))

    def _arm(self, side: str) -> Arm:
        bones = _pose.bones(self.obj)
        upper, fore, hand = (self._need(f"{part}_{side}", bones) for part in ("upperarm", "forearm", "hand"))
        shoulder, elbow, wrist = (self.heads[name] for name in (upper, fore, hand))
        out = LEFT if side == "l" else -LEFT
        fingers: dict[str, list[tuple[str, int, Floats]]] = {}
        firsts: dict[str, Floats] = {}
        for finger in FINGERS:
            chain = [(joint, self.ch.bone(f"{finger}_{side}_{joint}")) for joint in (1, 2, 3)]
            named = [(joint, name) for joint, name in chain if name is not None and name in bones]
            if named:
                firsts[finger] = self.heads[named[0][1]]
                fingers[finger] = [(name, joint, np.zeros(3)) for joint, name in named]
        across = [firsts[finger] for finger in FINGERS[1:] if finger in firsts]
        knuckles = np.mean(across, axis=0) if across else self.tails[hand]
        along = unit(knuckles - wrist, unit(wrist - elbow))
        # The palm: square to the hand and to the row of knuckles; it looks where the arm would hang against the thigh.
        limb = unit(wrist - shoulder)
        hang = between(limb, -UP)
        hinge = rotate(undone(hang), LEFT)
        if len(across) >= 2:
            row = across[0] - across[-1]  # from the little finger to the index
            palm = unit(cross(along, row)) * (1.0 if side == "l" else -1.0)
        else:
            palm = rotate(undone(hang), -out)
        for finger, chain in fingers.items():
            tip = self.tails[chain[-1][0]]
            way = unit(tip - firsts[finger], along)
            axis = unit(cross(way, palm), hinge)
            if finger == "thumb":  # it closes across the palm
                middle = knuckles + 0.02 * self.scale_of_hand(wrist, knuckles) * palm
                axis = unit(cross(way, unit(middle - firsts[finger])), axis)
            fingers[finger] = [(name, joint, axis) for name, joint, _none in chain]
        clavicle = self.ch.bone(f"clavicle_{side}")
        return Arm(clavicle if clavicle is not None and clavicle in bones else None, upper, fore, hand, shoulder, elbow, wrist,
                   knuckles, float(np.linalg.norm(elbow - shoulder)), float(np.linalg.norm(wrist - elbow)), hinge, palm,
                   fingers)

    @staticmethod
    def scale_of_hand(wrist: Floats, knuckles: Floats) -> float:
        """How long the back of the hand is, in tenths of a metre."""
        return float(np.linalg.norm(knuckles - wrist)) / 0.1

    # Standing -----------------------------------------------------------------------------------

    def stand(self, frames: int, place: Floats | None = None, heading: float | None = None) -> Moves:
        """The person standing still at ``place``, their arms hanging."""
        at = np.tile(self.place if place is None else place, (frames, 1))
        facing = np.full(frames, self.heading if heading is None else heading)
        still = np.tile(_NONE, (frames, 1))
        turn = yawed(facing)
        moves = Moves(at, facing, np.zeros((frames, 3)), still, still.copy(), still.copy(),
                      {side: at + rotate(turn, leg.ankle) for side, leg in self.legs.items()},
                      {side: facing.copy() for side in "lr"}, {side: np.zeros(frames) for side in "lr"},
                      {side: np.zeros(frames) for side in "lr"}, {}, {}, {})
        for side in "lr":
            moves.arms[side] = self.arm(side, np.tile(self.hanging(side), (frames, 1)), np.full(frames, 14.0))
            moves.curls[side] = np.tile(np.array((0.15, 0.2, 0.25, 0.3, 0.32)), (frames, 1))
            moves.spreads[side] = np.zeros(frames)
            moves.shrugs[side] = np.zeros(frames)
        return moves

    @staticmethod
    def hanging(side: str, out: float = 9.0, ahead: float = 2.0) -> Floats:
        """The way an arm hangs: so many degrees off the body and forward."""
        a, b = math.radians(out), math.radians(ahead)
        return np.array((math.sin(a) * (1.0 if side == "l" else -1.0), -math.sin(b), -math.cos(a) * math.cos(b)))

    def arm(self, side: str, upper: Floats, bend: Floats | float, *, hinge: Floats | None = None,
            fore: Floats | None = None, palm: Floats | None = None, hand: Floats | None = None
            ) -> tuple[Floats, Floats, Floats]:
        """
        The turns of an arm's three bones: the upper arm along ``upper``, and either the elbow bent ``bend`` degrees
        about ``hinge`` (by itself so that the forearm comes forward) or the forearm along ``fore``.

        :param palm: The way the palm looks; by itself as the forearm turns it.
        :param hand: The way the hand points; by itself on along the forearm.
        """
        arm = self.arms[side]
        upper = unit(upper)
        rest_upper, rest_fore = unit(arm.elbow - arm.shoulder), unit(arm.wrist - arm.elbow)
        axis = rotate(between(unit(arm.wrist - arm.shoulder), upper), arm.hinge) if hinge is None else hinge
        if fore is not None:
            fore = unit(fore)
            bent = cross(fore, upper)
            # Nearly straight, an elbow has no plane of its own: then the usual one.
            share = np.clip(np.linalg.norm(bent, axis=-1, keepdims=True) / 0.25, 0.0, 1.0)
            axis = unit(share * unit(bent, axis) + (1.0 - share) * axis, axis)
        axis = unit(axis - np.sum(axis * upper, axis=-1, keepdims=True) * upper, axis)
        first = aim(rest_upper, arm.hinge, upper, axis)
        if fore is None:
            fore = rotate(about(axis, -np.asarray(bend, dtype=np.float64)), upper)
        second = aim(rest_fore, arm.hinge, fore, axis)
        along = unit(arm.knuckles - arm.wrist, rest_fore)
        if palm is None and hand is None:
            return first, second, second.copy()
        to = rotate(second, along) if hand is None else unit(hand)
        looks = rotate(second, arm.palm) if palm is None else unit(palm)
        third = aim(along, arm.palm, to, looks)
        # The forearm turns half of the way with the hand, as its two bones do.
        apart = then(undone(second), third)
        twist = 2.0 * np.degrees(np.arctan2(np.sum(apart[..., 1:] * rest_fore, axis=-1), apart[..., 0]))
        twist = (twist + 180.0) % 360.0 - 180.0
        second = then(second, about(rest_fore, 0.5 * np.clip(twist, -150.0, 150.0)))
        return first, second, third

    # Solving ------------------------------------------------------------------------------------

    def solve(self, moves: Moves) -> Solved:
        """The bones for each frame."""
        count = len(moves)
        facing = yawed(moves.heading)
        pelvis, chest, head = (then(facing, turn) for turn in (moves.pelvis, moves.chest, moves.head))
        out = Solved({}, {})
        given: dict[str, Floats] = {self.hips: pelvis, self.head: head}
        for k, bone in enumerate(self.spine):
            given[bone] = blend(pelvis, chest, (k + 1) / len(self.spine))
        for k, bone in enumerate(self.neck):
            given[bone] = blend(chest, head, (k + 0.6) / (len(self.neck) + 0.4))
        if self.root is not None:
            given[self.root] = facing
        centre = moves.ground + rotate(facing, self.heads[self.hips] + moves.hips)
        arm_of = {arm.clavicle: side for side, arm in self.arms.items() if arm.clavicle is not None}
        limb_of = {arm.upper: side for side, arm in self.arms.items()}
        leg_of = {leg.thigh: side for side, leg in self.legs.items()}
        curled = {name: turn for side in "lr" for name, turn in self._fingers(moves, side).items()}
        for bone in self.order:
            above = self.parent[bone]
            rest = self.heads[bone]
            if bone == self.root:
                place = moves.ground + rotate(facing, rest)
            elif bone == self.hips:
                place = centre
            elif above is None:
                place = moves.ground + rotate(facing, rest)
            else:
                place = out.heads[above] + rotate(out.turns[above], rest - self.heads[above])
            out.heads[bone] = place
            inherited = facing if above is None else out.turns[above]
            if bone in leg_of:
                given.update(self._bent_leg(moves, leg_of[bone], place, pelvis))
            elif bone in arm_of:
                given[bone] = then(inherited, self._shrugged(moves, arm_of[bone]))
            elif bone in limb_of:
                given.update(self._bent_arm(moves, limb_of[bone], place, chest))
            if bone in curled:
                turn = then(inherited, curled[bone])
            else:
                turn = given.get(bone, inherited)
            out.turns[bone] = np.broadcast_to(turn, (count, 4))
        return out

    def _shrugged(self, moves: Moves, side: str) -> Floats:
        """How a raised arm takes its shoulder along."""
        up = rotate(moves.arms[side][0], unit(self.arms[side].elbow - self.arms[side].shoulder))[..., 2]
        angle = 0.28 * np.clip(np.degrees(np.arcsin(np.clip(up, -1.0, 1.0))) + 25.0, 0.0, None)
        angle = angle + moves.shrugs.get(side, np.zeros(len(moves)))
        return rolled(-angle if side == "l" else angle)

    def _bent_leg(self, moves: Moves, side: str, hip: Floats, pelvis: Floats) -> dict[str, Floats]:
        leg = self.legs[side]
        toward = yawed(moves.foot_heading[side])
        ahead = unit(rotate(pelvis, FORWARD) + rotate(toward, FORWARD), rotate(pelvis, FORWARD))
        knee, ankle = _two_bones(hip, moves.ankles[side], leg.upper, leg.lower, ahead)
        rest_hinge = LEFT
        shin = unit(ankle - knee)
        thigh = unit(knee - hip)
        hinge = cross(thigh, shin)  # the knee bends back
        plain = rotate(pelvis, LEFT)
        share = np.clip(np.linalg.norm(hinge, axis=-1, keepdims=True) / 0.1, 0.0, 1.0)
        hinge = unit(share * unit(hinge, plain) + (1.0 - share) * plain, plain)
        out = {leg.thigh: aim(unit(leg.knee - leg.hip), rest_hinge, thigh, hinge),
               leg.calf: aim(unit(leg.ankle - leg.knee), rest_hinge, shin, hinge),
               leg.foot: then(toward, leaned(-moves.foot_pitch[side]))}
        if leg.toe is not None:
            out[leg.toe] = then(toward, leaned(-(moves.foot_pitch[side] + moves.toe_bend[side])))
        return out

    def _bent_arm(self, moves: Moves, side: str, shoulder: Floats, chest: Floats) -> dict[str, Floats]:
        arm = self.arms[side]
        upper, fore, hand = (then(chest, turn) for turn in moves.arms[side])
        reach = moves.reaches.get(side)
        if reach is not None:
            sign = 1.0 if side == "l" else -1.0
            pole = rotate(chest, unit(np.array((0.75 * sign, 0.35, -1.0)))) if reach.out is None else reach.out
            elbow, wrist = _two_bones(shoulder, reach.wrist, arm.upper_length, arm.fore_length, pole)
            along, on = unit(elbow - shoulder), unit(wrist - elbow)
            axis = unit(cross(on, along), rotate(upper, arm.hinge))
            first = aim(unit(arm.elbow - arm.shoulder), arm.hinge, along, axis)
            rest = unit(arm.wrist - arm.elbow)
            second = aim(rest, arm.hinge, on, axis)
            apart = then(undone(second), reach.turn)
            twist = 2.0 * np.degrees(np.arctan2(np.sum(apart[..., 1:] * rest, axis=-1), apart[..., 0]))
            twist = (twist + 180.0) % 360.0 - 180.0
            second = then(second, about(rest, 0.5 * np.clip(twist, -150.0, 150.0)))
            upper, fore = blend(upper, first, reach.share), blend(fore, second, reach.share)
            hand = blend(hand, reach.turn, reach.share)
        return {arm.upper: upper, arm.fore: fore, arm.hand: hand}

    def _fingers(self, moves: Moves, side: str) -> dict[str, Floats]:
        """Turns from rest of the finger bones, each from the one before it."""
        out: dict[str, Floats] = {}
        arm = self.arms[side]
        for place, finger in enumerate(FINGERS):
            for name, joint, axis in arm.fingers.get(finger, ()):
                most = (_THUMB if finger == "thumb" else _CURL)[joint]
                turn = about(axis, most * moves.curls[side][:, place])
                if joint == 1 and finger != "thumb":
                    apart = (2.5 - place) * 6.0 * moves.spreads[side] * (1.0 if side == "l" else -1.0)
                    turn = then(turn, about(arm.palm, apart))
                out[name] = turn
        return out

    # Keys ---------------------------------------------------------------------------------------

    def write(self, solved: Solved, action: bpy.types.Action, slot: bpy.types.ActionSlot, start: int,
              eyes: Collection[str] = (), looks: Floats | None = None) -> None:
        """
        Key the bones into ``action``, a frame for each row from ``start``. What does not move gets one key.

        :param eyes: Bones that turn as ``looks`` says, from how the head is turned.
        """
        bag = _pose.channelbag(action, slot, create=True)
        count = len(next(iter(solved.heads.values())))
        frames = np.arange(start, start + count, dtype=np.float64)
        carriers = {name for name in (self.root, self.hips) if name is not None}
        limbs = {name for leg in self.legs.values() for name in (leg.thigh, leg.calf, leg.foot, leg.toe)}
        limbs |= {name for arm in self.arms.values() for name in (arm.upper, arm.fore, arm.hand)}
        for bone in self.order:
            above = self.parent[bone]
            # The armature's space from the world: its turn undone.
            outer = self._world_turn if above is None else solved.turns[above]
            rest_turn = self.turns[bone]
            if looks is not None and bone in eyes:
                self._turn_keys(bag, bone, frames, then(undone(rest_turn), then(looks, rest_turn)))
                continue
            # A bone's matrix is the parent's, the way it rests on that, then its own turn.
            local = then(undone(rest_turn), then(undone(outer), then(solved.turns[bone], rest_turn)))
            still = float(np.abs(np.abs(local @ local[0]) - 1.0).max()) < 1e-9
            if still and abs(abs(float(local[0][0])) - 1.0) < 1e-9 and bone not in carriers | limbs:
                continue  # it stays as it rests
            flips = np.sign(np.sum(local[1:] * local[:-1], axis=1))
            local = local * np.concatenate(([1.0], np.cumprod(np.where(flips == 0.0, 1.0, flips))))[:, None]
            self._turn_keys(bag, bone, frames, local[:1] if still else local)
            if bone in carriers:
                place = self._moved(solved, bone, outer)
                same = float(np.abs(place - place[0]).max()) < 1e-7
                for axis in range(3):
                    curve(bag, _pose.bone_path(bone, "location"), axis, bone, frames, place[:1, axis] if same else place[:, axis])
        # The controls that hold a bone let go of it, turned or not.
        _pose.free(bag, self.obj, [bone for bone in self.order if bone in self._parts()], float(start))

    def _parts(self) -> set[str]:
        return {bone for chain in self.ch.slots.values() for bone in chain}

    def _moved(self, solved: Solved, bone: str, outer: Floats) -> Floats:
        """How far a bone is from where it rests on its parent, along its own axes, in the armature's units."""
        above = self.parent[bone]
        if above is None:
            inverse = np.array(self._world.inverted(), dtype=np.float64)
            local = solved.heads[bone] @ inverse[:3, :3].T + inverse[:3, 3]
            rest = _array(_pose.bones(self.obj)[bone].head_local)
            matrix = np.array(_pose.bones(self.obj)[bone].matrix_local.to_3x3(), dtype=np.float64)
            return (local - rest) @ matrix
        apart = rotate(undone(outer), solved.heads[bone] - solved.heads[above]) - (self.heads[bone] - self.heads[above])
        return rotate(undone(self.turns[bone]), apart) / self.scale

    def _turn_keys(self, bag: object, bone: str, frames: Floats, turns: Floats) -> None:
        mode = self._modes[bone]
        if mode == 'QUATERNION':
            path, values = _pose.bone_path(bone, "rotation_quaternion"), turns
        else:
            holder = _pose.Keys(self.obj)
            for row in turns.tolist():
                holder.rotation(bone, Quaternion(row))
            prop = next(prop for _name, prop, _axis in holder.values)
            path = _pose.bone_path(bone, prop)
            values = np.array([holder.values[bone, prop, axis] for axis in range(len(holder.values))]).T
        for axis in range(values.shape[1]):
            curve(bag, path, axis, bone, frames, values[:, axis])


def _skin(obj: bpy.types.Object, basis: Floats) -> Floats:
    """The corners of all that hangs on the armature, along ``basis`` in its space."""
    out: list[Floats] = [np.zeros((0, 3))]
    into = obj.matrix_world.inverted()
    for skin in bpy.context.scene.objects:
        if not isinstance(skin.data, bpy.types.Mesh) or not any(
                modifier.type == 'ARMATURE' and getattr(modifier, "object", None) == obj for modifier in skin.modifiers):
            continue
        points = np.empty(len(skin.data.vertices) * 3, dtype=np.float32)
        skin.data.vertices.foreach_get("co", points)
        matrix = np.array(into @ skin.matrix_world, dtype=np.float64)
        out.append((points.reshape(-1, 3) @ matrix[:3, :3].T + matrix[:3, 3]) @ basis.T)
    return np.concatenate(out)


def _two_bones(start: Floats, goal: Floats, upper: float, lower: float, pole: Floats) -> tuple[Floats, Floats]:
    """Where the middle joint and the end of a limb are that reaches from ``start`` for ``goal``, its middle joint
    toward ``pole``."""
    reach = goal - start
    far = np.linalg.norm(reach, axis=-1, keepdims=True)
    axis = reach / np.maximum(far, 1e-9)
    far = np.clip(far, abs(upper - lower) + 0.02 * (upper + lower), _STRAIGHT * (upper + lower))
    side = unit(pole - np.sum(pole * axis, axis=-1, keepdims=True) * axis, FORWARD)
    cosine = np.clip((upper * upper + far * far - lower * lower) / (2.0 * upper * far), -1.0, 1.0)
    joint = start + axis * upper * cosine + side * upper * np.sqrt(1.0 - cosine * cosine)
    return joint, start + axis * far
