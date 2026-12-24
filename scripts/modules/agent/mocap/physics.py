# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Physics for body motion: where a character's centre of mass is (de Leva's segment masses), flight
that follows a true ballistic arc, jumps keyed along one, and whether a pose balances over the
feet.

Gravity is the world's -Z. Feet, hands and other contacts are given as ``detect_contacts`` gives
them: bone to inclusive (first, last) frame ranges.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import pairwise
from typing import Any

import bpy
import numpy as np
from mathutils import Matrix, Vector

from .._numbers import finite, shown
from .._result import returns
from ._pose import (
    Frame,
    Keys,
    Solver,
    action_slot,
    armature,
    check_action,
    check_contacts,
    check_ranges,
    frames_of,
    sample,
    xyz,
)
from ._pose import bones as armature_bones
from .character import Characterization, characterize
from .cleanup import detect_contacts

__all__ = (
    "SEGMENT_MASS",
    "airborne_ranges",
    "balance_report",
    "ballistic_fix",
    "center_of_mass",
    "com_track",
    "jump_arc",
)

#: Each segment's share of body mass (de Leva 1996, adjusted Zatsiorsky-Seluyanov values, male;
#: one side's limb segments): the trunk runs from the hip joints to the base of the neck, the
#: head includes the neck. They sum to 1 with both sides' limbs.
SEGMENT_MASS: Mapping[str, float] = {
    "head": 0.0694,
    "trunk": 0.4346,
    "upperarm": 0.0271,
    "forearm": 0.0162,
    "hand": 0.0061,
    "thigh": 0.1416,
    "calf": 0.0433,
    "foot": 0.0137,
}
#: Where each segment's centre of mass lies, as a fraction of the way from its proximal joint to
#: its distal one (de Leva 1996; hand, foot and head at their middle, as rigs' bones for them end
#: at different landmarks). The trunk's is found along the bent spine.
_ALONG: Mapping[str, float] = {
    "head": 0.5,
    "upperarm": 0.5772,
    "forearm": 0.4574,
    "hand": 0.5,
    "thigh": 0.4095,
    "calf": 0.4459,
    "foot": 0.5,
}


@dataclass(frozen=True)
class _Point:
    """A bone's head, or its tail."""

    bone: str
    tail: bool = False


_Joint = tuple[_Point, ...]  # the mean of these points


class _Body:
    """Where a characterised rig's segments' centres of mass are, from its bones' pose matrices."""

    def __init__(self, obj: bpy.types.Object, ch: Characterization) -> None:
        self.length: dict[str, float] = {b.name: b.length for b in armature_bones(obj)}

        def need(slot: str) -> str:
            name = ch.bone(slot)
            if name is None or name not in self.length:
                raise ValueError(f"{obj.name!r} has no {slot} bone (in {ch.armature!r}'s characterisation) to weigh")
            return name

        #: (mass, proximal joint, distal joint, fraction along).
        self.segments: list[tuple[float, _Joint, _Joint, float]] = []
        for side in ("l", "r"):
            upper, fore, hand = need(f"upperarm_{side}"), need(f"forearm_{side}"), need(f"hand_{side}")
            thigh, calf, foot = need(f"thigh_{side}"), need(f"calf_{side}"), need(f"foot_{side}")
            toe = ch.bone(f"toe_{side}")
            ball = _Point(toe) if toe is not None and toe in self.length else _Point(foot, True)
            for part, a, b in (("upperarm", _Point(upper), _Point(fore)), ("forearm", _Point(fore), _Point(hand)),
                               ("hand", _Point(hand), _Point(hand, True)), ("thigh", _Point(thigh), _Point(calf)),
                               ("calf", _Point(calf), _Point(foot)), ("foot", _Point(foot), ball)):
                self.segments.append((SEGMENT_MASS[part], (a,), (b,), _ALONG[part]))
        head = need("head")
        self.segments.append((SEGMENT_MASS["head"], (_Point(head),), (_Point(head, True),), _ALONG["head"]))
        # The trunk: a uniform rod from between the hip joints, up the spine, to the base of the neck.
        neck = ch.chain("neck")
        top = neck[0] if neck and neck[0] in self.length else head
        self.trunk: list[_Joint] = [(_Point(need("thigh_l")), _Point(need("thigh_r"))),
                                    *((_Point(b),) for b in ch.chain("spine") if b in self.length), (_Point(top),)]
        self.names: list[str] = sorted({p.bone for _, a, b, _ in self.segments for p in (*a, *b)}
                                       | {p.bone for joint in self.trunk for p in joint})

    def _at(self, matrices: Mapping[str, Matrix], joint: _Joint) -> Vector:
        total = Vector()
        for point in joint:
            m = matrices[point.bone]
            total += m @ Vector((0.0, self.length[point.bone], 0.0)) if point.tail else m.to_translation()
        return total / len(joint)

    def com(self, frame: Frame) -> Vector:
        """The centre of mass in world space."""
        m = frame.matrices
        total = Vector()
        for mass, a, b, along in self.segments:
            total += self._at(m, a).lerp(self._at(m, b), along) * mass
        points = [self._at(m, joint) for joint in self.trunk]
        pieces = [((p + q) * 0.5, (q - p).length) for p, q in pairwise(points)]
        length = sum(n for _, n in pieces)
        middle = sum((c * n for c, n in pieces), Vector()) / length if length > 1e-9 else \
            sum(points, Vector()) / len(points)
        total += middle * SEGMENT_MASS["trunk"]
        weight = sum(mass for mass, *_ in self.segments) + SEGMENT_MASS["trunk"]
        return frame.world @ (total / weight)


def _characterised(obj: bpy.types.Object, ch: object) -> Characterization:
    if ch is None:
        return characterize(obj)
    if not isinstance(ch, Characterization):
        raise TypeError(f"ch must be a mocap.Characterization, not {type(ch).__name__}")
    return ch


def _active(obj: bpy.types.Object, action: bpy.types.Action | None) -> bpy.types.Action:
    if action is None:
        action = obj.animation_data.action if obj.animation_data is not None else None
        if action is None:
            raise ValueError(f"{obj.name!r} has no action: pass one")
    return check_action(action)


def _fps() -> float:
    render = bpy.context.scene.render
    return render.fps / render.fps_base


def _whole(name: str, value: object) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{name} must be an int, not {type(value).__name__}")
    return value


def _contacts(obj: bpy.types.Object, action: bpy.types.Action, contacts: object
              ) -> dict[str, list[tuple[int, int]]]:
    return detect_contacts(obj, action) if contacts is None else check_contacts(obj, contacts)


# --------------------------------------------------------------------------------------------
# Centre of mass


def center_of_mass(armature_obj: bpy.types.Object, ch: Characterization | None = None, *,
                   frame: int | None = None) -> Vector:
    """
    The armature's centre of mass in world space, as it is posed now (or at ``frame``, with its
    animation as it plays: NLA, drivers and all). Segments are weighted as in ``SEGMENT_MASS``;
    the result does not depend on the body's total mass.

    :param ch: Its characterisation (default ``characterize(armature_obj)``).
    """
    obj = armature(armature_obj, "armature_obj")
    body = _Body(obj, _characterised(obj, ch))
    scene = bpy.context.scene
    saved = (scene.frame_current, scene.frame_subframe)
    if frame is not None:
        scene.frame_set(_whole("frame", frame))
    try:
        bones = obj.pose.bones  # pyright: ignore[reportOptionalMemberAccess] (an armature has a pose)
        posed = Frame({n: bones[n].matrix.copy() for n in body.names}, {}, obj.matrix_world.copy())
    finally:
        if frame is not None:
            scene.frame_set(saved[0], subframe=saved[1])
    return body.com(posed)


def com_track(armature_obj: bpy.types.Object, action: bpy.types.Action | None = None, *,
              frame_range: Sequence[int] | None = None) -> np.ndarray:
    """
    The centre of mass (world space) at each frame of ``action`` (default the active one), as an
    (F, 3) array from the range's first frame.
    """
    obj = armature(armature_obj, "armature_obj")
    action = _active(obj, action)
    start, end = frames_of(action, frame_range)
    body = _Body(obj, characterize(obj))
    frames = sample(obj, action, range(start, end + 1), body.names)
    return np.array([body.com(f)[:] for f in frames], dtype=np.float64).reshape(-1, 3)


def airborne_ranges(armature_obj: bpy.types.Object, action: bpy.types.Action | None = None,
                    contacts: Mapping[str, Sequence[tuple[int, int]]] | None = None, *,
                    frame_range: Sequence[int] | None = None) -> list[tuple[int, int]]:
    """
    The frames (inclusive ranges) of ``action`` when nothing touches the ground: covered by no
    range of ``contacts`` (default ``detect_contacts`` on the feet and toes).
    """
    obj = armature(armature_obj, "armature_obj")
    action = _active(obj, action)
    start, end = frames_of(action, frame_range)
    touching = np.zeros(end - start + 1, dtype=bool)
    for ranges in _contacts(obj, action, contacts).values():
        for first, last in ranges:
            if last >= start and first <= end:
                touching[max(first, start) - start:min(last, end) - start + 1] = True
    out: list[tuple[int, int]] = []
    first: int | None = None
    for k, flag in enumerate([*touching.tolist(), True]):
        if not flag and first is None:
            first = start + k
        elif flag and first is not None:
            out.append((first, start + k - 1))
            first = None
    return out


# --------------------------------------------------------------------------------------------
# Flight


def _arc(c0: Vector, c1: Vector, steps: int, fps: float, gravity: float) -> list[Vector]:
    """The centre of mass each frame from takeoff (``c0``) to landing (``c1``, ``steps`` frames on), thrown and falling."""
    span = steps / fps
    rise = (c1.z - c0.z) / span + 0.5 * gravity * span
    out: list[Vector] = []
    for k in range(steps + 1):
        t = k / fps
        point = c0.lerp(c1, k / steps)
        point.z = c0.z + rise * t - 0.5 * gravity * t * t
        out.append(point)
    return out


def _acceleration(heights: Sequence[float], fps: float) -> float:
    """The vertical acceleration of the parabola fitted to ``heights`` (one a frame)."""
    t = np.arange(len(heights), dtype=np.float64) / fps
    return float(2.0 * np.polyfit(t, np.asarray(heights, dtype=np.float64), 2)[0])


def _fly(obj: bpy.types.Object, action: bpy.types.Action, flights: Sequence[tuple[int, int, float]]
         ) -> list[dict[str, Any]]:
    """
    Move the hips (in every frame strictly between each takeoff and landing) so the centre of mass
    follows the arc through its takeoff and landing positions under each flight's gravity. The
    hips' location keys are rewritten, one a frame, over the action's range; nothing else changes.
    """
    start, end = frames_of(action, None)
    ch = characterize(obj)
    body = _Body(obj, ch)
    hips = _carrier(obj, ch, body)
    solver = Solver(obj)
    frames = sample(obj, action, range(start, end + 1))
    fps = _fps()
    bases = [f.bases[hips].copy() for f in frames]
    report: list[dict[str, Any]] = []
    for takeoff, landing, gravity in flights:
        before = [body.com(frames[f - start]) for f in range(takeoff, landing + 1)]
        targets = _arc(before[0], before[-1], landing - takeoff, fps, gravity)
        after = [before[0]]
        for k in range(1, landing - takeoff):
            frame = frames[takeoff + k - start]
            shift = frame.world.to_3x3().inverted() @ (targets[k] - before[k])  # armature space
            parent = solver.parent[hips]
            above = (frame.matrices[parent] @ solver.relative[hips]) if parent is not None else solver.relative[hips]
            basis = above.inverted() @ Matrix.Translation(xyz(shift)) @ above @ frame.bases[hips]
            bases[takeoff + k - start] = basis
            moved = solver.solve({**frame.bases, hips: basis}, {})[0]
            after.append(body.com(Frame(moved, {}, frame.world)))
        after.append(before[-1])
        report.append({
            "takeoff": takeoff, "landing": landing, "gravity": gravity,
            "error_before": max((c - t).length for c, t in zip(before, targets)),
            "error_after": max((c - t).length for c, t in zip(after, targets)),
            "acceleration_before": _acceleration([c.z for c in before], fps),
            "acceleration_after": _acceleration([c.z for c in after], fps),
        })
    keys = Keys(obj)
    for basis in bases:
        keys.location(hips, basis.to_translation())
    keys.write(action, action_slot(action, obj), start)
    return report


def _carrier(obj: bpy.types.Object, ch: Characterization, body: _Body) -> str:
    """The bone whose move carries the whole body: the hips, or else the lowest bone every segment hangs from."""
    known = armature_bones(obj)
    hips = ch.bone("hips")
    lines = [[name, *(b.name for b in known[name].parent_recursive)] for name in body.names]
    if hips is not None and all(hips in line for line in lines):
        return hips
    shared = set(lines[0]).intersection(*lines[1:])
    if not shared:
        raise ValueError(f"the body bones of {obj.name!r} hang from no one bone, so no bone carries them all: "
                         "parent them under a root bone")
    return max(shared, key=lambda name: len(known[name].parent_recursive))


def _gravity(value: object) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not (finite(value) and value > 0):
        raise ValueError(f"gravity must be a positive number (m/s²), not {shown(value)}")
    return float(value)


@returns("flights", "skipped", nested={"flights": (
    "takeoff", "landing", "gravity", "error_before", "error_after", "acceleration_before", "acceleration_after")})
def ballistic_fix(armature_obj: bpy.types.Object, action: bpy.types.Action | None = None, *,
                  contacts: Mapping[str, Sequence[tuple[int, int]]] | None = None,
                  ranges: Sequence[tuple[int, int]] | None = None, gravity: float = 9.81) -> dict[str, Any]:
    """
    Make every flight in ``action`` ballistic: while nothing touches the ground, the centre of
    mass follows the parabola from where it is at takeoff (the frame before the flight) to where
    it is at landing (the frame after), falling at ``gravity``, moving straight across. The hips
    are moved to put it there; limbs keep their motion.

    :param contacts: For finding the flights (default ``detect_contacts``).
    :param ranges: The flights, airborne frames as inclusive (first, last) (default
        ``airborne_ranges``).
    :return: ``flights``: per flight its ``takeoff`` and ``landing`` frames, the ``gravity`` used,
        ``error_before`` /
        ``error_after`` (the furthest the centre of mass was from the arc, metres) and
        ``acceleration_before`` / ``acceleration_after`` (the vertical acceleration of a parabola
        fitted to it, m/s²); ``skipped``: flights at the action's ends, with no takeoff or landing
        to throw from.
    """
    obj = armature(armature_obj, "armature_obj")
    action = _active(obj, action)
    g = _gravity(gravity)
    start, end = frames_of(action, None)
    found = airborne_ranges(obj, action, contacts) if ranges is None else check_ranges("ranges", ranges)
    flights: list[tuple[int, int, float]] = []
    skipped: list[tuple[int, int]] = []
    for first, last in found:
        if last < start or first > end:
            raise ValueError(f"flight {first}-{last} is outside the action's frames {start}-{end}")
        if first - 1 < start or last + 1 > end:
            skipped.append((first, last))
        else:
            flights.append((first - 1, last + 1, g))
    report = _fly(obj, action, flights) if flights else []
    return {"flights": report, "skipped": skipped}


@returns("gravity", "apex", "apex_frame", "error_before", "error_after")
def jump_arc(armature_obj: bpy.types.Object, action: bpy.types.Action | None, takeoff_frame: int,
             landing_frame: int, *, apex_height: float | None = None, gravity: float = 9.81) -> dict[str, Any]:
    """
    Key a jump: between ``takeoff_frame`` and ``landing_frame`` the hips carry the centre of mass
    along a ballistic arc from where it is at takeoff to where it is at landing. Limbs keep their
    motion (tuck them for the jump separately).

    :param apex_height: How far the arc's top is above the takeoff point, metres. The flight's
        frames are fixed, so a height other than real gravity gives is reached with the gravity it
        takes (a floatier or snappier jump); default the height ``gravity`` gives.
    :return: ``gravity`` (m/s², as given or as the apex needs), ``apex`` (the top's world
        height), ``apex_frame`` (when it is reached), ``error_before`` and ``error_after`` (the
        furthest the centre of mass was from the arc, metres).
    :raises ValueError: For frames outside the action or out of order, or an apex below the
        landing point.
    """
    obj = armature(armature_obj, "armature_obj")
    action = _active(obj, action)
    takeoff, landing = _whole("takeoff_frame", takeoff_frame), _whole("landing_frame", landing_frame)
    start, end = frames_of(action, None)
    if not start <= takeoff < landing <= end:
        raise ValueError(f"the jump must take off before it lands, within the action's frames {start}-{end}, "
                         f"not {takeoff} to {landing}")
    fps = _fps()
    span = (landing - takeoff) / fps
    track = com_track(obj, action, frame_range=(takeoff, landing))
    z0, z1 = float(track[0, 2]), float(track[-1, 2])
    drop = z1 - z0
    if apex_height is None:
        g = _gravity(gravity)
    else:
        if not isinstance(apex_height, (int, float)) or isinstance(apex_height, bool) or not finite(apex_height):  # pyright: ignore[reportUnnecessaryIsInstance] (MCP callers send any JSON type)
            raise ValueError(f"apex_height must be a number, not {shown(apex_height)}")
        h = float(apex_height)
        if h <= max(0.0, drop):
            raise ValueError(f"apex_height {h:g} m must be above both the takeoff and the landing point "
                             f"(landing is {drop:+.3f} m from takeoff)")
        # The gravity whose parabola through both ends tops out h above takeoff.
        g = 2.0 * ((2.0 * h - drop) + 2.0 * math.sqrt(h * (h - drop))) / (span * span)
    flight = _fly(obj, action, [(takeoff, landing, g)])[0]
    rise = drop / span + 0.5 * g * span
    top = min(max(rise / g, 0.0), span)
    return {"gravity": g, "apex": z0 + rise * top - 0.5 * g * top * top, "apex_frame": takeoff + top * fps,
            "error_before": flight["error_before"], "error_after": flight["error_after"]}


# --------------------------------------------------------------------------------------------
# Balance


def _hull(points: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """The convex hull, counter-clockwise (monotone chain)."""
    pts = sorted(set(points))
    if len(pts) <= 2:
        return pts

    def turn(o: tuple[float, float], a: tuple[float, float], b: tuple[float, float]) -> float:
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower: list[tuple[float, float]] = []
    for p in pts:
        while len(lower) >= 2 and turn(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    upper: list[tuple[float, float]] = []
    for p in reversed(pts):
        while len(upper) >= 2 and turn(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return lower[:-1] + upper[:-1]


def _margin(hull: list[tuple[float, float]], x: float, y: float) -> float:
    """How far (x, y) is inside the hull (negative: outside), to its nearest edge."""

    def to_segment(a: tuple[float, float], b: tuple[float, float]) -> float:
        dx, dy = b[0] - a[0], b[1] - a[1]
        size = dx * dx + dy * dy
        t = 0.0 if size < 1e-18 else min(max(((x - a[0]) * dx + (y - a[1]) * dy) / size, 0.0), 1.0)
        return math.hypot(x - (a[0] + t * dx), y - (a[1] + t * dy))

    edges = list(zip(hull, hull[1:] + hull[:1])) if len(hull) > 1 else [(hull[0], hull[0])]
    distance = min(to_segment(a, b) for a, b in edges)
    inside = len(hull) >= 3 and all((b[0] - a[0]) * (y - a[1]) - (b[1] - a[1]) * (x - a[0]) >= 0 for a, b in edges)
    return distance if inside else -distance


def _footprint(frame: Frame, length: Mapping[str, float], foot: str, toe: str | None) -> list[tuple[float, float]]:
    """A planted foot's sole on the ground: from a little behind the ankle to the toe tip, 40% as wide as long."""
    m = frame.matrices
    ankle = frame.world @ m[foot].to_translation()
    tip_bone = toe if toe is not None and toe in m else foot
    tip = frame.world @ (m[tip_bone] @ Vector((0.0, length[tip_bone], 0.0)))
    along = Vector((tip.x - ankle.x, tip.y - ankle.y))
    size = along.length
    if size < 1e-6:
        return [(ankle.x, ankle.y)]
    along /= size
    side = Vector((-along.y, along.x)) * (0.2 * size)
    heel = Vector((ankle.x, ankle.y)) - along * (0.25 * size)
    toe_point = Vector((tip.x, tip.y))
    return [(p.x, p.y) for p in (heel + side, heel - side, toe_point + side, toe_point - side)]


@returns("margins", "unbalanced", "worst_frame", "worst_margin", "balanced_fraction")
def balance_report(armature_obj: bpy.types.Object, action: bpy.types.Action | None = None,
                   contacts: Mapping[str, Sequence[tuple[int, int]]] | None = None, *,
                   frame_range: Sequence[int] | None = None) -> dict[str, Any]:
    """
    Static balance, frame by frame: is the centre of mass over the support polygon, the convex
    hull of what touches the ground (each planted foot's sole; any other planted bone, such as a
    hand, by its ends)? Meaningful for standing, idles, poses and slow moves; walking and running
    leave it by design.

    :param contacts: What touches the ground when (default ``detect_contacts``); a toe's contact
        plants its foot.
    :return: ``margins``: per frame from the range's first, metres from the centre of mass's
        ground point to the polygon's edge (positive inside, negative outside; None with nothing
        planted); ``unbalanced``: inclusive frame ranges outside; ``worst_frame`` and
        ``worst_margin``; ``balanced_fraction`` of the frames with something planted.
    """
    obj = armature(armature_obj, "armature_obj")
    action = _active(obj, action)
    start, end = frames_of(action, frame_range)
    ch = characterize(obj)
    body = _Body(obj, ch)
    planted = _contacts(obj, action, contacts)
    feet = {bone: side for side in ("l", "r") for part in ("foot", "toe") if (bone := ch.bone(f"{part}_{side}"))}
    frames = sample(obj, action, range(start, end + 1))
    margins: list[float | None] = []
    for k, frame in enumerate(frames):
        f = start + k
        down = {bone for bone, ranges in planted.items() if any(a <= f <= b for a, b in ranges)}
        points: list[tuple[float, float]] = []
        for side in sorted({feet[b] for b in down if b in feet}):
            foot = ch.bone(f"foot_{side}")
            assert foot is not None  # a required slot
            points += _footprint(frame, body.length, foot, ch.bone(f"toe_{side}"))
        for bone in sorted(b for b in down if b not in feet):
            m = frame.matrices[bone]
            for p in (m.to_translation(), m @ Vector((0.0, body.length[bone], 0.0))):
                w = frame.world @ p
                points.append((w.x, w.y))
        if not points:
            margins.append(None)
            continue
        com = body.com(frame)
        margins.append(_margin(_hull(points), com.x, com.y))
    unbalanced: list[tuple[int, int]] = []
    for k, margin in enumerate(margins):
        if margin is not None and margin < 0.0:
            f = start + k
            if unbalanced and unbalanced[-1][1] == f - 1:
                unbalanced[-1] = (unbalanced[-1][0], f)
            else:
                unbalanced.append((f, f))
    known = [(start + k, m) for k, m in enumerate(margins) if m is not None]
    worst = min(known, key=lambda item: item[1]) if known else (None, None)
    return {
        "margins": margins,
        "unbalanced": unbalanced,
        "worst_frame": worst[0],
        "worst_margin": worst[1],
        "balanced_fraction": (sum(1 for _, m in known if m >= 0.0) / len(known)) if known else None,
    }
