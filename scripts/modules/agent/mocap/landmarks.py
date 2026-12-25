# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownVariableType=false

"""
A person's movement from the 33 points a pose tracker finds on them in each frame of a video
(MediaPipe's: ``POINTS``): how each part of the body turns, the path over the floor and when each
foot stands, for :mod:`agent.video_motion` to key on an armature. NumPy only, no Blender data.

A single camera sees left, right, up and down well and guesses depth, so this leans on what is
known about bodies and floors:

- Bones keep their length, the same on both sides: each frame's points are moved to agree with the
  picture and with those lengths, which also corrects depths.
- Knees bend one way. A knee guessed bending backwards is turned to the front.
- The camera may tilt: up is taken from how the person stands, unless given.
- A foot that stands does not slide, and stands on the floor: the path is the smoothest that keeps
  standing feet still and stays with the person in the picture. Between two stands the height is the
  picture's, so jumps keep theirs.

Results are in Blender's axes, metres, z up from the floor, seen from the camera at -Y: somebody
facing the camera faces -Y with their left at +X, as Blender's characters do. Each part's turn is a
quaternion (w, x, y, z) from the T-pose facing so.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

__all__ = (
    "PARTS",
    "POINTS",
    "Movement",
    "solve",
)

F64 = npt.NDArray[np.float64]
B1 = npt.NDArray[np.bool_]

#: The tracker's points, in its order.
POINTS: tuple[str, ...] = (
    "nose", "eye_inner_l", "eye_l", "eye_outer_l", "eye_inner_r", "eye_r", "eye_outer_r", "ear_l", "ear_r",
    "mouth_l", "mouth_r", "shoulder_l", "shoulder_r", "elbow_l", "elbow_r", "wrist_l", "wrist_r", "pinky_l", "pinky_r",
    "index_l", "index_r", "thumb_l", "thumb_r", "hip_l", "hip_r", "knee_l", "knee_r", "ankle_l", "ankle_r",
    "heel_l", "heel_r", "toe_l", "toe_r")
_P = {name: k for k, name in enumerate(POINTS)}
SIDES = ("l", "r")

#: The body parts a movement turns.
PARTS: tuple[str, ...] = ("pelvis", "chest", "head", *(f"{part}_{s}" for s in SIDES for part in (
    "upperarm", "forearm", "hand", "thigh", "calf", "foot", "toe")))

#: Points held together at a fixed distance (pairs mirrored left to right share one).
_LINKS = (("shoulder_l", "elbow_l"), ("shoulder_r", "elbow_r"), ("elbow_l", "wrist_l"), ("elbow_r", "wrist_r"),
          ("hip_l", "knee_l"), ("hip_r", "knee_r"), ("knee_l", "ankle_l"), ("knee_r", "ankle_r"),
          ("shoulder_l", "hip_l"), ("shoulder_r", "hip_r"), ("shoulder_l", "hip_r"), ("shoulder_r", "hip_l"),
          ("shoulder_l", "shoulder_r"), ("hip_l", "hip_r"))
_MIRRORED = 12  # the first links, two by two

#: A person's leg, hip to ankle, as a share of their height.
_LEG_OF_HEIGHT = 0.47
#: How far the tracker's heel and toe points lie above the sole, in leg lengths.
_SOLE = 0.03
#: What the path answers to: the hips' place in the picture's plane and in depth, a standing foot's stillness, bends.
_SIDEWAYS, _DEPTH, _HOLD, _BEND = 2.0, 0.003, 8.0, 2.0
_FOOT_SPEED = 0.45  # metres a second, below which a low foot stands
_FOOT_HEIGHT = 0.09  # metres above the lowest it gets nearby
_SHORTEST_STAND = 0.1  # seconds
_LONGEST_GAP = 0.5  # seconds without the person that are filled without a word


@dataclass
class Movement:
    """What :func:`solve` finds; F frames at ``fps``."""

    fps: float
    #: Each of ``PARTS``: (F, 4) quaternions, its turn from the T-pose.
    turns: dict[str, F64]
    #: (F, 3): the middle of the hips.
    hips: F64
    #: Every point of ``POINTS`` in the same space: (F, 33, 3), the lengths evened out.
    points: F64
    #: Bone lengths in metres: ``hips``, ``torso``, ``shoulders``, ``upperarm``, ``forearm``, ``hand``, ``thigh``,
    #: ``calf``, ``foot``, ``ankle`` (its height), ``head``.
    lengths: dict[str, float]
    #: Per side, the (first, last) frames each stand lasts, heel or toe on the floor.
    stands: dict[str, list[tuple[int, int]]]
    #: Frames (first, last) in which the person was not seen, and are guessed.
    unseen: list[tuple[int, int]]
    #: Degrees the camera looked down.
    tilt: float
    #: Whether the legs were in the picture for most of it. If not they stand still.
    legs_seen: bool
    #: Share of the frames in which each arm and leg was seen clearly.
    seen: dict[str, float]


# ---------------------------------------------------------------------------------------------
# Vectors and turns over the frames (F, 3)

def _dot(a: F64, b: F64) -> F64:
    return np.asarray((a * b).sum(axis=-1, keepdims=True), dtype=np.float64)


def _unit(v: F64) -> F64:
    return np.asarray(v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9), dtype=np.float64)


def _across(v: F64, along: F64) -> F64:
    """``v`` without its part along the unit vectors ``along``."""
    return np.asarray(v - along * _dot(v, along), dtype=np.float64)


def _basis(main: F64, other: F64) -> F64:
    """(F, 3, 3) turns whose columns are ``main``, ``other`` made square to it, and their cross product."""
    a = _unit(main)
    b = _unit(_across(other, a))
    return np.stack([a, b, np.cross(a, b)], axis=-1)


def _turn(main: F64, other: F64, main_rest: Sequence[float], other_rest: Sequence[float]) -> F64:
    """The turns that take the T-pose's ``main_rest`` and ``other_rest`` to ``main`` and (as near as it can) ``other``."""
    rest = _basis(np.array([main_rest], dtype=np.float64), np.array([other_rest], dtype=np.float64))[0]
    return np.asarray(_basis(main, other) @ rest.T, dtype=np.float64)


def _quaternions(m: F64) -> F64:
    """(F, 4) w, x, y, z of (F, 3, 3) rotations, each the nearer of its two signs to the one before."""
    trace = m[:, 0, 0] + m[:, 1, 1] + m[:, 2, 2]
    d0, d1, d2 = m[:, 0, 0], m[:, 1, 1], m[:, 2, 2]
    # Four times each pair of components: the row of the largest one is the best conditioned.
    square = np.stack([
        np.stack([1.0 + trace, m[:, 2, 1] - m[:, 1, 2], m[:, 0, 2] - m[:, 2, 0], m[:, 1, 0] - m[:, 0, 1]], -1),
        np.stack([m[:, 2, 1] - m[:, 1, 2], 1.0 + d0 - d1 - d2, m[:, 0, 1] + m[:, 1, 0], m[:, 0, 2] + m[:, 2, 0]], -1),
        np.stack([m[:, 0, 2] - m[:, 2, 0], m[:, 0, 1] + m[:, 1, 0], 1.0 - d0 + d1 - d2, m[:, 1, 2] + m[:, 2, 1]], -1),
        np.stack([m[:, 1, 0] - m[:, 0, 1], m[:, 0, 2] + m[:, 2, 0], m[:, 1, 2] + m[:, 2, 1], 1.0 - d0 - d1 + d2], -1),
    ], axis=1)
    best = np.argmax(np.diagonal(square, axis1=1, axis2=2), axis=1)
    q = _unit(square[np.arange(len(m)), best])
    signs = np.where((q[1:] * q[:-1]).sum(-1) < 0.0, -1.0, 1.0)
    return np.asarray(q * np.concatenate([[1.0], np.cumprod(signs)])[:, None], dtype=np.float64)


def _matrices(q: F64) -> F64:
    w, x, y, z = (q[:, k] for k in range(4))
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
        np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
        np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)], axis=1)


def _limited(m: F64, degrees: float) -> F64:
    """Rotations no larger than ``degrees``."""
    q = _quaternions(m)
    q = np.asarray(q * np.where(q[:, :1] < 0.0, -1.0, 1.0), dtype=np.float64)
    half = np.arccos(np.clip(q[:, :1], -1.0, 1.0))
    new = np.minimum(half, math.radians(degrees) / 2.0)
    return _matrices(np.concatenate([np.cos(new), _unit(q[:, 1:]) * np.sin(new)], axis=1))


# ---------------------------------------------------------------------------------------------
# Signals over the frames

def _smooth(x: F64, sigma: float, weight: F64 | None = None) -> F64:
    """``x`` (F, ...) through a Gaussian of ``sigma`` frames, each frame counting ``weight`` (F,); no delay."""
    if sigma < 0.05 or len(x) < 2:
        return x.copy()
    radius = min(math.ceil(3.5 * sigma), 4 * len(x))
    kernel = np.exp(-0.5 * (np.arange(-radius, radius + 1) / sigma) ** 2)
    w = np.ones(len(x)) if weight is None else np.maximum(weight, 1e-6)
    flat = x.reshape(len(x), -1)

    def through(column: F64) -> F64:
        # The ends run on as they were going (mirrored through the end point), so they are not pulled in.
        return np.convolve(column, kernel)[radius:radius + len(x)]

    total = through(w)
    # About the straight line between the ends: what is missing past them is then small.
    line = np.linspace(0.0, 1.0, len(x))[:, None] * (flat[-1:] - flat[:1]) + flat[:1]
    out = np.stack([through((flat[:, k] - line[:, k]) * w) / total for k in range(flat.shape[1])], axis=1) + line
    return np.asarray(out.reshape(x.shape), dtype=np.float64)


def _median3(x: F64) -> F64:
    """Each frame the middle of it and its neighbours: a point that jumps for one frame is dropped."""
    if len(x) < 3:
        return x.copy()
    out = x.copy()
    out[1:-1] = np.median(np.stack([x[:-2], x[1:-1], x[2:]]), axis=0)
    return out


def _runs(flags: B1, shortest: int = 1) -> list[tuple[int, int]]:
    """(first, last) of each run of true, ``shortest`` or longer."""
    edges = np.flatnonzero(np.diff(np.concatenate([[False], flags, [False]]).astype(np.int8)))
    return [(int(a), int(b) - 1) for a, b in zip(edges[::2], edges[1::2], strict=True) if b - a >= shortest]


def _solve_five(diagonal: F64, first: F64, second: F64, right: F64) -> F64:
    """The solution of a symmetric system with two bands beside its ``diagonal`` (positive definite)."""
    n = len(diagonal)
    d, u, v, x = [0.0] * n, [0.0] * n, [0.0] * n, [0.0] * n
    a, b, c, r = diagonal.tolist(), first.tolist(), second.tolist(), right.tolist()
    for k in range(n):
        value, link, z = a[k], b[k] if k < n - 1 else 0.0, r[k]
        if k >= 1:
            value -= d[k - 1] * u[k - 1] ** 2
            link -= d[k - 1] * u[k - 1] * v[k - 1]
            z -= u[k - 1] * x[k - 1]
        if k >= 2:
            value -= d[k - 2] * v[k - 2] ** 2
            z -= v[k - 2] * x[k - 2]
        d[k] = value
        u[k] = link / value
        v[k] = c[k] / value if k < n - 2 else 0.0
        x[k] = z
    for k in range(n):
        x[k] /= d[k]
    for k in range(n - 2, -1, -1):
        x[k] -= u[k] * x[k + 1] + (v[k] * x[k + 2] if k < n - 2 else 0.0)
    return np.array(x, dtype=np.float64)


def _path(goal: F64, near: F64 | float, steps: list[tuple[F64, F64]], bend: float) -> F64:
    """
    The path (F,) least squares likes best: near ``goal`` (weight ``near``), changing from each frame
    to the next by each of ``steps``' amounts (its weight per step), and with little ``bend``.
    """
    n = len(goal)
    weight: F64 = np.broadcast_to(np.asarray(near, dtype=np.float64), (n,))
    diagonal: F64 = np.array(weight)
    first, second = np.zeros(n), np.zeros(n)
    right: F64 = weight * goal
    for amount, w in steps:
        diagonal[:-1] += w
        diagonal[1:] += w
        first[:-1] -= w
        right[:-1] -= w * amount
        right[1:] += w * amount
    if n >= 3:
        diagonal[:-2] += bend
        diagonal[1:-1] += 4.0 * bend
        diagonal[2:] += bend
        first[:-2] -= 2.0 * bend
        first[1:-1] -= 2.0 * bend
        second[:-2] += bend
    return _solve_five(diagonal, first, second, right)


# ---------------------------------------------------------------------------------------------
# From the picture to the body

def _offsets(points: F64, picture: F64, weight: F64, focal: float) -> F64:
    """
    Where the camera sees the body (F, 3): the move that puts its ``points`` (F, N, 3; x right, y
    down, z away) on their places in the ``picture`` (F, N, 2; pixels from its middle).
    """
    f = len(points)
    # focal (X + tx) = u (Z + tz), and so for y: two rows a point.
    rows = np.zeros((f, points.shape[1], 2, 3))
    rows[:, :, 0, 0] = rows[:, :, 1, 1] = focal
    rows[:, :, :, 2] = -picture
    right = picture * points[:, :, 2:3] - focal * points[:, :, :2]
    w = weight[:, :, None] ** 2
    normal: F64 = np.einsum("fpci,fpcj,fp->fij", rows, rows, weight ** 2) + np.eye(3) * 1e-6 * focal ** 2
    return np.linalg.solve(normal, np.einsum("fpci,fpc->fi", rows, right * w)[..., None])[..., 0]


def _lengths(points: F64, weight: F64) -> F64:
    """Each link's length: the middle one of the frames that show it best, the same left and right."""
    out = np.zeros(len(_LINKS))
    for k, (a, b) in enumerate(_LINKS):
        length = np.linalg.norm(points[:, _P[a]] - points[:, _P[b]], axis=1)
        sure = np.minimum(weight[:, _P[a]], weight[:, _P[b]])
        out[k] = np.median(length[sure >= np.quantile(sure, 0.5)])
    pairs = out[:_MIRRORED].reshape(-1, 2).mean(axis=1)
    out[:_MIRRORED] = np.repeat(pairs, 2)
    return out


def _fitted(points: F64, picture: F64, weight: F64, focal: float, fps: float) -> F64:
    """
    The body's points in the camera's space (metres), agreeing with the picture and with bones of
    fixed length. Depths, the tracker's guess, give way three times as easily as the rest, and by about as
    much as in the frames around, or a limb could as well point to the camera as away from it.
    """
    links = _lengths(points, weight)
    move = _offsets(points, picture, weight, focal)
    move[:, 2] = _smooth(move[:, 2:], 3.0)[:, 0]
    out = points + move[:, None]
    depth = out[..., 2].copy()
    ease = np.array([1.0, 1.0, 3.0])
    pull = 0.35 * np.clip(weight, 0.1, 1.0)
    pairs = [(_P[a], _P[b], float(length)) for (a, b), length in zip(_LINKS, links, strict=True)]
    for _ in range(40):
        out[..., :2] += pull[..., None] * (picture * out[..., 2:] / focal - out[..., :2])
        out[..., 2] = depth + _smooth(0.97 * (out[..., 2] - depth), 0.036 * fps)
        for _ in range(2):
            for a, b, length in pairs:
                between = out[:, b] - out[:, a]
                now = np.maximum(np.linalg.norm(between, axis=1), 1e-6)
                way = between / now[:, None]
                share = (now - length) / (2.0 * (way * way * ease).sum(axis=1))
                out[:, a] += share[:, None] * way * ease
                out[:, b] -= share[:, None] * way * ease
    # The hands, feet and face go with the joint they hang from.
    for joint, others in (("wrist", ("pinky", "index", "thumb")), ("ankle", ("heel", "toe"))):
        for s in SIDES:
            for other in others:
                k = _P[f"{other}_{s}"]
                out[:, k] = out[:, _P[f"{joint}_{s}"]] + points[:, k] - points[:, _P[f"{joint}_{s}"]]
    neck = (_P["shoulder_l"], _P["shoulder_r"])
    shift = out[:, neck].mean(axis=1) - points[:, neck].mean(axis=1)
    out[:, :_P["shoulder_l"]] = points[:, :_P["shoulder_l"]] + shift[:, None]
    return out


def _upright(points: F64, weight: F64) -> F64:
    """
    The way up in the camera's axes, from how the person stands: feet to shoulders, the straighter
    they stand the more a frame counts. Straight up the picture when they hardly stand.
    """
    level = np.array([0.0, -1.0, 0.0])
    feet = points[:, (_P["ankle_l"], _P["ankle_r"])].mean(axis=1)
    knees = points[:, (_P["knee_l"], _P["knee_r"])].mean(axis=1)
    hips = points[:, (_P["hip_l"], _P["hip_r"])].mean(axis=1)
    shoulders = points[:, (_P["shoulder_l"], _P["shoulder_r"])].mean(axis=1)
    shin, thigh, back = _unit(knees - feet), _unit(hips - knees), _unit(shoulders - hips)
    bend = np.degrees(np.arccos(np.clip(np.minimum(_dot(shin, thigh), _dot(thigh, back))[:, 0], -1.0, 1.0)))
    body = _unit(shoulders - feet)
    lean = np.degrees(np.arccos(np.clip(body @ level, -1.0, 1.0)))
    share = np.exp(-(bend / 25.0) ** 2) * np.clip(weight[:, (_P["ankle_l"], _P["ankle_r"])].min(axis=1), 0.0, 1.0)
    share *= lean < 45.0
    if share.sum() < 0.05 * len(points):
        return level
    return np.asarray(_unit((body * share[:, None]).sum(axis=0)), dtype=np.float64)


def _levelled(points: F64, weight: F64, fps: float) -> F64:
    """
    The rotation (3, 3) that levels the floor under the person's world ``points``: the lower foot,
    where it is low, comes down on one flat floor. Little is taken from feet that stay in one place.
    """
    ends = points[:, [_P[f"{end}_{s}"] for s in SIDES for end in ("heel", "toe")]]
    lowest = ends[np.arange(len(ends)), ends[:, :, 2].argmin(axis=1)]
    sure = np.clip(weight[:, (_P["ankle_l"], _P["ankle_r"])].min(axis=1), 0.0, 1.0)
    slope = np.zeros(2)
    middle = lowest.mean(axis=0)
    across = lowest[:, :2] - middle[:2]
    # A stand is about a third of a second: that many frames say one thing. A foot is found to about 3 cm, and
    # the way up from the stance to about one in ten.
    share = sure / max(0.33 * fps, 1.0) / 0.03 ** 2
    for _ in range(6):
        above = lowest[:, 2] - across @ slope
        above -= np.quantile(above, 0.3)
        # Feet in the air (steps, jumps) are above the floor: they count less and less.
        w = share * np.where(above > 0.0, np.exp(-(above / 0.05) ** 2), 1.0)
        design = np.concatenate([across, np.ones((len(across), 1))], axis=1)
        normal = (design * w[:, None]).T @ design + np.diag([1.0 / 0.1 ** 2, 1.0 / 0.1 ** 2, 1e-9])
        slope = np.linalg.solve(normal, (design * w[:, None]).T @ lowest[:, 2])[:2]
    up = np.array([-slope[0], -slope[1], 1.0])
    up /= np.linalg.norm(up)
    right: F64 = np.array([1.0, 0.0, 0.0]) - up * up[0]
    right /= float(np.linalg.norm(right))
    return np.stack([right, np.cross(up, right), up])


def _tilted(degrees: float) -> F64:
    """The way up for a camera looking ``degrees`` down (x right, y down, z away)."""
    a = math.radians(degrees)
    return np.array([0.0, -math.cos(a), -math.sin(a)])


def _to_world(up: F64) -> F64:
    """The rotation from the camera's axes (x right, y down, z away) to Blender's, ``up`` going to +Z."""
    right: F64 = np.array([1.0, 0.0, 0.0]) - up * up[0]
    right /= float(np.linalg.norm(right))
    return np.stack([right, np.cross(up, right), up])


def _knees_forward(points: F64) -> None:
    """Knees guessed bending backwards turned to the front (in place)."""
    across = points[:, _P["hip_l"]] - points[:, _P["hip_r"]]
    ahead = np.cross(across, np.array([0.0, 0.0, 1.0]))  # the left is +X, the front -Y
    for s in SIDES:
        hip, knee, ankle = (points[:, _P[f"{name}_{s}"]] for name in ("hip", "knee", "ankle"))
        leg = _unit(ankle - hip)
        foot = points[:, _P[f"toe_{s}"]] - points[:, _P[f"heel_{s}"]]
        front = _unit(_across(_unit(ahead) + _unit(foot), leg))
        out = _across(knee - hip, leg)
        behind = np.minimum(_dot(out, front), 0.0)
        points[:, _P[f"knee_{s}"]] = knee - 2.0 * behind * front


# ---------------------------------------------------------------------------------------------
# Turns

def _swing(main: F64, main_from: F64 | Sequence[float], other_from: F64 | Sequence[float]) -> F64:
    """Where ``other_from`` goes as ``main_from`` swings the shortest way to ``main`` (unit vectors, F, 3)."""
    start = np.broadcast_to(np.asarray(main_from, dtype=np.float64), main.shape)
    other = np.broadcast_to(np.asarray(other_from, dtype=np.float64), main.shape)
    axis, c = np.cross(start, main), _dot(start, main)
    return np.asarray(other * c + np.cross(axis, other) + axis * _dot(axis, other) / np.maximum(1.0 + c, 1e-3),
                      dtype=np.float64)


def _carried(along: F64, start: F64) -> F64:
    """``start`` carried along with a turning bone, never twisting about it: square to each of ``along`` (F, 3)."""
    out = np.empty_like(along)
    x, y, z = start.tolist()
    for f, (a, b, c) in enumerate(along.tolist()):
        d = x * a + y * b + z * c
        u, v, w = x - d * a, y - d * b, z - d * c
        length = math.sqrt(u * u + v * v + w * w)
        if length > 1e-6:
            x, y, z = u / length, v / length, w / length
        else:  # The bone turned by a right angle in one frame, onto the way carried: any other will do.
            x, y, z = _across(np.eye(3)[[int(np.argmin(np.abs(along[f])))]], along[f:f + 1])[0].tolist()
            length = math.sqrt(x * x + y * y + z * z)
            x, y, z = x / length, y / length, z / length
        out[f] = x, y, z
    return out


def _hinge(upper: F64, lower: F64, rest: F64, sure: F64, sigma: float) -> F64:
    """
    The axis an elbow or knee bends about (F, 3): square to both bones where it is bent enough to
    tell, easing to the ``rest``ing one (the axis of a relaxed limb, ``sure`` 0 to 1) where it is
    straight. Eased as angles about the upper bone: a limb turns from one side to the other, it does not flip.
    """
    zero = _carried(upper, _unit(_across(rest[:1], upper[:1]))[0])
    beside = np.cross(upper, zero)

    def angle(v: F64) -> F64:
        return np.arctan2(_dot(v, beside)[:, 0], _dot(v, zero)[:, 0])

    relaxed = _smooth(np.unwrap(angle(rest)), 1.5 * sigma, np.clip(sure, 0.01, 1.0))
    raw = np.cross(upper, lower)
    t = np.clip((np.linalg.norm(raw, axis=1) - 0.2) / 0.35, 0.0, 1.0)
    share = t * t * (3.0 - 2.0 * t)
    turned = np.mod(angle(raw) - relaxed + math.pi, 2.0 * math.pi) - math.pi
    # A shoulder turns a little over a quarter either way: one that turns further is a mistake.
    share *= np.clip((math.radians(170.0) - np.abs(turned)) / math.radians(50.0), 0.0, 1.0)
    found = (relaxed + _smooth(share * turned, sigma) / (_smooth(share, sigma) + 0.3))[:, None]
    return np.asarray(zero * np.cos(found) + beside * np.sin(found), dtype=np.float64)


def _held(angles: F64, slack: float) -> F64:
    """``angles`` that stay where they are until what they follow is ``slack`` away, and then no further away."""
    out = np.empty_like(angles)
    now = float(np.median(angles[:max(1, len(angles) // 3)]))
    for f, angle in enumerate(angles.tolist()):
        now = min(max(now, angle - slack), angle + slack)
        out[f] = now
    return out


def _sole(foot: F64, stands: B1, sigma: float) -> F64:
    """
    A foot's rotations made to lie flat on the floor where it does, pointing the same way unless it
    clearly pivots. How the heel's and the toes' points lie on a flat foot is taken from how they lie,
    mostly, while it stands: on shoes with heels, the toes' are lower.
    """
    rise = np.arcsin(np.clip(-foot[:, 2, 1], -1.0, 1.0))
    level = float(np.clip(np.median(rise[stands]), -0.6, 0.6)) if stands.any() else 0.0
    c, s = math.cos(level), math.sin(level)
    foot = foot @ np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])
    flat = _runs(stands & (np.abs(rise - level) < math.radians(12.0)), 3)
    share = np.zeros(len(foot))
    heading = np.unwrap(np.arctan2(-foot[:, 0, 1], foot[:, 1, 1]))
    for a, b in flat:
        share[a:b + 1] = 1.0
        heading[a:b + 1] = _held(heading[a:b + 1], math.radians(12.0))
    share = np.maximum(share, _smooth(share, 1.5 * sigma))[:, None]
    heading = np.where(share[:, 0] >= 1.0, heading, _smooth(heading, sigma))
    lying = np.stack([np.cos(heading / 2.0), 0.0 * heading, 0.0 * heading, np.sin(heading / 2.0)], axis=1)
    turned = _quaternions(foot)
    lying *= np.where((lying * turned).sum(axis=1, keepdims=True) < 0.0, -1.0, 1.0)
    return _matrices(_unit((1.0 - share) * turned + share * lying))


def _turns(p: F64, seen: F64, stands: dict[str, B1], sigma: float, *, legs: bool
           ) -> dict[str, F64]:
    """Each part's rotation (F, 3, 3) from the T-pose, from the world ``p``oints and when each foot stands."""
    def at(name: str) -> F64:
        return np.asarray(p[:, _P[name]], dtype=np.float64)

    def middle(name: str) -> F64:
        return np.asarray((at(f"{name}_l") + at(f"{name}_r")) / 2.0, dtype=np.float64)

    x, y, z = (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)
    up = _unit(middle("shoulder") - middle("hip"))
    out = {"pelvis": _turn(_unit(at("hip_l") - at("hip_r")), up, x, z),
           "chest": _turn(up, at("shoulder_l") - at("shoulder_r"), z, x)}
    # The face: ear to ear, and from between the ears to between the eyes and the nose, which is level.
    front = (at("nose") + middle("eye")) / 2.0 - middle("ear")
    face = _turn(at("ear_l") - at("ear_r"), front, x, (0.0, -1.0, 0.0))
    chest = out["chest"]
    held = _limited(np.transpose(chest, (0, 2, 1)) @ face, 75.0)
    out["head"] = _matrices(_unit(_smooth(_quaternions(chest @ held), 1.5 * sigma)))

    def of(turns: F64, v: F64) -> F64:
        return np.asarray(np.einsum("fij,fj->fi", turns, v), dtype=np.float64)

    def into(turns: F64, v: F64) -> F64:
        return np.asarray(np.einsum("fji,fj->fi", turns, v), dtype=np.float64)

    for s, sign in (("l", 1.0), ("r", -1.0)):
        side, bend = (sign, 0.0, 0.0), (0.0, 0.0, -sign)
        upper, lower = _unit(at(f"elbow_{s}") - at(f"shoulder_{s}")), _unit(at(f"wrist_{s}") - at(f"elbow_{s}"))
        within = into(chest, upper)
        # Which way it is relaxed cannot be told of an arm folded right across the chest.
        axis = _hinge(upper, lower, of(chest, _swing(within, side, bend)), 1.0 + sign * within[:, 0], 2.0 * sigma)
        out[f"upperarm_{s}"] = _turn(upper, axis, side, bend)
        out[f"forearm_{s}"] = fore = _turn(lower, _swing(lower, upper, axis), side, bend)
        # The palm faces the floor in the T-pose, the thumb's side to the front.
        reach = (at(f"index_{s}") + at(f"pinky_{s}")) / 2.0 - at(f"wrist_{s}")
        hand = _turn(reach, at(f"index_{s}") - at(f"pinky_{s}"), side, (0.0, -1.0, 0.0))
        turned = _limited(np.transpose(fore, (0, 2, 1)) @ hand, 80.0)
        clear = np.clip((seen[:, _P[f"wrist_{s}"]] - 0.3) / 0.4, 0.05, 1.0)
        q = _quaternions(turned)
        q *= np.where(q[:, :1] < 0.0, -1.0, 1.0)
        q = _unit(_smooth(clear[:, None] * q + (1.0 - clear[:, None]) * np.array([1.0, 0.0, 0.0, 0.0]), 2.5 * sigma))
        out[f"hand_{s}"] = fore @ _matrices(q)
        if not legs:
            ahead = _unit(_across(out["pelvis"][:, :, 0], np.array([[0.0, 0.0, 1.0]])))
            level = _turn(ahead, np.broadcast_to(np.array(z), ahead.shape), x, z)
            out.update({f"{part}_{s}": level for part in ("thigh", "calf", "foot", "toe")})
            continue
        thigh, calf = _unit(at(f"knee_{s}") - at(f"hip_{s}")), _unit(at(f"ankle_{s}") - at(f"knee_{s}"))
        foot = at(f"toe_{s}") - at(f"heel_{s}")
        # A straight leg turns between where the hips and where the foot point.
        rest = _across(_unit(out["pelvis"][:, :, 0]) + _unit(np.cross(calf, -_unit(foot))), thigh)
        axis = _hinge(thigh, calf, rest, np.linalg.norm(rest, axis=1), 2.0 * sigma)
        out[f"thigh_{s}"] = _turn(thigh, axis, (0.0, 0.0, -1.0), x)
        out[f"calf_{s}"] = shin = _turn(calf, _swing(calf, thigh, axis), (0.0, 0.0, -1.0), x)
        turned = _limited(np.transpose(shin, (0, 2, 1)) @ _turn(foot, axis, (0.0, -1.0, 0.0), x), 60.0)
        out[f"foot_{s}"] = _sole(shin @ turned, stands[s], sigma)
        # As the heel lifts off a standing foot, its toes stay down.
        ahead = of(out[f"foot_{s}"], np.broadcast_to(-np.array(y), foot.shape))
        lifted = _smooth(np.where(stands[s] & (ahead[:, 2] < 0.0), 1.0, 0.0), 1.5 * sigma)[:, None]
        ahead = ahead - lifted * np.minimum(ahead * np.array(z), 0.0)
        out[f"toe_{s}"] = _turn(ahead, out[f"foot_{s}"][:, :, 0], (0.0, -1.0, 0.0), x)
    return out


# ---------------------------------------------------------------------------------------------
# Feet and floor

def _stands(p: F64, seen: F64, fps: float, *, moving: bool) -> dict[str, B1]:
    """Per side, whether the foot stands in each frame: low, and (for a still camera) still in the picture's plane."""
    f = len(p)
    feet = {s: p[:, (_P[f"heel_{s}"], _P[f"toe_{s}"])] for s in SIDES}
    low = {s: feet[s][:, :, 2].min(axis=1) for s in SIDES}
    # The floor nearby: the lowest either foot gets within three quarters of a second, evened out.
    reach = max(round(0.75 * fps), 1)
    both = np.minimum(low["l"], low["r"])
    windows = np.lib.stride_tricks.sliding_window_view(np.pad(both, reach, mode="edge"), 2 * reach + 1)
    floor = _smooth(np.quantile(windows, 0.1, axis=1), reach / 2.0)
    out: dict[str, B1] = {}
    for s in SIDES:
        height = low[s] - floor
        down = height < _FOOT_HEIGHT
        if moving:
            # The camera's own movement hides the foot's: the lower foot stands.
            down &= low[s] <= both + 0.03
        else:
            still = np.full(f, np.inf)
            for k in range(2):  # the heel or the toe: a foot rolls over one while it stands
                speed = np.gradient(feet[s][:, k], axis=0) * fps if f > 1 else np.zeros((f, 3))
                # Depth is mostly noise.
                still = np.minimum(still, np.sqrt(speed[:, 0] ** 2 + speed[:, 2] ** 2 + (0.2 * speed[:, 1]) ** 2))
            down &= still < _FOOT_SPEED
        flags = np.zeros(f, dtype=np.bool_)
        joined = down.copy()
        for a, b in _runs(~down):  # a flicker of a frame or two is no step
            if b - a + 1 <= max(1, round(0.05 * fps)) and a > 0 and b < f - 1:
                joined[a:b + 1] = True
        for a, b in _runs(joined, max(2, round(_SHORTEST_STAND * fps))):
            flags[a:b + 1] = True
        out[s] = flags & (seen[:, _P[f"ankle_{s}"]] > 0.2)
    return out


def _walk(p: F64, stands: dict[str, B1], *, moving: bool) -> F64:
    """The hips' path (F, 3) for points ``p`` in the world: standing feet still and on the floor."""
    hips = p[:, (_P["hip_l"], _P["hip_r"])].mean(axis=1)
    f = len(p)
    path = hips.copy()
    if f < 2:
        return path
    steps: list[tuple[F64, F64]] = []
    for s in SIDES:
        # The end of the foot that is lower rolls on the floor: it is the one that stays.
        ends = p[:, (_P[f"heel_{s}"], _P[f"toe_{s}"])] - hips[:, None]
        both = (stands[s][:-1] & stands[s][1:]).astype(np.float64)
        high = np.maximum(ends[:-1, :, 2], ends[1:, :, 2])
        share = np.exp(-(high - high.min(axis=1, keepdims=True)) / 0.03)
        share /= share.sum(axis=1, keepdims=True)
        steps.extend((-(ends[1:, k] - ends[:-1, k]), _HOLD * both * share[:, k]) for k in range(2))
    for axis, near in ((0, _SIDEWAYS), (1, _DEPTH)):
        goal = np.zeros(f) if moving else hips[:, axis]
        path[:, axis] = _path(goal, 1e-6 if moving else near, [(step[:, axis], w) for step, w in steps], _BEND)
    # Up and down: on the floor while a foot stands, the picture's rise above it in between.
    low = np.stack([p[:, (_P[f"heel_{s}"], _P[f"toe_{s}"]), 2].min(axis=1) for s in SIDES], axis=1)
    on = np.stack([stands[s] for s in SIDES], axis=1)
    any_on = on.any(axis=1)
    if any_on.any():
        ground = np.where(on, low, np.inf).min(axis=1)
        frames = np.arange(f)
        floor = np.interp(frames, frames[any_on], ground[any_on])
        path[:, 2] = hips[:, 2] - _smooth(floor, 1.0)
    else:
        path[:, 2] = hips[:, 2] - np.quantile(low, 0.05)
    return path


# ---------------------------------------------------------------------------------------------

def _filled(world: F64, picture: F64, seen: F64) -> tuple[F64, F64, F64, B1, slice]:
    """The frames from the first the person is in to the last, those between without them filled in."""
    there = np.isfinite(world).all(axis=(1, 2)) & np.isfinite(picture).all(axis=(1, 2))
    if there.sum() < 2:
        raise ValueError("nobody was found in the video, or only for a moment")
    first, last = int(np.flatnonzero(there)[0]), int(np.flatnonzero(there)[-1])
    used = slice(first, last + 1)
    frames, known = np.arange(first, last + 1), np.flatnonzero(there)

    def fill(x: F64) -> F64:
        flat = x.reshape(len(x), -1)
        out: F64 = np.empty((len(frames), flat.shape[1]))
        for k in range(flat.shape[1]):
            out[:, k] = np.interp(frames, known, flat[known, k])
        return out.reshape(len(frames), *x.shape[1:])

    seen = np.where(there[:, None], seen, 0.0)
    return fill(world), fill(picture), np.asarray(seen[used], dtype=np.float64), there[used], used


def solve(
    world: npt.ArrayLike,
    image: npt.ArrayLike,
    visibility: npt.ArrayLike,
    *,
    fps: float,
    size: tuple[int, int],
    out_fps: float | None = None,
    smoothing: float = 0.5,
    tilt: float | None = None,
    lens: float = 28.0,
    moving_camera: bool = False,
    height: float | None = None,
    speed: float = 1.0,
) -> Movement:
    """
    The movement in a tracker's points, F frames of 33 (see ``POINTS``).

    :param world: (F, 33, 3) metres about the hips: x right, y down, z away from the camera; not-a-number
        in frames without the person.
    :param image: (F, 33, 2 or 3): each point's place in the picture, 0 to 1 across and down.
    :param visibility: (F, 33): how sure the tracker is that the point shows, 0 to 1.
    :param fps: The video's frames a second.
    :param size: The picture's width and height in pixels.
    :param out_fps: Frames a second of the result (default the video's).
    :param smoothing: 0 (as tracked) to 1 (soft).
    :param tilt: Degrees the camera looks down (default: found from how the person stands).
    :param lens: The camera's lens as on a full-frame camera, mm. Phones: about 26 to 28 for video.
        A wrong one makes walks to and from the camera too long or short.
    :param moving_camera: The camera follows the person: their path is taken from their steps alone.
    :param height: The person's height in metres, to scale the movement by (default the tracker's guess).
    :param speed: How much faster than filmed to play it (for slow motion).
    :raises ValueError: For arrays of the wrong shape, numbers out of range, or nobody in the video.
    """
    w, i, v = (np.asarray(a, dtype=np.float64) for a in (world, image, visibility))
    f = len(w)
    if w.shape != (f, len(POINTS), 3) or i.ndim != 3 or i.shape[:2] != (f, len(POINTS)) or i.shape[2] < 2 \
            or v.shape != (f, len(POINTS)):
        raise ValueError(f"need world (F, 33, 3), image (F, 33, 2) and visibility (F, 33), not {w.shape}, {i.shape} "
                         f"and {v.shape}")
    rate = fps if out_fps is None else out_fps
    for name, value, low, high in (("fps", fps, 1.0, 1000.0), ("out_fps", rate, 1.0, 1000.0),
                                   ("smoothing", smoothing, 0.0, 1.0), ("lens", lens, 8.0, 400.0),
                                   ("speed", speed, 0.05, 20.0), ("tilt", tilt if tilt is not None else 0.0, -89.0, 89.0),
                                   ("height", height if height is not None else 1.7, 0.3, 4.0)):
        if not low <= value <= high:  # also false for not-a-number
            raise ValueError(f"{name} must be {low:g} to {high:g}, not {value!r}")
    if size[0] < 1 or size[1] < 1:
        raise ValueError(f"size must be the picture's width and height in pixels, not {size!r}")
    w, i, v, there, _ = _filled(w, i[:, :, :2], np.nan_to_num(v))
    f = len(w)
    long = max(1, round(_LONGEST_GAP * fps))
    pixels = (i - 0.5) * np.array(size, dtype=np.float64)
    focal = lens / 36.0 * max(size)
    # Low frequencies are movement, high ones noise; depth is noisier than the rest.
    sigma = fps * (0.012 + 0.05 * smoothing ** 1.5) if smoothing > 0.0 else 0.0
    clear = np.clip(v, 0.05, 1.0)
    w, pixels = _median3(w), _median3(pixels)
    w[..., :2], w[..., 2] = _smooth(w[..., :2], sigma), _smooth(w[..., 2], 1.6 * sigma)
    pixels = _smooth(pixels, sigma)
    inside = ((np.abs(pixels) <= np.array(size) / 2.0).all(axis=-1)) & (v > 0.5)
    legs = float(np.median(inside[:, [_P[f"{n}_{s}"] for n in ("knee", "ankle") for s in SIDES]].mean(axis=1))) >= 0.5
    body = _fitted(w, pixels, clear * np.where(inside, 1.0, 0.3), focal, fps)
    up = _tilted(tilt) if tilt is not None else _upright(body, v) if legs else _tilted(0.0)
    turn = _to_world(up)
    if tilt is None and legs and not moving_camera:
        turn = _levelled(body @ turn.T, v, fps) @ turn
    up = turn[2]
    p = np.asarray(body @ turn.T, dtype=np.float64)
    _knees_forward(p)

    # The frames of the result: the points at its times.
    count = max(1, round((f - 1) / fps / speed * rate)) + 1
    times = np.linspace(0.0, f - 1.0, count)

    def at_times(x: F64) -> F64:
        flat = x.reshape(f, -1)
        found = np.stack([np.interp(times, np.arange(f), flat[:, k]) for k in range(flat.shape[1])], axis=1)
        return found.reshape(count, *x.shape[1:])

    # When a foot stands is told at the video's own rate: between its frames speeds are uneven.
    stands = {s: np.ones(count, dtype=np.bool_) for s in SIDES}
    if legs:
        stands = {s: flags[np.round(times).astype(np.intp)]
                  for s, flags in _stands(p, v, fps * max(speed, 1.0), moving=moving_camera).items()}
    p, v = at_times(p), at_times(v)
    out_sigma = max(sigma * rate / fps / speed, 0.3) if smoothing > 0.0 else 0.0
    links = dict(zip(_LINKS, _lengths(p, np.clip(v, 0.05, 1.0)).tolist(), strict=True))
    thigh, calf = links["hip_l", "knee_l"], links["knee_l", "ankle_l"]
    scale = 1.0 if height is None else height * _LEG_OF_HEIGHT / (thigh + calf)

    def span(a: str, b: str) -> float:
        return float(np.median([np.median(np.linalg.norm(p[:, _P[f"{a}_{s}"]] - p[:, _P[f"{b}_{s}"]], axis=1))
                                for s in SIDES]))

    hips = _walk(p, stands, moving=moving_camera)
    hips[:, :2] -= hips[0, :2]
    if not legs:
        hips = np.zeros_like(hips)
        hips[:, 2] = (thigh + calf) * (1.0 + _SOLE)
    turns = _turns(p, v, stands, max(out_sigma, 0.5), legs=legs)
    middle = p[:, (_P["hip_l"], _P["hip_r"])].mean(axis=1)
    shoulders = p[:, (_P["shoulder_l"], _P["shoulder_r"])].mean(axis=1)
    lengths = {"hips": links["hip_l", "hip_r"], "torso": float(np.median(np.linalg.norm(shoulders - middle, axis=1))),
               "shoulders": links["shoulder_l", "shoulder_r"], "upperarm": links["shoulder_l", "elbow_l"],
               "forearm": links["elbow_l", "wrist_l"], "hand": 1.9 * span("wrist", "index"), "thigh": thigh,
               "calf": calf, "foot": span("heel", "toe"), "ankle": max(0.18 * calf, 0.04), "head": 0.45 * (thigh + calf) / 1.6}
    points = (p + (hips - middle)[:, None]) * scale
    return Movement(
        fps=rate,
        turns={name: _quaternions(m) for name, m in turns.items()},
        hips=hips * scale,
        points=points,
        lengths={name: float(length * scale) for name, length in lengths.items()},
        stands={s: _runs(flags) for s, flags in stands.items()},
        unseen=[(round(a / fps / speed * rate), round(b / fps / speed * rate)) for a, b in _runs(~there, long)],
        tilt=math.degrees(math.atan2(-up[2], -up[1])),
        legs_seen=legs,
        seen={f"{limb}_{s}": round(float((v[:, [_P[f"{n}_{s}"] for n in names]].min(axis=1) > 0.5).mean()), 3)
              for s in SIDES for limb, names in (("arm", ("elbow", "wrist")), ("leg", ("knee", "ankle")))},
    )
