# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Body markers: joint positions found on a humanoid mesh by cross-section analysis, for
``build_rig``.

The mesh is sampled on its surface and cut into horizontal slices. Each slice splits into
connected pieces: two legs below the crotch, the torso (the piece across the midline), arms
hanging free below the armpits (A-pose) or joining at shoulder height (T-pose), the neck and
head above. Limb axes come from the centroids of slabs cut across them; joints along a limb
come from human proportions, refined to the centre of the limb there.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from contextlib import ExitStack
from dataclasses import dataclass
from typing import final

import bpy
import numpy as np
import numpy.typing as npt
from mathutils import Vector

from .._outline import outline_off
from .._result import returns

__all__ = (
    "MARKERS",
    "markers_from_mesh",
)

Array = npt.NDArray[np.float64]

#: Keys of ``markers_from_mesh``'s result (``_l`` is the character's left; ``ground`` is the
#: floor under the pelvis).
MARKERS: tuple[str, ...] = (
    "head_top", "chin", "neck", "chest", "pelvis",
    "shoulder_l", "shoulder_r", "elbow_l", "elbow_r", "wrist_l", "wrist_r", "hand_tip_l", "hand_tip_r",
    "hip_l", "hip_r", "knee_l", "knee_r", "ankle_l", "ankle_r", "ball_l", "ball_r", "toe_l", "toe_r",
    "ground",
)

_SLICES = 240                  # horizontal slices over the height
_CELLS = 120                   # occupancy cells per height, for connected pieces in a slice
_FILLED = 8.0                  # sample points per cell of the surface: with fewer, a wide coat's ring breaks by chance
_MOST = 1_500_000              # sample points, however large the surface
# Proportions (Drillis & Contini segment lengths: upper arm 0.186 H, forearm 0.146 H, hand
# 0.108 H; ankle height 0.039 H).
_ELBOW = 0.186 / 0.440         # along shoulder -> hand tip
_WRIST = 0.332 / 0.440
_KNEE = 0.5                    # along hip -> ankle
_ANKLE_HEIGHT = 0.045          # above the ground, in heights
_HIP_ABOVE_CROTCH = 1.2        # thigh radii
_BALL = 0.72                   # heel -> toe
_ARMPIT_JUMP = 1.3             # torso half-width growth where the arms join
_CHIN = 0.15                   # neck -> head top


@dataclass
class _Piece:
    """A connected piece of one slice."""
    points: npt.NDArray[np.int64]  # indices into the sample points
    centre: Array                  # mean (x, y)
    x_min: float
    x_max: float
    y_min: float
    y_max: float

    @property
    def half_width(self) -> float:
        return max(-self.x_min, self.x_max)


def _surface_samples(obj: bpy.types.Object, count: int, seed: int) -> Array:
    """World-space points spread evenly over the evaluated surface (its toon outline set aside),
    and its vertices: ``count`` points, or as many as leave no gaps in a slice (``_FILLED``)."""
    with ExitStack() as cleanup:
        _ = outline_off(obj, cleanup)
        depsgraph = bpy.context.evaluated_depsgraph_get()
        evaluated = obj.evaluated_get(depsgraph)
        mesh = evaluated.to_mesh()
        try:
            if mesh is None or len(mesh.polygons) == 0:
                raise ValueError(f"{obj.name!r} has no faces")
            mesh.calc_loop_triangles()
            co = np.zeros(len(mesh.vertices) * 3, dtype=np.float64)
            mesh.vertices.foreach_get("co", co)
            tris = np.zeros(len(mesh.loop_triangles) * 3, dtype=np.int32)
            mesh.loop_triangles.foreach_get("vertices", tris)
        finally:
            evaluated.to_mesh_clear()
    m = np.array(obj.matrix_world)
    co = co.reshape(-1, 3) @ m[:3, :3].T + m[:3, 3]
    a, b, c = (co[tris.reshape(-1, 3)[:, k]] for k in range(3))
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    if float(area.sum()) <= 0.0:
        raise ValueError(f"{obj.name!r} has no surface area")
    height = float(np.ptp(co[:, 2]))
    if height > 0.0:
        cells = float(area.sum()) / (height / _SLICES * height / _CELLS)
        count = max(count, int(min(_FILLED * cells, _MOST)))
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(area), size=count, p=area / area.sum())
    r1, r2 = np.sqrt(rng.random(count)), rng.random(count)
    samples = ((1.0 - r1)[:, None] * a[pick] + (r1 * (1.0 - r2))[:, None] * b[pick]
               + (r1 * r2)[:, None] * c[pick])
    return np.concatenate([samples, co])


def _pieces(xy: Array, indices: npt.NDArray[np.int64], cell: float) -> list[_Piece]:
    """Connected pieces (8-connected occupancy cells) of one slice's points."""
    if len(indices) == 0:
        return []
    cells = np.floor(xy[indices] / cell).astype(np.int64)
    keys, inverse = np.unique(cells, axis=0, return_inverse=True)
    inverse = inverse.reshape(-1)
    index = {(int(k[0]), int(k[1])): i for i, k in enumerate(keys)}
    label = np.full(len(keys), -1, dtype=np.int64)
    count = 0
    for start in range(len(keys)):
        if label[start] >= 0:
            continue
        label[start] = count
        stack = [start]
        while stack:
            i = stack.pop()
            kx, ky = int(keys[i][0]), int(keys[i][1])
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    j = index.get((kx + dx, ky + dy))
                    if j is not None and label[j] < 0:
                        label[j] = count
                        stack.append(j)
        count += 1
    pieces = []
    point_label = label[inverse]
    for k in range(count):
        members = indices[point_label == k]
        p = xy[members]
        pieces.append(_Piece(members, p.mean(axis=0), float(p[:, 0].min()), float(p[:, 0].max()),
                             float(p[:, 1].min()), float(p[:, 1].max())))
    return pieces


def _line_fit(points: Array, weights: Array | None = None) -> tuple[Array, Array]:
    """A point on and the direction of the least-squares line through ``points``."""
    w = np.ones(len(points)) if weights is None else weights
    centre = (w[:, None] * points).sum(axis=0) / w.sum()
    d = points - centre
    _values, vectors = np.linalg.eigh((w[:, None, None] * d[:, :, None] * d[:, None, :]).sum(axis=0))
    return centre, vectors[:, -1]


@final
class _Body:
    """Samples in the character's frame (x: its left, y: forward, z: up; x = 0 on the midline)
    with their horizontal slices."""

    def __init__(self, points: Array, forward: Array) -> None:
        up = np.array([0.0, 0.0, 1.0])
        self.forward = forward
        self.left = np.cross(up, forward)
        local = np.column_stack([points @ self.left, points @ forward, points[:, 2]])
        z0, z1 = float(local[:, 2].min()), float(local[:, 2].max())
        self.height = z1 - z0
        if self.height <= 0.0:
            raise ValueError("the mesh has no height")
        top = local[local[:, 2] >= z1 - 0.02 * self.height]
        self.mid = float(top[:, 0].mean())  # the midline runs through the top of the head
        local[:, 0] -= self.mid
        self.p = local
        self.z0, self.z1 = z0, z1
        self.dz = self.height / _SLICES
        self.slice_of = np.clip(((local[:, 2] - z0) / self.dz).astype(np.int64), 0, _SLICES - 1)
        order = np.argsort(self.slice_of, kind="stable")
        bounds = np.searchsorted(self.slice_of[order], np.arange(_SLICES + 1))
        cell = self.height / _CELLS
        self.slices = [_pieces(local[:, :2], order[bounds[i]:bounds[i + 1]], cell) for i in range(_SLICES)]
        # Per point: whether it lies on a piece across the midline (the torso, or a skirt around
        # it: never an arm), and its piece's centre (x).
        self.in_torso = np.zeros(len(local), dtype=bool)
        self.piece_x = np.zeros(len(local))
        for pieces in self.slices:
            for piece in pieces:
                self.piece_x[piece.points] = piece.centre[0]
                if piece.x_min < 0.0 < piece.x_max:
                    self.in_torso[piece.points] = True

    def z(self, index: int) -> float:
        return self.z0 + (index + 0.5) * self.dz

    def index(self, z: float) -> int:
        return int(np.clip((z - self.z0) / self.dz, 0, _SLICES - 1))

    def torso(self, index: int) -> _Piece | None:
        """The largest piece across the midline."""
        across = [p for p in self.slices[index] if p.x_min < 0.0 < p.x_max]
        return max(across, key=lambda p: len(p.points)) if across else None

    def world(self, x: float, y: float, z: float) -> Vector:
        p = (x + self.mid) * self.left + y * self.forward + np.array([0.0, 0.0, z])
        return Vector((float(p[0]), float(p[1]), float(p[2])))


def _encloses(piece: _Piece, other: _Piece) -> bool:
    """Whether ``other`` lies within ``piece``'s extent (x and y): the legs inside a skirt."""
    return (piece.x_min <= other.x_min and other.x_max <= piece.x_max
            and piece.y_min <= other.y_min and other.y_max <= piece.y_max)


def _legs_joined(body: _Body, index: int) -> bool:
    """Whether a piece of slice ``index`` crosses the midline with no other piece inside it (the
    hem of a skirt or dress is a ring around the legs, which join higher up, inside it)."""
    pieces = body.slices[index]
    return any(p.x_min < 0.0 < p.x_max and not any(q is not p and _encloses(p, q) for q in pieces)
               for p in pieces)


def _crotch(body: _Body) -> int:
    """The lowest slice above the shins where the legs have joined (``_legs_joined``) and stay
    joined for two more slices (a hem's samples can break into arcs; legs apart below)."""
    start = body.index(body.z0 + 0.15 * body.height)
    for i in range(start, body.index(body.z0 + 0.8 * body.height)):
        if all(_legs_joined(body, k) for k in range(i, min(i + 3, _SLICES))):
            if i == start:
                break
            return i
    raise ValueError("found no crotch: the legs must stand apart from the crotch down "
                     "(no long skirt or robe on the mesh)")


def _joining(body: _Body, index: int) -> list[float]:
    """The sides (1: left, -1: right) where the torso swallows, at slice ``index``, a piece that
    lay outside it one slice lower, growing by ``_ARMPIT_JUMP`` on that side: an arm joins it."""
    torso, below = body.torso(index), body.torso(index - 1)
    if torso is None or below is None:
        return []
    sides: list[float] = []
    for side in (1.0, -1.0):
        reach, reach_below = (torso.x_max, below.x_max) if side > 0 else (-torso.x_min, -below.x_min)
        outside = [p for p in body.slices[index - 1]
                   if (p.x_min > below.x_max if side > 0 else p.x_max < below.x_min)]
        if reach > _ARMPIT_JUMP * reach_below and any(side * p.centre[0] <= reach for p in outside):
            sides.append(side)
    return sides


def _armpit(body: _Body, crotch: int) -> int:
    """The first slice above the crotch where the torso is wider than anything a little way
    below it: the arms join it. (The head widening above the neck does not count: it is
    narrower than the hips. The arms may join over several slices, so the slices just below
    are left out of the comparison.) A skirt or dress can be wider than the shoulders, arms
    and all: so the slice where the torso swallows a piece beside it on each side (``_joining``,
    within a few slices of each other) counts too, whichever comes first."""
    widths: list[float] = []
    lag = max(3, int(0.06 * _SLICES))
    joined: dict[float, int] = {}
    for i in range(crotch + 1, body.index(body.z0 + 0.95 * body.height)):
        torso = body.torso(i)
        if torso is None:
            raise ValueError("lost the torso above the crotch")
        w = torso.half_width
        if len(widths) > lag and w > _ARMPIT_JUMP * max(widths[:-lag]):
            # The arms join here or a little lower: the lowest slice since then that is
            # already wider than everything before.
            start = len(widths) - lag
            below = max(widths[:start])
            for k in range(start, len(widths)):
                if widths[k] > _ARMPIT_JUMP * below:
                    return crotch + 1 + k
            return i
        if i > crotch + 1:
            for side in _joining(body, i):
                joined[side] = i
            if len(joined) == 2 and abs(joined[1.0] - joined[-1.0]) <= lag:
                return min(joined.values())
        widths.append(w)
    raise ValueError("found no armpits: the arms must stand away from the body (A- or T-pose); a cape, a coat or "
                     "long hair beside them hides them too: give markers_from_mesh the body mesh alone")


def _neck(body: _Body, armpit: int) -> int:
    """The narrowest slice between the armpits and the top of the head (its dome excluded)."""
    top = body.index(body.z1 - 0.25 * (body.z1 - body.z(armpit)))
    candidates = [(body.torso(i), i) for i in range(armpit, top)]
    widths = np.array([t.half_width if t is not None else np.inf for t, _ in candidates])
    if not np.isfinite(widths).any():
        raise ValueError("found no neck")
    narrow = widths <= 1.05 * widths.min()
    best = int(np.argmin(widths))
    lo, hi = best, best
    while lo > 0 and narrow[lo - 1]:
        lo -= 1
    while hi + 1 < len(narrow) and narrow[hi + 1]:
        hi += 1
    return candidates[(lo + hi) // 2][1]


def _shoulder_top(body: _Body, armpit: int, chest: float) -> float:
    """Height of the top of the shoulders: the highest slice above the armpits still as wide as
    the chest."""
    top = armpit
    for i in range(armpit, _SLICES):
        torso = body.torso(i)
        if torso is not None and torso.half_width >= 0.97 * chest:
            top = i
    return body.z(top) + 0.5 * body.dz


def _arm(body: _Body, side: float, crotch: int, armpit: int, chest: float,
         shoulder_top: float) -> dict[str, Vector]:
    p = body.p
    margin = 0.01 * body.height
    # Leg pieces, and a skirt's hem around them, lie within this of the midline.
    lowest = body.index(body.z0 + 0.15 * body.height)
    reach = 1.2 * max(piece.half_width for i in range(lowest, crotch + 1) if (piece := body.torso(i)) is not None)
    above = p[:, 2] > body.z(crotch)
    outside = side * p[:, 0] > chest + margin
    shoulder_zone = p[:, 2] >= body.z(armpit) - 0.02 * body.height
    # Above the crotch: off the torso, or joined to it at the shoulder. Below: pieces away from
    # the legs (hands hanging low in an A-pose).
    hanging = (~above) & (side * body.piece_x > reach) & (p[:, 2] > body.z0 + 0.3 * body.height)
    arm = (side * p[:, 0] > 0.0) & ((above & outside & (~body.in_torso | shoulder_zone)) | hanging)
    points = p[arm]
    if len(points) < 50:
        raise ValueError(f"found no {'left' if side > 0 else 'right'} arm")

    # The axis through the centroids of slabs across the arm.
    centre, d = _line_fit(points)
    if side * d[0] < 0.0:
        d = -d
    t = (points - centre) @ d
    edges = np.linspace(t.min(), t.max(), 41)
    slab = np.clip(np.searchsorted(edges, t) - 1, 0, 39)
    centroids, weights = [], []
    for k in range(40):
        members = points[slab == k]
        if len(members) >= 5:
            centroids.append(members.mean(axis=0))
            weights.append(float(len(members)))
    centre, d = _line_fit(np.array(centroids), np.array(weights))
    if side * d[0] < 0.0:
        d = -d
    t = (points - centre) @ d
    radial = np.linalg.norm((points - centre) - t[:, None] * d, axis=1)
    near_body = t < t.min() + 0.3 * (t.max() - t.min())
    radius = float(np.median(radial[near_body]))

    # The shoulder joint sits above the chest's side, an arm's radius below the top of the
    # shoulder: the point of the upper arm's axis nearest there. (The upper arm's own axis: the
    # elbow may be bent.)
    anchor = np.array([side * chest, centre[1], shoulder_top - radius])
    t_tip = float(t.max())
    step = 0.015 * body.height

    def slab_centre(at: float) -> Array:
        members = points[np.abs(t - at) < step]
        return members.mean(axis=0) if len(members) >= 5 else centre + at * d

    def upper_axis(t_shoulder: float, t_elbow: float) -> tuple[Array, Array]:
        # Only the outer part: by the body the arm's surface is cut off where it joins the torso.
        stops = np.arange(max(float(t.min()), t_shoulder + 0.3 * (t_elbow - t_shoulder)), t_elbow - step, step)
        if len(stops) < 3:
            return centre, d
        return _line_fit(np.array([slab_centre(float(at)) for at in stops]))

    t_shoulder = float((anchor - centre) @ d)
    shoulder = centre + t_shoulder * d
    for _ in range(2):
        c, u = upper_axis(t_shoulder, t_shoulder + _ELBOW * (t_tip - t_shoulder))
        shoulder = c + float((anchor - c) @ u) * u
        t_shoulder = float((shoulder - centre) @ d)
    if t_tip - t_shoulder < 0.1 * body.height:
        raise ValueError(f"the {'left' if side > 0 else 'right'} arm is too short: is it held "
                         "away from the body?")

    s = "l" if side > 0 else "r"
    tip = centre + t_tip * d
    return {f"shoulder_{s}": body.world(*shoulder),
            f"elbow_{s}": body.world(*slab_centre(t_shoulder + _ELBOW * (t_tip - t_shoulder))),
            f"wrist_{s}": body.world(*slab_centre(t_shoulder + _WRIST * (t_tip - t_shoulder))),
            f"hand_tip_{s}": body.world(*tip)}


def _leg(body: _Body, side: float, crotch: int) -> dict[str, Vector]:
    p = body.p
    crotch_z = body.z(crotch)
    torso = body.torso(crotch)
    assert torso is not None
    reach = 1.2 * torso.half_width
    ankle_z = body.z0 + _ANKLE_HEIGHT * body.height
    centres, zs, radii = [], [], []
    for i in range(body.index(body.z0 + 0.1 * body.height), crotch - 1):
        # Not across the midline: a skirt's ring around the legs.
        legs = [q for q in body.slices[i] if side * q.centre[0] > 0.0 and abs(q.centre[0]) < reach
                and not q.x_min < 0.0 < q.x_max]
        if not legs:
            continue
        leg = max(legs, key=lambda q: len(q.points))
        centres.append(leg.centre)
        zs.append(body.z(i))
        radii.append(float(np.median(np.linalg.norm(p[leg.points, :2] - leg.centre, axis=1))))
    if len(zs) < 5:
        raise ValueError(f"found no {'left' if side > 0 else 'right'} leg")
    z = np.array(zs)
    xy = np.array(centres)
    top = z > z.max() - 0.15 * (z.max() - z.min())
    thigh = float(np.median(np.array(radii)[top]))
    hip_z = crotch_z + _HIP_ABOVE_CROTCH * thigh
    knee_z = hip_z + _KNEE * (ankle_z - hip_z)
    gap = 0.03 * body.height

    def axis(lo: float, hi: float) -> Callable[[float], Array]:
        """The leg's axis fitted between two heights (the whole leg with too few slices)."""
        use = (z >= lo) & (z <= hi)
        fit = np.polyfit(z[use], xy[use], 1) if use.sum() >= 3 else np.polyfit(z, xy, 1)  # x(z), y(z)
        return lambda at: np.array([fit[0, 0] * at + fit[1, 0], fit[0, 1] * at + fit[1, 1], at])

    # Thigh and shin separately: the knee may be bent.
    thigh_axis, shin_axis = axis(knee_z + gap, crotch_z), axis(ankle_z + gap, knee_z - gap)
    hip, ankle = thigh_axis(hip_z), shin_axis(ankle_z)
    knee = (thigh_axis(knee_z) + shin_axis(knee_z)) / 2.0

    s = "l" if side > 0 else "r"
    return {f"hip_{s}": body.world(*hip), f"knee_{s}": body.world(*knee), f"ankle_{s}": body.world(*ankle),
            **_foot(body, side, p[(p[:, 2] < ankle_z) & (side * p[:, 0] > 0.0)])}


def _foot(body: _Body, side: float, foot: Array) -> dict[str, Vector]:
    """The ball and the toe of a foot, given its points: everything on its side below the ankle."""
    if len(foot) < 20:
        raise ValueError(f"found no {'left' if side > 0 else 'right'} foot")
    heel, toe_y = float(foot[:, 1].min()), float(foot[:, 1].max())
    front = foot[foot[:, 1] > toe_y - 0.02 * body.height]
    ball_y = heel + _BALL * (toe_y - heel)
    across = foot[np.abs(foot[:, 1] - ball_y) < 0.02 * body.height]
    ball_x = float(across[:, 0].mean()) if len(across) else float(front[:, 0].mean())
    floor = body.z0 + 0.4 * _ANKLE_HEIGHT * body.height
    s = "l" if side > 0 else "r"
    return {f"ball_{s}": body.world(ball_x, ball_y, floor),
            f"toe_{s}": body.world(float(front[:, 0].mean()), toe_y, floor)}


@returns(*MARKERS)
def markers_from_mesh(
    obj: bpy.types.Object,
    *,
    forward: Sequence[float] = (0.0, -1.0, 0.0),
    samples: int = 150_000,
    seed: int = 0,
) -> dict[str, Vector]:
    """
    Find body markers (joint positions) on a humanoid mesh, for ``build_rig``.

    The character stands upright (world +Z up) on its lowest point, faces ``forward``, holds
    its arms away from the body (A-pose or T-pose) and stands with its legs apart below the
    crotch. A skirt or dress is seen through when the legs show below its hem, even one wider
    than the shoulders. Robes to the ground, capes, hair hanging beside the arms or props joined
    to the body confuse it (hair taken for an arm, putting a shoulder above the neck, raises):
    give it the body mesh alone. Modifiers are applied; the object's transform is used.

    :param forward: The way the character faces (world; made horizontal).
    :param samples: Surface points sampled at least (more for a large surface, as wide clothes have; deterministic per
        seed).
    :param seed: Seed of the surface sampling.
    :return: World positions for ``MARKERS`` (``_l`` is the character's left).
    :raises TypeError: If ``obj`` is not a mesh object.
    :raises ValueError: If the mesh has no faces, ``forward`` is vertical, or the body's parts
        (legs, crotch, armpits, arms, neck) cannot be found or a shoulder comes out above the
        neck; the message says which. ``guess_markers`` then goes by what clothes leave free.
    """
    return _found(_body(obj, forward, samples, seed))


def _body(obj: bpy.types.Object, forward: Sequence[float], samples: int, seed: int) -> _Body:
    """The arguments of ``markers_from_mesh``, checked, as a sampled body."""
    if not isinstance(obj.data, bpy.types.Mesh):
        raise TypeError(f"{obj.name!r} is not a mesh object (type {obj.type})")
    f = np.array([float(forward[0]), float(forward[1]), 0.0])
    if float(np.linalg.norm(f)) < 1e-6:
        raise ValueError(f"forward must not be vertical, not {tuple(forward)}")
    if samples < 1000:
        raise ValueError(f"samples must be at least 1000, not {samples}")
    return _Body(_surface_samples(obj, samples, seed), f / np.linalg.norm(f))


def _found(body: _Body) -> dict[str, Vector]:
    """``markers_from_mesh`` on a sampled body."""
    crotch = _crotch(body)
    if body.z(crotch) < body.z0 + 0.3 * body.height:
        raise ValueError("the legs join below 30% of the height: they must stand apart from the "
                         "crotch down")
    armpit = _armpit(body, crotch)
    below = range(max(crotch + 1, armpit - int(0.06 * _SLICES)), armpit)
    chest = float(np.median([t.half_width for i in below if (t := body.torso(i)) is not None]))
    neck = _neck(body, armpit)
    shoulder_top = _shoulder_top(body, armpit, chest)

    markers: dict[str, Vector] = {}
    for side in (1.0, -1.0):
        markers.update(_arm(body, side, crotch, armpit, chest, shoulder_top))
        markers.update(_leg(body, side, crotch))

    neck_piece = body.torso(neck)
    assert neck_piece is not None
    markers["neck"] = body.world(float(neck_piece.centre[0]), float(neck_piece.centre[1]), body.z(neck))
    for s, name in (("l", "left"), ("r", "right")):
        if markers[f"shoulder_{s}"].z > markers["neck"].z:
            raise ValueError(f"the {name} shoulder came out above the neck: long hair (or a cape, or clothing) "
                             "beside the arm was taken for it; give markers_from_mesh the body mesh alone")
    chest_piece = body.torso(body.index(body.z(armpit) - 0.03 * body.height))
    assert chest_piece is not None
    markers["chest"] = body.world(float(chest_piece.centre[0]), float(chest_piece.centre[1]),
                                  body.z(armpit) - 0.03 * body.height)
    return _finished(body, markers, body.z(neck), float(neck_piece.centre[1]))


def _finished(body: _Body, markers: dict[str, Vector], neck_z: float, neck_y: float) -> dict[str, Vector]:
    """The markers that follow from the others, added: the head's, the pelvis and the ground."""
    top = body.p[body.p[:, 2] >= body.z1 - 0.01 * body.height]
    markers["head_top"] = body.world(float(top[:, 0].mean()), float(top[:, 1].mean()), body.z1)
    chin_z = neck_z + _CHIN * (body.z1 - neck_z)
    head = body.torso(body.index(chin_z))
    markers["chin"] = body.world(0.0, float(body.p[head.points, 1].max()) if head is not None else neck_y, chin_z)
    pelvis = markers["pelvis"] = (markers["hip_l"] + markers["hip_r"]) / 2.0
    markers["ground"] = Vector((pelvis.x, pelvis.y, body.z0))
    return {name: markers[name] for name in MARKERS}
