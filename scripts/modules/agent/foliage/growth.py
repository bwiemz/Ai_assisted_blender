# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Tree growth from rules, in the manner of Weber and Penn's "Creation and Rendering of Realistic
Trees" (1995) and SpeedTree: levels of branches, each growing children along it with a
phyllotaxis turn, bent by tropisms, shaped by a crown envelope, with radii from the pipe model
(Leonardo da Vinci's rule: a branch's cross-section carries on into its children).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Final

import numpy as np
import numpy.typing as npt

from .._numbers import as_float, finite, number, shown

__all__ = (
    "CROWN_SHAPES",
    "LEAF_KINDS",
    "SPECIES",
    "Branch",
    "Leaves",
    "Level",
    "Skeleton",
    "Species",
    "grow",
)

F64 = npt.NDArray[np.float64]
#: One vector, as plain floats: numpy costs microseconds a call, and a tree takes a million of these.
_Vec = tuple[float, float, float]
I64 = npt.NDArray[np.int64]

#: Crown envelopes: how long the trunk's branches are by their height in the crown.
CROWN_SHAPES: tuple[str, ...] = ("CONE", "SPHERE", "CYLINDER", "FLAME", "INVERSE_CONE")
#: ``CARD``: one quad per leaf along the twigs. ``CLUSTER``: crossed quads, each a clump of
#: leaves (or blossom, or needles), near the twig tips: the anime-tree look.
LEAF_KINDS: tuple[str, ...] = ("CARD", "CLUSTER")

_UP: Final[_Vec] = (0.0, 0.0, 1.0)
_ACROSS: Final[_Vec] = (1.0, 0.0, 0.0)
_MAX_BRANCHES = 50_000  # about 20 s of growth
_MAX_LEAVES = 200_000  # about 8 s of placing


@dataclass(frozen=True)
class Level:
    """
    One level of branches: the trunk is level 0, the branches on it level 1, and so on.

    :ivar length: Level 0: share of the tree's height. Others: share of the parent's length (for
        the trunk's branches, at the crown envelope's widest; see ``Species.crown_shape``).
    :ivar children: How many branches of the next level each branch of this level carries (the
        last level carries leaves instead).
    :ivar angle: Degrees between a branch and its parent where it forks (ignored for the trunk).
    :ivar angle_random: Random spread of ``angle``, in degrees (for the trunk: its lean).
    :ivar segments: Segments along each branch (points - 1).
    :ivar children_start: Where along each branch its children begin, 0 to 1 (the trunk: the
        crown's base).
    :ivar wobble: Random turn per segment, in degrees: how crooked the branches grow.
    :ivar ribbon_width: Above 0, the level's branches are flat ribbons this wide at the base, in
        metres, tapering to a point (grass blades, fronds) instead of round tubes.
    """

    length: float = 1.0
    children: int = 0
    angle: float = 45.0
    angle_random: float = 10.0
    segments: int = 6
    children_start: float = 0.0
    wobble: float = 4.0
    ribbon_width: float = 0.0

    def __post_init__(self) -> None:
        if not (finite(self.length) and self.length > 0.0):
            raise ValueError(f"Level.length must be above 0, not {shown(self.length)}")
        if not 0 <= self.children <= 1000:
            raise ValueError(f"Level.children must be 0 to 1000, not {self.children}")
        if not 1 <= self.segments <= 64:
            raise ValueError(f"Level.segments must be 1 to 64, not {self.segments}")
        if not 0.0 <= self.children_start < 1.0:
            raise ValueError(f"Level.children_start must be at least 0 and below 1, not {self.children_start}")
        for name in ("angle", "angle_random", "wobble"):
            value = as_float(getattr(self, name))
            if not (finite(value) and 0.0 <= value <= 180.0):
                raise ValueError(f"Level.{name} must be 0 to 180 degrees, not {shown(getattr(self, name))}")
        if not (finite(self.ribbon_width) and self.ribbon_width >= 0.0):
            raise ValueError(f"Level.ribbon_width must be 0 or more metres, not {shown(self.ribbon_width)}")


@dataclass(frozen=True)
class Species:
    """
    Growth rules of a kind of tree or plant.

    :ivar levels: The branch levels, trunk first (1 to 6).
    :ivar phyllotaxis: Degrees each child turns around its parent from the last (137.5: the
        golden angle, as most plants space theirs).
    :ivar gravitropism: How strongly branches turn toward vertical as they grow: above 0 up
        (shoots), below 0 down (weeping, drooping); -1 to 1.
    :ivar phototropism: How strongly branches turn outward, away from the trunk, toward the light
        at the crown's edge; 0 to 1.
    :ivar apical_dominance: 0 to 1: how much a branch's leader outgrows its children. A child
        near a parent's tip is shorter by this share than one at the base (the trunk's own
        branches follow ``crown_shape`` instead).
    :ivar radius_exponent: Pipe-model exponent ``e``: a parent's radius r below a fork and its
        continuation and children's radii satisfy ``r^e = sum(r_i^e)``; 2 is da Vinci's rule
        (areas add up), real trees measure 1.8 to 2.8.
    :ivar tip_radius: Radius of the finest twigs at their tips, in metres; with the pipe model,
        it sets every other radius.
    :ivar crown_shape: One of ``CROWN_SHAPES``: the envelope of the trunk's branches.
    :ivar crown_width: The crown's radius at its widest, as a share of the height (the envelope
        ``prune`` cuts to).
    :ivar prune: 0 to 1: how far branches that leave the crown envelope are cut back toward it.
    :ivar leaf_size: Leaf (or cluster) length in metres.
    :ivar leaf_aspect: Leaf width over length.
    :ivar leaves_per_twig: Leaves (cards) or clusters on each branch of the last level.
    :ivar leaf_kind: One of ``LEAF_KINDS``.
    :ivar default_height: Height ``grow`` uses when given none, in metres.
    """

    name: str
    levels: tuple[Level, ...]
    phyllotaxis: float = 137.5
    gravitropism: float = 0.0
    phototropism: float = 0.0
    apical_dominance: float = 0.5
    radius_exponent: float = 2.0
    tip_radius: float = 0.003
    crown_shape: str = "SPHERE"
    crown_width: float = 0.35
    prune: float = 0.0
    leaf_size: float = 0.12
    leaf_aspect: float = 0.6
    leaves_per_twig: int = 8
    leaf_kind: str = "CARD"
    default_height: float = 8.0

    def __post_init__(self) -> None:
        if not 1 <= len(self.levels) <= 6:
            raise ValueError(f"a species needs 1 to 6 levels, not {len(self.levels)}")
        if self.crown_shape not in CROWN_SHAPES:
            raise ValueError(f"unknown crown_shape {self.crown_shape!r} (shapes: {', '.join(CROWN_SHAPES)})")
        if self.leaf_kind not in LEAF_KINDS:
            raise ValueError(f"unknown leaf_kind {self.leaf_kind!r} (kinds: {', '.join(LEAF_KINDS)})")
        ranges = {
            "phyllotaxis": (0.0, 360.0), "gravitropism": (-1.0, 1.0), "phototropism": (0.0, 1.0),
            "apical_dominance": (0.0, 1.0), "radius_exponent": (1.0, 4.0), "prune": (0.0, 1.0),
            "crown_width": (0.01, 10.0), "leaf_aspect": (0.01, 10.0),
        }
        for name, (low, high) in ranges.items():
            value = as_float(getattr(self, name))
            if not (finite(value) and low <= value <= high):
                raise ValueError(f"Species.{name} must be {low} to {high}, not {shown(getattr(self, name))}")
        for name in ("tip_radius", "leaf_size", "default_height"):
            value = as_float(getattr(self, name))
            if not (finite(value) and value > 0.0):
                raise ValueError(f"Species.{name} must be above 0 metres, not {shown(getattr(self, name))}")
        if not 0 <= self.leaves_per_twig <= 1000:
            raise ValueError(f"Species.leaves_per_twig must be 0 to 1000, not {self.leaves_per_twig}")


@dataclass(frozen=True, eq=False)
class Branch:
    """
    One branch: a polyline from its base (on its parent's axis) to its tip.

    :ivar points: (N, 3) positions in metres, evenly spaced along the branch.
    :ivar radii: (N,) radius at each point (a ribbon's half width).
    :ivar level: 0 for the trunk.
    :ivar parent: Index of the parent branch in ``Skeleton.branches``; -1 for the trunk.
    :ivar parent_t: Where on the parent it forks, 0 (base) to 1 (tip), by length.
    :ivar ribbon_width: Above 0 for a flat ribbon (its base width).
    """

    points: F64
    radii: F64
    level: int
    parent: int
    parent_t: float
    ribbon_width: float = 0.0

    @property
    def length(self) -> float:
        """Length along the polyline, in metres."""
        return float(np.linalg.norm(np.diff(self.points, axis=0), axis=1).sum())


@dataclass(frozen=True, eq=False)
class Leaves:
    """
    Leaves (or clusters) as arrays, one row each.

    :ivar positions: (M, 3) where each leaf's stalk meets its twig (a cluster's base).
    :ivar axes: (M, 3) unit vectors from base to tip.
    :ivar normals: (M, 3) unit normals of the leaf's face.
    :ivar sizes: (M,) lengths in metres.
    :ivar widths: (M,) widths in metres.
    :ivar branch: (M,) index of the twig each hangs on.
    :ivar t: (M,) where on the twig, 0 to 1.
    """

    positions: F64
    axes: F64
    normals: F64
    sizes: F64
    widths: F64
    branch: I64
    t: F64

    def __len__(self) -> int:
        return int(self.positions.shape[0])


@dataclass(frozen=True, eq=False)
class Skeleton:
    """
    A grown tree: branches in growth order (every parent before its children) and leaves.

    :ivar crown_center: Centre of the leaves' (or twig tips') bounding box.
    :ivar crown_radii: Its half extents: the ellipsoid crown normals are made from.
    """

    species: Species
    height: float
    seed: int
    branches: tuple[Branch, ...]
    leaves: Leaves
    crown_center: F64 = field(default_factory=lambda: np.zeros(3))
    crown_radii: F64 = field(default_factory=lambda: np.ones(3))

    def children(self, index: int) -> list[int]:
        """Indices of the branches growing on branch ``index``."""
        return [i for i, b in enumerate(self.branches) if b.parent == index]


# --------------------------------------------------------------------------------------------
# Helpers


def _unit(x: float, y: float, z: float) -> _Vec:
    length = math.sqrt(x * x + y * y + z * z)
    return (x / length, y / length, z / length) if length > 1e-12 else _ACROSS


def _dot(a: _Vec, b: _Vec) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross(a: _Vec, b: _Vec) -> _Vec:
    return a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]


def _perpendicular(direction: _Vec, reference: _Vec) -> _Vec:
    """A unit vector perpendicular to ``direction``, as near ``reference`` as possible."""
    dx, dy, dz = direction
    along = _dot(direction, reference)
    x, y, z = reference[0] - dx * along, reference[1] - dy * along, reference[2] - dz * along
    if x * x + y * y + z * z < 1e-12:
        fallback = _ACROSS if abs(dx) < 0.9 else (0.0, 1.0, 0.0)
        along = _dot(direction, fallback)
        x, y, z = fallback[0] - dx * along, fallback[1] - dy * along, fallback[2] - dz * along
    return _unit(x, y, z)


def _rotate(v: _Vec, axis: _Vec, degrees: float) -> _Vec:
    """``v`` turned about the unit ``axis`` (Rodrigues)."""
    angle = math.radians(degrees)
    c, s = math.cos(angle), math.sin(angle)
    along = _dot(axis, v) * (1.0 - c)
    x, y, z = _cross(axis, v)
    return v[0] * c + x * s + axis[0] * along, v[1] * c + y * s + axis[1] * along, v[2] * c + z * s + axis[2] * along


def crown_ratio(shape: str, position: float) -> float:
    """
    Branch length factor at ``position`` (0 the crown's base, 1 its top) for a crown shape
    (Weber and Penn's shape ratios).
    """
    p = min(max(position, 0.0), 1.0)
    if shape == "CONE":
        return 0.2 + 0.8 * (1.0 - p)
    if shape == "SPHERE":
        return 0.2 + 0.8 * math.sin(math.pi * p)
    if shape == "CYLINDER":
        return 1.0
    if shape == "FLAME":
        return p / 0.7 if p <= 0.7 else (1.0 - p) / 0.3
    return 0.2 + 0.8 * p  # INVERSE_CONE


def _sample(points: list[_Vec], t: float) -> tuple[_Vec, _Vec]:
    """Position and unit tangent at ``t`` (0..1 by point index: the points are evenly spaced)."""
    segments = len(points) - 1
    x = min(max(t, 0.0), 1.0) * segments
    i = min(int(x), segments - 1)
    f = x - i
    g = 1.0 - f
    (ax, ay, az), (bx, by, bz) = points[i], points[i + 1]
    return (ax * g + bx * f, ay * g + by * f, az * g + bz * f), _unit(bx - ax, by - ay, bz - az)


def _truncate(path: list[_Vec], keep: float) -> list[_Vec]:
    """The polyline cut to the first ``keep`` (0..1) of its length, resampled to as many points."""
    points = np.array(path)
    lengths = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))))
    wanted = np.linspace(0.0, lengths[-1] * keep, len(points))
    x, y, z = (np.interp(wanted, lengths, points[:, axis]).tolist() for axis in range(3))
    return list(zip(x, y, z, strict=True))


# --------------------------------------------------------------------------------------------
# Growth


@dataclass
class _Growing:
    points: list[_Vec]
    level: int
    parent: int
    parent_t: float


class _Grower:
    def __init__(self, species: Species, height: float, seed: int) -> None:
        self.species: Species = species
        self.height: float = height
        self.rng: np.random.Generator = np.random.default_rng(seed)
        self.branches: list[_Growing] = []
        self.crown_base: float = species.levels[0].children_start * species.levels[0].length * height
        self.crown_top: float = height

    def envelope(self, z: float) -> float:
        """The crown envelope's radius at height ``z``."""
        span = max(self.crown_top - self.crown_base, 1e-6)
        ratio = crown_ratio(self.species.crown_shape, (z - self.crown_base) / span)
        return self.species.crown_width * self.height * max(ratio, 0.05)

    def vector(self) -> _Vec:
        """Three normally distributed numbers."""
        x, y, z = self.rng.normal(size=3).tolist()
        return x, y, z

    def grow_branch(self, origin: _Vec, direction: _Vec, length: float, level: int) -> list[_Vec]:
        settings = self.species.levels[level]
        step = length / settings.segments
        rise, spread = self.species.gravitropism / settings.segments, self.species.phototropism / settings.segments
        points = [origin]
        x, y, z = origin
        d = _unit(*direction)
        for _ in range(settings.segments):
            if level > 0:
                dx, dy, dz = d
                out = math.hypot(x, y)
                if out > 1e-6:
                    dx, dy = dx + x / out * spread, dy + y / out * spread
                d = _unit(dx, dy, dz + rise)
            if settings.wobble > 0.0:
                axis = _perpendicular(d, self.vector())
                d = _unit(*_rotate(d, axis, float(self.rng.normal()) * settings.wobble))
            x, y, z = x + d[0] * step, y + d[1] * step, z + d[2] * step
            if z < 0.0:  # branches rest on the ground rather than go into it
                z = 0.0
                d = _unit(d[0], d[1], 0.0)
            points.append((x, y, z))
        return points

    def prune(self, points: list[_Vec]) -> list[_Vec]:
        """Cut a branch that leaves the crown envelope back toward it by ``Species.prune``."""
        if self.species.prune <= 0.0:
            return points
        outside = next((i for i, (x, y, z) in enumerate(points) if math.hypot(x, y) > self.envelope(z)), None)
        if outside is None:
            return points
        # A branch that starts outside (a child forking off a parent's overshooting tip) is cut too.
        inside_share = max(outside - 0.5, 0.0) / (len(points) - 1)
        keep = 1.0 - self.species.prune * (1.0 - inside_share)
        return _truncate(points, max(keep, 0.15))

    def grow_children(self, index: int) -> None:
        parent = self.branches[index]
        levels = self.species.levels
        settings = levels[parent.level]
        if parent.level + 1 >= len(levels) or settings.children == 0:
            return
        child = levels[parent.level + 1]
        parent_length = sum(math.dist(a, b) for a, b in zip(parent.points, parent.points[1:], strict=False))
        phase = float(self.rng.uniform(0.0, 360.0))
        count = settings.children
        for k in range(count):
            span = 1.0 - settings.children_start
            jitter = float(self.rng.uniform(-0.4, 0.4))
            t = min(max(settings.children_start + span * (k + 0.5 + jitter) / count, settings.children_start), 0.97)
            position, tangent = _sample(parent.points, t)
            phase += self.species.phyllotaxis + float(self.rng.normal()) * 8.0
            reference = _perpendicular(tangent, _UP if abs(tangent[2]) < 0.95 else _ACROSS)
            around = _rotate(reference, tangent, phase)
            angle = child.angle + float(self.rng.normal()) * child.angle_random
            axis = _unit(*_cross(tangent, around))
            direction = _rotate(tangent, axis, angle)
            if parent.level == 0:
                position_in_crown = (t - settings.children_start) / max(span, 1e-6)
                length = parent_length * child.length * crown_ratio(self.species.crown_shape, position_in_crown)
            else:
                length = parent_length * child.length * (1.0 - self.species.apical_dominance * t)
            length *= min(max(1.0 + 0.15 * float(self.rng.normal()), 0.6), 1.4)
            if length < 1e-3 * self.height:
                continue
            points = self.prune(self.grow_branch(position, direction, length, parent.level + 1))
            self.branches.append(_Growing(points, parent.level + 1, index, t))

    def grow(self) -> None:
        trunk = self.species.levels[0]
        lean = _rotate(_UP, _perpendicular(_UP, self.vector()), float(self.rng.normal()) * trunk.angle_random)
        self.branches.append(_Growing(self.grow_branch((0.0, 0.0, 0.0), lean, self.height * trunk.length, 0), 0, -1, 0.0))
        index = 0
        while index < len(self.branches):  # breadth first: parents before children
            self.grow_children(index)
            index += 1


def _radii(species: Species, grown: list[_Growing]) -> list[F64]:
    """
    Pipe-model radii: a branch's cross-section (``r^e``) at a point is its own tip's plus that
    of every child forking beyond the point, so ``r^e`` before a fork equals ``r^e`` after it
    plus the child's base. A branch's own share grows from the tip to twice at its base, so
    twigs taper too.
    """
    e = species.radius_exponent
    tip = species.tip_radius ** e
    base_area = [0.0] * len(grown)
    radii: list[F64] = [np.zeros(0)] * len(grown)
    children: list[list[int]] = [[] for _ in grown]
    for i, b in enumerate(grown):
        if b.parent >= 0:
            children[b.parent].append(i)
    places: dict[int, F64] = {}  # by point count: each point's place along its branch, 0 to 1
    for i in range(len(grown) - 1, -1, -1):  # children come after parents
        b = grown[i]
        n = len(b.points)
        t = places.setdefault(n, np.linspace(0.0, 1.0, n))
        ribbon = species.levels[b.level].ribbon_width
        if ribbon > 0.0:
            radii[i] = 0.5 * ribbon * (1.0 - 0.85 * t)
            base_area[i] = float(radii[i][0] ** e)
            continue
        area = tip * (2.0 - t)
        if children[i]:  # every point up to the fork carries the child's pipes
            forks = np.array([grown[c].parent_t for c in children[i]])
            area = area + (t[:, None] <= forks) @ np.array([base_area[c] for c in children[i]])
        radii[i] = area ** (1.0 / e)
        base_area[i] = float(area[0])
    return radii


def _leaves(species: Species, grower: _Grower, radii: list[F64], center: F64) -> Leaves:
    rng = grower.rng
    rows: list[tuple[_Vec, _Vec, _Vec, float, float, int, float]] = []
    cx, cy, cz = center.tolist()
    last = len(species.levels) - 1
    count = species.leaves_per_twig
    for index, b in enumerate(grower.branches):
        if b.level != last or count == 0 or species.levels[last].ribbon_width > 0.0:
            continue
        phase = float(rng.uniform(0.0, 360.0))
        thickness: list[float] = radii[index].tolist()
        for k in range(count):
            if species.leaf_kind == "CLUSTER":
                t = 1.0 if k == 0 else min(max(1.0 - 0.45 * (k + float(rng.uniform(-0.3, 0.3))) / count, 0.4), 1.0)
            else:
                t = min(max(0.25 + 0.75 * (k + 0.5 + float(rng.uniform(-0.3, 0.3))) / count, 0.2), 1.0)
            position, tangent = _sample(b.points, t)
            (x, y, z), (tx, ty, tz) = position, tangent
            phase += species.phyllotaxis
            side = _rotate(_perpendicular(tangent, _UP), tangent, phase)
            sx, sy, sz = side
            size = species.leaf_size * min(max(1.0 + 0.2 * float(rng.normal()), 0.6), 1.4)
            if species.leaf_kind == "CLUSTER":
                # A clump centred on the twig, facing out of the crown.
                ox, oy, oz = _unit(x - cx, y - cy, z - cz)
                axis = _unit(0.6 * ox + 0.4 * tx + 0.3 * sx, 0.6 * oy + 0.4 * ty + 0.3 * sy, 0.6 * oz + 0.4 * tz + 0.3 * sz)
                back = -0.5 * size
                base = (x + axis[0] * back, y + axis[1] * back, z + axis[2] * back)
            else:
                # A leaf on a short stalk, angled off the twig, drooping a little.
                axis = _unit(sx + 0.8 * tx, sy + 0.8 * ty, sz + 0.8 * tz - 0.25)
                at = t * (len(thickness) - 1)
                i = min(int(at), len(thickness) - 2)
                r = thickness[i] + (thickness[i + 1] - thickness[i]) * (at - i)
                base = (x + sx * r, y + sy * r, z + sz * r)
            normal = _perpendicular(axis, _UP if abs(axis[2]) < 0.97 else side)
            rows.append((base, axis, normal, size, size * species.leaf_aspect, index, t))
    if not rows:
        empty = np.zeros((0, 3))
        return Leaves(empty, empty.copy(), empty.copy(), np.zeros(0), np.zeros(0), np.zeros(0, dtype=np.int64),
                      np.zeros(0))
    return Leaves(
        positions=np.array([r[0] for r in rows]),
        axes=np.array([r[1] for r in rows]),
        normals=np.array([r[2] for r in rows]),
        sizes=np.array([r[3] for r in rows]),
        widths=np.array([r[4] for r in rows]),
        branch=np.array([r[5] for r in rows], dtype=np.int64),
        t=np.array([r[6] for r in rows]),
    )


def grow(species: Species, *, height: float | None = None, seed: int = 0) -> Skeleton:
    """
    Grow a tree's skeleton from ``species``' rules: the trunk from the origin up +Z, each level's
    branches along their parent with the phyllotaxis turn, bent by tropisms and wobble, cut to
    the crown by ``prune``, radii from the pipe model, and leaves on the last level.

    :param height: Trunk length in metres (the tree's height, give or take its lean and crown);
        None for ``species.default_height``.
    :param seed: Random seed: the same seed and species give the same tree.
    :raises ValueError: For a height that is not positive, or a species that could grow more
        than 50,000 branches or 200,000 leaves (counting every child its levels ask for).
    """
    height = species.default_height if height is None else number(height, "height", low=0.0, above=True)
    if not (finite(height) and height > 0.0):
        raise ValueError(f"height must be above 0 metres, not {shown(height)}")
    branches, per_level = 1, 1
    for level in species.levels[:-1]:
        per_level *= level.children
        branches += per_level
    if branches > _MAX_BRANCHES:
        raise ValueError(f"the species could grow {branches} branches, more than {_MAX_BRANCHES}: fewer children")
    if per_level * species.leaves_per_twig > _MAX_LEAVES:
        raise ValueError(f"the species could grow {per_level * species.leaves_per_twig} leaves, more than "
                         f"{_MAX_LEAVES}: fewer leaves_per_twig")
    grower = _Grower(species, height, seed)
    grower.grow()
    radii = _radii(species, grower.branches)
    tips = np.array([b.points[-1] for b in grower.branches if b.level == len(species.levels) - 1]
                    or [b.points[-1] for b in grower.branches])
    center = (tips.min(axis=0) + tips.max(axis=0)) * 0.5
    leaves = _leaves(species, grower, radii, center)
    cloud = leaves.positions if len(leaves) else tips
    low, high = cloud.min(axis=0), cloud.max(axis=0)
    branches = tuple(Branch(points=np.array(b.points), radii=r, level=b.level, parent=b.parent, parent_t=b.parent_t,
                            ribbon_width=species.levels[b.level].ribbon_width)
                     for b, r in zip(grower.branches, radii, strict=True))
    return Skeleton(species=species, height=height, seed=seed, branches=branches, leaves=leaves,
                    crown_center=(low + high) * 0.5, crown_radii=np.maximum((high - low) * 0.55, 1e-3))


# --------------------------------------------------------------------------------------------
# Species

SPECIES: dict[str, Species] = {
    "broadleaf": Species(
        name="broadleaf",
        levels=(
            Level(length=1.0, children=26, angle_random=3.0, segments=10, children_start=0.35, wobble=3.0),
            Level(length=0.5, children=9, angle=55.0, angle_random=12.0, segments=7, children_start=0.2, wobble=6.0),
            Level(length=0.45, children=6, angle=45.0, angle_random=12.0, segments=5, children_start=0.15,
                  wobble=8.0),
            Level(length=0.5, angle=40.0, angle_random=15.0, segments=3, wobble=10.0),
        ),
        gravitropism=0.15, phototropism=0.2, apical_dominance=0.5, tip_radius=0.004, crown_shape="SPHERE",
        crown_width=0.38, prune=0.4, leaf_size=0.14, leaves_per_twig=8, leaf_kind="CARD", default_height=9.0,
    ),
    "conifer": Species(
        name="conifer",
        levels=(
            Level(length=1.0, children=44, angle_random=1.5, segments=14, children_start=0.12, wobble=1.5),
            Level(length=0.3, children=8, angle=85.0, angle_random=8.0, segments=5, children_start=0.15, wobble=4.0),
            Level(length=0.35, angle=50.0, angle_random=10.0, segments=3, wobble=6.0),
        ),
        gravitropism=-0.25, phototropism=0.05, apical_dominance=0.7, tip_radius=0.003, crown_shape="CONE",
        crown_width=0.28, prune=0.3, leaf_size=0.35, leaves_per_twig=2, leaf_kind="CLUSTER", default_height=14.0,
    ),
    "sakura": Species(
        name="sakura",
        levels=(
            Level(length=0.55, children=7, angle_random=5.0, segments=8, children_start=0.5, wobble=6.0),
            Level(length=0.85, children=9, angle=40.0, angle_random=12.0, segments=8, children_start=0.2,
                  wobble=8.0),
            Level(length=0.45, children=6, angle=45.0, angle_random=15.0, segments=5, children_start=0.15,
                  wobble=10.0),
            Level(length=0.4, angle=40.0, angle_random=15.0, segments=3, wobble=12.0),
        ),
        gravitropism=-0.1, phototropism=0.35, apical_dominance=0.3, tip_radius=0.004, crown_shape="SPHERE",
        crown_width=0.55, prune=0.3, leaf_size=0.4, leaves_per_twig=2, leaf_kind="CLUSTER", default_height=7.0,
    ),
    "bush": Species(
        name="bush",
        levels=(
            Level(length=0.12, children=12, angle_random=0.0, segments=2, children_start=0.0, wobble=2.0),
            Level(length=6.0, children=7, angle=35.0, angle_random=15.0, segments=6, children_start=0.25,
                  wobble=8.0),
            Level(length=0.45, angle=45.0, angle_random=15.0, segments=3, wobble=10.0),
        ),
        gravitropism=0.1, phototropism=0.4, apical_dominance=0.4, tip_radius=0.0025, crown_shape="CYLINDER",
        crown_width=0.6, leaf_size=0.07, leaves_per_twig=10, leaf_kind="CARD", default_height=1.6,
    ),
    "grass_clump": Species(
        name="grass_clump",
        levels=(
            Level(length=0.03, children=28, angle_random=0.0, segments=1, children_start=0.0, wobble=0.0),
            Level(length=30.0, angle=18.0, angle_random=12.0, segments=5, wobble=6.0, ribbon_width=0.012),
        ),
        gravitropism=-0.35, phototropism=0.3, apical_dominance=0.0, tip_radius=0.002, crown_shape="CYLINDER",
        crown_width=1.0, leaves_per_twig=0, default_height=0.45,
    ),
}
