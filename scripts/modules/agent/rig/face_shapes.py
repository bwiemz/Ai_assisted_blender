# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
ARKit's 52 face blendshapes as shape keys on template heads (``agent.retopo.anime_head``, or a
head fitted from it with ``agent.retopo.fit_template``).

Every shape is a recipe sized by the head's own landmarks, so it suits a fitted head too:

- eyelids and lips: each eye or mouth hole border vertex gets a move (a blink brings the upper
  and lower lid edges together at the lower fifth of the eye), spread to the skin around the
  hole with a smooth falloff;
- the jaw: rotated about the axis through ``jaw_angle_L`` and ``jaw_angle_R``, each vertex by its
  share of the ``jaw`` group (weights smoothed over two rings);
- brows, cheeks and nose: smooth bumps placed and sized from the landmarks (so they do not
  depend on the mesh density); the jaw and lip groups are softened two rings outward.

"Left" is the character's own left (+X on the template), as in ARKit's face anchor.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import final

import bpy
import numpy as np
import numpy.typing as npt
from mathutils import kdtree

from ..retopo._common import edge_pairs, mesh_object, positions
from ..retopo.templates import LANDMARKS, TEMPLATE_ID

__all__ = (
    "ARKIT_52",
    "add_arkit_shapes",
)

Array = npt.NDArray[np.float64]
Indices = npt.NDArray[np.int64]

#: Apple's ARFaceAnchor.BlendShapeLocation names, in the order of Apple's documentation.
ARKIT_52: tuple[str, ...] = (
    "eyeBlinkLeft", "eyeLookDownLeft", "eyeLookInLeft", "eyeLookOutLeft", "eyeLookUpLeft",
    "eyeSquintLeft", "eyeWideLeft",
    "eyeBlinkRight", "eyeLookDownRight", "eyeLookInRight", "eyeLookOutRight", "eyeLookUpRight",
    "eyeSquintRight", "eyeWideRight",
    "jawForward", "jawLeft", "jawRight", "jawOpen",
    "mouthClose", "mouthFunnel", "mouthPucker", "mouthLeft", "mouthRight",
    "mouthSmileLeft", "mouthSmileRight", "mouthFrownLeft", "mouthFrownRight",
    "mouthDimpleLeft", "mouthDimpleRight", "mouthStretchLeft", "mouthStretchRight",
    "mouthRollLower", "mouthRollUpper", "mouthShrugLower", "mouthShrugUpper",
    "mouthPressLeft", "mouthPressRight", "mouthLowerDownLeft", "mouthLowerDownRight",
    "mouthUpperUpLeft", "mouthUpperUpRight",
    "browDownLeft", "browDownRight", "browInnerUp", "browOuterUpLeft", "browOuterUpRight",
    "cheekPuff", "cheekSquintLeft", "cheekSquintRight",
    "noseSneerLeft", "noseSneerRight",
    "tongueOut",
)

#: Jaw rotation of ``jawOpen``, radians.
_JAW_OPEN = math.radians(20.0)
#: Where a blink closes the eye: the fraction of the opening above the lower lid.
_BLINK_MEET = 0.2
#: Neighbour-average passes over vertex-group weights.
_GROUP_SMOOTHING = 2
#: Vertex groups the recipes read.
_GROUPS = ("eye_ring_L", "eye_ring_R", "mouth_ring", "jaw", "lip_lower")


def _smoothstep(x: Array) -> Array:
    t = np.clip(x, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _unit(v: Array) -> Array:
    return v / float(np.linalg.norm(v))


@dataclass(frozen=True)
class _Opening:
    """An eye or the mouth: its hole border in a 2D frame (``across``, up) around its centre."""
    border: Indices
    centre: Array
    across: Array    # unit: an eye's outward direction (away from the nose); the mouth's left
    s: Array         # border vertices along ``across``
    y: Array         # border vertices along up
    upper: npt.NDArray[np.bool_]
    upper_arc: tuple[Array, Array]  # (s ascending, y) of the upper border, corners included
    lower_arc: tuple[Array, Array]

    @property
    def s_min(self) -> float:
        return float(self.s.min())

    @property
    def s_max(self) -> float:
        return float(self.s.max())

    @property
    def width(self) -> float:
        return self.s_max - self.s_min

    def top(self, s: Array) -> Array:
        return np.interp(s, *self.upper_arc)

    def bottom(self, s: Array) -> Array:
        return np.interp(s, *self.lower_arc)

    @property
    def height(self) -> float:
        """The largest opening (upper minus lower border)."""
        return float((self.top(self.s) - self.bottom(self.s)).max())

    @property
    def bump(self) -> Array:
        """Per border vertex: 0 at the corners, 1 half way between them."""
        return np.sin(math.pi * np.clip((self.s - self.s_min) / self.width, 0.0, 1.0))


def _opening(co: Array, border: Indices, across: Array, up: Array) -> _Opening:
    points = co[border]
    centre = points.mean(axis=0)
    s = (points - centre) @ across
    y = (points - centre) @ up
    lo, hi = int(np.argmin(s)), int(np.argmax(s))
    chord = y[lo] + (y[hi] - y[lo]) * (s - s[lo]) / (s[hi] - s[lo])
    upper = y > chord
    upper[[lo, hi]] = False
    corners = np.zeros(len(s), dtype=bool)
    corners[[lo, hi]] = True

    def arc(mask: npt.NDArray[np.bool_]) -> tuple[Array, Array]:
        order = np.argsort(s[mask], kind="stable")
        return s[mask][order], y[mask][order]

    return _Opening(border, centre, across, s, y, upper, arc(upper | corners), arc(~upper))


@final
class _Face:
    """A template head's geometry, frame, groups and openings, for the shape recipes."""

    def __init__(self, obj: bpy.types.Object) -> None:
        mesh = mesh_object(obj, "the head")
        if obj.get("agent_template") != TEMPLATE_ID:
            raise ValueError(f"{obj.name!r} is not an {TEMPLATE_ID} head (agent_template is "
                             f"{obj.get('agent_template')!r}); make one with agent.retopo.anime_head()")
        if obj.mode == 'EDIT':
            raise ValueError(f"{obj.name!r} is in Edit mode; switch to Object mode first")
        raw = obj.get("agent_landmarks")
        if raw is None:
            raise ValueError(f"{obj.name!r} has no agent_landmarks")
        missing = [n for n in LANDMARKS if n not in raw] + \
            [f"group {g}" for g in _GROUPS if obj.vertex_groups.get(g) is None]
        if missing:
            raise ValueError(f"{obj.name!r} lacks the template's {', '.join(missing)}")
        if any(not 0 <= int(i) < len(mesh.vertices) for i in raw.values()):
            raise ValueError(f"{obj.name!r}: agent_landmarks point past its {len(mesh.vertices)} vertices")
        keys = mesh.shape_keys
        if keys is not None:
            co = np.zeros(len(mesh.vertices) * 3, dtype=np.float64)
            keys.reference_key.data.foreach_get("co", co)
            self.co: Array = co.reshape(-1, 3)
        else:
            self.co = positions(mesh)
        self._distances: dict[int, Array] = {}
        self.edges = edge_pairs(mesh)
        normals = np.zeros(len(mesh.vertices) * 3, dtype=np.float64)
        mesh.vertex_normals.foreach_get("vector", normals)
        self.normals: Array = normals.reshape(-1, 3)
        self.landmarks: dict[str, Array] = {str(n): self.co[int(i)] for n, i in raw.items()}

        lm = self.landmarks
        self.up = _unit(lm["crown"] - lm["chin"])
        left = lm["eye_outer_L"] - lm["eye_outer_R"]
        self.left = _unit(left - float(left @ self.up) * self.up)
        self.forward = np.cross(self.left, self.up)
        self.height = float(np.linalg.norm(lm["crown"] - lm["chin"]))
        self.origin = lm["chin"]  # a point on the mid-plane
        self.lateral = (self.co - self.origin) @ self.left  # + on the character's left

        self.groups: dict[str, Array] = {}
        names = {g.index: g.name for g in obj.vertex_groups}
        weights = {name: np.zeros(len(self.co)) for name in names.values()}
        for v in mesh.vertices:
            for g in v.groups:
                name = names.get(g.group)
                if name is not None:
                    weights[name][v.index] = g.weight
        for name, w in weights.items():
            self.groups[name] = self._smooth(w)

        corner_edges = np.zeros(len(mesh.loops), dtype=np.int32)
        mesh.loops.foreach_get("edge_index", corner_edges)
        border = set(self.edges[np.bincount(corner_edges, minlength=len(mesh.edges)) == 1].ravel().tolist())
        self.eyes: dict[str, _Opening] = {}
        for side, sign in (("L", 1.0), ("R", -1.0)):
            ring = weights.get(f"eye_ring_{side}")
            self.eyes[side] = self._hole(obj, border, ring, f"eye {side}", sign * self.left)
        self.mouth = self._hole(obj, border, weights.get("mouth_ring"), "mouth", self.left)

    def _hole(self, obj: bpy.types.Object, border: set[int], ring: Array | None, what: str,
              across: Array) -> _Opening:
        verts = [] if ring is None else sorted(v for v in border if ring[v] >= 0.99)
        if len(verts) < 6:
            raise ValueError(f"{obj.name!r} has no open {what} border (were the holes filled?)")
        return _opening(self.co, np.array(verts, dtype=np.int64), across, self.up)

    def _smooth(self, w: Array) -> Array:
        """Soften a group's edge outward (neighbour averages), keeping its core weights."""
        a, b = self.edges[:, 0], self.edges[:, 1]
        n = len(w)
        count = np.bincount(a, minlength=n) + np.bincount(b, minlength=n) + 1.0
        smooth = w
        for _ in range(_GROUP_SMOOTHING):
            smooth = (smooth + np.bincount(a, weights=smooth[b], minlength=n)
                      + np.bincount(b, weights=smooth[a], minlength=n)) / count
        return np.maximum(w, smooth)

    # -- Building blocks ----------------------------------------------------------------------

    def surface(self, point: Array) -> Array:
        """The vertex nearest ``point``."""
        return self.co[int(np.argmin(((self.co - point) ** 2).sum(axis=1)))]

    def dome(self, centre: Array, radius: float, vertical: float = 1.0) -> Array:
        """Weights 1 at ``centre``, falling smoothly to 0 at ``radius`` (``vertical`` times that
        up and down): a smooth bump whatever the mesh density."""
        rel = self.co - centre
        height = rel @ self.up
        flat = rel - height[:, None] * self.up
        distance = np.sqrt((flat**2).sum(axis=1) + (height / vertical) ** 2)
        return _smoothstep(1.0 - distance / radius)

    def eye_inner_lateral(self, side: str) -> float:
        """How far the eye's inner corner is from the mid-plane."""
        lateral = self.lateral[self.eyes[side].border]
        return abs(float(lateral.min() if side == "L" else lateral.max()))

    def side_mask(self, sign: float, reach: float) -> Array:
        """0 on the mid-plane and the other side, 1 from ``reach`` into this side."""
        return _smoothstep(sign * self.lateral / reach)

    def spread(self, opening: _Opening, moves: Array, radius: float) -> Array:
        """Moves of an opening's border vertices, spread around it: each vertex takes the move
        of the border in its direction from the centre, fading out ``radius`` from the border."""
        rel = self.co - opening.centre
        angle = np.arctan2(rel @ self.up, rel @ opening.across)
        border_angle = angle[opening.border]
        order = np.argsort(border_angle, kind="stable")
        field = np.column_stack([np.interp(angle, border_angle[order], moves[order, c], period=2.0 * math.pi)
                                 for c in range(3)])
        return field * _smoothstep(1.0 - self._distance_to(opening) / radius)[:, None]

    def _distance_to(self, opening: _Opening) -> Array:
        """Each vertex's distance to the opening's border (cached: most shapes need it)."""
        key = id(opening)
        if key not in self._distances:
            tree = kdtree.KDTree(len(opening.border))
            for i, p in enumerate(self.co[opening.border].tolist()):
                tree.insert((p[0], p[1], p[2]), i)
            tree.balance()
            self._distances[key] = np.array([tree.find((p[0], p[1], p[2]))[2] for p in self.co.tolist()],
                                            dtype=np.float64)
        return self._distances[key]

    def lids(self, side: str, upper: Array, lower: Array, radius_scale: float = 1.5) -> Array:
        """An eye's border moves given per border vertex for the upper and lower lid, spread."""
        eye = self.eyes[side]
        moves = np.where(eye.upper[:, None], upper, lower)
        sign = 1.0 if side == "L" else -1.0
        reach = 0.6 * self.eye_inner_lateral(side)
        return self.spread(eye, moves, radius_scale * eye.height) * self.side_mask(sign, reach)[:, None]

    def lid_lift(self, side: str, upper: float, lower: float) -> Array:
        """Raise (or lower) the lids by fractions of the eye opening, most in the middle."""
        eye = self.eyes[side]
        lift = (eye.bump * eye.height)[:, None] * self.up
        return self.lids(side, upper * lift, lower * lift)

    def lips(self, moves: Array, side: float | None = None) -> Array:
        """Mouth border moves (per border vertex), spread around the mouth."""
        spread = self.spread(self.mouth, moves, 0.7 * self.mouth.width)
        if side is not None:
            spread *= self.side_mask(side, 0.15 * self.mouth.width)[:, None]
        return spread

    def corner_weight(self, side: float) -> Array:
        """Per mouth border vertex: 0 in the middle, 1 at the corner on ``side`` (+1 left)."""
        m = self.mouth
        middle = 0.5 * (m.s_min + m.s_max)
        return _smoothstep(side * (m.s - middle) / (0.5 * m.width))

    def lip_half(self, side: float) -> Array:
        """Per mouth border vertex: the lip on ``side``, still at the corner, fading past the middle."""
        m = self.mouth
        middle = 0.5 * (m.s_min + m.s_max)
        return _smoothstep((side * (m.s - middle) + 0.25 * m.width) / (0.5 * m.width)) * m.bump

    def jaw_turn(self, angle: float) -> Array:
        """Moves rotating the jaw ``angle`` (opening) about the jaw-angle axis, by jaw weight."""
        lm = self.landmarks
        axis = _unit(lm["jaw_angle_L"] - lm["jaw_angle_R"])
        v = self.co - 0.5 * (lm["jaw_angle_L"] + lm["jaw_angle_R"])
        phi = (self.groups["jaw"] * angle)[:, None]
        rotated = v * np.cos(phi) + np.cross(axis, v) * np.sin(phi) + axis * (v @ axis)[:, None] * (1.0 - np.cos(phi))
        return rotated - v

    def region(self, weights: Array, move: Array) -> Array:
        return weights[:, None] * move


# -----------------------------------------------------------------------------
# Recipes


def _eye_recipes(side: str) -> dict[str, Callable[[_Face], Array]]:
    word = "Left" if side == "L" else "Right"

    def blink(f: _Face) -> Array:
        eye = f.eyes[side]
        top, bottom = eye.top(eye.s), eye.bottom(eye.s)
        meet = bottom + _BLINK_MEET * (top - bottom)
        # Both edges meet, a little forward (over the eyeball).
        moves = (meet - eye.y)[:, None] * f.up + (0.12 * (top - bottom))[:, None] * f.forward
        return f.lids(side, moves, moves)

    def look_across(amount: float) -> Callable[[_Face], Array]:
        def recipe(f: _Face) -> Array:
            eye = f.eyes[side]
            move = np.tile(amount * eye.width * eye.across, (len(eye.border), 1))
            return f.lids(side, move, move)
        return recipe

    def squint(f: _Face) -> Array:
        return f.lid_lift(side, -0.08, 0.3)

    return {
        f"eyeBlink{word}": blink,
        f"eyeLookDown{word}": lambda f: f.lid_lift(side, -0.22, -0.12),
        f"eyeLookIn{word}": look_across(-0.06),
        f"eyeLookOut{word}": look_across(0.06),
        f"eyeLookUp{word}": lambda f: f.lid_lift(side, 0.15, 0.08),
        f"eyeSquint{word}": squint,
        f"eyeWide{word}": lambda f: f.lid_lift(side, 0.25, -0.05),
    }


def _mouth_side_recipes(side: str) -> dict[str, Callable[[_Face], Array]]:
    word = "Left" if side == "L" else "Right"
    sign = 1.0 if side == "L" else -1.0

    def corner(up: float, out: float, forward: float) -> Callable[[_Face], Array]:
        def recipe(f: _Face) -> Array:
            w = f.mouth.width
            move = w * (up * f.up + out * sign * f.left + forward * f.forward)
            return f.lips(f.corner_weight(sign)[:, None] * move, sign)
        return recipe

    def smile(f: _Face) -> Array:
        cheek = f.region(_cheek_dome(f, side), 0.012 * f.height * f.up)
        return corner(0.16, 0.08, -0.04)(f) + cheek

    def lip(upper: tuple[float, float], lower: tuple[float, float]) -> Callable[[_Face], Array]:
        """Moves (up, forward) in mouth widths for this side's upper and lower lip."""
        def recipe(f: _Face) -> Array:
            m = f.mouth
            upper_move = m.width * (upper[0] * f.up + upper[1] * f.forward)
            lower_move = m.width * (lower[0] * f.up + lower[1] * f.forward)
            moves = np.where(m.upper[:, None], upper_move, lower_move) * f.lip_half(sign)[:, None]
            return f.lips(moves, sign)
        return recipe

    return {
        f"mouthSmile{word}": smile,
        f"mouthFrown{word}": corner(-0.13, 0.02, 0.0),
        f"mouthDimple{word}": corner(0.02, 0.05, -0.08),
        f"mouthStretch{word}": corner(-0.05, 0.13, -0.02),
        f"mouthPress{word}": lip((-0.015, -0.09), (0.015, -0.09)),
        f"mouthLowerDown{word}": lip((0.0, 0.0), (-0.12, 0.02)),
        f"mouthUpperUp{word}": lip((0.10, 0.01), (0.0, 0.0)),
    }


def _lips_both(upper: tuple[float, float], lower: tuple[float, float]) -> Callable[[_Face], Array]:
    """Moves (up, forward) in mouth widths for the whole upper and lower lip, most in the middle."""
    def recipe(f: _Face) -> Array:
        m = f.mouth
        upper_move = m.width * (upper[0] * f.up + upper[1] * f.forward)
        lower_move = m.width * (lower[0] * f.up + lower[1] * f.forward)
        return f.lips(np.where(m.upper[:, None], upper_move, lower_move) * m.bump[:, None])
    return recipe


def _round_lips(inward: float, forward: float, opening: float) -> Callable[[_Face], Array]:
    """Corners drawn toward the middle, lips pushed forward and parted (funnel, pucker)."""
    def recipe(f: _Face) -> Array:
        m = f.mouth
        middle = 0.5 * (m.s_min + m.s_max)
        moves = (-inward * (m.s - middle))[:, None] * m.across + forward * m.width * f.forward
        moves = moves + (np.where(m.upper, opening, -opening) * m.width * m.bump)[:, None] * f.up
        return f.lips(moves)
    return recipe


def _jaw_open(f: _Face) -> Array:
    return f.jaw_turn(_JAW_OPEN)


def _mouth_close(f: _Face) -> Array:
    # Undo jawOpen on the lower lip: with both at 1 the jaw drops and the lips stay together.
    return -f.groups["lip_lower"][:, None] * f.jaw_turn(_JAW_OPEN)


def _mouth_sideways(sign: float) -> Callable[[_Face], Array]:
    def recipe(f: _Face) -> Array:
        move = np.tile(0.15 * f.mouth.width * sign * f.left, (len(f.mouth.border), 1))
        return f.lips(move)
    return recipe


def _jaw_shift(direction: Callable[[_Face], Array]) -> Callable[[_Face], Array]:
    def recipe(f: _Face) -> Array:
        return f.region(f.groups["jaw"], 0.03 * f.height * direction(f))
    return recipe


def _tongue_out(f: _Face) -> Array:
    # The template has no tongue: open the jaw a little and push the lower lip out, so the
    # shape reads; a separate tongue mesh should carry its own tongueOut.
    m = f.mouth
    lower = np.where(m.upper, 0.0, 0.05 * m.width * m.bump)[:, None] * f.forward
    return f.jaw_turn(math.radians(6.0)) + f.lips(lower)


def _cheek_dome(f: _Face, side: str) -> Array:
    """The cheek's apex region: below the eye, toward the outer corner."""
    lm = f.landmarks
    centre = f.surface(0.45 * lm[f"eye_bottom_{side}"] + 0.35 * lm[f"mouth_corner_{side}"]
                       + 0.2 * lm[f"eye_outer_{side}"])
    reach = 0.75 * float(np.linalg.norm(lm[f"eye_bottom_{side}"] - lm[f"mouth_corner_{side}"]))
    return f.dome(centre, reach)


def _brows(f: _Face) -> tuple[Array, float]:
    """The point between the brows, and the distance from it to each brow's middle."""
    lm = f.landmarks
    between = f.surface(0.5 * (lm["brow_mid_L"] + lm["brow_mid_R"]))
    return between, abs(float((lm["brow_mid_L"] - between) @ f.left))


def _side_recipes(side: str) -> dict[str, Callable[[_Face], Array]]:
    """Brow, cheek and nose shapes of one side."""
    word = "Left" if side == "L" else "Right"
    sign = 1.0 if side == "L" else -1.0

    def down(f: _Face) -> Array:
        _between, span = _brows(f)
        weights = f.dome(f.surface(f.landmarks[f"brow_mid_{side}"]), 1.3 * span, vertical=0.55)
        move = f.height * (-0.02 * f.up - 0.006 * sign * f.left + 0.004 * f.forward)
        return f.region(weights * f.side_mask(sign, 0.3 * span), move)

    def outer_up(f: _Face) -> Array:
        between, span = _brows(f)
        middle = f.landmarks[f"brow_mid_{side}"]
        weights = f.dome(f.surface(middle + 0.8 * (middle - between)), 0.9 * span, vertical=0.6)
        return f.region(weights * f.side_mask(sign, 0.3 * span), 0.03 * f.height * f.up)

    def cheek_squint(f: _Face) -> Array:
        cheek = f.region(_cheek_dome(f, side), f.height * (0.025 * f.up + 0.005 * f.forward))
        return cheek + f.lid_lift(side, 0.0, 0.12)

    def sneer(f: _Face) -> Array:
        inner = f.eye_inner_lateral(side)
        wing = f.surface(f.landmarks["nose_tip"] + sign * 0.7 * inner * f.left)
        weights = f.dome(wing, 1.3 * inner, vertical=1.6) * f.side_mask(sign, 0.25 * inner)
        return f.region(weights, f.height * (0.025 * f.up + 0.004 * f.forward))

    return {
        f"browDown{word}": down,
        f"browOuterUp{word}": outer_up,
        f"cheekSquint{word}": cheek_squint,
        f"noseSneer{word}": sneer,
    }


def _recipes() -> dict[str, Callable[[_Face], Array]]:
    recipes: dict[str, Callable[[_Face], Array]] = {}
    for side in ("L", "R"):
        recipes |= _eye_recipes(side) | _mouth_side_recipes(side) | _side_recipes(side)

    def brow_inner_up(f: _Face) -> Array:
        between, span = _brows(f)
        return f.region(f.dome(between, 1.1 * span, vertical=0.55), 0.03 * f.height * f.up)

    def cheek_puff(f: _Face) -> Array:
        weights = _cheek_dome(f, "L") + _cheek_dome(f, "R")
        return (0.035 * f.height * weights)[:, None] * f.normals  # out along the surface normal

    recipes |= {
        "jawForward": _jaw_shift(lambda f: f.forward),
        "jawLeft": _jaw_shift(lambda f: f.left),
        "jawRight": _jaw_shift(lambda f: -f.left),
        "jawOpen": _jaw_open,
        "mouthClose": _mouth_close,
        "mouthFunnel": _round_lips(0.25, 0.06, 0.06),
        "mouthPucker": _round_lips(0.35, 0.10, 0.0),
        "mouthLeft": _mouth_sideways(1.0),
        "mouthRight": _mouth_sideways(-1.0),
        "mouthRollLower": _lips_both((0.0, 0.0), (0.02, -0.08)),
        "mouthRollUpper": _lips_both((-0.02, -0.08), (0.0, 0.0)),
        "mouthShrugLower": _lips_both((0.0, 0.0), (0.04, 0.05)),
        "mouthShrugUpper": _lips_both((0.05, 0.03), (0.0, 0.0)),
        "browInnerUp": brow_inner_up,
        "cheekPuff": cheek_puff,
        "tongueOut": _tongue_out,
    }
    assert sorted(recipes) == sorted(ARKIT_52), sorted(set(recipes) ^ set(ARKIT_52))
    return recipes


_RECIPES = _recipes()


def add_arkit_shapes(
    head_obj: bpy.types.Object,
    *,
    intensity: float = 1.0,
    only: Sequence[str] | None = None,
) -> list[str]:
    """
    Add ARKit's 52 face shapes (``ARKIT_52``) to a template head as shape keys.

    Keys are made relative to the head's basis (a "Basis" key is added when the mesh has none);
    an existing key of the same name is overwritten, other keys are left alone. ``mouthClose``
    on its own tucks the lower lip up behind the upper one: like ARKit's, it is meant to be
    mixed with ``jawOpen`` (together the jaw drops and the lips stay shut). ``tongueOut`` only
    opens the mouth a little, as the template has no tongue. At intensity 1 no shape makes the
    surface cross itself; well above it the blink overshoots and the jaw folds the chin.

    :param head_obj: An ``anime_head_v1`` head: ``agent.retopo.anime_head()`` or a
        ``fit_template`` result (it needs the template's landmarks, groups and open eye and
        mouth borders).
    :param intensity: Scales every shape's movement (1 = the default sizes).
    :param only: Make only these shapes (names from ``ARKIT_52``), in this order.
    :return: The names of the keys made, in order.
    :raises TypeError: If ``head_obj`` is not a mesh object.
    :raises ValueError: For a non-template head (or one missing the template's landmarks, groups
        or open eye and mouth borders), a head in Edit mode, unknown names or an intensity that
        is not positive.
    """
    names = list(ARKIT_52) if only is None else list(dict.fromkeys(only))
    unknown = [n for n in names if n not in _RECIPES]
    if unknown:
        raise ValueError(f"unknown ARKit shapes {unknown}; the names are agent.rig.face_shapes.ARKIT_52")
    if not intensity > 0.0:
        raise ValueError(f"intensity must be positive, not {intensity}")
    face = _Face(head_obj)
    moves = {name: intensity * _RECIPES[name](face) for name in names}

    if mesh_object(head_obj, "the head").shape_keys is None:
        _ = head_obj.shape_key_add(name="Basis", from_mix=False)
    mesh = mesh_object(head_obj, "the head")
    keys = mesh.shape_keys
    assert keys is not None
    for name in names:
        block = keys.key_blocks.get(name)
        if block is None:
            block = head_obj.shape_key_add(name=name, from_mix=False)
        block.data.foreach_set("co", (face.co + moves[name]).reshape(-1))
    mesh.update()
    return names
