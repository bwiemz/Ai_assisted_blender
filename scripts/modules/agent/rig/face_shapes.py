# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
ARKit's 52 face blendshapes, 16 anime ones (``ANIME_SHAPES``: drawn mouths, closed and wide
eyes, sad and angry brows) and correctives for the view angle (``VIEW_CORRECTIVES``, driven by
the camera's yaw), as shape keys on template heads (``agent.retopo.anime_head``, or a head
fitted from it with ``agent.retopo.fit_template``).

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

import json
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal, cast, final

import bpy
import numpy as np
import numpy.typing as npt
from mathutils import kdtree

from .. import _weights
from .._hung import follow as _lines_follow
from .._lids import join as _lids_join
from .._numbers import number
from .._result import returns
from ..retopo._common import edge_pairs, mesh_object, positions
from ..retopo.templates import LANDMARKS, TEMPLATE_ID
from ..toon import OVERLAY_KEY

__all__ = (
    "ANIME_SHAPES",
    "ARKIT_52",
    "VIEW_CORRECTIVES",
    "VIEW_RECORD",
    "add_anime_shapes",
    "add_arkit_shapes",
    "add_view_correctives",
    "drive_view_correctives",
    "view_corrective_table",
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

#: The anime shapes ``add_anime_shapes`` makes, in its order.
ANIME_SHAPES: tuple[str, ...] = (
    "mouthTriangle", "mouthCat", "mouthWavy", "mouthSmallO", "mouthGrinWide", "mouthPout",
    "eyeHappyL", "eyeHappyR", "eyeClosedFlatL", "eyeClosedFlatR", "eyeWideL", "eyeWideR",
    "browSadL", "browSadR", "browAngryL", "browAngryR",
)

#: The view correctives ``add_view_correctives`` makes, in its order.
VIEW_CORRECTIVES: tuple[str, ...] = ("viewNose3QL", "viewNose3QR", "viewJaw3QL", "viewJaw3QR", "viewNoseProfile")
#: The object property ``add_view_correctives`` records ``view_corrective_table`` in (JSON), which
#: ``agent.toon.contract`` passes on to engines.
VIEW_RECORD = "agent_view_correctives"
#: Each view corrective's trapezoid over the camera's yaw (degrees: 0 from a0, 1 from a1 to a2,
#: 0 from a3) and the side it is seen from: L for positive yaw (the head's left), R negative,
#: BOTH either.
_VIEW_RAMPS: dict[str, tuple[tuple[float, float, float, float], str]] = {
    "viewNose3QL": ((15.0, 35.0, 55.0, 75.0), "L"),
    "viewNose3QR": ((15.0, 35.0, 55.0, 75.0), "R"),
    "viewJaw3QL": ((15.0, 35.0, 55.0, 75.0), "L"),
    "viewJaw3QR": ((15.0, 35.0, 55.0, 75.0), "R"),
    "viewNoseProfile": ((60.0, 90.0, 90.0, 120.0), "BOTH"),
}
#: The camera's yaw round the head, degrees in (-180, 180], from the driver variables: the
#: camera's world rotation (quaternion w, x, y, z), the head's turn about world Z (h) and the
#: head's forward angle (folded into k = 540 - forward's angle).
_YAW = "(fmod(degrees(atan2(2*(y*z-w*x),2*(x*z+w*y))-h)+{k},360)-180)"
#: Chin to crown of ``agent.retopo.anime_head``, metres: millimetre sizes scale with the head.
_TEMPLATE_HEIGHT = 0.2597
#: viewNose3Q: the tip's slide toward the far cheek and the bridge's flattening (fractions of
#: the nose's depth), and how far from the tip the slide reaches (fraction of the bridge).
_NOSE_SLIDE = 0.3
_BRIDGE_FLATTEN = 0.15
_NOSE_REACH = 0.45
#: viewJaw3Q: the far jaw angle's pull and the near cheek's rounding, mm on the template.
_JAW_PULL_MM = 4.0
_CHEEK_ROUND_MM = 2.0
#: viewNoseProfile: the tip's lift, mm on the template.
_NOSE_LIFT_MM = 2.0

#: Jaw rotation of ``jawOpen``, radians.
_JAW_OPEN = math.radians(20.0)
#: How far the lids' moves reach, at most, as a share of the way from the eye to the brow.
_LID_ROOM = 1.6
#: How far past the eye's corners its lids' moves reach, in eye heights.
_LID_CORNER = 0.3
#: The share of the eye's width at each corner over which closing lids leave the line from corner to corner.
_LID_EASE = 0.4
#: How far closing lids come forward over the eyeball, and how far each stops short of the other, as shares of the opening.
_LID_FORWARD, _LID_HAIR = 0.12, 0.006
#: Where a blink closes the eye: the fraction of the opening above the lower lid.
_BLINK_MEET = 0.2
#: mouthTriangle: how far the lower lip's point drops below the corners (mouth widths), and the
#: jaw's opening under it (radians).
_TRIANGLE_DEPTH = 0.3
_TRIANGLE_JAW = math.radians(6.0)
#: mouthCat: the ω's rise and dip (mouth widths).
_CAT_RISE = 0.06
#: mouthWavy: the wave's height (mouth widths).
_WAVE = 0.05
#: eyeHappy: where the lids meet, as a fraction of the opening above the lower lid: at the
#: corners, and how much higher in the middle (the ^).
_HAPPY_MEET = 0.45
_HAPPY_ARCH = 0.25
#: Neighbour-average passes over vertex-group weights.
_GROUP_SMOOTHING = 2
#: Vertex groups the recipes read.
_GROUPS = ("eye_ring_L", "eye_ring_R", "mouth_ring", "jaw", "lip_lower")
#: And the view correctives, besides.
_VIEW_GROUPS = ("nose", "cheek_L", "cheek_R")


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

    def chord(self, s: Array) -> Array:
        """The straight line from corner to corner, at ``s``."""
        lo, hi = int(np.argmin(self.s)), int(np.argmax(self.s))
        return self.y[lo] + (self.y[hi] - self.y[lo]) * (s - self.s[lo]) / (self.s[hi] - self.s[lo])

    def bottom(self, s: Array) -> Array:
        return np.interp(s, *self.lower_arc)

    def eased(self, line: Array) -> Array:
        """``line`` (a height per border vertex) led into the corners along the straight line between them: a line that
        dips below a corner right beside it would fold the skin there."""
        along = np.clip((self.s - self.s_min) / self.width, 0.0, 1.0)
        chord = self.chord(self.s)
        line = chord + (line - chord) * _smoothstep(np.minimum(along, 1.0 - along) / _LID_EASE)
        # A hair's breadth stays open: two rows of vertices laid on one line cross each other between them.
        return line + np.where(self.upper, _LID_HAIR, -_LID_HAIR) * (self.top(self.s) - self.bottom(self.s))

    @property
    def height(self) -> float:
        """The largest opening (upper minus lower border)."""
        return float((self.top(self.s) - self.bottom(self.s)).max())

    def turn(self, s: Array, y: Array) -> Array:
        """
        Which way round the opening each point lies, in radians, points straight out from one place on
        its border alike (elliptic coordinates). A plain angle from the centre would do for a round
        opening, but gives nearly all of a slit's border to its corners.
        """
        wide, tall = 0.5 * self.width, 0.5 * self.height
        focus = math.sqrt(abs(wide * wide - tall * tall))
        if focus < 0.05 * max(wide, tall):
            return np.arctan2(y, s)
        if wide > tall:
            return np.asarray(np.imag(np.arccosh((s + 1j * y) / focus)), dtype=np.float64)
        turned: Array = np.asarray(np.imag(np.arccosh((y - 1j * s) / focus)), dtype=np.float64) + 0.5 * math.pi
        return np.where(turned > math.pi, turned - 2.0 * math.pi, turned)

    @property
    def bump(self) -> Array:
        """Per border vertex: 0 at the corners, 1 half way between them."""
        return np.sin(math.pi * np.clip((self.s - self.s_min) / self.width, 0.0, 1.0))


def _in_order(border: Indices, edges: Indices) -> list[int] | None:
    """The places in ``border`` of a hole's vertices, one after another round it along its ``edges``; None if they are
    no single loop."""
    place = {int(v): k for k, v in enumerate(border)}
    beside: dict[int, list[int]] = {k: [] for k in range(len(border))}
    for a, b in edges.tolist():
        if a in place and b in place:
            beside[place[a]].append(place[b])
            beside[place[b]].append(place[a])
    if any(len(two) != 2 for two in beside.values()):
        return None
    walk = [0, beside[0][0]]
    while walk[-1] != 0 and len(walk) <= len(border):
        one, other = beside[walk[-1]]
        walk.append(other if one == walk[-2] else one)
    return walk[:-1] if len(walk) == len(border) + 1 else None


def _opening(co: Array, border: Indices, across: Array, up: Array, edges: Indices) -> _Opening:
    points = co[border]
    centre = points.mean(axis=0)
    s = (points - centre) @ across
    y = (points - centre) @ up
    lo, hi = int(np.argmin(s)), int(np.argmax(s))
    chord = y[lo] + (y[hi] - y[lo]) * (s - s[lo]) / (s[hi] - s[lo])
    upper = y > chord
    walk = _in_order(border, edges)
    if walk is not None:
        # The border's two halves between its corners: a slit's lips can both lie to one side of the line from corner to
        # corner, as they stand further forward than the corners do.
        start, end = sorted((walk.index(lo), walk.index(hi)))
        one, other = walk[start + 1:end], walk[end + 1:] + walk[:start]
        if one and other:
            upper[:] = False
            upper[one if float(y[one].mean()) > float(y[other].mean()) else other] = True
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

    def __init__(self, obj: bpy.types.Object, groups: Sequence[str] = ()) -> None:
        """Read ``obj``, which must have the template's groups and ``groups`` besides."""
        mesh = mesh_object(obj, "the head")
        self.name: str = obj.name
        if obj.get("agent_template") != TEMPLATE_ID:
            raise ValueError(f"{obj.name!r} is not an {TEMPLATE_ID} head (agent_template is "
                             f"{obj.get('agent_template')!r}): face shapes need the template's "
                             "agent_landmarks and vertex groups; make one with agent.retopo.anime_head() "
                             "or agent.retopo.fit_template()")
        if obj.mode == 'EDIT':
            raise ValueError(f"{obj.name!r} is in Edit mode; switch to Object mode first")
        raw = obj.get("agent_landmarks")
        if raw is None:
            raise ValueError(f"{obj.name!r} has no agent_landmarks")
        missing = [n for n in LANDMARKS if n not in raw] + \
            [f"group {g}" for g in (*_GROUPS, *groups) if obj.vertex_groups.get(g) is None]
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
        # Along the face, not from chin to crown: a deep skull's crown lies far behind the face, and lids closing along
        # that line would slide out of the head.
        self.up = _unit(lm["forehead"] - lm["chin"])
        left = lm["eye_outer_L"] - lm["eye_outer_R"]
        self.left = _unit(left - float(left @ self.up) * self.up)
        self.forward = np.cross(self.left, self.up)
        self.height = float(np.linalg.norm(lm["crown"] - lm["chin"]))
        self.origin = lm["chin"]  # a point on the mid-plane
        self.lateral = (self.co - self.origin) @ self.left  # + on the character's left

        self.groups: dict[str, Array] = {}
        painted = _weights.matrix(mesh, {g.index: g.index for g in obj.vertex_groups}, len(obj.vertex_groups))
        weights = {g.name: painted[:, g.index].copy() for g in obj.vertex_groups}
        for name, w in weights.items():
            self.groups[name] = self._smooth(w)
        self.raw_groups: dict[str, Array] = weights  # as painted: shapes kept inside a group use these

        corner_edges = np.zeros(len(mesh.loops), dtype=np.int32)
        mesh.loops.foreach_get("edge_index", corner_edges)
        # Overlay pieces (agent.expressions.overlay) are free-edged grids weighted like the skin
        # beneath them: their edges are no opening's border.
        overlays = [k for k, slot in enumerate(obj.material_slots)
                    if slot.material is not None and OVERLAY_KEY in slot.material]
        if overlays:
            material = np.zeros(len(mesh.polygons), dtype=np.int32)
            mesh.polygons.foreach_get("material_index", material)
            sides = np.zeros(len(mesh.polygons), dtype=np.int32)
            mesh.polygons.foreach_get("loop_total", sides)
            corner_edges = corner_edges[np.repeat(~np.isin(material, overlays), sides)]  # corners in face order
        rims = self.edges[np.bincount(corner_edges, minlength=len(mesh.edges)) == 1].astype(np.int64)
        self.eyes: dict[str, _Opening] = {}
        for side, sign in (("L", 1.0), ("R", -1.0)):
            ring = weights.get(f"eye_ring_{side}")
            self.eyes[side] = self._hole(obj, rims, ring, f"eye {side}", sign * self.left)
        self.mouth = self._hole(obj, rims, weights.get("mouth_ring"), "mouth", self.left)

    def _hole(self, obj: bpy.types.Object, rims: Indices, ring: Array | None, what: str,
              across: Array) -> _Opening:
        verts = [] if ring is None else sorted(v for v in set(rims.ravel().tolist()) if ring[v] >= 0.99)
        if len(verts) < 6:
            raise ValueError(f"{obj.name!r} has no open {what} border (were the holes filled?)")
        return _opening(self.co, np.array(verts, dtype=np.int64), across, self.up, rims)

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
        of the border beside it, fading out ``radius`` from the border."""
        rel = self.co - opening.centre
        angle = opening.turn(rel @ opening.across, rel @ self.up)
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
        # A tall eye's lids stretch only the skin up to the brow, or they would drag it along.
        brow = self.landmarks[f"brow_mid_{side}"]
        room = _LID_ROOM * float(np.linalg.norm(self.co[eye.border] - brow, axis=1).min())
        spread = self.spread(eye, moves, min(radius_scale * eye.height, room))
        # Past the corners there is no opening to close: moved as the lids are, the skin there would fold.
        s = (self.co - eye.centre) @ eye.across
        beyond = np.maximum(np.maximum(s - eye.s_max, eye.s_min - s), 0.0)
        spread *= _smoothstep(1.0 - beyond / (_LID_CORNER * eye.height))[:, None]
        return spread * self.side_mask(sign, reach)[:, None]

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
        meet = eye.eased(bottom + _BLINK_MEET * (top - bottom))
        # Both edges meet, a little forward (over the eyeball).
        moves = (meet - eye.y)[:, None] * f.up + (_LID_FORWARD * (eye.top(eye.s) - eye.bottom(eye.s)))[:, None] * f.forward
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


# -----------------------------------------------------------------------------
# Anime shapes


def _mouth_u(f: _Face) -> Array:
    """Per mouth border vertex: 0 in the middle of the mouth, 1 at either corner."""
    m = f.mouth
    middle = 0.5 * (m.s_min + m.s_max)
    return np.clip(np.abs(m.s - middle) / (0.5 * m.width), 0.0, 1.0)


def _mouth_to(f: _Face, target: Array) -> Array:
    """Mouth border vertices moved along up to ``target`` (per border vertex), spread."""
    return f.lips((target - f.mouth.y)[:, None] * f.up)


def _mouth_triangle(f: _Face) -> Array:
    # The upper lip straight between the corners; the lower lip pulled down to a point.
    # The jaw drops a little so the chin follows; the lips end where they are put regardless.
    m = f.mouth
    jaw = f.jaw_turn(_TRIANGLE_JAW)
    target = m.chord(m.s) - np.where(m.upper, 0.0, _TRIANGLE_DEPTH * m.width * (1.0 - _mouth_u(f)))
    return jaw + _mouth_to(f, target - jaw[m.border] @ f.up)


def _mouth_cat(f: _Face) -> Array:
    # ω: the upper lip up at its centre and from half way out to the corners, down in between;
    # the lower lip follows it, so the mouth stays shut.
    m = f.mouth
    u = _mouth_u(f)
    rise = np.where(u <= 0.5, np.cos(4.0 * math.pi * u), 1.0)
    move = m.chord(m.s) + _CAT_RISE * m.width * rise - m.top(m.s)
    return f.lips(move[:, None] * f.up)


def _mouth_wavy(f: _Face) -> Array:
    # A flustered squiggle: both lips wave together, the corners staying put.
    m = f.mouth
    t = (m.s - m.s_min) / m.width
    return f.lips((_WAVE * m.width * np.sin(5.0 * math.pi * t))[:, None] * f.up)


def _mouth_grin_wide(f: _Face) -> Array:
    # Both corners up and out, the lower lip dropped into a D under a lifted upper lip.
    m = f.mouth
    middle = 0.5 * (m.s_min + m.s_max)
    out = np.clip((m.s - middle) / (0.5 * m.width), -1.0, 1.0)
    corners = _smoothstep(np.abs(out))
    moves = (0.14 * m.width * corners)[:, None] * f.up + (0.12 * m.width * out * corners)[:, None] * m.across
    lips = np.where(m.upper, 0.05, -0.22) * m.width * m.bump
    return f.lips(moves + lips[:, None] * f.up) + f.jaw_turn(math.radians(5.0))


def _mouth_pout(f: _Face) -> Array:
    # Lips pushed out, the lower one most, the corners drawn in and down a little.
    m = f.mouth
    middle = 0.5 * (m.s_min + m.s_max)
    inward = (-0.15 * (m.s - middle))[:, None] * m.across
    forward = (np.where(m.upper, 0.06, 0.10) * m.width * m.bump)[:, None] * f.forward
    lower_up = (np.where(m.upper, 0.0, 0.04) * m.width * m.bump)[:, None] * f.up
    corners = (-0.05 * m.width * _smoothstep(_mouth_u(f)))[:, None] * f.up
    return f.lips(inward + forward + lower_up + corners)


def _anime_eye_recipes(side: str) -> dict[str, Callable[[_Face], Array]]:
    def closed(meet: Callable[[_Opening], Array], other: Callable[[_Face], Array] | None = None
               ) -> Callable[[_Face], Array]:
        """The lids meeting along a line; with an ``other`` move of the face, they meet there all the same."""
        def recipe(f: _Face) -> Array:
            eye = f.eyes[side]
            moves = ((eye.eased(meet(eye)) - eye.y)[:, None] * f.up
                     + (_LID_FORWARD * (eye.top(eye.s) - eye.bottom(eye.s)))[:, None] * f.forward)
            if other is None:
                return f.lids(side, moves, moves)
            also = other(f)
            moves = moves - also[eye.border]
            return f.lids(side, moves, moves) + also
        return recipe

    def happy_line(eye: _Opening) -> Array:
        # ^: the lids meet high in the middle of the eye, down at the corners.
        bottom = eye.bottom(eye.s)
        return bottom + (_HAPPY_MEET + _HAPPY_ARCH * eye.bump) * (eye.top(eye.s) - bottom)

    def cheek(f: _Face) -> Array:
        return f.region(_cheek_dome(f, side), 0.015 * f.height * f.up)

    return {
        f"eyeHappy{side}": closed(happy_line, cheek),
        f"eyeClosedFlat{side}": closed(lambda eye: eye.chord(eye.s)),
        f"eyeWide{side}": lambda f: f.lid_lift(side, 0.35, -0.12),
    }


def _anime_brow_recipes(side: str) -> dict[str, Callable[[_Face], Array]]:
    sign = 1.0 if side == "L" else -1.0

    def brow(inner: float, outer: float, inward: float) -> Callable[[_Face], Array]:
        """The brow's inner end raised ``inner`` and outer end ``outer`` (head heights), tilting
        in between, the inner end drawn ``inward`` toward the middle."""
        def recipe(f: _Face) -> Array:
            _between, span = _brows(f)
            weights = f.dome(f.surface(f.landmarks[f"brow_mid_{side}"]), 1.4 * span, vertical=0.55)
            weights = weights * f.side_mask(sign, 0.3 * span)
            # -1 at the inner end of the brow, +1 at its outer end.
            along = np.clip((sign * f.lateral - span) / (0.65 * span), -1.0, 1.0)
            rise = inner + (outer - inner) * 0.5 * (along + 1.0)
            pull = inward * np.clip(-along, 0.0, 1.0)
            move = f.height * (rise[:, None] * f.up - (sign * pull)[:, None] * f.left)
            return weights[:, None] * move
        return recipe

    return {
        f"browSad{side}": brow(0.025, -0.012, 0.004),
        f"browAngry{side}": brow(-0.025, 0.010, 0.006),
    }


def _anime_recipes() -> dict[str, Callable[[_Face], Array]]:
    recipes: dict[str, Callable[[_Face], Array]] = {
        "mouthTriangle": _mouth_triangle,
        "mouthCat": _mouth_cat,
        "mouthWavy": _mouth_wavy,
        "mouthSmallO": _round_lips(0.4, 0.04, 0.10),
        "mouthGrinWide": _mouth_grin_wide,
        "mouthPout": _mouth_pout,
    }
    for side in ("L", "R"):
        recipes |= _anime_eye_recipes(side)
    for side in ("L", "R"):
        recipes |= _anime_brow_recipes(side)
    ordered = {name: recipes[name] for name in ANIME_SHAPES}
    assert sorted(ordered) == sorted(recipes)
    return ordered


_ANIME_RECIPES = _anime_recipes()


# -----------------------------------------------------------------------------
# View correctives


def _nose(f: _Face) -> tuple[Array, Array, Array, float]:
    """The nose group's weights; for the tip, weights falling smoothly from it to 0 before the
    group's edge; for the bridge, weights 0 at the tip and at the bridge's top, 1 half way;
    and the nose's depth (tip to its rim on the face, along forward)."""
    w = f.raw_groups["nose"]
    tip = f.landmarks["nose_tip"]
    above = (f.co - tip) @ f.up
    inside, soft = w > 0.0, (w > 0.0) & (w <= 0.25)
    top = float(above[inside].max()) if inside.any() else 0.0  # the bridge's top, above the tip
    if not soft.any() or top <= 0.0:
        raise ValueError(f"{f.name!r}: its nose group is not painted as the template's: the nose's depth is "
                         "measured from the group's soft edge on the face (weights up to 0.25) and its "
                         "bridge from the group's top, above agent_landmarks' nose_tip")
    rim = float((f.co @ f.forward)[soft].mean())
    depth = float(tip @ f.forward) - rim
    near_tip = f.dome(tip, _NOSE_REACH * top) * w
    bridge = np.sin(math.pi * np.clip(above / top, 0.0, 1.0)) ** 2 * w
    return w, near_tip, bridge, depth


def _view_nose_3q(side: str) -> Callable[[_Face], Array]:
    # Seen from this side, the tip slides toward the far cheek and the bridge flattens.
    sign = 1.0 if side == "L" else -1.0

    def recipe(f: _Face) -> Array:
        _w, near_tip, bridge, depth = _nose(f)
        return ((-sign * _NOSE_SLIDE * depth * near_tip)[:, None] * f.left
                - (_BRIDGE_FLATTEN * depth * bridge)[:, None] * f.forward)
    return recipe


def _view_jaw_3q(side: str) -> Callable[[_Face], Array]:
    # Seen from this side, the far jaw angle comes in and the near cheek rounds out.
    sign = 1.0 if side == "L" else -1.0
    far = "R" if side == "L" else "L"

    def recipe(f: _Face) -> Array:
        mm = f.height / _TEMPLATE_HEIGHT * 0.001
        angle = f.landmarks[f"jaw_angle_{far}"]
        reach = 0.6 * float(np.linalg.norm(angle - f.landmarks["chin"]))
        pull = f.dome(angle, reach) * f.raw_groups["jaw"] * f.side_mask(-sign, 0.01 * f.height)
        cheek = _cheek_dome(f, side) * f.raw_groups[f"cheek_{side}"]
        return ((sign * _JAW_PULL_MM * mm * pull)[:, None] * f.left
                + (_CHEEK_ROUND_MM * mm * cheek)[:, None] * f.normals)
    return recipe


def _view_nose_profile(f: _Face) -> Array:
    # In profile the tip lifts.
    _w, near_tip, _bridge, _depth = _nose(f)
    mm = f.height / _TEMPLATE_HEIGHT * 0.001
    return (_NOSE_LIFT_MM * mm * near_tip)[:, None] * f.up


_VIEW_RECIPES: dict[str, Callable[[_Face], Array]] = {
    "viewNose3QL": _view_nose_3q("L"),
    "viewNose3QR": _view_nose_3q("R"),
    "viewJaw3QL": _view_jaw_3q("L"),
    "viewJaw3QR": _view_jaw_3q("R"),
    "viewNoseProfile": _view_nose_profile,
}


def _add_shapes(head_obj: bpy.types.Object, recipes: dict[str, Callable[[_Face], Array]], names: list[str],
                intensity: float, what: str = "intensity", groups: Sequence[str] = ()) -> list[str]:
    """Make ``names`` (keys of ``recipes``, checked) as shape keys of a template head that has
    ``groups`` besides the template's; ``intensity`` (named ``what`` in errors) scales them."""
    if not intensity > 0.0:
        raise ValueError(f"{what} must be positive, not {intensity}")
    face = _Face(head_obj, groups)
    moves = {name: intensity * recipes[name](face) for name in names}
    broken = [name for name in names if not np.isfinite(moves[name]).all()]
    if broken:
        raise ValueError(f"{head_obj.name!r}: shapes {broken} came out not finite; its geometry, landmarks "
                         "or groups are not the template's")

    if mesh_object(head_obj, "the head").shape_keys is None:
        _ = head_obj.shape_key_add(name="Basis", from_mix=False)
    mesh = mesh_object(head_obj, "the head")
    keys = mesh.shape_keys
    assert keys is not None
    for name in names:
        block = keys.key_blocks.get(name)
        if block is None:
            block = head_obj.shape_key_add(name=name, from_mix=False)
            block.value = 0.0  # Blender adds a key at 1: the head must look as it did
        block.data.foreach_set("co", (face.co + moves[name]).reshape(-1))
    _ = _lids_join(head_obj)
    _ = _lines_follow(mesh)
    mesh.update()
    return names


def add_arkit_shapes(
    head_obj: bpy.types.Object,
    *,
    intensity: float = 1.0,
    only: Sequence[str] | None = None,
) -> list[str]:
    """
    Add ARKit's 52 face shapes (``ARKIT_52``) to a template head as shape keys.

    Keys are made relative to the head's basis (a "Basis" key is added when the mesh has none)
    at value 0, so the head looks as it did; an existing key of the same name is overwritten and
    keeps its value, other keys are left alone. ``mouthClose``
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
    return _add_shapes(head_obj, _RECIPES, names, intensity)


def add_anime_shapes(
    head_obj: bpy.types.Object,
    *,
    intensity: float = 1.0,
    only: Sequence[str] | None = None,
) -> list[str]:
    """
    Add 16 anime face shapes (``ANIME_SHAPES``) to a template head as shape keys, the drawn
    expressions ARKit has no shape for:

    - ``mouthTriangle``: the upper lip straight from corner to corner and the lower lip pulled
      down to a point (the jaw opens a little under it);
    - ``mouthCat``: ω, the upper lip raised at its centre and from half way out to the corners,
      lowered in between, the lower lip following it so the mouth stays shut;
    - ``mouthWavy``: both lips in a flustered wave, the corners still;
    - ``mouthSmallO``: a small round open mouth;
    - ``mouthGrinWide``: the corners up and out, the lower lip dropped into a D;
    - ``mouthPout``: the lips pushed out, the lower one most, the corners drawn in;
    - ``eyeHappyL``/``R``: ^, the lids meeting on an arc higher in the middle, the cheek up;
    - ``eyeClosedFlatL``/``R``: the lids meeting on the straight line between the corners;
    - ``eyeWideL``/``R``: the upper lid up a third of the opening, the lower lid down;
    - ``browSadL``/``R``: the brow's inner end up and outer end down, drawn in a little;
    - ``browAngryL``/``R``: the inner end down and in, the outer end up.

    "L" is the character's own left. The lip shapes are measured in the head's own frame (up is
    chin to crown). Keys are made as ``add_arkit_shapes`` makes them: relative to the head's
    basis (a "Basis" key is added when the mesh has none); a key of the same name is
    overwritten, every other key and its drivers are left alone. At intensity 1 no shape makes
    the surface cross itself.

    :param head_obj: An ``anime_head_v1`` head: ``agent.retopo.anime_head()`` or a
        ``fit_template`` result (it needs the template's ``agent_landmarks``, groups and open
        eye and mouth borders).
    :param intensity: Scales every shape's movement (1 = the default sizes).
    :param only: Make only these shapes (names from ``ANIME_SHAPES``), in this order.
    :return: The names of the keys made, in order.
    :raises TypeError: If ``head_obj`` is not a mesh object.
    :raises ValueError: For a non-template head (naming ``agent_landmarks``; or one missing the
        template's landmarks, groups or open eye and mouth borders), a head in Edit mode,
        unknown names or an intensity that is not positive.
    """
    names = list(ANIME_SHAPES) if only is None else list(dict.fromkeys(only))
    unknown = [n for n in names if n not in _ANIME_RECIPES]
    if unknown:
        raise ValueError(f"unknown anime shapes {unknown}; the names are agent.rig.face_shapes.ANIME_SHAPES")
    return _add_shapes(head_obj, _ANIME_RECIPES, names, intensity)


def add_view_correctives(head_obj: bpy.types.Object, *, strength: float = 1.0) -> list[str]:
    """
    Add shape keys that correct a template head for the angle it is seen from
    (``VIEW_CORRECTIVES``), the way anime faces are drawn: off the front the nose turns toward
    the camera's far side and the far jaw tucks in. ``drive_view_correctives`` drives them from
    a camera; ``view_corrective_table`` gives their ramps for an engine to do the same.

    - ``viewNose3QL``/``R`` (seen from the head's left/right): the nose tip slides 30 % of the
      nose's depth toward the far cheek, and the bridge flattens;
    - ``viewJaw3QL``/``R``: the far jaw angle comes in 4 mm and the near cheek rounds out 2 mm;
    - ``viewNoseProfile``: the nose tip lifts 2 mm.

    Millimetres are the template's (its head is 26 cm chin to crown) and scale with the head.
    Each moves only vertices of the template's ``nose``, ``cheek_L``/``cheek_R`` and ``jaw``
    groups. Keys are made as ``add_arkit_shapes`` makes them (every other key and its drivers
    are left alone), and the table is recorded on the object as ``VIEW_RECORD``.

    :param head_obj: An ``anime_head_v1`` head (``agent.retopo.anime_head()`` or a
        ``fit_template`` result): it needs the template's ``agent_landmarks``, groups (those
        above, painted as the template paints them: the nose's soft edge is where its depth is
        measured from) and open eye and mouth borders, as ``add_arkit_shapes`` does.
    :param strength: Scales every corrective (1 = the sizes above).
    :return: The names of the keys made, in order.
    :raises TypeError: If ``head_obj`` is not a mesh object.
    :raises ValueError: For a non-template head (naming ``agent_landmarks``), one missing a group
        (naming it) or with a nose group painted otherwise, a head in Edit mode or a strength
        that is not positive. Nothing is changed then.
    """
    names = _add_shapes(head_obj, _VIEW_RECIPES, list(VIEW_CORRECTIVES), strength, "strength", _VIEW_GROUPS)
    head_obj[VIEW_RECORD] = json.dumps(dict(view_corrective_table(head_obj)))
    return names


def _ramp_expression(ramp: tuple[float, float, float, float], side: str, k: float) -> str:
    """A simple driver expression: the trapezoid ``ramp`` of the yaw seen from ``side``."""
    yaw = _YAW.format(k=f"{k:.6g}")
    seen = {"L": yaw, "R": f"-{yaw}", "BOTH": f"abs{yaw}"}[side]
    a0, a1, a2, a3 = ramp
    expression = f"clamp(({seen}-{a0:g})/{a1 - a0:g})*clamp(({a3:g}-{seen})/{a3 - a2:g})"
    assert len(expression) < 256, expression  # a driver expression's limit
    return expression


def drive_view_correctives(head_obj: bpy.types.Object, *, camera: bpy.types.Object | None = None,
                           forward: Sequence[float] = (0.0, -1.0, 0.0)) -> None:
    """
    Drive the head's view correctives (``add_view_correctives``) from the camera's yaw round
    the head: the angle, about world Z, between the camera's view direction (its -Z axis, from
    its world rotation) and the head's ``forward``, turned with the head (its world turn about
    Z: the head is taken upright, its tilt is ignored). Positive yaw sees the head's left
    side. The 3/4 keys ramp from 0 at 15° to 1 at 35° to 55° and back to 0 at 75° (L for
    positive yaw, R for negative); ``viewNoseProfile`` from 0 at 60° to 1 at 90° and back to 0
    at 120°, either side (``view_corrective_table``).

    The drivers are simple expressions of the camera's and head's world transforms, so they run
    without Auto Run Python Scripts. Each replaces any driver already on its key's value: a
    second call's replace the first's, and another tool's driver on a ``view*`` key is lost. A
    camera looking straight down at the head has no yaw: the keys then follow its roll.

    :param camera: The camera (any object whose -Z axis is the view direction); None for the
        scene's camera at the time of the call.
    :param forward: The way the face looks, in the head object's axes (default -Y, as the
        template); its Z part is ignored.
    :raises TypeError: If ``head_obj`` is not a mesh object or ``camera`` not an object, or for a
        forward that is not three numbers.
    :raises ValueError: For a head without view correctives, no camera, or a forward along the
        head's Z axis. Nothing is changed then.
    """
    mesh = mesh_object(head_obj, "the head")
    keys = mesh.shape_keys
    present = [name for name in VIEW_CORRECTIVES if keys is not None and name in keys.key_blocks]
    if keys is None or not present:
        raise ValueError(f"{head_obj.name!r} has no view correctives: add them with add_view_correctives first")
    if camera is None:
        scene = bpy.context.scene
        camera = scene.camera if scene is not None else None
        if camera is None:
            raise ValueError("camera: the scene has no camera; pass one")
    elif not isinstance(cast(object, camera), bpy.types.Object):  # MCP callers send any JSON type
        raise TypeError(f"camera must be an object, not {camera!r}")
    given = _sequence(forward)
    if given is None or len(given) != 3:
        raise TypeError(f"forward must be three numbers, not {forward!r}")
    fx, fy = (number(given[i], f"forward[{i}]") for i in (0, 1))
    _ = number(given[2], "forward[2]")
    if math.hypot(fx, fy) < 1e-6:
        raise ValueError(f"forward {tuple(given)!r} is along the head's Z axis (its up): give the way the face looks")
    k = 540.0 - math.degrees(math.atan2(fy, fx))
    channels: tuple[tuple[str, bpy.types.Object, Literal['ROT_W', 'ROT_X', 'ROT_Y', 'ROT_Z'],
                          Literal['QUATERNION', 'SWING_TWIST_Z']], ...] = (
        ("w", camera, 'ROT_W', 'QUATERNION'), ("x", camera, 'ROT_X', 'QUATERNION'),
        ("y", camera, 'ROT_Y', 'QUATERNION'), ("z", camera, 'ROT_Z', 'QUATERNION'),
        ("h", head_obj, 'ROT_Z', 'SWING_TWIST_Z'))
    for name in present:
        block = keys.key_blocks[name]
        _ = block.driver_remove("value")
        curve = block.driver_add("value")
        assert isinstance(curve, bpy.types.FCurve)
        driver = curve.driver
        assert driver is not None
        driver.type = 'SCRIPTED'
        for variable_name, target, channel, mode in channels:
            variable = driver.variables.new()
            variable.name = variable_name
            variable.type = 'TRANSFORMS'
            transform = variable.targets[0]
            transform.id = target
            transform.transform_type = channel
            transform.transform_space = 'WORLD_SPACE'
            transform.rotation_mode = mode
        ramp, side = _VIEW_RAMPS[name]
        driver.expression = _ramp_expression(ramp, side, k)
    head_obj.update_tag()


@returns(dynamic=True, nested={"*": ("yaw", "side")})
def view_corrective_table(head_obj: bpy.types.Object) -> dict[str, dict[str, Any]]:
    """
    The view correctives the head has (``add_view_correctives``), each with the ramp
    ``drive_view_correctives`` drives it by, for an engine to drive the morph targets from its
    camera's yaw: ``{shape: {"yaw": [a0, a1, a2, a3], "side": "L" | "R" | "BOTH"}}``, a trapezoid
    in degrees (0 up to a0, 1 from a1 to a2, 0 from a3) of the yaw (L), minus the yaw (R) or its
    size (BOTH); the yaw is positive when the camera sees the head's left side. Empty for a head
    without them.

    :raises TypeError: If ``head_obj`` is not a mesh object.
    """
    keys = mesh_object(head_obj, "the head").shape_keys
    names = {block.name for block in keys.key_blocks} if keys is not None else set[str]()
    return {name: {"yaw": list(ramp), "side": side} for name, (ramp, side) in _VIEW_RAMPS.items() if name in names}


def _sequence(value: object) -> list[object] | None:
    """``value`` as a list when it is a sequence of items (not a string), else None."""
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        items: Sequence[object] = value
        return list(items)
    return None

