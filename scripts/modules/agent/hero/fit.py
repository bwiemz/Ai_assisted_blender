# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# The stubs give foreach_get/foreach_set an ndarray of unknown dtype:
# pyright: reportUnknownMemberType=false

"""
Fitting the hero to a concept sheet, and measuring it.

- :func:`to_concept` searches the hero's sliders (:mod:`agent.hero.sliders`) for the values whose
  silhouettes best match the concept's views, and whose landmark regions best match the boxes the
  agent marks on the concept (eyes, mouth, hair line, hands: anime landmark detection is
  unreliable, so the agent marks them from its own view of the sheet). It returns the best values
  and the next best (``candidates``) for a both-order pairwise tournament
  (``agent.critique.tournament_packets`` and ``rank``); the agent applies the winner with
  ``sliders.set``. The hero is left as it was.
- :func:`measure` gives the hero's height, head height, girths and limb lengths.

Typical use::

    hero = agent.hero.base_character()
    obj = bpy.data.objects[hero["mesh"]]
    agent.hero.sliders.build(obj)
    found = agent.hero.fit.to_concept(obj, {"front": "front.png", "right": "side.png"},
                                      regions={"front": {"eyes": [410, 300, 520, 340]}})
    agent.hero.sliders.set(obj, found["values"])
    agent.hero.measure(obj)["waist"]
"""

from __future__ import annotations

__all__ = ("DEFAULT_KEYS", "REGIONS", "measure", "to_concept")

import math
from collections.abc import Mapping, Sequence
from contextlib import ExitStack
from itertools import pairwise
from typing import Any, cast

import bpy
import numpy as np
import numpy.typing as npt
from mathutils import Matrix

from .._numbers import number, real, shown, whole
from .._outline import outline_off
from .._result import returns
from ..garment.layers import tucked_by
from ..gate import _concepts  # pyright: ignore[reportPrivateUsage]  # gate.check's concept, read as gate reads it
from ..parts import faces_of
from ..parts import mask as _part_mask
from ..reference import (  # the silhouette framing gate.check uses
    _ROWS,  # pyright: ignore[reportPrivateUsage]
    _buffer,  # pyright: ignore[reportPrivateUsage]
    _concept_frames,  # pyright: ignore[reportPrivateUsage]
    _fit,  # pyright: ignore[reportPrivateUsage]
    _mask_of,  # pyright: ignore[reportPrivateUsage]
    _turned,  # pyright: ignore[reportPrivateUsage]
    _view_name,  # pyright: ignore[reportPrivateUsage]
    align,
)
from ..snapshot import _look, _world_bounds  # pyright: ignore[reportPrivateUsage]  # the silhouette's camera
from .base import (
    _landmarks_of,  # pyright: ignore[reportPrivateUsage]  (the hero modules' one landmark reader)
    _mesh_object,  # pyright: ignore[reportPrivateUsage]  (the hero modules' one mesh-object check)
)
from .marks import Marked
from .sliders import get as _slider_values
from .sliders import ranges as _slider_ranges

Floats = npt.NDArray[np.float64]
Ints = npt.NDArray[np.int64]
Box = tuple[float, float, float, float]

#: The regions :func:`to_concept` matches, and what each is the box of: landmarks (by name) or parts.
REGIONS: dict[str, tuple[str, tuple[str, ...]]] = {
    "eye_L": ("landmarks", ("eye_inner_L", "eye_outer_L", "eye_top_L", "eye_bottom_L")),
    "eye_R": ("landmarks", ("eye_inner_R", "eye_outer_R", "eye_top_R", "eye_bottom_R")),
    "eyes": ("landmarks", ("eye_inner_L", "eye_outer_L", "eye_top_L", "eye_bottom_L", "eye_inner_R", "eye_outer_R",
                           "eye_top_R", "eye_bottom_R")),
    "mouth": ("landmarks", ("mouth_corner_L", "mouth_corner_R", "lip_top", "lip_bottom")),
    "nose": ("landmarks", ("eye_inner_L", "eye_inner_R", "nose_tip")),
    "hair_line": ("landmarks", ("forehead", "ear_top_L", "ear_top_R", "crown")),
    "face": ("parts", ("face",)),
    "head": ("parts", ("head", "face")),
    "hand_L": ("parts", ("hand_L",)),
    "hand_R": ("parts", ("hand_R",)),
    "hands": ("parts", ("hand_L", "hand_R")),
    "foot_L": ("parts", ("foot_L",)),
    "foot_R": ("parts", ("foot_R",)),
    "feet": ("parts", ("foot_L", "foot_R")),
}

#: The sliders :func:`to_concept` fits when it is given no keys: the proportions a concept sheet
#: shows in silhouette (head, neck, shoulders, torso, limbs, hands, chest, waist and hips) and the
#: eyes, which a marked eye box fits. Few enough for the default budget to settle; the library's
#: other sliders (the face's shapes, the build blends) want their keys named.
DEFAULT_KEYS: tuple[str, ...] = ("head_size", "neck_length", "shoulder_width", "torso_length", "arm_length",
                                 "hand_size", "leg_length", "chest", "waist", "hips", "eye_size")
#: Pixels per side of the silhouette renders (as gate.check's).
_SIZE = 512
#: Turns ``reference.align`` tries per view, each a render.
_ALIGN_STEPS = 15
#: The region IoU's weight in the objective.
_REGION_WEIGHT = 0.5
#: A key's first step, and the step it stops halving at, as shares of its range.
_FIRST_STEP, _LAST_STEP = 0.25, 1.0 / 64.0
#: Least gain that counts as better.
_GAIN = 1e-6
#: The ``measure`` girths: (result, the landmarks whose mean height is cut).
_GIRTHS = (("chest", ("chest_L", "chest_R")), ("waist", ("waist_L", "waist_R")), ("hip", ("hip_L", "hip_R")))
_MEASURE_LANDMARKS = ("crown", "chin", "shoulder_L", "shoulder_R", "elbow_L", "elbow_R", "wrist_L", "wrist_R",
                      "hip_L", "hip_R", "knee_L", "knee_R", "ankle_L", "ankle_R", "chest_L", "chest_R", "waist_L",
                      "waist_R")
#: Parts left out of the girths' cross-sections (the arms hang beside the torso).
_LIMBS = ("arm_L", "arm_R", "hand_L", "hand_R")


def _positions(obj: bpy.types.Object) -> Floats:
    """``obj``'s vertices as evaluated (its shape keys and pose), in world space; its outline must be off."""
    evaluated = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    mesh = cast(bpy.types.Mesh, evaluated.data)
    if len(mesh.vertices) != len(cast(bpy.types.Mesh, obj.data).vertices):
        raise ValueError(f"obj: {obj.name!r}'s modifiers change its vertex count, so its landmarks cannot be found "
                         "on the evaluated mesh")
    co = np.zeros(len(mesh.vertices) * 3)
    mesh.vertices.foreach_get("co", co)
    matrix = np.array(cast(Any, obj.matrix_world), dtype=np.float64)
    return co.reshape(-1, 3) @ matrix[:3, :3].T + matrix[:3, 3]


def _hull_perimeter(points: Floats) -> float:
    """The perimeter of the convex hull of 2D ``points`` (Andrew's monotone chain): a tape's length."""
    unique = np.unique(np.round(points, 9), axis=0)
    if len(unique) < 3:
        return 0.0

    def turn(o: list[float], a: list[float], b: list[float]) -> float:
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    ordered = unique.tolist()
    lower: list[list[float]] = []
    upper: list[list[float]] = []
    for point in ordered:
        while len(lower) >= 2 and turn(lower[-2], lower[-1], point) <= 0.0:
            _ = lower.pop()
        lower.append(point)
    for point in reversed(ordered):
        while len(upper) >= 2 and turn(upper[-2], upper[-1], point) <= 0.0:
            _ = upper.pop()
        upper.append(point)
    hull = np.array(lower[:-1] + upper[:-1])
    return float(np.linalg.norm(hull - np.roll(hull, -1, axis=0), axis=1).sum())


def _girth(co: Floats, edges: Ints, height: float) -> float:
    """
    The tape-measure girth (convex hull perimeter) of ``edges`` cut by plane z = ``height``: where
    they cross it, and their ends that lie on it (a plane through a ring of vertices measures the
    ring); 0 for a plane that misses them.
    """
    side = co[:, 2] - height
    a, b = edges[:, 0], edges[:, 1]
    crossing = side[a] * side[b] < 0.0
    a, b = a[crossing], b[crossing]
    t = side[a] / (side[a] - side[b])
    cut = co[a, :2] + (co[b, :2] - co[a, :2]) * t[:, None]
    on = np.unique(edges[side[edges] == 0.0])
    return _hull_perimeter(np.concatenate([cut, co[on, :2]]))


#: A pose bone's own transform, as its channels hold it, cleared: (channel, its rest value).
_REST_CHANNELS: tuple[tuple[str, tuple[float, ...]], ...] = (
    ("location", (0.0, 0.0, 0.0)), ("rotation_quaternion", (1.0, 0.0, 0.0, 0.0)),
    ("rotation_euler", (0.0, 0.0, 0.0)), ("rotation_axis_angle", (0.0, 0.0, 1.0, 0.0)), ("scale", (1.0, 1.0, 1.0)))


def _at_rest(obj: bpy.types.Object, cleanup: ExitStack) -> None:
    """
    Set aside the pose of the rigs that deform ``obj`` (its Armature modifiers') until ``cleanup``
    closes: each rig at its rest position, and each pose bone's own transform cleared, which the
    pose correctives' drivers read. Both are restored after, each channel to the very values it
    held (not an equivalent rotation, as setting ``matrix_basis`` back would give).
    """
    identity = Matrix.Identity(4)
    for modifier in obj.modifiers:
        rig = modifier.object if isinstance(modifier, bpy.types.ArmatureModifier) else None
        if rig is None or rig.type != 'ARMATURE' or rig.pose is None:
            continue
        armature = cast(bpy.types.Armature, rig.data)
        if armature.pose_position != 'REST':
            cleanup.callback(setattr, armature, "pose_position", armature.pose_position)
            armature.pose_position = 'REST'
        for bone in rig.pose.bones:
            if bone.matrix_basis == identity:
                continue
            for channel, rest in _REST_CHANNELS:
                cleanup.callback(setattr, bone, channel, tuple(getattr(bone, channel)))
                setattr(bone, channel, rest)


@returns("height", "head_height", "heads_tall", "chest", "waist", "hip", "shoulder_width", "arm_length",
         "leg_length")
def measure(obj: bpy.types.Object) -> dict[str, Any]:
    """
    Measure a hero (:func:`agent.hero.base_character`, shaped by its sliders), in metres, at rest
    and along its own axes: its rig's pose (and the correctives it drives) is set aside for the
    measuring and restored, and heights run along the hero's own up (its local +Z), whatever its
    turn.

    :param obj: The hero's mesh object, with its landmarks (``agent_landmarks``) and parts.
    :returns: ``height`` (lowest to highest point), ``head_height`` (chin to crown),
        ``heads_tall`` (height over head height), the girths ``chest``, ``waist`` and ``hip``
        (a tape around the body without the arms, level at the mean height of the ``_L`` and
        ``_R`` landmarks: the convex hull of the cross-section; on the base the chest line runs
        just above the armpit, so ``arm_length`` moves the chest a few millimetres),
        ``shoulder_width`` (shoulder to
        shoulder landmark), ``arm_length`` (shoulder to elbow to wrist) and ``leg_length`` (hip to
        knee to ankle), the limbs' the mean of both sides. Skin drawn in under clothes (``agent.garment.tuck``) is
        measured where it was.
    :raises TypeError: For an ``obj`` that is not a mesh object.
    :raises ValueError: For an ``obj`` in Edit mode, or without the landmarks or the arm and hand
        parts.
    """
    obj = _mesh_object(obj, "obj")
    marks = _landmarks_of(obj, _MEASURE_LANDMARKS)
    mesh = cast(bpy.types.Mesh, obj.data)
    limbs = np.zeros(len(mesh.polygons), dtype=np.bool_)
    for name in _LIMBS:
        limbs[faces_of(obj, name)] = True
    with ExitStack() as cleanup:
        _ = outline_off(obj, cleanup)
        _at_rest(obj, cleanup)
        # The hero's own axes, so its height and cut planes follow its up as it is turned.
        co = _positions(obj)
        if (by := tucked_by(obj)) is not None:  # drawn in under its clothes: measured without that
            co -= by @ np.array(cast(Any, obj.matrix_world), dtype=np.float64)[:3, :3].T
        co = co @ np.array(cast(Any, obj.matrix_world.to_3x3().normalized()), dtype=np.float64)
    starts = np.zeros(len(mesh.polygons), dtype=np.int64)
    mesh.polygons.foreach_get("loop_start", starts)
    totals = np.zeros(len(mesh.polygons), dtype=np.int64)
    mesh.polygons.foreach_get("loop_total", totals)
    loop_edges = np.zeros(len(mesh.loops), dtype=np.int64)
    mesh.loops.foreach_get("edge_index", loop_edges)
    kept = np.unique(loop_edges[np.repeat(~limbs, totals)])
    all_edges = np.zeros(len(mesh.edges) * 2, dtype=np.int64)
    mesh.edges.foreach_get("vertices", all_edges)
    edges = all_edges.reshape(-1, 2)[kept]

    def at(name: str) -> Floats:
        return co[marks[name]]

    def path(*names: str) -> float:
        return sum(float(np.linalg.norm(at(b) - at(a))) for a, b in pairwise(names))

    height = float(np.ptp(co[:, 2]))
    head = float(at("crown")[2] - at("chin")[2])
    found: dict[str, Any] = {"height": height, "head_height": head, "heads_tall": height / head if head > 0 else 0.0}
    for result, (left, right) in _GIRTHS:
        found[result] = _girth(co, edges, float((at(left)[2] + at(right)[2]) / 2.0))
    found["shoulder_width"] = float(np.linalg.norm(at("shoulder_L") - at("shoulder_R")))
    found["arm_length"] = (path("shoulder_L", "elbow_L", "wrist_L") + path("shoulder_R", "elbow_R", "wrist_R")) / 2.0
    found["leg_length"] = (path("hip_L", "knee_L", "ankle_L") + path("hip_R", "knee_R", "ankle_R")) / 2.0
    return found


def _views(views: object, concepts: Mapping[str, Any]) -> list[str]:
    if isinstance(views, str) or not isinstance(views, Sequence):
        raise TypeError(f"views must be a list of view names, not {shown(views)}")
    names: list[str] = []
    for view in views:
        name = _view_name(view)
        if name not in concepts:
            raise ValueError(f"views: the concept has no {name} view; it has {', '.join(concepts) or 'none'}")
        if name in names:
            raise ValueError(f"views: {name} is given twice")
        names.append(name)
    if not names:
        raise ValueError("views must name at least one of the concept's views")
    return names


def _box(value: object, what: str, shape: tuple[int, ...], origin: str | None) -> Box:
    """A region's box, [left, top, right, bottom] in concept pixels (top row first), or its mask's bounds."""
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)) and len(value) == 4 \
            and all(real(v) for v in value):
        left, top, right, bottom = (number(v, what) for v in value)
        if not (left < right and top < bottom):
            raise ValueError(f"{what} must be [left, top, right, bottom] with left < right and top < bottom, not "
                             f"{shown(value)}")
        return left, top, right, bottom
    mask = _mask_of(value, what, origin)
    if mask.shape != shape:
        raise ValueError(f"{what} is {mask.shape[1]} x {mask.shape[0]} pixels, not its view's {shape[1]} x {shape[0]}")
    rows, columns = np.nonzero(mask)
    if len(rows) == 0:
        raise ValueError(f"{what} is empty")
    return float(columns.min()), float(rows.min()), float(columns.max() + 1), float(rows.max() + 1)


def _boxes(regions: object, views: list[str], concepts: Mapping[str, Mapping[str, npt.NDArray[np.bool_]]],
           origin: str | None) -> dict[str, dict[str, Box]]:
    if regions is None:
        return {}
    if not isinstance(regions, Mapping):
        raise TypeError(f"regions must map views to {{region: box or mask}}, not {shown(regions)}")
    found: dict[str, dict[str, Box]] = {}
    for key, marked in cast(Mapping[object, object], regions).items():
        view = _view_name(key)
        if view not in views:
            raise ValueError(f"regions: {view} is not a fitted view ({', '.join(views)})")
        if not isinstance(marked, Mapping):
            raise TypeError(f"regions[{key!r}] must map regions to boxes or masks, not {shown(marked)}")
        boxes: dict[str, Box] = {}
        for region, value in cast(Mapping[object, object], marked).items():
            if not isinstance(region, str) or region not in REGIONS:
                raise ValueError(f"regions[{key!r}]: {shown(region)} is no region; regions: {', '.join(REGIONS)}")
            boxes[region] = _box(value, f"regions[{key!r}][{region!r}]", concepts[view]["all"].shape, origin)
        if boxes:
            found[view] = boxes
    return found


def _region_points(obj: bpy.types.Object, boxes: Mapping[str, Mapping[str, Box]]) -> dict[str, Ints]:
    """The vertices each marked region is the box of."""
    names = sorted({region for marked in boxes.values() for region in marked})
    needed = [mark for name in names if REGIONS[name][0] == "landmarks" for mark in REGIONS[name][1]]
    marks = _landmarks_of(obj, needed)
    found: dict[str, Ints] = {}
    for name in names:
        kind, members = REGIONS[name]
        if kind == "landmarks":
            found[name] = np.array([marks[mark] for mark in members], dtype=np.int64)
        else:
            inside = np.zeros(len(cast(bpy.types.Mesh, obj.data).vertices), dtype=np.bool_)
            for part in members:
                inside |= _part_mask(obj, part, domain="POINT")
            found[name] = np.flatnonzero(inside).astype(np.int64)
    return found


def _box_iou(a: Box, b: Box) -> float:
    width = min(a[2], b[2]) - max(a[0], b[0])
    height = min(a[3], b[3]) - max(a[1], b[1])
    inter = max(width, 0.0) * max(height, 0.0)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0.0 else 0.0


class _Scorer:
    """Renders the hero's silhouettes and projects its regions; counts the renders."""

    def __init__(self, obj: bpy.types.Object, views: list[str], concepts: Mapping[str, Mapping[str, Any]],
                 boxes: dict[str, dict[str, Box]], points: dict[str, Ints], yaws: dict[str, float],
                 marked: Marked | None) -> None:
        self.obj: bpy.types.Object = obj
        self.views: list[str] = views
        self.frames: dict[str, Any] = {view: _concept_frames({"all": concepts[view]["all"]}, view) for view in views}
        self.widths: dict[str, int] = {view: int(concepts[view]["all"].shape[1]) for view in views}
        self.boxes: dict[str, dict[str, Box]] = boxes
        self.points: dict[str, Ints] = points
        self.yaws: dict[str, float] = yaws
        self.marked: Marked | None = marked
        self.renders: int = 0

    def __call__(self) -> tuple[float, dict[str, float], dict[str, dict[str, float]]]:
        """The objective at the hero's current sliders, with each view's IoU and each region's."""
        ious: dict[str, float] = {}
        region_ious: dict[str, dict[str, float]] = {}
        co = _positions(self.obj) if self.boxes else None
        for view in self.views:
            yaw = self.yaws[view]
            drawn = np.ascontiguousarray((_buffer([self.obj], view, yaw, _SIZE, bare=True).tri >= 0)[::-1])
            self.renders += 1
            found, mirrored, scale, offset = _fit({"all": drawn}, self.frames[view], view)
            ious[view] = float(found["all"] or 0.0)
            if co is not None and view in self.boxes:
                region_ious[view] = {region: round(_box_iou(self._project(co, region, view, yaw, mirrored, scale,
                                                                           offset), box), 4)
                                     for region, box in self.boxes[view].items()}
        score = float(np.mean(list(ious.values())))
        marked = [iou for found in region_ious.values() for iou in found.values()]
        if marked:
            score += _REGION_WEIGHT * float(np.mean(marked))
        if self.marked is not None:
            score += _REGION_WEIGHT * self.marked.closeness(_slider_values(self.obj), math.radians(15.0))
        return score, ious, region_ious

    def _project(self, co: Floats, region: str, view: str, yaw: float, mirrored: bool, scale: float,
                 offset: list[float]) -> Box:
        """Region ``region``'s box in ``view``'s concept pixels, its points projected as the render's."""
        centre, radius = _world_bounds([self.obj], bpy.context.evaluated_depsgraph_get())
        direction, up = _turned(view, yaw)
        view_matrix, projection = _look(direction, up, centre, radius)
        clip = np.array(cast(Any, projection @ view_matrix), dtype=np.float64)
        points = co[self.points[region]] @ clip[:3, :3].T + clip[:3, 3]
        xs = scale * (points[:, 0] + 1.0) * 0.5 * _SIZE + offset[0]
        ys = scale * (1.0 - points[:, 1]) * 0.5 * _SIZE + offset[1]
        if mirrored:
            xs = self.widths[view] - xs
        return float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())


def _sensitivity(obj: bpy.types.Object, names: list[str], views: list[str], yaws: Mapping[str, float],
                 points: Mapping[str, Ints]) -> dict[str, tuple[float, float]]:
    """
    Each key's reach over its range, seen across each view: the most it moves any vertex, in rows
    of the framed silhouette, and the most it moves a marked region's point, in render pixels.
    """
    mesh = cast(bpy.types.Mesh, obj.data)
    keys = mesh.shape_keys
    assert keys is not None
    co = np.zeros(len(mesh.vertices) * 3)
    matrix = np.array(cast(Any, obj.matrix_world), dtype=np.float64)[:3, :3]

    def shape(block: bpy.types.ShapeKey) -> Floats:
        block.data.foreach_get("co", co)
        return co.reshape(-1, 3) @ matrix.T

    with ExitStack() as cleanup:
        _ = outline_off(obj, cleanup)
        _centre, radius = _world_bounds([obj], bpy.context.evaluated_depsgraph_get())
        # The framed silhouette is the figure's height in _ROWS rows.
        row = float(np.ptp(_positions(obj)[:, 2])) / _ROWS
    pixel = 2.0 * radius * 1.05 / _SIZE
    directions = [np.array(cast(Any, _turned(view, yaws[view])[0]), dtype=np.float64) for view in views]
    marked = np.unique(np.concatenate(list(points.values()))) if points else np.zeros(0, dtype=np.int64)
    limits = _slider_ranges()
    found: dict[str, tuple[float, float]] = {}
    for name in names:
        block = keys.key_blocks[name]
        move = shape(block) - shape(block.relative_key)
        low, high = limits[name]
        move *= max(abs(low), abs(high))
        seen = [np.linalg.norm(move - (move @ d)[:, None] * d[None, :] / float(d @ d), axis=1) for d in directions]
        across = np.max(seen, axis=0)
        found[name] = (float(across.max()) / row, float(across[marked].max()) / pixel if len(marked) else 0.0)
    return found


def _keys(keys: object, limits: Mapping[str, tuple[float, float]]) -> list[str] | None:
    if keys is None:
        return None
    if isinstance(keys, str) or not isinstance(keys, Sequence):
        raise TypeError(f"keys must be a list of slider names, or None, not {shown(keys)}")
    given = list(keys)
    for name in given:
        if not isinstance(name, str):
            raise TypeError(f"keys: slider names must be strings, not {shown(name)}")
    unknown = sorted({cast(str, name) for name in given if name not in limits})
    if unknown:
        raise ValueError(f"keys: no sliders named {', '.join(unknown)}; agent.hero.sliders.ranges() lists them")
    names = list(dict.fromkeys(cast(list[str], given)))
    if not names:
        raise ValueError("keys must name at least one slider")
    return names


def _set_values(obj: bpy.types.Object, values: Mapping[str, float]) -> None:
    keys = cast(bpy.types.Mesh, obj.data).shape_keys
    assert keys is not None
    for name, value in values.items():
        keys.key_blocks[name].value = value


@returns("values", "iou", "region_iou", "candidates", "history", "yaws")
def to_concept(obj: bpy.types.Object, concept: Mapping[str, Any], *, views: Sequence[str] | None = None,
               regions: Mapping[str, Mapping[str, Any]] | None = None, keys: Sequence[str] | None = None,
               budget: int = 300, seed: int = 0, top_k: int = 4, origin: str | None = None,
               yaw_range: float = 15.0, marks: Mapping[str, Mapping[str, Sequence[float]]] | None = None
               ) -> dict[str, Any]:
    """
    Fit the hero's sliders to a concept sheet, from their current values. The objective is the
    mean over ``views`` of the silhouette IoU (as ``agent.gate.check`` measures it, after
    ``agent.reference.align`` turns the hero to each view), plus 0.5 times the mean IoU of the
    marked regions' boxes with the boxes of their landmarks (or parts) as projected, and 0.5 times how well the landmarks
    fit their marks. The search is
    coordinate descent over the keys, the furthest-reaching first: each tries a step up and down
    (a quarter of its range at first) and keeps one that scores better, else halves its step
    (down to 1/64 of its range). When every step is spent, ``align`` finds each view's yaw again
    from where it settled (the neutral hero's proportions can mislead it into a turn), and the
    steps start over while that turns the hero or the last round moved it, until ``budget``
    renders are spent. The hero's sliders are left as they were.

    The sliders reach a few centimetres. For a figure built differently, and for one whose hair, skirt or hat hides its
    outline, mark its landmarks and give it what :func:`agent.hero.marks.fit` finds first; then refine it here, with the same
    ``marks``, which keep the outline from pulling it out of place.

    :param obj: The hero's mesh object with its sliders (:func:`agent.hero.sliders.build`).
    :param concept: The concept's views, as ``agent.gate.check`` takes them: ``{view: mask}`` or
        ``{view: {region: mask}}`` (only the whole silhouette, ``"all"``, is fitted).
    :param views: The concept's views to fit ("side" means "right"); None: every view it gives.
    :param regions: Boxes the agent marked on the concept: ``{view: {region: box or mask}}``, a
        region one of :data:`REGIONS`, a box ``[left, top, right, bottom]`` in the view's pixels
        (top row first), a mask (as a concept's) taken as its bounds.
    :param keys: The sliders to fit, best those the concept differs in; None: those of
        :data:`DEFAULT_KEYS` that move the silhouette by a framed row over their range, or a
        marked region by a render pixel.
    :param budget: The most renders: ``align`` takes 15 per view each time (one with ``yaw_range``
        0), each try one per view.
    :param seed: Picks which way each key is tried first.
    :param top_k: How many of the best distinct slider sets ``candidates`` lists.
    :param origin: Row order of arrays in ``concept`` and ``regions``: 'TOP' or 'BOTTOM'.
    :param yaw_range: The most ``align`` turns the hero either way, in degrees (0 to 180); 0 holds
        each view straight on, for a sheet drawn without a turn whose costume or pose would
        otherwise mislead ``align`` into one.
    :param marks: Landmarks marked on drawings, as ``agent.hero.marks.fit`` takes them: of these views or others.
    :returns: ``values`` ({key: value}, the best), ``iou`` ({view: IoU} at the best),
        ``region_iou`` ({view: {region: IoU}} at the best; {} without regions), ``candidates``
        (the ``top_k`` best distinct sets, best first: {"values", "score", "iou"}) and
        ``history`` (every try in order: {"key", "value", "score", "kept", "renders"}, the
        first the start, and each turn ``align`` finds again, with key and value None) and
        ``yaws`` ({view: degrees} the hero was turned to at the end).
    :raises TypeError: For arguments of the wrong type, naming them.
    :raises ValueError: For a concept without views, views it lacks, an unknown region or key, a
        bad box, a ``yaw_range`` outside 0 to 180, a ``budget`` too small for one try, or an ``obj`` without its sliders,
        landmarks or parts. The sliders are left as they were.
    """
    obj = _mesh_object(obj, "obj")
    start = dict(_slider_values(obj))
    limits = dict(_slider_ranges())
    concepts = _concepts(concept, origin)
    if not concepts:
        raise ValueError("concept must give at least one view's silhouette")
    fitted = _views(list(concepts) if views is None else views, concepts)
    boxes = _boxes(regions, fitted, concepts, origin)
    names = _keys(keys, limits)
    turn = number(yaw_range, "yaw_range", low=0.0, high=180.0)
    steps = _ALIGN_STEPS if turn > 0.0 else 1
    spend = whole(budget, "budget", low=1)
    first = steps * len(fitted) + len(fitted)
    if spend < first:
        raise ValueError(f"budget: {spend} renders cannot align {len(fitted)} views and try once; give at least "
                         f"{first}")
    rng = np.random.default_rng(whole(seed, "seed", low=0))
    best_k = whole(top_k, "top_k", low=1, high=1000)
    points = _region_points(obj, boxes)
    marked = None if marks is None else Marked(obj, marks)
    with ExitStack() as cleanup:
        cleanup.callback(_set_values, obj, start)
        _ = outline_off(obj, cleanup)
        yaws = {view: float(align([obj], concepts[view]["all"], view, yaw_range=turn, steps=steps, size=_SIZE,
                                  origin="TOP")["yaw"]) for view in fitted}
        reach = _sensitivity(obj, names or list(DEFAULT_KEYS), fitted, yaws, points)
        order = sorted(names or [name for name, (rows, pixels) in reach.items() if rows >= 1.0 or pixels >= 1.0],
                       key=lambda name: -max(reach[name]))
        score = _Scorer(obj, fitted, concepts, boxes, points, yaws, marked)
        score.renders = steps * len(fitted)
        current = {name: start[name] for name in order}
        best, ious, region_ious = score()
        tried: dict[tuple[float, ...], tuple[float, dict[str, float], dict[str, dict[str, float]]]] = {
            tuple(current.values()): (best, ious, region_ious)}
        history: list[dict[str, Any]] = [{"key": None, "value": None, "score": round(best, 6), "kept": True,
                                          "renders": score.renders}]
        first_step = {name: (limits[name][1] - limits[name][0]) * _FIRST_STEP for name in order}
        least = {name: (limits[name][1] - limits[name][0]) * _LAST_STEP for name in order}
        step = dict(first_step)
        spent, moved = False, False
        while not spent:
            if not any(step[name] >= least[name] for name in order):
                # Settled. The neutral hero's proportions can mislead align into a turn the fitted ones do not
                # want: find each view's yaw again from here, and start the steps over while the yaw or the
                # last round still moves it.
                if score.renders + first > spend:
                    break
                turned = {view: float(align([obj], concepts[view]["all"], view, yaw_range=turn, steps=steps,
                                            size=_SIZE, origin="TOP")["yaw"]) for view in fitted}
                score.renders += steps * len(fitted)
                if turned != score.yaws:
                    # Scores at the old yaw are no measure at the new one.
                    score.yaws = turned
                    best, ious, region_ious = score()
                    tried = {tuple(current.values()): (best, ious, region_ious)}
                    history.append({"key": None, "value": None, "score": round(best, 6), "kept": True,
                                    "renders": score.renders})
                elif not moved:
                    break
                step, moved = dict(first_step), False
            for name in order:
                if step[name] < least[name]:
                    continue
                low, high = limits[name]
                kept = False
                for sign in rng.permutation([1.0, -1.0]).tolist():
                    value = min(max(current[name] + sign * step[name], low), high)
                    trial = {**current, name: value}
                    signature = tuple(trial.values())
                    if value == current[name] or signature in tried:
                        continue
                    if score.renders + len(fitted) > spend:
                        spent = True
                        break
                    _set_values(obj, trial)
                    tried[signature] = found = score()
                    kept = found[0] > best + _GAIN
                    history.append({"key": name, "value": value, "score": round(found[0], 6), "kept": kept,
                                    "renders": score.renders})
                    if kept:
                        current, (best, ious, region_ious) = trial, found
                        moved = True
                        break
                _set_values(obj, current)
                if spent:
                    break
                if not kept:
                    step[name] /= 2.0
        best_signature = tuple(current.values())
        # The best first, though a try within _GAIN of it scored a hair higher without being kept.
        ranked = sorted(tried.items(), key=lambda item: (item[0] != best_signature, -item[1][0]))[:best_k]
        candidates = [{"values": dict(zip(order, signature, strict=True)), "score": round(found[0], 6),
                       "iou": found[1]} for signature, found in ranked]
    return {"values": current, "iou": ious, "region_iou": region_ious, "candidates": candidates, "history": history,
            "yaws": dict(score.yaws)}
