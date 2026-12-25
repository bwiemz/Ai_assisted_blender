# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""How something broken comes apart: what strikes it, what holds it, what it lands on, and the keyframes of that."""

from __future__ import annotations

import math
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from typing import Any, cast

import _agent
import bpy
import numpy as np
import numpy.typing as npt
from mathutils import Matrix

from .._breakage import KINDS
from .._nearest import Surface
from .._space import gather
from ..mocap._pose import channelbag
from ._out import Broken, rest_of

__all__ = ("CONSTANT", "LINEAR", "Blow", "Motion", "Stage", "bake", "blow_of", "changes", "curve", "matrices_of", "run",
           "stage_of", "strengths", "turns")

Floats = npt.NDArray[np.float64]
Ints = npt.NDArray[np.int64]
_G = 9.81
#: The most triangles of the surroundings that count; the nearest do.
_MOST = 600_000
#: Steps between two frames, for what is small and for what is as large as a house's parts.
_STEPS_SMALL, _STEPS_LARGE = 10, 6


@dataclass
class Stage:
    """
    Everything as it stands before the blow, in the world.

    :ivar turn: The empty's rotation.
    :ivar hulls: Per piece its convex shapes, from its centre.
    :ivar low, high: Of each piece.
    :ivar bonds: Per joint the blow (N s) that breaks it, and the weight (N) it carries.
    :ivar around: What stands around, as points and triangles.
    :ivar near: The pieces that touch something around.
    """

    turn: Floats
    centers: Floats
    masses: Floats
    hulls: list[list[Floats]]
    low: Floats
    high: Floats
    kinds: list[str]
    links: Ints
    bonds: Floats
    around: list[tuple[Floats, npt.NDArray[np.int32]]]
    floor: float | None
    near: npt.NDArray[np.bool_]

    @property
    def size(self) -> Floats:
        return self.high.max(axis=0) - self.low.min(axis=0)

    @property
    def middle(self) -> Floats:
        return (self.high.max(axis=0) + self.low.min(axis=0)) / 2.0


@dataclass
class Blow:
    """
    What makes it break.

    :ivar events: Per piece that comes off by itself: its time, the piece, its velocity (3), its spin (3).
    :ivar weak: What the joints' strength is multiplied by.
    :ivar anchors: Per piece what tears it off what it stands on (N s); 0: it is not fixed.
    :ivar lift: How much higher than it stands it starts.
    """

    events: Floats
    weak: float
    anchors: Floats
    lift: float = 0.0


@dataclass
class Motion:
    """``frames`` x pieces x 7: centre and rotation (w, x, y, z); and per piece the frame it came loose, or -1."""

    places: Floats
    freed: Ints
    breaks: int


def _surroundings(without: Collection[bpy.types.Object], low: Floats, high: Floats
                  ) -> list[tuple[Floats, npt.NDArray[np.int32]]]:
    """The triangles of the scene in a box."""
    out: list[tuple[Floats, npt.NDArray[np.int32]]] = []
    for copy in gather(without):
        if np.any(copy.corners.max(axis=0) < low) or np.any(copy.corners.min(axis=0) > high):
            continue
        points = copy.positions(0.0)
        triangles = copy.triangles
        corners = points[triangles]
        there = np.all((corners.max(axis=1) >= low) & (corners.min(axis=1) <= high), axis=1)
        if not there.any():
            continue
        used, where = np.unique(triangles[there], return_inverse=True)
        out.append((points[used], where.reshape(-1, 3).astype(np.int32)))
    return out


def stage_of(broken: Broken, movers: Collection[bpy.types.Object], floor: float | None, around: bool) -> Stage:
    """What there is before the blow. ``floor``: the height of level ground; None: found."""
    world = broken.empty.matrix_world
    place, turn_, scale = world.decompose()
    if max(abs(v - 1.0) for v in scale) > 1e-4:
        raise ValueError(f"{broken.empty.name!r} is scaled: put its scale back to 1 and shatter a larger or smaller original")
    turn = np.array(cast(Any, turn_.to_matrix()))
    centers = broken.centers @ turn.T + np.array(place[:])
    hulls = [[points @ turn.T for points in broken.hulls(k)] for k in range(len(broken.pieces))]
    low = np.array([np.min([h.min(axis=0) for h in shapes], axis=0) for shapes in hulls]) + centers
    high = np.array([np.max([h.max(axis=0) for h in shapes], axis=0) for shapes in hulls]) + centers
    size = high.max(axis=0) - low.min(axis=0)
    reach = 1.5 * float(size.max()) + 4.0
    own = {*broken.empty.children, *movers, *(bpy.data.objects[name] for name in broken.record["hidden"]
                                              if name in bpy.data.objects)}
    box = (low.min(axis=0) - reach, high.max(axis=0) + reach)
    statics = _surroundings(own, *box) if around else []
    if sum(len(triangles) for _points, triangles in statics) > _MOST:
        statics = _nearest_first(statics, (box[0] + box[1]) / 2.0)
    tolerance = float(np.clip(0.004 * size.max(), 0.002, 0.03))
    near = np.zeros(len(centers), dtype=np.bool_)
    if statics:
        first = np.cumsum([0, *(len(points) for points, _triangles in statics)])
        surface = Surface(np.concatenate([points for points, _triangles in statics]),
                          np.concatenate([triangles + first[k] for k, (_points, triangles) in enumerate(statics)]))
        clouds = [np.concatenate(shapes) + centers[k] for k, shapes in enumerate(hulls)]
        owner = np.repeat(np.arange(len(clouds)), [len(cloud) for cloud in clouds])
        found = surface.nearest(np.concatenate(clouds), reach=tolerance)
        near = np.bincount(owner, found.triangle >= 0, minlength=len(centers)) > 0
    bottom = float(low[:, 2].min())
    if floor is None:
        # Past the edge of the ground there is, or where there is none, it goes on level.
        floor = min([bottom, *(float(points[:, 2].min()) for points, _triangles in statics)])
    near |= low[:, 2] < floor + tolerance
    bonds = strengths(broken, (high - low).max(axis=1))
    return Stage(turn, centers, broken.masses, hulls, low, high, broken.kinds, broken.links, bonds, statics, floor, near)


def strengths(broken: Broken, longest: Floats) -> Floats:
    """Per joint the blow (N s) that breaks it, and the weight (N) it carries. ``longest``: each piece's longest side."""
    areas = broken.joints[:, 0]
    # Glued, nailed or let in: two parts that touch at all hold at least by some of their size.
    least = 0.05 * np.minimum(longest[broken.links[:, 0]], longest[broken.links[:, 1]]) ** 2
    cracked = broken.joints[:, 4] > 0.0
    share = np.where(cracked, 1.0, 0.6) * np.where(cracked, areas, np.maximum(areas, least))
    each = np.array([(KINDS[kind].tough, KINDS[kind].hold) for kind in broken.kinds])
    return np.minimum(each[broken.links[:, 0]], each[broken.links[:, 1]]) * share[:, None]


def _nearest_first(statics: list[tuple[Floats, npt.NDArray[np.int32]]], middle: Floats
                   ) -> list[tuple[Floats, npt.NDArray[np.int32]]]:
    """The triangles nearest to a place, as many as count."""
    away = [np.linalg.norm(points[triangles].mean(axis=1) - middle, axis=1) for points, triangles in statics]
    limit = float(np.partition(np.concatenate(away), _MOST)[_MOST])
    return [(points, triangles[far < limit]) for (points, triangles), far in zip(statics, away, strict=True)
            if (far < limit).any()]


def _anchored(stage: Stage, held: str) -> Floats:
    """What tears each piece off what it is fixed to; 0 for those that are not."""
    size, low, high = stage.size, stage.low, stage.high
    bottom, top = low[:, 2].min(), high[:, 2].max()
    near = stage.near.copy()
    footing = high[:, 2].min() if len(low) else bottom
    at_foot = low[:, 2] < bottom + 0.02 * (top - bottom) + 1e-4
    thin = float(np.sort(size)[0]) < 0.06 * float(np.sort(size)[1])
    pane = thin and all(KINDS[kind].pattern == "WEB" for kind in stage.kinds)
    if held == "AUTO":
        light = stage.masses.sum() < 400.0 and size.max() < 2.6
        beside = near & (low[:, 2] > bottom + 0.1 * (top - bottom))
        if pane and size[2] > 0.3 * size.max():
            held = "EDGES"
        elif beside.any():
            held = "TOUCHING"
        else:
            held = "NOTHING" if light else "GROUND"
    if held == "NOTHING":
        chosen = np.zeros(len(low), dtype=np.bool_)
    elif held == "EDGES":
        across = int(np.argsort(size)[1]), int(np.argsort(size)[2])
        margin = 0.004 * size.max()
        chosen = np.any([(low[:, k] < low[:, k].min() + margin) | (high[:, k] > high[:, k].max() - margin)
                         for k in across], axis=0)
    elif held == "TOUCHING":
        chosen = near if near.any() else at_foot
    else:
        chosen = at_foot | (near & (low[:, 2] < footing))
    tough = np.array([KINDS[kind].tough for kind in stage.kinds])
    sides = np.sort(high - low, axis=1)
    return np.where(chosen, 0.5 * tough * sides[:, 2] * np.maximum(sides[:, 1] * 0.3, sides[:, 0]), 0.0)


def blow_of(way: str, stage: Stage, at: Floats, toward: Floats, strength: float, held: str, height: float | None,
            seed: int) -> Blow:
    """What a way of breaking does to something. ``at`` and ``toward``: where it is hit, and which way (a unit vector)."""
    rng = np.random.default_rng(seed)
    count = len(stage.centers)
    size = stage.size
    span = float(np.linalg.norm(size))
    events: list[tuple[float, int, Floats, Floats]] = []
    away = stage.centers - at
    # From the blow to the nearest of a piece, not to its middle: a long beam is hit too.
    distance = np.linalg.norm(np.maximum(np.maximum(stage.low - at, at - stage.high), 0.0), axis=1)
    distance = 0.5 * distance + 0.5 * np.linalg.norm(away, axis=1)
    outward = away / np.maximum(np.linalg.norm(away, axis=1), 1e-9)[:, None]
    light = np.clip((np.median(stage.masses) / stage.masses) ** 0.2, 0.6, 1.7)
    speed = (3.0 + 1.6 * math.sqrt(span)) * strength**0.5
    glass = np.array([KINDS[kind].pattern == "WEB" for kind in stage.kinds])
    if way == "HIT":
        broad = np.sort(size)
        reach = 0.16 * float(math.sqrt(broad[2] * broad[1])) * strength**0.6
        struck = distance < max(reach, float(np.partition(distance, min(2, count - 1))[min(2, count - 1)]) * 1.001)
        for k in np.flatnonzero(struck):
            share = max(1.0 - 0.6 * distance[k] / max(reach, 1e-9), 0.25)
            spread = outward[k] - toward * float(outward[k] @ toward)
            velocity = speed * share * light[k] * (toward + 0.35 * spread + rng.normal(0.0, 0.1, 3))
            events.append((0.012 * distance[k] / max(reach, 1e-9), int(k), velocity, rng.normal(0.0, 3.0, 3)))
        # A pane that is hit comes down all of it, but for shards that stay in the frame.
        panes = glass & ~struck
        if panes.any() and glass[struck].any():
            joined = _same(count, stage.links, glass)
            hit = np.unique(joined[struck & glass])
            for k in np.flatnonzero(panes & np.isin(joined, hit)):
                if rng.random() < 0.88:
                    late = 0.03 + 0.5 * rng.random() ** 2 * min(1.0, distance[k] / max(3.0 * reach, 1e-9))
                    velocity = 0.12 * speed * toward * rng.random() + rng.normal(0.0, 0.15, 3)
                    events.append((late, int(k), velocity, rng.normal(0.0, 0.8, 3)))
        weak = 1.0 / strength**0.5
    elif way == "BLAST":
        reach = 0.42 * span * strength**0.5
        for k in np.flatnonzero(distance < reach):
            share = (1.0 - distance[k] / reach) ** 0.7
            velocity = 2.1 * speed * share * light[k] * (outward[k] + (0.0, 0.0, 0.3) + rng.normal(0.0, 0.14, 3))
            events.append((0.08 * distance[k] / reach, int(k), velocity, rng.normal(0.0, 5.0 * share, 3)))
        weak = 0.5 / strength**0.5
    elif way == "COLLAPSE":
        low, high = stage.low[:, 2].min(), stage.high[:, 2].max()
        # It starts on the side of ``at`` and runs through; what gives way is not blown out, only no longer held.
        side = np.where(np.abs(toward[:2]).max() > 0.0, toward[:2], (1.0, 0.0))
        run_ = (stage.centers[:, :2] - stage.middle[:2]) @ side
        run_ = (run_ - run_.min()) / max(float(np.ptp(run_)), 1e-9)
        for k in np.flatnonzero(stage.centers[:, 2] < low + 0.22 * (high - low)):
            if rng.random() < 0.85:
                velocity = rng.normal(0.0, 0.25 * strength, 3) * (1.0, 1.0, 0.2)
                events.append((0.5 * float(run_[k]) + 0.08 * rng.random(), int(k), velocity, rng.normal(0.0, 0.5, 3)))
        weak = 0.3 / strength
    else:  # DROP and RAM: what it meets does it
        weak = (0.5 if way == "DROP" else 1.0) / strength
    if way == "DROP":
        clear = float(stage.low[:, 2].min()) - _under(stage)
        lift = height - clear if height is not None else (0.0 if clear > 0.15 * float(size[2]) else 1.2 + 0.5 * float(size[2]))
        return Blow(np.zeros((0, 8)), weak, np.zeros(count), lift)
    events.sort(key=lambda one: one[0])
    table = np.array([(time, float(k), *velocity, *spin) for time, k, velocity, spin in events]).reshape(-1, 8)
    return Blow(table, weak, _anchored(stage, held) / max(strength, 1e-3))


def _same(count: int, links: Ints, some: npt.NDArray[np.bool_]) -> Ints:
    """Per piece which body of ``some`` it is part of, by the links between them."""
    pairs = links[some[links].all(axis=1)] if len(links) else links
    return np.frombuffer(_agent.edge_components(count, pairs.astype(np.int32).ravel())[0], dtype=np.int32).astype(np.int64)


def _under(stage: Stage) -> float:
    """How high what is below it is."""
    level = -math.inf if stage.floor is None else stage.floor
    if stage.around:
        bottom = float(stage.low[:, 2].min())
        low = stage.centers[stage.low[:, 2] < bottom + 0.3 * float(stage.size[2]) + 1e-6].copy()
        low[:, 2] = stage.low[:, 2].min() + 1e-3
        for points, triangles in stage.around:
            hits, far = Surface(points, triangles).cast(low, np.tile((0.0, 0.0, -1.0), (len(low), 1)))
            if (hits >= 0).any():
                level = max(level, bottom + 1e-3 - float(far[hits >= 0].min()))
    return level


def run(stage: Stage, blow: Blow, movers: Sequence[tuple[Floats, Floats]], *, frames: int, fps: float, seed: int) -> Motion:
    """What happens. ``movers``: what moves through it, each as the corners of its hull, and a 4 x 4 matrix per frame."""
    shapes = [points for hulls in stage.hulls for points in hulls]
    count = len(stage.centers)
    centers = stage.centers + (0.0, 0.0, blow.lift)
    steps = _STEPS_LARGE if np.median((stage.high - stage.low).max(axis=1)) > 0.8 else _STEPS_SMALL
    places, freed, breaks = _agent.rigid_break(
        np.concatenate(shapes).astype(np.float64),
        np.cumsum([0, *(len(points) for points in shapes)]).astype(np.int32),
        np.repeat(np.arange(count), [len(hulls) for hulls in stage.hulls]).astype(np.int32),
        centers.astype(np.float64), stage.masses.astype(np.float64),
        np.array([KINDS[kind].friction for kind in stage.kinds]), np.array([KINDS[kind].bounce for kind in stage.kinds]),
        blow.anchors.astype(np.float64), stage.links.astype(np.int32).ravel(),
        (stage.bonds * blow.weak).astype(np.float64).ravel(), blow.events.astype(np.float64).ravel(),
        [(points.astype(np.float64).ravel(), triangles.astype(np.int32).ravel()) for points, triangles in stage.around],
        [(points.astype(np.float64).ravel(), matrices.astype(np.float64).ravel()) for points, matrices in movers],
        frames=frames, fps=fps, substeps=steps, gravity=(0.0, 0.0, -_G), velocity=(0.0, 0.0, 0.0),
        spin=(0.0, 0.0, 0.0), floor=stage.floor, seed=seed)
    return Motion(np.frombuffer(places, dtype=np.float64).reshape(frames, count, 7),
                  np.frombuffer(freed, dtype=np.int32).astype(np.int64), len(breaks) // 48)


def matrices_of(objects: Sequence[bpy.types.Object], first: int, frames: int) -> list[tuple[Floats, Floats]]:
    """What moves through: the corners of each object's hull, its scale in them, and its place at every frame."""
    scene = bpy.context.scene
    assert scene is not None
    before = scene.frame_current, scene.frame_subframe
    paths: list[list[Floats]] = [[] for _ in objects]
    shapes: list[Floats] = []
    try:
        for frame in range(first, first + frames):
            scene.frame_set(frame)
            depsgraph = bpy.context.evaluated_depsgraph_get()
            for k, obj in enumerate(objects):
                evaluated = obj.evaluated_get(depsgraph)
                place, turn, scale = evaluated.matrix_world.decompose()
                paths[k].append(np.array(cast(Any, Matrix.LocRotScale(place[:], turn, None))))
                if frame == first:
                    mesh = evaluated.to_mesh()
                    assert mesh is not None
                    points = np.empty(len(mesh.vertices) * 3, dtype=np.float32)
                    mesh.vertices.foreach_get("co", points)
                    evaluated.to_mesh_clear()
                    shapes.append(points.reshape(-1, 3).astype(np.float64) * np.array(scale[:]))
    finally:
        scene.frame_set(before[0], subframe=before[1])
    return [(shape, np.array(path)) for shape, path in zip(shapes, paths, strict=True)]


# -- Keyframes ---------------------------------------------------------------------------------------


def turns(a: Floats, b: Floats) -> Floats:
    """Quaternions multiplied, row by row, or one with every row."""
    w, x, y, z = np.moveaxis(a, -1, 0)
    p, q, r, s = np.moveaxis(b, -1, 0)
    return np.stack([w * p - x * q - y * r - z * s, w * q + x * p + y * s - z * r,
                     w * r - x * s + y * p + z * q, w * s + x * r - y * q + z * p], axis=-1)


#: How Blender counts the ways between two keys.
CONSTANT, LINEAR = 0, 1


def curve(bag: Any, path: str, index: int, frames: Floats, values: Floats, between: int) -> None:
    curve = bag.fcurves.new(path, index=index)
    points = curve.keyframe_points
    points.add(len(frames))
    points.foreach_set("co", np.column_stack([frames, values]).astype(np.float32).ravel())
    points.foreach_set("interpolation", np.full(len(frames), between, dtype=np.int32))
    curve.update()


def changes(rows: Floats, reach: float) -> npt.NDArray[np.bool_]:
    """The frames of a movement that need a key: all but those where nothing has moved before or after."""
    moved = np.any(np.abs(np.diff(rows, axis=0)) > (reach, reach, reach, 2e-4, 2e-4, 2e-4, 2e-4), axis=1)
    keep = np.concatenate([[True], moved]) | np.concatenate([moved, [True]])
    return keep


def bake(broken: Broken, stage: Stage, motion: Motion, first: int) -> int | None:
    """
    Key the movement, in one action with a slot for each piece.

    :param first: The frame of the first row.
    :return: The frame from which its pieces are seen in place of the whole; None when it stays whole.
    """
    frames = len(motion.places)
    parted = _parted(stage, motion)
    split = int(parted[parted >= 0].min()) if (parted >= 0).any() else None
    # One frame before they part they are still where they were in the whole.
    swap = None if split is None else first + max(split - 1, 0)
    action = bpy.data.actions.new(f"{broken.empty.name} Break")
    world = broken.empty.matrix_world
    home = np.array(cast(Any, world.inverted_safe()))
    whole, back = np.array(world.to_quaternion()[:]), np.array(world.to_quaternion().conjugated()[:])
    times = first + np.arange(frames, dtype=np.float64)
    reach = max(2e-4 * float(stage.size.max()), 1e-5)

    def rows_of(k: int, rest: Matrix, offset: Floats) -> Floats:
        """Where something fixed to piece ``k`` goes, in the empty's space; ``offset``: from its centre, at rest."""
        turn = motion.places[:, k, 3:7]
        rows = np.empty((frames, 7))
        rows[:, :3] = (motion.places[:, k, :3] + _rotated(turn, offset)) @ home[:3, :3].T + home[:3, 3]
        rows[:, 3:] = turns(back, turns(turn, turns(whole, np.array(rest.to_quaternion()[:]))))
        # A quaternion and its opposite are one rotation; from one to the other would be a full turn.
        jumps = np.einsum("ij,ij->i", rows[1:, 3:], rows[:-1, 3:]) < 0.0
        rows[:, 3:] *= np.cumprod(np.concatenate([[1.0], np.where(jumps, -1.0, 1.0)]))[:, None]
        return rows

    def key(obj: bpy.types.Object, rows: Floats | None, is_whole: bool) -> None:
        slot = action.slots.new('OBJECT', obj.name)
        bag = channelbag(action, slot, create=True)
        obj.rotation_mode = 'QUATERNION'
        if rows is not None:
            keep = changes(rows, reach)
            for index in range(7):
                path, at = ("location", index) if index < 3 else ("rotation_quaternion", index - 3)
                curve(bag, path, at, times[keep], rows[keep, index], LINEAR)
        if swap is not None:
            for path in ("hide_viewport", "hide_render"):
                curve(bag, path, 0, np.array([swap - 1.0, float(swap)]), np.array([1.0, 0.0])[::-1 if is_whole else 1],
                       CONSTANT)
        animation = obj.animation_data_create()
        assert animation is not None
        animation.action, animation.action_slot = action, slot

    for k, obj in enumerate(broken.pieces):
        still = np.abs(motion.places[:, k, :3] - stage.centers[k]).max() < reach
        key(obj, None if still else rows_of(k, rest_of(obj), np.zeros(3)), False)
    end = frames if split is None else split + 1
    for obj in broken.wholes:
        rows = None
        if np.abs(motion.places[:end, :, :3] - stage.centers).max() > reach:
            rest = rest_of(obj)
            rows = rows_of(0, rest, stage.turn @ (np.array(rest.to_translation()[:]) - broken.centers[0]))
            rows[end:] = rows[end - 1]
        key(obj, rows, True)
    return swap


def _rotated(turns: Floats, vectors: Floats) -> Floats:
    """Vectors turned by quaternions, or one vector by each of them."""
    xyz = turns[:, 1:]
    cross = 2.0 * np.cross(xyz, vectors)
    return vectors + turns[:, :1] * cross + np.cross(xyz, cross)


def _parted(stage: Stage, motion: Motion) -> Ints:
    """Per piece the first frame at which it no longer goes with the largest that holds longest; -1 for never."""
    base = int(np.argmax(stage.masses + np.where(motion.freed < 0, 1e12, 0.0)))
    rest = stage.centers - stage.centers[base]
    out = np.full(len(rest), -1, dtype=np.int64)
    reach = max(1e-3 * float(stage.size.max()), 1e-4)
    for frame, places in enumerate(motion.places):
        want = places[base, :3] + _rotated(np.tile(places[base, 3:7], (len(rest), 1)), rest)
        out[(out < 0) & (np.linalg.norm(places[:, :3] - want, axis=1) > reach)] = frame
    return out
