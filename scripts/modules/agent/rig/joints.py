# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Joints that bend like flesh.

A skin that follows its bones by weights alone gets thin at a bent joint, is crushed on the inside and goes through itself
where the limb meets the body. :func:`correct` gives a joint the shape its skin takes when it keeps, as far as it can, the
form it has at rest: thick where it was thick, folded along one crease with neither side past the other. The shapes are
shape keys driven by the bone (``agent.rig.add_pose_driver``), one for each pose given, blending in between.
:func:`follow` gives what is worn on the skin the same shapes, so that the skin does not come through it.

Typical use::

    agent.rig.joints.correct(body, rig, "lowerarm_l", {"half": ("flex", 60), "full": ("flex", 120)}, name="elbow_l")
    agent.rig.joints.follow(sleeve, body)
"""

from __future__ import annotations

__all__ = ("correct", "follow")

from collections.abc import Mapping
from itertools import combinations
from typing import Any, cast, final

import bpy
import numpy as np
import numpy.typing as npt
from mathutils import Euler, Quaternion, Vector
from mathutils.bvhtree import BVHTree

from .. import _weights
from .._nearest import Surface
from .._numbers import number, shown
from .._posing import evaluated_positions, posing
from .._result import returns
from ..skin import BoneRotation, resolve_pose
from .rbf import (
    _specs,  # pyright: ignore[reportPrivateUsage]  (the pose drivers an armature has)
    add_pose_driver,
    make_corrective,
)

Floats = npt.NDArray[np.float64]
Singles = npt.NDArray[np.float32]
Ints = npt.NDArray[np.int64]
Flags = npt.NDArray[np.bool_]

_ROUNDS = 60  # the most rounds of turning each point's surroundings and placing all points
_CLOSE = 0.0006  # they end once no point moves further than this, in lengths of the bone
_REACH = 0.5  # how far from the joint the skin gives way, in lengths of the bone
_FREE = 0.6  # within this share of the reach the skin goes where it wants; from there on it is held more and more
_LOOSE, _FIRM = 0.08, 4.0  # how strongly it is held there, and at the end of the reach
_LONG = 0.1  # how strong the longest ties are, those through a limb, to the usual one's 1
_PRESS = 2.0  # how strongly skin that is past the crease is pressed back
_APART = 0.0015  # how far from the crease the skin stays on either side, in lengths of the bone
_TRIES = 4  # how often to look for skin that still goes through
_FADE = 0.8  # the pose driver's radius, in the distances from each pose to the next
_SEEN = 0.0001  # a shape that moves nothing further than this, in metres, is left out
_STEPS = 5  # of placing all points, in each round


def _edges(mesh: bpy.types.Mesh) -> Ints:
    ends = np.empty(len(mesh.edges) * 2, dtype=np.int32)
    mesh.edges.foreach_get("vertices", ends)
    return ends.reshape(-1, 2).astype(np.int64)


def _ties(mesh: bpy.types.Mesh) -> Ints:
    """The edges and the faces' diagonals, which keep a face from being sheared flat."""
    corners = np.empty(len(mesh.loops), dtype=np.int32)
    mesh.loops.foreach_get("vertex_index", corners)
    firsts, sizes = np.empty(len(mesh.polygons), dtype=np.int32), np.empty(len(mesh.polygons), dtype=np.int32)
    mesh.polygons.foreach_get("loop_start", firsts)
    mesh.polygons.foreach_get("loop_total", sizes)
    pairs = [_edges(mesh)]
    for size in np.unique(sizes[sizes > 3]).tolist():
        faces = corners[firsts[sizes == size][:, None] + np.arange(size)]
        pairs += [faces[:, pair] for pair in combinations(range(size), 2)]
    both, count = np.concatenate(pairs).astype(np.int64), len(mesh.vertices)
    return np.stack(np.divmod(np.unique(both.min(axis=1) * count + both.max(axis=1)), count), axis=1)


def _unit(vector: Floats) -> Floats:
    return vector / max(float(np.linalg.norm(vector)), 1e-12)


def _sum(index: Ints, values: Floats, count: int) -> Floats:
    """``values`` (N, ...) summed into ``count`` rows by ``index``."""
    flat = values.reshape(len(values), -1)
    found = np.stack([np.bincount(index, weights=flat[:, k], minlength=count) for k in range(flat.shape[1])], axis=1)
    return found.reshape(count, *values.shape[1:])


def _turned(points: Floats, centre: Floats, turn: Floats, shares: Floats) -> Floats:
    """The points turned about the centre, each by its share of a rotation vector."""
    angle = float(np.linalg.norm(turn))
    if angle < 1e-9:
        return points.copy()
    axis, by, arm = turn / angle, (shares * angle)[:, None], points - centre
    return (centre + arm * np.cos(by) + np.cross(axis, arm) * np.sin(by)
            + axis * (arm @ axis)[:, None] * (1.0 - np.cos(by)))


@final
class _Skin:
    """The skin round a joint, which settles in a pose with its form at rest kept as far as it can be."""

    def __init__(self, rest: Floats, ties: Ints, held: Floats) -> None:
        """
        :param ties: The pairs of points that keep their distance.
        :param held: How strongly each point is held where it is put; infinite for one that is not of the joint.
        """
        free = np.flatnonzero(np.isfinite(held))
        near = np.unique(ties[np.isfinite(held)[ties].any(axis=1)])  # the free points and those next to them
        self.points: Ints = np.concatenate((free, np.setdiff1d(near, free)))
        self.count = len(free)
        row = np.full(len(rest), -1, dtype=np.int64)
        row[self.points] = np.arange(len(self.points))
        both = row[np.concatenate((ties, ties[:, ::-1]))]
        both = both[(both[:, 0] >= 0) & (both[:, 0] < self.count) & (both[:, 1] >= 0)]
        both = both[np.argsort(both[:, 0], kind="stable")]  # from each free point to each of its neighbours
        self.one, self.other = both[:, 0], both[:, 1]
        self.first = np.searchsorted(self.one, np.arange(self.count))
        self.outside = self.other >= self.count
        at = rest[self.points]
        self.was = (at[self.other] - at[self.one]).astype(np.float32)
        self.held = held[free, None].astype(np.float32)
        # Short ones count for more, or all of a stretch would go into them.
        long = np.linalg.norm(self.was, axis=1)
        self.weight = np.clip(np.median(long) / np.maximum(long, 1e-9), _LONG, 5.0).astype(np.float32)[:, None]
        self.inside = self.weight * ~self.outside[:, None]
        self.total = self.held + np.add.reduceat(self.weight, self.first)

    def _placed(self, at: Singles, to: Singles, press: float) -> Singles:
        """The free points where their neighbours, what holds them and what presses them balance, from where they are."""
        total = (self.total + press).astype(np.float32)
        short = to - total * at + np.add.reduceat(self.inside * at[self.other * ~self.outside], self.first)
        ready = short / total
        way, size = ready, (short * ready).sum(axis=0)
        for _ in range(_STEPS):
            across = total * way - np.add.reduceat(self.inside * way[self.other * ~self.outside], self.first)
            step = size / np.maximum((way * across).sum(axis=0), 1e-20)
            at, short = (at + step * way).astype(np.float32), short - step * across
            ready, before = short / total, size
            size = (short * ready).sum(axis=0)
            way = ready + size / np.maximum(before, 1e-20) * way
        return at

    def settle(self, start: Floats, side: Floats, plane: tuple[Floats, Floats, float] | None, pressed: Flags,
               close: float, first: Floats | None = None) -> Floats:
        """
        :param start: Where each point would be if the skin did not mind; those that are not free are there.
        :param side: 1 for what must stay on the limb's side of the crease, -1 for the body's.
        :param plane: A point of the crease, its normal toward the limb, and how far from it both sides stay.
        :param pressed: The points that the crease keeps back.
        :param close: It is done once no point moves further than this.
        :param first: Where to begin, near to where it ends (default: at the start).
        """
        middle = start[self.points].mean(axis=0)
        at = (start[self.points] - middle).astype(np.float32)
        free, wanted = slice(0, self.count), self.held * at[:self.count]
        if first is not None:
            at = (first[self.points] - middle).astype(np.float32)
        fixed = np.where(self.outside[:, None], at[self.other], 0.0)
        sides, kept = side[self.points[free]].astype(np.float32), pressed[self.points[free]]
        press = 0.0 if plane is None else _PRESS
        turns = np.tile(np.eye(3, dtype=np.float32), (len(at), 1, 1))

        def back(points: Singles) -> Singles:
            """The points, those that are past the crease put back on it."""
            if plane is None:
                return points
            normal = plane[1].astype(np.float32)
            past = np.minimum((points - (plane[0] - middle)) @ normal * sides - plane[2], 0.0) * kept
            return (points - (past * sides)[:, None] * normal).astype(np.float32)

        for tried in range(_ROUNDS):
            along = self.weight * (at[self.other] - at[self.one])
            spread = np.add.reduceat(along[:, :, None] * self.was[:, None, :], self.first)
            # Each turn follows its surroundings from where it was: a few small steps do, and flat ones do not flip.
            for _ in range(8 if tried == 0 else 2):
                now = turns[free]
                push = np.cross(now, spread, axis=1).sum(axis=2)
                push /= np.abs((now * spread).sum(axis=(1, 2)))[:, None] + 1e-12
                turns[free] = _rotations(push) @ now
            theirs = np.where(self.outside[:, None, None], turns[self.one], turns[self.other])
            mean = 0.5 * (turns[self.one] + theirs)
            pull = np.add.reduceat(self.weight * (fixed - (mean @ self.was[:, :, None])[:, :, 0]), self.first)
            before = at[free].copy()
            at[free] = self._placed(before, (pull + wanted + press * back(before)).astype(np.float32), press)
            if float(np.abs(at[free] - before).max()) < close:
                break
        result = start.copy()
        result[self.points[free]] = back(at[free]) + middle
        return result


def _rotations(vectors: Singles) -> Singles:
    """The rotation matrices of rotation vectors."""
    angle = np.linalg.norm(vectors, axis=1)
    x, y, z = (vectors / np.maximum(angle, 1e-9)[:, None]).T
    c, s = np.cos(angle), np.sin(angle)
    d = 1.0 - c
    return np.stack((c + x * x * d, x * y * d - z * s, x * z * d + y * s,
                     y * x * d + z * s, c + y * y * d, y * z * d - x * s,
                     z * x * d - y * s, z * y * d + x * s, c + z * z * d), axis=1).reshape(-1, 3, 3)


def _shares(obj: bpy.types.Object, armature: bpy.types.Object, bone: bpy.types.Bone) -> Floats:
    """How much of each point's weight is the bone's and that of what hangs on it."""
    bones = cast(bpy.types.Armature, armature.data).bones
    limb = {bone.name, *(b.name for b in bone.children_recursive)}
    groups = {g.index: int(g.name in limb) for g in obj.vertex_groups if g.name in bones and bones[g.name].use_deform}
    of_both = _weights.matrix(cast(bpy.types.Mesh, obj.data), groups, 2)
    return of_both[:, 1] / np.maximum(of_both.sum(axis=1), 1e-9)


def _around(edges: Ints, near: Flags, shares: Floats) -> Flags:
    """Of what is near the joint, what hangs together with the skin between the limb and the body."""
    crossing = (shares[edges[:, 0]] > 0.5) != (shares[edges[:, 1]] > 0.5)
    found = np.zeros(len(near), dtype=np.bool_)
    found[edges[crossing].ravel()] = True
    found &= near
    links = edges[near[edges].all(axis=1)]
    while True:
        more = links[found[links].any(axis=1)].ravel()
        if found[more].all():
            return found
        found[more] = True


@final
class _Surface:
    """The faces of the skin round a joint, to see where they go through each other."""

    def __init__(self, mesh: bpy.types.Mesh, near: Flags, side: Floats, rest: Floats) -> None:
        mesh.calc_loop_triangles()
        corners = np.empty(len(mesh.loop_triangles) * 3, dtype=np.int32)
        mesh.loop_triangles.foreach_get("vertices", corners)
        self.all: Ints = corners.reshape(-1, 3).astype(np.int64)
        self.near = self.all[near[self.all].any(axis=1)]
        self.points = np.flatnonzero(near)
        self.side = side
        self.crossed: set[tuple[int, int]] | None = None  # the pairs of faces that go through each other at rest
        _ = self.crossing(rest)

    def normals(self, at: Floats) -> Floats:
        """The way each point near the joint faces."""
        a, b, c = (at[self.near[:, k]] for k in range(3))
        across = np.cross(b - a, c - a)
        sums = _sum(self.near.ravel(), np.repeat(across, 3, axis=0), len(at))
        return sums / np.maximum(np.linalg.norm(sums, axis=1, keepdims=True), 1e-20)

    def across(self, at: Floats, joint: Flags) -> Ints:
        """For each point of the joint, the one straight through the limb from it: what keeps the limb thick."""
        tree = BVHTree.FromPolygons(at.tolist(), self.all.tolist())
        normals, pairs = self.normals(at), []
        for k in np.flatnonzero(joint).tolist():
            way = Vector((-normals[k]).tolist())
            hit, _normal, face, distance = tree.ray_cast(Vector(at[k].tolist()) + way * 1e-4, way)
            if hit is not None and face is not None and distance is not None and distance > 1e-3:
                corners = self.all[face]
                pairs.append((k, int(corners[np.argmin(np.linalg.norm(at[corners] - np.array(hit[:]), axis=1))])))
        return np.array(pairs, dtype=np.int64).reshape(-1, 2)

    def crossing(self, at: Floats) -> bool:
        """Whether faces near the joint go through each other that did not at rest."""
        tree = BVHTree.FromPolygons(at.tolist(), self.near.tolist())
        found = np.array(tree.overlap(tree), dtype=np.int64).reshape(-1, 2)
        found = found[found[:, 0] < found[:, 1]]
        one, other = self.near[found[:, 0]], self.near[found[:, 1]]
        apart = ~(one[:, :, None] == other[:, None, :]).any(axis=(1, 2))
        pairs = {(int(a), int(b)) for a, b in found[apart]}
        if self.crossed is None:
            self.crossed = pairs
        return bool(pairs - self.crossed)

    def through(self, at: Floats, by: float) -> Flags:
        """Which points are inside the body although they are on its surface: another part of it is over them."""
        if not self.crossing(at):
            return np.zeros(len(at), dtype=np.bool_)
        return self.under(at, by)

    def under(self, at: Floats, by: float) -> Flags:
        """As :meth:`through`, but without a look whether anything has changed."""
        tree = BVHTree.FromPolygons(at.tolist(), self.all.tolist())
        normals, found = self.normals(at), np.zeros(len(at), dtype=np.bool_)
        for k in self.points.tolist():
            way = Vector(normals[k].tolist())
            start, depth = Vector(at[k].tolist()) + way * by, 0
            for _ in range(12):
                hit, normal, _face, _distance = tree.ray_cast(start, way)
                if hit is None or normal is None:
                    break
                depth += 1 if normal.dot(way) > 0.0 else -1
                start = hit + way * (0.1 * by)
            found[k] = depth > 0
        return found

    def crease(self, at: Floats, inside: Flags, gap: float) -> tuple[Floats, Floats, float] | None:
        """The plane between what of the limb is in the body and what of the body is in the limb."""
        limb, body = inside & (self.side > 0.0), inside & (self.side < 0.0)
        if not limb.any() and not body.any():
            return None
        normals = self.normals(at)
        normal = normals[body].sum(axis=0) - normals[limb].sum(axis=0)
        middle = np.mean([at[part].mean(axis=0) for part in (limb, body) if part.any()], axis=0)
        return middle, _unit(normal), gap


@returns("name", "shape_keys", "points", "moved")
def correct(
    mesh_obj: bpy.types.Object,
    armature_obj: bpy.types.Object,
    bone: str,
    poses: Mapping[str, BoneRotation],
    *,
    name: str | None = None,
    reach: float = _REACH,
) -> dict[str, Any]:
    """
    Give a joint the shapes its skin takes when it bends like flesh.

    :param bone: The bone that turns; its head is the joint.
    :param poses: Name -> how the bone turns from the rest pose, as in ``agent.skin.resolve_pose``: a motion and
        degrees (``("flex", 90)``) or three angles. Give a joint that bends far one pose half-way too.
    :param name: The pose driver's name (default: the bone's). The shape keys are named ``rbf_<name>_<pose>``.
        Doing it again with the same name replaces them.
    :param reach: How far from the joint the skin gives way, in lengths of the bone.
    :return: ``name``, ``shape_keys``, ``points`` (how many points can move) and ``moved`` (pose -> how far the one
        that moved most did, in metres).
    :raises ValueError: If no skin joins the bone's and its parent's near the joint.
    """
    mesh, data = cast(bpy.types.Mesh, mesh_obj.data), cast(bpy.types.Armature, armature_obj.data)
    if bone not in data.bones:
        raise ValueError(f"{armature_obj.name!r} has no bone {bone!r}")
    if not poses:
        raise ValueError("no poses")
    if not 0.05 <= number(reach, "reach") <= 2.0:
        raise ValueError(f"reach must be 0.05 to 2, not {shown(reach)}")
    name = name or bone
    turning = data.bones[bone]
    world = armature_obj.matrix_world
    turns = {pose: Euler([float(np.radians(d)) for d in resolve_pose(armature_obj, {bone: how})[bone]], "XYZ").to_matrix()
             for pose, how in poses.items()}
    keys = mesh.shape_keys
    muted = [] if keys is None else [k for k in keys.key_blocks if k.name.startswith(f"rbf_{name}_") and not k.mute]
    placed: dict[str, Floats] = {}
    vectors: dict[str, Floats] = {}
    try:
        for block in muted:
            block.mute = True
        with posing(armature_obj, mesh_obj) as apply:
            apply({})
            bpy.context.view_layer.update()
            rest = np.asarray(evaluated_positions(mesh_obj, world=True), dtype=np.float64)
            was = (world @ armature_obj.pose.bones[bone].matrix).to_3x3() if armature_obj.pose else world.to_3x3()
            for pose, turn in turns.items():
                apply({bone: turn})
                bpy.context.view_layer.update()
                placed[pose] = np.asarray(evaluated_positions(mesh_obj, world=True), dtype=np.float64)
                now = (world @ armature_obj.pose.bones[bone].matrix).to_3x3() if armature_obj.pose else was
                axis, angle = (now @ was.inverted()).to_quaternion().to_axis_angle()
                vectors[pose] = np.array(axis[:]) * (angle - 2.0 * np.pi if angle > np.pi else angle)  # the short way
    finally:
        for block in muted:
            block.mute = False
    centre = np.array((world @ turning.head_local)[:])
    distance = (world.to_3x3() @ (turning.tail_local - turning.head_local)).length * reach
    edges, shares = _edges(mesh), _shares(mesh_obj, armature_obj, turning)
    away = np.linalg.norm(rest - centre, axis=1) / distance
    joint = _around(edges, away < 1.0, shares)
    if not joint.any():
        raise ValueError(f"no skin of {mesh_obj.name!r} joins that of bone {bone!r} to its parent's near the joint")
    side = np.where(shares > 0.5, 1.0, -1.0)
    # What goes through can lie beyond the reach: a calf on a thigh.
    whole = _around(edges, away < 2.0, shares)
    surface = _Surface(mesh, whole, side, rest)
    small, close = _APART * distance / reach, _CLOSE * distance / reach
    free = joint.copy()
    covered = surface.under(rest, small)  # the inside of the mouth, say
    for at in placed.values():
        free |= surface.through(at, small) & ~covered
    hold = _LOOSE + (_FIRM - _LOOSE) * np.clip((away - _FREE) / (1.0 - _FREE), 0.0, 1.0) ** 2
    skin = _Skin(rest, np.concatenate((_ties(mesh), surface.across(rest, free))), np.where(free, hold, np.inf))
    made: list[str] = []
    moved: dict[str, float] = {}
    for pose, vector in vectors.items():
        # Turned about the joint by its share, a point keeps its distance from it.
        plain = (1.0 - shares)[:, None] * rest + shares[:, None] * _turned(rest, centre, vector, np.ones(len(rest)))
        start = np.where(free[:, None], placed[pose] + _turned(rest, centre, vector, shares) - plain, placed[pose])
        pressed = np.zeros(len(rest), dtype=np.bool_)
        target = skin.settle(start, side, None, pressed, close)
        for _ in range(_TRIES):
            inside = surface.through(target, small) & free & ~covered
            if not (inside & ~pressed).any():
                break
            pressed |= inside
            target = skin.settle(start, side, surface.crease(target, pressed, small), pressed, close, target)
        moved[pose] = round(float(np.linalg.norm(target - placed[pose], axis=1).max()), 5)
        turn = turns[pose].to_quaternion()
        made.append(make_corrective(mesh_obj, armature_obj, {bone: turn[:]}, f"rbf_{name}_{pose}", target).name)
    # Each shape fades out about as far as the next pose is away.
    ways = [Quaternion(), *(turn.to_quaternion() for turn in turns.values())]
    apart = [min(2.0 * float(np.arccos(min(1.0, abs(one.dot(other))))) for other in ways if other is not one) for one in ways]
    _ = add_pose_driver(armature_obj, mesh_obj, name, [bone], [
        {"name": "rest", "rotations": {}, "shape_key": None},
        *({"name": pose, "rotations": {bone: turns[pose].to_quaternion()[:]}, "shape_key": key}
          for pose, key in zip(poses, made, strict=True))], radius=_FADE * max(sum(apart) / len(apart), 0.05))
    return {"name": name, "shape_keys": made, "points": int(free.sum()), "moved": moved}


@returns("shape_keys")
def follow(worn: bpy.types.Object, body: bpy.types.Object) -> dict[str, Any]:
    """
    Give something worn, skinned to the same rig as the body, the shapes that the body's skin takes at its joints: each
    of its points moves as the skin nearest to it does. The shape keys have the names of the body's and their values
    from them. Those it had from an earlier call are replaced.

    :param worn: A garment or anything else that lies on the body as the body is now: at rest, where it was put on.
    :return: ``shape_keys``: the names of those that move any of its points.
    :raises TypeError: For objects that are not meshes.
    :raises ValueError: If the body's modifiers change its vertex count.
    """
    for obj in (worn, body):
        if not isinstance(obj.data, bpy.types.Mesh):
            raise TypeError(f"{obj.name!r} is not a mesh object (type {obj.type})")
    mesh, skin = cast(bpy.types.Mesh, worn.data), cast(bpy.types.Mesh, body.data)
    keys, armature = skin.shape_keys, body.find_armature()
    if keys is None or armature is None:
        return {"shape_keys": []}
    names = [str(pose["shape_key"]) for spec in _specs(armature).values() if spec["mesh"] == body.name
             for pose in spec["poses"] if pose["shape_key"]]
    blocks = [block for block in map(keys.key_blocks.get, names) if block is not None]
    on = np.asarray(evaluated_positions(body, world=True), dtype=np.float64)
    if len(on) != len(skin.vertices):
        raise ValueError(f"{body.name!r}'s modifiers change its vertex count")
    surface = Surface.of(skin, on)
    lies = np.empty(len(mesh.vertices) * 3, dtype=np.float32)
    mesh.vertices.foreach_get("co", lies)
    world = np.array(worn.matrix_world, dtype=np.float64)
    corners, shares = surface.weights(surface.nearest(lies.reshape(-1, 3) @ world[:3, :3].T + world[:3, 3]))
    turned = np.array(worn.matrix_world.inverted() @ body.matrix_world, dtype=np.float64)[:3, :3]
    rest, moved = (np.empty(len(skin.vertices) * 3, dtype=np.float32) for _ in range(2))
    keys.reference_key.data.foreach_get("co", rest)
    made: list[str] = []
    for block in blocks:
        old = mesh.shape_keys.key_blocks.get(block.name) if mesh.shape_keys is not None else None
        if old is not None:
            _ = old.driver_remove("value")
            worn.shape_key_remove(old)
        block.data.foreach_get("co", moved)
        by = np.einsum("ik,ikc->ic", shares, (moved - rest).reshape(-1, 3)[corners]) @ turned.T
        if float(np.linalg.norm(by, axis=1).max(initial=0.0)) < _SEEN:
            continue
        if mesh.shape_keys is None:
            _ = worn.shape_key_add(name="Basis", from_mix=False)
        key = worn.shape_key_add(name=block.name, from_mix=False)
        co = np.empty(len(mesh.vertices) * 3, dtype=np.float32)
        key.data.foreach_get("co", co)
        key.data.foreach_set("co", (co.reshape(-1, 3) + by).astype(np.float32).ravel())
        driver = cast(bpy.types.FCurve, key.driver_add("value")).driver
        assert driver is not None
        driver.type = 'SUM'
        variable = driver.variables.new()
        variable.targets[0].id_type = 'KEY'
        variable.targets[0].id = keys
        variable.targets[0].data_path = f'key_blocks["{bpy.utils.escape_identifier(block.name)}"].value'
        made.append(key.name)
    mesh.update()
    return {"shape_keys": made}
