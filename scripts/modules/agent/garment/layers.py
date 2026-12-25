# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Keeping clothes over what they are worn on: the skin, and the clothes underneath.

A draped cloth's points stay off the body, but its faces are flat, so a rounded body comes through between them; and when
the character moves, cloth and skin bend a little differently and the skin comes through again. Two steps mend that:

- :func:`clear` presses the cloth outward, once, where what is under it is too near its surface;
- :func:`tuck` draws what is covered inward, skin under clothes and clothes under other clothes, as far as it would come
  through in a set of poses (:data:`POSES`) and no further. It cannot be seen, being covered, and fades out towards the
  clothes' edges. :func:`untuck` puts it back.

:func:`check` counts what shows through, pose by pose.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from contextlib import ExitStack
from dataclasses import dataclass
from typing import Any, cast

import bpy
import numpy as np
import numpy.typing as npt
from mathutils import Euler, Matrix, Vector
from mathutils.bvhtree import BVHTree

from .._nearest import Nearest, Surface
from .._numbers import number, shown
from .._posing import evaluated_positions, posing
from .._result import returns
from ..skin import ROM_HUMANOID, resolve_pose

__all__ = ("POSES", "TUCK", "check", "clear", "tuck", "tucked_by", "untuck")

Floats = npt.NDArray[np.float64]
Ints = npt.NDArray[np.int64]
Bools = npt.NDArray[np.bool_]

#: The poses clothes are fitted for: those of ``agent.skin.ROM_HUMANOID`` that move the trunk and the limbs.
POSES: tuple[str, ...] = ("arms_up", "arms_forward", "arms_down", "elbow_bend_140", "knee_bend_140", "hip_flex_90",
                          "hip_abduct_45", "spine_twist_45", "spine_bend_30", "squat")
#: The point attribute that holds how far each point was drawn in (object space), for :func:`untuck`.
TUCK = "agent_tuck"
_REACH = 0.08  # cloth further from the skin than this does not count as lying on it
_BACK = 0.03  # how deep under the skin a look outward for the cloth starts
_ROUNDS = 2  # how often `tuck` plays the poses and draws in what still comes through
_THROUGH = 0.0005  # what sticks out less than this does not show
_LOOKS = 40  # in how many ways to look out from a point to tell whether it is in sight
_FOLDED = 0.0  # cloth is folded over where the normals of two neighbouring faces have less than this in common
_UNROLLS, _STRETCHES = 60, 40  # the most rounds of laying it flat, and of giving its edges their lengths back
_FADE = 0.025  # over how much cloth, from its edge inward, tucking grows to its full depth


@dataclass
class _Layer:
    """A mesh worn or worn on, in world space."""

    obj: bpy.types.Object
    triangles: Ints
    edges: Ints
    open_edges: Ints  #: the edges of one face only: hems, necklines, armholes
    rest: Floats
    normals: Floats


@dataclass
class _Cover:
    """What of a lower layer lies under an upper one, at rest."""

    share: Floats  #: 0 to 1 for each point of the lower layer: nothing over it, or well under the cloth
    back: Floats  #: how deep under each point to start looking outward
    ahead: float  #: how much of it has the upper layer before it rather than behind it, in points


def _mesh(obj: object, arg: str) -> bpy.types.Mesh:
    if not isinstance(obj, bpy.types.Object) or not isinstance(obj.data, bpy.types.Mesh):
        raise TypeError(f"{arg} must be a mesh object, not {shown(obj)}")
    if not len(obj.data.polygons):
        raise ValueError(f"{arg}: {obj.name!r} has no faces")
    return obj.data


def _topology(mesh: bpy.types.Mesh) -> tuple[Ints, Ints, Ints]:
    """A mesh's triangles and edges, and those of its edges that only one face has."""
    mesh.calc_loop_triangles()
    triangles = np.empty(len(mesh.loop_triangles) * 3, dtype=np.int32)
    mesh.loop_triangles.foreach_get("vertices", triangles)
    edges = np.empty(len(mesh.edges) * 2, dtype=np.int32)
    mesh.edges.foreach_get("vertices", edges)
    edges = edges.reshape(-1, 2).astype(np.int64)
    of_corner = np.empty(len(mesh.loops), dtype=np.int32)
    mesh.loops.foreach_get("edge_index", of_corner)
    return triangles.reshape(-1, 3).astype(np.int64), edges, edges[np.bincount(of_corner, minlength=len(edges)) == 1]


def _unit(vectors: Floats) -> Floats:
    return vectors / np.maximum(np.linalg.norm(vectors, axis=-1, keepdims=True), 1e-12)


def _normals(points: Floats, triangles: Ints) -> Floats:
    """The points' normals: their triangles', by area."""
    a, b, c = (points[triangles[:, k]] for k in range(3))
    face = np.cross(b - a, c - a)
    total = np.zeros_like(points)
    for k in range(3):
        np.add.at(total, triangles[:, k], face)
    return _unit(total)


def _averaged(values: Floats, edges: Ints) -> Floats:
    """Each point's neighbours' mean (its own value for one without any)."""
    total = np.zeros_like(values)
    np.add.at(total, edges[:, 0], values[edges[:, 1]])
    np.add.at(total, edges[:, 1], values[edges[:, 0]])
    degree = np.bincount(edges.ravel(), minlength=len(values)).astype(np.float64)
    if values.ndim == 2:
        return np.where(degree[:, None] > 0, total / np.maximum(degree, 1.0)[:, None], values)
    return np.where(degree > 0, total / np.maximum(degree, 1.0), values)


def _matrix(obj: bpy.types.Object) -> Floats:
    return np.array(cast(Any, obj.matrix_world), dtype=np.float64)


def _stored(mesh: bpy.types.Mesh) -> Floats:
    co = np.empty(len(mesh.vertices) * 3, dtype=np.float32)
    mesh.vertices.foreach_get("co", co)
    return co.reshape(-1, 3).astype(np.float64)


def _on_rim(hits: Nearest, corners: Ints, weights: Floats, rim: Bools, open_pairs: set[tuple[int, int]]) -> Bools:
    """Whether each nearest point lies on the cloth's open edge: what it is near to is beyond the cloth, not under it."""
    found = np.zeros(len(corners), dtype=np.bool_)
    likely = np.flatnonzero((weights.min(axis=1) < 1e-3) & (rim[corners].sum(axis=1) >= 1) & (hits.triangle >= 0))
    for k in likely.tolist():
        on = [int(v) for v, w in zip(corners[k], weights[k], strict=True) if w >= 1e-3]
        found[k] = rim[on[0]] if len(on) == 1 else (len(on) == 2 and (min(on), max(on)) in open_pairs)
    return found


def _unrolled(points: Floats, edges: Ints, triangles: Ints) -> Floats:
    """
    A cloth with the places where it is folded over on itself, such as a waistband that rolled down, laid flat again: they
    are smoothed until no two neighbouring faces look opposite ways, and then get their edges' lengths back.
    """
    # The two triangles on each edge.
    sides = np.sort(np.concatenate([triangles[:, pair] for pair in ((0, 1), (1, 2), (2, 0))]), axis=1)
    face = np.tile(np.arange(len(triangles)), 3)
    order = np.lexsort((sides[:, 1], sides[:, 0]))
    same = (sides[order][1:] == sides[order][:-1]).all(axis=1)
    pairs = np.stack((face[order][:-1][same], face[order][1:][same]), axis=1)
    lengths = np.linalg.norm(points[edges[:, 0]] - points[edges[:, 1]], axis=1)

    def folded(at: Floats) -> Bools:
        a, b, c = (at[triangles[:, k]] for k in range(3))
        ways = _unit(np.cross(b - a, c - a))
        over = np.einsum("ij,ij->i", ways[pairs[:, 0]], ways[pairs[:, 1]]) < _FOLDED
        found = np.zeros(len(at), dtype=np.bool_)
        found[triangles[pairs[over]].ravel()] = True
        return found

    at = points.copy()
    region = np.zeros(len(at), dtype=np.bool_)
    for _ in range(_UNROLLS):
        now = folded(at)
        if not now.any():
            break
        region |= now
        region[edges[region[edges].any(axis=1)].ravel()] = True  # further each time, to the end of the flap
        for _ in range(8):
            at[region] += 0.5 * (_averaged(at, edges) - at)[region]
    if not region.any():
        return at
    # Every point where its edges, as they run now and as long as they were, would have it: all at once, or it buckles.
    free = np.flatnonzero(region)
    number_of = np.full(len(at), -1, dtype=np.int64)
    number_of[free] = np.arange(len(free))
    near = region[edges].any(axis=1)
    ends, lengths = edges[near], lengths[near]
    matrix = np.eye(len(free)) * 1e-6
    for one, other in ((0, 1), (1, 0)):
        inner = region[ends[:, one]]
        np.add.at(matrix, (number_of[ends[inner, one]],) * 2, 1.0)
        both = inner & region[ends[:, other]]
        np.add.at(matrix, (number_of[ends[both, one]], number_of[ends[both, other]]), -1.0)
    solve = np.linalg.inv(matrix)
    fixed = np.where(region[:, None], 0.0, at)
    for _ in range(_STRETCHES):
        along = at[ends[:, 1]] - at[ends[:, 0]]
        length = np.maximum(np.linalg.norm(along, axis=1), 1e-9)
        if float((np.abs(length - lengths) / lengths).max()) < 0.05:
            break
        by = along * (lengths / length)[:, None]
        to = 1e-6 * at
        np.add.at(to, ends[:, 1], by + fixed[ends[:, 0]])
        np.add.at(to, ends[:, 0], fixed[ends[:, 1]] - by)
        after = at.copy()
        after[free] = solve @ to[free]
        if folded(after).any():
            break
        at = after
    return at


@returns("moved", "farthest", "through")
def clear(cloth: bpy.types.Object, under: Sequence[bpy.types.Object], *, gap: float = 0.003, iron: int = 2,
          steps: int = 60) -> dict[str, Any]:
    """
    Press a cloth outward until nothing it lies on is nearer to its surface than ``gap``, its points and its faces both.
    The push is spread over the cloth round it, so that no bumps are left. It is done as the scene stands: dress a
    character at rest.

    :param cloth: The garment: a mesh without shape keys.
    :param under: What it lies on: the body, and the garments under it.
    :param iron: How many times to smooth the cloth first, which takes out the small creases a drape leaves (0 for none).
        Edges that rolled over are laid flat as well.
    :param steps: The most rounds of pressing.
    :return: ``moved`` (how many points), ``farthest`` (the longest way one went, in metres) and ``through`` (how many
        points of what is under it still come through).
    :raises TypeError: For an object that is not a mesh, or a number of the wrong type.
    :raises ValueError: For a cloth with shape keys, a mesh without faces, or a number out of range.
    """
    mesh = _mesh(cloth, "cloth")
    if mesh.shape_keys is not None:
        raise ValueError(f"cloth: {cloth.name!r} has shape keys; clear it before adding any")
    least = number(gap, "gap", low=0.0, high=0.1, above=True)
    if isinstance(cast(object, under), bpy.types.Object) or not under:
        raise TypeError("under must be a list of the objects the cloth lies on")
    triangles, edges, open_edges = _topology(mesh)
    rim = np.zeros(len(mesh.vertices), dtype=np.bool_)
    rim[open_edges.ravel()] = True
    open_pairs = {(min(a, b), max(a, b)) for a, b in open_edges.tolist()}
    matrix = _matrix(cloth)
    start = _stored(mesh) @ matrix[:3, :3].T + matrix[:3, 3]
    at = _unrolled(start, edges, triangles) if iron else start.copy()
    for _ in range(max(0, int(number(iron, "iron", low=0, high=50)))):
        inner, along = _averaged(at, edges), _averaged(at, open_edges)
        at += 0.5 * (np.where(rim[:, None], along, inner) - at)

    solids: list[tuple[Surface, Floats, Floats, Floats]] = []
    for k, obj in enumerate(under):
        below = _mesh(obj, f"under[{k}]")
        own, own_edges, _open = _topology(below)
        points = evaluated_positions(obj, world=True)
        if len(points) != len(below.vertices):
            raise ValueError(f"under[{k}]: {obj.name!r}'s modifiers change its vertex count")
        normals = _normals(points, own)
        # Its points and the middles of its edges.
        samples = np.concatenate((points, points[own_edges].mean(axis=1)))
        ways = np.concatenate((normals, _unit(normals[own_edges].sum(axis=1))))
        box = (at.min(axis=0) - 0.05, at.max(axis=0) + 0.05)
        near = ((samples > box[0]) & (samples < box[1])).all(axis=1)
        solids.append((Surface(points, own), normals, samples[near], ways[near]))

    base, through = at.copy(), 0
    rounds = int(number(steps, "steps", low=1, high=1000))
    for step in range(rounds):
        push, weight, worst, through = np.zeros_like(at), np.zeros(len(at)), 0.0, 0
        skin = Surface(at, triangles)
        for surface, normals, samples, ways in solids:
            hits = surface.nearest(at, reach=0.05)
            found = np.flatnonzero(hits.triangle >= 0)
            picked = Nearest(hits.triangle[found], hits.location[found], hits.distance[found])
            corners, shares = surface.weights(picked)
            out = _unit(np.einsum("ik,ikd->id", shares, normals[corners]))
            lack = least - np.einsum("ij,ij->i", at[found] - picked.location, out)
            low = lack > 0.0
            push[found[low]] += lack[low, None] * out[low]
            weight[found[low]] += 1.0
            worst = max(worst, float(lack.max(initial=0.0)))
            # Its own points that the cloth's faces are too near to, or do not cover.
            hits = skin.nearest(samples, reach=0.04)
            found = np.flatnonzero(hits.triangle >= 0)
            picked = Nearest(hits.triangle[found], hits.location[found], hits.distance[found])
            corners, shares = skin.weights(picked)
            away = picked.location - samples[found]
            height = np.einsum("ij,ij->i", away, ways[found])
            aside = np.linalg.norm(away - height[:, None] * ways[found], axis=1)
            low = (height < least) & (aside < np.abs(height) + 2.0 * least)
            low[low] &= ~_on_rim(Nearest(picked.triangle[low], picked.location[low], picked.distance[low]), corners[low],
                                 shares[low], rim, open_pairs)
            through += int(np.count_nonzero(height[low] < -_THROUGH))
            if low.any():
                lack = least - height[low]
                worst = max(worst, float(lack.max()))
                move = (lack / np.maximum((shares[low] ** 2).sum(axis=1), 1e-9))[:, None] * ways[found[low]]
                for c in range(3):
                    np.add.at(push, corners[low, c], shares[low, c, None] ** 2 * move)
                    np.add.at(weight, corners[low, c], shares[low, c])
        if worst <= 0.15 * least:
            break
        at += 0.9 * push / np.maximum(weight, 1.0)[:, None]
        if step < rounds * 2 // 3:  # the last rounds only press
            moved = at - base
            at = base + moved + 0.35 * np.maximum(0.0, 1.0 - step / 30.0) * (_averaged(moved, edges) - moved)
    inverse = np.linalg.inv(matrix)
    mesh.vertices.foreach_set("co", (at @ inverse[:3, :3].T + inverse[:3, 3]).astype(np.float32).ravel())
    mesh.update()
    way = np.linalg.norm(at - start, axis=1)
    return {"moved": int(np.count_nonzero(way > 1e-6)), "farthest": float(way.max(initial=0.0)), "through": through}


# --------------------------------------------------------------------------------------------
# Layers in poses


def _rig(body: bpy.types.Object) -> bpy.types.Object:
    rig = next((m.object for m in body.modifiers if isinstance(m, bpy.types.ArmatureModifier) and m.object is not None), None)
    if rig is None:
        raise ValueError(f"body: {body.name!r} has no Armature modifier with a rig")
    return rig


def _poses(rig: bpy.types.Object, poses: Sequence[str] | None) -> dict[str, dict[str, Matrix]]:
    """The poses' bone rotations; bones the rig does not have are left out."""
    names = POSES if poses is None else poses
    if isinstance(cast(object, names), str):
        raise TypeError("poses must be a list of names")
    bones = cast(bpy.types.Armature, rig.data).bones
    found: dict[str, dict[str, Matrix]] = {}
    for name in names:
        if name not in ROM_HUMANOID:
            raise ValueError(f"poses: no pose {shown(name)}; there are {', '.join(ROM_HUMANOID)}")
        turns = resolve_pose(rig, {bone: turn for bone, turn in ROM_HUMANOID[name].items() if bone in bones})
        if turns:
            found[name] = {bone: Euler(tuple(math.radians(a) for a in angles), 'XYZ').to_matrix()
                           for bone, angles in turns.items()}
    return found


def _played(rig: bpy.types.Object, layers: Sequence[bpy.types.Object], poses: Mapping[str, Mapping[str, Matrix]]
            ) -> dict[str, list[Floats]]:
    """Every layer's points in each pose, and at ``rest``, in world space."""
    with ExitStack() as cleanup:
        apply = [cleanup.enter_context(posing(rig, obj)) for obj in layers][-1]
        found: dict[str, list[Floats]] = {}
        for name, turns in {"rest": {}, **poses}.items():
            apply(cast(Any, turns))
            found[name] = [evaluated_positions(obj, world=True) for obj in layers]
    return found


def _layers(objects: Sequence[bpy.types.Object], rest: Sequence[Floats]) -> list[_Layer]:
    made: list[_Layer] = []
    for obj, points in zip(objects, rest, strict=True):
        mesh = cast(bpy.types.Mesh, obj.data)
        if len(points) != len(mesh.vertices):
            raise ValueError(f"{obj.name!r}'s modifiers change its vertex count")
        triangles, edges, open_edges = _topology(mesh)
        made.append(_Layer(obj, triangles, edges, open_edges, points, _normals(points, triangles)))
    return made


def _room(layer: _Layer) -> Floats:
    """How thick the layer's body is under each of its points (at most 1 m; for a cloth, nothing is behind it)."""
    _hit, way = Surface(layer.rest, layer.triangles).cast(layer.rest - 1e-3 * layer.normals, -layer.normals, reach=1.0)
    return np.minimum(way, 1.0)


def _cover(low: _Layer, high: _Layer, room: Floats) -> _Cover:
    """What of ``low`` lies under ``high`` at rest, fading out towards the open edges of ``high``."""
    back = np.minimum(_BACK, 0.4 * room)
    surface = Surface(high.rest, high.triangles)
    hit, way = surface.cast(low.rest - back[:, None] * low.normals, low.normals, reach=_REACH + _BACK)
    under = np.flatnonzero((hit >= 0) & (way < _REACH + back))
    share = np.zeros(len(low.rest))
    if len(under) and len(high.open_edges):
        ends = high.rest[high.open_edges]
        rim = np.concatenate((ends[:, 0], ends.mean(axis=1)))
        points = low.rest[under] + (way[under] - back[under])[:, None] * low.normals[under]
        nearest = np.concatenate([np.sqrt(((part[:, None, :] - rim[None, :, :]) ** 2).sum(axis=2)).min(axis=1)
                                  for part in np.array_split(points, max(1, len(points) // 1024))])
        t = np.clip(nearest / _FADE, 0.0, 1.0)
        share[under] = t * t * (3.0 - 2.0 * t)
    elif len(under):
        share[under] = 1.0
    ahead = np.zeros(len(low.rest))
    ahead[under] = np.sign(way[under] - back[under])
    return _Cover(share, back, float((ahead * share).sum()))


def _out(surface: Surface, points: Floats, ways: Floats, back: Floats, gap: float) -> Floats:
    """
    How much nearer than ``gap`` the upper layer ``surface`` is to ``points`` of the lower one, looking outward along
    ``ways``: more than ``gap`` where a point stands out of it. With any cloth in front of it a point is covered, though
    a fold goes through it too; only then is it looked for behind, up to ``back`` deep and facing the same way.
    """
    ahead, way = surface.cast(points + 1e-5 * ways, ways, reach=_REACH + 2.0 * _BACK)
    lack = np.where(ahead >= 0, np.maximum(gap - way, 0.0), 0.0)
    bare = np.flatnonzero(ahead < 0)
    if len(bare):
        behind, way = surface.cast(points[bare], -ways[bare], reach=_BACK)
        through = (behind >= 0) & (way <= back[bare])
        through[through] = np.einsum("ij,ij->i", surface.normals(behind[through]), ways[bare[through]]) > 0.2
        lack[bare[through]] = gap + way[through]
    return lack


def _lack(low: Floats, low_normals: Floats, low_layer: _Layer, high: Floats, high_layer: _Layer, cover: _Cover,
          gap: float) -> Floats:
    """How much nearer than ``gap`` each covered point of the lower layer is to the upper one's surface; more than ``gap``
    where it comes through."""
    lack = np.zeros(len(low))
    under = np.flatnonzero(cover.share > 0.0)
    if not len(under):
        return lack
    above = Surface(high, high_layer.triangles)
    lack[under] = _out(above, low[under], low_normals[under], cover.back[under], gap)
    # The upper layer's points under the lower one's faces: the skin over each stands out there.
    surface = Surface(low, low_layer.triangles)
    hits = surface.nearest(high, reach=_BACK)
    some = np.flatnonzero(hits.triangle >= 0)
    if len(some):
        picked = Nearest(hits.triangle[some], hits.location[some], hits.distance[some])
        corners, shares = surface.weights(picked)
        out = _unit(np.einsum("ik,ikd->id", shares, low_normals[corners]))
        inside = np.flatnonzero(np.einsum("ij,ij->i", high[some] - picked.location, out) < 0.0)
        short = _out(above, picked.location[inside], out[inside], np.einsum("ik,ik->i", shares, cover.back[corners])[inside],
                     gap)
        for c in range(3):
            np.maximum.at(lack, corners[inside, c], np.where(shares[inside, c] > 0.1, short, 0.0))
    lack[cover.share <= 0.0] = 0.0
    return lack


def _above(layers: Sequence[_Layer], rooms: Sequence[Floats]) -> list[dict[int, _Cover]]:
    """For each layer, the ones over it and what of it they cover. The first is the body, under all the others; of two
    garments, the one that lies before more of the other is over it."""
    covers: list[dict[int, _Cover]] = [{} for _ in layers]
    for k in range(1, len(layers)):
        covers[0][k] = _cover(layers[0], layers[k], rooms[0])
        for j in range(k + 1, len(layers)):
            under_j, under_k = _cover(layers[k], layers[j], rooms[k]), _cover(layers[j], layers[k], rooms[j])
            if under_j.ahead >= under_k.ahead:
                covers[k][j] = under_j
            else:
                covers[j][k] = under_k
    return covers


def _outside_in(covers: Sequence[dict[int, _Cover]]) -> list[int]:
    """The layers' order, each after all that are over it."""
    order: list[int] = []
    left = list(range(len(covers)))
    while left:
        ready = [k for k in left if all(over in order for over in covers[k])] or [left[-1]]  # a ring: any will do
        order += ready
        left = [k for k in left if k not in ready]
    return order


def _objects(body: object, garments: object) -> list[bpy.types.Object]:
    _ = _mesh(body, "body")
    if isinstance(garments, bpy.types.Object) or not isinstance(garments, Sequence):
        raise TypeError("garments must be a list of the objects worn")
    given = cast(Sequence[bpy.types.Object], garments)
    for k, obj in enumerate(given):
        _ = _mesh(obj, f"garments[{k}]")
        if obj == body or obj in given[:k]:
            raise ValueError(f"garments[{k}]: {obj.name!r} is given twice")
    return [cast(bpy.types.Object, body), *given]


def _shift(obj: bpy.types.Object, by: Floats) -> None:
    """Move the mesh's points by ``by`` (object space), in every shape key alike."""
    mesh = cast(bpy.types.Mesh, obj.data)
    keys = mesh.shape_keys
    if keys is not None:
        co = np.empty(len(mesh.vertices) * 3, dtype=np.float32)
        for block in keys.key_blocks:
            block.points.foreach_get("co", co)
            block.points.foreach_set("co", (co.reshape(-1, 3) + by).astype(np.float32).ravel())
    mesh.vertices.foreach_set("co", (_stored(mesh) + by).astype(np.float32).ravel())
    mesh.update()


def tucked_by(obj: bpy.types.Object) -> Floats | None:
    """How far :func:`tuck` moved each of a mesh's points (object space); None for one it left alone."""
    mesh = _mesh(obj, "obj")
    found = cast(bpy.types.Attribute | None, mesh.attributes.get(TUCK))
    if not isinstance(found, bpy.types.FloatVectorAttribute) or found.domain != 'POINT':
        return None
    by = np.empty(len(mesh.vertices) * 3, dtype=np.float32)
    found.data.foreach_get("vector", by)
    return by.reshape(-1, 3).astype(np.float64)


def untuck(obj: bpy.types.Object) -> bool:
    """
    Put back what :func:`tuck` drew in, on a body or a garment.

    :return: Whether there was anything to put back.
    :raises TypeError: For something that is not a mesh object.
    """
    by = tucked_by(obj)
    if by is None:
        return False
    attributes = cast(bpy.types.Mesh, obj.data).attributes
    attributes.remove(attributes[TUCK])
    _shift(obj, -by)
    return True


@returns("tucked", "deepest")
def tuck(body: bpy.types.Object, garments: Sequence[bpy.types.Object], *, poses: Sequence[str] | None = None,
         gap: float = 0.002, deepest: float = 0.02) -> dict[str, Any]:
    """
    Draw in what clothes cover, the skin and the clothes underneath, so that it does not come through them when the
    character moves. Each covered point goes straight in, as far as it would come through in the worst of ``poses``, at
    most ``deepest`` and a third of the limb's thickness; towards a hem or a neckline it goes less, and at the edge not at
    all. The mesh itself is changed, all its shape keys with it, so an engine gets it too; what was tucked before is put
    back first, and ``untuck`` puts this back.

    :param body: The body, skinned to its rig.
    :param garments: What it wears, bound to the same rig, in any order: which of two is over the other is seen from how
        they lie.
    :param poses: Names from ``agent.skin.ROM_HUMANOID``; default :data:`POSES`.
    :param gap: The room to leave under the cloth, in metres.
    :param deepest: The most a point is drawn in, in metres.
    :return: ``tucked`` ({name: how many points moved}) and ``deepest`` (the most one moved, in metres).
    :raises TypeError: For objects that are not meshes, or a value of the wrong type.
    :raises ValueError: For a body without a rig, an unknown pose, a garment given twice, or a number out of range.
    """
    objects = _objects(body, garments)
    room_left = number(gap, "gap", low=0.0, high=0.05)
    most = number(deepest, "deepest", low=0.0, high=0.2)
    rig = _rig(body)
    turns = _poses(rig, poses)
    for obj in objects:
        _ = untuck(obj)
    played = _played(rig, objects, turns)
    layers = _layers(objects, played["rest"])
    rooms = [_room(layer) for layer in layers]
    covers = _above(layers, rooms)
    depths = [np.zeros(len(layer.rest)) for layer in layers]
    for again in range(_ROUNDS):  # in a crease a point goes elsewhere than it seems from its place at rest: look again
        if again:
            played = _played(rig, objects, turns)
        more = _deeper(played, layers, covers, [np.minimum(most, room / 3.0) for room in rooms], depths, room_left)
        for k, (layer, extra) in enumerate(zip(layers, more, strict=True)):
            if extra.any():
                _shift(layer.obj, _inward(layer, extra))
                depths[k] = depths[k] + extra
    tucked: dict[str, int] = {}
    for layer, depth in zip(layers, depths, strict=True):
        tucked[layer.obj.name] = count = int(np.count_nonzero(depth > 1e-6))
        if count:
            mesh = cast(bpy.types.Mesh, layer.obj.data)
            kept = cast(bpy.types.FloatVectorAttribute, mesh.attributes.new(TUCK, 'FLOAT_VECTOR', 'POINT'))
            kept.data.foreach_set("vector", _inward(layer, depth).astype(np.float32).ravel())
    return {"tucked": tucked, "deepest": float(max(depth.max(initial=0.0) for depth in depths))}


def _inward(layer: _Layer, depth: Floats) -> Floats:
    """``depth`` metres in from the layer's surface at rest, as a move in its object's own space."""
    return -depth[:, None] * layer.normals @ np.linalg.inv(_matrix(layer.obj)[:3, :3]).T


def _deeper(played: Mapping[str, list[Floats]], layers: Sequence[_Layer], covers: Sequence[dict[int, _Cover]],
            limits: Sequence[Floats], depths: Sequence[Floats], gap: float) -> list[Floats]:
    """How much further in than ``depths`` each layer's points have to go to stay under the others in all of ``played``."""
    normals = {name: [_normals(points, layer.triangles) for points, layer in zip(found, layers, strict=True)]
               for name, found in played.items()}
    more = [np.zeros(len(layer.rest)) for layer in layers]
    for k in _outside_in(covers):
        layer, over = layers[k], covers[k]
        if not over:
            continue
        need = np.zeros(len(layer.rest))
        for name, found in played.items():
            for j, cover in over.items():
                above = found[j] - more[j][:, None] * normals[name][j]  # itself drawn in under what is over it
                lack = _lack(found[k], normals[name][k], layer, above, layers[j], cover, gap)
                need = np.maximum(need, lack * cover.share)
        limit = limits[k] * np.max([cover.share for cover in over.values()], axis=0)
        depth = np.minimum(depths[k] + need, limit)
        for _ in range(5):  # no steps in it: a point beside a deep one goes in part of the way
            depth = np.minimum(np.maximum(depth, 0.8 * _averaged(depth, layer.edges)), limit)
        more[k] = np.maximum(depth - depths[k], 0.0)
    return more


def _solid(points: Sequence[Floats], layers: Sequence[_Layer]) -> BVHTree:
    """The character as it is posed, with all it wears."""
    starts = np.cumsum([0, *(len(part) for part in points)])
    faces = np.concatenate([layer.triangles + start for layer, start in zip(layers, starts, strict=False)])
    return BVHTree.FromPolygons(np.concatenate(points).tolist(), faces.tolist())


def _seen(solid: BVHTree, point: Floats, normal: Floats) -> bool:
    """Whether a point of the surface can be seen from outside: looking out from it, more than a tenth of the ways are
    free."""
    across = np.array(Vector(normal.tolist()).orthogonal().normalized()[:])
    other = np.asarray(np.cross(normal, across), dtype=np.float64)
    start = Vector((point + 0.0005 * normal).tolist())
    free = 0
    for k in range(_LOOKS):  # spread evenly over the half ball
        up = (k + 0.5) / _LOOKS
        side, turn = math.sqrt(1.0 - up * up), k * math.pi * (3.0 - math.sqrt(5.0))
        way = up * normal + side * (math.cos(turn) * across + math.sin(turn) * other)
        free += solid.ray_cast(start, Vector(way.tolist()))[0] is None
    return free > 0.1 * _LOOKS


@returns("poses", "through", "deepest", "worst_pose", nested={"poses.*": ("through", "deepest")})
def check(body: bpy.types.Object, garments: Sequence[bpy.types.Object], *, poses: Sequence[str] | None = None
          ) -> dict[str, Any]:
    """
    Count what comes through a character's clothes: points of the skin, or of clothes underneath, that are covered at rest
    and stand out of what covers them, at rest and in each pose. A hem's last two centimetres are not counted: there the
    skin comes into sight as the cloth slides. Nor is what lies deep in a crease, such as behind a knee bent all the way,
    where nothing outside sees it.

    :param body: The body, skinned to its rig.
    :param garments: What it wears, bound to the same rig, in any order.
    :param poses: Names from ``agent.skin.ROM_HUMANOID``; default :data:`POSES`.
    :return: ``poses`` ({name: ``through``, how many points, and ``deepest``, how far the worst stands out in metres},
        ``rest`` among them), and over all of them ``through`` (the sum), ``deepest`` and ``worst_pose`` (None if nothing
        comes through).
    :raises TypeError: For objects that are not meshes, or a value of the wrong type.
    :raises ValueError: For a body without a rig, an unknown pose, or a garment given twice.
    """
    objects = _objects(body, garments)
    rig = _rig(body)
    played = _played(rig, objects, _poses(rig, poses))
    layers = _layers(objects, played["rest"])
    covers = _above(layers, [_room(layer) for layer in layers])
    found: dict[str, dict[str, Any]] = {}
    for name, points in played.items():
        count, worst = 0, 0.0
        solid = _solid(points, layers)
        for k, over in enumerate(covers):
            normals = _normals(points[k], layers[k].triangles)
            for j, cover in over.items():
                inside = _Cover(np.where(cover.share > 0.6, 1.0, 0.0), cover.back, 0.0)
                out = _lack(points[k], normals, layers[k], points[j], layers[j], inside, 0.0)
                for i in np.flatnonzero(out > _THROUGH):
                    if _seen(solid, points[k][i], normals[i]):
                        count, worst = count + 1, max(worst, float(out[i]))
        found[name] = {"through": count, "deepest": worst if count else 0.0}
    deepest = max(pose["deepest"] for pose in found.values())
    return {"poses": found, "through": sum(pose["through"] for pose in found.values()), "deepest": deepest,
            "worst_pose": max(found, key=lambda name: found[name]["deepest"]) if deepest > 0.0 else None}
