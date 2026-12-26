# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Fingers whose bones lie in them.

``rig.build_rig`` lays a hand's bones out as an average hand has them, and ``skin.bind`` measures a whole body with cells wider than
a finger. So a bent finger was crushed, and took its neighbours with it. :func:`finger_markers` finds each finger's joints
on the mesh, for ``build_rig``; :func:`bind_fingers` shares the hand's skin among its bones once more, on the hand alone.

Typical use::

    markers = agent.rig.markers_from_mesh(body)
    markers.update(agent.rig.finger_markers(body, markers))
    rig = agent.rig.build_rig(markers)
    agent.skin.bind(body, rig)
    agent.rig.bind_fingers(body, rig)
"""

from __future__ import annotations

__all__ = ("bind_fingers", "finger_markers")

import heapq
from collections.abc import Mapping, Sequence
from itertools import pairwise
from typing import Any, cast

import _agent
import bpy
import numpy as np
import numpy.typing as npt
from mathutils import Vector

from .. import _weights
from .._nearest import Surface
from .._numbers import whole
from .._result import returns
from .builder import (
    _hand_frame,  # pyright: ignore[reportPrivateUsage]  (which way the builder lays a hand)
)

Floats = npt.NDArray[np.float64]
Ints = npt.NDArray[np.int64]

FINGERS = ("index", "middle", "ring", "pinky")

_STANDS_OUT = 0.12  # a finger is what stands out from the hand by this share of the hand's length
_WEB = 0.28  # how much of a finger, from its knuckle, lies within the palm, up to the web
_JOINTS = (0.47, 0.77)  # its other two joints, from the knuckle to the tip
_THUMB_JOINT = 0.54  # the thumb's last joint, from the web to its tip
_INSET = 0.04  # how far within its tip a finger's last bone ends, as a share of the finger that shows


@returns(dynamic=True)
def finger_markers(obj: bpy.types.Object, markers: Mapping[str, Vector], *, forward: Sequence[float] = (0.0, -1.0, 0.0)) -> dict[str, Vector]:
    """
    Where a mesh's fingers bend, for ``build_rig``: ``thumb_0..3_<s>`` and ``<finger>_0..4_<s>`` of each hand on which all five
    fingers stand apart. A hand with fewer (a fist, a mitten, fingers grown together) is left out, and keeps the average layout.

    :param obj: The body, in the pose its rig is built in.
    :param markers: What ``markers_from_mesh`` found on it.
    :param forward: The way it faces, as given to ``markers_from_mesh``.
    :raises TypeError: If ``obj`` is not a mesh object.
    :raises ValueError: If markers of the hands are missing.
    """
    if not isinstance(obj.data, bpy.types.Mesh):
        raise TypeError(f"{obj.name!r} is not a mesh object (type {obj.type})")
    missing = [f"{part}_{s}" for s in ("l", "r") for part in ("wrist", "hand_tip") if f"{part}_{s}" not in markers]
    if missing:
        raise ValueError(f"markers: {', '.join(missing)} missing; markers_from_mesh finds them")
    mesh = obj.data
    matrix = np.array(cast(Any, obj.matrix_world), dtype=np.float64)
    co = _read(mesh.vertices, "co", 3) @ matrix[:3, :3].T + matrix[:3, 3]
    links = _links_of(mesh)
    found: dict[str, Vector] = {}
    for side in ("l", "r"):
        found.update(_hand(co, links, Surface.of(mesh, co), markers, side, Vector(tuple(forward))))
    return found


@returns("hands", "vertices")
def bind_fingers(obj: bpy.types.Object, armature: bpy.types.Object, *, resolution: int = 128, max_influences: int = 4) -> dict[str, Any]:
    """
    Share the skin of each hand among the hand's bones anew, measured on the hand alone and so many times finer than
    ``skin.bind`` measures a body. How much of each vertex goes with the hand as a whole stays as it was, so the wrist does not change.

    :param obj: A mesh that is bound to ``armature``.
    :param armature: Its rig, with bones ``hand_l`` and ``hand_r`` and fingers under them; a hand without fingers is left as it is.
    :param resolution: Cells along a hand's longest side.
    :param max_influences: Bones per vertex.
    :return: ``hands``: the hand bones whose skin was shared anew; ``vertices``: how many vertices that changed.
    :raises TypeError: If the objects are not a mesh and an armature.
    """
    if not isinstance(obj.data, bpy.types.Mesh):
        raise TypeError(f"{obj.name!r} is not a mesh object (type {obj.type})")
    if not isinstance(armature.data, bpy.types.Armature):
        raise TypeError(f"{armature.name!r} is not an armature (type {armature.type})")
    cells, most = whole(resolution, "resolution", low=16, high=1024), whole(max_influences, "max_influences", low=1, high=32)
    mesh, bones = obj.data, armature.data.bones
    hands: list[str] = []
    changed = 0
    to_mesh = np.array(cast(Any, obj.matrix_world.inverted() @ armature.matrix_world), dtype=np.float64)
    co = _read(mesh.vertices, "co", 3)
    for name in ("hand_l", "hand_r"):
        hand = bones.get(name)
        own = [] if hand is None else [bone for bone in [hand, *cast("list[bpy.types.Bone]", hand.children_recursive)] if bone.use_deform]
        groups = {group.name: group for group in obj.vertex_groups}
        if hand is None or len(own) < 6 or name not in groups:
            continue
        names = [bone.name for bone in own]
        column = {groups[bone].index: k for k, bone in enumerate(names) if bone in groups}
        before = np.asarray(_weights.matrix(mesh, column, len(names)), dtype=np.float64)
        share = before.sum(axis=1)
        part = _part(mesh, co, share > 0.02)
        if part is None:
            continue
        piece, taken = part
        try:
            ends = np.array([[*bone.head_local, *_end(bone)] for bone in own], dtype=np.float64).reshape(-1, 3)
            segments = (ends @ to_mesh[:3, :3].T + to_mesh[:3, 3]).astype(np.float32)
            raw, _unreached, _outside, _sealed = _agent.voxel_bind(piece, segments.reshape(-1), resolution=cells, max_influences=most, smooth_iterations=2)
        finally:
            bpy.data.meshes.remove(piece)
        fine = np.frombuffer(raw, dtype=np.float32).reshape(len(taken), len(names)).astype(np.float64)
        mine = np.flatnonzero(share[taken] > 0.0)
        rows = np.zeros_like(before)
        rows[taken[mine]] = fine[mine] * share[taken[mine], None]
        rest = np.setdiff1d(np.flatnonzero(share > 0.0), taken[mine])
        rows[rest, 0] = share[rest]
        every = [groups.get(bone) or obj.vertex_groups.new(name=bone) for bone in names]
        touched = np.flatnonzero(share > 0.0)
        _weights.assign(obj, every, rows[touched], touched)
        hands.append(name)
        changed += len(touched)
    return {"hands": hands, "vertices": changed}


# -- Finding them ---------------------------------------------------------------------------------


def _read(collection: Any, what: str, wide: int) -> Floats:
    out = np.empty(len(collection) * wide, dtype=np.float32)
    collection.foreach_get(what, out)
    return out.reshape(-1, wide).astype(np.float64)


def _links_of(mesh: bpy.types.Mesh) -> Ints:
    """The edges, and the diagonals of the faces with four corners: ways over the skin that do not depend much on how its edges run."""
    ends = np.empty(2 * len(mesh.edges), dtype=np.int32)
    mesh.edges.foreach_get("vertices", ends)
    starts, totals = (np.empty(len(mesh.polygons), dtype=np.int32) for _ in range(2))
    mesh.polygons.foreach_get("loop_start", starts)
    mesh.polygons.foreach_get("loop_total", totals)
    corners = np.empty(len(mesh.loops), dtype=np.int32)
    mesh.loops.foreach_get("vertex_index", corners)
    first = starts[totals == 4]
    return np.concatenate([ends.reshape(-1, 2), np.column_stack([corners[first], corners[first + 2]]),
                           np.column_stack([corners[first + 1], corners[first + 3]])]).astype(np.int64)


def _hand(co: Floats, links: Ints, surface: Surface, markers: Mapping[str, Vector], side: str, forward: Vector) -> dict[str, Vector]:
    wrist, along, back, thumb = (np.array(v[:], dtype=np.float64) for v in (markers[f"wrist_{side}"], *_hand_frame(markers, side, forward)))
    length = float((markers[f"hand_tip_{side}"] - markers[f"wrist_{side}"]).length)
    near = np.linalg.norm(co - wrist - 0.5 * length * along, axis=1) < 0.85 * length
    inside = np.flatnonzero(near & ((co - wrist) @ along > 0.0))
    if len(inside) < 60:
        return {}
    index = np.full(len(co), -1, dtype=np.int64)
    index[inside] = np.arange(len(inside))
    own = index[links]
    own = own[(own >= 0).all(axis=1)]
    places = co[inside]
    far = _ways(places, own, (places - wrist) @ along < 0.12 * length)
    tips = _standing_out(far, own, _STANDS_OUT * length)
    if len(tips) != 5:
        return {}
    # The thumb's tip is the least far along the hand; the others lie from the thumb's side to the little finger's.
    reach = [float((places[tip] - wrist) @ along) for tip, _web, _members in tips]
    first = int(np.argmin(reach))
    others = sorted((entry for k, entry in enumerate(tips) if k != first), key=lambda entry: -float((places[entry[2]].mean(axis=0) - wrist) @ thumb))
    out: dict[str, Vector] = {}
    line = _middles(places, own, far, tips[first])
    web, tip = line[0], line[-1]
    base = wrist + 0.25 * (web - wrist) + 0.03 * length * thumb
    for k, spot in enumerate((base, web, _at(line, _THUMB_JOINT), tip)):
        out[f"thumb_{k}_{side}"] = Vector(spot.tolist())
    for finger, entry in zip(FINGERS, others, strict=True):
        line = _middles(places, own, far, entry)
        shows = float(np.linalg.norm(np.diff(line, axis=0), axis=1).sum())
        heading = line[len(line) // 3] - line[0]
        knuckle = line[0] - heading / max(float(np.linalg.norm(heading)), 1e-9) * shows * _WEB / (1.0 - _WEB)
        spots = np.stack([knuckle, knuckle])
        _hit, off = surface.cast(spots, np.stack([back, -back]), reach=0.4 * length)
        if np.isfinite(off).all():  # in the middle of the palm's thickness
            knuckle = knuckle + 0.5 * float(off[0] - off[1]) * back
        whole_line = np.concatenate([knuckle[None], line])
        out[f"{finger}_0_{side}"] = Vector((wrist + 0.15 * (knuckle - wrist)).tolist())
        for k, share in enumerate((0.0, *_JOINTS, 1.0)):
            out[f"{finger}_{k + 1}_{side}"] = Vector(_at(whole_line, share).tolist())
    return out


def _ways(places: Floats, links: Ints, start: npt.NDArray[np.bool_]) -> Floats:
    """How far each place is from the start, over the skin; infinite for what is not joined to it."""
    count = len(places)
    lengths = np.linalg.norm(places[links[:, 0]] - places[links[:, 1]], axis=1)
    ends, to = np.concatenate([links[:, 0], links[:, 1]]), np.concatenate([links[:, 1], links[:, 0]])
    order = np.argsort(ends, kind="stable")
    first = np.searchsorted(ends[order], np.arange(count + 1)).tolist()
    to_, long = to[order].tolist(), np.tile(lengths, 2)[order].tolist()
    far = np.where(start, 0.0, np.inf).tolist()
    heap: list[tuple[float, int]] = [(0.0, k) for k in np.flatnonzero(start).tolist()]
    while heap:
        away, k = heapq.heappop(heap)
        if away > far[k]:
            continue
        for at in range(first[k], first[k + 1]):
            reached = away + long[at]
            if reached < far[to_[at]]:
                far[to_[at]] = reached
                heapq.heappush(heap, (reached, to_[at]))
    return np.array(far)


def _standing_out(far: Floats, links: Ints, least: float) -> list[tuple[int, float, Ints]]:
    """What stands out from the rest by at least so much: its tip, how far away it joins another such part, and what belongs to it."""
    good = np.isfinite(far)
    count = len(far)
    around: list[list[int]] = [[] for _ in range(count)]
    for a, b in links.tolist():
        around[a].append(b)
        around[b].append(a)
    above = list(range(count))

    def top(k: int) -> int:
        while above[k] != k:
            above[k] = above[above[k]]
            k = above[k]
        return k

    seen = [False] * count
    members: dict[int, list[int]] = {}
    out: list[tuple[int, float, Ints]] = []
    done: set[int] = set()
    height = far.tolist()
    for k in np.argsort(-np.where(good, far, -1.0), kind="stable").tolist():
        if not good[k]:
            break
        seen[k], members[k] = True, [k]
        roots = sorted({top(other) for other in around[k] if seen[other]}, key=lambda root: -height[root])
        real = [root for root in roots if height[root] - height[k] >= least]
        if len(real) > 1:  # two or more of them meet here
            for root in real:
                if root not in done:
                    out.append((root, height[k], np.array(members[root], dtype=np.int64)))
        for root in roots:
            above[k if root is roots[0] else root] = roots[0]
            if root is not roots[0]:
                members[roots[0]] += members.pop(root)
        if roots:
            members[roots[0]] += members.pop(k)
            if len(real) > 1:
                done.add(roots[0])
    return out


def _middles(places: Floats, links: Ints, far: Floats, entry: tuple[int, float, Ints]) -> Floats:
    """The line through the middle of a finger, from where it joins the hand to just within its tip."""
    tip, web, members = entry
    mine = np.zeros(len(places), dtype=np.bool_)
    mine[members] = True
    ties = links[mine[links].any(axis=1)]
    a, b = np.where((far[ties[:, 0]] > far[ties[:, 1]])[:, None], ties, ties[:, ::-1]).T  # a is further out
    line: list[Floats] = []
    for share in np.linspace(0.04, 0.9, 12):
        level = web + share * (far[tip] - web)
        cut = (far[a] >= level) & (far[b] < level) & mine[a]
        if int(cut.sum()) < 4:
            continue
        part = ((far[a[cut]] - level) / np.maximum(far[a[cut]] - far[b[cut]], 1e-12))[:, None]
        ring = places[a[cut]] * (1.0 - part) + places[b[cut]] * part
        # Its middle, whichever side has more edges: that of the ring's own line.
        middle = ring.mean(axis=0)
        _u, _s, axes = np.linalg.svd(ring - middle, full_matrices=False)
        turned = np.argsort(np.arctan2((ring - middle) @ axes[1], (ring - middle) @ axes[0]))
        ring = ring[turned]
        after = np.roll(ring, -1, axis=0)
        long = np.linalg.norm(after - ring, axis=1)
        line.append((0.5 * (ring + after) * long[:, None]).sum(axis=0) / max(float(long.sum()), 1e-12))
    line.append(places[tip] + (line[0] - places[tip]) * _INSET if line else places[tip])
    return np.array(line)


def _at(line: Floats, share: float) -> Floats:
    """The place at a share of a line's length."""
    along = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))])
    return np.array([np.interp(share * along[-1], along, line[:, k]) for k in range(3)])


# -- Binding them ---------------------------------------------------------------------------------


def _end(bone: bpy.types.Bone) -> Vector:
    """Where a bone ends: at its only child's start, where it has one that goes on from it."""
    after = [child for child in bone.children if child.use_deform and (child.head_local - bone.tail_local).length < 0.1 * bone.length]
    return after[0].head_local if len(after) == 1 else bone.tail_local


def _part(mesh: bpy.types.Mesh, co: Floats, wanted: npt.NDArray[np.bool_]) -> tuple[bpy.types.Mesh, Ints] | None:
    """The faces round some vertices as a mesh of its own, and which vertices those are."""
    corners = np.empty(len(mesh.loops), dtype=np.int32)
    mesh.loops.foreach_get("vertex_index", corners)
    totals = np.empty(len(mesh.polygons), dtype=np.int32)
    mesh.polygons.foreach_get("loop_total", totals)
    owner = np.repeat(np.arange(len(totals)), totals)
    kept = np.bincount(owner, wanted[corners], len(totals)) > 0
    if int(kept.sum()) < 20:
        return None
    mine = corners[kept[owner]]
    taken, index = np.unique(mine, return_inverse=True)
    piece = bpy.data.meshes.new(".agent_hand")
    sizes = totals[kept]
    starts = np.concatenate([[0], np.cumsum(sizes)])
    piece.from_pydata(co[taken].tolist(), [], [index[a:b].tolist() for a, b in pairwise(starts.tolist())])
    return piece, taken.astype(np.int64)
