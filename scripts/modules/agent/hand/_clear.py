# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
The step of ``agent.hand.do`` that takes one thing out of another it passes through: hair out of a sleeve, a skirt off a thigh.

Things made one by one, and then posed, run into each other, and where they do the picture shows a torn edge. Which ways are
out is told by where they cross: there the surface of what stays faces the side from which the other came in. A lock of hair
goes out by the shortest of them, back hair behind a shoulder and a side lock before it, until it lies on what it ran into; what
is beside goes along, less and less, so that a lock stays a lock.
"""

from __future__ import annotations

__all__ = ("Wall", "clear", "links_of", "wall_of")

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, cast

import bpy
import numpy as np
import numpy.typing as npt

from .._links import components
from .._nearest import Surface
from .._numbers import number, shown
from ._eyes import things
from ._form import offset
from ._pose import posed, stacked, unposed
from ._work import Work

Floats = npt.NDArray[np.float64]
Ints = npt.NDArray[np.int64]

_LEGS = ("pelvis", "thigh", "calf", "foot", "ball", "knee")
_SHARES = (0.0075, 0.19, 0.9)  # of a skirt's size: how far it stands off the legs, how wide it gives way, how deep in it a leg is looked for
_LIFTED = 0.21  # of the legs' length: a skirt goes round a leg that is out of it by so much
_ROUNDS = 3  # what goes out here may meet it there
_ON, _LINED = 0.015, 0.008  # of the largest thing's size: how far off a thing its trim lies, and its lining


def clear(work: Work, *, on: object, of: object, lift: float | None = None, soft: float | None = None, deep: float | None = None, around: bool = False) -> dict[str, Any]:
    """Bring ``on`` out of ``of`` wherever it passes through it; ``of`` stays as it is."""
    if not isinstance(cast(object, around), bool):
        raise TypeError(f"around must be true or false, not {shown(around)}")
    off, reach = number(3.0 if lift is None else lift, "lift", low=0.0, high=1000.0), number(80.0 if soft is None else soft, "soft", low=1.0, high=4000.0)
    far = number(60.0 if deep is None else deep, "deep", low=1.0, high=4000.0)
    giving, staying = things(on, "on"), things(of, "of")
    for arg, found in (("on", giving), ("of", staying)):
        for obj in found:
            if obj.type != 'MESH':
                raise TypeError(f"{arg}: {obj.name!r} is a {obj.type.lower()}, not a mesh")
    both = {obj.name for obj in giving} & {obj.name for obj in staying}
    if both:
        raise ValueError(f"of: {min(both)!r} is in 'on' too; one of the two has to stay where it is")
    wall = wall_of(work, staying, below=around)
    counts = [0] * len(giving)
    most, pieces = 0.0, 0
    stands = [posed(work, obj, work.editable(obj)) for obj in giving]
    if around:
        every = np.concatenate([places for places, _carries in stands])
        size = work.view.pixel_size(max(float(np.median(work.view.project(every)[1])), 1e-3))
        # In shares of the cloth's own size, unless they are said in pixels: a skirt far away is not to be blown up.
        large = float(np.ptp(every, axis=0).max())
        gap, wide, most_ = (share * large if said is None else value * size for said, value, share in zip((lift, soft, deep), (off, reach, far), _SHARES, strict=True))
        steps, lifted = _round(every, wall, gap, wide, most_)
        first = np.cumsum([0, *(len(places) for places, _carries in stands)])
        for k, (obj, (_places, carries)) in enumerate(zip(giving, stands, strict=True)):
            counts[k] = offset(work, obj, unposed(steps[first[k]:first[k + 1]], carries))
        if lifted > 0.0:
            work.note(f"a leg is lifted {lifted / size:.0f} pixels out of the skirt, too far for the cloth to go round it: it was left as it is, and the thigh "
                      "comes out of it as through a slit; in STAND, POISE, PONDER, GREET, WALK, CAST and READY it goes round")
        elif not any(counts):
            work.note(f"nothing of {', '.join(obj.name for obj in giving)} passes through {', '.join(obj.name for obj in staying)}")
        return {"on": [obj.name for obj in giving], "vertices": counts, "moved_px": round(float(np.linalg.norm(steps, axis=1).max(initial=0.0)) / size, 1)}
    sheets = [Surface.of(cast(bpy.types.Mesh, obj.data), places) for obj, (places, _carries) in zip(giving, stands)]
    order, under = list(range(len(giving))), [-1] * len(giving)
    if len(giving) > 1 and all(len(sheet.triangles) for sheet in sheets):
        large = max(float(np.ptp(places, axis=0).max()) for places, _carries in stands)
        order, under = stacked(sheets, on=_ON * large, lined=_LINED * large)
    gone: dict[int, Floats] = {}
    for k in order:
        obj, (places, carries) = giving[k], stands[k]
        size = work.view.pixel_size(max(float(np.median(work.view.project(places)[1])), 1e-3))
        along, gap = np.zeros_like(places), off * size
        if under[k] >= 0 and gone[under[k]].any():  # a lining, or the trim on a hem, goes with its cloth; by itself only out of what it is in deeper
            cloth = sheets[under[k]]
            near = cloth.nearest(places)
            corners, shares = cloth.weights(near)
            along, gap = np.einsum("nk,nkd->nd", shares, gone[under[k]][corners]), -float(np.quantile(near.distance, 0.9))
        steps, many = _out(places + along, links_of(cast(bpy.types.Mesh, obj.data)), wall, gap, reach * size, far * size)
        steps = gone[k] = steps + along
        most, pieces = max(most, float(np.linalg.norm(steps, axis=1).max(initial=0.0)) / size), pieces + many
        counts[k] = offset(work, obj, unposed(steps, carries))
    names = [obj.name for obj in giving]
    if not any(counts):
        work.note(f"nothing of {', '.join(names)} passes through {', '.join(obj.name for obj in staying)}")
    return {"on": names, "pieces": pieces, "vertices": counts, "moved_px": round(most, 1)}


def links_of(mesh: bpy.types.Mesh) -> Ints:
    """The ends of each edge."""
    ends = np.empty(2 * len(mesh.edges), dtype=np.int32)
    mesh.edges.foreach_get("vertices", cast(Any, ends))
    return ends.reshape(-1, 2).astype(np.int64)


@dataclass(frozen=True)
class Wall:
    """What stays: its faces as they were modelled, in the pose they are in, and how far a live shell stands out from each."""

    surface: Surface
    shell: Floats


def _of_legs(obj: bpy.types.Object, mesh: bpy.types.Mesh) -> npt.NDArray[np.bool_]:
    """Which vertices follow the hips and the legs most: hands that hang beside a skirt are not in it."""
    ours = np.array([group.name.startswith(_LEGS) for group in obj.vertex_groups] or [False])
    rig = obj.find_armature()
    if rig is None or not ours.any():
        return np.ones(len(mesh.vertices), dtype=np.bool_)
    bones = np.array([group.name in cast(bpy.types.Armature, rig.data).bones for group in obj.vertex_groups])
    out = np.zeros(len(mesh.vertices), dtype=np.bool_)
    for index, vertex in enumerate(mesh.vertices):
        held = [(entry.weight, entry.group) for entry in vertex.groups if entry.group < len(bones) and bones[entry.group]]
        out[index] = bool(held) and bool(ours[max(held)[1]])
    return out


def wall_of(work: Work, staying: Sequence[bpy.types.Object], arg: str = "of", *, below: bool = False) -> Wall:
    """The surface of what stays, in the pose it is in; ``below`` only that of the hips and the legs."""
    places, corners, shells = [], [], []
    count = 0
    for obj in staying:
        mesh = cast(bpy.types.Mesh, obj.data)
        places.append(posed(work, obj, mesh)[0])
        mesh.calc_loop_triangles()
        own = np.empty(3 * len(mesh.loop_triangles), dtype=np.int32)
        mesh.loop_triangles.foreach_get("vertices", cast(Any, own))
        own = own.reshape(-1, 3)
        if below:
            own = own[_of_legs(obj, mesh)[own].all(axis=1)]
        out = sum(max(0.5 * float(entry.thickness) * (1.0 + float(entry.offset)), 0.0) for entry in obj.modifiers
                  if isinstance(entry, bpy.types.SolidifyModifier) and entry.show_viewport and not entry.use_flip_normals)
        corners.append(own.astype(np.int64) + count)
        shells.append(np.full(len(own), out))
        count += len(places[-1])
    if not sum(len(entry) for entry in corners):
        raise ValueError(f"{arg}: {', '.join(obj.name for obj in staying)} has no faces")
    return Wall(Surface(np.concatenate(places), np.concatenate(corners)), np.concatenate(shells))


def _round(places: Floats, wall: Wall, off: float, soft: float, far: float) -> tuple[Floats, float]:
    """How far each place of a skirt, all its layers together, goes out from the middle of what is in it: one layer goes as far as those beside it, so
    that what lay over another still does. And how far a leg is out of it, if that is too far."""
    inside = wall.surface.positions[np.unique(wall.surface.triangles)]
    low, high = float(places[:, 2].min()), float(places[:, 2].max())
    heights = np.linspace(low, high, 9)
    middles: list[tuple[float, float, float]] = []
    for at in heights:
        there = inside[np.abs(inside[:, 2] - at) < 0.08 * (high - low) + 1e-6, :2]
        if len(there):
            ends = 0.5 * (there.min(axis=0) + there.max(axis=0))
            middles.append((float(at), float(ends[0]), float(ends[1])))
    if not middles:
        return np.zeros_like(places), 0.0
    known = np.array(middles)
    away = np.column_stack([places[:, k] - np.interp(places[:, 2], known[:, 0], known[:, k + 1]) for k in range(2)])
    out = np.column_stack([away / np.maximum(np.linalg.norm(away, axis=1, keepdims=True), 1e-9), np.zeros(len(places))])
    need = _needed(places, out, wall, off, far)
    need = np.where(need > off, need, 0.0)  # only what is in it: else a waist that lies close would swell
    most = float(need.max(initial=0.0))
    if most > _LIFTED * float(np.ptp(inside, axis=0).max()):
        return np.zeros_like(places), most
    # It hangs from its upper edge, which stays.
    held = np.clip((high - places[:, 2]) / (0.3 * (high - low)), 0.0, 1.0)
    return np.maximum(need * np.minimum(4.0 * held, 1.0), _along(places, need, soft) * held * held * (3.0 - 2.0 * held))[:, None] * out, 0.0


def _out(places: Floats, links: Ints, wall: Wall, off: float, soft: float, far: float) -> tuple[Floats, int]:
    """How far each vertex has to go, and how many separate pieces go."""
    total = np.zeros_like(places)
    low, high = wall.surface.positions.min(axis=0) - far, wall.surface.positions.max(axis=0) + far
    if not ((places > low) & (places < high)).all(axis=1).any():
        return total, 0
    hits = wall.surface.nearest(places, reach=far)
    known = hits.triangle >= 0
    faces_to = wall.surface.normals(np.maximum(hits.triangle, 0))
    within = known & (np.einsum("nk,nk->n", places - hits.location, faces_to) < 0.0)
    crossing = np.flatnonzero((within[links[:, 0]] != within[links[:, 1]]) & known[links].all(axis=1))
    if not len(crossing):
        return total, 0
    # Where a piece goes through, and which way the wall faces there.
    ends = links[crossing]
    inner = np.where(within[ends[:, 0]], ends[:, 0], ends[:, 1])
    near = np.minimum(hits.distance[ends[:, 0]], hits.distance[ends[:, 1]]) < 0.5 * far
    ends, inner = ends[near], inner[near]
    label = np.asarray(components(len(places), links), dtype=np.int64)
    moved = 0
    for piece in np.unique(label[inner]):
        mine = np.flatnonzero(label == piece)
        here = label[inner] == piece
        gates = places[ends[here]].mean(axis=1)
        out, long = _outward(places[mine], gates, faces_to[inner[here]], wall, soft, off, far)
        steps = np.zeros((len(mine), 3))
        for _round in range(_ROUNDS):
            need = (_needed if long else _inside)(places[mine] + steps, out, wall, off, far)
            if float(need.max(initial=0.0)) < 1e-6:
                break
            steps += _along(places[mine], need, soft)[:, None] * out
            if not long:  # what is wide is never farther in than ``far``: pushed on and on from layer to layer it would swell up
                gone = np.linalg.norm(steps, axis=1, keepdims=True)
                steps *= np.minimum(1.0, (far + off + float(wall.shell.max())) / np.maximum(gone, 1e-9))
        if steps.any():
            total[mine] = steps
            moved += 1
    return total, moved


def _outward(places: Floats, gates: Floats, faces_to: Floats, wall: Wall, soft: float, off: float, far: float) -> tuple[Floats, bool]:
    """Which way is out for each place of a piece, and whether it is a long one. Such a one, a lock, goes all one way, across itself: of the ways the
    wall faces where it goes through, the one that takes it out soonest. A wide one, such as a skirt, goes at each place as the
    wall faces nearest by."""
    middle = places - places.mean(axis=0)
    spread, axes = np.linalg.eigh(middle.T @ middle)
    if spread[2] > 6.0 * spread[1]:
        axis = axes[:, 2]
        across = faces_to - (faces_to @ axis)[:, None] * axis
        length = np.linalg.norm(across, axis=1)
        across = across[length > 0.2] / length[length > 0.2, None]
        ways: list[Floats] = []
        for way in across:
            if all(float(way @ other) < 0.95 for other in ways):
                ways.append(way)
        if ways:
            costs = [float(_needed(places, np.broadcast_to(way, places.shape), wall, off, 4.0 * far).max(initial=0.0)) for way in ways]
            return np.broadcast_to(ways[int(np.argmin(costs))], places.shape), True
    apart = np.linalg.norm(places[:, None] - gates[None], axis=2)
    apart -= apart.min(axis=1, keepdims=True)
    out, settled = np.zeros_like(places), np.zeros(len(places), dtype=np.bool_)
    for near in (soft, soft / 2.0, soft / 4.0, soft / 8.0):  # what goes right round, such as a waist, has them face every way: there only the nearest count
        weight = np.exp(-apart / near)
        turned = weight @ faces_to
        length = np.linalg.norm(turned, axis=1)
        out[~settled] = turned[~settled] / np.maximum(length[~settled], 1e-9)[:, None]
        settled |= length > 0.6 * weight.sum(axis=1)
    return out, False


def _needed(places: Floats, out: Floats, wall: Wall, off: float, far: float) -> Floats:
    """How far places have to go out to lie on the wall: the last of it on their way."""
    hit, along = wall.surface.cast(places + far * out, -out, reach=far + off + float(wall.shell.max()))
    there = hit >= 0
    faces_it = np.einsum("nk,nk->n", wall.surface.normals(np.maximum(hit, 0)), out) > 0.05
    need = np.where(there, far - np.where(there, along, 0.0) + off + wall.shell[np.maximum(hit, 0)], 0.0)
    return np.where(there & faces_it, np.maximum(need, 0.0), 0.0)


def _inside(places: Floats, out: Floats, wall: Wall, off: float, far: float) -> Floats:
    """How far places that are in the wall have to go to be out of it, the first time: what is wide goes round things and between
    them, a skirt round the hips and over the thighs, and must not come out past the next of them. A place that is clear of the wall
    stays, even if its way out leads through it: the far rim of a cuff does not go through the arm."""
    hit, along = wall.surface.cast(places - off * out, out, reach=far + off)
    leaves = (hit >= 0) & (np.einsum("nk,nk->n", wall.surface.normals(np.maximum(hit, 0)), out) > 0.05)
    near = wall.surface.nearest(places, reach=far)
    above = np.einsum("nk,nk->n", places - near.location, wall.surface.normals(np.maximum(near.triangle, 0)))
    # Behind the wall it looks straight at its back; off the open end of a sleeve it looks at the edge.
    leaves &= (near.triangle >= 0) & ((near.distance < off) | (above < -0.5 * near.distance))
    return np.where(leaves, np.where(leaves, along, 0.0) + wall.shell[np.maximum(hit, 0)], 0.0)


def _along(places: Floats, need: Floats, soft: float) -> Floats:
    """The way each place goes: as far as any beside it has to, and less and less further off."""
    pushed = np.flatnonzero(need > 0.0)
    pushed = pushed[np.argsort(-need[pushed], kind="stable")]
    cells = np.floor((places[pushed] - places.min(axis=0)) / (0.1 * soft)).astype(np.int64)
    pushed = pushed[np.sort(np.unique(cells, axis=0, return_index=True)[1])]  # of those close together, the farthest pushed says it all
    share = need.copy()
    for start in range(0, len(pushed), 64):
        some = pushed[start:start + 64]
        apart = np.linalg.norm(places[:, None] - places[some][None], axis=2) / soft
        fade = np.clip(1.5 - apart, 0.0, 1.0)
        share = np.maximum(share, (need[some] * fade * fade * (3.0 - 2.0 * fade)).max(axis=1))
    return share
