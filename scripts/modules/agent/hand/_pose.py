# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Posing a figure that has a skeleton: take hold of a hand, a foot, the head or the hips in the picture and pull.

What the figure wears follows. A thing that is not yet tied to the skeleton takes the weights of the skin under it: a small
piece as a whole, so that it stays hard, a cloth place by place. What lies on another thing, such as a trim on its cloth or a
strap on a boot, takes the weights of that thing, or the two would part or sink into each other where a limb bends. The skeleton stands as it did when the figure was built after
``rest``, so that it goes to a game engine as any other.
"""

from __future__ import annotations

__all__ = ("HANDS", "STANCES", "pose", "posed", "unposed")

import itertools
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, NamedTuple, cast

import bpy
import numpy as np
import numpy.typing as npt
from mathutils import Matrix, Quaternion, Vector

from .. import _weights
from .._links import components
from .._nearest import Surface
from .._numbers import number, shown
from ..mocap import _pose
from ..mocap.character import FINGERS, SLOTS
from ..motion._body import Rig
from ..rig.joints import follow
from ..schema import suggest
from ..skin import MOTIONS, attach
from ..skin import (
    _Skeleton as Skeleton,  # pyright: ignore[reportPrivateUsage]  (the one reader of anatomical motions)
)
from ._eyes import things, visible
from ._grip import FINGERS as _LONG
from ._grip import Hand, Held, seen
from ._work import AFTER, Work, box_of, point_arg

Floats = npt.NDArray[np.float64]
Ints = npt.NDArray[np.int64]

#: How each finger bends, from its root to its tip in degrees; thumb, index, middle, ring, little. The last: how far they fan.
HANDS: dict[str, tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float], tuple[float, float, float],
                       tuple[float, float, float], float]] = {
    "OPEN": ((0, 0, 0), (0, 0, 0), (0, 0, 0), (0, 0, 0), (0, 0, 0), 0),
    "RELAXED": ((4, 8, 10), (10, 16, 10), (16, 22, 14), (22, 28, 16), (26, 30, 18), 0),
    "GRACEFUL": ((6, 10, 6), (2, 6, 4), (16, 20, 10), (22, 26, 12), (8, 14, 8), 5),
    "SPREAD": ((-6, 0, 0), (0, 2, 2), (2, 4, 2), (2, 4, 2), (0, 2, 2), 11),
    "FIST": ((26, 36, 42), (78, 96, 62), (80, 98, 64), (80, 98, 64), (80, 96, 62), 0),
    "GRIP": ((10, 26, 30), (52, 64, 40), (56, 68, 42), (60, 70, 44), (62, 72, 44), 0),
    "POINT": ((14, 34, 40), (2, 4, 2), (78, 96, 62), (80, 98, 64), (80, 96, 62), 0),
    "PEACE": ((14, 38, 42), (0, 2, 2), (2, 4, 2), (78, 96, 62), (80, 96, 62), 9),
}
_UNDER = "under clothes"  # the vertex group and the modifier of the skin that is left out
_SWING = ((15.0, 60.0), (0.35, 1.0))  # degrees that a leg swings, and the share of a skirt that goes with it
_WRIST = 75.0  # degrees that a wrist bends
_ON = 0.008  # of the figure's height: what is no farther off a larger thing lies on it
_LINED = 0.003  # and what is no farther off one of about its own size is its lining, or the cloth over that
_SLOW = 0.06  # over how much of the height the share of a leg that goes with a hanging cloth changes, at the least
_SMOOTH = 0.03  # as far, of the height, are the weights of the trunk's skin evened out for what is worn on it
_THUMB = ("thumb", "index", "middle", "ring", "pinky")


@dataclass(frozen=True)
class _Stance:
    """A way to stand. Lengths are shares of a leg's length; right and left are the figure's own."""

    #: The hips: towards the left, ahead and up from where they are, then how they lean ahead, tip to the right and turn left.
    hips: tuple[float, float, float, float, float, float]
    #: Each foot: outwards, ahead and up from under its hip, then turned out, and its toes up (below 0: up on its toes).
    left: tuple[float, float, float, float, float]
    right: tuple[float, float, float, float, float]
    #: Each arm: forward, how far the elbow bends, and off the body.
    arms: tuple[tuple[float, float, float], tuple[float, float, float]]
    #: The spine, then the head: lean ahead, tip to the right, turn left.
    spine: tuple[float, float, float]
    head: tuple[float, float, float]
    hands: tuple[str, str] = ("RELAXED", "RELAXED")


STANCES: dict[str, _Stance] = {
    # The weight on the right leg, the left one free: hips and shoulders tip against each other.
    "STAND": _Stance((-0.065, 0.0, -0.014, -2.0, -7.5, 10.0), (0.075, 0.13, 0.0, 28.0, 0.0), (-0.045, 0.0, 0.0, 6.0, 0.0),
                     ((-8.0, 18.0, 15.0), (8.0, 28.0, 11.0)), (-3.0, 13.0, -16.0), (3.0, -8.0, -6.0)),
    # Slender: the left foot set before the right one on its toes, the body turned over it, a hand before the chest.
    "POISE": _Stance((-0.05, 0.0, -0.02, -3.0, -10.0, 14.0), (-0.012, 0.15, 0.0, 18.0, -12.0), (-0.02, -0.02, 0.0, 16.0, 0.0),
                     ((-22.0, 26.0, 22.0), (34.0, 96.0, 6.0)), (-5.0, 14.0, -26.0), (4.0, -10.0, 2.0), ("GRACEFUL", "GRACEFUL")),
    # The free foot on its toes behind the other, a hand beside the cheek.
    "PONDER": _Stance((-0.07, 0.0, -0.022, -2.0, -10.0, -14.0), (-0.03, -0.10, 0.0, 34.0, -38.0), (-0.05, 0.02, 0.0, 4.0, 0.0),
                      ((30.0, 100.0, 10.0), (-16.0, 30.0, 22.0)), (-4.0, 15.0, 22.0), (3.0, -9.0, -10.0), ("GRACEFUL", "RELAXED")),
    # The free foot drawn in before the other, the right hand up.
    "GREET": _Stance((-0.09, 0.0, -0.03, -3.0, -15.0, 18.0), (-0.02, 0.20, 0.0, 32.0, -14.0), (-0.06, -0.02, 0.0, 14.0, 0.0),
                     ((-14.0, 30.0, 18.0), (78.0, 66.0, 30.0)), (-6.0, 23.0, -24.0), (4.0, -14.0, 6.0), ("RELAXED", "OPEN")),
    "READY": _Stance((0.0, 0.0, -0.10, 8.0, 0.0, -28.0), (0.12, 0.26, 0.0, 8.0, 0.0), (0.12, -0.24, 0.0, 50.0, 0.0),
                     ((38.0, 82.0, 20.0), (-12.0, 88.0, 28.0)), (8.0, 0.0, 6.0), (-6.0, 0.0, 22.0), ("FIST", "FIST")),
    "WALK": _Stance((0.0, 0.03, -0.035, 3.0, 0.0, -6.0), (-0.03, 0.30, 0.0, 4.0, 14.0), (-0.03, -0.30, 0.035, 4.0, -32.0),
                    ((-24.0, 12.0, 9.0), (26.0, 26.0, 9.0)), (1.0, 0.0, 12.0), (0.0, 0.0, -5.0)),
    "CAST": _Stance((-0.02, 0.03, -0.05, 2.0, 0.0, 14.0), (0.09, -0.16, 0.0, 34.0, 0.0), (0.07, 0.22, 0.0, 4.0, 0.0),
                    ((-28.0, 34.0, 38.0), (88.0, 12.0, 14.0)), (-4.0, 0.0, 14.0), (3.0, 0.0, -20.0), ("GRACEFUL", "SPREAD")),
    "LEAP": _Stance((0.0, 0.0, 0.30, 12.0, 0.0, 8.0), (0.0, 0.16, 0.62, 4.0, -26.0), (0.0, -0.46, 0.22, 6.0, -52.0),
                    ((-46.0, 26.0, 34.0), (74.0, 28.0, 26.0)), (-4.0, 0.0, 6.0), (-6.0, 0.0, -8.0), ("GRACEFUL", "SPREAD")),
    "SIT": _Stance((0.0, 0.0, -0.50, -4.0, 0.0, 0.0), (0.0, 0.44, 0.0, 6.0, 0.0), (0.0, 0.48, 0.0, 6.0, 0.0),
                   ((34.0, 52.0, 10.0), (34.0, 52.0, 10.0)), (6.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
    "KNEEL": _Stance((0.0, 0.02, -0.44, 4.0, 0.0, 0.0), (0.06, 0.42, 0.0, 10.0, 0.0), (0.02, -0.42, 0.05, 4.0, -56.0),
                     ((46.0, 40.0, 14.0), (-6.0, 22.0, 14.0)), (4.0, 0.0, 0.0), (6.0, 0.0, 0.0)),
}


@dataclass(eq=False)
class _Figure:
    """A figure's skeleton as it stands now, in the armature's own space."""

    obj: bpy.types.Object
    rig: Rig = field(init=False)
    skeleton: Skeleton = field(init=False)
    slots: dict[str, str] = field(init=False)
    bases: dict[str, Matrix] = field(init=False)
    matrices: dict[str, Matrix] = field(init=False)

    def __post_init__(self) -> None:
        self.rig = Rig(self.obj)
        self.skeleton = Skeleton(cast(bpy.types.Armature, self.obj.data))
        self.slots = self.rig.ch.bones()
        self.bases = {bone.name: bone.matrix_basis.copy() for bone in _pose.pose(self.obj).bones}
        self.turned({})

    def turned(self, rotations: Mapping[str, Quaternion], heads: Mapping[str, Vector] | None = None) -> None:
        """Turn bones to rotations, and put some at places."""
        self.matrices, changed = self.rig.solve(self.bases, rotations, heads)
        self.bases.update(changed)

    def at(self, bone: str) -> Vector:
        return self.matrices[bone].to_translation()

    def way(self, bone: str) -> Quaternion:
        return self.matrices[bone].to_quaternion()

    def set(self, bone: str, moves: Sequence[tuple[Vector, float]]) -> None:
        """Turn a bone from how it was built, about ways of the skeleton at rest, one after another."""
        frame = self.rig.rest[bone].to_3x3().normalized()
        whole = Quaternion()
        for axis, degrees in moves:
            whole = Quaternion(axis, math.radians(degrees)) @ whole
        local = (frame.transposed() @ whole.to_matrix() @ frame).to_quaternion()
        location, _rotation, scale = self.bases[bone].decompose()
        self.bases[bone] = Matrix.LocRotScale(location.to_tuple(), local, scale.to_tuple())

    def slot_of(self, bone: str) -> str:
        """What part a bone is of: its own slot, or that of the nearest bone above it that has one."""
        found: bpy.types.Bone | None = _pose.bones(self.obj)[bone]
        while found is not None and found.name not in self.slots:
            found = found.parent
        return "hips" if found is None else self.slots[found.name]


def _figure(work: Work, on: object, at: Floats | None) -> bpy.types.Object:
    """The skeleton of the figure that is meant."""
    if on is not None or work.on is not None:
        obj = work.named(on if on is not None else work.on)
        found = obj if obj.type == 'ARMATURE' else obj.find_armature()
        if found is None:
            raise ValueError(f"on: {obj.name!r} has no skeleton: agent.rig builds one, and agent.hero.base_character makes a figure with one")
        return found
    if at is not None and work.shows(at):
        found = work.target(at[None], edit=False).find_armature()
        if found is not None:
            return found
    rigs = {found.session_uid: found for obj in visible() if (found := obj.find_armature()) is not None}
    if len(rigs) != 1:
        raise ValueError("on: name the figure, or its skeleton" + (f": {', '.join(sorted(rig.name for rig in rigs.values()))}" if rigs else
                         "; nothing here has one: agent.hero.base_character makes a figure with one"))
    return next(iter(rigs.values()))


def _freed(work: Work, obj: bpy.types.Object) -> None:
    """Take the controls off the skeleton's limbs, which stay as they are, and note how all of it stood."""
    bones = _pose.pose(obj).bones
    data = cast(bpy.types.Armature, obj.data)
    deform = {bone.name for bone in data.bones if bone.use_deform}
    held = [c for bone in bones for c in bone.constraints
            if not c.mute and getattr(c, "target", None) == obj and str(getattr(c, "subtarget", "")) not in deform]
    before = {bone.name: bone.matrix_basis.copy() for bone in bones}
    names = [(bone.name, c.name) for bone in bones for c in bone.constraints if c in held]
    if held:
        bpy.context.view_layer.update()
        stood = {bone.name: bone.matrix.copy() for bone in bones}
        limbs = {name for name, _constraint in names}
        limbs |= {above.name for name in limbs for above in (data.bones[name].parent,) if above is not None}
        relative = _pose.Solver(obj).relative
        for name in limbs:
            above = data.bones[name].parent
            under = relative[name] if above is None else stood[above.name] @ relative[name]
            bones[name].matrix_basis = under.inverted() @ stood[name]
        for constraint in held:
            constraint.mute = True

    def back() -> None:
        for name, basis in before.items():
            bones[name].matrix_basis = basis
        for name, constraint in names:
            bones[name].constraints[constraint].mute = False

    work.journal.ways.append(back)


# -- What it wears --------------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class _Worn:
    """A thing that was tied to a skeleton."""

    obj: bpy.types.Object
    off: Floats  #: how far each of its places is off the skin, of the figure's height
    close: Floats  #: how closely each goes with the skin, 0 for what hangs free
    long: Floats  #: its edges, of the figure's height
    on: bpy.types.Object | None = None  #: the thing it lies on
    lent: Callable[[Floats], Floats] | None = None  #: its weights, by those of that thing


def _tie(work: Work, armature: bpy.types.Object, wear: object, stiff: Sequence[bpy.types.Object]) -> list[_Worn]:
    """Tie things to a skeleton by the skin under them, or by what they lie on: those that were. Some stay stiff."""
    bodies = [obj for obj in visible() if obj.type == 'MESH' and obj.find_armature() == armature]
    if not bodies:
        raise ValueError(f"nothing is tied to {armature.name!r}: agent.skin.bind ties a body to its skeleton")
    names = [bone.name for bone in cast(bpy.types.Armature, armature.data).bones if bone.use_deform]
    body = max(bodies, key=lambda obj: len(cast(bpy.types.Mesh, obj.data).vertices) * (1.0 if "agent_landmarks" in obj else 1e-3))
    low, high = box_of(body)
    tall = float((high - low).max())
    if wear is None:
        found = []
        for obj in visible():
            if obj.type != 'MESH' or obj.find_armature() is not None or _hangs_on(obj, armature):
                continue
            a, b = box_of(obj)
            if (a > low - 0.45 * tall).all() and (b < high + 0.45 * tall).all() and (a < high + 0.12 * tall).all() and (b > low - 0.12 * tall).all():
                found.append(obj)
    else:
        found = [] if isinstance(wear, (list, tuple)) and not wear else [obj for obj in things(wear, "wear") if obj.find_armature() is None]
    if not found:
        return []
    mesh = cast(bpy.types.Mesh, body.data)
    weights = _weights_of(body, names)
    shifts = _shifts(armature, names)
    now = _skinned(work.world(body, mesh), weights, shifts)
    surface = Surface.of(mesh, now)
    rig = Rig(armature)
    top = names.index(head) if (head := rig.head) in names else -1
    arms = [(own, Surface(surface.positions, surface.triangles[weights[surface.triangles][:, :, own].sum(axis=(1, 2)) > 1.5]))
            for arm in rig.arms.values() if len(own := _below(armature, arm.upper, names))]
    meshes = [obj for obj in found if isinstance(obj.data, bpy.types.Mesh)]
    for obj in found:
        if obj not in meshes:
            work.note(f"{obj.name!r} is a {obj.type.lower()}, not a mesh: it does not follow the figure")
    # The skin's weights have creases on the trunk, where a bone is one too many for a place. Cloth drawn over it has none.
    limbs = [k for part in (*(arm.upper for arm in rig.arms.values()), *(leg.thigh for leg in rig.legs.values()), rig.neck[0] if rig.neck else rig.head) if part in names
             for k in _below(armature, part, names)]
    links = _ends_of(mesh)
    soft = weights.copy()
    _evened(soft, links, np.linalg.norm(now[links[:, 0]] - now[links[:, 1]], axis=1), np.clip(1.0 - weights[:, limbs].sum(axis=1), 0.0, 1.0), _SMOOTH * tall)
    soft /= np.maximum(soft.sum(axis=1, keepdims=True), 1e-12)
    over = [Surface.of(worn, work.world(obj, worn)) for obj in meshes if isinstance(worn := obj.data, bpy.types.Mesh)]
    order, under = stacked(over, on=_ON * tall, lined=_LINED * tall)
    tied: dict[int, _Worn] = {}
    for k in order:
        carrier = None if under[k] < 0 else (over[under[k]], tied[under[k]])
        tied[k] = _tie_one(work, meshes[k], armature, names, surface, soft, tall, top, arms, shifts, meshes[k] in stiff, carrier)
    _swells(armature, body, list(tied.values()), lambda obj: np.clip(1.0 - _weights_of(obj, names)[:, limbs].sum(axis=1), 0.0, 1.0))
    if over:
        crown = weights[:, _below(armature, names[top], names)].sum(axis=1) > 0.5 if top >= 0 else np.zeros(len(now), dtype=np.bool_)
        _under(work, body, now, crown, over, tall)
    return list(tied.values())


def stacked(things_: Sequence[Surface], *, on: float, lined: float) -> tuple[list[int], list[int]]:
    """Which worn thing each one lies on, -1 for the skin, and an order in which what is under comes before what lies on it. It lies
    on the nearest of those that are at least twice as large, if nearly all of it is no farther than ``on`` off that; and on one of
    about its own size, as a lining does, if it is no farther than ``lined``."""
    corners = [entry.positions[entry.triangles] for entry in things_]
    areas = np.array([0.5 * float(np.linalg.norm(np.cross(at[:, 1] - at[:, 0], at[:, 2] - at[:, 0]), axis=1).sum()) for at in corners])
    boxes = [(entry.positions.min(axis=0), entry.positions.max(axis=0)) for entry in things_]
    order = np.argsort(-areas, kind="stable").tolist()
    under = [-1] * len(things_)
    for place, k in enumerate(order):
        own = things_[k].positions
        own = own[np.linspace(0, len(own) - 1, min(len(own), 400)).astype(np.int64)]
        best = on
        for other in order[:place]:
            low, high = boxes[other]
            near = best if areas[other] >= 2.0 * areas[k] else min(best, lined)
            if ((own > low - near) & (own < high + near)).all(axis=1).mean() < 0.9:
                continue
            far = float(np.quantile(things_[other].nearest(own).distance, 0.9))
            if far < near:
                best, under[k] = far, other
    return order, under


def _under(work: Work, body: bpy.types.Object, places: Floats, head: npt.NDArray[np.bool_], worn: Sequence[Surface], tall: float) -> None:
    """Leave out the skin that lies under clothes, as game models do: however the figure moves, it cannot come through them.
    It stays under what hangs loose, near every hem and opening, and on the head."""
    mesh = cast(bpy.types.Mesh, body.data)
    skin = Surface.of(mesh, places)
    # Not a skirt or a wide sleeve: one looks into those from below, and they swing away.
    worn = [surface for surface in worn if len(surface.triangles) and _off(surface, skin) < 0.012 * tall]
    if not worn:
        return
    first = np.cumsum([0, *(len(surface.positions) for surface in worn)])
    cloth = Surface(np.concatenate([surface.positions for surface in worn]),
                    np.concatenate([surface.triangles + start for surface, start in zip(worn, first, strict=False)]))
    corners = np.cross(places[skin.triangles[:, 1]] - places[skin.triangles[:, 0]], places[skin.triangles[:, 2]] - places[skin.triangles[:, 0]])
    out = np.column_stack([np.bincount(skin.triangles.ravel(), np.repeat(corners[:, k], 3), len(places)) for k in range(3)])
    out /= np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)
    dip = 0.003 * tall
    hit, _away = cloth.cast(places - dip * out, out, reach=0.014 * tall + dip)
    under, _away = cloth.cast(places, -out, reach=0.005 * tall)  # it comes through as it is
    met = np.zeros(len(places), dtype=np.bool_)
    for found in (hit, under):
        seen = np.flatnonzero(found >= 0)
        met[seen] |= np.einsum("nk,nk->n", cloth.normals(found[seen]), out[seen]) > 0.0  # its inside: not a coat an arm hangs beside
    met &= ~head
    ends = np.empty(2 * len(mesh.edges), dtype=np.int32)
    mesh.edges.foreach_get("vertices", cast(Any, ends))
    links = ends.reshape(-1, 2).astype(np.int64)
    lengths = np.linalg.norm(places[links[:, 0]] - places[links[:, 1]], axis=1)
    # Close the small holes where the skin already comes through, then stay clear of every border.
    met = _far(~(_far(met, links, lengths) < 0.007 * tall), links, lengths) >= 0.007 * tall
    met = (_far(~met, links, lengths) > 0.01 * tall) & ~head
    # A face goes with any one of its corners: only where all the corners round it lie under clothes.
    loops, sizes = np.empty(len(mesh.loops), dtype=np.int32), np.empty(len(mesh.polygons), dtype=np.int32)
    mesh.loops.foreach_get("vertex_index", loops)
    mesh.polygons.foreach_get("loop_total", sizes)
    owner = np.repeat(np.arange(len(sizes)), sizes)
    shows = np.bincount(owner, ~met[loops], len(sizes)) > 0
    met &= np.bincount(loops, shows[owner], len(met)) == 0
    if not met.any() or met.all():
        return
    group = body.vertex_groups.get(_UNDER) or body.vertex_groups.new(name=_UNDER)
    before = np.asarray(_weights.matrix(mesh, {group.index: 0}, 1), dtype=np.float64)[:, 0] > 0.5
    _weights.assign(body, [group], (met | before).astype(np.float64)[:, None])
    modifier = body.modifiers.get(_UNDER)
    new = modifier is None
    if modifier is None:
        modifier = body.modifiers.new(_UNDER, 'MASK')
        mask = cast(bpy.types.MaskModifier, modifier)
        mask.vertex_group, mask.invert_vertex_group = group.name, True
        after = next(k for k, entry in enumerate(body.modifiers) if entry.type == 'ARMATURE') + 1
        body.modifiers.move(len(body.modifiers) - 1, after)

    def undone() -> None:
        if new:
            body.modifiers.remove(body.modifiers[_UNDER])
            body.vertex_groups.remove(body.vertex_groups[_UNDER])
        else:
            _weights.assign(body, [body.vertex_groups[_UNDER]], before.astype(np.float64)[:, None])

    work.journal.ways.append(undone)
    work.touch(body)


def _off(cloth: Surface, skin: Surface) -> float:
    """How far off the skin a cloth lies: half of it, by area, lies nearer."""
    corners = cloth.positions[cloth.triangles]
    areas = np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1)
    away = skin.nearest(corners.mean(axis=1)).distance
    order = np.argsort(away)
    return float(away[order][np.searchsorted(np.cumsum(areas[order]), 0.5 * areas.sum()).clip(0, len(away) - 1)])


def _far(from_: npt.NDArray[np.bool_], links: Ints, lengths: Floats) -> Floats:
    """How far each place is from the nearest of some, along the edges; those further than some rings are only told to be far."""
    away = np.where(from_, 0.0, np.inf)
    for _ring in range(24):
        nearer = away.copy()
        np.minimum.at(nearer, links[:, 0], away[links[:, 1]] + lengths)
        np.minimum.at(nearer, links[:, 1], away[links[:, 0]] + lengths)
        if np.array_equal(nearer, away):
            break
        away = nearer
    return away


def _below(armature: bpy.types.Object, top: str, names: Sequence[str]) -> Ints:
    """Which of some bones are a bone or hang from it."""
    bone = cast(bpy.types.Armature, armature.data).bones[top]
    own = {bone.name, *(child.name for child in bone.children_recursive)}
    return np.array([k for k, name in enumerate(names) if name in own], dtype=np.int64)


def _hangs_on(obj: bpy.types.Object, armature: bpy.types.Object) -> bool:
    parent = obj.parent
    while parent is not None:
        if parent == armature or parent.find_armature() == armature:
            return True
        parent = parent.parent
    return False


def _raw_weights(obj: bpy.types.Object, names: Sequence[str]) -> Floats:
    """A row for each vertex, a column for each bone, as they are."""
    columns = {group.index: names.index(group.name) for group in obj.vertex_groups if group.name in names}
    return np.asarray(_weights.matrix(cast(bpy.types.Mesh, obj.data), columns, len(names)), dtype=np.float64)


def _weights_of(obj: bpy.types.Object, names: Sequence[str]) -> Floats:
    """The same with every row's sum 1."""
    table = _raw_weights(obj, names)
    return table / np.maximum(table.sum(axis=1, keepdims=True), 1e-12)


def _shifts(armature: bpy.types.Object, names: Sequence[str]) -> Floats:
    """How each bone carries what is tied to it from the pose it was built in to this one, in the world: (n, 3, 4)."""
    bpy.context.view_layer.update()
    here = armature.matrix_world
    back = here.inverted()
    bones = _pose.pose(armature).bones
    return np.array([(here @ bones[name].matrix @ bones[name].bone.matrix_local.inverted() @ back) for name in names], dtype=np.float64)[:, :3]


def posed(work: Work, obj: bpy.types.Object, mesh: bpy.types.Mesh) -> tuple[Floats, Floats | None]:
    """Where the vertices of a thing are in the picture, and how the pose of its armature brought each there, in the world:
    (vertices, 3, 4), or None for one that is as it was built."""
    world = work.world(obj, mesh)
    armature = next((entry.object for entry in obj.modifiers if isinstance(entry, bpy.types.ArmatureModifier) and entry.show_viewport and entry.object), None)
    if armature is None:
        return world, None
    bones = cast(bpy.types.Armature, armature.data).bones
    names = [group.name for group in obj.vertex_groups if group.name in bones and bones[group.name].use_deform]
    moves = _shifts(armature, names) if names else np.empty((0, 3, 4))
    if np.allclose(moves, np.eye(3, 4), atol=1e-5):
        return world, None
    weights = _weights_of(obj, names)
    carries = np.einsum("nb,bij->nij", weights, moves)
    carries[weights.sum(axis=1) < 0.5] = np.eye(3, 4)  # tied to nothing: it stays
    return np.einsum("nij,nj->ni", carries[:, :, :3], world) + carries[:, :, 3], carries


def unposed(steps: Floats, carries: Floats | None) -> Floats:
    """Steps in the picture as they have to be before the pose carries them."""
    return steps if carries is None else np.linalg.solve(carries[:, :, :3], steps[..., None])[..., 0]


def tied_as(work: Work, obj: bpy.types.Object, other: bpy.types.Object) -> None:
    """Tie a copy of a part of a posed thing, made where that shows, to the same bones: it stays there, and goes with the pose from now on."""
    for group in other.vertex_groups:
        if group.name not in obj.vertex_groups:
            _ = obj.vertex_groups.new(name=group.name)
    for entry in other.modifiers:
        if isinstance(entry, bpy.types.ArmatureModifier) and entry.object is not None:
            own = cast(bpy.types.ArmatureModifier, obj.modifiers.new(entry.name, 'ARMATURE'))
            own.object, own.use_deform_preserve_volume, own.show_viewport = entry.object, entry.use_deform_preserve_volume, entry.show_viewport
            obj.modifiers.move(len(obj.modifiers) - 1, 0)
            break
    mesh = cast(bpy.types.Mesh, obj.data)
    _now, carries = posed(work, obj, mesh)
    if carries is not None:
        matrix = np.array(cast(Any, obj.matrix_world), dtype=np.float64)
        built = unposed(work.world(obj, mesh) - carries[:, :, 3], carries)
        mesh.vertices.foreach_set("co", cast(Any, ((built - matrix[:3, 3]) @ np.linalg.inv(matrix[:3, :3]).T).astype(np.float32).ravel()))
        mesh.update()
    work.touch(obj)


def _skinned(points: Floats, weights: Floats, shifts: Floats) -> Floats:
    mixed = np.einsum("nb,bij->nij", weights, shifts)
    return np.einsum("nij,nj->ni", mixed[:, :, :3], points) + mixed[:, :, 3]


def _around(surface: Surface, weights: Floats, places: Floats, off: Floats, tall: float) -> Floats:
    """The weights of the skin round some places: the further off a place, the more of it."""
    corners = surface.positions[surface.triangles]
    areas = np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1)
    count = min(1200, len(areas))
    picked = np.searchsorted(np.cumsum(areas), (np.arange(count) + 0.5) / count * float(areas.sum())).clip(0, len(areas) - 1)
    middles, theirs = corners[picked].mean(axis=1), weights[surface.triangles[picked]].mean(axis=1)
    # They change slowly from place to place: enough to know them on a coarse grid, and between its points.
    cell = 0.014 * tall
    low = places.min(axis=0) - 0.5 * cell
    at = (places - low) / cell
    base = np.floor(at).astype(np.int64)
    part = at - base
    dims = base.max(axis=0) + 2
    ways = np.array([(x, y, z) for x in (0, 1) for y in (0, 1) for z in (0, 1)])
    near = base[:, None] + ways
    keys, index = np.unique((near[..., 0] * dims[1] + near[..., 1]) * dims[2] + near[..., 2], return_inverse=True)
    if len(keys) >= len(places):
        return _mixed(middles, theirs, places, off, tall)
    spots = np.column_stack([keys // (dims[1] * dims[2]), keys // dims[2] % dims[1], keys % dims[2]]) * cell + low
    known = _mixed(middles, theirs, spots, surface.nearest(spots).distance, tall)
    index = index.reshape(len(places), 8)
    out = np.zeros((len(places), weights.shape[1]))
    for k, way in enumerate(ways):
        out += np.where(way, part, 1.0 - part).prod(axis=1)[:, None] * known[index[:, k]]
    return out


def _mixed(middles: Floats, theirs: Floats, places: Floats, off: Floats, tall: float) -> Floats:
    """The mean of what is known at some points, for each place mostly of those that are near."""
    out = np.empty((len(places), theirs.shape[1]))
    from_, shift = theirs.astype(np.float32), middles.mean(axis=0)
    points = (middles - shift).astype(np.float32)
    for start in range(0, len(places), 1024):
        here = slice(start, start + 1024)
        spots = (places[here] - shift).astype(np.float32)
        far = (spots ** 2).sum(axis=1)[:, None] + (points ** 2).sum(axis=1) - 2.0 * spots @ points.T
        reach = 2.0 * np.maximum(0.9 * off[here], 0.022 * tall) ** 2
        near = np.exp((far.min(axis=1, keepdims=True) - far) / reach[:, None].astype(np.float32))
        out[here] = near @ from_ / near.sum(axis=1, keepdims=True)
    return out


def _evened(weights: Floats, links: Ints, lengths: Floats, much: Floats, reach: float) -> None:
    """Even weights out along a cloth, as far as ``reach``: laid over a crease of the skin it bends in a wide curve, and does not crumple in it."""
    used = np.flatnonzero(weights.max(axis=0) > 0.004)
    weights[:, used] = np.maximum(_spread(weights[:, used], links, lengths, much, reach), 0.0)


def _spread(values: Floats, links: Ints, lengths: Floats, much: Floats, reach: float) -> Floats:
    """The mean of values round each place of a mesh, as wide as ``reach``, as far as each place takes part (``much``)."""
    count, wide = values.shape
    if not len(links) or not much.any():
        return values
    usual = max(float(np.median(lengths)), 1e-9)
    rounds = min(max(round((reach / usual) ** 2), 1), 160)
    a, b = links.T
    pull = 1.0 / np.maximum(lengths / usual, 0.05)  # the nearer, the more: beside a cut some are very near
    share = (much / np.maximum(np.bincount(a, pull, count) + np.bincount(b, pull, count), 1e-9))[:, None].astype(np.float32)
    left = (1.0 - much)[:, None].astype(np.float32)

    def meaned(table: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
        """Each vertex as the mean of those it is joined to, as far as it takes part."""
        around = np.column_stack([np.bincount(a, pull * table[b, k], count) + np.bincount(b, pull * table[a, k], count) for k in range(wide)]).astype(np.float32)
        return (left * table + share * around).astype(np.float32)

    # So many rounds of going half way to the mean, written out in Chebyshev polynomials of it: the late ones hardly count.
    here = values.astype(np.float32)
    part = math.exp(math.lgamma(2 * rounds + 1) - 2.0 * math.lgamma(rounds + 1) - 2.0 * rounds * math.log(2.0))
    out, before, now = part * here, here, meaned(here)
    for k in range(1, rounds + 1):
        part *= (rounds - k + 1) / (rounds + k)
        out += 2.0 * part * now
        if part < 2e-3:
            break
        before, now = now, 2.0 * meaned(now) - before
    return out.astype(np.float64)


def _small(world: Floats, links: Ints, tall: float) -> tuple[Ints, npt.NDArray[np.bool_]]:
    """The piece that each place belongs to, and whether that is a small one."""
    label = components(len(world), links)
    count = int(label.max(initial=-1)) + 1
    lows, highs = np.full((count, 3), np.inf), np.full((count, 3), -np.inf)
    np.minimum.at(lows, label, world)
    np.maximum.at(highs, label, world)
    return label, (np.linalg.norm(highs - lows, axis=1) < 0.05 * tall)[label]


def _as_one(values: Floats, label: Ints, small: npt.NDArray[np.bool_]) -> Floats:
    """All places of a small piece the same."""
    if not small.any():
        return values
    mean = np.zeros((int(label.max()) + 1, values.shape[1]))
    np.add.at(mean, label, values)
    return np.where(small[:, None], (mean / np.maximum(np.bincount(label), 1)[:, None])[label], values)


def _of_one_bone(weights: Floats, label: Ints) -> Floats:
    """Each piece with the one bone that has most of it."""
    sums = np.zeros((int(label.max(initial=-1)) + 1, weights.shape[1]))
    np.add.at(sums, label, weights)
    out = np.zeros_like(weights)
    out[np.arange(len(weights)), sums.argmax(axis=1)[label]] = 1.0
    return out


def _stiffened(work: Work, armature: bpy.types.Object, stiff: Sequence[bpy.types.Object]) -> None:
    """Make things that are tied already stiff."""
    names = [bone.name for bone in cast(bpy.types.Armature, armature.data).bones if bone.use_deform]
    for obj in stiff:
        mesh = work.editable(obj)
        before = _raw_weights(obj, names)
        _reassigned(obj, names, _of_one_bone(before, components(len(mesh.vertices), _ends_of(mesh))))
        work.journal.ways.append(lambda obj=obj, before=before: _reassigned(obj, names, before))
        _unswollen(work, mesh)
        work.touch(obj)


def _stiff_sets(value: object) -> list[list[bpy.types.Object]]:
    """The things that stay stiff: each for itself, or those of a list in the list together."""
    if value is None:
        return []
    out: list[list[bpy.types.Object]] = []
    for entry in cast("Sequence[object]", value) if isinstance(value, (list, tuple)) else [value]:
        found = [obj for obj in things(entry, "stiff") if isinstance(obj.data, bpy.types.Mesh)]
        out += [found] if isinstance(entry, (list, tuple)) else [[obj] for obj in found]
    return out


def _as_one_piece(work: Work, armature: bpy.types.Object, group: Sequence[bpy.types.Object]) -> None:
    """Let stiff things that lie at one place go with the same bone, that of most of them: a cuff, its rim and the sleeve in it."""
    names = [bone.name for bone in cast(bpy.types.Armature, armature.data).bones if bone.use_deform]
    parts: list[tuple[int, Ints, Floats, Floats, Floats]] = []  # whose, which places, the box round them, and what they go with
    tables: list[Floats] = []
    for k, obj in enumerate(group):
        mesh = work.editable(obj)
        places, table = work.world(obj, mesh), _raw_weights(obj, names)
        label = components(len(places), _ends_of(mesh))
        tables.append(table)
        for piece in np.unique(label).tolist():
            mine = np.flatnonzero(label == piece)
            parts.append((k, mine, places[mine].min(axis=0), places[mine].max(axis=0), table[mine].mean(axis=0) * float(np.ptp(places[mine], axis=0).max())))
    low, high = (np.array([part[k] for part in parts]).reshape(-1, 3) for k in (2, 3))
    slack = 0.05 * float((high - low).max(initial=0.0))
    first, second = np.nonzero(((low[:, None] <= high[None] + slack) & (low[None] <= high[:, None] + slack)).all(axis=2))
    place = components(len(parts), np.column_stack([first, second]).astype(np.int64))
    for spot in np.unique(place).tolist():
        near = [parts[k] for k in np.flatnonzero(place == spot).tolist()]
        bone = int(np.sum([part[4] for part in near], axis=0).argmax())
        for k, mine, *_rest in near:
            tables[k][mine] = np.eye(len(names))[bone]
    for obj, table in zip(group, tables, strict=True):
        before = _raw_weights(obj, names)
        _reassigned(obj, names, table)
        work.journal.ways.append(lambda obj=obj, before=before: _reassigned(obj, names, before))
        work.touch(obj)


def _ends_of(mesh: bpy.types.Mesh) -> Ints:
    ends = np.empty(2 * len(mesh.edges), dtype=np.int32)
    mesh.edges.foreach_get("vertices", cast(Any, ends))
    return ends.reshape(-1, 2).astype(np.int64)


def _unswollen(work: Work, mesh: bpy.types.Mesh) -> None:
    """Take away the shapes that a bent joint gives a mesh: those that a driver turns up."""
    shapes = mesh.shape_keys
    if shapes is None or shapes.animation_data is None:
        return
    driven = {entry.data_path for entry in shapes.animation_data.drivers}
    here = np.empty(3 * len(mesh.vertices), dtype=np.float32)
    cast(Any, shapes.reference_key).points.foreach_get("co", here)
    for block in shapes.key_blocks[1:]:
        if block.path_from_id("value") in driven:
            points, there = cast(Any, block.points), np.empty_like(here)
            points.foreach_get("co", there)
            points.foreach_set("co", here)
            work.journal.ways.append(lambda points=points, there=there: points.foreach_set("co", there))


def _tie_one(work: Work, obj: bpy.types.Object, armature: bpy.types.Object, names: Sequence[str], surface: Surface, weights: Floats,
             tall: float, top: int, arms: Sequence[tuple[Ints, Surface]], shifts: Floats, stiff: bool = False,
             carrier: tuple[Surface, _Worn] | None = None) -> _Worn:
    """Tie one thing. ``stiff``: each piece of it goes with one bone. ``carrier``: the thing it lies on, which is tied."""
    mesh = work.editable(obj)
    world = work.world(obj, mesh)
    hits = surface.nearest(world)
    corners, shares = surface.weights(hits)
    mine = np.einsum("nk,nkb->nb", shares, weights[corners])
    links = _ends_of(mesh)
    highest = world[:, 2] >= world[:, 2].max() - 0.1 * float(np.ptp(world[:, 2]))
    borrowed: Callable[[Floats], Floats] | None = None
    if carrier is not None:
        cloth, other = carrier
        corners, shares = cloth.weights(cloth.nearest(world))
        small = _small(world, links, tall)

        def lent(theirs: Floats) -> Floats:
            return _as_one(np.einsum("nk,nkb->nb", shares, theirs[corners]), *small)

        borrowed = lent
        mine = lent(_weights_of(other.obj, names))
        free_ = np.where(small[1], 1.0, 1.0 - (shares * other.close[corners]).sum(axis=1))[:, None]
        off = _as_one((shares * other.off[corners]).sum(axis=1)[:, None], *small)[:, 0]
    elif top >= 0 and float(mine[highest][:, top].mean()) > 0.6:  # hair, a hat: it hangs from the head, however long it is
        mine = np.zeros_like(mine)
        mine[:, top] = 1.0
        free_, off = np.ones((len(world), 1)), np.zeros(len(world))  # it is not tied to a leg
    else:
        # What lies on the skin goes with the skin right under it; what hangs free, with all that is near: with both legs, not one.
        away = hits.distance.copy()
        label = components(len(world), links)
        by_arm = np.full(len(world), -1)
        for k, (own, _skin) in enumerate(arms):  # a sleeve goes with its arm alone, and not with the hip that its cuff hangs by
            share = np.bincount(label, mine[:, own].sum(axis=1)) / np.maximum(np.bincount(label), 1)
            by_arm[share[label] > 0.6] = k
        for k, (_own, skin) in enumerate(arms):
            these = np.flatnonzero(by_arm == k)
            if len(these) and len(skin.triangles):
                nearer = skin.nearest(world[these])
                own_corners, own_shares = skin.weights(nearer)
                mine[these], away[these] = np.einsum("nk,nkb->nb", own_shares, weights[own_corners]), nearer.distance
        loose = np.clip((away / tall - 0.008) / 0.02, 0.0, 1.0)
        loose = (loose * loose * (3.0 - 2.0 * loose))[:, None]
        for k in range(-1, len(arms)):
            free = np.flatnonzero((loose[:, 0] > 0.0) & (by_arm == k))
            if len(free):
                skin = surface if k < 0 else arms[k][1]
                mine[free] += loose[free] * (_around(skin, weights, world[free], away[free], tall) - mine[free])
        _evened(mine, links, np.linalg.norm(world[links[:, 0]] - world[links[:, 1]], axis=1), np.clip((away / tall - 0.002) / 0.004, 0.0, 1.0), 0.02 * tall)
        small = _small(world, links, tall)  # a button, a buckle, a gem: each goes as a whole
        mine = _as_one(mine, *small)
        free_ = np.where(small[1][:, None], 1.0, loose)
        off = _as_one(away[:, None], *small)[:, 0] / tall
    if stiff:
        mine, off, free_ = _of_one_bone(mine, components(len(world), links)), np.zeros(len(world)), np.ones((len(world), 1))
    mine /= np.maximum(mine.sum(axis=1, keepdims=True), 1e-12)
    # What lies on the skin has the skin's own weights, up to eight: with others it bends otherwise, and the skin comes through. What
    # hangs free gets down to four last of all (``_hung``), when it is known what goes with a leg and what with the hips.
    kept = _fewest(mine, free_[:, 0] if carrier is not None or stiff else np.zeros(len(mine)))
    if not np.allclose(shifts, np.eye(3, 4), atol=1e-6):  # made in this pose: how it would be in the one the figure was built in
        mixed = np.einsum("nb,bij->nij", kept, shifts)
        rest = np.linalg.solve(mixed[:, :, :3], (world - mixed[:, :, 3])[:, :, None])[:, :, 0]
        back = np.linalg.inv(np.array(cast(Any, obj.matrix_world), dtype=np.float64))
        mesh.vertices.foreach_set("co", cast(Any, (rest @ back[:3, :3].T + back[:3, 3]).astype(np.float32).ravel()))
    had = {group.name for group in obj.vertex_groups}
    before = _raw_weights(obj, names) if had else None  # a sheet laid over something that was tied has that one's: those go
    used = np.flatnonzero(kept.any(axis=0) | np.array([name in had for name in names]))
    groups = [obj.vertex_groups.get(names[k]) or obj.vertex_groups.new(name=names[k]) for k in used.tolist()]
    _weights.assign(obj, groups, kept[:, used])
    parent, kind, inverse, place = obj.parent, obj.parent_type, obj.matrix_parent_inverse.copy(), obj.matrix_world.copy()
    modifier = attach(obj, armature)

    def undone() -> None:
        obj.modifiers.remove(modifier)
        for group in list(obj.vertex_groups):
            if group.name not in had:
                obj.vertex_groups.remove(group)
        if before is not None:
            _reassigned(obj, [name for name in names if name in had], before[:, [k for k, name in enumerate(names) if name in had]])
        obj.parent, obj.parent_type, obj.matrix_parent_inverse = parent, kind, inverse
        obj.matrix_world = place

    work.journal.ways.append(undone)
    work.touch(obj)
    long = np.linalg.norm(world[links[:, 0]] - world[links[:, 1]], axis=1) / tall
    return _Worn(obj, off, 1.0 - free_[:, 0], long, None if carrier is None else carrier[1].obj, borrowed)


def _fewest(weights: Floats, free: Floats) -> Floats:
    """Eight bones a place at most, and four, as game engines take them, where it hangs ``free`` (1). Each bone fades out before the next
    takes its turn: cut off, the places on both sides of a border would go different ways, and a hem have teeth."""
    kept = weights
    if weights.shape[1] > 4:
        order = -np.sort(-weights, axis=1)
        ninth = order[:, 8] if weights.shape[1] > 8 else np.zeros(len(weights))
        kept = np.maximum(weights - (free * order[:, 4] + (1.0 - free) * ninth)[:, None], 0.0)
        even = kept.sum(axis=1) <= 1e-9
        kept[even] = weights[even]
        np.put_along_axis(kept, np.argsort(-kept, axis=1)[:, 8:], 0.0, axis=1)
    return kept / np.maximum(kept.sum(axis=1, keepdims=True), 1e-12)


def _hung(figure: _Figure, worn: Sequence[_Worn], *, legs_too: bool) -> None:
    """Let what hangs round the legs hang from the hips: a leg takes a skirt with it as far as it swings, and a short step does not lift
    its hem. What is tied to the legs goes over to the hips for as much as they do not swing. Only how far off the skin a place is
    counts, and what lies on another thing goes as that does, so that a cloth and the trim on it stay together. A boot is no
    skirt, however wide. ``worn``: what is under comes before what lies on it. Not ``legs_too``: it only gets its last few bones."""
    names = [bone.name for bone in cast(bpy.types.Armature, figure.obj.data).bones if bone.use_deform]
    legs: list[tuple[Ints, Ints, int, int, float]] = []
    for leg in figure.rig.legs.values() if legs_too else ():
        over = _pose.bones(figure.obj)[leg.thigh].parent
        while over is not None and over.name not in names:
            over = over.parent
        own = _below(figure.obj, leg.thigh, names)
        if over is None or not len(own):
            continue
        rest = figure.rig.rest[over.name].to_quaternion().inverted() @ (figure.rig.rest[leg.calf].to_translation() - figure.rig.rest[leg.thigh].to_translation())
        now = figure.way(over.name).inverted() @ (figure.at(leg.calf) - figure.at(leg.thigh))
        thigh = names.index(leg.thigh) if leg.thigh in names else int(own[0])
        share = float(np.interp(math.degrees(rest.angle(now, 0.0)), *_SWING))
        legs.append((own, _below(figure.obj, leg.calf, names), thigh, names.index(over.name), share))
    changed: set[bpy.types.Object] = set()
    for entry in worn:
        obj, off = entry.obj, entry.off
        if entry.on is not None and entry.lent is not None:
            if entry.on in changed:
                changed.add(obj)
                _reassigned(obj, names, entry.lent(_weights_of(entry.on, names)))
            continue
        weights = _weights_of(obj, names)
        whole, low = np.zeros(len(weights)), np.zeros(len(weights))
        for own, lower, _thigh, _hips, _share in legs:
            whole += weights[:, own].sum(axis=1)
            low += weights[:, lower].sum(axis=1)
        low /= np.maximum(whole, 1e-9)
        loose = np.clip((off - (0.015 + 0.035 * low)) / (0.03 + 0.01 * low), 0.0, 1.0)
        loose = loose * loose * (3.0 - 2.0 * loose)
        free = 1.0 - entry.close
        if not (loose * whole > 1e-6).any():
            if ((weights > 0.0).sum(axis=1)[free > 0.0] > 4).any():
                _reassigned(obj, names, _fewest(weights, free))
                changed.add(obj)
            continue
        # A cloth that is loose for the most part hangs as one: coat tails do not go with a knee they pass close by.
        links = _ends_of(cast(bpy.types.Mesh, obj.data))
        label = components(len(weights), links)
        most = np.clip((np.bincount(label, loose * whole) / np.maximum(np.bincount(label, whole), 1e-9) - 0.2) / 0.2, 0.0, 1.0)[label]
        loose = np.maximum(loose, most)
        for own, _lower, thigh, hips, share in legs:
            others = own[own != thigh]  # what hangs goes with the leg's swing: it does not bend at the knee, nor turn with the thigh's twist
            bends = weights[:, others] * loose[:, None]
            weights[:, others] -= bends
            weights[:, thigh] += bends.sum(axis=1)
            goes = weights[:, own] * (loose * (1.0 - share))[:, None]
            weights[:, own] -= goes
            weights[:, hips] += goes.sum(axis=1)
        # How much of a leg goes with a place changes slowly along the cloth, or it bulges where a knee or a calf comes near it.
        _evened(weights, links, entry.long, loose, _SLOW)
        weights = _fewest(weights, np.maximum(free, np.minimum(2.0 * loose, 1.0)))
        _reassigned(obj, names, weights)
        changed.add(obj)


def _reassigned(obj: bpy.types.Object, names: Sequence[str], weights: Floats) -> None:
    used = np.flatnonzero(weights.any(axis=0) | np.array([name in obj.vertex_groups for name in names]))
    _weights.assign(obj, [obj.vertex_groups.get(names[k]) or obj.vertex_groups.new(name=names[k]) for k in used.tolist()], weights[:, used])


def _swells(armature: bpy.types.Object, body: bpy.types.Object, worn: Sequence[_Worn], trunk: Callable[[bpy.types.Object], Floats]) -> None:
    """Give what lies on the skin the shapes that the body takes at its bent joints: a muscle that swells lifts the sleeve on it, and
    does not come through. What hangs free, by its share, does not take them. On the ``trunk`` they are as smooth as the weights."""
    close = [entry for entry in worn if entry.close.any()]
    keys = cast(bpy.types.Mesh, body.data).shape_keys
    if keys is None or not close:
        return
    data = cast(bpy.types.Armature, armature.data)
    stood, hidden = data.pose_position, [entry for entry in body.modifiers if entry.show_viewport and entry.type != 'ARMATURE']
    try:
        data.pose_position = 'REST'  # as the body is told to stand, and without the hull of its line
        for entry in hidden:
            entry.show_viewport = False
        bpy.context.view_layer.update()
        for entry in close:
            obj, much = entry.obj, entry.close
            _ = follow(obj, body)
            shapes = cast(bpy.types.Mesh, obj.data).shape_keys
            if shapes is None:
                continue
            here, there = (np.empty(3 * len(much), dtype=np.float32) for _ in range(2))
            links, smooth = _ends_of(cast(bpy.types.Mesh, obj.data)), trunk(obj)
            cast(Any, shapes.reference_key).points.foreach_get("co", here)
            for block in shapes.key_blocks[1:]:
                block.points.foreach_get("co", there)
                by = _spread((there - here).reshape(-1, 3).astype(np.float64), links, entry.long, smooth, _SMOOTH)
                block.points.foreach_set("co", here + (by * much[:, None]).astype(np.float32).ravel())
    finally:
        data.pose_position = stood
        for entry in hidden:
            entry.show_viewport = True
        bpy.context.view_layer.update()


# -- Moving it ------------------------------------------------------------------------------------


def _stand(figure: _Figure, stance: _Stance) -> None:
    """Stand as a stance says, whatever the figure's build."""
    rig = figure.rig
    figure.bases = rig.identity()
    figure.turned({})
    shift = rig.left * stance.hips[0] + rig.forward * stance.hips[1] + rig.up * stance.hips[2]
    hips = rig.yaw(stance.hips[5]) @ rig.roll(stance.hips[4]) @ rig.lean(stance.hips[3])
    rotations = {rig.hips: hips @ rig.rest_rotation(rig.hips)}
    turn = hips
    for bones, (lean, roll, yaw) in ((rig.spine, stance.spine), ([*rig.neck, rig.head], stance.head)):
        own = [name for name in bones if name != rig.hips]
        for name in own:
            turn = turn @ rig.yaw(yaw / len(own)) @ rig.roll(roll / len(own)) @ rig.lean(lean / len(own))
            rotations[name] = turn @ rig.rest_rotation(name)
        if bones is rig.spine:
            chest = turn
            for side, (swing, elbow, out) in zip(("l", "r"), stance.arms, strict=True):
                if side in rig.arms:
                    rotations.update(rig.arm(side, swing, elbow, out, chest))
    figure.turned(rotations, {rig.hips: rig.position(rig.hips) + shift * rig.length})
    # The feet where they are wanted, the legs bending to reach them.
    goals: dict[str, Vector] = {}
    feet: dict[str, Quaternion] = {}
    for side, (out, ahead, up, turned, pitch) in (("l", stance.left), ("r", stance.right)):
        leg = rig.legs[side]
        outward = rig.left if side == "l" else -rig.left
        yaw = turned if side == "l" else -turned
        under = leg.hip - rig.up * (leg.hip - leg.ankle).dot(rig.up)
        goals[side] = under + (outward * out + rig.forward * ahead + rig.up * up) * rig.length + rig.yaw(yaw) @ rig.pivot(side, pitch)
        feet.update(rig.foot(side, pitch, yaw, max(-pitch, 0.0) * 0.8 if up < 0.1 else 0.0))
    figure.turned({**rig.legs_to(figure.matrices, goals), **feet})
    for side, shape in zip(("L", "R"), stance.hands, strict=True):
        _hand(figure, side, shape)


def _hand(figure: _Figure, side: str, shape: str) -> None:
    """Bend a hand's fingers to a shape."""
    end = "_" + side.lower()
    palm = figure.skeleton.palm(end)
    fan = HANDS[shape][5]
    for finger, curls, spread in zip(_THUMB, HANDS[shape][:5], (0.0, -1.0, -0.15, 0.7, 1.5), strict=True):
        assert finger in FINGERS
        for joint, curl in enumerate(curls, start=1):
            bone = figure.rig.ch.bone(f"{finger}{end}_{joint}")
            if bone is None:
                continue
            moves = [(figure.skeleton.axis(_pose.bones(figure.obj)[bone], "curl"), curl)]
            if joint == 1 and fan and palm is not None:
                moves.append((palm, spread * fan * (1.0 if side == "L" else -1.0)))
            figure.set(bone, moves)
    figure.turned({})


def _turn(figure: _Figure, turn: object) -> None:
    """Turn parts by anatomical motions from how the figure was built."""
    if not isinstance(turn, Mapping) or not turn:
        raise TypeError(f"turn must be parts and how each turns, such as {{\"forearm_l\": [\"flex\", 40]}}, not {shown(turn)}")
    ch, bones = figure.rig.ch, _pose.bones(figure.obj)
    for part, moves in cast("Mapping[object, object]", turn).items():
        name = str(part)
        slots = [name] if name in SLOTS or name in bones else [f"{name}_l", f"{name}_r"] if f"{name}_l" in SLOTS else []
        if not slots:
            raise ValueError(f"turn: there is no part {name!r}{suggest(name, [*SLOTS, *bones.keys()])}")
        given = moves if isinstance(moves, (list, tuple)) else ()
        pairs = [given] if len(given) == 2 and isinstance(given[0], str) else list(cast("Sequence[object]", given))
        checked: list[tuple[str, float]] = []
        for pair in pairs:
            if not isinstance(pair, (list, tuple)) or len(pair) != 2 or str(pair[0]).lower() not in MOTIONS:
                raise ValueError(f"turn: {name!r} takes [motion, degrees] or several of them; motions: {', '.join(MOTIONS)}; not {shown(moves)}")
            checked.append((str(pair[0]).lower(), number(pair[1], f"turn[{name!r}]", low=-360.0, high=360.0)))
        if not checked:
            raise ValueError(f"turn: {name!r} takes [motion, degrees], such as [\"flex\", 40], not {shown(moves)}")
        for slot in slots:
            chain = [slot] if slot in bones else ch.chain(slot)
            if not chain:
                raise ValueError(f"turn: {figure.obj.name!r} has no {slot}")
            for bone in chain:
                figure.set(bone, [(figure.skeleton.axis(bones[bone], motion), degrees / len(chain)) for motion, degrees in checked])
    figure.turned({})


def _swung(figure: _Figure, bones: Sequence[str], held: str, offset: Vector, goal: Vector) -> None:
    """Swing a chain of bones, each its share, until a place that ``held`` carries lies toward the goal."""
    pivot = figure.at(bones[0])
    for _round in range(8):
        now = figure.matrices[held] @ offset
        way = (now - pivot).rotation_difference(goal - pivot)
        if way.angle < 1e-4:
            break
        figure.turned({name: Quaternion().slerp(way, k / len(bones)) @ figure.way(name) for k, name in enumerate(bones, start=1)})


def _limb(figure: _Figure, limb: tuple[str, str, str], held: str, offset: Vector, goal: Vector, forward: Vector, *, level: bool) -> None:
    """Bend a limb of two bones until a place at its end is at the goal; ``level``: a foot stays as it is turned."""
    upper, lower, end = limb
    kept = figure.way(end)
    for _round in range(8):
        now = figure.matrices[held] @ offset
        if (goal - now).length < 1e-5:
            break
        ankle = figure.at(end)
        first, second = _pose.two_bone_ik(figure.at(upper), figure.at(lower), ankle, ankle + goal - now, forward)
        rotations = {upper: first @ figure.way(upper), lower: second @ first @ figure.way(lower)}
        if level:
            rotations[end] = kept
        figure.turned(rotations)


def _pointed(figure: _Figure, limb: tuple[str, str, str], toward: Callable[[Vector], Vector], *, level: bool) -> None:
    """Turn a limb about the line between its two ends until its middle joint is toward a place."""
    upper, lower, end = limb
    kept = figure.way(end)
    first, middle, last = figure.at(upper), figure.at(lower), figure.at(end)
    axis = last - first
    if axis.length < 1e-9:
        return
    axis.normalize()
    now, wanted = middle - first, toward(middle) - first
    now, wanted = now - axis * now.dot(axis), wanted - axis * wanted.dot(axis)
    if now.length < 1e-6 or wanted.length < 1e-6:
        return
    way = Quaternion(axis, math.copysign(now.angle(wanted), _pose.cross(now, wanted).dot(axis)))
    rotations = {upper: way @ figure.way(upper), lower: way @ figure.way(lower)}
    if level:
        rotations[end] = kept
    figure.turned(rotations)


def _along(figure: _Figure, side: str, hand: str) -> Vector:
    """Which way a hand points now: from its wrist to the root of its middle finger."""
    finger = figure.rig.ch.bone(f"middle_{side}_1")
    if finger is not None:
        return (figure.at(finger) - figure.at(hand)).normalized()
    return figure.way(hand) @ figure.rig.rest_rotation(hand).inverted() @ figure.skeleton.direction(_pose.bones(figure.obj)[hand])


def _faced(figure: _Figure, side: str, hand: str, fingers: Callable[[Vector], Vector] | None, palm: Callable[[Vector], Vector] | None) -> None:
    """Turn a hand about its wrist until its fingers point at a place, and its palm faces another as far as they let it."""
    built, wrist, along = figure.rig.rest_rotation(hand), figure.at(hand), _along(figure, side, hand)
    turn = figure.way(hand) @ built.inverted()
    if fingers is not None and (way := fingers(wrist) - wrist).length > 1e-6:
        turn = along.rotation_difference(way) @ turn
        along = way.normalized()
    normal = figure.skeleton.palm("_" + side)
    if palm is not None and normal is not None:
        faces, wanted = turn @ normal, palm(wrist) - wrist
        faces, wanted = faces - along * faces.dot(along), wanted - along * wanted.dot(along)
        if faces.length > 1e-6 and wanted.length > 1e-6:
            turn = Quaternion(along, math.copysign(faces.angle(wanted), _pose.cross(faces, wanted).dot(along))) @ turn
    figure.turned({hand: turn @ built})


def _spot(value: object, arg: str) -> tuple[Floats, float]:
    """A pixel, and how many pixels nearer to the viewer: [x, y] or [x, y, nearer]."""
    if isinstance(value, (Sequence, np.ndarray)) and not isinstance(value, str) and len(value) == 3:
        entries = cast("Sequence[object]", value)
        return point_arg(entries[:2], arg), number(entries[2], arg, low=-1e5, high=1e5)
    return point_arg(value, arg), 0.0


def _joint_at(work: Work, figure: _Figure, spot: Floats) -> str | None:
    """The hand or the foot whose joint is at a pixel, as an earlier step told it: a wide sleeve or a skirt may lie over it there."""
    names = [*(arm.hand for arm in figure.rig.arms.values()), *(leg.foot for leg in figure.rig.legs.values())]
    if not names:
        return None
    pixels = work.view.project(np.array([(figure.obj.matrix_world @ figure.at(name))[:] for name in names]))[0]
    off = np.nan_to_num(np.linalg.norm(pixels - spot, axis=1), nan=1e9)
    nearest = int(off.argmin())
    return names[nearest] if off[nearest] <= 2.0 else None


def _held_by(work: Work, figure: _Figure, spot: Floats) -> str:
    """The bone that carries the place a pixel shows."""
    obj = work.target(spot[None], edit=False)
    if obj.find_armature() != figure.obj:
        work.alone = None
        raise ValueError(f"at: {obj.name!r}, which shows there, is not part of the figure; give a pixel on its hand, foot, head, hips...")
    place = work.places(spot[None], obj)[0][0]
    names = [bone.name for bone in cast(bpy.types.Armature, figure.obj.data).bones if bone.use_deform]
    weights = _weights_of(obj, names)
    mesh = cast(bpy.types.Mesh, obj.data)
    now = _skinned(work.world(obj, mesh), weights, _shifts(figure.obj, names))
    near = int(np.linalg.norm(now - place, axis=1).argmin())
    if weights[near].any():
        return names[int(weights[near].argmax())]
    return figure.rig.head


def _dragged(work: Work, figure: _Figure, at: Floats, to: object, nearer: float, toward: object, fingers: object, palm: object) -> str:
    """Take hold of the figure at a pixel and pull that place to another."""
    here = figure.obj.matrix_world
    back = here.inverted()
    held = _joint_at(work, figure, at)
    if held is None:
        place = work.places(at[None], None)[0][0]
        if not np.isfinite(place).all():
            raise ValueError(f"at: the figure is not at [{at[0]:g}, {at[1]:g}]")
        held = _held_by(work, figure, at)
    else:
        place = np.array((here @ figure.at(held))[:], dtype=np.float64)
    start = back @ Vector(place.tolist())
    offset = figure.matrices[held].inverted() @ start
    depth = float(work.view.project(place[None])[1][0])
    pixel = work.view.pixel_size(depth)
    goal_at = point_arg(at if to is None else to, "to")
    goal = back @ Vector(work.on_plane(goal_at[None], depth - pixel * nearer)[0].tolist())
    work.marks.append(np.stack([at, goal_at]))
    rig, slot = figure.rig, figure.slot_of(held)
    side = next((s for s in ("l", "r") if slot.endswith("_" + s) or f"_{s}_" in slot), "")
    kind = slot.split("_")[0]
    feet = {s: figure.at(leg.foot) for s, leg in rig.legs.items()}
    limb: tuple[str, str, str] | None = None
    level = False

    def aimed(value: object, arg: str) -> Callable[[Vector], Vector]:
        """Where a pixel is that something at a place is to look to: as far off as that place."""
        aim, ahead = _spot(value, arg)

        def of(middle: Vector) -> Vector:
            far = float(work.view.project(np.array([(here @ middle)[:]]))[1][0])
            return back @ Vector(work.on_plane(aim[None], far - work.view.pixel_size(far) * ahead)[0].tolist())

        return of

    points = None if fingers is None else aimed(fingers, "fingers")
    faces = None if palm is None else aimed(palm, "palm")
    bends = None if toward is None else aimed(toward, "toward")
    if (points or faces) and kind not in {"hand", *FINGERS}:
        raise ValueError(f"{'fingers' if points else 'palm'}: 'at' is on the {kind}, not on a hand")
    if kind == "hips":
        kept = {leg.foot: figure.way(leg.foot) for leg in rig.legs.values()}
        figure.turned({rig.hips: figure.way(rig.hips)}, {rig.hips: figure.at(rig.hips) + goal - start})
        figure.turned({**rig.legs_to(figure.matrices, feet), **kept})
    elif kind in {"foot", "toe"}:
        leg, level = rig.legs[side], True
        limb = leg.thigh, leg.calf, leg.foot
        _limb(figure, limb, leg.foot, figure.matrices[leg.foot].inverted() @ start, goal, rig.forward, level=True)
    elif kind in {"hand", *FINGERS}:
        arm = rig.arms[side]
        limb = arm.upper, arm.fore, arm.hand
        grip = figure.matrices[arm.hand].inverted() @ start
        level = points is not None or faces is not None
        for _round in range(4 if level else 1):  # as the arm goes, what the hand looks to is seen from elsewhere
            if level:
                _faced(figure, side, arm.hand, points, faces)
            _limb(figure, limb, arm.hand, grip, goal, -rig.forward - rig.up, level=level)
            if level and bends is not None:
                _pointed(figure, limb, bends, level=True)
    elif kind in {"upperarm", "forearm", "clavicle"}:
        _swung(figure, [rig.arms[side].upper], held, offset, goal)
    elif kind in {"thigh", "calf"}:
        _swung(figure, [rig.legs[side].thigh], held, offset, goal)
    elif kind in {"head", "neck"}:
        _swung(figure, [*rig.neck, rig.head], held, offset, goal)
    else:
        _swung(figure, [name for name in rig.spine if name != rig.hips], held, offset, goal)
    if bends is not None:
        if limb is None:
            raise ValueError("toward: where the elbow or the knee points is for a hand or a foot; 'at' is on neither")
        _pointed(figure, limb, bends, level=level)
    if limb is not None and (points or faces):
        wrist = figure.at(limb[2])
        bent = math.degrees((wrist - figure.at(limb[1])).angle(_along(figure, side, limb[2]), 0.0))
        if bent > _WRIST:
            work.note(f"the wrist bends {bent:.0f} degrees, and one goes about {_WRIST:.0f}: point the elbow elsewhere with 'toward', or the fingers more along the arm")
    short = (figure.matrices[held] @ offset - goal).length if limb is not None or kind == "hips" else 0.0
    if short > 0.03 * rig.length:
        work.note(f"the {kind} reaches {(here.to_3x3() @ Vector((short, 0.0, 0.0))).length / pixel:.0f} pixels short: move the body too, or 'nearer'")
    return slot


def _joined(surfaces: Sequence[Surface]) -> Surface:
    first = np.cumsum([0, *(len(surface.positions) for surface in surfaces)])
    return Surface(np.concatenate([surface.positions for surface in surfaces]),
                   np.concatenate([surface.triangles + start for surface, start in zip(surfaces, first, strict=False)]))


def _hand_of(work: Work, figure: _Figure, side: str) -> Hand:
    """A hand of a figure as it was built, with the skin and the glove on it, in the armature's space."""
    bones, ch = _pose.bones(figure.obj), figure.rig.ch
    slots = {"hand": figure.rig.arms[side].hand}
    slots |= {f"{finger}_{joint}": bone for finger in ("thumb", *_LONG) for joint in (1, 2, 3)
              if (bone := ch.bone(f"{finger}_{side}_{joint}")) is not None and bone in bones}
    palm = figure.skeleton.palm("_" + side)
    if palm is None:
        raise ValueError("holds: this figure's hand has no finger bones")
    back = np.array(figure.obj.matrix_world.inverted(), dtype=np.float64)
    names = [bone.name for bone in cast(bpy.types.Armature, figure.obj.data).bones if bone.use_deform]
    skin: dict[str, list[Floats]] = {slot: [] for slot in slots}
    for obj in visible():
        if obj.type != 'MESH' or obj.find_armature() != figure.obj:
            continue
        weights = _weights_of(obj, names)
        most = np.where(weights.max(axis=1) > 0.4, weights.argmax(axis=1), -1)
        places = None
        for slot, bone in slots.items():
            own = most == names.index(bone) if bone in names else np.zeros(len(most), dtype=np.bool_)
            if own.any():
                if places is None:
                    places = work.world(obj, cast(bpy.types.Mesh, obj.data)) @ back[:3, :3].T + back[:3, 3]
                skin[slot].append(places[own])
    return Hand({slot: bones[bone].head_local for slot, bone in slots.items()},
                {finger: bones[slots[f"{finger}_3"]].tail_local for finger in ("thumb", *_LONG) if f"{finger}_3" in slots}, palm,
                lambda slot: figure.skeleton.axis(bones[slots[slot]], "curl"), {slot: np.concatenate(own) for slot, own in skin.items() if own})


def _spot_on(work: Work, thing: Surface, pixel: Floats) -> Floats | None:
    """Where a thing is behind a pixel, whatever is before it."""
    ring = np.array([[0.0, 0.0], *([r * math.cos(a), r * math.sin(a)] for r in (3.0, 6.0) for a in np.linspace(0.0, 2.0 * math.pi, 8, endpoint=False))])
    depth = float(np.nanmedian(work.view.project(thing.positions)[1]))
    near, far = work.on_plane(pixel + ring, 0.5 * depth), work.on_plane(pixel + ring, depth)
    ways = (far - near) / np.linalg.norm(far - near, axis=1, keepdims=True)
    start = near - ways * 0.45 * depth
    hit, away = thing.cast(start, ways)
    met = np.flatnonzero(hit >= 0)
    return None if not len(met) else start[met[0]] + ways[met[0]] * away[met[0]]


def _bends_of(figure: _Figure, limb: tuple[str, str, str], along: Vector) -> tuple[float, float]:
    """How far a wrist bends, and how far the hand is turned about its own length, in degrees, from how the arm was built."""
    _upper, lower, end = limb
    built = figure.rig.rest_rotation(lower).inverted() @ figure.rig.rest_rotation(end)
    now = built.inverted() @ (figure.way(lower).inverted() @ figure.way(end))
    axis = figure.rig.rest_rotation(end).inverted() @ along
    share = Vector((now.x, now.y, now.z)).dot(axis)
    twist = Quaternion((now.w, *(axis * share))) if abs(now.w) + abs(share) > 1e-9 else Quaternion()
    twist.normalize()
    swing = now @ twist.inverted()
    return tuple(math.degrees(min(q.angle, 2.0 * math.pi - q.angle)) for q in (swing, twist))  # pyright: ignore[reportReturnType]


def _gripped(work: Work, figure: _Figure, side: str, holds: object, to: Floats | None, toward: object) -> list[str]:
    """Bring a hand to a thing, its palm against it, and close its fingers round it: those that touch."""
    here, back = figure.obj.matrix_world, figure.obj.matrix_world.inverted()
    meshes = [(obj, obj.data) for obj in things(holds, "holds") if isinstance(obj.data, bpy.types.Mesh) and len(obj.data.polygons)]
    if not meshes:
        raise ValueError("holds: name the mesh that the hand takes hold of")
    world = _joined([Surface.of(mesh, posed(work, obj, mesh)[0]) for obj, mesh in meshes])
    arm = figure.rig.arms[side]
    limb = arm.upper, arm.fore, arm.hand
    hand = _hand_of(work, figure, side)
    built = figure.rig.rest_rotation(arm.hand)
    if to is None:
        middle = figure.matrices[arm.hand] @ figure.rig.rest[arm.hand].inverted() @ Vector((hand.root + hand.palm * 0.2 * hand.length).tolist())
        place = world.nearest(np.array([(here @ middle)[:]])).location[0]
    else:
        found = _spot_on(work, world, to)
        if found is None:
            raise ValueError(f"to: {meshes[0][0].name!r} is not at [{to[0]:g}, {to[1]:g}]; give a pixel on it, where the hand is to hold it")
        place = found
        work.marks.append(np.stack([to, to]))
    matrix = np.array(back, dtype=np.float64)
    thing = Surface(world.positions @ matrix[:3, :3].T + matrix[:3, 3], world.triangles)
    held = Held.at(thing, matrix[:3, :3] @ place + matrix[:3, 3], 0.36 * hand.length)
    spot, across = hand.onto(held.radius)
    rod = Vector(across.tolist())
    offset = Vector((spot - hand.wrist).tolist())
    axis = figure.way(arm.hand) @ built.inverted() @ rod if held.axis is None else Vector(held.axis.tolist())
    middle, along = Vector(held.middle.tolist()), Vector(hand.along.tolist())
    aim: Callable[[Vector], Vector] | None = None
    if toward is not None:
        at, ahead = _spot(toward, "toward")

        def there(elbow: Vector) -> Vector:
            far = float(work.view.project(np.array([(here @ elbow)[:]]))[1][0])
            return back @ Vector(work.on_plane(at[None], far - work.view.pixel_size(far) * ahead)[0].tolist())

        aim = there

    before = dict(figure.bases)

    def tried(sign: float, roll: float, sunk: float = 0.0) -> float:
        """Hold it so, turned about its length by some degrees; how hard that is on the arm."""
        figure.bases = dict(before)
        figure.turned({})
        turn = Quaternion(axis, math.radians(roll)) @ rod.rotation_difference(axis * sign)
        wrist = middle - turn @ (offset + Vector(hand.palm.tolist()) * sunk)
        figure.turned({arm.hand: turn @ built})
        _limb(figure, limb, arm.hand, Vector(), wrist, -figure.rig.forward - figure.rig.up, level=True)
        if aim is not None:
            _pointed(figure, limb, aim, level=True)
        swing, twist = _bends_of(figure, limb, along)
        return (swing / 40.0) ** 2 + (twist / 75.0) ** 2 + ((figure.at(arm.hand) - wrist).length / (0.1 * hand.length)) ** 2

    _cost, sign, roll = min((tried(sign, roll), sign, roll) for sign in (1.0, -1.0) for roll in range(0, 360, 30))
    for step in (12.0, 5.0):
        _cost, roll = min((tried(sign, roll + k * step), roll + k * step) for k in (-2, -1, 0, 1, 2))
    # Against the palm: neither in it nor off it.
    sunk = 0.0
    for _round in range(4):
        _ = tried(sign, roll, sunk)
        deep = hand.sunk(seen(thing, figure.matrices[arm.hand] @ figure.rig.rest[arm.hand].inverted()))
        if abs(deep) < 0.002 * hand.length:
            break
        sunk += min(max(deep, -0.1 * hand.length), 0.1 * hand.length)
    moves, touching = hand.closed(seen(thing, figure.matrices[arm.hand] @ figure.rig.rest[arm.hand].inverted()), held.radius)
    for name, turns in moves.items():
        finger, joint = name.split("_")
        bone = figure.rig.ch.bone(f"{finger}_{side}_{joint}")
        if bone is not None:
            figure.set(bone, [(Vector(about.tolist()), degrees) for about, degrees in turns])
    figure.turned({})
    swing, _twist = _bends_of(figure, limb, along)
    if swing > _WRIST:
        work.note(f"the wrist bends {swing:.0f} degrees to hold it, and one goes about {_WRIST:.0f}: hold it elsewhere, or point the elbow with 'toward'")
    goal = middle - figure.way(arm.hand) @ built.inverted() @ (offset + Vector(hand.palm.tolist()) * sunk)
    if (figure.at(arm.hand) - goal).length > 0.05 * hand.length:
        work.note("the arm is too short to reach that: turn or move the body, or bring the thing nearer")
    elif len(touching) < 3:
        work.note(f"only {', '.join(touching) or 'the palm'} touches it: it may be too thick or too thin for this hand")
    return touching


def pose(work: Work, *, at: object = None, to: object = None, nearer: float = 0.0, toward: object = None, fingers: object = None, palm: object = None,
         holds: object = None, turn: object = None, hands: object = None, stance: str | None = None, wear: object = None, stiff: object = None, rest: bool = False, on: str | None = None) -> dict[str, Any]:
    """Pose a figure that has a skeleton: stand it so, pull a hand, a foot, the head or the hips to a pixel, turn parts, bend fingers."""
    if all(entry is None for entry in (at, turn, hands, stance, wear, stiff)) and not rest:
        raise ValueError("pose takes a 'stance', 'at' and 'to' to pull a part, 'turn', 'hands', 'wear' to tie what it wears, or 'rest'")
    aims = to is not None or toward is not None or fingers is not None or palm is not None
    if at is None and aims:
        raise ValueError("at: give the pixel on the figure to take hold of")
    if holds is not None and (at is None or fingers is not None or palm is not None or nearer):
        raise ValueError("holds: give 'at', the hand, and 'to', where on the thing it takes hold; the hand turns by itself, without 'fingers', 'palm' and 'nearer'")
    if at is not None and not aims and not nearer and holds is None:
        raise ValueError("to: give the pixel that the place at 'at' goes to")
    spot = None if at is None else point_arg(at, "at")
    pull = number(nearer, "nearer", low=-1e5, high=1e5)
    if to is not None and holds is None:
        goal, more = _spot(to, "to")
        to, pull = goal.tolist(), pull + more
    stands = None
    if stance is not None:
        stands = STANCES.get(str(stance).upper())
        if stands is None:
            raise ValueError(f"stance must be one of {', '.join(STANCES)}, not {shown(stance)}{suggest(str(stance).upper(), STANCES)}")
    shapes: dict[str, str] = {}
    if hands is not None:
        given = cast("Mapping[object, object]", hands) if isinstance(hands, Mapping) else {"L": hands, "R": hands}
        for side, shape in given.items():
            if str(side).upper() not in {"L", "R"} or str(shape).upper() not in HANDS:
                raise ValueError(f"hands must be one of {', '.join(HANDS)}, or such as {{\"L\": \"FIST\", \"R\": \"OPEN\"}}, not {shown(hands)}")
            shapes[str(side).upper()] = str(shape).upper()
    armature = _figure(work, on, spot)
    work.alone = None
    _freed(work, armature)
    sets = _stiff_sets(stiff)
    hard = [obj for group in sets for obj in group]
    _stiffened(work, armature, [obj for obj in hard if obj.find_armature() == armature])
    tied = _tie(work, armature, [] if wear is None and holds is not None else wear, hard)  # what a hand holds is not worn
    for group in sets:
        if len(group) > 1:
            _as_one_piece(work, armature, group)
    if tied or hard:
        work.moved()
    figure = _Figure(armature)
    built = all(np.allclose(np.array(base), np.eye(4), atol=0.02) for base in figure.bases.values())  # but for what solving it leaves
    told: dict[str, Any] = {"figure": armature.name}
    if rest:
        figure.bases = figure.rig.identity()
        figure.turned({})
    if stands is not None:
        _stand(figure, stands)
    if turn is not None:
        _turn(figure, turn)
    for side, shape in shapes.items():
        _hand(figure, side, shape)
    if spot is not None:
        if rest or stands is not None or turn is not None:
            _put(armature, figure)
            work.moved()
        if holds is None:
            told["part"] = _dragged(work, figure, spot, to, pull, toward, fingers, palm)
        else:
            told["part"] = slot = figure.slot_of(_joint_at(work, figure, spot) or _held_by(work, figure, spot))
            side = next((s for s in ("l", "r") if slot.endswith("_" + s) or f"_{s}_" in slot), "")
            if slot.split("_")[0] not in {"hand", "forearm", *FINGERS} or side not in figure.rig.arms:
                raise ValueError(f"holds: 'at' is on the {slot.split('_')[0]}, not on a hand")
            told["touching"] = _gripped(work, figure, side, holds, None if to is None else point_arg(to, "to"), toward)
    if tied:
        _hung(figure, tied, legs_too=built)
    _put(armature, figure)
    for obj in visible():
        if obj.type == 'MESH' and (obj.find_armature() == armature or _hangs_on(obj, armature)):
            work.touch(obj)
    AFTER["POSE"](work, armature)
    if tied:
        told["tied"] = [entry.obj.name for entry in tied]
    rig = figure.rig
    marks = {"head": rig.head, **{f"{part}_{side}": name for side, arm in rig.arms.items() for part, name in
                                  (("shoulder", arm.upper), ("elbow", arm.fore), ("hand", arm.hand))},
             **{f"{part}_{side}": name for side, leg in rig.legs.items() for part, name in
                (("hip", leg.thigh), ("knee", leg.calf), ("foot", leg.foot))}}
    places = np.array([(armature.matrix_world @ at)[:] for at in (*(figure.at(name) for name in marks.values()), *_waist(figure))])
    pixels, away = work.view.project(places)
    pixels = np.nan_to_num(pixels, nan=-1.0)
    told["joints"] = {part: [round(float(x)), round(float(y))] for part, (x, y) in zip(marks, pixels, strict=False)}
    told["stands"] = _stood({part: _Seen(*seen) for part, *seen in zip((*marks, "waist_l", "waist_r"), places, pixels, away, strict=True)}, work.view.pixel_size)
    return told


class _Seen(NamedTuple):
    """A joint: where it is, where the picture shows it and how far from the eye."""

    place: Floats
    pixel: Floats
    away: float


#: The waist, where a belt sits: how far up it is from the hips to the neck, and how far from there a bone still turns it.
_WAIST = 0.4
_WAIST_REACH = 0.12
#: A line across the figure that runs more steeply than this towards the eye is seen from its end: its slope in the picture says nothing.
_ENDWAYS = 0.85
#: One knee straighter than the other by this many degrees: that leg carries the figure.
_CARRIES = 15.0


def _waist(figure: _Figure) -> tuple[Vector, Vector]:
    """The left and the right end of a belt round the waist, which tips as the bones beside it do and not as the hips."""
    rig = figure.rig
    chain = [rig.hips, *rig.spine, (rig.neck or [rig.head])[0]]
    levels = np.array([rig.rest[bone].to_translation().dot(rig.up) for bone in chain])
    tall = max(float(levels[-1] - levels[0]), 1e-9)
    level = float(levels[0]) + _WAIST * tall
    shares = np.exp(-(((levels[1:] + levels[:-1]) / 2 - level) / (_WAIST_REACH * tall)) ** 2)
    across = Vector((0.0, 0.0, 0.0))
    for bone, share in zip(chain, shares, strict=False):
        across += figure.way(bone) @ (rig.rest[bone].to_quaternion().inverted() @ rig.left) * float(share)
    heads = np.array([figure.at(bone)[:] for bone in chain])
    middle = Vector([float(np.interp(level, levels, heads[:, axis])) for axis in range(3)])
    half = across.normalized() * (_WAIST_REACH * tall)
    return middle + half, middle - half


def _stood(seen: Mapping[str, _Seen], pixel_size: Callable[[float], float]) -> dict[str, Any]:
    """How a figure stands as the picture shows it: the slopes of its hips, its waist and its shoulders, how long its arms look, how its legs lean,
    its knees, and what carries it."""
    told: dict[str, Any] = {}
    for name, part in (("hips", "hip"), ("waist", "waist"), ("shoulders", "shoulder")):
        ends = [seen[f"{part}_{side}"] for side in ("l", "r") if f"{part}_{side}" in seen]
        if len(ends) == 2 and abs(ends[0].away - ends[1].away) < _ENDWAYS * float(np.linalg.norm(ends[0].place - ends[1].place)):
            here, there = sorted((end.pixel for end in ends), key=lambda at: float(at[0]))
            told[name] = round(math.degrees(math.atan2(float(here[1] - there[1]), float(there[0] - here[0]))))
    looks: dict[str, list[float]] = {}
    for side in ("l", "r"):
        if f"elbow_{side}" in seen:
            arm = [seen[f"{part}_{side}"] for part in ("shoulder", "elbow", "hand")]
            long = max(float(np.linalg.norm(arm[1].place - arm[0].place)), 1e-9)
            lengths = [float(np.linalg.norm(end.pixel - start.pixel)) * pixel_size(max((start.away + end.away) / 2, 1e-3)) for start, end in itertools.pairwise(arm)]
            looks[side] = [round(length / long, 2) for length in lengths]
    if looks:
        told["arms"] = looks
    bends: dict[str, float] = {}
    leans: dict[str, list[int]] = {}
    for side in ("l", "r"):
        if f"knee_{side}" in seen:
            leg = [seen[f"{part}_{side}"] for part in ("hip", "knee", "foot")]
            hip, knee, foot = (Vector(joint.place.tolist()) for joint in leg)
            bends[side] = math.degrees((hip - knee).angle(foot - knee, math.pi))
            falls = [below.pixel - above.pixel for above, below in itertools.pairwise(leg)]
            leans[side] = [round(math.degrees(math.atan2(float(fall[0]), float(fall[1])))) for fall in falls]
    if leans:
        told["legs"] = leans
    if len(bends) == 2:
        told["knees"] = {side: round(bend) for side, bend in bends.items()}
        if abs(bends["l"] - bends["r"]) >= _CARRIES:
            told["on"] = f"foot_{max(bends, key=lambda side: bends[side])}"
            told["head_past"] = round(float(seen["head"].pixel[0] - seen[told["on"]].pixel[0]))
    return told


def _put(armature: bpy.types.Object, figure: _Figure) -> None:
    for bone in _pose.pose(armature).bones:
        bone.matrix_basis = figure.bases[bone.name]
    armature.update_tag()
    bpy.context.view_layer.update()
