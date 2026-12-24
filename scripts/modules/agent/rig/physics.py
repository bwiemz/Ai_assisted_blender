# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Ragdolls and cloth for game engines: collision bodies fitted to a skinned character, weighed with
de Leva's segment masses (``ragdoll``), the joints between them with their limits
(``joint_limits``), a cloth's max-distance mask (``cloth_mask``), and all of it as JSON in an
engine's axes and units (``export_physics``, which ``agent.export.export_asset(physics=True)``
writes beside the asset; ``export_cloth``, which ``export_asset(cloth=...)`` writes).

Bodies and joints live on the armature object, as JSON in ``armature["agent_ragdoll"]`` and
``armature["agent_ragdoll_joints"]``.
"""

from __future__ import annotations

import heapq
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, cast

import bpy
import numpy as np
import numpy.typing as npt
from mathutils import Vector

from .._numbers import finite, number, shown
from .._outline import OUTLINE_MODIFIER
from .._result import returns
from ..export.engines import EXPORT_SETTINGS, to_engine
from ..mocap.character import (
    CHAIN_SLOTS,
    Characterization,
    axes,
    canonical_frame,
    characterize,
)
from ..mocap.physics import SEGMENT_MASS
from .springbone import _part_weights  # pyright: ignore[reportPrivateUsage]

__all__ = (
    "CLOTH_PRESETS",
    "KINDS",
    "SHAPES",
    "Body",
    "Joint",
    "cloth_mask",
    "export_cloth",
    "export_physics",
    "joint_limits",
    "ragdoll",
)

Array = npt.NDArray[np.float64]

#: A body's shapes.
SHAPES: tuple[str, ...] = ("CAPSULE", "BOX")
#: A joint's kinds.
KINDS: tuple[str, ...] = ("HINGE", "CONE", "LOCKED")
#: The cloths an engine has settings for (stiffness, damping, gravity: the engine's own).
CLOTH_PRESETS: tuple[str, ...] = ("skirt", "coat", "scarf")

_BODIES = "agent_ragdoll"
_JOINTS = "agent_ragdoll_joints"
#: The colour attribute ``cloth_mask`` copies its mask into.
_CLOTH_COLOUR = "ClothMask"
_MAX_NAME = 63  # Attribute names hold 63 bytes.
#: The trunk's thirds (de Leva 1996): lower (the pelvis), middle and upper. They sum to
#: ``SEGMENT_MASS["trunk"]``.
_LOWER_TRUNK, _MIDDLE_TRUNK, _UPPER_TRUNK = 0.1117, 0.1633, 0.1596
#: A body's skin: the vertices its bones weigh at least this, and more than any other body's do
#: (``skin.bind`` spreads the trunk over the pelvis and the spine bones, none of which weighs a
#: vertex 0.5, ``fit_capsules``' threshold).
_LEAST_WEIGHT = 0.25
#: Its core, where its bones weigh at least this share of their most: away from the joints, where
#: the next part's skin blends in. The radius is ``fit_capsules``' percentile of the core's
#: distances from the bone.
_CORE, _RADIUS_PERCENTILE = 0.75, 60.0
#: Each body part's joint with the body above it: kind, swing1, swing2 and twist (degrees).
_LIMITS: Mapping[str, tuple[str, float, float, float]] = {
    "calf": ("HINGE", 150.0, 0.0, 0.0),
    "forearm": ("HINGE", 145.0, 0.0, 0.0),
    "upperarm": ("CONE", 90.0, 70.0, 45.0),
    "thigh": ("CONE", 80.0, 45.0, 30.0),
    "spine": ("CONE", 30.0, 30.0, 20.0),
    "neck": ("CONE", 45.0, 45.0, 30.0),
    "head": ("CONE", 45.0, 45.0, 30.0),
}
_LOCKED = ("LOCKED", 0.0, 0.0, 0.0)
#: The way a hinge bends its bone, along the character's forward axis: the knee back, the elbow
#: forward.
_BENDS: Mapping[str, float] = {"calf": -1.0, "forearm": 1.0}


@dataclass(frozen=True)
class Body:
    """
    A collision body on a bone, in the bone's rest space (Y along the bone, armature units).
    A ``CAPSULE`` is the segment ``length`` long along Y through ``center``, swept by ``radius``;
    a ``BOX`` the capsule's bounds: ``radius`` either side across, ``length / 2 + radius`` along.
    ``mass`` is in kilograms.
    """

    bone: str
    shape: str
    center: tuple[float, float, float]
    radius: float
    length: float
    mass: float


@dataclass(frozen=True)
class Joint:
    """
    The joint between ``bone``'s body and ``parent``'s, with its limits in degrees. A ``HINGE``
    bends one way, from 0 to ``swing1``; a ``CONE`` swings up to ``swing1`` and ``swing2`` about two
    axes across the bone and twists up to ``twist`` either way about it; a ``LOCKED`` one does not
    move.
    """

    bone: str
    parent: str
    kind: str
    swing1: float
    swing2: float
    twist: float


def _armature_data(armature: object) -> bpy.types.Armature:
    if not isinstance(armature, bpy.types.Object) or not isinstance(armature.data, bpy.types.Armature):
        raise TypeError(f"armature must be an armature object, not {shown(armature)}")
    return armature.data


def _part(slot: str | None) -> str | None:
    """A slot's body part: ``calf`` for ``calf_l``, the slot itself for the trunk's."""
    return None if slot is None else slot.partition("_")[0]


def _shares(ch: Characterization) -> dict[str, float]:
    """Each bone's own share of the body's mass: its segment's (``SEGMENT_MASS``). The hips carry the
    lower trunk; the spine chain the middle, but its last bone the upper; the head the neck's; the
    hand the fingers'; the foot the toes'. Clavicles, neck bones, toes and fingers carry none."""
    shares: dict[str, float] = {}

    def add(bone: str | None, share: float) -> None:
        if bone is not None:
            shares[bone] = shares.get(bone, 0.0) + share

    add(ch.bone("hips"), _LOWER_TRUNK)
    spine = ch.chain("spine")
    if len(spine) == 1:
        add(spine[0], _MIDDLE_TRUNK + _UPPER_TRUNK)
    for bone in spine[:-1]:
        add(bone, _MIDDLE_TRUNK / (len(spine) - 1))
    if len(spine) > 1:
        add(spine[-1], _UPPER_TRUNK)
    add(ch.bone("head"), SEGMENT_MASS["head"])
    for side in ("l", "r"):
        for part in ("upperarm", "forearm", "hand", "thigh", "calf", "foot"):
            add(ch.bone(f"{part}_{side}"), SEGMENT_MASS[part])
    return shares


def _default_bones(ch: Characterization) -> list[str]:
    spine = ch.chain("spine")
    named = [ch.bone("hips"), spine[0], spine[-1], ch.bone("head"),
             *(ch.bone(f"{part}_{side}") for side in ("l", "r") for part in ("upperarm", "forearm")),
             *(ch.bone(f"{part}_{side}") for side in ("l", "r") for part in ("thigh", "calf"))]
    return list(dict.fromkeys(name for name in named if name is not None))


def _named_bones(bones: object, armature: bpy.types.Object, data: bpy.types.Armature) -> list[str]:
    if isinstance(bones, str) or not isinstance(bones, (list, tuple)):
        raise TypeError(f"bones must be a list of bone names, not {shown(bones)}")
    names = cast(Sequence[object], bones)
    if not names:
        raise ValueError("bones must name at least one bone")
    for name in names:
        if not isinstance(name, str):
            raise TypeError(f"bones must be a list of bone names, not one holding {shown(name)}")
    named = cast(Sequence[str], names)
    unknown = sorted({name for name in named if name not in data.bones})
    if unknown:
        raise ValueError(f"bones: {armature.name!r} has no bones {', '.join(map(repr, unknown))}")
    twice = sorted({name for name in named if named.count(name) > 1})
    if twice:
        raise ValueError(f"bones: {', '.join(map(repr, twice))} named twice")
    return list(named)


def _nearest(bone: bpy.types.Bone | None, picked: set[str]) -> str | None:
    """The first of ``bone`` and its ancestors that is ``picked``."""
    while bone is not None and bone.name not in picked:
        bone = bone.parent
    return None if bone is None else bone.name


def _masses(data: bpy.types.Armature, ch: Characterization, chosen: Sequence[str]) -> dict[str, float]:
    """Each chosen bone's share of the body's mass: every bone's own share goes to the nearest chosen
    bone at or above it. The shares no chosen bone takes are left out, and the rest scaled to 1."""
    picked = set(chosen)
    got = dict.fromkeys(chosen, 0.0)
    for bone, share in _shares(ch).items():
        owner = _nearest(data.bones.get(bone), picked)
        if owner is not None:
            got[owner] += share
    empty = [name for name in chosen if got[name] <= 0.0]
    if empty:
        raise ValueError(f"bones: {', '.join(map(repr, empty))} would weigh nothing: no body segment (hips, "
                         "spine, head, or a part of an arm or leg) is at or below it short of another chosen bone")
    total = sum(got.values())
    return {name: got[name] / total for name in chosen}


def _chain_owners(ch: Characterization, picked: set[str]) -> dict[str, str]:
    """Each unchosen bone of the spine and neck chains, to the nearest chosen bone of its chain (the
    lower of two as near): the spine bones between the spine and chest bodies split between them."""
    owners: dict[str, str] = {}
    for slot in CHAIN_SLOTS:
        chain = ch.chain(slot)
        chosen = [i for i, bone in enumerate(chain) if bone in picked]
        for j, bone in enumerate(chain):
            if chosen and bone not in picked:
                owners[bone] = chain[min(chosen, key=lambda i: (abs(i - j), i))]
    return owners


def _shape_bones(data: bpy.types.Armature, ch: Characterization, name: str, picked: set[str],
                 owners: Mapping[str, str]) -> tuple[str, ...]:
    """The bones whose skin ``name``'s body is fitted to: it, the unchosen bones of its chain nearest
    it (``_chain_owners``), and the bones in no slot below these short of a body (twist bones)."""
    slots = ch.bones()
    found = [name, *(bone for bone, owner in owners.items() if owner == name)]
    stack = [child for bone in found for child in data.bones[bone].children]
    while stack:
        bone = stack.pop()
        if bone.name in picked or bone.name in slots:
            continue
        found.append(bone.name)
        stack.extend(bone.children)
    return tuple(found)


def _fit_bodies(mesh: bpy.types.Object, armature: bpy.types.Object,
                parts: Sequence[tuple[str, Sequence[str]]]) -> list[tuple[str, float, float, float]]:
    """
    Each part ``(bone, bones)``'s capsule as ``(bone, radius, start, end)``: a segment along the
    bone's axis from ``start`` to ``end`` (bone-space y). The parts share the skin out
    (``_LEAST_WEIGHT``); the radius is the 60th percentile of its core's distances from the bone
    (``_CORE``), and the capsule spans the skin lengthwise, as ``fit_capsules``' do.
    """
    data = cast(bpy.types.Armature, armature.data)
    world, weights = _part_weights(mesh, parts)
    most = weights.max(axis=1)
    fitted: list[tuple[str, float, float, float]] = []
    for k, (name, _) in enumerate(parts):
        skin = (weights[:, k] >= _LEAST_WEIGHT) & (weights[:, k] >= most)
        if int(skin.sum()) < 4:
            raise ValueError(f"bones: {name!r}'s body has under 4 vertices of skin (vertices its bones weigh "
                             f"{_LEAST_WEIGHT} or more, and more than any other body's do)")
        frame = np.array(armature.matrix_world @ data.bones[name].matrix_local)
        points = (world[skin] - frame[:3, 3]) @ np.linalg.inv(frame[:3, :3]).T
        weight = weights[skin, k]
        core = points[weight >= _CORE * float(weight.max())]
        radius = float(np.percentile(np.hypot(core[:, 0], core[:, 2]), _RADIUS_PERCENTILE))
        if radius <= 1e-6:
            raise ValueError(f"bones: {name!r}'s skin lies on its axis")
        y0, y1 = float(points[:, 1].min()), float(points[:, 1].max())
        start, end = (y0 + radius, y1 - radius) if y1 - y0 > 2.0 * radius else ((y0 + y1) / 2.0,) * 2
        fitted.append((name, radius, start, end))
    return fitted


def ragdoll(
    armature: bpy.types.Object,
    mesh: bpy.types.Object,
    *,
    bones: Sequence[str] | None = None,
    shape: str = "CAPSULE",
    total_mass: float = 70.0,
) -> list[Body]:
    """
    Fit a ragdoll's collision bodies to the skinned ``mesh`` at rest, weigh them, and store them
    on ``armature`` (replacing its ragdoll, and dropping the joints stored for the old one).

    Each body is a capsule on its bone (``BOX``: the capsule's bounds), fitted to its skin: the
    vertices its bones weigh at least 0.25 and more than any other body's bones do. Its bones are
    its own, the twist and other unslotted bones below it, and the spine bones between it and the
    next body up or down the chain that are nearer it. The radius is the 60th percentile of the
    distances from the bone of the skin's core, where its bones weigh at least three quarters of
    their most (away from the joints, where the next part's skin blends in); it spans the skin
    lengthwise, as ``springbone.fit_capsules``' capsules do. Unlike those, it is not moved off the
    bone onto the skin's median: the blended skin at a joint drags the median toward the next
    part (agent.rig.build_rig puts its bones on the limbs' axes, where engines centre bodies). The masses are de
    Leva's segment shares (``mocap.physics.SEGMENT_MASS``, the trunk split into its lower, middle
    and upper thirds), each going to the nearest body at or above its segment's bone, scaled to
    ``total_mass``: by default the hand rides the forearm, the foot the calf, the neck the head.

    :param bones: Default: the pelvis, the first and last bones of the spine chain, the head, and
        each side's upper arm, forearm, thigh and calf (``mocap.characterize``'s slots), 12 bodies.
    :param shape: ``CAPSULE`` or ``BOX``.
    :param total_mass: The character's mass in kilograms.
    :raises TypeError: If ``armature`` is not an armature object, ``mesh`` not a mesh object, or
        ``bones`` not a list of names.
    :raises ValueError: For an unknown or repeated bone, a bone that would weigh nothing (no
        body segment at or below it), a bone weighing fewer than 4 vertices, a bad shape or
        mass, or a rig ``mocap.characterize`` cannot read.
    """
    data = _armature_data(armature)
    if not isinstance(mesh, bpy.types.Object) or not isinstance(mesh.data, bpy.types.Mesh):  # pyright: ignore[reportUnnecessaryIsInstance] (MCP callers send any JSON type)
        raise TypeError(f"mesh must be a mesh object, not {shown(mesh)}")
    if not isinstance(shape, str) or shape.upper() not in SHAPES:  # pyright: ignore[reportUnnecessaryIsInstance] (MCP callers send any JSON type)
        raise ValueError(f"shape must be one of {', '.join(SHAPES)}, not {shown(shape)}")
    kind = shape.upper()
    mass = number(total_mass, "total_mass", low=0.0, above=True)
    ch = characterize(armature)
    chosen = _default_bones(ch) if bones is None else _named_bones(bones, armature, data)
    shares = _masses(data, ch, chosen)
    picked = set(chosen)
    owners = _chain_owners(ch, picked)
    parts = [(name, _shape_bones(data, ch, name, picked, owners)) for name in chosen]
    bodies = [Body(name, kind, (0.0, (start + end) / 2.0, 0.0), radius, end - start, shares[name] * mass)
              for name, radius, start, end in _fit_bodies(mesh, armature, parts)]
    armature[_BODIES] = json.dumps([asdict(body) for body in bodies])
    if _JOINTS in armature:
        del armature[_JOINTS]
    return bodies


def _body_bones(bodies: object, armature: bpy.types.Object, data: bpy.types.Armature) -> list[str]:
    if isinstance(bodies, str) or not isinstance(bodies, (list, tuple)):
        raise TypeError(f"bodies must be a list of Body, not {shown(bodies)}")
    items = cast(Sequence[object], bodies)
    if not items:
        raise ValueError("bodies must hold at least one body")
    for item in items:
        if not isinstance(item, Body):
            raise TypeError(f"bodies must be a list of Body, not one holding {shown(item)}")
    names = [cast(Body, item).bone for item in items]
    unknown = sorted({name for name in names if name not in data.bones})
    if unknown:
        raise ValueError(f"bodies: {armature.name!r} has no bones {', '.join(map(repr, unknown))}")
    twice = sorted({name for name in names if names.count(name) > 1})
    if twice:
        raise ValueError(f"bodies: {', '.join(map(repr, twice))} have two bodies")
    return names


def _joints(armature: bpy.types.Object, bodies: object) -> list[Joint]:
    data = _armature_data(armature)
    names = _body_bones(bodies, armature, data)
    slots = characterize(armature).bones()
    picked = set(names)
    joints: list[Joint] = []
    for name in names:
        parent = _nearest(data.bones[name].parent, picked)
        if parent is not None:
            kind, swing1, swing2, twist = _LIMITS.get(_part(slots.get(name)) or "", _LOCKED)
            joints.append(Joint(name, parent, kind, swing1, swing2, twist))
    return joints


def joint_limits(armature: bpy.types.Object, bodies: Sequence[Body]) -> list[Joint]:
    """
    The joints between ``bodies`` (each body hangs from the nearest body above its bone; a body
    with none above it has no joint), with their limits by body part, and store them on
    ``armature`` for ``export_asset(physics=True)``.

    ======== ======= ==========================
    Joint    Kind    swing1 / swing2 / twist (°)
    ======== ======= ==========================
    Knee     HINGE   0..150
    Elbow    HINGE   0..145
    Shoulder CONE    90 / 70 / 45
    Hip      CONE    80 / 45 / 30
    Spine    CONE    30 / 30 / 20
    Neck     CONE    45 / 45 / 30
    ======== ======= ==========================

    The neck's limits hold for a head or neck body; a body of any other part (a hand, a foot)
    is LOCKED.

    :raises TypeError: If ``armature`` is not an armature object or ``bodies`` not a list of Body.
    :raises ValueError: For no bodies, bodies of unknown bones or two on one bone, or a rig
        ``mocap.characterize`` cannot read.
    """
    joints = _joints(armature, bodies)
    armature[_JOINTS] = json.dumps([asdict(joint) for joint in joints])
    return joints


def _stored(armature: bpy.types.Object) -> tuple[list[Body], list[Joint]] | None:  # pyright: ignore[reportUnusedFunction] (export_asset reads it through the module it imports when used)
    """The ragdoll stored on ``armature`` (its joints: the stored ones, else ``joint_limits``'
    defaults), or None without one. For ``export_asset``."""
    text = armature.get(_BODIES)
    if not isinstance(text, str):
        return None
    bodies = [Body(b["bone"], b["shape"], tuple(b["center"]), b["radius"], b["length"], b["mass"])
              for b in json.loads(text)]
    joined = armature.get(_JOINTS)
    joints = [Joint(**j) for j in json.loads(joined)] if isinstance(joined, str) else _joints(armature, bodies)
    return bodies, joints


def _unit(vector: Vector) -> Vector:
    return vector / vector.length if vector.length > 1e-9 else Vector((0.0, 0.0, 0.0))


def _across(twist: Vector, toward: Vector, fallback: Vector) -> Vector:
    """``toward``'s part across ``twist``, as a unit vector (``fallback``'s when ``toward`` is
    nearly along it)."""
    for way in (toward, fallback):
        across = way - twist * way.dot(twist)
        if across.length > 0.3:
            return across.normalized()
    return _unit(twist.orthogonal())


def _check_body(body: Body) -> None:
    where = f"body of {body.bone!r}"
    if body.shape not in SHAPES:
        raise ValueError(f"{where}: shape must be one of {', '.join(SHAPES)}, not {shown(body.shape)}")
    if len(body.center) != 3 or not all(finite(x) for x in body.center):
        raise ValueError(f"{where}: center must be 3 finite numbers, not {shown(body.center)}")
    _ = number(body.radius, f"{where}: radius", low=0.0, above=True)
    _ = number(body.length, f"{where}: length", low=0.0)
    _ = number(body.mass, f"{where}: mass", low=0.0, above=True)


def _check_joints(joints: object, picked: set[str]) -> list[Joint]:
    if isinstance(joints, str) or not isinstance(joints, (list, tuple)):
        raise TypeError(f"joints must be a list of Joint, not {shown(joints)}")
    checked: list[Joint] = []
    for item in cast(Sequence[object], joints):
        if not isinstance(item, Joint):
            raise TypeError(f"joints must be a list of Joint, not one holding {shown(item)}")
        where = f"joint of {item.bone!r}"
        for name in (item.bone, item.parent):
            if name not in picked:
                raise ValueError(f"{where}: {name!r} has no body")
        if item.kind not in KINDS:
            raise ValueError(f"{where}: kind must be one of {', '.join(KINDS)}, not {shown(item.kind)}")
        for label, angle in (("swing1", item.swing1), ("swing2", item.swing2), ("twist", item.twist)):
            _ = number(angle, f"{where}: {label}", low=0.0, high=180.0)
        checked.append(item)
    return checked


@returns("format", "version", "target", "conventions", "bodies", "joints",
         nested={"conventions": ("space", "units", "mass", "angles", "shapes", "joints"),
                 "conventions.units": ("per_meter",),
                 "bodies": ("bone", "shape", "center", "axes", "radius", "length", "mass"),
                 "bodies.axes": ("x", "y", "z"),
                 "joints": ("bone", "parent", "kind", "swing1", "swing2", "twist", "position", "twist_axis",
                            "swing1_axis", "swing2_axis")})
def export_physics(
    armature: bpy.types.Object,
    bodies: Sequence[Body],
    joints: Sequence[Joint],
    filepath: str,
    *,
    target: str = "UE5",
) -> dict[str, Any]:
    """
    Write ``bodies`` and ``joints`` as JSON in ``target``'s axes and units, and return the same
    data: positions in armature (component) space at rest converted by
    ``agent.export.to_engine(target)``, lengths times its ``per_meter``, masses in kilograms,
    angles in degrees.

    Each body has its bone's rest axes (``axes``: ``x``, ``y``, ``z``; a capsule lies along ``y``)
    and its ``center``. Each joint sits at its bone's head (``position``) and twists about the
    bone (``twist_axis``). ``swing1_axis`` is a hinge's axis, else the character's left made
    square to the bone; ``swing2_axis`` is square to both. The swing axes are axes of rotation:
    a positive angle about one, by the engine's own quaternion algebra on its coordinates,
    bends a hinge (the knee back, the elbow forward).

    :param target: ``UE5``, ``UNITY`` or ``GODOT``.
    :raises TypeError: For a non-armature, or bodies or joints of another type.
    :raises ValueError: For an unknown target, bad bodies (no bodies, unknown bones, a bad shape,
        size or mass), joints between bones without bodies or with bad limits, or a rig
        ``mocap.characterize`` cannot read.
    """
    data = _armature_data(armature)
    if not isinstance(target, str) or target.upper() not in EXPORT_SETTINGS:  # pyright: ignore[reportUnnecessaryIsInstance] (MCP callers send any JSON type)
        raise ValueError(f"target must be one of {', '.join(EXPORT_SETTINGS)}, not {shown(target)}")
    target = target.upper()
    if not isinstance(cast(object, filepath), (str, Path)):  # MCP callers send any JSON type
        raise TypeError(f"filepath must be a path, not {shown(filepath)}")
    names = _body_bones(bodies, armature, data)
    for body in bodies:
        _check_body(body)
    checked = _check_joints(joints, set(names))
    ch = characterize(armature)
    left, forward, _ = axes(canonical_frame(armature, ch))
    slots = ch.bones()
    engine = to_engine(target)
    per_meter = float(EXPORT_SETTINGS[target]["per_meter"])
    turn = engine / per_meter
    handed = float(np.sign(np.linalg.det(turn)))  # rotation axes flip with a mirroring target

    def place(point: Vector) -> list[float]:
        return (engine @ np.array(point.to_tuple())).tolist()

    def direction(vector: Vector) -> list[float]:
        return (turn @ np.array(_unit(vector).to_tuple())).tolist()

    def rotation_axis(vector: Vector) -> list[float]:
        return (handed * (turn @ np.array(_unit(vector).to_tuple()))).tolist()

    written_bodies: list[dict[str, Any]] = []
    for body in bodies:
        rest = data.bones[body.bone].matrix_local
        frame = rest.to_3x3()
        written_bodies.append({
            "bone": body.bone, "shape": body.shape, "center": place(rest @ Vector(body.center)),
            "axes": {"x": direction(frame @ Vector((1.0, 0.0, 0.0))), "y": direction(frame @ Vector((0.0, 1.0, 0.0))),
                     "z": direction(frame @ Vector((0.0, 0.0, 1.0)))},
            "radius": body.radius * per_meter, "length": body.length * per_meter, "mass": body.mass})
    written_joints: list[dict[str, Any]] = []
    for joint in checked:
        bone = data.bones[joint.bone]
        twist = _unit(bone.tail_local - bone.head_local)
        bend = _BENDS.get(_part(slots.get(joint.bone)) or "")
        swing1 = Vector((0.0, 0.0, 0.0))
        if joint.kind == "HINGE" and bend is not None:
            swing1 = _unit(cast(Vector, twist.cross(forward if bend > 0.0 else -forward)))
        if swing1.length < 0.5:
            swing1 = _across(twist, left, forward)
        swing2 = _unit(cast(Vector, twist.cross(swing1)))
        written_joints.append({
            "bone": joint.bone, "parent": joint.parent, "kind": joint.kind, "swing1": joint.swing1,
            "swing2": joint.swing2, "twist": joint.twist, "position": place(bone.head_local),
            "twist_axis": direction(twist), "swing1_axis": rotation_axis(swing1),
            "swing2_axis": rotation_axis(swing2)})
    result: dict[str, Any] = {
        "format": "agent.physics",
        "version": 1,
        "target": target,
        "conventions": {
            "space": "armature (component) space at rest, in the target's axes (agent.export.to_engine)",
            "units": {"per_meter": per_meter},
            "mass": "kilograms",
            "angles": "degrees",
            "shapes": "CAPSULE: a segment `length` long along the body's y axis through `center`, swept by "
                      "`radius`; BOX: `radius` either side across y and `length / 2 + radius` along it",
            "joints": "HINGE: from 0 to swing1 about swing1_axis; CONE: up to swing1 about swing1_axis and "
                      "swing2 about swing2_axis, and up to twist either way about twist_axis; LOCKED: none. "
                      "Swing axes are rotation axes: a positive angle, by the engine's quaternion algebra on "
                      "its own coordinates, bends a hinge",
        },
        "bodies": written_bodies,
        "joints": written_joints,
    }
    Path(filepath).write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def _point_weights(obj: bpy.types.Object, group: bpy.types.VertexGroup) -> Array:
    mesh = cast(bpy.types.Mesh, obj.data)
    weights = np.zeros(len(mesh.vertices))
    for vertex in mesh.vertices:
        for element in vertex.groups:
            if element.group == group.index:
                weights[vertex.index] = element.weight
    return weights


def _geodesic(positions: Array, edges: npt.NDArray[np.int64], sources: npt.NDArray[np.int64]) -> Array:
    """Each point's distance along the edges from the nearest source (inf where none reaches)."""
    count = len(positions)
    lengths = np.linalg.norm(positions[edges[:, 0]] - positions[edges[:, 1]], axis=1)
    neighbours: list[list[tuple[int, float]]] = [[] for _ in range(count)]
    for (a, b), length in zip(cast(list[list[int]], edges.tolist()), cast(list[float], lengths.tolist()), strict=True):
        neighbours[a].append((b, length))
        neighbours[b].append((a, length))
    distance = np.full(count, math.inf)
    distance[sources] = 0.0
    queue = [(0.0, int(s)) for s in sources]
    heapq.heapify(queue)
    while queue:
        here, point = heapq.heappop(queue)
        if here > distance[point]:
            continue
        for other, length in neighbours[point]:
            reach = here + length
            if reach < distance[other]:
                distance[other] = reach
                heapq.heappush(queue, (reach, other))
    return distance


def _attribute_slot(mesh: bpy.types.Mesh, name: str, data_type: str, arg: str) -> None:
    """Refuse an existing attribute ``name`` of another domain or type: ``cloth_mask`` would
    replace someone else's data."""
    found = mesh.attributes.get(name)
    if found is not None and (found.domain, found.data_type) != ('POINT', data_type):
        raise ValueError(f"{arg}: {mesh.name!r} already has a {found.domain} {found.data_type} attribute "
                         f"{name!r}; name another")


def cloth_mask(
    mesh: bpy.types.Object,
    *,
    pinned_group: str,
    max_distance: float = 0.15,
    attribute: str = "cloth_max_distance",
) -> str:
    """
    A cloth's max-distance mask on ``mesh``: a point float ``attribute`` growing from 0 at the
    pinned vertices (those ``pinned_group`` weighs above 0) to ``max_distance`` (metres) at the
    one furthest from them along the edges; vertices no edge path reaches from them get
    ``max_distance``. It is copied into the colour attribute ``ClothMask`` (point, float colour),
    which FBX carries: red the mask over ``max_distance`` (0 to 1, as an engine reads colour),
    green and blue 0, alpha 1. Both are replaced when they exist.

    :return: ``attribute``.
    :raises TypeError: If ``mesh`` is not a mesh object, or a name is not text.
    :raises ValueError: For an unknown or empty group, ``max_distance`` not above 0, a bad
        attribute name, or an existing attribute of either name with another domain or type.
    """
    if not isinstance(mesh, bpy.types.Object) or not isinstance(mesh.data, bpy.types.Mesh):  # pyright: ignore[reportUnnecessaryIsInstance] (MCP callers send any JSON type)
        raise TypeError(f"mesh must be a mesh object, not {shown(mesh)}")
    data = mesh.data
    if not isinstance(cast(object, pinned_group), str):  # MCP callers send any JSON type
        raise TypeError(f"pinned_group must name a vertex group, not {shown(pinned_group)}")
    group = mesh.vertex_groups.get(pinned_group)
    if group is None:
        raise ValueError(f"pinned_group: {mesh.name!r} has no vertex group {pinned_group!r}")
    limit = number(max_distance, "max_distance", low=0.0, above=True)
    if not isinstance(cast(object, attribute), str):  # MCP callers send any JSON type
        raise TypeError(f"attribute must be a name, not {shown(attribute)}")
    if not attribute.strip() or len(attribute.encode()) > _MAX_NAME or attribute.startswith("."):
        raise ValueError(f"attribute must be a name of 1 to {_MAX_NAME} bytes not starting with '.', "
                         f"not {attribute!r}")
    if attribute == _CLOTH_COLOUR:
        raise ValueError(f"attribute: {_CLOTH_COLOUR!r} is the colour attribute's name; name another")
    _attribute_slot(data, attribute, 'FLOAT', "attribute")
    _attribute_slot(data, _CLOTH_COLOUR, 'FLOAT_COLOR', _CLOTH_COLOUR)
    pinned = np.flatnonzero(_point_weights(mesh, group) > 0.0)
    if len(pinned) == 0:
        raise ValueError(f"pinned_group: {pinned_group!r} holds no vertices of {mesh.name!r}")

    count = len(data.vertices)
    local = np.zeros(count * 3)
    data.vertices.foreach_get("co", local)
    matrix = np.array(mesh.matrix_world)
    positions = local.reshape(-1, 3) @ matrix[:3, :3].T + matrix[:3, 3]
    edges = np.zeros(len(data.edges) * 2, dtype=np.int64)
    data.edges.foreach_get("vertices", edges)
    distance = _geodesic(positions, edges.reshape(-1, 2), pinned)
    reached = np.isfinite(distance)
    furthest = float(distance[reached].max())
    values = np.full(count, limit)
    values[reached] = limit * distance[reached] / furthest if furthest > 0.0 else 0.0

    floats = cast(bpy.types.FloatAttribute,
                  data.attributes.get(attribute) or data.attributes.new(attribute, 'FLOAT', 'POINT'))
    floats.data.foreach_set("value", values.astype(np.float32))
    colours = data.color_attributes
    active, default = colours.active_color_name, colours.default_color_name
    colour = cast(bpy.types.FloatColorAttribute,
                  colours.get(_CLOTH_COLOUR) or colours.new(_CLOTH_COLOUR, 'FLOAT_COLOR', 'POINT'))
    rgba = np.zeros((count, 4), dtype=np.float32)
    rgba[:, 0] = values / limit
    rgba[:, 3] = 1.0
    colour.data.foreach_set("color", rgba.ravel())
    # The mesh's own active and default colours stay as they were (an export writes the active first).
    if active:
        colours.active_color_name = active
    if default:
        colours.default_color_name = default
    data.update()
    return attribute


def _cloth_part(obj: bpy.types.Object, material: str, attribute: str) -> tuple[Array, Array] | None:
    """The world positions (metres) at rest and mask values of ``obj``'s vertices on faces of
    ``material``, as the exporter writes the mesh (its modifiers, not its skinning or a toon outline
    shell; with shape keys and no other modifier, FBX keeps the keys and writes the stored positions,
    as ``engines._rest_mesh`` has it); None when no face has it."""
    data = cast(bpy.types.Mesh, obj.data)
    keeps_keys = data.shape_keys is not None and not any(
        not isinstance(m, bpy.types.ArmatureModifier) and m.name != OUTLINE_MODIFIER and (m.show_viewport or m.show_render)
        for m in obj.modifiers)
    paused = [m for m in obj.modifiers if m.show_viewport
              and (isinstance(m, bpy.types.ArmatureModifier) or m.name == OUTLINE_MODIFIER)]
    for modifier in paused:
        modifier.show_viewport = False
    try:
        depsgraph = bpy.context.evaluated_depsgraph_get()
        evaluated = obj.evaluated_get(depsgraph)
        mesh = evaluated.to_mesh(preserve_all_data_layers=True, depsgraph=depsgraph)
        assert mesh is not None
        try:
            slots = [i for i, slot in enumerate(obj.material_slots)
                     if slot.material is not None and slot.material.name == material]
            indices = np.zeros(len(mesh.polygons), dtype=np.int64)
            mesh.polygons.foreach_get("material_index", indices)
            faces = np.flatnonzero(np.isin(indices, slots))
            if len(faces) == 0:
                return None
            found = mesh.attributes.get(attribute)
            if found is None or (found.domain, found.data_type) != ('POINT', 'FLOAT'):
                raise ValueError(f"cloths: {obj.name!r} has faces of {material!r} but no point float attribute "
                                 f"{attribute!r}; make its mask with agent.rig.physics.cloth_mask")
            counts = np.zeros(len(mesh.polygons), dtype=np.int64)
            mesh.polygons.foreach_get("loop_total", counts)
            starts = np.zeros(len(mesh.polygons), dtype=np.int64)
            mesh.polygons.foreach_get("loop_start", starts)
            corners = np.zeros(len(mesh.loops), dtype=np.int64)
            mesh.loops.foreach_get("vertex_index", corners)
            used = np.unique(np.concatenate([corners[starts[f]:starts[f] + counts[f]] for f in faces]))
            local = np.zeros(len(mesh.vertices) * 3)
            # Kept keys: the mesh is the stored one, vertex for vertex (no modifier changes it).
            (data if keeps_keys else mesh).vertices.foreach_get("co", local)
            values = np.zeros(len(mesh.vertices))
            cast(bpy.types.FloatAttribute, found).data.foreach_get("value", values)
        finally:
            evaluated.to_mesh_clear()
    finally:
        for modifier in paused:
            modifier.show_viewport = True
    matrix = np.array(obj.matrix_world)
    world = local.reshape(-1, 3)[used] @ matrix[:3, :3].T + matrix[:3, 3]
    return world, values[used]


@returns("format", "version", "target", "cloths",
         nested={"cloths": ("material", "preset", "lod", "points", "max_distance", "backstop")})
def export_cloth(
    objects: Sequence[bpy.types.Object],
    filepath: str | None,
    *,
    cloths: Mapping[str, str],
    attribute: str = "cloth_max_distance",
    target: str = "UE5",
) -> dict[str, Any]:
    """
    The cloths of ``objects`` as JSON, written to ``filepath`` unless it is None, and the same
    data. Each cloth is the vertices of the faces of one material (``cloths`` maps a material's
    name to its preset, one of ``CLOTH_PRESETS``): Unreal binds a cloth to the mesh section of
    that material, at LOD 0. For each vertex: its position at rest in ``target``'s axes and
    units (``agent.export.to_engine``: Unreal's component space, centimetres), as the exporter
    writes the mesh, its modifiers but not its skinning or toon outline shell; its max distance (``cloth_mask``'s
    ``attribute``, times ``per_meter``); and its backstop, a sphere of the same radius behind the
    vertex, touching its rest position, so the cloth swings out from the body and never into it.

    :param target: ``UE5``: the only engine whose import builds cloth from this file.
    :raises TypeError: For an object that is not a mesh, or ``cloths`` not a mapping of names.
    :raises ValueError: For no cloths, an unknown preset or target, a material no face of
        ``objects`` has, or an object with faces of a cloth's material but no ``attribute``.
    """
    if not isinstance(cast(object, target), str) or target.upper() != "UE5":
        raise ValueError(f"target must be UE5 (the only engine that builds cloth from this file), not {shown(target)}")
    target = target.upper()
    if not isinstance(cast(object, objects), Sequence) or not all(
            isinstance(o, bpy.types.Object) and isinstance(o.data, bpy.types.Mesh) for o in objects):  # pyright: ignore[reportUnnecessaryIsInstance] (MCP callers send any JSON type)
        raise TypeError(f"objects must be mesh objects, not {shown(objects)}")
    if not isinstance(cast(object, cloths), Mapping) or not all(
            isinstance(k, str) and isinstance(v, str) for k, v in cast(Mapping[object, object], cloths).items()):
        raise TypeError(f"cloths must map material names to presets, not {shown(cloths)}")
    if not cloths:
        raise ValueError("cloths must name at least one material")
    for material, preset in cloths.items():
        if preset not in CLOTH_PRESETS:
            raise ValueError(f"cloths: {material!r}'s preset must be one of {', '.join(CLOTH_PRESETS)}, not {preset!r}")
    if not isinstance(cast(object, attribute), str):  # MCP callers send any JSON type
        raise TypeError(f"attribute must be a name, not {shown(attribute)}")
    if filepath is not None and not isinstance(cast(object, filepath), (str, Path)):  # MCP callers send any JSON type
        raise TypeError(f"filepath must be a path or None, not {shown(filepath)}")
    engine = to_engine(target)
    per_meter = float(EXPORT_SETTINGS[target]["per_meter"])
    out: list[dict[str, Any]] = []
    for material, preset in cloths.items():
        parts = [part for part in (_cloth_part(o, material, attribute) for o in objects) if part is not None]
        if not parts:
            raise ValueError(f"cloths: no face of {', '.join(repr(o.name) for o in objects)} has material {material!r}")
        world = np.concatenate([p for p, _ in parts])
        values = np.concatenate([v for _, v in parts]) * per_meter
        distances = [float(v) for v in values]
        if not all(finite(v) and v >= 0.0 for v in distances):
            raise ValueError(f"cloths: {material!r}'s {attribute!r} holds a value that is not a distance (0 or more)")
        out.append({"material": material, "preset": preset, "lod": 0,
                    "points": [[float(c) for c in point] for point in world @ engine.T],
                    "max_distance": distances, "backstop": list(distances)})
    data: dict[str, Any] = {"format": "agent.cloth", "version": 1, "target": target, "cloths": out}
    if filepath is not None:
        _ = Path(filepath).write_text(json.dumps(data), encoding="utf-8")
    return data

