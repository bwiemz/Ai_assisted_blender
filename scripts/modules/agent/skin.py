# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Skinning: geodesic voxel binding (``bind``), skin-weight checks (``check_weights``) and
range-of-motion deformation checks (``check_deformation`` with ``ROM_HUMANOID``).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any, cast

import _agent
import bpy
import numpy as np
import numpy.typing as npt
from mathutils import Euler, Matrix, Vector

from . import _weights
from ._numbers import finite
from ._posing import evaluated_positions, posing
from ._result import returns

__all__ = (
    "MOTIONS",
    "ROM_HUMANOID",
    "attach",
    "bind",
    "check_deformation",
    "check_weights",
    "resolve_pose",
)

Array = npt.NDArray[np.float64]

#: Name of the per-vertex deformation error attribute ``check_deformation`` writes.
ERROR_ATTRIBUTE = "agent_deform_error"


def _mesh(obj: bpy.types.Object) -> bpy.types.Mesh:
    if not isinstance(obj.data, bpy.types.Mesh):
        raise TypeError(f"{obj.name!r} is not a mesh object (type {obj.type})")
    return obj.data


def _armature(obj: bpy.types.Object) -> bpy.types.Armature:
    if not isinstance(obj.data, bpy.types.Armature):
        raise TypeError(f"{obj.name!r} is not an armature object (type {obj.type})")
    return obj.data


def _positions(mesh: bpy.types.Mesh) -> Array:
    co = np.zeros(len(mesh.vertices) * 3, dtype=np.float64)
    mesh.vertices.foreach_get("co", co)
    return co.reshape(-1, 3)


def _edges(mesh: bpy.types.Mesh) -> npt.NDArray[np.int32]:
    edges = np.zeros(len(mesh.edges) * 2, dtype=np.int32)
    mesh.edges.foreach_get("vertices", edges)
    return edges.reshape(-1, 2)


Segment = tuple[Array, Array]


def _limb_segments(data: bpy.types.Armature) -> dict[str, Segment]:
    """
    Each bone's limb as a segment in armature space. A bone keeps its tail where the tail
    follows the skeleton: on a root (the rig's mover or hub, not a limb), where a child starts
    at the tail or the tail points toward the children, and on a leaf whose parent keeps its
    tail. Elsewhere (an FBX import without bone orientation points every tail one way) the limb
    is read from the skeleton: from the head to the farthest child head along the children's
    mean direction (toward the child with the most bones below it, where the children lie all
    round), or for a leaf, its own length along its parent's limb.
    """
    bones = list(data.bones)
    if not bones:
        return {}
    heads = {b.name: np.array(b.head_local.to_tuple()) for b in bones}
    tails = {b.name: np.array(b.tail_local.to_tuple()) for b in bones}
    spread = np.ptp(np.array(list(heads.values()) + list(tails.values())), axis=0)
    tolerance = max(float(spread.max()), 1e-6) * 1e-3

    def unit(v: Array) -> Array:
        return v / max(float(np.linalg.norm(v)), 1e-12)

    segments: dict[str, Segment] = {}
    kept: dict[str, bool] = {}

    def segment(bone: bpy.types.Bone) -> Segment:
        if bone.name in segments:
            return segments[bone.name]
        head, tail = heads[bone.name], tails[bone.name]
        kids = [(heads[c.name] - head, c) for c in bone.children if np.linalg.norm(heads[c.name] - head) > tolerance]
        offsets = np.array([o for o, _c in kids]).reshape(-1, 3)
        end = tail
        if bone.parent is None:
            keep = True
        elif kids:
            mean = offsets.mean(axis=0)
            keep = (any(np.linalg.norm(head + o - tail) <= tolerance for o in offsets)
                    or float(unit(mean) @ unit(tail - head)) > 0.9)
            if not keep:
                if np.linalg.norm(mean) < 0.25 * float(np.linalg.norm(offsets, axis=1).max()):
                    main = max(range(len(kids)), key=lambda i: (len(kids[i][1].children_recursive),
                                                               float(np.linalg.norm(offsets[i]))))
                    mean = offsets[main]
                direction = unit(mean)
                end = head + direction * float((offsets @ direction).max())
        else:
            parent_head, parent_end = segment(bone.parent)
            keep = kept[bone.parent.name]
            if not keep:
                end = head + unit(parent_end - parent_head) * float(np.linalg.norm(tail - head))
        kept[bone.name] = keep
        segments[bone.name] = (head, end)
        return segments[bone.name]

    for bone in bones:
        _ = segment(bone)
    return segments


def _helper_bones(bones: Sequence[bpy.types.Bone]) -> list[str]:
    """
    Bones parked on a bone of another branch whose chain from its root is longer: an IK target
    or a socket on the hand it tracks, in a tree of its own that does not follow the skeleton.
    Bones on one spot at the same depth (strands from one point) are not helpers.
    """
    if not bones:
        return []
    heads = np.array([b.head_local for b in bones], dtype=np.float64)
    tolerance = max(float(np.ptp(heads, axis=0).max()), 1e-6) * 1e-3
    depth = [len(b.parent_recursive) for b in bones]
    found: list[str] = []
    for i, bone in enumerate(bones):
        for j in np.flatnonzero(np.linalg.norm(heads - heads[i], axis=1) <= tolerance).tolist():
            # Deeper, so not an ancestor; not a descendant either: another branch.
            if depth[j] > depth[i] and bone not in bones[j].parent_recursive:
                found.append(bone.name)
                break
    return found


def _twist_bones(limb: bpy.types.Bone, segments: Mapping[str, Segment]) -> list[tuple[float, str]]:
    """Twist bones of ``limb``: deform children starting inside it (not at either end, where the
    next bone of a chain starts) and lying along it, as (fraction along it, name)."""
    head, tail = segments[limb.name]
    axis = tail - head
    length = float(np.linalg.norm(axis))
    found: list[tuple[float, str]] = []
    if length < 1e-12:
        return found
    for child in limb.children:
        if not child.use_deform:
            continue
        c_head, c_tail = segments[child.name]
        f = float((c_head - head) @ axis) / (length * length)
        off_axis = float(np.linalg.norm((c_head - head) - f * axis))
        direction = (c_tail - c_head) / max(float(np.linalg.norm(c_tail - c_head)), 1e-12)
        if 0.02 < f < 0.98 and off_axis < 0.01 * length and float(direction @ axis) / length > 0.99:
            found.append((f, child.name))
    return sorted(found)


def _counters_parent(armature: bpy.types.Object, twist: str, limb: str) -> bool:
    """Whether a twist bone counters its limb's twist (turns by a share of the limb's rotation, inverted,
    as upper-arm and thigh twist bones do) rather than following a bone further down."""
    pose = armature.pose
    if pose is None or twist not in pose.bones:
        return False
    return any(isinstance(c, bpy.types.CopyRotationConstraint | bpy.types.TransformConstraint) and c.subtarget == limb
               for c in pose.bones[twist].constraints)


def _share_twist(weights: Array, co: Array, names: list[str], armature: bpy.types.Object,
                 layout: Mapping[str, list[tuple[float, str]]], segments: Mapping[str, Segment],
                 max_influences: int) -> tuple[Array, list[str]]:
    """Hand each limb bone's weight on to its twist bones by where the vertex lies along it."""
    all_names = names + [name for twists in layout.values() for _f, name in twists]
    result = np.zeros((len(weights), len(all_names)))
    result[:, :len(names)] = weights
    column = {name: i for i, name in enumerate(all_names)}
    for limb_name, twists in layout.items():
        head, tail = segments[limb_name]
        axis = tail - head
        f = np.clip((co - head) @ axis / float(axis @ axis), 0.0, 1.0)
        # Stations along the limb, each a bone that turns with that much of the limb's twist.
        if any(_counters_parent(armature, name, limb_name) for _f, name in twists):
            stations = [*twists, (1.0, limb_name)]
        else:
            stations = [(0.0, limb_name), *twists]
        at = np.array([s for s, _n in stations])
        limb_weight = result[:, column[limb_name]].copy()
        result[:, column[limb_name]] = 0.0
        for k, (_s, name) in enumerate(stations):
            # Piecewise-linear "hat" functions over the stations: a partition of unity.
            share = np.zeros(len(f))
            if k > 0:
                rising = (f >= at[k - 1]) & (f <= at[k])
                share[rising] = (f[rising] - at[k - 1]) / (at[k] - at[k - 1])
            else:
                share[f <= at[0]] = 1.0
            if k + 1 < len(at):
                falling = (f > at[k]) & (f < at[k + 1])
                share[falling] = (at[k + 1] - f[falling]) / (at[k + 1] - at[k])
            else:
                share[f >= at[k]] = 1.0
            result[:, column[name]] += limb_weight * share
    # Keep the largest influences and normalize again.
    if result.shape[1] > max_influences:
        cut = np.argsort(-result, axis=1)[:, max_influences:]
        np.put_along_axis(result, cut, 0.0, axis=1)
    total = result.sum(axis=1, keepdims=True)
    return np.divide(result, total, out=np.zeros_like(result), where=total > 0.0), all_names


@returns("bones", "twist_bones", "outside_bones", "helper_bones", "vertices", "unreached_vertices",
          "sealed_share", "max_influences")
def bind(
    mesh_obj: bpy.types.Object,
    armature_obj: bpy.types.Object,
    *,
    bones: Sequence[str] | None = None,
    resolution: int = 128,
    falloff: float = 4.0,
    max_influences: int = 4,
    twist_share: bool = True,
) -> dict[str, Any]:
    """
    Skin a mesh to an armature by geodesic voxel binding (``_agent.voxel_bind``): weights from
    distances through the mesh's volume, so no bone reaches across a gap (arm to chest, leg to
    leg).

    Writes a vertex group per bone (replacing the weights of groups with those names), adds an
    Armature modifier first in the stack (unless one already uses the armature), and parents the
    mesh to the armature keeping its world transform.

    The volume is what the surface encloses. A mesh need not be closed (a body without its head,
    a separate jacket): where holes let the outside in, the surface's winding number decides
    what is inside, so its faces should point outwards.

    :param bones: Bones to bind. By default every deform bone, except those lying wholly outside
        the mesh's volume (such as a game rig's root bone on the ground between the feet) and
        helper bones (an IK target parked on the hand it tracks: a bone at another bone's head,
        in another branch, with a shorter chain from its root), which get no weight. Listed
        bones outside the volume are bound from their nearest voxels.
    :param resolution: Voxels along the mesh's longest side.
    :param falloff: Inverse-distance exponent (higher: stiffer, sharper joints).
    :param max_influences: Bones per vertex.
    :param twist_share: Bind limbs without their twist bones (deform children lying along them),
        then hand each limb's weight on to them by where the vertex lies along the limb, so
        twisting spreads along it.
    :return: ``{"bones", "twist_bones", "outside_bones", "helper_bones", "vertices",
        "unreached_vertices", "sealed_share", "max_influences"}``: ``bones`` were bound by
        distance and ``twist_bones`` by sharing; ``outside_bones`` lie outside the volume (left
        unweighted by default); ``helper_bones`` were left out, their weights cleared;
        ``unreached_vertices`` counts vertices no bone reached through the volume (parts
        outside it, such as a separate sleeve), which use straight-line distances instead;
        ``sealed_share`` is the share of the volume that holes in the surface opened to the
        outside (0 for a closed mesh).
    :raises TypeError: If the objects are not a mesh and an armature.
    :raises ValueError: For unknown bones, no bones, a mesh in Edit mode, or bad parameters.
    """
    mesh = _mesh(mesh_obj)
    data = _armature(armature_obj)
    if mesh_obj.mode == 'EDIT':
        raise ValueError(f"{mesh_obj.name!r} is in Edit mode")
    helpers: list[str] = []
    if bones is None:
        deform = [b for b in data.bones if b.use_deform]
        helpers = _helper_bones(deform)
        names = [b.name for b in deform if b.name not in helpers]
    else:
        names = list(bones)
    unknown = [n for n in names if n not in data.bones]
    if unknown:
        raise ValueError(f"{armature_obj.name!r} has no bones {', '.join(unknown)}")
    if not names:
        raise ValueError("no bones to bind")
    limbs = _limb_segments(data)
    layout: dict[str, list[tuple[float, str]]] = {}
    if twist_share:
        for name in names:
            twists = [(f, t) for f, t in _twist_bones(data.bones[name], limbs) if t in names]
            if twists:
                layout[name] = twists
        twist_names = {t for twists in layout.values() for _f, t in twists}
        names = [n for n in names if n not in twist_names]

    # Bone segments in the mesh's space.
    to_mesh = mesh_obj.matrix_world.inverted() @ armature_obj.matrix_world
    m = np.array(to_mesh)
    segments = np.array([np.concatenate([m[:3, :3] @ limbs[n][0] + m[:3, 3], m[:3, :3] @ limbs[n][1] + m[:3, 3]])
                         for n in names], dtype=np.float32)
    raw, unreached, outside, sealed = _agent.voxel_bind(mesh, segments.reshape(-1), resolution=resolution,
                                                        falloff=falloff, max_influences=max_influences,
                                                        skip_outside=bones is None)
    weights = np.frombuffer(raw, dtype=np.float32).reshape(len(mesh.vertices), len(names)).astype(np.float64)
    all_names = names
    if layout:
        # In the armature's space, where the limbs are.
        co = _positions(mesh) @ np.array(to_mesh.inverted().to_3x3()).T + np.array(to_mesh.inverted().translation)
        weights, all_names = _share_twist(weights, co, names, armature_obj, layout, limbs, max_influences)

    groups: dict[str, bpy.types.VertexGroup] = {}
    for name, used in zip(all_names, weights.any(axis=0).tolist(), strict=True):
        group = mesh_obj.vertex_groups.get(name)
        if group is not None or used:
            groups[name] = group if group is not None else mesh_obj.vertex_groups.new(name=name)
    kept = [k for k, name in enumerate(all_names) if name in groups]
    emptied = [g for g in (mesh_obj.vertex_groups.get(name) for name in helpers if name not in groups) if g is not None]
    _weights.assign(mesh_obj, [*groups.values(), *emptied],
                    np.hstack((weights[:, kept], np.zeros((len(weights), len(emptied))))))

    attach(mesh_obj, armature_obj)
    return {
        "bones": names,
        "twist_bones": [t for twists in layout.values() for _f, t in twists],
        "outside_bones": [names[i] for i in outside],
        "helper_bones": helpers,
        "vertices": len(mesh.vertices),
        "unreached_vertices": int(unreached),
        "sealed_share": round(float(sealed), 4),
        "max_influences": max_influences,
    }


def attach(mesh_obj: bpy.types.Object, armature_obj: bpy.types.Object) -> bpy.types.ArmatureModifier:
    """
    Make ``armature_obj`` deform ``mesh_obj``: an Armature modifier first in the stack (unless
    one already uses the armature, which stays where it is), and the mesh parented to the
    armature keeping its world transform.

    :return: The Armature modifier.
    :raises TypeError: If the objects are not a mesh and an armature.
    """
    _mesh(mesh_obj)
    _armature(armature_obj)
    modifier = next((m for m in mesh_obj.modifiers
                     if isinstance(m, bpy.types.ArmatureModifier) and m.object == armature_obj), None)
    if modifier is None:
        added = mesh_obj.modifiers.new("Armature", 'ARMATURE')
        assert isinstance(added, bpy.types.ArmatureModifier)
        modifier = added
        modifier.object = armature_obj
        mesh_obj.modifiers.move(len(mesh_obj.modifiers) - 1, 0)
    if mesh_obj.parent != armature_obj:
        world = mesh_obj.matrix_world.copy()
        mesh_obj.parent = armature_obj
        mesh_obj.parent_type = 'OBJECT'
        mesh_obj.matrix_parent_inverse = armature_obj.matrix_world.inverted()
        mesh_obj.matrix_world = world
    return modifier


# ---------------------------------------------------------------------------------------------
# Weight checks

def _weight_matrix(mesh_obj: bpy.types.Object, names: Sequence[str]) -> Array:
    """Vertex x bone weights of the vertex groups named ``names`` (0 where absent)."""
    mesh = _mesh(mesh_obj)
    column = {g.index: names.index(g.name) for g in mesh_obj.vertex_groups if g.name in names}
    return _weights.matrix(mesh, column, len(names))


@returns("unnormalized_verts", "over_influence_verts", "zero_weight_verts", "non_deform_groups",
          "missing_groups", "max_neighbor_jump", "edges_jump_over_0_5")
def check_weights(mesh_obj: bpy.types.Object, armature_obj: bpy.types.Object, *,
                  max_influences: int = 4) -> dict[str, Any]:
    """
    Check skin weights against an armature's deform bones.

    :return: ``{"unnormalized_verts", "over_influence_verts", "zero_weight_verts",
        "non_deform_groups", "missing_groups", "max_neighbor_jump", "edges_jump_over_0_5"}``:
        counts of vertices whose deform weights do not sum to 1 (within 1e-3; zero-weight
        vertices excluded), have more than ``max_influences`` non-zero ones, or have none;
        groups with weights named after non-deform bones; deform bones without any weight; the
        largest change of one bone's weight across an edge, and how many edges change by more
        than 0.5.
    :raises TypeError: If the objects are not a mesh and an armature.
    """
    mesh = _mesh(mesh_obj)
    data = _armature(armature_obj)
    deform = [b.name for b in data.bones if b.use_deform]
    weights = _weight_matrix(mesh_obj, deform)
    total = weights.sum(axis=1)
    counts = (weights > 0.0).sum(axis=1)
    non_deform = {b.name for b in data.bones if not b.use_deform}
    groups_used = _weight_matrix(mesh_obj, sorted(non_deform)).any(axis=0) if non_deform else np.zeros(0, dtype=bool)
    edges = _edges(mesh)
    jumps = np.abs(weights[edges[:, 0]] - weights[edges[:, 1]]).max(axis=1) if len(edges) and deform else np.zeros(0)
    return {
        "unnormalized_verts": int(((total > 0.0) & (np.abs(total - 1.0) > 1e-3)).sum()),
        "over_influence_verts": int((counts > max_influences).sum()),
        "zero_weight_verts": int((total <= 0.0).sum()),
        "non_deform_groups": [n for n, used in zip(sorted(non_deform), groups_used.tolist(), strict=True) if used],
        "missing_groups": [n for n, used in zip(deform, weights.any(axis=0).tolist(), strict=True) if not used],
        "max_neighbor_jump": float(jumps.max()) if len(jumps) else 0.0,
        "edges_jump_over_0_5": int((jumps > 0.5).sum()),
    }


# ---------------------------------------------------------------------------------------------
# Range of motion

#: Anatomical motions a pose can give a bone instead of local Euler angles. Each is a rotation
#: about an axis found on the rig's rest skeleton (``resolve_pose``), so a pose means the same on
#: any rig whatever its bones' local axes (an FBX import's bones seldom point along the limb):
#:
#: - ``flex``: the bone turns toward the character's front (an arm forward, a hip forward, the
#:   spine bending forward; negative: back, as a knee bends). A bone pointing forward, such as a
#:   foot, turns toward up (toes up).
#: - ``abduct``: away from the midline (an arm or leg out to its side; negative: in).
#: - ``twist``: about the bone itself (positive turns the front to the character's left, for a
#:   bone pointing up).
#: - ``tilt``: toward the character's left.
#: - ``curl``: toward the palm (fingers, a wrist; a thumb: over it), on rigs with ``index_01`` and ``pinky_01``
#:   bones; else as ``flex``.
#:
#: The character's front is from its ``foot`` toward its ``ball`` bones (else -Y), up is +Z, and
#: a bone points from its head toward its children's heads (a bone without children points as
#: its parent does). Side suffixes ``_l`` and ``_r`` give the side.
MOTIONS: tuple[str, ...] = ("flex", "abduct", "twist", "tilt", "curl")

#: A bone's rotation in a pose: local Euler XYZ angles in degrees, or ``(motion, degrees)``.
BoneRotation = tuple[float, float, float] | tuple[str, float]


def _both(pose: Mapping[str, tuple[str, float]]) -> dict[str, BoneRotation]:
    """The ``_l`` bones' motions, and the same for their ``_r`` twins (the motions are named the
    same way on either side)."""
    result: dict[str, BoneRotation] = dict(pose)
    for name, motion in pose.items():
        if name.endswith("_l"):
            result[name[:-2] + "_r"] = motion
    return result


def _fingers(curl: float) -> dict[str, BoneRotation]:
    pose = {f"{f}_{k:02d}_l": ("curl", curl) for f in ("index", "middle", "ring", "pinky") for k in (1, 2, 3)}
    pose.update({"thumb_02_l": ("curl", 0.5 * curl), "thumb_03_l": ("curl", 0.5 * curl)})
    return _both(pose)


#: Range-of-motion test poses for a UE-named humanoid: pose -> bone -> rotation from the rest
#: pose, as anatomical motions (``MOTIONS``).
ROM_HUMANOID: dict[str, dict[str, BoneRotation]] = {
    "arms_up": _both({"upperarm_l": ("abduct", 90.0)}),
    "arms_forward": _both({"upperarm_l": ("flex", 90.0)}),
    "arms_down": _both({"upperarm_l": ("abduct", -40.0)}),
    "elbow_bend_140": _both({"lowerarm_l": ("flex", 140.0)}),
    "wrist_bend_70": _both({"hand_l": ("curl", 70.0)}),
    "knee_bend_140": _both({"calf_l": ("flex", -140.0)}),
    "hip_flex_90": _both({"thigh_l": ("flex", 90.0)}),
    "hip_abduct_45": _both({"thigh_l": ("abduct", 45.0)}),
    "spine_twist_45": {f"spine_{i:02d}": ("twist", 9.0) for i in range(1, 6)},
    "spine_bend_30": {f"spine_{i:02d}": ("flex", 6.0) for i in range(1, 6)},
    "neck_turn_70": {"neck_01": ("twist", 20.0), "neck_02": ("twist", 20.0), "head": ("twist", 30.0)},
    "neck_tilt_30": {"neck_01": ("tilt", 10.0), "neck_02": ("tilt", 10.0), "head": ("tilt", 10.0)},
    "finger_curl_90": _fingers(90.0),
    "squat": _both({"thigh_l": ("flex", 100.0), "calf_l": ("flex", -120.0), "foot_l": ("flex", 20.0)}),
}

_DEGENERATE = 0.3  # an axis from a cross product of unit vectors shorter than this is ill-defined


def _cross(a: Vector, b: Vector) -> Vector:
    """3D cross product (typed: ``Vector.cross`` is typed for the 2D case too)."""
    result = a.cross(b)
    assert isinstance(result, Vector)
    return result


class _Skeleton:
    """A rig's rest skeleton read for anatomical motions, in armature space."""

    def __init__(self, data: bpy.types.Armature) -> None:
        self.bones: bpy.types.ArmatureBones = data.bones
        self.up: Vector = Vector((0.0, 0.0, 1.0))
        forward = Vector()
        for side in ("_l", "_r"):
            foot, ball = data.bones.get("foot" + side), data.bones.get("ball" + side)
            if foot is not None and ball is not None:
                forward += ball.head_local - foot.head_local
        forward.z = 0.0
        self.forward: Vector = forward.normalized() if forward.length > 1e-9 else Vector((0.0, -1.0, 0.0))
        self.left: Vector = _cross(self.up, self.forward)

    def direction(self, bone: bpy.types.Bone) -> Vector:
        heads = [c.head_local for c in bone.children if (c.head_local - bone.head_local).length > 1e-9]
        if heads:
            towards = sum(heads, Vector()) / len(heads) - bone.head_local
            if towards.length > 1e-9:
                return towards.normalized()
        if bone.parent is not None:
            return self.direction(bone.parent)
        return (bone.tail_local - bone.head_local).normalized()

    def flex_axis(self, bone: bpy.types.Bone) -> Vector:
        d = self.direction(bone)
        axis = _cross(d, self.forward)
        if axis.length < _DEGENERATE:  # pointing forward, as a foot does: toward up (toes up)
            axis = _cross(d, self.up)
        return axis.normalized()

    def palm(self, side: str) -> Vector | None:
        """The palm's normal: (index - pinky) x the hand's direction points to the back of a left
        hand and the palm of a right one."""
        hand, index, pinky = (self.bones.get(n + side) for n in ("hand", "index_01", "pinky_01"))
        if hand is None or index is None or pinky is None:
            return None
        normal = _cross(index.head_local - pinky.head_local, self.direction(hand))
        if normal.length < 1e-9:
            return None
        return -normal.normalized() if side == "_l" else normal.normalized()

    def _across(self, bone: bpy.types.Bone, side: str, palm: Vector) -> Vector:
        """Which way a finger curls: toward the palm, and a thumb over it, to the foot of the ring finger."""
        hand, ring = self.bones.get("hand" + side), self.bones.get("ring_01" + side)
        if hand is None or ring is None or not bone.name.startswith("thumb"):
            return palm
        over = ring.head_local + 0.3 * (ring.head_local - hand.head_local).length * palm - bone.head_local
        return over.normalized() if over.length > 1e-9 else palm

    def axis(self, bone: bpy.types.Bone, motion: str) -> Vector:
        """The armature-space axis about which a positive angle gives ``motion``."""
        d = self.direction(bone)
        side = bone.name[-2:] if bone.name.endswith(("_l", "_r")) else ""
        if motion == "twist":
            return d
        if motion == "abduct":
            outward = -self.left if side == "_r" else self.left
            axis = _cross(d, outward)
            return axis.normalized() if axis.length >= _DEGENERATE else _cross(d, self.up).normalized()
        if motion == "tilt":
            axis = _cross(d, self.left)
            return axis.normalized() if axis.length >= _DEGENERATE else self.forward.copy()
        if motion == "curl":
            palm = self.palm(side) if side else None
            axis = _cross(d, self._across(bone, side, palm)) if palm is not None else Vector()
            if axis.length >= _DEGENERATE:
                return axis.normalized()
        return self.flex_axis(bone)


def _bone_rotation(pose_name: str, bone: str, value: object) -> BoneRotation:
    """``value`` checked: three Euler angles, or a motion and its angle."""
    if isinstance(value, (list, tuple)):
        items = cast("Sequence[object]", value)
        if (len(items) == 2 and isinstance(items[0], str) and isinstance(items[1], (int, float))
                and not isinstance(items[1], bool) and finite(items[1])):
            if items[0] not in MOTIONS:
                raise ValueError(f"pose {pose_name!r}, bone {bone!r}: unknown motion {items[0]!r}; "
                                 f"motions: {', '.join(MOTIONS)}")
            return (items[0], float(items[1]))
        if len(items) == 3 and all(isinstance(a, (int, float)) and not isinstance(a, bool) and finite(a)
                                   for a in items):
            x, y, z = (float(cast("float", a)) for a in items)
            return (x, y, z)
    raise ValueError(f"pose {pose_name!r}, bone {bone!r}: expected Euler angles (x, y, z) in degrees or "
                     f"(motion, degrees), not {value!r}")


@returns(dynamic=True)
def resolve_pose(armature_obj: bpy.types.Object, pose: Mapping[str, BoneRotation]) -> dict[str, tuple[float, float, float]]:
    """
    A pose's bone rotations as local Euler XYZ angles in degrees (the rotation from the rest pose
    in each bone's own axes, as ``check_deformation`` sets them): Euler angles are kept, and
    anatomical motions (``MOTIONS``) are resolved on the rig's rest skeleton.

    :raises TypeError: For a non-armature.
    :raises ValueError: For unknown bones or bad rotations.
    """
    data = _armature(armature_obj)
    skeleton = _Skeleton(data)
    resolved: dict[str, tuple[float, float, float]] = {}
    for name, value in pose.items():
        bone = data.bones.get(name)
        if bone is None:
            raise ValueError(f"{armature_obj.name!r} has no bone {name!r}")
        rotation = _bone_rotation("", name, value)
        if len(rotation) == 3:
            resolved[name] = rotation
            continue
        motion, degrees = rotation
        turn = Matrix.Rotation(math.radians(degrees), 3, skeleton.axis(bone, motion).to_tuple())
        frame = bone.matrix_local.to_3x3().normalized()
        euler = (frame.transposed() @ turn @ frame).to_euler('XYZ')
        resolved[name] = (math.degrees(euler.x), math.degrees(euler.y), math.degrees(euler.z))
    return resolved


def _rotations(pose: Mapping[str, tuple[float, float, float]]) -> dict[str, Matrix]:
    return {b: Euler(tuple(math.radians(a) for a in xyz), 'XYZ').to_matrix() for b, xyz in pose.items()}


def _self_intersections(mesh: bpy.types.Mesh, co: Array) -> int:
    probe = mesh.copy()
    assert probe is not None
    try:
        probe.vertices.foreach_set("co", co.reshape(-1))
        probe.update()
        return int(_agent.mesh_health(probe, self_intersections=True)["self_intersections"]["pairs"])
    finally:
        bpy.data.meshes.remove(probe)


@returns("poses", "worst_pose", "max_error", nested={"poses.*": (
    "max_stretch", "p95_stretch", "p99_stretch", "min_stretch", "overstretched_edges", "crushed_edges",
    "collapsed_faces", "self_intersection_pairs", "new_intersections", "worst_verts", "max_error")})
def check_deformation(
    mesh_obj: bpy.types.Object,
    armature_obj: bpy.types.Object,
    poses: Mapping[str, Mapping[str, BoneRotation]] = ROM_HUMANOID,
    *,
    stretch_limit: float = 1.6,
    compress_limit: float = 0.5,
) -> dict[str, Any]:
    """
    Pose the armature through ``poses`` and measure how the skinned mesh deforms.

    Each pose sets the listed bones' rotations from the rest pose (local Euler XYZ angles in
    degrees, or anatomical motions resolved on the rig: see ``MOTIONS`` and ``resolve_pose``), as
    forward kinematics: IK constraints, constraints that make a bone follow a non-deform bone (a
    control) and the posed bones' own constraints are muted; others (such as twist bones
    following their limb) stay. Only the Armature modifier for this armature is evaluated. The
    armature's pose, constraints and the mesh's modifiers are restored afterwards.

    Per vertex, the error is the worst incident edge's length change as a fraction of its limit
    (1.0: an edge at ``stretch_limit`` or ``compress_limit``; log scale). The worst over all poses
    is written to the float point attribute ``agent_deform_error`` (for ``snapshot``'s
    ATTRIBUTE mode).

    :return: ``{"poses": {name: {"max_stretch", "p95_stretch", "p99_stretch", "min_stretch",
        "overstretched_edges", "crushed_edges", "collapsed_faces", "self_intersection_pairs",
        "new_intersections", "worst_verts", "max_error"}}, "worst_pose", "max_error"}``.
        Stretch is posed over rest edge length; ``collapsed_faces`` counts faces whose area fell below
        ``compress_limit`` squared of their rest area; ``new_intersections`` is how many more
        intersecting face pairs the pose has than the rest pose; ``worst_verts`` lists the ten
        vertices with the largest error.
    :raises TypeError: If the objects are not a mesh and an armature.
    :raises ValueError: For limits out of range, unknown bones or bad rotations in a pose, or a
        mesh the armature does not deform.
    """
    mesh = _mesh(mesh_obj)
    data = _armature(armature_obj)
    if not (stretch_limit > 1.0 and 0.0 < compress_limit < 1.0):
        raise ValueError(f"need stretch_limit > 1 and 0 < compress_limit < 1, not {stretch_limit}, {compress_limit}")
    resolved: dict[str, dict[str, tuple[float, float, float]]] = {}
    for pose_name, rotations in poses.items():
        unknown = [b for b in rotations if b not in data.bones]
        if unknown:
            raise ValueError(f"pose {pose_name!r}: {armature_obj.name!r} has no bones {', '.join(unknown)}")
        checked = {bone: _bone_rotation(pose_name, bone, value) for bone, value in rotations.items()}
        resolved[pose_name] = resolve_pose(armature_obj, checked)
    if not any(isinstance(m, bpy.types.ArmatureModifier) and m.object == armature_obj for m in mesh_obj.modifiers):
        raise ValueError(f"{mesh_obj.name!r} has no Armature modifier using {armature_obj.name!r}")

    edges = _edges(mesh)
    mesh.calc_loop_triangles()
    tris = np.zeros(len(mesh.loop_triangles) * 3, dtype=np.int32)
    mesh.loop_triangles.foreach_get("vertices", tris)
    tris = tris.reshape(-1, 3)
    faces = np.zeros(len(mesh.loop_triangles), dtype=np.int32)
    mesh.loop_triangles.foreach_get("polygon_index", faces)

    def edge_lengths(co: Array) -> Array:
        return np.linalg.norm(co[edges[:, 0]] - co[edges[:, 1]], axis=1)

    def face_areas(co: Array) -> Array:
        a, b, c = co[tris[:, 0]], co[tris[:, 1]], co[tris[:, 2]]
        area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
        return np.bincount(faces, weights=area, minlength=len(mesh.polygons))

    worst = np.zeros(len(mesh.vertices))
    results: dict[str, dict[str, Any]] = {}
    with posing(armature_obj, mesh_obj) as apply:
        apply({})
        rest = evaluated_positions(mesh_obj)
        rest_lengths = edge_lengths(rest)
        rest_areas = face_areas(rest)
        rest_pairs = _self_intersections(mesh, rest)
        usable = rest_lengths > 1e-9
        for pose_name, rotations in resolved.items():
            apply(_rotations(rotations))
            co = evaluated_positions(mesh_obj)
            ratio = np.ones(len(edges))
            ratio[usable] = edge_lengths(co)[usable] / rest_lengths[usable]
            error_edge = np.maximum(np.log(np.maximum(ratio, 1e-12)) / math.log(stretch_limit),
                                    np.log(np.maximum(ratio, 1e-12)) / math.log(compress_limit))
            error = np.zeros(len(mesh.vertices))
            np.maximum.at(error, edges[:, 0], error_edge)
            np.maximum.at(error, edges[:, 1], error_edge)
            worst = np.maximum(worst, error)
            areas = face_areas(co)
            pairs = _self_intersections(mesh, co)
            results[pose_name] = {
                "max_stretch": float(ratio.max()) if len(ratio) else 1.0,
                "p95_stretch": float(np.percentile(ratio, 95.0)) if len(ratio) else 1.0,
                "p99_stretch": float(np.percentile(ratio, 99.0)) if len(ratio) else 1.0,
                "min_stretch": float(ratio.min()) if len(ratio) else 1.0,
                "overstretched_edges": int((ratio > stretch_limit).sum()),
                "crushed_edges": int((ratio < compress_limit).sum()),
                "collapsed_faces": int(((rest_areas > 0.0) & (areas < compress_limit**2 * rest_areas)).sum()),
                "self_intersection_pairs": pairs,
                "new_intersections": max(0, pairs - rest_pairs),
                "worst_verts": np.argsort(-error)[:10].tolist(),
                "max_error": float(error.max()) if len(error) else 0.0,
            }

    attribute = mesh.attributes.get(ERROR_ATTRIBUTE)
    if attribute is not None and (attribute.domain != 'POINT' or attribute.data_type != 'FLOAT'):
        mesh.attributes.remove(attribute)
        attribute = None
    if attribute is None:
        attribute = mesh.attributes.new(ERROR_ATTRIBUTE, 'FLOAT', 'POINT')
    assert isinstance(attribute, bpy.types.FloatAttribute)
    attribute.data.foreach_set("value", worst.astype(np.float32))
    worst_pose = max(results, key=lambda n: results[n]["max_error"]) if results else None
    return {"poses": results, "worst_pose": worst_pose, "max_error": float(worst.max()) if len(worst) else 0.0}
