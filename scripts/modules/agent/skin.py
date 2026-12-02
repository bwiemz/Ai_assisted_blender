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
from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager
from typing import Any

import _agent
import bpy
import numpy as np
import numpy.typing as npt
from mathutils import Euler, Matrix

__all__ = (
    "ROM_HUMANOID",
    "bind",
    "check_deformation",
    "check_weights",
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


def _bone_axes(bone: bpy.types.Bone) -> tuple[Array, Array]:
    return np.array(bone.head_local.to_tuple()), np.array(bone.tail_local.to_tuple())


# ---------------------------------------------------------------------------------------------
# Binding

def _twist_bones(limb: bpy.types.Bone) -> list[tuple[float, str]]:
    """Twist bones of ``limb``: deform children starting inside it (not at either end, where the
    next bone of a chain starts) and lying along it, as (fraction along it, name)."""
    head, tail = _bone_axes(limb)
    axis = tail - head
    length = float(np.linalg.norm(axis))
    found: list[tuple[float, str]] = []
    for child in limb.children:
        if not child.use_deform:
            continue
        c_head, c_tail = _bone_axes(child)
        f = float((c_head - head) @ axis) / (length * length)
        off_axis = float(np.linalg.norm((c_head - head) - f * axis))
        direction = (c_tail - c_head) / max(float(np.linalg.norm(c_tail - c_head)), 1e-12)
        if 0.02 < f < 0.98 and off_axis < 0.01 * length and float(direction @ axis) / length > 0.99:
            found.append((f, child.name))
    return sorted(found)


def _counters_parent(armature: bpy.types.Object, twist: str, limb: str) -> bool:
    """Whether a twist bone counters its limb's twist (copies the limb's rotation, inverted, as
    upper-arm and thigh twist bones do) rather than following a bone further down."""
    pose = armature.pose
    if pose is None or twist not in pose.bones:
        return False
    return any(isinstance(c, bpy.types.CopyRotationConstraint) and c.subtarget == limb
               for c in pose.bones[twist].constraints)


def _share_twist(weights: Array, co: Array, names: list[str], armature: bpy.types.Object,
                 layout: Mapping[str, list[tuple[float, str]]], max_influences: int) -> tuple[Array, list[str]]:
    """Hand each limb bone's weight on to its twist bones by where the vertex lies along it."""
    data = _armature(armature)
    all_names = names + [name for twists in layout.values() for _f, name in twists]
    result = np.zeros((len(weights), len(all_names)))
    result[:, :len(names)] = weights
    column = {name: i for i, name in enumerate(all_names)}
    for limb_name, twists in layout.items():
        head, tail = _bone_axes(data.bones[limb_name])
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

    :param bones: Bones to bind. By default every deform bone, except those lying wholly outside
        the mesh's volume (such as a game rig's root bone on the ground between the feet), which
        get no weight. Listed bones outside the volume are bound from their nearest voxels.
    :param resolution: Voxels along the mesh's longest side.
    :param falloff: Inverse-distance exponent (higher: stiffer, sharper joints).
    :param max_influences: Bones per vertex.
    :param twist_share: Bind limbs without their twist bones (deform children lying along them),
        then hand each limb's weight on to them by where the vertex lies along the limb, so
        twisting spreads along it.
    :return: ``{"bones", "twist_bones", "outside_bones", "vertices", "unreached_vertices",
        "max_influences"}``: ``bones`` were bound by distance and ``twist_bones`` by sharing;
        ``outside_bones`` lie outside the volume (left unweighted by default);
        ``unreached_vertices`` counts vertices no bone reached through the volume (parts
        outside it, such as a separate sleeve), which use straight-line distances instead.
    :raises TypeError: If the objects are not a mesh and an armature.
    :raises ValueError: For unknown bones, no bones, a mesh in Edit mode, or bad parameters.
    """
    mesh = _mesh(mesh_obj)
    data = _armature(armature_obj)
    if mesh_obj.mode == 'EDIT':
        raise ValueError(f"{mesh_obj.name!r} is in Edit mode")
    names = [b.name for b in data.bones if b.use_deform] if bones is None else list(bones)
    unknown = [n for n in names if n not in data.bones]
    if unknown:
        raise ValueError(f"{armature_obj.name!r} has no bones {', '.join(unknown)}")
    if not names:
        raise ValueError("no bones to bind")
    layout: dict[str, list[tuple[float, str]]] = {}
    if twist_share:
        for name in names:
            twists = [(f, t) for f, t in _twist_bones(data.bones[name]) if t in names]
            if twists:
                layout[name] = twists
        twist_names = {t for twists in layout.values() for _f, t in twists}
        names = [n for n in names if n not in twist_names]

    # Bone segments in the mesh's space.
    to_mesh = mesh_obj.matrix_world.inverted() @ armature_obj.matrix_world
    segments = np.array([(to_mesh @ data.bones[n].head_local).to_tuple() + (to_mesh @ data.bones[n].tail_local).to_tuple()
                         for n in names], dtype=np.float32)
    raw, unreached, outside = _agent.voxel_bind(mesh, segments.reshape(-1), resolution=resolution,
                                                falloff=falloff, max_influences=max_influences,
                                                skip_outside=bones is None)
    weights = np.frombuffer(raw, dtype=np.float32).reshape(len(mesh.vertices), len(names)).astype(np.float64)
    all_names = names
    if layout:
        # In the armature's space, where the limbs are.
        co = _positions(mesh) @ np.array(to_mesh.inverted().to_3x3()).T + np.array(to_mesh.inverted().translation)
        weights, all_names = _share_twist(weights, co, names, armature_obj, layout, max_influences)

    for k, name in enumerate(all_names):
        column = weights[:, k]
        group = mesh_obj.vertex_groups.get(name)
        if group is None:
            if not column.any():
                continue
            group = mesh_obj.vertex_groups.new(name=name)
        else:
            group.remove(list(range(len(mesh.vertices))))
        for v in np.flatnonzero(column > 0.0).tolist():
            group.add([v], float(column[v]), 'REPLACE')

    modifier = next((m for m in mesh_obj.modifiers
                     if isinstance(m, bpy.types.ArmatureModifier) and m.object == armature_obj), None)
    if modifier is None:
        modifier = mesh_obj.modifiers.new("Armature", 'ARMATURE')
        assert isinstance(modifier, bpy.types.ArmatureModifier)
        modifier.object = armature_obj
        mesh_obj.modifiers.move(len(mesh_obj.modifiers) - 1, 0)
    if mesh_obj.parent != armature_obj:
        world = mesh_obj.matrix_world.copy()
        mesh_obj.parent = armature_obj
        mesh_obj.parent_type = 'OBJECT'
        mesh_obj.matrix_parent_inverse = armature_obj.matrix_world.inverted()
        mesh_obj.matrix_world = world
    return {
        "bones": names,
        "twist_bones": [t for twists in layout.values() for _f, t in twists],
        "outside_bones": [names[i] for i in outside],
        "vertices": len(mesh.vertices),
        "unreached_vertices": int(unreached),
        "max_influences": max_influences,
    }


# ---------------------------------------------------------------------------------------------
# Weight checks

def _weight_matrix(mesh_obj: bpy.types.Object, names: Sequence[str]) -> Array:
    """Vertex x bone weights of the vertex groups named ``names`` (0 where absent)."""
    mesh = _mesh(mesh_obj)
    column = {g.index: names.index(g.name) for g in mesh_obj.vertex_groups if g.name in names}
    weights = np.zeros((len(mesh.vertices), len(names)))
    for v in mesh.vertices:
        for element in v.groups:
            k = column.get(element.group)
            if k is not None:
                weights[v.index, k] = element.weight
    return weights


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

def _sides(pose: Mapping[str, tuple[float, float, float]],
           mirror: tuple[float, float, float] = (1.0, 1.0, -1.0)) -> dict[str, tuple[float, float, float]]:
    """``_l`` rotations, plus their ``_r`` mirror (``mirror`` scales each Euler angle)."""
    result = dict(pose)
    for name, (x, y, z) in pose.items():
        if name.endswith("_l"):
            result[name[:-2] + "_r"] = (x * mirror[0], y * mirror[1], z * mirror[2])
    return result


def _fingers(curl: float) -> dict[str, tuple[float, float, float]]:
    pose = {f"{f}_{k:02d}_l": (-curl, 0.0, 0.0) for f in ("index", "middle", "ring", "pinky") for k in (1, 2, 3)}
    pose.update({"thumb_02_l": (-0.5 * curl, 0.0, 0.0), "thumb_03_l": (-0.5 * curl, 0.0, 0.0)})
    return _sides(pose)


#: Range-of-motion test poses for ``build_rig``'s UE skeleton: pose -> bone -> local Euler XYZ
#: rotation in degrees. ``build_rig``'s conventions: X is each bone's main hinge (positive X
#: swings the arm back, the thigh and spine forward, the shin forward, the hand and fingers to
#: the back of the hand); on the arms Z swings the left arm down (the right arm up).
ROM_HUMANOID: dict[str, dict[str, tuple[float, float, float]]] = {
    "arms_up": _sides({"upperarm_l": (0.0, 0.0, -90.0)}),
    "arms_forward": _sides({"upperarm_l": (-90.0, 0.0, 0.0)}),
    "arms_down": _sides({"upperarm_l": (0.0, 0.0, 40.0)}),
    "elbow_bend_140": _sides({"lowerarm_l": (-140.0, 0.0, 0.0)}),
    "wrist_bend_70": _sides({"hand_l": (-70.0, 0.0, 0.0)}),
    "knee_bend_140": _sides({"calf_l": (-140.0, 0.0, 0.0)}),
    "hip_flex_90": _sides({"thigh_l": (90.0, 0.0, 0.0)}),
    "hip_abduct_45": _sides({"thigh_l": (0.0, 0.0, 45.0)}),
    "spine_twist_45": {f"spine_{i:02d}": (0.0, 9.0, 0.0) for i in range(1, 6)},
    "spine_bend_30": {f"spine_{i:02d}": (6.0, 0.0, 0.0) for i in range(1, 6)},
    "neck_turn_70": {"neck_01": (0.0, 20.0, 0.0), "neck_02": (0.0, 20.0, 0.0), "head": (0.0, 30.0, 0.0)},
    "neck_tilt_30": {"neck_01": (0.0, 0.0, 10.0), "neck_02": (0.0, 0.0, 10.0), "head": (0.0, 0.0, 10.0)},
    "finger_curl_90": _fingers(90.0),
    "squat": _sides({"thigh_l": (100.0, 0.0, 0.0), "calf_l": (-120.0, 0.0, 0.0), "foot_l": (20.0, 0.0, 0.0)}),
}


@contextmanager
def _posing(armature_obj: bpy.types.Object, mesh_obj: bpy.types.Object) -> Generator[dict[tuple[str, str], bool]]:
    """Evaluate only the armature's deformation of the mesh, in Pose Position; afterwards put back
    the pose, constraint mutes, the mesh's modifiers and the pose position. Yields the constraint
    mutes as they were, by (bone, constraint)."""
    pose = armature_obj.pose
    assert pose is not None
    # The channels themselves: a matrix written back is decomposed again, not bit for bit.
    saved = {pb.name: (pb.location.copy(), pb.rotation_quaternion.copy(), pb.rotation_euler.copy(),
                       pb.scale.copy()) for pb in pose.bones}
    axis_angles = np.zeros(len(pose.bones) * 4, dtype=np.float32)
    pose.bones.foreach_get("rotation_axis_angle", axis_angles)
    mutes = {(pb.name, c.name): c.mute for pb in pose.bones for c in pb.constraints}
    shown = {m.name: m.show_viewport for m in mesh_obj.modifiers}
    position = _armature(armature_obj).pose_position
    try:
        # Only the armature deforms: later modifiers could change the vertex count.
        for m in mesh_obj.modifiers:
            if not (isinstance(m, bpy.types.ArmatureModifier) and m.object == armature_obj):
                m.show_viewport = False
        _armature(armature_obj).pose_position = 'POSE'
        yield mutes
    finally:
        for pb in pose.bones:
            pb.location, pb.rotation_quaternion, pb.rotation_euler, pb.scale = saved[pb.name]
            for c in pb.constraints:
                c.mute = mutes[(pb.name, c.name)]
        pose.bones.foreach_set("rotation_axis_angle", axis_angles)
        for m in mesh_obj.modifiers:
            m.show_viewport = shown[m.name]
        _armature(armature_obj).pose_position = position
        bpy.context.view_layer.update()


def _follows_control(constraint: bpy.types.Constraint, armature_obj: bpy.types.Object, deform: set[str]) -> bool:
    """Whether a constraint makes its bone follow one of the armature's non-deform bones (an IK
    target, a control), rather than another deform bone (as twist bones follow a limb)."""
    subtarget = getattr(constraint, "subtarget", "")
    return getattr(constraint, "target", None) == armature_obj and bool(subtarget) and subtarget not in deform


def _apply_pose(armature_obj: bpy.types.Object, rotations: Mapping[str, tuple[float, float, float]],
                mutes: Mapping[tuple[str, str], bool]) -> None:
    pose = armature_obj.pose
    assert pose is not None
    deform = {b.name for b in _armature(armature_obj).bones if b.use_deform}
    for pb in pose.bones:
        posed = pb.name in rotations
        for c in pb.constraints:
            # Posing is forward kinematics: IK, constraints following controls and a posed
            # bone's own constraints would override the rotations.
            off = posed or c.type == 'IK' or _follows_control(c, armature_obj, deform)
            c.mute = True if off else mutes[(pb.name, c.name)]
        if posed:
            x, y, z = (math.radians(a) for a in rotations[pb.name])
            # Through the matrix, so whatever the bone's rotation mode.
            pb.matrix_basis = Euler((x, y, z), 'XYZ').to_matrix().to_4x4()
        else:
            pb.matrix_basis = Matrix.Identity(4)


def _evaluated_positions(mesh_obj: bpy.types.Object) -> Array:
    depsgraph = bpy.context.evaluated_depsgraph_get()
    evaluated = mesh_obj.evaluated_get(depsgraph)
    mesh = evaluated.to_mesh()
    try:
        if mesh is None:
            raise ValueError(f"{mesh_obj.name!r} has no evaluated mesh")
        co = _positions(mesh)
    finally:
        evaluated.to_mesh_clear()
    return co


def _self_intersections(mesh: bpy.types.Mesh, co: Array) -> int:
    probe = mesh.copy()
    assert probe is not None
    try:
        probe.vertices.foreach_set("co", co.reshape(-1))
        probe.update()
        return int(_agent.mesh_health(probe, self_intersections=True)["self_intersections"]["pairs"])
    finally:
        bpy.data.meshes.remove(probe)


def check_deformation(
    mesh_obj: bpy.types.Object,
    armature_obj: bpy.types.Object,
    poses: Mapping[str, Mapping[str, tuple[float, float, float]]] = ROM_HUMANOID,
    *,
    stretch_limit: float = 1.6,
    compress_limit: float = 0.5,
) -> dict[str, Any]:
    """
    Pose the armature through ``poses`` and measure how the skinned mesh deforms.

    Each pose sets the listed bones' local Euler rotations (degrees) from the rest pose, as
    forward kinematics: IK constraints, constraints that make a bone follow a non-deform bone (a
    control) and the posed bones' own constraints are muted; others (such as twist bones
    following their limb) stay. Only the Armature modifier for this armature is evaluated. The
    armature's pose, constraints and the mesh's modifiers are restored afterwards.

    Per vertex, the error is the worst incident edge's length change as a fraction of its limit
    (1.0: an edge at ``stretch_limit`` or ``compress_limit``; log scale). The worst over all poses
    is written to the float point attribute ``agent_deform_error`` (for ``snapshot``'s
    ATTRIBUTE mode).

    :return: ``{"poses": {name: {"max_stretch", "p99_stretch", "min_stretch",
        "overstretched_edges", "crushed_edges", "collapsed_faces", "self_intersection_pairs",
        "new_intersections", "worst_verts"}}, "worst_pose", "max_error"}``. Stretch is posed
        over rest edge length; ``collapsed_faces`` counts faces whose area fell below
        ``compress_limit`` squared of their rest area; ``new_intersections`` is how many more
        intersecting face pairs the pose has than the rest pose; ``worst_verts`` lists the ten
        vertices with the largest error.
    :raises TypeError: If the objects are not a mesh and an armature.
    :raises ValueError: For limits out of range, unknown bones in a pose, or a mesh the
        armature does not deform.
    """
    mesh = _mesh(mesh_obj)
    data = _armature(armature_obj)
    if not (stretch_limit > 1.0 and 0.0 < compress_limit < 1.0):
        raise ValueError(f"need stretch_limit > 1 and 0 < compress_limit < 1, not {stretch_limit}, {compress_limit}")
    for pose_name, rotations in poses.items():
        unknown = [b for b in rotations if b not in data.bones]
        if unknown:
            raise ValueError(f"pose {pose_name!r}: {armature_obj.name!r} has no bones {', '.join(unknown)}")
    if not any(isinstance(m, bpy.types.ArmatureModifier) and m.object == armature_obj for m in mesh_obj.modifiers):
        raise ValueError(f"{mesh_obj.name!r} has no Armature modifier using {armature_obj.name!r}")
    if armature_obj.pose is None:
        bpy.context.view_layer.update()  # A new armature object has its pose once evaluated.
        if armature_obj.pose is None:
            raise ValueError(f"{armature_obj.name!r} has no pose (is it in the view layer?)")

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
    with _posing(armature_obj, mesh_obj) as mutes:
        _apply_pose(armature_obj, {}, mutes)
        bpy.context.view_layer.update()
        rest = _evaluated_positions(mesh_obj)
        if len(rest) != len(mesh.vertices):
            raise ValueError(f"{mesh_obj.name!r}'s modifiers change its vertex count")
        rest_lengths = edge_lengths(rest)
        rest_areas = face_areas(rest)
        rest_pairs = _self_intersections(mesh, rest)
        usable = rest_lengths > 1e-9
        for pose_name, rotations in poses.items():
            _apply_pose(armature_obj, rotations, mutes)
            bpy.context.view_layer.update()
            co = _evaluated_positions(mesh_obj)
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
