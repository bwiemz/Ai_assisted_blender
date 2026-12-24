# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Posing a skinned mesh for measurement (``agent.skin``) and corrective shapes (``agent.rig.rbf``):
forward-kinematics poses with the control layer cut, only the armature deforming, and
everything put back exactly afterwards.
"""

from __future__ import annotations

from collections.abc import Callable, Generator, Mapping
from contextlib import contextmanager

import bpy
import numpy as np
import numpy.typing as npt
from mathutils import Matrix

__all__ = ("evaluated_normals", "evaluated_positions", "posing")

#: Bone name -> local rotation (3x3) from the rest pose.
Rotations = Mapping[str, Matrix]


def _armature(obj: bpy.types.Object) -> bpy.types.Armature:
    if not isinstance(obj.data, bpy.types.Armature):
        raise TypeError(f"{obj.name!r} is not an armature object (type {obj.type})")
    return obj.data


def _follows_control(constraint: bpy.types.Constraint, armature_obj: bpy.types.Object, deform: set[str]) -> bool:
    """Whether a constraint makes its bone follow one of the armature's non-deform bones (an IK
    target, a control), rather than another deform bone (as twist bones follow a limb)."""
    subtarget = getattr(constraint, "subtarget", "")
    return getattr(constraint, "target", None) == armature_obj and bool(subtarget) and subtarget not in deform


@contextmanager
def posing(armature_obj: bpy.types.Object, mesh_obj: bpy.types.Object | None) -> Generator[Callable[[Rotations], None]]:
    """
    Pose ``armature_obj`` freely and evaluate only its deformation of ``mesh_obj``.

    Yields ``pose(rotations)``, which sets the listed bones' local rotations from the rest pose
    and every other bone to rest, as forward kinematics: IK constraints, constraints making a
    bone follow a non-deform bone (a control) and the posed bones' own constraints are muted;
    others (such as twist bones following their limb) keep their state. While posing, the
    armature is in Pose Position and the mesh's other modifiers are hidden (with ``mesh_obj``
    None, as for pictures, no modifier is touched). Afterwards the pose channels, constraint
    mutes, modifier visibility and pose position are restored exactly.

    :raises TypeError: If ``armature_obj`` is not an armature.
    :raises ValueError: If the armature has no pose (it is not in the view layer).
    """
    data = _armature(armature_obj)
    if armature_obj.pose is None:
        bpy.context.view_layer.update()  # A new armature object has its pose once evaluated.
    pose = armature_obj.pose
    if pose is None:
        raise ValueError(f"{armature_obj.name!r} has no pose (is it in the view layer?)")
    # The channels themselves: a matrix written back is decomposed again, not bit for bit.
    saved = {pb.name: (pb.location.copy(), pb.rotation_quaternion.copy(), pb.rotation_euler.copy(),
                       pb.scale.copy()) for pb in pose.bones}
    axis_angles = np.zeros(len(pose.bones) * 4, dtype=np.float32)
    pose.bones.foreach_get("rotation_axis_angle", axis_angles)
    mutes = {(pb.name, c.name): c.mute for pb in pose.bones for c in pb.constraints}
    shown = {m.name: m.show_viewport for m in mesh_obj.modifiers} if mesh_obj is not None else {}
    position = data.pose_position
    deform = {b.name for b in data.bones if b.use_deform}

    def apply(rotations: Rotations) -> None:
        for pb in pose.bones:
            posed = pb.name in rotations
            for c in pb.constraints:
                off = posed or c.type == 'IK' or _follows_control(c, armature_obj, deform)
                c.mute = True if off else mutes[(pb.name, c.name)]
            # Through the matrix, so whatever the bone's rotation mode.
            pb.matrix_basis = rotations[pb.name].to_4x4() if posed else Matrix.Identity(4)
        bpy.context.view_layer.update()

    try:
        # Only the armature deforms: other modifiers could change the vertex count.
        for m in mesh_obj.modifiers if mesh_obj is not None else ():
            if not (isinstance(m, bpy.types.ArmatureModifier) and m.object == armature_obj):
                m.show_viewport = False
        data.pose_position = 'POSE'
        yield apply
    finally:
        for pb in pose.bones:
            pb.location, pb.rotation_quaternion, pb.rotation_euler, pb.scale = saved[pb.name]
            for c in pb.constraints:
                c.mute = mutes[(pb.name, c.name)]
        pose.bones.foreach_set("rotation_axis_angle", axis_angles)
        for m in mesh_obj.modifiers if mesh_obj is not None else ():
            m.show_viewport = shown[m.name]
        data.pose_position = position
        bpy.context.view_layer.update()


def evaluated_positions(mesh_obj: bpy.types.Object, *, world: bool = False) -> npt.NDArray[np.float64]:
    """The evaluated mesh's vertex positions (V, 3), in its object's space or in world space."""
    depsgraph = bpy.context.evaluated_depsgraph_get()
    evaluated = mesh_obj.evaluated_get(depsgraph)
    mesh = evaluated.to_mesh()
    try:
        if mesh is None:
            raise ValueError(f"{mesh_obj.name!r} has no evaluated mesh")
        co = np.zeros(len(mesh.vertices) * 3)
        mesh.vertices.foreach_get("co", co)
    finally:
        evaluated.to_mesh_clear()
    co = co.reshape(-1, 3)
    if world:
        m = np.array(mesh_obj.matrix_world)
        co = co @ m[:3, :3].T + m[:3, 3]
    return co


def evaluated_normals(mesh_obj: bpy.types.Object, *, world: bool = False) -> npt.NDArray[np.float64]:
    """The evaluated mesh's unit vertex normals (V, 3), in its object's space or in world space."""
    depsgraph = bpy.context.evaluated_depsgraph_get()
    evaluated = mesh_obj.evaluated_get(depsgraph)
    mesh = evaluated.to_mesh()
    try:
        if mesh is None:
            raise ValueError(f"{mesh_obj.name!r} has no evaluated mesh")
        normals = np.zeros(len(mesh.vertices) * 3)
        mesh.vertex_normals.foreach_get("vector", normals)
    finally:
        evaluated.to_mesh_clear()
    normals = normals.reshape(-1, 3)
    if world:
        # Normals transform by the inverse transpose.
        normals = normals @ np.linalg.inv(np.array(mesh_obj.matrix_world)[:3, :3])
        length = np.linalg.norm(normals, axis=1, keepdims=True)
        normals = np.divide(normals, length, out=np.zeros_like(normals), where=length > 0.0)
    return normals
