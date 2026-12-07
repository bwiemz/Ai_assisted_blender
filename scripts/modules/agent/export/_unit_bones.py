# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
A skeleton in an FBX file in the file's own units with scale 1 on its armature node and every bone
(``export_asset(unit_bones=True)``).

Blender's FBX exporter writes a rig's bones in Blender units under an armature node scaled by the
unit scale (UE5: 100, centimetres per metre). Unreal drops that node and keeps its scale on the
root bone, and its IK retargeter strips bone scale: a skeleton retargeted from such a root comes
out at 1/100 of its size. ``scaled`` has the exporter write the same skeleton with the node's scale
moved into the bones' translations instead, so each bone keeps its place in the file's scene
while every node of the skeleton has scale 1. The scene is not touched: only what the exporter
writes changes, and only within the block.

It wraps the exporter's ``ObjectWrapper.fbx_object_matrix``, which every node transform it writes
(rest pose, bind pose, skin clusters, baked animation) comes from. A node's frame is scaled by
``k``: its global transform ``G`` becomes ``G K⁻¹`` (``K`` the uniform scale ``k``), so a
transform relative to its parent ``L`` becomes ``K_p L K⁻¹`` (``K_p``: ``K`` if the parent is the
armature node or one of its bones, else 1). For the armature node that removes its scale; for a
bone (uniform scale commutes with rotation) it multiplies its translation by ``k``; for an object
parented to the skeleton it scales its place to the parent's new frame. Meshes the armature
deforms are written in global space and keep theirs.
"""

from __future__ import annotations

import contextlib
import importlib
from collections.abc import Generator
from typing import Any

import bpy
from mathutils import Matrix

from .._numbers import finite

__all__ = ("scaled",)

#: The exporter's object wrapper module (Blender's bundled FBX add-on).
_FBX_UTILS = "io_scene_fbx.fbx_utils"


@contextlib.contextmanager
def scaled(armature: bpy.types.Object, scale: float) -> Generator[None]:
    """
    For the block, Blender's FBX exporter writes ``armature`` with the scale ``scale`` (its node's:
    the unit scale times the rig's own uniform one) moved from its node into its bones'
    translations. The exporter is put back afterwards, when the block raises too.

    :param armature: The armature object written in the block.
    :param scale: Its node's uniform scale in the file as the exporter would write it.
    :raises ValueError: When ``scale`` is not a positive finite number.
    """
    if not finite(scale) or scale <= 0.0:
        raise ValueError(f"scale must be a positive number, not {scale!r}")
    wrapper: Any = importlib.import_module(_FBX_UTILS).ObjectWrapper
    original = wrapper.fbx_object_matrix
    frame, unframe = Matrix.Scale(scale, 4), Matrix.Scale(1.0 / scale, 4)

    def ours(node: Any) -> bool:
        """``node`` (an exporter wrapper or None) is the armature or one of its bones."""
        if node is None:
            return False
        tag = node._tag  # the exporter's kind of node: 'OB', 'DP' (an instance) or 'BO' (a bone of _ref)
        return (tag == 'OB' and node.bdata == armature) or (tag == 'BO' and node._ref == armature)

    def fbx_object_matrix(self: Any, scene_data: Any, rest: bool = False, local_space: bool = False,
                          global_space: bool = False) -> Matrix:
        matrix: Matrix = original(self, scene_data, rest=rest, local_space=local_space, global_space=global_space)
        own = ours(self)
        # Where the exporter returns a global transform (fbx_object_matrix's own test).
        tag = self._tag
        is_global = ((not local_space and (global_space or not (tag in {'DP', 'BO'}
                                                                or self.has_valid_parent(scene_data.objects))))
                     or self.parented_to_armature)
        if not is_global and ours(self.parent):
            matrix = frame @ matrix
        return matrix @ unframe if own else matrix

    wrapper.fbx_object_matrix = fbx_object_matrix
    try:
        yield
    finally:
        wrapper.fbx_object_matrix = original
