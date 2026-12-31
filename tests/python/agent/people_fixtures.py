# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# unittest sets attributes up in setUp, not __init__:
# pyright: reportUninitializedInstanceVariable=false

"""
A stage for ``agent.people``: a floor, and Anna and Ben, who are made once for each file of tests. And how to see where
somebody's bones are in a frame.
"""

from __future__ import annotations

__all__ = ("OnStage", "bone", "copied", "cube", "delete", "furniture", "place")

import math
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import cast, override

import bpy
import numpy as np
from agent import create
from agent.mocap import character
from mathutils import Vector
from speaker_fixtures import WithSpeaker


def _scene() -> bpy.types.Scene:
    scene = bpy.context.scene
    assert scene is not None
    return scene


def cube(name: str, size: Sequence[float], at: Sequence[float]) -> bpy.types.Object:
    """A box with its middle at a place."""
    corners = [(size[0] * x, size[1] * y, size[2] * z) for x in (-0.5, 0.5) for y in (-0.5, 0.5) for z in (-0.5, 0.5)]
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(corners, [], [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)])
    obj = bpy.data.objects.new(name, mesh)
    obj.location = at
    _scene().collection.objects.link(obj)
    return obj


def furniture(kind: str, at: Sequence[float], turn: float = 0.0) -> bpy.types.Object:
    """A piece of furniture, turned by so many degrees."""
    obj = bpy.data.objects[create.make('FURNITURE', {'kind': kind}, at=at)["object"]]
    obj.rotation_euler.z = math.radians(turn)
    return obj


def copied(rig: bpy.types.Object, name: str, at: Sequence[float]) -> bpy.types.Object:
    """Another person like this one."""
    new: dict[bpy.types.Object, bpy.types.Object] = {}
    for obj in [rig, *rig.children_recursive]:
        copy = cast("bpy.types.Object", obj.copy())
        if obj.data is not None:
            copy.data = obj.data.copy()
        _scene().collection.objects.link(copy)
        new[obj] = copy
    for obj, copy in new.items():
        if obj.parent in new:
            copy.parent, inverse = new[obj.parent], obj.matrix_parent_inverse.copy()
            copy.matrix_parent_inverse = inverse
        for modifier in copy.modifiers:
            if isinstance(modifier, bpy.types.ArmatureModifier):
                modifier.object = new[rig]
    other = new[rig]
    other.name, other.location = name, at
    return other


def delete(rig: bpy.types.Object) -> None:
    """Delete a person as Blender's Delete does: what points to them keeps them in the file."""
    for obj in bpy.context.view_layer.objects:
        obj.select_set(obj == rig or obj in rig.children_recursive)
    _ = bpy.ops.object.delete()


def bone(rig: bpy.types.Object, slot: str) -> str:
    """A person's bone, by the name ``agent`` has for it: ``hips``, ``head``, ``hand_r``."""
    name = character.characterize(rig).bone(slot)
    assert name is not None
    return name


def place(rig: bpy.types.Object, slot: str, frame: float, *, tail: bool = False) -> Vector:
    """Where one of a person's bones is in the world in a frame."""
    _scene().frame_set(int(frame), subframe=frame - int(frame))
    found = rig.evaluated_get(bpy.context.evaluated_depsgraph_get())
    assert found.pose is not None
    held = found.pose.bones[bone(rig, slot)]
    return found.matrix_world @ (held.tail if tail else held.head)


class OnStage(WithSpeaker):
    """Tests with Anna and Ben on a floor of 12 by 12 metres, he 3 m to her left and turned to her."""

    file: Path

    @classmethod
    @override
    def setUpClass(cls) -> None:
        super().setUpClass()
        folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        cls.addClassCleanup(folder.cleanup)
        cls.file = Path(folder.name) / "stage.blend"
        bpy.ops.wm.read_factory_settings(use_empty=True)
        made = bpy.data.objects[create.make('CHARACTER', {'style': 'ANIME'})["object"]]
        rig = made if made.type == 'ARMATURE' else made.find_armature() or made.parent
        assert rig is not None
        rig.name = "Anna"
        copied(rig, "Ben", (3.0, 0.0, 0.0)).rotation_euler.z = -math.pi / 2
        _ = cube("Floor", (12.0, 12.0, 0.1), (0.0, 0.0, -0.05))
        bpy.ops.wm.save_as_mainfile(filepath=str(cls.file))

    @override
    def setUp(self) -> None:
        super().setUp()
        bpy.ops.wm.open_mainfile(filepath=str(self.file))
        self.anna: bpy.types.Object = bpy.data.objects["Anna"]
        self.ben: bpy.types.Object = bpy.data.objects["Ben"]

    def near(self, found: Vector, wanted: Sequence[float], within: float, axes: str = "xyz") -> None:
        """That a place is where it should be, on these axes."""
        picked = ["xyz".index(axis) for axis in axes]
        apart = float(np.linalg.norm([found[k] - wanted[n if len(wanted) == len(axes) else k] for n, k in enumerate(picked)]))
        self.assertLess(apart, within, f"{tuple(round(v, 3) for v in found)} is not at {tuple(wanted)}")
