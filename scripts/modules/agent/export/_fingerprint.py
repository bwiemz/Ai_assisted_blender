# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# The bpy stubs leave many collection members untyped (foreach_get buffers, attributes).
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Fingerprints of what an export writes, for ``sync`` to write only what changed.

A mesh's has two parts. ``exact`` is a hash of all it holds. But modifiers that share their work out over threads
(Bevel, for one) give UVs that differ in the last bit each time they run, so where ``exact`` differs, ``form`` (a hash
of the faces, names and whole numbers) and ``sketch`` decide: a few sums over each array of the mesh, close to each
other for arrays that are.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, cast

import _agent
import bpy
import numpy as np
import numpy.typing as npt
from mathutils import Matrix

from .. import _file_summary as summary

__all__ = ("Print", "digest", "of_figure", "of_mesh", "open_materials")

#: How each float attribute is read: its property and how many numbers a value has.
_FLOATS: dict[str, tuple[str, int]] = {
    'FLOAT': ("value", 1), 'FLOAT2': ("vector", 2), 'FLOAT_VECTOR': ("vector", 3), 'FLOAT_COLOR': ("color", 4),
    'QUATERNION': ("value", 4), 'FLOAT4X4': ("value", 16),
}
#: What of the arrays Blender keeps under names of its own makes the mesh.
_FACES = (".edge_verts", ".corner_vert", "__offsets")
#: Sums a sketch has of each array, and how far each may be off, in last bits of its largest number.
_SUMS = 4
_BITS = 16.0


def digest(*parts: object) -> str:
    """24 letters and digits standing for ``parts``, by how they print."""
    return hashlib.blake2b("\0".join(repr(part) for part in parts).encode("utf-8", "surrogatepass"),
                           digest_size=12).hexdigest()


@dataclass(frozen=True)
class Print:
    """A fingerprint (see the module)."""

    exact: str
    form: str
    #: Each array's sums, and how far apart they may be, by its name.
    sketch: Mapping[str, Sequence[float]] = field(default_factory=dict[str, Sequence[float]])

    def same(self, other: Print) -> bool:
        """Whether both are of the same content, but for noise in the last bits."""
        if self.exact == other.exact:
            return True
        if self.form != other.form or not self.sketch or self.sketch.keys() != other.sketch.keys():
            return False
        return all(abs(a - b) <= max(mine[-1], other.sketch[name][-1])
                   for name, mine in self.sketch.items()
                   for a, b in zip(mine[:-1], other.sketch[name][:-1], strict=True))

    def joined(self, *more: object) -> Print:
        """This one with ``more`` counted in."""
        return Print(digest(self.exact, *more), digest(self.form, *more), self.sketch)

    def as_dict(self) -> dict[str, Any]:
        """For a file: ``Print(**...)`` reads it."""
        return {"exact": self.exact, "form": self.form, "sketch": {name: list(s) for name, s in self.sketch.items()}}


def _sums(values: npt.NDArray[np.float32]) -> list[float]:
    """``values`` added up ``_SUMS`` times, each with signs of its own drawn for every place in the array, and how far
    noise in its last bits can take such a sum. A single number that changes shows in them all."""
    if not values.size:
        return [0.0] * (_SUMS + 1)
    draw = np.random.default_rng(values.size)
    known = np.nan_to_num(values).astype(np.float64)
    made = [float(np.where(draw.integers(0, 2, values.size, dtype=np.int8) == 1, known, -known).sum())
            for _ in range(_SUMS)]
    largest = float(np.abs(known).max())
    return [*made, _BITS * float(np.finfo(np.float32).eps) * largest * math.sqrt(values.size)]


def of_mesh(data: bpy.types.Mesh, *more: object) -> Print:
    """
    The fingerprint of a mesh: its points, faces, UV maps, colours, normals and every other attribute of its own, with
    ``more`` counted in; not what is selected or hidden, nor what it is called.
    """
    held: dict[str, bytes] = _agent.attribute_hashes(data)
    whole = [(name, held.get(name)) for name in _FACES]
    sketch: dict[str, list[float]] = {}
    smooth: list[tuple[str, bytes | None]] = []
    for attribute in sorted(data.attributes, key=lambda each: each.name):
        name = attribute.name
        if name.startswith("."):
            continue
        read = _FLOATS.get(attribute.data_type)
        if read is None:
            whole.append((name, held.get(name)))
            continue
        smooth.append((name, held.get(name)))
        whole.append((f"{name} {attribute.data_type} {attribute.domain}", None))
        values = cast(Any, attribute).data
        numbers = np.empty(len(values) * read[1], dtype=np.float32)
        if numbers.size:
            values.foreach_get(read[0], numbers)
        sketch[name] = _sums(numbers)
    # Their order is the order a file has them in, and which are active says what an engine reads.
    whole.append((repr([(each.name, each.active_render) for each in data.uv_layers]), None))
    whole.append((repr([each.name for each in data.color_attributes]), None))
    whole.append((repr((data.color_attributes.render_color_index, len(data.vertices), len(data.polygons))), None))
    return Print(digest(whole, smooth, *more), digest(whole, *more), sketch)


def open_materials(data: bpy.types.Mesh) -> set[int]:
    """The material slots some face of which has an edge no other face shares: such a face is seen from behind."""
    if not len(data.polygons):
        return set()

    def read(collection: Any, name: str) -> npt.NDArray[np.int32]:
        out = np.empty(len(collection), dtype=np.int32)
        collection.foreach_get(name, out)
        return out

    edges = read(data.loops, "edge_index")
    alone = np.bincount(edges, minlength=len(data.edges))[edges] == 1
    faces = np.repeat(np.arange(len(data.polygons)), read(data.polygons, "loop_total"))
    return {int(slot) for slot in np.unique(read(data.polygons, "material_index")[faces[alone]])}


def of_figure(armature: bpy.types.Object, meshes: Sequence[bpy.types.Object],
              actions: Sequence[bpy.types.Action], *more: object) -> Print:
    """
    The fingerprint of a skinned asset, with ``more`` counted in: its skeleton, each mesh as it is at rest with its
    weights, shape keys and modifiers, and the actions it plays. Not the pose it happens to be in, nor where it stands.
    """
    made = digest(summary.data_fingerprint(armature.data), _scale(armature),
                  [(mesh.name, summary.object_fingerprint(mesh, place=False), summary.data_fingerprint(mesh.data),
                    _beside(mesh, armature), [group.name for group in mesh.vertex_groups]) for mesh in meshes],
                  [(action.name, summary.data_fingerprint(action), _marks(action)) for action in actions], *more)
    return Print(made, made)


def _scale(obj: bpy.types.Object) -> list[float]:
    return [round(float(each), 5) for each in obj.matrix_world.to_scale()]


def _beside(obj: bpy.types.Object, armature: bpy.types.Object) -> list[float]:
    """Where ``obj`` is on its skeleton; one that a bone carries, with the skeleton at rest."""
    bones = cast(bpy.types.Armature, armature.data).bones
    bone = bones.get(obj.parent_bone) if obj.parent is armature and obj.parent_type == 'BONE' else None
    if bone is not None:
        tail = Matrix.Translation((0.0, bone.length, 0.0))
        at = bone.matrix_local @ tail @ obj.matrix_parent_inverse @ obj.matrix_basis
        return (np.round(np.array(at), 4) + 0.0).ravel().tolist()
    # Plus 0: a nought may come out as -0.0, which prints otherwise.
    return (np.round(np.array(armature.matrix_world.inverted_safe() @ obj.matrix_world), 4) + 0.0).ravel().tolist()


def _marks(action: bpy.types.Action) -> tuple[object, ...]:
    """What of an action is not in its curves: its length, markers and records."""
    return (tuple(round(float(at), 4) for at in action.frame_range),
            tuple((mark.name, mark.frame) for mark in action.pose_markers), summary.settings_fingerprint(action))
