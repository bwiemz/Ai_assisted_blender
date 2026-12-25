# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Setting a model upright that was made from a picture taken from above. A generator takes the picture's own up for the
model's, so the model leans towards whoever looks at it, by as much as the camera looked down.
"""

from __future__ import annotations

__all__ = ("upright",)

import math
from typing import Any

import bpy
import numpy as np
import numpy.typing as npt
from mathutils import Matrix

from .._result import returns
from ._args import mesh_object, number, single_user, with_faces

Floats = npt.NDArray[np.float64]

#: Surface samples judged.
_SAMPLES = 60_000
#: How near to level or upright a face counts, degrees.
_NEAR = 3.0
#: A camera looks down by less than this.
_MOST = 65
#: Less than this is not worth a turn, degrees.
_LEAST = 5.0
#: How much better a turn must be than none, and how much of the surface it must bring level or upright.
_BETTER = 1.3
_ENOUGH = 0.12


@returns("turned", "score", "before")
def upright(obj: bpy.types.Object, *, most: float = _MOST) -> dict[str, Any]:
    """
    Set a prop or a building upright in place that leans to its front (-Y), as one made from a picture taken from above
    does. The way up is the one that has the most of its walls upright, its floors level and its underside on the
    ground. Nothing is turned that has no such way up clearly better than its own: a stone, a plant, a figure.

    :param most: The most it may lean, degrees.
    :return: {"turned": the degrees it was turned back by (0: left as it was), "score": how much of the surface is
        level or upright then, "before": and before}.
    :raises ValueError: For a bad ``most``, or a mesh other objects share (they would change too).
    """
    obj, mesh = mesh_object(obj)
    single_user(obj, mesh)
    limit = number("most", most, positive=True)
    if limit > 80.0:
        raise ValueError(f"most must be at most 80 degrees, not {limit:g}")
    with_faces(obj, mesh)
    points, normals = _samples(obj, mesh)

    angles = np.arange(0.0, limit + 1.0)
    scores = np.array([_score(points, normals, float(angle)) for angle in angles])
    best = float(angles[int(np.argmax(scores))])
    finer = np.arange(max(0.0, best - 1.0), best + 1.01, 0.25)
    fine = np.array([_score(points, normals, float(angle)) for angle in finer])
    angle, score, before = float(finer[int(np.argmax(fine))]), float(fine.max()), float(scores[0])
    if angle < _LEAST or score < _ENOUGH or score < _BETTER * before:
        return {"turned": 0.0, "score": before, "before": before}
    turn = Matrix.Rotation(math.radians(-angle), 4, 'X')
    world = obj.matrix_world.copy()
    mesh.transform(world.inverted() @ turn @ world, shape_keys=True)
    mesh.update()
    return {"turned": angle, "score": score, "before": before}


def _samples(obj: bpy.types.Object, mesh: bpy.types.Mesh) -> tuple[Floats, Floats]:
    """Places spread evenly over the surface, in world space, and which way it faces there."""
    mesh.calc_loop_triangles()
    co = np.zeros(len(mesh.vertices) * 3)
    mesh.vertices.foreach_get("co", co)
    world = np.array(obj.matrix_world)
    co = co.reshape(-1, 3) @ world[:3, :3].T + world[:3, 3]
    tris = np.zeros(len(mesh.loop_triangles) * 3, dtype=np.int32)
    mesh.loop_triangles.foreach_get("vertices", tris)
    a, b, c = (co[tris.reshape(-1, 3)[:, k]] for k in range(3))
    normals = np.cross(b - a, c - a) * (1.0 if np.linalg.det(world[:3, :3]) > 0.0 else -1.0)
    areas = np.linalg.norm(normals, axis=1)
    if float(areas.sum()) <= 0.0:
        raise ValueError(f"{obj.name!r} has no surface")
    rng = np.random.default_rng(0)
    steps = (np.arange(_SAMPLES) + rng.random(_SAMPLES)) / _SAMPLES
    chosen = np.minimum(np.searchsorted(np.cumsum(areas) / areas.sum(), steps), len(areas) - 1)
    u, v = rng.random(_SAMPLES), rng.random(_SAMPLES)
    u, v = np.where(u + v > 1.0, 1.0 - u, u)[:, None], np.where(u + v > 1.0, 1.0 - v, v)[:, None]
    points = a[chosen] + u * (b[chosen] - a[chosen]) + v * (c[chosen] - a[chosen])
    return points, normals[chosen] / np.maximum(areas[chosen], 1e-30)[:, None]


def _score(points: Floats, normals: Floats, angle: float) -> float:
    """How well what leans to -Y by ``angle`` degrees would stand if that were turned back."""
    up = np.array((0.0, -math.sin(math.radians(angle)), math.cos(math.radians(angle))))
    facing = normals @ up
    height = points @ up
    off = np.degrees(np.arcsin(np.clip(np.abs(facing), 0.0, 1.0)))  # from upright; from level: 90 less it
    walls = np.exp(-((off / _NEAR) ** 2))
    # What faces to the sides is upright whichever way this turns: it tells nothing.
    walls = walls * (1.0 - np.abs(normals[:, 0]))
    level = np.exp(-(((90.0 - off) / _NEAR) ** 2))
    under = level * (facing < 0.0) * (height < height.min() + 0.03 * float(np.ptp(height)))
    ground = float(under.sum()) / max(0.5 * float(np.abs(facing).sum()), 1.0)  # of all it covers, seen from above
    return float(walls.mean() + level.mean()) + 0.35 * ground
