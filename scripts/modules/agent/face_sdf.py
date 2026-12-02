# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Face shadow threshold maps (the "face SDF" of anime shading): one greyscale texture that, read
against the light's angle, gives a clean, art-directable shadow edge across the face instead of
the noisy one N·L gives on a real face.

How the map is used: the light's horizontal angle θ is measured from the face's forward
direction, turning toward the character's left (+X for the defaults), over ``sweep_degrees``. A
texel is lit while ``T > θ / sweep``. For a light on the character's right, sample the map at
``(1 - u, v)``: the face's UVs must be mirror-symmetric about u = 0.5 for that. Store the map as
non-colour data.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from pathlib import Path

import _agent
import bpy
import numpy as np
import numpy.typing as npt

__all__ = (
    "bake",
    "combine_masks",
)

Array = npt.NDArray[np.float64]
Mask = npt.NDArray[np.bool_]
Point = Sequence[float]

_MIN_SIZE, _MAX_SIZE = 8, 8192
_MAX_STEPS = 256


# -----------------------------------------------------------------------------
# Threshold maps from lit masks


def _signed_distance(mask: Mask) -> npt.NDArray[np.float32]:
    """Pixels from the mask's edge: negative inside, positive outside, ±inf if it has no edge."""
    height, width = mask.shape
    raw = _agent.distance_transform(np.ascontiguousarray(mask, dtype=np.uint8), width, height)
    return np.frombuffer(raw, dtype=np.float32).reshape(height, width)


def _fraction(inside: npt.NDArray[np.float32], outside: npt.NDArray[np.float32]) -> Array:
    """``inside / (inside + outside)``: how far a texel is from going dark at one step toward
    being lit at the next. An infinite distance (a mask with no edge) counts as far away."""
    inside64, outside64 = inside.astype(np.float64), outside.astype(np.float64)
    result = np.full(inside64.shape, 0.5)
    finite = np.isfinite(inside64) & np.isfinite(outside64)
    result[finite] = inside64[finite] / (inside64[finite] + outside64[finite])
    result[~np.isfinite(inside64) & np.isfinite(outside64)] = 1.0
    result[np.isfinite(inside64) & ~np.isfinite(outside64)] = 0.0
    return result


def _thresholds(masks: Iterable[Mask], count: int) -> npt.NDArray[np.float32]:
    """T per texel from ``count`` lit masks (step 0 first), each forced inside the one before.

    A texel last lit at step k gets ``(k + d_k / (d_k + d_k+1)) / (count - 1)``, with d_k its
    distance inside mask k and d_k+1 its distance to mask k+1; 1 if lit at every step, 0 if
    never lit."""
    result: Array | None = None
    previous: Mask | None = None
    previous_sdf: npt.NDArray[np.float32] | None = None
    for i, mask in enumerate(masks):
        lit = mask if previous is None else mask & previous
        sdf = _signed_distance(lit)
        if result is None:
            result = np.zeros(lit.shape, dtype=np.float64)
        if previous is not None and previous_sdf is not None:
            ending = previous & ~lit
            result[ending] = (i - 1 + _fraction(-previous_sdf[ending], sdf[ending])) / (count - 1)
        previous, previous_sdf = lit, sdf
    assert result is not None and previous is not None
    result[previous] = 1.0
    return result.astype(np.float32)


def combine_masks(masks: Sequence[npt.ArrayLike]) -> npt.NDArray[np.float32]:
    """
    Combine hand-drawn lit masks into a threshold map, the same way ``bake`` combines the masks
    it computes: for artists who paint where the face is lit at each light angle.

    :param masks: At least two 2D arrays of the same shape (rows bottom first, as Blender
        images), one per light angle from the front (step 0) to the end of the sweep: true or
        above 0.5 where lit. Each is limited to the one before it (a texel that went dark stays
        dark).
    :return: float32 array of that shape: T in 0-1 (1: lit at every step, 0: never lit).
    :raises ValueError: For fewer than two masks, or masks that are not 2D or differ in shape.
    """
    if len(masks) < 2:
        raise ValueError(f"need at least two masks, not {len(masks)}")
    arrays = [np.asarray(m) for m in masks]
    shape = arrays[0].shape
    if len(shape) != 2 or shape[0] < 1 or shape[1] < 1:
        raise ValueError(f"masks must be non-empty 2D arrays, not of shape {shape}")
    if any(a.shape != shape for a in arrays):
        raise ValueError(f"masks differ in shape: {sorted({a.shape for a in arrays})}")
    lit = (a if a.dtype == np.bool_ else a > 0.5 for a in arrays)
    return _thresholds(lit, len(arrays))


# -----------------------------------------------------------------------------
# Bake


def _unit(v: Point, what: str) -> Array:
    a = np.array([float(x) for x in v], dtype=np.float64)
    if a.shape != (3,) or not np.all(np.isfinite(a)) or float(np.linalg.norm(a)) < 1e-9:
        raise ValueError(f"{what} must be a non-zero 3D direction, not {tuple(v)}")
    return a / np.linalg.norm(a)


def _face_mask(obj: bpy.types.Object, mesh: bpy.types.Mesh, group_name: str) -> npt.NDArray[np.uint8]:
    """1 for faces whose every vertex is in the group (weight above 0)."""
    group = obj.vertex_groups.get(group_name)
    if group is None:
        names = ", ".join(g.name for g in obj.vertex_groups) or "none"
        raise ValueError(f"{obj.name!r} has no vertex group {group_name!r} (groups: {names})")
    weights = np.zeros(len(mesh.vertices), dtype=np.float64)
    for v in mesh.vertices:
        for g in v.groups:
            if g.group == group.index:
                weights[v.index] = g.weight
    verts = np.zeros(len(mesh.loops), dtype=np.int32)
    mesh.loops.foreach_get("vertex_index", verts)
    starts = np.zeros(len(mesh.polygons), dtype=np.int32)
    mesh.polygons.foreach_get("loop_start", starts)
    inside = np.minimum.reduceat(weights[verts], starts) > 0.0
    if not inside.any():
        raise ValueError(f"no face of {obj.name!r} lies entirely in the group {group_name!r}")
    return inside.astype(np.uint8)


def _world_corner_normals(obj: bpy.types.Object, mesh: bpy.types.Mesh) -> npt.NDArray[np.float32]:
    """Corner normals (custom ones included) in world space: the inverse transpose carries
    them through rotation and uneven scale."""
    normals = np.zeros(len(mesh.loops) * 3, dtype=np.float64)
    mesh.corner_normals.foreach_get("vector", normals)
    m = np.array(obj.matrix_world)[:3, :3]
    world = normals.reshape(-1, 3) @ np.linalg.inv(m)
    length = np.linalg.norm(world, axis=1)
    world /= np.where(length > 1e-12, length, 1.0)[:, None]
    return world.astype(np.float32)


def _target_image(name: str, size: int) -> bpy.types.Image:
    image = bpy.data.images.get(name)
    if image is None:
        image = bpy.data.images.new(name, size, size, alpha=False, float_buffer=True, is_data=True)
    else:
        image.source = 'GENERATED'
        image.generated_type = 'BLANK'
        image.use_generated_float = True
        image.generated_width = size
        image.generated_height = size
        image.filepath_raw = ""  # no longer the file an earlier bake saved
    settings = image.colorspace_settings
    assert settings is not None
    # A runtime enum (OpenColorIO's spaces): the stub lists only its static "NONE".
    settings.name = 'Non-Color'  # pyright: ignore[reportAttributeAccessIssue]
    return image


def bake(
    obj: bpy.types.Object,
    *,
    uv_map: str | None = None,
    size: int = 1024,
    steps: int = 32,
    sweep_degrees: float = 180.0,
    forward: Point = (0.0, -1.0, 0.0),
    up: Point = (0.0, 0.0, 1.0),
    face_group: str | None = None,
    filepath: str | None = None,
    image_name: str = "FaceSDF",
) -> bpy.types.Image:
    """
    Bake a face shadow threshold map from the mesh's own shading normals (custom normals
    included: shape them first, e.g. with ``agent.normals.from_proxy``).

    The light turns from the front (θ = 0, along ``forward``) toward the character's left
    (``up`` × ``forward``; +X for the defaults) in ``steps`` even steps over ``sweep_degrees``.
    At each step a texel is lit where N·L > 0, and stays dark once dark. Each texel's value is
    the fraction of the sweep it stays lit, interpolated between steps by its distances (in
    texels) to the shadow edges, so the edge sweeps smoothly across the face. Texels outside
    the UV islands take the nearest island texel's normal, so edges near island borders are not
    pulled in.

    :param obj: The face mesh object (its mesh as stored: modifiers and shape keys are not
        applied). ``forward`` and ``up`` are world directions.
    :param uv_map: UV map to bake into; default the active one. Lay the face out as one island,
        mirror-symmetric about u = 0.5, to sample the map flipped for a light on the right.
    :param size: Square image size in pixels (8-8192).
    :param steps: Light angles sampled, end points included (2-256).
    :param sweep_degrees: Angle of the whole sweep (0-360]; 180 runs from front to back.
    :param face_group: Only faces whose every vertex is in this vertex group are drawn.
    :param filepath: Also save the map here as a 16-bit PNG, T in R, G and B (the image then
        refers to that file). Without it the image lives in memory only: save or pack it, or
        it is lost with the session.
    :param image_name: Image to write; an existing one of that name (whatever it held) is
        regenerated at ``size``.
    :return: The image: T in its RGB channels, alpha 1, float, non-colour.
    :raises TypeError: If ``obj`` is not a mesh object.
    :raises ValueError: For a missing UV map or group, a mesh with no faces or no UV area,
        options out of range, ``forward`` parallel to ``up``, or an object in Edit mode.
    """
    if not isinstance(obj.data, bpy.types.Mesh):
        raise TypeError(f"{obj.name!r} is not a mesh object (type {obj.type})")
    mesh = obj.data
    if obj.mode == 'EDIT':
        raise ValueError(f"{obj.name!r} is in Edit mode, whose changes live in a separate copy; "
                         "switch to Object mode first")
    if not _MIN_SIZE <= size <= _MAX_SIZE:
        raise ValueError(f"size must be between {_MIN_SIZE} and {_MAX_SIZE}, not {size}")
    if not 2 <= steps <= _MAX_STEPS:
        raise ValueError(f"steps must be between 2 and {_MAX_STEPS}, not {steps}")
    if not 0.0 < sweep_degrees <= 360.0:
        raise ValueError(f"sweep_degrees must be in (0, 360], not {sweep_degrees}")
    front = _unit(forward, "forward")
    left = np.cross(_unit(up, "up"), front)
    if float(np.linalg.norm(left)) < 1e-6:
        raise ValueError("forward and up must not be parallel")
    left /= np.linalg.norm(left)
    if len(mesh.polygons) == 0:
        raise ValueError(f"{mesh.name!r} has no faces")
    if uv_map is None:
        active = mesh.uv_layers.active
        if active is None:
            raise ValueError(f"{mesh.name!r} has no UV map")
        uv_map = active.name
    elif mesh.uv_layers.get(uv_map) is None:
        names = ", ".join(uv.name for uv in mesh.uv_layers) or "none"
        raise ValueError(f"{mesh.name!r} has no UV map {uv_map!r} (UV maps: {names})")
    face_mask = _face_mask(obj, mesh, face_group) if face_group is not None else None

    # Normals in texture space, the whole image filled from the nearest covered texel.
    raw, coverage = _agent.uv_rasterize(mesh, uv_map, _world_corner_normals(obj, mesh), 3, size, size,
                                        padding=2 * size, face_mask=face_mask)
    if not np.frombuffer(coverage, dtype=np.uint8).any():
        raise ValueError(f"the UV map {uv_map!r} of {mesh.name!r} covers no texel centre at {size} px")
    normals = np.frombuffer(raw, dtype=np.float32).reshape(size, size, 3)

    sweep = math.radians(sweep_degrees)

    def lit_masks() -> Iterable[Mask]:
        for i in range(steps):
            angle = sweep * i / (steps - 1)
            light = (math.cos(angle) * front + math.sin(angle) * left).astype(np.float32)
            yield (normals @ light) > 0.0

    thresholds = _thresholds(lit_masks(), steps)

    image = _target_image(image_name, size)
    pixels = np.ones((size, size, 4), dtype=np.float32)
    pixels[..., :3] = thresholds[..., None]
    # foreach_set takes any buffer (the fast path); the stub only lists Sequence.
    image.pixels.foreach_set(pixels.reshape(-1))  # pyright: ignore[reportArgumentType]
    image.update()
    image["agent_face_sdf"] = {"uv_map": uv_map, "steps": steps, "sweep_degrees": float(sweep_degrees),
                               "forward": front.tolist(), "left": left.tolist()}
    if filepath is not None:
        path = Path(bpy.path.abspath(filepath))
        path.parent.mkdir(parents=True, exist_ok=True)
        image.filepath_raw = str(path)
        image.file_format = 'PNG'
        image.save()
    return image
