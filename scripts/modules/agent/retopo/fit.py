# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Template fitting: wrap a template head (animation topology, UVs, vertex groups, landmarks) onto
a sculpt, and guess where the template's landmarks are on a sculpt.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence

import bpy
import numpy as np
import numpy.typing as npt
from mathutils import Vector, bvhtree, kdtree

from .._result import returns
from ._common import edge_pairs, mesh_object, positions, result_object, xyz
from .templates import CROWN_Z, reference_head

__all__ = (
    "fit_template",
    "guess_landmarks",
)

Array = npt.NDArray[np.float64]
Indices = npt.NDArray[np.int64]
Point = Vector | Sequence[float]

#: Groups whose open borders (eyelid and lip edges) keep their fitted shape in the final projection.
_HOLE_GROUPS = ("eye_ring_L", "eye_ring_R", "mouth_ring")
#: Fraction of the smoothed pull applied per ICP step.
_STEP = 0.5
#: Neighbour-average passes over the pulls in the first ICP step (down to 1 in the last).
_MAX_SMOOTHING = 8
#: Landmarks whose smallest spread is below this fraction of the largest lie in one plane.
_MIN_SPREAD = 0.02
#: Landmarks read off an open eye or mouth border, when the sculpt has one.
_BORDER_LANDMARKS: dict[str, tuple[str, ...]] = {
    "eye_L": ("eye_inner_L", "eye_outer_L", "eye_top_L", "eye_bottom_L"),
    "eye_R": ("eye_inner_R", "eye_outer_R", "eye_top_R", "eye_bottom_R"),
    "mouth": ("mouth_corner_L", "mouth_corner_R", "lip_top", "lip_bottom"),
}
#: Confidence of a landmark read off an open border.
_BORDER_CONFIDENCE = 0.85
#: How sure ``guess_landmarks`` is of each landmark before checking it against the surface.
_PRIOR_CONFIDENCE: dict[str, float] = {
    "crown": 0.9, "nose_tip": 0.8, "chin": 0.7, "forehead": 0.7,
    "lip_top": 0.5, "lip_bottom": 0.5, "mouth_corner_L": 0.5, "mouth_corner_R": 0.5,
    "neck_front": 0.5, "neck_back": 0.4,
    "eye_inner_L": 0.5, "eye_inner_R": 0.5, "eye_outer_L": 0.5, "eye_outer_R": 0.5,
    "eye_top_L": 0.5, "eye_top_R": 0.5, "eye_bottom_L": 0.5, "eye_bottom_R": 0.5,
    "brow_mid_L": 0.4, "brow_mid_R": 0.4, "jaw_angle_L": 0.4, "jaw_angle_R": 0.4,
    "ear_top_L": 0.3, "ear_top_R": 0.3,
}


# -----------------------------------------------------------------------------
# Geometry helpers


def _similarity(src: Array, dst: Array) -> tuple[float, Array, Array]:
    """Scale, rotation and translation taking ``src`` closest to ``dst`` (Umeyama)."""
    mu_src, mu_dst = src.mean(axis=0), dst.mean(axis=0)
    a, b = src - mu_src, dst - mu_dst
    u, sigma, vt = np.linalg.svd(b.T @ a / len(src))
    flip = np.ones(3)
    if np.linalg.det(u) * np.linalg.det(vt) < 0.0:
        flip[2] = -1.0
    rotation = u @ np.diag(flip) @ vt
    scale = float((sigma * flip).sum() / ((a**2).sum() / len(src)))
    return scale, rotation, mu_dst - scale * rotation @ mu_src


def _distances(a: Array, b: Array) -> Array:
    """Pairwise distances, without the (len(a), len(b), 3) temporary."""
    d2 = (a**2).sum(axis=1)[:, None] + (b**2).sum(axis=1)[None, :] - 2.0 * a @ b.T
    return np.sqrt(np.maximum(d2, 0.0))


def _thin_plate(centres: Array, displacements: Array) -> Callable[[Array], Array]:
    """The smoothest (biharmonic, kernel r) displacement field through ``displacements``."""
    n = len(centres)
    lhs = np.zeros((n + 4, n + 4))
    lhs[:n, :n] = _distances(centres, centres)
    lhs[:n, n] = 1.0
    lhs[:n, n + 1:] = centres
    lhs[n, :n] = 1.0
    lhs[n + 1:, :n] = centres.T
    rhs = np.zeros((n + 4, 3))
    rhs[:n] = displacements
    solution = np.linalg.lstsq(lhs, rhs, rcond=None)[0]
    weights, affine = solution[:n], solution[n:]

    def field(points: Array) -> Array:
        return _distances(points, centres) @ weights + affine[0] + points @ affine[1:]

    return field


def _mirror_map(co: Array) -> Indices | None:
    """Each vertex's mirror image across x = 0, or None when the mesh is not symmetric."""
    size = float(np.linalg.norm(co.max(axis=0) - co.min(axis=0))) or 1.0
    tree = kdtree.KDTree(len(co))
    for i, p in enumerate(co.tolist()):
        tree.insert((p[0], p[1], p[2]), i)
    tree.balance()
    mirror = np.empty(len(co), dtype=np.int64)
    for i, p in enumerate(co.tolist()):
        _co, index, distance = tree.find((-p[0], p[1], p[2]))
        if index is None or distance is None or distance > 1e-5 * size:
            return None
        mirror[i] = index
    return mirror if bool(np.all(mirror[mirror] == np.arange(len(co)))) else None


def _mid_plane(x: Array, mirror: Indices) -> tuple[Array, Array]:
    """The plane mirroring the vertex pairs best: unit normal and a point on it."""
    d = x - x[mirror]
    _values, vectors = np.linalg.eigh(d.T @ d)
    return vectors[:, -1], 0.5 * (x + x[mirror]).mean(axis=0)


def _reflect(p: Array, plane: tuple[Array, Array]) -> Array:
    normal, point = plane
    return p - 2.0 * ((p - point) @ normal)[..., None] * normal


def _smooth(field: Array, edges: npt.NDArray[np.int32], passes: int, fixed: Indices, fixed_values: Array) -> Array:
    """Average each vertex's value with its neighbours' ``passes`` times, ``fixed`` held."""
    n = len(field)
    a, b = edges[:, 0], edges[:, 1]
    weight = (np.bincount(a, minlength=n) + np.bincount(b, minlength=n) + 1.0)[:, None]
    for _ in range(passes):
        total = field.copy()
        for c in range(3):
            total[:, c] += np.bincount(a, weights=field[b, c], minlength=n)
            total[:, c] += np.bincount(b, weights=field[a, c], minlength=n)
        field = total / weight
        field[fixed] = fixed_values
    return field


def _nearest(tree: bvhtree.BVHTree, points: Array) -> Array:
    """The nearest surface point to each point (the point itself where none is found)."""
    found = points.copy()
    for i, p in enumerate(points.tolist()):
        location = tree.find_nearest(p)[0]
        if location is not None:
            found[i] = xyz(location)
    return found


def _border_edges(mesh: bpy.types.Mesh) -> npt.NDArray[np.int32]:
    """The edges with one face (open borders), as vertex pairs."""
    corner_edges = np.zeros(len(mesh.loops), dtype=np.int32)
    mesh.loops.foreach_get("edge_index", corner_edges)
    return edge_pairs(mesh)[np.bincount(corner_edges, minlength=len(mesh.edges)) == 1]


def _hole_border(obj: bpy.types.Object, mesh: bpy.types.Mesh) -> Indices:
    """Open-border vertices in the eye and mouth ring groups."""
    border = _border_edges(mesh)
    groups = {g.index for g in obj.vertex_groups if g.name in _HOLE_GROUPS}
    if not groups or len(border) == 0:
        return np.zeros(0, dtype=np.int64)
    return np.array(sorted(v for v in set(border.ravel().tolist())
                           if any(g.group in groups and g.weight > 0.0 for g in mesh.vertices[v].groups)),
                    dtype=np.int64)


def _local_matrix(obj: bpy.types.Object) -> tuple[Array, Array]:
    """``obj``'s world matrix as (3x3, translation), refusing a flat one."""
    m = np.array(obj.matrix_world)
    if abs(float(np.linalg.det(m[:3, :3]))) < 1e-18:
        raise ValueError(f"{obj.name!r} has zero scale on some axis")
    return m[:3, :3], m[:3, 3]


# -----------------------------------------------------------------------------
# Fitting


def _template_landmarks(template: bpy.types.Object, mesh: bpy.types.Mesh) -> dict[str, int]:
    raw = template.get("agent_landmarks")
    if template.get("agent_template") is None or raw is None:
        raise ValueError(f"{template.name!r} is not a template (it has no agent_template and agent_landmarks "
                         "properties); make one with agent.retopo.anime_head()")
    landmarks = {str(name): int(index) for name, index in raw.items()}
    bad = sorted(name for name, index in landmarks.items() if not 0 <= index < len(mesh.vertices))
    if bad:
        raise ValueError(f"{template.name!r}: landmarks {bad} point past its {len(mesh.vertices)} vertices")
    return landmarks


def _pins(raw: dict[int, Array], mirror: Indices | None, plane: tuple[Array, Array] | None) -> tuple[Indices, Array]:
    """Pinned vertices and their targets; mirrored about ``plane`` when there is one, so the
    pins agree with the symmetry (a lone side's pin gets a mirrored twin)."""
    if mirror is None or plane is None:
        targets = dict(raw)
    else:
        normal, point = plane
        targets: dict[int, Array] = {}
        for v, t in raw.items():
            m = int(mirror[v])
            if m == v:
                targets[v] = t - float((t - point) @ normal) * normal
            elif m in raw:
                targets[v] = 0.5 * (t + _reflect(raw[m], plane))
            else:
                targets[v] = t
                targets[m] = _reflect(t, plane)
    order = sorted(targets)
    return np.array(order, dtype=np.int64), np.array([targets[v] for v in order], dtype=np.float64).reshape(-1, 3)


def fit_template(
    template_obj: bpy.types.Object,
    target_obj: bpy.types.Object,
    target_landmarks: Mapping[str, Point],
    *,
    iterations: int = 30,
    keep_symmetry: bool = True,
) -> bpy.types.Object:
    """
    Wrap a template (``anime_head``) onto a sculpt, as a new object ``<target>_fit`` with the
    template's topology, UVs, vertex groups, shape keys and landmarks.

    Steps: a similarity transform (Umeyama) and a thin-plate-spline warp take the template's
    landmarks onto ``target_landmarks``. Non-rigid ICP then pulls every vertex toward the
    nearest point of the target's surface, half way per step, with the pulls averaged over the
    template's edges (8 passes in the first step, 1 in the last) so the mesh moves as a sheet;
    the landmarks stay pinned and, with ``keep_symmetry``, the mesh is mirrored about its fitted
    mid-plane each step. Finally the vertices are projected onto the surface, except the eye
    and mouth hole borders, which keep their smooth shape (eyeballs or a mouth bag behind them
    are not snapped to).

    Neither input changes; re-running replaces the mesh of an existing ``<target>_fit``. The
    result sits at the target's transform. Shape key offsets are turned and scaled with the
    template's overall placement, not bent with the local warp, so keys made on the fitted head
    (``agent.rig.face_shapes``) fit it better than carried-over ones.

    :param template_obj: A template object (it has ``agent_template`` and ``agent_landmarks``
        properties); its mesh data is used as it is in its own object space (no modifiers, and
        the object's transform does not matter).
    :param target_obj: The sculpt, a mesh object; its evaluated shape (modifiers applied) is used.
    :param target_landmarks: World-space positions on the sculpt of template landmarks (names
        from ``agent.retopo.templates.LANDMARKS``): at least 4, not all in one plane. More is
        better; ``guess_landmarks`` gives a starting set to correct.
    :param iterations: Non-rigid ICP steps (0: landmark warp and projection only).
    :param keep_symmetry: Keep the fit mirror symmetric, the landmarks included (their left and
        right positions are averaged across the mid-plane). Turn off for asymmetric sculpts.
    :raises TypeError: If either object is not a mesh object.
    :raises ValueError: For a non-template, unknown or too few landmarks, landmarks in one plane,
        an asymmetric template with ``keep_symmetry``, a target without faces, or a non-mesh
        object already called ``<target>_fit``.
    """
    template_mesh = mesh_object(template_obj, "the template")
    mesh_object(target_obj, "the target")
    if template_obj == target_obj:
        raise ValueError("the template and the target are the same object")
    if not 0 <= iterations <= 1000:
        raise ValueError(f"iterations must be between 0 and 1000, not {iterations}")
    index = _template_landmarks(template_obj, template_mesh)
    unknown = sorted(set(target_landmarks) - set(index))
    if unknown:
        raise ValueError(f"unknown landmarks {unknown}; {template_obj.name!r} has {sorted(index)}")
    names = [name for name in index if name in target_landmarks]
    if len(names) < 4:
        raise ValueError(f"need at least 4 landmarks to place the template, got {len(names)}")

    rotation_scale, translation = _local_matrix(target_obj)
    to_local = np.linalg.inv(rotation_scale)
    src_co = positions(template_mesh)
    src = src_co[[index[n] for n in names]]
    dst = (np.array([xyz(target_landmarks[n]) for n in names]) - translation) @ to_local.T
    spread = np.linalg.svd(dst - dst.mean(axis=0), compute_uv=False)
    if not spread[2] > _MIN_SPREAD * spread[0]:
        raise ValueError("the landmarks lie (nearly) in one plane; give some at other depths "
                         "(nose_tip, ear_top_L/R, crown, neck_back)")
    mirror = _mirror_map(src_co) if keep_symmetry else None
    if keep_symmetry and mirror is None:
        raise ValueError(f"{template_obj.name!r} is not mirror symmetric about its x = 0 plane; "
                         "pass keep_symmetry=False")

    depsgraph = bpy.context.evaluated_depsgraph_get()
    evaluated = target_obj.evaluated_get(depsgraph)
    if not isinstance(evaluated.data, bpy.types.Mesh) or len(evaluated.data.polygons) == 0:
        raise ValueError(f"{target_obj.name!r} has no faces to fit onto")
    tree = bvhtree.BVHTree.FromObject(target_obj, depsgraph)  # target object space

    # 1-2: landmarks onto the target (similarity, then the smoothest warp through them).
    scale, rotation, shift = _similarity(src, dst)
    x = scale * src_co @ rotation.T + shift
    raw = {index[n]: dst[i] for i, n in enumerate(names)}
    plane = _mid_plane(x, mirror) if mirror is not None else None
    pinned, targets = _pins(raw, mirror, plane)
    x += _thin_plate(x[pinned], targets - x[pinned])(x)

    # 3: non-rigid ICP.
    edges = edge_pairs(template_mesh)
    for step in range(iterations):
        if mirror is not None:
            plane = _mid_plane(x, mirror)
            x = 0.5 * (x + _reflect(x[mirror], plane))
            pinned, targets = _pins(raw, mirror, plane)
        passes = round(_MAX_SMOOTHING - (_MAX_SMOOTHING - 1) * step / max(iterations - 1, 1))
        pull = _smooth(_nearest(tree, x) - x, edges, passes, pinned, targets - x[pinned])
        x += _STEP * pull
        x[pinned] = targets

    # 4: onto the surface, except the hole borders.
    free = np.ones(len(x), dtype=bool)
    free[_hole_border(template_obj, template_mesh)] = False
    x[free] = _nearest(tree, x[free])

    mesh = template_mesh.copy()
    assert mesh is not None
    try:
        mesh.name = f"{target_obj.name}_fit"
        mesh.vertices.foreach_set("co", x.reshape(-1))
        keys = mesh.shape_keys
        if keys is not None:
            # Shape deltas follow the template's placement (rotation and scale).
            for block in keys.key_blocks:
                co = np.zeros(len(block.data) * 3)
                block.data.foreach_get("co", co)
                delta = (co.reshape(-1, 3) - src_co) @ (scale * rotation).T
                block.data.foreach_set("co", (x + delta).reshape(-1))
        mesh.update()
        result = result_object(target_obj, mesh, "_fit")
    except BaseException:
        if mesh.users == 0:
            bpy.data.meshes.remove(mesh)
        raise
    result["agent_template"] = template_obj["agent_template"]
    result["agent_landmarks"] = dict(index)
    return result


# -----------------------------------------------------------------------------
# Landmark guessing


def _head_frame(forward: Point, up: Point) -> Array:
    """Rows: the character's left, forward and up (orthonormal)."""
    f = np.array(xyz(forward), dtype=np.float64)
    u = np.array(xyz(up), dtype=np.float64)
    if not (np.linalg.norm(f) > 1e-9 and np.linalg.norm(u) > 1e-9):
        raise ValueError("forward and up must not be zero")
    f /= np.linalg.norm(f)
    u /= np.linalg.norm(u)
    if abs(float(f @ u)) > 0.95:
        raise ValueError("forward and up must not be (nearly) parallel")
    f -= float(f @ u) * u
    f /= np.linalg.norm(f)
    return np.array([np.cross(u, f), f, u])


def _open_borders(mesh: bpy.types.Mesh) -> list[Indices]:
    """The vertices of each open border (connected run of one-face edges)."""
    parent: dict[int, int] = {}

    def root(v: int) -> int:
        while parent.setdefault(v, v) != v:
            parent[v] = parent[parent[v]]
            v = parent[v]
        return v

    for a, b in _border_edges(mesh).tolist():
        parent[root(a)] = root(b)
    groups: dict[int, list[int]] = {}
    for v in list(parent):
        groups.setdefault(root(v), []).append(v)
    return [np.array(sorted(g), dtype=np.int64) for g in groups.values()]


def _border_landmarks(head: Array, borders: list[Indices], guess: Mapping[str, Array],
                      head_height: float) -> dict[str, Array]:
    """
    Eye and mouth landmarks read off open borders (eye sockets, a mouth slit) found near their
    guessed places, in head frame coordinates; features without such a border are left out.
    """
    found: dict[str, Array] = {}
    used: set[int] = set()
    for feature, names in _BORDER_LANDMARKS.items():
        centre = np.mean([guess[n] for n in names], axis=0)
        best, best_distance = -1, 0.12 * head_height
        for i, border in enumerate(borders):
            points = head[border]
            extent = float(np.linalg.norm(points.max(axis=0) - points.min(axis=0)))
            distance = float(np.linalg.norm(points.mean(axis=0) - centre))
            if i not in used and len(border) >= 4 and extent < 0.35 * head_height and distance < best_distance:
                best, best_distance = i, distance
        if best < 0:
            continue
        used.add(best)
        points = head[borders[best]]
        left, height = points[:, 0], points[:, 2]
        if feature == "mouth":
            found["mouth_corner_L"] = points[int(np.argmax(left))]
            found["mouth_corner_R"] = points[int(np.argmin(left))]
            middle = 0.5 * float(left.min() + left.max())
            centre_line = np.flatnonzero(np.abs(left - middle) <= 0.15 * float(np.ptp(left)))
            found["lip_top"] = points[centre_line[int(np.argmax(height[centre_line]))]]
            found["lip_bottom"] = points[centre_line[int(np.argmin(height[centre_line]))]]
        else:
            side = feature[-1]
            toward_middle = left if side == "L" else -left  # the character's left is +left
            found[f"eye_inner_{side}"] = points[int(np.argmin(toward_middle))]
            found[f"eye_outer_{side}"] = points[int(np.argmax(toward_middle))]
            found[f"eye_top_{side}"] = points[int(np.argmax(height))]
            found[f"eye_bottom_{side}"] = points[int(np.argmin(height))]
    return found


@returns(dynamic=True)
def guess_landmarks(
    target_obj: bpy.types.Object,
    *,
    forward: Point = (0.0, -1.0, 0.0),
    up: Point = (0.0, 0.0, 1.0),
) -> dict[str, Vector]:
    """
    Guess where the template's landmarks are on a head sculpt, as a starting point for
    ``fit_template`` (check them in a snapshot and move the ones that are off).

    The crown is the highest point and the nose tip the most forward point near the middle;
    from those the template's reference head is scaled into place and lined up with the surface
    (ICP with a separate scale along each head axis), and its landmarks are snapped onto the
    nearest surface points. Where the sculpt has open eye or mouth holes near the guessed
    places, those landmarks are read off the hole borders instead (corners at the extremes).
    Works best on a head without hair or accessories in the same mesh.

    Each landmark's confidence (0-1: the method's reliability for that landmark, lowered when
    the lined-up template was far from the surface there) is stored in
    ``target_obj["agent_landmark_confidence"]``.

    :param target_obj: The sculpt, a mesh object; its evaluated shape is used.
    :param forward: World direction the face looks toward.
    :param up: World direction from the chin to the crown.
    :return: Landmark name -> world-space position, for every name in ``LANDMARKS``.
    :raises TypeError: If ``target_obj`` is not a mesh object.
    :raises ValueError: For zero or parallel directions, or a mesh without faces.
    """
    mesh_object(target_obj, "the target")
    frame = _head_frame(forward, up)
    rotation_scale, translation = _local_matrix(target_obj)
    to_local = np.linalg.inv(rotation_scale)
    depsgraph = bpy.context.evaluated_depsgraph_get()
    evaluated = target_obj.evaluated_get(depsgraph)
    if not isinstance(evaluated.data, bpy.types.Mesh) or len(evaluated.data.polygons) == 0:
        raise ValueError(f"{target_obj.name!r} has no faces")
    tree = bvhtree.BVHTree.FromObject(target_obj, depsgraph)
    # Head frame coordinates: (left, forward, up) of world positions.
    head = (positions(evaluated.data) @ rotation_scale.T + translation) @ frame.T

    def to_world(points: Array) -> Array:
        return points @ frame

    def nearest(points: Array) -> Array:
        local = (to_world(points) - translation) @ to_local.T
        return (_nearest(tree, local) @ rotation_scale.T + translation) @ frame.T

    left, front, height = head[:, 0], head[:, 1], head[:, 2]
    crown = head[int(np.argmax(height))]
    middle = 0.5 * float(left.min() + left.max())
    strip = np.flatnonzero(np.abs(left - middle) < 0.05 * float(left.max() - left.min()))
    nose = head[strip[int(np.argmax(front[strip]))]]

    reference, reference_index = reference_head()
    reference = reference * np.array([1.0, -1.0, 1.0])  # template (x, y, z) -> (left, forward, up)
    ref_crown = reference[reference_index["crown"]]
    ref_nose = reference[reference_index["nose_tip"]]
    s0 = float(crown[2] - nose[2]) / float(ref_crown[2] - ref_nose[2])
    if not s0 > 0.0:
        raise ValueError("the highest point is not above the most forward one; check forward and up")
    scale = np.full(3, s0)
    shift = np.array([middle, nose[1] - s0 * ref_nose[1], crown[2] - s0 * ref_crown[2]])

    # Line the reference head up with the surface: per-axis scale and shift, trimmed ICP.
    for _ in range(25):
        moved = reference * scale + shift
        found = nearest(moved)
        residual = np.linalg.norm(found - moved, axis=1)
        keep = residual <= np.quantile(residual, 0.8)
        for axis in range(3):
            p, q = reference[keep, axis], found[keep, axis]
            spread = float(((p - p.mean()) ** 2).sum())
            if spread > 0.0:
                fitted = float(((p - p.mean()) * (q - q.mean())).sum()) / spread
                scale[axis] = min(max(fitted, 0.5 * s0), 2.0 * s0)
            shift[axis] = float(q.mean()) - scale[axis] * float(p.mean())

    names = list(reference_index)
    placed = reference[[reference_index[n] for n in names]] * scale + shift
    snapped = nearest(placed)
    snapped[names.index("crown")] = crown
    snapped[names.index("nose_tip")] = nose
    off = np.linalg.norm(snapped - placed, axis=1)
    head_height = float(scale[2]) * CROWN_Z
    confidence = {name: max(0.01, round(_PRIOR_CONFIDENCE.get(name, 0.3)
                                        * math.exp(-((float(off[i]) / (0.05 * head_height)) ** 2)), 3))
                  for i, name in enumerate(names)}
    guess = {name: snapped[i] for i, name in enumerate(names)}
    for name, point in _border_landmarks(head, _open_borders(evaluated.data), guess, head_height).items():
        snapped[names.index(name)] = point
        confidence[name] = _BORDER_CONFIDENCE
    target_obj["agent_landmark_confidence"] = confidence
    world = to_world(snapped)
    return {name: Vector(xyz(world[i])) for i, name in enumerate(names)}
