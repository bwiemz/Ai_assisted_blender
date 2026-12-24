# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
The anime head template: an all-quad cage with edge loops for animation, built from a few
tables (head profile, feature blocks) rather than sculpted.

Layout: a ring of ``COLUMNS`` columns around the head (column 0 faces forward, -Y; they run
counter-clockwise seen from above) by ``ROW_Z`` rows from the neck up, closed at the top by a
cube-sphere cap. The eyes and the mouth are blocks of that grid replaced by concentric quad
rings around a hole, so the loops around them are exact and their poles sit on the block
corners, outside the rings.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field

import bpy
import numpy as np
import numpy.typing as npt

from ..parts import assign, check_name, stamp

__all__ = (
    "LANDMARKS",
    "TEMPLATE_ID",
    "VERTEX_GROUPS",
    "anime_head",
    "reference_head",
)

TEMPLATE_ID = "anime_head_v1"

#: Columns around the head (a multiple of 8: the cap is a (COLUMNS / 4)^2 grid).
COLUMNS = 40
#: Vertex rows from the bottom of the neck up to the ring under the cap (metres; chin at 0).
ROW_Z: tuple[float, ...] = (
    -0.070, -0.045, -0.020, 0.000, 0.015, 0.028, 0.040, 0.052, 0.064, 0.076,
    0.088, 0.100, 0.112, 0.124, 0.140, 0.160, 0.180, 0.200, 0.218,
)
CROWN_Z = 0.25
#: Head height, chin to crown.
HEAD_HEIGHT = CROWN_Z

#: Cross-sections (z, half width, depth in front of the axis, depth behind it), interpolated.
PROFILE: tuple[tuple[float, float, float, float], ...] = (
    (-0.070, 0.042, 0.040, 0.044),
    (-0.020, 0.045, 0.042, 0.050),
    (0.000, 0.040, 0.072, 0.060),
    (0.015, 0.052, 0.078, 0.066),
    (0.040, 0.064, 0.084, 0.078),
    (0.064, 0.072, 0.088, 0.088),
    (0.100, 0.080, 0.086, 0.100),
    (0.140, 0.084, 0.083, 0.106),
    (0.180, 0.080, 0.074, 0.102),
    (0.218, 0.064, 0.056, 0.084),
)

#: Landmark names stored in ``obj["agent_landmarks"]`` (name -> vertex index).
LANDMARKS: tuple[str, ...] = (
    "eye_inner_L", "eye_inner_R", "eye_outer_L", "eye_outer_R",
    "eye_top_L", "eye_top_R", "eye_bottom_L", "eye_bottom_R",
    "mouth_corner_L", "mouth_corner_R", "lip_top", "lip_bottom",
    "nose_tip", "chin", "brow_mid_L", "brow_mid_R", "forehead", "crown",
    "ear_top_L", "ear_top_R", "jaw_angle_L", "jaw_angle_R", "neck_front", "neck_back",
)

#: Vertex groups of the template.
VERTEX_GROUPS: tuple[str, ...] = (
    "eye_ring_L", "eye_ring_R", "lid_upper_L", "lid_upper_R", "lid_lower_L", "lid_lower_R",
    "mouth_ring", "lip_upper", "lip_lower", "nasolabial_L", "nasolabial_R", "brow_L", "brow_R",
    "cheek_L", "cheek_R", "jaw", "nose", "ear_L", "ear_R", "neck_seam", "face",
)


@dataclass(frozen=True)
class _Feature:
    """A grid block replaced by rings around a hole (in column / height coordinates)."""
    name: str
    columns: tuple[int, int]   # first and last column of the block (may be negative)
    rows: tuple[int, int]      # first and last vertex row
    hole: tuple[float, float]  # hole semi-axes: columns, metres
    rings: tuple[float, ...]   # inner loops, as fractions of the way from block edge to hole


# The character's left is +X (they face -Y). Columns 1..5 put the left eye at about 8-45 degrees.
_FEATURES: tuple[_Feature, ...] = (
    _Feature("eye_L", (1, 5), (9, 13), (1.45, 0.0135), (0.3, 0.55, 0.78, 1.0)),
    _Feature("eye_R", (-5, -1), (9, 13), (1.45, 0.0135), (0.3, 0.55, 0.78, 1.0)),
    _Feature("mouth", (-2, 2), (5, 7), (1.7, 0.0015), (0.3, 0.55, 0.78, 1.0)),
)


def _square_point(u: float) -> tuple[float, float]:
    """Column coordinate -> point on the [-1, 1]^2 square's border (front middle at u = 0)."""
    side = COLUMNS // 4
    half = side // 2
    u = u % COLUMNS
    step = 2.0 / side
    if u < half:
        return u * step, -1.0
    if u < half + side:
        return 1.0, -1.0 + (u - half) * step
    if u < half + 2 * side:
        return 1.0 - (u - half - side) * step, 1.0
    if u < half + 3 * side:
        return -1.0, 1.0 - (u - half - 2 * side) * step
    return -1.0 + (u - half - 3 * side) * step, -1.0


def _disk(a: float, b: float) -> tuple[float, float]:
    """Square [-1, 1]^2 -> unit disk (elliptical grid mapping)."""
    return a * math.sqrt(max(0.0, 1.0 - b * b / 2.0)), b * math.sqrt(max(0.0, 1.0 - a * a / 2.0))


def _direction(u: float) -> tuple[float, float]:
    """Horizontal direction of column coordinate ``u`` (x, y), unit length; -Y is forward."""
    x, y = _disk(*_square_point(u))
    length = math.hypot(x, y)
    return x / length, y / length


def _profile(z: float) -> tuple[float, float, float]:
    zs = [p[0] for p in PROFILE]
    z = min(max(z, zs[0]), zs[-1])
    w = float(np.interp(z, zs, [p[1] for p in PROFILE]))
    f = float(np.interp(z, zs, [p[2] for p in PROFILE]))
    b = float(np.interp(z, zs, [p[3] for p in PROFILE]))
    return w, f, b


def _bump(angle: float, z: float, angle0: float, z0: float, angle_width: float, z_width: float) -> float:
    return math.exp(-((angle - angle0) / angle_width) ** 2 - ((z - z0) / z_width) ** 2)


def _surface(u: float, z: float, scale: float = 1.0) -> tuple[float, float, float]:
    """Head surface point at column coordinate ``u`` and height ``z`` (``scale`` < 1: inside)."""
    dx, dy = _direction(u)
    w, f, b = _profile(z)
    x = w * dx * scale
    y = (f if dy < 0.0 else b) * dy * scale
    if dy < 0.0:
        angle = math.atan2(dx, -dy)  # 0 straight ahead, positive to the left (+X)
        # Nose and bridge forward, eye sockets back, lips slightly forward.
        y -= 0.014 * _bump(angle, z, 0.0, 0.064, 0.12, 0.011)
        y -= 0.004 * _bump(angle, z, 0.0, 0.090, 0.09, 0.022)
        y += 0.004 * _bump(abs(angle), z, 0.45, 0.100, 0.22, 0.018)
        y -= 0.003 * _bump(angle, z, 0.0, 0.040, 0.25, 0.010)
    return x, y, z


def _cap_point(a: float, b: float) -> tuple[float, float, float]:
    """Cap point for square coordinates (a, b): the top ring at the border, the crown at 0."""
    x, y = _disk(a, b)
    rho = min(1.0, math.hypot(x, y))
    if rho < 1e-12:
        return 0.0, 0.0, CROWN_Z
    w, f, back = _profile(ROW_Z[-1])
    px = w * x
    py = (f if y < 0.0 else back) * y
    return px, py, ROW_Z[-1] + (CROWN_Z - ROW_Z[-1]) * math.sqrt(max(0.0, 1.0 - rho * rho))


@dataclass
class _Cage:
    co: list[tuple[float, float, float]] = field(default_factory=list)
    faces: list[tuple[int, ...]] = field(default_factory=list)
    face_uv_kind: list[str] = field(default_factory=list)  # "face", "side" or "cap"
    groups: dict[str, dict[int, float]] = field(default_factory=dict)
    landmarks: dict[str, int] = field(default_factory=dict)
    params: dict[int, tuple[float, float]] = field(default_factory=dict)  # (u, z) per vertex

    def add(self, point: tuple[float, float, float], u: float | None = None, z: float | None = None) -> int:
        self.co.append(point)
        index = len(self.co) - 1
        if u is not None and z is not None:
            self.params[index] = (u, z)
        return index

    def weight(self, group: str, index: int, value: float) -> None:
        weights = self.groups.setdefault(group, {})
        weights[index] = max(weights.get(index, 0.0), value)


def _column(k: int) -> int:
    return k % COLUMNS


def _in_block_interior(feature: _Feature, row: int, k: int) -> bool:
    k0, k1 = feature.columns
    r0, r1 = feature.rows
    ks = [kk % COLUMNS for kk in range(k0 + 1, k1)]
    return r0 < row < r1 and k % COLUMNS in ks


def _in_block_face(feature: _Feature, row: int, k: int) -> bool:
    """Whether the grid quad with lower-left corner (row, k) lies inside the block."""
    k0, k1 = feature.columns
    r0, r1 = feature.rows
    return r0 <= row < r1 and k % COLUMNS in [kk % COLUMNS for kk in range(k0, k1)]


def _build_cage() -> _Cage:
    cage = _Cage()
    rows = len(ROW_Z)
    grid: dict[tuple[int, int], int] = {}

    def signed(k: int) -> int:
        k %= COLUMNS
        return k - COLUMNS if k > COLUMNS // 2 else k

    # Grid vertices (right half computed, left half mirrored, so symmetry is exact).
    for row, z in enumerate(ROW_Z):
        for k in range(COLUMNS):
            if any(_in_block_interior(f, row, k) for f in _FEATURES):
                continue
            s = signed(k)
            x, y, zz = _surface(abs(s), z)
            point = (math.copysign(x, s) if s != 0 and k != COLUMNS // 2 else 0.0, y, zz)
            grid[row, k] = cage.add(point, float(s), z)

    # Grid quads, except inside feature blocks.
    for row in range(rows - 1):
        for k in range(COLUMNS):
            if any(_in_block_face(f, row, k) for f in _FEATURES):
                continue
            k1 = _column(k + 1)
            cage.faces.append((grid[row, k], grid[row, k1], grid[row + 1, k1], grid[row + 1, k]))
            face_rows = 3 <= row < 15 and abs(signed(k) + 0.5) < 6.5
            cage.face_uv_kind.append("face" if face_rows else "side")

    # Feature rings.
    rings: dict[str, list[list[int]]] = {}
    for feature in _FEATURES:
        k0, k1 = feature.columns
        r0, r1 = feature.rows
        loop: list[tuple[int, int]] = []
        loop += [(r0, k) for k in range(k0, k1)]
        loop += [(r, k1) for r in range(r0, r1)]
        loop += [(r1, k) for k in range(k1, k0, -1)]
        loop += [(r, k0) for r in range(r1, r0, -1)]
        outer = [grid[r, _column(k)] for r, k in loop]
        uc, zc = (k0 + k1) / 2.0, (ROW_Z[r0] + ROW_Z[r1]) / 2.0
        half_u, half_z = (k1 - k0) / 2.0, (ROW_Z[r1] - ROW_Z[r0]) / 2.0
        loops = [outer]
        for t in feature.rings:
            ring: list[int] = []
            for r, k in loop:
                u, z = float(k), ROW_Z[r]
                angle = math.atan2((z - zc) / half_z, (u - uc) / half_u)
                hu = uc + feature.hole[0] * math.cos(angle)
                hz = zc + feature.hole[1] * math.sin(angle)
                pu, pz = u + (hu - u) * t, z + (hz - z) * t
                if feature.name == "eye_R":
                    # Mirror of the left eye's vertex, for exact symmetry.
                    x, y, zz = _surface(-pu, pz)
                    point = (-x, y, zz)
                else:
                    point = _surface(pu, pz)
                    if feature.name == "mouth" and abs(pu) < 1e-12:
                        point = (0.0, point[1], point[2])
                ring.append(cage.add(point, pu, pz))
            loops.append(ring)
        for outer_loop, inner_loop in itertools.pairwise(loops):
            n = len(outer_loop)
            for m in range(n):
                cage.faces.append((outer_loop[m], outer_loop[(m + 1) % n],
                                   inner_loop[(m + 1) % n], inner_loop[m]))
                cage.face_uv_kind.append("face")
        rings[feature.name] = loops

    # Cap: a grid whose border is the top row.
    side = COLUMNS // 4
    top = rows - 1
    border: dict[tuple[int, int], int] = {}
    for k in range(COLUMNS):
        a, b = _square_point(k)
        border[round(a * side / 2), round(b * side / 2)] = grid[top, k]
    cap: dict[tuple[int, int], int] = {}
    half = side // 2
    for ia in range(-half, half + 1):
        for ib in range(-half, half + 1):
            if (ia, ib) in border:
                cap[ia, ib] = border[ia, ib]
                continue
            x, y, z = _cap_point(abs(ia) / half, ib / half)
            cap[ia, ib] = cage.add((math.copysign(x, ia) if ia != 0 else 0.0, y, z))
    for ia in range(-half, half):
        for ib in range(-half, half):
            cage.faces.append((cap[ia, ib], cap[ia + 1, ib], cap[ia + 1, ib + 1], cap[ia, ib + 1]))
            cage.face_uv_kind.append("cap")

    _assign_groups(cage, grid, rings)
    _assign_landmarks(cage, grid, rings, cap)
    return cage


def _assign_groups(cage: _Cage, grid: dict[tuple[int, int], int], rings: dict[str, list[list[int]]]) -> None:
    def cells(rows: range, columns: range, mirror: bool = False) -> list[int]:
        found: list[int] = []
        for r in rows:
            for k in columns:
                key = (r, _column(-k if mirror else k))
                if key in grid:
                    found.append(grid[key])
        return found

    for side, mirror in (("L", False), ("R", True)):
        loops = rings[f"eye_{side}"]
        zc = (ROW_Z[9] + ROW_Z[13]) / 2.0
        for level, loop in enumerate(loops):
            for v in loop:
                cage.weight(f"eye_ring_{side}", v, 0.5 if level == 0 else 1.0)
                if level >= 1:
                    lid = "lid_upper" if cage.co[v][2] > zc else "lid_lower"
                    cage.weight(f"{lid}_{side}", v, 1.0 if level >= 2 else 0.5)
        for v in cells(range(4, 9), range(2, 4), mirror):
            cage.weight(f"nasolabial_{side}", v, 1.0)
        for v in cells(range(14, 16), range(1, 6), mirror):
            cage.weight(f"brow_{side}", v, 1.0)
        for v in cells(range(13, 14), range(1, 6), mirror):
            cage.weight(f"brow_{side}", v, 0.5)
        for v in cells(range(5, 10), range(4, 9), mirror):
            cage.weight(f"cheek_{side}", v, 1.0)
        for v in cells(range(9, 14), range(9, 12), mirror):
            cage.weight(f"ear_{side}", v, 1.0)

    zc = (ROW_Z[5] + ROW_Z[7]) / 2.0
    for level, loop in enumerate(rings["mouth"]):
        for v in loop:
            cage.weight("mouth_ring", v, 0.5 if level == 0 else 1.0)
            if level >= 1:
                z = cage.co[v][2]
                if abs(z - zc) < 1e-9:
                    cage.weight("lip_upper", v, 0.5)
                    cage.weight("lip_lower", v, 0.5)
                else:
                    cage.weight("lip_upper" if z > zc else "lip_lower", v, 1.0)
            if level >= 1 and cage.co[v][2] < zc:
                cage.weight("jaw", v, 1.0)
    for v in cells(range(2, 3), range(-12, 13)):
        cage.weight("jaw", v, 0.5)
    for v in cells(range(3, 5), range(-12, 13)):
        cage.weight("jaw", v, 1.0)
    for v in cells(range(5, 6), range(-12, 13)):
        cage.weight("jaw", v, 0.5)
    for v in cells(range(7, 13), range(-1, 2)):
        cage.weight("nose", v, 1.0)
    for v in cells(range(7, 10), range(-2, 3)):
        cage.weight("nose", v, 0.5)
    for v in cells(range(1), range(COLUMNS)):
        cage.weight("neck_seam", v, 1.0)
    for v in cells(range(3, 16), range(-6, 7)):
        cage.weight("face", v, 1.0)
    for name in ("eye_L", "eye_R", "mouth"):
        for loop in rings[name]:
            for v in loop:
                cage.weight("face", v, 1.0)


def _assign_landmarks(cage: _Cage, grid: dict[tuple[int, int], int], rings: dict[str, list[list[int]]],
                      cap: dict[tuple[int, int], int]) -> None:
    co = cage.co
    for side, sign in (("L", 1.0), ("R", -1.0)):
        hole = rings[f"eye_{side}"][-1]
        cage.landmarks[f"eye_inner_{side}"] = min(hole, key=lambda v: sign * co[v][0])
        cage.landmarks[f"eye_outer_{side}"] = max(hole, key=lambda v: sign * co[v][0])
        cage.landmarks[f"eye_top_{side}"] = max(hole, key=lambda v: (round(co[v][2], 9), -abs(co[v][0])))
        cage.landmarks[f"eye_bottom_{side}"] = min(hole, key=lambda v: (round(co[v][2], 9), abs(co[v][0])))
        mirror = -1 if side == "R" else 1
        cage.landmarks[f"brow_mid_{side}"] = grid[14, _column(3 * mirror)]
        cage.landmarks[f"ear_top_{side}"] = grid[12, _column(10 * mirror)]
        cage.landmarks[f"jaw_angle_{side}"] = grid[4, _column(8 * mirror)]
    mouth = rings["mouth"][-1]
    cage.landmarks["mouth_corner_L"] = max(mouth, key=lambda v: co[v][0])
    cage.landmarks["mouth_corner_R"] = min(mouth, key=lambda v: co[v][0])
    centre = [v for v in mouth if co[v][0] == 0.0]
    cage.landmarks["lip_top"] = max(centre, key=lambda v: co[v][2])
    cage.landmarks["lip_bottom"] = min(centre, key=lambda v: co[v][2])
    cage.landmarks["nose_tip"] = grid[8, 0]
    cage.landmarks["chin"] = grid[3, 0]
    cage.landmarks["forehead"] = grid[16, 0]
    cage.landmarks["crown"] = cap[0, 0]
    cage.landmarks["neck_front"] = grid[1, 0]
    cage.landmarks["neck_back"] = grid[1, COLUMNS // 2]


def _face_uvs(cage: _Cage) -> list[tuple[float, float]]:
    """One UV per face corner: front projection for the face, cylinder for the sides, cap."""
    co = np.array(cage.co)
    face_corners = [v for face, kind in zip(cage.faces, cage.face_uv_kind, strict=True) if kind == "face"
                    for v in face]
    fx = co[face_corners, 0]
    fz = co[face_corners, 2]
    face_scale = 0.46 / max(float(fx.max() - fx.min()), float(fz.max() - fz.min()))
    z0, z1 = ROW_Z[0], ROW_Z[-1]
    uvs: list[tuple[float, float]] = []
    for face, kind in zip(cage.faces, cage.face_uv_kind, strict=True):
        if kind == "face":
            uvs += [(0.52 + (co[v, 0] - float(fx.min())) * face_scale,
                     0.27 + (co[v, 2] - float(fz.min())) * face_scale) for v in face]
        elif kind == "side":
            # Angle from the back, growing with the columns (counter-clockwise seen from above),
            # so the seam runs down the back of the head and the faces keep their winding.
            angles = [math.atan2(-co[v, 0], co[v, 1]) % (2.0 * math.pi) for v in face]
            if max(angles) - min(angles) > math.pi:
                angles = [a if a > math.pi else a + 2.0 * math.pi for a in angles]
            uvs += [(0.49 * a / (2.0 * math.pi), 0.78 * (co[v, 2] - z0) / (z1 - z0))
                    for a, v in zip(angles, face, strict=True)]
        else:
            uvs += [(0.12 + 0.6 * co[v, 0], 0.89 + 0.6 * co[v, 1]) for v in face]
    return uvs


def reference_head() -> tuple[npt.NDArray[np.float64], dict[str, int]]:
    """
    The template cage's vertex positions and landmark indices, without making Blender data:
    the template's shape, for lining it up with a sculpt (``guess_landmarks``).
    """
    cage = _build_cage()
    return np.array(cage.co, dtype=np.float64), dict(cage.landmarks)


def _cage_mesh(name: str) -> tuple[bpy.types.Mesh, dict[str, int], dict[str, dict[int, float]]]:
    cage = _build_cage()
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(cage.co, [], cage.faces)
    uv = mesh.uv_layers.new(name="UVMap")
    assert uv is not None
    flat = [c for pair in _face_uvs(cage) for c in pair]
    uv.data.foreach_set("uv", flat)
    if mesh.validate(verbose=True):
        bpy.data.meshes.remove(mesh)
        raise RuntimeError("the head cage tables build an invalid mesh")
    mesh.update()
    return mesh, cage.landmarks, cage.groups


def _subdivided(obj: bpy.types.Object, levels: int) -> bpy.types.Mesh:
    modifier = obj.modifiers.new("subdivide", 'SUBSURF')
    assert isinstance(modifier, bpy.types.SubsurfModifier)
    modifier.levels = levels
    modifier.render_levels = levels
    modifier.subdivision_type = 'CATMULL_CLARK'
    modifier.boundary_smooth = 'ALL'
    modifier.uv_smooth = 'NONE'  # Linear: smoothing folds the UVs at the thin mouth slit.
    depsgraph = bpy.context.evaluated_depsgraph_get()
    depsgraph.update()
    mesh = bpy.data.meshes.new_from_object(obj.evaluated_get(depsgraph), preserve_all_data_layers=True,
                                           depsgraph=depsgraph)
    obj.modifiers.remove(modifier)
    return mesh


def anime_head(*, name: str = "AnimeHead", subdivisions: int = 1, part: str | None = None) -> bpy.types.Object:
    """
    Create the anime head template: an all-quad head and neck with edge loops for animation.

    Face forward -Y, up +Z, chin at z = 0, crown at 0.25 m, the neck below, symmetric about
    x = 0. Open holes for the eyes (eyeballs are separate), a mouth slit and the neck. Each eye
    and the mouth sit inside four concentric quad loops (poles only at the loops' outer
    corners). It is meant to be fitted onto a sculpt with ``fit_template``.

    Carries: ``obj["agent_template"] = "anime_head_v1"``; ``obj["agent_landmarks"]`` (name ->
    vertex index, names in ``LANDMARKS``); vertex groups ``VERTEX_GROUPS``; UV map "UVMap" (the
    face projected from the front on the right half, the rest unwrapped around the head with
    the seam at the back, the cap top left); parts (``agent.parts``) ``face``, ``ear_L`` and
    ``ear_R`` (the faces of those vertex groups), ``neck`` (below 2 cm under the chin) and
    ``head`` (the rest).

    :param name: Object and mesh name.
    :param subdivisions: Catmull-Clark levels applied to the cage (0 = the cage, about 1,200
        quads; each level multiplies the faces by 4).
    :param part: Put every face in this one part instead.
    """
    if not 0 <= subdivisions <= 4:
        raise ValueError(f"subdivisions must be between 0 and 4, not {subdivisions}")
    own_part = None if part is None else check_name(part)
    mesh, landmarks, groups = _cage_mesh(name)
    obj = bpy.data.objects.new(name, mesh)
    try:
        bpy.context.scene.collection.objects.link(obj)
        for group_name in VERTEX_GROUPS:
            group = obj.vertex_groups.new(name=group_name)
            by_weight: dict[float, list[int]] = {}
            for v, w in groups.get(group_name, {}).items():
                by_weight.setdefault(w, []).append(v)
            for w, verts in by_weight.items():
                group.add(verts, w, 'REPLACE')

        if subdivisions > 0:
            cage_count = len(mesh.vertices)
            cage_co = _co(mesh)
            obj.data = _subdivided(obj, subdivisions)
            bpy.data.meshes.remove(mesh)
            mesh = obj.data
            assert isinstance(mesh, bpy.types.Mesh)
            mesh.name = name  # The cage held the name until now.
            # Subdivision keeps the cage vertices first, in order (moved onto the smoother surface).
            moved = np.linalg.norm(_co(mesh)[:cage_count] - cage_co, axis=1)
            if float(moved.max()) > 0.02:
                raise RuntimeError("subdivision reordered the cage vertices; landmarks would be wrong")
        if own_part is not None:
            _ = stamp(obj, own_part)
        else:
            _ = assign(obj, _head_parts(obj))
    except BaseException:
        bpy.data.objects.remove(obj)
        if mesh.users == 0:
            bpy.data.meshes.remove(mesh)
        raise
    obj["agent_template"] = TEMPLATE_ID
    obj["agent_landmarks"] = dict(landmarks)
    return obj


def _head_parts(obj: bpy.types.Object) -> list[str]:
    """Each face's part on the template head: the group most of its weight is in, else by height."""
    mesh = obj.data
    assert isinstance(mesh, bpy.types.Mesh)
    regions = ("ear_L", "ear_R", "face")
    index = {obj.vertex_groups[name].index: k for k, name in enumerate(regions)}
    weights = np.zeros((len(regions), len(mesh.vertices)))
    for vertex in mesh.vertices:
        for element in vertex.groups:
            k = index.get(element.group)
            if k is not None:
                weights[k, vertex.index] = element.weight
    corners = np.zeros(len(mesh.loops), dtype=np.int64)
    mesh.loops.foreach_get("vertex_index", corners)
    totals = np.zeros(len(mesh.polygons), dtype=np.int64)
    mesh.polygons.foreach_get("loop_total", totals)
    owner = np.repeat(np.arange(len(totals)), totals)  # each corner's face

    def mean(values: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        return np.bincount(owner, weights=values[corners], minlength=len(totals)) / totals

    height = mean(_co(mesh)[:, 2])
    found = np.where(height < ROW_Z[2], "neck", "head").astype(object)
    for k in reversed(range(len(regions))):  # the ears before the face
        found[mean(weights[k]) > 0.5] = regions[k]
    return [str(label) for label in found]


def _co(mesh: bpy.types.Mesh) -> npt.NDArray[np.float64]:
    co = np.zeros(len(mesh.vertices) * 3, dtype=np.float64)
    mesh.vertices.foreach_get("co", co)
    return co.reshape(-1, 3)
