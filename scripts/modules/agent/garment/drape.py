# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Putting a garment on a body: arranging its flat panels around the body (``arrange``,
``arrange_humanoid``), sewing and draping them with the XPBD solver (``drape``), welding the
sewn seams (``weld_seams``) and skinning the result to the body's skeleton
(``bind_to_avatar``).

Draping runs in two phases: sewing, without gravity, while the seams' rest lengths shrink to
zero and pull the panels together around the body; then settling, with gravity. Rest lengths
come from the flat pattern (``pattern_co``), so the cloth keeps its cut: a seam can close only as
far as its panels allow, and a waist that is cut narrower than the body grips it. Garments
already draped (lower layers) can be passed as colliders, so outfits are built inside out.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import _agent
import bmesh
import bpy
import numpy as np
import numpy.typing as npt
from mathutils import Vector
from mathutils.bvhtree import BVHTree

from .._numbers import finite, shown
from .._result import returns
from ..schema import suggest
from .fabric import FABRICS, Fabric
from .pattern import pattern_of, require_unchanged, seam_pairs

__all__ = ("SLOTS", "arrange", "arrange_humanoid", "bind_to_avatar", "drape", "weld_seams")

F32 = npt.NDArray[np.float32]
_Element = bmesh.types.BMVert | bmesh.types.BMEdge | bmesh.types.BMFace
F64 = npt.NDArray[np.float64]
I32 = npt.NDArray[np.int32]

#: Slots of ``arrange_humanoid``: where on a humanoid (UE mannequin bone names) each goes.
SLOTS: dict[str, str] = {
    "torso_front": "front of the torso, from the pelvis to the base of the neck",
    "torso_back": "back of the torso",
    "hips_front": "front of the hips, hanging from the waist (skirts)",
    "hips_back": "back of the hips",
    "leg_r_front": "front of the right leg, from the ankle up to the waist (trousers)",
    "leg_r_back": "back of the right leg",
    "leg_l_front": "front of the left leg",
    "leg_l_back": "back of the left leg",
    "sleeve_r": "round the right arm, from the wrist to the shoulder, underarm seam below",
    "sleeve_l": "round the left arm",
}


# --------------------------------------------------------------------------------------------
# Data


def _cross(a: Vector, b: Vector) -> Vector:
    """3D cross product (``Vector.cross`` is typed to also return a float, for 2D vectors)."""
    return Vector((a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x))


def _vec(value: Sequence[float] | Vector) -> Vector:
    return Vector((float(value[0]), float(value[1]), float(value[2])))


def _mesh(obj: bpy.types.Object, arg: str) -> bpy.types.Mesh:
    if obj.type != 'MESH':
        raise TypeError(f"{arg} must be a mesh object, not {obj.type}")
    if obj.mode == 'EDIT':
        raise ValueError(f"{obj.name!r} is in Edit Mode; leave it first")
    mesh = obj.data
    assert isinstance(mesh, bpy.types.Mesh)
    return mesh


def _pattern_data(garment: bpy.types.Object) -> tuple[F64, npt.NDArray[np.int64]]:
    mesh = _mesh(garment, "garment")
    if "pattern_co" not in mesh.attributes or "panel" not in mesh.attributes:
        raise ValueError(f"{garment.name!r} has no pattern data (make it with agent.garment.build_pattern)")
    co_attr, panel_attr = mesh.attributes["pattern_co"], mesh.attributes["panel"]
    if not isinstance(co_attr, bpy.types.Float2Attribute) or not isinstance(panel_attr, bpy.types.IntAttribute):
        raise TypeError(f"{garment.name!r}'s pattern_co / panel attributes have the wrong types")
    require_unchanged(garment)
    co = np.zeros(len(mesh.vertices) * 2, dtype=np.float64)
    co_attr.data.foreach_get("vector", co)
    ids = np.zeros(len(mesh.vertices), dtype=np.int64)
    panel_attr.data.foreach_get("value", ids)
    return co.reshape(-1, 2), ids


def _positions(mesh: bpy.types.Mesh) -> F64:
    co = np.zeros(len(mesh.vertices) * 3, dtype=np.float64)
    mesh.vertices.foreach_get("co", co)
    return co.reshape(-1, 3)


def _to_world(co: F64, obj: bpy.types.Object) -> F64:
    matrix = np.array(obj.matrix_world, dtype=np.float64)
    return co @ matrix[:3, :3].T + matrix[:3, 3]


def _set_world_positions(garment: bpy.types.Object, world: F64, which: npt.NDArray[np.bool_] | None = None) -> None:
    mesh = _mesh(garment, "garment")
    if mesh.shape_keys is not None:
        raise ValueError(f"{garment.name!r} has shape keys; arrange and drape it before adding any")
    inverse = np.linalg.inv(np.array(garment.matrix_world, dtype=np.float64))
    local = world @ inverse[:3, :3].T + inverse[:3, 3]
    if which is not None:
        current = _positions(mesh)
        current[which] = local
        local = current
    mesh.vertices.foreach_set("co", local.astype(np.float32).ravel())
    mesh.update()


def _world_tris(obj: bpy.types.Object, depsgraph: bpy.types.Depsgraph) -> tuple[F32, I32]:
    """An object's evaluated triangles in world space, wound outwards."""
    evaluated = obj.evaluated_get(depsgraph)
    mesh = evaluated.to_mesh()
    if mesh is None:
        raise ValueError(f"{obj.name!r} has no mesh to collide with")
    try:
        mesh.calc_loop_triangles()
        co = np.zeros(len(mesh.vertices) * 3, dtype=np.float64)
        mesh.vertices.foreach_get("co", co)
        tris = np.zeros(len(mesh.loop_triangles) * 3, dtype=np.int32)
        mesh.loop_triangles.foreach_get("vertices", tris)
    finally:
        evaluated.to_mesh_clear()
    matrix = np.array(evaluated.matrix_world, dtype=np.float64)
    world = co.reshape(-1, 3) @ matrix[:3, :3].T + matrix[:3, 3]
    tris = tris.reshape(-1, 3)
    if np.linalg.det(matrix[:3, :3]) < 0.0:
        tris = tris[:, ::-1].copy()
    return world.astype(np.float32), tris


# --------------------------------------------------------------------------------------------
# Arrangement


def arrange(garment: bpy.types.Object, panel: str, *, around: bpy.types.Object, axis_from: Sequence[float] | Vector,
            axis_to: Sequence[float] | Vector, side: float = 0.0, clearance: float = 0.03, height: float = 0.0,
            span: float = math.pi, front: Sequence[float] | Vector | None = None) -> float:
    """
    Wrap one panel of ``garment`` onto a cylinder around ``around`` (the body), ready to sew.

    The cylinder's axis runs from ``axis_from`` to ``axis_to`` (world points). The panel's top
    edge (its highest pattern y) sits at ``axis_to`` plus ``height`` along the axis, and the
    pattern runs down the axis from there. Its pattern x wraps round the axis at true length,
    centred on the direction ``side``: an angle in radians round the axis from ``front``
    (default: ``around``'s -Y axis, the way Blender characters face), counter-clockwise looking
    down the axis, so pi / 2 is the body's left for an upright body. The panel's outside faces
    away from the axis.

    The radius is the body's largest distance from the axis over the panel's height range,
    measured by rays, plus ``clearance``, and at least the panel's width / ``span``, so the
    panel covers at most ``span`` radians and panels that meet at their seams do not overlap.

    :return: The cylinder's radius, in metres.
    :raises ValueError: For an unknown panel, a zero-length axis, ``front`` along the axis, or a
        garment that is not a pattern or has shape keys.
    """
    _mesh(around, "around")
    panels, _ = pattern_of(garment)
    names = [p.name for p in panels]
    if panel not in names:
        raise ValueError(f"{garment.name!r} has no panel {panel!r}{suggest(panel, names)}; panels: {', '.join(names)}")
    if not (clearance >= 0.0 and span > 0.0):
        raise ValueError("clearance must not be negative and span must be positive")
    co, ids = _pattern_data(garment)
    mine = ids == names.index(panel)
    start, end = _vec(axis_from), _vec(axis_to)
    axis = end - start
    if axis.length < 1e-6:
        raise ValueError("axis_from and axis_to are the same point")
    up = axis.normalized()
    ref = _vec(front) if front is not None else around.matrix_world.to_3x3() @ Vector((0.0, -1.0, 0.0))
    ref = ref - up * ref.dot(up)
    if ref.length < 1e-6:
        raise ValueError("front lies along the axis; give a front direction across it")
    ref.normalize()
    left = _cross(up, ref)

    x, y = co[mine, 0], co[mine, 1]
    centre_x = 0.5 * (float(x.min()) + float(x.max()))
    width = float(x.max() - x.min())
    along = axis.length + (y - float(y.max())) + height

    depsgraph = bpy.context.evaluated_depsgraph_get()
    body_co, body_tris = _world_tris(around, depsgraph)
    tree = BVHTree.FromPolygons(body_co.tolist(), body_tris.tolist())
    far = 4.0 * float(np.ptp(body_co, axis=0).max()) + axis.length
    body_radius = 0.0
    for h in np.linspace(float(along.min()), float(along.max()), 9):
        centre = start + up * float(h)
        for angle in np.linspace(0.0, 2.0 * math.pi, 32, endpoint=False):
            direction = ref * math.cos(angle) + left * math.sin(angle)
            hit, _normal, _index, distance = tree.ray_cast(centre + direction * far, -direction, far)
            if hit is not None and distance is not None:
                body_radius = max(body_radius, far - distance)
    radius = max(body_radius + clearance, width / span)

    angle = side + (x - centre_x) / radius
    ref_np, left_np, up_np = np.array(ref), np.array(left), np.array(up)
    radial = np.cos(angle)[:, None] * ref_np + np.sin(angle)[:, None] * left_np
    world = np.array(start) + along[:, None] * up_np + radial * radius
    _set_world_positions(garment, world, mine)
    return radius


def _bone_head(armature: bpy.types.Object, names: Sequence[str]) -> Vector | None:
    pose = armature.pose
    assert pose is not None
    for name in names:
        bone = pose.bones.get(name)
        if bone is not None:
            return armature.matrix_world @ bone.head
    return None


def _need(armature: bpy.types.Object, names: Sequence[str]) -> Vector:
    head = _bone_head(armature, names)
    if head is None:
        raise ValueError(f"{armature.name!r} has none of the bones {', '.join(names)}")
    return head


@returns(dynamic=True)
def arrange_humanoid(garment: bpy.types.Object, armature: bpy.types.Object, avatar: bpy.types.Object,
                     slots: Mapping[str, str], *, clearance: float = 0.03) -> dict[str, float]:
    """
    Arrange several panels on a humanoid with UE mannequin bone names (``pelvis``,
    ``spine_01``-``spine_03``, ``neck_01``, ``thigh_l``, ``foot_l``, ``upperarm_l``, ``hand_l`` and
    so on), by slot: ``slots`` maps a panel name to a key of ``SLOTS``. Front is the armature's
    -Y axis. See ``arrange`` for how each panel is placed.

    :return: Panel name to the radius used.
    :raises ValueError: For an unknown slot or panel, or a bone a slot needs that the armature
        lacks. The garment is left as it was.
    """
    if armature.type != 'ARMATURE':
        raise TypeError(f"armature must be an armature object, not {armature.type}")
    for slot in slots.values():
        if slot not in SLOTS:
            raise ValueError(f"unknown slot {slot!r}{suggest(slot, SLOTS)}; slots: {', '.join(SLOTS)}")
    mesh = _mesh(garment, "garment")
    before = _positions(mesh)
    try:
        return _arrange_slots(garment, armature, avatar, slots, clearance)
    except BaseException:
        if len(mesh.vertices) == len(before) and mesh.shape_keys is None:
            mesh.vertices.foreach_set("co", before.astype(np.float32).ravel())
            mesh.update()
        raise


def _arrange_slots(garment: bpy.types.Object, armature: bpy.types.Object, avatar: bpy.types.Object,
                   slots: Mapping[str, str], clearance: float) -> dict[str, float]:
    front = armature.matrix_world.to_3x3() @ Vector((0.0, -1.0, 0.0))
    pelvis = _need(armature, ("pelvis", "hips", "Hips"))
    neck = _need(armature, ("neck_01", "neck", "head"))
    waist = _bone_head(armature, ("spine_02", "spine_01")) or pelvis.lerp(neck, 0.25)
    up = (neck - pelvis).normalized()
    radii: dict[str, float] = {}
    for panel, slot in slots.items():
        side = math.pi if slot.endswith("back") else 0.0
        span = math.pi
        if slot.startswith("torso"):
            start, end = pelvis, neck
        elif slot.startswith("hips"):
            start, end = waist - up, waist
        elif slot.startswith("leg"):
            s = slot[4]
            ankle = _need(armature, (f"foot_{s}", f"calf_{s}"))
            if _bone_head(armature, (f"foot_{s}",)) is None:
                bone = armature.pose.bones[f"calf_{s}"] if armature.pose else None
                assert bone is not None
                ankle = armature.matrix_world @ bone.tail
            thigh = _need(armature, (f"thigh_{s}",))
            leg_up = (thigh - ankle).normalized()
            start = ankle - leg_up * 0.05
            end = ankle + leg_up * (waist - ankle).dot(leg_up)
        else:  # sleeves: the seam goes under the arm, so the panel's middle faces up
            s = slot[-1]
            start = _need(armature, (f"hand_{s}", f"lowerarm_{s}"))
            end = _need(armature, (f"upperarm_{s}",))
            arm = (end - start).normalized()
            ref = front - arm * front.dot(arm)
            ref.normalize()
            lift = up - arm * up.dot(arm)
            side = math.atan2(lift.dot(_cross(arm, ref)), lift.dot(ref))
            span = 2.0 * math.pi * 0.9
        radii[panel] = arrange(garment, panel, around=avatar, axis_from=start, axis_to=end, side=side,
                               clearance=clearance, span=span, front=front)
    return radii


# --------------------------------------------------------------------------------------------
# Draping


def _fabric(value: Fabric | str, where: str) -> Fabric:
    if isinstance(value, Fabric):
        return value
    if value not in FABRICS:
        raise ValueError(f"{where}: unknown fabric {value!r}{suggest(value, FABRICS)}; fabrics: {', '.join(FABRICS)}")
    return FABRICS[value]


def _wings(tris: I32) -> I32:
    """For each edge shared by two triangles, the two vertices opposite it."""
    edges = np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
    opposite = np.concatenate([tris[:, 2], tris[:, 0], tris[:, 1]])
    key = np.sort(edges, axis=1)
    order = np.lexsort((key[:, 1], key[:, 0]))
    key, opposite = key[order], opposite[order]
    same = np.all(key[1:] == key[:-1], axis=1)
    first = np.flatnonzero(same)
    return np.stack([opposite[first], opposite[first + 1]], axis=1).astype(np.int32)


def _directional(vectors: F64, grains: F64) -> tuple[F64, F64]:
    """Squared cosine and sine of each pattern-space vector's angle to its grain."""
    length = np.maximum(np.linalg.norm(vectors, axis=1), 1e-12)
    cos = np.abs(np.sum(vectors * grains, axis=1)) / length
    cos2 = np.clip(cos * cos, 0.0, 1.0)
    return cos2, 1.0 - cos2


@returns("steps", "seconds", "colors", "max_edge_strain", "mean_edge_strain", "max_attach_gap",
          "min_collider_distance", "penetrations", "volumes", "seam_gap_max")
def drape(garment: bpy.types.Object, avatar: bpy.types.Object, *, colliders: Sequence[bpy.types.Object] = (),
          layer: int = 0, sew_steps: int = 120, settle_steps: int = 180, gravity: float = 9.81,
          substeps: int = 20, fabric: Fabric | str | None = None, self_collision: bool = True) -> dict[str, float]:
    """
    Sew ``garment``'s seams and drape it on ``avatar`` (both as the scene shows them, in world
    space), writing the result into the garment's mesh.

    Arrange the panels first (``arrange``, ``arrange_humanoid``). Rest lengths come from the
    flat pattern, scaled by each fabric's shrinkage along and across its panel's grain; each
    edge's stiffness blends the fabric's warp, weft and shear stiffness by its angle to the
    grain. ``gravity`` pulls along world -Z, at 60 steps a second.

    :param colliders: Garments already draped (lower layers), or other obstacles.
    :param layer: 0 for the layer next to the skin; each layer up keeps one more fabric
        thickness from the body and from what lies under it.
    :param sew_steps: Steps of sewing without gravity: the seams close over the first three
        quarters, then hold.
    :param settle_steps: Steps with gravity afterwards. Gravity ramps up over the first third, so
        the garment settles onto the body instead of dropping onto it: a sudden drop stretches the
        cloth on impact, and friction can then hold it stretched.
    :param fabric: One fabric for every panel (a ``Fabric`` or a name from ``FABRICS``); default:
        each panel's own ``Panel.fabric``.
    :param self_collision: Keep the garment from passing through itself.
    :return: The solver's report for the settled garment (``steps``, ``seconds`` of both
        phases, ``colors``, ``max_edge_strain``, ``mean_edge_strain``, ``max_attach_gap``,
        ``min_collider_distance``, ``penetrations``, ``volumes``) plus ``seam_gap_max`` (metres
        between the farthest seam pair).
    :raises ValueError: For a garment that is not a pattern, has shape keys, was welded or had
        vertices added or removed since ``build_pattern``, an unknown fabric, a negative layer
        or step count, ``substeps`` below 1, gravity that is not finite, a collider with
        non-finite vertices, or a solve that diverged (the garment is then unchanged).
    """
    mesh = _mesh(garment, "garment")
    _mesh(avatar, "avatar")
    if layer < 0 or sew_steps < 0 or settle_steps < 0 or substeps < 1:
        raise ValueError("layer and step counts must not be negative, and substeps must be at least 1")
    if not finite(gravity):
        raise ValueError(f"gravity must be finite, got {shown(gravity)}")
    if mesh.shape_keys is not None:
        raise ValueError(f"{garment.name!r} has shape keys; drape it before adding any")
    panels, _ = pattern_of(garment)
    pairs = seam_pairs(garment)
    flat, ids = _pattern_data(garment)
    fabrics = [_fabric(fabric if fabric is not None else p.fabric, f"panel {p.name!r}") for p in panels]

    world = _to_world(_positions(mesh), garment)
    edges = np.zeros(len(mesh.edges) * 2, dtype=np.int32)
    mesh.edges.foreach_get("vertices", edges)
    edges = edges.reshape(-1, 2)
    mesh.calc_loop_triangles()
    tris = np.zeros(len(mesh.loop_triangles) * 3, dtype=np.int32)
    mesh.loop_triangles.foreach_get("vertices", tris)
    tris = tris.reshape(-1, 3)
    bends = _wings(tris)

    grain_of = np.array([[-math.sin(p.grain), math.cos(p.grain)] for p in panels])
    props = np.array([[f.stretch_warp, f.stretch_weft, f.shear, f.bend, f.density, f.shrink_warp, f.shrink_weft]
                      for f in fabrics])

    def rest_and_dirs(pairs_: I32) -> tuple[F64, F64, F64, npt.NDArray[np.int64]]:
        owner = ids[pairs_[:, 0]]
        vectors = flat[pairs_[:, 1]] - flat[pairs_[:, 0]]
        cos2, sin2 = _directional(vectors, grain_of[owner])
        shrink_warp, shrink_weft = props[owner, 5], props[owner, 6]
        length = np.linalg.norm(vectors, axis=1)
        rest = length * np.sqrt(cos2 * (1.0 - shrink_warp) ** 2 + sin2 * (1.0 - shrink_weft) ** 2)
        return rest, cos2, sin2, owner

    edge_rest, cos2, sin2, owner = rest_and_dirs(edges)
    edge_compliance = (cos2 * cos2 / props[owner, 0] + sin2 * sin2 / props[owner, 1]
                       + cos2 * sin2 / props[owner, 2])
    bend_rest, _, _, bend_owner = rest_and_dirs(bends)
    bend_compliance = np.maximum(bend_rest, 1e-6) ** 2 / props[bend_owner, 3]

    a, b, c = flat[tris[:, 0]], flat[tris[:, 1]], flat[tris[:, 2]]
    areas = 0.5 * np.abs((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0]))
    mass = np.zeros(len(world))
    np.add.at(mass, tris.ravel(), np.repeat(areas * props[ids[tris[:, 0]], 4] / 3.0, 3))
    inv_mass = np.where(mass > 0.0, 1.0 / np.maximum(mass, 1e-12), 0.0).astype(np.float32)

    depsgraph = bpy.context.evaluated_depsgraph_get()
    solids = [_world_tris(avatar, depsgraph)] + [_world_tris(obj, depsgraph) for obj in colliders]
    thickness = max(f.thickness for f in fabrics) * (layer + 1)
    friction = float(np.mean([f.friction for f in fabrics]))
    damping = float(np.mean([f.damping for f in fabrics]))
    spacing = float(np.median(edge_rest)) if len(edge_rest) else 0.015

    positions = world.astype(np.float32).ravel().copy()
    velocities = np.zeros_like(positions)
    common: dict[str, Any] = {
        "edges": edges, "edge_rest": edge_rest.astype(np.float32), "edge_compliance": edge_compliance.astype(np.float32),
        "bends": bends, "bend_rest": bend_rest.astype(np.float32), "bend_compliance": bend_compliance.astype(np.float32),
        "attach": pairs, "attach_compliance": 1e-8, "colliders": solids, "thickness": thickness,
        "friction": friction, "self_radius": 0.3 * spacing if self_collision else 0.0, "substeps": substeps,
        "velocities": velocities,
    }
    sewn = _agent.xpbd_solve(positions, inv_mass, steps=sew_steps, attach_ramp=max(1, sew_steps * 3 // 4),
                             gravity=(0.0, 0.0, 0.0), damping=max(damping, 2.0), **common)
    seconds = sewn["seconds"]
    ramp_chunks = 6
    ramp_steps = settle_steps // 3
    chunk = ramp_steps // ramp_chunks
    for k in range(ramp_chunks if chunk else 0):
        ramped = _agent.xpbd_solve(positions, inv_mass, steps=chunk, gravity=(0.0, 0.0, -gravity * (k + 1) / ramp_chunks),
                                   damping=max(damping, 2.0), **common)
        seconds += ramped["seconds"]
    report = _agent.xpbd_solve(positions, inv_mass, steps=settle_steps - chunk * ramp_chunks,
                               gravity=(0.0, 0.0, -gravity), damping=damping, **common)
    report["seconds"] = seconds + report["seconds"]
    final = positions.reshape(-1, 3).astype(np.float64)
    if not np.isfinite(final).all():
        raise ValueError(f"draping {garment.name!r} diverged (non-finite positions); the garment is unchanged. "
                         "Try more substeps or stiffer fabric")
    gaps = np.linalg.norm(final[pairs[:, 0]] - final[pairs[:, 1]], axis=1) if len(pairs) else np.zeros(1)
    report["seam_gap_max"] = float(gaps.max())
    _set_world_positions(garment, final)
    return report


# --------------------------------------------------------------------------------------------
# After draping


def weld_seams(garment: bpy.types.Object) -> int:
    """
    Merge each sewn seam's vertex pairs into one vertex at their midpoint (vertices where
    several seams meet become one), making the garment one connected surface. UVs stay split
    along the seams. The garment's seam records are removed (it can no longer be draped as a
    pattern).

    :return: How many vertices were merged away.
    """
    mesh = _mesh(garment, "garment")
    pairs = seam_pairs(garment)
    parent = np.arange(len(mesh.vertices))

    def find(v: int) -> int:
        while parent[v] != v:
            parent[v] = parent[parent[v]]
            v = int(parent[v])
        return v

    for va, vb in pairs:
        ra, rb = find(int(va)), find(int(vb))
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    roots = np.array([find(v) for v in range(len(parent))])
    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        bm.verts.ensure_lookup_table()
        targetmap: dict[_Element, _Element] = {}
        order = np.argsort(roots, kind="stable")
        starts = np.flatnonzero(np.r_[True, roots[order][1:] != roots[order][:-1]])
        for members in np.split(order, starts[1:]):
            if len(members) < 2:
                continue
            root = int(roots[members[0]])
            centre = np.mean([_vec(bm.verts[int(m)].co).to_tuple() for m in members], axis=0)
            bm.verts[int(root)].co = Vector((float(centre[0]), float(centre[1]), float(centre[2])))
            for m in members:
                if m != root:
                    targetmap[bm.verts[int(m)]] = bm.verts[int(root)]
        bmesh.ops.weld_verts(bm, targetmap=targetmap)
        bm.to_mesh(mesh)
    finally:
        bm.free()
    mesh.update()
    for key in ("agent_seams", "agent_seam_index"):
        if key in garment:
            del garment[key]
    garment["agent_welded"] = True
    garment["agent_pattern_vertices"] = len(mesh.vertices)
    return len(targetmap)


@returns("bones", "vertices")
def bind_to_avatar(garment: bpy.types.Object, avatar: bpy.types.Object, armature: bpy.types.Object, *,
                   smooth: int = 2, max_influences: int = 4) -> dict[str, int]:
    """
    Skin the garment to ``armature`` by copying the body's weights: each garment vertex takes
    the weights of the nearest point on ``avatar``'s surface (interpolated across that
    triangle), then the weights are smoothed ``smooth`` times over the garment's edges, cut to
    the ``max_influences`` largest and normalised. Adds (or reuses) an Armature modifier, and
    parents the garment to ``armature`` with its world transform kept, as ``agent.skin.bind``
    does (exporters then place it under the skeleton, as engines and USD's SkelRoot expect).

    Bind with the body in the pose the garment was draped on. Only vertex groups named after
    the armature's deform bones are copied.

    :return: ``{"bones": bones used, "vertices": garment vertices weighted}``.
    :raises ValueError: If the avatar has no weights for any deform bone, or its modifiers
        change its vertex count.
    """
    if armature.type != 'ARMATURE':
        raise TypeError(f"armature must be an armature object, not {armature.type}")
    body = _mesh(avatar, "avatar")
    mesh = _mesh(garment, "garment")
    if max_influences < 1 or smooth < 0:
        raise ValueError("max_influences must be at least 1 and smooth not negative")
    arm_data = armature.data
    assert isinstance(arm_data, bpy.types.Armature)
    deform = {bone.name for bone in arm_data.bones if bone.use_deform}
    groups = [g for g in avatar.vertex_groups if g.name in deform]
    if not groups:
        raise ValueError(f"{avatar.name!r} has no vertex groups for {armature.name!r}'s deform bones")
    column = {g.index: k for k, g in enumerate(groups)}
    weights = np.zeros((len(body.vertices), len(groups)))
    for vertex in body.vertices:
        for element in vertex.groups:
            k = column.get(element.group)
            if k is not None:
                weights[vertex.index, k] = element.weight

    depsgraph = bpy.context.evaluated_depsgraph_get()
    body_co, body_tris = _world_tris(avatar, depsgraph)
    if len(body_co) != len(body.vertices):
        raise ValueError(f"{avatar.name!r}'s modifiers change its vertex count; bind needs matching vertices")
    tree = BVHTree.FromPolygons(body_co.tolist(), body_tris.tolist())
    world = _to_world(_positions(mesh), garment)
    result = np.zeros((len(world), len(groups)))
    for v, point in enumerate(world):
        location, _normal, index, _distance = tree.find_nearest(Vector(point))
        if location is None or index is None:
            continue
        corners = body_tris[index]
        p0, p1, p2 = (body_co[k].astype(np.float64) for k in corners)
        e0, e1, ep = p1 - p0, p2 - p0, np.array(location) - p0
        d00, d01, d11 = e0 @ e0, e0 @ e1, e1 @ e1
        d20, d21 = ep @ e0, ep @ e1
        denom = d00 * d11 - d01 * d01
        if abs(denom) < 1e-20:
            bary = np.array([1.0, 0.0, 0.0])
        else:
            w1 = (d11 * d20 - d01 * d21) / denom
            w2 = (d00 * d21 - d01 * d20) / denom
            bary = np.clip(np.array([1.0 - w1 - w2, w1, w2]), 0.0, 1.0)
        result[v] = bary @ weights[corners]

    edges = np.zeros(len(mesh.edges) * 2, dtype=np.int64)
    mesh.edges.foreach_get("vertices", edges)
    edges = edges.reshape(-1, 2)
    degree = np.bincount(edges.ravel(), minlength=len(world)).astype(np.float64)
    for _ in range(smooth):
        total = np.zeros_like(result)
        np.add.at(total, edges[:, 0], result[edges[:, 1]])
        np.add.at(total, edges[:, 1], result[edges[:, 0]])
        neighbours = total / np.maximum(degree, 1.0)[:, None]
        result = np.where(degree[:, None] > 0, 0.5 * result + 0.5 * neighbours, result)
    if len(groups) > max_influences:
        cut = np.argsort(result, axis=1)[:, :-max_influences]
        np.put_along_axis(result, cut, 0.0, axis=1)
    totals = result.sum(axis=1, keepdims=True)
    result = np.divide(result, totals, out=np.zeros_like(result), where=totals > 1e-12)

    used = 0
    for k, group in enumerate(groups):
        weighted = np.flatnonzero(result[:, k] > 1e-4)
        if len(weighted) == 0:
            continue
        target = garment.vertex_groups.get(group.name) or garment.vertex_groups.new(name=group.name)
        target.remove(list(range(len(world))))
        for v in weighted.tolist():
            target.add([v], float(result[v, k]), 'REPLACE')
        used += 1
    modifier = next((m for m in garment.modifiers if m.type == 'ARMATURE'), None)
    if modifier is None:
        modifier = garment.modifiers.new("Armature", 'ARMATURE')
    assert isinstance(modifier, bpy.types.ArmatureModifier)
    modifier.object = armature
    modifier.use_vertex_groups = True
    if garment.parent != armature:
        placed = garment.matrix_world.copy()
        garment.parent = armature
        garment.parent_type = 'OBJECT'
        garment.matrix_parent_inverse = armature.matrix_world.inverted()
        garment.matrix_world = placed
    return {"bones": used, "vertices": int(np.count_nonzero(totals > 1e-12))}
