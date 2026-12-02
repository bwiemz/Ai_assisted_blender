# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Pose-space correctives: RBF pose drivers on shape keys (``add_pose_driver``), corrective shapes
sculpted in a pose (``make_corrective``, ``volume_fix``) and their export for game engines
(``export_pose_drivers``).

The drivers are plain driver expressions (no Python functions), so they evaluate in any
Blender, with Python auto-run off, and in files opened later. They chain through custom
properties on the mesh's shape-key datablock, ``agent_rbf:<driver>:<pose>[:<bone>]``: each
pose's per-bone rotation angle from the current pose, then its kernel value, then each shape
key's weighted sum of the kernels.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import bpy
import numpy as np
import numpy.typing as npt
from mathutils import Quaternion

from .._posing import evaluated_normals, evaluated_positions, posing

__all__ = (
    "KERNELS",
    "add_pose_driver",
    "export_pose_drivers",
    "make_corrective",
    "volume_fix",
)

Array = npt.NDArray[np.float64]
Quat = tuple[float, float, float, float]

#: Kernel name -> (function of distance / radius, driver expression with ``{x}`` for it).
KERNELS: dict[str, tuple[Callable[[Array], Array], str]] = {
    "GAUSSIAN": (lambda x: np.exp(-(x**2)), "exp(-pow({x},2))"),
    "INVERSE_MULTIQUADRIC": (lambda x: 1.0 / np.sqrt(1.0 + x**2), "1/sqrt(1+pow({x},2))"),
}

_PREFIX = "agent_rbf"
_MAX_EXPRESSION = 255  # ChannelDriver.expression holds 256 bytes with the terminator.


def _mesh(obj: bpy.types.Object) -> bpy.types.Mesh:
    if not isinstance(obj.data, bpy.types.Mesh):
        raise TypeError(f"{obj.name!r} is not a mesh object (type {obj.type})")
    return obj.data


def _armature(obj: bpy.types.Object) -> bpy.types.Armature:
    if not isinstance(obj.data, bpy.types.Armature):
        raise TypeError(f"{obj.name!r} is not an armature object (type {obj.type})")
    return obj.data


def _quaternion(value: Sequence[float], what: str) -> Quaternion:
    if len(value) != 4 or not all(math.isfinite(c) for c in value):
        raise ValueError(f"{what}: expected a quaternion (w, x, y, z), not {tuple(value)}")
    q = Quaternion(tuple(float(c) for c in value))
    if q.magnitude < 1e-9:
        raise ValueError(f"{what}: the quaternion is zero")
    return q.normalized()


def _angle(a: Quaternion, b: Quaternion) -> float:
    """Rotation angle between two orientations (0 to pi)."""
    return 2.0 * math.acos(min(1.0, abs(a.dot(b))))


def _prop(*parts: str) -> str:
    return ":".join((_PREFIX, *parts))


def _path(prop: str) -> str:
    return f'["{bpy.utils.escape_identifier(prop)}"]'


def _number(value: float) -> str:
    return f"{value:.6g}"


def _shape_keys(mesh_obj: bpy.types.Object) -> bpy.types.Key:
    mesh = _mesh(mesh_obj)
    if mesh.shape_keys is None:
        mesh_obj.shape_key_add(name="Basis", from_mix=False)
    key = mesh.shape_keys
    assert key is not None
    return key


def _shape_key(mesh_obj: bpy.types.Object, name: str) -> bpy.types.ShapeKey:
    key = _shape_keys(mesh_obj)
    block = key.key_blocks.get(name)
    if block is None:
        block = mesh_obj.shape_key_add(name=name, from_mix=False)
    if block == key.reference_key:
        raise ValueError(f"{name!r} is the basis shape key")
    return block


def _specs(armature_obj: bpy.types.Object) -> dict[str, dict[str, Any]]:
    stored = armature_obj.get(_PREFIX)
    if stored is None:
        return {}
    return {name: json.loads(text) for name, text in stored.items()}


def _remove(armature_obj: bpy.types.Object, name: str) -> None:
    """Remove a pose driver's drivers and properties (its shape keys stay)."""
    spec = _specs(armature_obj).get(name)
    if spec is None:
        return
    mesh_name: str = spec["mesh"]
    key = None
    # (The stubs type BlendDataObjects.get() as always None.)
    if mesh_name in bpy.data.objects and isinstance(mesh := bpy.data.objects[mesh_name].data, bpy.types.Mesh):
        key = mesh.shape_keys
    if key is not None:
        paths = {f'key_blocks["{bpy.utils.escape_identifier(p["shape_key"])}"].value'
                 for p in spec["poses"] if p["shape_key"]}
        own = _prop(name) + ":"
        props = [p for p in key.keys() if p.startswith(own)]  # noqa: SIM118 (an ID is not iterable: keys() lists its custom properties)
        paths |= {_path(p) for p in props}
        if key.animation_data is not None:
            for curve in list(key.animation_data.drivers):
                if curve.data_path in paths:
                    key.animation_data.drivers.remove(curve)
        for p in props:
            del key[p]
    del armature_obj[_PREFIX][name]


def _driver(key: bpy.types.Key, path: str, expression: str) -> bpy.types.Driver:
    curve = key.driver_add(path)
    assert isinstance(curve, bpy.types.FCurve)
    for modifier in list(curve.modifiers):
        curve.modifiers.remove(modifier)
    driver = curve.driver
    assert driver is not None
    driver.type = 'SCRIPTED'
    driver.expression = expression
    return driver


def add_pose_driver(
    armature_obj: bpy.types.Object,
    mesh_obj: bpy.types.Object,
    name: str,
    driver_bones: Sequence[str],
    poses: Sequence[Mapping[str, Any]],
    *,
    kernel: str = "GAUSSIAN",
    radius: float | None = None,
) -> dict[str, Any]:
    """
    Drive shape keys of ``mesh_obj`` from the rotations of ``driver_bones`` by radial basis
    functions: each shape key is 1 in its pose and 0 in the others, blending in between.

    The distance between two poses is the sum over the driver bones of the angle between their
    local rotations; ``kernel`` turns distance / ``radius`` into a pose's influence, and the
    weights solving "each pose gives exactly its own shape" combine them. Bone rotations are read
    in local space with constraints (so IK-driven elbows drive correctives too).

    Calling it again with the same ``name`` replaces that driver. Shape keys named by poses are
    created (empty) if missing.

    :param name: The pose driver's name.
    :param poses: At least two poses ``{"name", "rotations": {bone: (w, x, y, z)},
        "shape_key": str | None}``: driver bones left out of ``rotations`` are at rest. A pose
        without a shape key (such as the rest pose) pins every shape key to 0 there.
    :param kernel: One of ``KERNELS``.
    :param radius: Kernel radius in radians (default: the mean distance between the poses).
    :return: ``{"radius", "weights", "shape_keys"}``: ``weights[i][j]`` multiplies pose i's
        kernel in shape key j's sum.
    :raises TypeError: If the objects are not an armature and a mesh.
    :raises ValueError: For unknown bones, bad quaternions, fewer than two poses, repeated pose
        names or poses, no shape keys, a bad kernel or radius, or more poses than a driver
        expression can hold.
    """
    data = _armature(armature_obj)
    _mesh(mesh_obj)
    bones = list(driver_bones)
    if not bones:
        raise ValueError("no driver bones")
    unknown = [b for b in bones if b not in data.bones]
    if unknown:
        raise ValueError(f"{armature_obj.name!r} has no bones {', '.join(unknown)}")
    if kernel not in KERNELS:
        raise ValueError(f"kernel must be one of {', '.join(KERNELS)}, not {kernel!r}")
    if len(poses) < 2:
        raise ValueError("need at least two poses")
    names = [str(p["name"]) for p in poses]
    if len(set(names)) != len(names):
        raise ValueError(f"repeated pose names in {names}")
    rotations: list[list[Quaternion]] = []
    for pose in poses:
        given = dict(pose.get("rotations", {}))
        extra = [b for b in given if b not in bones]
        if extra:
            raise ValueError(f"pose {pose['name']!r}: {', '.join(extra)} are not driver bones")
        rotations.append([_quaternion(given.get(b, (1.0, 0.0, 0.0, 0.0)), f"pose {pose['name']!r} {b}")
                          for b in bones])
    shapes = [p.get("shape_key") for p in poses]
    if not any(shapes):
        raise ValueError("no pose has a shape key")

    count = len(poses)
    distance = np.array([[sum(_angle(a, b) for a, b in zip(rotations[i], rotations[j], strict=True))
                          for j in range(count)] for i in range(count)])
    for i in range(count):
        for j in range(i):
            if distance[i, j] < 1e-4:
                raise ValueError(f"poses {names[j]!r} and {names[i]!r} are the same")
    if radius is None:
        radius = float(distance[np.triu_indices(count, 1)].mean())
    elif not (math.isfinite(radius) and radius > 0.0):
        raise ValueError(f"radius must be above 0, not {radius}")
    function, template = KERNELS[kernel]
    phi = function(distance / radius)
    weights = np.linalg.solve(phi + 1e-9 * np.eye(count), np.eye(count))

    # Expressions first: nothing is changed unless all of them fit.
    angle_expr: dict[tuple[int, int], str] = {}
    for i in range(count):
        for k in range(len(bones)):
            q = rotations[i][k]
            terms = [f"{_number(c)}*{v}" for c, v in zip((q.w, q.x, q.y, q.z), "wxyz", strict=True) if abs(c) > 1e-7]
            angle_expr[(i, k)] = f"2*acos(min(1,abs({'+'.join(terms)})))".replace("+-", "-")
    sum_vars = "+".join(f"d{k}" for k in range(len(bones)))
    kernel_expr = template.format(x=f"({sum_vars})/{_number(radius)}")
    shape_expr: dict[int, str] = {}
    for j, shape in enumerate(shapes):
        if shape:
            shape_expr[j] = "+".join(f"{_number(weights[i, j])}*k{i}" for i in range(count)).replace("+-", "-")
    longest = max([*angle_expr.values(), kernel_expr, *shape_expr.values()], key=len)
    if len(longest) > _MAX_EXPRESSION:
        raise ValueError(f"a driver expression would take {len(longest)} characters (at most "
                         f"{_MAX_EXPRESSION}): use fewer poses or driver bones")

    if _PREFIX in armature_obj and name in armature_obj[_PREFIX]:
        _remove(armature_obj, name)
    blocks = {j: _shape_key(mesh_obj, str(shapes[j])) for j in shape_expr}
    key = _shape_keys(mesh_obj)
    for i in range(count):
        for k, bone in enumerate(bones):
            prop = _prop(name, names[i], bone)
            key[prop] = 0.0
            driver = _driver(key, _path(prop), angle_expr[(i, k)])
            for channel in "wxyz":
                if f"{channel}" not in angle_expr[(i, k)]:
                    continue
                variable = driver.variables.new()
                variable.name = channel
                variable.type = 'TRANSFORMS'
                target = variable.targets[0]
                target.id = armature_obj
                target.bone_target = bone
                target.transform_type = f'ROT_{channel.upper()}'  # pyright: ignore[reportAttributeAccessIssue]
                target.rotation_mode = 'QUATERNION'
                target.transform_space = 'LOCAL_SPACE'
        prop = _prop(name, names[i])
        key[prop] = 0.0
        driver = _driver(key, _path(prop), kernel_expr)
        for k, bone in enumerate(bones):
            _prop_variable(driver, f"d{k}", key, _prop(name, names[i], bone))
    for j, block in blocks.items():
        driver = _driver(key, f'key_blocks["{bpy.utils.escape_identifier(block.name)}"].value', shape_expr[j])
        for i in range(count):
            _prop_variable(driver, f"k{i}", key, _prop(name, names[i]))

    spec = {
        "mesh": mesh_obj.name,
        "driver_bones": bones,
        "kernel": kernel,
        "radius": radius,
        "poses": [{"name": names[i], "rotations": {b: [q.w, q.x, q.y, q.z] for b, q in zip(bones, rotations[i], strict=True)},
                   "shape_key": shapes[i] or None} for i in range(count)],
        "weights": weights.tolist(),
    }
    if _PREFIX not in armature_obj:
        armature_obj[_PREFIX] = {}
    armature_obj[_PREFIX][name] = json.dumps(spec)
    return {"radius": radius, "weights": weights.tolist(), "shape_keys": [b.name for b in blocks.values()]}


def _prop_variable(driver: bpy.types.Driver, name: str, key: bpy.types.Key, prop: str) -> None:
    variable = driver.variables.new()
    variable.name = name
    variable.type = 'SINGLE_PROP'
    target = variable.targets[0]
    target.id_type = 'KEY'
    target.id = key
    target.data_path = _path(prop)


def _rotations(armature_obj: bpy.types.Object, pose: Mapping[str, Sequence[float]]) -> dict[str, Any]:
    data = _armature(armature_obj)
    unknown = [b for b in pose if b not in data.bones]
    if unknown:
        raise ValueError(f"{armature_obj.name!r} has no bones {', '.join(unknown)}")
    return {b: _quaternion(q, b).to_matrix() for b, q in pose.items()}


def make_corrective(
    mesh_obj: bpy.types.Object,
    armature_obj: bpy.types.Object,
    pose: Mapping[str, Sequence[float]],
    shape_name: str,
    posed_target: Array | Callable[[Array], Array],
) -> bpy.types.ShapeKey:
    """
    Make (or replace) the shape key ``shape_name`` so that in ``pose``, at value 1, the skinned
    mesh lands on ``posed_target``.

    The pose sets the listed bones' local rotations ``(w, x, y, z)`` from the rest pose
    (others at rest), as forward kinematics (see ``agent.skin.check_deformation``). The shape's
    rest-space offsets undo each vertex's deformation, measured from the evaluated mesh
    (exact for linear blend and dual-quaternion skinning, which move each vertex affinely);
    other shape keys keep their (driven) values.

    :param posed_target: World-space vertex positions (V, 3) in the pose, or a function taking
        the posed positions without this shape and returning them.
    :raises TypeError: If the objects are not a mesh and an armature.
    :raises ValueError: For unknown bones, bad quaternions, the basis key's name, or a target of
        the wrong shape.
    """
    mesh = _mesh(mesh_obj)
    rotations = _rotations(armature_obj, pose)
    block = _shape_key(mesh_obj, shape_name)
    key = _shape_keys(mesh_obj)
    reference = key.reference_key
    count = len(mesh.vertices)
    basis = np.zeros(count * 3, dtype=np.float32)
    reference.data.foreach_get("co", basis)
    was_muted = block.mute
    block.mute = True
    probe = mesh_obj.shape_key_add(name="agent_probe", from_mix=False)
    try:
        probe.relative_key = reference
        with posing(armature_obj, mesh_obj) as apply:
            apply(rotations)
            probe.value = 0.0
            bpy.context.view_layer.update()
            base = evaluated_positions(mesh_obj, world=True)
            if len(base) != count:
                raise ValueError(f"{mesh_obj.name!r}'s modifiers change its vertex count")
            columns = []
            probe.value = 1.0
            for axis in range(3):
                offset = basis.reshape(-1, 3).copy()
                offset[:, axis] += 1.0
                probe.data.foreach_set("co", offset.reshape(-1))
                mesh.update()
                bpy.context.view_layer.update()
                columns.append(evaluated_positions(mesh_obj, world=True) - base)
        target = posed_target(base.copy()) if callable(posed_target) else np.asarray(posed_target, dtype=np.float64)
        if target.shape != (count, 3):
            raise ValueError(f"posed_target: expected {count} x 3 positions, got shape {target.shape}")
        jacobian = np.stack(columns, axis=2)  # (V, 3, 3): rest offset -> posed offset.
        delta = np.linalg.solve(jacobian, (target - base)[:, :, None])[:, :, 0]
    finally:
        mesh_obj.shape_key_remove(probe)
        block.mute = was_muted
    block.relative_key = reference
    block.data.foreach_set("co", (basis.reshape(-1, 3) + delta).astype(np.float32).reshape(-1))
    mesh.update()
    return block


def _segment_distance(points: Array, head: Array, tail: Array) -> Array:
    axis = tail - head
    t = np.clip((points - head) @ axis / max(float(axis @ axis), 1e-12), 0.0, 1.0)
    return np.linalg.norm(points - (head + t[:, None] * axis), axis=1)


def volume_fix(
    mesh_obj: bpy.types.Object,
    armature_obj: bpy.types.Object,
    pose: Mapping[str, Sequence[float]],
    region_group: str,
    *,
    amount: float = 1.0,
    shape_name: str | None = None,
) -> bpy.types.ShapeKey:
    """
    A corrective for ``pose`` that restores the thickness the skin loses in ``region_group``:
    each vertex moves out along its posed normal by how much closer it came to its bones (the
    skin-weighted distance to their segments), times ``amount`` and its group weight.

    :param shape_name: Default ``"<region_group>_volume"``.
    :raises ValueError: For an unknown group, unknown bones or bad quaternions.
    """
    mesh = _mesh(mesh_obj)
    data = _armature(armature_obj)
    group = mesh_obj.vertex_groups.get(region_group)
    if group is None:
        raise ValueError(f"{mesh_obj.name!r} has no vertex group {region_group!r}")
    rotations = _rotations(armature_obj, pose)
    count = len(mesh.vertices)
    deform = [b.name for b in data.bones if b.use_deform]
    column = {g.index: deform.index(g.name) for g in mesh_obj.vertex_groups if g.name in deform}
    skin = np.zeros((count, len(deform)))
    region = np.zeros(count)
    for v in mesh.vertices:
        for element in v.groups:
            if element.group == group.index:
                region[v.index] = element.weight
            k = column.get(element.group)
            if k is not None:
                skin[v.index, k] = element.weight
    total = skin.sum(axis=1, keepdims=True)
    skin = np.divide(skin, total, out=np.zeros_like(skin), where=total > 0.0)

    to_world = np.array(armature_obj.matrix_world)
    mesh_world = np.array(mesh_obj.matrix_world)
    rest = _shape_positions(mesh_obj) @ mesh_world[:3, :3].T + mesh_world[:3, 3]

    def world(p: Sequence[float]) -> Array:
        return to_world[:3, :3] @ np.array(p) + to_world[:3, 3]

    with posing(armature_obj, mesh_obj) as apply:
        apply(rotations)
        posed = evaluated_positions(mesh_obj, world=True)
        normals = evaluated_normals(mesh_obj, world=True)
        assert armature_obj.pose is not None
        bones = armature_obj.pose.bones
        segments = [(world(bones[b].head.to_tuple()), world(bones[b].tail.to_tuple())) for b in deform]
    rest_segments = [(world(data.bones[b].head_local.to_tuple()), world(data.bones[b].tail_local.to_tuple()))
                     for b in deform]

    loss = np.zeros(count)
    for k in range(len(deform)):
        used = skin[:, k] > 0.0
        if not used.any():
            continue
        d_rest = _segment_distance(rest[used], *rest_segments[k])
        d_posed = _segment_distance(posed[used], *segments[k])
        loss[used] += skin[used, k] * (d_rest - d_posed)
    push = np.maximum(loss, 0.0) * amount * region
    target = posed + normals * push[:, None]
    return make_corrective(mesh_obj, armature_obj, pose, shape_name or f"{region_group}_volume", target)


def _shape_positions(mesh_obj: bpy.types.Object) -> Array:
    """Rest positions: the basis shape key if there is one, else the mesh's vertices."""
    mesh = _mesh(mesh_obj)
    co = np.zeros(len(mesh.vertices) * 3)
    if mesh.shape_keys is not None:
        mesh.shape_keys.reference_key.data.foreach_get("co", co)
    else:
        mesh.vertices.foreach_get("co", co)
    return co.reshape(-1, 3)


def _ue_component_delta(armature_obj: bpy.types.Object, bone: str, local: Sequence[float]) -> list[float]:
    """A bone's local rotation as an armature-space rotation, in UE's axes, as [X, Y, Z, W]."""
    rest = _armature(armature_obj).bones[bone].matrix_local.to_quaternion()
    q = rest @ Quaternion(tuple(local)) @ rest.inverted()
    # Blender (x, y, z) is UE (x, -y, z): mirroring Y turns rotation (w, x, y, z) into
    # (w, -x, y, -z); written as UE's (X, Y, Z, W).
    return [-q.x, q.y, -q.z, q.w]


def export_pose_drivers(armature_obj: bpy.types.Object, filepath: str | Path) -> dict[str, Any]:
    """
    Write the armature's pose drivers as JSON for game engines (UE's Pose Driver node, or any
    RBF solver), and return the same data.

    Conventions, also written into the file's ``"conventions"``: ``rotations`` are each driver
    bone's Blender local rotation (w, x, y, z), from the rest pose; ``ue_rotations`` are the same
    rotations in armature (component) space, converted to UE's axes (Blender (x, y, z) = UE
    (x, -y, z)) and written (X, Y, Z, W); ``distance`` is the sum over driver bones of the angle
    between rotations; a pose's ``curve`` is its shape key (the morph target's name in UE).

    :raises TypeError: If ``armature_obj`` is not an armature.
    """
    _armature(armature_obj)
    drivers = []
    for name, spec in _specs(armature_obj).items():
        drivers.append({
            "name": name,
            "mesh": spec["mesh"],
            "driver_bones": spec["driver_bones"],
            "kernel": spec["kernel"],
            "radius": spec["radius"],
            "poses": [{
                "name": pose["name"],
                "curve": pose["shape_key"],
                "rotations": pose["rotations"],
                "ue_rotations": {b: _ue_component_delta(armature_obj, b, q) for b, q in pose["rotations"].items()},
            } for pose in spec["poses"]],
            "weights": spec["weights"],
        })
    result: dict[str, Any] = {
        "format": "agent_rbf",
        "version": 1,
        "armature": armature_obj.name,
        "conventions": {
            "rotations": "Blender bone-local quaternion (w, x, y, z) from the rest pose",
            "ue_rotations": "armature-space rotation in UE axes (Blender (x, y, z) = UE (x, -y, z)), "
                            "as (X, Y, Z, W)",
            "distance": "sum over driver bones of the angle between rotations (radians)",
            "kernel": "GAUSSIAN: exp(-(d/radius)^2); INVERSE_MULTIQUADRIC: 1/sqrt(1+(d/radius)^2)",
            "weights": "curve j = sum over poses i of weights[i][j] * kernel(distance to pose i)",
        },
        "drivers": drivers,
    }
    Path(filepath).write_text(json.dumps(result, indent=2))
    return result
