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
properties on the mesh's shape-key datablock, ``agent_rbf:<driver>:p<pose>[:b<bone>]`` (by
index, so names of any length fit): each pose's per-bone rotation angle from the current pose,
then its kernel value, then each shape key's weighted sum of the kernels.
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

from .._numbers import finite, shown
from .._posing import evaluated_normals, evaluated_positions, posing
from .._result import returns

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
_MAX_NAME = 63  # ID property and shape key names hold 63 bytes.


def _mesh(obj: bpy.types.Object) -> bpy.types.Mesh:
    if not isinstance(obj.data, bpy.types.Mesh):
        raise TypeError(f"{obj.name!r} is not a mesh object (type {obj.type})")
    return obj.data


def _armature(obj: bpy.types.Object) -> bpy.types.Armature:
    if not isinstance(obj.data, bpy.types.Armature):
        raise TypeError(f"{obj.name!r} is not an armature object (type {obj.type})")
    return obj.data


def _check_name(what: str, value: str) -> None:
    if not value:
        raise ValueError(f"the {what} name is empty")
    if len(value.encode()) > _MAX_NAME:
        raise ValueError(f"the {what} name {value!r} is longer than {_MAX_NAME} bytes")


def _quaternion(value: Sequence[float], what: str) -> Quaternion:
    if len(value) != 4 or not all(finite(c) for c in value):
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


def _block_path(shape: str) -> str:
    return f'key_blocks["{bpy.utils.escape_identifier(shape)}"].value'


def _number(value: float) -> str:
    return f"{value:.6g}"


def _shape_expression(weights: Array, j: int) -> str:
    return "+".join(f"{_number(weights[i, j])}*k{i}" for i in range(len(weights))).replace("+-", "-")


def _add_key(mesh_obj: bpy.types.Object, name: str) -> bpy.types.ShapeKey:
    """Add a shape key without making it the active one (``sculpt.stroke`` paints the active key)."""
    had_keys = _mesh(mesh_obj).shape_keys is not None
    active = mesh_obj.active_shape_key_index
    block = mesh_obj.shape_key_add(name=name, from_mix=False)
    if had_keys:
        mesh_obj.active_shape_key_index = active
    return block


def _shape_keys(mesh_obj: bpy.types.Object) -> bpy.types.Key:
    mesh = _mesh(mesh_obj)
    if mesh.shape_keys is None:
        mesh_obj.shape_key_add(name="Basis", from_mix=False)
    key = mesh.shape_keys
    assert key is not None
    return key


def _specs(armature_obj: bpy.types.Object) -> dict[str, dict[str, Any]]:
    stored = armature_obj.get(_PREFIX)
    if stored is None:
        return {}
    return {name: json.loads(text) for name, text in stored.items()}


def _variables(curve: bpy.types.FCurve) -> list[bpy.types.DriverVariable]:
    return list(curve.driver.variables) if curve.driver is not None else []


def _owner(key: bpy.types.Key, name: str) -> bpy.types.ID | None:
    """The armature that pose driver ``name`` on ``key`` reads, if it has one there: the target
    of its first angle (every pose driver has pose 0 and bone 0)."""
    if key.animation_data is None:
        return None
    curve = key.animation_data.drivers.find(_path(_prop(name, "p0", "b0")))
    if curve is None:
        return None
    return next((v.targets[0].id for v in _variables(curve) if v.type == 'TRANSFORMS'), None)


def _own_props(key: bpy.types.Key, name: str) -> list[str]:
    own = _prop(name) + ":"
    return [p for p in key.keys() if p.startswith(own)]  # noqa: SIM118 (an ID is not iterable: keys() lists its custom properties)


def _own_curves(key: bpy.types.Key, name: str) -> list[bpy.types.FCurve]:
    """Pose driver ``name``'s drivers on ``key``: those of its properties and those reading them
    (its shape keys', whatever the shape keys are called now), even if the properties are gone."""
    if key.animation_data is None:
        return []
    prefix = '["' + bpy.utils.escape_identifier(_prop(name) + ":")  # Names have no ':'.
    return [c for c in key.animation_data.drivers
            if c.data_path.startswith(prefix) or any(v.type == 'SINGLE_PROP' and v.targets[0].id == key
                                                     and v.targets[0].data_path.startswith(prefix)
                                                     for v in _variables(c))]


def _keys_of(armature_obj: bpy.types.Object, name: str) -> list[bpy.types.Key]:
    """The shape-key datablocks pose driver ``name`` of ``armature_obj`` drives (found by its
    drivers, so renaming the mesh or its shape keys does not lose them)."""
    return [key for key in bpy.data.shape_keys if _owner(key, name) == armature_obj]


def _strip(key: bpy.types.Key, name: str) -> None:
    """Remove pose driver ``name``'s drivers and properties from ``key``. Its shape keys stay,
    set to 0 (not left at their last driven value)."""
    for curve in _own_curves(key, name):
        assert key.animation_data is not None
        block = None
        if curve.data_path.startswith("key_blocks["):
            block = key.path_resolve(curve.data_path.rsplit(".", 1)[0])
        key.animation_data.drivers.remove(curve)
        if isinstance(block, bpy.types.ShapeKey):
            block.value = 0.0
    for p in _own_props(key, name):
        del key[p]


def _remove(armature_obj: bpy.types.Object, name: str) -> None:
    for key in _keys_of(armature_obj, name):
        _strip(key, name)
    stored = armature_obj.get(_PREFIX)
    if stored is not None and name in stored:
        del stored[name]


def _driver(key: bpy.types.Key, path: str, expression: str) -> bpy.types.Driver:
    curve = key.driver_add(path)  # A new one: the paths' old drivers were removed.
    assert isinstance(curve, bpy.types.FCurve)
    for modifier in list(curve.modifiers):
        curve.modifiers.remove(modifier)
    driver = curve.driver
    assert driver is not None
    driver.type = 'SCRIPTED'
    driver.expression = expression
    return driver


def _prop_variable(driver: bpy.types.Driver, name: str, key: bpy.types.Key, prop: str) -> None:
    variable = driver.variables.new()
    variable.name = name
    variable.type = 'SINGLE_PROP'
    target = variable.targets[0]
    target.id_type = 'KEY'
    target.id = key
    target.data_path = _path(prop)


def _check_targets(armature_obj: bpy.types.Object, mesh_obj: bpy.types.Object, name: str,
                   shapes: Sequence[str]) -> None:
    """Check that pose driver ``name`` may drive ``shapes`` on ``mesh_obj``."""
    key = _mesh(mesh_obj).shape_keys
    reference = key.reference_key.name if key is not None else "Basis"
    for shape in shapes:
        _check_name("shape key", shape)
        if shape == reference:
            raise ValueError(f"{shape!r} is the basis shape key")
    if len(set(shapes)) != len(shapes):
        raise ValueError(f"repeated shape keys in {list(shapes)}")
    if key is None:
        return
    owner = _owner(key, name)
    if owner is not None and owner != armature_obj:
        raise ValueError(f"{mesh_obj.name!r} already has a pose driver {name!r} of {owner.name!r}")
    # Its own drivers, or ones left from it (a pose driver whose first angle driver was deleted).
    own = {c.data_path for c in _own_curves(key, name)}
    if key.animation_data is not None:
        for shape in shapes:
            path = _block_path(shape)
            if key.animation_data.drivers.find(path) is not None and path not in own:
                raise ValueError(f"shape key {shape!r} is already driven by another driver")


@returns("radius", "weights", "shape_keys")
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

    Calling it again with the same ``name`` replaces that driver (wherever it is, even if the
    mesh or its shape keys were renamed). Shape keys named by poses are created (empty) if
    missing. If it raises ``TypeError`` or ``ValueError`` (checked before anything changes),
    nothing is changed; if anything else fails while building, what was built is removed (with
    the driver it was replacing).

    :param name: The pose driver's name, without ``:``.
    :param poses: At least two poses ``{"name", "rotations": {bone: (w, x, y, z)},
        "shape_key": str | None}``: driver bones left out of ``rotations`` are at rest. A pose
        without a shape key (such as the rest pose) pins every shape key to 0 there.
    :param kernel: One of ``KERNELS``.
    :param radius: Kernel radius in radians (default: the mean distance between the poses).
    :return: ``{"radius", "weights", "shape_keys"}``: ``weights[i][j]`` multiplies pose i's
        kernel in shape key j's sum.
    :raises TypeError: If the objects are not an armature and a mesh, or a pose is not a mapping.
    :raises ValueError: For a bad name, unknown bones, bad quaternions, fewer than two poses,
        a pose without a name, repeated pose names or poses, no shape keys, the basis or a repeated shape key, a shape
        key another driver drives, the same name used by another armature on this mesh, a bad
        kernel or radius, or more poses than a driver expression can hold.
    """
    data = _armature(armature_obj)
    _mesh(mesh_obj)
    if ":" in name:
        raise ValueError(f"the pose driver name {name!r} has a ':'")
    _check_name("pose driver", name)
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
    for pose in poses:
        # Poses arrive as JSON over MCP: the annotation does not hold by itself.
        if not isinstance(pose, Mapping):  # pyright: ignore[reportUnnecessaryIsInstance]
            raise TypeError(f"each pose must be a mapping with 'name', 'rotations' and 'shape_key', not {pose!r}")
        if not pose.get("name"):
            raise ValueError(f"a pose has no 'name': {dict(pose)!r}")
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
    shapes: list[str | None] = [str(p["shape_key"]) if p.get("shape_key") else None for p in poses]
    if not any(shapes):
        raise ValueError("no pose has a shape key")
    count = len(poses)
    longest_prop = _prop(name, f"p{count - 1}", f"b{len(bones) - 1}")
    if len(longest_prop.encode()) > _MAX_NAME:
        raise ValueError(f"the pose driver name {name!r} is too long for its properties ({longest_prop!r} "
                         f"is over {_MAX_NAME} bytes)")
    _check_targets(armature_obj, mesh_obj, name, [s for s in shapes if s])

    distance = np.array([[sum(_angle(a, b) for a, b in zip(rotations[i], rotations[j], strict=True))
                          for j in range(count)] for i in range(count)])
    for i in range(count):
        for j in range(i):
            if distance[i, j] < 1e-4:
                raise ValueError(f"poses {names[j]!r} and {names[i]!r} are the same")
    if radius is None:
        radius = float(distance[np.triu_indices(count, 1)].mean())
    elif not (finite(radius) and radius > 0.0):
        raise ValueError(f"radius must be above 0, not {shown(radius)}")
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
    shape_expr = {j: _shape_expression(weights, j) for j, shape in enumerate(shapes) if shape}
    longest = max([*angle_expr.values(), kernel_expr, *shape_expr.values()], key=len)
    if len(longest) > _MAX_EXPRESSION:
        raise ValueError(f"a driver expression would take {len(longest)} characters (at most "
                         f"{_MAX_EXPRESSION}): use fewer poses or driver bones")

    _remove(armature_obj, name)
    created_basis = _mesh(mesh_obj).shape_keys is None
    key = _shape_keys(mesh_obj)
    _strip(key, name)  # Anything left on this mesh from a broken one.
    created: list[str] = []
    try:
        blocks: dict[int, bpy.types.ShapeKey] = {}
        for j in shape_expr:
            block = key.key_blocks.get(str(shapes[j]))
            if block is None:
                block = _add_key(mesh_obj, str(shapes[j]))
                created.append(block.name)
            blocks[j] = block
        for i in range(count):
            for k, bone in enumerate(bones):
                prop = _prop(name, f"p{i}", f"b{k}")
                key[prop] = 0.0
                driver = _driver(key, _path(prop), angle_expr[(i, k)])
                for channel in "wxyz":
                    if channel not in angle_expr[(i, k)]:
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
            prop = _prop(name, f"p{i}")
            key[prop] = 0.0
            driver = _driver(key, _path(prop), kernel_expr)
            for k in range(len(bones)):
                _prop_variable(driver, f"d{k}", key, _prop(name, f"p{i}", f"b{k}"))
        for j, block in blocks.items():
            driver = _driver(key, _block_path(block.name), shape_expr[j])
            for i in range(count):
                _prop_variable(driver, f"k{i}", key, _prop(name, f"p{i}"))

        spec = {
            "mesh": mesh_obj.name,
            "driver_bones": bones,
            "kernel": kernel,
            "radius": radius,
            "poses": [{"name": names[i],
                       "rotations": {b: [q.w, q.x, q.y, q.z] for b, q in zip(bones, rotations[i], strict=True)},
                       "shape_key": shapes[i]} for i in range(count)],
            "weights": weights.tolist(),
        }
        if _PREFIX not in armature_obj:
            armature_obj[_PREFIX] = {}
        armature_obj[_PREFIX][name] = json.dumps(spec)
    except Exception:
        _strip(key, name)
        for shape in created:
            mesh_obj.shape_key_remove(key.key_blocks[shape])
        if created_basis:
            mesh_obj.shape_key_clear()
        raise
    return {"radius": radius, "weights": weights.tolist(), "shape_keys": [b.name for b in blocks.values()]}


def _rotations(armature_obj: bpy.types.Object, pose: Mapping[str, Sequence[float]]) -> dict[str, Any]:
    data = _armature(armature_obj)
    unknown = [b for b in pose if b not in data.bones]
    if unknown:
        raise ValueError(f"{armature_obj.name!r} has no bones {', '.join(unknown)}")
    return {b: _quaternion(q, b).to_matrix() for b, q in pose.items()}


def _corrective_block(mesh_obj: bpy.types.Object, shape_name: str) -> bpy.types.ShapeKey | None:
    """The shape key a corrective named ``shape_name`` replaces, if there is one: checked to be
    a plain one (relative to the basis, not limited to a vertex group)."""
    _check_name("shape key", shape_name)
    key = _mesh(mesh_obj).shape_keys
    if shape_name == (key.reference_key.name if key is not None else "Basis"):
        raise ValueError(f"{shape_name!r} is the basis shape key")
    block = key.key_blocks.get(shape_name) if key is not None else None
    if key is None or block is None:
        return None
    if block.relative_key != key.reference_key:
        raise ValueError(f"shape key {shape_name!r} is relative to {block.relative_key.name!r}, not the basis")
    if block.vertex_group:
        raise ValueError(f"shape key {shape_name!r} is limited to vertex group {block.vertex_group!r}")
    return block


def _positions(value: Any, count: int) -> Array:
    target = np.asarray(value, dtype=np.float64)
    if target.shape != (count, 3):
        raise ValueError(f"posed_target: expected {count} x 3 positions, got shape {target.shape}")
    if not np.isfinite(target).all():
        raise ValueError("posed_target: positions are not finite")
    return target


def _corrective_delta(
    mesh_obj: bpy.types.Object,
    armature_obj: bpy.types.Object,
    rotations: Mapping[str, Any],
    block: bpy.types.ShapeKey | None,
    posed_target: Array | Callable[[Array], Array],
) -> Array:
    """Rest-space offsets that move the posed mesh (without ``block``) onto the target."""
    mesh = _mesh(mesh_obj)
    key = mesh.shape_keys
    assert key is not None
    reference = key.reference_key
    count = len(mesh.vertices)
    basis = np.zeros(count * 3, dtype=np.float32)
    reference.data.foreach_get("co", basis)
    was_muted = block is not None and block.mute
    if block is not None:
        block.mute = True
    active = mesh_obj.active_shape_key_index
    probe = _add_key(mesh_obj, "agent_probe")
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
        target = _positions(posed_target(base.copy()) if callable(posed_target) else posed_target, count)
        jacobian = np.stack(columns, axis=2)  # (V, 3, 3): rest offset -> posed offset.
        return np.linalg.solve(jacobian, (target - base)[:, :, None])[:, :, 0]
    finally:
        mesh_obj.shape_key_remove(probe)
        mesh_obj.active_shape_key_index = active
        if block is not None:
            block.mute = was_muted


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
    other shape keys keep their (driven) values. An existing shape key keeps its settings and
    drivers, and the active shape key stays the active one. If it raises, nothing is changed.

    :param posed_target: World-space vertex positions (V, 3) in the pose, or a function taking
        the posed positions without this shape and returning them.
    :raises TypeError: If the objects are not a mesh and an armature.
    :raises ValueError: For unknown bones, bad quaternions, a bad or the basis key's name, an
        existing shape key that is not relative to the basis or is limited to a vertex group, or
        a target of the wrong shape.
    """
    mesh = _mesh(mesh_obj)
    rotations = _rotations(armature_obj, pose)
    count = len(mesh.vertices)
    if not callable(posed_target):
        posed_target = _positions(posed_target, count)
    block = _corrective_block(mesh_obj, shape_name)
    created_basis = mesh.shape_keys is None
    key = _shape_keys(mesh_obj)
    try:
        delta = _corrective_delta(mesh_obj, armature_obj, rotations, block, posed_target)
    except Exception:
        if created_basis:
            mesh_obj.shape_key_clear()
        raise
    basis = np.zeros(count * 3, dtype=np.float32)
    key.reference_key.data.foreach_get("co", basis)
    if block is None:
        block = _add_key(mesh_obj, shape_name)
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

    Measured without the shape itself, so running it again replaces the shape rather than
    adding to it.

    :param shape_name: Default ``"<region_group>_volume"``.
    :raises ValueError: For an unknown group, unknown bones, bad quaternions, a non-finite
        amount, or a shape name ``make_corrective`` refuses.
    """
    mesh = _mesh(mesh_obj)
    data = _armature(armature_obj)
    group = mesh_obj.vertex_groups.get(region_group)
    if group is None:
        raise ValueError(f"{mesh_obj.name!r} has no vertex group {region_group!r}")
    rotations = _rotations(armature_obj, pose)
    if not finite(amount):
        raise ValueError(f"amount must be finite, not {shown(amount)}")
    name = f"{region_group}_volume" if shape_name is None else shape_name
    existing = _corrective_block(mesh_obj, name)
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

    was_muted = existing is not None and existing.mute
    if existing is not None:
        existing.mute = True  # Measure the skin alone, not a previous fix.
    try:
        with posing(armature_obj, mesh_obj) as apply:
            apply(rotations)
            posed = evaluated_positions(mesh_obj, world=True)
            normals = evaluated_normals(mesh_obj, world=True)
            assert armature_obj.pose is not None
            bones = armature_obj.pose.bones
            segments = [(world(bones[b].head.to_tuple()), world(bones[b].tail.to_tuple())) for b in deform]
    finally:
        if existing is not None:
            existing.mute = was_muted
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
    return make_corrective(mesh_obj, armature_obj, pose, name, target)


def _shape_positions(mesh_obj: bpy.types.Object) -> Array:
    """Rest positions: the basis shape key if there is one, else the mesh's vertices."""
    mesh = _mesh(mesh_obj)
    co = np.zeros(len(mesh.vertices) * 3)
    if mesh.shape_keys is not None:
        mesh.shape_keys.reference_key.data.foreach_get("co", co)
    else:
        mesh.vertices.foreach_get("co", co)
    return co.reshape(-1, 3)


def _current_names(armature_obj: bpy.types.Object, name: str, spec: Mapping[str, Any]) -> tuple[str, list[str | None]]:
    """The mesh object and per-pose shape key names of a pose driver as they are now: the
    datablocks it drives may have been renamed since it was made."""
    curves: list[str | None] = [pose["shape_key"] for pose in spec["poses"]]
    keys = _keys_of(armature_obj, name)
    if not keys:
        return spec["mesh"], curves
    key = keys[0]
    users = sorted(o.name for o in bpy.data.objects if o.data == key.user)
    mesh_name = spec["mesh"] if spec["mesh"] in users or not users else users[0]
    # Each shape key's driver has its own weights: a shape key is found by its expression.
    driven: dict[str, str] = {}
    for curve in _own_curves(key, name):
        if curve.data_path.startswith("key_blocks[") and curve.driver is not None:
            block = key.path_resolve(curve.data_path.rsplit(".", 1)[0])
            if isinstance(block, bpy.types.ShapeKey):
                driven[curve.driver.expression] = block.name
    weights = np.array(spec["weights"])
    for j, shape in enumerate(curves):
        if shape:
            curves[j] = driven.get(_shape_expression(weights, j), shape)
    return mesh_name, curves


def _ue_component_delta(armature_obj: bpy.types.Object, bone: str, local: Sequence[float]) -> list[float]:
    """A bone's local rotation as an armature-space rotation, in UE's axes, as [X, Y, Z, W]."""
    rest = _armature(armature_obj).bones[bone].matrix_local.to_quaternion()
    q = rest @ Quaternion(tuple(local)) @ rest.inverted()
    # Blender (x, y, z) is UE (x, -y, z): mirroring Y turns rotation (w, x, y, z) into
    # (w, -x, y, -z); written as UE's (X, Y, Z, W).
    return [-q.x, q.y, -q.z, q.w]


@returns("format", "version", "armature", "conventions", "drivers",
          nested={"drivers": ("name", "mesh", "driver_bones", "kernel", "radius", "poses", "weights"),
                  "drivers.poses": ("name", "curve", "rotations", "ue_rotations")})
def export_pose_drivers(armature_obj: bpy.types.Object, filepath: str | Path) -> dict[str, Any]:
    """
    Write the armature's pose drivers as JSON for game engines (UE's Pose Driver node, or any
    RBF solver), and return the same data: ``{"format", "version", "armature", "conventions",
    "drivers": [{"name", "mesh", "driver_bones", "kernel", "radius", "poses": [{"name",
    "curve", "rotations", "ue_rotations"}], "weights"}]}``.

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
        mesh_name, curves = _current_names(armature_obj, name, spec)
        drivers.append({
            "name": name,
            "mesh": mesh_name,
            "driver_bones": spec["driver_bones"],
            "kernel": spec["kernel"],
            "radius": spec["radius"],
            "poses": [{
                "name": pose["name"],
                "curve": curve,
                "rotations": pose["rotations"],
                "ue_rotations": {b: _ue_component_delta(armature_obj, b, q) for b, q in pose["rotations"].items()},
            } for pose, curve in zip(spec["poses"], curves, strict=True)],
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
