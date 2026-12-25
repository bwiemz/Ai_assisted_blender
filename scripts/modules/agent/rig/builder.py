# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Humanoid rig builder: a UE5-mannequin skeleton (bone names, hierarchy, twist bones, fingers)
placed on body markers, with IK arm and leg controls, and secondary bone chains.

A rig is described by a ``RigSpec``: bones whose head and tail are marker expressions, the twist
bones' drivers and the IK limbs. ``build_rig`` evaluates it on markers (``markers_from_mesh``)
and builds the armature.
"""

from __future__ import annotations

import ast
import itertools
import math
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, cast

import bpy
from mathutils import Matrix, Vector

from .._result import returns
from .markers import MARKERS

__all__ = (
    "HUMANOID_UE",
    "BoneSpec",
    "LimbSpec",
    "RigSpec",
    "TwistSpec",
    "add_chain",
    "assemble",
    "build_rig",
    "controls",
    "derived_points",
)

UP = Vector((0.0, 0.0, 1.0))


def _cross(a: Vector, b: Vector) -> Vector:
    """3D cross product (typed: ``Vector.cross`` is typed for the 2D case too)."""
    result = a.cross(b)
    assert isinstance(result, Vector)
    return result


@dataclass(frozen=True)
class BoneSpec:
    """
    One bone. ``head`` and ``tail`` are marker expressions: a point name (a marker, or one of
    ``derived_points``), or ``lerp(a, b, t)`` of expressions. ``roll`` names the world direction
    the bone's Z axis points to: ``FORWARD``, ``BACK``, ``UP``, ``DOWN`` (the character's), or
    ``HAND_L`` / ``HAND_R`` (the back of that hand).
    """
    name: str
    parent: str | None
    head: str
    tail: str
    roll: str
    deform: bool = True
    collection: str = "Deform"


@dataclass(frozen=True)
class TwistSpec:
    """
    A twist bone taking part of a bone's twist (rotation about its local Y): ``influence`` of
    ``source``'s, inverted with ``invert`` (to counter its parent's twist near the joint).
    """
    bone: str
    source: str
    influence: float
    invert: bool = False


@dataclass(frozen=True)
class LimbSpec:
    """
    A two-bone IK limb: ``lower`` gets an IK constraint (chain of 2) to the ``control`` bone at
    its tail, with the ``pole`` bone set off from the ``joint`` towards ``bend``; ``end`` copies
    the control's rotation. The rest pose is bent at least ``min_bend`` of the limb's length
    towards ``bend`` at ``joint``, so the solver knows which way to bend.

    ``control_in`` and ``pole_in`` are the bones that carry the control and the pole, by default
    the first of the rig. A control another bone carries is not for posing: it goes to the hidden
    collection ``Mechanism``.
    """
    upper: str
    lower: str
    end: str
    start_point: str
    joint_point: str
    end_point: str
    bend: str
    control: str
    pole: str
    min_bend: float = 0.01
    control_in: str | None = None
    pole_in: str | None = None


@dataclass
class RigSpec:
    bones: list[BoneSpec]
    twists: list[TwistSpec] = field(default_factory=list[TwistSpec])
    limbs: list[LimbSpec] = field(default_factory=list[LimbSpec])


# ---------------------------------------------------------------------------------------------
# The UE5 mannequin skeleton

#: Spine joints along pelvis -> neck base.
_SPINE = (0.10, 0.27, 0.44, 0.61, 0.78, 1.0)

#: Hand layout in hand lengths (wrist -> middle fingertip): per finger, its lateral offset
#: towards the thumb, its knuckle and its tip along the hand.
_FINGERS: dict[str, tuple[float, float, float]] = {
    "index": (0.11, 0.53, 0.94),
    "middle": (0.03, 0.55, 1.0),
    "ring": (-0.05, 0.53, 0.95),
    "pinky": (-0.12, 0.50, 0.83),
}
#: Thumb joints (along, towards the thumb, towards the palm), in hand lengths.
_THUMB = ((0.10, 0.10, 0.04), (0.25, 0.22, 0.06), (0.38, 0.30, 0.07), (0.50, 0.36, 0.07))
#: Finger joints along knuckle -> tip.
_PHALANGES = (0.0, 0.45, 0.75, 1.0)


def _humanoid_ue() -> RigSpec:
    bones: list[BoneSpec] = [
        BoneSpec("root", None, "ground", "root_front", "UP"),
        BoneSpec("pelvis", "root", "pelvis", "spine_0", "FORWARD"),
    ]
    for i in range(1, 6):
        bones.append(BoneSpec(f"spine_{i:02d}", "pelvis" if i == 1 else f"spine_{i - 1:02d}",
                              f"spine_{i - 1}", f"spine_{i}", "FORWARD"))
    bones += [
        BoneSpec("neck_01", "spine_05", "neck_base", "neck_mid", "FORWARD"),
        BoneSpec("neck_02", "neck_01", "neck_mid", "head_base", "FORWARD"),
        BoneSpec("head", "neck_02", "head_base", "head_top", "FORWARD"),
    ]
    twists: list[TwistSpec] = []
    limbs: list[LimbSpec] = []
    for s in ("l", "r"):
        hand = f"HAND_{s.upper()}"
        bones += [
            BoneSpec(f"clavicle_{s}", "spine_05", f"clavicle_{s}", f"shoulder_{s}", "UP"),
            BoneSpec(f"upperarm_{s}", f"clavicle_{s}", f"shoulder_{s}", f"elbow_{s}", "BACK"),
            BoneSpec(f"lowerarm_{s}", f"upperarm_{s}", f"elbow_{s}", f"wrist_{s}", "BACK"),
            BoneSpec(f"hand_{s}", f"lowerarm_{s}", f"wrist_{s}", f"middle_1_{s}", hand),
            BoneSpec(f"thigh_{s}", "pelvis", f"hip_{s}", f"knee_{s}", "FORWARD"),
            BoneSpec(f"calf_{s}", f"thigh_{s}", f"knee_{s}", f"ankle_{s}", "FORWARD"),
            BoneSpec(f"foot_{s}", f"calf_{s}", f"ankle_{s}", f"ball_{s}", "UP"),
            BoneSpec(f"ball_{s}", f"foot_{s}", f"ball_{s}", f"toe_{s}", "UP"),
        ]
        # Twist bones at 1/3 and 2/3 of each limb segment. Upper segments counter their own
        # twist near the joint above; lower segments follow the hand's or foot's.
        for segment, start, end, roll, source, upper in (
                ("upperarm", "shoulder", "elbow", "BACK", "upperarm", True),
                ("lowerarm", "elbow", "wrist", "BACK", "hand", False),
                ("thigh", "hip", "knee", "FORWARD", "thigh", True),
                ("calf", "knee", "ankle", "FORWARD", "foot", False)):
            for k, f in ((1, 1.0 / 3.0), (2, 2.0 / 3.0)):
                name = f"{segment}_twist_{k:02d}_{s}"
                bones.append(BoneSpec(name, f"{segment}_{s}", f"lerp({start}_{s}, {end}_{s}, {f:.6f})",
                                      f"lerp({start}_{s}, {end}_{s}, {f + 1.0 / 6.0:.6f})", roll,
                                      collection="Twist"))
                twists.append(TwistSpec(name, f"{source}_{s}", 1.0 - f if upper else f, invert=upper))
        bones += [
            BoneSpec(f"thumb_01_{s}", f"hand_{s}", f"thumb_0_{s}", f"thumb_1_{s}", hand),
            BoneSpec(f"thumb_02_{s}", f"thumb_01_{s}", f"thumb_1_{s}", f"thumb_2_{s}", hand),
            BoneSpec(f"thumb_03_{s}", f"thumb_02_{s}", f"thumb_2_{s}", f"thumb_3_{s}", hand),
        ]
        for finger in _FINGERS:
            bones.append(BoneSpec(f"{finger}_metacarpal_{s}", f"hand_{s}", f"{finger}_0_{s}",
                                  f"{finger}_1_{s}", hand))
            for k in (1, 2, 3):
                parent = f"{finger}_metacarpal_{s}" if k == 1 else f"{finger}_{k - 1:02d}_{s}"
                bones.append(BoneSpec(f"{finger}_{k:02d}_{s}", parent, f"{finger}_{k}_{s}",
                                      f"{finger}_{k + 1}_{s}", hand))
        limbs += [
            LimbSpec(f"upperarm_{s}", f"lowerarm_{s}", f"hand_{s}", f"shoulder_{s}", f"elbow_{s}",
                     f"wrist_{s}", "BACK", f"ctrl_ik_hand_{s}", f"ctrl_pole_elbow_{s}"),
            LimbSpec(f"thigh_{s}", f"calf_{s}", f"foot_{s}", f"hip_{s}", f"knee_{s}", f"ankle_{s}",
                     "FORWARD", f"ctrl_ik_foot_{s}", f"ctrl_pole_knee_{s}"),
        ]
    return RigSpec(bones, twists, limbs)


#: The UE5 mannequin skeleton (Manny / Quinn bone names and hierarchy), with IK limbs.
HUMANOID_UE: RigSpec = _humanoid_ue()


# ---------------------------------------------------------------------------------------------
# Points

def _forward(markers: Mapping[str, Vector]) -> Vector:
    """The way the character faces: from the ankles to the toes, made horizontal."""
    f = (markers["toe_l"] + markers["toe_r"] - markers["ankle_l"] - markers["ankle_r"])
    f.z = 0.0
    if f.length < 1e-6:
        raise ValueError("cannot tell which way the character faces: the toes are above the ankles")
    return f.normalized()


def _hand_frame(markers: Mapping[str, Vector], side: str, forward: Vector) -> tuple[Vector, Vector, Vector]:
    """(along, back of the hand, towards the thumb) for a flat hand, palm down and thumb
    forward."""
    a = markers[f"hand_tip_{side}"] - markers[f"wrist_{side}"]
    if a.length < 1e-6:
        raise ValueError(f"wrist_{side} and hand_tip_{side} coincide")
    a.normalize()
    n = UP - a * UP.dot(a)
    if n.length < 0.3:  # a hand hanging down: the back of the hand faces back, the palm forward
        n = -forward + a * forward.dot(a)
    n.normalize()
    thumb = forward - a * forward.dot(a) - n * forward.dot(n)
    if thumb.length < 1e-3:
        thumb = _cross(a, n) if side == "l" else _cross(n, a)
    return a, n, thumb.normalized()


@returns(dynamic=True)
def derived_points(markers: Mapping[str, Vector]) -> dict[str, Vector]:
    """
    Points the humanoid skeleton places from the markers: ``spine_0`` .. ``spine_5`` (pelvis to
    neck base), ``neck_base``, ``neck_mid``, ``head_base``, ``root_front``, ``clavicle_l/r``
    (clavicle heads), and per hand ``thumb_0..3_<s>`` and ``<finger>_0..4_<s>`` (metacarpal
    head, knuckle, two joints, tip) for a flat hand, palm down with the thumb forward.

    A key already in ``markers`` is kept as given (to place fingers from a scan, say).
    """
    m = dict(markers)
    forward = _forward(m)
    shoulders = (m["shoulder_l"] + m["shoulder_r"]) / 2.0
    neck = m["neck"]
    d: dict[str, Vector] = {}
    d["neck_base"] = Vector((neck.x, neck.y, shoulders.z + 0.25 * (neck.z - shoulders.z)))
    d["head_base"] = Vector((neck.x, neck.y, m["chin"].z))
    d["neck_mid"] = (m.get("neck_base", d["neck_base"]) + m.get("head_base", d["head_base"])) / 2.0
    pelvis, top = m["pelvis"], m.get("neck_base", d["neck_base"])
    for i, f in enumerate(_SPINE):
        d[f"spine_{i}"] = pelvis.lerp(top, f)
    ground = m["ground"]
    d["root_front"] = ground + forward * (0.1 * (m["head_top"].z - ground.z))
    for s in ("l", "r"):
        d[f"clavicle_{s}"] = top.lerp(m[f"shoulder_{s}"], 0.12)
        a, n, thumb = _hand_frame(m, s, forward)
        wrist = m[f"wrist_{s}"]
        length = (m[f"hand_tip_{s}"] - wrist).length
        for k, (along, side, palm) in enumerate(_THUMB):
            d[f"thumb_{k}_{s}"] = wrist + length * (along * a + side * thumb - palm * n)
        for finger, (side, knuckle_at, tip_at) in _FINGERS.items():
            knuckle = wrist + length * (knuckle_at * a + side * thumb)
            tip = wrist + length * (tip_at * a + 1.1 * side * thumb)
            d[f"{finger}_0_{s}"] = wrist + length * (0.08 * a + 0.45 * side * thumb)
            for k, f in enumerate(_PHALANGES):
                d[f"{finger}_{k + 1}_{s}"] = knuckle.lerp(tip, f)
    d.update(m)
    return d


_FUNCTIONS: dict[str, Callable[[Vector, Vector, float], Vector]] = {
    "lerp": lambda a, b, t: a.lerp(b, t),
}


def _evaluate(expression: str, points: Mapping[str, Vector]) -> Vector:
    """A marker expression: a point name, or ``lerp(a, b, t)``."""
    def value(node: ast.expr) -> Vector | float:
        if isinstance(node, ast.Name):
            if node.id not in points:
                raise ValueError(f"unknown point {node.id!r} in {expression!r}")
            return points[node.id].copy()
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if (isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub) and isinstance(node.operand, ast.Constant)
                and isinstance(node.operand.value, (int, float))):
            return -float(node.operand.value)
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCTIONS
                and len(node.args) == 3 and not node.keywords):
            a, b, t = (value(arg) for arg in node.args)
            if not (isinstance(a, Vector) and isinstance(b, Vector) and isinstance(t, float)):
                raise ValueError(f"{node.func.id} takes (point, point, number) in {expression!r}")
            return _FUNCTIONS[node.func.id](a, b, t)
        raise ValueError(f"unsupported marker expression {expression!r}")

    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as ex:
        raise ValueError(f"bad marker expression {expression!r}: {ex.msg}") from None
    if not isinstance(tree.body, (ast.Name, ast.Call)):
        # The argument is a string whose content is wrong: a ValueError, not a TypeError.
        raise ValueError(f"marker expression {expression!r} is not a point")  # noqa: TRY004
    result = value(tree.body)
    assert isinstance(result, Vector)
    return result


def _bend_limbs(points: dict[str, Vector], limbs: Sequence[LimbSpec], directions: Mapping[str, Vector]) -> None:
    """Bend each limb's joint at least ``min_bend`` of its length towards its bend direction."""
    for limb in limbs:
        a, b, c = points[limb.start_point], points[limb.joint_point], points[limb.end_point]
        line = c - a
        length = line.length
        if length < 1e-6:
            raise ValueError(f"{limb.start_point} and {limb.end_point} coincide")
        u = line / length
        bend = directions[limb.bend] - u * directions[limb.bend].dot(u)
        if bend.length < 1e-6:
            raise ValueError(f"cannot bend {limb.joint_point} {limb.bend}: the limb points that way")
        bend.normalize()
        offset = (b - a) - u * (b - a).dot(u)
        have = offset.dot(bend)
        want = limb.min_bend * length
        if have < want:
            points[limb.joint_point] = b + (want - have) * bend


# ---------------------------------------------------------------------------------------------
# Edit mode

@contextmanager
def _object_mode() -> Generator[None]:
    """Object mode for the duration; then the active object and its mode as before."""
    view_layer = bpy.context.view_layer
    previous = view_layer.objects.active
    mode = previous.mode if previous is not None else 'OBJECT'
    if previous is not None and mode != 'OBJECT':
        bpy.ops.object.mode_set(mode='OBJECT')
    try:
        yield
    finally:
        view_layer.objects.active = previous
        if previous is not None and mode != 'OBJECT':
            bpy.ops.object.mode_set(mode=mode)


@contextmanager
def _editing(obj: bpy.types.Object) -> Generator[bpy.types.Armature]:
    """Edit mode on ``obj`` alone, entered from Object mode, then the selection as before. (Use
    it inside ``_object_mode``, which puts back the active object.)"""
    view_layer = bpy.context.view_layer
    try:
        view_layer.objects.active = obj
    except RuntimeError as ex:  # not in the view layer (unlinked, or its collection excluded)
        raise ValueError(f"{obj.name!r} is not in the current view layer") from ex
    selected = [o for o in view_layer.objects if o.select_get()]
    for o in selected:
        o.select_set(False)
    hidden = obj.hide_get()
    try:
        obj.hide_set(False)
        obj.select_set(True)
        bpy.ops.object.mode_set(mode='EDIT')
        assert isinstance(obj.data, bpy.types.Armature)
        yield obj.data
    finally:
        if obj.mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')
        obj.select_set(False)
        obj.hide_set(hidden)
        for o in selected:
            o.select_set(True)


def _collection(armature: bpy.types.Armature, name: str) -> bpy.types.BoneCollection:
    found = next((c for c in armature.collections_all if c.name == name), None)
    return found if found is not None else armature.collections.new(name)


def _pole_angle(base: bpy.types.EditBone, tip: bpy.types.EditBone, pole: Vector) -> float:
    """The IK pole angle that keeps the chain base -> tip in its rest pose with the pole at
    ``pole`` (armature space)."""
    normal = _cross(tip.tail - base.head, pole - base.head)
    projected = _cross(normal, base.tail - base.head)
    angle = base.x_axis.angle(projected)
    if _cross(base.x_axis, projected).dot(base.tail - base.head) > 0.0:
        angle = -angle
    return angle


# ---------------------------------------------------------------------------------------------
# Building

def _directions(points: Mapping[str, Vector]) -> dict[str, Vector]:
    forward = _forward(points)
    result = {"FORWARD": forward, "BACK": -forward, "UP": UP.copy(), "DOWN": -UP}
    for s in ("l", "r"):
        result[f"HAND_{s.upper()}"] = _hand_frame(points, s, forward)[1]
    return result


def _reference_axes(reference: bpy.types.Object) -> dict[str, tuple[Vector, Vector]]:
    """(Y, Z) axes of each bone of a reference armature at rest, in its armature space."""
    if not isinstance(reference.data, bpy.types.Armature):
        raise TypeError(f"orient_like: {reference.name!r} is not an armature")
    axes: dict[str, tuple[Vector, Vector]] = {}
    for bone in reference.data.bones:
        # Not Bone.y_axis / z_axis: those are relative to the parent bone.
        m = bone.matrix_local.to_3x3()
        axes[bone.name] = ((m @ Vector((0.0, 1.0, 0.0))).normalized(), (m @ Vector((0.0, 0.0, 1.0))).normalized())
    return axes


def build_rig(
    markers: Mapping[str, Vector],
    spec: RigSpec = HUMANOID_UE,
    *,
    name: str = "Armature",
    orient_like: bpy.types.Object | None = None,
    controls: bool = True,
) -> bpy.types.Object:
    """
    Build an armature on body markers.

    Bones go to the collections ``Deform``, ``Twist``, ``Controls`` (and ``Secondary`` for
    ``add_chain``). Twist bones copy part of their driver's local Y rotation. With ``controls``,
    each limb gets an IK control bone at its end (the end bone copies its rotation) and a pole
    bone, both children of the first bone (``root``); each limb is bent slightly at rest so IK
    bends it the right way (knees forward, elbows back).

    :param markers: World positions of every ``MARKERS`` key (``markers_from_mesh``); a
        ``derived_points`` key given here overrides the derived one.
    :param spec: The skeleton.
    :param name: The armature object. An existing armature object of that name is rebuilt in
        place: its transform, parent and the modifiers that use it are kept; its bones, pose
        transforms and pose-bone constraints are replaced (and left alone if the build fails).
    :param orient_like: An armature whose same-named bones' roll convention (Z axis about the
        bone, in armature space: both armatures' spaces are taken as the character's) the new
        bones copy.
    :param controls: Add the IK controls.
    :return: The armature object. The active object, its mode and the selection are as before.
    :raises TypeError: If ``orient_like`` is not an armature object.
    :raises ValueError: For missing markers, an unknown or malformed expression, coincident
        head and tail, a parent defined later than its child, or an existing non-armature
        object named ``name``.
    """
    missing = [k for k in MARKERS if k not in markers]
    if missing:
        raise ValueError(f"missing markers: {', '.join(missing)}")
    points = derived_points(markers)
    obj = assemble(points, _directions(points), spec, name=name, orient_like=orient_like, controls=controls)
    obj["agent_markers"] = {k: list(v.to_tuple()) for k, v in markers.items()}
    return obj


def assemble(points: dict[str, Vector], directions: Mapping[str, Vector], spec: RigSpec, *, name: str,
             orient_like: bpy.types.Object | None = None, controls: bool = True) -> bpy.types.Object:
    """
    Build an armature on points of any kind of body: ``build_rig`` without its humanoid markers.

    :param points: World positions by the names ``spec`` uses. Limbs too straight at a joint have it moved.
    :param directions: World directions by the names ``spec`` uses, ``FORWARD`` among them.
    :raises ValueError, TypeError: As ``build_rig``.
    """
    _bend_limbs(points, spec.limbs, directions)
    names = {b.name for b in spec.bones}
    seen: set[str] = set()
    for bone in spec.bones:
        if bone.parent is not None and bone.parent not in names:
            raise ValueError(f"{bone.name}: unknown parent {bone.parent!r}")
        if bone.parent is not None and bone.parent not in seen:
            raise ValueError(f"{bone.name}: its parent {bone.parent!r} must come before it")
        if bone.name in seen:
            raise ValueError(f"{bone.name}: defined twice")
        seen.add(bone.name)
    heads = {b.name: _evaluate(b.head, points) for b in spec.bones}
    tails = {b.name: _evaluate(b.tail, points) for b in spec.bones}
    for bone in spec.bones:
        if (tails[bone.name] - heads[bone.name]).length < 1e-6:
            raise ValueError(f"{bone.name}: head and tail coincide")
        if bone.roll not in directions:
            raise ValueError(f"{bone.name}: unknown roll {bone.roll!r} (one of {sorted(directions)})")
    reference = _reference_axes(orient_like) if orient_like is not None else {}

    existing = bpy.data.objects.get(name)
    if existing is not None and existing.type != 'ARMATURE':
        raise ValueError(f"{name!r} exists and is a {existing.type}, not an armature")
    matrix = existing.matrix_world.copy() if existing is not None else Matrix.Identity(4)
    limbs = spec.limbs if controls else []

    # Build the bones on a scratch object, and only then hand them to the rig: a failure
    # leaves an existing rig (its bones, pose and constraints) untouched.
    data = bpy.data.armatures.new(name)
    with _object_mode():
        scratch = bpy.data.objects.new(f"{name} (building)", data)
        bpy.context.scene.collection.objects.link(scratch)
        try:
            pole_angles = _build_bones(scratch, matrix, spec, heads, tails, directions, reference, limbs)
        except BaseException:
            bpy.data.objects.remove(scratch)
            bpy.data.armatures.remove(data)
            raise
        if existing is not None:
            bpy.data.objects.remove(scratch)
            obj = existing
            old = obj.data
            obj.data = data  # (through RNA, which rebuilds the pose for the new bones)
            assert isinstance(old, bpy.types.Armature)
            if old.users == 0:
                bpy.data.armatures.remove(old)
                data.name = name
        else:
            # The scratch object becomes the rig.
            obj = scratch
            obj.name = name
            target = bpy.context.collection
            if target != bpy.context.scene.collection:
                target.objects.link(obj)
                bpy.context.scene.collection.objects.unlink(obj)
        _set_up_pose(obj, spec, limbs, pole_angles)
    return obj


def _build_bones(obj: bpy.types.Object, matrix: Matrix, spec: RigSpec, heads: Mapping[str, Vector],
                 tails: Mapping[str, Vector], directions: Mapping[str, Vector],
                 reference: Mapping[str, tuple[Vector, Vector]], limbs: Sequence[LimbSpec]) -> dict[str, float]:
    """Make the bones in ``obj``'s armature, for a rig whose world matrix is ``matrix``.
    Returns each IK limb's pole angle by its lower bone."""
    to_local = matrix.inverted()
    to_local_3 = to_local.to_3x3()

    with _editing(obj) as armature:
        edit = armature.edit_bones
        built: dict[str, bpy.types.EditBone] = {}

        def add(bone_name: str, head: Vector, tail: Vector, roll: Vector, collection: str, deform: bool,
                parent: str | None, ref: str | None = None) -> bpy.types.EditBone:
            b = edit.new(bone_name)
            b.head = to_local @ head
            b.tail = to_local @ tail
            if ref is not None and ref in reference:
                # The reference bone's Z, turned onto this bone (both in armature space: the
                # convention is the character's, whatever either object's transform).
                ref_y, ref_z = reference[ref]
                b.align_roll(ref_y.rotation_difference((b.tail - b.head).normalized()) @ ref_z)
            else:
                b.align_roll(to_local_3 @ roll)
            b.use_deform = deform
            _collection(armature, collection).assign(b)
            if parent is not None:
                b.parent = built[parent]
                b.use_connect = (built[parent].tail - b.head).length < 1e-6
            built[bone_name] = b
            return b

        for bone in spec.bones:
            add(bone.name, heads[bone.name], tails[bone.name], directions[bone.roll], bone.collection,
                bone.deform, bone.parent, bone.name)

        root = spec.bones[0].name
        pole_angles: dict[str, float] = {}
        for limb in limbs:
            end = built[limb.end]
            world_head = matrix @ end.head
            world_tail = matrix @ end.tail
            inner = limb.control_in is not None
            add(limb.control, world_head, world_tail, matrix.to_3x3() @ end.z_axis, "Mechanism" if inner else "Controls",
                False, limb.control_in or root)
            if inner:
                _collection(armature, "Mechanism").is_visible = False
            upper, lower = built[limb.upper], built[limb.lower]
            joint = matrix @ upper.tail
            length = ((matrix @ upper.head) - joint).length + (joint - world_head).length
            line = (world_head - matrix @ upper.head).normalized()
            out = (directions[limb.bend] - line * directions[limb.bend].dot(line)).normalized()
            pole = joint + out * (0.5 * length)
            add(limb.pole, pole, pole + out * (0.1 * length), UP if abs(out.z) < 0.9 else directions["FORWARD"],
                "Controls", False, limb.pole_in or root)
            pole_angles[limb.lower] = _pole_angle(upper, lower, to_local @ pole)
    return pole_angles


def _set_up_pose(obj: bpy.types.Object, spec: RigSpec, limbs: Sequence[LimbSpec], pole_angles: Mapping[str, float]) -> None:
    """Rest pose, twist constraints and IK on the rig's (new) bones."""
    pose = obj.pose
    assert pose is not None
    # Bones named as in the rig's old armature keep their pose channel: clear it.
    for pose_bone in pose.bones:
        for constraint in list(pose_bone.constraints):
            pose_bone.constraints.remove(constraint)
        pose_bone.rotation_mode = 'QUATERNION'
        pose_bone.matrix_basis = Matrix.Identity(4)

    for twist in spec.twists:
        c = pose.bones[twist.bone].constraints.new('TRANSFORM')
        assert isinstance(c, bpy.types.TransformConstraint)
        c.name = "Twist"
        c.target = obj
        c.subtarget = twist.source
        c.owner_space = c.target_space = 'LOCAL'
        # The turn about Y that is left once the bone's swing is taken off. An Euler angle would do until the bone
        # swings by 90 degrees (an arm held out to the front, a thigh sat on), where it jumps.
        c.map_from = c.map_to = 'ROTATION'
        c.from_rotation_mode = 'SWING_TWIST_Y'
        c.map_to_y_from = 'Y'
        c.from_min_y_rot, c.from_max_y_rot = -math.pi, math.pi
        most = -math.pi * twist.influence if twist.invert else math.pi * twist.influence
        c.to_min_y_rot, c.to_max_y_rot = -most, most
        c.mix_mode_rot = 'REPLACE'

    for limb in limbs:
        ik = pose.bones[limb.lower].constraints.new('IK')
        assert isinstance(ik, bpy.types.KinematicConstraint)
        ik.target = obj
        ik.subtarget = limb.control
        ik.pole_target = obj
        ik.pole_subtarget = limb.pole
        ik.pole_angle = pole_angles[limb.lower]
        ik.chain_count = 2
        follow = pose.bones[limb.end].constraints.new('COPY_ROTATION')
        assert isinstance(follow, bpy.types.CopyRotationConstraint)
        follow.name = "IK rotation"
        follow.target = obj
        follow.subtarget = limb.control


@returns("limbs", "on", "keyed_by")
def controls(armature: bpy.types.Object, on: bool = True) -> dict[str, Any]:
    """
    Hand the arms and legs to their IK controls, or take them off them. An action that turns the
    limbs themselves (a walk, motion capture, a video's movement) takes them off its rig's controls
    while it plays, and they stay off when it is taken away; this gives them back, each control
    first put where its limb now is, so the pose stays as it is.

    :param on: True to pose the limbs with the controls, False to pose the limbs' own bones.
    :return: ``{"limbs", "on", "keyed_by"}``: how many limbs were switched, and the name of the
        action now playing if it keys this itself (its keys win at the next frame), else None.
    :raises TypeError: If ``armature`` is not an armature object, or ``on`` not True or False.
    :raises ValueError: If it has no IK limbs.
    """
    if not isinstance(armature, bpy.types.Object) or not isinstance(armature.data, bpy.types.Armature):  # pyright: ignore[reportUnnecessaryIsInstance] (MCP callers send any JSON type)
        raise TypeError(f"{getattr(armature, 'name', armature)!r} is not an armature")
    if not isinstance(cast(object, on), bool):
        raise TypeError(f"on must be True or False, not {on!r}")
    bpy.context.view_layer.update()
    pose = armature.pose
    assert pose is not None
    limbs = [(bone, c) for bone in pose.bones for c in bone.constraints
             if isinstance(c, bpy.types.KinematicConstraint) and c.target == armature and c.subtarget in pose.bones]
    if not limbs:
        raise ValueError(f"{armature.name!r} has no arms or legs held by IK controls")
    # Every matrix is read before anything moves: a control can carry another limb's.
    places: list[tuple[bpy.types.PoseBone, Matrix]] = []
    held: list[bpy.types.Constraint] = []
    for lower, ik in limbs:
        control = pose.bones[ik.subtarget]
        followers = [(b, c) for b in lower.children for c in b.constraints if c.type == 'COPY_ROTATION'
                     and getattr(c, "target", None) == armature and getattr(c, "subtarget", "") == control.name]
        held += [ik, *(c for _, c in followers)]
        end = followers[0][0] if followers else None
        matrix = end.matrix.copy() if end is not None else control.matrix.copy()
        matrix.translation = lower.tail
        places.append((control, matrix))
        upper = lower.parent
        if upper is None or ik.pole_target != armature or ik.pole_subtarget not in pose.bones:
            continue
        pole = pose.bones[ik.pole_subtarget]
        line = (lower.tail - upper.head).normalized()
        out = lower.head - upper.head
        out = out - line * out.dot(line)
        if out.length > 1e-4 * (upper.length + lower.length):  # a straight limb has no bend to aim at
            matrix = pole.matrix.copy()
            matrix.translation = lower.head + out.normalized() * (0.5 * (upper.length + lower.length))
            places.append((pole, matrix))
    if on:
        for bone, matrix in sorted(places, key=lambda item: len(item[0].parent_recursive)):
            bone.matrix = matrix
            bpy.context.view_layer.update()
    for constraint in held:
        constraint.influence = 1.0 if on else 0.0
    bpy.context.view_layer.update()
    action = armature.animation_data.action if armature.animation_data is not None else None
    keyed = action is not None and any(
        curve.data_path.endswith("].influence") and curve.data_path.startswith("pose.bones[")
        for layer in action.layers for strip in layer.strips
        if isinstance(strip, bpy.types.ActionKeyframeStrip) for bag in strip.channelbags for curve in bag.fcurves)
    return {"limbs": len(limbs), "on": on, "keyed_by": action.name if action is not None and keyed else None}


def _resample(points: Sequence[Vector], segments: int) -> list[Vector]:
    """``segments + 1`` points evenly spaced along the polyline."""
    lengths = [(b - a).length for a, b in itertools.pairwise(points)]
    total = sum(lengths)
    result = [points[0].copy()]
    k, walked = 0, 0.0
    for i in range(1, segments):
        at = total * i / segments
        while walked + lengths[k] < at:
            walked += lengths[k]
            k += 1
        result.append(points[k].lerp(points[k + 1], (at - walked) / lengths[k]))
    result.append(points[-1].copy())
    return result


def add_chain(
    armature: bpy.types.Object,
    prefix: str,
    points: Sequence[Vector],
    parent: str,
    *,
    segments: int | None = None,
    collection: str = "Secondary",
) -> list[str]:
    """
    Add a chain of connected deform bones (hair, cloth, tails) through world-space points.

    :param prefix: Bones are named ``<prefix>_01``, ``<prefix>_02``, ...
    :param points: The chain's polyline, root first.
    :param parent: The bone the chain hangs from.
    :param segments: Bones, evenly spaced along the polyline (default: one per polyline segment).
    :param collection: The bone collection.
    :return: The new bones' names, root first. Each bone's Z axis follows its parent's, turned
        along the chain (no sudden roll).
    :raises TypeError: If ``armature`` is not an armature object.
    :raises ValueError: For fewer than 2 points, a zero-length segment, ``segments`` < 1, an
        unknown parent or a bone name already in use.
    """
    if not isinstance(armature.data, bpy.types.Armature):
        raise TypeError(f"{armature.name!r} is not an armature")
    if len(points) < 2:
        raise ValueError(f"a chain needs at least 2 points, not {len(points)}")
    pts = [p.copy() for p in points]
    if any((b - a).length < 1e-6 for a, b in itertools.pairwise(pts)):
        raise ValueError("chain points must not coincide")
    count = len(pts) - 1 if segments is None else segments
    if count < 1:
        raise ValueError(f"segments must be at least 1, not {segments}")
    joints = _resample(pts, count) if segments is not None else pts
    names = [f"{prefix}_{i + 1:02d}" for i in range(count)]
    if parent not in armature.data.bones:
        raise ValueError(f"{armature.name!r} has no bone {parent!r}")
    taken = [n for n in names if n in armature.data.bones]
    if taken:
        raise ValueError(f"bones already exist: {', '.join(taken)}")
    to_local = armature.matrix_world.inverted()
    with _object_mode(), _editing(armature) as data:
        edit = data.edit_bones
        previous = edit[parent]
        z_axis = previous.z_axis.copy()
        group = _collection(data, collection)
        for i, bone_name in enumerate(names):
            b = edit.new(bone_name)
            b.head = to_local @ joints[i]
            b.tail = to_local @ joints[i + 1]
            y = (b.tail - b.head).normalized()
            z = z_axis - y * z_axis.dot(y)
            if z.length < 1e-4:  # parallel to the previous Z: any perpendicular
                z = y.orthogonal()
            b.align_roll(z)
            z_axis = b.z_axis.copy()
            b.parent = previous
            b.use_connect = i > 0
            b.use_deform = True
            group.assign(b)
            previous = b
    return names

