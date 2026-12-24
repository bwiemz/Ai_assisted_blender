# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportPrivateUsage=false
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""A skeleton for a four-legged animal with controls to pose it by, and its skin bound to it."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import bpy
from mathutils import Vector

from .._numbers import shown
from .._result import returns
from ..rig.builder import UP, BoneSpec, LimbSpec, RigSpec, _object_mode, assemble
from .body import kind_of
from .find import JOINTS, locate

__all__ = ("LEGS", "MARK", "rig")

#: The custom property that says an armature is one of ``rig``'s, holding its joints.
MARK = "agent_animal"
#: Each leg's bones from the body down, with the bone that carries it.
LEGS: Mapping[str, tuple[str, str, str, str, str]] = {
    f"{end}_{side}": tuple(name if name == "pelvis" else f"{name}_{side}" for name in names)  # pyright: ignore[reportAssignmentType]
    for end, names in (("fore", ("scapula", "upperarm", "forearm", "fore_cannon", "fore_toes")),
                       ("hind", ("pelvis", "thigh", "shank", "hind_cannon", "hind_toes"))) for side in ("l", "r")}


def _spec(points: Mapping[str, Vector]) -> RigSpec:
    """The bones. Controls: ``root``, ``body``, and for each foot ``ctrl_<end>_foot``, ``ctrl_<end>_heel`` (turning
    the cannon about the ball of the foot) and a pole for the knee or elbow."""
    bones = [
        BoneSpec("root", None, "ground", "root_front", "UP", False, "Controls"),
        BoneSpec("body", "root", "centre", "centre_front", "UP", False, "Controls"),
        BoneSpec("pelvis", "body", "pelvis", "spine_1", "UP"),
        BoneSpec("spine_01", "pelvis", "spine_1", "spine_2", "UP"),
        BoneSpec("spine_02", "spine_01", "spine_2", "spine_3", "UP"),
        BoneSpec("spine_03", "spine_02", "spine_3", "neck_base", "UP"),
        BoneSpec("neck_01", "spine_03", "neck_base", "neck_mid", "BACK"),
        BoneSpec("neck_02", "neck_01", "neck_mid", "head_base", "BACK"),
        BoneSpec("head", "neck_02", "head_base", "nose", "UP"),
    ]
    for k, (name, parent) in enumerate((("belly_01", "spine_01"), ("belly_02", "spine_02"), ("sternum", "spine_03"))):
        bones.append(BoneSpec(name, parent, f"belly_{k}", f"belly_{k + 1}", "UP"))
    tail = sum(f"tail_{i}" in points for i in range(9))
    for i in range(1, tail):
        bones.append(BoneSpec(f"tail_{i:02d}", "pelvis" if i == 1 else f"tail_{i - 1:02d}", f"tail_{i - 1}", f"tail_{i}", "UP"))
    limbs: list[LimbSpec] = []
    for s in ("l", "r"):
        if f"ear_{s}" in points:
            bones.append(BoneSpec(f"ear_{s}", "head", f"ear_{s}", f"ear_tip_{s}", "FORWARD"))
        bones.append(BoneSpec(f"scapula_{s}", "spine_03", f"scapula_{s}", f"shoulder_{s}", "FORWARD"))
        for end, upper, lower, start, joint, low, bend in (
                ("fore", "upperarm", "forearm", "shoulder", "elbow", "carpus", "BACK"),
                ("hind", "thigh", "shank", "hip", "stifle", "hock", "FORWARD")):
            foot, heel = f"ctrl_{end}_foot_{s}", f"ctrl_{end}_heel_{s}"
            ball, toe = f"{end}_ball_{s}", f"{end}_toe_{s}"
            bones += [
                BoneSpec(f"{upper}_{s}", f"scapula_{s}" if end == "fore" else "pelvis", f"{start}_{s}", f"{joint}_{s}", "FORWARD"),
                BoneSpec(f"{lower}_{s}", f"{upper}_{s}", f"{joint}_{s}", f"{low}_{s}", "FORWARD"),
                BoneSpec(f"{end}_cannon_{s}", f"{lower}_{s}", f"{low}_{s}", ball, "FORWARD"),
                BoneSpec(f"{end}_toes_{s}", f"{end}_cannon_{s}", ball, toe, "UP"),
                BoneSpec(foot, "root", ball, toe, "UP", False, "Controls"),
                BoneSpec(heel, foot, ball, f"{low}_{s}", "FORWARD", False, "Controls"),
            ]
            limbs.append(LimbSpec(f"{upper}_{s}", f"{lower}_{s}", f"{end}_cannon_{s}", f"{start}_{s}", f"{joint}_{s}",
                                  f"{low}_{s}", bend, f"mch_{end}_ankle_{s}",
                                  f"ctrl_pole_{'elbow' if end == 'fore' else 'knee'}_{s}", control_in=heel, pole_in="body"))
    return RigSpec(bones, [], limbs)


def _placed(joints: Mapping[str, Vector]) -> tuple[dict[str, Vector], dict[str, Vector]]:
    """The points of the bones, and the directions they are turned by."""
    points = {name: place.copy() for name, place in joints.items()}
    forward = points["fore_ball_l"] + points["fore_ball_r"] - points["hind_ball_l"] - points["hind_ball_r"]
    forward.z = 0.0
    if forward.length < 1e-6:
        raise ValueError("cannot tell which way it faces: its front feet are over its hind feet")
    long = 0.5 * forward.length
    forward.normalize()
    points["root_front"] = points["ground"] + forward * (0.35 * long)
    points["centre"] = 0.5 * (points["pelvis"] + points["spine_3"])
    points["centre_front"] = points["centre"] + forward * (0.3 * long)
    return points, {"FORWARD": forward, "BACK": -forward, "UP": UP.copy()}


def _ears(mesh: bpy.types.Object, points: Mapping[str, Vector], directions: Mapping[str, Vector]) -> dict[str, Vector]:
    """Ears and their roots: what stands farthest out of the head's middle, up and to each side."""
    import numpy as np

    from ..rig.markers import _surface_samples

    base, nose = points["head_base"], points["nose"]
    co = _surface_samples(mesh, 30_000, 3)
    long = (nose - base).length
    left = UP.cross(directions["FORWARD"])
    near = co - np.array(base)
    near = near[np.linalg.norm(near, axis=1) < 0.95 * long]
    out: dict[str, Vector] = {}
    if len(near) < 50:
        return out
    aside, ahead = near @ np.array(left), near @ np.array(directions["FORWARD"])
    back = ahead < 0.45 * long
    top = float(np.percentile(near[back & (np.abs(aside) < 0.08 * long)][:, 2], 95.0)) if (back & (np.abs(aside) < 0.08 * long)).any() else 0.0
    for side, sign in (("l", 1.0), ("r", -1.0)):
        own = near[back & (aside * sign > 0.05 * long)]
        if not len(own):
            return {}
        reach = own[:, 2] + 0.7 * np.abs(own @ np.array(left))
        tip = own[int(np.argmax(reach))]
        beyond = own[np.linalg.norm(own - tip, axis=1) < 0.12 * long].mean(axis=0)
        if beyond[2] < top + 0.1 * long and abs(float(beyond @ np.array(left))) < 0.45 * long:
            return {}
        inner = np.array((*(0.45 * beyond[:2]), min(0.7 * top, 0.6 * float(beyond[2]))))
        root = beyond + (inner - beyond) * 0.62
        out[f"ear_{side}"], out[f"ear_tip_{side}"] = base + Vector(root.tolist()), base + Vector(tip.tolist())
    return out


@returns("armature", "mesh", "kind", "bones", "controls", "joints", "tail", "ears", "bound")
def rig(mesh: bpy.types.Object, kind: str | None = None, *, joints: Mapping[str, Sequence[float]] | None = None,
        name: str | None = None, forward: Sequence[float] | None = None, bind: bool = True) -> dict[str, Any]:
    """
    Give a four-legged animal's mesh a skeleton to pose it by, and bind the mesh to it.

    The mesh stands on its four feet, legs apart from each other, facing any way (``find``). Pose the animal
    by the bones of the collection ``Controls``: ``root`` carries everything, ``body`` the trunk while the feet
    stay; ``ctrl_fore_foot_l`` and the like put a foot, ``ctrl_fore_heel_l`` lifts its heel about its ball, and
    ``ctrl_pole_elbow_l`` and ``ctrl_pole_knee_l`` say where a joint points. ``pelvis``, ``spine_01`` to
    ``spine_03``, ``neck_01``, ``neck_02``, ``head``, ``tail_01`` on, ``ear_l`` and ``scapula_l`` are turned
    themselves. ``gait`` makes it walk.

    :param kind: DOG, CAT, HORSE, COW, DEER or BEAR, the most like it; told from its legs by default.
    :param joints: World places of joints to use in place of those found, by ``find``'s names.
    :param name: The armature's name; one of that name is rebuilt in place. By default the mesh's and " Rig".
    :param forward: The way it faces, if it is taken for the other.
    :param bind: Bind the mesh (``skin.bind``); otherwise only the armature is made.
    :return: ``armature``, ``mesh``, the ``kind`` it went by, how many ``bones`` deform it, its ``controls``, the ``joints`` found,
        whether it has a ``tail`` and ``ears``, and ``bound``: what ``skin.bind`` returns, or None.
    :raises TypeError: For an object that is not a mesh.
    :raises ValueError: When it does not stand on four feet, or for an unknown kind or joint.
    """
    found, known = locate(mesh, kind, forward)
    for key, place in (joints or {}).items():
        if key not in JOINTS:
            raise ValueError(f"joints: there is no joint {shown(key)} (one of {', '.join(JOINTS)})")
        if len(place) != 3:
            raise ValueError(f"joints: {key} must be a place of three numbers, not {shown(place)}")
        found[key] = Vector(place)
    points, directions = _placed(found)
    if "ear_l" not in points:
        points.update(_ears(mesh, points, directions))
    spec = _spec(points)
    label = f"{mesh.name} Rig" if name is None else name
    obj = assemble(points, directions, spec, name=label)
    data = obj.data
    assert isinstance(data, bpy.types.Armature)
    obj[MARK] = {key: list(place.to_tuple()) for key, place in found.items()}
    obj["agent_supple"] = kind_of(known).supple
    obj.show_in_front = True
    _finish(obj)
    bound = None
    if bind:
        from ..skin import bind as bind_skin

        with _object_mode():
            bound = bind_skin(mesh, obj, bones=[bone.name for bone in data.bones if bone.use_deform])
    controls = [bone.name for bone in data.bones if any(c.name == "Controls" for c in bone.collections)]
    return {"armature": obj.name, "mesh": mesh.name, "kind": known, "bones": sum(bone.use_deform for bone in data.bones), "controls": controls,
            "joints": {key: [round(v, 5) for v in place] for key, place in found.items()},
            "tail": "tail_1" in points, "ears": "ear_l" in points, "bound": bound}


def _finish(obj: bpy.types.Object) -> None:
    """The toes follow the foot's control; controls have shapes and colours; the bones inside are thin."""
    pose = obj.pose
    assert pose is not None
    data = obj.data
    assert isinstance(data, bpy.types.Armature)
    data.display_type = 'STICK'
    for side in ("l", "r"):
        for end in ("fore", "hind"):
            follow = pose.bones[f"{end}_toes_{side}"].constraints.new('COPY_ROTATION')
            assert isinstance(follow, bpy.types.CopyRotationConstraint)
            follow.name = "Foot"
            follow.target = obj
            follow.subtarget = f"ctrl_{end}_foot_{side}"
    for bone in pose.bones:
        side = bone.name[-2:]
        if bone.name.startswith("ctrl_") or bone.name in ("root", "body"):
            bone.color.palette = 'THEME04' if side == "_l" else 'THEME01' if side == "_r" else 'THEME09'
    shapes = _shapes()
    for bone in pose.bones:
        if bone.name == "root":
            shape, scale = "Ring", (2.2, 2.2, 2.2)
        elif bone.name == "body":
            shape, scale = "Box", (1.6, 1.4, 1.0)
        elif bone.name.startswith("ctrl_pole"):
            shape, scale = "Ball", (0.6, 0.6, 0.6)
        elif "_foot_" in bone.name:
            shape, scale = "Box", (1.4, 1.5, 0.5)
        elif "_heel_" in bone.name:
            shape, scale = "Ring", (0.6, 0.6, 0.6)
        else:
            continue
        bone.custom_shape = shapes[shape]
        bone.custom_shape_scale_xyz = scale
        bone.custom_shape_wire_width = 2.0
        if "_foot_" in bone.name:  # level, however its toes slope
            along = data.bones[bone.name].matrix_local.to_3x3() @ Vector((0.0, 1.0, 0.0))
            bone.custom_shape_rotation_euler.x = math.asin(max(-1.0, min(1.0, -along.normalized().z)))


def _shapes() -> dict[str, bpy.types.Object]:
    """The wires controls are drawn as: objects in no scene, shared by every animal."""
    circle = [(math.cos(2.0 * math.pi * k / 24), math.sin(2.0 * math.pi * k / 24)) for k in range(24)]
    ring = [(k, (k + 1) % 24) for k in range(24)]
    corners = [(x, y, z) for x in (-0.5, 0.5) for y in (-0.2, 1.2) for z in (-0.5, 0.5)]
    wires: dict[str, tuple[list[tuple[float, float, float]], list[tuple[int, int]]]] = {
        "Ring": ([(x, y, 0.0) for x, y in circle], ring),
        "Box": (corners, [(a, b) for a in range(8) for b in range(a + 1, 8) if (a ^ b).bit_count() == 1]),
        "Ball": ([p for x, y in circle for p in ((x, y, 0.0), (x, 0.0, y), (0.0, x, y))],
                 [(3 * a + k, 3 * b + k) for a, b in ring for k in range(3)]),
    }
    out: dict[str, bpy.types.Object] = {}
    for name, (points, edges) in wires.items():
        label = f"Animal Control {name}"
        obj = bpy.data.objects.get(label)
        if obj is None or obj.type != 'MESH' or obj.library is not None:
            mesh = bpy.data.meshes.new(label)
            mesh.from_pydata(points, edges, [])
            obj = bpy.data.objects.new(label, mesh)
        out[name] = obj
    return out
