# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Characterisation, as MotionBuilder calls it: which bone of an armature is the hips, the spine,
each arm and leg and finger joint. Retargeting, cleanup and physics work on these slots, so any
two humanoid rigs can trade motion.

Bones are found by name first, for the usual conventions (Unreal's mannequin, Mixamo and
MotionBuilder, CMU and other BVH files, VRM, Rigify's ``DEF-`` bones, 3ds Max Biped); whatever
the names leave open is found from the shape of the hierarchy (legs are the chains going down
from the hips, arms the chains going sideways from the top of the spine).

Armature space is assumed to have +Z up, as Blender and its BVH importer give.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import bpy
from mathutils import Matrix, Quaternion, Vector

from .._result import returns

__all__ = (
    "CHAIN_SLOTS",
    "FINGERS",
    "REQUIRED_SLOTS",
    "SLOTS",
    "Characterization",
    "axes",
    "canonical_frame",
    "characterize",
    "t_pose_rotations",
)

#: Fingers, thumb first; each has joints 1 to 3 per side (``index_l_2``).
FINGERS: tuple[str, ...] = ("thumb", "index", "middle", "ring", "pinky")
#: Slots that hold a chain of bones, root to tip.
CHAIN_SLOTS: tuple[str, ...] = ("spine", "neck")
#: Every slot.
SLOTS: tuple[str, ...] = (
    "hips", "spine", "neck", "head",
    *(f"{part}_{side}" for side in ("l", "r")
      for part in ("clavicle", "upperarm", "forearm", "hand", "thigh", "calf", "foot", "toe")),
    *(f"{finger}_{side}_{joint}" for side in ("l", "r") for finger in FINGERS for joint in (1, 2, 3)),
)
#: Slots ``characterize`` must fill.
REQUIRED_SLOTS: tuple[str, ...] = (
    "hips", "spine", "head",
    *(f"{part}_{side}" for side in ("l", "r") for part in ("upperarm", "forearm", "hand", "thigh", "calf", "foot")),
)

# Base names (lower case, separators and side removed) for each body part. ``hip``, ``arm``,
# ``leg`` and ``shoulder`` mean a limb part only with a side (Mixamo's ``LeftArm`` is the upper arm).
_PARTS: dict[str, str] = {
    "pelvis": "hips", "hips": "hips", "hip": "hips", "spine": "spine", "chest": "spine", "upperchest": "spine",
    "lowerback": "spine", "abdomen": "spine", "torso": "spine", "neck": "neck", "head": "head",
    "clavicle": "clavicle", "collar": "clavicle", "collarbone": "clavicle",
    "upperarm": "upperarm", "uparm": "upperarm", "humerus": "upperarm",
    "lowerarm": "forearm", "forearm": "forearm", "hand": "hand", "wrist": "hand",
    "thigh": "thigh", "upleg": "thigh", "upperleg": "thigh", "calf": "calf", "lowerleg": "calf", "shin": "calf",
    "foot": "foot", "ankle": "foot", "toe": "toe", "toes": "toe", "toebase": "toe", "ball": "toe",
}
_SIDED_PARTS: dict[str, str] = {"hip": "thigh", "arm": "upperarm", "leg": "calf", "shoulder": "clavicle"}
_FINGER_NAMES: dict[str, str] = {"thumb": "thumb", "index": "index", "pointer": "index", "middle": "middle",
                                 "ring": "ring", "pinky": "pinky", "little": "pinky", "small": "pinky"}
_RIGIFY_SPINE = {0: "hips", 1: "spine", 2: "spine", 3: "spine", 4: "neck", 5: "neck", 6: "head"}
#: A hips-to-head direction this close to an armature axis is taken as that axis (see
#: ``canonical_frame``).
_SNAP_UP_DEGREES = 15.0
_WORDS = re.compile(r"[A-Z]+(?=[A-Z][a-z]|\d|$)|[A-Z]?[a-z]+|\d+")


@dataclass(frozen=True)
class Characterization:
    """Which bones fill each slot of one armature (see ``SLOTS``)."""

    #: The armature object's name.
    armature: str
    #: Slot to bones: one bone, or a chain root to tip for ``CHAIN_SLOTS``.
    slots: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    #: ``names``, ``topology`` or ``names+topology``: how the slots were found.
    method: str = "names"

    def bone(self, slot: str) -> str | None:
        """The slot's bone (a chain's first), or None if the rig has none."""
        bones = self.slots.get(slot, ())
        return bones[0] if bones else None

    def chain(self, slot: str) -> tuple[str, ...]:
        """The slot's bones, root to tip (one for a single-bone slot, none if unfilled)."""
        return tuple(self.slots.get(slot, ()))

    @returns(dynamic=True)
    def bones(self) -> dict[str, str]:
        """Each mapped bone's slot."""
        return {bone: slot for slot, chain in self.slots.items() for bone in chain}

    @returns("armature", "method", "slots", nested={"slots": ("*",)})
    def as_dict(self) -> dict[str, Any]:
        """Plain data, for JSON."""
        return {"armature": self.armature, "method": self.method,
                "slots": {slot: list(bones) for slot, bones in self.slots.items()}}


# --------------------------------------------------------------------------------------------
# Names


def _parse(name: str) -> tuple[str, str | None, list[int]]:
    """A bone name's (base, side ``l``/``r``/None, numbers)."""
    side: str | None = None
    vrm = re.match(r"(?i)J_(?:Bip|Sec|Adj)_([LRC])_(.*)", name)
    if vrm:
        side = {"l": "l", "r": "r"}.get(vrm.group(1).lower())
        name = vrm.group(2)
    name = re.sub(r"^.*:", "", name)  # mixamorig:Hips
    name = re.sub(r"(?i)^(?:DEF|ORG|CC_Base)[-_]|^Bip0*1[ _]", "", name)
    words: list[str] = []
    for piece in re.split(r"[^A-Za-z0-9]+", name):
        words += _WORDS.findall(piece)
    alpha: list[str] = []
    numbers: list[int] = []
    for word in words:
        lower = word.lower()
        if lower in ("l", "left"):
            side = "l"
        elif lower in ("r", "right"):
            side = "r"
        elif word.isdigit():
            numbers.append(int(word))
        elif lower != "f":  # Rigify's f_index
            alpha.append(lower)
    return "".join(alpha), side, numbers


def _slot_for(name: str) -> tuple[str, int] | None:
    """The slot a bone's name says it fills, with its number (for chain order and finger joints)."""
    if name.startswith("DEF-spine"):
        number = re.fullmatch(r"DEF-spine(?:\.(\d+))?", name)
        if number:
            index = int(number.group(1) or 0)
            if index in _RIGIFY_SPINE:
                return _RIGIFY_SPINE[index], index
        return None
    base, side, numbers = _parse(name)
    for prefix in ("hand", "finger"):  # Mixamo LeftHandIndex1, some rigs Finger_Index
        if base.startswith(prefix) and base[len(prefix):] in _FINGER_NAMES:
            base = base[len(prefix):]
    if base in _FINGER_NAMES:
        joint = numbers[0] if numbers else 1
        if side is None or not 1 <= joint <= 3:
            return None
        return f"{_FINGER_NAMES[base]}_{side}_{joint}", joint
    part = _SIDED_PARTS.get(base) if side is not None and base in _SIDED_PARTS else _PARTS.get(base)
    if part is None:
        return None
    index = numbers[0] if numbers else 0
    if part in ("hips", "spine", "neck", "head"):
        return (part, index) if side is None else None
    return (f"{part}_{side}", index) if side is not None else None


def _depth(bone: bpy.types.Bone) -> int:
    depth = 0
    parent = bone.parent
    while parent is not None:
        depth += 1
        parent = parent.parent
    return depth


def _is_ancestor(ancestor: bpy.types.Bone, bone: bpy.types.Bone) -> bool:
    parent = bone.parent
    while parent is not None:
        if parent == ancestor:
            return True
        parent = parent.parent
    return False


def _by_names(armature: bpy.types.Armature) -> dict[str, tuple[str, ...]]:
    found: dict[str, list[tuple[int, int, str]]] = {}
    for bone in armature.bones:
        match = _slot_for(bone.name)
        if match is not None:
            found.setdefault(match[0], []).append((_depth(bone), match[1], bone.name))
    slots: dict[str, tuple[str, ...]] = {}
    for slot, candidates in found.items():
        candidates.sort()
        if slot in CHAIN_SLOTS:
            # One path down the hierarchy: drop bones that are not ancestors of the next.
            chain: list[str] = []
            for _, _, name in candidates:
                if not chain or _is_ancestor(armature.bones[chain[-1]], armature.bones[name]):
                    chain.append(name)
            slots[slot] = tuple(chain)
        else:
            slots[slot] = (candidates[0][2],)  # the one nearest the root (Rigify's .001 segments follow it)
    return slots


# --------------------------------------------------------------------------------------------
# Topology


def _direction(bone: bpy.types.Bone) -> Vector:
    return (bone.tail_local - bone.head_local).normalized()


#: The slot whose joint a limb slot's bone points at.
_NEXT_SLOT: dict[str, str] = {"clavicle": "upperarm", "upperarm": "forearm", "forearm": "hand", "thigh": "calf",
                              "calf": "foot", "foot": "toe"}
#: A bone with no mapped joint after it points along its tail unless the tail turns more than this
#: from the way its parent leads into it.
_TAIL_TRUST_DEGREES = 60.0


def _next_joint(data: bpy.types.Armature, ch: Characterization, slot: str, index: int) -> Vector | None:
    """Where (armature space) the mapped joint after bone ``index`` of ``slot`` is, if any."""
    chain = ch.chain(slot)
    following: str | None = None
    if index + 1 < len(chain):
        following = chain[index + 1]
    elif slot == "spine":
        following = (ch.chain("neck") or ch.chain("head") or (None,))[0]
    elif slot == "neck":
        following = ch.bone("head")
    else:
        part, _, rest = slot.partition("_")
        side = rest[:1]
        if part in _NEXT_SLOT:
            following = ch.bone(f"{_NEXT_SLOT[part]}_{side}")
        elif part == "hand":
            bases = [data.bones[name].head_local for finger in FINGERS if finger != "thumb"
                     if (name := ch.bone(f"{finger}_{side}_1")) is not None]
            return sum(bases, Vector()) / len(bases) if bases else None
        elif part in FINGERS:
            following = ch.bone(f"{part}_{side}_{int(rest[2:]) + 1}")
    return data.bones[following].head_local if following is not None else None


def _pointing(data: bpy.types.Armature, ch: Characterization, slot: str, index: int) -> Vector:
    """
    The way bone ``index`` of ``slot`` points at rest: to the next mapped joint (the forearm's for
    an upper arm, the next spine bone's, the finger bases' for a hand). A bone with none after it
    (a head, a fingertip) points along its tail, unless the tail turns more than
    ``_TAIL_TRUST_DEGREES`` from the way its parent leads into it: then it carries on that way.
    Tails are not trusted for limbs because an imported rig's need not follow them (an FBX read
    without automatic bone orientation points every tail along one axis).
    """
    bone = data.bones[ch.chain(slot)[index]]
    joint = _next_joint(data, ch, slot, index)
    if joint is not None and (joint - bone.head_local).length > 1e-6:
        return (joint - bone.head_local).normalized()
    tail = _direction(bone)
    if bone.parent is not None:
        lead = bone.head_local - bone.parent.head_local
        if lead.length > 1e-6 and (tail.length < 0.5 or tail.angle(lead) > math.radians(_TAIL_TRUST_DEGREES)):
            return lead.normalized()
    return tail


def _longest_path(bone: bpy.types.Bone) -> list[bpy.types.Bone]:
    """``bone`` and its descendants along the longest chain (by bone count, then length)."""
    best: list[bpy.types.Bone] = []
    best_length = -1.0
    for child in bone.children:
        path = _longest_path(child)
        length = sum(b.length for b in path)
        if len(path) > len(best) or (len(path) == len(best) and length > best_length):
            best, best_length = path, length
    return [bone, *best]


def _longest_pair(path: Sequence[bpy.types.Bone]) -> int:
    """Where along ``path`` the two longest consecutive bones start (a limb's two long bones)."""
    return max(range(max(1, len(path) - 1)), key=lambda k: sum(b.length for b in path[k:k + 2]))


def _by_topology(armature: bpy.types.Armature) -> dict[str, tuple[str, ...]]:
    roots = [b for b in armature.bones if b.parent is None]
    if not roots:
        return {}
    root = max(roots, key=lambda b: len(b.children_recursive))
    hips = root
    while len(hips.children) < 3 and len(hips.children) == 1:
        hips = hips.children[0]
    if len(hips.children) < 3:
        return {}
    slots: dict[str, tuple[str, ...]] = {"hips": (hips.name,)}
    paths = [_longest_path(child) for child in hips.children]
    down = sorted((p for p in paths if p[-1].tail_local.z < hips.head_local.z - 1e-6 and len(p) >= 3),
                  key=lambda p: -len(p))[:2]
    up = [p for p in paths if p[0].tail_local.z > hips.head_local.z and p not in down]
    for path in down:
        side = "l" if path[0].tail_local.x > hips.head_local.x else "r"
        k = _longest_pair(path)  # thigh and calf: a hip-joint bone may come first
        for part, bone in zip(("thigh", "calf", "foot", "toe"), path[k:], strict=False):
            slots[f"{part}_{side}"] = (bone.name,)
    if up:
        spine_path = max(up, key=len)
        chest_index = next((k for k, b in enumerate(spine_path) if len(b.children) >= 3), None)
        if chest_index is not None:
            chest = spine_path[chest_index]
            slots["spine"] = tuple(b.name for b in spine_path[:chest_index + 1])
            branches = [_longest_path(child) for child in chest.children]
            head_path = max(branches, key=lambda p: p[-1].tail_local.z)
            slots["head"] = (head_path[-1].name,)
            if len(head_path) > 1:
                slots["neck"] = tuple(b.name for b in head_path[:-1])
            for path in branches:
                if path is head_path or len(path) < 3:
                    continue
                side = "l" if path[-1].tail_local.x > chest.head_local.x else "r"
                k = _longest_pair(path[:4])  # upper arm and forearm: a clavicle may come first
                if k > 0:
                    slots[f"clavicle_{side}"] = (path[k - 1].name,)
                for part, bone in zip(("upperarm", "forearm", "hand"), path[k:], strict=False):
                    slots[f"{part}_{side}"] = (bone.name,)
    return slots


# --------------------------------------------------------------------------------------------
# Public


def _armature_data(armature: object) -> bpy.types.Armature:
    if not isinstance(armature, bpy.types.Object):
        raise TypeError(f"armature must be an object, not {type(armature).__name__}")
    data = armature.data
    if not isinstance(data, bpy.types.Armature):
        raise TypeError(f"{armature.name!r} is not an armature")
    return data


def characterize(armature: bpy.types.Object, *, overrides: Mapping[str, str | Sequence[str]] | None = None
                 ) -> Characterization:
    """
    Find the bone (or chain, for ``spine`` and ``neck``) filling each slot of ``armature``: by
    name, then from the hierarchy for required slots the names leave open.

    :param overrides: Slot to bone name (or chain of names), taking precedence over both.
    :raises ValueError: Listing the required slots (``REQUIRED_SLOTS``) left unresolved, or for an
        override naming an unknown slot or bone.
    """
    data = _armature_data(armature)
    slots = _by_names(data)
    method = "names"
    missing = [s for s in REQUIRED_SLOTS if s not in slots]
    if missing:
        topology = _by_topology(data)
        filled = {slot: bones for slot, bones in topology.items() if slot not in slots}
        if filled:
            method = "names+topology" if slots else "topology"
            slots.update(filled)
    for slot, value in (overrides or {}).items():
        if slot not in SLOTS:
            raise ValueError(f"unknown slot {slot!r}; slots: {', '.join(SLOTS)}")
        bones = (value,) if isinstance(value, str) else tuple(value)
        for name in bones:
            if name not in data.bones:
                raise ValueError(f"override {slot!r}: {armature.name!r} has no bone {name!r}")
        slots[slot] = bones
    missing = [s for s in REQUIRED_SLOTS if not slots.get(s)]
    if missing:
        raise ValueError(f"could not find these slots in {armature.name!r}: {', '.join(missing)}; "
                         "name them with overrides={slot: bone}")
    ordered = {slot: tuple(slots[slot]) for slot in SLOTS if slots.get(slot)}
    return Characterization(armature.name, ordered, method)


def canonical_frame(armature: bpy.types.Object, ch: Characterization) -> Matrix:
    """
    The character's axes in armature space, as the columns of a rotation: its left, its
    forward and up (Blender's convention for a character is left +X, forward -Y, up +Z).

    Up is the way from the hips to the head, snapped to the nearest armature axis when within
    ``_SNAP_UP_DEGREES`` of it: a spine leaning a little at rest does not tilt the ground, which
    root motion would otherwise climb (1° over a 3 m walk is 5 cm).
    """
    data = _armature_data(armature)
    bones = data.bones
    hips = bones[ch.bone("hips") or ""]
    head = bones[ch.bone("head") or ""]
    up = (head.head_local - hips.head_local).normalized()
    if up.length < 0.5:
        up = Vector((0.0, 0.0, 1.0))
    axis = max(range(3), key=lambda i: abs(up[i]))
    if abs(up[axis]) >= math.cos(math.radians(_SNAP_UP_DEGREES)):
        snapped = Vector((0.0, 0.0, 0.0))
        snapped[axis] = math.copysign(1.0, up[axis])
        up = snapped
    across = bones[ch.bone("upperarm_l") or ""].head_local - bones[ch.bone("upperarm_r") or ""].head_local
    left = (across - up * across.dot(up)).normalized()
    if left.length < 0.5:
        left = Vector((1.0, 0.0, 0.0))
    forward = Vector((left.y * up.z - left.z * up.y, left.z * up.x - left.x * up.z, left.x * up.y - left.y * up.x))
    return Matrix(((left.x, forward.x, up.x), (left.y, forward.y, up.y), (left.z, forward.z, up.z)))


def axes(frame: Matrix) -> tuple[Vector, Vector, Vector]:
    """A ``canonical_frame``'s left, forward and up axes."""
    return (frame @ Vector((1.0, 0.0, 0.0)), frame @ Vector((0.0, 1.0, 0.0)), frame @ Vector((0.0, 0.0, 1.0)))


def _canonical_direction(slot: str, frame: Matrix) -> Vector | None:
    """The way a slot's bone points in the T-pose (None: as it rests)."""
    left, _, up = axes(frame)
    if slot in ("spine", "neck", "head"):
        return up.copy()
    part, _, rest = slot.partition("_")
    side = rest[:1]
    if part in ("clavicle", "upperarm", "forearm", "hand", *FINGERS) and part != "thumb":
        return left.copy() if side == "l" else -left
    if part in ("thigh", "calf"):
        return -up
    return None


@returns(dynamic=True)
def t_pose_rotations(armature: bpy.types.Object, ch: Characterization) -> dict[str, Quaternion]:
    """
    Each mapped bone's rotation in armature space when the character stands in a T-pose (spine
    and head up, arms and fingers straight out to the sides, legs straight down), facing as
    ``canonical_frame`` says. Hips, feet, toes and thumbs keep their rest rotation. Rest poses
    differ between rigs (A-pose, T-pose, bent knees); retargeting goes through this common pose.
    A bone's direction is from its joint to the next mapped joint (see ``_pointing``), not its
    own axis, which an imported rig need not line up with the limb.
    """
    data = _armature_data(armature)
    frame = canonical_frame(armature, ch)
    rotations: dict[str, Quaternion] = {}
    for slot, chain in ch.slots.items():
        target = _canonical_direction(slot, frame)
        for index, name in enumerate(chain):
            rest = data.bones[name].matrix_local.to_quaternion()
            if target is None:
                rotations[name] = rest
            else:
                rotations[name] = _pointing(data, ch, slot, index).rotation_difference(target) @ rest
    return rotations
