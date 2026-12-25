# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
How a character is built: how big its head is, how long its legs, how broad its shoulders.

The sliders (:mod:`agent.hero.sliders`) shape a figure within a few centimetres. :func:`set` goes from a figure of two and
a half heads to one of nine: each part is made longer, wider or bigger along its bones, and everything that belongs to the
character goes with it, its skeleton, all its shape keys, the eyes, and the hair and clothes bound to the skeleton. The
parts are named in :data:`PARTS`, each 1 on the character as it was made. They can be set again at any time: what was set
before is taken back exactly first, whatever was sculpted or keyed since.

Typical use::

    agent.hero.proportions.set(obj, heads_tall=3)                     # small and big-headed, as tall as before
    agent.hero.proportions.set(obj, {"legs": 1.25, "shoulders": 1.1})  # only these change
    agent.hero.proportions.set(obj, heads_tall=8, height=1.85)
    agent.hero.proportions.get(obj)["legs"]
"""

from __future__ import annotations

__all__ = ("LARGEST", "PARTS", "SMALLEST", "as_made", "get", "set")

import json
import math
from collections.abc import Generator, Mapping
from contextlib import contextmanager
from typing import Any, cast

import bpy
import numpy as np
import numpy.typing as npt
from mathutils import Matrix, Vector

from .. import _weights
from .._numbers import number, shown
from .._result import returns
from ..checkpoint import transaction
from ..rig.builder import (
    _editing,  # pyright: ignore[reportPrivateUsage]  (edit mode on a rig, and back)
    _object_mode,  # pyright: ignore[reportPrivateUsage]
)
from ..schema import suggest
from .base import (
    _landmarks_of,  # pyright: ignore[reportPrivateUsage]  (the one landmark reader)
    _mesh_object,  # pyright: ignore[reportPrivateUsage]
)

Floats = npt.NDArray[np.float64]

#: What can be set, and what each changes. 1 is the character as it was made.
PARTS: dict[str, str] = {
    "head": "the head's size",
    "neck": "the neck's length",
    "neck_width": "the neck's thickness",
    "torso": "the torso's length",
    "chest": "the rib cage's width and depth",
    "hips": "the hips' width and depth",
    "shoulders": "how far the shoulders reach out from the rib cage",
    "arms": "the arms' length",
    "arm_width": "the arms' thickness",
    "hands": "the hands' size",
    "legs": "the legs' length",
    "leg_width": "the legs' thickness",
    "feet": "the feet's size",
}
#: The least and most each can be.
SMALLEST, LARGEST = 0.2, 4.0

_KEPT = "agent_proportions"  # on the rig: what is set, and where its bones were before
_SPREAD = "agent_proportions_spread"  # on each mesh: how often its weights are averaged, which has to stay
#: How far the bones' shares are spread over the skin, in heights of the figure. A chest point with a few hundredths of an
#: arm that becomes a third as long would otherwise leave its neighbours, and crease the skin.
_REACH = 0.018
_MOST_ROUNDS = 80
_NEEDED = ("pelvis", "spine_01", "neck_01", "head", "clavicle_l", "clavicle_r", "upperarm_l", "upperarm_r", "lowerarm_l",
           "lowerarm_r", "hand_l", "hand_r", "thigh_l", "thigh_r", "calf_l", "calf_r", "foot_l", "foot_r")
#: The controls on the root, and the bone whose head each stays with.
_CONTROLS = {"ctrl_ik_hand": "hand", "ctrl_pole_elbow": "lowerarm", "ctrl_ik_foot": "foot", "ctrl_pole_knee": "calf"}
#: How each part changes from a tall figure to a small one, as a power of one number. The smaller, the bigger the head
#: against all else, the shorter the legs against the torso, and the sturdier the limbs against their length.
_BUILD = {"neck": 0.8, "neck_width": 0.35, "torso": 0.75, "chest": 0.45, "hips": 0.45, "shoulders": 0.35, "arms": 1.0,
          "arm_width": 0.35, "hands": 0.4, "legs": 1.2, "leg_width": 0.35, "feet": 0.4}
_SUITS = {"neck_width": "neck", "arm_width": "arms", "hands": "arms", "leg_width": "legs", "feet": "legs"}
_HEADS = (1.8, 12.0)


def suited(factors: Mapping[str, float]) -> dict[str, float]:
    """Proportions with the thickness of the limbs and neck and the size of the hands and feet that suit their lengths,
    where ``factors`` does not give them."""
    found = {**dict.fromkeys(PARTS, 1.0), **factors}
    for part, after in _SUITS.items():
        if part not in factors:
            found[part] = found["head"] * (found[after] / found["head"]) ** (_BUILD[part] / _BUILD[after])
    return found


def _stem(name: str) -> tuple[str, str]:
    return (name[:-2], name[-2:]) if name.endswith(("_l", "_r")) else (name, "")


class Frame:
    """A character's skeleton as it was made, and what setting its proportions does to each of its bones."""

    def __init__(self, rig: bpy.types.Object) -> None:
        bones = cast(bpy.types.Armature, rig.data).bones
        missing = [name for name in _NEEDED if name not in bones]
        if missing:
            raise ValueError(f"obj: its rig {rig.name!r} is not a character's as agent.hero.base_character makes them: it "
                             f"has no bones {', '.join(missing)}")
        self.scale: float = float(rig.matrix_world.median_scale)
        self.names: list[str] = []
        stack = [bone for bone in bones if bone.parent is None]
        while stack:  # every bone after its parent
            bone = stack.pop(0)
            self.names.append(bone.name)
            stack += bone.children
        self.index: dict[str, int] = {name: k for k, name in enumerate(self.names)}
        self.parent: list[int] = [-1 if (up := bones[name].parent) is None else self.index[up.name] for name in self.names]
        kept = json.loads(str(rig.get(_KEPT, "{}")))
        self.factors: dict[str, float] = {**dict.fromkeys(PARTS, 1.0), **kept.get("factors", {})}
        self.size: float = float(kept.get("size", 1.0))
        ends = np.array([(*bones[name].head_local[:], *bones[name].tail_local[:]) for name in self.names])
        self.now: Floats = ends.reshape(-1, 2, 3)
        self.rest: Floats = self.now.copy()
        old = cast(dict[str, list[float]], kept.get("bones", {}))
        for name, place in old.items():
            if name in self.index:
                self.rest[self.index[name]] = np.reshape(place, (2, 3))
        if old:
            # Bones made since: where they would have been.
            back = np.linalg.inv(square(self.affines(self.factors, self.size)))
            for k, name in enumerate(self.names):
                if name not in old:
                    self.rest[k] = self.now[k] @ back[k, :3, :3].T + back[k, :3, 3]

    def _scaling(self, name: str, factors: Mapping[str, float]) -> Floats | None:
        """How a bone's surroundings are stretched about its head; None for one that goes with its parent."""
        part, _side = _stem(name)
        k = self.index[name]
        along = self.rest[k, 1] - self.rest[k, 0]
        up = np.array([0.0, 0.0, 1.0])
        if part == "head":
            return np.eye(3) * factors["head"]
        if part in ("hand", "foot"):
            return np.eye(3) * factors[part + "s" if part == "hand" else "feet"]
        if part == "pelvis":
            return _stretch(up, factors["torso"], factors["hips"])
        if part == "spine_01":
            return _stretch(up, factors["torso"], (2.0 * factors["hips"] + factors["chest"]) / 3.0)
        if part == "spine_02":
            return _stretch(up, factors["torso"], (factors["hips"] + 2.0 * factors["chest"]) / 3.0)
        if part.startswith("spine_"):
            return _stretch(up, factors["torso"], factors["chest"])
        if part.startswith("neck_"):
            return _stretch(up, factors["neck"], factors["neck_width"])
        if part == "clavicle":
            return _stretch(along, factors["shoulders"] * factors["chest"], math.sqrt(factors["chest"] * factors["arm_width"]))
        if part in ("upperarm", "lowerarm"):
            return _stretch(along, factors["arms"], factors["arm_width"])
        if part in ("thigh", "calf"):
            return _stretch(along, factors["legs"], factors["leg_width"])
        return None

    def affines(self, factors: Mapping[str, float], size: float) -> Floats:
        """Where each bone's surroundings go, (bones, 3, 4), in the rig's space: the feet stay on the ground."""
        found = np.zeros((len(self.names), 3, 4))
        found[:, :, :3] = np.eye(3)
        for k, name in enumerate(self.names):
            up = self.parent[k]
            if up >= 0:
                found[k] = found[up]
            turned = self._scaling(name, factors)
            if turned is not None:
                head = self.rest[k, 0]
                there = found[k, :, :3] @ head + found[k, :, 3]
                found[k, :, :3], found[k, :, 3] = turned, there - turned @ head
        for k, name in enumerate(self.names):
            part, side = _stem(name)
            if part in _CONTROLS and self.parent[k] <= 0:
                own = self.index[_CONTROLS[part] + side]
                if part.startswith("ctrl_ik"):
                    found[k] = found[own]
                else:  # as far from its joint as before
                    head = self.rest[own, 0]
                    found[k, :, 3] = found[own, :, :3] @ head + found[own, :, 3] - head
        # The soles were on the ground.
        feet = [self.index[name] for name in ("foot_l", "foot_r")]
        soles = [found[k, :, :3] @ (self.rest[k, 0] * (1.0, 1.0, 0.0)) + found[k, :, 3] for k in feet]
        found[:, 2, 3] -= np.mean([sole[2] for sole in soles])
        roots = [k for k, up in enumerate(self.parent) if up < 0]
        found[roots] = np.eye(3, 4)
        return found * size

    def tall(self, factors: Mapping[str, float]) -> float:
        """The height to the crown over what it was at first, with size 1."""
        k = self.index["head"]
        crown = self.rest[k, 1]
        made = self.affines(factors, 1.0)[k]
        return float((made[:, :3] @ crown + made[:, 3])[2] / crown[2])

    def weights(self, obj: bpy.types.Object) -> Floats:
        """
        (points, bones): how much each of a mesh's points goes with each bone, spread smoothly over the skin except for the
        head's share, so that a face keeps its shape; a point with no bone goes with the first.
        """
        # A bone that goes with its parent counts as it (a finger as the hand).
        with_: list[int] = []
        for k, name in enumerate(self.names):
            own = self.parent[k] < 0 or self._scaling(name, self.factors) is not None or _stem(name)[0] in _CONTROLS
            with_.append(k if own else with_[self.parent[k]])
        bones = {name: with_[k] for k, name in enumerate(self.names)}
        columns = {group.index: bones[group.name] for group in obj.vertex_groups if group.name in bones}
        mesh = cast(bpy.types.Mesh, obj.data)
        found = _weights.matrix(mesh, columns, len(bones)) if columns else np.zeros((len(mesh.vertices), len(bones)))
        total = found.sum(axis=1)
        found[total <= 0.0, 0] = 1.0
        found /= np.where(total > 0.0, total, 1.0)[:, None]
        used = np.flatnonzero(found.any(axis=0))
        head = self.index["head"]
        rounds = self.rounds(obj)
        if len(used) < 2 or rounds == 0:
            return found
        ends = np.empty(len(mesh.edges) * 2, dtype=np.int32)
        mesh.edges.foreach_get("vertices", ends)
        a, b = ends.reshape(-1, 2).T
        count = len(found)
        beside = np.maximum(np.bincount(a, minlength=count) + np.bincount(b, minlength=count), 1)
        kept = found[:, head].copy()
        for k in used[used != head]:
            share = found[:, k]
            for _ in range(rounds):
                near = np.bincount(a, share[b], count) + np.bincount(b, share[a], count)
                share = 0.5 * (share + near / beside)
            found[:, k] = share
        found[:, head] = 0.0
        rest = found.sum(axis=1)
        found *= np.divide(1.0 - kept, rest, out=np.zeros(count), where=rest > 0.0)[:, None]
        found[:, head] = np.where(rest > 0.0, kept, 1.0)
        return found

    def rounds(self, obj: bpy.types.Object) -> int:
        """How often to average a mesh's weights with their neighbours'; as it was at first, so that it can be taken back."""
        if _SPREAD in obj:
            return int(obj[_SPREAD])
        mesh = cast(bpy.types.Mesh, obj.data)
        if not mesh.edges:
            return 0
        co = np.empty(len(mesh.vertices) * 3)
        mesh.vertices.foreach_get("co", co)
        co = co.reshape(-1, 3)
        head = obj.vertex_groups.get("head")
        ends = np.empty(len(mesh.edges) * 2, dtype=np.int32)
        mesh.edges.foreach_get("vertices", ends)
        pairs = ends.reshape(-1, 2)
        if head is not None:
            below = _weights.of_group(mesh, head.index)[pairs].max(axis=1) < 0.5
            pairs = pairs[below] if below.any() else pairs
        edge = float(np.median(np.linalg.norm(co[pairs[:, 0]] - co[pairs[:, 1]], axis=1)))
        edge *= float(obj.matrix_world.median_scale)
        tall = float(self.now[self.index["head"], 1, 2]) * self.scale
        return min(_MOST_ROUNDS, round(2.0 * (_REACH * tall / max(edge, 1e-9)) ** 2))


def square(affines: Floats) -> Floats:
    """(n, 3, 4) as (n, 4, 4)."""
    last = np.broadcast_to(np.array([[[0.0, 0.0, 0.0, 1.0]]]), (len(affines), 1, 4))
    return np.concatenate((affines, last), axis=1)


def _stretch(along: Floats, length: float, width: float) -> Floats:
    way = along / np.linalg.norm(along)
    return np.eye(3) * width + (length - width) * np.outer(way, way)


def _similar(matrix: Matrix) -> Matrix:
    """The nearest to an affine matrix, about where it takes the origin, that only moves and scales: for what is rigid."""
    scale = abs(matrix.to_3x3().determinant()) ** (1.0 / 3.0)
    return Matrix.Translation(matrix.translation[:]) @ Matrix.Scale(scale, 4)


def _move_points(obj: bpy.types.Object, by: Floats) -> None:
    """Take each point of a mesh through its own affine ``by`` (points, 3, 4), in object space, in every shape key."""
    mesh = cast(bpy.types.Mesh, obj.data)
    count = len(mesh.vertices)
    held = np.empty(count * 3, dtype=np.float32)

    def through(co: Floats) -> npt.NDArray[np.float32]:
        return (np.einsum("nij,nj->ni", by[:, :, :3], co) + by[:, :, 3]).astype(np.float32).ravel()

    keys = mesh.shape_keys
    for block in keys.key_blocks if keys is not None else ():
        block.points.foreach_get("co", held)
        block.points.foreach_set("co", through(held.reshape(-1, 3).astype(np.float64)))
    mesh.vertices.foreach_get("co", held)
    mesh.vertices.foreach_set("co", through(held.reshape(-1, 3).astype(np.float64)))
    if "agent_tuck" in mesh.attributes:  # how far agent.garment.tuck moved each
        tucked = cast(bpy.types.FloatVectorAttribute, mesh.attributes["agent_tuck"])
        tucked.data.foreach_get("vector", held)
        turned = np.einsum("nij,nj->ni", by[:, :, :3], held.reshape(-1, 3))
        tucked.data.foreach_set("vector", turned.astype(np.float32).ravel())
    mesh.update()


def _carry(obj: bpy.types.Object, space: Matrix, by: Matrix) -> None:
    """
    Take a rigid thing, and what hangs on it, through ``by`` (the rig's space): its mesh is changed and not its scale.
    ``space`` is the object's own space in the rig's.
    """
    own = space.inverted() @ by @ space
    if isinstance(obj.data, bpy.types.Mesh):
        if obj.data.users > 1:
            obj.data = obj.data.copy()
        mesh = cast(bpy.types.Mesh, obj.data)
        mesh.transform(own, shape_keys=True)
        mesh.update()
        eye = obj.get("agent_eye")
        if eye is not None and hasattr(eye, "to_dict"):  # where agent.eyes looks for its middle
            record = cast(dict[str, Any], eye.to_dict())
            scale = own.median_scale
            record["centre"] = (own @ Vector(record["centre"]))[:]
            record["metres"], record["depth"] = record["metres"] * scale, record["depth"] * scale
            obj["agent_eye"] = record
        for child in obj.children:
            _carry(child, space @ child.matrix_parent_inverse @ child.matrix_basis, by)
    else:
        obj.matrix_basis = (space @ obj.matrix_basis.inverted()).inverted() @ Matrix.Translation(
            (by @ space.translation)[:]) @ space.to_3x3().to_4x4()


def rig_of(obj: bpy.types.Object) -> bpy.types.Object:
    for modifier in obj.modifiers:
        if isinstance(modifier, bpy.types.ArmatureModifier) and modifier.object is not None:
            return modifier.object
    raise ValueError(f"obj: {obj.name!r} has no rig: give the character's body, as agent.hero.base_character makes it")


def _heads(frame: Frame, obj: bpy.types.Object, factors: Mapping[str, float]) -> float:
    """How many of its heads, chin to crown, the character is tall."""
    marks = _landmarks_of(obj, ("chin", "crown"))
    mesh = cast(bpy.types.Mesh, obj.data)
    points = mesh.shape_keys.reference_key.points if mesh.shape_keys is not None else mesh.vertices
    chin, crown = (float(cast(Any, points[marks[name]]).co[2]) for name in ("chin", "crown"))
    scale = float(np.array(obj.matrix_world.to_scale()[:])[2] / np.array(rig_of(obj).matrix_world.to_scale()[:])[2])
    head = (crown - chin) * scale / (frame.size * frame.factors["head"])  # as it was made
    return frame.tall(factors) * float(frame.rest[frame.index["head"], 1, 2]) / (head * factors["head"])


def _built(frame: Frame, obj: bpy.types.Object, heads: float, given: Mapping[str, float]) -> dict[str, float]:
    """The proportions of a figure ``heads`` heads tall, with what is ``given`` as it is."""
    def at(amount: float) -> dict[str, float]:
        return {part: min(max(given.get(part, amount ** _BUILD.get(part, 0.0)), SMALLEST), LARGEST) for part in PARTS}

    low, high = 0.1, 4.0
    least, most = _heads(frame, obj, at(low)), _heads(frame, obj, at(high))
    if not least <= heads <= most:
        raise ValueError(f"heads_tall: with the other proportions as given it can be {least:.1f} to {most:.1f}, not "
                         f"{shown(heads)}")
    for _ in range(50):
        middle = math.sqrt(low * high)
        if _heads(frame, obj, at(middle)) < heads:
            low = middle
        else:
            high = middle
    return at(math.sqrt(low * high))


@returns(dynamic=True)
def get(obj: bpy.types.Object) -> dict[str, float]:
    """
    A character's proportions: {part: how long, wide or big it is, 1 as it was made} for each of :data:`PARTS`.

    :param obj: The character's body.
    :raises TypeError: For an ``obj`` that is not a mesh object.
    :raises ValueError: For one without a character's rig.
    """
    return dict(Frame(rig_of(_mesh_object(obj, "obj"))).factors)


@returns("proportions", "heads_tall", "height", "moved")
def set(obj: bpy.types.Object, proportions: Mapping[str, float] | None = None, *, heads_tall: float | None = None,
        height: float | None = None) -> dict[str, Any]:
    """
    Set how a character is built. Its skeleton is changed with it, at rest, so poses, animations and the export work as
    before; its feet stay on the ground. Clothes and hair bound to the skeleton go along; clothes on a much changed figure
    fit better when they are made again (``agent.hero.outfit.fit``).

    :param obj: The character's body, as ``agent.hero.base_character`` makes it.
    :param proportions: ``{part: factor}``, the parts of :data:`PARTS`, each 1 as the character was made, :data:`SMALLEST`
        to :data:`LARGEST`; the others stay as they are.
    :param heads_tall: How many heads tall it should be (a grown person is about 7.5, most anime figures 5.5 to 7, a chibi
        2 to 3): sets all the parts that ``proportions`` does not, so that the limbs suit the size of the head.
    :param height: Its height in metres; None keeps the one it has.
    :return: ``proportions`` (all, as :func:`get`), ``heads_tall``, ``height`` in metres (with the shape its sliders give it
        left out) and ``moved``, the names of the objects that went along.
    :raises TypeError: For an ``obj`` that is not a mesh object, or a value that is not a number.
    :raises ValueError: For one without a character's rig or landmarks, an unknown part, or a number out of range. Nothing
        is changed then.
    """
    obj = _mesh_object(obj, "obj")
    given = cast(object, {} if proportions is None else proportions)
    if not isinstance(given, Mapping):
        raise TypeError(f"proportions must map parts to numbers, not {shown(given)}")
    asked: dict[str, float] = {}
    for part, value in cast(Mapping[object, object], given).items():
        if not isinstance(part, str) or part not in PARTS:
            near = suggest(part, PARTS) if isinstance(part, str) else ""
            raise ValueError(f"proportions: {shown(part)} is no part{near}; there are {', '.join(PARTS)}")
        asked[part] = number(value, f"proportions[{part!r}]", low=SMALLEST, high=LARGEST)
    rig = rig_of(obj)
    frame = Frame(rig)
    if heads_tall is None:
        factors = {**frame.factors, **asked}
    else:
        factors = _built(frame, obj, number(heads_tall, "heads_tall", low=_HEADS[0], high=_HEADS[1]), asked)
    crown = float(frame.rest[frame.index["head"], 1, 2]) * rig.matrix_world.to_scale().z
    tall = crown * frame.tall(frame.factors) * frame.size
    if height is not None:
        tall = number(height, "height", low=0.05, high=100.0)
    size = tall / (crown * frame.tall(factors))
    before, after = square(frame.affines(frame.factors, frame.size)), square(frame.affines(factors, size))
    change = after @ np.linalg.inv(before)
    if float(np.abs(change - np.eye(4)).max()) < 1e-9:
        moved: list[str] = []
    else:
        with transaction():
            moved = _change(rig, frame, factors, size)
    return {"proportions": factors, "heads_tall": _heads(Frame(rig), obj, factors), "height": tall, "moved": moved}


@contextmanager
def as_made(obj: bpy.types.Object) -> Generator[None]:
    """A character as it was made, for work that counts on that, such as making its sliders; then as it is built again."""
    name = rig_of(obj).name
    frame = Frame(rig_of(obj))
    if frame.size == 1.0 and all(factor == 1.0 for factor in frame.factors.values()):
        yield
        return
    _ = _change(rig_of(obj), frame, dict.fromkeys(PARTS, 1.0), 1.0)
    try:
        yield
    finally:
        rig = bpy.data.objects[name]  # by name: work that failed may have put the file back
        _ = _change(rig, Frame(rig), frame.factors, frame.size)


def _change(rig: bpy.types.Object, frame: Frame, factors: Mapping[str, float], size: float) -> list[str]:
    """Take the skeleton and all that goes with it from the proportions it has to others."""
    before, after = square(frame.affines(frame.factors, frame.size)), square(frame.affines(factors, size))
    change = after @ np.linalg.inv(before)
    moved: list[str] = []
    hung: list[tuple[bpy.types.Object, Matrix]] = []  # what a bone carries, and where it is in the rig's space
    bones = cast(bpy.types.Armature, rig.data).bones
    for obj in rig.children:
        if obj.parent_type == 'BONE' and obj.parent_bone in bones:
            hung.append((obj, _tail(bones[obj.parent_bone]) @ obj.matrix_parent_inverse @ obj.matrix_basis))
    to_rig = rig.matrix_world.inverted()
    for obj in bpy.data.objects:
        if not isinstance(obj.data, bpy.types.Mesh) or not any(
                isinstance(modifier, bpy.types.ArmatureModifier) and modifier.object == rig for modifier in obj.modifiers):
            continue
        if obj.data.users > 1:
            obj.data = obj.data.copy()
        obj[_SPREAD] = frame.rounds(obj)
        weights = frame.weights(obj)
        own = np.array(to_rig @ obj.matrix_world, dtype=np.float64)
        # Each point's own way there, back over its own way here: weights that blend bones do so in both.
        count = len(weights)
        here = (weights @ before.reshape(-1, 16)).reshape(count, 4, 4)
        there = (weights @ after.reshape(-1, 16)).reshape(count, 4, 4)
        _move_points(obj, (np.linalg.inv(own) @ there @ np.linalg.inv(here) @ own)[:, :3])
        moved.append(obj.name)
    with _object_mode(), _editing(rig) as data:
        edit = data.edit_bones
        up = {bone.name: bone.z_axis.copy() for bone in edit}
        joined = {bone.name: bone.use_connect for bone in edit}
        for bone in edit:
            bone.use_connect = False
        for k, name in enumerate(frame.names):
            ends = frame.now[k] @ change[k, :3, :3].T + change[k, :3, 3]
            edit[name].head, edit[name].tail = ends.tolist()
            edit[name].align_roll(up[name])
        for bone in edit:
            bone.use_connect = joined[bone.name]
    for obj, space in hung:
        by = Matrix(change[frame.index[obj.parent_bone]].tolist())
        # A rigid thing stays with the spot of the bone it is on, and in shape.
        spot = space.translation if not isinstance(obj.data, bpy.types.Mesh) else _middle(obj, space)
        rigid = Matrix.Translation((by @ spot)[:]) @ _similar(by.to_3x3().to_4x4()) @ Matrix.Translation((-spot)[:])
        obj.matrix_parent_inverse = _tail(bones[obj.parent_bone]).inverted() @ space @ obj.matrix_basis.inverted()
        _carry(obj, space, rigid)
        moved.append(obj.name)
    places = {name: frame.rest[k].ravel().tolist() for k, name in enumerate(frame.names)}
    rig[_KEPT] = json.dumps({"factors": dict(factors), "size": size, "bones": places})
    rig.update_tag()
    bpy.context.view_layer.update()
    return moved


def _middle(obj: bpy.types.Object, space: Matrix) -> Vector:
    """The middle of an object's bounds, through ``space``."""
    return space @ (sum((Vector(corner[:]) for corner in obj.bound_box), Vector()) / 8.0)


def _tail(bone: bpy.types.Bone) -> Matrix:
    """Where a bone carries its children, at rest, in the rig's space."""
    return bone.matrix_local @ Matrix.Translation((0.0, bone.length, 0.0))
