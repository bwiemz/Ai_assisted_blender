# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Somebody who stands and waits, in a film: breath, weight that goes from hip to hip over feet that stay, a head that looks about, a hand on its staff; and
hair and cloth that hang on all of it (``_hanging``). The scene is not changed: ``Figure.moved`` says where each part of the figure is at a moment, worked
out from its rig's bones and its meshes' own weights.
"""

from __future__ import annotations

__all__ = ("HELD", "NEEDS", "SHUT", "Figure", "worn_by")

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, cast, final

import bpy
import numpy as np
import numpy.typing as npt

from .. import _weights
from .._eye import Moved, Part
from ._eyes import visible
from ._hanging import Net, capsule, carried, flutter, knots
from ._hanging import play as hung
from ._moving import SWAYS, Wind, gust, seconds

Floats = npt.NDArray[np.float64]
Floats32 = npt.NDArray[np.float32]

#: Of a thing: the skeleton and its bone that hold it, as JSON, as a hand does a staff, whose foot stays where it is.
HELD = "agent_hand_held"
#: The shape keys that shut the eyes of whatever has them: the face (``agent.rig.face_shapes`` makes them), and the lashes on it.
SHUT = ("eyeBlinkLeft", "eyeBlinkRight")
#: Bones that a skeleton has to have.
NEEDS = ("pelvis", "spine_04", "head", *(f"{bone}_{side}" for side in ("l", "r") for bone in ("thigh", "calf", "foot", "ball", "upperarm", "lowerarm", "hand")))
_BONES = 4  # of a vertex
_CELL = {"HAIR": 0.034, "CLOTH": 0.038}  # metres: a knot of the net for each of these cells
_ROOTS = {"HAIR": 0.0, "CLOTH": 0.1}  # of its height: how much of a cloth is held at its top
_FAR = 0.45  # metres from where it is held: from there on it hangs freely


@dataclass(eq=False)
class _Worn:
    """A mesh on a figure, and what carries it."""

    #: Its vertices in the world, less the middle of the figure.
    rest: Floats32
    bones: npt.NDArray[np.int32]
    shares: Floats32
    net: Net | None = None
    knots: npt.NDArray[np.int32] | None = None
    parts: Floats32 | None = None
    normals: Floats32 | None = None
    #: What it is hung on, and the vertex there it goes with.
    on: tuple[_Worn, int] | None = None


def _turn(axis: Floats, degrees: float) -> Floats:
    """A rotation about an axis of length 1."""
    x, y, z = axis
    s, c = math.sin(math.radians(degrees)), math.cos(math.radians(degrees))
    cross = np.array(((0.0, -z, y), (z, 0.0, -x), (-y, x, 0.0)))
    return np.eye(3) + s * cross + (1.0 - c) * cross @ cross


def _about(place: Floats, turn: Floats, move: Any = 0.0) -> Floats:
    """A rotation about a place, and a way it goes after that."""
    out = np.eye(4)
    out[:3, :3] = turn
    out[:3, 3] = place - turn @ place + move
    return out


def _frame(way: Floats, side: Floats) -> Floats:
    x = way / max(float(np.linalg.norm(way)), 1e-9)
    y = side - (side @ x) * x
    y /= max(float(np.linalg.norm(y)), 1e-9)
    return np.column_stack([x, y, np.cross(x, y)])


def _onto(place: Floats, here: Floats) -> Floats:
    return (here[:3, :3] @ place) + here[:3, 3]


def _eased(x: float) -> float:
    """From 0 to 1, and still at both ends, as what has weight moves."""
    t = min(max(x, 0.0), 1.0)
    return t * t * t * (10.0 + t * (6.0 * t - 15.0))


def _hand_of(obj: bpy.types.Object, rig: bpy.types.Object) -> str | None:
    """The bone of a skeleton that holds a thing."""
    told = obj.get(HELD)
    if not isinstance(told, str):
        return None
    whose, bone = json.loads(told)
    return bone if whose == rig.name else None


def worn_by(rig: bpy.types.Object) -> list[bpy.types.Object]:
    """What belongs to the figure of a skeleton: its body, what it wears and what it holds, as far as that shows."""
    out: list[bpy.types.Object] = []
    for obj in visible():
        if obj.type != 'MESH':
            continue
        above: bpy.types.Object | None = obj
        while above is not None and above != rig and above.find_armature() != rig:
            above = above.parent
        if above is not None or _hand_of(obj, rig) is not None:
            out.append(obj)
    return out


@final
class Figure:
    """A rig, what it wears and holds, and how it moves; made before anything of the scene is kept for a film. ``looks``: [second, degrees to its left,
    degrees up] of its head, as many as one likes. ``blinks``: the seconds when it blinks."""

    def __init__(self, rig: bpy.types.Object, objects: Sequence[bpy.types.Object], wind: Wind, *, looks: Sequence[Sequence[float]] = (), blinks: Sequence[float] = (),
                 much: float = 1.0) -> None:
        self.rig, self.wind, self.much = rig, wind, much
        self.blinks = [float(moment) for moment in blinks]
        self.looks = [tuple(float(value) for value in look) for look in looks]
        pose = cast(Any, rig.pose).bones
        matrix = np.array(rig.matrix_world, dtype=np.float64)
        self.names: list[str] = [bone.name for bone in pose] + ["STILL"]
        self.index = {name: k for k, name in enumerate(self.names)}
        self.above = [self.index[bone.parent.name] if bone.parent else -1 for bone in pose] + [-1]
        heads = np.array([list(bone.head) for bone in pose], dtype=np.float64) @ matrix[:3, :3].T + matrix[:3, 3]
        tails = np.array([list(bone.tail) for bone in pose], dtype=np.float64) @ matrix[:3, :3].T + matrix[:3, 3]
        self.middle = heads.mean(axis=0).round(1)
        self.heads, self.tails = np.vstack([heads, self.middle]) - self.middle, np.vstack([tails, self.middle]) - self.middle
        level = self._at("thigh_l") - self._at("thigh_r")
        level[2] = 0.0
        self.left = level / np.linalg.norm(level)
        self.ahead = np.cross(self.left, (0.0, 0.0, 1.0))
        if self.ahead @ (self._at("ball_l") - self._at("foot_l")) < 0.0:
            self.ahead = -self.ahead
        self.staff: dict[int, tuple[int, Floats]] = {}  # what a hand holds: a bone of its own, which hand, and its foot
        self.worn: dict[int, _Worn] = {}
        self._begun: dict[str, tuple[float, Any]] = {}
        self.shut: dict[int, Floats32] = {}
        self._lids(objects)
        self._wear(objects)

    def _at(self, name: str) -> Floats:
        return self.heads[self.index[name]].copy()

    # -- What it wears ---------------------------------------------------------------------------

    def _wear(self, objects: Sequence[bpy.types.Object]) -> None:
        depsgraph = bpy.context.evaluated_depsgraph_get()
        rests: dict[int, Floats32] = {}
        holds: dict[str, list[int]] = {}
        nets: dict[str, list[tuple[_Worn, npt.NDArray[np.int32]]]] = {"HAIR": [], "CLOTH": []}
        worn: list[bpy.types.Object] = []
        for obj in objects:
            if obj.type == 'MESH' and len(cast(bpy.types.Mesh, obj.data).vertices):
                worn.append(obj)
                rests[obj.session_uid] = self._places(obj, depsgraph)
                if (hand := _hand_of(obj, self.rig)) in self.index:
                    holds.setdefault(hand, []).append(obj.session_uid)
        for hand, held in holds.items():
            lowest = min((rests[uid] for uid in held), key=lambda rest: float(rest[:, 2].min()))
            self.names.append(f"HELD {hand}")
            self.index[self.names[-1]] = len(self.names) - 1
            self.above.append(-1)
            foot = lowest[int(np.argmin(lowest[:, 2]))].astype(np.float64)
            self.heads, self.tails = np.vstack([self.heads, foot]), np.vstack([self.tails, foot])
            self.staff[len(self.names) - 1] = (self.index[hand], foot)
        for obj in worn:
            told = obj.get(SWAYS)
            kind = json.loads(told)[0] if isinstance(told, str) else ""
            evaluated = obj.evaluated_get(depsgraph)
            mesh = cast(bpy.types.Mesh, evaluated.to_mesh())
            try:
                self.worn[obj.session_uid] = bound = self._bound(obj, mesh, rests[obj.session_uid])
                if kind in nets:
                    edges = np.empty(2 * len(mesh.edges), dtype=np.int32)
                    mesh.edges.foreach_get("vertices", edges)
                    nets[kind].append((bound, edges.reshape(-1, 2)))
            finally:
                evaluated.to_mesh_clear()
        for obj in worn:
            self._hung_on(obj)
        self.nets: list[tuple[Net, Floats32, str]] = []
        for kind, own in nets.items():
            if own:
                self._net(kind, own)

    def _places(self, obj: bpy.types.Object, depsgraph: bpy.types.Depsgraph) -> Floats32:
        """The vertices of an object as it is seen, in the world, less the middle of the figure."""
        evaluated = obj.evaluated_get(depsgraph)
        mesh = cast(bpy.types.Mesh, evaluated.to_mesh())
        points = np.empty(3 * len(mesh.vertices), dtype=np.float32)
        mesh.vertices.foreach_get("co", points)
        evaluated.to_mesh_clear()
        matrix = np.array(obj.matrix_world, dtype=np.float64)
        return (points.reshape(-1, 3).astype(np.float64) @ matrix[:3, :3].T + matrix[:3, 3] - self.middle).astype(np.float32)

    def _lids(self, objects: Sequence[bpy.types.Object]) -> None:
        """What a blink moves, by the shape keys for it (``SHUT``) of any mesh it wears; they are as they were after that."""
        keys: list[tuple[Any, float]] = []
        those: list[bpy.types.Object] = []
        for obj in objects:
            blocks = getattr(getattr(obj.data, "shape_keys", None), "key_blocks", None)
            if own := [blocks[name] for name in SHUT if blocks is not None and name in blocks]:
                keys += [(key, float(key.value)) for key in own]
                those.append(obj)
        if not keys:
            return
        found: list[list[Floats32]] = []
        try:
            for much in (0.0, 1.0):
                for key, _value in keys:
                    key.value = much
                bpy.context.view_layer.update()
                found.append([self._places(obj, bpy.context.evaluated_depsgraph_get()) for obj in those])
        finally:
            for key, value in keys:
                key.value = value
            bpy.context.view_layer.update()
        self.shut = {obj.session_uid: shut - open_ for obj, open_, shut in zip(those, *found, strict=True) if len(shut) == len(open_)}

    def _shut(self, moment: float) -> float:
        """How far its eyes are shut, 0 to 1: down quickly, up more slowly."""
        return max((min(_eased((moment - start) / 0.09), 1.0 - _eased((moment - start - 0.12) / 0.17)) for start in self.blinks), default=0.0)

    def _bound(self, obj: bpy.types.Object, mesh: bpy.types.Mesh, rest: Floats32) -> _Worn:
        """Which bones carry each vertex: those of its weights, or the one the whole thing hangs on."""
        many = len(rest)
        bones, shares = np.zeros((many, _BONES), dtype=np.int32), np.zeros((many, _BONES), dtype=np.float32)
        shares[:, 0] = 1.0
        bones[:, 0] = self.index["STILL"]
        if (held := _hand_of(obj, self.rig)) in self.index:
            bones[:, 0] = self.index[f"HELD {held}"]
        elif obj.parent == self.rig and obj.parent_type == 'BONE':
            bones[:, 0] = self.index[obj.parent_bone]
        elif any(modifier.type == 'ARMATURE' and cast(Any, modifier).object == self.rig for modifier in obj.modifiers):
            columns = {group.index: self.index[group.name] for group in obj.vertex_groups if group.name in self.index}
            verts, groups, weights = _weights.sparse(mesh)
            known = np.full(max([*columns, int(groups.max()) if len(groups) else 0]) + 1, -1, dtype=np.int64)
            for group, k in columns.items():
                known[group] = k
            good = (known[groups] >= 0) & (weights > 0.0) if len(groups) else np.zeros(0, dtype=np.bool_)
            verts, on, weights = verts[good], known[groups[good]], weights[good]
            order = np.lexsort((-weights, verts))
            verts, on, weights = verts[order], on[order], weights[order]
            first = np.searchsorted(verts, verts)
            place = np.arange(len(verts)) - first
            kept = place < _BONES
            bones[:], shares[:] = 0, 0.0
            bones[verts[kept], place[kept]], shares[verts[kept], place[kept]] = on[kept], weights[kept]
            total = shares.sum(axis=1)
            bare = total <= 1e-6
            shares /= np.maximum(total, 1e-6)[:, None]
            bones[bare, 0], shares[bare, 0] = self.index["STILL"], 1.0
        return _Worn(rest, bones, shares)

    def _hung_on(self, obj: bpy.types.Object) -> None:
        """What no bone carries goes with what it is hung on, as a pin does with the hair: as a whole, as the vertex there that is nearest to its middle."""
        own = self.worn[obj.session_uid]
        above = obj.parent
        if (own.bones[:, 0] != self.index["STILL"]).any():
            return
        while above is not None and above != self.rig:
            if (other := self.worn.get(above.session_uid)) is not None and (other.bones[:, 0] != self.index["STILL"]).any():
                near = int(np.linalg.norm(other.rest - own.rest.mean(axis=0), axis=1).argmin())
                own.bones[:], own.shares[:] = other.bones[near], other.shares[near]
                own.on = other, near
                return
            above = above.parent

    def _net(self, kind: str, own: list[tuple[_Worn, npt.NDArray[np.int32]]]) -> None:
        places, edges, held = [], [], []
        skull = 0.5 * (self._at("head") + self.tails[self.index["head"]])
        for worn, pairs in own:
            rest = worn.rest.astype(np.float64)
            places.append(rest)
            edges.append(pairs)
            if kind == "HAIR":  # it grows on the skull, down to the ears; past them it hangs
                held.append((rest[:, 2] > skull[2]) & (np.linalg.norm(rest - skull, axis=1) < 0.24))
            else:
                held.append(rest[:, 2] > rest[:, 2].max() - max(_ROOTS[kind] * float(np.ptp(rest[:, 2])), 0.012))
        net = knots(places, edges, held, _CELL[kind])
        # What each knot is stiffly carried by is what its vertices are, on the whole.
        weights = np.zeros((len(net.places), len(self.names)))
        for worn, _pairs in own:
            worn.net = net
            worn.knots, worn.parts = carried(net, worn.rest)
            for k in range(_BONES):
                np.add.at(weights, (worn.knots[:, 0], worn.bones[:, k]), worn.shares[:, k])
        bare = weights.sum(axis=1) <= 0.0
        if bare.any():
            near = np.linalg.norm(net.places[bare][:, None] - net.places[~bare][None], axis=2).argmin(axis=1)
            weights[bare] = weights[~bare][near]
        weights /= weights.sum(axis=1, keepdims=True)
        self.nets.append((net, weights.astype(np.float32), kind))

    # -- How it moves ----------------------------------------------------------------------------

    def bones(self, moment: float) -> Floats:
        """How each bone is moved from where it is at rest, about the figure's middle: bones x 4 x 4."""
        if (found := self._begun.get("bones")) is not None and found[0] == moment:
            return found[1]
        turns, side = self._idle(moment)
        out = np.tile(np.eye(4), (len(self.names), 1, 1))
        lower = 0.0
        for _ in range(3):  # no leg is longer than it is
            move = side + np.array((0.0, 0.0, lower))
            for k, name in enumerate(self.names):
                here = out[self.above[k]] if self.above[k] >= 0 else np.eye(4)
                out[k] = here @ _about(self.heads[k], turns[name], move if name == "pelvis" else 0.0) if name in turns or name == "pelvis" else here
            over = max(self._over(out, leg) for leg in ("l", "r"))
            if over <= 0.0:
                break
            lower -= over + 1e-4
        for leg in ("l", "r"):
            self._bent(out, f"thigh_{leg}", f"calf_{leg}", f"foot_{leg}", np.eye(4))
        for k, (hand, foot) in self.staff.items():
            # A staff leans about its foot, the way the shoulder goes that its hand hangs on.
            letter = self.names[hand][-1]
            shoulder = self.index[f"upperarm_{letter}"]
            went = _onto(self.heads[shoulder], out[shoulder]) - self.heads[shoulder]
            up = self.heads[hand] - foot
            lean = np.cross(up, 0.55 * went)
            angle = float(np.linalg.norm(lean)) / max(float(up @ up), 1e-9)
            out[k] = _about(foot, _turn(lean / max(float(np.linalg.norm(lean)), 1e-12), math.degrees(angle)))
            self._bent(out, f"upperarm_{letter}", f"lowerarm_{letter}", f"hand_{letter}", out[k])
        self._begun["bones"] = (moment, out)
        return out

    def _idle(self, moment: float) -> tuple[dict[str, Floats], Floats]:
        """The turns of its bones at a moment, and how far its hips have gone."""
        t, much = moment, self.much
        # In faster than out, and a short rest between.
        phase = (t / 4.1) % 1.0
        breath = _eased(phase / 0.42) - _eased((phase - 0.46) / 0.46)
        weight = 0.72 * math.sin(2.0 * math.pi * t / 8.3) + 0.28 * math.sin(2.0 * math.pi * t / 5.1 + 1.1)
        drift = math.sin(2.0 * math.pi * t / 6.7 + 0.6)
        up = np.array((0.0, 0.0, 1.0))
        yaw = pitch = 0.0
        if self.looks:
            yaw, pitch = self.looks[0][1], self.looks[0][2]
            for (was, y0, p0), (now, y1, p1) in zip(self.looks[:-1], self.looks[1:], strict=True):
                share = _eased((t - was) / max(now - was, 1e-6))
                yaw, pitch = (y0 + share * (y1 - y0), p0 + share * (p1 - p0)) if t >= was else (yaw, pitch)
        yaw += much * (1.1 * math.sin(2.0 * math.pi * t / 6.1 + 2.0) + 0.5 * math.sin(2.0 * math.pi * t / 3.3))
        pitch += much * (0.7 * math.sin(2.0 * math.pi * t / 4.7) - 0.5 * breath)
        turns: dict[str, Floats] = {}
        roll = 1.1 * much * weight
        turns["pelvis"] = _turn(self.ahead, roll) @ _turn(up, 0.9 * much * drift)
        for name, share in (("spine_01", 0.2), ("spine_02", 0.3), ("spine_03", 0.3), ("spine_04", 0.25), ("spine_05", 0.1)):
            bend = _turn(self.ahead, -1.25 * share * roll) @ _turn(up, -0.7 * share * much * drift + 0.12 * yaw * share)
            turns[name] = bend @ _turn(self.left, -much * 1.5 * breath * share)
        turns["clavicle_l"], turns["clavicle_r"] = _turn(self.ahead, -1.7 * much * breath), _turn(self.ahead, 1.7 * much * breath)
        late = math.sin(2.0 * math.pi * (t - 0.5) / 8.3)
        for letter, sign in (("l", 1.0), ("r", -1.0)):
            swing = _turn(self.left, 1.3 * much * late + 0.5 * much * drift)
            turns[f"upperarm_{letter}"] = swing @ _turn(self.ahead, sign * 0.8 * much * breath)
            turns[f"lowerarm_{letter}"] = _turn(self.left, -1.6 * much * math.sin(2.0 * math.pi * (t - 0.9) / 8.3))
            turns[f"hand_{letter}"] = _turn(self.left, 2.2 * much * math.sin(2.0 * math.pi * (t - 1.3) / 8.3) + 0.8 * much * drift)
        for name, share in (("neck_01", 0.22), ("neck_02", 0.26), ("head", 0.52)):
            turns[name] = _turn(up, 0.88 * share * yaw) @ _turn(self.left, -share * pitch) @ _turn(self.ahead, 0.35 * share * roll)
        side = much * (0.011 * weight * self.left + 0.004 * drift * self.ahead + np.array((0.0, 0.0, 0.0015 * breath - 0.003 * abs(weight))))
        return turns, side

    def _over(self, out: Floats, leg: str) -> float:
        hip, knee, foot = (self.index[f"{name}_{leg}"] for name in ("thigh", "calf", "foot"))
        long = float(np.linalg.norm(self.heads[knee] - self.heads[hip]) + np.linalg.norm(self.heads[foot] - self.heads[knee]))
        return float(np.linalg.norm(_onto(self.heads[hip], out[self.above[hip]]) - self.heads[foot])) - 0.9998 * long

    def _bent(self, out: Floats, upper: str, lower: str, end: str, held: Floats) -> None:
        """Bend a limb so that its end is where ``held`` has it, and all that hangs on it goes along."""
        a, b, c = self.index[upper], self.index[lower], self.index[end]
        first, joint, last = self.heads[a], self.heads[b], self.heads[c]
        before = out[self.above[a]]
        start, stop = _onto(first, before), _onto(last, held)
        one, two = float(np.linalg.norm(joint - first)), float(np.linalg.norm(last - joint))
        straight = last - first
        aside = joint - first - ((joint - first) @ straight) / float(straight @ straight) * straight
        bent = before[:3, :3] @ aside
        way = stop - start
        far = min(float(np.linalg.norm(way)), 0.99995 * (one + two))
        frame = _frame(way, bent)
        along = (one * one - two * two + far * far) / (2.0 * far)
        middle = start + along * frame[:, 0] + math.sqrt(max(one * one - along * along, 0.0)) * frame[:, 1]

        def laid(p: Floats, q: Floats, p0: Floats, q0: Floats) -> Floats:
            turn = _frame(q - p, bent) @ _frame(q0 - p0, aside).T
            made = np.eye(4)
            made[:3, :3], made[:3, 3] = turn, p - turn @ p0
            return made

        moved = {a: laid(start, middle, first, joint), b: laid(middle, stop, joint, last), c: held}
        for k in range(len(self.names)):
            at = k
            while at >= 0 and at not in moved:
                at = self.above[at]
            if at >= 0:
                out[k] = moved[at]

    def _skinned(self, rest: Floats32, bones: npt.NDArray[np.int32], shares: Floats32, moment: float) -> Floats32:
        moves = self.bones(moment)[:, :3].astype(np.float32).reshape(-1, 12)
        blend = shares[:, :1] * moves[bones[:, 0]]
        for k in range(1, _BONES):
            if (some := np.flatnonzero(shares[:, k] > 0.0)).size:
                blend[some] += shares[some, k, None] * moves[bones[some, k]]
        blend = blend.reshape(-1, 3, 4)
        return np.einsum("nij,nj->ni", blend[:, :, :3], rest) + blend[:, :, 3]

    # -- Its film --------------------------------------------------------------------------------

    def bodies(self, moment: float, *, arms: bool = True) -> list[tuple[Floats32, npt.NDArray[np.int32]]]:
        """What hair and cloth do not go into: round bodies about as thick as it is. ``arms``: these too; hair that lies over one would bunch up on it."""
        if "thick" not in self._begun:
            self._begun["thick"] = (0.0, self._thick())
        moves = self.bones(moment)
        out: list[tuple[Floats32, npt.NDArray[np.int32]]] = []
        for (a, first, b, last), (one, two) in self._begun["thick"][1]:
            if not arms and "arm" in self.names[a]:
                continue
            start, stop = _onto(first, moves[a]), _onto(last, moves[b])
            out.append(capsule(start, stop, one, two))
        return out

    def _thick(self) -> list[tuple[tuple[int, Floats, int, Floats], tuple[float, float]]]:
        rests = [worn for worn in self.worn.values() if worn.net is None]
        places, bones = np.concatenate([worn.rest for worn in rests]).astype(np.float64), np.concatenate([worn.bones[:, 0] for worn in rests])
        roots = np.array([self._limb(k) for k in range(len(self.names))])

        def round_(a: str, b: str, last: Floats, share: float = 0.4) -> tuple[tuple[int, Floats, int, Floats], tuple[float, float]]:
            k = self.index[a]
            first = self.heads[k]
            own = places[roots[bones] == k]
            way = last - first
            along = np.clip((own - first) @ way / max(float(way @ way), 1e-9), 0.0, 1.0)
            away = np.linalg.norm(own - first - along[:, None] * way, axis=1)
            ends = [float(np.quantile(some, share)) if len(some := away[(along > low) & (along < low + 0.4)]) > 8 else 0.03 for low in (0.05, 0.55)]
            return (k, first, self.index[b], last), (ends[0], ends[1])

        out = [round_(f"{one}_{leg}", f"{one}_{leg}", self.heads[self.index[f"{two}_{leg}"]])
               for leg in ("l", "r") for one, two in (("thigh", "calf"), ("calf", "foot"), ("upperarm", "lowerarm"), ("lowerarm", "hand"))]
        head = self.index["head"]
        out.append(((head, self.heads[head], head, self.tails[head]), (0.055, 0.085)))
        out.append(((self.index["pelvis"], self.heads[self.index["pelvis"]], self.index["spine_04"], self.heads[self.index["spine_04"]]), (0.085, 0.075)))
        return out

    def _limb(self, k: int) -> int:
        """The bone of a limb that a small one, as one for its twist, belongs to."""
        while self.above[k] >= 0 and ("twist" in self.names[k] or "metacarpal" in self.names[k]):
            k = self.above[k]
        return k

    def play(self, frames: int, fps: float = 24.0) -> list[dict[str, float]]:
        """Work out how its hair and cloth hang through a film."""
        toward = np.array((*self.wind.toward, 0.0))
        out: list[dict[str, float]] = []
        for net, weights, kind in self.nets:
            rest = np.column_stack([net.places, np.ones(len(net.places))])

            def held(moment: float, weights: Floats32 = weights, rest: Floats = rest) -> Floats:
                blend = np.einsum("kb,bij->kij", weights, self.bones(moment)[:, :3])
                return np.einsum("kij,kj->ki", blend, rest)

            def blows(places: Floats, moment: float, kind: str = kind) -> Floats:
                there = places + self.middle
                strong = gust(self.wind, there[:, 0], there[:, 1], moment)[:, None]
                eddies = flutter(places, toward, moment, seed=6300 if kind == "HAIR" else 6320)
                return self.wind.much * (2.6 * (strong - 0.42) * toward + (0.6 + 1.6 * strong) * eddies * (1.0, 1.0, 0.7))

            def bodies(moment: float, arms: bool = kind != "HAIR") -> list[tuple[Floats32, npt.NDArray[np.int32]]]:
                return self.bodies(moment, arms=arms)

            out.append(hung(net, frames, fps, held=held, blows=blows, bodies=bodies, slack=2.7 if kind == "HAIR" else 3.1, whole=_FAR))
        return out

    def moved(self, part: Part) -> Moved | None:
        """Where a part of it is at the moment that is drawn."""
        worn = self.worn.get(part.owner.session_uid)
        if worn is None:
            return None
        return Moved(positions=lambda: self._placed(worn, part, seconds()), corners=lambda points, table: _leant(worn, points, table))

    def _placed(self, worn: _Worn, part: Part, moment: float) -> Floats32:
        rest = worn.rest
        if (lids := self.shut.get(part.owner.session_uid)) is not None and (shut := self._shut(moment)) > 0.0:
            rest = (rest + np.float32(shut) * lids).astype(np.float32, copy=False)
        places = self._skinned(rest, worn.bones, worn.shares, moment)
        if worn.net is not None and worn.knots is not None and worn.parts is not None:
            away = worn.net.away(moment)
            for k in range(worn.knots.shape[1]):
                places += worn.parts[:, [k]] * away[worn.knots[:, k]]
        if worn.on is not None and (there := worn.on[0]).net is not None and there.knots is not None and there.parts is not None:
            places += there.parts[worn.on[1]] @ there.net.away(moment)[there.knots[worn.on[1]]]
        back = np.linalg.inv(part.matrix)
        return (places @ back[:3, :3].astype(np.float32).T + (back[:3, :3] @ self.middle + back[:3, 3]).astype(np.float32)).astype(np.float32)


def _stands(points: Floats32, verts: npt.NDArray[Any]) -> Floats32:
    """Which way each vertex of a mesh faces."""
    a, b, c = points[verts[:, 0]], points[verts[:, 1]], points[verts[:, 2]]
    flat = np.cross(b - a, c - a)
    out = np.empty((len(points), 3), dtype=np.float32)
    corners = verts.T.reshape(-1)
    for axis in range(3):
        out[:, axis] = np.bincount(corners, weights=np.tile(flat[:, axis], 3), minlength=len(points))
    return (out / np.maximum(np.linalg.norm(out, axis=1), 1e-20)[:, None]).astype(np.float32, copy=False)


def _leant(worn: _Worn, points: Floats32, table: Any) -> Floats32:
    """The normals of a mesh's corners after it moved: turned by as much as the surface there is."""
    if worn.normals is None:
        worn.normals = _stands(table.positions, table.verts)
    change = _stands(points, table.verts) - worn.normals
    out = table.corners + change[table.verts]
    return (out / np.maximum(np.linalg.norm(out, axis=2, keepdims=True), 1e-9)).astype(np.float32)

