# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Combat moves: a move's frame timing (startup, active, recovery), its hits, cancel windows and
events, kept on its action as pose markers and as JSON the engine export writes beside the
animation; attacks (two slashes, a thrust, a punch, a kick and a spin) keyed with ``block``; root
motion moved onto the root bone or taken out; held timing, each pose kept two frames or more
("on twos"); smears (a shape key stretching a mesh back along its motion on the active frames) and
weapon trails (a ribbon the blade sweeps); and combos, moves chained through their cancel windows,
written for the engine (an Unreal montage with a section per move).
"""

from __future__ import annotations

__all__ = (
    "ATTACKS",
    "MARKERS",
    "Move",
    "attack",
    "combo",
    "export_combo",
    "export_trail",
    "mark",
    "move_of",
    "on_twos",
    "root_motion",
    "smear",
    "weapon_trail",
)

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from itertools import pairwise
from pathlib import Path
from typing import Any, cast

import bpy
import numpy as np
from mathutils import Quaternion, Vector

from .._numbers import number, shown, whole
from .._result import returns
from ..export import EXPORT_SETTINGS, TARGETS, to_engine
from ..mocap import _pose, character
from ._body import Playing, Rig, check_name, check_number, scene_fps
from .block import block
from .templates import (  # the templates' own posing, shared with the attacks
    _Feet,  # pyright: ignore[reportPrivateUsage]
    _Place,  # pyright: ignore[reportPrivateUsage]
    _Plan,  # pyright: ignore[reportPrivateUsage]
    _plant,  # pyright: ignore[reportPrivateUsage]
    _pose_of,  # pyright: ignore[reportPrivateUsage]
    _Shape,  # pyright: ignore[reportPrivateUsage]
    _standing_sides,  # pyright: ignore[reportPrivateUsage]
)

#: The attacks ``attack`` makes.
ATTACKS: tuple[str, ...] = ("SLASH_H", "SLASH_V", "THRUST", "PUNCH", "KICK", "SPIN")
#: The pose markers ``mark`` writes, besides ``ev:<name>`` for each event.
MARKERS: tuple[str, ...] = ("startup", "active", "hit", "recovery", "end")

_EVENT = "ev:"
_MOVE = "agent_move"
_ROOT_MOTION = "agent_root_motion"
_MODES = ("EXTRACT", "IN_PLACE")
_LEAST = {"startup": 2, "active": 1, "recovery": 2}  # an attack's phases, in the scene's frames
_OVERSHOOT = 0.15  # the strike goes on past its pose by this share of the swing
_EPS = 1e-4  # frames: keys closer than this are on the same frame

# Keyframe.interpolation and handle types as foreach_get gives them (DNA's enums).
_CONSTANT, _LINEAR, _BEZIER = 0, 1, 2
_FREE = 0


# ---------------------------------------------------------------------------------------------
# Moves


def _move_name(value: object, arg: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{arg} must be a string, not {shown(value)}")
    if not value.strip():
        raise ValueError(f"{arg} must not be empty")
    return value


def _items(value: object, arg: str) -> list[object]:
    """A list or tuple (not a string), as MCP callers send one."""
    if isinstance(value, (str, bytes, Mapping)) or not isinstance(value, Sequence):
        raise TypeError(f"{arg} must be a list, not {shown(value)}")
    return list(value)


def _data(value: object, arg: str) -> dict[str, Any]:
    """An event's data: a JSON object (finite numbers, string keys), copied."""
    if not isinstance(value, Mapping):
        raise TypeError(f"{arg} must be a dict, not {shown(value)}")
    if not all(isinstance(key, str) for key in cast(Mapping[object, object], value)):
        raise ValueError(f"{arg}'s keys must be strings")
    try:
        text = json.dumps(value, allow_nan=False)
    except (TypeError, ValueError) as ex:
        raise ValueError(f"{arg} must hold JSON values (finite numbers, strings, lists, dicts): {ex}") from ex
    return cast(dict[str, Any], json.loads(text))


@dataclass(frozen=True)
class Move:
    """
    A move's timing, in frames from its first: ``startup`` frames before it can hit, ``active``
    frames it can, ``recovery`` frames after (its ``length`` the three together).

    * ``cancel_windows``: ``(first, last, into)``, frames from ``first`` to ``last`` in which the
      move can be cancelled into the moves named ``into``.
    * ``hit_frames``: frames in the active window where it lands (for hit sparks, hit-stop).
    * ``events``: ``(frame, name, data)``, anything else to happen on a frame (a sound, an
      effect), ``data`` a JSON object for the game.

    Frames run from 0 (the first startup frame) to ``length`` (the move over). Lists are taken
    for tuples (as JSON gives them); ``to_json`` and ``from_json`` convert.

    :raises TypeError: For a field of the wrong type (naming it).
    :raises ValueError: For an empty name, a startup or recovery under 0 or active under 1, a
        hit outside the active window, a window or event outside the move or a window running
        backwards, an empty name in ``into`` or an event's, or event data that is not JSON.
    """

    name: str
    startup: int
    active: int
    recovery: int
    cancel_windows: tuple[tuple[int, int, tuple[str, ...]], ...] = ()
    hit_frames: tuple[int, ...] = ()
    events: tuple[tuple[int, str, Mapping[str, Any]], ...] = ()

    def __post_init__(self) -> None:
        set_ = object.__setattr__  # a frozen dataclass's fields, normalised once
        set_(self, "name", _move_name(self.name, "name"))
        set_(self, "startup", whole(self.startup, "startup", low=0))
        set_(self, "active", whole(self.active, "active", low=1))
        set_(self, "recovery", whole(self.recovery, "recovery", low=0))
        length = self.length
        windows: list[tuple[int, int, tuple[str, ...]]] = []
        for k, item in enumerate(_items(self.cancel_windows, "cancel_windows")):
            where = f"cancel_windows[{k}]"
            parts = _items(item, where)
            if len(parts) != 3:
                raise ValueError(f"{where} must be (first, last, into), not {shown(item)}")
            first = whole(parts[0], f"{where}.first", low=0, high=length)
            last = whole(parts[1], f"{where}.last", low=0, high=length)
            if last < first:
                raise ValueError(f"{where} runs backwards: {first} to {last}")
            if isinstance(parts[2], str):
                raise TypeError(f"{where}.into must be a list of move names, not the string {parts[2]!r}")
            into = tuple(_move_name(n, f"{where}.into[{j}]") for j, n in enumerate(_items(parts[2], f"{where}.into")))
            windows.append((first, last, into))
        set_(self, "cancel_windows", tuple(windows))
        hits = [whole(h, f"hit_frames[{k}]", low=self.startup, high=self.startup + self.active - 1)
                for k, h in enumerate(_items(self.hit_frames, "hit_frames"))]
        set_(self, "hit_frames", tuple(sorted(set(hits))))
        events: list[tuple[int, str, Mapping[str, Any]]] = []
        for k, item in enumerate(_items(self.events, "events")):
            where = f"events[{k}]"
            parts = _items(item, where)
            if len(parts) != 3:
                raise ValueError(f"{where} must be (frame, name, data), not {shown(item)}")
            events.append((whole(parts[0], f"{where}.frame", low=0, high=length),
                           _move_name(parts[1], f"{where}.name"), _data(parts[2], f"{where}.data")))
        set_(self, "events", tuple(events))

    @property
    def length(self) -> int:
        """The move's frames: startup, active and recovery."""
        return self.startup + self.active + self.recovery

    @returns("name", "startup", "active", "recovery", "cancel_windows", "hit_frames", "events")
    def to_json(self) -> dict[str, Any]:
        """The move as JSON values (``from_json`` reads them back)."""
        return {
            "name": self.name, "startup": self.startup, "active": self.active, "recovery": self.recovery,
            "cancel_windows": [{"first": a, "last": b, "into": list(into)} for a, b, into in self.cancel_windows],
            "hit_frames": list(self.hit_frames),
            "events": [{"frame": f, "name": n, "data": dict(d)} for f, n, d in self.events],
        }

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> Move:
        """A move from ``to_json``'s values.

        :raises TypeError: For data that is not a dict, or a field of the wrong type.
        :raises ValueError: For a missing or unknown field, or a value ``Move`` refuses.
        """
        if not isinstance(cast(object, data), Mapping):
            raise TypeError(f"a move must be a dict, not {shown(data)}")
        known = {"name", "startup", "active", "recovery", "cancel_windows", "hit_frames", "events"}
        unknown = sorted(str(k) for k in data if k not in known)
        if unknown:
            raise ValueError(f"move: unknown fields {', '.join(unknown)} (known: {', '.join(sorted(known))})")
        missing = [k for k in ("name", "startup", "active", "recovery") if k not in data]
        if missing:
            raise ValueError(f"move: no {', '.join(missing)}")

        def field(name: str, keys: tuple[str, ...]) -> list[tuple[Any, ...]]:
            out: list[tuple[Any, ...]] = []
            for k, item in enumerate(_items(data.get(name, []), name)):
                if not isinstance(item, Mapping):
                    raise TypeError(f"{name}[{k}] must be a dict, not {shown(item)}")
                entry = cast(Mapping[str, Any], item)
                absent = [key for key in keys if key not in entry]
                if absent:
                    raise ValueError(f"{name}[{k}] has no {', '.join(absent)}")
                out.append(tuple(entry[key] for key in keys))
            return out

        return cls(data["name"], data["startup"], data["active"], data["recovery"],
                   cancel_windows=cast(Any, field("cancel_windows", ("first", "last", "into"))),
                   hit_frames=data.get("hit_frames", []),
                   events=cast(Any, field("events", ("frame", "name", "data"))))


def _check_move(move: object) -> Move:
    if isinstance(move, Move):
        return move
    if isinstance(move, Mapping):
        return Move.from_json(cast(Mapping[str, Any], move))
    raise TypeError(f"move must be a Move (or its to_json dict), not {shown(move)}")


def _marked(move: Move) -> list[tuple[str, int, dict[str, Any] | None]]:
    """The move's markers: its phases, hits and events (each event's with its own data, events
    of one name too)."""
    phases: list[tuple[str, int, dict[str, Any] | None]] = [
        ("startup", 0, None), ("active", move.startup, None), ("recovery", move.startup + move.active, None),
        ("end", move.length, None)]
    return [*phases, *(("hit", h, None) for h in move.hit_frames),
            *((_EVENT + n, f, dict(d)) for f, n, d in move.events)]


def _first_frame(action: bpy.types.Action) -> tuple[int, int]:
    low, high = action.frame_range
    return math.floor(low + 1e-6), math.ceil(high - 1e-6)


def mark(action: bpy.types.Action, move: Move) -> None:
    """
    Put ``move`` on ``action``: pose markers ``startup``, ``active``, ``recovery``, ``end`` (the
    move over), ``hit`` on each hit frame and ``ev:<name>`` on each event's, counted from the
    action's first frame; and the move as JSON in ``action["agent_move"]`` (with ``start``, that
    first frame), which ``move_of`` reads and ``agent.export.export_asset`` writes beside the
    animation for the engine. Markers of an earlier move are replaced; other markers are kept.

    :param move: A ``Move``, or its ``to_json`` dict.
    :raises TypeError: For a non-action or a move of the wrong type.
    :raises ValueError: For a move longer than the action (its end past the action's last frame).
    """
    source = _pose.check_action(action)
    checked = _check_move(move)
    first, last = _first_frame(source)
    if first + checked.length > last:
        raise ValueError(f"move: {checked.name!r} is {checked.length} frames, but action {source.name!r} runs "
                         f"{last - first} (frames {first} to {last})")
    markers = source.pose_markers
    for marker in [m for m in markers if m.name in MARKERS or m.name.startswith(_EVENT)]:
        markers.remove(marker)
    for name, frame, _ in _marked(checked):
        made = markers.new(name)
        made.frame = first + frame
    source[_MOVE] = json.dumps({**checked.to_json(), "start": first})


def _stored(action: bpy.types.Action) -> tuple[Move, int] | None:
    text = action.get(_MOVE)
    if text is None:
        return None
    try:
        data = cast(object, json.loads(str(text)))
        if not isinstance(data, dict):
            raise TypeError("not a JSON object")
        fields = cast(dict[str, Any], data)
        start = whole(fields.pop("start", _first_frame(action)[0]), "start", low=-(2**31))
        return Move.from_json(fields), start
    except (TypeError, ValueError) as ex:
        raise ValueError(f"action {action.name!r}: its agent_move is not a move ({ex}): mark it again "
                         "(agent.motion.combat.mark)") from ex


def move_of(action: bpy.types.Action) -> Move | None:
    """
    The move ``mark`` put on ``action``, or None.

    :raises TypeError: For a non-action.
    :raises ValueError: For an ``agent_move`` that is not a move.
    """
    found = _stored(_pose.check_action(action))
    return None if found is None else found[0]


# ---------------------------------------------------------------------------------------------
# Attacks

Arm = tuple[float, float, float]  # swing forward, out from the body, elbow bend: degrees (motion.templates)
_HOLD: tuple[Arm, Arm] = ((40.0, 20.0, 100.0), (45.0, 25.0, 80.0))  # left guards, right holds the weapon ahead
_FISTS: tuple[Arm, Arm] = ((35.0, 15.0, 130.0), (30.0, 15.0, 130.0))


@dataclass(frozen=True)
class _Attack:
    """An attack's poses, right-handed: ready, the wind-up at the end of the startup, the
    strike at the end of the active window, and (a spin) the turns between."""

    ready: _Shape
    windup: _Shape
    strike: _Shape
    through: tuple[_Shape, ...] = ()  # a spin's poses through its active window
    pivot: bool = False  # the feet turn round with the body (a spin)


def _plan(kind: str, i: float) -> _Attack:
    """``kind``'s poses, ``i`` its intensity (the body's turns and lunges; limbs keep theirs)."""
    hold = _Shape(arms=_HOLD)
    fists = _Shape(arms=_FISTS)
    if kind == "SLASH_H":  # from the right, across to the left
        return _Attack(hold,
                       _Shape(hips=(0.0, 0.0, -0.03 * i), turn=(-20.0 * i, 0.0, 0.0), spine=(-30.0 * i, 5.0 * i, 0.0),
                              head=(30.0 * i, 0.0), arms=((60.0, 30.0, 90.0), (90.0, 100.0, 30.0))),
                       _Shape(hips=(0.02 * i, 0.0, -0.05 * i), turn=(20.0 * i, 0.0, 0.0), spine=(30.0 * i, 10.0 * i, 0.0),
                              head=(-30.0 * i, 0.0), arms=((30.0, 40.0, 60.0), (90.0, -45.0, 10.0))))
    if kind == "SLASH_V":  # overhead, down in front
        return _Attack(hold,
                       _Shape(hips=(-0.01 * i, 0.0, -0.02 * i), turn=(-10.0 * i, 0.0, 0.0),
                              spine=(-5.0 * i, -12.0 * i, 0.0), head=(10.0 * i, 8.0 * i),
                              arms=((100.0, 20.0, 90.0), (170.0, 15.0, 50.0))),
                       _Shape(hips=(0.03 * i, 0.0, -0.07 * i), turn=(5.0 * i, 0.0, 0.0), spine=(5.0 * i, 25.0 * i, 0.0),
                              head=(-5.0 * i, -15.0 * i), arms=((30.0, 20.0, 40.0), (35.0, 5.0, 5.0))))
    if kind == "THRUST":  # drawn back at the hip, then straight ahead on a lunge
        return _Attack(hold,
                       _Shape(hips=(-0.02 * i, 0.0, -0.03 * i), turn=(-25.0 * i, 0.0, 0.0), spine=(-15.0 * i, 0.0, 0.0),
                              head=(30.0 * i, 0.0), arms=((70.0, 15.0, 60.0), (10.0, 20.0, 120.0))),
                       _Shape(hips=(0.06 * i, 0.0, -0.05 * i), turn=(15.0 * i, 0.0, 0.0), spine=(10.0 * i, 10.0 * i, 0.0),
                              head=(-20.0 * i, -5.0 * i), arms=((20.0, 30.0, 30.0), (88.0, 0.0, 0.0))))
    if kind == "PUNCH":  # the right fist from the guard
        return _Attack(fists,
                       _Shape(hips=(-0.01 * i, 0.0, -0.03 * i), turn=(-20.0 * i, 0.0, 0.0), spine=(-10.0 * i, 0.0, 0.0),
                              head=(25.0 * i, 0.0), arms=((35.0, 15.0, 130.0), (15.0, 25.0, 140.0))),
                       _Shape(hips=(0.03 * i, 0.0, -0.04 * i), turn=(20.0 * i, 0.0, 0.0), spine=(20.0 * i, 5.0 * i, 0.0),
                              head=(-30.0 * i, 0.0), arms=((25.0, 20.0, 140.0), (85.0, 0.0, 5.0))))
    if kind == "KICK":  # the right knee chambered, the leg snapped out ahead
        return _Attack(fists,
                       _Shape(hips=(-0.01 * i, 0.0, -0.02 * i), spine=(0.0, -5.0 * i, 0.0), arms=_FISTS,
                              kick=("r", 80.0, 110.0)),
                       _Shape(spine=(0.0, -15.0 * i, 0.0), head=(0.0, 10.0 * i),
                              arms=((50.0, 30.0, 100.0), (-10.0, 30.0, 60.0)), kick=("r", 85.0, 5.0)))
    # SPIN: coiled to the right, a whole turn to the left with the blade out, ready again facing ahead.
    out: tuple[Arm, Arm] = ((40.0, 60.0, 70.0), (90.0, 85.0, 10.0))

    def turned(total: float) -> _Shape:
        return _Shape(hips=(0.0, 0.0, -0.04 * i), turn=(total - 20.0, 0.0, 0.0), spine=(20.0, 5.0 * i, 0.0),
                      head=(-20.0, 0.0), arms=out)

    return _Attack(hold,
                   _Shape(hips=(0.0, 0.0, -0.04 * i), turn=(-30.0, 0.0, 0.0), spine=(-30.0, 5.0 * i, 0.0),
                          head=(30.0, 0.0), arms=((60.0, 40.0, 80.0), (90.0, 90.0, 20.0))),
                   turned(300.0), through=(turned(60.0), turned(180.0)), pivot=True)


def _mirror(shape: _Shape) -> _Shape:
    """``shape`` left for right."""
    forward, left, up = shape.hips
    return replace(shape, hips=(forward, -left, up), turn=(-shape.turn[0], shape.turn[1], -shape.turn[2]),
                   spine=(-shape.spine[0], shape.spine[1], -shape.spine[2]), head=(-shape.head[0], shape.head[1]),
                   arms=(shape.arms[1], shape.arms[0]),
                   kick=None if shape.kick is None else ("l" if shape.kick[0] == "r" else "r", *shape.kick[1:]))


def _side(rig: Rig, kind: str, weapon_bone: object) -> str:
    """The striking side: where ``weapon_bone`` hangs (from a hand, or a foot for a kick); the right without one."""
    limb = "foot" if kind == "KICK" else "hand"
    if weapon_bone is None:
        side = "r"
    else:
        if not isinstance(weapon_bone, str):
            raise TypeError(f"weapon_bone must be a bone name, not {shown(weapon_bone)}")
        bones = _pose.bones(rig.obj)
        if weapon_bone not in bones:
            raise ValueError(f"weapon_bone: {rig.obj.name!r} has no bone {weapon_bone!r}")
        chain = {weapon_bone, *(b.name for b in bones[weapon_bone].parent_recursive)}
        ends = {s: rig.legs[s].foot if kind == "KICK" else rig.arms[s].hand for s in ("l", "r")
                if kind == "KICK" or s in rig.arms}
        held = [s for s, end in ends.items() if end in chain]
        if not held:
            raise ValueError(f"weapon_bone: {weapon_bone!r} hangs from neither {limb} ({', '.join(sorted(ends.values()))})")
        side = held[0]
    if kind != "KICK" and side not in rig.arms:
        raise ValueError(f"{rig.obj.name!r} has no {'right' if side == 'r' else 'left'} arm to strike with")
    return side


def _same_frame(frame: int) -> int:
    """The attacks' frames are the scene's: the plan's frames map to themselves."""
    return frame


def _scaled(values: Mapping[str, object], fps: object) -> dict[str, int]:
    """The phases' frames, checked, in the scene's frames (counted at ``fps``, default the scene's)."""
    rate = scene_fps()
    given = None if fps is None else number(fps, "fps", low=0.0, above=True)
    out: dict[str, int] = {}
    for arg, value in values.items():
        least = _LEAST.get(arg, 0)
        count = whole(value, arg, low=least)
        scaled = count if given is None else round(count * rate / given)
        if scaled < least:
            raise ValueError(f"{arg}: {count} frames at {given:g} fps are {scaled} at the scene's {rate:g}: at least "
                             f"{least} are needed")
        out[arg] = scaled
    return out


def attack(armature: bpy.types.Object, kind: str, *, weapon_bone: str | None = None, startup: int = 8,
           active: int = 4, recovery: int = 14, hitstop: int = 0, intensity: float = 1.0, fps: float | None = None,
           name: str | None = None) -> bpy.types.Action:
    """
    An attack for a humanoid rig (``mocap.character.characterize`` finds its parts), keyed with
    ``block`` from frame 0 into a new action the armature then plays, and marked with its move
    (``mark``): startup, active and recovery frames, the hit on the first active frame.

    The body winds up through the startup (the anticipation, reached two thirds of the way), swings
    through the active window to the strike at its end, goes on past it (overshoot) and settles
    back to ready through the recovery, the frame after which (``startup + active + recovery``) is
    the move's end and the action's last frame. The feet stay planted (a kick's standing foot; a
    spin's feet turn round with it).

    * SLASH_H: the weapon from the right, across to the left at shoulder height.
    * SLASH_V: overhead, down in front.
    * THRUST: drawn back at the hip, straight ahead on a lunge.
    * PUNCH: the striking fist from the guard.
    * KICK: the knee chambered, the leg snapped out ahead at hip height.
    * SPIN: coiled, a whole turn with the weapon out (2 active frames or more).

    :param weapon_bone: A bone held in a hand (a kick's: on a foot): the attack strikes with that
        side (default the right).
    :param startup: Frames before the first that can hit (2 or more).
    :param active: Frames that can hit (1 or more).
    :param recovery: Frames after them, back to ready (2 or more).
    :param hitstop: Frames the first active pose is held for (hit-stop), added to the active window.
    :param intensity: How far the body turns, leans and lunges (1 as described; over 0, up to 3).
    :param fps: The frame rate the frame counts are at, rescaled to the scene's (default the scene's).
    :param name: The action's name (default the kind's, e.g. ``Slash_H``).
    :return: The new action.
    :raises TypeError: For a non-armature or an argument of the wrong type.
    :raises ValueError: For an unknown kind, too few frames (after rescaling), a weapon bone not
        held in a hand (on a foot), an intensity not over 0 (up to 3), or a rig ``characterize``
        cannot read (naming the missing slot). Nothing is left behind then.
    """
    obj = _pose.armature(armature, "armature")
    if kind not in ATTACKS:
        raise ValueError(f"kind must be one of {', '.join(ATTACKS)}, not {kind!r}")
    frames = _scaled({"startup": startup, "active": active, "recovery": recovery, "hitstop": hitstop}, fps)
    s, a, r, held = frames["startup"], frames["active"], frames["recovery"], frames["hitstop"]
    if kind == "SPIN" and a < 2:
        raise ValueError(f"active: a SPIN turns through 2 active frames or more, not {a}")
    strength = check_number(intensity, "intensity", high=3.0)
    label = check_name(name, kind.title())
    rig = Rig(obj)
    side = _side(rig, kind, weapon_bone)
    plan = _plan(kind, strength)
    if side == "l":
        plan = _Attack(*(_mirror(shape) for shape in (plan.ready, plan.windup, plan.strike)),
                       through=tuple(_mirror(shape) for shape in plan.through), pivot=plan.pivot)
    end = s + a + r
    windup = min(max(1, round(s * 2.0 / 3.0)), s - 1)
    settle = max(2, min(4, r - 1))
    strike: dict[str, Any] = {"overshoot": _OVERSHOOT} if r >= 3 else {}
    poses: list[tuple[int, _Shape, dict[str, Any]]] = [(0, plan.ready, {}), (windup, plan.windup, {})]
    if plan.through:
        poses += [(s, plan.through[0], {"ease": "LINEAR"}), (s + a // 2, plan.through[1], {"ease": "LINEAR"})]
    poses += [(s + a, plan.strike, strike)]
    turn = plan.strike.turn[0] + plan.strike.spine[0] - plan.ready.turn[0] - plan.ready.spine[0]
    whole_turn = 360.0 * round(turn / 360.0) if plan.pivot else 0.0
    poses.append((end, replace(plan.ready, turn=(whole_turn, 0.0, 0.0)), {}))
    steps: dict[str, list[tuple[int, int, _Place, _Place]]] = {}
    if plan.pivot:
        steps = {foot: [(max(windup, s - 1), min(end, s + a + 2), _Place(lift=0.0), _Place(turn=whole_turn, lift=0.0))]
                 for foot in ("l", "r")}
    feet = _Feet(rig, _Plan(end, False, [], steps), _same_frame)
    playing = Playing(obj)
    keys = [{"frame": at, "pose": _pose_of(rig, shape, feet, at), **extra} for at, shape, extra in poses]
    action = block(obj, keys, name=label, settle_frames=settle)
    try:
        standing = sorted(set.intersection(*(set(_standing_sides(shape)) for _, shape, _ in poses)))
        _plant(rig, action, feet, end, first=0, sides=standing)
        if held:
            _hold(action, s, held)
        mark(action, Move(action.name, s, a + held, r, hit_frames=(s,)))
    except BaseException:
        bpy.data.actions.remove(action)
        playing.restore()
        raise
    return action


# ---------------------------------------------------------------------------------------------
# Keys


def _curves(action: bpy.types.Action) -> list[bpy.types.FCurve]:
    """Every F-curve of the action, in every slot."""
    return [curve for layer in action.layers for strip in layer.strips
            for bag in cast(Any, strip).channelbags for curve in bag.fcurves]


def _arrays(curve: bpy.types.FCurve) -> dict[str, np.ndarray]:
    points = curve.keyframe_points
    n = len(points)
    out: dict[str, np.ndarray] = {}
    for name in ("co", "handle_left", "handle_right"):
        array = np.zeros(n * 2, dtype=np.float64)
        points.foreach_get(name, array)
        out[name] = array.reshape(n, 2)
    for name in ("interpolation", "easing", "type", "handle_left_type", "handle_right_type"):
        array = np.zeros(n, dtype=np.int32)
        points.foreach_get(name, array)
        out[name] = array
    return out


def _put(curve: bpy.types.FCurve, arrays: Mapping[str, np.ndarray]) -> None:
    points = curve.keyframe_points
    points.clear()
    points.add(len(arrays["co"]))
    for name, array in arrays.items():
        points.foreach_set(name, array.ravel().tolist())
    curve.update()


def _split_bezier(p: np.ndarray, frame: float) -> np.ndarray:
    """The segment's control points ``p`` (4 × 2) split where x is ``frame``: 7 points, the first
    half's four and the second's last three (de Casteljau)."""
    low, high = 0.0, 1.0
    t = 0.5
    for _ in range(60):  # x rises along a segment Blender keeps valid
        t = 0.5 * (low + high)
        x = ((1 - t) ** 3 * p[0, 0] + 3 * (1 - t) ** 2 * t * p[1, 0] + 3 * (1 - t) * t**2 * p[2, 0]
             + t**3 * p[3, 0])
        if x < frame:
            low = t
        else:
            high = t
    a01, a12, a23 = p[0] + t * (p[1] - p[0]), p[1] + t * (p[2] - p[1]), p[2] + t * (p[3] - p[2])
    b0, b1 = a01 + t * (a12 - a01), a12 + t * (a23 - a12)
    middle = b0 + t * (b1 - b0)
    middle[0] = frame
    return np.array([p[0], a01, b0, middle, b1, a23, p[3]])


def _split(curve: bpy.types.FCurve, k: dict[str, np.ndarray], at: int, frame: float) -> dict[str, np.ndarray]:
    """``k`` (the curve's keys) with a key on ``frame``, between keys ``at - 1`` and ``at``, that
    leaves the curve's shape as it was."""
    i = at - 1
    point = np.array([frame, float(curve.evaluate(frame))])
    left = right = point
    if k["interpolation"][i] == _BEZIER:
        points = _split_bezier(np.array([k["co"][i], k["handle_right"][i], k["handle_left"][at], k["co"][at]]), frame)
        k["handle_right"][i], k["handle_left"][at] = points[1], points[5]
        k["handle_right_type"][i] = k["handle_left_type"][at] = _FREE
        left, point, right = points[2], points[3], points[4]
    new = {"co": point, "handle_left": left, "handle_right": right, "type": 0,
           "handle_left_type": _FREE, "handle_right_type": _FREE}
    return {name: np.insert(array, at, new.get(name, array[i]), axis=0) for name, array in k.items()}


def _hold_curve(curve: bpy.types.FCurve, frame: float, count: float) -> None:
    """Hold the curve's value at ``frame`` for ``count`` frames, its keys after moved on by as
    many and its shape otherwise as it was."""
    if not len(curve.keyframe_points):
        return
    k = _arrays(curve)
    x = k["co"][:, 0]
    if x[-1] < frame - _EPS:
        return  # it holds its last value already
    found = np.flatnonzero(np.abs(x - frame) < _EPS)
    at = int(found[0]) if found.size else int(np.searchsorted(x, frame))
    if not found.size and at == 0:  # every key is later: the first value holds until they come
        for name in ("co", "handle_left", "handle_right"):
            k[name][:, 0] += count
        _put(curve, k)
        return
    split = not found.size
    if split:
        k = _split(curve, k, at, frame)
    held = {name: array[at].copy() for name, array in k.items()}  # the key ending the hold
    held["co"][0] += count
    held["handle_left"] = held["co"].copy()
    held["handle_right"] = held["handle_right"] + np.array([count, 0.0])
    held["handle_left_type"] = held["handle_right_type"] = np.int32(_FREE)
    k["interpolation"][at] = _CONSTANT
    k["handle_left_type"][at] = k["handle_right_type"][at] = _FREE
    later = np.arange(len(k["co"])) > at
    for name in ("co", "handle_left", "handle_right"):
        k[name][later, 0] += count
    keys = {name: np.insert(array, at + 1, held[name], axis=0) for name, array in k.items()}
    # The keys beside the new ones keep the handles they have: AUTO or VECTOR handles would be
    # worked out again from their new neighbours, changing the curve away from the hold.
    for j in (at - 1 if split else at, at + 2):
        if 0 <= j < len(keys["co"]):
            keys["handle_left_type"][j] = keys["handle_right_type"][j] = _FREE
    _put(curve, keys)


def _hold(action: bpy.types.Action, frame: int, count: int) -> None:
    """Every curve holds its value at ``frame`` for ``count`` more frames (hit-stop)."""
    for curve in _curves(action):
        _hold_curve(curve, float(frame), float(count))
    if action.use_frame_range:
        action.frame_end += count


def on_twos(action: bpy.types.Action, *, step: int = 2, bones: Sequence[str] | None = None) -> int:
    """
    Held timing: the action's curves keyed every ``step`` frames over its frame range (and on its
    last frame), each key held until the next (CONSTANT), so poses change on twos (or threes...).
    The values are the curves' own on those frames; keys outside the range are kept.

    :param step: Frames each pose is held (1 keys every frame).
    :param bones: Only these bones' curves (default every curve of the action).
    :return: The frames keyed.
    :raises TypeError: For a non-action, a step that is not a whole number, or bones that are not
        a list of names.
    :raises ValueError: For a step under 1, or bones the action keys nothing of.
    """
    source = _pose.check_action(action)
    every = whole(step, "step", low=1)
    chosen = _curves(source)
    if bones is not None:
        names = [_move_name(b, f"bones[{k}]") for k, b in enumerate(_items(bones, "bones"))]
        prefixes = {name: f'pose.bones["{bpy.utils.escape_identifier(name)}"].' for name in names}
        missing = [n for n, prefix in prefixes.items() if not any(c.data_path.startswith(prefix) for c in chosen)]
        if missing:
            raise ValueError(f"bones: action {source.name!r} keys nothing of {', '.join(map(repr, missing))}")
        chosen = [c for c in chosen if any(c.data_path.startswith(prefix) for prefix in prefixes.values())]
    first, last = _first_frame(source)
    frames = list(range(first, last + 1, every))
    if frames[-1] != last:
        frames.append(last)
    for curve in chosen:
        values = [float(curve.evaluate(f)) for f in frames]
        _pose.write_keys(curve, [float(f) for f in frames], values)
        k = _arrays(curve)
        inside = (k["co"][:, 0] >= first - _EPS) & (k["co"][:, 0] <= last + _EPS)
        k["interpolation"][inside] = _CONSTANT
        curve.keyframe_points.foreach_set("interpolation", k["interpolation"].tolist())
        curve.update()
    return len(frames)


# ---------------------------------------------------------------------------------------------
# Root motion


def _twist(rotation: Quaternion) -> float:
    """The turn of ``rotation`` about Z, radians in (-π, π]."""
    angle = 2.0 * math.atan2(rotation.z, rotation.w)
    return math.atan2(math.sin(angle), math.cos(angle))


@returns("distance", "turn")
def root_motion(action: bpy.types.Action, armature: bpy.types.Object, *, mode: str = "EXTRACT", axes: str = "XY",
                root: str = "root") -> dict[str, float]:
    """
    Move the body's travel (the hips' over the action, on ``axes`` of the armature) onto the
    ``root`` bone, or take it out; keyed on every frame of the action's range (the root's and its
    children's locations).

    * EXTRACT: the root carries the travel and the body over it does not, so the body moves as
      it did; an engine then moves the character by the root (root motion).
    * IN_PLACE: the travel is gone: the body stays over where it started (an engine moves the
      character itself). The root keeps its place on ``axes``.

    The action is marked (``action["agent_root_motion"]``) for ``agent.export.export_asset``,
    whose Unreal script then enables root motion on an EXTRACT action.

    :param mode: EXTRACT or IN_PLACE.
    :param axes: The armature axes the travel is on: some of X, Y and Z (default the ground's).
    :param root: The bone above the hips to carry the travel (a root bone at the origin).
    :return: ``distance``: the travel moved (or taken out), world units; ``turn``: how far the
        hips turned about the armature's Z over the action, degrees (left positive); the turn is
        not moved.
    :raises TypeError: For a non-action, a non-armature, or axes or a root that is not a string.
    :raises ValueError: For an unknown mode, axes other than X, Y and Z (or none or one twice), a
        root that is not a bone above the hips (or that a child is connected to), or a rig
        ``characterize`` cannot read. Nothing changes then.
    """
    source = _pose.check_action(action)
    obj = _pose.armature(armature, "armature")
    if mode not in _MODES:
        raise ValueError(f"mode must be one of {', '.join(_MODES)}, not {mode!r}")
    if not isinstance(cast(object, axes), str):
        raise TypeError(f"axes must be a string of X, Y and Z, not {shown(axes)}")
    if not axes or set(axes) - set("XYZ") or len(set(axes)) != len(axes):
        raise ValueError(f"axes must name some of X, Y and Z once each, not {axes!r}")
    if not isinstance(cast(object, root), str):
        raise TypeError(f"root must be a bone name, not {shown(root)}")
    bones = _pose.bones(obj)
    hips = character.characterize(obj).bone("hips")
    if hips is None or hips not in bones:
        raise ValueError(f"{obj.name!r} has no hips bone (characterize finds none)")
    if root not in bones or root not in {b.name for b in bones[hips].parent_recursive}:
        raise ValueError(f"root: {obj.name!r} has no bone {root!r} above its hips {hips!r}; add a root bone at "
                         f"the origin and parent the hips to it")
    children = [b.name for b in bones[root].children]
    connected = [b.name for b in bones[root].children if b.use_connect]
    if connected:
        raise ValueError(f"root: {', '.join(map(repr, connected))} is connected to {root!r} and cannot stay put "
                         f"over it: disconnect it")
    first, last = _pose.frames_of(source, None)
    samples = _pose.sample(obj, source, list(range(first, last + 1)))
    mask = Vector(tuple(1.0 if axis in axes else 0.0 for axis in "XYZ"))
    start = samples[0].matrices[hips].to_translation()
    root_start = samples[0].matrices[root].to_translation()
    solver = _pose.Solver(obj)
    keys = _pose.Keys(obj)
    travel = Vector()
    turn = 0.0
    previous: Quaternion | None = None
    for sample in samples:
        travel = (sample.matrices[hips].to_translation() - start) * mask
        rotation = sample.matrices[hips].to_quaternion()
        if previous is not None:
            turn += _twist(rotation @ previous.inverted())
        previous = rotation
        at = sample.matrices[root].to_translation()
        kept = at - at * mask + root_start * mask  # the root's own place on the axes, without its travel
        shift = travel if mode == "IN_PLACE" else Vector()
        heads = {root: kept + (travel if mode == "EXTRACT" else Vector())}
        heads.update({child: sample.matrices[child].to_translation() - shift for child in children})
        rotations = {name: sample.matrices[name].to_quaternion() for name in heads}
        _, changed = solver.solve(sample.bases, rotations, heads)
        for name in heads:
            keys.location(name, changed[name].to_translation())
    keys.write(source, _pose.action_slot(source, obj), first)
    distance = (obj.matrix_world.to_3x3() @ travel).length
    result = {"distance": float(distance), "turn": math.degrees(turn)}
    source[_ROOT_MOTION] = json.dumps({"mode": mode, "axes": axes, "root": root, **result})
    return result


# ---------------------------------------------------------------------------------------------
# Engine export (agent.export.engines)


def _root_motion_of(action: bpy.types.Action) -> bool:  # pyright: ignore[reportUnusedFunction] (export.engines calls it)
    """Whether ``root_motion`` put the action's travel on its root (EXTRACT)."""
    text = action.get(_ROOT_MOTION)
    if text is None:
        return False
    try:
        data = cast(object, json.loads(str(text)))
    except ValueError:
        return False
    return isinstance(data, dict) and cast(dict[str, Any], data).get("mode") == "EXTRACT"


def _engine_events(action: bpy.types.Action, first: int, last: int,  # pyright: ignore[reportUnusedFunction] (export.engines calls it)
                   fps: float) -> dict[str, Any] | None:
    """
    The events file of an action exported over frames ``first`` to ``last`` at ``fps`` (``AGENT_EVENTS``):
    its move, a notify for each of its markers and events (frame and time from the animation's
    start; an event's with its data), and a window for each cancel window; None without a move.

    :raises ValueError: For a marker outside the exported frames (the action changed since its
        move was marked).
    """
    found = _stored(action)
    if found is None:
        return None
    move, start = found

    def at(frame: int, what: str) -> int:
        absolute = start + frame
        if not first <= absolute <= last:
            raise ValueError(f"action {action.name!r}: its move's {what} on frame {absolute} is outside its frames "
                             f"{first} to {last}: mark it again (agent.motion.combat.mark)")
        return absolute - first

    notifies: list[dict[str, Any]] = []
    for name, frame, data in _marked(move):
        offset = at(frame, name)
        notifies.append({"name": name, "frame": offset, "time": offset / fps,
                         **({"data": data} if data is not None else {})})
    windows: list[dict[str, Any]] = []
    for low, high, into in move.cancel_windows:
        begin, finish = at(low, "cancel window"), at(high, "cancel window")
        windows.append({"name": "cancel:" + "|".join(into), "into": list(into), "frame": begin, "end": finish,
                        "time": begin / fps, "duration": (finish - begin) / fps})
    return {"format": "AGENT_EVENTS", "version": 1, "action": action.name, "fps": fps, "frames": last - first + 1,
            "move": move.to_json(), "notifies": notifies, "windows": windows}



# ---------------------------------------------------------------------------------------------
# Smears, weapon trails and combos

_COMBO = "AGENT_COMBO"
_TRAIL = "AGENT_TRAIL"
_LAST_FRAME = 1048574  # Blender's last frame (and minus it, its first)
_COLLAPSED = 1e-24  # a bone's matrix with a determinant this small has been scaled to nothing


def _window(action: bpy.types.Action, frames: object, *, before: int = 0) -> list[int]:
    """``frames`` (each once, rising), or the active frames of the action's move with ``before``
    frames before them (none before the action's first): at most ``_pose.MAX_FRAMES``, each with
    the frames either side of it in Blender's."""
    if frames is None:
        found = _stored(action)
        if found is None:
            raise ValueError(f"frames: action {action.name!r} has no move (agent.motion.combat.mark) to take its "
                             "active frames from: pass frames")
        move, start = found
        low = max(start + move.startup - before, _first_frame(action)[0])
        chosen = list(range(low, start + move.startup + move.active))
    else:
        chosen = sorted({whole(f, f"frames[{k}]", low=1 - _LAST_FRAME, high=_LAST_FRAME - 1)
                         for k, f in enumerate(_items(frames, "frames"))})
        if not chosen:
            raise ValueError("frames must not be empty")
    if len(chosen) > _pose.MAX_FRAMES:
        raise ValueError(f"frames: at most {_pose.MAX_FRAMES}, not {len(chosen)}")
    return chosen


def _skin(mesh_obj: bpy.types.Object, obj: bpy.types.Object) -> tuple[list[str], np.ndarray, bool]:
    """
    The bones of ``obj`` that move ``mesh_obj``'s vertices and each vertex's weights for them,
    normalised as the Armature modifier does (a row of zeros for a vertex none moves); and whether
    the mesh hangs from one bone (parented to it) rather than being skinned.
    """
    data = obj.data
    mesh = mesh_obj.data
    assert isinstance(data, bpy.types.Armature) and isinstance(mesh, bpy.types.Mesh)
    count = len(mesh.vertices)
    if mesh_obj.parent == obj and mesh_obj.parent_type == 'BONE' and mesh_obj.parent_bone in data.bones:
        return [mesh_obj.parent_bone], np.ones((count, 1)), True
    if not any(isinstance(m, bpy.types.ArmatureModifier) and m.object == obj and m.use_vertex_groups
               for m in mesh_obj.modifiers):
        raise ValueError(f"mesh_obj {mesh_obj.name!r} is not deformed by {obj.name!r}: give it an Armature modifier "
                         "for it, or parent it to one of its bones")
    columns: dict[int, int] = {}
    names: list[str] = []
    for group in mesh_obj.vertex_groups:
        bone = data.bones.get(group.name)
        if bone is not None and bone.use_deform:
            columns[group.index] = len(names)
            names.append(group.name)
    weights = np.zeros((count, len(names)))
    for vertex in mesh.vertices:
        for element in vertex.groups:
            column = columns.get(element.group)
            if column is not None:
                weights[vertex.index, column] += element.weight
    total = weights.sum(axis=1, keepdims=True)
    weights = np.divide(weights, total, out=np.zeros_like(weights), where=total > 0.0)
    if not weights.any():
        raise ValueError(f"mesh_obj {mesh_obj.name!r} is not deformed by {obj.name!r}: none of its vertices is "
                         "weighted to one of its deforming bones")
    return names, weights, False


def _motions(mesh_obj: bpy.types.Object, obj: bpy.types.Object, action: bpy.types.Action, names: Sequence[str],
             parented: bool, frames: Sequence[int]) -> tuple[dict[int, np.ndarray], np.ndarray]:
    """
    At each of ``frames``, ``action`` playing: each bone's matrix from the mesh's rest coordinates
    to the world, as the Armature modifier moves them (or the mesh's own, when it hangs from the
    bone), shape (bones, 4, 4); and each bone's centre in rest coordinates, shape (bones, 3), from
    the first frame its matrix is not scaled to nothing on (the origin when it is on all of them).
    """
    data = obj.data
    pose = obj.pose
    assert isinstance(data, bpy.types.Armature) and pose is not None
    scene = bpy.context.scene
    out: dict[int, np.ndarray] = {}
    posed: dict[int, np.ndarray] = {}
    with _pose.playing(obj, action):
        for frame in frames:
            scene.frame_set(frame)
            into = obj.matrix_world.inverted() @ mesh_obj.matrix_world
            matrices = [mesh_obj.matrix_world.copy() if parented else
                        obj.matrix_world @ pose.bones[name].matrix @ data.bones[name].matrix_local.inverted() @ into
                        for name in names]
            out[frame] = np.array([np.array(m) for m in matrices])
            posed[frame] = np.array([[*(obj.matrix_world @ ((pose.bones[name].head + pose.bones[name].tail) / 2.0)),
                                      1.0] for name in names])
    centres = np.zeros((len(names), 3))
    for k in range(len(names)):
        frame = next((f for f in frames if abs(np.linalg.det(out[f][k][:3, :3])) > _COLLAPSED), None)
        if frame is not None:
            centres[k] = (np.linalg.inv(out[frame][k]) @ posed[frame][k])[:3]
    return out, centres


def smear(mesh_obj: bpy.types.Object, armature: bpy.types.Object, action: bpy.types.Action, *,
          frames: Sequence[int] | None = None, stretch: float = 1.0, name: str = "smear") -> str:
    """
    A smear for ``mesh_obj`` on the frames of ``action`` it is fastest: a shape key that moves each
    vertex on its trailing side back along its motion, by the distance it travels in a frame
    (velocity / fps) times ``stretch``, keyed 1 on ``frames`` and 0 on every other frame.

    The mesh is skinned to ``armature`` (an Armature modifier and vertex groups), or parented to
    one of its bones. A vertex's motion is its bone's (the one weighing on it most): measured on each
    of ``frames`` from the frame before to the frame after, in the bone's own space (where a swing's
    blade moves much the same way all through it) and averaged. Its trailing side is where
    (vertex − the bone's centre) · velocity < 0; the rest of the mesh stays as it is. A frame whose
    measure takes in one where the bone is scaled to nothing (a part hidden) gives its vertices no
    motion; the other frames still count.

    The key's value is keyed on ``action`` itself, for the mesh's shape keys (a slot named after
    them), constant between frames, so the smear goes with that attack and no other. To see it in
    Blender, play the action on the shape keys too::

        keys = mesh_obj.data.shape_keys
        keys.animation_data_create().action = action
        keys.animation_data.action_slot = next(s for s in action.slots if s.target_id_type == 'KEY'
                                               and s.name_display == keys.name)

    The key's own value is 0: where the action does not play it, the mesh is as it was. A "Basis"
    key is made first when the mesh has no shape keys.

    :param frames: The frames it shows on (the action's frames), at most ``agent.mocap._pose``'s
        ``MAX_FRAMES``, each with the frames either side of it in Blender's (-1048574 to 1048574);
        default the active frames of the action's move (``mark``). The frames sampled (these and
        their neighbours) times the mesh's bones are at most ``MAX_SAMPLES``.
    :param stretch: How far back, in frames of travel: over 0.
    :param name: The shape key's name; a taken name gets the Blender way's next (``smear.001``).
    :return: The shape key's name.
    :raises TypeError: For a non-mesh ``mesh_obj``, a non-armature, a non-action, or a frame or
        stretch of the wrong type.
    :raises ValueError: For a mesh in Edit Mode or one the armature does not deform, no frames (or
        none to take: an action without a move), too many frames or a frame out of Blender's, a
        stretch of 0 or less, or an empty name.
    """
    if not isinstance(cast(object, mesh_obj), bpy.types.Object) or not isinstance(mesh_obj.data, bpy.types.Mesh):
        raise TypeError(f"mesh_obj must be a mesh object, not {shown(mesh_obj)}")
    if mesh_obj.mode == 'EDIT':
        raise ValueError(f"mesh_obj: {mesh_obj.name!r} is in Edit Mode, whose edits its mesh does not hold yet; "
                         "leave it first")
    obj = _pose.armature(armature, "armature")
    source = _pose.check_action(action)
    factor = number(stretch, "stretch", low=0.0, above=True)
    key_name = check_name(name, "smear")
    window = _window(source, frames)
    names, weights, parented = _skin(mesh_obj, obj)
    sampled = sorted({g for f in window for g in (f - 1, f, f + 1)})
    if len(sampled) * len(names) > _pose.MAX_SAMPLES:
        raise ValueError(f"frames: {len(sampled)} frames to sample (each with the frames either side) for "
                         f"{len(names)} bones is over {_pose.MAX_SAMPLES} bone samples: pass fewer frames")
    mesh = mesh_obj.data
    count = len(mesh.vertices)
    keys = mesh.shape_keys
    rest = np.zeros(count * 3)
    (keys.reference_key.data if keys is not None else mesh.vertices).foreach_get("co", rest)
    rest = rest.reshape(count, 3)

    motions, centres = _motions(mesh_obj, obj, source, names, parented, sampled)
    whole_bones = {f: np.abs(np.linalg.det(m[:, :3, :3])) > _COLLAPSED for f, m in motions.items()}
    points = np.column_stack([rest, np.ones(count)])

    def at(frame: int) -> np.ndarray:
        moved = np.einsum("jab,vb->vja", motions[frame], points)[:, :, :3]
        return np.einsum("vj,vja->va", weights, moved)

    bone = np.argmax(weights, axis=1)
    held = weights.any(axis=1)
    velocity = np.zeros((count, 3))
    counted = np.zeros(count)
    for frame in window:
        usable = whole_bones[frame - 1] & whole_bones[frame] & whole_bones[frame + 1]
        moving = usable[bone]
        if not moving.any():
            continue
        world = (at(frame + 1) - at(frame - 1)) / 2.0
        into_rest = np.linalg.inv(np.where(usable[:, None, None], motions[frame][:, :3, :3], np.eye(3)))
        velocity[moving] += np.einsum("vab,vb->va", into_rest[bone[moving]], world[moving])
        counted += moving
    velocity = np.divide(velocity, counted[:, None], out=np.zeros_like(velocity), where=counted[:, None] > 0.0)
    trailing = held & (np.einsum("va,va->v", rest - centres[bone], velocity) < 0.0)
    offsets = np.where(trailing[:, None], -factor * velocity, 0.0)

    made_basis = keys is None
    key: bpy.types.ShapeKey | None = None
    slot: bpy.types.ActionSlot | None = None
    made_slot = False
    try:
        if made_basis:
            _ = mesh_obj.shape_key_add(name="Basis", from_mix=False)
        key = mesh_obj.shape_key_add(name=key_name, from_mix=False)
        key.value = 0.0  # a new key is on: off, the mesh rests unsmeared and a file's default weight is 0
        key.data.foreach_set("co", (rest + offsets).ravel())
        keys = mesh.shape_keys
        assert keys is not None
        slot = next((s for s in source.slots if s.target_id_type == 'KEY' and s.name_display == keys.name), None)
        if slot is None:
            slot, made_slot = source.slots.new(id_type='KEY', name=keys.name), True
        bag = _pose.channelbag(source, slot, create=True)
        path = f'key_blocks["{bpy.utils.escape_identifier(key.name)}"].value'
        old = bag.fcurves.find(path)
        if old is not None:
            bag.fcurves.remove(old)
        curve = bag.fcurves.new(path)
        shown_on = set(window)  # keyed 1 on these and 0 on the frames either side: constant, 0 everywhere else
        curve.keyframe_points.add(len(sampled))
        curve.keyframe_points.foreach_set("co", [v for f in sampled for v in (float(f), 1.0 if f in shown_on else 0.0)])
        curve.keyframe_points.foreach_set("interpolation", [_CONSTANT] * len(sampled))
        curve.update()
    except Exception:
        if made_slot and slot is not None:
            source.slots.remove(slot)
        if made_basis:
            mesh_obj.shape_key_clear()
        elif key is not None:
            mesh_obj.shape_key_remove(key)
        raise
    return key.name


def weapon_trail(armature: bpy.types.Object, action: bpy.types.Action, *, bone: str, base: float = 0.0,
                 tip: float = 1.0, frames: Sequence[int] | None = None, name: str = "Trail") -> bpy.types.Object:
    """
    A weapon trail: a ribbon through the blade's place on each of ``frames`` of ``action``, the
    blade the part of ``bone`` from ``base`` to ``tip`` (shares of its length from its head).

    Each frame is a column of two vertices (the blade's base, then its tip), in world space (the
    object stays at the origin), joined to the next frame's by a quad. UV map ``UVMap``: u is the
    time (0 on the first frame, 1 on the last), v the way along the blade (0 at its base, 1 at its
    tip). The point attribute ``trail_alpha`` falls with age: 1 on the last frame, 0 on the first
    (u again), for a material to fade it by. It goes in the armature's first collection.

    :param bone: The weapon's bone.
    :param base: Where the blade starts along the bone, as a share of its length (finite).
    :param tip: Where it ends, past ``base``.
    :param frames: The frames it sweeps (two or more, at most ``agent.mocap._pose``'s
        ``MAX_FRAMES``, from -1048573 to 1048573); default the frame before the action's move's
        active frames (``mark``) and those frames.
    :param name: The object's name (and its mesh's); a taken one gets the Blender way's next.
    :return: The trail.
    :raises TypeError: For a non-armature, a non-action, or a bone, frame or share of the wrong type.
    :raises ValueError: For a bone the armature does not have, a ``tip`` not past ``base``, fewer
        than two frames (or none to take: an action without a move), too many frames or a frame
        out of Blender's, or an empty name.
    """
    obj, source, low, high, window = _sweep(armature, action, bone, base, tip, frames)
    trail_name = check_name(name, "Trail")
    vertices = [_pose.xyz(point) for pair in _blade(obj, source, bone, low, high, window) for point in pair]
    faces = [(2 * k, 2 * k + 2, 2 * k + 3, 2 * k + 1) for k in range(len(window) - 1)]
    times = [(f - window[0]) / (window[-1] - window[0]) for f in window]
    mesh = bpy.data.meshes.new(trail_name)
    try:
        mesh.from_pydata(vertices, [], faces)
        uv = mesh.uv_layers.new(name="UVMap")
        assert uv is not None
        corners = np.zeros(len(mesh.loops), dtype=np.int32)
        mesh.loops.foreach_get("vertex_index", corners)
        column, row = np.divmod(corners, 2)
        uv.data.foreach_set("uv", np.column_stack([np.asarray(times)[column], row]).astype(np.float32).ravel())
        alpha = mesh.attributes.new("trail_alpha", 'FLOAT', 'POINT')
        assert isinstance(alpha, bpy.types.FloatAttribute)
        alpha.data.foreach_set("value", np.repeat(np.asarray(times, dtype=np.float32), 2))
        mesh.update()
        trail = bpy.data.objects.new(mesh.name, mesh)
    except Exception:
        bpy.data.meshes.remove(mesh)
        raise
    collections = obj.users_collection
    (collections[0] if collections else bpy.context.scene.collection).objects.link(trail)
    return trail


def _sweep(armature: bpy.types.Object, action: bpy.types.Action, bone: str, base: float, tip: float,
           frames: Sequence[int] | None) -> tuple[bpy.types.Object, bpy.types.Action, float, float, list[int]]:
    """A trail's arguments checked (``weapon_trail``'s): the armature, the action, the blade's
    shares of the bone and the frames it sweeps."""
    obj = _pose.armature(armature, "armature")
    source = _pose.check_action(action)
    if not isinstance(cast(object, bone), str):  # MCP callers send any JSON type
        raise TypeError(f"bone must be a bone's name, not {shown(bone)}")
    if bone not in _pose.bones(obj):
        raise ValueError(f"bone {bone!r} is not a bone of {obj.name!r}")
    low = number(base, "base")
    high = number(tip, "tip")
    if high <= low:
        raise ValueError(f"base ({low:g}) must be below tip ({high:g})")
    window = _window(source, frames, before=1)
    if len(window) < 2:
        raise ValueError(f"frames: a trail sweeps two frames or more, not {window}")
    return obj, source, low, high, window


def _blade(obj: bpy.types.Object, source: bpy.types.Action, bone: str, low: float, high: float,
           window: Sequence[int]) -> list[tuple[Vector, Vector]]:
    """The blade's base and tip in world space on each frame of ``window``: the points of ``bone``
    at shares ``low`` and ``high`` of its length from its head."""
    length = _pose.bones(obj)[bone].length
    pairs: list[tuple[Vector, Vector]] = []
    for sample in _pose.sample(obj, source, window, names=[bone]):
        matrix = sample.world @ sample.matrices[bone]
        pairs.append((matrix @ Vector((0.0, length * low, 0.0)), matrix @ Vector((0.0, length * high, 0.0))))
    return pairs


@returns("path", "frames", "seconds", "target")
def export_trail(armature: bpy.types.Object, action: bpy.types.Action, *, bone: str, filepath: str | Path,
                 base: float = 0.0, tip: float = 1.0, frames: Sequence[int] | None = None,
                 target: str = "UE5") -> dict[str, Any]:
    """
    Write the weapon trail ``weapon_trail`` makes as JSON for an engine (``AGENT_TRAIL``), for a
    particle system to draw: the blade's base and tip on each frame it sweeps, in ``target``'s
    axes and units (``agent.export.to_engine``). Positions are the world's as the frames pose the
    armature: an export's space when the armature is placed as it is exported (``export_asset``).

    The file: "format" ``"AGENT_TRAIL"``, "version", "target", "units" {"per_meter"},
    "armature", "action", "bone", "along" (``base`` and ``tip``, shares of the bone), "fps",
    "frames" (the action's frames swept), "times" (each frame's seconds from the action's first
    frame), "base" and "tip" (each frame's point, [x, y, z]).

    :param bone: The weapon's bone.
    :param filepath: The file: ``<name>.trail.json`` (``.json`` at least), in a folder that exists.
    :param base: Where the blade starts along the bone, as a share of its length (finite).
    :param tip: Where it ends, past ``base``.
    :param frames: The frames it sweeps, as ``weapon_trail`` takes them (default the frame before
        the action's move's active frames, and those frames).
    :param target: ``UE5``, ``UNITY`` or ``GODOT``.
    :return: ``path``, ``frames`` (how many), ``seconds`` (from its first frame to its last) and
        ``target``.
    :raises TypeError: As ``weapon_trail``, or for a path or target of the wrong type.
    :raises ValueError: As ``weapon_trail``, or for a path not ending in ``.json``, a folder that
        does not exist, or another target. Nothing is written then.
    """
    if not isinstance(cast(object, filepath), (str, Path)):  # MCP callers send any JSON type
        raise TypeError(f"filepath must be a path, not {shown(filepath)}")
    path = Path(filepath)
    if not path.name.endswith(".json"):
        raise ValueError(f"filepath must end in .json (<name>.trail.json), not {str(path)!r}")
    if not path.parent.is_dir():
        raise ValueError(f"filepath's folder {str(path.parent)!r} does not exist")
    if not isinstance(cast(object, target), str):
        raise TypeError(f"target must be a string, not {shown(target)}")
    if target not in TARGETS:
        raise ValueError(f"target must be one of {', '.join(TARGETS)}, not {target!r}")
    obj, source, low, high, window = _sweep(armature, action, bone, base, tip, frames)
    engine = to_engine(target)
    fps = scene_fps()
    start = int(source.frame_range[0])
    pairs = [(np.asarray(b) @ engine.T, np.asarray(t) @ engine.T) for b, t in _blade(obj, source, bone, low, high, window)]
    data = {"format": _TRAIL, "version": 1, "target": target,
            "units": {"per_meter": float(EXPORT_SETTINGS[target]["per_meter"])}, "armature": obj.name,
            "action": source.name, "bone": bone, "along": [low, high], "fps": fps, "frames": list(window),
            "times": [(f - start) / fps for f in window], "base": [p[0].tolist() for p in pairs],
            "tip": [p[1].tolist() for p in pairs]}
    _ = path.write_text(json.dumps(data, indent=1), encoding="utf-8")
    return {"path": str(path), "frames": len(window), "seconds": (window[-1] - window[0]) / fps, "target": target}


def _section_name(name: str, used: set[str]) -> str:
    """``name``, or the Blender way's next (``name.001``) when a section has it."""
    if name not in used:
        return name
    k = 1
    while f"{name}.{k:03d}" in used:
        k += 1
    return f"{name}.{k:03d}"


@returns("fps", "sections", "transitions",
         nested={"sections": ("name", "action", "move", "start", "frames"),
                 "transitions": ("from", "to", "frame", "time", "window", "blend")})
def combo(steps: Sequence[tuple[bpy.types.Action, Move | Mapping[str, Any]]], *, blend: int = 3) -> dict[str, Any]:
    """
    A combo: ``steps`` (each an action and its move) played one after another, each going into
    the next in the first of its move's cancel windows that leads there (one whose ``into`` names
    the next move, or an empty ``into``: into any move).

    The result is what ``export_combo`` writes for the engine:

    * ``sections``: one per step: its ``name`` (the move's, the Blender way's next for a move met
      again: ``Slash_H.001``), ``action``, ``move`` (``Move.to_json``), ``start`` (the frame the
      move starts on in its action) and ``frames`` (the action's first and last, as exported).
    * ``transitions``: one per step but the last: ``from`` and ``to`` (sections), ``frame`` (the
      move's frame it can go on from, the window's first), ``time`` (seconds into its exported
      animation), ``window`` (the window's first and last frames) and ``blend`` (frames).
    * ``fps``: the scene's frame rate, which ``time`` counts in.

    :param steps: ``(action, move)`` pairs, the move a ``Move`` or its ``to_json`` dict: the one
        ``mark`` put on the action (``move_of(action)``) when it has one, since the export writes
        the action's cancel windows from that.
    :param blend: Frames to blend over at each transition (0 or more).
    :raises TypeError: For steps, a step, an action or a move of the wrong type (naming the step).
    :raises ValueError: For no steps, a step that is not a pair, a move other than the one marked
        on its action, a move longer than its action from its start, a step whose move has no
        cancel window into the next (naming it), or a blend under 0.
    """
    items = _items(steps, "steps")
    if not items:
        raise ValueError("steps must hold a step or more: (action, move) pairs")
    frames_blend = whole(blend, "blend", low=0)
    fps = scene_fps()
    sections: list[dict[str, Any]] = []
    played: list[tuple[Move, int, int]] = []
    used: set[str] = set()
    for i, step in enumerate(items):
        where = f"steps[{i}]"
        parts = _items(step, where)
        if len(parts) != 2:
            raise ValueError(f"{where} must be (action, move), not {shown(step)}")
        action = parts[0]
        if not isinstance(action, bpy.types.Action):
            raise TypeError(f"{where}[0] must be an action, not {shown(action)}")
        try:
            move = _check_move(parts[1])
            found = _stored(action)
        except (TypeError, ValueError) as ex:
            raise type(ex)(f"{where}: {ex}") from ex
        if found is not None and found[0] != move:
            raise ValueError(f"{where}: move {move.name!r} is not the one marked on action {action.name!r} "
                             f"({found[0].name!r}, whose cancel windows its export gives the engine): pass "
                             "move_of(action), or mark this one on it (agent.motion.combat.mark)")
        first, last = _first_frame(action)
        start = found[1] if found is not None else first
        if start + move.length > last:
            raise ValueError(f"{where}: move {move.name!r} runs {move.length} frames from frame {start}, past action "
                             f"{action.name!r}'s last frame {last}")
        section = _section_name(move.name, used)
        used.add(section)
        sections.append({"name": section, "action": action.name, "move": move.to_json(), "start": start,
                         "frames": [first, last]})
        played.append((move, start, first))
    transitions: list[dict[str, Any]] = []
    for i, ((move, start, first), (following, _, _)) in enumerate(pairwise(played)):
        windows = [(low, high) for low, high, into in move.cancel_windows if not into or following.name in into]
        if not windows:
            raise ValueError(f"steps[{i}]: move {move.name!r} has no cancel window into {following.name!r} "
                             f"(steps[{i + 1}]): give it one (Move.cancel_windows)")
        low, high = min(windows)
        transitions.append({"from": sections[i]["name"], "to": sections[i + 1]["name"], "frame": low,
                            "time": (start + low - first) / fps, "window": [low, high], "blend": frames_blend})
    return {"fps": fps, "sections": sections, "transitions": transitions}


def _mapping(value: object, arg: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{arg} must be a dict, not {shown(value)}")
    return cast(Mapping[str, Any], value)


def _pair(value: object, arg: str, low: int) -> list[int]:
    parts = _items(value, arg)
    if len(parts) != 2:
        raise ValueError(f"{arg} must be [first, last], not {shown(value)}")
    first, last = (whole(p, f"{arg}[{k}]", low=low) for k, p in enumerate(parts))
    if last < first:
        raise ValueError(f"{arg} runs backwards: {first} to {last}")
    return [first, last]


def _checked_combo(combo_: object) -> dict[str, Any]:
    """``combo``'s result (or the same as JSON), checked, as JSON values."""
    data = _mapping(combo_, "combo")
    missing = [key for key in ("fps", "sections", "transitions") if key not in data]
    if missing:
        raise ValueError(f"combo has no {', '.join(missing)}: pass what agent.motion.combat.combo returns")
    fps = number(data["fps"], "combo['fps']", low=0.0, above=True)
    sections: list[dict[str, Any]] = []
    for k, item in enumerate(_items(data["sections"], "combo['sections']")):
        where = f"combo['sections'][{k}]"
        section = _mapping(item, where)
        try:
            move = _check_move(section.get("move"))
        except (TypeError, ValueError) as ex:
            raise type(ex)(f"{where}['move']: {ex}") from ex
        sections.append({"name": _move_name(section.get("name"), f"{where}['name']"),
                         "action": _move_name(section.get("action"), f"{where}['action']"),
                         "move": move.to_json(), "start": whole(section.get("start"), f"{where}['start']", low=-(2**31)),
                         "frames": _pair(section.get("frames"), f"{where}['frames']", -(2**31))})
    if not sections:
        raise ValueError("combo['sections'] must not be empty")
    names = [s["name"] for s in sections]
    if len(set(names)) != len(names):
        raise ValueError(f"combo['sections'] must have names of their own, not {names}")
    transitions: list[dict[str, Any]] = []
    for k, item in enumerate(_items(data["transitions"], "combo['transitions']")):
        where = f"combo['transitions'][{k}]"
        transition = _mapping(item, where)
        ends = [_move_name(transition.get(end), f"{where}['{end}']") for end in ("from", "to")]
        for end in ends:
            if end not in names:
                raise ValueError(f"{where} names section {end!r}, which the combo does not have ({names})")
        transitions.append({"from": ends[0], "to": ends[1], "frame": whole(transition.get("frame"), f"{where}['frame']", low=0),
                            "time": number(transition.get("time"), f"{where}['time']", low=0.0),
                            "window": _pair(transition.get("window"), f"{where}['window']", 0),
                            "blend": whole(transition.get("blend"), f"{where}['blend']", low=0)})
    return {"fps": fps, "sections": sections, "transitions": transitions}


@returns("path", "name", "montage", "sections", "transitions")
def export_combo(combo: Mapping[str, Any], filepath: str | Path) -> dict[str, Any]:
    """
    Write ``combo`` (what ``combo`` returns) as JSON for the engine (``AGENT_COMBO``): its
    sections and transitions, the frame rate, and its name (the file's, without ``.combo.json``).

    Written beside a UE5 export (``agent.export.export_asset``'s folder), the export's Unreal
    script makes it a montage ``AM_<name>`` in the asset's folder: a section per step, each playing
    its animation, none leading on to another (gameplay jumps to the next in its cancel window,
    which the animation's Montage Notify Window ``cancel:<moves>`` marks). The engine's Python
    cannot give a montage sections, so that takes the BlenderAgentRuntime plugin
    (``tools/agent/unreal/Plugins``); without it the script says so, and makes no montage.

    :param filepath: The file: ``<name>.combo.json`` (``.json`` at least), in a folder that exists.
    :return: ``path``, ``name``, ``montage`` (the montage's name), and the counts of ``sections``
        and ``transitions``.
    :raises TypeError: For a combo or path of the wrong type.
    :raises ValueError: For a combo that is not one (naming what is wrong), a path not ending in
        ``.json`` or with no name before it, or a folder that does not exist.
    """
    if not isinstance(cast(object, filepath), (str, Path)):  # MCP callers send any JSON type
        raise TypeError(f"filepath must be a path, not {shown(filepath)}")
    path = Path(filepath)
    if not path.name.endswith(".json"):
        raise ValueError(f"filepath must end in .json (<name>.combo.json), not {str(path)!r}")
    name = bpy.path.clean_name(path.name.removesuffix(".json").removesuffix(".combo"))
    if not name.strip("_"):
        raise ValueError(f"filepath must name the combo before .json, not {str(path)!r}")
    if not path.parent.is_dir():
        raise ValueError(f"filepath's folder {str(path.parent)!r} does not exist")
    data = _checked_combo(combo)
    _ = path.write_text(json.dumps({"format": _COMBO, "version": 1, "name": name, **data}, indent=2), encoding="utf-8")
    return {"path": str(path), "name": name, "montage": f"AM_{name}", "sections": len(data["sections"]),
            "transitions": len(data["transitions"])}
