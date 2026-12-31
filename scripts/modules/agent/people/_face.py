# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Somebody's face: the shape keys that shut their eyes and move their mouth, under whichever of the usual names, and
what turns their eyes. Characters made elsewhere name these as ARKit, VRM, VRChat, Oculus or MMD do.
"""

from __future__ import annotations

__all__ = ("Face", "Skin", "blink_times", "eye_turns", "find", "jumps", "ready", "write")

import contextlib
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import bpy
import numpy as np
import numpy.typing as npt

from ..lipsync import keys as lips
from ..mocap import _pose
from ..rig import add_arkit_shapes
from ._acts import EYES
from ._figure import Figure
from ._own import curve, remember, take
from ._turns import posture
from ._ways import family

Floats = npt.NDArray[np.float64]

_SHUT, _OPEN = 0.07, 0.13  # seconds a blink takes
_BLINKS = (("eyeblinkleft", "eyeblinkright"), ("eyeblinkl", "eyeblinkr"), ("eyeclosedflatl", "eyeclosedflatr"),
           ("blinkleft", "blinkright"), ("blinkl", "blinkr"), ("fcleyeclose",), ("eyesclosed",), ("vrcblink",), ("blink",),
           ("eyesblink",), ("まばたき",))
#: Mouths by sound in the names of Oculus and Ready Player Me, VRChat, VRoid, VRM and MMD.
_MOUTHS: dict[str, tuple[str, ...]] = {
    "AA": ("visemeaa", "vrcvaa", "fclmtha", "aa", "moutha", "a", "ah", "あ", "mouthopen"),
    "E": ("visemee", "vrcve", "fclmthe", "ee", "mouthe", "e", "eh", "え"),
    "I": ("visemei", "vrcvih", "fclmthi", "ih", "mouthi", "i", "い"),
    "O": ("visemeo", "vrcvoh", "fclmtho", "oh", "moutho", "o", "お"),
    "U": ("visemeu", "vrcvou", "fclmthu", "ou", "mouthu", "u", "う"),
    "MBP": ("visemepp", "vrcvpp"),
    "FV": ("visemeff", "vrcvff"),
    "TH": ("visemeth", "vrcvth"),
    "CH": ("visemech", "vrcvch"),
    "KS": ("visemess", "vrcvss"),
    "L": ("visemenn", "vrcvnn"),
}
#: What stands in for a sound that a face has no mouth for.
_INSTEAD: dict[str, tuple[str, float]] = {"L": ("AA", 0.35), "WQ": ("U", 0.85), "TH": ("E", 0.3), "CH": ("U", 0.4), "KS": ("I", 0.3),
                                          "FV": ("I", 0.15), "E": ("AA", 0.55), "I": ("AA", 0.25), "O": ("AA", 0.7), "U": ("AA", 0.3)}
_LOOKS = ("eyelookoutleft", "eyelookinleft", "eyelookupleft", "eyelookdownleft", "eyelookinright", "eyelookoutright",
          "eyelookupright", "eyelookdownright")


@dataclass
class Skin:
    """A mesh with shape keys that a face is made of."""

    obj: bpy.types.Object
    blinks: tuple[str, ...] = ()
    #: For each viseme the shapes and their weights.
    mouth: Mapping[str, Mapping[str, float]] | None = None
    looks: tuple[str, ...] = ()

    @property
    def keys(self) -> bpy.types.Key:
        data = self.obj.data
        assert isinstance(data, bpy.types.Mesh) and data.shape_keys is not None
        return data.shape_keys


@dataclass
class Face:
    """What moves in somebody's face."""

    skins: list[Skin] = field(default_factory=list[Skin])
    #: Eyes made here (``agent.eyes``), and eyes that are bones.
    eyes: list[bpy.types.Object] = field(default_factory=list[bpy.types.Object])
    bones: list[str] = field(default_factory=list[str])

    @property
    def speaks(self) -> bool:
        return any(skin.mouth is not None for skin in self.skins)


def _plain(name: str) -> str:
    """A name without what is only spelling."""
    return re.sub(r"[\W_]+", "", name.rpartition("|")[2].casefold())


def _mouth(names: Mapping[str, str], blocks: set[str]) -> dict[str, dict[str, float]] | None:
    for table in (lips.ARKIT_VISEMES, lips.ANIME_VISEMES):
        if all(shape in blocks for weights in table.values() for shape in weights):
            return table
    found = {viseme: next((names[one] for one in ways if one in names), None) for viseme, ways in _MOUTHS.items()}
    if found["AA"] is None:
        return None
    out: dict[str, dict[str, float]] = {"REST": {}, "MBP": {}}
    for viseme in lips.ARKIT_VISEMES:
        shape = found.get(viseme)
        if shape is not None:
            out[viseme] = {shape: 1.0 if viseme != "AA" else 0.85}
        elif viseme in _INSTEAD:
            other, weight = _INSTEAD[viseme]
            instead = found.get(other) or found["AA"]
            assert instead is not None
            out[viseme] = {instead: weight if found.get(other) is not None else 0.5 * weight}
    return out


def find(rig: bpy.types.Object, figure: Figure) -> Face:
    """What there is to move in the face of somebody with the skeleton ``rig``."""
    face = Face()
    for obj in sorted(family(rig), key=lambda one: one.name):
        if "agent_eye" in obj and "look_x" in obj:
            face.eyes.append(obj)
            continue
        if not isinstance(obj.data, bpy.types.Mesh) or obj.data.shape_keys is None or obj.data.library is not None:
            continue
        blocks = [block.name for block in obj.data.shape_keys.key_blocks]
        names = {_plain(name): name for name in reversed(blocks)}
        blinks = next((tuple(names[one] for one in pair) for pair in _BLINKS if all(one in names for one in pair)), ())
        looks = tuple(names[one] for one in _LOOKS) if all(one in names for one in _LOOKS) else ()
        skin = Skin(obj, blinks, _mouth(names, set(blocks)), looks)
        if blinks or looks or skin.mouth is not None:
            face.skins.append(skin)
    if not face.eyes:
        under = {bone for bone in figure.order if figure.head in _above(figure, bone)}
        for bone in under:
            plain = _plain(bone)
            if "eye" in plain and not re.search("brow|lid|lash|target|look|ik|ctrl|end|light|socket", plain) \
                    and figure.parent[bone] is not None:
                face.bones.append(bone)
        if not any(skin.looks for skin in face.skins) and len(face.bones) > 4:
            face.bones = []  # that is a face of many bones, not two eyes
    return face


def ready(rig: bpy.types.Object, *, speaks: bool) -> None:
    """Give the face of a character made here (``agent.hero``) what it needs to blink, and to speak, when it has not."""
    for obj in family(rig):
        if "agent_template" not in obj or not isinstance(obj.data, bpy.types.Mesh) or obj.data.library is not None:
            continue
        have = {block.name for block in obj.data.shape_keys.key_blocks} if obj.data.shape_keys is not None else set[str]()
        need = ["eyeBlinkLeft", "eyeBlinkRight"]
        if speaks:
            need += dict.fromkeys(shape for weights in lips.ARKIT_VISEMES.values() for shape in weights)
        need = [shape for shape in need if shape not in have]
        if need:
            with contextlib.suppress(ValueError):  # it has been reshaped beyond that
                _ = add_arkit_shapes(obj, only=need)


def _above(figure: Figure, bone: str) -> set[str]:
    out: set[str] = set()
    above = figure.parent[bone]
    while above is not None:
        out.add(above)
        above = figure.parent.get(above)
    return out


def blink_times(seconds: float, turns: Sequence[float], seed: int, *, every: float = 3.6, busy: Sequence[tuple[float, float]] = ()
                ) -> list[float]:
    """
    When somebody blinks: now and then, and as they look somewhere else.

    :param turns: Seconds at which the eyes jump far.
    :param busy: Spans in which they blink more: when they speak.
    """
    chance = np.random.default_rng([seed, 23])
    times = [turn for turn in turns if 0.1 < turn < seconds and chance.uniform() < 0.7]
    now = float(chance.uniform(0.4, 2.0))
    while now < seconds:
        if all(abs(now - other) > 0.7 for other in times):
            times.append(now)
            if chance.uniform() < 0.12:
                times.append(now + 0.32)  # twice
        fast = any(first <= now <= last for first, last in busy)
        now += float(np.clip(chance.gamma(4.0, (0.7 if fast else 1.0) * every / 4.0), 0.9, 9.0))
    return sorted(one for one in times if one + _OPEN < seconds)


def write(rig: bpy.types.Object, face: Face, looks: tuple[Floats, Floats], blinks: Sequence[float],
          track: Sequence[Mapping[str, Any]], start: int, fps: float) -> None:
    """
    Key a face from the frame ``start``.

    :param looks: How the eyes stand for each frame, -1 to 1: to their left, and up.
    :param blinks: Seconds at which the eyes are shut.
    :param track: What the mouth does (``agent.lipsync``), in seconds.
    """
    count = len(looks[0])
    frames = np.arange(start, start + count, dtype=np.float64)
    x, y = looks
    shut = np.zeros(count)
    time = np.arange(count) / fps
    for blink in blinks:
        into = np.clip((time - (blink - _SHUT)) / _SHUT, 0.0, 1.0)
        out = np.clip(((blink + _OPEN) - time) / _OPEN, 0.0, 1.0)
        # Shut for a frame at least, whatever the frames fall on.
        near = np.abs(time - blink) <= 0.51 / fps
        shut = np.maximum(shut, np.where(near, 1.0, np.minimum(into, out)))
    for eye in face.eyes:
        action, slot = take(eye, f"{eye.name} looks")
        bag = _pose.channelbag(action, slot, create=True)
        for name, values in (("look_x", x), ("look_y", y)):
            _reduced(bag, f'["{name}"]', frames, values, 0.012)
        remember(eye, bag)
    for skin in face.skins:
        if not (skin.blinks or (skin.looks and not face.eyes) or (track and skin.mouth is not None)):
            continue
        action, slot = take(skin.keys, f"{rig.name} face")
        bag = _pose.channelbag(action, slot, create=True)
        spoken: set[str] = set()
        if track and skin.mouth is not None:
            for shape, (when, values) in lips.weights(track, skin.mouth, start, fps).items():
                curve(bag, _value(shape), 0, "", when, values)
                spoken.add(shape)
        # Looking down takes the lids along a little.
        for shape in skin.blinks:
            if shape not in spoken:
                _reduced(bag, _value(shape), frames, np.maximum(shut, 0.22 * np.clip(-y, 0.0, 1.0)), 0.01)
        if skin.looks and not face.eyes:
            left_out, left_in, left_up, left_down, right_in, right_out, right_up, right_down = skin.looks
            for shape, values in ((left_out, x), (left_in, -x), (right_in, x), (right_out, -x), (left_up, y), (right_up, y),
                                  (left_down, -y), (right_down, -y)):
                if shape not in spoken:
                    _reduced(bag, _value(shape), frames, np.clip(values, 0.0, 1.0), 0.012)
        remember(skin.keys, bag)


def eye_turns(looks: tuple[Floats, Floats]) -> Floats:
    """The turns of eyes that are bones, from how the head is turned."""
    x, y = looks
    return posture(EYES[0] * x, -EYES[1] * y, np.zeros(len(x)))


def _value(shape: str) -> str:
    return f'key_blocks["{bpy.utils.escape_identifier(shape)}"].value'


def _reduced(bag: Any, path: str, frames: Floats, values: Floats, off: float) -> None:
    """A curve with only the keys it needs to stay within ``off`` of ``values``."""
    kept = lips.reduced(values, off)
    curve(bag, path, 0, "", frames[kept], values[kept])


def jumps(looks: tuple[Floats, Floats], heading: Floats, fps: float) -> list[float]:
    """Seconds at which somebody's look goes far to one side."""
    x = heading + EYES[0] * looks[0]
    step = max(1, round(0.15 * fps))
    if len(x) <= step:
        return []
    far = np.abs(x[step:] - x[:-step])
    out: list[float] = []
    for row in np.flatnonzero(far > 22.0):
        when = (row + step / 2.0) / fps
        if not out or when - out[-1] > 1.2:
            out.append(when)
    return out
