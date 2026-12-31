# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""What people say: in which voice, when, after whom, and the sounds of it in the scene."""

from __future__ import annotations

__all__ = ("VOICE", "answered", "hush", "line", "pause", "schedule", "silence", "sounds", "unmark", "voice_of", "waited")

import contextlib
import math
import uuid
from collections.abc import Collection, Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import bpy

from ..speech._choice import chosen, language_of
from ..speech._choice import other as other_voice
from ..speech._lines import Line, guessed, recorded, spoken
from ..speech._program import Unready
from ._steps import Did, Record, read

VOICE = "agent_voice"  # on a skeleton: the voice the person speaks with
_SAID = "agent_people_said"  # on a sound strip, and on a skeleton: whose it is
_MADE = "agent_people_sound"  # on a scene: what was changed for the first sound
_PAUSE = 0.25  # seconds before somebody answers
#: Voices for people who have none yet, so that they are told apart.
_ORDER = ("Eleanor", "Otis", "Serena", "Max", "Martha", "Danny", "Grace", "Vincent", "Iris", "Edith", "Diana")


def voice_of(rig: bpy.types.Object, people: Collection[bpy.types.Object]) -> str:
    """The voice of a person; who has none gets one that nobody else has."""
    from agent_speaker.voices import VOICES

    held = rig.get(VOICE)
    if isinstance(held, str) and held in VOICES:
        return held
    taken = [other.get(VOICE) for other in people if other != rig]
    found = min(_ORDER, key=lambda name: (taken.count(name), _ORDER.index(name)))
    rig[VOICE] = found
    return found


def line(rig: bpy.types.Object, step: Did, people: Collection[bpy.types.Object]) -> tuple[Line, str]:
    """
    What is heard when somebody says a step, and what is wrong with it although it can be done.

    :raises ValueError: When it cannot be said.
    """
    from agent_speaker.voices import VOICES

    values = step.values
    text, sound = str(values["text"]).strip(), str(values["sound"]).strip()
    if not text and not sound:
        raise ValueError("there is nothing to say yet: it needs a text or a recording")
    voice = str(values["voice"])
    if voice == "AUTO":
        voice = voice_of(rig, people)
    else:
        rig[VOICE] = rig.get(VOICE, voice)  # the first one they speak with is theirs
    named = str(values["language"])
    code = VOICES[voice].language if named == "AUTO" else language_of(named)
    if sound:
        path = Path(bpy.path.abspath(sound))
        return recorded(path, text, other_voice(voice, code), code), ""
    if values["voice"] == "AUTO":
        voice = other_voice(voice, code)
    voice, code = chosen(voice, code)
    speed = float(str(values["speed"]))
    try:
        return spoken(text, voice, code, speed), ""
    except Unready as error:
        return guessed(text, speed), f"there is no sound to it: {error}"
    except RuntimeError as error:
        raise ValueError(str(error)) from error


def answered(rig: bpy.types.Object, step: Did, people: Collection[bpy.types.Object]) -> str:
    """The line that somebody new to say goes after: the last one of who they speak to, or of who spoke to them last."""
    best: tuple[int, str] = (-1, "")
    for other in people:
        record = read(other) if other != rig else None
        for one in record.steps if record is not None else ():
            if one.kind == "SAY" and one.span is not None and (other == step.thing or (step.thing is None and one.thing == rig)):
                best = max(best, (one.span[1], one.key))
    return best[1]


def schedule(records: Mapping[bpy.types.Object, Record], fps: float) -> dict[str, tuple[int, int]]:
    """
    When every line is said: its key, with its first and last frame. For who has been planned that is as it was; for a new
    line, and for all that waits for it, it is worked out from how long everything takes.
    """
    for waits in (True, False):  # two who wait for each other wait for nobody
        out: dict[str, tuple[int, int]] = {}
        for _round in range(2 + sum(step.kind == "SAY" for record in records.values() for step in record.steps)):
            before = dict(out)
            for record in records.values():
                now = begun = record.start
                for step in record.steps:
                    begin = begun if step.together else now
                    if waits and (after := out.get(waited(step))) is not None:
                        begin = max(begin, after[1] + pause(fps))
                    begin += step.late
                    if step.line is not None:
                        length = max(1, round(step.line.seconds * fps))
                    else:
                        length = 0 if step.span is None else step.span[1] - step.span[0]
                    end = begin + length
                    now, begun = max(now, end) if step.together else end, begin
                    if step.kind == "SAY" and length:
                        out[step.key] = (begin, end)
            if out == before:
                return out
    return out


def waited(step: Did) -> str:
    """The key of the line that a step waits for."""
    return step.after if step.kind == "SAY" and step.after and bool(step.values.get("answers", True)) else ""


def pause(fps: float) -> int:
    """Frames before somebody answers."""
    return round(_PAUSE * fps)


# Sounds in the scene ------------------------------------------------------------------------------


def _whose(rig: bpy.types.Object) -> str:
    """What marks a person's sounds. A copy of somebody gets a mark of its own."""
    held = rig.get(_SAID)
    if not isinstance(held, str) or any(other != rig and other.get(_SAID) == held for other in bpy.data.objects):
        held = uuid.uuid4().hex[:12]
        rig[_SAID] = held
    return held


def silence(scene: bpy.types.Scene, rig: bpy.types.Object) -> None:
    """Take a person's sounds out of the scene."""
    mark = rig.get(_SAID)
    if isinstance(mark, str):
        _take_out(scene, {mark})


def hush(scene: bpy.types.Scene) -> None:
    """Take the sounds out of the scene of people who have been deleted."""
    editor = scene.sequence_editor
    marks = {str(strip[_SAID]) for strip in editor.strips if _SAID in strip} if editor is not None else set[str]()
    if marks:
        _take_out(scene, marks - {str(obj[_SAID]) for one in bpy.data.scenes for obj in one.objects if _SAID in obj})


def _take_out(scene: bpy.types.Scene, marks: Collection[str]) -> None:
    """Take the sounds with these marks out of the scene, and what was made for them when none is left."""
    editor = scene.sequence_editor
    if editor is None:
        return
    for strip in [strip for strip in editor.strips if strip.get(_SAID) in marks]:
        editor.strips.remove(strip)
    made = scene.get(_MADE)
    if made is not None and not any(_SAID in strip for strip in editor.strips):
        if scene.sync_mode == 'AUDIO_SYNC':
            scene.sync_mode = cast(Any, str(made[0]))
        if int(made[1]) and not len(editor.strips):
            scene.sequence_editor_clear()
        del scene[_MADE]


def sounds(scene: bpy.types.Scene, rig: bpy.types.Object, said: Sequence[tuple[int, Line]]) -> None:
    """Put what a person says into the scene's sequencer, in place of what they said before."""
    said = [(frame, one) for frame, one in said if one.sound is not None]
    held = scene.get(_MADE)
    made = [scene.sync_mode, int(scene.sequence_editor is None)] if held is None else [str(held[0]), int(held[1])]
    silence(scene, rig)
    if not said:
        return
    scene[_MADE] = [str(made[0]), str(made[1])]
    if scene.sync_mode == 'NONE':
        scene.sync_mode = 'AUDIO_SYNC'  # or the picture is late where the scene is slow to draw
    editor, mark = scene.sequence_editor_create(), _whose(rig)
    fps = scene.render.fps / scene.render.fps_base
    for frame, one in said:
        sound = one.sound
        assert sound is not None
        end = frame + math.ceil(one.seconds * fps) + 1
        channel = 1
        while any(strip.channel == channel and strip.left_handle < end and strip.right_handle > frame for strip in editor.strips):
            channel += 1
        strip: Any = editor.strips.new_sound(sound.name, _file(sound), min(channel, 128), frame)
        if strip.sound != sound:
            other, strip.sound = strip.sound, sound
            if other is not None and other.users == 0:
                bpy.data.sounds.remove(other)
        strip[_SAID] = mark
        strip.show_waveform = True


def _file(sound: bpy.types.Sound) -> str:
    """The file of a sound; written out again when it is only in the .blend."""
    path = Path(bpy.path.abspath(sound.filepath, library=sound.library))
    if path.is_file() or sound.packed_file is None:
        return str(path)
    from agent_speaker import places

    beside = places.spoken() / "from files" / path.name
    beside.parent.mkdir(parents=True, exist_ok=True)
    data = bytes(sound.packed_file.data)
    with contextlib.suppress(OSError):
        if beside.is_file() and beside.read_bytes() == data:
            return str(beside)
    _ = beside.write_bytes(data)
    return str(beside)


def unmark(scene: bpy.types.Scene, rig: bpy.types.Object) -> None:
    """Leave a person's sounds as they are, as the user's own."""
    mark, editor = rig.get(_SAID), scene.sequence_editor
    if not isinstance(mark, str):
        return
    for strip in editor.strips if editor is not None else ():
        if strip.get(_SAID) == mark:
            del strip[_SAID]
    del rig[_SAID]
    if _MADE in scene and editor is not None and not any(_SAID in strip for strip in editor.strips):
        del scene[_MADE]
