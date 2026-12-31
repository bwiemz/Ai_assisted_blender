# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Lines: something said, as a sound with what the mouth does and how loud it is. Each is kept in the .blend file, its sound
packed and the rest written on it, so that whoever opens the file elsewhere can go on without the speaker.
"""

from __future__ import annotations

__all__ = ("EACH", "Line", "guessed", "recorded", "spoken")

import contextlib
import hashlib
import json
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import bpy
import numpy as np
import numpy.typing as npt

from ..lipsync import phonemes, track_from_alignment, track_from_audio
from ._mouth import track as mouth_track
from ._program import ask

Floats = npt.NDArray[np.float64]

EACH = 0.02  # seconds from one loudness to the next
_LINE = "agent_line"  # on a sound: the line it is
_FORM = 2  # changes when lines are kept another way


@dataclass
class Line:
    """Something that is said."""

    seconds: float
    #: What the mouth does (``agent.lipsync``).
    track: list[dict[str, Any]]
    #: How loud it is, 0 to 1, every ``EACH`` seconds.
    loud: list[float] = field(default_factory=list[float])
    sound: bpy.types.Sound | None = None


def _known(key: str) -> Line | None:
    """A line that the file has already."""
    for sound in bpy.data.sounds:
        text = sound.get(_LINE)
        if not isinstance(text, str) or f'"{key}"' not in text:
            continue
        with contextlib.suppress(ValueError, KeyError, TypeError):
            held = json.loads(text)
            if held["key"] == key:
                return Line(float(held["seconds"]), [
                    {"start": start, "end": end, "viseme": viseme, "phoneme": phoneme}
                    for start, end, viseme, phoneme in held["track"]], [value / 99.0 for value in held["loud"]], sound)
    return None


def _gone(path: Path, text: str) -> Line | None:
    """A recording that the file has, but whose own file is not there any more."""
    for sound in bpy.data.sounds:
        with contextlib.suppress(ValueError, KeyError, TypeError):
            held = json.loads(sound.get(_LINE, ""))
            if held["from"] == [str(path), text]:
                return _known(held["key"])
    return None


def _kept(key: str, name: str, file: Path, track: list[dict[str, Any]], loud: Floats, seconds: float, text: str = "") -> Line:
    """Put a line into the file."""
    sound = bpy.data.sounds.load(str(file), check_existing=False)
    sound.name = name
    if sound.packed_file is None:
        sound.pack()
    louds = [round(99.0 * float(value)) for value in loud]
    sound[_LINE] = json.dumps({"key": key, "from": [str(file), text], "seconds": round(seconds, 4), "loud": louds, "track": [
        [round(float(one["start"]), 4), round(float(one["end"]), 4), one["viseme"], one["phoneme"]] for one in track]},
        ensure_ascii=False, separators=(",", ":"))
    return Line(seconds, track, [value / 99.0 for value in louds], sound)


def _name(text: str, fallback: str) -> str:
    words = " ".join(text.split())
    return (words[:40].rsplit(" ", 1)[0] if len(words) > 40 else words) or fallback


def _digest(*parts: object) -> str:
    return hashlib.sha256(json.dumps([_FORM, *parts], ensure_ascii=False).encode()).hexdigest()[:24]


def _loudness(samples: Floats, rate: float) -> Floats:
    """How loud it is over time, 0 to 1: 1 is as loud as it mostly gets."""
    wide = max(1, round(EACH * rate))
    count = max(1, -(-len(samples) // wide))
    padded = np.concatenate((samples, np.zeros(count * wide - len(samples))))
    loud = np.sqrt(np.mean(padded.reshape(count, wide) ** 2, axis=1))
    top = float(np.percentile(loud, 95.0))
    return np.clip(loud / top, 0.0, 1.0) if top > 0.0 else np.zeros(count)


def _samples(path: Path) -> tuple[Floats, float]:
    """A sound file's samples in one channel, and how many there are in a second."""
    import aud as _aud

    aud: Any = _aud  # its stubs know neither its sounds' data nor its error
    try:
        sound = aud.Sound(str(path))
        rate = float(sound.specs[0])
        data = np.asarray(sound.data(), dtype=np.float64)
    except aud.error as error:
        raise ValueError(f"{path.name} is no sound that can be read ({error})") from error
    if not len(data):
        raise ValueError(f"{path.name} is empty")
    return data.reshape(len(data), -1).mean(axis=1), rate


def spoken(text: str, voice: str, language: str, speed: float) -> Line:
    """
    A line in one of the speaker's voices.

    :param language: Its code.
    :raises RuntimeError: When it cannot be said; ``_program.Unready`` when there is no speaker.
    """
    from agent_speaker import places

    key = _digest(text, voice, language, round(speed, 3))
    known = _known(key)
    if known is not None:
        return known
    file = places.spoken() / f"{key}.wav"
    beside = file.with_suffix(".json")
    try:
        said = json.loads(beside.read_text(encoding="utf-8")) if file.is_file() else None
    except (OSError, ValueError):
        said = None
    if said is None:
        said = ask("SAY", text=text, voice=voice.lower(), language=language, speed=speed, to=str(file))
        _ = beside.write_text(json.dumps({"sounds": said["sounds"], "seconds": said["seconds"]}, ensure_ascii=False),
                              encoding="utf-8")
    samples, rate = _samples(file)
    return _kept(key, _name(text, "Line"), file, mouth_track(said["sounds"]), _loudness(samples, rate), float(said["seconds"]))


def recorded(path: Path, text: str, voice: str, language: str) -> Line:
    """
    A line that somebody has recorded.

    :param text: What they say, when that is known: the lips go by it, if the speaker is there to lay it over the sound.
    :param voice: The one to lay over it: the nearer to theirs, the better.
    :raises ValueError: When it cannot be read.
    """
    from agent_speaker import places

    try:
        content = hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError as error:
        gone = _gone(path, text)
        if gone is not None:
            return gone
        raise ValueError(f"the sound file {str(path)!r} cannot be read ({error.strerror})") from error
    fits = bool(text.strip()) and _ready()
    key = _digest("own", content, text if fits else "", language if fits else "")
    known = _known(key)
    if known is not None:
        return known
    samples, rate = _samples(path)
    plain = places.spoken() / f"{key}.wav"
    plain.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(plain), "wb") as file:
        file.setnchannels(1)
        file.setsampwidth(2)
        file.setframerate(round(rate))
        file.writeframes((np.clip(samples, -1.0, 1.0) * 32767.0).astype("<i2").tobytes())
    track: list[dict[str, Any]] | None = None
    try:
        if fits:
            with contextlib.suppress(RuntimeError):  # then by ear
                track = mouth_track(ask("FIT", sound=str(plain), text=text, voice=voice.lower(),
                                                  language=language)["sounds"])
        if track is None:
            track = track_from_audio(plain)
    finally:
        plain.unlink(missing_ok=True)
    return _kept(key, _name(text, path.stem), path, track, _loudness(samples, rate), len(samples) / rate, text)


def _ready() -> bool:
    from agent_speaker.setup import SPEAKER

    return SPEAKER.check() is None


def guessed(text: str, speed: float) -> Line:
    """
    A line without a sound: the lips move as English is read, at an even pace.

    :raises ValueError: When there is nothing in it that can be said.
    """
    words: list[dict[str, Any]] = []
    now = 0.0
    for word in text.split():
        count = sum(len(one) for one in phonemes(word))
        if not count:
            continue
        length = max(0.18, 0.08 * count) / speed
        words.append({"word": word, "start": now, "end": now + length})
        now += length + (0.35 if word[-1] in ".!?…:;" else 0.18 if word[-1] == "," else 0.03) / speed
    if not words:
        raise ValueError("there is nothing in it that can be said")
    track = track_from_alignment(words)
    seconds = float(track[-1]["end"])
    times = (np.arange(max(1, round(seconds / EACH))) + 0.5) * EACH
    loud = np.zeros(len(times))
    for one in track:
        if one["viseme"] != "REST":
            loud[(times >= one["start"]) & (times < one["end"])] = 0.8 if one["viseme"] in ("AA", "E", "I", "O", "U") else 0.35
    return Line(seconds, track, loud.tolist())
