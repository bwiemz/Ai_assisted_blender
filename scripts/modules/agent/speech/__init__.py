# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
Speech for typed lines, made on this computer, with what the lips do to it: ``say``. And one's own voice from the
microphone or a file: ``record``, ``recorded``. ``agent.people`` lets the people in a scene speak with it.

The voices are a program of their own (``agent_speaker``), which the person sets up once.
"""

from __future__ import annotations

__all__ = ("cancel", "record", "recorded", "recording", "sample", "say", "stop", "voices")

import time
from pathlib import Path
from typing import Any, cast

import bpy

from .._numbers import number, shown
from .._result import returns
from . import _lines, _program
from ._choice import chosen, fitting, language_of

_LONGEST = 5000  # characters of a line


def _text(value: object) -> str:
    if not isinstance(value, str):
        raise TypeError(f"text must be a string, not {shown(value)}")
    if not value.strip():
        raise ValueError("text is empty: there is nothing to say")
    if len(value) > _LONGEST:
        raise ValueError(f"text has {len(value)} characters; at most {_LONGEST} at once")
    return value


def _told(line: _lines.Line) -> dict[str, Any]:
    return {"sound": None if line.sound is None else line.sound.name, "seconds": round(line.seconds, 3), "track": line.track}


@returns("voices", "languages", "missing", nested={"voices": ("name", "woman", "sounds", "languages")})
def voices(language: str | None = None) -> dict[str, Any]:
    """
    The voices there are.

    :param language: Only those that speak it: its name or code.
    :return: ``voices``: each one's ``name``, whether it is a ``woman``'s, how it ``sounds`` (when that is known) and the
        ``languages`` it speaks, the one it is at home in first. ``languages``: all of them. ``missing``: why no voice can
        be heard yet, or None.
    :raises ValueError: For an unknown language.
    """
    from agent_speaker.setup import SPEAKER
    from agent_speaker.voices import LANGUAGES, VOICES, speaks

    only = None if language is None else language_of(language)
    found = [voice for voice in VOICES.values() if only is None or speaks(voice, only)]
    return {"voices": [{"name": voice.name, "woman": voice.woman, "sounds": voice.sounds, "languages": [
        LANGUAGES[voice.language], *(name for code, name in LANGUAGES.items() if code != voice.language and speaks(voice, code))]}
        for voice in found], "languages": list(LANGUAGES.values()), "missing": SPEAKER.check()}


@returns("sound", "seconds", "track")
def say(text: str, *, voice: str = "Eleanor", language: str = "AUTO", speed: float = 1.0) -> dict[str, Any]:
    """
    Speak a text. The same one again comes from what was kept.

    :param voice: One of ``voices``.
    :param language: Its name or code; ``AUTO`` is the one the voice is at home in.
    :param speed: 0.5 to 2.
    :return: The name of the ``sound`` (in ``bpy.data.sounds``, packed into the file), its ``seconds``, and the mouth's
        ``track`` for ``agent.lipsync.key``.
    :raises TypeError: For an argument of the wrong type.
    :raises ValueError: For an empty text, or an unknown voice or language.
    :raises RuntimeError: When the speaker is not set up, or cannot say it.
    """
    name, code = chosen(voice, language)
    return _told(_lines.spoken(_text(text), name, code, number(speed, "speed", low=0.5, high=2.0)))


@returns("file", "seconds")
def sample(voice: str, text: str = "") -> dict[str, Any]:
    """
    How a voice sounds, without anything of it in the .blend file.

    :param voice: One of ``voices``.
    :param text: What it says; by itself it greets, and says its name.
    :return: The sound ``file``, and its ``seconds``.
    :raises TypeError: For an argument of the wrong type.
    :raises ValueError: For an unknown voice.
    :raises RuntimeError: When the speaker is not set up, or cannot say it.
    """
    from agent_speaker import places
    from agent_speaker.voices import GREETINGS

    name, code = chosen(voice, "AUTO")
    file = places.spoken() / f"sample {name}.wav"
    said = _program.ask("SAY", text=_text(text or GREETINGS[code].format(name)), voice=name.lower(), language=code, speed=1.0,
                        to=str(file))
    return {"file": str(file), "seconds": round(float(said["seconds"]), 3)}


@returns("sound", "seconds", "track")
def recorded(path: str | Path, text: str = "", *, language: str = "English") -> dict[str, Any]:
    """
    A recording of a voice: what the lips do to it.

    :param path: A sound file of any usual kind.
    :param text: The words that are said in it. With them, and with the speaker set up, every sound gets its right shape;
        by ear only vowels, hisses and closed lips are told apart.
    :return: As ``say``.
    :raises TypeError: For a path that is none.
    :raises ValueError: For a file that is not there or cannot be read, or an unknown language.
    """
    if not isinstance(cast(object, path), str | Path):
        raise TypeError(f"path must be a file's path, not {shown(path)}")
    code = language_of(language)
    file = Path(bpy.path.abspath(str(path)))
    if not file.is_file():
        raise ValueError(f"there is no sound file {str(path)!r}")
    return _told(_lines.recorded(file, text, fitting(code), code))


# The microphone -----------------------------------------------------------------------------------

_number: int | None = None  # of what was asked for
_state: dict[str, Any] = {"state": "OFF", "level": 0.0, "seconds": 0.0, "file": None, "problem": ""}
_KEYS = ("state", "level", "seconds", "file", "problem")


@returns(*_KEYS)
def record() -> dict[str, Any]:
    """
    Open the microphone and record a voice. ``recording`` says how it goes on, ``stop`` ends it.

    :return: As ``recording``.
    :raises RuntimeError: When the speaker, which records too, is not set up.
    """
    global _number
    from agent_speaker import places

    cancel()
    file = places.spoken() / f"recorded {time.strftime('%Y-%m-%d %H.%M.%S')}.wav"
    _number = _program.tell("RECORD", to=str(file))
    _state.update(state="OPENING", level=0.0, seconds=0.0, file=None, problem="")
    return dict(_state)


@returns(*_KEYS)
def recording() -> dict[str, Any]:
    """
    How the recording goes on.

    :return: The ``state``: ``OFF``, ``OPENING`` (the microphone), ``RECORDING``, ``ENDING``, ``DONE`` or ``FAILED``. How
        loud it is now as ``level``, 0 to 1, the ``seconds`` so far, the ``file`` when it is done, and the ``problem``.
    """
    global _number
    while _number is not None:
        try:
            said = _program.hear(_number)
        except RuntimeError as error:
            _number = None
            _state.update(state="FAILED", problem=str(error))
            break
        if said is None:
            break
        if said["is"] == "RECORDING":
            _state.update(state="ENDING" if _state["state"] == "ENDING" else "RECORDING", level=said["level"], seconds=said["seconds"])
        else:
            _number = None
            if said["is"] == "RECORDED":
                _state.update(state="DONE", file=said["to"], seconds=said["seconds"], level=0.0)
            else:
                _state.update(state="FAILED" if said["is"] == "PROBLEM" else "OFF", problem=str(said.get("message", "")))
    return dict(_state)


@returns(*_KEYS)
def stop() -> dict[str, Any]:
    """
    That is all: end the recording. It is ``DONE`` a moment later.

    :return: As ``recording``.
    """
    if _number is not None and _state["state"] in ("OPENING", "RECORDING"):
        _ = _program.tell("DONE")
        _state["state"] = "ENDING"
    return recording()


def cancel() -> None:
    """Forget what is recorded just now."""
    global _number
    if _number is not None:
        _number = None
        _program.tell("DROP")
    _state.update(state="OFF", level=0.0, seconds=0.0, file=None, problem="")
