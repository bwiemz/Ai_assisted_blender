# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""Voices and languages by name."""

from __future__ import annotations

__all__ = ("chosen", "fitting", "language_of", "other")

from .._numbers import shown
from ..schema import suggest


def language_of(value: object) -> str:
    """A language's code, from that or its name."""
    from agent_speaker.voices import LANGUAGES

    if isinstance(value, str):
        for code, name in LANGUAGES.items():
            if value.casefold() in (code, name.casefold()):
                return code
    raise ValueError(f"unknown language {shown(value)}{suggest(str(value), LANGUAGES.values())}; "
                     f"one of {', '.join(LANGUAGES.values())}")


def chosen(voice: object, language: object) -> tuple[str, str]:
    """
    A voice's name and a language's code, checked; ``"AUTO"`` is the language the voice is at home in.

    :raises ValueError: For one there is not, or a voice that does not speak the language.
    """
    from agent_speaker.voices import LANGUAGES, VOICES, speaks

    found = VOICES.get(voice.title()) if isinstance(voice, str) else None
    if found is None:
        raise ValueError(f"unknown voice {shown(voice)}{suggest(str(voice), VOICES)}; agent.speech.voices() lists them")
    code = found.language if language == "AUTO" else language_of(language)
    if not speaks(found, code):
        others = [one.name for one in VOICES.values() if speaks(one, code)]
        raise ValueError(f"{found.name} does not speak {LANGUAGES[code]}; {', '.join(others)} do")
    return found.name, code


def fitting(code: str) -> str:
    """A voice to lay over a recording in this language."""
    from agent_speaker.voices import VOICES

    return next(name for name, voice in VOICES.items() if voice.language == code)


def other(voice: str, code: str) -> str:
    """A voice that speaks this language: the given one, or the first of the same kind."""
    from agent_speaker.voices import VOICES, speaks

    if speaks(VOICES[voice], code):
        return voice
    able = [one for one in VOICES.values() if one.language == code]
    return next((one.name for one in able if one.woman == VOICES[voice].woman), able[0].name)
