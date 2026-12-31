# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""What a person can be told to do (``STEPS``): a table for ``agent.people`` and for its panel, which reads it as Blender starts."""

from __future__ import annotations

__all__ = ("STEPS", "Step")

from dataclasses import dataclass

from agent_speaker.voices import LANGUAGES, VOICES

from ._settings import Setting

_HANDS = ("AUTO", "LEFT", "RIGHT")


@dataclass(frozen=True)
class Step:
    """
    Something to do.

    :ivar label: What it is called for a person.
    :ivar target: What it is for: ``""`` nothing, ``PLACE`` a place or a thing, ``THING`` only a thing,
        ``LOOK`` what one may look at (a place, a thing or a person), ``MAY`` that or nothing.
    :ivar legs: It takes the legs, so only one at a time.
    """

    label: str
    note: str
    icon: str
    target: str = ""
    legs: bool = False
    settings: tuple[Setting, ...] = ()


_PACE = Setting("pace", "Pace", "WALK", choices=("STROLL", "WALK", "HURRY", "RUN"))
_HAND = Setting("hand", "Hand", "AUTO", choices=_HANDS)


def _seconds(default: float, note: str = "") -> Setting:
    return Setting("seconds", "Seconds", default, low=0.0, high=600.0, reach=20.0, note=note)


STEPS: dict[str, Step] = {
    "GO": Step("Go To", "Walk there, round what is in the way, through doors and up stairs", 'FORWARD', "PLACE", legs=True,
               settings=(_PACE,)),
    "SIT": Step("Sit On", "Go to a chair, a sofa, a bench or a bed and sit down on it", 'SNAP_FACE', "THING", legs=True,
                settings=(_PACE,)),
    "STAND": Step("Get Up", "Stand up from where they sit", 'TRIA_UP', legs=True),
    "TURN": Step("Turn To", "Turn on the spot to face something", 'FILE_REFRESH', "LOOK", legs=True),
    "LOOK": Step("Look At", "Turn the head and the eyes to something, and follow it when it moves", 'HIDE_OFF', "LOOK",
                 settings=(_seconds(0.0, "How long; 0 looks until they look at something else"),)),
    "WAVE": Step("Wave At", "Wave a hand at someone", 'VIEW_PAN', "MAY",
                 settings=(_seconds(2.2), _HAND)),
    "POINT": Step("Point At", "Point a finger at something", 'RESTRICT_SELECT_OFF', "LOOK", settings=(_seconds(2.0), _HAND)),
    "PICK_UP": Step("Pick Up", "Go to a thing and take it in the hand, or in both when it is large", 'TRIA_UP_BAR', "THING",
                    legs=True, settings=(_PACE, Setting("hand", "Hand", "AUTO", choices=(*_HANDS, "BOTH")))),
    "PUT_DOWN": Step("Put Down", "Carry what is in the hands to a place and put it down there", 'TRIA_DOWN_BAR', "PLACE",
                     legs=True, settings=(_PACE,)),
    "NOD": Step("Nod", "Nod the head", 'CHECKMARK', settings=(Setting("times", "Times", 2, low=1, high=20),)),
    "SHAKE": Step("Shake Head", "Shake the head", 'X', settings=(Setting("times", "Times", 2, low=1, high=20),)),
    "BOW": Step("Bow", "Bow, a little or deeply", 'TRIA_DOWN', settings=(Setting("depth", "Depth", 1.0, low=0.1, high=1.8),)),
    "SHRUG": Step("Shrug", "Shrug the shoulders", 'QUESTION'),
    "CHEER": Step("Cheer", "Throw both arms up", 'SOLO_ON', settings=(_seconds(2.2),)),
    "SAY": Step("Say", "Say something out loud: the lips, the eyes and the hands go with it", 'OUTLINER_OB_SPEAKER', "MAY", settings=(
        Setting("text", "Text", "", free="TEXT", note="What they say"),
        Setting("sound", "Recording", "", free="FILE", note="A sound file of a voice that says it, in place of one of the speaker's"),
        Setting("voice", "Voice", "AUTO", choices=("AUTO", *VOICES), note="AUTO is the person's own"),
        Setting("language", "Language", "AUTO", choices=("AUTO", *LANGUAGES.values()), note="AUTO is the voice's own"),
        Setting("speed", "Speed", 1.0, low=0.5, high=2.0),
        Setting("gestures", "Gestures", 1.0, low=0.0, high=1.5, note="How much the hands go along"),
        Setting("answers", "Let Them Finish", True, note="Wait until who spoke to them before is done"))),
    "CLAP": Step("Clap", "Clap the hands", 'PLAY_SOUND', settings=(_seconds(2.4),)),
    "WAIT": Step("Wait", "Stay as they are for a while", 'TIME', settings=(_seconds(1.0),)),
}
