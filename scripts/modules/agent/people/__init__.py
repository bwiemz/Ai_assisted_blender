# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
People who do things: walk somewhere, sit down on a chair, pick a cup up and put it down, wave at someone, look at what
goes by. For any character with a human skeleton, in any scene::

    from agent import people

    people.do("Anna_rig", "SIT", "Armchair")
    people.do("Anna_rig", "WAVE", "Ben_rig")
    people.script("Ben_rig", [{"do": "PICK_UP", "target": "Mug"}, {"do": "PUT_DOWN", "at": (2.0, 1.0, 0.75)}])

Each person has a list of steps, done one after another or together. The way is found round what is in it, up stairs
and through doors, which are opened; a chair is pulled out from its table; what is carried goes along. The whole
movement is worked out from the list each time it changes and written as plain keys, so it plays, renders and exports as
any animation does. A step that cannot be done is left out, and says why.
"""

from __future__ import annotations

__all__ = ("STEPS", "change", "clear", "describe", "do", "everyone", "film", "keep", "person_of", "remove", "script", "talk",
           "update", "voice")

import uuid
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import bpy

from .._doings import STEPS
from .._numbers import number, shown, whole
from .._result import returns
from .._settings import Value, checked
from ..schema import suggest
from ..speech._choice import chosen
from . import _film, _perform, _steps, _talk
from ._perform import everyone, person_of
from ._steps import Did, Record

_STEP = ("do", "label", "target", "at", "together", "settings", "after", "frames", "problem")


def _object(value: object, what: str) -> bpy.types.Object:
    if isinstance(value, bpy.types.Object):
        return value
    if not isinstance(value, str):
        raise TypeError(f"{what} must be an object or its name, not {shown(value)}")
    scene = bpy.context.scene
    found = scene.objects.get(value) if scene is not None else None
    if found is None:
        raise ValueError(f"{what}: no object {value!r} in the scene"
                         f"{suggest(value, [obj.name for obj in scene.objects] if scene is not None else [])}")
    return found


def _person(value: object) -> bpy.types.Object:
    obj = _object(value, "person")
    rig = person_of(obj)
    if rig is None:
        have = [one.name for one in everyone()]
        raise ValueError(f"{obj.name!r} is no person: it has no skeleton of a human shape"
                         + (f"; people here: {', '.join(have)}" if have else "; agent.rig gives a character one"))
    return rig


def _place(value: object) -> tuple[float, float, float]:
    if isinstance(value, str | bytes) or not isinstance(value, Sequence) or len(value) != 3:
        raise TypeError(f"at must be a place (x, y, z), not {shown(value)}")
    x, y, z = (number(v, f"at[{k}]") for k, v in enumerate(value))
    return x, y, z


def _values(kind: str, given: Mapping[str, Any] | None, before: Mapping[str, Value] | None = None) -> dict[str, Value]:
    """A step's settings: those given, those it had, and the usual ones."""
    settings = {setting.key: setting for setting in STEPS[kind].settings}
    if given is not None and not isinstance(cast(object, given), Mapping):
        raise TypeError(f"settings must be a dict, not {shown(given)}")
    unknown = [key for key in given or {} if key not in settings]
    if unknown:
        raise ValueError(f"{kind} has no setting {unknown[0]!r}{suggest(unknown[0], settings)}; "
                         + (f"it has {', '.join(settings)}" if settings else "it has none"))
    out: dict[str, Value] = {}
    for key, setting in settings.items():
        if given is not None and key in given:
            out[key] = checked(kind, setting, given[key])
        else:
            out[key] = setting.default if before is None or key not in before else before[key]
    return out


def _step(rig: bpy.types.Object, what: object, target: object, at: object, together: object,
          settings: Mapping[str, Any] | None) -> Did:
    """A step from what a caller says, checked."""
    if not isinstance(what, str) or what not in STEPS:
        raise ValueError(f"unknown step {shown(what)}{suggest(str(what), STEPS)}; one of {', '.join(STEPS)}")
    if not isinstance(together, bool):
        raise TypeError(f"together must be true or false, not {shown(together)}")
    step = STEPS[what]
    thing = None if target is None else _object(target, "target")
    place = None if at is None else _place(at)
    if step.target == "":
        if thing is not None or place is not None:
            raise ValueError(f"{what} is for nothing: leave target and at out")
    elif step.target == "THING":
        if thing is None:
            raise ValueError(f"{what} needs a target: the object")
    elif thing is None and place is None and step.target != "MAY":
        raise ValueError(f"{what} needs a target (an object) or at (a place)")
    if thing is not None:
        whose = person_of(thing)
        if whose == rig:
            raise ValueError(f"{thing.name!r} is a part of {rig.name!r}: nobody does that with themselves")
        thing = whose or thing
        if whose is not None and what in ("SIT", "PICK_UP", "PUT_DOWN"):
            raise ValueError(f"{what}: {thing.name!r} is a person")
    values = _values(what, settings)
    if what == "SAY":
        _heard_well(values)
        return Did(what, values, thing, place, together, key=uuid.uuid4().hex[:8])
    return Did(what, values, thing, place, together)


def _heard_well(values: Mapping[str, Value]) -> None:
    """:raises ValueError: When a line has nothing in it, or its voice does not speak its language."""
    if not str(values["text"]).strip() and not str(values["sound"]).strip():
        raise ValueError("SAY needs a text, or a sound file in which it is said: settings text and sound")
    if values["voice"] != "AUTO" and not str(values["sound"]).strip():
        language = str(values["language"])
        _ = chosen(values["voice"], language)


def _record(rig: bpy.types.Object) -> Record:
    record = _steps.read(rig)
    if record is not None:
        return record
    scene = bpy.context.scene
    return Record(1 if scene is None else scene.frame_start)


def _index(record: Record, step: object, arg: str = "step") -> int:
    if not record.steps:
        raise ValueError(f"{arg}: there are no steps yet")
    return whole(step, arg, low=0, high=len(record.steps) - 1)


def _result(rig: bpy.types.Object, also: Sequence[bpy.types.Object] = ()) -> dict[str, Any]:
    record = _record(rig)
    steps: list[dict[str, Any]] = []
    speakers = {step.key: other.name for other in everyone() if (theirs := _steps.read(other)) is not None
                for step in theirs.steps if step.key} if any(step.after for step in record.steps) else {}
    for step in record.steps:
        steps.append({"do": step.kind, "label": STEPS[step.kind].label, "target": None if step.thing is None else step.thing.name,
                      "at": None if step.at is None else [round(v, 3) for v in step.at], "together": step.together,
                      "settings": dict(step.values), "after": speakers.get(_talk.waited(step)),
                      "frames": [] if step.span is None else list(step.span), "problem": step.problem})
    return {"person": rig.name, "start": record.start, "end": record.end, "seconds": _perform.seconds(record.end - record.start + 1),
            "steps": steps, "moves": sorted({thing.name for thing, _first, _last in record.moved}),
            "problems": sum(bool(step["problem"]) for step in steps), "stale": bool(record.steps) and _perform.stale(rig, record),
            "also": [one.name for one in also if one != rig]}


def _done(rig: bpy.types.Object, record: Record) -> dict[str, Any]:
    if not record.steps:
        start = record.start
        also = _perform.clear(rig)
        record = Record(start, end=start)
        _steps.write(rig, record)
        return _result(rig, also)
    return _result(rig, _perform.perform((rig, record)))


_KEYS = ("person", "start", "end", "seconds", "steps", "moves", "problems", "stale", "also")


@returns(*_KEYS, nested={"steps": _STEP})
def describe(person: bpy.types.Object | str) -> dict[str, Any]:
    """
    What somebody does.

    :param person: Their skeleton, or anything that is a part of them, or its name.
    :return: The ``person``'s skeleton, the ``start`` and ``end`` frame, the ``seconds`` that takes, and the ``steps``:
        what they ``do``, its ``label``, the ``target`` and the place ``at``, whether ``together`` with the step before,
        the ``settings``, who it comes ``after`` (a line that answers somebody), the ``frames`` it takes, and
        the ``problem`` when it cannot be done (else empty). ``moves``: the things they move. ``problems``: how many steps cannot be done. ``stale``: they or a thing in the steps have been
        moved since; ``update`` makes the movement anew. ``also``: who else was made anew because of it.
    :raises ValueError: When it is no person.
    """
    return _result(_person(person))


@returns(*_KEYS, nested={"steps": _STEP})
def do(person: bpy.types.Object | str, what: str, target: bpy.types.Object | str | None = None, *,
       at: Sequence[float] | None = None, together: bool = False, settings: Mapping[str, Any] | None = None,
       before: int | None = None) -> dict[str, Any]:
    """
    Have somebody do something more, after what they do already.

    :param person: Their skeleton, or anything that is a part of them, or its name.
    :param what: One of ``STEPS``.
    :param target: The thing or the person it is for.
    :param at: The place in the world it is for: on the floor to go to, on the table to put something down.
    :param together: Begin with the step before it, not after it: wave while walking.
    :param settings: Each step has its own: ``pace`` (STROLL, WALK, HURRY, RUN), ``seconds``, ``hand`` and so on.
    :param before: Put it before this step (counted from 0).
    :return: As ``describe``.
    :raises TypeError: For an argument of the wrong type.
    :raises ValueError: For an unknown step or setting, or one without what it is for.
    """
    rig = _person(person)
    record = _record(rig)
    step = _step(rig, what, target, at, together, settings)
    where = len(record.steps) if before is None else whole(before, "before", low=0, high=len(record.steps))
    if what == "SAY":
        step.after = _talk.answered(rig, step, everyone())
    record.steps.insert(where, step)
    return _done(rig, record)


@returns(*_KEYS, nested={"steps": _STEP})
def script(person: bpy.types.Object | str, steps: Sequence[Mapping[str, Any]], *, add: bool = False,
           start: int | None = None) -> dict[str, Any]:
    """
    Give somebody a whole list at once, in place of what they do.

    :param steps: Each ``{"do": …}`` with ``target``, ``at``, ``together`` and ``settings`` as ``do`` takes them.
    :param add: After what they do already, not in place of it.
    :param start: The frame it begins at (default the one it began at, or the scene's first).
    :return: As ``describe``.
    :raises TypeError: For an argument of the wrong type.
    :raises ValueError: For a step that is wrong, naming it. Nothing is changed then.
    """
    rig = _person(person)
    given = cast(object, steps)
    if isinstance(given, str | bytes) or not isinstance(given, Sequence):
        raise TypeError(f"steps must be a list, not {shown(steps)}")
    record = _record(rig)
    if start is not None:
        record.start = whole(start, "start", low=0, high=500_000)
    found: list[Did] = []
    for k, item in enumerate(given):
        if not isinstance(item, Mapping):
            raise TypeError(f"steps[{k}] must be a dict, not {shown(item)}")
        entry = dict(cast("Mapping[str, Any]", item))
        what = entry.pop("do", None)
        unknown = [key for key in entry if key not in ("target", "at", "together", "settings")]
        if unknown:
            raise ValueError(f"steps[{k}]: unknown {unknown[0]!r}; it takes do, target, at, together and settings")
        try:
            found.append(_step(rig, what, entry.get("target"), entry.get("at"), entry.get("together", False), entry.get("settings")))
        except (TypeError, ValueError) as error:
            raise type(error)(f"steps[{k}]: {error}") from None
    for step in found:
        if step.kind == "SAY":
            step.after = _talk.answered(rig, step, everyone())
    record.steps = [*record.steps, *found] if add else found
    return _done(rig, record)


@returns(*_KEYS, nested={"steps": _STEP})
def change(person: bpy.types.Object | str, step: int, *, target: bpy.types.Object | str | None = None,
           at: Sequence[float] | None = None, together: bool | None = None, settings: Mapping[str, Any] | None = None,
           to: int | None = None) -> dict[str, Any]:
    """
    Change one step: what it is for, a setting, when it is done.

    :param step: Which one, counted from 0.
    :param to: Where in the list it goes.
    :return: As ``describe``.
    :raises TypeError: For an argument of the wrong type.
    :raises ValueError: For a step there is not, or what does not go with it.
    """
    rig = _person(person)
    record = _record(rig)
    index = _index(record, step)
    old = record.steps[index]
    given = target is not None or at is not None
    new = _step(rig, old.kind, target if given else old.thing, at if given else old.at, old.together if together is None else together,
                _values(old.kind, settings, old.values)) if given or not old.lost else old
    if new is not old:
        new.key, new.after, new.span, new.late = old.key, old.after, old.span, old.late
    if to is not None:
        where = _index(record, to, "to")
        del record.steps[index]
        record.steps.insert(where, new)
    else:
        record.steps[index] = new
    return _done(rig, record)


@returns(*_KEYS, nested={"steps": _STEP})
def remove(person: bpy.types.Object | str, step: int) -> dict[str, Any]:
    """
    Take a step out of somebody's list.

    :param step: Which one, counted from 0.
    :return: As ``describe``.
    :raises ValueError: For a step there is not.
    """
    rig = _person(person)
    record = _record(rig)
    del record.steps[_index(record, step)]
    return _done(rig, record)


@returns("people", "problems", "also")
def update(person: bpy.types.Object | str | None = None, *, start: int | None = None) -> dict[str, Any]:
    """
    Make the movement anew, after something in the scene was moved or changed. What was moved by somebody who has been
    deleted since is back where it was, and they are not heard any more.

    :param person: Whose; by itself everybody's.
    :param start: Have it begin at this frame.
    :return: The ``people`` with a list, how many ``problems`` their steps have, and who was made anew ``also``.
    :raises TypeError: For a ``start`` that is no whole number.
    :raises ValueError: When it is no person.
    """
    first = None if start is None else whole(start, "start", low=0, high=500_000)
    rigs = [_person(person)] if person is not None else everyone()
    lists = [(rig, record) for rig in rigs if (record := _steps.read(rig)) is not None and record.steps]
    for _rig, record in lists:
        record.start = record.start if first is None else first
    also = _perform.perform(*lists)
    rigs = [rig for rig, _record in lists]
    return {"people": [rig.name for rig in rigs],
            "problems": sum(bool(step.problem) for _rig, record in lists for step in record.steps),
            "also": [one.name for one in also if one not in rigs]}


@returns("person", "also")
def clear(person: bpy.types.Object | str) -> dict[str, Any]:
    """
    Take away all that somebody does. They and the things they moved are as before, and what they played before is back.

    :return: The ``person``, and who was made anew ``also`` because of it.
    :raises ValueError: When it is no person.
    """
    rig = _person(person)
    return {"person": rig.name, "also": [one.name for one in _perform.clear(rig) if one != rig]}


@returns("person", "action")
def keep(person: bpy.types.Object | str) -> dict[str, Any]:
    """
    Leave the movement as plain keys, to change them by hand: the list is gone, and nothing makes it anew.

    :return: The ``person`` and the ``action`` that has the keys.
    :raises ValueError: When it is no person, or does nothing.
    """
    rig = _person(person)
    record = _steps.read(rig)
    animation = rig.animation_data
    if record is None or not record.steps or animation is None or animation.action is None:
        raise ValueError(f"{rig.name!r} does nothing yet")
    _perform.keep(rig)
    return {"person": rig.name, "action": animation.action.name}


@returns("people", "lines", "start", "end", nested={"lines": ("person", "to", "text", "voice", "frames", "problem")})
def talk(lines: Sequence[Mapping[str, Any]], *, anew: bool = False) -> dict[str, Any]:
    """
    Have people talk with each other: every line begins when the one before is done, after all that who says it does already.

    The people look at who they speak to, and who they speak to looks at them; the lips, the eyes and the hands go along.

    :param lines: Each ``{"person": …, "text": …}``, with ``to`` (the person it is said to; by itself who spoke last)
        and any setting of the step SAY: ``sound`` (a recording), ``voice``, ``language``, ``speed``, ``gestures``.
    :param anew: These lines are in place of what the people in them say already, which comes after it otherwise.
    :return: The ``people``, and the ``lines`` as they are said: the ``person``, whom they speak ``to``, the ``text``, the
        ``voice``, the ``frames``, and the ``problem`` when there is one. The ``start`` and ``end`` frame of all.
    :raises TypeError: For an argument of the wrong type.
    :raises ValueError: For a line that is wrong, naming it. Nothing is changed then.
    """
    given = cast(object, lines)
    if isinstance(given, str | bytes) or not isinstance(given, Sequence) or not given:
        raise ValueError(f"lines must be a list of lines, not {shown(lines)}")
    known = [setting.key for setting in STEPS["SAY"].settings]
    said: list[tuple[bpy.types.Object, Did]] = []
    for k, item in enumerate(given):
        if not isinstance(item, Mapping):
            raise TypeError(f"lines[{k}] must be a dict, not {shown(item)}")
        entry = dict(cast("Mapping[str, Any]", item))
        try:
            rig = _person(entry.pop("person", None))
            to = entry.pop("to", None)
            unknown = [key for key in entry if key not in known]
            if unknown:
                raise ValueError(f"unknown {unknown[0]!r}; it takes person, to, {', '.join(known)}")
            if to is None:  # who spoke last, or else who speaks next
                to = next((other for other, _step in reversed(said) if other != rig), None)
            step = _step(rig, "SAY", to, None, False, entry)
        except (TypeError, ValueError) as error:
            raise type(error)(f"lines[{k}]: {error}") from None
        said.append((rig, step))
    records = {rig: _record(rig) for rig, _step in said}
    if anew:
        for record in records.values():
            record.steps = [step for step in record.steps if step.kind != "SAY"]
    for k, (rig, step) in enumerate(said):
        if step.thing is None:
            step.thing = next((other for other, _next in said[k + 1:] if other != rig), None)
        step.after = said[k - 1][1].key if k else _talk.answered(rig, step, everyone())
        records[rig].steps.append(step)
    _ = _perform.perform(*records.items())
    spans = [step.span for _rig, step in said if step.span is not None]
    return {"people": [rig.name for rig in records], "lines": [
        {"person": rig.name, "to": None if step.thing is None else step.thing.name, "text": step.values["text"],
         "voice": step.values["voice"] if step.values["voice"] != "AUTO" else rig.get(_talk.VOICE),
         "frames": [] if step.span is None else list(step.span), "problem": step.problem} for rig, step in said],
        "start": min((first for first, _last in spans), default=0), "end": max((last for _first, last in spans), default=0)}


@returns("path", "frames", "people")
def film(filepath: str, person: bpy.types.Object | str | Sequence[bpy.types.Object | str] | None = None, *,
         frames: Sequence[int] | None = None, count: int = 4, size: int = 480, samples: int = 16) -> dict[str, Any]:
    """
    Show what people do as one PNG: a few frames beside each other, each from where nothing is in the way, inside a room
    too. Look at this instead of guessing.

    :param filepath: Where to write it.
    :param person: Whose doings, or a list of people; by itself everybody's.
    :param frames: Which frames; by themselves those that show most of what they do.
    :param count: How many of those.
    :param size: The longer side of each, in pixels.
    :param samples: Cycles samples for each pixel.
    :return: The ``path``, the ``frames`` that are shown and the ``people`` they are about.
    :raises TypeError: For an argument of the wrong type.
    :raises ValueError: When it is no person, or nobody does anything.
    """
    who = everyone() if person is None else [
        _person(one) for one in ([person] if isinstance(person, bpy.types.Object | str) else person)]
    records = {rig: record for rig in who if (record := _steps.read(rig)) is not None and record.steps}
    if not records:
        raise ValueError("nobody does anything yet" if person is None else "they do nothing yet")
    many = whole(count, "count", low=1, high=12)
    if not filepath.strip():
        raise ValueError("filepath must name a file")
    shown_ = _film.telling(records, many) if frames is None else [
        whole(frame, f"frames[{k}]", low=0, high=1_000_000) for k, frame in enumerate(frames)]
    if not shown_:
        raise ValueError("none of the steps can be done: see their problems")
    path = Path(bpy.path.abspath(filepath))
    _film.strip(records, path, shown_, whole(size, "size", low=64, high=2048), whole(samples, "samples", low=1, high=4096))
    return {"path": str(path), "frames": shown_, "people": [rig.name for rig in records]}


@returns("person", "voice", "also")
def voice(person: bpy.types.Object | str, name: str | None = None) -> dict[str, Any]:
    """
    The voice somebody speaks with, and another one for them: what they say already is said anew.

    :param name: One of ``agent.speech.voices``, or ``AUTO`` for one that nobody else here has.
    :return: The ``person``, their ``voice`` (None before they have one), and who was made anew ``also``.
    :raises ValueError: When it is no person, or for an unknown voice.
    """
    rig = _person(person)
    also: list[bpy.types.Object] = []
    if name is not None:
        if name == "AUTO":
            rig.pop(_talk.VOICE, None)
            _ = _talk.voice_of(rig, everyone())
        else:
            rig[_talk.VOICE] = chosen(name, "AUTO")[0]
        record = _steps.read(rig)
        if record is not None and any(step.kind == "SAY" and step.values["voice"] == "AUTO" for step in record.steps):
            also = _perform.perform((rig, record))
    return {"person": rig.name, "voice": rig.get(_talk.VOICE), "also": [one.name for one in also if one != rig]}
