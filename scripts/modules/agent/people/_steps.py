# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
The list of what somebody does (``agent._doings`` has what there is to do), as it is kept on their skeleton.

The list is a JSON text; the objects in it are kept beside it as pointers, so that they stay the same ones
when they are renamed, and are gone when they are deleted.
"""

from __future__ import annotations

__all__ = ("RECORD", "Did", "Record", "forget", "read", "there", "write")

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, cast

import bpy

from .._doings import STEPS
from .._settings import Value
from ..speech._lines import Line

RECORD = "agent_people"
_THING = "agent_people_thing_"


@dataclass
class Did:
    """A step in somebody's list."""

    kind: str
    values: dict[str, Value]
    #: The thing it is for, or the place in the world, or both: a place on a thing.
    thing: bpy.types.Object | None = None
    at: tuple[float, float, float] | None = None
    #: It is done together with the step before it.
    together: bool = False
    #: It was for a thing that has been deleted.
    lost: bool = False
    #: For something that is said: what it is known by, and what is said before it by somebody else.
    key: str = ""
    after: str = ""
    #: What came of it: what stood in its way, or nothing; its first and last frame; and how many frames it began later
    #: than it could have.
    problem: str = ""
    span: tuple[int, int] | None = None
    late: int = 0
    #: What is heard, once that is known.
    line: Line | None = None


@dataclass
class Record:
    """What somebody does."""

    start: int = 1
    steps: list[Did] = field(default_factory=list[Did])
    #: What was moved: each thing with the first and the last frame of the keys.
    moved: list[tuple[bpy.types.Object, int, int]] = field(default_factory=list[tuple[bpy.types.Object, int, int]])
    #: Where the head is over time: the first frame, the frames between, and the places.
    track: tuple[int, int, list[list[float]]] = (1, 1, [])
    #: The last frame of the steps, and of the movement, which goes on breathing after them.
    end: int = 1
    last: int = 1
    #: What others say that this was planned by.
    heard: list[list[int]] = field(default_factory=list[list[int]])
    #: Where they and the things in the steps were when this was planned: their matrices' numbers.
    seen: list[list[float]] = field(default_factory=list[list[float]])


def there(obj: bpy.types.Object) -> bool:
    """Whether a thing is in a scene. One that was deleted stays in the file as long as something points to it."""
    if any(obj.name in scene.objects and scene.objects[obj.name] == obj for scene in bpy.data.scenes):
        return True
    return obj.library is not None and bool(obj.users_scene)  # another one here may have its name


def _pointer(rig: bpy.types.Object, index: object) -> bpy.types.Object | None:
    found = rig.get(f"{_THING}{index}") if isinstance(index, int) else None
    return found if isinstance(found, bpy.types.Object) and there(found) else None


def read(rig: bpy.types.Object) -> Record | None:
    """What a skeleton's list says; None when it has none, or not one that can be read."""
    text = rig.get(RECORD)
    if not isinstance(text, str):
        return None
    try:
        data = cast("dict[str, Any]", json.loads(text))
        steps: list[Did] = []
        for item in data["steps"]:
            thing = _pointer(rig, item.get("thing"))
            span = item.get("span")
            gone = item.get("thing") is not None and thing is None and item["do"] != "SAY"  # that is said all the same
            steps.append(Did(str(item["do"]), dict(item["values"]), thing, tuple(item["at"]) if item.get("at") else None,
                             bool(item.get("together")), gone, str(item.get("key", "")),
                             str(item.get("after", "")), str(item.get("problem", "")),
                             None if span is None else (int(span[0]), int(span[1])), int(item.get("late", 0))))
        moved = [(thing, int(first), int(last)) for index, first, last in data.get("moved", ())
                 if (thing := _pointer(rig, index)) is not None]
        track: Any = data.get("track") or (1, 1, [])
        return Record(int(data["start"]), [step for step in steps if step.kind in STEPS], moved,
                      (int(track[0]), int(track[1]), track[2]), int(data.get("end", data["start"])),
                      int(data.get("last", 1)), data.get("heard", []), data.get("seen", []))
    except (ValueError, KeyError, TypeError, AttributeError):
        return None


def write(rig: bpy.types.Object, record: Record) -> None:
    """Keep a list on its skeleton."""
    things: list[bpy.types.Object] = []

    def index(thing: bpy.types.Object) -> int:
        if thing not in things:
            things.append(thing)
        return things.index(thing)

    steps: list[Mapping[str, Any]] = [
        {"do": step.kind, "values": step.values, "together": step.together,
         **({"thing": index(step.thing)} if step.thing is not None else {"thing": -1} if step.lost else {}),
         **({"at": [round(v, 5) for v in step.at]} if step.at is not None else {}),
         **{name: value for name in ("key", "after", "problem", "span", "late") if (value := getattr(step, name))}}
        for step in record.steps]
    data = {"start": record.start, "steps": steps, "moved": [[index(thing), a, b] for thing, a, b in record.moved],
            "track": list(record.track), "end": record.end, "last": record.last, "heard": record.heard,
            "seen": record.seen}
    for key in [key for key in tuple(rig.keys()) if key.startswith(_THING)]:
        del rig[key]
    for k, thing in enumerate(things):
        rig[f"{_THING}{k}"] = thing
    rig[RECORD] = json.dumps(data, ensure_ascii=False, separators=(",", ":"))


def forget(rig: bpy.types.Object) -> None:
    """Take the list off its skeleton."""
    for key in [key for key in tuple(rig.keys()) if key == RECORD or key.startswith(_THING)]:
        del rig[key]
