# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""Somebody's list of steps put into the scene: planned, keyed, and those who depend on it planned again."""

from __future__ import annotations

__all__ = ("clear", "everyone", "keep", "perform", "person_of", "stale", "tidy", "untidy")

import contextlib
from collections.abc import Mapping, Sequence
from typing import Any

import bpy
import numpy as np

from ..mocap import _pose, character
from ..speech._lines import Line
from ._face import blink_times, eye_turns, find, jumps, ready
from ._face import write as write_face
from ._figure import Figure
from ._follow import drifts, keys_of
from ._own import BEFORE, HELD, MOVES, give_back, own, remember, take
from ._plan import Heard, Plan, plan
from ._steps import RECORD, Record, forget, read, write
from ._talk import hush, line, pause, schedule, silence, sounds, unmark, waited
from ._ways import family
from ._world import (
    KEPT,
    REST,
    adopt,
    moved_by_hand,
    put_back,
    release,
    rest_of,
    spare,
    strays,
    write_tracks,
)

Track = tuple[int, int, list[list[float]]]

_AFTER = 20.0  # seconds that somebody goes on breathing for after their last step
_SPARE = 4.0
_LONGER = "agent_people_longer"  # on the scene: its last frame before people needed more, and what that made it


def _scene() -> bpy.types.Scene:
    scene = bpy.context.scene
    if scene is None:
        raise RuntimeError("there is no scene")
    return scene


def _human(rig: bpy.types.Object) -> bool:
    try:
        _ = character.characterize(rig)
    except ValueError:
        return False
    return True


def everyone() -> list[bpy.types.Object]:
    """The skeletons of all people in the scene."""
    return [obj for obj in _scene().objects if obj.type == 'ARMATURE' and (RECORD in obj or _human(obj))]


def person_of(obj: bpy.types.Object) -> bpy.types.Object | None:
    """The skeleton of the person something is a part of: their skin, their hair, an eye."""
    seen: set[bpy.types.Object] = set()
    now: bpy.types.Object | None = obj
    while now is not None and now not in seen:
        seen.add(now)
        if now.type == 'ARMATURE':
            return now if RECORD in now or _human(now) else None
        rig = next((modifier.object for modifier in now.modifiers
                    if isinstance(modifier, bpy.types.ArmatureModifier) and modifier.object is not None), None)
        now = rig if rig is not None else now.parent
    return None


def _elsewhere(thing: bpy.types.Object) -> bool:
    """Whether a thing is somewhere else in every frame: it moves by itself, or hangs on what people move."""
    lead = thing.parent
    while lead is not None and REST not in lead:
        lead = lead.parent
    return lead is not None or drifts(thing)


def _matrices(rig: bpy.types.Object, record: Record) -> list[list[float]]:
    """Where they and the things in their steps are, when nobody has moved them."""
    things = [rig, *dict.fromkeys(step.thing for step in record.steps if step.thing is not None)]
    out: list[list[float]] = []
    for thing in things:
        if REST not in thing and thing != rig and _elsewhere(thing):
            out.append(keys_of(thing))
            continue
        matrix = rest_of(thing) if REST in thing else thing.matrix_world
        out.append([round(float(value), 4) for row in matrix for value in row])
    return out


def stale(rig: bpy.types.Object, record: Record) -> bool:
    """Whether they, or a thing in their steps, have been moved since their movement was made."""
    now = _matrices(rig, record)
    if len(now) != len(record.seen) or any(len(a) != len(b) or max((abs(x - y) for x, y in zip(a, b, strict=True)), default=0.0) > 2e-3
                                            for a, b in zip(now, record.seen, strict=True)):
        return True
    return any(moved_by_hand(thing) for thing, _first, _last in record.moved)


def _needs(record: Record, other: bpy.types.Object | None, things: set[bpy.types.Object]) -> bool:
    """Whether what is done here goes by where ``other`` is, or by things that were moved."""
    used = {step.thing for step in record.steps} | {thing for thing, _first, _last in record.moved}
    return other in used or bool(things & used)


def _apart(a: Track, b: Track) -> bool:
    """Whether somebody's head is somewhere else than before, by more than makes a difference to who looks at it."""
    first, last = min(a[0], b[0]), max(one[0] + one[1] * (len(one[2]) - 1) for one in (a, b))
    if not a[2] or not b[2]:
        return bool(a[2]) != bool(b[2])
    frames = np.arange(first, last + 1, 4)
    places = [np.stack([np.interp(frames, one[0] + one[1] * np.arange(len(one[2])), column) for column in np.array(one[2]).T])
              for one in (a, b)]
    return float(np.abs(places[0] - places[1]).max()) > 0.04


def _heard(rig: bpy.types.Object, records: Mapping[bpy.types.Object, Record], times: Mapping[str, tuple[int, int]]) -> list[Heard]:
    """Who speaks to somebody, and when."""
    return [(other, *times[step.key]) for other, record in records.items() if other != rig
            for step in record.steps if step.kind == "SAY" and step.thing == rig and step.key in times]


def _basis(rig: bpy.types.Object, record: Record, records: Mapping[bpy.types.Object, Record], times: Mapping[str, tuple[int, int]]
           ) -> list[list[int]]:
    """What others say that somebody's movement goes by, to see when that has changed."""
    return [[-1 if (key := waited(step)) not in times else times[key][1] for step in record.steps if step.kind == "SAY"],
            *([first, last] for _other, first, last in _heard(rig, records, times))]


def perform(*changed: tuple[bpy.types.Object, Record]) -> list[bpy.types.Object]:
    """
    Plan and key what people do, and then whoever it matters to.

    :param changed: Those whose lists are new, with these.
    :return: Everybody whose movement was made again.
    :raises ValueError: When a skeleton has no human shape.
    """
    for rig, record in changed:
        write(rig, record)
    out = _settle([rig for rig, _record in changed], dict(changed))
    _fit(_scene())
    _show()
    return out


def _settle(queue: list[bpy.types.Object], known: Mapping[bpy.types.Object, Record]) -> list[bpy.types.Object]:
    """Plan who is in the queue, and all to whom that makes a difference, until there is nobody."""
    scene = _scene()
    fps = scene.render.fps / scene.render.fps_base
    freed = tidy()
    people = everyone()
    people += [rig for rig in queue if rig not in people]
    records = {rig: record for rig in people if (record := known.get(rig) or read(rig)) is not None and record.steps}
    for rig in queue:
        for step in records[rig].steps if rig in records else ():
            if step.kind == "SAY":  # how long it takes, before anybody is planned who waits for it
                with contextlib.suppress(ValueError):
                    step.line, _problem = line(rig, step, people)
    done: dict[bpy.types.Object, int] = {}
    queue = [rig for rig in queue if rig in records]
    queue += [rig for rig, theirs in records.items() if rig not in queue and _needs(theirs, None, freed)]
    while queue:
        times = schedule(records, fps)
        # Who begins to speak first is planned first.
        queue.sort(key=lambda rig: min((times[step.key][0] for step in records[rig].steps if step.key in times), default=0))
        now = queue.pop(0)
        record = records[now]
        before = [(thing.name, first, last) for thing, first, last in record.moved]
        track = record.track
        things = _one(now, records, people, times, fps)
        done[now] = done.get(now, 0) + 1
        moved = [(thing.name, first, last) for thing, first, last in record.moved] != before
        elsewhere = _apart(track, record.track)
        times = schedule(records, fps)
        for other, theirs in records.items():
            if other == now or other in queue or done.get(other, 0) > 3:
                continue
            again = done.get(other, 0) < 2 and (
                ((elsewhere or moved) and _needs(theirs, now, things))
                # What was moved another way may stand in anybody's way later on.
                or (moved and theirs.end > min((first for _t, first, _l in record.moved), default=0))
                or (elsewhere and any(one[0] == now for one in _heard(other, records, times))))
            if again or theirs.heard != _basis(other, theirs, records, times) or theirs.last < _until(theirs, records) - fps:
                queue.append(other)
    return list(done)


def _until(record: Record, records: Mapping[bpy.types.Object, Record]) -> int:
    """How long somebody goes on breathing: as long as the scene does, but not for ever."""
    scene = _scene()
    everybody = max(one.end for one in records.values())
    return min(max(everybody, _usual(scene)), record.end + round(_AFTER * scene.render.fps / scene.render.fps_base))


def _show() -> None:
    """Show everything as it is at the scene's frame now."""
    scene = _scene()
    scene.frame_set(scene.frame_current, subframe=scene.frame_subframe)


def _claimed() -> dict[bpy.types.Object, list[tuple[int, int]]]:
    """All that somebody with a list moves, and when."""
    out: dict[bpy.types.Object, list[tuple[int, int]]] = {}
    for obj in {obj for scene in bpy.data.scenes for obj in scene.objects if RECORD in obj}:
        record = read(obj)
        for thing, first, last in record.moved if record is not None else ():
            out.setdefault(thing, []).append((first, last))
    return out


def untidy() -> bool:
    """Whether something is still moved by somebody who has been deleted."""
    return bool(strays(_claimed()))


def tidy() -> set[bpy.types.Object]:
    """What somebody moved who has been deleted is back where it was, and they are not heard any more. Which things."""
    hush(_scene())
    return put_back(_claimed())


def _one(rig: bpy.types.Object, records: Mapping[bpy.types.Object, Record], people: list[bpy.types.Object],
         times: Mapping[str, tuple[int, int]], fps: float) -> set[bpy.types.Object]:
    """Plan and key one person; the things that they moved before or move now."""
    scene, record = _scene(), records[rig]
    figure = Figure(rig)
    things = {thing for thing, _first, _last in record.moved}
    for thing in things:
        adopt(thing)
    release(record.moved)
    bpy.context.view_layer.update()
    record.heard = _basis(rig, record, records, times)
    waits = {key: end + pause(fps) for key, (_begin, end) in times.items()}
    # A little longer than now, so that the next line does not make everybody anew.
    longest = max((end for _begin, end in times.values()), default=0) + round(_SPARE * fps)
    until = max(longest, _usual(scene), *(one.end for one in records.values()))
    made = plan(figure, record.steps, record.start, people, fps, waits, _heard(rig, records, times), until, _AFTER)
    _body(rig, made, fps)
    sounds(scene, rig, [(made.start + round(begin * fps), one) for begin, one in made.said])
    write_tracks(made.tracks)
    record.moved = [(track.thing, track.start, track.end) for track in made.tracks]
    record.track = (made.start, made.every, made.head)
    record.end, record.last = made.end, made.last
    record.seen = _matrices(rig, record)
    write(rig, record)
    return things | {track.thing for track in made.tracks}


def _body(rig: bpy.types.Object, made: Plan, fps: float) -> None:
    """Key the skeleton and the face."""
    action, slot = take(rig, f"{rig.name} acts")
    ready(rig, speaks=bool(made.said))
    face = find(rig, made.figure)
    looks = made.looks.x, made.looks.y
    made.figure.write(made.solved, action, slot, made.start, face.bones, eye_turns(looks) if face.bones else None)
    remember(rig, _pose.channelbag(action, slot))
    seed = sum(rig.name.encode())
    busy = [(begin, begin + one.seconds) for begin, one in made.said]
    blinks = blink_times(len(made.part) / fps, jumps(looks, made.part.heading, fps), seed, busy=busy)
    write_face(rig, face, looks, blinks, _mouth(made.said, len(made.part) / fps), made.start, fps)


def _mouth(said: Sequence[tuple[float, Line]], seconds: float) -> list[dict[str, Any]]:
    """What the mouth does all the while: shut between the lines."""
    out: list[dict[str, Any]] = []
    now = 0.0
    for begin, one in sorted(said, key=lambda pair: pair[0]):
        begin = max(begin, now)  # who says two things at once says one after the other
        if begin > now:
            out.append({"start": now, "end": begin, "viseme": "REST", "phoneme": ""})
        out += [{**entry, "start": begin + float(entry["start"]), "end": begin + float(entry["end"])} for entry in one.track]
        now = begin + one.seconds
    if out and seconds > now:
        out.append({"start": float(out[-1]["end"]), "end": seconds, "viseme": "REST", "phoneme": ""})
    return out


def _usual(scene: bpy.types.Scene) -> int:
    """The scene's last frame, as it is without the people."""
    kept = scene.get(_LONGER)
    return int(kept[0]) if kept is not None and int(kept[1]) == scene.frame_end else scene.frame_end


def _fit(scene: bpy.types.Scene) -> None:
    """Make the scene as long as the longest list needs, and as it was once that is not so any more."""
    was = _usual(scene)
    need = max((record.end for obj in scene.objects if (record := read(obj)) is not None and record.steps), default=0)
    if need > was:
        scene.frame_end = need
        scene[_LONGER] = [was, need]
    else:
        scene.frame_end = was
        if _LONGER in scene:
            del scene[_LONGER]


def _face_owners(rig: bpy.types.Object) -> list[bpy.types.Object | bpy.types.Key]:
    out: list[bpy.types.Object | bpy.types.Key] = []
    for obj in family(rig):
        if obj != rig and own(obj) is not None and "agent_eye" in obj:
            out.append(obj)
        if isinstance(obj.data, bpy.types.Mesh) and obj.data.shape_keys is not None and own(obj.data.shape_keys) is not None:
            out.append(obj.data.shape_keys)
    return out


def clear(rig: bpy.types.Object) -> list[bpy.types.Object]:
    """Take all they do away: they and what they moved are as before. Everybody else whose movement was made again."""
    record = read(rig)
    if record is None:
        forget(rig)
        return []
    for thing in {thing for thing, _first, _last in record.moved}:
        adopt(thing)
    release(record.moved)
    for owner in (rig, *_face_owners(rig)):
        give_back(owner)
    forget(rig)
    claimed = _claimed()
    for thing, _first, _last in record.moved:
        if thing not in claimed:
            _unmark(thing)  # what is left are keys somebody kept
    silence(_scene(), rig)
    bpy.context.view_layer.update()
    moved = {thing for thing, _first, _last in record.moved}
    others = {other: theirs for other in everyone() if (theirs := read(other)) is not None and theirs.steps}
    render = _scene().render
    times = schedule(others, render.fps / render.fps_base)
    again = _settle([other for other, theirs in others.items() if moved or _needs(theirs, rig, moved)
                     or theirs.heard != _basis(other, theirs, others, times)], others)
    _fit(_scene())
    _show()
    return again


def _unmark(owner: bpy.types.Object | bpy.types.Key) -> None:
    """What moves something is the person's own from now on."""
    mine = own(owner)
    if mine is not None:
        del mine[0][MOVES]
    for key in (BEFORE, HELD, KEPT, REST):
        if key in owner:
            del owner[key]


def keep(rig: bpy.types.Object) -> None:
    """Leave the movement as plain keys, to go on with by hand: the list is gone, and nothing is made again."""
    record = read(rig)
    if record is None:
        return
    forget(rig)
    claimed = _claimed()
    owners: list[bpy.types.Object | bpy.types.Key] = [rig, *_face_owners(rig)]
    owners += [thing for thing in {thing for thing, _first, _last in record.moved} if thing not in claimed]
    for owner in owners:
        _unmark(owner)
    for thing, first, last in record.moved:
        if thing in claimed:
            spare(thing, first, last)
    unmark(_scene(), rig)


def seconds(frames: int) -> float:
    """So many frames of the scene in seconds."""
    render = _scene().render
    return round(float(np.float64(frames) * render.fps_base / render.fps), 3)
