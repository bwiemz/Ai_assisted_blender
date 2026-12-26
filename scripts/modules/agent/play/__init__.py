# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
Play the scene: walk about in it as in a small game, through Godot, the free game engine.

``start()`` makes a Godot project of the scene, kept in BlenderAgent's folder, and runs it. Walls and floors are solid,
doors open, small things that stand about can be pushed, picked up and thrown, and glass, crockery and whatever is
marked so breaks into the pieces ``agent.breaking`` cuts it into. The lamps, the sky and the materials are the scene's.
What a thing does follows from its name, shape and material; ``mark()`` says otherwise of any object.

The scene in Blender is not changed. ``start()`` again brings the game that runs up to date, with the player where they
are. For whoever cannot hold a mouse, ``act()`` walks, opens, hits and takes pictures in it::

    agent.play.start()
    agent.play.act("WALK", to="Door")
    agent.play.act("USE", "Door")
    agent.play.act("PICTURE", filepath="/tmp/seen.png")
    agent.play.stop()

Godot has to be on this computer; without one, the person can have it downloaded from the panel.
"""

from __future__ import annotations

import atexit
import os
import re
import tempfile
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import bpy
from mathutils import Vector

from .._numbers import number, shown, whole
from .._result import returns
from ..job import _resolve  # pyright: ignore[reportPrivateUsage]
from ..schema import suggest
from . import godot
from ._build import Built, build, to_blender, to_godot
from ._roles import MARK, ROLES
from ._roles import START as _HERE
from ._roles import marked as _marked
from ._running import Running
from ._start import STARTS

__all__ = ("ACTS", "ROLES", "STARTS", "act", "doing", "godot", "mark", "marks", "running", "start", "status", "step", "stop")

#: What the player can be made to do.
ACTS = {
    "WALK": "Walk to an object, and look at it, or to a point, opening doors on the way, and say how that went",
    "STAND": "Be at a point at once",
    "LOOK": "Turn to an object or a point",
    "USE": "Open or shut a door, or pick something up or put it down",
    "HIT": "Hit something, or throw what is held",
    "PICTURE": "A picture of what the player sees",
    "WAIT": "Let some seconds go by",
    "RESTART": "Go back to where the game begins",
}
_DETAILS = ("LOW", "NORMAL", "HIGH", "NONE")
#: How often (s) the game is seen to while one goes on working, and for how long (s) at a time.
_TICK, _SHARE = 0.25, 0.8
#: The eyes of somebody who stands, over their feet.
_EYES = Vector((0.0, 0.0, 1.62))

_now: Running | None = None
#: How the game was started, for bringing it up to date.
_asked: dict[str, Any] = {}


def _several(of: bpy.types.Object | str | Iterable[bpy.types.Object | str]) -> list[bpy.types.Object]:
    given = [of] if isinstance(of, (str, bpy.types.Object)) else list(of)
    return list(dict.fromkeys(_resolve(item) for item in given))


def _choice(value: object, arg: str, among: Iterable[str]) -> str:
    names = list(among)
    if not isinstance(value, str) or value.upper() not in names:
        raise ValueError(f"{arg} must be one of {', '.join(names)}, not {shown(value)}"
                         f"{suggest(value.upper(), names) if isinstance(value, str) else ''}")
    return value.upper()


# -- What things do --------------------------------------------------------------------------------


@returns("does", "objects")
def mark(of: bpy.types.Object | str | Iterable[bpy.types.Object | str], does: str) -> dict[str, Any]:
    """
    Say what objects do in the game, instead of what their name, shape and material suggest.

    :param of: Objects, or their names.
    :param does: One of ``ROLES``; ``AUTO`` takes what was said back. ``START``: the game begins at it, looking where
        its front (-Y) does.
    """
    chosen = _several(of)
    said = _choice(does, "does", (*ROLES, _HERE))
    if said == _HERE:
        if len(chosen) != 1:
            raise ValueError("the game begins at one object")
        for obj in bpy.context.scene.objects:
            if _marked(obj) == _HERE:
                del obj[MARK]
    for obj in chosen:
        if said == "AUTO":
            if MARK in obj:
                del obj[MARK]
        else:
            obj[MARK] = said
    return {"does": said, "objects": [obj.name for obj in chosen]}


def doing(obj: bpy.types.Object) -> str:
    """What was said of one object: one of ``ROLES``, or ``START``."""
    return _marked(obj)


@returns("marked")
def marks() -> dict[str, Any]:
    """What was said of the objects of this scene: ``marked``, each object's name with what it does."""
    return {"marked": {obj.name: _marked(obj) for obj in bpy.context.scene.objects if _marked(obj) != "AUTO"}}


# -- Playing ---------------------------------------------------------------------------------------


def _view() -> tuple[Vector, Vector] | None:
    """Where the largest 3D view looks from, and which way."""
    window = bpy.context.window
    best: tuple[int, Any] | None = None
    for area in window.screen.areas if window is not None else ():
        if area.type == 'VIEW_3D' and (best is None or area.width * area.height > best[0]):
            best = area.width * area.height, area.spaces.active.region_3d
    if best is None:
        return None
    back = best[1].view_matrix.inverted()
    return back.translation.copy(), -back.to_3x3().col[2]


def _made(patience: float | None) -> tuple[Built, dict[str, str]]:
    called: dict[str, str] = {}
    scene = bpy.context.scene
    if scene is None:
        raise RuntimeError("there is no scene to play")
    _asked.update(scene=scene.name, file=bpy.data.filepath)
    built = build(scene, start=_asked["start"], detail=_asked["detail"], patience=patience, view=_asked["view"],
                  called=called)
    return built, called


_TOLD = ("stage", "why", "scene", "project", "godot", "waiting", "failed", "notes", "start", "doors", "loose", "breaks",
         "now")


@returns(*_TOLD, nested={"start": ("at", "inside", "why"), "now": ("*",), "failed": ("*",)})
def start(where: str = "AUTO", *, seen: bool = True, detail: str = "NORMAL", patience: float | None = None,
          wait: float = 180.0, holds: bool = False) -> dict[str, Any]:
    """
    Play the scene, or bring the game that is played up to date, with the player where they are.

    :param where: Where the game begins, one of ``STARTS``. An object marked ``START`` or called Player Start comes
        first for ``AUTO``.
    :param seen: In a window. False runs it without one, for ``act()`` alone: no pictures then.
    :param detail: How finely materials that only Blender can draw are drawn onto pictures: ``LOW``, ``NORMAL``,
        ``HIGH``, or ``NONE`` for one colour each. Each is drawn once, and again when it changes.
    :param patience: The most seconds to draw in this call, and again to break things up. What is left ``waiting``
        looks plain, or does not break, until it is seen to while the game is played, as Blender's window does by
        itself, or until ``start()`` is called again. None: all of it.
    :param wait: The most seconds until the game runs; 0 returns at once, and ``step()`` sees to the rest.
    :param holds: Have the window take the mouse from the start, as for somebody who is at the computer.
    :return: ``stage`` (``IMPORTING``, ``STARTING``, ``PLAYING``, ``ENDED``, ``FAILED`` and ``why``); ``start``; the
        ``doors``, what is ``loose`` and what ``breaks``, by name; ``now``, how things stand in the game.
    :raises RuntimeError: Without Godot.
    """
    global _now
    where = _choice(where, "where", STARTS)
    detail = _choice(detail, "detail", _DETAILS)
    wait = number(wait, "wait", low=0.0)
    if patience is not None:
        patience = number(patience, "patience", low=0.0)
    engine = godot.find()
    if engine is None:
        raise RuntimeError("Godot 4.4 or later is not on this computer: the person can have it downloaded in the 3D "
                           "view's sidebar, under Agent, Play Your Scene, with Get Godot")
    view = _view() if where == "VIEW" else None
    if _now is not None and (_now.seen != seen or not _now.alive and not _now.busy):
        _now.stop()
        _now = None
    _asked.update(start=where, detail=detail, view=view)
    built, called = _made(patience)
    if _now is not None and _now.project != built.project:
        _now.stop()
        _now = None
    if _now is None:
        _now = Running(engine, built, called, seen=seen, holds=holds)
    else:
        _ = _now.take(built, called)
    if wait > 0.0:
        _now.wait(wait)
    if not seen:
        _ = atexit.unregister(_leave), atexit.register(_leave)
    if not bpy.app.background and not bpy.app.timers.is_registered(_tick):
        bpy.app.timers.register(_tick, first_interval=_TICK, persistent=True)
    return status()


def _leave() -> None:
    """Blender ends: a game that nobody sees does too."""
    if _now is not None and not _now.seen:
        _now.stop()


def _busy() -> bool:
    """Whether Blender is in the middle of something."""
    return bpy.context.mode != 'OBJECT' or any(map(bpy.app.is_job_running, ('RENDER', 'OBJECT_BAKE'))) or any(
        window.screen.is_animation_playing or len(window.modal_operators) > 0
        for window in bpy.context.window_manager.windows)


def _tick() -> float | None:
    """See to the game while one goes on working."""
    context: Any = bpy.context
    was = None if _now is None else (_now.stage, len(_now.built.waiting))
    window = next((each for each in bpy.context.window_manager.windows if each.scene.name == _asked.get("scene")), None)
    if window is None:
        if _now is not None:
            _now.step()
        goes_on = _now is not None and (_now.busy or _now.alive)
    else:
        with context.temp_override(window=window):
            goes_on = step(0.0 if _busy() else _SHARE)
    if was != (None if _now is None else (_now.stage, len(_now.built.waiting))):
        for each in bpy.context.window_manager.windows:
            for area in each.screen.areas:
                if area.type == 'VIEW_3D':
                    area.tag_redraw()
    return _TICK if goes_on else None


def running() -> Running | None:
    """The game that was started from here last."""
    return _now


def step(patience: float = _SHARE) -> bool:
    """
    See to the game; Blender's window does so by itself, a few times a second.

    :param patience: While there is something to draw still, how long (s) to go on with that; 0: not at all.
    :return: Whether there is more to see to: the game runs, or will.
    """
    if _now is None:
        return False
    _now.step()
    if patience > 0.0 and _now.stage == "PLAYING" and not _now.busy and _now.built.waiting:
        left = list(_now.built.waiting)
        if bpy.data.filepath != _asked["file"] or bpy.context.scene.name != _asked["scene"]:
            _now.built.waiting.clear()  # another file is open: that is not what is played
            return True
        try:
            built, called = _made(patience)
        except (OSError, RuntimeError, ValueError) as ex:
            _now.built.failed["the rest"] = str(ex)
            _now.built.waiting.clear()
            return True
        if built.waiting and built.waiting != left:
            _now.built, _now.called = built, called  # Godot takes it in once, when all of it is there
        else:
            _ = _now.take(built, called)
            built.waiting.clear()
    return _now.busy or _now.alive


def _names() -> dict[str, str]:
    """The objects by what the game calls them."""
    return {} if _now is None else {node: name for name, node in _now.called.items()}


def _put(said: str, names: Mapping[str, str]) -> str:
    """A sentence of the game's, with the objects called what they are here."""
    return re.sub(r"[^\s,:]+", lambda word: names.get(word[0], word[0]), said)


def _standing(now: Mapping[str, Any]) -> dict[str, Any]:
    """How things stand in the game, in Blender's axes and names."""
    if not now:
        return {}
    names = _names()
    return {"at": to_blender(now["at"]), "look": to_blender(now["look"]), "before": names.get(now["before"], now["before"]),
            "before_far": now["before_far"], "holds": names.get(now["holds"], now["holds"]),
            "open": [names.get(each, each) for each in now["open"]],
            "broken": [names.get(each, each) for each in now["broken"]], "fell": now["fell"],
            "frames": round(now["frames"]), "happened": now["happened"]}


@returns(*_TOLD, nested={"start": ("at", "inside", "why"), "now": ("*",), "failed": ("*",)})
def status() -> dict[str, Any]:
    """What is played and how things stand in it; ``stage`` is ``NONE`` before anything was."""
    if _now is None:
        found = godot.find()
        return {"stage": "NONE", "why": "" if found is not None else "Godot is not on this computer", "scene": "",
                "project": "", "godot": "" if found is None else str(found.path), "waiting": [], "failed": {}, "notes": [],
                "start": {"at": [0.0, 0.0, 0.0], "inside": False, "why": ""}, "doors": [], "loose": [], "breaks": [],
                "now": {}}
    _now.step()
    built = _now.built
    return {"stage": _now.stage, "why": _now.why, "scene": built.name, "project": str(built.project),
            "godot": str(_now.godot.path), "waiting": sorted(built.waiting), "failed": built.failed, "notes": built.notes,
            "start": {"at": [round(each, 3) for each in built.start.at], "inside": built.start.inside,
                      "why": built.start.why},
            "doors": sorted(built.roles.doors), "loose": sorted(built.roles.loose), "breaks": sorted(built.roles.breaks),
            "now": _standing(_now.now()) if _now.alive else {}}


@returns(*_TOLD, nested={"start": ("at", "inside", "why"), "now": ("*",), "failed": ("*",)})
def stop() -> dict[str, Any]:
    """End the game. Its project stays, so that the next start is quick."""
    if _now is not None:
        _now.stop()
    return status()


# -- For whoever holds no mouse --------------------------------------------------------------------


def _goal(to: object, arg: str) -> tuple[Vector, tuple[Vector, Vector] | None]:
    """A place, from a point or the middle of an object; and the corners of that."""
    if isinstance(to, (str, bpy.types.Object)):
        obj = _resolve(to)
        corners = [obj.matrix_world @ Vector(corner) for corner in obj.bound_box]
        low = Vector([min(corner[k] for corner in corners) for k in range(3)])
        high = Vector([max(corner[k] for corner in corners) for k in range(3)])
        return (low + high) / 2.0, (low, high)
    if not isinstance(to, Sequence) or len(to) != 3:
        raise ValueError(f"{arg} must be an object or a point (x, y, z), not {shown(to)}")
    x, y, z = (number(each, arg) for each in to)
    return Vector((x, y, z)), None


@returns("ok", "why", "did", "left", "walked", "opened", "stuck_at", "filepath", "width", "height", "now",
         nested={"now": ("*",)})
def act(do: str, thing: bpy.types.Object | str = "", *, to: object = None, look: object = None, near: float | None = None,
        seconds: float = 1.0, patience: float = 40.0, filepath: str | None = None, size: Sequence[int] = (1280, 720)
        ) -> dict[str, Any]:
    """
    Have the player do something in the game that runs.

    :param do: One of ``ACTS``.
    :param thing: For ``USE`` and ``HIT``: the object, within reach (2.4 m); "" for what is before the player.
    :param to: For ``WALK``, ``STAND`` and ``LOOK``: an object, its name, or a point (x, y, z) in the scene.
    :param look: For ``STAND``: which way to look, as a direction, or at which object.
    :param near: For ``WALK``: how near is near enough, in metres.
    :param seconds: For ``WAIT``.
    :param patience: For ``WALK``: the most seconds to be on the way, in the game's time.
    :param filepath: For ``PICTURE``: the file, a .png; by default a temporary one. ``size``: its width and height.
    :return: ``ok`` and, if not, ``why``; what it ``did``; for ``WALK`` how far it was ``left`` from there, how far it
        ``walked``, the doors it ``opened`` and what it was ``stuck_at``; ``now``: how things stand (``at``, ``look``,
        what is ``before`` the player, what they hold, what is open and broken).
    :raises RuntimeError: When no game runs.
    """
    do = _choice(do, "do", ACTS)
    if _now is None:
        raise RuntimeError("no game runs: start one first")
    _now.wait(30.0)
    about: dict[str, Any] = {}
    answers = 15.0
    path, width, height = "", 0, 0
    if do in ("WALK", "STAND", "LOOK"):
        if to is None:
            raise ValueError(f"to: say where to, for {do}")
        goal, thing_there = _goal(to, "to")
        if do == "WALK":
            wanted = 0.35
            if near is not None:
                wanted = number(near, "near", low=0.05)
            elif thing_there is not None:
                across = thing_there[1] - thing_there[0]
                wanted = max(across.x, across.y) / 2.0 + 0.9
            about = {"near": wanted, "patience": number(patience, "patience", low=0.5, high=600.0)}
            answers = 30.0 + about["patience"]
            if thing_there is not None:
                about |= {"look": to_godot(goal), "low": to_godot(thing_there[0]), "high": to_godot(thing_there[1]),
                          "thing": _now.called.get(to if isinstance(to, str) else getattr(to, "name", ""), ""),
                          "reach": 1.6}  # what stands on a table is near when one stands before it
                goal.z = thing_there[0].z
        about["to" if do != "STAND" else "at"] = to_godot(goal)
        if do == "STAND" and look is not None:
            along = _goal(look, "look")[0]
            about["look"] = to_godot(along if not isinstance(look, (str, bpy.types.Object)) else along - goal - _EYES)
    elif do in ("USE", "HIT"):
        name = "" if thing == "" else _resolve(thing).name
        if name and name not in _now.called:
            raise ValueError(f"{name!r} is not in the game: start it again to bring it up to date")
        about["thing"] = _now.called[name] if name else ""
    elif do == "WAIT":
        about["seconds"] = number(seconds, "seconds", low=0.0, high=30.0)
        answers += about["seconds"]
    elif do == "PICTURE":
        width, height = (whole(each, "size", low=64, high=4096) for each in size)
        if filepath is None:
            handle, path = tempfile.mkstemp(prefix="agent-play-", suffix=".png")
            os.close(handle)
        else:
            path = str(Path(bpy.path.abspath(filepath)).expanduser().absolute())
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        about = {"file": path, "size": [width, height]}
        answers = 60.0
    said = _now.ask(do, answers, about)
    names = _names()
    return {"ok": bool(said.get("ok")), "why": _put(str(said.get("why", "")), names),
            "did": _put(str(said.get("did", "")), names), "left": said.get("left", 0.0),
            "walked": said.get("walked", 0.0), "opened": [names.get(each, each) for each in said.get("opened", ())],
            "stuck_at": [names.get(each, each) for each in said.get("stuck_at", ())],
            "filepath": path if said.get("ok") else "", "width": width, "height": height,
            "now": _standing(said.get("now") or _now.now())}
