# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""
The Send to Game Engine panel (3D view sidebar, "Agent" tab): writes what changed in the scene for Unreal, Godot or
Unity to take up (``agent.export.sync``), by a click, whenever the file is saved, or by itself while one works, and
shows what the engine last made of it.
"""

# No ``from __future__ import annotations``: Blender reads the classes' property annotations as
# the property objects themselves.

__all__ = (
    "classes",
    "register",
    "unregister",
)

import os
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import bpy
from bpy.app.handlers import persistent
from bpy.props import BoolProperty, EnumProperty, PointerProperty, StringProperty

#: The scene's custom property ``agent.export.sync`` remembers its settings in: the panel shows and sets those, so that
#: what an AI or a script sent with last is what is seen here. Unreal's stand by themselves, the others' under the
#: engine's name.
_KEPT = "agent_sync"
#: Whether to send at every save: the panel's own setting, kept beside them.
_ON_SAVE = "on_save"
_ENGINES = (("UNREAL", "Unreal", "Unreal Engine 5"), ("GODOT", "Godot", "Godot 4.3 or later"),
            ("UNITY", "Unity", "Unity 2021.3 or later"))
_TITLES = {key: title for key, title, _about in _ENGINES}
_TERRAINS = (("LANDSCAPE", "Unreal Landscape", "Closed over the mouths of caves"),
             ("MESH", "Static Mesh", "Open at the mouths of caves, in one colour"))
_DETAILS = (("LOW", "Coarse", "128 pixels per metre, up to 1024 wide"),
            ("NORMAL", "Normal", "256 pixels per metre, up to 2048 wide"),
            ("HIGH", "Fine", "512 pixels per metre, up to 4096 wide: slow, and much memory in the game"),
            ("NONE", "One Colour", "Not drawn: the colour the 3D view shows"))
#: In the folder a scene is sent to: what it holds, and what the engine said.
_FILES = {"UNREAL": ("sync.json", "unreal.json")}
_LINK_FILES = (".link/state.json", ".link/engine.json")
#: What came of the last send, by the scene's name: its answer, or why it could not be done.
_last: dict[str, dict[str, Any] | str] = {}
#: The folder each setting was found to send to.
_folders: dict[tuple[str, ...], Path | None] = {}
#: What a folder holds, with the times of the files it was read from.
_read: dict[str, tuple[tuple[int, int], dict[str, Any]]] = {}
#: How many names of a kind the panel tells.
_NAMES = 4


# -- Settings -------------------------------------------------------------------------------------


def _kept(scene: bpy.types.Scene) -> dict[str, Any]:
    held = scene.get(_KEPT)
    return {} if held is None else dict(held.to_dict())


def _engine(scene: bpy.types.Scene) -> str:
    engine = _kept(scene).get("engine")
    return engine if engine in _TITLES else "UNREAL"


def _own(scene: bpy.types.Scene) -> dict[str, Any]:
    """What is kept for the engine that is chosen."""
    kept, engine = _kept(scene), _engine(scene)
    return kept if engine == "UNREAL" else dict(kept.get(engine) or {})


def _get(key: str, default: Any) -> Callable[[Any], Any]:
    def get(self: Any) -> Any:
        value = _own(self.id_data).get(key)
        return default if value is None else value

    return get


def _set(key: str) -> Callable[[Any, Any], None]:
    def put(self: Any, value: Any) -> None:
        kept, engine = _kept(self.id_data), _engine(self.id_data)
        self.id_data[_KEPT] = ({**kept, key: value} if engine == "UNREAL"
                               else {**kept, engine: {**dict(kept.get(engine) or {}), key: value}})
        _folders.clear()

    return put


def _get_engine(self: Any) -> int:
    return list(_TITLES).index(_engine(self.id_data))


def _set_engine(self: Any, value: int) -> None:
    self.id_data[_KEPT] = {**_kept(self.id_data), "engine": _ENGINES[value][0]}
    _ = _last.pop(self.id_data.name, None)


def _terrain(self: Any) -> int:
    return int(_kept(self.id_data).get("terrain") == "MESH")


def _set_terrain(self: Any, value: int) -> None:
    _set("terrain")(self, _TERRAINS[value][0])


def _detail(self: Any) -> int:
    keys = [key for key, _title, _about in _DETAILS]
    kept = _own(self.id_data).get("detail")
    return keys.index(kept if kept in keys else "NORMAL")


def _set_detail(self: Any, value: int) -> None:
    _set("detail")(self, _DETAILS[value][0])


def _on_save(self: Any) -> bool:
    return bool(_kept(self.id_data).get(_ON_SAVE))


def _set_on_save(self: Any, value: bool) -> None:
    self.id_data[_KEPT] = {**_kept(self.id_data), _ON_SAVE: value}


class AGENT_BRIDGE_PG_sync(bpy.types.PropertyGroup):  # type: ignore[misc]
    """What to send, and where to."""

    engine: EnumProperty(  # type: ignore[valid-type]
        name="Engine", description="The game engine to send to. Each has settings of its own", items=_ENGINES,
        get=_get_engine, set=_set_engine)
    name_there: StringProperty(  # type: ignore[valid-type]
        name="Name", description="What the level is called in the engine: its assets go to a folder of this name. "
                                 "Empty: the file's name",
        get=_get("name", ""), set=_set("name"))
    folder: StringProperty(  # type: ignore[valid-type]
        name="Folder", description="Where the files for Unreal go. Empty: a folder beside this file",
        subtype='DIR_PATH', get=_get("folder", ""), set=_set("folder"))
    project: StringProperty(  # type: ignore[valid-type]
        name="Project", description="The game's project folder: with project.godot in it for Godot, with Assets in it "
                                    "for Unity",
        subtype='DIR_PATH', get=_get("folder", ""), set=_set("folder"))
    collection: StringProperty(  # type: ignore[valid-type]
        name="Only", description="Send only what is in this collection. Empty: all that is seen",
        get=_get("collection", ""), set=_set("collection"))
    terrain: EnumProperty(  # type: ignore[valid-type]
        name="Ground", description="What a landscape's ground becomes in Unreal", items=_TERRAINS,
        get=_terrain, set=_set_terrain)
    solid: BoolProperty(  # type: ignore[valid-type]
        name="Solid", description="Whether one can walk on the models in the game and bump into them",
        get=_get("solid", True), set=_set("solid"))
    detail: EnumProperty(  # type: ignore[valid-type]
        name="Materials", description="How finely materials that only Blender can draw (wood grain, noise, wear) are "
                                      "drawn onto pictures for the game. Only what changed is drawn again",
        items=_DETAILS, get=_detail, set=_set_detail)
    on_save: BoolProperty(  # type: ignore[valid-type]
        name="Send When Saving", description="Send what changed whenever this file is saved",
        get=_on_save, set=_set_on_save)
    # Not kept in the file: one that somebody else made would write to a folder by being opened.
    live: BoolProperty(  # type: ignore[valid-type]
        name="Send As I Work", description="Send what changed a moment after each change, until this file is closed. "
                                           "It waits while you are in another mode than Object Mode",
        get=lambda self: _live.scene == self.id_data.name, set=lambda self, value: _set_live(self.id_data, value))


# -- Sending --------------------------------------------------------------------------------------


def _in_steps(engine: str) -> bool:
    """Whether materials are drawn while one goes on working, and not all in one go."""
    return engine != "UNREAL" and not bpy.app.background


def _send(scene: bpy.types.Scene, dry_run: bool = False) -> dict[str, Any] | str:
    """What ``agent.export.sync.send`` says, or why it could not be done. Materials that are still to be drawn are, one
    after the other, while one goes on working (``_tick``)."""
    from agent.export import sync

    engine = _engine(scene)
    in_steps = _in_steps(engine) and not dry_run
    _live.sending = True
    try:
        _last[scene.name] = sync.send(engine=engine, dry_run=dry_run, patience=_PATIENCE if in_steps else None)
        if bpy.context.view_layer is not None:
            bpy.context.view_layer.update()  # what sending touched is told of now, and not taken for a change
    except (MemoryError, OSError, RuntimeError, TypeError, ValueError) as error:
        _last[scene.name] = str(error) or "Not enough memory"
    finally:
        _live.sending = False
        _folders.clear()
    if in_steps:
        _go_on(scene, _last[scene.name])
    return _last[scene.name]


def _go_on(scene: bpy.types.Scene, result: dict[str, Any] | str) -> None:
    """See to it that what waits to be drawn is."""
    waiting = [] if isinstance(result, str) else result["waiting"]
    if not waiting:
        _live.drawing, _live.drawn = "", 0
        return
    if _live.drawing != scene.name:
        _live.drawing, _live.drawn = scene.name, 0
    _live.drawn += 0 if isinstance(result, str) else len(result["drawn"])
    _start_ticking()


def _draw_more(scene: bpy.types.Scene) -> None:
    """Draw some of what waits, and leave what the panel says of the last send."""
    was = _last.get(scene.name)
    now = _send(scene)
    if isinstance(was, dict) and isinstance(now, dict):
        _last[scene.name] = {**was, "waiting": now["waiting"], "approximate": now["approximate"],
                             "failed": {**was["failed"], **now["failed"]}}


def _told(result: dict[str, Any]) -> str:
    """What was, or would be, sent in one line."""
    words = {"models": "model", "figures": "figure", "materials": "material", "pictures": "picture",
             "lands": "landscape", "cells": "cell", "things": "object"}
    parts = [f"{len(names)} {words[kind]}{'s' if len(names) != 1 else ''}"
             for kind, names in result["sent"].items() if names]
    gone = sum(map(len, result["gone"].values()))
    if gone:
        parts.append(f"{gone} gone")
    if not result["changed"]:
        return "Nothing changed"
    return ", ".join(parts) or "Only names or places changed"


class AGENT_BRIDGE_OT_sync_send(bpy.types.Operator):  # type: ignore[misc]
    """Write what changed since the last time for the game engine. The scene is left as it is"""

    bl_idname = "agent_bridge.sync_send"
    bl_label = "Send to Game Engine"

    dry_run: BoolProperty(options={'HIDDEN', 'SKIP_SAVE'})  # type: ignore[valid-type]

    @classmethod
    def description(cls, _context: bpy.types.Context, properties: Any) -> str:
        return "Only say what would be sent" if properties.dry_run else cls.__doc__ or ""

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        if context.mode != 'OBJECT':
            cls.poll_message_set("Go to Object Mode first")
            return False
        return True

    def execute(self, context: bpy.types.Context) -> set[str]:
        context.window.cursor_set('WAIT')
        try:
            result = _send(context.scene, self.dry_run)
        finally:
            context.window.cursor_set('DEFAULT')
        if isinstance(result, str):
            self.report({'ERROR'}, result)
            return {'CANCELLED'}
        did = "Up to date" if not result["changed"] else "Would send" if self.dry_run else "Sent"
        failed = f"; {len(result['failed'])} failed" if result["failed"] else ""
        self.report({'WARNING' if failed else 'INFO'}, f"{did}: {_told(result)}{failed}")
        return {'FINISHED'}


class AGENT_BRIDGE_OT_sync_stop(bpy.types.Operator):  # type: ignore[misc]
    """Leave the rest of the materials for the next time the scene is sent"""

    bl_idname = "agent_bridge.sync_stop"
    bl_label = "Stop Drawing Materials"

    def execute(self, _context: bpy.types.Context) -> set[str]:
        _live.drawing = ""
        return {'FINISHED'}


class AGENT_BRIDGE_OT_sync_copy(bpy.types.Operator):  # type: ignore[misc]
    """Copy the command to type in Unreal's Output Log (Cmd)"""

    bl_idname = "agent_bridge.sync_copy"
    bl_label = "Copy Command"

    word: StringProperty(options={'HIDDEN', 'SKIP_SAVE'})  # type: ignore[valid-type]

    @classmethod
    def description(cls, _context: bpy.types.Context, properties: Any) -> str:
        return {"watch": "Copy the command that takes what was sent, and from then on everything that is",
                "overwrite": "Copy the command that takes Blender's version of what was changed in Unreal too",
                }.get(properties.word, cls.__doc__ or "")

    def execute(self, context: bpy.types.Context) -> set[str]:
        held = _held(context.scene)
        if held is None or not held["command"]:
            self.report({'ERROR'}, "Send the scene to Unreal first")
            return {'CANCELLED'}
        context.window_manager.clipboard = f"{held['command']} {self.word}".strip()
        self.report({'INFO'}, "Copied: paste it in Unreal's Output Log")
        return {'FINISHED'}


@persistent
def _saved(path: str = "", *_args: object) -> None:
    """The file was saved: send what changed, where that is asked for."""
    scene = bpy.context.scene
    if scene is None or not _kept(scene).get(_ON_SAVE):
        return
    if path and os.path.normpath(path) != os.path.normpath(bpy.data.filepath):
        return  # a copy of the file, such as a checkpoint
    result = _send(scene)
    if isinstance(result, str) or result["failed"]:
        print(f"Not all was sent to {_TITLES[_engine(scene)]}:",
              result if isinstance(result, str) else result["failed"])


# -- Sending as one works -------------------------------------------------------------------------


class _Live:
    """The scene that is sent whenever it changes."""

    #: Its name; "" for none.
    scene: str = ""
    #: When it last changed; 0 once that was sent.
    changed: float = 0.0
    #: Whether what changes now is a send's own doing.
    sending: bool = False
    #: How long the last send took: a big scene is sent less often, so that sending never gets in the way.
    took: float = 0.0
    #: When the engine last answered.
    answered: int = 0
    #: The scene materials of which are being drawn, and how many were.
    drawing: str = ""
    drawn: int = 0
    #: How many objects were seen, and the mode it was in.
    seen: int = 0
    mode: str = 'OBJECT'


_live = _Live()
#: How long (s) nothing has to change, and how much longer than a send takes.
_REST, _SHARE = 0.6, 3.0
_TICK = 0.2
#: How long (s) to draw materials for in one go: Blender does nothing else meanwhile.
_PATIENCE = 1.0


def _set_live(scene: bpy.types.Scene, on: bool) -> None:
    if on:
        _live.scene, _live.changed, _live.took, _live.mode = scene.name, time.monotonic() - _REST, 0.0, 'OBJECT'
        _start_ticking()
    elif _live.scene == scene.name:
        _live.scene = ""


def _start_ticking() -> None:
    if not bpy.app.timers.is_registered(_tick):
        bpy.app.timers.register(_tick, first_interval=_TICK, persistent=True)


@persistent
def _touched(scene: bpy.types.Scene | None = None, depsgraph: bpy.types.Depsgraph | None = None) -> None:
    """Something in a scene changed. Not what is only selected: reading a big scene for that would be felt."""
    if not _live.scene or _live.sending or (scene is not None and scene.name != _live.scene):
        return
    if depsgraph is not None:
        was, _live.seen = _live.seen, len(depsgraph.objects)
        if was == _live.seen and not any(
                each.is_updated_transform or each.is_updated_geometry or each.is_updated_shading
                or isinstance(each.id, bpy.types.Collection) for each in depsgraph.updates):
            return
    _live.changed = time.monotonic()


def _busy() -> bool:
    """Whether Blender is in the middle of something: a picture being rendered, somebody moving a thing or playing an
    animation."""
    return any(map(bpy.app.is_job_running, ('RENDER', 'OBJECT_BAKE'))) or any(
        window.screen.is_animation_playing
        or any(not running.bl_idname.startswith("AGENT_BRIDGE_OT_") for running in window.modal_operators)
        for window in bpy.context.window_manager.windows)


def _tick() -> float | None:
    """Send the scene once nothing has changed for a while, and draw what waits for it; None once neither is asked for
    any more."""
    name = _live.scene or _live.drawing
    if not name:
        return None
    window = next((each for each in bpy.context.window_manager.windows if each.scene.name == name), None)
    if window is None:
        return _TICK
    with bpy.context.temp_override(window=window):
        was, _live.mode = _live.mode, bpy.context.mode
        if was != _live.mode == 'OBJECT':
            _live.changed = time.monotonic()  # what was painted or sculpted says nothing by itself
        if _live.mode == 'OBJECT' and not _busy():
            if (_live.scene and _live.changed
                    and time.monotonic() - _live.changed >= max(_REST, _SHARE * _live.took)):
                _live.changed, start = 0.0, time.monotonic()
                _ = _send(window.scene)
                _live.took = min(time.monotonic() - start, _PATIENCE)
                _redraw()
            elif _live.drawing == name and not (_live.scene and _live.changed):
                _draw_more(window.scene)
                _redraw()
    held = _where(window.scene)
    answered = 0 if held is None else _times(_engine(window.scene), held)[1]
    if answered != _live.answered:
        _live.answered = answered
        _redraw()
    return _TICK


def _redraw() -> None:
    for window in bpy.context.window_manager.windows:
        for area in window.screen.areas:
            if area.type == 'VIEW_3D':
                area.tag_redraw()


# -- The panel ------------------------------------------------------------------------------------


def _where(scene: bpy.types.Scene) -> Path | None:
    """The folder in which there is what was sent of the scene; None when nothing was."""
    engine, own = _engine(scene), _own(scene)
    folder = own.get("folder")
    if not folder:
        return None
    key = engine, str(folder), str(own.get("name") or ""), bpy.data.filepath
    if key not in _folders:
        from agent.export import sync

        try:
            found = sync.status(bpy.path.abspath(folder), engine=engine, name=own.get("name") or None)
            _folders[key] = Path(found["folder"])
        except (OSError, TypeError, ValueError):
            _folders[key] = None
    return _folders[key]


def _times(engine: str, folder: Path) -> tuple[int, int]:
    """When what a folder holds was written, and what the engine said."""
    holds, answer = _FILES.get(engine, _LINK_FILES)
    return _time(folder / holds), _time(folder / answer)


def _held(scene: bpy.types.Scene) -> dict[str, Any] | None:
    """What the scene's folder holds and the engine said (``sync.status``), read again when a file changed."""
    path = _where(scene)
    if path is None:
        return None
    engine, own = _engine(scene), _own(scene)
    times = _times(engine, path)
    if not times[0]:
        return None
    known = _read.get(str(path))
    if known is not None and known[0] == times:
        return known[1]
    from agent.export import sync

    try:
        found = sync.status(bpy.path.abspath(own["folder"]), engine=engine, name=own.get("name") or None)
    except (OSError, TypeError, ValueError):
        return None
    _read[str(path)] = times, found
    return found


def _time(path: Path) -> int:
    try:
        return path.stat().st_mtime_ns
    except OSError:
        return 0


def _some(names: list[str]) -> str:
    return ", ".join(names[:_NAMES]) + (f" and {len(names) - _NAMES} more" if len(names) > _NAMES else "")


def _wrapped(column: bpy.types.UILayout, text: str, icon: str = 'NONE', width: int = 32) -> None:
    line = ""
    for word in [*text.split()[:60], ""]:  # the panel does not wrap text
        if line and (not word or len(line) + len(word) > width):
            column.label(text=line, icon=icon)
            line, icon = "", 'BLANK1' if icon != 'NONE' else 'NONE'
        line = f"{line} {word}".strip()


class AGENT_BRIDGE_PT_sync(bpy.types.Panel):  # type: ignore[misc]
    """Keep a level in Unreal, Godot or Unity the same as this scene"""

    bl_label = "Send to Game Engine"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "Agent"
    bl_order = 3
    bl_options = {'DEFAULT_CLOSED'}  # noqa: RUF012 (Blender reads a plain set of option names)

    def draw(self, context: bpy.types.Context) -> None:
        layout, scene = self.layout, context.scene
        settings, engine = scene.agent_engine, _engine(scene)
        layout.row(align=True).prop(settings, "engine", expand=True)
        column = layout.column(align=True)
        column.use_property_split = True
        column.use_property_decorate = False
        if engine == "UNREAL":
            column.prop(settings, "folder", placeholder="Beside this file" if bpy.data.filepath else "Choose one")
        else:
            column.prop(settings, "project", placeholder="Choose the project's folder")
        column.prop(settings, "name_there", placeholder=Path(bpy.data.filepath).stem or "Level")
        column.prop_search(settings, "collection", bpy.data, "collections")
        if engine == "UNREAL":
            column.prop(settings, "terrain")
        else:
            column.prop(settings, "detail")
            column.prop(settings, "solid")
        column = layout.column(align=True)
        column.prop(settings, "live")
        column.prop(settings, "on_save")
        row = layout.row(align=True)
        row.scale_y = 1.4
        row.operator("agent_bridge.sync_send", text=f"Send to {_TITLES[engine]}", icon='EXPORT')
        row.operator("agent_bridge.sync_send", text="", icon='VIEWZOOM').dry_run = True
        last = _last.get(scene.name)
        if last is not None:
            _draw_last(layout.column(align=True), last)
        held = _held(scene)
        if _live.drawing == scene.name:
            waiting = len(last["waiting"]) if isinstance(last, dict) else 0
            row = layout.row(align=True)
            row.progress(text=f"Drawing materials: {_live.drawn} of {_live.drawn + waiting}",
                         factor=_live.drawn / max(_live.drawn + waiting, 1))
            row.operator("agent_bridge.sync_stop", text="", icon='X')
        elif held is not None and held["waiting"]:
            _wrapped(layout.column(align=True),
                     f"Still in one colour or as they were: {_some(held['waiting'])}. Send again to draw them", 'INFO')
        if held is not None:
            _draw_answer(layout, held)


def _draw_last(column: bpy.types.UILayout, last: dict[str, Any] | str) -> None:
    if isinstance(last, str):
        _wrapped(column, last, 'ERROR')
        return
    would = last["changed"] and not last["written"]
    _wrapped(column, f"Would send: {_told(last)}" if would else _told(last), 'CHECKMARK')
    for name, why in list(last["failed"].items())[:_NAMES]:
        _wrapped(column, f"{name}: {why}", 'ERROR')
    if last["kept"]:
        _wrapped(column, f"Changed in {_TITLES[last['engine']]} and left so: {_some(sorted(last['kept']))}", 'INFO')
    if last["approximate"] and not last["waiting"]:
        _wrapped(column, f"In one colour, as only Blender can draw their nodes: {_some(sorted(last['approximate']))}",
                 'INFO')


def _draw_answer(layout: bpy.types.UILayout, held: dict[str, Any]) -> None:
    """What the engine made of it."""
    box = layout.box().column()
    said, title = held["answer"], _TITLES[held["engine"]]
    row = box.row(align=True)
    if held["command"]:
        row.operator("agent_bridge.sync_copy", icon='COPYDOWN').word = ""
        row.operator("agent_bridge.sync_copy", text="Watch").word = "watch"
        row.operator("wm.path_open", text="", icon='FILE_FOLDER').filepath = held["folder"]
    else:
        row.operator("wm.path_open", text="Show Files", icon='FILE_FOLDER').filepath = held["folder"]
    if not said:
        _wrapped(box.column(align=True), "Unreal has not taken it yet: open the level, and paste the command in its "
                                         "Output Log" if held["command"] else held["next"], 'INFO')
        return
    behind = held["revision"] - int(said.get("revision", 0))
    problems = said.get("problems", [])
    if behind > 0:
        box.label(text=f"Not yet taken by {title}", icon='TIME')
    elif not problems:
        box.label(text=f"{title} is up to date", icon='CHECKMARK')
    else:
        box.label(text=f"Taken by {title}, but not all", icon='ERROR')
    for problem in problems[:_NAMES]:
        _wrapped(box.column(align=True), str(problem), 'ERROR')
    kept = said.get("kept", {})
    if kept:
        _wrapped(box.column(align=True), f"Changed in Unreal and left so: {_some(sorted(kept))}", 'INFO')
        box.operator("agent_bridge.sync_copy", text="Take Blender's Instead").word = "overwrite"
    for each in said.get("advice", [])[:_NAMES]:
        _wrapped(box.column(align=True), str(each), 'INFO')


@persistent
def _forget(*_args: object) -> None:
    """Another file: what was sent is about the last."""
    _last.clear()
    _read.clear()
    _folders.clear()
    _live.scene = _live.drawing = ""


classes = (
    AGENT_BRIDGE_PG_sync,
    AGENT_BRIDGE_OT_sync_send,
    AGENT_BRIDGE_OT_sync_stop,
    AGENT_BRIDGE_OT_sync_copy,
    AGENT_BRIDGE_PT_sync,
)

_HANDLERS = (("load_post", _forget), ("save_post", _saved), ("depsgraph_update_post", _touched),
             ("undo_post", _touched), ("redo_post", _touched))


def register() -> None:
    bpy.types.Scene.agent_engine = PointerProperty(type=AGENT_BRIDGE_PG_sync)
    for name, mine in _HANDLERS:
        getattr(bpy.app.handlers, name).append(mine)


def unregister() -> None:
    for name, mine in _HANDLERS:
        handlers = getattr(bpy.app.handlers, name)
        if mine in handlers:
            handlers.remove(mine)
    if bpy.app.timers.is_registered(_tick):
        bpy.app.timers.unregister(_tick)
    del bpy.types.Scene.agent_engine
    _forget()
