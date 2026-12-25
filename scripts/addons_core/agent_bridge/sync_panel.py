# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""
The Send to Unreal panel (3D view sidebar, "Agent" tab): writes what changed in the scene for Unreal to take up
(``agent.export.sync``), by a click or whenever the file is saved, and shows what Unreal last made of it.
"""

# No ``from __future__ import annotations``: Blender reads the classes' property annotations as
# the property objects themselves.

__all__ = (
    "classes",
    "register",
    "unregister",
)

import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

import bpy
from bpy.app.handlers import persistent
from bpy.props import BoolProperty, EnumProperty, PointerProperty, StringProperty

#: The scene's custom property ``agent.export.sync`` remembers its settings in: the panel shows and sets those, so that
#: what an AI or a script sent with last is what is seen here.
_KEPT = "agent_sync"
#: Whether to send at every save: the panel's own setting, kept beside them.
_ON_SAVE = "on_save"
_TERRAINS = (("LANDSCAPE", "Unreal Landscape", "Closed over the mouths of caves"),
             ("MESH", "Static Mesh", "Open at the mouths of caves, in one colour"))
#: What came of the last send, by the scene's name: its answer, or why it could not be done.
_last: dict[str, dict[str, Any] | str] = {}
#: What a folder holds, with the times of the files it was read from.
_read: dict[str, tuple[tuple[int, int], dict[str, Any]]] = {}
#: How many names of a kind the panel tells.
_NAMES = 4


# -- Settings -------------------------------------------------------------------------------------


def _kept(scene: bpy.types.Scene) -> dict[str, Any]:
    held = scene.get(_KEPT)
    return {} if held is None else dict(held.to_dict())


def _get(key: str, default: Any) -> Callable[[Any], Any]:
    return lambda self: _kept(self.id_data).get(key) or default


def _set(key: str) -> Callable[[Any, Any], None]:
    def put(self: Any, value: Any) -> None:
        self.id_data[_KEPT] = {**_kept(self.id_data), key: value}

    return put


def _terrain(self: Any) -> int:
    return int(_kept(self.id_data).get("terrain") == "MESH")


def _set_terrain(self: Any, value: int) -> None:
    _set("terrain")(self, _TERRAINS[value][0])


class AGENT_BRIDGE_PG_sync(bpy.types.PropertyGroup):  # type: ignore[misc]
    """What to send, and where to."""

    name_there: StringProperty(  # type: ignore[valid-type]
        name="Name", description="What the level is called in Unreal: its assets go to a folder of this name. "
                                 "Empty: the file's name",
        get=_get("name", ""), set=_set("name"))
    folder: StringProperty(  # type: ignore[valid-type]
        name="Folder", description="Where the files for Unreal go. Empty: a folder beside this file",
        subtype='DIR_PATH', get=_get("folder", ""), set=_set("folder"))
    collection: StringProperty(  # type: ignore[valid-type]
        name="Only", description="Send only what is in this collection. Empty: all that is seen",
        get=_get("collection", ""), set=_set("collection"))
    terrain: EnumProperty(  # type: ignore[valid-type]
        name="Ground", description="What a landscape's ground becomes in Unreal", items=_TERRAINS,
        get=_terrain, set=_set_terrain)
    on_save: BoolProperty(  # type: ignore[valid-type]
        name="Send When Saving", description="Send what changed whenever this file is saved. With watch after the "
                                             "command in Unreal, the level there follows by itself",
        get=_get(_ON_SAVE, False), set=_set(_ON_SAVE))


# -- Sending --------------------------------------------------------------------------------------


def _send(scene: bpy.types.Scene, dry_run: bool = False) -> dict[str, Any] | str:
    """What ``agent.export.sync.send`` says, or why it could not be done."""
    from agent.export import sync

    try:
        _last[scene.name] = sync.send(dry_run=dry_run)
    except (MemoryError, OSError, RuntimeError, TypeError, ValueError) as error:
        _last[scene.name] = str(error) or "Not enough memory"
    return _last[scene.name]


def _told(result: dict[str, Any]) -> str:
    """What was, or would be, sent in one line."""
    words = {"models": "model", "figures": "figure", "materials": "material", "pictures": "picture",
             "lands": "landscape", "cells": "cell"}
    parts = [f"{len(names)} {words[kind]}{'s' if len(names) != 1 else ''}"
             for kind, names in result["sent"].items() if names]
    gone = sum(map(len, result["gone"].values()))
    if gone:
        parts.append(f"{gone} gone")
    if not result["changed"]:
        return "Nothing changed"
    return ", ".join(parts) or "Only names or places changed"


class AGENT_BRIDGE_OT_sync_send(bpy.types.Operator):  # type: ignore[misc]
    """Write what changed since the last time for Unreal. The scene is left as it is"""

    bl_idname = "agent_bridge.sync_send"
    bl_label = "Send to Unreal"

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
        self.report({'WARNING' if result["failed"] else 'INFO'},
                    f"{'Would send' if self.dry_run and result['changed'] else 'Sent' if result['changed'] else 'Up to date'}: "
                    f"{_told(result)}{f'; {len(result['failed'])} failed' if result['failed'] else ''}")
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
        if held is None:
            self.report({'ERROR'}, "Send the scene first")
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
        print("Not all was sent to Unreal:", result if isinstance(result, str) else result["failed"])


# -- The panel ------------------------------------------------------------------------------------


def _held(scene: bpy.types.Scene) -> dict[str, Any] | None:
    """What the scene's folder holds and Unreal said (``sync.status``), read again when a file changed."""
    folder = _kept(scene).get("folder")
    if not folder:
        return None
    path = Path(bpy.path.abspath(folder))
    times = _time(path / "sync.json"), _time(path / "unreal.json")
    if not times[0]:
        return None
    known = _read.get(str(path))
    if known is not None and known[0] == times:
        return known[1]
    from agent.export import sync

    try:
        found = sync.status(path)
    except (OSError, ValueError):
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
    """Keep a level in Unreal the same as this scene"""

    bl_label = "Send to Unreal"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "Agent"
    bl_order = 3
    bl_options = {'DEFAULT_CLOSED'}  # noqa: RUF012 (Blender reads a plain set of option names)

    def draw(self, context: bpy.types.Context) -> None:
        layout, scene = self.layout, context.scene
        settings = scene.agent_unreal
        column = layout.column(align=True)
        column.use_property_split = True
        column.use_property_decorate = False
        column.prop(settings, "name_there", placeholder=Path(bpy.data.filepath).stem or "Level")
        column.prop(settings, "folder", placeholder="Beside this file" if bpy.data.filepath else "Choose one")
        column.prop_search(settings, "collection", bpy.data, "collections")
        column.prop(settings, "terrain")
        layout.prop(settings, "on_save")
        row = layout.row(align=True)
        row.scale_y = 1.4
        row.operator("agent_bridge.sync_send", icon='EXPORT')
        row.operator("agent_bridge.sync_send", text="", icon='VIEWZOOM').dry_run = True
        last = _last.get(scene.name)
        if last is not None:
            _draw_last(layout.column(align=True), last)
        held = _held(scene)
        if held is not None:
            _draw_unreal(layout, held)


def _draw_last(column: bpy.types.UILayout, last: dict[str, Any] | str) -> None:
    if isinstance(last, str):
        _wrapped(column, last, 'ERROR')
        return
    would = last["changed"] and not last["written"]
    _wrapped(column, f"Would send: {_told(last)}" if would else _told(last), 'CHECKMARK')
    for name, why in list(last["failed"].items())[:_NAMES]:
        _wrapped(column, f"{name}: {why}", 'ERROR')
    if last["approximate"]:
        _wrapped(column, f"In one colour, as only Blender can draw their nodes: {_some(sorted(last['approximate']))}",
                 'INFO')


def _draw_unreal(layout: bpy.types.UILayout, held: dict[str, Any]) -> None:
    box = layout.box().column()
    said = held["unreal"]
    row = box.row(align=True)
    row.operator("agent_bridge.sync_copy", icon='COPYDOWN').word = ""
    row.operator("agent_bridge.sync_copy", text="Watch").word = "watch"
    row.operator("wm.path_open", text="", icon='FILE_FOLDER').filepath = held["folder"]
    if not said:
        _wrapped(box.column(align=True), "Unreal has not taken it yet: open the level, and paste the command in its "
                                         "Output Log", 'INFO')
        return
    behind = held["revision"] - int(said.get("revision", 0))
    problems = said.get("problems", [])
    if behind > 0:
        box.label(text="Not yet taken by Unreal", icon='TIME')
    elif not problems:
        box.label(text="Unreal is up to date", icon='CHECKMARK')
    else:
        box.label(text="Taken by Unreal, but not all", icon='ERROR')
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


classes = (
    AGENT_BRIDGE_PG_sync,
    AGENT_BRIDGE_OT_sync_send,
    AGENT_BRIDGE_OT_sync_copy,
    AGENT_BRIDGE_PT_sync,
)


def register() -> None:
    bpy.types.Scene.agent_unreal = PointerProperty(type=AGENT_BRIDGE_PG_sync)
    bpy.app.handlers.load_post.append(_forget)
    bpy.app.handlers.save_post.append(_saved)


def unregister() -> None:
    for handlers, mine in ((bpy.app.handlers.load_post, _forget), (bpy.app.handlers.save_post, _saved)):
        if mine in handlers:
            handlers.remove(mine)
    del bpy.types.Scene.agent_unreal
    _forget()
