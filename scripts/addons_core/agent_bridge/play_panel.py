# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""
The Play Your Scene panel (3D view sidebar, "Agent" tab): walk through the scene as in a small game (``agent.play``),
and say what each thing does in it. Godot, which runs it, is downloaded from here where there is none.
"""

# No ``from __future__ import annotations``: Blender reads the classes' property annotations as
# the property objects themselves.

__all__ = (
    "classes",
    "register",
    "unregister",
)

import time
from typing import Any

import bpy
from bpy.props import EnumProperty, PointerProperty, StringProperty

from . import helper_panel

_STARTS = (("AUTO", "Where It Suits", "At an object called Player Start, else at the camera, else at a free place"),
           ("VIEW", "This View", "Where you look from in this 3D view"),
           ("CURSOR", "3D Cursor", "At the 3D cursor"),
           ("OBJECT", "Active Object", "At the active object"))
_DETAILS = (("LOW", "Coarse", "Quick to draw"), ("NORMAL", "Normal", "256 pixels for each metre"),
            ("HIGH", "Fine", "Slow to draw, and much memory in the game"),
            ("NONE", "One Colour", "Not drawn: the colour the 3D view shows"))
#: How long (s) to draw materials for before the game begins; the rest is drawn while it is played.
_PATIENCE = 2.0
_STAGES = {"IMPORTING": "Godot takes the scene in", "STARTING": "The game is starting", "PLAYING": "Playing"}
#: The Godot there is and when that was looked up: not each time the panel is drawn.
_found: list[Any] = [None, -1e9]


class AGENT_BRIDGE_PG_play(bpy.types.PropertyGroup):  # type: ignore[misc]
    """How the scene is played."""

    start: EnumProperty(name="Start", description="Where the game begins", items=_STARTS)  # type: ignore[valid-type]
    detail: EnumProperty(  # type: ignore[valid-type]
        name="Materials", description="How finely materials that only Blender can draw are drawn onto pictures for the "
                                      "game. Each is drawn once, and again when it changes",
        items=_DETAILS, default="NORMAL")


def _godot() -> Any:
    from agent.play import godot

    if time.monotonic() - _found[1] > 10.0:
        _found[:] = [godot.find(), time.monotonic()]
    return _found[0]


def _redraw() -> None:
    for window in bpy.context.window_manager.windows:
        for area in window.screen.areas:
            if area.type == 'VIEW_3D':
                area.tag_redraw()


class AGENT_BRIDGE_OT_play_start(bpy.types.Operator):  # type: ignore[misc]
    """Walk through the scene as in a game, in a window of its own. The scene here is left as it is"""

    bl_idname = "agent_bridge.play_start"
    bl_label = "Play"

    @classmethod
    def description(cls, _context: bpy.types.Context, _properties: Any) -> str:
        from agent import play

        now = play.running()
        return ("Have the game show the scene as it is now; you stay where you are" if now is not None and now.alive
                else cls.__doc__ or "")

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        if context.mode != 'OBJECT':
            cls.poll_message_set("Go to Object Mode first")
            return False
        if _godot() is None:
            cls.poll_message_set("Get Godot first")
            return False
        return True

    def execute(self, context: bpy.types.Context) -> set[str]:
        from agent import play

        given = context.scene.agent_play_panel
        context.window.cursor_set('WAIT')
        try:
            told = play.start(given.start, detail=given.detail, patience=_PATIENCE, wait=0.0, holds=True)
        except (MemoryError, OSError, RuntimeError, TypeError, ValueError) as error:
            self.report({'ERROR'}, str(error) or "Not enough memory")
            return {'CANCELLED'}
        finally:
            context.window.cursor_set('DEFAULT')
        if told["stage"] == "FAILED":
            self.report({'ERROR'}, told["why"])
            return {'CANCELLED'}
        for note in told["notes"]:
            self.report({'INFO'}, note)
        _redraw()
        return {'FINISHED'}


class AGENT_BRIDGE_OT_play_stop(bpy.types.Operator):  # type: ignore[misc]
    """Close the game"""

    bl_idname = "agent_bridge.play_stop"
    bl_label = "Stop"

    def execute(self, _context: bpy.types.Context) -> set[str]:
        from agent import play

        play.stop()
        _redraw()
        return {'FINISHED'}


class AGENT_BRIDGE_OT_play_mark(bpy.types.Operator):  # type: ignore[misc]
    """Say what the selected objects do in the game"""

    bl_idname = "agent_bridge.play_mark"
    bl_label = "In the Game"
    bl_options = {'REGISTER', 'UNDO'}  # noqa: RUF012 (Blender reads a plain set of option names)

    def _items(self, _context: bpy.types.Context | None) -> list[tuple[str, str, str, str, int]]:
        from agent.play import ROLES

        AGENT_BRIDGE_OT_play_mark.items = [  # Blender keeps no reference to what a function gives it
            *((name, role.label, role.note, role.icon, i) for i, (name, role) in enumerate(ROLES.items())),
            ("START", "The Game Begins Here", "The player starts at this object and looks where its front (-Y) does",
             'OUTLINER_OB_ARMATURE', len(ROLES))]
        return AGENT_BRIDGE_OT_play_mark.items

    items: list[tuple[str, str, str, str, int]] = []  # noqa: RUF012
    does: EnumProperty(name="Does", items=_items)  # type: ignore[valid-type]

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return bool(context.selected_objects)

    def execute(self, context: bpy.types.Context) -> set[str]:
        from agent import play

        of = [context.active_object] if self.does == "START" else list(context.selected_objects)
        try:
            told = play.mark([obj for obj in of if obj is not None], self.does)
        except (RuntimeError, ValueError) as error:
            self.report({'ERROR'}, str(error))
            return {'CANCELLED'}
        many = len(told["objects"])
        self.report({'INFO'}, f"{told['objects'][0] if many == 1 else f'{many} objects'}: press Play or Update to see it")
        _redraw()
        return {'FINISHED'}


class AGENT_BRIDGE_OT_play_get_godot(bpy.types.Operator):  # type: ignore[misc]
    """Download Godot, the free game engine that runs the scene, from its own website's releases"""

    bl_idname = "agent_bridge.play_get_godot"
    bl_label = "Get Godot"

    @classmethod
    def poll(cls, _context: bpy.types.Context) -> bool:
        from agent.play import godot

        now = godot.getting()
        return godot.offered() is not None and (now is None or not now.running)

    def invoke(self, context: bpy.types.Context, _event: bpy.types.Event) -> set[str]:
        return context.window_manager.invoke_props_dialog(self, width=460, title=self.bl_label, confirm_text="Download")

    def draw(self, _context: bpy.types.Context) -> None:
        from agent.play import godot

        about = godot.offered()
        assert about is not None
        column = self.layout.column(align=True)
        column.label(text=f"Downloads {about.size / 1e6:.0f} MB from Godot's releases on GitHub and takes "
                          f"{about.unpacked / 1e6:.0f} MB in")
        column.label(text=str(godot.home()))
        column.label(text="It is free and runs on this computer: your scene does not leave it.")
        row = self.layout.box().row()
        row.label(text=f"Godot {godot.VERSION.partition('-')[0]}, under the MIT licence", icon='TEXT')
        row.operator(helper_panel.AGENT_BRIDGE_OT_helper_licence.bl_idname, icon='URL').url = godot.LICENCE

    def execute(self, _context: bpy.types.Context) -> set[str]:
        from agent.play import godot

        try:
            godot.start_getting(agreed=True)
        except (OSError, RuntimeError) as error:
            self.report({'ERROR'}, str(error))
            return {'CANCELLED'}
        if not bpy.app.timers.is_registered(_watch):
            bpy.app.timers.register(_watch, first_interval=0.3, persistent=True)
        return {'FINISHED'}


class AGENT_BRIDGE_OT_play_stop_getting(bpy.types.Operator):  # type: ignore[misc]
    """Stop the download. The next one goes on from there"""

    bl_idname = "agent_bridge.play_stop_getting"
    bl_label = "Stop Download"

    def execute(self, _context: bpy.types.Context) -> set[str]:
        from agent.play import godot

        godot.stop_getting()
        return {'FINISHED'}


class AGENT_BRIDGE_OT_play_choose(bpy.types.Operator):  # type: ignore[misc]
    """Use a Godot that is on this computer already: version 4.4 or later"""

    bl_idname = "agent_bridge.play_choose"
    bl_label = "Use This Godot"

    filepath: StringProperty(subtype='FILE_PATH', options={'SKIP_SAVE'})  # type: ignore[valid-type]

    def invoke(self, context: bpy.types.Context, _event: bpy.types.Event) -> set[str]:
        context.window_manager.fileselect_add(self)
        return {'RUNNING_MODAL'}

    def execute(self, _context: bpy.types.Context) -> set[str]:
        from agent.play import godot

        try:
            godot.choose(self.filepath.rstrip("/\\"))
        except (OSError, ValueError) as error:
            self.report({'ERROR'}, str(error))
            return {'CANCELLED'}
        _found[1] = -1e9
        _redraw()
        return {'FINISHED'}


def _watch() -> float | None:
    """Show how far the download is."""
    from agent.play import godot

    now = godot.getting()
    _redraw()
    if now is not None and now.running:
        return 0.3
    _found[1] = -1e9
    return None


class AGENT_BRIDGE_PT_play(bpy.types.Panel):  # type: ignore[misc]
    """Walk through the scene as in a game"""

    bl_label = "Play Your Scene"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "Agent"
    bl_order = 2
    bl_options = {'DEFAULT_CLOSED'}  # noqa: RUF012 (Blender reads a plain set of option names)

    def draw(self, context: bpy.types.Context) -> None:
        layout, given = self.layout, context.scene.agent_play_panel
        if _godot() is None:
            _draw_getting(layout)
            return
        from agent import play

        now = play.running()
        alive = now is not None and (now.alive or now.busy)
        row = layout.row(align=True)
        row.scale_y = 1.4
        row.operator("agent_bridge.play_start", text="Update" if alive else "Play", icon='FILE_REFRESH' if alive else 'PLAY')
        if alive:
            row.operator("agent_bridge.play_stop", text="", icon='X')
        if now is not None:
            _draw_now(layout, now)
        column = layout.column(align=True)
        column.use_property_split = True
        column.use_property_decorate = False
        column.prop(given, "start")
        column.prop(given, "detail")
        obj = context.active_object
        if obj is not None and context.selected_objects:
            _draw_role(layout, obj, len(context.selected_objects))


def _draw_getting(layout: bpy.types.UILayout) -> None:
    from agent.play import godot

    now = godot.getting()
    column = layout.column(align=True)
    if now is not None and now.running:
        column.progress(factor=now.share, text=f"Getting Godot: {now.share:.0%}")
        column.operator("agent_bridge.play_stop_getting", icon='X')
        return
    column.label(text="Walk through your scene, open its")
    column.label(text="doors and break its windows. This")
    column.label(text="takes Godot, a free game engine.")
    if now is not None and now.error and now.error != "stopped":
        column.label(text=now.error, icon='ERROR')
    if godot.offered() is not None:
        layout.operator("agent_bridge.play_get_godot", icon='IMPORT', text="Get Godot...")
    layout.operator("agent_bridge.play_choose", icon='FILE_FOLDER', text="I Have Godot...")


def _draw_now(layout: bpy.types.UILayout, now: Any) -> None:
    """What becomes of the game."""
    column = layout.column(align=True)
    if now.stage == "FAILED":
        column.label(text=now.why, icon='ERROR')
        return
    if now.stage not in _STAGES:
        return
    built = now.built
    column.label(text=_STAGES[now.stage], icon='PLAY' if now.stage == "PLAYING" else 'TIME')
    if built.waiting:
        column.label(text=f"{len(built.waiting)} still to draw or break up", icon='TIME')
    does = [f"{len(names)} {what}" for names, what in (
        (built.roles.doors, "to open"), (built.roles.loose, "to push"), (built.roles.breaks, "to break")) if names]
    if does:
        column.label(text=", ".join(does), icon='BLANK1')
    for note in built.notes:
        column.label(text=note, icon='INFO')
    for what, why in list(built.failed.items())[:3]:
        column.label(text=f"{what}: {why}", icon='ERROR')
    if now.stage == "PLAYING":
        column.label(text="W A S D walks, E opens, a click hits", icon='BLANK1')


def _draw_role(layout: bpy.types.UILayout, obj: bpy.types.Object, many: int) -> None:
    from agent.play import ROLES, doing

    does = doing(obj)
    split = layout.split(factor=0.4)
    split.alignment = 'RIGHT'
    split.label(text=obj.name if many == 1 else f"{many} Objects")
    if does == "START":
        split.operator_menu_enum("agent_bridge.play_mark", "does", text="Begins Here", icon='OUTLINER_OB_ARMATURE')
    else:
        split.operator_menu_enum("agent_bridge.play_mark", "does", text=ROLES[does].label, icon=ROLES[does].icon)


classes = (
    AGENT_BRIDGE_PG_play,
    AGENT_BRIDGE_OT_play_start,
    AGENT_BRIDGE_OT_play_stop,
    AGENT_BRIDGE_OT_play_mark,
    AGENT_BRIDGE_OT_play_get_godot,
    AGENT_BRIDGE_OT_play_stop_getting,
    AGENT_BRIDGE_OT_play_choose,
    AGENT_BRIDGE_PT_play,
)


def register() -> None:
    bpy.types.Scene.agent_play_panel = PointerProperty(type=AGENT_BRIDGE_PG_play)


def unregister() -> None:
    if bpy.app.timers.is_registered(_watch):
        bpy.app.timers.unregister(_watch)
    del bpy.types.Scene.agent_play_panel
