# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""
Is It a Good Picture?, under Light & Camera (3D view sidebar, "Agent" tab): what is wrong with the view
of the scene's camera and what helps, a button that turns the camera to a better one, and what one sees
walking along the selected path (``agent.composition``).
"""

# No ``from __future__ import annotations``: Blender reads the classes' property annotations as
# the property objects themselves.

__all__ = (
    "classes",
    "unregister",
)

import tempfile
import textwrap
from pathlib import Path
from typing import Any

import bpy
from bpy.props import FloatVectorProperty

from .light_camera_panel import _done, _record, _subject

#: Where ``agent.composition`` keeps what it found last, on the scene. Read here without it, as a panel is
#: drawn at every move of the mouse.
_PICTURE, _WALK = "agent_composition", "agent_walk"
_SHEET = "Composition"
_folder: "tempfile.TemporaryDirectory[str] | None" = None


def _sheet_path() -> Path:
    """Where the sheet is saved for this session."""
    global _folder
    if _folder is None:
        _folder = tempfile.TemporaryDirectory(prefix="agent-composition-", ignore_cleanup_errors=True)
    return Path(_folder.name) / "sheet.png"


def _evaluate(operator: bpy.types.Operator, context: bpy.types.Context) -> Any:
    from agent import composition

    path = _sheet_path()
    found = _done(operator, lambda: composition.evaluate(subject=_subject(context), sheet=path))
    image = bpy.data.images.get(_SHEET)
    if found is not None and image is not None:
        image.filepath = str(path)
        image.reload()
    return found


class _NeedsCamera:
    """What the operators on the camera's view share."""

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        if context.mode != 'OBJECT':
            cls.poll_message_set("Go to Object Mode first")
            return False
        if context.scene.camera is None:
            cls.poll_message_set("The scene has no camera: take one of the suggested shots")
            return False
        return True


class AGENT_BRIDGE_OT_composition(_NeedsCamera, bpy.types.Operator):  # type: ignore[misc]
    """Render what the camera sees small, and tell what is wrong with it as a picture"""

    bl_idname = "agent_bridge.composition"
    bl_label = "Judge the View"
    bl_options = {'UNDO'}  # noqa: RUF012 (Blender reads a plain set of option names)

    def execute(self, context: bpy.types.Context) -> set[str]:
        found = _evaluate(self, context)
        if found is None:
            return {'CANCELLED'}
        self.report({'INFO'}, f"{found['score']} of 100")
        return {'FINISHED'}


class AGENT_BRIDGE_OT_composition_reframe(_NeedsCamera, bpy.types.Operator):  # type: ignore[misc]
    """Turn the camera a little, level it and choose its lens so that less is wrong. It stays where it stands"""

    bl_idname = "agent_bridge.composition_reframe"
    bl_label = "Better Frame"
    bl_options = {'UNDO'}  # noqa: RUF012 (Blender reads a plain set of option names)

    def execute(self, context: bpy.types.Context) -> set[str]:
        from agent import composition

        made = _done(self, lambda: composition.reframe(subject=_subject(context)))
        if made is None or _evaluate(self, context) is None:
            return {'CANCELLED'}
        self.report({'INFO'}, "Turned the camera" if made["changed"] else "Found nothing better from where it stands")
        return {'FINISHED'}


class AGENT_BRIDGE_OT_composition_sheet(bpy.types.Operator):  # type: ignore[misc]
    """Show the picture beside its lights and darks, what draws the eye, and what is near and far"""

    bl_idname = "agent_bridge.composition_sheet"
    bl_label = "Show the Sheet"

    @classmethod
    def poll(cls, _context: bpy.types.Context) -> bool:
        if _folder is None or not _sheet_path().is_file():
            cls.poll_message_set("Judge the view first")
            return False
        return True

    def execute(self, context: bpy.types.Context) -> set[str]:
        image = bpy.data.images.get(_SHEET)
        if image is None:
            image = bpy.data.images.load(str(_sheet_path()))
            image.name = _SHEET
        if context.window is None:
            return {'CANCELLED'}
        _ = bpy.ops.wm.window_new()
        area = context.window_manager.windows[-1].screen.areas[0]
        area.type = 'IMAGE_EDITOR'
        area.spaces.active.image = image
        return {'FINISHED'}


# -- On the way -----------------------------------------------------------------------------------


def _path(context: bpy.types.Context) -> "bpy.types.Object | None":
    """The selected curve or road."""
    obj = context.active_object
    if obj is None or not obj.select_get():
        return None
    return obj if obj.type == 'CURVE' or (obj.type == 'MESH' and " Road" in obj.name) else None


class AGENT_BRIDGE_OT_composition_walk(bpy.types.Operator):  # type: ignore[misc]
    """Walk along the selected curve or road and tell where there is nothing new to see, and what comes into sight"""

    bl_idname = "agent_bridge.composition_walk"
    bl_label = "Walk Along It"
    bl_options = {'UNDO'}  # noqa: RUF012 (Blender reads a plain set of option names)

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        if context.mode != 'OBJECT' or _path(context) is None:
            cls.poll_message_set("Select a curve on the ground, or a road of a landscape")
            return False
        return True

    def execute(self, context: bpy.types.Context) -> set[str]:
        from agent import composition

        way = _path(context)
        context.window.cursor_set('WAIT')
        try:
            found = composition.walk(way)
        except (MemoryError, RuntimeError, TypeError, ValueError) as error:
            self.report({'ERROR'}, str(error) or "Not enough memory")
            return {'CANCELLED'}
        finally:
            bpy.context.window.cursor_set('DEFAULT')
        self.report({'INFO'}, f"{found['length']:.0f} m, {len(found['stretches'])} stretches to look at")
        return {'FINISHED'}


class AGENT_BRIDGE_OT_composition_go(bpy.types.Operator):  # type: ignore[misc]
    """Look at this place in the 3D view"""

    bl_idname = "agent_bridge.composition_go"
    bl_label = "Go There"

    at: FloatVectorProperty(size=3, options={'HIDDEN', 'SKIP_SAVE'})  # type: ignore[valid-type]

    def execute(self, context: bpy.types.Context) -> set[str]:
        space = context.space_data
        if not isinstance(space, bpy.types.SpaceView3D) or space.region_3d is None:
            return {'CANCELLED'}
        view = space.region_3d
        if view.view_perspective == 'CAMERA':
            view.view_perspective = 'PERSP'
        view.view_location, view.view_distance = self.at, min(view.view_distance, 60.0)
        return {'FINISHED'}


# -- The panel ------------------------------------------------------------------------------------


def _text(layout: bpy.types.UILayout, context: bpy.types.Context, text: str, icon: str = 'BLANK1') -> None:
    """Text over as many lines as it needs: a label does not wrap by itself."""
    width = max(20, round(context.region.width / context.preferences.system.ui_scale / 7.0) - 6)
    for i, line in enumerate(textwrap.wrap(text, width)):
        layout.label(text=line, icon=icon if i == 0 else 'BLANK1')


def _draw_faults(layout: bpy.types.UILayout, context: bpy.types.Context, found: "dict[str, Any]") -> None:
    column = layout.column()
    column.label(text=f"{found['score']} of 100: {found['camera']}", icon='CHECKMARK' if not found["faults"]
                 else 'VIEW_CAMERA')
    if not found["faults"]:
        _text(column, context, "Nothing wrong found. Whether it is beautiful is for you to say.")
    for fault in found["faults"]:
        box = column.box().column(align=True)
        _text(box, context, fault["what"], 'ERROR' if fault["points"] >= 10.0 else 'INFO')
        below = box.column(align=True)
        below.scale_y = 0.8
        _text(below, context, f"{fault['says']}.")
        below.separator()
        _text(below, context, f"{fault['fix']}.")
    layout.operator("agent_bridge.composition_sheet", icon='IMAGE_DATA')


def _draw_walk(layout: bpy.types.UILayout, context: bpy.types.Context, found: "dict[str, Any]") -> None:
    column = layout.column()
    column.label(text=f"{found['path'] or 'Path'}: {found['length']:.0f} m", icon='CURVE_PATH')
    if not found["stretches"]:
        column.label(text="Always something to see", icon='CHECKMARK')
    for one in found["stretches"]:
        box = column.box().column(align=True)
        row = box.row()
        row.label(text=f"{one['start']:.0f} to {one['end']:.0f} m: {one['what'].lower()}", icon='ERROR')
        row.operator("agent_bridge.composition_go", text="", icon='VIEWZOOM').at = one["at"]
        below = box.column(align=True)
        below.scale_y = 0.8
        _text(below, context, f"{one['fix']}.")
    for one in found["reveals"]:
        row = column.row()
        row.label(text=f"{one['along']:.0f} m: " + (", ".join(one["objects"]) if one["objects"] else "a view opens"),
                  icon='HIDE_OFF')
        row.operator("agent_bridge.composition_go", text="", icon='VIEWZOOM').at = one["at"]


class AGENT_BRIDGE_PT_composition(bpy.types.Panel):  # type: ignore[misc]
    """What is wrong with the view, and with what one sees on the way"""

    bl_label = "Is It a Good Picture?"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "Agent"
    bl_parent_id = "AGENT_BRIDGE_PT_light_camera"
    bl_options = {'DEFAULT_CLOSED'}  # noqa: RUF012 (Blender reads a plain set of option names)

    def draw(self, context: bpy.types.Context) -> None:
        layout, scene = self.layout, context.scene
        row = layout.row(align=True)
        row.scale_y = 1.3
        row.operator("agent_bridge.composition", icon='VIEW_CAMERA')
        row.operator("agent_bridge.composition_reframe", icon='CON_CAMERASOLVER')
        found = _record(scene, _PICTURE)
        if found:
            _draw_faults(layout, context, found)
        layout.separator()
        way = _path(context)
        layout.operator("agent_bridge.composition_walk", icon='CURVE_PATH',
                        text="Walk Along a Path" if way is None else f"Walk Along {way.name}")
        walked = _record(scene, _WALK)
        if walked:
            _draw_walk(layout, context, walked)


classes = (
    AGENT_BRIDGE_OT_composition,
    AGENT_BRIDGE_OT_composition_reframe,
    AGENT_BRIDGE_OT_composition_sheet,
    AGENT_BRIDGE_OT_composition_walk,
    AGENT_BRIDGE_OT_composition_go,
    AGENT_BRIDGE_PT_composition,
)


def unregister() -> None:
    global _folder
    if _folder is not None:
        _folder.cleanup()
        _folder = None
