# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""
The Show the AI panel (3D view sidebar, "Agent" tab): draw on the model to say which part is meant.
What is selected, seen and drawn is read by ``agent.pointing`` when an assistant asks for it (its
``agent_pointed_at`` tool); nothing is sent from here. While the add-on is on, the view each stroke
is drawn from is remembered (``agent._drawn_from``), so it can be read once the view has turned.
"""

# No ``from __future__ import annotations``: Blender reads the operators' property annotations
# as the property objects themselves.

__all__ = (
    "classes",
    "register",
    "unregister",
)

from typing import Any, cast

import bpy

_DRAW = "builtin.annotate"


def _tool(context: bpy.types.Context) -> str | None:
    """The tool of the 3D view in the mode it is in."""
    if context.workspace is None or context.mode is None:
        return None
    tool = cast(Any, context.workspace.tools).from_space_view3d_mode(context.mode, create=False)
    return None if tool is None else str(tool.idname)


def _strokes(scene: bpy.types.Scene | None) -> int:
    """How many strokes are drawn, the Measure tool's rulers aside."""
    if scene is None or scene.annotation is None:
        return 0
    return sum(len(frame.strokes) for layer in scene.annotation.layers if not layer.is_ruler and not layer.annotation_hide
               for frame in layer.frames)


class AGENT_BRIDGE_OT_point_draw(bpy.types.Operator):
    """Circle a part, cross it out, draw an arrow to it or write by it with the mouse. Click again when done"""
    bl_idname = "agent_bridge.point_draw"
    bl_label = "Draw on the Model"
    bl_options = {'INTERNAL'}  # noqa: RUF012 (Blender reads a plain set of option names)

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return context.area is not None and context.area.type == 'VIEW_3D'

    def execute(self, context: bpy.types.Context) -> set[Any]:
        if _tool(context) == _DRAW:
            _ = bpy.ops.wm.tool_set_by_id(name="builtin.select_box")
            return {'FINISHED'}
        _ = bpy.ops.wm.tool_set_by_id(name=_DRAW)
        if _tool(context) != _DRAW:
            self.report({'WARNING'}, "This mode has no Annotate tool: draw in Object or Edit Mode")
            return {'CANCELLED'}
        # On the surface under the mouse, so what is drawn stays with it as the view turns.
        assert context.scene is not None and context.scene.tool_settings is not None
        context.scene.tool_settings.annotation_stroke_placement_view3d = 'SURFACE'
        return {'FINISHED'}


class AGENT_BRIDGE_OT_point_clear(bpy.types.Operator):
    """Rub out everything drawn on the model (hidden annotation layers and rulers stay)"""
    bl_idname = "agent_bridge.point_clear"
    bl_label = "Clear Drawings"
    bl_options = {'REGISTER', 'UNDO'}  # noqa: RUF012 (Blender reads a plain set of option names)

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return _strokes(context.scene) > 0

    def execute(self, context: bpy.types.Context) -> set[Any]:
        from agent import pointing  # here: enabling the add-on does not import it

        count = pointing.clear_notes()
        self.report({'INFO'}, f"Cleared {count} stroke{'' if count == 1 else 's'}")
        for area in () if context.screen is None else context.screen.areas:
            area.tag_redraw()
        return {'FINISHED'}


class AGENT_BRIDGE_PT_pointing(bpy.types.Panel):
    bl_idname = "AGENT_BRIDGE_PT_pointing"
    bl_label = "Show the AI"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "Agent"
    bl_order = 2

    def draw(self, context: bpy.types.Context) -> None:
        layout = self.layout
        assert layout is not None
        drawing = _tool(context) == _DRAW
        row = layout.row(align=True)
        row.scale_y = 1.3
        row.operator("agent_bridge.point_draw", text="Stop Drawing" if drawing else "Draw on the Model",
                     icon='GREASEPENCIL', depress=drawing)
        row.operator("agent_bridge.point_clear", text="", icon='TRASH')
        column = layout.column(align=True)
        strokes, chosen = _strokes(context.scene), _chosen(context)
        if strokes or chosen:
            if chosen:
                column.label(text=chosen, icon='RESTRICT_SELECT_OFF')
            if strokes:
                column.label(text=f"{strokes} stroke{'' if strokes == 1 else 's'} drawn", icon='GREASEPENCIL')
            column.label(text='Ask the AI about "this part"')
        else:
            column.active = False
            column.label(text="Circle a part, draw an arrow to it")
            column.label(text="or select faces in Edit Mode,")
            column.label(text='then ask the AI about "this part"')


def _chosen(context: bpy.types.Context) -> str:
    """What is selected in the mode the object is in, in words; empty for nothing."""
    obj = context.object
    if obj is None or obj.mode != 'EDIT' or not isinstance(obj.data, bpy.types.Mesh):
        return ""
    mesh = obj.data
    for count, one, many in ((mesh.total_face_sel, "face", "faces"), (mesh.total_edge_sel, "edge", "edges"),
                             (mesh.total_vert_sel, "vertex", "vertices")):
        if count:
            return f"{count:,} {one if count == 1 else many} selected"
    return ""


classes = (
    AGENT_BRIDGE_OT_point_draw,
    AGENT_BRIDGE_OT_point_clear,
    AGENT_BRIDGE_PT_pointing,
)

_watching: list[Any] = []


def _watch() -> None:
    scene = bpy.context.scene
    if scene is None or scene.annotation is None:
        return
    from agent import _drawn_from  # here: enabling the add-on does not import it

    _drawn_from.watch()


def register() -> None:
    _watching.append(bpy.types.SpaceView3D.draw_handler_add(_watch, (), 'WINDOW', 'POST_VIEW'))


def unregister() -> None:
    while _watching:
        bpy.types.SpaceView3D.draw_handler_remove(_watching.pop(), 'WINDOW')
