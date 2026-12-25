# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""
The Styles panel (3D view sidebar, "Agent" tab): keep the style of a town, a building or a landscape
that was made, its colours as they are now, to make others in it, and hand it on as a file
(``agent.themes``). Also what the Create and Landscape panels list styles with.
"""

# No ``from __future__ import annotations``: Blender reads the classes' property annotations as
# the property objects themselves.

__all__ = (
    "Styles",
    "classes",
)

import zlib
from collections.abc import Callable, Sequence
from typing import Any

import bpy
from agent import _styles
from agent._things import thing_of
from bpy.props import EnumProperty, StringProperty

Item = tuple[str, str, str, int]
#: Where the numbers of the person's own styles start: a file keeps a choice as its number, so it is not a place in a list.
_OWN = 1 << 30


class Styles:
    """
    The choices of a setting that takes a style: those there are from the start, then your own.

    Blender keeps no reference to the texts it is given, so every item ever listed is held here.
    """

    def __init__(self, first: Sequence[tuple[str, str, str]]) -> None:
        self._first = [(name, label, note, k) for k, (name, label, note) in enumerate(first)]
        self._own: dict[str, Item] = {}

    def items(self) -> Callable[[Any, Any], list[Item]]:
        """What ``EnumProperty`` calls for them: it takes nothing but a plain function."""
        return lambda _group, _context: [*self._first, *(self._item(name) for name in _styles.yours())]

    def _item(self, name: str) -> Item:
        if name not in self._own:
            self._own[name] = (name, name, "A style of your own", _OWN | (zlib.crc32(name.encode()) & (_OWN - 1)))
        return self._own[name]

    def number(self, name: str) -> int:
        """The number a choice is kept as."""
        return next((item for item in self._first if item[0] == name), self._item(name))[3]

    def name(self, number: int) -> str:
        """The choice of that number."""
        return next(item[0] for item in (*self._first, *self._own.values()) if item[3] == number)


def _done(operator: bpy.types.Operator, work: Callable[[], dict[str, Any] | str], said: str) -> set[str]:
    """Do it, and say so, or why not."""
    try:
        made = work()
    except (OSError, RuntimeError, TypeError, ValueError) as error:
        operator.report({'ERROR'}, str(error))
        return {'CANCELLED'}
    for note in made.get("notes", ()) if isinstance(made, dict) else ():
        operator.report({'WARNING'}, note)
    operator.report({'INFO'}, said.format(made["name"] if isinstance(made, dict) else made))
    return {'FINISHED'}


class AGENT_BRIDGE_OT_style_save(bpy.types.Operator):  # type: ignore[misc]
    """Keep the style of the selected town, building or landscape: its settings, and the colours it has now"""

    bl_idname = "agent_bridge.style_save"
    bl_label = "Save Its Style"
    bl_options = {'UNDO'}  # noqa: RUF012 (Blender reads a plain set of option names)

    name: StringProperty(name="Name", default="My Style", description="What to call it")  # type: ignore[valid-type]
    about: StringProperty(name="About", description="What it is like, in a line")  # type: ignore[valid-type]
    where: EnumProperty(name="Keep In", default="FOLDER", items=(  # type: ignore[valid-type]
        ("FOLDER", "My Styles", "For every file"), ("FILE", "This File", "Only for this .blend file")))

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        if context.active_object is None or not context.selected_objects:
            cls.poll_message_set("Select a town, a building or a landscape made here")
            return False
        return True

    def invoke(self, context: bpy.types.Context, _event: bpy.types.Event) -> set[str]:
        return context.window_manager.invoke_props_dialog(self, confirm_text="Save")

    def draw(self, _context: bpy.types.Context) -> None:
        layout = self.layout
        layout.use_property_split = True
        layout.use_property_decorate = False
        for name in ("name", "about", "where"):
            layout.prop(self, name)
        if self.name.strip().casefold() in {name.casefold() for name in _styles.yours()}:
            layout.label(text="Takes the place of the one of that name", icon='INFO')

    def execute(self, context: bpy.types.Context) -> set[str]:
        from agent import themes

        things = list(dict.fromkeys(thing_of(obj) or obj for obj in context.selected_objects))
        return _done(self, lambda: themes.capture(things, self.name.strip(), about=self.about.strip(), where=self.where,
                                                  replace=True), "Saved the style {}")


class AGENT_BRIDGE_OT_style_take(bpy.types.Operator):  # type: ignore[misc]
    """Add a style someone gave you to your own"""

    bl_idname = "agent_bridge.style_take"
    bl_label = "Add From a File"
    bl_options = {'UNDO'}  # noqa: RUF012 (Blender reads a plain set of option names)

    filepath: StringProperty(subtype='FILE_PATH', options={'SKIP_SAVE'})  # type: ignore[valid-type]
    filter_glob: StringProperty(default="*.json", options={'HIDDEN'})  # type: ignore[valid-type]

    def invoke(self, context: bpy.types.Context, _event: bpy.types.Event) -> set[str]:
        context.window_manager.fileselect_add(self)
        return {'RUNNING_MODAL'}

    def execute(self, _context: bpy.types.Context) -> set[str]:
        from agent import themes

        return _done(self, lambda: themes.take(self.filepath), "Added the style {}")


class AGENT_BRIDGE_OT_style_write(bpy.types.Operator):  # type: ignore[misc]
    """Write this style to a file, to give to someone"""

    bl_idname = "agent_bridge.style_write"
    bl_label = "Write to a File"

    style: StringProperty(options={'HIDDEN', 'SKIP_SAVE'})  # type: ignore[valid-type]
    filepath: StringProperty(subtype='FILE_PATH', options={'SKIP_SAVE'})  # type: ignore[valid-type]
    filter_glob: StringProperty(default="*.json", options={'HIDDEN'})  # type: ignore[valid-type]

    def invoke(self, context: bpy.types.Context, _event: bpy.types.Event) -> set[str]:
        self.filepath = f"{self.style}.json"
        context.window_manager.fileselect_add(self)
        return {'RUNNING_MODAL'}

    def execute(self, _context: bpy.types.Context) -> set[str]:
        from agent import themes

        return _done(self, lambda: themes.write(self.style, self.filepath), "Wrote {}")


class AGENT_BRIDGE_OT_style_remove(bpy.types.Operator):  # type: ignore[misc]
    """Take this style out of your own. What was made in it stays"""

    bl_idname = "agent_bridge.style_remove"
    bl_label = "Remove Style"
    bl_options = {'UNDO'}  # noqa: RUF012 (Blender reads a plain set of option names)

    style: StringProperty(options={'HIDDEN', 'SKIP_SAVE'})  # type: ignore[valid-type]

    def invoke(self, context: bpy.types.Context, event: bpy.types.Event) -> set[str]:
        return context.window_manager.invoke_confirm(self, event, title=f"Remove {self.style}?", confirm_text="Remove",
                                                     message="Its file is deleted, which cannot be undone")

    def execute(self, _context: bpy.types.Context) -> set[str]:
        from agent import themes

        return _done(self, lambda: themes.remove(self.style), "Removed {}")


class AGENT_BRIDGE_PT_styles(bpy.types.Panel):  # type: ignore[misc]
    """Your own styles, for towns, buildings and landscapes"""

    bl_label = "My Styles"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "Agent"
    bl_order = 2
    bl_options = {'DEFAULT_CLOSED'}  # noqa: RUF012 (Blender reads a plain set of option names)

    def draw(self, _context: bpy.types.Context) -> None:
        layout = self.layout
        names = _styles.yours()
        column = layout.column(align=True)
        for name in names:
            row = column.row(align=True)
            row.label(text=name, icon='COLOR')
            row.operator("agent_bridge.style_write", text="", icon='EXPORT').style = name
            row.operator("agent_bridge.style_remove", text="", icon='X').style = name
        if not names:
            column.label(text="None yet: colour a town or a", icon='INFO')
            column.label(text="building as you like, and save it", icon='BLANK1')
        layout.operator("agent_bridge.style_save", icon='ADD')
        layout.operator("agent_bridge.style_take", icon='IMPORT')


classes = (
    AGENT_BRIDGE_OT_style_save,
    AGENT_BRIDGE_OT_style_take,
    AGENT_BRIDGE_OT_style_write,
    AGENT_BRIDGE_OT_style_remove,
    AGENT_BRIDGE_PT_styles,
)
