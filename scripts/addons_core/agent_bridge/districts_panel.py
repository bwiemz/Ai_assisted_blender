# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""
The districts of the selected town, under its settings in the Create panel (3D view sidebar,
"Agent" tab): each can be selected, made anew by itself, turned into another kind of place, or locked
(``agent.city.renew``).
"""

# No ``from __future__ import annotations``: Blender reads the classes' property annotations as
# the property objects themselves.

__all__ = (
    "classes",
)

from typing import Any

import bpy
from agent._things import DISTRICTS, THINGS, read, thing_of
from bpy.props import EnumProperty, IntProperty, StringProperty

from .styles_panel import Styles

#: On an object of a district: the district's name (``agent.city``).
_DISTRICT = "agent_district"
_SAME = "SAME"
_STYLES = next(setting.choices for setting in THINGS["TOWN"].settings if setting.key == "style")


def _title(name: str) -> str:
    return name.replace("_", " ").title()


def _town(context: bpy.types.Context) -> bpy.types.Object | None:
    """The ground of the selected town, if it has districts."""
    obj = context.active_object
    if obj is None or not obj.select_get():
        return None
    root = thing_of(obj)
    record = None if root is None else read(root)
    return root if record is not None and record["kind"] == "TOWN" and record["settings"].get("districts", "NONE") != "NONE" else None


class _OfDistrict:
    """What the operators on a district share."""

    district: StringProperty(options={'HIDDEN', 'SKIP_SAVE'})  # type: ignore[valid-type]

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        if context.mode != 'OBJECT':
            cls.poll_message_set("Go to Object Mode first")
            return False
        return _town(context) is not None

    def renew(self, context: bpy.types.Context, **given: Any) -> set[str]:
        """Make the district anew, and leave the town selected."""
        from agent import city

        town = _town(context)
        context.window.cursor_set('WAIT')
        try:
            made = city.renew(self.district, town=town, **given)
        except (MemoryError, RuntimeError, ValueError) as error:
            cause = error.__cause__ if type(error).__name__ == "RolledBack" and error.__cause__ else error
            self.report({'ERROR'}, str(cause) or "Not enough memory")
            return {'CANCELLED'}
        finally:
            bpy.context.window.cursor_set('DEFAULT')
        town.select_set(True)  # what was selected may be gone
        context.view_layer.objects.active = town
        self.report({'INFO'}, f"{made['name']}: {made['houses']} houses" if made["houses"] else f"Made {made['name']}")
        return {'FINISHED'}


class AGENT_BRIDGE_OT_district_renew(_OfDistrict, bpy.types.Operator):  # type: ignore[misc]
    """Another one of its kind: all else in the town stays as it is, and what you changed in this district is lost"""

    bl_idname = "agent_bridge.district_renew"
    bl_label = "Make District Anew"
    bl_options = {'UNDO'}  # noqa: RUF012 (Blender reads a plain set of option names)

    def execute(self, context: bpy.types.Context) -> set[str]:
        return self.renew(context)


class AGENT_BRIDGE_OT_district_change(_OfDistrict, bpy.types.Operator):  # type: ignore[misc]
    """Turn it into another kind of place, or give it other houses; all else in the town stays as it is"""

    bl_idname = "agent_bridge.district_change"
    bl_label = "Change District"
    bl_options = {'UNDO'}  # noqa: RUF012 (Blender reads a plain set of option names)

    kind: EnumProperty(  # type: ignore[valid-type]
        name="Kind", items=[(name, _title(name), "") for name in DISTRICTS], description="What to make of it")
    style: EnumProperty(  # type: ignore[valid-type]
        name="Style", items=Styles([(_SAME, "As It Is", ""), *((name, _title(name), "") for name in _STYLES)]).items(), default=0,
        description="Its houses' style, or one of your own", options={'SKIP_SAVE'})
    floors_least: IntProperty(name="Fewest Floors", min=0, max=40, soft_max=20, options={'SKIP_SAVE'},  # type: ignore[valid-type]
                              description="0 leaves them as they are")
    floors_most: IntProperty(name="Most Floors", min=0, max=40, soft_max=20, options={'SKIP_SAVE'},  # type: ignore[valid-type]
                             description="0 leaves them as they are")

    def invoke(self, context: bpy.types.Context, _event: bpy.types.Event) -> set[str]:
        from agent import city

        self.kind = next((each["kind"] for each in city.districts(_town(context)) if each["name"] == self.district), self.kind)
        return context.window_manager.invoke_props_dialog(self, title=f"Change {self.district}", confirm_text="Make Anew")

    def draw(self, _context: bpy.types.Context) -> None:
        layout = self.layout
        layout.use_property_split = True
        layout.prop(self, "kind")
        column = layout.column(align=True)
        column.active = self.kind not in {"MARKET", "PARK"}  # no house stands there
        for name in ("style", "floors_least", "floors_most"):
            column.prop(self, name)

    def execute(self, context: bpy.types.Context) -> set[str]:
        given: dict[str, Any] = {"kind": self.kind}
        if self.kind not in {"MARKET", "PARK"}:
            if self.style != _SAME:
                given["style"] = self.style
            least, most = self.floors_least or self.floors_most, self.floors_most or self.floors_least
            if most:
                given["floors"] = (min(least, most), max(least, most))
        return self.renew(context, **given)


class AGENT_BRIDGE_OT_district_lock(_OfDistrict, bpy.types.Operator):  # type: ignore[misc]
    """Lock it once you are pleased with it: it is not made anew then. Press again to unlock it"""

    bl_idname = "agent_bridge.district_lock"
    bl_label = "Lock District"
    bl_options = {'UNDO'}  # noqa: RUF012 (Blender reads a plain set of option names)

    def execute(self, context: bpy.types.Context) -> set[str]:
        from agent import city

        town = _town(context)
        locked = next((each["locked"] for each in city.districts(town) if each["name"] == self.district), False)
        _ = city.lock_district(self.district, not locked, town=town)
        return {'FINISHED'}


class AGENT_BRIDGE_OT_district_select(_OfDistrict, bpy.types.Operator):  # type: ignore[misc]
    """Select all that stands in it"""

    bl_idname = "agent_bridge.district_select"
    bl_label = "Select District"
    bl_options = {'UNDO'}  # noqa: RUF012 (Blender reads a plain set of option names)

    def execute(self, context: bpy.types.Context) -> set[str]:
        from agent import create

        found = [obj for obj in create.pieces_of(_town(context)) if obj.get(_DISTRICT) == self.district and obj.visible_get()]
        if not found:
            self.report({'INFO'}, "Nothing of it is visible")
            return {'CANCELLED'}
        for obj in context.selected_objects:
            obj.select_set(False)
        for obj in found:
            obj.select_set(True)
        context.view_layer.objects.active = found[0]
        return {'FINISHED'}


class AGENT_BRIDGE_PT_districts(bpy.types.Panel):  # type: ignore[misc]
    """The town's districts, the one that is selected marked"""

    bl_label = "Districts"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "Agent"
    bl_parent_id = "AGENT_BRIDGE_PT_made"

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return context.mode == 'OBJECT' and _town(context) is not None

    def draw(self, context: bpy.types.Context) -> None:
        from agent import city

        town = _town(context)
        here = context.active_object.get(_DISTRICT)
        column = self.layout.column(align=True)
        for each in city.districts(town):
            row = column.row(align=True)
            name, locked = each["name"], each["locked"]
            row.operator("agent_bridge.district_select", text=name, depress=name == here).district = name
            act = row.row(align=True)
            act.enabled = not locked
            act.operator("agent_bridge.district_renew", text="", icon='FILE_REFRESH').district = name
            act.operator("agent_bridge.district_change", text="", icon='PREFERENCES').district = name
            row.operator("agent_bridge.district_lock", text="", icon='LOCKED' if locked else 'UNLOCKED',
                         depress=locked).district = name


classes = (
    AGENT_BRIDGE_OT_district_renew,
    AGENT_BRIDGE_OT_district_change,
    AGENT_BRIDGE_OT_district_lock,
    AGENT_BRIDGE_OT_district_select,
    AGENT_BRIDGE_PT_districts,
)
