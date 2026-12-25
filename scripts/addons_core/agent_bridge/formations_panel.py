# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""
Rock formations in the 3D view's sidebar, "Agent" tab, under Landscape (``agent.geology``): arches, hoodoos, sea stacks and
more, put where the land would have them, or one at the 3D cursor.
"""

# No ``from __future__ import annotations``: Blender reads the operators' property annotations
# as the property objects themselves.

__all__ = (
    "classes",
    "register",
    "unregister",
)

from typing import Any

import bpy
from agent._things import THINGS, read, thing_of  # pyright: ignore[reportPrivateUsage]
from bpy.props import EnumProperty, FloatProperty, IntProperty, PointerProperty

from .landscape_panel import _landscape, _painting, _Slow  # pyright: ignore[reportPrivateUsage]

_KINDS = tuple((kind, kind.replace("_", " ").title(), "") for kind in next(
    setting for setting in THINGS["FORMATION"].settings if setting.key == "kind").choices)


class AGENT_BRIDGE_PG_formation(bpy.types.PropertyGroup):  # type: ignore[misc]
    """What the panel asks for, kept in the scene"""

    kind: EnumProperty(name="Formation", default="FITTING", items=(  # type: ignore[valid-type]
        ("FITTING", "What Fits the Land", "What the climate, the shape of the land and its sea would have made"), *_KINDS))
    where: EnumProperty(name="Where", default="BEST", items=(  # type: ignore[valid-type]
        ("BEST", "Where They Would Be", "Arches along crests, hoodoos on slopes, buttes in the open, limestone towers on low "
                                        "ground, tors on heights, basalt at the water, stacks in the sea"),
        ("CURSOR", "At the 3D Cursor", "One, on the ground under or over the 3D cursor")))
    count: IntProperty(name="How Many", default=5, min=1, max=40, soft_max=15)  # type: ignore[valid-type]
    size: FloatProperty(name="Size", default=1.0, min=0.1, max=10.0, soft_max=3.0,  # type: ignore[valid-type]
                        description="Times the size each would have")
    weathered: FloatProperty(name="Weathered", default=0.5, min=0.0, max=1.0, subtype='FACTOR',  # type: ignore[valid-type]
                             description="Soft beds worn back, joints open, edges round")
    seed: IntProperty(name="Seed", default=0, min=0,  # type: ignore[valid-type]
                      description="Another number, other rocks at other places")


class AGENT_BRIDGE_OT_formations(_Slow, bpy.types.Operator):  # type: ignore[misc]
    """Put rock formations in the landscape. The ground stays as it is: the rock comes out of it, and the plants in its way
    go. Each can be changed after, with the settings of the thing you made"""

    bl_idname = "agent_bridge.formations"
    bl_label = "Place Formations"
    bl_options = {'UNDO'}  # noqa: RUF012 (Blender reads a plain set of option names)

    def execute(self, context: bpy.types.Context) -> set[str]:
        from agent import geology

        home, given = _landscape(context), context.scene.agent_formation
        if home is None:
            self.report({'ERROR'}, "Select an object of the landscape they are to stand in")
            return {'CANCELLED'}
        settings = {"size": round(given.size, 3), "weathered": round(given.weathered, 3), "seed": given.seed}
        notes: list[str] = []
        context.window.cursor_set('WAIT')
        try:
            if given.where == "CURSOR" and given.kind != "FITTING":
                terrain = next(obj for obj in home.all_objects if "agent_field" in obj)
                at = (terrain.matrix_world.inverted() @ context.scene.cursor.location)[:2]
                names = [geology.place(given.kind, home, at=at, **settings)["object"]]
            else:
                made = geology.fill(home, given.count, kinds=None if given.kind == "FITTING" else [given.kind], **settings)
                names, notes = [each["object"] for each in made["formations"]], made["notes"]
        except (MemoryError, RuntimeError, ValueError) as error:
            self.report({'ERROR'}, str(error) or "Not enough memory")
            return {'CANCELLED'}
        finally:
            context.window.cursor_set('DEFAULT')
        self._show(context, names, 200.0)
        self.report({'INFO'}, "; ".join((", ".join(names), *notes)))
        return {'FINISHED'}


def _formation(context: bpy.types.Context) -> bpy.types.Object | None:
    """The active formation, or the one that the active object grows on."""
    root = thing_of(context.object)
    return root if root is not None and (read(root) or {}).get("kind") == "FORMATION" else None


class AGENT_BRIDGE_OT_settle_formation(_Slow, bpy.types.Operator):  # type: ignore[misc]
    """Fit the active formation to the ground where it stands now, after it was moved or the land changed"""

    bl_idname = "agent_bridge.settle_formation"
    bl_label = "Fit to the Ground"
    bl_options = {'UNDO'}  # noqa: RUF012 (Blender reads a plain set of option names)

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        if _formation(context) is None:
            cls.poll_message_set("Select a rock formation first")
            return False
        return super().poll(context)

    def execute(self, context: bpy.types.Context) -> set[str]:
        from agent import geology

        context.window.cursor_set('WAIT')
        try:
            _ = geology.settle(_formation(context))
        except (MemoryError, RuntimeError, ValueError) as error:
            self.report({'ERROR'}, str(error) or "Not enough memory")
            return {'CANCELLED'}
        finally:
            context.window.cursor_set('DEFAULT')
        return {'FINISHED'}


class AGENT_BRIDGE_PT_formations(bpy.types.Panel):  # type: ignore[misc]
    """Rock formations put into the landscape"""

    bl_idname = "AGENT_BRIDGE_PT_formations"
    bl_parent_id = "AGENT_BRIDGE_PT_landscape"
    bl_label = "Rock Formations"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "Agent"
    bl_options = {'DEFAULT_CLOSED'}  # noqa: RUF012 (Blender reads a plain set of option names)

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return _landscape(context) is not None and not _painting(context)

    def draw(self, context: bpy.types.Context) -> None:
        given: Any = context.scene.agent_formation
        layout = self.layout
        layout.use_property_split = True
        layout.use_property_decorate = False
        column = layout.column()
        column.prop(given, "kind")
        row = column.row()
        row.enabled = given.kind != "FITTING"
        row.prop(given, "where")
        row = column.row()
        row.enabled = given.where == "BEST" or given.kind == "FITTING"
        row.prop(given, "count")
        column.prop(given, "size")
        column.prop(given, "weathered", slider=True)
        column.prop(given, "seed")
        layout.operator(AGENT_BRIDGE_OT_formations.bl_idname, icon='RNDCURVE')
        if _formation(context) is not None:
            layout.operator(AGENT_BRIDGE_OT_settle_formation.bl_idname, icon='SNAP_FACE')


classes = (
    AGENT_BRIDGE_PG_formation,
    AGENT_BRIDGE_OT_formations,
    AGENT_BRIDGE_OT_settle_formation,
    AGENT_BRIDGE_PT_formations,
)


def register() -> None:
    bpy.types.Scene.agent_formation = PointerProperty(type=AGENT_BRIDGE_PG_formation)


def unregister() -> None:
    del bpy.types.Scene.agent_formation
