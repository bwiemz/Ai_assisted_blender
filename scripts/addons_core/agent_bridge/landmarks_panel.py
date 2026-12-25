# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""
Landmarks and ruins in the 3D view's sidebar, "Agent" tab (``agent.landmarks``): under Landscape, a castle, a temple or a
lighthouse put where it stands best in the land, or at the 3D cursor; under Create, any building let fall into ruin.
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
    setting for setting in THINGS["LANDMARK"].settings if setting.key == "kind").choices)
_RUIN = "How much of it has come down: its roof first, then its walls"
_OVERGROWN = "Moss, ivy, grass, bushes and, at the end, young trees"


class AGENT_BRIDGE_PG_landmark(bpy.types.PropertyGroup):  # type: ignore[misc]
    """What the panel asks for, kept in the scene"""

    kind: EnumProperty(name="Landmark", items=_KINDS, default="WATCHTOWER")  # type: ignore[valid-type]
    where: EnumProperty(name="Where", default="BEST", items=(  # type: ignore[valid-type]
        ("BEST", "Where It Stands Best", "On a height, by the water, in the open or at a road, as such a thing does, "
                                         "where most of the land sees it, away from the landmarks there are"),
        ("CURSOR", "At the 3D Cursor", "On the ground under or over the 3D cursor")))
    size: FloatProperty(name="Size", default=1.0, min=0.1, max=10.0, soft_max=3.0,  # type: ignore[valid-type]
                        description="Times its own size")
    ruin: FloatProperty(name="Ruin", default=0.0, min=0.0, max=1.0, subtype='FACTOR',  # type: ignore[valid-type]
                        description=_RUIN)
    overgrown: FloatProperty(name="Overgrown", default=0.0, min=0.0, max=1.0, subtype='FACTOR',
                             # type: ignore[valid-type]
                             description=_OVERGROWN)
    seed: IntProperty(name="Seed", default=0, min=0,  # type: ignore[valid-type]
                      description="Another number, another one of the kind")


class AGENT_BRIDGE_OT_landmark(_Slow, bpy.types.Operator):  # type: ignore[misc]
    """Put it in the landscape: the ground is levelled for it, in a layer of its own, and the plants in its way go. Its
    settings can be changed after, with the sliders of the thing you made"""

    bl_idname = "agent_bridge.landmark"
    bl_label = "Place Landmark"
    bl_options = {'UNDO'}  # noqa: RUF012 (Blender reads a plain set of option names)

    def execute(self, context: bpy.types.Context) -> set[str]:
        from agent import landmarks

        home, given = _landscape(context), context.scene.agent_landmark
        if home is None:
            self.report({'ERROR'}, "Select an object of the landscape it is to stand in")
            return {'CANCELLED'}
        at = None
        if given.where == "CURSOR":
            terrain = next(obj for obj in home.all_objects if "agent_field" in obj)
            at = (terrain.matrix_world.inverted() @ context.scene.cursor.location)[:2]
        context.window.cursor_set('WAIT')
        try:
            made = landmarks.place(given.kind, home, at=at, size=round(given.size, 3), ruin=round(given.ruin, 3),
                                   overgrown=round(given.overgrown, 3), seed=given.seed)
        except (MemoryError, RuntimeError, ValueError) as error:
            self.report({'ERROR'}, str(error) or "Not enough memory")
            return {'CANCELLED'}
        finally:
            context.window.cursor_set('DEFAULT')
        self._show(context, [made["object"]], 200.0)
        self.report({'INFO'}, f"{made['seen']:.0%} of the land sees {made['object']}")
        return {'FINISHED'}


def _building(context: bpy.types.Context) -> bpy.types.Object | None:
    """The mesh that would fall: the active one, or the thing it is part of."""
    obj = context.object
    root = thing_of(obj)
    if root is not None and any(setting.key == "ruin" for setting in THINGS[(read(root) or {})["kind"]].settings):
        return root
    if obj is None or obj.type != 'MESH' or "agent_field" in obj or "agent_hero" in obj:
        return None
    return obj


class AGENT_BRIDGE_OT_ruin(bpy.types.Operator):  # type: ignore[misc]
    """Let the active building fall into ruin: its roof first, then its walls, with the stones where they fell and ivy over
    what stands. The whole building is kept: none of both brings it back"""

    bl_idname = "agent_bridge.ruin"
    bl_label = "Let It Fall Into Ruin"
    bl_options = {'REGISTER', 'UNDO'}  # noqa: RUF012 (Blender reads a plain set of option names)

    amount: FloatProperty(name="Ruin", default=0.5, min=0.0, max=1.0, subtype='FACTOR',  # type: ignore[valid-type]
                          description=_RUIN)
    overgrown: FloatProperty(name="Overgrown", default=0.4, min=0.0, max=1.0, subtype='FACTOR',
                             # type: ignore[valid-type]
                             description=_OVERGROWN)

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        if context.mode != 'OBJECT':
            cls.poll_message_set("Only in Object Mode")
            return False
        if _building(context) is None:
            cls.poll_message_set("Select a building first")
            return False
        return True

    def execute(self, context: bpy.types.Context) -> set[str]:
        from agent import landmarks

        obj = _building(context)
        assert obj is not None  # poll saw to it
        try:
            _ = landmarks.ruin(obj, round(self.amount, 3), overgrown=round(self.overgrown, 3))
        except (MemoryError, RuntimeError, TypeError, ValueError) as error:
            self.report({'ERROR'}, str(error) or "Not enough memory")
            return {'CANCELLED'}
        return {'FINISHED'}


class _Panel:
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "Agent"
    bl_options = {'DEFAULT_CLOSED'}  # noqa: RUF012 (Blender reads a plain set of option names)


class AGENT_BRIDGE_PT_landmark(_Panel, bpy.types.Panel):  # type: ignore[misc]
    """A landmark put into the landscape"""

    bl_idname = "AGENT_BRIDGE_PT_landmark"
    bl_parent_id = "AGENT_BRIDGE_PT_landscape"
    bl_label = "Landmarks"

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return _landscape(context) is not None and not _painting(context)

    def draw(self, context: bpy.types.Context) -> None:
        given: Any = context.scene.agent_landmark
        layout = self.layout
        layout.use_property_split = True
        layout.use_property_decorate = False
        column = layout.column()
        for name in ("kind", "where", "size"):
            column.prop(given, name)
        column = layout.column(align=True)
        for name in ("ruin", "overgrown"):
            column.prop(given, name, slider=True)
        layout.prop(given, "seed")
        layout.operator(AGENT_BRIDGE_OT_landmark.bl_idname, icon='WORLD')


class AGENT_BRIDGE_PT_ruin(_Panel, bpy.types.Panel):  # type: ignore[misc]
    """Any building in ruins"""

    bl_idname = "AGENT_BRIDGE_PT_ruin"
    bl_parent_id = "AGENT_BRIDGE_PT_create"
    bl_label = "Ruins"

    def draw(self, context: bpy.types.Context) -> None:
        layout = self.layout
        obj = _building(context)
        layout.label(text="Select a building" if obj is None else obj.name, icon='MOD_BUILD')
        column = layout.column(align=True)
        for text, amount, overgrown in (("Neglected", 0.12, 0.35), ("Half in Ruins", 0.45, 0.5), ("Long Lost", 0.8, 0.9),
                                        ("Whole Again", 0.0, 0.0)):
            made = column.operator(AGENT_BRIDGE_OT_ruin.bl_idname, text=text)
            made.amount, made.overgrown = amount, overgrown


classes = (
    AGENT_BRIDGE_PG_landmark,
    AGENT_BRIDGE_OT_landmark,
    AGENT_BRIDGE_OT_ruin,
    AGENT_BRIDGE_PT_landmark,
    AGENT_BRIDGE_PT_ruin,
)


def register() -> None:
    bpy.types.Scene.agent_landmark = PointerProperty(type=AGENT_BRIDGE_PG_landmark)


def unregister() -> None:
    del bpy.types.Scene.agent_landmark
