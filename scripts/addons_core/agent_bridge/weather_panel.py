# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""
The Weather panel (3D view sidebar, "Agent" tab): a click makes it rain, snow or thunder over the scene
(``agent.weather``), and every number of it is a slider that can be keyframed like any other in Blender.
"""

# No ``from __future__ import annotations``: Blender reads the classes' property annotations as
# the property objects themselves.

__all__ = (
    "classes",
    "register",
    "unregister",
)

import json
from collections.abc import Callable
from typing import Any

import bpy
from agent._weathers import KINDS, SETTINGS
from bpy.props import EnumProperty, FloatProperty, PointerProperty

#: Where ``agent.weather`` keeps what it was asked for last, on the scene. Read here without it, as a panel is
#: drawn at every move of the mouse.
_RECORD = "agent_weather"
_KINDS = [(name, kind.label, kind.note, kind.icon, i) for i, (name, kind) in enumerate(KINDS.items())]


def _record(scene: bpy.types.Scene) -> dict[str, Any]:
    raw = scene.get(_RECORD)
    try:
        found = json.loads(raw) if isinstance(raw, str) else {}
    except json.JSONDecodeError:
        return {}
    return found if isinstance(found, dict) and found.get("kind") in KINDS else {}


def _control(scene: bpy.types.Scene) -> bpy.types.Object | None:
    """The object that holds the settings, as custom properties."""
    if _RECORD not in scene:
        return None
    return next((obj for home in scene.collection.children if home.get("agent_stage") == "WEATHER"
                 for obj in home.objects if "storm_bearing" in obj), None)


def _keyed(control: bpy.types.Object | None) -> bool:
    """Whether the weather is animated already."""
    held = None if control is None else control.animation_data
    return held is not None and held.action is not None


def _strengthen(self: Any, value: float) -> None:
    """The same weather, harder or softer, at once."""
    scene = self.id_data
    given = _record(scene)
    if not given:
        return
    from agent import weather

    try:
        weather.make(given["kind"], strength=round(min(max(value, 0.0), 1.0), 4), fit=False,
                     frame=scene.frame_current if _keyed(_control(scene)) else None)
    except (RuntimeError, TypeError, ValueError) as error:  # such as an object that was deleted
        print(f"Weather: {error}")


class AGENT_BRIDGE_PG_weather(bpy.types.PropertyGroup):  # type: ignore[misc]
    """How hard the scene's weather is."""

    strength: FloatProperty(  # type: ignore[valid-type]
        name="Strength", description="From hardly any of it to all there is; it sets everything below", soft_min=0.0,
        soft_max=1.0, precision=2, get=lambda self: float(_record(self.id_data).get("strength", 0.6)), set=_strengthen)


def _done(operator: bpy.types.Operator, action: Callable[[], Any]) -> Any:
    """Run something that may take a moment; its answer, or None with the reason reported."""
    bpy.context.window.cursor_set('WAIT')
    try:
        return action()
    except (MemoryError, RuntimeError, TypeError, ValueError) as error:
        cause = error.__cause__ if type(error).__name__ == "RolledBack" and error.__cause__ else error
        operator.report({'ERROR'}, str(cause) or "Not enough memory")
        return None
    finally:
        bpy.context.window.cursor_set('DEFAULT')


class AGENT_BRIDGE_OT_weather(bpy.types.Operator):  # type: ignore[misc]
    """Give the scene this weather"""

    bl_idname = "agent_bridge.weather"
    bl_label = "Weather"
    bl_options = {'UNDO'}  # noqa: RUF012 (Blender reads a plain set of option names)

    kind: EnumProperty(name="Kind", items=_KINDS, options={'SKIP_SAVE'})  # type: ignore[valid-type]

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        if context.mode != 'OBJECT':
            cls.poll_message_set("Go to Object Mode first")
            return False
        return True

    @classmethod
    def description(cls, _context: bpy.types.Context, properties: Any) -> str:
        return KINDS[properties.kind].note

    def execute(self, context: bpy.types.Context) -> set[str]:
        from agent import weather

        scene = context.scene
        keyed = _keyed(_control(scene))
        made = _done(self, lambda: weather.make(self.kind, strength=float(_record(scene).get("strength", 0.6)),
                                                frame=scene.frame_current if keyed else None))
        if made is None:
            return {'CANCELLED'}
        space = context.space_data
        if isinstance(space, bpy.types.SpaceView3D) and space.shading.type in {'WIREFRAME', 'SOLID'}:
            space.shading.type = 'RENDERED'  # Solid shows neither sky nor wet ground
        told = f"{KINDS[self.kind].label}{f', keyframed at {scene.frame_current}' if keyed else ''}"
        if made["left"]:
            told += f"; not on {', '.join(made['left'][:3])}, linked from another file"
        self.report({'INFO'}, told)
        return {'FINISHED'}


class AGENT_BRIDGE_OT_weather_key(bpy.types.Operator):  # type: ignore[misc]
    """Keyframe the whole weather at this frame. At another frame, choose another: it changes from one to the other"""

    bl_idname = "agent_bridge.weather_key"
    bl_label = "Keyframe"
    bl_options = {'UNDO'}  # noqa: RUF012 (Blender reads a plain set of option names)

    def execute(self, context: bpy.types.Context) -> set[str]:
        from agent import weather

        def key() -> Any:
            return weather.change(weather.current()["settings"], frame=context.scene.frame_current)

        if _control(context.scene) is None or _done(self, key) is None:
            return {'CANCELLED'}
        self.report({'INFO'}, f"Weather keyframed at {context.scene.frame_current}")
        return {'FINISHED'}


class AGENT_BRIDGE_OT_weather_fit(bpy.types.Operator):  # type: ignore[misc]
    """After things were added or moved: new ground gets wet too, and new roofs keep the rain off"""

    bl_idname = "agent_bridge.weather_fit"
    bl_label = "Fit Again"
    bl_options = {'UNDO'}  # noqa: RUF012 (Blender reads a plain set of option names)

    def execute(self, _context: bpy.types.Context) -> set[str]:
        from agent import weather

        return {'CANCELLED'} if _done(self, weather.refresh) is None else {'FINISHED'}


class AGENT_BRIDGE_OT_weather_clear(bpy.types.Operator):  # type: ignore[misc]
    """Take the weather away: the ground, the sky and the sun are as they were"""

    bl_idname = "agent_bridge.weather_clear"
    bl_label = "Remove Weather"
    bl_options = {'UNDO'}  # noqa: RUF012 (Blender reads a plain set of option names)

    def execute(self, _context: bpy.types.Context) -> set[str]:
        from agent import weather

        return {'FINISHED'} if weather.clear()["cleared"] else {'CANCELLED'}


class AGENT_BRIDGE_PT_weather(bpy.types.Panel):  # type: ignore[misc]
    """Rain, storms, snow and fog over the scene"""

    bl_label = "Weather"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "Agent"
    bl_order = 2
    bl_options = {'DEFAULT_CLOSED'}  # noqa: RUF012 (Blender reads a plain set of option names)

    def draw(self, context: bpy.types.Context) -> None:
        layout, scene = self.layout, context.scene
        control, given = _control(scene), _record(scene)
        grid = layout.grid_flow(row_major=True, columns=2, even_columns=True, align=True)
        for name, kind in KINDS.items():
            grid.operator("agent_bridge.weather", text=kind.label, icon=kind.icon,
                          depress=control is not None and given.get("kind") == name).kind = name
        if control is None:
            return
        layout.prop(scene.agent_weather_panel, "strength", slider=True)
        row = layout.row(align=True)
        row.operator("agent_bridge.weather_key", icon='KEY_HLT')
        row.operator("agent_bridge.weather_fit", icon='FILE_REFRESH')
        row.operator("agent_bridge.weather_clear", text="", icon='X')
        parts: dict[str, list[str]] = {}
        for key, setting in SETTINGS.items():
            parts.setdefault(setting.part, []).append(key)
        for part, keys in parts.items():
            header, body = layout.panel(f"agent_weather_{part.lower()}", default_closed=part != "Falling")
            header.label(text=part)
            if body is None:
                continue
            column = body.column(align=True)
            column.use_property_split = True
            for key in keys:  # the properties themselves, with Blender's own dots for keyframes
                column.prop(control, f'["{key}"]', text=SETTINGS[key].label, slider=True)
            if part == "Sky" and control["lightning"] > 0.0:
                column.prop(control, '["storm_bearing"]', text="Strikes Toward", slider=True)


classes = (
    AGENT_BRIDGE_PG_weather,
    AGENT_BRIDGE_OT_weather,
    AGENT_BRIDGE_OT_weather_key,
    AGENT_BRIDGE_OT_weather_fit,
    AGENT_BRIDGE_OT_weather_clear,
    AGENT_BRIDGE_PT_weather,
)


def register() -> None:
    bpy.types.Scene.agent_weather_panel = PointerProperty(type=AGENT_BRIDGE_PG_weather)


def unregister() -> None:
    del bpy.types.Scene.agent_weather_panel
