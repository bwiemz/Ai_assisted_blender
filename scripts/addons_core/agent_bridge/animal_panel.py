# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""
The Animal panel (3D view sidebar, "Agent" tab): give the selected model of a four-legged animal a skeleton
with controls, and have it stand, walk, trot, pace, canter or gallop (``agent.animal``). A new animal is
made in the Create panel.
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
from bpy.props import BoolProperty, EnumProperty, FloatProperty, PointerProperty

#: The property ``agent.animal`` marks its armatures with.
_MARK = "agent_animal"
_KINDS = (
    ("AUTO", "Find Out", "Told from its legs"),
    ("DOG", "Dog", "And a wolf, a fox"),
    ("CAT", "Cat", "And a lion, a tiger"),
    ("HORSE", "Horse", "And a donkey, a zebra"),
    ("COW", "Cow", "And a bison, a pig, a sheep"),
    ("DEER", "Deer", "And a goat, an antelope"),
    ("BEAR", "Bear", "And others that walk on their soles"),
)
_WAYS = (
    ("AUTO", "Find Out", "Told from its feet"),
    ("-Y", "To the Front (-Y)", ""),
    ("Y", "To the Back (Y)", ""),
    ("X", "To the Right (X)", ""),
    ("-X", "To the Left (-X)", ""),
)
_FORWARD = {"AUTO": None, "-Y": (0.0, -1.0, 0.0), "Y": (0.0, 1.0, 0.0), "X": (1.0, 0.0, 0.0), "-X": (-1.0, 0.0, 0.0)}
_GAITS = (
    ("STAND", "Stand", "Breathing, looking about"),
    ("WALK", "Walk", "One foot after another"),
    ("TROT", "Trot", "Feet across from each other together"),
    ("PACE", "Pace", "Feet of a side together, as a camel's"),
    ("CANTER", "Canter", "An easy run in three beats"),
    ("GALLOP", "Gallop", "As fast as it goes"),
)


def _rig(context: bpy.types.Context) -> bpy.types.Object | None:
    """The skeleton of the selected animal."""
    obj = context.active_object
    while obj is not None:
        if _MARK in obj:
            return obj
        obj = obj.parent
    return None


class AGENT_BRIDGE_PG_animal(bpy.types.PropertyGroup):
    """What the Animal panel's buttons go by"""

    kind: EnumProperty(name="Kind", items=_KINDS, description="The kind most like it")  # type: ignore[valid-type]
    faces: EnumProperty(name="Faces", items=_WAYS, description="The way it looks")  # type: ignore[valid-type]
    speed: FloatProperty(  # type: ignore[valid-type]
        name="Speed", min=0.0, max=100.0, soft_max=20.0, unit='VELOCITY', description="0 is what suits its size")
    travels: BoolProperty(  # type: ignore[valid-type]
        name="Goes Forward", description="It goes on over the ground; otherwise it stays in its place, as games want")
    lift: FloatProperty(  # type: ignore[valid-type]
        name="Step Height", default=1.0, min=0.0, max=3.0, soft_max=2.0, subtype='FACTOR')
    bounce: FloatProperty(  # type: ignore[valid-type]
        name="Bounce", default=1.0, min=0.0, max=3.0, soft_max=2.0, subtype='FACTOR')
    tail: FloatProperty(  # type: ignore[valid-type]
        name="Tail Swing", default=1.0, min=0.0, max=3.0, soft_max=2.0, subtype='FACTOR')


class AGENT_BRIDGE_OT_animal_rig(bpy.types.Operator):  # type: ignore[misc]
    """Give the selected model a skeleton to pose it by. It must stand on four feet, legs apart, in one object"""

    bl_idname = "agent_bridge.animal_rig"
    bl_label = "Give It a Skeleton"
    bl_options = {'UNDO'}  # noqa: RUF012 (Blender reads a plain set of option names)

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        obj = context.active_object
        if obj is None or obj.type != 'MESH' or not obj.select_get() or context.mode != 'OBJECT':
            cls.poll_message_set("Select the model of an animal, in Object Mode")
            return False
        return True

    def execute(self, context: bpy.types.Context) -> set[str]:
        from agent import animal

        given = context.scene.agent_animal
        mesh = context.active_object
        context.window.cursor_set('WAIT')
        try:
            made = animal.rig(mesh, None if given.kind == "AUTO" else given.kind, forward=_FORWARD[given.faces])
        except (MemoryError, RuntimeError, ValueError) as error:
            self.report({'ERROR'}, str(error) or "Not enough memory")
            return {'CANCELLED'}
        finally:
            bpy.context.window.cursor_set('DEFAULT')
        self.report({'INFO'}, f"It is like a {made['kind'].lower()}: {made['bones']} bones, bound to the model")
        return {'FINISHED'}


class AGENT_BRIDGE_OT_animal_gait(bpy.types.Operator):  # type: ignore[misc]
    """Have the animal move so, over and over, and play it"""

    bl_idname = "agent_bridge.animal_gait"
    bl_label = "Move"
    bl_options = {'UNDO'}  # noqa: RUF012 (Blender reads a plain set of option names)

    gait: EnumProperty(items=_GAITS, options={'SKIP_SAVE'})  # type: ignore[valid-type]

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        if _rig(context) is None:
            cls.poll_message_set("Select an animal with a skeleton made here")
            return False
        return True

    @classmethod
    def description(cls, _context: bpy.types.Context, properties: Any) -> str:
        return next(note for name, _label, note in _GAITS if name == properties.gait)

    def execute(self, context: bpy.types.Context) -> set[str]:
        from agent import animal

        given, scene = context.scene.agent_animal, context.scene
        still = self.gait == "STAND"
        try:
            action = animal.gait(_rig(context), self.gait, speed=given.speed if given.speed > 0.0 and not still else None,
                                 in_place=still or not given.travels, lift=given.lift, bounce=given.bounce, tail=given.tail)
        except ValueError as error:
            self.report({'ERROR'}, str(error))
            return {'CANCELLED'}
        # Play the one round; going forward, the scene's own frames.
        scene.use_preview_range = still or not given.travels
        if scene.use_preview_range:
            scene.frame_preview_start, scene.frame_preview_end = 1, round(action.frame_range[1]) - 1
        if context.screen is not None and not context.screen.is_animation_playing:
            _ = bpy.ops.screen.animation_play()
        if not still:
            self.report({'INFO'}, f"{action['agent_speed']:.2f} m/s, {round(action.frame_range[1]) - 1} frames a stride")
        return {'FINISHED'}


class AGENT_BRIDGE_OT_animal_pose(bpy.types.Operator):  # type: ignore[misc]
    """Pose it by hand: move the boxes at its feet and round its body, turn the bones of its back, neck and tail"""

    bl_idname = "agent_bridge.animal_pose"
    bl_label = "Pose It"
    bl_options = {'UNDO'}  # noqa: RUF012 (Blender reads a plain set of option names)

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return _rig(context) is not None and context.mode == 'OBJECT'

    def execute(self, context: bpy.types.Context) -> set[str]:
        rig = _rig(context)
        if not rig.visible_get():
            self.report({'ERROR'}, "Its skeleton is hidden")
            return {'CANCELLED'}
        for obj in context.selected_objects:
            obj.select_set(False)
        rig.select_set(True)
        context.view_layer.objects.active = rig
        return bpy.ops.object.mode_set(mode='POSE')


class AGENT_BRIDGE_PT_animal(bpy.types.Panel):  # type: ignore[misc]
    """A skeleton and gaits for a four-legged animal"""

    bl_label = "Animal"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "Agent"
    bl_order = 2
    bl_options = {'DEFAULT_CLOSED'}  # noqa: RUF012 (Blender reads a plain set of option names)

    def draw(self, context: bpy.types.Context) -> None:
        layout = self.layout
        layout.use_property_split = True
        layout.use_property_decorate = False
        given = context.scene.agent_animal
        rig = _rig(context)
        if rig is None:
            obj = context.active_object
            if obj is None or obj.type != 'MESH' or not obj.select_get():
                layout.label(text="Select a four-legged model,", icon='INFO')
                layout.label(text="or make an Animal above")
                return
            layout.prop(given, "kind")
            layout.prop(given, "faces")
            row = layout.row()
            row.scale_y = 1.4
            row.operator("agent_bridge.animal_rig", icon='ARMATURE_DATA')
            return
        layout.label(text=rig.name, icon='ARMATURE_DATA')
        grid = layout.grid_flow(row_major=True, columns=2, even_columns=True, align=True)
        action = rig.animation_data.action if rig.animation_data is not None else None
        for name, label, _note in _GAITS:
            on = action is not None and "agent_speed" in action and action.name.split(".")[0] == label
            grid.operator("agent_bridge.animal_gait", text=label, depress=on).gait = name
        column = layout.column(align=True)
        for name in ("speed", "lift", "bounce", "tail"):
            column.prop(given, name)
        layout.prop(given, "travels")
        layout.operator("agent_bridge.animal_pose", icon='POSE_HLT')


classes = (
    AGENT_BRIDGE_PG_animal,
    AGENT_BRIDGE_OT_animal_rig,
    AGENT_BRIDGE_OT_animal_gait,
    AGENT_BRIDGE_OT_animal_pose,
    AGENT_BRIDGE_PT_animal,
)


def register() -> None:
    bpy.types.Scene.agent_animal = PointerProperty(type=AGENT_BRIDGE_PG_animal)


def unregister() -> None:
    del bpy.types.Scene.agent_animal
