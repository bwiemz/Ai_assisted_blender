# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""
The Break panel (3D view sidebar, "Agent" tab): what is selected is hit where one clicks on it, blown apart, dropped,
brought down or rammed, in pieces that fit each other (``agent.breaking``), and written for a game engine.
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
from agent._breakage import KINDS, PIECE, RECORD, WAYS, WHOLE
from bpy.props import BoolProperty, EnumProperty, FloatProperty, FloatVectorProperty, IntProperty, PointerProperty, \
    StringProperty
from bpy_extras.view3d_utils import region_2d_to_origin_3d, region_2d_to_vector_3d

_WAYS = [(name, way.label, way.note, way.icon, i) for i, (name, way) in enumerate(WAYS.items())]
_KINDS = [("AUTO", "As Its Materials", "What each material is called says how it breaks; else as stone", 'MATERIAL', 0),
          *((name, kind.label, kind.note, kind.icon, i) for i, (name, kind) in enumerate(KINDS.items(), 1))]
_SURFACES = frozenset({'MESH', 'CURVE', 'SURFACE', 'META', 'FONT'})
#: Ways that start from one place, which one can click on.
_AIMED = frozenset({"HIT", "BLAST"})


class AGENT_BRIDGE_PG_break(bpy.types.PropertyGroup):  # type: ignore[misc]
    """How the next thing breaks."""

    pieces: IntProperty(  # type: ignore[valid-type]
        name="Pieces", description="About how many pieces. More take longer: some seconds for hundreds", default=150, min=2,
        soft_min=10, soft_max=800, max=3000)
    material: EnumProperty(name="Breaks Like", description="How it breaks", items=_KINDS)  # type: ignore[valid-type]
    strength: FloatProperty(  # type: ignore[valid-type]
        name="Strength", description="1 suits its size; more breaks more of it, and faster", default=1.0, min=0.05,
        soft_max=4.0, max=20.0, precision=2)
    seconds: FloatProperty(  # type: ignore[valid-type]
        name="Seconds", description="How long the pieces are followed", default=4.0, min=0.1, soft_max=10.0, max=60.0,
        precision=1)
    same_pieces: BoolProperty(  # type: ignore[valid-type]
        name="Keep These Pieces", description="Break it another way in the pieces it has, which is quicker, and not into "
        "new ones", default=False)
    target: EnumProperty(  # type: ignore[valid-type]
        name="For", items=[("UE5", "Unreal", "Unreal Engine 5"), ("UNITY", "Unity", "Unity"), ("GODOT", "Godot", "Godot 4")])
    what: EnumProperty(  # type: ignore[valid-type]
        name="As", items=[
            ("ANIMATION", "Animation", "It breaks in the game as it does here: one model with a bone for each piece"),
            ("PIECES", "Loose Pieces", "Each piece by itself with a collider, for the game's own physics")])
    folder: StringProperty(  # type: ignore[valid-type]
        name="Folder", description="A folder for this one thing; // is where the .blend file is", subtype='DIR_PATH',
        default="//broken/")


def _done(operator: bpy.types.Operator, action: Callable[[], Any]) -> Any:
    """Run something that may take a moment; its answer, or None with the reason reported."""
    bpy.context.window.cursor_set('WAIT')
    try:
        return action()
    except (MemoryError, OSError, RuntimeError, TypeError, ValueError) as error:
        cause = error.__cause__ if type(error).__name__ == "RolledBack" and error.__cause__ else error
        operator.report({'ERROR'}, str(cause) or "Not enough memory")
        return None
    finally:
        bpy.context.window.cursor_set('DEFAULT')


def _broken_of(obj: bpy.types.Object | None) -> bpy.types.Object | None:
    """The empty of what is broken, from it or one of its pieces."""
    if obj is None or RECORD in obj:
        return obj
    return obj.parent if (PIECE in obj or WHOLE in obj) and obj.parent is not None and RECORD in obj.parent else None


def _breakable(obj: bpy.types.Object) -> bool:
    return RECORD in obj or obj.type in _SURFACES or (obj.type == 'EMPTY' and bool(obj.children))


def _chosen(context: bpy.types.Context, way: str) -> tuple[list[bpy.types.Object], list[bpy.types.Object]]:
    """What is to break, and for a ram what goes through it: the active object breaks, and the others go."""
    selected = list(dict.fromkeys(_broken_of(obj) or obj for obj in context.selected_objects if _breakable(obj)))
    if way != "RAM":
        return selected, []
    active = _broken_of(context.active_object) or context.active_object
    if active is None or active not in selected:
        return [], selected
    return [active], [obj for obj in selected if obj != active]


class AGENT_BRIDGE_OT_break(bpy.types.Operator):  # type: ignore[misc]
    """Break what is selected"""

    bl_idname = "agent_bridge.break_thing"
    bl_label = "Break"
    bl_options = {'UNDO'}  # noqa: RUF012 (Blender reads a plain set of option names)

    way: EnumProperty(name="Way", items=_WAYS, options={'SKIP_SAVE'})  # type: ignore[valid-type]
    aimed: BoolProperty(options={'SKIP_SAVE', 'HIDDEN'})  # type: ignore[valid-type]
    at: FloatVectorProperty(name="At", subtype='TRANSLATION', options={'SKIP_SAVE'})  # type: ignore[valid-type]
    direction: FloatVectorProperty(name="Direction", subtype='DIRECTION', options={'SKIP_SAVE'})  # type: ignore[valid-type]

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        if context.mode != 'OBJECT':
            cls.poll_message_set("Go to Object Mode first")
            return False
        if not any(_breakable(obj) for obj in context.selected_objects):
            cls.poll_message_set("Select what is to break")
            return False
        return True

    @classmethod
    def description(cls, _context: bpy.types.Context, properties: Any) -> str:
        more = {"HIT": ". Click on it where it is struck", "BLAST": ". Click on it where that is",
                "RAM": ". Select the moving object first, and then, with Shift, what it breaks"}
        return WAYS[properties.way].note + more.get(properties.way, "")

    def invoke(self, context: bpy.types.Context, _event: bpy.types.Event) -> set[str]:
        if self.way not in _AIMED or context.space_data is None or context.space_data.type != 'VIEW_3D':
            return self.execute(context)
        context.window.cursor_modal_set('CROSSHAIR')
        context.workspace.status_text_set("Click where it is struck. Enter: in the middle, Esc: not at all")
        context.window_manager.modal_handler_add(self)
        return {'RUNNING_MODAL'}

    def modal(self, context: bpy.types.Context, event: bpy.types.Event) -> set[str]:
        if event.type in {'ESC', 'RIGHTMOUSE'}:
            _let_go(context)
            return {'CANCELLED'}
        if event.type in {'RET', 'NUMPAD_ENTER'} and event.value == 'PRESS':
            _let_go(context)
            return self.execute(context)
        if event.type != 'LEFTMOUSE' or event.value != 'PRESS':
            return {'PASS_THROUGH'}  # the view can be turned meanwhile
        found = self._under(context, event)
        if found is None:
            self.report({'WARNING'}, "Click on what is to break")
            return {'RUNNING_MODAL'}
        self.at, self.direction = found
        self.aimed = True
        _let_go(context)
        return self.execute(context)

    def _under(self, context: bpy.types.Context, event: bpy.types.Event) -> tuple[Any, Any] | None:
        """Where the mouse points on what is to break, and which way one looks there."""
        region = next((r for r in context.area.regions if r.type == 'WINDOW'), None) if context.area else None
        if region is None:
            return None
        spot = (event.mouse_x - region.x, event.mouse_y - region.y)
        space = context.space_data.region_3d
        way = region_2d_to_vector_3d(region, space, spot)
        eye = region_2d_to_origin_3d(region, space, spot)
        targets = {o for obj in _chosen(context, self.way)[0] for o in (obj, *obj.children_recursive)}
        for _through in range(32):  # past what stands before it
            hit, place, _normal, _face, obj, _matrix = context.scene.ray_cast(context.evaluated_depsgraph_get(), eye, way)
            if not hit:
                return None
            if obj.original in targets:
                return place, way
            eye = place + way * 1e-4
        return None

    def execute(self, context: bpy.types.Context) -> set[str]:
        from agent import breaking

        given = context.scene.agent_break_panel
        targets, movers = _chosen(context, self.way)
        if not targets or (self.way == "RAM" and not movers):
            self.report({'ERROR'}, "Select the moving object first, and then, with Shift, what it breaks"
                        if self.way == "RAM" else "Select what is to break")
            return {'CANCELLED'}
        aim: dict[str, Any] = {}
        if self.aimed:
            aim["at"] = tuple(self.at)
            if self.way == "HIT":
                aim["direction"] = tuple(self.direction)
        more = {**aim, "strength": given.strength, "seconds": given.seconds}
        if movers:
            more["by"] = movers

        def smash() -> dict[str, Any]:
            if given.same_pieces and len(targets) == 1 and RECORD in targets[0]:
                return breaking.simulate(targets[0], self.way, **more)
            return breaking.smash(targets, self.way, pieces=given.pieces,
                                  material=None if given.material == "AUTO" else given.material, **more)

        made = _done(self, smash)
        if made is None:
            return {'CANCELLED'}
        _select(context, bpy.data.objects[made["broken"]])
        if made["breaks_at"] is None:
            self.report({'WARNING'}, "It holds: raise Strength")
        else:
            self.report({'INFO'}, f"{made['loose']} of {made['pieces']} pieces come off from frame {made['breaks_at']}: "
                                  "play the animation")
        return {'FINISHED'}


def _let_go(context: bpy.types.Context) -> None:
    context.window.cursor_modal_restore()
    context.workspace.status_text_set(None)


def _select(context: bpy.types.Context, obj: bpy.types.Object) -> None:
    from agent.breaking._out import without_lines

    without_lines()
    for other in context.selected_objects:
        other.select_set(False)
    obj.select_set(True)
    context.view_layer.objects.active = obj


class AGENT_BRIDGE_OT_break_shatter(bpy.types.Operator):  # type: ignore[misc]
    """Only make the pieces, without movement. They stay where they are, to be moved by hand or by a simulation"""

    bl_idname = "agent_bridge.break_shatter"
    bl_label = "Only Pieces"
    bl_options = {'UNDO'}  # noqa: RUF012 (Blender reads a plain set of option names)

    poll = AGENT_BRIDGE_OT_break.poll

    def execute(self, context: bpy.types.Context) -> set[str]:
        from agent import breaking

        given = context.scene.agent_break_panel
        made = _done(self, lambda: breaking.shatter(_chosen(context, "HIT")[0], given.pieces, material=None if
                                                    given.material == "AUTO" else given.material))
        if made is None:
            return {'CANCELLED'}
        _select(context, bpy.data.objects[made["broken"]])
        self.report({'INFO'}, f"{made['pieces']} pieces, {made['mass']:,.0f} kg")
        return {'FINISHED'}


class AGENT_BRIDGE_OT_break_mend(bpy.types.Operator):  # type: ignore[misc]
    """Put it back together: the pieces go, and what it was is shown again"""

    bl_idname = "agent_bridge.break_mend"
    bl_label = "Mend"
    bl_options = {'UNDO'}  # noqa: RUF012 (Blender reads a plain set of option names)

    def execute(self, context: bpy.types.Context) -> set[str]:
        from agent import breaking

        empty = _broken_of(context.active_object)
        done = None if empty is None else _done(self, lambda: breaking.mend(empty))
        if done is None:
            return {'CANCELLED'}
        for name in done["restored"]:
            bpy.data.objects[name].select_set(True)
            context.view_layer.objects.active = bpy.data.objects[name]
        return {'FINISHED'}


class AGENT_BRIDGE_OT_break_export(bpy.types.Operator):  # type: ignore[misc]
    """Write it for the game engine, with its materials as pictures and the weight of each piece"""

    bl_idname = "agent_bridge.break_export"
    bl_label = "Export"

    def execute(self, context: bpy.types.Context) -> set[str]:
        from agent import breaking

        given, empty = context.scene.agent_break_panel, _broken_of(context.active_object)
        if empty is None:
            return {'CANCELLED'}
        if given.folder.startswith("//") and not bpy.data.filepath:
            self.report({'ERROR'}, "Save the .blend file first, or choose another folder")
            return {'CANCELLED'}
        done = _done(self, lambda: breaking.export(empty, given.folder, given.target, what=given.what))
        if done is None:
            return {'CANCELLED'}
        self.report({'INFO'}, f"{len(done['files'])} files in {bpy.path.abspath(given.folder)}")
        for note in done["notes"]:
            self.report({'INFO'}, note)
        return {'FINISHED'}


class AGENT_BRIDGE_PT_break(bpy.types.Panel):  # type: ignore[misc]
    """Break things into pieces that fit each other"""

    bl_label = "Break"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "Agent"
    bl_order = 2
    bl_options = {'DEFAULT_CLOSED'}  # noqa: RUF012 (Blender reads a plain set of option names)

    def draw(self, context: bpy.types.Context) -> None:
        layout, given = self.layout, context.scene.agent_break_panel
        empty = _broken_of(context.active_object) if context.active_object in context.selected_objects else None
        kept = empty is not None and given.same_pieces
        if empty is not None:
            _draw_broken(layout, empty, given)
        column = layout.column(align=True)
        column.use_property_split = True
        column.use_property_decorate = False
        making = column.column(align=True)
        making.enabled = not kept
        making.prop(given, "material")
        making.prop(given, "pieces")
        column.prop(given, "strength")
        column.prop(given, "seconds")
        grid = layout.grid_flow(row_major=True, columns=2, even_columns=True, align=True)
        for name, way in WAYS.items():
            grid.operator("agent_bridge.break_thing", text=way.label, icon=way.icon).way = name
        grid.operator("agent_bridge.break_shatter", icon='STICKY_UVS_DISABLE')
        layout.label(text=f"Breaks at the current frame, {context.scene.frame_current}")
        if empty is None:
            return
        header, body = layout.panel("agent_break_export", default_closed=True)
        header.label(text="For a Game")
        if body is not None:
            column = body.column()
            column.use_property_split = True
            column.use_property_decorate = False
            column.prop(given, "target")
            column.prop(given, "what")
            column.prop(given, "folder")
            body.operator("agent_bridge.break_export", icon='EXPORT')


def _draw_broken(layout: bpy.types.UILayout, empty: bpy.types.Object, given: Any) -> None:
    try:
        record = json.loads(str(empty[RECORD]))
    except json.JSONDecodeError:
        record = {}
    row = layout.row()
    row.label(text=empty.name, icon='STICKY_UVS_DISABLE')
    row.operator("agent_bridge.break_mend", icon='LOOP_BACK')
    if record.get("breaks_at") is not None:
        layout.label(text=f"{WAYS[record['way']].label}, frames {record['breaks_at']} to {record['frames'][1]}")
    layout.prop(given, "same_pieces")


classes = (
    AGENT_BRIDGE_PG_break,
    AGENT_BRIDGE_OT_break,
    AGENT_BRIDGE_OT_break_shatter,
    AGENT_BRIDGE_OT_break_mend,
    AGENT_BRIDGE_OT_break_export,
    AGENT_BRIDGE_PT_break,
)


def register() -> None:
    bpy.types.Scene.agent_break_panel = PointerProperty(type=AGENT_BRIDGE_PG_break)


def unregister() -> None:
    del bpy.types.Scene.agent_break_panel
