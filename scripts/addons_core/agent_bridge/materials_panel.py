# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""
The Materials panel (3D view sidebar, "Agent" tab): pick a material by its picture and put it on what is
selected, or make one of a photo (``agent.materials``). While something with such a material is selected, its
sliders are here, and what lies over it: dirt, dust, moss, water, snow.
"""

# No ``from __future__ import annotations``: Blender reads the classes' property annotations as
# the property objects themselves.

__all__ = (
    "classes",
    "register",
    "unregister",
)

import random
from collections.abc import Callable
from pathlib import Path
from typing import Any

import bpy
import bpy.utils.previews
from agent._materials import COMMON, KINDS, READY, WEATHER, all_settings, read_record, value_of
from agent._things import Setting
from bpy.props import (
    BoolProperty,
    EnumProperty,
    FloatProperty,
    FloatVectorProperty,
    IntProperty,
    PointerProperty,
    StringProperty,
)

#: Pictures of the ready materials, one PNG each by its name (``tools/agent/material_pictures.py`` makes them).
_FOLDER = Path(__file__).parent / "looks"
_pictures: Any = None
#: What the picker offers; kept, as Blender does not keep an enum's texts.
_offered: list[tuple[str, str, str, int, int]] = []


def _title(name: str) -> str:
    return "UV Map" if name == "UV" else name.replace("_", " ").title()


# -- A material's settings, as properties ---------------------------------------------------------


def _give(material: bpy.types.Material, key: str, value: Any) -> None:
    from agent import materials

    materials.change(material, {key: value})


def _property(kind: str, setting: Setting) -> Any:
    """The Blender property of a setting, read from and written to the material's nodes."""
    default: Any = setting.default

    def held(group: Any) -> Any:
        record = read_record(group.id_data)
        return default if record is None or record["kind"] != kind else value_of(group.id_data, record, setting)

    options: dict[str, Any] = {"name": setting.label, "description": setting.note, "get": held, "options": set(),
                               "set": lambda group, value: _give(group.id_data, setting.key, value)}
    if isinstance(default, bool):
        return BoolProperty(default=default, **options)
    if isinstance(default, str):
        order = list(setting.choices)
        options |= {"get": lambda group: order.index(held(group)),
                    "set": lambda group, value: _give(group.id_data, setting.key, order[value])}
        return EnumProperty(items=[(name, _title(name), "") for name in order], default=default, **options)
    if isinstance(default, tuple):
        options["set"] = lambda group, value: _give(group.id_data, setting.key, list(value))
        return FloatVectorProperty(default=default, size=3, min=0.0, max=1.0, subtype='COLOR', **options)
    options.update(min=setting.low, max=setting.high, soft_max=setting.reach or setting.high)
    if isinstance(default, int):
        return IntProperty(default=default, **options)
    options["set"] = lambda group, value: _give(group.id_data, setting.key, round(value, 5))
    return FloatProperty(default=default, step=5, precision=4 if setting.metres else 2,
                         unit='LENGTH' if setting.metres else 'NONE', **options)


_groups = {kind: type(f"AGENT_BRIDGE_PG_look_{kind.lower()}", (bpy.types.PropertyGroup,), {"__annotations__": {
    setting.key: _property(kind, setting) for setting in all_settings(kind)}}) for kind in KINDS}
AGENT_BRIDGE_PG_look = type("AGENT_BRIDGE_PG_look", (bpy.types.PropertyGroup,), {"__annotations__": {
    kind.lower(): PointerProperty(type=group) for kind, group in _groups.items()}})


def _ready(_self: object, _context: bpy.types.Context | None) -> list[tuple[str, str, str, int, int]]:
    """The ready materials with their pictures."""
    if not _offered and _pictures is not None:
        for k, (name, ready) in enumerate(READY.items()):
            path = _FOLDER / f"{name}.png"
            picture = _pictures.load(name, str(path), 'IMAGE').icon_id if path.is_file() else 0
            _offered.append((name, ready.label, KINDS[ready.kind].note, picture, k))
    return _offered


# -- What is selected -----------------------------------------------------------------------------


def _takers(context: bpy.types.Context) -> list[bpy.types.Object]:
    """The selected objects a material can go on."""
    found = [obj for obj in context.selected_objects if obj.type in {'MESH', 'CURVE', 'SURFACE', 'META', 'FONT'}
             and obj.data is not None and obj.data.library is None]
    edited = context.edit_object
    return [edited] if edited is not None and edited.type == 'MESH' else found


def _shown(context: bpy.types.Context) -> bpy.types.Material | None:
    obj = context.active_object
    return obj.active_material if obj is not None and (obj.select_get() or obj.mode != 'OBJECT') else None


def _put(operator: bpy.types.Operator, context: bpy.types.Context, make: Callable[[dict[str, Any]], dict[str, Any]]
         ) -> set[str]:
    """Make a material on what is selected: whole objects, one slot, or the selected faces."""
    objects = _takers(context)
    where: dict[str, Any] = {"on": objects} if objects else {}
    edited = context.edit_object
    try:
        if edited is not None and objects:
            _ = bpy.ops.object.mode_set(mode='OBJECT')
            where["faces"] = [face.index for face in edited.data.polygons if face.select]
            if not where["faces"]:
                raise ValueError("Select the faces it goes on, or leave Edit Mode to put it on all of the object")
        elif len(objects) == 1 and len(objects[0].material_slots) > 1 and context.window_manager.agent_look_slot:
            where["slot"] = objects[0].active_material_index
        made = make(where)
        if edited is not None and "faces" in where:
            held = [slot.material.name if slot.material else "" for slot in edited.material_slots]
            edited.active_material_index = held.index(made["material"])
    except (MemoryError, OSError, RuntimeError, TypeError, ValueError) as error:
        operator.report({'ERROR'}, str(error) or "Not enough memory")
        return {'CANCELLED'}
    finally:
        if edited is not None and context.mode == 'OBJECT':
            _ = bpy.ops.object.mode_set(mode='EDIT')
    if not objects:
        operator.report({'INFO'}, f"Made {made['material']}; nothing is selected to put it on")
        bpy.data.materials[made["material"]].use_fake_user = True
    for note in made.get("notes", ()):
        operator.report({'WARNING'}, note)
    return {'FINISHED'}


# -- Operators ------------------------------------------------------------------------------------


class AGENT_BRIDGE_OT_look_put(bpy.types.Operator):  # type: ignore[misc]
    """Put this material on what is selected: whole objects, or in Edit Mode the selected faces"""

    bl_idname = "agent_bridge.look_put"
    bl_label = "Put on Selected"
    bl_options = {'UNDO'}  # noqa: RUF012 (Blender reads a plain set of option names)

    which: StringProperty(options={'HIDDEN', 'SKIP_SAVE'})  # type: ignore[valid-type]

    def execute(self, context: bpy.types.Context) -> set[str]:
        from agent import materials

        which = self.which or context.window_manager.agent_look_ready
        return _put(self, context, lambda where: materials.make(which, **where))


class AGENT_BRIDGE_OT_look_photo(bpy.types.Operator):  # type: ignore[misc]
    """Make a material of a photo of a surface, and put it on what is selected. Best taken straight on, in the shade"""

    bl_idname = "agent_bridge.look_photo"
    bl_label = "Make from Photo"
    bl_options = {'UNDO'}  # noqa: RUF012 (Blender reads a plain set of option names)

    filepath: StringProperty(subtype='FILE_PATH', options={'SKIP_SAVE'})  # type: ignore[valid-type]
    filter_image: BoolProperty(default=True, options={'HIDDEN', 'SKIP_SAVE'})  # type: ignore[valid-type]
    filter_folder: BoolProperty(default=True, options={'HIDDEN', 'SKIP_SAVE'})  # type: ignore[valid-type]
    width: FloatProperty(  # type: ignore[valid-type]
        name="Width in Life", description="How wide the piece of wall, ground or cloth in the photo is", default=1.0,
        min=0.001, max=1000.0, soft_max=5.0, unit='LENGTH')
    size: IntProperty(  # type: ignore[valid-type]
        name="Pixels", description="The longest side of its pictures, at most the photo's own", default=1024, min=64,
        max=8192)
    even: FloatProperty(  # type: ignore[valid-type]
        name="Even Out Light", description="Take out light and shade that lie across the photo", default=1.0, min=0.0,
        max=1.0, subtype='FACTOR')
    seamless: BoolProperty(  # type: ignore[valid-type]
        name="Repeat Without Seams", description="Cut the edges so that they meet", default=True)

    def invoke(self, context: bpy.types.Context, _event: bpy.types.Event) -> set[str]:
        context.window_manager.fileselect_add(self)
        return {'RUNNING_MODAL'}

    def execute(self, context: bpy.types.Context) -> set[str]:
        from agent import materials

        return _put(self, context, lambda where: materials.from_photo(
            self.filepath, width=self.width, size=self.size, even=self.even, seamless=self.seamless, **where))


class AGENT_BRIDGE_OT_look_own(bpy.types.Operator):  # type: ignore[misc]
    """Give what is selected its own copy, so that the sliders change only this"""

    bl_idname = "agent_bridge.look_own"
    bl_label = "Own Copy"
    bl_options = {'UNDO'}  # noqa: RUF012 (Blender reads a plain set of option names)

    def execute(self, context: bpy.types.Context) -> set[str]:
        shared = _shown(context)
        if shared is None:
            return {'CANCELLED'}
        own = shared.copy()
        for obj in {context.active_object, *_takers(context)}:
            for slot in obj.material_slots:
                if slot.material == shared:
                    slot.material = own
        return {'FINISHED'}


class AGENT_BRIDGE_OT_look_seed(bpy.types.Operator):  # type: ignore[misc]
    """Another one of the kind"""

    bl_idname = "agent_bridge.look_seed"
    bl_label = "Another Seed"
    bl_options = {'UNDO'}  # noqa: RUF012 (Blender reads a plain set of option names)

    def execute(self, context: bpy.types.Context) -> set[str]:
        material = _shown(context)
        if read_record(material) is None:
            return {'CANCELLED'}
        _give(material, "seed", random.randrange(1, 10_000))
        return {'FINISHED'}


class AGENT_BRIDGE_OT_look_view(bpy.types.Operator):  # type: ignore[misc]
    """Show materials in this view, in place of plain colours"""

    bl_idname = "agent_bridge.look_view"
    bl_label = "Show Materials in the View"

    def execute(self, context: bpy.types.Context) -> set[str]:
        if not isinstance(context.space_data, bpy.types.SpaceView3D):
            return {'CANCELLED'}
        context.space_data.shading.type = 'MATERIAL'
        return {'FINISHED'}


class AGENT_BRIDGE_OT_look_pictures(bpy.types.Operator):  # type: ignore[misc]
    """Bake what the object's materials look like to pictures (colour, roughness, metal, normals), as a game engine
    needs them, and use them in place of its materials"""

    bl_idname = "agent_bridge.look_pictures"
    bl_label = "Make Pictures for a Game"
    bl_options = {'UNDO'}  # noqa: RUF012 (Blender reads a plain set of option names)

    directory: StringProperty(subtype='DIR_PATH', options={'SKIP_SAVE'})  # type: ignore[valid-type]
    filter_folder: BoolProperty(default=True, options={'HIDDEN', 'SKIP_SAVE'})  # type: ignore[valid-type]
    # type: ignore[valid-type]
    size: IntProperty(name="Pixels", description="The pictures' side", default=2048, min=16, max=16384)
    replace: BoolProperty(  # type: ignore[valid-type]
        name="Use Them", description="Put a plain material with the pictures on the object", default=True)

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        obj = context.active_object
        if context.mode != 'OBJECT' or obj is None or obj.type != 'MESH' or not any(s.material
                                                                                    for s in obj.material_slots):
            cls.poll_message_set("Select a mesh with a material, in Object Mode")
            return False
        return True

    def invoke(self, context: bpy.types.Context, _event: bpy.types.Event) -> set[str]:
        context.window_manager.fileselect_add(self)
        return {'RUNNING_MODAL'}

    def execute(self, context: bpy.types.Context) -> set[str]:
        from agent import materials

        context.window.cursor_set('WAIT')
        try:
            made = materials.to_pictures(context.active_object, out_dir=self.directory, size=self.size,
                                         replace=self.replace)
        except (MemoryError, OSError, RuntimeError, TypeError, ValueError) as error:
            self.report({'ERROR'}, str(error) or "Not enough memory: smaller pictures need less")
            return {'CANCELLED'}
        finally:
            bpy.context.window.cursor_set('DEFAULT')
        self.report({'INFO'}, f"Wrote {len(made['files'])} pictures to {self.directory}")
        return {'FINISHED'}


# -- Panels ---------------------------------------------------------------------------------------


def _draw_settings(layout: bpy.types.UILayout, group: Any, settings: tuple[Setting, ...]) -> None:
    column = layout.column(align=True)
    column.use_property_split = True
    column.use_property_decorate = False
    for setting in settings:
        if setting.key == "edge" and not group.worn:
            continue
        row = column.row(align=True)
        row.prop(group, setting.key, slider=isinstance(setting.default, float) and setting.high == 1.0)
        if setting.key == "seed":
            row.operator("agent_bridge.look_seed", text="", icon='FILE_REFRESH')


class AGENT_BRIDGE_PT_look(bpy.types.Panel):  # type: ignore[misc]
    """Materials to put on what is selected, and the sliders of the one it has"""

    bl_label = "Materials"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "Agent"
    bl_order = 2
    bl_options = {'DEFAULT_CLOSED'}  # noqa: RUF012 (Blender reads a plain set of option names)

    def draw(self, context: bpy.types.Context) -> None:
        layout, manager = self.layout, context.window_manager
        layout.template_icon_view(manager, "agent_look_ready", show_labels=True, scale=5.0, scale_popup=5.0)
        objects = _takers(context)
        column = layout.column(align=True)
        ready = READY.get(manager.agent_look_ready)
        what = "Selected Faces" if context.edit_object in objects else "Selected" if objects else ""
        column.operator("agent_bridge.look_put", icon='MATERIAL', text=(
            f"Put {ready.label} on {what}" if what else f"Make {ready.label}") if ready else "Put on Selected")
        column.operator("agent_bridge.look_photo", icon='IMAGE_DATA', text="From a Photo...")
        if len(objects) == 1 and len(objects[0].material_slots) > 1 and context.edit_object is None:
            slot = objects[0].material_slots[objects[0].active_material_index]
            layout.prop(manager, "agent_look_slot", text=f"Only Where {slot.name or 'Slot'} Is")
        space = context.space_data
        if isinstance(space, bpy.types.SpaceView3D) and space.shading.type in {'SOLID', 'WIREFRAME'} and any(
                slot.material for obj in objects for slot in obj.material_slots):
            layout.operator("agent_bridge.look_view", icon='SHADING_TEXTURE')
        material = _shown(context)
        record = read_record(material)
        if material is None or record is None or material.library is not None:
            return
        layout.separator(type='LINE')
        row = layout.row(align=True)
        row.prop(material, "name", text="", icon='MATERIAL')
        users = material.users - material.use_fake_user
        if users > 1:
            row.operator("agent_bridge.look_own", text=f"On {users}", icon='DUPLICATE')
        kind = KINDS[record["kind"]]
        group = getattr(material.agent_look, record["kind"].lower())
        _draw_settings(layout, group, kind.settings)
        for title, settings, closed in (("Weather", WEATHER, False), ("Pattern", COMMON, True)):
            header, body = layout.panel(f"agent_look_{title.lower()}", default_closed=closed)
            header.label(text=title)
            if body is not None:
                _draw_settings(body, group, settings)
        if objects and objects[0].type == 'MESH':
            layout.operator("agent_bridge.look_pictures", icon='RENDER_STILL', text="Pictures for a Game...")


classes = (
    *_groups.values(),
    AGENT_BRIDGE_PG_look,
    AGENT_BRIDGE_OT_look_put,
    AGENT_BRIDGE_OT_look_photo,
    AGENT_BRIDGE_OT_look_own,
    AGENT_BRIDGE_OT_look_seed,
    AGENT_BRIDGE_OT_look_view,
    AGENT_BRIDGE_OT_look_pictures,
    AGENT_BRIDGE_PT_look,
)


def register() -> None:
    global _pictures
    _pictures = bpy.utils.previews.new()
    bpy.types.Material.agent_look = PointerProperty(type=AGENT_BRIDGE_PG_look)
    manager = bpy.types.WindowManager
    manager.agent_look_ready = EnumProperty(name="Material", description="Which material to put on", items=_ready)
    manager.agent_look_slot = BoolProperty(
        name="Only This Slot", description="Put it only where the object's active material is, not all over it")


def unregister() -> None:
    global _pictures
    del bpy.types.WindowManager.agent_look_slot
    del bpy.types.WindowManager.agent_look_ready
    del bpy.types.Material.agent_look
    _offered.clear()
    if _pictures is not None:
        bpy.utils.previews.remove(_pictures)
        _pictures = None
