# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""
The Create panel (3D view sidebar, "Agent" tab; also Add > Agent): pick a thing, a town, a rock,
a character's hair, and press Make (``agent.create``). While something it made is selected, a second
panel has that thing's own settings: a slider makes it again as it moves, or, where that takes
seconds, once Update is pressed.
"""

# No ``from __future__ import annotations``: Blender reads the classes' property annotations as
# the property objects themselves.

__all__ = (
    "classes",
    "register",
    "unregister",
)

import json
import random
from collections.abc import Sequence
from typing import Any

import bpy
from agent._things import ON, THINGS, Setting, Thing, read, thing_of
from bpy.props import (
    BoolProperty,
    EnumProperty,
    FloatProperty,
    FloatVectorProperty,
    IntProperty,
    PointerProperty,
    StringProperty,
)

from .framing import bring_into_view
from .styles_panel import Styles

#: The first steps, with pictures.
_GUIDE = "https://github.com/bwiemz/Ai_assisted_blender/blob/main/doc/agent/guide.md"
#: Settings asked for but not made yet, on the thing, as JSON.
_DRAFT = "agent_create_draft"
#: A thing that took longer than this to make waits for Update, in seconds.
_LIVE = 0.45
#: Why a thing could not be made with its draft, by the object's session id.
_refused: dict[int, str] = {}

#: A character's sliders, grouped by how their names start.
_BODY_GROUPS = (
    ("Eyes", ("eye_",)), ("Brows", ("brow_",)), ("Nose", ("nose_",)), ("Mouth", ("mouth_", "lip_")),
    ("Jaw and Cheeks", ("jaw_", "chin_", "cheek")), ("Ears", ("ear_",)), ("Head", ("head_", "face_", "forehead_")),
    ("Body", ("neck_", "shoulder_", "chest", "waist", "hips", "torso_", "arm_", "hand_", "leg_", "thigh_", "calf_",
              "foot_")),
    ("Build", ("build_",)),
)


def _title(name: str) -> str:
    return name.replace("_", " ").title()


# -- A made thing's settings, as properties -------------------------------------------------------


def _draft(obj: bpy.types.Object) -> dict[str, Any]:
    raw = obj.get(_DRAFT)
    return json.loads(raw) if isinstance(raw, str) else {}


def _held(obj: bpy.types.Object, setting: Setting) -> Any:
    """A setting's value: what was asked for, else what the thing was made with."""
    draft = _draft(obj)
    if setting.key in draft:
        return draft[setting.key]
    record = read(obj)
    return setting.default if record is None else record["settings"].get(setting.key, setting.default)


def _update(obj: bpy.types.Object, *, force: bool = False) -> str:
    """Make a thing again with what was asked for; why not, or nothing."""
    from agent import create

    try:
        create.change(obj, _draft(obj), force=force)
    except (MemoryError, RuntimeError, TypeError, ValueError) as error:
        cause = error.__cause__ if type(error).__name__ == "RolledBack" and error.__cause__ else error
        found = bpy.data.objects.get(obj.name) if type(error).__name__ != "RolledBack" else None
        reason = str(cause) or "Not enough memory"
        if found is not None:
            _refused[found.session_uid] = reason
        return reason
    if _DRAFT in obj:
        del obj[_DRAFT]
    _refused.pop(obj.session_uid, None)
    return ""


def _ask(obj: bpy.types.Object, setting: Setting, value: Any) -> None:
    """Take a new value for a setting, and make the thing again if that is quick."""
    if value == _held(obj, setting):
        return
    record = read(obj)
    if record is None:
        return
    obj[_DRAFT] = json.dumps({**_draft(obj), setting.key: value})
    thing = THINGS[record["kind"]]
    if thing.slow or thing.fixed or record.get("seconds", 0.0) > _LIVE or obj.mode != 'OBJECT':
        return
    from agent import create

    if not create.edited(obj):
        _update(obj)


def _follow(group: Any, kind: str) -> None:
    """Give a kind's other settings what its new style says of them, and take back what the last one said."""
    from agent import themes

    usual = {setting.key: setting.default for setting in THINGS[kind].settings}
    for key, value in json.loads(group.of_style or "{}").items():
        if getattr(group, key) == value:  # you have not changed it since
            setattr(group, key, usual[key])
    said = {} if group.style == "MIXED" else {key: value for key, value in themes.settings(group.style, kind).items()
                                              if key != "style"}
    for key, value in said.items():
        setattr(group, key, value)
    group.of_style = json.dumps({key: getattr(group, key) for key in said})


def _style_property(kind: str, setting: Setting, options: dict[str, Any], *, of_thing: bool) -> Any:
    """The property of a setting that takes a style: its choices go on with your own."""
    styles = Styles([(name, _title(name), "") for name in setting.choices])
    if of_thing:
        options["get"] = lambda self: styles.number(_held(self.id_data, setting))
        options["set"] = lambda self, value: _ask(self.id_data, setting, styles.name(value))
    else:
        options["update"] = lambda self, _context: _follow(self, kind)
    return EnumProperty(items=styles.items(), default=styles.number(str(setting.default)), **options)


def _property(kind: str, setting: Setting, *, of_thing: bool) -> Any:
    """The Blender property of a setting: stored in its group, or read from and made on the thing."""
    default: Any = setting.default
    options: dict[str, Any] = {"name": setting.label, "description": setting.note}
    if setting.styles:
        return _style_property(kind, setting, options, of_thing=of_thing)
    choices = [(name, _title(name), "") for name in setting.choices]
    if of_thing:
        options["get"] = lambda self: _held(self.id_data, setting)
        options["set"] = lambda self, value: _ask(self.id_data, setting, value)
        if isinstance(default, str):
            order = list(setting.choices)
            options["get"] = lambda self: order.index(_held(self.id_data, setting))
            options["set"] = lambda self, value: _ask(self.id_data, setting, order[value])
        elif isinstance(default, tuple):
            options["set"] = lambda self, value: _ask(self.id_data, setting, list(value))
        elif isinstance(default, float):  # not the tail of digits single precision leaves
            options["set"] = lambda self, value: _ask(self.id_data, setting, round(value, 5))
    if isinstance(default, bool):
        return BoolProperty(default=default, **options)
    if isinstance(default, str):
        return EnumProperty(items=choices, default=default, **options)
    if isinstance(default, tuple):
        return FloatVectorProperty(default=default, size=3, min=0.0, max=1.0, subtype='COLOR', **options)
    options.update(min=setting.low, max=setting.high, soft_max=setting.reach or setting.high)
    if isinstance(default, int):
        return IntProperty(default=default, **options)
    return FloatProperty(default=default, step=5, precision=3 if setting.metres else 2,
                         unit='LENGTH' if setting.metres else 'NONE', **options)


def _group(kind: str, thing: Thing, *, of_thing: bool) -> type:
    """The property group with a thing's settings."""
    name = f"AGENT_BRIDGE_PG_{'made' if of_thing else 'create'}_{kind.lower()}"
    return type(name, (bpy.types.PropertyGroup,), {"__annotations__": {
        "of_style": StringProperty(options={'HIDDEN'}),  # what its style said of the other settings, as JSON
        **{setting.key: _property(kind, setting, of_thing=of_thing) for setting in thing.settings}}})


def _all(name: str, groups: dict[str, type], extra: dict[str, Any]) -> type:
    """The property group that holds one group per kind."""
    return type(name, (bpy.types.PropertyGroup,), {"__annotations__": {
        **extra, **{kind.lower(): PointerProperty(type=group) for kind, group in groups.items()}}})


_new = {kind: _group(kind, thing, of_thing=False) for kind, thing in THINGS.items()}
_made = {kind: _group(kind, thing, of_thing=True) for kind, thing in THINGS.items()}
_KINDS = [(kind, thing.label, thing.note, thing.icon, k) for k, (kind, thing) in enumerate(THINGS.items())]

AGENT_BRIDGE_PG_create = _all("AGENT_BRIDGE_PG_create", _new, {
    "kind": EnumProperty(name="Thing", items=_KINDS, default="TOWN", description="What to make")})
AGENT_BRIDGE_PG_made = _all("AGENT_BRIDGE_PG_made", _made, {})


# -- What is selected -----------------------------------------------------------------------------


def _selected(context: bpy.types.Context) -> bpy.types.Object | None:
    """The made thing that is selected, or the one that follows the selected curve."""
    obj = context.active_object
    if obj is None or not obj.select_get():
        return None
    found = thing_of(obj)
    if found is None and obj.type == 'CURVE':
        found = next((other for other in context.scene.objects if other.get(ON) == obj), None)
    return found


def _character(context: bpy.types.Context) -> bpy.types.Object | None:
    """The character that is selected, or wears what is."""
    obj = context.active_object
    while obj is not None:
        if "agent_hero" in obj:
            return obj
        worn = next((child for child in obj.children if "agent_hero" in child), None)
        if worn is not None:
            return worn
        obj = obj.parent
    return None


def _base(context: bpy.types.Context, thing: Thing) -> bpy.types.Object | None:
    obj = context.active_object
    if thing.needs == "PATH":
        return obj if obj is not None and obj.type == 'CURVE' and obj.select_get() else None
    return _character(context) if thing.needs == "CHARACTER" else None


def _select(context: bpy.types.Context, objects: Sequence[bpy.types.Object]) -> None:
    for other in context.selected_objects:
        other.select_set(False)
    for obj in objects:
        obj.select_set(True)
    context.view_layer.objects.active = objects[0]


def _show(context: bpy.types.Context, obj: bpy.types.Object, *, framed: bool = False, alone: bool = False) -> None:
    """Select a thing alone; with ``framed``, bring it into view when it is not, or in any case the first in a scene."""
    space = context.space_data
    record = read(obj) or {}
    if framed:
        from agent import create

        pieces = [piece for piece in create.pieces_of(obj) if piece.visible_get()]
        _ = bring_into_view(context, pieces, always=alone)
    if framed and record.get("settings", {}).get("see_in") and isinstance(space, bpy.types.SpaceView3D):
        space.shading.show_backface_culling = True  # or its near walls hide what is in it
    _select(context, [obj])


# -- Operators ------------------------------------------------------------------------------------


class AGENT_BRIDGE_OT_create(bpy.types.Operator):  # type: ignore[misc]
    """Make it, with the settings in the Create panel"""

    bl_idname = "agent_bridge.create"
    bl_label = "Make"
    bl_options = {'UNDO'}  # noqa: RUF012 (Blender reads a plain set of option names)

    kind: EnumProperty(name="Thing", items=_KINDS, options={'SKIP_SAVE'})  # type: ignore[valid-type]

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        if context.mode != 'OBJECT':
            cls.poll_message_set("Go to Object Mode first")
            return False
        return True

    @classmethod
    def description(cls, _context: bpy.types.Context, properties: Any) -> str:
        return THINGS[properties.kind].note

    def execute(self, context: bpy.types.Context) -> set[str]:
        from agent import create

        thing = THINGS[self.kind]
        group = getattr(context.scene.agent_create, self.kind.lower())
        given = {setting.key: tuple(getattr(group, setting.key)) if isinstance(setting.default, tuple)
                 else getattr(group, setting.key) for setting in thing.settings}
        base = _base(context, thing)
        if thing.needs == "CHARACTER" and base is None:
            self.report({'ERROR'}, f"{thing.label} goes on a character: make one, or select it")
            return {'CANCELLED'}
        alone = not any(obj.type == 'MESH' and obj.visible_get() for obj in context.view_layer.objects)
        context.window.cursor_set('WAIT')
        try:
            made = create.make(self.kind, given, on=base)
        except (MemoryError, RuntimeError, ValueError) as error:
            cause = error.__cause__ if type(error).__name__ == "RolledBack" and error.__cause__ else error
            self.report({'ERROR'}, str(cause) or "Not enough memory: a smaller one needs less")
            return {'CANCELLED'}
        finally:
            bpy.context.window.cursor_set('DEFAULT')
        _show(bpy.context, bpy.data.objects[made["object"]], framed=True, alone=alone)
        self.report({'INFO'}, f"Made {made['object']} in {made['seconds']:.1f} s")
        return {'FINISHED'}


class AGENT_BRIDGE_OT_create_update(bpy.types.Operator):  # type: ignore[misc]
    """Make the thing again with these settings, along its curve or on its character as it is now"""

    bl_idname = "agent_bridge.create_update"
    bl_label = "Update"
    bl_options = {'UNDO'}  # noqa: RUF012 (Blender reads a plain set of option names)

    force: BoolProperty(options={'HIDDEN', 'SKIP_SAVE'})  # type: ignore[valid-type]

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        if context.mode != 'OBJECT':
            cls.poll_message_set("Go to Object Mode first")
            return False
        return _selected(context) is not None

    def invoke(self, context: bpy.types.Context, event: bpy.types.Event) -> set[str]:
        if self.force:
            return context.window_manager.invoke_confirm(
                self, event, title="Make It Again?", confirm_text="Make Again",
                message="Your own edits to it will be lost")
        return self.execute(context)

    def execute(self, context: bpy.types.Context) -> set[str]:
        obj = _selected(context)
        assert obj is not None  # poll
        name = obj.name
        context.window.cursor_set('WAIT')
        try:
            reason = _update(obj, force=self.force)
        finally:
            bpy.context.window.cursor_set('DEFAULT')
        if reason:
            self.report({'ERROR'}, reason)
            return {'CANCELLED'}
        _show(bpy.context, bpy.data.objects[name])
        return {'FINISHED'}


class AGENT_BRIDGE_OT_create_discard(bpy.types.Operator):  # type: ignore[misc]
    """Go back to the settings it was made with"""

    bl_idname = "agent_bridge.create_discard"
    bl_label = "Discard Changes"
    bl_options = {'UNDO'}  # noqa: RUF012 (Blender reads a plain set of option names)

    def execute(self, context: bpy.types.Context) -> set[str]:
        obj = _selected(context)
        if obj is None or _DRAFT not in obj:
            return {'CANCELLED'}
        del obj[_DRAFT]
        _refused.pop(obj.session_uid, None)
        return {'FINISHED'}


class AGENT_BRIDGE_OT_create_select(bpy.types.Operator):  # type: ignore[misc]
    """Select all of it, to move it whole"""

    bl_idname = "agent_bridge.create_select"
    bl_label = "Select All of It"
    bl_options = {'UNDO'}  # noqa: RUF012 (Blender reads a plain set of option names)

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return context.mode == 'OBJECT' and _selected(context) is not None

    def execute(self, context: bpy.types.Context) -> set[str]:
        from agent import create

        _select(context, [obj for obj in create.pieces_of(_selected(context)) if obj.visible_get()])
        return {'FINISHED'}


class AGENT_BRIDGE_OT_create_seed(bpy.types.Operator):  # type: ignore[misc]
    """Another one of the kind"""

    bl_idname = "agent_bridge.create_seed"
    bl_label = "Another Seed"
    bl_options = {'UNDO'}  # noqa: RUF012 (Blender reads a plain set of option names)

    of_thing: BoolProperty(options={'HIDDEN'})  # type: ignore[valid-type]

    def execute(self, context: bpy.types.Context) -> set[str]:
        seed = random.randrange(1, 10_000)
        if self.of_thing:
            obj = _selected(context)
            if obj is None:
                return {'CANCELLED'}
            getattr(obj.agent_made, read(obj)["kind"].lower()).seed = seed
        else:
            given = context.scene.agent_create
            getattr(given, given.kind.lower()).seed = seed
        return {'FINISHED'}


# -- Panels ---------------------------------------------------------------------------------------


def _draw_settings(layout: bpy.types.UILayout, group: Any, thing: Thing, *, of_thing: bool) -> None:
    layout.use_property_split = True
    layout.use_property_decorate = False
    column = layout.column(align=True)
    for setting in thing.settings:
        if any(getattr(group, key) not in values for key, values in setting.only.items()):
            continue
        slider = isinstance(setting.default, float) and setting.high == 1.0
        if setting.key == "seed":
            row = column.row(align=True)
            row.prop(group, setting.key)
            row.operator("agent_bridge.create_seed", text="", icon='FILE_REFRESH').of_thing = of_thing
        else:
            column.prop(group, setting.key, slider=slider)


class AGENT_BRIDGE_PT_create(bpy.types.Panel):  # type: ignore[misc]
    """Things to make, and the button that makes them"""

    bl_idname = "AGENT_BRIDGE_PT_create"
    bl_label = "Create"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "Agent"
    bl_order = 0

    def draw_header_preset(self, _context: bpy.types.Context) -> None:
        self.layout.operator("wm.url_open", text="", icon='HELP', emboss=False).url = _GUIDE

    def draw(self, context: bpy.types.Context) -> None:
        layout = self.layout
        given = context.scene.agent_create
        grid = layout.grid_flow(row_major=True, columns=2, even_columns=True, align=True)
        for kind in THINGS:
            grid.prop_enum(given, "kind", kind)
        thing = THINGS[given.kind]
        base = _base(context, thing)
        header, body = layout.panel("agent_create_settings", default_closed=True)
        header.label(text=f"{thing.label} Settings")
        if body is not None:
            _draw_settings(body, getattr(given, given.kind.lower()), thing, of_thing=False)
        column = layout.column()
        if thing.needs == "PATH":
            column.label(text=f"Along {base.name}" if base else "Select a curve, or get one to bend", icon='CURVE_DATA')
        elif thing.needs == "CHARACTER":
            column.label(text=f"On {base.name}" if base else "Make or select a character first", icon='ARMATURE_DATA')
        row = column.row()
        row.scale_y = 1.4
        row.enabled = thing.needs != "CHARACTER" or base is not None
        row.operator("agent_bridge.create", text=f"Make {thing.label}", icon=thing.icon).kind = given.kind


class AGENT_BRIDGE_PT_made(bpy.types.Panel):  # type: ignore[misc]
    """The settings of the selected thing"""

    bl_label = ""
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "Agent"
    bl_order = 1

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        obj = _selected(context)
        return obj is not None and read(obj)["kind"] != "ANIMAL"  # it has a panel of its own

    def draw_header(self, context: bpy.types.Context) -> None:
        obj = _selected(context)
        if obj is not None:
            self.layout.label(text=f"Change {obj.name}", icon=THINGS[read(obj)["kind"]].icon)

    def draw(self, context: bpy.types.Context) -> None:
        obj = _selected(context)
        record = read(obj)
        kind, thing = record["kind"], THINGS[record["kind"]]
        layout = self.layout
        if thing.fixed:
            self._draw_character(layout, obj)
            return
        if context.mode != 'OBJECT':
            layout.label(text="Go to Object Mode to change it", icon='INFO')
            return
        from agent import create

        edited = create.edited(obj)
        if edited:
            box = layout.box()
            box.label(text="You edited it by hand", icon='INFO')
            box.label(text="Making it again loses that")
        if record.get("pieces"):
            layout.operator("agent_bridge.create_select", icon='SELECT_SET')
        _draw_settings(layout, getattr(obj.agent_made, kind.lower()), thing, of_thing=True)
        if thing.needs == "CHARACTER":
            self._draw_outline(layout, obj)
        if obj.session_uid in _refused and _DRAFT in obj:
            box = layout.box()
            box.alert = True
            words, line = _refused[obj.session_uid].split(), ""
            for word in [*words[:40], ""]:  # the panel does not wrap text
                if line and (not word or len(line) + len(word) > 34):
                    box.label(text=line)
                    line = ""
                line = f"{line} {word}".strip()
        waiting = _DRAFT in obj
        if waiting or edited or thing.needs:
            row = layout.row(align=True)
            row.scale_y = 1.4
            text = "Make Again" if edited else "Update" if waiting else (
                "Follow the Curve Again" if thing.needs == "PATH" else "Fit Again")
            row.operator("agent_bridge.create_update", text=text, icon='FILE_REFRESH', depress=waiting).force = edited
            if waiting:
                row.operator("agent_bridge.create_discard", text="", icon='X')

    @staticmethod
    def _draw_outline(layout: bpy.types.UILayout, obj: bpy.types.Object) -> None:
        from agent import toon

        shell = toon.outline_modifier(obj)
        if shell is not None:
            layout.prop(shell, "show_viewport", text="Outline")

    @staticmethod
    def _draw_character(layout: bpy.types.UILayout, obj: bpy.types.Object) -> None:
        keys = obj.data.shape_keys
        if keys is None:
            layout.label(text="It has no sliders left", icon='INFO')
            return
        layout.use_property_split = True
        layout.use_property_decorate = False
        for label, starts in _BODY_GROUPS:
            blocks = [block for block in keys.key_blocks if block.name.startswith(starts)]
            if not blocks:
                continue
            header, body = layout.panel(f"agent_character_{label.lower().replace(' ', '_')}", default_closed=True)
            header.label(text=label)
            if body is not None:
                column = body.column(align=True)
                for block in blocks:
                    name = block.name.removeprefix("build_") if label == "Build" else block.name
                    column.prop(block, "value", text=_title(name), slider=True)
        AGENT_BRIDGE_PT_made._draw_outline(layout, obj)


class AGENT_BRIDGE_MT_create(bpy.types.Menu):  # type: ignore[misc]
    """Things to make, with the settings in the Create panel"""

    bl_label = "Agent"

    def draw(self, _context: bpy.types.Context) -> None:
        for kind, thing in THINGS.items():
            self.layout.operator("agent_bridge.create", text=thing.label, icon=thing.icon).kind = kind


def _add_menu(menu: bpy.types.Menu, _context: bpy.types.Context) -> None:
    menu.layout.separator()
    menu.layout.menu("AGENT_BRIDGE_MT_create", icon='SHADERFX')


classes = (
    *_new.values(),
    *_made.values(),
    AGENT_BRIDGE_PG_create,
    AGENT_BRIDGE_PG_made,
    AGENT_BRIDGE_OT_create,
    AGENT_BRIDGE_OT_create_update,
    AGENT_BRIDGE_OT_create_discard,
    AGENT_BRIDGE_OT_create_select,
    AGENT_BRIDGE_OT_create_seed,
    AGENT_BRIDGE_PT_create,
    AGENT_BRIDGE_PT_made,
    AGENT_BRIDGE_MT_create,
)


def register() -> None:
    bpy.types.Scene.agent_create = PointerProperty(type=AGENT_BRIDGE_PG_create)
    bpy.types.Object.agent_made = PointerProperty(type=AGENT_BRIDGE_PG_made)
    bpy.types.VIEW3D_MT_add.append(_add_menu)


def unregister() -> None:
    bpy.types.VIEW3D_MT_add.remove(_add_menu)
    del bpy.types.Object.agent_made
    del bpy.types.Scene.agent_create
