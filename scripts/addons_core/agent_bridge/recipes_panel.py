# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""
The Recipes panel (3D view sidebar, "Agent" tab): what an AI made that came out well, kept to be made
again (``agent.recipes``). Pick one by its picture and press Make; while something a recipe made is
selected, its settings are there to change.
"""

# No ``from __future__ import annotations``: Blender reads the classes' property annotations as
# the property objects themselves.

__all__ = (
    "classes",
    "register",
    "unregister",
)

from typing import Any

import bpy
import bpy.utils.previews
from bpy.props import BoolProperty, EnumProperty, StringProperty

from .framing import bring_into_view

#: The recipes' pictures, by file and time.
_pictures: Any = None
#: The items last given to Blender, which does not keep their strings alive itself.
_items: list[tuple[str, str, str, int, int]] = []


def _picture(path: str | None) -> int:
    """The icon of a recipe's picture, read once."""
    if path is None or _pictures is None:
        return 0
    try:
        key = f"{path}:{bpy.path.abspath(path)}:{_changed(path)}"
        return int((_pictures[key] if key in _pictures else _pictures.load(key, path, 'IMAGE')).icon_id)
    except (KeyError, OSError, RuntimeError):
        return 0


def _changed(path: str) -> int:
    import os

    return os.stat(path).st_mtime_ns


def _recipes(_self: Any, _context: bpy.types.Context | None) -> list[tuple[str, str, str, int, int]]:
    from agent import recipes

    global _items
    found = recipes.find()["recipes"]
    # The number is what a file or an undo step keeps of the choice: it must not move when one is added.
    import zlib

    _items = [(recipe["name"], recipe["name"], recipe["about"], _picture(recipe["picture"]),
               zlib.crc32(recipe["name"].encode()) & 0x7FFFFFFF) for recipe in found]
    return _items


def _chosen(context: bpy.types.Context) -> dict[str, Any] | None:
    """The recipe picked in the panel."""
    from agent import recipes

    found = recipes.find()["recipes"]
    name = context.window_manager.agent_recipe
    return next((recipe for recipe in found if recipe["name"] == name), found[0] if found else None)


def _selected(context: bpy.types.Context) -> bpy.types.Object | None:
    """The thing a recipe made that is selected, or a part of it."""
    obj = context.active_object
    if obj is None or not obj.select_get():
        return None
    at = obj
    while at is not None:  # without loading agent.recipes for every object clicked on
        if "agent_recipe" in at or "agent_recipe_of" in at:
            from agent import recipes

            return recipes.made_of(obj)
        at = at.parent
    return None


def _wanted(root: bpy.types.Object) -> dict[str, Any]:
    """The settings that were changed on a made thing and not made yet."""
    from agent import recipes

    recipe, made = recipes._recipe(recipes.recipe_of(root)), recipes.settings(root)
    found = {}
    for key, setting in recipe.settings.items():
        value = recipes.slid(root, setting)
        now = value.name if isinstance(value, bpy.types.Object) else value
        if value is not None and not _same(now, made.get(key)):
            found[key] = now
    return found


def _same(now: Any, was: Any) -> bool:
    """Whether two values of a setting are one, but for the tail of digits single precision leaves."""
    if isinstance(now, (tuple, list)) and isinstance(was, (tuple, list)):
        return len(now) == len(was) and all(_same(a, b) for a, b in zip(now, was, strict=True))
    if isinstance(now, float) and isinstance(was, (int, float)):
        return abs(now - was) < 1e-6 * max(1.0, abs(was))
    return bool(now == was)


def _on(context: bpy.types.Context, recipe: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """The selected objects a recipe that works on some would take, the active one first; the settings left without."""
    from agent import recipes

    needs = [key for key, entry in recipes.read(recipe["name"])["settings"].items() if entry["type"] == "OBJECT"]
    active = context.active_object
    chosen = [obj for obj in context.selected_objects if obj != active]
    if active is not None and active.select_get():
        chosen.insert(0, active)
    return dict(zip(needs, chosen, strict=False)), needs[len(chosen):]


def _title(name: str) -> str:
    return name.replace("_", " ").title()


# -- Operators ------------------------------------------------------------------------------------


def _done(operator: bpy.types.Operator, action: Any) -> dict[str, Any] | None:
    """Run something that may take a while; its answer, or None with the reason reported."""
    bpy.context.window.cursor_set('WAIT')
    try:
        return action()
    except (MemoryError, RuntimeError, TypeError, ValueError) as error:
        cause = error.__cause__ if type(error).__name__ == "RolledBack" and error.__cause__ else error
        operator.report({'ERROR'}, str(cause) or "Not enough memory")
        return None
    finally:
        bpy.context.window.cursor_set('DEFAULT')


def _select(name: str) -> None:
    layer = bpy.context.view_layer
    for obj in list(layer.objects.selected):
        obj.select_set(False)
    found = layer.objects.get(name)
    if found is not None:
        found.select_set(True)
        layer.objects.active = found


class AGENT_BRIDGE_OT_recipe_make(bpy.types.Operator):  # type: ignore[misc]
    """Make it at the 3D cursor"""

    bl_idname = "agent_bridge.recipe_make"
    bl_label = "Make"
    bl_options = {'UNDO'}  # noqa: RUF012 (Blender reads a plain set of option names)

    name: StringProperty(options={'HIDDEN', 'SKIP_SAVE'})  # type: ignore[valid-type]

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        if context.mode != 'OBJECT':
            cls.poll_message_set("Go to Object Mode first")
            return False
        return True

    def execute(self, context: bpy.types.Context) -> set[str]:
        from agent import recipes

        on, missing = _on(context, {"name": self.name})
        if missing:
            self.report({'ERROR'}, f"Select what it works on first ({', '.join(map(_title, missing))})")
            return {'CANCELLED'}
        at = tuple(context.scene.cursor.location)
        made = _done(self, lambda: recipes.make(self.name, on, at=at))
        if made is None:
            return {'CANCELLED'}
        if made["object"] is not None:
            _select(made["object"])
            _ = bring_into_view(context, context.selected_objects)
        self.report({'INFO'}, f"Made {made['object'] or self.name} in {made['seconds']:.1f} s")
        return {'FINISHED'}


class AGENT_BRIDGE_OT_recipe_update(bpy.types.Operator):  # type: ignore[misc]
    """Make it again with these settings, where it stands"""

    bl_idname = "agent_bridge.recipe_update"
    bl_label = "Update"
    bl_options = {'UNDO'}  # noqa: RUF012 (Blender reads a plain set of option names)

    force: BoolProperty(options={'HIDDEN', 'SKIP_SAVE'})  # type: ignore[valid-type]

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        if context.mode != 'OBJECT':
            cls.poll_message_set("Go to Object Mode first")
            return False
        return True

    def invoke(self, context: bpy.types.Context, event: bpy.types.Event) -> set[str]:
        from agent import recipes

        root = _selected(context)
        by_hand = [] if root is None else recipes.edited(root)
        if by_hand:
            self.force = True
            return context.window_manager.invoke_confirm(
                self, event, title="Make It Again?", confirm_text="Make Again",
                message=f"Your own edits will be lost ({', '.join(by_hand[:3])}{' ...' if len(by_hand) > 3 else ''})")
        return self.execute(context)

    def execute(self, context: bpy.types.Context) -> set[str]:
        from agent import recipes

        root = _selected(context)
        if root is None:
            return {'CANCELLED'}
        made = _done(self, lambda: recipes.change(root, _wanted(root), force=self.force))
        if made is None:
            return {'CANCELLED'}
        _select(made["object"])
        return {'FINISHED'}


class AGENT_BRIDGE_OT_recipe_discard(bpy.types.Operator):  # type: ignore[misc]
    """Go back to the settings it was made with"""

    bl_idname = "agent_bridge.recipe_discard"
    bl_label = "Discard Changes"
    bl_options = {'UNDO'}  # noqa: RUF012 (Blender reads a plain set of option names)

    def execute(self, context: bpy.types.Context) -> set[str]:
        from agent import recipes

        root = _selected(context)
        if root is None:
            return {'CANCELLED'}
        recipe, made = recipes._recipe(recipes.recipe_of(root)), recipes.settings(root)
        for key in _wanted(root):
            value = made[key]
            recipes.put_slider(root, recipe.settings[key],
                               bpy.data.objects.get(value) if recipe.settings[key].kind == "OBJECT" else value)
        return {'FINISHED'}


class AGENT_BRIDGE_OT_recipe_remove(bpy.types.Operator):  # type: ignore[misc]
    """Delete this recipe. What it made stays"""

    bl_idname = "agent_bridge.recipe_remove"
    bl_label = "Delete Recipe"
    bl_options = {'INTERNAL'}  # noqa: RUF012 (Blender reads a plain set of option names)

    name: StringProperty(options={'HIDDEN', 'SKIP_SAVE'})  # type: ignore[valid-type]

    def invoke(self, context: bpy.types.Context, event: bpy.types.Event) -> set[str]:
        return context.window_manager.invoke_confirm(
            self, event, title=f"Delete {self.name}?", confirm_text="Delete", icon='WARNING',
            message="The recipe's file is deleted. This cannot be undone")

    def execute(self, context: bpy.types.Context) -> set[str]:
        from agent import recipes

        if _done(self, lambda: {"file": recipes.remove(self.name)}) is None:
            return {'CANCELLED'}
        context.area.tag_redraw()
        return {'FINISHED'}


# -- Panels ---------------------------------------------------------------------------------------


class AGENT_BRIDGE_PT_recipes(bpy.types.Panel):  # type: ignore[misc]
    """Things made before, to make again"""

    bl_label = "Recipes"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "Agent"
    bl_order = 2
    bl_options = {'DEFAULT_CLOSED'}  # noqa: RUF012 (Blender reads a plain set of option names)

    def draw(self, context: bpy.types.Context) -> None:
        from agent import recipes

        layout = self.layout
        recipe = _chosen(context)
        if recipe is None:
            layout.label(text="None yet", icon='INFO')
            column = layout.column(align=True)
            column.label(text="When your AI made something")
            column.label(text="good, ask it to save a recipe")
            return
        layout.template_icon_view(context.window_manager, "agent_recipe", show_labels=True, scale=7.0, scale_popup=5.0)
        row = layout.row(align=True)
        row.label(text=recipe["name"])
        row.operator("wm.path_open", text="", icon='FILE_FOLDER').filepath = recipes.folder()
        row.operator("agent_bridge.recipe_remove", text="", icon='TRASH').name = recipe["name"]
        _wrapped(layout.column(align=True), recipe["about"])
        on, missing = _on(context, recipe)
        for key, obj in on.items():
            layout.label(text=f"{_title(key)}: {obj.name}", icon='OBJECT_DATA')
        if missing:
            layout.label(text=f"Select one first: {', '.join(map(_title, missing))}", icon='INFO')
        row = layout.row()
        row.scale_y = 1.4
        row.enabled = not missing
        row.operator("agent_bridge.recipe_make", text=f"Make {recipe['name']}", icon='ADD').name = recipe["name"]


def _wrapped(column: bpy.types.UILayout, text: str, width: int = 36) -> None:
    line = ""
    for word in [*text.split()[:60], ""]:  # the panel does not wrap text
        if line and (not word or len(line) + len(word) > width):
            column.label(text=line)
            line = ""
        line = f"{line} {word}".strip()


class AGENT_BRIDGE_PT_recipe_made(bpy.types.Panel):  # type: ignore[misc]
    """The settings of the selected thing"""

    bl_label = ""
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "Agent"
    bl_order = 1

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return _selected(context) is not None

    def draw_header(self, context: bpy.types.Context) -> None:
        root = _selected(context)
        if root is not None:
            self.layout.label(text=f"Change {root.name}", icon='SHADERFX')

    def draw(self, context: bpy.types.Context) -> None:
        from agent import recipes

        layout = self.layout
        root = _selected(context)
        name = recipes.recipe_of(root)
        try:
            recipe = recipes._recipe(name)
        except ValueError:
            layout.label(text=f"Its recipe is gone: {name}", icon='INFO')
            return
        if context.mode != 'OBJECT':
            layout.label(text="Go to Object Mode to change it", icon='INFO')
            return
        layout.use_property_split = True
        layout.use_property_decorate = False
        column = layout.column(align=True)
        for key, setting in recipe.settings.items():
            if recipes.SLIDER + key in root:
                column.prop(root, f'["{recipes.SLIDER}{key}"]', text=_title(key),
                            slider=setting.kind in {"INT", "FLOAT"} and None not in (setting.low, setting.high))
        waiting = bool(_wanted(root))
        row = layout.row(align=True)
        row.scale_y = 1.4
        row.operator("agent_bridge.recipe_update", text="Update" if waiting else "Make Again", icon='FILE_REFRESH', depress=waiting)
        if waiting:
            row.operator("agent_bridge.recipe_discard", text="", icon='X')


classes = (
    AGENT_BRIDGE_OT_recipe_make,
    AGENT_BRIDGE_OT_recipe_update,
    AGENT_BRIDGE_OT_recipe_discard,
    AGENT_BRIDGE_OT_recipe_remove,
    AGENT_BRIDGE_PT_recipes,
    AGENT_BRIDGE_PT_recipe_made,
)


def register() -> None:
    global _pictures
    _pictures = bpy.utils.previews.new()
    bpy.types.WindowManager.agent_recipe = EnumProperty(
        name="Recipe", description="What to make", items=_recipes, options={'SKIP_SAVE'})


def unregister() -> None:
    global _pictures
    del bpy.types.WindowManager.agent_recipe
    if _pictures is not None:
        bpy.utils.previews.remove(_pictures)
        _pictures = None
