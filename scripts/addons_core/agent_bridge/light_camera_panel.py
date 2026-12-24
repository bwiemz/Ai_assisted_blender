# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""
The Light & Camera panel (3D view sidebar, "Agent" tab): a click lights the scene in a mood
(``agent.lighting``), whose sliders change it as they move, and Suggest Shots shows good camera angles as
pictures to choose from (``agent.shots``).
"""

# No ``from __future__ import annotations``: Blender reads the classes' property annotations as
# the property objects themselves.

__all__ = (
    "classes",
    "register",
    "unregister",
)

import json
import tempfile
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import bpy
import bpy.utils.previews
from agent._moods import MOODS
from bpy.props import EnumProperty, FloatProperty, IntProperty, PointerProperty

#: Where ``agent.lighting`` and ``agent.shots`` keep what they did last, on the scene. Read here without them,
#: as a panel is drawn at every move of the mouse.
_LIGHTING, _SHOTS = "agent_lighting", "agent_shots"
_MOODS = [(name, mood.label, mood.note, mood.icon, i) for i, (name, mood) in enumerate(MOODS.items())]
#: The shots' pictures, by what was suggested and their number.
_pictures: Any = None
_folder: tempfile.TemporaryDirectory[str] | None = None


def _record(scene: bpy.types.Scene, key: str) -> dict[str, Any]:
    raw = scene.get(key)
    try:
        found = json.loads(raw) if isinstance(raw, str) else {}
    except json.JSONDecodeError:
        return {}
    return found if isinstance(found, dict) else {}


def _settings(scene: bpy.types.Scene) -> dict[str, Any]:
    """What the scene is lit with, or nothing."""
    found = _record(scene, _LIGHTING).get("settings", {})
    return found if found.get("mood") in MOODS else {}


def _place(scene: bpy.types.Scene) -> Any:
    """How the mood is made in this kind of place."""
    mood = MOODS[_settings(scene)["mood"]]
    return mood.indoors if _record(scene, _LIGHTING).get("place") == "INDOORS" and mood.indoors else mood.outside


def _relight(scene: bpy.types.Scene, key: str, value: Any) -> None:
    """Light the scene again with one setting changed."""
    given = _settings(scene)
    if not given or given.get(key) == value:
        return
    from agent import lighting

    try:
        lighting.light(**{**given, key: value}, measure=False)
    except (RuntimeError, TypeError, ValueError) as error:  # such as a subject that was deleted
        print(f"Light & Camera: {error}")


def _slider(key: str, label: str, note: str, low: float, high: float, *, usual: Callable[[Any], float] | None = None,
            **more: Any) -> Any:
    """A setting of the scene's mood, read from it and made at once; ``usual`` is a mood's own value."""
    def get(self: Any) -> float:
        given = _settings(self.id_data)
        value = given.get(key)
        return float(value) if value is not None else usual(_place(self.id_data)) if usual and given else 0.0

    return FloatProperty(name=label, description=note, soft_min=low, soft_max=high, get=get, precision=2,
                         set=lambda self, value: _relight(self.id_data, key, round(min(max(value, low), high), 4)),
                         **more)


class AGENT_BRIDGE_PG_light(bpy.types.PropertyGroup):  # type: ignore[misc]
    """The sliders of the scene's mood."""

    direction: _slider(  # type: ignore[valid-type]
        "direction", "Direction", "Turns where the light comes from, in degrees", -180.0, 180.0, step=500)
    brightness: _slider(  # type: ignore[valid-type]
        "brightness", "Brightness", "How bright the picture is; one more is twice as bright", -3.0, 3.0)
    warmth: _slider(  # type: ignore[valid-type]
        "warmth", "Warmth", "Colder to the left, warmer to the right", -1.0, 1.0)
    haze: _slider(  # type: ignore[valid-type]
        "haze", "Haze", "How thick the air is; it takes longer to render", 0.0, 1.0, usual=lambda setup: setup.haze)
    lamps: _slider(  # type: ignore[valid-type]
        "lamps", "Lamps", "How brightly the room's own lamps burn", 0.0, 2.0, usual=lambda setup: setup.lamps)


# -- What it is for -------------------------------------------------------------------------------


def _subject(context: bpy.types.Context) -> list[bpy.types.Object] | None:
    """The selected objects, if the panel is set to them."""
    if context.window_manager.agent_stage_for != "SELECTED":
        return None
    return [obj for obj in context.selected_objects if obj.type not in {'LIGHT', 'CAMERA', 'SPEAKER'}]


def _done(operator: bpy.types.Operator, action: Callable[[], Any]) -> Any:
    """Run something that may take a moment; its answer, or None with the reason reported."""
    context = bpy.context
    if context.window_manager.agent_stage_for == "SELECTED" and not _subject(context):
        operator.report({'ERROR'}, "Select what it is for, or set it to All of It")
        return None
    context.window.cursor_set('WAIT')
    try:
        return action()
    except (MemoryError, RuntimeError, TypeError, ValueError) as error:
        cause = error.__cause__ if type(error).__name__ == "RolledBack" and error.__cause__ else error
        operator.report({'ERROR'}, str(cause) or "Not enough memory")
        return None
    finally:
        bpy.context.window.cursor_set('DEFAULT')


def _show_light(context: bpy.types.Context) -> None:
    """A viewport in Solid shows none of it."""
    space = context.space_data
    if isinstance(space, bpy.types.SpaceView3D) and space.shading.type in {'WIREFRAME', 'SOLID'}:
        space.shading.type = 'RENDERED'


# -- Light ----------------------------------------------------------------------------------------


class AGENT_BRIDGE_OT_light(bpy.types.Operator):  # type: ignore[misc]
    """Light the scene in this mood"""

    bl_idname = "agent_bridge.light"
    bl_label = "Light the Scene"
    bl_options = {'UNDO'}  # noqa: RUF012 (Blender reads a plain set of option names)

    mood: EnumProperty(name="Mood", items=_MOODS, options={'SKIP_SAVE'})  # type: ignore[valid-type]

    @classmethod
    def description(cls, _context: bpy.types.Context, properties: Any) -> str:
        return MOODS[properties.mood].note

    def execute(self, context: bpy.types.Context) -> set[str]:
        from agent import lighting

        given = _settings(context.scene)
        # The same mood again fits it to what is there now, as it was set; another starts afresh.
        kept = {key: value for key, value in given.items() if key not in {"mood", "subject"}}
        more = kept if given.get("mood") == self.mood else {}
        made = _done(self, lambda: lighting.light(self.mood, subject=_subject(context), **more))
        if made is None:
            return {'CANCELLED'}
        _show_light(context)
        out = len(made["put_out"])
        self.report({'INFO'}, f"{MOODS[self.mood].label}{f'; {out} of your own are off meanwhile' if out else ''}")
        return {'FINISHED'}


class AGENT_BRIDGE_OT_light_clear(bpy.types.Operator):  # type: ignore[misc]
    """Take the mood away: the lamps, world and view there were before come back"""

    bl_idname = "agent_bridge.light_clear"
    bl_label = "Remove Mood"
    bl_options = {'UNDO'}  # noqa: RUF012 (Blender reads a plain set of option names)

    def execute(self, _context: bpy.types.Context) -> set[str]:
        from agent import lighting

        return {'FINISHED'} if lighting.clear()["cleared"] else {'CANCELLED'}


# -- Shots ----------------------------------------------------------------------------------------


def _key(scene: bpy.types.Scene, number: int) -> str:
    return f"{hash(str(scene.get(_SHOTS)))}:{number}"


def _picture(scene: bpy.types.Scene, number: int) -> int:
    """The icon of a shot's picture, 0 before there is one."""
    key = _key(scene, number)
    return int(_pictures[key].icon_id) if _pictures is not None and key in _pictures else 0


class AGENT_BRIDGE_OT_shots(bpy.types.Operator):  # type: ignore[misc]
    """Find good camera angles and draw each small. The scene is left as it is"""

    bl_idname = "agent_bridge.shots"
    bl_label = "Suggest Shots"
    bl_options = {'UNDO'}  # noqa: RUF012 (Blender reads a plain set of option names)

    again: IntProperty(default=0, options={'HIDDEN', 'SKIP_SAVE'})  # type: ignore[valid-type]
    _left: Sequence[int] = ()
    _timer: Any = None

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        if context.mode != 'OBJECT':
            cls.poll_message_set("Go to Object Mode first")
            return False
        return True

    def execute(self, context: bpy.types.Context) -> set[str]:
        """Find them, without the pictures."""
        from agent import shots

        manager = context.window_manager
        if self.again:
            manager.agent_shots_seed += 1
        found = _done(self, lambda: shots.suggest(_subject(context), count=manager.agent_shots_count,
                                                  seed=manager.agent_shots_seed))
        return {'CANCELLED'} if found is None else {'FINISHED'}

    def invoke(self, context: bpy.types.Context, _event: bpy.types.Event) -> set[str]:
        if self.again >= 0 and self.execute(context) != {'FINISHED'}:
            return {'CANCELLED'}
        self._left = [shot["number"] for shot in _record(context.scene, _SHOTS).get("shots", ())]
        manager = context.window_manager
        self._timer = manager.event_timer_add(0.05, window=context.window)
        manager.progress_begin(0, max(len(self._left), 1))
        manager.modal_handler_add(self)
        return {'RUNNING_MODAL'}

    def modal(self, context: bpy.types.Context, event: bpy.types.Event) -> set[str]:
        # One at a time, so that they appear as they are done and Escape is heard between them.
        if event.type == 'ESC' or not self._left:
            return self._end(context)
        if event.type != 'TIMER':
            return {'PASS_THROUGH'}
        number, *self._left = self._left
        try:
            _draw(context.scene, number)
        except (OSError, RuntimeError, ValueError) as error:
            self.report({'WARNING'}, f"No picture of it: {error}")
            return self._end(context)
        count = len(_record(context.scene, _SHOTS).get("shots", ()))
        context.window_manager.progress_update(count - len(self._left))
        for area in context.screen.areas:
            if area.type == 'VIEW_3D':
                area.tag_redraw()
        return {'RUNNING_MODAL'}

    def _end(self, context: bpy.types.Context) -> set[str]:
        context.window_manager.event_timer_remove(self._timer)
        context.window_manager.progress_end()
        return {'FINISHED'}

    def cancel(self, context: bpy.types.Context) -> None:
        _ = self._end(context)


def _draw(scene: bpy.types.Scene, number: int) -> None:
    """Render a shot's picture and load it as an icon."""
    from agent import shots

    global _folder
    if _pictures is None:
        return
    if _folder is None:
        _folder = tempfile.TemporaryDirectory(prefix="agent-shots-", ignore_cleanup_errors=True)
    key = _key(scene, number)
    where = Path(_folder.name) / key.replace(":", "_")
    path, = shots.pictures(where, only=[number], size=192)
    if key in _pictures:
        del _pictures[key]
    _pictures.load(key, str(path), 'IMAGE')


class AGENT_BRIDGE_OT_shot_take(bpy.types.Operator):  # type: ignore[misc]
    """Put the camera here and look through it"""

    bl_idname = "agent_bridge.shot_take"
    bl_label = "Take Shot"
    bl_options = {'UNDO'}  # noqa: RUF012 (Blender reads a plain set of option names)

    number: IntProperty(default=1, min=1, options={'HIDDEN', 'SKIP_SAVE'})  # type: ignore[valid-type]

    @classmethod
    def description(cls, context: bpy.types.Context, properties: Any) -> str:
        shots = _record(context.scene, _SHOTS).get("shots", ())
        if properties.number > len(shots):
            return ""
        return f"{shots[properties.number - 1]['note']}. Click to look through it"

    def execute(self, context: bpy.types.Context) -> set[str]:
        from agent import shots

        made = _done(self, lambda: shots.take(self.number))
        if made is None:
            return {'CANCELLED'}
        space = context.space_data
        if isinstance(space, bpy.types.SpaceView3D) and space.region_3d is not None:
            space.region_3d.view_perspective = 'CAMERA'
        return {'FINISHED'}


# -- The panel ------------------------------------------------------------------------------------


class AGENT_BRIDGE_PT_light_camera(bpy.types.Panel):  # type: ignore[misc]
    """Moods of light, and camera angles to choose from"""

    bl_label = "Light & Camera"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "Agent"
    bl_order = 2
    bl_options = {'DEFAULT_CLOSED'}  # noqa: RUF012 (Blender reads a plain set of option names)

    def draw(self, context: bpy.types.Context) -> None:
        layout = self.layout
        manager, scene = context.window_manager, context.scene
        layout.row().prop(manager, "agent_stage_for", expand=True)
        given = _settings(scene)
        grid = layout.grid_flow(row_major=True, columns=2, even_columns=True, align=True)
        for name, mood in MOODS.items():
            grid.operator("agent_bridge.light", text=mood.label, icon=mood.icon,
                          depress=given.get("mood") == name).mood = name
        if given:
            column = layout.column(align=True)
            column.use_property_split, column.use_property_decorate = True, False
            for key in ("direction", "brightness", "warmth", "haze", "lamps"):
                column.prop(scene.agent_light, key, slider=True)
            row = layout.row(align=True)
            row.operator("agent_bridge.light", text="Fit Again", icon='FILE_REFRESH').mood = given["mood"]
            row.operator("agent_bridge.light_clear", icon='X')
        layout.separator()
        _draw_shots(layout, context)
        if isinstance(context.space_data, bpy.types.SpaceView3D):
            layout.prop(context.space_data.shading, "show_backface_culling", text="See Into Rooms")


def _draw_shots(layout: bpy.types.UILayout, context: bpy.types.Context) -> None:
    scene = context.scene
    shots = _record(scene, _SHOTS).get("shots", [])
    row = layout.row(align=True)
    row.scale_y = 1.3
    row.operator("agent_bridge.shots", icon='OUTLINER_OB_CAMERA')
    row.prop(context.window_manager, "agent_shots_count", text="")
    if not shots:
        return
    grid = layout.grid_flow(row_major=True, columns=2, even_columns=True, even_rows=True)
    taken = None if scene.camera is None else scene.camera.get("agent_shot")
    for shot in shots:
        cell = grid.column(align=True)
        picture = _picture(scene, shot["number"])
        if picture:
            cell.template_icon(icon_value=picture, scale=5.0)
        cell.operator("agent_bridge.shot_take", text=shot["name"],
                      depress=taken == shot["name"]).number = shot["number"]
    row = layout.row(align=True)
    row.operator("agent_bridge.shots", text="Others", icon='FILE_REFRESH').again = 1
    row.operator("agent_bridge.shots", text="Redraw", icon='IMAGE_DATA').again = -1


classes = (
    AGENT_BRIDGE_PG_light,
    AGENT_BRIDGE_OT_light,
    AGENT_BRIDGE_OT_light_clear,
    AGENT_BRIDGE_OT_shots,
    AGENT_BRIDGE_OT_shot_take,
    AGENT_BRIDGE_PT_light_camera,
)


def register() -> None:
    global _pictures
    _pictures = bpy.utils.previews.new()
    bpy.types.Scene.agent_light = PointerProperty(type=AGENT_BRIDGE_PG_light)
    manager = bpy.types.WindowManager
    manager.agent_stage_for = EnumProperty(name="For", description="What the light and the shots are for", items=(
        ("ALL", "All of It", "What the scene is about: its landscape, its room, its character, or all there is"),
        ("SELECTED", "Selected", "The selected objects")))
    manager.agent_shots_count = IntProperty(name="How Many", description="How many shots to suggest", default=6,
                                            min=1, max=12)
    manager.agent_shots_seed = IntProperty(options={'HIDDEN'})


def unregister() -> None:
    global _pictures, _folder
    for name in ("agent_shots_seed", "agent_shots_count", "agent_stage_for"):
        delattr(bpy.types.WindowManager, name)
    del bpy.types.Scene.agent_light
    if _pictures is not None:
        bpy.utils.previews.remove(_pictures)
        _pictures = None
    if _folder is not None:
        _folder.cleanup()
        _folder = None
