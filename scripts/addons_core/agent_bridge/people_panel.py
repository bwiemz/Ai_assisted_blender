# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""
The People panel (3D view sidebar, "Agent" tab): have the selected person walk where one clicks, sit down on the chair one
clicks on, wave at somebody, and say what one types or speaks (``agent.people``). What they do is a list, of which each
step can be changed, moved and taken out; the movement is made anew each time.
"""

# No ``from __future__ import annotations``: Blender reads the classes' property annotations as
# the property objects themselves.

__all__ = ("classes", "person", "register", "say", "unregister")

import contextlib
import re
import textwrap
import time
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import bpy
from agent._doings import STEPS
from agent._settings import Setting
from agent_speaker.voices import LANGUAGES, VOICES
from bpy.props import BoolProperty, EnumProperty, FloatProperty, FloatVectorProperty, IntProperty, PointerProperty, \
    StringProperty
from bpy_extras.view3d_utils import region_2d_to_origin_3d, region_2d_to_vector_3d

from . import panel_text, people_speaker

if TYPE_CHECKING:
    from agent.people._steps import Did, Record

#: Seconds without another change after which one is carried out.
_REST = 0.3
#: The buttons, in the order they are shown in: what is said has its own box.
_BUTTONS = ("GO", "SIT", "STAND", "TURN", "PICK_UP", "PUT_DOWN", "WAVE", "POINT", "LOOK", "WAIT", "NOD", "SHAKE", "BOW", "SHRUG",
            "CHEER", "CLAP")
#: What to click on.
_CLICK = {
    "GO": "Click where {who} goes: on the floor, or on what to go to",
    "SIT": "Click on what {who} sits down on",
    "TURN": "Click on what {who} turns to",
    "LOOK": "Click on what {who} looks at",
    "WAVE": "Click on whom {who} waves at. Enter: at nobody",
    "POINT": "Click on what {who} points at",
    "PICK_UP": "Click on what {who} picks up",
    "PUT_DOWN": "Click where {who} puts it down",
    "SAY": "Click on whom {who} speaks to. Enter: to nobody",
}
_NOBODY = "NOBODY"


# -- Whose, and what they do ----------------------------------------------------------------------


def person(context: bpy.types.Context) -> bpy.types.Object | None:
    """The skeleton of the selected person."""
    from agent import people

    obj = context.active_object
    return None if obj is None or not obj.select_get() else people.person_of(obj)


def _list(rig: bpy.types.Object | None) -> "Record | None":
    """What somebody does."""
    from agent.people._steps import read

    return None if rig is None else read(rig)


def _now() -> Any:
    return bpy.context.window_manager.agent_people


def _active(rig: bpy.types.Object | None) -> "tuple[int, Did] | None":
    """The step that is shown with its settings."""
    record = _list(rig)
    index = _now().step
    return (index, record.steps[index]) if record is not None and 0 <= index < len(record.steps) else None


def _done(operator: bpy.types.Operator, action: Callable[[], Any]) -> Any:
    """Run something that may take a moment; its answer, or None with the reason reported."""
    bpy.context.window.cursor_set('WAIT')
    try:
        return action()
    except (MemoryError, OSError, RuntimeError, TypeError, ValueError) as error:
        operator.report({'ERROR'}, str(error) or "Not enough memory")
        return None
    finally:
        bpy.context.window.cursor_set('DEFAULT')


def _show(context: bpy.types.Context, result: dict[str, Any], index: int, *, end: bool = True) -> None:
    """Have a step's settings shown, and the frame it ends at, or begins."""
    _now().step, _now().problem = index, ""
    frames = result["steps"][index]["frames"] if 0 <= index < len(result["steps"]) else []
    if frames:
        context.scene.frame_set(frames[1 if end else 0])


# -- The settings of a step, as properties --------------------------------------------------------

# They are changed where the list is kept, so they are read from there; a change waits a moment for the next one, as a
# slider is dragged, before the movement is made anew. They live on the window manager, whose changes are no steps of undo.

_waiting: dict[str, Any] = {}  # "rig" (name), "step", "values", "together", "voice", "start"
_since: float = 0.0


def _ask(what: str, value: Any) -> None:
    """Take a change, for the active person and step."""
    global _since
    rig = person(bpy.context)
    if rig is None:
        return
    step = _now().step
    if _waiting and (_waiting["rig"], _waiting["step"]) != (rig.name, step):
        _carry_out()
    _waiting.update(rig=rig.name, step=step)
    if what in {"voice", "start", "together"}:
        _waiting[what] = value
    else:
        _waiting.setdefault("values", {})[what] = value
    _since = time.monotonic()
    if not bpy.app.timers.is_registered(_later):
        bpy.app.timers.register(_later, first_interval=_REST)


def _later() -> "float | None":
    left = _REST - (time.monotonic() - _since)
    if left > 0.0:
        return left
    _carry_out()
    return None


def _carry_out() -> None:
    """Change what was asked for."""
    from agent import people

    asked = dict(_waiting)
    _waiting.clear()
    rig = bpy.data.objects.get(asked.get("rig", ""))
    if rig is None:
        return
    now, problem = _now(), ""
    try:
        if "voice" in asked:
            people.voice(rig, asked["voice"])
        if "start" in asked:
            people.update(rig, start=asked["start"])
        if "values" in asked or "together" in asked:
            people.change(rig, asked["step"], together=asked.get("together"), settings=asked.get("values"))
    except (MemoryError, OSError, RuntimeError, TypeError, ValueError) as error:
        problem = str(error) or "Not enough memory"
    now.problem = problem
    panel_text.redraw()
    windows = bpy.context.window_manager.windows
    if windows and not problem:
        with bpy.context.temp_override(window=windows[0]), contextlib.suppress(RuntimeError):
            _ = bpy.ops.ed.undo_push(message="Change What Somebody Does")


def _held(key: str, default: Any) -> Any:
    rig = person(bpy.context)
    if _waiting and rig is not None and (_waiting["rig"], _waiting["step"]) == (rig.name, _now().step) \
            and key in _waiting.get("values", {}):
        return _waiting["values"][key]
    found = _active(rig)
    return default if found is None else found[1].values.get(key, default)


def _title(name: str) -> str:
    return name if name in VOICES else name.replace("_", " ").title()


def _property(setting: Setting) -> Any:
    """The Blender property of a step's setting."""
    key, default = setting.key, setting.default
    options: dict[str, Any] = {"name": setting.label, "description": setting.note, "get": lambda _self: _held(key, default),
                               "set": lambda _self, value: _ask(key, value)}
    if setting.free:
        return StringProperty(**options, **({"subtype": 'FILE_PATH'} if setting.free == "FILE" else {}))
    if isinstance(default, bool):
        return BoolProperty(**options)
    if isinstance(default, str):
        choices = list(setting.choices)
        options["get"] = lambda _self: choices.index(_held(key, default))
        options["set"] = lambda _self, value: _ask(key, choices[value])
        return EnumProperty(items=[(name, "By Itself" if name == "AUTO" else _title(name), "") for name in choices], **options)
    options.update(min=setting.low, max=setting.high, soft_max=setting.reach or setting.high)
    if isinstance(default, int):
        return IntProperty(**options)
    options["set"] = lambda _self, value: _ask(key, round(value, 4))
    return FloatProperty(precision=2, step=10, **options)


def _of_step(kind: str) -> type:
    return type(f"AGENT_BRIDGE_PG_people_{kind.lower()}", (bpy.types.PropertyGroup,), {
        "__annotations__": {setting.key: _property(setting) for setting in STEPS[kind].settings}})


_groups = {kind: _of_step(kind) for kind, step in STEPS.items() if step.settings}


def _voices() -> list[tuple[str, str, str, str, int]]:
    """The voices to choose from, a column for each language."""
    out = [("AUTO", "By Itself", "A voice that nobody else here has", 'NONE', 0)]
    for code, language in LANGUAGES.items():
        out.append(("", language, "", 'NONE', 0))
        out += [(name, name,
                 f"{language}, a {'woman' if voice.woman else 'man'}" + (f": {voice.sounds}" if voice.sounds else ""), 'NONE', k)
                for k, (name, voice) in enumerate(VOICES.items(), 1) if voice.language == code]
    return out


def _voice(_self: Any) -> int:
    from agent.people._talk import VOICE

    rig = person(bpy.context)
    held = None if rig is None else _waiting["voice"] if _waiting.get("rig") == rig.name and "voice" in _waiting else rig.get(VOICE)
    return list(VOICES).index(held) + 1 if held in VOICES else 0


def _start(_self: Any) -> int:
    rig = person(bpy.context)
    if rig is not None and _waiting.get("rig") == rig.name and "start" in _waiting:
        return _waiting["start"]
    record = _list(rig)
    return bpy.context.scene.frame_start if record is None else record.start


def _together(_self: Any) -> bool:
    rig = person(bpy.context)
    if rig is not None and (_waiting.get("rig"), _waiting.get("step")) == (rig.name, _now().step) and "together" in _waiting:
        return _waiting["together"]
    found = _active(rig)
    return found is not None and found[1].together


_partners: list[tuple[str, str, str]] = []  # Blender reads the texts from here


def _others(_self: Any, context: bpy.types.Context | None) -> list[tuple[str, str, str]]:
    from agent import people

    me = None if context is None else person(context)
    _partners[:] = [("AUTO", "Whoever They Talk With", "Who spoke to them last, or stands near them"),
                    (_NOBODY, "Nobody", "They speak before themselves, or to whoever watches"),
                    *((one.name, one.name, "") for one in people.everyone() if one != me)]
    return _partners


class AGENT_BRIDGE_PG_people(bpy.types.PropertyGroup):  # type: ignore[misc]
    """What the People panel shows, and the next line"""

    __annotations__ = {
        "step": IntProperty(default=-1, min=-1),
        "problem": StringProperty(),
        "text": StringProperty(name="Text", description="What they say", maxlen=5000, options={'SKIP_SAVE'}),
        "to": EnumProperty(name="To", description="Whom they speak to and look at", items=_others),
        "voice": EnumProperty(name="Voice", description="The voice they speak with, and its language", items=_voices(), get=_voice,
                              set=lambda _self, value: _ask("voice", "AUTO" if value == 0 else list(VOICES)[value - 1])),
        "start": IntProperty(name="From Frame", description="When they begin", min=0, max=500_000, get=_start,
                             set=lambda _self, value: _ask("start", value)),
        "together": BoolProperty(name="At the Same Time", description="Together with the step before it, not after it: "
                                 "wave while they walk", get=_together, set=lambda _self, value: _ask("together", value)),
        **{kind.lower(): PointerProperty(type=group) for kind, group in _groups.items()},
    }


# -- What the buttons do --------------------------------------------------------------------------


def _busy(cls: Any, context: bpy.types.Context) -> bool:
    """Whether there is nobody to do it, for a poll."""
    if context.mode not in {'OBJECT', 'POSE'}:
        cls.poll_message_set("Go to Object Mode first")
        return True
    if person(context) is None:
        cls.poll_message_set("Select a person first")
        return True
    return False


def say(operator: bpy.types.Operator, context: bpy.types.Context, rig: bpy.types.Object | None, *, sound: str = "") -> bool:
    """Have somebody say the next line, as it is typed or as it was recorded; whether they do."""
    from agent import people
    from agent.people._click import partner

    given = _now()
    if rig is None:
        operator.report({'ERROR'}, "Whoever was to say it is not there any more")
        return False
    text = given.text.strip()
    if not text and not sound:
        operator.report({'ERROR'}, "Type what they say first, or record it")
        return False
    if given.to == "AUTO":
        to = partner(rig)
    else:
        to = None if given.to == _NOBODY else bpy.data.objects.get(given.to)
    made = _done(operator, lambda: people.do(rig, "SAY", to, settings={"text": text, "sound": sound}))
    if made is None:
        return False
    given.text = ""
    _show(context, made, len(made["steps"]) - 1, end=False)
    _tell(operator, made, len(made["steps"]) - 1)
    return True


def _tell(operator: bpy.types.Operator, made: dict[str, Any], index: int) -> None:
    problem = made["steps"][index]["problem"]
    if problem:
        operator.report({'WARNING'}, f"{made['steps'][index]['label']}: {problem}")


class AGENT_BRIDGE_OT_people_do(bpy.types.Operator):  # type: ignore[misc]
    """Have the person do this next"""

    bl_idname = "agent_bridge.people_do"
    bl_label = "Do"
    bl_options = {'UNDO'}  # noqa: RUF012 (Blender reads a plain set of option names)

    what: EnumProperty(items=[(kind, step.label, step.note, step.icon, k) for k, (kind, step) in enumerate(STEPS.items())],
                       options={'SKIP_SAVE'})  # type: ignore[valid-type]
    #: The step to click anew for; none is a new one.
    step: IntProperty(default=-1, options={'SKIP_SAVE', 'HIDDEN'})  # type: ignore[valid-type]
    target: StringProperty(options={'SKIP_SAVE', 'HIDDEN'})  # type: ignore[valid-type]
    at: FloatVectorProperty(subtype='TRANSLATION', options={'SKIP_SAVE', 'HIDDEN'})  # type: ignore[valid-type]

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return not _busy(cls, context)

    @classmethod
    def description(cls, _context: bpy.types.Context, properties: Any) -> str:
        step = STEPS[properties.what]
        if properties.step >= 0:
            return "Click on something else in the view"
        return step.note + (".\nClick on it in the view; with Shift, on more than one after another" if step.target else "")

    def invoke(self, context: bpy.types.Context, _event: bpy.types.Event) -> set[str]:
        from agent.people import person_of

        if not STEPS[self.what].target or context.area is None or context.area.type != 'VIEW_3D':
            return self.execute(context)
        rig = person(context)
        assert rig is not None  # poll
        self._who = rig.name
        self._made = False
        self._slow = False
        self._found: Any = None
        skin = next((one.name for one in rig.children_recursive if one.type == 'MESH' and person_of(one) == rig), rig.name)
        self._ask = _CLICK[self.what].format(who=skin if rig.name.endswith("_rig") else rig.name)
        context.window.cursor_modal_set('CROSSHAIR')
        self._status(context, "")
        context.window_manager.modal_handler_add(self)
        return {'RUNNING_MODAL'}

    def _status(self, context: bpy.types.Context, name: str) -> None:
        more = "" if "Enter" in self._ask else "."
        context.workspace.status_text_set(f"{self._ask}{more} Esc: stop" + (f"     Here: {name}" if name else ""))

    def modal(self, context: bpy.types.Context, event: bpy.types.Event) -> set[str]:
        rig = bpy.data.objects.get(self._who)
        if rig is None or event.type in {'ESC', 'RIGHTMOUSE'}:
            return self._over(context)
        if event.type in {'RET', 'NUMPAD_ENTER'} and event.value == 'PRESS' and STEPS[self.what].target == "MAY":
            self._made = self._take(context, rig, [(None, None)])
            return self._over(context)
        view = _view_under(context, event)
        if event.type == 'MOUSEMOVE' and view is not None and not self._slow:
            since = time.monotonic()
            found = self._under(context, event, view, rig)
            self._slow = time.monotonic() - since > 0.1  # a large scene: only when it is clicked
            self._status(context, "" if found is None or found[0] is None else found[0].name)
        if event.type != 'LEFTMOUSE' or event.value != 'PRESS':
            return {'PASS_THROUGH'}  # the view can be turned meanwhile
        if view is None:  # on a button
            _ = self._over(context)
            return {'FINISHED', 'PASS_THROUGH'} if self._made else {'CANCELLED', 'PASS_THROUGH'}
        found = self._under(context, event, view, rig)
        if found is None:
            self.report({'WARNING'}, "There is nothing here to click on")
            return {'RUNNING_MODAL'}
        from agent.people._click import aims

        try:
            tries = [(aim.target, aim.at) for aim in aims(rig, self.what, *found)]
        except ValueError as error:
            self.report({'WARNING'}, str(error))
            return {'RUNNING_MODAL'}
        self._made = self._take(context, rig, tries) or self._made
        if event.shift and self.step < 0:
            return {'RUNNING_MODAL'}
        return self._over(context)

    def _under(self, context: bpy.types.Context, event: bpy.types.Event, view: tuple[Any, Any], rig: bpy.types.Object) -> Any:
        """What the mouse points at: the object, the place and which way it looks there; or the ground, with no object."""
        from agent.people import person_of

        region, space = view
        spot = (event.mouse_x - region.x, event.mouse_y - region.y)
        way = region_2d_to_vector_3d(region, space, spot)
        eye = first = region_2d_to_origin_3d(region, space, spot)
        graph = context.evaluated_depsgraph_get()
        for _through in range(64):  # past themselves, and walls that are not drawn from behind
            hit, place, normal, _face, obj, _matrix = context.scene.ray_cast(graph, eye, way)
            if not hit:
                break
            culled = view[1].id_data.name and _culls(context) and normal.dot(way) > 0.0
            if person_of(obj.original) != rig and not culled:
                return obj.original, place, normal
            eye = place + way * 1e-4
        ground = rig.matrix_world.translation.z
        if abs(way.z) < 1e-6 or (ground - first.z) / way.z <= 0.0:
            return None
        return None, first + way * ((ground - first.z) / way.z), -way.normalized() * (1.0 if way.z < 0.0 else -1.0)

    def _take(self, context: bpy.types.Context, rig: bpy.types.Object, tries: list[tuple[Any, Any]]) -> bool:
        """Have it done, for the first of ``tries`` that it can be done for."""
        from agent import people

        def go() -> tuple[dict[str, Any], int]:
            index = self.step
            for k, (target, at) in enumerate(tries):
                if index < 0:
                    made = people.do(rig, self.what, target, at=at)
                    index = len(made["steps"]) - 1
                else:
                    made = people.change(rig, index, target=target, at=at)
                if k == 0:
                    first = made
                if not made["steps"][index]["problem"]:
                    return made, index
            if len(tries) > 1:  # what was clicked on says best what is wrong
                first = people.change(rig, index, target=tries[0][0], at=tries[0][1])
            return first, index

        made = _done(self, go)
        if made is None:
            return False
        _show(context, *made)
        _tell(self, *made)
        panel_text.redraw()
        return True

    def _over(self, context: bpy.types.Context) -> set[str]:
        context.window.cursor_modal_restore()
        context.workspace.status_text_set(None)
        return {'FINISHED'} if self._made else {'CANCELLED'}

    def cancel(self, context: bpy.types.Context) -> None:
        _ = self._over(context)

    def execute(self, context: bpy.types.Context) -> set[str]:
        rig = person(context)
        assert rig is not None  # poll
        target = bpy.data.objects.get(self.target) if self.target else None
        at = tuple(self.at) if self.properties.is_property_set("at") else None
        return {'FINISHED'} if self._take(context, rig, [(target, at)]) else {'CANCELLED'}


def _culls(context: bpy.types.Context) -> bool:
    space = context.space_data
    return isinstance(space, bpy.types.SpaceView3D) and space.shading.show_backface_culling


def _view_under(context: bpy.types.Context, event: bpy.types.Event) -> tuple[Any, Any] | None:
    """The part of a 3D view the mouse is over with the way it looks, or None over anything else."""
    x, y = event.mouse_x, event.mouse_y
    area = context.area
    if area is None:
        return None
    over = [region for region in area.regions if region.x <= x < region.x + region.width and region.y <= y < region.y + region.height]
    if any(region.type != 'WINDOW' for region in over):
        return None
    return next(((region, region.data) for region in over if region.data is not None), None)


class AGENT_BRIDGE_OT_people_say(bpy.types.Operator):  # type: ignore[misc]
    """Have the person say this next: with their voice, their lips and their hands"""

    bl_idname = "agent_bridge.people_say"
    bl_label = "Say It"
    bl_options = {'UNDO'}  # noqa: RUF012 (Blender reads a plain set of option names)

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        if _busy(cls, context):
            return False
        if not _now().text.strip():
            cls.poll_message_set("Type what they say first")
            return False
        return True

    def execute(self, context: bpy.types.Context) -> set[str]:
        return {'FINISHED'} if say(self, context, person(context)) else {'CANCELLED'}


class AGENT_BRIDGE_OT_people_file(bpy.types.Operator):  # type: ignore[misc]
    """Have the person say what is in a sound file. Type its words first, if you can: then the lips fit them best"""

    bl_idname = "agent_bridge.people_file"
    bl_label = "Use This Recording"
    bl_options = {'UNDO'}  # noqa: RUF012 (Blender reads a plain set of option names)

    filepath: StringProperty(subtype='FILE_PATH', options={'SKIP_SAVE'})  # type: ignore[valid-type]
    filter_sound: BoolProperty(default=True, options={'HIDDEN', 'SKIP_SAVE'})  # type: ignore[valid-type]
    filter_folder: BoolProperty(default=True, options={'HIDDEN', 'SKIP_SAVE'})  # type: ignore[valid-type]

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return not _busy(cls, context)

    def invoke(self, context: bpy.types.Context, _event: bpy.types.Event) -> set[str]:
        context.window_manager.fileselect_add(self)
        return {'RUNNING_MODAL'}

    def execute(self, context: bpy.types.Context) -> set[str]:
        return {'FINISHED'} if say(self, context, person(context), sound=self.filepath) else {'CANCELLED'}


class AGENT_BRIDGE_OT_people_step(bpy.types.Operator):  # type: ignore[misc]
    """Show this step's settings, and the moment it begins"""

    bl_idname = "agent_bridge.people_step"
    bl_label = "Show Step"
    bl_options = {'INTERNAL'}  # noqa: RUF012 (Blender reads a plain set of option names)

    index: IntProperty(options={'SKIP_SAVE'})  # type: ignore[valid-type]

    def execute(self, context: bpy.types.Context) -> set[str]:
        now, rig = _now(), person(context)
        if now.step == self.index:
            now.step = -1
            return {'FINISHED'}
        now.step = self.index
        found = _active(rig)
        if found is not None and found[1].span is not None:
            context.scene.frame_set(found[1].span[0])
        return {'FINISHED'}


class AGENT_BRIDGE_OT_people_change(bpy.types.Operator):  # type: ignore[misc]
    """Change the list"""

    bl_idname = "agent_bridge.people_change"
    bl_label = "Change the List"
    bl_options = {'UNDO'}  # noqa: RUF012 (Blender reads a plain set of option names)

    how: EnumProperty(items=[  # type: ignore[valid-type]
        ("UP", "Earlier", "Do this before the step above it"),
        ("DOWN", "Later", "Do this after the step below it"),
        ("REMOVE", "Remove", "Take this step out"),
        ("UPDATE", "Update", "Make the movement anew: they, or something they are to do with, have been moved since"),
        ("KEEP", "Keep as Keys", "Leave the movement as plain keys, to change them by hand. The list is gone then"),
        ("CLEAR", "Clear", "Take away all that they do. They and what they moved are as before")], options={'SKIP_SAVE'})

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return not _busy(cls, context)

    @classmethod
    def description(cls, _context: bpy.types.Context, properties: Any) -> str:
        return next(item.description for item in cls.bl_rna.properties["how"].enum_items if item.identifier == properties.how)

    def execute(self, context: bpy.types.Context) -> set[str]:
        from agent import people

        rig, now = person(context), _now()
        assert rig is not None  # poll
        index = now.step
        if self.how in {"UP", "DOWN"}:
            to = index + (1 if self.how == "DOWN" else -1)
            made = _done(self, lambda: people.change(rig, index, to=to))
            if made is not None:
                now.step = to
        elif self.how == "REMOVE":
            made = _done(self, lambda: people.remove(rig, index))
            if made is not None:
                now.step = min(index, len(made["steps"]) - 1)
        elif self.how == "UPDATE":
            made = _done(self, lambda: people.update(rig))
        elif self.how == "KEEP":
            made = _done(self, lambda: people.keep(rig))
            if made is not None:
                self.report({'INFO'}, f"The keys are in the action {made['action']}")
        else:
            made = _done(self, lambda: people.clear(rig))
        return {'CANCELLED'} if made is None else {'FINISHED'}


class AGENT_BRIDGE_OT_people_put_back(bpy.types.Operator):  # type: ignore[misc]
    """What was moved by somebody who has been deleted is where it was before, and their voice is gone"""

    bl_idname = "agent_bridge.people_put_back"
    bl_label = "Put It Back"
    bl_options = {'UNDO'}  # noqa: RUF012 (Blender reads a plain set of option names)

    def execute(self, _context: bpy.types.Context) -> set[str]:
        from agent import people

        return {'CANCELLED'} if _done(self, people.update) is None else {'FINISHED'}


class AGENT_BRIDGE_OT_people_play(bpy.types.Operator):  # type: ignore[misc]
    """Play it from where they begin, or stop it"""

    bl_idname = "agent_bridge.people_play"
    bl_label = "Play"
    bl_options = {'INTERNAL'}  # noqa: RUF012 (Blender reads a plain set of option names)

    def execute(self, context: bpy.types.Context) -> set[str]:
        rig = person(context)
        record = _list(rig)
        if not context.screen.is_animation_playing and record is not None:
            context.scene.frame_set(record.start)
        _ = bpy.ops.screen.animation_play()
        return {'FINISHED'}


class AGENT_BRIDGE_OT_people_select(bpy.types.Operator):  # type: ignore[misc]
    """Select this person"""

    bl_idname = "agent_bridge.people_select"
    bl_label = "Select Person"
    bl_options = {'UNDO'}  # noqa: RUF012 (Blender reads a plain set of option names)

    name: StringProperty(options={'SKIP_SAVE'})  # type: ignore[valid-type]

    def execute(self, context: bpy.types.Context) -> set[str]:
        obj = context.view_layer.objects.get(self.name)
        if obj is None:
            self.report({'ERROR'}, f"{self.name} is not in this view layer")
            return {'CANCELLED'}
        if context.mode != 'OBJECT' and bpy.ops.object.mode_set.poll():
            _ = bpy.ops.object.mode_set(mode='OBJECT')
        for other in context.selected_objects:
            other.select_set(False)
        obj.hide_set(False)
        obj.select_set(True)
        context.view_layer.objects.active = obj
        _now().step = -1
        return {'FINISHED'}


# -- The panel ------------------------------------------------------------------------------------


def _words(step: "Did", width: int) -> str:
    """What a step is, in a few words."""
    label = STEPS[step.kind].label
    if step.kind == "SAY":
        text = " ".join(str(step.values["text"]).split())
        said = f"“{text}”" if text else "a Recording"
        short = textwrap.shorten(f"{'' if text else 'Say '}{said}", max(12, width), placeholder="…”" if text else "…")
        return re.sub(r"[.,;:!?…]+(?=…”$)", "", short)
    if step.kind == "WAIT":
        return f"Wait {float(str(step.values['seconds'])):.1f} s"
    if step.lost:
        return f"{label} What Is Gone"
    if step.thing is not None:
        return f"{label} {step.thing.name}"
    if step.at is not None:
        return "Go There" if step.kind == "GO" else f"{label} a Place"
    return label.removesuffix(" At") if STEPS[step.kind].target == "MAY" else label


def _draw_step(layout: bpy.types.UILayout, step: "Did", index: int, count: int, width: int) -> None:
    """The settings of a step."""
    box = layout.box()
    if step.problem:
        panel_text.lines(box, step.problem[0].upper() + step.problem[1:], 'STATUS_WARNING', width - 4)
    column = box.column(align=True)
    column.use_property_split = True
    column.use_property_decorate = False
    group = getattr(_now(), step.kind.lower(), None)
    for setting in STEPS[step.kind].settings:
        if step.kind == "SAY" and str(step.values["sound"]).strip() and setting.key in {"voice", "speed"}:
            continue
        column.prop(group, setting.key)
    if index > 0:
        column.prop(_now(), "together")
    if STEPS[step.kind].target:
        name = step.thing.name if step.thing is not None else "a Place" if step.at is not None else "Nobody"
        row = box.row(align=True)
        row.label(text=f"{'To' if step.kind == 'SAY' else 'For'}: {name}")
        again = row.operator("agent_bridge.people_do", text="Click Another", icon='EYEDROPPER')
        again.what, again.step = step.kind, index
    row = box.row(align=True)
    for how, icon, there in (("UP", 'TRIA_UP', index > 0), ("DOWN", 'TRIA_DOWN', index < count - 1)):
        part = row.row(align=True)
        part.enabled = there
        part.operator("agent_bridge.people_change", icon=icon, text="Earlier" if how == "UP" else "Later").how = how
    row.operator("agent_bridge.people_change", icon='X', text="Remove").how = "REMOVE"


def _draw_list(layout: bpy.types.UILayout, record: "Record", width: int, fps: float) -> None:
    """What they do, step by step."""
    active = _now().step
    column = layout.column(align=True)
    for k, step in enumerate(record.steps):
        row = column.row(align=True)
        if step.together:
            row.label(text="", icon='LINKED')
        row.operator("agent_bridge.people_step", text=_words(step, width - 16), depress=k == active,
                     icon='STATUS_WARNING' if step.problem else STEPS[step.kind].icon).index = k
        if step.span is not None and not step.problem:
            times = row.row(align=True)
            times.alignment = 'RIGHT'
            times.label(text=f"{(step.span[0] - record.start) / fps:.1f} s")
        if k == active:
            _draw_step(column, step, k, len(record.steps), width)


class AGENT_BRIDGE_PT_people(bpy.types.Panel):  # type: ignore[misc]
    """Have people do things and talk"""

    bl_label = "People"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "Agent"
    bl_order = 2
    bl_options = {'DEFAULT_CLOSED'}  # noqa: RUF012 (Blender reads a plain set of option names)

    def draw(self, context: bpy.types.Context) -> None:
        from agent import people
        from agent.people import _perform

        layout, now, width = self.layout, _now(), panel_text.characters(context)
        rig = person(context)
        if _perform.untidy():
            panel_text.lines(layout, "Somebody is not there any more, but what they moved still moves", 'INFO', width)
            layout.operator("agent_bridge.people_put_back", icon='LOOP_BACK')
        if rig is None:
            others = people.everyone()
            if not others:
                panel_text.lines(layout, "There is nobody here yet: make a Character in the Create panel, or give a model a skeleton",
                                 'INFO', width)
                return
            layout.label(text="Who?")
            column = layout.column(align=True)
            for one in others[:20]:
                column.operator("agent_bridge.people_select", text=one.name, icon='ARMATURE_DATA').name = one.name
            return
        record = _list(rig)
        layout.label(text=rig.name, icon='ARMATURE_DATA')
        fps = context.scene.render.fps / context.scene.render.fps_base
        if record is not None and record.steps:
            _draw_list(layout, record, width, fps)
            if now.problem:
                panel_text.lines(layout, now.problem[0].upper() + now.problem[1:], 'STATUS_WARNING', width)
            if _perform.stale(rig, record):
                row = layout.row()
                row.alert = True
                row.operator("agent_bridge.people_change", text="Update", icon='FILE_REFRESH').how = "UPDATE"
            row = layout.row(align=True)
            playing = context.screen.is_animation_playing
            row.operator("agent_bridge.people_play", text="Stop" if playing else "Play", icon='PAUSE' if playing else 'PLAY')
            row.operator("agent_bridge.people_change", text="Clear", icon='TRASH').how = "CLEAR"
        else:
            layout.label(text="What do they do first?")
        grid = layout.grid_flow(row_major=True, columns=2, even_columns=True, align=True)
        for kind in _BUTTONS:
            grid.operator("agent_bridge.people_do", text=STEPS[kind].label, icon=STEPS[kind].icon).what = kind
        self._draw_talk(layout, width)
        header, body = layout.panel("agent_people_more", default_closed=True)
        header.label(text="More")
        if body is not None:
            column = body.column()
            column.use_property_split = True
            column.use_property_decorate = False
            column.prop(now, "start")
            row = column.row()
            row.enabled = record is not None and bool(record.steps)
            row.operator("agent_bridge.people_change", text="Keep as Keys", icon='KEYFRAME').how = "KEEP"

    def _draw_talk(self, layout: bpy.types.UILayout, width: int) -> None:
        now = _now()
        box = layout.box()
        people_speaker.draw(box, width)
        row = box.row(align=True)
        row.prop(now, "voice")
        row.operator("agent_bridge.people_hear", text="", icon='PLAY_SOUND')
        if people_speaker.draw_recording(box):
            return
        row = box.row(align=True)
        row.prop(now, "text", text="", placeholder="What they say")
        people_speaker.record_button(row)
        row.operator("agent_bridge.people_file", text="", icon='FILEBROWSER')
        row = box.row(align=True)
        row.prop(now, "to")
        row.operator("agent_bridge.people_say", icon='OUTLINER_OB_SPEAKER')


classes = (
    *_groups.values(),
    AGENT_BRIDGE_PG_people,
    *people_speaker.classes,
    AGENT_BRIDGE_OT_people_do,
    AGENT_BRIDGE_OT_people_say,
    AGENT_BRIDGE_OT_people_file,
    AGENT_BRIDGE_OT_people_step,
    AGENT_BRIDGE_OT_people_change,
    AGENT_BRIDGE_OT_people_put_back,
    AGENT_BRIDGE_OT_people_play,
    AGENT_BRIDGE_OT_people_select,
    AGENT_BRIDGE_PT_people,
)


def _heard_now() -> None:
    """The voices have just been set up: who only moved their lips is heard from now on."""
    from agent import people

    if any((record := _list(rig)) is not None and any(step.kind == "SAY" for step in record.steps) for rig in people.everyone()):
        _ = people.update()


def register() -> None:
    """After ``classes``."""
    bpy.types.WindowManager.agent_people = PointerProperty(type=AGENT_BRIDGE_PG_people, options={'SKIP_SAVE'})
    people_speaker.now.ready = _heard_now
    people_speaker.register()


def unregister() -> None:
    """Before ``classes``."""
    people_speaker.unregister()
    if bpy.app.timers.is_registered(_later):
        bpy.app.timers.unregister(_later)
    _waiting.clear()
    del bpy.types.WindowManager.agent_people
