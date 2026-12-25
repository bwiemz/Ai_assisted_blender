# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""
The Chat tab (3D view sidebar): talk to the assistant in Blender's own window (``chat``).

Enter sends, Shift+Enter begins a new line. It can be spoken too (``voice_panel``). The answer grows
while it is written, newest exchange first. Before each message the file is remembered
(``agent.checkpoint``), so the person can go back to before it; when an answer has changed the file,
that is one step of Blender's own undo. Nothing of a conversation is kept in the .blend file.
"""

# No ``from __future__ import annotations``: Blender reads the operators' property annotations
# as the property objects themselves.

__all__ = (
    "MODELS",
    "classes",
    "draw_settings",
    "register",
    "unregister",
)

import base64
import json
import os
import re
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

import bpy
from bpy.props import CollectionProperty, IntProperty, StringProperty

from . import chat, mcp_to_blender_server, voice_panel

#: The models to choose from: names Claude Code knows, each for the newest of its kind.
MODELS = (
    ('DEFAULT', "As Set in Claude Code", "The model Claude Code uses in a terminal"),
    ('fable', "Fable", "The most capable, for long and hard work; the dearest"),
    ('opus', "Opus", "For most work"),
    ('sonnet', "Sonnet", "Quicker and cheaper"),
    ('haiku', "Haiku", "The quickest and cheapest, for simple things"),
)
_CATEGORY = "Chat"
_HOME = "https://code.claude.com/docs/en/quickstart"
#: Exchanges the panel shows, and before how many of them the file is remembered.
_SHOWN = 12
_REMEMBERED = 6
#: The longest side and the most bytes of a picture that is sent as it is.
_SIDE = 1568
_BYTES = 3_500_000
_KINDS = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp"}
_PORTS = 20


@dataclass
class _Shown:
    """What the panel shows."""

    chat: "chat.Chat | None" = None
    text: str = ""
    pictures: "list[str]" = field(default_factory=list)
    after: "tuple[str, list[str]] | None" = None  # what to send once the present answer is there
    problem: str = ""
    missing: "chat.NotFound | None" = None  # what is not installed
    looked: float = float("-inf")
    points: "dict[int, str]" = field(default_factory=dict)  # the checkpoint before each message, by its number
    notes: "list[str]" = field(default_factory=list)  # what the assistant should know with the next message
    unfolded: "set[int]" = field(default_factory=set)
    push: str = ""  # an undo step to be made as soon as nothing is being dragged
    drawn: float = 0.0


_now = _Shown()

def _chat() -> chat.Chat:
    if _now.chat is None:
        folder = bpy.utils.user_resource('DATAFILES', path="agent_chat")
        _now.chat = chat.Chat(Path(folder), Path(bpy.app.tempdir))
    return _now.chat


def _preferences() -> Any:
    addons = bpy.context.preferences.addons if bpy.context.preferences is not None else {}
    return cast(Any, addons)[__package__].preferences


def _redraw() -> None:
    """Draw the tab anew, and not the scene beside it."""
    _now.drawn = time.monotonic()
    manager = bpy.context.window_manager
    for window in () if manager is None else manager.windows:
        for area in window.screen.areas:
            for region in area.regions if area.type == 'VIEW_3D' else ():
                if region.type == 'UI' and region.active_panel_category in {_CATEGORY, 'UNSUPPORTED'}:
                    region.tag_redraw()


# Sending.

def _listen(preferences: Any) -> int:
    """See to it that this Blender takes requests; the port. Another Blender may have the usual one."""
    from . import execute_interactive

    if mcp_to_blender_server.is_running():
        return mcp_to_blender_server.port()
    if not bpy.app.online_access:
        raise chat.NotFound('Blender may not go online. Switch on "Allow Online Access" in the preferences, under System')
    for port in range(preferences.port, preferences.port + _PORTS):
        try:
            mcp_to_blender_server.start(preferences.host, port)
        except OSError:
            continue
        if not bpy.app.timers.is_registered(execute_interactive.run):
            bpy.app.timers.register(execute_interactive.run, persistent=True)
        return port
    raise chat.NotFound(f"No free port from {preferences.port} on: the tools cannot reach this Blender")


def _about_the_file() -> str:
    """The state of the file, for the assistant."""
    context = bpy.context
    names = [obj.name for obj in context.selected_objects or ()]
    told: dict[str, Any] = {
        "file": Path(bpy.data.filepath).name or None, "unsaved_changes": bpy.data.is_dirty, "mode": context.mode,
        "active": None if context.object is None else context.object.name, "selected": names[:12]}
    if len(names) > 12:
        told["selected_in_all"] = len(names)
    scene = context.scene
    if scene is not None:
        told["frame"] = scene.frame_current
        if scene.annotation is not None:
            strokes = sum(len(frame.strokes) for layer in scene.annotation.layers
                          if not layer.is_ruler and not layer.annotation_hide for frame in layer.frames)
            if strokes:
                told["strokes_drawn_on_the_model"] = strokes
    if _now.notes:
        told["since_the_last_message"] = list(_now.notes)
    return json.dumps(told, ensure_ascii=False).replace("<", "\\u003c")


def _picture(path: str) -> "tuple[str, str]":
    """A picture's media type and base64 data, made smaller when it is large. :raises ValueError: When it cannot be read."""
    file = Path(path)
    kind = _KINDS.get(file.suffix.lower())
    try:
        image = bpy.data.images.load(path, check_existing=False)
    except RuntimeError as error:
        raise ValueError(f"{file.name} is not a picture Blender can read") from error
    try:
        width, height = image.size
        if not width or not height:
            raise ValueError(f"{file.name} is not a picture Blender can read")
        if kind is not None and max(width, height) <= _SIDE and file.stat().st_size <= _BYTES:
            return kind, base64.b64encode(file.read_bytes()).decode("ascii")
        scale = min(1.0, _SIDE / max(width, height))
        image.scale(max(1, round(width * scale)), max(1, round(height * scale)))
        with tempfile.TemporaryDirectory() as folder:
            smaller = Path(folder) / "picture.jpg"
            image.file_format = 'JPEG'
            image.save(filepath=str(smaller), quality=88)
            return "image/jpeg", base64.b64encode(smaller.read_bytes()).decode("ascii")
    finally:
        bpy.data.images.remove(image)


def _remember(number: int) -> None:
    """Remember the file as it is before message ``number``."""
    from agent import checkpoint

    _now.points[number] = checkpoint.push(f"__agent_chat_{number}__")
    for old in sorted(_now.points)[:-_REMEMBERED]:
        _forget(old)


def _forget(*numbers: int) -> None:
    from agent import checkpoint

    for number in numbers:
        try:
            checkpoint.drop(_now.points.pop(number))
        except KeyError:  # a file was loaded since
            pass


def _send(text: str, pictures: "list[str]") -> None:
    """Send a message, or keep it until the present answer is there."""
    talk, preferences = _chat(), _preferences()
    if talk.busy:
        _now.after = (text, pictures)
        return
    _now.problem = ""
    try:
        program = chat.find_program(preferences.chat_program)
        server = chat.find_server(bpy.app.binary_path, preferences.chat_server)
        shown = [_picture(path) for path in pictures]
        port = _listen(preferences)
        # The folders the token of this Blender is looked for in, and what the person set for the tools.
        tools = {key: value for key, value in os.environ.items()
                 if key in {"TMPDIR", "TEMP", "TMP"} or key.startswith(("XDG_", "BLENDER_", "AGENT_"))}
        tools |= {"BLENDER_MCP_HOST": preferences.host, "BLENDER_MCP_PORT": str(port), "BLENDER_PATH": bpy.app.binary_path,
                 "BLENDER_AGENT_AUTOSTART": "0"}  # it works in this Blender and in no other
        talk.asking = preferences.chat_ask
        model = "" if preferences.chat_model == 'DEFAULT' else preferences.chat_model
        exchange = talk.say(text, program=program, server=server, tools=tools, note=_about_the_file(), pictures=shown, model=model)
    except (chat.NotFound, ValueError, OSError) as error:
        _now.problem = str(error)
        _now.text = _now.text or text  # to be sent again
        _now.pictures = _now.pictures or pictures
        return
    _now.notes.clear()
    # Its first request is taken in a later turn of the main loop, so this is still the file it was sent with.
    _remember(exchange.number)
    if not bpy.app.timers.is_registered(_tick):
        bpy.app.timers.register(_tick, first_interval=0.05, persistent=True)


def _send_typed() -> None:
    text = _now.text.strip()
    if text or _now.pictures:
        pictures, _now.text, _now.pictures = _now.pictures, "", []
        _send(text or "See the picture", pictures)
    _redraw()


def _spoken(text: str) -> None:
    """What was said to the microphone goes on after what was typed, and is sent when the person wants that."""
    typed = _now.text.strip()
    _now.text = f"{typed} {text}" if typed else text
    if _preferences().voice_send:
        _send_typed()
    _redraw()


def _tick() -> "float | None":
    """Show what has come; the seconds to the next look, or None when the program is not running."""
    talk = _chat()
    was = talk.busy
    changed = talk.take()
    if was and not talk.busy:
        _over(talk)
    if _now.push:
        _push_undo()
    if _now.after is not None and not talk.busy:
        after, _now.after = _now.after, None
        if talk.exchanges[-1].state == "DONE":
            _send(*after)
        else:  # something went wrong, or was stopped: the person decides what is sent
            _now.text, _now.pictures = _now.text or after[0], _now.pictures or after[1]
        changed = True
    if changed or (talk.busy and time.monotonic() - _now.drawn > 1.0):
        _redraw()
    if talk.busy or _now.push:
        return 0.1
    return 2.0 if talk.running else None


def _named(names: "list[str]") -> str:
    # "Step 2" before "Step 10".
    names = sorted(names, key=lambda name: [(not part.isdigit(), int(part) if part.isdigit() else 0, part.lower())
                                            for part in re.split(r"(\d+)", name)])
    return ", ".join(names[:4]) + (f" and {len(names) - 4} more" if len(names) > 4 else "")


def _changes(number: int) -> str:
    """What is different in the file since message ``number``, in words; empty when nothing is."""
    from agent import checkpoint

    if number not in _now.points:  # another file was opened
        return ""
    try:
        found = checkpoint.diff(_now.points[number])
    except (KeyError, RuntimeError):
        return "Changed the file"
    added, removed = (found[key].get("OBJECT") or [] for key in ("added", "removed"))
    told = [f"{word} {_named(names)}" for word, names in (("Added", added), ("Removed", removed)) if names]
    objects: dict[str, None] = {}
    others: dict[str, None] = {}
    for key in found["changed"]:
        kind, _, name = key.partition(":")
        if kind == "OBJECT":
            objects[name] = None
        elif kind in {"MESH", "CURVE", "CURVES", "ARMATURE", "LIGHT", "CAMERA", "KEY", "FONT", "GREASEPENCIL"}:
            users = [obj.name for obj in bpy.data.objects if obj.data is not None and obj.data.name == name]
            objects |= dict.fromkeys(user for user in users if user not in added)
        elif kind not in {"SCENE", "COLLECTION"}:
            others[name] = None
    if objects or others:
        told.append(f"Changed {_named([*objects, *others])}")
    elif not told:
        kinds = {**found["added"], **found["removed"]}
        if kinds:
            told.append(f"Changed the file's {', '.join(sorted(kind.lower().replace('_', ' ') + 's' for kind in kinds))}")
        elif found["changed"]:
            told.append("Changed the scene's settings")
    return ". ".join(told)


def _over(talk: chat.Chat) -> None:
    exchange = talk.exchanges[-1]
    if exchange.worked:
        exchange.changed = _changes(exchange.number)
    if exchange.changed:
        words = " ".join(exchange.said.split())
        _now.push = f"Chat: {words[:40]}{'…' if len(words) > 40 else ''}"
    try:
        talk.keep()
    except OSError as error:
        print(f"The chat could not be written down: {error}")


def _push_undo() -> None:
    """Make what an answer changed a step of Blender's undo, so Ctrl+Z takes back that and not the person's own last step."""
    manager = bpy.context.window_manager
    windows = [] if manager is None else list(manager.windows)
    if any(window.modal_operators for window in windows):
        return  # something is being dragged: at the next tick
    message, _now.push = _now.push, ""
    if windows:
        with bpy.context.temp_override(window=windows[0]):
            _ = bpy.ops.ed.undo_push(message=message)


# The text box.

def _typed(_self: Any, value: str) -> None:
    """Take what was typed. This is called when the text box is left, be it with Enter or with a click elsewhere."""
    _now.text = value
    if value.strip() and not bpy.app.background:
        try:
            _ = bpy.ops.agent_bridge.chat_entered('INVOKE_DEFAULT')
        except RuntimeError:  # set by a script, with no window
            pass


class AGENT_BRIDGE_OT_chat_entered(bpy.types.Operator):  # type: ignore[misc]
    """Send what was typed when the text box was left with Enter"""
    bl_idname = "agent_bridge.chat_entered"
    bl_label = "Chat Text Entered"
    bl_options = {'INTERNAL'}  # noqa: RUF012 (Blender reads a plain set of option names)

    def invoke(self, context: bpy.types.Context, event: bpy.types.Event) -> "set[Any]":
        del context
        # Not from in here: the text box is still being left.
        if event.type in {'RET', 'NUMPAD_ENTER'} and not bpy.app.timers.is_registered(_send_typed):
            bpy.app.timers.register(_send_typed, first_interval=0.0)
        return {'FINISHED'}


class AGENT_BRIDGE_OT_chat_send(bpy.types.Operator):  # type: ignore[misc]
    """Send the message. Enter in the text box does it too; Shift+Enter begins a new line"""
    bl_idname = "agent_bridge.chat_send"
    bl_label = "Send"
    bl_options = {'INTERNAL'}  # noqa: RUF012 (Blender reads a plain set of option names)

    text: StringProperty(options={'SKIP_SAVE', 'HIDDEN'})  # type: ignore[valid-type]

    def execute(self, context: bpy.types.Context) -> "set[Any]":
        del context
        if self.text:
            _now.text = self.text
        if not _now.text.strip() and not _now.pictures:
            self.report({'INFO'}, "Type what you want first")
            return {'CANCELLED'}
        _send_typed()
        if _now.problem:
            self.report({'WARNING'}, _now.problem)
            return {'CANCELLED'}
        return {'FINISHED'}


class AGENT_BRIDGE_OT_chat_stop(bpy.types.Operator):  # type: ignore[misc]
    """Stop the assistant. What it has done so far stays"""
    bl_idname = "agent_bridge.chat_stop"
    bl_label = "Stop"
    bl_options = {'INTERNAL'}  # noqa: RUF012 (Blender reads a plain set of option names)

    def execute(self, context: bpy.types.Context) -> "set[Any]":
        del context
        _chat().stop()
        return {'FINISHED'}


class AGENT_BRIDGE_OT_chat_answer(bpy.types.Operator):  # type: ignore[misc]
    """Answer whether the assistant may do this"""
    bl_idname = "agent_bridge.chat_answer"
    bl_label = "Answer"
    bl_options = {'INTERNAL'}  # noqa: RUF012 (Blender reads a plain set of option names)

    answer: StringProperty(options={'SKIP_SAVE', 'HIDDEN'})  # type: ignore[valid-type]

    @classmethod
    def description(cls, context: bpy.types.Context, properties: Any) -> str:
        del context
        return {"ONCE": "Let it do this, and ask again the next time",
                "CHAT": "Let it do this and anything of the kind until you begin a new chat",
                "NO": "Do not let it do this. It goes on without"}.get(properties.answer, "")

    def execute(self, context: bpy.types.Context) -> "set[Any]":
        del context
        _chat().answer(allow=self.answer in {"ONCE", "CHAT"}, rest=self.answer == "CHAT")
        _redraw()
        return {'FINISHED'}


class AGENT_BRIDGE_OT_chat_read(bpy.types.Operator):  # type: ignore[misc]
    """Read all of what it wants to do"""
    bl_idname = "agent_bridge.chat_read"
    bl_label = "Read All of It"
    bl_options = {'INTERNAL'}  # noqa: RUF012 (Blender reads a plain set of option names)

    def invoke(self, context: bpy.types.Context, event: bpy.types.Event) -> "set[Any]":
        del event
        return cast("set[Any]", context.window_manager.invoke_popup(self, width=700))

    def draw(self, context: bpy.types.Context) -> None:
        del context
        asks = _chat().asks
        column = self.layout.column(align=True)
        column.scale_y = 0.75
        lines = asks[0].shown.splitlines() if asks else ["This was answered"]
        for line in lines[:80]:
            column.label(text=line or " ", translate=False)
        if len(lines) > 80:
            column.label(text=f"… and {len(lines) - 80} more lines", translate=False)

    def execute(self, context: bpy.types.Context) -> "set[Any]":
        del context
        return {'FINISHED'}


class AGENT_BRIDGE_OT_chat_new(bpy.types.Operator):  # type: ignore[misc]
    """Begin a new conversation. The assistant forgets this one; the scene stays as it is"""
    bl_idname = "agent_bridge.chat_new"
    bl_label = "New Chat"
    bl_options = {'INTERNAL'}  # noqa: RUF012 (Blender reads a plain set of option names)

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        del context
        return _now.chat is not None and bool(_now.chat.exchanges)

    def execute(self, context: bpy.types.Context) -> "set[Any]":
        del context
        _chat().new()
        _forget(*_now.points)
        _now.unfolded.clear()
        _now.notes.clear()
        _now.problem, _now.after = "", None
        _redraw()
        return {'FINISHED'}


class AGENT_BRIDGE_OT_chat_go_on(bpy.types.Operator):  # type: ignore[misc]
    """Go on with the conversation from before Blender was closed"""
    bl_idname = "agent_bridge.chat_go_on"
    bl_label = "Go On with the Last Chat"
    bl_options = {'INTERNAL'}  # noqa: RUF012 (Blender reads a plain set of option names)

    def execute(self, context: bpy.types.Context) -> "set[Any]":
        del context
        if not _chat().go_on():
            self.report({'WARNING'}, "The last chat cannot be read")
            return {'CANCELLED'}
        return {'FINISHED'}


class AGENT_BRIDGE_OT_chat_back(bpy.types.Operator):  # type: ignore[misc]
    """Go back to how the file was before this message"""
    bl_idname = "agent_bridge.chat_back"
    bl_label = "Go Back to Before This Message"
    bl_options = {'INTERNAL'}  # noqa: RUF012 (Blender reads a plain set of option names)

    number: IntProperty(options={'SKIP_SAVE', 'HIDDEN'})  # type: ignore[valid-type]

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        del context
        if _now.chat is not None and _now.chat.busy:
            cls.poll_message_set("Stop the assistant first")
            return False
        return True

    def invoke(self, context: bpy.types.Context, event: bpy.types.Event) -> "set[Any]":
        return cast("set[Any]", context.window_manager.invoke_confirm(
            self, event, title="Go Back?", confirm_text="Go Back",
            message="Everything done since then is undone, what you did yourself included. Ctrl+Z brings it back"))

    def execute(self, context: bpy.types.Context) -> "set[Any]":
        del context
        from agent import checkpoint

        name = _now.points.get(self.number)
        try:
            if name is None:
                raise KeyError(self.number)
            checkpoint.restore(name)
        except KeyError:
            self.report({'WARNING'}, "The file from back then is no longer in memory")
            return {'CANCELLED'}
        for exchange in _chat().exchanges:
            if exchange.number >= self.number:
                exchange.undone = True
        _forget(*[number for number in _now.points if number > self.number])
        said = next((exchange.said for exchange in _chat().exchanges if exchange.number == self.number), "")
        _now.notes.append(f"The person went back to how the file was before their message {said[:80]!r}")
        for window in bpy.context.window_manager.windows:
            for area in window.screen.areas:
                area.tag_redraw()
        return {'FINISHED'}


class AGENT_BRIDGE_OT_chat_copy(bpy.types.Operator):  # type: ignore[misc]
    """Copy the answer"""
    bl_idname = "agent_bridge.chat_copy"
    bl_label = "Copy the Answer"
    bl_options = {'INTERNAL'}  # noqa: RUF012 (Blender reads a plain set of option names)

    number: IntProperty(options={'SKIP_SAVE', 'HIDDEN'})  # type: ignore[valid-type]

    def execute(self, context: bpy.types.Context) -> "set[Any]":
        for exchange in _chat().exchanges:
            if exchange.number == self.number:
                context.window_manager.clipboard = exchange.text or exchange.error
                self.report({'INFO'}, "Copied")
        return {'FINISHED'}


class AGENT_BRIDGE_OT_chat_unfold(bpy.types.Operator):  # type: ignore[misc]
    """Show or hide what the assistant did, step by step"""
    bl_idname = "agent_bridge.chat_unfold"
    bl_label = "Show the Steps"
    bl_options = {'INTERNAL'}  # noqa: RUF012 (Blender reads a plain set of option names)

    number: IntProperty(options={'SKIP_SAVE', 'HIDDEN'})  # type: ignore[valid-type]

    def execute(self, context: bpy.types.Context) -> "set[Any]":
        del context
        _now.unfolded ^= {self.number}
        return {'FINISHED'}


class AGENT_BRIDGE_OT_chat_attach(bpy.types.Operator):  # type: ignore[misc]
    """Add pictures to the message, such as a photo or a drawing of what you want"""
    bl_idname = "agent_bridge.chat_attach"
    bl_label = "Add Pictures"
    bl_options = {'INTERNAL'}  # noqa: RUF012 (Blender reads a plain set of option names)

    directory: StringProperty(subtype='DIR_PATH', options={'SKIP_SAVE', 'HIDDEN'})  # type: ignore[valid-type]
    files: CollectionProperty(type=bpy.types.OperatorFileListElement, options={'SKIP_SAVE', 'HIDDEN'})  # type: ignore[valid-type]
    filter_image: bpy.props.BoolProperty(default=True, options={'SKIP_SAVE', 'HIDDEN'})  # type: ignore[valid-type]
    filter_folder: bpy.props.BoolProperty(default=True, options={'SKIP_SAVE', 'HIDDEN'})  # type: ignore[valid-type]

    def invoke(self, context: bpy.types.Context, event: bpy.types.Event) -> "set[Any]":
        del event
        context.window_manager.fileselect_add(self)
        return {'RUNNING_MODAL'}

    def execute(self, context: bpy.types.Context) -> "set[Any]":
        del context
        for file in self.files:
            path = Path(bpy.path.abspath(self.directory)) / file.name
            if path.is_file() and str(path) not in _now.pictures:
                _now.pictures.append(str(path))
        _redraw()
        return {'FINISHED'}


class AGENT_BRIDGE_OT_chat_detach(bpy.types.Operator):  # type: ignore[misc]
    """Leave this out"""
    bl_idname = "agent_bridge.chat_detach"
    bl_label = "Leave Out"
    bl_options = {'INTERNAL'}  # noqa: RUF012 (Blender reads a plain set of option names)

    index: IntProperty(options={'SKIP_SAVE', 'HIDDEN'})  # type: ignore[valid-type]

    def execute(self, context: bpy.types.Context) -> "set[Any]":
        del context
        if self.index < 0:
            _now.after = None
        elif self.index < len(_now.pictures):
            del _now.pictures[self.index]
        return {'FINISHED'}


# The panel.

def draw_settings(layout: bpy.types.UILayout, preferences: Any) -> None:
    """The chat's settings, in its popover and in the add-on's preferences."""
    layout.prop(preferences, "chat_model")
    layout.prop(preferences, "chat_ask")
    voice_panel.draw_settings(layout, preferences)
    layout.prop(preferences, "chat_program", placeholder="Found by itself")
    layout.prop(preferences, "chat_server", placeholder="Found by itself")


def _look(preferences: Any) -> None:
    """See whether the programs are there, unless that was done just now."""
    if time.monotonic() - _now.looked < 5.0:
        return
    _now.looked = time.monotonic()
    try:
        _ = chat.find_program(preferences.chat_program), chat.find_server(bpy.app.binary_path, preferences.chat_server)
        _now.missing = None
    except chat.NotFound as error:
        _now.missing = error


class AGENT_BRIDGE_PT_chat_settings(bpy.types.Panel):  # type: ignore[misc]
    bl_idname = "AGENT_BRIDGE_PT_chat_settings"
    bl_label = "Chat Settings"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'HEADER'
    bl_ui_units_x = 16

    def draw(self, context: bpy.types.Context) -> None:
        del context
        layout = self.layout
        layout.use_property_split = True
        layout.use_property_decorate = False
        draw_settings(layout, _preferences())


class AGENT_BRIDGE_PT_chat(bpy.types.Panel):  # type: ignore[misc]
    bl_idname = "AGENT_BRIDGE_PT_chat"
    bl_label = "Chat"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = _CATEGORY
    bl_options = {'HIDE_HEADER'}  # noqa: RUF012 (Blender reads a plain set of option names)

    def draw(self, context: bpy.types.Context) -> None:
        layout, talk, preferences = self.layout, _chat(), _preferences()
        _look(preferences)
        if _now.missing and not talk.exchanges:
            _draw_missing(layout, preferences, _now.missing)
            return
        layout.textbox(context.window_manager, "agent_chat_text", text="", initial_visible_lines=3,
                       placeholder=voice_panel.placeholder())
        for index, path in enumerate(_now.pictures):
            row = layout.row(align=True)
            row.label(text=Path(path).name, icon='IMAGE_DATA', translate=False)
            row.operator("agent_bridge.chat_detach", text="", icon='X', emboss=False).index = index
        row = layout.row(align=True)
        row.scale_y = 1.3
        if talk.busy:
            row.operator("agent_bridge.chat_stop", icon='CANCEL', text="Stop")
        else:
            row.operator("agent_bridge.chat_send", icon='PLAY')
        voice_panel.button(row)
        row.operator("agent_bridge.chat_attach", text="", icon='IMAGE_DATA')
        row.operator("agent_bridge.chat_new", text="", icon='FILE_NEW')
        row.popover("AGENT_BRIDGE_PT_chat_settings", text="", icon='PREFERENCES')
        voice_panel.draw(layout)
        for trouble in filter(None, (_now.problem, talk.trouble)):
            layout.label_multiline(text=trouble, icon='STATUS_WARNING', translate=False)
        if _now.after is not None:
            row = layout.row(align=True)
            row.label(text=f"Next: {_now.after[0]}", icon='SORTTIME', translate=False)
            row.operator("agent_bridge.chat_detach", text="", icon='X', emboss=False).index = -1
        if talk.asks:
            _draw_ask(layout, talk.asks[0])
        if not talk.exchanges:
            column = layout.column()
            if talk.kept():
                column.operator("agent_bridge.chat_go_on", icon='RECOVER_LAST')
            hint = column.column()
            hint.active = False
            hint.label_multiline(text="Say what to make or change, such as “a stone bridge over the river” or “make this "
                                 "part rounder”. Select or draw on what you mean. Enter sends, Shift+Enter begins a new line.")
        for exchange in reversed(talk.exchanges[-_SHOWN:]):
            _draw_exchange(layout, talk, exchange)


def _draw_missing(layout: bpy.types.UILayout, preferences: Any, missing: chat.NotFound) -> None:
    layout.label_multiline(text=str(missing), icon='STATUS_WARNING', translate=False)
    if missing.needs == "PROGRAM":
        layout.label_multiline(text="The chat uses Claude Code, with your own Claude account. Install it, run “claude” once in a "
                               "terminal to sign in, and come back here.")
        layout.operator("wm.url_open", text="Get Claude Code", icon='URL').url = _HOME
    column = layout.column()
    column.use_property_split = True
    column.use_property_decorate = False
    column.prop(preferences, "chat_program" if missing.needs == "PROGRAM" else "chat_server", placeholder="Found by itself")


def _draw_ask(layout: bpy.types.UILayout, ask: chat.Ask) -> None:
    box = layout.box()
    what = "run code it wrote" if ask.is_code else f"use “{chat.title(ask.tool)}”"
    box.label_multiline(text=f"May it {what}?", icon='QUESTION', translate=False)
    lines = ask.shown.strip().splitlines()
    column = box.column(align=True)
    column.scale_y = 0.75
    column.active = False
    for line in lines[:8]:
        column.label(text=line or " ", translate=False)
    if len(lines) > 8 or any(len(line) > 40 for line in lines):
        box.operator("agent_bridge.chat_read", text=f"Read All {len(lines)} Lines" if len(lines) > 1 else "Read All of It",
                     icon='TEXT')
    column = box.column(align=True)
    row = column.row(align=True)
    row.operator("agent_bridge.chat_answer", text="Allow", icon='CHECKMARK').answer = "ONCE"
    row.operator("agent_bridge.chat_answer", text="Don't", icon='X').answer = "NO"
    column.operator("agent_bridge.chat_answer", text="Allow in This Chat").answer = "CHAT"


def _draw_exchange(layout: bpy.types.UILayout, talk: chat.Chat, exchange: chat.Exchange) -> None:
    box = layout.box()
    row = box.row()
    row.label_multiline(text=exchange.said, icon='USER', translate=False)
    buttons = row.row(align=True)
    if exchange.text and exchange.state != "WAITING":
        buttons.operator("agent_bridge.chat_copy", text="", icon='COPYDOWN', emboss=False).number = exchange.number
    if exchange.number in _now.points and exchange.changed:
        buttons.operator("agent_bridge.chat_back", text="", icon='LOOP_BACK', emboss=False).number = exchange.number
    if exchange.pictures:
        box.label(text=f"{exchange.pictures} picture{'' if exchange.pictures == 1 else 's'}", icon='IMAGE_DATA')
    body = box.column()
    body.active = not exchange.undone
    if exchange.steps:
        _draw_steps(body, exchange)
    text = exchange.text
    if exchange.state == "WAITING" and talk.live:
        text = f"{text}\n\n{talk.live}" if text else talk.live
    if text:
        body.label_markdown(text=text, translate=False)
    foot = body.column()
    if exchange.changed:
        foot.label_multiline(text=exchange.changed, icon='LOOP_BACK' if exchange.undone else 'CHECKMARK', translate=False)
    if exchange.state == "FAILED":
        foot.label_multiline(text=exchange.error, icon='STATUS_WARNING', translate=False)
    foot = foot.row()
    foot.active = False
    if exchange.state == "WAITING":
        waits = "Waiting for you" if talk.asks else "Writing" if talk.live else "Working"
        foot.label_multiline(text=f"{talk.waits or waits}… {talk.seconds:.0f} s", icon='SORTTIME', translate=False)
    else:
        told = {"STOPPED": "Stopped after ", "FAILED": "Failed after "}.get(exchange.state, "")
        told += f"{exchange.seconds:.0f} s" + (f", ${exchange.cost:.2f}" if exchange.cost >= 0.005 else "")
        foot.label(text=told + (", undone since" if exchange.undone else ""))


def _draw_steps(layout: bpy.types.UILayout, exchange: chat.Exchange) -> None:
    icons = {"RUNNING": 'SORTTIME', "DONE": 'CHECKMARK', "FAILED": 'X'}
    unfolded = exchange.number in _now.unfolded
    row = layout.row(align=True)
    row.alignment = 'LEFT'
    count = len(exchange.steps)
    text = f"{count} step{'' if count == 1 else 's'}"
    if exchange.state == "WAITING" and not unfolded:
        text += f": {chat.title(exchange.steps[-1].tool)}"
    row.operator("agent_bridge.chat_unfold", text=text, emboss=False,
                 icon='DOWNARROW_HLT' if unfolded else 'RIGHTARROW').number = exchange.number
    if not unfolded:
        return
    column = layout.column(align=True)
    for step in exchange.steps:
        column.label(text=chat.title(step.tool), icon=icons[step.state], translate=False)
        if step.note:
            note = column.row()
            note.active = False
            note.label_multiline(text=step.note, icon='BLANK1', max_lines=3, translate=False)


classes = (
    AGENT_BRIDGE_OT_chat_entered,
    AGENT_BRIDGE_OT_chat_send,
    AGENT_BRIDGE_OT_chat_stop,
    AGENT_BRIDGE_OT_chat_answer,
    AGENT_BRIDGE_OT_chat_read,
    AGENT_BRIDGE_OT_chat_new,
    AGENT_BRIDGE_OT_chat_go_on,
    AGENT_BRIDGE_OT_chat_back,
    AGENT_BRIDGE_OT_chat_copy,
    AGENT_BRIDGE_OT_chat_unfold,
    AGENT_BRIDGE_OT_chat_attach,
    AGENT_BRIDGE_OT_chat_detach,
    AGENT_BRIDGE_PT_chat_settings,
    AGENT_BRIDGE_PT_chat,
)


@bpy.app.handlers.persistent
def _loaded(_path: str) -> None:
    """Another file is open: what was remembered of the last one is gone."""
    _now.points.clear()
    _now.push = ""


def register() -> None:
    # Read and written through functions, so what is typed is never written into a .blend file.
    bpy.types.WindowManager.agent_chat_text = StringProperty(
        name="Message", description="Enter sends it, Shift+Enter begins a new line", get=lambda _self: _now.text, set=_typed)
    bpy.app.handlers.load_post.append(_loaded)
    voice_panel.now.heard, voice_panel.now.redraw = _spoken, _redraw


def unregister() -> None:
    for timer in (_tick, _send_typed):
        if bpy.app.timers.is_registered(timer):
            bpy.app.timers.unregister(timer)
    if _now.chat is not None:
        _now.chat.close()
        _now.chat = None
    bpy.app.handlers.load_post.remove(_loaded)
    del bpy.types.WindowManager.agent_chat_text
