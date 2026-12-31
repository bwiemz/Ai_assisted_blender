# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""
Speaking to the chat (``chat_panel``): hold a key, or press the button, and say it.

The words are written down on this computer by a program of its own (``agent_listener``), which is set
up once, from the Chat tab. It is started by the first word and put away when nothing was said for a
while (``IDLE``), since it takes about 1 GB of memory. While somebody speaks, what was understood so
far is shown in the Chat tab, over the 3D view and in the status bar.
"""

# No ``from __future__ import annotations``: Blender reads the operators' property annotations
# as the property objects themselves.

__all__ = (
    "Voice",
    "button",
    "classes",
    "draw",
    "draw_settings",
    "microphone",
    "now",
    "placeholder",
    "register",
    "unregister",
)

import math
import os
import textwrap
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import bpy
import bpy.utils.previews
from bpy.props import BoolProperty

from . import chat, helper_panel

#: Seconds without a word after which the listener is put away.
IDLE = 300.0
#: A key let go sooner than this was tapped, not held: it listens on until the next tap.
_TAP = 0.35
#: The key to hold.
_KEY = 'F8'
_ENDED = ("DONE", "FAILED", "CANCELLED")
#: Seconds the panel goes on what it last read from the disk.
_FRESH = 3.0
_IDNAME = "agent_bridge.chat_speak"


class Voice:
    """What goes on with the listener, in Blender's main thread."""

    def __init__(self) -> None:
        self.state: str = "OFF"  # LISTENING, WRITING (the rest of what was said is written down)
        self.held: bool = False  # the key is held down: letting go of it is the end
        self.level: float = 0.0
        self.words: str = ""
        self.problem: str = ""
        self.setup: dict[str, Any] | None = None  # the setup it follows
        self.missing: str | None = None  # what is not set up
        self.possible: bool = True  # to set it up on this system
        self.heard: Callable[[str], None] = lambda _text: None
        self.redraw: Callable[[], None] = lambda: None
        self._program: chat.Program | None = None
        self._read: float = float("-inf")
        self._last: float = 0.0
        self._dropping: int = 0  # what comes before it says so belongs to what was dropped
        self._shown: str = ""

    # The setup.

    def look(self) -> None:
        """Read what is set up, unless it was read just now."""
        if time.monotonic() - self._read < _FRESH:
            return
        from agent_listener.setup import LISTENER

        self.missing = LISTENER.check()
        self.possible = LISTENER.unsupported() is None
        if self.missing is not None:
            running = LISTENER.state()
            if running is not None and (self.setup is not None or running["state"] not in _ENDED):
                self.setup = running
        self._read = time.monotonic()
        if self.setting_up:
            _follow()

    @property
    def setting_up(self) -> bool:
        return self.setup is not None and self.setup["state"] not in _ENDED

    def set_up(self) -> None:
        """:raises RuntimeError: When it cannot be started."""
        from agent_listener.setup import LISTENER

        self.setup = LISTENER.start(agreed=True)
        self._read = float("-inf")
        _follow()

    def cancel_setup(self) -> None:
        from agent_generator import jobs
        from agent_listener.setup import LISTENER

        self.setup = jobs.cancel(LISTENER.folder())

    # What the person does.

    def listen(self) -> None:
        """Begin to listen. :raises RuntimeError: When it is not set up."""
        from agent_listener.setup import LISTENER

        if self.state != "OFF":
            return
        missing = LISTENER.check()
        if missing is not None:
            raise RuntimeError(missing[0].upper() + missing[1:])
        if self._program is None:
            modules = Path(cast(str, __import__("agent_listener").__file__)).resolve().parents[1]
            environment = {name: value for name, value in os.environ.items() if name not in ("PYTHONPATH", "PYTHONHOME")}
            environment |= {"PYTHONPATH": str(modules), "PYTHONDONTWRITEBYTECODE": "1", "PYTHONUTF8": "1"}
            try:
                self._program = chat.Program([LISTENER.python(), "-m", "agent_listener.run"], LISTENER.home(), environment)
            except OSError as error:
                raise RuntimeError(f"The listener does not start: {error}") from error
        self.problem, self.words, self.level = "", "", 0.0
        self.state = "LISTENING"
        self._program.say({"do": "LISTEN"})
        _follow()
        self.show()

    def done(self) -> None:
        """That is all: write down the rest of it."""
        if self.state == "LISTENING" and self._program is not None:
            self._program.say({"do": "DONE"})
            self.state = "WRITING"
            self.show()

    def drop(self) -> None:
        """Forget what was said."""
        if self.state != "OFF" and self._program is not None:
            self._program.say({"do": "DROP"})
            self._dropping += 1
            self._over()

    def put_away(self) -> None:
        """End the listener's program."""
        if self._program is not None:
            _ = self._program.end()
            self._program, self._dropping = None, 0
        self._over()

    # What comes back.

    def take(self) -> "float | None":
        """Work off what the listener has said; the seconds to the next look, or None when there is nothing to wait for."""
        while self._program is not None and not self._program.heard.empty():
            said = self._program.heard.get()
            if said is None:
                told = self._program.complaints
                self._program, self._dropping = None, 0
                if self.state != "OFF":
                    self._over(f"The listener has stopped{': ' + told[-1] if told else ''}")
                break
            self._last = time.monotonic()
            self._take(said)
        if self.setting_up:
            from agent_listener.setup import LISTENER

            self.setup = LISTENER.state()
            self._read = float("-inf")
            self.redraw()
        if self.state != "OFF":
            return 0.05
        if self._program is not None and time.monotonic() - self._last > IDLE:
            self.put_away()
        return 1.0 if self.setting_up else 5.0 if self._program is not None else None

    def _take(self, said: "dict[str, Any]") -> None:
        kind = said.get("is")
        if self._dropping:
            self._dropping -= kind == "DROPPED"
        elif kind == "PROBLEM":  # also when it breaks before anything is said
            self._over(str(said.get("message", "")))
        elif self.state == "OFF":  # it was dropped since
            return
        elif kind == "LISTENING":
            self.level = float(said.get("level", 0.0))
            self.redraw()
        elif kind == "WORDS":
            self.words = str(said.get("text", ""))
            self.show()
        elif kind == "HEARD":
            text = str(said.get("text", "")).strip()
            self._over("" if text else "Nothing was heard")
            if text:
                self.heard(text)

    def _over(self, problem: str = "") -> None:
        self.state, self.words, self.level, self.problem, self.held = "OFF", "", 0.0, problem, False
        self.show()

    def show(self) -> None:
        """Say in the status bar and over the 3D view what goes on."""
        self.redraw()
        manager = bpy.context.window_manager
        words = {"LISTENING": f"Listening: {self.words}" if self.words else "Listening",
                 "WRITING": f"Writing down: {self.words}" if self.words else "Writing down"}.get(self.state, "")
        if words == self._shown or manager is None:
            return
        self._shown = words
        for window in manager.windows:
            if window.workspace is not None:
                window.workspace.status_text_set(words or None)
            for area in window.screen.areas:
                for region in area.regions if area.type == 'VIEW_3D' else ():
                    if region.type == 'WINDOW':
                        region.tag_redraw()


now = Voice()


def _tick() -> "float | None":
    return now.take()


def _follow() -> None:
    """Look what comes, from now on often."""
    if bpy.app.timers.is_registered(_tick):
        bpy.app.timers.unregister(_tick)
    bpy.app.timers.register(_tick, first_interval=0.02, persistent=True)


def _key() -> "bpy.types.KeyMapItem | None":
    """The key to hold, as the person has set it."""
    manager = bpy.context.window_manager
    for config in () if manager is None else (manager.keyconfigs.user, manager.keyconfigs.addon):
        keymap = None if config is None else config.keymaps.get("Window")
        for item in () if keymap is None else keymap.keymap_items:
            if item.idname == _IDNAME:
                return item
    return None


def _key_name() -> str:
    item = _key()
    return "" if item is None or not item.active or item.type == 'NONE' else item.to_string()


class AGENT_BRIDGE_OT_chat_speak(bpy.types.Operator):  # type: ignore[misc]
    """Say what you want instead of typing it. Press again when you are done"""

    bl_idname = _IDNAME
    bl_label = "Speak to the Chat"
    bl_options = {'INTERNAL'}  # noqa: RUF012 (Blender reads a plain set of option names)

    @classmethod
    def description(cls, context: bpy.types.Context, properties: Any) -> str:
        del context, properties
        key = _key_name()
        return ("Say what you want instead of typing it. Press again when you are done"
                + (f".\nFrom anywhere: hold {key} while you speak, or tap it and tap it again" if key else ""))

    def invoke(self, context: bpy.types.Context, event: bpy.types.Event) -> "set[Any]":
        if now.state == "LISTENING":
            now.done()
            return {'FINISHED'}
        if now.state == "WRITING":
            return {'CANCELLED'}
        now.look()
        if now.setting_up:
            self.report({'INFO'}, "The listener is still being set up")
            return {'CANCELLED'}
        if now.missing is not None and now.possible:
            return cast("set[Any]", bpy.ops.agent_bridge.voice_setup('INVOKE_DEFAULT'))
        try:
            now.listen()
        except RuntimeError as error:
            self.report({'WARNING'}, str(error))
            return {'CANCELLED'}
        # The key that is held down; empty when it goes on until the next press.
        self._held = event.type if event.value == 'PRESS' and 'MOUSE' not in event.type else ""
        self._begun = event.type if self._held else ""
        now.held = bool(self._held)
        self._since = time.monotonic()
        self._timer = context.window_manager.event_timer_add(0.1, window=context.window)
        context.window_manager.modal_handler_add(self)
        return {'RUNNING_MODAL'}

    def modal(self, context: bpy.types.Context, event: bpy.types.Event) -> "set[Any]":
        if now.state != "LISTENING":
            return self._end(context)
        if event.type == 'ESC' and event.value == 'PRESS':
            now.drop()
            return self._end(context)
        if self._held:
            if event.type == self._held and event.value == 'RELEASE':
                if time.monotonic() - self._since >= _TAP:
                    now.done()
                    return self._end(context)
                self._held, now.held = "", False
                now.show()
                return {'RUNNING_MODAL'}
            if event.type == 'WINDOW_DEACTIVATE':  # that the key is let go would not be seen
                now.done()
                return self._end(context)
            return {'RUNNING_MODAL'} if event.type == self._held else {'PASS_THROUGH'}
        if event.value == 'PRESS' and event.type in {self._begun or _KEY, 'RET', 'NUMPAD_ENTER'}:
            now.done()
            return self._end(context)
        return {'PASS_THROUGH'}

    def cancel(self, context: bpy.types.Context) -> None:
        now.drop()
        _ = self._end(context)

    def _end(self, context: bpy.types.Context) -> "set[Any]":
        context.window_manager.event_timer_remove(self._timer)
        return {'FINISHED'}


class AGENT_BRIDGE_OT_voice_setup(bpy.types.Operator):  # type: ignore[misc]
    """Download the listener to this computer, once"""

    bl_idname = "agent_bridge.voice_setup"
    bl_label = "Set Up Speaking to the Chat"
    bl_options = {'INTERNAL'}  # noqa: RUF012 (Blender reads a plain set of option names)

    agree: BoolProperty(name="I agree to its licences", default=False,  # type: ignore[valid-type]
                        options={'SKIP_SAVE'})

    def invoke(self, context: bpy.types.Context, event: bpy.types.Event) -> "set[Any]":
        del event
        return cast("set[Any]", context.window_manager.invoke_props_dialog(self, width=480, title=self.bl_label,
                                                                           confirm_text="Download"))

    def draw(self, context: bpy.types.Context) -> None:
        del context
        from agent_listener.setup import LISTENER

        helper_panel.agreement(self.layout, LISTENER, "Your voice never leaves this computer: only the words go to the chat.")
        self.layout.prop(self, "agree")

    def execute(self, context: bpy.types.Context) -> "set[Any]":
        del context
        if not self.agree:
            self.report({'ERROR'}, "Nothing was downloaded: agree to the licences to go on")
            return {'CANCELLED'}
        try:
            now.set_up()
        except (OSError, RuntimeError) as error:
            self.report({'ERROR'}, str(error))
            return {'CANCELLED'}
        return {'FINISHED'}


class AGENT_BRIDGE_OT_voice_cancel(bpy.types.Operator):  # type: ignore[misc]
    """Stop it. A setup goes on where it was when it is started again"""

    bl_idname = "agent_bridge.voice_cancel"
    bl_label = "Cancel"
    bl_options = {'INTERNAL'}  # noqa: RUF012 (Blender reads a plain set of option names)

    def execute(self, context: bpy.types.Context) -> "set[Any]":
        del context
        if now.setting_up:
            now.cancel_setup()
        else:
            now.drop()
        return {'FINISHED'}


# What the Chat tab shows of it.

def button(row: bpy.types.UILayout) -> None:
    """The button to speak."""
    row.operator(AGENT_BRIDGE_OT_chat_speak.bl_idname, text="", icon_value=microphone(), depress=now.state == "LISTENING")


def microphone() -> int:
    """A microphone, which Blender's own icons do not have, in the colour of the text on buttons."""
    global _icons
    if _icons is None:
        _icons = bpy.utils.previews.new()
    preferences = bpy.context.preferences
    red, green, blue = (0.9, 0.9, 0.9) if preferences is None else preferences.themes[0].user_interface.wcol_tool.text
    name = f"{red:.2f} {green:.2f} {blue:.2f}"
    if name not in _icons:
        icon, side = _icons.new(name), 32
        icon.icon_size = (side, side)
        pixels: list[float] = []
        for y in range(side):
            for x in range(side):
                # How far outside of the capsule, the holder round it, its stem and its foot this is.
                a, b = abs(x - 15.5), y + 0.5
                away = min(math.hypot(a, b - min(max(b, 16.0), 25.0)) - 5.0,
                           abs(math.hypot(a, b - 15.0) - 9.0) - 1.2 if b < 15.0 else math.hypot(a - 9.0, b - 15.0) - 1.2,
                           max(a - 1.2, abs(b - 4.5) - 2.5), max(a - 5.5, abs(b - 2.2) - 1.2))
                shown = min(max(0.5 - away, 0.0), 1.0)
                pixels += (red * shown, green * shown, blue * shown, shown)
        icon.icon_pixels_float = pixels
    return int(_icons[name].icon_id)


def placeholder() -> str:
    """What the empty text box says."""
    key = _key_name()
    return f"Ask for something, or hold {key} and say it" if key else "Ask for something, or about something"


def draw(layout: bpy.types.UILayout) -> None:
    """What was understood so far, how the setup goes on, or what went wrong."""
    now.look()
    if now.state != "OFF":
        box = layout.box()
        row = box.row(align=True)
        if now.state == "LISTENING":
            row.progress(factor=now.level, text="Listening")
        else:
            row.label(text="Writing it down…", icon='SORTTIME')
        row.operator(AGENT_BRIDGE_OT_voice_cancel.bl_idname, text="", icon='X')
        if now.words:
            box.label_multiline(text=now.words, translate=False)
    elif now.setup is not None and now.setting_up:
        row = layout.row(align=True)
        row.progress(factor=float(now.setup["progress"]), text=f"{now.setup['message']}: {float(now.setup['progress']):.0%}")
        row.operator(AGENT_BRIDGE_OT_voice_cancel.bl_idname, text="", icon='X')
    elif now.setup is not None and now.setup["state"] == "FAILED":
        layout.label_multiline(text=str(now.setup["error"]), icon='STATUS_WARNING', translate=False)
    if now.problem:
        layout.label_multiline(text=now.problem, icon='STATUS_WARNING', translate=False)


def draw_settings(layout: bpy.types.UILayout, preferences: Any) -> None:
    layout.prop(preferences, "voice_send")
    item = _key()
    if item is not None:
        layout.prop(item, "type", text="Hold to Speak", full_event=True)


def _over_view() -> None:
    """Draw what is heard over the 3D view."""
    if now.state == "OFF":
        return
    import blf
    import gpu
    from gpu_extras.batch import batch_for_shader

    context = bpy.context
    region, preferences = context.region, context.preferences
    if region is None or preferences is None:
        return
    scale = preferences.system.ui_scale
    size, font = 13.0 * scale, 0
    blf.size(font, size)
    letters = max(24, int(min(region.width * 0.7, 640.0 * scale) / (0.52 * size)))
    told = textwrap.wrap(now.words, letters)[-3:] or ["Listening…" if now.state == "LISTENING" else "Writing it down…"]
    key = _key_name()
    how = f"Let go of {key}" if now.held else f"Press {key} again" if key else "Press Enter"
    hint = f"{how} when you are done  ·  Esc: forget it"
    lines = [*told, hint] if now.state == "LISTENING" else told
    width = max(blf.dimensions(font, line)[0] for line in lines) + 4.0 * size
    height = (1.5 * len(lines) + 1.2) * size
    left, low = (region.width - width) / 2.0, 3.0 * size
    shader = gpu.shader.from_builtin('UNIFORM_COLOR')
    gpu.state.blend_set('ALPHA')
    corners = [(left, low), (left + width, low), (left + width, low + height), (left, low + height)]
    shader.uniform_float("color", (0.06, 0.06, 0.07, 0.82))
    batch_for_shader(shader, 'TRIS', {"pos": corners}, indices=[(0, 1, 2), (0, 2, 3)]).draw(shader)
    if now.state == "LISTENING":
        shader.uniform_float("color", (0.9, 0.2, 0.2, 1.0))
        x, y, r = left + 1.4 * size, low + height - 1.75 * size, 0.42 * size
        rim = [(x + r * c, y + r * s) for c, s in _CIRCLE]
        batch_for_shader(shader, 'TRI_FAN', {"pos": rim}).draw(shader)
    gpu.state.blend_set('NONE')
    for k, line in enumerate(lines):
        blf.position(font, left + 2.6 * size, low + height - (1.5 * k + 2.1) * size, 0.0)
        blf.color(font, 1.0, 1.0, 1.0, 0.55 if line is hint else 1.0)
        blf.draw(font, line)


_CIRCLE = ((1.0, 0.0), (0.866, 0.5), (0.5, 0.866), (0.0, 1.0), (-0.5, 0.866), (-0.866, 0.5), (-1.0, 0.0), (-0.866, -0.5),
           (-0.5, -0.866), (0.0, -1.0), (0.5, -0.866), (0.866, -0.5))

classes = (
    AGENT_BRIDGE_OT_chat_speak,
    AGENT_BRIDGE_OT_voice_setup,
    AGENT_BRIDGE_OT_voice_cancel,
)
_drawn: "list[object]" = []
_icons: "bpy.utils.previews.ImagePreviewCollection | None" = None
_keys: "list[tuple[bpy.types.KeyMap, bpy.types.KeyMapItem]]" = []


def register() -> None:
    """After ``classes``."""
    manager = bpy.context.window_manager
    config = None if manager is None else manager.keyconfigs.addon
    if config is not None:  # there is none without a window
        keymap = config.keymaps.new(name="Window", space_type='EMPTY')
        _keys.append((keymap, keymap.keymap_items.new(_IDNAME, _KEY, 'PRESS')))
    if not bpy.app.background:
        _drawn.append(bpy.types.SpaceView3D.draw_handler_add(_over_view, (), 'WINDOW', 'POST_PIXEL'))


def unregister() -> None:
    """Before ``classes``."""
    global _icons
    now.put_away()
    if bpy.app.timers.is_registered(_tick):
        bpy.app.timers.unregister(_tick)
    if _icons is not None:
        bpy.utils.previews.remove(_icons)
        _icons = None
    for handler in _drawn:
        bpy.types.SpaceView3D.draw_handler_remove(handler, 'WINDOW')
    _drawn.clear()
    for keymap, item in _keys:
        keymap.keymap_items.remove(item)
    _keys.clear()
