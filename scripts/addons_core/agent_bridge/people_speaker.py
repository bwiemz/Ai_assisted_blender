# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""
The voices of the People panel (``people_panel``): setting the speaker up, trying a voice, and recording one's own.

The speaker is a program of its own on this computer (``agent_speaker``), downloaded once. Without it people move their
lips, but nothing is heard.
"""

# No ``from __future__ import annotations``: Blender reads the operators' property annotations
# as the property objects themselves.

__all__ = ("classes", "draw", "draw_recording", "now", "record_button", "register", "unregister")

import sys
import time
from collections.abc import Callable
from typing import Any, cast

import bpy
from bpy.props import BoolProperty

from . import helper_panel, panel_text, voice_panel

_ENDED = ("DONE", "FAILED", "CANCELLED")
#: Seconds the panel goes on what it last read from the disk.
_FRESH = 3.0
_BUSY = ("OPENING", "RECORDING", "ENDING")


class Speaker:
    """What goes on with the speaker, in Blender's main thread."""

    def __init__(self) -> None:
        self.setup: dict[str, Any] | None = None  # the setup it follows
        self.missing: str | None = None  # what is not set up
        self.possible: bool = True  # to set it up on this system
        self.recording: dict[str, Any] = {"state": "OFF"}
        self.ready: Callable[[], None] = lambda: None  # it has just been set up
        self._read: float = float("-inf")
        self._playing: Any = None

    def look(self) -> None:
        """Read what is set up, unless it was read just now."""
        if time.monotonic() - self._read < _FRESH:
            return
        from agent_speaker.setup import SPEAKER

        self.missing = SPEAKER.check()
        self.possible = SPEAKER.unsupported() is None
        if self.missing is not None:
            running = SPEAKER.state()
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
        from agent_speaker.setup import SPEAKER

        self.setup = SPEAKER.start(agreed=True)
        self._read = float("-inf")
        _follow()

    def cancel_setup(self) -> None:
        from agent_generator import jobs
        from agent_speaker.setup import SPEAKER

        self.setup = jobs.cancel(SPEAKER.folder())

    def take(self) -> "float | None":
        """See how the setup goes on; the seconds to the next look, or None when there is nothing to wait for."""
        if not self.setting_up:
            return None
        from agent_speaker.setup import SPEAKER

        self.setup = SPEAKER.state()
        self._read = float("-inf")
        panel_text.redraw()
        if self.setting_up:
            return 1.0
        if self.setup is not None and self.setup["state"] == "DONE":
            self.setup = None
            self.ready()
        return None

    def play(self, file: str) -> None:
        """Play a sound file; the one before it ends. :raises RuntimeError: When this computer plays no sound."""
        import aud

        try:
            if self._playing is not None:
                self._playing.stop()
            self._playing = aud.Device().play(aud.Sound(file))
        except aud.error as error:
            raise RuntimeError(f"It cannot be played: {error}") from error

    def put_away(self) -> None:
        program = sys.modules.get("agent.speech._program")
        if program is not None:
            program.end()
        self.recording = {"state": "OFF"}
        self._playing = None


now = Speaker()


def _tick() -> "float | None":
    return now.take()


def _follow() -> None:
    if not bpy.app.timers.is_registered(_tick):
        bpy.app.timers.register(_tick, first_interval=0.2, persistent=True)


class AGENT_BRIDGE_OT_people_setup(bpy.types.Operator):  # type: ignore[misc]
    """Download the voices to this computer, once"""

    bl_idname = "agent_bridge.people_setup"
    bl_label = "Set Up the Voices"
    bl_options = {'INTERNAL'}  # noqa: RUF012 (Blender reads a plain set of option names)

    agree: BoolProperty(name="I agree to its licences", default=False,  # type: ignore[valid-type]
                        options={'SKIP_SAVE'})

    def invoke(self, context: bpy.types.Context, event: bpy.types.Event) -> "set[Any]":
        del event
        return cast("set[Any]", context.window_manager.invoke_props_dialog(self, width=480, title=self.bl_label,
                                                                           confirm_text="Download"))

    def draw(self, context: bpy.types.Context) -> None:
        del context
        from agent_speaker.setup import SPEAKER

        helper_panel.agreement(self.layout, SPEAKER, "Everything is said and recorded on this computer: nothing leaves it.")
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


class AGENT_BRIDGE_OT_people_setup_cancel(bpy.types.Operator):  # type: ignore[misc]
    """Stop it. It goes on where it was when it is started again"""

    bl_idname = "agent_bridge.people_setup_cancel"
    bl_label = "Cancel"
    bl_options = {'INTERNAL'}  # noqa: RUF012 (Blender reads a plain set of option names)

    def execute(self, context: bpy.types.Context) -> "set[Any]":
        del context
        if now.setting_up:
            now.cancel_setup()
        return {'FINISHED'}


class AGENT_BRIDGE_OT_people_record(bpy.types.Operator):  # type: ignore[misc]
    """Say it yourself. Press again when you are done, or Esc to forget it"""

    bl_idname = "agent_bridge.people_record"
    bl_label = "Record Your Voice"
    bl_options = {'UNDO'}  # noqa: RUF012 (Blender reads a plain set of option names)

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        from .people_panel import person

        if person(context) is None:
            cls.poll_message_set("Select a person first")
            return False
        return True

    @classmethod
    def description(cls, context: bpy.types.Context, properties: Any) -> str:
        del context, properties
        return ("Say it yourself. Press again when you are done, or Esc to forget it.\n"
                "Type the words first, if you can: then the lips fit them best")

    def invoke(self, context: bpy.types.Context, event: bpy.types.Event) -> "set[Any]":
        del event
        from agent import speech

        from .people_panel import person

        if now.recording["state"] in _BUSY:
            now.recording = speech.stop()
            return {'CANCELLED'}  # the one that began it goes on
        now.look()
        if now.setting_up:
            self.report({'INFO'}, "The voices are still being set up")
            return {'CANCELLED'}
        if now.missing is not None and now.possible:
            return cast("set[Any]", bpy.ops.agent_bridge.people_setup('INVOKE_DEFAULT'))
        try:
            now.recording = speech.record()
        except (OSError, RuntimeError) as error:
            self.report({'WARNING'}, str(error))
            return {'CANCELLED'}
        rig = person(context)
        assert rig is not None  # poll
        self._who = rig.name
        self._timer = context.window_manager.event_timer_add(0.05, window=context.window)
        context.window_manager.modal_handler_add(self)
        context.workspace.status_text_set("Speak now. Enter: done, Esc: forget it")
        return {'RUNNING_MODAL'}

    def modal(self, context: bpy.types.Context, event: bpy.types.Event) -> "set[Any]":
        from agent import speech

        if event.value == 'PRESS' and event.type == 'ESC':
            speech.cancel()
            return self._end(context, {'CANCELLED'})
        if event.value == 'PRESS' and event.type in {'RET', 'NUMPAD_ENTER'}:
            now.recording = speech.stop()
            return {'RUNNING_MODAL'}
        if event.type != 'TIMER':
            return {'PASS_THROUGH'}
        now.recording = speech.recording()
        panel_text.redraw()
        state = now.recording["state"]
        if state in _BUSY:
            return {'PASS_THROUGH'}
        if state != "DONE":
            if now.recording["problem"]:
                self.report({'WARNING'}, str(now.recording["problem"]))
            return self._end(context, {'CANCELLED'})
        from .people_panel import say

        file = str(now.recording["file"])
        _ = self._end(context, {'FINISHED'})
        return {'FINISHED'} if say(self, context, bpy.data.objects.get(self._who), sound=file) else {'CANCELLED'}

    def cancel(self, context: bpy.types.Context) -> None:
        from agent import speech

        speech.cancel()
        _ = self._end(context, {'CANCELLED'})

    def _end(self, context: bpy.types.Context, result: "set[Any]") -> "set[Any]":
        now.recording = {"state": "OFF"}
        context.window_manager.event_timer_remove(self._timer)
        context.workspace.status_text_set(None)
        panel_text.redraw()
        return result


class AGENT_BRIDGE_OT_people_hear(bpy.types.Operator):  # type: ignore[misc]
    """Hear the voice"""

    bl_idname = "agent_bridge.people_hear"
    bl_label = "Hear the Voice"
    bl_options = {'INTERNAL'}  # noqa: RUF012 (Blender reads a plain set of option names)

    @classmethod
    def poll(cls, _context: bpy.types.Context) -> bool:
        now.look()
        if now.missing is not None:
            cls.poll_message_set("Set the voices up first")
            return False
        return True

    def execute(self, context: bpy.types.Context) -> "set[Any]":
        from agent import people, speech

        from .people_panel import person

        rig = person(context)
        if rig is None:
            return {'CANCELLED'}
        try:
            name = people.voice(rig)["voice"] or people.voice(rig, "AUTO")["voice"]
            now.play(speech.sample(name)["file"])
        except (OSError, RuntimeError, ValueError) as error:
            self.report({'WARNING'}, str(error))
            return {'CANCELLED'}
        return {'FINISHED'}


# What the People panel shows of it.

def record_button(row: bpy.types.UILayout) -> None:
    """The button to record one's own voice."""
    row.operator(AGENT_BRIDGE_OT_people_record.bl_idname, text="", icon_value=voice_panel.microphone(),
                 depress=now.recording["state"] in _BUSY)


def draw_recording(layout: bpy.types.UILayout) -> bool:
    """How the recording goes on; whether there is one."""
    state = now.recording["state"]
    if state not in _BUSY:
        return False
    row = layout.row(align=True)
    if state == "RECORDING":
        row.progress(factor=float(now.recording["level"]), text=f"Speak now: {float(now.recording['seconds']):.0f} s")
    else:
        row.label(text="Opening the microphone…" if state == "OPENING" else "Listening to it…", icon='SORTTIME')
    record_button(row)
    return True


def draw(layout: bpy.types.UILayout, width: int) -> None:
    """What there is to say about the set-up: nothing, once it is there."""
    now.look()
    if now.missing is None:
        return
    if now.setup is not None and now.setting_up:
        row = layout.row(align=True)
        row.progress(factor=float(now.setup["progress"]), text=f"{now.setup['message']}: {float(now.setup['progress']):.0%}")
        row.operator(AGENT_BRIDGE_OT_people_setup_cancel.bl_idname, text="", icon='X')
        return
    if now.setup is not None and now.setup["state"] == "FAILED":
        panel_text.lines(layout, str(now.setup["error"]), 'STATUS_WARNING', width)
    if now.possible:
        layout.operator(AGENT_BRIDGE_OT_people_setup.bl_idname, icon='IMPORT')
        panel_text.lines(layout, "Until then their lips move, but nothing is heard", 'INFO', width)
    else:
        panel_text.lines(layout, "There are no voices for this system: their lips move, but nothing is heard", 'INFO', width)


classes = (
    AGENT_BRIDGE_OT_people_setup,
    AGENT_BRIDGE_OT_people_setup_cancel,
    AGENT_BRIDGE_OT_people_record,
    AGENT_BRIDGE_OT_people_hear,
)


def register() -> None:
    """After ``classes``."""


def unregister() -> None:
    """Before ``classes``."""
    if bpy.app.timers.is_registered(_tick):
        bpy.app.timers.unregister(_tick)
    now.put_away()
