# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""
BlenderAgent MCP bridge: the socket server that BlenderAgent's MCP server talks to.

Forked from Blender Lab's MCP add-on. It listens on port 9877 (the stock add-on uses 9876) so the
custom build and the stock Blender can both be connected at once, and it can roll a request back
when the request asks for a checkpoint. Its Asset review panel (``labels_panel``) gives explicit
verdicts on assets for BlenderAgent's label store; its Picture to 3D panel (``generate_panel``)
makes models of pictures on this computer, Movement from a Video (``video_panel``) has a character
move like somebody in a video, one (``landscape_panel``) builds landscapes and puts landmarks
(``landmarks_panel``, which also lets buildings fall into ruin) and rock formations
(``formations_panel``) in them, the Create panel (``create_panel``) makes towns, buildings,
furnished rooms, characters and more (``districts_panel`` has a town's parts), Light & Camera
(``light_camera_panel``) lights the scene in a mood and suggests camera angles, with what is wrong
with the view under it (``composition_panel``), Weather (``weather_panel``) makes it rain, snow or
thunder, People (``people_panel``) has people walk, sit down, wave and talk with each other, Break (``break_panel``) breaks things into pieces and has them come down, Play Your Scene
(``play_panel``) lets one walk through it as in a game, Check & Fix
(``check_panel``) lists what is wrong with the models with a button to mend each, Materials
(``materials_panel``) puts worn metal, mossy stone and the like on them with sliders, or makes one
of a photo, the Recipes panel (``recipes_panel``) makes again what an agent made well, Send to
Game Engine (``sync_panel``) keeps a level in Unreal, Godot or Unity the same as the scene, and in
the Show the AI panel (``pointing_panel``) the person draws on the model to say which part they mean. The Chat tab
(``chat_panel``) talks to the person's own Claude Code, which works in this Blender through the
bridge; what is said to it can be spoken (``voice_panel``).
"""

bl_info = {
    "name": "Agent MCP Bridge",
    "author": "Blender Lab, BlenderAgent",
    "version": (1, 0, 0),
    "blender": (5, 3, 0),
    "location": "Preferences > Add-ons > Agent MCP Bridge",
    "description": "Socket bridge for the BlenderAgent MCP server (port 9877)",
    "support": 'OFFICIAL',
    "category": "Development",
}

__all__ = (
    "register",
    "unregister",
)

import bpy  # pylint: disable=import-error
from bpy.props import (
    BoolProperty,
    EnumProperty,
    FloatProperty,
    IntProperty,
    StringProperty,
)  # pylint: disable=import-error

from . import mcp_to_blender_server
from . import (
    animal_panel,
    break_panel,
    composition_panel,
    create_panel,
    districts_panel,
    formations_panel,
    generate_panel,
    landmarks_panel,
    landscape_panel,
    styles_panel,
    sync_panel,
)
from . import chat_panel, check_panel, helper_panel, labels_panel, light_camera_panel, materials_panel, pointing_panel, recipes_panel
from . import people_panel, play_panel, video_panel, voice_panel, weather_panel

_PORT_MIN = 1024
_PORT_MAX = 65535

# Default seconds to wait after registration before auto-starting the server.
# Avoids adding work to Blender's startup sequence.
_AUTOSTART_DELAY = 1.0

# Store the CLI handle, only for correct register/unregister.
_cli_commands: list[object] = []

# This error is shown in the UI & command line when online access isn't enabled.
#
# NOTE(@ideasman42): we could consider `localhost` to be acceptable, this is a grey area
# regarding what counts as "online" or not.
_state_offline_error_message = "Online access must be enabled in the system preferences"


class _State:
    """
    Module-level runtime state that is not persisted across sessions.
    """

    # Communicate to the user if there is a problem.
    # Displayed in the preferences UI when non-empty.
    autostart_error: str = ""

    @classmethod
    def startup_info_set(cls, error: str) -> None:
        """
        Store a startup error message to display in the preferences UI.
        """
        cls.autostart_error = error

    @classmethod
    def startup_info_set_from_exception(cls, ex: Exception) -> None:
        """
        Store a startup exception message to display in the preferences UI
        and print the full traceback to stderr for debugging.
        """
        # NOTE: this is correct but reads like an unhandled exception.
        # import traceback
        # traceback.print_exception(ex)
        cls.autostart_error = str(ex)

    @classmethod
    def startup_info_clear(cls) -> None:
        """
        Clear any startup error so it no longer appears in the preferences UI.
        """
        cls.autostart_error = ""

    @classmethod
    def startup_online_ok_or_error(cls) -> bool:
        """
        Return True when online access is permitted, otherwise store an error and return False.
        """
        if bpy.app.online_access:
            return True
        cls.startup_info_set(_state_offline_error_message)
        if bpy.app.background:
            print("Error: {:s}".format(_state_offline_error_message))
            print("  Use --online-mode to enable online access from the command line")
        return False


class _BlenderMCPPreferences(bpy.types.AddonPreferences):  # type: ignore[misc]
    bl_idname = __package__

    host: StringProperty(  # type: ignore[valid-type]
        name="Host",
        default=mcp_to_blender_server.DEFAULT_HOST,
    )
    port: IntProperty(  # type: ignore[valid-type]
        name="Port",
        default=mcp_to_blender_server.DEFAULT_PORT,
        min=_PORT_MIN,
        max=_PORT_MAX,
    )
    use_autostart: BoolProperty(  # type: ignore[valid-type]
        name="Auto Start",
        description=(
            "Automatically start the MCP bridge server when Blender starts.\n"
            "Without this, you must manually start from the preferences UI.\n"
            "(ignored in background mode)"
        ),
        default=True,
    )
    autostart_delay: FloatProperty(  # type: ignore[valid-type]
        name="Auto Start Delay",
        description=(
            "Seconds to wait after Blender starts before auto-starting the server.\n"
            "Avoids adding overhead to Blender's startup sequence"
        ),
        default=_AUTOSTART_DELAY,
        min=0.0,
        max=30.0,
        step=10,
        precision=1,
        subtype="TIME_ABSOLUTE",
    )

    def _update_use_log(self, _context: bpy.types.Context) -> None:
        mcp_to_blender_server.use_log = self.use_log

    use_log: BoolProperty(  # type: ignore[valid-type]
        name="Log",
        description="Print every tool request and response status to the terminal",
        default=False,
        update=_update_use_log,
    )

    def _update_timer_interval_active(self, _context: bpy.types.Context) -> None:
        # Cached on the server module because the timer callback may fire
        # many times a second, avoid slower preferences lookups.
        mcp_to_blender_server.timer_internal_vars_calc(active=self.timer_interval_active)

    timer_interval_active: FloatProperty(  # type: ignore[valid-type]
        name="Timer Interval",
        description="Seconds between queue polling ticks in interactive mode",
        default=0.02,
        min=0.01,
        max=5.0,
        step=1,
        precision=2,
        subtype='TIME_ABSOLUTE',
        update=_update_timer_interval_active,
    )

    def _update_timer_interval_idle(self, _context: bpy.types.Context) -> None:
        # Cached on the server module because the timer callback may fire
        # many times a second, avoid slower preferences lookups.
        mcp_to_blender_server.timer_internal_vars_calc(idle=self.timer_interval_idle)

    timer_interval_idle: FloatProperty(  # type: ignore[valid-type]
        name="Timer Interval Idle",
        description="Seconds between queue polling ticks while idle (no pending work)",
        default=0.05,
        min=0.01,
        max=10.0,
        step=10,
        precision=2,
        subtype='TIME_ABSOLUTE',
        update=_update_timer_interval_idle,
    )

    def _update_timer_interval_idle_delay(self, _context: bpy.types.Context) -> None:
        # Cached on the server module because the timer callback may fire
        # many times a second, avoid slower preferences lookups.
        mcp_to_blender_server.timer_internal_vars_calc(idle_delay=self.timer_interval_idle_delay)

    timer_interval_idle_delay: FloatProperty(  # type: ignore[valid-type]
        name="Idle Delay",
        description="Seconds of inactivity before switching to the idle polling interval",
        default=5.0,
        min=1.0,
        max=60.0,
        step=100,
        precision=1,
        subtype='TIME_ABSOLUTE',
        update=_update_timer_interval_idle_delay,
    )

    export_dir: StringProperty(  # type: ignore[valid-type]
        name="Export Folder",
        description=(
            "Where the Asset review panel's Approve & Export to UE5 writes each asset,\n"
            "in a folder named after the asset"
        ),
        subtype="DIR_PATH",
    )

    chat_model: EnumProperty(  # type: ignore[valid-type]
        name="Model",
        description="Which Claude model answers in the Chat tab",
        items=chat_panel.MODELS,
    )
    chat_ask: BoolProperty(  # type: ignore[valid-type]
        name="Ask Before It Runs Code",
        description=(
            "Ask before the assistant in the Chat tab runs code it wrote itself, writes a picture where it chose to,\n"
            "or spends money. Its other tools only make and change things in the file, which can be undone"
        ),
        default=True,
    )
    voice_send: BoolProperty(  # type: ignore[valid-type]
        name="Send What Was Spoken",
        description="Send it as soon as you are done speaking. Off: it is put in the text box, to be read first",
        default=True,
    )
    chat_program: StringProperty(  # type: ignore[valid-type]
        name="Claude Code",
        description="The claude program the Chat tab runs. Leave empty to look for it in the usual places",
        subtype="FILE_PATH",
    )
    chat_server: StringProperty(  # type: ignore[valid-type]
        name="Tools",
        description="The blender-agent-mcp program the Chat tab uses. Leave empty for the one installed beside this Blender",
        subtype="FILE_PATH",
    )

    def draw(self, context: bpy.types.Context) -> None:
        del context
        layout = self.layout
        layout.prop(self, "host")
        layout.prop(self, "port")
        layout.prop(self, "use_autostart")
        layout.prop(self, "autostart_delay")
        layout.prop(self, "timer_interval_active")
        layout.prop(self, "timer_interval_idle")
        layout.prop(self, "timer_interval_idle_delay")
        layout.prop(self, "use_log")
        layout.prop(self, "export_dir")
        column = layout.column(heading="Chat")
        chat_panel.draw_settings(column, self)

        if mcp_to_blender_server.is_running():
            layout.operator("agent_bridge.server_stop", icon="CANCEL")
            layout.label(text="Server is running", icon="CHECKMARK")
        else:
            layout.operator("agent_bridge.server_start", icon="PLAY")
            layout.label(text="Server is stopped", icon="X")

        if _State.autostart_error:
            layout.label(text=_State.autostart_error, icon="ERROR")


class _AGENT_BRIDGE_OT_server_start(bpy.types.Operator):  # type: ignore[misc]
    bl_idname = "agent_bridge.server_start"
    bl_label = "Start Agent MCP Bridge"
    bl_description = "Start the MCP socket bridge server that the MCP server can connect to"

    def execute(self, context: bpy.types.Context) -> set[str]:
        from . import execute_interactive

        # Timers do not fire in background mode. Use the CLI command instead:
        # `blender-agent --background file.blend --command agent_bridge`.
        if bpy.app.background:
            self.report({"ERROR"}, "Use `--command agent_bridge` to start the MCP bridge server in background mode")
            return {"CANCELLED"}
        if not _State.startup_online_ok_or_error():
            self.report({"ERROR"}, _state_offline_error_message)
            return {"CANCELLED"}
        # Clear any stale auto-start error so it does not persist in the UI.
        _State.startup_info_clear()
        prefs = context.preferences.addons[__package__].preferences
        mcp_to_blender_server.timer_internal_vars_calc(
            active=prefs.timer_interval_active,
            idle=prefs.timer_interval_idle,
            idle_delay=prefs.timer_interval_idle_delay,
        )
        mcp_to_blender_server.use_log = prefs.use_log
        try:
            mcp_to_blender_server.start(prefs.host, prefs.port)
        except Exception as ex:  # pylint: disable=broad-exception-caught
            _State.startup_info_set_from_exception(ex)
            self.report({"ERROR"}, str(ex))
            return {"CANCELLED"}
        bpy.app.timers.register(
            execute_interactive.run,
            first_interval=mcp_to_blender_server.TIMER_INTERVAL_ACTIVE,
            persistent=True)
        self.report({"INFO"}, "MCP server started on {:s}:{:d}".format(prefs.host, prefs.port))
        return {"FINISHED"}


class _AGENT_BRIDGE_OT_server_stop(bpy.types.Operator):  # type: ignore[misc]
    bl_idname = "agent_bridge.server_stop"
    bl_label = "Stop Agent MCP Bridge"
    bl_description = "Stop the MCP Bridge Server"

    def execute(self, context: bpy.types.Context) -> set[str]:
        del context
        from . import execute_interactive

        # Clear any stale auto-start error so it does not persist in the UI.
        _State.startup_info_clear()
        mcp_to_blender_server.stop()
        if bpy.app.timers.is_registered(execute_interactive.run):
            bpy.app.timers.unregister(execute_interactive.run)
        self.report({"INFO"}, "MCP bridge server stopped")
        return {"FINISHED"}


def _autostart_timer() -> None:
    """
    Deferred timer callback that starts the server when ``use_autostart``
    is enabled. Runs after a delay to avoid slowing down Blender's startup.
    """
    from . import execute_interactive

    if not _State.startup_online_ok_or_error():
        return
    prefs = bpy.context.preferences.addons[__package__].preferences
    mcp_to_blender_server.timer_internal_vars_calc(
        active=prefs.timer_interval_active,
        idle=prefs.timer_interval_idle,
        idle_delay=prefs.timer_interval_idle_delay,
    )
    mcp_to_blender_server.use_log = prefs.use_log

    # This isn't expected:
    # - Maybe the operator is explicitly called as part of an automated action.
    # - The user might have set a very long delay for initial startup and
    #   manually enabled before the timer fires.
    # Whatever the case, running multiple servers would cause confusing errors, so don't do it.
    if mcp_to_blender_server.is_running():
        return

    try:
        mcp_to_blender_server.start(prefs.host, prefs.port)
    except Exception as ex:  # pylint: disable=broad-exception-caught
        _State.startup_info_set_from_exception(ex)
        return

    bpy.app.timers.register(
        execute_interactive.run,
        first_interval=mcp_to_blender_server.TIMER_INTERVAL_ACTIVE,
        persistent=True)


def _cli_execute_handler(argv: list[str]) -> int:
    """
    Callback for the CLI: ``blender-agent -c agent_bridge``.
    """
    if not _State.startup_online_ok_or_error():
        return 1
    from .cli import cli_execute
    return cli_execute(argv)


_classes = (
    _BlenderMCPPreferences,
    _AGENT_BRIDGE_OT_server_start,
    _AGENT_BRIDGE_OT_server_stop,
    *helper_panel.classes,
    *chat_panel.classes,
    *voice_panel.classes,
    *labels_panel.classes,
    *create_panel.classes,
    *styles_panel.classes,
    *districts_panel.classes,
    *animal_panel.classes,
    *light_camera_panel.classes,
    *weather_panel.classes,
    *composition_panel.classes,
    *people_panel.classes,
    *break_panel.classes,
    *play_panel.classes,
    *check_panel.classes,
    *materials_panel.classes,
    *pointing_panel.classes,
    *recipes_panel.classes,
    *generate_panel.classes,
    *video_panel.classes,
    *landscape_panel.classes,
    *landmarks_panel.classes,
    *formations_panel.classes,
    *sync_panel.classes,
)


def register() -> None:
    for cls in _classes:
        bpy.utils.register_class(cls)
    chat_panel.register()
    voice_panel.register()
    create_panel.register()
    animal_panel.register()
    light_camera_panel.register()
    weather_panel.register()
    people_panel.register()
    break_panel.register()
    play_panel.register()
    check_panel.register()
    materials_panel.register()
    pointing_panel.register()
    recipes_panel.register()
    generate_panel.register()
    video_panel.register()
    landscape_panel.register()
    landmarks_panel.register()
    formations_panel.register()
    sync_panel.register()
    _cli_commands.append(bpy.utils.register_cli_command("agent_bridge", _cli_execute_handler))

    # Defer auto-start so the server does not slow down Blender's startup.
    if not bpy.app.background:
        if not _State.startup_online_ok_or_error():
            return

        prefs = bpy.context.preferences.addons[__package__].preferences
        if prefs.use_autostart:
            bpy.app.timers.register(
                _autostart_timer,
                first_interval=prefs.autostart_delay,
                persistent=True,
            )


def unregister() -> None:
    from . import execute_interactive

    for cmd in _cli_commands:
        bpy.utils.unregister_cli_command(cmd)
    _cli_commands.clear()

    if bpy.app.timers.is_registered(_autostart_timer):
        bpy.app.timers.unregister(_autostart_timer)

    mcp_to_blender_server.stop()
    if bpy.app.timers.is_registered(execute_interactive.run):
        bpy.app.timers.unregister(execute_interactive.run)
    sync_panel.unregister()
    formations_panel.unregister()
    landmarks_panel.unregister()
    landscape_panel.unregister()
    video_panel.unregister()
    generate_panel.unregister()
    recipes_panel.unregister()
    pointing_panel.unregister()
    materials_panel.unregister()
    check_panel.unregister()
    play_panel.unregister()
    break_panel.unregister()
    people_panel.unregister()
    weather_panel.unregister()
    composition_panel.unregister()
    light_camera_panel.unregister()
    animal_panel.unregister()
    create_panel.unregister()
    voice_panel.unregister()
    chat_panel.unregister()
    for cls in reversed(_classes):
        bpy.utils.unregister_class(cls)
