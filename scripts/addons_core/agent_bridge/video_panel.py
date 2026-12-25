# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""
The Movement from a Video panel (3D view sidebar, "Agent" tab): pick a video of somebody moving,
follow the movement, look at the picture of what was followed, and put it on a character
(``agent.video_motion``).

Following is done by a program of its own, so Blender stays free, and may be closed: Earlier
Videos lists what was followed. While it goes on, a timer reads its state once a second. Putting it
on a character takes a moment, so its settings can be tried out: each time takes the place of the last.
Before the first use the panel offers the setup: what it downloads, how much, and the licence, to agree to.
"""

# No ``from __future__ import annotations``: Blender reads the operators' property annotations
# as the property objects themselves.

__all__ = (
    "classes",
    "register",
    "unregister",
)

import time
import webbrowser
from pathlib import Path
from typing import Any

import bpy
import bpy.utils.previews
from bpy.props import BoolProperty, EnumProperty, FloatProperty, PointerProperty, StringProperty

from .panel_text import characters, lines, time_left

_ENDED = ("DONE", "FAILED", "CANCELLED")
#: Seconds the panel goes on what it last read from the disk, when no timer renews it.
_FRESH = 3.0
_pictures: "bpy.utils.previews.ImagePreviewCollection | None" = None


class _State:
    """What the panel shows, read from the disk at most every ``_FRESH`` seconds."""

    take: "dict[str, Any] | None" = None  # the video it follows, or shows
    setup: "dict[str, Any] | None" = None  # the setup it follows
    missing: "str | None" = None  # what is not set up
    possible: bool = True  # to set it up on this system
    said: "tuple[str, list[str]]" = ("", [])  # a take, and what was said when it was put on a character
    read: float = float("-inf")


def _look(take: str) -> None:
    """Read what is set up and how the scene's ``take`` is, unless it was read just now."""
    known = _State.take["job"] if _State.take is not None else ""
    if time.monotonic() - _State.read < _FRESH and known == take:
        return
    from agent_tracker import setup

    _State.missing = setup.check()
    _State.possible = setup.unsupported() is None
    running = setup.state()
    if running is not None and running["state"] not in _ENDED:
        _State.setup = running
        _follow()
    _State.take = _read(take)
    if _State.take is not None and _State.take["state"] not in _ENDED:
        _follow()
    _State.read = time.monotonic()


def _read(take: str) -> "dict[str, Any] | None":
    from agent import video_motion

    if not take:
        return None
    try:
        return dict(video_motion.status(take))
    except ValueError:  # made on another computer, or its folder was deleted
        return {"job": take, "name": "", "state": "GONE"}


def _follow() -> None:
    if not bpy.app.timers.is_registered(_tick):
        bpy.app.timers.register(_tick, first_interval=0.5, persistent=True)


def _tick() -> "float | None":
    """Renew what the panel shows; the seconds to the next time, or None when nothing goes on."""
    from agent_tracker import setup

    going = False
    if _State.setup is not None and _State.setup["state"] not in _ENDED:
        _State.setup = setup.state()
        _State.read = float("-inf")
        going = _State.setup is not None and _State.setup["state"] not in _ENDED
    if _State.take is not None and _State.take["state"] not in (*_ENDED, "GONE"):
        _State.take = _read(_State.take["job"])
        going = going or (_State.take is not None and _State.take["state"] not in (*_ENDED, "GONE"))
    for window in bpy.context.window_manager.windows:
        for area in window.screen.areas:
            if area.type == 'VIEW_3D':
                area.tag_redraw()
    return 1.0 if going else None


def _is_character(self: object, obj: bpy.types.Object) -> bool:
    del self
    return obj.type == 'ARMATURE' or (obj.type == 'MESH' and obj.find_armature() is not None)


class AGENT_BRIDGE_PG_video(bpy.types.PropertyGroup):  # type: ignore[misc]
    """What the panel asks for, kept in the scene"""

    video: StringProperty(name="Video", subtype='FILE_PATH',  # type: ignore[valid-type]
                          description="A video of somebody moving: the whole body in the picture, the camera held still")
    part: BoolProperty(name="Only a Part of It", default=False,  # type: ignore[valid-type]
                       description="Follow the movement between two moments of the video")
    start: FloatProperty(name="Start", default=0.0, min=0.0, unit='TIME_ABSOLUTE',  # type: ignore[valid-type]
                         description="Seconds into the video")
    end: FloatProperty(name="End", default=10.0, min=0.0, unit='TIME_ABSOLUTE',  # type: ignore[valid-type]
                       description="Seconds into the video")
    who: EnumProperty(name="Follow", default="MAIN", items=(  # type: ignore[valid-type]
        ("MAIN", "The Main Person", "The one who fills the picture most"),
        ("LEFT", "The One on the Left", "Of several, the one furthest left where it starts"),
        ("MIDDLE", "The One in the Middle", "Of several, the one nearest the middle where it starts"),
        ("RIGHT", "The One on the Right", "Of several, the one furthest right where it starts")))
    quality: EnumProperty(name="Quality", default="BEST", items=(  # type: ignore[valid-type]
        ("BEST", "Best", "Follows more surely: takes about twice as long as the video plays"),
        ("FAST", "Quick", "About twice as quick")))
    take: StringProperty(options={'HIDDEN'})  # type: ignore[valid-type]
    character: PointerProperty(name="Character", type=bpy.types.Object, poll=_is_character,  # type: ignore[valid-type]
                               description="Who is to move like that: a rig, or the character's mesh. Any humanlike rig "
                                           "will do, whatever its bones are called")
    smoothing: FloatProperty(name="Smoothing", default=0.5, min=0.0, max=1.0, subtype='FACTOR',  # type: ignore[valid-type]
                             description="0: as it was followed, trembling a little. 1: soft, and quick moves lose their snap")
    path: EnumProperty(name="Way", default="SCALED", items=(  # type: ignore[valid-type]
        ("SCALED", "As Filmed", "The character goes where the person went, as far as its legs are long"),
        ("IN_PLACE", "On the Spot", "It only moves up and down: for games, and movements that repeat"),
        ("NONE", "None", "The hips stay where they are")))
    lock_feet: BoolProperty(name="Hold Standing Feet", default=True,  # type: ignore[valid-type]
                            description="Feet that stand do not slide over the floor or sink into it")
    moving_camera: BoolProperty(name="The Camera Moved", default=False,  # type: ignore[valid-type]
                                description="It was carried along or turned: the way is worked out from the steps alone")
    lens: FloatProperty(name="Lens", default=28.0, min=8.0, max=400.0,  # type: ignore[valid-type]
                        description="As on a full-frame camera, in mm: a phone has 24 to 28. It changes how far the way "
                                    "goes towards the camera and away from it")
    speed: FloatProperty(name="Speed", default=1.0, min=0.05, max=20.0, soft_min=0.25, soft_max=8.0,  # type: ignore[valid-type]
                         description="How much faster than in the video: 4 for one in slow motion at a quarter of the speed")
    simplify: BoolProperty(name="Fewer Keys", default=False,  # type: ignore[valid-type]
                           description="Keep only the keys the movement needs, which are easier to change by hand")


class AGENT_BRIDGE_OT_video_follow(bpy.types.Operator):  # type: ignore[misc]
    """Follow the person in the video, on this computer. Blender stays free meanwhile"""

    bl_idname = "agent_bridge.video_follow"
    bl_label = "Follow the Movement"

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        if _State.take is not None and _State.take["state"] in ("QUEUED", "RUNNING"):
            cls.poll_message_set("A video is being followed")
            return False
        if not context.scene.agent_video.video:
            cls.poll_message_set("Pick a video first")
            return False
        return True

    def execute(self, context: bpy.types.Context) -> set[str]:
        from agent import video_motion

        given = context.scene.agent_video
        try:
            found = video_motion.start(given.video, start=given.start if given.part else None,
                                       end=given.end if given.part else None, who=given.who, quality=given.quality)
        except (OSError, RuntimeError, ValueError) as error:
            self.report({'ERROR'}, str(error))
            return {'CANCELLED'}
        given.take = found["job"]
        _State.take = _read(given.take)
        _follow()
        return {'FINISHED'}


class AGENT_BRIDGE_OT_video_cancel(bpy.types.Operator):  # type: ignore[misc]
    """Stop it. A setup goes on where it was when it is started again"""

    bl_idname = "agent_bridge.video_cancel"
    bl_label = "Cancel"

    setup: BoolProperty(options={'SKIP_SAVE'})  # type: ignore[valid-type]

    def execute(self, context: bpy.types.Context) -> set[str]:
        del context
        if self.setup:
            from agent_generator import jobs
            from agent_tracker import places

            _State.setup = jobs.cancel(places.home() / "setup")
        elif _State.take is not None and _State.take["state"] != "GONE":
            from agent import video_motion

            _State.take = dict(video_motion.cancel(_State.take["job"]))
        return {'FINISHED'}


def _made_before(take: str, target: "bpy.types.Object | None") -> "list[bpy.types.ID]":
    """What this take was put into last time and nothing has been changed to since: the character's action, or the figure."""
    if target is not None:
        playing = target.animation_data.action if target.animation_data is not None else None
        return [playing] if playing is not None and playing.get("agent_video") == take else []
    return [obj for obj in bpy.context.scene.objects if obj.type == 'ARMATURE' and obj.get("agent_video") == take]


class AGENT_BRIDGE_OT_video_apply(bpy.types.Operator):  # type: ignore[misc]
    """Put the movement on the character, in place of what this video gave it before"""

    bl_idname = "agent_bridge.video_apply"
    bl_label = "Put on the Character"
    bl_options = {'REGISTER', 'UNDO'}  # noqa: RUF012 (Blender reads a plain set of option names)

    figure: BoolProperty(options={'SKIP_SAVE', 'HIDDEN'})  # type: ignore[valid-type]

    @classmethod
    def description(cls, context: bpy.types.Context, properties: Any) -> str:
        del context
        return "Make a stick figure as tall as the person, to look at the movement alone" if properties.figure else ""

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        if context.mode not in {'OBJECT', 'POSE'}:
            cls.poll_message_set("Leave the edit mode first")
            return False
        return bool(context.scene.agent_video.take)

    def execute(self, context: bpy.types.Context) -> set[str]:
        from agent import video_motion

        given = context.scene.agent_video
        target = None if self.figure else given.character
        if target is None and not self.figure:
            self.report({'ERROR'}, "Pick a character first")
            return {'CANCELLED'}
        rig = target.find_armature() if target is not None and target.type != 'ARMATURE' else target
        before = _made_before(given.take, rig)
        try:
            found = video_motion.load(
                given.take, rig, smoothing=given.smoothing, path=given.path, lock_feet=given.lock_feet,
                moving_camera=given.moving_camera, lens=given.lens, speed=given.speed, simplify=given.simplify,
                first_frame=context.scene.frame_start)
        except (OSError, RuntimeError, ValueError) as error:
            self.report({'ERROR'}, str(error))
            return {'CANCELLED'}
        for old in before:
            if isinstance(old, bpy.types.Object):
                playing = old.animation_data.action if old.animation_data is not None else None
                bpy.data.armatures.remove(old.data)  # and the object with it
                old = playing
            if old is not None and old.users == 0:
                name = old.name
                bpy.data.actions.remove(old)
                bpy.data.actions[found["action"]].name = name
        _State.said = (given.take, list(found["warnings"]))
        self.report({'INFO'}, f"{found['armature']} moves in frames {found['frames'][0]} to {found['frames'][1]}")
        return {'FINISHED'}


class AGENT_BRIDGE_OT_video_look(bpy.types.Operator):  # type: ignore[misc]
    """Open the picture of what was followed, large"""

    bl_idname = "agent_bridge.video_look"
    bl_label = "Look at It"

    def execute(self, context: bpy.types.Context) -> set[str]:
        take = _read(context.scene.agent_video.take)
        if take is None or not take.get("sheet") or not Path(take["sheet"]).is_file():
            self.report({'ERROR'}, "There is no picture of it")
            return {'CANCELLED'}
        return bpy.ops.wm.path_open(filepath=take["sheet"])


class AGENT_BRIDGE_OT_video_pick(bpy.types.Operator):  # type: ignore[misc]
    """Use the movement in this video"""

    bl_idname = "agent_bridge.video_pick"
    bl_label = "Use This Video"

    take: StringProperty(options={'SKIP_SAVE'})  # type: ignore[valid-type]

    def execute(self, context: bpy.types.Context) -> set[str]:
        context.scene.agent_video.take = self.take
        _State.read = float("-inf")
        return {'FINISHED'}


class AGENT_BRIDGE_OT_video_licence(bpy.types.Operator):  # type: ignore[misc]
    """Read this licence in the web browser"""

    bl_idname = "agent_bridge.video_licence"
    bl_label = "Read"

    url: StringProperty(options={'SKIP_SAVE'})  # type: ignore[valid-type]

    def execute(self, context: bpy.types.Context) -> set[str]:
        del context
        from agent_tracker import setup

        if self.url not in [licence["url"] for licence in setup.licences()]:
            return {'CANCELLED'}
        _ = webbrowser.open(self.url)
        return {'FINISHED'}


class AGENT_BRIDGE_OT_video_setup(bpy.types.Operator):  # type: ignore[misc]
    """Download the body tracker to this computer, once"""

    bl_idname = "agent_bridge.video_setup"
    bl_label = "Set Up Movement from a Video"

    agree: BoolProperty(name="I agree to its licence", default=False,  # type: ignore[valid-type]
                        options={'SKIP_SAVE'})

    def invoke(self, context: bpy.types.Context, event: bpy.types.Event) -> set[str]:
        del event
        return context.window_manager.invoke_props_dialog(self, width=480, title=self.bl_label, confirm_text="Download")

    def draw(self, context: bpy.types.Context) -> None:
        del context
        from agent_tracker import places, setup

        layout = self.layout
        size = setup.needed()
        column = layout.column(align=True)
        column.label(text=f"Downloads about {size['download'] / 1e6:.0f} MB and takes {size['disk'] / 1e6:.0f} MB of "
                          "disk space in")
        column.label(text=str(places.home()))
        column.label(text="It needs no graphics card. Your videos never leave this computer.")
        box = layout.box().column(align=True)
        for licence in setup.licences():
            row = box.row()
            row.label(text=licence["title"], icon='TEXT')
            row.operator(AGENT_BRIDGE_OT_video_licence.bl_idname, icon='URL').url = licence["url"]
            for what in licence["covers"]:
                box.label(text=what, icon='BLANK1')
        layout.prop(self, "agree")

    def execute(self, context: bpy.types.Context) -> set[str]:
        del context
        if not self.agree:
            self.report({'ERROR'}, "Nothing was downloaded: agree to the licence to go on")
            return {'CANCELLED'}
        from agent_tracker import setup

        try:
            _State.setup = setup.start(agreed=True)
        except (OSError, RuntimeError) as error:
            self.report({'ERROR'}, str(error))
            return {'CANCELLED'}
        _follow()
        return {'FINISHED'}


class AGENT_BRIDGE_MT_videos(bpy.types.Menu):  # type: ignore[misc]
    """Videos followed on this computer"""

    bl_idname = "AGENT_BRIDGE_MT_videos"
    bl_label = "Earlier Videos"

    def draw(self, context: bpy.types.Context) -> None:
        del context
        from agent import video_motion

        done = [take for take in video_motion.jobs(limit=40) if take["state"] == "DONE"][:15]
        if not done:
            self.layout.label(text="None yet")
        for take in done:
            day = take["job"]
            self.layout.operator(
                AGENT_BRIDGE_OT_video_pick.bl_idname, icon='ARMATURE_DATA',
                text=f"{take['name']}  ({day[:4]}-{day[4:6]}-{day[6:8]} {day[9:11]}:{day[11:13]})").take = day


def _going(layout: bpy.types.UILayout, state: "dict[str, Any]", *, setup: bool) -> None:
    row = layout.row(align=True)
    row.progress(factor=float(state["progress"]), text=f"{float(state['progress']):.0%}")
    row.operator(AGENT_BRIDGE_OT_video_cancel.bl_idname, text="", icon='X').setup = setup
    layout.label(text=state["message"] + time_left(state.get("seconds_left")))


class AGENT_BRIDGE_PT_video(bpy.types.Panel):  # type: ignore[misc]
    """Film somebody moving, and have a character move like that"""

    bl_idname = "AGENT_BRIDGE_PT_video"
    bl_label = "Movement from a Video"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "Agent"
    bl_order = 3
    bl_options = {'DEFAULT_CLOSED'}  # noqa: RUF012 (Blender reads a plain set of option names)

    def draw(self, context: bpy.types.Context) -> None:
        given = context.scene.agent_video
        _look(given.take)
        layout = self.layout
        width = characters(context)
        setup = _State.setup
        if setup is not None and setup["state"] not in _ENDED:
            layout.label(text="Setting up", icon='IMPORT')
            _going(layout, setup, setup=True)
            return
        if setup is not None and setup["state"] == "FAILED":
            lines(layout, str(setup["error"]), 'ERROR', width)
        if _State.missing is not None:
            lines(layout, _State.missing[0].upper() + _State.missing[1:] + ".", 'INFO', width)
            if _State.possible:
                layout.operator(AGENT_BRIDGE_OT_video_setup.bl_idname, text="Set Up…", icon='IMPORT')
            return
        layout.prop(given, "video", text="")
        options = layout.column()
        options.use_property_split = True
        options.use_property_decorate = False
        options.prop(given, "who")
        options.prop(given, "quality")
        options.prop(given, "part")
        if given.part:
            times = options.column(align=True)
            times.prop(given, "start")
            times.prop(given, "end")
        take = _State.take
        if take is not None and take["state"] in ("QUEUED", "RUNNING"):
            _going(layout, take, setup=False)
        else:
            layout.operator(AGENT_BRIDGE_OT_video_follow.bl_idname, icon='TRACKER')
            if take is not None and take["state"] == "FAILED":
                lines(layout, str(take["error"]), 'ERROR', width)
            elif take is not None and take["state"] == "DONE":
                self._use(context, take, width)
        layout.menu(AGENT_BRIDGE_MT_videos.bl_idname)

    def _use(self, context: bpy.types.Context, take: "dict[str, Any]", width: int) -> None:
        """What was followed, and whom to put it on."""
        given = context.scene.agent_video
        box = self.layout.box()
        row = box.row()
        row.label(text=f"{take['name']}: {take['seconds']:.1f} s", icon='CHECKMARK')
        row.operator(AGENT_BRIDGE_OT_video_look.bl_idname, text="", icon='FULLSCREEN_ENTER')
        if (picture := _picture(take)) is not None:
            box.template_icon(icon_value=picture, scale=9.0)
        for warning in take["warnings"][:2]:
            lines(box, warning, 'ERROR', width - 4)
        box.prop(given, "character", text="")
        options = box.column()
        options.use_property_split = True
        options.use_property_decorate = False
        options.prop(given, "smoothing")
        options.prop(given, "path")
        options.prop(given, "lock_feet")
        head, more = options.panel("agent_video_more", default_closed=True)
        head.label(text="More")
        if more is not None:
            more.prop(given, "speed")
            more.prop(given, "lens")
            more.prop(given, "moving_camera")
            more.prop(given, "simplify")
        column = box.column(align=True)
        put = column.row(align=True)
        put.enabled = given.character is not None
        put.operator(AGENT_BRIDGE_OT_video_apply.bl_idname, icon='ARMATURE_DATA')
        column.operator(AGENT_BRIDGE_OT_video_apply.bl_idname, text="Make a Stick Figure", icon='BONE_DATA').figure = True
        if _State.said[0] == take["job"]:
            for warning in [said for said in _State.said[1] if said not in take["warnings"]][:3]:
                lines(box, warning[0].upper() + warning[1:], 'INFO', width - 4)


def _picture(take: "dict[str, Any]") -> "int | None":
    """The icon of the picture of what was followed."""
    if _pictures is None or not take.get("sheet"):
        return None
    held = _pictures.get(take["job"])
    if held is None:
        if not Path(take["sheet"]).is_file():
            return None
        held = _pictures.load(take["job"], take["sheet"], 'IMAGE')
    return int(held.icon_id)


classes = (
    AGENT_BRIDGE_PG_video,
    AGENT_BRIDGE_OT_video_follow,
    AGENT_BRIDGE_OT_video_cancel,
    AGENT_BRIDGE_OT_video_apply,
    AGENT_BRIDGE_OT_video_look,
    AGENT_BRIDGE_OT_video_pick,
    AGENT_BRIDGE_OT_video_licence,
    AGENT_BRIDGE_OT_video_setup,
    AGENT_BRIDGE_MT_videos,
    AGENT_BRIDGE_PT_video,
)


def register() -> None:
    """After ``classes``."""
    global _pictures
    bpy.types.Scene.agent_video = PointerProperty(type=AGENT_BRIDGE_PG_video)
    _pictures = bpy.utils.previews.new()


def unregister() -> None:
    """Before ``classes``."""
    global _pictures
    if bpy.app.timers.is_registered(_tick):
        bpy.app.timers.unregister(_tick)
    if _pictures is not None:
        bpy.utils.previews.remove(_pictures)
        _pictures = None
    del bpy.types.Scene.agent_video
