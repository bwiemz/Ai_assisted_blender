# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""
The Picture to 3D panel (3D view sidebar, "Agent" tab): pick a picture, press Generate, and the
model appears at the 3D cursor when it is done (``agent.generate``).

The work is done by programs of their own, so Blender stays free, and may be closed: Earlier
Models lists what they made. While one works, a timer reads its state once a second; a finished
model is added when nothing else is going on (Object Mode, no running operator), else the panel
offers a button for it. Before the first use the panel offers the setup: what it downloads, how
much, and the licences, to agree to.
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
from typing import Any

import bpy
from bpy.props import BoolProperty, EnumProperty, FloatProperty, IntProperty, PointerProperty, StringProperty

_ENDED = ("DONE", "FAILED", "CANCELLED")
#: Seconds the panel goes on what it last read from the disk, when no timer renews it.
_FRESH = 3.0


class _State:
    """What the panel shows, read from the disk at most every ``_FRESH`` seconds."""

    job: "dict[str, Any] | None" = None  # the generation it follows
    scene: str = ""  # the scene the generation was started from
    setup: "dict[str, Any] | None" = None  # the setup it follows
    missing: "str | None" = None  # what is not set up
    possible: bool = True  # to set it up on this system
    views: bool = False  # whether several pictures can be used
    read: float = float("-inf")


def _look() -> None:
    """Read what is set up, unless it was read just now."""
    if time.monotonic() - _State.read < _FRESH:
        return
    from agent_generator import setup

    _State.missing = setup.check()
    _State.possible = setup.unsupported() is None
    _State.views = _State.missing is None and setup.check(("views",)) is None
    running = setup.state()
    if running is not None and running["state"] not in _ENDED:
        _State.setup = running
        _follow()
    _State.read = time.monotonic()


def _redraw() -> None:
    for window in bpy.context.window_manager.windows:
        for area in window.screen.areas:
            if area.type == 'VIEW_3D':
                area.tag_redraw()


def _follow() -> None:
    if not bpy.app.timers.is_registered(_tick):
        bpy.app.timers.register(_tick, first_interval=0.5, persistent=True)


def _idle() -> bool:
    """Whether a model can be added now: nothing is being edited, dragged or drawn."""
    return bpy.context.mode == 'OBJECT' and not any(window.modal_operators
                                                    for window in bpy.context.window_manager.windows)


def _tick() -> "float | None":
    """Renew what the panel shows; the seconds to the next time, or None when nothing goes on."""
    from agent import generate
    from agent_generator import setup

    going = False
    if _State.setup is not None and _State.setup["state"] not in _ENDED:
        _State.setup = setup.state()
        _State.read = float("-inf")
        going = _State.setup is not None and _State.setup["state"] not in _ENDED
    job = _State.job
    if job is not None and job["state"] not in _ENDED:
        try:
            _State.job = job = dict(generate.status(job["job"]))
        except ValueError as error:  # its folder was deleted
            _State.job = job = {**job, "state": "FAILED", "error": str(error)}
        going = going or job["state"] not in _ENDED
    if job is not None and job["state"] == "DONE" and not job.get("added"):
        scene = bpy.data.scenes.get(_State.scene)
        if scene is None or scene != bpy.context.scene:
            job["added"] = "elsewhere"  # the panel offers it
        elif _idle():
            _add(job["job"])
            job["added"] = "here"
        else:
            going = True
    _redraw()
    return 1.0 if going else None


def _add(job: str) -> str:
    """Add the model at the 3D cursor, selected; its name."""
    from agent import generate

    found = generate.load(job, location=bpy.context.scene.cursor.location)
    layer = bpy.context.view_layer
    layer.update()  # until then the layer does not list what was just added
    for obj in layer.objects.selected:
        obj.select_set(False)
    model = bpy.data.objects[found["object"]]
    if model.name in layer.objects:
        model.select_set(True)
        layer.objects.active = model
    bpy.ops.ed.undo_push(message="Add Generated Model")
    return found["object"]


class AGENT_BRIDGE_PG_generate(bpy.types.PropertyGroup):  # type: ignore[misc]
    """What the panel asks for, kept in the scene"""

    front: PointerProperty(name="Front", type=bpy.types.Image,  # type: ignore[valid-type]
                           description="The picture to make a 3D model of: one object, all of it in view")
    several: BoolProperty(name="More Sides", default=False,  # type: ignore[valid-type]
                          description="Use pictures of its other sides too, so less has to be guessed: the same object, "
                                      "the same size, seen straight on")
    left: PointerProperty(name="Left", type=bpy.types.Image,  # type: ignore[valid-type]
                          description="The object's own left side")
    back: PointerProperty(name="Back", type=bpy.types.Image, description="Its back")  # type: ignore[valid-type]
    right: PointerProperty(name="Right", type=bpy.types.Image,  # type: ignore[valid-type]
                           description="The object's own right side")
    quality: EnumProperty(name="Quality", default="STANDARD", items=(  # type: ignore[valid-type]
        ("DRAFT", "Draft", "Quicker and coarser: up to 200,000 triangles, 2048 px textures"),
        ("STANDARD", "Standard", "Full detail: up to 700,000 triangles, 4096 px textures")))
    finish: EnumProperty(name="Finish", default="RAW", items=(  # type: ignore[valid-type]
        ("RAW", "As Generated", "Dense triangles, as the generator made them"),
        ("PROP", "Game-Ready Prop", "Rebuilt with clean quads, UVs and textures: takes some minutes more"),
        ("CHARACTER", "Game-Ready Character", "Rebuilt with clean quads, UVs and textures, then rigged and skinned: "
                                              "best from a picture in a T or A pose")))
    height: FloatProperty(name="Height", default=0.0, min=0.0, soft_max=100.0, unit='LENGTH',  # type: ignore[valid-type]
                          description="How tall the model is; 0: its longest side is about 1 m")
    target_faces: IntProperty(name="Faces", default=12000, min=100, max=1000000,  # type: ignore[valid-type]
                              description="Faces of the rebuilt mesh")
    seed: IntProperty(name="Seed", default=0, min=0,  # type: ignore[valid-type]
                      description="Another number makes another model of the same picture")


def _pictures(given: AGENT_BRIDGE_PG_generate) -> "dict[str, bpy.types.Image]":
    sides = ("front", "left", "back", "right") if given.several else ("front",)
    return {side: getattr(given, side) for side in sides if getattr(given, side) is not None}


class AGENT_BRIDGE_OT_generate(bpy.types.Operator):  # type: ignore[misc]
    """Make a 3D model of the picture on this computer's graphics card. Blender stays free meanwhile"""

    bl_idname = "agent_bridge.generate"
    bl_label = "Generate 3D Model"

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        if _State.job is not None and _State.job["state"] not in _ENDED:
            cls.poll_message_set("A model is being made")
            return False
        if not _pictures(context.scene.agent_generate):
            cls.poll_message_set("Pick a picture first")
            return False
        return True

    def execute(self, context: bpy.types.Context) -> set[str]:
        from agent import generate

        given = context.scene.agent_generate
        rebuilt = given.finish != 'RAW'
        try:
            found = generate.start(_pictures(given), quality=given.quality, finish="GAME_READY" if rebuilt else "RAW",
                                   kind=given.finish if rebuilt else "PROP", height=given.height or None,
                                   target_faces=given.target_faces, seed=given.seed)
        except (OSError, RuntimeError, ValueError) as error:
            self.report({'ERROR'}, str(error))
            return {'CANCELLED'}
        for warning in found["warnings"]:
            self.report({'WARNING'}, warning)
        _State.job, _State.scene = dict(generate.status(found["job"])), context.scene.name
        _follow()
        return {'FINISHED'}


class AGENT_BRIDGE_OT_generate_cancel(bpy.types.Operator):  # type: ignore[misc]
    """Stop it. A setup goes on where it was when it is started again"""

    bl_idname = "agent_bridge.generate_cancel"
    bl_label = "Cancel"

    setup: BoolProperty(options={'SKIP_SAVE'})  # type: ignore[valid-type]

    def execute(self, context: bpy.types.Context) -> set[str]:
        del context
        if self.setup:
            from agent_generator import jobs, places

            _State.setup = jobs.cancel(places.home() / "setup")
        elif _State.job is not None:
            from agent import generate

            _State.job = dict(generate.cancel(_State.job["job"]))
        return {'FINISHED'}


class AGENT_BRIDGE_OT_generate_add(bpy.types.Operator):  # type: ignore[misc]
    """Add this generated model at the 3D cursor"""

    bl_idname = "agent_bridge.generate_add"
    bl_label = "Add to Scene"

    job: StringProperty(options={'SKIP_SAVE'})  # type: ignore[valid-type]

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return context.mode == 'OBJECT'

    def execute(self, context: bpy.types.Context) -> set[str]:
        del context
        try:
            name = _add(self.job)
        except (OSError, ValueError) as error:
            self.report({'ERROR'}, str(error))
            return {'CANCELLED'}
        if _State.job is not None and _State.job["job"] == self.job:
            _State.job["added"] = "here"
        self.report({'INFO'}, f"Added {name}")
        return {'FINISHED'}


class AGENT_BRIDGE_OT_generate_licence(bpy.types.Operator):  # type: ignore[misc]
    """Read this licence in the web browser"""

    bl_idname = "agent_bridge.generate_licence"
    bl_label = "Read"

    url: StringProperty(options={'SKIP_SAVE'})  # type: ignore[valid-type]

    def execute(self, context: bpy.types.Context) -> set[str]:
        del context
        from agent_generator import setup

        if self.url not in [licence["url"] for licence in setup.licences(("single", "views"))]:
            return {'CANCELLED'}
        _ = webbrowser.open(self.url)
        return {'FINISHED'}


class AGENT_BRIDGE_OT_generate_setup(bpy.types.Operator):  # type: ignore[misc]
    """Download the generator and its models to this computer, once"""

    bl_idname = "agent_bridge.generate_setup"
    bl_label = "Set Up Picture to 3D"

    views: BoolProperty(name="Also for pictures of several sides (5.6 GB more)", default=False,  # type: ignore[valid-type]
                        description="A model of its own, which guesses less when it is shown an object's other sides")
    agree: BoolProperty(name="I have read these licences and agree to them", default=False,  # type: ignore[valid-type]
                        options={'SKIP_SAVE'})

    def _kinds(self) -> "tuple[str, ...]":
        return ("single", "views") if self.views else ("single",)

    def invoke(self, context: bpy.types.Context, event: bpy.types.Event) -> set[str]:
        del event
        return context.window_manager.invoke_props_dialog(self, width=520, title="Set Up Picture to 3D",
                                                          confirm_text="Download")

    def draw(self, context: bpy.types.Context) -> None:
        del context
        from agent_generator import places, setup

        layout = self.layout
        size = setup.needed(self._kinds())
        column = layout.column(align=True)
        column.label(text=f"Downloads about {size['download'] / 1e9:.1f} GB and takes {size['disk'] / 1e9:.0f} GB of "
                          "disk space in")
        column.label(text=str(places.home()))
        column.label(text="It needs an Nvidia graphics card. Your pictures never leave this computer.")
        layout.prop(self, "views")
        box = layout.box().column(align=True)
        box.label(text="ComfyUI, which runs the models: GPL-3.0")
        for licence in setup.licences(self._kinds()):
            row = box.row()
            row.label(text=licence["title"], icon='TEXT')
            row.operator(AGENT_BRIDGE_OT_generate_licence.bl_idname, icon='URL').url = licence["url"]
            for what in licence["covers"]:
                box.label(text=what, icon='BLANK1')
            for sentence in filter(None, licence.get("note", "").split(". ")):
                box.label(text=sentence.rstrip(".") + ".", icon='INFO')
        layout.prop(self, "agree")

    def execute(self, context: bpy.types.Context) -> set[str]:
        del context
        if not self.agree:
            self.report({'ERROR'}, "Nothing was downloaded: agree to the licences to go on")
            return {'CANCELLED'}
        from agent_generator import setup

        try:
            _State.setup = setup.start(self._kinds(), accept_licences=True)
        except (OSError, RuntimeError) as error:
            self.report({'ERROR'}, str(error))
            return {'CANCELLED'}
        _follow()
        return {'FINISHED'}


class AGENT_BRIDGE_MT_generated(bpy.types.Menu):  # type: ignore[misc]
    """Models generated on this computer"""

    bl_idname = "AGENT_BRIDGE_MT_generated"
    bl_label = "Earlier Models"

    def draw(self, context: bpy.types.Context) -> None:
        del context
        from agent import generate

        done = [job for job in generate.jobs(limit=40) if job["state"] == "DONE"][:15]
        if not done:
            self.layout.label(text="None yet")
        for job in done:
            made = f"{job['job'][:4]}-{job['job'][4:6]}-{job['job'][6:8]} {job['job'][9:11]}:{job['job'][11:13]}"
            self.layout.operator(AGENT_BRIDGE_OT_generate_add.bl_idname, text=f"{job['name']}  ({made})",
                                 icon='MESH_DATA').job = job["job"]


def _lines(layout: bpy.types.UILayout, text: str, icon: str, width: int) -> None:
    """``text`` as labels of about ``width`` characters: a label does not wrap by itself."""
    import textwrap

    column = layout.column(align=True)
    for i, line in enumerate(textwrap.wrap(text, max(20, width))[:8]):
        column.label(text=line, icon=icon if i == 0 else 'BLANK1')


def _left(seconds: "int | None") -> str:
    if seconds is None:
        return ""
    return f", about {round(seconds / 60)} min left" if seconds >= 90 else f", about {max(5, seconds)} s left"


def _going(layout: bpy.types.UILayout, state: "dict[str, Any]", *, setup: bool) -> None:
    row = layout.row(align=True)
    row.progress(factor=float(state["progress"]), text=f"{float(state['progress']):.0%}")
    row.operator(AGENT_BRIDGE_OT_generate_cancel.bl_idname, text="", icon='X').setup = setup
    layout.label(text=state["message"] + _left(state.get("seconds_left")))


class AGENT_BRIDGE_PT_generate(bpy.types.Panel):  # type: ignore[misc]
    """Make a 3D model of a picture, on this computer"""

    bl_idname = "AGENT_BRIDGE_PT_generate"
    bl_label = "Picture to 3D"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "Agent"
    bl_order = 3
    bl_options = {'DEFAULT_CLOSED'}  # noqa: RUF012 (Blender reads a plain set of option names)

    def draw(self, context: bpy.types.Context) -> None:
        _look()
        layout = self.layout
        width = int(context.region.width / (7.0 * context.preferences.system.ui_scale))
        setup = _State.setup
        if setup is not None and setup["state"] not in _ENDED:
            layout.label(text="Setting up", icon='IMPORT')
            _going(layout, setup, setup=True)
            return
        if setup is not None and setup["state"] == "FAILED":
            _lines(layout, str(setup["error"]), 'ERROR', width)
        if _State.missing is not None:
            _lines(layout, _State.missing[0].upper() + _State.missing[1:] + ".", 'INFO', width)
            if _State.possible:
                layout.operator(AGENT_BRIDGE_OT_generate_setup.bl_idname, text="Set Up…", icon='IMPORT')
            return
        given = context.scene.agent_generate
        layout.template_ID(given, "front", open="image.open")
        layout.prop(given, "several")
        if given.several:
            if _State.views:
                column = layout.column()
                for side in ("left", "back", "right"):
                    column.label(text=side.capitalize())
                    column.template_ID(given, side, open="image.open")
            else:
                _lines(layout, "This needs one more model, 5.6 GB.", 'INFO', width)
                layout.operator(AGENT_BRIDGE_OT_generate_setup.bl_idname, text="Get It…", icon='IMPORT').views = True
        options = layout.column()
        options.use_property_split = True
        options.use_property_decorate = False
        options.prop(given, "quality")
        options.prop(given, "finish")
        options.prop(given, "height")
        if given.finish != 'RAW':
            options.prop(given, "target_faces")
        options.prop(given, "seed")
        job = _State.job
        if job is not None and job["state"] not in _ENDED:
            _going(layout, job, setup=False)
        else:
            layout.operator(AGENT_BRIDGE_OT_generate.bl_idname, icon='MESH_MONKEY')
            if job is not None:
                self._ended(job, width)
        layout.menu(AGENT_BRIDGE_MT_generated.bl_idname)

    def _ended(self, job: "dict[str, Any]", width: int) -> None:
        layout = self.layout
        if job["state"] == "FAILED":
            _lines(layout, str(job["error"]), 'ERROR', width)
        elif job["state"] == "DONE":
            layout.label(text=f"{job['name']}: {job['faces']:,} faces", icon='CHECKMARK')
            if job.get("added") != "here":
                layout.operator(AGENT_BRIDGE_OT_generate_add.bl_idname, icon='ADD').job = job["job"]
        for warning in job["warnings"][:3]:
            _lines(layout, warning, 'INFO', width)


classes = (
    AGENT_BRIDGE_PG_generate,
    AGENT_BRIDGE_OT_generate,
    AGENT_BRIDGE_OT_generate_cancel,
    AGENT_BRIDGE_OT_generate_add,
    AGENT_BRIDGE_OT_generate_licence,
    AGENT_BRIDGE_OT_generate_setup,
    AGENT_BRIDGE_MT_generated,
    AGENT_BRIDGE_PT_generate,
)


def register() -> None:
    """After ``classes``."""
    bpy.types.Scene.agent_generate = PointerProperty(type=AGENT_BRIDGE_PG_generate)


def unregister() -> None:
    """Before ``classes``."""
    if bpy.app.timers.is_registered(_tick):
        bpy.app.timers.unregister(_tick)
    del bpy.types.Scene.agent_generate
