# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""
The Check & Fix panel (3D view sidebar, "Agent" tab): a click looks the models over and lists what is wrong in
plain words, worst first, each with a button that shows where it is and one that mends it (``agent.checkup``).
"""

# No ``from __future__ import annotations``: Blender reads the classes' property annotations as
# the property objects themselves.

__all__ = (
    "classes",
    "register",
    "unregister",
)

from collections.abc import Callable
from typing import Any

import bpy
from agent import _checks
from bpy.app.handlers import persistent
from bpy.props import EnumProperty, FloatProperty, IntProperty, PointerProperty, StringProperty
from mathutils import Vector

#: What was found last in each scene, by its name: the answer of ``agent.checkup.look``, and what it was asked.
_reports: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {}
_ICONS = {"PROBLEM": 'CANCEL', "WARNING": 'ERROR', "TIP": 'INFO'}
_WORDS = {"PROBLEM": ("problem", "problems"), "WARNING": ("warning", "warnings"), "TIP": ("tip", "tips")}
#: The most boxes shown at once, and how many of a kind there may be before they share one.
_MOST, _ALONE = 30, 3


class AGENT_BRIDGE_PG_check(bpy.types.PropertyGroup):  # type: ignore[misc]
    """What to look for."""

    use: EnumProperty(  # type: ignore[valid-type]
        name="For", description="What the models are for: it decides what matters",
        items=[(name, label, note) for name, (label, note) in _checks.USES.items()])
    what: EnumProperty(  # type: ignore[valid-type]
        name="Look At", description="What to look at", items=(
            ("ALL", "Everything", "All that is seen, and whether the scene has a camera and light"),
            ("SELECTED", "Selected", "The selected objects")))
    engine: EnumProperty(  # type: ignore[valid-type]
        name="Engine", description="Whose importer to think of",
        items=(("UE5", "Unreal", ""), ("UNITY", "Unity", ""), ("GODOT", "Godot", "")))
    budget: IntProperty(  # type: ignore[valid-type]
        name="Triangles Each", description="How many triangles one object may have", min=1,
        default=_checks.BUDGETS["GAME"], soft_max=1_000_000)
    wall: FloatProperty(  # type: ignore[valid-type]
        name="Thinnest Wall (mm)", description="The thinnest wall your printer can make, in millimetres",
        default=0.8, min=0.01, soft_max=5.0)


def _asked(context: bpy.types.Context) -> dict[str, Any]:
    """The panel's settings, as ``agent.checkup.look`` takes them."""
    settings = context.scene.agent_check
    asked: dict[str, Any] = {"use": settings.use}
    if settings.what == "SELECTED":
        asked["objects"] = [obj.name for obj in context.selected_objects]
        if not asked["objects"]:
            raise ValueError("Select what to look at, or set it to Everything")
    if settings.use == "GAME":
        asked |= {"budget": settings.budget, "engine": settings.engine}
    elif settings.use == "PRINT":
        asked["least_wall"] = settings.wall
    return asked


def _counted(counts: dict[str, int]) -> str:
    """How many of each there are, as one would say it."""
    said = [f"{n} {_WORDS[level][n != 1]}" for level, n in counts.items() if n]
    return ", ".join(said) or "Nothing wrong"


def _run(operator: bpy.types.Operator, action: Callable[[], Any]) -> Any:
    """Do something that may take a moment, in Object Mode; None with the reason reported when it cannot be done."""
    context = bpy.context
    if context.mode != 'OBJECT' and context.object is not None:
        _ = bpy.ops.object.mode_set(mode='OBJECT')
    context.window.cursor_set('WAIT')
    try:
        return action()
    except (MemoryError, RuntimeError, TypeError, ValueError) as error:
        operator.report({'ERROR'}, str(error) or "Not enough memory")
        return None
    finally:
        bpy.context.window.cursor_set('DEFAULT')


class AGENT_BRIDGE_OT_check(bpy.types.Operator):  # type: ignore[misc]
    """Look the models over and list what is wrong with them. Nothing is changed"""

    bl_idname = "agent_bridge.check"
    bl_label = "Check"

    def execute(self, context: bpy.types.Context) -> set[str]:
        from agent import checkup

        def look() -> tuple[dict[str, Any], dict[str, Any]]:
            asked = _asked(bpy.context)
            return checkup.look(**asked), asked

        found = _run(self, look)
        if found is None:
            return {'CANCELLED'}
        _reports[context.scene.name] = found
        self.report({'INFO'}, _counted(found[0]["counts"]))
        return {'FINISHED'}


class AGENT_BRIDGE_OT_check_fix(bpy.types.Operator):  # type: ignore[misc]
    """Mend this"""

    bl_idname = "agent_bridge.check_fix"
    bl_label = "Fix"
    bl_options = {'UNDO'}  # noqa: RUF012 (Blender reads a plain set of option names)

    which: StringProperty(options={'HIDDEN', 'SKIP_SAVE'})  # type: ignore[valid-type]

    @classmethod
    def description(cls, context: bpy.types.Context, properties: Any) -> str:
        if properties.which == "SAFE":
            return "Mend all that can be mended without taking away anything you may have meant"
        found = _found(context.scene, properties.which)
        return f"{found[0]['fix']}: {found[0]['title']}{f', and {len(found) - 1} more' if len(found) > 1 else ''}" \
            if found else ""

    def execute(self, context: bpy.types.Context) -> set[str]:
        from agent import checkup

        scene = context.scene
        if scene.name not in _reports:
            return {'CANCELLED'}
        asked = _reports[scene.name][1]
        if "objects" in asked:  # some may be gone since
            asked["objects"] = [name for name in asked["objects"] if name in context.view_layer.objects]
        which = self.which if self.which == "SAFE" else [self.which]
        done = _run(self, lambda: checkup.fix(which, **asked))
        if done is None:
            return {'CANCELLED'}
        _reports[scene.name] = done["report"], asked
        if done["failed"]:
            (name, why), *more = done["failed"].items()
            title = _checks.CHECKS[name.partition(":")[0]].title.partition("}")[2].strip() or name
            self.report({'WARNING'}, f"{len(done['fixed'])} fixed. Not {title}: {why}"
                                     f"{f' (and {len(more)} more)' if more else ''}")
        else:
            self.report({'INFO'}, f"{len(done['fixed'])} fixed. {_counted(done['report']['counts'])}")
        return {'FINISHED'}


class AGENT_BRIDGE_OT_check_show(bpy.types.Operator):  # type: ignore[misc]
    """Show where it is"""

    bl_idname = "agent_bridge.check_show"
    bl_label = "Show"
    bl_options = {'UNDO'}  # noqa: RUF012 (Blender reads a plain set of option names)

    which: StringProperty(options={'HIDDEN', 'SKIP_SAVE'})  # type: ignore[valid-type]

    @classmethod
    def description(cls, context: bpy.types.Context, properties: Any) -> str:
        found = _found(context.scene, properties.which)
        return f"{found[0]['note']}.\n\nClick to select {'it' if len(found) == 1 else 'them'}" if found else ""

    def execute(self, context: bpy.types.Context) -> set[str]:
        from agent import checkup

        if context.scene.name not in _reports:
            return {'CANCELLED'}
        asked = _reports[context.scene.name][1]
        shown = _run(self, lambda: checkup.show(self.which, **asked))
        if shown is None:
            return {'CANCELLED'}
        area, space = context.area, context.space_data
        if shown["side"] and isinstance(space, bpy.types.SpaceView3D) and space.region_3d is not None:
            if space.region_3d.view_perspective == 'CAMERA':
                space.region_3d.view_perspective = 'PERSP'
            space.region_3d.view_rotation = Vector(shown["side"]).to_track_quat('Z', 'Y')
        for region in area.regions if area is not None and area.type == 'VIEW_3D' else ():
            if region.type == 'WINDOW':
                with context.temp_override(region=region):
                    _ = bpy.ops.view3d.view_selected()
        return {'FINISHED'}


class AGENT_BRIDGE_OT_check_ignore(bpy.types.Operator):  # type: ignore[misc]
    """It is meant to be so: leave it out from now on"""

    bl_idname = "agent_bridge.check_ignore"
    bl_label = "This Is Meant"
    bl_options = {'UNDO'}  # noqa: RUF012 (Blender reads a plain set of option names)

    which: StringProperty(options={'HIDDEN', 'SKIP_SAVE'})  # type: ignore[valid-type]

    @classmethod
    def description(cls, _context: bpy.types.Context, properties: Any) -> str:
        return cls.__doc__ or "" if properties.which else "List again all that was said to be meant"

    def execute(self, context: bpy.types.Context) -> set[str]:
        from agent import checkup

        if context.scene.name not in _reports:
            return {'CANCELLED'}
        report, asked = _reports[context.scene.name]
        if not self.which:
            for name in report["ignored"]:
                _ = _run(self, lambda name=name: checkup.ignore(name, on=False))
            found = _run(self, lambda: checkup.look(**asked))
            if found is not None:
                _reports[context.scene.name] = found, asked
            return {'FINISHED'}
        for finding in _found(context.scene, self.which):
            if _run(self, lambda name=finding["id"]: checkup.ignore(name)) is None:
                return {'CANCELLED'}
            report["findings"].remove(finding)
            report["counts"][finding["level"]] -= 1
            report["safe"] -= bool(finding["safe"])
            report["ignored"].append(finding["id"])
        return {'FINISHED'}


def _found(scene: bpy.types.Scene, which: str) -> list[dict[str, Any]]:
    """The finding with an id, or all with a code."""
    report = _reports.get(scene.name)
    return [item for item in report[0]["findings"] if which in {item["id"], item["code"]}] if report else []


# -- The panel ------------------------------------------------------------------------------------


class AGENT_BRIDGE_PT_check(bpy.types.Panel):  # type: ignore[misc]
    """What is wrong with the models, and a button to mend each"""

    bl_label = "Check & Fix"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "Agent"
    bl_order = 2
    bl_options = {'DEFAULT_CLOSED'}  # noqa: RUF012 (Blender reads a plain set of option names)

    def draw(self, context: bpy.types.Context) -> None:
        layout = self.layout
        settings = context.scene.agent_check
        column = layout.column(align=True)
        column.row(align=True).prop(settings, "use", expand=True)
        column.row(align=True).prop(settings, "what", expand=True)
        if settings.use == "GAME":
            row = layout.row(align=True)
            row.prop(settings, "engine", text="")
            row.prop(settings, "budget")
        elif settings.use == "PRINT":
            layout.prop(settings, "wall")
        row = layout.row()
        row.scale_y = 1.4
        row.operator("agent_bridge.check", icon='VIEWZOOM')
        if context.scene.name in _reports:
            _draw_report(layout, _reports[context.scene.name][0])


def _draw_report(layout: bpy.types.UILayout, report: dict[str, Any]) -> None:
    findings = report["findings"]
    layout.label(text=_counted(report["counts"]), icon='CHECKMARK' if not findings else 'NONE')
    if report["safe"]:
        layout.operator("agent_bridge.check_fix", text=f"Fix All ({report['safe']})", icon='MODIFIER').which = "SAFE"
    column = layout.column()
    groups: dict[str, list[dict[str, Any]]] = {}
    for finding in findings:
        groups.setdefault(finding["code"], []).append(finding)
    boxes = [box for group in groups.values() for box in ([[one] for one in group] if len(group) <= _ALONE
                                                          else [group])]
    for box in boxes[:_MOST]:
        _draw_finding(column.box().column(align=True), box)
    if len(boxes) > _MOST:
        column.label(text=f"And {len(boxes) - _MOST} more")
    for name in report["left_out"][:3]:
        layout.label(text=f"{name} is too large to look at closely", icon='INFO')
    if report["ignored"]:
        n = len(report["ignored"])
        layout.operator("agent_bridge.check_ignore", text=f"{n} left out as meant", icon='HIDE_ON', emboss=False)


def _draw_finding(layout: bpy.types.UILayout, found: list[dict[str, Any]]) -> None:
    """One finding, or several of a kind."""
    first, more = found[0], len(found) - 1
    which = first["code"] if more else first["id"]
    row = layout.row(align=True)
    row.label(text=first["title"], icon=_ICONS[first["level"]])
    row.operator("agent_bridge.check_show", text="", icon='RESTRICT_SELECT_OFF', emboss=False).which = which
    row.operator("agent_bridge.check_ignore", text="", icon='X', emboss=False).which = which
    row = layout.row(align=True)
    named = row.row()
    named.active = False
    named.label(text=f"{first['object'] or 'The scene'}{f' and {more} more' if more else ''}", icon='BLANK1')
    fixes = [finding["fix"] for finding in found if finding["fix"]]
    if fixes:
        row.operator("agent_bridge.check_fix", text=fixes[0]).which = which


@persistent
def _forget(*_args: object) -> None:
    """Another file: what was found is about the last."""
    _reports.clear()


classes = (
    AGENT_BRIDGE_PG_check,
    AGENT_BRIDGE_OT_check,
    AGENT_BRIDGE_OT_check_fix,
    AGENT_BRIDGE_OT_check_show,
    AGENT_BRIDGE_OT_check_ignore,
    AGENT_BRIDGE_PT_check,
)


def register() -> None:
    bpy.types.Scene.agent_check = PointerProperty(type=AGENT_BRIDGE_PG_check)
    bpy.app.handlers.load_post.append(_forget)


def unregister() -> None:
    if _forget in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.remove(_forget)
    del bpy.types.Scene.agent_check
    _reports.clear()
