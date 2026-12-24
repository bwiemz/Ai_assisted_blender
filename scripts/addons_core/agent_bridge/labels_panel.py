# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""
The Asset review panel (3D view sidebar, "Agent" tab): explicit verdicts on the active object's
asset, written to BlenderAgent's label store (``agent_labels``) with source ``panel``.

- **Approve & Export to UE5** writes an ``ACCEPT`` label, then exports the asset for Unreal
  (``agent.export.export_asset``: UE5, its LOD levels, toon when set up) to a folder named after
  it in the add-on preference ``export_dir``.
- **Reject + Log Defect** asks for the defect tags (silhouette, proportions, topology, material,
  face or normals) and a note, and writes a ``REJECT`` label.

The asset is the active object's topmost parent with all its descendants, under the root's
``agent_asset_id``; an untagged asset is tagged (``agent.gate.tag_asset``) on its first verdict,
with the tier and kind the operator is given, and its root is left as it was when the label
cannot be written (the store keeps the asset, as ``tag_asset`` alone would). Baked maps for the
export are the root's ``agent_textures``: a JSON object of channel to PNG file, as
``bake_channels`` returns.
"""

# No ``from __future__ import annotations``: Blender reads the operators' property annotations
# as the property objects themselves.

__all__ = (
    "classes",
    "review",
)

import json
import os
from collections.abc import Mapping
from typing import Any, cast

import agent_labels
import bpy
from bpy.props import BoolProperty, EnumProperty, StringProperty

# ``agent.gate.TIERS`` and ``KINDS``, spelled out so enabling the add-on does not import the
# agent package (test_labels_panel checks they match).
_TIERS = ("T1", "T2", "T3")
_KINDS = ("character", "weapon", "prop", "modular", "building", "vegetation", "terrain")
_TIER_NAMES = {"T1": "T1 hero", "T2": "T2 set piece", "T3": "T3 filler"}
_TEXTURES = "agent_textures"
# The defect tags, as the operator's properties: (property, letter, name).
_DEFECTS = (
    ("silhouette", "S", "Silhouette"),
    ("proportions", "P", "Proportions"),
    ("topology", "T", "Topology"),
    ("material", "M", "Material"),
    ("face", "F", "Face or Normals"),
)
_EXPORTED = ("MESH", "ARMATURE")


def _root(obj: bpy.types.Object) -> bpy.types.Object:
    while obj.parent is not None:
        obj = obj.parent
    return obj


def _objects(root: bpy.types.Object) -> list[bpy.types.Object]:
    """The asset's meshes and armatures: the root's and its descendants'."""
    return [obj for obj in (root, *root.children_recursive) if obj.type in _EXPORTED]


def _textures(root: bpy.types.Object) -> dict[str, str] | None:
    """The root's recorded baked maps, or None when it has none (or none that read as a map)."""
    stored = cast(object, root.get(_TEXTURES))
    if not isinstance(stored, str):
        return None
    try:
        found = cast(object, json.loads(stored))
    except ValueError:
        return None
    if not isinstance(found, Mapping) or not found:
        return None
    pairs = cast(Mapping[object, object], found)
    if not all(isinstance(key, str) and isinstance(value, str) for key, value in pairs.items()):
        return None
    return cast(dict[str, str], dict(pairs))


def _toon(root: bpy.types.Object) -> str:
    """``yes`` (every mesh set up, maps recorded), ``needs baked maps``, or ``no``."""
    from agent import toon  # noqa: PLC0415 (the agent package is loaded on first use, not with the add-on)

    meshes = [obj for obj in _objects(root) if obj.type == "MESH"]
    if not meshes or any(toon.settings_of(obj) is None for obj in meshes):
        return "no"
    return "yes" if _textures(root) else "needs baked maps"


def review(context: bpy.types.Context) -> dict[str, Any] | None:
    """
    What the panel shows for the active object's asset, or None with no active object.

    :return: ``root`` (the root object's name), ``asset_id`` (None until it is tagged), ``tier``
        and ``kind`` (None until tagged), ``toon`` (``yes``, ``needs baked maps`` or ``no``) and
        ``exportable`` (whether it has a mesh or an armature).
    """
    active = context.active_object
    if active is None:
        return None
    root = _root(active)
    tagged = cast(object, root.get("agent_asset_id"))
    tier = cast(object, root.get("agent_tier"))
    kind = cast(object, root.get("agent_kind"))
    return {
        "root": root.name,
        "asset_id": tagged if isinstance(tagged, str) and tagged else None,
        "tier": tier if isinstance(tier, str) else None,
        "kind": kind if isinstance(kind, str) else None,
        "toon": _toon(root),
        "exportable": bool(_objects(root)),
    }


def _asset(root: bpy.types.Object, tier: str, kind: str) -> str:
    """The root's asset id, tagging the asset with ``tier`` and ``kind`` when it has none."""
    tagged = cast(object, root.get("agent_asset_id"))
    if isinstance(tagged, str) and tagged:
        return tagged
    from agent import gate  # noqa: PLC0415 (the agent package is loaded on first use, not with the add-on)

    return gate.tag_asset(root, tier=tier, kind=kind)


def _label(asset: str, verdict: str, *, tags: str = "", note: str = "") -> None:
    conn = agent_labels.connect()
    try:
        _ = agent_labels.add_label(conn, asset, verdict, tags=tags, note=note, source="panel")
    finally:
        conn.close()


_TAGS = ("agent_tier", "agent_kind", "agent_asset_id")


def _verdict(root: bpy.types.Object, tier: str, kind: str, verdict: str, *, tags: str = "", note: str = "") -> str:
    """
    Label the root's asset with ``verdict`` (:func:`_asset` tags it first when it has no id); a
    label that cannot be written gives an untagged root back its properties as they were.

    :return: The asset's id.
    """
    held = {key: cast(object, root[key]) for key in _TAGS if key in root}
    asset = _asset(root, tier, kind)
    try:
        _label(asset, verdict, tags=tags, note=note)
    except BaseException:
        if "agent_asset_id" not in held:  # tagged just now: undo it on the root
            for key in _TAGS:
                if key in held:
                    root[key] = held[key]
                elif key in root:
                    del root[key]
        raise
    return asset


def _export_dir(context: bpy.types.Context) -> str | None:
    """
    The preference's export folder, or None when it is unset or relative (a preference belongs
    to no file, so there is nothing for a relative path to be relative to).
    """
    prefs = context.preferences.addons[__package__].preferences
    folder = str(prefs.export_dir).strip()
    return os.path.normpath(folder) if os.path.isabs(folder) else None


def _tagging(layout: bpy.types.UILayout, operator: bpy.types.Operator, root: bpy.types.Object | None) -> None:
    """The tier and kind, in a dialog, for an asset not yet tagged."""
    if root is not None and not root.get("agent_asset_id"):
        layout.label(text="Not yet tagged: tag it as")
        layout.prop(operator, "tier")
        layout.prop(operator, "kind")


def _defaults(operator: bpy.types.Operator, root: bpy.types.Object) -> None:
    """Start the dialog's tier and kind at those the root already has."""
    tier = cast(object, root.get("agent_tier"))
    kind = cast(object, root.get("agent_kind"))
    if isinstance(tier, str) and tier in _TIERS:
        operator.tier = tier  # pyright: ignore[reportAttributeAccessIssue] (an operator property)
    if isinstance(kind, str) and kind in _KINDS:
        operator.kind = kind  # pyright: ignore[reportAttributeAccessIssue] (an operator property)


_TIER_PROP = EnumProperty(
    name="Tier",
    description="The asset's tier, when it is not yet tagged",
    items=[(tier, _TIER_NAMES[tier], "") for tier in _TIERS],
    default="T2",
    options={'SKIP_SAVE'},
)
_KIND_PROP = EnumProperty(
    name="Kind",
    description="The asset's kind, when it is not yet tagged",
    items=[(kind, kind.capitalize(), "") for kind in _KINDS],
    default="prop",
    options={'SKIP_SAVE'},
)


class AGENT_BRIDGE_OT_approve_export(bpy.types.Operator):  # type: ignore[misc]
    """Label the active object's asset ACCEPT, then export it for Unreal Engine 5 to the export folder"""

    bl_idname = "agent_bridge.approve_export"
    bl_label = "Approve & Export to UE5"
    bl_options = {'UNDO'}  # noqa: RUF012 (Blender reads a plain set of option names)

    tier: _TIER_PROP  # type: ignore[valid-type]
    kind: _KIND_PROP  # type: ignore[valid-type]

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return context.active_object is not None

    def invoke(self, context: bpy.types.Context, event: bpy.types.Event) -> set[str]:
        del event
        root = _root(context.active_object)
        if root.get("agent_asset_id"):
            return self.execute(context)
        _defaults(self, root)
        return context.window_manager.invoke_props_dialog(self, title="Approve & Export to UE5")

    def draw(self, context: bpy.types.Context) -> None:
        _tagging(self.layout, self, None if context.active_object is None else _root(context.active_object))

    def execute(self, context: bpy.types.Context) -> set[str]:
        root = _root(context.active_object)
        folder = _export_dir(context)
        if folder is None:
            self.report({'ERROR'}, "Set the export folder (an absolute path) in the Agent MCP Bridge add-on's "
                        "preferences first")
            return {'CANCELLED'}
        objects = _objects(root)
        if not objects:
            self.report({'ERROR'}, f"{root.name!r} has no mesh or armature to export")
            return {'CANCELLED'}
        _ = _verdict(root, self.tier, self.kind, "ACCEPT")
        from agent import export  # noqa: PLC0415 (the agent package is loaded on first use, not with the add-on)

        textures = _textures(root)
        toon = _toon(root) == "yes"
        out_dir = os.path.join(folder, bpy.path.clean_name(root.name))
        try:
            _ = export.export_asset(objects, target="UE5", out_dir=out_dir, name=root.name, lods=True,
                                    textures=textures, toon=toon)
        except (TypeError, ValueError, RuntimeError, OSError) as ex:
            # The verdict stands whatever the export does: report the failure, keep the label.
            self.report({'WARNING'}, f"Approved {root.name}; the export failed: {ex}")
            return {'FINISHED'}
        self.report({'INFO'}, f"Approved {root.name}; exported to {out_dir}" + (" (toon)" if toon else ""))
        return {'FINISHED'}


class AGENT_BRIDGE_OT_reject_defect(bpy.types.Operator):  # type: ignore[misc]
    """Label the active object's asset REJECT, with the defects it shows and a note"""

    bl_idname = "agent_bridge.reject_defect"
    bl_label = "Reject + Log Defect"
    bl_options = {'UNDO'}  # noqa: RUF012 (Blender reads a plain set of option names)

    silhouette: BoolProperty(name="Silhouette", description="S: the outline reads wrong",  # type: ignore[valid-type]
                             options={'SKIP_SAVE'})
    proportions: BoolProperty(name="Proportions", description="P: sizes and ratios are off",  # type: ignore[valid-type]
                              options={'SKIP_SAVE'})
    topology: BoolProperty(name="Topology", description="T: mesh flow, holes, artefacts",  # type: ignore[valid-type]
                           options={'SKIP_SAVE'})
    material: BoolProperty(name="Material", description="M: colour, texture or shading",  # type: ignore[valid-type]
                           options={'SKIP_SAVE'})
    face: BoolProperty(name="Face or Normals", description="F: the face, or shading normals",  # type: ignore[valid-type]
                       options={'SKIP_SAVE'})
    note: StringProperty(name="Note", description="What is wrong, in a few words",  # type: ignore[valid-type]
                         options={'SKIP_SAVE'})
    tier: _TIER_PROP  # type: ignore[valid-type]
    kind: _KIND_PROP  # type: ignore[valid-type]

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return context.active_object is not None

    def invoke(self, context: bpy.types.Context, event: bpy.types.Event) -> set[str]:
        del event
        _defaults(self, _root(context.active_object))
        return context.window_manager.invoke_props_dialog(self, title="Reject + Log Defect")

    def draw(self, context: bpy.types.Context) -> None:
        layout = self.layout
        column = layout.column(heading="Defects", align=True)
        for prop, _letter, _name in _DEFECTS:
            column.prop(self, prop)
        layout.prop(self, "note")
        _tagging(layout, self, None if context.active_object is None else _root(context.active_object))

    def execute(self, context: bpy.types.Context) -> set[str]:
        root = _root(context.active_object)
        tags = "".join(letter for prop, letter, _name in _DEFECTS if getattr(self, prop))
        _ = _verdict(root, self.tier, self.kind, "REJECT", tags=tags, note=self.note)
        self.report({'INFO'}, f"Rejected {root.name}" + (f" ({tags})" if tags else ""))
        return {'FINISHED'}


class AGENT_BRIDGE_PT_asset_review(bpy.types.Panel):  # type: ignore[misc]
    """Verdicts on the active object's asset, for BlenderAgent's label store"""

    bl_idname = "AGENT_BRIDGE_PT_asset_review"
    bl_label = "Asset review"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "Agent"
    bl_order = 5

    def draw(self, context: bpy.types.Context) -> None:
        layout = self.layout
        state = review(context)
        if state is None:
            layout.label(text="Select an object of the asset", icon='INFO')
            return
        column = layout.column(align=True)
        column.label(text=state["root"], icon='OBJECT_DATA')
        if state["asset_id"] is None:
            column.label(text="Not tagged yet: tagged on its first verdict")
        else:
            column.label(text=f"{state['tier'] or '?'} {state['kind'] or '?'} · {state['asset_id']}")
        column.label(text=f"Toon: {state['toon']}")
        layout.prop(context.preferences.addons[__package__].preferences, "export_dir")
        row = layout.row()
        row.enabled = bool(state["exportable"])
        row.operator(AGENT_BRIDGE_OT_approve_export.bl_idname, icon='CHECKMARK')
        layout.operator(AGENT_BRIDGE_OT_reject_defect.bl_idname, icon='X')


classes = (
    AGENT_BRIDGE_OT_approve_export,
    AGENT_BRIDGE_OT_reject_defect,
    AGENT_BRIDGE_PT_asset_review,
)
