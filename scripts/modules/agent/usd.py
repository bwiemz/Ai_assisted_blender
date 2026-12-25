# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# pyright: reportMissingImports=false, reportUnknownParameterType=false, reportAny=false

"""
Layered USD assets the way a studio pipeline builds them: a component asset (``kind =
component``, ``assetInfo``, ``defaultPrim``) whose departments (model, look, rig, anim) are
sublayers holding only their own opinions; variant sets switching between referenced layers;
override layers holding only ``over`` opinions for edits; what composes and what failed to;
flattening; importing one variant; a Hydra Storm lookdev render.
"""

from __future__ import annotations

import logging
import math
import os
import shutil
import tempfile
from collections.abc import Callable, Generator, Iterable, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any, cast

import bpy
import numpy as np
from mathutils import Vector
from pxr import Kind, Pcp, Sdf, Tf, Usd, UsdGeom, Vt

from ._result import returns

__all__ = (
    "DEPARTMENTS",
    "export_asset",
    "flatten",
    "import_variant",
    "inspect",
    "override_layer",
    "render_storm",
    "set_variant",
)

#: Departments, weakest first: each one's layer is stronger than the ones before it.
DEPARTMENTS: tuple[str, ...] = ("model", "look", "rig", "anim")

#: What Blender's USD exporter writes for each department.
_EXPORT: dict[str, dict[str, bool]] = {
    "model": {"export_materials": False, "export_armatures": False, "export_animation": False, "export_shapekeys": False},
    "look": {"export_materials": True, "export_armatures": False, "export_animation": False, "export_shapekeys": False},
    "rig": {"export_materials": False, "export_armatures": True, "export_animation": False, "export_shapekeys": True},
    "anim": {"export_materials": False, "export_armatures": True, "export_animation": True, "export_shapekeys": True},
    # A skinned variant: its objects with their materials and skinning, beside their armatures.
    "variant": {"export_materials": True, "export_armatures": True, "export_animation": False, "export_shapekeys": True},
}
_SCHEMAS = {"MaterialBindingAPI": "look", "SkelBindingAPI": "rig"}
_PRIM_TYPES = {"Material": "look", "Shader": "look", "NodeGraph": "look", "Skeleton": "rig", "SkelRoot": "rig",
               "SkelAnimation": "anim"}
_MAX_PRIMS = 5000
#: The mark ``agent.scene_scale.freeze_rigs`` leaves on frozen meshes and armatures.
_FROZEN = "agent_frozen"

_log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------------------------
# Helpers


def _objects(value: object, what: str) -> list[bpy.types.Object]:
    if isinstance(value, bpy.types.Collection):
        if not value.all_objects:
            raise ValueError(f"{what}: collection {value.name!r} has no objects")
        return list(value.all_objects)
    if isinstance(value, bpy.types.Object):
        return [value]
    if isinstance(value, (str, bytes)) or not isinstance(value, Iterable):
        raise TypeError(f"{what} must be objects or a collection, not {type(value).__name__}")
    out: list[bpy.types.Object] = []
    for item in value:
        if not isinstance(item, bpy.types.Object):
            raise TypeError(f"{what} must hold objects, not {type(item).__name__}")
        if item not in out:
            out.append(item)
    if not out:
        raise ValueError(f"{what} has no objects")
    return out


def _identifier(name: object, what: str) -> str:
    if not isinstance(name, str) or not name or Tf.MakeValidIdentifier(name) != name:
        suggestion = f" (say {Tf.MakeValidIdentifier(name)!r})" if isinstance(name, str) and name else ""
        raise ValueError(f"{what} must be a USD identifier (letters, digits, underscores, not starting with a "
                         f"digit), not {name!r}{suggestion}")
    return name


def _layer_objects(view_layer: bpy.types.ViewLayer) -> list[bpy.types.Object]:
    """The view layer's objects; removed objects show up as None until the layer syncs: skipped."""
    return [obj for obj in cast(Iterable[bpy.types.Object | None], view_layer.objects) if obj is not None]


@contextmanager
def _selected(objects: Sequence[bpy.types.Object]) -> Generator[None]:
    """Exactly ``objects`` selected (the exporter writes the selection), then the selection as before."""
    view_layer = bpy.context.view_layer
    before = [o for o in _layer_objects(view_layer) if o.select_get()]
    active = view_layer.objects.active
    shown: dict[bpy.types.Object, tuple[bool, bool, bool]] = {}
    try:
        for obj in before:
            obj.select_set(False)
        for obj in objects:
            if view_layer.objects.get(obj.name) is None:
                raise ValueError(f"{obj.name!r} is not in the current view layer")
            # Hidden or unselectable objects would silently stay unselected and out of the file.
            # Once only: an object listed twice would otherwise record the state just cleared.
            if obj not in shown:
                shown[obj] = (obj.hide_get(), obj.hide_select, obj.hide_viewport)
            obj.hide_set(False)
            obj.hide_select = False
            obj.hide_viewport = False
            obj.select_set(True)
            if not obj.select_get():
                raise ValueError(f"{obj.name!r} cannot be selected for the export (its collection is hidden or "
                                 "unselectable?)")
        yield
    finally:
        for obj in _layer_objects(view_layer):
            if obj.select_get():
                obj.select_set(False)
        for obj in before:
            obj.select_set(True)
        for obj, (hidden, unselectable, disabled) in shown.items():
            obj.hide_viewport = disabled
            obj.hide_set(hidden)
            obj.hide_select = unselectable
        view_layer.objects.active = active


@contextmanager
def _at_rest(enabled: bool) -> Generator[None]:
    """
    Every armature in its rest position while ``enabled``, then posed again. Geometry is written
    as the skeleton binds it: a mesh exported in a pose of the moment (a walk's first frame) would
    be deformed a second time by the skin, and the anim layer's poses would mangle it.
    """
    posed = [a for a in bpy.data.armatures if a.library is None and a.pose_position == 'POSE'] if enabled else []
    try:
        for data in posed:
            data.pose_position = 'REST'
        if posed:
            bpy.context.view_layer.update()
        yield
    finally:
        for data in posed:
            data.pose_position = 'POSE'
        if posed:
            bpy.context.view_layer.update()


def _export(objects: Sequence[bpy.types.Object], path: Path, root: str, department: str, *,
            materials: bool | None = None) -> None:
    """Blender's USD export of ``objects`` under prim ``root`` with ``department``'s settings
    (armatures at rest for every department but anim)."""
    options = _EXPORT[department]
    with _at_rest(department != "anim"), _selected(objects):
        result: object = bpy.ops.wm.usd_export(
            filepath=str(path), selected_objects_only=True, root_prim_path=root, export_custom_properties=True,
            author_blender_name=True, relative_paths=True,
            export_materials=options["export_materials"] if materials is None else materials,
            export_armatures=options["export_armatures"], export_animation=options["export_animation"],
            export_shapekeys=options["export_shapekeys"])
    if result != {'FINISHED'} or not path.is_file():
        raise RuntimeError(f"Blender's USD exporter did not write {path.name!r} ({result})")


def _open(path: str | Path) -> Usd.Stage:
    """A stage for ``path``, its layers read again from disk (a layer still in memory from an
    earlier open would otherwise hide a rewritten file)."""
    file = Path(bpy.path.abspath(str(path)))
    if not file.is_file():
        raise ValueError(f"no USD file at {str(file)!r}")
    try:
        stage = Usd.Stage.Open(str(file))
    except Tf.ErrorException as ex:
        raise ValueError(f"USD cannot open {str(file)!r}: {str(ex).strip()}") from ex
    if stage is None:
        raise ValueError(f"USD cannot open {str(file)!r}")
    stage.Reload()
    return stage


def _deforming_armatures(obj: bpy.types.Object) -> list[bpy.types.Object]:
    """The armatures ``obj``'s Armature modifiers deform it with."""
    return [m.object for m in obj.modifiers if isinstance(m, bpy.types.ArmatureModifier) and m.object is not None]


def _under(obj: bpy.types.Object, ancestor: bpy.types.Object) -> bool:
    """Whether ``ancestor`` is ``obj``'s parent, or its parent's, and so on."""
    parent = obj.parent
    while parent is not None:
        if parent == ancestor:
            return True
        parent = parent.parent
    return False


def _composed(layers: Sequence[Path]) -> Usd.Stage:
    """A stage composing ``layers`` (strongest first) as sublayers of an anonymous root."""
    root = Sdf.Layer.CreateAnonymous(".usda")
    root.subLayerPaths = [str(p) for p in layers]
    return Usd.Stage.Open(root)


def _value_differs(a: object, b: object) -> bool:
    if a is None or b is None:
        return (a is None) != (b is None)
    if isinstance(a, str) or isinstance(b, str):
        return str(a) != str(b)  # before the numbers: "1" and "1.0" are different strings
    try:
        x = np.asarray(a, dtype=np.float64)
        y = np.asarray(b, dtype=np.float64)
    except (TypeError, ValueError):
        pass
    else:
        return x.shape != y.shape or not np.allclose(x, y, rtol=1e-6, atol=1e-6, equal_nan=True)
    try:
        return list(cast(Iterable[object], a)) != list(cast(Iterable[object], b))
    except TypeError:
        return a != b


def _attribute_differs(edited: Usd.Attribute, base: Usd.Attribute) -> bool:
    if not base or not base.HasAuthoredValue():
        return True
    times, base_times = list(edited.GetTimeSamples()), list(base.GetTimeSamples())
    if len(times) > 1 or len(base_times) > 1:
        return times != base_times or any(_value_differs(edited.Get(t), base.Get(t)) for t in times)
    earliest = Usd.TimeCode.EarliestTime()
    return _value_differs(edited.Get(earliest), base.Get(earliest))


def _department_of(prim_type: str, name: str, samples: int) -> str:
    """The department an opinion (a property ``name`` of a prim of ``prim_type``) belongs to."""
    if samples > 0 or name == "skel:animationSource" or prim_type == "SkelAnimation":
        return "anim"
    if name.startswith(("primvars:skel:", "skel:")):
        return "rig"
    if name.startswith("material:binding"):
        return "look"
    return _PRIM_TYPES.get(prim_type, "model")


def _diff(base: Usd.Stage, edited_layer: Sdf.Layer, out: Sdf.Layer, keep: Callable[[str], bool]) -> int:
    """
    Author in ``out`` what ``edited_layer`` says differently from the composed ``base``, as
    ``over`` opinions, for the departments ``keep`` accepts: prim types, applied schemas,
    attribute values (with their time samples) and relationship targets. Prims ``base`` lacks
    are copied whole (as defined). A connection or relationship the base has and the edit drops
    is authored as an explicit empty list, so it goes. Removed prims and removed applied schemas
    are not expressed. Returns the number of prims touched.
    """
    edited = Usd.Stage.Open(edited_layer)
    touched = 0
    copied: list[Sdf.Path] = []

    def over(path: Sdf.Path) -> Sdf.PrimSpec:
        """The ``over`` for ``path`` in ``out``, made the first time."""
        nonlocal touched
        spec = out.GetPrimAtPath(path)
        if spec is None:
            spec = Sdf.CreatePrimInLayer(out, path)
            touched += 1
        return spec

    for prim in Usd.PrimRange.Stage(edited, Usd.PrimAllPrimsPredicate):
        path = prim.GetPath()
        if any(path.HasPrefix(root) for root in copied):
            continue
        base_prim = base.GetPrimAtPath(path)
        if not base_prim or not base_prim.IsDefined():
            if prim.IsDefined():
                parent = path.GetParentPath()
                if parent != Sdf.Path.absoluteRootPath:
                    _ = Sdf.CreatePrimInLayer(out, parent)
                if not Sdf.CopySpec(edited_layer, path, out, path):
                    raise RuntimeError(f"could not copy {path} into the layer")
                copied.append(path)
                touched += 1
            continue
        prim_type, base_type = str(prim.GetTypeName()), str(base_prim.GetTypeName())
        owner, base_owner = _PRIM_TYPES.get(prim_type, "model"), _PRIM_TYPES.get(base_type, "model")
        # A type another department gave the prim (the rig's SkelRoot over the model's Xform) stays.
        if prim_type and prim_type != base_type and keep(owner) and base_owner in ("model", owner):
            over(path).typeName = prim_type
        base_schemas = set(base_prim.GetAppliedSchemas())
        added = [s for s in prim.GetAppliedSchemas() if s not in base_schemas and keep(_SCHEMAS.get(s, "model"))]
        if added:
            over(path).SetInfo("apiSchemas", Sdf.TokenListOp.Create(prependedItems=added))
        for attr in prim.GetAttributes():
            has_value, has_links = attr.HasAuthoredValue(), attr.HasAuthoredConnections()
            if not has_value and not has_links:
                continue
            name = attr.GetName()
            if not keep(_department_of(prim_type, name, attr.GetNumTimeSamples())):
                continue
            base_attr = base_prim.GetAttribute(name)
            base_links = list(base_attr.GetConnections()) if base_attr else []
            links_differ = has_links and base_links != list(attr.GetConnections())
            links_dropped = bool(base_links) and not has_links
            if not links_differ and not links_dropped and not (has_value and _attribute_differs(attr, base_attr)):
                continue
            _ = over(path)
            if not Sdf.CopySpec(edited_layer, attr.GetPath(), out, attr.GetPath()):
                raise RuntimeError(f"could not copy {attr.GetPath()} into the layer")
            if links_dropped:  # the base's connection would still win over the value
                out.GetAttributeAtPath(attr.GetPath()).connectionPathList.ClearEditsAndMakeExplicit()
        for rel in prim.GetRelationships():
            if not rel.HasAuthoredTargets():
                continue
            name = rel.GetName()
            if not keep(_department_of(prim_type, name, 0)):
                continue
            base_rel = base_prim.GetRelationship(name)
            if base_rel and list(base_rel.GetTargets()) == list(rel.GetTargets()):
                continue
            _ = over(path)
            if not Sdf.CopySpec(edited_layer, rel.GetPath(), out, rel.GetPath()):
                raise RuntimeError(f"could not copy {rel.GetPath()} into the layer")
        for base_rel in base_prim.GetRelationships():
            name = base_rel.GetName()
            rel = prim.GetRelationship(name)
            if (not base_rel.GetTargets() or (rel and rel.HasAuthoredTargets())
                    or not keep(_department_of(prim_type, name, 0))):
                continue
            spec = over(path)  # the edit dropped the targets (a material unassigned, a skeleton unbound)
            rel_spec = spec.relationships.get(name) or Sdf.RelationshipSpec(spec, name, custom=False)
            rel_spec.targetPathList.ClearEditsAndMakeExplicit()
    return touched


def _timing(layer: Sdf.Layer, *, animated: bool) -> None:
    """The scene's frame rate (and, for ``animated``, its frame range) on ``layer``. USD scales a
    sublayer whose rate differs from the root layer's, so every layer that holds time samples
    states the same rate as the asset."""
    scene = bpy.context.scene
    fps = scene.render.fps / scene.render.fps_base
    layer.timeCodesPerSecond = fps
    layer.framesPerSecond = fps
    if animated:
        layer.startTimeCode, layer.endTimeCode = float(scene.frame_start), float(scene.frame_end)


def _staged(folder: Path) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix=".agent_usd_", dir=folder))


def _previous_layers(asset: Path, name: str) -> set[str]:
    """The layer files (in its folder, named for the asset) an earlier export at ``asset`` uses:
    its sublayers and the layers its variants reference."""
    if not asset.is_file():
        return set()
    try:
        layer = Sdf.Layer.OpenAsAnonymous(str(asset))
    except Tf.ErrorException:
        return set()
    if layer is None:
        return set()
    found: list[str] = list(layer.subLayerPaths)
    prim = layer.GetPrimAtPath(f"/{name}")
    if prim is not None:
        for variant_set in prim.variantSets.values():
            for variant in variant_set.variants.values():
                references = variant.primSpec.referenceList
                for items in (references.prependedItems, references.appendedItems, references.explicitItems):
                    found += [str(reference.assetPath) for reference in items]
    bare = {item.removeprefix("./") for item in found}
    return {item for item in bare if item.startswith(f"{name}_") and Path(item).name == item}


def _publish(staging: Path, folder: Path, last: str) -> None:
    """Move what ``staging`` holds into ``folder``, ``last`` (the asset file) last; folders (the
    exporter's ``textures``) are merged."""
    for item in sorted(staging.iterdir(), key=lambda p: (p.name == last, p.name)):
        target = folder / item.name
        if item.is_dir():
            _ = shutil.copytree(item, target, dirs_exist_ok=True)
        else:
            os.replace(item, target)


# ---------------------------------------------------------------------------------------------
# Assets


def export_asset(
    name: str,
    out_dir: str,
    *,
    departments: Mapping[str, Sequence[bpy.types.Object] | bpy.types.Collection],
    variants: Mapping[str, Mapping[str, Sequence[bpy.types.Object] | bpy.types.Collection]] | None = None,
    default_variants: Mapping[str, str] | None = None,
) -> Path:
    """
    Write a layered USD component asset into ``out_dir``:

    - ``<name>.usda``, the asset: prim ``/<name>`` (``defaultPrim``, ``kind = component``,
      ``assetInfo`` with identifier, name and version), its department layers as sublayers,
      strongest first (anim, rig, look, model), and a variant set per ``variants`` entry whose
      variants each reference their own layer;
    - ``<name>_model.usda``: Blender's USD export of the model department's objects (geometry,
      transforms; no materials, skeletons or animation), with armatures in their rest position,
      as skinning binds the geometry (so are the look and rig layers and the variants);
    - ``<name>_look.usda``, ``_rig.usda``, ``_anim.usda``: each department's export reduced to its
      own opinions over the layers below it (look: materials and their bindings; rig: skeletons,
      skinning; anim: animated values and skeletal animation, over the scene's frame range);
    - ``<name>_<set>_<variant>.usda``: each variant's objects with their materials, and with
      their skinning when an armature of the rig department deforms them (an outfit, whose layer
      keeps only what it adds over the model, look and rig layers): such an object must be
      parented under its armature, as ``agent.skin.bind`` and
      ``agent.garment.bind_to_avatar`` leave it, so USD finds the skeleton's SkelRoot above it.

    Every layer puts its prims under ``/<name>``. Objects hidden from renders are left out (as
    Blender's USD exporter does). Files are written to a staging folder and moved into
    ``out_dir`` once all are written, the asset file last; layers an earlier export of the asset
    used and this one does not are removed. The anim department needs the rig department: its
    layer holds animation only.

    :param departments: ``model`` (required), ``look``, ``rig``, ``anim`` to objects or a collection.
    :param variants: Variant set name to variant name to objects or a collection.
    :param default_variants: Variant set to the selection it starts with (default: its first).
    :return: The asset's path.
    """
    name = _identifier(name, "name")
    if not isinstance(out_dir, str) or not out_dir.strip():  # pyright: ignore[reportUnnecessaryIsInstance] (MCP callers send any JSON type)
        raise ValueError(f"out_dir must name a folder, not {out_dir!r}")
    if not isinstance(cast(object, departments), Mapping):  # MCP callers send any JSON type
        raise TypeError(f"departments must map department names to objects, not {type(departments).__name__}")
    for key in departments:
        if key not in DEPARTMENTS:
            raise ValueError(f"unknown department {key!r}; departments: {', '.join(DEPARTMENTS)}")
    if "model" not in departments:
        raise ValueError("an asset needs the model department")
    if "anim" in departments and "rig" not in departments:
        # The anim layer keeps animation only: without a rig layer nothing binds the mesh to the skeleton.
        raise ValueError("the anim department needs the rig department (the skeleton and skinning it animates)")
    for what, value in (("variants", variants), ("default_variants", default_variants)):
        if value is not None and not isinstance(cast(object, value), Mapping):  # MCP callers send any JSON type
            raise TypeError(f"{what} must be a mapping, not {type(value).__name__}")
    chosen = {key: _objects(value, f"department {key!r}") for key, value in departments.items()}
    sets: dict[str, dict[str, list[bpy.types.Object]]] = {}
    files = {f"{name}_{d}.usda" for d in chosen}
    for set_name, options in (variants or {}).items():
        _ = _identifier(set_name, "a variant set name")
        if not isinstance(options, Mapping) or not options:  # pyright: ignore[reportUnnecessaryIsInstance] (MCP callers send any JSON type)
            raise ValueError(f"variant set {set_name!r} must map variant names to objects")
        sets[set_name] = {_identifier(v, f"a variant of {set_name!r}"): _objects(objs, f"variant {set_name}={v}")
                          for v, objs in options.items()}
        for variant in sets[set_name]:
            file = f"{name}_{set_name}_{variant}.usda"
            if file in files:
                raise ValueError(f"variant {set_name}={variant} would write {file!r}, which another layer of the "
                                 "asset writes: rename the set or the variant")
            files.add(file)
        for objs in sets[set_name].values():
            shared = [o.name for o in objs if o in chosen["model"]]
            if shared:
                raise ValueError(f"{', '.join(shared)} cannot be both in the model and in variant set {set_name!r}")
    selections: dict[str, str] = {}
    for set_name, picks in sets.items():
        pick = cast(object, (default_variants or {}).get(set_name, next(iter(picks))))
        if not isinstance(pick, str):
            raise TypeError(f"default variant of {set_name!r} must be a variant name, not {pick!r}")
        if pick not in picks:
            raise ValueError(f"default variant {pick!r} is not one of {set_name!r}'s ({', '.join(picks)})")
        selections[set_name] = pick
    unknown = set(default_variants or {}) - set(sets)
    if unknown:
        raise ValueError(f"default_variants names unknown variant sets: {', '.join(sorted(unknown))}")
    everything = [*(o for objs in chosen.values() for o in objs),
                  *(o for picks in sets.values() for objs in picks.values() for o in objs)]
    rigged = set(chosen.get("rig", ()))
    skinned: dict[tuple[str, str], list[bpy.types.Object]] = {}
    for set_name, picks in sets.items():
        for variant, objs in picks.items():
            for obj in objs:
                for armature in _deforming_armatures(obj):
                    if armature not in rigged:
                        raise ValueError(f"variant {set_name}={variant}: {obj.name!r} is deformed by {armature.name!r}, "
                                         "which the rig department does not hold")
                    if not _under(obj, armature):
                        raise ValueError(f"variant {set_name}={variant}: parent {obj.name!r} to {armature.name!r} "
                                         "(as agent.skin.bind does), so USD finds the skeleton above it")
                    rigs = skinned.setdefault((set_name, variant), [])
                    if armature not in rigs:
                        rigs.append(armature)
    frozen = sorted({o.name for o in everything if _FROZEN in o})
    if frozen:
        raise ValueError(f"frozen by agent.scene_scale.freeze_rigs: {', '.join(frozen)}; a frozen mesh holds a "
                         "pose the skin would deform again: thaw_rigs first")

    folder = Path(bpy.path.abspath(out_dir))
    staging = _staged(folder)
    root = f"/{name}"
    try:
        written: list[Path] = []  # weakest first
        for department in DEPARTMENTS:
            if department not in chosen:
                continue
            layer_path = staging / f"{name}_{department}.usda"
            if department == "model":
                _export(chosen[department], layer_path, root, department)
            else:
                # Exported beside the layers, so relative paths (textures) the diff copies still hold.
                raw = staging / f".{name}_{department}_full.usdc"
                _export(chosen[department], raw, root, department)
                out = Sdf.Layer.CreateAnonymous(".usda")
                out.defaultPrim = name
                _ = _diff(_composed(written[::-1]), Sdf.Layer.FindOrOpen(str(raw)), out,
                          lambda d, wanted=department: d == wanted)
                out.customLayerData = {"agent": {"department": department}}
                _timing(out, animated=department == "anim")
                if not out.Export(str(layer_path)):
                    raise RuntimeError(f"could not write {layer_path.name!r}")
                raw.unlink()
            written.append(layer_path)
        # What the variants' outfits are compared with: the asset at rest, as they are exported.
        anim_layer = staging / f"{name}_anim.usda"
        below = _composed([p for p in written[::-1] if p != anim_layer]) if skinned else None
        for set_name, picks in sets.items():
            for variant, objs in picks.items():
                layer_path = staging / f"{name}_{set_name}_{variant}.usda"
                rigs = skinned.get((set_name, variant))
                if not rigs or below is None:
                    _export(objs, layer_path, root, "look")
                    continue
                # Exported with the armatures (so the skinning is written), then reduced to what
                # the variant adds: the skeleton itself is the rig layer's.
                raw = staging / f".{name}_{set_name}_{variant}_full.usdc"
                _export([*objs, *rigs], raw, root, "variant")
                out = Sdf.Layer.CreateAnonymous(".usda")
                out.defaultPrim = name
                _ = _diff(below, Sdf.Layer.FindOrOpen(str(raw)), out, lambda d: d != "anim")
                if not out.Export(str(layer_path)):
                    raise RuntimeError(f"could not write {layer_path.name!r}")
                raw.unlink()
        model = Sdf.Layer.FindOrOpen(str(written[0]))
        layer = Sdf.Layer.CreateNew(str(staging / f"{name}.usda"))
        layer.subLayerPaths = [f"./{p.name}" for p in written[::-1]]
        stage = Usd.Stage.Open(layer)
        UsdGeom.SetStageUpAxis(stage, UsdGeom.GetStageUpAxis(Usd.Stage.Open(model)))
        UsdGeom.SetStageMetersPerUnit(stage, UsdGeom.GetStageMetersPerUnit(Usd.Stage.Open(model)))
        prim = stage.OverridePrim(root)
        prim.SetSpecifier(Sdf.SpecifierDef)  # typeless: the type comes from the departments (Xform, SkelRoot)
        stage.SetDefaultPrim(prim)
        model_api = Usd.ModelAPI(prim)
        model_api.SetKind(Kind.Tokens.component)
        model_api.SetAssetInfo({"identifier": Sdf.AssetPath(f"./{name}.usda"), "name": name, "version": "1"})
        for set_name, picks in sets.items():
            variant_set = prim.GetVariantSets().AddVariantSet(set_name)
            for variant in picks:
                _ = variant_set.AddVariant(variant)
                _ = variant_set.SetVariantSelection(variant)
                with variant_set.GetVariantEditContext():
                    _ = prim.GetReferences().AddReference(f"./{name}_{set_name}_{variant}.usda", Sdf.Path(root))
            _ = variant_set.SetVariantSelection(selections[set_name])
        _timing(layer, animated="anim" in chosen)
        layer.customLayerData = {"agent": {"departments": Vt.StringArray([p.stem.rsplit("_", 1)[1] for p in written[::-1]])}}
        if not layer.Save():
            raise RuntimeError(f"could not save {name}.usda")
        stale = _previous_layers(folder / f"{name}.usda", name) - files
        _publish(staging, folder, f"{name}.usda")
        for file in stale:  # layers an earlier export of the asset wrote and this one does not
            (folder / file).unlink(missing_ok=True)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    return folder / f"{name}.usda"


def override_layer(base_path: str, edited_objects: Sequence[bpy.types.Object], out_path: str, *,
                   department: str) -> Path:
    """
    Write ``out_path``: a layer of ``over`` opinions holding what ``edited_objects`` now say
    differently from the asset at ``base_path`` as composed, for ``department``: model (prim
    types, transforms and other attribute values, visibility: an object hidden from renders is
    made invisible), look (material bindings and material values), rig (skeletons, skinning) or
    anim (animated values over the scene's frame range). Values within 1e-6 of the base are left
    out; so is everything the base already says. Prims the base lacks (a new material, say) are
    copied whole. A material unassigned, a texture unlinked or a skeleton unbound is authored as
    an explicit empty relationship or connection, so it goes; deleted objects are not expressed
    (deactivate their prims). Put the layer above the asset's (a sublayer of a shot, or the
    asset's strongest sublayer) to apply it.

    :return: The layer's path.
    """
    if department not in DEPARTMENTS:
        raise ValueError(f"department must be one of {', '.join(DEPARTMENTS)}, not {department!r}")
    objects = _objects(edited_objects, "edited_objects")
    if not isinstance(out_path, str) or not out_path.lower().endswith((".usda", ".usd", ".usdc")):  # pyright: ignore[reportUnnecessaryIsInstance] (MCP callers send any JSON type)
        raise ValueError(f"out_path must name a .usda, .usdc or .usd file, not {out_path!r}")
    base = _open(base_path)
    default = base.GetDefaultPrim()
    if not default:
        raise ValueError(f"{base_path!r} has no defaultPrim to put the edits under")
    root = str(default.GetPath())
    target = Path(bpy.path.abspath(out_path))
    target.parent.mkdir(parents=True, exist_ok=True)
    # Exported beside the layer, so relative paths (textures) the diff copies still hold.
    raw = target.parent / f".{target.stem}_edited.usdc"
    # Hidden objects are exported (to find their prims) and made invisible instead.
    hidden = [o for o in objects if o.hide_render]
    out = Sdf.Layer.CreateAnonymous(".usda")
    edited_layer: Any = None
    edited: Any = None
    try:
        for obj in hidden:
            obj.hide_render = False
        _export(objects, raw, root, department)
        edited_layer = Sdf.Layer.FindOrOpen(str(raw))
        _ = edited_layer.Reload()  # a file of that name read before is stale
        _ = _diff(base, edited_layer, out, lambda d: d == department)
        if department == "model":
            edited = Usd.Stage.Open(edited_layer)
            prims = {str(p.GetAttribute("userProperties:blender:object_name").Get()): p.GetPath()
                     for p in edited.Traverse() if p.HasAttribute("userProperties:blender:object_name")}
            for obj in objects:
                path = prims.get(obj.name)
                if path is None:
                    continue
                want = UsdGeom.Tokens.invisible if obj in hidden else UsdGeom.Tokens.inherited
                base_prim = base.GetPrimAtPath(path)
                current = UsdGeom.Imageable(base_prim).GetVisibilityAttr().Get() if base_prim else None
                if (current or UsdGeom.Tokens.inherited) != want:
                    spec = Sdf.CreatePrimInLayer(out, path)
                    attr = spec.attributes.get("visibility") or Sdf.AttributeSpec(
                        spec, "visibility", Sdf.ValueTypeNames.Token)
                    attr.default = want
    finally:
        for obj in hidden:
            obj.hide_render = True
        edited_layer = edited = None  # let go of the file: Windows deletes none that is open
        raw.unlink(missing_ok=True)
    out.defaultPrim = default.GetName()
    _timing(out, animated=department == "anim")
    out.customLayerData = {"agent": {"department": department, "base": os.path.relpath(
        Path(bpy.path.abspath(base_path)), target.parent).replace(os.sep, "/")}}
    if not out.Export(str(target)):
        raise RuntimeError(f"could not write {str(target)!r}")
    existing = Sdf.Layer.Find(str(target))
    if existing is not None:
        _ = existing.Reload()
    return target


# ---------------------------------------------------------------------------------------------
# Composition


@returns("path", "default_prim", "up_axis", "meters_per_unit", "layer_stack", "layers", "prims",
          "prim_count", "truncated", "variant_sets", "references", "payloads", "errors",
          nested={"prims": ("path", "type", "specifier", "kind", "active"), "variant_sets": ("*",),
                  "references": ("prim", "layer", "target", "via_variant"),
                  "payloads": ("prim", "layer", "target", "via_variant")})
def inspect(path: str) -> dict[str, Any]:
    """
    What the USD file at ``path`` composes: ``default_prim``, ``up_axis``, ``meters_per_unit``,
    ``layer_stack`` (root and sublayers, strongest first), ``layers`` (every layer used,
    referenced ones too), ``prims`` (path, type, specifier, kind, active; at most 5000, then
    ``truncated``), ``prim_count`` (how many ``prims`` lists), ``variant_sets`` (prim to set to its variants and selection),
    ``references`` and ``payloads`` (prim, layer, target prim, whether a variant brings it), and
    ``errors``: composition errors (missing layers, bad targets...).
    """
    stage = _open(path)
    prims: list[dict[str, Any]] = []
    variant_sets: dict[str, dict[str, Any]] = {}
    arcs: dict[str, list[dict[str, Any]]] = {"references": [], "payloads": []}
    truncated = False
    for prim in Usd.PrimRange.Stage(stage, Usd.PrimAllPrimsPredicate):
        if len(prims) >= _MAX_PRIMS:
            truncated = True
            break
        prim_path = str(prim.GetPath())
        prims.append({"path": prim_path, "type": str(prim.GetTypeName()),
                      "specifier": {Sdf.SpecifierDef: "def", Sdf.SpecifierOver: "over"}.get(prim.GetSpecifier(),
                                                                                             "class"),
                      "kind": str(Usd.ModelAPI(prim).GetKind() or ""), "active": bool(prim.IsActive())})
        names = prim.GetVariantSets().GetNames()
        if names:
            variant_sets[prim_path] = {
                n: {"variants": list(prim.GetVariantSet(n).GetVariantNames()),
                    "selection": prim.GetVariantSet(n).GetVariantSelection()} for n in names}
        for arc in Usd.PrimCompositionQuery(prim).GetCompositionArcs():
            kind = arc.GetArcType()
            if arc.IsAncestral() or kind not in (Pcp.ArcTypeReference, Pcp.ArcTypePayload):
                continue
            layer = arc.GetTargetLayer()
            arcs["references" if kind == Pcp.ArcTypeReference else "payloads"].append({
                "prim": prim_path, "layer": layer.identifier if layer else None,
                "target": str(arc.GetTargetPrimPath()),
                "via_variant": "{" in str(arc.GetIntroducingPrimPath())})
    default = stage.GetDefaultPrim()
    return {
        "path": str(Path(bpy.path.abspath(path))),
        "default_prim": str(default.GetPath()) if default else None,
        "up_axis": str(UsdGeom.GetStageUpAxis(stage)),
        "meters_per_unit": float(UsdGeom.GetStageMetersPerUnit(stage)),
        "layer_stack": [layer.identifier for layer in stage.GetLayerStack(includeSessionLayers=False)],
        "layers": sorted(layer.identifier for layer in stage.GetUsedLayers(includeClipLayers=False)
                         if not layer.anonymous),
        "prims": prims,
        "prim_count": len(prims),
        "truncated": truncated,
        "variant_sets": variant_sets,
        "references": arcs["references"],
        "payloads": arcs["payloads"],
        "errors": [str(error) for error in stage.GetCompositionErrors()],
    }


def _variant_set(stage: Usd.Stage, prim: str | None, variant_set: str, selection: str) -> Usd.VariantSet:
    for what, value in (("prim", prim), ("variant_set", variant_set), ("selection", selection)):
        if not isinstance(cast(object, value), str) and not (what == "prim" and value is None):  # MCP callers
            raise TypeError(f"{what} must be a string, not {value!r}")
    if prim and not Sdf.Path.IsValidPathString(prim):
        raise ValueError(f"prim must be a prim path such as '/Crate', not {prim!r}")
    target = stage.GetPrimAtPath(prim) if prim else stage.GetDefaultPrim()
    if not target:
        raise ValueError(f"no prim {prim!r}" if prim else "the file has no defaultPrim: name the prim")
    names = list(target.GetVariantSets().GetNames())
    if variant_set not in names:
        raise ValueError(f"{target.GetPath()} has no variant set {variant_set!r}; sets: {', '.join(names) or 'none'}")
    chosen = target.GetVariantSet(variant_set)
    options = list(chosen.GetVariantNames())
    if selection not in options:
        raise ValueError(f"variant set {variant_set!r} has no variant {selection!r}; variants: {', '.join(options)}")
    return chosen


def set_variant(path: str, prim: str | None, variant_set: str, selection: str, *, out: str | None = None) -> Path:
    """
    Select ``selection`` in ``variant_set`` on ``prim`` (default: the defaultPrim) in the file at
    ``path``, or in a copy of it at ``out`` (beside it, so its relative paths still hold).

    :return: The path written.
    """
    stage = _open(path)
    source = Path(bpy.path.abspath(path))
    target = source
    if out is not None:
        target = Path(bpy.path.abspath(out))
        if target.parent.resolve() != source.parent.resolve():
            raise ValueError(f"out must be in the same folder as {source.name!r}, so its relative paths still hold")
    chosen = _variant_set(stage, prim, variant_set, selection)
    layer = stage.GetRootLayer()
    stage.SetEditTarget(layer)
    _ = chosen.SetVariantSelection(selection)
    if target.resolve() == source.resolve():
        if not layer.Save():
            raise RuntimeError(f"could not save {str(source)!r}")
    else:
        if not layer.Export(str(target)):
            raise RuntimeError(f"could not write {str(target)!r}")
        _ = layer.Reload()  # the source file stays as it was
    return target


def flatten(path: str, out: str) -> Path:
    """Write the composed stage at ``path`` as one flattened layer at ``out``."""
    stage = _open(path)
    target = Path(bpy.path.abspath(out))
    target.parent.mkdir(parents=True, exist_ok=True)
    if not stage.Export(str(target)):
        raise RuntimeError(f"could not write {str(target)!r}")
    return target


def import_variant(path: str, selections: Mapping[str, str], *, prim: str | None = None) -> list[bpy.types.Object]:
    """
    Import the asset at ``path`` into the scene with ``selections`` (variant set to variant, on
    ``prim``, default the defaultPrim) made in a session layer: the file is not changed.

    :return: The objects made.
    """
    if not isinstance(cast(object, selections), Mapping):  # MCP callers send any JSON type
        raise TypeError(f"selections must map variant sets to variants, not {type(selections).__name__}")
    stage = _open(path)
    stage.SetEditTarget(stage.GetSessionLayer())
    for set_name, selection in selections.items():
        _ = _variant_set(stage, prim, set_name, selection).SetVariantSelection(selection)
    before = set(bpy.data.objects)
    with tempfile.TemporaryDirectory(prefix="agent_usd_") as scratch:
        flat = Path(scratch) / "variant.usdc"
        if not stage.Export(str(flat)):
            raise RuntimeError("could not flatten the stage")
        result = bpy.ops.wm.usd_import(filepath=str(flat), import_materials=True)
    if result != {'FINISHED'}:
        raise RuntimeError(f"Blender's USD importer did not finish ({result})")
    return [obj for obj in bpy.data.objects if obj not in before]


# ---------------------------------------------------------------------------------------------
# Lookdev

_NOT_SCRATCH = ("window_managers", "workspaces", "screens", "libraries")


def _all_ids() -> set[bpy.types.ID]:
    """Every data-block in the file (to remove what a scratch import made, whatever its type)."""
    found: set[bpy.types.ID] = set()
    for name in dir(bpy.data):
        if name.startswith("_") or name in _NOT_SCRATCH:
            continue
        value = cast(object, getattr(bpy.data, name, None))
        if isinstance(value, bpy.types.bpy_prop_collection):
            found.update(i for i in cast(Iterable[object], value) if isinstance(i, bpy.types.ID))
    return found


def _frame(scene: bpy.types.Scene, meshes: Sequence[bpy.types.Object]) -> bpy.types.Object:
    """A camera looking at ``meshes`` from the front right, above, filling the frame."""
    corners = [o.matrix_world @ Vector(c) for o in meshes for c in o.bound_box]
    low = Vector((min(c.x for c in corners), min(c.y for c in corners), min(c.z for c in corners)))
    high = Vector((max(c.x for c in corners), max(c.y for c in corners), max(c.z for c in corners)))
    centre, radius = (low + high) * 0.5, max((high - low).length * 0.5, 1e-3)
    data = bpy.data.cameras.new("agent_storm_camera")
    camera = bpy.data.objects.new("agent_storm_camera", data)
    scene.collection.objects.link(camera)
    direction = Vector((0.6, -1.0, 0.45)).normalized()
    distance = radius / math.sin(data.angle * 0.5) * 1.05
    camera.location = centre + direction * distance
    camera.rotation_euler = (-direction).to_track_quat('-Z', 'Y').to_euler()
    data.clip_start, data.clip_end = distance * 0.01, distance + radius * 4.0
    return camera


def _blank(path: Path) -> bool:
    """Whether the image at ``path`` is one flat colour (within its dither), as when a render engine did not start."""
    image = bpy.data.images.load(str(path))
    try:
        pixels = np.zeros(len(image.pixels), dtype=np.float32)
        image.pixels.foreach_get(pixels)
        channels = max(image.channels, 1)
    finally:
        bpy.data.images.remove(image)
    return not len(pixels) or float(np.ptp(pixels.reshape(-1, channels), axis=0).max()) < 2.5 / 255.0


def render_storm(path: str, out_png: str, *, camera: str | None = None, size: int = 512) -> Path | None:
    """
    Render the USD file at ``path`` with Hydra Storm (the ``hydra_storm`` add-on, enabled if
    need be) to ``out_png``: the stage is imported into a scratch scene, seen through the camera
    named ``camera`` or one framing every mesh from the front right, lit by its own lights or a
    sun. The scratch scene and everything imported are removed afterwards, and the add-on is
    disabled again if this call enabled it. An existing ``out_png`` is removed first.

    Storm draws with the GPU. Blender in background mode still gets an offscreen GPU context where
    a GPU and its driver are present (as on a Linux workstation, where this was checked); where
    there is none, the render fails: the function then logs why (logger ``agent.usd``) and returns
    None.

    :param size: The image's side in pixels, 16 to 4096.
    :return: The PNG's path, or None (with the reason logged) when Storm could not render.
    """
    if not isinstance(size, int) or isinstance(size, bool) or not 16 <= size <= 4096:  # pyright: ignore[reportUnnecessaryIsInstance] (MCP callers send any JSON type)
        raise ValueError(f"size must be an int from 16 to 4096, not {size!r}")
    if not isinstance(out_png, str) or not out_png.lower().endswith(".png"):  # pyright: ignore[reportUnnecessaryIsInstance] (MCP callers send any JSON type)
        raise ValueError(f"out_png must name a .png file, not {out_png!r}")
    source = Path(bpy.path.abspath(path))
    if not source.is_file():
        raise ValueError(f"no USD file at {str(source)!r}")
    if camera is not None and not isinstance(cast(object, camera), str):  # MCP callers send any JSON type
        raise TypeError(f"camera must be a camera's name, not {camera!r}")
    import addon_utils

    enabled_here = not addon_utils.check("hydra_storm")[1]
    if enabled_here and addon_utils.enable("hydra_storm", default_set=False) is None:
        _log.warning("render_storm: the hydra_storm add-on would not enable (its error is in the console)")
        return None
    target = Path(bpy.path.abspath(out_png))
    target.parent.mkdir(parents=True, exist_ok=True)
    target.unlink(missing_ok=True)  # an earlier image must not pass for this render
    before = _all_ids()
    scene = bpy.data.scenes.new("agent_storm")
    try:
        view_layer = scene.view_layers[0]
        with bpy.context.temp_override(scene=scene, view_layer=view_layer):
            result = bpy.ops.wm.usd_import(filepath=str(source), import_materials=True)
        if result != {'FINISHED'}:
            _log.warning("render_storm: Blender's USD importer did not finish (%s)", result)
            return None
        view_layer.update()  # world matrices for the framing
        meshes = [o for o in scene.objects if o.type == 'MESH']
        if not meshes:
            raise ValueError(f"{source.name!r} has no meshes to render")
        if camera is not None:
            found = next((o for o in scene.objects if o.type == 'CAMERA' and o.name == camera), None)
            if found is None:
                names = [o.name for o in scene.objects if o.type == 'CAMERA']
                raise ValueError(f"no camera {camera!r} in {source.name!r}; cameras: {', '.join(names) or 'none'}")
            scene.camera = found
        else:
            scene.camera = _frame(scene, meshes)
        if not any(o.type == 'LIGHT' for o in scene.objects):
            sun = bpy.data.objects.new("agent_storm_sun", bpy.data.lights.new("agent_storm_sun", 'SUN'))
            sun.rotation_euler = (0.8, 0.2, 0.6)
            scene.collection.objects.link(sun)
        try:
            scene.render.engine = 'HYDRA_STORM'  # pyright: ignore[reportAttributeAccessIssue] (an add-on's engine: not in the stub's list)
        except TypeError as ex:
            _log.warning("render_storm: no HYDRA_STORM render engine: %s", ex)
            return None
        scene.render.resolution_x = scene.render.resolution_y = size
        scene.render.resolution_percentage = 100
        scene.render.image_settings.file_format = 'PNG'
        scene.render.filepath = str(target)
        try:
            _ = bpy.ops.render.render(write_still=True, scene=scene.name)
        except RuntimeError as ex:
            _log.warning("render_storm: Storm could not render: %s", str(ex).strip())
            return None
        if not target.is_file():
            _log.warning("render_storm: Storm wrote no image (without a GPU context it draws nothing)")
            return None
        if _blank(target):
            _log.warning("render_storm: Storm drew nothing (its errors are in the console: this OpenUSD may lack "
                         "Blender's GPU backend)")
            target.unlink()
            return None
        return target
    finally:
        bpy.data.scenes.remove(scene)
        made = list(_all_ids() - before)
        if made:
            bpy.data.batch_remove(made)
        if enabled_here:
            addon_utils.disable("hydra_storm", default_set=False)
