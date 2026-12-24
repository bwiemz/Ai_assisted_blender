# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Pre-flight checks before a game-engine export: what an engine's importer would reject, mangle or
warn about, found before the export instead of after it, with the safe ones fixed in place.
"""

from __future__ import annotations

import importlib
import math
import re
from collections.abc import Generator, Iterable, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, cast

import bmesh
import bpy
import numpy as np

from .. import _weights
from .._result import returns
from ._records import armature_of, follow_rename

__all__ = (
    "FILE_FORMAT",
    "MAX_INFLUENCES",
    "TARGETS",
    "UE_ROOT",
    "Issue",
    "check",
    "file_roots",
    "fix",
    "kept_bones",
)

#: Engines checked for.
TARGETS: tuple[str, ...] = ("UE5", "UNITY", "GODOT")
#: The file each engine's export writes, which decides the bones it holds (``kept_bones``).
FILE_FORMAT: dict[str, str] = {"UE5": "FBX", "UNITY": "FBX", "GODOT": "GLTF"}
#: Bone influences per vertex each engine takes by default: Unreal's skeletal mesh import keeps
#: 8 (MAX_TOTAL_INFLUENCES is 12, but 8 is its default budget); Unity's Quality setting "Skin
#: Weights" defaults to 4 bones; Godot reads glTF's JOINTS_0 (4) unless told to take 8.
MAX_INFLUENCES: dict[str, int] = {"UE5": 8, "UNITY": 4, "GODOT": 4}
#: The root bone of Unreal's mannequin. Blender's FBX importer turns it into the armature object,
#: leaving the bones under it (pelvis, the IK roots...) as several roots; a UE5 export of an
#: armature with several root bones names its armature node this, which Unreal makes the root.
UE_ROOT = "root"
#: Unreal's naming conventions (the Unreal Engine style guide): static and skeletal meshes,
#: materials (and instances), textures. Unity and Godot have none their importers rely on.
_UE_PREFIXES = {"static": ("SM_",), "skeletal": ("SK_",), "material": ("M_", "MI_"), "image": ("T_",)}
#: Names the export hub gives helper objects; they keep their own prefixes.
_HELPER = re.compile(r"^(UCX|UBX|USP|UCP|SOCKET)_|_LOD\d+$")
#: End bones other tools add (Blender's FBX "Add Leaf Bones", Maya's and Max's "End" nubs).
_LEAF = re.compile(r"(?:[._ ]?end|_leaf|_nub)$", re.IGNORECASE)
_TOLERANCE = 1e-5


@dataclass
class Issue:
    """One problem an engine's importer would have with an object."""

    #: What kind of problem: see ``check``.
    code: str
    #: The object it is on (for materials and textures, the object using them).
    object: str
    #: What is wrong, and what to do about it.
    message: str
    #: What ``fix`` does about it, or None: it needs a person.
    fix: str | None = None
    #: Details: counts, the material or image, the target.
    data: dict[str, Any] = field(default_factory=dict)

    @returns("code", "object", "message", "fix", "data")
    def as_dict(self) -> dict[str, Any]:
        """Plain data, for JSON."""
        return {"code": self.code, "object": self.object, "message": self.message, "fix": self.fix,
                "data": dict(self.data)}


def _target(target: object) -> str:
    if not isinstance(target, str) or target.upper() not in TARGETS:
        raise ValueError(f"target must be one of {', '.join(TARGETS)}, not {target!r}")
    return target.upper()


def _objects(objects: object) -> list[bpy.types.Object]:
    if isinstance(objects, bpy.types.Object):
        return [objects]
    if isinstance(objects, (str, bytes)) or not isinstance(objects, Iterable):
        raise TypeError(f"objects must be a list of objects, not {type(objects).__name__}")
    out: list[bpy.types.Object] = []
    for obj in objects:
        if not isinstance(obj, bpy.types.Object):
            raise TypeError(f"objects must hold objects, not {type(obj).__name__}")
        out.append(obj)
    return out


def _images(material: bpy.types.Material) -> list[bpy.types.Image]:
    tree = material.node_tree
    if tree is None:
        return []
    return [node.image for node in tree.nodes if isinstance(node, bpy.types.ShaderNodeTexImage) and node.image]


def _scale_issue(obj: bpy.types.Object, target: str) -> Issue | None:
    scale = obj.matrix_world.to_scale() if obj.parent is None else obj.scale
    x, y, z = scale.x, scale.y, scale.z
    if obj.matrix_world.to_3x3().determinant() < 0.0:
        code, what = "SCALE_NEGATIVE", "a negative scale (mirrored): engines flip its faces inside out"
    elif max(abs(x - y), abs(y - z), abs(x - z)) > _TOLERANCE * max(abs(x), abs(y), abs(z), 1.0):
        code, what = "SCALE_NON_UNIFORM", "a non-uniform scale: normals and collision distort on import"
    elif max(abs(x - 1.0), abs(y - 1.0), abs(z - 1.0)) > _TOLERANCE:
        code, what = "SCALE_UNAPPLIED", "an unapplied scale: sockets, collision and physics see it differently"
    else:
        return None
    return Issue(code, obj.name, f"{obj.name!r} has {what} ({x:g}, {y:g}, {z:g})", "apply the scale",
                 {"target": target, "scale": [x, y, z]})


def kept_bones(data: bpy.types.Armature, file_format: str, carriers: Iterable[str] = ()) -> set[str]:
    """The bones of ``data`` a ``file_format`` (``FBX`` or ``GLTF``) file holds, as the engine
    exports write them (deform bones only): FBX keeps deform bones and their parents; glTF keeps
    deform bones and ``carriers`` (bones exported objects are parented to)."""
    if file_format == "FBX":
        kept: set[str] = set()
        for bone in data.bones:
            walk: bpy.types.Bone | None = bone if bone.use_deform else None
            while walk is not None and walk.name not in kept:
                kept.add(walk.name)
                walk = walk.parent
        return kept
    carried = set(carriers)
    return {b.name for b in data.bones if b.use_deform or b.name in carried}


def file_roots(data: bpy.types.Armature, file_format: str, carriers: Iterable[str] = ()) -> list[str]:
    """The root bones of the skeleton a ``file_format`` file holds (see ``kept_bones``; a dropped
    bone's children go to its nearest kept ancestor), sorted."""
    kept = kept_bones(data, file_format, carriers)

    def kept_parent(bone: bpy.types.Bone) -> bpy.types.Bone | None:
        parent = bone.parent
        while parent is not None and parent.name not in kept:
            parent = parent.parent
        return parent

    return sorted(b.name for b in data.bones if b.name in kept and kept_parent(b) is None)


def ue_root_node(data: bpy.types.Armature) -> bool:
    """Whether a UE5 export names the armature node ``UE_ROOT``, for Unreal to keep as the root
    bone: the FBX holds several root bones (``file_roots``: a root with nothing deforming under
    it is not one) and no bone is named so (Unreal's names ignore case)."""
    return len(file_roots(data, "FBX")) > 1 and all(b.name.lower() != UE_ROOT for b in data.bones)


def _armature_issues(obj: bpy.types.Object, target: str, objects: Sequence[bpy.types.Object],
                     socket_bones: set[str]) -> list[Issue]:
    issues: list[Issue] = []
    data = obj.data
    assert isinstance(data, bpy.types.Armature)
    location = obj.matrix_world.to_translation()
    turned = obj.matrix_world.to_quaternion().angle
    if location.length > _TOLERANCE or turned > 1e-4:
        issues.append(Issue("ARMATURE_NOT_AT_ORIGIN", obj.name,
                            f"armature {obj.name!r} is at ({location.x:g}, {location.y:g}, {location.z:g}), turned "
                            f"{math.degrees(turned):.3g} degrees: the engine's root motion and sockets start from the "
                            "origin; move it there (apply location and rotation) with its meshes",
                            None, {"target": target}))
    # The roots of the skeleton the file holds: bones that deform nothing are not written.
    carriers = {o.parent_bone for o in objects if o.parent is obj and o.parent_type == 'BONE'} | socket_bones
    roots = file_roots(data, FILE_FORMAT[target], carriers)
    if len(roots) > 1 and not (target == "UE5" and ue_root_node(data)):
        issues.append(Issue("MULTIPLE_ROOT_BONES", obj.name,
                            f"armature {obj.name!r} has {len(roots)} root bones in the exported file "
                            f"({', '.join(roots[:6])}); engines want one: parent them under a single root bone",
                            None, {"target": target, "roots": roots}))
    weighted = _weighted_groups(obj)
    leaves = [b.name for b in data.bones if not b.children and _LEAF.search(b.name) and b.name not in weighted]
    if leaves:
        issues.append(Issue("LEAF_BONES", obj.name,
                            f"armature {obj.name!r} has {len(leaves)} end bones ({', '.join(leaves[:6])}) that deform "
                            "nothing: they bloat the engine's skeleton", "remove them",
                            {"target": target, "bones": leaves}))
    return issues


def _weighted_groups(armature_obj: bpy.types.Object) -> set[str]:
    """Names of the vertex groups with any weight, on the meshes ``armature_obj`` deforms."""
    names: set[str] = set()
    for obj in bpy.data.objects:
        if obj.type != 'MESH' or armature_of(obj) != armature_obj:
            continue
        mesh = obj.data
        assert isinstance(mesh, bpy.types.Mesh)
        _verts, groups, weights = _weights.sparse(mesh)
        used = np.unique(groups[weights > 0.0]).tolist()
        names |= {obj.vertex_groups[i].name for i in used if i < len(obj.vertex_groups)}
    return names


def _influences(obj: bpy.types.Object, armature_obj: bpy.types.Object) -> tuple[list[int], int]:
    """Per vertex, how many deform bones weigh it; and the most any vertex has."""
    data = armature_obj.data
    assert isinstance(data, bpy.types.Armature)
    deform = {b.name for b in data.bones if b.use_deform}
    index_deform = {g.index for g in obj.vertex_groups if g.name in deform}
    mesh = obj.data
    assert isinstance(mesh, bpy.types.Mesh)
    verts, groups, weights = _weights.sparse(mesh)
    bearing = (weights > 0.0) & np.isin(groups, sorted(index_deform))
    counts: list[int] = np.bincount(verts[bearing], minlength=len(mesh.vertices)).tolist()
    return counts, max(counts, default=0)


#: The node group of ``agent.eyes``' gaze modifier (``eyes._GAZE``), by name prefix.
_GAZE_GROUP = "AgentGaze"


def _gaze_modifiers(obj: bpy.types.Object) -> list[bpy.types.Modifier]:
    """``obj``'s eye gaze modifiers (``agent.eyes.look``: geometry nodes moving its UVs), which the
    export leaves out of its files (``engines._pause_gaze``)."""
    return [m for m in obj.modifiers
            if m.type == 'NODES' and str(getattr(getattr(m, "node_group", None), "name", "")).startswith(_GAZE_GROUP)]


def _dropped_deformers(obj: bpy.types.Object) -> list[str]:
    """The shown modifiers besides Armature whose movement glTF leaves out of a keyed mesh: it
    keeps the keys (and writes the stored basis) when the evaluated mesh still has them, which
    deforming modifiers allow and generating ones do not. A toon outline and an eye's gaze are
    judged as the export writes the mesh, without them (``engines._pause_outlines``,
    ``engines._pause_gaze``). Empty for a mesh without keys."""
    mesh = obj.data
    if not isinstance(mesh, bpy.types.Mesh) or mesh.shape_keys is None:
        return []
    outline = cast(bpy.types.Modifier | None,
                   importlib.import_module("..toon", __package__).outline_modifier(obj))  # it imports export
    left_out = [*([] if outline is None else [outline]), *_gaze_modifiers(obj)]
    names = {m.name for m in left_out}
    moving = [m.name for m in obj.modifiers if m.type != 'ARMATURE' and m.show_viewport and m.name not in names]
    if not moving:
        return []
    paused = [m for m in left_out if m.show_viewport]
    for modifier in paused:
        modifier.show_viewport = False
    try:
        depsgraph = bpy.context.evaluated_depsgraph_get()
        evaluated = obj.evaluated_get(depsgraph)
        shown = evaluated.to_mesh(preserve_all_data_layers=True, depsgraph=depsgraph)
        try:
            keeps = shown is not None and shown.shape_keys is not None
        finally:
            evaluated.to_mesh_clear()
    finally:
        for modifier in paused:
            modifier.show_viewport = True
    return moving if keeps else []


def _mesh_issues(obj: bpy.types.Object, target: str) -> list[Issue]:
    issues: list[Issue] = []
    mesh = obj.data
    assert isinstance(mesh, bpy.types.Mesh)
    if not mesh.uv_layers:
        issues.append(Issue("NO_UVS", obj.name, f"mesh {obj.name!r} has no UV map: textures and lightmaps need one; "
                            "unwrap it", None, {"target": target}))
    sides = np.zeros(len(mesh.polygons), dtype=np.int32)
    mesh.polygons.foreach_get("loop_total", sides)
    ngons = int(np.count_nonzero(sides > 4))
    if ngons:
        issues.append(Issue("NGONS", obj.name, f"mesh {obj.name!r} has {ngons} faces of more than 4 sides: the "
                            "engine triangulates them its own way, which can fold or shade badly", "triangulate them",
                            {"target": target, "count": ngons}))
    moving = _dropped_deformers(obj) if FILE_FORMAT[target] == "GLTF" else []
    if moving:
        issues.append(Issue("KEYED_DEFORM_DROPPED", obj.name,
                            f"glTF writes {obj.name!r} as its stored shape-key basis with its keys, leaving "
                            f"{', '.join(map(repr, moving))} out of the file; apply them (keys go with them) or "
                            "remove them if the shape they make matters", None,
                            {"target": target, "modifiers": moving}))
    armature_obj = armature_of(obj)
    if armature_obj is not None:
        counts, most = _influences(obj, armature_obj)
        limit = MAX_INFLUENCES[target]
        over = sum(1 for c in counts if c > limit)
        if over:
            issues.append(Issue("TOO_MANY_INFLUENCES", obj.name,
                                f"{over} vertices of {obj.name!r} have more than {limit} bone influences (up to "
                                f"{most}); {target} drops the extra ones without renormalising",
                                f"keep the {limit} largest and normalise", {"target": target, "count": over,
                                                                            "limit": limit, "most": most}))
        unweighted = sum(1 for c in counts if c == 0)
        if unweighted:
            issues.append(Issue("UNWEIGHTED_VERTICES", obj.name,
                                f"{unweighted} vertices of {obj.name!r} have no bone weight: they stay behind when the "
                                "skeleton moves; weight them (agent.skin)", None, {"target": target,
                                                                                    "count": unweighted}))
    if target == "UE5" and not _HELPER.search(obj.name):
        kind = "skeletal" if armature_obj is not None else "static"
        prefixes = _UE_PREFIXES[kind]
        if not obj.name.startswith(prefixes):
            issues.append(Issue("NAMING", obj.name, f"{kind} mesh {obj.name!r} lacks Unreal's {prefixes[0]} prefix",
                                f"rename it {prefixes[0]}{obj.name}", {"target": target, "prefix": prefixes[0]}))
    seen: set[str] = set()
    for material in mesh.materials:
        if material is None or material.name in seen:
            continue
        seen.add(material.name)
        if target == "UE5" and not material.name.startswith(_UE_PREFIXES["material"]):
            issues.append(Issue("NAMING", obj.name, f"material {material.name!r} lacks Unreal's M_ prefix",
                                f"rename it M_{material.name}", {"target": target, "material": material.name,
                                                                 "prefix": "M_"}))
        for image in _images(material):
            if image.name in seen:
                continue
            seen.add(image.name)
            width, height = (int(v) for v in cast(Sequence[int], cast(object, image.size)))
            if width and height and (width & (width - 1) or height & (height - 1)):
                issues.append(Issue("TEXTURE_NOT_POWER_OF_TWO", obj.name,
                                    f"texture {image.name!r} is {width}x{height}: engines mip-map and stream only "
                                    "power-of-two sizes well; resize or re-bake it", None,
                                    {"target": target, "image": image.name, "size": [width, height]}))
            if target == "UE5" and not image.name.startswith(_UE_PREFIXES["image"]):
                issues.append(Issue("NAMING", obj.name, f"texture {image.name!r} lacks Unreal's T_ prefix",
                                    f"rename it T_{image.name}", {"target": target, "image": image.name,
                                                                  "prefix": "T_"}))
    return issues


def check(objects: Sequence[bpy.types.Object] | bpy.types.Object, *, target: str = "UE5",
          socket_bones: Iterable[str] = ()) -> list[Issue]:
    """
    What ``target``'s importer would have trouble with in ``objects`` (meshes and armatures; other
    objects are checked for scale only). Codes:

    - ``SCALE_NEGATIVE``, ``SCALE_NON_UNIFORM``, ``SCALE_UNAPPLIED``: fixable (applied);
    - ``ARMATURE_NOT_AT_ORIGIN``, ``MULTIPLE_ROOT_BONES``: need a person. Root bones are those
      of the skeleton the file holds (``file_roots``: bones that deform nothing, and in glTF
      carry no object of ``objects``, are not written). For UE5, several root
      bones are fine unless a bone is named ``root`` (in any case): the export makes the
      armature node the root bone ``UE_ROOT`` above them, as Blender's FBX importer leaves an
      Unreal mannequin (see ``ue_root_node``);
    - ``LEAF_BONES``: end bones with no children and no weights; fixable (removed);
    - ``TOO_MANY_INFLUENCES`` (over ``MAX_INFLUENCES[target]``): fixable (limited, normalised);
    - ``UNWEIGHTED_VERTICES`` on a skinned mesh, ``NO_UVS``: need a person;
    - ``NGONS``: fixable (triangulated);
    - ``NAMING`` (Unreal's SM_, SK_, M_, T_ prefixes; UE5 only): fixable (renamed);
    - ``TEXTURE_NOT_POWER_OF_TWO``: needs a person;
    - ``KEYED_DEFORM_DROPPED`` (glTF): a mesh with shape keys and shown deforming modifiers
      (besides Armature) is written as its stored basis with its keys, those modifiers' movement
      left out; needs a person.

    :param target: ``UE5``, ``UNITY`` or ``GODOT``.
    :param socket_bones: Bones that objects not among ``objects`` will ride in the file (the
        sockets an export writes or is asked to make): glTF keeps those bones too.
    """
    target = _target(target)
    if isinstance(socket_bones, (str, bytes)) or not isinstance(cast(object, socket_bones), Iterable):
        raise TypeError(f"socket_bones must be a list of bone names, not {type(socket_bones).__name__}")
    riding = {str(b) for b in socket_bones}
    issues: list[Issue] = []
    checked = _objects(objects)
    for obj in checked:
        scale = _scale_issue(obj, target)
        if scale is not None:
            issues.append(scale)
        if obj.type == 'ARMATURE':
            issues += _armature_issues(obj, target, checked, riding)
        elif obj.type == 'MESH':
            issues += _mesh_issues(obj, target)
    return issues


# --------------------------------------------------------------------------------------------
# Fixes


@contextmanager
def _editing(obj: bpy.types.Object) -> Generator[None]:
    """Edit mode on ``obj`` alone, from Object mode; then the active object, selection and modes as before."""
    view_layer = bpy.context.view_layer
    previous = view_layer.objects.active
    mode = previous.mode if previous is not None else 'OBJECT'
    if previous is not None and mode != 'OBJECT':
        bpy.ops.object.mode_set(mode='OBJECT')
    selected = [o for o in view_layer.objects if o.select_get()]
    try:
        view_layer.objects.active = obj
    except RuntimeError as ex:
        raise ValueError(f"{obj.name!r} is not in the current view layer") from ex
    hidden = obj.hide_get()
    try:
        for o in selected:
            o.select_set(False)
        obj.hide_set(False)
        obj.select_set(True)
        bpy.ops.object.mode_set(mode='EDIT')
        yield
    finally:
        if obj.mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')
        obj.select_set(False)
        obj.hide_set(hidden)
        for o in selected:
            o.select_set(True)
        view_layer.objects.active = previous
        if previous is not None and mode != 'OBJECT':
            bpy.ops.object.mode_set(mode=mode)


def _apply_scale(obj: bpy.types.Object) -> None:
    with bpy.context.temp_override(object=obj, active_object=obj, selected_objects=[obj],
                                   selected_editable_objects=[obj]):
        _ = bpy.ops.object.transform_apply(location=False, rotation=False, scale=True, isolate_users=True)


def _remove_leaves(obj: bpy.types.Object, bones: Sequence[str]) -> None:
    data = obj.data
    assert isinstance(data, bpy.types.Armature)
    with _editing(obj):
        for name in bones:
            bone = data.edit_bones.get(name)
            if bone is not None and not bone.children:
                data.edit_bones.remove(bone)


def _limit_influences(obj: bpy.types.Object, limit: int) -> None:
    armature_obj = armature_of(obj)
    if armature_obj is None:
        return
    data = armature_obj.data
    assert isinstance(data, bpy.types.Armature)
    deform = {b.name for b in data.bones if b.use_deform}
    groups = [g for g in obj.vertex_groups if g.name in deform]
    mesh = obj.data
    assert isinstance(mesh, bpy.types.Mesh)
    weights = _weights.matrix(mesh, {g.index: k for k, g in enumerate(groups)}, len(groups))
    over = np.flatnonzero(np.count_nonzero(weights > 0.0, axis=1) > limit)
    if not len(over):
        return
    kept = weights[over]
    np.put_along_axis(kept, np.argsort(kept, axis=1, kind="stable")[:, :-limit], 0.0, axis=1)
    _weights.assign(obj, groups, kept / kept.sum(axis=1, keepdims=True), over)


def _triangulate_ngons(obj: bpy.types.Object) -> None:
    mesh = obj.data
    assert isinstance(mesh, bpy.types.Mesh)
    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        faces = [f for f in bm.faces if len(f.verts) > 4]
        _ = bmesh.ops.triangulate(bm, faces=faces, quad_method='BEAUTY', ngon_method='BEAUTY')
        bm.to_mesh(mesh)
    finally:
        bm.free()
    mesh.update()


def _rename(obj: bpy.types.Object, issue: Issue) -> None:
    prefix = str(issue.data["prefix"])
    if "material" in issue.data:
        found = bpy.data.materials.get(str(issue.data["material"]))
        if found is not None and not found.name.startswith(prefix):
            found.name = prefix + found.name
    elif "image" in issue.data:
        image = bpy.data.images.get(str(issue.data["image"]))
        if image is not None and not image.name.startswith(prefix):
            image.name = prefix + image.name
    elif not obj.name.startswith(prefix):
        old = obj.name
        obj.name = prefix + obj.name
        follow_rename(old, obj.name)  # its LOD levels, collision and sockets go with it


_ORDER = ("LEAF_BONES", "NGONS", "TOO_MANY_INFLUENCES", "SCALE_NEGATIVE", "SCALE_NON_UNIFORM", "SCALE_UNAPPLIED",
          "NAMING")


def fix(issues: Sequence[Issue]) -> list[Issue]:
    """
    Fix the issues ``check`` found that have a ``fix`` (in a safe order: bones, faces, weights,
    scale, then names), and check the objects again.

    :return: The issues left: those that need a person, and any a fix did not clear.
    """
    if isinstance(issues, (str, bytes)) or not isinstance(issues, Sequence):  # pyright: ignore[reportUnnecessaryIsInstance] (MCP callers send any JSON type)
        raise TypeError(f"issues must be a list of Issue, not {type(issues).__name__}")
    for issue in issues:
        if not isinstance(issue, Issue):  # pyright: ignore[reportUnnecessaryIsInstance] (MCP callers send any JSON type)
            raise TypeError(f"issues must hold Issue, not {type(issue).__name__}")
    # The objects, held before any is renamed.
    held: dict[str, bpy.types.Object] = {}
    for issue in issues:
        obj = bpy.data.objects.get(issue.object)
        if obj is None:
            raise ValueError(f"no object {issue.object!r} (renamed or removed since the check?)")
        held[issue.object] = obj
    targets: dict[str, list[bpy.types.Object]] = {}
    for issue in issues:
        group = targets.setdefault(str(issue.data.get("target", "UE5")), [])
        if held[issue.object] not in group:
            group.append(held[issue.object])
    for code in _ORDER:
        for issue in issues:
            if issue.code != code or issue.fix is None:
                continue
            obj = held[issue.object]
            if code == "LEAF_BONES":
                _remove_leaves(obj, list(issue.data.get("bones", [])))
            elif code == "NGONS":
                _triangulate_ngons(obj)
            elif code == "TOO_MANY_INFLUENCES":
                _limit_influences(obj, int(issue.data["limit"]))
            elif code.startswith("SCALE_"):
                _apply_scale(obj)
            elif code == "NAMING":
                _rename(obj, issue)
    left: list[Issue] = []
    for target, objects in targets.items():
        left += check(objects, target=target)
    return left
