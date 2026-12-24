# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Big scenes: find what makes one slow (``audit``), let identical geometry share one mesh
(``dedupe_meshes``, ``to_collection_instances``), and trade viewport fidelity for speed in ways
that can be undone (``display_budget`` / ``restore``, ``freeze_rigs`` / ``thaw_rigs``).

Reversible changes are recorded on what they touch, as custom properties (``agent_display_budget``
on the scene and objects, ``agent_frozen`` on objects), so a token still works after the file is
saved and reopened.
"""

from __future__ import annotations

import hashlib
import statistics
import time
import uuid
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from typing import Any, Literal, cast

import _agent
import bpy
import numpy as np
from mathutils import Matrix, Vector

from ._numbers import number
from ._result import returns

__all__ = (
    "audit",
    "dedupe_meshes",
    "display_budget",
    "freeze_rigs",
    "restore",
    "thaw_rigs",
    "to_collection_instances",
)

_BUDGET = "agent_display_budget"
_FROZEN = "agent_frozen"
#: Object types with geometry to draw.
_GEOMETRY = frozenset(("MESH", "CURVE", "SURFACE", "META", "FONT", "CURVES", "POINTCLOUD", "VOLUME",
                       "GREASEPENCIL"))
#: Attribute classes: RNA property of each value, numbers per value, numpy dtype.
_ATTRIBUTE_LAYOUT: dict[type, tuple[str, int, type]] = {
    bpy.types.FloatAttribute: ("value", 1, np.float32),
    bpy.types.IntAttribute: ("value", 1, np.int32),
    bpy.types.ByteIntAttribute: ("value", 1, np.int32),
    bpy.types.BoolAttribute: ("value", 1, np.bool_),
    bpy.types.Float2Attribute: ("vector", 2, np.float32),
    bpy.types.FloatVectorAttribute: ("vector", 3, np.float32),
    bpy.types.Float4Attribute: ("vector", 4, np.float32),
    bpy.types.FloatColorAttribute: ("color", 4, np.float32),
    bpy.types.ByteColorAttribute: ("color", 4, np.float32),
    bpy.types.Int2Attribute: ("value", 2, np.int32),
    bpy.types.Short2Attribute: ("value", 2, np.int32),
    bpy.types.QuaternionAttribute: ("value", 4, np.float32),
    bpy.types.Float4x4Attribute: ("value", 16, np.float32),
}
_LAYOUT_CLASSES = (
    bpy.types.FloatAttribute, bpy.types.IntAttribute, bpy.types.ByteIntAttribute, bpy.types.BoolAttribute,
    bpy.types.Float2Attribute, bpy.types.FloatVectorAttribute, bpy.types.Float4Attribute,
    bpy.types.FloatColorAttribute, bpy.types.ByteColorAttribute, bpy.types.Int2Attribute,
    bpy.types.Short2Attribute, bpy.types.QuaternionAttribute, bpy.types.Float4x4Attribute,
)
_ParentType = Literal["OBJECT", "ARMATURE", "LATTICE", "VERTEX", "VERTEX_3", "BONE"]
_PARENT_TYPES: dict[str, _ParentType] = {
    "OBJECT": "OBJECT", "ARMATURE": "ARMATURE", "LATTICE": "LATTICE", "VERTEX": "VERTEX",
    "VERTEX_3": "VERTEX_3", "BONE": "BONE",
}
#: Modifier properties that do not change the result.
_COSMETIC = frozenset(("rna_type", "name", "show_expanded", "is_active", "is_override_data",
                       "persistent_uid", "show_on_cage", "show_in_editmode", "use_pin_to_last",
                       "execution_time"))


def _scene_and_layer(scene: bpy.types.Scene | None) -> tuple[bpy.types.Scene, bpy.types.ViewLayer]:
    if scene is None:
        return bpy.context.scene, bpy.context.view_layer
    if not isinstance(cast(object, scene), bpy.types.Scene):
        raise TypeError(f"scene must be a bpy.types.Scene, got {type(scene).__name__}")
    if scene == bpy.context.scene:
        return scene, bpy.context.view_layer
    return scene, scene.view_layers[0]


def _objects(objects: Iterable[bpy.types.Object]) -> list[bpy.types.Object]:
    result: list[bpy.types.Object] = []
    for obj in objects:
        if not isinstance(cast(object, obj), bpy.types.Object):
            raise TypeError(f"expected objects, got {type(obj).__name__}")
        result.append(obj)
    return result


def _triangles(mesh: bpy.types.Mesh) -> int:
    """Triangles of a mesh: each face of n corners is n - 2."""
    return len(mesh.loops) - 2 * len(mesh.polygons)


def _depsgraph(view_layer: bpy.types.ViewLayer) -> bpy.types.Depsgraph:
    depsgraph = view_layer.depsgraph
    if depsgraph is None:
        raise RuntimeError(f"view layer {view_layer.name!r} has no depsgraph")
    return depsgraph


def _evaluated_triangles(obj: bpy.types.Object, depsgraph: bpy.types.Depsgraph) -> int:
    data = obj.evaluated_get(depsgraph).data
    return _triangles(data) if isinstance(data, bpy.types.Mesh) else 0


def _editable(obj: bpy.types.Object) -> bool:
    return obj.library is None and obj.override_library is None


# --------------------------------------------------------------------------------------------
# Audit


@returns("objects", "meshes", "triangles", "instances", "linked_libraries", "rigs", "heaviest", "evaluation",
          nested={"objects": ("total", "*"), "meshes": ("unique", "shared", "max_users"),
                  "linked_libraries": ("name", "filepath", "ids"),
                  "rigs": ("armatures", "deformed_objects", "live_deformers", "animated"),
                  "heaviest": ("name", "triangles", "instances"), "evaluation": ("full_ms", "frame_ms")})
def audit(scene: bpy.types.Scene | None = None, *, top: int = 10, measure: bool = True) -> dict[str, Any]:
    """
    What makes a scene slow to evaluate and draw.

    :param top: How many of the heaviest objects to list.
    :param measure: Time a full re-evaluation (every object tagged) and a frame change.
    :return: ``objects`` (count per type and ``total``), ``meshes`` {unique, shared (used by more
        than one object), max_users}, ``triangles`` (evaluated, instances included),
        ``instances``, ``linked_libraries`` [{name, filepath, ids}], ``rigs`` {armatures,
        deformed_objects, live_deformers (armature modifiers on in the viewport), animated
        armatures}, ``heaviest`` [{name, triangles, instances}] and ``evaluation`` {full_ms,
        frame_ms} (None without ``measure``).
    """
    scene, view_layer = _scene_and_layer(scene)
    if not isinstance(cast(object, top), int) or top < 0:
        raise ValueError("top must be an int >= 0")
    objects = list(scene.objects)
    types = Counter(obj.type for obj in objects)

    mesh_users: Counter[bpy.types.Mesh] = Counter()
    for obj in objects:
        if isinstance(obj.data, bpy.types.Mesh):
            mesh_users[obj.data] += 1

    evaluation: dict[str, float] | None = None
    if measure:
        evaluation = _time_evaluation(scene, view_layer, objects)
    depsgraph = _depsgraph(view_layer)
    depsgraph.update()
    triangles = 0
    instances = 0
    per_owner: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    cache: dict[int, int] = {}
    for instance in depsgraph.object_instances:
        evaluated = instance.object
        data = evaluated.data if evaluated is not None else None
        if evaluated is None or not isinstance(data, bpy.types.Mesh):
            continue
        key = data.as_pointer()
        count = cache.get(key)
        if count is None:
            count = cache[key] = _triangles(data)
        parent = instance.parent if instance.is_instance else None
        owner = (parent if parent is not None else evaluated).original
        if owner is None:
            continue
        triangles += count
        per_owner[owner.name][0] += count
        if instance.is_instance:
            instances += 1
            per_owner[owner.name][1] += 1

    libraries: list[dict[str, Any]] = []
    for library in bpy.data.libraries:
        ids = sum(1 for collection in (bpy.data.objects, bpy.data.meshes, bpy.data.materials,
                                       bpy.data.collections, bpy.data.node_groups, bpy.data.images,
                                       bpy.data.armatures, bpy.data.actions)
                  for item in collection if item.library == library)
        libraries.append({"name": library.name, "filepath": library.filepath, "ids": ids})

    armatures: set[bpy.types.Object] = set()
    deformed = live = 0
    for obj in objects:
        rigs = [m for m in obj.modifiers if isinstance(m, bpy.types.ArmatureModifier) and m.object is not None]
        if rigs:
            deformed += 1
            live += any(m.show_viewport for m in rigs)
            armatures.update(cast(bpy.types.Object, m.object) for m in rigs)
    animated = sum(1 for rig in armatures if rig.animation_data is not None
                   and (rig.animation_data.action is not None or len(rig.animation_data.nla_tracks) > 0))

    heaviest = sorted(per_owner.items(), key=lambda item: item[1][0], reverse=True)[:top]
    return {
        "objects": {**dict(types), "total": len(objects)},
        "meshes": {"unique": len(mesh_users), "shared": sum(1 for n in mesh_users.values() if n > 1),
                   "max_users": max(mesh_users.values(), default=0)},
        "triangles": triangles,
        "instances": instances,
        "linked_libraries": libraries,
        "rigs": {"armatures": len(armatures), "deformed_objects": deformed, "live_deformers": live,
                 "animated": animated},
        "heaviest": [{"name": name, "triangles": tris, "instances": count} for name, (tris, count) in heaviest],
        "evaluation": evaluation,
    }


def _time_evaluation(scene: bpy.types.Scene, view_layer: bpy.types.ViewLayer,
                     objects: Sequence[bpy.types.Object]) -> dict[str, float]:
    view_layer.update()
    for obj in objects:
        obj.update_tag(refresh={'OBJECT', 'DATA'})
    start = time.perf_counter()
    view_layer.update()
    full = time.perf_counter() - start
    frame, subframe = scene.frame_current, scene.frame_subframe
    times: list[float] = []
    try:
        for step in (1, 0, 1, 0, 1, 0):
            start = time.perf_counter()
            scene.frame_set(frame + step)
            times.append(time.perf_counter() - start)
    finally:
        scene.frame_set(frame, subframe=subframe)
    return {"full_ms": full * 1000.0, "frame_ms": statistics.median(times) * 1000.0}


# --------------------------------------------------------------------------------------------
# Sharing geometry


def _fingerprint(obj: bpy.types.Object, mesh: bpy.types.Mesh, tolerance: float) -> bytes | None:
    """A hash of everything about a mesh that sharing would lose, or None (not shareable)."""
    if mesh.shape_keys is not None:
        return None
    digest = hashlib.blake2b(digest_size=20)
    counts = (len(mesh.vertices), len(mesh.edges), len(mesh.polygons), len(mesh.loops))
    digest.update(np.asarray(counts, dtype=np.int64).tobytes())
    positions = np.empty(counts[0] * 3, dtype=np.float32)
    mesh.vertices.foreach_get("co", positions)
    if tolerance > 0.0:
        digest.update(np.round(positions / tolerance).astype(np.int64).tobytes())
    else:
        digest.update((positions + np.float32(0.0)).tobytes())  # -0.0 == 0.0
    face_starts = np.empty(counts[2], dtype=np.int32)
    mesh.polygons.foreach_get("loop_start", face_starts)
    digest.update(face_starts.tobytes())
    for attribute in sorted(mesh.attributes, key=lambda a: a.name):
        if attribute.name in ("position", ".select_vert", ".select_edge", ".select_poly"):
            continue
        layout = _ATTRIBUTE_LAYOUT.get(type(attribute))
        if layout is None or not isinstance(attribute, _LAYOUT_CLASSES):  # strings
            continue
        prop, width, dtype = layout
        values = np.empty(len(attribute.data) * width, dtype=dtype)
        attribute.data.foreach_get(prop, values)
        digest.update(f"{attribute.name}:{attribute.domain}:{attribute.data_type}".encode())
        digest.update(values.tobytes())
    for group in obj.vertex_groups:
        data, _kind, _width = _agent.dense_read(mesh, group.name)
        digest.update(f"group:{group.name}".encode())
        digest.update(data)
    for material in mesh.materials:
        digest.update(f"material:{material.name_full if material else ''}".encode())
    return digest.digest()


def dedupe_meshes(objects: Iterable[bpy.types.Object], *, tolerance: float = 0.0) -> int:
    """
    Make objects whose meshes are identical share one mesh data-block.

    Identical means the same positions (to ``tolerance`` metres, rounded to a grid of that
    size: 0 compares exactly), topology, attributes (UVs, colors, normals, creases ...), vertex
    weights and mesh materials. Meshes with shape keys and linked objects are left alone. The
    mesh with the most users is kept; meshes left without users are removed.

    :return: The number of objects now using another mesh.
    """
    tolerance = number(tolerance, "tolerance", low=0.0)
    candidates = [obj for obj in _objects(objects)
                  if isinstance(obj.data, bpy.types.Mesh) and _editable(obj) and obj.mode == 'OBJECT']
    fingerprints: dict[bpy.types.Mesh, bytes | None] = {}
    groups: dict[bytes, list[bpy.types.Mesh]] = defaultdict(list)
    for obj in candidates:
        mesh = cast(bpy.types.Mesh, obj.data)
        if mesh not in fingerprints:
            key = fingerprints[mesh] = _fingerprint(obj, mesh, float(tolerance))
            if key is not None:
                groups[key].append(mesh)
    keep_for: dict[bpy.types.Mesh, bpy.types.Mesh] = {}
    for meshes in groups.values():
        if len(meshes) > 1:
            keep = max(meshes, key=lambda m: m.users)
            keep_for.update((mesh, keep) for mesh in meshes if mesh != keep)
    moved = 0
    for obj in candidates:
        keep = keep_for.get(cast(bpy.types.Mesh, obj.data))
        if keep is not None:
            obj.data = keep
            moved += 1
    for mesh in keep_for:
        if mesh.users == 0:
            bpy.data.meshes.remove(mesh)
    return moved


def _value(value: object) -> object:
    if isinstance(value, bpy.types.ID):
        return ("ID", value.name_full)
    if isinstance(value, bpy.types.bpy_struct):
        return ("struct", value.as_pointer())
    if isinstance(value, str | int | float | bool) or value is None:
        return value
    try:
        return tuple(_value(item) for item in cast(Iterable[object], value))
    except TypeError:
        return repr(value)


def _modifier_signature(obj: bpy.types.Object) -> tuple[object, ...]:
    """What the object's modifiers do (types, settings, node group inputs)."""
    signature: list[object] = []
    for modifier in obj.modifiers:
        settings = tuple(
            (prop.identifier, _value(getattr(modifier, prop.identifier)))
            for prop in modifier.bl_rna.properties
            if prop.identifier not in _COSMETIC and prop.type != 'COLLECTION')
        inputs = (tuple((key, _value(modifier[key])) for key in sorted(modifier.keys()))
                  if isinstance(modifier, bpy.types.NodesModifier) else ())
        signature.append((modifier.type, settings, inputs))
    return tuple(signature)


def _instance_key(obj: bpy.types.Object, by: str, tolerance: float) -> object | None:
    if (not isinstance(obj.data, bpy.types.Mesh) or not _editable(obj) or obj.mode != 'OBJECT'
            or obj.children or obj.constraints or obj.particle_systems or obj.instance_type != 'NONE'
            or (obj.animation_data is not None and (obj.animation_data.action is not None
                                                    or len(obj.animation_data.drivers) > 0
                                                    or len(obj.animation_data.nla_tracks) > 0))):
        return None
    if by == "MESH":
        geometry: object = obj.data.as_pointer()
    else:
        geometry = _fingerprint(obj, obj.data, tolerance)
        if geometry is None:
            return None
    slots = tuple((slot.link, slot.material.name_full if slot.material else "") for slot in obj.material_slots)
    looks = (obj.display_type, obj.hide_viewport, obj.hide_render, obj.visible_camera, obj.visible_shadow, obj.visible_diffuse,
             obj.visible_glossy, obj.visible_transmission, obj.visible_volume_scatter, obj.is_holdout)
    return (geometry, slots, looks, _modifier_signature(obj))


def to_collection_instances(objects: Iterable[bpy.types.Object], *, by: str = "MESH", min_count: int = 2,
                            tolerance: float = 0.0) -> int:
    """
    Replace groups of equivalent objects with collection instances of one prototype.

    Objects are equivalent when they have the same geometry (``by="MESH"``: the same mesh
    data-block; ``by="GEOMETRY"``: meshes that ``dedupe_meshes`` would merge, to ``tolerance``),
    materials, visibility settings and modifiers. Each group of at least ``min_count`` becomes a
    collection (not linked to the scene) holding the first object, renamed ``<name>_prototype``
    and moved to the origin; every object of the group is replaced by an empty of the same name,
    transform, parent and collections instancing it. Objects with children, constraints,
    particles or animation are left alone, and so are objects that other data points to
    (modifier, constraint or driver targets, a camera's focus ...), which would lose them.

    :return: The number of objects replaced by instances.
    """
    if by not in ("MESH", "GEOMETRY"):
        raise ValueError(f"by must be 'MESH' or 'GEOMETRY', got {by!r}")
    if not isinstance(cast(object, min_count), int) or min_count < 2:
        raise ValueError("min_count must be an int >= 2")
    tolerance = number(tolerance, "tolerance", low=0.0)
    candidates = [obj for obj in _objects(objects) if obj.parent is None or obj.parent_type in _PARENT_TYPES]
    referenced = _referenced(candidates)
    groups: dict[object, list[bpy.types.Object]] = defaultdict(list)
    for obj in candidates:
        if obj in referenced:
            continue
        key = _instance_key(obj, by, float(tolerance))
        if key is not None and obj not in groups[key]:
            groups[key].append(obj)

    replaced = 0
    for members in groups.values():
        if len(members) < min_count:
            continue
        prototype = members[0]
        collection = bpy.data.collections.new(f"{prototype.name}_instance")
        empties: list[tuple[bpy.types.Object, str]] = []
        try:
            for obj in members:
                empty = bpy.data.objects.new(f"{obj.name}_instance", None)
                empties.append((empty, obj.name))
                empty.instance_type = 'COLLECTION'
                empty.instance_collection = collection
                empty.empty_display_size = 0.25
                for owner in obj.users_collection:
                    owner.objects.link(empty)
                if obj.parent is not None:
                    empty.parent = obj.parent
                    empty.parent_type = _PARENT_TYPES[obj.parent_type]
                    empty.parent_bone = obj.parent_bone
                    empty.parent_vertices = obj.parent_vertices
                    empty.matrix_parent_inverse = obj.matrix_parent_inverse.copy()
                # The local transform under the same parent relation, not matrix_world: solving a
                # vertex parent's matrix needs its evaluated mesh, which a script does not have.
                empty.matrix_basis = obj.matrix_basis.copy()
                empty.hide_viewport, empty.hide_render = obj.hide_viewport, obj.hide_render
        except BaseException:
            for empty, _name in empties:
                bpy.data.objects.remove(empty)
            bpy.data.collections.remove(collection)
            raise
        for owner in list(prototype.users_collection):
            owner.objects.unlink(prototype)
        collection.objects.link(prototype)
        prototype.parent = None
        prototype.matrix_world = Matrix.Identity(4)
        prototype.name = f"{prototype.name}_prototype"
        meshes = {cast(bpy.types.Mesh, obj.data) for obj in members[1:]}
        for obj in members[1:]:
            bpy.data.objects.remove(obj)
        for mesh in meshes:
            if mesh.users == 0:
                bpy.data.meshes.remove(mesh)
        for empty, name in empties:
            empty.name = name
            replaced += 1
    return replaced


def _referenced(objects: Sequence[bpy.types.Object]) -> set[bpy.types.Object]:
    """Those of ``objects`` that data other than the collections holding them points to."""
    users = bpy.data.user_map(subset=objects)
    referenced: set[bpy.types.Object] = set()
    for obj in objects:
        for user in users.get(obj, ()):
            if isinstance(user, bpy.types.Collection):
                continue
            if isinstance(user, bpy.types.Scene) and obj.name in user.collection.objects:
                continue  # the scene's own collection holds it; another use would be missed
            referenced.add(obj)
            break
    return referenced


# --------------------------------------------------------------------------------------------
# Display budget


def _bounds(obj: bpy.types.Object) -> tuple[Vector, float]:
    """World-space center and radius of the object's bounding box."""
    corners = [obj.matrix_world @ Vector(corner) for corner in obj.bound_box]
    center = sum(corners, Vector()) / 8.0
    return center, max((corner - center).length for corner in corners)


@returns("token", "far", "small", "budget", "armatures_off", "simplify", "triangles_before",
          "triangles_after")
def display_budget(scene: bpy.types.Scene | None = None, *, camera: bpy.types.Object | None = None,
                   max_triangles: int = 5_000_000, far: float = 100.0, small: float = 0.002) -> dict[str, Any]:
    """
    Make the viewport lighter, reversibly (``restore(token)``):

    1. objects farther than ``far`` from the camera draw as bounds and their armature modifiers
       stop in the viewport (also for objects that already draw as bounds or wire);
    2. objects smaller than ``small`` of their distance (bounding radius / distance) draw as bounds;
    3. if what still draws is over ``max_triangles``, Simplify turns on (viewport subdivision 1 at
       most), then the farthest objects draw as bounds until it fits.

    Renders are not affected (only viewport display and viewport modifier switches change).

    :param camera: Where distances are measured from (default: the scene camera).
    :return: ``{"token", "far", "small", "budget" (objects switched to bounds by step 3),
        "armatures_off", "simplify" (bool), "triangles_before", "triangles_after"}``.
    """
    scene, view_layer = _scene_and_layer(scene)
    camera = camera or scene.camera
    if camera is None:
        raise ValueError("the scene has no camera: pass camera=")
    if not isinstance(cast(object, camera), bpy.types.Object):
        raise TypeError("camera must be an object")
    if not isinstance(cast(object, max_triangles), int) or max_triangles < 0:
        raise ValueError("max_triangles must be an int >= 0")
    if not (far > 0.0 and small >= 0.0):
        raise ValueError("far must be above 0 and small at least 0")
    if _BUDGET in scene:
        raise ValueError(f"a display budget is active on {scene.name!r} (token "
                         f"{scene[_BUDGET]['token']!r}): restore it first")

    token = f"display:{uuid.uuid4().hex}"
    eye = camera.matrix_world.translation
    view_layer.update()
    depsgraph = _depsgraph(view_layer)
    drawn: list[tuple[float, int, bpy.types.Object]] = []  # distance, triangles, object
    counts = {"far": 0, "small": 0, "budget": 0, "armatures_off": 0}
    touched: dict[bpy.types.Object, dict[str, Any]] = {}

    def record(obj: bpy.types.Object) -> dict[str, Any]:
        if obj not in touched:
            touched[obj] = {"token": token, "display_type": obj.display_type, "modifiers": []}
        return touched[obj]

    render = scene.render
    old_simplify, old_subdivision = bool(render.use_simplify), int(render.simplify_subdivision)
    scene_record = {"token": token, "use_simplify": old_simplify, "simplify_subdivision": old_subdivision}

    def undo() -> None:
        for obj, state in touched.items():
            obj.display_type = state["display_type"]
            for name in state["modifiers"]:
                obj.modifiers[name].show_viewport = True
            if _BUDGET in obj:
                del obj[_BUDGET]
        render.use_simplify = old_simplify
        render.simplify_subdivision = old_subdivision
        if _BUDGET in scene:
            del scene[_BUDGET]

    before = total = 0
    simplify = False
    try:
        for obj in scene.objects:
            if obj.type not in _GEOMETRY or not obj.visible_get(view_layer=view_layer) or not _editable(obj):
                continue
            triangles = _evaluated_triangles(obj, depsgraph)
            before += triangles
            bounded = obj.display_type in ('BOUNDS', 'WIRE')
            center, radius = _bounds(obj)
            distance = (center - eye).length
            if distance > far:
                if not bounded:
                    _ = record(obj)
                    obj.display_type = 'BOUNDS'
                    counts["far"] += 1
                for modifier in obj.modifiers:
                    if isinstance(modifier, bpy.types.ArmatureModifier) and modifier.show_viewport:
                        record(obj)["modifiers"].append(modifier.name)
                        modifier.show_viewport = False
                        counts["armatures_off"] += 1
            elif bounded:
                continue
            elif radius < small * max(distance, 1e-6):
                _ = record(obj)
                obj.display_type = 'BOUNDS'
                counts["small"] += 1
            else:
                drawn.append((distance, triangles, obj))

        total = sum(triangles for _, triangles, _ in drawn)
        if total > max_triangles:
            render.use_simplify = True
            render.simplify_subdivision = min(old_subdivision, 1) if old_simplify else 1
            simplify = True
            view_layer.update()
            drawn = [(distance, _evaluated_triangles(obj, depsgraph), obj) for distance, _, obj in drawn]
            total = sum(triangles for _, triangles, _ in drawn)
            for _distance, triangles, obj in sorted(drawn, key=lambda item: item[0], reverse=True):
                if total <= max_triangles:
                    break
                _ = record(obj)
                obj.display_type = 'BOUNDS'
                total -= triangles
                counts["budget"] += 1

        for obj, state in touched.items():
            obj[_BUDGET] = state
        scene[_BUDGET] = scene_record
    except BaseException:
        undo()
        raise
    return {"token": token, **counts, "simplify": simplify, "triangles_before": before, "triangles_after": total}


@returns("objects", "modifiers")
def restore(token: str) -> dict[str, int]:
    """
    Undo a ``display_budget``: display types, armature modifiers and Simplify come back as they
    were (objects deleted since are skipped).

    :return: ``{"objects": restored, "modifiers": restored}``.
    """
    if not isinstance(cast(object, token), str) or not token.startswith("display:"):
        raise ValueError(f"not a display_budget token: {token!r}")
    scenes = [scene for scene in bpy.data.scenes if _BUDGET in scene and scene[_BUDGET]["token"] == token]
    if not scenes:
        raise ValueError(f"no display budget with token {token!r} (restored already?)")
    restored = modifiers = 0
    for obj in bpy.data.objects:
        state = obj.get(_BUDGET)
        if state is None or state["token"] != token:
            continue
        obj.display_type = state["display_type"]
        for name in state["modifiers"]:
            modifier = obj.modifiers.get(name)
            if modifier is not None:
                modifier.show_viewport = True
                modifiers += 1
        del obj[_BUDGET]
        restored += 1
    for scene in scenes:
        state = scene[_BUDGET]
        scene.render.use_simplify = bool(state["use_simplify"])
        scene.render.simplify_subdivision = int(state["simplify_subdivision"])
        del scene[_BUDGET]
    return {"objects": restored, "modifiers": modifiers}


# --------------------------------------------------------------------------------------------
# Frozen rigs


def freeze_rigs(objects: Iterable[bpy.types.Object], *, hide_armatures: bool = True) -> str:
    """
    Stop rigs from evaluating, keeping their current pose on screen: every mesh in the view
    layer deformed by the given armatures (or given itself) gets a baked copy of its evaluated
    shape, and the modifiers that made it are switched off, in the viewport and in renders (a
    render would otherwise deform the baked shape again); the armatures are hidden in the
    viewport (``hide_armatures``). Until ``thaw_rigs(token)``, renders show the frozen pose and
    ``agent.export`` and ``agent.usd`` refuse the frozen objects (their skin would deform the
    baked pose again); edits made to a frozen mesh are lost when it thaws. If any bake fails, nothing
    is frozen.

    :param objects: Armatures and/or meshes with armature modifiers.
    :return: The token for ``thaw_rigs``.
    """
    given = _objects(objects)
    armatures = {obj for obj in given if obj.type == 'ARMATURE'}
    for obj in given:
        armatures.update(m.object for m in obj.modifiers
                         if isinstance(m, bpy.types.ArmatureModifier) and m.object is not None)
    view_layer = bpy.context.view_layer
    deformed = [obj for obj in view_layer.objects
                if isinstance(obj.data, bpy.types.Mesh) and _FROZEN not in obj and _editable(obj)
                and any(isinstance(m, bpy.types.ArmatureModifier) and m.object in armatures and m.show_viewport
                        for m in obj.modifiers)]
    if not deformed:
        raise ValueError("no mesh is deformed by these rigs (or they are frozen already)")
    token = f"rigs:{uuid.uuid4().hex}"
    depsgraph = bpy.context.evaluated_depsgraph_get()
    for obj in deformed:
        if obj.mode != 'OBJECT':
            raise ValueError(f"{obj.name!r} is in {obj.mode} mode; switch to Object mode first")
    bakes: list[bpy.types.Mesh] = []
    try:
        for obj in deformed:
            baked = bpy.data.meshes.new_from_object(obj.evaluated_get(depsgraph), preserve_all_data_layers=True,
                                                    depsgraph=depsgraph)
            bakes.append(baked)
            baked.name = f"{cast(bpy.types.Mesh, obj.data).name}_frozen"
    except BaseException:
        for baked in bakes:
            bpy.data.meshes.remove(baked)
        raise
    for obj, baked in zip(deformed, bakes, strict=True):
        enabled = [m.name for m in obj.modifiers if m.show_viewport]
        rendered = [name for name in enabled if obj.modifiers[name].show_render]
        obj[_FROZEN] = {"token": token, "mesh": obj.data, "modifiers": enabled, "render": rendered}
        obj.data = baked
        for name in enabled:
            obj.modifiers[name].show_viewport = False
            obj.modifiers[name].show_render = False
    for rig in armatures:
        if _FROZEN not in rig and _editable(rig):
            rig[_FROZEN] = {"token": token, "hide_viewport": rig.hide_viewport}
            if hide_armatures:
                rig.hide_viewport = True
    return token


def thaw_rigs(token: str) -> int:
    """
    Undo ``freeze_rigs``: meshes get their own data and modifiers back (the baked copies are
    removed), armatures their visibility.

    :return: The number of objects thawed.
    """
    if not isinstance(cast(object, token), str) or not token.startswith("rigs:"):
        raise ValueError(f"not a freeze_rigs token: {token!r}")
    thawed = 0
    for obj in bpy.data.objects:
        state = obj.get(_FROZEN)
        if state is None or state["token"] != token:
            continue
        if "mesh" in state:
            baked = obj.data
            obj.data = state["mesh"]
            for name in state["modifiers"]:
                modifier = obj.modifiers.get(name)
                if modifier is not None:
                    modifier.show_viewport = True
            for name in state.get("render", ()):
                modifier = obj.modifiers.get(name)
                if modifier is not None:
                    modifier.show_render = True
            del obj[_FROZEN]
            if isinstance(baked, bpy.types.Mesh) and baked.users == 0:
                bpy.data.meshes.remove(baked)
        else:
            obj.hide_viewport = bool(state["hide_viewport"])
            del obj[_FROZEN]
        thawed += 1
    if not thawed:
        raise ValueError(f"no frozen rigs with token {token!r} (thawed already?)")
    return thawed
