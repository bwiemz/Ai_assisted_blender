# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""What can be wrong with an object besides its mesh, with several objects together, and with the scene."""

from __future__ import annotations

import math
import os
from collections import defaultdict
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import bpy
import numpy as np
from mathutils import Matrix, Vector

from .. import contact
from ._mesh import Found

__all__ = ("ENGINE_CHECKS", "airy", "extent", "length", "lost_pictures", "object_checks", "scene_checks", "thin",
           "together", "uses_uv")

#: What the export checks look for that nothing else here does.
ENGINE_CHECKS = ("NGONS", "TOO_MANY_INFLUENCES", "UNWEIGHTED_VERTICES", "LEAF_BONES", "MULTIPLE_ROOT_BONES",
                 "ARMATURE_NOT_AT_ORIGIN", "TEXTURE_NOT_POWER_OF_TWO", "KEYED_DEFORM_DROPPED")
#: In metres: smaller or larger than this all together is seldom meant.
_TINY, _HUGE = 0.01, 5000.0
#: How many files are looked at in search of lost pictures.
_FILES = 20_000


def length(metres: float) -> str:
    """A length as a person would say it."""
    size = abs(metres)
    if size >= 1000.0:
        return f"{size / 1000.0:.3g} km"
    if size >= 1.0:
        return f"{size:.3g} m"
    return f"{size * 100.0:.3g} cm" if size >= 0.01 else f"{size * 1000.0:.2g} mm"


def extent(objects: Sequence[bpy.types.Object]) -> tuple[Vector, Vector]:
    """The lowest and highest corner of some objects together."""
    corners = np.array([obj.matrix_world @ Vector(corner) for obj in objects for corner in obj.bound_box])
    return Vector(corners.min(axis=0)), Vector(corners.max(axis=0))


def _nodes(tree: bpy.types.NodeTree | None, seen: set[int]) -> Iterator[tuple[bpy.types.NodeTree, bpy.types.Node]]:
    if tree is None or tree.as_pointer() in seen:
        return
    seen.add(tree.as_pointer())
    for node in tree.nodes:
        yield tree, node
        if isinstance(node, bpy.types.ShaderNodeGroup):
            yield from _nodes(node.node_tree, seen)


def _shading(obj: bpy.types.Object) -> Iterator[tuple[bpy.types.NodeTree, bpy.types.Node]]:
    """The nodes of all an object's materials."""
    seen: set[int] = set()
    for slot in obj.material_slots:
        if slot.material is not None:
            yield from _nodes(slot.material.node_tree, seen)


def airy(obj: bpy.types.Object) -> bool:
    """Whether it is only a volume, such as mist or smoke: its mesh is no surface."""
    outputs = [node for _, node in _shading(obj) if isinstance(node, bpy.types.ShaderNodeOutputMaterial)]
    return bool(outputs) and not any(node.inputs["Surface"].is_linked for node in outputs)


def uses_uv(obj: bpy.types.Object) -> bool:
    """Whether its materials put pictures on it by a UV map."""
    for _, node in _shading(obj):
        if isinstance(node, bpy.types.ShaderNodeTexImage):
            vector = node.inputs["Vector"]
            source = vector.links[0].from_socket if vector.links else None
            if source is None or source.name == "UV" or isinstance(source.node, bpy.types.ShaderNodeUVMap):
                return True
            if isinstance(source.node, bpy.types.ShaderNodeMapping):
                before = source.node.inputs["Vector"].links
                if before and before[0].from_socket.name == "UV":
                    return True
    return False


def lost_pictures(obj: bpy.types.Object) -> list[bpy.types.Image]:
    """The pictures of its materials whose files are gone."""
    lost: dict[str, bpy.types.Image] = {}
    for _, node in _shading(obj):
        image = node.image if isinstance(node, bpy.types.ShaderNodeTexImage) else None
        if image is None or image.source != 'FILE' or image.packed_file or image.has_data:
            continue
        if not Path(bpy.path.abspath(image.filepath, library=image.library)).exists():
            lost[image.name_full] = image
    return list(lost.values())


def find_pictures(images: Sequence[bpy.types.Image]) -> dict[str, Path]:
    """Where files of the names of ``images`` are, in the folder of this .blend file and those below it."""
    if not bpy.data.filepath:
        return {}
    wanted = {bpy.path.basename(image.filepath).lower(): image.name_full for image in images}
    found: dict[str, Path] = {}
    looked = 0
    for folder, _, files in os.walk(Path(bpy.data.filepath).parent):
        for file in files:
            if file.lower() in wanted:
                _ = found.setdefault(wanted[file.lower()], Path(folder) / file)
        looked += len(files) + 1
        if looked > _FILES or len(found) == len(wanted):
            break
    return found


def _lights_itself(objects: Sequence[bpy.types.Object]) -> bool:
    """Whether any material gives light."""
    for obj in objects:
        for _, node in _shading(obj):
            if isinstance(node, bpy.types.ShaderNodeEmission):
                return True
            if isinstance(node, bpy.types.ShaderNodeBsdfPrincipled):
                power, color = node.inputs["Emission Strength"], node.inputs["Emission Color"]
                if (power.is_linked or power.default_value > 0.0) and (
                        color.is_linked or max(color.default_value[:3]) > 0.0):
                    return True
    return False


def _dark(world: bpy.types.World | None) -> bool:
    if world is None:
        return True
    if world.node_tree is None:
        return max(world.color) < 0.001
    for node in world.node_tree.nodes:
        if node.type == 'BACKGROUND' and node.outputs[0].is_linked:
            color, power = node.inputs["Color"], node.inputs["Strength"]
            if color.is_linked or power.is_linked or max(color.default_value[:3]) * power.default_value > 0.001:
                return False
    return True


def object_checks(obj: bpy.types.Object, mesh: bpy.types.Mesh | None, use: str, budget: int) -> Iterator[Found]:
    """What is wrong with one object, its evaluated mesh given."""
    lost = lost_pictures(obj)
    if lost:
        there = find_pictures(lost)
        yield Found("MISSING_PICTURE", len(lost), data={"images": lost, "there": there, "fixable": bool(there)})
    faces = 0 if mesh is None else len(mesh.polygons)
    if mesh is not None and not faces:
        if not len(mesh.vertices) and not obj.modifiers:
            yield Found("NO_FACES", 1)
        return
    if mesh is not None:
        if not mesh.uv_layers:
            if uses_uv(obj):
                yield Found("NO_PICTURE_MAP", 1)
            elif use == "GAME":
                yield Found("NO_UV", 1)
        triangles = len(mesh.loops) - 2 * faces
        if triangles > budget:
            yield Found("HEAVY", triangles, data={"budget": f"{budget:,}", "ratio": budget / triangles})
        if not any(mesh.materials) and not any(slot.material for slot in obj.material_slots):
            yield Found("NO_MATERIAL", 1)
    yield from _placing(obj, mesh)
    if obj.hide_render and obj.display_type in {'SOLID', 'TEXTURED'} and not obj.name.startswith(("UCX_", "UBX_")):
        yield Found("NOT_RENDERED", 1)


def _placing(obj: bpy.types.Object, mesh: bpy.types.Mesh | None) -> Iterator[Found]:
    """Its scale and its origin."""
    scale = obj.scale
    own = isinstance(obj.data, (bpy.types.Mesh, bpy.types.Curve))
    keyed = obj.animation_data is not None and (obj.animation_data.action is not None
                                                or len(obj.animation_data.drivers))
    data = {"scale": " x ".join(f"{v:.3g}" for v in scale), "fixable": own and not keyed}
    even = max(abs(v) for v in scale) - min(abs(v) for v in scale)
    if scale[0] * scale[1] * scale[2] < 0.0:
        yield Found("MIRRORED_SCALE", 1, data=data)
    elif even > 0.01 * max(abs(v) for v in scale):
        yield Found("UNEVEN_SCALE", 1, data=data)
    elif abs(scale[0] - 1.0) > 1e-4:
        yield Found("SCALE", 1, data=data)
    if mesh is None or obj.parent is not None or any(m.type == 'ARMATURE' for m in obj.modifiers):
        return
    low, high = extent([obj])
    outside = Vector([max(a - p, p - b, 0.0) for a, p, b in zip(low, obj.matrix_world.translation, high, strict=True)])
    if outside.length > 3.0 * (high - low).length > 0.0:
        alone = obj.data is not None and obj.data.users == 1 and not keyed
        yield Found("FAR_ORIGIN", 1, data={"gap": length(outside.length), "fixable": alone})


def thin(obj: bpy.types.Object, mesh: bpy.types.Mesh, least: float, unit: float) -> Found | None:
    """Where walls are thinner than ``least`` millimetres, looked at in some thousand places."""
    faces = len(mesh.polygons)
    area = np.empty(faces, dtype=np.float32)
    mesh.polygons.foreach_get("area", area)
    if not faces or area.sum() <= 0.0:
        return None
    share = np.cumsum(area.astype(np.float64))
    places = np.unique(np.searchsorted(share, (np.arange(3000) + 0.5) / 3000 * share[-1]))
    world = np.array(obj.matrix_world.to_3x3())
    small: list[int] = []
    lowest = least
    for index in places:
        face = mesh.polygons[int(index)]
        way = -face.normal
        reach = float(np.linalg.norm(world @ np.array(way))) * unit * 1000.0  # millimetres a local unit is long
        start = face.center + way * (1e-5 / max(reach, 1e-9) + 1e-6)
        hit, _, normal, _ = obj.ray_cast(start, way, distance=least / max(reach, 1e-9))
        if hit and normal.dot(way) > 0.5:
            at = obj.ray_cast(start, way, distance=least / max(reach, 1e-9))[1]
            small.append(int(index))
            lowest = min(lowest, (at - face.center).length * reach)
    if area[small].sum() < 0.002 * share[-1]:
        return None
    return Found("THIN", len(small), "FACE", np.array(small), {"least": least, "thinnest": lowest})


# -- Several together --------------------------------------------------------------------------------


def _twice(objects: Sequence[bpy.types.Object]) -> Iterator[tuple[bpy.types.Object, Found]]:
    """Objects that are the same as one before them, in the same place."""
    alike: dict[Any, list[bpy.types.Object]] = defaultdict(list)
    for obj in objects:
        mesh = obj.data
        if isinstance(mesh, bpy.types.Mesh) and mesh.polygons:
            place = tuple(round(v, 4) for row in obj.matrix_world for v in row)
            alike[place, len(mesh.vertices), len(mesh.polygons), len(obj.modifiers)].append(obj)
    for group in alike.values():
        shapes: dict[Any, bpy.types.Object] = {}
        for obj in group if len(group) > 1 else ():
            mesh = obj.data
            assert isinstance(mesh, bpy.types.Mesh)
            points = np.empty(len(mesh.vertices) * 3, dtype=np.float32)
            mesh.vertices.foreach_get("co", points)
            first = shapes.setdefault(points.tobytes(), obj)
            if first is not obj:
                yield obj, Found("TWICE", 1, data={"other": first.name, "fixable": not obj.children})


def _normal(obj: bpy.types.Object, at: Vector) -> Vector:
    """Which way an object's surface faces at a point."""
    _, _, normal, _ = obj.closest_point_on_mesh(obj.matrix_world.inverted() @ at)
    return (obj.matrix_world.to_3x3().inverted().transposed() @ normal).normalized()


def _out_of_sight(obj: bpy.types.Object, at: Vector, lowest: float) -> bool:
    """Whether something is close before the surface at a point from nearly wherever it is seen."""
    scene, depsgraph = bpy.context.scene, bpy.context.evaluated_depsgraph_get()
    if scene is None:
        return False
    out = _normal(obj, at)
    if out.z < -0.9 and at.z < lowest + 0.001:
        return True  # what it all stands on
    turn = out.to_track_quat('Z', 'Y')
    reach = max(0.3, 0.5 * obj.dimensions.length)
    clear = 0
    for height in (0.95, 0.6, 0.25):
        for step in range(8):
            angle = math.radians(45.0 * step + 20.0)
            wide = math.sqrt(1.0 - height * height)
            way = turn @ Vector((wide * math.cos(angle), wide * math.sin(angle), height))
            clear += not scene.ray_cast(depsgraph, at + out * 0.0005, way, distance=reach)[0]
    return clear < 4


def together(objects: Sequence[bpy.types.Object]) -> Iterator[tuple[bpy.types.Object, Found]]:
    """What is wrong between objects."""
    twice = list(_twice(objects))
    yield from twice
    copies = {obj.name for obj, _ in twice}
    solid = [obj for obj, faces in contact.triangle_counts([obj for obj in objects if obj.type == 'MESH']).items()
             if faces and obj.name not in copies]
    if not solid:
        return
    lowest = extent(solid)[0].z
    report = contact.report(solid, limit=1000, ground=lowest)
    for entry in report["floating"]:
        gap, held = entry["gap"], [bpy.data.objects[name] for name in entry["objects"]]
        low, high = extent(held)
        rigged = any(m.type == 'ARMATURE' for obj in held for m in obj.modifiers)
        if gap is None or rigged or gap < max(0.002, 0.005 * (high - low).length):
            continue
        under = "the ground" if entry["above"] == "GROUND" else entry["above"]
        yield held[0], Found("FLOATING", len(held), data={"gap": length(gap), "under": under,
                                                         "objects": entry["objects"], "ground": lowest})
    seen: set[str] = set()
    for entry in report["z_fighting"]:
        pair = sorted((bpy.data.objects[entry[key]] for key in "ab"), key=lambda o: (max(o.dimensions), o.name))
        if pair[0].name in seen or copies & {pair[0].name, pair[1].name}:
            continue
        seen.add(pair[0].name)
        if _out_of_sight(pair[0], Vector(entry["at"]), lowest):
            continue
        yield pair[0], Found("FLICKER", 1, data={"other": pair[1].name, "at": entry["at"]})


def move_apart(obj: bpy.types.Object, at: Sequence[float]) -> None:
    """Bring its surface at a point a millimetre forward."""
    unit = max(bpy.context.scene.unit_settings.scale_length, 1e-9) if bpy.context.scene else 1.0
    obj.matrix_world = Matrix.Translation(_normal(obj, Vector(at)) * (0.001 / unit)) @ obj.matrix_world


def scene_checks(scene: bpy.types.Scene, objects: Sequence[bpy.types.Object], *, whole: bool) -> Iterator[Found]:
    """What is wrong with it all; ``whole`` when nothing was left out."""
    shapes = [obj for obj in objects if obj.type in {'MESH', 'CURVE', 'FONT', 'SURFACE', 'META'}
              and obj.dimensions.length > 0.0]
    if shapes:
        low, high = extent(shapes)
        size = max(high - low) * scene.unit_settings.scale_length
        if size < _TINY or size > _HUGE:
            steps = (100.0, 1000.0) if size < _TINY else (0.01, 0.001)
            best = min(steps, key=lambda step: abs(np.log(size * step)))
            yield Found("TINY" if size < _TINY else "HUGE", 1,
                        data={"size": length(size), "goal": length(size * best), "factor": best})
    if not whole or not shapes:
        return
    if scene.camera is None:
        yield Found("NO_CAMERA", 1)
    lamps = any(obj.type == 'LIGHT' and not obj.hide_render for obj in scene.objects)
    if not lamps and _dark(scene.world) and not _lights_itself(shapes):
        yield Found("NO_LIGHT", 1)
