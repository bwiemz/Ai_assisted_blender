# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""Something broken as files for a game engine: how it came down, or its pieces for the engine to break itself."""

from __future__ import annotations

import json
import shutil
import tempfile
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import bmesh
import bpy
import numpy as np
import numpy.typing as npt
from bpy_extras import anim_utils
from mathutils import Matrix

from .._breakage import KINDS
from ..mocap._pose import channelbag
from ._cells import hull
from ._flat import Flat, Layer, join
from ._out import Broken, rest_of
from ._sim import CONSTANT, LINEAR, changes, curve, strengths, turns

__all__ = ("FORMAT", "WHAT", "write")

Floats = npt.NDArray[np.float64]
Ints = npt.NDArray[np.int64]
FORMAT = "AGENT_BROKEN/1"
#: What can be exported, and what it is.
WHAT = {
    "ANIMATION": "The break as it was simulated: one mesh with a bone for each piece, and the movement",
    "PIECES": "Loose pieces with colliders, their weights and what joins them, for the game's own physics",
}
_LAYOUT = "Export"
_CHANNELS = ("base_color", "roughness", "metallic", "normal")


@contextmanager
def _bench() -> Generator[bpy.types.Collection, None, None]:
    """A collection for what is made only to be written; gone after, with all in it."""
    collection = bpy.data.collections.new("Export")
    bpy.context.scene.collection.children.link(collection)
    try:
        yield collection
    finally:
        objects = list(collection.objects)
        data = [obj.data for obj in objects if obj.data is not None]
        actions = [obj.animation_data.action for obj in objects
                   if obj.animation_data is not None and obj.animation_data.action is not None]
        bpy.data.batch_remove(cast(Any, [*objects, collection]))
        bpy.data.batch_remove(cast(Any, list(dict.fromkeys([*data, *actions]))))


def _settled(flat: Flat, rest: Matrix) -> Flat:
    """A piece's surface where it stood in the whole."""
    matrix = np.array(cast(Any, rest))
    layers = dict(flat.layers)
    if "custom_normal" in layers:
        layer = layers["custom_normal"]
        layers["custom_normal"] = replace(layer, values=(layer.values @ matrix[:3, :3].T).astype(np.float32))
    return replace(flat, points=flat.points @ matrix[:3, :3].T + matrix[:3, 3], layers=layers)


def _laid_out(flat: Flat) -> npt.NDArray[np.float32]:
    """UVs without stretch: what faces the same way and hangs together, seen from straight ahead. They overlap yet."""
    facing, area, _middle = flat.normals()
    size, owners = len(flat.points), flat.owners
    side = np.abs(facing).argmax(axis=1)
    side = side * 2 + (facing[np.arange(len(side)), side] < 0.0)
    after = flat.corners[flat.next_corner()]
    keys = np.minimum(flat.corners, after) * size + np.maximum(flat.corners, after)
    order = np.argsort(keys, kind="stable")
    same = np.flatnonzero(np.diff(keys[order]) == 0)
    a, b = owners[order[same]], owners[order[same + 1]]
    for _round in range(4):  # a face that sticks out of its neighbours goes with them
        votes = np.zeros((len(side), 6))
        np.add.at(votes, (a, side[b]), area[b])
        np.add.at(votes, (b, side[a]), area[a])
        votes[np.arange(len(side)), side] += area
        # But not where it would be seen from its edge.
        ways = np.zeros((6, 3))
        ways[np.arange(6), np.arange(6) // 2] = np.where(np.arange(6) % 2, -1.0, 1.0)
        votes[facing @ ways.T < 0.35] = -1.0
        side = votes.argmax(axis=1)
    axis = (side // 2)[owners]
    pick = np.array([(1, 2), (0, 2), (0, 1)])[axis]
    uv = np.take_along_axis(flat.points[flat.corners], pick, axis=1)
    # Each side in a place of its own: an island ends where the UVs of two faces do not meet.
    return (uv + np.stack([side[owners] * 1000.0, np.zeros(len(owners))], axis=1)).astype(np.float32)


def _triangulated(mesh: bpy.types.Mesh) -> None:
    """Well-shaped triangles: the needles an engine may make of many-cornered faces have no tangents to light them by."""
    work = bmesh.new()
    try:
        work.from_mesh(mesh)
        _ = bmesh.ops.triangulate(work, faces=[face for face in work.faces if len(face.verts) > 3], quad_method='BEAUTY',
                                  ngon_method='BEAUTY')
        work.to_mesh(mesh)
    finally:
        work.free()


def _pictures(whole: bpy.types.Object, size: int, folder: str) -> dict[str, str]:
    from .. import texture, uv

    _ = uv.pack([whole], _LAYOUT, texture_size=size, margin_px=4)
    return texture.bake_channels(whole, channels=_CHANNELS, size=size, uv_map=_LAYOUT, out_dir=folder)


def _only_layout(mesh: bpy.types.Mesh) -> None:
    """Without what only its materials in Blender read: engines take the first UV map."""
    for name in [layer.name for layer in mesh.uv_layers if layer.name != _LAYOUT]:
        mesh.uv_layers.remove(mesh.uv_layers[name])
    for name in [a.name for a in mesh.attributes if a.name.startswith("agent_")]:
        mesh.attributes.remove(mesh.attributes[name])


def _object(collection: bpy.types.Collection, name: str, data: bpy.types.Mesh | bpy.types.Armature) -> bpy.types.Object:
    obj = bpy.data.objects.new(name, data)
    collection.objects.link(obj)
    if obj.name != name:
        raise ValueError(f"{name!r} is taken by an object of the scene: give the export another name")
    return obj


def _skeleton(collection: bpy.types.Collection, broken: Broken, names: Sequence[str], size: float) -> bpy.types.Object:
    from ..rig.builder import _editing, _object_mode  # pyright: ignore[reportPrivateUsage]

    obj = _object(collection, f"{broken.empty.name} Skeleton", bpy.data.armatures.new("Broken"))
    with _object_mode(), _editing(obj) as data:
        root = data.edit_bones.new("root")
        root.head, root.tail = (0.0, 0.0, 0.0), (0.0, 0.05 * size, 0.0)
        for name, center in zip(names, broken.centers, strict=True):
            bone = data.edit_bones.new(name)
            bone.head = center
            bone.tail = center + (0.0, 0.05 * size, 0.0)
            bone.parent = root
    return obj


def _moves(broken: Broken, skeleton: bpy.types.Object, names: Sequence[str], title: str) -> bpy.types.Action:
    """The pieces' keyframes as those of the bones."""
    first, last = (int(v) for v in broken.record["frames"])
    times = np.arange(first, last + 1, dtype=np.float64)
    action = bpy.data.actions.new(title)
    slot = action.slots.new('OBJECT', skeleton.name)
    bag = channelbag(action, slot, create=True)
    action.use_frame_range = True
    action.frame_start, action.frame_end = first, last
    curve(bag, 'pose.bones["root"].location', 0, times[[0, -1]], np.zeros(2), CONSTANT)
    for obj, name in zip(broken.pieces, names, strict=True):
        rest = rest_of(obj)
        rows = np.tile(np.array([*rest.to_translation(), *rest.to_quaternion()]), (len(times), 1))
        animation = obj.animation_data
        own = (None if animation is None or animation.action is None or animation.action_slot is None
               else anim_utils.action_get_channelbag_for_slot(animation.action, animation.action_slot))
        moved = False
        for each in () if own is None else own.fcurves:
            if each.data_path in {"location", "rotation_quaternion"}:
                index = each.array_index + (0 if each.data_path == "location" else 3)
                rows[:, index] = [each.evaluate(time) for time in times]
                moved = True
        if not moved:
            continue
        rows[:, :3] -= np.array(rest.to_translation()[:])
        rows[:, 3:] /= np.maximum(np.linalg.norm(rows[:, 3:], axis=1), 1e-12)[:, None]
        rows[:, 3:] = turns(rows[:, 3:], np.array(rest.to_quaternion().conjugated()[:]))
        keep = changes(rows, 1e-6)
        for index in range(7):
            path, at = ("location", index) if index < 3 else ("rotation_quaternion", index - 3)
            curve(bag, f'pose.bones["{name}"].{path}', at, times[keep], rows[keep, index], LINEAR)
    made = skeleton.animation_data_create()
    assert made is not None
    made.action, made.action_slot = action, slot
    return action


def _colliders(collection: bpy.types.Collection, obj: bpy.types.Object, shapes: Sequence[Floats]) -> None:
    """The convex shapes the piece fell apart with, named as ``agent.export`` finds them."""
    for index, points in enumerate(shapes):
        cell = hull(points, 1e-5 * float(np.ptp(points, axis=0).max()))
        if cell is None:
            continue
        mesh = bpy.data.meshes.new("Collider")
        mesh.from_pydata([tuple(p) for p in cell.points.tolist()], [], [list(face) for face in cell.faces])
        made = _object(collection, f"UCX_{obj.name}_{index:02d}", mesh)
        made.matrix_world = obj.matrix_world.copy()
        cast(Any, made)["agent_collision"] = {"of": obj.name, "kind": "CONVEX", "index": index}


def _facts(broken: Broken, names: Sequence[str], stem: str, target: str, what: str) -> dict[str, Any]:
    """What an engine needs to know of the pieces, with places in its own axes and units."""
    from ..export.engines import EXPORT_SETTINGS, to_engine

    turn = to_engine(target)
    shapes = [np.concatenate(broken.hulls(k)) for k in range(len(broken.pieces))]
    longest = np.array([np.ptp(points, axis=0).max() for points in shapes])
    bonds = strengths(broken, longest)

    def there(place: Floats) -> list[float]:
        return [round(float(v), 5) for v in turn @ place]

    return {
        "format": FORMAT, "name": stem, "target": target, "what": what,
        "per_meter": EXPORT_SETTINGS[target]["per_meter"],
        "pieces": [{"name": name, "kind": kind, "mass": round(float(mass), 5), "center": there(center),
                    "friction": KINDS[kind].friction, "bounce": KINDS[kind].bounce}
                   for name, kind, mass, center in zip(names, broken.kinds, broken.masses, broken.centers, strict=True)],
        "joints": [{"a": names[int(a)], "b": names[int(b)], "at": there(row[1:4]), "area": round(float(row[0]), 6),
                    "impulse": round(float(bond), 3)}
                   for (a, b), row, bond in zip(broken.links, broken.joints, bonds[:, 0], strict=True)],
    }


def write(broken: Broken, out_dir: Path, target: str, what: str, stem: str, pictures: int | None) -> dict[str, Any]:
    """The files. ``pictures``: the side in pixels of those of its materials; None: none are made."""
    from .. import export

    digits = max(3, len(str(len(broken.pieces) - 1)))
    names = [f"{'piece' if what == 'ANIMATION' else stem}_{number:0{digits}d}" for number in range(len(broken.pieces))]
    flats = [_settled(Flat.of(cast(bpy.types.Mesh, obj.data)), rest_of(obj)) for obj in broken.pieces]
    for flat in flats:
        flat.layers[_LAYOUT] = Layer("FLOAT2", "CORNER", _laid_out(flat))
    # Islands of two pieces share no corner, and so do not touch.
    joined = join(flats)
    joined.uv = (_LAYOUT, _LAYOUT)
    size = float(np.ptp(joined.points, axis=0).max())
    scratch = tempfile.mkdtemp(prefix="agent_broken_")
    try:
        with _bench() as collection:
            whole = _object(collection, f"{stem}_Broken", joined.to_mesh(stem))
            mesh = cast(bpy.types.Mesh, whole.data)
            _triangulated(mesh)
            files: dict[str, str] | None = None
            if pictures is not None and any(material is not None for material in mesh.materials):
                files = _pictures(whole, pictures, scratch)
                _only_layout(mesh)
            if what == "ANIMATION":
                skeleton = _skeleton(collection, broken, names, size)
                first = 0
                for name, flat in zip(names, flats, strict=True):
                    whole.vertex_groups.new(name=name).add(range(first, first + len(flat.points)), 1.0, 'REPLACE')
                    first += len(flat.points)
                whole.parent = skeleton
                cast(bpy.types.ArmatureModifier, whole.modifiers.new("Skeleton", 'ARMATURE')).object = skeleton
                action = _moves(broken, skeleton, names, f"{stem}_Break")
                manifest = export.export_asset([whole], target=target, out_dir=str(out_dir), name=stem, lods=False,
                                               animations=[action.name], textures=files)
            else:
                parts = _apart(collection, whole, broken, flats, names)
                manifest = export.export_asset(parts, target=target, out_dir=str(out_dir), name=stem, lods=False,
                                               textures=files)
                if "script" in manifest:  # Unreal's import script makes one mesh of all
                    path = Path(manifest["manifest_path"])
                    (path.parent / manifest.pop("script")).unlink()
                    kept = {key: value for key, value in manifest.items() if key != "manifest_path"}
                    _ = path.write_text(json.dumps(kept, indent=2) + "\n", encoding="utf-8")
        facts = out_dir / f"{manifest['name']}.pieces.json"
        _ = facts.write_text(json.dumps(_facts(broken, names, str(manifest["name"]), target, what), indent=1) + "\n",
                             encoding="utf-8")
        return {**manifest, "facts": str(facts)}
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


def _apart(collection: bpy.types.Collection, whole: bpy.types.Object, broken: Broken, flats: Sequence[Flat],
           names: Sequence[str]) -> list[bpy.types.Object]:
    """The pieces as objects with their origin in their middle, each with its colliders."""
    laid = Flat.of(cast(bpy.types.Mesh, whole.data))
    first = np.cumsum([0, *(len(flat.points) for flat in flats)])
    owner = np.searchsorted(first, laid.corners[laid.starts[:-1]], side="right") - 1
    faces = np.split(np.argsort(owner, kind="stable"), np.searchsorted(np.sort(owner), np.arange(1, len(flats))))
    parts: list[bpy.types.Object] = []
    for k, name in enumerate(names):
        flat = laid.take(faces[k])
        flat.points = flat.points - broken.centers[k]
        obj = _object(collection, name, flat.to_mesh(name))
        obj.matrix_world = Matrix.Translation(broken.centers[k].tolist())
        _colliders(collection, obj, broken.hulls(k))
        parts.append(obj)
    bpy.context.view_layer.update()
    return parts
