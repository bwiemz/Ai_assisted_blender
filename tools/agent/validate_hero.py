# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Run the agent toolkit over a real character and record what it reports: mesh health,
snapshots, skin weights and deformation (the asset's own weights against ``agent.skin.bind``),
face normals and the face SDF, hair spring chains and their simulation, mesh maps, a layer
stack, the channel bake and an engine texture set, and UV checks.

Usage::

    blender -b --factory-startup --python tools/agent/validate_hero.py -- \\
        <character.fbx> <out_dir> [--name NAME] [--size PIXELS] [--strand-length METRES] [--blend]

The FBX is read, never written. Everything goes to ``out_dir``: ``results.json`` (each step's
status, seconds and numbers, or its error), the snapshot sheets, the bakes and the texture set
(and, with ``--blend``, the scene as ``validated.blend``).
A failed step is recorded and the next one runs. The character is expected to have UE
mannequin bone names, and materials named Body, Face and Hair (``--body``, ``--face`` and
``--hair`` name others).

The worktree's ``scripts/modules`` is put first on ``sys.path``, so the package validated is
the one beside this script, not the installed copy.
"""

import argparse
import contextlib
import json
import math
import sys
import time
import traceback
from collections.abc import Generator, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any


def _use_worktree_modules() -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "modules"))
    for name in [m for m in sys.modules if m == "agent" or m.startswith("agent.")]:
        del sys.modules[name]


_use_worktree_modules()

# The imports below must follow the path change above, which picks the package to validate.
import agent
import bmesh
import bpy
import numpy as np
from agent import face_sdf, health, normals, rig, skin, snapshot, uv
from agent.rig import SpringSettings
from agent.texture import (
    LayerStack,
    Mask,
    bake_channels,
    bake_mesh_maps,
    export_texture_set,
)
from mathutils import Euler, Matrix, Vector

_R = 0.5 ** 0.5

#: Probe -> (a ROM_HUMANOID pose's name, or bone rotations; the bone whose head shows where the
#: limb went; a pivot bone or None; the expected world direction for a character in an A or T
#: pose facing -Y with +Z up and its left on +X). Without a pivot the probe's move is checked;
#: with one, the direction from the pivot's head to the probe's once posed (where the limb ends
#: up pointing, which unlike the move does not depend on how the limb hangs at rest).
_POSE_PROBES: dict[str, tuple[str | dict[str, skin.BoneRotation], str, str | None, tuple[float, float, float]]] = {
    "arms_up": ("arms_up", "hand_l", None, (0.0, 0.0, 1.0)),
    "arms_forward": ("arms_forward", "lowerarm_l", "upperarm_l", (0.0, -1.0, 0.0)),  # the arm points forward
    "arms_down": ("arms_down", "hand_l", None, (-_R, 0.0, -_R)),  # in toward the body and down
    "elbow_flex_90": ({"lowerarm_l": ("flex", 90.0)}, "hand_l", "lowerarm_l", (0.0, -1.0, 0.0)),  # forearm forward
    "knee_bend_140": ("knee_bend_140", "foot_l", None, (0.0, _R, _R)),  # back and up
    "hip_flex_90": ("hip_flex_90", "foot_l", None, (0.0, -_R, _R)),  # forward and up
    "hip_abduct_45": ("hip_abduct_45", "foot_l", None, (1.0, 0.0, 0.0)),
    "spine_bend_30": ("spine_bend_30", "head", None, (0.0, -1.0, 0.0)),
    "spine_twist_45": ("spine_twist_45", "upperarm_l", None, (0.0, 1.0, 0.0)),  # the left shoulder turns back
    "neck_tilt_30": ("neck_tilt_30", "head", None, (1.0, 0.0, 0.0)),  # toward the character's left
}


class Recorder:
    """Each step's status, seconds and numbers (or error), written as JSON."""

    def __init__(self, out_dir: Path) -> None:
        self.out_dir: Path = out_dir
        self.steps: dict[str, dict[str, Any]] = {}

    @contextlib.contextmanager
    def step(self, name: str) -> Generator[dict[str, Any]]:
        entry: dict[str, Any] = {}
        start = time.perf_counter()
        try:
            yield entry
            entry["status"] = "ok"
        except Exception as error:  # noqa: BLE001 (a failed step is the finding: record it and go on)
            entry["status"] = "failed"
            entry["error"] = f"{type(error).__name__}: {error}"
            entry["traceback"] = traceback.format_exc(limit=8)
        entry["seconds"] = round(time.perf_counter() - start, 3)
        self.steps[name] = entry
        print(f"[validate] {name}: {entry['status']} ({entry['seconds']} s)"
              + (f" {entry['error']}" if "error" in entry else ""), flush=True)

    def write(self, header: Mapping[str, Any]) -> Path:
        path = self.out_dir / "results.json"
        path.write_text(json.dumps({**header, "steps": self.steps}, indent=1, default=str))
        return path


def _brief(value: Any, limit: int = 12) -> Any:
    """``value`` with long lists cut to their first ``limit`` items (and their count), and ID
    properties as plain dicts and lists."""
    for plain in ("to_dict", "to_list"):  # IDPropertyGroup, IDPropertyArray
        convert: Any = getattr(value, plain, None)
        if callable(convert):
            value = convert()
    if isinstance(value, Mapping):
        return {str(k): _brief(v, limit) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        items = [_brief(v, limit) for v in value[:limit]]
        return items if len(value) <= limit else {"count": len(value), "first": items}
    if isinstance(value, float):
        return round(value, 6)
    return value


def _scene() -> bpy.types.Scene:
    scene = bpy.context.scene
    assert scene is not None
    return scene


def _mesh(obj: bpy.types.Object) -> bpy.types.Mesh:
    if not isinstance(obj.data, bpy.types.Mesh):
        raise TypeError(f"{obj.name!r} is not a mesh object")
    return obj.data


def _copy(source: bpy.types.Object, name: str) -> bpy.types.Object:
    """A copy of ``source`` with a copy of its mesh, both named ``name``, linked to the scene."""
    obj, data = source.copy(), _mesh(source).copy()
    assert obj is not None and data is not None
    obj.data = data
    obj.name = data.name = name
    _scene().collection.objects.link(obj)
    return obj


def _delete_faces(bm: bmesh.types.BMesh, faces: Iterable[bmesh.types.BMFace]) -> None:
    geom: list[bmesh.types.BMVert | bmesh.types.BMEdge | bmesh.types.BMFace] = list(faces)
    bmesh.ops.delete(bm, geom=geom, context="FACES")


def _size(image: bpy.types.Image) -> tuple[int, int]:
    size = np.zeros(2, dtype=np.int32)
    image.size.foreach_get(size)
    return int(size[0]), int(size[1])


def _split(source: bpy.types.Object, material: str, name: str) -> bpy.types.Object:
    """A copy of ``source`` with only the faces of ``material`` (weights, modifiers and parent
    kept), linked to the scene."""
    index = next((i for i, slot in enumerate(source.material_slots)
                  if slot.material is not None and slot.material.name == material), None)
    if index is None:
        raise ValueError(f"{source.name!r} has no material {material!r}")
    obj = _copy(source, name)
    data = _mesh(obj)
    bm = bmesh.new()
    bm.from_mesh(data)
    _delete_faces(bm, [f for f in bm.faces if f.material_index != index])
    for face in bm.faces:
        face.material_index = 0
    bm.to_mesh(data)
    bm.free()
    kept = data.materials[index]
    data.materials.clear()
    data.materials.append(kept)
    return obj


def _keep_long_parts(obj: bpy.types.Object, min_length: float) -> dict[str, int]:
    """Delete the connected parts of ``obj`` shorter than ``min_length`` world units from top
    to bottom (a hair mesh's scalp cap and tufts), keeping the hanging strands."""
    data = _mesh(obj)
    scale = obj.matrix_world.to_scale().z
    bm = bmesh.new()
    bm.from_mesh(data)
    seen: set[int] = set()
    doomed: list[bmesh.types.BMFace] = []
    kept = 0
    for face in bm.faces:
        if face.index in seen:
            continue
        part: list[bmesh.types.BMFace] = []
        stack = [face]
        seen.add(face.index)
        while stack:
            current = stack.pop()
            part.append(current)
            for edge in current.edges:
                for other in edge.link_faces:
                    if other.index not in seen:
                        seen.add(other.index)
                        stack.append(other)
        heights = [v.co.z for f in part for v in f.verts]
        if (max(heights) - min(heights)) * scale < min_length:
            doomed += part
        else:
            kept += 1
    removed = len({f.index for f in doomed})
    _delete_faces(bm, doomed)
    bm.to_mesh(data)
    bm.free()
    return {"kept_parts": kept, "removed_faces": removed}


def _pose_sanity(arm: bpy.types.Object, poses: Mapping[str, Mapping[str, skin.BoneRotation]]) -> dict[str, Any]:
    """Each probe (``_POSE_PROBES``) against its expected direction, in world metres (``agrees``:
    the cosine is above 0.5). Poses are resolved on the rig as ``agent.skin.check_deformation``
    resolves them."""
    assert isinstance(arm.data, bpy.types.Armature) and arm.pose is not None
    view_layer = bpy.context.view_layer
    assert view_layer is not None
    world = arm.matrix_world
    bones = arm.pose.bones
    report: dict[str, Any] = {}
    view_layer.update()
    for name, (source, probe, pivot, expected) in _POSE_PROBES.items():
        pose = poses.get(source) if isinstance(source, str) else source
        needed = [probe, *([pivot] if pivot else []), *(pose or {})]
        if pose is None or any(b not in bones for b in needed):
            report[name] = {"skipped": "pose or bones missing"}
            continue

        def head(bone: str) -> Vector:
            return world @ bones[bone].matrix.translation

        rest = head(probe)
        before = {bone: bones[bone].matrix_basis.copy() for bone in pose}
        try:
            for bone, xyz in skin.resolve_pose(arm, pose).items():
                bones[bone].matrix_basis = Euler(tuple(math.radians(a) for a in xyz), "XYZ").to_matrix().to_4x4()
            view_layer.update()
            moved = head(probe) - rest
            measured = moved if pivot is None else head(probe) - head(pivot)
        finally:
            for bone, basis in before.items():
                bones[bone].matrix_basis = basis
            view_layer.update()
        cosine = measured.normalized().dot(Vector(expected)) if measured.length > 1e-6 else 0.0
        report[name] = {"probe": probe, "pivot": pivot, "moved_m": [round(c, 3) for c in moved],
                        "measured": [round(c, 3) for c in measured], "expected": expected,
                        "cosine": round(cosine, 3), "agrees": cosine > 0.5}
    return report


def _deformation_summary(result: Mapping[str, Any]) -> dict[str, Any]:
    poses: Mapping[str, Mapping[str, Any]] = result["poses"]
    keys = ("max_stretch", "p99_stretch", "min_stretch", "overstretched_edges", "crushed_edges", "collapsed_faces",
            "new_intersections")
    return {"worst_pose": result["worst_pose"], "max_error": round(float(result["max_error"]), 3),
            "poses": {name: {k: _brief(p[k]) for k in keys if k in p} for name, p in poses.items()}}


def _sdf_agreement(obj: bpy.types.Object, image: bpy.types.Image, *, sweep_degrees: float = 180.0,
                   min_horizontal: float = 0.3) -> dict[str, Any]:
    """
    The baked face SDF against its definition, at each front-facing face's UV centre: with φ the
    shading normal's horizontal angle from the front (-Y) toward the character's left (+X), a
    texel is lit while the light's angle is below φ + 90°, so T = (φ + 90) / sweep. Faces turned
    away from the front are counted, not measured (where their UVs overlap the face's, the face
    owns the texels), as are faces whose normal is within ``min_horizontal`` of vertical (in its
    horizontal length), whose φ is ill-defined, and faces with no UV area, which own no texel.
    """
    mesh = _mesh(obj)
    uv_layer = mesh.uv_layers.active
    assert uv_layer is not None
    corners = len(mesh.loops)
    normals = np.zeros(corners * 3)
    mesh.corner_normals.foreach_get("vector", normals)
    to_world = np.array(obj.matrix_world.to_3x3().inverted().transposed())
    normals = normals.reshape(-1, 3) @ to_world.T
    uvs = np.zeros(corners * 2)
    uv_layer.uv.foreach_get("vector", uvs)
    starts = np.zeros(len(mesh.polygons), dtype=np.int32)
    mesh.polygons.foreach_get("loop_start", starts)
    face_normal = np.add.reduceat(normals, starts)
    uv_corners = uvs.reshape(-1, 2)
    face_uv = np.add.reduceat(uv_corners, starts) / np.diff(np.append(starts, corners))[:, None]
    # Twice each face's UV area, by the shoelace formula over its corners.
    following = np.arange(1, corners + 1)
    following[np.append(starts[1:], corners) - 1] = starts
    cross = uv_corners[:, 0] * uv_corners[following, 1] - uv_corners[following, 0] * uv_corners[:, 1]
    has_area = np.abs(np.add.reduceat(cross, starts)) > 1e-12
    face_normal /= np.maximum(np.linalg.norm(face_normal, axis=1), 1e-12)[:, None]
    forward, left = -face_normal[:, 1], face_normal[:, 0]
    facing = forward > 0.0
    steep = np.hypot(forward, left) < min_horizontal
    keep = facing & ~steep & has_area
    phi = np.degrees(np.arctan2(left, forward))
    expected = np.clip((phi + 90.0) / sweep_degrees, 0.0, 1.0)
    width, height = _size(image)
    pixels = np.zeros(width * height * 4, dtype=np.float32)
    image.pixels.foreach_get(pixels)
    columns = np.clip((face_uv[:, 0] * width).astype(int), 0, width - 1)
    rows = np.clip((face_uv[:, 1] * height).astype(int), 0, height - 1)
    sampled = pixels.reshape(height, width, 4)[rows, columns, 0].astype(np.float64)
    error = (sampled - expected)[keep]
    if not len(error):
        return {"faces": 0, "turned_away": int((~facing).sum()), "near_vertical": int((facing & steep).sum()),
                "no_uv_area": int((facing & ~steep & ~has_area).sum())}
    halves = {"u_below_half": face_uv[keep, 0] < 0.5, "u_above_half": face_uv[keep, 0] >= 0.5}
    worst = np.argsort(-np.abs(error))[:5]
    return {
        "faces": int(keep.sum()), "turned_away": int((~facing).sum()), "near_vertical": int((facing & steep).sum()),
        "no_uv_area": int((facing & ~steep & ~has_area).sum()),
        "mean_abs_error": round(float(np.abs(error).mean()), 4),
        "p95_abs_error": round(float(np.percentile(np.abs(error), 95)), 4),
        "share_within_0.05": round(float((np.abs(error) < 0.05).mean()), 4),
        "mean_error_by_half": {k: round(float(error[m].mean()), 4) if m.any() else None for k, m in halves.items()},
        "worst": [{"uv": [round(float(c), 3) for c in face_uv[keep][i]], "phi": round(float(phi[keep][i]), 1),
                   "expected": round(float(expected[keep][i]), 3), "baked": round(float(sampled[keep][i]), 3)}
                  for i in worst],
    }


def _save_preview(image: bpy.types.Image, path: Path, size: int) -> None:
    preview = image.copy()
    assert preview is not None
    try:
        preview.scale(size, size)
        preview.filepath_raw = str(path)
        preview.file_format = "PNG"
        preview.save()
    finally:
        bpy.data.images.remove(preview)


def _arguments(argv: Sequence[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="validate_hero.py", description=__doc__.split("\n\n")[0] if __doc__ else None)
    parser.add_argument("fbx", type=Path)
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--name", default=None, help="the character's name (default: the FBX name without SK_)")
    parser.add_argument("--size", type=int, default=1024, help="bake and SDF size in pixels")
    parser.add_argument("--cell", type=int, default=256, help="snapshot cell size in pixels")
    parser.add_argument("--strand-length", type=float, default=0.25,
                        help="hair parts at least this tall (metres) get spring chains")
    parser.add_argument("--body", default="Body")
    parser.add_argument("--face", default="Face")
    parser.add_argument("--hair", default="Hair")
    parser.add_argument("--auto-bone-orientation", action="store_true",
                        help="import with the FBX importer's automatic bone orientation")
    parser.add_argument("--blend", action="store_true", help="also save the scene as validated.blend")
    return parser.parse_args(list(argv))


def main(argv: Sequence[str]) -> int:
    args = _arguments(argv)
    fbx: Path = args.fbx.resolve()
    out: Path = args.out_dir.resolve()
    name: str = args.name or fbx.stem.removeprefix("SK_")
    out.mkdir(parents=True, exist_ok=True)
    rec = Recorder(out)
    made: dict[str, Any] = {}

    with rec.step("import") as entry:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.ops.import_scene.fbx(filepath=str(fbx), automatic_bone_orientation=args.auto_bone_orientation)
        arm = next(o for o in bpy.data.objects if o.type == "ARMATURE")
        full = next(o for o in bpy.data.objects if o.type == "MESH")
        made.update(arm=arm, full=full)
        assert isinstance(arm.data, bpy.types.Armature)
        mesh = _mesh(full)
        entry.update(armature=arm.name, bones=len(arm.data.bones), mesh=full.name, verts=len(mesh.vertices),
                     faces=len(mesh.polygons), materials=[s.material.name for s in full.material_slots if s.material],
                     automatic_bone_orientation=args.auto_bone_orientation)

    with rec.step("health") as entry:
        entry["report"] = _brief(health.report(made["full"], evaluated=False, texture_size=2048, max_pairs=10))

    with rec.step("snapshot") as entry:
        sheet = snapshot.multiview([made["full"]], views=("front", "right", "back", "three_quarter"),
                                   modes=("CLAY", "NORMAL", "ISLANDS"), size=args.cell, filepath=str(out / "multiview.png"))
        entry.update(_brief(sheet))

    with rec.step("split") as entry:
        for key, material in (("body", args.body), ("face", args.face), ("hair", args.hair)):
            obj = _split(made["full"], material, f"{name}_{material}")
            made[key] = obj
            entry[key] = {"verts": len(_mesh(obj).vertices), "faces": len(_mesh(obj).polygons)}

    with rec.step("pose_sanity") as entry:
        entry.update(_pose_sanity(made["arm"], skin.ROM_HUMANOID))
        measured = {k: v for k, v in entry.items() if isinstance(v, dict) and "agrees" in v}
        entry["agreeing"] = sum(1 for v in measured.values() if v["agrees"])
        if not measured:
            raise ValueError("no probe could run: the rig lacks the UE mannequin bones they use")
        if entry["agreeing"] < len(measured):
            raise ValueError(f"probes disagree: {', '.join(k for k, v in measured.items() if not v['agrees'])}")

    with rec.step("weights_existing") as entry:
        entry["full"] = _brief(skin.check_weights(made["full"], made["arm"]))
        entry["body"] = _brief(skin.check_weights(made["body"], made["arm"]))

    with rec.step("deformation_existing") as entry:
        entry.update(_deformation_summary(skin.check_deformation(made["body"], made["arm"])))

    with rec.step("bind") as entry:
        bound = _copy(made["body"], f"{name}_BodyBound")
        bound.vertex_groups.clear()
        made["bound"] = bound
        entry["bind"] = _brief(skin.bind(bound, made["arm"]))
        entry["weights"] = _brief(skin.check_weights(bound, made["arm"]))

    with rec.step("deformation_bound") as entry:
        entry.update(_deformation_summary(skin.check_deformation(made["bound"], made["arm"])))

    with rec.step("deformation_snapshot") as entry:
        for key in ("body", "bound"):
            sheet = snapshot.multiview([made[key]], views=("front", "three_quarter", "back"), modes=("ATTRIBUTE",),
                                       attribute="agent_deform_error", size=args.cell,
                                       filepath=str(out / f"deform_error_{key}.png"))
            entry[key] = sheet["filepath"]

    with rec.step("face_normals") as entry:
        face = made["face"]
        before = snapshot.multiview([face], views=("front", "three_quarter"), modes=("CLAY",), wire=False,
                                    size=args.cell, filepath=str(out / "face_before.png"))
        entry["turned_corners"] = normals.from_proxy(face, "ELLIPSOID")
        after = snapshot.multiview([face], views=("front", "three_quarter"), modes=("CLAY",), wire=False,
                                   size=args.cell, filepath=str(out / "face_after.png"))
        entry["sheets"] = [before["filepath"], after["filepath"]]

    with rec.step("face_sdf") as entry:
        path = out / "face_sdf.png"
        image = face_sdf.bake(made["face"], size=args.size, filepath=str(path))
        made["sdf"] = path
        _save_preview(image, out / "face_sdf_preview.png", 256)
        entry.update(file=str(path), size=list(_size(image)))
        entry["agreement"] = _sdf_agreement(made["face"], image)

    with rec.step("hair_chains") as entry:
        strands = made["hair"]
        entry.update(_keep_long_parts(strands, args.strand_length))
        arm = made["arm"]
        top = max((strands.matrix_world @ v.co).z for v in _mesh(strands).vertices)
        head = arm.matrix_world @ arm.data.bones["head"].head_local
        chains = rig.chains_from_strips(arm, strands, "head", root_hint=(head.x, head.y, top), bones_per_chain=5)
        made["chains"] = chains
        entry.update(chains=len(chains), bones=sum(len(c) for c in chains), first=chains[0] if chains else None)
        if not chains:
            raise ValueError(f"no hair chains: no strand is longer than {args.strand_length} m")

    with rec.step("springs") as entry:
        settings = SpringSettings(stiffness=1.0, drag=0.4, gravity_power=1.0, gravity_dir=(0.0, 0.0, -1.0),
                                  hit_radius=1.5)  # armature units: centimetres for a UE import
        if not made.get("chains"):
            raise ValueError("no hair chains to make springs of")
        joints = [rig.set_spring(made["arm"], chain, settings) for chain in made["chains"]]
        capsules = rig.fit_capsules(made["body"], made["arm"])
        entry.update(springs=len(joints), joints=sum(len(j) for j in joints), capsules=len(capsules))
        for fmt, file in (("VRMC_springBone", "springs_vrmc.json"), ("AGENT_UE", "springs_ue.json")):
            exported = rig.export_springbones(made["arm"], out / file, format=fmt)
            entry[fmt] = {"file": file, "bytes": (out / file).stat().st_size,
                          "keys": sorted(str(k) for k in exported)}

    with rec.step("simulate") as entry:
        arm = made["arm"]
        pelvis = arm.pose.bones["pelvis"]
        # Turn the body about the world vertical (in the pelvis's own axes) so the springs swing.
        axis = (pelvis.bone.matrix_local.to_3x3().inverted() @ Vector((0.0, 0.0, 1.0))).normalized()
        pelvis.rotation_mode = "QUATERNION"
        scene = _scene()
        for frame, degrees in ((1, 0.0), (20, 60.0), (40, -60.0), (60, 0.0)):
            pelvis.rotation_quaternion = Matrix.Rotation(math.radians(degrees), 4, axis).to_quaternion()
            pelvis.keyframe_insert("rotation_quaternion", frame=frame)
        scene.frame_set(1)
        result = rig.simulate_springs(arm, frames=60, bake=True)
        entry.update(_brief(result, limit=4))

    with rec.step("mesh_maps") as entry:
        maps = bake_mesh_maps(made["body"], size=args.size, maps=("AO", "CURVATURE", "THICKNESS"), samples=32,
                              ao_distance=0.1, out_dir=str(out / "mesh_maps"))
        made["ao"] = maps["AO"].name
        entry.update({key: {"image": image.name, "coverage": _brief(image.get("agent_mesh_map"))}
                      for key, image in maps.items()})

    with rec.step("layer_stack") as entry:
        slot = made["body"].material_slots[0].material
        assert slot is not None
        stack = LayerStack.create(slot)
        layers = [stack.add_fill("Base", {"base_color": (0.8, 0.78, 0.76, 1.0), "roughness": 0.6, "metallic": 0.0})]
        albedo = fbx.parent / "Textures" / f"T_{name}_{args.body}.png"
        if albedo.exists():
            layers.append(stack.add_image("Albedo", str(albedo), {"base_color": "RGB"}))
        layers.append(stack.add_fill("Cavity", {"base_color": (0.35, 0.3, 0.32, 1.0)}, blend="MULTIPLY", opacity=0.6,
                                     mask=Mask("MESH_MAP", made["ao"], invert=True, levels=(0.4, 1.0))))
        entry.update(layers=layers, albedo=str(albedo) if albedo.exists() else None)
        if not albedo.exists():
            entry["note"] = f"no albedo at {albedo}: the stack has no image layer"

    with rec.step("bake_channels") as entry:
        baked = bake_channels(made["body"], size=args.size, out_dir=str(out / "bake"))
        made["baked"] = baked
        entry["files"] = {k: Path(v).name for k, v in baked.items()}

    with rec.step("texture_set") as entry:
        written = export_texture_set({**made["baked"], "face_sdf": str(made["sdf"])}, str(out / "export"), name,
                                     preset="UE_ANIME")
        entry["files"] = {k: {"file": Path(v).name, "bytes": Path(v).stat().st_size} for k, v in written.items()}

    with rec.step("uv") as entry:
        density = uv.texel_density(made["body"], 2048)
        entry["texel_density_2k"] = {k: _brief(density[k]) for k in ("min", "max", "mean", "stdev")}
        entry["islands"] = len(density["islands"])
        entry["distortion"] = _brief(uv.distortion(made["body"], worst=3))
        entry["overlaps"] = _brief(uv.overlaps(made["body"]))

    if args.blend:
        with rec.step("save_blend") as entry:
            result = bpy.ops.wm.save_as_mainfile(filepath=str(out / "validated.blend"))
            if "FINISHED" not in result or not (out / "validated.blend").exists():
                raise RuntimeError(f"saving validated.blend returned {sorted(result)}")
            entry["file"] = "validated.blend"

    header = {"character": name, "fbx": fbx.name, "blender": bpy.app.version_string,
              "agent_core": agent.core_version, "size": args.size}
    print(f"[validate] wrote {rec.write(header)}", flush=True)
    return 0 if all(s["status"] == "ok" for s in rec.steps.values()) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []))
