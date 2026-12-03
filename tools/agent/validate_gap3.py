# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Run the third gap list's tools over real assets and a dense sphere and record what they report:
animation layers over a retargeted walk (merged, then exported for UE5), an Edit Poly stack and
a mid-poly chamfer on a prop (exported for UE5), a baked VDM ornament and a curve insert of
studs on another prop, and a stroke, a VDM stamp and a checkpoint rollback on a sphere of
100M faces.

Usage::

    blender -b --factory-startup --python tools/agent/validate_gap3.py -- \\
        <assets_dir> <out_dir> [--dense-faces 100000000] [--cell 320] [--blend]

``assets_dir`` holds ``SK_Lyra.fbx`` (UE mannequin bone names, facing -Y), ``SM_Chest_Base.fbx``
and ``SM_Shrine.fbx`` from the Wanderlight project. They are read, never written: give scratch
copies. Everything goes to ``out_dir``:

- ``results.json``: each step's status, seconds and numbers, or its error, as
  ``validate_gap2.py`` writes it;
- the walk's BVH;
- the UE5 exports (``ue5_lyra/``, ``ue5_chest/``);
- the ornament's VDM (``ornament.exr``);
- snapshot sheets of the chest and the shrine, the shrine's face sets on a ramp;
- with ``--blend``, the asset scene as ``gap3.blend``.

A failed step is recorded and the next one runs. A step that cannot run here, such as the
dense sphere without the memory for it, is recorded as skipped. The exit code is 0 when no step
failed. The dense steps run last, after the asset scene is emptied. ``--dense-faces 0`` leaves
them out.

The worktree's ``scripts/modules`` is put first on ``sys.path``, so the package validated is
the one beside this script, not the installed copy.
"""

import argparse
import contextlib
import hashlib
import json
import math
import sys
import time
import traceback
from collections.abc import Generator, Mapping, Sequence
from pathlib import Path
from typing import Any


def _use_worktree_modules() -> None:
    here = Path(__file__).resolve().parent
    root = here.parents[1]
    sys.path.insert(0, str(root / "scripts" / "modules"))
    sys.path.insert(1, str(root / "tests" / "python" / "agent"))  # mocap_rigs: the test walk
    sys.path.insert(2, str(here))  # bench_sculpt: the dense sphere and its brush sizes
    for name in [m for m in sys.modules if m == "agent" or m.startswith("agent.")]:
        del sys.modules[name]


_use_worktree_modules()

# The imports below must follow the path change above, which picks the package to validate.
import _agent
import agent
import bmesh
import bpy
import numpy as np
from agent import (
    anim_layers,
    checkpoint,
    export,
    hardsurface,
    health,
    insert,
    mocap,
    modstack,
    sculpt,
    snapshot,
)
from bench_sculpt import (  # pyright: ignore[reportImplicitRelativeImport]  # a sibling script, on sys.path above
    arc,
    available_gb,
    dome,
    memory_gb,
    reset_peak,
    stamp_radius,
    stroke_radius,
)
from mathutils import Euler, Quaternion, Vector
from mocap_rigs import Body, build, cmu, key_walk

#: The upper arms' swing each way, degrees, about the side axis.
SWING = 20.0
#: The head's turn each way, degrees, about the vertical.
HEAD_TURN = 35.0
#: The head-turn layer's weight: below 1, so its keys are solved through its blend.
HEAD_WEIGHT = 0.75
#: How far below the shrine's basin rim the studs run, metres.
STUD_DROP = 0.05
#: Half the side of the ornament's stamp on the shrine, metres.
ORNAMENT_RADIUS = 0.14
#: Memory a dense step needs per million faces (Task 63's largest step at 100M without health
#: and snapshot was 13.1 GB, plus one positions array for the rollback's digest), and the
#: headroom left free beside it.
DENSE_GB_PER_MFACE = 0.145
DENSE_HEADROOM_GB = 3.0


class Skipped(Exception):
    """Raised in a step that cannot run on this machine: recorded as skipped, with the reason."""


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
        except Skipped as reason:
            entry["status"] = "skipped"
            entry["reason"] = str(reason)
        except Exception as error:  # noqa: BLE001 (a failed step is the finding: record it and go on)
            entry["status"] = "failed"
            entry["error"] = f"{type(error).__name__}: {error}"
            entry["traceback"] = traceback.format_exc(limit=8)
        entry["seconds"] = round(time.perf_counter() - start, 3)
        self.steps[name] = entry
        print(f"[validate] {name}: {entry['status']} ({entry['seconds']} s)"
              + (f" {entry['error']}" if "error" in entry else "")
              + (f" {entry['reason']}" if "reason" in entry else ""), flush=True)

    def skip(self, name: str, reason: str) -> None:
        """Record ``name`` as skipped without running it."""
        self.steps[name] = {"status": "skipped", "reason": reason, "seconds": 0.0}
        print(f"[validate] {name}: skipped {reason}", flush=True)

    def write(self, header: Mapping[str, Any]) -> Path:
        path = self.out_dir / "results.json"
        path.write_text(json.dumps({**header, "steps": self.steps}, indent=1, default=str))
        return path


def _brief(value: Any, limit: int = 12) -> Any:
    """``value`` with long lists cut to their first ``limit`` items (and their count), floats
    rounded, and ID properties as plain dicts and lists."""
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


def _evaluated(obj: bpy.types.Object) -> bpy.types.Mesh:
    """``obj``'s mesh with its modifiers applied, as the depsgraph has it now."""
    found = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    return _mesh(found)


def _select_only(obj: bpy.types.Object) -> None:
    view_layer = bpy.context.view_layer
    assert view_layer is not None
    for other in view_layer.objects:
        other.select_set(False)
    obj.select_set(True)
    view_layer.objects.active = obj


def _import(fbx: Path, **options: Any) -> list[bpy.types.Object]:
    """Import ``fbx`` into the scene; the objects it made."""
    before = set(bpy.data.objects)
    result = bpy.ops.import_scene.fbx(filepath=str(fbx), **options)
    if "FINISHED" not in result:
        raise RuntimeError(f"the FBX importer returned {sorted(result)} for {fbx.name}")
    return [o for o in bpy.data.objects if o not in before]


def _positions(mesh: bpy.types.Mesh) -> np.ndarray:
    co = np.empty(len(mesh.vertices) * 3, dtype=np.float32)
    mesh.vertices.foreach_get("co", co)
    return co.reshape(-1, 3)


def _face_values(mesh: bpy.types.Mesh, name: str) -> np.ndarray | None:
    """An int or bool face attribute's values, or None when the mesh has no such attribute."""
    found = mesh.attributes.get(name)
    if found is None or found.domain != 'FACE':
        return None
    values = np.zeros(len(mesh.polygons), dtype=np.int32)
    found.data.foreach_get("value", values)
    return values


# ---------------------------------------------------------------------------------------------
# Animation layers on a retargeted walk


def _walk_bvh(path: Path) -> int:
    """Key the test walk on a CMU-named skeleton, write it with Blender's BVH exporter and
    remove the skeleton. Returns the last frame."""
    body = Body(spine=3, neck=2, hip_joints=True, arm_angle=45.0)
    rig = build("CMU", cmu, body)
    _ = key_walk(rig, body, start=1, steps=6, half=12)
    last = 1 + 6 * 12
    scene = _scene()
    scene.frame_start, scene.frame_end = 1, last
    _select_only(rig)
    result = bpy.ops.export_anim.bvh(filepath=str(path), frame_start=1, frame_end=last, rotate_mode="ZXY")
    if "FINISHED" not in result:
        raise RuntimeError(f"the BVH exporter returned {sorted(result)}")
    action = rig.animation_data.action if rig.animation_data else None
    data = rig.data
    bpy.data.objects.remove(rig)
    if isinstance(data, bpy.types.Armature):
        bpy.data.armatures.remove(data)
    if action is not None:
        bpy.data.actions.remove(action)
    return last


def _quaternion(rotation: Sequence[float], mode: str) -> Quaternion:
    """A rotation as ``anim_layers.evaluate`` gives it (wxyz, or Euler in ``mode``)."""
    if len(rotation) == 4:
        return Quaternion(tuple(rotation))
    return Euler(tuple(rotation), mode).to_quaternion()


def _rotation_value(rotation: Quaternion, mode: str) -> tuple[float, ...]:
    """``rotation`` as ``anim_layers.key`` takes it for a bone in ``mode``."""
    if mode == "QUATERNION":
        return (rotation.w, rotation.x, rotation.y, rotation.z)
    return tuple(rotation.to_euler(mode))  # pyright: ignore[reportArgumentType]  # as above


def _turn_degrees(a: Sequence[float], b: Sequence[float]) -> float:
    """The angle between two unit quaternions (wxyz), degrees, in float64 (acos near 1 is too
    coarse to tell a match from a tenth of a degree)."""
    qa, qb = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    qa, qb = qa / np.linalg.norm(qa), qb / np.linalg.norm(qb)
    if float(qa @ qb) < 0.0:
        qb = -qb
    return math.degrees(2.0 * math.atan2(float(np.linalg.norm(qa - qb)), float(np.linalg.norm(qa + qb))))


def _pose_gap(a: Mapping[str, Mapping[str, Sequence[float]]], b: Mapping[str, Mapping[str, Sequence[float]]],
              modes: Mapping[str, str]) -> tuple[float, float, float]:
    """The largest location (m), rotation (degrees) and scale differences between two poses."""
    location = rotation = scale = 0.0
    for bone, channels in a.items():
        other = b[bone]
        location = max(location, max(abs(x - y) for x, y in zip(channels["location"], other["location"], strict=True)))
        scale = max(scale, max(abs(x - y) for x, y in zip(channels["scale"], other["scale"], strict=True)))
        qa, qb = (_quaternion(c["rotation"], modes[bone]) for c in (channels, other))
        rotation = max(rotation, _turn_degrees((qa.w, qa.x, qa.y, qa.z), (qb.w, qb.x, qb.y, qb.z)))
    return location, rotation, scale


def _world_pose(arm: bpy.types.Object, frames: Sequence[int]) -> np.ndarray:
    """Every bone's head and tail in world space at each of ``frames``, (frames, bones, 2, 3),
    with what plays starting from the rest pose (so nothing left over from a frame before sets
    a channel nothing keys)."""
    pose = arm.pose
    assert pose is not None
    scene = _scene()
    matrix = arm.matrix_world.copy()
    out = np.empty((len(frames), len(pose.bones), 2, 3))
    for i, frame in enumerate(frames):
        for bone in pose.bones:
            bone.location, bone.scale = (0.0, 0.0, 0.0), (1.0, 1.0, 1.0)
            bone.rotation_quaternion, bone.rotation_euler = (1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0)
        scene.frame_set(frame)
        for j, bone in enumerate(pose.bones):
            out[i, j, 0] = (matrix @ bone.head).to_tuple()
            out[i, j, 1] = (matrix @ bone.tail).to_tuple()
    return out


def _local_axis(arm: bpy.types.Object, bone: str, world: Vector) -> Vector:
    """The world direction ``world`` in ``bone``'s own axes as it lies at rest: a turn about it
    on top of the bone's pose turns it about ``world`` while the bone is near its rest."""
    data = arm.data
    assert isinstance(data, bpy.types.Armature)
    in_armature = (arm.matrix_world.to_3x3().inverted() @ world).normalized()
    return (data.bones[bone].matrix_local.to_3x3().inverted() @ in_armature).normalized()


def _below(arm: bpy.types.Object, roots: Sequence[str]) -> set[str]:
    """``roots`` and every bone under them."""
    pose = arm.pose
    assert pose is not None
    return {b.name for b in pose.bones if b.name in roots or any(p.name in roots for p in b.parent_recursive)}


def _export_ue5(objects: Sequence[bpy.types.Object], out: Path, name: str, entry: dict[str, Any],
                animations: Sequence[str] | bool = False) -> None:
    """Check, fix what blocks, export for UE5 and read the files back; fail unless they match."""
    issues = export.check(list(objects), target="UE5")
    counts: dict[str, int] = {}
    for issue in issues:
        counts[issue.code] = counts.get(issue.code, 0) + 1
    entry["issues"] = counts
    blocking = [i for i in issues if i.code == "TOO_MANY_INFLUENCES" and i.fix]
    if blocking:
        entry["fixed"] = len(blocking) - len(export.fix(blocking))
    start = time.perf_counter()
    manifest = export.export_asset(list(objects), target="UE5", out_dir=str(out), name=name, lods=False,
                                   animations=list(animations) if not isinstance(animations, bool) else animations)
    entry["export_seconds"] = round(time.perf_counter() - start, 3)
    entry["files"] = sorted(Path(str(f.get("path", ""))).name for f in manifest.get("files", []) if isinstance(f, dict))
    entry["manifest_issues"] = len(manifest.get("issues", []))
    checked = export.verify(manifest["manifest_path"])
    entry["verify_ok"] = checked["ok"]
    entry["checks"] = len(checked["checks"])
    entry["failed"] = _brief(checked.get("failed", []))
    if not checked["ok"]:
        raise ValueError(f"{len(checked.get('failed', []))} of {len(checked['checks'])} round-trip checks failed")


def lyra(rec: Recorder, fbx: Path, out: Path) -> None:
    made: dict[str, Any] = {}
    name = fbx.stem.removeprefix("SK_")

    with rec.step("lyra_import") as entry:
        objects = _import(fbx, automatic_bone_orientation=False)
        arm = next(o for o in objects if o.type == "ARMATURE")
        full = next(o for o in objects if o.type == "MESH")
        assert arm.pose is not None and isinstance(arm.data, bpy.types.Armature)
        missing = [b for b in ("upperarm_l", "upperarm_r", "hand_l", "hand_r", "head") if b not in arm.pose.bones]
        if missing:
            raise ValueError(f"no UE mannequin bones {missing}")
        modes = {bone.name: bone.rotation_mode for bone in arm.pose.bones}
        made.update(arm=arm, full=full, modes=modes)
        entry.update(armature=arm.name, bones=len(arm.data.bones), mesh=full.name, verts=len(_mesh(full).vertices),
                     rotation_modes=sorted(set(modes.values())))

    with rec.step("lyra_walk") as entry:
        arm = made["arm"]
        bvh = out / "walk.bvh"
        last = _walk_bvh(bvh)
        entry["bvh"] = {"file": bvh.name, "bytes": bvh.stat().st_size, "frames": last}
        result = bpy.ops.import_anim.bvh(filepath=str(bvh), axis_forward="Y", axis_up="Z", rotate_mode="NATIVE")
        if "FINISHED" not in result:
            raise RuntimeError(f"the BVH importer returned {sorted(result)}")
        source = bpy.context.object
        assert source is not None and source.type == "ARMATURE"
        start = time.perf_counter()
        walk = mocap.retarget(source, arm, name=f"{name}_Walk")
        entry["retarget_seconds"] = round(time.perf_counter() - start, 3)
        source.hide_render = True
        source.hide_set(True)
        first, end = (round(v) for v in walk.frame_range)
        scene = _scene()
        scene.frame_start, scene.frame_end = first, end
        made.update(walk=walk, frames=list(range(first, end + 1)))
        entry["frame_range"] = [first, end]

    with rec.step("lyra_layers") as entry:
        arm, modes, frames = made["arm"], made["modes"], made["frames"]
        bones = [bone.name for bone in arm.pose.bones]
        start = time.perf_counter()
        walk_alone = _world_pose(arm, frames)
        entry["sample_walk_seconds"] = round(time.perf_counter() - start, 3)
        start = time.perf_counter()
        swing = anim_layers.add_layer(arm, "ArmSwing", mode="ADDITIVE", bones=["upperarm_l", "upperarm_r"])
        turn = anim_layers.add_layer(arm, "HeadTurn", mode="OVERRIDE", weight=HEAD_WEIGHT, bones=["head"])
        entry["add_layers_seconds"] = round(time.perf_counter() - start, 3)
        side = {b: _local_axis(arm, b, Vector((1.0, 0.0, 0.0))) for b in ("upperarm_l", "upperarm_r")}
        up = _local_axis(arm, "head", Vector((0.0, 0.0, 1.0)))
        errors: list[float] = []
        start = time.perf_counter()
        # The arms swing opposite each other, changing sides every 12 frames (a step of the walk).
        for count, frame in enumerate(frames[::12]):
            below = anim_layers.evaluate(arm, frame, upto=anim_layers.BASE)
            pose: dict[str, dict[str, Sequence[float]]] = {}
            for bone, sign in (("upperarm_l", 1.0), ("upperarm_r", -1.0)):
                phase = sign * (1.0 if count % 2 == 0 else -1.0)
                rotation = (_quaternion(below[bone]["rotation"], modes[bone])
                            @ Quaternion(side[bone], math.radians(SWING) * phase))
                pose[bone] = {"rotation": _rotation_value(rotation, modes[bone])}
            errors.append(float(anim_layers.key(arm, swing, frame, pose)["error"]))
        # The head looks left, then right, over the walk, on top of what the layers below play.
        span = frames[-1] - frames[0]
        for frame, degrees in ((frames[0], 0.0), (frames[0] + span // 3, HEAD_TURN),
                               (frames[0] + 2 * span // 3, -HEAD_TURN), (frames[-1], 0.0)):
            below = anim_layers.evaluate(arm, frame, upto=swing)["head"]
            rotation = _quaternion(below["rotation"], modes["head"]) @ Quaternion(up, math.radians(degrees))
            pose = {"head": {"rotation": _rotation_value(rotation, modes["head"])}}
            errors.append(float(anim_layers.key(arm, turn, frame, pose)["error"]))
        entry["key_seconds"] = round(time.perf_counter() - start, 3)
        entry["keys"] = len(errors)
        entry["key_error_max"] = max(errors)
        entry["layers"] = [{k: e[k] for k in ("name", "mode", "weight") if k in e} for e in anim_layers.layers(arm)]
        start = time.perf_counter()
        made["stack"] = {f: anim_layers.evaluate(arm, f) for f in frames}
        entry["evaluate_seconds_per_frame"] = round((time.perf_counter() - start) / len(frames), 4)
        layered = _world_pose(arm, frames)
        made["layered"] = layered
        index = {b: i for i, b in enumerate(bones)}
        # What the layers did: how far the hands and the head's tip moved from the walk alone.
        moved = np.linalg.norm(layered - walk_alone, axis=-1)
        entry["layer_effect_cm"] = {b: round(100 * float(moved[:, index[b], 1].max()), 2)
                                    for b in ("hand_l", "hand_r", "head")}
        # The masks: bones outside the layers' reach play the walk as it was.
        reach = _below(arm, ("upperarm_l", "upperarm_r", "head"))
        others = [index[b] for b in bones if b not in reach]
        entry["masked_bones_moved_mm"] = round(1000 * float(moved[:, others].max()), 4) if others else None

    with rec.step("lyra_merge") as entry:
        arm, full, walk, modes, frames = made["arm"], made["full"], made["walk"], made["modes"], made["frames"]
        # Exporting the walk as it is would ship the Base layer without the layers over it.
        try:
            _ = export.export_asset([full, arm], target="UE5", out_dir=str(out / "ue5_refused"), name=name,
                                    lods=False, animations=[walk.name])
            entry["refused_before_merge"] = None
        except ValueError as error:
            entry["refused_before_merge"] = str(error)
        if entry["refused_before_merge"] is None:
            raise ValueError("the UE5 export took the Base layer of an armature with layers over it")
        start = time.perf_counter()
        merged = anim_layers.merge(arm, name=f"{name}_Walk_Layered")
        entry["merge_seconds"] = round(time.perf_counter() - start, 3)
        animation = arm.animation_data
        assert animation is not None
        entry.update(action=merged.name, active=animation.action == merged, tracks_left=len(animation.nla_tracks),
                     layers_left=len(anim_layers.layers(arm)))
        made["merged"] = merged
        gaps = [_pose_gap(made["stack"][f], anim_layers.evaluate(arm, f), modes) for f in frames]
        entry["channels_max"] = {"location_m": max(g[0] for g in gaps), "rotation_deg": max(g[1] for g in gaps),
                                 "scale": max(g[2] for g in gaps)}
        after = _world_pose(arm, frames)
        entry["world_max_mm"] = round(1000 * float(np.linalg.norm(after - made["layered"], axis=-1).max()), 4)

    with rec.step("lyra_export_ue5") as entry:
        arm, full = made["arm"], made["full"]
        _export_ue5([full, arm], out / "ue5_lyra", name, entry, animations=[made["merged"].name])


# ---------------------------------------------------------------------------------------------
# An Edit Poly stack and a mid-poly chamfer on the chest


def _chest_state(obj: bpy.types.Object) -> dict[str, Any]:
    """What the stack makes now: faces, the top's height and the bevel's faces."""
    mesh = _evaluated(obj)
    co = _positions(mesh)
    bevel = _face_values(mesh, "agent_made:Round:faces")
    top = _face_values(mesh, "agent_made:Raise:top")
    return {"faces": len(mesh.polygons), "top_z": round(float(co[:, 2].max()), 6),
            "bevel_faces": None if bevel is None else int(bevel.sum()),
            "raised_top_faces": None if top is None else int(top.sum())}


def chest(rec: Recorder, fbx: Path, out: Path, cell: int) -> None:
    made: dict[str, Any] = {}

    with rec.step("chest_modstack") as entry:
        objects = _import(fbx)
        obj = next(o for o in objects if o.type == "MESH")
        made["chest"] = obj
        top = float(_positions(_mesh(obj))[:, 2].max())
        entry.update(object=obj.name, faces=len(_mesh(obj).polygons), top_z=round(top, 6))
        # The lid's top: faces facing up within 4 mm of the highest point.
        lid = {"and": [{"normal": [0.0, 0.0, 1.0], "angle": 5.0}, {"box": [[-10.0, -10.0, top - 0.004], [10.0, 10.0, 10.0]]}]}
        start = time.perf_counter()
        entry["tagged"] = modstack.tag(obj, "Lid", select=lid)
        entry["raise"] = _brief(modstack.edit(obj, "EXTRUDE", select={"tag": "Lid"}, name="Raise", distance=0.02))
        entry["round"] = _brief(modstack.edit(obj, "BEVEL", select={"made_by": "Raise", "part": "top"}, name="Round",
                                              width=0.006, segments=2))
        entry["edit_seconds"] = round(time.perf_counter() - start, 3)
        before = _chest_state(obj)
        start = time.perf_counter()
        entry["raise_updated"] = _brief(modstack.update(obj, "Raise", distance=0.04))
        entry["update_seconds"] = round(time.perf_counter() - start, 3)
        after = _chest_state(obj)
        entry["before_update"], entry["after_update"] = before, after
        entry["stack"] = [{k: e[k] for k in ("name", "op", "type") if k in e} for e in modstack.stack(obj)]
        # The bevel downstream follows: same faces, still on the raised top, which rose 2 cm more.
        held = (before["bevel_faces"] or 0) > 0 and before["bevel_faces"] == after["bevel_faces"] \
            and before["faces"] == after["faces"] and abs(after["top_z"] - before["top_z"] - 0.02) < 1e-4
        entry["bevel_held"] = held
        if not held:
            raise ValueError(f"the bevel did not follow the extrude: {before} -> {after}")

    with rec.step("chest_mid_poly") as entry:
        obj = made["chest"]
        start = time.perf_counter()
        entry["shading_before"] = _brief(hardsurface.shading_report(obj))
        entry["shading_before_seconds"] = round(time.perf_counter() - start, 3)
        start = time.perf_counter()
        result = hardsurface.mid_poly(obj, width=0.004, segments=2)
        entry["mid_poly_seconds"] = round(time.perf_counter() - start, 3)
        entry["chamfer"] = _brief(result["chamfer"])
        entry["weighted_normals"] = result["weighted_normals"]
        entry["shading_after"] = _brief(result["shading"])
        entry["shading_after_triangulated"] = _brief(hardsurface.shading_report(obj, triangulate=True))
        entry["faces_after"] = len(_evaluated(obj).polygons)
        sheet = snapshot.multiview([obj], views=("front", "right", "three_quarter"), modes=("CLAY", "NORMAL"),
                                   size=cell, filepath=str(out / "chest.png"))
        entry["snapshot"] = _brief(sheet)

    with rec.step("chest_export_ue5") as entry:
        _export_ue5([made["chest"]], out / "ue5_chest", "Chest_Base", entry)


# ---------------------------------------------------------------------------------------------
# A VDM ornament and a curve insert of studs on the shrine


def _ornament(path: Path, entry: dict[str, Any]) -> None:
    """Sculpt an ornament on a VDM grid (a ring, and a knob in it hooked over toward +Y), bake
    it to ``path`` and record the map's extent."""
    grid = sculpt.vdm_grid("Ornament", resolution=64)
    ring = [[0.55 * math.cos(a), 0.55 * math.sin(a), 0.0] for a in np.linspace(0.0, 2.0 * math.pi, 33)]
    entry["ring"] = _brief(sculpt.stroke(grid, "DRAW", ring, 0.18, 0.6))
    entry["knob"] = _brief(sculpt.stroke(grid, "DRAW", [[-0.05, 0.0, 0.0], [0.05, 0.0, 0.0]], 0.3, 1.5))
    co = _positions(_mesh(grid))
    tip = co[int(np.argmax(co[:, 2]))]
    hook = [[float(tip[0]), float(tip[1]), float(tip[2])], [float(tip[0]), float(tip[1]) + 0.3, float(tip[2]) + 0.15]]
    entry["hook"] = _brief(sculpt.stroke(grid, "GRAB", hook, 0.25, 1.0))
    image = sculpt.bake_vdm(grid, path=str(path))
    size = np.zeros(2, dtype=np.int32)
    image.size.foreach_get(size)
    width, height = int(size[0]), int(size[1])
    pixels = np.empty(width * height * image.channels, dtype=np.float32)
    image.pixels.foreach_get(pixels)
    rgb = pixels.reshape(-1, image.channels)[:, :3]
    tangent = float(np.abs(rgb[:, :2]).max())
    entry["vdm"] = {"file": path.name, "size": [width, height], "bytes": path.stat().st_size,
                    "max_tangent": round(tangent, 4),
                    "normal_range": [round(float(rgb[:, 2].min()), 4), round(float(rgb[:, 2].max()), 4)]}
    if tangent < 0.05:
        raise ValueError(f"the ornament has no overhang to speak of: {entry['vdm']}")
    grid.hide_set(True)
    grid.hide_render = True


def _corners(face: bpy.types.MeshPolygon) -> np.ndarray:
    """The vertex indices of ``face``."""
    found = np.zeros(face.loop_total, dtype=np.int32)
    face.vertices.foreach_get(found)
    return found


def _rim_path(obj: bpy.types.Object, drop: float) -> tuple[list[list[float]], dict[str, Any]]:
    """The edge path along the top of the basin's outer wall, across its front half: the
    vertices of the edge loop around the top edge of the largest face facing -Y, from the left
    side round to the right, ``drop`` below it (world space)."""
    mesh = _mesh(obj)
    co = _positions(mesh).astype(np.float64)
    front = max((p for p in mesh.polygons if p.normal.y < -0.95), key=lambda p: p.area)
    corners = co[_corners(front)]
    top = float(corners[:, 2].max())
    reach = float(np.hypot(corners[:, 0], corners[:, 1]).min()) - 1e-3
    on_loop = (np.abs(co[:, 2] - top) < 1e-4) & (np.hypot(co[:, 0], co[:, 1]) >= reach) & (co[:, 1] < 0.0)
    loop = co[on_loop]
    loop = loop[np.argsort(np.arctan2(loop[:, 1], loop[:, 0]))]
    matrix = np.array(obj.matrix_world, dtype=np.float64)
    world = loop @ matrix[:3, :3].T + matrix[:3, 3]
    world[:, 2] -= drop
    length = float(np.linalg.norm(np.diff(world, axis=0), axis=1).sum())
    return world.tolist(), {"front_face": front.index, "rim_z": round(top, 4), "points": len(world),
                            "length_m": round(length, 4)}


def _stud(name: str, radius: float = 0.018, height: float = 0.02) -> bpy.types.Object:
    """A closed rivet: a 12-sided cylinder standing on its base at the origin, +Z out."""
    bm = bmesh.new()
    _ = bmesh.ops.create_cone(bm, cap_ends=True, segments=12, radius1=radius, radius2=radius, depth=height)
    for v in bm.verts:
        v.co.z += 0.5 * height
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    _scene().collection.objects.link(obj)
    obj.hide_set(True)
    obj.hide_render = True
    return obj


def _health(obj: bpy.types.Object) -> dict[str, Any]:
    found = health.report(obj, check_uv=False)
    return {k: _brief(found[k]) for k in ("verts", "faces", "boundary_edges", "non_manifold_edges",
                                           "degenerate_faces")} | {"self_intersections": found["self_intersections"]["pairs"]}


def _crop(obj: bpy.types.Object, lo: Sequence[float], hi: Sequence[float], name: str) -> bpy.types.Object:
    """A copy of ``obj`` keeping only the faces whose centres lie in the box ``lo``..``hi`` (object
    space), attributes and all: a close-up for a snapshot, which frames what it is given."""
    data = _mesh(obj).copy()
    assert data is not None
    bm = bmesh.new()
    bm.from_mesh(data)
    outside: list[bmesh.types.BMVert | bmesh.types.BMEdge | bmesh.types.BMFace] = [
        f for f in bm.faces if not all(lo[i] <= f.calc_center_median()[i] <= hi[i] for i in range(3))]
    bmesh.ops.delete(bm, geom=outside, context="FACES")
    bm.to_mesh(data)
    bm.free()
    crop = bpy.data.objects.new(name, data)
    crop.matrix_world = obj.matrix_world
    _scene().collection.objects.link(crop)
    return crop


def shrine(rec: Recorder, fbx: Path, out: Path, cell: int) -> None:
    made: dict[str, Any] = {}

    with rec.step("ornament_vdm") as entry:
        path = out / "ornament.exr"
        _ornament(path, entry)
        made["vdm"] = path

    with rec.step("shrine_stamp") as entry:
        objects = _import(fbx)
        obj = next(o for o in objects if o.type == "MESH")
        made["shrine"] = obj
        entry["health_before"] = _health(obj)
        # The studs' path, read now: the stamp splits the wall it runs along into small faces.
        made["path"] = _rim_path(obj, STUD_DROP)
        if "vdm" not in made:
            raise RuntimeError("no ornament (its step failed)")
        mesh = _mesh(obj)
        front = max((p for p in mesh.polygons if p.normal.y < -0.95), key=lambda p: p.area)
        corners = _positions(mesh)[_corners(front)]
        # On the basin's front wall, a little below its middle: clear of the studs along the rim.
        centre = obj.matrix_world @ Vector((float(corners[:, 0].mean()), float(corners[:, 1].mean()),
                                            float(corners[:, 2].min() + corners[:, 2].max()) / 2.0 - 0.03))
        entry["location"] = centre.to_tuple(4)
        start = time.perf_counter()
        entry["stamp"] = _brief(sculpt.vdm_stamp(obj, str(made["vdm"]), centre.to_tuple(), ORNAMENT_RADIUS))
        entry["stamp_seconds"] = round(time.perf_counter() - start, 3)
        entry["health_after"] = _health(obj)
        if not entry["stamp"]["verts_moved"]:
            raise ValueError("the stamp moved nothing")

    with rec.step("shrine_studs") as entry:
        obj = made["shrine"]
        if "path" not in made:
            raise RuntimeError("no stud path (the stamp's step failed before reading it)")
        points, entry["path"] = made["path"]
        stud = _stud("Stud")
        start = time.perf_counter()
        result = insert.along(obj, stud, points, spacing=0.12)
        entry["along_seconds"] = round(time.perf_counter() - start, 3)
        entry["along"] = _brief(result)
        sets = _face_values(_mesh(obj), ".sculpt_face_set")
        ids = _face_values(_mesh(obj), "agent_insert")
        entry["face_sets"] = None if sets is None else {str(k): int(v) for k, v in zip(*np.unique(sets, return_counts=True), strict=True)}
        entry["insert_ids"] = None if ids is None else len(set(ids.tolist()) - {0})
        entry["health_after"] = _health(obj)
        # JOIN keeps each stud its own closed shell, standing on the wall: which pairs touch.
        found = health.report(obj, check_uv=False, max_pairs=1_000_000)["self_intersections"]
        pairs = np.asarray(found["sample"], dtype=np.int64).reshape(-1, 2)
        if ids is not None and len(pairs):
            studs = (ids[pairs] != 0).sum(axis=1)
            entry["intersecting_pairs"] = {"wall_wall": int((studs == 0).sum()), "stud_wall": int((studs == 1).sum()),
                                           "stud_stud": int((studs == 2).sum()), "listed": len(pairs),
                                           "of": int(found["pairs"])}
        if not result["copies"]:
            raise ValueError("no studs were laid")

    with rec.step("shrine_snapshot") as entry:
        obj = made["shrine"]
        # No wire: the stamp's dense patch would draw as a solid block of edges.
        whole = snapshot.multiview([obj], views=("front", "three_quarter"), modes=("CLAY", "ATTRIBUTE"),
                                   attribute=".sculpt_face_set", size=cell, wire=False, filepath=str(out / "shrine.png"))
        entry["whole"] = _brief(whole)
        # Close up (a snapshot frames what it draws): the basin's front half with the studs along
        # its rim, their face set red on the ramp; and the ornament alone.
        for crop_name, lo, hi, modes, png in (
                ("BasinFront", (-1.45, -1.8, 0.2), (1.45, -0.4, 0.8), ("CLAY", "ATTRIBUTE"), "shrine_front.png"),
                ("Ornament", (-0.25, -1.6, 0.25), (0.25, -1.1, 0.6), ("CLAY", "NORMAL"), "shrine_ornament.png")):
            crop = _crop(obj, lo, hi, crop_name)
            sheet = snapshot.multiview([crop], views=("front", "three_quarter", "right"), modes=modes,
                                       attribute=".sculpt_face_set", size=2 * cell, wire=False, filepath=str(out / png))
            entry[crop_name] = _brief(sheet)
            data = crop.data
            bpy.data.objects.remove(crop)
            if isinstance(data, bpy.types.Mesh):
                bpy.data.meshes.remove(data)


# ---------------------------------------------------------------------------------------------
# A stroke, a VDM stamp and a checkpoint rollback at 100M faces


def _digest(obj: bpy.types.Object) -> str:
    """A hash of the mesh's positions: equal when every vertex is where it was."""
    co = _positions(_mesh(obj))
    found = hashlib.blake2b(memoryview(co), digest_size=16).hexdigest()
    del co
    return found


def dense(rec: Recorder, faces: int, vdm: Path) -> None:
    need = faces / 1e6 * DENSE_GB_PER_MFACE + DENSE_HEADROOM_GB
    made: dict[str, Any] = {}

    with rec.step("dense_make") as entry:
        free = available_gb()
        entry.update(faces_asked=faces, available_gb=round(free, 2), needed_gb=round(need, 2))
        if free < need:
            raise Skipped(f"{free:.1f} GB available, {need:.1f} GB needed")
        reset_peak()
        start = time.perf_counter()
        mesh = bpy.data.meshes.new("Dense")
        _ = _agent.make_dense(mesh, faces, shape="SPHERE")
        obj = bpy.data.objects.new("Dense", mesh)
        _scene().collection.objects.link(obj)
        _select_only(obj)
        view_layer = bpy.context.view_layer
        assert view_layer is not None
        view_layer.update()
        entry["make_seconds"] = round(time.perf_counter() - start, 3)
        verts = len(mesh.vertices)
        made.update(verts=verts)
        entry.update(faces=len(mesh.polygons), verts=verts, spatially_organized=sculpt.index_info(obj).get(
            "spatially_organized"), rss_gb=round(memory_gb(), 2))

    if "verts" not in made:
        for step in ("dense_stroke", "dense_stamp", "dense_rollback"):
            rec.skip(step, "no dense sphere")
        return
    verts: int = made["verts"]
    radius = stroke_radius(verts, 200_000)
    length = 19 * 0.2 * radius  # 20 dabs, as the bench strokes

    with rec.step("dense_stroke") as entry:
        obj = bpy.data.objects["Dense"]
        times: list[float] = []
        for start_deg in (0.0, 40.0):
            start = time.perf_counter()
            found = sculpt.stroke(obj, "DRAW", arc(start_deg, length), radius, 0.2)
            times.append(time.perf_counter() - start)
            entry["verts_moved"] = found["verts_moved"]
        entry.update(first_seconds=round(times[0], 3), second_seconds=round(times[1], 3), radius=round(radius, 6))

    with rec.step("dense_stamp") as entry:
        obj = bpy.data.objects["Dense"]
        source = str(vdm) if vdm.exists() else dome()
        entry["vdm"] = vdm.name if vdm.exists() else "dome (no ornament)"
        times = []
        for location in ([0.0, 0.0, 1.0], [0.0, -1.0, 0.0]):
            start = time.perf_counter()
            found = sculpt.vdm_stamp(obj, source, location, stamp_radius(verts, 500_000), densify=False)
            times.append(time.perf_counter() - start)
            entry["verts_moved"] = found["verts_moved"]
            entry["max_displacement"] = round(float(found["max_displacement"]), 6)
        entry.update(first_seconds=round(times[0], 3), second_seconds=round(times[1], 3))

    with rec.step("dense_rollback") as entry:
        obj = bpy.data.objects["Dense"]
        start = time.perf_counter()
        before = _digest(obj)
        entry["digest_seconds"] = round(time.perf_counter() - start, 3)
        start = time.perf_counter()
        name = checkpoint.push("before_stroke")
        entry["push_seconds"] = round(time.perf_counter() - start, 4)
        found = sculpt.stroke(obj, "DRAW", arc(80.0, length), radius, 0.2)
        stroked = _digest(obj)
        entry["held_gb"] = round(dict(checkpoint.list())[name] / 1024**3, 3)
        start = time.perf_counter()
        checkpoint.restore(name)
        entry["restore_seconds"] = round(time.perf_counter() - start, 4)
        obj = bpy.data.objects["Dense"]  # a data-block the stroke changed: the old reference is stale
        restored = _digest(obj)
        checkpoint.drop(name)
        entry.update(stroke_verts_moved=found["verts_moved"], stroke_changed=stroked != before,
                     rolled_back=restored == before, peak_rss_gb=round(memory_gb("VmHWM"), 2))
        if stroked == before or restored != before:
            raise ValueError(f"the rollback did not restore the positions (changed {stroked != before}, "
                             f"restored {restored == before})")


# ---------------------------------------------------------------------------------------------


def _arguments(argv: Sequence[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="validate_gap3.py", description=__doc__.split("\n\n")[0] if __doc__ else None)
    parser.add_argument("assets", type=Path, help="the directory holding SK_Lyra.fbx, SM_Chest_Base.fbx and SM_Shrine.fbx")
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--dense-faces", type=int, default=100_000_000, help="the dense sphere's faces (0: none)")
    parser.add_argument("--cell", type=int, default=320, help="snapshot cell size in pixels")
    parser.add_argument("--blend", action="store_true", help="also save the asset scene as gap3.blend")
    return parser.parse_args(list(argv))


def main(argv: Sequence[str]) -> int:
    args = _arguments(argv)
    assets: Path = args.assets.resolve()
    out: Path = args.out_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    rec = Recorder(out)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    lyra(rec, assets / "SK_Lyra.fbx", out)
    chest(rec, assets / "SM_Chest_Base.fbx", out, args.cell)
    shrine(rec, assets / "SM_Shrine.fbx", out, args.cell)
    if args.blend:
        with rec.step("save_blend") as entry:
            result = bpy.ops.wm.save_as_mainfile(filepath=str(out / "gap3.blend"))
            if "FINISHED" not in result or not (out / "gap3.blend").exists():
                raise RuntimeError(f"saving gap3.blend returned {sorted(result)}")
            entry["file"] = "gap3.blend"
    if args.dense_faces > 0:
        bpy.ops.wm.read_factory_settings(use_empty=True)  # the assets' memory back before the sphere
        dense(rec, args.dense_faces, out / "ornament.exr")
    header = {"assets": sorted(p.name for p in assets.glob("*.fbx")), "blender": bpy.app.version_string,
              "agent_core": agent.core_version, "dense_faces": args.dense_faces}
    print(f"[validate] wrote {rec.write(header)}", flush=True)
    return 1 if any(s["status"] == "failed" for s in rec.steps.values()) else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []))
