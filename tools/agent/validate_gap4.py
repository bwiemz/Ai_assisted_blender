# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Run the fourth gap list's tools over real assets and record what they report.

Usage::

    blender -b --factory-startup --python tools/agent/validate_gap4.py -- \\
        <assets_dir> <out_dir> [--only karst,hair,shapes,motion,keys,head] [--target-faces 12000] \\
        [--texture-size 2048] [--height H] [--env-builder PATH] [--blend]

The steps, each recorded with its status, seconds and numbers (or its error):

- ``karst``: ``KarstCliff_Left_raw.glb`` (a Tripo cliff) through ``agent.ingest.ingest`` as a
  PROP: clean, normalize, retopo, unwrap, colour transfer and de-light;
- ``hair``: guides over ``retopo.anime_head``'s skull made into ribbons and clumps and checked
  against the head; ARKit shapes, the mouth's inside, and a lip-sync track from a timed sentence
  keyed onto them, with a sheet of the result;
- ``shapes``: a pagoda roof and a pointed arch from ``agent.shapes`` beside ResonantHorizon's
  hand-written ones (``add_octagonal_pagoda_eave`` and ``add_pointed_arch`` from
  ``env_builder.py``, as its own scenes call them): faces, quad share, texel-density spread,
  health, and a sheet;
- ``motion``: a WALK cycle and a range-of-motion sheet on ResonantHorizon's own rigged Kaelen
  (``SK_Kaelen.fbx``, UE5 mannequin bones), since neither generated character rigs by itself;
- ``keys``: the four result keys Gemini guessed wrong, read again;
- ``head``: snapshots of heads of 45k and 75k triangles (sizes whose wire came out solid black).

The characters (``Lyra_raw.glb``, ``Kaelen_raw.glb``) run as MCP jobs: see
``validate_gap4_mcp.py``, which calls ``character`` here inside each job.

``assets_dir`` holds the GLBs, ``concept_<name>_front.png`` and ``env_builder.py``; they are
read, never written: give scratch copies. Everything goes to ``out_dir``: ``results.json`` (each
step's record, as ``validate_gap3.py`` writes it), the sheets and snapshots, and with
``--blend`` the last scene as ``gap4.blend``. A failed step is recorded and the next one runs;
the exit code is 0 when no step failed.

The worktree's ``scripts/modules`` is put first on ``sys.path``, so the package validated is
the one beside this script, not the installed copy.
"""

from __future__ import annotations

import argparse
import contextlib
import importlib.util
import json
import math
import sys
import time
import traceback
from collections.abc import Callable, Generator, Mapping, Sequence
from pathlib import Path
from types import ModuleType
from typing import Any


def _use_worktree_modules() -> None:
    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root / "scripts" / "modules"))
    for name in [m for m in sys.modules if m == "agent" or m.startswith("agent.")]:
        del sys.modules[name]


_use_worktree_modules()

# The imports below must follow the path change above, which picks the package to validate.
import agent
import bmesh
import bpy
import numpy as np
from agent import (
    hair,
    health,
    image,
    ingest,
    lipsync,
    motion,
    reference,
    retopo,
    shapes,
    skin,
    snapshot,
    usd,
    uv,
)
from agent.rig import add_arkit_shapes
from mathutils import Vector

#: Bones of the UE5 mannequin a character's rig must have.
MANNEQUIN = ("root", "pelvis", "spine_01", "spine_05", "neck_01", "head", "clavicle_l", "upperarm_r", "lowerarm_l",
             "hand_r", "thigh_l", "calf_r", "foot_l", "ball_r")

#: The steps ``main`` runs in this process, in order.
STEPS = ("karst", "hair", "shapes", "motion", "keys", "head")

#: A sentence as a text-to-speech aligner times it: (word, start, end), seconds.
SENTENCE = (("mama", 0.10, 0.42), ("made", 0.42, 0.70), ("a", 0.70, 0.78), ("map", 0.78, 1.10),
            ("of", 1.10, 1.22), ("the", 1.22, 1.32), ("moon", 1.32, 1.80))

#: The keys Gemini read from these functions' results, guessing (the plan's list).
GUESSED_KEYS = (("uv.texel_density", "median"), ("uv.distortion", "mean"), ("skin.check_weights", "over_limit"),
                ("usd.inspect", "prim_count"))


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

    def write(self, header: Mapping[str, Any], name: str = "results.json") -> Path:
        path = self.out_dir / name
        path.write_text(json.dumps({**header, "steps": self.steps}, indent=1, default=str))
        return path


def _memory_gb(field: str = "VmHWM") -> float:
    """This process's peak (``VmHWM``) or current (``VmRSS``) resident memory, GB."""
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith(f"{field}:"):
            return int(line.split()[1]) / 1024**2
    return 0.0


def _mesh(obj: bpy.types.Object) -> bpy.types.Mesh:
    mesh = obj.data
    assert isinstance(mesh, bpy.types.Mesh)
    return mesh


def _link(obj: bpy.types.Object) -> bpy.types.Object:
    bpy.context.scene.collection.objects.link(obj)
    return obj


def _timed(entry: dict[str, Any], key: str, call: Callable[[], Any]) -> Any:
    """``call()``, its seconds recorded as ``entry[key]``."""
    start = time.perf_counter()
    value = call()
    entry[key] = round(time.perf_counter() - start, 3)
    return value


def _triangles(path: Path) -> int:
    """The triangles of every mesh in the GLB at ``path``, read into an empty file and removed after."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    _ = bpy.ops.import_scene.gltf(filepath=str(path))
    total = 0
    for obj in bpy.data.objects:
        if isinstance(obj.data, bpy.types.Mesh):
            obj.data.calc_loop_triangles()
            total += len(obj.data.loop_triangles)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    return total


# ---------------------------------------------------------------------------------------------
# Generated meshes through ingest


def _final(obj: bpy.types.Object, result: Mapping[str, Any]) -> dict[str, Any]:
    """One final mesh's numbers: faces, quad share, height, and its UV, bake and health figures."""
    mesh = _mesh(obj)
    sizes = np.zeros(len(mesh.polygons), dtype=np.int32)
    mesh.polygons.foreach_get("loop_total", sizes)
    steps = result["steps"]
    out: dict[str, Any] = {
        "faces": len(sizes),
        "quads": round(float((sizes == 4).mean()), 4) if len(sizes) else 0.0,
        "height_m": round(obj.dimensions.z, 4),
    }
    unwrap = steps["uv"].get("result", {}).get(obj.name)
    if unwrap is not None:
        seams = unwrap["seams"]
        out["uv"] = {"islands": unwrap["islands"], "utilization": round(unwrap["utilization"], 3),
                     "stretch_p95": seams["stretch"]["p95"], "cuts": seams["iterations"], "met": seams["met"],
                     "warning": unwrap.get("warning")}
    baked = steps["transfer"].get("result", {}).get(obj.name)
    if baked is not None:
        out["missed_texels"] = round(baked["missed_texels"], 5)
    delit = steps["delight"].get("result", {}).get(obj.name)
    if delit is not None:
        out["delight_r2"] = round(delit["lighting_fit"]["r2"], 4)
    report = (steps["check"].get("result") or {}).get("health", {}).get(obj.name)
    if report is not None:
        out["non_manifold_edges"] = report["non_manifold_edges"]
        out["uv_overlapping_faces"] = report["uv"]["overlapping_faces"]
        out["uv_flipped_faces"] = report["uv"]["flipped_faces"]
    return out


def _ingest(entry: dict[str, Any], name: str, source: Path, out: Path, kind: str, *, target_faces: int,
            texture_size: int, height: float | None) -> None:
    """
    ``ingest`` ``source`` as ``kind`` into ``entry``: each pipeline step's seconds, and the result's
    numbers (``finals`` keyed by the final meshes' names, ``rig["armature"]`` its name).

    :raises RuntimeError: When a pipeline step failed, after recording what it made.
    """
    entry["source_triangles"] = _triangles(source)
    start = time.perf_counter()
    result = ingest.ingest(source, out_dir=str(out / name), kind=kind, height=height, target_faces=target_faces,
                           texture_size=texture_size, name=name.capitalize())
    entry["ingest_seconds"] = round(time.perf_counter() - start, 3)
    entry["peak_rss_gb"] = round(_memory_gb(), 2)
    steps: dict[str, Any] = result["steps"]
    entry["steps"] = {step: (round(info["seconds"], 3) if "seconds" in info else f"skipped: {info['skipped']}")
                      for step, info in steps.items()}
    entry["failed_step"] = result["failed_step"]
    entry["warnings"] = result["warnings"]
    if result["failed_step"] is not None and "skipped" in steps["check"]:
        # The pipeline stopped before its check: check what it made up to the failure anyway.
        after = ingest.ingest(result["object"], out_dir=str(out / name), kind=kind, steps=("check",),
                              name=f"{name.capitalize()}_after_{result['failed_step']}")
        steps = {**steps, "check": after["steps"]["check"]}
        entry["checked_after_failure"] = "check" in steps and "seconds" in steps["check"]
        if after["snapshot"] is not None:
            entry["snapshot"] = Path(after["snapshot"]["filepath"]).name
    entry["finals"] = {part.name: _final(part, {"steps": steps}) for part in result["parts"]}
    if "result" in steps["rig"]:
        rig = bpy.data.objects[steps["rig"]["result"]["armature"]]
        assert isinstance(rig.data, bpy.types.Armature)
        armature = rig.data
        assert isinstance(armature, bpy.types.Armature)
        bones = {bone.name for bone in armature.bones}
        entry["rig"] = {"armature": rig.name, "bones": len(bones), "mannequin_missing": sorted(set(MANNEQUIN) - bones)}
        entry["unnormalized_verts"] = {part.name: skin.check_weights(part, rig)["unnormalized_verts"]
                                       for part in result["parts"]}
    if result["snapshot"] is not None:
        entry["snapshot"] = Path(result["snapshot"]["filepath"]).name
    if result["failed_step"] is not None:
        raise RuntimeError(f"{result['failed_step']!r} failed: {steps[result['failed_step']]['error']}")


def _walk(entry: dict[str, Any], name: str, rig: bpy.types.Object, parts: Sequence[bpy.types.Object], out: Path) -> None:
    """A WALK cycle on ``rig``: its length, the pelvis's bob, the feet's lowest point, and a sheet of four frames."""
    action = _timed(entry, "locomotion_seconds", lambda: motion.locomotion(rig, gait="WALK"))
    first, last = (round(f) for f in action.frame_range)
    entry["frames"] = [first, last]
    scene = bpy.context.scene
    pose = rig.pose
    assert pose is not None
    before = scene.frame_current
    pelvis: list[float] = []
    feet: list[float] = []
    try:
        for frame in range(first, last + 1):
            scene.frame_set(frame)
            pelvis.append((rig.matrix_world @ pose.bones["pelvis"].head).z)
            feet.append(min((rig.matrix_world @ pose.bones[b].tail).z for b in ("ball_l", "ball_r")))
    finally:
        scene.frame_set(before)
    armature = rig.data
    assert isinstance(armature, bpy.types.Armature)
    entry["pelvis_bob_m"] = round(max(pelvis) - min(pelvis), 4)
    entry["pelvis_rest_z_m"] = round((rig.matrix_world @ armature.bones["pelvis"].head_local).z, 4)
    entry["toes_lowest_z_m"] = round(min(feet), 4)
    entry["toes_rest_z_m"] = round(min((rig.matrix_world @ armature.bones[b].tail_local).z for b in ("ball_l", "ball_r")), 4)
    quarter = [first + round(k * (last - first) / 4) for k in range(4)]
    panels = [{"objects": list(parts), "view": view, "frame": frame, "label": f"{view} {frame}"}
              for view in ("right", "front") for frame in quarter]
    sheet = snapshot.sheet(panels, columns=4, size=320, title=f"{name}: WALK",
                           filepath=str(out / name / f"{name}_walk.png"))
    entry["sheet"] = f"{name}/{Path(sheet['filepath']).name}"


def character(name: str, source: str, out_dir: str, *, concept: str | None = None, target_faces: int = 12000,
              texture_size: int = 2048, height: float | None = None) -> dict[str, Any]:
    """
    One generated character through gap list 4, as ``validate_gap4_mcp.py`` runs it in an MCP job:
    ``ingest`` from the raw GLB, a WALK cycle with a sheet of its frames, ``snapshot.poses`` over
    the range of motion, and ``reference.match`` against ``concept`` (a front view) when given.

    Progress goes through ``agent.job.progress`` (a no-op outside a job).

    :return: The steps' records, as ``results.json`` holds them.
    """
    out = Path(out_dir)
    (out / name).mkdir(parents=True, exist_ok=True)
    rec = Recorder(out)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    agent.job.progress(0.0, f"{name}: ingest")
    path = Path(source)
    if path.is_file():
        with rec.step(f"{name}_ingest") as entry:
            _ingest(entry, name, path, out, "CHARACTER", target_faces=target_faces, texture_size=texture_size,
                    height=height)
    else:
        rec.skip(f"{name}_ingest", f"no {path.name}")
    entry = rec.steps[f"{name}_ingest"]
    parts = [bpy.data.objects[n] for n in entry.get("finals", {}) if n in bpy.data.objects]
    rig_name = entry.get("rig", {}).get("armature")
    rig = bpy.data.objects.get(rig_name) if rig_name else None
    if rig is None or not parts:
        why = f"no rig ({entry.get('error') or entry.get('reason') or 'the ingest made none'})"
        rec.skip(f"{name}_walk", why)
        rec.skip(f"{name}_poses", why)
    else:
        agent.job.progress(0.75, f"{name}: walk")
        with rec.step(f"{name}_walk") as walk:
            _walk(walk, name, rig, parts, out)
        agent.job.progress(0.85, f"{name}: poses")
        with rec.step(f"{name}_poses") as poses:
            sheet = snapshot.poses(parts, rig, filepath=str(out / name / f"{name}_poses.png"))
            poses.update(sheet=f"{name}/{Path(sheet['filepath']).name}", panels=len(sheet["panels"]))
    if concept is None or not Path(concept).is_file():
        rec.skip(f"{name}_match", "no concept image")
    elif not parts:
        rec.skip(f"{name}_match", "no final mesh")
    else:
        agent.job.progress(0.95, f"{name}: match")
        with rec.step(f"{name}_match") as match:
            found = reference.match(parts, {"front": concept}, views=("front",),
                                    filepath=str(out / name / f"{name}_match.png"))
            front = found["views"]["front"]
            match.update(iou=round(front["iou"], 3), height_to_width=[round(v, 3) for v in front["height_to_width"]],
                         band_width_error=round(front["band_width_error"], 3), worst_bands=front["worst_bands"],
                         mirrored=front["mirrored"], sheet=f"{name}/{Path(found['filepath']).name}")
    agent.job.progress(1.0, f"{name}: done")
    return json.loads(json.dumps(rec.steps, default=str))  # a job's result goes out as JSON


# ---------------------------------------------------------------------------------------------
# Hair and lip sync on the anime head


def _surface(head: bpy.types.Object, centre: Vector, direction: Vector) -> Vector | None:
    """Where the ray from far out along ``direction`` towards ``centre`` meets the head (it is at the identity)."""
    hit, location, _normal, _index = head.ray_cast(centre + direction * 1.0, -direction)
    return location if hit else None


def _head_guides(head: bpy.types.Object, count: int = 32) -> list[list[tuple[float, float, float]]]:
    """
    Guides over ``retopo.anime_head``'s skull: from roots near the crown, round the scalp and on,
    to the brow at the front (bangs), below the ears at the sides, and on down the back.
    """
    corners = np.array([tuple(corner) for corner in head.bound_box], dtype=np.float64)
    low, high = corners.min(axis=0), corners.max(axis=0)
    centre = Vector((0.0, float(0.5 * (low[1] + high[1])), float(0.6 * high[2])))
    guides: list[list[tuple[float, float, float]]] = []
    for k in range(count):
        azimuth = -math.pi / 2 + 2 * math.pi * (k + 0.5) / count  # -Y is the face
        front = abs(math.remainder(azimuth + math.pi / 2, 2 * math.pi)) < math.radians(40)
        back = abs(math.remainder(azimuth - math.pi / 2, 2 * math.pi)) < math.radians(60)
        top, end = math.radians(72), math.radians(12 if front else -40)
        points: list[Vector] = []
        radius = None
        for t in np.linspace(0.0, 1.0, 9):
            angle = top + (end - top) * float(t)
            direction = Vector((math.cos(angle) * math.cos(azimuth), math.cos(angle) * math.sin(azimuth), math.sin(angle)))
            surface = _surface(head, centre, direction)
            if surface is not None:
                radius = (surface - centre).length
            if radius is None:
                break
            points.append(centre + direction * (radius + 0.004 + 0.012 * float(t)))
        if len(points) < 2:
            continue
        if back:  # on down past the skull
            points += [points[-1] + Vector((0.0, 0.01 * j, -0.035 * j)) for j in (1, 2, 3)]
        guides.append([(p.x, p.y, p.z) for p in points])
    return guides


def _objects_numbers(*objects: bpy.types.Object) -> dict[str, int]:
    return {obj.name: len(_mesh(obj).vertices) for obj in objects}


def _hair_and_lipsync(rec: Recorder, out: Path) -> None:
    """Hair, ARKit shapes, the mouth's inside and a keyed lip-sync track on one anime head, then a sheet."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    folder = out / "hair_lipsync"
    folder.mkdir(parents=True, exist_ok=True)
    head = retopo.anime_head(name="Head", subdivisions=1)
    made: dict[str, bpy.types.Object] = {}
    with rec.step("hair_guides") as entry:
        guides = _head_guides(head)
        entry.update(guides=len(guides), points=sum(len(g) for g in guides))
    for kind, width in (("RIBBON", 0.02), ("CLUMP", 0.025)):
        with rec.step(f"hair_{kind.lower()}") as entry:
            obj = _timed(entry, "strands_seconds",
                         lambda kind=kind, width=width: hair.strands(guides, kind=kind, width=width, scalp=head,
                                                                     name=f"Hair{kind.title()}"))
            made[kind] = obj
            mesh = _mesh(obj)
            sizes = np.zeros(len(mesh.polygons), dtype=np.int32)
            mesh.polygons.foreach_get("loop_total", sizes)
            found = _timed(entry, "check_seconds", lambda obj=obj: hair.check(obj, head))
            entry.update(faces=len(sizes), quads=round(float((sizes == 4).mean()), 4),
                         penetrating_vertices=found["penetrating_vertices"],
                         worst_depth_m=round(found["worst_depth"], 5), strands_affected=found["strands_affected"])
    with rec.step("arkit_shapes") as entry:
        add_arkit_shapes(head)
        keys = head.data.shape_keys if isinstance(head.data, bpy.types.Mesh) else None
        entry["shape_keys"] = len(keys.key_blocks) - 1 if keys is not None else 0
    with rec.step("mouth_interior") as entry:
        before = len(_mesh(head).vertices)
        inside = lipsync.mouth_interior(head)
        parts = [bpy.data.objects[n] for n in (inside["teeth_upper"], inside["teeth_lower"], inside["tongue"]) if n]
        made.update({obj.name: obj for obj in parts})
        entry.update(bag_vertices=len(inside["bag"]), lip_loop=len(inside["lip_loop"]),
                     head_vertices=[before, len(_mesh(head).vertices)], parts=_objects_numbers(*parts))
    with rec.step("lipsync_track") as entry:
        track = lipsync.track_from_alignment([{"word": w, "start": s, "end": e} for w, s, e in SENTENCE])
        entry.update(sentence=" ".join(w for w, _s, _e in SENTENCE), intervals=len(track),
                     visemes=" ".join(t["viseme"] for t in track),
                     phonemes=" ".join(t["phoneme"] or "-" for t in track))
    with rec.step("lipsync_key") as entry:
        keyed = lipsync.key(head, track, start_frame=1)
        entry.update(frames=keyed["frames"], shapes=len(keyed["shapes"]), visemes=keyed["visemes"], keys=keyed["keys"])
    with rec.step("hair_lipsync_sheet") as entry:
        if "RIBBON" not in made:
            raise Skipped("no ribbons were made")
        fps = bpy.context.scene.render.fps / bpy.context.scene.render.fps_base
        firsts = {t["viseme"]: t for t in reversed(track)}  # each viseme's first interval
        shown = [firsts[v] for v in ("MBP", "AA", "E", "U") if v in firsts]
        mouth = [head, *(made[n] for n in made if n not in {"RIBBON", "CLUMP"})]
        panels: list[dict[str, Any]] = [
            {"objects": [head, made["RIBBON"]], "view": "three_quarter", "label": "ribbons"},
            {"objects": [head, made["RIBBON"]], "view": "back", "label": "ribbons back"},
            {"objects": [head, made["CLUMP"]], "view": "three_quarter", "label": "clumps"} if "CLUMP" in made else
            {"objects": [head], "view": "three_quarter", "label": "no clumps"},
            {"objects": [head, made["RIBBON"]], "view": "three_quarter", "mode": "UV_CHECKER", "label": "ribbon UVs"},
        ]
        for t in shown:
            frame = 1 + round((t["start"] + t["end"]) / 2 * fps)
            panels.append({"objects": mouth, "view": "front", "frame": frame, "label": f"{t['viseme']} ({t['phoneme']}) {frame}"})
        sheet = snapshot.sheet(panels, columns=4, size=320, title="Hair and lip sync on the anime head",
                               filepath=str(folder / "hair_lipsync.png"))
        entry.update(sheet=f"hair_lipsync/{Path(sheet['filepath']).name}", panels=sheet["panels"])


# ---------------------------------------------------------------------------------------------
# Shape builders beside ResonantHorizon's hand-written ones


def _rh_module(path: Path) -> ModuleType:
    """ResonantHorizon's ``env_builder.py`` (a scratch copy), imported under another name: its main does not run."""
    spec = importlib.util.spec_from_file_location("rh_env_builder", path)
    if spec is None or spec.loader is None:
        raise Skipped(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    before = sys.dont_write_bytecode
    sys.dont_write_bytecode = True  # the assets folder is read, never written: no __pycache__ beside the copy
    try:
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = before
    return module


def _bmesh_object(name: str, build: Callable[[bmesh.types.BMesh, bmesh.types.BMLayerItem[bmesh.types.BMLoopUV]], Any]
                  ) -> bpy.types.Object:
    """An object whose mesh ``build(bm, uv_layer)`` makes, as ResonantHorizon's scripts make theirs."""
    bm = bmesh.new()
    try:
        layer = bm.loops.layers.uv.new("UVMap")
        build(bm, layer)
        mesh = bpy.data.meshes.new(name)
        bm.to_mesh(mesh)
    finally:
        bm.free()
    return _link(bpy.data.objects.new(name, mesh))


def _shape_numbers(obj: bpy.types.Object, texture_size: int) -> dict[str, Any]:
    """Faces, quad share, texel-density spread (over islands, and per face), seams and sharp edges, and health."""
    report = health.report(obj, self_intersections=False)
    density = uv.texel_density(obj, texture_size)
    stretch = uv.distortion(obj, worst=0)
    mesh = _mesh(obj)
    faces = report["quads"] + report["tris"] + report["ngons"]
    mean, stdev = density["mean"], density["stdev"]
    return {
        "faces": faces, "quads": round(report["quads"] / faces, 4) if faces else 0.0,
        "tris": report["tris"], "ngons": report["ngons"],
        "islands": len(density["islands"]),
        "texel_density_px_per_m": round(mean, 1) if mean is not None else None,
        "texel_spread_islands": round(stdev / mean, 3) if mean else None,
        "texel_p95_over_p5": round(density["p95"] / density["p5"], 3) if density["p5"] else None,
        "face_density_p95": round(stretch["area"]["p95"], 3),
        "seams": sum(e.use_seam for e in mesh.edges), "sharp_edges": sum(e.use_edge_sharp for e in mesh.edges),
        "non_manifold_edges": report["non_manifold_edges"], "boundary_edges": report["boundary_edges"],
        "uv_overlapping_faces": report["uv"]["overlapping_faces"], "uv_flipped_faces": report["uv"]["flipped_faces"],
    }


def _shapes_beside_rh(rec: Recorder, out: Path, env_builder: Path, texture_size: int) -> None:
    """A pagoda roof and a pointed arch from ``agent.shapes`` beside ResonantHorizon's, numbers and a sheet."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    made: dict[str, bpy.types.Object] = {}
    modules: list[Any] = []
    with rec.step("shapes_rh_import") as entry:
        if not env_builder.is_file():
            raise Skipped(f"no {env_builder.name} in the assets folder")
        modules.append(_rh_module(env_builder))
        entry["file"] = env_builder.name
    if not modules:
        return
    rh = modules[0]
    # As ResonantHorizon's own scenes call them (env_builder.py lines 1911 and 1722).
    builds: dict[str, Callable[[], bpy.types.Object]] = {
        "rh_pagoda": lambda: _bmesh_object("RH_Pagoda", lambda bm, layer: rh.add_octagonal_pagoda_eave(
            bm, layer, (0, 0, 11.4), r_inner=5.0, r_outer=10.4, z_drop=2.3, mat_roof=3, mat_trim=1, mat_gold=4,
            mat_lantern=2, sides=8)),
        # An octagon (8 m to its corners) whose eaves reach as far (10.4 m), at the eave's mean slope
        # (2.3 m down over 5.4 m out), its corners lifted as much (0.52 x 2.3 m = 1.5 x 0.33 x 2.4 m),
        # its UVs near the same density (ResonantHorizon's run 0.25 to 0.40 a metre).
        "agent_pagoda": lambda: shapes.roof([(8.0 * math.cos(math.pi * k / 4), 8.0 * math.sin(math.pi * k / 4), 9.1)
                                             for k in range(8)], kind="PAGODA", pitch=math.degrees(math.atan2(2.3, 5.4)),
                                            overhang=2.4, thickness=0.28, eave_curve=0.33, name="Agent_Pagoda",
                                            uv_scale=0.25),
        "rh_arch": lambda: _bmesh_object("RH_Arch", lambda bm, layer: rh.add_pointed_arch(
            bm, layer, (0, 0, 0), 14.0, 11.4, 5.2, 3.2, 0, mat_accent=5)),
        # The same outer width (7.6 m opening between 3.2 m jambs), height and depth.
        "agent_arch": lambda: shapes.arch(7.6, 11.4 - 3.2, 5.2, kind="POINTED", thickness=3.2, name="Agent_Arch",
                                          uv_scale=0.25),
    }
    for key, build in builds.items():
        with rec.step(f"shapes_{key}") as entry:
            obj = _timed(entry, "build_seconds", build)
            made[key] = obj
            entry.update(_shape_numbers(obj, texture_size))
            entry["size_m"] = [round(v, 3) for v in obj.dimensions]
    with rec.step("shapes_sheet") as entry:
        panels = [{"objects": [made[k]], "view": "three_quarter", "mode": mode, "wire": mode == "CLAY",
                   "label": f"{k} {mode.lower()}"}
                  for k in ("rh_pagoda", "agent_pagoda", "rh_arch", "agent_arch") if k in made
                  for mode in ("CLAY", "UV_CHECKER")]
        if not panels:
            raise Skipped("nothing was built")
        sheet = snapshot.sheet(panels, columns=4, size=360, title="ResonantHorizon's builders beside agent.shapes",
                               filepath=str(out / "shapes_beside_rh.png"))
        entry["sheet"] = Path(sheet["filepath"]).name


# ---------------------------------------------------------------------------------------------
# Motion on a shipped rig


def _shipped_rig(rec: Recorder, out: Path, source: Path) -> None:
    """A WALK cycle (with a sheet of its frames) and ``snapshot.poses`` on a rigged character's FBX."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    name = source.stem.lower()
    (out / name).mkdir(parents=True, exist_ok=True)
    found: list[tuple[bpy.types.Object, list[bpy.types.Object]]] = []
    with rec.step(f"{name}_import") as entry:
        if not source.is_file():
            raise Skipped(f"no {source.name} in the assets folder")
        _ = bpy.ops.import_scene.fbx(filepath=str(source))
        rigs = [o for o in bpy.data.objects if o.type == 'ARMATURE']
        if len(rigs) != 1:
            raise RuntimeError(f"{source.name} holds {len(rigs)} armatures, not 1")
        meshes = [o for o in bpy.data.objects if o.type == 'MESH' and o.find_armature() == rigs[0]]
        armature = rigs[0].data
        assert isinstance(armature, bpy.types.Armature)
        entry.update(bones=len(armature.bones), meshes=[m.name for m in meshes],
                     mannequin_missing=sorted(set(MANNEQUIN) - {b.name for b in armature.bones}))
        found.append((rigs[0], meshes))
    if not found:
        return
    rig, meshes = found[0]
    with rec.step(f"{name}_walk") as entry:
        _walk(entry, name, rig, meshes, out)
    with rec.step(f"{name}_poses") as entry:
        sheet = snapshot.poses(meshes, rig, filepath=str(out / name / f"{name}_poses.png"))
        entry.update(sheet=f"{name}/{Path(sheet['filepath']).name}", panels=len(sheet["panels"]))


# ---------------------------------------------------------------------------------------------
# Gemini's failures, run again


def _rigged_square() -> tuple[bpy.types.Object, bpy.types.Object]:
    """A one-bone armature and a square skinned to it."""
    data = bpy.data.armatures.new("KeysRig")
    rig = _link(bpy.data.objects.new("KeysRig", data))
    bpy.context.view_layer.objects.active = rig
    _ = bpy.ops.object.mode_set(mode='EDIT')
    bone = data.edit_bones.new("Bone")
    bone.head, bone.tail = (0.0, 0.0, 0.0), (0.0, 0.0, 1.0)
    _ = bpy.ops.object.mode_set(mode='OBJECT')
    mesh = bpy.data.meshes.new("KeysSkin")
    mesh.from_pydata([(-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0)], [], [(0, 1, 2, 3)])
    body = _link(bpy.data.objects.new("KeysSkin", mesh))
    body.vertex_groups.new(name="Bone").add([0, 1, 2, 3], 1.0, 'REPLACE')
    modifier = body.modifiers.new("Armature", 'ARMATURE')
    assert isinstance(modifier, bpy.types.ArmatureModifier)
    modifier.object = rig
    return body, rig


def _result_keys(rec: Recorder, out: Path) -> None:
    """Read again the result keys Gemini guessed: each gives its value, or a KeyError naming the keys there are."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    with rec.step("result_keys") as entry:
        arch = shapes.arch(2.0, 3.0, 0.5, name="KeysArch")
        body, rig = _rigged_square()
        usd_path = out / "keys.usda"
        _ = bpy.ops.wm.usd_export(filepath=str(usd_path))
        calls: dict[str, Callable[[], Mapping[str, Any]]] = {
            "uv.texel_density": lambda: uv.texel_density(arch, 2048),
            "uv.distortion": lambda: uv.distortion(arch),
            "skin.check_weights": lambda: skin.check_weights(body, rig),
            "usd.inspect": lambda: usd.inspect(str(usd_path)),
        }
        found: dict[str, dict[str, Any]] = {}
        for function, key in GUESSED_KEYS:
            result = calls[function]()
            try:
                value = result[key]
                found[f"{function}[{key!r}]"] = {"value": value if isinstance(value, (int, float, str)) else repr(value)[:60]}
            except KeyError as error:
                found[f"{function}[{key!r}]"] = {"error": str(error.args[0]) if error.args else repr(error)}
        entry["keys"] = found


def _dense_heads(rec: Recorder, out: Path) -> None:
    """
    Snapshots of triangle heads of 45k and 75k triangles, the sizes whose wire came out solid black:
    what is drawn, and how dark it is, with the wire and without.
    """
    for triangles in (45_000, 75_000):
        label = f"head_{triangles // 1000}k"
        bpy.ops.wm.read_factory_settings(use_empty=True)
        with rec.step(f"{label}_snapshot") as entry:
            _dense_head(entry, out, label, triangles)


def _dense_head(entry: dict[str, Any], out: Path, label: str, triangles: int) -> None:
    """``retopo.anime_head`` at 3 levels (about 61k quads) decimated to about ``triangles`` triangles, as generated heads come."""
    head = retopo.anime_head(name="DenseHead", subdivisions=3)
    decimate = head.modifiers.new("Decimate", 'DECIMATE')
    assert isinstance(decimate, bpy.types.DecimateModifier)
    decimate.ratio = triangles / (2.0 * len(_mesh(head).polygons))
    decimate.use_collapse_triangulate = True
    evaluated = head.evaluated_get(bpy.context.evaluated_depsgraph_get())
    dense = bpy.data.meshes.new_from_object(evaluated)
    head.modifiers.remove(decimate)
    old = _mesh(head)
    head.data = dense
    bpy.data.meshes.remove(old)
    entry["triangles"] = len(dense.polygons)
    entry["triangles_only"] = all(face.loop_total == 3 for face in dense.polygons)
    entry["edges"] = len(dense.edges)
    views = ("front", "three_quarter", "right")
    for wire in (True, False):
        shot = _timed(entry, f"seconds_wire_{wire}".lower(), lambda wire=wire: snapshot.multiview(
            [head], views=views, modes=("CLAY",), wire=wire, filepath=str(out / f"{label}_wire_{wire}.png".lower())))
        pixels = image.read(shot["filepath"], origin="TOP")
        luminance = pixels[..., :3] @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
        entry[f"wire_{wire}".lower()] = {
            "file": Path(shot["filepath"]).name, "mean_luminance": round(float(luminance.mean()), 4),
            "dark_share": round(float((luminance < 0.08).mean()), 4),
            "wire_skipped": shot["wire_skipped"], "wire_notes": shot["wire_notes"]}


# ---------------------------------------------------------------------------------------------


def _arguments(argv: Sequence[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="validate_gap4.py", description=__doc__.split("\n\n")[0] if __doc__ else None)
    parser.add_argument("assets", type=Path, help="the folder holding the GLBs, the concepts and env_builder.py")
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--only", default=",".join(STEPS), help=f"comma-separated steps of {', '.join(STEPS)}")
    parser.add_argument("--target-faces", type=int, default=12000, help="the retopology's faces")
    parser.add_argument("--texture-size", type=int, default=2048)
    parser.add_argument("--height", type=float, default=None, help="unused by the prop; kept for the characters")
    parser.add_argument("--env-builder", type=Path, default=None,
                        help="ResonantHorizon's env_builder.py (default: the one in the assets folder)")
    parser.add_argument("--blend", action="store_true", help="also save the last step's scene as gap4.blend")
    args = parser.parse_args(list(argv))
    unknown = set(args.only.split(",")) - set(STEPS)
    if unknown:
        parser.error(f"unknown steps {sorted(unknown)}; choose from {', '.join(STEPS)}")
    return args


def main(argv: Sequence[str]) -> int:
    args = _arguments(argv)
    assets: Path = args.assets.resolve()
    out: Path = args.out_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    only = set(args.only.split(","))
    rec = Recorder(out)
    if "karst" in only:
        source = assets / "KarstCliff_Left_raw.glb"
        if source.is_file():
            bpy.ops.wm.read_factory_settings(use_empty=True)
            with rec.step("karst_ingest") as entry:
                _ingest(entry, "karst", source, out, "PROP", target_faces=args.target_faces,
                        texture_size=args.texture_size, height=None)
        else:
            rec.skip("karst_ingest", f"no {source.name} in the assets folder")
    if "hair" in only:
        _hair_and_lipsync(rec, out)
    if "shapes" in only:
        _shapes_beside_rh(rec, out, (args.env_builder or assets / "env_builder.py").resolve(), args.texture_size)
    if "motion" in only:
        _shipped_rig(rec, out, assets / "SK_Kaelen.fbx")
    if "keys" in only:
        _result_keys(rec, out)
    if "head" in only:
        _dense_heads(rec, out)
    if args.blend:
        with rec.step("save_blend") as entry:
            result = bpy.ops.wm.save_as_mainfile(filepath=str(out / "gap4.blend"))
            if "FINISHED" not in result or not (out / "gap4.blend").exists():
                raise RuntimeError(f"saving gap4.blend returned {sorted(result)}")
            entry["file"] = "gap4.blend"
    header = {"assets": sorted(p.name for p in assets.iterdir()), "blender": bpy.app.version_string,
              "agent_core": agent.core_version, "target_faces": args.target_faces, "texture_size": args.texture_size,
              "steps_run": sorted(only)}
    print(f"[validate] wrote {rec.write(header)}", flush=True)
    return 1 if any(s["status"] == "failed" for s in rec.steps.values()) else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []))
