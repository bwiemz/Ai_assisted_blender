#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Where dense meshes and big scenes get slow in the Agent build (gap list 2, Task 47).

Benchmark, inside the build::

    blender -b --factory-startup --python tools/agent/bench_dense.py -- bench \\
        [--faces 250000 1000000 4000000] [--scenes 500 2000 5000] [--json results.json]

It times, on grids of ``--faces`` quads: entering and leaving Edit mode (each with the
evaluation that follows), a BMesh round trip (``from_mesh`` + ``to_mesh``), selecting everything
and moving it in Edit mode, and a position edit through ``foreach_set`` with the depsgraph update
after it. Then, on scenes of ``--scenes`` objects each with its own small mesh plus 50 armatures
each deforming a mesh with an animated action: the first evaluation, and an evaluated frame
change with the armature modifiers on and off. It prints a Markdown table.

Profile one operation, from a shell (not inside Blender)::

    python3 tools/agent/bench_dense.py profile edit_toggle --faces 1000000 [--samples 200]

It starts the build looping that operation (``edit_toggle``, ``bmesh``, ``transform``,
``deps_update`` or ``frame_rigs``), samples every thread's stack with ``eu-stack`` (elfutils;
``perf`` is not installed here) and prints the functions the main thread spends its time in,
inclusive and self, and the busiest functions over all threads. Blender lets the sampler attach
with ``prctl(PR_SET_PTRACER)``, so Yama's ptrace scope 1 does not need changing.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import subprocess
import sys
import time
from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from agent_paths import BLENDER  # noqa: E402 # pyright: ignore[reportImplicitRelativeImport]

# ---------------------------------------------------------------------------------------------
# Inside Blender


def _grid(name: str, faces: int) -> Any:
    """A grid of about ``faces`` quads, rippled so its normals vary."""
    import bpy
    import numpy as np

    n = round(math.sqrt(faces))
    axis = np.linspace(-1.0, 1.0, n + 1)
    x, y = np.meshgrid(axis, axis, indexing="xy")
    z = 0.05 * np.sin(8.0 * x) * np.cos(8.0 * y)
    positions = np.stack((x, y, z), axis=-1).reshape(-1, 3).astype(np.float32)
    corner = (np.arange(n)[:, None] * (n + 1) + np.arange(n)[None, :]).ravel()
    quads = np.stack((corner, corner + 1, corner + n + 2, corner + n + 1), axis=-1).ravel().astype(np.int32)
    mesh = bpy.data.meshes.new(name)
    mesh.vertices.add(len(positions))
    mesh.vertices.foreach_set("co", positions.ravel())
    mesh.loops.add(len(quads))
    mesh.loops.foreach_set("vertex_index", quads)
    mesh.polygons.add(n * n)
    mesh.polygons.foreach_set("loop_start", np.arange(0, 4 * n * n, 4, dtype=np.int32))
    mesh.update(calc_edges=True)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    return obj


def _timed(step: Callable[[], object], repeats: int, before: Callable[[], object] | None = None) -> float:
    """The median seconds ``step`` takes over ``repeats`` runs (``before`` runs untimed first)."""
    times: list[float] = []
    for _ in range(repeats):
        if before is not None:
            _ = before()
        start = time.perf_counter()
        _ = step()
        times.append(time.perf_counter() - start)
    return statistics.median(times)


def _edit(enter: bool) -> None:
    import bpy

    _ = bpy.ops.object.mode_set(mode='EDIT' if enter else 'OBJECT')
    bpy.context.view_layer.update()


def _transform() -> str:
    """Select everything in Edit mode and move it: the operator, or BMesh where the operator will
    not run without a window. Returns which ran."""
    import bmesh
    import bpy

    _ = bpy.ops.mesh.select_all(action='SELECT')
    try:
        _ = bpy.ops.transform.translate(value=(0.0, 0.0, 0.01))
        how = "transform.translate"
    except RuntimeError:
        obj = bpy.context.edit_object
        mesh = obj.data if obj is not None else None
        assert isinstance(mesh, bpy.types.Mesh)
        bm = bmesh.from_edit_mesh(mesh)
        bmesh.ops.translate(bm, verts=[v for v in bm.verts if v.select], vec=(0.0, 0.0, 0.01))
        bmesh.update_edit_mesh(mesh)
        how = "bmesh.ops.translate"
    bpy.context.view_layer.update()
    return how


def _bmesh_roundtrip(obj: Any) -> None:
    import bmesh

    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.to_mesh(obj.data)
    bm.free()


def _position_edit(obj: Any) -> tuple[float, float, float]:
    """Seconds to write every position with ``foreach_set``, for the depsgraph update after, and
    for the evaluated mesh's normals (computed when something first reads them: a draw, a bake,
    a health check)."""
    import bpy
    import numpy as np

    mesh = obj.data
    positions = np.empty(len(mesh.vertices) * 3, dtype=np.float32)
    mesh.vertices.foreach_get("co", positions)
    positions[2::3] += 0.001
    start = time.perf_counter()
    mesh.vertices.foreach_set("co", positions)
    mesh.update()
    written = time.perf_counter()
    bpy.context.view_layer.update()
    updated = time.perf_counter()
    evaluated = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    _ = evaluated.data.vertex_normals[0].vector  # computes them all
    return written - start, updated - written, time.perf_counter() - updated


def bench_mesh(faces: int, repeats: int) -> dict[str, Any]:
    import bpy

    _ = bpy.ops.wm.read_factory_settings(use_empty=True)
    obj = _grid("Dense", faces)
    bpy.context.view_layer.update()
    out: dict[str, Any] = {"faces": len(obj.data.polygons), "vertices": len(obj.data.vertices)}
    out["edit_enter"] = _timed(lambda: _edit(True), repeats, before=lambda: _edit(False))
    how: list[str] = []
    out["select_all_transform"] = _timed(lambda: how.append(_transform()), repeats)
    out["transform_via"] = how[-1]
    out["edit_exit"] = _timed(lambda: _edit(False), repeats, before=lambda: _edit(True))
    out["bmesh_roundtrip"] = _timed(lambda: _bmesh_roundtrip(obj), repeats)
    edits = [_position_edit(obj) for _ in range(repeats)]
    out["foreach_set_positions"] = statistics.median(e[0] for e in edits)
    out["deps_update_after_edit"] = statistics.median(e[1] for e in edits)
    out["evaluated_normals_after_edit"] = statistics.median(e[2] for e in edits)
    return out


def _rig(index: int, faces: int, bones: int = 24, frames: int = 24) -> Any:
    """An armature with a chain of ``bones`` and an action bending them, deforming a tall mesh of
    about ``faces`` faces (a game character's weight: 30 to 60 thousand)."""
    import bmesh
    import bpy

    scene = bpy.context.scene
    data = bpy.data.armatures.new(f"Rig{index}")
    rig = bpy.data.objects.new(f"Rig{index}", data)
    scene.collection.objects.link(rig)
    rig.location = (index % 10 * 3.0, -10.0 - index // 10 * 3.0, 0.0)
    bpy.context.view_layer.objects.active = rig
    _ = bpy.ops.object.mode_set(mode='EDIT')
    parent = None
    for b in range(bones):
        bone = data.edit_bones.new(f"b{b}")
        bone.head, bone.tail = (0.0, 0.0, b * 0.1), (0.0, 0.0, (b + 1) * 0.1)
        bone.parent = parent
        bone.use_connect = parent is not None
        parent = bone
    _ = bpy.ops.object.mode_set(mode='OBJECT')
    mesh = bpy.data.meshes.new(f"Body{index}")
    bm = bmesh.new()
    u = max(8, round(math.sqrt(2 * faces)))
    _ = bmesh.ops.create_uvsphere(bm, u_segments=u, v_segments=max(4, u // 2), radius=0.5)
    bmesh.ops.scale(bm, vec=(0.3, 0.3, bones * 0.1), verts=list(bm.verts))
    bmesh.ops.translate(bm, vec=(0.0, 0.0, bones * 0.05), verts=list(bm.verts))
    bm.to_mesh(mesh)
    bm.free()
    body = bpy.data.objects.new(f"Body{index}", mesh)
    scene.collection.objects.link(body)
    body.parent = rig
    groups = [body.vertex_groups.new(name=f"b{b}") for b in range(bones)]
    for vertex in mesh.vertices:
        b = min(bones - 1, max(0, int(vertex.co.z / 0.1)))
        groups[b].add([vertex.index], 1.0, 'REPLACE')
    modifier = body.modifiers.new("Armature", 'ARMATURE')
    assert isinstance(modifier, bpy.types.ArmatureModifier)
    modifier.object = rig
    animation = rig.animation_data_create()
    assert animation is not None and rig.pose is not None
    action = bpy.data.actions.new(f"Sway{index}")
    animation.action = action
    for pose in rig.pose.bones:
        pose.rotation_mode = 'XYZ'
        for frame, angle in ((1, 0.0), (frames // 2, 0.15), (frames, 0.0)):
            pose.rotation_euler = (angle, 0.0, 0.0)
            _ = pose.keyframe_insert("rotation_euler", frame=frame)
    return body


def bench_scene(count: int, rigs: int = 50, frames: int = 10, rig_faces: int = 32_768) -> dict[str, Any]:
    import bmesh
    import bpy
    import numpy as np

    _ = bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    base = bpy.data.meshes.new("Base")
    bm = bmesh.new()
    _ = bmesh.ops.create_uvsphere(bm, u_segments=32, v_segments=16, radius=0.4)
    bm.to_mesh(base)
    bm.free()
    positions = np.empty(len(base.vertices) * 3, dtype=np.float32)
    base.vertices.foreach_get("co", positions)
    rng = np.random.default_rng(1)
    side = math.ceil(math.sqrt(count))
    for i in range(count):
        mesh = base.copy()
        assert mesh is not None
        mesh.vertices.foreach_set("co", positions + rng.normal(0.0, 0.002, positions.shape).astype(np.float32))
        obj = bpy.data.objects.new(f"Prop{i}", mesh)
        obj.location = (i % side * 1.0, i // side * 1.0, 0.0)
        scene.collection.objects.link(obj)
    bpy.data.meshes.remove(base)
    bodies = [_rig(i, rig_faces) for i in range(rigs)]
    scene.frame_start, scene.frame_end = 1, 24
    start = time.perf_counter()
    bpy.context.view_layer.update()
    first = time.perf_counter() - start

    def per_frame() -> float:
        scene.frame_set(1)
        start = time.perf_counter()
        for frame in range(2, 2 + frames):
            scene.frame_set(frame)
        return (time.perf_counter() - start) / frames

    rigs_on = statistics.median(per_frame() for _ in range(3))
    for body in bodies:
        body.modifiers["Armature"].show_viewport = False
    bpy.context.view_layer.update()
    rigs_off = statistics.median(per_frame() for _ in range(3))
    triangles = sum(len(o.data.polygons) for o in scene.objects if o.type == 'MESH')
    return {"objects": count, "rigs": rigs, "rig_faces": rig_faces, "faces": triangles, "first_evaluation": first,
            "frame_rigs_on": rigs_on, "frame_rigs_off": rigs_off}


def _milliseconds(seconds: float) -> str:
    return f"{seconds * 1000.0:,.0f} ms" if seconds >= 0.01 else f"{seconds * 1000.0:.1f} ms"


def report(meshes: Sequence[dict[str, Any]], scenes: Sequence[dict[str, Any]]) -> str:
    lines = [("| Faces | Edit enter | Edit exit | BMesh round trip | Select all + move | foreach_set positions "
              "| Depsgraph update after | Evaluated normals after |"),
             "|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for m in meshes:
        lines.append(f"| {m['faces']:,} | {_milliseconds(m['edit_enter'])} | {_milliseconds(m['edit_exit'])} | "
                     f"{_milliseconds(m['bmesh_roundtrip'])} | {_milliseconds(m['select_all_transform'])} | "
                     f"{_milliseconds(m['foreach_set_positions'])} | {_milliseconds(m['deps_update_after_edit'])} | "
                     f"{_milliseconds(m['evaluated_normals_after_edit'])} |")
    if meshes:
        lines.append("")
        lines.append(f"Select all + move ran through `{meshes[-1]['transform_via']}`.")
    lines += ["", ("| Objects (own mesh) | + rigs (faces each) | Faces | First evaluation | Frame, rigs on "
                   "| Frame, rigs off |"), "|---:|---:|---:|---:|---:|---:|"]
    for s in scenes:
        lines.append(f"| {s['objects']:,} | {s['rigs']} ({s['rig_faces']:,}) | {s['faces']:,} | "
                     f"{_milliseconds(s['first_evaluation'])} | "
                     f"{_milliseconds(s['frame_rigs_on'])} | {_milliseconds(s['frame_rigs_off'])} |")
    return "\n".join(lines)


def _loop(operation: str, faces: int, objects: int, rig_faces: int = 32_768) -> None:
    """Build the case, let any process trace this one, say so, then repeat ``operation`` until
    killed."""
    import ctypes

    import bpy

    obj: Any = None
    if operation == "frame_rigs":
        _ = bench_scene(objects, frames=1, rig_faces=rig_faces)
        for body in (o for o in bpy.context.scene.objects if o.name.startswith("Body")):
            body.modifiers["Armature"].show_viewport = True
    else:
        _ = bpy.ops.wm.read_factory_settings(use_empty=True)
        obj = _grid("Dense", faces)
        bpy.context.view_layer.update()
    libc = ctypes.CDLL(None)
    pr_set_ptracer, pr_set_ptracer_any = 0x59616D61, ctypes.c_ulong(-1)
    _ = libc.prctl(pr_set_ptracer, pr_set_ptracer_any, 0, 0, 0)
    print(f"READY {os.getpid()}", flush=True)
    frame = 1
    while True:
        if operation == "edit_toggle":
            _edit(True)
            _edit(False)
        elif operation == "bmesh":
            _bmesh_roundtrip(obj)
        elif operation == "transform":
            if bpy.context.mode != 'EDIT_MESH':
                _edit(True)
            _ = _transform()
        elif operation == "deps_update":
            _ = _position_edit(obj)
        else:
            frame = frame % 24 + 1
            bpy.context.scene.frame_set(frame)


def blender_main(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(prog="bench_dense.py (in Blender)")
    commands = parser.add_subparsers(dest="command", required=True)
    bench = commands.add_parser("bench")
    _ = bench.add_argument("--faces", type=int, nargs="*", default=[250_000, 1_000_000, 4_000_000])
    _ = bench.add_argument("--scenes", type=int, nargs="*", default=[500, 2_000, 5_000])
    _ = bench.add_argument("--rig-faces", type=int, default=32_768)
    _ = bench.add_argument("--json", type=Path)
    loop = commands.add_parser("loop")
    _ = loop.add_argument("operation")
    _ = loop.add_argument("--faces", type=int, default=1_000_000)
    _ = loop.add_argument("--objects", type=int, default=2_000)
    args = parser.parse_args(argv)
    if args.command == "loop":
        _loop(str(args.operation), int(args.faces), int(args.objects))
        return
    meshes: list[dict[str, Any]] = []
    for faces in args.faces:
        meshes.append(bench_mesh(int(faces), repeats=3 if faces <= 1_000_000 else 2))
        print(f"bench: {faces:,} faces: {meshes[-1]}", file=sys.stderr, flush=True)
    scenes: list[dict[str, Any]] = []
    for count in args.scenes:
        scenes.append(bench_scene(int(count), rig_faces=int(args.rig_faces)))
        print(f"bench: {count:,} objects: {scenes[-1]}", file=sys.stderr, flush=True)
    import bpy

    result = {"blender": bpy.app.version_string, "build_hash": bpy.app.build_hash.decode(), "threads": os.cpu_count(),
              "meshes": meshes, "scenes": scenes}
    if args.json is not None:
        _ = Path(args.json).write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(report(meshes, scenes), flush=True)


# ---------------------------------------------------------------------------------------------
# Profiling, from a shell

_IDLE = ("futex", "poll", "nanosleep", "epoll_wait", "sched_yield", "pthread_cond", "select", "__lll_lock_wait",
         "sigtimedwait", "syscall", "tbb::detail::r1::")


def _stacks(text: str) -> dict[int, list[str]]:
    """eu-stack's output: thread id to function names, innermost first."""
    threads: dict[int, list[str]] = {}
    current: list[str] | None = None
    for line in text.splitlines():
        if line.startswith("TID "):
            current = threads.setdefault(int(line[4:].rstrip(":")), [])
        elif line.startswith("#") and current is not None:
            parts = line.split(None, 2)
            current.append(parts[2].strip() if len(parts) > 2 else "??")
    return threads


def _name(frame: str) -> str:
    """A frame's function without its argument list (C++ overloads fold together)."""
    depth = 0
    for i, char in enumerate(frame):
        if char == "<":
            depth += 1
        elif char == ">":
            depth -= 1
        elif char == "(" and depth == 0 and i > 0:
            return frame[:i]
    return frame


def profile(operation: str, faces: int, objects: int, samples: int, interval: float, blender: Path,
            warmup: float) -> str:
    script = Path(__file__).resolve()
    process = subprocess.Popen([str(blender), "-b", "--factory-startup", "--python", str(script), "--", "loop",
                                operation, "--faces", str(faces), "--objects", str(objects)],
                               stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    try:
        assert process.stdout is not None
        pid = 0
        for line in process.stdout:
            if line.startswith("READY "):
                pid = int(line.split()[1])
                break
        if not pid:
            raise RuntimeError("Blender exited before the loop started")
        time.sleep(warmup)
        main_inclusive: Counter[str] = Counter()
        main_self: Counter[str] = Counter()
        busy_self: Counter[str] = Counter()
        main_samples = busy_samples = 0
        for _ in range(samples):
            result = subprocess.run(["eu-stack", "-p", str(pid)], capture_output=True, text=True, check=False)
            for tid, frames in _stacks(result.stdout).items():
                names = [_name(f) for f in frames]
                if not names:
                    continue
                if tid == pid:
                    main_samples += 1
                    main_self[names[0]] += 1
                    main_inclusive.update(set(names))
                if not any(token in names[0] for token in _IDLE):
                    busy_samples += 1
                    busy_self[names[0]] += 1
            time.sleep(interval)
    finally:
        process.kill()
        _ = process.wait()
    lines = [f"{operation}: {main_samples} main-thread samples, {busy_samples} busy thread samples (all threads)", "",
             "Main thread, inclusive (share of its samples with the function on the stack):"]
    skip = ("main", "__libc_start", "_start", "WM_main", "BPY_run", "PyEval", "_PyEval", "PyObject_", "_PyObject_",
            "pyop_call", "WM_operator_call", "wm_operator", "run_mod", "pyrun", "PyRun", "_PyRun", "PyCFunction",
            "cfunction", "method_vectorcall", "bpy_", "_Py", "Py", "builtin_", "python_script_exec")
    shown = 0
    for name, count in main_inclusive.most_common():
        if name.startswith(skip):
            continue
        lines.append(f"  {100.0 * count / max(main_samples, 1):5.1f}%  {name}")
        shown += 1
        if shown == 25:
            break
    lines += ["", "Main thread, self:"]
    lines += [f"  {100.0 * c / max(main_samples, 1):5.1f}%  {n}" for n, c in main_self.most_common(12)]
    lines += ["", "All threads, busy samples, self:"]
    lines += [f"  {100.0 * c / max(busy_samples, 1):5.1f}%  {n}" for n, c in busy_self.most_common(15)]
    return "\n".join(lines)


def shell_main(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(prog="bench_dense.py")
    commands = parser.add_subparsers(dest="command", required=True)
    prof = commands.add_parser("profile")
    _ = prof.add_argument("operation", choices=("edit_toggle", "bmesh", "transform", "deps_update", "frame_rigs"))
    _ = prof.add_argument("--faces", type=int, default=1_000_000)
    _ = prof.add_argument("--objects", type=int, default=2_000)
    _ = prof.add_argument("--samples", type=int, default=200)
    _ = prof.add_argument("--interval", type=float, default=0.02)
    _ = prof.add_argument("--warmup", type=float, default=3.0)
    _ = prof.add_argument("--blender", type=Path, default=BLENDER)
    args = parser.parse_args(argv)
    print(profile(str(args.operation), int(args.faces), int(args.objects), int(args.samples), float(args.interval),
                  Path(args.blender), float(args.warmup)))


if __name__ == "__main__":
    if "bpy" in sys.modules or any(arg == "--python" for arg in sys.argv):
        blender_main(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    else:
        shell_main(sys.argv[1:])
