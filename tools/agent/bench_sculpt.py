#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Sculpting at 50-100M faces in the Agent build (gap list 3, G15): the agent's headless steps.

Benchmark, from a shell (one Blender process per size, so each size's peak memory is its own)::

    python3 tools/agent/bench_sculpt.py bench [--faces 25000000 50000000 100000000] [--no-spatial]
        [--json results.json]

On a closed quad sphere of ``--faces`` faces made by ``_agent.make_dense`` it times: making it
(and its first evaluation), the first ``agent.sculpt.stroke`` (20 DRAW dabs, the brush covering
200k vertices) and the strokes after it, a ``vdm_stamp`` covering 500k vertices without
densify (the first, and the median of three after it), ``health.report`` (with and without self-intersections), ``snapshot.multiview`` with
four views, a checkpoint push and restore around a stroke (and the memory it holds), and saving
and reopening the .blend (uncompressed, under ``--out``). It reports the peak resident memory
(``VmHWM``) of each size. A size whose memory, projected from the size before it, would not fit
in what the machine has available is skipped and reported as such.

The steps a person takes in sculpt mode are in ``bench_sculpt_gui.py``; run them with::

    python3 tools/agent/bench_sculpt.py gui [--faces ...] [--json results.json]

Profile one step, from a shell::

    python3 tools/agent/bench_sculpt.py profile stroke --faces 25000000 [--samples 200]

It starts the build looping that step (``make``, ``stroke``, ``vdm_stamp``, ``health``,
``snapshot``, ``checkpoint``, ``save``, ``load``, or in a window ``enter_sculpt``, ``dab``,
``orbit``, ``undo``), samples every thread's stack with ``eu-stack`` and prints where the main
thread spends its time, as ``bench_dense.py profile`` does.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import subprocess
import sys
import threading
import time
from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from agent_paths import BLENDER, ROOT  # noqa: E402 # pyright: ignore[reportImplicitRelativeImport]

#: Benchmark files: on disk, since /tmp is memory here.
OUT = ROOT / "bench-out"
STROKE_VERTS = 200_000
STAMP_VERTS = 500_000
STROKE_DABS = 20
#: Projected peak memory must leave this much of MemAvailable free.
HEADROOM_GB = 3.0
#: A checkpoint's own data beside the arrays it shares (ID structs, settings): allowed on top of
#: the one positions array a stroke stops sharing with it.
MEMFILE_OWN_GB = 1 / 16

# ---------------------------------------------------------------------------------------------
# Memory


def memory_gb(field: str = "VmRSS") -> float:
    """This process's ``VmRSS`` or ``VmHWM`` (peak) in GB."""
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith(field + ":"):
            return int(line.split()[1]) / 1024**2
    return math.nan


def available_gb() -> float:
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) / 1024**2
    return math.nan


# ---------------------------------------------------------------------------------------------
# Inside Blender


def dense_object(faces: int, spatial: bool, name: str = "Dense") -> tuple[Any, float]:
    """A closed quad sphere of about ``faces`` faces, evaluated; and the seconds it took."""
    import _agent
    import bpy

    start = time.perf_counter()
    mesh = bpy.data.meshes.new(name)
    _ = _agent.make_dense(mesh, faces, shape="SPHERE", spatial_order=spatial)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    bpy.context.view_layer.update()
    return obj, time.perf_counter() - start


def stroke_radius(verts: int, covered: int) -> float:
    """The radius of a brush sphere around a point of the unit sphere covering ``covered`` of
    ``verts`` evenly spread vertices (a cap of chord radius r has area pi r^2)."""
    return 2.0 * math.sqrt(covered / verts)


def stamp_radius(verts: int, covered: int) -> float:
    """The half side of a VDM stamp's square covering ``covered`` vertices (area 4 r^2)."""
    return math.sqrt(math.pi * covered / verts)


def arc(start_deg: float, length: float, points: int = 10) -> list[list[float]]:
    """Points along the equator of the unit sphere from longitude ``start_deg``, ``length`` long."""
    a0 = math.radians(start_deg)
    return [[math.cos(a0 + length * i / (points - 1)), math.sin(a0 + length * i / (points - 1)), 0.0]
            for i in range(points)]


def dome(side: int = 64) -> Any:
    import numpy as np

    centres = (np.arange(side) + 0.5) / side * 2.0 - 1.0
    x, y = np.meshgrid(centres, centres)
    height = 0.3 * np.exp(-(x * x + y * y) / 0.2)
    return np.stack([np.zeros_like(x), np.zeros_like(x), height], axis=-1).astype(np.float32)


def reset_peak() -> None:
    """Start ``VmHWM`` again from the current resident size (Linux 4.0+)."""
    _ = Path("/proc/self/clear_refs").write_text("5")


def run(faces: int, spatial: bool, out: Path, only: Sequence[str] = ()) -> dict[str, Any]:
    """
    The agent steps on one dense sphere (``only`` those named, when given), each timed
    (``<step>_s``) with the resident memory before it and its peak (``<step>_rss_before_gb``,
    ``<step>_peak_gb``).
    """
    import bpy
    from agent import checkpoint, health, sculpt, snapshot

    _ = bpy.ops.wm.read_factory_settings(use_empty=True)
    result: dict[str, Any] = {"faces_asked": faces, "spatial_order": spatial, "rss_start_gb": memory_gb()}
    reset_peak()
    obj, result["make_s"] = dense_object(faces, spatial)
    result["make_peak_gb"] = memory_gb("VmHWM")
    verts = len(obj.data.vertices)
    result |= {"faces": len(obj.data.polygons), "verts": verts, "rss_made_gb": memory_gb(),
               "positions_gb": verts * 12 / 1024**3}
    radius = stroke_radius(verts, STROKE_VERTS)
    length = (STROKE_DABS - 1) * 0.2 * radius
    turn = iter(range(0, 360, 23))

    def stroke() -> dict[str, Any]:
        return sculpt.stroke(bpy.data.objects["Dense"], "DRAW", arc(float(next(turn)), length), radius, 0.2)

    def first_stroke() -> None:
        found = stroke()
        result["stroke_dabs"], result["stroke_verts_moved"] = found["dabs"], found["verts_moved"]

    def later_strokes() -> None:
        if "first_stroke" not in result:
            _ = stroke()  # the strokes timed here come after a first one
        times = []
        for _ in range(3):
            start = time.perf_counter()
            _ = stroke()
            times.append(time.perf_counter() - start)
        result["stroke_median_s"] = statistics.median(times)

    def stamp() -> None:
        # As the strokes: the first stamp on a dense mesh builds its sculpt index, so it is timed
        # on its own row, and the row "vdm_stamp" is the median of the stamps after it.
        times = []
        for location in ([0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]):
            start = time.perf_counter()
            found = sculpt.vdm_stamp(bpy.data.objects["Dense"], dome(), location, stamp_radius(verts, STAMP_VERTS),
                                     densify=False)
            times.append(time.perf_counter() - start)
            result["vdm_stamp_verts_moved"] = found["verts_moved"]
        result["vdm_stamp_first_s"] = times[0]
        result["vdm_stamp_median_s"] = statistics.median(times[1:])

    def held() -> None:
        _ = stroke()  # caches as a stroke leaves them
        # What a checkpoint holds through a stroke: what dropping it then, without restoring, frees
        # (the arrays the stroke stopped sharing with it). Differences of resident size around the
        # stroke itself are noise here: a stroke allocates and frees gigabytes the allocator keeps.
        name = checkpoint.push("bench")
        _ = stroke()
        bpy.context.view_layer.update()  # the evaluated mesh lets go of the old positions
        result["checkpoint_reported_gb"] = dict(checkpoint.list())[name] / 1024**3
        holding = memory_gb()
        checkpoint.drop(name)
        result["checkpoint_held_gb"] = holding - memory_gb()
        start = time.perf_counter()
        name = checkpoint.push("bench")
        result["checkpoint_push_only_s"] = time.perf_counter() - start
        result["checkpoint_bytes_gb"] = dict(checkpoint.list())[name] / 1024**3
        _ = stroke()
        start = time.perf_counter()
        checkpoint.restore(name)
        result["checkpoint_restore_only_s"] = time.perf_counter() - start
        checkpoint.drop(name)
        result["checkpoint_push_restore_s"] = result["checkpoint_push_only_s"] + result["checkpoint_restore_only_s"]

    path = out / f"dense_{faces}.blend"

    def save() -> None:
        _ = bpy.ops.wm.save_as_mainfile(filepath=str(path), compress=False)
        result["file_gb"] = path.stat().st_size / 1024**3

    def load() -> None:
        _ = bpy.ops.wm.open_mainfile(filepath=str(path))
        bpy.context.view_layer.update()

    steps: list[tuple[str, Callable[[], object]]] = [
        ("first_stroke", first_stroke),
        ("stroke", later_strokes),
        ("vdm_stamp", stamp),
        ("health", lambda: health.report(bpy.data.objects["Dense"])),
        ("health_no_self_intersections", lambda: health.report(bpy.data.objects["Dense"], self_intersections=False)),
        ("snapshot", lambda: snapshot.multiview([bpy.data.objects["Dense"]], views=("front", "right", "back", "top"),
                                                filepath=str(out / f"snapshot_{faces}.png"))),
        ("checkpoint", held),
        ("save", save),
        ("load", load),
    ]
    for name, step in steps:
        if only and name not in only:
            continue
        result[f"{name}_rss_before_gb"] = memory_gb()
        reset_peak()
        start = time.perf_counter()
        _ = step()
        result[f"{name}_s"] = time.perf_counter() - start
        result[f"{name}_peak_gb"] = memory_gb("VmHWM")
        print(f"bench: {faces:,}: {name} {result[f'{name}_s']:.2f} s, peak {result[f'{name}_peak_gb']:.1f} GB",
              file=sys.stderr, flush=True)
    if "stroke_median_s" in result:
        result["stroke_s"] = result["stroke_median_s"]
    if "vdm_stamp_median_s" in result:
        result["vdm_stamp_s"] = result["vdm_stamp_median_s"]
    path.unlink(missing_ok=True)
    return result


def _loop(step: str, faces: int, spatial: bool, out: Path) -> None:
    """Build the case, let any process trace this one, say so, then repeat ``step`` until killed."""
    import ctypes

    import bpy
    from agent import checkpoint, health, sculpt, snapshot

    _ = bpy.ops.wm.read_factory_settings(use_empty=True)
    obj, _seconds = dense_object(faces, spatial)
    verts = len(obj.data.vertices)
    radius = stroke_radius(verts, STROKE_VERTS)
    length = (STROKE_DABS - 1) * 0.2 * radius
    path = out / f"loop_{faces}.blend"
    if step == "load":
        _ = bpy.ops.wm.save_as_mainfile(filepath=str(path), compress=False)
    libc = ctypes.CDLL(None)
    pr_set_ptracer, pr_set_ptracer_any = 0x59616D61, ctypes.c_ulong(-1)
    _ = libc.prctl(pr_set_ptracer, pr_set_ptracer_any, 0, 0, 0)
    print(f"READY {os.getpid()}", flush=True)
    turn = 0.0
    while True:
        turn = (turn + 37.0) % 360.0
        if step == "make":
            bpy.data.objects.remove(obj)
            obj, _seconds = dense_object(faces, spatial)
        elif step == "stroke":
            _ = sculpt.stroke(obj, "DRAW", arc(turn, length), radius, 0.2)
        elif step == "vdm_stamp":
            _ = sculpt.vdm_stamp(obj, dome(), [0.0, 0.0, 1.0], stamp_radius(verts, STAMP_VERTS), densify=False)
        elif step == "health":
            _ = health.report(obj)
        elif step == "snapshot":
            _ = snapshot.multiview([obj], views=("front", "right", "back", "top"),
                                   filepath=str(out / "loop_snapshot.png"))
        elif step == "checkpoint":
            name = checkpoint.push("bench")
            _ = sculpt.stroke(obj, "DRAW", arc(turn, length), radius, 0.2)
            checkpoint.restore(name)
            checkpoint.drop(name)
            obj = bpy.data.objects["Dense"]
        elif step == "save":
            _ = bpy.ops.wm.save_as_mainfile(filepath=str(path), compress=False)
        elif step == "load":
            _ = bpy.ops.wm.open_mainfile(filepath=str(path))
            bpy.context.view_layer.update()


def blender_main(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(prog="bench_sculpt.py (in Blender)")
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("run")
    _ = one.add_argument("--faces", type=int, required=True)
    _ = one.add_argument("--no-spatial", action="store_true")
    _ = one.add_argument("--out", type=Path, default=OUT)
    _ = one.add_argument("--json", type=Path, required=True)
    _ = one.add_argument("--only", default="", help="comma-separated steps to run (default: all)")
    loop = commands.add_parser("loop")
    _ = loop.add_argument("step")
    _ = loop.add_argument("--faces", type=int, required=True)
    _ = loop.add_argument("--no-spatial", action="store_true")
    _ = loop.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args(argv)
    Path(args.out).mkdir(parents=True, exist_ok=True)
    if args.command == "loop":
        _loop(str(args.step), int(args.faces), not args.no_spatial, Path(args.out))
        return
    only = [step for step in str(args.only).split(",") if step]
    result = run(int(args.faces), not args.no_spatial, Path(args.out), only)
    _ = Path(args.json).write_text(json.dumps(result, indent=2), encoding="utf-8")


# ---------------------------------------------------------------------------------------------
# From a shell

#: Each row: the label, the result keys summed into it, its target and the unit.
ROWS: tuple[tuple[str, tuple[str, ...], float, str], ...] = (
    ("make the sphere (and evaluate it)", ("make_s",), math.inf, "s"),
    ("first `sculpt.stroke`", ("first_stroke_s",), 15.0, "s"),
    ("a stroke after that (20 dabs, 200k verts)", ("stroke_s",), 1.0, "s"),
    ("first `vdm_stamp` (builds the index on a dense mesh)", ("vdm_stamp_first_s",), 15.0, "s"),
    ("`vdm_stamp` after that, 500k verts, no densify", ("vdm_stamp_s",), 1.0, "s"),
    ("`health.report`", ("health_s",), 10.0, "s"),
    ("`health.report`, no self-intersections", ("health_no_self_intersections_s",), 10.0, "s"),
    ("`snapshot.multiview`, 4 views", ("snapshot_s",), 10.0, "s"),
    ("checkpoint push + restore", ("checkpoint_push_restore_s",), 2.0, "s"),
    ("checkpoint memory held through a stroke", ("checkpoint_held_gb",), math.nan, "GB"),
    ("checkpoint size reported through a stroke", ("checkpoint_reported_gb",), math.nan, "GB"),
    ("one positions array", ("positions_gb",), math.inf, "GB"),
    ("save the .blend", ("save_s",), 90.0, "s"),
    ("reload the .blend (and evaluate it)", ("load_s",), 90.0, "s"),
    ("peak resident memory (largest step)", ("peak_rss_gb",), 40.0, "GB"),
)
def table(results: Sequence[dict[str, Any]]) -> str:
    sizes = [r for r in results if "skipped" not in r]
    head = "| Step | Target | " + " | ".join(f"{r['faces'] / 1e6:.0f}M faces" for r in sizes) + " |"
    lines = [head, "|---|---|" + "---|" * len(sizes)]
    for label, keys, target, unit in ROWS:
        cells = []
        for r in sizes:
            if not all(k in r for k in keys):
                cells.append("crashed" if "crashed" in r and not r.get("skipped_memory") else "skipped (memory)")
                continue
            value = sum(float(r[k]) for k in keys)
            if unit == "GB" and math.isnan(target):  # the array, plus the file structure a memfile holds itself
                limit = float(r["positions_gb"]) + MEMFILE_OWN_GB
                mark = " ✗" if value > limit else ""
                cells.append(f"{value:.2f} {unit} ({value / float(r['positions_gb']):.2f}×){mark}")
                continue
            mark = " ✗" if value > target else ""
            cells.append(f"{value:.2f} {unit}{mark}")
        shown = (f"≤ one positions array + {MEMFILE_OWN_GB * 1024:g} MB" if math.isnan(target)
                 else ("—" if math.isinf(target) else f"≤ {target:g} {unit}"))
        lines.append(f"| {label} | {shown} | " + " | ".join(cells) + " |")
    lines += [f"\nSkipped: {r['faces_asked'] / 1e6:.0f}M faces: {r['skipped']}" for r in results if "skipped" in r]
    lines += [f"\nCrashed at {r['faces'] / 1e6:.0f}M faces: {r['crashed']}" for r in sizes if "crashed" in r]
    lines += [f"\nAt {r['faces'] / 1e6:.0f}M faces, skipped for memory (projected peak GB, with the mesh): "
              f"{r['skipped_memory']}" for r in sizes if r.get("skipped_memory")]
    return "\n".join(lines)


def projected_gb(done: Sequence[dict[str, Any]], faces: int, step: str) -> float | None:
    """
    A step's peak memory at ``faces``: the made mesh plus what the step itself adds, both scaled
    from the largest size the step ran at (both grow linearly with the mesh).
    """
    measured = [r for r in done if "skipped" not in r and f"{step}_peak_gb" in r]
    if not measured:
        return None
    r = max(measured, key=lambda found: found["faces"])
    if step == "make":
        return float(r["make_peak_gb"]) * faces / float(r["faces"])
    own = float(r[f"{step}_peak_gb"]) - float(r[f"{step}_rss_before_gb"])
    return (float(r["rss_made_gb"]) + max(own, 0.0)) * faces / float(r["faces"])


#: Steps run together in one process (each group after making the mesh), the later needing the earlier.
GROUPS: tuple[tuple[str, ...], ...] = (("first_stroke",), ("stroke",), ("vdm_stamp",), ("health",),
                                       ("health_no_self_intersections",), ("snapshot",), ("checkpoint",),
                                       ("save", "load"))


def bench(sizes: Sequence[int], spatial: bool, blender: Path, script: Path, extra: Sequence[str], out: Path,
          groups: Sequence[Sequence[str]] = GROUPS, whole: bool = False) -> list[dict[str, Any]]:
    """
    Run ``script`` per size, smallest first: one fresh process per group of steps (or one for
    them all, with ``whole``, when each step needs the one before), so a step's memory is its own
    and the mesh's. A group whose projected peak exceeds what is available is skipped, as is a
    size whose mesh would not fit.
    """
    results: list[dict[str, Any]] = []
    out.mkdir(parents=True, exist_ok=True)
    batches = [[step for group in groups for step in group]] if whole else [list(group) for group in groups]
    for faces in sorted(sizes):
        merged: dict[str, Any] = {}
        skipped: dict[str, float] = {}
        crashed: list[str] = []
        for batch in batches:
            free = available_gb() - HEADROOM_GB
            needs = {step: need for step in ("make", *batch)
                     if (need := projected_gb(results, faces, step)) is not None and need > free}
            if "make" in needs:
                merged = {"faces_asked": faces, "skipped": f"making it needs about {needs['make']:.1f} GB, "
                          f"{free:.1f} GB available after {HEADROOM_GB:g} GB headroom"}
                break
            if needs:
                skipped |= {step: round(need, 1) for step, need in needs.items()}
                print(f"bench: {faces:,}: skipped {batch} for memory: {needs}", file=sys.stderr, flush=True)
                continue
            target = out / f"result_{faces}.json"
            command = [str(blender), *extra, "--factory-startup", "--python", str(script), "--", "run",
                       "--faces", str(faces), "--out", str(out), "--json", str(target), "--only", ",".join(batch)]
            if not spatial:
                command.append("--no-spatial")
            started = time.perf_counter()
            finished = subprocess.run(command, stdout=subprocess.PIPE, stderr=None, text=True, check=False,
                                      timeout=7200)
            found: dict[str, Any] = {}
            if target.exists():  # a window run saves after each step, so a crash can leave results
                found = json.loads(target.read_text(encoding="utf-8"))
                target.unlink()
            if finished.returncode != 0:  # a crash is a result: name the step it happened in, and go on
                step = next((step for step in ("make", *batch) if f"{step}_peak_gb" not in found), "the end")
                crashed.append(f"exit {finished.returncode} in {step}")
                print(f"bench: {faces:,}: {crashed[-1]}", file=sys.stderr, flush=True)
            if not found:
                continue
            found["wall_s"] = time.perf_counter() - started + float(merged.get("wall_s", 0.0))
            merged |= found
        if crashed:
            merged["crashed"] = "; ".join(crashed)
        if "faces" not in merged and "skipped" not in merged:
            why = merged.get("crashed") or (f"too little memory (projected peak GB, with the mesh: {skipped}), "
                                            f"{available_gb() - HEADROOM_GB:.1f} GB available after "
                                            f"{HEADROOM_GB:g} GB headroom")
            merged = {"faces_asked": faces, "skipped": why}
        merged["skipped_memory"] = skipped
        if "skipped" not in merged:
            merged["peak_rss_gb"] = max(v for k, v in merged.items() if k.endswith("_peak_gb"))
        results.append(merged)
    return results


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


_IDLE = ("futex", "poll", "nanosleep", "epoll_wait", "sched_yield", "pthread_cond", "select", "__lll_lock_wait",
         "sigtimedwait", "syscall", "tbb::detail::r1::")
_GLUE = ("main", "__libc_start", "_start", "WM_main", "BPY_run", "PyEval", "_PyEval", "PyObject_", "_PyObject_",
         "pyop_call", "WM_operator_call", "wm_operator", "run_mod", "pyrun", "PyRun", "_PyRun", "PyCFunction",
         "cfunction", "method_vectorcall", "bpy_", "_Py", "Py", "builtin_", "python_script_exec", "wm_event",
         "wm_handler", "wm_window", "ghost", "GHOST", "BLI_timer", "wm_timer", "bpy_app_timer")


def profile(step: str, command: list[str], samples: int, interval: float, warmup: float) -> str:
    """Sample the stacks of the process ``command`` starts once it prints READY <pid>."""
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    try:
        assert process.stdout is not None
        pid = 0
        for line in process.stdout:
            if line.startswith("READY "):
                pid = int(line.split()[1])
                break
        if not pid:
            raise RuntimeError("Blender exited before the loop started")
        # Keep reading what the loop prints: a window draw reports its time on every call, and once
        # the pipe is full Blender's main thread would wait in write(), and the samples with it.
        stdout = process.stdout
        threading.Thread(target=lambda: sum(0 for _ in stdout), daemon=True).start()
        time.sleep(warmup)
        inclusive: Counter[str] = Counter()
        self_time: Counter[str] = Counter()
        busy: Counter[str] = Counter()
        main_samples = busy_samples = 0
        for _ in range(samples):
            found = subprocess.run(["eu-stack", "-p", str(pid)], capture_output=True, text=True, check=False)
            for tid, frames in _stacks(found.stdout).items():
                names = [_name(f) for f in frames]
                if not names:
                    continue
                if tid == pid:
                    main_samples += 1
                    self_time[names[0]] += 1
                    inclusive.update(set(names))
                if not any(token in names[0] for token in _IDLE):
                    busy_samples += 1
                    busy[names[0]] += 1
            time.sleep(interval)
    finally:
        process.kill()
        _ = process.wait()
    lines = [f"{step}: {main_samples} main-thread samples, {busy_samples} busy samples over all threads", "",
             "Main thread, inclusive:"]
    shown = 0
    for name, count in inclusive.most_common():
        if name.startswith(_GLUE):
            continue
        lines.append(f"  {100.0 * count / max(main_samples, 1):5.1f}%  {name}")
        shown += 1
        if shown == 50:
            break
    lines += ["", "Main thread, self:"]
    lines += [f"  {100.0 * c / max(main_samples, 1):5.1f}%  {n}" for n, c in self_time.most_common(12)]
    lines += ["", "All threads, busy, self:"]
    lines += [f"  {100.0 * c / max(busy_samples, 1):5.1f}%  {n}" for n, c in busy.most_common(15)]
    return "\n".join(lines)


GUI_STEPS = ("enter_sculpt", "dab", "orbit", "undo")
AGENT_STEPS = ("make", "stroke", "vdm_stamp", "health", "snapshot", "checkpoint", "save", "load")


def shell_main(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(prog="bench_sculpt.py")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("bench", "gui"):
        sub = commands.add_parser(name)
        _ = sub.add_argument("--faces", type=int, nargs="*", default=[25_000_000, 50_000_000, 100_000_000])
        _ = sub.add_argument("--no-spatial", action="store_true")
        _ = sub.add_argument("--json", type=Path)
        _ = sub.add_argument("--out", type=Path, default=OUT)
        _ = sub.add_argument("--blender", type=Path, default=BLENDER)
        _ = sub.add_argument("--gpu-backend", choices=("vulkan", "opengl"), help="Blender's default if not given")
    prof = commands.add_parser("profile")
    _ = prof.add_argument("step", choices=AGENT_STEPS + GUI_STEPS)
    _ = prof.add_argument("--faces", type=int, default=25_000_000)
    _ = prof.add_argument("--no-spatial", action="store_true")
    _ = prof.add_argument("--samples", type=int, default=200)
    _ = prof.add_argument("--interval", type=float, default=0.02)
    _ = prof.add_argument("--warmup", type=float, default=3.0)
    _ = prof.add_argument("--out", type=Path, default=OUT)
    _ = prof.add_argument("--blender", type=Path, default=BLENDER)
    _ = prof.add_argument("--gpu-backend", choices=("vulkan", "opengl"), help="Blender's default if not given")
    args = parser.parse_args(argv)
    backend = ["--gpu-backend", str(args.gpu_backend)] if args.gpu_backend else []
    # A window's frames are timed as presented; VSync would round each one up to the display's refresh.
    window = [*backend, "--gpu-vsync", "off"]
    here = Path(__file__).resolve().parent
    spatial = not args.no_spatial
    if args.command == "profile":
        step = str(args.step)
        Path(args.out).mkdir(parents=True, exist_ok=True)
        if step in GUI_STEPS:
            command = [str(args.blender), *window, "--factory-startup", "--python", str(here / "bench_sculpt_gui.py"), "--",
                       "loop", step, "--faces", str(args.faces)]
        else:
            command = [str(args.blender), "-b", "--factory-startup", "--python", str(here / "bench_sculpt.py"), "--",
                       "loop", step, "--faces", str(args.faces), "--out", str(args.out)]
        if not spatial:
            command.append("--no-spatial")
        print(profile(step, command, int(args.samples), float(args.interval), float(args.warmup)))
        return
    if args.command == "gui":
        from bench_sculpt_gui import STEPS as GUI_RUN_STEPS  # pyright: ignore[reportImplicitRelativeImport]  # a sibling script

        results = bench([int(f) for f in args.faces], spatial, Path(args.blender), here / "bench_sculpt_gui.py", window,
                        Path(args.out), [GUI_RUN_STEPS[1:]], whole=True)
    else:
        results = bench([int(f) for f in args.faces], spatial, Path(args.blender), here / "bench_sculpt.py", ["-b"],
                        Path(args.out))
    if args.json is not None:
        _ = Path(args.json).write_text(json.dumps(results, indent=2), encoding="utf-8")
    if args.command == "gui":
        from bench_sculpt_gui import table as gui_table  # pyright: ignore[reportImplicitRelativeImport]  # a sibling script

        print(gui_table(results))
    else:
        print(table(results))


if __name__ == "__main__":
    if "bpy" in sys.modules or any(arg == "--python" for arg in sys.argv):
        blender_main(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    else:
        shell_main(sys.argv[1:])
