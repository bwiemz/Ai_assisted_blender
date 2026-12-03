# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Sculpting at 50-100M faces in the Agent build (gap list 3, G15): the steps a person takes in a
window. Run it through ``bench_sculpt.py gui``, which starts one Blender window per size::

    python3 tools/agent/bench_sculpt.py gui [--faces 25000000 50000000 100000000]

Inside the window, on a closed quad sphere made by ``_agent.make_dense`` and seen from the
front in solid shading, it times: entering sculpt mode up to the first frame drawn, single Draw
dabs covering 500k vertices each with the frame drawn after them (median and 95th percentile),
frames drawn and presented while the view orbits, undoing one stroke, and leaving sculpt mode; with the
memory each step peaks at, the memory the undo steps keep, and the GPU memory in use after
each step (from ``nvidia-smi``). It saves the results after every step, so a crash keeps the
steps before it, and quits. ``bench_sculpt.py profile dab`` (or ``enter_sculpt``, ``orbit``, ``undo``) loops one step
here for ``eu-stack`` to sample.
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
import traceback
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, final

DAB_VERTS = 500_000
DABS = 30
ORBIT_FRAMES = 60
#: The steps whose peak memory is measured; a size runs whole or not at all (each needs the one before).
STEPS = ("make", "enter_sculpt", "dab", "orbit", "undo", "exit_sculpt")


def _memory_gb(field: str = "VmRSS") -> float:
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith(field + ":"):
            return int(line.split()[1]) / 1024**2
    return math.nan


def _vram_gb() -> float:
    """GPU memory in use on the first NVIDIA card, by every process (other apps' share is the start value)."""
    try:
        found = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                               capture_output=True, text=True, check=True, timeout=10)
        return int(found.stdout.split()[0]) / 1024
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return math.nan


def _reset_peak(result: dict[str, Any] | None = None, step: str = "") -> None:
    """Start ``VmHWM`` again from the current resident size; note that size as ``step``'s start."""
    if result is not None:
        result[f"{step}_rss_before_gb"] = _memory_gb()
    _ = Path("/proc/self/clear_refs").write_text("5")


@final
class Window:
    """The first window's 3D view, and the context its operators need."""

    def __init__(self) -> None:
        import bpy

        self.window = bpy.context.window_manager.windows[0]
        self.area = next(a for a in self.window.screen.areas if a.type == 'VIEW_3D')
        self.region = next(r for r in self.area.regions if r.type == 'WINDOW')
        self.view = self.area.spaces.active.region_3d

    def override(self) -> Any:
        import bpy

        return bpy.context.temp_override(window=self.window, screen=self.window.screen, area=self.area,
                                         region=self.region)

    def draw(self) -> float:
        """Draw the window once and present it; the seconds it took.

        ``DRAW_WIN_SWAP``, not ``DRAW_WIN``: on Vulkan a frame's work reaches the GPU only when the
        window swaps. Without the swap no frame is submitted, so the time leaves out the GPU's
        work, and no GPU buffer freed since the last swap is ever destroyed: GPU memory only grows.
        The swap leaves the context's area and region unset; leaving the nested override restores them.
        """
        import bpy

        start = time.perf_counter()
        with self.override():
            _ = bpy.ops.wm.redraw_timer(type='DRAW_WIN_SWAP', iterations=1)
        return time.perf_counter() - start


def setup(faces: int, spatial: bool, win: Window) -> tuple[Any, float]:
    """The dense sphere, alone in the scene and seen from the front; and the seconds making it took."""
    import _agent
    import bpy
    from mathutils import Quaternion

    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj)
    start = time.perf_counter()
    mesh = bpy.data.meshes.new("Dense")
    _ = _agent.make_dense(mesh, faces, shape="SPHERE", spatial_order=spatial)
    obj = bpy.data.objects.new("Dense", mesh)
    bpy.context.scene.collection.objects.link(obj)
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    bpy.context.view_layer.update()
    made = time.perf_counter() - start
    win.view.view_location = (0.0, 0.0, 0.0)
    win.view.view_distance = 3.2
    win.view.view_perspective = 'PERSP'
    win.view.view_rotation = Quaternion((math.cos(math.pi / 4), math.sin(math.pi / 4), 0.0, 0.0))  # front
    win.area.spaces.active.shading.type = 'SOLID'
    _ = win.draw()
    return obj, made


def brush(verts: int) -> float:
    """The Draw brush, its size locked in scene units to cover ``verts`` vertices; its radius."""
    import bpy

    _ = bpy.ops.brush.asset_activate(asset_library_type='ESSENTIALS',
                                     relative_asset_identifier='brushes/essentials_brushes-mesh_sculpt.blend/Brush/Draw')
    radius = 2.0 * math.sqrt(DAB_VERTS / verts)
    found = bpy.context.tool_settings.sculpt.brush
    found.use_locked_size = 'SCENE'
    found.unprojected_size = 2.0 * radius  # a diameter
    unified = bpy.context.tool_settings.sculpt.unified_paint_settings
    unified.use_locked_size = 'SCENE'
    unified.unprojected_size = 2.0 * radius
    return radius


def dab(x: float, y: float) -> None:
    import bpy

    point = {"name": "dab", "mouse": (x, y), "mouse_event": (x, y), "location": (0.0, 0.0, 0.0), "is_start": True,
             "pressure": 1.0, "time": 0.0, "size": 1.0, "x_tilt": 0.0, "y_tilt": 0.0}
    _ = bpy.ops.sculpt.brush_stroke(stroke=[point], override_location=True)
    # A stroke run from Python leaves its undo step pending (bpy.ops raises the window manager's
    # op_undo_depth, so sculpt's push_end does not push it): push it, as a stroke made by hand
    # does when it ends, or the next undo goes back past every dab to the object-mode step.
    _ = bpy.ops.ed.undo_push(message="Draw")


def orbit(win: Window, degrees: float) -> None:
    from mathutils import Quaternion

    turn = Quaternion((0.0, 0.0, 1.0), math.radians(degrees))
    win.view.view_rotation = turn @ win.view.view_rotation


def percentile(values: Sequence[float], share: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, math.ceil(share * len(ordered)) - 1)]


def run(faces: int, spatial: bool, save: Callable[[dict[str, Any]], None]) -> dict[str, Any]:
    """Every step in order; ``save`` gets the results so far after each, so a crash keeps them."""
    import bpy
    import gpu

    win = Window()
    result: dict[str, Any] = {"faces_asked": faces, "spatial_order": spatial,
                              "gpu_backend": gpu.platform.backend_type_get(),
                              "region": [win.region.width, win.region.height],
                              "positions_under_brush_gb": DAB_VERTS * 12 / 1024**3}
    with win.override():
        result["vram_start_gb"] = _vram_gb()
        _reset_peak()
        obj, result["make_s"] = setup(faces, spatial, win)
        result["make_peak_gb"] = _memory_gb("VmHWM")
        result |= {"faces": len(obj.data.polygons), "verts": len(obj.data.vertices), "rss_made_gb": _memory_gb(),
                   "make_vram_gb": _vram_gb()}
        _ = bpy.ops.ed.undo_push(message="Object Mode")  # the undo stack sculpt strokes push onto
        save(result)

        _reset_peak(result, "enter_sculpt")
        start = time.perf_counter()
        _ = bpy.ops.object.mode_set(mode='SCULPT')
        result["enter_sculpt_mode_set_s"] = time.perf_counter() - start
        _ = win.draw()
        result["enter_sculpt_s"] = time.perf_counter() - start
        result["enter_sculpt_peak_gb"] = _memory_gb("VmHWM")
        result["enter_sculpt_vram_gb"] = _vram_gb()
        _ = bpy.ops.ed.undo_push(message="Sculpt Mode")  # undo then stops here, not at a global step
        save(result)

        result["brush_radius"] = brush(result["verts"])
        cx, cy = win.region.width / 2.0, win.region.height / 2.0
        _reset_peak(result, "dab")
        before = _memory_gb()
        latencies = []
        for i in range(DABS):
            start = time.perf_counter()
            dab(cx + 4.0 * (i - DABS / 2), cy + 2.0 * (i % 5))
            _ = win.draw()
            latencies.append(time.perf_counter() - start)
        result["dab_kept_per_dab_gb"] = (_memory_gb() - before) / DABS
        result["dab_median_s"] = statistics.median(latencies[1:])
        result["dab_p95_s"] = percentile(latencies[1:], 0.95)
        result["dab_first_s"] = latencies[0]
        result["dab_peak_gb"] = _memory_gb("VmHWM")
        result["dab_vram_gb"] = _vram_gb()
        save(result)

        _reset_peak(result, "orbit")
        frames = []
        for _ in range(ORBIT_FRAMES):
            orbit(win, 3.0)
            frames.append(win.draw())
        result["orbit_median_s"] = statistics.median(frames)
        result["orbit_p95_s"] = percentile(frames, 0.95)
        result["orbit_peak_gb"] = _memory_gb("VmHWM")
        result["orbit_vram_gb"] = _vram_gb()
        save(result)

        _reset_peak(result, "undo")
        start = time.perf_counter()
        _ = bpy.ops.ed.undo()
        _ = win.draw()
        result["undo_s"] = time.perf_counter() - start
        result["undo_peak_gb"] = _memory_gb("VmHWM")
        result["undo_vram_gb"] = _vram_gb()
        save(result)

        _reset_peak(result, "exit_sculpt")
        start = time.perf_counter()
        _ = bpy.ops.object.mode_set(mode='OBJECT')
        bpy.context.view_layer.update()  # the draw alone would show the object-mode batches made before sculpting
        _ = win.draw()
        result["exit_sculpt_s"] = time.perf_counter() - start
        result["exit_sculpt_peak_gb"] = _memory_gb("VmHWM")
        result["exit_sculpt_vram_gb"] = _vram_gb()
    result["peak_rss_gb"] = max(v for k, v in result.items() if k.endswith("_peak_gb"))
    return result


def loop(step: str, faces: int, spatial: bool) -> None:
    """Build the case, let any process trace this one, say so, then repeat ``step`` until killed."""
    import ctypes

    import bpy

    win = Window()
    with win.override():
        obj, _made = setup(faces, spatial, win)
        _ = bpy.ops.ed.undo_push(message="Object Mode")
        _ = bpy.ops.object.mode_set(mode='SCULPT')
        _ = win.draw()
        _ = bpy.ops.ed.undo_push(message="Sculpt Mode")
        _ = brush(len(obj.data.vertices))
        libc = ctypes.CDLL(None)
        _ = libc.prctl(0x59616D61, ctypes.c_ulong(-1), 0, 0, 0)  # PR_SET_PTRACER, any
        print(f"READY {os.getpid()}", flush=True)
        cx, cy = win.region.width / 2.0, win.region.height / 2.0
        i = 0
        while True:
            i += 1
            if step == "enter_sculpt":
                _ = bpy.ops.object.mode_set(mode='OBJECT')
                _ = bpy.ops.object.mode_set(mode='SCULPT')
                _ = win.draw()
            elif step == "dab":
                dab(cx + 4.0 * (i % 30 - 15), cy)
                _ = win.draw()
            elif step == "orbit":
                orbit(win, 3.0)
                _ = win.draw()
            elif step == "undo":
                dab(cx, cy)
                _ = bpy.ops.ed.undo()
                _ = win.draw()


def table(results: Sequence[dict[str, Any]]) -> str:
    """The window steps as a Markdown table (run from a shell, on ``bench_sculpt.py gui``'s results)."""
    rows: tuple[tuple[str, Callable[[dict[str, Any]], float], float, str], ...] = (
        ("make the sphere (and evaluate it)", lambda r: r["make_s"], math.inf, "s"),
        ("enter sculpt mode (to the first frame)", lambda r: r["enter_sculpt_s"], 20.0, "s"),
        ("dab latency, Draw covering 500k verts, median", lambda r: r["dab_median_s"] * 1e3, 33.0, "ms"),
        ("dab latency, 95th percentile", lambda r: r["dab_p95_s"] * 1e3, 50.0, "ms"),
        ("frame while orbiting, median", lambda r: r["orbit_median_s"] * 1e3, 50.0, "ms"),
        ("frame while orbiting, 95th percentile", lambda r: r["orbit_p95_s"] * 1e3, 50.0, "ms"),
        ("undo one stroke", lambda r: r["undo_s"], 1.0, "s"),
        ("undo memory kept per dab", lambda r: r["dab_kept_per_dab_gb"] * 1024, math.nan, "MB"),
        ("exit sculpt mode", lambda r: r["exit_sculpt_s"], 10.0, "s"),
        ("peak resident memory (largest step)", lambda r: r["peak_rss_gb"], 40.0, "GB"),
        ("GPU memory: Blender's after make (object mode)", lambda r: r["make_vram_gb"] - r["vram_start_gb"],
         math.inf, "GB"),
        ("GPU memory: Blender's most, any step", lambda r: max(v for k, v in r.items() if k.endswith("_vram_gb")
                                                              and k != "vram_start_gb") - r["vram_start_gb"],
         math.inf, "GB"),
    )
    sizes = [r for r in results if "skipped" not in r]
    lines = ["| Step | Target | " + " | ".join(f"{r['faces'] / 1e6:.0f}M faces" for r in sizes) + " |",
             "|---|---|" + "---|" * len(sizes)]
    for label, value, target, unit in rows:
        cells = []
        for r in sizes:
            try:
                found = value(r)
            except KeyError:
                cells.append("crashed before" if "crashed" in r else "—")
                continue
            limit = 3.0 * r["positions_under_brush_gb"] * 1024 if math.isnan(target) else target
            cells.append(f"{found:.2f} {unit}" + (" ✗" if found > limit else ""))
        shown = "≤ 3× the brush's positions" if math.isnan(target) else (
            "—" if math.isinf(target) else f"≤ {target:g} {unit}")
        lines.append(f"| {label} | {shown} | " + " | ".join(cells) + " |")
    lines += [f"\nSkipped: {r['faces_asked'] / 1e6:.0f}M faces: {r['skipped']}" for r in results if "skipped" in r]
    lines += [f"\nCrashed: {r['faces'] / 1e6:.0f}M faces: {r['crashed']}" for r in sizes if "crashed" in r]
    lines += ["\nGPU memory in use by other processes at the start: "
              + ", ".join(f"{r['vram_start_gb']:.1f} GB" for r in sizes if "vram_start_gb" in r)]
    return "\n".join(lines)


def main(argv: list[str]) -> None:
    import bpy

    parser = argparse.ArgumentParser(prog="bench_sculpt_gui.py (in Blender)")
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("run")
    _ = one.add_argument("--faces", type=int, required=True)
    _ = one.add_argument("--no-spatial", action="store_true")
    _ = one.add_argument("--out", type=Path)
    _ = one.add_argument("--json", type=Path, required=True)
    _ = one.add_argument("--only", default="", help="ignored: in a window every step needs the one before")
    again = commands.add_parser("loop")
    _ = again.add_argument("step")
    _ = again.add_argument("--faces", type=int, required=True)
    _ = again.add_argument("--no-spatial", action="store_true")
    args = parser.parse_args(argv)

    def start() -> None:
        try:
            if args.command == "loop":
                loop(str(args.step), int(args.faces), not args.no_spatial)
            else:
                def save(result: dict[str, Any]) -> None:
                    _ = Path(args.json).write_text(json.dumps(result, indent=2), encoding="utf-8")

                save(run(int(args.faces), not args.no_spatial, save))
        except Exception:  # noqa: BLE001 - any failure must still end the process, or the window stays open
            traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)  # quit without the window's own shutdown (and its file-recovery save)

    _ = bpy.app.timers.register(start, first_interval=1.0)


if __name__ == "__main__":
    main(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
