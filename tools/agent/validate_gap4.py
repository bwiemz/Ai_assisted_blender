# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Run the fourth gap list's tools over real generated assets and record what they report: a Meshy
character and a Tripo prop through ``agent.ingest.ingest``, from the raw GLB to a rigged (or, for
the prop, unrigged) textured game mesh.

Usage::

    blender -b --factory-startup --python tools/agent/validate_gap4.py -- \\
        <assets_dir> <out_dir> [--target-faces 12000] [--texture-size 2048] [--height H] [--blend]

``assets_dir`` holds ``Lyra_raw.glb`` (a Meshy character) and ``KarstCliff_Left_raw.glb`` (a
Tripo cliff) from the ResonantHorizon project. They are read, never written: give scratch
copies. Everything goes to ``out_dir``:

- ``results.json``: each step's status, seconds and numbers, or its error, as
  ``validate_gap3.py`` writes it;
- per asset (``lyra/``, ``karst/``): the pipeline's snapshot, its baked and de-lit base colour,
  and its check sheet;
- with ``--blend``, the scene as ``gap4.blend``.

A failed step is recorded and the next one runs; the exit code is 0 when no step failed. When a
pipeline step fails (the pipeline rolls it back and skips the rest), the pipeline's check is run
alone on what it made before, so the asset's health is recorded anyway. Each asset starts from
an empty file, so one's memory is back before the next.

The worktree's ``scripts/modules`` is put first on ``sys.path``, so the package validated is
the one beside this script, not the installed copy.
"""

import argparse
import contextlib
import json
import sys
import time
import traceback
from collections.abc import Generator, Mapping, Sequence
from pathlib import Path
from typing import Any


def _use_worktree_modules() -> None:
    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root / "scripts" / "modules"))
    for name in [m for m in sys.modules if m == "agent" or m.startswith("agent.")]:
        del sys.modules[name]


_use_worktree_modules()

# The imports below must follow the path change above, which picks the package to validate.
import agent
import bpy
import numpy as np
from agent import ingest, skin

#: Bones of the UE5 mannequin a character's rig must have.
MANNEQUIN = ("root", "pelvis", "spine_01", "spine_05", "neck_01", "head", "clavicle_l", "upperarm_r", "lowerarm_l",
             "hand_r", "thigh_l", "calf_r", "foot_l", "ball_r")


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
    health = (steps["check"].get("result") or {}).get("health", {}).get(obj.name)
    if health is not None:
        out["non_manifold_edges"] = health["non_manifold_edges"]
        out["uv_overlapping_faces"] = health["uv"]["overlapping_faces"]
        out["uv_flipped_faces"] = health["uv"]["flipped_faces"]
    return out


def _ingest(rec: Recorder, name: str, source: Path, out: Path, kind: str, *, target_faces: int, texture_size: int,
            height: float | None) -> None:
    """``ingest`` ``source`` as ``kind``: each pipeline step's seconds, and the result's numbers."""
    if not source.is_file():
        rec.skip(f"{name}_ingest", f"no {source.name} in the assets folder")
        return
    with rec.step(f"{name}_ingest") as entry:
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
            bones = {bone.name for bone in rig.data.bones}
            entry["rig"] = {"bones": len(bones), "mannequin_missing": sorted(set(MANNEQUIN) - bones)}
            entry["unnormalized_verts"] = {part.name: skin.check_weights(part, rig)["unnormalized_verts"]
                                           for part in result["parts"]}
        if result["snapshot"] is not None:
            entry["snapshot"] = Path(result["snapshot"]["filepath"]).name
        if result["failed_step"] is not None:
            raise RuntimeError(f"{result['failed_step']!r} failed: {steps[result['failed_step']]['error']}")


def _arguments(argv: Sequence[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="validate_gap4.py", description=__doc__.split("\n\n")[0] if __doc__ else None)
    parser.add_argument("assets", type=Path, help="the directory holding Lyra_raw.glb and KarstCliff_Left_raw.glb")
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--target-faces", type=int, default=12000, help="the character's retopology faces")
    parser.add_argument("--texture-size", type=int, default=2048)
    parser.add_argument("--height", type=float, default=None, help="the character's height, metres (default: kept)")
    parser.add_argument("--blend", action="store_true", help="also save the last asset's scene as gap4.blend")
    return parser.parse_args(list(argv))


def main(argv: Sequence[str]) -> int:
    args = _arguments(argv)
    assets: Path = args.assets.resolve()
    out: Path = args.out_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    rec = Recorder(out)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    _ingest(rec, "lyra", assets / "Lyra_raw.glb", out, "CHARACTER", target_faces=args.target_faces,
            texture_size=args.texture_size, height=args.height)
    bpy.ops.wm.read_factory_settings(use_empty=True)  # the character's memory back before the prop
    _ingest(rec, "karst", assets / "KarstCliff_Left_raw.glb", out, "PROP", target_faces=args.target_faces,
            texture_size=args.texture_size, height=None)
    if args.blend:
        with rec.step("save_blend") as entry:
            result = bpy.ops.wm.save_as_mainfile(filepath=str(out / "gap4.blend"))
            if "FINISHED" not in result or not (out / "gap4.blend").exists():
                raise RuntimeError(f"saving gap4.blend returned {sorted(result)}")
            entry["file"] = "gap4.blend"
    header = {"assets": sorted(p.name for p in assets.glob("*.glb")), "blender": bpy.app.version_string,
              "agent_core": agent.core_version, "target_faces": args.target_faces, "texture_size": args.texture_size}
    print(f"[validate] wrote {rec.write(header)}", flush=True)
    return 1 if any(s["status"] == "failed" for s in rec.steps.values()) else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []))
