# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
The fifth gap list's checks in Unreal Engine 5.9, headless, through ``tools/agent/unreal/ue.py``.
Run with any Python 3.11+ that has numpy, alone (no Blender test suite, validation or
other Unreal at the same time: Unreal takes 10-20 GB)::

    python3 tools/agent/validate_gap5_ue.py --only toon [--out DIR] [--project DIR] [--no-render]

The engine's own Zen server must already be running (``ue.run_script`` refuses otherwise; the
engine never starts one itself, so as not to replace the machine's shared one).

``toon`` (Task 88):

1. ``export``: the installed BlenderAgent build, with this checkout's ``agent`` package, makes a
   toon ``anime_head`` (base colour, ILM and baked face SDF) and exports it for UE5 with
   ``toon=True``; ``verify`` must pass.
2. ``master``: ``make_project`` (``--project``, default ``~/BlenderAgent/ue/AgentCheck``) and
   ``build_toon_master.py``: the run exits 0, both masters compile with no errors, and
   M_AgentToon declares every contract parameter by name. The Substrate Toon BSDF's pins are
   recorded.
3. ``import``: ``check_toon_import.py`` runs the export's own ``import_<name>.py``: ``MI_<name>``
   is parented to M_AgentToon and holds every contract parameter at its value, the mesh uses it
   with ``MI_<name>_Outline`` as its overlay, and the face mask's UV channel survived the import.
4. ``render`` (unless ``--no-render``): the head lit from its left (``LIGHT``), screenshotted
   from the front, against ``agent.toon.shade``'s TOON view of it under the same light (step 1
   renders it): in both, the half of the head on the character's left (the image's right) is
   brighter, by ratios within ``RATIO_TOLERANCE`` of each other. An editor that cannot take a
   screenshot offscreen is recorded as "no offscreen device", not a failure.

Results go to ``<out>/results_ue.json`` (default out: ``~/BlenderAgent/bench-out/gap5_ue``).
Exit code 0 when every step passed.
"""

import argparse
import json
import os
import subprocess
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import numpy as np
import numpy.typing as npt

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS / "unreal"))

import ue

ROOT = TOOLS.parent.parent
MODULES = ROOT / "scripts" / "modules"
BLENDER = Path(os.environ.get("BLENDER_AGENT_BIN", "~/BlenderAgent/install/blender-5.3-agent/blender")).expanduser()
DEFAULT_PROJECT = Path("~/BlenderAgent/ue/AgentCheck").expanduser()
DEFAULT_OUT = Path("~/BlenderAgent/bench-out/gap5_ue").expanduser()
#: The exported asset's name (``MI_<NAME>``, ``import_<NAME>.py``).
NAME = "AgentHead"
#: The render's light, toward it in Unreal's axes: from the head's left, a little in front and above
#: (Blender's is the same with y negated).
LIGHT = (1.0, 0.3, 0.4)
#: How far Unreal's brightness ratio of the head's lit half to its other half may be from
#: ``agent.toon.shade``'s (perspective against orthographic views: 1.13 against 1.17 when built).
RATIO_TOLERANCE = 0.1
#: Tolerance of parameter values read back from Unreal (stored as floats; colours as given).
TOLERANCE = 1e-4

#: Blender side of the ``toon`` export (run with ``--python``; its folder is the argument after --).
_EXPORT = '''
import sys
sys.path.insert(0, @MODULES@)
for _name in [m for m in sys.modules if m == "agent" or m.startswith("agent.")]:
    del sys.modules[_name]
import json
from pathlib import Path
import bpy
import numpy as np
import agent
from agent import export

out = Path(sys.argv[sys.argv.index("--") + 1])
maps = out / "maps"
maps.mkdir(parents=True, exist_ok=True)


def image(path, colour, data):
    picture = bpy.data.images.new(path.stem, 8, 8, alpha=True)
    if data:
        picture.colorspace_settings.name = "Non-Color"
    picture.pixels.foreach_set(np.tile(np.array(colour, dtype=np.float32), 64))
    picture.filepath_raw = str(path)
    picture.file_format = "PNG"
    picture.save()
    return picture


bpy.ops.wm.read_factory_settings(use_empty=True)
head = agent.retopo.anime_head(subdivisions=1)
skin = image(maps / "skin.png", (0.9, 0.75, 0.7, 1.0), False)
ilm = image(maps / "ilm.png", (0.0, 0.5, 0.0, 0.0), True)
sdf = agent.face_sdf.bake(head, size=256, face_group="face", filepath=str(maps / "sdf.png"))
agent.toon.setup(head, base_color=skin.name, ilm=ilm.name, sdf=sdf.name, face_group="face",
                 ramp_tints=((1.0, 0.9, 0.9, 1.0), (0.8, 0.8, 1.0, 1.0)))
manifest = export.export_asset([head], target="UE5", out_dir=str(out / "ue"), name=@NAME@,
                               textures={"base_color": str(maps / "skin.png"), "face_sdf": str(maps / "sdf.png")},
                               toon=True, lods=False)
folder = Path(manifest["manifest_path"]).parent
check = export.verify(manifest["manifest_path"])
pixels = agent.snapshot.view_pixels([head], "front", "TOON", size=512, light=@LIGHT@)
shot = bpy.data.images.new("blender_lit_left", 512, 512, alpha=True)
shot.pixels.foreach_set((pixels.astype(np.float32) / 255.0).ravel())
shot.filepath_raw = str(out / "blender_lit_left.png")
shot.file_format = "PNG"
shot.save()
print("AGENT_EXPORT " + json.dumps({"manifest": manifest["manifest_path"], "script": str(folder / manifest["script"]),
                                    "toon": str(folder / manifest["toon"]), "verify_ok": check["ok"],
                                    "verify_failed": check["failed"], "verify_toon": check["toon"],
                                    "blender_shot": shot.filepath_raw}))
'''


class Step:
    """One step's record: ok, its problems, what it found and how long it took."""

    name: str
    problems: list[str]
    found: dict[str, Any]
    start: float
    stop: float | None
    skipped: str

    def __init__(self, name: str) -> None:
        self.name = name
        self.problems = []
        self.found = {}
        self.start = time.monotonic()
        self.stop = None
        self.skipped = ""

    def end(self) -> None:
        if self.stop is None:
            self.stop = time.monotonic()

    def need(self, condition: bool, problem: str) -> bool:
        if not condition:
            self.problems.append(problem)
        return condition

    def record(self) -> dict[str, Any]:
        return {"ok": not self.problems, "problems": self.problems, "skipped": self.skipped,
                "seconds": round((self.stop or time.monotonic()) - self.start, 1), **self.found}


def export_head(out: Path, step: Step) -> dict[str, Any] | None:
    """The Blender export (step 1): what it printed, or None when it failed."""
    script = out / "export_head.py"
    light = (LIGHT[0], -LIGHT[1], LIGHT[2])  # Blender's axes
    _ = script.write_text(_EXPORT.replace("@MODULES@", repr(str(MODULES))).replace("@NAME@", repr(NAME))
                          .replace("@LIGHT@", repr(light)), encoding="utf-8")
    line = [str(BLENDER), "--background", "--factory-startup", "--python-exit-code", "1", "--python", str(script),
            "--", str(out)]
    done = subprocess.run(line, capture_output=True, text=True, timeout=900, check=False)
    log = out / "export_head.log"
    _ = log.write_text(done.stdout + done.stderr, encoding="utf-8")
    printed = [json.loads(text[len("AGENT_EXPORT "):]) for text in done.stdout.splitlines()
               if text.startswith("AGENT_EXPORT ")]
    if not step.need(done.returncode == 0 and len(printed) == 1, f"the Blender export failed (see {log})"):
        return None
    found = cast(dict[str, Any], printed[0])
    _ = step.need(bool(found["verify_ok"]), f"verify failed: {found['verify_failed']}")
    _ = step.need(found["verify_toon"] == {"present": True, "missing_textures": []},
                  f"verify's toon: {found['verify_toon']}")
    step.found.update(found)
    return found


def run_in_ue(step: Step, project: Path, script: str, args: Mapping[str, str] | None = None) -> list[dict[str, Any]]:
    """Run ``tools/agent/unreal/<script>`` in Unreal with a renderer: its reports."""
    run = ue.run_script(project, TOOLS / "unreal" / script, args=args, render=True)
    step.found.update({"log": str(run.log), "returncode": run.returncode, "ue_seconds": round(run.seconds, 1),
                       "python_errors": [e for e in run.errors if "LogPython" in e][:20],
                       "other_errors": [e for e in run.errors if "LogPython" not in e][:20]})
    _ = step.need(run.returncode == 0, f"Unreal exited with {run.returncode} (log {run.log})")
    _ = step.need(not step.found["python_errors"], f"Python errors in {run.log}")
    return cast(list[dict[str, Any]], ue.results(run.log.read_text(encoding="utf-8", errors="replace").splitlines()))


def _missing(names: Mapping[str, Sequence[str]], contract: Mapping[str, Any]) -> list[str]:
    """Contract parameters ``names`` (by kind, as the material library lists them) lacks."""
    kinds = {"scalars": "scalar", "vectors": "vector", "textures": "texture", "flags": "static_switch"}
    return sorted(key for group, kind in kinds.items() for key in contract[group] if key not in names.get(kind, ()))


def check_master(step: Step, reports: list[dict[str, Any]], contract: Mapping[str, Any]) -> None:
    by_step: dict[str, list[dict[str, Any]]] = {}
    for item in reports:
        by_step.setdefault(str(item.get("step")), []).append(item)
    done = by_step.get("done", [{}])[-1]
    _ = step.need(bool(done.get("ok")), f"build_toon_master did not finish: {done.get('error', 'no report')}")
    pins = by_step.get("pins", [{}])[-1]
    step.found["toon_bsdf_pins"] = pins.get("inputs")
    materials = {str(m["name"]): m for m in by_step.get("material", [])}
    for name in ("M_AgentToon", "M_AgentOutline"):
        material = materials.get(name)
        if not step.need(material is not None, f"{name} was not built"):
            continue
        assert material is not None
        _ = step.need(not material["errors"], f"{name} does not compile: {material['errors']}")
        step.found[name] = {"errors": material["errors"], "parameters": material["parameters"],
                            "pixel_instructions": material["pixel_instructions"]}
    if "M_AgentToon" in materials:
        missing = _missing(materials["M_AgentToon"]["parameters"], contract)
        _ = step.need(not missing, f"M_AgentToon lacks contract parameters {missing}")
    if "M_AgentOutline" in materials:
        names = materials["M_AgentOutline"]["parameters"]
        _ = step.need("OutlineWidth" in names["scalar"] and "OutlineColor" in names["vector"],
                      f"M_AgentOutline lacks OutlineWidth or OutlineColor: {names}")


def _close(a: Sequence[float], b: Sequence[float]) -> bool:
    return len(a) == len(b) and all(abs(float(x) - float(y)) <= TOLERANCE for x, y in zip(a, b, strict=True))


def check_import(step: Step, reports: list[dict[str, Any]], contract: Mapping[str, Any],
                 manifest: Mapping[str, Any]) -> None:
    found = [r for r in reports if r.get("step") == "import"]
    if not step.need(bool(found) and "error" not in found[-1],
                     f"the import failed: {found[-1].get('error') if found else 'no report'}"):
        return
    result = found[-1]
    step.found.update({k: result[k] for k in ("instance", "parent", "mesh", "values")})
    _ = step.need(str(result["parent"]).endswith(".M_AgentToon"), f"MI_{NAME}'s parent is {result['parent']}")
    missing = _missing(result["names"], contract)
    _ = step.need(not missing, f"MI_{NAME} lacks contract parameters {missing}")
    values = result["values"]
    wrong = [k for k, v in contract["scalars"].items() if not _close([values["scalars"][k]], [v])]
    wrong += [k for k, v in contract["vectors"].items() if not _close(values["vectors"][k], v)]
    wrong += [k for k, v in contract["flags"].items() if bool(values["flags"][k]) != bool(v)]
    for key, entry in contract["textures"].items():
        stem = Path(str(entry["file"])).stem
        held = values["textures"][key]
        if held is None or not str(held).endswith(f"/{stem}.{stem}"):
            wrong.append(key)
    _ = step.need(not wrong, f"MI_{NAME} holds other values for {sorted(wrong)}: {values}")
    mesh = result["mesh"]
    _ = step.need(bool(mesh["materials"]) and str(mesh["materials"][0]).endswith(f".MI_{NAME}"),
                  f"the mesh's materials are {mesh['materials']}")
    _ = step.need(bool(mesh["overlays"]) and all(str(o).endswith(f".MI_{NAME}_Outline") for o in mesh["overlays"]),
                  f"the mesh's overlay materials are {mesh['overlays']}")
    channel = int(contract["scalars"]["FaceMaskUV"])
    if manifest.get("kind") == "static" and channel >= 0:
        uv = mesh["uv"]
        _ = step.need(uv["channels"] > channel and uv["lightmap"] != channel,
                      f"the face mask's UV channel {channel} did not survive: {uv}")


#: Blender side of reading screenshots: each PNG's luminance (Rec. 709 weights of its stored
#: values, rows top to bottom) saved beside it as ``<name>.npy``.
_LUMINANCE = '''
import sys
import bpy
import numpy as np

for name in sys.argv[sys.argv.index("--") + 1:]:
    picture = bpy.data.images.load(name)
    width, height = picture.size
    pixels = np.empty(width * height * 4, dtype=np.float32)
    picture.pixels.foreach_get(pixels)
    rgb = pixels.reshape(height, width, 4)[::-1, :, :3]
    np.save(name[:-len(".png")] + ".npy", rgb @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32))
'''


def luminance(files: Sequence[Path]) -> list[npt.NDArray[np.float64]]:
    """Each screenshot's luminance in 0-1, rows top to bottom (read by Blender)."""
    script = files[0].parent / "luminance.py"
    _ = script.write_text(_LUMINANCE, encoding="utf-8")
    line = [str(BLENDER), "--background", "--factory-startup", "--python-exit-code", "1", "--python", str(script),
            "--", *(str(f) for f in files)]
    done = subprocess.run(line, capture_output=True, text=True, timeout=300, check=False)
    if done.returncode != 0:
        raise RuntimeError(f"Blender could not read the screenshots: {done.stdout[-2000:]}{done.stderr[-2000:]}")
    return [np.load(f.with_suffix(".npy")).astype(np.float64) for f in files]


def lit_ratio(image: npt.NDArray[np.float64]) -> tuple[float, float]:
    """Mean luminance of the head's half on the character's left (the image's right) and of its
    other half; the head is what differs from the corners' colour."""
    corners = np.array([image[0, 0], image[0, -1], image[-1, 0], image[-1, -1]])
    head = np.abs(image - np.median(corners)) > 0.03
    if int(head.sum()) < 1000:
        raise ValueError("the head is not in the picture")
    columns = np.nonzero(head.any(axis=0))[0]
    middle = int((columns[0] + columns[-1]) // 2)
    return float(image[:, middle:][head[:, middle:]].mean()), float(image[:, :middle][head[:, :middle]].mean())


def check_render(step: Step, reports: list[dict[str, Any]], blender_shot: Path) -> None:
    found = [r for r in reports if r.get("step") == "render"]
    if not found:
        step.skipped = "no render report"
        return
    result = found[-1]
    files = [Path(str(f)) for f in result.get("files", [])]
    if not result.get("ok"):
        if "no offscreen device" in str(result.get("error", "")):
            step.skipped = str(result["error"])
            return
        _ = step.need(False, f"the render failed: {result.get('error')}")
        return
    a, b, reference = luminance([*files, blender_shot])
    step.found.update({"files": [str(f) for f in files], "blender_shot": str(blender_shot),
                       "settled": bool(float(np.abs(a - b).mean()) < 2.0 / 255.0)})
    try:
        left, right = lit_ratio(b)
        blender_left, blender_right = lit_ratio(reference)
    except ValueError as ex:
        _ = step.need(False, str(ex))
        return
    ratio, expected = left / right, blender_left / blender_right
    step.found.update({"character_left": round(left, 4), "character_right": round(right, 4), "ratio": round(ratio, 3),
                       "blender_ratio": round(expected, 3)})
    _ = step.need(ratio > 1.0 and abs(ratio - expected) <= RATIO_TOLERANCE,
                  f"lit from the left, the head's halves are {left:.3f} (its left) and {right:.3f}: ratio {ratio:.3f}, "
                  f"toon.shade's {expected:.3f}")


def toon(out: Path, project: Path, render: bool) -> list[Step]:
    steps: list[Step] = []
    folder = out / "toon"
    folder.mkdir(parents=True, exist_ok=True)

    def begin(name: str) -> Step:
        if steps:
            steps[-1].end()
        steps.append(Step(name))
        return steps[-1]

    try:
        return _toon(folder, project, render, begin, steps)
    finally:
        if steps:
            steps[-1].end()


def _toon(folder: Path, project: Path, render: bool, begin: Callable[[str], Step], steps: list[Step]) -> list[Step]:
    exported = export_head(folder, begin("export"))
    if exported is None:
        return steps
    contract = cast(dict[str, Any], json.loads(Path(exported["toon"]).read_text(encoding="utf-8")))
    manifest = cast(dict[str, Any], json.loads(Path(exported["manifest"]).read_text(encoding="utf-8")))
    project_file = ue.make_project(project)
    step = begin("master")
    check_master(step, run_in_ue(step, project_file, "build_toon_master.py"), contract)
    if step.problems:
        return steps
    step = begin("import")
    args = {"script": str(exported["script"]), "light": ",".join(str(v) for v in LIGHT)}
    if render:
        args["shots"] = str(folder / "shots")
    reports = run_in_ue(step, project_file, "check_toon_import.py", args)
    check_import(step, reports, contract, manifest)
    if render:
        check_render(begin("render"), reports, Path(exported["blender_shot"]))
    return steps


CHECKS: dict[str, Callable[[Path, Path, bool], list[Step]]] = {"toon": toon}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0] if __doc__ else None)
    _ = parser.add_argument("--only", choices=sorted(CHECKS), action="append", help="checks to run (default all)")
    _ = parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    _ = parser.add_argument("--project", type=Path, default=DEFAULT_PROJECT)
    _ = parser.add_argument("--no-render", action="store_true", help="skip the screenshot checks")
    options = parser.parse_args(argv)
    out = cast(Path, options.out).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    if not ue.zen_listening():
        print(f"the engine's own Zen server is not running on port {ue.ZEN_PORT}: start it first", file=sys.stderr)
        return 2
    results: dict[str, Any] = {}
    for name in cast(list[str] | None, options.only) or sorted(CHECKS):
        results[name] = {step.name: step.record() for step in CHECKS[name](out, cast(Path, options.project),
                                                                           not options.no_render)}
    ok = all(step["ok"] for check in results.values() for step in check.values())
    _ = (out / "results_ue.json").write_text(json.dumps({"ok": ok, "checks": results}, indent=1) + "\n",
                                             encoding="utf-8")
    for name, check in results.items():
        for step_name, step in check.items():
            state = "skip" if step["skipped"] else ("ok" if step["ok"] else "FAIL")
            print(f"{name}.{step_name}: {state} ({step['seconds']} s) {'; '.join(step['problems'])}{step['skipped']}")
    print(f"results: {out / 'results_ue.json'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
