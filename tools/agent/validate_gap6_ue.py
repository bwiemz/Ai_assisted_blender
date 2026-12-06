# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
The sixth gap list's checks in Unreal Engine 5.9, headless, through ``tools/agent/unreal``. Run
with any Python 3.11+ that has numpy, alone (no Blender test suite, validation, critic or other
Unreal at the same time: Unreal takes 10-20 GB)::

    python3 tools/agent/validate_gap6_ue.py [--only gym] [--out DIR] [--project DIR]

The engine's own Zen server must already be running (``ue.run_script`` refuses otherwise; the
engine never starts one itself, so as not to replace the machine's shared one).

``gym`` (Task 131): the installed BlenderAgent build, with this checkout's ``agent`` package,
makes gap list 5's toon character (``validate_gap5_ue.py``'s round-trip hero: the primitive
humanoid on the UE mannequin rig, toon-shaded, with LODs, springs, a ragdoll and a slash), exports
it for UE5 (``verify`` must pass) and runs ``gym.run`` on it inside Blender: ``TURNTABLE_8`` under
``toon_default``. Every view's silhouette IoU must be at least ``gym.PASS_IOU`` and its light, mid
and dark shares within ``gym.PASS_SHARE_DELTA`` of Blender's; each view's numbers, the sheet and
``gym.json`` are recorded (``<out>/gym/character/gym``).

``gym`` also runs the animated contact strip (Task 132) on gap list 5's Lyra export
(``STRIP_SOURCE``, copied to ``<out>/gym/strip/export`` first): the installed build opens its
``lyra.blend``, writes the copy's import script afresh from its manifest, toon contract and events
(the script gap list 5 wrote imports her animations at 1/100 of her skeleton's size; the files
are unchanged) and runs ``gym.strip`` on ``Lyra_Slash`` from ``three_quarter`` at 8 times. Every
time's IoU must be at least ``gym.STRIP_IOU``; each time's numbers and the sheet are recorded.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, cast

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
sys.path.insert(0, str(TOOLS / "unreal"))

# validate_gap5_ue is beside this file, whose folder is first on sys.path (above) as it runs as a
# script: gap list 5's runner, Step and round-trip hero.
import gym  # tools/agent/unreal
import ue  # tools/agent/unreal
import validate_gap5_ue as gap5  # pyright: ignore[reportImplicitRelativeImport]

DEFAULT_OUT = Path("~/BlenderAgent/bench-out/gap6_ue").expanduser()
#: Seconds the gym case may take: the hero's export, the plugin build and an editor run with 16
#: shots (and the shaders the import compiles).
GYM_TIMEOUT = 3600
#: Gap list 5's Lyra export (its close-out): lyra.blend, the manifest and Lyra_Slash (27 frames at 24 fps).
STRIP_SOURCE = Path("~/BlenderAgent/bench-out/gap5_close/ue").expanduser()
STRIP_ACTION = "Lyra_Slash"
STRIP_FRAMES = 8

#: Blender side of ``gym``: gap list 5's round-trip cases (its hero), then the gym on the hero.
#: Its folder is the argument after --, then the case (``character``, read by the cases' header).
_GYM_MAIN = """

manifest = make_hero()
report = export.verify(manifest["manifest_path"])
import gym
result = gym.run(manifest["manifest_path"], views="TURNTABLE_8", lighting="toon_default", project=Path(@PROJECT@),
                 out=str(out / "gym"))
print("AGENT_GYM " + json.dumps({"manifest": manifest["manifest_path"], "verify_ok": report["ok"],
                                 "verify_failed": report["failed"], "gym": result}))
"""


#: Blender side of the strip, in the export's own file: its manifest, out folder and project
#: are the arguments after --. The import script is written afresh, as this checkout's export
#: writes it (``agent.export.engines.export_asset``).
_STRIP_MAIN = """
import json
import sys
from pathlib import Path
sys.path[:0] = [@MODULES@, @UNREAL@]
for _name in [m for m in sys.modules if m == "agent" or m.startswith("agent.")]:
    del sys.modules[_name]
import gym
from agent.export._unreal import unreal_script
manifest, out, project = sys.argv[sys.argv.index("--") + 1:][:3]
folder = Path(manifest).parent
data = json.loads(Path(manifest).read_text(encoding="utf-8"))
toon = json.loads((folder / data["toon"]).read_text(encoding="utf-8")) if data.get("toon") else None
events = {a["events"]: json.loads((folder / a["events"]).read_text(encoding="utf-8"))
          for a in data["animations"] if a.get("events")}
(folder / data["script"]).write_text(unreal_script(data, str(folder), toon=toon, events=events), encoding="utf-8")
result = gym.strip(manifest, @ACTION@, frames=@FRAMES@, view="three_quarter", project=project, out=out)
print("AGENT_STRIP " + json.dumps(result))
"""


def _script(project: Path) -> str:
    cases = gap5._ROUNDTRIP_CASES  # pyright: ignore[reportPrivateUsage]  (gap list 5's hero, built the same way)
    return ((cases + _GYM_MAIN).replace("@MODULES@", repr(str(gap5.MODULES)))
            .replace("@TESTS@", repr(str(gap5.ROOT / "tests" / "python" / "agent")))
            .replace("@UNREAL@", repr(str(TOOLS / "unreal"))).replace("@PROJECT@", repr(str(project))))


def judge_gym(step: gap5.Step, found: Mapping[str, Any]) -> None:
    """The gym's verdict: ``verify`` passed (apart from its Unreal checks) and every view passed,
    with each view's numbers recorded."""
    failed = [f for f in cast(list[dict[str, Any]], found["verify_failed"]) if not str(f.get("check", "")).startswith("unreal ")]
    _ = step.need(not failed, f"verify failed: {failed}")
    result = cast(dict[str, Any], found["gym"])
    views = cast(list[dict[str, Any]], result["compare"])
    step.found["views"] = {entry["view"]: {"iou": entry["iou"], "share_delta": entry["share_delta"],
                                           "shares_blender": [round(v, 4) for v in entry["shares_blender"]],
                                           "shares_ue": [round(v, 4) for v in entry["shares_ue"]]} for entry in views}
    step.found["sheet"], step.found["gym_json"] = result["sheet"], result["path"]
    _ = step.need(len(views) == 8, f"{len(views)} views compared, not TURNTABLE_8's 8")
    for entry in views:
        _ = step.need(bool(entry["passed"]), f"{entry['view']}: IoU {entry['iou']} (at least {gym.PASS_IOU}), "
                                             f"share delta {entry['share_delta']} (at most {gym.PASS_SHARE_DELTA})")


def judge_strip(step: gap5.Step, result: Mapping[str, Any]) -> None:
    """The strip's verdict: ``STRIP_FRAMES`` times, each with an IoU of at least ``gym.STRIP_IOU``
    and Unreal's pose moving where Blender's does, with each time's numbers recorded."""
    frames = cast(list[dict[str, Any]], result["frames"])
    step.found["frames"] = [{"time": round(entry["time"], 4), "frame": entry["frame"], "iou": entry["iou"],
                             "share_delta": entry["share_delta"], "unreal_still": entry["unreal_still"]}
                            for entry in frames]
    step.found["sheet"], step.found["strip_json"] = result["sheet"], result["path"]
    _ = step.need(len(frames) == STRIP_FRAMES, f"{len(frames)} times shot, not {STRIP_FRAMES}")
    for entry in frames:
        still = "; Unreal's pose did not move from the previous time" if entry["unreal_still"] else ""
        _ = step.need(bool(entry["passed"]), f"{entry['time']:.3f} s: IoU {entry['iou']} (at least {gym.STRIP_IOU}){still}")


def strip_check(out: Path, project: Path) -> gap5.Step:
    """``gym.strip`` on a copy of gap list 5's Lyra export, in the installed build (module notes)."""
    step = gap5.Step("strip")
    folder = out / "gym" / "strip"
    export = folder / "export"
    if not step.need((STRIP_SOURCE / "manifest.json").is_file(), f"no Lyra export in {STRIP_SOURCE}"):
        step.end()
        return step
    _ = shutil.copytree(STRIP_SOURCE, export, dirs_exist_ok=True)
    script = folder / "strip_case.py"
    text = (_STRIP_MAIN.replace("@MODULES@", repr(str(gap5.MODULES))).replace("@UNREAL@", repr(str(TOOLS / "unreal")))
            .replace("@ACTION@", repr(STRIP_ACTION)).replace("@FRAMES@", str(STRIP_FRAMES)))
    _ = script.write_text(text, encoding="utf-8")
    line = [str(gap5.BLENDER), "--background", "--factory-startup", str(export / "lyra.blend"), "--python-exit-code",
            "1", "--python", str(script), "--", str(export / "manifest.json"), str(folder / "out"), str(project)]
    done = subprocess.run(line, capture_output=True, text=True, timeout=GYM_TIMEOUT, check=False)
    log = folder / "strip_case.log"
    _ = log.write_text(done.stdout + done.stderr, encoding="utf-8")
    printed = [json.loads(text[len("AGENT_STRIP "):]) for text in done.stdout.splitlines()
               if text.startswith("AGENT_STRIP ")]
    if step.need(done.returncode == 0 and len(printed) == 1, f"the strip case failed (see {log})"):
        judge_strip(step, cast(dict[str, Any], printed[0]))
    step.end()
    return step


def gym_check(out: Path, project: Path) -> list[gap5.Step]:
    """The hero through ``gym.run``, then the Lyra strip, in the installed build (module notes)."""
    step = gap5.Step("character")
    folder = out / "gym" / "character"
    folder.mkdir(parents=True, exist_ok=True)
    script = folder / "gym_case.py"
    _ = script.write_text(_script(project), encoding="utf-8")
    line = [str(gap5.BLENDER), "--background", "--factory-startup", "--python-exit-code", "1", "--python", str(script),
            "--", str(folder), "character"]
    env = {**os.environ, "BLENDER_AGENT_UE_PROJECT": str(project)}
    done = subprocess.run(line, capture_output=True, text=True, timeout=GYM_TIMEOUT, check=False, env=env)
    log = folder / "gym_case.log"
    _ = log.write_text(done.stdout + done.stderr, encoding="utf-8")
    printed = [json.loads(text[len("AGENT_GYM "):]) for text in done.stdout.splitlines() if text.startswith("AGENT_GYM ")]
    if step.need(done.returncode == 0 and len(printed) == 1, f"the gym case failed (see {log})"):
        found = cast(dict[str, Any], printed[0])
        step.found["manifest"] = found["manifest"]
        judge_gym(step, found)
    step.end()
    return [step, strip_check(out, project)]


CHECKS: dict[str, Callable[[Path, Path], list[gap5.Step]]] = {"gym": gym_check}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0] if __doc__ else None)
    _ = parser.add_argument("--only", choices=sorted(CHECKS), action="append", help="checks to run (default all)")
    _ = parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    _ = parser.add_argument("--project", type=Path, default=gap5.DEFAULT_PROJECT)
    options = parser.parse_args(argv)
    out = cast(Path, options.out).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    if not ue.zen_listening():
        print(f"the engine's own Zen server is not running on port {ue.ZEN_PORT}: start it first", file=sys.stderr)
        return 2
    results: dict[str, Any] = {}
    for name in cast(list[str] | None, options.only) or sorted(CHECKS):
        results[name] = {step.name: step.record() for step in CHECKS[name](out, cast(Path, options.project))}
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
