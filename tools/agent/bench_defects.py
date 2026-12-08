# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
The defect benchmark: how often each gate catches deliberately broken copies of good assets
(the catch rate), and how often it flags the good assets themselves (the false-reject rate). A
gate's catch rate counts only the copies of assets it passes as they are: catching a copy of an
asset it already flags proves nothing (those copies are reported as left out).

    blender --background --factory-startup --python tools/agent/bench_defects.py -- \\
        <assets.json> <out> [--answers G3.json] [--strengths 0.5,1.0] [--seeds 2] [--calibrate] \\
        [--critic-port N]

``assets.json`` is ``{"assets": [{"blend", "tier", "kind", "objects"?, "inject"?: {"object",
"part"?}, "text"?}]}``: each a good asset in its own ``.blend`` (a scratch copy), the objects
making it (default: every mesh), where to break it (default: its mesh with the most faces, whole),
and its description for the image-text models. Each good asset is measured as it is, then as one
copy per defect (``agent.defects.DEFECTS``) x strength x seed, each made from the good one.

The gates:

- **G1**, ``gate.check`` against the good asset's own silhouettes (``gate.concept_masks``):
  flagged when it fails. Nothing is recorded in the label store.
- **G2c**, the encoder scores (``dino``, and with ``text`` ``siglip``, ``aesthetic`` and
  ``reward3d``) and **G4**, ``taste``: scored by the critic worker when it is up (it is not
  started here; a PER_ASSET worker, which exits after each score, is started again before each
  copy with the installed critic's ``launch.py``), each model's threshold picked by ``defects.pick_threshold`` (the most broken
  copies caught with at most 5 % of good assets flagged). G2c flags an asset when any of its
  models does. ``--calibrate`` writes those thresholds as ``calibration`` rows, which end the
  models' advisory status (Reward3D's stays advisory); without it they are only reported.
- **G3**, the vision-model critic: a rubric packet per copy under ``<out>/G3`` (listed in
  ``G3/packets.json``) for the agent to answer; run again with ``--answers``, a JSON object of
  the same keys to ``critique.submit``'s answers, and a copy is flagged when any answer is not a
  sound asset's or a flaw is named.

It writes ``bench_defects.json`` (everything, with each copy's record) and ``bench_defects.md``.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import agent_labels
import bpy
from agent import checkpoint, critique, defects, gate, snapshot

HERE = Path(__file__).resolve().parent

__all__ = ("ENCODER_VIEWS", "GATES", "NO_CRITIC", "RUBRIC", "critic_client", "encoder_scores", "main", "run")

RUBRIC = critique.RUBRIC
#: The gates the report covers.
GATES = ("G1", "G2c", "G3", "G4")
#: ``run``'s ``critic_port`` for no worker at all (the tests'): G2c and G4 do not run.
NO_CRITIC = -1
#: Each critic model's gate and the end of its scores that is worse (its module's ``WORST``).
_MODELS: dict[str, tuple[str, str]] = {"dino": ("G2c", "max"), "siglip": ("G2c", "min"), "aesthetic": ("G2c", "min"),
                                       "reward3d": ("G2c", "min"), "taste": ("G4", "min")}
_TEXT_MODELS = ("siglip", "aesthetic", "reward3d")
_ALWAYS_ADVISORY = ("reward3d",)
_REWARD3D_VIEWS = ("az0el10", "az90el10", "az180el10", "az270el10")
#: The views :func:`encoder_scores` draws for an asset with text (without: ``TURNTABLE_8`` alone): a
#: style bible needs CLAY and SILHOUETTE renders of each, for dino.
ENCODER_VIEWS: tuple[str, ...] = ("TURNTABLE_8", *_REWARD3D_VIEWS)
_MAX_FALSE_REJECT = 0.05


def _assets(path: Path) -> list[dict[str, Any]]:
    try:
        held = cast(object, json.loads(path.read_text(encoding="utf-8")))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"cannot read the assets file {path}: {error}") from None
    listed = cast(dict[str, object], held).get("assets") if isinstance(held, dict) else None
    if not isinstance(listed, list) or not listed:
        raise ValueError(f"{path} must be {{\"assets\": [...]}} with at least one asset")
    found: list[dict[str, Any]] = []
    for index, item in enumerate(cast(list[object], listed)):
        entry = cast(dict[str, Any], item) if isinstance(item, dict) else None
        if entry is None or not all(isinstance(entry.get(key), str) for key in ("blend", "tier", "kind")):
            raise ValueError(f"assets[{index}] needs blend, tier and kind")
        if not Path(entry["blend"]).is_file():
            raise ValueError(f"assets[{index}].blend: no file {entry['blend']}")
        found.append(entry)
    return found


def _critic_client() -> Any:
    sys.path.insert(0, str(HERE / "critic"))
    try:
        import client  # pyright: ignore[reportMissingImports] (the critic's stdlib client, from its folder)
    finally:
        sys.path.remove(str(HERE / "critic"))
    return client


def _critic_launch() -> Any:
    """
    The installed critic's ``launch`` module (its worker runs in the critic venv beside it), else
    the source tree's; ``sys.path`` is left as it was.
    """
    root = Path(os.environ.get("BLENDER_AGENT_ROOT") or Path.home() / "BlenderAgent").expanduser()
    installed = root / "install" / "critic" / "launch.py"
    source = installed if installed.is_file() else HERE / "critic" / "launch.py"
    name = "_agent_bench_critic_launch"
    loaded = sys.modules.get(name)
    if loaded is not None:
        return loaded
    spec = importlib.util.spec_from_file_location(name, source)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {source}")
    module = importlib.util.module_from_spec(spec)
    held = list(sys.path)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        del sys.modules[name]
        raise
    finally:
        sys.path[:] = held
    return module


class _Restarting:
    """A PER_ASSET worker's client: the worker exits after each score, so each one starts it first."""

    def __init__(self, client: Any, launch: Any) -> None:
        self.client: Any = client
        self.launch: Any = launch

    def score(self, images: Sequence[Mapping[str, str]], models: Sequence[str], text: str | None = None, *,
              port: int | None = None) -> dict[str, Any]:
        """``client.score``, once ``launch.start`` has a PER_ASSET worker answering on ``port``."""
        started = cast(dict[str, Any], self.launch.start(port=port, mode="PER_ASSET"))
        if not started.get("started") and not started.get("running"):
            return {"available": False, "reason": str(started.get("reason"))}
        return cast(dict[str, Any], self.client.score(images, models, text, port=port))


def critic_client(port: int | None, *, client: Any = None, launch: Any = None) -> tuple[Any, str | None]:
    """
    The critic client and the worker's port, or None and why not. For a PER_ASSET worker, which
    exits after each score, the client starts it again before each one.

    :param client: The critic's stdlib ``client`` module; None imports it from ``critic/``.
    :param launch: The critic's ``launch`` module, for a PER_ASSET worker; None loads the
        installed one (else the source tree's).
    """
    if port == NO_CRITIC:
        return None, "no critic worker asked for"
    talk = _critic_client() if client is None else client
    found = cast(dict[str, Any], talk.health(port=port))
    if not found.get("available"):
        return None, f"the critic worker is not up: {found.get('reason')}"
    if found.get("mode") == "PER_ASSET":
        return (_Restarting(talk, _critic_launch() if launch is None else launch), port), None
    return (talk, port), None


def _meshes(names: Sequence[str] | None) -> list[bpy.types.Object]:
    if names is None:
        return [obj for obj in bpy.data.objects if obj.type == 'MESH']
    missing = [name for name in names if name not in bpy.data.objects]
    if missing:
        raise ValueError(f"the asset has no object {', '.join(map(repr, missing))}")
    return [bpy.data.objects[name] for name in names]


def _target(entry: Mapping[str, Any], objects: Sequence[bpy.types.Object]) -> tuple[bpy.types.Object, str | None]:
    where = cast(Mapping[str, Any], entry.get("inject") or {})
    name = where.get("object")
    if name is None:
        meshes = [obj for obj in objects if isinstance(obj.data, bpy.types.Mesh)]
        return max(meshes, key=lambda obj: len(cast(bpy.types.Mesh, obj.data).polygons)), None
    return bpy.data.objects[str(name)], cast(str | None, where.get("part"))


def _g3_flagged(answer: object) -> bool | None:
    """Whether an answer flags the copy: a non-sound answer, or a flaw named; None unanswered."""
    if not isinstance(answer, Mapping):
        return None
    held = cast(Mapping[str, Any], answer)
    sound = {question.id: question.passing for question in RUBRIC}
    answers = cast(Mapping[str, object], held.get("answers") or {})
    return bool(held.get("critique")) or any(sound.get(qid) not in (None, value) for qid, value in answers.items())


def encoder_scores(critic: tuple[Any, int | None], objects: Sequence[bpy.types.Object], text: str | None,
                   folder: Path) -> dict[str, float | str]:
    """
    Each critic model's score of ``objects`` (its worst view's, or its one value), or why it has
    none: their panels (CLAY, SILHOUETTE and TOON, round them and, with ``text``, Reward3D's
    views) drawn into ``folder`` and sent to the worker ``critic`` (:func:`critic_client`'s) in
    one request, so a PER_ASSET worker loads each model once per copy. The image-text models
    run only with ``text``.
    """
    client, port = critic
    models = [name for name in _MODELS if text or name not in _TEXT_MODELS]
    drawn = snapshot.panels(list(objects), views=list(ENCODER_VIEWS) if text else "TURNTABLE_8",
                            passes=["CLAY", "SILHOUETTE", "TOON"], folder=str(folder))
    images = [{"path": p["path"], "view": p["view"], "pass": p["pass"]} for p in drawn["panels"]]
    answer = cast(dict[str, Any], client.score(images, models, text, port=port))
    if not answer.get("available") or "error" in answer:
        return {model: str(answer.get("error") or answer.get("reason")) for model in models}
    errors = cast(dict[str, str], answer.get("errors") or {})
    found: dict[str, float | str] = {}
    for model in models:
        if model in answer["scores"]:
            found[model] = float(answer["scores"][model][answer["worst"][model]])
        else:
            found[model] = str(errors.get(model, "no score"))
    return found


def _rates(records: Sequence[Mapping[str, Any]], flagged: str) -> dict[str, Any]:
    """
    Catch and false-reject rates of the records' ``flagged`` key, overall and per defect. A broken
    copy counts toward the catch rate only when the gate passed its asset's good copy: a gate that
    flags the good asset is not credited with its copies, which are counted in ``excluded``.
    """
    good = [r[flagged] for r in records if r["defect"] is None and r.get(flagged) is not None]
    passed = {r["asset"] for r in records if r["defect"] is None and r.get(flagged) is False}
    judged = [r for r in records if r["defect"] is not None and r.get(flagged) is not None]
    bad = [r for r in judged if r["asset"] in passed]
    by_defect: dict[str, float] = {}
    for defect in defects.DEFECTS:
        mine = [r[flagged] for r in bad if r["defect"] == defect]
        if mine:
            by_defect[defect] = sum(mine) / len(mine)
    return {"catch_rate": sum(r[flagged] for r in bad) / len(bad) if bad else None,
            "false_reject": sum(good) / len(good) if good else None, "by_defect": by_defect,
            "n_good": len(good), "n_bad": len(bad), "excluded": len(judged) - len(bad)}


def _learned(records: list[dict[str, Any]], model: str) -> dict[str, Any] | None:
    """A model's picked threshold and its rates, marking each record ``flag:<model>``."""
    _gate, worst = _MODELS[model]
    scored = [r for r in records if isinstance(r.get("scores", {}).get(model), float)]
    picked = defects.pick_threshold([r["scores"][model] for r in scored if r["defect"] is None],
                                    [r["scores"][model] for r in scored if r["defect"] is not None], worst=worst,
                                    max_false_reject=_MAX_FALSE_REJECT)
    if picked is None:
        return None
    limit = float(picked["threshold"])
    for record in scored:
        value = float(record["scores"][model])
        record[f"flag:{model}"] = value > limit if worst == "max" else value < limit
    return {**picked, **_rates(records, f"flag:{model}")}


def _report_md(report: Mapping[str, Any]) -> str:
    def rate(value: object) -> str:
        return "—" if value is None else f"{100.0 * float(cast(float, value)):.0f} %"

    lines = ["# Defect benchmark", "",
             (f"{report['assets']} good assets, {report['variants']} broken copies (strengths "
              f"{', '.join(map(str, report['strengths']))}; {report['seeds']} seeds), {len(report['skipped'])} skipped."),
             "", "| Gate | Ran | Catch rate | False-reject rate | Good | Broken | Left out |",
             "|---|---|---|---|---|---|---|"]
    for name in GATES:
        entry = report["gates"][name]
        lines.append(f"| {name} | {'yes' if entry['ran'] else 'no: ' + str(entry.get('reason'))} | "
                     f"{rate(entry['catch_rate'])} | {rate(entry['false_reject'])} | {entry.get('n_good', 0)} | "
                     f"{entry.get('n_bad', 0)} | {entry.get('excluded', 0)} |")
    lines += ["", "Left out: broken copies of an asset whose good copy the gate flagged (no credit for catching them).",
              "", "## Catch rate per defect", "", "| Gate | " + " | ".join(defects.DEFECTS) + " |",
              "|---" * (len(defects.DEFECTS) + 1) + "|"]
    for name in GATES:
        found = report["gates"][name].get("by_defect") or {}
        lines.append(f"| {name} | " + " | ".join(rate(found.get(d)) for d in defects.DEFECTS) + " |")
    models = {m: e for name in ("G2c", "G4") for m, e in (report["gates"][name].get("models") or {}).items()}
    if models:
        lines += ["", "## Learned models", "", "| Model | Threshold | Catch rate | False-reject rate |",
                  "|---|---|---|---|"]
        lines += [f"| {m} | {e['threshold']:.4g} | {rate(e['catch_rate'])} | {rate(e['false_reject'])} |"
                  for m, e in models.items()]
    if report["calibrated"]:
        lines += ["", "Calibrated (no longer advisory): " + ", ".join(report["calibrated"]) + "."]
    return "\n".join(lines) + "\n"


def run(assets: Path, out: Path, *, strengths: Sequence[float] = (0.5, 1.0), seeds: int = 2,
        answers: Path | None = None, critic_port: int | None = None, calibrate: bool = False) -> dict[str, Any]:
    """
    Run the benchmark (module notes) and write its report to ``out``.

    :param critic_port: The critic worker's port (None: the client's default; ``NO_CRITIC``: none).
    :return: The report: ``assets``, ``good``, ``variants``, ``skipped``, ``gates`` (per gate
        ``ran``, ``catch_rate``, ``false_reject``, ``by_defect``, ``n_good``, ``n_bad``; G2c and
        G4 ``models``), ``calibrated`` and ``records``.
    """
    listed = _assets(assets)
    out.mkdir(parents=True, exist_ok=True)
    given = None if answers is None else cast(object, json.loads(answers.read_text(encoding="utf-8")))
    if given is not None and not isinstance(given, dict):
        raise ValueError(f"{answers} must map packet keys to answers")
    critic, why_not = critic_client(critic_port)
    records: list[dict[str, Any]] = []
    skipped: list[str] = []
    packets: dict[str, str] = {}
    for index, entry in enumerate(listed):
        _ = bpy.ops.wm.open_mainfile(filepath=str(entry["blend"]), load_ui=False)
        label = f"{index}-{Path(entry['blend']).stem}"
        names = [obj.name for obj in _meshes(cast(list[str] | None, entry.get("objects")))]
        concept = gate.concept_masks(_meshes(names))
        good = checkpoint.push(f"bench_good_{index}", summary=False)
        copies: list[tuple[str, str | None, float | None, int | None]] = [("good", None, None, None)]
        copies += [(f"{d}-{s:g}-{n}", d, float(s), n) for d in defects.DEFECTS for s in strengths for n in range(seeds)]
        try:
            for key, defect, strength, seed in copies:
                checkpoint.restore(good)
                objects = _meshes(names)
                record: dict[str, Any] = {"asset": label, "copy": key, "defect": defect, "strength": strength,
                                          "seed": seed}
                if defect is not None:
                    target, part = _target(entry, objects)
                    try:
                        record["injected"] = defects.inject(target, defect, part=part, strength=float(cast(float, strength)),
                                                            seed=int(cast(int, seed)))["params"]
                    except (ValueError, checkpoint.RolledBack) as error:
                        skipped.append(f"{label}/{key}: {error}")
                        continue
                result = gate.check(objects, entry["tier"], entry["kind"], concept=concept, origin="TOP", record=False)
                record["G1"] = not result["passed"]
                record["G1_failed"] = sorted({c["name"] for c in result["checks"] if c["passed"] is False})
                made = critique.packet(objects, out_dir=str(out / "G3" / label / key))
                packets[f"{label}/{key}"] = str(made["packet"])
                if given is not None:
                    record["G3"] = _g3_flagged(cast(dict[str, object], given).get(f"{label}/{key}"))
                if critic is not None:
                    record["scores"] = encoder_scores(critic, objects, cast(str | None, entry.get("text")),
                                               out / "panels" / label / key)
                records.append(record)
        finally:
            checkpoint.drop(good)
    _ = (out / "G3").mkdir(parents=True, exist_ok=True)
    _ = (out / "G3" / "packets.json").write_text(json.dumps(packets, indent=1), encoding="utf-8")

    gates: dict[str, dict[str, Any]] = {"G1": {"ran": True, **_rates(records, "G1")}}
    if given is None:
        gates["G3"] = {"ran": False, "reason": f"packets written ({out / 'G3' / 'packets.json'}): answer them, then run "
                                               "again with --answers", "catch_rate": None, "false_reject": None}
    else:
        gates["G3"] = {"ran": True, **_rates(records, "G3")}
    calibrated: list[str] = []
    for name in ("G2c", "G4"):
        if critic is None:
            gates[name] = {"ran": False, "reason": why_not, "catch_rate": None, "false_reject": None}
            continue
        models = {m: found for m, (g, _w) in _MODELS.items() if g == name and (found := _learned(records, m)) is not None}
        if not models:
            reasons = sorted({str(r["scores"][m]) for r in records for m, (g, _w) in _MODELS.items()
                              if g == name and isinstance(r.get("scores", {}).get(m), str)})
            gates[name] = {"ran": False, "reason": "; ".join(reasons) or "no scores", "catch_rate": None,
                           "false_reject": None}
            continue
        for record in records:
            flags = [record[f"flag:{m}"] for m in models if f"flag:{m}" in record]
            record[name] = any(flags) if flags else None
        gates[name] = {"ran": True, "models": models, **_rates(records, name)}
        if calibrate:
            conn = agent_labels.connect()
            try:
                for model, found in models.items():
                    if model in _ALWAYS_ADVISORY:
                        continue
                    _ = agent_labels.add_calibration(conn, name, model, float(found["threshold"]),
                                                     catch_rate=float(found["catch_rate"] or 0.0),
                                                     false_reject=float(found["false_reject"] or 0.0),
                                                     n_good=int(found["n_good"]), n_bad=int(found["n_bad"]))
                    calibrated.append(model)
            finally:
                conn.close()
    report: dict[str, Any] = {
        "assets": len(listed), "good": sum(1 for r in records if r["defect"] is None),
        "variants": sum(1 for r in records if r["defect"] is not None), "skipped": skipped,
        "strengths": [float(s) for s in strengths], "seeds": seeds, "gates": {name: gates[name] for name in GATES},
        "calibrated": calibrated, "records": records}
    _ = (out / "bench_defects.json").write_text(json.dumps(report, indent=1, default=str), encoding="utf-8")
    _ = (out / "bench_defects.md").write_text(_report_md(report), encoding="utf-8")
    return report


def main(argv: Sequence[str]) -> int:
    """The command line (module notes)."""
    parser = argparse.ArgumentParser(prog="bench_defects.py", description="Measure each gate against broken copies.")
    _ = parser.add_argument("assets", type=Path)
    _ = parser.add_argument("out", type=Path)
    _ = parser.add_argument("--answers", type=Path)
    _ = parser.add_argument("--strengths", default="0.5,1.0")
    _ = parser.add_argument("--seeds", type=int, default=2)
    _ = parser.add_argument("--critic-port", type=int)
    _ = parser.add_argument("--calibrate", action="store_true")
    args = parser.parse_args(argv)
    strengths = [float(value) for value in str(args.strengths).split(",") if value.strip()]
    report = run(cast(Path, args.assets), cast(Path, args.out), strengths=strengths, seeds=cast(int, args.seeds),
                 answers=cast(Path | None, args.answers), critic_port=cast(int | None, args.critic_port),
                 calibrate=cast(bool, args.calibrate))
    print(json.dumps({name: {key: report["gates"][name].get(key) for key in ("ran", "catch_rate", "false_reject")}
                      for name in GATES}))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []))
