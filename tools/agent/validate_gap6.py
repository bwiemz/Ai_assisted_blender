# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Run the sixth gap list's art-QA gates (Phase A) over ResonantHorizon's assets and one block of
gap list 5's district, and record what they report.

Usage::

    blender -b --factory-startup --python-exit-code 1 --python tools/agent/validate_gap6.py -- \\
        <rh_dir> <out_dir> [--only import,parts,gate,sheets,bible,encoders,bench] [--critic-port N | --no-critic] \\
        [--answers G3.json] [--labels DIR] [--strengths 0.5,1.0] [--seeds 2]

``rh_dir`` is a scratch copy of ResonantHorizon's ``SourceArt`` holding the files :data:`ASSETS`
names (Lyra's ``SK_Lyra.fbx`` with its ``SK_Lyra.fbm`` textures and her concept, a weapon, a house,
a wall segment, a tree and a prop) and :data:`BIBLE`'s; it is read, never written. The block is built here: the
lots of the block nearest the middle of gap list 5's district (``validate_gap5``'s layout, on the
same hills), a VICTORIAN building on each, each building an asset (``T3``, ``building``).

The steps, each recorded per asset with its status, seconds and numbers (or its error):

- ``import``: each asset into its own file, ``<out_dir>/assets/<name>.blend`` (the block's
  buildings in ``Block.blend``), the assets it holds listed in the scene's
  ``agent_validate_assets``;
- ``parts``: ``parts.auto`` on each mesh (recorded: the parts and the sources applied);
- ``gate``: ``gate.check`` at the asset's tier and kind, Lyra's silhouette against her concept's
  front (recorded: what failed and what could not measure, and per tier how many passed);
- ``sheets``: ``gate.record_sheets``: each asset's diagnostic sheet and encoder panels,
  recorded in the label store for the triage app and the taste critic;
- ``bible``: CLAY panels round each of :data:`BIBLE`'s assets (RH assets the benchmark leaves
  out) in ``<out_dir>/bible/<name>``, for ``tools/agent/critic/bible.py add default`` to make the
  style bible ``dino`` measures against (it runs in the critic's venv, not here);
- ``encoders``: each asset scored by the critic worker's models (``bench_defects.encoder_scores``)
  when the worker is up; it is not started here (``tools/agent/critic/launch.py start``);
- ``bench``: the defect benchmark (``bench_defects.run``) on every RH asset and the block's first
  building, each broken on one part (:func:`inject_target`), at ``--strengths`` and ``--seeds``, with the worker when it is up and G3's answers
  when given (its packets are written for the agent to answer either way).

Everything goes to ``out_dir``: ``results.json`` (each step's record), the files, the sheets and
the benchmark's report under ``bench``. The label store is ``<out_dir>/labels`` unless
``--labels`` names another (``BLENDER_AGENT_LABELS`` is set to it), so a run leaves the real
store alone unless asked; nothing is calibrated. A failed step is recorded and the next one runs
(a step that needs an earlier one's file is skipped); the exit code is 0 when no step failed.

The worktree's ``scripts/modules`` is put first on ``sys.path`` (by ``validate_gap5``, imported
first), so the package validated is the one beside this script, not the installed copy.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

# validate_gap5 puts this checkout's scripts/modules first on sys.path as it is imported, so it
# comes before every import of the package (bench_defects' included).
import validate_gap5 as gap5  # pyright: ignore[reportImplicitRelativeImport]

#: Raised in a step that cannot run (gap list 5's): recorded as skipped, with the reason.
Skipped = gap5.Skipped

import bench_defects  # pyright: ignore[reportImplicitRelativeImport]
import bpy
import numpy as np
from agent import city, gate, parts, snapshot, terrain


@dataclass(frozen=True)
class Asset:
    """An RH asset: its file under ``rh_dir``, its tier and kind, its description and concept."""

    name: str
    path: str
    tier: str
    kind: str
    text: str
    concept: str | None = None


#: The RH assets validated: a hero, a weapon, and environment pieces of each kind RH ships.
ASSETS: tuple[Asset, ...] = (
    Asset("Lyra", "Characters/Lyra/SK_Lyra.fbx", "T1", "character",
          "an anime girl hero with long hair, a scarf and a long coat, full body", "Concepts/concept_lyra_front.png"),
    Asset("Solstice", "Weapons/SM_Weapon_Solstice.fbx", "T1", "weapon", "an ornate fantasy sword"),
    Asset("House_A", "Environment/SM_Bastion_House_A.fbx", "T2", "building", "a fantasy town house"),
    Asset("WallSegment", "Environment/SM_Bastion_WallSegment.fbx", "T2", "modular", "a segment of a castle wall"),
    Asset("AncientOak", "Environment/SM_Fol_AncientOak.fbx", "T2", "vegetation", "a large stylised oak tree"),
    Asset("SupplyCrates", "Environment/SM_Camp_SupplyCrates.fbx", "T3", "prop", "a stack of wooden supply crates"),
)
#: RH assets kept out of the benchmark, whose CLAY panels stand in for the style bible's
#: gold-standard renders (``dino`` measures against them): 3 x 8 views, within its 15 to 30.
BIBLE: tuple[Asset, ...] = (
    Asset("House_B", "Environment/SM_Bastion_House_B.fbx", "T2", "building", "a fantasy town house"),
    Asset("Volta", "Weapons/SM_Weapon_Volta.fbx", "T1", "weapon", "an ornate fantasy weapon"),
    Asset("Barricade", "Environment/SM_Camp_Barricade.fbx", "T2", "prop", "a camp barricade"),
)
#: The block's file name, and its buildings' tier, kind and description.
BLOCK = "Block"
BLOCK_TIER, BLOCK_KIND, BLOCK_TEXT = "T3", "building", "a Victorian town house"
STEPS = ("import", "parts", "gate", "sheets", "bible", "encoders", "bench")
#: The scene's property listing the assets a file holds.
LISTING = "agent_validate_assets"
SHEET_VIEWS = "TURNTABLE_8"
SHEET_SIZE = 256


def _files(out: Path) -> dict[str, Path]:
    """Each file's path, by name: the RH assets', then the block's."""
    folder = out / "assets"
    return {**{asset.name: folder / f"{asset.name}.blend" for asset in ASSETS}, BLOCK: folder / f"{BLOCK}.blend"}


def _open(path: Path) -> list[dict[str, Any]]:
    """Open ``path`` and return the assets it holds (``import`` listed them)."""
    if not path.is_file():
        raise Skipped(f"{path.name} was not made (run the import step)")
    _ = bpy.ops.wm.open_mainfile(filepath=str(path), load_ui=False)
    scene = bpy.context.scene
    assert scene is not None
    return cast(list[dict[str, Any]], json.loads(str(scene[LISTING])))


def _save(path: Path) -> None:
    _ = bpy.ops.wm.save_as_mainfile(filepath=str(path))


def _objects(entry: Mapping[str, Any]) -> list[bpy.types.Object]:
    return [bpy.data.objects[name] for name in cast(list[str], entry["objects"])]


def _meshes(entry: Mapping[str, Any]) -> list[bpy.types.Object]:
    return [obj for obj in _objects(entry) if obj.type == 'MESH']


def _triangles(meshes: Sequence[bpy.types.Object]) -> int:
    total = 0
    for obj in meshes:
        mesh = obj.data
        assert isinstance(mesh, bpy.types.Mesh)
        sizes = np.zeros(len(mesh.polygons), np.int64)
        mesh.polygons.foreach_get("loop_total", sizes)
        total += int((sizes - 2).sum())
    return total


def _list(entries: Sequence[Mapping[str, Any]]) -> None:
    scene = bpy.context.scene
    assert scene is not None
    scene[LISTING] = json.dumps(list(entries))


def import_asset(rh: Path, asset: Asset, path: Path) -> dict[str, Any]:
    """``asset`` from the scratch copy into a file of its own at ``path``."""
    source = rh / asset.path
    if not source.is_file():
        raise Skipped(f"{source} is missing from the scratch copy")
    _ = bpy.ops.wm.read_factory_settings(use_empty=True)
    if 'FINISHED' not in bpy.ops.import_scene.fbx(filepath=str(source)):
        raise RuntimeError(f"the FBX import of {asset.path} failed")
    meshes = [obj for obj in bpy.data.objects if obj.type == 'MESH']
    if not meshes:
        raise RuntimeError(f"{asset.path} holds no mesh")
    concept = None if asset.concept is None else rh / asset.concept
    _list([{"name": asset.name, "objects": [obj.name for obj in bpy.data.objects], "tier": asset.tier,
            "kind": asset.kind, "text": asset.text, "concept": None if concept is None else str(concept)}])
    path.parent.mkdir(parents=True, exist_ok=True)
    _save(path)
    return {"objects": len(bpy.data.objects), "meshes": len(meshes), "triangles": _triangles(meshes),
            "armature": any(obj.type == 'ARMATURE' for obj in bpy.data.objects),
            "concept": None if concept is None else concept.is_file()}


def import_block(path: Path) -> dict[str, Any]:
    """The block nearest the middle of gap list 5's district, a building on each lot, into ``path``."""
    _ = bpy.ops.wm.read_factory_settings(use_empty=True)
    size, cell, heights = gap5._GROUND  # pyright: ignore[reportPrivateUsage] (gap list 5's district, built the same way)
    district = gap5._DISTRICT  # pyright: ignore[reportPrivateUsage]
    sidewalk = gap5._SIDEWALK  # pyright: ignore[reportPrivateUsage]
    hf = terrain.generate(size, cell_size=cell, kind="HILLS", height_range=heights, seed=7)
    graph = city.road_network(district, kind="GRID", seed=7)
    flat = city.conform_terrain(hf, graph, sidewalk=sidewalk)
    found = city.blocks(graph, sidewalk=sidewalk)
    middle = int(np.argmin([float(np.linalg.norm(block.mean(axis=0))) for block in found]))
    lots = city.lots(found[middle], seed=middle)
    made = city.populate(lots, style="VICTORIAN", floors=(2, 5), seed=7, heightfield=flat, name=BLOCK)
    entries = [{"name": f"{BLOCK}/{child.name}", "objects": [obj.name for obj in child.all_objects], "tier": BLOCK_TIER,
                "kind": BLOCK_KIND, "text": BLOCK_TEXT, "concept": None}
               for child in made.children if any(obj.type == 'MESH' for obj in child.all_objects)]
    if not entries:
        raise RuntimeError(f"the block's {len(lots)} lots got no building")
    _list(entries)
    path.parent.mkdir(parents=True, exist_ok=True)
    _save(path)
    meshes = [obj for entry in entries for obj in _meshes(entry)]
    return {"lots": len(lots), "buildings": len(entries), "meshes": len(meshes), "triangles": _triangles(meshes)}


def bible_panels(rh: Path, asset: Asset, folder: Path) -> dict[str, Any]:
    """
    ``asset``'s CLAY and SILHOUETTE panels from each of ``bench_defects.ENCODER_VIEWS``, in
    ``folder``, for the style bible: dino compares each panel the bench sends with the bible's of
    the same pass and view.
    """
    source = rh / asset.path
    if not source.is_file():
        raise Skipped(f"{source} is missing from the scratch copy")
    _ = bpy.ops.wm.read_factory_settings(use_empty=True)
    if 'FINISHED' not in bpy.ops.import_scene.fbx(filepath=str(source)):
        raise RuntimeError(f"the FBX import of {asset.path} failed")
    meshes = [obj for obj in bpy.data.objects if obj.type == 'MESH']
    if not meshes:
        raise RuntimeError(f"{asset.path} holds no mesh")
    drawn = snapshot.panels(meshes, views=list(bench_defects.ENCODER_VIEWS), passes=["CLAY", "SILHOUETTE"],
                            folder=str(folder))
    return {"folder": str(folder), "panels": len(drawn["panels"])}


def parts_of(entry: Mapping[str, Any]) -> dict[str, Any]:
    """``parts.auto`` on each of the asset's meshes."""
    found: dict[str, Any] = {}
    for obj in _meshes(entry):
        made = parts.auto(obj, seed=0)
        found[obj.name] = {"parts": len(made["parts"]), "method": list(made["method"])}
    return {"meshes": found, "parts": sum(item["parts"] for item in found.values())}


def gate_of(entry: Mapping[str, Any]) -> dict[str, Any]:
    """``gate.check`` at the asset's tier and kind, against its concept's front when it has one."""
    concept = entry.get("concept")
    result = gate.check(_objects(entry), str(entry["tier"]), str(entry["kind"]),
                        concept=None if concept is None else {"front": str(concept)})
    checks = cast(list[dict[str, Any]], result["checks"])

    def brief(check: Mapping[str, Any]) -> dict[str, Any]:
        return {key: check[key] for key in ("name", "view", "region", "value", "threshold") if check.get(key) is not None}

    return {"passed": result["passed"], "asset_id": result["asset_id"], "checks": len(checks),
            "failed": [brief(c) for c in checks if c["passed"] is False],
            "unmeasured": [brief(c) for c in checks if c["passed"] is None]}


def _world_area(obj: bpy.types.Object) -> float:
    """The area of ``obj``'s faces in world space, in m²."""
    mesh = cast(bpy.types.Mesh, obj.data)
    mesh.calc_loop_triangles()
    co = np.zeros(len(mesh.vertices) * 3)
    mesh.vertices.foreach_get("co", co)
    world = co.reshape(-1, 3) @ np.asarray(obj.matrix_world)[:3, :3].T
    corners = np.zeros(len(mesh.loop_triangles) * 3, dtype=np.int32)
    mesh.loop_triangles.foreach_get("vertices", corners)
    a, b, c = (world[corners.reshape(-1, 3)[:, k]] for k in range(3))
    return float(0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1).sum())


def inject_target(entry: Mapping[str, Any]) -> dict[str, str]:
    """
    Where the benchmark breaks the asset: the largest part by area of all its meshes (a mesh
    without parts counts whole). A defect on a part is what the gates must catch; on the whole of a
    one-mesh asset, ``proportion_drift`` would only scale it, which no view shows. The mesh with
    the most faces is no guide: on a generated building it is the trim, whose parts are small.
    """
    best: tuple[float, dict[str, str]] | None = None
    for obj in _meshes(entry):
        if parts.has_parts(obj):
            found = [(float(part["area"]), {"object": obj.name, "part": str(part["name"])})
                     for part in cast(list[dict[str, Any]], parts.summary(obj)["parts"])]
        else:
            found = [(_world_area(obj), {"object": obj.name})]
        for candidate in found:
            if best is None or candidate[0] > best[0]:
                best = candidate
    if best is None:
        raise ValueError(f"{entry.get('objects')} holds no mesh to break")
    return best[1]


def by_tier(records: Mapping[str, Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """Per tier, of the ``gate`` records that ran: how many assets, how many passed, and which checks failed how often."""
    tiers: dict[str, dict[str, Any]] = {}
    for record in records.values():
        if record.get("status") != "ok":
            continue
        mine = tiers.setdefault(str(record["tier"]), {"assets": 0, "passed": 0, "failed_checks": {}})
        mine["assets"] += 1
        mine["passed"] += 1 if record["passed"] else 0
        for name in sorted({str(c["name"]) for c in cast(list[Mapping[str, Any]], record["failed"])}):
            mine["failed_checks"][name] = mine["failed_checks"].get(name, 0) + 1
    return dict(sorted(tiers.items()))


def _safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "_", name)


def run(rec: gap5.Recorder, rh: Path, out: Path, only: set[str], *, critic_port: int | None, answers: Path | None,
        strengths: Sequence[float], seeds: int) -> dict[str, Any]:
    """The steps in ``only``, in order (module notes); returns the per-tier gate summary and the benchmark's rates."""
    files = _files(out)
    summary: dict[str, Any] = {}
    if "import" in only:
        for asset in ASSETS:
            with rec.step(f"import:{asset.name}") as entry:
                entry.update(import_asset(rh, asset, files[asset.name]))
        with rec.step(f"import:{BLOCK}") as entry:
            entry.update(import_block(files[BLOCK]))
    for step, work, saves in (("parts", parts_of, True), ("gate", gate_of, True)):
        if step not in only:
            continue
        for name, path in files.items():
            listed: list[dict[str, Any]] = []
            with rec.step(f"{step}:{name}:open") as opened:
                listed = _open(path)
                opened["assets"] = len(listed)
            for item in listed:
                with rec.step(f"{step}:{item['name']}") as entry:
                    entry.update(tier=item["tier"], kind=item["kind"])
                    entry.update(work(item))
            if listed and saves:
                _save(path)
    if "gate" in only:
        gates = {name: record for name, record in rec.steps.items()
                 if name.startswith("gate:") and not name.endswith(":open")}
        summary["gate_by_tier"] = by_tier(gates)
    if "sheets" in only:
        for name, path in files.items():
            try:
                listed = _open(path)
            except Skipped:
                continue
            for item in listed:
                with rec.step(f"sheets:{item['name']}") as entry:
                    made = gate.record_sheets(_objects(item), views=SHEET_VIEWS, size=SHEET_SIZE)
                    entry.update(made)
    if "bible" in only:
        for asset in BIBLE:
            with rec.step(f"bible:{asset.name}") as entry:
                entry.update(bible_panels(rh, asset, out / "bible" / asset.name))
    critic, why_not = bench_defects.critic_client(critic_port)
    if "encoders" in only:
        with rec.step("encoders:worker") as entry:
            if critic is None:
                raise Skipped(str(why_not))
            client, port = critic
            entry["health"] = client.health(port=port)
        if critic is not None:
            for name, path in files.items():
                try:
                    listed = _open(path)
                except Skipped:
                    continue
                for item in listed[:1] if name == BLOCK else listed:
                    with rec.step(f"encoders:{item['name']}") as entry:
                        entry["scores"] = bench_defects.encoder_scores(critic, _meshes(item), str(item["text"]),
                                                                       out / "encoders" / _safe(str(item["name"])))
    if "bench" in only:
        with rec.step("bench") as entry:
            chosen: list[dict[str, Any]] = []
            for name, path in files.items():
                listed = _open(path)
                for item in listed[:1]:
                    chosen.append({"blend": str(path), "tier": item["tier"], "kind": item["kind"], "text": item["text"],
                                   "objects": [obj.name for obj in _meshes(item)], "inject": inject_target(item)})
            assets = out / "bench" / "assets.json"
            assets.parent.mkdir(parents=True, exist_ok=True)
            _ = assets.write_text(json.dumps({"assets": chosen}, indent=1), encoding="utf-8")
            report = bench_defects.run(assets, out / "bench", strengths=strengths, seeds=seeds, answers=answers,
                                       critic_port=bench_defects.NO_CRITIC if critic is None else critic[1])
            rates = {name: {key: gate_report.get(key) for key in ("ran", "catch_rate", "false_reject", "by_defect",
                                                                    "n_good", "n_bad", "reason", "models")}
                     for name, gate_report in cast(dict[str, dict[str, Any]], report["gates"]).items()}
            entry.update(assets=report["assets"], good=report["good"], variants=report["variants"],
                         skipped=report["skipped"], gates=rates)
            summary["bench"] = rates
    return summary


def _arguments(argv: Sequence[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="validate_gap6.py", description="Validate gap list 6's art-QA gates (Phase A).")
    _ = parser.add_argument("rh_dir", type=Path, help="a scratch copy of ResonantHorizon's SourceArt")
    _ = parser.add_argument("out_dir", type=Path)
    _ = parser.add_argument("--only", default=",".join(STEPS), help=f"comma-separated steps of {', '.join(STEPS)}")
    critic = parser.add_mutually_exclusive_group()
    _ = critic.add_argument("--critic-port", type=int, help="the critic worker's port (default: the client's)")
    _ = critic.add_argument("--no-critic", action="store_true", help="score nothing with the critic worker")
    _ = parser.add_argument("--answers", type=Path, help="G3's answers for the benchmark's packets")
    _ = parser.add_argument("--labels", type=Path, help="the label store's folder (default <out_dir>/labels)")
    _ = parser.add_argument("--strengths", default="0.5,1.0", help="the benchmark's defect strengths")
    _ = parser.add_argument("--seeds", type=int, default=2, help="the benchmark's seeds per strength")
    args = parser.parse_args(list(argv))
    unknown = set(str(args.only).split(",")) - set(STEPS)
    if unknown:
        parser.error(f"unknown steps {sorted(unknown)}; choose from {', '.join(STEPS)}")
    return args


def main(argv: Sequence[str]) -> int:
    """The command line (module notes)."""
    args = _arguments(argv)
    rh = cast(Path, args.rh_dir).resolve()
    out = cast(Path, args.out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    labels = (cast(Path | None, args.labels) or out / "labels").expanduser().resolve()
    os.environ["BLENDER_AGENT_LABELS"] = str(labels)
    port = bench_defects.NO_CRITIC if args.no_critic else cast(int | None, args.critic_port)
    strengths = [float(value) for value in str(args.strengths).split(",") if value.strip()]
    rec = gap5.Recorder(out)
    started = time.perf_counter()
    summary = run(rec, rh, out, set(str(args.only).split(",")), critic_port=port,
                  answers=cast(Path | None, args.answers), strengths=strengths, seeds=cast(int, args.seeds))
    path = rec.write({"rh_dir": str(rh), "labels": str(labels), "blender": bpy.app.version_string,
                      "seconds": round(time.perf_counter() - started, 2), "summary": summary})
    print(f"[validate] results: {path}", flush=True)
    return 1 if any(step["status"] == "failed" for step in rec.steps.values()) else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []))
