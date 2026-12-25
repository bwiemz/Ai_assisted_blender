# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Run the sixth gap list's refinement loop (Phase B) over broken copies of ResonantHorizon's
environment and prop assets, a building of gap list 5's district and a kit piece, and record the
share of seeded defects it fixes without a Gate 1 regression, the tries per part, and the credits
spent against the caps.

Usage::

    blender -b --factory-startup --python-exit-code 1 --python tools/agent/validate_gap6_loop.py -- \\
        <assets_dir>|made <out_dir> [--max-tries 3] [--size 192] [--cases c02,c07]

``assets_dir`` holds ``validate_gap6``'s asset files (its ``<out>/assets``, after its import,
parts and gate steps): opened, never saved. The kit piece (``agent.kit``'s ``WALL_DOOR``) is
made here, once, as ``<out_dir>/kit/Kit.blend``.

``made`` in place of ``assets_dir`` needs no asset files: the cases are the pieces of :data:`MADE`,
which this toolkit makes, as dense as a generated model, each broken every way of :data:`DEFECTS`
and once not at all (:data:`SOUND`: what the loop does to an asset with nothing wrong).

Each case is one asset broken one way (``agent.defects.inject`` at :data:`STRENGTH`, seed 0, on
the part ``validate_gap6.inject_target`` picks) and one loop (``agent.loop``) on that part, with
the good asset's front, right and back silhouettes as its concept. The critic answers between
runs, so every run replays each case from the start with the answers given so far (the loop is
deterministic) and stops it at its first question not yet answered:

1. A run writes ``<out_dir>/rounds/<NN>/items.json``: each waiting case's question (a critique
   packet's sheet and questions, or a pair's two pictures), its pictures beside it, under the
   case's id (``c01``, ...: shuffled, so neither the asset nor the defect shows).
2. The critic, shown that folder alone, writes ``answers.json`` there: ``{case id: answer}``, a
   critique as ``agent.loop.step`` takes it, a pair as ``{"ab": {"winner"}, "ba": {"winner"}}``.
3. The next run reads every round's answers in order. A case whose answer the loop refuses is
   asked again, with the refusal. Each question carries its identity (``asked``: a digest of its
   kind, part, questions and pictures), and an answer is replayed only onto the question it
   answered: a case whose replay reaches another question (the code, the assets or the renderer
   changed since) fails by name. Rounds written before identities replay unchecked.

When no case waits, the run measures each case and writes ``results.json`` and ``report.md``.
A seeded defect is fixed when the loop undid at least half of what the defect changed in renders
framed on the good part (:func:`residual`, :data:`FIXED`) and no Gate 1 check that passed on the
broken copy fails on the final one. A regeneration the loop asks for is counted against its cap
and not made (paid generation comes in at Task 154): the loop judges the part unchanged
(``agent.loop.take_regeneration``), the harness answers that pair a tie (it shows the part
twice), and the loop goes on from its base. Each run's label store is ``<out_dir>/runs/<NN>/labels``, made fresh;
the case key is ``<out_dir>/key.json``.
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import json
import os
import random
import re
import shutil
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, cast

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

# validate_gap5 puts this checkout's scripts/modules first on sys.path as it is imported, so it
# comes before every import of the package: the package validated is the one beside this script.
import validate_gap5 as gap5  # pyright: ignore[reportImplicitRelativeImport]

#: Raised in a case that cannot run: recorded as skipped, with the reason.
Skipped = gap5.Skipped

import agent_labels
import bmesh
import bpy
import numpy as np
import validate_gap6 as gap6  # pyright: ignore[reportImplicitRelativeImport]
from agent import create, critique, defects, gate, kit, loop, parts, snapshot
from agent.texture._png import write_png

#: The kit piece's asset name, kind, tier and description.
KIT = "Kit"
KIT_PIECE = "WALL_DOOR"
KIT_TIER, KIT_KIND, KIT_TEXT = "T3", "modular", "a modular castle wall piece with a door"
#: The assets broken: RH's environment and prop assets, the block's first building and the kit piece.
ASSETS: tuple[str, ...] = ("House_A", "WallSegment", "AncientOak", "SupplyCrates", gap6.BLOCK, KIT)
#: The defects every asset is given: those the router's bounded operators address.
DEFECTS: tuple[str, ...] = ("lumpy", "melted_edges", "proportion_drift")
#: A case nothing is broken in: the loop should find nothing, and change nothing.
SOUND = "sound"
#: ``made`` in place of the assets' folder, and the pieces it stands for: ``agent.kit``'s and
#: ``agent.create``'s, by what makes them.
MADE_HERE = "made"
MADE: dict[str, tuple[str, dict[str, str]]] = {
    "CornerIn": ("KIT", {"kind": "CORNER_IN"}),
    "WallHalf": ("KIT", {"kind": "WALL_HALF"}),
    "RoofEdge": ("KIT", {"kind": "ROOF_EDGE"}),
    "ArchOgee": ("ARCH", {"kind": "OGEE"}),
    "ArchPointed": ("ARCH", {"kind": "POINTED"}),
    "StairsSpiral": ("STAIRS", {"kind": "SPIRAL"}),
}
#: The longest edge of a made piece, over its size, and the most faces it is cut into: about an
#: image-to-3D model's.
_FINE, _MOST_FACES = 0.012, 60_000
#: The share of a made piece's height that is its part ``base``; the rest is ``top``.
_BASE = 0.6
#: The assets also given ``inconsistent_back``, which routes to the loop's one paid regeneration.
REGENERATED: tuple[str, ...] = ("SupplyCrates", KIT)
STRENGTH = 1.0
SEED = 0
MAX_TRIES = 3
#: Pixels per close-up and packet panel (the MCP loop tools' default).
SIZE = 192
#: The good asset's silhouettes given to the loop as its concept.
CONCEPT_VIEWS: tuple[str, ...] = ("front", "right", "back")
#: The renders a case is measured on, framed on the good part, the same framing each time.
COMPARE_VIEWS: tuple[str, ...] = ("front", "three_quarter", "back", "right")
COMPARE_PASSES: tuple[str, ...] = ("CLAY", "MATCAP")
COMPARE_SIZE = 256
#: A defect is fixed when at most this share of what it changed in the renders is left.
FIXED = 0.5
#: A defect shows when it changed at least this share of the renders' pixels.
VISIBLE = 0.001
#: The spend caps the ledger holds (the spec's), for the report.
CAPS = {"regenerations_per_loop": 1, "daily_usd": 5.0, "monthly_usd": 50.0}
_CHANGED = 8  # a pixel changed when a channel moved by more than this (of 255)
_MARGIN = 1.3  # the framing's radius over the good part's: room for a part grown 20 %
_SHUFFLE = 147
_NONE = object()


@dataclass(frozen=True)
class Case:
    """One asset broken one way: its id (what the critic sees), the asset's name and the defect."""

    id: str
    asset: str
    defect: str


@dataclass(frozen=True)
class Target:
    """An opened asset: its objects' names, tier and kind, and the mesh and part the case breaks."""

    objects: tuple[str, ...]
    tier: str
    kind: str
    obj: str
    part: str


def cases(*, made: bool = False) -> list[Case]:
    """Every case, numbered in a fixed shuffled order (module notes); ``made``: those of :data:`MADE`."""
    pairs = [(asset, defect) for asset in (MADE if made else ASSETS) for defect in DEFECTS]
    pairs += [(asset, SOUND) for asset in MADE] if made else [(asset, "inconsistent_back") for asset in REGENERATED]
    order = random.Random(_SHUFFLE).sample(pairs, len(pairs))  # a fixed shuffle: the same ids every run
    return [Case(f"c{n:02d}", asset, defect) for n, (asset, defect) in enumerate(order, 1)]


def chosen(ids: str | None, *, made: bool = False) -> list[Case]:
    """The cases ``ids`` names (comma-separated, as ``--cases`` takes them), in id order; None: every case.

    :raises ValueError: For an id no case has.
    """
    every = cases(made=made)
    if ids is None:
        return every
    wanted = {part.strip() for part in ids.split(",") if part.strip()}
    unknown = sorted(wanted - {case.id for case in every})
    if unknown:
        raise ValueError(f"--cases: no case {', '.join(unknown)}; cases are c01 to c{len(every):02d}")
    return [case for case in every if case.id in wanted]


def _rounds(out: Path) -> list[Path]:
    folder = out / "rounds"
    return sorted(path for path in folder.iterdir() if path.is_dir() and path.name.isdigit()) if folder.is_dir() else []


def _replayed(out: Path) -> tuple[dict[str, list[Any]], dict[str, list[str | None]]]:
    """Each case's answers and the identities of the questions they answered (None for a round
    written before identities), in the order of the rounds that asked it."""
    found: dict[str, list[Any]] = {}
    identities: dict[str, list[str | None]] = {}
    for folder in _rounds(out):
        given = folder / "answers.json"
        if not given.is_file():
            raise ValueError(f"round {folder.name} has no answers.json: answer {folder} first")
        answers = cast(object, json.loads(given.read_text(encoding="utf-8")))
        if not isinstance(answers, dict):
            raise TypeError(f"{given} must map case ids to answers")
        items = cast(list[dict[str, Any]], json.loads((folder / "items.json").read_text(encoding="utf-8"))["items"])
        asked = [str(item["id"]) for item in items]
        unknown = sorted(set(cast(dict[str, Any], answers)) - set(asked))
        if unknown:
            raise ValueError(f"{given} answers {', '.join(unknown)}, which round {folder.name} did not ask")
        for case_id, item in zip(asked, items, strict=True):
            if case_id in answers:
                found.setdefault(case_id, []).append(cast(dict[str, Any], answers)[case_id])
                identity = item.get("asked")
                identities.setdefault(case_id, []).append(None if identity is None else str(identity))
    return found, identities


def answers_so_far(out: Path) -> dict[str, list[Any]]:
    """
    Each case's answers, in the order of the rounds that asked it (a round that left it unanswered
    adds none).

    :raises TypeError: For answers that are not a JSON object.
    :raises ValueError: For a round without ``answers.json``, or answers to a case it did not ask.
    """
    return _replayed(out)[0]


def asked_so_far(out: Path) -> dict[str, list[str | None]]:
    """
    The identity (``asked``) of the question each of :func:`answers_so_far`'s answers answered, in
    the same order: None for one from a round written before identities.

    :raises TypeError: As :func:`answers_so_far`.
    :raises ValueError: As :func:`answers_so_far`.
    """
    return _replayed(out)[1]


def residual(good: np.ndarray, broken: np.ndarray, final: np.ndarray) -> dict[str, Any]:
    """
    How much of what the defect changed in the renders is left: ``changed`` (the share of pixels
    the defect changed), ``visible`` (at least :data:`VISIBLE`), ``residual`` (the final renders'
    difference from the good over the broken's; None when the defect does not show) and ``fixed``
    (``residual`` at most :data:`FIXED`).
    """
    g, b, f = (np.asarray(x, dtype=np.float64) for x in (good, broken, final))
    injected = np.abs(b - g)
    changed = float((injected.max(axis=-1) > _CHANGED).mean())
    visible = changed >= VISIBLE
    ratio = round(float(np.abs(f - g).sum() / injected.sum()), 4) if visible else None
    return {"changed": round(changed, 5), "visible": visible, "residual": ratio,
            "fixed": ratio is not None and ratio <= FIXED}


def _open(path: Path) -> list[dict[str, Any]]:
    """Open ``path`` and return the assets it lists (``validate_gap6``'s listing)."""
    if not path.is_file():
        raise Skipped(f"{path} was not made (run validate_gap6's import, parts and gate steps)")
    _ = bpy.ops.wm.open_mainfile(filepath=str(path), load_ui=False)
    scene = bpy.context.scene
    assert scene is not None
    return cast(list[dict[str, Any]], json.loads(str(scene[gap6.LISTING])))


def _kit_file(out: Path) -> Path:
    """The kit piece's file, made once: a ``WALL_DOOR`` with its parts, tagged as an asset."""
    path = out / "kit" / f"{KIT}.blend"
    if path.is_file():
        return path
    _ = bpy.ops.wm.read_homefile(use_empty=True)
    piece = kit.piece(KIT_PIECE, name=f"{KIT}_{KIT_PIECE}")
    if not parts.has_parts(piece):
        _ = parts.auto(piece, seed=0)
    _ = gate.tag_asset(piece, tier=KIT_TIER, kind=KIT_KIND)
    scene = bpy.context.scene
    assert scene is not None
    scene[gap6.LISTING] = json.dumps([{"name": piece.name, "objects": [piece.name], "tier": KIT_TIER,
                                       "kind": KIT_KIND, "text": KIT_TEXT}])
    path.parent.mkdir(parents=True, exist_ok=True)
    _ = bpy.ops.wm.save_as_mainfile(filepath=str(path))
    return path


def _cut_fine(mesh: bpy.types.Mesh) -> None:
    """Weld ``mesh`` and cut its faces until no edge is longer than :data:`_FINE` of its size, then into
    triangles (their diagonals a little longer), the shape as it was."""
    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        _ = bmesh.ops.remove_doubles(bm, verts=list(bm.verts), dist=1e-5)
        co = np.array([vert.co[:] for vert in bm.verts])
        size = float((co.max(axis=0) - co.min(axis=0)).max())
        for longest in (0.12, 0.06, 0.03, _FINE):  # by halves, so the triangles stay near equal
            for _cut in range(4):
                _ = bmesh.ops.triangulate(bm, faces=[face for face in bm.faces if len(face.verts) > 4])
                edges = [edge for edge in bm.edges if edge.calc_length() > longest * size]
                if not edges or len(bm.faces) > _MOST_FACES:
                    break
                _ = bmesh.ops.subdivide_edges(bm, edges=edges, cuts=1, use_grid_fill=True)
        _ = bmesh.ops.triangulate(bm, faces=list(bm.faces))
        bm.to_mesh(mesh)
    finally:
        bm.free()
    mesh.update()


def _made_file(name: str, out: Path) -> Path:
    """The made piece ``name``'s file, made once: its largest mesh, cut fine, in two parts, tagged as an asset."""
    path = out / "made" / f"{name}.blend"
    if path.is_file():
        return path
    _ = bpy.ops.wm.read_homefile(use_empty=True)
    maker, settings = MADE[name]
    if maker == "KIT":
        obj = kit.piece(settings["kind"], name=name)
    else:
        _ = create.make(maker, settings)
        obj = max((each for each in bpy.data.objects if each.type == 'MESH'),
                  key=lambda each: len(cast(bpy.types.Mesh, each.data).polygons))
        obj.name = name
        for other in [each for each in bpy.data.objects if each is not obj]:
            bpy.data.objects.remove(other)
    mesh = cast(bpy.types.Mesh, obj.data)
    _cut_fine(mesh)
    centres = np.zeros(len(mesh.polygons) * 3)
    mesh.polygons.foreach_get("center", centres)
    height = centres[2::3]
    split = height.min() + _BASE * (height.max() - height.min())
    _ = parts.assign(obj, ["base" if z < split else "top" for z in height])  # two parts: one can drift from the other
    _ = gate.tag_asset(obj, tier=KIT_TIER, kind=KIT_KIND)
    scene = bpy.context.scene
    assert scene is not None
    scene[gap6.LISTING] = json.dumps([{"name": name, "objects": [obj.name], "tier": KIT_TIER, "kind": KIT_KIND,
                                       "text": KIT_TEXT}])
    path.parent.mkdir(parents=True, exist_ok=True)
    _ = bpy.ops.wm.save_as_mainfile(filepath=str(path))
    return path


def own_part(meshes: Sequence[bpy.types.Object], obj: bpy.types.Object, part: str) -> str:
    """
    ``part`` of ``obj`` under a name no other of ``meshes`` has: when one has it (``parts.auto``
    numbers each mesh's parts from ``part_00``), the part is renamed after its mesh, as a loop
    polishes one mesh's part. The name says nothing of the case.
    """
    if not any(other is not obj and parts.has_parts(other) and part in parts.names(other).values() for other in meshes):
        return part
    stem = re.sub(r"[^a-z0-9]+", "_", obj.name.lower()).strip("_")
    name = f"{stem}_{part}" if stem[:1].isalpha() else f"mesh_{stem}_{part}"
    parts.rename(obj, part, name)
    return name


def open_target(asset: str, assets: Path, out: Path) -> Target:
    """Open ``asset``'s file (the block's: its first building) and say where the case breaks it."""
    path = _made_file(asset, out) if asset in MADE else _kit_file(out) if asset == KIT else assets / f"{asset}.blend"
    listed = _open(path)
    entry = listed[0]
    where = gap6.inject_target(entry)
    if "part" not in where:
        raise Skipped(f"{entry['name']}'s largest mesh has no parts: the loop polishes a part")
    names = cast(list[str], entry["objects"])
    meshes = [bpy.data.objects[name] for name in names if bpy.data.objects[name].type == 'MESH']
    part = own_part(meshes, bpy.data.objects[where["object"]], where["part"])  # in the open copy, never saved
    return Target(tuple(names), str(entry["tier"]), str(entry["kind"]), where["object"], part)


def _part_vertices(obj: bpy.types.Object, part: str) -> np.ndarray:
    """The vertices of ``part``'s faces."""
    mesh = cast(bpy.types.Mesh, obj.data)
    totals = np.zeros(len(mesh.polygons), np.int64)
    mesh.polygons.foreach_get("loop_total", totals)
    corners = np.zeros(len(mesh.loops), np.int64)
    mesh.loops.foreach_get("vertex_index", corners)
    owner = np.repeat(np.arange(len(mesh.polygons)), totals)
    return np.unique(corners[np.isin(owner, np.asarray(parts.faces_of(obj, part)))])


def _coordinates(obj: bpy.types.Object) -> np.ndarray:
    mesh = cast(bpy.types.Mesh, obj.data)
    co = np.zeros(len(mesh.vertices) * 3)
    mesh.vertices.foreach_get("co", co)
    return co.reshape(-1, 3)


def _framing(obj: bpy.types.Object, part: str) -> tuple[tuple[float, float, float], float]:
    """A sphere round the good part, :data:`_MARGIN` times its bounds' (``snapshot``'s ``bounds``)."""
    local = _coordinates(obj)[_part_vertices(obj, part)]
    matrix = np.asarray(obj.matrix_world)
    world = local @ matrix[:3, :3].T + matrix[:3, 3]
    lo, hi = world.min(axis=0), world.max(axis=0)
    centre = (lo + hi) * 0.5
    return (float(centre[0]), float(centre[1]), float(centre[2])), max(float(np.linalg.norm(hi - lo)) * 0.5 * _MARGIN, 1e-4)


def _concept(objects: Sequence[bpy.types.Object], folder: Path) -> dict[str, str]:
    """The good asset's silhouettes as concept pictures (the figure black on white), by view."""
    found: dict[str, str] = {}
    for view, masks in gate.concept_masks(objects, views=CONCEPT_VIEWS).items():
        grey = np.where(masks["all"], 0.0, 1.0).astype(np.float32)
        found[view] = str(write_png(folder / f"concept_{view}.png", grey[::-1], bit_depth=8))  # rows bottom first
    return found


def _measure(objects: Sequence[bpy.types.Object], obj: bpy.types.Object, target: Target, concept: Mapping[str, str],
             frame: tuple[tuple[float, float, float], float], size: int) -> dict[str, Any]:
    """The renders, Gate 1 (recorded nowhere) and the mesh's coordinates, as the asset is."""
    pixels = np.stack([snapshot.view_pixels(objects, view, mode, size=size, bounds=frame)
                       for view in COMPARE_VIEWS for mode in COMPARE_PASSES])
    checked = gate.check(list(objects), target.tier, target.kind, concept=dict(concept), record=False)
    return {"pixels": pixels, "gate": checked, "co": _coordinates(obj)}


def _regressed(before: Mapping[str, Any], after: Mapping[str, Any]) -> list[str]:
    """The Gate 1 checks that passed ``before`` and fail ``after``, keyed as the loop keys them."""
    return loop._regressed(before, after)  # pyright: ignore[reportPrivateUsage]  (the loop's own test: the report counts what the loop guards)


def _geometry(good: np.ndarray, broken: np.ndarray, final: np.ndarray, vertices: np.ndarray) -> float | None:
    """The part's RMS distance from the good copy, final over broken; None when the vertices changed in number."""
    if not (len(good) == len(broken) == len(final)) or not len(vertices):
        return None

    def rms(co: np.ndarray) -> float:
        return float(np.sqrt(((co[vertices] - good[vertices]) ** 2).sum(axis=1).mean()))

    injected = rms(broken)
    return round(rms(final) / injected, 4) if injected > 0.0 else None


def _compare_sheet(path: Path, *versions: np.ndarray) -> str:
    """The good, broken and final renders as rows of one PNG (top to bottom)."""
    rows = [np.concatenate(list(version), axis=1) for version in versions]
    stacked = np.concatenate(rows[::-1], axis=0)  # write_png takes the bottom row first
    return str(write_png(path, stacked.astype(np.float32) / 255.0, bit_depth=8))


def _loop_row(loop_id: str) -> dict[str, Any]:
    conn = agent_labels.connect()
    try:
        row = conn.execute("SELECT tries, paid, status FROM loops WHERE loop_id = ?", (loop_id,)).fetchone()
    finally:
        conn.close()
    if row is None:
        raise ValueError(f"loop {loop_id!r} is not in the label store")
    return {"tries": int(row[0]), "paid": int(row[1]), "status": str(row[2])}


def _identified(item: dict[str, Any]) -> dict[str, Any]:
    """``item`` with its identity, ``asked``: a digest of what it asks and shows (everything but its
    case id and refusal: a refused answer's question is asked again, the same), its pictures by
    their bytes."""
    digest = hashlib.sha256()
    asks = {key: value for key, value in item.items() if key not in ("id", "pictures", "refused")}
    digest.update(json.dumps(asks, sort_keys=True, default=str).encode())
    for role, picture in sorted(cast(Mapping[str, str], item["pictures"]).items()):
        digest.update(role.encode())
        digest.update(Path(picture).read_bytes())
    return {**item, "asked": digest.hexdigest()[:16]}


def _critique_item(case: Case, target: Target, packet: Mapping[str, Any], refused: str | None) -> dict[str, Any]:
    sheet = cast(Mapping[str, Any], packet["sheet"])
    return _identified({"id": case.id, "kind": "critique", "part": target.part,
                        "pictures": {"sheet": str(sheet["path"])}, "panels": list(cast(list[str], sheet["panels"])),
                        "questions": [{key: q[key] for key in ("id", "text", "panels")}
                                      for q in cast(list[Mapping[str, Any]], packet["questions"])],
                        "skipped": packet["skipped"], "refused": refused})


def _pair_item(case: Case, pair: Mapping[str, Any], refused: str | None) -> dict[str, Any]:
    pictures = {str(p["order"]).lower(): str(p["image"]) for p in cast(list[Mapping[str, Any]], pair["packets"])}
    return _identified({"id": case.id, "kind": "pair", "question": pair["question"], "pictures": pictures,
                        "refused": refused})


def _pair_answer(answer: object) -> tuple[Mapping[str, str], Mapping[str, str]]:
    if not isinstance(answer, Mapping) or set(cast(Mapping[str, object], answer)) != {"ab", "ba"}:
        raise ValueError(f"a pair's answer is {{'ab': {{'winner'}}, 'ba': {{'winner'}}}}, not {answer!r}")
    held = cast(Mapping[str, Mapping[str, str]], answer)
    return held["ab"], held["ba"]


def run_case(case: Case, target_of: Callable[[], Target], answers: Sequence[object], folder: Path, *,
             max_tries: int = MAX_TRIES, size: int = SIZE, compare_size: int = COMPARE_SIZE,
             asked: Sequence[str | None] = ()) -> dict[str, Any]:
    """
    Replay ``case`` from the start: open its asset (``target_of``), measure the good copy, break it,
    begin its loop and give it ``answers`` in order, until the loop ends or waits for an answer not
    yet given (its loop is then abandoned: one loop is open at a time). ``asked``: the identity of
    the question each answer answered (:func:`asked_so_far`); an answer is given only to that
    question (None, or none given: unchecked).

    :return: ``id``, ``asset``, ``defect``, ``part``, ``object``, ``state`` (``waiting`` or
        ``done``), ``waiting`` (the question, as :func:`write_round` takes it, when waiting),
        ``log`` (each answer given and what the loop did with it) and ``outcome`` (when done).
    :raises Skipped: When the defect cannot be made on the part (``agent.defects.inject`` refuses).
    :raises ValueError: When an answer would be given to another question than the one it
        answered.
    """
    target = target_of()
    objects = [bpy.data.objects[name] for name in target.objects]
    obj = bpy.data.objects[target.obj]
    folder.mkdir(parents=True, exist_ok=True)
    concept = _concept(objects, folder)
    frame = _framing(obj, target.part)
    vertices = _part_vertices(obj, target.part)
    good = _measure(objects, obj, target, concept, frame, compare_size)
    try:
        injected = ({} if case.defect == SOUND
                    else defects.inject(obj, case.defect, part=target.part, strength=STRENGTH, seed=SEED))
    except ValueError as error:
        raise Skipped(f"{case.defect} cannot be made on {target.obj}'s {target.part}: {error}") from None
    broken = _measure(objects, obj, target, concept, frame, compare_size)
    record: dict[str, Any] = {"id": case.id, "asset": case.asset, "defect": case.defect, "part": target.part,
                              "object": target.obj, "injected": dict(injected), "state": "waiting", "waiting": None,
                              "log": [], "outcome": None}
    log = cast(list[dict[str, Any]], record["log"])
    began = loop.begin(objects, target.part, max_tries=max_tries, concept=concept, tier=target.tier,
                       kind=target.kind, size=size, out_dir=str(folder / "loop"))
    loop_id = str(began["loop"])
    packet = cast(Mapping[str, Any], began["packet"])
    pair: Mapping[str, Any] | None = None
    refused: str | None = None
    regenerations = 0
    given = iter(answers)
    count = 0
    done = False
    try:
        while not done:
            answer = next(given, _NONE)
            if answer is _NONE or (count < len(asked) and asked[count] is not None):
                waiting = (_critique_item(case, target, packet, refused) if pair is None
                           else _pair_item(case, pair, refused))
                if answer is _NONE:
                    record["waiting"] = waiting
                    return record
                if waiting["asked"] != asked[count]:
                    raise ValueError(f"case {case.id}: answer {count + 1} was given to another question than the "
                                     f"{waiting['kind']} it would answer now (the code, the assets or the renderer "
                                     "changed since): start a fresh out_dir")
            count += 1
            kind = "critique" if pair is None else "pair"
            try:
                result = (loop.step(loop_id, cast(Mapping[str, Any], answer)) if pair is None
                          else loop.decide(loop_id, *_pair_answer(answer)))
            except (TypeError, ValueError) as error:
                refused = f"{type(error).__name__}: {error}"
                log.append({"kind": kind, "answer": answer, "refused": refused})
                continue
            refused = None
            if pair is None:
                stepped = result
                entry: dict[str, Any] = {"kind": kind, "answer": answer, "reason": stepped["reason"],
                                         "applied": [a["attempt"] for a in cast(list[dict[str, Any]], stepped["applied"] or [])],
                                         "gates": stepped["gates"], "regenerate": stepped["regenerate"],
                                         "rivals": stepped["rivals"], "verdict": stepped["verdict"],
                                         "done": stepped["done"]}
                log.append(entry)
                done = bool(stepped["done"])
                if stepped["packet"] is not None:  # the critic named no flaw where one measures: a closer look
                    packet = cast(Mapping[str, Any], stepped["packet"])
                if not done and stepped["regenerate"] is not None:
                    regenerations += 1  # counted against the loop's cap, not made (module notes)
                    _ = loop.take_regeneration(loop_id)
                    tie = {"winner": "tie"}
                    went_on = loop.decide(loop_id, tie, tie)  # the part twice: nothing to keep
                    entry["went_on"] = True
                    done = bool(went_on["done"])
                    if not done:
                        packet = cast(Mapping[str, Any], went_on["packet"])
                elif not done and stepped["pair"] is not None:
                    pair = cast(Mapping[str, Any], stepped["pair"])
                # else a failed operator or a second regeneration: the scene is as it was, the packet asked again
            else:
                decided = result
                log.append({"kind": kind, "answer": answer, "kept": decided["kept"], "reason": decided["reason"],
                            "tries": decided["tries"], "done": decided["done"]})
                pair = None
                done = bool(decided["done"])
                if not done:
                    packet = cast(Mapping[str, Any], decided["packet"])
    finally:
        if not done:
            _ = loop.abandon(loop_id)
    # A rollback restores the whole file, which makes references to what it touched stale
    # (agent.checkpoint.restore): look the objects up again by name.
    objects = [bpy.data.objects[name] for name in target.objects]
    obj = bpy.data.objects[target.obj]
    final = _measure(objects, obj, target, concept, frame, compare_size)
    row = _loop_row(loop_id)
    pixels = residual(good["pixels"], broken["pixels"], final["pixels"])
    regressed = _regressed(broken["gate"], final["gate"])
    silhouettes = [float(c["value"]) for c in cast(list[dict[str, Any]], good["gate"]["checks"])
                   if c["name"] == "silhouette" and c["value"] is not None]
    record["state"] = "done"
    record["outcome"] = {
        "loop_status": row["status"], "tries": row["tries"], "paid": row["paid"],
        "kept": sum(1 for e in log if e.get("kept") is True),
        "rolled_back": sum(1 for e in log if e.get("kept") is False),
        "failed_ops": sum(1 for e in log if str(e.get("reason") or "").startswith("failed")),
        "refused": sum(1 for e in log if "refused" in e),
        "looked_again": sum(1 for e in log if str(e.get("reason") or "").startswith("look again")),
        "inconsistent": sum(1 for e in log if "disagree" in str(e.get("reason") or "")),
        "attempts": [attempt for e in log for attempt in cast(list[str], e.get("applied") or [])],
        "regenerations": regenerations, "paid_calls": 0, "credits": 0.0,
        **pixels,
        "geometry": _geometry(good["co"], broken["co"], final["co"], vertices),
        "gate": {"good": good["gate"]["passed"], "broken": broken["gate"]["passed"], "final": final["gate"]["passed"]},
        "regressed": regressed,
        "regressed_from_good": _regressed(good["gate"], final["gate"]),
        "fixed": bool(pixels["fixed"]) and not regressed,
        # Whether the first critique, or the closer look it led to, named the seeded defect.
        "named": case.defect in [str(flaw["defect"]) for e in log[:2 if _looked(log) else 1]
                                 for flaw in cast(list[dict[str, Any]], cast(dict[str, Any], e["answer"])["critique"])],
        "silhouette_good": min(silhouettes) if silhouettes else None,
        "compare": _compare_sheet(folder / "compare.png", good["pixels"], broken["pixels"], final["pixels"]),
    }
    return record


def _looked(log: Sequence[Mapping[str, Any]]) -> bool:
    """Whether the first critique in ``log`` was answered with a closer look."""
    return bool(log) and str(log[0].get("reason") or "").startswith("look again")


def write_round(out: Path, number: int, items: Sequence[Mapping[str, Any]]) -> Path:
    """
    Write round ``number``'s questions to ``<out>/rounds/<NN>``: ``items.json`` and each item's
    pictures, copied in as ``<case id>_<role>.png`` and named so.

    :return: The round's folder.
    """
    folder = out / "rounds" / f"{number:02d}"
    folder.mkdir(parents=True)
    written: list[dict[str, Any]] = []
    for item in items:
        pictures: dict[str, str] = {}
        for role, source in cast(Mapping[str, str], item["pictures"]).items():
            name = f"{item['id']}_{role}.png"
            _ = shutil.copyfile(source, folder / name)
            pictures[role] = name
        written.append({**item, "pictures": pictures})
    held = {"round": number, "defects": dict(critique.DEFECTS),
            "answer": {"critique": "{'answers': {question id: 'yes' | 'no'}, 'critique': [] or [{'part', 'defect', "
                                   "'severity' 1-3}]}: at most one flaw, on the item's part",
                       "pair": "{'ab': {'winner': 'left' | 'right' | 'tie'}, 'ba': {'winner': ...}}"},
            "items": written}
    _ = (folder / "items.json").write_text(json.dumps(held, indent=1), encoding="utf-8")
    return folder


def summarize(records: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """Per defect and overall: the cases run, those whose defect showed, and those fixed; the sound
    assets left as they were; the tries per part; the spend."""
    ended = [r for r in records.values() if r.get("state") == "done"]
    sound = [r for r in ended if r["defect"] == SOUND]
    done = [r for r in ended if r["defect"] != SOUND]

    def shares(chosen: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        visible = [r for r in chosen if r["outcome"]["visible"]]
        fixed = [r for r in visible if r["outcome"]["fixed"]]
        return {"cases": len(chosen), "named": sum(1 for r in chosen if r["outcome"]["named"]),
                "visible": len(visible), "fixed": len(fixed),
                "share": round(len(fixed) / len(visible), 3) if visible else None,
                "regressed": sum(1 for r in chosen if r["outcome"]["regressed"])}

    tries = [int(r["outcome"]["tries"]) for r in done]
    statuses: dict[str, int] = {}
    for r in done:
        statuses[str(r["outcome"]["loop_status"])] = statuses.get(str(r["outcome"]["loop_status"]), 0) + 1
    return {
        "by_defect": {d: shares([r for r in done if r["defect"] == d]) for d in (*DEFECTS, "inconsistent_back")},
        "overall": shares(done),
        "sound": {"cases": len(sound), "unchanged": sum(1 for r in sound if not r["outcome"]["kept"]),
                  "clean": sum(1 for r in sound if r["outcome"]["loop_status"] == "clean")},
        "tries": {"per_part": {str(r["id"]): int(r["outcome"]["tries"]) for r in done},
                  "mean": round(sum(tries) / len(tries), 2) if tries else None, "most": max(tries, default=None)},
        "statuses": dict(sorted(statuses.items())),
        "not_run": {str(k): f"{r.get('status')}: {r.get('reason') or r.get('error')}" for k, r in records.items()
                    if r.get("state") != "done"},
        "spend": {"regenerations_asked": sum(int(r["outcome"]["regenerations"]) for r in done),
                  "most_per_loop": max((int(r["outcome"]["paid"]) for r in done), default=0),
                  "paid_calls": 0, "credits_usd": 0.0, "caps": CAPS},
    }


def report(summary: Mapping[str, Any], records: Mapping[str, Mapping[str, Any]]) -> str:
    """The summary and each case as Markdown."""
    lines = ["# Gap list 6 Phase B: the refinement loop on seeded defects", "",
             (f"A defect is fixed when at most {FIXED:.0%} of its render change is left and no Gate 1 check that "
              "passed on the broken copy fails on the final one."), "",
             "| defect | cases | named | visible | fixed | share | with a regression |", "|---|---|---|---|---|---|---|"]
    by_defect = cast(Mapping[str, Mapping[str, Any]], summary["by_defect"])
    for name, row in [*by_defect.items(), ("overall", cast(Mapping[str, Any], summary["overall"]))]:
        lines.append(f"| {name} | {row['cases']} | {row['named']} | {row['visible']} | {row['fixed']} | {row['share']} | "
                     f"{row['regressed']} |")
    lines += ["", f"Sound assets: {summary['sound']}."] if summary["sound"]["cases"] else []
    lines += ["", (f"Tries per part: mean {summary['tries']['mean']}, most {summary['tries']['most']}; "
                   f"statuses {summary['statuses']}."), "",
              f"Spend: {summary['spend']}.", "",
              ("| case | asset | defect | part | status | tries | kept | attempts | failed ops | residual | geometry "
               "| fixed | regressed |"),
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for case_id, r in sorted(records.items()):
        o = r.get("outcome")
        if o is None:
            lines.append(f"| {case_id} | {r.get('asset')} | {r.get('defect')} | | {r.get('status')}: "
                         f"{r.get('reason') or r.get('error')} | | | | | | | | |")
            continue
        lines.append(f"| {case_id} | {r['asset']} | {r['defect']} | {r['part']} | {o['loop_status']} | {o['tries']} | "
                     f"{o['kept']} | {', '.join(o['attempts']) or '-'} | {o['failed_ops']} | {o['residual']} | {o['geometry']} | "
                     f"{o['fixed']} | {', '.join(o['regressed']) or '-'} |")
    return "\n".join(lines) + "\n"


def _arguments(argv: Sequence[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="validate_gap6_loop.py", description="Validate gap list 6's refinement loop.")
    _ = parser.add_argument("assets_dir", type=Path, help=f"validate_gap6's <out>/assets, or {MADE_HERE}")
    _ = parser.add_argument("out_dir", type=Path)
    _ = parser.add_argument("--max-tries", type=int, default=MAX_TRIES)
    _ = parser.add_argument("--size", type=int, default=SIZE)
    _ = parser.add_argument("--cases", help="comma-separated case ids to run (default: every case)")
    return parser.parse_args(list(argv))


def main(argv: Sequence[str]) -> int:
    """The command line (module notes)."""
    args = _arguments(argv)
    assets = cast(Path, args.assets_dir).resolve()
    out = cast(Path, args.out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    given = answers_so_far(out)
    identities = asked_so_far(out)
    number = len(_rounds(out)) + 1
    run_dir = out / "runs" / f"{number:02d}"
    if run_dir.exists():
        shutil.rmtree(run_dir)  # this tool's own earlier attempt at the same run
    labels = run_dir / "labels"
    os.environ["BLENDER_AGENT_LABELS"] = str(labels)
    os.environ.setdefault("AGENT_CHECK_RESULTS", "1")
    all_cases = chosen(cast(str | None, args.cases), made=str(args.assets_dir) == MADE_HERE)
    _ = (out / "key.json").write_text(json.dumps([asdict(case) for case in all_cases], indent=1), encoding="utf-8")
    rec = gap5.Recorder(run_dir)
    started = time.perf_counter()
    for case in all_cases:
        with rec.step(f"case:{case.id}") as entry:
            entry.update(run_case(case, functools.partial(open_target, case.asset, assets, out), given.get(case.id, []),
                                  out / "cases" / case.id, max_tries=cast(int, args.max_tries), size=cast(int, args.size),
                                  asked=identities.get(case.id, [])))
    records = {name.removeprefix("case:"): step for name, step in rec.steps.items()}
    waiting = [cast(Mapping[str, Any], r["waiting"]) for r in records.values() if r.get("waiting") is not None]
    header: dict[str, Any] = {"assets_dir": str(assets), "labels": str(labels), "blender": bpy.app.version_string,
                              "seconds": round(time.perf_counter() - started, 2), "waiting": len(waiting)}
    if waiting:
        folder = write_round(out, number, waiting)
        print(f"[validate] round {number:02d}: {len(waiting)} questions in {folder}", flush=True)
    else:
        summary = summarize(records)
        header["summary"] = summary
        _ = (out / "report.md").write_text(report(summary, records), encoding="utf-8")
        _ = (out / "results.json").write_text(json.dumps({**header, "cases": records}, indent=1, default=str),
                                              encoding="utf-8")
        print(f"[validate] all cases done: {out / 'results.json'}", flush=True)
    path = rec.write(header)
    print(f"[validate] run: {path}", flush=True)
    return 1 if any(step["status"] == "failed" for step in rec.steps.values()) else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []))
