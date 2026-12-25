# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Validate the sixth gap list's hero core (Phase C): a hero made from Lyra's front concept with
``agent.hero``, dressed, polished part by part through the refinement loop, with one part
regenerated from a paid image-to-3D call (``agent.regen``). Records the silhouette IoU per view,
heads_tall, each loop's outcome and the regeneration, and writes the defect benchmark's asset
list for ``bench_defects.py``.

Usage::

    blender -b --factory-startup --python-exit-code 1 --python tools/agent/validate_gap6_hero.py -- \\
        <concept.png> <out_dir> [--height 1.6] [--budget 300] [--size 192] [--max-tries 3]

``concept.png`` is Lyra's front concept (a scratch copy), read and never written. Each run goes
as far as the answers given so far allow and asks the rest in a round, as
``validate_gap6_loop.py`` does (``<out_dir>/rounds/<NN>``: ``items.json`` and the pictures; the
agent writes ``answers.json`` there, ``{item id: answer}``):

1. **fit**: ``hero.base_character`` at ``--height``, its sliders built and fitted to the concept's
   front (``hero.fit.to_concept``) on :data:`KEYS`, held straight on (``yaw_range`` 0: the sheet
   is drawn without a turn), with the regions the agent marked on the concept (:data:`REGIONS`)
   and the silhouette cut to the body (:func:`fit_mask`, kept as ``fit_mask.png``). Each of the best sets is drawn beside the concept, and the agent
   judges them in a round robin (``critique.tournament_packets``; items ``t<i>_<j>``, answered
   ``{"ab": {"winner"}, "ba": {"winner"}}``). Kept as ``fit.blend`` and ``fit.json``.
2. **dress**: the round robin's winner (``critique.rank``) set and measured (``hero.measure``),
   then dressed (``hero.outfit.fit`` with :func:`outfit_spec`) and tagged as one asset. Kept as
   ``dressed.blend`` and ``dress.json``.
3. **polish**: a loop (``agent.loop``) on each part of :data:`POLISH` in turn, each on the scene
   the one before left, with the concept's front as its concept. Every run replays them from
   ``dressed.blend`` with the answers given (item: the part, answered as ``loop.step`` or
   ``loop.decide`` take it). A regeneration a loop asks for is cut from the concept
   (``regen.request``: ``regen/<part>.png``) and asked as item ``regen_<part>``: the agent
   reserves the call (``agent_spend_reserve``, tier 1, the asset, the part and the loop), makes it,
   saves the mesh, records it (``agent_spend_result``) and answers ``{"mesh": path, ...}`` (the
   rest is kept as the record). The next run takes the mesh in (``regen.integrate``) and the loop
   judges it as a pair against the part as it was (``loop.take_regeneration``; item: the part,
   answered as ``loop.decide`` takes it).
4. **report**: Gate 1 and the measures of the fitted, dressed and final hero, ``final.blend``,
   ``bench_assets.json`` (the final hero's :data:`BENCH_PARTS`, for ``bench_defects.py``),
   ``results.json`` and ``report.md``. The spend ledger's status (``agent_spend_status``, saved by
   the agent as ``spend_status.json``) and the benchmark's ``bench/bench_defects.json`` are taken
   in when they are there.

Each run's label store is ``<out_dir>/runs/<NN>/labels``, made fresh, so the loops replay the same.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, cast

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

# validate_gap5 puts this checkout's scripts/modules first on sys.path as it is imported, so it
# comes before every import of the package: the package validated is the one beside this script.
import bmesh
import bpy
import numpy as np
import numpy.typing as npt
import validate_gap5 as gap5  # pyright: ignore[reportImplicitRelativeImport]
import validate_gap6_loop as gap6_loop  # pyright: ignore[reportImplicitRelativeImport]
from agent import critique, gate, hero, image, loop, parts, reference, regen, snapshot

NAME = "Lyra"
HEIGHT = 1.6
TIER, KIND = "T1", "character"
#: The sliders fitted: the proportions the concept shows through her clothes. Waist, hips and the
#: legs' girth are left out: the skirt, the sleeves and the hair hide them, and the silhouette
#: would fit the body to the clothes.
KEYS: tuple[str, ...] = ("head_size", "neck_length", "shoulder_width", "torso_length", "arm_length", "hand_size",
                         "leg_length", "eye_size")
#: The regions the agent marked on ``concept_lyra_front.png`` (848 x 1264 pixels): boxes
#: ``[left, top, right, bottom]``, top row first; her left is on the picture's right. Only what
#: shows: the hair hides her skull and ears, so the face is pinned by the eyes, nose and mouth,
#: and the body by the hands. Not the feet: she stands with them apart, about 60 pixels a side
#: wider than the base's stance, which no slider changes.
REGIONS: dict[str, list[int]] = {
    "eyes": [377, 178, 472, 199],
    "nose": [409, 188, 442, 214],
    "mouth": [411, 225, 440, 233],
    "hand_R": [126, 576, 200, 673],
    "hand_L": [649, 576, 726, 674],
}
#: The concept's silhouette as the fit takes it, the agent's cut: rows above HEAD_TOP hold only
#: the hair and its ornaments (her skull's top, under the hair, is near y 79: the base's crown is
#: 1.62 eye-to-chin heights above the eyes, 67 pixels on the sheet; the hair's top is at 77), and
#: only what is mirrored about AXIS (her face's middle, the eyes' centre) is kept, so the twin
#: tails and the skirt's sway on one side do not pull the body over.
HEAD_TOP = 75
AXIS = 424.5
BUDGET = 300
TOP_K = 4
#: The parts polished, in order: on the body, the garments and the hair. The face, not the head:
#: the hair covers the skull, and the face is what the critic looks at.
POLISH: tuple[str, ...] = ("face", "torso", "foot_L", "skirt", "hair_back")
#: The final hero's parts the defect benchmark breaks.
BENCH_PARTS: tuple[str, ...] = ("head", "torso", "skirt")
MAX_TRIES = 3
SIZE = 192
#: Pixels a side of the round robin's renders.
PICTURE = 512
PAIR_QUESTION = ("Which body, on the right of each half, matches the concept beside it better in its proportions: "
                 "head size, neck, shoulders, torso, arm, hand and leg length, and the eyes? Ignore the hair and "
                 "the clothes: the body is not dressed yet.")
_NONE = object()


# ---------------------------------------------------------------------------------------------
# Answers


def _answer_pair(answer: object) -> tuple[Mapping[str, str], Mapping[str, str]]:
    return gap6_loop._pair_answer(answer)  # pyright: ignore[reportPrivateUsage]  (the same answer shape as Phase B's rounds)


def tournament_answers(packets: Sequence[Mapping[str, Any]], given: Mapping[str, Sequence[object]]
                       ) -> list[list[Mapping[str, str]]] | None:
    """Each pair's last answer as ``critique.rank`` takes them, or None while any pair is unanswered."""
    found: list[list[Mapping[str, str]]] = []
    for index in range(len(packets)):
        answers = given.get(pair_id(packets, index), [])
        if not answers:
            return None
        ab, ba = _answer_pair(answers[-1])
        found.append([ab, ba])
    return found


def pair_id(packets: Sequence[Mapping[str, Any]], index: int) -> str:
    """The item id of round-robin pair ``index``: ``t<i>_<j>`` from its folder name."""
    return "t" + Path(str(packets[index]["path"])).parent.name


# ---------------------------------------------------------------------------------------------
# Pictures


def _scaled(pixels: np.ndarray, side: int) -> np.ndarray:
    """``pixels`` (top row first) padded to a square of its background's grey and scaled to ``side``."""
    height, width = pixels.shape[:2]
    edge = max(height, width)
    corner = pixels[0, 0]
    square = np.empty((edge, edge, 4), dtype=np.float32)
    square[...] = corner
    top, left = (edge - height) // 2, (edge - width) // 2
    square[top:top + height, left:left + width] = pixels[..., :4]
    picture = image.to_blender(square, "_validate_scaled", origin="TOP")
    try:
        picture.scale(side, side)
        return image.read(picture, origin="TOP")
    finally:
        bpy.data.images.remove(picture)


def render_front(objects: Sequence[bpy.types.Object], side: int) -> np.ndarray:
    """The objects' front, TOON shaded, top row first, 0 to 1."""
    pixels = snapshot.view_pixels(list(objects), "front", "TOON", size=side)
    return (pixels[::-1].astype(np.float32) / 255.0)


def candidate_picture(concept: np.ndarray, objects: Sequence[bpy.types.Object], label: str, path: Path) -> str:
    """The concept and the hero's front side by side, written to ``path``."""
    sheet = image.grid([concept, render_front(objects, PICTURE)], columns=2, origin="TOP",
                       labels=["concept", label])
    return str(image.write(path, sheet, origin="TOP"))


# ---------------------------------------------------------------------------------------------
# The hero


def _evaluated(obj: bpy.types.Object) -> np.ndarray:
    """The mesh's points as shaped (sliders and all), in world space."""
    depsgraph = bpy.context.evaluated_depsgraph_get()
    shaped = obj.evaluated_get(depsgraph)
    mesh = shaped.to_mesh()
    assert mesh is not None
    try:
        co = np.zeros(len(mesh.vertices) * 3)
        mesh.vertices.foreach_get("co", co)
    finally:
        shaped.to_mesh_clear()
    matrix = np.asarray(obj.matrix_world)
    return co.reshape(-1, 3) @ matrix[:3, :3].T + matrix[:3, 3]


def landmarks(obj: bpy.types.Object) -> dict[str, np.ndarray]:
    """The hero's landmarks as shaped, in world space."""
    marks = cast(Mapping[str, int], obj["agent_landmarks"])
    co = _evaluated(obj)
    return {str(name): co[int(index)] for name, index in marks.items()}


def hair_guides(marks: Mapping[str, np.ndarray]) -> list[list[list[float]]]:
    """
    Guides for Lyra's hair: bangs to the brows, side locks to the chest, the back to the shoulder
    blades and two twin tails from high on the back of the head to the hips.
    """
    centre = (marks["ear_top_L"] + marks["ear_top_R"]) / 2.0
    radius = float(np.linalg.norm(marks["crown"] - centre))
    brow = float((marks["eye_top_L"][2] + marks["eye_top_R"][2]) / 2.0) + 0.02
    chest = float((marks["chest_L"][2] + marks["chest_R"][2]) / 2.0)
    shoulder = float((marks["shoulder_L"][2] + marks["shoulder_R"][2]) / 2.0)
    hip = float((marks["hip_L"][2] + marks["hip_R"][2]) / 2.0)
    lines: list[list[list[float]]] = []

    def strand(angle: float, lift: float, end_z: float, out: float, steps: int = 6) -> list[list[float]]:
        # +X is her left, -Y her front: angle 0 is her front.
        direction = np.array([math.sin(angle), -math.cos(angle), 0.0])
        rise = math.radians(lift)
        root = centre + radius * (direction * math.cos(rise) + np.array([0.0, 0.0, math.sin(rise)]))
        points = []
        for k in range(steps):
            t = k / (steps - 1)
            flare = direction * (0.01 + out * math.sin(math.pi * min(t * 1.5, 1.0) / 2.0))
            z = float(root[2]) + (end_z - float(root[2])) * t
            points.append([float(root[0] + flare[0]), float(root[1] + flare[1]), z])
        return points

    for k in range(5):  # bangs
        lines.append(strand(math.radians(-36 + 18 * k), 55.0, brow, 0.03, 4))
    for side in (-1.0, 1.0):  # side locks
        for k in range(3):
            lines.append(strand(side * math.radians(65 + 20 * k), 40.0, chest, 0.04))
    for k in range(7):  # back
        lines.append(strand(math.radians(130 + 16.6 * k), 35.0, shoulder - 0.12, 0.05))
    for side in (-1.0, 1.0):  # twin tails
        for k in range(4):
            lines.append(strand(side * math.radians(112 + 8 * k), 62.0 - 4 * k, hip, 0.12 + 0.02 * k, 8))
    return lines


def make_pouch(marks: Mapping[str, np.ndarray]) -> str:
    """A belt pouch on her left hip, as the concept has it: a bevelled box the agent made."""
    mesh = bpy.data.meshes.new("Pouch")
    bm = bmesh.new()
    try:
        _ = bmesh.ops.create_cube(bm, size=1.0)
        bmesh.ops.scale(bm, vec=(0.05, 0.03, 0.07), verts=list(bm.verts))
        _ = bmesh.ops.bevel(bm, geom=list(bm.edges), offset=0.006, segments=2, affect='EDGES')
        bm.to_mesh(mesh)
    finally:
        bm.free()
    obj = bpy.data.objects.new("Pouch", mesh)
    cast(bpy.types.Scene, bpy.context.scene).collection.objects.link(obj)
    hip, waist = marks["hip_L"], marks["waist_L"]
    obj.location = (float(hip[0]) + 0.01, float(hip[1]) - 0.06, float(waist[2]) - 0.08)
    return obj.name


def outfit_spec(body: bpy.types.Object) -> dict[str, Any]:
    """Lyra's outfit from her concept: hair, a top, a short flared skirt, a belt, a bow and a pouch."""
    marks = landmarks(body)
    waist = float((marks["waist_L"][2] + marks["waist_R"][2]) / 2.0)
    knee = float((marks["knee_L"][2] + marks["knee_R"][2]) / 2.0)
    front = float(min(marks["chest_L"][1], marks["chest_R"][1]))
    neck = marks["neck_front"]
    return {
        "hair": {"guides": hair_guides(marks), "kind": "CLUMP", "width": 0.045, "thickness": 0.4},
        "garments": [{"template": "top"},
                     {"template": "skirt", "length": round(0.6 * (waist - knee), 4), "flare": 0.6}],
        "details": [{"generator": "belt", "on": "Skirt"},
                    {"generator": "bow", "location": (0.0, float(neck[1]) - 0.03, float(neck[2]) - 0.04)},
                    {"generator": "buttons", "on": "Top",
                     "points": [(0.0, front - 0.02, waist + 0.08 + 0.05 * k) for k in range(3)]}],
        "accessories": [{"object": make_pouch(marks), "part": "pouch"}],
    }


def hero_objects(body: bpy.types.Object) -> list[bpy.types.Object]:
    """The hero's meshes: the body and everything bound to its rig."""
    rig = body.parent
    found = [body]
    if rig is not None:
        found += sorted((o for o in rig.children_recursive if o.type == 'MESH' and o is not body), key=lambda o: o.name)
    return found


def measures(body: bpy.types.Object, objects: Sequence[bpy.types.Object], concept: str, height: float
             ) -> dict[str, Any]:
    """
    Gate 1 against the concept's front (recorded nowhere), its silhouette IoU per view, the
    IoU ``reference.align`` finds (at its turn, and held straight on) and the measures.
    """
    checked = gate.check(list(objects), TIER, KIND, concept={"front": concept}, character_height=height,
                         record=False)
    silhouettes = {str(c["view"]): c["value"] for c in cast(list[dict[str, Any]], checked["checks"])
                   if c["name"] == "silhouette" and c["region"] == "all"}
    aligned = reference.align(list(objects), concept, "front", origin="TOP")
    straight = reference.align(list(objects), concept, "front", yaw_range=0.0, steps=1, origin="TOP")
    return {"gate": {"passed": checked["passed"],
                     "failed": [c["name"] for c in cast(list[dict[str, Any]], checked["checks"]) if c.get("passed") is False],
                     "checks": checked["checks"]},
            "silhouette_iou": silhouettes,
            "aligned_iou": {"front": float(aligned["iou"]), "front_yaw": float(aligned["yaw"]),
                            "front_straight": float(straight["iou"])},
            "measure": dict(hero.measure(body))}


# ---------------------------------------------------------------------------------------------
# Stages


def _open(path: Path) -> None:
    _ = bpy.ops.wm.open_mainfile(filepath=str(path))


def _save(path: Path) -> None:
    _ = bpy.ops.wm.save_as_mainfile(filepath=str(path), copy=True)


def fit_mask(concept: str) -> npt.NDArray[np.bool_]:
    """The concept's front silhouette (as ``gate.check`` reads it) cut for the fit: :data:`HEAD_TOP`, :data:`AXIS`."""
    read = gate._concepts({"front": concept}, "TOP")  # pyright: ignore[reportPrivateUsage]  (gate.check's silhouette, read as gate reads it)
    mask = np.array(read["front"]["all"], dtype=bool)
    mask[:HEAD_TOP] = False
    columns = np.arange(mask.shape[1])
    mirror = np.clip(np.round(2.0 * AXIS - columns).astype(int), 0, mask.shape[1] - 1)
    return mask & mask[:, mirror]


def stage_fit(concept: str, out: Path, height: float, budget: int) -> dict[str, Any]:
    """Build and fit the hero; draw the best sets; their round robin's packets (module notes)."""
    _ = bpy.ops.wm.read_factory_settings(use_empty=True)
    built = dict(hero.base_character(name=NAME, height=height))
    body = bpy.data.objects[str(built["mesh"])]
    built_keys = dict(hero.sliders.build(body))
    cut = fit_mask(concept)
    out.mkdir(parents=True, exist_ok=True)
    image.write(str(out / "fit_mask.png"), np.repeat(cut[..., None].astype(np.float32), 3, axis=2), origin="TOP")
    started = time.perf_counter()
    found = dict(hero.fit.to_concept(body, {"front": cut}, views=("front",), regions={"front": REGIONS},
                                     keys=list(KEYS), budget=budget, top_k=TOP_K, origin="TOP", yaw_range=0.0))
    seconds = time.perf_counter() - started
    neutral = dict(hero.sliders.get(body))
    picture = _scaled(image.read(concept, origin="TOP"), PICTURE)
    folder = out / "candidates"
    folder.mkdir(parents=True, exist_ok=True)
    pictures: list[str] = []
    for index, candidate in enumerate(cast(list[Mapping[str, Any]], found["candidates"])):
        _ = hero.sliders.set(body, cast(Mapping[str, float], candidate["values"]))
        pictures.append(candidate_picture(picture, [body], f"candidate {index}", folder / f"candidate_{index}.png"))
    _ = hero.sliders.set(body, neutral)
    neutral_picture = candidate_picture(picture, [body], "neutral", folder / "neutral.png")
    packets = critique.tournament_packets(pictures, question=PAIR_QUESTION, out_dir=str(out / "tournament"))
    _save(out / "fit.blend")
    record = {"built": built, "sliders": {k: v for k, v in built_keys.items() if k != "keys"}, "fit": found,
              "fit_seconds": round(seconds, 2), "neutral_values": neutral, "pictures": pictures,
              "neutral_picture": neutral_picture, "packets": packets,
              "neutral_measure": measures(body, [body], concept, height)}
    _ = (out / "fit.json").write_text(json.dumps(record, indent=1, default=str), encoding="utf-8")
    return record


def stage_dress(fitted: Mapping[str, Any], winner: Mapping[str, float], concept: str, out: Path,
                height: float) -> dict[str, Any]:
    """Set the winner, measure it, dress it and tag it as one asset (module notes)."""
    _open(out / "fit.blend")
    body = bpy.data.objects[str(cast(Mapping[str, Any], fitted["built"])["mesh"])]
    applied = dict(hero.sliders.set(body, winner))
    fitted_measure = measures(body, [body], concept, height)
    started = time.perf_counter()
    dressed = dict(hero.outfit.fit(body, outfit_spec(body)))
    seconds = time.perf_counter() - started
    objects = hero_objects(body)
    asset = gate.tag_asset(objects, tier=TIER, kind=KIND)
    record = {"winner": dict(winner), "applied": applied, "fitted": fitted_measure, "outfit": dressed,
              "outfit_seconds": round(seconds, 2), "objects": [o.name for o in objects], "asset": asset,
              "parts": {o.name: sorted(set(parts.names(o).values())) for o in objects},
              "dressed": measures(body, objects, concept, height)}
    _save(out / "dressed.blend")
    _ = (out / "dress.json").write_text(json.dumps(record, indent=1, default=str), encoding="utf-8")
    return record


def _holder(objects: Sequence[bpy.types.Object], part: str) -> bpy.types.Object | None:
    return next((o for o in objects if o.type == 'MESH' and part in parts.names(o).values()), None)


def _critique_item(part: str, packet: Mapping[str, Any], refused: str | None) -> dict[str, Any]:
    sheet = cast(Mapping[str, Any], packet["sheet"])
    return {"id": part, "kind": "critique", "part": part, "pictures": {"sheet": str(sheet["path"])},
            "panels": list(cast(list[str], sheet["panels"])),
            "questions": [{key: q[key] for key in ("id", "text", "panels")}
                          for q in cast(list[Mapping[str, Any]], packet["questions"])],
            "skipped": packet["skipped"], "refused": refused}


def _pair_item(item: str, pair: Mapping[str, Any], refused: str | None) -> dict[str, Any]:
    pictures = {str(p["order"]).lower(): str(p["image"]) for p in cast(list[Mapping[str, Any]], pair["packets"])}
    return {"id": item, "kind": "pair", "question": pair["question"], "pictures": pictures, "refused": refused}


def run_loop(part: str, objects: Sequence[bpy.types.Object], answers: Sequence[object],
             generated: Sequence[object], concept: str, out: Path, asset: str, *, max_tries: int, size: int
             ) -> dict[str, Any]:
    """
    Replay the loop on ``part`` with ``answers`` (and, for its regeneration, ``generated``: the
    agent's answers to ``regen_<part>``) until it ends or waits (module notes).

    :return: ``part``, ``state`` (``waiting`` or ``done``), ``waiting`` (the question), ``log``,
        ``regeneration`` (the crop, the agent's record and what ``integrate`` returned) and
        ``outcome`` (when done).
    """
    folder = out / "loops" / part
    folder.mkdir(parents=True, exist_ok=True)
    # By name each time: a try rolled back within the loop restores the file, and every object is
    # a new one after it.
    called = [o.name for o in objects]

    def current() -> list[bpy.types.Object]:
        return [bpy.data.objects[name] for name in called]

    holder = _holder(objects, part)
    record: dict[str, Any] = {"part": part, "object": None if holder is None else holder.name, "state": "waiting",
                              "waiting": None, "log": [], "regeneration": None, "outcome": None}
    if holder is None:
        raise gap5.Skipped(f"no hero mesh has part {part!r}")
    log = cast(list[dict[str, Any]], record["log"])
    began = loop.begin(current(), part, max_tries=max_tries, concept={"front": concept}, tier=TIER, kind=KIND,
                       size=size, out_dir=str(folder / "loop"))
    loop_id = str(began["loop"])
    record["loop"] = loop_id
    packet = cast(Mapping[str, Any], began["packet"])
    pair: Mapping[str, Any] | None = None
    refused: str | None = None
    given = iter(answers)
    done = False
    try:
        while not done:
            answer = next(given, _NONE)
            if answer is _NONE:
                record["waiting"] = _critique_item(part, packet, refused) if pair is None else _pair_item(part, pair, refused)
                return record
            kind = "critique" if pair is None else "pair"
            try:
                result = (loop.step(loop_id, cast(Mapping[str, Any], answer)) if pair is None
                          else loop.decide(loop_id, *_answer_pair(answer)))
            except (TypeError, ValueError) as error:
                refused = f"{type(error).__name__}: {error}"
                log.append({"kind": kind, "answer": answer, "refused": refused})
                continue
            refused = None
            if pair is None:
                entry: dict[str, Any] = {"kind": kind, "answer": answer, "reason": result["reason"],
                                         "applied": [a["attempt"] for a in cast(list[dict[str, Any]], result["applied"] or [])],
                                         "gates": result["gates"], "regenerate": result["regenerate"],
                                         "rivals": result["rivals"], "verdict": result["verdict"],
                                         "done": result["done"]}
                log.append(entry)
                done = bool(result["done"])
                if result["packet"] is not None:  # the critic named no flaw where one measures: a closer look
                    packet = cast(Mapping[str, Any], result["packet"])
                if not done and result["regenerate"] is not None:
                    asked = cast(Mapping[str, Any], result["regenerate"])
                    target = str(asked["part"])
                    crop = dict(regen.request(current(), target, concept, view="front", yaw_range=0.0,
                                              out=str(out / "regen" / f"{target}.png")))
                    made = list(generated)
                    record["regeneration"] = {"part": target, "loop": loop_id, "asset": asset, "request": crop,
                                              "agent": made[-1] if made else None, "integrated": None}
                    if not made:
                        record["waiting"] = {"id": f"regen_{target}", "kind": "regen", "part": target,
                                             "pictures": {"crop": str(crop["crop"])}, "loop": loop_id, "asset": asset,
                                             "tier": crop["tier"], "framing": crop["framing"], "bbox": crop["bbox"],
                                             "refused": None}
                        return record
                    mesh_path = str(cast(Mapping[str, Any], made[-1])["mesh"])
                    owner = _holder(current(), target)
                    assert owner is not None
                    try:
                        integrated = dict(regen.integrate(owner, target, mesh_path,
                                                          out_dir=str(out / "regen" / "textures")))
                    except Exception as error:  # noqa: BLE001 (a failed integration is the finding; the scene is restored)
                        integrated = {"error": f"{type(error).__name__}: {error}"}
                    cast(dict[str, Any], record["regeneration"])["integrated"] = integrated
                    pair = cast(Mapping[str, Any], loop.take_regeneration(loop_id)["pair"])
                    entry["taken"] = True
                elif not done and result["pair"] is not None:
                    pair = cast(Mapping[str, Any], result["pair"])
            else:
                log.append({"kind": kind, "answer": answer, "kept": result["kept"], "reason": result["reason"],
                            "tries": result["tries"], "done": result["done"]})
                pair = None
                done = bool(result["done"])
                if not done:
                    packet = cast(Mapping[str, Any], result["packet"])
    finally:
        if not done:
            _ = loop.abandon(loop_id)
    row = gap6_loop._loop_row(loop_id)  # pyright: ignore[reportPrivateUsage]  (Phase B's read of the label store)
    record["state"] = "done"
    record["outcome"] = {
        "loop_status": row["status"], "tries": row["tries"], "paid": row["paid"],
        "kept": sum(1 for e in log if e.get("kept") is True),
        "rolled_back": sum(1 for e in log if e.get("kept") is False),
        "failed_ops": sum(1 for e in log if str(e.get("reason") or "").startswith("failed")),
        "refused": sum(1 for e in log if "refused" in e),
        "attempts": [attempt for e in log for attempt in cast(list[str], e.get("applied") or [])],
        "regenerated": record["regeneration"] is not None,
    }
    return record


# ---------------------------------------------------------------------------------------------
# Report


def summarize(fitted: Mapping[str, Any], dressed: Mapping[str, Any], loops: Mapping[str, Mapping[str, Any]],
              final: Mapping[str, Any], spend: Mapping[str, Any] | None) -> dict[str, Any]:
    """The numbers the report gives."""
    fit = cast(Mapping[str, Any], fitted["fit"])
    return {
        "fit_iou": fit["iou"], "fit_region_iou": fit["region_iou"],
        "neutral": cast(Mapping[str, Any], fitted["neutral_measure"])["silhouette_iou"],
        "fitted": cast(Mapping[str, Any], dressed["fitted"])["silhouette_iou"],
        "dressed": cast(Mapping[str, Any], dressed["dressed"])["silhouette_iou"],
        "final": final["silhouette_iou"],
        "heads_tall": cast(Mapping[str, Any], final["measure"])["heads_tall"],
        "loops": {part: cast(Mapping[str, Any] | None, r.get("outcome")) for part, r in loops.items()},
        "regenerations": [r["regeneration"] for r in loops.values() if r.get("regeneration") is not None],
        "spend": spend,
    }


def report(summary: Mapping[str, Any], bench: Mapping[str, Any] | None) -> str:
    """``report.md``: the summary as tables."""
    lines = ["# Phase C validation: Lyra's hero", "",
             "| Stage | Front silhouette IoU |", "|---|---|"]
    for stage in ("neutral", "fitted", "dressed", "final"):
        values = cast(Mapping[str, Any], summary[stage])
        lines.append(f"| {stage} | {', '.join(f'{k} {v:.3f}' for k, v in values.items() if v is not None)} |")
    lines += ["", f"heads_tall: {summary['heads_tall']:.2f}", "", "| Part | Status | Tries | Kept | Rolled back | Attempts |",
              "|---|---|---|---|---|---|"]
    for part, outcome in cast(Mapping[str, Mapping[str, Any] | None], summary["loops"]).items():
        if outcome is None:
            lines.append(f"| {part} | not run | | | | |")
            continue
        lines.append(f"| {part} | {outcome['loop_status']} | {outcome['tries']} | {outcome['kept']} | "
                     f"{outcome['rolled_back']} | {', '.join(cast(list[str], outcome['attempts'])) or '-'} |")
    if bench is not None:
        lines += ["", "The defect benchmark: see bench/bench_defects.md."]
    return "\n".join(lines) + "\n"


def _arguments(argv: Sequence[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="validate_gap6_hero.py", description="Validate gap list 6's hero core.")
    _ = parser.add_argument("concept", type=Path, help="Lyra's front concept (a scratch copy)")
    _ = parser.add_argument("out_dir", type=Path)
    _ = parser.add_argument("--height", type=float, default=HEIGHT)
    _ = parser.add_argument("--budget", type=int, default=BUDGET)
    _ = parser.add_argument("--size", type=int, default=SIZE)
    _ = parser.add_argument("--max-tries", type=int, default=MAX_TRIES)
    return parser.parse_args(list(argv))


def main(argv: Sequence[str]) -> int:
    """The command line (module notes)."""
    args = _arguments(argv)
    concept = str(cast(Path, args.concept).resolve())
    out = cast(Path, args.out_dir).resolve()
    height = cast(float, args.height)
    out.mkdir(parents=True, exist_ok=True)
    given = gap6_loop.answers_so_far(out)
    number = len(gap6_loop._rounds(out)) + 1  # pyright: ignore[reportPrivateUsage]  (Phase B's rounds)
    run_dir = out / "runs" / f"{number:02d}"
    if run_dir.exists():
        shutil.rmtree(run_dir)  # this tool's own earlier attempt at the same run
    os.environ["BLENDER_AGENT_LABELS"] = str(run_dir / "labels")
    os.environ.setdefault("AGENT_CHECK_RESULTS", "1")
    rec = gap5.Recorder(run_dir)
    header: dict[str, Any] = {"concept": concept, "blender": bpy.app.version_string}
    waiting: list[Mapping[str, Any]] = []
    held: list[dict[str, Any]] = []  # the fit, when its step succeeded
    with rec.step("fit") as entry:
        if (out / "fit.json").is_file() and (out / "fit.blend").is_file():
            held.append(cast(dict[str, Any], json.loads((out / "fit.json").read_text(encoding="utf-8"))))
        else:
            held.append(stage_fit(concept, out, height, cast(int, args.budget)))
        entry.update(iou=cast(Mapping[str, Any], held[0]["fit"])["iou"])
    if not held:
        _ = rec.write(header)
        return 1
    fitted = held[0]
    packets = cast(list[Mapping[str, Any]], fitted["packets"])
    ranked = tournament_answers(packets, given)
    if ranked is None:
        waiting = [_pair_item(pair_id(packets, i), packets[i], None)
                   for i in range(len(packets)) if not given.get(pair_id(packets, i))]
    dressed: dict[str, Any] | None = None
    if ranked is not None:
        with rec.step("dress") as entry:
            ranking = dict(critique.rank(packets, ranked))
            pictures = cast(list[str], fitted["pictures"])
            best = pictures.index(str(cast(list[str], ranking["ranking"])[0]))
            winner = cast(Mapping[str, float], cast(list[Mapping[str, Any]], cast(Mapping[str, Any], fitted["fit"])
                                                                                ["candidates"])[best]["values"])
            done = out / "dress.json"
            if done.is_file() and (out / "dressed.blend").is_file() and \
                    json.loads(done.read_text(encoding="utf-8")).get("winner") == dict(winner):
                dressed = cast(dict[str, Any], json.loads(done.read_text(encoding="utf-8")))
            else:
                dressed = stage_dress(fitted, winner, concept, out, height)
            dressed["ranking"] = ranking
            dressed["winner_index"] = best
            entry.update(winner=best, ranking=ranking)
    loops: dict[str, dict[str, Any]] = {}
    if dressed is not None:
        _open(out / "dressed.blend")
        for part in POLISH:
            # By name each time: a loop's rollback restores the file, and an object it changed is
            # a new one after.
            objects = [bpy.data.objects[name] for name in cast(list[str], dressed["objects"])]
            with rec.step(f"loop:{part}") as entry:
                record = run_loop(part, objects, given.get(part, []), given.get(f"regen_{part}", []), concept, out,
                                  str(dressed["asset"]), max_tries=cast(int, args.max_tries),
                                  size=cast(int, args.size))
                entry.update(record)
                loops[part] = record
            if loops.get(part, {}).get("waiting") is not None:
                waiting.append(cast(Mapping[str, Any], loops[part]["waiting"]))
                break  # each loop goes on from the scene the one before left
    if waiting:
        folder = gap6_loop.write_round(out, number, waiting)
        print(f"[validate] round {number:02d}: {len(waiting)} questions in {folder}", flush=True)
    elif dressed is not None:
        with rec.step("report") as entry:
            body = bpy.data.objects[str(cast(Mapping[str, Any], fitted["built"])["mesh"])]
            objects = hero_objects(body)
            final = measures(body, objects, concept, height)
            _save(out / "final.blend")
            bench = {"assets": [{"blend": str(out / "final.blend"), "tier": TIER, "kind": KIND,
                                 "objects": [o.name for o in objects], "inject": {"object": holder.name, "part": part},
                                 "text": "an anime girl hero in a jacket, skirt and boots, with long twin-tailed hair"}
                                for part in BENCH_PARTS if (holder := _holder(objects, part)) is not None]}
            _ = (out / "bench_assets.json").write_text(json.dumps(bench, indent=1), encoding="utf-8")
            spend_file = out / "spend_status.json"
            spend = cast(dict[str, Any], json.loads(spend_file.read_text(encoding="utf-8"))) if spend_file.is_file() else None
            bench_file = out / "bench" / "bench_defects.json"
            bench_result = cast(dict[str, Any], json.loads(bench_file.read_text(encoding="utf-8"))) \
                if bench_file.is_file() else None
            summary = summarize(fitted, dressed, loops, final, spend)
            entry.update(summary=summary)
            _ = (out / "report.md").write_text(report(summary, bench_result), encoding="utf-8")
            _ = (out / "results.json").write_text(json.dumps({**header, "summary": summary, "fit": fitted,
                                                              "dress": dressed, "loops": loops, "final": final},
                                                             indent=1, default=str), encoding="utf-8")
    path = rec.write(header)
    print(f"[validate] run: {path}", flush=True)
    return 1 if any(step["status"] == "failed" for step in rec.steps.values()) else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []))
