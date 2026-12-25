# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
Gate 3, the vision-model critic's harness: this module asks; the critic is the model that reads
the sheet and answers.

- :func:`packet` draws one labelled sheet of an asset and asks yes/no :data:`RUBRIC` questions,
  each tied to the panels it is about, with the JSON Schema its answer must meet.
- :func:`submit` checks an answer against its packet and records it in the label store's
  ``gate_results`` under gate ``G3``, advisory: a learned judgement never gates by itself.
- :func:`pair` and :func:`resolve`: an A/B judgement shown in both orders (A left, then B left),
  so a judge's leaning to one side cancels out; a pair has a winner only when both orders pick
  the same image. :func:`tournament_packets` and :func:`rank` run a round robin and rank it by
  Bradley-Terry on those consistent wins.

A critique holds at most one flaw (``{"part", "defect", "severity"}``): the polish loop fixes one
thing at a time. Packets and pairs are written to the label store (``critiques`` and ``pairs``)
unless ``out_dir`` says otherwise, each with a JSON file that :func:`submit` and :func:`resolve`
take in place of the dict.
"""

from __future__ import annotations

__all__ = (
    "DEFECTS",
    "PAIR_QUESTION",
    "RUBRIC",
    "Question",
    "packet",
    "pair",
    "rank",
    "resolve",
    "submit",
    "tournament_packets",
)

import contextlib
import json
import math
import os
import shutil
import time
import uuid
from collections.abc import Generator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import agent_labels
import bpy
import numpy as np
import numpy.typing as npt

from ._numbers import shown, whole
from ._result import returns
from .gate import asset_of
from .image import grid as image_grid
from .image import read as read_image
from .image import write as write_image
from .parts import has_parts
from .parts import names as parts_of
from .schema import suggest
from .snapshot import resolve_views, view_vectors
from .snapshot import sheet as draw_sheet

#: Each fine defect a critique may name, with its triage tag (S silhouette, P proportions,
#: T topology, M material, F face or normals).
DEFECTS: dict[str, str] = {
    "silhouette_drift": "S",
    "inconsistent_back": "S",
    "proportion_drift": "P",
    "melted_edges": "T",
    "bad_topology": "T",
    "melted_subpart": "T",
    "plastic": "M",
    "flat_material": "M",
    "lumpy": "F",
    "face_artifact": "F",
}
#: What :func:`tournament_packets` asks when no question is given.
PAIR_QUESTION = "Which of the two is the better game asset in this style?"
_GATE = "G3"
_PACKET_FORMAT = "agent-critique-packet"
_PAIR_FORMAT = "agent-critique-pair"
_ANSWERS = ("yes", "no")
_WINNERS = ("left", "right", "tie")
_CRITIQUE_KEYS = ("part", "defect", "severity")
_PRIOR = 0.1  # Bradley-Terry pseudo-wins each way between every two candidates: strengths stay finite
_PAIR_BACKGROUND = (0.1, 0.1, 0.1, 1.0)


@dataclass(frozen=True)
class Question:
    """
    A yes/no rubric question tied to panels: ``views`` (names or turntable presets) in each of
    ``passes``. ``passing`` is the answer of a sound asset; ``defect`` what a failing one shows.
    ``lookdev``: lookdev renders facing as those views do are shown too (:func:`_faces_as`; with
    no views: all of them, and the question needs them). ``concept``: the concept is shown, and the question needs it.
    ``close_up``: the views are drawn again framed on that part, when the asset has it (and the
    question needs it). ``closer``: the passes are drawn again at each place a packet looks closer
    at (``focus``).
    """

    id: str
    text: str
    views: tuple[str, ...]
    passes: tuple[str, ...]
    defect: str
    passing: str
    lookdev: bool = False
    concept: bool = False
    close_up: str | None = None
    closer: bool = False


#: The questions a packet asks by default, in this order.
RUBRIC: tuple[Question, ...] = (
    Question("melted_edges", "Are hard edges melted or rounded where the design needs them crisp?",
             ("three_quarter",), ("CLAY",), "melted_edges", "no", closer=True),
    Question("lumpy", "Is any surface lumpy or wavy where it should be smooth?", ("TURNTABLE_6",), ("MATCAP",),
             "lumpy", "no", closer=True),
    Question("back_matches_front", "Does the back's detail match the front's design?", ("front", "back"), ("TOON",),
             "inconsistent_back", "yes", lookdev=True),
    Question("proportions", "Are any parts' proportions off against the concept?", ("front", "right"),
             ("SILHOUETTE",), "proportion_drift", "no", concept=True),
    Question("plastic", "Does any material look plastic or flat?", (), (), "plastic", "no", lookdev=True),
    Question("silhouette_reads", "Does the silhouette read clearly?", ("front", "right", "back"), ("SILHOUETTE",),
             "silhouette_drift", "yes"),
    Question("topology", "Are there pinches, spirals or uneven density where it will deform?",
             ("front", "three_quarter"), ("WIREFRAME",), "bad_topology", "no"),
    Question("face_shading", "Are there dents, seams or faceting on the face?", ("front", "three_quarter"),
             ("MATCAP",), "face_artifact", "no", close_up="face"),
)
_BY_ID = {question.id: question for question in RUBRIC}


def _objects(value: object) -> list[bpy.types.Object]:
    """Objects or names, one or a list, resolved; TypeError or ValueError naming ``objects``."""
    items = [value] if isinstance(value, (str, bpy.types.Object)) else value
    if not isinstance(items, (list, tuple)) or not items:
        raise TypeError(f"objects must be an object, a name or a non-empty list of them, not {shown(value)}")
    found: list[bpy.types.Object] = []
    for item in cast(Sequence[object], items):
        if isinstance(item, bpy.types.Object):
            found.append(item)
        elif isinstance(item, str):
            obj = bpy.data.objects.get(item)
            if obj is None:
                raise ValueError(f"objects: no object {item!r}{suggest(item, list(bpy.data.objects.keys()))}")
            found.append(obj)
        else:
            raise TypeError(f"objects must hold objects or names, not {shown(item)}")
    return found


def _meshes(objects: Sequence[bpy.types.Object]) -> list[bpy.types.Object]:
    """The mesh objects among ``objects`` and their descendants, each once."""
    every: dict[str, bpy.types.Object] = {}
    for obj in objects:
        for each in (obj, *obj.children_recursive):
            if each.type == 'MESH':
                every.setdefault(each.name, each)
    return list(every.values())


def _part_names(meshes: Sequence[bpy.types.Object]) -> list[str]:
    """The asset's part names, else (no parts) its meshes' names: what a critique may point at."""
    named = sorted({name for obj in meshes if has_parts(obj) for name in parts_of(obj).values()})
    return named or sorted(obj.name for obj in meshes)


def _picture(value: object, what: str) -> str:
    if not isinstance(value, str) or not value:
        raise TypeError(f"{what} must be a picture's path, not {shown(value)}")
    if not os.path.isfile(value):
        raise ValueError(f"{what}: {value!r} is not a file")
    return value


#: How far a lookdev render's heading and elevation may be from a question's view to show it.
_SAME_HEADING = 0.5
_NEAR_ELEVATION = 30.0
_POLE = 89.5


def _facing(view: str) -> tuple[float, float] | None:
    """A view's heading round from the front and its elevation, in degrees; None for a name snapshot does not know."""
    try:
        direction, _up = view_vectors(view)
    except ValueError:
        return None
    x, y, z = direction.normalized()
    return math.degrees(math.atan2(x, -y)) % 360.0, math.degrees(math.asin(max(-1.0, min(1.0, z))))


def _faces_as(render: str, views: Sequence[str]) -> bool:
    """
    Whether a lookdev render of the view ``render`` shows the side one of ``views`` does: the
    same name, or the same heading (within half a degree) at an elevation within 30 degrees, as
    a gym's az0el10 shows the front. Straight up or down there is no heading: only the same
    pole counts.
    """
    if render in views:
        return True
    shot = _facing(render)
    if shot is None:
        return False
    for view in views:
        asked = _facing(view)
        if asked is None:
            continue
        if abs(shot[1]) > _POLE or abs(asked[1]) > _POLE:
            if abs(shot[1]) > _POLE and abs(asked[1]) > _POLE and (shot[1] > 0) == (asked[1] > 0):
                return True
            continue
        turn = abs((shot[0] - asked[0] + 180.0) % 360.0 - 180.0)
        if turn <= _SAME_HEADING and abs(shot[1] - asked[1]) <= _NEAR_ELEVATION:
            return True
    return False


def _lookdev(value: object) -> list[tuple[str, str]]:
    """
    Lookdev renders as (view, path): a list of ``{"path", "view"}``, or a lookdev gym's
    ``gym.json`` (or its folder), whose shots' ``lit`` renders are used.
    """
    if value is None:
        return []
    if isinstance(value, str):
        path = Path(value).expanduser()
        path = path / "gym.json" if path.is_dir() else path
        try:
            held = cast(object, json.loads(path.read_text(encoding="utf-8")))
        except (OSError, ValueError) as error:
            raise ValueError(f"lookdev: cannot read the gym file {path}: {error}") from None
        shots = cast(dict[str, object], held).get("shots") if isinstance(held, dict) else None
        if not isinstance(shots, list) or not shots:
            raise ValueError(f"lookdev: {path} lists no shots")
        found: list[tuple[str, str]] = []
        for shot in cast(list[object], shots):
            entry = cast(dict[str, object], shot) if isinstance(shot, dict) else {}
            lit, view = entry.get("lit"), entry.get("view")
            if not isinstance(lit, str) or not isinstance(view, str):
                # The gym file's content is wrong, not the argument's type.
                raise ValueError(f"lookdev: every shot in {path} needs a lit render and a view")  # noqa: TRY004
            found.append((view, _picture(lit, f"lookdev: {path}'s lit render")))
        return found
    if not isinstance(value, list) or not value:
        raise TypeError(f"lookdev must be a non-empty list of {{'path', 'view'}} or a gym.json path, not {shown(cast(object, value))}")
    given: list[tuple[str, str]] = []
    for index, item in enumerate(cast(list[object], value)):
        entry = cast(dict[str, object], item) if isinstance(item, dict) else {}
        view = entry.get("view")
        if not isinstance(view, str) or not view:
            raise TypeError(f"lookdev[{index}] must be {{'path', 'view'}}: a render and the view it shows")
        given.append((view, _picture(entry.get("path"), f"lookdev[{index}].path")))
    return given


def _new_folders(target: Path) -> Path | None:
    """The outermost of ``target`` and its parents that does not exist yet (None: ``target`` exists)."""
    top = None
    for folder in (target, *target.parents):
        if folder.exists():
            break
        top = folder
    return top


@contextlib.contextmanager
def _made(target: Path, files: Sequence[str]) -> Generator[None]:
    """
    Make ``target`` (with its parents), where the block writes ``files``. A failure in the block
    leaves the folders as they were: it removes the folders it made, and in a folder that was
    there it removes what the block wrote of ``files`` and puts back those an earlier call wrote
    (set aside meanwhile).
    """
    top = _new_folders(target)
    target.mkdir(parents=True, exist_ok=True)
    aside: list[tuple[Path, Path]] = []
    began = False  # the block ran: every earlier file is set aside, so each of files there is the block's
    try:
        for name in files:
            if (target / name).exists():
                spare = target / f".{name}.{uuid.uuid4().hex[:8]}.aside"
                os.replace(target / name, spare)
                aside.append((target / name, spare))
        began = True
        yield
    except BaseException:
        if top is not None:
            shutil.rmtree(top, ignore_errors=True)
        else:
            for name in files if began else ():
                (target / name).unlink(missing_ok=True)
            for path, spare in aside:
                os.replace(spare, path)
        raise
    for _path, spare in aside:
        spare.unlink(missing_ok=True)


def _write_json(path: Path, record: Mapping[str, Any]) -> None:
    """``record`` as ``path``, replaced whole (a reader never sees half a file)."""
    staging = path.with_name(f".{path.name}.tmp")
    try:
        _ = staging.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
        os.replace(staging, path)
    except BaseException:
        staging.unlink(missing_ok=True)
        raise


def _out_dir(out_dir: object, kind: str) -> Path:
    if out_dir is None:
        return agent_labels.labels_dir() / kind / f"{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:8]}"
    if not isinstance(out_dir, str) or not out_dir:
        raise TypeError(f"out_dir must be a folder's path or None, not {shown(out_dir)}")
    return Path(out_dir).expanduser().resolve()


def _place(value: Mapping[str, Any], index: int) -> dict[str, Any]:
    """A place to look closer at as a sheet panel (the sheet checks its view and bounds)."""
    if not isinstance(cast(object, value), Mapping) or any(k not in value for k in ("object", "view", "centre", "radius")):
        raise TypeError(f"focus[{index}] must hold object, view, centre and radius, not {shown(value)}")
    return {"objects": [value["object"]], "view": value["view"], "bounds": (value["centre"], value["radius"])}


def _chosen(questions: object) -> list[Question]:
    if questions is None:
        return list(RUBRIC)
    if not isinstance(questions, (list, tuple)) or not questions:
        raise TypeError(f"questions must be a non-empty list of question ids or None, not {shown(cast(object, questions))}")
    chosen: list[Question] = []
    for item in cast(Sequence[object], questions):
        if not isinstance(item, str):
            raise TypeError(f"questions must hold question ids, not {shown(item)}")
        if item not in _BY_ID:
            raise ValueError(f"questions: unknown question {item!r}{suggest(item, list(_BY_ID))}; known: "
                             f"{', '.join(_BY_ID)}")
        chosen.append(_BY_ID[item])
    return chosen


def _schema(ids: Sequence[str], part_names: Sequence[str]) -> dict[str, Any]:
    """The JSON Schema of an answer to questions ``ids`` about an asset with ``part_names``."""
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "type": "object",
        "required": ["answers", "critique"],
        "additionalProperties": False,
        "properties": {
            "answers": {"type": "object", "required": list(ids), "additionalProperties": False,
                        "properties": {qid: {"enum": list(_ANSWERS)} for qid in ids}},
            "critique": {"type": "array", "maxItems": 1, "items": {
                "type": "object", "required": list(_CRITIQUE_KEYS), "additionalProperties": False,
                "properties": {"part": {"enum": list(part_names)}, "defect": {"enum": list(DEFECTS)},
                               "severity": {"type": "integer", "minimum": 1, "maximum": 3}}}},
        },
    }


@returns("sheet", "questions", "schema", "parts", "asset_id", "packet", "skipped",
         nested={"sheet": ("path", "width", "height", "panels"), "questions": ("id", "text", "defect", "panels"),
                 "skipped": ("id", "reason")})
def packet(objects: bpy.types.Object | str | Sequence[bpy.types.Object | str], *,
           questions: Sequence[str] | None = None, part: str | None = None, concept: str | None = None,
           lookdev: str | Sequence[Mapping[str, str]] | None = None, out_dir: str | None = None,
           size: int = 256, asset_id: str | None = None,
           focus: Sequence[Mapping[str, Any]] = ()) -> dict[str, Any]:
    """
    A rubric packet for the critic: one labelled sheet of the asset (``objects`` and their
    descendants) and the questions to answer from it, each tied to its panels by their labels
    (``"<n> <view> <pass>"``, ``"<n> concept"``, ``"<n> lookdev <view>"``; a close-up's label ends
    with the part). The scene is not changed.

    :param questions: :data:`RUBRIC` ids; None asks every one the packet can (``skipped`` says
        which it could not, and why: no concept, no lookdev, no face part).
    :param part: Frame every panel of the asset on this part (a part's close-up).
    :param concept: The concept picture's path, for ``proportions``.
    :param lookdev: Lookdev renders (a list of ``{"path", "view"}``, or a lookdev gym's
        ``gym.json``), for ``back_matches_front`` and ``plastic``.
    :param out_dir: Where ``sheet.png`` and ``packet.json`` go; None: the label store's
        ``critiques`` folder.
    :param size: Pixels per panel side.
    :param asset_id: The id :func:`submit` records the critique under; None: the asset's
        (``agent.gate.asset_of``; an untagged asset in an unsaved file gets a new one each time,
        so a caller that asks for several critiques of one asset gives its id).
    :param focus: Places to look closer at (``agent.evidence.regions``: ``object``, ``view``,
        ``centre`` and ``radius``), each drawn alone, close up, for the questions about surfaces and
        edges; a label says ``closer <n>`` and no more, so the critic is not led.
    :return: ``sheet`` (``path``, ``width``, ``height``, ``panels``: the labels in reading order),
        ``questions`` (each ``id``, ``text``, ``defect`` and ``panels``), ``schema`` (the answer's
        JSON Schema), ``parts`` (what a critique may name: the asset's parts, else its meshes),
        ``asset_id``, ``packet`` (``packet.json``, which :func:`submit` takes) and ``skipped``.
    :raises TypeError: For arguments of the wrong type.
    :raises ValueError: For an unknown object, question or part, a picture that is not a file, a
        size out of range, or no question left to ask.
    """
    given = _objects(objects)
    meshes = _meshes(given)
    if not meshes:
        raise ValueError(f"objects: {', '.join(repr(o.name) for o in given)} hold no mesh to critique")
    chosen = _chosen(questions)
    names = _part_names(meshes)
    asset_parts = {name for obj in meshes if has_parts(obj) for name in parts_of(obj).values()}
    if part is not None and (not isinstance(cast(object, part), str) or part not in asset_parts):
        raise ValueError(f"part: the asset has no part {part!r}{suggest(str(part), sorted(asset_parts))}")
    picture = None if concept is None else _picture(concept, "concept")
    renders = _lookdev(lookdev)
    cell = whole(size, "size", low=32, high=1024)
    if asset_id is not None and (not isinstance(cast(object, asset_id), str) or not asset_id):
        raise TypeError(f"asset_id must be a non-empty string or None, not {shown(asset_id)}")
    places = [_place(each, index) for index, each in enumerate(focus)]
    target = _out_dir(out_dir, "critiques")
    panels: list[dict[str, Any]] = []
    keys: dict[tuple[str, ...], str] = {}

    def panel(key: tuple[str, ...], spec: dict[str, Any], label: str) -> str:
        if key not in keys:
            keys[key] = f"{len(keys) + 1} {label}"
            panels.append({**spec, "label": keys[key]})
        return keys[key]

    asked: list[tuple[Question, list[str]]] = []
    skipped: list[dict[str, str]] = []
    for question in chosen:
        if question.concept and picture is None:
            skipped.append({"id": question.id, "reason": "it needs the concept (concept=...)"})
            continue
        if question.lookdev and not question.views and not renders:
            skipped.append({"id": question.id, "reason": "it needs lookdev renders (lookdev=...)"})
            continue
        if question.close_up is not None and question.close_up not in asset_parts:
            skipped.append({"id": question.id, "reason": f"the asset has no {question.close_up!r} part"})
            continue
        views = resolve_views(list(question.views)) if question.views else []
        tied: list[str] = []
        for close_up in (part, *((question.close_up,) if question.close_up is not None else ())):
            for mode in question.passes:
                for view in views:
                    spec: dict[str, Any] = {"objects": meshes, "view": view, "mode": mode}
                    if close_up is not None:
                        spec["part"] = close_up
                    tied.append(panel(("object", view, mode, close_up or ""), spec,
                                      f"{view} {mode}" + (f" {close_up}" if close_up else "")))
        for index, place in enumerate(places if question.closer else ()):
            for mode in question.passes:
                tied.append(panel(("closer", str(index), mode), {**place, "mode": mode},
                                  f"{place['view']} {mode} closer {index + 1}"))
        if question.concept and picture is not None:
            tied.append(panel(("concept",), {"image": picture}, "concept"))
        if question.lookdev:
            for view, path in renders:
                if not question.views or _faces_as(view, views):
                    tied.append(panel(("lookdev", view, path), {"image": path}, f"lookdev {view}"))
        asked.append((question, list(dict.fromkeys(tied))))  # a close-up of the part framed on is drawn once
    if not asked:
        raise ValueError("no question left to ask: " + "; ".join(f"{s['id']}: {s['reason']}" for s in skipped))
    ids = [question.id for question, _tied in asked]
    schema = _schema(ids, names)
    asset = asset_id or asset_of(given)
    listed = [{"id": q.id, "text": q.text, "defect": q.defect, "panels": tied} for q, tied in asked]
    path = target / "packet.json"
    with _made(target, ("sheet.png", path.name)):  # a sheet that cannot be drawn or written changes no file
        drawn = draw_sheet(panels, size=cell, filepath=str(target / "sheet.png"))
        sheet = {"path": str(drawn["filepath"]), "width": drawn["width"], "height": drawn["height"],
                 "panels": list(drawn["panels"])}
        record = {"format": _PACKET_FORMAT, "version": 1, "asset_id": asset, "objects": [obj.name for obj in given],
                  "sheet": sheet, "questions": [{**entry, "views": list(q.views), "passing": q.passing}
                                                for entry, (q, _tied) in zip(listed, asked, strict=True)],
                  "parts": names, "schema": schema, "skipped": skipped}
        _write_json(path, record)
    return {"sheet": sheet, "questions": listed, "schema": schema, "parts": names, "asset_id": asset,
            "packet": str(path), "skipped": skipped}


def _file(value: object, what: str, file_format: str) -> str:
    """A packet's or pair's file: the dict as returned names it, or ``value`` is its path."""
    named = value
    if isinstance(value, Mapping):
        named = cast(Mapping[str, object], value).get("packet" if file_format == _PACKET_FORMAT else "path")
    if not isinstance(named, str) or not named:
        maker = "packet" if file_format == _PACKET_FORMAT else "pair"
        raise TypeError(f"{what} must be what {maker}() returned or its file's path, not {shown(cast(object, value))}")
    return named


def _read(value: object, what: str, file_format: str) -> dict[str, Any]:
    """A packet or pair: the dict as returned (read again from its file), or that file's path."""
    path = _file(value, what, file_format)
    try:
        held = cast(object, json.loads(Path(path).read_text(encoding="utf-8")))
    except (OSError, ValueError) as error:
        raise ValueError(f"{what}: cannot read {path}: {error}") from None
    if not isinstance(held, dict) or cast(dict[str, object], held).get("format") != file_format:
        raise ValueError(f"{what}: {path} is not a {file_format} file")
    return cast(dict[str, Any], held)


def _keys(value: Mapping[str, object], allowed: Sequence[str], what: str) -> None:
    """ValueError naming any key of ``value`` that is not ``allowed``, or any missing one."""
    unknown = [str(key) for key in value if key not in allowed]
    if unknown:
        raise ValueError(f"{what}: unknown key {', '.join(repr(k) for k in unknown)}; keys: {', '.join(allowed)}")
    missing = [key for key in allowed if key not in value]
    if missing:
        raise ValueError(f"{what}: missing {', '.join(repr(k) for k in missing)}")


@returns("answers", "critique")
def submit(packet: Mapping[str, Any] | str, answer: Mapping[str, Any]) -> dict[str, Any]:
    """
    Check the critic's ``answer`` to ``packet`` and record it: a ``gate_results`` row per question
    (gate ``G3``, ``passed`` when the answer is a sound asset's) and one for the flaw, if any
    (``critique.<defect>`` on its part, ``value`` its severity); every row advisory. The packet's
    file keeps the rows' ids (``recorded``): answering the same packet again replaces its rows.

    :param packet: What :func:`packet` returned, or its ``packet.json``.
    :param answer: ``{"answers": {question id: "yes" | "no"}, "critique": [{"part", "defect",
        "severity"}]}``: every question answered, at most one flaw, ``severity`` 1 (minor) to 3 (a whole number;
        ``2.0`` counts, as JSON Schema's integers do).
    :return: ``answers`` and ``critique``, as recorded (``severity`` an int).
    :raises TypeError: For an answer, answers, critique or defect of the wrong type.
    :raises ValueError: Naming the unknown or missing key, the question, the part, the defect or the
        severity at fault; nothing is recorded then.
    """
    held = _read(packet, "packet", _PACKET_FORMAT)
    where = Path(_file(packet, "packet", _PACKET_FORMAT))
    questions = cast(list[dict[str, Any]], held["questions"])
    if not isinstance(cast(object, answer), Mapping):
        raise TypeError(f"answer must be {{'answers', 'critique'}}, not {shown(answer)}")
    _keys(answer, ("answers", "critique"), "answer")
    answers = cast(object, answer["answers"])
    if not isinstance(answers, Mapping):
        raise TypeError(f"answers must map question ids to 'yes' or 'no', not {shown(answers)}")
    ids = [str(q["id"]) for q in questions]
    _keys(cast(Mapping[str, object], answers), ids, "answers")
    for qid in ids:
        if cast(Mapping[str, object], answers)[qid] not in _ANSWERS:
            raise ValueError(f"answers[{qid!r}] must be 'yes' or 'no', not {shown(cast(Mapping[str, object], answers)[qid])}")
    flaws = cast(object, answer["critique"])
    if not isinstance(flaws, (list, tuple)):
        raise TypeError(f"critique must be a list of at most one {{'part', 'defect', 'severity'}}, not {shown(flaws)}")
    items = list(cast(Sequence[object], flaws))
    if len(items) > 1:
        raise ValueError(f"critique holds {len(items)} flaws; give at most one, the worst (one flaw at a time)")
    part_names = cast(list[str], held["parts"])
    checked: list[dict[str, Any]] = []
    for item in items:
        if not isinstance(item, Mapping):
            raise TypeError(f"critique[0] must be {{'part', 'defect', 'severity'}}, not {shown(item)}")
        flaw = cast(Mapping[str, object], item)
        _keys(flaw, _CRITIQUE_KEYS, "critique[0]")
        part, defect, severity = flaw["part"], flaw["defect"], flaw["severity"]
        if part not in part_names:
            raise ValueError(f"critique[0].part: the asset has no part {shown(part)}"
                             f"{suggest(str(part), part_names)}; parts: {', '.join(part_names)}")
        if not isinstance(defect, str):
            raise TypeError(f"critique[0].defect must be a defect's name, not {shown(defect)}; "
                            f"defects: {', '.join(DEFECTS)}")
        if defect not in DEFECTS:
            raise ValueError(f"critique[0].defect: unknown defect {shown(defect)}{suggest(defect, list(DEFECTS))}; "
                             f"defects: {', '.join(DEFECTS)}")
        # 2.0 is an integer to JSON Schema (the packet's schema), so an integral float counts.
        if isinstance(severity, bool) or not isinstance(severity, (int, float)) or severity not in (1, 2, 3):
            raise ValueError(f"critique[0].severity must be 1, 2 or 3, not {shown(severity)}")
        checked.append({"part": part, "defect": defect, "severity": int(severity)})
    said = {qid: str(cast(Mapping[str, object], answers)[qid]) for qid in ids}
    rows: list[dict[str, Any]] = [
        {"gate": _GATE, "check": q["id"], "view": ",".join(q["views"]) or None, "region": None, "value": None,
         "threshold": None, "passed": said[q["id"]] == q["passing"], "advisory": True} for q in questions]
    rows += [{"gate": _GATE, "check": f"critique.{flaw['defect']}", "view": None, "region": flaw["part"],
              "value": float(flaw["severity"]), "threshold": None, "passed": False, "advisory": True}
             for flaw in checked]
    asset = str(held["asset_id"])
    listed_rows = cast(object, held.get("recorded"))
    earlier = [i for i in cast(list[object], listed_rows) if isinstance(i, int) and not isinstance(i, bool)] \
        if isinstance(listed_rows, list) else []
    original = where.read_text(encoding="utf-8")
    rewritten = False
    conn = agent_labels.connect()
    try:
        _ = conn.execute("BEGIN IMMEDIATE")
        if earlier:  # this packet's answer before: replaced, not added to
            _ = conn.execute(f"DELETE FROM gate_results WHERE asset_id = ? AND gate = ? AND id IN "
                             f"({', '.join('?' * len(earlier))})", (asset, _GATE, *earlier))
        if conn.execute("SELECT 1 FROM assets WHERE asset_id = ?", (asset,)).fetchone() is None:
            _ = agent_labels.add_asset(conn, asset, name=", ".join(cast(list[str], held["objects"])), source="blender")
        last = int(conn.execute("SELECT coalesce(max(id), 0) FROM gate_results").fetchone()[0])
        _ = agent_labels.add_gate_results(conn, asset, rows)
        recorded = [int(row[0]) for row in conn.execute("SELECT id FROM gate_results WHERE id > ? ORDER BY id",
                                                         (last,))]  # the write lock is held: these are ours
        _write_json(where, {**held, "recorded": recorded})
        rewritten = True
        _ = conn.execute("COMMIT")
    except BaseException:
        if conn.in_transaction:
            _ = conn.execute("ROLLBACK")
        if rewritten:
            _ = where.write_text(original, encoding="utf-8")
        raise
    finally:
        conn.close()
    return {"answers": said, "critique": checked}


def _fitted(pixels: npt.NDArray[np.float32], height: int, width: int) -> npt.NDArray[np.float32]:
    """``pixels`` (RGBA, top row first) centred on a ``height`` x ``width`` dark background."""
    canvas = np.empty((height, width, 4), dtype=np.float32)
    canvas[...] = _PAIR_BACKGROUND
    top, left = (height - pixels.shape[0]) // 2, (width - pixels.shape[1]) // 2
    canvas[top:top + pixels.shape[0], left:left + pixels.shape[1]] = pixels
    return canvas


def _rgba(path: str) -> npt.NDArray[np.float32]:
    pixels = read_image(path, origin="TOP")
    if pixels.ndim == 2:
        pixels = pixels[..., None]
    channels = pixels.shape[2]
    if channels == 4:
        return pixels
    rgb = np.repeat(pixels[..., :1], 3, axis=2) if channels < 3 else pixels[..., :3]
    alpha = pixels[..., 1:2] if channels == 2 else np.ones(pixels.shape[:2] + (1,), dtype=np.float32)
    return np.concatenate([rgb, alpha], axis=2)


@returns("a", "b", "question", "packets", "path",
         nested={"packets": ("order", "left", "right", "image", "question", "schema")})
def pair(a: str, b: str, question: str, *, out_dir: str | None = None) -> dict[str, Any]:
    """
    An A/B judgement of two pictures (sheets, renders), shown in both orders: ``AB`` puts ``a``
    on the left, ``BA`` puts ``b`` there. Each answer is ``{"winner": "left" | "right" | "tie"}``;
    :func:`resolve` reads the two.

    :param question: What the judge decides, such as "Which reads better as a toon prop?".
    :param out_dir: Where ``AB.png``, ``BA.png`` and ``pair.json`` go; None: the label store's
        ``pairs`` folder.
    :return: ``a``, ``b``, ``question``, ``packets`` (each ``order``, ``left``, ``right``,
        ``image``, ``question`` and ``schema``) and ``path`` (``pair.json``, which
        :func:`resolve` takes).
    :raises TypeError: For arguments of the wrong type.
    :raises ValueError: For a picture that is not a readable file, the same picture twice, or an
        empty question.
    """
    first, second = _picture(a, "a"), _picture(b, "b")
    if os.path.realpath(first) == os.path.realpath(second):
        raise ValueError(f"a and b are the same picture ({first}); a pair needs two")
    if not isinstance(cast(object, question), str):
        raise TypeError(f"question must be a non-empty string, not {shown(question)}")
    if not question.strip():
        raise ValueError(f"question must say what the judge decides, not {shown(question)}")
    target = _out_dir(out_dir, "pairs")
    pictures = {first: _rgba(first), second: _rgba(second)}
    height = max(p.shape[0] for p in pictures.values())
    width = max(p.shape[1] for p in pictures.values())
    schema = {"$schema": "https://json-schema.org/draft/2020-12/schema", "type": "object", "required": ["winner"],
              "additionalProperties": False, "properties": {"winner": {"enum": list(_WINNERS)}}}
    orders = [(order, left, right,
               image_grid([_fitted(pictures[left], height, width), _fitted(pictures[right], height, width)],
                          columns=2, origin="TOP", labels=["LEFT", "RIGHT"], background=_PAIR_BACKGROUND))
              for order, left, right in (("AB", first, second), ("BA", second, first))]
    path = target / "pair.json"
    packets: list[dict[str, Any]] = []
    with _made(target, ("AB.png", "BA.png", path.name)):  # pictures that cannot be written change no file
        for order, left, right, side_by_side in orders:
            written = write_image(target / f"{order}.png", side_by_side, origin="TOP")
            packets.append({"order": order, "left": left, "right": right, "image": str(written),
                            "question": question, "schema": schema})
        record = {"a": first, "b": second, "question": question, "packets": packets, "path": str(path)}
        _write_json(path, {"format": _PAIR_FORMAT, "version": 1, **record})
    return record


def _winner(answer: object, what: str) -> str:
    if not isinstance(answer, Mapping):
        raise TypeError(f"{what} must be {{'winner': 'left' | 'right' | 'tie'}}, not {shown(answer)}")
    _keys(cast(Mapping[str, object], answer), ("winner",), what)
    side = cast(Mapping[str, object], answer)["winner"]
    if side not in _WINNERS:
        raise ValueError(f"{what}: winner must be 'left', 'right' or 'tie', not {shown(side)}")
    return str(side)


@returns("winner", "consistent")
def resolve(pair: Mapping[str, Any] | str, answer_ab: Mapping[str, str], answer_ba: Mapping[str, str]
            ) -> dict[str, Any]:
    """
    The winner of a :func:`pair` from its two answers: ``"A"`` or ``"B"`` when both orders pick
    the same picture (``consistent``); otherwise None, with ``consistent`` False. Two ties are
    consistent, with no winner.

    :param pair: What :func:`pair` returned, or its ``pair.json``.
    :raises TypeError: For an answer that is not a dict.
    :raises ValueError: For an answer whose keys are not exactly ``winner``, or a winner that is
        not ``left``, ``right`` or ``tie``.
    """
    _ = _read(pair, "pair", _PAIR_FORMAT)
    picks = ({"left": "A", "right": "B"}.get(_winner(answer_ab, "answer_ab")),
             {"left": "B", "right": "A"}.get(_winner(answer_ba, "answer_ba")))
    consistent = picks[0] == picks[1]
    return {"winner": picks[0] if consistent else None, "consistent": consistent}


def tournament_packets(candidates: Sequence[str], *, question: str = PAIR_QUESTION,
                       out_dir: str | None = None) -> list[dict[str, Any]]:
    """
    A round robin of :func:`pair` judgements: every two ``candidates`` (pictures), each pair in
    both orders, in ``out_dir/<i>_<j>`` (None: the label store's ``pairs`` folder).

    :raises TypeError: For candidates that are not a list of paths.
    :raises ValueError: For fewer than two candidates, one given twice (also under another
        spelling of its path), or one that is not a file; no pair is written then.
    """
    if isinstance(candidates, str) or not isinstance(cast(object, candidates), (list, tuple)):
        raise TypeError(f"candidates must be a list of pictures' paths, not {shown(candidates)}")
    given = [_picture(item, f"candidates[{i}]") for i, item in enumerate(cast(Sequence[object], candidates))]
    if len(given) < 2:
        raise ValueError(f"candidates: a round robin needs at least two, not {len(given)}")
    seen: dict[str, int] = {}
    for index, item in enumerate(given):
        first = seen.setdefault(os.path.realpath(item), index)
        if first != index:
            raise ValueError(f"candidates[{index}] is candidates[{first}] again ({item}); give each picture once")
    root = _out_dir(out_dir, "pairs")
    return [pair(given[i], given[j], question, out_dir=str(root / f"{i}_{j}"))
            for i in range(len(given)) for j in range(i + 1, len(given))]


@returns("ranking", "wins")
def rank(packets: Sequence[Mapping[str, Any]], answers: Sequence[Sequence[Mapping[str, str]]]) -> dict[str, Any]:
    """
    Rank a round robin (:func:`tournament_packets`) by Bradley-Terry on its consistent wins: a
    pair counts only when both orders picked the same picture (:func:`resolve`). Every two
    candidates get a small prior of pseudo-wins each way, so a candidate that never won still has a
    finite strength.

    :param packets: Each pair as :func:`pair` returned it, or its ``pair.json``: its ``a`` and
        ``b`` are read from the file.
    :param answers: For each pair, in ``packets``' order, ``[answer_ab, answer_ba]``.
    :return: ``ranking`` (the candidates, strongest first; ties in the order first seen) and
        ``wins`` ({candidate: consistent wins}).
    :raises TypeError: For packets or answers of the wrong type, or a packet that is no pair
        (naming ``packets[i]``).
    :raises ValueError: For no packets, answers not one pair per packet, a pair file that cannot
        be read (naming ``packets[i]``), or a bad answer (as :func:`resolve`).
    """
    if isinstance(packets, (str, Mapping)) or not isinstance(cast(object, packets), (list, tuple)):
        raise TypeError(f"packets must be the list tournament_packets returned, not {shown(packets)}")
    if not packets:
        raise ValueError("packets: a ranking needs at least one pair")
    if isinstance(answers, (str, Mapping)) or not isinstance(cast(object, answers), (list, tuple)) \
            or len(answers) != len(packets):
        raise ValueError(f"answers must give [answer_ab, answer_ba] for each of the {len(packets)} pairs")
    held = [_read(each, f"packets[{number}]", _PAIR_FORMAT) for number, each in enumerate(packets)]
    for number, record in enumerate(held):
        if not all(isinstance(record.get(key), str) for key in ("a", "b")):
            raise ValueError(f"packets[{number}]: its pair file names no a and b")
    order: list[str] = []
    for record in held:
        for key in ("a", "b"):
            if record[key] not in order:
                order.append(str(record[key]))
    index = {name: i for i, name in enumerate(order)}
    won = np.zeros((len(order), len(order)), dtype=np.float64)
    for number, (each, record, given) in enumerate(zip(packets, held, answers, strict=True)):
        if isinstance(given, (str, Mapping)) or not isinstance(cast(object, given), (list, tuple)) or len(given) != 2:
            raise ValueError(f"answers[{number}] must be [answer_ab, answer_ba]")
        found = resolve(each, given[0], given[1])
        if found["winner"] is not None:
            winner, loser = (record["a"], record["b"]) if found["winner"] == "A" else (record["b"], record["a"])
            won[index[str(winner)], index[str(loser)]] += 1.0
    wins = {name: int(won[i].sum()) for i, name in enumerate(order)}
    prior = won + _PRIOR * (1.0 - np.eye(len(order)))
    games = prior + prior.T
    strength = np.ones(len(order), dtype=np.float64)
    for _round in range(200):  # Hunter's MM updates; a handful of candidates converges long before
        updated = prior.sum(axis=1) / (games / (strength[:, None] + strength[None, :])).sum(axis=1)
        updated /= updated.sum()
        if np.abs(updated - strength).max() < 1e-12:
            strength = updated
            break
        strength = updated
    ranking = [order[i] for i in sorted(range(len(order)), key=lambda i: (-strength[i], i))]
    return {"ranking": ranking, "wins": wins}
