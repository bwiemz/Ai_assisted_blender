# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
The refinement loop: polish one part of an asset a step at a time, keeping a step only when it
measurably helps.

1. :func:`begin` checkpoints the file (``loop:<id>:base``), runs Gate 1 (``agent.gate.check``),
   draws the part's close-ups (:data:`CLOSE_UP_PASSES` in :data:`CLOSE_UP_VIEWS`) and a critique
   packet framed on the part (``agent.critique.packet(part=...)``), and records the loop in the
   label store's ``loops``.
2. :func:`step` takes the critic's answer to that packet (``agent.critique.submit``: at most one
   flaw, on the loop's part), routes the flaw (``agent.polish.router``) and applies its one or
   two operators (``agent.polish.apply``), or the best of its rivals (below), then runs Gate 1,
   draws the close-ups again and gives the before and after as a pair to judge in both orders
   (``agent.critique.pair``).
3. :func:`decide` keeps the step only when no Gate 1 check that passed now fails and both orders
   pick the after (``agent.critique.resolve``); otherwise the file goes back to the checkpoint.
   A kept step becomes the new base and an implicit label (``agent.gate.record_implicit``,
   ``polish_win``: the new version over the one it came from), and the next critique answers a
   packet of it. After a step not kept the part is as it was, so the next try answers the same
   packet again, and its critique replaces the earlier try's ``G3`` rows (``agent.critique.submit``):
   the labels hold the last critique of each version, ``loop_steps`` every try's.

**Rivals.** Where several operators compete to fix a flaw (``router.rivals``) and the result can be
measured (``agent.evidence.score``: a lumpy or melted part's unevenness, a drifted one's silhouette
against the concept), the step applies each alone to the base, drops those that fail, regress Gate
1 or measure no better than the base, and takes the best of the rest to the pair. Those dropped are
spent (but one that leaves the outline as it was); the runners-up stay for the next try. Of a
drifted part's rivals, those the way the concept says are tried first, and those that resize it the
other way only when none of them is better. When none is better, or nothing can be measured, the
router's next operators are applied as they come.

**No flaw named.** A critic that names no flaw may have found the part sound or may have missed
it, so what can be measured without a critic (``agent.evidence.measure``) is put beside the answers,
for the surface, the silhouette and the material apart. Where the two disagree, or an answer is a
flawed asset's, the step gives a second packet of the same part, twice the size and with close-ups
of where it measures worst (``reason`` ``look again: ...``; no try is spent). If that names no flaw
either, the loop ends ``inconclusive``, not ``clean``. The step's ``verdict`` says of each domain
whether it is ``verified``, rests on the critic alone, or is open.

Every try is logged in ``loop_steps``. A try whose operator raises is rolled back at once and
counted, and only the attempt that raised is spent: the operators applied before it were rolled
back unjudged, and one routed after it never ran, so both are tried later. A try whose after
cannot be judged (Gate 1, the close-ups or the pair raising) is rolled back and counted too, and
spends every attempt it applied: a failure that recurs moves the loop on, not round. Each
defect's operators are tried in the router's order, each attempt once. A step is refused, and
nothing recorded, while one of the asset's meshes is in Edit mode. The loop's state changes only
once the label store has the change: a failed write leaves the loop as it was. A part with weight in vertex group
``face_normals`` (``agent.hero.FACE_NORMALS_GROUP``: a hero face, shaded by its proxy's normals) is
never given an operator that replaces its custom normals (the router's ``keep_normals``).

The loop ends, and its checkpoint is dropped, when:

- it has made ``max_tries`` tries (``done``), or every attempt at the critic's flaw has been
  tried (``exhausted``): its asset then waits in triage as ``cap_hit``;
- the critic names no flaw (``clean``), or names none though a measurement or its own answers say
  there is one (``inconclusive``: its asset waits in triage as ``borderline``);
- it is abandoned (:func:`abandon`, which restores the base, unless a paid regeneration waits
  to be judged: that stays in the scene). A step waiting for :func:`decide` is then logged, not
  kept, and counted; so it is when a loop whose checkpoint is gone is dropped.

A flaw no bounded edit fixes (``inconsistent_back``, ``melted_subpart``) routes to
``REGENERATE``: the step applies nothing and returns ``regenerate`` (``{"part", "defect"}``) for
the loop's one paid regeneration (``agent.regen``). Reserve it with ``loop=<id>``, so the spend
ledger holds the same cap. Then :func:`take_regeneration` judges the scene, regenerated or not,
as a step is judged: Gate 1, and a pair of the part as it was and as it is, for :func:`decide`
to keep or roll back to the base it had before. A second ``REGENERATE`` in a loop is skipped and
logged ``paid_cap``; none is offered on the loop's last try (``no_tries_left``), nor for a part
``agent.regen.integrate`` would refuse whatever the regeneration (``not_regenerable``: any part
of a hero's own mesh, or one meeting the rest along more than one loop).

One loop is open at a time: a loop's rollback restores the whole file, so it would undo another
loop's kept steps.

With a concept, the router's signed operators (scales, offsets) go one way: ``"smaller"`` when
the part's silhouette region (``hair`` for a hair part, else ``body``) covers more of the figure
than the concept's does, else ``"larger"``. The asset is drawn for that at the turn Gate 1 fitted
it to each view (its silhouette checks' ``yaw``), as Gate 1 compared it.

A loop lives in this Blender session, as checkpoints do: its id stays valid until Blender quits.

Typical use::

    began = agent.loop.begin(hero, "arm_L")             # critique began["packet"]
    stepped = agent.loop.step(began["loop"], answer)    # judge stepped["pair"]
    decided = agent.loop.decide(began["loop"], answer_ab, answer_ba)
    # until decided["done"]: critique decided["packet"], step, decide
"""

from __future__ import annotations

import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

import agent_labels
import bpy
import numpy as np
import numpy.typing as npt

from . import evidence
from ._numbers import shown, whole
from ._result import returns
from .checkpoint import drop as _drop
from .checkpoint import list as _checkpoints
from .checkpoint import push as _push
from .checkpoint import restore as _restore
from .critique import _meshes, _objects  # pyright: ignore[reportPrivateUsage]  (critique's own asset resolution)
from .critique import packet as _packet_of
from .critique import pair as _pair
from .critique import resolve as _resolve
from .critique import submit as _submit
from .gate import (
    KINDS,
    TIERS,
    _concepts,  # pyright: ignore[reportPrivateUsage]  (the concept as gate.check reads it)
    _implicit,  # pyright: ignore[reportPrivateUsage]  (record_implicit in the step's own transaction)
    _named,  # pyright: ignore[reportPrivateUsage]  (gate's own test of a hair part's name)
    asset_of,
    concept_masks,
)
from .gate import check as _gate_check
from .hero.character import FACE_NORMALS_GROUP
from .parts import (
    _corners,  # pyright: ignore[reportPrivateUsage]  (parts' own corner-to-vertex and -face tables)
    faces_of,
    has_parts,
)
from .parts import names as parts_of
from .polish import OPERATORS, router
from .polish import apply as _apply
from .regen import _refusal  # pyright: ignore[reportPrivateUsage]  (integrate's own refusal, read before a paid call)
from .schema import suggest
from .snapshot import sheet as draw_sheet

__all__ = ("CLOSE_UP_PASSES", "CLOSE_UP_VIEWS", "TRIES", "abandon", "begin", "decide", "rebase", "step",
           "take_regeneration")

#: The passes of the part's close-ups: shape, wireframe, the part-ID overlay, shading and the
#: toon look (the material polish shows there).
CLOSE_UP_PASSES: tuple[str, ...] = ("CLAY", "WIREFRAME", "PARTS", "MATCAP", "TOON")
#: The views of the part's close-ups.
CLOSE_UP_VIEWS: tuple[str, ...] = ("front", "three_quarter")
#: The fewest and most tries a loop may be given.
TRIES: tuple[int, int] = (3, 5)
#: The share of the concept's measure within which a part is its size: no direction then.
_SAME_SIZE = 0.02

_PACKET_KEYS = ("sheet", "questions", "schema", "parts", "asset_id", "packet", "skipped")
_RIVAL_KEYS = ("attempt", "score", "reason")
_PAIR_KEYS = ("a", "b", "question", "packets", "path")
_STEP_KEYS = ("applied", "pair", "gates", "regenerate", "done", "reason", "rivals", "packet", "verdict")
#: The statuses that queue the loop's asset in triage, and as what.
_TRIAGED = {"done": "cap_hit", "exhausted": "cap_hit", "inconclusive": "borderline"}
#: How much better than the base a repair must measure: this share of the base's unevenness, or this
#: much more silhouette IoU; less is within what the measures vary by.
_LESS_UNEVEN, _MORE_ALIKE = 0.1, 0.002
#: Why a rival is not picked that leaves the outline as it was: it is not spent.
_SAME = "measures the same"
#: The operators that make a part larger or smaller.
_RESIZE = ("adjust_proportion_lattice", "part_scale")
#: The most pixels per panel of a second look.
_CLOSER = 1024
#: :func:`step`'s result, to be filled in.
_NOTHING: dict[str, Any] = dict.fromkeys(_STEP_KEYS)


@dataclass
class _Loop:
    """A loop's state between calls; its objects by name, as a restore makes references stale."""
    id: str
    objects: list[str]
    holder: str  # the mesh object that holds the part
    part: str
    asset: str
    tier: str
    kind: str
    max_tries: int
    concept: Mapping[str, Any] | None
    origin: str | None
    picture: str | None  # the concept picture the packet shows
    lookdev: Any
    out: Path
    size: int
    base: str
    version: str
    versions: int = 0
    tries: int = 0
    paid: int = 0
    status: str = "open"
    before: str = ""  # the base's close-ups
    gates: dict[str, Any] = field(default_factory=dict[str, Any])  # the base's Gate 1 result
    packet: dict[str, Any] = field(default_factory=dict[str, Any])  # what the next critique answers
    tried: dict[str, list[str]] = field(default_factory=dict[str, list[str]])  # per defect
    pending: dict[str, Any] | None = None  # a step waiting for decide
    regenerating: bool = False
    asked: dict[str, Any] | None = None  # the flaw and logged step that asked for the regeneration
    evidence: dict[str, Any] = field(default_factory=dict[str, Any])  # what the base measures
    looked: str | None = None  # the version a second look was asked for


_LOOPS: dict[str, _Loop] = {}


def _loop(value: object) -> _Loop:
    if not isinstance(value, str):
        raise TypeError(f"loop must be a loop's id (begin's 'loop'), not {shown(value)}")
    found = _LOOPS.get(value)
    if found is None:
        raise ValueError(f"loop: no loop {value!r} in this Blender session{suggest(value, list(_LOOPS))}")
    return found


def _stale(state: _Loop) -> bool:
    """An open loop whose checkpoint is gone (the file was reloaded, or checkpoints cleared)."""
    return state.status == "open" and all(name != state.base for name, _size in _checkpoints())


def _drop_stale(state: _Loop) -> None:
    """Close a stale loop as abandoned, restoring nothing (its base is gone); a step waiting for
    :func:`decide` is logged, not kept."""
    try:
        tries = _abandoned(state, "abandoned before it was decided: the loop lost its checkpoint")
    except ValueError:  # recorded in another label store than today's ($BLENDER_AGENT_LABELS changed)
        tries = state.tries
    state.tries = tries
    _end(state, "abandoned", written=True)


def _open(state: _Loop) -> None:
    if _stale(state):
        _drop_stale(state)
        raise ValueError(f"loop {state.id!r} lost its checkpoint {state.base!r} (the file was reloaded or the "
                         "checkpoints cleared), so it was abandoned; begin a new loop")
    if state.status != "open":
        raise ValueError(f"loop {state.id!r} is {state.status}: it takes no more steps")


def _live(state: _Loop) -> list[bpy.types.Object]:
    found: list[bpy.types.Object] = []
    for name in state.objects:
        obj = bpy.data.objects.get(name)
        if obj is None:
            raise ValueError(f"loop {state.id!r}: its object {name!r} is gone")
        found.append(obj)
    return found


def _holder(state: _Loop) -> bpy.types.Object:
    obj = bpy.data.objects.get(state.holder)
    if obj is None:
        raise ValueError(f"loop {state.id!r}: the mesh holding part {state.part!r}, {state.holder!r}, is gone")
    return obj


def _tag(objects: Sequence[bpy.types.Object], key: str) -> str | None:
    """``agent.gate.tag_asset``'s ``key`` on the objects or their nearest tagged ancestor."""
    for obj in objects:
        each: bpy.types.Object | None = obj
        while each is not None:
            value: object = each.get(key)
            if isinstance(value, str) and value:
                return value
            each = each.parent
    return None


def _concept_picture(concept: Mapping[str, Any] | None) -> str | None:
    """The concept picture to show the critic: a view's figure given as a file, front first."""
    if concept is None:
        return None
    views = sorted(concept, key=lambda view: view != "front")
    for view in views:
        value: object = concept[view]
        if isinstance(value, Mapping):
            value = cast(Mapping[str, object], value).get("all")
        if isinstance(value, (str, Path)) and Path(value).is_file():
            return str(value)
    return None


def _gate(state: _Loop) -> dict[str, Any]:
    """Gate 1 on the asset as it is, recorded nowhere (the loop's versions are not assets)."""
    return dict(_gate_check(_live(state), state.tier, state.kind, concept=state.concept, origin=state.origin,
                           record=False))


def _authored_normals(state: _Loop) -> bool:
    """Whether a vertex of the loop's part has weight in :data:`FACE_NORMALS_GROUP`: its custom
    normals are made on purpose, and the router leaves out the operators that replace them."""
    obj = _holder(state)
    group = obj.vertex_groups.get(FACE_NORMALS_GROUP)
    if group is None:
        return False
    corner_verts, face_of = _corners(cast(bpy.types.Mesh, obj.data))
    for vertex in np.unique(corner_verts[np.isin(face_of, faces_of(obj, state.part))]).tolist():
        try:
            if group.weight(vertex) > 0.0:
                return True
        except RuntimeError:  # not in the group
            continue
    return False


def _close_ups(state: _Loop, name: str) -> str:
    meshes = _meshes(_live(state))
    panels = [{"objects": meshes, "view": view, "mode": mode, "part": state.part, "label": f"{view} {mode}"}
              for view in CLOSE_UP_VIEWS for mode in CLOSE_UP_PASSES]
    # The title names the part alone: a pair shows two of these sheets, and the judge must not read
    # which is the after (the file name keeps the version, for people).
    drawn = draw_sheet(panels, columns=len(CLOSE_UP_PASSES), size=state.size, title=state.part,
                       filepath=str(state.out / f"{name}.png"))
    return str(drawn["filepath"])


def _measure(state: _Loop, gates: Mapping[str, Any]) -> dict[str, Any]:
    """What the part as it is measures (``agent.evidence``), ``gates`` its Gate 1 result."""
    return dict(evidence.measure(_holder(state), state.part, kind=state.kind, gates=gates))


def _packet(state: _Loop, versions: int, *, closer: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """The critique packet of the part as it is, the loop's version ``versions``; ``closer`` (what it
    measures): a second look, twice the size, with close-ups of where it is worst. Lookdev renders
    show the first base only: the loop cannot render Unreal again after each step."""
    first = versions == 0 and state.tries == 0
    size = state.size if closer is None else min(_CLOSER, 2 * state.size)
    made = _packet_of(_live(state), part=state.part, concept=state.picture,
                      lookdev=state.lookdev if first else None,
                      out_dir=str(state.out / f"packet_{versions}_{state.tries}{'' if closer is None else '_closer'}"),
                      size=size, asset_id=state.asset, focus=[] if closer is None else closer["regions"])
    return {key: made[key] for key in _PACKET_KEYS}


def _regressed(before: Mapping[str, Any], after: Mapping[str, Any]) -> list[str]:
    """The Gate 1 checks that passed before and fail after (a view, region and door opening named
    with them: each door is checked apart)."""
    def key(check: Mapping[str, Any]) -> str:
        opening = cast(Mapping[str, Any], check.get("detail") or {}).get("opening")
        words = (check["name"], check["view"], check["region"], None if opening is None else f"opening {opening}")
        return " ".join(str(word) for word in words if word is not None and word != "")

    passed = {key(c) for c in cast(list[dict[str, Any]], before["checks"]) if c["passed"] is True}
    return sorted({key(c) for c in cast(list[dict[str, Any]], after["checks"])
                   if c["passed"] is False and key(c) in passed})


def _signed(defect: str) -> bool:
    """Whether any of ``defect``'s operators has signed parameters (a direction to go)."""
    return any(p.stronger == "both" for op in router.TABLE[defect] if op != router.REGENERATE
               for p in OPERATORS[op].params)


def _extent(region: npt.NDArray[np.bool_], figure: npt.NDArray[np.bool_]) -> float:
    """How much of the picture ``region`` covers, against the square of the figure's height."""
    rows = np.flatnonzero(figure.any(axis=1))
    height = int(rows[-1] - rows[0] + 1) if len(rows) else 0
    return float(region.sum()) / height ** 2 if height else 0.0


def _yaws(gates: Mapping[str, Any]) -> dict[str, float]:
    """The turn Gate 1 fitted the asset to each concept view at (its silhouette checks')."""
    found: dict[str, float] = {}
    for check in cast(list[dict[str, Any]], gates.get("checks") or []):
        yaw = cast(Mapping[str, Any], check.get("detail") or {}).get("yaw")
        if check.get("name") == "silhouette" and yaw is not None:
            found.setdefault(str(check["view"]), float(yaw))
    return found


def _direction(state: _Loop, defect: str) -> str | None:
    """The way the concept says the part should go, for a defect with signed operators: the asset
    drawn at the turn Gate 1 fitted it to each view, as Gate 1 compared it."""
    if state.concept is None or not _signed(defect):
        return None
    concepts = _concepts(state.concept, state.origin)
    turns = _yaws(state.gates)
    model = concept_masks(_live(state), views=list(concepts),
                          yaws={view: turn for view, turn in turns.items() if view in concepts})
    region = "hair" if _named(state.part, ("hair",)) else "body"
    ours = theirs = 0.0
    for view, masks in concepts.items():
        name = region if region in masks else "all"
        ours += _extent(model[view][name], model[view]["all"])
        theirs += _extent(masks[name], masks["all"])
    if abs(ours - theirs) <= _SAME_SIZE * theirs:
        return None
    return "smaller" if ours > theirs else "larger"


def _write(state: _Loop, *, tries: int | None = None, paid: int | None = None, status: str | None = None,
           triage: str | None = None, step: Mapping[str, Any] | None = None,
           implicit: Sequence[tuple[str, str, str | None]] = ()) -> None:
    """Bring the loop's row up to date (``tries``, ``paid``, ``status``: the values to write,
    default the loop's), with ``step`` logged (``add_loop_step``'s ``try_number``, ``critique``,
    ``ops``, ``kept`` and ``reason``), the asset queued in triage as ``triage`` when given,
    and the implicit labels ``implicit`` (``agent.gate.record_implicit``'s ``asset_id``,
    ``event`` and ``pair``), in one transaction. The caller changes the loop's state after: a
    failed write leaves it as it was."""
    count = state.tries if tries is None else tries
    conn = agent_labels.connect()
    try:
        _ = conn.execute("BEGIN IMMEDIATE")
        if step is not None:
            _ = agent_labels.add_loop_step(conn, state.id, step["try_number"], step["critique"], step["ops"],
                                           kept=step["kept"], reason=step["reason"])
        agent_labels.update_loop(conn, state.id, tries=count, paid=state.paid if paid is None else paid,
                                 status=state.status if status is None else status)
        if triage is not None:
            _ = agent_labels.enqueue(conn, state.asset, triage)
        for asset_id, event, pair in implicit:
            _ = _implicit(conn, asset_id, event, pair=pair)
        _ = conn.execute("COMMIT")
    except BaseException:
        if conn.in_transaction:
            _ = conn.execute("ROLLBACK")
        raise
    finally:
        conn.close()


def _record(state: _Loop, flaw: Mapping[str, Any] | None, ops: Sequence[Mapping[str, Any]], *, kept: bool,
            reason: str, try_number: int | None = None, tries: int | None = None, paid: int | None = None,
            status: str | None = None, implicit: Sequence[tuple[str, str, str | None]] = ()) -> None:
    """Log a step and bring the loop's row up to date (``tries``, ``paid``, ``status``: the values
    to write, default the loop's; one of :data:`_TRIAGED` also queues its asset), with its implicit
    labels, in one transaction (:func:`_write`)."""
    count = state.tries if tries is None else tries
    step = {"try_number": count if try_number is None else try_number, "critique": None if flaw is None else dict(flaw),
            "ops": [dict(op) for op in ops], "kept": kept, "reason": reason}
    _write(state, tries=count, paid=paid, status=status, triage=None if status is None else _TRIAGED.get(status),
           step=step, implicit=implicit)


def _end(state: _Loop, status: str, *, written: bool = False) -> None:
    """Close the loop: record its status and queue its asset when the status is one of :data:`_TRIAGED`
    (unless ``written``: :func:`_record` wrote both with its step), then drop its checkpoint."""
    if not written:
        _write(state, status=status, triage=_TRIAGED.get(status))
    state.status = status
    state.pending = None
    if any(name == state.base for name, _size in _checkpoints()):
        _drop(state.base)


def _spent(state: _Loop, tries: int) -> str | None:
    """``done`` when ``tries`` reaches the loop's ``max_tries`` (the status to write with the try
    that spent it), else None."""
    return "done" if tries >= state.max_tries else None


def _abandoned(state: _Loop, reason: str) -> int:
    """Record the loop abandoned, logging a step that waits for :func:`decide` with ``reason`` (not
    kept; a try, unless it is a regeneration its step counted) in the same write; the tries made."""
    pending = state.pending
    if pending is None:
        _write(state, status="abandoned")
        return state.tries
    tries = state.tries if pending.get("regenerated") else state.tries + 1
    _record(state, cast(dict[str, Any], pending["flaw"]), cast(list[dict[str, Any]], pending["steps"]), kept=False,
            reason=reason, tries=tries, status="abandoned")
    return tries


def _logged(step: Mapping[str, Any]) -> dict[str, Any]:
    return {key: step[key] for key in ("op", "params", "attempt", "measured") if key in step}


def _compete(state: _Loop, defect: str, rivals: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """
    Each of ``rivals`` applied alone to the base and measured (module notes), best first, the scene
    left as the base: ``{"attempt", "score", "base", "reason", "step"}``, ``reason`` None for one
    that is better than the base, else why it is dropped. Those that measure as good as the best (by
    less than what counts as better) stand in the router's order. Empty when ``defect`` cannot be
    measured.
    """
    base = evidence.score(_holder(state), state.part, defect, state.gates) if rivals else None
    if base is None:
        return []
    least = _MORE_ALIKE if base > 0.0 else _LESS_UNEVEN * -base
    found: list[dict[str, Any]] = []
    for step in rivals:
        score, reason = None, None
        try:
            _ = _apply(_holder(state), step["op"], step["part"], **step["params"])
            gates = _gate(state)
            score = evidence.score(_holder(state), state.part, defect, gates)
            regressed = _regressed(state.gates, gates)
            if regressed:
                reason = f"Gate 1 regressed ({', '.join(regressed)})"
            elif score is None or score <= base + least:
                # An outline need not show a small part, so the same outline speaks against no repair of one.
                reason = _SAME if base > 0.0 and score is not None and score >= base - least else "measures no better"
        except Exception as error:  # noqa: BLE001 (an operator's failure of any kind drops it, as it would a try)
            reason = f"failed: {type(error).__name__}: {error}"
        finally:
            _restore(state.base)
        found.append({"attempt": str(step["attempt"]), "score": score, "base": base, "reason": reason,
                      "step": dict(step)})
    kept = [each for each in found if each["reason"] is None]
    top = max((float(each["score"]) for each in kept), default=0.0)
    alike = [each for each in kept if float(each["score"]) >= top - least]
    rest = sorted((each for each in kept if each not in alike), key=lambda each: -float(each["score"]))
    return [*alike, *rest, *(each for each in found if each["reason"] is not None)]


def _failed(state: _Loop, flaw: Mapping[str, Any], steps: Sequence[Mapping[str, Any]], spent: Sequence[str],
            reason: str) -> dict[str, Any]:
    """Log and count a try whose operators or judging failed (the scene restored already), spending
    the attempts ``spent``; the loop ends when that was its last try. :func:`step`'s result."""
    tries = state.tries + 1
    ending = _spent(state, tries)
    _record(state, flaw, [_logged(each) for each in steps], kept=False, reason=reason, tries=tries, status=ending)
    state.tried.setdefault(str(flaw["defect"]), []).extend(spent)
    state.tries = tries
    if ending is not None:
        _end(state, ending, written=True)
    return {**_NOTHING, "applied": [], "done": ending is not None, "reason": reason}


def _unnamed(state: _Loop, answers: Mapping[str, str]) -> dict[str, Any]:
    """:func:`step`'s result when the critic names no flaw (module notes): a closer look where the
    measures or its answers say otherwise, else the loop's end."""
    verdict = evidence.verdicts(state.evidence, answers)
    doubts = "; ".join(f"{domain}: {each['why']}" for domain, each in verdict.items()
                       if each["verdict"] == "inconclusive")
    number = state.tries + 1
    if doubts and state.looked != state.version:
        packet = _packet(state, state.versions, closer=state.evidence)
        reason = f"look again: {doubts}"
        _record(state, None, [], kept=False, reason=reason, try_number=number)
        state.packet, state.looked = packet, state.version
        return {**_NOTHING, "done": False, "reason": reason, "packet": packet, "verdict": verdict}
    status = "inconclusive" if doubts else "clean"
    reason = f"{status}: {doubts}" if doubts else status
    _record(state, None, [], kept=False, reason=reason, try_number=number, status=status)
    _end(state, status, written=True)
    return {**_NOTHING, "done": True, "reason": reason, "verdict": verdict}


def _on_part(state: _Loop, answer: object) -> None:
    """Refuse a flaw on another part than the loop's, before ``critique.submit`` records it."""
    if not isinstance(answer, Mapping):
        return
    flaws = cast(Mapping[str, object], answer).get("critique")
    if not isinstance(flaws, (list, tuple)) or len(cast(Sequence[object], flaws)) != 1:
        return
    flaw = cast(Sequence[object], flaws)[0]
    if isinstance(flaw, Mapping):
        part = cast(Mapping[str, object], flaw).get("part")
        if isinstance(part, str) and part != state.part:
            raise ValueError(f"critique[0].part: loop {state.id!r} polishes part {state.part!r}, not {part!r}; "
                             f"begin a loop on {part!r} for that flaw")


@returns("loop", "packet", "checkpoint", "closeups", nested={"packet": _PACKET_KEYS})
def begin(objects: bpy.types.Object | str | Sequence[bpy.types.Object | str], part: str, *,
          asset_id: str | None = None, max_tries: int = 4, concept: Mapping[str, Any] | None = None,
          origin: str | None = None, lookdev: str | Sequence[Mapping[str, str]] | None = None,
          out_dir: str | None = None, tier: str | None = None, kind: str | None = None,
          size: int = 256) -> dict[str, Any]:
    """
    Begin a refinement loop on ``part`` of the asset ``objects`` (with their descendants) make
    (module notes). The scene is not changed.

    :param part: An ``agent.parts`` part of one of the asset's meshes.
    :param asset_id: The asset's id; None: ``agent.gate.asset_of(objects)``.
    :param max_tries: The most tries, 3 to 5.
    :param concept: The concept's views as ``agent.gate.check`` takes them: Gate 1 checks the
        silhouette against it, and it gives the router its direction. A view given as a file is
        also shown to the critic.
    :param origin: Row order of arrays in ``concept``: 'TOP' or 'BOTTOM'.
    :param lookdev: Lookdev renders of the base for the first critique packet (a list of
        ``{"path", "view"}``, or a lookdev gym's ``gym.json``).
    :param out_dir: Where its pictures go; None: the label store's ``loops/<id>``.
    :param tier: ``T1``, ``T2`` or ``T3`` for Gate 1; None: the tier ``agent.gate.tag_asset`` gave.
    :param kind: The asset's kind for Gate 1; None: the kind ``agent.gate.tag_asset`` gave.
    :param size: Pixels per close-up and packet panel, 32 to 512.
    :return: ``loop`` (its id), ``packet`` (``agent.critique.packet``'s result: answer it to
        :func:`step`), ``checkpoint`` (``loop:<id>:base``) and ``closeups`` (the close-ups' PNG).
    :raises TypeError: For an argument of the wrong type.
    :raises ValueError: For an unknown object or part, a part held by several meshes, another
        loop open (one at a time: a loop's rollback restores the whole file), ``max_tries`` or
        ``size`` out of range, no tier or kind, or a bad concept.
    """
    given = _objects(cast(object, objects))
    meshes = _meshes(given)
    if not isinstance(cast(object, part), str) or not part:
        raise TypeError(f"part must be a part's name, not {shown(part)}")
    holders = [obj for obj in meshes if has_parts(obj) and part in parts_of(obj).values()]
    if not holders:
        names = sorted({name for obj in meshes if has_parts(obj) for name in parts_of(obj).values()})
        raise ValueError(f"part: the asset has no part {part!r}{suggest(part, names)}; parts: "
                         f"{', '.join(names) or 'none (agent.parts.auto names them)'}")
    if len(holders) > 1:
        raise ValueError(f"part: {part!r} is a part of {', '.join(repr(o.name) for o in holders)}; a loop polishes "
                         "one mesh's part, so give that mesh alone or rename one of the parts")
    tries = whole(max_tries, "max_tries", low=TRIES[0], high=TRIES[1])
    cell = whole(size, "size", low=32, high=512)
    if asset_id is not None and (not isinstance(cast(object, asset_id), str) or not asset_id):
        raise TypeError(f"asset_id must be a non-empty string or None, not {shown(asset_id)}")
    level = tier if tier is not None else _tag(given, "agent_tier")
    sort = kind if kind is not None else _tag(given, "agent_kind")
    for value, name, choices in ((level, "tier", TIERS), (sort, "kind", KINDS)):
        if value is None:
            raise ValueError(f"{name}: the asset has no {name} for Gate 1; give {name}=, or tag it with "
                             "agent.gate.tag_asset")
        if value not in choices:
            raise ValueError(f"{name} must be one of {', '.join(choices)}, not {shown(value)}")
    _ = _concepts(cast(object, concept), origin)  # a bad concept fails here, before anything is made
    if out_dir is not None and (not isinstance(cast(object, out_dir), str) or not out_dir):
        raise TypeError(f"out_dir must be a folder's path or None, not {shown(out_dir)}")
    holder = holders[0]
    for other in _LOOPS.values():
        if other.status == "open" and _stale(other):
            _drop_stale(other)
        elif other.status == "open":  # its rollbacks restore the whole file, so they would undo this loop's
            raise ValueError(f"loop {other.id!r} (part {other.part!r} of {other.holder!r}) is open: one loop at a "
                             "time, as a loop's rollback restores the whole file; end or abandon it first")
    loop_id = uuid.uuid4().hex[:12]
    asset = asset_id or asset_of(given)
    folder = Path(out_dir).expanduser().resolve() if out_dir else agent_labels.labels_dir() / "loops"
    state = _Loop(id=loop_id, objects=[obj.name for obj in given], holder=holder.name, part=part, asset=asset,
                  tier=cast(str, level), kind=cast(str, sort), max_tries=tries, concept=concept, origin=origin,
                  picture=_concept_picture(concept), lookdev=lookdev, out=folder / loop_id, size=cell,
                  base=f"loop:{loop_id}:base", version=asset)
    state.out.mkdir(parents=True, exist_ok=True)
    _ = _push(state.base, summary=False)
    try:
        state.gates = _gate(state)
        state.evidence = _measure(state, state.gates)
        state.before = _close_ups(state, "closeups_0")
        state.packet = _packet(state, state.versions)
        conn = agent_labels.connect()
        try:
            agent_labels.add_loop(conn, loop_id, asset, part, max_tries=tries)
        finally:
            conn.close()
    except BaseException:
        _drop(state.base)
        raise
    _LOOPS[loop_id] = state
    return {"loop": loop_id, "packet": state.packet, "checkpoint": state.base, "closeups": state.before}


@returns(*_STEP_KEYS, nested={"pair": _PAIR_KEYS, "gates": ("before", "after", "regressed"),
                              "regenerate": ("part", "defect"), "packet": _PACKET_KEYS})
def step(loop: str, critique: Mapping[str, Any]) -> dict[str, Any]:
    """
    One try of loop ``loop`` (module notes) at the flaw ``critique`` names: the critic's answer
    to the loop's packet, ``{"answers": {question id: "yes" | "no"}, "critique": [{"part",
    "defect", "severity"}]}`` (``agent.critique.submit``, which records it; after a step not
    kept the packet is the same, and the answer replaces the earlier try's ``G3`` rows).

    :return: ``applied`` (each operator's ``agent.polish.apply`` result with its ``attempt``;
        empty when an operator failed and the try was rolled back; None when none ran),
        ``pair`` (the before and after close-ups, ``agent.critique.pair``'s result: judge it,
        then call :func:`decide`), ``gates`` (``before`` and ``after``: Gate 1 passed;
        ``regressed``: the checks that passed and now fail), ``regenerate`` (``{"part",
        "defect"}`` when the flaw asks for the loop's one paid regeneration), ``done`` (the loop
        ended) and ``reason`` (why nothing waits for a decision: ``clean``, ``regenerate``,
        ``paid_cap``, ``no_tries_left`` (a regeneration on the last try is not offered),
        ``not_regenerable: <why>`` (nor one for a part ``agent.regen.integrate`` refuses), an
        operator's failure or the after's failing to be judged (``failed: ...``), every attempt
        tried, or, with no flaw named, ``look again: ...`` or ``inconclusive: ...`` (module notes);
        None when ``pair`` waits), ``rivals`` (the operators that competed, best first, each its
        ``attempt``, ``score`` and ``reason``: why it was dropped, None for the one applied and
        its runners-up; None when none did), ``packet`` (after ``look again``: answer it to the
        next :func:`step`) and ``verdict`` (with no flaw named: ``{domain: {"verdict", "why"}}``,
        ``agent.evidence.verdicts``).
    :raises TypeError: For an argument of the wrong type.
    :raises ValueError: For an unknown loop, a loop that ended, one waiting for :func:`decide` or
        :func:`take_regeneration`, one of the asset's meshes in Edit mode, or a critique
        ``agent.critique.submit`` refuses or that names another part (naming the field at fault);
        nothing changes then.
    """
    state = _loop(cast(object, loop))
    _open(state)
    if state.pending is not None:
        raise ValueError(f"loop {state.id!r} has a step waiting for decide: judge its pair and call decide first")
    if state.regenerating:
        raise ValueError(f"loop {state.id!r} asked for a regeneration: judge it with take_regeneration (without "
                         "one taken in, its pair shows the part twice and a tie goes on from the base)")
    for obj in _meshes(_live(state)):
        if obj.mode == 'EDIT':
            raise ValueError(f"loop {state.id!r}: {obj.name!r} is in Edit mode, where the operators cannot change it "
                             "(its mesh is in the edit buffer): leave Edit mode first; nothing was recorded")
    _on_part(state, cast(object, critique))
    said = _submit(state.packet["packet"], critique)
    flaws = cast(list[dict[str, Any]], said["critique"])
    if not flaws:
        return _unnamed(state, cast(dict[str, str], said["answers"]))
    flaw = flaws[0]
    defect = str(flaw["defect"])
    tried = state.tried.setdefault(defect, [])
    authored = _authored_normals(state)
    direction = _direction(state, defect)
    measured = _compete(state, defect, router.rivals(flaw, tried=tried, direction=direction, keep_normals=authored))
    if direction is not None and measured and all(each["reason"] is not None for each in measured):
        # The areas the direction is read from can mislead (a part that is most of the figure): ask the other way.
        seen = {each["attempt"] for each in measured}
        other = [step for step in router.rivals(flaw, tried=tried, keep_normals=authored)
                 if step["op"] in _RESIZE and step["attempt"] not in seen]
        measured = [*_compete(state, defect, other), *measured]
    better = [each for each in measured if each["reason"] is None]
    lost = [str(each["attempt"]) for each in measured if each["reason"] not in (None, _SAME)]
    rivals = [{key: each[key] for key in _RIVAL_KEYS} for each in measured] or None
    if better:
        best = better[0]
        steps: list[dict[str, Any]] = [{**best["step"], "measured": {"base": best["base"], "score": best["score"], "rivals": rivals}}]
    else:
        steps = router.route(flaw, tried=[*tried, *lost], direction=direction, keep_normals=authored)
    if not steps:
        reason = f"exhausted: every attempt at {defect} was tried"
        if authored and any(op in router.SETS_NORMALS for op in router.TABLE[defect]):
            reason += (f" (those replacing custom normals are left out: the part's come from its proxy, vertex group "
                       f"{FACE_NORMALS_GROUP!r})")
        if measured:
            reason += "; dropped just now: " + ", ".join(f"{each['attempt']} {each['reason']}" for each in measured)
        _record(state, flaw, [], kept=False, reason=reason, try_number=state.tries + 1, status="exhausted")
        _end(state, "exhausted", written=True)
        return {**_NOTHING, "done": True, "reason": reason, "rivals": rivals}
    tries = state.tries + 1
    ending = _spent(state, tries)
    if steps[0]["op"] == router.REGENERATE:
        regenerate, paid, asked = None, state.paid, None
        refused = _refusal(_holder(state), state.part)
        if state.paid:
            reason = "paid_cap"
        elif ending is not None:
            reason = "no_tries_left"  # nothing would be left to take the regeneration in and judge it
        elif refused is not None:
            reason = f"not_regenerable: {refused}"
        else:
            paid, reason = 1, "regenerate"
            asked = {"flaw": flaw, "step": _logged(steps[0])}
            regenerate = {"part": state.part, "defect": defect}
        _record(state, flaw, [_logged(steps[0])], kept=False, reason=reason, tries=tries, paid=paid, status=ending)
        tried.append(router.REGENERATE)
        state.tries, state.paid, state.regenerating, state.asked = tries, paid, asked is not None, asked
        if ending is not None:
            _end(state, ending, written=True)
        return {**_NOTHING, "regenerate": regenerate, "done": ending is not None, "reason": reason}
    applied: list[dict[str, Any]] = []
    try:
        for each in steps:
            result = _apply(_holder(state), each["op"], each["part"], **each["params"])
            applied.append({**result, "attempt": each["attempt"]})
    except Exception as error:  # noqa: BLE001 (an operator's failure of any kind is a failed try: rolled back, logged)
        _restore(state.base)
        # Only the attempt that raised is spent. Those applied before it were rolled back unjudged,
        # and one routed after it never ran: both stay to be tried (a melted part's sharpen_creases
        # raises; its bevel is not spent).
        return _failed(state, flaw, steps, [*lost, str(steps[len(applied)]["attempt"])],
                       f"failed: {type(error).__name__}: {error}")
    try:
        after_gates = _gate(state)
        after = _close_ups(state, f"closeups_{tries}_after")
        question = f"Which shows the part {state.part!r} better, with less {defect.replace('_', ' ')}?"
        made = _pair(state.before, after, question, out_dir=str(state.out / f"pair_{tries}"))
        pair = {key: made[key] for key in _PAIR_KEYS}
    except Exception as error:  # noqa: BLE001 (judging the after failing, of any kind, is a failed try: rolled back, logged)
        _restore(state.base)
        # Every attempt applied is spent: they ran, and a failure that recurs must move the loop on.
        return _failed(state, flaw, steps, [*lost, *(str(each["attempt"]) for each in steps)],
                       f"failed: judging the after: {type(error).__name__}: {error}")
    except BaseException:
        _restore(state.base)
        raise
    regressed = _regressed(state.gates, after_gates)
    state.pending = {"flaw": flaw, "steps": [_logged(each) for each in steps], "gates": after_gates,
                     "after": after, "pair": pair, "regressed": regressed, "lost": lost}
    gates = {"before": state.gates["passed"], "after": after_gates["passed"], "regressed": regressed}
    return {**_NOTHING, "applied": applied, "pair": pair, "gates": gates, "done": False, "rivals": rivals}


@returns("kept", "reason", "tries", "done", "packet", nested={"packet": _PACKET_KEYS})
def decide(loop: str, answer_ab: Mapping[str, str], answer_ba: Mapping[str, str]) -> dict[str, Any]:
    """
    Judge loop ``loop``'s waiting step from the answers to its pair (``{"winner": "left" |
    "right" | "tie"}`` for the AB and the BA picture; the before is A, the after B): keep it only
    when no Gate 1 check regressed and both orders pick the after; otherwise restore the
    checkpoint. A kept step is the new base, and the new version's win an implicit label; a kept
    regeneration (:func:`take_regeneration`) also labels the version it replaced ``regenerated``
    (an implicit REJECT). A regeneration's try was counted when :func:`step` asked for it.

    :return: ``kept``, ``reason`` (``kept``, or why it was rolled back), ``tries`` (made so far),
        ``done`` (the loop ended at ``max_tries``: its asset waits in triage as ``cap_hit``) and
        ``packet`` (what the next critique answers; None when done).
    :raises TypeError: For an argument of the wrong type.
    :raises ValueError: For an unknown loop, one that ended or has no step waiting, or an answer
        ``agent.critique.resolve`` refuses. When it raises, nothing has changed: the step still
        waits.
    """
    state = _loop(cast(object, loop))
    _open(state)
    pending = state.pending
    if pending is None:
        raise ValueError(f"loop {state.id!r} has no step waiting for decide: call step first")
    judged = _resolve(pending["pair"], answer_ab, answer_ba)
    if pending["regressed"]:
        reason = f"rolled back: Gate 1 regressed ({', '.join(pending['regressed'])})"
    elif not judged["consistent"]:
        reason = "rolled back: the two orders disagree (an inconsistent pairwise judgement is no win)"
    elif judged["winner"] == "A":
        reason = "rolled back: the before won"
    elif judged["winner"] is None:
        reason = "rolled back: a tie is no win"
    else:
        reason = "kept"
    kept = reason == "kept"
    flaw = cast(dict[str, Any], pending["flaw"])
    steps = cast(list[dict[str, Any]], pending["steps"])
    regenerated = bool(pending.get("regenerated"))
    tries = state.tries if regenerated else state.tries + 1
    # What can fail comes first: until it has all worked, the step still waits and the loop is as it was.
    versions, version, packet, measured = state.versions, state.version, state.packet, state.evidence
    implicit: list[tuple[str, str, str | None]] = []
    if kept:
        versions += 1
        version = f"{state.asset}@{state.id}.{versions}"
        if tries < state.max_tries:
            packet = _packet(state, versions)  # the scene holds the after
            measured = _measure(state, cast(dict[str, Any], pending["gates"]))
        if regenerated:
            implicit.append((state.version, "regenerated", None))
        implicit.append((version, "polish_win", state.version))
    ending = _spent(state, tries)
    # The implicit labels go with the step: a failed write leaves neither, and the decision made again
    # records each once. A step rolled back is restored once that is written, so it still waits then.
    _record(state, flaw, steps, kept=kept, reason=reason, tries=tries, status=ending, implicit=implicit)
    if not kept:
        _restore(state.base)
    if kept:
        _ = _push(state.base, summary=False)
        state.versions, state.version, state.packet, state.evidence = versions, version, packet, measured
        state.before, state.gates = str(pending["after"]), cast(dict[str, Any], pending["gates"])
    state.pending = None
    if not regenerated:  # step marked the regeneration tried when it asked for it
        state.tried.setdefault(str(flaw["defect"]), []).extend(
            [*cast(list[str], pending["lost"]), *(str(each["attempt"]) for each in steps)])
    state.tries = tries
    if ending is not None:
        _end(state, ending, written=True)
    return {"kept": kept, "reason": reason, "tries": state.tries, "done": ending is not None,
            "packet": None if ending is not None else state.packet}


@returns(*_STEP_KEYS, nested={"pair": _PAIR_KEYS, "gates": ("before", "after", "regressed"),
                              "regenerate": ("part", "defect"), "packet": _PACKET_KEYS})
def take_regeneration(loop: str) -> dict[str, Any]:
    """
    Judge the paid regeneration loop ``loop``'s step asked for, as a step is judged: Gate 1 runs
    on the scene as it is (the part taken in with ``agent.regen.integrate``), and the part as it
    was and as it is are given as a pair to judge in both orders. :func:`decide` then keeps it
    only when no Gate 1 check regressed and both orders pick it, and otherwise restores the base
    as it was before the regeneration. Without one taken in, the pair shows the part twice: a tie
    goes on from the base. When it raises, nothing has changed: the loop still waits for it.

    :return: As :func:`step`: ``pair`` and ``gates`` to judge, ``applied`` and ``regenerate``
        None, ``done`` False, ``reason`` None.
    :raises TypeError: For an argument of the wrong type.
    :raises ValueError: For an unknown loop, one that ended, or one that waits for no
        regeneration.
    """
    state = _loop(cast(object, loop))
    _open(state)
    if not state.regenerating or state.asked is None:
        raise ValueError(f"loop {state.id!r} waits for no regeneration: a step asks for one ('regenerate')")
    flaw = cast(dict[str, Any], state.asked["flaw"])
    after_gates = _gate(state)
    after = _close_ups(state, f"closeups_{state.tries}_regenerated")
    question = f"Which shows the part {state.part!r} better, with less {str(flaw['defect']).replace('_', ' ')}?"
    made = _pair(state.before, after, question, out_dir=str(state.out / f"pair_{state.tries}_regenerated"))
    pair = {key: made[key] for key in _PAIR_KEYS}
    regressed = _regressed(state.gates, after_gates)
    state.pending = {"flaw": flaw, "steps": [state.asked["step"]], "gates": after_gates, "after": after,
                     "pair": pair, "regressed": regressed, "regenerated": True}
    state.regenerating, state.asked = False, None
    gates = {"before": state.gates["passed"], "after": after_gates["passed"], "regressed": regressed}
    return {**_NOTHING, "pair": pair, "gates": gates, "done": False}


@returns("loop", "packet", "checkpoint", "closeups", nested={"packet": _PACKET_KEYS})
def rebase(loop: str) -> dict[str, Any]:
    """
    Take the scene as it is as loop ``loop``'s new base, unjudged: a person's own edit. The
    checkpoint, Gate 1, the close-ups and the packet are made again. It is refused when a Gate 1
    check the base passed fails now, and while a regeneration waits (:func:`take_regeneration`
    judges that). When it raises, nothing has changed.

    :return: As :func:`begin`.
    :raises ValueError: For an unknown loop, one that ended, one with a step waiting for
        :func:`decide` or a regeneration waiting for :func:`take_regeneration`, or a Gate 1
        regression (naming the checks).
    """
    state = _loop(cast(object, loop))
    _open(state)
    if state.pending is not None:
        raise ValueError(f"loop {state.id!r} has a step waiting for decide: decide it before rebasing")
    if state.regenerating:
        raise ValueError(f"loop {state.id!r} waits for its regeneration: judge it with take_regeneration, which "
                         "keeps it only when it passes Gate 1 and wins its pair")
    versions = state.versions + 1
    gates = _gate(state)
    regressed = _regressed(state.gates, gates)
    if regressed:
        raise ValueError(f"loop {state.id!r}: the scene fails Gate 1 checks its base passed ({', '.join(regressed)}); "
                         "a base must not regress: undo the edit, or abandon the loop")
    before = _close_ups(state, f"closeups_{state.tries}_rebased_{versions}")
    packet, measured = _packet(state, versions), _measure(state, gates)
    _ = _push(state.base, summary=False)
    state.evidence = measured
    state.versions, state.version = versions, f"{state.asset}@{state.id}.{versions}"
    state.gates, state.before, state.packet = gates, before, packet
    return {"loop": state.id, "packet": state.packet, "checkpoint": state.base, "closeups": state.before}


@returns("loop", "status", "tries", "restored")
def abandon(loop: str) -> dict[str, Any]:
    """
    End loop ``loop``: restore its base, undoing a step waiting for :func:`decide`, and drop its
    checkpoint. A paid regeneration waiting to be judged (asked for by :func:`step`, or taken in by
    :func:`take_regeneration`) is not undone: the scene stays as it is, the regeneration in it. A
    step waiting for decide is logged in ``loop_steps``, not kept, and counted (a regeneration's
    try was counted when it was asked for).

    :return: ``loop``, ``status`` (``abandoned``), ``tries`` and ``restored`` (whether the base
        came back; False when a paid regeneration was kept in the scene).
    :raises ValueError: For an unknown loop, or one that ended. When it raises, nothing has
        changed.
    """
    state = _loop(cast(object, loop))
    _open(state)
    keep = state.regenerating or bool(state.pending is not None and state.pending.get("regenerated"))
    tries = _abandoned(state, "abandoned before it was decided")
    if not keep:
        _restore(state.base)
    state.tries = tries
    _end(state, "abandoned", written=True)
    return {"loop": state.id, "status": state.status, "tries": state.tries, "restored": not keep}
