# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
Animation setup in Unreal (gap list 6, G65a): a UE5 export's IK rig, a retargeter from another
export's skeleton with its animations retargeted, and a Control Rig, made in Unreal Editor 5.9
from the export's retarget chains (``agent.export.export_asset(chains=True)``, which writes
``agent.rig.export_chains``' ``<name>.chains.json``) and judged, in a report that reads like
``perf.report``'s: ``passed``, then each check's ``name``, ``passed``, ``value`` and ``limit``.

``setup`` runs ``anim_ue.py`` in one headless editor run (each export's own import script
first) and judges what it reads with ``evaluate``, which needs no Unreal. Blender-free: it runs
from any Python 3.11+. The editor runs as ``ue.run_script`` runs it: sandboxed, on the engine's
own Zen server (which must already run), alone (it takes 10-20 GB). ``setup`` holds the GPU
(``agent_labels.gpu.lock("unreal")``) for the run, first asking the critic worker to unload its
models, as ``gym.run`` does.

What is made, beside the export's mesh (the gap list 6 decisions document, Tasks 159 and 160's
discovery, says what 5.9's Python reaches; the locomotion Anim Blueprint and the motion-matching
assets need the plugins' C++):

- ``IK_<name>``: an IK rig on the mesh: the chains' root as its retarget root, every chain a
  retarget chain, and a full-body IK solver with a goal (``<bone>_goal``) on each limb's end, its
  root pinned to its input (Unreal's default drags the pelvis toward stretched goals).
- With ``retarget_from``, the source export gets its own ``IK_<source>``, and the target an
  ``RTG_<source>_to_<name>`` retargeter between them: Unreal's default ops (pelvis motion, FK
  chains, IK, root motion, curves), the pelvis motion scaled by the legs' lengths (thigh to calf
  to foot at rest, as ``pelvis_path`` measures) where Unreal scales it by the pelvis heights,
  chains mapped by name (the chains' names are the same for
  every rig ``agent.rig.export_chains`` reads). Every animation the source export imported is
  retargeted, once each, to ``Animations/<source>/`` in the target's folder (copies made before
  replaced).
- ``CR_<name>``: a Control Rig on the mesh: an FK control (``<bone>_fk``) on each bone, parented
  as the bones are, set on them; and on each limb an IK control on its end (``<bone>_ik``), a
  pole control (``<bone>_pole``, out from its middle joint the way it bends) and a blend
  (``<chain>_IK``, 0: FK, 1: IK; 0 at first), solved by a two-bone IK.
- With ``locomotion`` (Task 160), of the clips it names (each action's retargeted copy, else the
  target's own import of it): ``ABP_<name>_Locomotion``, an Anim Blueprint whose AnimGraph plays a
  state machine ``LOCOMOTION_MACHINE`` of ``LOCOMOTION_STATES`` on a ``Speed`` variable (cm/s):
  Idle and Walk switch at ``WALK_SPEED``, Walk and Run at ``RUN_SPEED``, each a
  ``LOCOMOTION_BLEND`` s cross-fade; and ``PSS_<name>`` and ``PSD_<name>``, a motion-matching
  (PoseSearch) schema of each foot's place and velocity and the pelvis's path (its place at each
  of ``PELVIS_OFFSETS`` and its velocity) and a database of the clips searched by brute force, its
  index built. Their plugin, ``MOTION_PLUGIN``, is built in the project with the runtime's (it
  needs Unreal's PoseSearch, which a project gets only with it).

The checks:

- ``ik_rig`` (and ``source_ik_rig``): Unreal calls it valid, with no error.
- ``retargeter``: Unreal calls it ready, with no error and no op that cannot run.
- ``clips``: with a source, it has at least one animation to retarget.
- Per clip (``clip.<action>.*``): ``retargeted`` (the batch's status ``RETARGETED``); then
  ``frames`` (as many as the source's); ``pelvis_path``: the target's pelvis follows the
  source's, scaled by their legs' lengths (thigh to calf to foot at rest, both legs averaged).
  Each pelvis is measured from its first frame; the largest distance between the target's and
  the scaled source's, as a share of the scaled source's extent (its farthest point from its
  first frame, at least ``MIN_EXTENT``), is at most ``PATH_TOLERANCE``; ``feet``: in every
  frame, each leg's bones (and the root) are numbers, scaled by more than ``MIN_SCALE`` and
  apart by more than ``MIN_SEGMENT``.
- ``control_rig.compiled``; then, from the rig run in the editor: ``control_rig.rest`` (with
  every control at rest, no bone more than ``REST_TOLERANCE`` from its reference pose),
  ``control_rig.fk.<arm>`` (turning the arm's FK control moves its hand more than ``FK_MOVE``)
  and ``control_rig.ik.<limb>`` (with the blend at 1, moving the IK control brings the limb's
  end to it, within ``IK_TOLERANCE``).
- With ``locomotion`` (asked for, or in the record): ``locomotion.compiled``;
  ``locomotion.states`` (the machine and its states, in order); ``locomotion.clips`` (each state
  plays its action's clip: the retargeted copy the record lists, else the target's own import,
  which the report then lists in ``shadowed``);
  ``locomotion.transitions`` (the four rules, ``Speed > 10`` and so on, each with its cross-fade);
  ``locomotion.play`` (played from rest for a second at each of a few speeds, which reach every
  state, it settles in ``state_at``'s state); ``motion.schema`` (its channels as above);
  ``motion.database`` (built, with poses, of the three clips); ``motion.match.<state>`` (a query
  built from each state's clip's first pose finds a pose of that clip, within
  ``MATCH_TOLERANCE`` s of its start, a looping clip's end counting as its start). Asked for
  and missing from the record, they all fail.

Distances are in Unreal's centimetres.
"""

from __future__ import annotations

import itertools
import json
import math
import shutil
import sys
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, cast

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import gym  # beside this file; it puts scripts/modules (agent_labels) on the path
import roundtrip  # beside this file
import ue  # beside this file
from agent_labels import gpu  # scripts/modules

__all__ = ("ANIM_FILE", "ANIM_FORMAT", "BLEND_TOLERANCE", "CHAINS_FORMAT", "FK_MOVE", "IK_TOLERANCE",
           "LOCOMOTION_BLEND", "LOCOMOTION_MACHINE", "LOCOMOTION_STATES", "MATCH_TOLERANCE", "MIN_EXTENT",
           "MIN_SCALE", "MIN_SEGMENT", "MOTION_PLUGIN", "PATH_TOLERANCE", "PELVIS_OFFSETS", "REST_TOLERANCE",
           "RUN_SPEED", "WALK_SPEED", "evaluate", "setup", "state_at")

#: The record ``anim_ue.py`` writes.
ANIM_FORMAT = "AGENT_ANIM"
#: The report ``setup`` writes beside the target's manifest.
ANIM_FILE = "anim.json"
#: What an export's manifest says it is (``agent.export.MANIFEST_FORMAT``).
MANIFEST_FORMAT = "agent.export/1"
#: What its chains file says it is (``agent.rig.CHAINS_FORMAT``).
CHAINS_FORMAT = "agent.chains"
#: The pelvis path's largest departure, as a share of its extent.
PATH_TOLERANCE = 0.05
#: The least extent a pelvis path is measured against, cm: a still pelvis must stay still.
MIN_EXTENT = 1.0
#: A Control Rig at rest: the most any bone may be off its reference pose, cm.
REST_TOLERANCE = 0.01
#: A limb's IK: the most its end may be off its IK control, cm.
IK_TOLERANCE = 0.1
#: An arm's FK turn must move its hand more than this, cm.
FK_MOVE = 1.0
#: Two leg bones closer than this in a frame have collapsed, cm.
MIN_SEGMENT = 1e-3
#: A leg bone scaled by this or less has collapsed.
MIN_SCALE = 1e-4
#: The most foot problems a clip's summary lists.
_LISTED = 12
#: The locomotion Anim Blueprint's states, in order, and its state machine's name.
LOCOMOTION_STATES = ("Idle", "Walk", "Run")
LOCOMOTION_MACHINE = "Locomotion"
#: Speeds (cm/s) past which Idle turns to Walk and Walk to Run; each transition's cross-fade (s).
WALK_SPEED = 10.0
RUN_SPEED = 300.0
LOCOMOTION_BLEND = 0.2
#: Seconds a transition's cross-fade read back may differ from ``LOCOMOTION_BLEND`` (a float's).
BLEND_TOLERANCE = 1e-4
#: Seconds from now of the pelvis's places the motion-matching schema matches: its path.
PELVIS_OFFSETS = (-0.4, -0.2, 0.0)
#: The plugin that makes the motion-matching database (it needs Unreal's PoseSearch).
MOTION_PLUGIN = "BlenderAgentMotionMatching"
#: Seconds from the query's time within which a motion-matching query must find its own pose.
MATCH_TOLERANCE = 0.1


def _check(name: str, value: object, limit: object, passed: bool) -> dict[str, Any]:
    return {"name": name, "passed": passed, "value": value, "limit": limit}


def _number(value: object) -> float | None:
    """``value`` as a finite float; None for anything else (a bool, NaN, a string)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return None
    return float(value)


def _mapping(value: object) -> Mapping[str, Any]:
    """``value`` if it is a mapping; an empty one for anything else."""
    if isinstance(value, Mapping):
        return cast(Mapping[str, Any], value)
    return {}


def _point(value: object) -> list[float] | None:
    """``value`` as three finite floats; None for anything else."""
    if not isinstance(value, Sequence) or isinstance(value, str) or len(value) != 3:
        return None
    point = [_number(c) for c in value]
    return None if any(c is None for c in point) else cast(list[float], point)


def _rig_check(name: str, rig: object) -> dict[str, Any]:
    data = _mapping(rig)
    errors = [str(e) for e in cast(Sequence[object], data.get("errors") or [])]
    passed = data.get("valid") is True and not errors
    return _check(name, "valid" if passed else "; ".join(errors) or "invalid", "valid", passed)


def _retargeter_check(retargeter: object) -> dict[str, Any]:
    data = _mapping(retargeter)
    problems = [str(e) for e in cast(Sequence[object], data.get("errors") or [])]
    problems += [f"op {o} cannot run" for o in cast(Sequence[object], data.get("ops_that_cannot_run") or [])]
    passed = data.get("ready") is True and not problems
    return _check("retargeter", "ready" if passed else "; ".join(problems) or "not ready", "ready", passed)


def _leg_length(rest: Mapping[str, Any], legs: Sequence[Mapping[str, Any]]) -> float | None:
    """Thigh to calf to foot at rest, averaged over ``legs``; None if any is unknown."""
    lengths: list[float] = []
    for leg in legs:
        start, mid, end = (_point(rest.get(str(leg.get(k)))) for k in ("start", "mid", "end"))
        if start is None or mid is None or end is None:
            return None
        lengths.append(math.dist(start, mid) + math.dist(mid, end))
    return sum(lengths) / len(lengths) if lengths else None


def _path(pose: Mapping[str, Any], bone: str) -> list[list[float] | None]:
    """``bone``'s place in each frame, from its first frame's (None where it is no number)."""
    places = [_point(p) for p in cast(Sequence[object], _mapping(pose.get("positions")).get(bone) or [])]
    first = places[0] if places else None
    if first is None:
        return [None] * len(places)
    return [None if p is None else [c - f for c, f in zip(p, first, strict=True)] for p in places]


def _pelvis(source: Mapping[str, Any], target: Mapping[str, Any], roots: tuple[str, str],
            scale: float | None) -> dict[str, Any]:
    """How far the target's pelvis is from the source's path scaled by ``scale`` (module notes)."""
    if scale is None:
        return {"error": None, "extent": None, "share": None}
    were, are = _path(source, roots[0]), _path(target, roots[1])
    count = min(len(were), len(are))
    if not count:
        return {"error": None, "extent": None, "share": None}
    error = extent = 0.0
    for was, now in zip(were[:count], are[:count], strict=True):
        if was is None or now is None:
            return {"error": None, "extent": None, "share": None}
        scaled = [scale * c for c in was]
        error = max(error, math.dist(now, scaled))
        extent = max(extent, math.hypot(*scaled))
    return {"error": round(error, 6), "extent": round(extent, 6), "share": round(error / max(extent, MIN_EXTENT), 6)}


def _feet(pose: Mapping[str, Any], root: str, legs: Sequence[Mapping[str, Any]]) -> list[str]:
    """What is wrong with the legs' bones (and the root) in each frame (module notes)."""
    frames = _number(pose.get("frames"))
    count = int(frames) if frames is not None and frames > 0 else 0
    positions = _mapping(pose.get("positions"))
    scales = _mapping(pose.get("scales"))
    problems: list[str] = []
    if not count:
        return [f"no frames ({pose.get('frames')!r})"]
    bones = list(dict.fromkeys([root, *(str(leg.get(k)) for leg in legs for k in ("start", "mid", "end"))]))
    for bone in bones:
        if len(cast(Sequence[object], positions.get(bone) or [])) != count or \
                len(cast(Sequence[object], scales.get(bone) or [])) != count:
            problems.append(f"{bone}: not sampled in each of {count} frames")
    if problems:
        return problems
    for frame in range(count):
        places = {bone: _point(positions[bone][frame]) for bone in bones}
        for bone in bones:
            scale = _number(scales[bone][frame])
            if places[bone] is None:
                problems.append(f"{bone} frame {frame}: its place is not a number")
            elif scale is None or scale <= MIN_SCALE:
                problems.append(f"{bone} frame {frame}: scaled by {scales[bone][frame]!r}")
        for leg in legs:
            joints = [str(leg.get(k)) for k in ("start", "mid", "end")]
            for a, b in itertools.pairwise(joints):
                pa, pb = places[a], places[b]
                if pa is not None and pb is not None and math.dist(pa, pb) <= MIN_SEGMENT:
                    problems.append(f"{a}-{b} frame {frame}: {math.dist(pa, pb):.6f} cm long")
    return problems


def _clip(clip: Mapping[str, Any], legs: Mapping[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """One retargeted clip's summary and checks."""
    action = str(clip.get("action"))
    status = str(clip.get("status"))
    summary: dict[str, Any] = {"action": action, "path": clip.get("path"), "status": status,
                               "reason": clip.get("reason") or ""}
    name = f"clip.{action}"
    if status != "RETARGETED":
        reason = f"{status}: {clip.get('reason')}" if clip.get("reason") else status
        return summary, [_check(f"{name}.retargeted", reason, "RETARGETED", False)]
    checks = [_check(f"{name}.retargeted", status, "RETARGETED", True)]
    source = cast(Mapping[str, Any], clip.get("source_pose") or {})
    target = cast(Mapping[str, Any], clip.get("pose") or {})
    source_legs = cast(Sequence[Mapping[str, Any]], legs.get("source") or [])
    target_legs = cast(Sequence[Mapping[str, Any]], legs.get("target") or [])
    frames, source_frames = target.get("frames"), source.get("frames")
    checks.append(_check(f"{name}.frames", frames, source_frames,
                         _number(frames) is not None and frames == source_frames))
    source_length = _leg_length(cast(Mapping[str, Any], source.get("rest") or {}), source_legs)
    target_length = _leg_length(cast(Mapping[str, Any], target.get("rest") or {}), target_legs)
    scale = (target_length / source_length if source_length and target_length and source_length > MIN_SEGMENT
             else None)
    pelvis = _pelvis(source, target, (str(legs.get("source_root")), str(legs.get("target_root"))), scale)
    share = pelvis["share"]
    checks.append(_check(f"{name}.pelvis_path", share, PATH_TOLERANCE, share is not None and share <= PATH_TOLERANCE))
    feet = _feet(target, str(legs.get("target_root")), target_legs)
    checks.append(_check(f"{name}.feet", len(feet), 0, not feet))
    summary.update(frames=frames, source_frames=source_frames, scale=None if scale is None else round(scale, 6),
                   pelvis=pelvis, feet=feet[:_LISTED])
    return summary, checks


def _control_rig(rig: object) -> list[dict[str, Any]]:
    data = _mapping(rig)
    compiled = data.get("compiled") is True
    checks = [_check("control_rig.compiled", data.get("compiled"), True, compiled)]
    if not compiled:
        return checks
    if not isinstance(data.get("check"), Mapping):
        return [*checks, _check("control_rig.check", None, "run in the editor", False)]
    run = _mapping(data.get("check"))
    rest = _number(run.get("rest"))
    checks.append(_check("control_rig.rest", run.get("rest"), REST_TOLERANCE, rest is not None and rest <= REST_TOLERANCE))
    fk, ik = _mapping(run.get("fk")), _mapping(run.get("ik"))
    if not fk:
        checks.append(_check("control_rig.fk", None, FK_MOVE, False))
    for chain, moved in fk.items():
        value = _number(moved)
        checks.append(_check(f"control_rig.fk.{chain}", moved, FK_MOVE, value is not None and value > FK_MOVE))
    if not ik:
        checks.append(_check("control_rig.ik", None, IK_TOLERANCE, False))
    for chain, off in ik.items():
        value = _number(off)
        checks.append(_check(f"control_rig.ik.{chain}", off, IK_TOLERANCE, value is not None and value <= IK_TOLERANCE))
    return checks


def state_at(speed: float) -> str:
    """The state the locomotion Anim Blueprint settles in from rest at ``speed`` (cm/s): Run past
    ``RUN_SPEED``, Walk past ``WALK_SPEED``, else Idle (its rules are strict comparisons)."""
    return "Run" if speed > RUN_SPEED else "Walk" if speed > WALK_SPEED else "Idle"


def _number_text(value: float) -> str:
    """``value`` as a rule reads it: 10, not 10.0."""
    return f"{value:g}"


#: The locomotion state machine's transitions: from, to, comparison and threshold.
_TRANSITIONS = (("Idle", "Walk", ">", WALK_SPEED), ("Walk", "Idle", "<", WALK_SPEED),
                ("Walk", "Run", ">", RUN_SPEED), ("Run", "Walk", "<", RUN_SPEED))


def _sources(readback: Mapping[str, Any]) -> tuple[dict[object, object], Mapping[str, Any]]:
    """The retargeted copies the record lists, by action, and the target's own imports, by action."""
    copies: dict[object, object] = {}
    for item in cast(Sequence[object], readback.get("clips") or []):
        clip = _mapping(item)
        if clip.get("path"):
            copies[clip.get("action")] = clip.get("path")
    return copies, _mapping(_mapping(readback.get("locomotion")).get("imported"))


def _expected_clips(readback: Mapping[str, Any], actions: Mapping[str, Any]) -> dict[str, object]:
    """Each state's clip, as ``anim_ue.locomotion_clips`` picks it from ``actions`` (state to
    action): the action's retargeted copy the record lists, else the target's own import (None
    for neither)."""
    copies, imported = _sources(readback)
    return {str(state): copies.get(action) or imported.get(str(action)) for state, action in actions.items()}


def _shadowed(readback: Mapping[str, Any], actions: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Each state whose action the target imported itself and has a retargeted copy of too: its
    ``state``, ``action``, the ``copy`` it plays and the ``import`` that copy shadows."""
    copies, imported = _sources(readback)
    return [{"state": str(state), "action": str(action), "copy": copies[action], "import": imported[str(action)]}
            for state, action in actions.items() if copies.get(action) and imported.get(str(action))]


def _locomotion(value: object, clips_wanted: Mapping[str, object]) -> list[dict[str, Any]]:
    """The locomotion Anim Blueprint's checks (module notes); ``clips_wanted``: each state's clip."""
    loco = _mapping(value)
    checks = [_check("locomotion.compiled", loco.get("compiled"), True, loco.get("compiled") is True)]
    states = cast(object, loco.get("states"))
    machine = {"machine": loco.get("machine"), "states": states}
    want = {"machine": LOCOMOTION_MACHINE, "states": list(LOCOMOTION_STATES)}
    checks.append(_check("locomotion.states", machine, want, machine == want))
    clips = cast(object, loco.get("clips"))
    names = cast(list[object], states) if isinstance(states, list) else None
    paths = cast(list[object], clips) if isinstance(clips, list) else None
    played = (dict(zip(map(str, names), map(str, paths)))
              if names is not None and paths is not None and len(names) == len(paths) else None)
    wanted = dict(clips_wanted)
    checks.append(_check("locomotion.clips", played, wanted,
                         bool(wanted) and all(wanted.values()) and played == wanted))
    read: list[str] = []
    for item in cast(Sequence[object], loco.get("transitions") or []):
        got = _mapping(item)
        blend = _number(got.get("blend"))
        near = blend is not None and abs(blend - LOCOMOTION_BLEND) <= BLEND_TOLERANCE
        read.append(f"{got.get('from')}->{got.get('to')}: {got.get('rule')}"
                    f" ({_number_text(LOCOMOTION_BLEND) if near else got.get('blend')} s)")
    rules = [f"{a}->{b}: Speed {op} {_number_text(speed)} ({_number_text(LOCOMOTION_BLEND)} s)"
             for a, b, op, speed in _TRANSITIONS]
    checks.append(_check("locomotion.transitions", read, rules, sorted(read) == sorted(rules)))
    play = _mapping(loco.get("play"))
    speeds = [_number(s) for s in cast(Sequence[object], play.get("speeds") or [])]
    expected = [state_at(s) if s is not None else None for s in speeds]
    reached = cast(object, play.get("states"))
    checks.append(_check("locomotion.play", dict(zip(map(str, speeds), cast(list[object], reached)))
                         if isinstance(reached, list) else reached,
                         dict(zip(map(str, speeds), expected)),
                         set(expected) >= set(LOCOMOTION_STATES) and reached == expected))
    return checks


def _match_offset(match: Mapping[str, Any]) -> float | None:
    """Seconds between a match's time and its query's, a clip's end counting as its start (None
    for a match without both times)."""
    found, time, length = _number(match.get("found_time")), _number(match.get("time")), _number(match.get("length"))
    if found is None or time is None:
        return None
    apart = abs(found - time)
    if length is not None and length > 0:
        apart %= length
        apart = min(apart, length - apart)
    return apart


def _motion(value: object, wanted: Mapping[str, object]) -> list[dict[str, Any]]:
    """The motion-matching database's checks (module notes); ``wanted``: each state's clip."""
    mm = _mapping(value)
    feet = [str(f) for f in cast(Sequence[object], mm.get("feet") or [])]
    pelvis = mm.get("pelvis")
    channels = ([c for foot in feet for c in (f"Position {foot} +0.00", f"Velocity {foot} +0.00")]
                + [f"Position {pelvis} {offset:+.2f}" for offset in PELVIS_OFFSETS] + [f"Velocity {pelvis} +0.00"])
    checks = [_check("motion.schema", mm.get("channels"), channels,
                     bool(feet) and bool(pelvis) and mm.get("channels") == channels)]
    clips = cast(object, mm.get("clips"))
    poses = _number(mm.get("poses"))
    built = {"built": mm.get("built"), "poses": mm.get("poses"), "clips": clips}
    want = {"built": True, "poses": "over 0", "clips": sorted(map(str, wanted.values()))}
    matches = {str(_mapping(m).get("state")): _mapping(m) for m in cast(Sequence[object], mm.get("matches") or [])}
    checks.append(_check("motion.database", built, want,
                         mm.get("built") is True and poses is not None and poses > 0 and isinstance(clips, list)
                         and sorted(map(str, cast(list[object], clips))) == want["clips"]))
    for state in LOCOMOTION_STATES:
        match = matches.get(state)
        found = None if match is None else match.get("found")
        offset = None if match is None else _match_offset(match)
        checks.append(_check(f"motion.match.{state}", {"clip": found, "seconds_off": offset},
                             {"clip": wanted.get(state), "seconds_off": f"at most {MATCH_TOLERANCE}"},
                             match is not None and bool(found) and found == match.get("clip") == wanted.get(state)
                             and offset is not None and offset <= MATCH_TOLERANCE))
    return checks


def evaluate(readback: Mapping[str, Any], *, locomotion: Mapping[str, str] | None = None) -> dict[str, Any]:
    """
    Judge ``anim_ue.py``'s record of an animation setup (module notes), without Unreal.

    :param readback: ``anim_ue.py``'s record (format ``ANIM_FORMAT``).
    :param locomotion: The locomotion option the setup was given (each of ``LOCOMOTION_STATES``
        mapped to an action): its checks are made, and fail if the record has no locomotion. None:
        they are made only if the record has locomotion, of the actions it names.
    :return: ``passed`` (every check passed), ``name``, ``source`` (the retargeted-from export's
        name, or None), ``clips`` (each ``action``, ``path``, ``status``, ``reason``; a
        retargeted one also ``frames``, ``source_frames``, ``scale`` (target leg length over
        source's), ``pelvis`` (``error`` and ``extent`` in cm, and their ``share``) and ``feet``
        (the first problems found)), ``shadowed`` (each state whose action the target imported
        itself and has a retargeted copy of: ``state``, ``action``, the ``copy`` it plays, the
        ``import`` it does not) and ``checks`` (each ``name``, ``passed``, ``value``, ``limit``).
    :raises TypeError: For a readback or ``locomotion`` that is no mapping.
    :raises ValueError: For a readback that is not ``anim_ue.py``'s.
    :raises RuntimeError: For a readback that carries Unreal's error.
    """
    if not isinstance(cast(object, readback), Mapping):
        raise TypeError(f"readback must be anim_ue.py's record (a mapping), not {type(readback).__name__}")
    if locomotion is not None and not isinstance(cast(object, locomotion), Mapping):
        raise TypeError(f"locomotion must map states to actions, not {type(locomotion).__name__}")
    if readback.get("format") != ANIM_FORMAT:
        raise ValueError(f"readback is not anim_ue.py's record: its format is {readback.get('format')!r}, "
                         f"not {ANIM_FORMAT!r}")
    if readback.get("error"):
        raise RuntimeError(f"the animation setup failed in Unreal: {readback['error']}")
    checks = [_rig_check("ik_rig", readback.get("ik_rig"))]
    clips: list[dict[str, Any]] = []
    if readback.get("source") is not None:
        checks.append(_rig_check("source_ik_rig", readback.get("source_ik_rig")))
        checks.append(_retargeter_check(readback.get("retargeter")))
        listed = cast(Sequence[Mapping[str, Any]], readback.get("clips") or [])
        checks.append(_check("clips", len(listed), "at least 1", bool(listed)))
        legs = cast(Mapping[str, Any], readback.get("legs") or {})
        for clip in listed:
            summary, more = _clip(clip, legs)
            clips.append(summary)
            checks += more
    checks += _control_rig(readback.get("control_rig"))
    shadowed: list[dict[str, Any]] = []
    if locomotion is not None or readback.get("locomotion") is not None or readback.get("motion") is not None:
        actions = locomotion if locomotion is not None else _mapping(_mapping(readback.get("locomotion")).get("actions"))
        expected = _expected_clips(readback, actions)
        shadowed = _shadowed(readback, actions)
        checks += _locomotion(readback.get("locomotion"), expected)
        checks += _motion(readback.get("motion"), expected)
    return {"passed": all(c["passed"] for c in checks), "name": readback.get("name"),
            "source": readback.get("source"), "clips": clips, "shadowed": shadowed, "checks": checks}


def _export(value: object, what: str) -> tuple[Path, dict[str, Any], Path]:
    """An export's manifest path, manifest and chains file, refused (naming ``what``) unless it
    is a UE5 skeletal export's with its chains and unit-scale bones."""
    if not isinstance(value, (str, Path)):
        raise TypeError(f"{what} must be a path, not {type(value).__name__}")
    path = Path(value).expanduser().resolve()
    if not path.is_file():
        raise ValueError(f"{what}: no file at {path}")
    data = cast(object, json.loads(path.read_text(encoding="utf-8")))
    if not isinstance(data, dict):
        raise TypeError(f"{what}: {path} holds {type(data).__name__}, not an export manifest")
    manifest = cast(dict[str, Any], data)
    if manifest.get("format") != MANIFEST_FORMAT or manifest.get("target") != "UE5":
        raise ValueError(f"{what}: {path} is no UE5 export's manifest ({MANIFEST_FORMAT})")
    if manifest.get("kind") != "skeletal" or not isinstance(manifest.get("script"), str):
        raise ValueError(f"{what}: {path} names no skeletal mesh and import script (an animation setup needs a "
                         "skeleton)")
    chains = manifest.get("chains")
    if not isinstance(chains, str) or not chains:
        raise ValueError(f"{what}: {path} lists no retarget chains: export it with chains=True")
    units = manifest.get("units")
    if not isinstance(units, dict) or cast(dict[str, Any], units).get("unit_bones") is not True:
        raise ValueError(f"{what}: {path}'s skeleton keeps the unit scale on its root bone, which Unreal's IK "
                         "retargeter strips (a clip retargeted from it comes out at 1/100 of its size): export it "
                         "with unit_bones=True")
    file = path.parent / chains
    if Path(chains).name != chains or not file.is_file():
        raise ValueError(f"{what}: {path} lists its chains as {chains!r}, and there is no such file beside it")
    listed = cast(object, json.loads(file.read_text(encoding="utf-8")))
    if not isinstance(listed, dict) or cast(dict[str, Any], listed).get("format") != CHAINS_FORMAT:
        raise ValueError(f"{what}: {file} holds no retarget chains ({CHAINS_FORMAT})")
    if not isinstance(manifest.get("name"), str) or not manifest["name"]:
        raise ValueError(f"{what}: {path} names no asset")
    return path, manifest, file


def _locomotion_states(value: object, exports: Sequence[Mapping[str, Any]]) -> dict[str, str]:
    """``locomotion`` checked: each state's action, one of ``exports``' animations."""
    if not isinstance(value, Mapping):
        raise TypeError(f"locomotion must map Idle, Walk and Run to actions, not {type(value).__name__}")
    states = cast(Mapping[object, object], value)
    if set(states) != set(LOCOMOTION_STATES):
        raise ValueError(f"locomotion: its states must be Idle, Walk and Run, not {', '.join(map(str, states))}")
    actions = {str(a.get("action")) for m in exports for a in cast(Sequence[Mapping[str, Any]], m.get("animations") or [])
               if isinstance(cast(object, a), Mapping)}
    names = " and ".join(repr(m["name"]) for m in exports)
    found: dict[str, str] = {}
    for state in LOCOMOTION_STATES:
        action = states[state]
        if not isinstance(action, str) or not action:
            raise TypeError(f"locomotion: the {state} action must be a name, not {action!r}")
        if action not in actions:
            raise ValueError(f"locomotion: the export{'s' if len(exports) > 1 else ''} {names} "
                             f"{'have' if len(exports) > 1 else 'has'} no animation {action!r} (for {state})")
        found[state] = action
    return found


def setup(manifest_path: str | Path, *, retarget_from: str | Path | None = None,
          project: str | Path | None = None, locomotion: Mapping[str, str] | None = None) -> dict[str, Any]:
    """
    Import the UE5 skeletal export at ``manifest_path`` into Unreal with its own script and make
    its IK rig, Control Rig and, with ``retarget_from`` (another such export, imported too), a
    retargeter from that export's skeleton with all its animations retargeted (module notes), in
    one headless run; judge them (``evaluate``) and write it all to ``anim.json`` beside the
    manifest. Arguments are refused before Unreal starts; a run that fails leaves ``anim.json`` as
    it was (the assets it made before it failed stay, and the next run replaces them).

    :param manifest_path: The export's ``manifest.json`` (exported with ``chains=True`` and
        ``unit_bones=True``: the retargeter strips bone scale, so a skeleton keeping the unit
        scale on its root bone retargets at 1/100 of its size).
    :param retarget_from: The source export's ``manifest.json`` (also with ``chains=True`` and
        ``unit_bones=True``, its animations exported); None: no retargeting.
    :param project: The Unreal project's folder; None: ``roundtrip.DEFAULT_PROJECT``.
    :param locomotion: Each of ``LOCOMOTION_STATES`` mapped to an action of an animation the
        exports have: the locomotion Anim Blueprint and the motion-matching database are made of
        those clips (each action's retargeted copy, or the target's own import of it), with
        ``MOTION_PLUGIN`` built in the project too (module notes). None: neither is made.
    :return: ``evaluate``'s report, with ``assets`` (the paths of the ``ik_rig``,
        ``source_ik_rig``, ``retargeter``, ``control_rig`` (None for one not made) and the
        retargeted ``clips``; with ``locomotion``, also the ``locomotion`` Anim Blueprint's and
        the ``motion_database``'s and ``motion_schema``'s), ``path`` (``anim.json``) and ``log``
        (the editor's).
    :raises TypeError: For arguments of the wrong type, or a manifest that holds no JSON object.
    :raises ValueError: For a file that is no UE5 skeletal export's manifest, one with no chains
        file, a ``retarget_from`` export with the target's name, or a ``locomotion`` whose states
        are not ``LOCOMOTION_STATES`` or that names an action neither export has.
    :raises RuntimeError: If the engine's own Zen server is not running, the plugin does not
        build, or Unreal reads nothing back or fails.
    """
    if project is not None and not isinstance(cast(object, project), (str, Path)):
        raise TypeError(f"project must be a folder, not {type(project).__name__}")
    if retarget_from is not None and not isinstance(cast(object, retarget_from), (str, Path)):
        raise TypeError(f"retarget_from must be a path, not {type(retarget_from).__name__}")
    path, manifest, chains = _export(manifest_path, "manifest_path")
    source = None if retarget_from is None else _export(retarget_from, "retarget_from")
    if source is not None and (source[0] == path or source[1]["name"] == manifest["name"]):
        raise ValueError(f"retarget_from: {source[0]} is the export {manifest['name']!r} itself, or has its name "
                         "(their IK rigs would be one asset)")
    states = None if locomotion is None else _locomotion_states(
        locomotion, [manifest] if source is None else [source[1], manifest])
    folder = path.parent
    out = folder / ANIM_FILE
    scratch = Path(tempfile.mkdtemp(prefix="agent_anim_"))
    try:
        read = scratch / ANIM_FILE
        args = {"script": str(folder / str(manifest["script"])), "manifest": str(path), "chains": str(chains),
                "out": str(read)}
        if source is not None:
            args.update(source_script=str(source[0].parent / str(source[1]["script"])),
                        source_manifest=str(source[0]), source_chains=str(source[2]))
        if states is not None:
            args["locomotion"] = json.dumps(states)
        with gpu.lock("unreal"):
            gym._unload_critic()  # pyright: ignore[reportPrivateUsage]  (the gym's courtesy to the critic, the same worker)
            project_file = ue.make_project(Path(project or roundtrip.DEFAULT_PROJECT).expanduser(),
                                           plugins=(roundtrip.PLUGIN,) if states is None
                                           else (roundtrip.PLUGIN, MOTION_PLUGIN))
            gym._build(project_file)  # pyright: ignore[reportPrivateUsage]  (the same plugin, the same retry)
            editor = ue.run_script(project_file, HERE / "anim_ue.py", args=args, render=False)
        if not read.is_file():
            raise RuntimeError(f"Unreal read nothing back (exit code {editor.returncode}, log {editor.log}): "
                               f"{'; '.join(editor.errors[:3])}")
        got = cast(object, json.loads(read.read_text(encoding="utf-8")))
        record = cast(dict[str, Any], got) if isinstance(got, dict) else {"error": f"it wrote {type(got).__name__}"}
        if record.get("error"):
            raise RuntimeError(f"the animation setup failed in Unreal: {record['error']} (log {editor.log})")
        verdict = evaluate(record, locomotion=states)
        assets: dict[str, Any] = {key: _mapping(record.get(key)).get("path")
                                  for key in ("ik_rig", "source_ik_rig", "retargeter", "control_rig")}
        clips = cast(Sequence[object], record.get("clips") or [])
        assets["clips"] = [_mapping(c)["path"] for c in clips if _mapping(c).get("path")]
        if states is not None:
            assets.update(locomotion=_mapping(record.get("locomotion")).get("path"),
                          motion_database=_mapping(record.get("motion")).get("path"),
                          motion_schema=_mapping(record.get("motion")).get("schema"))
        _ = out.write_text(json.dumps({**verdict, "assets": assets, "readback": record, "log": str(editor.log)},
                                      indent=1) + "\n", encoding="utf-8")
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    return {**verdict, "assets": assets, "path": str(out), "log": str(editor.log)}
