# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
The animation setup's verdict from a fixture readback, its run's shape with Unreal stubbed, and
``anim_ue.py``'s geometry, with no Unreal or Blender::

    python3 tools/agent/unreal/test_anim.py
"""

import copy
import enum
import json
import math
import os
import sys
import tempfile
import types
import unittest
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))

import anim
import gym
import ue
from agent_labels import gpu  # gym puts scripts/modules on the path

#: Frames in the fixture's walk (its last is its first).
FRAMES = 31
#: The fixture target's legs are this share of the source's.
SCALE = 0.9
LEGS = [{"name": "LeftLeg", "kind": "limb", "start": "thigh_l", "mid": "calf_l", "end": "foot_l", "goal": "foot_l"},
        {"name": "RightLeg", "kind": "limb", "start": "thigh_r", "mid": "calf_r", "end": "foot_r", "goal": "foot_r"}]
#: The source's reference pose: legs 80 cm long (40 + 40), the pelvis 95 cm up.
SOURCE_REST = {"pelvis": [0.0, 0.0, 95.0], "thigh_l": [10.0, 0.0, 90.0], "calf_l": [10.0, 0.0, 50.0],
               "foot_l": [10.0, 0.0, 10.0], "thigh_r": [-10.0, 0.0, 90.0], "calf_r": [-10.0, 0.0, 50.0],
               "foot_r": [-10.0, 0.0, 10.0]}


def bob(frame: int) -> list[float]:
    """The source pelvis's walk, from its rest: 3 cm of sway, 2 cm of bob twice a cycle."""
    turn = 2.0 * math.pi * frame / (FRAMES - 1)
    return [3.0 * math.sin(turn), 0.0, 2.0 * math.cos(2.0 * turn)]


def pose(rest: dict[str, list[float]], scale: float, move: Callable[[int], list[float]] = bob) -> dict[str, Any]:
    """``anim_ue.sample``'s record of a walk on a skeleton ``scale`` times the source's: every bone
    at rest, then carried by the pelvis's walk (``move``, scaled)."""
    placed = {bone: [c * scale for c in at] for bone, at in rest.items()}
    positions = {bone: [[c + scale * m for c, m in zip(at, move(f), strict=True)] for f in range(FRAMES)]
                 for bone, at in placed.items()}
    return {"frames": FRAMES, "positions": positions, "scales": {bone: [1.0] * FRAMES for bone in rest},
            "rest": placed}


def check(found: dict[str, Any], name: str) -> dict[str, Any]:
    return next(c for c in found["checks"] if c["name"] == name)


def failed(found: dict[str, Any]) -> list[str]:
    return [c["name"] for c in found["checks"] if not c["passed"]]


def record(**changes: Any) -> dict[str, Any]:
    """What ``anim_ue.py`` reads from Lyra set up with a walk retargeted from the mannequin."""
    rig = {"root": "pelvis", "chains": ["Spine", "LeftLeg", "RightLeg"], "goals": ["foot_l_goal", "foot_r_goal"],
           "valid": True, "errors": [], "warnings": []}
    data: dict[str, Any] = {
        "format": anim.ANIM_FORMAT, "version": 1, "name": "Lyra", "source": "Mannequin",
        "ik_rig": {**rig, "path": "/Game/Lyra/IK_Lyra.IK_Lyra"},
        "source_ik_rig": {**rig, "path": "/Game/Mannequin/IK_Mannequin.IK_Mannequin"},
        "retargeter": {"path": "/Game/Lyra/RTG_Mannequin_to_Lyra.RTG_Mannequin_to_Lyra",
                       "ops": ["Pelvis Motion", "FK Chains", "Run IK Rig", "Root Motion", "Remap Curves"],
                       "chain_map": {"Spine": "Spine", "LeftLeg": "LeftLeg", "RightLeg": "RightLeg"}, "ready": True,
                       "errors": [], "warnings": [], "ops_that_cannot_run": []},
        "legs": {"source": LEGS, "target": LEGS, "source_root": "pelvis", "target_root": "pelvis"},
        "clips": [{"action": "Walk", "source": "/Game/Mannequin/Animations/A_Walk",
                   "path": "/Game/Lyra/Animations/Mannequin/A_Walk.A_Walk", "status": "RETARGETED", "reason": "",
                   "source_pose": pose(SOURCE_REST, 1.0), "pose": pose(SOURCE_REST, SCALE)}],
        "control_rig": {"path": "/Game/Lyra/CR_Lyra.CR_Lyra", "fk_controls": 79, "ik_controls": 4, "pole_controls": 4,
                        "blend_controls": 4, "nodes": 19, "compiled": True,
                        "check": {"rest": 0.0, "fk": {"LeftArm": 21.0, "RightArm": 21.0},
                                  "ik": {"LeftArm": 0.0, "RightArm": 0.0, "LeftLeg": 0.001, "RightLeg": 0.0}}},
    }
    data.update(changes)
    return data


#: The clips the locomotion fixture plays, by state: the walk retargeted from the mannequin
#: (``record``'s clip), the idle and run Lyra's own imports.
CLIPS = {"Idle": "/Game/Lyra/Animations/A_Idle.A_Idle", "Walk": "/Game/Lyra/Animations/Mannequin/A_Walk.A_Walk",
         "Run": "/Game/Lyra/Animations/A_Run.A_Run"}
#: Lyra's own imports by action: her own walk too, which the retargeted one overrides.
IMPORTED = {"Idle": CLIPS["Idle"], "Walk": "/Game/Lyra/Animations/A_Walk.A_Walk", "Run": CLIPS["Run"]}
#: The locomotion option: each state played by the action of its name.
STATES = {"Idle": "Idle", "Walk": "Walk", "Run": "Run"}


def locomotion(**changes: Any) -> dict[str, Any]:
    """What ``anim_ue.py`` reads from Lyra's locomotion Anim Blueprint, made from ``CLIPS``."""
    data: dict[str, Any] = {
        "path": "/Game/Lyra/ABP_Lyra_Locomotion.ABP_Lyra_Locomotion", "machine": "Locomotion",
        "states": ["Idle", "Walk", "Run"], "clips": list(CLIPS.values()), "wanted": dict(CLIPS), "compiled": True,
        "actions": dict(STATES), "imported": dict(IMPORTED),
        "transitions": [{"from": "Idle", "to": "Walk", "rule": "Speed > 10", "blend": 0.2},
                        {"from": "Walk", "to": "Idle", "rule": "Speed < 10", "blend": 0.2},
                        {"from": "Walk", "to": "Run", "rule": "Speed > 300", "blend": 0.2},
                        {"from": "Run", "to": "Walk", "rule": "Speed < 300", "blend": 0.2}],
        "play": {"speeds": [0.0, 9.0, 11.0, 299.0, 301.0, 1000.0],
                 "states": ["Idle", "Idle", "Walk", "Walk", "Run", "Run"]}}
    data.update(changes)
    return data


def motion(**changes: Any) -> dict[str, Any]:
    """What ``anim_ue.py`` reads from Lyra's motion-matching database of ``CLIPS``."""
    data: dict[str, Any] = {
        "path": "/Game/Lyra/PSD_Lyra.PSD_Lyra", "schema": "/Game/Lyra/PSS_Lyra.PSS_Lyra", "pelvis": "pelvis",
        "feet": ["foot_l", "foot_r"],
        "channels": ["Position foot_l +0.00", "Velocity foot_l +0.00", "Position foot_r +0.00", "Velocity foot_r +0.00",
                     "Position pelvis -0.40", "Position pelvis -0.20", "Position pelvis +0.00", "Velocity pelvis +0.00"],
        "clips": list(CLIPS.values()), "poses": 93, "built": True,
        "matches": [{"state": state, "clip": path, "time": 0.0, "length": 1.0, "found": path, "found_time": 0.0,
                     "cost": 0.1, "pose": i} for i, (state, path) in enumerate(CLIPS.items())]}
    data.update(changes)
    return data


class EvaluateTest(unittest.TestCase):
    def test_a_good_setup_passes(self) -> None:
        """The walk retargeted at 0.9 scale follows the source's pelvis path scaled by the legs'
        lengths (72 cm against 80), its feet whole in every frame; the IK rigs, retargeter and
        Control Rig pass."""
        found = anim.evaluate(record())
        self.assertEqual(failed(found), [])
        self.assertIs(found["passed"], True)
        clip = found["clips"][0]
        self.assertEqual((clip["action"], clip["frames"]), ("Walk", FRAMES))
        self.assertAlmostEqual(clip["scale"], SCALE)
        self.assertAlmostEqual(clip["pelvis"]["error"], 0.0, places=6)
        # The scaled path's extent: its farthest point from its first frame, 0.9 x 4.95 cm.
        self.assertTrue(4.0 < clip["pelvis"]["extent"] < 4.5, clip["pelvis"])
        self.assertEqual(check(found, "clip.Walk.pelvis_path")["limit"], anim.PATH_TOLERANCE)
        names = [c["name"] for c in found["checks"]]
        for name in ("ik_rig", "source_ik_rig", "retargeter", "clip.Walk.retargeted", "clip.Walk.frames",
                     "clip.Walk.feet", "control_rig.compiled", "control_rig.rest", "control_rig.fk.LeftArm",
                     "control_rig.ik.RightLeg"):
            self.assertIn(name, names)

    def test_a_pelvis_off_its_path_fails(self) -> None:
        """A pelvis that moves 10 % more than the legs scale it: past 5 % of its path, it fails;
        at 3 % more, it passes."""
        for stretch, passes in ((1.10, False), (1.03, True)):
            with self.subTest(stretch=stretch):
                data = record()
                data["clips"][0]["pose"] = pose(SOURCE_REST, SCALE, lambda f, s=stretch: [s * c for c in bob(f)])
                found = anim.evaluate(data)
                self.assertEqual(failed(found), [] if passes else ["clip.Walk.pelvis_path"])

    def test_a_still_source_pelvis(self) -> None:
        """A source whose pelvis stays put has no path: the target's must stay put too."""
        data = record()
        data["clips"][0]["source_pose"] = pose(SOURCE_REST, 1.0, lambda _f: [0.0, 0.0, 0.0])
        data["clips"][0]["pose"] = pose(SOURCE_REST, SCALE, lambda _f: [0.0, 0.0, 0.0])
        self.assertEqual(failed(anim.evaluate(data)), [])
        data["clips"][0]["pose"] = pose(SOURCE_REST, SCALE, lambda f: [0.0, 0.0, 1.0 if f else 0.0])
        self.assertEqual(failed(anim.evaluate(data)), ["clip.Walk.pelvis_path"])

    def test_broken_feet_fail(self) -> None:
        """A foot not a number in a frame, a calf collapsed onto its foot, or a foot scaled to 0
        fails the feet check, naming the bone and frame."""
        breaks: list[Callable[[dict[str, Any]], None]] = [
            lambda p: p["positions"]["foot_l"][3].__setitem__(0, float("nan")),
            lambda p: p["positions"]["calf_r"].__setitem__(7, list(p["positions"]["foot_r"][7])),
            lambda p: p["scales"]["foot_r"].__setitem__(9, 0.0),
            lambda p: p["positions"]["thigh_l"][2].__setitem__(2, float("inf")),
        ]
        for index, damage in enumerate(breaks):
            with self.subTest(index=index):
                data = record()
                damage(data["clips"][0]["pose"])
                found = anim.evaluate(data)
                self.assertIn("clip.Walk.feet", failed(found))
                self.assertTrue(found["clips"][0]["feet"], "the problem is named")

    def test_frames_and_status(self) -> None:
        """A copy with another frame count fails; a clip the batch skipped fails once, with its
        reason, and is not measured."""
        data = record()
        short = data["clips"][0]["pose"]
        short["frames"] = FRAMES - 1
        for bone in short["positions"]:
            short["positions"][bone].pop()
            short["scales"][bone].pop()
        self.assertEqual(failed(anim.evaluate(data)), ["clip.Walk.frames"])
        skipped = record()
        skipped["clips"][0].update(status="SKIPPED", reason="no retargeter op can run", path=None)
        del skipped["clips"][0]["pose"]
        found = anim.evaluate(skipped)
        self.assertEqual(failed(found), ["clip.Walk.retargeted"])
        self.assertEqual(check(found, "clip.Walk.retargeted")["value"], "SKIPPED: no retargeter op can run")

    def test_rigs_and_retargeter(self) -> None:
        """An IK rig with an error, or one Unreal calls invalid, fails; so does a retargeter that is
        not ready, has an error, or has an op that cannot run."""
        cases: list[tuple[dict[str, Any], list[str]]] = [
            (record(ik_rig={**record()["ik_rig"], "errors": ["no bone thigh_l"]}), ["ik_rig"]),
            (record(source_ik_rig={**record()["source_ik_rig"], "valid": False}), ["source_ik_rig"]),
            (record(retargeter={**record()["retargeter"], "ready": False}), ["retargeter"]),
            (record(retargeter={**record()["retargeter"], "ops_that_cannot_run": ["Run IK Rig"]}), ["retargeter"]),
        ]
        for data, want in cases:
            with self.subTest(want=want):
                self.assertEqual(failed(anim.evaluate(data)), want)

    def test_no_source(self) -> None:
        """Without a source there is no retargeter and no clip to judge."""
        data = record(source=None, source_ik_rig=None, retargeter=None, clips=[], legs=None)
        found = anim.evaluate(data)
        self.assertEqual(failed(found), [])
        self.assertNotIn("retargeter", [c["name"] for c in found["checks"]])

    def test_control_rig(self) -> None:
        """A Control Rig that does not compile fails (and is not run); at rest every bone must be
        on its reference pose, each arm's FK turn must move its hand, and each IK control must
        bring its limb's end to it."""
        rig = record()["control_rig"]
        cases: list[tuple[dict[str, Any], list[str]]] = [
            ({**rig, "compiled": False, "check": None}, ["control_rig.compiled"]),
            ({**rig, "check": {**rig["check"], "rest": 0.5}}, ["control_rig.rest"]),
            ({**rig, "check": {**rig["check"], "fk": {"LeftArm": 0.0, "RightArm": 21.0}}}, ["control_rig.fk.LeftArm"]),
            ({**rig, "check": {**rig["check"], "ik": {**rig["check"]["ik"], "LeftLeg": 2.0}}}, ["control_rig.ik.LeftLeg"]),
        ]
        for value, want in cases:
            with self.subTest(want=want):
                self.assertEqual(failed(anim.evaluate(record(control_rig=value))), want)

    def test_locomotion_and_motion_matching_pass(self) -> None:
        """A locomotion Anim Blueprint compiled with its three states playing their clips, its four
        rules and blends, the states its play reaches at each speed; a motion database built of the
        clips on the schema's channels, its walk query finding the walk: every check passes."""
        found = anim.evaluate(record(locomotion=locomotion(), motion=motion()))
        self.assertEqual(failed(found), [])
        names = [c["name"] for c in found["checks"]]
        for name in ("locomotion.compiled", "locomotion.states", "locomotion.clips", "locomotion.transitions",
                     "locomotion.play", "motion.schema", "motion.database", "motion.match.Idle",
                     "motion.match.Walk", "motion.match.Run"):
            self.assertIn(name, names)
        self.assertNotIn("locomotion.compiled", [c["name"] for c in anim.evaluate(record())["checks"]])

    def test_locomotion_faults_fail(self) -> None:
        """Each fault fails its own check, and only it."""
        transitions = locomotion()["transitions"]
        cases: list[tuple[dict[str, Any], dict[str, Any], list[str]]] = [
            (locomotion(compiled=False), motion(), ["locomotion.compiled"]),
            (locomotion(machine="New State Machine"), motion(), ["locomotion.states"]),
            (locomotion(clips=[CLIPS["Idle"], CLIPS["Run"], CLIPS["Walk"]]), motion(), ["locomotion.clips"]),
            (locomotion(transitions=[{**transitions[0], "blend": 0.5}, *transitions[1:]]), motion(),
             ["locomotion.transitions"]),
            (locomotion(transitions=[{**transitions[0], "rule": "Speed > 20"}, *transitions[1:]]), motion(),
             ["locomotion.transitions"]),
            (locomotion(transitions=transitions[:3]), motion(), ["locomotion.transitions"]),
            (locomotion(play={"speeds": [299.0, 301.0], "states": ["Run", "Run"]}), motion(), ["locomotion.play"]),
            (locomotion(), motion(channels=motion()["channels"][:4]), ["motion.schema"]),
            (locomotion(), motion(built=False, poses=0), ["motion.database"]),
            (locomotion(), motion(clips=list(CLIPS.values())[:2]), ["motion.database"]),
            (locomotion(), motion(matches=[{**m, "found": CLIPS["Run"]} if m["state"] == "Walk" else m
                                           for m in motion()["matches"]]), ["motion.match.Walk"]),
            (locomotion(), motion(matches=[m for m in motion()["matches"] if m["state"] != "Walk"]),
             ["motion.match.Walk"]),
            # The Anim Blueprint and its record agreeing on swapped clips: not the actions asked for.
            (locomotion(clips=[CLIPS["Idle"], CLIPS["Run"], CLIPS["Walk"]],
                        wanted={"Idle": CLIPS["Idle"], "Walk": CLIPS["Run"], "Run": CLIPS["Walk"]}), motion(),
             ["locomotion.clips"]),
            # A play that never leaves Idle tests neither threshold.
            (locomotion(play={"speeds": [0.0], "states": ["Idle"]}), motion(), ["locomotion.play"]),
            (locomotion(), motion(matches=[{**m, "found_time": 0.5} if m["state"] == "Walk" else m
                                           for m in motion()["matches"]]), ["motion.match.Walk"]),
            (locomotion(), motion(matches=[{**m, "found": CLIPS["Walk"]} if m["state"] == "Idle" else m
                                           for m in motion()["matches"]]), ["motion.match.Idle"]),
            # Found near the end of a looping clip: its start, 0.03 s on.
            (locomotion(), motion(matches=[{**m, "found_time": 0.97} if m["state"] == "Run" else m
                                           for m in motion()["matches"]]), []),
        ]
        for loco, mm, want in cases:
            with self.subTest(want=want):
                self.assertEqual(failed(anim.evaluate(record(locomotion=loco, motion=mm))), want)

    def test_requested_locomotion_must_come_back(self) -> None:
        """Asked for locomotion, a record without it fails every locomotion and motion check."""
        found = anim.evaluate(record(), locomotion=STATES)
        self.assertIs(found["passed"], False)
        self.assertEqual(failed(found), ["locomotion.compiled", "locomotion.states", "locomotion.clips",
                                         "locomotion.transitions", "locomotion.play", "motion.schema",
                                         "motion.database", "motion.match.Idle", "motion.match.Walk",
                                         "motion.match.Run"])

    def test_locomotion_clips_follow_the_request(self) -> None:
        """The clips are judged against the actions asked for (the retargeted copy first, else the
        target's own import), not against what the record says it wanted."""
        good = record(locomotion=locomotion(), motion=motion())
        self.assertEqual(failed(anim.evaluate(good, locomotion=STATES)), [])
        found = anim.evaluate(good, locomotion={**STATES, "Run": "Walk"})
        self.assertEqual(failed(found), ["locomotion.clips", "motion.database", "motion.match.Run"])

    def test_a_retarget_shadowing_an_import_is_reported(self) -> None:
        """A state whose action the target imported itself, and has a retargeted copy of, plays the
        copy: the import it shadows is reported (``shadowed``), not passed over in silence."""
        found = anim.evaluate(record(locomotion=locomotion(), motion=motion()))
        self.assertEqual(failed(found), [])
        self.assertEqual(found["shadowed"], [{"state": "Walk", "action": "Walk", "copy": CLIPS["Walk"],
                                              "import": IMPORTED["Walk"]}])
        self.assertEqual(anim.evaluate(record())["shadowed"], [])
        run = anim.evaluate(record(locomotion=locomotion(), motion=motion()), locomotion={**STATES, "Walk": "Run"})
        self.assertEqual(run["shadowed"], [])

    def test_public_names_are_exported(self) -> None:
        """Every public value and function of the module is in ``__all__`` (but ``HERE``, this
        file's folder, and ``MANIFEST_FORMAT``, ``agent.export``'s, repeated here)."""
        own = {name for name, value in vars(anim).items() if not name.startswith("_")
               and (name.isupper() or (callable(value) and getattr(value, "__module__", None) == anim.__name__))}
        self.assertEqual(sorted(own - {"HERE", "MANIFEST_FORMAT"} - set(anim.__all__)), [])

    def test_state_at_each_speed(self) -> None:
        """From rest, the thresholds pick Idle up to 10 cm/s, Walk up to 300 and Run above."""
        for speed, state in ((0.0, "Idle"), (10.0, "Idle"), (10.5, "Walk"), (300.0, "Walk"), (300.5, "Run")):
            with self.subTest(speed=speed):
                self.assertEqual(anim.state_at(speed), state)


def export(folder: Path, name: str, **changes: Any) -> Path:
    """A UE5 skeletal export's manifest (and chains file) in ``folder``/``name``."""
    where = folder / name
    where.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {"format": "agent.export/1", "target": "UE5", "name": name, "kind": "skeletal",
                "script": f"import_{name}.py", "files": [], "chains": f"{name}.chains.json",
                "units": {"per_meter": 100.0, "unit_bones": True}, **changes}
    _ = (where / f"{name}.chains.json").write_text(json.dumps({"format": "agent.chains", "root": "pelvis",
                                                               "chains": LEGS}), encoding="utf-8")
    path = where / "manifest.json"
    _ = path.write_text(json.dumps(manifest), encoding="utf-8")
    return path


#: The source export's animations for locomotion: an action per state, each in its own file.
ANIMATIONS = [{"action": state, "file": f"A_{state}.fbx"} for state in ("Idle", "Walk", "Run")]


def no_build(_project: Path) -> None:
    """Stands in for building the plugin."""


def no_critic() -> None:
    """Stands in for asking the critic worker to unload."""


def no_network(*_args: object, **_kwargs: object) -> Any:
    """Stands in for every HTTP request: a test must never reach a critic worker running on this machine."""
    raise AssertionError("the test reached the network (a critic worker?)")


class SetupRunTest(unittest.TestCase):
    def test_setup_refuses_before_unreal_starts(self) -> None:
        folder = Path(tempfile.mkdtemp())
        lyra = export(folder, "Lyra")
        walker = export(folder, "Walker", animations=ANIMATIONS)
        cases: list[tuple[dict[str, Any], type[Exception], str]] = [
            ({"manifest_path": 3}, TypeError, "manifest_path"),
            ({"manifest_path": str(folder / "none.json")}, ValueError, "manifest_path"),
            ({"manifest_path": str(export(folder, "Bare", chains=None))}, ValueError, "chains=True"),
            ({"manifest_path": str(export(folder, "Crate", kind="static"))}, ValueError, "skeletal"),
            ({"manifest_path": str(export(folder, "Unity", target="UNITY"))}, ValueError, "UE5"),
            ({"manifest_path": str(export(folder, "Scaled", units={"per_meter": 100.0}))}, ValueError, "unit_bones=True"),
            ({"manifest_path": str(lyra), "retarget_from": str(export(folder, "Old", units={"per_meter": 100.0}))},
             ValueError, "retarget_from: .*unit_bones=True"),
            ({"manifest_path": str(lyra), "retarget_from": str(lyra)}, ValueError, "retarget_from"),
            ({"manifest_path": str(lyra), "retarget_from": 5}, TypeError, "retarget_from"),
            ({"manifest_path": str(lyra), "project": 5}, TypeError, "project"),
            ({"manifest_path": str(lyra), "retarget_from": str(walker), "locomotion": ["Walk"]}, TypeError,
             "locomotion must map"),
            ({"manifest_path": str(lyra), "retarget_from": str(walker), "locomotion": {"Idle": "Idle", "Walk": "Walk"}},
             ValueError, "locomotion: .*Idle, Walk and Run"),
            ({"manifest_path": str(lyra), "retarget_from": str(walker),
              "locomotion": {"Idle": "Idle", "Walk": "Walk", "Run": 3}}, TypeError, "locomotion: the Run action must be"),
            ({"manifest_path": str(lyra), "retarget_from": str(walker),
              "locomotion": {"Idle": "Idle", "Walk": "Walk", "Run": "Sprint"}}, ValueError, "locomotion: .*Sprint"),
            ({"manifest_path": str(lyra), "locomotion": {"Idle": "Idle", "Walk": "Walk", "Run": "Run"}}, ValueError,
             "locomotion: .*Lyra.*no animation 'Idle'"),
        ]
        missing = export(folder, "Gone")
        (missing.parent / "Gone.chains.json").unlink()
        cases.append(({"manifest_path": str(missing)}, ValueError, "Gone.chains.json"))
        started = AssertionError("Unreal started")  # each refusal must come before any Unreal-side step
        with (mock.patch.object(gym, "_unload_critic", side_effect=started),
              mock.patch.object(ue, "make_project", side_effect=started),
              mock.patch.object(gym, "_build", side_effect=started),
              mock.patch.object(ue, "run_script", side_effect=started)):
            for kwargs, error, words in cases:
                with self.subTest(words=words), self.assertRaisesRegex(error, words):
                    path = kwargs.pop("manifest_path")
                    _ = anim.setup(path, **kwargs)

    def test_setup_runs_unreal_once_under_the_gpu_lock(self) -> None:
        """``setup`` runs ``anim_ue.py`` once, holding the GPU, with both exports' scripts,
        manifests and chains; it writes ``anim.json`` beside the target's manifest and returns the
        verdict, the assets made, its path and the editor's log."""
        folder = Path(tempfile.mkdtemp())
        lyra, mannequin = export(folder, "Lyra"), export(folder, "Mannequin")
        calls: list[dict[str, Any]] = []

        def fake_run(project: Path, script: Path, **kwargs: Any) -> ue.UERun:
            calls.append({"project": project, "script": script, "holder": gpu.holder(), **kwargs})
            _ = Path(dict(kwargs["args"])["out"]).write_text(json.dumps(record()), encoding="utf-8")
            return ue.UERun(0, folder / "editor.log", [], [], 1.0)

        def fake_project(path: Path, *, plugins: tuple[str, ...] = ()) -> Path:
            self.assertEqual(plugins, ("BlenderAgentRuntime",))
            return Path(path) / "Project.uproject"

        with mock.patch.dict(os.environ, {"BLENDER_AGENT_LABELS": str(folder / "labels")}), \
                mock.patch.object(ue, "run_script", fake_run), mock.patch.object(ue, "make_project", fake_project), \
                mock.patch.object(gym, "_build", no_build), \
                mock.patch.object(gym, "_unload_critic", no_critic), \
                mock.patch.object(urllib.request.OpenerDirector, "open", no_network):
            found = anim.setup(str(lyra), retarget_from=str(mannequin), project=folder / "Project")
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["script"].name, "anim_ue.py")
        holder = cast(dict[str, Any] | None, calls[0]["holder"])
        self.assertEqual((holder or {}).get("owner"), "unreal")
        args = calls[0]["args"]
        self.assertEqual((args["script"], args["manifest"], args["chains"]),
                         (str(lyra.parent / "import_Lyra.py"), str(lyra), str(lyra.parent / "Lyra.chains.json")))
        self.assertEqual((args["source_script"], args["source_manifest"], args["source_chains"]),
                         (str(mannequin.parent / "import_Mannequin.py"), str(mannequin),
                          str(mannequin.parent / "Mannequin.chains.json")))
        self.assertIs(found["passed"], True)
        self.assertEqual(found["assets"], {"ik_rig": "/Game/Lyra/IK_Lyra.IK_Lyra",
                                           "source_ik_rig": "/Game/Mannequin/IK_Mannequin.IK_Mannequin",
                                           "retargeter": "/Game/Lyra/RTG_Mannequin_to_Lyra.RTG_Mannequin_to_Lyra",
                                           "control_rig": "/Game/Lyra/CR_Lyra.CR_Lyra",
                                           "clips": ["/Game/Lyra/Animations/Mannequin/A_Walk.A_Walk"]})
        self.assertEqual((found["path"], found["log"]), (str(lyra.parent / anim.ANIM_FILE), str(folder / "editor.log")))
        written = json.loads((lyra.parent / anim.ANIM_FILE).read_text(encoding="utf-8"))
        self.assertEqual(written["checks"], found["checks"])
        self.assertEqual(written["readback"]["name"], "Lyra")

    def test_setup_with_locomotion(self) -> None:
        """With ``locomotion``, the project gets the motion-matching plugin too, ``anim_ue.py`` the
        states' actions, and the verdict the Anim Blueprint's and database's assets and checks."""
        folder = Path(tempfile.mkdtemp())
        lyra, mannequin = export(folder, "Lyra"), export(folder, "Mannequin", animations=ANIMATIONS)
        states = {"Idle": "Idle", "Walk": "Walk", "Run": "Run"}
        calls: list[dict[str, Any]] = []
        plugins_made: list[tuple[str, ...]] = []

        def fake_run(_project: Path, _script: Path, **kwargs: Any) -> ue.UERun:
            calls.append(dict(kwargs["args"]))
            _ = Path(dict(kwargs["args"])["out"]).write_text(
                json.dumps(record(locomotion=locomotion(), motion=motion())), encoding="utf-8")
            return ue.UERun(0, folder / "editor.log", [], [], 1.0)

        def fake_project(path: Path, *, plugins: tuple[str, ...] = ()) -> Path:
            plugins_made.append(tuple(plugins))
            return Path(path) / "Project.uproject"

        with mock.patch.dict(os.environ, {"BLENDER_AGENT_LABELS": str(folder / "labels")}), \
                mock.patch.object(ue, "run_script", fake_run), mock.patch.object(ue, "make_project", fake_project), \
                mock.patch.object(gym, "_build", no_build), \
                mock.patch.object(gym, "_unload_critic", no_critic), \
                mock.patch.object(urllib.request.OpenerDirector, "open", no_network):
            found = anim.setup(str(lyra), retarget_from=str(mannequin), project=folder / "Project", locomotion=states)
        self.assertEqual(plugins_made, [("BlenderAgentRuntime", "BlenderAgentMotionMatching")])
        self.assertEqual(json.loads(calls[0]["locomotion"]), states)
        self.assertIs(found["passed"], True)
        self.assertEqual((found["assets"]["locomotion"], found["assets"]["motion_database"],
                          found["assets"]["motion_schema"]),
                         ("/Game/Lyra/ABP_Lyra_Locomotion.ABP_Lyra_Locomotion", "/Game/Lyra/PSD_Lyra.PSD_Lyra",
                          "/Game/Lyra/PSS_Lyra.PSS_Lyra"))

    def test_setup_fails_when_locomotion_does_not_come_back(self) -> None:
        """Asked for locomotion, a run whose record holds none fails the verdict."""
        folder = Path(tempfile.mkdtemp())
        lyra, mannequin = export(folder, "Lyra"), export(folder, "Mannequin", animations=ANIMATIONS)

        def fake_run(_project: Path, _script: Path, **kwargs: Any) -> ue.UERun:
            _ = Path(dict(kwargs["args"])["out"]).write_text(json.dumps(record()), encoding="utf-8")
            return ue.UERun(0, folder / "editor.log", [], [], 1.0)

        def fake_project(path: Path, *, plugins: tuple[str, ...] = ()) -> Path:
            del plugins
            return Path(path) / "Project.uproject"

        with mock.patch.dict(os.environ, {"BLENDER_AGENT_LABELS": str(folder / "labels")}), \
                mock.patch.object(ue, "run_script", fake_run), mock.patch.object(ue, "make_project", fake_project), \
                mock.patch.object(gym, "_build", no_build), \
                mock.patch.object(gym, "_unload_critic", no_critic), \
                mock.patch.object(urllib.request.OpenerDirector, "open", no_network):
            found = anim.setup(str(lyra), retarget_from=str(mannequin), project=folder / "Project", locomotion=STATES)
        self.assertIs(found["passed"], False)
        self.assertIn("locomotion.compiled", failed(found))
        self.assertIn("motion.match.Walk", failed(found))

    def test_unreal_error_is_raised(self) -> None:
        """A readback carrying Unreal's error raises it, and leaves no ``anim.json``."""
        folder = Path(tempfile.mkdtemp())
        lyra = export(folder, "Lyra")

        def fake_run(_project: Path, _script: Path, **kwargs: Any) -> ue.UERun:
            _ = Path(dict(kwargs["args"])["out"]).write_text(
                json.dumps({"format": anim.ANIM_FORMAT, "version": 1, "error": "RuntimeError: IK_Lyra: no bone"}),
                encoding="utf-8")
            return ue.UERun(1, folder / "editor.log", ["Error: anim_ue failed"], [], 1.0)

        def fake_project(path: Path, *, plugins: tuple[str, ...] = ()) -> Path:
            return Path(path) / f"P{len(plugins)}.uproject"

        with mock.patch.dict(os.environ, {"BLENDER_AGENT_LABELS": str(folder / "labels")}), \
                mock.patch.object(ue, "run_script", fake_run), \
                mock.patch.object(ue, "make_project", fake_project), \
                mock.patch.object(gym, "_build", no_build), \
                mock.patch.object(gym, "_unload_critic", no_critic), \
                mock.patch.object(urllib.request.OpenerDirector, "open", no_network), \
                self.assertRaisesRegex(RuntimeError, "no bone"):
            _ = anim.setup(str(lyra), project=folder / "Project")
        self.assertFalse((lyra.parent / anim.ANIM_FILE).exists())


def load_anim_ue() -> types.SimpleNamespace:
    """``anim_ue.py``'s functions, with a stand-in ``unreal`` module, without running its main."""
    path = Path(__file__).resolve().parent / "anim_ue.py"
    source = path.read_text(encoding="utf-8")
    fake = types.ModuleType("unreal")
    namespace: dict[str, Any] = {"__file__": str(path), "__name__": "anim_ue_test"}
    with mock.patch.dict(sys.modules, {"unreal": fake}):
        exec(compile(source[:source.index('\n_out = argument("out")')], str(path), "exec"), namespace)  # noqa: S102 (this checkout's anim_ue.py)
    return types.SimpleNamespace(**namespace)


class AnimUeTest(unittest.TestCase):
    def test_pole_follows_the_bend(self) -> None:
        """A bent limb's pole points from its start-end line to its middle joint, half its length
        out; a straight one takes the fallback."""
        module = load_anim_ue()
        bend, reach = module._pole([0.0, 0.0, 90.0], [0.0, 4.0, 50.0], [0.0, 0.0, 10.0], [0.0, -1.0, 0.0])
        self.assertEqual([round(c, 6) for c in bend], [0.0, 1.0, 0.0])
        self.assertAlmostEqual(reach, math.dist([0, 0, 90], [0, 4, 50]))
        bend, _ = module._pole([0.0, 0.0, 90.0], [0.0, 0.0, 50.0], [0.0, 0.0, 10.0], [0.0, -1.0, 0.0])
        self.assertEqual(bend, [0.0, -1.0, 0.0])

    def test_instance_copies_the_hierarchy(self) -> None:
        """A rig instance gets its bones only from the construction event (``request_init`` and the
        forward solve leave its hierarchy empty): ``_instance`` runs it before the forward solve,
        and refuses an instance still without the blueprint's bones, rather than read every bone
        at the origin."""
        module = load_anim_ue()
        bones = ["root", "pelvis", "thigh_l"]

        class Hierarchy:
            held: list[str]

            def __init__(self, held: list[str]) -> None:
                self.held = held

            def get_bones(self) -> list[str]:
                return list(self.held)

        class Rig:
            calls: list[str]
            hierarchy: Hierarchy
            copies: bool

            def __init__(self, copies: bool) -> None:
                self.calls = []
                self.hierarchy = Hierarchy([])
                self.copies = copies

            def request_init(self) -> None:
                self.calls.append("init")

            def execute(self, event: str) -> bool:
                self.calls.append(event)
                if event == "Construction" and self.copies:
                    self.hierarchy.held = list(bones)
                return event == "Forwards Solve"

            def get_hierarchy(self) -> Hierarchy:
                return self.hierarchy

        class Blueprint:
            def generated_class(self) -> str:
                return "CR_Lyra_C"

            def get_name(self) -> str:
                return "CR_Lyra"

            def get_hierarchy(self) -> Hierarchy:
                return Hierarchy(bones)

        made = Rig(copies=True)

        def copying(_cls: object) -> Rig:
            return made

        def empty(_cls: object) -> Rig:
            return Rig(copies=False)

        module.unreal.new_object = copying
        self.assertIs(module._instance(Blueprint()), made)
        self.assertEqual(made.calls, ["init", "Construction", "Forwards Solve"])
        module.unreal.new_object = empty
        with self.assertRaisesRegex(RuntimeError, "CR_Lyra.*0 of its 3 bones"):
            _ = module._instance(Blueprint())

    def test_control_rig_is_made_afresh(self) -> None:
        """A Control Rig left by an earlier run is deleted and made again, never cleared in place
        (5.9 asserts, then crashes, removing an element from a loaded rig's shared hierarchy); an
        asset of another kind at its path is refused, and so is one Unreal will not delete."""
        module = load_anim_ue()
        calls: list[str] = []

        class Blueprint:
            pass

        class Other:
            def get_class(self) -> Any:
                return types.SimpleNamespace(get_name=lambda: "Texture2D")

        held: dict[str, object] = {"/Game/Lyra/CR_Lyra": Blueprint()}
        deletes = {"ok": True}

        def exists(path: str) -> bool:
            return path in held

        def load(path: str) -> object:
            calls.append(f"load {path}")
            return held[path]

        def delete(path: str) -> bool:
            calls.append(f"delete {path}")
            return deletes["ok"]

        def create(path: str) -> Blueprint:
            calls.append(f"create {path}")
            return Blueprint()

        module.unreal.ControlRigBlueprint = Blueprint
        module.unreal.EditorAssetLibrary = types.SimpleNamespace(does_asset_exist=exists, delete_asset=delete)
        module.unreal.load_asset = load
        module.unreal.ControlRigBlueprintFactory = types.SimpleNamespace(create_new_control_rig_asset=create)
        module.unreal.SystemLibrary = types.SimpleNamespace(collect_garbage=lambda: calls.append("gc"))
        self.assertIsInstance(module._fresh_control_rig("/Game/Lyra/CR_Lyra"), Blueprint)
        self.assertEqual(calls, ["load /Game/Lyra/CR_Lyra", "delete /Game/Lyra/CR_Lyra", "gc",
                                 "create /Game/Lyra/CR_Lyra"])
        calls.clear()
        self.assertIsInstance(module._fresh_control_rig("/Game/Hero/CR_Hero"), Blueprint)
        self.assertEqual(calls, ["create /Game/Hero/CR_Hero"])
        calls.clear()
        held["/Game/Lyra/CR_Lyra"] = Other()
        with self.assertRaisesRegex(RuntimeError, "Texture2D, not a Control Rig"):
            _ = module._fresh_control_rig("/Game/Lyra/CR_Lyra")
        self.assertEqual(calls, ["load /Game/Lyra/CR_Lyra"])
        held["/Game/Lyra/CR_Lyra"] = Blueprint()
        deletes["ok"] = False
        with self.assertRaisesRegex(RuntimeError, "did not delete"):
            _ = module._fresh_control_rig("/Game/Lyra/CR_Lyra")

    def test_locomotion_clips(self) -> None:
        """Each state plays its action's retargeted copy when there is one, else the export's own
        import of it; an action with neither is refused, naming it."""
        anim_ue = load_anim_ue()
        retargeted = [{"action": "Walk", "path": "/Game/L/Animations/M/A_Walk.A_Walk", "status": "RETARGETED"},
                      {"action": "Run", "path": None, "status": "Missing"}]
        own = [("Run", "/Game/L/Animations/A_Run"), ("Idle", "/Game/L/Animations/A_Idle")]
        states = {"Idle": "Idle", "Walk": "Walk", "Run": "Run"}
        self.assertEqual(anim_ue.locomotion_clips(states, retargeted, own),
                         {"Idle": "/Game/L/Animations/A_Idle", "Walk": "/Game/L/Animations/M/A_Walk.A_Walk",
                          "Run": "/Game/L/Animations/A_Run"})
        with self.assertRaisesRegex(RuntimeError, "'Jog'"):
            anim_ue.locomotion_clips({**states, "Run": "Jog"}, retargeted, own)

    def test_object_path(self) -> None:
        """The record names the target's own imports as the Anim Blueprint names its clips: by
        object path."""
        anim_ue = load_anim_ue()
        self.assertEqual(anim_ue.object_path("/Game/L/Animations/A_Run"), "/Game/L/Animations/A_Run.A_Run")
        self.assertEqual(anim_ue.object_path("/Game/L/Animations/A_Run.A_Run"), "/Game/L/Animations/A_Run.A_Run")
        self.assertEqual(anim_ue.object_path("/Game/L.v2/A_Run"), "/Game/L.v2/A_Run.A_Run")

    def test_motion_bones(self) -> None:
        """The pelvis is the chains' root; the feet, each leg chain's end. No leg: refused."""
        anim_ue = load_anim_ue()
        self.assertEqual(anim_ue.motion_bones({"root": "pelvis", "chains": LEGS}), ("pelvis", ["foot_l", "foot_r"]))
        with self.assertRaisesRegex(RuntimeError, "leg"):
            anim_ue.motion_bones({"root": "pelvis", "chains": [{"name": "Spine", "kind": "spine", "start": "spine_01",
                                                               "end": "spine_03"}]})

    def test_chain_bones(self) -> None:
        """``sample`` reads the root and each leg's three bones, once each; arms are not read."""
        module = load_anim_ue()
        chains = {"root": "pelvis", "chains": [*copy.deepcopy(LEGS), {"name": "LeftArm", "kind": "limb",
                                                                       "start": "upperarm_l", "mid": "lowerarm_l",
                                                                       "end": "hand_l", "goal": "hand_l"}]}
        bones, legs = module.chain_bones(chains)
        self.assertEqual(bones, ["pelvis", "thigh_l", "calf_l", "foot_l", "thigh_r", "calf_r", "foot_r"])
        self.assertEqual([leg["name"] for leg in legs], ["LeftLeg", "RightLeg"])

    def test_pelvis_scaled_by_leg_length(self) -> None:
        """The pelvis op's settings move the target's pelvis by the source's motion times their legs'
        ratio, not their pelvis heights': Unreal's op (its place: the source's times the heights'
        ratio, times the scale, plus the offset) then puts the target's pelvis at its own height at
        rest, and moves it by the leg ratio times the source's. None when a side has no legs, or a
        pelvis or leg without length."""
        module = load_anim_ue()
        chains = {"root": "pelvis", "chains": copy.deepcopy(LEGS)}

        def rest(height: float, thigh: float, calf: float) -> dict[str, list[float]]:
            places = {"pelvis": [0.0, 0.0, height]}
            for side, x in (("l", 10.0), ("r", -10.0)):
                places |= {f"thigh_{side}": [x, 0.0, height - 5.0], f"calf_{side}": [x, 0.0, height - 5.0 - thigh],
                           f"foot_{side}": [x, 0.0, height - 5.0 - thigh - calf]}
            return places

        source, target = rest(90.0, 40.0, 40.0), rest(108.0, 42.0, 42.0)
        pelvis = module.pelvis_scale((source, target), (chains, chains))
        self.assertAlmostEqual(pelvis["leg_ratio"], 84.0 / 80.0)
        self.assertEqual(pelvis["heights"], [90.0, 108.0])
        self.assertAlmostEqual(pelvis["scale"], (84.0 / 80.0) / (108.0 / 90.0))
        self.assertEqual(pelvis["offset"][:2], [0.0, 0.0])
        for z in (90.0, 80.0, 97.5):
            placed = pelvis["scale"] * (108.0 / 90.0) * z + pelvis["offset"][2]
            self.assertAlmostEqual(placed - 108.0, (84.0 / 80.0) * (z - 90.0))
        legless = {"root": "pelvis", "chains": [{"name": "Spine", "kind": "spine", "start": "spine_01",
                                                 "end": "spine_03"}]}
        self.assertIsNone(module.pelvis_scale((source, target), (chains, legless)))
        self.assertIsNone(module.pelvis_scale((rest(0.0, 40.0, 40.0), target), (chains, chains)))
        self.assertIsNone(module.pelvis_scale((source, rest(108.0, 0.0, 0.0)), (chains, chains)))

    def test_pelvis_op_takes_the_scale(self) -> None:
        """``scale_pelvis`` sets the Pelvis Motion op's scales (both axes) and global offset, and
        refuses a retargeter with no such op or one that does not keep them."""
        module = load_anim_ue()

        class Settings:
            values: dict[str, Any]

            def __init__(self, values: dict[str, Any]) -> None:
                self.values = dict(values)

            def set_editor_property(self, name: str, value: Any) -> None:
                self.values[name] = value

            def get_editor_property(self, name: str) -> Any:
                return self.values[name]

        class Op:
            kind: str
            held: dict[str, Any]
            keeps: bool

            def __init__(self, kind: str, keeps: bool = True) -> None:
                self.kind, self.keeps = kind, keeps
                self.held = {"scale_horizontal": 1.0, "scale_vertical": 1.0,
                             "translation_offset_global": types.SimpleNamespace(x=0.0, y=0.0, z=0.0),
                             "affect_ik_vertical": 0.0}

            def get_class(self) -> Any:
                return types.SimpleNamespace(get_name=lambda: self.kind)

            def get_settings(self) -> Settings:
                return Settings(self.held)

            def set_settings(self, settings: Settings) -> None:
                if self.keeps:
                    self.held = dict(settings.values)

        class Retargeter:
            ops: list[Op]

            def __init__(self, ops: list[Op]) -> None:
                self.ops = ops

            def get_num_retarget_ops(self) -> int:
                return len(self.ops)

            def get_op_controller(self, index: int) -> Op:
                return self.ops[index]

        def vector(x: float, y: float, z: float) -> types.SimpleNamespace:
            return types.SimpleNamespace(x=x, y=y, z=z)

        module.unreal.Vector = vector
        pelvis = {"leg_ratio": 0.98, "heights": [88.0, 95.0], "scale": 0.9, "offset": [0.0, 0.0, 9.5]}
        op = Op("IKRetargetPelvisMotionController")
        module.scale_pelvis(Retargeter([Op("IKRetargetFKChainsController"), op]), pelvis)
        self.assertEqual(op.held, {"scale_horizontal": 0.9, "scale_vertical": 0.9,
                                   "translation_offset_global": types.SimpleNamespace(x=0.0, y=0.0, z=9.5),
                                   "affect_ik_vertical": 0.0})
        with self.assertRaisesRegex(RuntimeError, "no Pelvis Motion op"):
            module.scale_pelvis(Retargeter([Op("IKRetargetFKChainsController")]), pelvis)
        with self.assertRaisesRegex(RuntimeError, "kept"):
            module.scale_pelvis(Retargeter([Op("IKRetargetPelvisMotionController", keeps=False)]), pelvis)

    def test_root_pinned_to_input(self) -> None:
        """``pin_root`` sets the full-body IK solver's root behaviour to pinned to its input (the
        retargeter's pelvis op has placed the pelvis; Unreal's default pre-pull drags it toward
        stretched goals), and refuses a solver that does not keep it."""
        module = load_anim_ue()

        class Behaviour(enum.Enum):
            PRE_PULL = 0
            PIN_TO_INPUT = 2

        module.unreal.PBIKRootBehavior = Behaviour

        class Settings:
            root_behavior: Behaviour

            def __init__(self, behaviour: Behaviour) -> None:
                self.root_behavior = behaviour

            def set_editor_property(self, name: str, value: Behaviour) -> None:
                assert name == "root_behavior"
                self.root_behavior = value

            def get_editor_property(self, name: str) -> Behaviour:
                assert name == "root_behavior"
                return self.root_behavior

        class Solver:
            held: Behaviour
            keeps: bool

            def __init__(self, keeps: bool = True) -> None:
                self.held, self.keeps = Behaviour.PRE_PULL, keeps

            def get_solver_settings(self) -> Settings:
                return Settings(self.held)

            def set_solver_settings(self, settings: Settings) -> None:
                if self.keeps:
                    self.held = settings.root_behavior

        solvers = {0: Solver(), 1: Solver(keeps=False)}
        def solver_of(index: int) -> Solver:
            return solvers[index]

        rig = types.SimpleNamespace(get_solver_controller=solver_of)
        self.assertEqual(module.pin_root(rig, 0, "IK_Lyra"), "PIN_TO_INPUT")
        self.assertIs(solvers[0].held, Behaviour.PIN_TO_INPUT)
        with self.assertRaisesRegex(RuntimeError, "IK_Lyra.*root"):
            _ = module.pin_root(rig, 1, "IK_Lyra")


if __name__ == "__main__":
    unittest.main()
