# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# pyright: reportPrivateUsage=false
# pyright: reportArgumentType=false
# The add-on's operators are not in the stubs:
# pyright: reportAttributeAccessIssue=false
# unittest sets attributes up in setUp, not __init__:
# pyright: reportUninitializedInstanceVariable=false, reportUnannotatedClassAttribute=false

"""
Movement from a video: ``agent.mocap.landmarks`` against a walk whose joints are known
(``film_fixtures``), ``agent_tracker``'s program and setup with stand-ins for MediaPipe, OpenCV and the
download site (``data/fake_tracker``), ``agent.video_motion`` and the Movement from a Video panel.
"""

import contextlib
import hashlib
import http.server
import json
import os
import shutil
import tempfile
import threading
import time
import unittest
from pathlib import Path
from typing import Any, override
from unittest import mock

import addon_utils
import bpy
import numpy as np
from agent import mocap, video_motion
from agent.mocap import landmarks
from agent_generator import jobs
from agent_generator.helper import Helper
from agent_tracker import places
from agent_tracker.setup import TRACKER
from film_fixtures import Film, walk
from mathutils import Vector
from mocap_rigs import Body, build, mixamo

HERE = Path(__file__).resolve().parent
#: The points of the arms and legs.
_LIMBS = [f"{name}_{side}" for name in ("shoulder", "elbow", "wrist", "hip", "knee", "ankle") for side in "lr"]


def solved(film: Film, **options: Any) -> landmarks.Movement:
    return landmarks.solve(film.world, film.image, film.seen, fps=film.fps, size=film.size, **options)


def pose_error(film: Film, movement: landmarks.Movement) -> float:
    """How far the arms' and legs' joints are from the true ones, about the hips, in metres on average."""
    true = np.stack([film.joints[name] for name in _LIMBS], axis=1) - film.joints["hips"][:, None]
    found = movement.points[:, [landmarks.POINTS.index(name) for name in _LIMBS]] - movement.hips[:, None]
    return float(np.linalg.norm(found - true, axis=2).mean())


class LandmarksTest(unittest.TestCase):
    def test_a_walk_is_found_again(self) -> None:
        for name, how, most, short in (
                ("across the picture", {}, 0.012, 0.03),
                ("trembling points", {"noise": 0.01}, 0.015, 0.05),
                ("a camera that looks down", {"tilt": 15.0, "heading": -30.0}, 0.02, 0.12),
                ("away from the camera", {"heading": 90.0, "distance": 6.0}, 0.015, 0.15)):
            with self.subTest(name):
                film = walk(**how)
                movement = solved(film)
                self.assertLess(pose_error(film, movement), most)
                self.assertAlmostEqual(movement.tilt, float(how.get("tilt", 0.0)), delta=2.0)
                way = film.joints["hips"][-1] - film.joints["hips"][0]
                went = movement.hips[-1] - movement.hips[0]
                self.assertLess(float(np.linalg.norm(went[:2] - way[:2])), short * float(np.linalg.norm(way)) + 0.02)
                self.assertTrue(movement.legs_seen)
                self.assertEqual(movement.unseen, [])
                for side, flags in film.stands.items():
                    held = np.zeros(len(flags), dtype=np.bool_)
                    for a, b in movement.stands[side]:
                        held[a:b + 1] = True
                    self.assertGreater(float((held == flags).mean()), 0.93, side)
                    # Standing feet are on the floor and stay in their place.
                    ends = movement.points[:, [landmarks.POINTS.index(f"{end}_{side}") for end in ("heel", "toe")]]
                    for a, b in movement.stands[side]:
                        self.assertLess(float(np.ptp(ends[a:b + 1, 0, :2], axis=0).max()), 0.05)
                    self.assertGreater(float(ends[..., 2].min()), -0.03)

    def test_turns_point_the_bones(self) -> None:
        film = walk(heading=30.0)
        movement = solved(film)
        from mathutils import Quaternion

        for part, a, b, rest in (("upperarm_l", "shoulder_l", "elbow_l", (1, 0, 0)), ("calf_r", "knee_r", "ankle_r", (0, 0, -1)),
                                 ("forearm_r", "elbow_r", "wrist_r", (-1, 0, 0)), ("thigh_l", "hip_l", "knee_l", (0, 0, -1))):
            for k in (10, 45, 80):
                pointed = Quaternion(movement.turns[part][k]) @ Vector(rest)
                self.assertLess(pointed.angle(Vector(film.joints[b][k] - film.joints[a][k])), 0.1, (part, k))
        # Quaternions run on without a change of sign, or a turn between two keys would go the long way round.
        for part, turns in movement.turns.items():
            self.assertGreater(float((turns[1:] * turns[:-1]).sum(axis=1).min()), 0.9, part)

    def test_smoothing_calms(self) -> None:
        film = walk(noise=0.015)

        def shake(smoothing: float) -> float:
            points = solved(film, smoothing=smoothing).points
            return float(np.linalg.norm(np.diff(points, n=2, axis=0), axis=2).mean())

        self.assertGreater(shake(0.0), 2.0 * shake(0.5))
        self.assertGreater(shake(0.5), shake(1.0))

    def test_what_was_not_seen(self) -> None:
        film = walk(noise=0.005)
        film.world[40:60] = np.nan
        film.image[40:60] = np.nan
        film.seen[40:60] = 0.0
        movement = solved(film)
        self.assertEqual(movement.unseen, [(40, 59)])
        self.assertTrue(np.isfinite(movement.points).all())
        self.assertLess(float(np.abs(np.diff(movement.hips, axis=0)).max()), 0.12)
        # Filmed from the hips up.
        film = walk()
        legs = [k for k, name in enumerate(landmarks.POINTS) if name.startswith(("knee", "ankle", "heel", "toe"))]
        film.image[:, legs, 1] = 1.2
        film.seen[:, legs] = 0.1
        movement = solved(film)
        self.assertFalse(movement.legs_seen)
        self.assertEqual(float(np.ptp(movement.hips, axis=0).max()), 0.0)
        with self.assertRaisesRegex(ValueError, "nobody|person"):
            _ = landmarks.solve(np.full_like(film.world, np.nan), film.image, film.seen, fps=30.0, size=film.size)

    def test_speed_rate_and_height(self) -> None:
        film = walk(seconds=2.0, fps=60.0)
        self.assertEqual(len(solved(film, out_fps=24.0).hips), 49)
        slow = solved(film, out_fps=30.0, speed=2.0)
        self.assertEqual(len(slow.hips), 31)
        self.assertAlmostEqual(float(slow.hips[-1, 0]), 2.2, delta=0.1)  # as far, in half the time
        tall = solved(film, height=2.2)
        self.assertAlmostEqual((tall.lengths["thigh"] + tall.lengths["calf"]) / 2.2, 0.47, places=2)
        for bad in ({"speed": 0.0}, {"smoothing": float("nan")}, {"lens": 2.0}, {"tilt": 100.0}):
            with self.assertRaises(ValueError):
                _ = solved(film, **bad)


class Rooted(unittest.TestCase):
    """Tests with a BlenderAgent folder of their own."""

    root: Path

    @override
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()
        for patch in (mock.patch.dict(os.environ, {"BLENDER_AGENT_ROOT": str(self.root), "PYTHONDONTWRITEBYTECODE": "1"}),
                      mock.patch.object(Helper, "unsupported", return_value=None)):
            _ = patch.start()
            self.addCleanup(patch.stop)


class Site(http.server.BaseHTTPRequestHandler):
    """The site the models come from."""

    files: dict[str, bytes]
    asked: list[str]

    @override
    def log_message(self, format: str, *args: Any) -> None:
        pass

    def do_GET(self) -> None:
        self.asked.append(self.path)
        data = self.files.get(self.path)
        if data is None:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        _ = self.wfile.write(data)


def stand_ins(*_worker_and_shares: object) -> None:
    """In place of installing the packages."""
    _ = shutil.copytree(HERE / "data" / "fake_tracker", places.packages(), dirs_exist_ok=True)


class SetupTest(Rooted):
    @override
    def setUp(self) -> None:
        super().setUp()
        listed = TRACKER.listed()
        self.site = type("ThisSite", (Site,), {"files": {}, "asked": []})
        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), self.site)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        for quality, entry in listed["files"].items():
            data = b"model" + quality.encode() * 1000
            self.site.files[f"/{quality}"] = data
            entry.update(url=f"http://127.0.0.1:{server.server_address[1]}/{quality}", size=len(data),
                         sha256=hashlib.sha256(data).hexdigest())
        self.listed = listed
        no_proxy = {"NO_PROXY": "127.0.0.1", "no_proxy": "127.0.0.1"}
        for patch in (mock.patch.object(Helper, "listed", return_value=listed), mock.patch.dict(os.environ, no_proxy),
                      mock.patch.object(Helper, "install", side_effect=stand_ins), mock.patch.object(Helper, "try_out")):
            _ = patch.start()
            self.addCleanup(patch.stop)

    def run_setup(self) -> dict[str, Any]:
        """The setup, in this process."""
        folder = places.home() / "setup"
        folder.mkdir(parents=True, exist_ok=True)
        jobs.write(folder, {"id": "setup", "state": "QUEUED", "progress": 0.0, "message": "", "created": time.time(),
                            "options": {"agreed": {"date": "today", "licences": ["Apache-2.0"]}}})
        with contextlib.redirect_stdout(None):
            _ = TRACKER.main(folder)
        return jobs.read(folder)

    def test_nothing_without_agreement(self) -> None:
        with self.assertRaises(PermissionError):
            _ = TRACKER.start()
        self.assertFalse(places.home().exists())
        self.assertIn("not set up", str(TRACKER.check()))
        self.assertFalse(video_motion.ready()["ready"])
        with self.assertRaisesRegex(RuntimeError, "Movement from a Video panel"):
            _ = video_motion.start(Path(__file__))
        self.assertEqual(self.site.asked, [])

    def test_whole_setup(self) -> None:
        state = self.run_setup()
        self.assertEqual((state["state"], state.get("error")), ("DONE", None))
        self.assertIsNone(TRACKER.check())
        self.assertEqual(TRACKER.needed(), {"download": 0, "disk": 0})
        self.assertEqual(json.loads((places.home() / "installed.json").read_text())["agreed"]["licences"], ["Apache-2.0"])
        # Once more: nothing is fetched again. A file that changed is, and nothing else.
        self.site.asked.clear()
        self.assertEqual(self.run_setup()["state"], "DONE")
        self.assertEqual(self.site.asked, [])
        _ = TRACKER.model("fast").write_bytes(b"other")
        self.assertIn("missing", str(TRACKER.check()))
        self.assertEqual(self.run_setup()["state"], "DONE")
        self.assertEqual(self.site.asked, ["/fast"])
        with mock.patch.object(Helper, "lock_digest", return_value="newer"):
            self.assertIn("another version", str(TRACKER.check()))

    def test_damaged_file_and_no_room(self) -> None:
        self.listed["files"]["best"]["sha256"] = "0" * 64
        state = self.run_setup()
        self.assertEqual(state["state"], "FAILED")
        self.assertIn("damaged", state["error"])
        self.assertIsNotNone(TRACKER.check())
        with mock.patch.object(shutil, "disk_usage", return_value=shutil._ntuple_diskusage(9, 9, 10)):  # type: ignore[attr-defined]
            self.assertIn("not enough space", self.run_setup()["error"])

    def test_what_is_listed(self) -> None:
        mock.patch.stopall()
        for entry in TRACKER.listed()["files"].values():
            self.assertRegex(entry["url"], "^https://")
            self.assertRegex(entry["sha256"], "^[0-9a-f]{64}$")
        packages = (Path(places.__file__).parent / "requirements.txt").read_text(encoding="utf-8")
        for name in ("mediapipe==", "numpy==", "--hash=sha256:"):
            self.assertIn(name, packages)
        self.assertTrue(all(licence["url"].startswith("https://") for licence in TRACKER.licences()))


class Ready(Rooted):
    """Tests with a tracker that looks set up, its packages the stand-ins."""

    @override
    def setUp(self) -> None:
        super().setUp()
        bpy.ops.wm.read_homefile(use_empty=True)
        stand_ins()
        checked: dict[str, list[Any]] = {}
        places.models().mkdir(parents=True)
        for entry in TRACKER.listed()["files"].values():
            path = places.models() / entry["file"]
            _ = path.write_bytes(b"model")
            checked[entry["file"]] = [entry["sha256"], 5, path.stat().st_mtime_ns]
        _ = (places.home() / "installed.json").write_text(json.dumps({
            "lock": TRACKER.lock_digest(), "python": TRACKER.python(), "checked": checked}))

    def video(self, *people: Film, name: str = "walk.mp4", times: Any = None) -> Path:
        """A video of ``people`` for the stand-ins, each a film of the same length."""
        size = np.array(people[0].size) // 2
        points = np.stack([film.image * size for film in people], axis=1)
        path = self.root / name
        with path.open("wb") as file:
            np.savez(file, points=points, times=np.arange(len(points)) / people[0].fps if times is None else times,
                     size=size)
        return path

    def take(self, film: Film, *, name: str = "walk") -> str:
        """A take that is done, of what a tracker would find in ``film``."""
        folder = jobs.create({"video": "walk.mp4", "name": name}, where=places.takes())
        np.savez(folder / "points.npz", world=film.world, image=film.image, visibility=film.seen, fps=film.fps,
                 size=np.array(film.size))
        _ = bpy.data.images.new("sheet", 40, 20)
        bpy.data.images["sheet"].filepath_raw = str(folder / "tracked.jpg")
        bpy.data.images["sheet"].file_format = 'JPEG'
        bpy.data.images["sheet"].save()
        state = jobs.read(folder)
        state.update(state="DONE", progress=1.0, result={
            "points": str(folder / "points.npz"), "sheet": str(folder / "tracked.jpg"), "frames": len(film.world),
            "fps": film.fps, "seconds": 3.0, "found": 1.0, "people": 1, "leaps": []})
        jobs.write(folder, state)
        return folder.name

    def ended(self, job: str, wait: float = 60.0) -> dict[str, Any]:
        deadline = time.monotonic() + wait
        state = video_motion.status(job)
        while time.monotonic() < deadline:
            if state["state"] in jobs.ENDED:
                return state
            time.sleep(0.05)
            state = video_motion.status(job)
        self.fail(f"still {state}: {(Path(state['folder']) / 'log.txt').read_text()[-2000:]}")


class TrackerTest(Ready):
    """The tracker's own program, reading what the stand-in for MediaPipe finds."""

    def test_a_video_becomes_points(self) -> None:
        film = walk(seconds=2.0)
        self.assertTrue(video_motion.ready()["ready"])
        # Phones film at an uneven pace.
        times = np.arange(len(film.world)) / 30.0
        times[1:-1] += np.random.default_rng(2).uniform(-0.012, 0.012, len(times) - 2)
        uneven = walk(seconds=2.0, times=times)
        job = video_motion.start(self.video(uneven, times=times), name="Stroll")
        with self.assertRaisesRegex(ValueError, "wait until it is DONE"):
            _ = video_motion.load(job["job"])
        state = self.ended(job["job"])
        self.assertEqual((state["state"], state["error"], state["warnings"]), ("DONE", None, []))
        self.assertEqual((state["name"], state["people"], state["frames"], state["seconds"]), ("Stroll", 1, 61, 2.0))
        self.assertTrue(Path(state["sheet"]).is_file())
        with np.load(Path(job["folder"]) / "points.npz") as held:
            self.assertEqual((held["world"].shape, held["visibility"].shape), ((61, 33, 3), (61, 33)))
            self.assertAlmostEqual(float(held["fps"]), 30.0, places=2)
            # What the uneven frames showed is put to even times (the stand-in is right to a pixel or two).
            nose = (held["image"][:, 0, 0] - film.image[:, 0, 0]) * film.size[0]
        self.assertGreater(float(np.std((uneven.image - film.image)[:, 0, 0]) * film.size[0]), 1.4)
        self.assertLess(float(np.std(nose)), 1.0)
        self.assertEqual([take["job"] for take in video_motion.jobs()], [job["job"]])

    def test_who_is_followed(self) -> None:
        left, right = (walk(seconds=1.0, speed=0.3) for _ in range(2))
        far = walk(seconds=1.0, speed=0.3, distance=14.0)
        left.image[..., 0] -= 0.27
        right.image[..., 0] += 0.27
        right.image[..., 1] = 0.5 + 0.9 * (right.image[..., 1] - 0.5)
        far.image[..., 0] += 0.02
        video = self.video(left, right, far)
        found = {who: video_motion.start(video, who=who, quality="FAST")["job"] for who in ("MAIN", "LEFT", "RIGHT")}
        for who, film in (("MAIN", left), ("LEFT", left), ("RIGHT", right)):
            state = self.ended(found[who])
            self.assertEqual((state["state"], state["error"], state["people"]), ("DONE", None, 3), who)
            with np.load(Path(state["folder"]) / "points.npz") as held:
                off = np.abs(held["image"][:, 11] - film.image[:, 11]).max()
            self.assertLess(float(off), 0.02, who)

    def test_part_of_it_nobody_and_no_video(self) -> None:
        film = walk(seconds=3.0)
        part = video_motion.start(self.video(film), start=1.0, end=2.0)
        empty = walk(seconds=1.0)
        empty.image[:] = np.nan
        nobody = video_motion.start(self.video(empty, name="empty.mp4"))
        broken = self.root / "broken.mp4"
        _ = broken.write_bytes(b"no video")
        unread = video_motion.start(broken)
        state = self.ended(part["job"])
        self.assertEqual((state["state"], state["frames"], state["seconds"]), ("DONE", 31, 1.0))
        state = self.ended(nobody["job"])
        self.assertEqual(state["state"], "FAILED")
        self.assertIn("nobody was found", state["error"])
        self.assertIn("could not be opened", self.ended(unread["job"])["error"])

    def test_bad_options(self) -> None:
        video = self.video(walk(seconds=0.5))
        for error, options in ((ValueError, {"who": "ANYBODY"}), (ValueError, {"quality": "GOOD"}),
                               (ValueError, {"start": 3.0, "end": 2.0}), (ValueError, {"name": " "}),
                               (TypeError, {"start": "soon"})):
            with self.subTest(options), self.assertRaises(error):
                _ = video_motion.start(video, **options)
        with self.assertRaisesRegex(ValueError, "there is no video"):
            _ = video_motion.start(self.root / "none.mp4")
        with self.assertRaisesRegex(ValueError, "no tracked video"):
            _ = video_motion.status("20260101-000000-abcdef")
        self.assertEqual(video_motion.jobs(), [])


class LoadTest(Ready):
    def test_on_a_stick_figure(self) -> None:
        film = walk(heading=20.0)
        found = video_motion.load(self.take(film), first_frame=5)
        figure = bpy.data.objects[found["armature"]]
        self.assertEqual((found["action"], found["frames"], found["warnings"]), ("walk", [5, 5 + 72], []))  # 3 s at 24
        self.assertEqual(figure.animation_data.action.name, "walk")
        self.assertGreaterEqual(bpy.context.scene.frame_end, 77)
        self.assertLess(found["foot_slide"], 0.02)
        self.assertEqual(found["stands"], {"left": 3, "right": 4} if "left" in found["stands"] else {"l": 3, "r": 4})
        for frame in (5, 41, 77):
            bpy.context.scene.frame_set(frame)
            k = round((frame - 5) / 24.0 * 30.0)
            for bone, a, b in (("thigh.L", "hip_l", "knee_l"), ("upper_arm.R", "shoulder_r", "elbow_r")):
                posed = figure.evaluated_get(bpy.context.evaluated_depsgraph_get()).pose.bones[bone]
                true = Vector(film.joints[b][k] - film.joints[a][k])
                self.assertLess((posed.tail - posed.head).angle(true), 0.2, (bone, frame))
        way = film.joints["hips"][-1] - film.joints["hips"][0]
        self.assertLess((figure.pose.bones["hips"].head.xy - Vector(way[:2])).length, 0.35)

    def test_on_a_character(self) -> None:
        job = self.take(walk())
        rig = build("Hero", mixamo, Body(spine=3))
        before = {*bpy.data.objects.keys()}, {*bpy.data.armatures.keys()}
        found = video_motion.load(job, "Hero", name="Stroll")
        self.assertEqual((found["armature"], found["action"]), ("Hero", "Stroll"))
        self.assertEqual(({*bpy.data.objects.keys()}, {*bpy.data.armatures.keys()}), before)  # no helpers left
        self.assertEqual([action.name for action in bpy.data.actions], ["Stroll"])
        self.assertEqual(bpy.data.actions["Stroll"]["agent_video"], job)
        self.assertLess(found["foot_slide"], 0.02)
        hips = mocap.characterize(rig).bone("hips")
        assert hips is not None

        def place(frame: int) -> Vector:
            bpy.context.scene.frame_set(frame)
            posed = rig.evaluated_get(bpy.context.evaluated_depsgraph_get()).pose
            assert posed is not None
            return rig.matrix_world @ posed.bones[hips].head

        self.assertGreater((place(found["frames"][1]) - place(1)).xy.length, 2.0)
        on_the_spot = video_motion.load(job, rig, path="IN_PLACE")
        self.assertLess((place(on_the_spot["frames"][1]) - place(1)).xy.length, 0.05)
        self.assertIsNone(on_the_spot["foot_slide"])

    def test_fewer_keys(self) -> None:
        job = self.take(walk())

        def keys(name: str) -> int:
            action = bpy.data.actions[name]
            return sum(len(curve.keyframe_points) for layer in action.layers for strip in layer.strips
                       for bag in strip.channelbags for curve in bag.fcurves)

        every, few = (video_motion.load(job, simplify=simplify)["action"] for simplify in (False, True))
        self.assertLess(keys(few), 0.6 * keys(every))

    def test_a_failure_leaves_nothing(self) -> None:
        job = self.take(walk())
        box = bpy.data.objects.new("Box", bpy.data.meshes.new("Box"))
        bpy.context.collection.objects.link(box)
        for error, armature, options in (
                (ValueError, "Nobody", {}), (ValueError, "Box", {}), (TypeError, 3, {}), (ValueError, None, {"path": "ALONG"}),
                (ValueError, None, {"smoothing": 2.0}), (TypeError, None, {"lens": "wide"})):
            with self.subTest(armature=armature, **options), self.assertRaises(error):
                _ = video_motion.load(job, armature, **options)
        rig = build("Hero", mixamo, Body())
        for where in ("retarget", "foot_lock"):
            with mock.patch.object(mocap, where, side_effect=RuntimeError("no")), self.assertRaises(RuntimeError):
                _ = video_motion.load(job, rig)
        self.assertEqual({obj.name for obj in bpy.data.objects}, {"Box", "Hero"})
        self.assertEqual(len(bpy.data.actions), 0)

    def test_what_it_says(self) -> None:
        film = walk()
        film.seen[:, [landmarks.POINTS.index(name) for name in ("elbow_l", "wrist_l")]] = 0.2
        film.world[30:60] = np.nan
        film.image[30:60] = np.nan
        found = video_motion.load(self.take(film))
        said = " ".join(found["warnings"])
        self.assertIn("left arm was hidden", said)
        self.assertIn("out of sight from 1.0 to", said)


class PanelTest(Ready):
    @override
    def setUp(self) -> None:
        super().setUp()
        _ = addon_utils.enable("agent_bridge")
        self.addCleanup(addon_utils.disable, "agent_bridge")
        from agent_bridge import video_panel

        self.panel = video_panel
        for name, value in (("take", None), ("setup", None), ("read", float("-inf"))):
            setattr(video_panel._State, name, value)

    def test_follow_and_put_on_a_character(self) -> None:
        given = bpy.context.scene.agent_video
        self.assertFalse(bpy.ops.agent_bridge.video_follow.poll())
        self.assertFalse(bpy.ops.agent_bridge.video_apply.poll())
        given.video = str(self.video(walk(seconds=2.0)))
        self.assertEqual(bpy.ops.agent_bridge.video_follow(), {'FINISHED'})
        self.assertFalse(bpy.ops.agent_bridge.video_follow.poll())  # one at a time
        deadline = time.monotonic() + 60.0
        while self.panel._tick() is not None and time.monotonic() < deadline:
            time.sleep(0.1)
        followed = self.panel._State.take
        assert followed is not None
        self.assertEqual((followed["job"], followed["state"]), (given.take, "DONE"))
        with self.assertRaisesRegex(RuntimeError, "Pick a character"):
            _ = bpy.ops.agent_bridge.video_apply()
        given.character = build("Hero", mixamo, Body())
        for smoothing in (0.5, 0.9):  # again, with another setting: in place of the first
            given.smoothing = smoothing
            self.assertEqual(bpy.ops.agent_bridge.video_apply(), {'FINISHED'})
            self.assertEqual([action.name for action in bpy.data.actions], ["walk"])
        for _ in range(2):
            self.assertEqual(bpy.ops.agent_bridge.video_apply(figure=True), {'FINISHED'})
        self.assertEqual(sum("agent_video" in obj for obj in bpy.data.objects), 1)
        self.assertEqual((len(bpy.data.actions), len(bpy.data.armatures)), (2, 2))

    def test_an_action_that_is_used_elsewhere_stays(self) -> None:
        given = bpy.context.scene.agent_video
        given.take = self.take(walk(seconds=1.0))
        given.character = build("Hero", mixamo, Body())
        self.assertEqual(bpy.ops.agent_bridge.video_apply(), {'FINISHED'})
        bpy.data.actions["walk"].use_fake_user = True
        self.assertEqual(bpy.ops.agent_bridge.video_apply(), {'FINISHED'})
        self.assertEqual(len(bpy.data.actions), 2)

    def test_earlier_videos(self) -> None:
        job = self.take(walk(seconds=1.0))
        self.assertEqual(bpy.ops.agent_bridge.video_pick(take=job), {'FINISHED'})
        self.panel._look(job)
        assert self.panel._State.take is not None
        self.assertEqual(self.panel._State.take["state"], "DONE")
        shutil.rmtree(places.takes() / job)  # its folder is deleted: said, not raised
        self.panel._State.read = float("-inf")
        self.panel._look(job)
        self.assertEqual(self.panel._State.take["state"], "GONE")

    def test_setup_needs_agreement(self) -> None:
        with mock.patch.object(Helper, "start") as start:
            with self.assertRaisesRegex(RuntimeError, "agree to the licence"):
                _ = bpy.ops.agent_bridge.video_setup()
            start.assert_not_called()
            start.return_value = {"state": "DONE"}
            self.assertEqual(bpy.ops.agent_bridge.video_setup(agree=True), {'FINISHED'})
            start.assert_called_once_with(agreed=True)

    def test_licences_open_only_listed_pages(self) -> None:
        with mock.patch("webbrowser.open") as opened:
            self.assertEqual(bpy.ops.agent_bridge.helper_licence(url="https://example.com"), {'CANCELLED'})
            opened.assert_not_called()
            _ = bpy.ops.agent_bridge.helper_licence(url=TRACKER.licences()[0]["url"])
            opened.assert_called_once()
