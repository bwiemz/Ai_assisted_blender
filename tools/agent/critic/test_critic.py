# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
The critic worker without real models: its memory and VRAM policy, its HTTP protocol on
127.0.0.1 with the weightless ``fake`` model, the stdlib client's behaviour when the worker is
absent or dies, ``fetch.py``'s licence refusal and sha256 check, ``launch.py`` (its memory
guard, and a real systemd user scope when there is one) and the gym asking it to unload before
Unreal. The worker never binds the reserved ports (the test of that mocks the server).
Run with the critic venv (``~/BlenderAgent/install/critic/.venv/bin/python``) or any Python
3.13+ with numpy; nothing here downloads, and the label store is a temporary folder.
"""

# pyright: reportUninitializedInstanceVariable=false

from __future__ import annotations

import hashlib
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from typing import Any, cast, override
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "unreal"))
sys.path.append(str(HERE.parents[2] / "scripts" / "modules"))  # agent_labels

import client
import fetch
import policy

GIB = 2**30


def have(model_id: str) -> bool:
    """Whether this Python can run ``model_id``: torch and Pillow, and its fetched weights."""
    try:
        import torch  # noqa: F401  # pyright: ignore[reportUnusedImport]
        from models import _common

        _ = _common.snapshot(model_id)
    except (ImportError, ValueError):
        return False
    return True


def have_torch() -> bool:
    """Whether this Python has torch (the critic venv does)."""
    try:
        import torch  # noqa: F401  # pyright: ignore[reportUnusedImport]
    except ImportError:
        return False
    return True


def draw(path: Path, kind: str, turn: int = 0) -> str:
    """A synthetic render on a transparent background: a red ``cube`` (``turn`` quarter turns
    shade its faces differently), a green ``tree`` or ``noise``."""
    import numpy as np
    from PIL import Image, ImageDraw

    if kind == "noise":
        pixels = np.random.default_rng(7).integers(0, 256, (256, 256, 3), dtype=np.uint8)
        Image.fromarray(pixels).save(path)
        return str(path)
    image = Image.new("RGBA", (256, 256), (0, 0, 0, 0))
    pen = ImageDraw.Draw(image)
    if kind == "cube":
        shades = [(230, 40, 40), (170, 25, 25), (110, 15, 15)]
        top, left, right = shades[turn % 3], shades[(turn + 1) % 3], shades[(turn + 2) % 3]
        pen.polygon([(128, 40), (212, 84), (128, 128), (44, 84)], fill=(*top, 255))
        pen.polygon([(44, 84), (128, 128), (128, 220), (44, 176)], fill=(*left, 255))
        pen.polygon([(128, 128), (212, 84), (212, 176), (128, 220)], fill=(*right, 255))
    elif kind == "tree":
        pen.rectangle((116, 170, 140, 230), fill=(110, 70, 30, 255))
        pen.polygon([(128, 30), (200, 180), (56, 180)], fill=(30, 150, 40, 255))
    else:
        raise ValueError(kind)
    image.save(path)
    return str(path)


class Worker:
    """A worker process on port 0 with the fake model, its port read from its ready line."""

    def __init__(self, labels: Path, *extra: str) -> None:
        env = {**os.environ, "BLENDER_AGENT_LABELS": str(labels)}
        self.process: subprocess.Popen[str] = subprocess.Popen([sys.executable, str(HERE / "worker.py"), "--port", "0", *extra],
                                        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, env=env)
        assert self.process.stdout is not None
        line = self.process.stdout.readline()
        if not line.startswith("AGENT_CRITIC_READY "):
            self.process.kill()
            raise AssertionError(f"the worker did not start: {line!r}")
        self.port: int = int(json.loads(line.split(" ", 1)[1])["port"])

    def stop(self) -> None:
        if self.process.poll() is None:
            self.process.kill()
        _ = self.process.wait(10)
        if self.process.stdout is not None:
            self.process.stdout.close()


def png(folder: Path, name: str, content: bytes) -> str:
    path = folder / name
    _ = path.write_bytes(b"\x89PNG\r\n\x1a\n" + content)
    return str(path)


class CriticTest(unittest.TestCase):
    @override
    def setUp(self) -> None:
        self.folder: Path = Path(tempfile.mkdtemp(prefix="agent_critic_test_"))
        self.addCleanup(shutil.rmtree, self.folder, True)
        self.labels: Path = self.folder / "labels"
        patcher = mock.patch.dict(os.environ, {"BLENDER_AGENT_LABELS": str(self.labels)})
        _ = patcher.start()
        self.addCleanup(patcher.stop)

    def worker(self, *extra: str) -> Worker:
        started = Worker(self.labels, *extra)
        self.addCleanup(started.stop)
        return started

    def test_policy_modes(self) -> None:
        self.assertEqual(policy.mode(34_200_000_000), policy.RESIDENT)
        self.assertEqual(policy.mode(16_000_000_000), policy.PER_ASSET)
        self.assertEqual(policy.mode(None), policy.PER_ASSET)
        self.assertEqual(policy.mode(32 * 10**9), policy.RESIDENT)  # decimal, as nvidia-smi reports
        with self.assertRaises(TypeError):
            _ = policy.mode(cast_any("32G"))
        with self.assertRaises(ValueError):
            _ = policy.mode(-1)

    def test_memory_guard(self) -> None:
        cap = policy.memory_cap({})
        self.assertEqual(cap, 8 * GIB)
        ok, reason = policy.memory_ok({"MemAvailable": 20 * GIB}, cap)
        self.assertFalse(ok)
        self.assertIn("16 GiB", reason)
        self.assertEqual(policy.memory_ok({"MemAvailable": 26 * GIB}, cap), (True, ""))
        self.assertEqual(policy.read_meminfo("MemTotal: 2 kB\nMemAvailable:       1024 kB\n")["MemAvailable"], 1024 * 1024)
        self.assertEqual(policy.memory_cap({policy.CAP_VARIABLE: "6G"}), 6 * GIB)
        for wrong in ("4G", "9G", "lots"):
            with self.subTest(cap=wrong), self.assertRaises(ValueError):
                _ = policy.memory_cap({policy.CAP_VARIABLE: wrong})

    def test_worker_protocol(self) -> None:
        worker = self.worker("--mode", "RESIDENT")
        front = png(self.folder, "front.png", b"front")
        back = png(self.folder, "back.png", b"back")
        state = client.health(port=worker.port)
        self.assertEqual((state["available"], state["mode"], state["loaded"]), (True, "RESIDENT", []))
        self.assertIn("vram", state)
        images = [{"path": front, "view": "front", "pass": "CLAY"}, {"path": back, "view": "back", "pass": "CLAY"}]
        found = client.score(images, ["fake"], port=worker.port)
        self.assertTrue(found["available"], found)
        self.assertEqual(set(found["scores"]["fake"]), {"front", "back"})
        self.assertTrue(all(0.0 <= v < 1.0 for v in found["scores"]["fake"].values()))
        worst = min(found["scores"]["fake"], key=found["scores"]["fake"].get)
        self.assertEqual(found["worst"], {"fake": worst})
        self.assertEqual(found["advisory"], {"fake": True})
        self.assertEqual(client.score(images, ["fake"], port=worker.port)["scores"], found["scores"])  # deterministic
        self.assertEqual(client.health(port=worker.port)["loaded"], ["fake"])  # resident
        refused = client.score([{"path": str(self.folder / "missing.png"), "view": "front", "pass": "CLAY"}], ["fake"],
                               port=worker.port)
        self.assertTrue(refused["available"])
        self.assertIn("missing.png", refused["error"])
        self.assertIn("unknown", client.score(images, ["nope"], port=worker.port)["error"])
        self.assertEqual(client.unload(port=worker.port)["loaded"], [])
        self.assertEqual(client.health(port=worker.port)["loaded"], [])

    def test_per_asset_scores_and_exits(self) -> None:
        worker = self.worker("--mode", "PER_ASSET")
        front = png(self.folder, "front.png", b"front")
        found = client.score([{"path": front, "view": "front", "pass": "CLAY"}], ["fake"], port=worker.port)
        self.assertTrue(found["available"], found)
        self.assertEqual(worker.process.wait(10), 0)  # it exits once it has answered

    def test_idle_unload(self) -> None:
        worker = self.worker("--mode", "RESIDENT", "--idle", "0.5")
        front = png(self.folder, "front.png", b"front")
        _ = client.score([{"path": front, "view": "front", "pass": "CLAY"}], ["fake"], port=worker.port)
        self.assertEqual(client.health(port=worker.port)["loaded"], ["fake"])
        deadline = time.monotonic() + 5.0
        while client.health(port=worker.port)["loaded"] and time.monotonic() < deadline:
            time.sleep(0.1)
        self.assertEqual(client.health(port=worker.port)["loaded"], [])

    def test_client_without_worker(self) -> None:
        free = free_port()
        start = time.monotonic()
        for found in (client.health(port=free), client.unload(port=free),
                      client.score([{"path": "x.png", "view": "front", "pass": "CLAY"}], ["fake"], port=free)):
            self.assertFalse(found["available"])
            self.assertIn(str(free), found["reason"])
        self.assertLess(time.monotonic() - start, 2.0)

    def test_worker_killed_midway(self) -> None:
        worker = self.worker("--mode", "RESIDENT", "--fake-delay", "30")
        front = png(self.folder, "front.png", b"front")
        found: list[dict[str, Any]] = []
        scoring = threading.Thread(target=lambda: found.append(
            client.score([{"path": front, "view": "front", "pass": "CLAY"}], ["fake"], port=worker.port, timeout=20.0)))
        scoring.start()
        time.sleep(1.0)
        os.kill(worker.process.pid, signal.SIGKILL)
        scoring.join(10.0)
        self.assertFalse(scoring.is_alive())
        self.assertFalse(found[0]["available"])
        self.assertIn("reason", found[0])

    def test_fetch_refuses_unconfirmed(self) -> None:
        licences = self.folder / "licences.json"
        entry = {"id": "acme/model", "repo": "acme/model", "revision": "0" * 40, "files": ["model.safetensors"],
                 "sha256": {"model.safetensors": "0" * 64}, "licence": "apache-2.0", "source_url": "https://example.invalid",
                 "verified": "2026-12-05", "confirmed": None, "notes": ""}
        _ = licences.write_text(json.dumps({"format": "AGENT_CRITIC_LICENCES", "version": 1, "models": [entry]}))
        with mock.patch.object(fetch, "_download") as download:
            self.assertEqual(fetch.main(["acme/model", "--licences", str(licences)]), 2)
            self.assertEqual(fetch.main(["other/model", "--licences", str(licences)]), 2)
            download.assert_not_called()
        # The shipped file: Brandon confirmed every model but PickScore_v1 (2026-12-05, Task 134);
        # each confirmed one is pinned, so fetch.py may download it.
        shipped = fetch.read_licences(HERE / "licences.json")
        self.assertEqual({model["id"] for model in shipped if model["confirmed"] is None}, {"yuvalkirstain/PickScore_v1"})
        self.assertEqual([fetch.refusal(model) for model in shipped if model["confirmed"] is not None], [None] * 5)

    def test_fetch_checks_sha256(self) -> None:
        licences = self.folder / "licences.json"
        good, bad = b"weights", b"tampered"
        entry = {"id": "acme/model", "repo": "acme/model", "revision": "a" * 40, "files": ["model.safetensors"],
                 "sha256": {"model.safetensors": hashlib.sha256(good).hexdigest()}, "licence": "apache-2.0",
                 "source_url": "https://example.invalid", "verified": "2026-12-05", "confirmed": "2026-12-05",
                 "notes": ""}
        _ = licences.write_text(json.dumps({"format": "AGENT_CRITIC_LICENCES", "version": 1, "models": [entry]}))
        for content, code in ((good, 0), (bad, 1)):
            with self.subTest(content=content):
                held = self.folder / "hub" / "model.safetensors"
                held.parent.mkdir(exist_ok=True)
                _ = held.write_bytes(content)
                with mock.patch.object(fetch, "_download", return_value=[held]) as download, \
                        mock.patch.dict(os.environ, {"HF_HOME": str(self.folder / "hub")}):
                    self.assertEqual(fetch.main(["acme/model", "--licences", str(licences)]), code)
                download.assert_called_once()
                self.assertEqual(held.exists(), code == 0)  # a file that fails its check is removed

        class XetDownloadError(Exception):  # huggingface_hub raises types beyond OSError
            pass

        with mock.patch.object(fetch, "_download", side_effect=XetDownloadError("the transfer broke")):
            self.assertEqual(fetch.main(["acme/model", "--licences", str(licences)]), 1)

    def test_worker_refuses_reserved_ports(self) -> None:
        import worker

        with mock.patch.object(worker, "Server") as server:
            for reserved in (9876, 9877, 8558, 8559):
                with self.subTest(port=reserved):
                    self.assertEqual(worker.main(["--port", str(reserved), "--mode", "RESIDENT"]), 2)
            server.assert_not_called()  # it never binds them

    def test_client_refuses_reserved_ports(self) -> None:
        import launch

        images = [{"path": "x.png", "view": "front", "pass": "CLAY"}]
        # Any request that got as far as the network would fail this test, and never leave this process.
        with mock.patch.object(client._OPENER, "open", side_effect=AssertionError("a request went out")):  # pyright: ignore[reportPrivateUsage]
            for reserved in (9876, 9877, 8558, 8559):
                with self.subTest(port=reserved):
                    with mock.patch.dict(os.environ, {client.PORT_VARIABLE: str(reserved)}), \
                            self.assertRaises(ValueError):
                        _ = client.port()
                    for call in (client.health, client.unload, client.shutdown, launch.start, launch.stop):
                        self.assertRaises(ValueError, call, port=reserved)
                    self.assertRaises(ValueError, client.score, images, ["fake"], port=reserved)

    def test_failed_load_unloads(self) -> None:
        import models
        import worker

        broken = mock.Mock(ALWAYS_ADVISORY=False, WORST="min", PASSES=("CLAY",))  # weights in, then the tokenizer fails
        broken.load.side_effect = OSError("no tokenizer")
        critic = worker.Critic("RESIDENT", 30.0, None)
        front = png(self.folder, "front.png", b"front")
        with mock.patch.object(models, "backend", return_value=broken), self.assertRaises(OSError):
            _ = critic.score({"images": [{"path": front, "view": "front", "pass": "CLAY"}], "models": ["broken"]})
        broken.unload.assert_called_once_with()  # what it put on the GPU is dropped
        self.assertEqual(critic.loaded, {})

    def test_refuses_foreign_requests(self) -> None:
        import http.client

        worker = self.worker("--mode", "RESIDENT")
        for method, headers, status in (("GET", {"Host": "rebound.example"}, 403),
                                        ("POST", {"Host": "rebound.example:9891", "Content-Type": "application/json"}, 403),
                                        ("POST", {"Host": "127.0.0.1", "Content-Type": "text/plain"}, 415)):
            with self.subTest(method=method, headers=headers):
                connection = http.client.HTTPConnection("127.0.0.1", worker.port, timeout=5)
                try:
                    connection.request(method, "/health" if method == "GET" else "/unload",
                                       body=None if method == "GET" else b"{}", headers=headers)
                    response = connection.getresponse()
                    _ = response.read()
                    response.close()
                finally:
                    connection.close()
                self.assertEqual(response.status, status)
        self.assertTrue(client.health(port=worker.port)["available"])  # it still answers its own client

    def test_per_asset_exits_when_idle(self) -> None:
        worker = self.worker("--mode", "PER_ASSET", "--idle", "0.5")
        self.assertEqual(worker.process.wait(10), 0)  # no score came: it leaves

    def test_idle_never_cuts_a_score(self) -> None:
        worker = self.worker("--mode", "PER_ASSET", "--idle", "1.5", "--fake-delay", "4")
        front = png(self.folder, "front.png", b"front")
        found = client.score([{"path": front, "view": "front", "pass": "CLAY"}], ["fake"], port=worker.port,
                             timeout=20.0)
        self.assertTrue(found["available"], found)  # a score longer than --idle still finishes
        self.assertIn("front", found["scores"]["fake"])

    def test_launch_refuses_low_memory(self) -> None:
        import launch

        low = f"MemTotal: {60 * GIB // 1024} kB\nMemAvailable: {20 * GIB // 1024} kB\n"
        with mock.patch.object(launch, "_meminfo", return_value=low), \
                mock.patch.object(subprocess, "Popen") as popen:
            found = launch.start(port=free_port())
        self.assertFalse(found["started"])
        self.assertIn("16 GiB", found["reason"])
        popen.assert_not_called()

    def test_launch_starts_and_stops(self) -> None:
        import launch

        if shutil.which("systemd-run") is None or shutil.which("systemctl") is None:
            self.skipTest("no systemd user session")
        at = free_port()
        plenty = f"MemTotal: {60 * GIB // 1024} kB\nMemAvailable: {40 * GIB // 1024} kB\n"
        with mock.patch.object(launch, "_meminfo", return_value=plenty):
            found = launch.start(port=at, mode="RESIDENT")
        self.addCleanup(launch.stop, port=at)
        self.assertTrue(found["started"], found)
        self.assertEqual(found["port"], at)
        self.assertTrue(Path(found["log"]).is_relative_to(self.labels))
        state = client.health(port=at)
        self.assertEqual((state["available"], state["mode"]), (True, "RESIDENT"))
        again = launch.start(port=at)  # one already answers: it is not started twice
        self.assertEqual((again["started"], again["running"]), (False, True))
        self.assertTrue(launch.stop(port=at)["stopped"])
        self.assertFalse(client.health(port=at)["available"])

    def test_launch_after_a_worker_killed_at_its_cap(self) -> None:
        """
        A worker killed at its memory cap leaves no failed unit behind, so the next start runs it
        again instead of systemd refusing the unit's name (exit 1).
        """
        import launch

        if shutil.which("systemd-run") is None or shutil.which("systemctl") is None:
            self.skipTest("no systemd user session")
        at = free_port()
        self.addCleanup(subprocess.run, ["systemctl", "--user", "reset-failed", f"{launch.unit(at)}.scope"],
                        check=False, capture_output=True)
        plenty = f"MemTotal: {60 * GIB // 1024} kB\nMemAvailable: {40 * GIB // 1024} kB\n"
        with mock.patch.object(launch, "_meminfo", return_value=plenty), \
                mock.patch.object(policy, "memory_cap", return_value=20 * 1024 * 1024):  # the module launch uses
            tries = [launch.start(port=at, mode="RESIDENT", wait=60.0) for _ in range(2)]
        for found in tries:
            self.assertFalse(found["started"], found)
            self.assertIn("code -9", found["reason"])  # killed at the cap both times

    def test_advisory_until_calibrated(self) -> None:
        from agent_labels import connect

        worker = self.worker("--mode", "RESIDENT")
        front = [{"path": png(self.folder, "front.png", b"front"), "view": "front", "pass": "CLAY"}]
        self.assertEqual(client.score(front, ["fake"], port=worker.port)["advisory"], {"fake": True})
        conn = connect()
        try:
            with conn:
                _ = conn.execute("INSERT INTO calibration (gate, model, threshold, catch_rate, false_reject, n_good, "
                                 "n_bad, created_at) VALUES ('G4', 'fake', 0.5, 0.9, 0.05, 20, 20, '2026-12-05')")
        finally:
            conn.close()
        self.assertEqual(client.score(front, ["fake"], port=worker.port)["advisory"], {"fake": False})

    @unittest.skipUnless(have("facebook/dinov2-base"), "needs the critic venv and DINOv2's weights (fetch.py)")
    def test_dino_same_image_identical(self) -> None:
        import bible

        worker = self.worker("--mode", "RESIDENT")
        cube, tree = draw(self.folder / "cube.png", "cube"), draw(self.folder / "tree.png", "tree")
        added = bible.add("test", [{"path": cube, "view": "front", "pass": "CLAY"}])
        self.assertEqual(added["renders"], 1)
        same = client.score([{"path": cube, "view": "front", "pass": "CLAY"}], ["dino"], bible="test",
                            port=worker.port)
        self.assertTrue(same["available"], same)
        self.assertAlmostEqual(same["scores"]["dino"]["front"], 0.0, places=4)
        other = client.score([{"path": tree, "view": "front", "pass": "CLAY"}], ["dino"], bible="test",
                             port=worker.port)
        self.assertGreater(other["scores"]["dino"]["front"], 0.05)
        self.assertEqual(other["advisory"], {"dino": True})
        missing = client.score([{"path": cube, "view": "front", "pass": "CLAY"}], ["dino"], bible="nothing",
                               port=worker.port)
        self.assertIn("bible", missing["error"])

    @unittest.skipUnless(have("facebook/dinov2-base"), "needs the critic venv and DINOv2's weights (fetch.py)")
    def test_bible_worst_view(self) -> None:
        import bible

        worker = self.worker("--mode", "RESIDENT")
        views = ("front", "left", "back", "right")
        gold = [{"path": draw(self.folder / f"gold_{view}.png", "cube", turn), "view": view, "pass": "CLAY"}
                for turn, view in enumerate(views)]
        _ = bible.add("test", gold)
        asset = [dict(panel) for panel in gold]
        asset[2]["path"] = draw(self.folder / "noise.png", "noise")  # the back
        found = client.score(asset, ["dino"], bible="test", port=worker.port)
        self.assertEqual(found["worst"], {"dino": "back"}, found)

    @unittest.skipUnless(have("google/siglip2-base-patch16-224"), "needs the critic venv and SigLIP 2's weights")
    def test_siglip_text_match(self) -> None:
        worker = self.worker("--mode", "RESIDENT")
        panel = [{"path": draw(self.folder / "cube.png", "cube"), "view": "front", "pass": "TOON"}]
        cube = client.score(panel, ["siglip"], "a red cube", port=worker.port)
        tree = client.score(panel, ["siglip"], "a green tree", port=worker.port)
        self.assertTrue(cube["available"], cube)
        self.assertGreater(cube["scores"]["siglip"]["front"], tree["scores"]["siglip"]["front"])
        self.assertIn("text", client.score(panel, ["siglip"], port=worker.port)["error"])

    @unittest.skipUnless(have("google/siglip2-base-patch16-224"), "needs the critic venv and SigLIP 2's weights")
    def test_siglip_ignores_case(self) -> None:
        worker = self.worker("--mode", "RESIDENT")
        panel = [{"path": draw(self.folder / "cube.png", "cube"), "view": "front", "pass": "TOON"}]
        lower = client.score(panel, ["siglip"], "a red cube", port=worker.port)
        upper = client.score(panel, ["siglip"], "A Red CUBE", port=worker.port)
        self.assertAlmostEqual(lower["scores"]["siglip"]["front"], upper["scores"]["siglip"]["front"], places=6)

    @unittest.skipUnless(have("THUDM/ImageReward") and have("bert-base-uncased"),
                         "needs the critic venv and ImageReward's weights and tokenizer")
    def test_aesthetic_runs(self) -> None:
        import math

        worker = self.worker("--mode", "PER_ASSET")
        panels = [{"path": draw(self.folder / f"{view}.png", "cube", turn), "view": view, "pass": "TOON"}
                  for turn, view in enumerate(("front", "back"))]
        found = client.score(panels, ["aesthetic"], "a red cube", port=worker.port)
        self.assertTrue(found["available"], found)
        self.assertEqual(set(found["scores"]["aesthetic"]), {"front", "back"})
        self.assertTrue(all(math.isfinite(value) for value in found["scores"]["aesthetic"].values()))

    def turntable(self, kind: str) -> list[dict[str, str]]:
        """``kind`` drawn for Reward3D's four TOON views (front, right, back, left at 10 degrees up)."""
        return [{"path": draw(self.folder / f"{kind}_{view}.png", kind, turn), "view": view, "pass": "TOON"}
                for turn, view in enumerate(("az0el10", "az90el10", "az180el10", "az270el10"))]

    @unittest.skipUnless(have("yejunliang23/Reward3D") and have("bert-base-uncased"),
                         "needs the critic venv and Reward3D's weights and tokenizer")
    def test_reward3d_shape(self) -> None:
        import math

        worker = self.worker("--mode", "PER_ASSET")
        found = client.score(self.turntable("cube"), ["reward3d"], "a red cube", port=worker.port)
        self.assertTrue(found["available"], found)
        self.assertEqual(list(found["scores"]["reward3d"]), ["turntable"])  # one score for the asset
        self.assertTrue(math.isfinite(found["scores"]["reward3d"]["turntable"]))
        self.assertIs(found["advisory"]["reward3d"], True)  # an internal offline gate: always advisory

    @unittest.skipUnless(have("yejunliang23/Reward3D") and have("bert-base-uncased"),
                         "needs the critic venv and Reward3D's weights and tokenizer")
    def test_reward3d_inconsistent_back(self) -> None:
        worker = self.worker("--mode", "RESIDENT")
        same = self.turntable("cube")
        swapped = [*same[:2], {**same[2], "path": draw(self.folder / "tree_back.png", "tree")}, same[3]]
        consistent = client.score(same, ["reward3d"], "a red cube", port=worker.port)
        broken = client.score(swapped, ["reward3d"], "a red cube", port=worker.port)
        self.assertGreater(consistent["scores"]["reward3d"]["turntable"], broken["scores"]["reward3d"]["turntable"])
        missing = client.score(same[:3], ["reward3d"], "a red cube", port=worker.port)
        self.assertIn("az270el10", missing["error"])  # all four views are needed
        self.assertIn("text", client.score(same, ["reward3d"], port=worker.port)["error"])

    def planted(self, n: int = 100, dims: int = 32, *, source: str = "triage", seed: int = 3,
                pairs: int = 0) -> tuple[dict[str, Any], Any]:
        """
        ``n`` assets with synthetic features and a planted direction: those on its positive side
        labelled ACCEPT, the rest REJECT (``source`` ``implicit``: as promoted and regenerated),
        and ``pairs`` pairs won by the asset further along it. Returns the features and the direction.
        """
        import numpy as np
        from agent_labels import add_label, add_pair, connect

        rng = np.random.default_rng(seed)
        direction = rng.normal(size=dims)
        found = {f"asset{index:03d}": rng.normal(size=dims).astype(np.float32) for index in range(n)}
        conn = connect()
        try:
            for asset, vector in found.items():
                good = float(vector @ direction) > 0.0
                event = None if source != "implicit" else ("promoted" if good else "regenerated")
                _ = add_label(conn, asset, "ACCEPT" if good else "REJECT", source=source, event=event)
            names = list(found)
            for _index in range(pairs):
                a, b = rng.choice(len(names), size=2, replace=False)
                first, second = names[int(a)], names[int(b)]
                winner = "A" if float(found[first] @ direction) > float(found[second] @ direction) else "B"
                _ = add_pair(conn, first, second, winner)
        finally:
            conn.close()
        return found, direction

    @unittest.skipUnless(have_torch(), "needs torch (the critic venv)")
    def test_train_refuses_below_minimum(self) -> None:
        import taste

        found, _direction = self.planted(3)
        refused = taste.train(features=found)
        self.assertFalse(refused["trained"])
        self.assertEqual((refused["explicit"], refused["min_labels"]), (3, 80))
        self.assertIn("min_labels", refused["reason"])
        self.assertFalse((self.labels / "taste").exists())  # nothing saved
        with self.assertRaisesRegex(ValueError, "min_labels"):
            _ = taste.train(min_labels=-1, features=found)
        with self.assertRaisesRegex(ValueError, "folds"):
            _ = taste.train(folds=1, features=found)

    @unittest.skipUnless(have_torch(), "needs torch (the critic venv)")
    def test_train_separates_synthetic(self) -> None:
        import numpy as np
        import taste

        found, direction = self.planted(100, pairs=150)
        trained = taste.train(features=found)
        self.assertTrue(trained["trained"], trained)
        self.assertEqual((trained["explicit"], trained["labels"], trained["pairs"]), (100, 100, 150))
        self.assertGreaterEqual(trained["auc"], 0.9)
        self.assertGreaterEqual(trained["pair_accuracy"], 0.8)
        path = Path(trained["path"])
        self.assertEqual(path.parent, self.labels / "taste")
        self.assertRegex(path.name, r"^\d{4}-\d{2}-\d{2}\.pt$")
        critic = taste.read(path)
        self.assertEqual((critic.auc, critic.pair_accuracy), (trained["auc"], trained["pair_accuracy"]))
        names = list(found)
        p = critic.p_accept(np.stack([found[name] for name in names]))
        good = np.array([float(found[name] @ direction) > 0.0 for name in names])
        self.assertGreater(float(p[good].mean()), 0.7)
        self.assertLess(float(p[~good].mean()), 0.3)
        ranked = critic.rank(np.stack([found[name] for name in names]))
        self.assertGreater(float(np.corrcoef(ranked, [found[name] @ direction for name in names])[0, 1]), 0.8)
        again = taste.train(features=found)
        self.assertEqual(again["auc"], trained["auc"])  # seeded: the same folds and fits

    @unittest.skipUnless(have_torch(), "needs torch (the critic venv)")
    def test_implicit_weighting(self) -> None:
        import numpy as np
        import taste

        found, _direction = self.planted(100, source="implicit")
        refused = taste.train(features=found)
        self.assertEqual(refused["explicit"], 0)  # implicit labels do not count towards min_labels
        implicit = taste.read(Path(taste.train(min_labels=0, features=found)["path"]))
        (self.labels / "labels.sqlite").unlink()  # the same labels, marked explicit
        _ = self.planted(100, source="panel")
        explicit = taste.read(Path(taste.train(min_labels=0, features=found)["path"]))
        vectors = np.stack(list(found.values()))
        moved = {name: float(np.abs(critic.p_accept(vectors) - 0.5).mean())
                 for name, critic in (("implicit", implicit), ("explicit", explicit))}
        self.assertLess(moved["implicit"], moved["explicit"])  # weighted 0.5: less evidence

    @unittest.skipUnless(have("facebook/dinov2-base") and have("google/siglip2-base-patch16-224"),
                         "needs the critic venv and the DINOv2 and SigLIP 2 weights")
    def test_taste_from_sheets(self) -> None:
        import taste
        from agent_labels import add_label, add_sheet, connect

        def sheet(kind: str, turn: int) -> dict[str, str]:
            folder = self.labels / "sheets" / f"{kind}{turn}"
            folder.mkdir(parents=True)
            image = draw(folder / "front.png", kind, turn)
            panels = [{"path": "front.png", "view": "front", "pass": name} for name in ("CLAY", "TOON")]
            _ = (folder / "panels.json").write_text(json.dumps({"panels": panels}), encoding="utf-8")
            return {"path": image, "folder": str(folder)}

        conn = connect()
        try:
            for turn in range(4):
                for kind, verdict in (("cube", "ACCEPT"), ("tree" if turn % 2 else "noise", "REJECT")):
                    made = sheet(kind, turn)
                    _ = add_sheet(conn, f"{kind}{turn}", made["folder"], kind="panels")
                    _ = add_label(conn, f"{kind}{turn}", verdict, source="panel")
        finally:
            conn.close()
        trained = taste.train(min_labels=8, folds=2)
        self.assertTrue(trained["trained"], trained)
        self.assertEqual((trained["explicit"], trained["assets"]), (8, 8))
        self.assertEqual(len(list((self.labels / "taste" / "features").glob("*.npz"))), 8)  # cached per sheet
        with mock.patch.object(taste, "encoders", side_effect=AssertionError("the cache was not used")):
            self.assertEqual(taste.train(min_labels=8, folds=2)["auc"], trained["auc"])
        worker = self.worker("--mode", "RESIDENT")
        scored = {kind: client.score([{"path": draw(self.folder / f"{kind}.png", kind), "view": "front", "pass": name}
                                      for name in ("CLAY", "TOON")], ["taste"], port=worker.port)
                  for kind in ("cube", "tree")}
        self.assertEqual(list(scored["cube"]["scores"]["taste"]), ["asset"], scored)  # one value for the asset
        self.assertGreater(scored["cube"]["scores"]["taste"]["asset"], scored["tree"]["scores"]["taste"]["asset"])
        self.assertIs(scored["cube"]["advisory"]["taste"], True)  # until calibrated

    def test_load_refusal_is_a_4xx_and_keeps_the_others(self) -> None:
        """
        A model that cannot load (no taste critic trained here) is refused by name, a 400 the
        client reports as an error; asked with another model, that one's scores still come back,
        with the refusal beside them. A PER_ASSET worker that scored nothing waits for the next
        request; once it has scored it is done (D15, D27).
        """
        worker = self.worker("--mode", "PER_ASSET", "--idle", "30")
        front = [{"path": png(self.folder, "front.png", b"front"), "view": "front", "pass": "CLAY"}]
        refused = client.score(front, ["taste"], port=worker.port)
        self.assertTrue(refused["available"], refused)
        self.assertIn("taste", refused["error"])
        self.assertIn("trained", refused["error"])
        self.assertIsNone(worker.process.poll())
        found = client.score(front, ["fake", "taste"], port=worker.port)
        self.assertTrue(found["available"], found)
        self.assertEqual(set(found["scores"]), {"fake"})
        self.assertEqual(set(found["advisory"]), {"fake"})
        self.assertIn("trained", found["errors"]["taste"])
        self.assertEqual(worker.process.wait(10), 0)

    def test_one_model_failing_keeps_the_others(self) -> None:
        """A model that fails while scoring costs only its own scores; alone, it is the worker's failure as before (D27)."""
        import models
        import worker

        broken = mock.Mock(ALWAYS_ADVISORY=False, WORST="min", PASSES=("CLAY",))
        broken.score.side_effect = RuntimeError("CUDA error: out of memory")
        real = models.backend

        def backend(name: str) -> Any:
            return broken if name == "broken" else real(name)

        critic = worker.Critic("RESIDENT", 30.0, None)
        images = [{"path": png(self.folder, "front.png", b"front"), "view": "front", "pass": "CLAY"}]
        with mock.patch.object(models, "backend", side_effect=backend):
            found = critic.score({"images": images, "models": ["fake", "broken"]})
            self.assertEqual(set(found["scores"]), {"fake"})
            self.assertIn("out of memory", found["errors"]["broken"])
            with self.assertRaisesRegex(RuntimeError, "out of memory"):
                _ = critic.score({"images": images, "models": ["broken"]})

    def test_other_service_is_no_worker(self) -> None:
        """Another HTTP service on the critic's port is not taken for a worker, and launch.start does not start one there (D30)."""
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

        import launch

        class Other(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                body = b'{"status": "ok"}'
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                _ = self.wfile.write(body)

            @override
            def log_message(self, format: str, *args: Any) -> None:
                del format, args

        server = ThreadingHTTPServer(("127.0.0.1", 0), Other)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        at = int(server.server_address[1])
        state = client.health(port=at)
        self.assertFalse(state["available"], state)
        self.assertIn("not as", state["reason"])
        plenty = f"MemTotal: {60 * GIB // 1024} kB\nMemAvailable: {40 * GIB // 1024} kB\n"
        with mock.patch.object(launch, "_meminfo", return_value=plenty), \
                mock.patch.object(subprocess, "Popen") as popen:
            found = launch.start(port=at)
        self.assertFalse(found["started"], found)
        self.assertIn(str(at), found["reason"])
        popen.assert_not_called()

    def test_launch_waits_for_its_own_worker(self) -> None:
        """
        start counts only the worker it started (by its pid) as up, not another answering the
        port; and a start that times out reaps the process it killed (D16).
        """
        import launch

        if shutil.which("systemd-run") is None or shutil.which("systemctl") is None:
            self.skipTest("no systemd user session")
        at = free_port()
        self.addCleanup(launch.stop, port=at)
        made: list[subprocess.Popen[Any]] = []
        real = subprocess.Popen

        def recording(*args: Any, **kwargs: Any) -> subprocess.Popen[Any]:
            process = real(*args, **kwargs)
            if cast(list[str], args[0])[0] == "systemd-run":  # the worker, not a systemctl query
                made.append(process)
            return process

        stale: dict[str, Any] = {"available": True, "service": client.SERVICE, "mode": "RESIDENT", "loaded": [],
                                 "pid": 1}

        def health(**_kwargs: Any) -> dict[str, Any]:  # nothing before the start, then always another worker
            return stale if made else {"available": False, "reason": "nothing yet"}

        plenty = f"MemTotal: {60 * GIB // 1024} kB\nMemAvailable: {40 * GIB // 1024} kB\n"
        with mock.patch.object(launch, "_meminfo", return_value=plenty), \
                mock.patch.object(subprocess, "Popen", side_effect=recording), \
                mock.patch.object(client, "health", side_effect=health):
            found = launch.start(port=at, mode="RESIDENT", wait=3.0)
        self.assertFalse(found["started"], found)
        self.assertIn("did not answer", found["reason"])
        self.assertEqual(len(made), 1)
        self.assertIsNotNone(made[0].returncode)  # killed and waited on: no zombie

    def test_per_asset_worker_starts_again(self) -> None:
        """A PER_ASSET worker closes once it has scored: health says so at once, and the next start runs a new one (D16, D31)."""
        import launch

        if shutil.which("systemd-run") is None or shutil.which("systemctl") is None:
            self.skipTest("no systemd user session")
        at = free_port()
        self.addCleanup(launch.stop, port=at)
        front = [{"path": png(self.folder, "front.png", b"front"), "view": "front", "pass": "CLAY"}]
        plenty = f"MemTotal: {60 * GIB // 1024} kB\nMemAvailable: {40 * GIB // 1024} kB\n"
        with mock.patch.object(launch, "_meminfo", return_value=plenty):
            first = launch.start(port=at, mode="PER_ASSET")
            self.assertTrue(first["started"], first)
            self.assertTrue(client.score(front, ["fake"], port=at)["available"])
            self.assertFalse(client.health(port=at)["available"])  # closing or gone, never still up
            second = launch.start(port=at, mode="PER_ASSET")
        self.assertTrue(second["started"], second)
        self.assertNotEqual(second["pid"], first["pid"])
        self.assertTrue(client.score(front, ["fake"], port=at)["available"])

    @unittest.skipUnless(have_torch(), "needs torch (the critic venv)")
    def test_train_without_held_out_rows(self) -> None:
        """One asset carrying both verdicts leaves cross-validation no training rows: no AUC, and the notes say why (D24)."""
        import numpy as np
        import taste
        from agent_labels import add_label, connect

        conn = connect()
        try:
            _ = add_label(conn, "only", "ACCEPT", source="panel")
            _ = add_label(conn, "only", "REJECT", source="panel")
        finally:
            conn.close()
        trained = taste.train(min_labels=0, features={"only": np.ones(8, np.float32)})
        self.assertTrue(trained["trained"], trained)
        self.assertIsNone(trained["auc"])
        self.assertTrue(any("cross-validat" in note for note in trained["notes"]), trained["notes"])

    def test_feature_cache_follows_the_panels(self) -> None:
        """A sheet's features are made again when a panel's image changes, its listing untouched (D25)."""
        import numpy as np
        import taste
        from agent_labels import add_sheet, connect

        folder = self.labels / "sheets" / "one"
        folder.mkdir(parents=True)
        picture = folder / "front.png"
        _ = picture.write_bytes(b"first")
        listing = folder / "panels.json"
        _ = listing.write_text(json.dumps({"panels": [{"path": "front.png", "view": "front", "pass": "CLAY"}]}),
                               encoding="utf-8")
        made: list[str] = []

        def features(panels: list[dict[str, str]], _held: object) -> Any:
            made.append(Path(panels[0]["path"]).read_bytes().decode())
            return np.full(4, len(made), np.float32)

        conn = connect()
        try:
            _ = add_sheet(conn, "one", str(folder), kind="panels")
            with mock.patch.object(taste, "encoders", return_value={}), \
                    mock.patch.object(taste, "panel_features", side_effect=features):
                first, _notes = taste.sheet_features(conn)
                again, _notes = taste.sheet_features(conn)
                stamp = listing.stat().st_mtime_ns
                _ = picture.write_bytes(b"second")
                os.utime(listing, ns=(stamp, stamp))
                changed, _notes = taste.sheet_features(conn)
        finally:
            conn.close()
        self.assertEqual(made, ["first", "second"])
        self.assertEqual(float(again["one"][0]), float(first["one"][0]))
        self.assertEqual(float(changed["one"][0]), 2.0)

    def test_taste_reads_the_toon_panels(self) -> None:
        """taste's features read the TOON panels it is trained on, also beside lookdev renders (D28)."""
        import numpy as np
        from models import dino, siglip
        from models import taste as model

        def embedded(width: int) -> Any:
            return np.zeros((1, width), np.float32)

        panels = [{"path": "clay.png", "view": "front", "pass": "CLAY"},
                  {"path": "toon.png", "view": "front", "pass": "TOON"},
                  {"path": "lit.png", "view": "front", "pass": "LOOKDEV"}]
        for given, read in ((panels, ["toon.png"]), ([panels[0], panels[2]], ["lit.png"])):
            with mock.patch.object(dino, "embed", return_value=embedded(model.DIMS["dino"])), \
                    mock.patch.object(siglip, "embed_images", return_value=embedded(model.DIMS["siglip"])) as images:
                _ = model.panel_features(given, {"dino": None, "siglip": None})
            self.assertEqual(images.call_args.args[0], read)

    def test_binds_localhost_only(self) -> None:
        worker = self.worker("--mode", "RESIDENT")
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as route:  # no packet is sent
            try:
                route.connect(("10.255.255.255", 1))
                lan = str(route.getsockname()[0])
            except OSError:
                lan = "127.0.0.1"
        if lan.startswith("127."):
            self.skipTest("this machine has no address besides loopback")
        with socket.socket() as attempt, self.assertRaises(OSError):
            attempt.settimeout(2.0)
            attempt.connect((lan, worker.port))
        self.assertTrue(client.health(port=worker.port)["available"])

    def test_gym_unloads_critic(self) -> None:
        import gym
        import test_gym
        import ue

        worker = self.worker("--mode", "RESIDENT")
        front = png(self.folder, "front.png", b"front")
        _ = client.score([{"path": front, "view": "front", "pass": "CLAY"}], ["fake"], port=worker.port)
        self.assertEqual(client.health(port=worker.port)["loaded"], ["fake"])
        path = test_gym.manifest(self.folder)
        seen: list[object] = []

        class Stop(Exception):
            pass

        def fake_run(_project: Path, _script: Path, **_kwargs: Any) -> ue.UERun:
            seen.append(client.health(port=worker.port).get("loaded"))
            raise Stop

        def fake_project(path: Path, *, plugins: tuple[str, ...] = ()) -> Path:
            _ = plugins
            return Path(path) / "Project.uproject"

        def no_build(_project: Path) -> None:
            return None

        def fake_views(_manifest: object, _views: object) -> list[gym.View]:
            return [("front", (0.0, -1.0, 0.0), (0.0, 0.0, 1.0))]

        with mock.patch.object(ue, "run_script", fake_run), mock.patch.object(ue, "make_project", fake_project), \
                mock.patch.object(gym, "_build", no_build), mock.patch.object(gym, "_blender_views", fake_views):
            with mock.patch.dict(os.environ, {client.PORT_VARIABLE: str(worker.port)}), self.assertRaises(Stop):
                _ = gym.run(str(path), views=["front"], project=self.folder / "Project")
            self.assertEqual(seen, [[]])  # unloaded before Unreal ran
            worker.stop()
            with mock.patch.dict(os.environ, {client.PORT_VARIABLE: str(worker.port)}), self.assertRaises(Stop):
                _ = gym.run(str(path), views=["front"], project=self.folder / "Project")  # no worker: it goes ahead
        self.assertEqual(len(seen), 2)


def cast_any(value: object) -> Any:
    return value


def free_port() -> int:
    """A port nothing listens on now (bound then released)."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


if __name__ == "__main__":
    _ = unittest.main()
