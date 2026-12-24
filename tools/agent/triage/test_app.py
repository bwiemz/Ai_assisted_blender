# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# (tmp, old, conn and client are set in setUp, as unittest does)
# pyright: reportUninitializedInstanceVariable=false

"""
The triage app against a throwaway label store: its queue, labels and sheets through FastAPI's
TestClient, and the real server's binding. Run with the installed triage venv:
``~/BlenderAgent/install/triage/.venv/bin/python tools/agent/triage/test_app.py``.
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, override
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.append(str(HERE.parents[2] / "scripts" / "modules"))  # agent_labels

import agent_labels
import app
from fastapi.testclient import TestClient

PNG = b"\x89PNG\r\n\x1a\n" + b"a sheet"
LOCAL = "http://127.0.0.1"


class TriageTest(unittest.TestCase):
    tmp: tempfile.TemporaryDirectory[str]
    old: str | None
    conn: sqlite3.Connection
    client: TestClient

    @override
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.old = os.environ.get("BLENDER_AGENT_LABELS")
        os.environ["BLENDER_AGENT_LABELS"] = str(Path(self.tmp.name) / "labels")
        self.conn = agent_labels.connect()
        self.client = TestClient(app.create_app(), base_url=LOCAL)

    @override
    def tearDown(self) -> None:
        self.client.close()
        self.conn.close()
        if self.old is None:
            os.environ.pop("BLENDER_AGENT_LABELS", None)
        else:
            os.environ["BLENDER_AGENT_LABELS"] = self.old
        self.tmp.cleanup()

    def asset(self, name: str, *, sheet: bool = False) -> str:
        """A recorded asset, with a sheet under the store's ``sheets`` folder when asked."""
        aid = agent_labels.asset_id(f"test/{name}")
        _ = agent_labels.add_asset(self.conn, aid, name=name, source="test", tier="T2")
        if sheet:
            path = agent_labels.labels_dir() / "sheets" / f"{name}.png"
            path.parent.mkdir(parents=True, exist_ok=True)
            _ = path.write_bytes(PNG)
            _ = agent_labels.add_sheet(self.conn, aid, path, kind="diagnostic")
        return aid

    def queue(self) -> list[dict[str, Any]]:
        found = self.client.get("/api/queue")
        self.assertEqual(found.status_code, 200, found.text)
        return list(found.json()["items"])

    def labels(self) -> list[tuple[Any, ...]]:
        return [tuple(row) for row in self.conn.execute(
            "SELECT asset_id, verdict, tags, note, source, weight FROM labels ORDER BY id")]

    def test_label_round_trip(self) -> None:
        door = self.asset("Door", sheet=True)
        _ = agent_labels.enqueue(self.conn, door, "cap_hit")
        items = self.queue()
        self.assertEqual([(item["asset_id"], item["reason"]) for item in items], [(door, "cap_hit")])
        self.assertEqual(items[0]["name"], "Door")
        shown = self.client.get(items[0]["sheet_url"])
        self.assertEqual((shown.status_code, shown.content), (200, PNG))
        sent = self.client.post("/api/label", json={"asset_id": door, "verdict": 3, "tags": "ts",
                                                    "note": "melted frame"})
        self.assertEqual(sent.status_code, 200, sent.text)
        self.assertEqual(sent.json()["tags"], "ST")
        self.assertEqual(self.labels(), [(door, "REJECT", "ST", "melted frame", "triage", 1.0)])
        self.assertIsNotNone(self.conn.execute("SELECT done_at FROM queue").fetchone()[0])  # the item is done
        self.assertEqual(self.queue(), [])  # labelled: not offered again
        self.assertEqual(self.client.get("/api/queue").json()["today"]["labelled"], 1)
        for body, status in (({"asset_id": door, "verdict": 4}, 422), ({"asset_id": door, "verdict": True}, 422),
                             ({"asset_id": door, "verdict": "1"}, 422), ({"asset_id": door, "verdict": 1.0}, 422),
                             ({"asset_id": door, "verdict": 1, "tags": "X"}, 400),
                             ({"asset_id": door, "verdict": 1, "why": "x"}, 422),
                             ({"asset_id": "0000000000000000", "verdict": 1}, 404), ({"verdict": 1}, 422)):
            with self.subTest(body=body):
                refused = self.client.post("/api/label", json=body)
                self.assertEqual(refused.status_code, status, refused.text)
        not_json = self.client.post("/api/label", content=json.dumps({"asset_id": door, "verdict": 1}),
                                    headers={"Content-Type": "text/plain"})
        self.assertEqual(not_json.status_code, 415)  # a cross-site form cannot post a label
        with TestClient(app.create_app(), base_url="http://triage.example") as foreign:
            self.assertEqual(foreign.get("/api/queue").status_code, 400)  # DNS rebinding: an unknown Host
        self.assertEqual(len(self.labels()), 1)  # nothing refused was written

    def test_queue_priority(self) -> None:
        fresh = self.asset("Fresh", sheet=True)  # never labelled: bootstrap
        hero = self.asset("Hero")
        capped = self.asset("Capped")
        _ = agent_labels.enqueue(self.conn, capped, "cap_hit")
        _ = agent_labels.enqueue(self.conn, hero, "manual_review")
        near, far = self.asset("Near"), self.asset("Far")
        _ = agent_labels.add_gate_results(self.conn, near, [{"gate": "G1", "check": "silhouette", "value": 0.95,
                                                             "threshold": 1.0, "passed": False, "advisory": False}])
        _ = agent_labels.add_gate_results(self.conn, far, [{"gate": "G1", "check": "silhouette", "value": 0.5,
                                                            "threshold": 1.0, "passed": False, "advisory": False}])
        day = "2026-12-01"
        drawn = next(f"Audit{n}" for n in range(1000) if app.audit_draw(agent_labels.asset_id(f"test/Audit{n}"), day))
        missed = next(f"Audit{n}" for n in range(1000)
                      if not app.audit_draw(agent_labels.asset_id(f"test/Audit{n}"), day))
        for name in (drawn, missed):
            _ = agent_labels.add_label(self.conn, self.asset(name), "ACCEPT", source="implicit", event="promoted")
        _ = self.conn.execute("UPDATE labels SET created_at = ?", (f"{day}T10:00:00+00:00",))
        audited = agent_labels.asset_id(f"test/{drawn}")
        expected = [(fresh, "bootstrap"), (hero, "manual_review"), (capped, "cap_hit"), (near, "borderline"),
                    (audited, "audit")]
        self.assertEqual([(item["asset_id"], item["reason"]) for item in self.queue()], expected)
        self.assertEqual([(item["asset_id"], item["reason"]) for item in self.queue()], expected)  # no repeats
        self.assertEqual(self.client.post("/api/label", json={"asset_id": near, "verdict": 1}).status_code, 200)
        self.assertNotIn(near, [item["asset_id"] for item in self.queue()])  # labelled since: not borderline again
        self.assertEqual(self.client.get("/api/queue", params={"limit": 2}).json()["items"][1]["reason"],
                         "manual_review")
        self.assertEqual(self.client.get("/api/queue", params={"limit": 0}).status_code, 422)

    def test_zero_threshold_pass_is_not_borderline(self) -> None:
        """
        A check passed at a zero threshold (no open edges, no flipped faces) is clean, not
        borderline: only a value within 10 % of a non-zero threshold is near it.
        """
        clean = self.asset("Clean")
        _ = agent_labels.add_gate_results(self.conn, clean, [
            {"gate": "G1", "check": check, "value": 0.0, "threshold": 0.0, "passed": True, "advisory": False}
            for check in ("manifold", "normals", "scale")])
        self.assertEqual(self.queue(), [])

    def test_queued_unrecorded_asset_can_be_labelled(self) -> None:
        """
        The spend gate queues a cap_hit for an asset not made yet, so not in the store: triage can
        still show and label it.
        """
        _ = agent_labels.enqueue(self.conn, "crate_07", "cap_hit")
        items = self.queue()
        self.assertEqual([(item["asset_id"], item["reason"], item["name"]) for item in items],
                         [("crate_07", "cap_hit", "crate_07")])
        sent = self.client.post("/api/label", json={"asset_id": "crate_07", "verdict": 1})
        self.assertEqual(sent.status_code, 200, sent.text)
        self.assertEqual(self.queue(), [])

    def test_bootstrap_stops(self) -> None:
        first = self.asset("First", sheet=True)
        with mock.patch.object(app, "BOOTSTRAP", 1):
            self.assertEqual([item["asset_id"] for item in self.queue()], [first])
            self.assertEqual(self.client.post("/api/label", json={"asset_id": first, "verdict": 1}).status_code, 200)
            _ = self.asset("Second", sheet=True)
            self.assertEqual(self.queue(), [])  # one labelled asset is the whole bootstrap here

    def test_panels_listing_is_not_a_sheet_to_show(self) -> None:
        """A ``panels`` row (a listing for the taste critic, not a picture) neither bootstraps an
        asset nor replaces its newest picture."""
        listing = agent_labels.labels_dir() / "sheets" / "panels" / "panels.json"
        listing.parent.mkdir(parents=True, exist_ok=True)
        _ = listing.write_text('{"panels": []}', encoding="utf-8")
        bare = self.asset("Bare")
        _ = agent_labels.add_sheet(self.conn, bare, listing, kind="panels")
        crate = self.asset("Crate", sheet=True)
        picture = int(self.conn.execute("SELECT max(id) FROM sheets WHERE asset_id = ?", (crate,)).fetchone()[0])
        _ = agent_labels.add_sheet(self.conn, crate, listing, kind="panels")
        items = self.queue()
        self.assertEqual([item["asset_id"] for item in items], [crate])
        self.assertEqual(items[0]["sheet_id"], picture)
        self.assertEqual(self.client.get(items[0]["sheet_url"]).status_code, 200)

    def test_sheet_path_traversal(self) -> None:
        door = self.asset("Door", sheet=True)
        outside = Path(self.tmp.name) / "secret.png"  # a picture, so only the folder check refuses it
        _ = outside.write_bytes(PNG)
        sheets = agent_labels.labels_dir() / "sheets"
        (sheets / "link.png").symlink_to(outside)
        wrong = [agent_labels.add_sheet(self.conn, door, path, kind="diagnostic") for path in
                 (outside, sheets / "link.png", sheets / ".." / "labels.sqlite", sheets / "gone.png")]
        for url in ("/sheet/../../etc/passwd", "/sheet/..%2F..%2Fetc%2Fpasswd", "/sheet/%2Fetc%2Fpasswd",
                    "/sheet/999", "/sheet/-1", *(f"/sheet/{sheet}" for sheet in wrong)):
            with self.subTest(url=url):
                self.assertEqual(self.client.get(url).status_code, 404)
        good = self.conn.execute("SELECT min(id) FROM sheets").fetchone()[0]
        self.assertEqual(self.client.get(f"/sheet/{good}").status_code, 200)

    def test_binds_localhost(self) -> None:
        for port in (9876, 9877, 8558, 8559, 70000):
            with self.subTest(port=port), self.assertRaisesRegex(ValueError, "port"):
                _ = app.check_port(port)  # refused before anything binds
        env = {**os.environ, "BLENDER_AGENT_LABELS": str(Path(self.tmp.name) / "labels")}
        server = subprocess.Popen([sys.executable, str(HERE / "app.py"), "--port", "0"], stdout=subprocess.PIPE,
                                  stderr=subprocess.DEVNULL, text=True, env=env)
        try:
            assert server.stdout is not None
            ready = server.stdout.readline()
            self.assertTrue(ready.startswith(f"{app.READY} "), ready)
            found = json.loads(ready.split(" ", 1)[1])
            self.assertEqual(found["host"], "127.0.0.1")
            port = int(found["port"])
            listening = [line.split() for line in Path("/proc/net/tcp").read_text(encoding="utf-8").splitlines()[1:]
                         if line.split()[3] == "0A" and int(line.split()[1].split(":")[1], 16) == port]
            self.assertEqual([fields[1].split(":")[0] for fields in listening], ["0100007F"])  # 127.0.0.1 only
            over_ipv6 = Path("/proc/net/tcp6")  # not there on a machine without IPv6
            self.assertFalse(over_ipv6.is_file() and over_ipv6.read_text(encoding="utf-8").count(f":{port:04X} "))
        finally:
            server.terminate()
            _ = server.wait(10)
            if server.stdout is not None:
                server.stdout.close()

    def test_page_has_hotkeys(self) -> None:
        page = self.client.get("/")
        self.assertEqual(page.status_code, 200)
        self.assertTrue(page.headers["content-type"].startswith("text/html"))
        found = re.search(r'<script id="keys" type="application/json">(.*?)</script>', page.text, re.DOTALL)
        self.assertIsNotNone(found)
        keys: dict[str, Any] = json.loads(found.group(1)) if found else {}
        self.assertEqual({key: keys.get(key) for key in "123"}, {"1": "ACCEPT", "2": "POLISH", "3": "REJECT"})
        self.assertEqual({key: keys.get(key) for key in "sptmf"}, {key: key.upper() for key in "sptmf"})
        self.assertTrue({"ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown"} <= set(keys))
        self.assertNotRegex(page.text, r"https?://")  # one offline page: nothing fetched from elsewhere


if __name__ == "__main__":
    unittest.main()
