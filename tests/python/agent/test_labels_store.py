# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# unittest keeps per-test state in attributes set by setUp, not __init__.
# pyright: reportUninitializedInstanceVariable=false

"""The label store and the GPU lock, inside Blender's Python (its bundled sqlite3)."""

import os
import tempfile
import threading
import time
import unittest
from pathlib import Path
from typing import override

import agent_labels
from agent_labels import gpu


class LabelsTest(unittest.TestCase):
    @override
    def setUp(self) -> None:
        self.tmp: tempfile.TemporaryDirectory[str] = tempfile.TemporaryDirectory()
        self.old: str | None = os.environ.get("BLENDER_AGENT_LABELS")
        os.environ["BLENDER_AGENT_LABELS"] = str(Path(self.tmp.name) / "labels")

    @override
    def tearDown(self) -> None:
        if self.old is None:
            os.environ.pop("BLENDER_AGENT_LABELS", None)
        else:
            os.environ["BLENDER_AGENT_LABELS"] = self.old
        self.tmp.cleanup()

    def test_schema_and_round_trip(self) -> None:
        conn = agent_labels.connect()
        try:
            self.assertEqual(conn.execute("PRAGMA journal_mode").fetchone()[0], "wal")
            self.assertEqual(conn.execute("PRAGMA user_version").fetchone()[0], agent_labels.SCHEMA_VERSION)
            folder = agent_labels.labels_dir()
            if os.name != "nt":  # has no such modes
                self.assertEqual(folder.stat().st_mode & 0o777, 0o700)

            aid = agent_labels.asset_id("kit/wall_door.blend")
            self.assertEqual(len(aid), 16)
            self.assertEqual(aid, agent_labels.asset_id("kit/wall_door.blend"))
            agent_labels.add_asset(conn, aid, name="WallDoor", source="kit", tier="T2", kind="modular")
            agent_labels.add_label(conn, aid, "REJECT", tags="TS", note="melted frame")
            agent_labels.add_label(conn, aid, "ACCEPT", source="implicit", event="promoted")
            other = agent_labels.asset_id("kit/wall.blend")
            agent_labels.add_asset(conn, other, name="Wall", source="kit")
            agent_labels.add_pair(conn, aid, other, "B", consistent=True)
            agent_labels.set_threshold(conn, "G1", "silhouette", 0.83, view="front", region="all",
                                       source="calibrated")

            rows = conn.execute("SELECT verdict, tags, note, source, weight FROM labels ORDER BY id").fetchall()
            self.assertEqual([tuple(r) for r in rows],
                             [("REJECT", "ST", "melted frame", "triage", 1.0),
                              ("ACCEPT", "", "", "implicit", agent_labels.IMPLICIT_WEIGHT["promoted"])])
            pair = conn.execute("SELECT a, b, winner, consistent FROM pairs").fetchone()
            self.assertEqual(tuple(pair), (aid, other, "B", 1))
            self.assertEqual(agent_labels.threshold(conn, "G1", "silhouette", view="front", region="all"), 0.83)
            # A tier-specific lookup falls back to the generic row.
            self.assertEqual(agent_labels.threshold(conn, "G1", "silhouette", tier="T2", kind="modular",
                                                    view="front", region="all"), 0.83)
            self.assertIsNone(agent_labels.threshold(conn, "G1", "silhouette", view="back", region="all"))
            # View and region fall back too, and the most specific row wins (tier, then kind, view, region).
            agent_labels.set_threshold(conn, "G1", "silhouette", 0.7)
            self.assertEqual(agent_labels.threshold(conn, "G1", "silhouette", view="back", region="all"), 0.7)
            self.assertEqual(agent_labels.threshold(conn, "G1", "silhouette", view="front", region="all"), 0.83)
            agent_labels.set_threshold(conn, "G1", "silhouette", 0.75, tier="T2")
            self.assertEqual(agent_labels.threshold(conn, "G1", "silhouette", tier="T2", view="back", region="all"),
                             0.75)
            self.assertEqual(agent_labels.threshold(conn, "G1", "silhouette", tier="T2", view="front",
                                                    region="all"), 0.75)

            with self.assertRaisesRegex(ValueError, "verdict"):
                agent_labels.add_label(conn, aid, "MAYBE")
            with self.assertRaisesRegex(ValueError, "tags"):
                agent_labels.add_label(conn, aid, "REJECT", tags="X")
            with self.assertRaisesRegex(TypeError, "tags"):
                agent_labels.add_label(conn, aid, "REJECT", tags=3)  # pyright: ignore[reportArgumentType] (an MCP caller's JSON)
            with self.assertRaisesRegex(ValueError, "event"):
                agent_labels.add_label(conn, aid, "ACCEPT", source="implicit")
            with self.assertRaisesRegex(ValueError, "winner"):
                agent_labels.add_pair(conn, aid, other, "C")
            with self.assertRaisesRegex(ValueError, "value"):
                agent_labels.set_threshold(conn, "G1", "silhouette", float("nan"))
            with self.assertRaisesRegex(ValueError, "value"):
                agent_labels.set_threshold(conn, "G1", "silhouette", 10**400)
            with self.assertRaisesRegex(ValueError, "reason"):
                agent_labels.enqueue(conn, aid, "later")

            # The queue: open items by priority, one open item per asset and reason.
            first = agent_labels.enqueue(conn, other, "audit")
            agent_labels.enqueue(conn, aid, "cap_hit")
            agent_labels.enqueue(conn, aid, "manual_review")
            self.assertEqual(agent_labels.enqueue(conn, other, "audit"), first)
            self.assertEqual([item["reason"] for item in agent_labels.next_items(conn)],
                             ["manual_review", "cap_hit", "audit"])
            self.assertEqual(len(agent_labels.next_items(conn, limit=1)), 1)
        finally:
            conn.close()

    def test_sheets(self) -> None:
        conn = agent_labels.connect()
        try:
            aid = agent_labels.asset_id("kit/door.blend")
            agent_labels.add_asset(conn, aid, name="Door", source="kit")
            path = agent_labels.labels_dir() / "sheets" / "door.png"
            first = agent_labels.add_sheet(conn, aid, path, kind="diagnostic")
            second = agent_labels.add_sheet(conn, aid, str(path), kind="diagnostic")
            self.assertNotEqual(first, second)
            row = conn.execute("SELECT asset_id, path, kind FROM sheets WHERE id = ?", (first,)).fetchone()
            self.assertEqual(tuple(row), (aid, str(path), "diagnostic"))
            with self.assertRaisesRegex(ValueError, "path"):
                agent_labels.add_sheet(conn, aid, "door.png", kind="diagnostic")  # a relative path
            with self.assertRaisesRegex(ValueError, "kind"):
                agent_labels.add_sheet(conn, aid, path, kind="")
            with self.assertRaisesRegex(TypeError, "path"):
                agent_labels.add_sheet(conn, aid, 3, kind="diagnostic")  # pyright: ignore[reportArgumentType] (an MCP caller's JSON)
        finally:
            conn.close()

    def test_refuses_blender_config(self) -> None:
        os.environ["BLENDER_AGENT_LABELS"] = str(Path.home() / ".config" / "blender" / "5.3" / "x")
        with self.assertRaisesRegex(ValueError, "BLENDER_AGENT_LABELS"):
            agent_labels.labels_dir()
        self.assertFalse((Path.home() / ".config" / "blender" / "5.3" / "x").exists())

    def test_gpu_lock_serialises(self) -> None:
        events: list[str] = []
        holding = threading.Event()

        def second() -> None:
            holding.wait(5.0)
            with gpu.lock("critic", timeout=10.0):
                events.append("critic")

        thread = threading.Thread(target=second)
        thread.start()
        with gpu.lock("unreal"):
            holder = gpu.holder()
            assert holder is not None
            self.assertEqual((holder["owner"], holder["pid"]), ("unreal", os.getpid()))
            holding.set()
            time.sleep(0.3)
            events.append("unreal")
        thread.join(10.0)
        self.assertEqual(events, ["unreal", "critic"])
        self.assertIsNone(gpu.holder())

    def test_gpu_lock_timeout(self) -> None:
        with gpu.lock("unreal"):
            result: list[BaseException] = []

            def late() -> None:
                try:
                    with gpu.lock("critic", timeout=0.2):
                        pass
                except TimeoutError as error:
                    result.append(error)

            thread = threading.Thread(target=late)
            thread.start()
            thread.join(5.0)
        self.assertEqual(len(result), 1)
        self.assertIn("unreal", str(result[0]))
        with self.assertRaisesRegex(ValueError, "owner"), gpu.lock(""):
            pass
        with self.assertRaisesRegex(ValueError, "timeout"), gpu.lock("critic", timeout=10**400):
            pass
