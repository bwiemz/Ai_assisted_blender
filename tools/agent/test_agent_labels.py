# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# unittest keeps per-test state in attributes set by setUp, not __init__.
# pyright: reportUninitializedInstanceVariable=false

"""
``agent_labels`` outside Blender, as the MCP server, the critic worker and the triage app use it.
Run with the system Python (3.11+, stdlib only)::

    python3 tools/agent/test_agent_labels.py
"""

import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from typing import override

MODULES = Path(__file__).resolve().parents[2] / "scripts" / "modules"
sys.path.insert(0, str(MODULES))

import agent_labels
from agent_labels import gpu

HOLD = """
import sys, time
from agent_labels import gpu
with gpu.lock("child"):
    print("held", flush=True)
    time.sleep(60)
"""


class OutsideBlenderTest(unittest.TestCase):
    @override
    def setUp(self) -> None:
        self.tmp: tempfile.TemporaryDirectory[str] = tempfile.TemporaryDirectory()
        os.environ["BLENDER_AGENT_LABELS"] = str(Path(self.tmp.name) / "labels")

    @override
    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_round_trip_stdlib(self) -> None:
        conn = agent_labels.connect()
        try:
            aid = agent_labels.asset_id("prop/crate")
            agent_labels.add_asset(conn, aid, name="Crate", source="props", tier="T3", kind="prop")
            agent_labels.add_label(conn, aid, "POLISH", tags="M")
            agent_labels.add_gate_results(conn, aid, [
                {"gate": "G1", "check": "manifold", "view": None, "region": None, "value": 0.0,
                 "threshold": 0.0, "passed": True, "advisory": False}])
            row = conn.execute("SELECT gate, \"check\", passed, advisory FROM gate_results").fetchone()
            self.assertEqual(tuple(row), ("G1", "manifold", 1, 0))
        finally:
            conn.close()
        # Re-opening an existing store does not migrate again.
        again = agent_labels.connect()
        try:
            self.assertEqual(again.execute("SELECT count(*) FROM labels").fetchone()[0], 1)
        finally:
            again.close()

    def test_gpu_lock_released_on_death(self) -> None:
        env = dict(os.environ, PYTHONPATH=str(MODULES))
        child = subprocess.Popen([sys.executable, "-c", HOLD], env=env, stdout=subprocess.PIPE, text=True)
        try:
            assert child.stdout is not None
            self.assertEqual(child.stdout.readline().strip(), "held")
            holder = gpu.holder()
            assert holder is not None
            self.assertEqual((holder["owner"], holder["pid"]), ("child", child.pid))
            os.kill(child.pid, signal.SIGKILL)
            child.wait(5.0)
            start = time.monotonic()
            with gpu.lock("parent", timeout=1.0):
                self.assertLess(time.monotonic() - start, 1.0)
        finally:
            if child.poll() is None:
                child.kill()
                child.wait(5.0)
            if child.stdout is not None:
                child.stdout.close()


    def test_gpu_lock_is_reentrant_in_its_thread(self) -> None:
        """A holder taking the GPU again (an Unreal run inside a check that holds it) goes straight
        on and keeps the outer record; another thread still waits for it."""
        with gpu.lock("outer", timeout=1.0):
            start = time.monotonic()
            with gpu.lock("inner", timeout=0.5):
                holder = gpu.holder()
                assert holder is not None
                self.assertEqual(holder["owner"], "outer")
            self.assertLess(time.monotonic() - start, 0.5)
            holder = gpu.holder()
            assert holder is not None
            self.assertEqual(holder["owner"], "outer")  # the inner block left the outer's hold
            waited: list[BaseException] = []

            def other() -> None:
                try:
                    with gpu.lock("other", timeout=0.3):
                        pass
                except TimeoutError as error:
                    waited.append(error)

            thread = threading.Thread(target=other)
            thread.start()
            thread.join(5.0)
            self.assertEqual(len(waited), 1)
        self.assertIsNone(gpu.holder())
        with gpu.lock("after", timeout=0.5):  # released for good, the depth back to none
            pass


if __name__ == "__main__":
    unittest.main()
