# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# unittest keeps per-test state in attributes set by setUp, not __init__.
# pyright: reportUninitializedInstanceVariable=false

"""
The paid-generation gate: the spend ledger, the PreToolUse hook on Meshy and Tripo tools, and
the guard on the agent's own shell and file tools. Stdlib only, no network, no paid call::

    python3 tools/agent/spend/test_spend.py
"""

import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from collections.abc import Mapping
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime
from pathlib import Path
from typing import Any, override
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[2] / "scripts" / "modules")]

import agent_labels
import guard  # pyright: ignore[reportImplicitRelativeImport] (run beside it, as Claude Code runs the hooks)
import hook  # pyright: ignore[reportImplicitRelativeImport] (run beside it, as Claude Code runs the hooks)
import ledger  # pyright: ignore[reportImplicitRelativeImport] (run beside it, as Claude Code runs the hooks)
import spend  # pyright: ignore[reportImplicitRelativeImport] (run beside it, as Brandon runs the command line)

IMAGE = "mcp__meshy__meshy_image_to_3d"
MULTI = "mcp__meshy__meshy_multi_image_to_3d"
TRIPO = "mcp__tripo__tripo_make"
NOON = datetime(2026, 12, 7, 12, 0, 0).timestamp()  # local noon: a day and a month from either edge
DAY = 86400.0


class SpendTest(unittest.TestCase):
    @override
    def setUp(self) -> None:
        self.tmp: tempfile.TemporaryDirectory[str] = tempfile.TemporaryDirectory()
        self.folder: Path = Path(self.tmp.name)
        self.old: str | None = os.environ.get("BLENDER_AGENT_LABELS")
        os.environ["BLENDER_AGENT_LABELS"] = str(self.folder / "labels")
        self.now: float = NOON
        self.ledger: ledger.Ledger = self.make()

    @override
    def tearDown(self) -> None:
        if self.old is None:
            os.environ.pop("BLENDER_AGENT_LABELS", None)
        else:
            os.environ["BLENDER_AGENT_LABELS"] = self.old
        self.tmp.cleanup()

    def make(self, **caps: float) -> ledger.Ledger:
        policy = ledger.load_policy()
        if caps:
            policy = {**policy, "caps": {**policy["caps"], **caps}}
        return ledger.Ledger(policy=policy, clock=lambda: self.now, create=True)

    def image(self, name: str, suffix: str = ".png") -> str:
        path = self.folder / f"{name}{suffix}"
        path.write_bytes(name.encode("utf-8") * 64)
        return str(path)

    def reserve(self, path: str, *, tier: int = 3, asset: str = "crate", part: str | None = None,
                loop: str | None = None, framing_ok: bool = True, book: ledger.Ledger | None = None,
                **params: object) -> dict[str, Any]:
        inputs = {"file_path": path, **params}
        return (book or self.ledger).reserve("meshy", IMAGE, ledger.input_hash(IMAGE, inputs), tier=tier,
                                             asset=asset, part=part, loop=loop,
                                             est_usd=ledger.price_usd(IMAGE, inputs), framing_ok=framing_ok)

    def test_hook_denies_without_reservation(self) -> None:
        out = hook.decide({"tool_name": IMAGE, "tool_input": {"file_path": self.image("a")}})
        assert out is not None
        decision = out["hookSpecificOutput"]
        self.assertEqual((decision["hookEventName"], decision["permissionDecision"]), ("PreToolUse", "deny"))
        self.assertIn("reservation", decision["permissionDecisionReason"])

    def test_reserve_then_call(self) -> None:
        a = self.image("a")
        made = self.reserve(a, tier=2, asset="wall")
        self.assertIn("reservation", made, made)
        self.assertAlmostEqual(made["est_usd"], 0.60)  # latest, textured: 30 credits
        allowed = self.ledger.consume(IMAGE, {"file_path": a})
        self.assertTrue(allowed.allow, allowed.reason)
        again = self.ledger.consume(IMAGE, {"file_path": a})
        self.assertFalse(again.allow)
        self.assertIn("reservation", again.reason)
        # Through the hook: an allowed call gets no decision, so the normal permission flow runs.
        b = self.image("b")
        self.reserve(b, tier=2, asset="wall")
        self.assertIsNone(hook.decide({"tool_name": IMAGE, "tool_input": {"file_path": b}}, book=self.ledger))
        status = self.ledger.status()
        self.assertAlmostEqual(status["day_usd"], 1.20)
        # A reservation lives an hour.
        c = self.image("c")
        self.reserve(c, tier=2, asset="arch")
        self.now += 3601.0
        late = self.ledger.consume(IMAGE, {"file_path": c})
        self.assertFalse(late.allow)

    def test_input_hash_must_match(self) -> None:
        self.reserve(self.image("a"))
        other = self.ledger.consume(IMAGE, {"file_path": self.image("b")})
        self.assertFalse(other.allow)
        self.assertIn("reservation", other.reason)
        # A call that costs more than its reservation is no match either.
        c = self.image("c")
        self.reserve(c, asset="lamp", should_texture=False)
        dearer = self.ledger.consume(IMAGE, {"file_path": c})
        self.assertFalse(dearer.allow)
        self.assertIn("reserved", dearer.reason)

    def test_tier_caps(self) -> None:
        # Tier 3: one generation, no paid retries (a consumed call counts).
        a = self.image("a")
        self.reserve(a, asset="crate")
        self.assertTrue(self.ledger.consume(IMAGE, {"file_path": a}).allow)
        retry = self.reserve(self.image("a2"), asset="crate")
        self.assertEqual(retry.get("fallback"), "LOCAL_OR_TRIAGE", retry)
        # Tier 2: at most two generations (live reservations count too).
        self.assertIn("reservation", self.reserve(self.image("b1"), tier=2, asset="wall"))
        self.assertIn("reservation", self.reserve(self.image("b2"), tier=2, asset="wall"))
        third = self.reserve(self.image("b3"), tier=2, asset="wall")
        self.assertEqual(third.get("fallback"), "FREEZE_BEST_SEED", third)
        # Tier 1: at most three part calls per hero.
        for index, part in enumerate(("eye_L", "eye_R", "hair_bangs")):
            self.assertIn("reservation", self.reserve(self.image(f"h{index}"), tier=1, asset="lyra", part=part))
        fourth = self.reserve(self.image("h4"), tier=1, asset="lyra", part="ear_L")
        self.assertEqual(fourth.get("fallback"), "MANUAL_REVIEW", fourth)
        with self.assertRaisesRegex(ValueError, "part"):
            self.reserve(self.image("h5"), tier=1, asset="kai")
        # One paid regeneration per polish loop, whatever the asset.
        self.assertIn("reservation", self.reserve(self.image("l1"), tier=2, asset="door", loop="loop-1"))
        second = self.reserve(self.image("l2"), tier=2, asset="gate", loop="loop-1")
        self.assertEqual(second.get("fallback"), "FREEZE_BEST_SEED", second)
        self.assertIn("loop", second["refused"])
        with self.assertRaisesRegex(ValueError, "tier"):
            self.reserve(self.image("t"), tier=4)
        for bad in (2.0, "2", None):
            with self.assertRaisesRegex(TypeError, "tier"):
                self.reserve(self.image("t"), tier=bad)  # pyright: ignore[reportArgumentType] (an MCP caller's JSON)
        with self.assertRaisesRegex(ValueError, "est_usd"):
            _ = self.ledger.reserve("meshy", IMAGE, "0" * 64, tier=3, asset="huge", est_usd=10**400, framing_ok=True)

    def test_tier_fixed_at_first_reservation(self) -> None:
        # Re-declaring an asset's tier would buy it another tier's caps: the first reservation fixes it.
        self.assertIn("reservation", self.reserve(self.image("a"), asset="crate"))
        for tier, part in ((2, None), (1, "lid")):
            moved = self.reserve(self.image(f"b{tier}"), tier=tier, asset="crate", part=part)
            self.assertIn("tier 3", moved.get("refused", ""), moved)
            self.assertEqual(moved.get("fallback"), "LOCAL_OR_TRIAGE", moved)
        self.now += 3601.0  # even once that reservation has expired unused
        later = self.reserve(self.image("c"), tier=2, asset="crate")
        self.assertIn("tier 3", later.get("refused", ""), later)
        self.assertIn("reservation", self.reserve(self.image("d"), asset="crate"))

    def test_home_relative_input_refused(self) -> None:
        # The ledger hashes the file it sees; a tool that does not expand ~ would send another one.
        _ = self.image("a")
        with mock.patch.dict(os.environ, {"HOME": str(self.folder)}):
            with self.assertRaisesRegex(ledger.PolicyError, "absolute"):
                _ = ledger.input_files(IMAGE, {"file_path": "~/a.png"})
            self.assertFalse(self.ledger.consume(IMAGE, {"file_path": "~/a.png"}).allow)

    def test_breaker_stops_earlier_reservations(self) -> None:
        # A reservation made before the breaker tripped is not spent after it.
        book = self.make(day_usd=1.0)
        a = self.image("a")
        self.reserve(a, tier=2, asset="wall", book=book)
        self.assertTrue(book.consume(IMAGE, {"file_path": a}).allow)  # $0.60 of the day's $1.00
        c = self.image("c")
        self.assertIn("reservation", self.reserve(c, tier=2, asset="arch", book=book, ai_model="meshy-6-lite",
                                                  should_texture=False))  # $0.10
        tripped = self.reserve(self.image("d"), tier=2, asset="door", book=book)  # $0.60 more passes $1.00
        self.assertEqual(tripped.get("fallback"), "BLOCKED_UNTIL_UNLOCK", tripped)
        late = book.consume(IMAGE, {"file_path": c, "ai_model": "meshy-6-lite", "should_texture": False})
        self.assertFalse(late.allow)
        self.assertIn("breaker", late.reason)

    def test_missing_ledger_denies(self) -> None:
        # A missing ledger is never quietly recreated: a new one would forget the breaker and the
        # day's spend. Only Brandon recreates it, from his terminal.
        a = self.image("a")
        self.reserve(a)
        path = agent_labels.labels_dir() / "spend.sqlite"
        for suffix in ("", "-wal", "-shm"):
            path.with_name(path.name + suffix).unlink(missing_ok=True)
        payload = {"tool_name": IMAGE, "tool_input": {"file_path": a}}
        out = hook.decide(payload)
        assert out is not None
        self.assertEqual(out["hookSpecificOutput"]["permissionDecision"], "deny")
        self.assertIn("missing", out["hookSpecificOutput"]["permissionDecisionReason"])
        with self.assertRaisesRegex(FileNotFoundError, "missing"):
            _ = self.reserve(self.image("b"))
        with self.assertRaisesRegex(FileNotFoundError, "missing"):
            _ = self.ledger.status()
        self.assertFalse(path.exists())
        path.write_bytes(b"")  # an empty file reads as a database with no tables: denied, and left as it is
        out = hook.decide(payload)
        assert out is not None
        self.assertEqual(out["hookSpecificOutput"]["permissionDecision"], "deny")
        self.assertIn("DatabaseError", out["hookSpecificOutput"]["permissionDecisionReason"])
        self.assertEqual(path.stat().st_size, 0)

    def test_cap_fallbacks(self) -> None:
        self.reserve(self.image("a"), asset="crate")
        prop = self.reserve(self.image("b"), asset="crate")
        self.assertEqual(ledger.fallback_queue(prop, "crate"), "cap_hit")
        for index in range(3):
            self.reserve(self.image(f"h{index}"), tier=1, asset="lyra", part=f"part_{index}")
        hero = self.reserve(self.image("h3"), tier=1, asset="lyra", part="part_3")
        self.assertEqual(ledger.fallback_queue(hero, "lyra"), "manual_review")
        for index in range(2):
            self.reserve(self.image(f"w{index}"), tier=2, asset="wall")
        wall = self.reserve(self.image("w2"), tier=2, asset="wall")
        self.assertEqual(wall["fallback"], "FREEZE_BEST_SEED")
        self.assertIsNone(ledger.fallback_queue(wall, "wall"))
        conn = agent_labels.connect()
        try:
            queued = [(item["asset_id"], item["reason"]) for item in agent_labels.next_items(conn)]
        finally:
            conn.close()
        self.assertEqual(queued, [("lyra", "manual_review"), ("crate", "cap_hit")])

    def test_daily_cap_race(self) -> None:
        # Scaled down: a $1.00 day and two $0.60 calls stand for $5 left and two $3 calls.
        books = [self.make(day_usd=1.0), self.make(day_usd=1.0)]
        paths = [self.image("a"), self.image("b")]
        for index, (book, path) in enumerate(zip(books, paths, strict=True)):
            self.assertIn("reservation", self.reserve(path, tier=2, asset=f"wall{index}", book=book))
        barrier = threading.Barrier(2)
        results: list[ledger.Decision] = []

        def call(book: ledger.Ledger, path: str) -> None:
            barrier.wait(5.0)
            results.append(book.consume(IMAGE, {"file_path": path}))

        threads = [threading.Thread(target=call, args=pair) for pair in zip(books, paths, strict=True)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(10.0)
        self.assertEqual(sorted(result.allow for result in results), [False, True])
        self.assertTrue(books[0].status()["breaker"]["tripped"])
        self.assertAlmostEqual(books[0].status()["day_usd"], 0.60)

    def test_breaker_needs_unlock(self) -> None:
        book = self.make(day_usd=0.5)
        blocked = self.reserve(self.image("a"), tier=2, asset="wall", book=book)
        self.assertEqual(blocked.get("fallback"), "BLOCKED_UNTIL_UNLOCK", blocked)
        self.assertTrue(book.status()["breaker"]["tripped"])
        self.now += DAY  # a new day: the breaker stays tripped
        cheap = self.reserve(self.image("b"), tier=2, asset="wall", book=book, ai_model="meshy-6-lite",
                             should_texture=False)
        self.assertEqual(cheap.get("fallback"), "BLOCKED_UNTIL_UNLOCK", cheap)
        free = book.consume("mcp__meshy__meshy_check_balance", {})
        self.assertTrue(free.allow, free.reason)
        # Only from a terminal: the agent's shell has none, whatever route it takes to the ledger.
        with mock.patch.object(ledger, "from_terminal", return_value=False), \
                self.assertRaisesRegex(PermissionError, "terminal"):
            book.unlock("from the agent's shell")
        self.assertTrue(book.status()["breaker"]["tripped"])
        with mock.patch.object(ledger, "from_terminal", return_value=True):
            book.unlock("checked by Brandon")
        self.assertFalse(book.status()["breaker"]["tripped"])
        self.assertIn("reservation", self.reserve(self.image("c"), tier=2, asset="wall", book=book,
                                                  ai_model="meshy-6-lite", should_texture=False))

    def test_policy_denies_processing(self) -> None:
        a = self.image("a")
        glb = self.image("model", ".glb")
        for tool, tool_input in (
                ("mcp__meshy__meshy_remesh", {"input_task_id": "t1"}),
                ("mcp__meshy__meshy_rig", {"input_task_id": "t1"}),
                ("mcp__meshy__meshy_uv_unwrap", {"input_task_id": "t1"}),
                ("mcp__meshy__meshy_retexture", {"input_task_id": "t1"}),
                ("mcp__meshy__meshy_text_to_3d", {"prompt": "a crate"}),
                ("mcp__meshy__meshy_future_tool", {}),
                (TRIPO, {"input": a, "then": "rig"}),
                (TRIPO, {"input": a, "then": "texture"}),
                (TRIPO, {"input": a, "scenario": "game-pc"}),
                (TRIPO, {"input": glb}),
                (TRIPO, {"input": "a wooden crate"}),
                (IMAGE, {"image_url": "https://example.com/a.png"}),
                (IMAGE, {"file_path": a, "ai_model": "meshy-6-lite", "texture_resolution": "8k"}),
                (IMAGE, {"file_path": a, "enable_pbr": True})):
            decision = self.ledger.consume(tool, tool_input)
            self.assertFalse(decision.allow, f"{tool} {tool_input}")
        for tool in ("mcp__meshy__meshy_check_balance", "mcp__tripo__tripo_task_get",
                     "mcp__meshy__meshy_download_model", "mcp__tripo__tripo_balance"):
            self.assertTrue(self.ledger.consume(tool, {}).allow, tool)
        with self.assertRaisesRegex(ValueError, "price"):
            ledger.price_usd(IMAGE, {"file_path": a, "ai_model": "meshy-6", "geometry_resolution": "2k"})
        for name in ("texture_resolution", "geometry_resolution"):  # an MCP caller may send any JSON
            with self.assertRaisesRegex(ValueError, name):
                _ = ledger.price_usd(IMAGE, {"file_path": a, name: ["2k"]})
            self.assertFalse(self.ledger.consume(IMAGE, {"file_path": a, name: {"2k": 1}}).allow)

    def test_prices(self) -> None:
        a = self.image("a")
        cases: list[tuple[str, Mapping[str, object], float]] = [
            (IMAGE, {"file_path": a}, 0.60),
            (IMAGE, {"file_path": a, "should_texture": False}, 0.40),
            (IMAGE, {"file_path": a, "texture_resolution": "8k"}, 0.70),
            (IMAGE, {"file_path": a, "geometry_resolution": "2k"}, 0.70),
            (IMAGE, {"file_path": a, "ai_model": "meshy-6-lite", "should_texture": False}, 0.10),
            (IMAGE, {"file_path": a, "ai_model": "meshy-t2", "model_type": "smart-topology"}, 0.30),
            (MULTI, {"file_paths": [a, self.image("b")]}, 0.60),
            (TRIPO, {"input": a}, 0.30),
        ]
        for tool, tool_input, usd in cases:
            self.assertAlmostEqual(ledger.price_usd(tool, tool_input), usd, msg=f"{tool} {tool_input}")
        # A multi-image input hashes the same in any order.
        b = self.image("b")
        self.assertEqual(ledger.input_hash(MULTI, {"file_paths": [a, b]}),
                         ledger.input_hash(MULTI, {"file_paths": [b, a]}))

    def test_hook_fails_closed(self) -> None:
        a = self.image("a")
        payload = {"tool_name": IMAGE, "tool_input": {"file_path": a}}
        self.reserve(a)  # a live reservation: only the faults below stop the call
        with mock.patch.object(ledger.Ledger, "consume", side_effect=RuntimeError("boom")):
            out = hook.decide(payload)
        assert out is not None
        self.assertEqual(out["hookSpecificOutput"]["permissionDecision"], "deny")
        self.assertIn("boom", out["hookSpecificOutput"]["permissionDecisionReason"])
        (agent_labels.labels_dir() / "spend.sqlite").write_bytes(b"not a database" * 100)
        out = hook.decide(payload)
        assert out is not None
        self.assertEqual(out["hookSpecificOutput"]["permissionDecision"], "deny")
        self.assertIn("DatabaseError", out["hookSpecificOutput"]["permissionDecisionReason"])
        # Garbage on stdin is a deny too, never a crash that lets the call through.
        printed = io.StringIO()
        with mock.patch.object(sys, "stdin", io.StringIO("{not json")), redirect_stdout(printed):
            self.assertEqual(hook.main(), 0)
        self.assertEqual(json.loads(printed.getvalue())["hookSpecificOutput"]["permissionDecision"], "deny")

    def test_hook_script_fails_closed(self) -> None:
        # Run as Claude Code runs it, but with no ledger beside it: an import fault is a deny too,
        # never a crash (exit 1), which Claude Code would treat as a non-blocking error.
        alone = self.folder / "alone"
        alone.mkdir()
        _ = shutil.copy2(HERE / "hook.py", alone / "hook.py")
        env = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}
        run = subprocess.run([sys.executable, str(alone / "hook.py")], capture_output=True, text=True, env=env,
                             input=json.dumps({"tool_name": IMAGE, "tool_input": {"file_path": self.image("a")}}),
                             timeout=60, check=False)
        self.assertEqual(run.returncode, 0, run.stderr)
        out = json.loads(run.stdout)["hookSpecificOutput"]
        self.assertEqual(out["permissionDecision"], "deny")
        self.assertIn("ModuleNotFoundError", out["permissionDecisionReason"])

    def test_guard(self) -> None:
        settings = self.folder / "settings.json"
        settings.write_text(json.dumps({"model": "opus", "hooks": {"PreToolUse": [
            {"matcher": "Write|Edit", "hooks": [{"type": "command", "command": "python3 other.py"}]},
            {"matcher": "mcp__meshy__.*|mcp__tripo__.*", "hooks": [{"type": "command", "onFailure": "block",
                                                                    "command": "python3 x/spend/hook.py"}]},
            {"matcher": "Bash", "hooks": [{"type": "command", "command": "python3 x/spend/guard.py"}]}]}}))
        protected = (settings,)
        project = self.folder / "project" / ".claude" / "settings.local.json"
        blender = "mcp__blender-agent__execute_blender_code"
        agent_root = Path(os.environ.get("BLENDER_AGENT_ROOT") or Path.home() / "BlenderAgent")
        denied: list[dict[str, object]] = [
            {"tool_name": "Bash", "tool_input": {"command": "python3 spend.py unlock"}},
            {"tool_name": "Bash", "tool_input": {"command": "python3 tools/agent/spend/spend.py install"}},
            {"tool_name": "Bash", "tool_input": {"command": "rm ~/BlenderAgent/labels/spend.sqlite"}},
            {"tool_name": "Bash", "tool_input": {"command": "cp x ~/BlenderAgent/install/spend/policy.json"}},
            {"tool_name": "Bash", "tool_input": {"command": "echo '{\"disableAllHooks\": true}' > .claude/s.json"}},
            {"tool_name": "Write", "tool_input": {"file_path": str(agent_labels.labels_dir() / "spend.sqlite"),
                                                  "content": ""}},
            {"tool_name": "Edit", "tool_input": {"file_path": str(agent_root / "install" / "spend" / "policy.json"),
                                                 "old_string": "a", "new_string": "b"}},
            # Settings: the spend entries changed, renamed away or dropped, hooks switched off, or broken JSON.
            {"tool_name": "Edit", "tool_input": {"file_path": str(settings), "old_string": "x/spend/hook.py",
                                                 "new_string": "true"}},
            {"tool_name": "Edit", "tool_input": {"file_path": str(settings), "old_string": "\"Bash\"",
                                                 "new_string": "\"Bashful\""}},
            {"tool_name": "Edit", "tool_input": {"file_path": str(settings), "old_string": "\"PreToolUse\"",
                                                 "new_string": "\"PreToolUseOff\""}},
            {"tool_name": "Edit", "tool_input": {"file_path": str(settings), "old_string": "\"block\"",
                                                 "new_string": "\"continue\""}},
            {"tool_name": "MultiEdit", "tool_input": {"file_path": str(settings), "edits": [
                {"old_string": "\"opus\"", "new_string": "\"sonnet\""},
                {"old_string": "\"model\"", "new_string": "\"disableAllHooks\": true, \"model\""}]}},
            {"tool_name": "Write", "tool_input": {"file_path": str(settings), "content": "{}"}},
            {"tool_name": "Edit", "tool_input": {"file_path": str(settings), "old_string": "\"opus\"",
                                                 "new_string": "\"opus\",,"}},
            # Python reads NaN and Infinity; Claude Code's JSON.parse does not, and would drop the file.
            {"tool_name": "Edit", "tool_input": {"file_path": str(settings), "old_string": "\"opus\"",
                                                 "new_string": "NaN"}},
            # An edit the guard cannot replay (the Edit tool may still apply it, after normalising quotes).
            {"tool_name": "Edit", "tool_input": {"file_path": str(settings), "old_string": "“opus”",
                                                 "new_string": "\"sonnet\""}},
            {"tool_name": "NotebookEdit", "tool_input": {"notebook_path": str(settings), "new_source": "x"}},
            {"tool_name": "Write", "tool_input": {"file_path": str(project), "content": "{\"disableAllHooks\": true}"}},
            # Other tools that run code or shell commands.
            {"tool_name": blender, "tool_input": {"code": "open('/h/BlenderAgent/labels/spend.sqlite', 'wb')"}},
            {"tool_name": "mcp__plugin_serena_serena__execute_shell_command",
             "tool_input": {"command": "python3 spend.py unlock --reason x"}},
            # A pseudo-terminal to pass the terminal check, or the ledger driven directly.
            {"tool_name": "Bash", "tool_input": {"command": "script -qc 'python3 x.py' /dev/null"}},
            {"tool_name": "Bash", "tool_input": {"command": "unbuffer python3 x.py"}},
            {"tool_name": "Bash", "tool_input": {"command": "python3 -c 'import pty; pty.spawn([\"sh\"])'"}},
            {"tool_name": "Bash", "tool_input": {"command": "cd ~/x && python3 -c 'import ledger; print(1)'"}},
            {"tool_name": "Bash", "tool_input": {"command": "python3 -c 'from ledger import Ledger'"}},
            {"tool_name": "Bash", "tool_input": {"command": "script -q --command 'python3 x.py' /dev/null"}},
            {"tool_name": "Bash", "tool_input": {"command": "script -qc'python3 x.py' /dev/null"}},
            {"tool_name": "Bash", "tool_input": {"command": "script -q --comm 'python3 x.py' /dev/null"}},
            {"tool_name": "Bash", "tool_input": {"command": "socat - EXEC:'python3 x.py',pty"}},
            {"tool_name": "Bash", "tool_input": {"command": "python3 -c 'import os; os.forkpty()'"}},
            {"tool_name": "Bash", "tool_input": {"command": "python3 -c \"__import__('ledger')\""}},
            {"tool_name": "Bash", "tool_input": {"command": "python3 -c \"importlib.import_module('ledger')\""}},
            # The Tripo command line, and the services' HTTP APIs, spend credits outside the MCP hook.
            {"tool_name": "Bash", "tool_input": {"command": "tripo make /x/a.png"}},
            {"tool_name": "Bash", "tool_input": {"command": "tripo --json make x"}},
            {"tool_name": "Bash", "tool_input": {"command": "~/.local/bin/tripo mesh decimate x"}},
            {"tool_name": "Bash", "tool_input": {"command": "npx tripo-cli ai 'a crate'"}},
            {"tool_name": "Bash", "tool_input": {"command": "cd /tmp && tripo topup"}},
            {"tool_name": "Bash", "tool_input": {"command": "curl -X POST https://api.meshy.ai/openapi/v1/image-to-3d"}},
            {"tool_name": "Bash", "tool_input": {"command": "curl https://api.tripo3d.ai/v2/openapi/task"}},
            {"tool_name": "Bash", "tool_input": {"command": "curl https://API.Meshy.AI./openapi/v1/image-to-3d"}},
            {"tool_name": "Bash", "tool_input": {"command": "t'r'ipo make x"}},
            {"tool_name": "Bash", "tool_input": {"command": "\\tripo make x"}},
            {"tool_name": "Bash", "tool_input": {"command": "\"tripo\" m\"ake\" x"}},
            {"tool_name": "Bash", "tool_input": {"command": "$(which tripo) make x"}},
            {"tool_name": "Bash", "tool_input": {"command": "`which tripo` make x"}},
            {"tool_name": "Bash", "tool_input": {"command": "TRIPO make x"}},
            {"tool_name": "Bash", "tool_input": {"command": "env -S\"tripo make\" x"}},
            {"tool_name": "Bash", "tool_input": {"command": "env -Stripo make x"}},
            {"tool_name": "Bash", "tool_input": {"command": "tripo \\\n  make x"}},
            {"tool_name": "Bash", "tool_input": {"command": "X=tripo; env -S'$X'\"tripo\"=1 tripo=1 tripo make"}},
            # Nesting too deep for Python's parser must not let the guard fail open on a settings file.
            {"tool_name": "Write", "tool_input": {"file_path": str(settings),
                                                  "content": "{\"x\": " + "[" * 100000 + "]" * 100000 + "}"}},
        ]
        for payload in denied:
            out = guard.decide(payload, settings=protected)
            assert out is not None, payload
            self.assertEqual(out["hookSpecificOutput"]["permissionDecision"], "deny", payload)
        allowed: list[dict[str, object]] = [
            {"tool_name": "Bash", "tool_input": {"command": "ls"}},
            {"tool_name": "Bash", "tool_input": {"command": "python3 tools/agent/spend/spend.py status"}},
            {"tool_name": "Write", "tool_input": {"file_path": str(self.folder / "notes.txt"), "content": "x"}},
            {"tool_name": "Edit", "tool_input": {"file_path": str(settings), "old_string": "\"opus\"",
                                                 "new_string": "\"sonnet\""}},
            {"tool_name": "Edit", "tool_input": {"file_path": str(settings), "old_string": "other.py",
                                                 "new_string": "other2.py"}},
            {"tool_name": "Edit", "tool_input": {"file_path": str(project), "old_string": "not in the file",
                                                 "new_string": "x"}},  # no spend entries there: the tool decides
            {"tool_name": "Bash", "tool_input": {"command": "tools/agent/run_tests.sh test_image"}},
            {"tool_name": "Bash", "tool_input": {"command": "ls scripts/modules/agent && cat transcript.txt"}},
            {"tool_name": "Bash", "tool_input": {"command": "git commit -m 'spend: describe the ledger'"}},
            {"tool_name": "Write", "tool_input": {"file_path": str(settings),
                                                  "content": json.dumps(json.loads(settings.read_text()), indent=2)}},
            {"tool_name": "Write", "tool_input": {"file_path": str(project), "content": "{\"model\": \"opus\"}"}},
            {"tool_name": blender, "tool_input": {"code": "import bpy\nbpy.ops.mesh.primitive_cube_add()"}},
            {"tool_name": "mcp__meshy__meshy_check_balance", "tool_input": {}},
            {"tool_name": "Bash", "tool_input": {"command": "tripo balance"}},
            {"tool_name": "Bash", "tool_input": {"command": "tripo --json usage"}},
            {"tool_name": "Bash", "tool_input": {"command": "tripo task get abc && tripo history"}},
            {"tool_name": "Bash", "tool_input": {"command": "git commit -m 'spend: price tripo_make'"}},
        ]
        for payload in allowed:
            self.assertIsNone(guard.decide(payload, settings=protected), payload)

    def test_install_needs_terminal_to_replace(self) -> None:
        with mock.patch.dict(os.environ, {"BLENDER_AGENT_ROOT": str(self.folder / "root")}), \
                mock.patch.object(ledger, "from_terminal", return_value=False):
            dest = spend.install()  # the first install needs no terminal
            self.assertTrue((dest / "hook.py").is_file())
            self.assertTrue((dest / "agent_labels" / "store.py").is_file())
            with self.assertRaisesRegex(RuntimeError, "already installed"):
                _ = spend.install()
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                _ = spend.main(["install", "--force"])  # no way around the terminal
            with mock.patch.object(ledger, "from_terminal", return_value=True):
                self.assertEqual(spend.install(), dest)

    def test_cached_input_refused(self) -> None:
        a = self.image("a")
        self.ledger.record_result(ledger.input_hash(IMAGE, {"file_path": a}), "/models/a.glb")
        cached = self.reserve(a)
        self.assertEqual(cached.get("cached"), "/models/a.glb", cached)
        self.assertIn("refused", cached)
        framed = self.reserve(self.image("b"), framing_ok=False)
        self.assertIn("framing", framed["refused"])


if __name__ == "__main__":
    unittest.main()
