# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# (tmp is set in setUp, as unittest does)
# pyright: reportUninitializedInstanceVariable=false

"""Batch task graphs: ``agent.pdg`` work items in worker Blenders, cached by content."""

import itertools
import json
import tempfile
import textwrap
import time
import unittest
from pathlib import Path
from typing import Any, override

import bpy
from agent import pdg

SQUARE = """
import os, time

def run(item, inputs):
    start = time.time()
    time.sleep(item.get("sleep", 0.0))
    return {"square": item["n"] ** 2, "pid": os.getpid(), "start": start, "end": time.time()}
"""

TOTAL = """
def run(item, inputs):
    return {"total": sum(r["square"] for r in inputs["square"]) + item.get("offset", 0)}
"""

ECHO = """
import bpy

def run(item, inputs):
    return {"echo": item, "version": bpy.app.version_string}
"""


class PdgTest(unittest.TestCase):
    tmp: tempfile.TemporaryDirectory[str]

    @override
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def script(self, name: str, source: str) -> Path:
        path = Path(self.tmp.name, "scripts", f"{name}.py")
        path.parent.mkdir(exist_ok=True)
        _ = path.write_text(textwrap.dedent(source), encoding="utf-8")
        return path

    @property
    def cache(self) -> Path:
        return Path(self.tmp.name, "cache")

    def test_fan_out_and_cache(self) -> None:
        square = pdg.Task("square", self.script("square", SQUARE), items=[{"n": n, "sleep": 1.0} for n in range(4)])
        first = pdg.run_graph([square], cache_dir=self.cache, workers=2)
        report = first["tasks"]["square"]
        self.assertEqual(report["status"], "done")
        self.assertEqual([r["square"] for r in report["results"]], [0, 1, 4, 9])
        self.assertEqual(first["counts"], {"done": 4, "cached": 0, "failed": 0, "skipped": 0})
        # Each item had its own Blender, two at a time.
        self.assertEqual(len({r["pid"] for r in report["results"]}), 4)
        spans = sorted((r["start"], r["end"]) for r in report["results"])
        self.assertTrue(any(b[0] < a[1] for a, b in itertools.pairwise(spans)), "no two items overlapped")
        manifest = json.loads(Path(first["manifest"]).read_text())
        self.assertEqual([i["status"] for i in manifest["tasks"]["square"]["items"]], ["done"] * 4)
        self.assertTrue(all(Path(i["result_file"]).is_file() for i in manifest["tasks"]["square"]["items"]))
        # The same graph again: every item from the cache, nothing run.
        again = pdg.run_graph([square], cache_dir=self.cache, workers=2)
        self.assertEqual(again["tasks"]["square"]["status"], "cached")
        self.assertEqual(again["counts"]["cached"], 4)
        self.assertEqual(again["tasks"]["square"]["results"], report["results"])
        self.assertLess(again["seconds"], 1.0)

    def test_change_reruns_dependents_only(self) -> None:
        square_script = self.script("square", SQUARE)
        total_script = self.script("total", TOTAL)
        echo_script = self.script("echo", ECHO)

        def graph(numbers: list[int], offset: int = 0) -> list[pdg.Task]:
            square = pdg.Task("square", square_script, items=[{"n": n} for n in numbers])
            return [pdg.Task("total", total_script, items=[{"offset": offset}], upstream=[square]),
                    square, pdg.Task("echo", echo_script, items=[{"word": "hi"}])]

        first = pdg.run_graph(graph([1, 2, 3]), cache_dir=self.cache)
        self.assertEqual(first["tasks"]["total"]["results"], [{"total": 14}])
        self.assertEqual(first["tasks"]["echo"]["results"][0]["echo"], {"word": "hi"})

        def statuses(report: dict[str, Any]) -> dict[str, list[str]]:
            return {name: [i["status"] for i in task["items"]] for name, task in report["tasks"].items()}

        # One item changes: it reruns, and so does the task that gathers it; nothing else.
        second = pdg.run_graph(graph([1, 2, 4]), cache_dir=self.cache)
        self.assertEqual(statuses(second), {"square": ["cached", "cached", "done"], "total": ["done"],
                                            "echo": ["cached"]})
        self.assertEqual(second["tasks"]["total"]["results"], [{"total": 21}])
        # A downstream change reruns only that task.
        third = pdg.run_graph(graph([1, 2, 4], offset=100), cache_dir=self.cache)
        self.assertEqual(statuses(third), {"square": ["cached"] * 3, "total": ["done"], "echo": ["cached"]})
        # A script edit reruns its task, and its dependents only if its results change.
        _ = square_script.write_text(square_script.read_text() + "\n# an edit that changes nothing\n")
        fourth = pdg.run_graph(graph([1, 2, 4], offset=100), cache_dir=self.cache)
        self.assertEqual(statuses(fourth)["square"], ["done"] * 3)
        self.assertEqual(statuses(fourth)["echo"], ["cached"])
        # (the squares' results include pids and times, so they differ and the total reruns)
        self.assertEqual(fourth["tasks"]["total"]["results"], [{"total": 121}])

    def test_failure_is_isolated(self) -> None:
        marker = Path(self.tmp.name, "attempts")
        flaky = self.script("flaky", f"""
            from pathlib import Path

            def run(item, inputs):
                if item["n"] == 1:
                    raise RuntimeError("item one always fails")
                if item["n"] == 2:
                    marker = Path({str(marker)!r})
                    count = int(marker.read_text()) if marker.exists() else 0
                    marker.write_text(str(count + 1))
                    if count == 0:
                        raise RuntimeError("the first try fails")
                return {{"n": item["n"]}}
            """)
        first = pdg.Task("flaky", flaky, items=[{"n": n} for n in range(4)], retries=1)
        after = pdg.Task("after", self.script("total", TOTAL), upstream=["flaky"])
        each = pdg.Task("each", self.script("echo", ECHO), upstream=["flaky"], for_each="flaky")
        alone = pdg.Task("alone", self.script("echo2", ECHO), items=[{"x": 1}, {"x": 2}])
        report = pdg.run_graph([first, after, each, alone], cache_dir=self.cache, workers=3)
        flaky_items = report["tasks"]["flaky"]["items"]
        self.assertEqual([i["status"] for i in flaky_items], ["done", "failed", "done", "done"])
        self.assertEqual([i["attempts"] for i in flaky_items], [1, 2, 2, 1])
        self.assertIn("item one always fails", flaky_items[1]["error"])
        self.assertIsNone(report["tasks"]["flaky"]["results"][1])
        self.assertEqual(report["tasks"]["flaky"]["status"], "failed")
        self.assertEqual(report["tasks"]["after"]["status"], "skipped")
        self.assertEqual([i["status"] for i in report["tasks"]["after"]["items"]], ["skipped"])
        self.assertEqual(report["tasks"]["each"]["status"], "skipped")
        self.assertEqual(report["tasks"]["alone"]["status"], "done")
        self.assertEqual(report["counts"], {"done": 5, "cached": 0, "failed": 1, "skipped": 1})
        manifest = json.loads(Path(report["manifest"]).read_text())
        self.assertIn("item one always fails", manifest["tasks"]["flaky"]["items"][1]["error"])
        # Only the failed item runs again: the others are cached.
        again = pdg.run_graph([first, after, each, alone], cache_dir=self.cache)
        self.assertEqual([i["status"] for i in again["tasks"]["flaky"]["items"]], ["cached", "failed", "cached", "cached"])

    def test_equal_items_share_a_cache_entry(self) -> None:
        # Equal items have one cache key: they run at once and both write that entry.
        square = pdg.Task("square", self.script("square", SQUARE), items=[{"n": 3, "sleep": 0.5}] * 4)
        report = pdg.run_graph([square], cache_dir=self.cache, workers=4)
        self.assertEqual([i["status"] for i in report["tasks"]["square"]["items"]], ["done"] * 4)
        self.assertEqual(len({i["key"] for i in report["tasks"]["square"]["items"]}), 1)
        self.assertEqual(list(Path(self.cache, "square").glob("*.partial")), [])

    def test_for_each(self) -> None:
        square = pdg.Task("square", self.script("square", SQUARE), items=[{"n": n} for n in (2, 3)])
        each = pdg.Task("each", self.script("echo", ECHO), upstream=[square], for_each="square")
        report = pdg.run_graph([square, each], cache_dir=self.cache)
        results = report["tasks"]["each"]["results"]
        self.assertEqual([r["echo"]["square"] for r in results], [4, 9])
        self.assertEqual(results[0]["version"], bpy.app.version_string)

    def test_timeout(self) -> None:
        slow = self.script("slow", """
            import time

            def run(item, inputs):
                time.sleep(60)
                return {}
            """)
        start = time.monotonic()
        report = pdg.run_graph([pdg.Task("slow", slow, timeout=3.0)], cache_dir=self.cache)
        self.assertLess(time.monotonic() - start, 30.0)
        item = report["tasks"]["slow"]["items"][0]
        self.assertEqual(item["status"], "failed")
        self.assertIn("timed out after 3 s", item["error"])

    def test_bad_results_and_scripts(self) -> None:
        bad = self.script("bad", """
            def run(item, inputs):
                return [1, 2] if item["kind"] == "list" else {"value": float("nan") if item["kind"] == "nan" else set()}
            """)
        missing = self.script("missing", "x = 1\n")
        report = pdg.run_graph([pdg.Task("bad", bad, items=[{"kind": "list"}, {"kind": "set"}, {"kind": "nan"}]),
                                pdg.Task("missing", missing)], cache_dir=self.cache)
        errors = [i["error"] for i in report["tasks"]["bad"]["items"]]
        self.assertIn("not a dict", errors[0])
        self.assertIn("not JSON serializable", errors[1])
        self.assertIn("not JSON compliant", errors[2])  # NaN fails its item, not the whole graph
        self.assertTrue(Path(report["manifest"]).is_file())
        self.assertIn("no run(item, inputs)", report["tasks"]["missing"]["items"][0]["error"])

    def test_cycle_raises(self) -> None:
        script = self.script("echo", ECHO)
        tasks = [pdg.Task("a", script, upstream=["c"]), pdg.Task("b", script, upstream=["a"]),
                 pdg.Task("c", script, upstream=["b"])]
        with self.assertRaises(ValueError) as caught:
            _ = pdg.run_graph(tasks, cache_dir=self.cache)
        self.assertIn("cycle", str(caught.exception))
        self.assertIn("a -> c -> b -> a", str(caught.exception))
        self.assertFalse(self.cache.exists())  # nothing ran
        bad_graphs: list[list[pdg.Task]] = [
            [pdg.Task("a", script, upstream=["nope"])],
            [pdg.Task("a", script), pdg.Task("a", script)],
            [pdg.Task("../escape", script)],
            [pdg.Task("manifest.json", script)],
            [pdg.Task("a", Path(self.tmp.name, "absent.py"))],
            [pdg.Task("a", script, timeout=0.0)],
            [pdg.Task("a", script, retries=11)],
            [pdg.Task("a", script, items=[{"x": float("nan")}])],
            [pdg.Task("a", script), pdg.Task("b", script, items=[{}], upstream=["a"], for_each="a")],
            [pdg.Task("a", script), pdg.Task("b", script, for_each="a")],
        ]
        for tasks in bad_graphs:
            with self.assertRaises(ValueError, msg=str(tasks)):
                _ = pdg.run_graph(tasks, cache_dir=self.cache)
        with self.assertRaises(TypeError):
            _ = pdg.run_graph([pdg.Task("a", script, items=[1])], cache_dir=self.cache)  # pyright: ignore[reportArgumentType]
        with self.assertRaises(ValueError):
            _ = pdg.run_graph([pdg.Task("a", script)], cache_dir=self.cache, workers=0)


if __name__ == "__main__":
    unittest.main()
