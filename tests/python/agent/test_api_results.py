# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""Toolkit results name their keys: declarations, ``Result`` errors and hints, ``_stats.summary``."""

import contextlib
import copy
import inspect
import io
import json
import os
import pickle
import tempfile
import unittest
from pathlib import Path
from types import ModuleType
from typing import Any, override
from unittest import mock

import agent
import bpy
from agent import _result, _stats


def _returns_dict(function: object) -> bool:
    annotation = inspect.signature(inspect.unwrap(function)).return_annotation  # pyright: ignore[reportArgumentType]
    text = annotation if isinstance(annotation, str) else getattr(annotation, "__name__", repr(annotation))
    return str(text).startswith("dict")


def public_callables() -> dict[str, object]:
    """Every public function and method of every toolkit submodule, by its documented path."""
    found: dict[str, object] = {}
    seen: set[int] = set()

    def walk(path: str, module: ModuleType) -> None:
        if id(module) in seen:
            return
        seen.add(id(module))
        for name, member in agent._public_members(module):  # pyright: ignore[reportPrivateUsage]
            if inspect.isfunction(member):
                _ = found.setdefault(f"{path}.{name}", member)
            elif inspect.isclass(member):
                for method_name, method in agent._methods(member):  # pyright: ignore[reportPrivateUsage]
                    if inspect.isfunction(method):
                        _ = found.setdefault(f"{path}.{name}.{method_name}", method)
        for name, submodule in agent._submodules(module):  # pyright: ignore[reportPrivateUsage]
            walk(f"{path}.{name}", submodule)

    for name in agent.SUBMODULES:
        walk(name, getattr(agent, name))
    return found


def uv_plane() -> bpy.types.Object:
    _ = bpy.ops.mesh.primitive_plane_add(size=2.0)
    obj = bpy.context.active_object
    assert obj is not None
    return obj


class ResultsTest(unittest.TestCase):
    @override
    def setUp(self) -> None:
        _ = bpy.ops.wm.read_factory_settings(use_empty=True)

    def test_every_dict_function_declares_returns(self) -> None:
        callables = public_callables()
        dict_returning = sorted(path for path, value in callables.items() if _returns_dict(value))
        self.assertGreaterEqual(len(dict_returning), 78)
        undeclared = [path for path in dict_returning if not hasattr(callables[path], "__agent_returns__")]
        self.assertEqual(undeclared, [])

    def test_missing_key_message(self) -> None:
        density = agent.uv.texel_density(uv_plane(), 1024)
        self.assertIsInstance(density["median"], float)
        with self.assertRaises(KeyError) as caught:
            _ = density["medain"]
        message = str(caught.exception)
        self.assertIn("uv.texel_density", message)
        self.assertIn("median", message)
        self.assertIn("Did you mean 'median'", message)

    def test_get_unknown_key_hints(self) -> None:
        density = agent.uv.texel_density(uv_plane(), 1024)
        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertIsNone(density.get("median_x"))
            self.assertIsNone(density.get("median_x"))
            self.assertEqual(density.get("median_x", 3), 3)
            self.assertIsNotNone(density.get("median"))
        self.assertEqual(out.getvalue().count("'median_x' is not a key of uv.texel_density's result"), 1)

    def test_result_is_plain_dict_for_json(self) -> None:
        distortion = agent.uv.distortion(uv_plane())
        self.assertIsInstance(distortion, dict)
        self.assertIsInstance(distortion["area"], _result.Result)
        plain = json.loads(json.dumps(distortion))
        self.assertEqual(json.dumps(distortion, sort_keys=True), json.dumps(plain, sort_keys=True))
        # Pickles only what this test just made, in this process: no outside data is loaded.
        for copied in (pickle.loads(pickle.dumps(distortion)), copy.deepcopy(distortion)):
            self.assertIs(type(copied), dict)
            self.assertIs(type(copied["area"]), dict)
            self.assertEqual(copied, plain)

    def test_nested_statistics_gain_summary_keys(self) -> None:
        distortion = agent.uv.distortion(uv_plane())
        for part in ("area", "angle"):
            self.assertLessEqual(distortion[part]["median"], distortion[part]["p95"])
            self.assertLessEqual(distortion[part]["p95"], distortion[part]["max"])
        density = agent.uv.texel_density(uv_plane(), 1024)
        self.assertLessEqual(density["p5"], density["median"])
        self.assertLessEqual(density["median"], density["p95"])

    def test_usd_inspect_counts_prims(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "two.usda"
            _ = path.write_text('#usda 1.0\n(\n    defaultPrim = "Root"\n)\n\n'
                                'def Xform "Root"\n{\n    def Mesh "A"\n    {\n    }\n}\n', encoding="utf-8")
            report = agent.usd.inspect(str(path))
        self.assertEqual(report["prim_count"], len(report["prims"]))
        self.assertEqual(report["prim_count"], 2)

    def test_stats_summary(self) -> None:
        stats = _stats.summary(range(1, 101))
        self.assertEqual(stats["count"], 100)
        self.assertEqual(stats["median"], 50.5)
        self.assertAlmostEqual(stats["p95"] or 0.0, 95.05)
        self.assertEqual((stats["min"], stats["max"], stats["mean"]), (1.0, 100.0, 50.5))
        self.assertEqual(set(stats), set(_stats.SUMMARY_KEYS))
        empty = _stats.summary([])
        self.assertEqual(empty["count"], 0)
        self.assertTrue(all(empty[key] is None for key in _stats.SUMMARY_KEYS[1:]))

    def test_stats_summary_weighted(self) -> None:
        # Three times the weight on 0: the mean is 2.5, half the weight is at 0, the top 5 % at 10.
        stats = _stats.summary([0.0, 10.0], weights=[3.0, 1.0])
        self.assertEqual((stats["count"], stats["mean"], stats["median"], stats["p95"]), (2, 2.5, 0.0, 10.0))
        self.assertAlmostEqual(stats["stdev"] or 0.0, 75.0 ** 0.5 / 2.0)
        for weights in ([1.0], [1.0, -1.0], [0.0, 0.0]):
            with self.subTest(weights=weights), self.assertRaises(ValueError):
                _ = _stats.summary([0.0, 10.0], weights=weights)

    def test_docs_list_returns(self) -> None:
        text = agent.docs("skin.check_weights")
        self.assertIn("Returns", text)
        self.assertIn("over_influence_verts", text)
        self.assertIn("area", agent.docs("uv.distortion").split("Returns", 1)[1])

    def test_check_mode_rejects_undeclared_and_missing_keys(self) -> None:
        @_result.returns("a", "b", optional=("c",), nested={"b": ("x",)})
        def made(value: dict[str, Any]) -> dict[str, Any]:
            return value

        with mock.patch.dict(os.environ, {"AGENT_CHECK_RESULTS": "1"}):
            self.assertEqual(made({"a": 1, "b": {"x": 2}}), {"a": 1, "b": {"x": 2}})
            self.assertEqual(made({"a": 1, "b": [{"x": 2}], "c": 3})["c"], 3)
            for bad in ({"a": 1}, {"a": 1, "b": {"x": 2}, "d": 4}, {"a": 1, "b": {"y": 2}}):
                with self.subTest(bad=bad), self.assertRaises(AssertionError) as caught:
                    _ = made(bad)
                self.assertIn("made", str(caught.exception))
        with mock.patch.dict(os.environ, {"AGENT_CHECK_RESULTS": "0"}):
            self.assertEqual(made({"a": 1}), {"a": 1})

    def test_dynamic_results_are_not_checked(self) -> None:
        @_result.returns("total", dynamic=True)
        def channels() -> dict[str, Any]:
            return {"total": 2, "BaseColor": 1, "Normal": 1}

        with mock.patch.dict(os.environ, {"AGENT_CHECK_RESULTS": "1"}), \
                contextlib.redirect_stdout(io.StringIO()) as out:
            result = channels()
            self.assertIsNone(result.get("Roughness"))
        self.assertEqual(out.getvalue(), "")
        with self.assertRaises(KeyError) as caught:
            _ = result["Roughnes"]
        self.assertIn("BaseColor", str(caught.exception))

    def test_outer_function_wraps_an_inner_result_as_its_own(self) -> None:
        @_result.returns("a")
        def inner() -> dict[str, Any]:
            return {"a": {"x": 1}}

        @_result.returns("a", nested={"a": ("x",)})
        def outer() -> dict[str, Any]:
            return inner()

        found = outer()
        for part, where in ((found, "outer's result"), (found["a"], "outer['a']'s result")):
            with self.subTest(where=where), self.assertRaises(KeyError) as caught:
                _ = part["missing"]
            self.assertIn(where, str(caught.exception))
            self.assertNotIn("<locals>.inner", str(caught.exception))

    def test_parts_shared_in_one_result_stay_shared(self) -> None:
        @_result.returns("checks", "failed", nested={"checks": ("ok",), "failed": ("ok",)})
        def verify() -> dict[str, Any]:
            checks = [{"ok": True}, {"ok": False}]
            return {"checks": checks, "failed": [check for check in checks if not check["ok"]]}

        found = verify()
        self.assertIs(found["failed"][0], found["checks"][1])
        self.assertIsInstance(found["failed"][0], _result.Result)
        with self.assertRaises(KeyError) as caught:
            _ = found["checks"][1]["okay"]
        self.assertIn("verify['checks'][1]'s result", str(caught.exception))

    def test_a_part_shared_under_two_declarations_is_each_ones(self) -> None:
        """A dict under two keys declared differently is wrapped once for each: each place names
        itself and knows its own optional keys."""
        @_result.returns("best", "spare", nested={"best": ("name", "score?"), "spare": ("name",)})
        def pick() -> dict[str, Any]:
            entry = {"name": "a"}
            return {"best": entry, "spare": entry}

        found = pick()
        for key, sometimes in (("best", True), ("spare", False)):
            with self.subTest(key=key), self.assertRaises(KeyError) as caught:
                _ = found[key]["score"]
            message = str(caught.exception)
            self.assertIn(f"pick[{key!r}]", message)
            self.assertEqual("only sometimes" in message, sometimes, message)


if __name__ == "__main__":
    unittest.main()
