# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""The toolkit's RST API reference (``tools/agent/agent_api_rst.py``) covers every public name."""

import contextlib
import importlib.util
import inspect
import io
import re
import tempfile
import unittest
from pathlib import Path
from types import ModuleType
from typing import ClassVar, cast, override

import _agent
import agent

_SCRIPT = Path(__file__).resolve().parents[3] / "tools" / "agent" / "agent_api_rst.py"


def _documented() -> dict[str, ModuleType]:
    """Every module the reference gives a page: ``agent.SUBMODULES`` and their public submodules
    (``agent.hero.fit``, ``agent.polish.router``), by page name."""
    found: dict[str, ModuleType] = {}
    todo = [cast(ModuleType, getattr(agent, name)) for name in agent.SUBMODULES]
    while todo:
        module = todo.pop(0)
        found[module.__name__] = module
        for member in getattr(module, "__all__", ()):
            value = getattr(module, member, None)
            if isinstance(value, ModuleType) and value.__name__.startswith(f"{module.__name__}."):
                todo.append(value)
    return found


def _load_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("agent_api_rst", _SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class ApiRstTest(unittest.TestCase):
    _tmp: ClassVar[tempfile.TemporaryDirectory[str]]
    out: ClassVar[Path]
    pages: ClassVar[dict[str, str]]

    @classmethod
    @override
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory()
        cls.out = Path(cls._tmp.name)
        written = _load_script().write(cls.out)
        cls.pages = {p.stem: p.read_text(encoding="utf-8") for p in written}

    @classmethod
    @override
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    def test_one_page_per_module(self) -> None:
        expected = {"agent", "_agent"} | set(_documented())
        self.assertEqual(set(self.pages), expected)
        for stem, text in self.pages.items():
            self.assertIn(f"\n.. module:: {stem}\n", text, stem)

    def test_every_public_function_and_class_is_listed(self) -> None:
        for name, module in _documented().items():
            text = self.pages[name]
            for member, value in vars(module).items():
                if member not in getattr(module, "__all__", ()):
                    continue
                if not (inspect.isfunction(value) or inspect.isclass(value)):
                    continue
                if not value.__module__.startswith(module.__name__):
                    continue
                directive = "class" if inspect.isclass(value) else "function"
                with self.subTest(module=name, member=member):
                    self.assertRegex(text, rf"\n\.\. {directive}:: {re.escape(member)}\(")

    def test_subpackages_have_pages_of_their_own(self) -> None:
        """A package's public submodules are searchable: the hero's fit and sliders, the polish
        router, the rig's builders, each on a page of its own."""
        for stem, function in (("agent.hero.fit", "to_concept"), ("agent.hero.sliders", "build"),
                               ("agent.hero.base", "join_neck"), ("agent.polish.router", "route"),
                               ("agent.rig.springbone", None)):
            with self.subTest(page=stem):
                self.assertIn(stem, self.pages)
                self.assertIn(f"\n.. module:: {stem}\n", self.pages[stem])
                if function is not None:
                    self.assertRegex(self.pages[stem], rf"\n\.\. function:: {function}\(")

    def test_native_functions_are_listed(self) -> None:
        text = self.pages["_agent"]
        for name, value in vars(_agent).items():
            if callable(value) and not name.startswith("_"):
                with self.subTest(function=name):
                    self.assertIn(f".. function:: {name}(", text)

    def test_long_defaults_are_named_not_spelled_out(self) -> None:
        # ``check_deformation``'s default poses are ROM_HUMANOID, thousands of characters long.
        self.assertIn("poses=ROM_HUMANOID", self.pages["agent.skin"])
        for stem, text in self.pages.items():
            for line in text.splitlines():
                if line.startswith((".. function::", ".. class::")):
                    with self.subTest(page=stem, line=line[:60]):
                        # A long parameter list (``xpbd_solve`` has 30) stays under this; a default
                        # spelled out runs to thousands of characters.
                        self.assertLess(len(line), 600)

    def test_docstrings_are_the_text(self) -> None:
        doc = inspect.getdoc(agent.skin.bind)
        assert doc is not None
        first_line = doc.splitlines()[0]
        self.assertIn(f"   {first_line}\n", self.pages["agent.skin"])

    def test_usage_without_an_output_folder(self) -> None:
        errors = io.StringIO()
        with contextlib.redirect_stderr(errors):
            self.assertEqual(_load_script().main([]), 2)
        self.assertIn("usage:", errors.getvalue())


if __name__ == "__main__":
    unittest.main()
