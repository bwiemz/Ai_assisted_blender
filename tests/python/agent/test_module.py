# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""The native `_agent` module is built in and the `agent` package wraps it."""

import unittest


class ModuleTest(unittest.TestCase):
    def test_native_module(self) -> None:
        import _agent

        self.assertEqual(_agent.__version__, "1.0")

    def test_package(self) -> None:
        import agent

        self.assertEqual(agent.core_version, "1.0")
        self.assertIn("agent", agent.docs())
        with self.assertRaises(ValueError):
            agent.docs("no_such_module")

    def test_unknown_attribute(self) -> None:
        import agent

        with self.assertRaises(AttributeError):
            # The attribute is missing on purpose; plain access would not type-check.
            _ = getattr(agent, "no_such_thing")  # noqa: B009
