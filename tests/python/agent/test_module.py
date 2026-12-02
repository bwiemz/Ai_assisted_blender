# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""The native `_agent` module is built in and the `agent` package wraps it."""

import unittest


class ModuleTest(unittest.TestCase):
    def test_native_module(self) -> None:
        import _agent

        self.assertEqual(_agent.__version__, "1.2")

    def test_package(self) -> None:
        import agent

        self.assertEqual(agent.core_version, "1.2")
        self.assertIn("agent", agent.docs())
        with self.assertRaises(ValueError):
            agent.docs("no_such_module")

    def test_docs_reach_nested_names(self) -> None:
        import agent

        listing = agent.docs("rig")
        self.assertIn("add_pose_driver", listing)  # re-exported from rig.rbf
        self.assertIn("ARKIT_52", listing)  # constants are listed with their values
        self.assertIn(":param", agent.docs("rig.add_pose_driver"))
        self.assertIn("make_corrective", agent.docs("rig.rbf"))
        layer_stack = agent.docs("texture.LayerStack")
        self.assertIn("add_image(", layer_stack)
        self.assertNotIn("(self", layer_stack)
        self.assertIn("alpha", agent.docs("texture.LayerStack.add_image"))
        motions = agent.docs("skin.MOTIONS")
        self.assertIn("'flex'", motions)
        self.assertNotIn("Built-in immutable sequence", motions)  # tuple's own docstring
        for topic in ("skin.nope", "skin._Skeleton", "texture.LayerStack.nope", "skin.bind.nope"):
            with self.subTest(topic=topic), self.assertRaises(ValueError):
                agent.docs(topic)

    def test_unknown_attribute(self) -> None:
        import agent

        with self.assertRaises(AttributeError):
            # The attribute is missing on purpose; plain access would not type-check.
            _ = getattr(agent, "no_such_thing")  # noqa: B009
