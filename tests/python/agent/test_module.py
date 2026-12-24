# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""The native `_agent` module is built in and the `agent` package wraps it."""

import inspect
import unittest
from pathlib import Path


class ModuleTest(unittest.TestCase):
    def test_native_module(self) -> None:
        import _agent

        self.assertEqual(_agent.__version__, "1.4")

    def test_package(self) -> None:
        import agent

        self.assertEqual(agent.core_version, "1.4")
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

    def test_gap3_modules_are_listed(self) -> None:
        """The third gap list's modules load through ``agent`` and its docs, as earlier ones do."""
        import agent

        expected = {
            "anim_layers": ("add_layer", "merge", "evaluate"),
            "modstack": ("edit", "instance", "collapse"),
            "hardsurface": ("chamfer", "mid_poly", "weighted_normals"),
            "insert": ("place", "along"),
            "sculpt": ("vdm_stamp", "bake_vdm", "vdm_brush", "index_info", "drop_index"),
        }
        for name, functions in expected.items():
            with self.subTest(module=name):
                self.assertIn(name, agent.SUBMODULES)
                self.assertEqual(getattr(agent, name).__name__, f"agent.{name}")
                listing = agent.docs(name)
                for function in functions:
                    self.assertIn(function, listing)
                shown = agent.docs(f"{name}.{functions[0]}")  # the signature and the docstring
                self.assertIn(f"agent.{name}.{functions[0]}(", shown)
                doc = inspect.getdoc(getattr(getattr(agent, name), functions[0]))
                assert doc is not None
                self.assertIn(doc.splitlines()[0], shown)

    def test_gap4_modules_are_listed(self) -> None:
        """The fourth gap list's modules, and its new uv functions, load through ``agent`` and its docs."""
        import agent

        expected = {
            "job": ("progress", "save", "load"),
            "script": ("args", "emit", "main", "select_only"),
            "image": ("read", "write", "grid", "text", "to_blender"),
            "reference": ("match", "silhouette", "split_sheet"),
            "ingest": ("ingest", "import_mesh", "clean", "normalize", "segment", "separate", "symmetrize",
                       "transfer", "delight"),
            "hair": ("strands", "guides", "check", "chains"),
            "motion": ("block", "pose", "apply_pose", "save_pose", "locomotion", "template", "follow_through"),
            "lipsync": ("key", "phonemes", "track_from_alignment", "track_from_audio", "mouth_interior"),
            "shapes": ("loft", "sweep", "lathe", "tube", "arch", "roof", "stairs", "railing", "rebuild"),
            "uv": ("auto_seams", "unwrap"),
        }
        for name, functions in expected.items():
            with self.subTest(module=name):
                self.assertIn(name, agent.SUBMODULES)
                self.assertEqual(getattr(agent, name).__name__, f"agent.{name}")
                listing = agent.docs(name)
                for function in functions:
                    self.assertIn(function, listing)
                    doc = inspect.getdoc(getattr(getattr(agent, name), function))
                    assert doc is not None, f"{name}.{function} has no docstring"
                    shown = agent.docs(f"{name}.{function}")  # the signature and the docstring
                    self.assertIn(f"agent.{name}.{function}(", shown)
                    self.assertIn(doc.splitlines()[0], shown)

    def test_overview_lists_every_submodule(self) -> None:
        """``agent.docs()`` is how an agent finds the toolkit: every submodule has a line in it,
        and type checkers know each one."""
        import agent

        overview = agent.docs()
        source = Path(agent.__file__).read_text(encoding="utf-8")
        for name in agent.SUBMODULES:
            with self.subTest(module=name):
                self.assertRegex(overview, rf"\n- ``{name}``\s+\S")
                self.assertIn(f"    from . import {name} as {name}\n", source)

    def test_every_public_module_is_a_submodule(self) -> None:
        """A module left out of ``SUBMODULES`` cannot be reached as ``agent.<name>``, has no docs, and is
        passed over by every test that looks at them all."""
        import agent

        folder = Path(agent.__file__).parent
        public = {path.stem for path in folder.iterdir()
                  if not path.name.startswith("_") and (path.suffix == ".py" or (path / "__init__.py").is_file())}
        self.assertEqual(public, set(agent.SUBMODULES))
        for name, function in (("generate", "start"), ("landscape", "build")):
            with self.subTest(module=name):
                self.assertIn(f"agent.{name}.{function}(", agent.docs(f"{name}.{function}"))

    def test_unknown_attribute(self) -> None:
        import agent

        with self.assertRaises(AttributeError):
            # The attribute is missing on purpose; plain access would not type-check.
            _ = getattr(agent, "no_such_thing")  # noqa: B009
