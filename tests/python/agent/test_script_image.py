# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# unittest sets attributes up in setUp, not __init__:
# pyright: reportUninitializedInstanceVariable=false

"""``agent.script`` (arguments, reset, results of a script run with ``--python``) and ``agent.image``."""

import contextlib
import io
import json
import re
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path
from typing import Any, override
from unittest import mock

import agent
import blf
import bpy
import imbuf
import numpy as np
import numpy.typing as npt

MODULES = Path(agent.__file__).resolve().parents[1]
BLENDER_CLI = Path(agent.__file__).resolve().parents[3] / "tools/agent/mcp_server/blmcp/tools_helpers/blender_cli.py"


def run_args(argv: list[str], **defaults: object) -> dict[str, object]:
    with mock.patch.object(sys, "argv", ["blender", "--background", *argv]):
        return agent.script.args(**defaults)


class ScriptTest(unittest.TestCase):
    folder: Path

    @override
    def setUp(self) -> None:
        _ = bpy.ops.wm.read_factory_settings(use_empty=True)
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def test_args_types(self) -> None:
        defaults: dict[str, object] = {"size": 256, "name": "x", "fast": False, "views": ["front"], "scale": 1.0}
        parsed = run_args(["--", "--size", "512", "--name", "a", "--fast", "--views", "front,back"], **defaults)
        self.assertEqual(parsed, {"size": 512, "name": "a", "fast": True, "views": ["front", "back"], "scale": 1.0})
        self.assertEqual(run_args(["--", "--no-fast", "--scale=2.5", "--texture-size", "8"], fast=True, scale=1.0,
                                  texture_size=4), {"fast": False, "scale": 2.5, "texture_size": 8})
        self.assertEqual(run_args(["--", "--sizes", "1,2,3"], sizes=[0]), {"sizes": [1, 2, 3]})
        self.assertEqual(run_args([], size=256), {"size": 256})
        for argv in (["--", "--colour", "red"], ["--", "--size", "big"], ["--", "--size"], ["--", "stray"]):
            with self.subTest(argv=argv), contextlib.redirect_stderr(io.StringIO()) as err, \
                    self.assertRaises(SystemExit) as caught:
                _ = run_args(argv, size=256, name="x")
            self.assertEqual(caught.exception.code, 2)
            self.assertIn("usage:", err.getvalue())
            self.assertIn("--size", err.getvalue())
            self.assertIn("--name", err.getvalue())

    def test_args_tuples_nan_and_usage_line(self) -> None:
        self.assertEqual(run_args(["--", "--views", "front,back"], views=("front",)), {"views": ("front", "back")})
        self.assertEqual(run_args(["--", "--sizes", "1,2"], sizes=(0,)), {"sizes": (1, 2)})
        for argv in (["--", "--scale", "nan"], ["--", "--size", "x"]):
            with self.subTest(argv=argv), contextlib.redirect_stderr(io.StringIO()), \
                    contextlib.redirect_stdout(io.StringIO()) as out, self.assertRaises(SystemExit) as caught:
                _ = run_args(argv, scale=1.0, size=2)
            self.assertEqual(caught.exception.code, 2)
            errors = [json.loads(line.removeprefix(agent.script.ERROR_PREFIX))
                      for line in out.getvalue().splitlines() if line.startswith(agent.script.ERROR_PREFIX)]
            self.assertEqual(len(errors), 1, out.getvalue())
            self.assertIn(argv[1], errors[0]["message"])
            self.assertIn("usage:", errors[0]["message"])

    def test_main_takes_an_option_named_like_its_own_parameters(self) -> None:
        done = self.run_script("""
            import agent

            @agent.script.main(options={"reset": False, "options": "x"}, n=1)
            def run(args):
                return args
            """, "--reset", "--options", "y", "--n", "2")
        lines = [line for line in done.stdout.splitlines() if line.startswith(agent.script.RESULT_PREFIX)]
        self.assertEqual([json.loads(line.removeprefix(agent.script.RESULT_PREFIX)) for line in lines],
                         [{"reset": True, "options": "y", "n": 2}], done.stdout + done.stderr)

    def test_reset_and_select_only(self) -> None:
        _ = bpy.ops.mesh.primitive_cube_add()
        agent.script.reset(units="IMPERIAL", scale_length=0.5)
        self.assertEqual(len(bpy.data.objects), 0)
        self.assertEqual(bpy.context.scene.unit_settings.system, "IMPERIAL")
        self.assertEqual(bpy.context.scene.unit_settings.scale_length, 0.5)
        names = []
        for name in ("A", "B", "C"):
            obj = bpy.data.objects.new(name, None)
            bpy.context.scene.collection.objects.link(obj)
            obj.select_set(True)
            names.append(name)
        agent.script.select_only(["A", bpy.data.objects["B"]], active="B")
        self.assertEqual(sorted(o.name for o in bpy.context.selected_objects), ["A", "B"])
        active = bpy.context.view_layer.objects.active
        assert active is not None
        self.assertEqual(active.name, "B")
        with self.assertRaises(ValueError) as caught:
            agent.script.select_only(["Cube"])
        self.assertIn("Cube", str(caught.exception))

    def test_prefixes_match_the_mcp_server(self) -> None:
        source = BLENDER_CLI.read_text(encoding="utf-8")
        for name in ("RESULT_PREFIX", "ERROR_PREFIX"):
            found = re.search(rf'^{name} = "([^"]+)"$', source, re.MULTILINE)
            assert found is not None
            self.assertEqual(getattr(agent.script, name), found.group(1))

    def run_script(self, body: str, *argv: str) -> subprocess.CompletedProcess[str]:
        path = self.folder / "s.py"
        _ = path.write_text(f"import sys\nsys.path.insert(0, {str(MODULES)!r})\n" + textwrap.dedent(body),
                            encoding="utf-8")
        return subprocess.run([bpy.app.binary_path, "--background", "--factory-startup", "--python", str(path),
                               "--", *argv], capture_output=True, text=True, timeout=120, check=False)

    def test_main_emits_result(self) -> None:
        done = self.run_script("""
            import agent
            import bpy

            @agent.script.main(n=1)
            def run(args):
                return {"n": args["n"], "objects": len(bpy.data.objects)}
            """, "--n", "3")
        lines = [line for line in done.stdout.splitlines() if line.startswith(agent.script.RESULT_PREFIX)]
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertEqual([json.loads(line.removeprefix(agent.script.RESULT_PREFIX)) for line in lines],
                         [{"n": 3, "objects": 0}])

        failed = self.run_script("""
            import agent

            @agent.script.main()
            def run(args):
                raise RuntimeError("no mesh named Body")
            """)
        self.assertEqual(failed.returncode, 1, failed.stdout + failed.stderr)
        errors = [json.loads(line.removeprefix(agent.script.ERROR_PREFIX))
                  for line in failed.stdout.splitlines() if line.startswith(agent.script.ERROR_PREFIX)]
        self.assertEqual(len(errors), 1)
        self.assertIn("no mesh named Body", errors[0]["message"])
        self.assertIn("RuntimeError", errors[0]["traceback"])

    def test_main_keeps_a_file_blender_opened(self) -> None:
        _ = bpy.ops.mesh.primitive_cube_add()
        scene = self.folder / "scene.blend"
        _ = bpy.ops.wm.save_as_mainfile(filepath=str(scene), copy=True)
        path = self.folder / "count.py"
        _ = path.write_text(f"import sys\nsys.path.insert(0, {str(MODULES)!r})\n" + textwrap.dedent("""
            import agent
            import bpy

            @agent.script.main()
            def run(args):
                return {"objects": len(bpy.data.objects)}
            """), encoding="utf-8")
        done = subprocess.run([bpy.app.binary_path, "--background", "--factory-startup", str(scene), "--python",
                               str(path)], capture_output=True, text=True, timeout=120, check=False)
        lines = [line for line in done.stdout.splitlines() if line.startswith(agent.script.RESULT_PREFIX)]
        self.assertEqual([json.loads(line.removeprefix(agent.script.RESULT_PREFIX)) for line in lines],
                         [{"objects": 1}], done.stdout + done.stderr)
        self.assertIn("kept", done.stderr)

    def test_main_is_inert_when_imported(self) -> None:
        calls: list[object] = []

        @agent.script.main(n=1)
        def run(args: dict[str, object]) -> object:
            calls.append(args)
            return args

        self.assertEqual(calls, [])
        self.assertEqual(run({"n": 2}), {"n": 2})


class ImageTest(unittest.TestCase):
    folder: Path

    @override
    def setUp(self) -> None:
        _ = bpy.ops.wm.read_factory_settings(use_empty=True)
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def test_read_write_origin(self) -> None:
        pixels = np.random.default_rng(1).random((3, 5, 4), dtype=np.float32)  # top row first
        for bit_depth in (8, 16):
            with self.subTest(bit_depth=bit_depth):
                path = agent.image.write(self.folder / f"a{bit_depth}.png", pixels, origin="TOP", bit_depth=bit_depth)
                top = agent.image.read(path, origin="TOP")
                self.assertEqual((top.shape, top.dtype), ((3, 5, 4), np.dtype(np.float32)))
                np.testing.assert_allclose(top, pixels, atol=0.5 / (2 ** bit_depth - 1) + 1e-6)
                np.testing.assert_array_equal(agent.image.read(path, origin="BOTTOM"), top[::-1])
        self.assertEqual(len(bpy.data.images), 0)  # reading a file leaves no image behind

        image = agent.image.to_blender(pixels, "Sheet", origin="TOP")
        flat = np.empty(5 * 3 * 4, dtype=np.float32)
        image.pixels.foreach_get(flat)
        np.testing.assert_allclose(flat[:4], pixels[-1, 0], atol=1e-6)  # Blender's first pixel is bottom-left
        self.assertEqual(tuple(image.size), (5, 3))  # pyright: ignore[reportArgumentType] (a sequence at run time)
        colorspace = image.colorspace_settings
        assert colorspace is not None
        self.assertEqual(colorspace.name, "sRGB")
        np.testing.assert_allclose(agent.image.read(image, origin="TOP"), pixels, atol=1e-6)

    def test_to_blender_reuses_the_name(self) -> None:
        first = agent.image.to_blender(np.zeros((2, 2, 4)), "Sheet", origin="TOP", colorspace="Non-Color")
        second = agent.image.to_blender(np.full((4, 6, 3), 0.5), "Sheet", origin="BOTTOM")
        self.assertIs(first, second)
        self.assertEqual(len(bpy.data.images), 1)
        self.assertEqual(tuple(second.size), (6, 4))  # pyright: ignore[reportArgumentType] (a sequence at run time)
        np.testing.assert_allclose(agent.image.read(second, origin="BOTTOM"), np.full((4, 6, 4), (0.5, 0.5, 0.5, 1.0)))
        with self.assertRaises(ValueError) as caught:
            _ = agent.image.to_blender(np.zeros((2, 2)), "Other", origin="TOP", colorspace="srgb")
        self.assertIn("sRGB", str(caught.exception))
        self.assertNotIn("Other", bpy.data.images)

    def test_to_blender_leaves_render_results_and_drops_old_state(self) -> None:
        scene = bpy.context.scene
        scene.render.engine = "BLENDER_WORKBENCH"
        scene.render.resolution_x = scene.render.resolution_y = 8
        scene.camera = bpy.data.objects.new("Camera", bpy.data.cameras.new("Camera"))
        scene.collection.objects.link(scene.camera)
        _ = bpy.ops.render.render()
        render = bpy.data.images["Render Result"]
        made = agent.image.to_blender(np.zeros((2, 2, 4)), "Render Result", origin="TOP")
        self.assertIsNot(made, render)
        self.assertEqual(render.type, "RENDER_RESULT")
        self.assertEqual(tuple(made.size), (2, 2))  # pyright: ignore[reportArgumentType] (a sequence at run time)

        packed = agent.image.to_blender(np.full((2, 2, 4), 0.25), "Packed", origin="TOP")
        packed.pack()
        packed.alpha_mode = "PREMUL"
        again = agent.image.to_blender(np.full((3, 3, 4), 0.75), "Packed", origin="TOP")
        self.assertIs(again, packed)
        self.assertIsNone(again.packed_file)
        self.assertEqual(again.alpha_mode, bpy.data.images.new("Fresh", 1, 1).alpha_mode)
        np.testing.assert_allclose(agent.image.read(again, origin="TOP"), np.full((3, 3, 4), 0.75))

    def test_origin_required(self) -> None:
        path = agent.image.write(self.folder / "b.png", np.zeros((2, 2, 4)), origin="TOP")
        with self.assertRaises(TypeError):
            _ = agent.image.read(path)  # pyright: ignore[reportCallIssue]
        with self.assertRaises(ValueError) as caught:
            _ = agent.image.read(path, origin="UP")
        self.assertIn("TOP", str(caught.exception))

    def test_text_draws(self) -> None:
        black = np.zeros((32, 64, 4), dtype=np.float32)
        black[..., 3] = 1.0
        for origin in ("TOP", "BOTTOM"):
            with self.subTest(origin=origin):
                drawn = agent.image.text(black, "AB", (4, 6), origin=origin, size_px=16, color=(1, 0.5, 0, 1))
                self.assertEqual(np.count_nonzero(black[..., :3]), 0)  # the input is left alone
                changed = np.any(drawn != black, axis=2)
                rows, columns = np.nonzero(changed)  # xy and the box are in the array's own rows
                self.assertGreater(len(rows), 20)
                self.assertGreaterEqual(rows.min(), 6)
                self.assertLess(rows.max(), 6 + 20)
                self.assertGreaterEqual(columns.min(), 4)
                self.assertLess(columns.max(), 4 + 32)
                brightest = drawn[changed].max(axis=0)
                np.testing.assert_allclose(brightest[:3], (1.0, 0.5, 0.0), atol=0.02)
                # Upright either way: a T's bar is the top of its ink, its stem the bottom.
                tee = agent.image.text(black, "T", (4, 6), origin=origin, size_px=16)
                ink = np.any(tee != black, axis=2)
                ink_rows = [row for row in (ink if origin == "TOP" else ink[::-1]) if row.any()]
                self.assertGreater(np.count_nonzero(ink_rows[0]), 2 * np.count_nonzero(ink_rows[-1]))

    def test_text_leaves_the_ui_font_alone(self) -> None:
        def draw_with_font_0() -> npt.NDArray[np.float32]:
            buffer: Any = imbuf.new((48, 32), buffer_type="FLOAT")
            try:
                with buffer.with_buffer(write=True) as view:
                    np.asarray(view)[...] = 0.0
                binding: Any = blf.bind_imbuf(0, buffer)
                with binding:
                    blf.draw_buffer(0, "Hi")
                with buffer.with_buffer() as view:
                    return np.array(view, dtype=np.float32)
            finally:
                buffer.free()

        blf.size(0, 21)
        blf.color(0, 0.0, 1.0, 0.0, 1.0)
        blf.position(0, 3, 7, 0)
        before = draw_with_font_0()
        _ = agent.image.text(np.zeros((32, 64, 4)), "AB", (4, 6), origin="TOP", size_px=11, color=(1, 0, 0, 1))
        after = draw_with_font_0()
        self.assertGreater(np.count_nonzero(before), 20)
        np.testing.assert_array_equal(after, before)

    def test_bad_arguments_name_themselves(self) -> None:
        black = np.zeros((8, 8, 4), dtype=np.float32)
        cells = [black, black]
        cases: list[tuple[str, object, type[Exception]]] = [
            ("source", lambda: agent.image.read(123, origin="TOP"), TypeError),  # pyright: ignore[reportArgumentType]
            ("path", lambda: agent.image.write(123, black, origin="TOP"), TypeError),  # pyright: ignore[reportArgumentType]
            ("name", lambda: agent.image.to_blender(black, 5, origin="TOP"), TypeError),  # pyright: ignore[reportArgumentType]
            ("text", lambda: agent.image.text(black, 5, (0, 0), origin="TOP"), TypeError),  # pyright: ignore[reportArgumentType]
            ("xy", lambda: agent.image.text(black, "A", (0,), origin="TOP"), TypeError),  # pyright: ignore[reportArgumentType]
            ("xy", lambda: agent.image.text(black, "A", (0.5, 2), origin="TOP"), TypeError),  # pyright: ignore[reportArgumentType]
            ("size_px", lambda: agent.image.text(black, "A", (0, 0), origin="TOP", size_px=12.5), TypeError),  # pyright: ignore[reportArgumentType]
            ("labels", lambda: agent.image.grid(cells, columns=2, origin="TOP", labels="ab"), TypeError),
            ("cells", lambda: agent.image.grid(black, columns=2, origin="TOP"), TypeError),
            ("columns", lambda: agent.image.grid(cells, columns=1.5, origin="TOP"), TypeError),  # pyright: ignore[reportArgumentType]
        ]
        for word, call, kind in cases:
            with self.subTest(word=word), self.assertRaises(kind) as caught:
                _ = call()  # pyright: ignore[reportCallIssue]
            self.assertIn(word, str(caught.exception))
        stack = np.stack(cells)  # an N x H x W x 4 array is N cells
        self.assertEqual(agent.image.grid(stack, columns=2, origin="TOP", pad=0).shape, (8, 16, 4))

    def test_grid_with_labels(self) -> None:
        cells = [np.full((10, 20, 4), value, dtype=np.float32) for value in (0.25, 0.5, 0.75)]
        sheet = agent.image.grid(cells, columns=2, origin="TOP", labels=["a", "b", "c"], pad=4, label_px=12)
        # two columns of 20 px, two rows of a 12 px label strip over 10 px; 4 px padding all round
        self.assertEqual(sheet.shape, (4 + 2 * (12 + 10 + 4), 4 + 2 * (20 + 4), 4))
        np.testing.assert_allclose(sheet[4 + 12, 4], (0.25,) * 4)
        np.testing.assert_allclose(sheet[4 + 12, 4 + 20 + 4], (0.5,) * 4)
        np.testing.assert_allclose(sheet[4 + 12 + 10 + 4 + 12, 4], (0.75,) * 4)
        np.testing.assert_allclose(sheet[0, 0], (0.1, 0.1, 0.1, 1.0))
        np.testing.assert_allclose(sheet[4 + 12 + 10 + 4 + 12 + 5, 4 + 20 + 4 + 5], (0.1, 0.1, 0.1, 1.0))  # empty slot
        label_strip = sheet[4:4 + 12, 4:4 + 20, :3]
        self.assertGreater(np.count_nonzero(np.any(label_strip > 0.2, axis=2)), 5)
        bottom = agent.image.grid([c[::-1] for c in cells], columns=2, origin="BOTTOM", labels=["a", "b", "c"],
                                  pad=4, label_px=12)
        np.testing.assert_allclose(bottom, sheet[::-1], atol=1e-6)
        with self.assertRaises(ValueError):
            _ = agent.image.grid(cells, columns=2, origin="TOP", labels=["a"])


if __name__ == "__main__":
    unittest.main()
