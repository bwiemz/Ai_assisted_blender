# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# pyright: reportPrivateUsage=false
# pyright: reportArgumentType=false
# The add-on's operators are not in the stubs:
# pyright: reportAttributeAccessIssue=false
# unittest sets attributes up in setUp, not __init__:
# pyright: reportUninitializedInstanceVariable=false, reportUnannotatedClassAttribute=false

"""
``agent.generate`` and ``agent_generator``: the graph, the setup against a stand-in download site,
whole generations with a stand-in ComfyUI (``data/fake_comfyui.py``) and a real background
Blender, what is said when things go wrong, and the Picture to 3D panel.
"""

import contextlib
import hashlib
import http.server
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from typing import Any, Self, override
from unittest import mock

import addon_utils
import bpy
import ingest_fixtures
import numpy as np
from agent import generate, image
from agent_generator import comfy, jobs, places, setup, workflow
from agent_labels import gpu
from mathutils import Matrix

HERE = Path(__file__).resolve().parent


def nosy_glb(path: Path) -> None:
    """A small textured figure, as a file."""
    obj = ingest_fixtures.humanoid(resolution=0.06, name="Nosy")
    ingest_fixtures.export_glb([obj], path)
    bpy.data.objects.remove(obj)


def leaning_house(path: Path, lean: float) -> None:
    """A small house as a file, as it comes of a picture taken from above by ``lean`` degrees."""
    bpy.ops.mesh.primitive_cube_add(size=1.0)
    obj = bpy.context.active_object
    assert obj is not None and isinstance(obj.data, bpy.types.Mesh)
    for vert in obj.data.vertices:
        x, y, z = vert.co
        vert.co = (3.0 * x, 2.0 * y, 2.0 * z)
    roof = bpy.data.meshes.new("Roof")
    roof.from_pydata([(-1.7, -1.2, 1.0), (1.7, -1.2, 1.0), (1.7, 1.2, 1.0), (-1.7, 1.2, 1.0), (-1.7, 0.0, 2.2), (1.7, 0.0, 2.2)],
                     [], [(0, 3, 2, 1), (0, 1, 5, 4), (2, 3, 4, 5), (0, 4, 3), (1, 2, 5)])
    top = bpy.data.objects.new("Roof", roof)
    bpy.context.collection.objects.link(top)
    with bpy.context.temp_override(active_object=obj, object=obj, selected_editable_objects=[obj, top]):
        bpy.ops.object.join()
    obj.data.transform(Matrix.Rotation(math.radians(lean), 4, 'X') @ Matrix.Rotation(math.radians(30.0), 4, 'Z'))
    ingest_fixtures.export_glb([obj], path)
    bpy.data.objects.remove(obj)


#: What it runs, ComfyUI with PyTorch for Nvidia cards, is set up on Linux only (agent_generator/setup.py).
_on_linux = unittest.skipUnless(sys.platform == "linux", "the generator runs on Linux only")


class Rooted(unittest.TestCase):
    """Tests with a BlenderAgent folder of their own."""

    root: Path

    @override
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        patch = mock.patch.dict(os.environ, {"BLENDER_AGENT_ROOT": str(self.root), comfy.MEMORY_VARIABLE: "2",
                                             "BLENDER_AGENT_LABELS": str(self.root / "labels"),
                                             "BLENDER_AGENT_CRITIC_PORT": "1", "PYTHONDONTWRITEBYTECODE": "1"})
        patch.start()
        self.addCleanup(patch.stop)

    def picture(self, name: str = "cup.png", *, alpha: bool = True, share: float = 0.6, size: int = 600) -> Path:
        pixels = np.zeros((size, size, 4), np.float32)
        pixels[..., :3], pixels[..., 3] = 0.9, 0.0 if alpha else 1.0
        edge = round(size * (1.0 - share) / 2)
        pixels[edge:size - edge, edge:size - edge] = (0.2, 0.3, 0.8, 1.0)
        return image.write(self.root / name, pixels, origin="TOP")


class WorkflowTest(unittest.TestCase):
    def test_graphs_are_whole(self) -> None:
        for views, cut in ((("front",), False), (("front",), True), (("front", "back"), False),
                           (workflow.VIEWS, True)):
            with self.subTest(views=views, cut=cut):
                graph, stages = workflow.build({view: f"{view}.png" for view in views},
                                               cut_out=dict.fromkeys(views, cut), seed=5)
                self.assertEqual(set(graph), set(stages))
                links = [value for node in graph.values() for value in node["inputs"].values()
                         if isinstance(value, list)]
                self.assertTrue(all(name in graph for name, _output in links))
                self.assertEqual(set(stages.values()), {key for key, _said, _share in workflow.STAGES})
                kinds = [node["class_type"] for node in graph.values()]
                self.assertEqual("RemoveBackground" in kinds, not cut)
                self.assertEqual("MoGeInference" in kinds, len(views) == 1)
                named = {str(value) for node in graph.values() for value in node["inputs"].values()}
                parts = workflow.PARTS["views" if len(views) > 1 else "single"]
                for name, file in workflow._FILES.items():  # each file used is one the setup fetches
                    if file in named:
                        self.assertIn(name, parts)
                        self.assertTrue(setup.model_files(("single", "views"))[name]["path"].endswith("/" + file))

    def test_views_keep_the_order_the_model_takes(self) -> None:
        graph, _stages = workflow.build({"back": "b.png", "front": "f.png"},
                                        cut_out={"back": True, "front": True})
        given = [name for name in graph["given"]["inputs"] if name in workflow.VIEWS]
        self.assertEqual(given, ["front", "back"])

    def test_options_reach_the_nodes(self) -> None:
        graph, _stages = workflow.build({"front": "f.png"}, cut_out={"front": True}, quality="DRAFT", faces=4321)
        self.assertEqual(graph["simple"]["inputs"]["target_face_count"], 4321)
        self.assertEqual(graph["detail_stage"]["inputs"]["target_resolution"], 1024)
        with self.assertRaises(ValueError):
            _ = workflow.build({"top": "f.png"}, cut_out={"top": True})

    def test_progress_only_grows(self) -> None:
        for shares in (None, {"shape": 5.0, "bake": 5.0}):
            seen = [workflow.progress(stage, within, shares) for stage, _said, _share in workflow.STAGES
                    for within in (0.0, 0.5, 1.0)]
            self.assertEqual(seen, sorted(seen))
            self.assertAlmostEqual(seen[-1], 1.0)


class Site(http.server.BaseHTTPRequestHandler):
    """A download site: ``files`` by path; the first answer for a path in ``cut`` stops half way."""

    files: dict[str, bytes]
    cut: set[str]
    ranges: list[str]

    @override
    def log_message(self, format: str, *args: Any) -> None:
        pass

    def do_GET(self) -> None:
        data = self.files.get(self.path)
        if data is None:
            self.send_error(404)
            return
        start = int(self.headers["Range"].removeprefix("bytes=").rstrip("-"))
        self.ranges.append(f"{self.path.rpartition('/')[2]}:{start}")
        self.send_response(206)
        self.send_header("Content-Length", str(len(data) - start))
        self.end_headers()
        if self.path in self.cut:
            self.cut.discard(self.path)
            self.wfile.write(data[start:len(data) // 2])
            self.wfile.flush()
            self.connection.close()
            return
        self.wfile.write(data[start:])


@_on_linux
class SetupTest(Rooted):
    @override
    def setUp(self) -> None:
        super().setUp()
        # The parts as they are listed, small.
        self.entries = setup.model_files(("single", "views"))
        files: dict[str, bytes] = {}
        for i, entry in enumerate(self.entries.values()):
            data = bytes([i]) * (3 << 20)
            entry.update(size=len(data), sha256=hashlib.sha256(data).hexdigest())
            files[f"/{entry['repo']}/resolve/{entry['revision']}/{entry['path']}"] = data
        self.site = type("ThisSite", (Site,), {"files": files, "cut": set(), "ranges": []})
        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), self.site)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)

        def model_files(kinds: Any = ("single",)) -> dict[str, dict[str, Any]]:
            return {name: self.entries[name] for kind in kinds for name in workflow.PARTS[kind]}

        class Trial:
            device = "Test Card"

            def __init__(self, folder: Path, _log: Path) -> None:
                folder.mkdir()

            def __enter__(self) -> Self:
                return self

            def __exit__(self, *_error: object) -> None:
                pass

        no_proxy = {"HF_ENDPOINT": f"http://127.0.0.1:{server.server_address[1]}", "NO_PROXY": "127.0.0.1",
                    "no_proxy": "127.0.0.1"}
        for patch in (mock.patch.object(setup, "model_files", model_files), mock.patch.dict(os.environ, no_proxy),
                      mock.patch.object(setup, "_packages"),
                      mock.patch.object(setup, "_UNPACKED", 1000), mock.patch.object(setup.comfy, "ComfyUI", Trial)):
            _ = patch.start()
            self.addCleanup(patch.stop)
        program = mock.patch.object(setup, "_program")
        self.program = program.start()
        self.addCleanup(program.stop)

    def run_setup(self, *kinds: str) -> dict[str, Any]:
        """The setup, in this process."""
        folder = places.home() / "setup"
        folder.mkdir(parents=True, exist_ok=True)
        jobs.write(folder, {"id": "setup", "state": "QUEUED", "progress": 0.0, "message": "", "created": time.time(),
                            "options": {"kinds": list(kinds), "agreed": {"date": "today", "licences": ["MIT"]}}})
        with contextlib.redirect_stdout(None):
            _ = setup.main(folder)
        return jobs.read(folder)

    def test_nothing_without_agreement(self) -> None:
        with self.assertRaises(PermissionError):
            _ = setup.start()
        self.assertFalse(places.home().exists())
        self.assertIn("not set up", str(setup.check()))
        self.assertEqual({entry["id"] for entry in setup.licences()}, {"MIT", "DINOv3"})

    def test_whole_setup(self) -> None:
        cut = next(path for path in self.site.files if "shape_vae" in path)
        self.site.cut.add(cut)  # the connection breaks half way once: it goes on from there
        with mock.patch.object(threading.Event, "wait", return_value=True):
            state = self.run_setup("single")
        self.assertEqual((state["state"], state.get("error")), ("DONE", None))
        self.assertIn(f"{cut.rpartition('/')[2]}:{(3 << 20) // 2}", self.site.ranges)
        self.assertIsNone(setup.check())
        self.assertIn("several pictures", str(setup.check(("views",))))
        self.assertEqual(setup.needed()["download"], 0)
        self.assertEqual(json.loads((places.home() / "installed.json").read_text())["agreed"][0]["licences"], ["MIT"])
        self.assertEqual(list(places.models().rglob("*.part")), [])

        # More of it later takes only what is missing.
        self.site.ranges.clear()
        self.assertEqual(self.run_setup("single", "views")["state"], "DONE")
        self.assertEqual(self.site.ranges, ["pixal3d_multiview_int8_convrot.safetensors:0"])
        self.assertIsNone(setup.check(("single", "views")))
        self.program.assert_called_once()

        # A model file that changed is no longer trusted, and a newer pin asks for the setup again.
        (places.models() / self.entries["camera"]["path"]).write_bytes(b"other")
        self.assertIn("MoGe", str(setup.check()))
        with mock.patch.object(setup, "COMFYUI_COMMIT", "0" * 40):
            self.assertIn("older version", str(setup.check()))

    def test_damaged_and_missing_files(self) -> None:
        whole = self.entries["cutout"]["sha256"]
        self.entries["cutout"]["sha256"] = "0" * 64
        state = self.run_setup("single")
        self.assertEqual(state["state"], "FAILED")
        self.assertIn("damaged", state["error"])
        self.assertFalse((places.models() / self.entries["cutout"]["path"]).exists())
        self.assertIsNotNone(setup.check())
        self.entries["cutout"]["sha256"] = whole
        shutil.rmtree(places.models())
        for path in [path for path in self.site.files if "vae" in path]:
            del self.site.files[path]
        self.assertIn("could not download TRELLIS.2", self.run_setup("single")["error"])

    def test_no_room(self) -> None:
        with mock.patch.object(shutil, "disk_usage", return_value=shutil._ntuple_diskusage(9, 9, 1000)):  # type: ignore[attr-defined]
            self.assertIn("not enough space", self.run_setup("single")["error"])
        self.assertEqual(self.site.ranges, [])


class Ready(Rooted):
    """Tests with a generator that looks set up, its ComfyUI the stand-in."""

    glb: Path

    @classmethod
    @override
    def setUpClass(cls) -> None:
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.glb = Path(folder.name) / "model.glb"
        nosy_glb(cls.glb)

    @override
    def setUp(self) -> None:
        super().setUp()
        bpy.ops.wm.read_homefile(use_empty=True)
        found = shutil.which("python3")
        assert found is not None
        places.python().parent.mkdir(parents=True)
        places.python().symlink_to(found)
        places.comfyui().mkdir()
        _ = shutil.copyfile(HERE / "data" / "fake_comfyui.py", places.comfyui() / "main.py")
        _ = shutil.copyfile(self.glb, places.comfyui() / "model.glb")
        self.behave()
        checked: dict[str, list[Any]] = {}
        for entry in setup.model_files(("single", "views")).values():
            path = places.models() / entry["path"]
            path.parent.mkdir(parents=True, exist_ok=True)
            _ = path.write_bytes(b"x")
            checked[str(path)] = [entry["sha256"], 1, path.stat().st_mtime_ns]
        _ = (places.home() / "installed.json").write_text(json.dumps({
            "commit": setup.COMFYUI_COMMIT, "lock": setup._lock_digest(), "checked": checked}))

    def behave(self, **how: Any) -> None:
        _ = (places.comfyui() / "behave.json").write_text(json.dumps(how))

    def running(self) -> str:
        """The process ids of the stand-in ComfyUIs that run."""
        return subprocess.run(["pgrep", "-f", str(places.comfyui())], capture_output=True, text=True,
                              check=False).stdout

    def ended(self, job: str, wait: float = 60.0) -> dict[str, Any]:
        deadline = time.monotonic() + wait
        state, seen = generate.status(job), 0.0
        while time.monotonic() < deadline:
            state = generate.status(job)
            self.assertGreaterEqual(state["progress"], seen)
            seen = state["progress"]
            if state["state"] in jobs.ENDED:
                return state
            time.sleep(0.05)
        self.fail(f"still {state}: {(Path(state['folder']) / 'log.txt').read_text()[-2000:]}")


@_on_linux
class GenerateTest(Ready):
    def test_a_picture_becomes_a_model(self) -> None:
        self.assertTrue(generate.ready()["ready"])
        began = time.monotonic()
        job = generate.start(self.picture(), height=2.5, seed=3)
        self.assertLess(time.monotonic() - began, 1.5)  # Blender is free again at once
        with self.assertRaisesRegex(ValueError, "wait until it is DONE"):
            _ = generate.load(job["job"])
        state = self.ended(job["job"])
        self.assertEqual((state["state"], state["error"]), ("DONE", None))
        self.assertEqual((state["name"], state["progress"], state["warnings"]), ("cup", 1.0, []))
        self.assertAlmostEqual(state["size"][2], 2.5, places=2)
        self.assertFalse((Path(state["folder"]) / "work").exists())
        self.assertIsNone(gpu.holder())
        graph = json.loads((places.comfyui() / "graph.json").read_text())
        self.assertNotIn("cutout_model", graph)  # its transparency cuts it out
        self.assertEqual(graph["structure"]["inputs"]["seed"], 3)

        other = bpy.data.objects.new("cup", None)  # the name is taken: the model still is found
        bpy.context.collection.objects.link(other)
        found = generate.load(job["job"], location=(5.0, 6.0, 1.0))
        model = bpy.data.objects[found["object"]]
        bpy.context.view_layer.update()
        self.assertEqual((model.type, len(model.data.polygons)), ('MESH', state["faces"]))
        corners = np.array([model.matrix_world @ v.co for v in model.data.vertices])
        self.assertAlmostEqual(corners[:, 2].min(), 1.0, places=3)
        self.assertAlmostEqual(np.ptp(corners[:, 2]), 2.5, places=2)
        self.assertAlmostEqual(model.location.x, 5.0)
        self.assertTrue(all(tex.packed_file for tex in bpy.data.images if tex.source == 'FILE'))
        self.assertEqual([entry["job"] for entry in generate.jobs()], [job["job"]])

        # The same picture again, finished another way: the model made before is used.
        self.behave(broken=True)
        again = self.ended(generate.start(self.picture(), seed=3, name="Second")["job"])
        self.assertEqual((again["state"], again["name"]), ("DONE", "Second"))
        self.assertLess(again["size"][2], 2.4)
        # Another seed is another model.
        self.assertIn("ImportError", self.ended(generate.start(self.picture(), seed=4)["job"])["error"])

    def test_a_house_pictured_from_above_stands(self) -> None:
        """And one nearly as large as its picture is not said to be cut off."""
        leaning_house(places.comfyui() / "model.glb", 30.0)
        state = self.ended(generate.start(self.picture(share=0.98), height=6.4)["job"])
        self.assertEqual((state["state"], state["failed_step"]), ("DONE", None), state)
        said = "set upright: it leaned 30 degrees to its front, as the picture was taken from above"
        self.assertEqual(state["warnings"], [said])
        self.assertAlmostEqual(state["size"][2], 6.4, places=2)
        # Its walls are upright.
        found = generate.load(state["job"])
        mesh = bpy.data.objects[found["object"]].data
        self.assertGreater(sum(face.area for face in mesh.polygons if abs(face.normal.z) < 0.01),
                           0.3 * sum(face.area for face in mesh.polygons))

    def test_not_all_that_was_asked(self) -> None:
        """A house cannot be rigged as a figure: there is a model, and it is said what it lacks."""
        leaning_house(places.comfyui() / "model.glb", 0.0)
        state = self.ended(generate.start(self.picture(), kind="CHARACTER", finish="GAME_READY", target_faces=500)["job"])
        self.assertEqual((state["state"], state["failed_step"]), ("DONE", "rig"), state)
        self.assertEqual(state["message"], "Done, but not ready for games: it stopped at rig")
        self.assertTrue(any("rig" in warning for warning in state["warnings"]), state["warnings"])

    def test_several_sides(self) -> None:
        held = bpy.data.images.new("Painted", 600, 600, alpha=False)
        held.pixels.foreach_set(np.tile(np.array([0.5, 0.2, 0.1, 1.0], np.float32), 360000))
        side = image.to_blender(image.read(self.picture("side.png", alpha=False), origin="TOP"), "Side", origin="TOP")
        with self.assertRaisesRegex(ValueError, "shows nothing"):
            _ = generate.start({"front": held})
        self.assertEqual(generate.jobs(), [])  # nothing is left of one that did not start
        state = self.ended(generate.start({"left": side, "front": self.picture()}, quality="DRAFT")["job"])
        self.assertEqual(state["state"], "DONE")
        graph = json.loads((places.comfyui() / "graph.json").read_text())
        self.assertEqual(graph["given"]["class_type"], "Pixal3DMultiViewConditioning")
        self.assertEqual(graph["mask_left"]["class_type"], "RemoveBackground")
        self.assertEqual(graph["mask_front"]["class_type"], "InvertMask")

    def test_what_goes_wrong_is_said(self) -> None:
        cases = (({"fail": "torch.OutOfMemoryError"}, "graphics card ran out of memory"),
                 ({"fail": "builtins.ValueError"}, "failed at detail: ValueError: it went wrong"),
                 ({"refuse": True}, r"model \(UNETLoader\): Value not in list"),
                 ({"die": True}, "ran out of memory and was stopped"),
                 ({"device": "cpu"}, "no graphics card"))
        for seed, (how, said) in enumerate(cases):
            with self.subTest(how=how):
                self.behave(**how)
                state = self.ended(generate.start(self.picture(), seed=seed)["job"])
                self.assertEqual(state["state"], "FAILED")
                self.assertRegex(state["error"], said)
                with self.assertRaisesRegex(ValueError, "FAILED"):
                    _ = generate.load(state["job"])

    def test_cancel_and_waiting_for_the_card(self) -> None:
        self.behave(slow=60.0)
        with gpu.lock("unreal"):
            job = generate.start(self.picture())["job"]
            deadline = time.monotonic() + 10.0
            while generate.status(job)["state"] != "WAITING" and time.monotonic() < deadline:
                time.sleep(0.05)
            self.assertIn("unreal", generate.status(job)["message"])
        while generate.status(job)["progress"] < 0.02 and time.monotonic() < deadline + 20.0:
            time.sleep(0.05)
        began = time.monotonic()
        state = generate.cancel(job)
        self.assertEqual(state["state"], "CANCELLED")
        self.assertLess(time.monotonic() - began, 5.0)
        self.assertEqual(generate.cancel(job)["state"], "CANCELLED")
        self.assertIsNone(gpu.holder())
        self.assertEqual(self.running(), "")

    def test_a_process_that_died(self) -> None:
        self.behave(slow=60.0)
        job = generate.start(self.picture())["job"]
        folder = jobs.find(job)
        deadline = time.monotonic() + 15.0
        while not jobs.read(folder).get("pid") and time.monotonic() < deadline:
            time.sleep(0.05)
        os.kill(jobs.read(folder)["pid"], 9)
        self.assertIn("stopped without saying why", self.ended(job)["error"])
        deadline = time.monotonic() + 5.0  # its ComfyUI goes with it
        while self.running() and time.monotonic() < deadline:
            time.sleep(0.05)
        self.assertEqual(self.running(), "")

    def test_bad_requests(self) -> None:
        picture = self.picture()
        for error, given in ((ValueError, {"quality": "BEST"}), (ValueError, {"finish": "raw"}),
                             (ValueError, {"kind": "TREE"}), (ValueError, {"height": 0}),
                             (ValueError, {"faces": 3}), (ValueError, {"seed": -1}), (ValueError, {"name": ""})):
            with self.subTest(given=given), self.assertRaises(error):
                _ = generate.start(picture, **given)
        for error, pictures in ((ValueError, "no-such.png"), (ValueError, {}), (ValueError, {"top": picture}),
                                (TypeError, 3), (TypeError, {"front": None})):
            with self.subTest(pictures=pictures), self.assertRaises(error):
                _ = generate.start(pictures)  # type: ignore[arg-type]
        self.assertEqual(generate.jobs(), [])
        for job in ("../generator", "20260101-000000-abcdef", ""):
            with self.subTest(job=job), self.assertRaisesRegex(ValueError, "no generation"):
                _ = generate.status(job)

    def test_not_set_up(self) -> None:
        (places.home() / "installed.json").unlink()
        self.assertFalse(generate.ready()["ready"])
        with self.assertRaisesRegex(RuntimeError, "Picture to 3D panel"):
            _ = generate.start(self.picture())


class ElsewhereTest(Rooted):
    def test_other_systems_are_told(self) -> None:
        for system, machine in (("win32", "AMD64"), ("darwin", "arm64"), ("linux", "aarch64")):
            with self.subTest(system=system), mock.patch("sys.platform", system), \
                    mock.patch("platform.machine", return_value=machine):
                self.assertEqual(generate.ready()["reason"], "the picture-to-3D generator runs on 64-bit Linux only")
                with self.assertRaisesRegex(RuntimeError, "64-bit Linux only"):
                    _ = generate.start(self.picture())
                with self.assertRaisesRegex(RuntimeError, "64-bit Linux only"):
                    _ = setup.start(accept_licences=True)
        self.assertFalse(places.home().exists())


@_on_linux
class MemoryTest(unittest.TestCase):
    def test_cap(self) -> None:
        with mock.patch.dict(os.environ):
            _ = os.environ.pop(comfy.MEMORY_VARIABLE, None)
            self.assertEqual(comfy.memory_cap(f"MemTotal: 1 kB\nMemAvailable: {40 << 20} kB\n"), 34 << 30)
            with self.assertRaisesRegex(comfy.Failed, "not enough free memory"):
                _ = comfy.memory_cap(f"MemAvailable: {12 << 20} kB")
            os.environ[comfy.MEMORY_VARIABLE] = "3"
            self.assertEqual(comfy.memory_cap("MemAvailable: 1 kB"), 3 << 30)


@_on_linux
class PanelTest(Ready):
    @override
    def setUp(self) -> None:
        super().setUp()
        _ = addon_utils.enable("agent_bridge")
        self.addCleanup(addon_utils.disable, "agent_bridge")
        from agent_bridge import generate_panel

        self.panel = generate_panel
        for name, value in (("job", None), ("setup", None), ("read", float("-inf"))):
            setattr(generate_panel._State, name, value)

    def test_generate_and_add(self) -> None:
        given = bpy.context.scene.agent_generate
        self.assertFalse(bpy.ops.agent_bridge.generate.poll())
        given.front = bpy.data.images.load(str(self.picture()))
        given.height = 1.5
        bpy.context.scene.cursor.location = (2.0, 0.0, 0.0)
        self.assertEqual(bpy.ops.agent_bridge.generate(), {'FINISHED'})
        self.assertFalse(bpy.ops.agent_bridge.generate.poll())  # one at a time
        started = self.panel._State.job
        assert started is not None
        job = started["job"]
        deadline = time.monotonic() + 60.0
        while self.panel._tick() is not None and time.monotonic() < deadline:
            time.sleep(0.1)
        followed = self.panel._State.job
        assert followed is not None
        self.assertEqual(followed["added"], "here")
        model = bpy.context.view_layer.objects.active
        self.assertEqual((model.name, model["agent_generated"], tuple(model.location)), ("cup", job, (2.0, 0.0, 0.0)))
        self.assertAlmostEqual(model.dimensions.z, 1.5, places=2)
        self.assertEqual(bpy.ops.agent_bridge.generate_add(job=job), {'FINISHED'})
        self.assertEqual(sum("agent_generated" in obj for obj in bpy.data.objects), 2)

    def test_setup_needs_agreement(self) -> None:
        with mock.patch.object(setup, "start") as start:
            with self.assertRaisesRegex(RuntimeError, "agree to the licences"):
                _ = bpy.ops.agent_bridge.generate_setup()
            start.assert_not_called()
            start.return_value = {"state": "DONE"}
            self.assertEqual(bpy.ops.agent_bridge.generate_setup(agree=True, views=True), {'FINISHED'})
            start.assert_called_once_with(("single", "views"), accept_licences=True)

    def test_licences_open_only_listed_pages(self) -> None:
        with mock.patch("webbrowser.open") as opened:
            self.assertEqual(bpy.ops.agent_bridge.generate_licence(url="https://example.com"), {'CANCELLED'})
            opened.assert_not_called()
            _ = bpy.ops.agent_bridge.generate_licence(url=setup.licences()[0]["url"])
            opened.assert_called_once()
