# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
The lookdev gym's comparison, its hold on the GPU, its lighting presets and the console variables
on the editor's command line, with no Unreal or Blender::

    python3 tools/agent/unreal/test_gym.py
"""

import json
import os
import sys
import tempfile
import threading
import time
import unittest
from collections.abc import Callable
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np
import numpy.typing as npt

sys.path.insert(0, str(Path(__file__).resolve().parent))

import gym
import ue
from agent_labels import gpu  # gym puts scripts/modules on the path

Mask = npt.NDArray[np.bool_]
Lightness = npt.NDArray[np.float64]


def figure(shift: int = 0) -> Mask:
    """A 64 x 64 mask: a 32-pixel-wide block, moved right by ``shift`` pixels."""
    mask = np.zeros((64, 64), dtype=np.bool_)
    mask[8:56, 16 + shift:48 + shift] = True
    return mask


def shaded(mask: Mask) -> Lightness:
    """Lightness from dark to light across the picture, inside ``mask``."""
    return np.where(mask, np.linspace(0.1, 0.9, 64)[None, :], 0.0)


def manifest(folder: Path) -> Path:
    """A UE5 export's manifest with one mesh, 2 m tall, for ``gym.run``."""
    path = folder / "manifest.json"
    _ = path.write_text(json.dumps({
        "format": "agent.export/1", "target": "UE5", "name": "Hero", "kind": "skeletal", "script": "import_Hero.py",
        "units": {"per_meter": 100.0}, "axes": {"front": [0.0, 1.0, 0.0], "up": [0.0, 0.0, 1.0]}, "fps": 24.0,
        "animations": [{"action": "Hero_Slash", "file": "A_Hero_Slash.fbx", "frames": 26, "start": 0, "end": 25}],
        "files": [{"path": "SK_Hero.fbx", "role": "mesh",
                   "meshes": [{"object": "Hero", "bounds": [[-50.0, -10.0, 0.0], [50.0, 10.0, 200.0]]}]},
                  {"path": "SK_Hero_LOD1.fbx", "role": "lod",
                   "meshes": [{"object": "Hero_LOD1", "bounds": [[-500.0, -10.0, 0.0], [50.0, 10.0, 200.0]]}]}],
    }), encoding="utf-8")
    return path


class Stop(Exception):
    """Ends a stubbed run once the editor would have started."""


class GymTest(unittest.TestCase):
    def test_gym_compare(self) -> None:
        mask = figure()
        same = gym.compare([mask], [mask], [shaded(mask)], [shaded(mask)], views=["front"])
        self.assertEqual(len(same), 1)
        self.assertEqual(same[0]["view"], "front")
        self.assertEqual(same[0]["iou"], 1.0)
        self.assertEqual(same[0]["share_delta"], 0.0)
        self.assertAlmostEqual(sum(same[0]["shares_ue"]), 1.0)
        self.assertEqual(same[0]["shares_ue"], same[0]["shares_blender"])
        self.assertTrue(same[0]["passed"])

        moved = figure(shift=round(0.1 * 64))  # 10 % of the frame
        shifted = gym.compare([mask], [moved], [shaded(mask)], [shaded(moved)])
        self.assertEqual(shifted[0]["view"], "0")
        self.assertLess(shifted[0]["iou"], gym.PASS_IOU)
        self.assertFalse(shifted[0]["passed"])

        darker = gym.compare([mask], [mask], [shaded(mask)], [shaded(mask) * 0.5])
        self.assertEqual(darker[0]["iou"], 1.0)
        self.assertGreater(darker[0]["share_delta"], gym.PASS_SHARE_DELTA)
        self.assertFalse(darker[0]["passed"])

        # Four light pixels and one mid: no dark share, not one a rounding error below zero.
        five = np.zeros((1, 5), dtype=np.bool_) | True
        values = np.array([[0.9, 0.9, 0.9, 0.9, 0.5]])
        split = gym.compare([five], [five], [values], [values])
        self.assertEqual(split[0]["shares_ue"], [0.8, 0.2, 0.0])
        self.assertFalse(np.signbit(split[0]["shares_ue"][2]))

        empty = np.zeros((64, 64), dtype=np.bool_)
        nothing = gym.compare([empty], [mask], [shaded(empty)], [shaded(mask)])
        self.assertEqual(nothing[0]["iou"], 0.0)
        self.assertFalse(nothing[0]["passed"])

        with self.assertRaisesRegex(ValueError, "ue_masks"):
            _ = gym.compare([mask], [mask, mask], [shaded(mask)], [shaded(mask)])
        with self.assertRaisesRegex(ValueError, "shape"):
            _ = gym.compare([mask], [mask[:32]], [shaded(mask)], [shaded(mask)])
        with self.assertRaisesRegex(ValueError, "views"):
            _ = gym.compare([mask], [mask], [shaded(mask)], [shaded(mask)], views=["front", "back"])

    def test_lightness(self) -> None:
        rgb = np.array([[[0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [0.5, 0.5, 0.5]]])
        got = gym.lightness(rgb)
        self.assertAlmostEqual(float(got[0, 0]), 0.0)
        self.assertAlmostEqual(float(got[0, 1]), 1.0, places=6)
        self.assertAlmostEqual(float(got[0, 2]), 0.5339, places=3)  # sRGB 0.5 is L* 53.39

    def test_lighting_presets(self) -> None:
        preset = gym.lighting_preset("toon_default")
        self.assertEqual(preset["sun"], [1.0, 0.3, 0.4])  # gap list 5's sun
        self.assertEqual(preset["post"]["auto_exposure_method"], "AEM_MANUAL")
        # Unreal's tone curve off, so the toon master's colours show as authored (Blender's TOON has none).
        self.assertEqual({key: preset["post"][key] for key in ("tone_curve_amount", "expand_gamut", "blue_correction")},
                         {"tone_curve_amount": 0.0, "expand_gamut": 0.0, "blue_correction": 0.0})
        self.assertIn("toon_default", gym.lighting_presets())
        with self.assertRaisesRegex(ValueError, "toon_defualt"):
            _ = gym.lighting_preset("toon_defualt")
        with self.assertRaisesRegex(TypeError, "lighting"):
            _ = gym.lighting_preset(3)  # pyright: ignore[reportArgumentType]  (callers send any JSON)

    def test_framing(self) -> None:
        folder = Path(tempfile.mkdtemp())
        data = json.loads(manifest(folder).read_text(encoding="utf-8"))
        centre, radius = gym.framing(data)
        self.assertEqual(centre, [0.0, 0.0, 100.0])  # the mesh's bounds, not its LOD's
        self.assertAlmostEqual(radius, 0.5 * float(np.linalg.norm([100.0, 20.0, 200.0])))
        data["axes"] = {"front": [0.0, 0.0, -1.0], "up": [0.0, 1.0, 0.0]}
        with self.assertRaisesRegex(ValueError, "axes"):
            _ = gym.framing(data)

    def test_gym_takes_gpu_lock(self) -> None:
        folder = Path(tempfile.mkdtemp())
        path = manifest(folder)
        calls: list[dict[str, Any]] = []
        held: list[dict[str, Any] | None] = []
        release = threading.Event()

        def fake_run(project: Path, script: Path, **kwargs: Any) -> ue.UERun:
            calls.append({"project": project, "script": script, **kwargs})
            held.append(gpu.holder())
            if len(calls) == 1:
                _ = release.wait(10.0)
            raise Stop

        stopped: list[str] = []

        def go() -> None:
            try:
                _ = gym.run(str(path), views=["front"], project=folder / "Project")
            except Stop:
                stopped.append("stopped")

        def fake_project(path: Path, *, plugins: tuple[str, ...] = ()) -> Path:
            self.assertEqual(plugins, ("BlenderAgentRuntime",))
            return Path(path) / "Project.uproject"

        def no_build(_project: Path) -> None:
            return None

        def fake_views(_manifest: object, _views: object) -> list[gym.View]:
            return [("front", (0.0, -1.0, 0.0), (0.0, 0.0, 1.0))]

        with mock.patch.dict(os.environ, {"BLENDER_AGENT_LABELS": str(folder / "labels")}), \
                mock.patch.object(ue, "run_script", fake_run), mock.patch.object(ue, "make_project", fake_project), \
                mock.patch.object(gym, "_build", no_build), mock.patch.object(gym, "_blender_views", fake_views):
            first = threading.Thread(target=go)
            first.start()
            deadline = time.monotonic() + 10.0
            while not calls and time.monotonic() < deadline:
                time.sleep(0.01)
            second = threading.Thread(target=go)
            second.start()
            time.sleep(0.5)
            self.assertEqual(len(calls), 1, "the second run did not wait for the GPU")
            release.set()
            first.join(10.0)
            second.join(10.0)
            self.assertIsNone(gpu.holder())  # given back, though both runs raised
        self.assertEqual(len(calls), 2)
        self.assertEqual(stopped, ["stopped", "stopped"])
        for holder in held:
            assert holder is not None
            self.assertEqual(holder["owner"], "unreal")
        call = calls[0]
        self.assertEqual(call["script"].name, "gym_ue.py")
        self.assertTrue(call["render"])
        self.assertEqual(call["cvars"], {"r.Streaming.PoolSize": "2048"})
        args = call["args"]
        self.assertEqual(json.loads(args["views"]), [{"view": "front", "direction": [0.0, 1.0, 0.0],
                                                      "up": [0.0, 0.0, 1.0]}])  # Blender's -Y is Unreal's +Y
        self.assertEqual(json.loads(args["centre"]), [0.0, 0.0, 100.0])
        self.assertEqual(json.loads(args["lighting"])["sun"], [1.0, 0.3, 0.4])
        self.assertEqual(args["script"], str(folder / "import_Hero.py"))

    def test_strip_times(self) -> None:
        times = gym.strip_times(26, 24.0, 8)
        self.assertEqual(len(times), 8)
        self.assertEqual(times[0], 0.0)
        self.assertAlmostEqual(times[-1], 25.0 / 24.0)
        self.assertTrue(np.allclose(np.diff(times), 25.0 / 24.0 / 7))
        self.assertEqual(gym.strip_times(26, 24.0, 1), [0.0])
        self.assertEqual(gym.strip_times(1, 24.0, 3), [0.0, 0.0, 0.0])  # a one-frame action has one time
        for bad in ((0, 24.0, 8), (26, 0.0, 8), (26, 24.0, 0), (26, float("nan"), 8)):
            with self.assertRaises(ValueError):
                _ = gym.strip_times(*bad)
        with self.assertRaises(TypeError):
            _ = gym.strip_times(26, 24.0, 8.0)  # pyright: ignore[reportArgumentType]  (callers send any JSON)

    def test_strip_shoots_one_view_at_each_time(self) -> None:
        folder = Path(tempfile.mkdtemp())
        path = manifest(folder)
        calls: list[dict[str, Any]] = []
        held: list[dict[str, Any] | None] = []

        def fake_run(project: Path, script: Path, **kwargs: Any) -> ue.UERun:
            calls.append({"project": project, "script": script, **kwargs})
            held.append(gpu.holder())
            raise Stop

        def fake_project(path: Path, *, plugins: tuple[str, ...] = ()) -> Path:
            self.assertEqual(plugins, ("BlenderAgentRuntime",))
            return Path(path) / "Project.uproject"

        def no_build(_project: Path) -> None:
            return None

        asked: list[object] = []

        def fake_views(_manifest: object, views: object) -> list[gym.View]:
            asked.append(views)  # a preset is its views: TURNTABLE_8 is 8
            names = [f"az{a}el10" for a in range(0, 360, 45)] if views == ["TURNTABLE_8"] else ["three_quarter"]
            return [(name, (0.66, -0.66, 0.34), (0.0, 0.0, 1.0)) for name in names]

        with mock.patch.dict(os.environ, {"BLENDER_AGENT_LABELS": str(folder / "labels")}), \
                mock.patch.object(ue, "run_script", fake_run), mock.patch.object(ue, "make_project", fake_project), \
                mock.patch.object(gym, "_build", no_build), mock.patch.object(gym, "_blender_views", fake_views):
            with self.assertRaises(Stop):
                _ = gym.strip(str(path), "Hero_Slash", project=folder / "Project")
            self.assertIsNone(gpu.holder())
            with self.assertRaisesRegex(ValueError, "Hero_Slash"):  # the actions it has, named
                _ = gym.strip(str(path), "Hero_Slsh", project=folder / "Project")
            with self.assertRaisesRegex(ValueError, "view"):
                _ = gym.strip(str(path), "Hero_Slash", view="TURNTABLE_8", project=folder / "Project")
            with self.assertRaisesRegex(TypeError, "view"):
                _ = gym.strip(str(path), "Hero_Slash", view=["front"], project=folder / "Project")  # pyright: ignore[reportArgumentType]
            with self.assertRaisesRegex(TypeError, "animation"):
                _ = gym.strip(str(path), 3, project=folder / "Project")  # pyright: ignore[reportArgumentType]
            with self.assertRaisesRegex(ValueError, "frames"):
                _ = gym.strip(str(path), "Hero_Slash", frames=0, project=folder / "Project")
        self.assertEqual(len(calls), 1)
        self.assertEqual(asked[0], ["three_quarter"])
        holder = held[0]
        assert holder is not None
        self.assertEqual(holder["owner"], "unreal")
        args = calls[0]["args"]
        self.assertEqual(calls[0]["script"].name, "gym_ue.py")
        self.assertEqual(args["animation"], "Hero_Slash")
        self.assertTrue(np.allclose(json.loads(args["times"]), gym.strip_times(26, 24.0, 8)))
        self.assertEqual([view["view"] for view in json.loads(args["views"])], ["three_quarter"])

    def test_cvars_in_command(self) -> None:
        editor, project, script = Path("/e/UnrealEditor"), Path("/p/P.uproject"), Path("/s/gym_ue.py")
        line = ue.command(editor, project, script, render=True, cvars={"r.Streaming.PoolSize": "2048"})
        self.assertIn("-dpcvars=r.Streaming.PoolSize=2048", line)
        self.assertIn("-RenderOffscreen", line)
        self.assertFalse(any(arg.startswith("-dpcvars") for arg in ue.command(editor, project, script)))
        two = ue.command(editor, project, script, cvars={"r.Streaming.PoolSize": "2048", "r.Bloom": "0"})
        self.assertIn("-dpcvars=r.Streaming.PoolSize=2048,r.Bloom=0", two)
        for bad in ({"r.A,r.B": "1"}, {"r.A": "1 2"}, {"": "1"}, {"r.A": ""}, {"r.A=1": "2"}):
            with self.assertRaisesRegex(ValueError, "cvars"):
                _ = ue.command(editor, project, script, cvars=bad)

        lines: list[list[str]] = []

        def fake_run(line: list[str], log: Path, _timeout: float, _env: dict[str, str]) -> ue.UERun:
            lines.append(list(line))
            return ue.UERun(0, log, [], [], 0.0)

        def bare(line: list[str]) -> list[str]:
            return list(line)

        def no_zen() -> None:
            return None

        with mock.patch.object(ue, "find_editor", lambda: editor), mock.patch.object(ue, "_need_zen", no_zen), \
                mock.patch.object(ue, "_run", fake_run), mock.patch.object(ue, "sandboxed", bare):
            _ = ue.run_script(Path(tempfile.mkdtemp()) / "P.uproject", script, cvars={"r.Streaming.PoolSize": "2048"})
        self.assertIn("-dpcvars=r.Streaming.PoolSize=2048", lines[0])


def gym_ue_with(declared: dict[str, list[str]] | None) -> Any:
    """gym_ue's definitions (it runs its shots once loaded: everything before that), against a
    stand-in ``unreal`` whose M_AgentToon declares ``declared`` (by kind), or none at all when None."""
    import types

    def exists(_path: str) -> bool:
        return declared is not None

    def load(_path: str) -> object:
        return object()

    def lister(kind: str) -> Callable[[object], list[str]]:
        def names(_material: object) -> list[str]:
            return list((declared or {}).get(kind, []))
        return names

    fake: Any = types.ModuleType("unreal")
    fake.EditorAssetLibrary = types.SimpleNamespace(does_asset_exist=exists)
    fake.load_asset = load
    fake.MaterialEditingLibrary = types.SimpleNamespace(**{
        f"get_{kind}_parameter_names": lister(kind) for kind in ("scalar", "vector", "texture", "static_switch")})
    path = Path(__file__).resolve().parent / "gym_ue.py"
    source = path.read_text(encoding="utf-8")
    namespace: dict[str, Any] = {"__name__": "gym_ue", "__file__": str(path)}
    with mock.patch.dict(sys.modules, {"unreal": fake}):
        exec(compile(source[:source.index('\n_out = argument("out")')], str(path), "exec"), namespace)  # noqa: S102 (this checkout's gym_ue.py)
    return types.SimpleNamespace(**namespace)


class MasterTest(unittest.TestCase):
    def test_master_lacks(self) -> None:
        """The toon contract's parameters M_AgentToon does not declare: all without a master, the
        polish's from one built before them, none from a current one or for a non-toon export."""
        contract: dict[str, Any] = {"scalars": {"Rim": 0.3, "EdgeWear": 1.0}, "vectors": {"AOTintColor": [1.0, 1.0, 1.0, 1.0]},
                    "textures": {"ILM": {}, "PolishMask": {}}, "flags": {"FaceSDF": False}}
        current = {"scalar": ["Rim", "EdgeWear"], "vector": ["AOTintColor"], "texture": ["ILM", "PolishMask"],
                   "static_switch": ["FaceSDF"]}
        older = {"scalar": ["Rim"], "vector": [], "texture": ["ILM"], "static_switch": ["FaceSDF"]}
        with tempfile.TemporaryDirectory() as folder:
            manifest_path = Path(folder) / "manifest.json"
            _ = (Path(folder) / "Hero.toon.json").write_text(json.dumps(contract), encoding="utf-8")
            manifest = {"toon": "Hero.toon.json"}
            self.assertEqual(gym_ue_with(None).master_lacks(manifest_path, manifest),
                             ["AOTintColor", "EdgeWear", "FaceSDF", "ILM", "PolishMask", "Rim"])
            self.assertEqual(gym_ue_with(older).master_lacks(manifest_path, manifest),
                             ["AOTintColor", "EdgeWear", "PolishMask"])
            self.assertEqual(gym_ue_with(current).master_lacks(manifest_path, manifest), [])
            self.assertEqual(gym_ue_with(older).master_lacks(manifest_path, {"toon": None}), [])


if __name__ == "__main__":
    _ = unittest.main()
