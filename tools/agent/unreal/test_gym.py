# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
The lookdev gym's comparison, its hold on the GPU, its lighting presets and the console variables
on the editor's command line, with no Unreal or Blender::

    python3 tools/agent/unreal/test_gym.py
"""

import json
import math
import os
import shutil
import sys
import tempfile
import threading
import time
import unittest
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast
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


def unit(vector: list[float]) -> list[float]:
    return [float(v) for v in np.array(vector) / np.linalg.norm(vector)]


def staged(preset: dict[str, Any]) -> dict[str, Any]:
    """What ``gym_ue.py`` reads back after staging ``preset`` right."""
    rim, fill, grading, outline = preset["rim"], preset["fill"], preset["grading"], preset["outline"]
    return {"view_mode": "VMI_LIT", "directional_lights": 1 + (rim is not None),
            "key": {"direction": unit(preset["sun"]), "intensity": preset["intensity"], "color": preset["key"]["color"]},
            "fill": None if fill is None else {"intensity": fill["intensity"], "color": fill["color"]},
            "rim": None if rim is None else {"direction": unit(rim["direction"]), "intensity": rim["intensity"],
                                             "color": rim["color"], "diffuse_scale": 0.0, "specular_scale": 1.0},
            "post": dict(preset["post"]),
            "grading": None if grading is None else {"saturation": [1.0, 1.0, 1.0, grading["saturation"]],
                                                     "contrast": [1.0, 1.0, 1.0, grading["contrast"]]},
            "outline": None if outline is None or not outline["enabled"] else {
                "weight": 1.0, **{part: outline[part] for part in ("width", "color", "depth_threshold",
                                                                    "normal_threshold")}},
            "blendables": [] if outline is None or not outline["enabled"] else [
                {"name": "/Engine/Transient.MaterialInstanceDynamic_0", "weight": 1.0, "outline": True}]}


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
        # No screen-space AO: without Lumen, Unreal's lit composite multiplies the scene colour, the
        # toon master's emissive with it, by the AO, darkening every crease Blender's TOON leaves lit.
        self.assertEqual(preset["post"]["ambient_occlusion_intensity"], 0.0)
        self.assertIn("toon_default", gym.lighting_presets())
        with self.assertRaisesRegex(ValueError, "toon_defualt"):
            _ = gym.lighting_preset("toon_defualt")
        with self.assertRaisesRegex(TypeError, "lighting"):
            _ = gym.lighting_preset(3)  # pyright: ignore[reportArgumentType]  (callers send any JSON)

    def test_presets_load(self) -> None:
        """Every preset loads. A toon rig (``key``, ``fill``, ``rim``, ``exposure_ev100``, ``outline``
        and ``grading``) gives ``sun`` from its key's rotation (toward the light, in Unreal's axes:
        what Blender's TOON is lit from), ``intensity`` from its key, and the manual exposure of its
        EV100 in ``post``; gap list 5's ``toon_default`` keeps its sun and has no rig parts."""
        self.assertEqual(gym.lighting_presets(), ["toon_day", "toon_default", "toon_dusk", "toon_interior"])
        for name in ("toon_day", "toon_dusk", "toon_interior"):
            with self.subTest(name=name):
                rig = gym.lighting_preset(name)
                self.assertEqual(rig["name"], name)
                pitch, yaw = (math.radians(rig["key"]["rotation"][axis]) for axis in ("pitch", "yaw"))
                toward = [-math.cos(pitch) * math.cos(yaw), -math.cos(pitch) * math.sin(yaw), -math.sin(pitch)]
                for got, want in zip(rig["sun"], toward, strict=True):
                    self.assertAlmostEqual(got, want)
                self.assertEqual(rig["key"]["direction"], rig["sun"])
                self.assertGreater(rig["sun"][2], 0.0)  # the key is above
                self.assertEqual(rig["intensity"], rig["key"]["intensity"])
                self.assertEqual(len(rig["key"]["color"]), 3)
                self.assertEqual(sorted(rig["fill"]), ["color", "intensity"])
                self.assertEqual(sorted(rig["rim"]), ["color", "direction", "intensity", "rotation"])
                self.assertEqual(sorted(rig["outline"]), ["color", "depth_threshold", "enabled", "normal_threshold",
                                                          "width"])
                self.assertEqual(sorted(rig["grading"]), ["contrast", "saturation"])
                post = rig["post"]
                self.assertEqual((post["auto_exposure_method"], post["auto_exposure_apply_physical_camera_exposure"],
                                  post["auto_exposure_bias"]), ("AEM_MANUAL", False, -rig["exposure_ev100"]))
                # The toon master's colour is the key's view colour (lux / pi) times the authored
                # colour; manual exposure scales it by 2^-EV100: within a fifth of a stop of 1.
                self.assertAlmostEqual(math.log2(rig["intensity"] / math.pi) - rig["exposure_ev100"], 0.0, delta=0.2)
        # The judged day rig draws no post outline (Blender's TOON has none); dusk draws one.
        self.assertIs(gym.lighting_preset("toon_day")["outline"]["enabled"], False)
        self.assertIs(gym.lighting_preset("toon_dusk")["outline"]["enabled"], True)
        self.assertIs(gym.lighting_preset("toon_interior")["outline"]["enabled"], False)
        default = gym.lighting_preset("toon_default")
        self.assertEqual(default["key"], {"rotation": None, "direction": [1.0, 0.3, 0.4], "intensity": math.pi,
                                          "color": [1.0, 1.0, 1.0]})
        self.assertEqual([default[part] for part in ("fill", "rim", "exposure_ev100", "outline", "grading")],
                         [None] * 5)

    def test_presets_refuse_broken_rigs(self) -> None:
        """A rig file that breaks the rules is refused, naming what is wrong."""
        good: dict[str, Any] = {
            "description": "a rig", "key": {"rotation": {"pitch": -45.0, "yaw": -150.0}, "intensity": 3.0,
                                            "color": [1.0, 1.0, 1.0]},
            "fill": {"intensity": 1.0, "color": [0.5, 0.6, 0.9]},
            "rim": {"rotation": {"pitch": -10.0, "yaw": 30.0}, "intensity": 2.0, "color": [1.0, 1.0, 1.0]},
            "exposure_ev100": 0.0,
            "outline": {"enabled": True, "width": 1.0, "color": [0.0, 0.0, 0.0], "depth_threshold": 0.02,
                        "normal_threshold": 0.5},
            "grading": {"saturation": 1.0, "contrast": 1.0}, "post": {"bloom_intensity": 0.0}}

        def broken(change: Callable[[dict[str, Any]], object]) -> dict[str, Any]:
            data = json.loads(json.dumps(good))
            _ = change(data)
            return data

        cases: list[tuple[Callable[[dict[str, Any]], object], str]] = [
            (lambda d: d["key"]["rotation"].update(pitch=120.0), "pitch"),
            (lambda d: d["key"]["rotation"].pop("yaw"), "yaw"),
            (lambda d: d["key"].update(intensity=0.0), "intensity"),
            (lambda d: d["key"].update(color=[1.0, 1.0]), "color"),
            (lambda d: d["key"].update(colour=[1.0, 1.0, 1.0]), "colour"),
            (lambda d: d.update(fill=[1.0]), "fill"),
            (lambda d: d["fill"].update(intensity=-1.0), "intensity"),
            (lambda d: d["rim"].pop("rotation"), "rotation"),
            (lambda d: d.update(exposure_ev100="bright"), "exposure_ev100"),
            (lambda d: d["post"].update(auto_exposure_bias=1.0), "auto_exposure_bias"),
            (lambda d: d["outline"].update(enabled="yes"), "enabled"),
            (lambda d: d["outline"].update(widht=2.0), "widht"),
            (lambda d: d["outline"].update(width=0.0), "width"),
            (lambda d: d["outline"].update(color=[2.0, 0.0, 0.0]), "color"),
            (lambda d: d["outline"].update(depth_threshold=0.0), "depth_threshold"),
            (lambda d: d["grading"].update(saturation=-1.0), "saturation"),
            (lambda d: d.update(sun=[1.0, 0.0, 1.0]), "sun"),
            (lambda d: d.update(rimm={}), "rimm"),
            # Unreal keeps a light's colour as 8-bit sRGB: above 1 it would be clamped (D109).
            (lambda d: d["key"].update(color=[1.2, 1.0, 1.0]), r"key\.color must be 3 finite numbers from 0 to 1"),
            (lambda d: d["fill"].update(color=[0.5, 1.5, 0.9]), r"fill\.color"),
            (lambda d: d["rim"].update(color=[1.0, 1.0, 2.0]), r"rim\.color"),
            # A JSON number too large for a float is refused naming its field (D115).
            (lambda d: d["key"].update(intensity=10**400), r"key\.intensity"),
            (lambda d: d.update(exposure_ev100=-(10**400)), "exposure_ev100"),
        ]
        with tempfile.TemporaryDirectory() as name, mock.patch.object(gym, "LIGHTING", Path(name)):
            folder = Path(name)
            _ = (folder / "rig.json").write_text(json.dumps(good), encoding="utf-8")
            self.assertEqual(gym.lighting_preset("rig")["exposure_ev100"], 0.0)
            # A key pitched 45 degrees down from a yaw of -150: the light is above, toward +X+Y.
            for got, want in zip(gym.lighting_preset("rig")["sun"], (0.612, 0.354, 0.707), strict=True):
                self.assertAlmostEqual(got, want, places=3)
            for index, (change, words) in enumerate(cases):
                with self.subTest(index=index, words=words):
                    _ = (folder / "rig.json").write_text(json.dumps(broken(change)), encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, words):
                        _ = gym.lighting_preset("rig")

    def test_outline_normal_threshold_is_a_sobel_sum(self) -> None:
        """The normal threshold is compared with the normals' Sobel sum (about 4 x their difference
        across a crease: 5.7 at 90 degrees, at most 8), so it takes values up to 8 and no more."""
        rig: dict[str, Any] = {
            "description": "a rig", "key": {"rotation": {"pitch": -45.0, "yaw": -150.0}, "intensity": 3.0,
                                            "color": [1.0, 1.0, 1.0]},
            "exposure_ev100": 0.0,
            "outline": {"enabled": True, "width": 1.0, "color": [0.0, 0.0, 0.0], "depth_threshold": 0.1,
                        "normal_threshold": 5.7}}
        with tempfile.TemporaryDirectory() as name, mock.patch.object(gym, "LIGHTING", Path(name)):
            path = Path(name) / "rig.json"
            for value in (5.7, 8.0):
                with self.subTest(value=value):
                    rig["outline"]["normal_threshold"] = value
                    _ = path.write_text(json.dumps(rig), encoding="utf-8")
                    self.assertEqual(gym.lighting_preset("rig")["outline"]["normal_threshold"], value)
            rig["outline"]["normal_threshold"] = 8.5
            _ = path.write_text(json.dumps(rig), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "normal_threshold"):
                _ = gym.lighting_preset("rig")

    def test_applied_reads_back_the_rig(self) -> None:
        """``applied`` holds what Unreal read back against the preset: nothing wrong when it staged
        every part as asked; otherwise each part that differs, named."""
        day = gym.lighting_preset("toon_day")
        self.assertEqual(gym.applied(day, staged(day)), [])
        for name in gym.lighting_presets():
            with self.subTest(name=name):
                preset = gym.lighting_preset(name)
                self.assertEqual(gym.applied(preset, staged(preset)), [])

        def turned(got: dict[str, Any]) -> None:
            yaw = math.radians(5.0)
            x, y, z = got["key"]["direction"]
            got["key"]["direction"] = [x * math.cos(yaw) - y * math.sin(yaw), x * math.sin(yaw) + y * math.cos(yaw), z]

        def near(got: dict[str, Any]) -> None:
            got["key"]["color"] = [v - 0.004 for v in got["key"]["color"]]  # 8-bit sRGB storage

        cases: list[tuple[Callable[[dict[str, Any]], object], str]] = [
            (turned, "key direction"),
            (lambda got: got["key"].update(intensity=2.0 * day["intensity"]), "key intensity"),
            (lambda got: got["key"].update(color=[1.0, 1.0, 1.0]), "key color"),
            (lambda got: got.update(rim=None), "rim"),
            (lambda got: got["rim"].update(diffuse_scale=1.0), "rim diffuse_scale"),
            (lambda got: got.update(directional_lights=3), "directional lights"),
            (lambda got: got.update(fill=None), "fill"),
            (lambda got: got["fill"].update(intensity=0.0), "fill intensity"),
            (lambda got: got["post"].update(auto_exposure_bias=0.0), "auto_exposure_bias"),
            (lambda got: got["post"].update(auto_exposure_method=None), "auto_exposure_method"),
            (lambda got: got["grading"].update(saturation=[1.0, 1.0, 1.0, 1.0]), "saturation"),
            (lambda got: got.update(outline={"weight": 1.0}), "outline"),
            (lambda got: got["rim"].update(direction=[0.0, 0.0, 1.0]), "rim direction"),
            (lambda got: got["rim"].update(color=[0.2, 0.2, 0.2]), "rim color"),
            # A blendable in the volume under an outline that is off (D108), or a readback without the list.
            (lambda got: got.update(blendables=[{"name": "/Game/Stray.Stray", "weight": 1.0, "outline": False}]),
             "/Game/Stray.Stray"),
            (lambda got: got.pop("blendables"), "blendables"),
        ]
        dusk = gym.lighting_preset("toon_dusk")
        inked: list[tuple[Callable[[dict[str, Any]], object], str]] = [
            (lambda got: got.update(outline=None), "outline"),
            (lambda got: got["outline"].update(width=4.0), "outline width"),
            (lambda got: got["outline"].update(color=[1.0, 1.0, 1.0]), "outline color"),
            (lambda got: got["outline"].update(depth_threshold=0.5), "outline depth_threshold"),
            (lambda got: got["outline"].update(normal_threshold=0.1), "outline normal_threshold"),
            (lambda got: got["outline"].update(weight=0.5), "outline weight"),
            (lambda got: got["blendables"].append({"name": "/Game/Stray.Stray", "weight": 0.5, "outline": False}),
             "/Game/Stray.Stray"),
        ]
        sun = gym.lighting_preset("toon_default")
        plain: list[tuple[Callable[[dict[str, Any]], object], str]] = [
            (lambda got: got.update(fill={"intensity": 1.0, "color": [1.0, 1.0, 1.0]}), "fill"),
        ]
        for index, (rig, (change, words)) in enumerate([(day, case) for case in cases] + [(dusk, case) for case in inked]
                                                       + [(sun, case) for case in plain]):
            with self.subTest(index=index, words=words):
                got = json.loads(json.dumps(staged(rig)))
                _ = change(got)
                self.assertIn(words, " ".join(gym.applied(rig, got)))
        got = json.loads(json.dumps(staged(day)))
        near(got)
        self.assertEqual(gym.applied(day, got), [])
        # A blendable weighing nothing changes no pixel.
        got = json.loads(json.dumps(staged(day)))
        got["blendables"] = [{"name": "/Game/Stray.Stray", "weight": 0.0, "outline": False}]
        self.assertEqual(gym.applied(day, got), [])
        self.assertEqual(gym.applied(day, None), ["Unreal read back no lighting"])

    def test_applied_needs_a_lit_view(self) -> None:
        """A view that is not Lit fails the staging: Unreal's ortho viewports default to Unlit,
        where the volume's exposure is ignored and no light but the view's main one is seen."""
        for name in ("toon_default", "toon_day"):
            preset = gym.lighting_preset(name)
            for mode in ("VMI_UNLIT", None):
                with self.subTest(name=name, mode=mode):
                    got = staged(preset)
                    got["view_mode"] = mode
                    self.assertIn("view mode", " ".join(gym.applied(preset, got)))
            with self.subTest(name=name, mode="missing"):
                got = staged(preset)
                del got["view_mode"]
                self.assertIn("view mode", " ".join(gym.applied(preset, got)))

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

    def test_run_judges_the_staged_lighting(self) -> None:
        """``_shoot`` gives back what ``gym_ue.py`` staged; ``run`` records it with ``applied``'s
        verdict, and fails when the lighting was not staged as asked, though every view passed."""
        folder = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, folder, True)
        path = manifest(folder)
        day = gym.lighting_preset("toon_day")
        wrong = staged(day)
        wrong["rim"]["diffuse_scale"] = 1.0

        def fake_run(_project: Path, _script: Path, **kwargs: Any) -> ue.UERun:
            args = cast(dict[str, str], kwargs["args"])
            for kind in ("lit", "mask"):
                _ = (Path(args["shots"]) / f"{kind}_00.png").write_bytes(b"png")
            shots: list[dict[str, Any]] = [{"view": "front", "time": None, "lit": str(Path(args["shots"]) / "lit_00.png"),
                                            "mask": str(Path(args["shots"]) / "mask_00.png")}]
            listing: dict[str, Any] = {"format": "AGENT_GYM_UE", "version": 1, "shots": shots, "error": "",
                                       "lighting": wrong}
            _ = Path(args["out"]).write_text(json.dumps(listing), encoding="utf-8")
            _ = (folder / "editor.log").write_text("log", encoding="utf-8")
            return ue.UERun(0, folder / "editor.log", [], [], 1.0)

        def fake_project(path: Path, *, plugins: tuple[str, ...] = ()) -> Path:
            self.assertEqual(plugins, ("BlenderAgentRuntime",))
            return Path(path) / "Project.uproject"

        def no_build(_project: Path) -> None:
            return None

        def fake_views(_manifest: object, _views: object) -> list[gym.View]:
            return [("front", (0.0, -1.0, 0.0), (0.0, 0.0, 1.0))]

        def fake_blender(*_args: object) -> tuple[list[dict[str, Any]], str]:
            return [{"view": "front", "iou": 1.0, "share_delta": 0.0, "passed": True}], str(folder / "sheet.png")

        with mock.patch.dict(os.environ, {"BLENDER_AGENT_LABELS": str(folder / "labels")}), \
                mock.patch.object(ue, "run_script", fake_run), mock.patch.object(ue, "make_project", fake_project), \
                mock.patch.object(gym, "_build", no_build), mock.patch.object(gym, "_blender_views", fake_views), \
                mock.patch.object(gym, "_blender_side", fake_blender):
            found = gym.run(str(path), views=["front"], lighting="toon_day", project=folder / "Project",
                            out=folder / "out")
        self.assertEqual(found["staged"], wrong)
        self.assertEqual(found["applied"], gym.applied(day, wrong))
        self.assertIn("rim diffuse_scale", " ".join(found["applied"]))
        self.assertIs(found["passed"], False)  # every view passed; the rim was not staged as asked
        written = json.loads(Path(found["path"]).read_text(encoding="utf-8"))
        self.assertEqual((written["staged"], written["applied"]), (wrong, found["applied"]))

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
        checked: list[str] = []

        def no_objects(_manifest: object) -> list[object]:
            return []

        def played(_objs: object, action: str) -> tuple[object, ...]:
            checked.append(action)  # Blender's side, checked before Unreal runs
            self.assertIsNone(gpu.holder())
            return (None, None, None, None)

        def fake_views(_manifest: object, views: object) -> list[gym.View]:
            asked.append(views)  # a preset is its views: TURNTABLE_8 is 8
            names = [f"az{a}el10" for a in range(0, 360, 45)] if views == ["TURNTABLE_8"] else ["three_quarter"]
            return [(name, (0.66, -0.66, 0.34), (0.0, 0.0, 1.0)) for name in names]

        with mock.patch.dict(os.environ, {"BLENDER_AGENT_LABELS": str(folder / "labels")}), \
                mock.patch.object(ue, "run_script", fake_run), mock.patch.object(ue, "make_project", fake_project), \
                mock.patch.object(gym, "_build", no_build), mock.patch.object(gym, "_blender_views", fake_views), \
                mock.patch.object(gym, "_blender_objects", no_objects), mock.patch.object(gym, "_played", played):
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
        self.assertEqual(checked[0], "Hero_Slash")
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


def gym_ue_with(declared: dict[str, list[str]] | None, stamps: dict[str, str] | None = None, **more: Any) -> Any:
    """gym_ue's definitions (it runs its shots once loaded: everything before that), against a
    stand-in ``unreal`` whose M_AgentToon declares ``declared`` (by kind), or none at all when None;
    with ``stamps``, the masters there are those it names, each with that builder stamp; ``more``
    adds to the stand-in."""
    import types

    def exists(path: str) -> bool:
        return path in stamps if stamps is not None else declared is not None

    def load(path: str) -> object:
        return types.SimpleNamespace(path=path)

    def tag(asset: Any, name: str) -> str:
        return (stamps or {}).get(asset.path, "") if name == "BlenderAgentBuilder" else ""

    def lister(kind: str) -> Callable[[object], list[str]]:
        def names(_material: object) -> list[str]:
            return list((declared or {}).get(kind, []))
        return names

    fake: Any = types.ModuleType("unreal")
    fake.EditorAssetLibrary = types.SimpleNamespace(does_asset_exist=exists, get_metadata_tag=tag)
    fake.load_asset = load
    fake.MaterialEditingLibrary = types.SimpleNamespace(**{
        f"get_{kind}_parameter_names": lister(kind) for kind in ("scalar", "vector", "texture", "static_switch")})
    for name, value in more.items():
        setattr(fake, name, value)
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

    def test_view_mode_read_at_the_first_lit_shot(self) -> None:
        """The view mode recorded is the viewport's while the first lit shot is taken, its camera
        locked, not only the one read while piloting before the shots (D114)."""
        import types
        modes = ["VMI_UNLIT"]
        taken: list[str] = []

        def shoot(_width: int, _height: int, file: str, _camera: object, delay: float) -> None:
            del delay
            taken.append(file)

        library = types.SimpleNamespace(take_high_res_screenshot=shoot,
                                        get_editor_active_viewport_view_mode=lambda: types.SimpleNamespace(name=modes[0]))
        def keep(_alive: bool) -> None:
            """Stands in for keeping the script alive."""

        def register(_tick: object) -> str:
            return "handle"

        scripting = types.SimpleNamespace(set_keep_python_script_alive=keep)
        module = gym_ue_with(None, AutomationLibrary=library, EditorPythonScripting=scripting,
                             register_slate_post_tick_callback=register)
        rig = types.SimpleNamespace(staged={"view_mode": "VMI_LIT"}, rim_at=0.0)
        with tempfile.TemporaryDirectory() as folder:
            shots = module.Shots(object(), [{"view": "front", "time": None, "camera": object(), "pose": None}],
                                 folder, 64, 0.0, str(Path(folder) / "out.json"), rig)
            shots.step()  # asks for the first lit shot
            self.assertEqual(len(taken), 1)
            self.assertEqual(rig.staged["view_mode"], "VMI_LIT")
            shots.step()  # its first check: the camera is locked to the viewport now
            self.assertEqual(rig.staged["view_mode"], "VMI_UNLIT")
            modes[0] = "VMI_LIT"
            shots.step()  # read once
            self.assertEqual(rig.staged["view_mode"], "VMI_UNLIT")

    def test_stale_masters(self) -> None:
        """A master is rebuilt when it is missing or was built by another build_toon_master.py than
        the one beside gym_ue.py: each carries its builder's digest as a metadata tag (D111)."""
        import hashlib
        builder = Path(__file__).resolve().parent / "build_toon_master.py"
        digest = hashlib.sha256(builder.read_bytes()).hexdigest()[:16]
        names = ("/Game/BlenderAgent/M_AgentToon", "/Game/BlenderAgent/M_AgentMask", "/Game/BlenderAgent/M_AgentPostOutline")
        current: dict[str, str] = dict.fromkeys(names, digest)
        self.assertEqual(gym_ue_with(None, current).stale_masters(), [])
        older = {**current, names[2]: "0123456789abcdef"}
        self.assertEqual(gym_ue_with(None, older).stale_masters(), ["M_AgentPostOutline"])
        unstamped = {**current, names[0]: ""}
        self.assertEqual(gym_ue_with(None, unstamped).stale_masters(), ["M_AgentToon"])
        missing = {name: digest for name in names if name != names[1]}
        self.assertEqual(gym_ue_with(None, missing).stale_masters(), ["M_AgentMask"])


if __name__ == "__main__":
    _ = unittest.main()
