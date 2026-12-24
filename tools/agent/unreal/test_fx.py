# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later
# pyright: reportUninitializedInstanceVariable=false

"""
Effects in Unreal (``fx.py``): what each kind plans from its file, the verdict from a fixture
readback, and the run's shape with Unreal stubbed, with no Unreal or Blender::

    python3 tools/agent/unreal/test_fx.py
"""

import json
import math
import os
import shutil
import struct
import sys
import tempfile
import types
import unittest
import urllib.request
import zlib
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast, override
from unittest import mock

import numpy as np
import numpy.typing as npt

sys.path.insert(0, str(Path(__file__).resolve().parent))

import fx
import gym
import ue
from agent_labels import gpu  # gym puts scripts/modules on the path

#: The fixture VAT: 6 frames of 4 vertices at 24 fps, its index in UV channel 1.
VAT_FRAMES = 6
#: The fixture trail's points.
TRAIL_POINTS = 5
#: The gym stage's empty background, an 8-bit grey (32: lightness 0.127, over ``fx.LIT_LEVEL``).
GREY = 32


def png(path: Path, rgb: npt.NDArray[np.uint8]) -> Path:
    """``rgb`` (H x W x 3) written as an 8-bit RGB PNG, rows top first."""
    height, width = rgb.shape[:2]
    rows = b"".join(b"\x00" + bytes(rgb[y].astype(np.uint8).tobytes()) for y in range(height))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    _ = path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(rows))
                         + chunk(b"IEND", b""))
    return path


def square(path: Path, size: int = 64, lit: bool = True, background: int = 0) -> Path:
    """A shot: a white square in the middle of a ``background`` grey (the grey throughout when not
    ``lit``)."""
    rgb = np.full((size, size, 3), background, dtype=np.uint8)
    if lit:
        rgb[size // 4:3 * size // 4, size // 4:3 * size // 4] = 255
    return png(path, rgb)


def vat_export(folder: Path, name: str = "Flag", **changes: Any) -> Path:
    """A UE5 static export of a VAT mesh (``export_asset(vat=True)``): its manifest, engine VAT
    manifest and (stand-in) textures and import script, in ``folder``/``name``."""
    where = folder / name
    where.mkdir(parents=True, exist_ok=True)
    stem = f"{name}_VAT"
    vat: dict[str, Any] = {"format": "AGENT_VAT", "version": 1, "target": "UE5", "mode": "SOFT", "vertex_count": 4,
                           "frame_count": VAT_FRAMES, "frame_start": 1, "frame_end": VAT_FRAMES, "fps": 24.0,
                           "width": 4, "height": VAT_FRAMES, "rows_per_frame": 1, "uv_channel": 1,
                           "offset_axes": [[100.0, 0.0, 0.0], [0.0, -100.0, 0.0], [0.0, 0.0, 100.0]],
                           "normal_axes": [[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]],
                           "offset_bounds": [[-0.1, -0.2, 0.0], [0.1, 0.2, 0.5]],
                           "position": f"T_{stem}_VATPos.exr", "normal": f"T_{stem}_VATNrm.exr",
                           **changes.pop("vat_changes", {})}
    _ = (where / f"{stem}.vat.json").write_text(json.dumps(vat), encoding="utf-8")
    for key in ("position", "normal"):
        _ = (where / str(vat[key])).write_bytes(b"EXR")
    _ = (where / f"import_{name}.py").write_text("DESTINATION = '/Game/Flag'\n", encoding="utf-8")
    manifest: dict[str, Any] = {
        "format": "agent.export/1", "target": "UE5", "name": stem, "kind": "static", "script": f"import_{name}.py",
        "fps": 24.0, "units": {"per_meter": 100.0},
        "axes": {"front": [0.0, 1.0, 0.0], "up": [0.0, 0.0, 1.0]},
        "files": [{"role": "mesh", "path": f"{stem}.fbx",
                   "meshes": [{"object": stem, "bounds": [[-50.0, -10.0, 0.0], [50.0, 10.0, 100.0]]}]}],
        "vat": {"file": f"{stem}.vat.json", "position": vat["position"], "normal": vat["normal"]}, **changes}
    path = where / "manifest.json"
    _ = path.write_text(json.dumps(manifest), encoding="utf-8")
    return path


def flipbook_file(folder: Path, name: str = "Burst", **changes: Any) -> Path:
    """A sprite sheet (stand-in) and its ``<sheet>.flipbook.json`` (``vfx.render_flipbook``'s)."""
    folder.mkdir(parents=True, exist_ok=True)
    _ = square(folder / f"{name}.png")
    data: dict[str, Any] = {"format": "AGENT_FLIPBOOK", "version": 1, "image": f"{name}.png", "size": [256, 128],
                            "columns": 4, "rows": 2, "cell": 64, "frames": [1, 3, 5, 7, 9, 11, 13, 15], "fps": 24.0,
                            "seconds": 16 / 24.0, "coverage": [0.5] * 8, **changes}
    path = folder / f"{name}.flipbook.json"
    _ = path.write_text(json.dumps(data), encoding="utf-8")
    return path


def trail_file(folder: Path, name: str = "Slash", **changes: Any) -> Path:
    """``combat.export_trail``'s file: a blade sweeping round the origin, base 50 cm out, tip 150."""
    folder.mkdir(parents=True, exist_ok=True)
    angles = [math.radians(30.0 * k) for k in range(TRAIL_POINTS)]
    data: dict[str, Any] = {"format": "AGENT_TRAIL", "version": 1, "target": "UE5", "units": {"per_meter": 100.0},
                            "armature": "Rig", "action": "Slash", "bone": "weapon", "along": [0.2, 1.0], "fps": 24.0,
                            "frames": list(range(8, 8 + TRAIL_POINTS)),
                            "times": [k / 24.0 for k in range(TRAIL_POINTS)],
                            "base": [[50.0 * math.cos(a), 50.0 * math.sin(a), 100.0] for a in angles],
                            "tip": [[150.0 * math.cos(a), 150.0 * math.sin(a), 100.0] for a in angles], **changes}
    path = folder / f"{name}.trail.json"
    _ = path.write_text(json.dumps(data), encoding="utf-8")
    return path


def lowered(item: object) -> object:
    """A data interface's array item as read back: a vector's keys in lower case."""
    if isinstance(item, dict):
        return {str(k).lower(): v for k, v in cast(dict[str, object], item).items()}
    return item


def read_value(edit: dict[str, Any]) -> dict[str, Any]:
    """An input edit's value as ``ReadFxSystem`` reads it back in 5.9 (its kinds and fields; a data
    interface's vectors with lower-case keys, beside its other properties)."""
    if "dynamic" in edit:
        return {"kind": "NiagaraExt_StackInputData_DynamicInput",
                "data": {"DynamicInputAsset": f"/Script/Niagara.NiagaraScript'{edit['dynamic']}'"}}
    if "data_interface" in edit:
        arrays: dict[str, list[object]] = edit["data_interface"]
        held = {key: [lowered(item) for item in items] for key, items in arrays.items()}
        return {"kind": "NiagaraExt_StackInputData_DataInterface",
                "data": {"PropertyValues": json.dumps({**held, "GpuSyncMode": "SyncCpuToGpu", "MaxElements": 0})}}
    if isinstance(edit["value"], str):
        return {"kind": "NiagaraExt_StackInputData_Enum",
                "data": {"Enum": "/Script/Engine.UserDefinedEnum'/Niagara/Enums/E.E'", "EnumName": "E::NewEnumerator1",
                         "DisplayName": edit["value"]}}
    return {"kind": "NiagaraFloat", "data": dict(edit["value"])}


def read_scripts(planned: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    """An emitter's scripts as ``ReadFxSystem`` reads them back, holding every input the plan sets
    (a dynamic input's own inputs in its ``chain``)."""
    scripts: dict[str, list[dict[str, Any]]] = {
        name: [] for name in ("EmitterSpawnScript", "EmitterUpdateScript", "ParticleSpawnScript", "ParticleUpdateScript")}
    for edit in planned["edits"]:
        if edit["op"] != "input":
            continue
        modules = scripts[edit["script"]]
        found = [m for m in modules if m["module"] == edit["module"]]
        module: dict[str, Any] = found[0] if found else {"module": edit["module"], "enabled": True, "inputs": []}
        if not found:
            modules.append(module)
        items: list[dict[str, Any]] = module["inputs"]
        for name in edit["input"][:-1]:
            items = next(i for i in items if i["name"] == name).setdefault("chain", [])
        items.append({"name": edit["input"][-1], "visible": True, "editable": True, "dynamic": "dynamic" in edit,
                      "static_switch": False, "value": read_value(edit)})
    return scripts


def read_input(found: dict[str, Any], script: str, module: str, *names: str) -> dict[str, Any]:
    """In a record's readback, the input ``names`` (a dynamic input's own inputs after it)."""
    modules = found["readback"]["emitters"][0]["scripts"][script]
    items = next(m for m in modules if m["module"] == module)["inputs"]
    item: dict[str, Any] = {}
    for name in names:
        item = next(i for i in items if i["name"] == name)
        items = item.get("chain", [])
    return item


def record(planned: dict[str, Any], folder: Path, **changes: Any) -> dict[str, Any]:
    """``fx_ue.py``'s record of a system built as ``planned`` says, every shot a white square."""
    kind, emitter = planned["kind"], planned["emitter"]
    renderer: dict[str, Any] = {"index": 0, "class": planned["renderer"], "properties": {}}
    material_path = f"{planned['folder'] or '/Game/Flag'}/{planned['material']['name']}" if planned["material"] else None
    if kind == "VAT":
        renderer["properties"] = {"Meshes": [{"mesh": {"refPath": "/Game/Flag/Flag_VAT.Flag_VAT"}}],
                                  "bOverrideMaterials": True,
                                  "OverrideMaterials": [{"explicitMat": {"refPath": f"{material_path}.x"}}]}
    elif kind == "FLIPBOOK":
        renderer["properties"] = {"Material": {"refPath": f"{material_path}.x"},
                                  "SubImageSize": {"x": planned["columns"], "y": planned["rows"]}}
    # The emitter's own properties as 5.9 reads them: top-level names as declared, nested in camel case.
    properties: dict[str, Any] = {"Name": emitter, "bIsEnabled": True, "CalculateBoundsMode": "Dynamic"}
    if kind == "VAT":
        box = planned["bounds"]
        properties.update(CalculateBoundsMode="Fixed", FixedBounds={
            "min": dict(zip("xyz", box["min"], strict=True)), "max": dict(zip("xyz", box["max"], strict=True)),
            "isValid": True})
    compiled: list[dict[str, Any]] = [
        {"emitter": emitter, "script": script, "status": "UpToDate", "error": "", "events": []}
        for script in ("ParticleSpawnScript", "ParticleUpdateScript")]
    readback: dict[str, Any] = {"name": planned["system"], "user": [],
                "emitters": [{"name": emitter, "enabled": True, "sim_target": "CPU",
                              "scripts": read_scripts(planned), "properties": properties,
                              "renderers": [renderer]}],
                "compile": {"status": "UpToDate", "compiling": False, "errors": False, "warnings": False,
                            "scripts": compiled},
                "errors": []}
    material = None
    if planned["material"]:
        spec = planned["material"]
        material = {"path": f"{material_path}.x", "parent": spec["parent"], "scalars": dict(spec["scalars"]),
                    "vectors": {k: list(v) for k, v in spec["vectors"].items()},
                    "textures": {k: f"/Game/x/{v['asset']}.{v['asset']}" for k, v in spec["textures"].items()}}
    shots: list[dict[str, Any]] = []
    for index, time in enumerate(planned["times"]):
        shot: dict[str, Any] = {"time": time, "lit": str(square(folder / f"lit_{index}.png", background=GREY)),
                                "mask": None}
        if kind == "VAT":
            shot["mask"] = str(square(folder / f"mask_{index}.png"))
        shots.append(shot)
    found: dict[str, Any] = {"format": "AGENT_FX_UE", "version": 1, "kind": kind,
             "system": f"{planned['folder'] or '/Game/Flag'}/{planned['system']}.{planned['system']}", "compiled": True,
             "edit": {"ok": True, "errors": [], "done": len(planned["edits"]), "renderers": []}, "readback": readback,
             "mesh": "/Game/Flag/Flag_VAT.Flag_VAT" if kind == "VAT" else None, "material": material, "shots": shots,
             "error": ""}
    found.update(changes)
    return found


def any_project(path: Path, **_: object) -> Path:
    return Path(path) / "P.uproject"


def scratch(test: unittest.TestCase) -> Path:
    """A folder removed when ``test`` ends."""
    folder = Path(tempfile.mkdtemp(prefix="agent_fx_test_"))
    test.addCleanup(shutil.rmtree, folder, True)
    return folder


def failed(report: dict[str, Any]) -> list[str]:
    return [check["name"] for check in report["checks"] if not check["passed"]]


class PlanTest(unittest.TestCase):
    def test_vat_plan(self) -> None:
        folder = scratch(self)
        path = vat_export(folder)
        planned = fx.plan("VAT", str(path))
        self.assertEqual((planned["kind"], planned["name"], planned["system"]), ("VAT", "Flag_VAT", "NS_Flag_VAT"))
        self.assertIsNone(planned["folder"])  # beside the mesh its import script makes
        self.assertEqual(planned["import"], {"script": str(path.parent / "import_Flag.py"), "manifest": str(path)})
        self.assertEqual(planned["renderer"], "/Script/Niagara.NiagaraMeshRendererProperties")
        material = planned["material"]
        self.assertEqual((material["parent"], material["name"]), (fx.VAT_MASTER, "MI_Flag_VAT_VAT"))
        self.assertEqual(material["scalars"], {"FrameCount": VAT_FRAMES, "Height": VAT_FRAMES, "RowsPerFrame": 1,
                                               "VATUV": 1, "Frame": -1.0, "Mask": 0.0})
        self.assertEqual(material["vectors"]["OffsetY"], [0.0, -100.0, 0.0, 0.0])
        self.assertEqual(material["vectors"]["NormalZ"], [0.0, 0.0, 1.0, 0.0])
        self.assertEqual(material["textures"]["PositionTex"],
                         {"file": str(path.parent / "T_Flag_VAT_VATPos.exr"), "asset": "T_Flag_VAT_VATPos", "vat": True})
        self.assertAlmostEqual(planned["seconds"], VAT_FRAMES / 24.0)
        self.assertEqual(planned["frames"], [0, VAT_FRAMES // 2, VAT_FRAMES - 1])
        self.assertEqual(planned["times"], [(f + 0.5) / 24.0 for f in planned["frames"]])
        # Framed round the mesh at rest grown by the offsets' box (in Unreal's axes: y turned over).
        centre, radius = planned["framing"]["centre"], planned["framing"]["radius"]
        low, high = np.array([-60.0, -30.0, 0.0]), np.array([60.0, 30.0, 150.0])
        np.testing.assert_allclose(centre, (low + high) / 2.0)
        self.assertAlmostEqual(radius, float(np.linalg.norm(high - low)) / 2.0)
        self.assertEqual(planned["view"]["view"], "three_quarter")
        np.testing.assert_allclose(planned["view"]["direction"], gym.UE_AXES @ np.array(fx.VIEW[1]))
        ops = [edit["op"] for edit in planned["edits"]]
        self.assertEqual(ops[:2], ["clear", "add_emitter"])
        self.assertIn({"op": "add_renderer", "emitter": "VAT", "class": planned["renderer"]}, planned["edits"])
        loop = next(e for e in planned["edits"] if e.get("input") == ["Loop Duration"])
        self.assertAlmostEqual(loop["value"]["Value"], VAT_FRAMES / 24.0)
        # Looping forever, set once Self reveals it in place of the template's Once.
        inputs = [e.get("input") for e in planned["edits"]]
        self.assertIn(["Loop Behavior"], inputs)
        behaviour = planned["edits"][inputs.index(["Loop Behavior"])]
        self.assertEqual(behaviour["value"], "Infinite")
        self.assertLess(inputs.index(["Life Cycle Mode"]), inputs.index(["Loop Behavior"]))
        # The material override is gated by bOverrideMaterials, which Unreal wants set in an earlier call.
        renderers = [e["properties"] for e in planned["edits"] if e["op"] == "renderer"]
        self.assertEqual(renderers, [{"Meshes": [{"Mesh": {"refPath": "@MESH@"}}], "bOverrideMaterials": True},
                                     {"OverrideMaterials": [{"ExplicitMat": {"refPath": "@MATERIAL@"}}]}])
        self.assertEqual(fx.plan("VAT", str(path), name="Cape")["system"], "NS_Cape")
        # The static mesh the import script makes: named after its FBX file (its meshes combined).
        self.assertEqual(planned["mesh"], "Flag_VAT")
        self.assertEqual(planned["seek"], fx.SEEK)  # 24 fps: a quarter frame is longer than SEEK
        # The emitter's bounds fixed to the box the VAT reaches (the framing's), so Unreal never
        # culls the mesh as the offsets carry it past its rest bounds.
        self.assertEqual(planned["bounds"], {"min": [-60.0, -30.0, 0.0], "max": [60.0, 30.0, 150.0]})
        fixed = [e for e in planned["edits"] if e["op"] == "emitter"]
        self.assertEqual(fixed, [{"op": "emitter", "emitter": "VAT", "properties": {
            "CalculateBoundsMode": "Fixed", "FixedBounds": {"Min": {"X": -60.0, "Y": -30.0, "Z": 0.0},
                                                            "Max": {"X": 60.0, "Y": 30.0, "Z": 150.0},
                                                            "IsValid": True}}}])

    def test_short_vat_is_shot_every_time(self) -> None:
        """A VAT of one or two frames is still shot ``SHOTS`` times (a frame more than once), so a
        good short VAT has every shot and silhouette a long one has."""
        folder = scratch(self)
        for frames, shown in ((1, [0, 0, 0]), (2, [0, 1, 1]), (3, [0, 1, 2])):
            with self.subTest(frames=frames):
                path = vat_export(folder, f"Short{frames}",
                                  vat_changes={"frame_count": frames, "height": frames, "frame_end": frames})
                planned = fx.plan("VAT", str(path))
                self.assertEqual(planned["frames"], shown)
                self.assertEqual(len(planned["times"]), fx.SHOTS)

    def test_seek_follows_the_frame_rate(self) -> None:
        """Each kind is advanced to a shot's time in steps of at most ``SEEK``, and at most a
        quarter of its frame: a fast effect's shot is not a frame off."""
        folder = scratch(self)
        cases = [("VAT", vat_export(folder, "Fast", vat_changes={"fps": 120.0}), 0.25 / 120.0),
                 ("VAT", vat_export(folder), fx.SEEK),
                 ("FLIPBOOK", flipbook_file(folder / "flip", fps=200.0, seconds=0.5), 0.25 / 200.0),
                 ("FLIPBOOK", flipbook_file(folder / "flip24"), fx.SEEK),
                 ("TRAIL", trail_file(folder / "trail", fps=240.0), 0.25 / 240.0)]
        for kind, path, seek in cases:
            with self.subTest(kind=kind, path=path.name):
                self.assertAlmostEqual(fx.plan(kind, str(path))["seek"], seek)

    def test_flipbook_plan(self) -> None:
        folder = scratch(self)
        path = flipbook_file(folder)
        planned = fx.plan("FLIPBOOK", str(path))
        self.assertEqual((planned["name"], planned["system"], planned["folder"]), ("Burst", "NS_Burst", "/Game/Fx/Burst"))
        self.assertEqual((planned["columns"], planned["rows"]), (4, 2))
        self.assertEqual(planned["renderer"], "/Script/Niagara.NiagaraSpriteRendererProperties")
        self.assertEqual(planned["material"]["textures"],
                         {"Texture": {"file": str(folder / "Burst.png"), "asset": "T_Burst_Flipbook", "vat": False}})
        self.assertEqual(planned["material"]["parent"], fx.FLIPBOOK_MASTER)
        seconds = 16 / 24.0
        self.assertAlmostEqual(planned["seconds"], seconds)
        np.testing.assert_allclose(planned["times"], [seconds / 6.0, seconds / 2.0, seconds * 5.0 / 6.0])
        grid = next(e for e in planned["edits"] if e["op"] == "renderer")
        self.assertEqual(grid["properties"]["SubImageSize"], {"X": 4, "Y": 2})
        self.assertEqual(grid["properties"]["Material"], {"refPath": "@MATERIAL@"})
        lifetime = next(e for e in planned["edits"] if e.get("input") == ["Lifetime"])
        self.assertAlmostEqual(lifetime["value"]["Value"], seconds)
        self.assertEqual(planned["framing"], {"centre": [0.0, 0.0, 0.0], "radius": fx.SPRITE_SIZE / math.sqrt(2.0)})

    def test_trail_plan(self) -> None:
        folder = scratch(self)
        path = trail_file(folder)
        planned = fx.plan("TRAIL", str(path))
        self.assertEqual((planned["name"], planned["system"], planned["folder"]), ("Slash", "NS_Slash", "/Game/Fx/Slash"))
        self.assertIsNone(planned["material"])
        self.assertEqual(planned["points"], TRAIL_POINTS)
        self.assertEqual(planned["renderer"], "/Script/Niagara.NiagaraRibbonRendererProperties")
        data = json.loads(path.read_text(encoding="utf-8"))
        arrays = {tuple(e["input"]): e for e in planned["edits"] if e["op"] == "input" and "data_interface" in e}
        centres = arrays[("Position Offset", "Vector Selection Array")]["data_interface"]["FloatData"]
        widths = arrays[("Ribbon Width", "Float Selection Array")]["data_interface"]["FloatData"]
        sides = arrays[("Ribbon Facing Vector", "Vector Selection Array")]["data_interface"]["FloatData"]
        for k in range(TRAIL_POINTS):
            base, tip = np.array(data["base"][k]), np.array(data["tip"][k])
            np.testing.assert_allclose([centres[k][a] for a in "XYZ"], (base + tip) / 2.0)
            self.assertAlmostEqual(widths[k], float(np.linalg.norm(tip - base)))
            np.testing.assert_allclose([sides[k][a] for a in "XYZ"], (tip - base) / np.linalg.norm(tip - base))
        # One burst of every point, each particle reading its arrays at its index in the burst:
        # Niagara's "Direct Set" sampling (its entry's display name) at the exec index.
        for name in ("Position Offset", "Ribbon Width", "Ribbon Facing Vector"):
            mode = next(e for e in planned["edits"] if e.get("input") == [name, "Array Sampling Mode"])
            self.assertEqual(mode["value"], "Direct Set")
            index = next(e for e in planned["edits"] if e.get("input") == [name, "Direct Array Index"])
            self.assertEqual(index["dynamic"], "/Niagara/DynamicInputs/Execution/ReturnExecIndex.ReturnExecIndex")
        burst = next(e for e in planned["edits"] if e.get("input") == ["Spawn Count"])
        self.assertEqual(burst["value"], {"Value": TRAIL_POINTS})
        # Looping, as the template does, once a trail's length; no finite loops and no link order of
        # its own (the template's burst order is the points').
        names = [e.get("input") for e in planned["edits"]]
        self.assertNotIn(["Loop Behavior"], names)
        self.assertNotIn(["Loop Count"], names)
        self.assertNotIn(["Particles.RibbonLinkOrder"], names)
        loop = next(e for e in planned["edits"] if e.get("input") == ["Loop Duration"])
        self.assertAlmostEqual(loop["value"]["Value"], TRAIL_POINTS / 24.0)
        life = next(e for e in planned["edits"] if e.get("input") == ["Lifetime"])
        self.assertAlmostEqual(life["value"]["Value"], TRAIL_POINTS / 24.0)
        self.assertAlmostEqual(planned["seconds"], TRAIL_POINTS / 24.0)
        # The whole arc lives the loop: shot in the middle of each third of it.
        np.testing.assert_allclose(planned["times"], [(k + 0.5) * TRAIL_POINTS / 3.0 / 24.0 for k in range(3)])
        renderer = next(e for e in planned["edits"] if e["op"] == "renderer")["properties"]
        self.assertEqual(renderer["FacingMode"], "CustomSideVector")
        # U runs from the newest point: Niagara's default ribbon material is then brightest at the
        # blade and fades out at the oldest point (unflipped, it drew only the older half).
        self.assertEqual(renderer["UV0Settings"], {"Offset": {"X": 1.0, "Y": 0.0}, "Scale": {"X": -1.0, "Y": 1.0}})
        points = np.array(data["base"] + data["tip"])
        low, high = points.min(axis=0), points.max(axis=0)
        np.testing.assert_allclose(planned["framing"]["centre"], (low + high) / 2.0)

    def test_plan_refuses(self) -> None:
        folder = scratch(self)
        vat = vat_export(folder)
        flip = flipbook_file(folder / "flip")
        trail = trail_file(folder / "trail")
        no_vat = vat_export(folder, "Plain")
        manifest = json.loads(no_vat.read_text(encoding="utf-8"))
        del manifest["vat"]
        _ = no_vat.write_text(json.dumps(manifest), encoding="utf-8")
        gone = vat_export(folder, "Gone")
        (gone.parent / "T_Gone_VAT_VATNrm.exr").unlink()
        cases: list[tuple[tuple[object, object], dict[str, Any], type[Exception], str]] = [
            ((3, str(vat)), {}, TypeError, "kind"),
            (("SMOKE", str(vat)), {}, ValueError, "kind must be one of VAT, FLIPBOOK, TRAIL"),
            (("VAT", 3), {}, TypeError, "manifest"),
            (("VAT", str(folder / "none.json")), {}, ValueError, "manifest: no file"),
            (("VAT", str(flip)), {}, ValueError, "agent.export/1"),
            (("VAT", str(vat_export(folder, "Unity", target="UNITY"))), {}, ValueError, "UE5"),
            (("VAT", str(no_vat)), {}, ValueError, "vat=True"),
            (("VAT", str(gone)), {}, ValueError, "T_Gone_VAT_VATNrm.exr"),
            (("VAT", str(vat_export(folder, "Far", vat_changes={"uv_channel": 4}))), {}, ValueError, "UV channel 4"),
            (("VAT", str(vat_export(folder, "Odd", vat_changes={"frame_count": 0}))), {}, ValueError, "frame_count"),
            # What the manifest names must be beside it: the import script runs inside Unreal.
            (("VAT", str(vat_export(folder, "Up", script="../Flag/import_Flag.py"))), {}, ValueError,
             "manifest: .*script '../Flag/import_Flag.py' is not beside"),
            (("VAT", str(vat_export(folder, "Abs", script=str(vat.parent / "import_Flag.py")))), {}, ValueError,
             "script .* is not beside"),
            (("VAT", str(vat_export(folder, "Lost", script="import_Missing.py"))), {}, ValueError,
             "script 'import_Missing.py' is not beside"),
            (("VAT", str(vat_export(folder, "Off", vat={"file": "../Flag/Flag_VAT.vat.json"}))), {}, ValueError,
             "VAT '../Flag/Flag_VAT.vat.json' is not beside"),
            (("FLIPBOOK", str(vat)), {}, ValueError, "AGENT_FLIPBOOK"),
            (("FLIPBOOK", str(flipbook_file(folder / "f2", image="none.png"))), {}, ValueError, "none.png"),
            (("FLIPBOOK", str(flipbook_file(folder / "f3", columns=0))), {}, ValueError, "columns"),
            (("FLIPBOOK", str(flipbook_file(folder / "f4", seconds=-1.0))), {}, ValueError, "seconds"),
            (("TRAIL", str(flip)), {}, ValueError, "AGENT_TRAIL"),
            (("TRAIL", str(trail_file(folder / "t2", target="GODOT"))), {}, ValueError, "UE5"),
            (("TRAIL", str(trail_file(folder / "t3", tip=[[0.0, 0.0, 0.0]]))), {}, ValueError, "base and tip"),
            (("TRAIL", str(trail_file(folder / "t4", base=[[0.0, 0.0, 0.0]], tip=[[1.0, 0.0, 0.0]]))), {}, ValueError,
             "two points"),
            (("TRAIL", str(trail_file(folder / "t5", fps=0))), {}, ValueError, "fps"),
            (("TRAIL", str(trail_file(folder / "t6", base=[[0.0, 0.0, "x"]] * TRAIL_POINTS))), {}, ValueError, "base"),
            (("TRAIL", str(trail)), {"name": 5}, TypeError, "name"),
            # Longer than MAX_SECONDS: each shot advances the system to its time step by step.
            (("VAT", str(vat_export(folder, "Long", vat_changes={"fps": 0.05}))), {}, ValueError, "MAX_SECONDS"),
            (("FLIPBOOK", str(flipbook_file(folder / "f5", seconds=fx.MAX_SECONDS + 1.0))), {}, ValueError,
             "MAX_SECONDS"),
            (("TRAIL", str(trail_file(folder / "t7", fps=0.05))), {}, ValueError, "MAX_SECONDS"),
            (("VAT", str(vat_export(folder, "Meshless", files=[{"role": "mesh", "meshes": [
                {"object": "Meshless_VAT", "bounds": [[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]]}]}]))), {}, ValueError,
             "mesh file"),
            (("TRAIL", str(trail)), {"name": "a/b"}, ValueError, "name"),
        ]
        for (kind, path), kwargs, error, words in cases:
            with self.subTest(words=words), self.assertRaisesRegex(error, words):
                _ = fx.plan(kind, path, **kwargs)  # pyright: ignore[reportArgumentType]


class EvaluateTest(unittest.TestCase):
    folder: Path
    plans: dict[str, dict[str, Any]]

    @override
    def setUp(self) -> None:
        self.folder = scratch(self)
        self.plans = {"VAT": fx.plan("VAT", str(vat_export(self.folder))),
                      "FLIPBOOK": fx.plan("FLIPBOOK", str(flipbook_file(self.folder / "flip"))),
                      "TRAIL": fx.plan("TRAIL", str(trail_file(self.folder / "trail")))}

    def test_good_systems_pass(self) -> None:
        for kind, planned in self.plans.items():
            with self.subTest(kind=kind):
                report = fx.evaluate(record(planned, self.folder), planned)
                self.assertEqual(failed(report), [])
                self.assertIs(report["passed"], True)
                names = [check["name"] for check in report["checks"]]
                for name in ("built", "readback", "compiled", "emitter", "renderer", "inputs", "shot.0", "shot.1",
                             "shot.2"):
                    self.assertIn(name, names)
                for name in ("bounds", "mask.0", "mask.1", "mask.2"):
                    self.assertEqual(name in names, kind == "VAT", name)
                self.assertIn({"VAT": "parameters", "FLIPBOOK": "sub_images", "TRAIL": "points"}[kind], names)

    def test_faults_fail(self) -> None:
        vat, flip, trail = self.plans["VAT"], self.plans["FLIPBOOK"], self.plans["TRAIL"]
        bad = record(vat, self.folder, compiled=False)
        self.assertIn("compiled", failed(fx.evaluate(bad, vat)))
        bad = record(vat, self.folder)
        bad["readback"]["compile"]["errors"] = True
        self.assertIn("compiled", failed(fx.evaluate(bad, vat)))
        bad = record(vat, self.folder)
        bad["readback"]["emitters"][0]["renderers"][0]["class"] = "/Script/Niagara.NiagaraSpriteRendererProperties"
        self.assertIn("renderer", failed(fx.evaluate(bad, vat)))
        bad = record(vat, self.folder)
        bad["material"]["scalars"]["FrameCount"] = 2.0
        self.assertIn("parameters", failed(fx.evaluate(bad, vat)))
        bad = record(vat, self.folder)
        bad["readback"]["emitters"][0]["renderers"][0]["properties"]["OverrideMaterials"] = []
        self.assertIn("material", failed(fx.evaluate(bad, vat)))
        bad = record(vat, self.folder)
        bad["readback"]["emitters"][0]["renderers"][0]["properties"]["Meshes"][0]["mesh"]["refPath"] = "/Game/x.x"
        self.assertIn("mesh", failed(fx.evaluate(bad, vat)))
        bad = record(flip, self.folder)
        bad["readback"]["emitters"][0]["renderers"][0]["properties"]["SubImageSize"] = {"x": 8, "y": 8}
        self.assertIn("sub_images", failed(fx.evaluate(bad, flip)))
        bad = record(trail, self.folder)
        spawned = bad["readback"]["emitters"][0]["scripts"]["ParticleSpawnScript"][0]["inputs"]
        spawned.remove(read_input(bad, "ParticleSpawnScript", "InitializeParticle", "Ribbon Width"))
        self.assertIn("points", failed(fx.evaluate(bad, trail)))
        self.assertIn("inputs", failed(fx.evaluate(bad, trail)))
        # Every input the plan sets must read back as planned: a value, an entry, a dynamic input's
        # script, a data interface's values.
        faults: list[tuple[dict[str, Any], dict[str, Any], tuple[str, ...], dict[str, Any]]] = [
            (trail, record(trail, self.folder), ("ParticleSpawnScript", "InitializeParticle", "Position Offset",
                                                  "Array Sampling Mode"), {"DisplayName": "Random"}),
            (trail, record(trail, self.folder), ("ParticleSpawnScript", "InitializeParticle", "Ribbon Width",
                                                  "Direct Array Index"),
             {"DynamicInputAsset": "/Script/Niagara.NiagaraScript'/Niagara/DynamicInputs/Other.Other'"}),
            (trail, record(trail, self.folder), ("ParticleSpawnScript", "InitializeParticle", "Position Offset",
                                                  "Vector Selection Array"),
             {"PropertyValues": json.dumps({"FloatData": [{"x": 0, "y": 0, "z": 0}] * TRAIL_POINTS})}),
            (vat, record(vat, self.folder), ("EmitterUpdateScript", "EmitterState", "Loop Behavior"),
             {"DisplayName": "Once"}),
            (vat, record(vat, self.folder), ("EmitterUpdateScript", "EmitterState", "Loop Duration"), {"Value": 1.0}),
            (flip, record(flip, self.folder), ("ParticleSpawnScript", "InitializeParticle", "Lifetime"), {"Value": 9.0}),
        ]
        for planned, bad, where, data in faults:
            with self.subTest(where=where):
                read_input(bad, *where)["value"]["data"].update(data)
                self.assertEqual(failed(fx.evaluate(bad, planned)), ["inputs"])
        bad = record(trail, self.folder)
        bad["readback"]["emitters"].append(dict(bad["readback"]["emitters"][0], name="Extra"))
        self.assertIn("emitter", failed(fx.evaluate(bad, trail)))
        bad = record(trail, self.folder)
        bad["shots"][1]["lit"] = str(square(self.folder / "dark.png", lit=False))
        self.assertEqual(failed(fx.evaluate(bad, trail)), ["shot.1"])
        # The stage's grey and nothing drawn: lit, but by the background alone.
        bad["shots"][1]["lit"] = str(square(self.folder / "empty.png", lit=False, background=GREY))
        self.assertEqual(failed(fx.evaluate(bad, trail)), ["shot.1"])
        bad = record(trail, self.folder, shots=[])
        self.assertIn("shots", failed(fx.evaluate(bad, trail)))
        bad = record(trail, self.folder, error="RuntimeError: no template", system="", readback={})
        report = fx.evaluate(bad, trail)
        self.assertIs(report["passed"], False)
        self.assertIn("built", failed(report))


    def test_the_record_is_checked_against_the_plan(self) -> None:
        """Each is a failed check: a compile Unreal did not finish (no error, but not up to date) or
        that compiled no script; an error reading the system back; a record of another kind, or a
        system named or placed otherwise; a mesh or an instance of another name (the renderer
        drawing the record's own is not enough); a VAT mask that draws nothing; a VAT emitter whose
        bounds are not fixed to the planned box."""
        vat, trail, flip = self.plans["VAT"], self.plans["TRAIL"], self.plans["FLIPBOOK"]
        bad = record(vat, self.folder)
        bad["readback"]["compile"]["status"] = "Dirty"
        self.assertEqual(failed(fx.evaluate(bad, vat)), ["compiled"])
        bad = record(vat, self.folder)
        bad["readback"]["compile"]["scripts"] = []
        self.assertEqual(failed(fx.evaluate(bad, vat)), ["compiled"])
        bad = record(trail, self.folder)
        bad["readback"]["errors"] = ["Emitter with ID 'x' not found"]
        self.assertEqual(failed(fx.evaluate(bad, trail)), ["readback"])
        bad = record(trail, self.folder, kind="FLIPBOOK")
        self.assertEqual(failed(fx.evaluate(bad, trail)), ["built"])
        bad = record(trail, self.folder, system="/Game/Fx/Slash/NS_Other.NS_Other")
        self.assertEqual(failed(fx.evaluate(bad, trail)), ["built"])
        bad = record(trail, self.folder, system="/Game/Elsewhere/NS_Slash.NS_Slash")
        self.assertEqual(failed(fx.evaluate(bad, trail)), ["built"])
        bad = record(vat, self.folder, mesh="/Game/Flag/Other.Other")
        bad["readback"]["emitters"][0]["renderers"][0]["properties"]["Meshes"][0]["mesh"]["refPath"] = bad["mesh"]
        self.assertEqual(failed(fx.evaluate(bad, vat)), ["mesh"])
        bad = record(flip, self.folder)
        bad["material"]["path"] = "/Game/Fx/Burst/MI_Other.MI_Other"
        bad["readback"]["emitters"][0]["renderers"][0]["properties"]["Material"]["refPath"] = bad["material"]["path"]
        self.assertEqual(failed(fx.evaluate(bad, flip)), ["material"])
        bad = record(flip, self.folder)
        bad["material"]["path"] = "/Game/Elsewhere/MI_Burst_Flipbook.MI_Burst_Flipbook"
        bad["readback"]["emitters"][0]["renderers"][0]["properties"]["Material"]["refPath"] = bad["material"]["path"]
        self.assertEqual(failed(fx.evaluate(bad, flip)), ["material"])
        bad = record(vat, self.folder)
        bad["shots"][1]["mask"] = str(square(self.folder / "no_mask.png", lit=False))
        self.assertEqual(failed(fx.evaluate(bad, vat)), ["mask.1"])
        bad["shots"][1]["mask"] = None
        self.assertEqual(failed(fx.evaluate(bad, vat)), ["mask.1"])
        properties = record(vat, self.folder)["readback"]["emitters"][0]["properties"]
        box = properties["FixedBounds"]
        for change in ({"CalculateBoundsMode": "Dynamic"}, {"FixedBounds": dict(box, isValid=False)},
                       {"FixedBounds": dict(box, max={"x": 60.0, "y": 30.0, "z": 100.0})}, {"FixedBounds": None}):
            with self.subTest(change=change):
                bad = record(vat, self.folder)
                bad["readback"]["emitters"][0]["properties"].update(change)
                self.assertEqual(failed(fx.evaluate(bad, vat)), ["bounds"])
        bad = record(vat, self.folder)
        del bad["readback"]["emitters"][0]["properties"]
        self.assertEqual(failed(fx.evaluate(bad, vat)), ["bounds"])


def no_build(_project: Path) -> None:
    """Stands in for building the plugin."""


def no_critic() -> None:
    """Stands in for asking the critic worker to unload."""


def no_network(*_args: object, **_kwargs: object) -> Any:
    """Stands in for every HTTP request: a test must never reach a critic worker running on this machine."""
    raise AssertionError("the test reached the network (a critic worker?)")


class BuildRunTest(unittest.TestCase):
    def test_build_refuses_before_unreal_starts(self) -> None:
        folder = scratch(self)
        trail = trail_file(folder)
        started = AssertionError("Unreal started")  # each refusal must come before any Unreal-side step
        with (mock.patch.object(gym, "_unload_critic", side_effect=started),
              mock.patch.object(ue, "make_project", side_effect=started),
              mock.patch.object(gym, "_build", side_effect=started),
              mock.patch.object(ue, "run_script", side_effect=started)):
            for kwargs, error, words in (({"kind": "SMOKE"}, ValueError, "kind"), ({"project": 5}, TypeError, "project"),
                                         ({"out": 5}, TypeError, "out"), ({"lighting": "noon"}, ValueError, "noon"),
                                         ({"lighting": "toon_day"}, ValueError, "toon rig"),
                                         ({"name": "a b"}, ValueError, "name"),
                                         ({"out": trail}, ValueError, "out: .* is a file"),
                                         ({"out": trail / "fx"}, ValueError, "out: .* is a file")):
                with self.subTest(words=words), self.assertRaisesRegex(error, words):
                    _ = fx.build(str(kwargs.pop("kind", "TRAIL")), str(trail), **kwargs)  # pyright: ignore[reportArgumentType]

    def test_build_checks_the_open_file_before_unreal_starts(self) -> None:
        """Inside Blender, a VAT whose mesh the open file lacks is refused before Unreal starts;
        and the out folder is only made once Unreal has written its record."""
        folder = scratch(self)
        path = vat_export(folder)
        started = AssertionError("Unreal started")
        with (mock.patch.object(gym, "_unload_critic", side_effect=started),
              mock.patch.object(ue, "make_project", side_effect=started),
              mock.patch.object(ue, "run_script", side_effect=started),
              mock.patch.object(fx, "_in_blender", lambda: True),
              mock.patch.object(fx, "_vat_mesh", side_effect=RuntimeError("the open file lacks the VAT mesh")),
              self.assertRaisesRegex(RuntimeError, "lacks the VAT mesh")):
            _ = fx.build("VAT", str(path), out=folder / "fresh")
        self.assertFalse((folder / "fresh").exists())

        def nothing(_project: Path, _script: Path, **_kwargs: Any) -> ue.UERun:
            return ue.UERun(1, folder / "editor.log", ["it crashed"], [], 1.0)

        with mock.patch.dict(os.environ, {"BLENDER_AGENT_LABELS": str(folder / "labels")}), \
                mock.patch.object(ue, "run_script", nothing), mock.patch.object(ue, "make_project", any_project), \
                mock.patch.object(gym, "_build", no_build), mock.patch.object(gym, "_unload_critic", no_critic), \
                self.assertRaisesRegex(RuntimeError, "wrote nothing back"):
            _ = fx.build("TRAIL", str(trail_file(folder / "trail")), out=folder / "fresh")
        self.assertFalse((folder / "fresh").exists())

    def test_build_runs_unreal_once_under_the_gpu_lock(self) -> None:
        """``build`` runs ``fx_ue.py`` once, with a renderer, holding the GPU, on the plan; moves
        its shots into ``out``, writes ``fx.json`` there and returns the verdict."""
        folder = scratch(self)
        path = trail_file(folder)
        planned = fx.plan("TRAIL", str(path))
        calls: list[dict[str, Any]] = []

        def fake_run(project: Path, script: Path, **kwargs: Any) -> ue.UERun:
            args = dict(kwargs["args"])
            calls.append({"project": project, "script": script, "holder": gpu.holder(),
                          "spec": json.loads(Path(args["spec"]).read_text(encoding="utf-8")), **kwargs})
            made = record(planned, Path(args["shots"]))
            _ = Path(args["out"]).write_text(json.dumps(made), encoding="utf-8")
            return ue.UERun(0, folder / "editor.log", [], [], 1.0)

        def fake_project(path: Path, *, plugins: tuple[str, ...] = ()) -> Path:
            self.assertEqual(plugins, ("BlenderAgentRuntime",))
            return Path(path) / "Project.uproject"

        with mock.patch.dict(os.environ, {"BLENDER_AGENT_LABELS": str(folder / "labels")}), \
                mock.patch.object(ue, "run_script", fake_run), mock.patch.object(ue, "make_project", fake_project), \
                mock.patch.object(gym, "_build", no_build), mock.patch.object(gym, "_unload_critic", no_critic), \
                mock.patch.object(urllib.request.OpenerDirector, "open", no_network):
            found = fx.build("TRAIL", str(path), project=folder / "Project")
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["script"].name, "fx_ue.py")
        self.assertIs(calls[0]["render"], True)
        self.assertEqual(calls[0]["cvars"], gym.CVARS)
        self.assertEqual(cast(dict[str, Any], calls[0]["holder"])["owner"], "unreal")
        self.assertEqual(calls[0]["spec"]["edits"], planned["edits"])
        self.assertIs(found["passed"], True)
        out = folder / "fx" / "Slash"
        self.assertEqual(found["path"], str(out / fx.FX_FILE))
        self.assertEqual(found["system"], "/Game/Fx/Slash/NS_Slash.NS_Slash")
        self.assertEqual([Path(shot["lit"]).parent for shot in found["shots"]], [out] * 3)
        self.assertTrue(all(Path(shot["lit"]).is_file() for shot in found["shots"]))
        written = json.loads((out / fx.FX_FILE).read_text(encoding="utf-8"))
        self.assertEqual((written["format"], written["kind"]), (fx.FX_FORMAT, "TRAIL"))
        self.assertEqual(written["checks"], found["checks"])
        self.assertIsNone(found["silhouettes"])  # a trail has none to compare

    def test_vat_silhouettes_judged_inside_blender(self) -> None:
        """A VAT built inside Blender has its masks compared with Blender's drawing of
        ``decode_vat``'s positions at each frame: each IoU at least ``VAT_IOU``."""
        folder = scratch(self)
        path = vat_export(folder)
        planned = fx.plan("VAT", str(path))

        def fake_run(_project: Path, _script: Path, **kwargs: Any) -> ue.UERun:
            args = dict(kwargs["args"])
            _ = Path(args["out"]).write_text(json.dumps(record(planned, Path(args["shots"]))), encoding="utf-8")
            return ue.UERun(0, folder / "editor.log", [], [], 1.0)

        def vat_mesh(_manifest: object) -> str:
            return "the VAT mesh"

        size = 64
        good = np.zeros((size, size), dtype=np.bool_)
        good[size // 4:3 * size // 4, size // 4:3 * size // 4] = True
        off = np.roll(good, size // 4, axis=1)
        drawn: list[list[npt.NDArray[np.bool_]]] = [[good, good, good], [good, off, good]]

        def fake_drawings(_manifest: object, frames: list[int], _planned: object) -> list[npt.NDArray[np.bool_]]:
            self.assertEqual(frames, planned["frames"])
            return drawn.pop(0)

        with mock.patch.dict(os.environ, {"BLENDER_AGENT_LABELS": str(folder / "labels")}), \
                mock.patch.object(ue, "run_script", fake_run), \
                mock.patch.object(ue, "make_project", any_project), \
                mock.patch.object(gym, "_build", no_build), mock.patch.object(gym, "_unload_critic", no_critic), \
                mock.patch.object(fx, "_vat_drawings", fake_drawings), mock.patch.object(fx, "_in_blender", lambda: True), \
                mock.patch.object(fx, "_vat_mesh", vat_mesh):
            found = fx.build("VAT", str(path), project=folder / "Project")
            self.assertIs(found["passed"], True)
            self.assertEqual([entry["iou"] for entry in found["silhouettes"]], [1.0, 1.0, 1.0])
            self.assertEqual([entry["frame"] for entry in found["silhouettes"]], planned["frames"])
            again = fx.build("VAT", str(path), project=folder / "Project")
        self.assertIs(again["passed"], False)
        self.assertEqual(failed(again), ["silhouette.1"])
        self.assertLess(again["silhouettes"][1]["iou"], fx.VAT_IOU)


def fx_ue_with(fake: Any) -> types.SimpleNamespace:
    """``fx_ue.py``'s functions and classes, defined with ``fake`` as its ``unreal``."""
    path = Path(__file__).resolve().parent / "fx_ue.py"
    source = path.read_text(encoding="utf-8")
    namespace: dict[str, Any] = {"__name__": "fx_ue", "__file__": str(path)}
    with mock.patch.dict(sys.modules, {"unreal": fake}):
        exec(compile(source[:source.index('\n_out = argument("out")')], str(path), "exec"), namespace)  # noqa: S102 (this checkout's fx_ue.py)
    return types.SimpleNamespace(**namespace)


class ShotsTest(unittest.TestCase):
    def test_shots_pose_the_system_during_the_wait(self) -> None:
        """``Shots`` poses the system once as it starts, so Niagara precaches the system's pipeline
        states while the shaders compile: a component whose PSOs still compile gets no scene proxy
        and draws nothing. Nothing else happens in the wait; the first shot poses afresh."""
        posed: list[float] = []
        shot: list[str] = []

        def keep_alive(_alive: bool) -> None:
            pass

        def on_tick(_tick: object) -> str:
            return "handle"

        def screenshot(_width: int, _height: int, file: str, _lens: object, *, delay: float) -> None:
            self.assertGreater(delay, 0.0)
            shot.append(Path(file).name)

        fake: Any = types.ModuleType("unreal")
        fake.EditorPythonScripting = types.SimpleNamespace(set_keep_python_script_alive=keep_alive)
        fake.register_slate_post_tick_callback = on_tick
        fake.AutomationLibrary = types.SimpleNamespace(take_high_res_screenshot=screenshot)
        fx_ue = fx_ue_with(fake)
        clock = [100.0]
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(fx_ue.time, "monotonic", lambda: clock[0]):
            shots = fx_ue.Shots(posed.append, "lens", [0.05, 0.15], None, {}, folder, 64, 90.0,
                                str(Path(folder) / "fx.json"))
            self.assertEqual(posed, [0.05])
            shots.step()
            self.assertEqual((posed, shot), ([0.05], []))
            clock[0] = 190.0
            shots.step()
        self.assertEqual(posed, [0.05, 0.05])
        self.assertEqual(shot, ["lit_00.png"])


def editor(calls: list[tuple[str, object]]) -> Any:
    """A stand-in ``unreal`` recording, in ``calls``, the editor kept alive or let quit, ticks
    registered and unregistered, messages and garbage collections."""
    fake: Any = types.ModuleType("unreal")

    def keep_alive(alive: bool) -> None:
        calls.append(("alive", alive))

    def on_tick(_tick: object) -> str:
        calls.append(("register", None))
        return "handle"

    def off_tick(handle: object) -> None:
        calls.append(("unregister", handle))

    def collect() -> None:
        calls.append(("gc", None))

    fake.EditorPythonScripting = types.SimpleNamespace(set_keep_python_script_alive=keep_alive)
    fake.register_slate_post_tick_callback = on_tick
    fake.unregister_slate_post_tick_callback = off_tick
    fake.SystemLibrary = types.SimpleNamespace(collect_garbage=collect)
    def logger(kind: str) -> Callable[[object], None]:
        def log(text: object) -> None:
            calls.append((kind, text))

        return log

    fake.log, fake.log_warning, fake.log_error = logger("log"), logger("warning"), logger("error")
    fake.NiagaraSystem = type("NiagaraSystem", (), {})
    fake.StaticMesh = type("StaticMesh", (), {})
    return fake


def returning(value: object) -> Callable[..., object]:
    """A stand-in for a function of any arguments returning ``value``."""

    def call(*_args: object, **_kwargs: object) -> object:
        return value

    return call


class FxUeTest(unittest.TestCase):
    """``fx_ue.py``'s steps on editor ticks, with a stand-in ``unreal``."""

    folder: Path

    @override
    def setUp(self) -> None:
        self.folder = scratch(self)

    def test_ending_lets_the_editor_quit_whatever_raises(self) -> None:
        """``Afresh.end`` and ``Shots.done`` let the editor quit, and unregister their tick, even
        when writing the record, unregistering or restoring the mask raises; a tick after the end
        does nothing."""
        calls: list[tuple[str, object]] = []
        fake = editor(calls)

        def refuse(handle: object) -> None:
            calls.append(("unregister", handle))
            raise RuntimeError("no such tick")

        fake.unregister_slate_post_tick_callback = refuse
        fake.EditorAssetLibrary = types.SimpleNamespace(does_asset_exist=returning(False))
        fx_ue = fx_ue_with(fake)
        unwritable = str(self.folder / "missing" / "fx.json")  # its folder is missing: writing raises
        afresh = fx_ue.Afresh({"system": "NS_X"}, "/Game/Fx/X", {}, None, {"system": "", "error": ""}, unwritable)
        with self.assertRaises((OSError, RuntimeError)):
            afresh.end("RuntimeError: boom")
        self.assertIn(("unregister", "handle"), calls)
        self.assertEqual(calls[-1], ("alive", False))
        done = len(calls)
        afresh.tick(0.0)
        self.assertEqual(len(calls), done)

        def no_mask(*_args: object) -> None:
            raise RuntimeError("no Mask parameter")

        calls.clear()
        fake.unregister_slate_post_tick_callback = editor(calls).unregister_slate_post_tick_callback
        fake.MaterialEditingLibrary = types.SimpleNamespace(set_material_instance_scalar_parameter_value=no_mask,
                                                            update_material_instance=no_mask)
        out = self.folder / "fx.json"
        shots = fx_ue.Shots(returning(None), "lens", [], "instance", {"system": "S", "error": ""}, self.folder, 64,
                            0.0, str(out))
        shots.masking = True
        with self.assertRaisesRegex(RuntimeError, "no Mask"):
            shots.done("")
        self.assertEqual(json.loads(out.read_text(encoding="utf-8"))["system"], "S")  # the record written
        self.assertIn(("unregister", "handle"), calls)
        self.assertEqual(calls[-1], ("alive", False))
        done = len(calls)
        shots.tick(0.0)
        self.assertEqual(len(calls), done)

    def afresh(self, fake: Any, made: list[str]) -> Any:
        """``fx_ue.py`` on ``fake``, its ``make_system`` recording the folder it makes in."""
        fx_ue = fx_ue_with(fake)

        def make_system(_spec: object, folder: str, _tokens: object) -> tuple[dict[str, Any], None]:
            made.append(folder)
            return {"system": "", "error": "stopped here"}, None

        fx_ue.Afresh.step.__globals__["make_system"] = make_system
        return fx_ue

    def test_a_retry_collects_garbage_before_looking_again(self) -> None:
        """Unreal may hold a deleted system until garbage is collected again: a retry collects it
        before looking, so the system is made then, not loaded and deleted again until the timeout."""
        calls: list[tuple[str, object]] = []
        fake = editor(calls)
        system = fake.NiagaraSystem()
        state = {"exists": True, "held": True}

        def collect() -> None:
            calls.append(("gc", None))
            if sum(1 for call in calls if call[0] == "gc") >= 2:
                state["held"] = False  # let go of at the second collection

        def delete(path: str) -> bool:
            calls.append(("delete", path))
            state["exists"] = False
            return True

        def load(path: str) -> object:
            calls.append(("load", path))
            return system

        def exists(_path: str) -> bool:
            return state["exists"]

        def held(_outer: object, _name: str) -> object:
            return system if state["held"] else None

        fake.SystemLibrary = types.SimpleNamespace(collect_garbage=collect)
        fake.EditorAssetLibrary = types.SimpleNamespace(does_asset_exist=exists, delete_asset=delete)
        fake.load_asset = load
        fake.find_object = held
        made: list[str] = []
        fx_ue = self.afresh(fake, made)
        clock = [100.0]
        with mock.patch.object(fx_ue.time, "monotonic", lambda: clock[0]):
            afresh = fx_ue.Afresh({"system": "NS_X"}, "/Game/Fx/X", {}, None, {"system": "", "error": ""},
                                  str(self.folder / "fx.json"))
            clock[0] += fx_ue.FREE_DELAY
            afresh.tick(0.0)  # deleted, collected once: still held
            self.assertEqual(made, [])
            clock[0] += fx_ue.FREE_RETRY
            afresh.tick(0.0)  # collected again before looking: let go of, made
        self.assertEqual(made, ["/Game/Fx/X"])
        self.assertEqual([call for call in calls if call[0] == "load"], [("load", "/Game/Fx/X/NS_X")])

    def test_no_last_system_is_made_at_once(self) -> None:
        """With no last ``NS_<name>`` to let go of, nothing waits ``FREE_DELAY``: the first tick makes it."""
        calls: list[tuple[str, object]] = []
        fake = editor(calls)
        fake.EditorAssetLibrary = types.SimpleNamespace(does_asset_exist=returning(False))
        fake.find_object = returning(None)
        made: list[str] = []
        fx_ue = self.afresh(fake, made)
        with mock.patch.object(fx_ue.time, "monotonic", lambda: 100.0):
            afresh = fx_ue.Afresh({"system": "NS_X"}, "/Game/Fx/X", {}, None, {"system": "", "error": ""},
                                  str(self.folder / "fx.json"))
            afresh.tick(0.0)
        self.assertEqual(made, ["/Game/Fx/X"])

    def test_the_vat_mesh_is_found_by_name(self) -> None:
        """The import's static mesh by the name the plan gives it, not the folder's first one."""
        fake = editor([])
        meshes = {"/Game/Flag/Another": fake.StaticMesh(), "/Game/Flag/Flag_VAT": fake.StaticMesh()}
        def exists(path: str) -> bool:
            return path in meshes

        def load(path: str) -> object:
            return meshes[path.split(".")[0]]

        fake.EditorAssetLibrary = types.SimpleNamespace(does_asset_exist=exists, list_assets=returning(list(meshes)))
        fake.load_asset = load
        fx_ue = fx_ue_with(fake)
        self.assertIs(fx_ue.find_mesh("/Game/Flag", "Flag_VAT"), meshes["/Game/Flag/Flag_VAT"])
        with self.assertRaisesRegex(RuntimeError, "no StaticMesh Missing in /Game/Flag"):
            _ = fx_ue.find_mesh("/Game/Flag", "Missing")

    def test_the_hdr_fallback_is_logged(self) -> None:
        """A VAT texture's compression: full float where Unreal has it, else half float, said in the log."""
        calls: list[tuple[str, object]] = []
        fake = editor(calls)
        fake.TextureCompressionSettings = types.SimpleNamespace(TC_HDR="half", TC_HDR_F32="full")
        fx_ue = fx_ue_with(fake)
        self.assertEqual(fx_ue.hdr_compression(), "full")
        self.assertEqual([call for call in calls if call[0] == "warning"], [])
        fake.TextureCompressionSettings = types.SimpleNamespace(TC_HDR="half")
        self.assertEqual(fx_ue.hdr_compression(), "half")
        warnings = [str(call[1]) for call in calls if call[0] == "warning"]
        self.assertEqual(len(warnings), 1)
        self.assertIn("TC_HDR_F32", warnings[0])

    def test_poser_seeks_in_the_plans_steps(self) -> None:
        """``Poser`` advances a system to an age in the plan's ``seek`` steps."""
        advanced: list[tuple[float, float]] = []

        def advance(age: float, step: float) -> None:
            advanced.append((age, step))

        def nothing(*_args: object) -> None:
            pass

        component = types.SimpleNamespace(set_age_update_mode=nothing, activate=nothing, set_paused=nothing,
                                          advance_simulation_by_time=advance)

        def component_of(_class: object) -> object:
            return component

        actor = types.SimpleNamespace(get_component_by_class=component_of)

        def spawn(_system: object, _at: object) -> object:
            return actor

        actors = types.SimpleNamespace(spawn_actor_from_object=spawn, destroy_actor=nothing)

        def subsystem(_class: object) -> object:
            return actors

        def vector(x: float, y: float, z: float) -> tuple[float, float, float]:
            return (x, y, z)

        fake = editor([])
        fake.get_editor_subsystem = subsystem
        fake.EditorActorSubsystem = fake.NiagaraComponent = object
        fake.Vector = vector
        fake.NiagaraAgeUpdateMode = types.SimpleNamespace(TICK_DELTA_TIME="tick")
        fx_ue = fx_ue_with(fake)
        pose = fx_ue.Poser("system", 1.0 / 480.0)
        pose(0.5)
        self.assertEqual(advanced, [(0.5, 1.0 / 480.0)])


if __name__ == "__main__":
    unittest.main()
