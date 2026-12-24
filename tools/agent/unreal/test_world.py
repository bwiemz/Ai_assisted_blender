# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later
# pyright: reportUninitializedInstanceVariable=false

"""
World Partition levels in Unreal (``world.py``): what ``plan`` makes of a heightmap, masks, a
layout and asset exports, the verdict from a fixture readback, and the run's shape with Unreal
stubbed, with no Unreal or Blender::

    python3 tools/agent/unreal/test_world.py
"""

import copy
import json
import os
import shutil
import struct
import sys
import tempfile
import time
import types
import unittest
import urllib.request
import zlib
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, cast, override
from unittest import mock

import numpy as np
import numpy.typing as npt

sys.path.insert(0, str(Path(__file__).resolve().parent))

import gym
import ue
import world
from agent_labels import gpu  # gym puts scripts/modules on the path

#: The fixture terrain: 640 x 440 m, heights 2 to 12 m.
EXTENT = (640.0, 440.0)
LOW, HIGH = 2.0, 12.0


def scratch(test: unittest.TestCase) -> Path:
    """A folder removed when ``test`` ends."""
    folder = Path(tempfile.mkdtemp(prefix="agent_world_test_"))
    test.addCleanup(shutil.rmtree, folder, True)
    return folder


def png(path: Path, pixels: npt.NDArray[Any], *, depth: int = 8, colour: int = 0) -> Path:
    """``pixels`` (H x W, or H x W x 3 for colour type 2) as a PNG of ``depth`` bits, rows top first."""
    height, width = pixels.shape[:2]
    big = pixels.astype(">u2") if depth == 16 else pixels.astype(np.uint8)
    rows = b"".join(b"\x00" + big[y].tobytes() for y in range(height))

    def chunk(tag: bytes, body: bytes) -> bytes:
        return struct.pack(">I", len(body)) + tag + body + struct.pack(">I", zlib.crc32(tag + body) & 0xFFFFFFFF)

    header = struct.pack(">IIBBBBB", width, height, depth, colour, 0, 0, 0)
    _ = path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(rows))
                         + chunk(b"IEND", b""))
    return path


def heightmap(folder: Path, size: tuple[int, int] = (505, 505), *, name: str = "district", depth: int = 16,
              **changes: Any) -> Path:
    """A UE5 heightmap and its sidecar, as ``agent.terrain.export_heightmap`` writes them; ``changes``
    replace the sidecar's entries."""
    width, height = size
    folder.mkdir(parents=True, exist_ok=True)
    image = png(folder / f"{name}.png", np.zeros((height, width), dtype=np.uint16), depth=depth)
    cell = (EXTENT[0] / (width - 1), EXTENT[1] / (height - 1))
    scale_z = (HIGH - LOW) * 100.0 / 512.0 * 65536.0 / 65535.0
    sidecar: dict[str, Any] = {
        "generator": "BlenderAgent", "engine": "UE5", "file": image.name, "format": "PNG16", "width": width,
        "height": height, "rows": "north first", "height_min_m": LOW, "height_max_m": HIGH, "cell_size_m": list(cell),
        "extent_m": list(EXTENT),
        "ue": {"scale": [cell[0] * 100.0, cell[1] * 100.0, scale_z],
               "location": [-EXTENT[0] * 50.0, -EXTENT[1] * 50.0, LOW * 100.0 + 32768.0 * scale_z / 128.0],
               "z_formula": "z_cm = location_z + (level - 32768) * scale_z / 128"}}
    sidecar.update(changes)
    path = folder / f"{name}.json"
    _ = path.write_text(json.dumps(sidecar), encoding="utf-8")
    return path


def mask(path: Path, size: tuple[int, int], fraction: float, **kwargs: Any) -> Path:
    """An 8-bit greyscale mask, 255 over the first ``fraction`` of its columns, 0 elsewhere."""
    width, height = size
    pixels = np.zeros((height, width), dtype=np.uint16 if kwargs.get("depth") == 16 else np.uint8)
    pixels[:, :round(width * fraction)] = 65535 if kwargs.get("depth") == 16 else 255
    if kwargs.get("colour") == 2:
        pixels = np.stack([pixels] * 3, axis=-1)
    return png(path, pixels, **kwargs)


def placement(asset: str, cell: tuple[int, int], x: float) -> dict[str, Any]:
    return {"asset": asset, "cell": list(cell),
            "transform": {"location": [x, 100.0, 250.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0]}}


def layout(folder: Path, placements: Sequence[object] | None = None, **changes: Any) -> Path:
    """An ``AGENT_LAYOUT`` file, as ``agent.export.export_layout`` writes it for UE5: three lamps
    (two in cell 0, 0), a house in cell 0, 0 and a shed in cell 1, 0 by default."""
    placed = list(placements) if placements is not None else [
        placement("Lamp", (0, 0), 100.0), placement("Lamp", (0, 0), 900.0), placement("House", (0, 0), 5000.0),
        placement("Lamp", (1, 0), 13000.0), placement("Shed", (1, 0), 14000.0)]
    # Malformed placements (for refusals) are written as given, counted in no asset and no cell.
    whole = [cast(dict[str, Any], item) for item in placed if isinstance(item, dict)]
    assets: dict[str, int] = {}
    for item in whole:
        if isinstance(item.get("asset"), str):
            assets[item["asset"]] = assets.get(item["asset"], 0) + 1
    cells = sorted({tuple(item["cell"]) for item in whole if len(item.get("cell", ())) == 2})
    data: dict[str, Any] = {
        "format": "AGENT_LAYOUT", "target": "UE5", "units": {"per_meter": 100.0}, "cell_size": 128.0,
        "assets": assets, "placements": placed,
        "cells": [{"cell": list(c), "origin": [c[0] * 12800.0, -c[1] * 12800.0, 0.0]} for c in cells],
        "skipped": [], "content": {asset: f"/Game/{asset}/SM_{asset}" for asset in assets}}
    data.update(changes)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "block_layout.json"
    _ = path.write_text(json.dumps(data), encoding="utf-8")
    return path


def asset(folder: Path, name: str, **changes: Any) -> Path:
    """A UE5 static mesh export's manifest and its import script, as ``export_asset`` writes them."""
    home = folder / name
    home.mkdir(parents=True, exist_ok=True)
    _ = (home / f"import_{name}.py").write_text("# imports the mesh\n", encoding="utf-8")
    manifest: dict[str, Any] = {"format": "agent.export/1", "target": "UE5", "name": name, "kind": "static",
                                "script": f"import_{name}.py", "files": []}
    manifest.update(changes)
    path = home / "manifest.json"
    _ = path.write_text(json.dumps(manifest), encoding="utf-8")
    return path


def turned(rotation: Sequence[float], axis: Sequence[float], degrees: float) -> list[float]:
    """``rotation`` (a quaternion, x, y, z, w) turned further by ``degrees`` about ``axis`` (world)."""
    half = np.radians(degrees) / 2.0
    ax, ay, az = np.asarray(axis, dtype=np.float64) / np.linalg.norm(axis) * np.sin(half)
    aw = np.cos(half)
    bx, by, bz, bw = rotation
    return [float(aw * bx + ax * bw + ay * bz - az * by), float(aw * by - ax * bz + ay * bw + az * bx),
            float(aw * bz + ax * by - ay * bx + az * bw), float(aw * bw - ax * bx - ay * by - az * bz)]


def arc(start: Sequence[float], end: Sequence[float]) -> list[float]:
    """The shortest turn taking the direction ``start`` to the direction ``end``, as (x, y, z, w)."""
    a = np.asarray(start, dtype=np.float64) / np.linalg.norm(start)
    b = np.asarray(end, dtype=np.float64) / np.linalg.norm(end)
    if float(a @ b) < -1.0 + 1e-12:  # opposite: half a turn about any axis across them
        across = np.cross(a, (0.0, 0.0, 1.0) if abs(a[2]) < 0.9 else (1.0, 0.0, 0.0))
        return [*(across / np.linalg.norm(across)).tolist(), 0.0]
    quaternion = np.array([*np.cross(a, b), 1.0 + float(a @ b)])
    return (quaternion / np.linalg.norm(quaternion)).tolist()


def read_back(instance: dict[str, Any]) -> dict[str, Any]:
    """An instance as Unreal reads it back, where its plan puts it: a marker planned by an axis
    turned by the shortest turn taking X (``x_axis``) or Z (``z_axis``) along it."""
    if "x_axis" in instance:
        rotation = arc((1.0, 0.0, 0.0), instance["x_axis"])
    elif "z_axis" in instance:
        rotation = arc((0.0, 0.0, 1.0), instance["z_axis"])
    else:
        rotation = list(instance["rotation"])
    return {"location": list(instance["location"]), "rotation": rotation, "scale": list(instance["scale"])}


def still(item: dict[str, Any]) -> dict[str, Any]:
    """``item`` (a placement) with a zero quaternion for its rotation, which is no rotation."""
    return {**item, "transform": {**item["transform"], "rotation": [0.0, 0.0, 0.0, 0.0]}}


def box(locations: Sequence[Sequence[float]], margin: float = 50.0) -> dict[str, list[float]]:
    """The box around ``locations``, ``margin`` beyond them."""
    found = np.asarray(locations, dtype=np.float64)
    return {"min": (found.min(axis=0) - margin).tolist(), "max": (found.max(axis=0) + margin).tolist()}


def full_plan(folder: Path) -> dict[str, Any]:
    """A plan with every part: a 505 heightmap, two masks (one to resample), the default layout and
    its three assets."""
    masks = {"slope": mask(folder / "slope.png", (505, 505), 0.5), "flow": mask(folder / "flow.png", (321, 221), 0.25)}
    assets = [asset(folder / "assets", name) for name in ("House", "Lamp", "Shed")]
    return world.plan(heightmap(folder), layout=layout(folder), masks=masks, assets=assets, name="District")


def record(planned: dict[str, Any]) -> dict[str, Any]:
    """What ``world_ue.py`` and the HLOD build would give back for ``planned`` done right."""
    land = planned["landscape"]
    low = [land["centre"][0] - land["extent_cm"][0] / 2.0, land["centre"][1] - land["extent_cm"][1] / 2.0, 0.0]
    high = [low[0] + land["extent_cm"][0], low[1] + land["extent_cm"][1], 1000.0]
    layers = {layer["name"]: {"info": True, "mean": layer["mean"]} for layer in planned["layers"]}
    placements = [{"label": actor["label"], "hlod_layer": actor["layer_path"],
                   "meshes": {path: len(moved) for path, moved in actor["meshes"].items()},
                   "transforms": {path: [read_back(item) for item in moved] for path, moved in actor["meshes"].items()},
                   "bounds": box([item["location"] for moved in actor["meshes"].values() for item in moved]),
                   "mobility": ["STATIC"]}
                  for actor in planned["actors"]]
    paths = [layer["path"] for layer in planned["hlod_layers"]]
    setups: dict[str, Any] = {"ok": True, "errors": [], "hash": "WorldPartitionRuntimeHashSet",
              "partitions": [{"name": "MainGrid", "setups": [{"name": "HLOD0", "layers": paths},
                                                             {"name": "None", "layers": []}]}]}
    # An HLOD actor per layer around its layer's placements: one merged mesh, or an instance each.
    hlods = [{"label": f"{layer['name']}/District_MainGrid_L0_X0_Y0_Z0", "folder": f"HLOD/{layer['name']}",
              "bounds": box([item["location"] for actor in planned["actors"] if actor["layer_path"] == layer["path"]
                             for moved in actor["meshes"].values() for item in moved], 60.0),
              "loaded": True, "meshes": 1,
              "instances": sum(len(moved) for actor in planned["actors"] if actor["layer_path"] == layer["path"]
                               for moved in actor["meshes"].values()) if layer["type"] == "INSTANCING" else 1}
             for layer in planned["hlod_layers"]]
    return {"made": {"map": planned["map"], "errors": [], "setups": setups, "imported": len(planned["assets"])},
            "hlods": {"returncode": 0, "errors": [], "seconds": 200.0},
            "read": {"errors": [], "partitioned": True,
                     "landscape": {"resolution": list(land["resolution"]), "bounds": {"min": low, "max": high},
                                   "heights": {"min": land["heights_cm"][0], "max": land["heights_cm"][1]},
                                   "layers": layers},
                     "placements": placements, "setups": setups, "hlod_actors": hlods}}


def failed(report: dict[str, Any]) -> list[str]:
    return [check["name"] for check in report["checks"] if not check["passed"]]


class PlanTest(unittest.TestCase):
    def test_landscape_from_the_sidecar(self) -> None:
        """The landscape takes the sidecar's scale; its centre is the location's corner plus half its
        extent, at the location's z (the height stored as 32768); 505 is 8 components of 63 quads."""
        folder = scratch(self)
        planned = world.plan(heightmap(folder), name="District")
        self.assertEqual((planned["name"], planned["map"], planned["folder"]),
                         ("District", "/Game/World/District/District", "/Game/World/District"))
        self.assertEqual(planned["template"], world.TEMPLATE)
        land = planned["landscape"]
        self.assertEqual(land["resolution"], [505, 505])
        self.assertEqual((land["components"], land["sections"], land["quads"]), ([8, 8], 1, 63))
        self.assertEqual(land["grid"], world.PROXY_GRID)
        sidecar = json.loads((folder / "district.json").read_text(encoding="utf-8"))
        self.assertEqual(land["scale"], sidecar["ue"]["scale"])
        self.assertTrue(np.allclose(land["centre"], [0.0, 0.0, sidecar["ue"]["location"][2]]))
        self.assertTrue(np.allclose(land["extent_cm"], [64000.0, 44000.0]))
        self.assertTrue(np.allclose(land["heights_cm"], [200.0, 1200.0]))
        self.assertEqual(Path(land["file"]), folder / "district.png")
        self.assertEqual((planned["layers"], planned["actors"], planned["assets"], planned["placements"]), ([], [], [], 0))

    def test_landscape_layouts_by_size(self) -> None:
        """Each side is a whole number of components (1 to 16) of the same sections and quads."""
        for size, components, sections in (((1009, 505), [16, 8], 1), ((2017, 2017), [16, 16], 2)):
            with self.subTest(size=size):
                planned = world.plan(heightmap(scratch(self), size))
                land = planned["landscape"]
                self.assertEqual((land["components"], land["sections"], land["quads"]), (components, sections, 63))
                self.assertEqual(land["resolution"], list(size))

    def test_default_name_is_the_heightmaps(self) -> None:
        planned = world.plan(heightmap(scratch(self), name="hill-side 2"))
        self.assertEqual(planned["name"], "hill_side_2")

    def test_layers_from_masks(self) -> None:
        """Each mask paints a target layer of its name with its own layer info; one not the
        landscape's size is resampled. Its mean weight is kept to check against."""
        folder = scratch(self)
        planned = full_plan(folder)
        self.assertEqual([layer["name"] for layer in planned["layers"]], ["flow", "slope"])
        flow, slope = planned["layers"]
        self.assertEqual((flow["resample"], slope["resample"]), (True, False))
        self.assertEqual(Path(slope["file"]), folder / "slope.png")
        self.assertAlmostEqual(slope["mean"], 252 / 505, places=6)
        self.assertAlmostEqual(flow["mean"], 80 / 321, places=6)
        self.assertEqual(slope["info"], "/Game/World/District/slope_LayerInfo")

    def test_placements_by_cell_and_hlod_layer(self) -> None:
        """An asset placed more than once goes to the instancing layer, one placed once to the
        merged mesh layer; each cell gets an actor per layer, at its corner, holding each asset's
        instances."""
        planned = full_plan(scratch(self))
        self.assertEqual(planned["hlod_layers"], [
            {"name": "HL_Instanced", "type": "INSTANCING", "path": "/Game/World/District/HL_Instanced.HL_Instanced"},
            {"name": "HL_Merged", "type": "MESH_MERGE", "path": "/Game/World/District/HL_Merged.HL_Merged"}])
        actors = {actor["label"]: actor for actor in planned["actors"]}
        self.assertEqual(sorted(actors), ["District_0_0_Instanced", "District_0_0_Merged", "District_1_0_Instanced",
                                          "District_1_0_Merged"])
        both = actors["District_0_0_Instanced"]
        self.assertEqual((both["hlod_layer"], both["layer_path"], both["cell"], both["origin"]),
                         ("HL_Instanced", "/Game/World/District/HL_Instanced.HL_Instanced", [0, 0], [0.0, 0.0, 0.0]))
        self.assertEqual({path: len(moved) for path, moved in both["meshes"].items()}, {"/Game/Lamp/SM_Lamp": 2})
        self.assertEqual(list(actors["District_0_0_Merged"]["meshes"]), ["/Game/House/SM_House"])
        self.assertEqual(actors["District_1_0_Merged"]["origin"], [12800.0, -0.0, 0.0])
        self.assertEqual(both["meshes"]["/Game/Lamp/SM_Lamp"][1]["location"], [900.0, 100.0, 250.0])
        self.assertEqual(planned["placements"], 5)
        self.assertEqual(planned["by_mesh"], {"/Game/House/SM_House": 1, "/Game/Lamp/SM_Lamp": 3,
                                              "/Game/Shed/SM_Shed": 1})
        self.assertEqual([Path(item["script"]).name for item in planned["assets"]],
                         ["import_House.py", "import_Lamp.py", "import_Shed.py"])

    def test_rotations_normalised(self) -> None:
        """A placement's rotation is planned normalised, as the Agent JSON node and Unreal take it."""
        folder = scratch(self)
        lamp = placement("Lamp", (0, 0), 100.0)
        lamp["transform"]["rotation"] = [0.0, 0.0, 3.0, 4.0]
        planned = world.plan(heightmap(folder), layout=layout(folder, [lamp]))
        moved = planned["actors"][0]["meshes"]["/Game/Lamp/SM_Lamp"][0]
        np.testing.assert_allclose(moved["rotation"], [0.0, 0.0, 0.6, 0.8])

    def test_many_placements_in_one_pass(self) -> None:
        """Planning counts each asset's placements in one pass: 50000 placements of seven assets in
        well under the seconds a scan per placement takes (D102)."""
        folder = scratch(self)
        placed = [placement(f"Asset{index % 7}", (0, 0), float(index)) for index in range(50000)]
        lay, land = layout(folder, placed), heightmap(folder)
        started = time.perf_counter()
        planned = world.plan(land, layout=lay)
        self.assertLess(time.perf_counter() - started, 3.0)
        self.assertEqual(planned["placements"], 50000)

    def test_own_hlod_layer_names(self) -> None:
        folder = scratch(self)
        planned = world.plan(heightmap(folder), layout=layout(folder), hlod_layers=("Far", "Baked"))
        self.assertEqual([(layer["name"], layer["type"]) for layer in planned["hlod_layers"]],
                         [("HL_Far", "INSTANCING"), ("HL_Baked", "MESH_MERGE")])
        self.assertIn("district_0_0_Far", [actor["label"] for actor in planned["actors"]])

    def test_plan_refuses(self) -> None:
        folder = scratch(self)
        good = heightmap(folder / "good")
        lay = layout(folder)
        bad_png = heightmap(folder / "eight", depth=8)
        _ = (folder / "lost").mkdir()
        lost = heightmap(folder / "lost")
        (folder / "lost" / "district.png").unlink()
        cases: list[tuple[Callable[[], object], type[Exception], str]] = [
            (lambda: world.plan(5), TypeError, "heightmap_json"),  # pyright: ignore[reportArgumentType]
            (lambda: world.plan(folder / "none.json"), ValueError, "heightmap_json"),
            (lambda: world.plan(heightmap(folder / "u", engine="UNITY")), ValueError, "UE5"),
            (lambda: world.plan(heightmap(folder / "big", (4033, 4033))), ValueError, "16 components"),
            (lambda: world.plan(heightmap(folder / "odd", (300, 300))), ValueError, "16 components"),
            (lambda: world.plan(bad_png), ValueError, "16-bit"),
            (lambda: world.plan(lost), ValueError, "district.png"),
            (lambda: world.plan(heightmap(folder / "w", width=1009)), ValueError, "1009"),
            (lambda: world.plan(heightmap(folder / "s", ue={"scale": [1.0, 0.0, 1.0], "location": [0, 0, 0]})),
             ValueError, "scale"),
            (lambda: world.plan(heightmap(folder / "h", height_max_m="high")), ValueError, "height_max_m"),
            (lambda: world.plan(good, masks=[folder / "m.png"]), TypeError, "masks"),  # pyright: ignore[reportArgumentType]
            (lambda: world.plan(good, masks={"slope": mask(folder / "m16.png", (505, 505), 0.5, depth=16)}),
             ValueError, "bit_depth=8"),
            (lambda: world.plan(good, masks={"slope": mask(folder / "rgb.png", (505, 505), 0.5, colour=2)}),
             ValueError, "greyscale"),
            (lambda: world.plan(good, masks={"a b": mask(folder / "ab.png", (505, 505), 0.5)}), ValueError, "a b"),
            (lambda: world.plan(good, masks={"slope": folder / "gone.png"}), ValueError, "gone.png"),
            (lambda: world.plan(good, layout=5), TypeError, "layout"),  # pyright: ignore[reportArgumentType]
            (lambda: world.plan(good, layout=layout(folder / "f", format="AGENT_FX")), ValueError, "AGENT_LAYOUT"),
            (lambda: world.plan(good, layout=layout(folder / "t", target="UNITY")), ValueError, "UE5"),
            (lambda: world.plan(good, layout=layout(folder / "c", content={"Lamp": "/Game/Lamp/SM_Lamp"})),
             ValueError, "House"),
            (lambda: world.plan(good, layout=layout(folder / "e", [])), ValueError, "placements"),
            (lambda: world.plan(good, layout=layout(folder / "x", [placement("Lamp", (5, 5), 0.0)], cells=[])),
             ValueError, "cell"),
            (lambda: world.plan(good, layout=layout(folder / "o", [5])), ValueError, r"placements\[0\]: expected an object"),
            (lambda: world.plan(good, layout=layout(folder / "n", [{**placement("Lamp", (0, 0), 0.0), "asset": 5}])),
             ValueError, r"placements\[0\]\.asset"),
            (lambda: world.plan(good, layout=layout(folder / "z", [still(placement("Lamp", (0, 0), 0.0))])),
             ValueError, "zero quaternion"),
            (lambda: world.plan(good, layout=lay, hlod_layers=("One",)), ValueError, "hlod_layers"),
            (lambda: world.plan(good, layout=lay, hlod_layers=("Same", "Same")), ValueError, "hlod_layers"),
            (lambda: world.plan(good, layout=lay, hlod_layers=("A b", "C")), ValueError, "hlod_layers"),
            (lambda: world.plan(good, assets=folder / "a.json"), TypeError, "assets"),  # pyright: ignore[reportArgumentType]
            (lambda: world.plan(good, assets=[asset(folder / "k", "Rig", kind="skeletal")]), ValueError, "static"),
            (lambda: world.plan(good, assets=[asset(folder / "g", "Odd", script="../evil.py")]), ValueError,
             "import script"),
            (lambda: world.plan(good, assets=[lay]), ValueError, "agent.export/1"),
            (lambda: world.plan(good, name="a b"), ValueError, "name"),
            (lambda: world.plan(good, name=5), TypeError, "name"),  # pyright: ignore[reportArgumentType]
        ]
        for index, (call, error, words) in enumerate(cases):
            with self.subTest(index=index, words=words), self.assertRaisesRegex(error, words):
                _ = call()


class EvaluateTest(unittest.TestCase):
    folder: Path
    planned: dict[str, Any]

    @override
    def setUp(self) -> None:
        self.folder = scratch(self)
        self.planned = full_plan(self.folder)

    def test_good_world_passes(self) -> None:
        report = world.evaluate(record(self.planned), self.planned)
        self.assertEqual(failed(report), [])
        self.assertIs(report["passed"], True)
        names = [check["name"] for check in report["checks"]]
        self.assertEqual(names, ["made", "hlod_build", "read", "resolution", "extent", "location", "heights", "layers",
                                 "placements", "assigned", "transforms", "hlod_setups", "hlod.HL_Instanced",
                                 "hlod.HL_Merged"])
        by_name = {check["name"]: check for check in report["checks"]}
        self.assertEqual(by_name["transforms"]["value"], {"unmatched": 0, "first": None})
        self.assertEqual(by_name["hlod.HL_Merged"]["value"], {"actors": 1, "uncovered": [], "empty": []})

    def test_within_tolerance_passes(self) -> None:
        """Extent, location and heights within 1 % pass; layer weights within ``WEIGHT_TOLERANCE``."""
        got = record(self.planned)
        land = got["read"]["landscape"]
        land["bounds"]["max"][0] += 0.005 * self.planned["landscape"]["extent_cm"][0]
        land["bounds"]["min"][1] -= 0.005 * self.planned["landscape"]["extent_cm"][1]
        land["heights"]["max"] -= 0.005 * 1000.0
        land["layers"]["flow"]["mean"] += world.WEIGHT_TOLERANCE / 2.0
        self.assertEqual(failed(world.evaluate(got, self.planned)), [])

    def test_faults_fail(self) -> None:
        def fault(change: Callable[[dict[str, Any]], object]) -> dict[str, Any]:
            got = copy.deepcopy(record(self.planned))
            _ = change(got)
            return got

        land = self.planned["landscape"]

        def far(got: dict[str, Any]) -> None:
            got["read"]["landscape"]["bounds"]["max"][1] += 0.02 * land["extent_cm"][1]

        def low(got: dict[str, Any]) -> None:
            got["read"]["landscape"]["heights"]["min"] -= 0.02 * 1000.0

        def shifted(got: dict[str, Any]) -> None:
            """The right size in the wrong place: moved 5 % of its width along x (its corner taken for
            its centre would move it by half)."""
            bounds = got["read"]["landscape"]["bounds"]
            for end in ("min", "max"):
                bounds[end][0] += 0.05 * land["extent_cm"][0]

        def one_less(got: dict[str, Any]) -> None:
            got["read"]["placements"][0]["meshes"]["/Game/Lamp/SM_Lamp"] -= 1

        def lost_actor(got: dict[str, Any]) -> None:
            got["read"]["placements"].pop()

        def wrong_layer(got: dict[str, Any]) -> None:
            got["read"]["placements"][0]["hlod_layer"] = "/Game/World/District/District_HLOD0_Instancing"

        def no_setup(got: dict[str, Any]) -> None:
            got["read"]["setups"]["partitions"][0]["setups"][0]["layers"].pop()

        def no_merged(got: dict[str, Any]) -> None:
            got["read"]["hlod_actors"].pop()

        def moved(got: dict[str, Any]) -> None:
            """One lamp a centimetre from where the layout has it."""
            got["read"]["placements"][0]["transforms"]["/Game/Lamp/SM_Lamp"][1]["location"][1] += 1.0

        def turned_house(got: dict[str, Any]) -> None:
            house = got["read"]["placements"][1]["transforms"]["/Game/House/SM_House"][0]
            house["rotation"] = turned(house["rotation"], (0.0, 0.0, 1.0), 1.0)

        def no_transforms(got: dict[str, Any]) -> None:
            del got["read"]["placements"][2]["transforms"]

        def empty_merged(got: dict[str, Any]) -> None:
            """The merged layer's HLOD actor holds no mesh: built, but empty."""
            got["read"]["hlod_actors"][1].update(meshes=0, instances=0)

        def unloaded(got: dict[str, Any]) -> None:
            got["read"]["hlod_actors"][1].update(loaded=False, meshes=None, instances=None)

        def short_hlod(got: dict[str, Any]) -> None:
            """The instancing layer's HLOD actor reaches only the first cell's lamps."""
            got["read"]["hlod_actors"][0]["bounds"]["max"][0] = 2000.0

        cases: list[tuple[Callable[[dict[str, Any]], object], list[str]]] = [
            (lambda got: got["made"]["errors"].append("no landscape"), ["made"]),
            (lambda got: got["made"].update(map=None), ["made"]),
            (lambda got: got["hlods"].update(returncode=1), ["hlod_build"]),
            (lambda got: got["hlods"]["errors"].append("LogWorldPartition: Error: no HLOD built"), ["hlod_build"]),
            (lambda got: got["read"]["errors"].append("no map"), ["read"]),
            (lambda got: got["read"].update(partitioned=False), ["read"]),
            (lambda got: got["read"]["landscape"].update(resolution=[1009, 505]), ["resolution"]),
            (far, ["extent"]),
            (shifted, ["location"]),
            (low, ["heights"]),
            (lambda got: got["read"]["landscape"]["layers"].pop("slope"), ["layers"]),
            (lambda got: got["read"]["landscape"]["layers"]["flow"].update(mean=0.6), ["layers"]),
            (lambda got: got["read"]["landscape"]["layers"]["flow"].update(info=False), ["layers"]),
            (one_less, ["placements"]),
            (lost_actor, ["placements", "assigned", "transforms"]),
            (wrong_layer, ["assigned"]),
            (no_setup, ["hlod_setups"]),
            (no_merged, ["hlod.HL_Merged"]),
            (moved, ["transforms"]),
            (turned_house, ["transforms"]),
            (no_transforms, ["transforms"]),
            (empty_merged, ["hlod.HL_Merged"]),
            (unloaded, ["hlod.HL_Merged"]),
            (short_hlod, ["hlod.HL_Instanced"]),
        ]
        for index, (change, names) in enumerate(cases):
            with self.subTest(index=index, names=names):
                self.assertEqual(failed(world.evaluate(fault(change), self.planned)), names)

    def test_nothing_read_fails_everything_but_the_make(self) -> None:
        """When the make fails there is no HLOD build and no read: every later check fails."""
        got = {"made": {"map": None, "errors": ["Unreal stopped"]}, "hlods": None, "read": None}
        report = world.evaluate(got, self.planned)
        self.assertIs(report["passed"], False)
        self.assertEqual(failed(report), [check["name"] for check in report["checks"]])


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
        good = heightmap(folder)
        started = AssertionError("Unreal started")  # each refusal must come before any Unreal-side step
        with (mock.patch.object(gym, "_unload_critic", side_effect=started),
              mock.patch.object(ue, "make_project", side_effect=started),
              mock.patch.object(gym, "_build", side_effect=started),
              mock.patch.object(ue, "run_script", side_effect=started),
              mock.patch.object(ue, "run_commandlet", side_effect=started)):
            for kwargs, error, words in (({"project": 5}, TypeError, "project"), ({"out": 5}, TypeError, "out"),
                                         ({"name": "a b"}, ValueError, "name"),
                                         ({"hlod_layers": ("A",)}, ValueError, "hlod_layers")):
                with self.subTest(words=words), self.assertRaisesRegex(error, words):
                    _ = world.build(str(good), **kwargs)  # pyright: ignore[reportArgumentType]

    def _run(self, folder: Path, planned: dict[str, Any], *, make_errors: Sequence[str] = ()) -> tuple[
            dict[str, Any], list[dict[str, Any]]]:
        calls: list[dict[str, Any]] = []
        good = record(planned)

        def fake_run(project: Path, script: Path, **kwargs: Any) -> ue.UERun:
            args = dict(kwargs["args"])
            spec = json.loads(Path(args["spec"]).read_text(encoding="utf-8"))
            calls.append({"step": args["mode"], "project": project, "script": script, "holder": gpu.holder(),
                          "spec": spec, **kwargs})
            made = ({**good["made"], "errors": list(make_errors), "map": None if make_errors else planned["map"]}
                    if args["mode"] == "make" else good["read"])
            _ = Path(args["out"]).write_text(json.dumps(made), encoding="utf-8")
            _ = (folder / "editor.log").write_text(f"{args['mode']} log", encoding="utf-8")  # each run, the same log
            return ue.UERun(0, folder / "editor.log", [], [], 1.0)

        def fake_commandlet(project: Path, commandlet: str, args: Sequence[str] = (), **kwargs: Any) -> ue.UERun:
            calls.append({"step": "hlods", "project": project, "commandlet": commandlet, "args": list(args),
                          "holder": gpu.holder(), **kwargs})
            _ = (folder / "builder.log").write_text("hlods log", encoding="utf-8")
            return ue.UERun(0, folder / "builder.log", [], [], 200.0)

        def fake_project(path: Path, *, plugins: tuple[str, ...] = ()) -> Path:
            self.assertEqual(plugins, ("BlenderAgentRuntime",))
            return Path(path) / "Project.uproject"

        with mock.patch.dict(os.environ, {"BLENDER_AGENT_LABELS": str(folder / "labels")}), \
                mock.patch.object(ue, "run_script", fake_run), mock.patch.object(ue, "run_commandlet", fake_commandlet), \
                mock.patch.object(ue, "make_project", fake_project), mock.patch.object(gym, "_build", no_build), \
                mock.patch.object(gym, "_unload_critic", no_critic), \
                mock.patch.object(urllib.request.OpenerDirector, "open", no_network):
            found = world.build(str(folder / "district.json"), layout=str(folder / "block_layout.json"),
                                masks={"slope": folder / "slope.png", "flow": folder / "flow.png"},
                                assets=[str(folder / "assets" / name / "manifest.json")
                                        for name in ("House", "Lamp", "Shed")],
                                name="District", project=folder / "Project")
        return found, calls

    def test_build_makes_builds_hlods_and_reads_under_the_gpu_lock(self) -> None:
        """``build`` runs ``world_ue.py`` to make the level, the HLOD builder commandlet on it, and
        ``world_ue.py`` to read it back: each with a renderer, holding the GPU, on the plan; it
        writes ``world.json`` in ``out`` and returns the verdict."""
        folder = scratch(self)
        planned = full_plan(folder)
        found, calls = self._run(folder, planned)
        self.assertEqual([call["step"] for call in calls], ["make", "hlods", "read"])
        self.assertTrue(all(cast(dict[str, Any], call["holder"])["owner"] == "unreal" for call in calls))
        self.assertEqual([call["script"].name for call in calls if "script" in call], ["world_ue.py"] * 2)
        self.assertTrue(all(call["render"] is True for call in calls))
        self.assertEqual(calls[0]["spec"]["actors"], planned["actors"])
        self.assertEqual(calls[1]["commandlet"], "WorldPartitionBuilderCommandlet")
        self.assertEqual(calls[1]["args"], ["/Game/World/District/District", "-Builder=WorldPartitionHLODsBuilder"])
        self.assertIs(found["passed"], True, failed(found))
        out = folder / "world" / "District"
        self.assertEqual(found["path"], str(out / world.WORLD_FILE))
        self.assertEqual(found["map"], "/Game/World/District/District")
        # Each run's log is kept in out: the make's and the read's editor runs share one log name.
        self.assertEqual(found["logs"], {step: str(out / f"{step}.log") for step in ("make", "hlods", "read")})
        for step in ("make", "hlods", "read"):
            self.assertEqual((out / f"{step}.log").read_text(encoding="utf-8"), f"{step} log")
        written = json.loads((out / world.WORLD_FILE).read_text(encoding="utf-8"))
        self.assertEqual((written["format"], written["checks"]), (world.WORLD_FORMAT, found["checks"]))
        self.assertEqual(written["readback"]["hlods"]["returncode"], 0)

    def test_failed_make_skips_the_hlod_build_and_the_read(self) -> None:
        folder = scratch(self)
        planned = full_plan(folder)
        found, calls = self._run(folder, planned, make_errors=["the landscape was not made"])
        self.assertEqual([call["step"] for call in calls], ["make"])
        self.assertIs(found["passed"], False)
        self.assertIn("made", failed(found))
        self.assertEqual(found["logs"], {"make": str(folder / "world" / "District" / "make.log"), "hlods": None,
                                         "read": None})
        self.assertTrue((folder / "world" / "District" / world.WORLD_FILE).is_file())


class Vec:
    """A stand-in ``unreal.Vector``: x, y and z, added and subtracted."""

    x: float
    y: float
    z: float

    def __init__(self, x: float, y: float, z: float) -> None:
        self.x, self.y, self.z = x, y, z

    def __add__(self, other: "Vec") -> "Vec":
        return Vec(self.x + other.x, self.y + other.y, self.z + other.z)

    def __sub__(self, other: "Vec") -> "Vec":
        return Vec(self.x - other.x, self.y - other.y, self.z - other.z)


class FakeStaticMesh:
    """A stand-in ``unreal.StaticMeshComponent``: its mesh, and its bounds (``low``, ``high``)."""

    mesh: str | None
    low: list[float]
    high: list[float]

    def __init__(self, mesh: str | None, low: Sequence[float], high: Sequence[float]) -> None:
        self.mesh, self.low, self.high = mesh, list(low), list(high)

    def get_editor_property(self, name: str) -> Any:
        if name == "static_mesh":
            return None if self.mesh is None else types.SimpleNamespace(get_path_name=lambda: self.mesh)
        if name == "mobility":
            return types.SimpleNamespace(name="STATIC")
        raise KeyError(name)


class FakeInstanced(FakeStaticMesh):
    """A stand-in instanced static mesh component, an instance at each of ``locations``."""

    locations: list[list[float]]

    def __init__(self, mesh: str, locations: Sequence[Sequence[float]], low: Sequence[float],
                 high: Sequence[float]) -> None:
        super().__init__(mesh, low, high)
        self.locations = [list(location) for location in locations]

    def get_instance_count(self) -> int:
        return len(self.locations)

    def get_instance_transform(self, index: int, _world: bool) -> Any:
        return types.SimpleNamespace(translation=Vec(*self.locations[index]), scale3d=Vec(1.0, 1.0, 1.0),
                                     rotation=types.SimpleNamespace(x=0.0, y=0.0, z=0.0, w=1.0))


class FakeHierarchical(FakeInstanced):
    """A stand-in ``unreal.HierarchicalInstancedStaticMeshComponent``."""


class FakeActor:
    """A stand-in actor of class ``kind``: its label and components, and the editor-only sprite its
    root shows at ``origin``, which ``get_actor_bounds`` counts as Unreal's does."""

    label: str
    kind: str
    components: list[FakeStaticMesh]
    origin: list[float]

    def __init__(self, label: str, kind: str, components: Sequence[FakeStaticMesh],
                 origin: Sequence[float] = (0.0, 0.0, 0.0)) -> None:
        self.label, self.kind, self.components, self.origin = label, kind, list(components), list(origin)

    def get_actor_label(self) -> str:
        return self.label

    def get_class(self) -> Any:
        return types.SimpleNamespace(get_name=lambda: self.kind)

    def get_components_by_class(self, kind: type) -> list[FakeStaticMesh]:
        return [component for component in self.components if isinstance(component, kind)]

    def get_actor_bounds(self, _only_colliding: bool) -> tuple[Vec, Vec]:
        lows = [component.low for component in self.components] + [[v - 16.0 for v in self.origin]]
        highs = [component.high for component in self.components] + [[v + 16.0 for v in self.origin]]
        low, high = [min(v) for v in zip(*lows, strict=True)], [max(v) for v in zip(*highs, strict=True)]
        centre = Vec(*((a + b) / 2.0 for a, b in zip(low, high, strict=True)))
        return centre, Vec(*((b - a) / 2.0 for a, b in zip(low, high, strict=True)))

    def get_editor_property(self, name: str) -> Any:
        if name == "hlod_layer":
            return types.SimpleNamespace(get_path_name=lambda: "/Game/World/District/HL_Instanced.HL_Instanced")
        raise KeyError(name)


def component_bounds(component: FakeStaticMesh) -> tuple[Vec, Vec, float]:
    """``unreal.SystemLibrary.get_component_bounds`` for a stand-in component."""
    low, high = component.low, component.high
    return (Vec(*((a + b) / 2.0 for a, b in zip(low, high, strict=True))),
            Vec(*((b - a) / 2.0 for a, b in zip(low, high, strict=True))), 0.0)


def fake_level(actors: Sequence[FakeActor], descs: Sequence[Any] = (),
               packages: dict[str, FakeActor] | None = None) -> tuple[Any, list[str]]:
    """A stand-in ``unreal`` with ``actors`` in the open level, ``descs`` its actor descriptors and
    ``packages`` the actors each package holds (found by path once loaded); and the packages loaded."""
    fake: Any = types.ModuleType("unreal")
    loaded: list[str] = []
    found: dict[str, FakeActor] = {}
    subsystems = {"actors": types.SimpleNamespace(get_all_level_actors=lambda: list(actors)),
                  "editor": types.SimpleNamespace(get_editor_world=lambda: "world")}
    fake.EditorActorSubsystem, fake.UnrealEditorSubsystem = "actors", "editor"

    def get_editor_subsystem(kind: str) -> object:
        return subsystems[kind]

    def read_hlod_setups(_world: object) -> str:
        return "{}"

    def find_object(_outer: object, path: str) -> FakeActor | None:
        return found.get(path)

    fake.get_editor_subsystem = get_editor_subsystem
    fake.EditorAssetLibrary = types.SimpleNamespace()
    fake.StaticMeshComponent, fake.InstancedStaticMeshComponent = FakeStaticMesh, FakeInstanced
    fake.HierarchicalInstancedStaticMeshComponent = FakeHierarchical
    fake.SystemLibrary = types.SimpleNamespace(get_component_bounds=component_bounds)
    fake.AgentWorldLibrary = types.SimpleNamespace(read_hlod_setups=read_hlod_setups)
    fake.WorldPartitionBlueprintLibrary = types.SimpleNamespace(get_actor_descs=lambda: list(descs))

    def load_package(name: str) -> object:
        loaded.append(name)
        for path, actor in (packages or {}).items():
            if path.startswith(f"{name}."):
                found[path] = actor
        return object()

    fake.load_package = load_package
    fake.find_object = find_object
    return fake, loaded


def hlod_desc(label: str, path: str) -> Any:
    """A stand-in descriptor of an HLOD actor ``label`` at ``path`` (its package, the part before the dot)."""
    values = {"native_class": types.SimpleNamespace(get_name=lambda: "WorldPartitionHLOD"), "label": label,
              "folder_path": f"HLOD/{label.split('/')[0]}", "actor_path": path, "actor_package": path.split(".")[0],
              "bounds": types.SimpleNamespace(min=Vec(0.0, 0.0, 0.0), max=Vec(100.0, 100.0, 100.0))}
    return types.SimpleNamespace(get_editor_property=values.__getitem__)


def world_ue_with(fake: Any, folder: Path) -> types.SimpleNamespace:
    """``world_ue.py``'s functions in its ``read`` mode, defined with ``fake`` as its ``unreal`` (its ticks left out)."""
    path = Path(__file__).resolve().parent / "world_ue.py"
    source = path.read_text(encoding="utf-8")
    spec = folder / "spec.json"
    _ = spec.write_text(json.dumps({"name": "District"}), encoding="utf-8")
    namespace: dict[str, Any] = {"__name__": "world_ue", "__file__": str(path)}
    env = {"AGENT_UE_ARG_SPEC": str(spec), "AGENT_UE_ARG_OUT": str(folder / "read.json"), "AGENT_UE_ARG_MODE": "read"}
    with mock.patch.dict(sys.modules, {"unreal": fake}), mock.patch.dict(os.environ, env):
        exec(compile(source[:source.index("\n# The ticks")], str(path), "exec"), namespace)  # noqa: S102 (this checkout's world_ue.py)
    return types.SimpleNamespace(**namespace)


class ReadTest(unittest.TestCase):
    """``world_ue.py``'s readback, with Unreal stubbed."""

    def test_placement_bounds_are_its_instances(self) -> None:
        """A placement actor's ``bounds`` are its instanced components': the editor-only sprite its
        root shows at the actor's origin, a cell's corner far from its instances, is left out (the
        HLOD coverage check judges the bounds' centre)."""
        lamps = FakeHierarchical("/Game/Lamp/SM_Lamp.SM_Lamp", [[-5900.0, 1997.0, 740.0], [-560.0, 1257.0, 623.0]],
                                 [-6730.0, 1245.0, 623.0], [-470.0, 2087.0, 1190.0])
        actor = FakeActor("District_-1_-1_Instanced", "Actor", [lamps], origin=(-12800.0, 12800.0, 0.0))
        fake, _ = fake_level([actor])
        world_ue = world_ue_with(fake, scratch(self))
        world_ue.read_placements()
        (placement,) = world_ue.record["placements"]
        self.assertEqual(placement["bounds"], {"min": [-6730.0, 1245.0, 623.0], "max": [-470.0, 2087.0, 1190.0]})
        self.assertEqual(placement["meshes"], {"/Game/Lamp/SM_Lamp": 2})

    def test_placement_bounds_pass_over_an_empty_component(self) -> None:
        """An instanced component that holds no instance adds nothing to the bounds (Unreal gives it
        a point at its origin, the cell's corner); with none holding one, the bounds are None."""
        lamps = FakeHierarchical("/Game/Lamp/SM_Lamp.SM_Lamp", [[-5900.0, 1997.0, 740.0]],
                                 [-6730.0, 1245.0, 623.0], [-470.0, 2087.0, 1190.0])
        empty = FakeHierarchical("/Game/Crate/SM_Crate.SM_Crate", [], [-12800.0, 12800.0, 0.0],
                                 [-12800.0, 12800.0, 0.0])
        for components, bounds in (([lamps, empty], {"min": [-6730.0, 1245.0, 623.0], "max": [-470.0, 2087.0, 1190.0]}),
                                   ([empty], {"min": None, "max": None})):
            with self.subTest(components=len(components)):
                actor = FakeActor("District_-1_-1_Instanced", "Actor", components, origin=(-12800.0, 12800.0, 0.0))
                fake, _ = fake_level([actor])
                world_ue = world_ue_with(fake, scratch(self))
                world_ue.read_placements()
                (placement,) = world_ue.record["placements"]
                self.assertEqual(placement["bounds"], bounds)

    def test_unloaded_hlod_actor_read_from_its_package(self) -> None:
        """An HLOD actor the editor leaves unloaded (an Instancing layer's, by the editor's default) is
        read from its package; one the editor loaded is read as it is, its package left alone; one
        whose package does not hold it stays not loaded."""
        merged = FakeActor("HL_Merged/Cell", "WorldPartitionHLOD", [FakeStaticMesh("/Game/M.M", [0, 0, 0], [1, 1, 1])])
        instanced = FakeActor("HL_Instanced/Cell", "WorldPartitionHLOD",
                              [FakeInstanced("/Game/Lamp/SM_Lamp.SM_Lamp", [[0, 0, 0]] * 4, [0, 0, 0], [1, 1, 1])])
        descs = [hlod_desc("HL_Merged/Cell", "/Game/A/MERGED.HL_Merged_1"),
                 hlod_desc("HL_Instanced/Cell", "/Game/A/INSTANCED.HL_Instanced_1"),
                 hlod_desc("HL_Instanced/Gone", "/Game/A/GONE.HL_Instanced_2")]
        fake, loaded = fake_level([merged], descs, {"/Game/A/INSTANCED.HL_Instanced_1": instanced})
        world_ue = world_ue_with(fake, scratch(self))
        world_ue.read_hlods()
        by_label = {item["label"]: item for item in world_ue.record["hlod_actors"]}
        self.assertEqual([(by_label[label]["loaded"], by_label[label]["meshes"], by_label[label]["instances"])
                          for label in ("HL_Merged/Cell", "HL_Instanced/Cell", "HL_Instanced/Gone")],
                         [(True, 1, 1), (True, 1, 4), (False, None, None)])
        self.assertEqual(loaded, ["/Game/A/INSTANCED", "/Game/A/GONE"])


if __name__ == "__main__":
    unittest.main()
