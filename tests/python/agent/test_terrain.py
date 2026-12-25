# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""Terrain: ``agent.terrain`` generation, erosion, masks, engine heightmaps, meshes and scattering."""

import json
import math
import tempfile
import unittest
from pathlib import Path
from typing import override

import bpy
import numpy as np
import numpy.typing as npt
from agent import export, terrain
from agent.terrain import Heightfield

F32 = npt.NDArray[np.float32]


def ramp(width: int, height: int, *, east: float = 0.0, north: float = 0.0, cell_size: float = 1.0) -> Heightfield:
    """A plane rising ``east`` metres per metre eastward and ``north`` per metre northward."""
    y, x = np.mgrid[0:height, 0:width].astype(np.float64) * cell_size
    return Heightfield((east * x + north * y).astype(np.float32), cell_size)


def image_size(image: bpy.types.Image) -> tuple[int, int]:
    size = np.zeros(2, dtype=np.int32)
    image.size.foreach_get(size)
    return int(size[0]), int(size[1])


def load_png(path: Path) -> F32:
    """A greyscale PNG's values (0..1, bottom row first)."""
    image = bpy.data.images.load(str(path))
    try:
        settings = image.colorspace_settings
        assert settings is not None
        settings.name = 'Non-Color'  # pyright: ignore[reportAttributeAccessIssue]
        width, height = image_size(image)
        pixels = np.empty(width * height * 4, dtype=np.float32)
        image.pixels.foreach_get(pixels)
        return pixels.reshape(height, width, 4)[..., 0].copy()
    finally:
        bpy.data.images.remove(image)


class GenerateTest(unittest.TestCase):
    def test_generate_deterministic_and_ranged(self) -> None:
        for kind in terrain.KINDS:
            with self.subTest(kind=kind):
                first = terrain.generate(96, kind=kind, height_range=(-15.0, 240.0), seed=4)
                again = terrain.generate(96, kind=kind, height_range=(-15.0, 240.0), seed=4)
                other = terrain.generate(96, kind=kind, height_range=(-15.0, 240.0), seed=5)
                np.testing.assert_array_equal(first.data, again.data)
                self.assertGreater(float(np.abs(first.data - other.data).mean()), 1.0)
                low, high = first.height_range
                self.assertAlmostEqual(low, -15.0, places=3)
                self.assertAlmostEqual(high, 240.0, places=3)
                self.assertEqual(first.data.shape, (96, 96))
                self.assertEqual(first.data.dtype, np.float32)
                # Tiling noise: the east edge runs on into the west one about as smoothly as
                # neighbouring columns do (a field that did not tile jumps there).
                if kind == "CANYON":  # it alone runs off its east and west edges
                    continue
                steps = float(np.abs(np.diff(first.data, axis=1)).mean())
                seam = float(np.abs(first.data[:, -1] - first.data[:, 0]).mean())
                self.assertLess(seam, 3.0 * steps + 1e-3)

    def test_shapes_differ_by_kind(self) -> None:
        fields = {kind: terrain.generate(128, kind=kind, seed=2) for kind in terrain.KINDS}
        steep = {kind: float(np.percentile(terrain.masks(f)["slope"], 90)) for kind, f in fields.items()}
        # Ridged mountains are the steepest; hills are smooth.
        self.assertGreater(steep["MOUNTAINS"], steep["HILLS"])
        # Plateaus are mostly flat tops and floors with cliffs between.
        plateau = terrain.masks(fields["PLATEAU"])["slope"]
        hills = terrain.masks(fields["HILLS"])["slope"]
        self.assertGreater(float(np.percentile(plateau, 99)) / float(np.median(plateau)),
                           float(np.percentile(hills, 99)) / float(np.median(hills)))
        # Dunes: steep slip faces on the lee (east) side, gentle windward slopes.
        dunes = fields["DUNES"].data.astype(np.float64)
        rises = np.diff(dunes, axis=1)
        self.assertGreater(float(np.abs(rises[rises < 0]).mean()), 1.5 * float(rises[rises > 0].mean()))

    def test_landforms_have_their_shapes(self) -> None:
        # A volcano's cone rises to a rim round a lower middle, high over its foot.
        volcano = terrain.generate(193, kind="VOLCANO", height_range=(0.0, 1.0), seed=2).data
        y, x = np.mgrid[0:193, 0:193] - 96.0
        away = np.hypot(x, y)
        rings = [float(volcano[(away >= r) & (away < r + 4)].mean()) for r in range(0, 92, 4)]
        rim = int(np.argmax(rings))
        self.assertGreater(rim, 0)
        self.assertGreater(rings[rim], rings[0] + 0.05)
        self.assertGreater(rings[rim], 3.0 * rings[-1])
        # A canyon: most of the land is the tableland, with a floor far below it.
        canyon = terrain.generate(193, kind="CANYON", height_range=(0.0, 1.0), seed=2).data
        self.assertGreater(float(np.median(canyon)), 0.55)
        self.assertLess(float(np.percentile(canyon, 3)), 0.35)
        for kind in ("ISLANDS", "COAST"):
            with self.subTest(kind=kind):
                field = terrain.generate(193, kind=kind, seed=2)
                low, high = field.height_range
                self.assertLess(low, 0.0)
                self.assertGreater(high, 0.0)
                self.assertGreater(float((field.data > 0.0).mean()), 0.1)
                self.assertGreater(float((field.data < 0.0).mean()), 0.2)
        islands = terrain.generate(193, kind="ISLANDS", seed=2).data
        edges = np.concatenate((islands[0], islands[-1], islands[:, 0], islands[:, -1]))
        self.assertLess(float(edges.max()), 0.0, "sea all round")
        coast = terrain.generate(193, kind="COAST", seed=2).data
        self.assertLess(float(coast[0].max()), 0.0, "sea to the south")
        self.assertGreater(float(coast[-1].min()), 0.0, "land to the north")
        # In any range with 0 in it, the shore stays at 0.
        raised = terrain.generate(193, kind="ISLANDS", height_range=(-50.0, 400.0), seed=2).data
        np.testing.assert_array_equal(raised > 0.0, islands > 0.0)

    def test_non_square_warp_and_cell_size(self) -> None:
        field = terrain.generate((80, 40), cell_size=2.5, kind="HILLS", warp=0.2, seed=1)
        self.assertEqual((field.width, field.height), (80, 40))
        self.assertEqual(field.extent, (79 * 2.5, 39 * 2.5))
        plain = terrain.generate((80, 40), cell_size=2.5, kind="HILLS", seed=1)
        self.assertGreater(float(np.abs(field.data - plain.data).mean()), 1.0)
        # The default relief suits the kind and the size: hills rise 6% of the longer side.
        self.assertAlmostEqual(field.height_range[0], 0.0, places=3)
        self.assertAlmostEqual(field.height_range[1], 0.06 * 79 * 2.5, places=3)
        dunes = terrain.generate(65, cell_size=2.0, kind="DUNES", seed=1)
        self.assertAlmostEqual(dunes.height_range[1], 0.012 * 64 * 2.0, places=4)

    def test_bad_input(self) -> None:
        with self.assertRaises(ValueError):
            _ = terrain.generate(1)
        with self.assertRaises(ValueError):
            _ = terrain.generate(64, kind="SWAMP")
        with self.assertRaises(ValueError):
            _ = terrain.generate(64, height_range=(10.0, 0.0))
        with self.assertRaises(ValueError):
            _ = terrain.generate(64, warp=0.9)
        with self.assertRaises(ValueError):
            _ = terrain.generate(64, octaves=0)
        with self.assertRaises(ValueError):
            _ = terrain.generate(64, cell_size=math.nan)
        with self.assertRaisesRegex(ValueError, "square tile"):
            _ = terrain.generate((8193, 2))
        with self.assertRaisesRegex(ValueError, "at most"):  # refused before copying 268 MB
            _ = Heightfield(np.broadcast_to(np.float32(0.0), (16384, 4097)))
        with self.assertRaises(ValueError):
            _ = Heightfield(np.zeros(8, dtype=np.float32))
        with self.assertRaises(ValueError):
            _ = Heightfield(np.full((4, 4), np.nan, dtype=np.float32))
        with self.assertRaises(ValueError):
            _ = Heightfield(np.zeros((4, 4), dtype=np.float32), cell_size=0.0)
        heights = np.zeros((4, 4), dtype=np.float32)
        field = Heightfield(heights)
        heights[0, 0] = 5.0
        self.assertEqual(float(field.data[0, 0]), 0.0, "the field keeps its own copy")
        with self.assertRaises(ValueError):
            field.data[0, 0] = 1.0  # read-only


class ErodeTest(unittest.TestCase):
    def test_erode_sums_maps_and_keeps_the_input(self) -> None:
        field = terrain.generate(97, kind="MOUNTAINS", height_range=(0.0, 120.0), seed=3)
        before = field.data.copy()
        eroded, maps = terrain.erode(field, hydraulic={"droplets": 20000}, thermal={"iterations": 20}, passes=2)
        np.testing.assert_array_equal(field.data, before)
        self.assertEqual(eroded.cell_size, field.cell_size)
        for name in ("flow", "erosion", "deposition", "talus"):
            self.assertEqual(maps[name].shape, (97, 97), name)
            self.assertGreaterEqual(float(maps[name].min()), 0.0, name)
        self.assertGreater(float(maps["erosion"].sum()), 1.0)
        self.assertGreater(float(maps["deposition"].sum()), 0.1)
        self.assertGreaterEqual(float(maps["sediment_left"]), 0.0)
        self.assertGreater(float(np.abs(eroded.data - field.data).max()), 0.01)
        # One pass of the same is a different (smaller) result: the passes add up.
        _, once = terrain.erode(field, hydraulic={"droplets": 20000}, thermal={"iterations": 20})
        self.assertLess(float(once["erosion"].sum()), float(maps["erosion"].sum()))
        # Off switches.
        dry, dry_maps = terrain.erode(field, hydraulic=False, thermal=False)
        np.testing.assert_array_equal(dry.data, field.data)
        self.assertEqual(float(dry_maps["flow"].sum()), 0.0)

    def test_erode_bad_settings(self) -> None:
        field = terrain.generate(33, seed=1)
        with self.assertRaisesRegex(ValueError, "unknown setting 'rain'"):
            _ = terrain.erode(field, hydraulic={"rain": 3})
        with self.assertRaisesRegex(ValueError, "unknown setting 'seed'"):
            _ = terrain.erode(field, hydraulic={"seed": 3})
        with self.assertRaises(ValueError):
            _ = terrain.erode(field, thermal={"talus_angle": 95.0})
        with self.assertRaises(ValueError):
            _ = terrain.erode(field, passes=0)


class MaskTest(unittest.TestCase):
    def test_slope_mask_matches_ramp(self) -> None:
        rise = math.tan(math.radians(30.0))
        result = terrain.masks(ramp(48, 32, east=rise, cell_size=2.0))
        self.assertEqual(tuple(result), terrain.MASKS)
        np.testing.assert_allclose(result["slope"], 1.0 / 3.0, atol=1e-4)
        np.testing.assert_allclose(result["aspect"], 0.75, atol=1e-4)  # rises east, faces west
        # A plane is neither convex nor concave (float32 rounding of the heights stays tiny).
        np.testing.assert_allclose(result["curvature"], 0.5, atol=0.01)
        np.testing.assert_allclose(result["height"][:, 0], 0.0, atol=1e-6)
        np.testing.assert_allclose(result["height"][:, -1], 1.0, atol=1e-6)
        # Water runs west: each column drains all the cells east of it.
        flow = result["flow"]
        self.assertTrue(bool((np.diff(flow[16], axis=0) < 0).all()))
        for name in ("deposition", "erosion", "talus"):
            self.assertEqual(float(np.abs(result[name]).max()), 0.0, name)
        # A slope facing south, and the cell size setting the angle.
        south = terrain.masks(ramp(32, 32, north=rise * 2.0, cell_size=0.5))
        np.testing.assert_allclose(south["aspect"], 0.5, atol=1e-4)
        np.testing.assert_allclose(south["slope"], math.degrees(math.atan(2.0 * rise)) / 90.0, atol=1e-4)
        flat = terrain.masks(Heightfield(np.zeros((16, 16), dtype=np.float32)))
        for name, values in flat.items():
            self.assertTrue(bool(np.isfinite(values).all()), name)
        self.assertEqual(float(flat["aspect"].max()), 0.0)

    def test_masks_of_an_eroded_field(self) -> None:
        field = terrain.generate(97, kind="MOUNTAINS", height_range=(0.0, 150.0), seed=6)
        eroded, maps = terrain.erode(field, hydraulic={"droplets": 30000})
        result = terrain.masks(eroded, maps)
        for name, values in result.items():
            self.assertEqual(values.shape, (97, 97), name)
            self.assertEqual(values.dtype, np.float32, name)
            self.assertGreaterEqual(float(values.min()), 0.0, name)
            self.assertLessEqual(float(values.max()), 1.0, name)
        self.assertGreater(float(result["deposition"].max()), 0.9)
        self.assertGreater(float(result["erosion"].max()), 0.9)
        # Ridges are convex and valleys concave: high ground leans bright in curvature.
        high = result["height"] > 0.7
        low = result["height"] < 0.3
        self.assertGreater(float(result["curvature"][high].mean()), float(result["curvature"][low].mean()))
        with self.assertRaises(ValueError):
            _ = terrain.masks(eroded, {"erosion": np.zeros((5, 5), dtype=np.float32)})

    def test_export_masks(self) -> None:
        field = terrain.generate(40, kind="HILLS", seed=1)
        result = terrain.masks(field)
        with tempfile.TemporaryDirectory() as tmp:
            written = terrain.export_masks(result, tmp)
            self.assertEqual(sorted(written), sorted(terrain.MASKS))
            decoded = load_png(written["slope"])
            np.testing.assert_allclose(decoded, result["slope"], atol=1.0 / 65535.0 + 1e-6)
            with self.assertRaises(ValueError):
                _ = terrain.export_masks({"../evil": result["slope"]}, tmp)
            with self.assertRaises(ValueError):
                _ = terrain.export_masks({"big": result["slope"] * 2.0 + 0.5}, tmp)


class ExportTest(unittest.TestCase):
    def test_heightmap_roundtrip_16bit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # UE5 at a native size: a 16-bit PNG, north row first in the file.
            field = terrain.generate(505, kind="MOUNTAINS", height_range=(-40.0, 860.0), cell_size=2.0, seed=8)
            manifest = terrain.export_heightmap(field, Path(tmp, "ue.png"), engine="UE5")
            self.assertEqual((manifest["width"], manifest["height"]), (505, 505))
            levels = load_png(Path(tmp, "ue.png"))  # bottom (south) row first
            decoded = -40.0 + levels.astype(np.float64) * 900.0
            self.assertLessEqual(float(np.abs(decoded - field.data).max()), 900.0 / 65535.0 * 1.01)
            # Levels of another span than the field's own: the same metres to a level, whatever the field does.
            manifest = terrain.export_heightmap(field, Path(tmp, "wide.png"), engine="UE5", span=(-100.0, 1000.0))
            self.assertEqual((manifest["height_min_m"], manifest["height_max_m"]), (-100.0, 1000.0))
            decoded = -100.0 + load_png(Path(tmp, "wide.png")).astype(np.float64) * 1100.0
            self.assertLessEqual(float(np.abs(decoded - field.data).max()), 1100.0 / 65535.0 * 1.01)
            for span in ((0.0, 1000.0), (-100.0, 800.0), (float("nan"), 1000.0)):
                with self.assertRaisesRegex(ValueError, "span must hold"):
                    _ = terrain.export_heightmap(field, Path(tmp, "no.png"), engine="UE5", span=span)
            # Unity: little-endian 16-bit raw, south row first, 2^n + 1 square.
            small = terrain.generate(65, kind="HILLS", height_range=(5.0, 37.0), seed=2)
            manifest = terrain.export_heightmap(small, Path(tmp, "unity.raw"), engine="UNITY")
            raw = np.frombuffer(Path(tmp, "unity.raw").read_bytes(), dtype="<u2").reshape(65, 65)
            decoded = 5.0 + raw.astype(np.float64) / 65535.0 * 32.0
            self.assertLessEqual(float(np.abs(decoded - small.data).max()), 32.0 / 65535.0 * 1.01)
            self.assertEqual(manifest["unity"]["heightmap_resolution"], 65)
            # RAW16: north row first, as an image.
            _ = terrain.export_heightmap(small, Path(tmp, "plain.r16"), engine="RAW16")
            raw = np.frombuffer(Path(tmp, "plain.r16").read_bytes(), dtype="<u2").reshape(65, 65)
            np.testing.assert_array_equal(raw[::-1], np.frombuffer(Path(tmp, "unity.raw").read_bytes(),
                                                                   dtype="<u2").reshape(65, 65))
            self.assertEqual((int(raw.min()), int(raw.max())), (0, 65535))

    def test_ue_manifest(self) -> None:
        field = terrain.generate((40, 20), kind="HILLS", height_range=(10.0, 60.0), cell_size=2.0, seed=3)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "sub", "land.png")
            manifest = terrain.export_heightmap(field, path, engine="UE5", resample_to=(1000, 2100))
            self.assertEqual(json.loads(path.with_suffix(".json").read_text()), manifest)
            self.assertEqual((manifest["width"], manifest["height"]), (1009, 2017))
            image = bpy.data.images.load(str(path))
            self.assertEqual(image_size(image), (1009, 2017))
            bpy.data.images.remove(image)
            ue = manifest["ue"]
            # The extent stays 78 x 38 m, so the cells shrink.
            self.assertAlmostEqual(ue["scale"][0], 78.0 / 1008 * 100.0, places=6)
            self.assertAlmostEqual(ue["scale"][1], 38.0 / 2016 * 100.0, places=6)
            low, high = manifest["height_min_m"], manifest["height_max_m"]
            range_cm = (high - low) * 100.0
            self.assertAlmostEqual(ue["scale"][2], range_cm / 512.0 * 65536.0 / 65535.0, places=6)
            # Unreal: z = location + (level - 32768) * scale_z / 128 gives back the heights.
            for level, metres in ((0, low), (65535, high)):
                z_cm = ue["location"][2] + (level - 32768) * ue["scale"][2] / 128.0
                self.assertAlmostEqual(z_cm, metres * 100.0, places=3)
            self.assertEqual(ue["location"][:2], [-78.0 * 50.0, -38.0 * 50.0])
            # Nearest sizes otherwise; Unity's square 2^n + 1; RAW16 as asked.
            self.assertEqual(terrain.export_heightmap(field, path, engine="UE5")["width"], 505)
            unity = terrain.export_heightmap(field, Path(tmp, "u.raw"), engine="UNITY", resample_to=300)
            self.assertEqual((unity["width"], unity["height"]), (257, 257))
            self.assertEqual(Path(tmp, "u.raw").stat().st_size, 257 * 257 * 2)
            size, position = unity["unity"]["size"], unity["unity"]["position"]
            self.assertEqual((size[0], size[2]), (78.0, 38.0))
            self.assertAlmostEqual(size[1], unity["height_max_m"] - unity["height_min_m"], places=6)
            self.assertEqual(position, [-39.0, unity["height_min_m"], -19.0])
            raw = terrain.export_heightmap(field, Path(tmp, "r.r16"), engine="RAW16", resample_to=(70, 50))
            self.assertEqual((raw["width"], raw["height"]), (70, 50))
            self.assertEqual(Path(tmp, "r.r16").stat().st_size, 70 * 50 * 2)
            with self.assertRaises(ValueError):
                _ = terrain.export_heightmap(field, path, engine="CRYENGINE")
            with self.assertRaises(ValueError):
                _ = terrain.export_heightmap(field, path, engine="RAW16", resample_to=1)
            flat = terrain.export_heightmap(Heightfield(np.full((9, 9), 4.0, dtype=np.float32)), Path(tmp, "f.raw"),
                                            engine="UNITY")
            self.assertGreater(flat["unity"]["size"][1], 0.0, "Unity needs a terrain height above 0")

    def test_export_points(self) -> None:
        field = ramp(32, 24, east=0.5)
        points = terrain.scatter(field, np.ones((24, 32), dtype=np.float32), density=0.5, min_distance=2.0, seed=3)
        count = len(points)
        self.assertGreater(count, 10)
        kinds = ["foliage" if index % 3 else "prop" for index in range(count)]
        scales = [1.0 + 0.1 * index for index in range(count)]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "sub", "points.json")
            written = terrain.export_points(points, str(path), attributes={"Kind": kinds, "Scale": scales})
            self.assertEqual(json.loads(path.read_text()), written)
            self.assertEqual((written["format"], written["target"], written["count"]), ("AGENT_POINTS", "UE5", count))
            self.assertEqual(written["units"], {"per_meter": 100.0})
            self.assertEqual(written["filepath"], str(path))
            # UE5: centimetres, Y mirrored (export.to_engine).
            x, y, z = (float(value) for value in points[0])
            np.testing.assert_allclose(written["points"][0], [x * 100.0, -y * 100.0, z * 100.0], atol=1e-9)
            self.assertEqual(len(written["points"]), count)
            self.assertEqual(written["attributes"], {"Kind": kinds, "Scale": scales})
            # Another engine converts through its own matrix; no attributes is an empty set.
            godot = terrain.export_points([[1.0, 2.0, 3.0]], str(Path(tmp, "godot.json")), target="GODOT")
            expected = (export.to_engine("GODOT") @ np.array([1.0, 2.0, 3.0])).tolist()
            np.testing.assert_allclose(godot["points"][0], expected, atol=1e-12)
            self.assertEqual((godot["count"], godot["attributes"]), (1, {}))
            # No points is a file of none.
            none = terrain.export_points(np.zeros((0, 3)), str(Path(tmp, "none.json")), attributes={"Id": []})
            self.assertEqual((none["count"], none["points"], none["attributes"]), (0, [], {"Id": []}))

    def test_export_points_refuses(self) -> None:
        good = [[0.0, 0.0, 0.0], [1.0, 2.0, 3.0]]
        cases: list[tuple[dict[str, object], type[Exception], str]] = [
            ({"points": [[0.0, 0.0]]}, ValueError, "points"),
            ({"points": [[0.0, math.nan, 0.0]]}, ValueError, "points"),
            ({"points": "points"}, ValueError, "points"),
            ({"target": "CRYENGINE"}, ValueError, "target"),
            ({"filepath": "out/points.txt"}, ValueError, "filepath"),
            ({"filepath": ""}, ValueError, "filepath"),
            ({"attributes": ["Kind"]}, TypeError, "attributes"),
            ({"attributes": {"": ["a", "b"]}}, ValueError, "attribute name"),
            ({"attributes": {"Two Words": ["a", "b"]}}, ValueError, "attribute name"),
            ({"attributes": {"$Density": [1.0, 2.0]}}, ValueError, "attribute name"),
            ({"attributes": {"Kind": ["a"]}}, ValueError, "Kind"),
            ({"attributes": {"Kind": "ab"}}, TypeError, "Kind"),
            ({"attributes": {"Kind": ["a", 1.0]}}, ValueError, "Kind"),
            ({"attributes": {"Scale": [1.0, math.inf]}}, ValueError, "Scale"),
            ({"attributes": {"Flag": [True, False]}}, ValueError, "Flag"),
            ({"attributes": {"Kind": [None, None]}}, ValueError, "Kind"),
            # What Unreal's Agent JSON node refuses (D103): a Kind of numbers (its graphs filter on
            # Kind strings), numbers written as text, and no points of the wrong width.
            ({"attributes": {"Kind": [1.0, 2.0]}}, ValueError, "Kind must be strings"),
            ({"points": [["0", "0", "0"], ["1", "2", "3"]]}, ValueError, "numbers"),
            ({"points": [[0.0, 0.0, "0.5"], [1.0, 2.0, 3.0]]}, ValueError, "numbers"),
            ({"points": np.zeros((0, 5))}, ValueError, "N x 3"),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            for change, error, words in cases:
                arguments: dict[str, object] = {"points": good, "filepath": "out/p.json", **change}
                if arguments["filepath"]:
                    arguments["filepath"] = str(Path(tmp, str(arguments["filepath"])))
                with self.subTest(change=change):
                    with self.assertRaises(error) as caught:
                        _ = terrain.export_points(**arguments)  # pyright: ignore[reportArgumentType]
                    self.assertIn(words, str(caught.exception))
                    self.assertFalse(Path(tmp, "out").exists(), "nothing written")


class MeshTest(unittest.TestCase):
    @override
    def setUp(self) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)

    def test_to_mesh_dims(self) -> None:
        field = terrain.generate((33, 17), kind="HILLS", height_range=(2.0, 9.0), cell_size=0.5, seed=1)
        obj = terrain.to_mesh(field, name="Land")
        mesh = obj.data
        assert isinstance(mesh, bpy.types.Mesh)
        self.assertEqual((len(mesh.vertices), len(mesh.polygons)), (33 * 17, 32 * 16))
        co = np.empty(len(mesh.vertices) * 3, dtype=np.float32)
        mesh.vertices.foreach_get("co", co)
        co = co.reshape(17, 33, 3)
        np.testing.assert_allclose(co[0, 0, :2], (-8.0, -4.0))
        np.testing.assert_allclose(co[-1, -1, :2], (8.0, 4.0))
        np.testing.assert_allclose(co[..., 2], field.data, atol=1e-6)
        normals = np.empty(len(mesh.polygons) * 3, dtype=np.float32)
        mesh.polygons.foreach_get("normal", normals)
        self.assertGreater(float(normals.reshape(-1, 3)[:, 2].min()), 0.0, "faces point up")
        uv_layer = mesh.uv_layers.get("UVMap")
        assert uv_layer is not None
        uv = np.empty(len(mesh.loops) * 2, dtype=np.float32)
        uv_layer.uv.foreach_get("vector", uv)
        loops = np.empty(len(mesh.loops), dtype=np.int32)
        mesh.loops.foreach_get("vertex_index", loops)
        per_vertex = np.zeros((len(mesh.vertices), 2), dtype=np.float32)
        per_vertex[loops] = uv.reshape(-1, 2)
        np.testing.assert_allclose(per_vertex.reshape(17, 33, 2)[-1, -1], (1.0, 1.0))
        np.testing.assert_allclose(per_vertex.reshape(17, 33, 2)[0, 0], (0.0, 0.0))
        # The masks, four to a colour attribute.
        expected = terrain.masks(field)
        packing = obj["agent_terrain"]["masks"]
        self.assertEqual([list(packing[k]) for k in ("terrain_masks_0", "terrain_masks_1")],
                         [list(terrain.MASKS[:4]), list(terrain.MASKS[4:])])
        for index in range(2):
            attribute = mesh.color_attributes.get(f"terrain_masks_{index}")
            assert isinstance(attribute, bpy.types.FloatColorAttribute)
            self.assertEqual(attribute.domain, 'POINT')
            rgba = np.empty(len(mesh.vertices) * 4, dtype=np.float32)
            attribute.data.foreach_get("color", rgba)
            rgba = rgba.reshape(17, 33, 4)
            for channel, name in enumerate(terrain.MASKS[index * 4:index * 4 + 4]):
                np.testing.assert_allclose(rgba[..., channel], expected[name], atol=1e-6, err_msg=name)
        self.assertEqual(mesh.color_attributes.active_color_name, "")
        self.assertEqual(mesh.color_attributes.default_color_name, "")
        scene = bpy.context.scene
        assert scene is not None
        self.assertIn(obj.name, scene.collection.objects)
        # A mask of the wrong shape is refused, leaving no half-built mesh behind.
        meshes = len(bpy.data.meshes)
        with self.assertRaisesRegex(ValueError, "has shape"):
            _ = terrain.to_mesh(field, name="Bad", mask_values={"slope": np.zeros((3, 3), dtype=np.float32)})
        self.assertEqual(len(bpy.data.meshes), meshes)

    def test_lod_step_keeps_the_edges(self) -> None:
        field = terrain.generate((33, 17), cell_size=0.5, seed=1)
        obj = terrain.to_mesh(field, lod_step=5, material_masks=False)
        mesh = obj.data
        assert isinstance(mesh, bpy.types.Mesh)
        # Columns 0, 5, ... 30, 32 and rows 0, 5, 10, 15, 16.
        self.assertEqual(len(mesh.vertices), 8 * 5)
        co = np.empty(len(mesh.vertices) * 3, dtype=np.float32)
        mesh.vertices.foreach_get("co", co)
        co = co.reshape(5, 8, 3)
        np.testing.assert_allclose(co[-1, -1], (8.0, 4.0, field.data[16, 32]), atol=1e-6)
        np.testing.assert_allclose(co[2, 1], (-8.0 + 2.5, -4.0 + 5.0, field.data[10, 5]), atol=1e-6)
        self.assertEqual(len(mesh.color_attributes), 0)
        with self.assertRaises(ValueError):
            _ = terrain.to_mesh(field, lod_step=0)


class ScatterTest(unittest.TestCase):
    def test_scatter_respects_mask_and_spacing(self) -> None:
        field = ramp(64, 48, east=0.25, north=0.1)
        mask = np.zeros((48, 64), dtype=np.float32)
        mask[:, 40:] = 1.0  # east of x = 40 - 31.5 = 8.5 m
        points = terrain.scatter(field, mask, density=2.0, min_distance=1.5, seed=7)
        again = terrain.scatter(field, mask, density=2.0, min_distance=1.5, seed=7)
        np.testing.assert_array_equal(points, again)
        self.assertEqual(points.shape[1], 3)
        self.assertGreater(float(points[:, 0].min()), 7.5, "none where the mask is 0")
        gaps = np.linalg.norm(points[:, None, :2] - points[None, :, :2], axis=-1)
        np.fill_diagonal(gaps, np.inf)
        self.assertGreaterEqual(float(gaps.min()), 1.5)
        # Dense candidates fill the masked strip (23.5 x 47 m): random sequential packing
        # covers about 55% of the area with discs of radius 0.75.
        packed = 0.547 * (23.5 * 47.0) / (math.pi * 0.75 ** 2)
        self.assertGreater(len(points), 0.75 * packed)
        # On the terrain: the ramp's height where each point stands.
        np.testing.assert_allclose(points[:, 2], 0.25 * (points[:, 0] + 31.5) + 0.1 * (points[:, 1] + 23.5),
                                   atol=1e-4)
        # Without spacing, about density x the masked area stay; half the mask, half the points.
        loose = terrain.scatter(field, mask * 0.5, density=1.0, seed=1)
        self.assertAlmostEqual(len(loose) / (0.5 * 23.5 * 47.0), 1.0, delta=0.12)
        self.assertEqual(len(terrain.scatter(field, mask, density=0.0)), 0)

    def test_spacing_grids_agree(self) -> None:
        # Dense spacing grids are flat lists; past a limit, a dict of the cells in use.
        rng = np.random.default_rng(4)
        xs, ys = (rng.random(4000) * 50.0).tolist(), (rng.random(4000) * 30.0 - 10.0).tolist()
        flat = terrain._spaced(xs, ys, 0.8)  # pyright: ignore[reportPrivateUsage]
        limit = terrain._SPACING_GRID_LIMIT  # pyright: ignore[reportPrivateUsage]
        terrain._SPACING_GRID_LIMIT = 0  # pyright: ignore[reportPrivateUsage]
        try:
            sparse = terrain._spaced(xs, ys, 0.8)  # pyright: ignore[reportPrivateUsage]
        finally:
            terrain._SPACING_GRID_LIMIT = limit  # pyright: ignore[reportPrivateUsage]
        np.testing.assert_array_equal(flat, sparse)
        points = np.stack((np.array(xs)[flat], np.array(ys)[flat]), axis=1)
        gaps = np.linalg.norm(points[:, None] - points[None], axis=-1)
        np.fill_diagonal(gaps, np.inf)
        self.assertGreaterEqual(float(gaps.min()), 0.8)
        self.assertGreater(len(flat), 500)

    def test_scatter_bad_input(self) -> None:
        field = ramp(16, 16)
        with self.assertRaises(ValueError):
            _ = terrain.scatter(field, np.ones((8, 8), dtype=np.float32), density=1.0)
        with self.assertRaises(ValueError):
            _ = terrain.scatter(field, np.full((16, 16), 2.0, dtype=np.float32), density=1.0)
        with self.assertRaises(ValueError):
            _ = terrain.scatter(field, np.ones((16, 16), dtype=np.float32), density=-1.0)
        with self.assertRaises(ValueError):
            _ = terrain.scatter(field, np.ones((16, 16), dtype=np.float32), density=1e9)
        with self.assertRaises(ValueError):
            _ = terrain.scatter(field, np.ones((16, 16), dtype=np.float32), density=1e308)


if __name__ == "__main__":
    unittest.main()
