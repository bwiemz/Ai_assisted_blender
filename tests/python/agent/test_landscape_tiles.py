# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# pyright: reportPrivateUsage=false

"""
Landscapes edge to edge: the same ground on both sides, rivers and roads that go on, one sea, and an edge that stays
whatever is done to either.
"""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, override

import addon_utils
import bpy
import numpy as np
import numpy.typing as npt
from agent import landscape
from agent.landscape._there import read_land
from agent.landscape._tiles import OPPOSITE, strip
from agent.landscape.rivers import RIVER, SEA
from agent.landscape.water import SEA_OF

F32 = npt.NDArray[np.float32]
LAND: dict[str, Any] = {"size": 512, "detail": "LOW", "density": 0.2, "rivers": 2, "lakes": 0, "waterfalls": 0, "seed": 3}


def home_of(made: dict[str, Any] | str) -> bpy.types.Collection:
    return bpy.data.collections[made if isinstance(made, str) else made["collection"]]


def build(kind: str = "HILLS", **settings: Any) -> dict[str, Any]:
    return landscape.build(kind, **{**LAND, **settings})


def bare(kind: str = "HILLS", **settings: Any) -> dict[str, Any]:
    """Only its ground, which is quick."""
    return build(kind, **{"density": 0.0, "rivers": 0, **settings})


def mesh_of(obj: bpy.types.Object) -> bpy.types.Mesh:
    assert isinstance(obj.data, bpy.types.Mesh)
    return obj.data


def ground(home: bpy.types.Collection) -> bpy.types.Object:
    return next(obj for obj in home.all_objects if "agent_field" in obj)


def values(mesh: bpy.types.Mesh, name: str) -> F32:
    """A look of the ground, by row and column."""
    attribute: Any = mesh.attributes[name]
    colour = attribute.data_type == 'FLOAT_COLOR'
    out = np.empty((len(mesh.vertices), 4 if colour else 1), dtype=np.float32)
    attribute.data.foreach_get("color" if colour else "value", out.ravel())
    across = round(len(mesh.vertices) ** 0.5)
    return out.reshape(across, across, -1)


def everything(home: bpy.types.Collection) -> dict[str, tuple[bytes, list[float]]]:
    """All a landscape is made of but its sea: what its meshes hold and where they are."""
    bpy.context.view_layer.update()
    held: dict[str, tuple[bytes, list[float]]] = {}
    for obj in home.all_objects:
        if obj.type == 'MESH' and SEA_OF not in obj:
            co = np.empty(3 * len(mesh_of(obj).vertices), dtype=np.float32)
            mesh_of(obj).vertices.foreach_get("co", co)
            held[obj.name] = co.tobytes(), [v for row in obj.matrix_world for v in row]
    return held


def extent(home: bpy.types.Collection) -> npt.NDArray[np.float64] | None:
    """The corners of its sea, in the scene."""
    bpy.context.view_layer.update()
    sea = next((obj for obj in home.all_objects if SEA_OF in obj), None)
    if sea is None:
        return None
    co = np.empty((len(mesh_of(sea).vertices), 3), dtype=np.float32)
    mesh_of(sea).vertices.foreach_get("co", co.ravel())
    at = co[:, :2].astype(np.float64) + np.array(sea.matrix_world.translation[:2])
    return np.array([at.min(0), at.max(0)])


class Clean(unittest.TestCase):
    @override
    def setUp(self) -> None:
        _ = bpy.ops.wm.read_homefile(use_empty=True, use_factory_startup=True)

    def assert_joined(self, first: dict[str, Any] | str, side: str, second: dict[str, Any] | str) -> None:
        """Heights, looks and waters are the same all along the edge, to the last bit, and the ground runs on across it."""
        homes = home_of(first), home_of(second)
        lands = [read_land(home) for home in homes]
        sides = side, OPPOSITE[side]
        with self.subTest(first=homes[0].name, side=side, second=homes[1].name):
            a, b = (strip(land.hf.data, where) for land, where in zip(lands, sides, strict=True))
            np.testing.assert_array_equal(a[0], b[0], err_msg="height")
            for name in ("ground_colour", "warmth"):
                one, other = (strip(values(mesh_of(ground(home)), name), where)[0]
                              for home, where in zip(homes, sides, strict=True))
                np.testing.assert_array_equal(one, other, err_msg=name)
            wet, there = (strip(land.waters.kind, where)[0] for land, where in zip(lands, sides, strict=True))
            np.testing.assert_array_equal(wet, there, err_msg="kind of water")
            # Its surface goes on a little into the bank, which nobody sees and need not match.
            one, other = (strip(land.waters.level, where)[0][wet > 0] for land, where in zip(lands, sides, strict=True))
            np.testing.assert_array_equal(one, other, err_msg="level")
            # As much of a fold there as between two rows of the first land, no crease.
            across = np.abs((a[1] - a[0]) - (b[0] - b[1]))
            inside = np.abs(np.diff(a[1:12], n=2, axis=0))
            self.assertLess(float(across.mean()), 2.5 * float(inside.mean()) + 0.02)

    def assert_one_sea(self, homes: list[str]) -> None:
        """Every piece of the sea is beside the others, and only one goes out to the horizon."""
        found = [(name, box) for name in homes if (box := extent(home_of(name))) is not None]
        far = [name for name, box in found if (box[1] - box[0]).max() > 1000.0]
        self.assertEqual(len(far), 1, found)
        close = [box for name, box in found if name not in far]
        for k, one in enumerate(close):
            for other in close[k + 1:]:
                overlap = np.minimum(one[1], other[1]) - np.maximum(one[0], other[0])
                self.assertLess(float(overlap.min()), 0.01, found)


class ExtendTest(Clean):
    def test_it_runs_on_all_round(self) -> None:
        first = build("ALPINE", villages=1, houses=6, roads=2)
        was = everything(home_of(first))
        made = {side: landscape.extend(side, landscape="Landscape") for side in ("EAST", "NORTH", "WEST", "SOUTH")}
        self.assertEqual(everything(home_of(first)), was)
        self.assertEqual([made[side]["at"] for side in made], [[512, 0, 0], [0, 512, 0], [-512, 0, 0], [0, -512, 0]])
        for side, each in made.items():
            self.assertEqual(each["joins"], {OPPOSITE[side]: "Landscape"})
            self.assert_joined(first, side, each)
        corner = landscape.extend("NORTH", "PLATEAU", landscape="Landscape X1 Y0")
        self.assertEqual(corner["joins"], {"SOUTH": "Landscape X1 Y0", "WEST": "Landscape X0 Y1"})
        self.assert_joined("Landscape X1 Y0", "NORTH", corner)
        self.assert_joined("Landscape X0 Y1", "EAST", corner)
        self.assertEqual(landscape.tiles("Landscape"), {
            "Landscape": [0, 0], "Landscape X1 Y0": [1, 0], "Landscape X0 Y1": [0, 1], "Landscape X-1 Y0": [-1, 0],
            "Landscape X0 Y-1": [0, -1], "Landscape X1 Y1": [1, 1]})

    def test_rivers_and_roads_go_on(self) -> None:
        first = build(rivers=0, density=0.0, painted=[
            {"what": "RIVER", "path": [(-150, 60), (60, 40), (256, 60)]},
            {"what": "ROAD", "path": [(-200, -120), (0, -100), (256, -110)]}])
        self.assertEqual((len(first["rivers"]), len(first["roads"])), (1, 1))
        second = landscape.extend("EAST", "HILLS", rivers=0, villages=0, roads=0)
        self.assert_joined(first, "EAST", second)
        river, = second["rivers"]
        goes = np.array(first["rivers"][0]["mouth"]) - (512, 0, 0)
        ends = np.array([river["source"], river["mouth"]])
        self.assertLess(float(np.linalg.norm(ends - goes, axis=1).min()), 6.0)
        self.assertGreater(river["length"], 60.0)
        wet = [strip(read_land(home_of(made)).waters.kind, side)[0] == RIVER for made, side in ((first, "EAST"), (second, "WEST"))]
        self.assertGreater(int(wet[0].sum()), 0)
        beds = [obj for obj in home_of(second).all_objects if "Road" in obj.name]
        self.assertTrue(beds, "no road goes on")
        starts = np.concatenate([[(obj.matrix_world @ v.co)[:] for v in mesh_of(obj).vertices] for obj in beds])
        self.assertLess(float(np.linalg.norm(starts[:, :2] - (256.0, -110.0), axis=1).min()), 12.0)

    def test_water_never_runs_uphill(self) -> None:
        _ = build("ALPINE", rivers=4, density=0.0)
        for side in ("EAST", "SOUTH"):
            land = read_land(home_of(landscape.extend(side, landscape="Landscape", rivers=3)))
            for river in land.waters.rivers:
                self.assertLessEqual(float(np.diff(river.course[:, 2]).max()), 1e-3, side)
                self.assertGreater(river.length, 4.0 * float(river.width.max()), side)

    def test_one_sea(self) -> None:
        first = bare("COAST")
        for side, kind in (("EAST", None), ("WEST", "ISLANDS"), ("NORTH", "HILLS")):
            made = landscape.extend(side, kind, landscape="Landscape")
            self.assertEqual(made["sea_level"], first["sea_level"])
            self.assert_joined(first, side, made)
        self.assertTrue((read_land(home_of(first)).waters.kind == SEA).any())
        self.assert_one_sea(["Landscape", "Landscape X1 Y0", "Landscape X-1 Y0", "Landscape X0 Y1"])
        _ = landscape.remove("Landscape")  # the others keep their horizon
        self.assertGreater(max(float((box[1] - box[0]).max()) for name in ("Landscape X1 Y0", "Landscape X-1 Y0", "Landscape X0 Y1")
                               if (box := extent(home_of(name))) is not None), 5000.0)

    def test_a_sea_below_a_land_without_one(self) -> None:
        first = bare()
        with self.assertRaisesRegex(ValueError, "would flood 'Landscape'"):
            _ = landscape.extend("EAST", sea_level=first["relief"][0] + 5.0)
        self.assertNotIn("Landscape X1 Y0", bpy.data.collections)
        made = landscape.extend("SOUTH", "COAST")
        self.assertLess(made["sea_level"], first["relief"][0])
        self.assert_joined(first, "SOUTH", made)
        with self.assertRaisesRegex(ValueError, "the sea beside it stands at"):
            _ = landscape.extend("EAST", landscape="Landscape", sea_level=0.0)

    def test_its_settings(self) -> None:
        first = bare(climate="BOREAL", sky=True, season="AUTUMN")
        suns = sum(obj.type == 'LIGHT' for obj in bpy.data.objects)
        second = landscape.extend("EAST")
        was, kept = (landscape.settings_of(made["collection"]) for made in (first, second))
        self.assertEqual((kept["climate"], kept["rivers"], kept["density"]), ("BOREAL", 0, 0.0))
        self.assertEqual(kept["season"], was["season"])
        self.assertNotEqual(kept["seed"], was["seed"])
        self.assertEqual(sum(obj.type == 'LIGHT' for obj in bpy.data.objects), suns)
        third = landscape.extend("EAST", "DUNES", landscape=second["terrain"], climate="ARID", name="Sands", seed=8)
        self.assertEqual((third["collection"], third["kind"], third["at"]), ("Sands", "DUNES", [1024, 0, 0]))
        self.assertEqual(landscape.settings_of("Sands")["seed"], 8)
        self.assert_joined(second, "EAST", third)
        self.assertEqual(landscape.tiles("Sands"), {"Landscape": [-2, 0], "Landscape X1 Y0": [-1, 0], "Sands": [0, 0]})


class EdgeTest(Clean):
    """What is done to either afterwards leaves the edge as it is."""

    def test_built_again_between_others(self) -> None:
        _ = build()
        for side in ("EAST", "WEST"):
            _ = landscape.extend(side, landscape="Landscape")
        was = [everything(home_of(name)) for name in ("Landscape X1 Y0", "Landscape X-1 Y0")]
        made = landscape.change("Landscape", kind="ALPINE", seed=77, relief=90.0)
        self.assertEqual((made["collection"], made["at"]), ("Landscape", [0.0, 0.0, 0.0]))
        self.assertEqual(made["joins"], {"EAST": "Landscape X1 Y0", "WEST": "Landscape X-1 Y0"})
        self.assertEqual([everything(home_of(name)) for name in ("Landscape X1 Y0", "Landscape X-1 Y0")], was)
        for side, name in (("EAST", "Landscape X1 Y0"), ("WEST", "Landscape X-1 Y0")):
            self.assert_joined(made, side, name)
        with self.assertRaisesRegex(ValueError, "must keep its size and detail"):
            _ = landscape.change("Landscape", size=400)
        _ = landscape.change("Landscape X1 Y0", seed=5)
        self.assertEqual(landscape.tiles("Landscape")["Landscape X1 Y0"], [1, 0])
        self.assert_joined("Landscape", "EAST", "Landscape X1 Y0")

    def test_a_part_made_anew_and_layers_stop_short_of_it(self) -> None:
        first = build()
        second = landscape.extend("EAST")
        anew = landscape.regenerate("MOUNTAINS", {"at": (230, 40), "radius": 110}, landscape="Landscape", relief=40)
        self.assertGreater(anew["moved"], 10.0)
        self.assert_joined(first, "EAST", second)
        laid = landscape.layer("Hill", "RAISE", {"at": (-240, -60), "radius": 90}, landscape="Landscape X1 Y0", height=20)
        self.assertGreater(laid["moved"], 10.0)
        self.assert_joined(first, "EAST", second)
        third = landscape.extend("NORTH", landscape="Landscape X1 Y0", seed=21)
        self.assert_joined(second, "NORTH", third)

    def test_a_side_open_to_nothing_is_free(self) -> None:
        home = home_of(bare())
        _ = landscape.extend("EAST")
        was = read_land(home).hf.data.copy()
        _ = landscape.regenerate("MOUNTAINS", {"at": (-256, 0), "radius": 100}, landscape=home, relief=40)
        self.assertGreater(float(np.abs(strip(read_land(home).hf.data, "WEST")[0] - strip(was, "WEST")[0]).max()), 3.0)

    def test_moved_together_and_saved(self) -> None:
        _ = bare()
        _ = landscape.extend("EAST")
        for obj in bpy.data.objects:
            if obj.parent is None:
                obj.location = (obj.location.x + 40.0, obj.location.y, obj.location.z + 3.0)
        with TemporaryDirectory(prefix="agent_tiles_") as folder:
            path = str(Path(folder) / "tiles.blend")
            _ = bpy.ops.wm.save_as_mainfile(filepath=path)
            _ = bpy.ops.wm.open_mainfile(filepath=path)
        made = landscape.extend("EAST", landscape="Landscape X1 Y0")
        self.assertEqual((made["collection"], made["at"]), ("Landscape X2 Y0", [1064.0, 0.0, 3.0]))
        self.assert_joined("Landscape X1 Y0", "EAST", made)

    def test_taken_apart_they_are_alone(self) -> None:
        _ = bare()
        second = landscape.extend("EAST")
        for obj in home_of(second).all_objects:
            obj.location.y += 100.0
        self.assertEqual(landscape.tiles("Landscape"), {"Landscape": [0, 0]})
        self.assertEqual(landscape.change("Landscape", seed=9)["joins"], {})


class MistakeTest(Clean):
    def test_they_change_nothing(self) -> None:
        with self.assertRaisesRegex(ValueError, "no landscape"):
            _ = landscape.extend("EAST")
        home = home_of(bare())
        _ = landscape.extend("EAST")
        there = sorted(obj.name for obj in bpy.data.objects)
        settings: tuple[tuple[str, dict[str, Any], str], ...] = (
            ("UP", {}, "side must be one of"),
            ("EASTT", {}, "EAST"),
            ("EAST", {}, "lies east of 'Landscape' already"),
            ("WEST", {"kind": "ALPS"}, "kind"),
            ("WEST", {"size": 300}, "must have the size"),
            ("WEST", {"detail": "HIGH"}, "must have the detail"),
            ("WEST", {"river": 2}, "no setting 'river'"),
            ("WEST", {"at": (0, 0)}, "no setting 'at'"),
            ("WEST", {"replace": True}, "no setting 'replace'"),
        )
        for side, given, says in settings:
            with self.subTest(side, **given), self.assertRaisesRegex(ValueError, says):
                _ = landscape.extend(side, landscape=home, **given)
        ground(home).rotation_euler.z = 0.3
        with self.assertRaisesRegex(ValueError, "turned or scaled"):
            _ = landscape.extend("WEST", landscape=home)
        self.assertEqual(sorted(obj.name for obj in bpy.data.objects), there)

    def test_a_place_that_is_none(self) -> None:
        for at, says in (((1.0,), "at must be"), ((0.0, float("nan")), "at must be"), (("a", 0.0), "at must be")):
            with self.subTest(at), self.assertRaisesRegex((TypeError, ValueError), says):
                _ = bare(at=at)
        self.assertFalse(bpy.data.objects)
        made = bare(at=(300, -50, 4))
        self.assertEqual((made["at"], ground(home_of(made)).location[:]), ([300, -50, 4], (300, -50, 4)))


class PanelTest(Clean):
    def test_more_land_from_the_panel(self) -> None:
        _ = addon_utils.enable("agent_bridge", default_set=False)
        home = home_of(bare())
        scene = bpy.context.scene
        assert scene is not None
        given: Any = getattr(scene, "agent_landscape")  # noqa: B009 (the add-on registers it)
        operator: Any = getattr(bpy.ops, "agent_bridge")  # noqa: B009 (the add-on registers it)
        self.assertEqual(operator.landscape_extend(side="NORTH"), {'FINISHED'})
        self.assertEqual(landscape.settings_of("Landscape X0 Y1")["kind"], "HILLS")
        given.beside = "DUNES"  # of the last, which is selected now
        self.assertEqual(operator.landscape_extend(side="EAST"), {'FINISHED'})
        self.assertEqual(landscape.settings_of("Landscape X1 Y1")["kind"], "DUNES")
        assert bpy.context.view_layer is not None
        bpy.context.view_layer.objects.active = ground(home)
        with self.assertRaisesRegex(RuntimeError, "already"):
            _ = operator.landscape_extend(side="NORTH")


if __name__ == "__main__":
    unittest.main()
