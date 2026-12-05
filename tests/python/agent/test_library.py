# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""The asset library (``agent.library``): assets added with their facts, searched, compared, loaded
and removed; its catalogs read by Blender."""

import json
import re
import shutil
import tempfile
import unittest
from pathlib import Path
from typing import Any, ClassVar, cast, override

import bmesh
import bpy
import numpy as np
from agent import library

UUID = r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}"


def mesh_object(name: str, build: Any, location: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> bpy.types.Object:
    """A mesh object made by ``build(bm)``."""
    bm = bmesh.new()
    build(bm)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    obj.location = location
    bpy.context.collection.objects.link(obj)
    return obj


def cylinder(name: str, radius: float, depth: float, location: tuple[float, float, float] = (0.0, 0.0, 0.0)
             ) -> bpy.types.Object:
    def build(bm: bmesh.types.BMesh) -> None:
        _ = bmesh.ops.create_cone(bm, cap_ends=True, segments=16, radius1=radius, radius2=radius, depth=depth)
    return mesh_object(name, build, location)


def cube(name: str, size: tuple[float, float, float], location: tuple[float, float, float] = (0.0, 0.0, 0.0)
         ) -> bpy.types.Object:
    def build(bm: bmesh.types.BMesh) -> None:
        _ = bmesh.ops.create_cube(bm, size=1.0)
        for vert in bm.verts:
            vert.co = (vert.co.x * size[0], vert.co.y * size[1], vert.co.z * size[2])
    return mesh_object(name, build, location)


def ball(name: str, radius: float, location: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> bpy.types.Object:
    def build(bm: bmesh.types.BMesh) -> None:
        _ = bmesh.ops.create_uvsphere(bm, u_segments=16, v_segments=8, radius=radius)
    return mesh_object(name, build, location)


def triangles(objects: list[bpy.types.Object]) -> int:
    total = 0
    for obj in objects:
        mesh = cast(bpy.types.Mesh, obj.data)
        mesh.calc_loop_triangles()
        total += len(mesh.loop_triangles)
    return total


def catalogs(root: Path) -> dict[str, str]:
    """The catalog file's {path: UUID}."""
    found: dict[str, str] = {}
    for line in (root / "blender_assets.cats.txt").read_text(encoding="utf-8").splitlines():
        if line and not line.startswith("#") and not line.startswith("VERSION"):
            uuid, path, _simple = line.split(":", 2)
            found[path] = uuid
    return found


class LibraryTest(unittest.TestCase):
    root: ClassVar[Path]  # set per test in setUp

    @override
    def setUp(self) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        type(self).root = Path(tempfile.mkdtemp(prefix="agent_library_test_")) / "lib"
        self.addCleanup(shutil.rmtree, self.root.parent, True)

    def five(self, shelf: library.Library) -> dict[str, list[bpy.types.Object]]:
        """Five assets in the library: their objects by name."""
        lamp = [cylinder("LampPost", 0.08, 4.0, (0.0, 0.0, 2.0)), ball("LampHead", 0.3, (0.0, 0.0, 4.1))]
        glass = bpy.data.materials.new("LampGlass")
        cast(bpy.types.Mesh, lamp[1].data).materials.append(glass)
        bench = [cube("BenchSeat", (1.6, 0.5, 0.1), (10.0, 0.0, 0.45)), cube("BenchBack", (1.6, 0.08, 0.5), (10.0, 0.22, 0.75))]
        desk = [cylinder("DeskStem", 0.02, 0.4, (20.0, 0.0, 0.2)), ball("DeskShade", 0.12, (20.0, 0.0, 0.42))]
        tree = [cylinder("Trunk", 0.25, 3.0, (30.0, 0.0, 1.5)), ball("Crown", 1.6, (30.0, 0.0, 4.0))]
        house = [cube("House", (8.0, 6.0, 5.0), (40.0, 0.0, 2.5))]
        _ = shelf.add(lamp, name="StreetLamp", kind="prop", tags=["street", "light"],
                      description="A cast iron street lamp on a tall post", catalog="props/street")
        _ = shelf.add(bench, name="Bench", kind="prop", tags=["street", "seat"], description="A park bench",
                      catalog="props/street")
        _ = shelf.add(desk, name="DeskLamp", kind="prop", tags=["interior", "light"], description="A small desk lamp",
                      catalog="props/interior")
        _ = shelf.add(tree, name="OakTree", kind="foliage", tags=["nature"], description="A round oak tree")
        _ = shelf.add(house, name="House", kind="building", tags=["town"], description="A plain town house")
        return {"StreetLamp": lamp, "Bench": bench, "DeskLamp": desk, "OakTree": tree, "House": house}

    def test_add_and_search(self) -> None:
        shelf = library.Library(str(self.root))
        objects, collections = len(bpy.data.objects), len(bpy.data.collections)
        made = self.five(shelf)
        # The scene is as it was: nothing new, nothing marked as an asset.
        self.assertEqual((len(bpy.data.objects), len(bpy.data.collections)), (objects + 9, collections))
        self.assertTrue(all(obj.asset_data is None for obj in bpy.data.objects))
        # Files and facts.
        entry = next(e for e in shelf.entries if e["name"] == "StreetLamp")
        self.assertTrue((self.root / "assets" / "StreetLamp.blend").is_file())
        thumb = self.root / "thumbs" / "StreetLamp.png"
        self.assertTrue(thumb.is_file())
        picture = bpy.data.images.load(str(thumb))
        size = np.zeros(2, dtype=np.int32)
        picture.size.foreach_get(size)
        width, height = int(size[0]), int(size[1])
        pixels = np.zeros(width * height * 4, dtype=np.float32)
        picture.pixels.foreach_get(pixels)
        pixels = pixels.reshape(-1, 4)
        self.assertGreater(float(np.ptp(pixels[:, :3], axis=0).max()), 0.2)  # something drawn, not one flat colour
        bpy.data.images.remove(picture)
        self.assertEqual(entry["triangles"], triangles(made["StreetLamp"]))
        np.testing.assert_allclose(entry["bounds"]["size"], (0.6, 0.6, 4.4), atol=1e-4)
        self.assertEqual(entry["materials"], ["LampGlass"])
        self.assertEqual((entry["kind"], entry["tags"], entry["catalog"]), ("prop", ["street", "light"], "props/street"))
        self.assertRegex(entry["hash"], r"^[0-9a-f]{64}$")
        # Search: the text ranks, the filters cut.
        found = shelf.search("street lamp")
        self.assertEqual(found[0]["name"], "StreetLamp")
        self.assertEqual({e["name"] for e in found}, {"StreetLamp", "Bench", "DeskLamp"})
        self.assertGreater(found[0]["score"], found[1]["score"])
        self.assertEqual([e["name"] for e in shelf.search(kind="foliage")], ["OakTree"])
        self.assertEqual(sorted(e["name"] for e in shelf.search(tags=["light"])), ["DeskLamp", "StreetLamp"])
        self.assertEqual([e["name"] for e in shelf.search("lamp", tags=["Interior"])], ["DeskLamp"])
        self.assertEqual([e["name"] for e in shelf.search(max_triangles=12)], ["House"])
        self.assertEqual(sorted(e["name"] for e in shelf.search(size=(3.0, 6.0))), ["OakTree", "StreetLamp"])
        self.assertEqual(len(shelf.search(limit=2)), 2)
        self.assertEqual(shelf.search("submarine"), [])
        # Another Library on the same folder reads the same index.
        self.assertEqual([e["name"] for e in library.Library(str(self.root)).search("bench")], ["Bench"])
        # Bad input names itself and changes nothing.
        before = (self.root / "index.json").read_text(encoding="utf-8")
        spare = [cube("Spare", (1.0, 2.0, 3.0))]
        cases: list[tuple[Any, dict[str, Any], str]] = [
            (spare, {"name": ""}, "name"), (spare, {"name": "a/b"}, "name"), (spare, {"name": "Bench"}, "name"),
            (spare, {"kind": 3}, "kind"), (spare, {"tags": "street"}, "tags"), (spare, {"tags": [""]}, "tags"),
            (spare, {"catalog": "props//x"}, "catalog"), (spare, {"description": None}, "description"),
            ([bpy.data.objects.new("Empty", None)], {}, "objects"), ("Missing", {}, "objects"),
        ]
        for value, options, message in cases:
            with self.subTest(options=options), self.assertRaisesRegex((TypeError, ValueError), message):
                _ = shelf.add(value, **{"name": "Spare", "kind": "prop", **options})
        self.assertEqual((self.root / "index.json").read_text(encoding="utf-8"), before)
        self.assertFalse((self.root / "assets" / "Spare.blend").exists())
        searches: list[tuple[dict[str, Any], str]] = [
            ({"query": 3}, "query"), ({"kind": 3}, "kind"), ({"tags": "light"}, "tags"),
            ({"max_triangles": -1}, "max_triangles"), ({"size": (5.0, 1.0)}, "size"), ({"limit": 0}, "limit"),
        ]
        for options, message in searches:
            with self.subTest(options=options), self.assertRaisesRegex((TypeError, ValueError), message):
                _ = shelf.search(**options)
        with self.assertRaisesRegex(ValueError, "root"):
            _ = library.Library("")

    def test_collection_stays_as_it_was(self) -> None:
        shelf = library.Library(str(self.root))
        group = bpy.data.collections.new("Kiosk")
        bpy.context.scene.collection.children.link(group)
        for obj in (cube("KioskBox", (2.0, 2.0, 2.5)), cube("KioskRoof", (2.4, 2.4, 0.2), (0.0, 0.0, 1.35))):
            bpy.context.collection.objects.unlink(obj)
            group.objects.link(obj)
        entry = shelf.add(group, name="Kiosk", kind="building", tags=["street"])
        self.assertIsNone(group.asset_data)  # the file's own collection is not left marked
        self.assertEqual(entry["collection"], "Kiosk")
        self.assertEqual(len(shelf.search("kiosk")), 1)

    def test_duplicate_rejected(self) -> None:
        shelf = library.Library(str(self.root))
        lamp = [cylinder("LampPost", 0.08, 4.0, (0.0, 0.0, 2.0)), ball("LampHead", 0.3, (0.0, 0.0, 4.1))]
        _ = shelf.add(lamp, name="StreetLamp", kind="prop")
        before = (self.root / "index.json").read_text(encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "StreetLamp"):
            _ = shelf.add(lamp, name="AnotherLamp", kind="prop")
        # The same geometry moved elsewhere is the same asset.
        moved = [cylinder("Post2", 0.08, 4.0, (7.0, 3.0, 2.0)), ball("Head2", 0.3, (7.0, 3.0, 4.1))]
        with self.assertRaisesRegex(ValueError, "StreetLamp"):
            _ = shelf.add(moved, name="MovedLamp", kind="prop")
        self.assertEqual((self.root / "index.json").read_text(encoding="utf-8"), before)
        self.assertEqual(sorted(p.name for p in (self.root / "assets").iterdir()), ["StreetLamp.blend"])
        # Other geometry is welcome.
        _ = shelf.add([ball("Taller", 0.5, (0.0, 0.0, 4.1))], name="Globe", kind="prop")
        self.assertEqual(len(shelf.entries), 2)

    def test_load_links(self) -> None:
        shelf = library.Library(str(self.root))
        _ = self.five(shelf)
        bpy.ops.wm.read_factory_settings(use_empty=True)
        linked = shelf.load("StreetLamp")
        self.assertIsInstance(linked, bpy.types.Collection)
        self.assertIsNotNone(linked.library)
        self.assertEqual(sorted(o.name for o in linked.all_objects), ["LampHead", "LampPost"])
        self.assertIs(shelf.load("StreetLamp"), linked)  # loaded once
        local = shelf.load("Bench", link=False)
        self.assertIsNone(local.library)
        self.assertEqual(sorted(o.name for o in local.all_objects), ["BenchBack", "BenchSeat"])
        with self.assertRaisesRegex(ValueError, "Submarine"):
            _ = shelf.load("Submarine")

    def test_similar(self) -> None:
        shelf = library.Library(str(self.root))
        _ = self.five(shelf)
        post = [cylinder("Pole", 0.1, 5.0, (60.0, 0.0, 2.5)), ball("Top", 0.35, (60.0, 0.0, 5.1))]
        found = shelf.similar(post, k=2)
        self.assertEqual(found[0]["name"], "StreetLamp")
        self.assertEqual(len(found), 2)
        self.assertLessEqual(found[0]["distance"], found[1]["distance"])
        self.assertNotIn("House", [e["name"] for e in shelf.similar("StreetLamp", k=2)])
        self.assertNotIn("StreetLamp", [e["name"] for e in shelf.similar("StreetLamp", k=4)])  # not itself
        for value, options, message in (("Submarine", {}, "Submarine"), ("StreetLamp", {"k": 0}, "k")):
            with self.subTest(value=value), self.assertRaisesRegex((TypeError, ValueError), message):
                _ = shelf.similar(value, **options)

    def test_remove(self) -> None:
        shelf = library.Library(str(self.root))
        _ = self.five(shelf)
        shelf.remove("Bench")
        self.assertFalse((self.root / "assets" / "Bench.blend").exists())
        self.assertFalse((self.root / "thumbs" / "Bench.png").exists())
        self.assertNotIn("Bench", [e["name"] for e in shelf.search("bench")])
        self.assertEqual(len(shelf.entries), 4)
        with self.assertRaisesRegex(ValueError, "Bench"):
            shelf.remove("Bench")

    def test_catalog_readable(self) -> None:
        shelf = library.Library(str(self.root))
        _ = self.five(shelf)
        text = (self.root / "blender_assets.cats.txt").read_text(encoding="utf-8")
        self.assertIn("VERSION 1", text.splitlines())
        written = catalogs(self.root)
        self.assertEqual(sorted(written), ["props", "props/interior", "props/street"])
        self.assertTrue(all(re.fullmatch(UUID, uuid) for uuid in written.values()))
        entry = next(e for e in shelf.entries if e["name"] == "StreetLamp")
        self.assertEqual(entry["catalog_id"], written["props/street"])
        linked = shelf.load("StreetLamp")
        self.assertIsNotNone(linked.asset_data)
        self.assertEqual(cast(bpy.types.AssetMetaData, linked.asset_data).catalog_id, written["props/street"])
        # Blender reads the file and writes it back: with the root as an asset library, saving a
        # brush asset into "props/street" finds our catalog (its UUID), and a new sub-catalog is
        # written beside ours. (catalogs_save needs an Asset Browser, which a background Blender
        # has not; saving a brush asset runs the same catalog service.)
        _ = bpy.ops.preferences.asset_library_add(directory=str(self.root))
        here = next(lib.name for lib in bpy.context.preferences.filepaths.asset_libraries
                    if Path(lib.path) == self.root)
        bpy.context.view_layer.objects.active = bpy.data.objects["House"]
        _ = bpy.ops.object.mode_set(mode='SCULPT')
        _ = bpy.ops.brush.asset_save_as(name="CatalogProbe", asset_library_reference=here, catalog_path="props/street")
        brush = bpy.context.tool_settings.sculpt.brush
        assert brush is not None and brush.asset_data is not None
        self.assertEqual(brush.asset_data.catalog_id, written["props/street"])
        _ = bpy.ops.brush.asset_save_as(name="CatalogProbe2", asset_library_reference=here,
                                        catalog_path="props/street/brushes")
        _ = bpy.ops.object.mode_set(mode='OBJECT')
        merged = catalogs(self.root)
        self.assertEqual(sorted(merged), ["props", "props/interior", "props/street", "props/street/brushes"])
        self.assertEqual({path: uuid for path, uuid in merged.items() if path in written}, written)
        # A later add reads Blender's version and adds to it.
        _ = shelf.add([cube("Crate", (1.0, 1.0, 1.0))], name="Crate", kind="prop", catalog="props/street/boxes")
        self.assertEqual(catalogs(self.root), {**merged, "props/street/boxes": catalogs(self.root)["props/street/boxes"]})
        self.assertEqual(json.loads((self.root / "index.json").read_text(encoding="utf-8"))["format"],
                         library.LIBRARY_FORMAT)


if __name__ == "__main__":
    _ = unittest.main()
