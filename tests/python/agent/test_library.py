# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""The asset library (``agent.library``): assets added with their facts, searched, compared, loaded
and removed; its catalogs read by Blender."""

import json
import os
import re
import shutil
import stat
import tempfile
import unittest
from pathlib import Path
from typing import Any, ClassVar, cast, override
from unittest import mock

import agent._mcp
import bmesh
import bpy
import numpy as np
from agent import library, snapshot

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


def listing(root: Path) -> dict[str, bytes]:
    """Every file under ``root`` (its path from root) with its bytes; {} when there is no folder."""
    if not root.exists():
        return {}
    return {str(p.relative_to(root)): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}


def stored(collection: bpy.types.Collection) -> tuple[str, str, list[str]] | None:
    """A collection's asset mark: (catalog_id, description, tags), or None when it has none."""
    data = collection.asset_data
    return None if data is None else (data.catalog_id, data.description, [t.name for t in data.tags])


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
                _ = shelf.add(value, **cast(dict[str, Any], {"name": "Spare", "kind": "prop", **options}))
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

    def test_collection_keeps_its_fake_user(self) -> None:
        """A collection kept by a fake user in no scene keeps it: marking an asset sets a fake user
        and clearing the mark takes it away, which would leave it to be purged on save."""
        shelf = library.Library(str(self.root))
        group = bpy.data.collections.new("Stall")
        group.use_fake_user = True
        obj = cube("StallBox", (1.0, 1.0, 1.0))
        bpy.context.collection.objects.unlink(obj)
        group.objects.link(obj)
        _ = shelf.add(group, name="Stall", kind="building")
        self.assertIsNone(group.asset_data)
        self.assertTrue(group.use_fake_user)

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
        self.assertIsNone(local.asset_data)  # a local copy is the file's own, not an asset
        self.assertFalse(local.use_fake_user)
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

    def test_failed_add_leaves_the_folder(self) -> None:
        # A failure after the asset file is written leaves the folder (catalogs included) and the
        # collection's own asset mark as they were.
        shelf = library.Library(str(self.root))
        _ = shelf.add([cube("Crate", (1.0, 1.0, 1.0))], name="Crate", kind="prop", catalog="props")
        group = bpy.data.collections.new("Shed")
        bpy.context.scene.collection.children.link(group)
        shed = cube("ShedBox", (2.0, 3.0, 2.5))
        bpy.context.collection.objects.unlink(shed)
        group.objects.link(shed)
        group.asset_mark()
        data = cast(bpy.types.AssetMetaData, group.asset_data)
        data.description = "mine"
        _ = data.tags.new("own")
        mark = stored(group)
        before = listing(self.root)
        with mock.patch.object(library.Library, "_write_index", side_effect=OSError("disk full")), \
                self.assertRaisesRegex(OSError, "disk full"):
            _ = shelf.add(group, name="Shed", kind="building", catalog="buildings/sheds")
        self.assertEqual(listing(self.root), before)
        self.assertEqual(stored(group), mark)
        # A new root, its parents new too: nothing of them is left.
        deep = self.root.parent / "new" / "deeper" / "lib"
        with mock.patch.object(library, "multiview", side_effect=RuntimeError("no GPU")), \
                self.assertRaisesRegex(RuntimeError, "no GPU"):
            _ = library.Library(str(deep)).add([cube("Barrel", (0.6, 0.6, 1.0))], name="Barrel", kind="prop")
        self.assertFalse((self.root.parent / "new").exists())
        # A vertex that is no number is refused by the argument's name, before anything is written.
        bad = cube("Bad", (1.0, 1.0, 1.0))
        cast(bpy.types.Mesh, bad.data).vertices[0].co = (float("nan"), 0.0, 0.0)
        with self.assertRaisesRegex(ValueError, "objects_or_collection"):
            _ = shelf.add([bad], name="Bad", kind="prop")
        self.assertEqual(listing(self.root), before)
        # A file already where the asset would go, not in the index, is not overwritten.
        (self.root / "assets" / "Spare.blend").write_bytes(b"keep")
        before = listing(self.root)
        with self.assertRaisesRegex(ValueError, "Spare"):
            _ = shelf.add([cube("Spare", (1.0, 2.0, 3.0))], name="Spare", kind="prop")
        self.assertEqual(listing(self.root), before)

    def test_two_libraries_on_one_folder(self) -> None:
        # Another Library adds to the folder while this one draws its thumbnail: both assets are
        # kept, and both catalogs.
        first, second = library.Library(str(self.root)), library.Library(str(self.root))
        drawn = snapshot.multiview
        calls: list[int] = []

        def draw(*args: Any, **kwargs: Any) -> Any:
            calls.append(1)
            if len(calls) == 1:
                _ = second.add([cube("Other", (1.0, 2.0, 0.5), (5.0, 0.0, 0.0))], name="Other", kind="prop",
                               catalog="b/c")
            return drawn(*args, **kwargs)

        with mock.patch.object(library, "multiview", side_effect=draw):
            _ = first.add([cube("Mine", (0.5, 0.5, 2.0))], name="Mine", kind="prop", catalog="a")
        self.assertEqual(sorted(e["name"] for e in library.Library(str(self.root)).entries), ["Mine", "Other"])
        self.assertEqual(sorted(catalogs(self.root)), ["a", "b", "b/c"])

    def test_damaged_index(self) -> None:
        # A hand-edited index is refused, naming it, and never sends a file outside the folder.
        shelf = library.Library(str(self.root))
        _ = self.five(shelf)
        victim = self.root.parent / "victim.txt"
        _ = victim.write_text("keep", encoding="utf-8")
        index = json.loads((self.root / "index.json").read_text(encoding="utf-8"))
        bench = next(e for e in index["entries"] if e["name"] == "Bench")
        others = [e for e in index["entries"] if e is not bench]
        damaged = [
            {**index, "entries": [*others, {**bench, "file": "../victim.txt"}]},
            {**index, "entries": [*others, {**bench, "thumbnail": str(victim)}]},
            {**index, "entries": [*others, {k: v for k, v in bench.items() if k != "hash"}]},
            {**index, "entries": [*others, {**bench, "shape": bench["shape"][:3]}]},
            {**index, "entries": [*others, {**bench, "shape": [float("nan"), *bench["shape"][1:]]}]},
            {**index, "entries": [*others, {**bench, "tags": "street"}]},
            {**index, "entries": "Bench"},
        ]
        for value in damaged:
            _ = (self.root / "index.json").write_text(json.dumps(value), encoding="utf-8")
            with self.subTest(index=json.dumps(value)[-120:]):
                with self.assertRaisesRegex(ValueError, "index.json"):
                    shelf.remove("Bench")
                with self.assertRaisesRegex(ValueError, "index.json"):
                    _ = shelf.search("bench")
        self.assertEqual(victim.read_text(encoding="utf-8"), "keep")
        self.assertTrue((self.root / "assets" / "Bench.blend").is_file())

    def test_files_readable_by_others(self) -> None:
        # The library's files get the usual permissions (a shared folder stays readable).
        shelf = library.Library(str(self.root))
        _ = shelf.add([cube("Crate", (1.0, 1.0, 1.0))], name="Crate", kind="prop", catalog="props")
        mask = os.umask(0)
        _ = os.umask(mask)
        for name in ("index.json", "blender_assets.cats.txt", "assets/Crate.blend", "thumbs/Crate.png"):
            self.assertEqual(stat.S_IMODE((self.root / name).stat().st_mode), 0o666 & ~mask, name)

    def test_unsaved_image_refused(self) -> None:
        # An image whose pixels are only in memory would be written blank: refused until packed.
        shelf = library.Library(str(self.root))
        crate = cube("Crate", (1.0, 1.0, 1.0))
        image = bpy.data.images.new("Bake", 8, 8)
        image.pixels.foreach_set(np.full(8 * 8 * 4, 0.5, dtype=np.float32))  # pyright: ignore[reportArgumentType] (takes any buffer)
        material = bpy.data.materials.new("CrateWood")
        material.use_nodes = True
        tree = material.node_tree
        assert tree is not None
        texture = tree.nodes.new("ShaderNodeTexImage")
        assert isinstance(texture, bpy.types.ShaderNodeTexImage)
        texture.image = image
        cast(bpy.types.Mesh, crate.data).materials.append(material)
        self.assertTrue(image.is_dirty)
        with self.assertRaisesRegex(ValueError, "Bake"):
            _ = shelf.add([crate], name="Crate", kind="prop")
        self.assertFalse((self.root / "assets" / "Crate.blend").exists())
        image.pack()
        self.assertEqual(shelf.add([crate], name="Crate", kind="prop")["images"], ["Bake"])

    def test_facts_of_objects_outside_the_view_layer(self) -> None:
        # Objects in a collection not in the scene, an excluded one, or disabled in viewports are
        # measured as evaluated (modifiers) where they stand; all is left as it was. Outline
        # shells (snapshot's skip attribute) are not counted.
        shelf = library.Library(str(self.root))
        collections = len(bpy.data.collections)

        def smoothed(name: str, size: tuple[float, float, float], at: tuple[float, float, float]
                     ) -> bpy.types.Object:
            obj = cube(name, size, at)
            _ = obj.modifiers.new("Smooth", 'SUBSURF')
            return obj

        def centre(entry: dict[str, Any]) -> Any:
            return (np.array(entry["bounds"]["min"]) + np.array(entry["bounds"]["max"])) / 2.0

        store = bpy.data.collections.new("Store")  # in no scene
        crate = smoothed("Crate", (1.0, 1.0, 1.0), (3.0, 0.0, 0.5))
        bpy.context.collection.objects.unlink(crate)
        store.objects.link(crate)
        entry = shelf.add(store, name="Crate", kind="prop")
        self.assertEqual(entry["triangles"], 48)
        np.testing.assert_allclose(centre(entry), (3.0, 0.0, 0.5), atol=1e-4)
        shed = bpy.data.collections.new("Shed")
        bpy.context.scene.collection.children.link(shed)
        box = smoothed("ShedBox", (2.0, 2.0, 2.0), (8.0, 0.0, 1.0))
        bpy.context.collection.objects.unlink(box)
        shed.objects.link(box)
        layer = bpy.context.view_layer.layer_collection.children["Shed"]
        layer.exclude = True
        entry = shelf.add(shed, name="Shed", kind="building")
        self.assertEqual(entry["triangles"], 48)
        np.testing.assert_allclose(centre(entry), (8.0, 0.0, 1.0), atol=1e-4)
        self.assertTrue(layer.exclude)
        post = smoothed("Post", (0.2, 0.2, 3.0), (12.0, 0.0, 1.5))
        post.hide_viewport = True
        entry = shelf.add([post], name="Post", kind="prop")
        self.assertEqual(entry["triangles"], 48)
        np.testing.assert_allclose(centre(entry), (12.0, 0.0, 1.5), atol=1e-4)
        self.assertTrue(post.hide_viewport)
        self.assertEqual(len(bpy.data.collections), collections + 2)  # Store and Shed: nothing left over

        def shelled(bm: bmesh.types.BMesh) -> None:
            _ = bmesh.ops.create_cube(bm, size=1.0)
            _ = bmesh.ops.create_cube(bm, size=1.2)

        outlined = mesh_object("Outlined", shelled, (20.0, 0.0, 0.5))
        mesh = cast(bpy.types.Mesh, outlined.data)
        skip = mesh.attributes.new("agent_snapshot_skip", 'BOOLEAN', 'POINT')
        skip.data.foreach_set("value", [False] * 8 + [True] * 8)  # pyright: ignore[reportAttributeAccessIssue] (a boolean attribute's data)
        entry = shelf.add([outlined], name="Outlined", kind="prop")
        self.assertEqual(entry["triangles"], 12)
        np.testing.assert_allclose(entry["bounds"]["size"], (1.0, 1.0, 1.0), atol=1e-5)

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


def saved_image(name: str, path: Path) -> bpy.types.Image:
    """A small image saved at ``path``."""
    image = bpy.data.images.new(name, 4, 4)
    image.filepath_raw = str(path)
    image.file_format = 'PNG'
    image.save()
    return image


def textured(name: str, image: bpy.types.Image, at: tuple[float, float, float] = (0.0, 0.0, 0.0)
             ) -> bpy.types.Object:
    """A box with its own material showing ``image``."""
    box = cube(name, (1.0, 1.0, 1.0), at)
    material = bpy.data.materials.new(f"{name}Material")
    material.use_nodes = True
    tree = material.node_tree
    assert tree is not None
    texture = tree.nodes.new("ShaderNodeTexImage")
    assert isinstance(texture, bpy.types.ShaderNodeTexImage)
    texture.image = image
    cast(bpy.types.Mesh, box.data).materials.append(material)
    return box


def passthrough(name: str) -> bpy.types.NodeTree:
    """A geometry node group that passes its geometry through."""
    group: Any = bpy.data.node_groups.new(name, "GeometryNodeTree")  # the stubs' new_socket takes 'DEFAULT' only
    _ = group.interface.new_socket("Geometry", in_out='INPUT', socket_type='NodeSocketGeometry')
    _ = group.interface.new_socket("Geometry", in_out='OUTPUT', socket_type='NodeSocketGeometry')
    entry = group.nodes.new("NodeGroupInput")
    leave = group.nodes.new("NodeGroupOutput")
    _ = group.links.new(entry.outputs[0], leave.inputs[0])
    return group


class LibraryMinorsTest(unittest.TestCase):
    """Gap list 5's deferred library minors (G45, the Phase D review)."""

    root: ClassVar[Path]  # set per test in setUp

    @override
    def setUp(self) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        type(self).root = Path(tempfile.mkdtemp(prefix="agent_library_test_")) / "lib"
        self.addCleanup(shutil.rmtree, self.root.parent, True)

    def test_every_materials_images_are_listed(self) -> None:
        # Every material's own node tree is named "Shader Nodetree": each is walked.
        shelf = library.Library(str(self.root))
        wood = saved_image("Wood", self.root.parent / "wood.png")
        rust = saved_image("Rust", self.root.parent / "rust.png")
        entry = shelf.add([textured("Crate", wood), textured("Barrel", rust, (3.0, 0.0, 0.0))], name="Crates",
                          kind="prop")
        self.assertEqual(entry["images"], sorted([str(self.root.parent / "rust.png"),
                                                  str(self.root.parent / "wood.png")]))

    def test_relative_and_node_group_images_are_listed(self) -> None:
        _ = bpy.ops.wm.save_as_mainfile(filepath=str(self.root.parent / "scene.blend"))
        shelf = library.Library(str(self.root))
        wood = saved_image("Wood", self.root.parent / "wood.png")
        wood.filepath = "//wood.png"
        box = textured("Crate", wood)
        grime = saved_image("Grime", self.root.parent / "grime.png")
        group = cast(bpy.types.ShaderNodeTree, bpy.data.node_groups.new("Grime", "ShaderNodeTree"))
        texture = group.nodes.new("ShaderNodeTexImage")
        assert isinstance(texture, bpy.types.ShaderNodeTexImage)
        texture.image = grime
        material = box.material_slots[0].material
        assert material is not None and material.node_tree is not None
        holder = material.node_tree.nodes.new("ShaderNodeGroup")
        assert isinstance(holder, bpy.types.ShaderNodeGroup)
        holder.node_tree = group
        entry = shelf.add([box], name="Crate", kind="prop")
        self.assertEqual(entry["images"], sorted([str(self.root.parent / "grime.png"),
                                                  str(self.root.parent / "wood.png")]))

    def test_geometry_node_images_are_listed(self) -> None:
        shelf = library.Library(str(self.root))
        box = cube("Crate", (1.0, 1.0, 1.0))
        decal = saved_image("Decal", self.root.parent / "decal.png")
        group = passthrough("Decals")
        texture = group.nodes.new("GeometryNodeImageTexture")
        cast(Any, texture.inputs["Image"]).default_value = decal
        modifier = box.modifiers.new("Decals", 'NODES')
        assert isinstance(modifier, bpy.types.NodesModifier)
        modifier.node_group = group
        entry = shelf.add([box], name="Crate", kind="prop")
        self.assertEqual(entry["images"], [str(self.root.parent / "decal.png")])

    def test_geometry_node_input_image_unsaved_refused(self) -> None:
        shelf = library.Library(str(self.root))
        box = cube("Crate", (1.0, 1.0, 1.0))
        painted = bpy.data.images.new("Painted", 8, 8)
        painted.pixels.foreach_set(np.full(8 * 8 * 4, 0.5, dtype=np.float32))  # pyright: ignore[reportArgumentType] (takes any buffer)
        self.assertTrue(painted.is_dirty)
        group: Any = passthrough("Decals")  # the stubs' new_socket takes 'DEFAULT' only
        socket = group.interface.new_socket("Picture", in_out='INPUT', socket_type='NodeSocketImage')
        modifier = box.modifiers.new("Decals", 'NODES')
        assert isinstance(modifier, bpy.types.NodesModifier)
        modifier.node_group = group
        getattr(cast(Any, modifier).properties.inputs, socket.identifier).value = painted  # its input's value
        with self.assertRaisesRegex(ValueError, "Painted"):
            _ = shelf.add([box], name="Crate", kind="prop")
        self.assertEqual(listing(self.root), {})

    def test_long_names_and_names_ending_in_a_space_or_dot_refused(self) -> None:
        shelf = library.Library(str(self.root))
        box = cube("Crate", (1.0, 1.0, 1.0))
        most = shelf.longest
        self.assertTrue(most == 200 or os.name == "nt", most)  # there a whole path has 259 characters at most
        for name in ("A" * (most + 1), "Crate.", "Crate "):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "^name must"):
                _ = shelf.add([box], name=name, kind="prop")
        self.assertEqual(listing(self.root), {})
        self.assertEqual(shelf.add([box], name="A" * most, kind="prop")["name"], "A" * most)

    def test_catalog_dot_parts_and_control_characters_refused(self) -> None:
        shelf = library.Library(str(self.root))
        box = cube("Crate", (1.0, 1.0, 1.0))
        for catalog in ("props/../street", "./props", "props/.", "props\nstreet", "props/st\treet"):
            with self.subTest(catalog=catalog), self.assertRaisesRegex(ValueError, "^catalog must"):
                _ = shelf.add([box], name="Crate", kind="prop", catalog=catalog)
        self.assertEqual(listing(self.root), {})

    def test_a_catalog_path_listed_twice_takes_its_first_uuid(self) -> None:
        self.root.mkdir(parents=True)
        first, second = "11111111-1111-4111-8111-111111111111", "22222222-2222-4222-8222-222222222222"
        (self.root / library.CATALOGS).write_text(
            f"# made elsewhere\nVERSION 1\n\n{first}:props:props\n{second}:props:props-again\n", encoding="utf-8")
        entry = library.Library(str(self.root)).add([cube("Crate", (1.0, 1.0, 1.0))], name="Crate", kind="prop",
                                                    catalog="props")
        self.assertEqual(entry["catalog_id"], first)

    def test_asset_in_no_catalog_leaves_its_groups_catalog_behind(self) -> None:
        shelf = library.Library(str(self.root))
        group = bpy.data.collections.new("Crates")
        bpy.context.scene.collection.children.link(group)
        group.objects.link(cube("Crate", (1.0, 1.0, 1.0)))
        group.asset_mark()
        data = group.asset_data
        assert data is not None
        data.catalog_id = "33333333-3333-4333-8333-333333333333"
        data.description = "the file's own"
        before = stored(group)
        entry = shelf.add(group, name="Crates", kind="prop")
        self.assertIsNone(entry["catalog_id"])
        self.assertEqual(stored(group), before)  # the file's own mark, as it was
        bpy.ops.wm.read_factory_settings(use_empty=True)
        linked = shelf.load("Crates").asset_data
        assert linked is not None
        self.assertEqual(linked.catalog_id, "00000000-0000-0000-0000-000000000000")

    def test_made_collection_takes_its_name_beside_one_of_the_files(self) -> None:
        shelf = library.Library(str(self.root))
        own = bpy.data.collections.new("Crate")
        bpy.context.scene.collection.children.link(own)
        pointer = own.as_pointer()
        entry = shelf.add([cube("CrateBox", (1.0, 1.0, 1.0))], name="Crate", kind="prop")
        self.assertEqual(entry["collection"], "Crate")
        self.assertEqual(bpy.data.collections["Crate"].as_pointer(), pointer)  # the file's own keeps its name
        self.assertEqual(sorted(c.name for c in bpy.data.collections), ["Crate"])
        bpy.ops.wm.read_factory_settings(use_empty=True)
        self.assertEqual(shelf.load("Crate").name, "Crate")

    def test_tags_given_as_a_mapping_refused(self) -> None:
        shelf = library.Library(str(self.root))
        with self.assertRaisesRegex(TypeError, "tags"):
            _ = shelf.add([cube("Crate", (1.0, 1.0, 1.0))], name="Crate", kind="prop", tags=cast(Any, {"wood": 1}))
        with self.assertRaisesRegex(TypeError, "tags"):
            _ = shelf.search(tags=cast(Any, {"wood": 1}))

    def test_a_linked_and_a_local_object_of_one_name_both_count(self) -> None:
        shelf = library.Library(str(self.root))
        _ = shelf.add([cube("Crate", (1.0, 1.0, 1.0))], name="Crate", kind="prop")
        bpy.ops.wm.read_factory_settings(use_empty=True)
        linked = shelf.load("Crate").all_objects[0]
        local = cube("Crate", (2.0, 1.0, 1.0), (5.0, 0.0, 0.0))
        self.assertEqual(local.name, linked.name)
        self.assertEqual(shelf.add([linked, local], name="TwoCrates", kind="prop")["triangles"], 24)

    def test_load_after_remove_and_add_again_gives_the_new_asset(self) -> None:
        shelf = library.Library(str(self.root))
        _ = shelf.add([cube("Crate", (1.0, 1.0, 1.0))], name="Crate", kind="prop")
        bpy.ops.wm.read_factory_settings(use_empty=True)
        self.assertEqual([o.name for o in shelf.load("Crate").all_objects], ["Crate"])
        shelf.remove("Crate")
        _ = shelf.add([cube("Barrel", (1.0, 1.0, 2.0)), cube("Lid", (1.0, 1.0, 0.1), (0.0, 0.0, 1.2))],
                      name="Crate", kind="prop")
        again = shelf.load("Crate")
        self.assertEqual(sorted(o.name for o in again.all_objects), ["Barrel", "Lid"])
        self.assertEqual(len(bpy.data.libraries), 1)
        self.assertIs(shelf.load("Crate"), again)  # loaded once while the file is the same

    def test_load_again_after_the_file_is_saved_and_opened(self) -> None:
        shelf = library.Library(str(self.root))
        _ = shelf.add([cube("Crate", (1.0, 1.0, 1.0))], name="Crate", kind="prop")
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.context.scene.collection.children.link(shelf.load("Crate"))
        scene = self.root.parent / "scene.blend"
        _ = bpy.ops.wm.save_as_mainfile(filepath=str(scene))
        _ = bpy.ops.wm.open_mainfile(filepath=str(scene))
        again = shelf.load("Crate")
        self.assertEqual(len(bpy.data.libraries), 1)
        self.assertEqual([c.as_pointer() for c in bpy.context.scene.collection.children], [again.as_pointer()])
        self.assertEqual([o.name for o in again.all_objects], ["Crate"])

    def test_load_link_must_be_a_bool(self) -> None:
        shelf = library.Library(str(self.root))
        _ = shelf.add([cube("Crate", (1.0, 1.0, 1.0))], name="Crate", kind="prop")
        with self.assertRaisesRegex(TypeError, "link"):
            _ = shelf.load("Crate", link=cast(Any, "no"))
        self.assertEqual(len(bpy.data.libraries), 0)

    def test_a_query_of_no_words_refused(self) -> None:
        # "*" meaning everything would otherwise find nothing, and a caller would take the
        # library for empty.
        shelf = library.Library(str(self.root))
        _ = shelf.add([cube("Crate", (1.0, 1.0, 1.0))], name="Crate", kind="prop")
        for query in ("?!", "*"):
            with self.subTest(query=query), self.assertRaisesRegex(ValueError, "query.*''"):
                _ = shelf.search(query)
        self.assertEqual([e["name"] for e in shelf.search("")], ["Crate"])  # no query: every asset

    def test_a_geometry_nodes_modifier_without_a_group(self) -> None:
        shelf = library.Library(str(self.root))
        crate = cube("Crate", (1.0, 1.0, 1.0))
        _ = crate.modifiers.new("Empty", 'NODES')  # no node group yet: no inputs either
        entry = shelf.add([crate], name="Crate", kind="prop")
        self.assertEqual(entry["images"], [])

    def test_a_duplicate_added_on_purpose(self) -> None:
        shelf = library.Library(str(self.root))
        crate = cube("Crate", (1.0, 1.0, 1.0))
        first = shelf.add([crate], name="Crate", kind="prop")
        with self.assertRaisesRegex(ValueError, "Crate"):
            _ = shelf.add([crate], name="RedCrate", kind="prop")
        second = shelf.add([crate], name="RedCrate", kind="prop", duplicate=True)
        self.assertEqual(second["hash"], first["hash"])
        self.assertEqual([e["name"] for e in shelf.entries], ["Crate", "RedCrate"])
        with self.assertRaisesRegex(TypeError, "duplicate"):
            _ = shelf.add([crate], name="BlueCrate", kind="prop", duplicate=cast(Any, "yes"))

    def test_a_root_relative_to_an_unsaved_file_refused(self) -> None:
        self.assertEqual(bpy.data.filepath, "")
        with self.assertRaisesRegex(ValueError, "saved"):
            _ = library.Library("//lib")

    def test_mcp_search_takes_a_root_relative_to_the_file(self) -> None:
        _ = bpy.ops.wm.save_as_mainfile(filepath=str(self.root.parent / "scene.blend"))
        shelf = library.Library("//shelf")  # not //lib: /lib is a folder on many systems
        self.assertEqual(shelf.root, self.root.parent / "shelf")
        _ = shelf.add([cube("Crate", (1.0, 1.0, 1.0))], name="Crate", kind="prop", tags=["wood"])
        found = agent._mcp.library_search("//shelf", "crate")
        self.assertEqual([e["name"] for e in found["results"]], ["Crate"])
        with self.assertRaisesRegex(ValueError, "not a folder"):
            _ = agent._mcp.library_search("//nowhere")
        with self.assertRaisesRegex(TypeError, "tags"):
            _ = agent._mcp.library_search("//shelf", tags=cast(Any, {"wood": 1}))

    def test_similar_in_an_empty_library_is_empty(self) -> None:
        shelf = library.Library(str(self.root))
        self.assertEqual(shelf.similar([cube("Crate", (1.0, 1.0, 1.0))]), [])

    def test_failed_collection_keeps_the_files_own_name(self) -> None:
        """The file's own collection of the asset's name steps aside while the asset's collection is
        made: when that fails (here the new collection is refused), it has its name back."""
        own = bpy.data.collections.new("Crate")
        bpy.context.scene.collection.children.link(own)
        shelf = library.Library(str(self.root))
        crate = cube("Crate", (1.0, 1.0, 1.0))

        class Collections:
            """``bpy.data.collections``, refusing a new collection named "Crate"."""

            def __iter__(self) -> Any:
                return iter(bpy.data.collections)

            def __getattr__(self, name: str) -> Any:
                return getattr(bpy.data.collections, name)

            def new(self, name: str) -> Any:
                if name == "Crate":
                    raise RuntimeError("no new collection")
                return bpy.data.collections.new(name)

        class Data:
            """``bpy.data`` with those collections."""

            collections: Collections = Collections()

            def __getattr__(self, name: str) -> Any:
                return getattr(bpy.data, name)

        class Bpy:
            """``bpy`` as the library sees it, with that data."""

            data: Data = Data()

            def __getattr__(self, name: str) -> Any:
                return getattr(bpy, name)

        with mock.patch.object(library, "bpy", Bpy()), self.assertRaisesRegex(RuntimeError, "no new collection"):
            _ = shelf.add([crate], name="Crate", kind="prop")
        self.assertEqual(own.name, "Crate")
        self.assertEqual([c.name for c in bpy.data.collections if c.name.startswith("Crate")], ["Crate"])


if __name__ == "__main__":
    _ = unittest.main()
