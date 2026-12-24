# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""The diagnostic passes (silhouette, wireframe, MatCap, parts), orbit views and turntables, and the sheet."""

import json
import os
import shutil
import tempfile
import time
import unittest
from pathlib import Path
from typing import Any, override

import bmesh
import bpy
import numpy as np
import numpy.typing as npt
from agent import image, parts, reference, snapshot
from mathutils import Matrix

Bytes = npt.NDArray[np.uint8]


def linked(name: str, bm: bmesh.types.BMesh) -> bpy.types.Object:
    mesh = bpy.data.meshes.new(name)
    try:
        bm.to_mesh(mesh)
    finally:
        bm.free()
    obj = bpy.data.objects.new(name, mesh)
    scene = bpy.context.scene
    assert scene is not None
    scene.collection.objects.link(obj)
    bpy.context.view_layer.update()
    return obj


def cube(name: str = "Cube") -> bpy.types.Object:
    """A 2 m cube, one quad a side, its top face first."""
    bm = bmesh.new()
    for co in [(x, y, z) for x in (-1.0, 1.0) for y in (-1.0, 1.0) for z in (-1.0, 1.0)]:
        _ = bm.verts.new(co)
    bm.verts.ensure_lookup_table()
    for face in ((1, 5, 7, 3), (0, 2, 6, 4), (0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6)):
        _ = bm.faces.new([bm.verts[i] for i in face])
    _ = bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))  # outward; the order stays
    return linked(name, bm)


def stamped(name: str = "Cube") -> bpy.types.Object:
    """``cube`` with its top in the part ``top`` (id 1) and the rest in ``sides`` (id 2)."""
    obj = cube(name)
    mesh = obj.data
    assert isinstance(mesh, bpy.types.Mesh)
    ids = parts.assign(obj, ["top" if p.normal.z > 0.5 else "sides" for p in mesh.polygons])
    assert ids == {"top": 1, "sides": 2}, ids
    return obj


def background() -> Bytes:
    return np.array([round(c * 255) for c in snapshot.BACKGROUND], dtype=np.uint8)


def palette(number: int) -> Bytes:
    return np.array([round(c * 255) for c in snapshot.PART_PALETTE[number - 1]], dtype=np.uint8)


class DiagnosticTest(unittest.TestCase):
    @override
    def setUp(self) -> None:
        _ = bpy.ops.wm.read_factory_settings(use_empty=True)

    def test_silhouette_matches_reference(self) -> None:
        obj = cube()
        obj.rotation_euler = (0.3, 0.2, 0.5)
        bpy.context.view_layer.update()
        pixels = snapshot.view_pixels([obj], "three_quarter", "SILHOUETTE", size=128)
        top = pixels[::-1]
        mask = top[..., 0] > 127
        drawn = reference.silhouette([obj], "three_quarter", origin="TOP", size=128)
        self.assertEqual(int((mask & drawn).sum()) / int((mask | drawn).sum()), 1.0)
        self.assertTrue((top[mask] == 255).all())  # white, opaque
        self.assertTrue((top[~mask] == 0).all())  # black, clear

    def test_wireframe_has_edges_only(self) -> None:
        obj = cube()
        top = snapshot.view_pixels([obj], "front", "WIREFRAME", size=128)[::-1]
        self.assertTrue((top[64, 64] == background()).all(), top[64, 64])
        lit = top[..., :3].min(axis=2) > 200
        covered = reference.silhouette([obj], "front", origin="TOP", size=128)
        self.assertTrue(lit.any())
        self.assertFalse((lit & ~covered).any())  # edges are drawn on the mesh
        rows, cols = np.nonzero(lit)
        inside_rows, inside_cols = np.nonzero(covered)
        self.assertEqual((rows.min(), rows.max(), cols.min(), cols.max()),
                         (inside_rows.min(), inside_rows.max(), inside_cols.min(), inside_cols.max()))
        self.assertLess(int(lit.sum()), 0.1 * int(covered.sum()))  # the outline, not the face

    def test_matcap_variants(self) -> None:
        bm = bmesh.new()
        _ = bmesh.ops.create_uvsphere(bm, u_segments=48, v_segments=24, radius=1.0)
        for face in bm.faces:
            face.smooth = True
        ball = linked("Ball", bm)
        clay = snapshot.view_pixels([ball], "front", "MATCAP", size=128, matcap="CLAY")[::-1].astype(np.float64)
        metal = snapshot.view_pixels([ball], "front", "MATCAP", size=128, matcap="METAL")[::-1].astype(np.float64)
        covered = reference.silhouette([ball], "front", origin="TOP", size=128)
        self.assertGreater(float(np.abs(clay - metal)[covered].mean()), 10.0)
        for name, picture in (("CLAY", clay), ("METAL", metal)):
            light = picture[..., :3].mean(axis=2)[covered]
            self.assertGreater(float(light.std()), 10.0, name)  # shaded by the normal, not flat
            self.assertNotEqual(float(picture[64, 64, :3].mean()), float(picture[64, 10, :3].mean()), name)
        self.assertTrue((clay[~covered][:, :3] == background()[:3]).all())
        with self.assertRaisesRegex(ValueError, "matcap"):
            _ = snapshot.view_pixels([ball], "front", "MATCAP", size=64, matcap="CHROME")

    def test_parts_pass_tags(self) -> None:
        obj = stamped()
        size = 256
        top = snapshot.view_pixels([obj], "az30el40", "PARTS", size=size)[::-1]
        buffer = snapshot.gbuffer([obj], "az30el40", size=size, attributes=("agent_part",))
        ids = buffer.attribute(0, "agent_part")
        assert ids is not None
        ids = np.nan_to_num(ids, nan=0.0)[::-1]
        regions = {number: ids == number for number in (1, 2)}
        covered = regions[1] | regions[2]
        colours = {number: (top[..., :3] == palette(number)[:3]).all(axis=2) for number in (1, 2)}
        for number, region in regions.items():
            self.assertGreater(int((colours[number] & region).sum()), 0.8 * int(region.sum()), number)
            self.assertFalse((colours[number] & ~region).any(), number)
        tags = covered & ~colours[1] & ~colours[2]
        stray = ~covered & ~(top[..., :3] == background()[:3]).all(axis=2)
        self.assertFalse(stray.any(), "a tag spills off its part")
        for number, region in regions.items():
            self.assertGreater(int((tags & region).sum()), 5, f"no tag in part {number}")
        sheet = snapshot.diagnostic_sheet([obj], views=["az30el40"], passes=["PARTS"], size=128)
        self.assertEqual(sheet["legend"], {1: "top", 2: "sides"})
        self.assertEqual(sheet["notes"], [])
        bare = cube("Bare")
        sheet = snapshot.diagnostic_sheet([obj, bare], views=["front"], passes=["PARTS"], size=64)
        self.assertEqual(sheet["legend"], {1: "top", 2: "sides"})
        self.assertEqual(len(sheet["notes"]), 1)
        self.assertIn("Bare", sheet["notes"][0])

    def test_turntable_views(self) -> None:
        obj = stamped()
        views = snapshot.resolve_views("TURNTABLE_8")
        self.assertEqual(len(views), 8)
        self.assertEqual(len(set(views)), 8)
        self.assertEqual(len(snapshot.resolve_views(["TURNTABLE_6"])), 6)
        self.assertEqual(snapshot.resolve_views(["front", "az45el10"]), ["front", "az45el10"])
        self.assertTrue(np.array_equal(snapshot.view_pixels([obj], "az90el0", "CLAY", size=64),
                                       snapshot.view_pixels([obj], "right", "CLAY", size=64)))
        self.assertEqual(len(snapshot.multiview([obj], views="TURNTABLE_6", size=32)["cells"]), 6)
        sheet = snapshot.diagnostic_sheet([obj], passes=["CLAY", "SILHOUETTE"], size=64)
        self.assertEqual(sheet["views"], views)
        self.assertEqual(sheet["passes"], ["CLAY", "SILHOUETTE"])
        self.assertEqual(sheet["width"], 8 * 64)
        for bad, kind in (("az45", ValueError), ("az10el95", ValueError), ("TURNTABLE_9", ValueError),
                          ("frnot", ValueError)):
            with self.assertRaises(kind, msg=bad) as caught:
                _ = snapshot.view_pixels([obj], bad, "CLAY", size=32)
            self.assertIn(repr(bad), str(caught.exception))

    def test_encoder_panels(self) -> None:
        folder = tempfile.mkdtemp(prefix="agent_panels_")
        self.addCleanup(shutil.rmtree, folder, True)
        big, small = cube("Big"), cube("Small")
        small.scale = (0.2, 0.2, 0.2)
        small.location = (0.0, 0.0, 3.0)  # above the big cube: the top of every side view
        bpy.context.view_layer.update()
        before = len(bpy.data.objects), len(bpy.data.images)
        found = snapshot.panels([big, small], views=["front", "back"], passes=["CLAY", "SILHOUETTE"], size=64,
                                folder=folder)
        self.assertEqual((len(bpy.data.objects), len(bpy.data.images)), before)  # the scene is not changed
        listing = json.loads(Path(found["listing"]).read_text(encoding="utf-8"))
        self.assertEqual([(panel["view"], panel["pass"]) for panel in listing["panels"]],
                         [("front", "CLAY"), ("back", "CLAY"), ("front", "SILHOUETTE"), ("back", "SILHOUETTE")])
        self.assertEqual([panel["path"] for panel in listing["panels"]],
                         ["front_CLAY.png", "back_CLAY.png", "front_SILHOUETTE.png", "back_SILHOUETTE.png"])
        self.assertEqual([panel["path"] for panel in found["panels"]],
                         [os.path.join(folder, panel["path"]) for panel in listing["panels"]])
        shape = image.read(found["panels"][2]["path"], origin="TOP")
        self.assertEqual(shape.shape, (64, 64, 4))
        covered = shape[..., 3] > 0.5
        self.assertEqual(float(shape[0, 0, 3]), 0.0)  # the background stays clear
        self.assertLess(int(covered[:21].sum()), int(covered[-21:].sum()))  # the small cube is at the top
        for bad, kind in ((["ATTRIBUTE"], ValueError), (["NOPE"], ValueError), ("CLAY", TypeError)):
            with self.subTest(passes=bad), self.assertRaises(kind):
                _ = snapshot.panels([big], views=["front"], passes=bad, size=64, folder=folder)
        with self.assertRaises(TypeError):
            _ = snapshot.panels([big], views=["front"], size=64, folder=cast_any(3))
        twice = snapshot.panels([big], views=["TURNTABLE_8", "az0el10", "front"], passes=["CLAY"], size=32,
                                folder=folder)
        self.assertEqual(twice["views"], [*snapshot.TURNTABLES["TURNTABLE_8"], "front"])  # a view named twice: once
        self.assertEqual(len(twice["panels"]), 9)

    def test_part_close_up(self) -> None:
        obj = stamped()
        folder = tempfile.mkdtemp()

        def width(part: str | None) -> float:
            path = os.path.join(folder, f"close_{part}.png")
            result = snapshot.diagnostic_sheet([obj], views=["top"], passes=["PARTS"], size=128, part=part,
                                               filepath=path)
            picture = image.read(result["filepath"], origin="TOP")
            cell = picture[picture.shape[0] - 128:]  # below the legend's row
            colour = palette(1)[:3].astype(np.float32) / 255.0
            on = (np.abs(cell[..., :3] - colour) < 1.5 / 255.0).all(axis=2)
            cols = np.nonzero(on.any(axis=0))[0]
            return (int(cols.max()) - int(cols.min()) + 1) / 128.0

        self.assertGreater(width("top"), 0.6)
        self.assertLess(width(None), 0.6)
        with self.assertRaisesRegex(ValueError, "tpo"):
            _ = snapshot.diagnostic_sheet([obj], views=["top"], passes=["PARTS"], size=64, part="tpo")

    def test_sheet_panel_part(self) -> None:
        obj = stamped()
        folder = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, folder, True)

        def width(part: str | None) -> float:
            panel: dict[str, Any] = {"objects": [obj], "view": "top", "mode": "PARTS"}
            if part is not None:
                panel["part"] = part
            result = snapshot.sheet([panel], size=128, filepath=os.path.join(folder, f"sheet_{part}.png"))
            cell = image.read(result["filepath"], origin="TOP")
            colour = palette(1)[:3].astype(np.float32) / 255.0
            on = (np.abs(cell[..., :3] - colour) < 1.5 / 255.0).all(axis=2)
            cols = np.nonzero(on.any(axis=0))[0]
            return (int(cols.max()) - int(cols.min()) + 1) / 128.0

        self.assertGreater(width("top"), 0.6)  # the panel framed on its part: a close-up
        self.assertLess(width(None), 0.6)
        with self.assertRaisesRegex(ValueError, "tpo"):
            _ = snapshot.sheet([{"objects": [obj], "part": "tpo"}], size=64, filepath=os.path.join(folder, "x.png"))

    def test_sheet_panel_bounds(self) -> None:
        """A panel framed on a smaller sphere shows what is in it larger, by the spheres' ratio."""
        obj = stamped()
        folder = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, folder, True)
        sphere = ((0.0, 0.0, 0.0), 3.0)

        def width(bounds: object) -> int:
            result = snapshot.sheet([cast_any({"objects": [obj], "view": "top", "mode": "PARTS", "bounds": bounds})],
                                    size=128, filepath=os.path.join(folder, "sheet.png"))
            cell = image.read(result["filepath"], origin="TOP")
            colour = palette(1)[:3].astype(np.float32) / 255.0
            cols = np.nonzero((np.abs(cell[..., :3] - colour) < 1.5 / 255.0).all(axis=2).any(axis=0))[0]
            return int(cols.max()) - int(cols.min()) + 1

        self.assertAlmostEqual(width(((0.0, 0.0, 0.0), 2.0)) / width(sphere), 3.0 / 2.0, delta=0.1)
        with self.assertRaisesRegex(ValueError, "part or bounds"):
            _ = snapshot.sheet([{"objects": [obj], "part": "top", "bounds": sphere}], size=64,
                               filepath=os.path.join(folder, "x.png"))
        for bad in (((0.0, 0.0), 1.0), ((0.0, 0.0, 0.0), 0.0), "near"):
            with self.subTest(bounds=bad), self.assertRaisesRegex((TypeError, ValueError), "bounds"):
                _ = snapshot.sheet([cast_any({"objects": [obj], "bounds": bad})], size=64,
                                   filepath=os.path.join(folder, "x.png"))

    def test_sheet_draws_meshes_without_uvs(self) -> None:
        bare = cube("Blockout")  # a blockout has no UV map
        mesh = bare.data
        assert isinstance(mesh, bpy.types.Mesh)
        self.assertEqual(len(mesh.uv_layers), 0)
        sheet = snapshot.diagnostic_sheet([bare], views=["front"], size=64)  # the default passes draw UV_CHECKER
        self.assertIn("UV_CHECKER", sheet["passes"])
        uv_notes = [note for note in sheet["notes"] if "UV" in note]
        self.assertEqual(len(uv_notes), 1, sheet["notes"])
        self.assertIn("Blockout", uv_notes[0])
        with self.assertRaisesRegex(ValueError, "UV map"):  # asked for alone, the pass still says why it cannot draw
            _ = snapshot.view_pixels([bare], "front", "UV_CHECKER", size=32)

    def test_sheet_survives_unreadable_parts(self) -> None:
        obj = stamped()
        mesh = obj.data
        assert isinstance(mesh, bpy.types.Mesh)
        ids = mesh.attributes[parts.PART_ATTRIBUTE]
        assert isinstance(ids, bpy.types.IntAttribute)
        ids.data[0].value = 7  # the top face: an id the table does not name
        with self.assertRaisesRegex(ValueError, "disagree"):
            _ = parts.summary(obj)
        sheet = snapshot.diagnostic_sheet([obj], views=["top"], passes=["CLAY"], size=64)
        self.assertEqual(sheet["notes"], [])
        sheet = snapshot.diagnostic_sheet([obj], views=["top"], passes=["PARTS"], size=64)
        self.assertEqual(sheet["legend"][2], "sides")
        self.assertEqual(len(sheet["notes"]), 1, sheet["notes"])
        self.assertIn("7", sheet["notes"][0])
        self.assertIn("Cube", sheet["notes"][0])

        scene = bpy.context.scene
        assert scene is not None
        bpy.context.view_layer.objects.active = obj
        _ = bpy.ops.object.mode_set(mode='EDIT')
        try:
            sheet = snapshot.diagnostic_sheet([obj], views=["front"], passes=["CLAY", "PARTS"], size=64)
        finally:
            _ = bpy.ops.object.mode_set(mode='OBJECT')
        self.assertEqual(sheet["legend"][2], "sides")

        broken = stamped("Broken")
        mesh = broken.data
        assert isinstance(mesh, bpy.types.Mesh)
        mesh[parts.TABLE_PROPERTY] = {"one": {"name": "top", "kind": ""}}
        sheet = snapshot.diagnostic_sheet([broken], views=["front"], passes=["PARTS"], size=64)
        self.assertEqual(sheet["legend"], {})
        self.assertEqual(len(sheet["notes"]), 1, sheet["notes"])
        self.assertIn("Broken", sheet["notes"][0])

    def test_view_pixels_on_given_bounds(self) -> None:
        obj = cube()  # bounds centred on the origin, radius sqrt(3)
        root3 = 3.0 ** 0.5

        def covered(**kwargs: object) -> npt.NDArray[np.bool_]:
            return snapshot.view_pixels([obj], "front", "SILHOUETTE", size=64, **kwargs)[..., 0] > 127  # pyright: ignore[reportArgumentType]

        own = covered()
        self.assertTrue(np.array_equal(own, covered(bounds=((0.0, 0.0, 0.0), root3))))
        self.assertLess(int(covered(bounds=((0.0, 0.0, 0.0), 2.0 * root3)).sum()), 0.3 * int(own.sum()))
        right = np.nonzero(covered(bounds=((1.0, 0.0, 0.0), root3)).any(axis=0))[0]
        self.assertLess(float(right.mean()), float(np.nonzero(own.any(axis=0))[0].mean()))  # framed to its right
        for bad in ((0.0, 1.0), ((0.0, 0.0), 1.0), ((0.0, 0.0, 0.0), 0.0), ((0.0, 0.0, "x"), 1.0),
                    ((0.0, 0.0, 0.0), float("inf")), "front"):
            with self.assertRaisesRegex((TypeError, ValueError), "bounds", msg=repr(bad)):
                _ = covered(bounds=bad)

    def test_gbuffer_on_given_bounds(self) -> None:
        obj = cube()
        sphere = ((1.0, 0.0, 0.5), 3.0)
        drawn = snapshot.view_pixels([obj], "az30el20", "SILHOUETTE", size=64, bounds=sphere)[..., 0] > 127
        buffer = snapshot.gbuffer([obj], "az30el20", size=64, bounds=sphere)
        self.assertTrue(np.array_equal(buffer.tri >= 0, drawn))
        self.assertFalse(np.array_equal(snapshot.gbuffer([obj], "az30el20", size=64).tri >= 0, drawn))
        along = snapshot.gbuffer([obj], size=64, direction=(0.5, -1.0, 0.4), bounds=sphere)
        self.assertTrue((along.tri >= 0).any())
        with self.assertRaisesRegex(TypeError, "bounds"):
            _ = snapshot.gbuffer([obj], "front", size=64, bounds=(1.0, 2.0))  # pyright: ignore[reportArgumentType]

    def test_part_numbers_follow_names_across_objects(self) -> None:
        """Objects whose tables give a name different ids share its number and colour, in either order (D9)."""
        first = stamped("First")  # top 1, sides 2
        second = cube("Second")
        _ = parts.stamp(second, "sides")
        _ = parts.stamp(second, "top", [0])  # its top face: sides 1, top 2
        self.assertEqual(parts.names(second), {1: "sides", 2: "top"})
        first.location.x, second.location.x = -1.5, 1.5
        bpy.context.view_layer.update()
        for order, numbers in (([first, second], {"top": 1, "sides": 2}), ([second, first], {"sides": 1, "top": 2})):
            with self.subTest(first=order[0].name):
                sheet = snapshot.diagnostic_sheet(order, views=["top"], passes=["PARTS"], size=128)
                self.assertEqual(sheet["legend"], {n: name for name, n in numbers.items()})
                top = snapshot.view_pixels(order, "top", "PARTS", size=128)[::-1]
                for half in (slice(0, 64), slice(64, 128)):
                    seen = top[:, half, :3].reshape(-1, 3)
                    self.assertGreater(int((seen == palette(numbers["top"])[:3]).all(axis=1).sum()), 300)
                    self.assertEqual(int((seen == palette(numbers["sides"])[:3]).all(axis=1).sum()), 0)

    def test_wireframe_draws_only_seen_edges(self) -> None:
        """WIREFRAME draws the edges the camera sees: a face's inner edges, but none of a cube hidden behind (D9)."""
        big = cube("Big")
        small = cube("Small")
        small.scale = (0.3, 0.3, 0.3)
        small.location = (0.2, 3.0, 0.1)  # behind the big cube from the front
        bpy.context.view_layer.update()
        sphere = ((0.0, 1.5, 0.0), 3.0)

        def wire(objs: list[bpy.types.Object], view: str) -> Bytes:
            return snapshot.view_pixels(objs, view, "WIREFRAME", size=128, bounds=sphere)

        self.assertTrue(np.array_equal(wire([big, small], "front"), wire([big], "front")))
        self.assertFalse(np.array_equal(wire([big, small], "back"), wire([big], "back")))
        bm = bmesh.new()
        _ = bmesh.ops.create_cube(bm, size=2.0)
        _ = bmesh.ops.bisect_plane(bm, geom=[*bm.verts, *bm.edges, *bm.faces], plane_co=(0.0, 0.0, 0.0),
                                   plane_no=(1.0, 0.0, 0.0))
        split = linked("Split", bm)
        top = snapshot.view_pixels([split], "front", "WIREFRAME", size=128)[::-1]
        lit = top[..., :3].min(axis=2) > 200
        rows = np.nonzero(reference.silhouette([split], "front", origin="TOP", size=128).any(axis=1))[0]
        middle = lit[rows.min() + 8:rows.max() - 8, 60:68]
        self.assertTrue(middle.any(axis=1).all())  # the cut down the front face's middle, its whole height

    def test_matcap_under_negative_scale(self) -> None:
        """A mirrored object (negative scale) is shaded as the same shape mirrored in its mesh (D9)."""
        def lopsided(name: str, mirror: bool) -> bpy.types.Object:
            bm = bmesh.new()
            _ = bmesh.ops.create_uvsphere(bm, u_segments=32, v_segments=16, radius=1.0)
            for vert in bm.verts:
                if vert.co.x > 0.3:
                    vert.co.x *= 1.8
            if mirror:
                _ = bmesh.ops.transform(bm, matrix=Matrix.Scale(-1.0, 4, (1.0, 0.0, 0.0)), verts=list(bm.verts))
                _ = bmesh.ops.reverse_faces(bm, faces=list(bm.faces))
            for face in bm.faces:
                face.smooth = True
            return linked(name, bm)

        scaled = lopsided("Scaled", False)
        scaled.scale = (-1.0, 1.0, 1.0)
        bpy.context.view_layer.update()
        mirrored = lopsided("Mirrored", True)
        for view in ("front", "az30el20", "top"):
            with self.subTest(view=view):
                self.assertTrue(np.array_equal(snapshot.view_pixels([scaled], view, "MATCAP", size=96),
                                               snapshot.view_pixels([mirrored], view, "MATCAP", size=96)))

    def test_elevation_sign_and_poles(self) -> None:
        """A positive elevation looks down from above; at either pole the azimuth no longer matters (D9)."""
        self.assertGreater(snapshot.view_vectors("az0el30")[0].z, 0.0)
        self.assertLess(snapshot.view_vectors("az0el-30")[0].z, 0.0)
        for view, named in (("az0el90", "top"), ("az123el90", "top"), ("az0el-90", "bottom"), ("az250el-90", "bottom")):
            with self.subTest(view=view):
                given, expected = snapshot.view_vectors(view), snapshot.view_vectors(named)
                self.assertEqual([v.to_tuple() for v in given], [v.to_tuple() for v in expected])
        obj = stamped()
        self.assertTrue(np.array_equal(snapshot.view_pixels([obj], "az40el90", "CLAY", size=64),
                                       snapshot.view_pixels([obj], "top", "CLAY", size=64)))
        self.assertTrue(np.array_equal(snapshot.view_pixels([obj], "az720el0", "CLAY", size=64),
                                       snapshot.view_pixels([obj], "front", "CLAY", size=64)))
        huge = "az" + "9" * 400 + "el0"  # past what a float holds
        with self.assertRaisesRegex(ValueError, "azimuth") as caught:
            _ = snapshot.view_vectors(huge)
        self.assertIn(huge, str(caught.exception))

    def test_sheet_refuses_bad_input(self) -> None:
        """diagnostic_sheet names what it refuses (D9), an empty part name among them (D11)."""
        obj = stamped()
        cases: list[tuple[dict[str, Any], type[Exception], str]] = [
            ({"views": []}, ValueError, "views"), ({"views": "front"}, TypeError, "views"),
            ({"views": ["frnot"]}, ValueError, "frnot"), ({"passes": "CLAY"}, TypeError, "passes"),
            ({"passes": []}, ValueError, "passes"), ({"passes": ["ATTRIBUTE"]}, ValueError, "ATTRIBUTE"),
            ({"passes": ["NOPE"]}, ValueError, "NOPE"), ({"size": 8}, ValueError, "size"),
            ({"size": 64.0}, TypeError, "size"), ({"matcap": "CHROME"}, ValueError, "matcap"),
            ({"part": 3}, TypeError, "part"), ({"part": ""}, ValueError, "part")]
        for kwargs, kind, word in cases:
            with self.subTest(**{k: repr(v) for k, v in kwargs.items()}), self.assertRaisesRegex(kind, word):
                _ = snapshot.diagnostic_sheet([obj], **kwargs)
        with self.assertRaisesRegex(ValueError, "Missing"):
            _ = snapshot.diagnostic_sheet(["Missing"], views=["front"], size=64)

    def test_part_tags_are_found_within_their_part(self) -> None:
        """
        A part's number goes where the whole frame's scan puts it, found within the part's bounds,
        so a big frame of many small parts is quick (D10).
        """
        rng = np.random.default_rng(7)
        for trial in range(40):
            mask = np.zeros((48, 64), dtype=np.bool_)
            height, width = (int(v) for v in rng.integers(1, 40, 2))
            row = int(rng.integers(0, 48 - min(height, 47)))
            col = int(rng.integers(0, 64 - width))
            mask[row:row + height, col:col + width] = rng.random((min(height, 48 - row), width)) < 0.75
            if trial % 4 == 0:
                mask[:, 0] = True  # touching the frame's edge
            if not mask.any():
                continue
            with self.subTest(trial=trial):
                self.assertEqual(snapshot._tag_spot(mask), snapshot._deepest(snapshot._largest_region(mask)))  # pyright: ignore[reportPrivateUsage] (the tag's place)
        frame = np.zeros((1024, 1024), dtype=np.int64)
        count = 0
        for row in range(20, 1004, 120):
            for col in range(20, 1004, 120):
                count += 1
                frame[row:row + 12, col:col + 12] = count
        start = time.perf_counter()
        spots = [snapshot._tag_spot(frame == each) for each in range(1, count + 1)]  # pyright: ignore[reportPrivateUsage] (the tag's place)
        self.assertLess(time.perf_counter() - start, 0.5)
        self.assertEqual(spots[0], (25, 25))

    def test_part_without_faces_has_no_number(self) -> None:
        """A part its table names but no face carries gets no number in the legend (D11)."""
        obj = stamped()
        mesh = obj.data
        assert isinstance(mesh, bpy.types.Mesh)
        table = dict(cast_any(mesh[parts.TABLE_PROPERTY]).to_dict())
        table["3"] = {"name": "spare", "kind": ""}
        mesh[parts.TABLE_PROPERTY] = table
        self.assertEqual(parts.names(obj), {1: "top", 2: "sides", 3: "spare"})
        sheet = snapshot.diagnostic_sheet([obj], views=["front"], passes=["PARTS"], size=64)
        self.assertEqual(sheet["legend"], {1: "top", 2: "sides"})

    def test_dense_wireframe_is_noted(self) -> None:
        bm = bmesh.new()
        _ = bmesh.ops.create_uvsphere(bm, u_segments=128, v_segments=64, radius=1.0)
        ball = linked("Dense", bm)
        sheet = snapshot.diagnostic_sheet([ball], views=["front", "top"], passes=["WIREFRAME"], size=64)
        self.assertEqual(len(sheet["notes"]), 1, sheet["notes"])
        self.assertIn("WIREFRAME", sheet["notes"][0])
        self.assertIn("front", sheet["notes"][0])
        self.assertIn("top", sheet["notes"][0])
        self.assertIn("part=", sheet["notes"][0])
        sheet = snapshot.diagnostic_sheet([cube()], views=["front"], passes=["WIREFRAME"], size=64)
        self.assertEqual(sheet["notes"], [])


if __name__ == "__main__":
    _ = unittest.main()


def cast_any(value: object) -> Any:
    return value
