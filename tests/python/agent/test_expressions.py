# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""Expression textures and overlays (``agent.expressions``), ``agent.image.atlas``, and
``agent.toon.shade`` drawing objects and slots over hair."""

import shutil
import tempfile
import unittest
from pathlib import Path
from typing import Any, cast, override
from unittest import mock

import bpy
import numpy as np
import numpy.typing as npt
from agent import expressions, eyes, image, snapshot, toon
from agent.retopo import anime_head
from mathutils.bvhtree import BVHTree
from test_hair import image_values, reloaded_pixels
from test_toon import image_material

LUMA = np.array([0.2126, 0.7152, 0.0722])


def srgb8(linear: npt.ArrayLike) -> npt.NDArray[np.float64]:
    c = np.clip(np.asarray(linear, dtype=np.float64), 0.0, 1.0)
    return np.round(np.where(c <= 0.0031308, 12.92 * c, 1.055 * np.power(c, 1.0 / 2.4) - 0.055) * 255.0)


def key_positions(key: bpy.types.ShapeKey) -> npt.NDArray[np.float64]:
    co = np.empty(len(key.data) * 3, dtype=np.float64)
    key.data.foreach_get("co", co)
    return co.reshape(-1, 3)


def triangles(mesh: bpy.types.Mesh) -> list[list[int]]:
    mesh.calc_loop_triangles()
    tris = np.empty(len(mesh.loop_triangles) * 3, dtype=np.int64)
    mesh.loop_triangles.foreach_get("vertices", tris)
    return tris.reshape(-1, 3).tolist()


def plane(name: str, centre: tuple[float, float, float], width: float, height: float) -> bpy.types.Object:
    """A quad facing -Y (the front view's camera)."""
    x, y, z = centre
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata([(x - width / 2, y, z - height / 2), (x + width / 2, y, z - height / 2),
                      (x + width / 2, y, z + height / 2), (x - width / 2, y, z + height / 2)], [], [(0, 1, 2, 3)])
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj


class AtlasTest(unittest.TestCase):
    def test_atlas_layout(self) -> None:
        rng = np.random.default_rng(7)
        cells = {f"c{k}": rng.random((256, 256, 4), dtype=np.float32) for k in range(8)}
        sheet, layout = image.atlas(cells, columns=4, cell_size=256, origin="BOTTOM")
        self.assertEqual(sheet.shape, (512, 1024, 4))
        self.assertEqual(sheet.dtype, np.float32)
        self.assertEqual(list(layout), list(cells))
        for k, (name, cell) in enumerate(cells.items()):
            column, row = layout[name]
            self.assertEqual((column, row), (k % 4, k // 4))
            bottom = (1 - row) * 256  # rows count from the top; this sheet is bottom row first
            np.testing.assert_array_equal(sheet[bottom:bottom + 256, column * 256:(column + 1) * 256], cell)
        top, _ = image.atlas(cells, columns=4, cell_size=256, origin="TOP")
        np.testing.assert_array_equal(top[:256, :256], cells["c0"])

        with tempfile.TemporaryDirectory() as folder:
            flat = np.zeros((128, 128, 4), dtype=np.float32)
            flat[...] = (0.2, 0.4, 0.6, 1.0)
            path = image.write(Path(folder) / "cell.png", flat, origin="BOTTOM")
            written = Path(folder) / "atlas.png"
            mixed, mixed_layout = image.atlas({"file": str(path), "small": np.ones((64, 64, 4))}, columns=3,
                                              cell_size=128, origin="BOTTOM", filepath=str(written))
            self.assertEqual(mixed.shape, (128, 384, 4))
            self.assertEqual(mixed_layout, {"file": (0, 0), "small": (1, 0)})
            np.testing.assert_allclose(mixed[:, :128], flat, atol=1.0 / 255.0)
            np.testing.assert_allclose(mixed[:, 128:256], 1.0)  # resampled to the cell size
            np.testing.assert_array_equal(mixed[:, 256:], 0.0)  # no cell: transparent
            self.assertTrue(written.is_file())

        with self.assertRaisesRegex(ValueError, "cells"):
            _ = image.atlas({}, origin="BOTTOM")
        with self.assertRaisesRegex(ValueError, "columns"):
            _ = image.atlas(cells, columns=0, origin="BOTTOM")
        with self.assertRaisesRegex(ValueError, "origin"):
            _ = image.atlas(cells, origin="UP")
        with self.assertRaisesRegex(ValueError, "missing"):
            _ = image.atlas({"missing": "/no/such/file.png"}, origin="BOTTOM")

    def test_saved_atlas_keeps_its_colours(self) -> None:
        """A saved atlas of eye cells (linear colours) is a colour texture, which Blender and
        Unreal read as sRGB: an eye that loads the file looks as one given the sheet does (gap
        list 5's Phase B review, Ie: the file held the linear values, so it read darker)."""
        _ = bpy.ops.wm.read_factory_settings(use_empty=True)
        cells = expressions.eye_cells(64)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "atlas.png"
            sheet, _ = image.atlas({"NORMAL": cells["NORMAL"]}, columns=1, cell_size=64, origin="BOTTOM",
                                   filepath=str(path), srgb=True)
            raw = image.read(path, origin="BOTTOM")
            np.testing.assert_allclose(raw[..., :3] * 255.0, srgb8(sheet[..., :3]), atol=0.51)
            np.testing.assert_allclose(raw[..., 3], sheet[..., 3], atol=0.51 / 255.0)  # alpha as it is

            # A file cell is a colour too: read back into an atlas, it is the linear sheet again.
            again, _ = image.atlas({"file": str(path)}, columns=1, cell_size=64, origin="BOTTOM", srgb=True)
            np.testing.assert_allclose(again, sheet, atol=0.01)

            from_sheet, _ = eyes.build(anime_head(subdivisions=1), texture=sheet)
            from_file, _ = eyes.build(anime_head(subdivisions=1), texture=str(path))
            bpy.context.view_layer.update()
            want = snapshot.view_pixels([from_sheet], "front", "TOON", size=128).astype(np.int64)
            got = snapshot.view_pixels([from_file], "front", "TOON", size=128).astype(np.int64)
            self.assertLess(float(np.abs(got - want).mean()), 1.0)
        with self.assertRaisesRegex(TypeError, "srgb"):
            _ = image.atlas(cells, origin="BOTTOM", srgb=cast(bool, cast(object, "yes")))

    def test_eye_cells(self) -> None:
        cells = expressions.eye_cells(64)
        self.assertEqual(tuple(cells), expressions.EYE_CELLS)
        normal = cells["NORMAL"]
        for name, px in cells.items():
            with self.subTest(cell=name):
                self.assertEqual((px.shape, px.dtype), ((64, 64, 4), np.float32))
                if name != "NORMAL":
                    self.assertGreater(float(np.abs(px - normal).max()), 0.1)
        np.testing.assert_array_equal(cells["STAR"], eyes.texture(64, pupil_shape="STAR"))
        np.testing.assert_array_equal(cells["NORMAL"], eyes.texture(64))

        def dark_row(px: npt.NDArray[np.float32], u: float) -> float:
            """The mean row (bottom first) of the lash line's pixels in the column at ``u``."""
            column = px[:, int(u * 64), :3] @ LUMA
            return float(np.nonzero(column < 0.1)[0].mean())

        # CLOSED sags in the middle (a relaxed lid); CLOSED_HAPPY arches (^).
        self.assertLess(dark_row(cells["CLOSED"], 0.5), dark_row(cells["CLOSED"], 0.2))
        self.assertGreater(dark_row(cells["CLOSED_HAPPY"], 0.5), dark_row(cells["CLOSED_HAPPY"], 0.2))
        with self.assertRaisesRegex(ValueError, "pupil_shape"):
            _ = expressions.eye_cells(32, pupil_shape="CUBE")


class TextureSwapTest(unittest.TestCase):
    @override
    def setUp(self) -> None:
        _ = bpy.ops.wm.read_factory_settings(use_empty=True)

    def test_texture_swap(self) -> None:
        cells = expressions.eye_cells(128)
        sheet, layout = image.atlas(cells, columns=4, cell_size=128, origin="BOTTOM")
        head = anime_head(subdivisions=1)
        left, _ = eyes.build(head, texture=sheet)
        expressions.texture_swap(left, layout, columns=4, rows=2)
        self.assertEqual(left["expr_eye"], 0)
        material = left.material_slots[0].material
        assert material is not None and material.node_tree is not None
        mapping: Any = material.node_tree.nodes[expressions.MAPPING_NODE]
        np.testing.assert_allclose(tuple(mapping.inputs["Scale"].default_value)[:2], (0.25, 0.5))

        def view() -> npt.NDArray[np.uint8]:
            # 256 px: the view frames the eye's skirt behind the lids too, so its opening is smaller.
            return snapshot.view_pixels([left], "front", "TOON", size=256)

        def located(cell: str) -> None:
            column, row = layout[cell]
            np.testing.assert_allclose(tuple(mapping.inputs["Location"].default_value)[:2],
                                       (column / 4.0, (1 - row) / 2.0), atol=1e-6)

        bpy.context.view_layer.update()
        located("NORMAL")
        normal = view()
        left["expr_eye"] = list(layout).index("STAR")
        left.update_tag()
        bpy.context.view_layer.update()
        located("STAR")
        self.assertGreater(int(np.any(view() != normal, axis=-1).sum()), 50)

        # The TOON view samples the cell, not the whole atlas: index 0 looks like the NORMAL texture.
        plain_head = anime_head(subdivisions=1)
        plain, _ = eyes.build(plain_head, texture=cells["NORMAL"])
        expressions.show(left, "NORMAL")
        self.assertEqual(left["expr_eye"], 0)
        bpy.context.view_layer.update()
        located("NORMAL")
        reference = snapshot.view_pixels([plain], "front", "TOON", size=256).astype(np.int64)
        self.assertLess(float(np.abs(view().astype(np.int64) - reference).mean()), 2.0)

        # Setting the toon look up again keeps the swap.
        settings = toon.settings_of(left)
        _ = toon.setup(left, settings)
        expressions.show(left, "HEART")
        rebuilt = left.material_slots[0].material
        assert rebuilt is not None and rebuilt.node_tree is not None
        mapping = rebuilt.node_tree.nodes[expressions.MAPPING_NODE]
        bpy.context.view_layer.update()
        located("HEART")

        found = toon.contract(left)
        self.assertIn("ExpressionAtlas", found["textures"])
        self.assertTrue(found["textures"]["ExpressionAtlas"]["srgb"])
        self.assertEqual(found["expressions"], {"property": "expr_eye", "columns": 4, "rows": 2,
                                                "layout": {name: list(cell) for name, cell in layout.items()}})
        self.assertNotIn("expressions", toon.contract(plain))

        with self.assertRaisesRegex(ValueError, "layout"):
            expressions.texture_swap(left, {}, columns=4, rows=2)
        with self.assertRaisesRegex(ValueError, "layout"):
            expressions.texture_swap(left, {"A": (4, 0)}, columns=4, rows=2)
        with self.assertRaisesRegex(ValueError, "cell"):
            expressions.show(left, "GRIN")


class OverlayTest(unittest.TestCase):
    @override
    def setUp(self) -> None:
        _ = bpy.ops.wm.read_factory_settings(use_empty=True)

    def test_overlay_key(self) -> None:
        head = anime_head(subdivisions=1)
        mesh = head.data
        assert isinstance(mesh, bpy.types.Mesh)
        _ = toon.setup(head)
        _ = head.shape_key_add(name="Basis", from_mix=False)
        smile = head.shape_key_add(name="Smile", from_mix=False)
        count = len(mesh.vertices)
        smiling = key_positions(smile)
        smiling[::7, 2] += 0.002
        smile.data.foreach_set("co", smiling.ravel())
        keys = mesh.shape_keys
        assert keys is not None
        before = {key.name: key_positions(key) for key in keys.key_blocks}
        co = key_positions(keys.key_blocks["Basis"])
        surface = BVHTree.FromPolygons(co.tolist(), triangles(mesh), all_triangles=True)
        before_view = snapshot.view_pixels([head], "front", "TOON", size=256).astype(np.int64)

        name = expressions.overlay(head, "BLUSH")
        self.assertEqual(name, "ovl_BLUSH")
        blocks = keys.key_blocks
        for key_name, positions in before.items():
            np.testing.assert_array_equal(key_positions(blocks[key_name])[:count], positions)
        slot = next(i for i, s in enumerate(head.material_slots)
                    if s.material is not None and s.material.name.startswith("AgentOverlay"))
        material = head.material_slots[slot].material
        assert material is not None
        self.assertTrue(material.get("agent_draw_over"))
        added = np.arange(count, len(mesh.vertices))
        self.assertGreater(len(added), 8)

        def overlay_area(values: dict[str, float]) -> float:
            for block in blocks:
                block.value = values.get(block.name, 0.0)
            head.update_tag()
            depsgraph = bpy.context.evaluated_depsgraph_get()
            evaluated = head.evaluated_get(depsgraph).to_mesh()
            assert evaluated is not None
            try:
                return sum(p.area for p in evaluated.polygons if p.material_index == slot)
            finally:
                head.evaluated_get(depsgraph).to_mesh_clear()

        self.assertAlmostEqual(overlay_area({name: 0.0}), 0.0, places=10)
        self.assertAlmostEqual(overlay_area({"Smile": 1.0}), 0.0, places=10)  # other keys leave it collapsed
        self.assertGreater(overlay_area({name: 1.0}), 1e-4)

        grown = key_positions(blocks[name])[added]
        for point in grown:
            found = surface.find_nearest(point.tolist())
            assert found[0] is not None and found[3] is not None
            self.assertAlmostEqual(found[3], 0.0005, delta=0.0002)
        # On both cheeks: below the eyes, on either side.
        landmarks = head["agent_landmarks"]
        eye_bottom = min(co[landmarks["eye_bottom_L"]][2], co[landmarks["eye_bottom_R"]][2])
        mouth = co[landmarks["mouth_corner_L"]][2]
        self.assertTrue(np.all((grown[:, 2] < eye_bottom) & (grown[:, 2] > mouth - 0.01)))
        self.assertTrue(np.any(grown[:, 0] > 0.01) and np.any(grown[:, 0] < -0.01))

        # The TOON view shows the blush at 1 (pink: redder than the skin it covers), nothing at 0.
        blocks[name].value = 1.0
        head.update_tag()
        shown = snapshot.view_pixels([head], "front", "TOON", size=256).astype(np.int64)
        changed = np.any(shown != before_view, axis=-1)
        self.assertGreater(int(changed.sum()), 40)
        redder = (shown[changed, 0] - shown[changed, 1]) - (before_view[changed, 0] - before_view[changed, 1])
        self.assertGreater(float(redder.mean()), 10.0)

        # Setting the toon look up again keeps the overlay's slot.
        _ = toon.setup(head)
        kept = head.material_slots[slot].material
        self.assertIs(kept, material)

        with self.assertRaisesRegex(ValueError, "kind"):
            _ = expressions.overlay(head, "GRIN")
        with self.assertRaisesRegex(ValueError, "ovl_BLUSH"):
            _ = expressions.overlay(head, "BLUSH")
        for kind in ("SHADOW_LINES", "SWEAT", "ANGER_MARK", "TEARS"):
            with self.subTest(kind=kind):
                self.assertEqual(expressions.overlay(head, kind, scale=1.2), f"ovl_{kind}")

    def test_overlay_survives_saving(self) -> None:
        """A generated image's pixels are not saved with the file: the overlay came back black
        (Phase B review C2). Its colour is kept where it is see-through, too."""
        head = anime_head(subdivisions=1)
        _ = toon.setup(head)
        _ = expressions.overlay(head, "BLUSH")
        made = [image for image in bpy.data.images if image.users]
        self.assertTrue(made)
        before = {image.name: image_values(image) for image in made}
        for name, values in reloaded_pixels(made).items():
            np.testing.assert_allclose(values, before[name], atol=1e-6, err_msg=name)

    def test_overlay_that_fails_leaves_the_faces_their_materials(self) -> None:
        head = anime_head(subdivisions=1)
        mesh = head.data
        assert isinstance(mesh, bpy.types.Mesh)
        for name in ("Skin", "Lips"):
            mesh.materials.append(bpy.data.materials.new(name))
        own = np.arange(len(mesh.polygons), dtype=np.int32) % 2
        mesh.polygons.foreach_set("material_index", own)
        with mock.patch.object(expressions, "_add_pieces", side_effect=RuntimeError("it went wrong")), \
                self.assertRaisesRegex(RuntimeError, "it went wrong"):
            _ = expressions.overlay(head, "BLUSH")
        self.assertEqual(self.slot_materials(head), ["Skin", "Lips"])
        after = np.zeros_like(own)
        mesh.polygons.foreach_get("material_index", after)
        np.testing.assert_array_equal(after, own)

    def test_overlay_needs_landmarks(self) -> None:
        _ = bpy.ops.mesh.primitive_uv_sphere_add()
        sphere = bpy.context.active_object
        assert sphere is not None
        mesh = sphere.data
        assert isinstance(mesh, bpy.types.Mesh)
        count, materials = len(mesh.vertices), set(bpy.data.materials)
        with self.assertRaisesRegex(ValueError, "agent_landmarks"):
            _ = expressions.overlay(sphere, "BLUSH")
        self.assertEqual((len(mesh.vertices), set(bpy.data.materials), mesh.shape_keys), (count, materials, None))

    @staticmethod
    def slot_materials(head: bpy.types.Object) -> list[str | None]:
        return [s.material.name if s.material is not None else None for s in head.material_slots]

    @staticmethod
    def overlay_faces(mesh: bpy.types.Mesh, slot: int) -> int:
        indices = np.zeros(len(mesh.polygons), dtype=np.int32)
        mesh.polygons.foreach_get("material_index", indices)
        return int((indices == slot).sum())

    def test_overlay_on_a_head_without_materials(self) -> None:
        # A bare template head has no material slot: its faces keep an empty slot 0, the overlay
        # gets slot 1, and the toon look set up afterwards (and removed again) keeps the overlay.
        head = anime_head(subdivisions=1)
        mesh = head.data
        assert isinstance(mesh, bpy.types.Mesh)
        faces = len(mesh.polygons)
        _ = expressions.overlay(head, "BLUSH")
        self.assertEqual(self.slot_materials(head), [None, f"AgentOverlay_{head.name}_BLUSH"])
        self.assertEqual(self.overlay_faces(mesh, 0), faces)
        self.assertEqual(self.overlay_faces(mesh, 1), len(mesh.polygons) - faces)
        _ = expressions.overlay(head, "TEARS")  # the head's own faces are still there to place on
        _ = toon.setup(head)
        self.assertEqual(self.slot_materials(head), [f"AgentToon_{head.name}", f"AgentOverlay_{head.name}_BLUSH",
                                                     f"AgentOverlay_{head.name}_TEARS"])
        toon.remove(head)
        self.assertEqual(self.slot_materials(head), [None, f"AgentOverlay_{head.name}_BLUSH",
                                                     f"AgentOverlay_{head.name}_TEARS"])

    def test_toon_remove_keeps_overlays(self) -> None:
        # setup made slot 0; removing the toon look must not take the overlay's slot with it.
        head = anime_head(subdivisions=1)
        mesh = head.data
        assert isinstance(mesh, bpy.types.Mesh)
        _ = toon.setup(head)
        _ = expressions.overlay(head, "BLUSH")
        added = self.overlay_faces(mesh, 1)
        self.assertGreater(added, 0)
        toon.remove(head)
        self.assertEqual(self.slot_materials(head), [None, f"AgentOverlay_{head.name}_BLUSH"])
        self.assertEqual(self.overlay_faces(mesh, 1), added)

    def test_failed_overlay_leaves_the_head_as_it_was(self) -> None:
        # A failure after the slot, vertices and UV map are made takes all of them back.
        real = expressions._add_pieces  # pyright: ignore[reportPrivateUsage]

        def failing(*args: Any) -> None:
            real(*args)
            raise RuntimeError("made to fail")

        for setup_first in (True, False):
            with self.subTest(setup_first=setup_first):
                _ = bpy.ops.wm.read_factory_settings(use_empty=True)
                head = anime_head(subdivisions=1)
                mesh = head.data
                assert isinstance(mesh, bpy.types.Mesh)
                if setup_first:
                    _ = toon.setup(head)
                    _ = head.shape_key_add(name="Basis", from_mix=False)
                slots = self.slot_materials(head)
                uv_maps = [layer.name for layer in mesh.uv_layers]
                count, faces = len(mesh.vertices), len(mesh.polygons)
                keys = None if mesh.shape_keys is None else [k.name for k in mesh.shape_keys.key_blocks]
                materials, images = set(bpy.data.materials), set(bpy.data.images)
                expressions._add_pieces = failing  # pyright: ignore[reportPrivateUsage]
                try:
                    with self.assertRaisesRegex(RuntimeError, "made to fail"):
                        _ = expressions.overlay(head, "BLUSH")
                finally:
                    expressions._add_pieces = real  # pyright: ignore[reportPrivateUsage]
                self.assertEqual(self.slot_materials(head), slots)
                self.assertEqual(len(mesh.materials), len(slots))
                self.assertEqual([layer.name for layer in mesh.uv_layers], uv_maps)
                self.assertEqual((len(mesh.vertices), len(mesh.polygons)), (count, faces))
                self.assertEqual(None if mesh.shape_keys is None else [k.name for k in mesh.shape_keys.key_blocks],
                                 keys)
                self.assertEqual((set(bpy.data.materials), set(bpy.data.images)), (materials, images))
                # And the head still takes an overlay.
                self.assertEqual(expressions.overlay(head, "BLUSH"), "ovl_BLUSH")


class DrawOverHairTest(unittest.TestCase):
    @override
    def setUp(self) -> None:
        _ = bpy.ops.wm.read_factory_settings(use_empty=True)

    def test_draw_over_hair(self) -> None:
        brow = plane("Brow", (0.0, 0.0, 0.0), 0.04, 0.01)
        fringe = plane("Fringe", (-0.01, -0.01, 0.0), 0.02, 0.04)  # in front of the brow's left half
        fringe_mesh = fringe.data
        assert isinstance(fringe_mesh, bpy.types.Mesh)
        _ = fringe_mesh.attributes.new("hair_strand", 'INT', 'FACE')
        brow_color, hair_color = (0.02, 0.02, 0.02), (0.9, 0.5, 0.1)
        flat: dict[str, Any] = {"shadow_tint": (1.0, 1.0, 1.0, 1.0), "outline_width": 0.0}
        _ = toon.setup(fringe, base_color=(*hair_color, 1.0), **flat)
        _ = toon.setup(brow, base_color=(*brow_color, 1.0), draw_over=True, **flat)

        buffer = snapshot.gbuffer([brow, fringe], "front", size=128)
        hidden = buffer.without([fringe.name])
        self.assertEqual(hidden.names, [brow.name])
        covered = (buffer.object == buffer.names.index(fringe.name)) & (hidden.object == 0)
        brow_only = buffer.object == buffer.names.index(brow.name)
        self.assertGreater(int(covered.sum()), 30)

        def shaded() -> npt.NDArray[np.float64]:
            return toon.shade(snapshot.gbuffer([brow, fringe], "front", size=128))[..., :3].astype(np.float64)

        blend = srgb8(0.5 * np.array(hair_color) + 0.5 * np.array(brow_color))
        over = shaded()
        np.testing.assert_allclose(over[covered], np.tile(blend, (int(covered.sum()), 1)), atol=1.0)
        np.testing.assert_allclose(over[brow_only], np.tile(srgb8(brow_color), (int(brow_only.sum()), 1)), atol=1.0)

        _ = toon.setup(brow, toon.settings_of(brow), draw_over=False)
        under = shaded()
        np.testing.assert_allclose(under[covered], np.tile(srgb8(hair_color), (int(covered.sum()), 1)), atol=1.0)

        # A material slot can draw over hair too.
        toon_material = brow.material_slots[0].material
        assert toon_material is not None
        toon_material["agent_draw_over"] = True
        np.testing.assert_allclose(shaded()[covered], np.tile(blend, (int(covered.sum()), 1)), atol=1.0)


class ExpressionMinorsTest(unittest.TestCase):
    """Gap list 5's deferred minors for overlays and texture swaps (G29, the Phase B review)."""

    @override
    def setUp(self) -> None:
        _ = bpy.ops.wm.read_factory_settings(use_empty=True)

    def test_overlay_keeps_the_heads_uv_map_active(self) -> None:
        """A head without a UV map gets an empty one for its own faces first: OVERLAY_UV is not
        the map its textures, and a later unwrap, use."""
        head = anime_head(subdivisions=0)
        mesh = cast(bpy.types.Mesh, head.data)
        while mesh.uv_layers:
            mesh.uv_layers.remove(mesh.uv_layers[0])
        _ = expressions.overlay(head, "BLUSH")
        active = mesh.uv_layers.active
        assert active is not None
        self.assertNotEqual(active.name, expressions.OVERLAY_UV)
        self.assertFalse(mesh.uv_layers[expressions.OVERLAY_UV].active_render)

    def test_failed_texture_swap_rebuilds_the_toon_material(self) -> None:
        """A texture swap that fails after the toon material was rebuilt for it builds it again
        as it was: no Mapping node driven by a property that is gone."""
        sheet, layout = image.atlas(expressions.eye_cells(32), columns=4, cell_size=32, origin="BOTTOM")
        left, _ = eyes.build(anime_head(subdivisions=1), texture=sheet)
        with mock.patch.object(expressions, "_map_material", side_effect=RuntimeError("late")), \
                self.assertRaises(RuntimeError):
            expressions.texture_swap(left, layout, columns=4, rows=2)
        self.assertNotIn("expr_eye", left.keys())
        material = left.material_slots[0].material
        assert material is not None and material.node_tree is not None
        self.assertNotIn(expressions.MAPPING_NODE, material.node_tree.nodes)

    def test_texture_swap_refuses_a_shared_material(self) -> None:
        """A material another object uses too is refused (its Mapping node could follow only one
        of them), and nothing is changed."""
        atlas = bpy.data.images.new("Atlas", 8, 4)
        first, second = plane("First", (0.0, 0.0, 0.0), 1.0, 1.0), plane("Second", (2.0, 0.0, 0.0), 1.0, 1.0)
        material = image_material(first, atlas)
        cast(bpy.types.Mesh, second.data).materials.append(material)
        with self.assertRaisesRegex(ValueError, "Second"):
            expressions.texture_swap(first, {"A": (0, 0), "B": (1, 0)}, columns=2, rows=1)
        assert material.node_tree is not None
        self.assertNotIn(expressions.MAPPING_NODE, material.node_tree.nodes)
        self.assertNotIn("expr_eye", first.keys())

    def test_texture_swap_leaves_a_shared_material_it_does_not_change(self) -> None:
        """A face material that does not sample the atlas (a skin the body uses too) is not touched
        by the swap, so sharing it is no reason to refuse."""
        atlas = bpy.data.images.new("Atlas", 8, 4)
        face, body = plane("Face", (0.0, 0.0, 0.0), 1.0, 1.0), plane("Body", (2.0, 0.0, 0.0), 1.0, 1.0)
        material = image_material(face, atlas)
        skin = bpy.data.materials.new("Skin")
        for obj in (face, body):
            cast(bpy.types.Mesh, obj.data).materials.append(skin)
        expressions.texture_swap(face, {"A": (0, 0), "B": (1, 0)}, columns=2, rows=1)
        assert material.node_tree is not None
        self.assertIn(expressions.MAPPING_NODE, material.node_tree.nodes)
        self.assertTrue(skin.node_tree is None or expressions.MAPPING_NODE not in skin.node_tree.nodes)
        self.assertEqual(face["expr_eye"], 0)

    def test_overlay_refuses_edit_mode(self) -> None:
        """A head in Edit mode is refused: bmesh would read stale data and leaving Edit mode would
        write over the overlay."""
        head = anime_head(subdivisions=0)
        view_layer = bpy.context.view_layer
        assert view_layer is not None
        view_layer.objects.active = head
        _ = bpy.ops.object.mode_set(mode='EDIT')
        try:
            with self.assertRaisesRegex(ValueError, "Edit mode"):
                _ = expressions.overlay(head, "BLUSH")
        finally:
            _ = bpy.ops.object.mode_set(mode='OBJECT')
        self.assertIsNone(cast(bpy.types.Mesh, head.data).shape_keys)

    def test_eye_hole_ignores_overlay_pieces(self) -> None:
        """An overlay's pieces, even weighted to the eye ring, are not taken for the eye's hole
        (a piece's border is a loop of open edges longer than a coarse head's eye ring)."""
        head = anime_head(subdivisions=0)
        ring = eyes._boundary_ring(head, "L")  # pyright: ignore[reportPrivateUsage] (the hole finder under test)
        count = len(cast(bpy.types.Mesh, head.data).vertices)
        _ = expressions.overlay(head, "TEARS")
        added = list(range(count, len(cast(bpy.types.Mesh, head.data).vertices)))
        head.vertex_groups["eye_ring_L"].add(added, 1.0, 'REPLACE')
        np.testing.assert_array_equal(eyes._boundary_ring(head, "L"), ring)  # pyright: ignore[reportPrivateUsage] (as above)

    def test_overlay_follows_other_keys(self) -> None:
        """In another key each piece stays collapsed but moves as that key moves the face under
        its centre, so a blush rides a cheek squint."""
        head = anime_head(subdivisions=0)
        mesh = cast(bpy.types.Mesh, head.data)
        _ = head.shape_key_add(name="Basis", from_mix=False)
        lift = head.shape_key_add(name="Lift", from_mix=False)
        raised = key_positions(lift)
        raised[:, 2] += 0.003
        lift.data.foreach_set("co", raised.ravel())
        count = len(mesh.vertices)
        name = expressions.overlay(head, "BLUSH")
        keys = mesh.shape_keys
        assert keys is not None
        moved = key_positions(keys.key_blocks["Lift"])[count:] - key_positions(keys.key_blocks["Basis"])[count:]
        np.testing.assert_allclose(moved, np.tile([0.0, 0.0, 0.003], (len(moved), 1)), atol=1e-7)
        self.assertGreater(len(moved), 8)
        self.assertIn(name, keys.key_blocks)

    def test_outline_cut_follows_the_cell(self) -> None:
        """With alpha_from_base_color the outline is cut by the cell shown, as the surface is: its
        base colour image is sampled through the driven Mapping node too."""
        card = plane("Card", (0.0, 0.0, 0.0), 1.0, 1.0)
        atlas = bpy.data.images.new("Atlas", 8, 4, alpha=True)
        _ = toon.setup(card, base_color=atlas.name, alpha_from_base_color=True)
        expressions.texture_swap(card, {"A": (0, 0), "B": (1, 0)}, columns=2, rows=1)
        tree = bpy.data.materials[f"AgentOutline_{card.name}"].node_tree
        assert tree is not None
        mapping = tree.nodes.get(expressions.MAPPING_NODE)
        self.assertIsNotNone(mapping)
        texture = next(node for node in tree.nodes if node.bl_idname == "ShaderNodeTexImage")
        links = cast(Any, texture).inputs["Vector"].links
        self.assertEqual(links[0].from_node.name, expressions.MAPPING_NODE)
        self.assertGreater(len(tree.animation_data.drivers) if tree.animation_data is not None else 0, 0)

    def test_atlas_keeps_float_files_linear(self) -> None:
        """With srgb=True a float file's cell (EXR, HDR: linear values) is not decoded from sRGB."""
        folder = Path(tempfile.mkdtemp(prefix="agent_atlas_exr_"))
        self.addCleanup(shutil.rmtree, folder, True)
        made = bpy.data.images.new("half", 4, 4, float_buffer=True)
        settings = made.colorspace_settings
        assert settings is not None
        # Saved as it is, so the file holds linear 0.5; set first, as a change clears the pixels.
        settings.name = 'Non-Color'  # pyright: ignore[reportAttributeAccessIssue] (the stub's enum lists only the default)
        made.pixels.foreach_set(cast(Any, np.full(64, 0.5, dtype=np.float32)))
        made.filepath_raw = str(folder / "half.exr")
        made.file_format = 'OPEN_EXR'
        made.save()
        bpy.data.images.remove(made)
        sheet, _ = image.atlas({"half": str(folder / "half.exr")}, columns=1, cell_size=4, origin="TOP", srgb=True)
        np.testing.assert_allclose(sheet[..., :3], 0.5, atol=1e-3)


if __name__ == "__main__":
    _ = unittest.main()
