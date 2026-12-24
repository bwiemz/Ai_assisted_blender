# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# (tmp is set in setUp, as unittest does)
# pyright: reportUninitializedInstanceVariable=false

"""Foliage LODs: ``agent.foliage`` LOD chains, Cycles billboards and wind data."""

import itertools
import tempfile
import unittest
from pathlib import Path
from typing import override

import bpy
import numpy as np
import numpy.typing as npt
from agent import foliage

F64 = npt.NDArray[np.float64]


def mesh_of(obj: bpy.types.Object) -> bpy.types.Mesh:
    mesh = obj.data
    assert isinstance(mesh, bpy.types.Mesh)
    return mesh


def float_attribute(mesh: bpy.types.Mesh, name: str) -> F64:
    attribute = next((a for a in mesh.attributes if a.name == name), None)
    assert isinstance(attribute, bpy.types.FloatAttribute), name
    values = np.empty(len(mesh.vertices), dtype=np.float32)
    attribute.data.foreach_get("value", values)
    return values.astype(np.float64)


def int_attribute(mesh: bpy.types.Mesh, name: str) -> npt.NDArray[np.int64]:
    attribute = next((a for a in mesh.attributes if a.name == name), None)
    assert isinstance(attribute, bpy.types.IntAttribute), name
    values = np.empty(len(mesh.vertices), dtype=np.int32)
    attribute.data.foreach_get("value", values)
    return values.astype(np.int64)


def positions(mesh: bpy.types.Mesh) -> F64:
    co = np.empty(len(mesh.vertices) * 3, dtype=np.float32)
    mesh.vertices.foreach_get("co", co)
    return co.reshape(-1, 3).astype(np.float64)


def triangles(mesh: bpy.types.Mesh) -> int:
    totals = np.empty(len(mesh.polygons), dtype=np.int32)
    mesh.polygons.foreach_get("loop_total", totals)
    return int((totals - 2).sum())


def load_pixels(path: str | Path) -> npt.NDArray[np.float32]:
    image = bpy.data.images.load(str(path), check_existing=False)
    try:
        settings = image.colorspace_settings
        assert settings is not None
        settings.name = 'Non-Color'  # pyright: ignore[reportAttributeAccessIssue]
        size = np.zeros(2, dtype=np.int32)
        image.size.foreach_get(size)
        width, height = int(size[0]), int(size[1])
        pixels = np.empty(width * height * 4, dtype=np.float32)
        image.pixels.foreach_get(pixels)
        return pixels.reshape(height, width, 4)
    finally:
        bpy.data.images.remove(image)


class FoliageLodTest(unittest.TestCase):
    tmp: tempfile.TemporaryDirectory[str]

    @override
    def setUp(self) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def tree(self, species: str = "broadleaf", seed: int = 3) -> tuple[bpy.types.Object, foliage.Skeleton]:
        skeleton = foliage.grow(foliage.SPECIES[species], seed=seed)
        return foliage.build_tree(skeleton, name=species.title()), skeleton

    def test_lod_triangles_decrease_and_meet_budgets(self) -> None:
        for species in ("broadleaf", "conifer"):
            tree, skeleton = self.tree(species)
            tree.location = (3.0, -2.0, 0.5)
            bpy.context.view_layer.update()
            chain = foliage.make_lods(tree, skeleton, out_dir=self.tmp.name, billboard_size=64)
            self.assertEqual([o.name for o in chain], [tree.name] + [f"{tree.name}_LOD{i}" for i in (1, 2, 3)])
            counts = [triangles(mesh_of(o)) for o in chain]
            self.assertEqual(counts, [int(o["agent_lod"]["triangles"]) for o in chain])
            self.assertTrue(all(a > b for a, b in itertools.pairwise(counts)), (species, counts))
            for obj, budget in zip(chain[1:3], (0.5, 0.2), strict=True):
                record = obj["agent_lod"]
                self.assertTrue(record["met_budget"], (species, obj.name, counts))
                self.assertLessEqual(counts[obj["agent_lod"]["level"]], budget * counts[0])
                # The mildest build that fits: not a needlessly crude one.
                self.assertGreater(counts[obj["agent_lod"]["level"]], 0.25 * budget * counts[0], (species, counts))
                self.assertEqual(record["budget"], budget)
            self.assertEqual(counts[3], 8)  # 4 crossed quads
            self.assertEqual(chain[3]["agent_lod"]["budget"], "BILLBOARD")
            bark, leaves = mesh_of(tree).materials
            for obj in chain:
                self.assertEqual(np.abs(np.array(obj.matrix_world) - np.array(tree.matrix_world)).max(), 0.0)
                self.assertEqual(set(obj.users_collection), set(tree.users_collection))
            for obj in chain[1:3]:
                mesh = mesh_of(obj)
                self.assertEqual(list(mesh.materials), [bark, leaves])
                # Leaf faces keep the leaf slot (replacing slots must not reset material indices).
                material = np.empty(len(mesh.polygons), dtype=np.int32)
                mesh.polygons.foreach_get("material_index", material)
                start = np.empty(len(mesh.polygons), dtype=np.int32)
                mesh.polygons.foreach_get("loop_start", start)
                corner_vertex = np.empty(len(mesh.loops), dtype=np.int32)
                mesh.loops.foreach_get("vertex_index", corner_vertex)
                leaf_face = int_attribute(mesh, "leaf")[corner_vertex[start]] >= 0
                self.assertTrue(leaf_face.any())  # leaves (LOD1) or cluster cards (LOD2)
                np.testing.assert_array_equal(material, np.where(leaf_face, 1, 0))
            # The LODs' own materials were dropped, not left behind.
            self.assertFalse([m.name for m in bpy.data.materials if m.name.startswith(f"{tree.name}_LOD")
                              and not m.name.endswith("_LOD3")])
            for obj in chain:
                names = {a.name for a in mesh_of(obj).attributes}
                self.assertTrue(set(foliage.WIND_ATTRIBUTES) <= names, obj.name)
            for obj in chain:
                bpy.data.objects.remove(obj)

    def test_lods_stay_within_lod0_build(self) -> None:
        skeleton = foliage.grow(foliage.SPECIES["broadleaf"], seed=3)
        bare = foliage.build_tree(skeleton, name="Bare", leaves=False, max_level=2, min_radius=0.01)
        chain = foliage.make_lods(bare, skeleton, levels=3, budgets=(None, 0.5, 0.2))
        counts = [int(o["agent_lod"]["triangles"]) for o in chain]
        self.assertTrue(all(a > b for a, b in itertools.pairwise(counts)), counts)
        for obj in chain:
            mesh = mesh_of(obj)
            self.assertEqual(int(int_attribute(mesh, "leaf").max()), -1, obj.name)
            self.assertLessEqual(int(int_attribute(mesh, "level").max()), 2, obj.name)
        record = bare["agent_foliage"]
        self.assertEqual((record["with_leaves"], record["max_level"], record["min_radius"], record["leaf_clusters"]),
                         (False, 2, 0.01, -1))

    def test_edit_mode_and_rollback(self) -> None:
        tree, skeleton = self.tree("bush")
        view_layer = bpy.context.view_layer
        assert view_layer is not None
        everything = (bpy.data.objects, bpy.data.meshes, bpy.data.materials, bpy.data.images, bpy.data.scenes)
        before = [set(c) for c in everything]
        view_layer.objects.active = tree
        tree.select_set(True)
        _ = bpy.ops.object.mode_set(mode='EDIT')
        for call in (lambda: foliage.make_lods(tree, skeleton, out_dir=self.tmp.name),
                     lambda: foliage.bake_billboard(tree, out_dir=self.tmp.name)):
            with self.assertRaises(ValueError) as caught:
                _ = call()
            self.assertIn("Edit mode", str(caught.exception))
        _ = bpy.ops.object.mode_set(mode='OBJECT')
        # A failure at the last level (a billboard size out of range) takes the earlier ones with it.
        with self.assertRaises(ValueError):
            _ = foliage.make_lods(tree, skeleton, out_dir=self.tmp.name, billboard_size=8)
        self.assertEqual([set(c) for c in everything], before)
        self.assertIsNone(tree.get("agent_lod"))
        with self.assertRaises(ValueError):
            _ = foliage.bake_billboard(tree, views=16, size=2048, out_dir=self.tmp.name)  # 8192 x 8192

    def test_lods_of_a_tree_in_no_collection(self) -> None:
        tree, skeleton = self.tree("bush")
        for collection in tree.users_collection:
            collection.objects.unlink(tree)
        chain = foliage.make_lods(tree, skeleton, levels=2, budgets=(None, 0.6))
        scene = bpy.context.scene
        assert scene is not None
        self.assertIn(chain[1].name, scene.collection.objects)

    def test_make_lods_bad_input(self) -> None:
        tree, skeleton = self.tree("bush")
        for kwargs in ({"budgets": (0.5, 0.2, "BILLBOARD", None)}, {"levels": 3},
                       {"budgets": (None, 0.2, 0.5, "BILLBOARD")}, {"budgets": (None, "BILLBOARD", 0.2, 0.1)},
                       {"budgets": (None, 1.5, 0.2, "BILLBOARD")}, {"levels": 0, "budgets": ()}):
            with self.assertRaises(ValueError, msg=str(kwargs)):
                _ = foliage.make_lods(tree, skeleton, out_dir=self.tmp.name, **kwargs)  # pyright: ignore[reportArgumentType]
        bpy.ops.mesh.primitive_cube_add()
        cube = bpy.context.active_object
        assert cube is not None
        with self.assertRaises(ValueError):
            _ = foliage.make_lods(cube, skeleton)
        chain = foliage.make_lods(tree, skeleton, levels=2, budgets=(None, 0.6), wind=False)
        self.assertEqual(len(chain), 2)
        self.assertNotIn("wind_trunk", {a.name for a in mesh_of(chain[1]).attributes})

    def test_billboard_atlas_coverage(self) -> None:
        tree, _skeleton = self.tree("bush")
        scenes, cameras = len(bpy.data.scenes), len(bpy.data.cameras)
        before = set(bpy.data.materials)
        images = set(bpy.data.images)
        info = foliage.bake_billboard(tree, views=8, size=64, out_dir=self.tmp.name)
        self.assertEqual(info["grid"], [4, 2])
        self.assertEqual(len(info["coverage"]), 8)
        for coverage in info["coverage"]:
            self.assertGreater(coverage, 0.05)
            self.assertLess(coverage, 0.95)
        albedo, normal = load_pixels(info["albedo"]), load_pixels(info["normal"])
        self.assertEqual(albedo.shape, (2 * 64, 4 * 64, 4))
        self.assertEqual(normal.shape, albedo.shape)
        for k, coverage in enumerate(info["coverage"]):
            cx, cy = k % 4, k // 4
            cell = albedo[cy * 64:(cy + 1) * 64, cx * 64:(cx + 1) * 64, 3]
            self.assertAlmostEqual(float((cell > 0.5).mean()), coverage, delta=0.01)
        opaque = albedo[..., 3] > 0.5
        # Both materials show: green leaves (0.25, 0.5, 0.2) and brown bark (0.32, 0.22, 0.15).
        rgb = albedo[opaque][:, :3]
        self.assertGreater(float((rgb[:, 1] > rgb[:, 0] + 0.05).mean()), 0.3)
        self.assertGreater(float((rgb[:, 0] > rgb[:, 1] + 0.05).mean()), 0.01)
        # Colour spreads past the alpha's edge for mipmaps; normals are flat outside.
        self.assertGreater(float((albedo[~opaque][:, :3].max(axis=1) > 0.05).mean()), 0.02)
        outside = normal[..., 3] == 0.0
        np.testing.assert_allclose(normal[outside][:, :3], np.broadcast_to((0.5, 0.5, 1.0), (int(outside.sum()), 3)),
                                   atol=1.0 / 255.0)
        board = info["object"]
        self.assertEqual(triangles(mesh_of(board)), 8)
        self.assertEqual(len(mesh_of(board).materials), 1)
        # Temporaries are gone; the tree keeps its own materials.
        self.assertEqual((len(bpy.data.scenes), len(bpy.data.cameras)), (scenes, cameras))
        self.assertEqual(set(bpy.data.materials) - before, set(mesh_of(board).materials))
        self.assertFalse([d.name for d in (*bpy.data.meshes, *bpy.data.objects) if d.name.startswith("__agent")])
        # Only the two atlases are new images (no Render Result left holding the last view).
        self.assertEqual({Path(bpy.path.abspath(i.filepath)).name for i in set(bpy.data.images) - images},
                         {Path(info["albedo"]).name, Path(info["normal"]).name})

    def test_billboard_normals_are_opengl_camera_space(self) -> None:
        bpy.ops.mesh.primitive_uv_sphere_add(radius=1.0, segments=48, ring_count=24, location=(0.0, 0.0, 1.0))
        bpy.ops.object.shade_smooth()
        sphere = bpy.context.active_object
        assert sphere is not None
        info = foliage.bake_billboard(sphere, views=4, size=64, out_dir=self.tmp.name, crossed=False)
        self.assertEqual(triangles(mesh_of(info["object"])), 2)
        normal = load_pixels(info["normal"])
        radius = 32.0 / 1.04  # the frame is the sphere's width plus 4%
        for k in range(4):
            cx, cy = k % info["grid"][0], k // info["grid"][0]
            cell = normal[cy * 64:(cy + 1) * 64, cx * 64:(cx + 1) * 64, :3]
            offset = int(radius * 0.8)
            np.testing.assert_allclose(cell[32, 32], (0.5, 0.5, 1.0), atol=0.04)
            self.assertGreater(cell[32, 32 + offset, 0], 0.85)  # right: +R
            self.assertLess(cell[32, 32 - offset, 0], 0.15)
            self.assertGreater(cell[32 + offset, 32, 1], 0.85)  # up (rows run bottom to top): +G
            self.assertLess(cell[32 - offset, 32, 1], 0.15)

    def test_billboard_bad_input(self) -> None:
        tree, _skeleton = self.tree("bush")
        for kwargs in ({"views": 0}, {"views": 17}, {"size": 8}, {"samples": 0}):
            with self.assertRaises(ValueError, msg=str(kwargs)):
                _ = foliage.bake_billboard(tree, out_dir=self.tmp.name, **kwargs)  # pyright: ignore[reportArgumentType]
        empty = bpy.data.objects.new("Empty", bpy.data.meshes.new("Empty"))
        with self.assertRaises(ValueError):
            _ = foliage.bake_billboard(empty, out_dir=self.tmp.name)
        with self.assertRaises(TypeError):
            _ = foliage.bake_billboard(bpy.data.objects.new("Nothing", None), out_dir=self.tmp.name)
        # An object name cannot steer the files out of out_dir.
        tree.name = "../../escape/tree"
        info = foliage.bake_billboard(tree, views=1, size=16, out_dir=self.tmp.name)
        for key in ("albedo", "normal"):
            self.assertEqual(Path(info[key]).parent, Path(self.tmp.name))
            self.assertTrue(Path(info[key]).is_file())

    def test_wind_weights_ranges_and_monotonic(self) -> None:
        tree, skeleton = self.tree("broadleaf")
        foliage.wind_weights(tree, skeleton)
        mesh = mesh_of(tree)
        trunk, branch_weight, flutter, phase, level = (float_attribute(mesh, n) for n in (
            "wind_trunk", "wind_branch", "wind_leaf", "wind_phase", "wind_level"))
        for values in (trunk, branch_weight, flutter, phase):
            self.assertGreaterEqual(float(values.min()), 0.0)
            self.assertLessEqual(float(values.max()), 1.0)
        co = positions(mesh)
        branch, leaf = int_attribute(mesh, "branch"), int_attribute(mesh, "leaf")
        t = float_attribute(mesh, "branch_t")
        # Trunk weight rises with height, from 0 at the root.
        order = np.argsort(co[:, 2])
        self.assertTrue(np.all(np.diff(trunk[order]) >= -1e-6))
        self.assertLess(float(trunk[co[:, 2] < 0.01 * skeleton.height].max(initial=0.0)), 1e-3)
        self.assertGreater(float(trunk.max()), 0.8)
        # Branch weight: 0 on the trunk, rising along each branch.
        bark = leaf < 0
        self.assertEqual(float(branch_weight[bark & (branch == 0)].max()), 0.0)
        checked = 0
        for index in np.unique(branch[bark & (branch > 0)])[:200]:
            mine = np.flatnonzero(bark & (branch == index))
            along = mine[np.argsort(t[mine], kind="stable")]
            self.assertTrue(np.all(np.diff(branch_weight[along]) >= -1e-6), index)
            checked += 1
        self.assertGreater(checked, 100)
        # Deeper levels weigh more at their base than shallower ones.
        levels = np.array([b.level for b in skeleton.branches])
        base_by_level = [float(branch_weight[bark & (levels[branch] == lv)].min()) for lv in (1, 2, 3)]
        self.assertTrue(all(a < b for a, b in itertools.pairwise(base_by_level)))
        # Leaves flutter from 0 at the stalk; their pivot is the stalk; bark does not flutter.
        self.assertEqual(float(flutter[bark].max()), 0.0)
        self.assertGreater(float(flutter[~bark].max()), 0.5)
        self.assertTrue(np.all(level[~bark] == len(skeleton.species.levels)))
        # Phase is one value per branch.
        for index in np.unique(branch[bark])[:50]:
            self.assertEqual(len(np.unique(phase[(branch == index) & bark])), 1)
        # Engine-facing layout: colour RGBA = trunk, branch, leaf, phase; UV maps after UVMap.
        colors = mesh.color_attributes
        self.assertEqual(colors.active_color_name, "Wind")
        self.assertEqual(colors.default_color_name, "Wind")
        color = colors["Wind"]
        assert isinstance(color, bpy.types.FloatColorAttribute)
        rgba = np.empty(len(mesh.vertices) * 4, dtype=np.float32)
        color.data.foreach_get("color", rgba)
        np.testing.assert_allclose(rgba.reshape(-1, 4), np.stack((trunk, branch_weight, flutter, phase), axis=1),
                                   atol=1e-6)
        self.assertEqual([layer.name for layer in mesh.uv_layers], ["UVMap", "WindPivot", "WindPivotZ"])
        active = mesh.uv_layers.active
        assert active is not None
        self.assertEqual(active.name, "UVMap")
        self.assertTrue(mesh.uv_layers["UVMap"].active_render)
        self.assertEqual(set(foliage.WIND_LAYOUT["uv_maps"]), {"UVMap", "WindPivot", "WindPivotZ"})
        # Running it twice replaces the data rather than adding more.
        foliage.wind_weights(tree, skeleton)
        self.assertEqual(len(mesh.uv_layers), 3)
        self.assertEqual(sum(1 for a in mesh.color_attributes if a.name == "Wind"), 1)

    def test_preview_wind_moves_tips_more_than_base(self) -> None:
        tree, skeleton = self.tree("broadleaf")
        with self.assertRaises(ValueError):
            _ = foliage.preview_wind(tree)
        foliage.wind_weights(tree, skeleton)
        mesh = mesh_of(tree)
        co = positions(mesh)
        np.testing.assert_allclose(foliage.preview_wind(tree, strength=0.0, time=1.0), co)
        moved = np.linalg.norm(foliage.preview_wind(tree, strength=1.0, time=0.7) - co, axis=1)
        branch, leaf = int_attribute(mesh, "branch"), int_attribute(mesh, "leaf")
        t = float_attribute(mesh, "branch_t")
        base = (branch == 0) & (co[:, 2] < 0.1 * skeleton.height)
        tips = (leaf < 0) & (branch > 0) & (t > 0.9)
        self.assertLess(float(moved[base].max()), 0.01)
        self.assertGreater(float(np.median(moved[tips])), 5.0 * float(moved[base].mean()))
        # The mesh itself is not moved, and the motion changes over time.
        np.testing.assert_array_equal(positions(mesh), co)
        later = foliage.preview_wind(tree, strength=1.0, time=1.9)
        self.assertGreater(float(np.abs(later - foliage.preview_wind(tree, strength=1.0, time=0.7)).max()), 1e-3)

    def test_billboard_lod_gets_trunk_sway_only(self) -> None:
        tree, skeleton = self.tree("bush")
        info = foliage.bake_billboard(tree, views=4, size=32, out_dir=self.tmp.name)
        board = info["object"]
        foliage.wind_weights(board, skeleton)
        mesh = mesh_of(board)
        for name in ("wind_branch", "wind_leaf", "wind_phase"):
            self.assertEqual(float(np.abs(float_attribute(mesh, name)).max()), 0.0)
        trunk = float_attribute(mesh, "wind_trunk")
        co = positions(mesh)
        self.assertEqual(float(trunk[co[:, 2] <= co[:, 2].min() + 1e-6].max()), 0.0)
        self.assertGreater(float(trunk.max()), 0.5)


if __name__ == "__main__":
    unittest.main()
