# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# pyright: reportUninitializedInstanceVariable=false

"""LOD levels that keep their source's shape keys, shape-key drivers and attributes
(``agent.export.make_lods``), and the morph targets export manifests list per level."""

import json
import math
import shutil
import tempfile
import time
import unittest
from pathlib import Path
from typing import cast, override
from unittest import mock

import agent
import bpy
import numpy as np
import numpy.typing as npt
from agent import export, eyes, skin, snapshot, toon
from agent.export import lod as lod_module
from agent.retopo import anime_head
from agent.rig import face_shapes, rbf
from mathutils.bvhtree import BVHTree
from test_rbf import ELBOW_POSES, shape_value
from test_skin import TWO_BONES, armature, mesh_object, pose_bones


def key_of(obj: bpy.types.Object) -> bpy.types.Key:
    assert isinstance(obj.data, bpy.types.Mesh) and obj.data.shape_keys is not None, obj.name
    return obj.data.shape_keys


def surface(obj: bpy.types.Object) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.int32]]:
    """The evaluated mesh's vertices (object space) and triangles."""
    bpy.context.view_layer.update()
    evaluated = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    mesh = evaluated.to_mesh()
    assert mesh is not None
    try:
        points = np.empty(len(mesh.vertices) * 3)
        mesh.vertices.foreach_get("co", points)
        mesh.calc_loop_triangles()
        triangles = np.empty(len(mesh.loop_triangles) * 3, dtype=np.int32)
        mesh.loop_triangles.foreach_get("vertices", triangles)
    finally:
        evaluated.to_mesh_clear()
    return points.reshape(-1, 3), triangles.reshape(-1, 3)


def keyed_head(subdivisions: int = 1) -> bpy.types.Object:
    """The anime head template with ARKit's 52 shapes."""
    head = anime_head(subdivisions=subdivisions)
    _ = face_shapes.add_arkit_shapes(head)
    return head


class LodShapeKeyTest(unittest.TestCase):
    @override
    def setUp(self) -> None:
        _ = bpy.ops.wm.read_factory_settings(use_empty=True)

    def test_lod_keeps_arkit_keys(self) -> None:
        head = keyed_head()
        key = key_of(head)
        # Settings each level must carry over.
        key.key_blocks["jawOpen"].slider_max = 1.5
        key.key_blocks["jawOpen"].slider_min = -0.25
        key.key_blocks["cheekPuff"].mute = True
        key.key_blocks["mouthClose"].relative_key = key.key_blocks["jawOpen"]
        key.key_blocks["eyeBlinkLeft"].vertex_group = head.vertex_groups[0].name
        key.key_blocks["mouthSmileLeft"].value = 0.3
        mesh = head.data
        assert isinstance(mesh, bpy.types.Mesh)
        _ = mesh.color_attributes.new("PaintMask", 'BYTE_COLOR', 'CORNER')
        chain = export.make_lods(head, ratios=(1.0, 0.5, 0.25))
        names = [block.name for block in key.key_blocks]
        self.assertEqual(len(names), 53)  # the basis and the 52 shapes
        for lod in chain[1:]:
            with self.subTest(lod=lod.name):
                lod_key = key_of(lod)
                self.assertEqual([block.name for block in lod_key.key_blocks], names)
                for source, copy in zip(key.key_blocks, lod_key.key_blocks, strict=True):
                    for field in ("slider_min", "slider_max", "vertex_group", "mute", "value", "interpolation"):
                        self.assertEqual(getattr(copy, field), getattr(source, field), (source.name, field))
                    self.assertEqual(copy.relative_key.name, source.relative_key.name, source.name)
                lod_mesh = lod.data
                assert isinstance(lod_mesh, bpy.types.Mesh)
                self.assertIn("PaintMask", lod_mesh.color_attributes)
                self.assertIn("UVMap", lod_mesh.uv_layers)
                record = export.lod_record(lod)
                assert record is not None
                self.assertEqual(record["lost_attributes"], [])
        # jawOpen alone at 1 (new keys start at 1): every LOD vertex lies on the source's open-jaw surface.
        for obj in chain:
            for block in key_of(obj).key_blocks[1:]:
                block.value = 0.0
        closed, _ = surface(chain[2])
        for obj in chain:
            key_of(obj).key_blocks["jawOpen"].value = 1.0
        points, triangles = surface(head)
        tree = BVHTree.FromPolygons(points.tolist(), triangles.tolist(), all_triangles=True)
        for lod in chain[1:]:
            with self.subTest(open_jaw=lod.name):
                opened, _ = surface(lod)
                gaps = [cast(float, tree.find_nearest(p)[3]) for p in opened.tolist()]
                self.assertLessEqual(max(gaps), 0.002)
        opened, _ = surface(chain[2])
        self.assertGreater(float(np.linalg.norm(opened - closed, axis=1).max()), 0.005)  # the jaw opened

    def test_lod_copies_key_drivers(self) -> None:
        body = mesh_object("Tube", [(0.2, 0.0, 2.0, 33, True)])
        rig = armature("Rig", TWO_BONES)
        skin.bind(body, rig)
        _ = rbf.add_pose_driver(rig, body, "elbow", ["upper"], ELBOW_POSES)
        chain = export.make_lods(body, ratios=(1.0, 0.5))
        lod = chain[1]
        source_drivers = key_of(body).animation_data
        lod_drivers = key_of(lod).animation_data
        assert source_drivers is not None and lod_drivers is not None
        self.assertEqual(sorted(c.data_path for c in lod_drivers.drivers),
                         sorted(c.data_path for c in source_drivers.drivers if c.data_path.startswith("key_blocks[")))
        bone = pose_bones(rig)["upper"]
        bone.rotation_mode = 'QUATERNION'
        bone.rotation_quaternion = (math.cos(math.pi / 4), math.sin(math.pi / 4), 0.0, 0.0)  # 90 degrees about X
        self.assertAlmostEqual(shape_value(lod, "elbow_fix"), 1.0, delta=0.02)
        bone.rotation_quaternion = (1.0, 0.0, 0.0, 0.0)
        self.assertAlmostEqual(shape_value(lod, "elbow_fix"), 0.0, delta=0.02)

    def test_lod_keys_scale(self) -> None:
        """A dense head (about 490,000 triangles) with 52 keys: every level made in under a minute."""
        head = keyed_head(subdivisions=4)
        self.assertGreater(export.triangle_count(head.data), 300_000)  # pyright: ignore[reportArgumentType]
        start = time.perf_counter()
        chain = export.make_lods(head)
        elapsed = time.perf_counter() - start
        self.assertLess(elapsed, 60.0)
        for lod in chain[1:]:
            self.assertEqual(len(key_of(lod).key_blocks), 53, lod.name)

    def test_lod_shares_the_key_action(self) -> None:
        """Keyframed shapes (lip sync baked on the Key) play on every level too."""
        head = keyed_head(subdivisions=0)
        jaw = key_of(head).key_blocks["jawOpen"]
        for frame, value in ((1, 0.0), (10, 1.0)):
            jaw.value = value
            _ = jaw.keyframe_insert("value", frame=frame)
        chain = export.make_lods(head, ratios=(1.0, 0.5))
        animation = key_of(chain[1]).animation_data
        assert animation is not None
        self.assertEqual(animation.action, key_of(head).animation_data.action)  # pyright: ignore[reportOptionalMemberAccess]
        bpy.context.scene.frame_set(10)
        self.assertAlmostEqual(shape_value(chain[1], "jawOpen"), 1.0)
        bpy.context.scene.frame_set(1)
        self.assertAlmostEqual(shape_value(chain[1], "jawOpen"), 0.0)

    def test_lod_keeps_the_toon_look(self) -> None:
        """Each level shades as its source in the TOON view: it keeps the source's toon settings."""
        head = keyed_head(subdivisions=1)
        _ = toon.setup(head, base_color=(0.9, 0.3, 0.2, 1.0), ramp_tints=((1.0, 0.9, 0.9, 1.0), (0.7, 0.7, 1.0, 1.0)))
        chain = export.make_lods(head, ratios=(1.0, 0.5))
        lod = chain[1]
        self.assertEqual(toon.settings_of(lod), toon.settings_of(head))

        def mean_colour(obj: bpy.types.Object) -> npt.NDArray[np.float64]:
            px = snapshot.view_pixels([obj], "front", "TOON", size=64, light=(-1.0, 0.0, 0.0))[..., :3]
            covered = np.any(px != px[0, 0], axis=-1)
            return px[covered].astype(np.float64).mean(axis=0)

        np.testing.assert_allclose(mean_colour(lod), mean_colour(head), atol=12.0)
        # Undoing the level's toon look leaves its source's.
        toon.remove(lod)
        self.assertIsNone(toon.settings_of(lod))
        head_mesh = head.data
        assert isinstance(head_mesh, bpy.types.Mesh)
        material = head_mesh.materials[0]
        assert material is not None
        self.assertEqual(material.name, f"AgentToon_{head.name}")

    def test_without_shape_keys(self) -> None:
        head = keyed_head(subdivisions=0)
        chain = export.make_lods(head, ratios=(1.0, 0.5), shape_keys=False)
        lod_mesh = chain[1].data
        assert isinstance(lod_mesh, bpy.types.Mesh)
        self.assertIsNone(lod_mesh.shape_keys)
        with self.assertRaisesRegex(TypeError, "shape_keys"):
            _ = export.make_lods(head, ratios=(1.0, 0.5), shape_keys="yes")  # pyright: ignore[reportArgumentType]


def plates() -> bpy.types.Object:
    """Two closed "lips" 0.2 mm apart: a lower plate facing up and an upper one facing down, its
    key ``Open`` lifting the upper plate 1 cm."""
    gap = 0.0002
    points = [(0.0, 0.0, 0.0), (0.01, 0.0, 0.0), (0.01, 0.01, 0.0), (0.0, 0.01, 0.0),
              (0.0, 0.0, gap), (0.01, 0.0, gap), (0.01, 0.01, gap), (0.0, 0.01, gap)]
    mesh = bpy.data.meshes.new("Lips")
    mesh.from_pydata(points, [], [(0, 1, 2, 3), (7, 6, 5, 4)])
    obj = bpy.data.objects.new("Lips", mesh)
    bpy.context.scene.collection.objects.link(obj)
    _ = obj.shape_key_add(name="Basis", from_mix=False)
    opened = obj.shape_key_add(name="Open", from_mix=False)
    assert opened is not None
    moved = np.array(points)
    moved[4:, 2] += 0.01
    opened.data.foreach_set("co", moved.ravel())
    return obj


class SurfaceTest(unittest.TestCase):
    """How a level's vertices find the source surface whose movement they take."""

    @override
    def setUp(self) -> None:
        _ = bpy.ops.wm.read_factory_settings(use_empty=True)

    def test_weights_at_millimetre_scale(self) -> None:
        """A sub-millimetre triangle is not degenerate: its middle takes a third of each corner."""
        mesh = bpy.data.meshes.new("Tiny")
        mesh.from_pydata([(0.0, 0.0, 0.0), (0.0005, 0.0, 0.0), (0.0, 0.0005, 0.0)], [], [(0, 1, 2)])
        obj = bpy.data.objects.new("Tiny", mesh)
        bpy.context.scene.collection.objects.link(obj)
        _ = obj.shape_key_add(name="Basis", from_mix=False)
        surface = lod_module._Surface(mesh)  # pyright: ignore[reportPrivateUsage]
        corners, weights = surface.weights(np.array([[0.0005 / 3, 0.0005 / 3, 0.0]]))
        self.assertEqual(sorted(corners[0].tolist()), [0, 1, 2])
        np.testing.assert_allclose(weights[0], [1 / 3, 1 / 3, 1 / 3], atol=1e-6)

    def test_each_lip_keeps_its_own_side(self) -> None:
        """A vertex of the upper lip nearer the lower one still moves with the upper: the surface it
        takes must face its way."""
        lips = plates()
        mesh = lips.data
        assert isinstance(mesh, bpy.types.Mesh)
        surface = lod_module._Surface(mesh)  # pyright: ignore[reportPrivateUsage]
        point = np.array([[0.005, 0.005, 0.00008]])  # 0.08 mm above the lower plate, 0.12 below the upper
        corners, _ = surface.weights(point, np.array([[0.0, 0.0, -1.0]]))  # it faces down: the upper lip
        self.assertTrue(set(corners[0].tolist()) <= {4, 5, 6, 7}, corners)
        corners, _ = surface.weights(point, np.array([[0.0, 0.0, 1.0]]))
        self.assertTrue(set(corners[0].tolist()) <= {0, 1, 2, 3}, corners)


class ManifestMorphTest(unittest.TestCase):
    folder: Path

    @override
    def setUp(self) -> None:
        _ = bpy.ops.wm.read_factory_settings(use_empty=True)
        self.folder = Path(tempfile.mkdtemp(prefix="agent_lod_test_"))
        self.addCleanup(shutil.rmtree, self.folder, True)

    def test_manifest_morph_targets(self) -> None:
        head = keyed_head(subdivisions=0)
        names = [block.name for block in key_of(head).key_blocks[1:]]
        _ = export.make_lods(head, ratios=(1.0, 0.5, 0.25))
        for target in ("UE5", "UNITY", "GODOT"):
            with self.subTest(target=target):
                manifest = export.export_asset([head], target=target, out_dir=str(self.folder / target))
                self.assertEqual(len(manifest["lods"]), 3)
                for level in manifest["lods"]:
                    self.assertEqual(level["morph_targets"], names, level["level"])
                report = export.verify(manifest["manifest_path"])
                self.assertTrue(report["ok"], report["failed"])
                morph_checks = [c for c in report["checks"] if c["check"] == "morph targets"]
                self.assertEqual(len(morph_checks), 3)

    def test_toon_export_keeps_morph_targets(self) -> None:
        """The toon outline left out of the files does not cost the meshes their shape keys."""
        head = keyed_head(subdivisions=0)
        _ = agent.toon.setup(head, base_color=(0.85, 0.45, 0.35, 1.0))
        _ = export.make_lods(head, ratios=(1.0, 0.5))
        manifest = export.export_asset([head], target="UE5", out_dir=str(self.folder / "toon"))
        report = export.verify(manifest["manifest_path"])
        self.assertTrue(report["ok"], report["failed"])
        found = [c["found"] for c in report["checks"] if c["check"] == "morph targets"]
        self.assertEqual([len(names) for names in found], [52, 52])
        modifier = agent.toon.outline_modifier(head)
        assert modifier is not None
        self.assertTrue(modifier.show_viewport and modifier.show_render)  # put back

    def test_expected_mesh_is_what_the_file_holds(self) -> None:
        """A keyed mesh with a modifier the exporter applies is written as its keys' mix (its keys
        dropped): its size and place are expected as written."""
        head = keyed_head(subdivisions=0)  # every key at 1, as new keys start
        _ = head.modifiers.new("Nudge", 'DISPLACE')  # strength 1 along normals: applied by both exporters
        for target in ("UE5", "GODOT"):
            with self.subTest(target=target):
                manifest = export.export_asset([head], target=target, out_dir=str(self.folder / target), lods=False)
                failed = [c["check"] for c in export.verify(manifest["manifest_path"])["failed"]]
                self.assertEqual(failed, [])

    def test_verify_flags_a_level_without_the_keys(self) -> None:
        head = keyed_head(subdivisions=0)
        _ = export.make_lods(head, ratios=(1.0, 0.5), shape_keys=False)
        manifest = export.export_asset([head], target="UE5", out_dir=str(self.folder / "missing"))
        self.assertEqual(manifest["lods"][1]["morph_targets"], [])
        failed = [c for c in export.verify(manifest["manifest_path"])["failed"] if c["check"] == "morph targets"]
        self.assertEqual(len(failed), 1, failed)
        self.assertIn("MORPH_MISMATCH", failed[0]["message"])


class LodMinorsTest(unittest.TestCase):
    """Gap list 5's deferred minors in ``make_lods`` and the export checks (G28, Phase A)."""

    folder: Path

    @override
    def setUp(self) -> None:
        _ = bpy.ops.wm.read_factory_settings(use_empty=True)
        self.folder = Path(tempfile.mkdtemp(prefix="agent_lod_minor_"))
        self.addCleanup(shutil.rmtree, self.folder, True)

    def test_levels_keep_the_active_key(self) -> None:
        """A level shows the key its source shows (a middle one here: a new object's default is
        the first), not the last one it was given."""
        head = keyed_head(subdivisions=0)
        head.active_shape_key_index = 20
        head.show_only_shape_key = True
        chain = export.make_lods(head, ratios=(1.0, 0.5))
        self.assertEqual(chain[1].active_shape_key_index, 20)

    def test_failed_rerun_keeps_the_old_levels(self) -> None:
        """make_lods run again keeps the levels it made before until the new ones are made."""
        head = keyed_head(subdivisions=0)
        first = export.make_lods(head, ratios=(1.0, 0.5))
        name = first[1].name
        record = lod_module.lod_record(first[1])
        assert record is not None
        before = sorted(bpy.data.objects.keys())
        for broken in ("_Surface", "_lost_attributes"):
            with self.subTest(broken=broken), mock.patch.object(lod_module, broken, side_effect=RuntimeError(broken)), \
                    self.assertRaises(RuntimeError):
                _ = export.make_lods(head, ratios=(1.0, 0.25))
            self.assertEqual(sorted(bpy.data.objects.keys()), before)
            kept = lod_module.lod_record(bpy.data.objects[name])
            assert kept is not None
            self.assertEqual(kept["triangles"], record["triangles"])
        again = export.make_lods(head, ratios=(1.0, 0.25))
        self.assertEqual([lod.name for lod in again[1:]], [name])
        self.assertEqual(sorted(bpy.data.objects.keys()), before)

    def test_lost_attributes_see_a_changed_type(self) -> None:
        source, reduced = bpy.data.meshes.new("source"), bpy.data.meshes.new("reduced")
        _ = source.attributes.new("mask", 'FLOAT', 'POINT')
        _ = reduced.attributes.new("mask", 'INT', 'FACE')
        self.assertEqual(lod_module._lost_attributes(source, reduced), ["mask"])  # pyright: ignore[reportPrivateUsage] (the comparison under test)

    def test_absolute_keys_and_a_moved_basis(self) -> None:
        """Absolute keys stay absolute, and a level is made from the basis key, not from stored
        positions that differ from it."""
        head = keyed_head(subdivisions=0)
        key_of(head).use_relative = False
        mesh = cast(bpy.types.Mesh, head.data)
        co = np.empty(len(mesh.vertices) * 3, dtype=np.float64)
        mesh.vertices.foreach_get("co", co)
        basis_centre = co.reshape(-1, 3).mean(axis=0)
        mesh.vertices.foreach_set("co", co + 0.05)
        chain = export.make_lods(head, ratios=(1.0, 0.5))
        self.assertFalse(key_of(chain[1]).use_relative)
        level = cast(bpy.types.Mesh, chain[1].data)
        moved = np.empty(len(level.vertices) * 3, dtype=np.float64)
        level.vertices.foreach_get("co", moved)
        self.assertLess(float(np.abs(moved.reshape(-1, 3).mean(axis=0) - basis_centre).max()), 0.02)

    def test_gltf_check_warns_of_dropped_deformation(self) -> None:
        """glTF writes a keyed mesh's basis with its keys and leaves a deforming modifier's movement
        out: check says so for GODOT, and the manifest's issues carry it."""
        head = keyed_head(subdivisions=0)
        _ = head.modifiers.new("Wobble", 'DISPLACE')
        found = [issue for issue in export.check([head], target="GODOT") if issue.code == "KEYED_DEFORM_DROPPED"]
        self.assertEqual(len(found), 1)
        self.assertIn("Wobble", found[0].message)
        self.assertNotIn("KEYED_DEFORM_DROPPED", {issue.code for issue in export.check([head], target="UE5")})
        _ = head.modifiers.new("Smooth", 'SUBSURF')  # generates: the keys are dropped instead
        self.assertNotIn("KEYED_DEFORM_DROPPED", {issue.code for issue in export.check([head], target="GODOT")})

    def test_gltf_check_sees_past_the_toon_outline(self) -> None:
        """The toon outline, which the export leaves out of its files, does not hide a deforming
        modifier's lost movement from the glTF check, and is left as it was."""
        head = keyed_head(subdivisions=0)
        _ = toon.setup(head)
        _ = head.modifiers.new("Wobble", 'DISPLACE')
        found = [issue for issue in export.check([head], target="GODOT") if issue.code == "KEYED_DEFORM_DROPPED"]
        self.assertEqual(len(found), 1)
        self.assertIn("Wobble", found[0].message)
        outline = toon.outline_modifier(head)
        assert outline is not None
        self.assertNotIn(outline.name, found[0].message)
        self.assertTrue(outline.show_viewport)

    def test_gltf_check_sees_past_the_eyes_gaze(self) -> None:
        """The eyes' gaze, which the export leaves out of its files (``engines._pause_gaze``) and
        whose geometry nodes drop the keys, neither hides a deforming modifier's lost movement on a
        keyed eye nor is named itself, and is left as it was."""
        eye = eyes.build(anime_head(subdivisions=1), depth=0.004)[0]
        gaze = [m for m in eye.modifiers
                if m.type == 'NODES' and str(getattr(getattr(m, "node_group", None), "name", "")) == "AgentGaze"]
        self.assertEqual(len(gaze), 1)
        _ = eye.shape_key_add(name="Basis")
        _ = eye.shape_key_add(name="Wide")
        _ = eye.modifiers.new("Wobble", 'DISPLACE')
        found = [issue for issue in export.check([eye], target="GODOT") if issue.code == "KEYED_DEFORM_DROPPED"]
        self.assertEqual(len(found), 1)
        self.assertIn("Wobble", found[0].message)
        self.assertNotIn(gaze[0].name, found[0].message)
        self.assertTrue(gaze[0].show_viewport)

    def test_to_engine_names_the_target(self) -> None:
        with self.assertRaisesRegex(ValueError, "target.*UE4"):
            _ = export.to_engine("UE4")
        with self.assertRaisesRegex(TypeError, "target"):
            _ = export.to_engine(cast(str, cast(object, 5)))

    def test_verify_names_a_malformed_lod_list(self) -> None:
        head = keyed_head(subdivisions=0)
        _ = export.make_lods(head, ratios=(1.0, 0.5))
        manifest = export.export_asset([head], target="UE5", out_dir=str(self.folder))
        path = Path(manifest["manifest_path"])
        written = json.loads(path.read_text())
        written["lods"][1]["level"] = "one"
        _ = path.write_text(json.dumps(written))
        with self.assertRaisesRegex(ValueError, "malformed"):
            _ = export.verify(str(path))


class LodToonRecordsTest(unittest.TestCase):
    """Gap list 5's deferred minor for LOD levels' toon records (G30)."""

    @override
    def setUp(self) -> None:
        _ = bpy.ops.wm.read_factory_settings(use_empty=True)

    def test_levels_keep_view_correctives_and_expressions(self) -> None:
        """A level's toon contract names the view correctives and expression atlas its source's
        does: the levels keep those records."""
        head = keyed_head(subdivisions=1)  # the view correctives need the template's painted groups
        _ = agent.rig.add_view_correctives(head)
        atlas = bpy.data.images.new("Atlas", 8, 4)
        _ = toon.setup(head, base_color=atlas.name)
        agent.expressions.texture_swap(head, {"A": (0, 0), "B": (1, 0)}, columns=2, rows=1)
        chain = export.make_lods(head, ratios=(1.0, 0.5))
        source, level = toon.contract(chain[0]), toon.contract(chain[1])
        for key in ("view_correctives", "expressions"):
            self.assertEqual(level.get(key), source[key], key)


if __name__ == "__main__":
    _ = unittest.main()
