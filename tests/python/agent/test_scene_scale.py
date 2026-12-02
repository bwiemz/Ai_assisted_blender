# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# pyright: reportUninitializedInstanceVariable=false, reportMissingImports=false, reportAny=false
# pyright: reportUnknownParameterType=false

"""Massive-scene tools: ``agent.scene_scale``."""

import shutil
import statistics
import tempfile
import time
import unittest
from collections.abc import Iterable
from pathlib import Path
from typing import cast, override

import bmesh
import bpy
import numpy as np
from agent import scene_scale
from mathutils import Matrix


def link(obj: bpy.types.Object) -> bpy.types.Object:
    bpy.context.scene.collection.objects.link(obj)
    return obj


def sphere_mesh(name: str, segments: int = 16) -> bpy.types.Mesh:
    mesh = bpy.data.meshes.new(name)
    bm = bmesh.new()
    _ = bm.loops.layers.uv.new("UVMap")
    _ = bmesh.ops.create_uvsphere(bm, u_segments=segments, v_segments=segments // 2, radius=0.5,
                                  calc_uvs=True)
    bm.to_mesh(mesh)
    bm.free()
    return mesh


def triangles(mesh: bpy.types.Mesh) -> int:
    return len(mesh.loops) - 2 * len(mesh.polygons)


def mesh_of(obj: bpy.types.Object) -> bpy.types.Mesh:
    assert isinstance(obj.data, bpy.types.Mesh), obj.name
    return obj.data


def copy_of(mesh: bpy.types.Mesh) -> bpy.types.Mesh:
    copy = mesh.copy()
    assert copy is not None
    return copy


def positions(mesh: bpy.types.Mesh) -> np.ndarray:
    out = np.empty(len(mesh.vertices) * 3, dtype=np.float32)
    mesh.vertices.foreach_get("co", out)
    return out.reshape(-1, 3)


def make_rig(index: int, segments: int = 32, bones: int = 12) -> tuple[bpy.types.Object, bpy.types.Object]:
    """An animated bone chain deforming a tall sphere."""
    data = bpy.data.armatures.new(f"Rig{index}")
    rig = link(bpy.data.objects.new(f"Rig{index}", data))
    rig.location = (index % 10 * 2.0, index // 10 * 2.0, 0.0)
    bpy.context.view_layer.objects.active = rig
    _ = bpy.ops.object.mode_set(mode='EDIT')
    parent = None
    for b in range(bones):
        bone = data.edit_bones.new(f"b{b}")
        bone.head, bone.tail = (0.0, 0.0, b * 0.2), (0.0, 0.0, (b + 1) * 0.2)
        bone.parent = parent
        bone.use_connect = parent is not None
        parent = bone
    _ = bpy.ops.object.mode_set(mode='OBJECT')
    mesh = sphere_mesh(f"Body{index}", segments)
    mesh.transform(Matrix.Translation((0.0, 0.0, bones * 0.1)) @ Matrix.Diagonal((0.4, 0.4, bones * 0.2, 1.0)))
    body = link(bpy.data.objects.new(f"Body{index}", mesh))
    body.parent = rig
    groups = [body.vertex_groups.new(name=f"b{b}") for b in range(bones)]
    for vertex in mesh.vertices:
        groups[min(bones - 1, max(0, int(vertex.co.z / 0.2)))].add([vertex.index], 1.0, 'REPLACE')
    modifier = body.modifiers.new("Armature", 'ARMATURE')
    assert isinstance(modifier, bpy.types.ArmatureModifier)
    modifier.object = rig
    animation = rig.animation_data_create()
    assert animation is not None and rig.pose is not None
    animation.action = bpy.data.actions.new(f"Sway{index}")
    for pose in rig.pose.bones:
        pose.rotation_mode = 'XYZ'
        for frame, angle in ((1, 0.0), (12, 0.2), (24, 0.0)):
            pose.rotation_euler = (angle, 0.0, 0.0)
            _ = pose.keyframe_insert("rotation_euler", frame=frame)
    return rig, body


class SceneScaleTest(unittest.TestCase):
    folder: Path

    @override
    def setUp(self) -> None:
        _ = bpy.ops.wm.read_homefile(use_empty=True)
        self.folder = Path(tempfile.mkdtemp(prefix="agent_scene_scale_"))

    @override
    def tearDown(self) -> None:
        shutil.rmtree(self.folder, ignore_errors=True)

    def test_audit_counts(self) -> None:
        scene = bpy.context.scene
        shared = sphere_mesh("Shared", 16)
        for i in range(5):
            link(bpy.data.objects.new(f"Copy{i}", shared)).location = (i * 2.0, 0.0, 0.0)
        big = link(bpy.data.objects.new("Big", sphere_mesh("BigMesh", 64)))
        # A collection instanced twice.
        group = bpy.data.collections.new("Props")
        group.objects.link(bpy.data.objects.new("PropA", sphere_mesh("PropMesh", 8)))
        group.objects.link(bpy.data.objects.new("PropB", sphere_mesh("PropMesh2", 8)))
        for i in range(2):
            empty = link(bpy.data.objects.new(f"Props{i}", None))
            empty.instance_type = 'COLLECTION'
            empty.instance_collection = group
        _rig, body = make_rig(0, segments=16)
        # A linked mesh from another file.
        library_file = self.folder / "lib.blend"
        bpy.data.libraries.write(str(library_file), {sphere_mesh("LibMesh", 8)})
        bpy.data.meshes.remove(bpy.data.meshes["LibMesh"])
        _ = bpy.ops.wm.link(directory=f"{library_file}/Mesh/", filename="LibMesh", instance_object_data=False)
        linked_mesh = next(mesh for mesh in bpy.data.meshes if mesh.library is not None)
        link(bpy.data.objects.new("Linked", linked_mesh))
        scene.frame_start, scene.frame_end = 1, 24

        report = scene_scale.audit(scene, top=3)
        self.assertEqual(report["objects"]["MESH"], 8)  # 5 copies, Big, body, Linked
        self.assertEqual(report["objects"]["EMPTY"], 2)
        self.assertEqual(report["objects"]["ARMATURE"], 1)
        self.assertEqual(report["objects"]["total"], 11)
        self.assertEqual(report["meshes"], {"unique": 4, "shared": 1, "max_users": 5})
        self.assertEqual(report["instances"], 4)  # two props in each of two instancers
        expected = (5 * triangles(shared) + triangles(mesh_of(big)) + triangles(mesh_of(body)) + triangles(linked_mesh)
                    + 2 * (triangles(bpy.data.meshes["PropMesh"]) + triangles(bpy.data.meshes["PropMesh2"])))
        self.assertEqual(report["triangles"], expected)
        self.assertEqual(report["heaviest"][0], {"name": "Big", "triangles": triangles(mesh_of(big)), "instances": 0})
        self.assertEqual(len(report["heaviest"]), 3)
        self.assertEqual([lib["ids"] for lib in report["linked_libraries"]], [1])
        self.assertEqual(report["rigs"], {"armatures": 1, "deformed_objects": 1, "live_deformers": 1, "animated": 1})
        evaluation = report["evaluation"]
        self.assertGreater(evaluation["full_ms"], 0.0)
        self.assertGreater(evaluation["frame_ms"], 0.0)
        self.assertEqual(scene.frame_current, 1)
        self.assertIsNone(scene_scale.audit(scene, measure=False)["evaluation"])

    def test_dedupe_shares_data(self) -> None:
        base = sphere_mesh("Base")
        material = bpy.data.materials.new("Paint")
        base.materials.append(material)
        objects = []
        for i in range(4):
            objects.append(link(bpy.data.objects.new(f"Same{i}", copy_of(base))))
        uv = copy_of(base)
        uv_layer = uv.uv_layers.active
        assert uv_layer is not None
        uv_layer.data[0].uv = (0.9, 0.9)
        objects.append(link(bpy.data.objects.new("OtherUV", uv)))
        noisy = copy_of(base)
        noisy.vertices[3].co.x += 1e-5
        objects.append(link(bpy.data.objects.new("Noisy", noisy)))
        painted = copy_of(base)
        painted.materials[0] = bpy.data.materials.new("Other")
        objects.append(link(bpy.data.objects.new("Painted", painted)))
        weighted = copy_of(base)
        weighted_obj = link(bpy.data.objects.new("Weighted", weighted))
        weighted_obj.vertex_groups.new(name="g").add([0], 0.5, 'REPLACE')
        objects.append(weighted_obj)
        keyed = copy_of(base)
        keyed_obj = link(bpy.data.objects.new("Keyed", keyed))
        _ = keyed_obj.shape_key_add(name="Basis")
        objects.append(keyed_obj)
        meshes_before = len(bpy.data.meshes)

        self.assertEqual(scene_scale.dedupe_meshes(objects), 3)
        same = {obj.data for obj in objects[:4]}
        self.assertEqual(len(same), 1)
        for name in ("OtherUV", "Noisy", "Painted", "Weighted", "Keyed"):
            self.assertNotIn(bpy.data.objects[name].data, same, name)
        self.assertEqual(len(bpy.data.meshes), meshes_before - 3)  # orphans removed
        # Within tolerance the noisy copy joins too.
        self.assertEqual(scene_scale.dedupe_meshes(objects, tolerance=1e-3), 1)
        self.assertEqual(bpy.data.objects["Noisy"].data, objects[0].data)
        self.assertEqual(scene_scale.dedupe_meshes(objects), 0)  # idempotent
        with self.assertRaisesRegex(ValueError, "tolerance"):
            _ = scene_scale.dedupe_meshes(objects, tolerance=-1.0)

    def test_collection_instances_keep_the_picture(self) -> None:
        scene = bpy.context.scene
        shared = sphere_mesh("Rock", 12)
        holder = link(bpy.data.objects.new("Holder", None))
        holder.location = (0.0, 10.0, 0.0)
        rocks = []
        for i in range(6):
            rock = link(bpy.data.objects.new(f"Rock{i}", shared))
            rock.location = (i * 1.5, 0.0, 0.0)
            rock.rotation_euler = (0.0, 0.0, i * 0.3)
            rock.scale = (1.0 + 0.1 * i,) * 3
            rocks.append(rock)
        rocks[5].parent = holder
        odd = link(bpy.data.objects.new("Odd", shared))  # different modifiers: its own group of one
        _ = odd.modifiers.new("Bevel", 'BEVEL')
        bpy.context.view_layer.update()
        worlds = {rock.name: rock.matrix_world.copy() for rock in rocks}
        before = scene_scale.audit(scene, measure=False)["triangles"]

        self.assertEqual(scene_scale.to_collection_instances([*rocks, odd, holder]), 6)
        bpy.context.view_layer.update()
        for name, world in worlds.items():
            empty = bpy.data.objects[name]
            self.assertEqual(empty.instance_type, 'COLLECTION')
            self.assertEqual(empty.instance_collection, bpy.data.collections["Rock0_instance"])
            self.assertTrue(np.allclose(np.array(empty.matrix_world), np.array(world), atol=1e-5), name)
        self.assertEqual(bpy.data.objects["Rock5"].parent, holder)
        self.assertEqual(bpy.data.objects["Odd"].type, 'MESH')
        prototype = bpy.data.objects["Rock0_prototype"]
        self.assertEqual(prototype.matrix_world, Matrix.Identity(4))
        self.assertNotIn(prototype.name, scene.objects)
        self.assertEqual(scene_scale.audit(scene, measure=False)["triangles"], before)
        with self.assertRaisesRegex(ValueError, "by must"):
            _ = scene_scale.to_collection_instances(rocks, by="NAME")

    def test_collection_instances_leave_used_and_hidden_objects(self) -> None:
        shared, other = sphere_mesh("Stone", 8), sphere_mesh("Pebble", 8)
        stones = [link(bpy.data.objects.new(f"Stone{i}", shared)) for i in range(4)]
        for i, stone in enumerate(stones):
            stone.location = (i * 2.0, 0.0, 0.0)
        wall = link(bpy.data.objects.new("Wall", sphere_mesh("WallMesh", 8)))
        cut = wall.modifiers.new("Boolean", 'BOOLEAN')
        assert isinstance(cut, bpy.types.BooleanModifier)
        cut.object = stones[1]  # a cutter: replacing it would leave the wall without one
        pebbles = [link(bpy.data.objects.new(f"Pebble{i}", other)) for i in range(2)]
        pebbles[0].hide_viewport = True  # as a prototype it would hide every instance
        bpy.context.view_layer.update()

        self.assertEqual(scene_scale.to_collection_instances([*stones, *pebbles]), 3)
        self.assertEqual(bpy.data.objects["Stone1"].type, 'MESH')
        self.assertEqual(cut.object, bpy.data.objects["Stone1"])
        self.assertEqual(bpy.data.objects["Stone2"].instance_type, 'COLLECTION')
        self.assertEqual([bpy.data.objects[f"Pebble{i}"].type for i in range(2)], ['MESH', 'MESH'])

    def test_collection_instances_keep_vertex_parents(self) -> None:
        anchor = link(bpy.data.objects.new("Anchor", sphere_mesh("AnchorMesh", 8)))
        anchor.location = (0.0, 0.0, 3.0)
        shared = sphere_mesh("Bead", 8)
        beads = [link(bpy.data.objects.new(f"Bead{i}", shared)) for i in range(2)]
        for i, bead in enumerate(beads):
            bead.parent = anchor
            bead.parent_type = 'VERTEX'
            bead.parent_vertices = (5, 0, 0)  # pyright: ignore[reportAttributeAccessIssue]  # the stub wants its array class
            bead.location = (float(i), 0.0, 0.0)
        bpy.context.view_layer.update()
        where = [bead.matrix_world.translation.copy() for bead in beads]

        self.assertEqual(scene_scale.to_collection_instances(beads), 2)
        bpy.context.view_layer.update()
        for i, place in enumerate(where):
            empty = bpy.data.objects[f"Bead{i}"]
            self.assertEqual(empty.instance_type, 'COLLECTION')
            self.assertEqual(tuple(cast(Iterable[int], cast(object, empty.parent_vertices))), (5, 0, 0))
            self.assertLess((empty.matrix_world.translation - place).length, 1e-5)

    def test_display_budget_reversible(self) -> None:
        scene = bpy.context.scene
        camera = link(bpy.data.objects.new("Camera", bpy.data.cameras.new("Camera")))
        scene.camera = camera
        near = link(bpy.data.objects.new("Near", sphere_mesh("NearMesh", 64)))
        near.location = (0.0, 5.0, 0.0)
        middle = link(bpy.data.objects.new("Middle", sphere_mesh("MiddleMesh", 64)))
        middle.location = (0.0, 50.0, 0.0)
        far_one = link(bpy.data.objects.new("Far", sphere_mesh("FarMesh", 16)))
        far_one.location = (0.0, 500.0, 0.0)
        tiny = link(bpy.data.objects.new("Tiny", sphere_mesh("TinyMesh", 8)))
        tiny.location = (0.0, 60.0, 0.0)
        tiny.scale = (0.01, 0.01, 0.01)
        rig, body = make_rig(0, segments=16)
        rig.location = (0.0, 300.0, 0.0)
        rig_b, bounded = make_rig(1, segments=8)  # far, and drawn as bounds already: its rig still stops
        rig_b.location = (0.0, 400.0, 0.0)
        bounded.display_type = 'BOUNDS'
        subsurf = near.modifiers.new("Subdivision", 'SUBSURF')
        assert isinstance(subsurf, bpy.types.SubsurfModifier)
        subsurf.levels = 1
        bpy.context.view_layer.update()
        near_simplified = triangles(mesh_of(near.evaluated_get(bpy.context.evaluated_depsgraph_get())))
        subsurf.levels = 3
        bpy.context.view_layer.update()
        budget = near_simplified + triangles(mesh_of(middle)) - 1  # still over once simplified

        result = scene_scale.display_budget(scene, max_triangles=budget, far=100.0)
        self.assertEqual((result["far"], result["small"], result["armatures_off"]), (2, 1, 2))
        self.assertTrue(result["simplify"])
        self.assertEqual(result["budget"], 1)  # Middle had to go to bounds as well
        self.assertLessEqual(result["triangles_after"], budget)
        self.assertGreater(result["triangles_before"], result["triangles_after"])
        self.assertEqual([o.display_type for o in (near, middle, far_one, tiny, body)],
                         ['TEXTURED', 'BOUNDS', 'BOUNDS', 'BOUNDS', 'BOUNDS'])
        self.assertFalse(body.modifiers["Armature"].show_viewport)
        self.assertFalse(bounded.modifiers["Armature"].show_viewport)
        self.assertTrue(scene.render.use_simplify)
        self.assertEqual(scene.render.simplify_subdivision, 1)
        with self.assertRaisesRegex(ValueError, "active"):
            _ = scene_scale.display_budget(scene)

        self.assertEqual(scene_scale.restore(result["token"]), {"objects": 5, "modifiers": 2})
        self.assertEqual({o.display_type for o in (near, middle, far_one, tiny, body)}, {'TEXTURED'})
        self.assertEqual(bounded.display_type, 'BOUNDS')
        self.assertTrue(body.modifiers["Armature"].show_viewport)
        self.assertTrue(bounded.modifiers["Armature"].show_viewport)
        self.assertFalse(scene.render.use_simplify)
        self.assertEqual(scene.render.simplify_subdivision, 6)
        self.assertFalse(any("agent_display_budget" in o for o in bpy.data.objects))
        with self.assertRaisesRegex(ValueError, "no display budget"):
            _ = scene_scale.restore(result["token"])
        with self.assertRaisesRegex(ValueError, "not a display_budget token"):
            _ = scene_scale.restore("rigs:abc")
        scene.camera = None
        with self.assertRaisesRegex(ValueError, "camera"):
            _ = scene_scale.display_budget(scene)

    def test_freeze_rigs_speeds_eval(self) -> None:
        scene = bpy.context.scene
        scene.frame_start, scene.frame_end = 1, 24
        pairs = [make_rig(i, segments=96) for i in range(50)]
        rigs = [rig for rig, _ in pairs]
        bodies = [body for _, body in pairs]
        originals = [mesh_of(body) for body in bodies]

        def frame_time() -> float:
            scene.frame_set(1)
            start = time.perf_counter()
            for frame in range(2, 12):
                scene.frame_set(frame)
            return (time.perf_counter() - start) / 10

        live = statistics.median(frame_time() for _ in range(3))
        scene.frame_set(7)
        depsgraph = bpy.context.evaluated_depsgraph_get()
        posed = positions(mesh_of(bodies[3].evaluated_get(depsgraph)))
        self.assertGreater(float(np.abs(posed - positions(originals[3])).max()), 0.05)  # really bent

        token = scene_scale.freeze_rigs(rigs)
        self.assertTrue(all(rig.hide_viewport for rig in rigs))
        self.assertTrue(all(not body.modifiers["Armature"].show_viewport for body in bodies))
        # Renders see the frozen pose, not the baked shape deformed again.
        self.assertTrue(all(not body.modifiers["Armature"].show_render for body in bodies))
        np.testing.assert_allclose(positions(mesh_of(bodies[3])), posed, atol=1e-6)  # the pose stays
        frozen = statistics.median(frame_time() for _ in range(3))
        print(f"freeze_rigs: 50 rigs, frame {live * 1000:.2f} ms live, {frozen * 1000:.2f} ms frozen")
        self.assertLess(frozen, live)
        with self.assertRaisesRegex(ValueError, "frozen already"):
            _ = scene_scale.freeze_rigs(rigs)

        self.assertEqual(scene_scale.thaw_rigs(token), 100)
        self.assertEqual([body.data for body in bodies], originals)
        self.assertTrue(all(body.modifiers["Armature"].show_viewport for body in bodies))
        self.assertTrue(all(body.modifiers["Armature"].show_render for body in bodies))
        self.assertFalse(any(rig.hide_viewport for rig in rigs))
        self.assertFalse(any(m.name.endswith("_frozen") for m in bpy.data.meshes))
        with self.assertRaisesRegex(ValueError, "no frozen rigs"):
            _ = scene_scale.thaw_rigs(token)
        # Freezing a single body freezes it and its rig only.
        token = scene_scale.freeze_rigs([bodies[0]], hide_armatures=False)
        self.assertFalse(rigs[0].hide_viewport)
        self.assertEqual(scene_scale.thaw_rigs(token), 2)


if __name__ == "__main__":
    unittest.main()
