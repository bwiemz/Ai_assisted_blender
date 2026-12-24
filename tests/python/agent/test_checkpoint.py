# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""In-memory checkpoints: restore, transactions, limits, references, edit mode."""

import unittest
from typing import Any, cast, override
from unittest import mock

import agent
import bmesh
import bpy
from agent import _file_summary


def add_cube() -> bpy.types.Object:
    bpy.ops.mesh.primitive_cube_add()
    obj = bpy.context.active_object
    assert obj is not None and isinstance(obj.data, bpy.types.Mesh)
    return obj


def add_object(name: str) -> None:
    mesh = bpy.data.meshes.new(name)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)


class CheckpointTest(unittest.TestCase):
    @override
    def setUp(self) -> None:
        agent.checkpoint.clear()
        for name in ("A", "B", "C"):
            if name in bpy.data.objects:
                bpy.data.objects.remove(bpy.data.objects[name])

    def test_restore(self) -> None:
        add_object("A")
        agent.checkpoint.push("c1")
        bpy.data.objects.remove(bpy.data.objects["A"])
        add_object("B")
        agent.checkpoint.restore("c1")
        self.assertIn("A", bpy.data.objects)
        self.assertNotIn("B", bpy.data.objects)
        # Restoring keeps the checkpoint: restore twice.
        add_object("C")
        agent.checkpoint.restore("c1")
        self.assertNotIn("C", bpy.data.objects)

    def test_restore_runs_undo_handlers(self) -> None:
        events: list[str] = []

        def pre(_scene: bpy.types.Scene) -> None:
            events.append("pre")

        def post(_scene: bpy.types.Scene) -> None:
            events.append("post")

        _ = agent.checkpoint.push("handlers")
        bpy.app.handlers.undo_pre.append(pre)
        bpy.app.handlers.undo_post.append(post)
        try:
            agent.checkpoint.restore("handlers")
        finally:
            bpy.app.handlers.undo_pre.remove(pre)
            bpy.app.handlers.undo_post.remove(post)
        self.assertEqual(events, ["pre", "post"])

    def test_transaction_rolls_back(self) -> None:
        add_object("A")
        before = sorted(o.name for o in bpy.data.objects)
        with self.assertRaises(agent.checkpoint.RolledBack) as ctx, agent.checkpoint.transaction():
            bpy.data.objects.remove(bpy.data.objects["A"])
            add_object("B")
            raise ValueError("boom")
        self.assertIsInstance(ctx.exception.original, ValueError)
        self.assertEqual(sorted(o.name for o in bpy.data.objects), before)
        self.assertEqual(agent.checkpoint.list(), [])

    def test_transaction_success_keeps_changes(self) -> None:
        with agent.checkpoint.transaction():
            add_object("B")
        self.assertIn("B", bpy.data.objects)
        self.assertEqual(agent.checkpoint.list(), [])

    def test_unknown_name(self) -> None:
        with self.assertRaises(KeyError):
            agent.checkpoint.restore("nope")
        with self.assertRaises(KeyError):
            agent.checkpoint.drop("nope")

    def test_limit(self) -> None:
        for i in range(20):
            agent.checkpoint.push(f"n{i}")
        names = [name for name, _size in agent.checkpoint.list()]
        self.assertLessEqual(len(names), 16)
        self.assertEqual(names[-1], "n19")
        self.assertNotIn("n0", names)

    def test_internal_checkpoints_are_not_evicted(self) -> None:
        agent.checkpoint.push("__internal")
        for i in range(20):
            agent.checkpoint.push(f"n{i}")
        names = [name for name, _size in agent.checkpoint.list()]
        self.assertIn("__internal", names)
        self.assertEqual(len([n for n in names if not n.startswith("__")]), 16)

    def test_checkpoints_share_what_did_not_change(self) -> None:
        """Each one stores only what changed since the one before it, and survives the others going."""
        import _agent

        for name in ("Big", "Small"):
            mesh = bpy.data.meshes.new(name)
            _ = _agent.make_dense(mesh, 60_000 if name == "Big" else 6)
            bpy.context.scene.collection.objects.link(bpy.data.objects.new(name, mesh))
        big, small = bpy.data.objects["Big"], bpy.data.objects["Small"]
        self.addCleanup(lambda: [bpy.data.objects.remove(bpy.data.objects[name]) for name in ("Big", "Small")])
        for k in range(6):
            small.location.x = float(k)
            if k == 3:
                big.location.y = 7.0
            _ = agent.checkpoint.push(f"step{k}", summary=False)
        sizes = dict(agent.checkpoint.list())
        for k in range(1, 6):
            self.assertLess(sizes[f"step{k}"], 0.5 * sizes["step0"], f"step{k} stores the scene again")
        # The oldest, one in the middle and a replaced one go; what the rest shared with them stays.
        agent.checkpoint.drop("step0")
        agent.checkpoint.drop("step3")
        small.location.x = 40.0
        _ = agent.checkpoint.push("step1", summary=False)
        agent.checkpoint.drop("step2")
        for name, x, y in (("step5", 5.0, 7.0), ("step4", 4.0, 7.0), ("step1", 40.0, 7.0), ("step5", 5.0, 7.0)):
            agent.checkpoint.restore(name)
            self.assertEqual((bpy.data.objects["Small"].location.x, bpy.data.objects["Big"].location.y), (x, y))
            mesh = bpy.data.objects["Big"].data
            assert isinstance(mesh, bpy.types.Mesh)
            self.assertGreaterEqual(len(mesh.polygons), 60_000)
            self.assertFalse(mesh.validate())

    def test_references_after_restore(self) -> None:
        add_object("A")
        add_object("B")
        unchanged = bpy.data.objects["A"]
        changed = bpy.data.objects["B"]
        agent.checkpoint.push("c1")
        changed.location.x = 5.0
        add_object("C")
        created = bpy.data.objects["C"]
        agent.checkpoint.restore("c1")
        # Unchanged since the checkpoint: kept as it is, so the reference stays valid.
        self.assertEqual(unchanged.name, "A")
        # Changed or created afterwards: stale, and the reference raises instead of crashing.
        for stale in (changed, created):
            with self.assertRaises(ReferenceError):
                _ = stale.name
        self.assertEqual(bpy.data.objects["B"].location.x, 0.0)
        self.assertNotIn("C", bpy.data.objects)

    def test_unchanged_image_keeps_unsaved_pixels(self) -> None:
        image = bpy.data.images.new("Painted", 4, 4)
        image.pixels.foreach_set([0.25] * 64)
        agent.checkpoint.push("c1")
        add_object("B")
        agent.checkpoint.restore("c1")
        values = [0.0] * 64
        bpy.data.images["Painted"].pixels.foreach_get(values)
        self.assertAlmostEqual(values[0], 0.25, places=2)  # 8-bit image
        bpy.data.images.remove(bpy.data.images["Painted"])

    def test_push_in_edit_mode_includes_the_edits(self) -> None:
        cube = add_cube()
        name = cube.name
        bpy.ops.object.mode_set(mode='EDIT')
        mesh = cube.data
        assert isinstance(mesh, bpy.types.Mesh)
        bm = bmesh.from_edit_mesh(mesh)
        for vert in bm.verts:
            vert.co.z += 1.0
        bmesh.update_edit_mesh(mesh)
        agent.checkpoint.push("edit")
        bpy.ops.object.mode_set(mode='OBJECT')
        mesh.vertices[0].co.z = 100.0
        agent.checkpoint.restore("edit")
        cube = bpy.data.objects[name]
        mesh = cube.data
        assert isinstance(mesh, bpy.types.Mesh)
        self.assertEqual(cube.mode, 'OBJECT')
        self.assertAlmostEqual(min(v.co.z for v in mesh.vertices), 0.0, places=5)
        self.assertAlmostEqual(max(v.co.z for v in mesh.vertices), 2.0, places=5)
        bpy.data.objects.remove(cube)

    def test_restore_while_in_edit_mode(self) -> None:
        cube = add_cube()
        name = cube.name
        agent.checkpoint.push("before")
        bpy.ops.object.mode_set(mode='EDIT')
        bpy.ops.mesh.select_all(action='SELECT')
        bpy.ops.mesh.delete(type='VERT')
        agent.checkpoint.restore("before")
        cube = bpy.data.objects[name]
        mesh = cube.data
        assert isinstance(mesh, bpy.types.Mesh)
        self.assertEqual(cube.mode, 'OBJECT')
        self.assertEqual(len(mesh.vertices), 8)
        # Modes still switch normally afterwards.
        bpy.context.view_layer.objects.active = cube
        bpy.ops.object.mode_set(mode='EDIT')
        bpy.ops.object.mode_set(mode='OBJECT')
        bpy.data.objects.remove(cube)

    def test_transaction_survives_clear_inside_the_block(self) -> None:
        with agent.checkpoint.transaction():
            agent.checkpoint.clear()
            add_object("B")
        self.assertIn("B", bpy.data.objects)

    def test_file_load_drops_checkpoints(self) -> None:
        agent.checkpoint.push("c1")
        bpy.ops.wm.read_factory_settings(use_empty=True)
        self.assertEqual(agent.checkpoint.list(), [])


class CheckpointDiffTest(unittest.TestCase):
    """``agent.checkpoint.diff``: what changed since a checkpoint, by data-block and aspect."""

    @override
    def setUp(self) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        agent.checkpoint.clear()

    def test_diff_reports_changes(self) -> None:
        edited = add_cube()
        assert edited.data is not None
        edited.name = edited.data.name = "Edited"
        add_object("Moved")
        add_object("Stacked")
        gone = bpy.data.materials.new("Gone")
        gone.use_fake_user = True
        agent.checkpoint.push("before")

        add_object("Added")
        bpy.data.objects["Moved"].location.x += 1.0
        mesh = edited.data
        assert isinstance(mesh, bpy.types.Mesh)
        mesh.vertices[0].co.z += 0.5
        _ = bpy.data.objects["Stacked"].modifiers.new("Bevel", 'BEVEL')
        bpy.data.materials.remove(gone)

        self.assertEqual(agent.checkpoint.diff("before"), {
            "added": {"MESH": ["Added"], "OBJECT": ["Added"]},
            "removed": {"MATERIAL": ["Gone"]},
            "changed": {
                "MESH:Edited": ["mesh.positions"],
                "OBJECT:Moved": ["transform"],
                "OBJECT:Stacked": ["modifiers"],
            },
            "truncated": False,
        })

    def test_diff_empty_when_unchanged(self) -> None:
        cube = add_cube()
        add_object("A")
        agent.checkpoint.push("before")
        # Selection, the active object and evaluation change nothing in the file's data.
        cube.select_set(False)
        bpy.context.view_layer.objects.active = bpy.data.objects["A"]
        _ = cube.evaluated_get(bpy.context.evaluated_depsgraph_get())
        self.assertEqual(agent.checkpoint.diff("before"),
                         {"added": {}, "removed": {}, "changed": {}, "truncated": False})

    def test_diff_aspects(self) -> None:
        cube = add_cube()
        add_object("Parent")
        material = bpy.data.materials.new("M")
        agent.checkpoint.push("before")
        cube.parent = bpy.data.objects["Parent"]
        cube.hide_render = True
        cube["note"] = "custom"
        mesh = cube.data
        assert isinstance(mesh, bpy.types.Mesh)
        mesh.materials.append(material)
        _ = mesh.attributes.new("weight", 'FLOAT', 'POINT')
        changed = agent.checkpoint.diff("before")["changed"]
        self.assertEqual(changed[f"OBJECT:{cube.name}"],
                         ["custom_properties", "parent", "visibility"])
        self.assertEqual(changed[f"MESH:{mesh.name}"], ["materials", "mesh.attributes"])

    def test_diff_sees_node_outputs(self) -> None:
        """A Value or RGB node keeps its number in its output socket."""
        material = bpy.data.materials.new("Numbers")
        self.addCleanup(lambda: bpy.data.materials.remove(bpy.data.materials["Numbers"]))
        material.use_fake_user = True
        for idname, value in (("ShaderNodeValue", 0.75), ("ShaderNodeRGB", (1.0, 0.0, 0.0, 1.0))):
            with self.subTest(node=idname):
                assert material.node_tree is not None
                node = material.node_tree.nodes.new(idname)
                _ = agent.checkpoint.push("before")
                cast(Any, node.outputs[0]).default_value = value
                self.assertIn("MATERIAL:Numbers", agent.checkpoint.diff("before")["changed"])

    def test_diff_sees_edit_mode_edits(self) -> None:
        cube = add_cube()
        agent.checkpoint.push("before")
        bpy.ops.object.mode_set(mode='EDIT')
        mesh = cube.data
        assert isinstance(mesh, bpy.types.Mesh)
        bm = bmesh.from_edit_mesh(mesh)
        bm.verts.ensure_lookup_table()
        bm.verts[0].co.z += 1.0
        bmesh.update_edit_mesh(mesh)
        changed = agent.checkpoint.diff("before")["changed"]
        _ = bm.verts.layers.float.new("weight")
        bmesh.update_edit_mesh(mesh)
        with_layer = agent.checkpoint.diff("before")["changed"]
        meshes = len(bpy.data.meshes)
        bpy.ops.object.mode_set(mode='OBJECT')
        self.assertEqual(changed.get(f"MESH:{mesh.name}"), ["mesh.positions"])
        self.assertEqual(with_layer.get(f"MESH:{mesh.name}"), ["mesh.attributes", "mesh.positions"])
        self.assertEqual(meshes, 1)  # The diff leaves no data-blocks behind.

    def test_diff_limit_truncates(self) -> None:
        agent.checkpoint.push("before")
        for i in range(5):
            add_object(f"N{i}")
        diff = agent.checkpoint.diff("before", limit=3)
        self.assertIs(diff["truncated"], True)
        listed = sum(len(names) for names in diff["added"].values()) + len(diff["changed"])
        self.assertEqual(listed, 3)

    def test_diff_follows_the_checkpoints(self) -> None:
        add_object("A")
        agent.checkpoint.push("c1")
        add_object("B")
        agent.checkpoint.restore("c1")
        self.assertEqual(agent.checkpoint.diff("c1")["added"], {})
        agent.checkpoint.push("c1")  # Replaced: the diff is against the new one.
        add_object("C")
        self.assertEqual(agent.checkpoint.diff("c1")["added"], {"MESH": ["C"], "OBJECT": ["C"]})
        agent.checkpoint.drop("c1")
        with self.assertRaises(KeyError):
            _ = agent.checkpoint.diff("c1")
        agent.checkpoint.push("c2")
        agent.checkpoint.clear()
        with self.assertRaises(KeyError):
            _ = agent.checkpoint.diff("c2")

    def test_diff_sees_geometry_nodes_inputs(self) -> None:
        # Blender 5.3 keeps a Geometry Nodes modifier's inputs in a struct generated per group.
        # The type stubs give new_socket's socket_type and the modifier's generated inputs no types.
        group: Any = bpy.data.node_groups.new("Offset", 'GeometryNodeTree')
        _ = group.interface.new_socket("Geometry", in_out='INPUT', socket_type='NodeSocketGeometry')
        _ = group.interface.new_socket("Geometry", in_out='OUTPUT', socket_type='NodeSocketGeometry')
        amount = group.interface.new_socket("Amount", in_out='INPUT', socket_type='NodeSocketFloat')
        cube = add_cube()
        modifier = cube.modifiers.new("GN", 'NODES')
        assert isinstance(modifier, bpy.types.NodesModifier)
        modifier.node_group = group
        properties: Any = modifier.properties
        inputs: Any = properties.inputs  # Generated: one member per input socket.
        getattr(inputs, amount.identifier).value = 1.0
        agent.checkpoint.push("before")
        getattr(inputs, amount.identifier).value = 2.0
        self.assertEqual(agent.checkpoint.diff("before")["changed"], {"OBJECT:Cube": ["modifiers"]})

    def test_diff_sees_pose_bone_custom_properties(self) -> None:
        armature = bpy.data.armatures.new("Rig")
        rig = bpy.data.objects.new("Rig", armature)
        bpy.context.scene.collection.objects.link(rig)
        bpy.context.view_layer.objects.active = rig
        bpy.ops.object.mode_set(mode='EDIT')
        bone = armature.edit_bones.new("Hand")
        bone.tail = (0.0, 0.0, 1.0)
        bpy.ops.object.mode_set(mode='OBJECT')
        assert rig.pose is not None
        rig.pose.bones["Hand"]["ik_fk"] = 0.0
        agent.checkpoint.push("before")
        rig.pose.bones["Hand"]["ik_fk"] = 1.0
        self.assertEqual(agent.checkpoint.diff("before")["changed"], {"OBJECT:Rig": ["pose"]})

    def test_unreadable_data_block_is_skipped_not_fatal(self) -> None:
        add_object("A")
        add_object("B")
        original = _file_summary._HANDLERS['OBJECT']  # pyright: ignore[reportPrivateUsage]

        def fails_on_a(id_: bpy.types.ID, aspects: dict[str, bytes]) -> None:
            if id_.name == "A":
                raise ValueError("unreadable")
            original(id_, aspects)

        with mock.patch.dict(_file_summary._HANDLERS, {'OBJECT': fails_on_a}):  # pyright: ignore[reportPrivateUsage]
            agent.checkpoint.push("before")
            bpy.data.objects["A"].location.x += 1.0
            bpy.data.objects["B"].location.x += 1.0
            self.assertEqual(agent.checkpoint.diff("before")["changed"], {"OBJECT:B": ["transform"]})

    def test_push_keeps_the_checkpoint_when_summarizing_fails(self) -> None:
        add_object("A")
        with mock.patch.object(agent.checkpoint, "summarize", side_effect=MemoryError("no room")):
            self.assertEqual(agent.checkpoint.push("before"), "before")
        self.assertIn("before", [name for name, _size in agent.checkpoint.list()])
        with self.assertRaises(KeyError) as caught:
            _ = agent.checkpoint.diff("before")
        self.assertIn("no room", str(caught.exception))

    def test_summary_keeps_arrays_shared(self) -> None:
        """Summarizing must not give the mesh its own copy of arrays the checkpoint shares."""
        import _agent

        mesh = bpy.data.meshes.new("Shared")
        _ = _agent.make_dense(mesh, 60_000)
        obj = bpy.data.objects.new("Shared", mesh)
        bpy.context.scene.collection.objects.link(obj)
        _ = mesh.uv_layers.new(name="UVMap")
        _ = agent.checkpoint.push("plain", summary=False)
        plain = dict(agent.checkpoint.list())["plain"]
        agent.checkpoint.drop("plain")
        _ = agent.checkpoint.push("summarized")
        _ = agent.checkpoint.diff("summarized")
        summarized = dict(agent.checkpoint.list())["summarized"]
        self.assertLess(summarized - plain, 16 * 1024)

    def test_diff_dense_mesh(self) -> None:
        import time

        import _agent

        mesh = bpy.data.meshes.new("Dense")
        _ = _agent.make_dense(mesh, 6 * 578 * 578)  # The cube-sphere has 6 n^2 faces.
        obj = bpy.data.objects.new("Dense", mesh)
        bpy.context.scene.collection.objects.link(obj)
        self.assertGreaterEqual(len(mesh.polygons), agent.sculpt.DENSE_FACES)
        start = time.perf_counter()
        agent.checkpoint.push("before")
        unchanged = agent.checkpoint.diff("before")
        seconds = time.perf_counter() - start
        self.assertEqual(unchanged["changed"], {})
        self.assertLess(seconds, 2.0, f"push and diff took {seconds:.2f} s")
        _ = agent.sculpt.stroke(obj, "DRAW", [(-0.05, 0.0, 1.0), (0.05, 0.0, 1.0)], 0.05)
        self.assertEqual(agent.checkpoint.diff("before")["changed"], {"MESH:Dense": ["mesh.positions"]})

