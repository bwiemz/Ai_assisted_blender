# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""In-memory checkpoints: restore, transactions, limits, references, edit mode."""

import unittest
from typing import override

import agent
import bmesh
import bpy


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
