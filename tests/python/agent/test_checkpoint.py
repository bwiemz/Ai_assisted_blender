# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""In-memory checkpoints: restore, transactions, limits, stale references."""

import unittest
from typing import override

import agent
import bpy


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

    def test_stale_reference_raises_instead_of_crashing(self) -> None:
        add_object("A")
        obj = bpy.data.objects["A"]
        agent.checkpoint.push("c1")
        agent.checkpoint.restore("c1")
        with self.assertRaises(ReferenceError):
            _ = obj.name
        self.assertEqual(bpy.data.objects["A"].name, "A")
