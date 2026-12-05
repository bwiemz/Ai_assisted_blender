# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# pyright: reportUninitializedInstanceVariable=false

"""``agent.export.layout``: where a level's instances go, for the engine."""

import ast
import json
import math
import shutil
import tempfile
import unittest
from pathlib import Path
from typing import Any, override

import bmesh
import bpy
import numpy as np
from agent.export import layout, to_engine
from mathutils import Euler, Matrix, Quaternion


def link(obj: bpy.types.Object, collection: bpy.types.Collection | None = None) -> bpy.types.Object:
    scene = bpy.context.scene
    assert scene is not None
    (collection or scene.collection).objects.link(obj)
    return obj


def rock_mesh() -> bpy.types.Mesh:
    bm = bmesh.new()
    _ = bmesh.ops.create_cube(bm, size=1.0)
    mesh = bpy.data.meshes.new("Rock")
    bm.to_mesh(mesh)
    bm.free()
    return mesh


def level() -> list[bpy.types.Object]:
    """Two rocks sharing a mesh, two instances of the "Tree" collection, and a camera."""
    rock = rock_mesh()
    first = link(bpy.data.objects.new("Rock.A", rock))
    first.matrix_world = Matrix.LocRotScale((1.0, 2.0, 3.0), Euler((0.0, 0.0, math.radians(90.0))), None)
    second = link(bpy.data.objects.new("Rock.B", rock))
    second.matrix_world = Matrix.LocRotScale((-1.0, -1.0, 0.0), None, (1.0, 2.0, 0.5))
    tree = bpy.data.collections.new("Tree")
    _ = link(bpy.data.objects.new("Trunk", bpy.data.meshes.new("Trunk")), tree)
    placed: list[bpy.types.Object] = []
    for label, where in (("Tree.A", (200.0, -5.0, 0.0)), ("Tree.B", (130.5, 10.0, 0.0))):
        instance = link(bpy.data.objects.new(label, None))
        instance.instance_type = 'COLLECTION'
        instance.instance_collection = tree
        instance.location = where
        placed.append(instance)
    camera = link(bpy.data.objects.new("Camera", bpy.data.cameras.new("Camera")))
    layer = bpy.context.view_layer
    assert layer is not None
    layer.update()
    return [first, second, *placed, camera]


def rotation_of(transform: dict[str, Any]) -> np.ndarray:
    x, y, z, w = transform["rotation"]
    return np.array(Quaternion((w, x, y, z)).to_matrix())


class LayoutTest(unittest.TestCase):
    folder: Path

    @override
    def setUp(self) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        self.folder = Path(tempfile.mkdtemp(prefix="agent_layout_test_"))
        self.addCleanup(shutil.rmtree, self.folder, True)

    def test_layout_axes(self) -> None:
        objects = level()
        for target in ("UE5", "UNITY", "GODOT"):
            with self.subTest(target=target):
                path = self.folder / target / "Level.json"
                result = layout.export_layout(objects, str(path), target=target, cell_size=128.0)
                self.assertEqual(result["assets"], {"Rock": 2, "Tree": 2})
                self.assertEqual(result["skipped"], ["Camera"])
                by_asset = {(p["asset"], tuple(p["cell"])): p for p in result["placements"]}
                engine = to_engine(target)
                axes = engine / np.linalg.norm(engine[0])  # the axes alone, without the units
                first = by_asset[("Rock", (0, 0))]["transform"]
                np.testing.assert_allclose(first["location"], engine @ np.array((1.0, 2.0, 3.0)), atol=1e-6)
                turn = np.array(Euler((0.0, 0.0, math.radians(90.0))).to_matrix())
                # Blender's matrices are 32-bit floats.
                np.testing.assert_allclose(rotation_of(first), axes @ turn @ axes.T, atol=1e-6)
                np.testing.assert_allclose(first["scale"], (1.0, 1.0, 1.0), atol=1e-6)
                second = by_asset[("Rock", (-1, -1))]["transform"]
                np.testing.assert_allclose(np.abs(axes) @ np.array((1.0, 2.0, 0.5)), second["scale"], atol=1e-6)
                # Cells: floor(position / cell_size) on Blender's ground plane.
                self.assertIn(("Tree", (1, -1)), by_asset)
                self.assertIn(("Tree", (1, 0)), by_asset)
                np.testing.assert_allclose(by_asset[("Tree", (1, 0))]["transform"]["location"],
                                           engine @ np.array((130.5, 10.0, 0.0)), atol=1e-6)
                on_disk = json.loads(path.read_text())
                self.assertEqual(on_disk["target"], target)
                self.assertEqual(on_disk["assets"], result["assets"])
                self.assertEqual(on_disk["placements"], json.loads(json.dumps(result["placements"])))
                self.assertEqual(on_disk["cell_size"], 128.0)
        # A collection: everything in it (and its children).
        scene_layout = layout.export_layout(bpy.data.collections["Tree"], str(self.folder / "tree.json"))
        self.assertEqual(scene_layout["assets"], {"Trunk": 1})

    def test_layout_script_compiles(self) -> None:
        objects = level()
        path = self.folder / "Level.json"
        result = layout.export_layout(objects, str(path))
        script = Path(result["script"])
        self.assertEqual(script.name, "import_Level.py")
        text = script.read_text()
        self.assertIsNotNone(compile(text, script.name, "exec"))
        tree = ast.parse(text)
        assigned = {target.id: node.value for node in tree.body if isinstance(node, ast.Assign)
                    for target in node.targets if isinstance(target, ast.Name)}
        self.assertEqual(json.loads(json.dumps(ast.literal_eval(assigned["LAYOUT"]))), json.loads(path.read_text()))
        for needed in ("import unreal", "HierarchicalInstancedStaticMeshComponent", "SubobjectDataSubsystem",
                       "add_new_subobject", "add_instances", "spawn_actor_from_class"):
            self.assertIn(needed, text)
        self.assertEqual(json.loads(path.read_text())["content"], {"Rock": "/Game/Rock/SM_Rock",
                                                                   "Tree": "/Game/Tree/SM_Tree"})
        unity = layout.export_layout(objects, str(self.folder / "unity" / "Level.json"), target="UNITY")
        self.assertNotIn("script", unity)

    def test_layout_bad_input(self) -> None:
        objects = level()
        cases: list[tuple[dict[str, Any], str]] = [
            ({"objects": []}, "nothing"), ({"objects": "Rock.A"}, "objects"), ({"target": "X"}, "target"),
            ({"cell_size": 0.0}, "cell_size"), ({"cell_size": "big"}, "cell_size"),
            ({"filepath": ""}, "filepath"), ({"filepath": "level.txt"}, ".json"),
            ({"objects": [objects[-1]]}, "nothing"),
        ]
        for options, message in cases:
            arguments: dict[str, Any] = {"objects": objects, "filepath": str(self.folder / "bad" / "Level.json"),
                                         **options}
            with self.subTest(options=options), self.assertRaisesRegex((TypeError, ValueError), message):
                _ = layout.export_layout(arguments.pop("objects"), arguments.pop("filepath"), **arguments)
            self.assertFalse((self.folder / "bad").exists())


if __name__ == "__main__":
    unittest.main()
