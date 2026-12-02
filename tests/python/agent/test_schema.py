# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""Live schema reflection and the validated node-tree builder."""

import unittest

import agent
import bpy


class SchemaTest(unittest.TestCase):
    def test_principled_inputs(self) -> None:
        shader = agent.schema.node_types("ShaderNodeTree")
        principled = shader["ShaderNodeBsdfPrincipled"]
        identifiers = {s["identifier"] for s in principled["inputs"]}
        self.assertIn("Base Color", identifiers)
        self.assertIn("Roughness", identifiers)
        self.assertNotIn("GeometryNodeMeshCube", shader)

    def test_geometry_nodes(self) -> None:
        self.assertIn("GeometryNodeMeshCube", agent.schema.node_types("GeometryNodeTree"))

    def test_bad_socket_suggests(self) -> None:
        mat = bpy.data.materials.new("schema_bad")
        spec = {"nodes": {"bsdf": {"type": "ShaderNodeBsdfPrincipled",
                                   "inputs": {"Basecolor": [1, 0, 0, 1]}}}}
        with self.assertRaises(agent.schema.SchemaError) as ctx:
            agent.schema.build_node_tree(mat, spec)
        self.assertIn("Base Color", str(ctx.exception))

    def test_bad_node_type(self) -> None:
        mat = bpy.data.materials.new("schema_type")
        with self.assertRaises(agent.schema.SchemaError) as ctx:
            agent.schema.build_node_tree(mat, {"nodes": {"x": {"type": "ShaderNodeBsdfPrincpled"}}})
        self.assertIn("ShaderNodeBsdfPrincipled", str(ctx.exception))

    def test_bad_enum_value(self) -> None:
        mat = bpy.data.materials.new("schema_enum")
        spec = {"nodes": {"m": {"type": "ShaderNodeMath", "props": {"operation": "MULTIPLYY"}}}}
        with self.assertRaises(agent.schema.SchemaError) as ctx:
            agent.schema.build_node_tree(mat, spec)
        self.assertIn("MULTIPLY", str(ctx.exception))

    def test_valid_tree_builds_and_links(self) -> None:
        mat = bpy.data.materials.new("schema_ok")
        nodes = agent.schema.build_node_tree(mat, {
            "nodes": {
                "bsdf": {"type": "ShaderNodeBsdfPrincipled",
                         "inputs": {"Base Color": [1, 0, 0, 1], "Roughness": 0.4}},
                "out": {"type": "ShaderNodeOutputMaterial", "location": [300, 0]},
            },
            "links": [["bsdf.BSDF", "out.Surface"]],
        })
        assert mat.node_tree is not None
        self.assertEqual(len(mat.node_tree.links), 1)
        roughness = getattr(nodes["bsdf"].inputs["Roughness"], "default_value", None)
        assert isinstance(roughness, float)
        self.assertAlmostEqual(roughness, 0.4, places=5)

    def test_enum_items(self) -> None:
        engines = agent.schema.enum_items("scene.render.engine")
        self.assertIn("CYCLES", engines)
        self.assertIn(bpy.context.scene.render.engine, engines)

    def test_rna_struct(self) -> None:
        info = agent.schema.rna_struct("Object")
        names = {p["identifier"] for p in info["properties"]}
        self.assertIn("location", names)
        with self.assertRaises(agent.schema.SchemaError):
            agent.schema.rna_struct("Objekt")
