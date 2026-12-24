# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""Blender-side entry points of the MCP tools: JSON in, JSON out, clear errors."""

import base64
import struct
import unittest
from typing import override

import agent._mcp as mcp_api
import bmesh
import bpy


class McpApiTest(unittest.TestCase):
    @override
    def setUp(self) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.ops.mesh.primitive_cube_add()
        obj = bpy.context.active_object
        assert obj is not None
        obj.name = "Cube"
        mcp_api.checkpoint("clear")

    def test_mesh_health_by_name(self) -> None:
        report = mcp_api.mesh_health("Cube", texture_size=1024)
        self.assertEqual(report["object"], "Cube")
        self.assertEqual(report["faces"], 6)

    def test_unknown_object_suggests(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            mcp_api.mesh_health("Cub")
        self.assertIn("'Cube'", str(ctx.exception))

    def test_snapshot_png(self) -> None:
        result = mcp_api.snapshot(["Cube"], views=["front", "top"], modes=["CLAY"], size=48)
        png = base64.b64decode(result["png_base64"])
        self.assertEqual(png[:8], b"\x89PNG\r\n\x1a\n")
        self.assertEqual(struct.unpack(">II", png[16:24]), (96, 48))
        self.assertEqual((result["width"], result["height"]), (96, 48))

    def test_snapshot_limits(self) -> None:
        with self.assertRaises(ValueError):
            mcp_api.snapshot([])
        with self.assertRaises(ValueError):
            mcp_api.snapshot(["Cube"], modes=["CLAY", "NORMAL", "ISLANDS"], size=1024)

    def test_snapshot_reports_wire_notes(self) -> None:
        bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=6)
        dense = bpy.context.active_object
        assert dense is not None
        dense.name = "Dense"
        result = mcp_api.snapshot(["Dense"], views=["front"], size=48)
        self.assertEqual(result["wire_skipped"], ["Dense"])
        self.assertEqual(result["wire_notes"]["Dense"]["views_skipped"], ["front"])

    def test_names_are_strings_and_one_may_stand_alone(self) -> None:
        cases = ((lambda: mcp_api.qa_sheet("poses", [1], armature="Cube"), "objects"),  # pyright: ignore[reportArgumentType]
                 (lambda: mcp_api.qa_sheet("poses", ["Cube"], armature=5), "armature"),  # pyright: ignore[reportArgumentType]
                 (lambda: mcp_api.snapshot([None]), "objects"),  # pyright: ignore[reportArgumentType]
                 (lambda: mcp_api.snapshot(["Cube"], views=[1]), "views"))  # pyright: ignore[reportArgumentType]
        for call, word in cases:
            with self.subTest(word=word), self.assertRaises(TypeError) as caught:
                _ = call()
            self.assertIn(word, str(caught.exception))
        result = mcp_api.snapshot("Cube", views="front", modes="CLAY", size=48)
        self.assertEqual(result["cells"], [["front", "CLAY"]])

    def test_node_schema_listing_and_detail(self) -> None:
        listing = mcp_api.node_schema("ShaderNodeTree", search="principled")
        idnames = {n["bl_idname"] for n in listing["node_types"]}
        self.assertIn("ShaderNodeBsdfPrincipled", idnames)
        detail = mcp_api.node_schema("ShaderNodeTree", node_type="ShaderNodeBsdfPrincipled")
        self.assertIn("Roughness", {s["identifier"] for s in detail["inputs"]})
        with self.assertRaises(agent_schema_error()) as ctx:
            mcp_api.node_schema("ShaderNodeTree", node_type="ShaderNodeBsdfPrincipal")
        self.assertIn("ShaderNodeBsdfPrincipled", str(ctx.exception))

    def test_rna_schema(self) -> None:
        self.assertIn("CYCLES", mcp_api.rna_schema(enum_path="scene.render.engine")["items"])
        self.assertEqual(mcp_api.rna_schema(struct="Object")["identifier"], "Object")
        with self.assertRaises(ValueError):
            mcp_api.rna_schema()

    def test_build_node_tree_creates_material(self) -> None:
        result = mcp_api.build_node_tree({
            "nodes": {
                "bsdf": {"type": "ShaderNodeBsdfPrincipled", "inputs": {"Roughness": 0.3}},
                "out": {"type": "ShaderNodeOutputMaterial"},
            },
            "links": [["bsdf.BSDF", "out.Surface"]],
        }, material="M_Test")
        self.assertEqual(result, {"target": "M_Test", "nodes": ["bsdf", "out"]})
        self.assertIn("M_Test", bpy.data.materials)

    def test_build_node_tree_invalid_spec_leaves_file_unchanged(self) -> None:
        with self.assertRaises(agent_schema_error()):
            mcp_api.build_node_tree({
                "nodes": {"bsdf": {"type": "ShaderNodeBsdfPrincipled", "inputs": {"Rough": 0.3}}},
            }, material="M_Broken")
        self.assertNotIn("M_Broken", bpy.data.materials)
        self.assertEqual(mcp_api.checkpoint("list")["checkpoints"], [])

    def test_build_geometry_node_group(self) -> None:
        result = mcp_api.build_node_tree({"nodes": {"cube": {"type": "GeometryNodeMeshCube"}}},
                                         node_group="GN_Test", tree_type="GeometryNodeTree")
        self.assertEqual(result["nodes"], ["cube"])
        self.assertEqual(bpy.data.node_groups["GN_Test"].bl_idname, "GeometryNodeTree")

    def test_checkpoint_actions(self) -> None:
        pushed = mcp_api.checkpoint("push", "before")
        self.assertEqual([c["name"] for c in pushed["checkpoints"]], ["before"])
        bpy.data.objects.remove(bpy.data.objects["Cube"])
        mcp_api.checkpoint("restore", "before")
        self.assertIn("Cube", bpy.data.objects)
        self.assertEqual(mcp_api.checkpoint("drop", "before")["checkpoints"], [])
        for name in ("mine", "__chat__"):
            _ = mcp_api.checkpoint("push", name)
        self.assertEqual([entry["name"] for entry in mcp_api.checkpoint("clear")["checkpoints"]], ["__chat__"])
        _ = mcp_api.checkpoint("drop", "__chat__")
        with self.assertRaises(ValueError):
            mcp_api.checkpoint("restore")

    def test_checkpoint_diff(self) -> None:
        _ = mcp_api.checkpoint("push", "before")
        bpy.data.objects["Cube"].location.z += 1.0
        answer = mcp_api.checkpoint("diff", "before")
        self.assertEqual(answer["changes"]["changed"], {"OBJECT:Cube": ["transform"]})
        self.assertEqual([c["name"] for c in answer["checkpoints"]], ["before"])
        with self.assertRaises(ValueError):
            _ = mcp_api.checkpoint("diff")

    def test_render(self) -> None:
        result = mcp_api.render(["Cube"], views=["front", "top"], size=32, engine="CYCLES", device="CPU",
                                quality="PREVIEW", samples=2)
        png = base64.b64decode(result["png_base64"])
        self.assertEqual(png[:8], b"\x89PNG\r\n\x1a\n")
        self.assertEqual(list(struct.unpack(">II", png[16:24])), result["size"])
        self.assertEqual((result["views"], result["engine"], result["device"]), (["front", "top"], "CYCLES", "CPU"))
        self.assertNotIn("path", result, "a file that is gone")
        with self.assertRaises(ValueError) as caught:
            _ = mcp_api.render()
        self.assertIn("camera", str(caught.exception))
        for options in ({"size": 5000}, {"size": 2048, "views": ["front", "top", "left", "right"]}):
            with self.assertRaises(ValueError):
                _ = mcp_api.render(["Cube"], **options)  # pyright: ignore[reportArgumentType]
        with self.assertRaises(ValueError) as caught:
            _ = mcp_api.render(["Cub"])
        self.assertIn("'Cube'", str(caught.exception))

    def test_memory(self) -> None:
        _ = bpy.data.materials.new("Loose")
        self.assertEqual(mcp_api.memory("report")["unused"], {"MATERIAL": 1})
        self.assertEqual(mcp_api.memory("slim")["unused_removed"], 1)
        self.assertEqual(mcp_api.memory("report", top=0)["heaviest"], [])
        with self.assertRaises(ValueError):
            _ = mcp_api.memory("shrink")  # pyright: ignore[reportArgumentType]

    def test_look_shows_what_an_edit_changed(self) -> None:
        bpy.ops.mesh.primitive_uv_sphere_add(location=(4.0, 0.0, 0.0))
        for obj in bpy.context.scene.objects:
            obj.name = {"Sphere": "Ball"}.get(obj.name, obj.name)
        _ = mcp_api.checkpoint("push", "before")
        nothing = mcp_api.look(changes=mcp_api.checkpoint("diff", "before")["changes"])
        self.assertEqual(nothing, {"objects": [], "left_out": [], "health": {}, "placement": {}})

        mesh = bpy.data.objects["Cube"].data
        assert isinstance(mesh, bpy.types.Mesh)
        mesh.vertices[0].co.z -= 0.5
        built = bmesh.new()
        built.from_mesh(mesh)
        built.faces.ensure_lookup_table()
        built.faces.remove(built.faces[0])
        built.to_mesh(mesh)
        built.free()
        bpy.ops.mesh.primitive_plane_add()
        plane = bpy.context.active_object
        assert plane is not None
        plane.name = "Added"
        bpy.ops.mesh.primitive_plane_add()
        hidden = bpy.context.active_object
        assert hidden is not None
        hidden.name = "Hidden"
        hidden.hide_set(True)
        seen = mcp_api.look(changes=mcp_api.checkpoint("diff", "before")["changes"], views=["front"], size=40)
        self.assertEqual(sorted(seen["objects"]), ["Added", "Cube"], "not the ball, nor what is hidden")
        self.assertEqual(seen["health"]["Cube"]["boundary_edges"], 4)
        self.assertEqual(seen["health"]["Cube"]["faces"], 5)
        self.assertEqual(base64.b64decode(seen["png_base64"])[:4], b"\x89PNG")

        named = mcp_api.look(["Ball"], views=["front"], size=40, health=False)
        self.assertEqual((named["objects"], named["health"]), (["Ball"], {}))

    def test_look_names_what_is_badly_placed(self) -> None:
        bpy.ops.mesh.primitive_cube_add(size=0.5, location=(0.0, 0.0, 1.253))
        lid = bpy.context.active_object
        assert lid is not None
        lid.name = "Lid"
        bpy.context.view_layer.update()
        placement = mcp_api.look(["Lid"], views=["front"], size=32)["placement"]
        self.assertEqual([(entry["a"], entry["b"], entry["relation"]) for entry in placement["contacts"]],
                         [("Cube", "Lid", "NEAR")])
        self.assertEqual(placement["floating"][0]["objects"], ["Lid"])
        self.assertEqual(mcp_api.contact("drop", ["Lid"], onto=["Cube"])["onto"], "Cube")
        self.assertEqual(mcp_api.look(["Lid"], views=["front"], size=32)["placement"], {})
        self.assertEqual(mcp_api.contact("report", ["Lid"])["counts"]["TOUCHING"], 1)
        with self.assertRaises(ValueError):
            _ = mcp_api.contact("drop")
        with self.assertRaises(ValueError):
            _ = mcp_api.contact("fall")  # pyright: ignore[reportArgumentType]

    def test_look_follows_a_material(self) -> None:
        mesh = bpy.data.objects["Cube"].data
        assert isinstance(mesh, bpy.types.Mesh)
        paint = bpy.data.materials.new("Paint")
        mesh.materials.append(paint)
        _ = mcp_api.checkpoint("push", "before")
        paint.diffuse_color = (1.0, 0.0, 0.0, 1.0)
        seen = mcp_api.look(changes=mcp_api.checkpoint("diff", "before")["changes"], views=["front"], size=32)
        self.assertEqual(seen["objects"], ["Cube"])

    def test_api_reference(self) -> None:
        self.assertIn("health", mcp_api.api_reference()["text"])
        self.assertIn("report", mcp_api.api_reference("health")["text"])


def agent_schema_error() -> type[Exception]:
    import agent.schema

    return agent.schema.SchemaError
