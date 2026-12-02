# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""Edit Poly stack: ``agent.modstack`` keeps edits as Geometry Nodes groups with stable selections."""

import math
import unittest
from typing import Any, cast, override

import bmesh
import bpy
import numpy as np
from agent import modstack

UP: dict[str, Any] = {"normal": [0.0, 0.0, 1.0]}


def cube(name: str = "Cube") -> bpy.types.Object:
    """A 2 m cube with a UV map, at the origin, active."""
    mesh = bpy.data.meshes.new(name)
    bm = bmesh.new()
    _ = bm.loops.layers.uv.new("UVMap")
    _ = bmesh.ops.create_cube(bm, size=2.0, calc_uvs=True)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    bpy.context.view_layer.objects.active = obj
    return obj


def evaluated(obj: bpy.types.Object) -> bpy.types.Mesh:
    mesh = obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
    assert isinstance(mesh, bpy.types.Mesh)
    return mesh


def positions(mesh: bpy.types.Mesh) -> np.ndarray:
    co = np.zeros(len(mesh.vertices) * 3)
    mesh.vertices.foreach_get("co", co)
    return co.reshape(-1, 3)


def bottom_uvs(mesh: bpy.types.Mesh) -> list[tuple[float, float]]:
    """The UVs of the corners of the faces lying at z = -1, facing down."""
    layer = mesh.uv_layers["UVMap"]
    out: list[tuple[float, float]] = []
    for face in mesh.polygons:
        if face.center.z < -0.999 and face.normal.z < -0.999:
            out += [(round(layer.data[i].uv[0], 5), round(layer.data[i].uv[1], 5)) for i in face.loop_indices]
    return sorted(out)


def selected_by(obj: bpy.types.Object, spec: dict[str, Any], domain: str = "FACE") -> int:
    return modstack.tag(obj, "probe", domain=domain, select=spec)


class ModStackTest(unittest.TestCase):
    @override
    def setUp(self) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)

    def test_extrude_then_bevel_survives_upstream_change(self) -> None:
        obj = cube()
        self.assertEqual(modstack.tag(obj, "top", select=UP), 1)
        e1 = modstack.edit(obj, "EXTRUDE", select={"tag": "top"}, distance=0.5)
        self.assertEqual((e1["faces_before"], e1["faces_after"], e1["selected"]), (6, 10, 1))
        e2 = modstack.edit(obj, "BEVEL", select={"made_by": e1["name"], "part": "side"}, width=0.05, segments=2)
        self.assertEqual(e2["selected"], 4)
        self.assertNotIn("warning", e2)
        base_uvs = bottom_uvs(obj.data)  # pyright: ignore[reportArgumentType]

        _ = modstack.update(obj, e1["name"], distance=1.0)
        self.assertAlmostEqual(float(positions(evaluated(obj))[:, 2].max()), 2.0, places=5)
        self.assertEqual(modstack.update(obj, e2["name"])["selected"], 4)

        # Cut one side face of the base mesh in two, across, in edit mode: the top face stays whole.
        _ = bpy.ops.object.mode_set(mode='EDIT')
        mesh = obj.data
        assert isinstance(mesh, bpy.types.Mesh)
        bm = bmesh.from_edit_mesh(mesh)
        side = next(f for f in bm.faces if f.normal.x > 0.9)
        upright = [e for e in side.edges if abs(e.verts[0].co.z - e.verts[1].co.z) > 1.0]
        _ = bmesh.ops.subdivide_edges(bm, edges=upright, cuts=1, use_grid_fill=True)
        bmesh.update_edit_mesh(mesh)
        _ = bpy.ops.object.mode_set(mode='OBJECT')
        self.assertEqual(len(mesh.polygons), 7)
        self.assertEqual(modstack.update(obj, e2["name"])["selected"], 4)  # the same four extruded side quads

        result = evaluated(obj)
        uv = np.zeros(len(result.loops) * 2)
        result.uv_layers["UVMap"].data.foreach_get("uv", uv)
        self.assertTrue(np.isfinite(uv).all())
        self.assertEqual(bottom_uvs(result), base_uvs)

    def test_each_op(self) -> None:
        bpy.data.materials.new("Red")
        cases: list[tuple[str, dict[str, Any], tuple[int, int]]] = [
            ("EXTRUDE", {"distance": 0.5}, (10, 12)),
            ("INSET", {"amount": 0.25}, (10, 12)),
            ("BEVEL", {"width": 0.1}, (10, 12)),
            ("DELETE", {}, (5, 8)),
            ("TRANSFORM", {"rotate": (0.0, 0.0, 45.0)}, (6, 8)),
            ("MATERIAL", {"material": "Red"}, (6, 8)),
            ("SHADE", {"smooth": True}, (6, 8)),
            ("FLIP", {}, (6, 8)),
            ("TAG", {"tag": "picked"}, (6, 8)),
        ]
        for op, params, (faces, verts) in cases:
            with self.subTest(op=op):
                bpy.ops.wm.read_factory_settings(use_empty=True)
                if op == "MATERIAL":
                    _ = bpy.data.materials.new("Red")
                obj = cube()
                report = modstack.edit(obj, op, select=UP, **params)
                self.assertEqual(report["selected"], 1)
                mesh = evaluated(obj)
                self.assertEqual((len(mesh.polygons), len(mesh.vertices)), (faces, verts))
                self.assertEqual(report["faces_after"], faces)
                group = bpy.data.node_groups[f"AgentEdit.{op}.{report['name']}"]
                interface = group.interface
                assert interface is not None
                self.assertEqual([cast(Any, s).name for s in interface.items_tree], ["Geometry", "Geometry"])
                for key in params:
                    self.assertIn(f"param:{key}", group.nodes)
                top = [f for f in mesh.polygons if f.center.z > 0.999]
                if op == "INSET":
                    self.assertAlmostEqual(max(f.area for f in top), 2.25, places=4)
                elif op == "TRANSFORM":
                    co = positions(mesh)
                    turned = {(round(x, 4), round(y, 4)) for x, y, z in co if z > 0.999}
                    r = round(math.sqrt(2.0), 4)
                    self.assertEqual(turned, {(0.0, r), (0.0, -r), (r, 0.0), (-r, 0.0)})
                elif op == "MATERIAL":
                    material = mesh.materials[top[0].material_index]
                    assert material is not None
                    self.assertEqual(material.name, "Red")
                elif op == "SHADE":
                    self.assertEqual([f.use_smooth for f in mesh.polygons].count(True), 1)
                    self.assertTrue(top[0].use_smooth)
                elif op == "FLIP":
                    self.assertLess(top[0].normal.z, -0.999)
                elif op == "TAG":
                    values = np.zeros(len(mesh.polygons), dtype=bool)
                    attribute = mesh.attributes["agent_tag:picked"]
                    assert isinstance(attribute, bpy.types.BoolAttribute)
                    attribute.data.foreach_get("value", values)
                    self.assertEqual(int(values.sum()), 1)
                elif op == "DELETE":
                    self.assertEqual(top, [])

    def test_selection_specs(self) -> None:
        obj = cube()
        mesh = obj.data
        assert isinstance(mesh, bpy.types.Mesh)
        for name in ("A", "B"):
            mesh.materials.append(bpy.data.materials.new(name))
        for face in mesh.polygons:
            face.material_index = 1 if abs(face.normal.z) > 0.999 else 0  # top and bottom are B
        down = {"normal": [0.0, 0.0, -1.0]}
        cases: list[tuple[dict[str, Any], int]] = [
            (UP, 1),
            ({"not": UP}, 5),
            ({"or": [UP, down]}, 2),
            ({"and": [{"material": "B"}, UP]}, 1),
            ({"material": "A"}, 4),
            ({"box": [[-2.0, -2.0, 0.5], [2.0, 2.0, 2.0]]}, 1),
            ({"box": [[-2.0, -2.0, -0.5], [2.0, 2.0, 2.0]]}, 5),  # the top and the four sides' centres
            ({"normal": [1.0, 1.0, 0.0], "angle": 50.0}, 2),
            ({"all": True}, 6),
        ]
        for spec, count in cases:
            with self.subTest(spec=spec):
                self.assertEqual(selected_by(obj, spec), count)
        self.assertEqual(selected_by(obj, {"edge_angle": 80.0}, domain="EDGE"), 12)
        self.assertEqual(selected_by(obj, {"edge_angle": 100.0}, domain="EDGE"), 0)

    def test_empty_selection_warns(self) -> None:
        obj = cube()
        report = modstack.edit(obj, "EXTRUDE", select={"box": [[5.0, 5.0, 5.0], [6.0, 6.0, 6.0]]}, distance=1.0)
        self.assertEqual((report["selected"], report["faces_before"], report["faces_after"]), (0, 6, 6))
        self.assertIn("picks nothing", report["warning"])
        # A tag the delete below took away: the selection is empty where the edit runs, not an error.
        _ = modstack.tag(obj, "top", select=UP)
        _ = modstack.edit(obj, "DELETE", select={"tag": "top"})
        report = modstack.edit(obj, "FLIP", select={"tag": "top"})
        self.assertEqual(report["selected"], 0)
        self.assertIn("warning", report)

    def test_bad_specs_raise(self) -> None:
        obj = cube()
        e1 = modstack.edit(obj, "EXTRUDE", select=UP, distance=0.5)["name"]
        groups = sorted(g.name for g in bpy.data.node_groups)
        bad: list[tuple[str, dict[str, Any], str]] = [
            ("SPIN", {"select": UP}, "op must be"),
            ("EXTRUDE", {"select": UP, "height": 1.0}, "height"),
            ("EXTRUDE", {"select": {"colour": "red"}}, "unknown selection"),
            ("EXTRUDE", {"select": {"tag": "top", "extra": 1}}, "extra"),
            ("BEVEL", {"select": {"made_by": "Nope", "part": "side"}}, "Nope"),
            ("BEVEL", {"select": {"made_by": e1, "part": "side"}, "index": 0}, "below"),  # e1 sits above
            ("BEVEL", {"select": {"made_by": e1, "part": "faces"}}, "part"),
            ("EXTRUDE", {"select": {"and": UP}}, "list"),
            ("EXTRUDE", {"select": {"normal": [0.0, 1.0]}}, "three numbers"),
            ("EXTRUDE", {"select": {"box": [[0.0, 0.0, 0.0]]}}, "box"),
            ("EXTRUDE", {"select": {"material": "Missing"}}, "material"),
            ("MATERIAL", {"select": UP}, "needs material"),
            ("BEVEL", {"select": UP, "segments": 0}, "segments"),
            ("EXTRUDE", {"select": UP, "name": e1}, "already"),
        ]
        for op, kwargs, message in bad:
            with self.subTest(op=op, kwargs=kwargs), self.assertRaisesRegex(ValueError, message):
                _ = modstack.edit(obj, op, **kwargs)
        with self.assertRaisesRegex(ValueError, "Nope"):
            _ = modstack.update(obj, "Nope", distance=1.0)
        with self.assertRaisesRegex(ValueError, "width"):
            _ = modstack.update(obj, e1, width=1.0)
        self.assertEqual(len(obj.modifiers), 1)
        self.assertEqual(sorted(g.name for g in bpy.data.node_groups), groups)  # nothing left behind


if __name__ == "__main__":
    unittest.main()
