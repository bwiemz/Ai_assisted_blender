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

    def test_bevel_leaves_flat_edges_flat(self) -> None:
        """A raised panel triangulated as an X (as FBX props often are): bevelling the edges of its
        faces rounds the rim, and the flat diagonals stay flat. Bevelled, the vertex where they meet
        would rise by about 0.2 x the width (10 mm here)."""
        obj = cube()
        mesh = obj.data
        assert isinstance(mesh, bpy.types.Mesh)
        bm = bmesh.new()
        bm.from_mesh(mesh)
        _ = bmesh.ops.poke(bm, faces=[f for f in bm.faces if f.normal.z > 0.99])
        bm.to_mesh(mesh)
        bm.free()
        self.assertEqual(modstack.tag(obj, "top", select=UP), 4)
        raised = modstack.edit(obj, "EXTRUDE", select={"tag": "top"}, distance=0.2)
        rounded = modstack.edit(obj, "BEVEL", select={"made_by": raised["name"], "part": "top"}, width=0.05,
                                segments=2)
        self.assertEqual(rounded["selected"], 4)
        co = positions(evaluated(obj))
        self.assertAlmostEqual(float(co[:, 2].max()), 1.2, places=5)  # the top stays where the extrude put it
        self.assertGreater(rounded["faces_after"], raised["faces_after"])  # the rim is still bevelled
        self.assertNotIn("warning", rounded)

    def test_bevel_width_is_the_asked_width(self) -> None:
        """An edge BEVEL cuts ``width`` in from each edge. 5.3's Mesh Bevel node reads four per-side
        offsets for edges (each 0.1 by default) and its ``Offset`` only for vertices."""
        obj = cube()
        _ = modstack.edit(obj, "BEVEL", select=UP, width=0.05)
        co = positions(evaluated(obj))
        top = co[np.isclose(co[:, 2], 1.0)]
        self.assertAlmostEqual(float(np.abs(top[:, :2]).max()), 0.95, places=5)
        corners = cube("Corners")
        _ = modstack.edit(corners, "BEVEL", select=UP, affect="VERTICES", width=0.05)  # the top's 4 corners
        co = positions(evaluated(corners))
        top = co[np.isclose(co[:, 2], 1.0)]
        self.assertAlmostEqual(float(np.abs(top[:, :2]).max()), 1.0, places=5)  # cut along the edges, not across
        self.assertAlmostEqual(float(np.abs(top[:, :2]).min()), 0.95, places=5)

    def test_bevel_of_only_flat_edges_says_so(self) -> None:
        """A BEVEL whose edges all lie flat (a panel triangulated as an X) changes nothing, and says
        why instead of reporting a selection and an unchanged face count."""
        mesh = bpy.data.meshes.new("Panel")
        mesh.from_pydata([(-1.0, -1.0, 0.0), (1.0, -1.0, 0.0), (1.0, 1.0, 0.0), (-1.0, 1.0, 0.0), (0.0, 0.0, 0.0)],
                         [], [(0, 1, 4), (1, 2, 4), (2, 3, 4), (3, 0, 4)])
        mesh.update()
        obj = bpy.data.objects.new("Panel", mesh)
        bpy.context.scene.collection.objects.link(obj)
        flat = modstack.edit(obj, "BEVEL", select=UP, width=0.05)
        self.assertEqual((flat["selected"], flat["faces_before"], flat["faces_after"]), (4, 4, 4))
        self.assertIn("flat", flat.get("warning", ""))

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

    def test_instanced_edit_updates_all(self) -> None:
        cubes = [cube(name) for name in ("A", "B", "C")]
        for obj in cubes:
            _ = modstack.tag(obj, "top", select=UP)
        a, b, c = cubes
        name = modstack.edit(a, "EXTRUDE", select={"tag": "top"}, distance=0.5)["name"]
        reports = modstack.instance(a, name, [b, c])
        self.assertEqual([(r["name"], r["selected"]) for r in reports], [(name, 1), (name, 1)])
        self.assertEqual(modstack.stack(a)[0]["instances"], ["B", "C"])
        _ = modstack.update(b, name, distance=1.0)
        for obj in cubes:
            self.assertAlmostEqual(float(positions(evaluated(obj))[:, 2].max()), 2.0, places=5, msg=obj.name)
        self.assertEqual(modstack.make_unique(c, name), name)
        _ = modstack.update(c, name, distance=0.25)
        tops = {obj.name: round(float(positions(evaluated(obj))[:, 2].max()), 5) for obj in cubes}
        self.assertEqual(tops, {"A": 2.0, "B": 2.0, "C": 1.25})
        self.assertEqual(modstack.stack(a)[0]["instances"], ["B"])
        self.assertEqual(modstack.stack(c)[0]["instances"], [])

    def test_instance_without_tag_warns(self) -> None:
        a, d = cube("A"), cube("D")
        _ = modstack.tag(a, "top", select=UP)
        name = modstack.edit(a, "EXTRUDE", select={"tag": "top"}, distance=0.5)["name"]
        (report,) = modstack.instance(a, name, [d])
        self.assertEqual(report["selected"], 0)
        self.assertIn("'D'", report["warning"])  # names the object it selects nothing on
        self.assertEqual(len(evaluated(d).polygons), 6)
        with self.assertRaisesRegex(ValueError, "already"):
            _ = modstack.instance(a, name, [d])

    def test_move_enable_remove(self) -> None:
        obj = cube()
        e1 = modstack.edit(obj, "EXTRUDE", select=UP, distance=0.5)["name"]
        e2 = modstack.edit(obj, "FLIP", select={"all": True})["name"]
        e3 = modstack.edit(obj, "BEVEL", select={"made_by": e1, "part": "side"}, width=0.05)["name"]
        bevel = obj.modifiers.new("Bevel", 'BEVEL')  # a modifier of the user's own takes part too
        assert bevel is not None
        self.assertEqual([(m["name"], m["op"], m["type"]) for m in modstack.stack(obj)],
                         [(e1, "EXTRUDE", 'NODES'), (e2, "FLIP", 'NODES'), (e3, "BEVEL", 'NODES'), ("Bevel", None, 'BEVEL')])
        obj.modifiers.remove(bevel)
        modstack.move(obj, e2, 0)
        self.assertEqual([m["name"] for m in modstack.stack(obj)], [e2, e1, e3])
        with self.assertRaisesRegex(ValueError, f"{e3}.*{e1}"):  # e3 reads what e1 makes: it stays above
            modstack.move(obj, e3, 0)
        faces = len(evaluated(obj).polygons)
        modstack.enable(obj, e1, False)
        self.assertFalse(modstack.stack(obj)[1]["enabled"])
        self.assertEqual(len(evaluated(obj).polygons), 6)  # the flip alone (the bevel finds nothing)
        modstack.enable(obj, e1)
        self.assertTrue(modstack.stack(obj)[1]["enabled"])
        self.assertEqual(len(evaluated(obj).polygons), faces)
        with self.assertRaisesRegex(ValueError, e3):
            modstack.remove(obj, e1)
        group = modstack.stack(obj)[0]["group"]
        modstack.remove(obj, e2)
        self.assertEqual([m["name"] for m in modstack.stack(obj)], [e1, e3])
        self.assertNotIn(group, bpy.data.node_groups)

    def test_collapse_to(self) -> None:
        obj = cube()
        _ = modstack.tag(obj, "top", select=UP)
        e1 = modstack.edit(obj, "EXTRUDE", select={"tag": "top"}, distance=0.5)["name"]
        e2 = modstack.edit(obj, "BEVEL", select={"made_by": e1, "part": "side"}, width=0.05, segments=2)["name"]
        before = positions(evaluated(obj))
        self.assertEqual(modstack.collapse(obj, upto=e1), 1)
        mesh = obj.data
        assert isinstance(mesh, bpy.types.Mesh)
        self.assertEqual(len(mesh.polygons), 10)  # E1's result, in the mesh now
        self.assertEqual([m["name"] for m in modstack.stack(obj)], [e2])
        names = {a.name for a in mesh.attributes}
        self.assertIn(f"agent_made:{e1}:side", names)  # E2 reads it
        self.assertNotIn(f"agent_made:{e1}:top", names)
        self.assertNotIn(f"agent_sel:{e1}", names)
        np.testing.assert_allclose(positions(evaluated(obj)), before, atol=1e-6)
        self.assertEqual(modstack.update(obj, e2, width=0.05)["selected"], 4)  # still finds what E1 made
        self.assertEqual(modstack.collapse(obj), 1)
        self.assertEqual(len(obj.modifiers), 0)
        self.assertFalse([a.name for a in mesh.attributes if a.name.startswith(("agent_made:", "agent_sel:"))])
        np.testing.assert_allclose(positions(mesh), before, atol=1e-6)

    def test_collapse_refuses_shape_keys(self) -> None:
        obj = cube()
        _ = obj.shape_key_add(name="Basis")
        _ = obj.shape_key_add(name="Smile")
        _ = modstack.edit(obj, "EXTRUDE", select=UP, distance=0.5)
        with self.assertRaisesRegex(ValueError, "Basis, Smile"):
            _ = modstack.collapse(obj)
        self.assertEqual(len(obj.modifiers), 1)

    def test_collapse_keeps_other_groups(self) -> None:
        obj = cube()
        group = bpy.data.node_groups.new("Scatter", "GeometryNodeTree")  # a group of the user's own
        assert isinstance(group, bpy.types.GeometryNodeTree)
        group.is_modifier = True
        interface = group.interface
        assert interface is not None
        _ = interface.new_socket("Geometry", in_out='INPUT', socket_type='NodeSocketGeometry')  # pyright: ignore[reportArgumentType]
        _ = interface.new_socket("Geometry", in_out='OUTPUT', socket_type='NodeSocketGeometry')  # pyright: ignore[reportArgumentType]
        inp, out = group.nodes.new("NodeGroupInput"), group.nodes.new("NodeGroupOutput")
        _ = group.links.new(inp.outputs[0], out.inputs[0])
        modifier = cast(bpy.types.NodesModifier, obj.modifiers.new("Scatter", 'NODES'))
        modifier.node_group = group
        edit_group = modstack.stack(obj)[0]["group"] if modstack.stack(obj)[0]["op"] else None
        self.assertIsNone(edit_group)
        name = modstack.edit(obj, "EXTRUDE", select=UP, distance=0.5)["name"]
        edit_group = modstack.stack(obj)[1]["group"]
        self.assertEqual(modstack.collapse(obj), 2)
        self.assertIn("Scatter", bpy.data.node_groups)  # not an edit's: it is the user's to remove
        self.assertNotIn(edit_group, bpy.data.node_groups)
        self.assertEqual(len(cast(bpy.types.Mesh, obj.data).polygons), 10, name)

    def test_update_checks_params_read_back(self) -> None:
        obj = cube()
        name = modstack.edit(obj, "DELETE", select=UP)["name"]
        group = bpy.data.node_groups[modstack.stack(obj)[0]["group"]]
        nodes = len(group.nodes)
        node: Any = group.nodes["param:domain"]
        node.string = "FOO"  # edited by hand
        with self.assertRaisesRegex(ValueError, "DELETE domain .*'FOO'"):
            _ = modstack.update(obj, name)
        self.assertEqual(len(group.nodes), nodes)  # the group, shared or not, is as it was
        self.assertEqual(len(evaluated(obj).polygons), 5)

    def test_report_on_turned_off_edit(self) -> None:
        obj = cube()
        name = modstack.edit(obj, "EXTRUDE", select=UP, distance=0.5)["name"]
        modstack.enable(obj, name, False)
        report = modstack.update(obj, name, distance=0.25)
        self.assertEqual((report["faces_before"], report["faces_after"], report["selected"]), (6, 10, 1))
        self.assertNotIn("warning", report)
        self.assertFalse(obj.modifiers[0].show_viewport)  # still off
        self.assertEqual(len(evaluated(obj).polygons), 6)

    def test_instance_checks_targets_first(self) -> None:
        a, b, c = cube("A"), cube("B"), cube("C")
        name = modstack.edit(a, "EXTRUDE", select=UP, distance=0.5)["name"]
        with self.assertRaisesRegex(ValueError, "'B' more than once"):
            _ = modstack.instance(a, name, [b, b])
        with self.assertRaisesRegex(ValueError, "index"):
            _ = modstack.instance(a, name, [b, c], index=cast(int, 0.5))
        self.assertEqual((len(b.modifiers), len(c.modifiers)), (0, 0))


if __name__ == "__main__":
    unittest.main()
