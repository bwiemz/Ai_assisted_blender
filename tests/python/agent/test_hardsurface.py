# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""Mid-poly hard surface: ``agent.hardsurface`` chamfers, weights normals and measures shading."""

import math
import unittest
from collections.abc import Callable
from typing import override

import bmesh
import bpy
import numpy as np
from agent import hardsurface, modstack
from mathutils import Vector


def cube(name: str = "Cube") -> bpy.types.Object:
    """A 2 m cube at the origin, flat shaded."""
    mesh = bpy.data.meshes.new(name)
    bm = bmesh.new()
    _ = bmesh.ops.create_cube(bm, size=2.0)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def fold(name: str, degrees: float) -> bpy.types.Object:
    """Two 1 x 2 m quads meeting at an edge along y, their normals ``degrees`` apart."""
    c, s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata([(-1, -1, 0), (0, -1, 0), (0, 1, 0), (-1, 1, 0), (c, -1, s), (c, 1, s)], [],
                     [(0, 1, 2, 3), (1, 4, 5, 2)])
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def evaluated(obj: bpy.types.Object) -> bpy.types.Mesh:
    mesh = obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
    assert isinstance(mesh, bpy.types.Mesh)
    return mesh


def mark_edges(obj: bpy.types.Object, attribute: str, where: Callable[[Vector], bool]) -> int:
    """Set the bool edge attribute on the edges whose two ends both satisfy ``where``."""
    mesh = obj.data
    assert isinstance(mesh, bpy.types.Mesh)
    found = next((a for a in mesh.attributes if a.name == attribute), None)
    layer = found if found is not None else mesh.attributes.new(attribute, 'BOOLEAN', 'EDGE')
    assert isinstance(layer, bpy.types.BoolAttribute)
    co = np.zeros(len(mesh.vertices) * 3)
    mesh.vertices.foreach_get("co", co)
    ends = np.zeros(len(mesh.edges) * 2, dtype=np.int32)
    mesh.edges.foreach_get("vertices", ends)
    count = 0
    for index, pair in enumerate(ends.reshape(-1, 2)):
        if all(where(Vector(co[3 * v:3 * v + 3].tolist())) for v in pair):
            layer.data[index].value = True
            count += 1
    mesh.update()
    return count


def top_face_half_width(obj: bpy.types.Object) -> float:
    """The largest |x| of the vertices of the evaluated faces facing +z (object space)."""
    mesh = evaluated(obj)
    xs = [abs(mesh.vertices[mesh.loops[i].vertex_index].co.x)
          for face in mesh.polygons if face.normal.z > 0.999 for i in face.loop_indices]
    return max(xs)


def smooth(obj: bpy.types.Object) -> None:
    mesh = obj.data
    assert isinstance(mesh, bpy.types.Mesh)
    found = next((a for a in mesh.attributes if a.name == "sharp_face"), None)
    if found is not None:
        mesh.attributes.remove(found)
    mesh.update()


class HardSurfaceTest(unittest.TestCase):
    @override
    def setUp(self) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)

    def test_mid_poly_cube_shades_flat(self) -> None:
        obj = cube()
        result = hardsurface.mid_poly(obj, width=0.1, segments=2)
        chamfer, shading = result["chamfer"], result["shading"]
        self.assertEqual((chamfer["edges"], chamfer["ngons"], chamfer["tris"]), (12, 0, 0))
        self.assertEqual(chamfer["quads"], 54)
        self.assertEqual(chamfer["faces_added"], 48)
        self.assertEqual(shading["flat"]["count"], 6)
        self.assertLess(shading["flat"]["p95_deg"], 0.5)
        self.assertLess(shading["flat"]["max_deg"], 1.0)
        self.assertEqual(shading["faces_over_2deg"], 0)
        self.assertEqual(shading["triangles"], 108)
        self.assertGreater(shading["chamfer"]["p50_deg"], 10)  # the chamfers shade round
        self.assertEqual([m.type for m in obj.modifiers], ['BEVEL', 'WEIGHTED_NORMAL'])
        self.assertEqual(result["weighted_normals"], obj.modifiers[1].name)

        plain = cube("Plain")  # the same chamfer, smooth shaded, with no weighted normals
        smooth(plain)
        _ = hardsurface.chamfer(plain, width=0.1, segments=2)
        self.assertGreater(hardsurface.shading_report(plain)["flat"]["p95_deg"], 10)

    def test_weighted_normals_stay_on_top(self) -> None:
        obj = cube()
        name = hardsurface.weighted_normals(obj)
        mesh = obj.data
        assert isinstance(mesh, bpy.types.Mesh)
        self.assertFalse(any(a.name == "sharp_face" for a in mesh.attributes))  # shaded smooth, or it shows nothing
        first = hardsurface.chamfer(obj, width=0.05)["name"]
        second = hardsurface.chamfer(obj, edges="SEAM", width=0.05)
        self.assertEqual(second["edges"], 0)
        self.assertIn("'Cube'", second["warning"])
        self.assertEqual([m.name for m in obj.modifiers], [first, second["name"], name])
        self.assertEqual(hardsurface.weighted_normals(obj, weight=80), name)  # one, updated
        wn = obj.modifiers[name]
        assert isinstance(wn, bpy.types.WeightedNormalModifier)
        self.assertEqual((wn.weight, len(obj.modifiers)), (80, 3))

    def test_chamfer_selections(self) -> None:
        sharp = cube("Sharp")
        self.assertEqual(mark_edges(sharp, "sharp_edge", lambda co: co.z > 0.9), 4)
        report = hardsurface.chamfer(sharp, edges="SHARP", width=0.1, segments=1)
        self.assertEqual((report["edges"], report["faces_added"]), (4, 4))
        self.assertNotIn("warning", report)
        _ = mark_edges(sharp, "sharp_edge", lambda co: co.x > 0.9 and co.y > 0.9)  # marked later: the chamfer follows
        self.assertGreater(len(evaluated(sharp).polygons), 10)

        seam = cube("Seam")
        _ = mark_edges(seam, "uv_seam", lambda co: co.x > 0.9 and co.y > 0.9)
        self.assertEqual(hardsurface.chamfer(seam, edges="SEAM", width=0.1)["edges"], 1)

        crease = fold("Crease", 20.0)
        report = hardsurface.chamfer(crease, edges="ANGLE", angle=30.0, width=0.1)
        self.assertEqual((report["edges"], report["faces_added"]), (0, 0))
        self.assertIn("'Crease'", report["warning"])
        self.assertEqual(hardsurface.chamfer(fold("Crease2", 20.0), angle=15.0, width=0.1)["edges"], 1)

        tagged = cube("Tagged")
        self.assertEqual(modstack.tag(tagged, "top", select={"normal": [0, 0, 1]}), 1)
        report = hardsurface.chamfer(tagged, edges={"tag": "top"}, width=0.1, segments=1)
        self.assertEqual((report["edges"], report["faces_added"]), (4, 4))
        self.assertEqual([m["op"] for m in modstack.stack(tagged)], ["TAG", None])
        self.assertAlmostEqual(top_face_half_width(tagged), 0.9, places=5)
        # An edit below changes the topology under the chamfer: it still takes the top face's edges.
        _ = modstack.edit(tagged, "INSET", select={"normal": [0, 0, -1]}, index=0, amount=0.5)
        self.assertEqual(len(evaluated(tagged).polygons), 6 + 4 + 4)
        self.assertAlmostEqual(top_face_half_width(tagged), 0.9, places=5)

    def test_width_is_world_units(self) -> None:
        scaled = cube("Scaled")
        scaled.scale = (2.0, 2.0, 2.0)
        scaled.rotation_euler = (0.0, 0.0, 0.5)
        _ = hardsurface.chamfer(scaled, width=0.1, segments=1)
        self.assertAlmostEqual(top_face_half_width(scaled), 1.0 - 0.1 / 2.0, places=5)  # 0.1 m in the world

        parent = bpy.data.objects.new("Parent", None)
        bpy.context.scene.collection.objects.link(parent)
        parent.scale = (4.0, 4.0, 4.0)
        child = cube("Child")
        child.parent = parent
        _ = hardsurface.chamfer(child, width=0.1, segments=1)
        self.assertAlmostEqual(top_face_half_width(child), 1.0 - 0.1 / 4.0, places=5)

        squashed = cube("Squashed")
        squashed.scale = (1.0, 2.0, 1.0)
        with self.assertRaisesRegex(ValueError, "'Squashed'.*scale"):
            _ = hardsurface.chamfer(squashed, width=0.1)
        self.assertEqual(len(squashed.modifiers), 0)

    def test_report_survives_triangulation(self) -> None:
        obj = cube()
        _ = hardsurface.mid_poly(obj, width=0.1, segments=2)
        quads = hardsurface.shading_report(obj)
        tris = hardsurface.shading_report(obj, triangulate=True)
        self.assertLess(abs(tris["flat"]["p95_deg"] - quads["flat"]["p95_deg"]), 0.1)
        self.assertEqual(tris["flat"]["count"], 2 * quads["flat"]["count"])
        self.assertEqual(tris["triangles"], quads["triangles"])
        self.assertEqual([m.type for m in obj.modifiers], ['BEVEL', 'WEIGHTED_NORMAL'])  # nothing left behind

        bare = hardsurface.shading_report(cube("Bare"))  # no bevel: every face counts as flat
        self.assertEqual((bare["flat"]["count"], bare["chamfer"]["count"], bare["chamfer"]["p95_deg"]), (6, 0, None))
        self.assertLess(bare["flat"]["max_deg"], 0.1)

    def test_chamfer_refuses_bad_args(self) -> None:
        obj = cube()
        bad: list[dict[str, object]] = [
            {"edges": "EDGES"}, {"edges": {"tag": 3}}, {"width": 0.0}, {"width": math.nan}, {"segments": 0},
            {"segments": 2.5}, {"profile": 1.5}, {"angle": 0.0}, {"angle": 180.0}, {"corners": "ROUND"},
            {"clamp": 1}, {"name": "a:b"}, {"name": "x" * 33},
        ]
        for kwargs in bad:
            with self.subTest(kwargs=kwargs), self.assertRaises((ValueError, TypeError)):
                _ = hardsurface.chamfer(obj, **kwargs)  # pyright: ignore[reportArgumentType]
        self.assertEqual(len(obj.modifiers), 0)
        self.assertFalse(any(g.name.startswith("AgentEdit") for g in bpy.data.node_groups))
        name = hardsurface.chamfer(obj, name="Edge")["name"]
        with self.assertRaisesRegex(ValueError, "already"):
            _ = hardsurface.chamfer(obj, name=name)
        self.assertEqual(np.array([m.type == 'BEVEL' for m in obj.modifiers]).sum(), 1)


if __name__ == "__main__":
    unittest.main()
