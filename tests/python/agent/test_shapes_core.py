# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""shapes: loft, sweep, lathe, tube and rebuild."""

import json
import math
import tempfile
import unittest
import warnings
from pathlib import Path
from typing import Any, override

import bpy
import numpy as np
from agent import health, parts, shapes, uv

DIAMOND = [(0.1, 0.0), (0.0, 0.1), (-0.1, 0.0), (0.0, -0.1)]
VASE = [(0.3, 0.0), (0.4, 0.3), (0.25, 0.6), (0.3, 0.8)]


def ring(radius: float, z: float, count: int = 8) -> list[tuple[float, float, float]]:
    return [(radius * math.cos(2.0 * math.pi * k / count), radius * math.sin(2.0 * math.pi * k / count), z)
            for k in range(count)]


def coordinates(obj: bpy.types.Object) -> np.ndarray:
    """World positions of the object's vertices."""
    mesh: Any = obj.data
    co = np.zeros(len(mesh.vertices) * 3)
    mesh.vertices.foreach_get("co", co)
    matrix = np.array(obj.matrix_world)
    return co.reshape(-1, 3) @ matrix[:3, :3].T + matrix[:3, 3]


def sides(obj: bpy.types.Object) -> list[int]:
    """Each face's corner count."""
    mesh: Any = obj.data
    return [len(p.vertices) for p in mesh.polygons]


def report(obj: bpy.types.Object) -> dict[str, Any]:
    return health.report(obj, self_intersections=False)


class ShapesCoreTest(unittest.TestCase):
    @override
    def setUp(self) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)

    def test_loft_quads_and_uv_density(self) -> None:
        sections = [ring(0.5, 0.0), ring(0.7, 0.6), ring(0.5, 1.2)]
        obj = shapes.loft(sections, cap=None)
        self.assertIn(obj.name, bpy.context.collection.objects)
        self.assertEqual(sides(obj), [4] * 16)
        mesh: Any = obj.data
        self.assertEqual(mesh.uv_layers.active.name, "UVMap")
        # Straight UV strips: every side face is an upright rectangle in UV (no shear).
        layer = mesh.uv_layers["UVMap"].data
        for polygon in mesh.polygons:
            corners = np.array([layer[k].uv[:] for k in polygon.loop_indices])
            self.assertEqual((len(np.unique(corners[:, 0].round(9))), len(np.unique(corners[:, 1].round(9)))), (2, 2))
        self.assertEqual(report(obj)["uv"]["flipped_faces"], 0)
        # Alike sections: each face's UV area matches its world area (metres), so density is even.
        even = shapes.loft([ring(0.5, 0.0), ring(0.5, 0.6), ring(0.5, 1.2)], cap=None)
        layer = even.data.uv_layers["UVMap"].data  # pyright: ignore[reportAttributeAccessIssue, reportOptionalMemberAccess]
        ratios = []
        for polygon in even.data.polygons:  # pyright: ignore[reportAttributeAccessIssue, reportOptionalMemberAccess]
            corners = np.array([layer[k].uv[:] for k in polygon.loop_indices])
            area = 0.5 * abs(float(np.dot(corners[:, 0], np.roll(corners[:, 1], -1))
                                   - np.dot(corners[:, 1], np.roll(corners[:, 0], -1))))
            ratios.append(math.sqrt(area / polygon.area))
        self.assertLess(float(np.std(ratios) / np.mean(ratios)), 0.02)
        self.assertAlmostEqual(float(np.mean(ratios)), 1.0, delta=0.02)
        record = json.loads(obj["agent_shape"])
        self.assertEqual(record["builder"], "loft")
        self.assertEqual(len(record["args"]["sections"]), 3)

        capped = shapes.loft(sections, cap="NGON", uv_scale=2.0)
        self.assertEqual(sorted(sides(capped)), [4] * 16 + [8, 8])
        density = uv.texel_density(capped, 1024)
        self.assertLess(density["stdev"] / density["mean"], 0.02)
        self.assertAlmostEqual(density["mean"], 2048.0, delta=2048.0 * 0.03)
        found = report(capped)
        self.assertEqual((found["boundary_edges"], found["non_manifold_edges"], found["uv"]["flipped_faces"]),
                         (0, 0, 0))
        self.assertEqual(sides(shapes.loft(sections, cap="QUAD")), [4] * (16 + 8))
        self.assertEqual(sorted(sides(shapes.loft(sections, cap="FAN"))), [3] * 16 + [4] * 16)
        # Seams: one down the side where the rings wrap, and round both caps.
        seams = [e for e in capped.data.edges if e.use_seam]  # pyright: ignore[reportAttributeAccessIssue, reportOptionalMemberAccess]
        self.assertEqual(len(seams), 2 + 16)
        # A square loft's corners are sharp; a round one's sides are not.
        square = [[(1.0, 1.0, z), (-1.0, 1.0, z), (-1.0, -1.0, z), (1.0, -1.0, z)] for z in (0.0, 1.0)]
        sharp = [e for e in shapes.loft(square, cap=None).data.edges if e.use_edge_sharp]  # pyright: ignore[reportAttributeAccessIssue, reportOptionalMemberAccess]
        self.assertEqual(len(sharp), 4)
        # 16-point rings turn 22.5 degrees a point, under smooth_angle: no sharp edges.
        round_loft = shapes.loft([ring(0.5, 0.0, 16), ring(0.5, 1.0, 16)], cap=None)
        self.assertEqual([e for e in round_loft.data.edges if e.use_edge_sharp], [])  # pyright: ignore[reportAttributeAccessIssue, reportOptionalMemberAccess]

    def test_sweep_rmf_no_flip(self) -> None:
        t = np.linspace(0.0, 4.0 * math.pi, 200)
        helix = np.column_stack([np.cos(t), np.sin(t), 0.15 * t])
        obj = shapes.sweep(DIAMOND, helix.tolist(), cap=None)
        rows = coordinates(obj).reshape(200, 4, 3)
        normals = rows[:, 1] - helix
        normals /= np.linalg.norm(normals, axis=1)[:, None]
        self.assertGreater(float(np.einsum("ij,ij->i", normals[1:], normals[:-1]).min()), 0.95)

        s = np.linspace(0.0, 2.0 * math.pi, 60)
        curve = np.column_stack([s, np.sin(s), np.zeros_like(s)])
        level = shapes.sweep(DIAMOND, curve.tolist(), up=(0.0, 0.0, 1.0), cap=None)
        ys = coordinates(level).reshape(60, 4, 3)[:, 1] - curve
        angles = np.degrees(np.arccos(np.clip(ys[:, 2] / np.linalg.norm(ys, axis=1), -1.0, 1.0)))
        self.assertLess(float(angles.max()), 1.0)

        # A closed path joins up: the ring's last section meets its first without a twist.
        # (A trefoil knot: its frames come back turned, which the sweep spreads along it.)
        around = np.linspace(0.0, 2.0 * math.pi, 120, endpoint=False)
        loop = np.column_stack([np.sin(around) + 2.0 * np.sin(2.0 * around),
                                np.cos(around) - 2.0 * np.cos(2.0 * around), -np.sin(3.0 * around)])
        torus = shapes.sweep(DIAMOND, loop.tolist(), closed_path=True)
        found = report(torus)
        self.assertEqual((found["boundary_edges"], found["non_manifold_edges"]), (0, 0))
        self.assertEqual(sides(torus), [4] * 480)
        rows = coordinates(torus).reshape(120, 4, 3)
        normals = rows[:, 1] - loop
        normals /= np.linalg.norm(normals, axis=1)[:, None]
        self.assertGreater(float(np.einsum("ij,ij->i", normals, np.roll(normals, -1, axis=0)).min()), 0.95)

    def test_sweep_mitres_corners(self) -> None:
        square = [(0.1, 0.1), (-0.1, 0.1), (-0.1, -0.1), (0.1, -0.1)]
        bend = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 1.0, 0.0)]
        obj = shapes.sweep(square, bend, up=(0.0, 0.0, 1.0), cap=None)
        corner = coordinates(obj).reshape(3, 4, 3)[1]
        # The corner's section lies on the bisector, stretched across it by 1/cos(45 degrees).
        across = np.abs((corner - np.array(bend[1])) @ (np.array([1.0, -1.0, 0.0]) / math.sqrt(2.0)))
        np.testing.assert_allclose(across, 0.1 * math.sqrt(2.0), atol=1e-6)
        np.testing.assert_allclose(np.abs(corner[:, 2]), 0.1, atol=1e-6)

    def test_sweep_along_curve_object(self) -> None:
        data = bpy.data.curves.new("Path", 'CURVE')
        spline = data.splines.new('POLY')
        spline.points.add(2)
        for point, co in zip(spline.points, [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (2.0, 1.0, 0.0)], strict=True):
            point.co = (*co, 1.0)
        path = bpy.data.objects.new("Path", data)
        bpy.context.scene.collection.objects.link(path)
        path.location = (0.0, 0.0, 1.0)
        bpy.context.view_layer.update()
        obj = shapes.sweep(DIAMOND, path, cap=None)
        self.assertAlmostEqual(float(coordinates(obj)[:, 2].mean()), 1.0, places=6)
        self.assertEqual(json.loads(obj["agent_shape"])["args"]["path"], {"object": "Path"})
        # Rebuilding follows the curve where it is now.
        path.location = (0.0, 0.0, 3.0)
        bpy.context.view_layer.update()
        shapes.rebuild(obj, twist=90.0)
        self.assertAlmostEqual(float(coordinates(obj)[:, 2].mean()), 3.0, places=6)

    def test_curve_moved_without_update(self) -> None:
        """A curve (or its parent) moved in the same script is read where it is now."""
        data = bpy.data.curves.new("Path", 'CURVE')
        spline = data.splines.new('POLY')
        spline.points.add(2)
        for point, co in zip(spline.points, [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (2.0, 1.0, 0.0)], strict=True):
            point.co = (*co, 1.0)
        rig = bpy.data.objects.new("Rig", None)
        path = bpy.data.objects.new("Path", data)
        for obj in (rig, path):
            bpy.context.scene.collection.objects.link(obj)
        path.parent = rig
        bpy.context.view_layer.update()
        rig.location = (0.0, 0.0, 2.0)
        path.location = (0.0, 0.0, 1.0)  # no view_layer.update() here
        swept = shapes.sweep(DIAMOND, path, cap=None)
        self.assertAlmostEqual(float(coordinates(swept)[:, 2].mean()), 3.0, places=6)

    def test_repeated_closing_point(self) -> None:
        """A closed outline that repeats its first point is the same outline."""
        square = [(0.1, 0.1), (-0.1, 0.1), (-0.1, -0.1), (0.1, -0.1)]
        line = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (2.0, 0.5, 0.0)]
        plain = shapes.sweep(square, line)
        repeated = shapes.sweep([*square, square[0]], line)
        self.assertEqual(len(coordinates(repeated)), len(coordinates(plain)))
        self.assertEqual(report(repeated)["degenerate_faces"], 0)
        sections = [ring(0.5, 0.0), ring(0.6, 1.0)]
        self.assertEqual(sides(shapes.loft([[*s, s[0]] for s in sections])), sides(shapes.loft(sections)))
        self.assertEqual(sides(shapes.loft(np.array(sections))), sides(shapes.loft(sections)))  # an array of sections

    def test_values_for_a_repeated_closing_point(self) -> None:
        """A closed path that repeats its first point last may give that point a value too: the first one's."""
        loop = ring(1.0, 0.0, 6)
        sizes = [0.1, 0.2, 0.1, 0.2, 0.1, 0.2]
        given = shapes.tube([*loop, loop[0]], [*sizes, sizes[0]], sides=8, closed_path=True)
        plain = shapes.tube(loop, sizes, sides=8, closed_path=True)
        np.testing.assert_allclose(coordinates(given), coordinates(plain), atol=1e-6)
        swept = shapes.sweep(DIAMOND, [*loop, loop[0]], closed_path=True, scale=[*sizes, sizes[0]])
        self.assertEqual(len(coordinates(swept)), 6 * 4)
        objects = len(bpy.data.objects)
        with self.assertRaisesRegex(ValueError, r"radius\[6\].*radius\[0\]"):  # a different value is a mistake
            shapes.tube([*loop, loop[0]], [*sizes, 0.3], closed_path=True)
        with self.assertRaisesRegex(ValueError, "radius has 8 values"):
            shapes.tube([*loop, loop[0]], [*sizes, 0.1, 0.1], closed_path=True)
        with self.assertRaisesRegex(ValueError, "radius has 7 values"):  # an open path has no closing point
            shapes.tube(loop, [*sizes, sizes[0]])
        self.assertEqual(len(bpy.data.objects), objects)

    def test_numpy_scalars_count_as_numbers(self) -> None:
        """numpy integers and float32s (an array's items, sums of them) pass where Python numbers do."""
        obj = shapes.lathe(VASE, segments=np.int64(8), angle=np.float32(360.0))
        self.assertEqual(json.loads(obj["agent_shape"])["args"]["segments"], 8)
        path = [(0.0, 0.0, 0.0), (0.0, 0.0, 1.0)]
        tube = shapes.tube(path, np.float32(0.25), sides=np.int32(6), cap=None)
        np.testing.assert_allclose(np.linalg.norm(coordinates(tube)[:, :2], axis=1), 0.25, atol=1e-6)
        args = json.loads(tube["agent_shape"])["args"]
        self.assertEqual((args["radius"], args["sides"]), (0.25, 6))
        tapered = shapes.tube(path, np.array([0.1, 0.2], dtype=np.float32), sides=6, cap=None)
        np.testing.assert_allclose(np.linalg.norm(coordinates(tapered)[:, :2], axis=1), [0.1] * 6 + [0.2] * 6,
                                   atol=1e-6)
        objects = len(bpy.data.objects)
        for value in (np.float64(8.0), np.bool_(True)):  # not whole numbers
            with self.subTest(value=value), self.assertRaisesRegex(TypeError, "segments"):
                shapes.lathe(VASE, segments=value)
        with self.assertRaisesRegex(TypeError, "angle"):
            shapes.lathe(VASE, angle=np.bool_(True))
        self.assertEqual(len(bpy.data.objects), objects)

    def test_a_failed_link_leaves_nothing_behind(self) -> None:
        """A builder whose object cannot go in the active collection (a linked one) leaves no object or mesh."""
        with tempfile.TemporaryDirectory() as folder:
            library = str(Path(folder) / "library.blend")
            made = bpy.data.collections.new("Linked")
            bpy.data.libraries.write(library, {made})
            bpy.data.collections.remove(made)
            libraries: Any = bpy.data.libraries  # The type stubs give `load` no context-manager type.
            with libraries.load(library, link=True) as (_, into):
                into.collections = ["Linked"]
            linked: Any = into.collections[0]
            bpy.context.scene.collection.children.link(linked)
            view_layer = bpy.context.view_layer
            view_layer.active_layer_collection = view_layer.layer_collection.children[linked.name]
            counts = (len(bpy.data.objects), len(bpy.data.meshes))
            with self.assertRaisesRegex(RuntimeError, "linked"):
                shapes.loft([ring(0.5, 0.0), ring(0.5, 1.0)])
            self.assertEqual((len(bpy.data.objects), len(bpy.data.meshes)), counts)

    def test_lathe_watertight(self) -> None:
        vase = shapes.lathe(VASE)
        found = report(vase)
        self.assertEqual((found["boundary_edges"], found["non_manifold_edges"], found["uv"]["flipped_faces"]),
                         (0, 0, 0))
        self.assertEqual(sorted(sides(vase)), [3] * 64 + [4] * 96)
        half = shapes.lathe(VASE, angle=180.0)
        self.assertGreater(report(half)["boundary_edges"], 0)
        self.assertEqual(sides(half), [4] * 96)
        # Points on the axis close it without caps; the axis may be any of X, Y and Z.
        bowl = shapes.lathe([(0.0, 0.0), (0.3, 0.1), (0.3, 0.5), (0.0, 0.6)], segments=16, axis="X")
        found = report(bowl)
        self.assertEqual((found["boundary_edges"], found["non_manifold_edges"], found["uv"]["flipped_faces"]),
                         (0, 0, 0))
        self.assertEqual(sorted(sides(bowl)), [3] * 32 + [4] * 16)
        co = coordinates(bowl)
        self.assertAlmostEqual(float(co[:, 0].max()), 0.6, places=6)
        self.assertAlmostEqual(float(np.linalg.norm(co[:, 1:], axis=1).max()), 0.3, places=6)
        # Face normals point out of the solid.
        mesh: Any = vase.data
        centre = coordinates(vase).mean(axis=0)
        outward = [float(np.dot(np.array(p.normal), np.array(p.center) - centre)) > 0.0 for p in mesh.polygons]
        self.assertGreater(sum(outward) / len(outward), 0.95)

    def test_faces_point_out_whatever_the_input_order(self) -> None:
        cases = {
            "loft": shapes.loft([ring(0.5, 0.0)[::-1], ring(0.7, 0.6)[::-1], ring(0.5, 1.2)[::-1]]),
            "loft down": shapes.loft([ring(0.5, 1.2), ring(0.7, 0.6), ring(0.5, 0.0)]),
            "lathe": shapes.lathe(VASE[::-1]),
            "half lathe": shapes.lathe(VASE[::-1], angle=180.0),
            "sweep": shapes.sweep(DIAMOND[::-1], [(0.0, 0.0, 0.0), (0.0, 0.0, 1.0), (0.5, 0.0, 2.0)]),
            "open tube": shapes.tube([(0.0, 0.0, 0.0), (0.0, 0.0, 1.0)], 0.2, cap=None),
        }
        for label, obj in cases.items():
            with self.subTest(label):
                mesh: Any = obj.data
                co = coordinates(obj)
                if label in ("half lathe", "open tube"):  # open: facing away from the Z axis
                    out = [float(np.dot(np.array(p.normal)[:2], np.array(p.center)[:2])) > 0.0 for p in mesh.polygons]
                    self.assertGreater(sum(out) / len(out), 0.9)
                else:  # closed: wound so the volume they enclose is positive
                    volume = sum(float(np.dot(co[p.vertices[0]], np.cross(co[p.vertices[k]], co[p.vertices[k + 1]])))
                                 for p in mesh.polygons for k in range(1, len(p.vertices) - 1))
                    self.assertGreater(volume, 0.0)
                self.assertEqual(report(obj)["uv"]["flipped_faces"], 0)

    def test_tube_radius_profile(self) -> None:
        path = [(0.0, 0.0, 0.0), (0.0, 0.0, 1.0), (0.0, 0.0, 2.0)]
        obj = shapes.tube(path, [0.1, 0.2, 0.3], sides=8, cap=None)
        rows = coordinates(obj).reshape(3, 8, 3)
        np.testing.assert_allclose(np.linalg.norm(rows[:, :, :2], axis=2), [[0.1] * 8, [0.2] * 8, [0.3] * 8],
                                   atol=1e-6)
        self.assertEqual(sides(obj), [4] * 16)
        capped = shapes.tube(path, 0.1, sides=8)
        found = report(capped)
        self.assertEqual((found["boundary_edges"], found["non_manifold_edges"], found["uv"]["flipped_faces"]),
                         (0, 0, 0))
        self.assertEqual(sorted(sides(capped)), [3] * 16 + [4] * 16)
        ring_tube = shapes.tube(ring(1.0, 0.0, 24), 0.1, closed_path=True)
        found = report(ring_tube)
        self.assertEqual((found["boundary_edges"], found["non_manifold_edges"]), (0, 0))

    def test_rebuild_keeps_materials_and_modifiers(self) -> None:
        obj = shapes.tube([(0.0, 0.0, 0.0), (1.0, 0.0, 0.0)], 0.1)
        mesh: Any = obj.data
        material = bpy.data.materials.new("Metal")
        mesh.materials.append(material)
        obj.modifiers.new("Bevel", 'BEVEL')
        obj.location = (1.0, 2.0, 3.0)
        obj.vertex_groups.new(name="Grip")
        mesh_name, objects = mesh.name, len(bpy.data.objects)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            same = shapes.rebuild(obj, radius=0.2)
        self.assertIs(same, obj)
        self.assertTrue(any("Grip" in str(w.message) for w in caught))
        # The user's groups go; the part's (``agent.parts``) is stamped anew.
        self.assertEqual([g.name for g in obj.vertex_groups], [f"{parts.GROUP_PREFIX}tube"])
        self.assertEqual([m.name for m in obj.data.materials], ["Metal"])  # pyright: ignore[reportAttributeAccessIssue, reportOptionalMemberAccess]
        self.assertEqual([(m.name, m.type) for m in obj.modifiers], [("Bevel", 'BEVEL')])
        self.assertEqual(obj.location[:], (1.0, 2.0, 3.0))
        self.assertEqual((obj.data.name, len(bpy.data.objects)), (mesh_name, objects))  # pyright: ignore[reportOptionalMemberAccess]
        bpy.context.view_layer.update()
        local = coordinates(obj) - np.array([1.0, 2.0, 3.0])
        self.assertAlmostEqual(float(np.linalg.norm(local[:, 1:], axis=1).max()), 0.2, places=6)
        self.assertEqual(json.loads(obj["agent_shape"])["args"]["radius"], 0.2)
        with self.assertRaisesRegex(ValueError, "colour"):
            shapes.rebuild(obj, colour=1)
        plain = bpy.data.objects.new("Plain", bpy.data.meshes.new("Plain"))
        with self.assertRaisesRegex(ValueError, "agent_shape"):
            shapes.rebuild(plain)

    def test_inputs_rejected(self) -> None:
        objects = len(bpy.data.objects)
        cases: list[tuple[type[Exception], str, Any]] = [
            (ValueError, "8, 6", lambda: shapes.loft([ring(0.5, 0.0), ring(0.5, 1.0, 6)])),
            (ValueError, "sections", lambda: shapes.loft([ring(0.5, 0.0)])),
            (ValueError, "path", lambda: shapes.sweep(DIAMOND, [(0.0, 0.0, 0.0)])),
            (ValueError, "path", lambda: shapes.tube([(0.0, 0.0, 0.0)], 0.1)),
            (ValueError, "same place", lambda: shapes.tube([(0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (1.0, 0.0, 0.0)], 0.1)),
            (ValueError, "cap", lambda: shapes.loft([ring(0.5, 0.0), ring(0.5, 1.0)], cap="ROUND")),
            (ValueError, "radius", lambda: shapes.tube([(0.0, 0.0, 0.0), (1.0, 0.0, 0.0)], 0.0)),
            (ValueError, "radius", lambda: shapes.tube([(0.0, 0.0, 0.0), (1.0, 0.0, 0.0)], [0.1, 0.2, 0.3])),
            (ValueError, "profile", lambda: shapes.lathe([(-0.1, 0.0), (0.2, 1.0)])),
            (ValueError, "angle", lambda: shapes.lathe(VASE, angle=0.0)),
            (ValueError, "angle", lambda: shapes.lathe(VASE, angle=10**400)),  # past the float range
            (ValueError, "axis", lambda: shapes.lathe(VASE, axis="W")),
            (TypeError, "segments", lambda: shapes.lathe(VASE, segments=8.5)),
            (TypeError, "path", lambda: shapes.sweep(DIAMOND, "path")),
            (ValueError, "up", lambda: shapes.sweep(DIAMOND, [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0)], up=(0.0, 0.0, 0.0))),
        ]
        for error, words, call in cases:
            with self.subTest(words=words), self.assertRaisesRegex(error, words):
                call()
        self.assertEqual(len(bpy.data.objects), objects)
        self.assertTrue(set(shapes.BUILDERS).issuperset({"loft", "sweep", "lathe", "tube"}))


if __name__ == "__main__":
    unittest.main()
