# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""Wrangles: ``agent.wrangle`` VEX-style snippets compiled to Geometry Nodes."""

import textwrap
import unittest
from typing import override

import bpy
import numpy as np
import numpy.typing as npt
from agent import wrangle

F64 = npt.NDArray[np.float64]


def grid(subdivisions: int = 12, size: float = 2.0) -> bpy.types.Object:
    _ = bpy.ops.mesh.primitive_grid_add(x_subdivisions=subdivisions, y_subdivisions=subdivisions, size=size)
    obj = bpy.context.active_object
    assert obj is not None
    return obj


def evaluated(obj: bpy.types.Object) -> bpy.types.Mesh:
    depsgraph = bpy.context.evaluated_depsgraph_get()
    mesh = obj.evaluated_get(depsgraph).data
    assert isinstance(mesh, bpy.types.Mesh)
    return mesh


def positions(mesh: bpy.types.Mesh) -> F64:
    co = np.empty(len(mesh.vertices) * 3, dtype=np.float32)
    mesh.vertices.foreach_get("co", co)
    return co.reshape(-1, 3).astype(np.float64)


def attribute(mesh: bpy.types.Mesh, name: str) -> tuple[F64, str]:
    """An attribute's values (N, or N x 3 for vectors) and its domain."""
    found = next((a for a in mesh.attributes if a.name == name), None)
    assert found is not None, f"no attribute {name!r}"
    count = {"POINT": len(mesh.vertices), "FACE": len(mesh.polygons), "EDGE": len(mesh.edges),
             "CORNER": len(mesh.loops)}[found.domain]
    if isinstance(found, bpy.types.FloatVectorAttribute):
        values = np.empty(count * 3, dtype=np.float32)
        found.data.foreach_get("vector", values)
        return values.reshape(-1, 3).astype(np.float64), found.domain
    if isinstance(found, bpy.types.IntAttribute):
        ints = np.empty(count, dtype=np.int32)
        found.data.foreach_get("value", ints)
        return ints.astype(np.float64), found.domain
    if isinstance(found, bpy.types.BoolAttribute):
        flags = np.empty(count, dtype=bool)
        found.data.foreach_get("value", flags)
        return flags.astype(np.float64), found.domain
    assert isinstance(found, bpy.types.FloatAttribute), type(found)
    floats = np.empty(count, dtype=np.float32)
    found.data.foreach_get("value", floats)
    return floats.astype(np.float64), found.domain


class WrangleTest(unittest.TestCase):
    @override
    def setUp(self) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)

    def test_wave(self) -> None:
        obj = grid()
        before = positions(evaluated(obj))
        modifier = wrangle.add_wrangle(obj, "@P.z += sin(@P.x * 3.0) * 0.1")
        self.assertIsInstance(modifier, bpy.types.NodesModifier)
        after = positions(evaluated(obj))
        expected = before.copy()
        expected[:, 2] += np.sin(before[:, 0] * 3.0) * 0.1
        np.testing.assert_allclose(after, expected, atol=1e-5)
        group = modifier.node_group
        assert group is not None
        self.assertEqual(list(group["agent_wrangle"]["writes"]), ["P"])
        # The source mesh is untouched: the wrangle is a live modifier.
        np.testing.assert_allclose(positions(mesh_of(obj)), before)

    def test_attribute_write_and_branch(self) -> None:
        obj = grid()
        co = positions(evaluated(obj))
        _ = wrangle.add_wrangle(obj, textwrap.dedent("""
            // a VEX-style comment
            if @P.x > 0:
                f@mask = 1
            elif @P.y > 0.5:    # Python comments work too
                f@mask = 0.5;
            else:
                f@mask = 0.25
            side = 1 if @P.x > 0 else -1
            v@rest = @P * side
            i@id = @ptnum * 2
            b@high = @P.y > 0 and not @P.x > 0
            """))
        mesh = evaluated(obj)
        mask, domain = attribute(mesh, "mask")
        self.assertEqual(domain, "POINT")
        np.testing.assert_allclose(mask, np.where(co[:, 0] > 0, 1.0, np.where(co[:, 1] > 0.5, 0.5, 0.25)), atol=1e-6)
        rest, _ = attribute(mesh, "rest")
        np.testing.assert_allclose(rest, co * np.where(co[:, 0] > 0, 1.0, -1.0)[:, None], atol=1e-6)
        ids, _ = attribute(mesh, "id")
        np.testing.assert_array_equal(ids, np.arange(len(co)) * 2)
        high, _ = attribute(mesh, "high")
        np.testing.assert_array_equal(high, ((co[:, 1] > 0) & ~(co[:, 0] > 0)).astype(np.float64))

    def test_reads_before_a_write_see_the_geometry(self) -> None:
        obj = grid()
        co = positions(evaluated(obj))
        _ = wrangle.add_wrangle(obj, "f@height = @P.x * 2", name="First")
        _ = wrangle.add_wrangle(obj, textwrap.dedent("""
            @P.z = f@height     # the stored value, before this wrangle changes it
            f@height = 7.0
            f@after = f@height  # the new value
            """), name="Second")
        mesh = evaluated(obj)
        np.testing.assert_allclose(positions(mesh)[:, 2], co[:, 0] * 2, atol=1e-6)
        np.testing.assert_allclose(attribute(mesh, "height")[0], 7.0)
        np.testing.assert_allclose(attribute(mesh, "after")[0], 7.0)

    def test_functions_match_numpy(self) -> None:
        obj = grid(subdivisions=9)
        co = positions(evaluated(obj))
        x, y = co[:, 0], co[:, 1]
        smooth = np.clip(x + 0.5, 0, 1)
        cases: dict[str, tuple[str, F64]] = {
            "a": ("lerp(@P.x, @P.y, 0.25)", x + (y - x) * 0.25),
            "b": ("fit(@P.x, -1, 1, 10, 20)", 10 + (np.clip(x, -1, 1) + 1) * 5),
            "c": ("smoothstep(-0.5, 0.5, @P.x)", smooth * smooth * (3 - 2 * smooth)),
            "d": ("clamp(@P.x * 3, -1, 0.5)", np.clip(x * 3, -1, 0.5)),
            "e": ("length(@P) + distance(@P, vector(1, 0, 0))", np.hypot(x, y) + np.hypot(x - 1, y)),
            "f": ("dot(normalize(@P + vector(0, 0, 1)), vector(0, 0, 1))", 1 / np.sqrt(x * x + y * y + 1)),
            "g": ("cross(@P, vector(0, 0, 1)).x", y),
            "h": ("min(@P.x, @P.y) - max(@P.x, 0.2)", np.minimum(x, y) - np.maximum(x, 0.2)),
            "i": ("pow(abs(@P.x), 1.5) + sqrt(abs(@P.y)) + exp(@P.x) + log(2 + @P.y)",
                  np.abs(x) ** 1.5 + np.sqrt(np.abs(y)) + np.exp(x) + np.log(2 + y)),
            "j": ("floor(@P.x * 2) + ceil(@P.y * 2) + frac(@P.x * 3.3)",
                  np.floor(x * 2) + np.ceil(y * 2) + (x * 3.3 - np.floor(x * 3.3))),
            "k": ("(@P.x % 0.3) + 2 ** 3 - -@P.y / 4", np.fmod(x, 0.3) + 8 + y / 4),
            "l": ("cos(@P.x) * tan(@P.y * 0.5)", np.cos(x) * np.tan(y * 0.5)),
            "m": ("length(abs(@P - vector(0.5)))", np.sqrt((np.abs(x - 0.5)) ** 2 + (np.abs(y - 0.5)) ** 2 + 0.25)),
        }
        source = "\n".join(f"f@{key} = {expression}" for key, (expression, _) in cases.items())
        _ = wrangle.add_wrangle(obj, source)
        mesh = evaluated(obj)
        for key, (expression, expected) in cases.items():
            np.testing.assert_allclose(attribute(mesh, key)[0], expected, atol=2e-5, err_msg=expression)
        # Constants fold away: no node computes them.
        folded = wrangle.compile_wrangle("f@n = fit(0.5, 0, 1, 2, 4) + smoothstep(0, 1, 0.5) + lerp(1, 3, 0.5)\n"
                                         "v@m = cross(vector(1, 0, 0), vector(0, 1, 0)) * 2 / 4")
        self.assertEqual(sorted(n.bl_idname for n in folded.nodes),
                         ["GeometryNodeCaptureAttribute", "GeometryNodeStoreNamedAttribute",
                          "GeometryNodeStoreNamedAttribute", "NodeGroupInput", "NodeGroupOutput"])
        capture = next(n for n in folded.nodes if n.bl_idname == "GeometryNodeCaptureAttribute")
        self.assertAlmostEqual(capture.inputs["@n"].default_value, 5.5)  # pyright: ignore[reportAttributeAccessIssue]
        self.assertEqual(tuple(capture.inputs["@m"].default_value), (0.0, 0.0, 0.5))  # pyright: ignore[reportAttributeAccessIssue]
        # What would fold to infinity is left to the node, as the same expression on an attribute is.
        flat = grid(subdivisions=1)  # every z is 0
        _ = wrangle.add_wrangle(flat, "f@c = pow(0, -1)\nf@d = pow(@P.z, -1)\nf@e = 1e308 * 10")
        mesh = evaluated(flat)
        for key in ("c", "d", "e"):
            self.assertTrue(np.all(np.isposinf(attribute(mesh, key)[0])), key)

    def test_vector_components_and_noise(self) -> None:
        obj = grid(subdivisions=16, size=4.0)
        co = positions(evaluated(obj))
        _ = wrangle.add_wrangle(obj, textwrap.dedent("""
            v = @P
            v.y = v.x * 2
            v[2] += 1
            v@moved = v
            f@n = noise(@P, 2.0)
            f@r = rand(@ptnum)
            f@frame = @Frame
            """))
        mesh = evaluated(obj)
        moved, _ = attribute(mesh, "moved")
        np.testing.assert_allclose(moved, np.stack((co[:, 0], co[:, 0] * 2, co[:, 2] + 1), axis=1), atol=1e-6)
        n, _ = attribute(mesh, "n")
        self.assertTrue(np.all((n >= 0) & (n <= 1)))
        self.assertGreater(float(n.std()), 0.02)
        r, _ = attribute(mesh, "r")
        self.assertTrue(np.all((r >= 0) & (r < 1)))
        self.assertGreater(len(np.unique(r)), 0.95 * len(r))
        np.testing.assert_allclose(r, attribute(evaluated(obj), "r")[0])  # the same every evaluation
        scene = bpy.context.scene
        assert scene is not None
        scene.frame_set(17)
        np.testing.assert_allclose(attribute(evaluated(obj), "frame")[0], 17.0)

    def test_face_domain(self) -> None:
        obj = grid(subdivisions=4)
        mesh = mesh_of(obj)
        centers = np.array([p.center[:] for p in mesh.polygons])
        _ = wrangle.add_wrangle(obj, "f@cx = @P.x\ni@face = @elemnum", domain="FACE")
        result = evaluated(obj)
        cx, domain = attribute(result, "cx")
        self.assertEqual(domain, "FACE")
        np.testing.assert_allclose(cx, centers[:, 0], atol=1e-6)
        np.testing.assert_array_equal(attribute(result, "face")[0], np.arange(len(centers)))
        with self.assertRaises(wrangle.WrangleError):
            _ = wrangle.compile_wrangle("@P.z = 1", domain="FACE")
        with self.assertRaises(ValueError):
            _ = wrangle.compile_wrangle("@P.z = 1", domain="VOXEL")

    def test_chf_slider(self) -> None:
        obj = grid()
        co = positions(evaluated(obj))
        modifier = wrangle.add_wrangle(obj, '@P.z += chf("amp", 0.5) * (1 + chf("amp", 0.5)) + chf("lift")')
        group = modifier.node_group
        assert group is not None
        parameters = group["agent_wrangle"]["parameters"]
        self.assertEqual(sorted(parameters.keys()), ["amp", "lift"])
        np.testing.assert_allclose(positions(evaluated(obj))[:, 2], co[:, 2] + 0.75, atol=1e-6)
        wrangle.set_parameter(modifier, "amp", 2.0)
        wrangle.set_parameter(modifier, "lift", 0.1)
        with self.assertRaises(ValueError):
            wrangle.set_parameter(modifier, "amps", 1.0)
        np.testing.assert_allclose(positions(evaluated(obj))[:, 2], co[:, 2] + 6.1, atol=1e-6)
        interface = group.interface
        assert interface is not None
        sliders = [item for item in interface.items_tree if isinstance(item, bpy.types.NodeTreeInterfaceSocket)
                   and item.in_out == 'INPUT' and item.bl_socket_idname == 'NodeSocketFloat']
        self.assertEqual([s.name for s in sliders], ["amp", "lift"])
        with self.assertRaises(wrangle.WrangleError):
            _ = wrangle.compile_wrangle('@P.z = chf("amp", 1) + chf("amp", 2)')

    def test_errors_point_at_source(self) -> None:
        groups = len(bpy.data.node_groups)
        cases = [
            ("f@a = 1\nf@b = sine(@P.x)", 2, 7, "unknown function 'sine' (did you mean 'sin'?)"),
            ("f@a = 1\n  s@name = 1", 2, 3, "unknown attribute type 's'"),
            ("f@a = 1\nf@b = (@P.x + \nf@c = 2", 2, 7, ""),
            ("@N = vector(0, 0, 1)", 1, 1, "read-only"),
            ("f@a = @P", 1, 1, "but the value is a vector"),
            ("f@a = noise(@P, @P)", 1, 7, "expected a number, got a vector"),
            ("for i in range(3):\n    f@a = i", 1, 1, "loops are not supported"),
            ("if @P.x > 0:\n    t = 1\nf@a = t", 3, 7, "only one branch of the if at line 1"),
            ("f@a = foo + 1", 1, 7, "unknown name 'foo'"),
            ("f@a = 1\nv@a = @P", 2, 1, "used as a float and as a vector"),
            ("f@a = @P.w", 1, 7, ".x, .y and .z"),
            ("f@a = 3 & 2", 1, 7, "BitAnd operator is not supported"),
            ("f@a = 3 // 2\nf@b = sine(1)", 2, 7, "unknown function"),  # // starts a comment
            ("f@a = @ 2", 1, 7, "'@' must start"),
            ("f@a = clamp(1, 2)", 1, 7, "clamp takes 3 arguments"),
            ("sin(@P.x)", 1, 1, "drops it"),
            ("if (@P.x > 0) { f@a = 1; }", 1, 17, "blocks are indented"),
            ("i@a = 1e999", 1, 7, "not a finite number"),
            ("i@a = 1" + "0" * 400, 1, 7, "not a finite number"),  # an int past the float range
        ]
        for source, line, column, fragment in cases:
            with self.assertRaises(wrangle.WrangleError, msg=source) as caught:
                _ = wrangle.compile_wrangle(source)
            error = caught.exception
            self.assertIsInstance(error, ValueError)
            self.assertEqual((error.line, error.column), (line, column), f"{source!r}: {error}")
            self.assertIn(fragment, str(error), source)
            self.assertIn(f"line {line}, column {column}", str(error))
        # A failed compile adds nothing; neither does a wrangle on an object that cannot take one.
        self.assertEqual(len(bpy.data.node_groups), groups)
        empty = bpy.data.objects.new("Empty", None)
        with self.assertRaises(TypeError):
            _ = wrangle.add_wrangle(empty, "f@a = 1")
        self.assertEqual(len(bpy.data.node_groups), groups)
        with self.assertRaises(ValueError):
            _ = wrangle.compile_wrangle("f@a = 1\n" * 20_000)

    def test_indented_source_and_no_writes(self) -> None:
        obj = grid()
        group = wrangle.compile_wrangle("""
            a = 1
            if a > 0:
                f@one = a
            """)
        self.assertEqual(list(group["agent_wrangle"]["writes"]), ["one"])
        with self.assertRaises(wrangle.WrangleError) as caught:
            _ = wrangle.compile_wrangle("""
                f@a = 1
                f@b = nope
                """)
        self.assertEqual((caught.exception.line, caught.exception.column), (3, 23))
        modifier = wrangle.add_wrangle(obj, "x = 1  # nothing written")
        self.assertEqual(len(positions(evaluated(obj))), len(mesh_of(obj).vertices))
        assert modifier.node_group is not None
        self.assertEqual(list(modifier.node_group["agent_wrangle"]["writes"]), [])


def mesh_of(obj: bpy.types.Object) -> bpy.types.Mesh:
    mesh = obj.data
    assert isinstance(mesh, bpy.types.Mesh)
    return mesh


if __name__ == "__main__":
    unittest.main()
