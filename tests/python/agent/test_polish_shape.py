# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""Geometry polish operators (agent.polish): the framework, the masks and the shape operators."""

import math
import tracemalloc
import unittest
from collections.abc import Mapping
from typing import Any, cast, override
from unittest import mock

import bmesh
import bpy
import numpy as np
import numpy.typing as npt
from agent import checkpoint, defects, health, parts, polish
from agent.polish import _masks

Floats = npt.NDArray[np.float64]


def link(name: str, bm: bmesh.types.BMesh) -> bpy.types.Object:
    mesh = bpy.data.meshes.new(name)
    try:
        bm.to_mesh(mesh)
    finally:
        bm.free()
    obj = bpy.data.objects.new(name, mesh)
    scene = bpy.context.scene
    assert scene is not None
    scene.collection.objects.link(obj)
    return obj


def mesh_of(obj: bpy.types.Object) -> bpy.types.Mesh:
    mesh = obj.data
    assert isinstance(mesh, bpy.types.Mesh)
    return mesh


def centres(obj: bpy.types.Object) -> Floats:
    mesh = mesh_of(obj)
    found = np.zeros(len(mesh.polygons) * 3)
    mesh.polygons.foreach_get("center", found)
    return found.reshape(-1, 3)


def grid_cube(name: str, cuts: int) -> bpy.types.Object:
    """A unit cube centred on the origin, each edge cut ``cuts`` times (grid-filled faces)."""
    bm = bmesh.new()
    _ = bmesh.ops.create_cube(bm, size=1.0)
    _ = bmesh.ops.subdivide_edges(bm, edges=bm.edges[:], cuts=cuts, use_grid_fill=True)
    return link(name, bm)


def lidded_box(name: str = "Box") -> bpy.types.Object:
    """A cube cut 3 times along each edge: its top and the top row of its sides ``lid``, the rest ``box``."""
    obj = grid_cube(name, 3)
    _ = parts.assign(obj, ["lid" if z > 0.25 else "box" for z in centres(obj)[:, 2]])
    return obj


def co_of(obj: bpy.types.Object) -> Floats:
    mesh = mesh_of(obj)
    co = np.zeros(len(mesh.vertices) * 3)
    mesh.vertices.foreach_get("co", co)
    return co.reshape(-1, 3)


def evaluated(obj: bpy.types.Object) -> Floats:
    """Each vertex's position in the evaluated mesh (after shape keys and modifiers)."""
    held = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    mesh = held.to_mesh()
    assert mesh is not None
    try:
        co = np.zeros(len(mesh.vertices) * 3)
        mesh.vertices.foreach_get("co", co)
    finally:
        held.to_mesh_clear()
    return co.reshape(-1, 3)


def face_state(obj: bpy.types.Object, faces: npt.NDArray[np.int64]) -> bytes:
    """The bytes of ``faces``' corner positions."""
    mesh = mesh_of(obj)
    starts = np.zeros(len(mesh.polygons), np.int64)
    mesh.polygons.foreach_get("loop_start", starts)
    sizes = np.zeros(len(mesh.polygons), np.int64)
    mesh.polygons.foreach_get("loop_total", sizes)
    verts = np.zeros(len(mesh.loops), np.int64)
    mesh.loops.foreach_get("vertex_index", verts)
    rows = np.concatenate([np.arange(int(starts[f]), int(starts[f] + sizes[f])) for f in faces])
    return co_of(obj)[verts[rows]].tobytes()


def whole_state(obj: bpy.types.Object) -> bytes:
    """Every vertex position, every face's corners and every attribute's values, as bytes."""
    mesh = mesh_of(obj)
    found = [co_of(obj).tobytes(), face_state(obj, np.arange(len(mesh.polygons), dtype=np.int64))]
    for attribute in sorted(mesh.attributes, key=lambda a: a.name):
        if attribute.name.startswith(".") or attribute.data_type not in ('FLOAT', 'INT', 'BOOLEAN'):
            continue
        data = cast(Any, attribute).data
        values = np.zeros(len(data), dtype=np.float64)
        data.foreach_get("value", values)
        found.append(attribute.name.encode() + values.tobytes())
    return b"".join(found)


def part_vertices(obj: bpy.types.Object, part: str) -> npt.NDArray[np.bool_]:
    return parts.mask(obj, part, domain="POINT")


def shared(obj: bpy.types.Object, part: str) -> npt.NDArray[np.int64]:
    """The vertices of ``part`` that other parts' faces use too: its seam."""
    ours = part_vertices(obj, part)
    others = np.zeros(len(ours), dtype=np.bool_)
    for name in parts.names(obj).values():
        if name != part:
            others |= part_vertices(obj, name)
    return np.flatnonzero(ours & others)


def open_edges(obj: bpy.types.Object) -> tuple[int, int]:
    found = health.report(obj, evaluated=False, check_uv=False, self_intersections=False)
    return int(found["boundary_edges"]), int(found["non_manifold_edges"])


class PolishShapeTest(unittest.TestCase):
    @override
    def setUp(self) -> None:
        _ = bpy.ops.wm.read_factory_settings(use_empty=True)

    def test_op_refuses_unknown_part(self) -> None:
        """
        An unknown part, an unknown operator, a mesh without parts and one whose part table
        disagrees with its ``agent_part`` attribute are refused by name, changing nothing.
        """
        box = lidded_box()
        before = whole_state(box)
        with self.assertRaises(ValueError) as caught:
            _ = polish.apply(box, "part_scale", "nope", factor=1.1)
        self.assertIn("part 'nope'", str(caught.exception))
        self.assertIn("lid", str(caught.exception))  # its parts are listed
        with self.assertRaises(ValueError) as caught:
            _ = polish.apply(box, "part_scael", "lid")
        self.assertIn("op", str(caught.exception))
        self.assertIn("part_scale", str(caught.exception))  # the near miss is suggested
        with self.assertRaises(TypeError):
            _ = polish.apply(box, cast(Any, 3), "lid")
        self.assertEqual(whole_state(box), before)
        bare = grid_cube("Bare", 1)
        with self.assertRaises(ValueError) as caught:
            _ = polish.apply(bare, "part_scale", "lid")
        self.assertIn("agent_part", str(caught.exception))
        self.assertIn("parts.auto", str(caught.exception))  # what to do about it
        ids = np.zeros(len(mesh_of(box).polygons), dtype=np.int32)
        attribute = cast(Any, mesh_of(box).attributes[parts.PART_ATTRIBUTE])
        attribute.data.foreach_get("value", ids)
        ids[0] = 99  # an id the table does not name
        attribute.data.foreach_set("value", ids)
        with self.assertRaises(ValueError) as caught:
            _ = polish.apply(box, "part_scale", "lid")
        self.assertIn("agent_part", str(caught.exception))
        with self.assertRaises(TypeError):
            _ = polish.apply(cast(Any, "Box"), "part_scale", "lid")

    def test_op_param_bounds(self) -> None:
        """A parameter out of its bounds, of the wrong type, or unknown is refused by name."""
        box = lidded_box()
        before = whole_state(box)
        cases: list[tuple[str, dict[str, Any], str]] = [
            ("part_scale", {"factor": 2}, "factor"),
            ("part_scale", {"axis": "W"}, "axis"),
            ("part_translate", {"dw": 0.1}, "dw"),
            ("smooth_lumps", {"iterations": 2.5}, "iterations"),
            ("inflate", {"amount": math.nan}, "amount"),
            ("part_rotate", {"rx": 16.0}, "rx"),
            ("symmetrize_part", {"tolerance": 0.5}, "tolerance"),
            ("adjust_proportion_lattice", {"scale_z": "big"}, "scale_z"),
        ]
        for op, params, named in cases:
            with self.subTest(op=op, params=params), self.assertRaises((TypeError, ValueError)) as caught:
                _ = polish.apply(box, op, "lid", **params)
            self.assertIn(named, str(caught.exception))
        self.assertEqual(whole_state(box), before)
        for name, operator in polish.OPERATORS.items():
            with self.subTest(operator=name):
                self.assertEqual(operator.name, name)
                self.assertTrue(operator.defects)
                for param in operator.params:
                    if param.choices:
                        self.assertIn(param.default, param.choices)
                    else:
                        self.assertLess(param.low, param.high)
                        self.assertTrue(param.low <= cast(float, param.default) <= param.high)

    def test_lattice_scales_part_only(self) -> None:
        """The lattice scales the part's own vertices; every face of the other part is byte-identical."""
        box = lidded_box()
        others = parts.faces_of(box, "box")
        kept = face_state(box, others)
        top = np.flatnonzero(part_vertices(box, "lid") & (co_of(box)[:, 2] > 0.5 - 1e-6))
        width = np.ptp(co_of(box)[top, 0])
        found = polish.apply(box, "adjust_proportion_lattice", "lid", scale_x=1.2)
        self.assertEqual(face_state(box, others), kept)
        self.assertAlmostEqual(float(np.ptp(co_of(box)[top, 0])), 1.2 * width, places=6)
        self.assertEqual(found["op"], "adjust_proportion_lattice")
        self.assertEqual(found["part"], "lid")
        self.assertEqual(found["params"], {"scale_x": 1.2, "scale_y": 1.0, "scale_z": 1.0, "taper": 0.0, "bulge": 0.0})
        self.assertGreater(found["changed_faces"], 0)
        self.assertLessEqual(found["changed_faces"], len(parts.faces_of(box, "lid")))
        self.assertEqual(found["health_after"]["non_manifold_edges"], found["health_before"]["non_manifold_edges"])
        self.assertEqual(checkpoint.list(), [])

    def test_shape_keys_move_with_the_basis(self) -> None:
        """On a mesh with shape keys the basis moves and every key keeps what it adds."""
        box = lidded_box()
        _ = box.shape_key_add(name="Basis")
        smile = box.shape_key_add(name="Smile")
        lifted = int(np.flatnonzero(part_vertices(box, "lid") & (co_of(box)[:, 2] > 0.5 - 1e-6))[0])
        cast(bpy.types.ShapeKeyPoint, cast(object, smile.data[lifted])).co.z += 0.1
        smile.value = 1.0
        keys = mesh_of(box).shape_keys
        assert keys is not None

        def offsets() -> Floats:
            found = []
            for block in keys.key_blocks:
                co = np.zeros(len(block.data) * 3)
                block.data.foreach_get("co", co)
                found.append(co.reshape(-1, 3))
            return np.stack(found) - found[0]

        held, start = offsets(), evaluated(box)
        _ = polish.apply(box, "part_translate", "lid", dz=0.1)
        moved = evaluated(box) - start
        self.assertAlmostEqual(float(moved[lifted, 2]), 0.1, places=5)  # the lid's size is 1
        np.testing.assert_allclose(offsets(), held, atol=1e-6)

    def test_smooth_lumps_reduces_noise(self) -> None:
        """Smoothing a lumpy dome halves its curvature's variance at least; the base is untouched."""
        bm = bmesh.new()
        _ = bmesh.ops.create_icosphere(bm, subdivisions=5, radius=1.0)
        ball = link("Ball", bm)
        _ = parts.assign(ball, ["dome" if z > 0.0 else "base" for z in centres(ball)[:, 2]])
        base = parts.faces_of(ball, "base")
        _ = defects.inject(ball, "lumpy", part="dome", strength=1.0, seed=3)
        kept = face_state(ball, base)
        inner = np.flatnonzero(part_vertices(ball, "dome") & (co_of(ball)[:, 2] > 0.3))
        lumpy = float(np.var(_masks.curvature(ball)[inner]))
        _ = polish.apply(ball, "smooth_lumps", "dome", iterations=10, strength=1.0, curvature_max=1.0)
        smooth = float(np.var(_masks.curvature(ball)[inner]))
        self.assertLessEqual(smooth, 0.5 * lumpy, (smooth, lumpy))
        self.assertEqual(face_state(ball, base), kept)

    def test_sharpen_creases_restores_edges(self) -> None:
        """
        A melted cube's edges are sharp again: the bend at each vertex of its 12 edges is back
        within 10 degrees of 90, and those edges are marked sharp and creased. A patch of
        another part on its bottom face keeps every face as it was.
        """
        cube = grid_cube("Cube", 9)
        middle = centres(cube)
        patch = (middle[:, 2] < -0.5 + 1e-6) & (np.abs(middle[:, 0]) < 0.15) & (np.abs(middle[:, 1]) < 0.15)
        _ = parts.assign(cube, ["patch" if inside else "cube" for inside in patch])
        edge_verts = np.flatnonzero(_masks.dihedral(cube) > 89.0)
        self.assertEqual(len(edge_verts), 12 * 9 + 8)
        _ = defects.inject(cube, "melted_edges", part="cube", strength=1.0)
        self.assertLess(float(_masks.dihedral(cube)[edge_verts].max()), 80.0)  # the melt was real
        kept = face_state(cube, parts.faces_of(cube, "patch"))
        _ = polish.apply(cube, "sharpen_creases", "cube", angle=30.0, crease=1.0)
        bends = _masks.dihedral(cube)[edge_verts]
        self.assertLessEqual(float(np.abs(bends - 90.0).max()), 10.0, bends)
        self.assertEqual(face_state(cube, parts.faces_of(cube, "patch")), kept)
        mesh = mesh_of(cube)
        sharp = np.zeros(len(mesh.edges), dtype=np.bool_)
        cast(Any, mesh.attributes["sharp_edge"]).data.foreach_get("value", sharp)
        crease = np.zeros(len(mesh.edges))
        cast(Any, mesh.attributes["crease_edge"]).data.foreach_get("value", crease)
        self.assertEqual(int(sharp.sum()), 12 * 10)
        np.testing.assert_array_equal(crease[sharp], 1.0)

    def test_failed_op_restores(self) -> None:
        """
        An operator that raises partway, or one that moves another part's faces, leaves the mesh
        byte-identical and leaks no checkpoint.
        """
        box = lidded_box()
        before = whole_state(box)

        def broken(obj: bpy.types.Object, region: Any, params: Mapping[str, Any]) -> None:
            _ = obj, params
            region.co[region.movable] += 0.1
            region.write()
            raise RuntimeError("forced")

        def leaky(obj: bpy.types.Object, region: Any, params: Mapping[str, Any]) -> None:
            _ = params
            region.co[:] += 0.01  # every vertex, the other part's too
            region.write()
            _ = obj

        made = {name: polish.Operator(name, ("lumpy",), (), "GEOMETRY", run)
                for name, run in (("broken", broken), ("leaky", leaky))}
        with mock.patch.dict(cast(dict[str, Any], polish.OPERATORS), made):
            with self.assertRaises(RuntimeError) as caught:
                _ = polish.apply(box, "broken", "lid")
            self.assertEqual(str(caught.exception), "forced")
            box = bpy.data.objects["Box"]  # a restore leaves changed data-blocks' references stale
            self.assertEqual(whole_state(box), before)
            with self.assertRaises(polish.PolishFailed) as failed:
                _ = polish.apply(box, "leaky", "lid")
            self.assertIn("outside", str(failed.exception))
            box = bpy.data.objects["Box"]
            self.assertEqual(whole_state(box), before)
        self.assertEqual(checkpoint.list(), [])

    def test_part_boundary_fixed(self) -> None:
        """No operator moves the vertices a part shares with another, so no seam opens."""
        cases: list[tuple[str, dict[str, Any]]] = [
            ("adjust_proportion_lattice", {"scale_x": 1.25, "scale_z": 0.8, "taper": 0.3, "bulge": 0.2}),
            ("part_translate", {"dx": 0.15, "dz": -0.15}),
            ("part_rotate", {"rx": 15.0, "rz": -15.0}),
            ("part_scale", {"factor": 0.8}),
            ("part_scale", {"factor": 1.25, "axis": "Y"}),
            ("smooth_lumps", {"iterations": 5, "strength": 1.0}),
            ("inflate", {"amount": -0.02}),
            ("relax_topology", {"iterations": 5}),
            ("symmetrize_part", {"side": "NEGATIVE"}),
        ]
        shape = {name for name, op in polish.OPERATORS.items() if op.run.__module__ == polish.shape.__name__}
        self.assertEqual({op for op, _ in cases} | {"sharpen_creases"}, shape)
        for op, params in cases:
            with self.subTest(op=op, params=params):
                _ = bpy.ops.wm.read_factory_settings(use_empty=True)
                box = lidded_box()
                seam = shared(box, "lid")
                self.assertGreater(len(seam), 0)
                held, edges = co_of(box)[seam], open_edges(box)
                others = parts.faces_of(box, "box")
                kept = face_state(box, others)
                found = polish.apply(box, op, "lid", **params)
                self.assertEqual(co_of(box)[seam].tobytes(), held.tobytes())
                self.assertEqual(open_edges(box), edges)
                self.assertEqual(face_state(box, others), kept)
                if op != "symmetrize_part":  # the box is symmetric already
                    self.assertGreater(found["changed_faces"], 0)

    def test_degenerate_face_bends_nothing(self) -> None:
        """A face with no area (its corners on one line) has no normal to bend from: the flat
        quad beside it reads 0 degrees at the edge they share, not 90 (D33)."""
        mesh = bpy.data.meshes.new("Sliver")
        mesh.from_pydata([(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 1.0, 0.0), (0.0, 1.0, 0.0), (0.5, 0.0, 0.0)], [],
                         [(0, 1, 2, 3), (1, 0, 4)])
        sliver = bpy.data.objects.new("Sliver", mesh)
        scene = bpy.context.scene
        assert scene is not None
        scene.collection.objects.link(sliver)
        self.assertEqual(len(mesh.polygons), 2)
        np.testing.assert_array_equal(_masks.dihedral(sliver), 0.0)

    def test_sharpen_creases_memory(self) -> None:
        """
        sharpen_creases on a plate of 100 studs (about 600 flat sides) needs memory for its band's
        few sides per vertex, not for every vertex times every side (D35: 563 MiB on a 23k vertex
        plate): its peak stays under 16 MiB, and each stud's 12 edges (3 segments each) are marked
        sharp. (A melt is sized to the whole plate, so it would flatten the studs.)
        """
        bm = bmesh.new()
        _ = bmesh.ops.create_grid(bm, x_segments=60, y_segments=60, size=6.0)
        for i in range(10):
            for j in range(10):
                made = bmesh.ops.create_cube(bm, size=0.3)
                verts = made["verts"]
                _ = bmesh.ops.translate(bm, verts=verts, vec=(-2.7 + 0.6 * i, -2.7 + 0.6 * j, 0.5))
                edges = list({e for v in verts for e in v.link_edges})
                _ = bmesh.ops.subdivide_edges(bm, edges=edges, cuts=2, use_grid_fill=True)
        plate = link("Studs", bm)
        _ = parts.assign(plate, ["studs"] * len(mesh_of(plate).polygons))
        tracemalloc.start()
        try:
            _ = polish.apply(plate, "sharpen_creases", "studs", angle=30.0)
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        self.assertLess(peak, 16 * 2**20, f"peak {peak / 2**20:.1f} MiB")
        mesh = mesh_of(bpy.data.objects["Studs"])
        sharp = np.zeros(len(mesh.edges), dtype=np.bool_)
        cast(Any, mesh.attributes["sharp_edge"]).data.foreach_get("value", sharp)
        self.assertEqual(int(sharp.sum()), 100 * 12 * 3)

    def test_masks_measure_known_shapes(self) -> None:
        """
        A sphere's mean curvature is 1/r; a cube's edges bend 90 degrees and its faces 0; a dent
        is a cavity and darker in ambient occlusion than the flat around it.
        """
        bm = bmesh.new()
        _ = bmesh.ops.create_icosphere(bm, subdivisions=4, radius=2.0)
        ball = link("Ball", bm)
        bend = _masks.curvature(ball)
        self.assertAlmostEqual(float(np.median(bend)), 0.5, delta=0.02)
        cube = grid_cube("Cube", 3)
        dihedral = _masks.dihedral(cube)
        self.assertEqual(int((dihedral > 89.0).sum()), 12 * 3 + 8)
        self.assertEqual(int((dihedral < 1e-6).sum()), 6 * 9)
        bm = bmesh.new()
        _ = bmesh.ops.create_grid(bm, x_segments=20, y_segments=20, size=1.0)
        dent = link("Dent", bm)
        co = co_of(dent)
        pit = np.hypot(co[:, 0], co[:, 1]) < 0.2
        co[pit, 2] -= 0.1 * (1.0 - np.hypot(co[pit, 0], co[pit, 1]) / 0.2)
        mesh_of(dent).vertices.foreach_set("co", co.ravel())
        mesh_of(dent).update()
        middle = int(np.argmin(np.hypot(co[:, 0], co[:, 1])))
        flat = int(np.argmin(np.hypot(co[:, 0] - 0.6, co[:, 1] - 0.6)))
        cavity = _masks.cavity(dent)
        self.assertGreater(float(cavity[middle]), 0.1)
        self.assertAlmostEqual(float(cavity[flat]), 0.0, places=6)
        self.assertTrue(-1.0 <= float(cavity.min()) and float(cavity.max()) <= 1.0)
        occlusion = _masks.ao(dent, samples=64, seed=0)
        self.assertEqual(occlusion.shape, (len(co),))
        self.assertTrue(0.0 <= float(occlusion.min()) and float(occlusion.max()) <= 1.0)
        self.assertLess(float(occlusion[middle]), float(occlusion[flat]))
        np.testing.assert_array_equal(occlusion, _masks.ao(dent, samples=64, seed=0))  # seeded


if __name__ == "__main__":
    _ = unittest.main()
