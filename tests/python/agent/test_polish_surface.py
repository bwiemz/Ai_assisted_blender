# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""Surface and topology polish operators (agent.polish.surface)."""

import math
import unittest
from typing import Any, cast, override

import bmesh
import bpy
import numpy as np
import numpy.typing as npt
from agent import health, modstack, normals, parts, polish, uv
from mathutils import Matrix, Vector

Floats = npt.NDArray[np.float64]
Ints = npt.NDArray[np.int64]
Corners = list[tuple[tuple[float, ...], ...]]
Geom = list[bmesh.types.BMVert | bmesh.types.BMEdge | bmesh.types.BMFace]

#: Custom normals are stored compressed: they read back a little off what was set (degrees).
STORED = 0.5
MASKS = ("mask_curvature", "mask_cavity", "mask_ao")
SURFACE = ("bevel_hard_edges", "transfer_normal_cage", "recalc_weighted_normals", "fix_normals", "weld_seams",
           "fill_holes", "place_seams", "bake_masks", "clean_part_topology")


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


def co_of(obj: bpy.types.Object) -> Floats:
    mesh = mesh_of(obj)
    co = np.zeros(len(mesh.vertices) * 3)
    mesh.vertices.foreach_get("co", co)
    return co.reshape(-1, 3)


def ints(collection: Any, prop: str, count: int) -> Ints:
    found = np.zeros(count, dtype=np.int64)
    collection.foreach_get(prop, found)
    return found


def corner_verts(mesh: bpy.types.Mesh) -> Ints:
    return ints(mesh.loops, "vertex_index", len(mesh.loops))


def corner_faces(mesh: bpy.types.Mesh) -> Ints:
    return np.repeat(np.arange(len(mesh.polygons)), ints(mesh.polygons, "loop_total", len(mesh.polygons)))


def corner_normals(mesh: bpy.types.Mesh) -> Floats:
    found = np.zeros(len(mesh.loops) * 3)
    mesh.corner_normals.foreach_get("vector", found)
    return found.reshape(-1, 3)


def uvs_of(mesh: bpy.types.Mesh) -> Floats:
    layer = mesh.uv_layers.active
    assert layer is not None
    found = np.zeros(len(mesh.loops) * 2)
    layer.uv.foreach_get("vector", found)
    return found.reshape(-1, 2)


def angles(a: Floats, b: Floats) -> Floats:
    a = a / np.linalg.norm(a, axis=1)[:, None]
    b = b / np.linalg.norm(b, axis=1)[:, None]
    return np.degrees(np.arccos(np.clip((a * b).sum(axis=1), -1.0, 1.0)))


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


def faces_in(mesh: bpy.types.Mesh, obj: bpy.types.Object, part: str) -> Corners:
    """The faces of ``part`` in ``mesh`` (``obj``'s, or one evaluated from it) as sorted corner positions."""
    ids = np.zeros(len(mesh.polygons), dtype=np.int64)
    cast(Any, mesh.attributes[parts.PART_ATTRIBUTE]).data.foreach_get("value", ids)
    wanted = next(k for k, name in parts.names(obj).items() if name == part)
    co = np.zeros(len(mesh.vertices) * 3)
    mesh.vertices.foreach_get("co", co)
    corners = np.round(co.reshape(-1, 3)[corner_verts(mesh)], 5).tolist()
    sizes = ints(mesh.polygons, "loop_total", len(mesh.polygons))
    starts = np.r_[0, np.cumsum(sizes)[:-1]].tolist()
    found: Corners = [tuple(sorted(tuple(c) for c in corners[start:start + size]))
                      for start, size, part in zip(starts, sizes.tolist(), ids.tolist(), strict=True) if part == wanted]
    return sorted(found)


def evaluated_faces_in(obj: bpy.types.Object, part: str) -> Corners:
    held = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    mesh = held.to_mesh()
    assert mesh is not None
    try:
        return faces_in(mesh, obj, part)
    finally:
        held.to_mesh_clear()


def open_edges(obj: bpy.types.Object) -> tuple[int, int, int]:
    found = health.report(obj, evaluated=False, check_uv=False, self_intersections=False)
    return int(found["boundary_edges"]), int(found["non_manifold_edges"]), int(found["inconsistent_winding_edges"])


def part_corners(obj: bpy.types.Object, part: str) -> npt.NDArray[np.bool_]:
    inside = np.zeros(len(mesh_of(obj).polygons), dtype=np.bool_)
    inside[parts.faces_of(obj, part)] = True
    return inside[corner_faces(mesh_of(obj))]


def broken_lid(name: str = "Broken") -> bpy.types.Object:
    """
    ``lidded_box`` with three faults in its lid: the seam between lid and box split (the lid's
    border vertices doubled, its copies 3e-5 off), a slit of two edges in its top, and a hole
    where one top face was.
    """
    obj = lidded_box(name)
    mesh = mesh_of(obj)
    bm = bmesh.new()
    bm.from_mesh(mesh)
    layer = bm.faces.layers.int[parts.PART_ATTRIBUTE]
    lid = next(k for k, part in parts.names(obj).items() if part == "lid")
    ring = [e for e in bm.edges if len({f[layer] for f in e.link_faces}) == 2]
    _ = bmesh.ops.split_edges(bm, edges=ring)
    for vert in bm.verts:
        if abs(vert.co.z - 0.25) < 1e-6 and all(f[layer] == lid for f in vert.link_faces):
            vert.co.x += 3e-5
    slit = [e for e in bm.edges if all(abs(v.co.x + 0.25) < 1e-6 and abs(v.co.z - 0.5) < 1e-6
                                       and abs(v.co.y) < 0.25 + 1e-6 for v in e.verts)]
    assert len(slit) == 2
    _ = bmesh.ops.split_edges(bm, edges=slit)
    hole: Geom = [f for f in bm.faces if (f.calc_center_median() - Vector((0.125, 0.125, 0.5))).length < 1e-6]
    assert len(hole) == 1
    _ = bmesh.ops.delete(bm, geom=hole, context='FACES_ONLY')
    bm.to_mesh(mesh)
    bm.free()
    return obj


def recessed_box() -> bpy.types.Object:
    """
    A unit cube cut 5 times along each edge, the middle four faces of its top sunk 0.2 into a
    square recess: its upper half (with the recess) ``top``, the rest ``box``.
    """
    bm = bmesh.new()
    _ = bmesh.ops.create_cube(bm, size=1.0)
    _ = bmesh.ops.subdivide_edges(bm, edges=bm.edges[:], cuts=5, use_grid_fill=True)
    middle: Geom = [f for f in bm.faces if abs(f.calc_center_median().z - 0.5) < 1e-6
              and max(abs(f.calc_center_median().x), abs(f.calc_center_median().y)) < 1.0 / 6.0]
    assert len(middle) == 4
    made = bmesh.ops.extrude_face_region(bm, geom=middle)
    moved = [g for g in made["geom"] if isinstance(g, bmesh.types.BMVert)]
    _ = bmesh.ops.translate(bm, vec=(0.0, 0.0, -0.2), verts=moved)
    _ = bmesh.ops.delete(bm, geom=middle, context='FACES_ONLY')  # the extrusion keeps the originals
    obj = link("Recessed", bm)
    _ = parts.assign(obj, ["top" if z > 0.0 else "box" for z in centres(obj)[:, 2]])
    return obj


def tube_by_wall() -> bpy.types.Object:
    """
    A capped tube along X (radius 0.25, length 2 in 8 rings, ``tube``) beside a wall on its -Y
    side (a box 0.05 away, ``wall``), both unwrapped and packed into the lower left quarter of
    the UV square. The tube alone would be slit along its lower +Y side, in plain view.
    """
    bm = bmesh.new()
    _ = bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=16, radius1=0.25, radius2=0.25, depth=2.0,
                              matrix=Matrix.Rotation(math.pi / 2.0, 4, 'Y'))
    long = [e for e in bm.edges if abs((e.verts[0].co - e.verts[1].co).x) > 1.9]
    _ = bmesh.ops.subdivide_edges(bm, edges=long, cuts=7)
    made = bmesh.ops.create_cube(bm, size=1.0)
    _ = bmesh.ops.scale(bm, vec=(2.4, 0.2, 1.2), verts=made["verts"])
    _ = bmesh.ops.translate(bm, vec=(0.0, -0.4, 0.0), verts=made["verts"])
    obj = link("TubeByWall", bm)
    # By place: bmesh reuses the slots of faces it deleted, so creation order is not face order.
    _ = parts.assign(obj, ["tube" if y > -0.27 else "wall" for y in centres(obj)[:, 1]])
    assert len(parts.faces_of(obj, "tube")) == 16 * 8 + 2
    _ = uv.auto_seams(obj)
    _ = uv.pack([obj])
    mesh = mesh_of(obj)
    quarter = uvs_of(mesh) * 0.5
    cast(Any, mesh.uv_layers.active).uv.foreach_set("vector", quarter.ravel())
    return obj


def edge_keys(obj: bpy.types.Object) -> list[tuple[tuple[float, ...], ...]]:
    """Each edge of ``obj``'s mesh as its two ends' rounded positions, sorted."""
    mesh = mesh_of(obj)
    ends = ints(mesh.edges, "vertices", len(mesh.edges) * 2).reshape(-1, 2)
    co = np.round(co_of(obj), 5)
    return [tuple(sorted((tuple(co[a].tolist()), tuple(co[b].tolist())))) for a, b in ends.tolist()]


def seams_of(obj: bpy.types.Object) -> npt.NDArray[np.bool_]:
    mesh = mesh_of(obj)
    found = np.zeros(len(mesh.edges), dtype=np.bool_)
    mesh.edges.foreach_get("use_seam", found)
    return found


def density(obj: bpy.types.Object, part: str) -> float:
    """sqrt(UV area / world area) over the islands holding only ``part``'s faces."""
    faces = set(parts.faces_of(obj, part).tolist())
    picked = [island for island in uv.islands(obj) if set(island.faces.tolist()) <= faces]
    return math.sqrt(sum(i.uv_area for i in picked) / sum(i.area_3d for i in picked))


def mask_values(obj: bpy.types.Object, name: str) -> Floats:
    attribute = mesh_of(obj).attributes[name]
    assert attribute.domain == 'POINT' and attribute.data_type == 'FLOAT'
    data = cast(Any, attribute).data
    found = np.zeros(len(data))
    data.foreach_get("value", found)
    return found


class PolishSurfaceTest(unittest.TestCase):
    @override
    def setUp(self) -> None:
        _ = bpy.ops.wm.read_factory_settings(use_empty=True)

    def test_registry_count(self) -> None:
        """Task 142's nine shape operators, these nine and the two of ``polish.sides`` make 20 geometry
        operators, each bounded."""
        geometry = sorted(name for name, op in polish.OPERATORS.items() if op.domain == "GEOMETRY")
        self.assertEqual(len(geometry), 20)
        for name in SURFACE:
            self.assertIn(name, geometry)
        for name in geometry:
            operator = polish.OPERATORS[name]
            with self.subTest(operator=name):
                self.assertTrue(operator.defects)
                for param in operator.params:
                    if param.choices:
                        self.assertIn(param.default, param.choices)
                    else:
                        self.assertLess(param.low, param.high)
                        self.assertTrue(param.low <= cast(float, param.default) <= param.high)
        cage = {p.name: p for p in polish.OPERATORS["transfer_normal_cage"].params}
        self.assertEqual(cage["proxy"].choices, ("ELLIPSOID", "SPHERE", "CYLINDER"))
        clean = {p.name for p in polish.OPERATORS["clean_part_topology"].params}
        union = {p.name for op in ("weld_seams", "fill_holes", "fix_normals", "place_seams", "bake_masks")
                 for p in polish.OPERATORS[op].params}
        self.assertEqual(clean, union)

    def test_bevel_part_only(self) -> None:
        """
        bevel_hard_edges chamfers the lid's own hard edges (its top rim; not those reaching its
        border with the box), leaving every face of the box as it was; a second call replaces the
        first chamfer instead of stacking another.
        """
        box = lidded_box()
        box_faces = faces_in(mesh_of(box), box, "box")
        lid_faces = len(faces_in(mesh_of(box), box, "lid"))
        result = polish.apply(box, "bevel_hard_edges", "lid", angle=40.0, width=0.03, segments=2)
        self.assertEqual(result["params"], {"angle": 40.0, "width": 0.03, "segments": 2})
        self.assertEqual(evaluated_faces_in(box, "box"), box_faces)
        chamfered = len(evaluated_faces_in(box, "lid"))
        self.assertGreater(chamfered, lid_faces)
        self.assertEqual(faces_in(mesh_of(box), box, "box"), box_faces)  # the base mesh is untouched
        bevels = [m for m in box.modifiers if m.type == 'BEVEL']
        self.assertEqual(len(bevels), 1)
        # The width is a share of the lid's size (1 m): the rim's chamfer faces are 0.03 deep.
        rim = [f for f in evaluated_faces_in(box, "lid") if all(c[2] > 0.5 - 0.031 for c in f)
               and not all(abs(c[2] - 0.5) < 1e-5 for c in f)]
        self.assertTrue(rim)
        _ = polish.apply(box, "bevel_hard_edges", "lid", angle=40.0, width=0.01, segments=1)
        self.assertEqual(len([m for m in box.modifiers if m.type == 'BEVEL']), 1)
        self.assertEqual(len([e for e in modstack.edits(box) if e["op"] == "TAG"]), 1)
        self.assertLess(len(evaluated_faces_in(box, "lid")), chamfered)
        self.assertEqual(evaluated_faces_in(box, "box"), box_faces)

    def test_weighted_normals_part_only(self) -> None:
        """
        recalc_weighted_normals sets the lid's own corners from face-weighted normals (its flat
        top shades flat again after a sphere proxy bent it), and every corner of the box keeps the
        custom normal it had.
        """
        box = lidded_box()
        mesh = mesh_of(box)
        mesh.shade_smooth()  # a flat face shows no custom normal
        _ = normals.from_proxy(box, "SPHERE", center=(0.0, 0.0, 0.0))
        before = corner_normals(mesh)
        _ = polish.apply(box, "recalc_weighted_normals", "lid", weight=50, threshold=0.01)
        after = corner_normals(mesh)
        outside = ~part_corners(box, "lid")
        self.assertLess(float(angles(after[outside], before[outside]).max()), STORED)
        co = co_of(box)[corner_verts(mesh)]
        top = (np.abs(co[:, 2] - 0.5) < 1e-6) & (np.abs(co[:, :2]).max(axis=1) < 0.5 - 1e-6)
        self.assertGreater(int(top.sum()), 0)
        self.assertLess(float(angles(after[top], np.tile([0.0, 0.0, 1.0], (int(top.sum()), 1))).max()), STORED)
        self.assertGreater(float(angles(before[top], after[top]).max()), 5.0)  # it did turn them

    def test_fix_normals_turns_part_outward(self) -> None:
        """fix_normals turns the lid's inside-out faces outward, consistent with the box; the box is unchanged."""
        box = lidded_box()
        mesh = mesh_of(box)
        bm = bmesh.new()
        bm.from_mesh(mesh)
        flipped = [f for f in bm.faces if abs(f.calc_center_median().z) > 0.45]  # the lid's top, the box's bottom
        _ = bmesh.ops.reverse_faces(bm, faces=flipped)
        bm.to_mesh(mesh)
        bm.free()
        wrong = open_edges(box)[2]
        self.assertGreater(wrong, 0)
        box_faces = faces_in(mesh, box, "box")
        bottom = centres(box)[:, 2] < -0.45

        def outward() -> npt.NDArray[np.bool_]:
            found = np.zeros(len(mesh.polygons) * 3)
            mesh.polygons.foreach_get("normal", found)
            return (found.reshape(-1, 3) * centres(box)).sum(axis=1) > 0.0

        _ = polish.apply(box, "fix_normals", "lid")
        self.assertTrue(bool(outward()[~bottom].all()))
        self.assertFalse(bool(outward()[bottom].any()))  # the box's own faces stay as they were
        self.assertEqual(open_edges(box)[:2], (0, 0))
        self.assertLess(open_edges(box)[2], wrong)
        self.assertEqual(faces_in(mesh, box, "box"), box_faces)
        with self.assertRaises(ValueError) as caught:  # nothing left to turn
            _ = polish.apply(box, "fix_normals", "lid")
        self.assertIn("fix_normals", str(caught.exception))

    def test_fix_normals_turns_custom_normals(self) -> None:
        """
        Faces fix_normals turns keep custom normals on their outer side: ones set while the faces
        were inside out (pointing in) turn with them, ones pointing out already stay out.
        """
        for outward in (False, True):
            with self.subTest(outward=outward):
                _ = bpy.ops.wm.read_factory_settings(use_empty=True)
                box = lidded_box()
                mesh = mesh_of(box)
                mesh.shade_smooth()
                bm = bmesh.new()
                bm.from_mesh(mesh)
                _ = bmesh.ops.reverse_faces(bm, faces=[f for f in bm.faces if f.calc_center_median().z > 0.45])
                bm.to_mesh(mesh)
                bm.free()
                if outward:
                    _ = normals.from_proxy(box, "SPHERE", center=(0.0, 0.0, 0.0))
                else:  # each corner its face's own normal: inward on the turned top
                    found = np.zeros(len(mesh.polygons) * 3)
                    mesh.polygons.foreach_get("normal", found)
                    mesh.normals_split_custom_set(found.reshape(-1, 3)[corner_faces(mesh)].tolist())
                top = centres(box)[corner_faces(mesh), 2] > 0.45
                self.assertEqual(bool((corner_normals(mesh)[top, 2] > 0.0).all()), outward)
                _ = polish.apply(box, "fix_normals", "lid")
                top = centres(box)[corner_faces(mesh), 2] > 0.45
                self.assertGreater(float(corner_normals(mesh)[top, 2].min()), 0.5)

    def test_weld_moves_no_vertex_past_distance(self) -> None:
        """
        Three corners in a row 8e-5 apart, welded at 1e-4: two merge, the third (1.6e-4 from the
        first) stays; no corner moves further than the distance.
        """
        bm = bmesh.new()
        quads = (((-1.0, -1.0), (0.0, -1.0), (0.0, 0.0), (-1.0, 0.0)),
                 ((8e-5, 0.0), (1.0, 0.0), (1.0, 1.0), (8e-5, 1.0)),
                 ((1.6e-4, -1.0), (0.9, -1.0), (0.9, 0.0), (1.6e-4, 0.0)),
                 ((5.0, 5.0), (6.0, 5.0), (6.0, 6.0), (5.0, 6.0)))
        for quad in quads:
            _ = bm.faces.new([bm.verts.new((x, y, 0.0)) for x, y in quad])
        obj = link("Chain", bm)
        _ = parts.assign(obj, ["lid", "lid", "lid", "base"])
        mesh = mesh_of(obj)
        before = co_of(obj)[corner_verts(mesh)]
        _ = polish.apply(obj, "weld_seams", "lid", distance=1e-4)
        self.assertEqual(len(mesh.vertices), 15)  # one merge
        moved = np.linalg.norm(co_of(obj)[corner_verts(mesh)] - before, axis=1)
        self.assertLessEqual(float(moved.max()), 1e-4 + 1e-9)

    def test_shading_keeps_a_parts_own_hard_edges(self) -> None:
        """
        A flat-shaded box, all one part, keeps its square edges: its sides shade as flat as they were. Its gentle
        ones go smooth.
        """
        for op in ("recalc_weighted_normals", "transfer_normal_cage"):
            with self.subTest(op=op):
                _ = bpy.ops.wm.read_factory_settings(use_empty=True)
                box = grid_cube("Box", 3)
                mesh = mesh_of(box)
                middle = int(np.argmin(np.linalg.norm(co_of(box) - [0.0, 0.0, 0.5], axis=1)))
                mesh.vertices[middle].co.z += 0.03  # a gentle rise in the top: under 7 degrees
                mesh.update()
                _ = parts.assign(box, ["box"] * len(mesh.polygons))
                square = np.array([sum(abs(abs(c) - 0.5) < 1e-6 for c in each) for each in co_of(box)]) >= 2
                _ = polish.apply(box, op, "box")
                sharp = np.zeros(len(mesh.edges), dtype=np.bool_)
                cast(Any, mesh.attributes["sharp_edge"]).data.foreach_get("value", sharp)
                ends = ints(mesh.edges, "vertices", len(mesh.edges) * 2).reshape(-1, 2)
                np.testing.assert_array_equal(sharp, square[ends].all(axis=1))
                self.assertFalse(any(face.use_smooth is False for face in mesh.polygons))
                if op == "recalc_weighted_normals":
                    sides = np.abs(centres(box)[corner_faces(mesh)][:, :2]).max(axis=1) > 0.5 - 1e-6
                    flat = np.zeros((len(mesh.polygons), 3))
                    mesh.polygons.foreach_get("normal", flat.ravel())
                    self.assertLess(float(angles(corner_normals(mesh)[sides], flat[corner_faces(mesh)][sides]).max()), STORED)

    def test_shading_keeps_other_parts_automatic(self) -> None:
        """
        On a mesh without custom normals, the shading operators leave the other parts' normals
        automatic: moving one of the box's vertices afterwards turns its normals as it would
        on a box never polished.
        """
        for op, params in (("recalc_weighted_normals", {}), ("transfer_normal_cage", {})):
            with self.subTest(op=op):
                _ = bpy.ops.wm.read_factory_settings(use_empty=True)
                polished, plain = lidded_box("Polished"), lidded_box("Plain")
                for obj in (polished, plain):
                    mesh_of(obj).shade_smooth()
                _ = polish.apply(polished, op, "lid", **params)
                polished = bpy.data.objects["Polished"]
                vertex = int(np.argmin(np.linalg.norm(co_of(plain) - [0.5, 0.0, -0.25], axis=1)))
                for obj in (polished, plain):
                    mesh = mesh_of(obj)
                    mesh.vertices[vertex].co.x += 0.2
                    mesh.update()
                at = corner_verts(mesh_of(plain)) == vertex
                self.assertGreater(int(at.sum()), 0)
                self.assertLess(float(angles(corner_normals(mesh_of(polished))[at],
                                             corner_normals(mesh_of(plain))[at]).max()), STORED)

    def test_fill_and_weld(self) -> None:
        """
        A lid split from its box, slit and holed: weld_seams closes the split and the slit (moving
        only the lid's own vertices onto the box's), fill_holes closes the hole, and the box keeps
        every face; clean_part_topology does it all in one call, and unwraps and bakes masks too.
        """
        broken = broken_lid()
        mesh = mesh_of(broken)
        boundary = open_edges(broken)[0]
        self.assertEqual(boundary, 32 + 4 + 4)  # the split seam both sides, the slit both sides, the hole
        box_faces = faces_in(mesh, broken, "box")
        box_index = parts.faces_of(broken, "box").copy()
        _ = polish.apply(broken, "weld_seams", "lid", distance=1e-4)
        self.assertEqual(open_edges(broken), (4, 0, 0))
        _ = polish.apply(broken, "fill_holes", "lid", max_sides=4)
        self.assertEqual(open_edges(broken), (0, 0, 0))
        self.assertEqual(faces_in(mesh, broken, "box"), box_faces)
        np.testing.assert_array_equal(parts.faces_of(broken, "box"), box_index)
        # The lid's group holds every vertex its faces use again, the welded border included.
        group = broken.vertex_groups["part:lid"].index
        used = np.unique(corner_verts(mesh)[part_corners(broken, "lid")])
        for vertex in used.tolist():
            weights = {g.group: g.weight for g in mesh.vertices[vertex].groups}
            self.assertEqual(weights.get(group), 1.0, vertex)
        with self.assertRaises(ValueError):  # nothing left to weld
            _ = polish.apply(broken, "weld_seams", "lid", distance=1e-4)
        with self.assertRaises(ValueError):  # nor to fill
            _ = polish.apply(broken, "fill_holes", "lid")

        again = broken_lid("Again")
        box_faces = faces_in(mesh_of(again), again, "box")
        _ = polish.apply(again, "clean_part_topology", "lid", distance=1e-4, max_sides=4)
        self.assertEqual(open_edges(again), (0, 0, 0))
        self.assertEqual(faces_in(mesh_of(again), again, "box"), box_faces)
        for name in MASKS:
            self.assertIn(name, mesh_of(again).attributes)
        self.assertTrue(seams_of(again).any())

    def test_place_seams_hidden(self) -> None:
        """
        place_seams cuts the tube's seams where the wall beside it hides them: where its seams and
        those uv.auto_seams cuts on the tube alone differ, its are less seen on the whole model.
        The wall's UVs stay as they were, and the tube's islands land beside them at the wall's
        texel density.
        """
        obj = tube_by_wall()
        mesh = mesh_of(obj)
        tube = part_corners(obj, "tube")
        wall_uvs = uvs_of(mesh)[~tube].copy()
        wall_density = density(obj, "wall")

        bm = bmesh.new()
        bm.from_mesh(mesh)
        tube_faces = set(parts.faces_of(obj, "tube").tolist())
        _ = bmesh.ops.delete(bm, geom=[f for f in bm.faces if f.index not in tube_faces], context='FACES')
        alone = link("TubeAlone", bm)
        _ = uv.auto_seams(alone)
        keys = {key: i for i, key in enumerate(edge_keys(obj))}
        default = [keys[key] for key, cut in zip(edge_keys(alone), seams_of(alone), strict=True) if cut]
        self.assertTrue(default)
        bpy.data.objects.remove(alone)

        _ = polish.apply(obj, "place_seams", "tube")
        seen = uv.visibility(obj)
        placed = np.flatnonzero(seams_of(obj) & np.isin(np.arange(len(mesh.edges)), self._tube_edges(obj)))
        self.assertTrue(len(placed))
        ours, theirs = np.setdiff1d(placed, default), np.setdiff1d(default, placed)  # both cut the caps off
        self.assertTrue(len(ours) and len(theirs))
        self.assertLess(float(seen[ours].mean()), 0.1)
        self.assertGreater(float(seen[theirs].mean()), 0.3)

        np.testing.assert_allclose(uvs_of(mesh)[~tube], wall_uvs, atol=1e-6)
        self.assertEqual(uv.overlaps(obj)["overlapping_faces"], 0)
        tube_uvs = uvs_of(mesh)[tube]
        self.assertGreaterEqual(float(tube_uvs.min()), 0.0)
        self.assertLessEqual(float(tube_uvs.max()), 1.0)
        # The tube's texel density is the wall's, or at least half of it where room ran short.
        tube_density = density(obj, "tube")
        self.assertGreaterEqual(tube_density, 0.5 * wall_density)
        self.assertLessEqual(tube_density, 1.01 * wall_density)

    def _tube_edges(self, obj: bpy.types.Object) -> Ints:
        mesh = mesh_of(obj)
        edges = ints(mesh.loops, "edge_index", len(mesh.loops))
        return np.unique(edges[part_corners(obj, "tube")])

    def test_place_seams_makes_room(self) -> None:
        """
        With no free room in the UV square place_seams refuses, changing nothing, whether or not
        a material draws an image through the UVs: it never moves another part's islands (D34).
        clean_part_topology still runs there, leaving the part's seams and UVs as they were.
        """
        obj = tube_by_wall()
        mesh = mesh_of(obj)
        full = uvs_of(mesh)
        square = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
        for k, face in enumerate(parts.faces_of(obj, "wall").tolist()):  # each wall face an island over it all
            start = mesh.polygons[face].loop_start
            full[start:start + 4] = square * 0.99 + 0.001 * k
        cast(Any, mesh.uv_layers.active).uv.foreach_set("vector", full.ravel())
        seams = seams_of(obj).copy()
        material = bpy.data.materials.new("Painted")
        material.use_nodes = True
        tree = material.node_tree
        assert tree is not None
        image = tree.nodes.new("ShaderNodeTexImage")
        cast(Any, image).image = bpy.data.images.new("Paint", 8, 8)
        mesh.materials.append(material)
        for painted in (True, False):
            with self.subTest(painted=painted):
                if not painted:
                    mesh_of(bpy.data.objects["TubeByWall"]).materials.clear()
                with self.assertRaisesRegex(ValueError, "no free room"):
                    _ = polish.apply(bpy.data.objects["TubeByWall"], "place_seams", "tube")
                obj = bpy.data.objects["TubeByWall"]
                np.testing.assert_allclose(uvs_of(mesh_of(obj)), full, atol=1e-6)
                np.testing.assert_array_equal(seams_of(obj), seams)
        _ = polish.apply(obj, "clean_part_topology", "tube")
        obj = bpy.data.objects["TubeByWall"]
        np.testing.assert_allclose(uvs_of(mesh_of(obj)), full, atol=1e-6)
        np.testing.assert_array_equal(seams_of(obj), seams)
        for name in MASKS:
            self.assertIn(name, mesh_of(obj).attributes)

    def test_bake_masks_ranges(self) -> None:
        """
        bake_masks writes mask_curvature (0.5 flat, above on convex edges), mask_cavity (high in a
        recess) and mask_ao (1 open), each 0..1; with the masks there already, only the part's
        vertices are written again.
        """
        obj = recessed_box()
        _ = polish.apply(obj, "bake_masks", "top", ao_samples=32)
        values = {name: mask_values(obj, name) for name in MASKS}
        for name, found in values.items():
            self.assertGreaterEqual(float(found.min()), 0.0, name)
            self.assertLessEqual(float(found.max()), 1.0, name)
        x, y, z = co_of(obj).T
        ring = np.maximum(np.abs(x), np.abs(y))
        corners = (np.abs(z - 0.3) < 1e-5) & (np.abs(np.abs(x) - 1 / 6) < 1e-5) & (np.abs(np.abs(y) - 1 / 6) < 1e-5)
        floor = (np.abs(z - 0.3) < 1e-5) & (ring < 1e-5)
        flat = (np.abs(z - 0.5) < 1e-5) & (np.abs(ring - 1 / 3) < 1e-5)
        rim = (np.abs(z - 0.5) < 1e-5) & (np.abs(ring - 0.5) < 1e-5)
        self.assertEqual((int(corners.sum()), int(floor.sum()), int(flat.sum())), (4, 1, 16))
        self.assertGreater(float(values["mask_cavity"][corners].min()), 0.8)
        self.assertLess(float(values["mask_cavity"][flat].max()), 0.05)
        self.assertLess(float(values["mask_curvature"][corners].max()), 0.2)
        self.assertGreater(float(values["mask_curvature"][rim].min()), 0.8)
        np.testing.assert_allclose(values["mask_curvature"][flat], 0.5, atol=0.05)
        self.assertLess(float(values["mask_ao"][floor].max()), float(values["mask_ao"][flat].min()) - 0.3)
        # The box's own vertices were written too, the first time (the masks were missing).
        side = ~parts.mask(obj, "top", domain="POINT") & (np.abs(np.abs(x) - 0.5) < 1e-5) & (np.abs(y) < 0.3) & (z < -0.1) & (z > -0.4)
        self.assertGreater(int(side.sum()), 0)
        np.testing.assert_allclose(values["mask_curvature"][side], 0.5, atol=0.05)
        np.testing.assert_allclose(values["mask_ao"][side], 1.0)

        mesh = mesh_of(obj)
        for name in MASKS:
            cast(Any, mesh.attributes[name]).data.foreach_set("value", np.full(len(mesh.vertices), 0.25))
        _ = polish.apply(obj, "bake_masks", "top", ao_samples=8)
        top = parts.mask(obj, "top", domain="POINT")
        for name in MASKS:
            found = mask_values(obj, name)
            np.testing.assert_array_equal(found[~top], 0.25)
            self.assertFalse(bool(np.all(found[top] == 0.25)), name)

    def test_surface_ops_part_only(self) -> None:
        """
        Each surface operator that changes the lid leaves the box's faces, custom normals and UVs
        as they were.
        """
        for op, params in (("bevel_hard_edges", {}), ("transfer_normal_cage", {"proxy": "CYLINDER"}),
                           ("transfer_normal_cage", {}), ("recalc_weighted_normals", {}), ("place_seams", {}),
                           ("bake_masks", {"ao_samples": 8})):
            with self.subTest(op=op, params=params):
                _ = bpy.ops.wm.read_factory_settings(use_empty=True)
                box = lidded_box()
                mesh = mesh_of(box)
                _ = uv.auto_seams(box)
                _ = uv.pack([box])
                cast(Any, mesh.uv_layers.active).uv.foreach_set("vector", (uvs_of(mesh) * 0.5).ravel())
                mesh.shade_smooth()
                _ = normals.from_proxy(box, "SPHERE", center=(0.0, 0.0, 0.0))
                outside = ~part_corners(box, "lid")
                faces, bent, uvs = faces_in(mesh, box, "box"), corner_normals(mesh)[outside], uvs_of(mesh)[outside]
                _ = polish.apply(box, op, "lid", **params)
                self.assertEqual(evaluated_faces_in(box, "box"), faces)
                self.assertLess(float(angles(corner_normals(mesh)[outside], bent).max()), STORED)
                np.testing.assert_allclose(uvs_of(mesh)[outside], uvs, atol=1e-6)

    def test_surface_param_bounds(self) -> None:
        """Out-of-bounds and unknown parameters are refused by name, changing nothing."""
        box = lidded_box()
        cases: list[tuple[str, dict[str, Any], str]] = [
            ("bevel_hard_edges", {"angle": 10.0}, "angle"),
            ("bevel_hard_edges", {"segments": 4}, "segments"),
            ("transfer_normal_cage", {"proxy": "CUBE"}, "proxy"),
            ("recalc_weighted_normals", {"weight": 0}, "weight"),
            ("weld_seams", {"distance": 0.1}, "distance"),
            ("fill_holes", {"max_sides": 2}, "max_sides"),
            ("place_seams", {"hide": True}, "hide"),
            ("bake_masks", {"ao_samples": 4}, "ao_samples"),
            ("clean_part_topology", {"angle": 30.0}, "angle"),
        ]
        for op, params, named in cases:
            with self.subTest(op=op, params=params), self.assertRaises((TypeError, ValueError)) as caught:
                _ = polish.apply(box, op, "lid", **params)
            self.assertIn(named, str(caught.exception))
        self.assertEqual(len(box.modifiers), 0)


if __name__ == "__main__":
    unittest.main(argv=[__file__])
