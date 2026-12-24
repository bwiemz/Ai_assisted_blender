# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""Modular kits: ``agent.kit`` pieces on a grid, their checks and their assembly into rooms."""

import math
import unittest
from typing import Any, override
from unittest import mock

import bmesh
import bpy
import numpy as np
import numpy.typing as npt
from agent import kit, uv
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

Floats = npt.NDArray[np.float64]


def mesh_of(obj: bpy.types.Object) -> bpy.types.Mesh:
    assert isinstance(obj.data, bpy.types.Mesh)
    return obj.data


def local_co(obj: bpy.types.Object) -> Floats:
    mesh = mesh_of(obj)
    co = np.zeros(len(mesh.vertices) * 3)
    mesh.vertices.foreach_get("co", co)
    return co.reshape(-1, 3)


def face_vertices(mesh: bpy.types.Mesh) -> list[list[int]]:
    corners = np.zeros(len(mesh.loops), dtype=np.int64)
    starts = np.zeros(len(mesh.polygons), dtype=np.int64)
    totals = np.zeros(len(mesh.polygons), dtype=np.int64)
    mesh.loops.foreach_get("vertex_index", corners)
    mesh.polygons.foreach_get("loop_start", starts)
    mesh.polygons.foreach_get("loop_total", totals)
    return [corners[s:s + n].tolist() for s, n in zip(starts.tolist(), totals.tolist(), strict=True)]


def uv_values(mesh: bpy.types.Mesh) -> tuple[bpy.types.MeshUVLoopLayer, Floats]:
    layer = mesh.uv_layers.active
    assert layer is not None
    values = np.zeros(len(mesh.loops) * 2)
    layer.uv.foreach_get("vector", values)
    return layer, values


def bounds(obj: bpy.types.Object, matrix: Matrix) -> tuple[Floats, Floats]:
    """The world bounds of ``obj``'s vertices placed by ``matrix``."""
    m = np.array(matrix)
    world = local_co(obj) @ m[:3, :3].T + m[:3, 3]
    return world.min(axis=0), world.max(axis=0)


def codes(result: dict[str, Any]) -> set[str]:
    return {issue["code"] for issue in result["issues"]}


def trim_faces(obj: bpy.types.Object) -> npt.NDArray[np.bool_]:
    found = mesh_of(obj).attributes.get(kit.TRIM_ATTRIBUTE)
    assert isinstance(found, bpy.types.IntAttribute) and found.domain == 'FACE'
    values = np.zeros(len(found.data), dtype=np.int32)
    found.data.foreach_get("value", values)
    return values != 0


def hits(obj: bpy.types.Object, origin: tuple[float, float, float]) -> bool:
    """Whether a ray from ``origin`` along +Y meets ``obj`` (in its own space)."""
    tree = BVHTree.FromPolygons(local_co(obj).tolist(), face_vertices(mesh_of(obj)))
    return tree.ray_cast(Vector(origin), Vector((0.0, 1.0, 0.0)))[0] is not None


def gap(a: tuple[Floats, Floats], b: tuple[Floats, Floats]) -> float:
    """How far apart two boxes are: 0 when they touch, negative when they overlap."""
    return float(np.max(np.maximum(a[0], b[0]) - np.minimum(a[1], b[1])))


class KitTest(unittest.TestCase):
    @override
    def setUp(self) -> None:
        _ = bpy.ops.wm.read_factory_settings(use_empty=True)

    def test_every_kind_passes_check(self) -> None:
        spec = kit.KitSpec()
        pieces = [kit.piece(kind, spec) for kind in kit.KINDS]
        result = kit.check(pieces, spec)
        self.assertEqual(result["issues"], [])
        self.assertTrue(result["passed"])
        for kind, obj in zip(kit.KINDS, pieces, strict=True):
            with self.subTest(kind=kind):
                self.assertEqual(obj.name, f"Kit_{kind}")
                np.testing.assert_allclose(local_co(obj).min(axis=0), 0.0, atol=1e-6)  # the pivot corner
                self.assertIn(f'"kind": "{kind}"', str(obj[kit.RECORD]))
        wall = local_co(pieces[0]).max(axis=0)
        np.testing.assert_allclose(wall, (spec.length, spec.thickness, spec.height), atol=1e-6)

    def test_walls_connect(self) -> None:
        walls = [kit.piece(kind) for kind in ("WALL", "WALL_DOOR", "WALL_WINDOW", "WALL_HALF")]
        for side in ("-X", "+X"):
            signatures = [kit.edge_signature(wall, side) for wall in walls]
            self.assertGreater(len(signatures[0]), 4, side)
            for wall, signature in zip(walls[1:], signatures[1:], strict=True):
                self.assertEqual(signature, signatures[0], f"{wall.name} {side}")
        # The door opens at the floor, so its bottom is not the wall's.
        self.assertNotEqual(kit.edge_signature(walls[1], "-Z"), kit.edge_signature(walls[0], "-Z"))
        corner = kit.piece("CORNER_OUT")
        self.assertEqual(kit.edge_signature(corner, "+X"), kit.edge_signature(walls[0], "+X"))

    def test_openings_and_frames(self) -> None:
        spec = kit.KitSpec()
        door, window, wall = kit.piece("WALL_DOOR", spec), kit.piece("WALL_WINDOW", spec), kit.piece("WALL", spec)
        middle = spec.length / 2
        window_middle = spec.opening.sill + spec.opening.window_height / 2
        self.assertFalse(hits(door, (middle, -1.0, 1.2)))
        self.assertFalse(hits(window, (middle, -1.0, window_middle)))
        self.assertTrue(hits(wall, (middle, -1.0, window_middle)))
        self.assertTrue(hits(window, (middle, -1.0, 0.5)))  # under the sill
        for obj, width in ((door, spec.opening.door_width), (window, spec.opening.window_width)):
            trims = trim_faces(obj)
            self.assertTrue(trims.any(), obj.name)
            co = local_co(obj)
            frame = sorted({v for f, ring in enumerate(face_vertices(mesh_of(obj))) if trims[f] for v in ring})
            x, y = co[frame, 0], co[frame, 1]
            # In the opening, inside the wall's thickness: the frame keeps the pivot and bounds.
            self.assertGreaterEqual(float(y.min()), -1e-6)
            self.assertLessEqual(float(y.max()), spec.thickness + 1e-6)
            self.assertGreaterEqual(float(x.min()), middle - width / 2 - 1e-6)
            self.assertLessEqual(float(x.max()), middle + width / 2 + 1e-6)

    def test_trims_on_rows(self) -> None:
        # Above v = 0.125: a trim laid out at the texel density (v from 0) would not land in a row by chance.
        rows = (uv.TrimRow("frame", 0.5, 0.625), uv.TrimRow("molding", 0.625, 0.75), uv.TrimRow("edge", 0.75, 1.0))
        spec = kit.KitSpec(trim_rows=rows)
        pieces = [kit.piece(kind, spec) for kind in ("WALL_WINDOW", "WALL_DOOR", "TRIM", "ROOF_EDGE")]
        result = kit.check(pieces, spec)
        self.assertEqual(result["issues"], [])
        for obj in pieces:
            trims = trim_faces(obj)
            mesh = mesh_of(obj)
            corners = [i for p in mesh.polygons if trims[p.index] for i in p.loop_indices]
            _layer, values = uv_values(mesh)
            v = values.reshape(-1, 2)[corners, 1]
            inside = np.zeros(len(v), dtype=bool)
            for row in rows:
                inside |= (v >= row.v0 - 1e-5) & (v <= row.v1 + 1e-5)
            self.assertTrue(inside.all(), obj.name)
        # Checked without the sheet, a piece made with it has its trims off the texel density, not wrong.
        self.assertNotIn("UV_OUT_OF_TRIM", codes(kit.check(pieces, kit.KitSpec())))
        # Checked against a sheet, a piece made without it has trims off its rows.
        plain = kit.piece("TRIM")
        self.assertIn("UV_OUT_OF_TRIM", codes(kit.check([plain], spec)))

    def test_off_grid_and_pivot(self) -> None:
        spec = kit.KitSpec()
        wall = kit.piece("WALL", spec)
        wall.location.x += 0.1
        self.assertIn("OFF_GRID_BOUNDS", codes(kit.check([wall], spec)))
        wall.location.x -= 0.1
        wall.location.y += spec.thickness  # its inner face on a grid line: its origin is off it
        self.assertIn("OFF_GRID_BOUNDS", codes(kit.check([wall], spec)))
        wall.location.y -= spec.thickness
        self.assertTrue(kit.check([wall], spec)["passed"])
        mesh_of(wall).transform(Matrix.Translation((-0.1, 0.0, 0.0)))  # the origin moved, the wall stays
        wall.location.x += 0.1
        self.assertIn("PIVOT", codes(kit.check([wall], spec)))

    def test_check_codes(self) -> None:
        spec = kit.KitSpec()
        window = kit.piece("WALL_WINDOW", spec)
        mesh = mesh_of(window)
        at_end = [v.index for v in mesh.vertices if v.co.x > spec.length - 1e-6]
        mesh.vertices[at_end[0]].co.z += 0.3  # a vertex of the +X end out of the wall's rows
        self.assertIn("EDGE_MISMATCH", codes(kit.check([window], spec)))
        stretched = kit.piece("FLOOR", spec)
        floor = mesh_of(stretched)
        layer, values = uv_values(floor)
        layer.uv.foreach_set("vector", values * 1.5)
        self.assertIn("TEXEL_DENSITY", codes(kit.check([stretched], spec)))
        holed = kit.piece("PILLAR", spec)
        pillar = mesh_of(holed)
        bm = bmesh.new()
        bm.from_mesh(pillar)
        bm.faces.ensure_lookup_table()
        bmesh.ops.delete(bm, geom=[bm.faces[0]], context='FACES_ONLY')
        bm.to_mesh(pillar)
        bm.free()
        self.assertIn("NON_MANIFOLD", codes(kit.check([holed], spec)))
        result = kit.check({"window": window}, spec)  # a mapping's values are its pieces
        self.assertEqual({issue["object"] for issue in result["issues"]}, {window.name})
        self.assertFalse(result["passed"])

    def test_check_rotated_piece(self) -> None:
        spec = kit.KitSpec()
        wall = kit.piece("WALL", spec)
        wall.rotation_euler.z = math.pi / 2
        self.assertEqual(kit.check([wall], spec)["issues"], [])
        wall.location = (8.0, 4.0, 4.0)
        self.assertEqual(kit.check([wall], spec)["issues"], [])
        parent = bpy.data.objects.new("Parent", None)
        bpy.context.collection.objects.link(parent)
        parent.location = (12.0, 0.0, 0.0)
        parent.rotation_euler.z = math.pi
        wall.parent = parent
        self.assertEqual(kit.check([wall], spec)["issues"], [])
        wall.rotation_euler.z = math.pi / 4
        self.assertIn("OFF_GRID_BOUNDS", codes(kit.check([wall], spec)))

    def test_assemble_room(self) -> None:
        spec = kit.KitSpec()
        wall, corner = kit.piece("WALL", spec), kit.piece("CORNER_OUT", spec)
        wall.location = (30.0, 0.0, 0.0)  # pieces laid out aside: placed as made, whatever their transform
        layout: dict[tuple[int, int, int], tuple[str, int]] = {}
        for i in range(1, 4):
            layout[(i, 0, 0)] = ("WALL", 0)
            layout[(4, i, 0)] = ("WALL", 1)
            layout[(i, 4, 0)] = ("WALL", 2)
            layout[(0, i, 0)] = ("WALL", 3)
        for turns, cell in enumerate(((0, 0, 0), (4, 0, 0), (4, 4, 0), (0, 4, 0))):
            layout[cell] = ("CORNER_OUT", turns)
        pieces = {"WALL": wall, "CORNER_OUT": corner}
        room = kit.assemble(layout, pieces, spec=spec, name="Room")
        self.assertEqual(room.name, "Room")
        self.assertIn(room.name, bpy.context.scene.collection.children)
        placed = list(room.objects)
        self.assertEqual(len(placed), 16)
        boxes: dict[tuple[int, int, int], tuple[Floats, Floats]] = {}
        for empty in placed:
            self.assertEqual(empty.instance_type, 'COLLECTION')
            collection = empty.instance_collection
            assert collection is not None
            (piece,) = collection.objects
            ix, iy, iz, _turns = empty[kit.CELL]
            boxes[(ix, iy, iz)] = bounds(piece, empty.matrix_world @ piece.matrix_world)
        kinds = [layout[cell][0] for cell in boxes]
        self.assertEqual((kinds.count("WALL"), kinds.count("CORNER_OUT")), (12, 4))
        ring = [(i, 0, 0) for i in range(4)] + [(4, i, 0) for i in range(4)] + \
            [(4 - i, 4, 0) for i in range(4)] + [(0, 4 - i, 0) for i in range(4)]
        for a, b in zip(ring, ring[1:] + ring[:1], strict=True):
            self.assertAlmostEqual(gap(boxes[a], boxes[b]), 0.0, delta=1e-5, msg=f"{a} {b}")
        side = 5 * spec.length
        low = np.min([box[0] for box in boxes.values()], axis=0)
        high = np.max([box[1] for box in boxes.values()], axis=0)
        np.testing.assert_allclose(low, (0.0, 0.0, 0.0), atol=1e-5)
        np.testing.assert_allclose(high, (side, side, spec.height), atol=1e-5)
        # Outer faces out: the +X side's walls stand at its outer edge.
        np.testing.assert_allclose(boxes[(4, 2, 0)][0][0], side - spec.thickness, atol=1e-5)
        again = kit.assemble({(0, 0, 0): ("WALL", 0)}, pieces, spec=spec, name="Room")
        self.assertEqual(again.name, "Room.001")
        prototypes = {c.name for c in bpy.data.collections if wall.name in c.objects}
        self.assertEqual(len(prototypes), 1, prototypes)  # one prototype per piece, shared

    def test_kit_errors(self) -> None:
        objects, collections = len(bpy.data.objects), len(bpy.data.collections)
        with self.assertRaisesRegex(ValueError, "kind"):
            kit.piece("NOPE")
        with self.assertRaisesRegex(ValueError, "length"):
            kit.KitSpec(length=4.2)
        with self.assertRaisesRegex(ValueError, "thickness"):
            kit.KitSpec(thickness=0.6)
        with self.assertRaisesRegex(ValueError, "door_width"):
            kit.KitSpec(opening=kit.Opening(door_width=3.95))
        with self.assertRaisesRegex(TypeError, "snap"):
            kit.KitSpec(snap="0.5")  # pyright: ignore[reportArgumentType]
        with self.assertRaisesRegex(ValueError, "frame_profle"):
            kit.piece("WALL_DOOR", style={"frame_profle": [(0, 0), (0.1, 0), (0.1, 0.1)]})
        with self.assertRaisesRegex(ValueError, "frame_profile"):
            kit.piece("WALL_DOOR", style={"frame_profile": [(0, 0), (0.1, 0), (0.1, 0.5)]})  # deeper than the wall
        with self.assertRaisesRegex(ValueError, "side"):
            kit.edge_signature(kit.piece("WALL"), "+Y")
        wall = bpy.data.objects["Kit_WALL"]
        objects += 1
        with self.assertRaisesRegex(ValueError, "BEAM"):
            kit.assemble({(0, 0, 0): ("BEAM", 0)}, {"WALL": wall})
        with self.assertRaisesRegex(ValueError, "layout"):
            kit.assemble({(0, 0): ("WALL", 0)}, {"WALL": wall})  # pyright: ignore[reportArgumentType] (a bad cell)
        with self.assertRaisesRegex(TypeError, "Empty"):
            kit.check([bpy.data.objects.new("Empty", None)], kit.KitSpec())
        self.assertEqual((len(bpy.data.objects), len(bpy.data.collections)), (objects + 1, collections))
        # As MCP callers send them: a spec as a dict, a layout keyed by strings.
        short = kit.piece("WALL", {"length": 2.0})
        np.testing.assert_allclose(local_co(short).max(axis=0)[0], 2.0)
        room = kit.assemble({"1,0,0": ["WALL", 1]}, {"WALL": short}, spec={"length": 2.0})  # pyright: ignore[reportArgumentType] (JSON's types)
        (placed,) = room.objects
        self.assertEqual(list(placed[kit.CELL]), [1, 0, 0, 1])

    def test_scaled_piece_assembles_at_its_size(self) -> None:
        # ``check`` takes a piece's lengths in world units (its own space times its scale): so does ``assemble``.
        small = kit.KitSpec(length=2.0)
        wall = kit.piece("WALL", small)
        wall.scale = (2.0, 1.0, 1.0)
        wall.rotation_euler.z = math.pi / 2
        wall.location = (30.0, 0.0, 0.0)
        spec = kit.KitSpec()
        _ = kit.assemble({(0, 0, 0): ("WALL", 0), (1, 0, 0): ("WALL", 0)}, {"WALL": wall}, spec=spec)
        # Read back as Blender draws them: the depsgraph's instances.
        boxes = [bounds(wall, instance.matrix_world) for instance in bpy.context.evaluated_depsgraph_get().object_instances
                 if instance.is_instance and instance.object is not None and instance.object.original == wall]
        boxes.sort(key=lambda box: float(box[0][0]))
        self.assertEqual(len(boxes), 2)
        for k, (low, high) in enumerate(boxes):
            np.testing.assert_allclose(low, (k * spec.length, 0.0, 0.0), atol=1e-5)
            np.testing.assert_allclose(high, ((k + 1) * spec.length, small.thickness, small.height), atol=1e-5)

    def test_layout_cells_bounded(self) -> None:
        wall = kit.piece("WALL")
        collections = len(bpy.data.collections)
        # Too big for Blender's 32-bit ints, too big for a float, digit-group and non-ASCII digits.
        for key in ("3000000000,0,0", "1" + "0" * 400 + ",0,0", "1_0,0,0", "٣,0,0"):
            with self.subTest(key=key[:16]), self.assertRaisesRegex(ValueError, "layout"):
                kit.assemble({key: ("WALL", 0)}, {"WALL": wall})  # pyright: ignore[reportArgumentType] (JSON's keys)
        self.assertEqual(len(bpy.data.collections), collections)
        room = kit.assemble({" -1, 2 ,0": ("WALL", 0)}, {"WALL": wall})  # pyright: ignore[reportArgumentType] (JSON's keys)
        (placed,) = room.objects
        self.assertEqual(list(placed[kit.CELL]), [-1, 2, 0, 0])

    def test_window_frame_cannot_close_opening(self) -> None:
        deep = {"frame_profile": [(0.0, 0.0), (0.3, 0.0), (0.3, 0.1), (0.0, 0.1)]}
        low = kit.KitSpec(opening=kit.Opening(window_width=3.0, window_height=0.4, sill=1.0))
        with self.assertRaisesRegex(ValueError, "frame_profile"):  # its top and bottom bars would cross
            kit.piece("WALL_WINDOW", low, style=deep)
        door = kit.KitSpec(opening=kit.Opening(door_width=3.0, door_height=0.4))
        _ = kit.piece("WALL_DOOR", door, style=deep)  # a door's frame has no bottom bar: 0.3 of 0.4 leaves it open

    def test_default_profiles_fit_small_specs(self) -> None:
        # Specs KitSpec accepts build every kind with the default style: its profiles shrink to fit.
        for index, spec in enumerate((kit.KitSpec(thickness=0.03), kit.KitSpec(snap=0.1, thickness=0.1),
                                      kit.KitSpec(snap=0.05, thickness=0.05))):
            with self.subTest(spec=index):
                pieces = [kit.piece(kind, spec) for kind in kit.KINDS]
                self.assertEqual(kit.check(pieces, spec)["issues"], [])



class KitMinorsTest(unittest.TestCase):
    """Gap list 5's deferred minors for the modular kit (G33)."""

    @override
    def setUp(self) -> None:
        _ = bpy.ops.wm.read_factory_settings(use_empty=True)

    def test_degenerate_specs_are_refused(self) -> None:
        """Sizes too small to build (a hair-thin wall, a wall as thick as it is long, a pin-hole
        opening, a trim row under a pixel) are refused by the spec, naming the field."""
        with self.assertRaisesRegex(ValueError, "thickness"):
            _ = kit.KitSpec(thickness=1e-7)
        with self.assertRaisesRegex(ValueError, "thickness"):
            _ = kit.KitSpec(length=0.5, snap=0.5, thickness=0.5)
        with self.assertRaisesRegex(ValueError, "door_width"):
            _ = kit.KitSpec(opening=kit.Opening(door_width=1e-9))
        with self.assertRaisesRegex(ValueError, "trim_rows"):
            _ = kit.KitSpec(trim_rows=[uv.TrimRow("a", 0.5, 0.5 + 1e-7), uv.TrimRow("b", 0.6, 1.0)])
        _ = kit.KitSpec(thickness=0.001, opening=kit.Opening(window_width=0.01, window_height=0.01))  # the least

    def test_inside_out_piece_is_reported(self) -> None:
        """A closed piece with every face flipped (its winding consistent, so manifold) is
        INSIDE_OUT; the piece as made is not."""
        spec = kit.KitSpec()
        wall = kit.piece("WALL", spec)
        self.assertNotIn("INSIDE_OUT", codes(kit.check([wall], spec)))
        bm = bmesh.new()
        bm.from_mesh(mesh_of(wall))
        _ = bmesh.ops.reverse_faces(bm, faces=list(bm.faces))
        bm.to_mesh(mesh_of(wall))
        bm.free()
        self.assertIn("INSIDE_OUT", codes(kit.check([wall], spec)))

    def test_failed_piece_leaves_no_mesh(self) -> None:
        """A piece failing as its trims are laid, or as its parts are stamped, leaves no object
        and no mesh behind."""
        spec = kit.KitSpec(trim_rows=[uv.TrimRow("frame", 0.0, 0.25), uv.TrimRow("trim", 0.25, 0.5)])
        counts = (len(bpy.data.objects), len(bpy.data.meshes))
        with mock.patch.object(kit, "trim_align", side_effect=RuntimeError("trims")), \
                self.assertRaisesRegex(RuntimeError, "trims"):
            _ = kit.piece("WALL_WINDOW", spec)
        with mock.patch.object(kit, "assign", side_effect=RuntimeError("parts")), \
                self.assertRaisesRegex(RuntimeError, "parts"):
            _ = kit.piece("WALL_WINDOW", spec)
        self.assertEqual((len(bpy.data.objects), len(bpy.data.meshes)), counts)

    def test_failed_assemble_leaves_nothing(self) -> None:
        """An assembly failing at its second cell leaves no collection and no empty behind."""
        spec = kit.KitSpec()
        wall = kit.piece("WALL", spec)
        counts = (len(bpy.data.objects), len(bpy.data.collections))
        real = kit._cell_matrix  # pyright: ignore[reportPrivateUsage] (the step made to fail)
        calls: list[int] = []

        def second_fails(cell: tuple[int, int, int], turns: int, given: kit.KitSpec) -> Matrix:
            calls.append(turns)
            if len(calls) == 2:
                raise RuntimeError("cell")
            return real(cell, turns, given)

        with mock.patch.object(kit, "_cell_matrix", side_effect=second_fails), \
                self.assertRaisesRegex(RuntimeError, "cell"):
            _ = kit.assemble({(0, 0, 0): ("WALL", 0), (1, 0, 0): ("WALL", 0)}, {"WALL": wall}, spec=spec)
        self.assertEqual((len(bpy.data.objects), len(bpy.data.collections)), counts)

if __name__ == "__main__":
    _ = unittest.main()
