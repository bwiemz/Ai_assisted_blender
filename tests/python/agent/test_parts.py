# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""Part ids (``agent.parts``): stamping and reading parts, and parts surviving joins, LODs and HLODs."""

import unittest
from typing import Any, cast, override

import bmesh
import bpy
import numpy as np
from agent import (
    building,
    city,
    foliage,
    insert,
    kit,
    parts,
    rocks,
    shapes,
    terrain,
    vehicle,
)
from agent.export import hlod, lod


def cube(name: str, *, location: tuple[float, float, float] = (0.0, 0.0, 0.0),
         scale: tuple[float, float, float] = (1.0, 1.0, 1.0), cuts: int = 0) -> bpy.types.Object:
    """A cube of side 2 at ``location``, its edges cut ``cuts`` times, in the scene."""
    mesh = bpy.data.meshes.new(name)
    bm = bmesh.new()
    try:
        _ = bmesh.ops.create_cube(bm, size=2.0)
        if cuts:
            _ = bmesh.ops.subdivide_edges(bm, edges=bm.edges[:], cuts=cuts, use_grid_fill=True)
        bm.to_mesh(mesh)
    finally:
        bm.free()
    obj = bpy.data.objects.new(name, mesh)
    obj.location = location
    obj.scale = scale
    scene = bpy.context.scene
    assert scene is not None
    scene.collection.objects.link(obj)
    bpy.context.view_layer.update()
    return obj


def mesh_of(obj: bpy.types.Object) -> bpy.types.Mesh:
    assert isinstance(obj.data, bpy.types.Mesh)
    return obj.data


def facing_up(obj: bpy.types.Object) -> list[int]:
    return [p.index for p in mesh_of(obj).polygons if p.normal.z > 0.9]


def group_vertices(obj: bpy.types.Object, name: str) -> set[int]:
    group = obj.vertex_groups[name]
    return {v.index for v in mesh_of(obj).vertices for g in v.groups if g.group == group.index and g.weight == 1.0}


def by_name(obj: bpy.types.Object) -> dict[str, dict[str, Any]]:
    return {part["name"]: part for part in parts.summary(obj)["parts"]}


class PartsTest(unittest.TestCase):
    @override
    def setUp(self) -> None:
        _ = bpy.ops.wm.read_factory_settings(use_empty=True)

    def test_stamp_and_query(self) -> None:
        obj = cube("Box", scale=(2.0, 1.0, 1.0))
        top = facing_up(obj)
        self.assertEqual(parts.stamp(obj, "sides"), 1)
        self.assertEqual(parts.stamp(obj, "top", top, kind="cap"), 2)
        found = parts.summary(obj)
        self.assertEqual(found["unassigned"], 0)
        named = by_name(obj)
        self.assertEqual(sorted(named), ["sides", "top"])
        self.assertEqual((named["top"]["id"], named["top"]["kind"], named["top"]["faces"]), (2, "cap", 1))
        self.assertIsNone(named["sides"]["kind"])
        self.assertAlmostEqual(named["top"]["area"], 8.0, places=5)  # world space: x scaled by 2
        self.assertAlmostEqual(named["sides"]["area"], 32.0, places=5)
        np.testing.assert_allclose(named["top"]["bbox"], [[-2.0, -1.0, 1.0], [2.0, 1.0, 1.0]], atol=1e-6)
        # The vertex groups: a vertex on the border is in both parts' groups.
        self.assertEqual(len(group_vertices(obj, "part:top")), 4)
        self.assertEqual(len(group_vertices(obj, "part:sides")), 8)
        self.assertEqual(parts.faces_of(obj, "top").tolist(), top)
        self.assertEqual(int(parts.mask(obj, "top").sum()), 1)
        self.assertEqual(int(parts.mask(obj, "top", grow=1).sum()), 5)  # the top and the four sides round it
        self.assertEqual(int(parts.mask(obj, "top", domain="POINT").sum()), 4)
        self.assertEqual(int(parts.mask(obj, "top", domain="POINT", grow=1).sum()), 8)
        with self.assertRaisesRegex(ValueError, "part"):
            _ = parts.stamp(obj, "Bad Name")
        with self.assertRaisesRegex(ValueError, "part"):
            _ = parts.faces_of(obj, "lid")
        with self.assertRaisesRegex(ValueError, "domain"):
            _ = parts.mask(obj, "top", domain="EDGE")
        # Re-stamping moves faces; a part left with none is dropped, its group with it.
        _ = parts.stamp(obj, "top", parts.faces_of(obj, "sides"))
        self.assertEqual(sorted(by_name(obj)), ["top"])
        self.assertNotIn("part:sides", obj.vertex_groups)
        _ = parts.stamp(obj, "sides", [p.index for p in mesh_of(obj).polygons if p.normal.z < 0.9])
        parts.rename(obj, "top", "lid")
        self.assertEqual(sorted(by_name(obj)), ["lid", "sides"])
        self.assertIn("part:lid", obj.vertex_groups)
        self.assertNotIn("part:top", obj.vertex_groups)
        with self.assertRaisesRegex(ValueError, "sides"):
            parts.rename(obj, "lid", "sides")  # taken
        shell = parts.merge(obj, ["lid", "sides"], "shell")
        self.assertEqual([(p["id"], p["name"], p["faces"]) for p in parts.summary(obj)["parts"]], [(shell, "shell", 6)])

    def test_table_mismatch_named(self) -> None:
        obj = cube("Box")
        _ = parts.stamp(obj, "sides")
        _ = parts.stamp(obj, "top", facing_up(obj))
        del mesh_of(obj)[parts.TABLE_PROPERTY]["2"]
        with self.assertRaisesRegex(ValueError, "agent_part"):
            _ = parts.summary(obj)
        self.assertEqual(parts.names(obj), {1: "sides"})  # the table as it is, unchecked

    def test_names_read_the_table_as_it_is(self) -> None:
        obj = cube("Box")
        self.assertEqual(parts.names(obj), {})
        _ = parts.stamp(obj, "sides")
        _ = parts.stamp(obj, "top", facing_up(obj))
        self.assertEqual(parts.names(obj), {1: "sides", 2: "top"})
        bpy.context.view_layer.objects.active = obj
        _ = bpy.ops.object.mode_set(mode='EDIT')
        try:
            self.assertEqual(parts.names(obj), {1: "sides", 2: "top"})  # summary refuses Edit mode
        finally:
            _ = bpy.ops.object.mode_set(mode='OBJECT')
        for bad in (None, "Box", bpy.data.objects.new("Empty", None)):
            with self.assertRaisesRegex(TypeError, "obj"):
                _ = parts.names(cast(Any, bad))
        mesh_of(obj)[parts.TABLE_PROPERTY] = {"one": {"name": "top", "kind": ""}}
        with self.assertRaisesRegex(ValueError, "one"):
            _ = parts.names(obj)

    def test_parts_survive_join_and_lods(self) -> None:
        a = cube("A")
        _ = parts.stamp(a, "sides")
        _ = parts.stamp(a, "top", facing_up(a))
        b = cube("B", location=(5.0, 0.0, 0.0))
        _ = parts.stamp(b, "base")
        _ = parts.stamp(b, "lid", facing_up(b))
        joined = parts.join([a, b], name="Pair")
        self.assertIs(joined, a)
        self.assertEqual(joined.name, "Pair")
        self.assertNotIn("B", bpy.data.objects)
        named = by_name(joined)
        self.assertEqual(sorted(named), ["base", "lid", "sides", "top"])
        self.assertEqual(named["lid"]["faces"], 1)
        self.assertAlmostEqual(float(named["lid"]["bbox"][0][0]), 4.0, places=5)  # B's faces, where B was
        # LODs keep the parts: the same names, each covering nearly all of its area.
        dense = cube("Dense", cuts=6)
        _ = parts.stamp(dense, "sides")
        _ = parts.stamp(dense, "top", facing_up(dense))
        chain = lod.make_lods(dense, ratios=(1.0, 0.5, 0.25))
        source, reduced = by_name(dense), by_name(chain[2])
        self.assertEqual(sorted(reduced), sorted(source))
        for name, part in source.items():
            self.assertGreater(reduced[name]["area"], 0.95 * part["area"], name)
        self.assertEqual(len(group_vertices(chain[2], "part:top")) > 0, True)

    def test_generators_stamp_parts(self) -> None:
        self.assertLessEqual({"wall", "window"}, set(by_name(building.facade(12.0, 14.4))))
        self.assertIn("frame", by_name(kit.piece("WALL_DOOR")))
        self.assertLessEqual({"trunk", "leaves"}, set(by_name(foliage.build_tree(foliage.grow(foliage.SPECIES["broadleaf"],
                                                                                                seed=3)))))
        body = shapes.loft([[(-0.9, -2.1, z), (0.9, -2.1, z), (0.9, 2.1, z), (-0.9, 2.1, z)] for z in (0.3, 1.5)],
                           name="Body")
        wheels = [shapes.tube([(x - 0.11, y, 0.33), (x + 0.11, y, 0.33)], 0.33, sides=24, cap="NGON")
                  for x, y in ((0.85, -1.35), (-0.85, -1.35), (0.85, 1.35), (-0.85, 1.35))]
        car = parts.join([body, *wheels], name="Car")
        _ = vehicle.rig(car)
        named = set(by_name(car))
        self.assertEqual(sorted(n for n in named if n.startswith("wheel_")),
                         ["wheel_f_L", "wheel_f_R", "wheel_r_L", "wheel_r_R"])
        self.assertIn("body", named)
        # The single-part generators, and ``part`` overriding the default name.
        self.assertEqual(list(by_name(rocks.rock())), ["rock"])
        self.assertEqual(list(by_name(shapes.lathe([(0.5, 0.0), (0.5, 1.0)], name="Pot"))), ["lathe"])
        self.assertEqual(list(by_name(shapes.arch(1.0, 2.0, 0.3, part="doorway"))), ["doorway"])
        # Builders that make their mesh in pieces name the builder, or the part given, all the same.
        footprint = [(0.0, 0.0), (6.0, 0.0), (6.0, 4.0), (0.0, 4.0)]
        self.assertEqual(list(by_name(shapes.roof(footprint, kind="HIP"))), ["roof"])
        self.assertEqual(list(by_name(shapes.roof(footprint, kind="GABLE", part="eaves"))), ["eaves"])
        self.assertEqual(list(by_name(shapes.stairs(1.2, 1.0, 2.0))), ["stairs"])
        self.assertEqual(list(by_name(shapes.railing([(0.0, 0.0, 0.0), (4.0, 0.0, 0.0)], part="rail"))), ["rail"])
        self.assertEqual(list(by_name(rocks.rock(part="boulder"))), ["boulder"])
        block = building.mass([(0.0, 0.0), (10.0, 0.0), (10.0, 8.0), (0.0, 8.0)], floors=2)
        self.assertIn("roof", by_name(bpy.data.objects[f"{block.name}_roof"]))
        with self.assertRaisesRegex(ValueError, "part"):
            _ = rocks.rock(part="Not A Name")
        roads, walks, _marks = city.road_mesh(city.road_network((0.0, 0.0, 240.0, 180.0)), curb=0.15)
        self.assertEqual(list(by_name(roads)), ["road"])
        self.assertLessEqual({"sidewalk", "curb"}, set(by_name(walks)))
        hf = terrain.generate(size=33, seed=1)
        self.assertEqual(list(by_name(terrain.to_mesh(hf))), ["terrain"])

    def test_parts_survive_hlod(self) -> None:
        a = cube("A")
        _ = parts.stamp(a, "sides")
        _ = parts.stamp(a, "top", facing_up(a))
        b = cube("B", location=(4.0, 0.0, 0.0))
        _ = parts.stamp(b, "crate")
        proxy = hlod.merge_proxy([a, b], ratio=0.5, bake_size=64)
        self.assertEqual(sorted(by_name(proxy)), ["crate", "sides", "top"])


    def test_stale_table_is_no_parts(self) -> None:
        a = cube("A")
        _ = parts.stamp(a, "crate")
        # A remesh replaces the faces and drops their attributes, but keeps the mesh's ID properties.
        mesh_of(a).attributes.remove(mesh_of(a).attributes[parts.PART_ATTRIBUTE])
        self.assertFalse(parts.has_parts(a))
        self.assertEqual(parts.summary(a)["parts"], [])
        self.assertEqual(set(parts.labels(a)), {None})
        b = cube("B", location=(4.0, 0.0, 0.0))
        _ = parts.stamp(b, "lid")
        joined = parts.join([a, b])
        self.assertEqual(list(by_name(joined)), ["lid"])

    def test_hlod_with_boolean_operand_parts(self) -> None:
        a = cube("A", cuts=2)
        _ = parts.stamp(a, "wall")
        cutter = cube("Cutter", location=(1.0, 0.0, 1.0), scale=(0.5, 0.5, 0.5), cuts=1)
        _ = parts.stamp(cutter, "lid")
        inside = [p.index for p in mesh_of(cutter).polygons if p.normal.z < -0.9]  # its bottom, within A
        _ = parts.stamp(cutter, "rim", inside)  # ids 1 and 2: A's table names only 1
        modifier = a.modifiers.new("Cut", 'BOOLEAN')
        assert isinstance(modifier, bpy.types.BooleanModifier)
        modifier.object = cutter
        modifier.operation = 'DIFFERENCE'
        cutter.hide_set(True)
        evaluated = a.evaluated_get(bpy.context.evaluated_depsgraph_get())
        copy = bpy.data.meshes.new_from_object(evaluated)
        try:
            ids = np.zeros(len(copy.polygons), dtype=np.int32)
            attribute = copy.attributes[parts.PART_ATTRIBUTE]
            assert isinstance(attribute, bpy.types.IntAttribute)
            attribute.data.foreach_get("value", ids)
            self.assertIn(2, set(ids.tolist()))  # the cutter's faces brought their own ids
            with self.assertRaisesRegex(ValueError, parts.PART_ATTRIBUTE):
                _ = parts.labels(a, mesh=copy)
            loose = parts.labels(a, mesh=copy, strict=False)
            self.assertEqual(len(loose), len(copy.polygons))
            self.assertIn(None, loose)
        finally:
            bpy.data.meshes.remove(copy)
        proxy = hlod.merge_proxy([a], ratio=0.5, bake_size=64)
        self.assertIn("wall", by_name(proxy))


class PartsDebtTest(unittest.TestCase):
    """Gap list 6's deferred minors D1 and D3 (Task 177)."""

    @override
    def setUp(self) -> None:
        _ = bpy.ops.wm.read_factory_settings(use_empty=True)

    def scene(self) -> tuple[list[str], list[str], list[str]]:
        return sorted(bpy.data.objects.keys()), sorted(bpy.data.meshes.keys()), sorted(bpy.data.materials.keys())

    def test_insert_refuses_ids_its_part_does_not_name(self) -> None:
        """A part whose Boolean brings in another parted mesh's faces holds ids its own table does
        not name: ``insert`` refuses it before the target changes, in every mode (D1)."""
        target = cube("Target", cuts=2)
        _ = parts.stamp(target, "hull")
        part = cube("Part", scale=(0.2, 0.2, 0.2), cuts=1)
        _ = parts.stamp(part, "bolt")
        operand = cube("Operand", location=(0.2, 0.0, 0.2), scale=(0.15, 0.15, 0.15), cuts=1)
        _ = parts.stamp(operand, "nut")
        _ = parts.stamp(operand, "washer", facing_up(operand))  # ids 1 and 2: Part's table names only 1
        modifier = part.modifiers.new("Cut", 'BOOLEAN')
        assert isinstance(modifier, bpy.types.BooleanModifier)
        modifier.object = operand
        modifier.operation = 'UNION'
        operand.hide_set(True)
        before = (len(mesh_of(target).polygons), parts.labels(target), self.scene())
        for mode in ("JOIN", "UNION", "SEPARATE"):
            with self.subTest(mode=mode):
                with self.assertRaisesRegex(ValueError, "'Part'"):
                    _ = insert.place(target, part, (0.0, 0.0, 1.0), mode=mode, name="Bolt" if mode == "SEPARATE" else None)
                self.assertEqual((len(mesh_of(target).polygons), parts.labels(target), self.scene()), before)

    def test_part_names_fit_their_groups(self) -> None:
        """A part's vertex group is ``part:`` and its name, at most 63 bytes: a name is at most 58
        characters, and a longer one is refused by name, nothing changed (D3)."""
        obj = cube("Box")
        longest = "a" * 58
        self.assertEqual(parts.check_name(longest), longest)
        _ = parts.stamp(obj, longest)
        self.assertIn(parts.GROUP_PREFIX + longest, obj.vertex_groups)
        for name in ("a" * 59, "a" * 57 + "_L"):
            with self.subTest(length=len(name)), self.assertRaisesRegex(ValueError, "part.*58"):
                _ = parts.check_name(name)
        with self.assertRaisesRegex(ValueError, "58"):
            _ = parts.stamp(obj, "b" * 70)
        self.assertEqual(parts.labels(obj), [longest] * len(mesh_of(obj).polygons))


if __name__ == "__main__":
    _ = unittest.main()
