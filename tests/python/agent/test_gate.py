# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# pyright: reportUninitializedInstanceVariable=false

"""Gate 1's deterministic checks (``agent.gate``): health, scale, UVs, size and triangle budgets per tier."""

import json
import math
import os
import tempfile
import unittest
from pathlib import Path
from typing import Any, override

import agent_labels
import bmesh
import bpy
from agent import gate, kit, parts
from mathutils import Matrix


def linked(name: str, bm: bmesh.types.BMesh) -> bpy.types.Object:
    """A mesh object from ``bm`` (freed), in the scene."""
    mesh = bpy.data.meshes.new(name)
    try:
        bm.to_mesh(mesh)
    finally:
        bm.free()
    obj = bpy.data.objects.new(name, mesh)
    scene = bpy.context.scene
    assert scene is not None
    scene.collection.objects.link(obj)
    bpy.context.view_layer.update()
    return obj


def cut_cube(bm: bmesh.types.BMesh, *, size: float = 1.0, matrix: Matrix | None = None) -> None:
    """Add a cube with UVs to ``bm``, its edges cut once: 48 triangles, over a T3 prop's least of 20."""
    if bm.loops.layers.uv.active is None:
        _ = bm.loops.layers.uv.new("UVMap")  # calc_uvs fills the active UV layer: there must be one
    made = bmesh.ops.create_cube(bm, size=size, matrix=matrix or Matrix(), calc_uvs=True)
    edges = {e for v in made["verts"] for e in v.link_edges}
    _ = bmesh.ops.subdivide_edges(bm, edges=list(edges), cuts=1, use_grid_fill=True)


def box(name: str = "Box", *, size: float = 1.0, matrix: Matrix | None = None) -> bpy.types.Object:
    """A cut cube with UVs, in the scene."""
    bm = bmesh.new()
    cut_cube(bm, size=size, matrix=matrix)
    return linked(name, bm)


def uvs(obj: bpy.types.Object) -> bpy.types.MeshUVLoopLayer:
    mesh = obj.data
    assert isinstance(mesh, bpy.types.Mesh)
    layer = mesh.uv_layers.active
    assert layer is not None
    return layer


def found(result: dict[str, Any], name: str, region: str | None = None) -> list[dict[str, Any]]:
    return [c for c in result["checks"] if c["name"] == name and (region is None or c["region"] == region)]


def verdict(result: dict[str, Any], name: str) -> bool | None:
    """False when any entry of check ``name`` failed, else True when one passed, else None."""
    entries = [c["passed"] for c in found(result, name)]
    if False in entries:
        return False
    return True if True in entries else None


class GateTest(unittest.TestCase):
    @override
    def setUp(self) -> None:
        _ = bpy.ops.wm.read_factory_settings(use_empty=True)
        self.tmp: tempfile.TemporaryDirectory[str] = tempfile.TemporaryDirectory()
        self.old: str | None = os.environ.get("BLENDER_AGENT_LABELS")
        os.environ["BLENDER_AGENT_LABELS"] = str(Path(self.tmp.name) / "labels")

    @override
    def tearDown(self) -> None:
        if self.old is None:
            os.environ.pop("BLENDER_AGENT_LABELS", None)
        else:
            os.environ["BLENDER_AGENT_LABELS"] = self.old
        self.tmp.cleanup()

    def test_clean_cube_passes(self) -> None:
        cube = box()
        result = gate.check(cube, "T3", "prop")
        self.assertTrue(result["passed"], result["checks"])
        self.assertEqual((result["tier"], result["kind"]), ("T3", "prop"))
        self.assertEqual(result["advisory"], [])
        names = {c["name"] for c in result["checks"]}
        self.assertLessEqual({"manifold", "normals", "scale", "uv_overlap", "texel_spread", "size", "triangles"},
                             names)
        for entry in result["checks"]:
            self.assertEqual(entry["gate"], "G1")
            self.assertIn(entry["passed"], (True, None), entry)
        for name in ("manifold", "normals", "scale", "uv_overlap", "texel_spread", "triangles"):
            self.assertIs(verdict(result, name), True, name)
        self.assertEqual(found(result, "triangles")[0]["value"], 48)
        self.assertEqual(len(found(result, "normals")), 1 + len(gate.CLAY_VIEWS))  # winding, then each view
        # The results are in the label store, under the asset's id.
        conn = agent_labels.connect()
        try:
            rows = conn.execute("SELECT count(*) FROM gate_results").fetchone()[0]
        finally:
            conn.close()
        self.assertEqual(rows, len(result["checks"]))

    def test_each_failure(self) -> None:
        def holed() -> bpy.types.Object:
            bm = bmesh.new()
            cut_cube(bm)
            bm.faces.ensure_lookup_table()
            _ = bmesh.ops.delete(bm, geom=[bm.faces[0]], context='FACES_ONLY')
            return linked("Holed", bm)

        def flipped() -> bpy.types.Object:
            bm = bmesh.new()
            cut_cube(bm)
            bm.faces.ensure_lookup_table()
            _ = bmesh.ops.reverse_faces(bm, faces=[bm.faces[0]])
            return linked("Flipped", bm)

        def stretched() -> bpy.types.Object:
            obj = box("Stretched")
            obj.scale = (1.0, 2.0, 1.0)
            return obj

        def stacked() -> bpy.types.Object:  # two cubes whose UV islands lie on one another
            bm = bmesh.new()
            for x in (-1.0, 1.0):
                cut_cube(bm, matrix=Matrix.Translation((x, 0.0, 0.0)))
            return linked("Stacked", bm)

        def uneven() -> bpy.types.Object:  # the second cube's islands at a quarter of the first's size
            bm = bmesh.new()
            for x in (-1.0, 1.0):
                cut_cube(bm, matrix=Matrix.Translation((x, 0.0, 0.0)))
            layer = bm.loops.layers.uv.active
            assert layer is not None
            for face in bm.faces:
                small = face.calc_center_median().x > 0.0
                for loop in face.loops:
                    u, v = loop[layer].uv
                    loop[layer].uv = (0.6 + u * 0.125, v * 0.125) if small else (u * 0.5, v * 0.5)
            return linked("Uneven", bm)

        def tall() -> bpy.types.Object:
            return box("Tall", matrix=Matrix.Diagonal((0.5, 0.3, 3.0, 1.0)))

        def dense() -> bpy.types.Object:
            bm = bmesh.new()
            _ = bm.loops.layers.uv.new("UVMap")
            _ = bmesh.ops.create_uvsphere(bm, u_segments=320, v_segments=320, radius=0.5, calc_uvs=True)
            return linked("Dense", bm)

        cases = (("manifold", holed, "prop"), ("normals", flipped, "prop"), ("scale", stretched, "prop"),
                 ("uv_overlap", stacked, "prop"), ("texel_spread", uneven, "prop"), ("size", tall, "character"),
                 ("triangles", dense, "prop"))
        for name, make, kind in cases:
            with self.subTest(check=name):
                _ = bpy.ops.wm.read_factory_settings(use_empty=True)
                result = gate.check(make(), "T1" if kind == "character" else "T3", kind)
                self.assertIs(verdict(result, name), False, found(result, name))
                self.assertFalse(result["passed"])
        # The flipped face shows in some views: their back-face share fails, not only the winding.
        _ = bpy.ops.wm.read_factory_settings(use_empty=True)
        views = [c for c in found(gate.check(flipped(), "T3", "prop"), "normals") if c["view"] is not None]
        self.assertTrue(any(c["passed"] is False and c["value"] > 0.005 for c in views), views)
        # Mirrored UVs overlap by design, and pass when the object says so.
        _ = bpy.ops.wm.read_factory_settings(use_empty=True)
        mirrored = stacked()
        mirrored["agent_uv_mirrored"] = True
        self.assertIsNot(verdict(gate.check(mirrored, "T3", "prop"), "uv_overlap"), False)

    def test_card_lying_on_a_face(self) -> None:
        """A card on a face (a hair cap's underside on the scalp) leaves the face seen, not the inside past it."""
        cube = box()
        bm = bmesh.new()
        made = bmesh.ops.create_cube(bm, size=0.6, matrix=Matrix.Translation((0.0, 0.0, 0.8)))  # its bottom at z 0.5
        cap = linked("Cap", bm)
        mesh = cap.data
        assert isinstance(mesh, bpy.types.Mesh)
        self.assertEqual(len(made["verts"]), 8)
        _ = parts.assign(cap, ["hair_cap"] * len(mesh.polygons))
        result = gate.check([cube, cap], "T3", "prop")
        shares = {c["view"]: c["value"] for c in found(result, "normals") if c["view"] is not None}
        self.assertEqual(set(shares), set(gate.CLAY_VIEWS))
        for view, share in shares.items():
            self.assertEqual(share, 0.0, view)

    def test_door_clearance(self) -> None:
        door = kit.piece("WALL_DOOR")
        result = gate.check(door, "T2", "modular")
        (entry,) = found(result, "size", "door")
        self.assertTrue(entry["passed"], entry)
        # The default opening is 2.4 by 1.2 m; its frame reaches 6 cm in from the head and each side.
        self.assertAlmostEqual(entry["value"], 2.34, delta=0.01)
        self.assertAlmostEqual(entry["threshold"], 1.15 * 1.8, places=6)
        self.assertAlmostEqual(entry["detail"]["width"], 1.08, delta=0.01)
        (tall,) = found(gate.check(door, "T2", "modular", character_height=2.1), "size", "door")  # needs 2.415 m
        self.assertFalse(tall["passed"], tall)
        # A window's frame is no door.
        window = kit.piece("WALL_WINDOW")
        self.assertEqual(found(gate.check(window, "T2", "modular"), "size", "door"), [])

    def test_mirrored_asset_measures_as_shown(self) -> None:
        """A piece mirrored by a parent's negative scale draws right way out, and measures as the unmirrored one."""
        scene = bpy.context.scene
        assert scene is not None

        def mirrored(child: bpy.types.Object, name: str) -> bpy.types.Object:
            holder = bpy.data.objects.new(name, None)
            scene.collection.objects.link(holder)
            holder.scale = (-1.0, 1.0, 1.0)
            child.parent = holder
            bpy.context.view_layer.update()
            return holder

        def shares(result: dict[str, Any]) -> dict[str | None, float | None]:
            return {c["view"]: c["value"] for c in found(result, "normals") if c["view"] is not None}

        plain = shares(gate.check(box("Plain"), "T3", "prop"))
        self.assertEqual(shares(gate.check(mirrored(box("Flipped"), "Mirror"), "T3", "prop")), plain)
        (entry,) = found(gate.check(mirrored(kit.piece("WALL_DOOR"), "DoorMirror"), "T2", "modular"), "size", "door")
        self.assertAlmostEqual(entry["value"], 2.34, delta=0.01)
        self.assertAlmostEqual(entry["detail"]["width"], 1.08, delta=0.01)

    def test_unsaved_assets_get_their_own_ids(self) -> None:
        """In an unsaved file the roots' names say nothing lasting: each asset gets its own id, kept on its roots."""
        first = box()
        result = gate.check(first, "T3", "prop")
        asset = first.get("agent_asset_id")
        self.assertIsInstance(asset, str)
        self.assertEqual(result["asset_id"], asset)
        self.assertEqual(gate.check(first, "T3", "prop")["asset_id"], asset)
        self.assertEqual(gate.tag_asset(first, tier="T3", kind="prop"), asset)
        _ = bpy.ops.wm.read_factory_settings(use_empty=True)
        second = box()  # another unsaved file's "Box"
        self.assertNotEqual(gate.check(second, "T3", "prop")["asset_id"], asset)
        _ = bpy.ops.wm.read_factory_settings(use_empty=True)
        self.assertNotEqual(gate.tag_asset(box(), tier="T3", kind="prop"), asset)

    def test_mesh_without_faces(self) -> None:
        scene = bpy.context.scene
        assert scene is not None
        hollow = bpy.data.objects.new("Hollow", bpy.data.meshes.new("Hollow"))
        scene.collection.objects.link(hollow)
        with self.assertRaisesRegex(ValueError, "Hollow"):
            _ = gate.check(hollow, "T3", "prop")
        cube = box()
        hollow.parent = cube
        bpy.context.view_layer.update()
        result = gate.check(cube, "T3", "prop")  # beside a mesh with faces, it is left out
        self.assertTrue(result["passed"], result["checks"])

    def test_rotated_parented_asset(self) -> None:
        turn = Matrix.Rotation(math.radians(30.0), 4, 'Z') @ Matrix.Rotation(math.radians(15.0), 4, 'X')
        place = Matrix.Translation((3.0, -2.0, 1.0)) @ turn @ Matrix.Scale(2.0, 4)
        baked = box("Baked", matrix=place)
        holder = bpy.data.objects.new("Holder", None)
        scene = bpy.context.scene
        assert scene is not None
        scene.collection.objects.link(holder)
        holder.matrix_world = place
        child = box("Child", matrix=Matrix.Translation((8.0, 0.0, 0.0)))
        child.parent = holder
        child.matrix_parent_inverse = Matrix.Translation((8.0, 0.0, 0.0))
        bpy.context.view_layer.update()
        apart = gate.check(baked, "T3", "prop")
        nested = gate.check(holder, "T3", "prop")

        def values(result: dict[str, Any]) -> dict[tuple[str, str | None], float | None]:
            return {(c["name"], c["view"]): c["value"] for c in result["checks"]}

        self.assertEqual(values(apart).keys(), values(nested).keys())
        for key, value in values(apart).items():
            other = values(nested)[key]
            if value is None or other is None:
                self.assertEqual(value, other, key)
            else:
                self.assertAlmostEqual(value, other, delta=1e-4 * max(1.0, abs(value)), msg=str(key))
        self.assertEqual(apart["passed"], nested["passed"])

    def test_tag_asset(self) -> None:
        cube = box()
        asset = gate.tag_asset([cube], tier="T2", kind="prop")
        self.assertRegex(asset, "^[0-9a-f]{16}$")
        self.assertEqual((cube["agent_tier"], cube["agent_kind"], cube["agent_asset_id"]), ("T2", "prop", asset))
        _ = gate.check(cube, "T2", "prop")
        conn = agent_labels.connect()
        try:
            row = conn.execute("SELECT tier, kind FROM assets WHERE asset_id=?", (asset,)).fetchone()
            results = conn.execute("SELECT count(*) FROM gate_results WHERE asset_id=?", (asset,)).fetchone()[0]
        finally:
            conn.close()
        self.assertEqual(tuple(row), ("T2", "prop"))
        self.assertGreater(results, 0)
        self.assertEqual(gate.tag_asset([cube], tier="T2", kind="prop", asset_id="hero_cube"), "hero_cube")
        with self.assertRaisesRegex(ValueError, "tier"):
            _ = gate.tag_asset([cube], tier="T4", kind="prop")

    def test_uv_overlap_by_material(self) -> None:
        """
        Faces of different materials share no texels, and a tiling material's (most of its faces'
        UVs outside the 0-1 square) overlap by design: neither counts; vegetation's overlap is
        reported, not judged.
        """
        def two_cubes(name: str, *, split: bool = False, tile: bool = False) -> bpy.types.Object:
            bm = bmesh.new()
            for x in (-1.0, 1.0):
                cut_cube(bm, matrix=Matrix.Translation((x, 0.0, 0.0)))  # their UV islands lie on one another
            layer = bm.loops.layers.uv.active
            assert layer is not None
            for face in bm.faces:
                face.material_index = 1 if split and face.calc_center_median().x > 0.0 else 0
                for loop in face.loops:
                    if tile:
                        loop[layer].uv = (loop[layer].uv.x * 4.0 + 1.0, loop[layer].uv.y * 4.0)
            obj = linked(name, bm)
            mesh = obj.data
            assert isinstance(mesh, bpy.types.Mesh)
            for n in range(2):
                mesh.materials.append(bpy.data.materials.new(f"{name}{n}"))
            return obj

        stacked = gate.check(two_cubes("Stacked"), "T3", "prop", record=False)
        self.assertIs(verdict(stacked, "uv_overlap"), False)  # one material: its faces overlap each other
        apart = gate.check(two_cubes("Apart", split=True), "T3", "prop", record=False)
        self.assertIs(verdict(apart, "uv_overlap"), True)
        self.assertEqual(found(apart, "uv_overlap")[0]["value"], 0.0)
        tiled = gate.check(two_cubes("Tiled", tile=True), "T3", "prop", record=False)
        self.assertIs(verdict(tiled, "uv_overlap"), True)
        self.assertEqual(found(tiled, "uv_overlap")[0]["detail"]["tiling"], ["Tiled0"])
        leaves = gate.check(two_cubes("Leaves"), "T3", "vegetation", record=False)
        self.assertIsNone(verdict(leaves, "uv_overlap"))
        self.assertGreater(found(leaves, "uv_overlap")[0]["value"], 0.5)  # still reported

    def test_asset_id_follows_the_hierarchy(self) -> None:
        """
        One asset has one id whichever of its objects a caller names: a tagged ancestor's id is
        its descendants', and an untagged root takes the one id its descendants carry (the labels
        panel tags the topmost parent; the gates are given the meshes).
        """
        scene = bpy.context.scene
        assert scene is not None

        def rig(name: str) -> tuple[bpy.types.Object, list[bpy.types.Object]]:
            root = bpy.data.objects.new(name, None)
            scene.collection.objects.link(root)
            meshes: list[bpy.types.Object] = []
            for part in ("Body", "Hair"):
                obj = bpy.data.objects.new(f"{name}_{part}", bpy.data.meshes.new(f"{name}_{part}"))
                scene.collection.objects.link(obj)
                obj.parent = root
                meshes.append(obj)
            return root, meshes

        rig_a, meshes_a = rig("A")
        tagged = gate.tag_asset(rig_a, tier="T1", kind="character")  # the panel tags the topmost parent
        self.assertEqual(gate.asset_of(meshes_a), tagged)
        rig_b, meshes_b = rig("B")
        first = gate.tag_asset(meshes_b, tier="T1", kind="character")  # a gate tagged the meshes first
        self.assertEqual(gate.tag_asset(rig_b, tier="T1", kind="character"), first)
        level = bpy.data.objects.new("Level", None)
        scene.collection.objects.link(level)
        rig_a.parent = level
        rig_b.parent = level
        self.assertEqual(gate.asset_of(meshes_a), tagged)  # the nearest tagged ancestor
        self.assertNotIn(gate.asset_of(level), {tagged, first})  # two ids below: neither is the level's

    def test_record_sheets(self) -> None:
        """A tagged asset's diagnostic sheet and encoder panels, written under the store's sheets
        folder and recorded for the triage app and the taste critic."""
        cube = box()
        with self.assertRaisesRegex(ValueError, "objects"):
            _ = gate.record_sheets([cube], views=["front"], size=64)  # not tagged
        asset = gate.tag_asset([cube], tier="T2", kind="prop")
        with self.assertRaisesRegex(ValueError, "size"):
            _ = gate.record_sheets([cube], size=8)
        with self.assertRaisesRegex(ValueError, "view"):
            _ = gate.record_sheets([cube], views=["sideways"], size=64)
        sheets = agent_labels.labels_dir() / "sheets"
        self.assertEqual(list(sheets.rglob("*")) if sheets.exists() else [], [])  # the refusals wrote nothing
        names = sorted(obj.name for obj in bpy.data.objects)
        found = gate.record_sheets([cube], views=["front", "right"], size=64)
        self.assertEqual(found["asset_id"], asset)
        folder = Path(found["folder"])
        self.assertTrue(folder.is_relative_to(sheets.resolve()))
        self.assertTrue(Path(found["diagnostic"]).is_file())
        listing = json.loads(Path(found["panels"]).read_text(encoding="utf-8"))
        self.assertEqual(sorted((p["pass"], p["view"]) for p in listing["panels"]),
                         [("CLAY", "front"), ("CLAY", "right"), ("TOON", "front"), ("TOON", "right")])
        conn = agent_labels.connect()
        try:
            rows = conn.execute("SELECT id, kind, path FROM sheets WHERE asset_id = ? ORDER BY id", (asset,)).fetchall()
        finally:
            conn.close()
        self.assertEqual([(row[1], row[2]) for row in rows],
                         [("diagnostic", found["diagnostic"]), ("panels", found["panels"])])
        self.assertEqual(found["sheets"], {"diagnostic": rows[0][0], "panels": rows[1][0]})
        self.assertEqual(sorted(obj.name for obj in bpy.data.objects), names)  # the scene is unchanged

    def test_check_refuses_bad_input(self) -> None:
        cube = box()
        with self.assertRaisesRegex(ValueError, "tier"):
            _ = gate.check(cube, "T4", "prop")
        with self.assertRaisesRegex(ValueError, "kind"):
            _ = gate.check(cube, "T3", "car")
        with self.assertRaisesRegex(TypeError, "objects"):
            _ = gate.check("Box", "T3", "prop")  # pyright: ignore[reportArgumentType]
        with self.assertRaisesRegex(ValueError, "texture_size"):
            _ = gate.check(cube, "T3", "prop", texture_size=0)
        with self.assertRaisesRegex(ValueError, "character_height"):
            _ = gate.check(cube, "T3", "prop", character_height=-1.0)
        with self.assertRaisesRegex(ValueError, "thresholds"):
            _ = gate.check(cube, "T3", "prop", thresholds={"bogus": 1.0})
        empty = bpy.data.objects.new("Empty", None)
        with self.assertRaisesRegex(ValueError, "objects"):
            _ = gate.check(empty, "T3", "prop")  # no mesh in it


if __name__ == "__main__":
    _ = unittest.main()
