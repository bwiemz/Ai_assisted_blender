# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# pyright: reportPrivateUsage=false, reportAttributeAccessIssue=false, reportOptionalMemberAccess=false
# pyright: reportOptionalSubscript=false, reportArgumentType=false, reportCallIssue=false

"""
``agent.checkup``: models with one known fault each, found, shown and mended; sound ones and what this build
makes itself, about which there is nothing to say; and the Check & Fix panel.
"""

import math
import tempfile
import unittest
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, override

import addon_utils
import bmesh
import bpy
import numpy as np
from agent import _mcp, checkup, interior
from agent import create as create_things
from mathutils import Matrix

#: What is wrong with the scenes of these tests, and not looked for.
_SCENE = {"NO_CAMERA", "NO_LIGHT", "NO_MATERIAL"}


def add(name: str, build: Callable[[bmesh.types.BMesh], object], *, smooth: bool = False) -> bpy.types.Object:
    bm = bmesh.new()
    _ = build(bm)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    if smooth:
        mesh.shade_smooth()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    bpy.context.view_layer.update()
    return obj


def ball(bm: bmesh.types.BMesh, radius: float = 1.0) -> dict[str, Any]:
    made = bmesh.ops.create_uvsphere(bm, u_segments=32, v_segments=16, radius=radius)
    bm.faces.ensure_lookup_table()
    return made


def cube(bm: bmesh.types.BMesh, at: Sequence[float] = (0.0, 0.0, 0.0), size: float = 1.0) -> None:
    _ = bmesh.ops.create_cube(bm, size=size, matrix=Matrix.Translation(at))


def tube(bm: bmesh.types.BMesh, *, caps: bool = False, depth: float = 20.0) -> None:
    _ = bmesh.ops.create_cone(bm, cap_ends=caps, segments=24, radius1=0.5, radius2=0.5, depth=depth)


def turn(bm: bmesh.types.BMesh, faces: Sequence[bmesh.types.BMFace]) -> None:
    _ = bmesh.ops.reverse_faces(bm, faces=faces)


class Case(unittest.TestCase):
    @override
    def setUp(self) -> None:
        _ = bpy.ops.wm.read_homefile(use_empty=True)

    def codes(self, *given: Any, **asked: Any) -> dict[str, int]:
        """How many of each there are."""
        return {item["code"]: item["count"] for item in checkup.look(*given, **asked)["findings"]
                if item["code"] not in _SCENE}

    def mend(self, obj: bpy.types.Object, code: str, count: int, *, safe: bool = True, **asked: Any) -> dict[str, Any]:
        """There is that and nothing else; it can be mended, and is."""
        self.assertEqual(self.codes(obj, **asked), {code: count})
        finding = next(item for item in checkup.look(obj, **asked)["findings"] if item["code"] == code)
        self.assertEqual(finding["safe"], safe)
        self.assertTrue(finding["fix"] and finding["title"] and finding["note"])
        done = checkup.fix("SAFE" if safe else [finding["id"]], objects=obj, **asked)
        self.assertEqual((done["fixed"], done["failed"]), ([finding["id"]], {}))
        self.assertEqual(self.codes(obj, **asked), {})
        return finding


class TestMeshes(Case):
    def test_sound(self) -> None:
        for smooth in (False, True):
            for use in checkup.USES:
                with self.subTest(use=use, smooth=smooth):
                    _ = bpy.ops.wm.read_homefile(use_empty=True)
                    obj = add("Ball", ball, smooth=smooth)
                    found = self.codes(obj, use=use)
                    self.assertLessEqual(set(found), {"FACETED", "NO_UV"}, found)
                    self.assertEqual("FACETED" in found, not smooth and use != "PRINT")

    def test_loose(self) -> None:
        def build(bm: bmesh.types.BMesh) -> None:
            _ = ball(bm), bm.verts.new((3.0, 0.0, 0.0))
            _ = bm.edges.new((bm.verts.new((3.0, 1.0, 0.0)), bm.verts.new((3.0, 2.0, 0.0))))

        obj = add("Loose", build, smooth=True)
        _ = self.mend(obj, "LOOSE", 3)
        self.assertEqual((len(obj.data.vertices), len(obj.data.edges)), (482, 992))

    def test_turned_in_part(self) -> None:
        obj = add("Turned", lambda bm: (ball(bm), turn(bm, bm.faces[100:120])), smooth=True)
        _ = self.mend(obj, "INSIDE_OUT", 20)
        self.assertTrue(all(face.normal.dot(face.center) > 0.0 for face in obj.data.polygons))

    def test_turned_all_over(self) -> None:
        obj = add("Inside Out", lambda bm: (ball(bm), turn(bm, bm.faces[:])), smooth=True)
        _ = self.mend(obj, "INSIDE_OUT", 512)
        self.assertTrue(all(face.normal.dot(face.center) > 0.0 for face in obj.data.polygons))

    def test_what_looks_inwards_and_is_meant(self) -> None:
        # The hollow of a hollow ball, a band with one side, and a room with something in it.
        def hollow(bm: bmesh.types.BMesh) -> None:
            _ = ball(bm)
            inner = ball(bm, 0.8)["verts"]
            turn(bm, list({face for vert in inner for face in vert.link_faces}))

        def band(bm: bmesh.types.BMesh) -> None:
            rim = []
            for i in range(24):
                angle = 2.0 * math.pi * i / 24
                for side in (-0.2, 0.2):
                    out = 1.0 + side * math.cos(angle / 2.0)
                    rim.append(bm.verts.new((out * math.cos(angle), out * math.sin(angle),
                                             side * math.sin(angle / 2.0))))
            for i in range(24):
                a, b = rim[2 * i:2 * i + 2]
                c, d = rim[2 * i + 2:2 * i + 4] if i < 23 else (rim[1], rim[0])
                _ = bm.faces.new((a, b, d, c))

        for build in (hollow, band):
            self.assertEqual(self.codes(add("Meant", build, smooth=True)), {})
        _ = bpy.ops.wm.read_homefile(use_empty=True)
        room = add("Room", lambda bm: (cube(bm, size=4.0), turn(bm, bm.faces[:])))
        self.assertEqual(self.codes(room), {"INSIDE_OUT": 6})
        _ = add("Chair", lambda bm: cube(bm, size=0.5))
        self.assertEqual(self.codes(room), {})

    def test_holes(self) -> None:
        def build(bm: bmesh.types.BMesh) -> None:
            _ = ball(bm)
            layer = bm.loops.layers.uv.new("UVMap")
            for face in bm.faces:
                for loop in face.loops:
                    loop[layer].uv = loop.vert.co.xy
            _ = bmesh.ops.delete(bm, geom=[bm.faces[200], bm.faces[300], bm.faces[301]], context='FACES')

        obj = add("Holes", build, smooth=True)
        _ = self.mend(obj, "HOLES", 3)
        self.assertEqual(len(obj.data.edges) - len(obj.data.polygons), 482 - 2)  # closed: V - E + F = 2
        uvs = np.array([tuple(item.vector) for item in obj.data.uv_layers[0].uv])
        verts = np.array([tuple(obj.data.vertices[loop.vertex_index].co.xy) for loop in obj.data.loops])
        self.assertLess(np.abs(uvs - verts).max(), 1e-5)  # the new faces go on with the map round them

    def test_ends_are_no_holes(self) -> None:
        obj = add("Pipe", tube, smooth=True)
        self.assertEqual(self.codes(obj), {})
        self.assertEqual(self.codes(obj, use="GAME"), {"NO_UV": 1})
        _ = self.mend(obj, "OPEN", 2, use="PRINT", safe=False)
        sheet = add("Sheet", lambda bm: bmesh.ops.create_grid(bm, x_segments=4, y_segments=4, size=0.1))
        _ = self.mend(sheet, "OPEN", 1, use="PRINT", safe=False)
        self.assertAlmostEqual(sheet.modifiers[0].thickness, 0.0016, places=6)

    def test_seams(self) -> None:
        def build(bm: bmesh.types.BMesh) -> None:
            cube(bm)
            _ = bmesh.ops.split_edges(bm, edges=bm.edges[:])

        obj = add("Split", build, smooth=True)
        _ = self.mend(obj, "NOT_JOINED", 12)
        self.assertEqual(len(obj.data.vertices), 8)
        self.assertTrue(all(edge.use_edge_sharp for edge in obj.data.edges))  # it looks as before
        custom = add("Imported", build, smooth=True)
        custom.data.normals_split_custom_set([(0.0, 0.0, 1.0)] * 24)
        _ = checkup.fix(objects=custom)
        self.assertEqual(len(custom.data.vertices), 8)
        self.assertTrue(all(corner.vector.z > 0.99 for corner in custom.data.corner_normals))

    def test_faces_too_many(self) -> None:
        def twice(bm: bmesh.types.BMesh) -> None:
            _ = ball(bm)
            _ = bmesh.ops.duplicate(bm, geom=bm.faces[50:60])

        def wall(bm: bmesh.types.BMesh) -> None:
            _ = bmesh.ops.create_grid(bm, x_segments=2, y_segments=1, size=1.0)
            up = bmesh.ops.extrude_face_region(bm, geom=bm.faces[:])["geom"]
            _ = bmesh.ops.translate(bm, verts=[v for v in up if isinstance(v, bmesh.types.BMVert)], vec=(0.0, 0.0, 1.0))
            _ = bmesh.ops.contextual_create(bm, geom=[v for v in bm.verts if abs(v.co.x) < 1e-6])
            _ = bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])

        def flat(bm: bmesh.types.BMesh) -> None:
            a, b, c, d, e = (bm.verts.new((*at, 0.0)) for at in ((0, 0), (1, 0), (1, 1), (0, 1), (0.5, 0)))
            _ = bm.faces.new((a, e, b)), bm.faces.new((a, b, c, d))

        for build, code, count, left in ((twice, "DOUBLED_FACES", 10, 512), (wall, "INSIDE_FACES", 1, 10),
                                         (flat, "ZERO_AREA", 1, 1)):
            with self.subTest(code=code):
                obj = add(code, build, smooth=code == "DOUBLED_FACES")
                _ = self.mend(obj, code, count)
                self.assertEqual(len(obj.data.polygons), left)
        # Two closed boxes that touch face to face are not a face there twice.
        self.assertEqual(self.codes(add("Bricks", lambda bm: (cube(bm), cube(bm, (1.0, 0.0, 0.0))))), {})

    def test_stray_bits(self) -> None:
        obj = add("Stray", lambda bm: (ball(bm), cube(bm, (1.4, 0.0, 0.0), 0.02)), smooth=True)
        _ = self.mend(obj, "STRAY", 1, safe=False)
        self.assertEqual(self.codes(add("Knob", lambda bm: (ball(bm), cube(bm, (1.0, 0.0, 0.0), 0.02)), smooth=True)),
                         {})

    def test_shading(self) -> None:
        obj = add("Can", lambda bm: tube(bm, caps=True, depth=2.0), smooth=True)
        _ = self.mend(obj, "BLURRED_CORNERS", 48)
        cap = next(face for face in obj.data.polygons if face.normal.z > 0.9)
        self.assertTrue(all(obj.data.corner_normals[i].vector.z > 0.99 for i in cap.loop_indices))
        self.assertEqual(self.codes(add("Head", bmesh.ops.create_monkey, smooth=True)), {"HOLES": 2})  # its nostrils
        faceted = add("Faceted", ball)
        _ = self.mend(faceted, "FACETED", 992, safe=False)

    def test_print(self) -> None:
        obj = add("Two", lambda bm: (cube(bm), cube(bm, (0.5, 0.3, 0.2))))
        self.assertEqual(self.codes(obj), {})
        self.assertIn("CROSSING", self.codes(obj, use="PRINT"))
        self.assertEqual(checkup.fix(["CROSSING:Two"], objects=obj, use="PRINT")["failed"], {})
        self.assertEqual(self.codes(obj, use="PRINT"), {})

        def thin(bm: bmesh.types.BMesh) -> None:
            _ = ball(bm, 0.05)
            inner = ball(bm, 0.0496)["verts"]
            turn(bm, list({face for vert in inner for face in vert.link_faces}))

        shell = add("Shell", thin, smooth=True)
        self.assertEqual(list(self.codes(shell, use="PRINT")), ["THIN"])
        self.assertEqual(self.codes(shell, use="PRINT", least_wall=0.2), {})
        bpy.context.scene.unit_settings.scale_length = 10.0
        self.assertEqual(self.codes(shell, use="PRINT"), {})

    def test_modifiers(self) -> None:
        # Half a cube, mirrored: what is seen is whole. What only a modifier brings about has no fix.
        def half(bm: bmesh.types.BMesh) -> None:
            cube(bm, (0.5, 0.0, 0.0))
            _ = bmesh.ops.delete(bm, geom=[face for face in bm.faces if face.normal.x < -0.9], context='FACES')

        obj = add("Half", half)
        self.assertEqual(self.codes(obj, use="PRINT"), {"OPEN": 1})
        _ = obj.modifiers.new("Mirror", 'MIRROR')
        self.assertEqual(self.codes(obj, use="PRINT"), {})
        whole = add("Whole", ball, smooth=True)
        whole.modifiers.new("Cut", 'MASK').vertex_group = whole.vertex_groups.new(name="Most").name
        whole.vertex_groups[0].add([i for i in range(482) if i != 200], 1.0, 'REPLACE')
        finding = next(item for item in checkup.look(whole)["findings"] if item["code"] == "HOLES")
        self.assertEqual((finding["fix"], finding["safe"], finding["shows"]), ("", False, False))
        self.assertIn("Cut", finding["note"])
        with self.assertRaisesRegex(ValueError, "needs a person"):
            _ = checkup.fix([finding["id"]])

    def test_shared_mesh(self) -> None:
        obj = add("First", lambda bm: (ball(bm), turn(bm, bm.faces[100:120])), smooth=True)
        for i in range(2):
            other = bpy.data.objects.new("Other", obj.data)
            other.location.x = 5.0 * (i + 1)
            bpy.context.scene.collection.objects.link(other)
        found = [item for item in checkup.look()["findings"] if item["code"] == "INSIDE_OUT"]
        self.assertEqual(len(found), 1)
        self.assertIn("2 more objects share it", found[0]["note"])
        _ = checkup.fix()
        self.assertEqual(self.codes(), {})
        self.assertEqual(obj.data.users, 3)


class TestObjects(Case):
    def box(self, name: str, at: Sequence[float] = (0.0, 0.0, 0.5), size: float = 1.0) -> bpy.types.Object:
        obj = add(name, lambda bm: cube(bm, size=size))
        obj.location = at
        bpy.context.view_layer.update()
        return obj

    def test_twice(self) -> None:
        first = self.box("First")
        copy = first.copy()
        copy.data = first.data.copy()
        bpy.context.scene.collection.objects.link(copy)
        self.assertEqual(self.codes(), {"TWICE": 1})
        self.assertEqual(checkup.fix()["fixed"], ["TWICE:First.001"])
        self.assertEqual([obj.name for obj in bpy.context.scene.objects], ["First"])

    def test_a_mesh_without_faces_does_not_stop_it(self) -> None:
        _ = self.box("Floor", (0.0, 0.0, -0.5))
        _ = self.box("Cup", (0.0, 0.0, 0.35), 0.2)
        self.assertEqual(self.codes(), {"FLOATING": 1})
        points = [(3.0, 0.0, -9.0), (4.0, 0.0, -9.0)]  # far below: nothing floats over it
        for name, vertices, edges in (("Path", points, [(0, 1)]), ("Points", points, []), ("Nothing", [], [])):
            bare = bpy.data.meshes.new(name)
            bare.from_pydata(vertices, edges, [])
            bpy.context.scene.collection.objects.link(bpy.data.objects.new(name, bare))
        around = self.box("Around")  # draws what is parented to it, not itself, and nothing is
        around.instance_type = 'FACES'
        findings = {(item["code"], item["object"]): item["title"] for item in checkup.look()["findings"]
                    if item["code"] not in _SCENE and item["object"] != "Around"}
        self.assertEqual(set(findings), {("FLOATING", "Cup"), ("LOOSE", "Path"), ("LOOSE", "Points"), ("NO_FACES", "Nothing")})
        self.assertEqual(findings["FLOATING", "Cup"], "Floats 25 cm above Floor")

    def test_floating_and_flickering(self) -> None:
        _ = self.box("Floor", (0.0, 0.0, -0.5))
        cup = self.box("Cup", (0.0, 0.0, 0.35), 0.2)
        finding = next(item for item in checkup.look()["findings"] if item["code"] == "FLOATING")
        self.assertEqual((finding["object"], finding["title"], finding["safe"]), ("Cup", "Floats 25 cm above Floor",
                                                                                  False))
        _ = checkup.fix(["FLOATING:Cup"])
        self.assertAlmostEqual(cup.location.z, 0.1, places=3)
        cup.location = (0.45, 0.0, -0.1)  # its top level with the floor
        bpy.context.view_layer.update()
        self.assertEqual(self.codes(), {"FLICKER": 1})
        _ = checkup.fix()
        self.assertEqual(self.codes(), {})
        self.assertLess((cup.location - bpy.data.objects["Floor"].location).length, 0.65)

    def test_what_nobody_sees_does_not_flicker(self) -> None:
        # Both stand on the ground, one in the other: their undersides are in one plane.
        _ = self.box("Block"), self.box("Post", (0.3, 0.2, 0.25), 0.5)
        self.assertEqual(self.codes(), {})

    def test_scale(self) -> None:
        obj = self.box("Box")
        for scale, code, use in (((1.0, 2.0, 1.0), "UNEVEN_SCALE", "RENDER"), ((-1.0, 1.0, 1.0), "MIRRORED_SCALE",
                                                                               "RENDER"),
                                 ((2.0, 2.0, 2.0), "SCALE", "PRINT")):
            with self.subTest(code=code):
                obj.scale = scale
                bpy.context.view_layer.update()
                before = [round(v, 4) for v in obj.dimensions]
                self.assertEqual(list(self.codes(obj, use=use)), [code] if use != "PRINT" else [])
                _ = checkup.fix(objects=obj, use="GAME" if use == "PRINT" else use)
                self.assertEqual(tuple(obj.scale), (1.0, 1.0, 1.0))
                self.assertEqual([round(v, 4) for v in obj.dimensions], before)
                self.assertEqual(self.codes(obj), {})
        obj.scale = (1.0, 2.0, 1.0)
        _ = obj.keyframe_insert("scale")
        self.assertEqual([item["fix"] for item in checkup.look(obj)["findings"] if item["code"] == "UNEVEN_SCALE"],
                         [""])

    def test_wrong_unit(self) -> None:
        obj = self.box("Speck", (0.0, 0.0, 0.0005), 0.001)
        child = self.box("Part", (0.0, 0.0, 0.0015), 0.001)
        child.parent = obj
        child.matrix_parent_inverse = obj.matrix_world.inverted()
        bpy.context.view_layer.update()
        finding = next(item for item in checkup.look()["findings"] if item["code"] == "TINY")
        self.assertEqual((finding["title"], finding["fix"]), ("Only 2 mm in size", "Make It 2 m"))
        _ = checkup.fix(["TINY:"])
        self.assertAlmostEqual(child.dimensions.x, 1.0, places=4)
        self.assertAlmostEqual((child.matrix_world.translation - obj.matrix_world.translation).z, 1.0, places=4)

    def test_game(self) -> None:
        obj = add("Heavy", lambda bm: bmesh.ops.create_icosphere(bm, subdivisions=6, radius=1.0), smooth=True)
        found = self.codes(use="GAME", budget=10_000)
        self.assertEqual(found, {"HEAVY": 20480, "NO_UV": 1})
        done = checkup.fix(["HEAVY:Heavy", "NO_UV:Heavy"], use="GAME", budget=10_000)
        self.assertEqual((done["failed"], self.codes(use="GAME", budget=10_000)), ({}, {}))
        self.assertEqual([modifier.type for modifier in obj.modifiers], ['DECIMATE'])
        cup = add("Can", lambda bm: tube(bm, caps=True, depth=2.0))
        cup.data.materials.append(bpy.data.materials.new("Used"))
        cup.data.materials.append(bpy.data.materials.new("Not"))
        found = self.codes(cup, use="GAME", engine="UNITY")
        self.assertEqual(found, {"NGONS": 2, "UNUSED_SLOTS": 1, "NO_UV": 1})
        _ = checkup.fix("ALL", objects=cup, use="GAME", engine="UNITY")
        self.assertEqual((len(cup.data.materials), self.codes(cup, use="GAME", engine="UNITY")), (1, {}))

    def test_pictures(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            there = Path(folder) / "textures" / "Bark.png"
            there.parent.mkdir()
            image = bpy.data.images.new("Bark", 8, 8)
            image.filepath_raw, image.file_format = str(there), 'PNG'
            image.save()
            bpy.data.images.remove(image)
            obj = self.box("Log")
            material = bpy.data.materials.new("Bark")
            obj.data.materials.append(material)
            node = material.node_tree.nodes.new("ShaderNodeTexImage")
            node.image = bpy.data.images.new("Bark", 8, 8)
            node.image.source, node.image.filepath = 'FILE', "/nowhere/bark.PNG"
            self.assertEqual(self.codes(), {"MISSING_PICTURE": 1, "NO_PICTURE_MAP": 1})
            finding = next(item for item in checkup.look()["findings"] if item["code"] == "MISSING_PICTURE")
            self.assertEqual(finding["fix"], "")  # this file is in no folder yet
            _ = bpy.ops.wm.save_as_mainfile(filepath=str(Path(folder) / "scene.blend"))
            self.assertEqual(sorted(checkup.fix()["fixed"]), ["MISSING_PICTURE:Log", "NO_PICTURE_MAP:Log"])
            self.assertEqual(self.codes(), {})
            self.assertEqual(Path(bpy.path.abspath(node.image.filepath)), there)
            _ = bpy.ops.wm.read_homefile(use_empty=True)

    def test_scene(self) -> None:
        self.assertEqual(checkup.look()["findings"], [])
        _ = self.box("Alone")
        report = checkup.look()
        self.assertEqual([item["id"] for item in report["findings"]], ["NO_MATERIAL:Alone", "NO_CAMERA:", "NO_LIGHT:"])
        self.assertEqual(report["counts"], {"PROBLEM": 0, "WARNING": 0, "TIP": 3})
        self.assertEqual(checkup.fix(["NO_CAMERA:", "NO_LIGHT:"])["failed"], {})
        self.assertIsNotNone(bpy.context.scene.camera)
        self.assertEqual(checkup.look("Alone")["objects"], 1)

    def test_show(self) -> None:
        obj = add("Turned", lambda bm: (ball(bm), turn(bm, bm.faces[100:120])), smooth=True)
        other = self.box("Other", (5.0, 0.0, 0.0))
        other.select_set(True)
        shown = checkup.show("INSIDE_OUT:Turned")
        self.assertEqual((shown["object"], shown["kind"], shown["count"]), ("Turned", "FACE", 20))
        middle = np.mean([tuple(obj.data.polygons[i].center) for i in range(100, 120)], axis=0)
        self.assertGreater(float(middle @ shown["side"]), 0.99 * float(np.linalg.norm(middle)))
        self.assertEqual(bpy.context.mode, 'EDIT_MESH')
        chosen = [face.index for face in bmesh.from_edit_mesh(obj.data).faces if face.select]
        self.assertEqual(chosen, list(range(100, 120)))
        with self.assertRaisesRegex(ValueError, "Object Mode"):
            _ = checkup.look()
        _ = bpy.ops.object.mode_set(mode='OBJECT')
        self.assertEqual(checkup.show("NO_MATERIAL"), {"object": "Turned", "kind": "OBJECT", "count": 2, "side": None})
        self.assertEqual(len(bpy.context.selected_objects), 2)

    def test_ignore(self) -> None:
        obj = self.box("Meant")
        obj.scale.y = 2.0
        bpy.context.view_layer.update()
        self.assertEqual(self.codes(), {"UNEVEN_SCALE": 1})
        self.assertEqual(checkup.ignore("UNEVEN_SCALE:Meant"), {"id": "UNEVEN_SCALE:Meant", "ignored": True})
        report = checkup.look()
        self.assertNotIn("UNEVEN_SCALE", {item["code"] for item in report["findings"]})
        self.assertEqual(report["ignored"], ["UNEVEN_SCALE:Meant"])
        _ = checkup.ignore("NO_CAMERA:"), checkup.ignore("UNEVEN_SCALE:Meant", on=False)
        self.assertEqual(checkup.look()["ignored"], ["NO_CAMERA:"])
        self.assertNotIn(checkup.IGNORED, obj)

    def test_errors(self) -> None:
        _ = self.box("Box")
        for wrong, why in ((lambda: checkup.look(use="GAMES"), "closest: 'GAME'"),
                           (lambda: checkup.look("Bix"), "closest: 'Box'"),
                           (lambda: checkup.look(3), "objects must be"),
                           (lambda: checkup.look(budget=0), "budget"), (lambda: checkup.look(least_wall="a"),
                                                                        "least_wall"),
                           (lambda: checkup.look(engine="CRY"), "engine"), (lambda: checkup.fix(3), "which must be"),
                           (lambda: checkup.fix(["HOLES:Box"]), "look again"), (lambda: checkup.fix("HOLES"),
                                                                                "look again"),
                           (lambda: checkup.ignore("Box"), "no finding's id")):
            with self.assertRaisesRegex((TypeError, ValueError), why):
                wrong()

    def test_outline_is_no_fault(self) -> None:
        """The toon look's outline is a second shell round the surface, turned inside out."""
        from agent import toon

        obj = add("Ball", ball, smooth=True)
        _ = toon.setup(obj)
        self.assertGreater(len(obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).data.polygons), len(obj.data.polygons))
        self.assertEqual(self.codes(), {})
        outline = toon.outline_modifier(obj)
        assert outline is not None
        self.assertTrue(outline.show_viewport)

    def test_a_face_keeps_its_mouth(self) -> None:
        from agent import retopo

        head = retopo.anime_head()
        self.assertNotIn("HOLES", self.codes())
        del head["agent_landmarks"]
        self.assertIn("HOLES", self.codes())

    def test_table(self) -> None:
        from agent.checkup._fixes import FIXES, MESH_FIXES
        from agent.checkup._mesh import MESH_CHECKS

        self.assertLessEqual(set(MESH_CHECKS) | set(FIXES) | set(MESH_FIXES), set(checkup.CHECKS))
        for code, check in checkup.CHECKS.items():
            self.assertTrue(check.levels and set(check.levels) <= set(checkup.USES), code)
            self.assertLessEqual(set(check.levels.values()), set(checkup.LEVELS))
            self.assertEqual(bool(check.fix), code in FIXES or code in MESH_FIXES, code)
            self.assertTrue(check.fix or not check.safe, code)


class TestOwnWork(Case):
    """There is nothing to say about what this build makes itself."""

    def test_things(self) -> None:
        for kind in ("FURNITURE", "ROOF", "STAIRS", "ARCH", "ROCK", "TREE", "RAILING", "BRIDGE", "CHARACTER", "HAIR", "GARMENT"):
            with self.subTest(kind=kind):
                _ = bpy.ops.wm.read_homefile(use_empty=True)
                worn = kind in {"HAIR", "GARMENT"}
                on = bpy.data.objects[create_things.make("CHARACTER")["object"]] if worn else None
                _ = create_things.make(kind, on=on)
                self.assertEqual(self.codes(), {})

    def test_rooms(self) -> None:
        for kind in ("KITCHEN", "BATHROOM", "LIVING_ROOM"):
            with self.subTest(kind=kind):
                _ = bpy.ops.wm.read_homefile(use_empty=True)
                _ = interior.room(kind)
                bpy.context.view_layer.update()
                self.assertEqual(self.codes(), {})


class TestTools(Case):
    def test_mcp(self) -> None:
        for i in range(15):
            add("Box", cube).location.x = 3.0 * i
        _ = add("Loose", lambda bm: (ball(bm), bm.verts.new((3.0, 0.0, 0.0))), smooth=True)
        bpy.data.objects["Loose"].location.y = 5.0
        told = _mcp.checkup(ignore=["NO_LIGHT:"])
        kinds = {kind["code"]: kind for kind in told["findings"]}
        self.assertEqual(set(kinds), {"LOOSE", "NO_MATERIAL", "NO_CAMERA", "FLOATING"})
        self.assertEqual((len(kinds["NO_MATERIAL"]["ids"]), kinds["NO_MATERIAL"]["more"]), (12, 4))
        self.assertEqual(told["ignored"], ["NO_LIGHT:"])
        done = _mcp.checkup("SAFE", options={"objects": ["Loose"]})
        self.assertEqual((done["fixed"], done["failed"], done["objects"]), (["LOOSE:Loose"], {}, 1))
        self.assertEqual(_mcp.checkup(["FLOATING"])["failed"], {})

    def test_panel(self) -> None:
        _ = addon_utils.enable("agent_bridge")
        self.addCleanup(addon_utils.disable, "agent_bridge")
        from agent_bridge import check_panel

        scene, ops = bpy.context.scene, bpy.ops.agent_bridge
        obj = add("Loose", lambda bm: (ball(bm), bm.verts.new((3.0, 0.0, 0.0)), turn(bm, bm.faces[100:120])),
                  smooth=True)
        obj.location.z = 1.0
        self.assertEqual(ops.check_fix(which="SAFE"), {'CANCELLED'})  # nothing was looked for yet
        self.assertEqual(ops.check(), {'FINISHED'})
        report = check_panel._reports[scene.name][0]
        self.assertEqual({item["code"] for item in report["findings"]} - _SCENE, {"LOOSE", "INSIDE_OUT"})
        self.assertEqual(check_panel._counted(report["counts"]), "1 problem, 1 warning, 3 tips")
        self.assertEqual(ops.check_show(which="INSIDE_OUT:Loose"), {'FINISHED'})
        self.assertEqual(bpy.context.mode, 'EDIT_MESH')
        self.assertEqual(ops.check_fix(which="INSIDE_OUT:Loose"), {'FINISHED'})
        self.assertEqual(bpy.context.mode, 'OBJECT')
        self.assertEqual(ops.check_ignore(which="NO_CAMERA:"), {'FINISHED'})
        self.assertEqual(ops.check_fix(which="SAFE"), {'FINISHED'})
        report = check_panel._reports[scene.name][0]
        self.assertEqual([item["id"] for item in report["findings"]], ["NO_MATERIAL:Loose", "NO_LIGHT:"])
        self.assertEqual(ops.check_ignore(which=""), {'FINISHED'})
        self.assertEqual(check_panel._reports[scene.name][0]["ignored"], [])
        scene.agent_check.what = "SELECTED"
        obj.select_set(False)
        with self.assertRaisesRegex(RuntimeError, "Select what"):
            _ = ops.check()
        obj.select_set(True)
        scene.agent_check.use = "GAME"
        scene.agent_check.budget = 100
        self.assertEqual(ops.check(), {'FINISHED'})
        self.assertIn("HEAVY:Loose", [item["id"] for item in check_panel._reports[scene.name][0]["findings"]])
        _ = bpy.ops.wm.read_homefile(use_empty=True)
        self.assertEqual(check_panel._reports, {})


if __name__ == "__main__":
    unittest.main()
