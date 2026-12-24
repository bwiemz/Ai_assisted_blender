# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# pyright: reportPrivateUsage=false, reportAttributeAccessIssue=false, reportOptionalMemberAccess=false
# pyright: reportArgumentType=false

"""
``agent.pointing``: what is selected, the viewpoint, what drawings are of and on, the faces meant,
nothing in the file changed by looking; the drawing reader on its own; and the Show the AI panel.
"""

import base64
import itertools
import math
import tempfile
import unittest
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any, override

import addon_utils
import bpy
import numpy as np
from agent import _drawn_from, _mcp, image, parts, pointing
from agent._eye import find_view, see
from agent._strokes import marks
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Vector

RED = (0.9, 0.1, 0.1)
Points = list[tuple[float, float]]


def ring(centre: tuple[float, float], radius: float, count: int = 60, tall: float = 1.0) -> Points:
    """A circle, a little more than closed."""
    turns = [2.08 * math.pi * k / (count - 1) for k in range(count)]
    return [(centre[0] + radius * math.cos(t), centre[1] + radius * tall * math.sin(t)) for t in turns]


def path(*corners: tuple[float, float], count: int = 20) -> Points:
    found: Points = []
    for a, b in itertools.pairwise(corners):
        found += [(a[0] + (b[0] - a[0]) * k / count, a[1] + (b[1] - a[1]) * k / count) for k in range(count)]
    return [*found, corners[-1]]


def space() -> bpy.types.SpaceView3D:
    areas = [area for area in bpy.context.window_manager.windows[0].screen.areas if area.type == 'VIEW_3D']
    return max(areas, key=lambda area: area.width).spaces.active


def stand(eye: Sequence[float], at: Sequence[float], kind: str = 'PERSP') -> None:
    """Put the 3D view's eye somewhere."""
    sight = space().region_3d
    away = Vector(eye) - Vector(at)
    sight.view_perspective, sight.view_location, sight.view_distance = kind, at, away.length
    sight.view_rotation = away.to_track_quat('Z', 'Y')


def layer(colour: tuple[float, float, float] = RED, name: str = "Note") -> bpy.types.AnnotationLayer:
    scene = bpy.context.scene
    if scene.annotation is None:
        scene.annotation = bpy.data.annotations.new("Notes")
    made = scene.annotation.layers.new(name)
    made.color = colour
    _ = made.frames.new(scene.frame_current)
    return made


def stroke(on: bpy.types.AnnotationLayer, points: Iterable[Sequence[float]]) -> bpy.types.AnnotationStroke:
    """Draw: 3D points stay in the scene, 2D ones (percent of the view) on the screen."""
    points = [tuple(point) for point in points]
    made = on.frames[0].strokes.new()
    made.display_mode = '3DSPACE' if len(points[0]) == 3 else '2DSPACE'
    made.points.add(len(points))
    for point, co in zip(made.points, points, strict=True):
        point.co = (*co, 0.0) if len(co) == 2 else co
    return made


def onto(points: Points) -> list[tuple[float, ...]]:
    """What the Annotate tool makes of a mouse path (shares of the view): places on the surfaces under it."""
    sight = see(find_view(1024))
    pixels = np.array(points) * (sight.view.width, sight.view.height)
    _part, _face, places, _normals = sight.at(pixels[:, 1].astype(int), pixels[:, 0].astype(int))
    return [tuple(place) for place in places if np.isfinite(place).all()]


def blocks() -> dict[str, list[str]]:
    kinds = ("objects", "meshes", "materials", "images", "annotations", "collections", "shape_keys")
    return {kind: sorted(block.name for block in getattr(bpy.data, kind)) for kind in kinds}


def sphere(name: str = "Ball", at: Sequence[float] = (0.0, 0.0, 0.0), segments: int = 64) -> bpy.types.Object:
    bpy.ops.mesh.primitive_uv_sphere_add(segments=segments, ring_count=segments // 2, radius=1.0, location=at)
    obj = bpy.context.object
    assert obj is not None
    obj.name = name
    return obj


def cube(name: str = "Box", at: Sequence[float] = (0.0, 0.0, 0.0), size: float = 2.0) -> bpy.types.Object:
    bpy.ops.mesh.primitive_cube_add(size=size, location=at)
    obj = bpy.context.object
    assert obj is not None
    obj.name = name
    return obj


def centres(obj: bpy.types.Object, faces: Iterable[int]) -> Any:
    return np.array([(obj.matrix_world @ obj.data.polygons[int(face)].center)[:] for face in faces])


class Clean(unittest.TestCase):
    @override
    def setUp(self) -> None:
        bpy.ops.wm.read_homefile(use_factory_startup=True)
        for obj in list(bpy.data.objects):
            bpy.data.objects.remove(obj)
        stand((0.0, -8.0, 0.0), (0.0, 0.0, 0.0))


class DrawingTest(unittest.TestCase):
    """The reader of drawings, without a scene."""

    def read(self, *strokes: Points) -> list[str]:
        return [mark.kind for mark in marks([np.array(points, dtype=np.float64) for points in strokes], 1200.0)]

    def test_kinds(self) -> None:
        self.assertEqual(self.read(ring((400, 300), 80)), ["CIRCLE"])
        self.assertEqual(self.read(path((200, 500), (500, 300)), path((450, 300), (500, 300), (490, 350))), ["ARROW"])
        self.assertEqual(self.read(path((200, 500), (500, 480))), ["LINE"])
        self.assertEqual(self.read(path((200, 200), (300, 300)), path((300, 200), (200, 300))), ["CROSS"])
        zigzag = [(300 + 12 * k, 300 + 70 * (k % 2)) for k in range(14)]
        self.assertEqual(self.read(path(*zigzag, count=6)), ["SCRIBBLE"])
        self.assertEqual(self.read([(300, 300), (301, 301)]), ["DOT"])

    def test_two_things_apart_are_two(self) -> None:
        self.assertEqual(sorted(self.read(ring((200, 200), 60), path((600, 600), (900, 500)))), ["CIRCLE", "LINE"])


class SelectionTest(Clean):
    def test_faces_in_edit_mode(self) -> None:
        ball = sphere()
        bpy.ops.object.mode_set(mode='EDIT')
        bpy.ops.mesh.select_all(action='DESELECT')
        bpy.ops.object.mode_set(mode='OBJECT')
        top = [face.index for face in ball.data.polygons if face.center.z > 0.8]
        for face in top:
            ball.data.polygons[face].select = True
        bpy.ops.object.mode_set(mode='EDIT')
        seen = pointing.look()
        self.assertEqual((seen["mode"], seen["active"]), ('EDIT', "Ball"))
        [told] = seen["selection"]
        self.assertEqual((told["object"], told["element"], told["count"], told["pieces"], told["remembered"]),
                         ("Ball", "FACE", len(top), 1, False))
        self.assertEqual(told["indices"], top[:200])
        self.assertGreater(told["normal"][2], 0.999)
        self.assertGreater(told["centre"][2], 0.8)
        area = sum(ball.data.polygons[face].area for face in top)
        self.assertAlmostEqual(told["area"], area, delta=0.001 * area)
        self.assertIn(f"{len(top)} faces of Ball selected", seen["summary"])
        [(obj, faces)] = pointing.target()
        self.assertEqual((obj, faces.tolist()), (ball, top))
        # A change made in Edit Mode counts at once.
        bpy.ops.mesh.select_all(action='SELECT')
        self.assertEqual(len(pointing.target()[0][1]), len(ball.data.polygons))
        self.assertEqual(ball.mode, 'EDIT')

    def test_what_edit_mode_left_is_said_to_be_old(self) -> None:
        box = cube()
        self.assertEqual(pointing.look()["selection"], [], "a new object's faces are all selected: that is the object")
        for face in box.data.polygons:
            face.select = face.index == 2
        [told] = pointing.look()["selection"]
        self.assertEqual((told["indices"], told["remembered"]), ([2], True))
        self.assertEqual([faces.tolist() for _obj, faces in pointing.target()], [[2]])

    def test_edges_vertices_points_and_bones(self) -> None:
        box = cube()
        for kind, element in (('EDGE', "EDGE"), ('VERT', "VERT")):
            bpy.ops.object.mode_set(mode='EDIT')
            bpy.ops.mesh.select_mode(type=kind)
            bpy.ops.mesh.select_all(action='DESELECT')
            bpy.ops.object.mode_set(mode='OBJECT')
            (box.data.edges if kind == 'EDGE' else box.data.vertices)[3].select = True
            bpy.ops.object.mode_set(mode='EDIT')
            [told] = pointing.look()["selection"]
            self.assertEqual((told["element"], told["indices"]), (element, [3]))
            bpy.ops.object.mode_set(mode='OBJECT')
        bpy.ops.curve.primitive_bezier_curve_add()
        bpy.ops.object.mode_set(mode='EDIT')
        [told] = pointing.look()["selection"]
        self.assertEqual((told["element"], told["names"]), ("POINT", ["spline 0, point 0", "spline 0, point 1"]))
        bpy.ops.object.mode_set(mode='OBJECT')
        bpy.ops.object.armature_add()
        bpy.ops.object.mode_set(mode='POSE')
        bpy.ops.pose.select_all(action='SELECT')
        [told] = pointing.look()["selection"]
        self.assertEqual((told["element"], told["names"], told["size"][2]), ("BONE", ["Bone"], 1.0))

    def test_parts_and_materials_are_named(self) -> None:
        box = cube()
        parts.assign(box, [None] * 4 + ["lid"] * 2)
        box.data.materials.append(bpy.data.materials.new("Oak"))
        for face in box.data.polygons:
            face.select = face.index == 4
        self.assertEqual(pointing.look()["selection"][0]["parts"], ["lid"])
        bpy.ops.object.mode_set(mode='EDIT')
        [told] = pointing.look()["selection"]
        self.assertEqual((told["parts"], told["materials"]), (["lid"], ["Oak"]))


class ViewTest(Clean):
    def test_the_views_middle_and_what_is_in_it(self) -> None:
        _ = cube("Near", (0.0, 0.0, 0.0)), cube("Behind", (0.0, 9.0, 0.0), 1.0), cube("Aside", (4.0, 2.0, 0.0), 1.0)
        for kind in ('PERSP', 'ORTHO'):
            stand((0.0, -8.0, 0.0), (0.0, 0.0, 0.0), kind)
            view = pointing.look()["view"]
            self.assertEqual((view["from"], view["live"], view["perspective"]), ("VIEWPORT", False, kind == 'PERSP'))
            self.assertEqual(view["looking_at"]["object"], "Near")
            self.assertEqual([round(value, 1) for value in view["looking_at"]["point"]], [0.0, -1.0, 0.0])
            self.assertEqual([round(value, 3) for value in view["direction"]], [0.0, 1.0, 0.0])
            self.assertEqual([entry["object"] for entry in view["objects"]], ["Near", "Aside"])

    def test_hidden_things_are_not_seen(self) -> None:
        box, _behind = cube("Near"), cube("Behind", (0.0, 5.0, 0.0))
        box.hide_set(True)
        self.assertEqual([entry["object"] for entry in pointing.look()["view"]["objects"]], ["Behind"])

    def test_through_the_camera(self) -> None:
        box = cube("Near", (0.4, 0.0, 0.2), 0.5)
        camera = bpy.data.objects.new("Camera", bpy.data.cameras.new("Camera"))
        bpy.context.collection.objects.link(camera)
        scene = bpy.context.scene
        scene.camera, camera.location, camera.rotation_euler = camera, (0.0, -6.0, 0.5), (math.radians(88), 0.0, 0.1)
        camera.data.shift_x, scene.render.resolution_x, scene.render.resolution_y = 0.1, 800, 600
        space().region_3d.view_perspective = 'CAMERA'
        bpy.context.view_layer.update()
        view = find_view(800)
        self.assertEqual((view.origin, view.width, view.height), ("CAMERA", 800, 600))
        for corner in box.bound_box:
            place = box.matrix_world @ Vector(corner)
            known = world_to_camera_view(scene, camera, place)
            [found], [depth] = view.project(np.array([place[:]]))
            np.testing.assert_allclose(found, (known.x * 800, (1.0 - known.y) * 600), atol=0.05)
            self.assertAlmostEqual(depth, known.z, places=4)

    def test_far_surfaces_close_together_do_not_mix(self) -> None:
        """A sheet a hand above the ground hides it, from half a kilometre."""
        bpy.ops.mesh.primitive_plane_add(size=300.0)
        bpy.context.object.name = "Ground"
        bpy.ops.mesh.primitive_plane_add(size=200.0, location=(0.0, 0.0, 0.1))
        bpy.context.object.name = "Sheet"
        space().clip_end = 5000.0
        stand((0.0, -300.0, 300.0), (0.0, 0.0, 0.0))
        sight = see(find_view(600))
        middle = sight.part[sight.view.height // 2 - 20:sight.view.height // 2 + 20, 280:320]
        self.assertEqual({sight.parts[part].owner.name for part in np.unique(middle)}, {"Sheet"})


class NoteTest(Clean):
    def test_a_ring_gives_the_faces_in_it(self) -> None:
        ball = sphere()
        _ = stroke(layer(), onto(ring((0.5, 0.5), 0.03, tall=1.5)))
        seen = pointing.look()
        [note] = seen["notes"]
        self.assertEqual((note["kind"], note["colour"], note["in_view"]), ("CIRCLE", "red", True))
        [on] = note["on"]
        self.assertEqual((on["object"], on["share"], on["within_a_face"]), ("Ball", 1.0, False))
        [(obj, faces)] = pointing.target()
        self.assertEqual((obj, on["count"]), (ball, len(faces)))
        view = find_view(1024)
        spots = view.project(centres(ball, range(len(ball.data.polygons))))[0] - (view.width / 2, view.height / 2)
        near = np.linalg.norm(spots, axis=1) / (0.03 * view.width)
        front = centres(ball, range(len(near)))[:, 1] < 0.0
        inner, outer = set(np.flatnonzero(front & (near < 0.85)).tolist()), set(np.flatnonzero(front & (near < 1.2)).tolist())
        self.assertGreater(len(inner), 10)
        self.assertLessEqual(inner, set(faces.tolist()))
        self.assertLessEqual(set(faces.tolist()), outer)
        self.assertLess(note["normal"][1], -0.99)
        self.assertAlmostEqual(note["centre"][1], -1.0, delta=0.03)
        self.assertIn("a red circle on Ball", seen["summary"])

    def test_from_behind_it_is_still_the_same_faces(self) -> None:
        _ = sphere()
        _ = stroke(layer(), onto(ring((0.5, 0.5), 0.03, tall=1.5)))
        before = set(pointing.target()[0][1].tolist())
        stand((1.0, 8.0, 1.0), (0.0, 0.0, 0.0))
        [note] = pointing.look()["notes"]
        self.assertEqual((note["kind"], note["in_view"]), ("CIRCLE", False))
        self.assertNotIn("box", note)
        after = set(pointing.target()[0][1].tolist())
        self.assertGreater(len(before & after) / len(before | after), 0.8)

    def test_a_small_ring_is_within_a_face(self) -> None:
        _ = cube()
        _ = stroke(layer(), onto(ring((0.5, 0.5), 0.02, tall=1.5)))
        [on] = pointing.look()["notes"][0]["on"]
        self.assertEqual((on["object"], on["count"], on["within_a_face"]), ("Box", 1, True))

    def test_an_arrow_points_from_one_thing_to_another(self) -> None:
        _ = cube("Left", (-2.0, 0.0, 0.0), 1.0), cube("Right", (2.0, 0.0, 0.0), 1.0)
        view = find_view(1024)
        [left, right, short] = (view.project(np.array([(x, -0.5, 0.0)]))[0][0] / (view.width, view.height)
                                for x in (-2.0, 2.0, 1.1))
        for tip, colour in ((right, RED), (short, (0.1, 0.2, 0.95))):
            on = layer(colour)
            tip = (float(tip[0]), float(tip[1]))
            # On the screen, as nothing lies under most of it.
            for points in (path((float(left[0]), float(left[1])), tip),
                           path((tip[0] - 0.04, tip[1] - 0.05), tip, (tip[0] - 0.04, tip[1] + 0.05))):
                _ = stroke(on, [(100.0 * x, 100.0 * (1.0 - y)) for x, y in points])
        notes = pointing.look()["notes"]
        self.assertEqual([(note["kind"], note["colour"], note["from"]["object"], note["to"]["object"]) for note in notes],
                         [("ARROW", "red", "Left", "Right"), ("ARROW", "blue", "Left", "Right")])
        [(obj, faces)] = pointing.target(2)
        self.assertEqual((obj.name, len(faces)), ("Right", 1))
        self.assertRaisesRegex(ValueError, "there is no note 3; there are 2", pointing.target, 3)
        self.assertRaises(TypeError, pointing.target, "1")

    def test_faces_are_the_objects_own_whatever_its_modifiers(self) -> None:
        ball = sphere(segments=16)
        faces = {(): 0, ('SUBSURF',): 0, ('MIRROR', 'SUBSURF'): 0, ('TRIANGULATE',): 0}
        where = onto(ring((0.5, 0.5), 0.045, tall=1.5))
        _ = stroke(layer(), where)
        plain = set(pointing.target()[0][1].tolist())
        for kinds in faces:
            ball.modifiers.clear()
            for kind in kinds:
                _ = ball.modifiers.new(kind, kind)
            bpy.context.view_layer.update()
            before = blocks()
            found = set(pointing.target()[0][1].tolist())
            self.assertEqual(blocks(), before)
            self.assertLess(max(found), len(ball.data.polygons))
            self.assertGreaterEqual(len(found & plain), 0.7 * len(plain), kinds)

    def test_copies_give_the_faces_of_what_is_copied(self) -> None:
        ball = sphere()
        group = bpy.data.collections.new("Group")
        group.objects.link(ball)
        bpy.context.collection.objects.unlink(ball)
        copies = bpy.data.objects.new("Copies", None)
        copies.instance_type, copies.instance_collection, copies.location = 'COLLECTION', group, (0.5, 0.0, 0.0)
        bpy.context.collection.objects.link(copies)
        bpy.context.view_layer.update()
        stand((0.5, -8.0, 0.0), (0.5, 0.0, 0.0))
        _ = stroke(layer(), onto(ring((0.5, 0.5), 0.03, tall=1.5)))
        [on] = pointing.look()["notes"][0]["on"]
        self.assertEqual((on["object"], on["copy_of"]), ("Copies", "Ball"))
        self.assertEqual(pointing.target()[0][0], ball)

    def test_in_edit_mode_with_nothing_selected_the_note_counts(self) -> None:
        ball = sphere()
        _ = stroke(layer(), onto(ring((0.5, 0.5), 0.03, tall=1.5)))
        known = pointing.target()[0][1].tolist()
        bpy.ops.object.mode_set(mode='EDIT')
        bpy.ops.mesh.select_all(action='DESELECT')
        self.assertEqual([(obj, faces.tolist()) for obj, faces in pointing.target()], [(ball, known)])

    def test_the_view_it_was_drawn_in_is_remembered(self) -> None:
        """A ring round a box, from the front, lands on the wall behind; from the side only its eye makes sense of it."""
        _ = cube("Box", (0.0, 0.0, 0.0), 1.0), cube("Wall", (0.0, 9.0, 0.0), 14.0)
        drawn = stroke(layer(), onto(ring((0.5, 0.5), 0.12, tall=1.5)))
        on = pointing.look()["notes"][0]["on"]
        self.assertEqual([(entry["object"], entry["meant"], entry["enclosed"] > 0.95) for entry in on],
                         [("Box", True, True), ("Wall", False, False)])
        self.assertEqual([(obj.name, len(faces)) for obj, faces in pointing.target()], [("Box", 6)])
        view = find_view(1024)
        _drawn_from._views[_drawn_from._key(drawn)] = view.seen
        self.assertTrue(pointing.look()["notes"][0]["in_view"], "the view has not changed")
        stand((8.0, -1.0, 2.0), (0.0, 0.0, 0.0))
        [note] = pointing.look()["notes"]
        self.assertEqual((note["kind"], note["in_view"], note["on"][0]["object"]), ("CIRCLE", False, "Box"))
        self.assertEqual(pointing.target()[0][0].name, "Box")

    def test_watching_tells_a_drawn_stroke_from_a_loaded_one(self) -> None:
        _ = cube()
        window = bpy.context.window_manager.windows[0]
        area = max((area for area in window.screen.areas if area.type == 'VIEW_3D'), key=lambda area: area.width)
        region = next(region for region in area.regions if region.type == 'WINDOW')
        on = layer()
        with bpy.context.temp_override(window=window, area=area, region=region):
            old = [stroke(on, path((k, 0.0), (k, 1.0))) for k in range(2)]
            _drawn_from.watch()
            new = stroke(on, path((5.0, 0.0), (5.0, 1.0)))
            _drawn_from.watch()
            _drawn_from.watch()
        self.assertEqual([_drawn_from.drawn_from(each) is None for each in (*old, new)], [True, True, False])

    def test_hidden_layers_and_rulers_are_not_notes(self) -> None:
        _ = cube()
        for name in ("Hidden", "Shown"):
            on = layer(name=name)
            _ = stroke(on, onto(ring((0.5, 0.5), 0.04, tall=1.5)))
            on.annotation_hide = name == "Hidden"
        self.assertEqual([note["layer"] for note in pointing.look()["notes"]], ["Shown"])
        self.assertEqual(pointing.clear_notes(), 1)
        self.assertEqual([len(on.frames[0].strokes) for on in bpy.context.scene.annotation.layers], [1, 0])
        self.assertEqual((pointing.look()["notes"], pointing.clear_notes()), ([], 0))


class LookTest(Clean):
    def test_without_a_hint_it_is_the_middle_of_the_view(self) -> None:
        self.assertEqual(pointing.target(), [])
        self.assertIsNone(pointing.look()["view"]["looking_at"])
        box = cube()
        self.assertEqual([(obj, len(faces)) for obj, faces in pointing.target()], [(box, 1)])

    def test_the_picture_shows_the_selection_and_the_notes(self) -> None:
        box = cube()
        for face in box.data.polygons:
            face.select = face.normal.y < -0.9
        bpy.ops.object.mode_set(mode='EDIT')
        _ = stroke(layer((0.0, 0.0, 1.0)), onto(ring((0.5, 0.5), 0.05, tall=1.5)))
        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder) / "view.png"
            seen = pointing.look(file, size=500)
            self.assertEqual(seen["picture"], str(file))
            pixels = image.read(file, origin="TOP")
        self.assertEqual(max(pixels.shape[:2]), 500)
        middle = pixels[pixels.shape[0] // 2, pixels.shape[1] // 2, :3]
        self.assertGreater(middle[0], 1.5 * middle[2], "the selected face is orange")
        blue = (pixels[..., 2] > 0.9) & (pixels[..., 0] < 0.1)
        rows, columns = np.nonzero(blue)
        left, top, right, bottom = seen["notes"][0]["box"]
        self.assertLessEqual(abs(columns.min() - left) + abs(columns.max() - right), 8)
        self.assertLessEqual(abs(rows.min() - top) + abs(rows.max() - bottom), 8)

    def test_looking_changes_nothing(self) -> None:
        ball = sphere(segments=16)
        _ = ball.shape_key_add(name="Basis"), ball.modifiers.new("Smooth", 'SUBSURF')
        _ = cube("Other", (3.0, 0.0, 0.0))
        _ = stroke(layer(), onto(ring((0.5, 0.5), 0.03, tall=1.5)))
        for mode in ('OBJECT', 'EDIT'):
            bpy.ops.object.mode_set(mode=mode)
            before = blocks(), sorted(obj.name for obj in bpy.context.selected_objects), bpy.context.object
            _ = pointing.look(), pointing.target()
            self.assertEqual((blocks(), sorted(obj.name for obj in bpy.context.selected_objects), bpy.context.object), before)

    def test_refusals(self) -> None:
        self.assertRaises(ValueError, pointing.look, size=100)
        self.assertRaises(TypeError, pointing.look, size="big")
        self.assertRaises(TypeError, pointing.look, 3)

    def test_mcp(self) -> None:
        _ = cube()
        found = _mcp.pointed_at(size=300)
        self.assertEqual(base64.b64decode(found["png_base64"])[:4], b"\x89PNG")
        self.assertNotIn("picture", found)
        self.assertNotIn("png_base64", _mcp.pointed_at(picture=False))


class PanelTest(Clean):
    @override
    def setUp(self) -> None:
        super().setUp()
        _ = addon_utils.enable("agent_bridge", default_set=False)

    @override
    def tearDown(self) -> None:
        addon_utils.disable("agent_bridge", default_set=False)

    def test_clear(self) -> None:
        self.assertFalse(bpy.ops.agent_bridge.point_clear.poll())
        _ = stroke(layer(), path((0.0, 0.0), (1.0, 1.0)))
        self.assertTrue(bpy.ops.agent_bridge.point_clear.poll())
        self.assertEqual(bpy.ops.agent_bridge.point_clear(), {'FINISHED'})
        self.assertFalse(bpy.ops.agent_bridge.point_clear.poll())

    def test_the_words_for_a_selection(self) -> None:
        from agent_bridge import pointing_panel

        self.assertEqual(pointing_panel._chosen(bpy.context), "")
        _ = cube()
        bpy.ops.object.mode_set(mode='EDIT')
        self.assertEqual(pointing_panel._chosen(bpy.context), "6 faces selected")


if __name__ == "__main__":
    import sys

    sys.argv = [__file__] + (sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    unittest.main()
