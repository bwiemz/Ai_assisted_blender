# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false

"""The hero base character (agent.hero.base_character, face_loops, topology_hash) and gate's
hero_topology check."""

import json
import math
import os
import tempfile
import unittest
from pathlib import Path
from typing import Any, ClassVar, cast, override
from unittest import mock

import bmesh
import bpy
import numpy as np
import numpy.typing as npt
from agent import gate, hero, parts, skin, toon
from agent.hero import character
from agent.retopo.templates import LANDMARKS as FACE_LANDMARKS

Floats = npt.NDArray[np.float64]


def mesh_of(obj: bpy.types.Object) -> bpy.types.Mesh:
    mesh = obj.data
    assert isinstance(mesh, bpy.types.Mesh)
    return mesh


def positions(obj: bpy.types.Object) -> Floats:
    mesh = mesh_of(obj)
    co = np.zeros(len(mesh.vertices) * 3)
    mesh.vertices.foreach_get("co", co)
    return co.reshape(-1, 3)


def copy_of(obj: bpy.types.Object) -> bpy.types.Object:
    """A copy of ``obj`` with its own mesh, in the scene."""
    copy = cast(bpy.types.Object, obj.copy())
    copy.data = cast(bpy.types.Mesh, mesh_of(obj).copy())
    scene = bpy.context.scene
    assert scene is not None
    scene.collection.objects.link(copy)
    return copy


class HeroCharacterTest(unittest.TestCase):
    """One base character, built once: each test reads it, or changes a copy."""

    built: ClassVar[dict[str, Any]]
    labels: ClassVar[tempfile.TemporaryDirectory[str]]
    old_labels: ClassVar[str | None]

    @classmethod
    @override
    def setUpClass(cls) -> None:
        cls.labels = tempfile.TemporaryDirectory()
        cls.old_labels = os.environ.get("BLENDER_AGENT_LABELS")
        os.environ["BLENDER_AGENT_LABELS"] = str(Path(cls.labels.name) / "labels")
        _ = bpy.ops.wm.read_factory_settings(use_empty=True)
        cls.built = dict(hero.base_character())

    @classmethod
    @override
    def tearDownClass(cls) -> None:
        if cls.old_labels is None:
            os.environ.pop("BLENDER_AGENT_LABELS", None)
        else:
            os.environ["BLENDER_AGENT_LABELS"] = cls.old_labels
        cls.labels.cleanup()

    @property
    def obj(self) -> bpy.types.Object:
        return bpy.data.objects[cast(str, self.built["mesh"])]

    @property
    def armature(self) -> bpy.types.Object:
        return bpy.data.objects[cast(str, self.built["armature"])]

    def test_base_character(self) -> None:
        """The joined base at 1.65 m with its landmarks, parts, face normals and toon look, rigged,
        skinned (no vertex over 8 bones), its elbows not collapsing at 120 degrees, correctives on
        shoulders, elbows, hips and knees, and its topology recorded."""
        obj, armature = self.obj, self.armature
        self.assertEqual(sorted(self.built), ["armature", "eyes", "landmarks", "mesh", "topology"])
        self.assertEqual((obj.name, obj.type, armature.type), ("Hero", "MESH", "ARMATURE"))
        co = positions(obj)
        self.assertAlmostEqual(float(co[:, 2].max() - co[:, 2].min()), 1.65, places=3)
        # Landmarks: the face template's names and the body's, symmetric side to side.
        marks = cast(dict[str, int], self.built["landmarks"])
        self.assertEqual(cast(Any, obj["agent_landmarks"]).to_dict(), marks)
        self.assertTrue(set(FACE_LANDMARKS) <= set(marks), sorted(set(FACE_LANDMARKS) - set(marks)))
        self.assertTrue({"shoulder_L", "wrist_L", "hip_L", "waist_L", "chest_L", "knee_L", "ankle_L", "heel_L",
                         "crotch"} <= set(marks))
        for name, index in marks.items():
            if name.endswith("_L"):
                with self.subTest(landmark=name):
                    left, right = co[index], co[marks[name[:-2] + "_R"]]
                    self.assertGreater(left[0], 0.0)
                    np.testing.assert_allclose(left * (-1.0, 1.0, 1.0), right, atol=2e-3)
        self.assertGreater(co[marks["crown"], 2], co[marks["chin"], 2])
        self.assertGreater(co[marks["chin"], 2], co[marks["shoulder_L"], 2])
        self.assertGreater(co[marks["shoulder_L"], 2], co[marks["hip_L"], 2])
        self.assertGreater(co[marks["knee_L"], 2], co[marks["ankle_L"], 2])
        # Parts from the bones, and the face.
        found = {p["name"] for p in parts.summary(obj)["parts"]}
        self.assertTrue({"head", "face", "neck", "torso", "arm_L", "arm_R", "hand_L", "leg_L", "foot_L"} <= found,
                        sorted(found))
        # The face: its shading normals from an ellipsoid, then the toon look with a face SDF.
        self.assertTrue(mesh_of(obj).has_custom_normals)
        settings = toon.settings_of(obj)
        assert settings is not None
        self.assertEqual(settings.face_group, "face")
        self.assertIsNotNone(settings.sdf)
        image = bpy.data.images[cast(str, settings.sdf)]
        self.assertIsNotNone(image.packed_file)  # kept with the .blend
        # Rigged and skinned.
        self.assertIn("pelvis", cast(bpy.types.Armature, armature.data).bones)
        weights = skin.check_weights(obj, armature, max_influences=8)
        self.assertEqual((weights["over_influence_verts"], weights["zero_weight_verts"]), (0, 0), weights)
        # The elbows bent to 120 degrees from straight: the base's rest pose already bends them.
        bones = cast(bpy.types.Armature, armature.data).bones
        elbows: dict[str, tuple[str, float]] = {}
        for side in ("l", "r"):
            upper, lower = bones[f"upperarm_{side}"], bones[f"lowerarm_{side}"]
            rest = math.degrees((upper.tail_local - upper.head_local).angle(lower.tail_local - lower.head_local))
            elbows[f"lowerarm_{side}"] = ("flex", 120.0 - rest)
        bent = skin.check_deformation(obj, armature, {"elbow_120": elbows})
        self.assertEqual(bent["poses"]["elbow_120"]["collapsed_faces"], 0, bent["poses"]["elbow_120"])
        # The joints' shapes: a pose driver for each on both sides, and a shape key for each of its poses.
        keys = mesh_of(obj).shape_keys
        assert keys is not None
        names = [block.name for block in keys.key_blocks]
        self.assertEqual(len([n for n in names if n.startswith("build_")]), 20)
        joints = {f"{joint}_{side}": [f"rbf_{joint}_{side}_{pose}" for pose in poses]
                  for joint, (_bone, _reach, poses) in hero.character.CORRECTIVES.items() for side in ("l", "r")}
        self.assertEqual({joint[:-2] for joint in joints}, {"shoulder", "elbow", "hip", "knee"})
        self.assertEqual({n for n in names if n.startswith("rbf_")}, {n for made in joints.values() for n in made})
        drivers = cast(dict[str, str], cast(Any, armature["agent_rbf"]).to_dict())
        self.assertEqual(sorted(drivers), sorted(joints))
        for name, value in drivers.items():
            spec = json.loads(value)
            self.assertEqual([pose["shape_key"] for pose in spec["poses"]], [None, *joints[name]], name)
            self.assertEqual(spec["mesh"], obj.name)
        # The topology, recorded for the gate.
        self.assertEqual(self.built["topology"], hero.topology_hash(obj))
        self.assertEqual(cast(Any, obj["agent_hero"]).to_dict(), {"topology": self.built["topology"]})
        self.assertEqual(len(cast(str, self.built["topology"])), 64)

    def test_joints_keep_their_form(self) -> None:
        """Bent far, the skin round a joint stretches less and crushes fewer faces than its weights alone would have it."""
        obj, armature = self.obj, bpy.data.objects[cast(str, self.built["armature"])]
        keys = mesh_of(obj).shape_keys
        assert keys is not None
        shapes = [block for block in keys.key_blocks if block.name.startswith("rbf_")]
        poses = {name: skin.ROM_HUMANOID[name] for name in ("arms_up", "arms_forward", "hip_flex_90", "knee_bend_140")}
        now = skin.check_deformation(obj, armature, poses)["poses"]
        for block in shapes:
            block.mute = True
        try:
            plain = skin.check_deformation(obj, armature, poses)["poses"]
        finally:
            for block in shapes:
                block.mute = False
        for name in poses:
            with self.subTest(pose=name):
                self.assertLess(now[name]["p99_stretch"], plain[name]["p99_stretch"], (now[name], plain[name]))
                self.assertLessEqual(now[name]["collapsed_faces"], plain[name]["collapsed_faces"])

    def test_face_part_holds_the_mouth_and_chin(self) -> None:
        """The face runs from below the chin to the forehead: every face around the mouth, chin,
        nose and eyes is in part ``face``, whichever bone the skin gave it."""
        obj, mesh = self.obj, mesh_of(self.obj)
        marks = cast(dict[str, int], self.built["landmarks"])
        face = parts.mask(obj, "face")
        names = parts.names(obj)
        ids = np.zeros(len(mesh.polygons), dtype=np.int64)
        for number, name in names.items():
            ids[parts.mask(obj, name)] = number
        corner_verts = np.zeros(len(mesh.loops), dtype=np.int64)
        mesh.loops.foreach_get("vertex_index", corner_verts)
        totals = np.zeros(len(mesh.polygons), dtype=np.int64)
        mesh.polygons.foreach_get("loop_total", totals)
        face_of_corner = np.repeat(np.arange(len(mesh.polygons)), totals)
        # Not the forehead's landmark: the face's top edge runs through it.
        for mark in ("chin", "lip_top", "lip_bottom", "mouth_corner_L", "mouth_corner_R", "nose_tip", "eye_inner_L",
                     "eye_outer_R"):
            with self.subTest(landmark=mark):
                around = np.unique(face_of_corner[corner_verts == marks[mark]])
                self.assertGreater(len(around), 0)
                self.assertTrue(face[around].all(), sorted({names[int(i)] for i in ids[around]}))

    def test_the_neck_is_no_part_of_the_face(self) -> None:
        """Else it is shaded by the face's shadow map, and the chin casts no shadow on it."""
        obj, mesh = self.obj, mesh_of(self.obj)
        marks = cast(dict[str, int], self.built["landmarks"])
        middle = np.zeros(3 * len(mesh.polygons), dtype=np.float32)
        mesh.polygons.foreach_get("center", cast(Any, middle))
        middle = middle.reshape(-1, 3)
        front, back, mouth = (np.array(mesh.vertices[marks[name]].co[:]) for name in ("neck_front", "neck_back", "lip_bottom"))
        away: npt.NDArray[np.float64] = np.linalg.norm(middle[:, :2] - 0.5 * (front + back)[:2], axis=1) / np.linalg.norm((front - back)[:2])
        on_the_neck = (away < 0.7) & (middle[:, 2] < mouth[2])
        self.assertTrue(on_the_neck.any())
        self.assertFalse((parts.mask(obj, "face") & on_the_neck).any())

    def test_head_turn_carries_the_face(self) -> None:
        """The head bone turned or nodded 30 degrees carries the lips, mouth corners and chin with
        it as one rigid piece: each lands within a tenth of its own travel of where the head's
        rigid motion puts it (the skin gave them to the neck's bones, shearing the mouth). The neck
        it turns over neither collapses a face nor overstretches an edge."""
        obj, armature = self.obj, self.armature
        marks = cast(dict[str, int], self.built["landmarks"])
        watched = ("lip_top", "lip_bottom", "mouth_corner_L", "mouth_corner_R", "chin")
        index = [marks[m] for m in watched]
        world = np.array(obj.matrix_world, dtype=np.float64)
        rest = positions(obj)[index] @ world[:3, :3].T + world[:3, 3]
        rig_pose = armature.pose
        assert rig_pose is not None
        head = rig_pose.bones["head"]
        mode = head.rotation_mode
        head.rotation_mode = 'XYZ'
        depsgraph = bpy.context.evaluated_depsgraph_get()
        try:
            for motion, axis in (("nod", 0), ("turn", 1)):
                with self.subTest(motion=motion):
                    angles = [0.0, 0.0, 0.0]
                    angles[axis] = math.radians(30.0)
                    head.rotation_euler = angles
                    depsgraph.update()
                    evaluated = obj.evaluated_get(depsgraph)
                    posed_mesh = evaluated.to_mesh()
                    assert posed_mesh is not None
                    try:
                        co = np.zeros(len(posed_mesh.vertices) * 3)
                        posed_mesh.vertices.foreach_get("co", co)
                    finally:
                        evaluated.to_mesh_clear()
                    posed = co.reshape(-1, 3)[index] @ world[:3, :3].T + world[:3, 3]
                    to_world = np.array(armature.matrix_world, dtype=np.float64)
                    rigid_m = (to_world @ np.array(head.matrix, dtype=np.float64)
                               @ np.linalg.inv(np.array(head.bone.matrix_local, dtype=np.float64))
                               @ np.linalg.inv(to_world))
                    rigid = rest @ rigid_m[:3, :3].T + rigid_m[:3, 3]
                    travel = np.linalg.norm(rigid - rest, axis=1)
                    off = np.linalg.norm(posed - rigid, axis=1)
                    self.assertTrue((travel > 0.01).all(), dict(zip(watched, travel.round(4).tolist())))
                    self.assertTrue((off < 0.1 * travel).all(),
                                    dict(zip(watched, (off / travel).round(3).tolist())))
        finally:
            head.rotation_euler = (0.0, 0.0, 0.0)
            head.rotation_mode = mode
            depsgraph.update()
        for motion in ("twist", "flex"):
            with self.subTest(neck=motion):
                pose = skin.check_deformation(obj, armature, {motion: {"head": (motion, 30.0)}})["poses"][motion]
                self.assertEqual((pose["collapsed_faces"], pose["overstretched_edges"]), (0, 0), pose)

    def test_uvs_pass_gate_one(self) -> None:
        """The base's own UVs pass Gate 1: the body's and the head's atlases packed into one, no
        face sharing texels with another, every island at one texel density."""
        report = gate.check(self.obj, "T1", "character", record=False)
        checks = {c["name"]: c for c in report["checks"]}
        for name in ("uv_overlap", "texel_spread"):
            with self.subTest(check=name):
                self.assertIs(checks[name]["passed"], True, checks[name])

    def test_shaded_smooth(self) -> None:
        """The whole base is shaded smooth, the bundled head (flat) too: every face, and one normal
        for all corners at the crown, an ear's top, the chin and the jaw's angle."""
        mesh = mesh_of(self.obj)
        smooth = np.zeros(len(mesh.polygons), dtype=bool)
        mesh.polygons.foreach_get("use_smooth", smooth)
        self.assertEqual(int((~smooth).sum()), 0)
        corner_verts = np.zeros(len(mesh.loops), dtype=np.int64)
        mesh.loops.foreach_get("vertex_index", corner_verts)
        normals = np.zeros(len(mesh.loops) * 3)
        mesh.corner_normals.foreach_get("vector", normals)
        normals = normals.reshape(-1, 3)
        marks = cast(dict[str, int], self.built["landmarks"])
        for mark in ("crown", "ear_top_L", "chin", "jaw_angle_L"):
            with self.subTest(landmark=mark):
                at = normals[corner_verts == marks[mark]]
                self.assertLess(float(np.linalg.norm(at - at.mean(axis=0), axis=1).max()), 1e-3)

    def test_face_loops(self) -> None:
        """Around each eye and the mouth at least 3 concentric loops, and no 5+ pole inside the eye
        loops; a mesh without the landmarks is refused."""
        loops = hero.face_loops(self.obj)
        self.assertEqual(sorted(loops), ["eye_loops", "mouth_loops", "poles_in_face"])
        for side in ("L", "R"):
            self.assertGreaterEqual(loops["eye_loops"][side], 3, loops)
            self.assertEqual(loops["poles_in_face"][f"eye_{side}"], 0, loops)
        self.assertGreaterEqual(loops["mouth_loops"], 3, loops)
        plain = bpy.data.objects.new("Plain", bpy.data.meshes.new("Plain"))
        with self.assertRaisesRegex(ValueError, "agent_landmarks"):
            _ = hero.face_loops(plain)
        with self.assertRaisesRegex(TypeError, "obj"):
            _ = hero.face_loops(cast(Any, "Hero"))

    def test_face_loops_names_bad_landmarks(self) -> None:
        """agent_landmarks that is not a mapping of names to vertex indices is refused by name, and
        a landmark given as True or False is no vertex (D52)."""
        copy = copy_of(self.obj)
        marks = cast(dict[str, int], self.built["landmarks"])
        try:
            for bad in ("chin", [1, 2], 7):
                copy["agent_landmarks"] = bad
                with self.subTest(landmarks=repr(bad)), self.assertRaisesRegex(ValueError, "agent_landmarks"):
                    _ = hero.face_loops(copy)
            copy["agent_landmarks"] = {**marks, "eye_inner_L": True}
            with self.assertRaisesRegex(ValueError, "eye_inner_L"):
                _ = hero.face_loops(copy)
        finally:
            bpy.data.objects.remove(copy)

    def test_closed_loops_list_each_vertex_once(self) -> None:
        """Each closed edge loop lists its vertices once (the first is not repeated at the end, which
        biased the mean distance picking the outermost loop) (D54)."""
        bm = bmesh.new()
        try:
            _ = bmesh.ops.create_uvsphere(bm, u_segments=12, v_segments=8, radius=1.0)
            found = character._closed_loops(bm)  # pyright: ignore[reportPrivateUsage]  (face_loops' own walk)
            self.assertEqual(len(found), 7)  # the latitude rings; meridians end at the poles
            for loop in found:
                self.assertEqual((len(loop), len(set(loop))), (12, 12))
        finally:
            bm.free()

    def test_topology_lock(self) -> None:
        """Sliding a key keeps the hash; deleting a face changes it, and gate.check fails
        hero_topology for a T1 character (only one carrying agent_hero is checked)."""
        copy = copy_of(self.obj)
        keys = mesh_of(copy).shape_keys
        assert keys is not None
        keys.key_blocks["build_weight"].value = 1.0
        self.assertEqual(hero.topology_hash(copy), self.built["topology"])

        def topology_check(obj: bpy.types.Object) -> dict[str, Any] | None:
            report = gate.check(obj, "T1", "character", record=False)
            return next((c for c in report["checks"] if c["name"] == "hero_topology"), None)

        kept = topology_check(copy)
        assert kept is not None
        self.assertIs(kept["passed"], True)
        bm = bmesh.new()
        try:
            bm.from_mesh(mesh_of(copy))
            bm.faces.ensure_lookup_table()
            bmesh.ops.delete(bm, geom=[bm.faces[0]], context='FACES_ONLY')
            bm.to_mesh(mesh_of(copy))
        finally:
            bm.free()
        self.assertNotEqual(hero.topology_hash(copy), self.built["topology"])
        broken = topology_check(copy)
        assert broken is not None
        self.assertIs(broken["passed"], False)
        self.assertEqual(broken["detail"]["objects"], [copy.name])
        del copy["agent_hero"]
        self.assertIsNone(topology_check(copy))
        with self.assertRaisesRegex(TypeError, "obj"):
            _ = hero.topology_hash(cast(Any, None))

    def test_refuses(self) -> None:
        """A bad height or name is refused, and leaves the scene as it was."""
        counts = (len(bpy.data.objects), len(bpy.data.meshes), len(bpy.data.armatures))
        cases: list[tuple[dict[str, Any], type[Exception], str]] = [
            ({"height": 0.0}, ValueError, "height"), ({"height": "tall"}, TypeError, "height"),
            ({"name": ""}, TypeError, "name")]
        for kwargs, error, pattern in cases:
            with self.subTest(**kwargs), self.assertRaisesRegex(error, pattern):
                _ = hero.base_character(**kwargs)
        self.assertEqual((len(bpy.data.objects), len(bpy.data.meshes), len(bpy.data.armatures)), counts)


class HeroNamesTest(unittest.TestCase):
    """base_character never takes over datablocks another character owns."""

    @override
    def setUp(self) -> None:
        labels = tempfile.TemporaryDirectory()
        self.addCleanup(labels.cleanup)
        old = os.environ.get("BLENDER_AGENT_LABELS")
        self.addCleanup(lambda: os.environ.__setitem__("BLENDER_AGENT_LABELS", old) if old is not None
                        else os.environ.pop("BLENDER_AGENT_LABELS", None))
        os.environ["BLENDER_AGENT_LABELS"] = str(Path(labels.name) / "labels")
        _ = bpy.ops.wm.read_factory_settings(use_empty=True)

    def test_names_never_overwrite(self) -> None:
        """After the first hero's mesh is renamed, a second one gets a rig, face SDF image and toon
        materials of its own (named the Blender way): the first's are left as they were."""
        first = hero.base_character()
        alice = bpy.data.objects[cast(str, first["mesh"])]
        alice.name = "Alice"
        rig = bpy.data.objects[cast(str, first["armature"])]
        settings = toon.settings_of(alice)
        assert settings is not None
        image = bpy.data.images[cast(str, settings.sdf)]
        width, height = cast(tuple[int, int], tuple(cast(Any, image.size)))  # the stubs give size no indexing
        count = width * height * image.channels
        pixels = np.zeros(count, dtype=np.float32)
        image.pixels.foreach_get(pixels)
        bones = len(cast(bpy.types.Armature, rig.data).bones)
        materials = {m.name for m in mesh_of(alice).materials if m is not None}

        second = hero.base_character()
        new = bpy.data.objects[cast(str, second["mesh"])]
        self.assertNotEqual(second["armature"], first["armature"])
        self.assertIsNot(bpy.data.objects[cast(str, second["armature"])], rig)
        self.assertEqual((rig.name, len(cast(bpy.types.Armature, rig.data).bones)), (first["armature"], bones))
        skinned = [m for m in alice.modifiers if isinstance(m, bpy.types.ArmatureModifier)]
        self.assertEqual([m.object for m in skinned], [rig])
        new_settings = toon.settings_of(new)
        assert new_settings is not None
        self.assertNotEqual(new_settings.sdf, settings.sdf)
        self.assertIsNotNone(image.packed_file)
        kept = np.zeros(count, dtype=np.float32)
        image.pixels.foreach_get(kept)
        np.testing.assert_array_equal(kept, pixels)
        self.assertTrue(materials.isdisjoint(m.name for m in mesh_of(new).materials if m is not None))
        self.assertEqual({m.name for m in mesh_of(alice).materials if m is not None}, materials)


class HeroSeamTest(unittest.TestCase):
    """The neck seam's shading, on a base built here."""

    @override
    def setUp(self) -> None:
        labels = tempfile.TemporaryDirectory()
        self.addCleanup(labels.cleanup)
        old = os.environ.get("BLENDER_AGENT_LABELS")
        self.addCleanup(lambda: os.environ.__setitem__("BLENDER_AGENT_LABELS", old) if old is not None
                        else os.environ.pop("BLENDER_AGENT_LABELS", None))
        os.environ["BLENDER_AGENT_LABELS"] = str(Path(labels.name) / "labels")
        _ = bpy.ops.wm.read_factory_settings(use_empty=True)

    def test_neck_seam_keeps_the_join_shading(self) -> None:
        """The neck bridge's shading normals are those join_neck set: the head is shaded smooth
        before the join, so nothing after it reinterprets the seam's custom normals (D73)."""
        seen: dict[str, Any] = {}
        real = character.join_neck  # pyright: ignore[reportPrivateLocalImportUsage]  (the join base_character makes, wrapped)

        def join(body: bpy.types.Object, head: bpy.types.Object, **kwargs: Any) -> dict[str, Any]:
            result = dict(real(body, head, **kwargs))
            mesh = mesh_of(bpy.data.objects[cast(str, result["object"])])
            obj = bpy.data.objects[cast(str, result["object"])]
            totals = np.zeros(len(mesh.polygons), dtype=np.int64)
            mesh.polygons.foreach_get("loop_total", totals)
            face_of = np.repeat(np.arange(len(totals)), totals)
            seen["corners"] = np.flatnonzero(np.isin(face_of, parts.faces_of(obj, "neck")))
            normals = np.zeros(len(mesh.loops) * 3)
            mesh.corner_normals.foreach_get("vector", normals)
            seen["normals"] = normals.reshape(-1, 3)[seen["corners"]]
            return result

        with mock.patch.object(character, "join_neck", join):
            built = hero.base_character(name="Seam")
        mesh = mesh_of(bpy.data.objects[cast(str, built["mesh"])])
        normals = np.zeros(len(mesh.loops) * 3)
        mesh.corner_normals.foreach_get("vector", normals)
        now = normals.reshape(-1, 3)[seen["corners"]]
        cosines = np.clip((now * cast(Floats, seen["normals"])).sum(axis=1), -1.0, 1.0)
        self.assertLess(float(np.degrees(np.arccos(cosines)).max()), 1.0)


if __name__ == "__main__":
    _ = unittest.main()
