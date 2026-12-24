# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""Ragdoll bodies, joint limits, cloth masks and their engine JSON (``agent.rig.physics``)."""

import json
import math
import tempfile
import unittest
from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast, override

import bpy
import numpy as np
from agent import export, rig, sculpt, skin, toon
from agent.mocap import character
from agent.mocap.physics import SEGMENT_MASS
from agent.rig import physics
from mathutils import Matrix, Vector
from test_rig_builder import humanoid

#: ``test_rig_builder.humanoid``'s limb cylinders' radii.
LIMB_RADIUS = {"upperarm": 0.045, "forearm": 0.038, "thigh": 0.075, "calf": 0.055}


def mannequin() -> tuple[bpy.types.Object, bpy.types.Object]:
    """The primitive humanoid, remeshed, on the UE mannequin rig and skinned to it (as test_skin does)."""
    body = humanoid()
    sculpt.remesh(body, 0.015)
    arm = rig.build_rig(rig.markers_from_mesh(body))
    skin.bind(body, arm, max_influences=4)
    return arm, body


def default_slots(arm: bpy.types.Object) -> dict[str, str]:
    """The bones the default ragdoll puts bodies on, by part."""
    ch = character.characterize(arm)
    spine = ch.chain("spine")
    slots = {"hips": ch.bone("hips"), "spine": spine[0], "chest": spine[-1], "head": ch.bone("head"),
             **{f"{part}_{side}": ch.bone(f"{part}_{side}")
                for side in "lr" for part in ("upperarm", "forearm", "thigh", "calf")}}
    return {slot: str(bone) for slot, bone in slots.items()}


def strip(name: str, path: list[tuple[float, float, float]], width: float = 0.04) -> bpy.types.Object:
    """A ribbon of quads along ``path`` (in the XZ plane), ``width`` deep in Y, with its first
    rung in the vertex group ``top``."""
    verts = [(x, y, z) for x, _, z in path for y in (-width / 2, width / 2)]
    faces = [(2 * i, 2 * i + 1, 2 * i + 3, 2 * i + 2) for i in range(len(path) - 1)]
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    obj.vertex_groups.new(name="top").add([0, 1], 1.0, 'REPLACE')
    return obj


def skirt(rows: int = 10, ring: int = 24, top: float = 1.0, bottom: float = 0.5,
          radius: float = 0.2) -> bpy.types.Object:
    """An open tube from a waist ring (vertex group ``waist``) down to a hem, ``rows`` rows of quads."""
    verts = [(radius * math.cos(2 * math.pi * k / ring), radius * math.sin(2 * math.pi * k / ring),
              top + (bottom - top) * r / rows) for r in range(rows + 1) for k in range(ring)]
    faces = [(r * ring + k, r * ring + (k + 1) % ring, (r + 1) * ring + (k + 1) % ring, (r + 1) * ring + k)
             for r in range(rows) for k in range(ring)]
    mesh = bpy.data.meshes.new("Skirt")
    mesh.from_pydata(verts, [], faces)
    obj = bpy.data.objects.new("Skirt", mesh)
    bpy.context.collection.objects.link(obj)
    obj.vertex_groups.new(name="waist").add(list(range(ring)), 1.0, 'REPLACE')
    return obj


def point_floats(obj: bpy.types.Object, name: str) -> np.ndarray:
    mesh = cast(bpy.types.Mesh, obj.data)
    attribute = cast(bpy.types.FloatAttribute, mesh.attributes[name])
    values = np.zeros(len(mesh.vertices))
    attribute.data.foreach_get("value", values)
    return values


class RagdollTest(unittest.TestCase):

    @override
    def setUp(self) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)

    def test_ragdoll_mannequin(self) -> None:
        arm, body = mannequin()
        slots = default_slots(arm)
        bodies = physics.ragdoll(arm, body)
        self.assertEqual(len(bodies), 12)
        self.assertEqual({b.bone for b in bodies}, set(slots.values()))
        self.assertAlmostEqual(sum(b.mass for b in bodies), 70.0, delta=1e-6)
        by_bone = {b.bone: b for b in bodies}
        self.assertAlmostEqual(by_bone[slots["thigh_l"]].mass, 70.0 * SEGMENT_MASS["thigh"], delta=1e-6)
        # The hand rides the forearm, the foot the calf.
        self.assertAlmostEqual(by_bone[slots["forearm_r"]].mass,
                               70.0 * (SEGMENT_MASS["forearm"] + SEGMENT_MASS["hand"]), delta=1e-6)
        self.assertAlmostEqual(by_bone[slots["calf_l"]].mass,
                               70.0 * (SEGMENT_MASS["calf"] + SEGMENT_MASS["foot"]), delta=1e-6)
        for slot, bone in slots.items():
            found = by_bone[bone]
            with self.subTest(slot=slot):
                self.assertEqual(found.shape, "CAPSULE")
                self.assertGreater(found.radius, 0.0)
                self.assertGreaterEqual(found.length, 0.0)
                part = slot.partition("_")[0]
                if part in LIMB_RADIUS:
                    self.assertLessEqual(found.radius, LIMB_RADIUS[part] * 1.1)
                    self.assertGreater(found.radius, LIMB_RADIUS[part] * 0.7)

        joints = physics.joint_limits(arm, bodies)
        by_child = {j.bone: j for j in joints}
        self.assertEqual(len(joints), 11)  # every body but the pelvis hangs from another
        self.assertNotIn(slots["hips"], by_child)
        expected = {
            "calf_l": ("thigh_l", "HINGE", 150.0, 0.0, 0.0),
            "forearm_r": ("upperarm_r", "HINGE", 145.0, 0.0, 0.0),
            "upperarm_l": ("chest", "CONE", 90.0, 70.0, 45.0),
            "thigh_r": ("hips", "CONE", 80.0, 45.0, 30.0),
            "spine": ("hips", "CONE", 30.0, 30.0, 20.0),
            "chest": ("spine", "CONE", 30.0, 30.0, 20.0),
            "head": ("chest", "CONE", 45.0, 45.0, 30.0),
        }
        for child, (parent, kind, swing1, swing2, twist) in expected.items():
            joint = by_child[slots[child]]
            with self.subTest(joint=child):
                self.assertEqual((joint.parent, joint.kind, joint.swing1, joint.swing2, joint.twist),
                                 (slots[parent], kind, swing1, swing2, twist))

    def test_ragdoll_options(self) -> None:
        arm, body = mannequin()
        slots = default_slots(arm)
        boxes = physics.ragdoll(arm, body, shape="BOX", total_mass=50.0)
        self.assertEqual({b.shape for b in boxes}, {"BOX"})
        self.assertAlmostEqual(sum(b.mass for b in boxes), 50.0, delta=1e-6)
        # A chosen hand takes its own share from the forearm; the rest goes to the pelvis.
        ch = character.characterize(arm)
        hand = str(ch.bone("hand_l"))
        chosen = physics.ragdoll(arm, body, bones=[slots["hips"], slots["forearm_l"], hand])
        masses = {b.bone: b.mass for b in chosen}
        self.assertAlmostEqual(masses[hand], 70.0 * SEGMENT_MASS["hand"], delta=1e-6)
        self.assertAlmostEqual(masses[slots["forearm_l"]], 70.0 * SEGMENT_MASS["forearm"], delta=1e-6)
        self.assertAlmostEqual(sum(masses.values()), 70.0, delta=1e-6)
        joints = {j.bone: j for j in physics.joint_limits(arm, chosen)}
        self.assertEqual(joints[slots["forearm_l"]].parent, slots["hips"])
        self.assertEqual(joints[hand].kind, "LOCKED")

    def test_ragdoll_bad_input(self) -> None:
        arm, body = mannequin()
        slots = default_slots(arm)
        with self.assertRaisesRegex(TypeError, "armature"):
            _ = physics.ragdoll(body, body)
        with self.assertRaisesRegex(TypeError, "mesh"):
            _ = physics.ragdoll(arm, arm)
        with self.assertRaisesRegex(TypeError, "bones"):
            _ = physics.ragdoll(arm, body, bones=cast(Any, "pelvis"))
        with self.assertRaisesRegex(ValueError, "nope"):
            _ = physics.ragdoll(arm, body, bones=[slots["hips"], "nope"])
        with self.assertRaisesRegex(ValueError, "bones"):
            _ = physics.ragdoll(arm, body, bones=[])
        with self.assertRaisesRegex(ValueError, "twice"):
            _ = physics.ragdoll(arm, body, bones=[slots["hips"], slots["hips"]])
        # A twist bone is no body segment: it would weigh nothing.
        with self.assertRaisesRegex(ValueError, "upperarm_twist_01_l"):
            _ = physics.ragdoll(arm, body, bones=[slots["hips"], slots["upperarm_l"], "upperarm_twist_01_l"])
        with self.assertRaisesRegex(ValueError, "shape"):
            _ = physics.ragdoll(arm, body, shape="SPHERE")
        with self.assertRaisesRegex(ValueError, "total_mass"):
            _ = physics.ragdoll(arm, body, total_mass=0.0)
        with self.assertRaisesRegex(TypeError, "total_mass"):
            _ = physics.ragdoll(arm, body, total_mass=cast(Any, "70"))
        # A failed call stores nothing.
        self.assertNotIn("agent_ragdoll", arm.keys())
        bodies = physics.ragdoll(arm, body)
        with self.assertRaisesRegex(ValueError, "bodies"):
            _ = physics.joint_limits(arm, [])
        with self.assertRaisesRegex(ValueError, "nope"):
            _ = physics.joint_limits(arm, [*bodies[:1], physics.Body("nope", "CAPSULE", (0.0, 0.0, 0.0), 0.1, 0.1, 1.0)])

    def test_physics_json_axes(self) -> None:
        arm, body = mannequin()
        bodies = physics.ragdoll(arm, body)
        joints = physics.joint_limits(arm, bodies)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "Body.physics.json"
            data = physics.export_physics(arm, bodies, joints, str(path), target="UE5")
            self.assertEqual(json.loads(path.read_text()), data)
        engine = export.to_engine("UE5")
        bones = cast(bpy.types.Armature, arm.data).bones
        calf = bones["calf_l"]
        knee = next(j for j in data["joints"] if j["bone"] == "calf_l")
        np.testing.assert_allclose(knee["position"], engine @ np.array(calf.head_local), atol=1e-6)
        pelvis = next(b for b in bodies if b.bone == "pelvis")
        written = next(b for b in data["bodies"] if b["bone"] == "pelvis")
        rest = np.array(bones["pelvis"].matrix_local)
        centre = rest[:3, :3] @ np.array(pelvis.center) + rest[:3, 3]
        np.testing.assert_allclose(written["center"], engine @ centre, atol=1e-6)
        self.assertAlmostEqual(written["radius"], 100.0 * pelvis.radius, places=6)
        self.assertAlmostEqual(written["length"], 100.0 * pelvis.length, places=6)
        self.assertAlmostEqual(written["mass"], pelvis.mass, places=9)
        np.testing.assert_allclose(written["axes"]["y"], engine @ np.array(rest[:3, 1]) / 100.0, atol=1e-6)
        # The knee's frame: unit axes, at right angles, twisting about the calf.
        twist, swing1, swing2 = (np.array(knee[k]) for k in ("twist_axis", "swing1_axis", "swing2_axis"))
        for axis in (twist, swing1, swing2):
            self.assertAlmostEqual(float(np.linalg.norm(axis)), 1.0, places=6)
        self.assertAlmostEqual(float(twist @ swing1), 0.0, places=6)
        self.assertAlmostEqual(float(twist @ swing2), 0.0, places=6)
        direction = engine @ np.array(calf.tail_local - calf.head_local)
        np.testing.assert_allclose(twist, direction / np.linalg.norm(direction), atol=1e-6)
        # A positive turn about the hinge axis, by Unreal's own quaternion algebra, bends the knee:
        # the foot goes back (Blender's +Y, Unreal's -Y).
        turn = Matrix.Rotation(math.radians(30.0), 3, cast(list[float], swing1.tolist()))
        bent = turn @ Vector(twist.tolist())
        self.assertLess(bent.y, twist[1] - 0.1)

    def test_export_asset_physics(self) -> None:
        arm, body = mannequin()
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(ValueError, "ragdoll"):
                _ = export.export_asset([body], target="UE5", out_dir=folder, lods=False, physics=True)
            with self.assertRaisesRegex(TypeError, "physics"):
                _ = export.export_asset([body], target="UE5", out_dir=folder, lods=False, physics=cast(Any, "yes"))
            _ = physics.ragdoll(arm, body)
            manifest = export.export_asset([body], target="UE5", out_dir=folder, lods=False, physics=True)
            self.assertEqual(manifest["physics"], f"{manifest['name']}.physics.json")
            data = json.loads((Path(folder) / manifest["physics"]).read_text())
            self.assertEqual(len(data["bodies"]), 12)
            self.assertEqual(len(data["joints"]), 11)  # joint_limits' defaults when none are stored
            self.assertEqual(data["target"], "UE5")
            script = (Path(folder) / manifest["script"]).read_text()
            self.assertIn(manifest["physics"], script)
            self.assertIn("not applied", script)
            _ = compile(script, manifest["script"], "exec")


    def test_physics_file_kept_in_step_with_the_manifest(self) -> None:
        arm, body = mannequin()
        _ = physics.ragdoll(arm, body)
        with tempfile.TemporaryDirectory() as folder:
            manifest = export.export_asset([body], target="UE5", out_dir=folder, lods=False, physics=True)
            sidecar = Path(folder) / manifest["physics"]
            sidecar.unlink()
            report = export.verify(manifest["manifest_path"])
            self.assertEqual([c["file"] for c in report["failed"]], [manifest["physics"]])
            _ = export.export_asset([body], target="UE5", out_dir=folder, lods=False, physics=True)
            self.assertTrue(sidecar.is_file())
            again = export.export_asset([body], target="UE5", out_dir=folder, lods=False)  # without physics now
            self.assertNotIn("physics", again)
            self.assertFalse(sidecar.exists())
            report = export.verify(again["manifest_path"])
            self.assertTrue(report["ok"], report["failed"])

    def test_export_asset_bad_ragdoll_makes_nothing(self) -> None:
        """A stored ragdoll naming a bone the rig no longer has is refused before the export makes
        the LOD levels it asked for: the scene is as it was."""
        arm, body = mannequin()
        bodies = physics.ragdoll(arm, body)
        _ = physics.joint_limits(arm, bodies)
        data = arm.data
        assert isinstance(data, bpy.types.Armature)
        data.bones["calf_l"].name = "shin_l"
        before = sorted(o.name for o in bpy.data.objects)
        with tempfile.TemporaryDirectory() as folder, self.assertRaises(ValueError):
            _ = export.export_asset([body], target="UE5", out_dir=folder, lods=[1.0, 0.5], physics=True)
        self.assertEqual(sorted(o.name for o in bpy.data.objects), before)


class ClothMaskTest(unittest.TestCase):

    @override
    def setUp(self) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)

    def test_cloth_mask(self) -> None:
        obj = skirt(rows=10, ring=24)
        name = physics.cloth_mask(obj, pinned_group="waist")
        self.assertEqual(name, "cloth_max_distance")
        values = point_floats(obj, name).reshape(11, 24)
        np.testing.assert_allclose(values[0], 0.0)
        rows = values.mean(axis=1)
        self.assertTrue(np.all(np.diff(rows) > 0.0), rows)
        np.testing.assert_allclose(values[-1], 0.15, atol=1e-6)
        self.assertLessEqual(float(values.max()), float(np.float32(0.15)))  # a float attribute holds 32 bits
        mesh = cast(bpy.types.Mesh, obj.data)
        colour = cast(bpy.types.FloatColorAttribute, mesh.color_attributes["ClothMask"])
        self.assertEqual((colour.domain, colour.data_type), ('POINT', 'FLOAT_COLOR'))
        rgba = np.zeros(len(mesh.vertices) * 4)
        colour.data.foreach_get("color", rgba)
        rgba = rgba.reshape(-1, 4)
        np.testing.assert_allclose(rgba[:, 0], values.ravel() / 0.15, atol=1e-6)
        np.testing.assert_allclose(rgba[:, 1:3], 0.0)
        np.testing.assert_allclose(rgba[:, 3], 1.0)

    def test_cloth_mask_is_geodesic(self) -> None:
        # A ribbon up 1 m, across 5 cm and back down: its far end is 5 cm from the pinned end
        # in space and 2.05 m from it along the cloth, the most free.
        up = [(0.0, 0.0, z / 10.0) for z in range(11)]
        down = [(0.05, 0.0, 1.0 - z / 10.0) for z in range(11)]
        obj = strip("Ribbon", [*up, *down])
        name = physics.cloth_mask(obj, pinned_group="top", max_distance=0.3, attribute="free")
        values = point_floats(obj, name)
        self.assertEqual(name, "free")
        self.assertAlmostEqual(float(values[-1]), 0.3, places=6)
        self.assertAlmostEqual(float(values[0]), 0.0, places=9)
        self.assertTrue(np.all(np.diff(values[::2]) > 0.0))

    def test_cloth_mask_bad_input(self) -> None:
        obj = skirt()
        _ = obj.vertex_groups.new(name="empty")
        with self.assertRaisesRegex(TypeError, "mesh"):
            _ = physics.cloth_mask(cast(Any, bpy.data.objects.new("Empty", None)), pinned_group="waist")
        with self.assertRaisesRegex(ValueError, "nope"):
            _ = physics.cloth_mask(obj, pinned_group="nope")
        with self.assertRaisesRegex(ValueError, "empty"):
            _ = physics.cloth_mask(obj, pinned_group="empty")
        with self.assertRaisesRegex(ValueError, "max_distance"):
            _ = physics.cloth_mask(obj, pinned_group="waist", max_distance=0.0)
        with self.assertRaisesRegex(ValueError, "attribute"):
            _ = physics.cloth_mask(obj, pinned_group="waist", attribute="")
        mesh = cast(bpy.types.Mesh, obj.data)
        self.assertNotIn("cloth_max_distance", mesh.attributes)
        self.assertNotIn("ClothMask", mesh.color_attributes)


def with_material(obj: bpy.types.Object, name: str, faces: Sequence[int] | None = None) -> None:
    """Give ``obj`` a slot of material ``name`` (made when missing), on ``faces`` (default all)."""
    material = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    mesh = cast(bpy.types.Mesh, obj.data)
    mesh.materials.append(material)
    index = len(mesh.materials) - 1
    for polygon in mesh.polygons:
        if faces is None or polygon.index in faces:
            polygon.material_index = index


class ClothExportTest(unittest.TestCase):

    @override
    def setUp(self) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)

    def test_export_cloth(self) -> None:
        # A skirt whose upper half is the body's material, moved 1 m along X: the cloth is the
        # lower half's vertices (those of its faces, the seam row included), in Unreal's axes and
        # centimetres, each with its max distance and a backstop of the same radius.
        obj = skirt(rows=10, ring=24)
        obj.location.x = 1.0
        with_material(obj, "Body")
        with_material(obj, "Cloth", faces=range(5 * 24, 10 * 24))
        _ = physics.cloth_mask(obj, pinned_group="waist", max_distance=0.2)
        bpy.context.view_layer.update()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "Skirt.cloth.json"
            data = physics.export_cloth([obj], str(path), cloths={"Cloth": "skirt"})
            self.assertEqual(json.loads(path.read_text()), data)
        self.assertEqual((data["format"], data["version"], data["target"]), ("agent.cloth", 1, "UE5"))
        self.assertEqual(len(data["cloths"]), 1)
        cloth = data["cloths"][0]
        self.assertEqual((cloth["material"], cloth["preset"], cloth["lod"]), ("Cloth", "skirt", 0))
        self.assertEqual(len(cloth["points"]), 6 * 24)
        mesh = cast(bpy.types.Mesh, obj.data)
        local = np.array([v.co for v in mesh.vertices])[5 * 24:]
        world = local + np.array([1.0, 0.0, 0.0])
        np.testing.assert_allclose(np.array(cloth["points"]), world @ export.to_engine("UE5").T, atol=1e-4)
        values = point_floats(obj, "cloth_max_distance")[5 * 24:]
        np.testing.assert_allclose(cloth["max_distance"], values * 100.0, atol=1e-4)
        np.testing.assert_allclose(cloth["backstop"], cloth["max_distance"])
        self.assertGreater(min(cloth["max_distance"]), 0.0)  # its seam row is below the pinned waist
        # Without a file, the same data.
        self.assertEqual(physics.export_cloth([obj], None, cloths={"Cloth": "skirt"}), data)

    def test_export_cloth_leaves_the_outline_out(self) -> None:
        # A toon outline shell (agent.toon's modifier, here a Solidify of its name) is left out of
        # the cloth as the exporter leaves it out of the files, and shown again afterwards.
        obj = skirt(rows=10, ring=24)
        with_material(obj, "Cloth")
        _ = physics.cloth_mask(obj, pinned_group="waist", max_distance=0.2)
        shell = cast(bpy.types.SolidifyModifier, obj.modifiers.new("AgentOutline", 'SOLIDIFY'))
        shell.thickness = 0.002
        self.assertEqual(toon.outline_modifier(obj), shell)  # bpy wraps each access anew: equal, not the same
        bpy.context.view_layer.update()
        data = physics.export_cloth([obj], None, cloths={"Cloth": "skirt"})
        self.assertEqual(len(data["cloths"][0]["points"]), len(cast(bpy.types.Mesh, obj.data).vertices))
        self.assertTrue(shell.show_viewport)

    def test_export_cloth_with_shape_keys(self) -> None:
        # A skirt with a shape key at 1 (flared 30 % along X). With no modifier but its skinning
        # (and outline), FBX keeps the keys and writes the stored positions, so the cloth takes
        # those; with another modifier shown, FBX writes the evaluated mesh, keys applied, and so
        # does the cloth (the exporter's rule, engines._rest_mesh).
        obj = skirt(rows=10, ring=24)
        with_material(obj, "Cloth")
        _ = physics.cloth_mask(obj, pinned_group="waist", max_distance=0.2)
        _ = obj.shape_key_add(name="Basis")
        flare = obj.shape_key_add(name="Flare", from_mix=False)
        for index in range(len(flare.data)):
            cast(bpy.types.ShapeKeyPoint, cast(object, flare.data[index])).co.x *= 1.3
        flare.value = 1.0
        bpy.context.view_layer.update()
        stored = np.array([v.co for v in cast(bpy.types.Mesh, obj.data).vertices])
        engine = export.to_engine("UE5").T
        data = physics.export_cloth([obj], None, cloths={"Cloth": "skirt"})
        np.testing.assert_allclose(np.array(data["cloths"][0]["points"]), stored @ engine, atol=1e-4)
        displace = cast(bpy.types.DisplaceModifier, obj.modifiers.new("Still", 'DISPLACE'))
        displace.strength = 0.0
        bpy.context.view_layer.update()
        data = physics.export_cloth([obj], None, cloths={"Cloth": "skirt"})
        np.testing.assert_allclose(np.array(data["cloths"][0]["points"]), stored * [1.3, 1.0, 1.0] @ engine, atol=1e-4)

    def test_export_cloth_refuses(self) -> None:
        obj = skirt()
        with_material(obj, "Cloth")
        bare = skirt()
        with_material(bare, "Bare")
        with self.assertRaisesRegex(ValueError, "cloth_max_distance"):  # no mask yet
            _ = physics.export_cloth([obj], None, cloths={"Cloth": "skirt"})
        _ = physics.cloth_mask(obj, pinned_group="waist")
        with self.assertRaisesRegex(ValueError, "Nowhere"):
            _ = physics.export_cloth([obj], None, cloths={"Nowhere": "skirt"})
        with self.assertRaisesRegex(ValueError, "preset"):
            _ = physics.export_cloth([obj], None, cloths={"Cloth": "cape"})
        with self.assertRaisesRegex(ValueError, "cloths"):
            _ = physics.export_cloth([obj], None, cloths={})
        with self.assertRaisesRegex(TypeError, "cloths"):
            _ = physics.export_cloth([obj], None, cloths=cast(Any, ["Cloth"]))
        with self.assertRaisesRegex(ValueError, "target"):
            _ = physics.export_cloth([obj], None, cloths={"Cloth": "skirt"}, target="UNITY")
        with self.assertRaisesRegex(TypeError, "objects"):
            _ = physics.export_cloth([cast(Any, bpy.data.objects.new("Empty", None))], None, cloths={"Cloth": "skirt"})
        with self.assertRaisesRegex(ValueError, "Bare"):  # its faces have the material but no mask
            _ = physics.export_cloth([obj, bare], None, cloths={"Cloth": "skirt", "Bare": "scarf"})

    def test_export_asset_cloth(self) -> None:
        arm, body = mannequin()
        with_material(body, "Coat")
        group = body.vertex_groups.new(name="pinned")
        mesh = cast(bpy.types.Mesh, body.data)
        group.add([v.index for v in mesh.vertices if v.co.z > 1.0], 1.0, 'REPLACE')
        _ = physics.cloth_mask(body, pinned_group="pinned")
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(ValueError, "cloth"):
                _ = export.export_asset([body], target="UNITY", out_dir=folder, lods=False, cloth={"Coat": "coat"})
            with self.assertRaisesRegex(TypeError, "cloth"):
                _ = export.export_asset([body], target="UE5", out_dir=folder, lods=False, cloth=cast(Any, "coat"))
            before = sorted(o.name for o in bpy.data.objects)
            with self.assertRaisesRegex(ValueError, "Nowhere"):  # refused before the LOD levels are made
                _ = export.export_asset([body], target="UE5", out_dir=folder, lods=[1.0, 0.5], cloth={"Nowhere": "coat"})
            self.assertEqual(sorted(o.name for o in bpy.data.objects), before)
            # Its refusals name the argument, cloth, not export_cloth's cloths.
            for given, kind, words in (({"Nowhere": "coat"}, ValueError, "cloth: no face"),
                                       ({"Coat": "cape"}, ValueError, "cloth: 'Coat''s preset"),
                                       ({}, ValueError, "cloth must name at least one material"),
                                       ({"Coat": 3}, TypeError, "cloth must map material names")):
                with self.subTest(cloth=given), self.assertRaisesRegex(kind, f"^{words}"):
                    _ = export.export_asset([body], target="UE5", out_dir=folder, lods=False, cloth=cast(Any, given))
            # A static asset has no skeletal mesh for the script to bind cloth to.
            crate = bpy.data.objects.new("Crate", bpy.data.meshes.new("Crate"))
            cast(bpy.types.Mesh, crate.data).from_pydata([(0, 0, 0), (1, 0, 0), (0, 1, 0)], [], [(0, 1, 2)])
            bpy.context.scene.collection.objects.link(crate)
            with_material(crate, "Coat")
            with self.assertRaisesRegex(ValueError, "^cloth: .*static"):
                _ = export.export_asset([crate], target="UE5", out_dir=folder, lods=False, cloth={"Coat": "coat"})
            self.assertEqual(sorted(p.name for p in Path(folder).iterdir()), [])
            manifest = export.export_asset([body], target="UE5", out_dir=folder, lods=False, cloth={"Coat": "coat"})
            self.assertEqual(manifest["cloth"], f"{manifest['name']}.cloth.json")
            data = json.loads((Path(folder) / manifest["cloth"]).read_text())
            self.assertEqual(len(data["cloths"][0]["points"]), len(mesh.vertices))
            self.assertEqual(data["cloths"][0]["preset"], "coat")
            script = (Path(folder) / manifest["script"]).read_text()
            self.assertIn(manifest["cloth"], script)
            _ = compile(script, manifest["script"], "exec")
        self.assertEqual(arm.type, 'ARMATURE')  # the skin's rig, which the export takes along


if __name__ == "__main__":
    unittest.main()
