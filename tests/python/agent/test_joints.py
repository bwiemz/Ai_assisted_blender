# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""``agent.rig.joints``: the shapes a limb's skin takes when its joint bends."""

import math
import unittest
from typing import cast, override

import bpy
import numpy as np
import numpy.typing as npt
from agent import rig
from agent._posing import evaluated_positions, posing
from agent.rig.joints import correct, follow
from mathutils import Matrix

Floats = npt.NDArray[np.float64]

AROUND, ROWS, LENGTH = 24, 49, 0.6
RADIUS = 0.06


def tube(name: str, radius: float, rows: int = ROWS, low: float = 0.0, high: float = LENGTH) -> bpy.types.Object:
    """A tube along X from ``low`` to ``high``."""
    points = [(low + (high - low) * row / (rows - 1), radius * math.cos(math.tau * k / AROUND),
               radius * math.sin(math.tau * k / AROUND)) for row in range(rows) for k in range(AROUND)]
    faces = [(row * AROUND + k, row * AROUND + (k + 1) % AROUND, (row + 1) * AROUND + (k + 1) % AROUND,
              (row + 1) * AROUND + k) for row in range(rows - 1) for k in range(AROUND)]
    if name == "Limb":  # closed, as a body is
        faces += [tuple(range(AROUND))[::-1], tuple((rows - 1) * AROUND + k for k in range(AROUND))]
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(points, [], faces)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def skinned(obj: bpy.types.Object, armature: bpy.types.Object) -> None:
    """Half of it to each bone, blending over 6 cm on either side of the joint."""
    upper, lower = (obj.vertex_groups.new(name=name) for name in ("upper", "lower"))
    for v in cast(bpy.types.Mesh, obj.data).vertices:
        share = min(max((v.co.x - LENGTH / 2.0) / 0.12 + 0.5, 0.0), 1.0)
        upper.add([v.index], 1.0 - share, 'REPLACE')
        lower.add([v.index], share, 'REPLACE')
    cast(bpy.types.ArmatureModifier, obj.modifiers.new("Armature", 'ARMATURE')).object = armature
    obj.parent = armature


class JointsTest(unittest.TestCase):
    @override
    def setUp(self) -> None:
        _ = bpy.ops.wm.read_homefile(use_empty=True, use_factory_startup=True)
        data = bpy.data.armatures.new("Rig")
        armature = bpy.data.objects.new("Rig", data)
        bpy.context.scene.collection.objects.link(armature)
        bpy.context.view_layer.objects.active = armature
        _ = bpy.ops.object.mode_set(mode='EDIT')
        for name, start in (("upper", 0.0), ("lower", LENGTH / 2.0)):
            bone = data.edit_bones.new(name)
            bone.head, bone.tail = (start, 0.0, 0.0), (start + LENGTH / 2.0, 0.0, 0.0)
            if name == "lower":
                bone.parent = data.edit_bones["upper"]
        _ = bpy.ops.object.mode_set(mode='OBJECT')
        skinned(tube("Limb", RADIUS), armature)

    @property
    def armature(self) -> bpy.types.Object:
        return bpy.data.objects["Rig"]

    @property
    def limb(self) -> bpy.types.Object:
        return bpy.data.objects["Limb"]

    def keys(self, obj: bpy.types.Object) -> list[str]:
        shapes = cast(bpy.types.Mesh, obj.data).shape_keys
        return [] if shapes is None else [block.name for block in shapes.key_blocks]

    def value(self, obj: bpy.types.Object, name: str) -> float:
        shapes = cast(bpy.types.Mesh, obj.data).shape_keys
        assert shapes is not None
        return shapes.key_blocks[name].value

    def bent(self, degrees: float, *objects: bpy.types.Object, shapes: bool = True) -> list[Floats]:
        """Where the objects' points are with the joint bent about Y (in the bone's own space: X)."""
        blocks = [block for obj in objects for key in [cast(bpy.types.Mesh, obj.data).shape_keys] if key is not None
                  for block in key.key_blocks if block.name.startswith("rbf_")]
        for block in blocks:
            block.mute = not shapes
        with posing(self.armature, objects[0]) as apply:
            apply({"lower": Matrix.Rotation(math.radians(degrees), 3, 'X')})
            bpy.context.view_layer.update()
            found = [evaluated_positions(obj, world=True) for obj in objects]
        for block in blocks:
            block.mute = False
        return found

    def on(self, degrees: float) -> dict[str, float]:
        """How far each of the limb's shapes is on with the joint bent."""
        shapes = cast(bpy.types.Mesh, self.limb.data).shape_keys
        assert shapes is not None
        with posing(self.armature, self.limb) as apply:
            apply({"lower": Matrix.Rotation(math.radians(degrees), 3, 'X')})
            bpy.context.view_layer.update()
            return {block.name: block.value for block in shapes.key_blocks if block.name.startswith("rbf_")}

    def thinnest(self, at: Floats) -> float:
        """The least a point near the joint is from the one across the limb, as a share of what it was."""
        rows = at.reshape(ROWS, AROUND, 3)[ROWS // 2 - 6:ROWS // 2 + 7]
        across = np.linalg.norm(rows - np.roll(rows, AROUND // 2, axis=1), axis=2)
        return float(across.min()) / (2.0 * RADIUS)

    def test_a_bent_limb_stays_thick(self) -> None:
        result = correct(self.limb, self.armature, "lower", {"half": (45.0, 0.0, 0.0), "bent": (95.0, 0.0, 0.0)}, name="knee")
        self.assertEqual((result["name"], result["shape_keys"]), ("knee", ["rbf_knee_half", "rbf_knee_bent"]))
        self.assertEqual(self.keys(self.limb), ["Basis", "rbf_knee_half", "rbf_knee_bent"])
        self.assertGreater(result["points"], 100)
        for degrees, least in ((45.0, 0.95), (95.0, 0.85)):
            with self.subTest(degrees=degrees):
                [plain] = self.bent(degrees, self.limb, shapes=False)
                [now] = self.bent(degrees, self.limb)
                self.assertLess(self.thinnest(plain), least)
                self.assertGreater(self.thinnest(now), least)
                # The ends stay where the bones put them.
                np.testing.assert_allclose(now[:AROUND * 6], plain[:AROUND * 6], atol=1e-4)
                np.testing.assert_allclose(now[-AROUND * 6:], plain[-AROUND * 6:], atol=1e-4)

    def test_each_pose_has_its_own_shape(self) -> None:
        """Each is on in its pose alone, and lands where it was meant to although others were made before it."""
        poses = {"half": (45.0, 0.0, 0.0), "bent": (95.0, 0.0, 0.0), "back": (-40.0, 0.0, 0.0)}
        result = correct(self.limb, self.armature, "lower", poses, name="knee")
        for value in self.on(0.0).values():
            self.assertAlmostEqual(value, 0.0, places=3)
        for pose, (degrees, _y, _z) in poses.items():
            with self.subTest(pose=pose):
                [plain] = self.bent(degrees, self.limb, shapes=False)
                [now] = self.bent(degrees, self.limb)
                values = self.on(degrees)
                self.assertAlmostEqual(values[f"rbf_knee_{pose}"], 1.0, places=3)
                self.assertAlmostEqual(sum(values.values()), 1.0, places=2)
                self.assertAlmostEqual(float(np.linalg.norm(now - plain, axis=1).max()), result["moved"][pose], delta=2e-4)

    def test_neither_side_goes_past_the_crease(self) -> None:
        """Folded together, the two halves meet instead of going through each other."""
        _ = correct(self.limb, self.armature, "lower", {"half": (60.0, 0.0, 0.0), "bent": (125.0, 0.0, 0.0)}, name="knee")

        def past(at: Floats) -> int:
            # The plane half-way between the halves, through the joint.
            joint = np.array((LENGTH / 2.0, 0.0, 0.0))
            end = at[-AROUND:].mean(axis=0) - joint
            normal = end / np.linalg.norm(end) + np.array((1.0, 0.0, 0.0))
            far = (at - joint) @ (normal / np.linalg.norm(normal))
            inside = np.arange(len(at)) // AROUND
            return int((far[inside < ROWS // 2 - 3] > 0.002).sum() + (far[inside > ROWS // 2 + 3] < -0.002).sum())

        [plain] = self.bent(125.0, self.limb, shapes=False)
        [now] = self.bent(125.0, self.limb)
        self.assertGreater(past(plain), 5)
        self.assertLess(past(now), past(plain) / 4)

    def test_again_replaces(self) -> None:
        _ = correct(self.limb, self.armature, "lower", {"half": (45.0, 0.0, 0.0), "bent": (95.0, 0.0, 0.0)})
        [first] = self.bent(95.0, self.limb)
        again = correct(self.limb, self.armature, "lower", {"half": (45.0, 0.0, 0.0), "bent": (95.0, 0.0, 0.0)})
        self.assertEqual(again["name"], "lower")
        self.assertEqual(self.keys(self.limb), ["Basis", "rbf_lower_half", "rbf_lower_bent"])
        np.testing.assert_allclose(self.bent(95.0, self.limb)[0], first, atol=1e-4)

    def test_what_is_worn_follows(self) -> None:
        """A sleeve moves with the skin below it, and what is elsewhere gets no shapes."""
        sleeve, cuff = tube("Sleeve", RADIUS + 0.004, 25, 0.15, 0.45), tube("Cuff", RADIUS + 0.004, 5, 0.52, 0.58)
        for obj in (sleeve, cuff):
            skinned(obj, self.armature)
        _ = correct(self.limb, self.armature, "lower", {"half": (45.0, 0.0, 0.0), "bent": (95.0, 0.0, 0.0)}, name="knee")

        def out(limb: Floats, worn: Floats) -> float:
            """How far the sleeve is from the skin at the least, along the middle of each of its rows."""
            return float(np.linalg.norm(limb.reshape(ROWS, AROUND, 3)[12:37] - worn.reshape(25, AROUND, 3), axis=2).max())

        before = out(*self.bent(95.0, self.limb, sleeve))
        for _again in range(2):
            self.assertEqual(follow(sleeve, self.limb)["shape_keys"], ["rbf_knee_half", "rbf_knee_bent"])
        self.assertEqual(self.keys(sleeve), ["Basis", "rbf_knee_half", "rbf_knee_bent"])
        limb, worn = self.bent(95.0, self.limb, sleeve)
        self.assertAlmostEqual(self.value(sleeve, "rbf_knee_bent"), self.value(self.limb, "rbf_knee_bent"), places=4)
        self.assertGreater(before, 0.01)
        self.assertLess(out(limb, worn), 0.006)
        self.assertEqual(follow(cuff, self.limb)["shape_keys"], [])
        self.assertEqual(self.keys(cuff), [])

    def test_bad_input(self) -> None:
        pose = {"bent": (90.0, 0.0, 0.0)}
        with self.assertRaisesRegex(ValueError, "no bone 'shin'"):
            _ = correct(self.limb, self.armature, "shin", pose)
        with self.assertRaisesRegex(ValueError, "no poses"):
            _ = correct(self.limb, self.armature, "lower", {})
        with self.assertRaisesRegex(ValueError, "reach must be"):
            _ = correct(self.limb, self.armature, "lower", pose, reach=5.0)
        with self.assertRaisesRegex(ValueError, "no skin"):
            _ = correct(self.limb, self.armature, "upper", pose)
        self.assertEqual(self.keys(self.limb), [])
        with self.assertRaisesRegex(TypeError, "not a mesh"):
            _ = follow(self.armature, self.limb)
        self.assertEqual(follow(self.limb, self.limb)["shape_keys"], [])

    def test_a_new_corrective_is_off(self) -> None:
        """Two made one after the other, before they have a driver, do not add up."""
        rotation = Matrix.Rotation(math.radians(60.0), 3, 'X').to_quaternion()[:]
        for name in ("One", "Two"):
            block = rig.make_corrective(self.limb, self.armature, {"lower": rotation}, name,
                                              lambda at: at + np.array((0.0, 0.0, 0.01)))
            self.assertEqual(block.value, 0.0)
        shapes = cast(bpy.types.Mesh, self.limb.data).shape_keys
        assert shapes is not None
        co = np.zeros((2, len(shapes.key_blocks["One"].data) * 3), dtype=np.float32)
        for row, name in zip(co, ("One", "Two"), strict=True):
            shapes.key_blocks[name].data.foreach_get("co", row)
        np.testing.assert_allclose(co[0], co[1], atol=1e-5)


if __name__ == "__main__":
    _ = unittest.main()
