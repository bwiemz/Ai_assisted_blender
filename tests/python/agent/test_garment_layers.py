# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""Clothes kept over what they are worn on (agent.garment.layers): pressed off a body their flat faces cut through, and
what they cover drawn in so that it does not come through in a set of poses, and put back exactly."""

import math
import os
import tempfile
import unittest
from typing import Any, ClassVar, cast, override

import bmesh
import bpy
import numpy as np
import numpy.typing as npt
from agent import garment, hero
from agent._nearest import Surface
from agent.garment import layers
from agent.hero import outfit
from mathutils import Matrix

Floats = npt.NDArray[np.float64]


def stored(obj: bpy.types.Object) -> Floats:
    mesh = cast(bpy.types.Mesh, obj.data)
    co = np.empty(len(mesh.vertices) * 3)
    mesh.vertices.foreach_get("co", co)
    return co.reshape(-1, 3)


def ball(name: str, radius: float, detail: tuple[int, int], *, below: float | None = None) -> bpy.types.Object:
    """A ball; with ``below``, only what of it lies under that height."""
    mesh = bpy.data.meshes.new(name)
    bm = bmesh.new()
    try:
        _ = bmesh.ops.create_uvsphere(bm, u_segments=detail[0], v_segments=detail[1], radius=radius)
        if below is not None:
            bmesh.ops.delete(bm, geom=[v for v in bm.verts if v.co.z > below], context='VERTS')
        bm.to_mesh(mesh)
    finally:
        bm.free()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    return obj


class ClearTest(unittest.TestCase):
    @override
    def setUp(self) -> None:
        _ = bpy.ops.wm.read_homefile(use_empty=True, use_factory_startup=True)

    def test_the_faces_clear_the_body_too(self) -> None:
        """A coarse ball's points lie off a fine one inside it, but its faces cut through it."""
        body, cloth = ball("Body", 0.2, (64, 32)), ball("Cloth", 0.203, (12, 8))
        told = garment.clear(cloth, [body], gap=0.003, iron=0)
        self.assertEqual(told["through"], 0)
        self.assertGreater(told["moved"], 50)
        self.assertLess(told["farthest"], 0.03)
        surface = Surface.of(cast(bpy.types.Mesh, cloth.data))
        points = stored(body)
        near = surface.nearest(points)
        out = np.einsum("ij,ij->i", near.location - points, points / np.linalg.norm(points, axis=1)[:, None])
        self.assertGreater(out.min().item(), 0.0015)
        # Pressed out evenly, without bumps.
        self.assertLess(np.ptp(np.linalg.norm(stored(cloth), axis=1)).item(), 0.012)

    def test_what_is_beyond_the_edge_does_not_pull_it(self) -> None:
        body, cloth = ball("Body", 0.2, (64, 32)), ball("Cloth", 0.206, (48, 24), below=0.05)
        before = stored(cloth)
        _ = garment.clear(cloth, [body], gap=0.003, iron=0)
        np.testing.assert_allclose(stored(cloth), before, atol=5e-4)

    def test_in_world_space(self) -> None:
        body, cloth = ball("Body", 0.2, (64, 32)), ball("Cloth", 0.0203, (12, 8))
        body.location = (1.0, 2.0, 3.0)
        cloth.matrix_world = Matrix.Translation((1.0, 2.0, 3.0)) @ Matrix.Rotation(0.7, 4, 'X') @ Matrix.Scale(10.0, 4)
        bpy.context.view_layer.update()
        self.assertEqual(garment.clear(cloth, [body])["through"], 0)
        self.assertGreater(np.linalg.norm(stored(cloth), axis=1).min().item(), 0.0202)

    def test_refuses(self) -> None:
        body, cloth = ball("Body", 0.2, (16, 8)), ball("Cloth", 0.21, (16, 8))
        with self.assertRaisesRegex(TypeError, "under"):
            _ = garment.clear(cloth, cast(Any, body))
        with self.assertRaisesRegex(ValueError, "gap"):
            _ = garment.clear(cloth, [body], gap=0.0)
        _ = cloth.shape_key_add(name="Basis")
        with self.assertRaisesRegex(ValueError, "shape keys"):
            _ = garment.clear(cloth, [body])
        with self.assertRaisesRegex(ValueError, "rig"):
            _ = garment.tuck(body, [cloth])


    def test_a_rolled_edge_is_laid_flat(self) -> None:
        """A tube whose upper edge is folded down outside gets it back up, as long as it was."""
        around, rows, step = 40, 12, 0.02
        _ = bpy.ops.mesh.primitive_cylinder_add(vertices=64, radius=0.1, depth=1.0)
        body = bpy.context.object
        assert body is not None
        points: list[tuple[float, float, float]] = []
        for row in range(rows):
            up = row if row < rows - 3 else 2 * (rows - 4) - row  # the last three rows go down again
            radius = 0.115 if row < rows - 3 else 0.121
            points += [(radius * math.cos(math.tau * k / around), radius * math.sin(math.tau * k / around),
                        -0.09 + step * up) for k in range(around)]
        faces = [(r * around + k, r * around + (k + 1) % around, (r + 1) * around + (k + 1) % around, (r + 1) * around + k)
                 for r in range(rows - 1) for k in range(around)]
        mesh = bpy.data.meshes.new("Tube")
        mesh.from_pydata(points, [], faces)
        cloth = bpy.data.objects.new("Tube", mesh)
        bpy.context.collection.objects.link(cloth)
        told = garment.clear(cloth, [body])
        self.assertEqual(told["through"], 0)
        co = stored(cloth)
        heights = co[:, 2].reshape(rows, around).mean(axis=1)
        self.assertTrue((np.diff(heights) > 0.0).all(), heights)
        self.assertAlmostEqual(heights[-1].item() - heights[0].item(), step * (rows - 1), delta=0.04)
        for face in mesh.polygons:
            middle = np.array(face.center)
            self.assertGreater(float(np.array(face.normal)[:2] @ middle[:2]), 0.0)


class LayersTest(unittest.TestCase):
    path: ClassVar[str] = ""
    bare: ClassVar[Floats]

    @property
    def body(self) -> bpy.types.Object:
        return bpy.data.objects["Hero"]

    @property
    def worn(self) -> list[bpy.types.Object]:
        return [bpy.data.objects[name] for name in ("Skirt", "Top", "Pants")]

    @override
    @classmethod
    def setUpClass(cls) -> None:
        _ = bpy.ops.wm.read_homefile(use_empty=True, use_factory_startup=True)
        body = bpy.data.objects[hero.base_character(name="Hero")["mesh"]]
        _ = hero.sliders.build(body)
        cls.bare = stored(body)
        _ = outfit.fit(body, {"garments": [{"template": "top"}, {"template": "pants", "length_scale": 0.6}]})
        _ = outfit.fit(body, {"garments": [{"template": "skirt", "over": ["Top", "Pants"]}]})
        cls.path = os.path.join(tempfile.mkdtemp(prefix="agent_layers_"), "dressed.blend")
        _ = bpy.ops.wm.save_as_mainfile(filepath=cls.path)

    @override
    def setUp(self) -> None:
        _ = bpy.ops.wm.open_mainfile(filepath=self.path)

    def test_nothing_comes_through_a_dressed_hero(self) -> None:
        told = garment.check(self.body, self.worn)
        self.assertEqual(set(told["poses"]), {"rest", *layers.POSES})
        self.assertEqual(told["poses"]["rest"]["through"], 0)
        for obj in (self.body, *self.worn):
            _ = garment.untuck(obj)
        without = garment.check(self.body, self.worn)
        self.assertLess(told["through"], 0.4 * without["through"])
        self.assertIn(without["worst_pose"], layers.POSES)

    def test_the_layers_are_told_apart(self) -> None:
        """The pants under the skirt are drawn in, the skirt and the skin that shows are not."""
        self.assertIn(layers.TUCK, cast(bpy.types.Mesh, bpy.data.objects["Pants"].data).attributes)
        self.assertNotIn(layers.TUCK, cast(bpy.types.Mesh, bpy.data.objects["Skirt"].data).attributes)
        way = np.linalg.norm(stored(self.body) - self.bare, axis=1)
        self.assertLessEqual(way.max().item(), 0.0201)
        self.assertGreater(np.count_nonzero(way > 1e-4), 300)
        marks = cast(dict[str, int], cast(Any, self.body["agent_landmarks"]).to_dict())
        for shows in ("chin", "crown", "wrist_L", "ankle_R", "elbow_L"):
            self.assertLess(way[marks[shows]], 1e-6, shows)

    def test_untuck_puts_it_back(self) -> None:
        keys = cast(bpy.types.Mesh, self.body.data).shape_keys
        assert keys is not None
        shape = keys.key_blocks["head_size"]

        def moved() -> Floats:
            found = [np.empty(len(keys.reference_key.points) * 3) for _ in range(2)]
            keys.reference_key.points.foreach_get("co", found[0])
            shape.points.foreach_get("co", found[1])
            return found[1] - found[0]

        before = moved()
        self.assertTrue(garment.untuck(self.body))
        np.testing.assert_allclose(stored(self.body), self.bare, atol=1e-6)
        np.testing.assert_allclose(moved(), before, atol=1e-6)
        self.assertFalse(garment.untuck(self.body))

    def test_the_pose_is_kept(self) -> None:
        rig = self.body.parent
        assert rig is not None and rig.pose is not None
        bone = rig.pose.bones["upperarm_l"]
        bone.rotation_mode = 'XYZ'
        bone.rotation_euler = (0.1, 0.2, 0.3)
        first = garment.tuck(self.body, self.worn)
        again = garment.tuck(self.body, self.worn)
        self.assertEqual(first["tucked"], again["tucked"])  # from the same start
        self.assertAlmostEqual(first["deepest"], again["deepest"], places=5)
        np.testing.assert_allclose(bone.rotation_euler[:], (0.1, 0.2, 0.3), atol=1e-6)

    def test_poses_and_refusals(self) -> None:
        told = garment.check(self.body, self.worn, poses=["squat"])
        self.assertEqual(set(told["poses"]), {"rest", "squat"})
        with self.assertRaisesRegex(ValueError, "handstand"):
            _ = garment.check(self.body, self.worn, poses=["handstand"])
        with self.assertRaisesRegex(ValueError, "twice"):
            _ = garment.tuck(self.body, [self.worn[0], self.worn[0]])
        with self.assertRaisesRegex(TypeError, "garments"):
            _ = garment.tuck(self.body, cast(Any, self.worn[0]))
        with self.assertRaisesRegex(ValueError, "deepest"):
            _ = garment.tuck(self.body, self.worn, deepest=math.inf)


if __name__ == "__main__":
    unittest.main()
