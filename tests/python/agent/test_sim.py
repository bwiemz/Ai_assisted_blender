# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# (tmp is set in setUp, as unittest does)
# pyright: reportUninitializedInstanceVariable=false

"""Simulation caches: ``agent.sim`` cloth, soft bodies, grains and strands; Mantaflow and Bullet bakes."""

import itertools
import json
import struct
import tempfile
import unittest
from pathlib import Path
from typing import override
from unittest import mock

import _agent
import bpy
import numpy as np
import numpy.typing as npt
from agent import sim

F64 = npt.NDArray[np.float64]


def mesh_of(obj: bpy.types.Object) -> bpy.types.Mesh:
    mesh = obj.data
    assert isinstance(mesh, bpy.types.Mesh)
    return mesh


def evaluated_positions(obj: bpy.types.Object) -> F64:
    """The object's evaluated points in its own space (mesh vertices or curve points)."""
    evaluated = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    data = evaluated.data
    if isinstance(data, bpy.types.Curves):
        co = np.zeros(len(data.points) * 3, dtype=np.float32)
        data.position_data.foreach_get("vector", co)
        return co.reshape(-1, 3).astype(np.float64)
    mesh = evaluated.to_mesh()
    assert mesh is not None
    try:
        co = np.zeros(len(mesh.vertices) * 3, dtype=np.float32)
        mesh.vertices.foreach_get("co", co)
    finally:
        evaluated.to_mesh_clear()
    return co.reshape(-1, 3).astype(np.float64)


def evaluated_points(obj: bpy.types.Object) -> F64:
    """The points of a point cloud a Geometry Nodes modifier makes."""
    geometry = obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).evaluated_geometry()
    cloud = geometry.pointcloud
    assert cloud is not None
    co = np.zeros(len(cloud.points) * 3, dtype=np.float32)
    cloud.attributes["position"].data.foreach_get("vector", co)  # pyright: ignore[reportAttributeAccessIssue]
    return co.reshape(-1, 3).astype(np.float64)


def read_pc2(path: str | Path) -> tuple[float, int, F64]:
    data = Path(path).read_bytes()
    magic, version, points, start, rate, samples = struct.unpack_from("<12siiffi", data)
    assert magic == b"POINTCACHE2\0" and version == 1 and rate == 1.0
    frames = np.frombuffer(data, dtype="<f4", offset=32).reshape(samples, points, 3)
    return start, samples, frames.astype(np.float64)


def read_ply(path: str | Path) -> F64:
    data = Path(path).read_bytes()
    end = data.index(b"end_header\n") + len(b"end_header\n")
    return np.frombuffer(data, dtype="<f4", offset=end).reshape(-1, 3).astype(np.float64)


def min_pair_distance(co: F64) -> float:
    d = np.linalg.norm(co[:, None, :] - co[None, :, :], axis=2)
    np.fill_diagonal(d, np.inf)
    return float(d.min())


def volume(co: F64, tris: npt.NDArray[np.int32]) -> float:
    a, b, c = co[tris[:, 0]], co[tris[:, 1]], co[tris[:, 2]]
    return abs(float(np.sum(np.einsum("ij,ij->i", np.cross(a, b), c)) / 6.0))


def triangles(obj: bpy.types.Object) -> npt.NDArray[np.int32]:
    mesh = mesh_of(obj)
    mesh.calc_loop_triangles()
    tris = np.zeros(len(mesh.loop_triangles) * 3, dtype=np.int32)
    mesh.loop_triangles.foreach_get("vertices", tris)
    return tris.reshape(-1, 3)


class SimTest(unittest.TestCase):
    tmp: tempfile.TemporaryDirectory[str]

    @override
    def setUp(self) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.context.scene.render.fps = 24
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    @property
    def cache(self) -> Path:
        return Path(self.tmp.name, "cache")

    def ground(self, size: float = 4.0) -> bpy.types.Object:
        _ = bpy.ops.mesh.primitive_plane_add(size=size)
        obj = bpy.context.object
        assert obj is not None
        obj.name = "Ground"
        return obj

    def cloth(self, cuts: int = 12, z: float = 0.5) -> bpy.types.Object:
        _ = bpy.ops.mesh.primitive_grid_add(x_subdivisions=cuts, y_subdivisions=cuts, size=0.6, location=(0.0, 0.0, z))
        obj = bpy.context.object
        assert obj is not None
        obj.name = "Cloth"
        return obj

    def test_grains_pile_without_overlap(self) -> None:
        ground = self.ground()
        radius = 0.02
        spacing = np.arange(5) * 2.2 * radius
        block = np.array([(x, y, 0.1 + z) for x in spacing for y in spacing for z in np.arange(8) * 2.2 * radius])
        block += np.random.default_rng(0).normal(0.0, 0.001, block.shape)
        s = sim.Sim(fps=24)
        name = s.add_grains(block, radius=radius, friction=0.5, name="Sand")
        s.add_collider(ground)
        report = s.run(1, 49, self.cache)
        self.assertFalse(report["animated"])
        self.assertEqual(report["bodies"][name]["particles"], len(block))
        files = sorted(self.cache.glob("Sand_*.ply"))
        self.assertEqual([f.name for f in files[:2]], ["Sand_0001.ply", "Sand_0002.ply"])
        self.assertEqual(len(files), 49)
        first, last = read_ply(files[0]), read_ply(files[-1])
        np.testing.assert_allclose(first, block, atol=1e-6)
        self.assertGreaterEqual(min_pair_distance(last), 1.8 * radius)
        self.assertGreater(last[:, 2].min(), 0.9 * radius)  # on the ground, not through it
        # A pile: lower than the block was, wider, but more than one layer high.
        self.assertLess(last[:, 2].max(), block[:, 2].max() - 4 * radius)
        self.assertGreater(np.ptp(last[:, 0]), np.ptp(block[:, 0]))
        self.assertGreater(last[:, 2].max(), 3 * radius)
        # Playback: the grains object shows the frame's file, clamped to the cached range.
        grains = bpy.data.objects[report["bodies"][name]["object"]]
        self.assertEqual(grains.modifiers[0].name, "AgentSim")
        for frame, expected in ((1, first), (25, read_ply(files[24])), (49, last), (80, last)):
            bpy.context.scene.frame_set(frame)
            np.testing.assert_allclose(evaluated_points(grains), expected, atol=1e-6, err_msg=f"frame {frame}")

    def test_grains_fill_a_mesh(self) -> None:
        _ = bpy.ops.mesh.primitive_cube_add(size=0.2, location=(0.3, 0.0, 0.5))
        box = bpy.context.object
        assert box is not None
        s = sim.Sim()
        name = s.add_grains(box, radius=0.02, jitter=0.0)
        self.assertEqual(name, f"{box.name}_grains")
        report = s.run(1, 2, self.cache)
        centres = read_ply(self.cache / f"{bpy.path.clean_name(name)}_0001.ply")
        self.assertEqual(len(centres), 125)  # 5 a side, two radii apart, a radius from the walls
        self.assertTrue(np.all(np.abs(centres - (0.3, 0.0, 0.5)) <= 0.08 + 1e-6))
        self.assertEqual(report["bodies"][name]["particles"], 125)
        # Grains are world sized: a 2 m cube scaled to 0.2 m holds the same 125.
        _ = bpy.ops.mesh.primitive_cube_add(size=2.0, location=(0.0, 1.0, 0.5))
        scaled = bpy.context.object
        assert scaled is not None
        scaled.scale = (0.1, 0.1, -0.1)  # (the operator's scale= would go into the mesh) mirrored, too
        s = sim.Sim()
        name = s.add_grains(scaled, radius=0.02, jitter=0.0, name="Scaled")
        _ = s.run(1, 2, self.cache)
        centres = read_ply(self.cache / "Scaled_0001.ply")
        self.assertEqual(len(centres), 125)
        self.assertTrue(np.all(np.abs(centres - (0.0, 1.0, 0.5)) <= 0.08 + 1e-6))
        self.assertGreaterEqual(min_pair_distance(centres), 0.04 - 1e-6)

    def test_cloth_cache_plays_back(self) -> None:
        cloth = self.cloth()
        mesh = mesh_of(cloth)
        corners = [v.index for v in mesh.vertices if abs(v.co.x) > 0.29 and v.co.y > 0.29]
        group = cloth.vertex_groups.new(name="pin")
        group.add(corners, 1.0, 'REPLACE')
        _ = bpy.ops.mesh.primitive_uv_sphere_add(radius=0.15, location=(0.0, 0.0, 0.2))
        ball = bpy.context.object
        assert ball is not None
        s = sim.Sim()
        name = s.add_cloth(cloth, fabric="silk", pin_group="pin")
        s.add_collider(ball)
        report = s.run(1, 13, self.cache)
        self.assertFalse(report["animated"])
        start, samples, frames = read_pc2(report["bodies"][name]["cache"])
        self.assertEqual((start, samples, frames.shape[1]), (1.0, 13, len(mesh.vertices)))
        rest = np.array([v.co for v in mesh.vertices])
        np.testing.assert_allclose(frames[0], rest, atol=1e-6)
        np.testing.assert_allclose(frames[-1][corners], rest[corners], atol=1e-6)  # pinned
        free = np.setdiff1d(np.arange(len(rest)), corners)
        self.assertLess(frames[-1][free, 2].mean(), rest[free, 2].mean() - 0.05)  # it fell
        self.assertLess(report["mean_edge_strain"], 0.05)
        self.assertEqual(report["penetrations"], 0)
        self.assertEqual(cloth.modifiers[0].name, "AgentSim")
        self.assertEqual(cloth.modifiers[0].type, 'MESH_CACHE')
        for frame in (1, 6, 13):
            bpy.context.scene.frame_set(frame)
            np.testing.assert_allclose(evaluated_positions(cloth), frames[frame - 1], atol=1e-5,
                                       err_msg=f"frame {frame}")
        # Running again replaces the cache and keeps one modifier; a range not starting at 1
        # plays back from its own first frame.
        _ = s.run(5, 9, self.cache)
        start, samples, frames = read_pc2(self.cache / "Cloth.pc2")
        self.assertEqual((start, samples), (5.0, 5))
        self.assertEqual([m.name for m in cloth.modifiers], ["AgentSim"])
        for frame in (5, 7, 9):
            bpy.context.scene.frame_set(frame)
            np.testing.assert_allclose(evaluated_positions(cloth), frames[frame - 5], atol=1e-5,
                                       err_msg=f"frame {frame}")
        # A run that fails leaves the last good cache, which the modifier still plays.
        good = (self.cache / "Cloth.pc2").read_bytes()
        with mock.patch.object(_agent, "xpbd_solve", side_effect=RuntimeError("solver broke")), \
                self.assertRaises(RuntimeError):
            _ = s.run(1, 13, self.cache)
        self.assertEqual((self.cache / "Cloth.pc2").read_bytes(), good)
        self.assertEqual([p.name for p in self.cache.iterdir() if p.name.startswith(".")], [])

    def test_animated_collider_lifts_cloth(self) -> None:
        cloth = self.cloth(cuts=10, z=0.3)
        _ = bpy.ops.mesh.primitive_uv_sphere_add(radius=0.15, location=(0.0, 0.0, -0.3))
        ball = bpy.context.object
        assert ball is not None
        ball.keyframe_insert("location", frame=1)
        ball.location.z = 0.45
        ball.keyframe_insert("location", frame=13)
        s = sim.Sim(gravity=(0.0, 0.0, 0.0))
        name = s.add_cloth(cloth, fabric="cotton")
        s.add_collider(ball)
        report = s.run(1, 13, self.cache)
        self.assertTrue(report["animated"])
        frames = read_pc2(report["bodies"][name]["cache"])[2]
        world_top = frames[-1][:, 2].max() + cloth.location.z
        self.assertGreater(world_top, 0.55)  # carried up with the ball (top at 0.6)
        self.assertEqual(report["penetrations"], 0)
        self.assertEqual(bpy.context.scene.frame_current, 1)  # the scene frame is restored

    def test_softbody_keeps_volume(self) -> None:
        ground = self.ground()
        _ = bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=2, radius=0.2, location=(0.0, 0.0, 0.4))
        ball = bpy.context.object
        assert ball is not None
        tris = triangles(ball)
        rest = np.array([v.co for v in mesh_of(ball).vertices])
        start_volume = volume(rest, tris)
        s = sim.Sim(substeps=20)
        name = s.add_softbody(ball, pressure=1.0, stiffness=500.0)
        s.add_collider(ground)
        report = s.run(1, 25, self.cache)
        frames = read_pc2(report["bodies"][name]["cache"])[2]
        self.assertAlmostEqual(report["volume_ratio"][name], 1.0, delta=0.1)
        for frame in frames:
            self.assertAlmostEqual(volume(frame, tris) / start_volume, 1.0, delta=0.1)
        world = frames[-1] + np.array(ball.location)
        self.assertLess(world[:, 2].min(), 0.02)  # it landed
        self.assertGreater(world[:, 2].min(), -1e-3)
        # Pressure inflates.
        bpy.context.scene.frame_set(1)
        puffed = sim.Sim(substeps=20)
        _ = puffed.add_softbody(ball, pressure=1.4, stiffness=500.0)
        inflated = puffed.run(1, 25, Path(self.tmp.name, "puffed"))
        self.assertGreater(inflated["volume_ratio"][name], 1.2)

    def test_strands_follow_their_roots(self) -> None:
        curves = bpy.data.hair_curves.new("Hair")
        curves.add_curves([6, 6, 6])
        co = np.array([(0.05 * i, 0.1 * c, 1.0) for c in range(3) for i in range(6)], dtype=np.float32)
        curves.position_data.foreach_set("vector", co.ravel())
        hair = bpy.data.objects.new("Hair", curves)
        bpy.context.scene.collection.objects.link(hair)
        s = sim.Sim()
        name = s.add_strands(hair, stiffness=0.01)
        report = s.run(1, 13, self.cache)
        files = sorted(self.cache.glob("Hair_*.ply"))
        self.assertEqual(len(files), 13)
        last = read_ply(files[-1])
        roots = [0, 6, 12]
        np.testing.assert_allclose(last[roots], co[roots], atol=1e-5)
        tips = [5, 11, 17]
        lowest = np.min([read_ply(f)[tips, 2] for f in files], axis=0)
        self.assertTrue(np.all(lowest < 0.8))  # they swing down (and, barely damped, back up)
        for start in roots:
            segments = np.linalg.norm(np.diff(last[start:start + 6], axis=0), axis=1)
            np.testing.assert_allclose(segments, 0.05, rtol=0.02)
        self.assertEqual(report["bodies"][name]["kind"], "STRANDS")
        self.assertEqual(hair.modifiers[0].name, "AgentSim")
        for frame in (1, 7, 13):
            bpy.context.scene.frame_set(frame)
            np.testing.assert_allclose(evaluated_positions(hair), read_ply(files[frame - 1]), atol=1e-6,
                                       err_msg=f"frame {frame}")

    def test_rigid_bake_moves(self) -> None:
        ground = self.ground(10.0)
        _ = bpy.ops.mesh.primitive_cube_add(size=0.5, location=(0.0, 0.0, 3.0))
        cube = bpy.context.object
        assert cube is not None
        report = sim.rigid_bodies([cube], ground=ground, frames=(1, 40), cache_dir=self.cache)
        data = json.loads(Path(report["json"]).read_text())
        self.assertEqual(data["frames"], [1, 40])
        track = data["objects"][cube.name]
        self.assertEqual(len(track["location"]), 40)
        self.assertEqual(len(track["rotation"][0]), 4)
        heights = [loc[2] for loc in track["location"]]
        self.assertAlmostEqual(heights[0], 3.0, places=4)
        self.assertTrue(all(b < a for a, b in itertools.pairwise(heights[:12])))  # falling
        self.assertAlmostEqual(heights[-1], 0.25, delta=0.05)  # resting on the ground
        scene_world = bpy.context.scene.rigidbody_world
        assert scene_world is not None
        self.assertTrue(scene_world.point_cache.is_baked)
        # Baking again frees the old bake first.
        again = sim.rigid_bodies([cube], ground=ground, frames=(1, 20), cache_dir=self.cache)
        self.assertEqual(len(json.loads(Path(again["json"]).read_text())["objects"][cube.name]["location"]), 20)

    def test_fluid_bake_writes_cache(self) -> None:
        if not bpy.app.build_options.fluid:
            self.skipTest("Mantaflow is disabled in this build (WITH_MOD_FLUID=OFF)")
        _ = bpy.ops.mesh.primitive_cube_add(size=2.0, location=(0.0, 0.0, 1.0))
        domain = bpy.context.object
        _ = bpy.ops.mesh.primitive_uv_sphere_add(radius=0.3, location=(0.0, 0.0, 0.5))
        flow = bpy.context.object
        assert domain is not None and flow is not None
        report = sim.fluid(domain, kind="SMOKE", resolution=16, cache_dir=self.cache, frames=(1, 3), flows=[flow])
        self.assertGreaterEqual(report["files"]["data"], 3)
        self.assertTrue(any(self.cache.joinpath("data").glob("*_0003.*")))
        settings = domain.modifiers[0].domain_settings  # pyright: ignore[reportAttributeAccessIssue]
        self.assertEqual(settings.domain_type, 'GAS')

    def test_bad_input(self) -> None:
        cloth = self.cloth(cuts=4)
        with self.assertRaises(ValueError):
            _ = sim.Sim().run(1, 5, self.cache)  # nothing to simulate
        s = sim.Sim()
        _ = s.add_cloth(cloth)
        for start, end in ((5, 5), (-1, 5), (1, 2_000_000)):
            with self.assertRaises(ValueError):
                _ = s.run(start, end, self.cache)
        with self.assertRaises(TypeError):
            _ = s.run(1.0, 5, self.cache)  # pyright: ignore[reportArgumentType]
        with self.assertRaises(ValueError):
            _ = s.add_cloth(cloth)  # twice
        with self.assertRaises(ValueError):
            s.add_collider(cloth)  # a body cannot collide with itself
        with self.assertRaises(ValueError):
            _ = sim.Sim().add_softbody(cloth)  # not closed
        with self.assertRaises(ValueError):
            _ = sim.Sim().add_cloth(cloth, fabric="tweed")
        with self.assertRaises(ValueError):
            _ = sim.Sim().add_cloth(cloth, pin_group="nope")
        with self.assertRaises(TypeError):
            _ = sim.Sim().add_strands(cloth)
        with self.assertRaises(ValueError):
            _ = sim.Sim().add_grains(np.zeros((4, 2)), radius=0.1)
        with self.assertRaises(ValueError):
            _ = sim.Sim().add_grains(np.zeros((4, 3)), radius=-0.1)
        with self.assertRaises(ValueError):
            _ = sim.Sim(substeps=0)
        with self.assertRaises(ValueError):
            _ = sim.fluid(cloth, kind="LAVA", cache_dir=self.cache, flows=[cloth])
        with self.assertRaises(ValueError):
            _ = sim.rigid_bodies([], cache_dir=self.cache)
        # A solve that blows up leaves no cache behind.
        blown = sim.Sim(fps=1.0, gravity=(0.0, 0.0, -1e38))
        _ = blown.add_grains(np.zeros((2, 3)) + (0.0, 0.0, 1.0), radius=0.1, name="Boom")
        with self.assertRaises(ValueError) as caught:
            _ = blown.run(1, 30, self.cache)
        self.assertIn("diverged", str(caught.exception))
        self.assertEqual(list(self.cache.glob("Boom_*")), [])
        self.assertIsNone(bpy.data.objects.get("Boom"))


if __name__ == "__main__":
    unittest.main()
