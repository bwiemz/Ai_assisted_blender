# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""Foliage: ``agent.foliage`` growth rules, skeletons, tree meshes, junctions and leaf atlases."""

import dataclasses
import itertools
import math
import unittest
from typing import override

import bpy
import numpy as np
import numpy.typing as npt
from agent import foliage, health
from agent.foliage import Level, Species
from agent.foliage.growth import crown_ratio
from mathutils.bvhtree import BVHTree

F64 = npt.NDArray[np.float64]


def point_attribute(mesh: bpy.types.Mesh, name: str) -> npt.NDArray[np.float64]:
    attribute = next((a for a in mesh.attributes if a.name == name), None)
    assert isinstance(attribute, (bpy.types.IntAttribute, bpy.types.FloatAttribute)), name
    values = np.empty(len(mesh.vertices), dtype=np.float64 if isinstance(attribute, bpy.types.FloatAttribute)
                      else np.int64)
    raw = np.empty(len(mesh.vertices), dtype=np.float32 if isinstance(attribute, bpy.types.FloatAttribute)
                   else np.int32)
    attribute.data.foreach_get("value", raw)
    values[:] = raw
    return values.astype(np.float64)


def positions(mesh: bpy.types.Mesh) -> F64:
    co = np.empty(len(mesh.vertices) * 3, dtype=np.float32)
    mesh.vertices.foreach_get("co", co)
    return co.reshape(-1, 3).astype(np.float64)


def face_data(mesh: bpy.types.Mesh) -> tuple[npt.NDArray[np.int32], npt.NDArray[np.int32], npt.NDArray[np.int32]]:
    """Each face's loop start and total, and its material index."""
    count = len(mesh.polygons)
    start, total, material = (np.empty(count, dtype=np.int32) for _ in range(3))
    mesh.polygons.foreach_get("loop_start", start)
    mesh.polygons.foreach_get("loop_total", total)
    mesh.polygons.foreach_get("material_index", material)
    return start, total, material


def uvs(mesh: bpy.types.Mesh) -> F64:
    layer = mesh.uv_layers.get("UVMap")
    assert layer is not None
    values = np.empty(len(mesh.loops) * 2, dtype=np.float32)
    layer.uv.foreach_get("vector", values)
    return values.reshape(-1, 2).astype(np.float64)


def loop_vertices(mesh: bpy.types.Mesh) -> npt.NDArray[np.int32]:
    values = np.empty(len(mesh.loops), dtype=np.int32)
    mesh.loops.foreach_get("vertex_index", values)
    return values


def small(species: Species) -> Species:
    """A species with fewer branches, for quick tests."""
    levels = tuple(dataclasses.replace(level, children=max(1, level.children // 2)) if level.children else level
                   for level in species.levels)
    return dataclasses.replace(species, levels=levels)


class GrowthTest(unittest.TestCase):
    def test_da_vinci_rule(self) -> None:
        for name in ("broadleaf", "conifer"):
            for exponent in (2.0, 2.5):
                species = dataclasses.replace(foliage.SPECIES[name], radius_exponent=exponent)
                skeleton = foliage.grow(species, seed=3)
                worst = 0.0
                forks = 0
                children_of: dict[int, list[foliage.Branch]] = {}
                for b in skeleton.branches:
                    children_of.setdefault(b.parent, []).append(b)
                for index, parent in enumerate(skeleton.branches):
                    children = children_of.get(index, [])
                    t = np.linspace(0.0, 1.0, len(parent.points))
                    for i in range(len(t) - 1):
                        here = [c for c in children if t[i] <= c.parent_t < t[i + 1]]
                        if not here:
                            continue
                        forks += 1
                        before = float(parent.radii[i]) ** exponent
                        after = float(parent.radii[i + 1]) ** exponent + sum(float(c.radii[0]) ** exponent for c in here)
                        worst = max(worst, abs(after - before) / before)
                self.assertGreater(forks, 50, name)
                self.assertLess(worst, 0.15, f"{name}, e = {exponent}")

    def test_deterministic(self) -> None:
        species = small(foliage.SPECIES["broadleaf"])
        a, b = foliage.grow(species, seed=5), foliage.grow(species, seed=5)
        c = foliage.grow(species, seed=6)
        self.assertEqual(len(a.branches), len(b.branches))
        for x, y in zip(a.branches, b.branches, strict=True):
            np.testing.assert_array_equal(x.points, y.points)
            np.testing.assert_array_equal(x.radii, y.radii)
        np.testing.assert_array_equal(a.leaves.positions, b.leaves.positions)
        self.assertFalse(len(a.branches) == len(c.branches) and all(
            np.array_equal(x.points, y.points) for x, y in zip(a.branches, c.branches, strict=True)))

    def test_growth_rules(self) -> None:
        base = foliage.SPECIES["broadleaf"]
        # Phyllotaxis: each of the trunk's branches turns about 137.5 degrees from the last.
        skeleton = foliage.grow(dataclasses.replace(base, gravitropism=0.0, phototropism=0.0), seed=1)
        first = [b for b in skeleton.branches if b.parent == 0]
        azimuth = [math.degrees(math.atan2(*(b.points[1] - b.points[0])[1::-1])) for b in first]
        turns = [(b - a) % 360.0 for a, b in itertools.pairwise(azimuth)]
        self.assertAlmostEqual(float(np.median(turns)), 137.5, delta=12.0)

        def rise(species: Species) -> float:
            """Mean upward share of the trunk's branches' last segments."""
            grown = foliage.grow(species, seed=2)
            ends = [b.points[-1] - b.points[-2] for b in grown.branches if b.level == 1]
            return float(np.mean([e[2] / np.linalg.norm(e) for e in ends]))

        self.assertGreater(rise(dataclasses.replace(base, gravitropism=0.6)),
                           rise(dataclasses.replace(base, gravitropism=-0.6)) + 0.3)
        # Crown shapes: a cone's lowest branches are its longest, an inverse cone's its shortest.
        for shape, lowest_longest in (("CONE", True), ("INVERSE_CONE", False)):
            grown = foliage.grow(dataclasses.replace(base, crown_shape=shape, prune=0.0), seed=4)
            first = [b for b in grown.branches if b.parent == 0]
            third = len(first) // 3
            low = np.mean([b.length for b in first[:third]])
            high = np.mean([b.length for b in first[-third:]])
            self.assertEqual(bool(low > high), lowest_longest, shape)
        # Pruning keeps branches inside the crown envelope.
        wild = foliage.grow(dataclasses.replace(base, prune=0.0, crown_width=0.15), seed=7)
        tame = foliage.grow(dataclasses.replace(base, prune=1.0, crown_width=0.15), seed=7)

        def spread(grown: foliage.Skeleton) -> float:
            return float(max(np.hypot(b.points[:, 0], b.points[:, 1]).max() for b in grown.branches))

        self.assertLess(spread(tame), 0.8 * spread(wild))
        # Deep branches too, including those forking off a parent's tip that overshoots it.
        for name in ("broadleaf", "conifer"):
            species = dataclasses.replace(foliage.SPECIES[name], prune=1.0)
            grown = foliage.grow(species, seed=7)
            crown_base = species.levels[0].children_start * species.levels[0].length * grown.height
            worst = 0.0
            for b in grown.branches:
                if b.level < 2:
                    continue
                for p in b.points:
                    position = (float(p[2]) - crown_base) / (grown.height - crown_base)
                    envelope = species.crown_width * grown.height * max(
                        crown_ratio(species.crown_shape, position), 0.05)
                    worst = max(worst, math.hypot(float(p[0]), float(p[1])) / envelope)
            self.assertLess(worst, 1.3, name)

    def test_bad_species(self) -> None:
        with self.assertRaises(ValueError):
            _ = Level(segments=0)
        with self.assertRaises(ValueError):
            _ = Level(children_start=1.0)
        with self.assertRaises(ValueError):
            _ = Level(angle=200.0)
        with self.assertRaises(ValueError):
            _ = dataclasses.replace(foliage.SPECIES["bush"], crown_shape="UMBRELLA")
        with self.assertRaises(ValueError):
            _ = dataclasses.replace(foliage.SPECIES["bush"], levels=())
        with self.assertRaises(ValueError):
            _ = dataclasses.replace(foliage.SPECIES["bush"], radius_exponent=0.5)
        with self.assertRaises(ValueError):
            _ = foliage.grow(foliage.SPECIES["bush"], height=-1.0)
        greedy = Species(name="greedy", levels=(Level(children=1000), Level(children=1000), Level()))
        with self.assertRaisesRegex(ValueError, "branches"):
            _ = foliage.grow(greedy)
        leafy = Species(name="leafy", levels=(Level(children=500), Level()), leaves_per_twig=500)
        with self.assertRaisesRegex(ValueError, "leaves"):
            _ = foliage.grow(leafy)


class BuildTest(unittest.TestCase):
    @override
    def setUp(self) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)

    def test_junction_ring_on_parent(self) -> None:
        skeleton = foliage.grow(small(foliage.SPECIES["broadleaf"]), seed=2)
        obj = foliage.build_tree(skeleton, ring_segments=8)
        mesh = obj.data
        assert isinstance(mesh, bpy.types.Mesh)
        co = positions(mesh)
        branch, branch_t, leaf = (point_attribute(mesh, n) for n in ("branch", "branch_t", "leaf"))
        start, total, material = face_data(mesh)
        corner = loop_vertices(mesh)
        by_branch: dict[int, list[list[int]]] = {}
        for f in np.flatnonzero(material == 0):
            verts = corner[start[f]:start[f] + total[f]].tolist()
            by_branch.setdefault(int(branch[verts[0]]), []).append(verts)
        checked = 0
        worst = 0.0
        trees: dict[int, BVHTree] = {}
        for index, b in enumerate(skeleton.branches):
            if b.parent < 0:
                continue
            ring = np.flatnonzero((branch == index) & (branch_t == 0.0) & (leaf < 0))
            self.assertGreaterEqual(len(ring), 3)
            if b.parent not in trees:
                trees[b.parent] = BVHTree.FromPolygons(co.tolist(), by_branch[b.parent])
            for v in ring:
                hit = trees[b.parent].find_nearest(co[v].tolist())
                assert hit[3] is not None
                worst = max(worst, float(hit[3]))
                checked += 1
        self.assertGreater(checked, 500)
        self.assertLess(worst, 0.002)
        # Without blending, each base ring is the branch's own: a circle of its base radius round
        # its origin on the parent's axis, inside the parent. Blended rings were moved off it.
        loose = foliage.build_tree(skeleton, junction_blend=False)
        loose_mesh = loose.data
        assert isinstance(loose_mesh, bpy.types.Mesh)

        def off_circle(mesh: bpy.types.Mesh) -> F64:
            points = positions(mesh)
            ids, ts, leaves = (point_attribute(mesh, n) for n in ("branch", "branch_t", "leaf"))
            ring = np.flatnonzero((ids > 0) & (ts == 0.0) & (leaves < 0))
            owners = [skeleton.branches[int(i)] for i in ids[ring]]
            origins = np.array([b.points[0] for b in owners])
            radii = np.array([float(b.radii[0]) for b in owners])
            return np.abs(np.linalg.norm(points[ring] - origins, axis=1) - radii)

        self.assertLess(float(off_circle(loose_mesh).max()), 1e-4)
        self.assertGreater(float((off_circle(mesh) > 1e-3).mean()), 0.5)

    def test_leaf_uvs_in_cells(self) -> None:
        for name in ("broadleaf", "sakura"):
            skeleton = foliage.grow(small(foliage.SPECIES[name]), seed=1)
            obj = foliage.build_tree(skeleton, leaf_atlas=(4, 2))
            mesh = obj.data
            assert isinstance(mesh, bpy.types.Mesh)
            start, total, material = face_data(mesh)
            uv = uvs(mesh)
            leaf_faces = np.flatnonzero(material == 1)
            self.assertGreater(len(leaf_faces), 100)
            used: set[tuple[int, int]] = set()
            for f in leaf_faces:
                corners = uv[start[f]:start[f] + total[f]]
                cell = np.floor(corners.mean(axis=0) * (4, 2)).astype(int)
                low, high = cell / (4, 2), (cell + 1) / (4, 2)
                self.assertTrue(bool(((corners >= low) & (corners <= high)).all()), f"{name} face {f}")
                used.add((int(cell[0]), int(cell[1])))
            self.assertEqual(len(used), 8, "leaves use every cell")
            self.assertEqual(obj["agent_foliage"]["leaves"], len(skeleton.leaves))

    def test_bark_texel_density_uniform(self) -> None:
        skeleton = foliage.grow(foliage.SPECIES["broadleaf"], seed=4)
        obj = foliage.build_tree(skeleton, bark_texel_density=2.0)
        mesh = obj.data
        assert isinstance(mesh, bpy.types.Mesh)
        start, total, material = face_data(mesh)
        uv = uvs(mesh)
        area = np.empty(len(mesh.polygons), dtype=np.float32)
        mesh.polygons.foreach_get("area", area)
        density_parts: list[F64] = []
        for corners in (3, 4):  # bark faces are quads and tip triangles
            faces = np.flatnonzero((material == 0) & (total == corners) & (area > 0.0))
            p = uv[start[faces][:, None] + np.arange(corners)[None, :]]  # faces x corners x 2
            shoelace = (p[..., 0] * np.roll(p[..., 1], -1, axis=1) - p[..., 1] * np.roll(p[..., 0], -1, axis=1))
            density_parts.append(np.sqrt(0.5 * np.abs(shoelace.sum(axis=1)) / area[faces]))
        density = np.concatenate(density_parts)
        self.assertLess(float(density.std() / density.mean()), 0.1)
        self.assertAlmostEqual(float(np.median(density)), 2.0, delta=0.1)

    def test_species_build(self) -> None:
        for name, species in foliage.SPECIES.items():
            with self.subTest(species=name):
                skeleton = foliage.grow(species, seed=1)
                obj = foliage.build_tree(skeleton, name=name)
                mesh = obj.data
                assert isinstance(mesh, bpy.types.Mesh)
                self.assertTrue(bool(np.isfinite(positions(mesh)).all()))
                report = health.report(obj, self_intersections=False, check_uv=False)
                self.assertGreater(report["faces"], 100)
                self.assertEqual(report["degenerate_faces"], 0)
                self.assertEqual(report["inconsistent_winding_edges"], 0)
                self.assertEqual(report["non_manifold_edges"], 0)
                self.assertEqual([m.name for m in mesh.materials if m is not None], [f"{name}_Bark", f"{name}_Leaves"])
                # The tree stands on the origin and is about as tall as asked.
                co = positions(mesh)
                self.assertGreater(float(co[:, 2].max()), 0.6 * skeleton.height)
                self.assertGreaterEqual(float(co[:, 2].min()), -0.05 * skeleton.height)

    def test_crown_normals_face_out(self) -> None:
        skeleton = foliage.grow(small(foliage.SPECIES["sakura"]), seed=3)
        obj = foliage.build_tree(skeleton)
        mesh = obj.data
        assert isinstance(mesh, bpy.types.Mesh)
        self.assertIn(foliage.LEAF_GROUP, obj.vertex_groups)
        normals = np.empty(len(mesh.loops) * 3, dtype=np.float32)
        mesh.corner_normals.foreach_get("vector", normals)
        normals = normals.reshape(-1, 3)
        corner = loop_vertices(mesh)
        leaf = point_attribute(mesh, "leaf")
        is_leaf = leaf[corner] >= 0
        outward = positions(mesh)[corner[is_leaf]] - skeleton.crown_center
        outward /= np.linalg.norm(outward, axis=1, keepdims=True)
        self.assertGreater(float(np.mean(np.sum(normals[is_leaf] * outward, axis=1))), 0.6)
        plain = foliage.build_tree(skeleton, crown_normals=False)
        plain_mesh = plain.data
        assert isinstance(plain_mesh, bpy.types.Mesh)
        flat = np.empty(len(plain_mesh.loops) * 3, dtype=np.float32)
        plain_mesh.corner_normals.foreach_get("vector", flat)
        flat = flat.reshape(-1, 3)[is_leaf]
        self.assertLess(float(np.mean(np.sum(flat * outward, axis=1))), 0.6)

    def test_min_radius_and_bad_settings(self) -> None:
        skeleton = foliage.grow(small(foliage.SPECIES["broadleaf"]), seed=1)
        full = foliage.build_tree(skeleton)
        trimmed = foliage.build_tree(skeleton, min_radius=0.02, leaves=False)
        full_mesh, trimmed_mesh = full.data, trimmed.data
        assert isinstance(full_mesh, bpy.types.Mesh) and isinstance(trimmed_mesh, bpy.types.Mesh)
        self.assertLess(len(trimmed_mesh.polygons), 0.5 * len(full_mesh.polygons))
        self.assertLess(trimmed["agent_foliage"]["branches"], full["agent_foliage"]["branches"])
        self.assertEqual(trimmed["agent_foliage"]["leaves"], 0)
        for kwargs in ({"ring_segments": 2}, {"bark_texel_density": 0.0}, {"leaf_atlas": (0, 2)},
                       {"min_radius": -1.0}):
            with self.assertRaises(ValueError, msg=str(kwargs)):
                _ = foliage.build_tree(skeleton, **kwargs)  # pyright: ignore[reportArgumentType]


if __name__ == "__main__":
    unittest.main()
