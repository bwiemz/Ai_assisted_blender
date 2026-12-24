# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""What is measured of a part's quality without a critic (agent.evidence)."""

import math
import unittest
from typing import Any, cast, override

import bmesh
import bpy
import numpy as np
from agent import critique, defects, evidence, parts, snapshot
from mathutils import Vector


def mesh_of(obj: bpy.types.Object) -> bpy.types.Mesh:
    mesh = obj.data
    assert isinstance(mesh, bpy.types.Mesh)
    return mesh


def block(name: str = "Block") -> bpy.types.Object:
    """A unit cube of 32 faces along each edge, one part ``block``."""
    bm = bmesh.new()
    _ = bmesh.ops.create_cube(bm, size=1.0)
    _ = bmesh.ops.subdivide_edges(bm, edges=bm.edges[:], cuts=31, use_grid_fill=True)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    scene = bpy.context.scene
    assert scene is not None
    scene.collection.objects.link(obj)
    _ = parts.assign(obj, ["block"] * len(mesh.polygons))
    return obj


def dent(obj: bpy.types.Object, centre: tuple[float, float, float], radius: float, depth: float) -> None:
    """Roughen the block round ``centre``: every other vertex there pushed out along it."""
    middle = Vector(centre)
    for vertex in mesh_of(obj).vertices:
        if (vertex.co - middle).length < radius and vertex.index % 2:
            vertex.co += depth * middle.normalized()
    mesh_of(obj).update()


def silhouettes(*checks: tuple[str, str, float | None, bool | None]) -> dict[str, Any]:
    """A Gate 1 result with these silhouette checks: view, region, IoU, passed."""
    return {"checks": [{"name": "silhouette", "view": view, "region": region, "value": value, "passed": passed,
                        "threshold": 0.8} for view, region, value, passed in checks]}


def answers(**changed: str) -> dict[str, str]:
    """A critic's answers that find everything sound, but for those ``changed``."""
    return {**{q.id: q.passing for q in critique.RUBRIC}, **changed}


class EvidenceTest(unittest.TestCase):
    @override
    def setUp(self) -> None:
        _ = bpy.ops.wm.read_factory_settings(use_empty=True)

    def test_every_defect_has_a_domain(self) -> None:
        listed = [defect for names in evidence.DOMAINS.values() for defect in names]
        self.assertEqual(sorted(listed), sorted(critique.DEFECTS))

    def test_unevenness_tells_sound_from_damaged(self) -> None:
        """A block measures even; with lumps or melted edges put in, uneven."""
        self.assertLess(evidence.unevenness(block(), "block"), 0.01)
        for defect in ("lumpy", "melted_edges"):
            with self.subTest(defect=defect):
                obj = block(defect)
                _ = defects.inject(obj, defect, part="block", strength=1.0, seed=1)
                self.assertGreater(evidence.unevenness(obj, "block"), evidence.EVEN)

    def test_regions_find_the_damage(self) -> None:
        """A block roughened in the middle of its front and of its top, moved, turned and scaled:
        the regions are those two places, in the world, each seen from the way it faces."""
        obj = block()
        dent(obj, (0.0, -0.5, 0.0), 0.12, 0.02)
        dent(obj, (0.0, 0.0, 0.5), 0.12, 0.01)
        obj.location = (5.0, 0.0, 1.0)
        obj.scale = (2.0, 2.0, 2.0)
        obj.rotation_euler = (0.0, 0.0, math.radians(90.0))
        view_layer = bpy.context.view_layer
        assert view_layer is not None
        view_layer.update()
        found = evidence.regions(obj, "block")
        self.assertEqual(len(found), 2, found)
        np.testing.assert_allclose(found[0]["centre"], (6.0, 0.0, 1.0), atol=0.15)  # its front faces +X now
        np.testing.assert_allclose(found[1]["centre"], (5.0, 0.0, 2.0), atol=0.15)
        self.assertAlmostEqual(found[0]["radius"], 0.3, delta=0.05)
        for region, way in zip(found, ((1.0, 0.0, 0.0), (0.0, 0.0, 1.0)), strict=True):
            _ = snapshot.resolve_views([region["view"]])
            azimuth, elevation = (math.radians(float(v)) for v in region["view"][2:].split("el"))
            seen = (math.sin(azimuth) * math.cos(elevation), -math.cos(azimuth) * math.cos(elevation),
                    math.sin(elevation))
            self.assertGreater(float(np.dot(seen, way)), 0.7, region)
        self.assertGreater(found[0]["degrees"], found[1]["degrees"])
        self.assertEqual(evidence.regions(block("Even"), "block"), [])

    def test_measure_judges_domains_apart(self) -> None:
        """The surface is judged for hard kinds only, the silhouette with a concept only, the
        material where there is one to read; what is not measured says why."""
        obj = block()
        _ = defects.inject(obj, "lumpy", part="block", strength=1.0, seed=1)
        found = evidence.measure(obj, "block", kind="prop")
        self.assertEqual([found[d]["verdict"] for d in evidence.DOMAINS], ["suspect", "unmeasured", "unmeasured"])
        self.assertGreater(found["surface"]["value"], found["surface"]["limit"])
        self.assertTrue(found["regions"])
        self.assertIn("no concept", found["silhouette"]["why"])
        tree = evidence.measure(obj, "block", kind="vegetation")
        self.assertEqual((tree["surface"]["verdict"], tree["regions"]), ("unmeasured", []))
        self.assertIn("uneven by design", tree["surface"]["why"])
        good = evidence.measure(obj, "block", kind="prop", gates=silhouettes(
            ("front", "all", 0.9, True), ("front", "hair", None, None)))
        self.assertEqual((good["silhouette"]["verdict"], good["silhouette"]["value"]), ("sound", 0.9))
        bad = evidence.measure(obj, "block", kind="prop", gates=silhouettes(
            ("front", "all", 0.9, True), ("right", "body", 0.5, False)))
        self.assertEqual(bad["silhouette"]["verdict"], "suspect")
        self.assertIn("right body 0.50", bad["silhouette"]["why"])

    def test_material_like_plastic(self) -> None:
        """A dielectric smooth all over is suspect; metal, a rough one, or one whose roughness a
        texture varies is not."""
        obj = block()
        material = bpy.data.materials.new("Shell")
        material.use_nodes = True
        mesh_of(obj).materials.append(material)
        tree = material.node_tree
        assert tree is not None
        shader = next(n for n in tree.nodes if n.bl_idname == "ShaderNodeBsdfPrincipled")

        def verdict(roughness: float, metallic: float = 0.0) -> str:
            cast(Any, shader.inputs["Roughness"]).default_value = roughness
            cast(Any, shader.inputs["Metallic"]).default_value = metallic
            return str(evidence.measure(obj, "block", kind="prop")["material"]["verdict"])

        self.assertEqual([verdict(0.1), verdict(0.6), verdict(0.1, 1.0)], ["suspect", "sound", "sound"])
        noise = tree.nodes.new("ShaderNodeTexNoise")
        _ = tree.links.new(noise.outputs[0], shader.inputs["Roughness"])
        self.assertEqual(verdict(0.1), "sound")

    def test_verdicts(self) -> None:
        """Verified takes the critic and the measure; either alone is said to be alone, and a
        disagreement, or an answer as for a flawed asset, is inconclusive, never clean."""
        obj = block()
        sound = evidence.measure(obj, "block", kind="prop", gates=silhouettes(("front", "all", 0.9, True)))

        def said(measured: dict[str, Any], given: dict[str, str]) -> list[str]:
            found = evidence.verdicts(measured, given)
            self.assertTrue(all(each["verdict"] in evidence.VERDICTS and each["why"] for each in found.values()))
            return [found[domain]["verdict"] for domain in evidence.DOMAINS]

        self.assertEqual(said(sound, answers()), ["verified", "verified", "critic_only"])
        self.assertEqual(said(sound, answers(lumpy="yes")), ["inconclusive", "verified", "critic_only"])
        self.assertEqual(said(sound, {}), ["measured", "measured", "unchecked"])
        lumpy = block("Lumpy")
        _ = defects.inject(lumpy, "lumpy", part="block", strength=1.0, seed=1)
        self.assertEqual(said(evidence.measure(lumpy, "block", kind="prop"), answers()),
                         ["inconclusive", "critic_only", "critic_only"])

    def test_score(self) -> None:
        """Higher is better: evenness for a surface's defects, the mean IoU for an outline's; None
        for what cannot be measured."""
        obj = block()
        lumpy = block("Lumpy")
        _ = defects.inject(lumpy, "lumpy", part="block", strength=1.0, seed=1)
        even, uneven = (evidence.score(each, "block", "lumpy", None) for each in (obj, lumpy))
        assert even is not None and uneven is not None
        self.assertGreater(even, uneven)
        gates = silhouettes(("front", "all", 0.9, True), ("right", "all", 0.7, False))
        self.assertAlmostEqual(cast(float, evidence.score(obj, "block", "proportion_drift", gates)), 0.8)
        self.assertIsNone(evidence.score(obj, "block", "proportion_drift", silhouettes()))
        self.assertIsNone(evidence.score(obj, "block", "plastic", gates))


if __name__ == "__main__":
    import sys

    sys.argv = [__file__] + (sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    _ = unittest.main()
