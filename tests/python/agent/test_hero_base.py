# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false

"""The hero base data (agent.hero.base): MPFB2's body and Human Base Meshes' stylized head, bundled with
their provenance."""

import unittest
from typing import Any, cast, override

import bmesh
import bpy
import numpy as np
from agent import hero


def mesh_of(obj: bpy.types.Object) -> bpy.types.Mesh:
    mesh = obj.data
    assert isinstance(mesh, bpy.types.Mesh)
    return mesh


def boundary_loops(obj: bpy.types.Object) -> list[int]:
    """The vertex count of each open boundary loop of ``obj``; empty for a closed mesh. A boundary
    vertex on two loops at once (a pinch) makes this fail."""
    bm = bmesh.new()
    try:
        bm.from_mesh(mesh_of(obj))
        edges = [e for e in bm.edges if e.is_boundary]
        links: dict[int, list[int]] = {}
        for edge in edges:
            a, b = (v.index for v in edge.verts)
            links.setdefault(a, []).append(b)
            links.setdefault(b, []).append(a)
    finally:
        bm.free()
    assert all(len(ends) == 2 for ends in links.values()), "a boundary vertex on more than one loop"
    loops: list[int] = []
    seen: set[int] = set()
    for start in links:
        if start in seen:
            continue
        count, here, before = 0, start, -1
        while True:
            seen.add(here)
            count += 1
            here, before = next(v for v in links[here] if v != before), here
            if here == start:
                break
        loops.append(count)
    return loops


def positions(obj: bpy.types.Object, key: str | None = None) -> np.ndarray[Any, np.dtype[np.float64]]:
    mesh = mesh_of(obj)
    co = np.zeros(len(mesh.vertices) * 3)
    if key is None:
        mesh.vertices.foreach_get("co", co)
    else:
        keys = mesh.shape_keys
        assert keys is not None
        keys.key_blocks[key].data.foreach_get("co", co)
    return co.reshape(-1, 3)


class HeroBaseTest(unittest.TestCase):
    @override
    def setUp(self) -> None:
        _ = bpy.ops.wm.read_factory_settings(use_empty=True)

    def test_load_body_and_head(self) -> None:
        """Each loads into the scene with its provenance; the body has 10-20 ``build_*`` keys, each
        moving it, and no other key but its basis; each has one open neck loop for the join; a
        second load is a new object named the Blender way."""
        body = hero.base.load("BODY")
        head = hero.base.load("HEAD")
        scene = bpy.context.scene
        assert scene is not None
        for obj in (body, head):
            with self.subTest(obj=obj.name):
                self.assertEqual(obj.type, "MESH")
                self.assertIn(obj.name, scene.objects)
                provenance = cast(dict[str, Any], obj["agent_provenance"].to_dict())
                self.assertEqual(sorted(provenance), ["licence", "source", "url", "version"])
                self.assertTrue(all(isinstance(value, str) and value for value in provenance.values()))
                self.assertTrue(provenance["url"].startswith("https://"))
                self.assertEqual(len(boundary_loops(obj)), 1)
        keys = mesh_of(body).shape_keys
        assert keys is not None
        names = [block.name for block in keys.key_blocks]
        built = [name for name in names if name.startswith("build_")]
        self.assertEqual(names, ["Basis", *built])
        self.assertTrue(10 <= len(built) <= 20, built)
        basis = positions(body, "Basis")
        np.testing.assert_allclose(positions(body), basis)
        for name in built:
            with self.subTest(key=name):
                block = keys.key_blocks[name]
                self.assertGreater(float(np.abs(positions(body, name) - basis).max()), 1e-3)
                self.assertEqual((block.value, block.slider_min, block.slider_max), (0.0, 0.0, 1.0))
        self.assertIsNone(mesh_of(head).shape_keys)
        again = hero.base.load("BODY")
        self.assertEqual(again.name, f"{body.name}.001")
        self.assertIsNot(again.data, body.data)

    def test_body_has_no_ccby(self) -> None:
        """Every object in the bundled file is one :func:`load` gives, and each is CC0."""
        libraries: Any = bpy.data.libraries  # The type stubs give `load` no context-manager type.
        with libraries.load(str(hero.base.DATA)) as (source, _target):
            held = sorted(cast(list[str], source.objects))
        self.assertEqual(held, sorted(hero.base.OBJECTS.values()))
        for which in hero.base.KINDS:
            with self.subTest(which=which):
                self.assertEqual(hero.base.load(which)["agent_provenance"]["licence"], "CC0-1.0")

    def test_no_leftovers(self) -> None:
        """Neither object brings anything from its source file but its mesh: no custom property
        but ``agent_provenance``, no drivers, no modifiers."""
        for which in hero.base.KINDS:
            with self.subTest(which=which):
                obj = hero.base.load(which)
                self.assertEqual(list(obj.keys()), ["agent_provenance"])
                self.assertIsNone(obj.animation_data)
                self.assertEqual(len(obj.modifiers), 0)
                self.assertEqual(list(mesh_of(obj).keys()), [])

    def test_neck_loops_upright(self) -> None:
        """Each neck is cut where its wall is upright, so the join meets two near-vertical walls:
        the loop's mean normal (from its own faces) is within 6 degrees of horizontal, and for the
        head the loop is its neck's narrowest ring."""
        for which in hero.base.KINDS:
            with self.subTest(which=which):
                obj = hero.base.load(which)
                bm = bmesh.new()
                try:
                    bm.from_mesh(mesh_of(obj))
                    bm.normal_update()
                    loop = {v for e in bm.edges if e.is_boundary for v in e.verts}
                    tilt = float(np.mean([v.normal.z for v in loop]))
                    self.assertLess(abs(tilt), np.sin(np.radians(6.0)), tilt)
                    if which == "HEAD":
                        above = {e.other_vert(v) for v in loop for e in v.link_edges if not e.is_boundary}

                        def radius(verts: set[bmesh.types.BMVert]) -> float:
                            co = np.array([v.co[:] for v in verts])
                            return float(np.linalg.norm(co[:, :2] - co[:, :2].mean(axis=0), axis=1).mean())

                        self.assertLessEqual(radius(loop), radius(above))
                finally:
                    bm.free()

    def test_load_refuses_unknown(self) -> None:
        """An unknown kind is refused naming ``which`` and the kinds; a non-string by its type."""
        for bad in ("ARM", "body", ""):
            with self.subTest(which=bad), self.assertRaisesRegex(ValueError, "which.*BODY, HEAD"):
                _ = hero.base.load(bad)
        with self.assertRaisesRegex(TypeError, "which"):
            _ = hero.base.load(cast(Any, 3))
        self.assertEqual(len(bpy.data.objects), 0)


if __name__ == "__main__":
    _ = unittest.main()
