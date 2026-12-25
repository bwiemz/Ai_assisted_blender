# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false

"""Whole hairstyles (agent.hairstyle): every style on both heads covers the scalp, stays out of the body and leaves the face
free, its locks bend smoothly, meet in clumps and narrow to their tips, and its settings do what they say."""

import os
import tempfile
import unittest
from typing import Any, ClassVar, cast, override

import bmesh
import bpy
import numpy as np
import numpy.typing as npt
from agent import _hung, _things, create, hair, hairstyle, hero, parts
from mathutils import Vector
from mathutils.bvhtree import BVHTree

Floats = npt.NDArray[np.float64]


def mesh_of(obj: bpy.types.Object) -> bpy.types.Mesh:
    mesh = obj.data
    assert isinstance(mesh, bpy.types.Mesh)
    return mesh


def positions(obj: bpy.types.Object) -> Floats:
    co = np.zeros(len(mesh_of(obj).vertices) * 3)
    mesh_of(obj).vertices.foreach_get("co", co)
    return co.reshape(-1, 3)


def strands_of(obj: bpy.types.Object) -> tuple[npt.NDArray[np.int64], list[str]]:
    """Each point's strand, and each strand's part."""
    mesh = mesh_of(obj)
    of_face = np.zeros(len(mesh.polygons), dtype=np.int32)
    cast(bpy.types.IntAttribute, mesh.attributes["hair_strand"]).data.foreach_get("value", of_face)
    found = np.zeros(len(mesh.vertices), dtype=np.int64)
    kinds = [""] * (int(of_face.max()) + 1)
    names = parts.names(obj)
    ids = np.zeros(len(mesh.polygons), dtype=np.int32)
    cast(bpy.types.IntAttribute, mesh.attributes[parts.PART_ATTRIBUTE]).data.foreach_get("value", ids)
    for face, strand, part in zip(mesh.polygons, of_face.tolist(), ids.tolist(), strict=True):
        found[list(face.vertices)] = strand
        kinds[strand] = names[part]
    return found, kinds


def rings(obj: bpy.types.Object, strand: int) -> Floats:
    """A lock's rings of six points, and its tip six times: (rings, 6, 3)."""
    return ringed(positions(obj)[strands_of(obj)[0] == strand])


def ringed(co: Floats) -> Floats:
    """``rings`` of a lock's own points."""
    found = np.concatenate((co[:-1].reshape(-1, 6, 3), np.repeat(co[-1:], 6, axis=0)[None]))
    closed = np.abs(found[-1, 0] - found[-2].mean(axis=0)).max().item() < 1e-4  # a blunt end, closed by a point
    return found[:-1] if closed else found


def skin(body: bpy.types.Object) -> BVHTree:
    """The body without its drawn lines and with its openings closed."""
    bm = bmesh.new()
    try:
        bm.from_mesh(mesh_of(body))
        hung = _hung.points(mesh_of(body))
        if hung is not None:
            bm.verts.ensure_lookup_table()
            bmesh.ops.delete(bm, geom=[bm.verts[k] for k in np.flatnonzero(hung).tolist()], context='VERTS')
        _ = bmesh.ops.holes_fill(bm, edges=[e for e in bm.edges if e.is_boundary], sides=0)
        _ = bmesh.ops.triangulate(bm, faces=list(bm.faces))
        return BVHTree.FromBMesh(bm)
    finally:
        bm.free()


def depth(tree: BVHTree, points: Floats) -> Floats:
    """How far each of ``points`` is inside the closed ``tree``; 0 outside it."""
    found = np.zeros(len(points))
    ways = [Vector(way).normalized() for way in ((0.3, 0.2, 1.0), (-0.9, 0.4, 0.1), (0.1, 1.0, -0.2))]
    for k, point in enumerate(points.tolist()):
        at, _normal, _face, distance = tree.find_nearest(Vector(point))
        if at is None or distance is None or distance > 0.05:
            continue
        inside = 0
        for way in ways:
            crossings, start = 0, Vector(point)
            while (hit := tree.ray_cast(start, way)[0]) is not None:
                crossings, start = crossings + 1, hit + 1e-5 * way
            inside += crossings % 2
        found[k] = distance if inside >= 2 else 0.0
    return found


class HairstyleTest(unittest.TestCase):
    paths: ClassVar[dict[str, str]] = {}

    @override
    @classmethod
    def setUpClass(cls) -> None:
        folder = tempfile.mkdtemp(prefix="agent_hairstyle_")
        for style in ("ANIME", "BASE"):
            bpy.ops.wm.read_homefile(use_empty=True, use_factory_startup=True)
            _ = hero.base_character(style=style, name="Body")
            cls.paths[style] = os.path.join(folder, f"{style}.blend")
            _ = bpy.ops.wm.save_as_mainfile(filepath=cls.paths[style])

    def body(self, style: str = "ANIME") -> bpy.types.Object:
        _ = bpy.ops.wm.open_mainfile(filepath=self.paths[style])
        return next(obj for obj in bpy.data.objects if "agent_landmarks" in obj)

    def at(self, body: bpy.types.Object, mark: str) -> Floats:
        marks = cast(dict[str, int], cast(Any, body["agent_landmarks"]).to_dict())
        return positions(body)[marks[mark]]

    def test_every_style_on_both_heads(self) -> None:
        """Out of the body, off the face and over the scalp."""
        for look in ("ANIME", "BASE"):
            body = self.body(look)
            tree = skin(body)
            crown, chin, eye = self.at(body, "crown"), self.at(body, "chin"), self.at(body, "eye_top_L")
            tall = float(crown[2] - chin[2])
            for style in hairstyle.STYLES:
                for bangs in hairstyle.BANGS:
                    with self.subTest(head=look, style=style, bangs=bangs):
                        made = hairstyle.build(body, style=style, bangs=bangs, length=0.25 if style == "SHORT" else 0.6)
                        co = positions(made)
                        self.assertTrue(np.isfinite(co).all())
                        self.assertLess(len(mesh_of(made).polygons), 22000)
                        strand, kinds = strands_of(made)
                        self.assertEqual({"hair_cap", "hair_back"} - set(kinds), set())
                        self.assertEqual("hair_bangs" in kinds, bangs != "NONE")
                        # Roots, the cap's rim and the half of a bun next to the head are in it.
                        away = cast(bpy.types.FloatAttribute, mesh_of(made).attributes["hair_root_distance"])
                        rooted = np.array([item.value for item in away.data]) < 0.3
                        loose = (strand > 0) & ~rooted & (np.array(kinds)[strand] != "hair_bun")
                        self.assertLess(depth(tree, co[loose]).max().item(), 0.0025)
                        # Nothing over the mouth, and nothing but the fringe over the brow.
                        front = (np.abs(co[:, 0]) < 0.14 * tall) & (co[:, 1] < eye[1] + 0.02 * tall)
                        self.assertFalse((front & (co[:, 2] < chin[2] + 0.30 * tall) & (co[:, 2] > chin[2])).any())
                        # From above and behind there is hair before there is skin.
                        over = BVHTree.FromPolygons(co.tolist(), [tuple(f.vertices) for f in mesh_of(made).polygons])
                        middle = Vector((0.5 * (crown + chin) + (0.0, 0.01, 0.10 * tall)).tolist())
                        for way in ((0, 0, 1), (0, 1, 0.3), (0.6, 0.6, 0.5), (-0.6, 0.6, 0.5), (0, 0.6, 1), (0.8, 0.1, 0.8)):
                            ray = Vector(way).normalized()
                            hit = over.ray_cast(middle + ray, -ray)[3]
                            bare = tree.ray_cast(middle + ray, -ray)[3]
                            assert hit is not None and bare is not None
                            self.assertLess(hit, bare, way)

    def test_locks_bend_smoothly_and_narrow_to_a_point(self) -> None:
        body = self.body()
        for style, length in (("LOOSE", 0.8), ("SHORT", 0.24), ("PONYTAIL", 0.7), ("TWIN_TAILS", 0.7)):
            made = hairstyle.build(body, style=style, length=length, wave=0.6, wisps=0.0)
            of_point, kinds = strands_of(made)
            for strand in range(1, len(kinds), 5):
                found = rings(made, strand)
                middle = found.mean(axis=1)
                ways = np.diff(middle, axis=0)
                ways /= np.linalg.norm(ways, axis=1)[:, None]
                bend = np.degrees(np.arccos(np.clip((ways[1:] * ways[:-1]).sum(axis=1), -1.0, 1.0)))
                self.assertLess(bend.max().item(), 50.0, (style, strand, kinds[strand]))
            points = positions(made)
            for strand in range(1, len(kinds)):
                found = ringed(points[of_point == strand])
                wide = np.linalg.norm(found[:, 0] - found[:, 3], axis=1)
                if (wide[-1] < 1e-6).item():  # not combed into a tie
                    # By length, not by ring: how many rings a lock has differs from one computer to the next.
                    way = np.cumsum(np.linalg.norm(np.diff(found.mean(axis=1), axis=0, prepend=found[:1].mean(axis=1)), axis=1))
                    widest = int(wide.argmax())
                    seen = (style, strand, kinds[strand], wide.round(4).tolist())
                    self.assertLess(way[widest].item() / way[-1].item(), 0.8, seen)
                    self.assertTrue((np.diff(wide[widest:]) < 0.001).all(), seen)

    def test_clumps_close_at_their_tips(self) -> None:
        body = self.body()

        def nearest(clump: float) -> float:
            made = hairstyle.build(body, bangs="NONE", length=0.6, clump=clump, wisps=0.0, wave=0.0)
            strand, _kinds = strands_of(made)
            co = positions(made)
            tips = np.array([co[np.flatnonzero(strand == k)[-1]] for k in range(1, int(strand.max()) + 1)])
            apart = np.linalg.norm(tips[:, None, :2] - tips[None, :, :2], axis=2) + 9.0 * np.eye(len(tips))
            return float(np.median(apart.min(axis=1)))

        self.assertLess(nearest(1.0), 0.6 * nearest(0.0))

    def test_no_lock_folds(self) -> None:
        # One point pushed out of the head and the next one not: behind an ear a lock could turn right back.
        for style, length in (("LOOSE", 0.8), ("SHORT", 0.24), ("PONYTAIL", 0.7), ("TWIN_TAILS", 0.7)):
            made = hairstyle.build(self.body(), style=style, length=length, wave=0.6, wisps=0.0)
            points, (of_point, kinds) = positions(made), strands_of(made)
            for strand in range(1, len(kinds)):
                ways = np.diff(ringed(points[of_point == strand]).mean(axis=1), axis=0)
                ways /= np.linalg.norm(ways, axis=1)[:, None]
                bend = np.degrees(np.arccos(np.clip((ways[1:] * ways[:-1]).sum(axis=1), -1.0, 1.0)))
                self.assertLess(bend.max().item(), 50.0, (style, strand, kinds[strand], bend.round().tolist()))

    def test_settings(self) -> None:
        body = self.body()

        def made(**settings: Any) -> bpy.types.Object:
            return hairstyle.build(body, **settings)

        crown, chin = self.at(body, "crown"), self.at(body, "chin")
        for length in (0.3, 0.9):
            self.assertAlmostEqual(positions(made(length=length))[:, 2].min().item(), crown[2] - length, delta=0.05)
        short, long = (made(sides=share, style="BUN") for share in (0.1, 1.0))
        self.assertGreater(positions(short)[:, 2].min().item(), chin[2])
        self.assertLess(positions(long)[:, 2].min().item(), chin[2] - 0.05)
        self.assertNotIn("hair_ahoge", parts.names(made()).values())
        standing = made(ahoge=1.0)
        self.assertIn("hair_ahoge", parts.names(standing).values())
        self.assertGreater(positions(standing)[:, 2].max().item(), crown[2] + 0.05)
        full, high = (positions(made(fringe=share, wisps=0.0, sides=0.0, style="BUN"))[:, :] for share in (1.0, 0.0))
        low = [co[(np.abs(co[:, 0]) < 0.03) & (co[:, 1] < -0.1), 2].min().item() for co in (full, high)]
        self.assertGreater(low[1] - low[0], 0.025)
        self.assertGreater(np.ptp(positions(made(spread=1.0))[:, 0]).item(), np.ptp(positions(made(spread=0.0))[:, 0]).item())
        up, down = (positions(made(style="PONYTAIL", tie=share, length=0.7)) for share in (1.0, 0.0))
        self.assertGreater(up[:, 1].max().item(), down[:, 1].max().item())
        few, many = (strands_of(made(locks=count, wisps=0.0))[0].max() for count in (40, 160))
        self.assertGreater(many, 3 * few)

    def test_the_same_seed_makes_the_same_hair(self) -> None:
        body = self.body()
        first, again, other = (positions(hairstyle.build(body, seed=seed)) for seed in (4, 4, 5))
        np.testing.assert_array_equal(first, again)
        self.assertFalse(len(first) == len(other) and np.allclose(first, other))

    def test_the_hair_tools_work_on_it(self) -> None:
        body = self.body()
        made = hairstyle.build(body, style="TWIN_TAILS", length=0.6)
        self.assertEqual(hair.highlight_uvs(made, body), "HighlightUV")
        self.assertEqual(len(mesh_of(made).uv_layers), 2)
        self.assertEqual(hair.check(made, body, min_offset=-0.02)["penetrating_vertices"], 0)

    def test_stands_where_the_character_does(self) -> None:
        body = self.body()
        still = positions(hairstyle.build(body))
        rig = body.parent
        assert rig is not None
        rig.location, rig.rotation_euler = (1.0, 2.0, 0.5), (0.0, 0.0, 1.2)
        bpy.context.view_layer.update()
        moved = positions(hairstyle.build(body))
        turn = np.array(body.matrix_world, dtype=np.float64)
        back = (moved - turn[:3, 3]) @ turn[:3, :3]
        for found, expected in ((back.min(axis=0), still.min(axis=0)), (back.max(axis=0), still.max(axis=0))):
            np.testing.assert_allclose(found, expected, atol=1e-3)

    def test_refuses(self) -> None:
        body = self.body()
        for settings, says in (({"style": "MOHAWK"}, "style"), ({"bangs": 3}, "bangs"), ({"clump": 2.0}, "clump"),
                               ({"length": 0.0}, "length"), ({"locks": 3}, "locks"), ({"curl": -2.0}, "curl")):
            with self.assertRaisesRegex(ValueError, says):
                _ = hairstyle.build(body, **cast(Any, settings))
        bpy.ops.mesh.primitive_cube_add()
        cube = bpy.context.object
        assert cube is not None
        with self.assertRaisesRegex(ValueError, "agent_landmarks"):
            _ = hairstyle.build(cube)

    def test_create_offers_the_same(self) -> None:
        self.assertEqual((_things._HAIRSTYLES, _things._BANGS), (hairstyle.STYLES, hairstyle.BANGS))  # pyright: ignore[reportPrivateUsage]
        body = self.body()
        told = create.make("HAIR", {"style": "PONYTAIL", "bangs": "PARTED"}, on=body)
        obj = bpy.data.objects[str(told["object"])]
        self.assertIn("hair_tail", parts.names(obj).values())
        self.assertIn("head", obj.vertex_groups)
        _ = create.change(obj, {"style": "BUN"})
        self.assertIn("hair_bun", parts.names(obj).values())


if __name__ == "__main__":
    unittest.main()
