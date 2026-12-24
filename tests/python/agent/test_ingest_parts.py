# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""``agent.ingest`` parts: segmenting a generated mesh by colour and splitting it."""

import unittest
from typing import Any, override

import agent
import bmesh
import bpy
import ingest_fixtures as fx
import numpy as np
import numpy.typing as npt


def mesh_of(obj: bpy.types.Object) -> bpy.types.Mesh:
    mesh = obj.data
    assert isinstance(mesh, bpy.types.Mesh)
    return mesh


def labels(obj: bpy.types.Object, name: str = "segment") -> npt.NDArray[np.int32]:
    attribute = mesh_of(obj).attributes.get(name)
    assert attribute is not None
    values = np.zeros(len(mesh_of(obj).polygons), dtype=np.int32)
    attribute.data.foreach_get("value", values)
    return values


def share_right(found: npt.NDArray[np.int32], hair: npt.NDArray[np.bool_]) -> float:
    """The share of faces whose segment's majority (hair or skin) is their own."""
    right = 0
    for label in np.unique(found):
        members = hair[found == label]
        right += max(int(members.sum()), int((~members).sum()))
    return right / len(found)


def boundary_edges(obj: bpy.types.Object) -> int:
    bm = bmesh.new()
    try:
        bm.from_mesh(mesh_of(obj))
        return sum(1 for edge in bm.edges if edge.is_boundary)
    finally:
        bm.free()


class IngestPartsTest(unittest.TestCase):
    @override
    def setUp(self) -> None:
        _ = bpy.ops.wm.read_factory_settings(use_empty=True)

    def test_segment_two_colours(self) -> None:
        obj, hair = fx.painted_sphere()
        report = agent.ingest.segment(obj)
        self.assertEqual(report["attribute"], "segment")
        self.assertEqual(len(report["segments"]), 2)
        found = labels(obj)
        self.assertGreaterEqual(share_right(found, hair), 0.97)
        self.assertEqual(sum(s["faces"] for s in report["segments"]), len(mesh_of(obj).polygons))
        # Face sets follow the segments.
        face_sets = labels(obj, ".sculpt_face_set")
        self.assertEqual(len(np.unique(face_sets)), 2)
        self.assertTrue((face_sets > 0).all())
        top = next(s for s in report["segments"] if s["bbox"][0][2] > 0.5)
        np.testing.assert_allclose(top["mean_color"], fx.HAIR, atol=0.02)
        self.assertGreater(top["bbox"][0][2], fx.CAP - 0.1)
        self.assertAlmostEqual(sum(s["area"] for s in report["segments"]), 4.0 * np.pi, delta=0.1)

    def test_segment_smooths_noise(self) -> None:
        obj, hair = fx.painted_sphere(noise=0.05, seed=3)
        report = agent.ingest.segment(obj)
        self.assertEqual(len(report["segments"]), 2)
        self.assertGreaterEqual(share_right(labels(obj), hair), 0.95)

    def test_separate_and_fill(self) -> None:
        obj, _hair = fx.painted_sphere()
        segments = agent.ingest.segment(obj)["segments"]
        cap = next(s["id"] for s in segments if s["bbox"][0][2] > 0.5)
        faces_before = len(mesh_of(obj).polygons)
        parts = agent.ingest.separate(obj, names={cap: "hair"})
        self.assertEqual(len(parts), 2)
        self.assertEqual(len(mesh_of(obj).polygons), faces_before)  # the source is kept
        names = {part.name for part in parts}
        self.assertIn("Painted_hair", names)
        self.assertIn(f"Painted_{1 - cap}", names)
        head = bpy.data.objects["Painted_hair"]
        self.assertEqual(boundary_edges(head), 0)
        self.assertEqual(boundary_edges(bpy.data.objects[f"Painted_{1 - cap}"]), 0)
        # The cap faces outward: the part encloses a positive volume.
        self.assertGreater(fx.signed_volume(head), 0.0)
        self.assertEqual(head.matrix_world, obj.matrix_world)
        self.assertEqual(len(mesh_of(head).materials), 1)

        # Again: the same objects, their meshes replaced.
        again = agent.ingest.separate(obj, names={cap: "hair"})
        self.assertEqual({part.name for part in again}, names)

    def test_bad_arguments_name_themselves(self) -> None:
        obj, _hair = fx.painted_sphere()
        with self.assertRaisesRegex(ValueError, "segment"):
            _ = agent.ingest.separate(obj)
        calls: list[tuple[Any, str]] = [
            (lambda: agent.ingest.segment(obj, parts="SOME"), "parts"),
            (lambda: agent.ingest.segment(obj, parts=0), "parts"),
            (lambda: agent.ingest.segment(obj, by=("COLOUR",)), "by"),
            (lambda: agent.ingest.segment(obj, by=()), "by"),
            (lambda: agent.ingest.segment(obj, smooth=-1.0), "smooth"),
            (lambda: agent.ingest.segment(obj, min_faces=-1), "min_faces"),
            (lambda: agent.ingest.segment(obj, attribute="UVMap"), "UVMap"),
            (lambda: agent.ingest.segment(obj, parts=2) and agent.ingest.separate(obj, names={7: "x"}), "7"),
            (lambda: agent.ingest.separate(obj, attribute="UVMap"), "UVMap"),
        ]
        for call, name in calls:
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, name):
                call()
        with self.assertRaisesRegex(TypeError, "obj"):
            _ = agent.ingest.segment(bpy.data.objects.new("Empty", None))


if __name__ == "__main__":
    _ = unittest.main()
