# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUninitializedInstanceVariable=false

"""
Checks of ``validate_gap6_hero``'s loop replay, in Blender (it imports ``bpy``)::

    blender -b --factory-startup --python-exit-code 1 \\
        --python tools/agent/test_bootstrap.py -- tools/agent/test_validate_gap6_hero.py
"""

import tempfile
import unittest
from collections.abc import Sequence
from pathlib import Path
from typing import Any, override
from unittest import mock

import bmesh
import bpy
import numpy as np
import validate_gap6_hero as vhero  # pyright: ignore[reportImplicitRelativeImport] (run beside it: test_bootstrap puts tools/agent on sys.path)
from agent import loop, parts, regen

PAIR = {"question": "Which is better?", "packets": [{"order": "AB", "image": "ab.png"}, {"order": "BA", "image": "ba.png"}]}


def ball() -> bpy.types.Object:
    """A new icosphere "Ball" in the scene: its upper half the part ``dome``, the rest ``base``."""
    bm = bmesh.new()
    mesh = bpy.data.meshes.new("Ball")
    try:
        _ = bmesh.ops.create_icosphere(bm, subdivisions=2, radius=1.0)
        bm.to_mesh(mesh)
    finally:
        bm.free()
    obj = bpy.data.objects.new("Ball", mesh)
    scene = bpy.context.scene
    assert scene is not None
    scene.collection.objects.link(obj)
    centres = np.zeros(len(mesh.polygons) * 3)
    mesh.polygons.foreach_get("center", centres)
    _ = parts.assign(obj, ["dome" if z > 0.0 else "base" for z in centres.reshape(-1, 3)[:, 2]])
    return obj


def ribbon() -> bpy.types.Object:
    """A new curve object "Ribbon" in the scene: an object that cannot hold parts."""
    data = bpy.data.curves.new("Ribbon", 'CURVE')
    spline = data.splines.new('POLY')
    spline.points.add(1)
    obj = bpy.data.objects.new("Ribbon", data)
    scene = bpy.context.scene
    assert scene is not None
    scene.collection.objects.link(obj)
    return obj


class RunLoopTest(unittest.TestCase):
    """run_loop on a mocked loop: a step that asks for the part's regeneration, which is made."""

    out: Path
    seen: dict[str, list[str]]

    @override
    def setUp(self) -> None:
        _ = bpy.ops.wm.read_homefile(use_empty=True)
        self.out = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.seen = {}

    def replay(self, objects: Sequence[bpy.types.Object], *, rolled_back: bool) -> dict[str, Any]:
        """``run_loop`` on "dome": one critique answered, its step asking for a regeneration (after
        restoring the file, when ``rolled_back``), the regeneration given; it waits on the pair."""
        def step(_loop: str, _answer: object) -> dict[str, Any]:
            if rolled_back:  # The file restored: every object is a new one, under its old name.
                bpy.data.objects.remove(bpy.data.objects["Ball"])
                _ = ball()
            return {"reason": "no gain", "applied": [], "gates": {}, "regenerate": {"part": "dome"}, "done": False}

        def request(objs: Sequence[bpy.types.Object], _part: str, *_args: object, **_kwargs: object
                    ) -> dict[str, Any]:
            self.seen["request"] = [o.name for o in objs]
            return {"crop": str(self.out / "crop.png"), "tier": 1, "framing": {}, "bbox": [0, 0, 1, 1]}

        def integrate(owner: bpy.types.Object, _part: str, _path: str, **_kwargs: object) -> dict[str, Any]:
            self.seen["integrate"] = [owner.name, owner.type]
            return {"faces_after": 1}

        with mock.patch.object(loop, "begin", return_value={"loop": "L1", "packet": {}}), \
                mock.patch.object(loop, "step", side_effect=step), \
                mock.patch.object(loop, "take_regeneration", return_value={"pair": PAIR}), \
                mock.patch.object(loop, "abandon") as abandon, \
                mock.patch.object(regen, "request", side_effect=request), \
                mock.patch.object(regen, "integrate", side_effect=integrate):
            record = vhero.run_loop("dome", objects, [{"answers": {}}], [{"mesh": "dome.glb"}], "concept.png",
                                    self.out, "Asset", max_tries=3, size=256)
        abandon.assert_called_once_with("L1")
        return record

    def test_objects_are_found_again_after_a_rollback(self) -> None:
        """A try rolled back within a loop restores the file, so the objects given are gone: the
        regeneration is cropped and integrated on the objects as they are now (Phase C final M4)."""
        record = self.replay([ball()], rolled_back=True)
        self.assertEqual(self.seen, {"request": ["Ball"], "integrate": ["Ball", "MESH"]})
        self.assertEqual(record["waiting"]["kind"], "pair")
        self.assertEqual(record["regeneration"]["integrated"], {"faces_after": 1})

    def test_objects_without_parts_are_passed_over(self) -> None:
        """A curve among the asset's objects is drawn with them, and passed over when looking for the
        part's holder."""
        record = self.replay([ribbon(), ball()], rolled_back=False)
        self.assertEqual(self.seen, {"request": ["Ribbon", "Ball"], "integrate": ["Ball", "MESH"]})
        self.assertEqual(record["object"], "Ball")


if __name__ == "__main__":
    _ = unittest.main()
