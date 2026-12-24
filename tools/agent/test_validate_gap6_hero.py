# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUninitializedInstanceVariable=false

"""
Checks of ``validate_gap6_hero``'s answers, fit mask, hair guides and loop replay with its
regeneration (on the real loop, and on a mocked one that rolls a try back), in Blender (it
imports ``bpy``)::

    blender -b --factory-startup --python-exit-code 1 \\
        --python tools/agent/test_bootstrap.py -- tools/agent/test_validate_gap6_hero.py
"""

import math
import os
import tempfile
import unittest
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, cast, override
from unittest import mock

import bmesh
import bpy
import numpy as np
import validate_gap6_hero as vhero  # pyright: ignore[reportImplicitRelativeImport] (run beside it: test_bootstrap puts tools/agent on sys.path)
from agent import critique as rubric
from agent import gate, hero, image, loop, parts, regen

WIN = {"ab": {"winner": "left"}, "ba": {"winner": "right"}}
LOSE = {"ab": {"winner": "right"}, "ba": {"winner": "left"}}
#: A loop pair's answer keeping the after (the before is A: on the left of AB, the right of BA).
AFTER = {"ab": {"winner": "right"}, "ba": {"winner": "left"}}
#: Each question's answer for a sound part (a waiting critique does not tell its critic).
PASSING = {question.id: question.passing for question in rubric.RUBRIC}


def head() -> bpy.types.Object:
    """
    A new file holding a UV sphere (radius 0.1) with part ``eye_L`` (the faces within 35 degrees of
    -Y, facing the front camera) and ``head`` (the rest), a skin texture, tagged a T1 character.
    """
    _ = bpy.ops.wm.read_factory_settings(use_empty=True)
    mesh = bpy.data.meshes.new("Head")
    bm = bmesh.new()
    try:
        _ = bm.loops.layers.uv.new("UVMap")
        _ = bmesh.ops.create_uvsphere(bm, u_segments=48, v_segments=24, radius=0.1, calc_uvs=True)
        bm.to_mesh(mesh)
    finally:
        bm.free()
    obj = bpy.data.objects.new("Head", mesh)
    cast(bpy.types.Scene, bpy.context.scene).collection.objects.link(obj)
    centres = np.zeros(len(mesh.polygons) * 3)
    mesh.polygons.foreach_get("center", centres)
    centres = centres.reshape(-1, 3)
    facing = -centres[:, 1] / np.linalg.norm(centres, axis=1) > math.cos(math.radians(35.0))
    _ = parts.stamp(obj, "head")
    _ = parts.stamp(obj, "eye_L", np.flatnonzero(facing))
    skin = bpy.data.images.new("Skin", 256, 256)
    skin.pixels.foreach_set(cast(Any, np.tile(np.array([0.9, 0.7, 0.6, 1.0], dtype=np.float32), 256 * 256)))
    material = bpy.data.materials.new("SkinMaterial")
    material.use_nodes = True
    tree = material.node_tree
    assert tree is not None
    texture = cast(bpy.types.ShaderNodeTexImage, tree.nodes.new("ShaderNodeTexImage"))
    texture.image = skin
    inputs, outputs = tree.nodes["Principled BSDF"].inputs, texture.outputs
    assert inputs is not None and outputs is not None
    _ = tree.links.new(outputs["Color"], inputs["Base Color"])
    mesh.materials.append(material)
    _ = gate.tag_asset(obj, tier=vhero.TIER, kind=vhero.KIND)
    return obj


def generated(path: Path) -> None:
    """The paid call's mesh as the agent saves it: an icosphere of radius 3 cm, as OBJ; the scene is left as it was."""
    mesh = bpy.data.meshes.new("Regenerated")
    bm = bmesh.new()
    try:
        _ = bmesh.ops.create_icosphere(bm, subdivisions=3, radius=0.03)
        bm.to_mesh(mesh)
    finally:
        bm.free()
    obj = bpy.data.objects.new("Regenerated", mesh)
    scene = cast(bpy.types.Scene, bpy.context.scene)
    scene.collection.objects.link(obj)
    for other in scene.objects:
        other.select_set(other == obj)
    _ = bpy.ops.wm.obj_export(filepath=str(path), export_selected_objects=True, export_materials=False)
    bpy.data.objects.remove(obj)
    bpy.data.meshes.remove(mesh)


def critique(item: Mapping[str, Any], *flaw: tuple[str, str, int]) -> dict[str, Any]:
    """An answer to a waiting critique: every question as for a sound part, and the flaw given, if any."""
    return {"answers": {q["id"]: PASSING[q["id"]] for q in cast(list[dict[str, Any]], item["questions"])},
            "critique": [{"part": part, "defect": defect, "severity": severity} for part, defect, severity in flaw]}


class ValidateGap6HeroTest(unittest.TestCase):
    tmp: tempfile.TemporaryDirectory[str]
    out: Path
    old: str | None
    runs: int

    @override
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.out = Path(self.tmp.name)
        self.old = os.environ.get("BLENDER_AGENT_LABELS")
        self.runs = 0
        os.environ["BLENDER_AGENT_LABELS"] = str(self.out / "labels")

    @override
    def tearDown(self) -> None:
        if self.old is None:
            os.environ.pop("BLENDER_AGENT_LABELS", None)
        else:
            os.environ["BLENDER_AGENT_LABELS"] = self.old
        _ = bpy.ops.wm.read_homefile(use_empty=True)
        self.tmp.cleanup()

    def concept(self) -> str:
        """A front concept for the head: a dark disc on white, 256 pixels a side."""
        rows, columns = np.mgrid[0:256, 0:256]
        pixels = np.ones((256, 256, 4), np.float32)
        pixels[(rows - 128) ** 2 + (columns - 128) ** 2 < 100 ** 2, :3] = 0.1
        path = self.out / "concept.png"
        image.write(str(path), pixels, origin="TOP")
        return str(path)

    def run_loop(self, answers: list[Any], made: list[Any]) -> dict[str, Any]:
        """The validator's replay on a fresh head and a fresh label store, as each of its runs has."""
        self.runs += 1
        os.environ["BLENDER_AGENT_LABELS"] = str(self.out / f"labels_{self.runs}")
        obj = head()
        return vhero.run_loop("eye_L", [obj], answers, made, self.concept(), self.out / f"run_{self.runs}",
                              gate.asset_of([obj]), max_tries=3, size=64)

    def test_pair_ids_and_tournament_answers(self) -> None:
        """A pair's item is t<i>_<j> from its folder; the round robin's answers wait for every pair, the last given counting."""
        packets = [{"path": str(self.out / "tournament" / "0_1" / "ab.png")},
                   {"path": str(self.out / "tournament" / "0_2" / "ab.png")}]
        self.assertEqual([vhero.pair_id(packets, i) for i in range(2)], ["t0_1", "t0_2"])
        self.assertIsNone(vhero.tournament_answers(packets, {"t0_1": [WIN]}))
        self.assertIsNone(vhero.tournament_answers(packets, {"t0_1": [WIN], "t0_2": []}))
        found = vhero.tournament_answers(packets, {"t0_1": [LOSE, WIN], "t0_2": [LOSE]})
        self.assertEqual(found, [[WIN["ab"], WIN["ba"]], [LOSE["ab"], LOSE["ba"]]])

    def test_fit_mask_cuts_the_hair_and_keeps_the_mirrored_core(self) -> None:
        """Rows above HEAD_TOP go, and so does what has no mirror about AXIS; the rest is the concept's."""
        width = round(2 * vhero.AXIS + 1)
        pixels = np.ones((300, width, 4), np.float32)
        pixels[50:280, 380:470, :3] = 0.1  # the body, mirrored about AXIS (380 <-> 469)
        pixels[100:200, 470:520, :3] = 0.1  # a twin tail on one side only
        path = self.out / "sheet.png"
        image.write(str(path), pixels, origin="TOP")
        found = vhero.fit_mask(str(path))
        self.assertEqual(found.shape, (300, width))
        self.assertFalse(found[:vhero.HEAD_TOP].any())
        self.assertTrue(found[vhero.HEAD_TOP:280, 380:470].all())
        self.assertFalse(found[:, 470:].any())
        self.assertEqual(int(found.sum()), (280 - vhero.HEAD_TOP) * 90)

    def test_hair_guides_cover_her_head(self) -> None:
        """Five bangs to the brows, six side locks, seven at the back and eight twin-tail strands to the hips, rooted on the skull."""
        _ = bpy.ops.wm.read_factory_settings(use_empty=True)
        built = hero.base_character(name="Probe", height=1.6)
        marks = vhero.landmarks(bpy.data.objects[str(built["mesh"])])
        lines = vhero.hair_guides(marks)
        self.assertEqual([len(line) for line in lines], [4] * 5 + [6] * 6 + [6] * 7 + [8] * 8)
        eyes = float((marks["eye_top_L"][2] + marks["eye_top_R"][2]) / 2.0)
        hip = float((marks["hip_L"][2] + marks["hip_R"][2]) / 2.0)
        self.assertTrue(all(line[0][2] > eyes for line in lines))
        self.assertTrue(all(abs(line[-1][2] - (eyes + 0.02)) < 1e-9 for line in lines[:5]))
        self.assertTrue(all(abs(line[-1][2] - hip) < 1e-9 for line in lines[-8:]))

    def test_run_loop_waits_for_the_regeneration_then_takes_it_in(self) -> None:
        """A loop that asks for a regeneration waits on regen_<part> with the crop; given the mesh, the
        part is replaced and judged as a pair against the part as it was (take_regeneration); kept, the
        loop goes on from it, and a clean critique then ends it, counted as regenerated."""
        first = self.run_loop([], [])
        self.assertEqual((first["state"], first["waiting"]["kind"], first["waiting"]["id"]), ("waiting", "critique",
                                                                                             "eye_L"))
        item = first["waiting"]
        asked = critique(item, ("eye_L", "inconsistent_back", 2))
        waiting = self.run_loop([asked], [])
        held = waiting["waiting"]
        self.assertEqual((held["id"], held["kind"], held["part"], held["tier"]), ("regen_eye_L", "regen", "eye_L", 1))
        self.assertTrue(Path(held["pictures"]["crop"]).is_file())
        self.assertIsNone(waiting["regeneration"]["integrated"])
        mesh_path = self.out / "eye.obj"
        generated(mesh_path)
        record = {"mesh": str(mesh_path), "task": "test"}
        taken = self.run_loop([asked], [record])
        self.assertEqual((taken["state"], taken["waiting"]["kind"], taken["waiting"]["id"]),
                         ("waiting", "pair", "eye_L"))
        self.assertIs(taken["log"][-1]["taken"], True)
        self.assertEqual(sorted(taken["waiting"]["pictures"]), ["ab", "ba"])
        integrated = taken["regeneration"]["integrated"]
        self.assertNotIn("error", integrated)
        self.assertGreater(integrated["faces_after"], 0)
        self.assertEqual(taken["regeneration"]["agent"], record)
        kept = self.run_loop([asked, AFTER], [record])
        self.assertEqual((kept["waiting"]["kind"], kept["log"][-1]["kept"]), ("critique", True))
        done = self.run_loop([asked, AFTER, critique(item)], [record])
        self.assertEqual(done["state"], "done")
        outcome = done["outcome"]
        self.assertEqual((outcome["regenerated"], outcome["paid"], outcome["refused"]), (True, 1, 0))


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
            return {"reason": "no gain", "applied": [], "gates": {}, "regenerate": {"part": "dome"}, "done": False,
                    "rivals": None, "packet": None, "verdict": None}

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
