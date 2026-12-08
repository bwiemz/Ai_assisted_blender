# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# (tmp, folder and old are set in setUp, as unittest does)
# pyright: reportUninitializedInstanceVariable=false

"""Deliberate defects (agent.defects) and the defect benchmark that measures each gate against them."""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, cast, override

import agent_labels
import bmesh
import bpy
import numpy as np
import numpy.typing as npt
from agent import checkpoint, defects, gate, parts
from mathutils import Matrix

TOOLS = Path(__file__).resolve().parents[3] / "tools" / "agent"


def lidded_box(name: str = "Box") -> bpy.types.Object:
    """
    A cube cut 3 times along each edge: its top and the top row of its sides the part ``lid``
    (so the rim's sharp edges lie inside it), the rest ``box``, one material on all, the rim's
    edges marked sharp and creased.
    """
    bm = bmesh.new()
    mesh = bpy.data.meshes.new(name)
    try:
        _ = bmesh.ops.create_cube(bm, size=1.0)
        _ = bmesh.ops.subdivide_edges(bm, edges=bm.edges[:], cuts=3, use_grid_fill=True)
        bm.to_mesh(mesh)
    finally:
        bm.free()
    obj = bpy.data.objects.new(name, mesh)
    scene = bpy.context.scene
    assert scene is not None
    scene.collection.objects.link(obj)
    centres = np.zeros(len(mesh.polygons) * 3)
    mesh.polygons.foreach_get("center", centres)
    top = centres.reshape(-1, 3)[:, 2] > 0.25
    _ = parts.assign(obj, ["lid" if up else "box" for up in top])
    material = bpy.data.materials.new(f"{name}Paint")
    material.use_nodes = True
    mesh.materials.append(material)
    sharp = cast(Any, mesh.attributes.new("sharp_edge", 'BOOLEAN', 'EDGE'))
    crease = cast(Any, mesh.attributes.new("crease_edge", 'FLOAT', 'EDGE'))
    for edge in mesh.edges:
        ends = [mesh.vertices[v].co for v in cast(Any, edge.vertices)]
        rim = all(abs(co.z - 0.5) < 1e-6 and max(abs(co.x), abs(co.y)) > 0.5 - 1e-6 for co in ends)
        sharp.data[edge.index].value = rim
        crease.data[edge.index].value = 1.0 if rim else 0.0
    bpy.context.view_layer.update()
    return obj


def mesh_of(obj: bpy.types.Object) -> bpy.types.Mesh:
    mesh = obj.data
    assert isinstance(mesh, bpy.types.Mesh)
    return mesh


def evaluated(obj: bpy.types.Object) -> npt.NDArray[np.float64]:
    """Each vertex's position in the evaluated mesh (after shape keys and modifiers)."""
    held = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    mesh = held.to_mesh()
    assert mesh is not None
    try:
        co = np.zeros(len(mesh.vertices) * 3)
        mesh.vertices.foreach_get("co", co)
    finally:
        held.to_mesh_clear()
    return co.reshape(-1, 3)


def key_offsets(obj: bpy.types.Object) -> npt.NDArray[np.float64]:
    """What each shape key adds to the basis, per key and vertex."""
    keys = mesh_of(obj).shape_keys
    assert keys is not None
    found = []
    for block in keys.key_blocks:
        co = np.zeros(len(block.data) * 3)
        block.data.foreach_get("co", co)
        found.append(co.reshape(-1, 3))
    return np.stack(found) - found[0]


def corners(obj: bpy.types.Object) -> npt.NDArray[np.float64]:
    """Each face corner's position, in corner order."""
    mesh = obj.data
    assert isinstance(mesh, bpy.types.Mesh)
    co = np.zeros(len(mesh.vertices) * 3)
    mesh.vertices.foreach_get("co", co)
    verts = np.zeros(len(mesh.loops), np.int64)
    mesh.loops.foreach_get("vertex_index", verts)
    return co.reshape(-1, 3)[verts]


def face_state(obj: bpy.types.Object, faces: npt.NDArray[np.int64]) -> bytes:
    """The bytes of ``faces``' corner positions and material indices."""
    mesh = obj.data
    assert isinstance(mesh, bpy.types.Mesh)
    starts = np.zeros(len(mesh.polygons), np.int64)
    mesh.polygons.foreach_get("loop_start", starts)
    sizes = np.zeros(len(mesh.polygons), np.int64)
    mesh.polygons.foreach_get("loop_total", sizes)
    index = np.zeros(len(mesh.polygons), np.int64)
    mesh.polygons.foreach_get("material_index", index)
    every = corners(obj)
    rows = np.concatenate([np.arange(int(starts[f]), int(starts[f] + sizes[f])) for f in faces])
    return every[rows].tobytes() + index[faces].tobytes()


def figure(arm: bool) -> list[bpy.types.Object]:
    """A body box with a hair cap (part ``hair_top``) on top, and an arm held out when ``arm``."""
    made: list[bpy.types.Object] = []
    for name, size, centre, part in (("Body", (0.4, 0.3, 1.5), (0.0, 0.0, 0.75), None),
                                     ("Hair", (0.36, 0.36, 0.25), (0.0, 0.0, 1.625), "hair_top"),
                                     *((("Arm", (0.3, 0.1, 0.1), (0.35, -0.25, 1.0), None),) if arm else ())):
        bm = bmesh.new()
        mesh = bpy.data.meshes.new(name)
        try:
            _ = bmesh.ops.create_cube(bm, size=1.0, matrix=Matrix.LocRotScale(centre, None, size))
            bm.to_mesh(mesh)
        finally:
            bm.free()
        obj = bpy.data.objects.new(name, mesh)
        scene = bpy.context.scene
        assert scene is not None
        scene.collection.objects.link(obj)
        if part is not None:
            _ = parts.assign(obj, [part] * len(mesh.polygons))
        made.append(obj)
    bpy.context.view_layer.update()
    return made


class DefectsTest(unittest.TestCase):
    tmp: tempfile.TemporaryDirectory[str]
    folder: Path
    old: str | None

    @override
    def setUp(self) -> None:
        _ = bpy.ops.wm.read_factory_settings(use_empty=True)
        self.tmp = tempfile.TemporaryDirectory()
        self.folder = Path(self.tmp.name)
        self.old = os.environ.get("BLENDER_AGENT_LABELS")
        os.environ["BLENDER_AGENT_LABELS"] = str(self.folder / "labels")

    @override
    def tearDown(self) -> None:
        checkpoint.clear()
        if self.old is None:
            os.environ.pop("BLENDER_AGENT_LABELS", None)
        else:
            os.environ["BLENDER_AGENT_LABELS"] = self.old
        self.tmp.cleanup()

    def test_inject_each(self) -> None:
        box = lidded_box()
        lid, rest = parts.faces_of(box, "lid"), parts.faces_of(box, "box")
        good = checkpoint.push("good")
        for defect in defects.DEFECTS:
            with self.subTest(defect=defect):
                checkpoint.restore(good)
                box = bpy.data.objects["Box"]
                before_lid, before_rest = face_state(box, lid), face_state(box, rest)
                paint = bpy.data.materials["BoxPaint"]
                found = defects.inject(box, defect, part="lid", seed=1)
                self.assertEqual((found["defect"], found["part"], found["faces"]), (defect, "lid", len(lid)))
                self.assertEqual(face_state(box, rest), before_rest)  # the other part, byte for byte
                self.assertNotEqual(face_state(box, lid), before_lid)
                self.assertIs(bpy.data.materials["BoxPaint"], paint)  # the shared material is left alone
                self.assertIs(mesh_of(box).materials[0], paint)
                again = face_state(box, lid)
                checkpoint.restore(good)
                box = bpy.data.objects["Box"]
                _ = defects.inject(box, defect, part="lid", seed=1)
                self.assertEqual(face_state(box, lid), again)  # reproducible by seed
        checkpoint.restore(good)
        box = bpy.data.objects["Box"]
        _ = defects.inject(box, "lumpy", part="lid", seed=1)
        one = face_state(box, lid)
        checkpoint.restore(good)
        box = bpy.data.objects["Box"]
        _ = defects.inject(box, "lumpy", part="lid", seed=2)
        self.assertNotEqual(face_state(box, lid), one)  # another seed, other lumps
        checkpoint.restore(good)
        box = bpy.data.objects["Box"]
        found = defects.inject(box, "melted_edges", part="lid")
        mesh = box.data
        assert isinstance(mesh, bpy.types.Mesh)
        self.assertGreater(found["params"]["edges"], 0)
        self.assertFalse(any(item.value for item in cast(Any, mesh.attributes["sharp_edge"]).data))  # marks cleared
        self.assertEqual(max(item.value for item in cast(Any, mesh.attributes["crease_edge"]).data), 0.0)
        checkpoint.restore(good)
        box = bpy.data.objects["Box"]
        found = defects.inject(box, "plastic", part="lid")
        own = {mesh_of(box).materials[i] for i in np.unique([mesh_of(box).polygons[f].material_index for f in lid])}
        self.assertNotIn(bpy.data.materials["BoxPaint"], own)
        bsdf = next(node for node in next(iter(own)).node_tree.nodes if node.type == 'BSDF_PRINCIPLED')
        self.assertAlmostEqual(bsdf.inputs["Roughness"].default_value, 0.05)
        self.assertAlmostEqual(bsdf.inputs["Specular IOR Level"].default_value, 1.0)
        checkpoint.restore(good)
        box = bpy.data.objects["Box"]
        whole = defects.inject(box, "proportion_drift", strength=0.5)  # the whole object
        self.assertEqual((whole["part"], whole["faces"]), (None, len(mesh_of(box).polygons)))
        self.assertAlmostEqual(whole["params"]["scale"], 1.1)

    def test_inject_moves_a_shape_keyed_mesh(self) -> None:
        """
        A mesh with shape keys is drawn from its keys, not its vertices: each defect that moves
        vertices moves the evaluated mesh, keeps what each key adds, and leaves the other part.
        """
        box = lidded_box()
        lid = np.zeros(len(mesh_of(box).vertices), dtype=np.bool_)
        for face in parts.faces_of(box, "lid"):
            lid[list(cast(Any, mesh_of(box).polygons[int(face)].vertices))] = True
        _ = box.shape_key_add(name="Basis")
        smile = box.shape_key_add(name="Smile", from_mix=False)
        cast(bpy.types.ShapeKeyPoint, cast(object, smile.data[0])).co.z += 0.1
        smile.value = 1.0
        good = checkpoint.push("good")
        for defect in ("lumpy", "melted_edges", "proportion_drift", "inconsistent_back"):
            with self.subTest(defect=defect):
                checkpoint.restore(good)
                box = bpy.data.objects["Box"]
                before, adds = evaluated(box), key_offsets(box)
                _ = defects.inject(box, defect, part="lid", seed=1)
                after = evaluated(box)
                self.assertGreater(float(np.abs(after[lid] - before[lid]).max()), 1e-4)
                np.testing.assert_allclose(after[~lid], before[~lid], atol=1e-6)
                np.testing.assert_allclose(key_offsets(box), adds, atol=1e-6)

    def test_inconsistent_back_recolours_the_back(self) -> None:
        """The faces behind the median before flattening are recoloured, at every strength (at 2.0
        the flattened back lies on the median plane)."""
        box = lidded_box()
        mesh = mesh_of(box)
        co = np.zeros(len(mesh.vertices) * 3)
        mesh.vertices.foreach_get("co", co)
        median = float(np.median(co.reshape(-1, 3)[:, 1]))
        centres = np.zeros(len(mesh.polygons) * 3)
        mesh.polygons.foreach_get("center", centres)
        behind = np.flatnonzero(centres.reshape(-1, 3)[:, 1] > median + 1e-9)
        self.assertGreater(len(behind), 0)
        good = checkpoint.push("good")
        for strength in (1.0, 2.0):
            with self.subTest(strength=strength):
                checkpoint.restore(good)
                box = bpy.data.objects["Box"]
                found = defects.inject(box, "inconsistent_back", strength=strength)
                self.assertEqual(found["params"]["back_faces"], len(behind))
                self.assertTrue(found["params"]["materials"])
                paint = bpy.data.materials["BoxPaint"]
                turned = {f for f, face in enumerate(mesh_of(box).polygons)
                          if mesh_of(box).materials[face.material_index] is not paint}
                self.assertEqual(turned, {int(f) for f in behind})
        checkpoint.restore(good)

    def test_inject_refuses_unknown(self) -> None:
        box = lidded_box()
        before = face_state(box, np.arange(len(mesh_of(box).polygons)))
        for args, kwargs, error, word in ((("dented",), {}, ValueError, "defect"),
                                          ((3,), {}, TypeError, "defect"),
                                          (("lumpy",), {"part": "handle"}, ValueError, "part"),
                                          (("lumpy",), {"strength": 0.0}, ValueError, "strength"),
                                          (("lumpy",), {"strength": 2.5}, ValueError, "strength"),
                                          (("lumpy",), {"seed": -1}, ValueError, "seed")):
            with self.subTest(args=args, kwargs=kwargs), self.assertRaisesRegex(error, word):
                _ = defects.inject(box, *args, **kwargs)  # pyright: ignore[reportArgumentType] (wrong on purpose)
        with self.assertRaisesRegex(TypeError, "obj"):
            _ = defects.inject(bpy.data.objects.new("Empty", None), "lumpy")
        flat = bpy.data.objects.new("Flat", bpy.data.meshes.new("Flat"))
        mesh_of(flat).from_pydata([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)], [], [(0, 1, 2, 3)])
        with self.assertRaisesRegex(ValueError, "40"):
            _ = defects.inject(flat, "melted_edges")  # no edge to melt
        self.assertEqual(face_state(box, np.arange(len(mesh_of(box).polygons))), before)  # refused: unchanged

    def test_pick_threshold(self) -> None:
        good = [0.1, 0.2, 0.3, 0.25, 0.15] * 4  # 20 good assets
        bad = [0.9, 0.8, 0.35, 0.05, 0.6]
        picked = defects.pick_threshold(good, bad, worst="max")
        assert picked is not None
        self.assertEqual((picked["false_reject"], picked["catch_rate"]), (0.0, 0.8))  # 0.05 hides among the good
        self.assertGreater(picked["threshold"], 0.3)
        self.assertLess(picked["threshold"], 0.35)
        self.assertEqual((picked["n_good"], picked["n_bad"]), (20, 5))
        lower = defects.pick_threshold([-value for value in good], [-value for value in bad], worst="min")
        assert lower is not None
        self.assertEqual(lower["catch_rate"], 0.8)
        with self.assertRaisesRegex(ValueError, "worst"):
            _ = defects.pick_threshold(good, bad, worst="up")
        self.assertIsNone(defects.pick_threshold([], bad, worst="max"))

    def test_catch_rate_needs_the_good_copy_passed(self) -> None:
        """A gate that flags an asset's good copy is not credited with catching its broken copies."""
        sys.path.insert(0, str(TOOLS))
        try:
            import bench_defects  # pyright: ignore[reportMissingImports] (tools/agent, put on the path above)
        finally:
            sys.path.remove(str(TOOLS))
        records = [
            {"asset": "a", "defect": None, "G1": False},
            {"asset": "a", "defect": "lumpy", "G1": True},
            {"asset": "a", "defect": "plastic", "G1": False},
            {"asset": "b", "defect": None, "G1": True},  # the gate fails b as it is
            {"asset": "b", "defect": "lumpy", "G1": True},
            {"asset": "b", "defect": "plastic", "G1": True},
            {"asset": "c", "defect": "lumpy", "G1": None},  # not judged
        ]
        found = bench_defects._rates(records, "G1")
        self.assertEqual((found["catch_rate"], found["false_reject"], found["n_bad"], found["n_good"], found["excluded"]),
                         (0.5, 0.5, 2, 2, 2))
        self.assertEqual(found["by_defect"], {"lumpy": 1.0, "plastic": 0.0})

    def test_per_asset_worker_scores_every_copy(self) -> None:
        """A PER_ASSET worker, gone after each answer, is started again before each copy is scored."""
        sys.path.insert(0, str(TOOLS))
        try:
            import bench_defects  # pyright: ignore[reportMissingImports] (tools/agent, put on the path above)
        finally:
            sys.path.remove(str(TOOLS))
        calls: list[str] = []

        class Worker:
            """The critic client and its launcher at once: down after each answer, up after each start."""

            up: bool = True

            def health(self, *, port: int | None = None) -> dict[str, object]:
                del port
                return {"available": True, "service": "agent-critic", "mode": "PER_ASSET", "pid": 7}

            def start(self, *, port: int | None = None, mode: str | None = None) -> dict[str, object]:
                calls.append(f"start {port} {mode}")
                self.up = True
                return {"started": True, "port": port, "pid": 7}

            def score(self, images: list[dict[str, str]], models: list[str], text: str | None = None, *,
                      port: int | None = None) -> dict[str, object]:
                del images, text, port
                if not self.up:
                    return {"available": False, "reason": "nothing answers"}
                calls.append(f"score {','.join(models)}")
                self.up = False
                scored = [name for name in models if name != "taste"]
                return {"available": True, "scores": {name: {"az0el10": 0.25} for name in scored},
                        "worst": {name: "az0el10" for name in scored}, "advisory": scored,
                        "errors": {"taste": "taste is not trained"}}

        worker = Worker()
        critic, why = bench_defects.critic_client(9895, client=worker, launch=worker)
        self.assertIsNone(why)
        _ = bpy.ops.wm.read_factory_settings(use_empty=True)
        _ = bpy.ops.mesh.primitive_cube_add()
        cube = bpy.context.active_object
        assert cube is not None
        for copy in range(2):
            with self.subTest(copy=copy):
                found = bench_defects.encoder_scores(critic, [cube], None, self.folder / f"copy{copy}")
                self.assertEqual(found, {"dino": 0.25, "taste": "taste is not trained"})
        self.assertEqual(calls, ["start 9895 PER_ASSET", "score dino,taste"] * 2)

    def test_benchmark_small(self) -> None:
        sys.path.insert(0, str(TOOLS))
        try:
            import bench_defects  # pyright: ignore[reportMissingImports] (tools/agent, put on the path above)
        finally:
            sys.path.remove(str(TOOLS))
        listed = []
        for arm in (False, True):
            _ = bpy.ops.wm.read_factory_settings(use_empty=True)
            _ = figure(arm)
            blend = self.folder / f"figure{int(arm)}.blend"
            _ = bpy.ops.wm.save_as_mainfile(filepath=str(blend))
            listed.append({"blend": str(blend), "objects": ["Body", "Hair", *(["Arm"] if arm else [])], "tier": "T3",
                           "kind": "prop", "inject": {"object": "Body"}})
        assets = self.folder / "assets.json"
        _ = assets.write_text(json.dumps({"assets": listed}), encoding="utf-8")
        out = self.folder / "bench"
        report = bench_defects.run(assets, out, strengths=(1.0,), seeds=1, critic_port=bench_defects.NO_CRITIC)
        self.assertEqual((report["variants"], report["good"]), (10, 2))
        g1 = report["gates"]["G1"]
        self.assertIs(g1["ran"], True)
        self.assertEqual(g1["by_defect"]["proportion_drift"], 1.0)  # against the good asset's own silhouettes
        self.assertEqual(g1["false_reject"], 0.0)
        for name in ("G1", "G2c", "G3", "G4"):
            with self.subTest(gate=name):
                self.assertTrue({"ran", "catch_rate", "false_reject"} <= set(report["gates"][name]))
        self.assertIs(report["gates"]["G2c"]["ran"], False)  # no critic worker
        self.assertIs(report["gates"]["G3"]["ran"], False)  # packets written, no answers yet
        self.assertTrue((out / "bench_defects.json").is_file())
        self.assertTrue((out / "bench_defects.md").is_file())
        conn = agent_labels.connect()
        try:  # a benchmark's broken copies are not assets: nothing recorded
            self.assertEqual(conn.execute("SELECT count(*) FROM gate_results").fetchone()[0], 0)
        finally:
            conn.close()
        # G3 from answers: a flaw named on every broken copy, none on the good ones.
        packets = json.loads((out / "G3" / "packets.json").read_text(encoding="utf-8"))
        self.assertEqual(len(packets), 12)
        answers = {}
        for key, packet in packets.items():
            held = json.loads(Path(packet).read_text(encoding="utf-8"))
            sound = {q["id"]: next(r.passing for r in bench_defects.RUBRIC if r.id == q["id"]) for q in held["questions"]}
            flaw = [] if key.endswith("/good") else [{"part": held["parts"][0], "defect": "lumpy", "severity": 2}]
            answers[key] = {"answers": sound, "critique": flaw}
        sheet = self.folder / "G3.json"
        _ = sheet.write_text(json.dumps(answers), encoding="utf-8")
        report = bench_defects.run(assets, out, strengths=(1.0,), seeds=1, critic_port=bench_defects.NO_CRITIC,
                                   answers=sheet)
        g3 = report["gates"]["G3"]
        self.assertEqual((g3["ran"], g3["catch_rate"], g3["false_reject"]), (True, 1.0, 0.0))

    def test_concept_masks_pass(self) -> None:
        body, hair = figure(False)
        concept = gate.concept_masks([body, hair])
        self.assertEqual(set(concept), {"front", "right", "back"})
        self.assertEqual(set(concept["front"]), {"all", "hair", "body"})
        result = gate.check([body, hair], "T3", "prop", concept=concept, origin="TOP", record=False)
        self.assertTrue(result["passed"], [c for c in result["checks"] if c["passed"] is False])
        self.assertNotIn("agent_asset_id", body.keys())  # not recorded: not tagged either
        conn = agent_labels.connect()
        try:
            self.assertEqual(conn.execute("SELECT count(*) FROM gate_results").fetchone()[0], 0)
        finally:
            conn.close()

    def test_calibration_rows(self) -> None:
        conn = agent_labels.connect()
        try:
            row = agent_labels.add_calibration(conn, "G2c", "dino", 0.32, catch_rate=0.8, false_reject=0.0,
                                               n_good=20, n_bad=5)
            found = tuple(conn.execute("SELECT gate, model, threshold, catch_rate, false_reject, n_good, n_bad "
                                       "FROM calibration WHERE id = ?", (row,)).fetchone())
        finally:
            conn.close()
        self.assertEqual(found, ("G2c", "dino", 0.32, 0.8, 0.0, 20, 5))


if __name__ == "__main__":
    unittest.main()
