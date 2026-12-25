# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# (tmp, folder and old are set in setUp, as unittest does)
# pyright: reportUninitializedInstanceVariable=false

"""The refinement loop (agent.loop): checkpoint, critique, apply, judge, keep or roll back."""

import base64
import json
import os
import tempfile
import unittest
from collections.abc import Callable, Generator, Mapping
from contextlib import closing, contextmanager
from pathlib import Path
from typing import Any, cast, override
from unittest import mock

import agent_labels
import bmesh
import bpy
import numpy as np
import numpy.typing as npt
from agent import _mcp as agent_mcp
from agent import checkpoint, critique, defects, gate, loop, parts, snapshot
from agent.polish import _masks

Floats = npt.NDArray[np.float64]

#: Pairwise answers preferring the after (a is the before, b the after), and the before.
AFTER = ({"winner": "right"}, {"winner": "left"})  # AB has the after on the right, BA on the left
BEFORE = ({"winner": "left"}, {"winner": "right"})
#: Each question's answer for a sound part (a packet does not tell its critic).
PASSING = {question.id: question.passing for question in critique.RUBRIC}


def link(name: str, bm: bmesh.types.BMesh) -> bpy.types.Object:
    mesh = bpy.data.meshes.new(name)
    try:
        bm.to_mesh(mesh)
    finally:
        bm.free()
    obj = bpy.data.objects.new(name, mesh)
    scene = bpy.context.scene
    assert scene is not None
    scene.collection.objects.link(obj)
    return obj


def mesh_of(obj: bpy.types.Object) -> bpy.types.Mesh:
    mesh = obj.data
    assert isinstance(mesh, bpy.types.Mesh)
    return mesh


def co_of(obj: bpy.types.Object) -> Floats:
    mesh = mesh_of(obj)
    co = np.zeros(len(mesh.vertices) * 3)
    mesh.vertices.foreach_get("co", co)
    return co.reshape(-1, 3)


def state(name: str) -> bytes:
    """The mesh's positions and face corners, as bytes: equal only when the mesh is."""
    mesh = mesh_of(bpy.data.objects[name])
    co = np.zeros(len(mesh.vertices) * 3, dtype=np.float32)
    mesh.vertices.foreach_get("co", co)
    corners = np.zeros(len(mesh.loops), dtype=np.int32)
    mesh.loops.foreach_get("vertex_index", corners)
    return co.tobytes() + corners.tobytes()


def dome(name: str = "Ball") -> bpy.types.Object:
    """An icosphere: its upper half the part ``dome``, the rest ``base``; a T3 prop."""
    bm = bmesh.new()
    _ = bmesh.ops.create_icosphere(bm, subdivisions=4, radius=1.0)
    ball = link(name, bm)
    mesh = mesh_of(ball)
    centres = np.zeros(len(mesh.polygons) * 3)
    mesh.polygons.foreach_get("center", centres)
    _ = parts.assign(ball, ["dome" if z > 0.0 else "base" for z in centres.reshape(-1, 3)[:, 2]])
    _ = gate.tag_asset(ball, tier="T3", kind="prop")
    return ball


def box(name: str = "Box", width: float = 1.0) -> bpy.types.Object:
    """A cube cut twice along each edge, ``width`` wide in x: its top the part ``lid``, the rest ``box``."""
    bm = bmesh.new()
    _ = bmesh.ops.create_cube(bm, size=1.0)
    _ = bmesh.ops.subdivide_edges(bm, edges=bm.edges[:], cuts=2, use_grid_fill=True)
    for vert in bm.verts:
        vert.co.x *= width
    obj = link(name, bm)
    mesh = mesh_of(obj)
    centres = np.zeros(len(mesh.polygons) * 3)
    mesh.polygons.foreach_get("center", centres)
    _ = parts.assign(obj, ["lid" if z > 0.25 else "box" for z in centres.reshape(-1, 3)[:, 2]])
    _ = gate.tag_asset(obj, tier="T3", kind="prop")
    return obj


def belt(name: str = "Belt") -> bpy.types.Object:
    """An icosphere whose band about its middle (|z| < 0.3) is the part ``band``, meeting the rest
    along two loops, the rest ``rest``; a T3 prop."""
    bm = bmesh.new()
    _ = bmesh.ops.create_icosphere(bm, subdivisions=4, radius=1.0)
    obj = link(name, bm)
    mesh = mesh_of(obj)
    centres = np.zeros(len(mesh.polygons) * 3)
    mesh.polygons.foreach_get("center", centres)
    _ = parts.assign(obj, ["band" if abs(z) < 0.3 else "rest" for z in centres.reshape(-1, 3)[:, 2]])
    _ = gate.tag_asset(obj, tier="T3", kind="prop")
    return obj


def swell(name: str) -> None:
    """Stand in for a regeneration taken in: the dome's vertices above z 0.2 pushed out 10 %."""
    mesh = mesh_of(bpy.data.objects[name])
    for vertex in mesh.vertices:
        if vertex.co.z > 0.2:
            vertex.co *= 1.1
    mesh.update()


def hole(name: str) -> None:
    """Open the dome: delete its first face (the mesh no longer closed, Gate 1's manifold fails)."""
    mesh = mesh_of(bpy.data.objects[name])
    first = int(parts.faces_of(bpy.data.objects[name], "dome")[0])
    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        bm.faces.ensure_lookup_table()
        _ = bmesh.ops.delete(bm, geom=[bm.faces[first]], context='FACES_ONLY')
        bm.to_mesh(mesh)
    finally:
        bm.free()
    mesh.update()


def answer(packet: Mapping[str, Any], *flaw: tuple[str, str, int]) -> dict[str, Any]:
    """An answer to ``packet``: every question as for a sound part, and the flaw given, if any."""
    return {"answers": {q["id"]: PASSING[q["id"]] for q in packet["questions"]},
            "critique": [{"part": part, "defect": defect, "severity": severity} for part, defect, severity in flaw]}


def dome_curvature(name: str) -> float:
    """The variance of the dome's curvature away from its rim."""
    ball = bpy.data.objects[name]
    co = co_of(ball)
    faces = parts.faces_of(ball, "dome")
    mesh = mesh_of(ball)
    held = np.zeros(len(mesh.vertices), dtype=np.bool_)
    for face in faces:
        held[list(cast(Any, mesh.polygons[int(face)].vertices))] = True
    inner = np.flatnonzero(held & (co[:, 2] > 0.3))
    return float(np.var(_masks.curvature(ball)[inner]))


def nudge(obj: bpy.types.Object, op: str, part: str, **params: Any) -> dict[str, Any]:
    """A stand-in operator that always applies: it lifts the part's first face's first corner."""
    mesh = mesh_of(obj)
    face = mesh.polygons[int(parts.faces_of(obj, part)[0])]
    mesh.vertices[cast(Any, face.vertices)[0]].co.z += 0.01
    mesh.update()
    return {"op": op, "part": part, "params": params, "changed_faces": 1}


@contextmanager
def operators(run: Callable[..., dict[str, Any]]) -> Generator[None, None, None]:
    """Every polish operator the loop applies is ``run`` instead, and none compete (a stand-in is no
    repair to measure): the router's operators are applied as they come."""
    with mock.patch.object(loop, "_apply", run), mock.patch.object(loop, "_compete", return_value=[]):
        yield


class LoopTest(unittest.TestCase):
    tmp: tempfile.TemporaryDirectory[str]
    folder: Path
    old: str | None

    @override
    def setUp(self) -> None:
        _ = bpy.ops.wm.read_factory_settings(use_empty=True)
        checkpoint.clear()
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

    def rows(self, sql: str, *args: object) -> list[tuple[Any, ...]]:
        with closing(agent_labels.connect()) as conn:
            return [tuple(row) for row in conn.execute(sql, args).fetchall()]

    def begin(self, obj: bpy.types.Object | str, part: str, **kwargs: Any) -> dict[str, Any]:
        return loop.begin(obj, part, size=64, out_dir=str(self.folder / "loops"), **kwargs)

    def loop_checkpoints(self, loop_id: str) -> list[str]:
        return [name for name, _size in checkpoint.list() if name.startswith(f"loop:{loop_id}:")]

    def test_pair_does_not_tell_before_from_after(self) -> None:
        """The before and after close-up sheets carry the same title: nothing in the pair's pictures
        says which side is the after (a judge who can read it is not blind)."""
        ball = dome()
        _ = defects.inject(ball, "lumpy", part="dome", strength=1.0, seed=3)
        titles: list[object] = []
        real = snapshot.sheet  # what the loop draws its sheets with

        def drawn(panels: Any, **kwargs: Any) -> dict[str, Any]:
            titles.append(kwargs.get("title"))
            return real(panels, **kwargs)

        with mock.patch.object(loop, "draw_sheet", side_effect=drawn):
            began = self.begin(ball, "dome")
            _ = loop.step(began["loop"], answer(began["packet"], ("dome", "lumpy", 2)))
        self.assertEqual(len(titles), 2)
        self.assertEqual(titles[0], titles[1])

    def test_loop_keeps_win(self) -> None:
        """A lumpy dome, a critique naming it lumpy and a pairwise win for "after": the best of the
        operators for lumps is applied and kept, the dome's curvature varies less, and the win is an
        implicit label."""
        ball = dome()
        _ = defects.inject(ball, "lumpy", part="dome", strength=1.0, seed=3)
        lumpy = dome_curvature("Ball")
        began = self.begin(ball, "dome")
        self.assertEqual(self.loop_checkpoints(began["loop"]), [began["checkpoint"]])
        self.assertEqual(began["checkpoint"], f"loop:{began['loop']}:base")
        self.assertTrue(Path(began["closeups"]).is_file())
        self.assertEqual(self.rows("SELECT part, max_tries, tries, paid, status FROM loops WHERE loop_id=?",
                                   began["loop"]), [("dome", 4, 0, 0, "open")])
        stepped = loop.step(began["loop"], answer(began["packet"], ("dome", "lumpy", 2)))
        self.assertEqual([applied["op"] for applied in stepped["applied"]], ["refit_sides"])
        self.assertEqual(stepped["rivals"][0]["attempt"], stepped["applied"][0]["attempt"])
        self.assertIsNone(stepped["regenerate"])
        self.assertEqual(stepped["gates"]["regressed"], [])
        self.assertEqual([p["order"] for p in stepped["pair"]["packets"]], ["AB", "BA"])
        smooth = dome_curvature("Ball")
        self.assertLess(smooth, lumpy)
        decided = loop.decide(began["loop"], *AFTER)
        self.assertEqual((decided["kept"], decided["reason"], decided["tries"], decided["done"]),
                         (True, "kept", 1, False))
        self.assertTrue(Path(decided["packet"]["packet"]).is_file())
        self.assertAlmostEqual(dome_curvature("Ball"), smooth)  # kept: not rolled back
        steps = self.rows("SELECT try, ops, kept, reason, critique FROM loop_steps WHERE loop_id=?", began["loop"])
        self.assertEqual(len(steps), 1)
        self.assertEqual(steps[0][:1] + steps[0][2:4], (1, 1, "kept"))
        logged = json.loads(steps[0][1])
        self.assertEqual([op["op"] for op in logged], ["refit_sides"])
        self.assertEqual(logged[0]["measured"]["rivals"], stepped["rivals"])  # what it was picked over is on record
        self.assertGreater(logged[0]["measured"]["score"], logged[0]["measured"]["base"])
        self.assertEqual(json.loads(steps[0][4]), {"part": "dome", "defect": "lumpy", "severity": 2})
        wins = self.rows("SELECT a, b, winner, source FROM pairs")
        self.assertEqual(len(wins), 1)
        self.assertEqual(wins[0][2:], ("A", "implicit"))
        self.assertEqual(wins[0][1], gate.asset_of(bpy.data.objects["Ball"]))
        self.assertNotEqual(wins[0][0], wins[0][1])
        # The kept state is the new base: abandoning goes back to it, not to the lumpy dome.
        _ = loop.abandon(began["loop"])
        self.assertAlmostEqual(dome_curvature("Ball"), smooth)

    def test_authored_normals_are_kept(self) -> None:
        """A part whose vertices carry weight in vertex group ``face_normals`` (a hero face's
        normals, from its proxy) is never given an operator that replaces its custom normals: a
        lumpy critique mends its shape and no more, and once the rest is spent the loop says why."""
        ball = dome()
        _ = defects.inject(ball, "lumpy", part="dome", strength=1.0, seed=3)
        mesh = mesh_of(ball)
        held = sorted({v for f in parts.faces_of(ball, "dome").tolist() for v in mesh.polygons[f].vertices})
        ball.vertex_groups.new(name="face_normals").add(held, 1.0, 'REPLACE')
        began = self.begin(ball, "dome")
        packet, stepped = began["packet"], began
        for _try in range(4):
            stepped = loop.step(began["loop"], answer(packet, ("dome", "lumpy", 2)))
            if stepped["done"]:
                break
            self.assertLessEqual({applied["op"] for applied in stepped["applied"]}, {"refit_sides", "smooth_lumps"})
            packet = loop.decide(began["loop"], *BEFORE)["packet"]
        self.assertTrue(stepped["done"])
        self.assertIn("face_normals", stepped["reason"])

    def test_loop_rolls_back_failed_op(self) -> None:
        """An operator that changes the mesh and then raises leaves it byte-identical to the
        loop's checkpoint; the try is logged ``kept`` 0, and the attempt that raised is not given
        again, while the one routed after it, which never ran, is."""
        ball = dome()
        began = self.begin(ball, "dome")
        held = state("Ball")

        def broken(obj: bpy.types.Object, op: str, part: str, **_params: Any) -> dict[str, Any]:
            mesh = mesh_of(obj)
            mesh.vertices[0].co.z += 0.5
            raise RuntimeError(f"{op} on {part} broke")

        with operators(broken):
            stepped = loop.step(began["loop"], answer(began["packet"], ("dome", "lumpy", 2)))
        self.assertEqual(stepped["applied"], [])
        self.assertIsNone(stepped["pair"])
        self.assertIn("refit_sides on dome broke", stepped["reason"])
        self.assertEqual(state("Ball"), held)
        self.assertEqual(self.rows("SELECT try, kept FROM loop_steps WHERE loop_id=?", began["loop"]), [(1, 0)])
        self.assertEqual(self.rows("SELECT tries FROM loops WHERE loop_id=?", began["loop"]), [(1,)])
        # No decision waits: the next step goes on, from the operator that never ran (a sound dome has
        # nothing for the rest that compete to better).
        again = loop.step(began["loop"], answer(began["packet"], ("dome", "lumpy", 2)))
        self.assertEqual([applied["op"] for applied in again["applied"]],
                         ["recalc_weighted_normals", "transfer_normal_cage"])

    def test_failed_try_spends_only_the_raiser(self) -> None:
        """An operator that applied before the one that raised was rolled back unjudged: it is
        given again; the one that raised is not."""
        ball = dome()
        began = self.begin(ball, "dome")

        def second_breaks(obj: bpy.types.Object, op: str, part: str, **params: Any) -> dict[str, Any]:
            if op == "recalc_weighted_normals":
                raise RuntimeError(f"{op} on {part} broke")
            return nudge(obj, op, part, **params)

        with operators(second_breaks):
            stepped = loop.step(began["loop"], answer(began["packet"], ("dome", "lumpy", 2)))
            self.assertIn("recalc_weighted_normals on dome broke", stepped["reason"])
            again = loop.step(began["loop"], answer(began["packet"], ("dome", "lumpy", 2)))
        ops = [applied["op"] for applied in again["applied"]]
        self.assertEqual(ops[0], "refit_sides")
        self.assertNotIn("recalc_weighted_normals", ops)

    def test_best_rival_is_tried(self) -> None:
        """The operators for one flaw are each applied alone to the base and measured. The best goes
        to the pair; one that fails, breaks Gate 1 or measures no better is dropped and spent, with
        why; a runner-up waits for the next try. The scene is the base until one is applied."""
        ball = dome()
        _ = defects.inject(ball, "lumpy", part="dome", strength=1.0, seed=3)
        began = self.begin(ball, "dome")
        held = state("Ball")
        seen: list[bytes] = []
        real = loop._apply  # pyright: ignore[reportPrivateUsage, reportPrivateLocalImportUsage]

        def run(obj: bpy.types.Object, op: str, part: str, **params: Any) -> dict[str, Any]:
            seen.append(state("Ball"))
            if op == "smooth_lumps":
                raise RuntimeError("no lumps here")
            if params.get("crease") == 12.0:  # the variant that tears the part open
                hole("Ball")
                return {"op": op, "part": part, "params": params, "changed_faces": 1}
            return real(obj, op, part, **params)

        with mock.patch.object(loop, "_apply", run):
            stepped = loop.step(began["loop"], answer(began["packet"], ("dome", "lumpy", 2)))
        self.assertEqual(seen, [held] * 4)  # three rivals, then the best again
        self.assertEqual([each["attempt"] for each in stepped["applied"]], ["refit_sides:broad"])
        reasons = {each["attempt"]: each["reason"] for each in stepped["rivals"]}
        self.assertIsNone(reasons["refit_sides:broad"])
        self.assertIn("Gate 1 regressed", reasons["refit_sides:fine"])
        self.assertIn("no lumps here", reasons["smooth_lumps"])
        _ = loop.decide(began["loop"], *BEFORE)
        self.assertEqual(state("Ball"), held)
        spent = loop._LOOPS[began["loop"]].tried["lumpy"]  # pyright: ignore[reportPrivateUsage]
        self.assertEqual(set(spent), {"refit_sides:broad", "refit_sides:fine", "smooth_lumps"})
        _ = loop.abandon(began["loop"])

    def test_runner_up_gets_the_next_try(self) -> None:
        """When the best rival loses its pair, the runner-up is tried next, then the one after."""
        ball = dome()
        _ = defects.inject(ball, "lumpy", part="dome", strength=1.0, seed=3)
        began = self.begin(ball, "dome")
        order: list[str] = []
        tried: list[str] = []
        for _try in range(3):
            stepped = loop.step(began["loop"], answer(began["packet"], ("dome", "lumpy", 2)))
            order = order or [each["attempt"] for each in stepped["rivals"] if each["reason"] is None]
            tried += [each["attempt"] for each in stepped["applied"]]
            _ = loop.decide(began["loop"], *BEFORE)
        self.assertEqual(sorted(order), ["refit_sides:broad", "refit_sides:fine", "smooth_lumps"])
        self.assertEqual(tried, order)
        _ = loop.abandon(began["loop"])

    def test_missed_flaw_is_looked_at_again(self) -> None:
        """A critic who finds a lumpy part sound is shown it again, twice the size and close up where
        it measures worst, at no try's cost. Naming the flaw then goes on as usual; finding it sound
        again ends the loop ``inconclusive``, in triage as ``borderline``: never ``clean``."""
        ball = dome()
        _ = defects.inject(ball, "lumpy", part="dome", strength=1.0, seed=3)
        began = self.begin(ball, "dome")
        again = loop.step(began["loop"], answer(began["packet"]))
        self.assertFalse(again["done"])
        self.assertTrue(again["reason"].startswith("look again: surface:"), again["reason"])
        self.assertEqual((again["applied"], again["pair"], again["regenerate"]), (None, None, None))
        self.assertEqual(again["verdict"]["surface"]["verdict"], "inconclusive")
        closer = again["packet"]
        self.assertNotEqual(closer["packet"], began["packet"]["packet"])
        close = {label for label in closer["sheet"]["panels"] if "closer" in label}
        self.assertTrue(close)
        self.assertFalse(any("closer" in label for label in began["packet"]["sheet"]["panels"]))
        surface = next(q for q in closer["questions"] if q["defect"] == "lumpy")
        self.assertTrue(close & set(surface["panels"]))
        self.assertGreater(closer["sheet"]["width"], began["packet"]["sheet"]["width"])
        self.assertEqual(self.rows("SELECT tries, status FROM loops"), [(0, "open")])
        named = loop.step(began["loop"], answer(closer, ("dome", "lumpy", 2)))
        self.assertTrue(named["applied"])
        _ = loop.abandon(began["loop"])
        began = self.begin("Ball", "dome")
        closer = loop.step(began["loop"], answer(began["packet"]))["packet"]
        ended = loop.step(began["loop"], answer(closer))
        self.assertTrue(ended["done"])
        self.assertTrue(ended["reason"].startswith("inconclusive: surface:"), ended["reason"])
        self.assertIsNone(ended["packet"])
        self.assertEqual(self.rows("SELECT status FROM loops WHERE loop_id=?", began["loop"]), [("inconclusive",)])
        self.assertEqual(self.rows("SELECT asset_id, reason FROM queue"),
                         [(gate.asset_of(bpy.data.objects["Ball"]), "borderline")])

    def test_answers_of_a_flawed_part_are_not_clean(self) -> None:
        """An answer that describes a flaw while none is named is no clean critique either."""
        ball = dome()
        began = self.begin(ball, "dome")
        given = answer(began["packet"])
        asked = next(q for q in began["packet"]["questions"] if q["defect"] == "silhouette_drift")
        given["answers"][asked["id"]] = "no" if PASSING[asked["id"]] == "yes" else "yes"
        again = loop.step(began["loop"], given)
        self.assertTrue(again["reason"].startswith("look again: silhouette:"), again["reason"])
        ended = loop.step(began["loop"], answer(again["packet"]))
        self.assertEqual((ended["reason"], ended["done"]), ("clean", True))
        self.assertEqual({domain: each["verdict"] for domain, each in ended["verdict"].items()},
                         {"surface": "verified", "silhouette": "critic_only", "material": "unchecked"})

    def test_inconsistent_pairwise_is_no_win(self) -> None:
        """Two orders that disagree are no win: the step is rolled back."""
        ball = dome()
        _ = defects.inject(ball, "lumpy", part="dome", strength=1.0, seed=3)
        began = self.begin(ball, "dome")
        held = state("Ball")
        _ = loop.step(began["loop"], answer(began["packet"], ("dome", "lumpy", 2)))
        self.assertNotEqual(state("Ball"), held)
        decided = loop.decide(began["loop"], {"winner": "right"}, {"winner": "right"})
        self.assertFalse(decided["kept"])
        self.assertIn("inconsistent", decided["reason"])
        self.assertEqual(state("Ball"), held)
        self.assertEqual(self.rows("SELECT kept FROM loop_steps"), [(0,)])
        self.assertEqual(self.rows("SELECT COUNT(*) FROM pairs"), [(0,)])
        # The before winning, or a tie, is no win either.
        for answers, why in ((BEFORE, "before"), (({"winner": "tie"}, {"winner": "tie"}), "tie")):
            with operators(nudge):
                _ = loop.step(began["loop"], answer(began["packet"], ("dome", "melted_edges", 1)))
            decided = loop.decide(began["loop"], *answers)
            self.assertFalse(decided["kept"])
            self.assertIn(why, decided["reason"])
            self.assertEqual(state("Ball"), held)

    def test_retry_replaces_the_critique_rows(self) -> None:
        """A try after one not kept answers the same packet (the part is as it was): its critique
        replaces the earlier try's G3 rows, and each try's flaw stays in loop_steps."""
        ball = dome()
        _ = defects.inject(ball, "lumpy", part="dome", strength=1.0, seed=3)
        began = self.begin(ball, "dome")
        _ = loop.step(began["loop"], answer(began["packet"], ("dome", "lumpy", 2)))
        self.assertFalse(loop.decide(began["loop"], *BEFORE)["kept"])
        with operators(nudge):
            _ = loop.step(began["loop"], answer(began["packet"], ("dome", "melted_edges", 1)))
        flaws = self.rows("""SELECT "check", value FROM gate_results WHERE gate='G3' AND "check" LIKE 'critique.%'""")
        self.assertEqual(flaws, [("critique.melted_edges", 1.0)])
        logged = [json.loads(row[0])["defect"] for row in self.rows("SELECT critique FROM loop_steps ORDER BY try")]
        self.assertEqual(logged, ["lumpy"])  # the second try waits for decide, logged then
        _ = loop.decide(began["loop"], *BEFORE)
        logged = [json.loads(row[0])["defect"] for row in self.rows("SELECT critique FROM loop_steps ORDER BY try")]
        self.assertEqual(logged, ["lumpy", "melted_edges"])

    def test_gate_regression_rolls_back(self) -> None:
        """An operator that opens a hole fails Gate 1's manifold check: rolled back, even when
        the pairwise judgement prefers it."""
        lidded = box()
        began = self.begin(lidded, "lid")
        held = state("Box")

        def punch(obj: bpy.types.Object, op: str, part: str, **params: Any) -> dict[str, Any]:
            mesh = mesh_of(obj)
            bm = bmesh.new()
            try:
                bm.from_mesh(mesh)
                bm.faces.ensure_lookup_table()
                _ = bmesh.ops.delete(bm, geom=[bm.faces[int(parts.faces_of(obj, part)[0])]], context='FACES_ONLY')
                bm.to_mesh(mesh)
            finally:
                bm.free()
            return {"op": op, "part": part, "params": params, "changed_faces": 1}

        with operators(punch):
            stepped = loop.step(began["loop"], answer(began["packet"], ("lid", "bad_topology", 1)))
        self.assertIn("manifold", stepped["gates"]["regressed"])
        self.assertTrue(stepped["gates"]["before"])
        self.assertFalse(stepped["gates"]["after"])
        decided = loop.decide(began["loop"], *AFTER)
        self.assertFalse(decided["kept"])
        self.assertIn("manifold", decided["reason"])
        self.assertEqual(state("Box"), held)

    def test_bad_critique_names_field(self) -> None:
        """A critique that is wrong is refused, naming the field at fault, and changes nothing:
        no try, no row, the mesh as it was. So are an unknown loop and a flaw on another part."""
        ball = dome()
        began = self.begin(ball, "dome")
        held = state("Ball")
        good = answer(began["packet"], ("dome", "lumpy", 2))
        cases: list[tuple[object, type[Exception], str]] = [
            ({**good, "critique": [{"part": "dome", "defect": "lumpy", "severity": 7}]}, ValueError, "severity"),
            ({**good, "critique": [{"part": "dome", "defect": "lumpi", "severity": 2}]}, ValueError, "lumpy"),
            ({"critique": good["critique"]}, ValueError, "answers"),
            ({**good, "critique": [{"part": "base", "defect": "lumpy", "severity": 2}]}, ValueError, "part"),
            (["lumpy"], TypeError, "answer"),
        ]
        for bad, kind, name in cases:
            with self.subTest(name=name), self.assertRaisesRegex(kind, name):
                _ = loop.step(began["loop"], bad)  # pyright: ignore[reportArgumentType]  (an MCP caller's wrong type)
        with self.assertRaisesRegex(ValueError, "loop"):
            _ = loop.step("nope", good)
        with self.assertRaisesRegex(ValueError, "decide|step"):
            _ = loop.decide(began["loop"], *AFTER)  # no step waits
        self.assertEqual(state("Ball"), held)
        self.assertEqual(self.rows("SELECT COUNT(*) FROM loop_steps"), [(0,)])
        self.assertEqual(self.rows("SELECT tries FROM loops"), [(0,)])
        # A step waiting for its decision takes no other step; a bad answer to the pair changes nothing.
        _ = loop.step(began["loop"], good)
        with self.assertRaisesRegex(ValueError, "decide"):
            _ = loop.step(began["loop"], good)
        with self.assertRaisesRegex(ValueError, "winner"):
            _ = loop.decide(began["loop"], {"winner": "after"}, AFTER[1])
        self.assertTrue(loop.decide(began["loop"], *AFTER)["kept"] in (True, False))
        for bad_tries in (2, 6, 4.5):
            with self.subTest(max_tries=bad_tries), self.assertRaisesRegex((ValueError, TypeError), "max_tries"):
                _ = self.begin("Ball", "dome", max_tries=bad_tries)
        with self.assertRaisesRegex(ValueError, "part"):
            _ = self.begin("Ball", "lid")
        self.assertEqual(len(self.rows("SELECT * FROM loops")), 1)

    def test_max_tries_enqueues_cap_hit(self) -> None:
        """A loop whose tries all fail is done at ``max_tries``, and its asset waits in triage as
        ``cap_hit``; a done loop takes no more steps."""
        lidded = box()
        began = self.begin(lidded, "lid", max_tries=3)
        flaw = ("lid", "proportion_drift", 1)
        for tries in (1, 2, 3):
            with operators(nudge):
                _ = loop.step(began["loop"], answer(began["packet"], flaw))
            decided = loop.decide(began["loop"], *BEFORE)
            self.assertEqual((decided["kept"], decided["tries"], decided["done"]), (False, tries, tries == 3))
        self.assertIsNone(decided["packet"])
        self.assertEqual(self.rows("SELECT asset_id, reason FROM queue"),
                         [(gate.asset_of(bpy.data.objects["Box"]), "cap_hit")])
        self.assertEqual(self.rows("SELECT tries, status FROM loops"), [(3, "done")])
        with self.assertRaisesRegex(ValueError, "done"):
            _ = loop.step(began["loop"], answer(began["packet"], flaw))
        # Every attempt of a defect tried: the loop ends there, in triage too.
        other = self.begin(box("Other"), "lid", max_tries=5)
        with operators(nudge):
            stepped = loop.step(other["loop"], answer(other["packet"], ("lid", "bad_topology", 1)))
        self.assertEqual([applied["op"] for applied in stepped["applied"]], ["relax_topology", "clean_part_topology"])
        _ = loop.decide(other["loop"], *BEFORE)
        ended = loop.step(other["loop"], answer(other["packet"], ("lid", "bad_topology", 1)))
        self.assertTrue(ended["done"])
        self.assertIn("tried", ended["reason"])
        self.assertEqual(self.rows("SELECT status FROM loops WHERE loop_id=?", other["loop"]), [("exhausted",)])
        self.assertEqual(len(self.rows("SELECT * FROM queue WHERE reason='cap_hit'")), 2)

    def test_one_asset_id_for_the_whole_loop(self) -> None:
        """Every packet, critique, win and cap_hit of a loop is under the loop's asset id: the one
        given to begin, else the one found once, even for an untagged asset in an unsaved file
        (asked for again, its id would be new)."""
        for name, given in (("Box", "hero-1"), ("Other", None)):
            lidded = box(name)
            del lidded["agent_asset_id"]
            began = self.begin(lidded, "lid", max_tries=3, asset_id=given)
            asset = self.rows("SELECT asset_id FROM loops WHERE loop_id=?", began["loop"])[0][0]
            self.assertEqual(asset, given or asset)
            packets = [began["packet"]]
            for judged in (AFTER, BEFORE, BEFORE):  # a win, then two losses: done at max_tries
                with operators(nudge):
                    _ = loop.step(began["loop"], answer(packets[-1], ("lid", "proportion_drift", 1)))
                decided = loop.decide(began["loop"], *judged)
                if decided["packet"] is not None:
                    packets.append(decided["packet"])
            self.assertTrue(decided["done"])
            self.assertEqual({packet["asset_id"] for packet in packets}, {asset})
            self.assertIn((asset,), self.rows("SELECT DISTINCT asset_id FROM gate_results WHERE gate='G3'"))
            self.assertEqual(self.rows("SELECT b FROM pairs WHERE a LIKE ?", f"{asset}@%"), [(asset,)])
            self.assertIn((asset, "cap_hit"), self.rows("SELECT asset_id, reason FROM queue"))
        # Nothing of either loop went under an id of its own.
        self.assertEqual(len(self.rows("SELECT DISTINCT asset_id FROM gate_results WHERE gate='G3'")), 2)

    def test_no_checkpoint_leak(self) -> None:
        """After a loop is done, abandoned or found clean, none of its checkpoints is left, and
        abandoning restores its base (a waiting step's change undone)."""
        before = checkpoint.list()
        ball = dome()
        done = self.begin(ball, "dome", max_tries=3)
        for defect in ("lumpy", "melted_edges", "face_artifact"):
            with operators(nudge):
                _ = loop.step(done["loop"], answer(done["packet"], ("dome", defect, 1)))
            _ = loop.decide(done["loop"], *BEFORE)
        self.assertEqual(self.loop_checkpoints(done["loop"]), [])
        held = state("Ball")
        left = self.begin("Ball", "dome")
        with operators(nudge):
            _ = loop.step(left["loop"], answer(left["packet"], ("dome", "lumpy", 3)))
        self.assertNotEqual(state("Ball"), held)
        abandoned = loop.abandon(left["loop"])
        self.assertEqual(abandoned["status"], "abandoned")
        self.assertEqual(state("Ball"), held)
        self.assertEqual(self.loop_checkpoints(left["loop"]), [])
        clean = self.begin("Ball", "dome")
        ended = loop.step(clean["loop"], answer(clean["packet"]))
        self.assertEqual((ended["done"], ended["reason"], ended["applied"]), (True, "clean", None))
        self.assertEqual(self.loop_checkpoints(clean["loop"]), [])
        self.assertEqual(checkpoint.list(), before)
        self.assertEqual(self.rows("SELECT status FROM loops ORDER BY created_at, rowid"),
                         [("done",), ("abandoned",), ("clean",)])
        with self.assertRaisesRegex(ValueError, "abandoned"):
            _ = loop.abandon(left["loop"])

    def test_one_paid_per_loop(self) -> None:
        """A defect no operator fixes asks for one paid regeneration; a second in the same loop is
        skipped and logged ``paid_cap``. Until the first is taken in (``take_regeneration``), no
        step runs; without one taken in, its pair shows the part twice and a tie rolls back."""
        ball = dome()
        began = self.begin(ball, "dome")
        held = state("Ball")
        first = loop.step(began["loop"], answer(began["packet"], ("dome", "inconsistent_back", 3)))
        self.assertEqual(first["regenerate"], {"part": "dome", "defect": "inconsistent_back"})
        self.assertEqual((first["applied"], first["pair"], first["gates"]), (None, None, None))
        self.assertEqual(self.rows("SELECT paid, tries FROM loops"), [(1, 1)])
        with self.assertRaisesRegex(ValueError, "take_regeneration"):
            _ = loop.step(began["loop"], answer(began["packet"], ("dome", "lumpy", 1)))
        _ = loop.take_regeneration(began["loop"])
        tie = {"winner": "tie"}
        skipped = loop.decide(began["loop"], tie, tie)
        self.assertEqual((skipped["kept"], skipped["tries"]), (False, 1))
        second = loop.step(began["loop"], answer(skipped["packet"], ("dome", "melted_subpart", 3)))
        self.assertIsNone(second["regenerate"])
        self.assertEqual(second["reason"], "paid_cap")
        self.assertEqual(self.rows("SELECT reason, kept FROM loop_steps ORDER BY id"),
                         [("regenerate", 0), ("rolled back: a tie is no win", 0), ("paid_cap", 0)])
        self.assertEqual(self.rows("SELECT paid, tries FROM loops"), [(1, 2)])
        self.assertEqual(state("Ball"), held)

    def test_regeneration_is_judged_against_the_part_it_replaced(self) -> None:
        """A regeneration taken in is judged as a step is (G57; Phase C review): Gate 1 runs and
        the part as it was and as regenerated are a pair. When the before wins, the part as it was
        before the regeneration comes back, and the try is not counted twice. rebase refuses it."""
        _ = dome()
        began = self.begin("Ball", "dome")
        held = state("Ball")
        _ = loop.step(began["loop"], answer(began["packet"], ("dome", "inconsistent_back", 3)))
        swell("Ball")
        with self.assertRaisesRegex(ValueError, "take_regeneration"):
            _ = loop.rebase(began["loop"])
        taken = loop.take_regeneration(began["loop"])
        self.assertIsNotNone(taken["pair"])
        self.assertEqual((taken["applied"], taken["regenerate"], taken["done"], taken["reason"]),
                         (None, None, False, None))
        self.assertEqual(taken["gates"]["regressed"], [])
        with self.assertRaisesRegex(ValueError, "decide"):
            _ = loop.step(began["loop"], answer(began["packet"], ("dome", "lumpy", 1)))
        decided = loop.decide(began["loop"], *BEFORE)
        self.assertEqual((decided["kept"], decided["reason"], decided["tries"]),
                         (False, "rolled back: the before won", 1))
        self.assertEqual(state("Ball"), held)
        self.assertEqual(self.rows("SELECT reason, kept FROM loop_steps ORDER BY id"),
                         [("regenerate", 0), ("rolled back: the before won", 0)])
        self.assertEqual(self.rows("SELECT paid, tries FROM loops"), [(1, 1)])
        self.assertEqual(self.rows("SELECT COUNT(*) FROM labels"), [(0,)])
        with self.assertRaisesRegex(ValueError, "regeneration"):
            _ = loop.take_regeneration(began["loop"])
        _ = loop.abandon(began["loop"])

    def test_kept_regeneration_is_the_new_base(self) -> None:
        """A regeneration that passes Gate 1 and wins both orders is the new base: the version it
        replaced gets an implicit REJECT (``regenerated``), the new one a win over it."""
        _ = dome()
        began = self.begin("Ball", "dome")
        _ = loop.step(began["loop"], answer(began["packet"], ("dome", "inconsistent_back", 3)))
        swell("Ball")
        regenerated = state("Ball")
        _ = loop.take_regeneration(began["loop"])
        decided = loop.decide(began["loop"], *AFTER)
        self.assertEqual((decided["kept"], decided["tries"], decided["done"]), (True, 1, False))
        self.assertEqual(self.rows("SELECT verdict, source FROM labels"), [("REJECT", "implicit")])
        self.assertEqual(self.rows("SELECT COUNT(*) FROM pairs"), [(1,)])
        _ = loop.abandon(began["loop"])
        self.assertEqual(state("Ball"), regenerated)

    def test_regeneration_breaking_a_hard_gate_is_rolled_back(self) -> None:
        """A regeneration that fails a Gate 1 check the part passed is rolled back whatever the
        pair says: it never becomes the base unjudged (Phase C review)."""
        _ = dome()
        began = self.begin("Ball", "dome")
        held = state("Ball")
        _ = loop.step(began["loop"], answer(began["packet"], ("dome", "inconsistent_back", 3)))
        hole("Ball")
        taken = loop.take_regeneration(began["loop"])
        self.assertTrue(any(name.startswith("manifold") for name in taken["gates"]["regressed"]), taken["gates"])
        decided = loop.decide(began["loop"], *AFTER)
        self.assertFalse(decided["kept"])
        self.assertIn("Gate 1 regressed", decided["reason"])
        self.assertEqual(state("Ball"), held)
        _ = loop.abandon(began["loop"])

    def test_rebase_refuses_a_hard_gate_regression(self) -> None:
        """rebase takes a person's own edit as the base, unjudged, but not one that fails a Gate 1
        check the base passed: it raises naming the check, and the scene stays as edited."""
        _ = dome()
        began = self.begin("Ball", "dome")
        hole("Ball")
        edited = state("Ball")
        with self.assertRaisesRegex(ValueError, "manifold"):
            _ = loop.rebase(began["loop"])
        self.assertEqual(state("Ball"), edited)
        _ = loop.abandon(began["loop"])

    def test_no_regeneration_for_a_part_integrate_refuses(self) -> None:
        """A part regen.integrate cannot take (one meeting the rest along two loops; any part of a
        hero's own mesh) is offered no paid regeneration: the try is spent and logged
        ``not_regenerable``, and the loop's paid cap is left (Phase C review)."""
        _ = belt()
        hero = dome("Hero")
        hero["agent_hero"] = {"topology": "stand-in"}
        for name, part, why in (("Belt", "band", "2 loops"), ("Hero", "dome", "agent_hero")):
            with self.subTest(part=part):
                began = self.begin(name, part)
                stepped = loop.step(began["loop"], answer(began["packet"], (part, "inconsistent_back", 3)))
                self.assertIsNone(stepped["regenerate"])
                reason = str(stepped["reason"])
                self.assertTrue(reason.startswith("not_regenerable"), reason)
                self.assertIn(why, reason)
                _ = loop.abandon(began["loop"])
        self.assertEqual(self.rows("SELECT paid, tries FROM loops ORDER BY created_at, rowid"), [(0, 1), (0, 1)])

    def test_one_open_loop_at_a_time(self) -> None:
        """A loop's rollback restores the whole file, so a second open loop, on another part or
        another asset, is refused until the first ends (G57 review)."""
        _ = dome()
        _ = box()
        first = self.begin("Ball", "dome")
        for obj, part in (("Ball", "base"), ("Box", "lid")):
            with self.subTest(part=part), self.assertRaisesRegex(ValueError, first["loop"]):
                _ = self.begin(obj, part)
        _ = loop.abandon(first["loop"])
        _ = loop.abandon(self.begin("Box", "lid")["loop"])

    def test_rebase_failure_keeps_old_base(self) -> None:
        """A take_regeneration that fails changes nothing: the regenerated scene stays, the loop
        still waits for it, and its base is the one it had: the regeneration rolled back goes
        back to it (G57 review; abandon would keep the paid regeneration, D45)."""
        _ = dome()
        began = self.begin("Ball", "dome")
        held = state("Ball")
        _ = loop.step(began["loop"], answer(began["packet"], ("dome", "inconsistent_back", 3)))
        mesh_of(bpy.data.objects["Ball"]).vertices[0].co.z += 0.1  # the regenerated part
        regenerated = state("Ball")
        with mock.patch.object(loop, "_pair", mock.Mock(side_effect=RuntimeError("no pair"))), \
                self.assertRaisesRegex(RuntimeError, "no pair"):
            _ = loop.take_regeneration(began["loop"])
        self.assertEqual(state("Ball"), regenerated)
        with self.assertRaisesRegex(ValueError, "take_regeneration"):
            _ = loop.step(began["loop"], answer(began["packet"], ("dome", "lumpy", 1)))
        _ = loop.take_regeneration(began["loop"])
        _ = loop.decide(began["loop"], {"winner": "tie"}, {"winner": "tie"})  # rolled back to the base
        self.assertEqual(state("Ball"), held)
        _ = loop.abandon(began["loop"])

    def test_decide_failure_changes_nothing(self) -> None:
        """A decision that fails part way changes nothing: the step still waits, no row or label
        is written, and the same decision then goes through (G57 review)."""
        ball = dome()
        _ = defects.inject(ball, "lumpy", part="dome", strength=1.0, seed=3)
        began = self.begin("Ball", "dome")
        _ = loop.step(began["loop"], answer(began["packet"], ("dome", "lumpy", 2)))
        after = state("Ball")
        with mock.patch.object(loop, "_packet_of", mock.Mock(side_effect=RuntimeError("no packet"))), \
                self.assertRaisesRegex(RuntimeError, "no packet"):
            _ = loop.decide(began["loop"], *AFTER)
        self.assertEqual(state("Ball"), after)
        self.assertEqual(self.rows("SELECT COUNT(*) FROM loop_steps"), [(0,)])
        self.assertEqual(self.rows("SELECT COUNT(*) FROM pairs"), [(0,)])
        self.assertEqual(self.rows("SELECT tries FROM loops"), [(0,)])
        decided = loop.decide(began["loop"], *AFTER)
        self.assertEqual((decided["kept"], decided["tries"]), (True, 1))
        self.assertEqual(self.rows("SELECT COUNT(*) FROM pairs"), [(1,)])

    def test_no_regenerate_on_last_try(self) -> None:
        """A regeneration asked for on the loop's last try is not offered: nothing would be left
        to take it in and judge it (G57 review)."""
        _ = dome()
        began = self.begin("Ball", "dome", max_tries=3)
        for defect in ("lumpy", "melted_edges"):
            with operators(nudge):
                _ = loop.step(began["loop"], answer(began["packet"], ("dome", defect, 1)))
            _ = loop.decide(began["loop"], *BEFORE)
        last = loop.step(began["loop"], answer(began["packet"], ("dome", "inconsistent_back", 3)))
        self.assertEqual((last["regenerate"], last["reason"], last["done"]), (None, "no_tries_left", True))
        self.assertEqual(self.rows("SELECT paid, tries, status FROM loops"), [(0, 3, "done")])

    def test_door_openings_keyed_apart(self) -> None:
        """Gate 1 checks each door opening apart: one that failed before and after is no
        regression of another that passed (G57 review)."""
        def door(opening: int, passed: bool) -> dict[str, Any]:
            return {"name": "size", "view": None, "region": "door", "passed": passed, "detail": {"opening": opening}}

        regressed = loop._regressed  # pyright: ignore[reportPrivateUsage]  (the regression key, tested alone)
        before = {"checks": [door(0, True), door(1, False)]}
        self.assertEqual(regressed(before, before), [])
        self.assertEqual(regressed(before, {"checks": [door(0, False), door(1, False)]}), ["size door opening 0"])

    def test_mcp_loop_round_trip(self) -> None:
        """The MCP layer's loop: begin gives the close-ups and the packet's sheet as PNG, a step
        its pair's two images, a kept decision the next sheet; a concept path that is not
        absolute is refused by name."""
        _ = dome()
        began = agent_mcp.loop_begin(["Ball"], "dome", size=64)
        for key in ("closeups_png_base64", "png_base64"):
            self.assertTrue(base64.b64decode(began[key]).startswith(b"\x89PNG"), key)
        stepped = agent_mcp.loop_step(began["loop"], answer(began["packet"], ("dome", "lumpy", 1)))
        self.assertEqual([p["order"] for p in stepped["pair"]["packets"]], ["AB", "BA"])
        for packet in stepped["pair"]["packets"]:
            self.assertTrue(base64.b64decode(packet["png_base64"]).startswith(b"\x89PNG"))
        decided = agent_mcp.loop_decide(began["loop"], *AFTER)
        self.assertTrue(decided["kept"])
        self.assertTrue(base64.b64decode(decided["png_base64"]).startswith(b"\x89PNG"))
        self.assertEqual(agent_mcp.loop_abandon(began["loop"])["status"], "abandoned")
        with self.assertRaisesRegex(ValueError, r"concept\['front'\]\['all'\] must be an absolute path"):
            _ = agent_mcp.loop_begin(["Ball"], "dome", concept={"front": "concept.png"})
        with self.assertRaisesRegex(ValueError, "size"):
            _ = agent_mcp.loop_begin(["Ball"], "dome", size=512)
        with self.assertRaisesRegex(ValueError, r"lookdev\[0\]\.path must be an absolute path"):
            _ = agent_mcp.loop_begin(["Ball"], "dome", lookdev=[{"path": "front.png", "view": "front"}])

    def test_mcp_look_again(self) -> None:
        """The MCP layer gives a second look's sheet as PNG, as begin does its packet's."""
        _ = defects.inject(dome(), "lumpy", part="dome", strength=1.0, seed=3)
        began = agent_mcp.loop_begin(["Ball"], "dome", size=64)
        again = agent_mcp.loop_step(began["loop"], answer(began["packet"]))
        self.assertTrue(again["reason"].startswith("look again"), again["reason"])
        self.assertTrue(base64.b64decode(again["png_base64"]).startswith(b"\x89PNG"))
        self.assertNotEqual(again["png_base64"], began["png_base64"])
        _ = agent_mcp.loop_abandon(began["loop"])

    def test_mcp_take_regeneration(self) -> None:
        """The MCP wrapper of take_regeneration gives its pair's two images, as loop_step does."""
        _ = dome()
        began = agent_mcp.loop_begin(["Ball"], "dome", size=64)
        stepped = agent_mcp.loop_step(began["loop"], answer(began["packet"], ("dome", "inconsistent_back", 3)))
        self.assertEqual(stepped["reason"], "regenerate")
        taken = agent_mcp.loop_take_regeneration(began["loop"])
        self.assertEqual([p["order"] for p in taken["pair"]["packets"]], ["AB", "BA"])
        for packet in taken["pair"]["packets"]:
            self.assertTrue(base64.b64decode(packet["png_base64"]).startswith(b"\x89PNG"))
        self.assertEqual(agent_mcp.loop_abandon(began["loop"])["status"], "abandoned")

    def test_concept_gives_direction(self) -> None:
        """With a concept, proportion drift is fixed one way only: a part narrower than the
        concept's is made larger, a wider one smaller. When all that do so measure worse, nothing is
        applied, and the loop says what was dropped."""
        for width, way in ((1.6, "+"), (0.6, "-")):
            with self.subTest(width=width):
                _ = bpy.ops.wm.read_factory_settings(use_empty=True)
                shape = box("Concept", width=width)
                concept = gate.concept_masks(shape)
                bpy.data.objects.remove(shape)
                lidded = box()
                began = self.begin(lidded, "lid", concept=concept, origin="TOP")
                with mock.patch.object(loop, "_compete", return_value=[]):  # none measured: the direction alone
                    stepped = loop.step(began["loop"], answer(began["packet"], ("lid", "proportion_drift", 1)))
                attempts = [applied["attempt"] for applied in stepped["applied"]]
                self.assertTrue(attempts and all(a.endswith(f":{way}") for a in attempts), attempts)
                _ = loop.abandon(began["loop"])
        began = self.begin("Box", "lid", concept=concept, origin="TOP")  # the whole box is too wide, not its lid
        stepped = loop.step(began["loop"], answer(began["packet"], ("lid", "proportion_drift", 1)))
        self.assertEqual((stepped["done"], stepped["applied"]), (True, None))
        self.assertIn("part_scale:- measures no better", stepped["reason"])

    def test_other_way_when_the_concept_misleads(self) -> None:
        """The direction the concept gives is a guess from areas: when no operator that way measures
        better, those that resize the part the other way compete too, and one of them can win."""
        shape = box("Concept")
        concept = gate.concept_masks(shape)
        bpy.data.objects.remove(shape)
        grown = box()
        _ = defects.inject(grown, "proportion_drift", part="lid", strength=1.0, seed=0)
        for said in ("smaller", "larger"):  # right, then wrong: the lid has grown
            with self.subTest(said=said), mock.patch.object(loop, "_direction", return_value=said):
                began = self.begin("Box", "lid", concept=concept, origin="TOP")
                stepped = loop.step(began["loop"], answer(began["packet"], ("lid", "proportion_drift", 2)))
                self.assertIn(stepped["applied"][0]["attempt"], ("adjust_proportion_lattice:-", "part_scale:-"))
                ways = {each["attempt"][-1] for each in stepped["rivals"]}
                self.assertEqual(ways, {"-"} if said == "smaller" else {"-", "+"})
                _ = loop.abandon(began["loop"])

    def test_judging_failure_is_a_try(self) -> None:
        """A try whose after cannot be judged (Gate 1, the close-ups or the pair raising) is rolled
        back and counted, spending the attempts that ran: a failure that recurs no longer stops
        the loop where it is (D43)."""
        ball = dome()
        began = self.begin(ball, "dome")
        held = state("Ball")
        real = loop._close_ups  # pyright: ignore[reportPrivateUsage]  (made to fail for the after alone)

        def failing(at: Any, name: str) -> str:
            if name.endswith("_after"):
                raise RuntimeError("no close-ups")
            return real(at, name)

        with operators(nudge), mock.patch.object(loop, "_close_ups", failing):
            stepped = loop.step(began["loop"], answer(began["packet"], ("dome", "lumpy", 2)))
            self.assertEqual((stepped["applied"], stepped["pair"], stepped["done"]), ([], None, False))
            self.assertIn("no close-ups", stepped["reason"])
            self.assertEqual(state("Ball"), held)
            self.assertEqual(self.rows("SELECT tries FROM loops"), [(1,)])
            again = loop.step(began["loop"], answer(began["packet"], ("dome", "lumpy", 2)))
            self.assertIn("no close-ups", again["reason"])
        ops = [[each["op"] for each in json.loads(row[0])] for row in self.rows("SELECT ops FROM loop_steps ORDER BY id")]
        self.assertEqual(ops, [["refit_sides", "recalc_weighted_normals"], ["refit_sides", "transfer_normal_cage"]])
        self.assertEqual(self.rows("SELECT tries FROM loops"), [(2,)])
        _ = loop.abandon(began["loop"])

    def test_store_failure_changes_no_state(self) -> None:
        """A step whose store write fails leaves the loop as it was: still open, its checkpoint
        kept, no try or paid regeneration counted; the same step then goes through (D44)."""
        _ = dome()
        began = self.begin("Ball", "dome")
        failing = mock.patch.object(agent_labels, "update_loop", mock.Mock(side_effect=RuntimeError("disk full")))
        with failing, self.assertRaisesRegex(RuntimeError, "disk full"):
            _ = loop.step(began["loop"], answer(began["packet"]))
        self.assertIn(f"loop:{began['loop']}:base", self.loop_checkpoints(began["loop"]))
        with failing, self.assertRaisesRegex(RuntimeError, "disk full"):
            _ = loop.step(began["loop"], answer(began["packet"], ("dome", "inconsistent_back", 3)))
        asked = loop.step(began["loop"], answer(began["packet"], ("dome", "inconsistent_back", 3)))
        self.assertEqual(asked["reason"], "regenerate")
        self.assertEqual(self.rows("SELECT paid, tries, status FROM loops"), [(1, 1, "open")])
        _ = loop.abandon(began["loop"])
        began = self.begin("Ball", "dome")
        with failing, self.assertRaisesRegex(RuntimeError, "disk full"):
            _ = loop.step(began["loop"], answer(began["packet"]))
        clean = loop.step(began["loop"], answer(began["packet"]))
        self.assertEqual((clean["reason"], clean["done"]), ("clean", True))

    def test_abandon_keeps_a_paid_regeneration(self) -> None:
        """Abandoning a loop whose paid regeneration waits (asked for, or taken in and waiting for
        decide) leaves the scene as it is, the regeneration in it, and says so (D45); otherwise the
        base comes back."""
        _ = dome()
        began = self.begin("Ball", "dome")
        _ = loop.step(began["loop"], answer(began["packet"], ("dome", "inconsistent_back", 3)))
        swell("Ball")
        swollen = state("Ball")
        ended = loop.abandon(began["loop"])
        self.assertEqual((ended["status"], ended["restored"]), ("abandoned", False))
        self.assertEqual(state("Ball"), swollen)
        self.assertEqual(self.loop_checkpoints(began["loop"]), [])
        began = self.begin("Ball", "dome")
        _ = loop.step(began["loop"], answer(began["packet"], ("dome", "inconsistent_back", 3)))
        swell("Ball")
        twice = state("Ball")
        _ = loop.take_regeneration(began["loop"])
        self.assertFalse(loop.abandon(began["loop"])["restored"])
        self.assertEqual(state("Ball"), twice)
        began = self.begin("Ball", "dome")
        with operators(nudge):
            _ = loop.step(began["loop"], answer(began["packet"], ("dome", "lumpy", 1)))
        self.assertTrue(loop.abandon(began["loop"])["restored"])
        self.assertEqual(state("Ball"), twice)

    def test_direction_at_gate_alignment(self) -> None:
        """The router's direction compares the asset drawn at Gate 1's aligned turn, not at yaw 0:
        an asset turned 10 degrees from its own concept is its concept's size, so no direction
        (drawn at yaw 0 its turned box looks wider: 'smaller') (D46). concept_masks takes the turn."""
        shape = box("Concept", width=1.6)
        concept = gate.concept_masks(shape)
        bpy.data.objects.remove(shape)
        turned = box(width=1.6)
        turned.rotation_euler.z = np.radians(10.0)
        view_layer = bpy.context.view_layer
        assert view_layer is not None
        view_layer.update()
        extent = loop._extent  # pyright: ignore[reportPrivateUsage]  (the measure the direction compares)
        straight = gate.concept_masks(turned, yaws={"front": -10.0, "right": -10.0, "back": -10.0})
        skewed = gate.concept_masks(turned)
        for view in ("front", "right", "back"):
            theirs = extent(concept[view]["all"], concept[view]["all"])
            self.assertAlmostEqual(extent(straight[view]["all"], straight[view]["all"]) / theirs, 1.0, delta=0.02,
                                   msg=view)
            self.assertGreater(extent(skewed[view]["all"], skewed[view]["all"]) / theirs, 1.05, view)
        began = self.begin(turned, "lid", concept=concept, origin="TOP")
        held = loop._LOOPS[began["loop"]]  # pyright: ignore[reportPrivateUsage]  (the loop's own state, to ask its direction)
        self.assertIsNone(loop._direction(held, "proportion_drift"))  # pyright: ignore[reportPrivateUsage]
        _ = loop.abandon(began["loop"])
        with self.assertRaisesRegex(ValueError, "yaws"):
            _ = gate.concept_masks(bpy.data.objects["Box"], yaws={"front": float("nan")})

    def test_mcp_missing_picture_after_the_step(self) -> None:
        """A picture the MCP layer cannot send once the loop has moved on is reported in place of
        its base64 (``png_error``), not raised: the step was taken, and the result names its
        files (D47)."""
        _ = dome()

        def gone(path: object, what: str) -> str:
            raise FileNotFoundError(f"{what}: {path} is gone")

        with mock.patch.object(agent_mcp, "_png", gone):
            began = agent_mcp.loop_begin(["Ball"], "dome", size=64)
        self.assertNotIn("png_base64", began)
        self.assertIn("is gone", began["png_error"])
        self.assertIn("is gone", began["closeups_png_error"])
        with mock.patch.object(agent_mcp, "_png", gone):
            stepped = agent_mcp.loop_step(began["loop"], answer(began["packet"], ("dome", "lumpy", 1)))
        for packet in stepped["pair"]["packets"]:
            self.assertNotIn("png_base64", packet)
            self.assertIn("is gone", packet["png_error"])
        with mock.patch.object(agent_mcp, "_png", gone):
            decided = agent_mcp.loop_decide(began["loop"], *AFTER)  # the step waited: it had been taken
        self.assertTrue(decided["kept"])
        self.assertIn("is gone", decided["png_error"])
        _ = agent_mcp.loop_abandon(began["loop"])

    def test_edit_mode_refused_before_a_try(self) -> None:
        """A step while one of the loop's meshes is in Edit mode is refused by name before the
        critique is recorded: no try or attempt is spent (D48)."""
        ball = dome()
        began = self.begin(ball, "dome")
        view_layer = bpy.context.view_layer
        assert view_layer is not None
        view_layer.objects.active = ball
        _ = bpy.ops.object.mode_set(mode='EDIT')
        with self.assertRaisesRegex(ValueError, "'Ball'.*Edit mode"):
            _ = loop.step(began["loop"], answer(began["packet"], ("dome", "lumpy", 2)))
        _ = bpy.ops.object.mode_set(mode='OBJECT')
        self.assertEqual(self.rows("SELECT COUNT(*) FROM loop_steps"), [(0,)])
        self.assertEqual(self.rows("SELECT tries FROM loops"), [(0,)])
        with operators(nudge):
            stepped = loop.step(began["loop"], answer(began["packet"], ("dome", "lumpy", 2)))
        self.assertEqual([each["attempt"] for each in stepped["applied"]],
                         ["refit_sides:broad", "recalc_weighted_normals"])
        _ = loop.abandon(began["loop"])

    def test_abandon_logs_a_waiting_step(self) -> None:
        """A step waiting for decide when its loop is abandoned, or dropped as stale, is logged in
        loop_steps (not kept) and counted (D49)."""
        _ = dome()
        began = self.begin("Ball", "dome")
        with operators(nudge):
            _ = loop.step(began["loop"], answer(began["packet"], ("dome", "lumpy", 1)))
        ended = loop.abandon(began["loop"])
        self.assertEqual(ended["tries"], 1)
        self.assertEqual(self.rows("SELECT try, kept, reason FROM loop_steps WHERE loop_id=?", began["loop"]),
                         [(1, 0, "abandoned before it was decided")])
        self.assertEqual(self.rows("SELECT tries, status FROM loops WHERE loop_id=?", began["loop"]), [(1, "abandoned")])
        began = self.begin("Ball", "dome")
        with operators(nudge):
            _ = loop.step(began["loop"], answer(began["packet"], ("dome", "lumpy", 1)))
        checkpoint.clear()  # as a file reload does
        with self.assertRaisesRegex(ValueError, "lost its checkpoint"):
            _ = loop.decide(began["loop"], *AFTER)
        self.assertEqual(self.rows("SELECT try, kept, reason FROM loop_steps WHERE loop_id=?", began["loop"]),
                         [(1, 0, "abandoned before it was decided: the loop lost its checkpoint")])
        self.assertEqual(self.rows("SELECT tries, status FROM loops WHERE loop_id=?", began["loop"]), [(1, "abandoned")])


    def test_mcp_truncated_picture_after_the_step(self) -> None:
        """A picture cut short (a full disk while drawing) is reported in place of its base64 too,
        not raised after the loop moved on (D47; Tasks 177-182 review)."""
        _ = dome()
        empty = self.folder / "empty.png"
        _ = empty.write_bytes(b"")
        def cut_short(_at: object, _name: str) -> str:
            return str(empty)

        with mock.patch.object(loop, "_close_ups", cut_short):
            began = agent_mcp.loop_begin(["Ball"], "dome", size=64)
        self.assertIn("not a PNG", began["closeups_png_error"])
        self.assertIn("png_base64", began)
        _ = agent_mcp.loop_abandon(began["loop"])

    def test_decide_store_failure_writes_no_label(self) -> None:
        """A kept decision whose step cannot be written leaves no implicit label behind: the labels
        are written with the step, so the decision made again records them once (Tasks 177-182
        review)."""
        ball = dome()
        _ = defects.inject(ball, "lumpy", part="dome", strength=1.0, seed=3)
        began = self.begin("Ball", "dome")
        _ = loop.step(began["loop"], answer(began["packet"], ("dome", "lumpy", 2)))
        pairs = self.rows("SELECT COUNT(*) FROM pairs")[0][0]
        failing = mock.patch.object(agent_labels, "update_loop", mock.Mock(side_effect=RuntimeError("disk full")))
        with failing, self.assertRaisesRegex(RuntimeError, "disk full"):
            _ = loop.decide(began["loop"], *AFTER)
        self.assertEqual(self.rows("SELECT COUNT(*) FROM pairs"), [(pairs,)])
        self.assertTrue(loop.decide(began["loop"], *AFTER)["kept"])
        self.assertEqual(self.rows("SELECT COUNT(*) FROM pairs"), [(pairs + 1,)])
        _ = loop.abandon(began["loop"])

if __name__ == "__main__":
    import sys

    sys.argv = [__file__] + (sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    _ = unittest.main()
