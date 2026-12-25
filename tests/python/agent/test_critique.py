# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# (tmp, folder and old are set in setUp, as unittest does)
# pyright: reportUninitializedInstanceVariable=false

"""Gate 3's critique harness: rubric packets, fixed-JSON critiques and both-order pairwise judging."""

import base64
import json
import os
import sqlite3
import tempfile
import unittest
from pathlib import Path
from typing import Any, cast, override
from unittest import mock

import agent._mcp as mcp_api
import agent_labels
import bmesh
import bpy
import numpy as np
from agent import critique, image, parts


def asset(name: str = "Hero") -> bpy.types.Object:
    """A 2 m cube in two parts: its front (-Y) face is ``face``, the rest ``body``."""
    bm = bmesh.new()
    for co in [(x, y, z) for x in (-1.0, 1.0) for y in (-1.0, 1.0) for z in (-1.0, 1.0)]:
        _ = bm.verts.new(co)
    bm.verts.ensure_lookup_table()
    for face in ((1, 5, 7, 3), (0, 2, 6, 4), (0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6)):
        _ = bm.faces.new([bm.verts[i] for i in face])
    _ = bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    _ = parts.assign(obj, ["face" if p.normal.y < -0.5 else "body" for p in mesh.polygons])
    return obj


class CritiqueTest(unittest.TestCase):
    tmp: tempfile.TemporaryDirectory[str]
    folder: Path
    old: str | None

    @override
    def setUp(self) -> None:
        _ = bpy.ops.wm.read_factory_settings(use_empty=True)
        self.tmp = tempfile.TemporaryDirectory()
        self.folder = Path(self.tmp.name).resolve()  # macOS: a link, /var to /private/var
        self.old = os.environ.get("BLENDER_AGENT_LABELS")
        os.environ["BLENDER_AGENT_LABELS"] = str(self.folder / "labels")

    @override
    def tearDown(self) -> None:
        if self.old is None:
            os.environ.pop("BLENDER_AGENT_LABELS", None)
        else:
            os.environ["BLENDER_AGENT_LABELS"] = self.old
        self.tmp.cleanup()

    def picture(self, name: str, colour: tuple[float, float, float] = (0.8, 0.3, 0.3)) -> str:
        pixels = np.ones((48, 64, 4), dtype=np.float32)
        pixels[..., :3] = colour
        return str(image.write(self.folder / name, pixels, origin="TOP"))

    def rows(self) -> list[tuple[Any, ...]]:
        conn = agent_labels.connect()
        try:
            return [tuple(row) for row in conn.execute(
                'SELECT asset_id, gate, "check", region, value, passed, advisory FROM gate_results ORDER BY id')]
        except sqlite3.OperationalError:
            return []
        finally:
            conn.close()

    def test_packet_questions_tied_to_panels(self) -> None:
        obj = asset()
        lookdev = [{"path": self.picture("lit_front.png"), "view": "front"},
                   {"path": self.picture("lit_back.png", (0.3, 0.3, 0.8)), "view": "back"}]
        before = len(bpy.data.objects), len(bpy.data.images), len(bpy.data.materials)
        found = critique.packet([obj], concept=self.picture("concept.png"), lookdev=lookdev, out_dir=str(self.folder),
                                size=64)
        self.assertEqual((len(bpy.data.objects), len(bpy.data.images), len(bpy.data.materials)), before)
        self.assertNotIn("agent_asset_id", obj.keys())  # nothing in the scene changes
        self.assertTrue(os.path.isfile(found["sheet"]["path"]))
        labels: list[str] = found["sheet"]["panels"]
        self.assertEqual(len(set(labels)), len(labels))  # each panel once, however many questions use it
        questions = {q["id"]: q for q in found["questions"]}
        self.assertEqual(list(questions), [q.id for q in critique.RUBRIC])
        for qid, question in questions.items():
            with self.subTest(question=qid):
                self.assertTrue(question["panels"])
                self.assertLessEqual(set(question["panels"]), set(labels))  # tied to panels on the sheet
        self.assertTrue(all(label.endswith("three_quarter CLAY") for label in questions["melted_edges"]["panels"]))
        self.assertEqual(len(questions["lumpy"]["panels"]), 6)
        self.assertTrue(all("MATCAP" in label for label in questions["lumpy"]["panels"]))
        self.assertTrue(any("back TOON" in label for label in questions["back_matches_front"]["panels"]))
        self.assertTrue(any("lookdev back" in label for label in questions["back_matches_front"]["panels"]))
        self.assertTrue(any("concept" in label for label in questions["proportions"]["panels"]))
        self.assertTrue(all("lookdev" in label for label in questions["plastic"]["panels"]))
        self.assertTrue(any(label.endswith("MATCAP face") for label in questions["face_shading"]["panels"]))
        self.assertEqual(found["parts"], ["body", "face"])
        schema = found["schema"]
        self.assertEqual(schema["properties"]["answers"]["required"], list(questions))
        self.assertEqual(schema["properties"]["critique"]["maxItems"], 1)
        item = schema["properties"]["critique"]["items"]["properties"]
        self.assertEqual(item["defect"]["enum"], list(critique.DEFECTS))
        self.assertEqual(item["part"]["enum"], ["body", "face"])
        self.assertEqual(found["skipped"], [])
        self.assertEqual(json.loads(Path(found["packet"]).read_text(encoding="utf-8"))["asset_id"], found["asset_id"])

    def test_lookdev_at_orbit_views(self) -> None:
        """
        Lookdev renders shot at orbit views (a gym's TURNTABLE_8, 10 degrees up) are shown with
        back_matches_front when they face its front and back, and not when they face aside (D29).
        """
        obj = asset()
        lookdev = [{"path": self.picture("lit_az0.png"), "view": "az0el10"},
                   {"path": self.picture("lit_az180.png", (0.3, 0.3, 0.8)), "view": "az180el10"},
                   {"path": self.picture("lit_az90.png", (0.3, 0.8, 0.3)), "view": "az90el10"},
                   {"path": self.picture("lit_high.png", (0.8, 0.8, 0.3)), "view": "az0el70"}]
        found = critique.packet([obj], questions=["back_matches_front", "plastic"], lookdev=lookdev,
                                out_dir=str(self.folder), size=64)
        questions = {q["id"]: q for q in found["questions"]}
        shown = [label for label in questions["back_matches_front"]["panels"] if "lookdev" in label]
        self.assertEqual(sorted(label.split("lookdev ", 1)[1] for label in shown), ["az0el10", "az180el10"])
        self.assertEqual(len(questions["plastic"]["panels"]), 4)  # plastic still shows every render

    def test_packet_without_concept_or_lookdev(self) -> None:
        obj = asset()
        found = critique.packet([obj], out_dir=str(self.folder), size=64)
        self.assertEqual([s["id"] for s in found["skipped"]], ["proportions", "plastic"])  # they need what is missing
        self.assertNotIn("proportions", [q["id"] for q in found["questions"]])
        back = next(q for q in found["questions"] if q["id"] == "back_matches_front")
        self.assertFalse(any("lookdev" in label for label in back["panels"]))
        close = critique.packet([obj], questions=["melted_edges"], part="face", out_dir=str(self.folder / "close"),
                                size=64)
        self.assertEqual([q["id"] for q in close["questions"]], ["melted_edges"])
        self.assertTrue(all(label.endswith("face") for label in close["sheet"]["panels"]))  # every panel on the part
        with self.assertRaisesRegex(ValueError, "lumpyy"):
            _ = critique.packet([obj], questions=["lumpyy"], out_dir=str(self.folder), size=64)
        with self.assertRaisesRegex(ValueError, "hat"):
            _ = critique.packet([obj], part="hat", out_dir=str(self.folder), size=64)

    def test_packet_asset_id(self) -> None:
        """An untagged asset in an unsaved file has a new id at each packet; a given id is the
        packet's, and its critique is recorded under it; an id that is not a string is refused."""
        obj = asset()
        ids = {critique.packet([obj], questions=["topology"], out_dir=str(self.folder / str(n)), size=64)["asset_id"]
               for n in range(2)}
        self.assertEqual(len(ids), 2)
        given = critique.packet([obj], questions=["topology"], out_dir=str(self.folder / "given"), size=64,
                                asset_id="hero-1")
        self.assertEqual(given["asset_id"], "hero-1")
        _ = critique.submit(given, {"answers": {"topology": "yes"}, "critique": []})
        self.assertEqual([row[0] for row in self.rows()], ["hero-1"])
        for bad in (3, "", ["hero-1"]):
            with self.subTest(asset_id=bad), self.assertRaisesRegex(TypeError, "asset_id"):
                _ = critique.packet([obj], out_dir=str(self.folder), size=64, asset_id=cast(Any, bad))

    def test_submit_validates(self) -> None:
        obj = asset()
        obj["agent_asset_id"] = "crit01"
        found = critique.packet([obj], questions=["melted_edges", "topology"], out_dir=str(self.folder), size=64)
        self.assertEqual(found["asset_id"], "crit01")
        good: dict[str, Any] = {"answers": {"melted_edges": "no", "topology": "yes"},
                                "critique": [{"part": "face", "defect": "bad_topology", "severity": 2}]}
        flaw = good["critique"][0]
        for bad, word in (({**good, "critique": [{**flaw, "defect": "wobbly"}]}, "defect"),
                          ({**good, "critique": [{**flaw, "part": "hat"}]}, "part"),
                          ({**good, "critique": [{**flaw, "severity": 4}]}, "severity"),
                          ({**good, "critique": [{**flaw, "severity": True}]}, "severity"),
                          ({**good, "critique": [flaw, flaw]}, "critique"),
                          ({**good, "critique": [{**flaw, "note": "x"}]}, "note"),
                          ({**good, "answers": {**good["answers"], "lumpy": "no"}}, "lumpy"),
                          ({**good, "answers": {"melted_edges": "no"}}, "topology"),
                          ({**good, "answers": {**good["answers"], "topology": "maybe"}}, "topology"),
                          ({**good, "notes": "x"}, "notes")):
            with self.subTest(word=word), self.assertRaisesRegex(ValueError, word):
                _ = critique.submit(found, bad)
        for odd in (["bad_topology"], {"bad_topology": 1}):  # unhashable: still refused naming the defect
            with self.subTest(defect=odd), self.assertRaisesRegex(TypeError, "defect"):
                _ = critique.submit(found, {**good, "critique": [{**flaw, "defect": odd}]})
        self.assertEqual(self.rows(), [])  # a refused answer writes nothing
        result = critique.submit(found["packet"], good)  # the packet's file stands for the packet
        self.assertEqual((result["answers"], result["critique"]), (good["answers"], good["critique"]))
        self.assertEqual(self.rows(), [("crit01", "G3", "melted_edges", None, None, 1, 1),
                                       ("crit01", "G3", "topology", None, None, 0, 1),
                                       ("crit01", "G3", "critique.bad_topology", "face", 2.0, 0, 1)])
        _ = critique.submit(found, {"answers": good["answers"], "critique": []})  # no flaw is an answer too
        self.assertEqual(len(self.rows()), 2)  # the packet's answer again: it replaces the first (D22)
        whole = critique.submit(found, {**good, "critique": [{**flaw, "severity": 2.0}]})  # JSON Schema's integer
        self.assertEqual(whole["critique"], [{**flaw, "severity": 2}])
        self.assertIsInstance(whole["critique"][0]["severity"], int)
        self.assertEqual(len(self.rows()), 3)

    def test_resolve_orders(self) -> None:
        a, b = self.picture("a.png"), self.picture("b.png", (0.2, 0.7, 0.2))
        pair = critique.pair(a, b, "Which reads better as a toon prop?", out_dir=str(self.folder))
        first, second = pair["packets"]
        self.assertEqual((first["order"], first["left"], first["right"]), ("AB", a, b))
        self.assertEqual((second["order"], second["left"], second["right"]), ("BA", b, a))
        self.assertTrue(os.path.isfile(first["image"]) and os.path.isfile(second["image"]))
        self.assertEqual(first["schema"]["properties"]["winner"]["enum"], ["left", "right", "tie"])
        left, right, tie = ({"winner": side} for side in ("left", "right", "tie"))
        for ab, ba, expected in ((left, right, ("A", True)), (right, left, ("B", True)), (left, left, (None, False)),
                                 (tie, tie, (None, True)), (tie, left, (None, False))):
            with self.subTest(ab=ab, ba=ba):
                found = critique.resolve(pair, ab, ba)
                self.assertEqual((found["winner"], found["consistent"]), expected)
        self.assertEqual(critique.resolve(pair["path"], left, right)["winner"], "A")  # the pair's file too
        for bad in ({"winner": "up"}, {"winner": "left", "why": "x"}, "left"):
            with self.subTest(bad=bad), self.assertRaises((TypeError, ValueError)):
                _ = critique.resolve(pair, bad, right)  # pyright: ignore[reportArgumentType] (MCP callers send any JSON type)

    def test_rank(self) -> None:
        a, b, c = (self.picture(f"{n}.png", colour) for n, colour in
                   (("a", (0.9, 0.1, 0.1)), ("b", (0.1, 0.9, 0.1)), ("c", (0.1, 0.1, 0.9))))
        packets = critique.tournament_packets([a, b, c], out_dir=str(self.folder))
        self.assertEqual(len(packets), 3)  # a round robin
        better = {a: 3, b: 2, c: 1}

        def judged(pair: dict[str, Any], agree: bool = True) -> list[dict[str, str]]:
            first = "left" if better[pair["a"]] > better[pair["b"]] else "right"
            second = {"left": "right", "right": "left"}[first] if agree else first
            return [{"winner": first}, {"winner": second}]

        ranked = critique.rank(packets, [judged(p) for p in packets])
        self.assertEqual(ranked["ranking"], [a, b, c])
        self.assertEqual(ranked["wins"], {a: 2, b: 1, c: 0})
        mixed = critique.rank(packets, [judged(p, agree={p["a"], p["b"]} != {a, b}) for p in packets])
        self.assertEqual(mixed["wins"], {a: 1, b: 1, c: 0})  # the inconsistent pair counts for nobody
        with self.assertRaisesRegex(ValueError, "answers"):
            _ = critique.rank(packets, [judged(p) for p in packets][:2])

    def test_pair_refuses_an_empty_question(self) -> None:
        """A question of only spaces is a ValueError, one that is not text a TypeError; both name it (D17)."""
        a, b = self.picture("a.png"), self.picture("b.png", (0.2, 0.7, 0.2))
        with self.assertRaisesRegex(ValueError, "question"):
            _ = critique.pair(a, b, "  ", out_dir=str(self.folder / "blank"))
        with self.assertRaisesRegex(TypeError, "question"):
            _ = critique.pair(a, b, cast(Any, 3), out_dir=str(self.folder / "number"))

    def test_rank_reads_the_pair_files(self) -> None:
        """
        rank takes each pair's a and b from its file (a pair.json path stands for the pair), and
        names the packet at fault: not a pair, or none at all (D18).
        """
        a, b = self.picture("a.png"), self.picture("b.png", (0.2, 0.7, 0.2))
        packets = critique.tournament_packets([a, b], out_dir=str(self.folder / "round"))
        ab = [{"winner": "right"}, {"winner": "left"}]  # b both times
        self.assertEqual(critique.rank([packets[0]["path"]], [ab])["ranking"], [b, a])
        swapped = {**packets[0], "a": b, "b": a}  # the caller's copy says otherwise: the file holds
        self.assertEqual(critique.rank([swapped], [ab])["wins"], {a: 0, b: 1})
        with self.assertRaisesRegex(ValueError, "packets"):
            _ = critique.rank([], [])
        for bad, error in ((3, TypeError), ({"a": a, "b": b}, TypeError), (str(self.folder / "none.json"), ValueError)):
            with self.subTest(packet=bad), self.assertRaisesRegex(error, r"packets\[1\]"):
                _ = critique.rank([packets[0], cast(Any, bad)], [ab, ab])

    def test_tournament_compares_resolved_paths(self) -> None:
        """A candidate given twice under two spellings is refused before any pair is written (D19)."""
        a, b = self.picture("a.png"), self.picture("b.png", (0.2, 0.7, 0.2))
        again = str(self.folder / ".." / self.folder.name / "a.png")
        out = self.folder / "round"
        with self.assertRaisesRegex(ValueError, "candidates"):
            _ = critique.tournament_packets([a, b, again], out_dir=str(out))
        self.assertFalse(out.exists())

    def test_close_up_panels_listed_once(self) -> None:
        """A packet framed on the face lists face_shading's close-up panels once each (D20)."""
        found = critique.packet([asset()], questions=["face_shading"], part="face", out_dir=str(self.folder / "p"),
                                size=64)
        shown = found["questions"][0]["panels"]
        self.assertEqual(len(shown), len(set(shown)), shown)
        self.assertEqual(len(shown), len(found["sheet"]["panels"]))

    def test_focus_draws_places_closer(self) -> None:
        """Each place of ``focus`` is drawn close up for the questions about surfaces and edges, its label
        no hint of why; without it the packet is as before. A wrong place is named."""
        obj = asset()
        place = {"object": "Hero", "view": "front", "centre": (0.0, -1.0, 0.5), "radius": 0.3}
        ids = ["lumpy", "melted_edges", "proportions"]
        plain = critique.packet([obj], questions=ids, concept=self.picture("concept.png"),
                                out_dir=str(self.folder / "plain"), size=64)
        found = critique.packet([obj], questions=ids, concept=self.picture("concept.png"),
                                out_dir=str(self.folder / "focus"), size=64, focus=[place, {**place, "view": "az30el20"}])

        def named(labels: list[str]) -> list[str]:  # without the panel's number, which more panels move on
            return [label.split(" ", 1)[1] for label in labels]

        extra = [label for label in named(found["sheet"]["panels"]) if label not in named(plain["sheet"]["panels"])]
        self.assertEqual(extra, ["front MATCAP closer 1", "az30el20 MATCAP closer 2", "front CLAY closer 1",
                                 "az30el20 CLAY closer 2"], found["sheet"]["panels"])
        for before, after in zip(plain["questions"], found["questions"], strict=True):
            own = [label for label in after["panels"] if "closer" in label]
            self.assertEqual([label for label in named(after["panels"]) if "closer" not in label],
                             named(before["panels"]))
            self.assertEqual(bool(own), before["id"] != "proportions", before["id"])
        with self.assertRaisesRegex(TypeError, r"focus\[0\] must hold"):
            _ = critique.packet([obj], out_dir=str(self.folder / "bad"), size=64, focus=[{"object": "Hero"}])
        with self.assertRaisesRegex(ValueError, "radius above 0"):
            _ = critique.packet([obj], out_dir=str(self.folder / "bad"), size=64, focus=[{**place, "radius": 0.0}])

    def test_failed_packet_or_pair_leaves_no_folder(self) -> None:
        """A packet or pair that fails while drawing or writing leaves no folder behind (D21)."""
        obj = asset()
        out = self.folder / "made" / "packet"
        with mock.patch.object(critique, "draw_sheet", side_effect=RuntimeError("no GPU")), \
                self.assertRaisesRegex(RuntimeError, "GPU"):
            _ = critique.packet([obj], questions=["topology"], out_dir=str(out), size=64)
        self.assertFalse((self.folder / "made").exists())
        with mock.patch.object(critique, "draw_sheet", side_effect=RuntimeError("no GPU")), \
                self.assertRaisesRegex(RuntimeError, "GPU"):
            _ = critique.packet([obj], questions=["topology"], size=64)  # into the label store
        critiques = self.folder / "labels" / "critiques"
        self.assertEqual(list(critiques.iterdir()) if critiques.is_dir() else [], [])
        a, b = self.picture("a.png"), self.picture("b.png", (0.2, 0.7, 0.2))
        with mock.patch.object(critique, "write_image", side_effect=OSError("disk full")), \
                self.assertRaisesRegex(OSError, "disk"):
            _ = critique.pair(a, b, "Which?", out_dir=str(self.folder / "made" / "pair"))
        self.assertFalse((self.folder / "made").exists())

    def test_failed_packet_or_pair_in_a_used_folder(self) -> None:
        """In a folder an earlier packet or pair used, a failure leaves the earlier one whole, both
        before the call writes anything and after it has begun (a new sheet beside the earlier
        record would not be the sheet that record names)."""
        obj = asset()
        out = self.folder / "again"
        first = critique.packet([obj], questions=["topology"], out_dir=str(out), size=64)
        held = {path.name: path.read_bytes() for path in out.iterdir()}
        with mock.patch.object(critique, "draw_sheet", side_effect=RuntimeError("no GPU")), \
                self.assertRaisesRegex(RuntimeError, "GPU"):
            _ = critique.packet([obj], questions=["topology"], out_dir=str(out), size=64)
        self.assertEqual({path.name: path.read_bytes() for path in out.iterdir()}, held)
        _ = critique.submit(first, {"answers": {"topology": "yes"}, "critique": []})  # still answerable
        held = {path.name: path.read_bytes() for path in out.iterdir()}  # the rows' ids recorded in it
        with mock.patch.object(critique, "_write_json", side_effect=OSError("disk full")), \
                self.assertRaisesRegex(OSError, "disk"):
            _ = critique.packet([obj], questions=["topology"], out_dir=str(out), size=64)
        self.assertEqual({path.name: path.read_bytes() for path in out.iterdir()}, held)
        a, b = self.picture("a.png"), self.picture("b.png", (0.2, 0.7, 0.2))
        pairs = self.folder / "pairs"
        _ = critique.pair(a, b, "Which?", out_dir=str(pairs))
        held = {path.name: path.read_bytes() for path in pairs.iterdir()}
        written = image.write  # what critique writes its pictures with
        calls = {"n": 0}

        def second_fails(*args: Any, **kwargs: Any) -> Any:
            calls["n"] += 1
            if calls["n"] == 2:
                raise OSError("disk full")
            return written(*args, **kwargs)

        with mock.patch.object(critique, "write_image", side_effect=second_fails), \
                self.assertRaisesRegex(OSError, "disk"):
            _ = critique.pair(a, b, "Which?", out_dir=str(pairs))
        self.assertEqual({path.name: path.read_bytes() for path in pairs.iterdir()}, held)
        self.assertEqual(calls["n"], 2)

    def test_failed_set_aside_or_staging_changes_no_file(self) -> None:
        """A packet whose earlier files cannot all be set aside, or whose record's staging file
        cannot be put in place, leaves the earlier packet whole and no file of its own."""
        obj = asset()
        out = self.folder / "aside"
        _ = critique.packet([obj], questions=["topology"], out_dir=str(out), size=64)
        held = {path.name: path.read_bytes() for path in out.iterdir()}
        replace = os.replace
        calls = {"aside": 0}

        def second_aside_fails(src: Any, dst: Any) -> None:
            if Path(dst).name.endswith(".aside"):
                calls["aside"] += 1
                if calls["aside"] == 2:
                    raise PermissionError("read-only")
            replace(src, dst)

        with mock.patch.object(os, "replace", side_effect=second_aside_fails), \
                self.assertRaisesRegex(OSError, "read-only"):
            _ = critique.packet([obj], questions=["topology"], out_dir=str(out), size=64)
        self.assertEqual(calls["aside"], 2)
        self.assertEqual({path.name: path.read_bytes() for path in out.iterdir()}, held)

        def staging_fails(src: Any, dst: Any) -> None:
            if Path(src).name.endswith(".tmp"):
                raise OSError("disk full")
            replace(src, dst)

        with mock.patch.object(os, "replace", side_effect=staging_fails), \
                self.assertRaisesRegex(OSError, "disk"):
            _ = critique.packet([obj], questions=["topology"], out_dir=str(out), size=64)
        self.assertEqual({path.name: path.read_bytes() for path in out.iterdir()}, held)

    def test_resubmitted_packet_replaces_its_rows(self) -> None:
        """Answering a packet again replaces its rows; another packet of the asset keeps its own (D22)."""
        obj = asset()
        first = critique.packet([obj], questions=["topology"], out_dir=str(self.folder / "one"), size=64,
                                asset_id="hero-2")
        second = critique.packet([obj], questions=["topology"], out_dir=str(self.folder / "two"), size=64,
                                 asset_id="hero-2")
        _ = critique.submit(first, {"answers": {"topology": "yes"}, "critique": []})
        _ = critique.submit(second, {"answers": {"topology": "yes"}, "critique": []})
        _ = critique.submit(first["packet"], {"answers": {"topology": "no"},
                                              "critique": [{"part": "face", "defect": "bad_topology", "severity": 1}]})
        self.assertEqual(sorted(self.rows()), sorted([("hero-2", "G3", "topology", None, None, 0, 1),  # second's
                                                      ("hero-2", "G3", "topology", None, None, 1, 1),  # first's, again
                                                      ("hero-2", "G3", "critique.bad_topology", "face", 1.0, 0, 1)]))
        with mock.patch.object(agent_labels, "add_gate_results", side_effect=sqlite3.OperationalError("locked")), \
                self.assertRaises(sqlite3.OperationalError):
            _ = critique.submit(first, {"answers": {"topology": "yes"}, "critique": []})
        self.assertEqual(len(self.rows()), 3)  # a failed submit changes nothing
        _ = critique.submit(first, {"answers": {"topology": "yes"}, "critique": []})
        self.assertEqual(len(self.rows()), 2)  # and the packet still knows its rows

    def test_mcp_entry_points(self) -> None:
        obj = asset()
        critiques = self.folder / "labels" / "critiques"
        with self.assertRaisesRegex(ValueError, "concept"):
            _ = mcp_api.critique_packet([obj.name], concept="concept.png")  # a client's paths are absolute
        with self.assertRaisesRegex(ValueError, "pixels"):
            _ = mcp_api.critique_packet([obj.name], size=512)  # 18 panels of 512 px: over 4 Mpixel
        self.assertEqual(list(critiques.iterdir()) if critiques.is_dir() else [], [])  # the refused sheet is gone
        found = mcp_api.critique_packet([obj.name], questions=["melted_edges"], size=64, asset_id="hero-9")
        self.assertEqual(found["asset_id"], "hero-9")  # D51
        self.assertTrue(base64.b64decode(found["png_base64"]).startswith(b"\x89PNG"))
        self.assertTrue(Path(found["packet"]).is_relative_to(critiques))  # kept in the label store
        sent = mcp_api.critique_submit(found["packet"], {"answers": {"melted_edges": "no"}, "critique": []})
        self.assertEqual(sent, {"answers": {"melted_edges": "no"}, "critique": []})
        with self.assertRaisesRegex(ValueError, "packet"):
            _ = mcp_api.critique_submit("packet.json", {"answers": {"melted_edges": "no"}, "critique": []})
        a, b = self.picture("a.png"), self.picture("b.png", (0.2, 0.7, 0.2))
        pair = mcp_api.pairwise_packet(a, b, "Which?")
        self.assertEqual([p["order"] for p in pair["packets"]], ["AB", "BA"])
        self.assertTrue(all(base64.b64decode(p["png_base64"]).startswith(b"\x89PNG") for p in pair["packets"]))
        self.assertEqual(mcp_api.pairwise_resolve(pair["path"], {"winner": "right"}, {"winner": "left"}),
                         {"winner": "B", "consistent": True})


if __name__ == "__main__":
    unittest.main()
