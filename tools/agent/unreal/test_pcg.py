# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later
# pyright: reportUninitializedInstanceVariable=false

"""
PCG graphs in Unreal that read BlenderAgent's exports (``pcg.py``): what ``plan`` makes of a
layout, a points file and a gameplay file, the verdict from a fixture readback, and the run's shape
with Unreal stubbed, with no Unreal or Blender::

    python3 tools/agent/unreal/test_pcg.py
"""

import copy
import json
import math
import os
import sys
import unittest
import urllib.request
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, cast, override
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import gym
import pcg
import ue
import world
from agent_labels import gpu  # gym puts scripts/modules on the path
from test_world import (
    asset,
    failed,
    layout,
    no_build,
    no_critic,
    no_network,
    placement,
    read_back,
    scratch,
    turned,
)

CUBE, SPHERE = "/Engine/BasicShapes/Cube", "/Engine/BasicShapes/Sphere"
CONE, CYLINDER = "/Engine/BasicShapes/Cone", "/Engine/BasicShapes/Cylinder"
FOLIAGE_AND_PROPS = ("foliage", "prop", "foliage", "foliage", "prop", "foliage")


def points_file(folder: Path, kinds: Sequence[str] | None = FOLIAGE_AND_PROPS, *, name: str = "scatter",
                **changes: Any) -> Path:
    """An ``AGENT_POINTS`` file, as ``agent.terrain.export_points`` writes it for UE5: a point per
    kind (a Kind attribute, and a Scale), or 3 points and no Kind when ``kinds`` is None."""
    count = 3 if kinds is None else len(kinds)
    attributes: dict[str, Any] = {"Scale": [1.0 + index / 2.0 for index in range(count)]}
    if kinds is not None:
        attributes["Kind"] = list(kinds)
    data: dict[str, Any] = {"format": "AGENT_POINTS", "target": "UE5", "units": {"per_meter": 100.0},
                            "count": count, "points": [[index * 250.0, -index * 100.0, 50.0] for index in range(count)],
                            "attributes": attributes}
    data.update(changes)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}.json"
    _ = path.write_text(json.dumps(data), encoding="utf-8")
    return path


def gameplay_file(folder: Path, *, ledge_count: int = 2, grapple_count: int = 3, **changes: Any) -> Path:
    """An ``AGENT_GAMEPLAY`` file, as ``agent.gameplay.export_gameplay`` writes it for UE5:
    ``ledge_count`` ledges, a vault, ``grapple_count`` grapple points, a climbable wall and a tag."""
    data: dict[str, Any] = {
        "format": "AGENT_GAMEPLAY", "target": "UE5", "units": {"per_meter": 100.0},
        "ledges": [{"object": "Wall", "start": [index * 400.0, 0.0, 300.0], "end": [index * 400.0 + 200.0, 0.0, 300.0],
                    "normal": [0.0, -1.0, 0.0]} for index in range(ledge_count)],
        "vaults": [{"object": "Crate", "start": [0.0, 500.0, 90.0], "end": [100.0, 500.0, 90.0],
                    "normal": [0.0, -1.0, 0.0], "height": 90.0, "depth": 50.0}],
        "grapple_points": [{"position": [index * 600.0, 1000.0, 900.0], "normal": [0.0, 0.0, 1.0], "visible_from": 2}
                           for index in range(grapple_count)],
        "climbable": [{"object": "Wall", "faces": 4, "min": [0.0, 0.0, 0.0], "max": [400.0, 20.0, 300.0]}],
        "tags": [{"object": "Spawn", "kind": "spawn", "data": {}, "location": [0.0, 0.0, 0.0],
                  "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0], "min": [-50.0, -50.0, 0.0],
                  "max": [50.0, 50.0, 100.0]}]}
    data.update(changes)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "level_gameplay.json"
    _ = path.write_text(json.dumps(data), encoding="utf-8")
    return path


def full_plan(folder: Path) -> dict[str, Any]:
    """A plan with every graph: the default layout and its three assets, the default points and the
    default gameplay markers."""
    assets = [asset(folder / "assets", name) for name in ("House", "Lamp", "Shed")]
    return pcg.plan(layout=layout(folder), points=points_file(folder), gameplay=gameplay_file(folder), assets=assets,
                    name="District")


def record(planned: dict[str, Any]) -> dict[str, Any]:
    """What ``pcg_ue.py`` would give back for ``planned`` done right: each instance where its plan
    puts it (a marker turned by the shortest turn taking X, or Z, along its axis)."""
    return {"map": planned["map"], "errors": [], "imported": len(planned["assets"]),
            "graphs": {graph["name"]: {"generated": True, "meshes": dict(graph["expected"]), "seconds": 1.5,
                                       "transforms": {mesh: [read_back(instance) for instance in instances]
                                                      for mesh, instances in graph["instances"].items()}}
                       for graph in planned["graphs"]}}


class PlanTest(unittest.TestCase):
    def test_layout_graph(self) -> None:
        """A layout's graph spawns each placement's own mesh (its Mesh attribute): its export's static
        mesh, as many as the layout places."""
        folder = scratch(self)
        planned = pcg.plan(layout=layout(folder), name="District")
        self.assertEqual((planned["name"], planned["map"], planned["folder"]),
                         ("District", "/Game/PCG/District/District", "/Game/PCG/District"))
        self.assertEqual((planned["assets"], planned["timeout"]), ([], pcg.GENERATE_TIMEOUT))
        self.assertEqual(len(planned["graphs"]), 1)
        graph = planned["graphs"][0]
        self.assertEqual({key: graph[key] for key in ("kind", "name", "path", "label", "format", "count")},
                         {"kind": "layout", "name": "PCG_District_Layout",
                          "path": "/Game/PCG/District/PCG_District_Layout", "label": "District_Layout",
                          "format": "AGENT_LAYOUT", "count": 5})
        self.assertEqual(graph["file"], str((folder / "block_layout.json").resolve()))
        self.assertEqual(graph["branches"], [{"kind": "placement", "attribute": "Mesh"}])
        self.assertEqual(graph["expected"], {"/Game/House/SM_House": 1, "/Game/Lamp/SM_Lamp": 3,
                                             "/Game/Shed/SM_Shed": 1})
        # The volume covers the placements (x 100 to 14000 cm, y 100, z 250), VOLUME_MARGIN beyond.
        self.assertEqual(graph["volume"], {"location": [7050.0, 100.0, 250.0], "scale": [70.5, 1.0, 1.0]})

    def test_points_graph(self) -> None:
        """A points file's graph spawns a mesh per Kind: foliage and props by default as cones and
        cylinders."""
        folder = scratch(self)
        graph = pcg.plan(points=points_file(folder), name="Forest")["graphs"][0]
        self.assertEqual({key: graph[key] for key in ("kind", "name", "label", "format", "count")},
                         {"kind": "points", "name": "PCG_Forest_Points", "label": "Forest_Points",
                          "format": "AGENT_POINTS", "count": 6})
        self.assertEqual(graph["branches"], [{"kind": "foliage", "mesh": CONE}, {"kind": "prop", "mesh": CYLINDER}])
        self.assertEqual(graph["expected"], {CONE: 4, CYLINDER: 2})
        # x 0 to 1250, y -500 to 0, z 50.
        self.assertEqual(graph["volume"], {"location": [625.0, -250.0, 50.0], "scale": [7.25, 3.5, 1.0]})

    def test_points_meshes_and_the_fallback(self) -> None:
        """``meshes`` gives a Kind its mesh; a Kind with none spawns ``FALLBACK_MESH``; points with no
        Kind are Kind "point"; two Kinds may share a mesh."""
        folder = scratch(self)
        crate = "/Game/Props/SM_Crate"
        graph = pcg.plan(points=points_file(folder, ("foliage", "prop", "rock", "prop")),
                         meshes={"prop": crate})["graphs"][0]
        self.assertEqual(graph["branches"], [{"kind": "foliage", "mesh": CONE}, {"kind": "prop", "mesh": crate},
                                             {"kind": "rock", "mesh": pcg.FALLBACK_MESH}])
        self.assertEqual(graph["expected"], {CONE: 1, crate: 2, pcg.FALLBACK_MESH: 1})
        shared = pcg.plan(points=points_file(folder), meshes={"prop": CONE})["graphs"][0]
        self.assertEqual(shared["expected"], {CONE: 6})
        no_kinds: tuple[dict[str, Any], ...] = ({}, {"attributes": {}})
        for changes in no_kinds:
            path = points_file(folder / str(len(changes)), None, **changes)
            if "attributes" not in changes:
                data = json.loads(path.read_text(encoding="utf-8"))
                del data["attributes"]
                _ = path.write_text(json.dumps(data), encoding="utf-8")
            unnamed = pcg.plan(points=path)["graphs"][0]
            self.assertEqual(unnamed["branches"], [{"kind": "point", "mesh": pcg.FALLBACK_MESH}])
            self.assertEqual(unnamed["expected"], {pcg.FALLBACK_MESH: 3})

    def test_gameplay_graph(self) -> None:
        """A gameplay file's graph spawns debug meshes at its ledges (cubes) and grapple points
        (spheres); ``meshes`` adds the other marker kinds."""
        folder = scratch(self)
        graph = pcg.plan(gameplay=gameplay_file(folder), name="Level")["graphs"][0]
        self.assertEqual({key: graph[key] for key in ("kind", "name", "format", "count")},
                         {"kind": "gameplay", "name": "PCG_Level_Gameplay", "format": "AGENT_GAMEPLAY", "count": 5})
        self.assertEqual(graph["branches"], [{"kind": "grapple", "mesh": SPHERE}, {"kind": "ledge", "mesh": CUBE}])
        self.assertEqual(graph["expected"], {CUBE: 2, SPHERE: 3})
        # Ledges at their middles (x 100 and 500, y 0, z 300), grapple points at x 0 to 1200, y 1000, z 900.
        self.assertEqual(graph["volume"], {"location": [600.0, 500.0, 600.0], "scale": [7.0, 6.0, 4.0]})
        more = pcg.plan(gameplay=gameplay_file(folder), meshes={"vault": CYLINDER, "tag": CUBE})["graphs"][0]
        self.assertEqual([branch["kind"] for branch in more["branches"]], ["grapple", "ledge", "tag", "vault"])
        self.assertEqual((more["count"], more["expected"]), (7, {CUBE: 3, CYLINDER: 1, SPHERE: 3}))

    def test_instances_where_the_node_puts_its_points(self) -> None:
        """Each graph plans its instances' transforms as the Agent JSON node makes its points: a
        placement's own (its rotation normalised), a scattered point's position (no turn, scale 1),
        a ledge or vault at its middle turned X along it, a grapple point turned Z along its normal,
        a climbable wall at its box's centre and a tag's own (its rotation normalised)."""
        folder = scratch(self)
        lamp = placement("Lamp", (0, 0), 100.0)
        lamp["transform"] = {**lamp["transform"], "rotation": [0.0, 0.0, 2.0, 2.0], "scale": [2.0, 2.0, 3.0]}
        graph = pcg.plan(layout=layout(folder / "one", [lamp]))["graphs"][0]
        self.assertEqual(list(graph["instances"]), ["/Game/Lamp/SM_Lamp"])
        made = graph["instances"]["/Game/Lamp/SM_Lamp"]
        self.assertEqual(len(made), 1)
        self.assertEqual((made[0]["location"], made[0]["scale"]), ([100.0, 100.0, 250.0], [2.0, 2.0, 3.0]))
        np.testing.assert_allclose(made[0]["rotation"], [0.0, 0.0, math.sqrt(0.5), math.sqrt(0.5)])
        points = pcg.plan(points=points_file(folder))["graphs"][0]["instances"]
        self.assertEqual(sorted(points), [CONE, CYLINDER])
        self.assertEqual(points[CYLINDER], [  # the props: points 1 and 4
            {"location": [250.0, -100.0, 50.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0]},
            {"location": [1000.0, -400.0, 50.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0]}])
        self.assertEqual(len(points[CONE]), 4)
        tag: dict[str, Any] = {"object": "Spawn", "kind": "spawn", "data": {}, "location": [5.0, 6.0, 7.0],
               "rotation": [0.0, 0.0, 0.0, 2.0], "scale": [1.0, 2.0, 1.0]}
        markers = pcg.plan(gameplay=gameplay_file(folder, tags=[tag]),
                           meshes={"vault": CYLINDER, "climbable": CONE, "tag": "/Game/Debug/SM_Tag"})
        found = markers["graphs"][0]["instances"]
        self.assertEqual(found[CUBE], [{"location": [100.0, 0.0, 300.0], "x_axis": [1.0, 0.0, 0.0], "scale": [1.0, 1.0, 1.0]},
                                       {"location": [500.0, 0.0, 300.0], "x_axis": [1.0, 0.0, 0.0], "scale": [1.0, 1.0, 1.0]}])
        self.assertEqual(found[SPHERE][1], {"location": [600.0, 1000.0, 900.0], "z_axis": [0.0, 0.0, 1.0],
                                            "scale": [1.0, 1.0, 1.0]})
        self.assertEqual(found[CYLINDER], [{"location": [50.0, 500.0, 90.0], "x_axis": [1.0, 0.0, 0.0],
                                            "scale": [1.0, 1.0, 1.0]}])
        self.assertEqual(found[CONE], [{"location": [200.0, 10.0, 150.0], "rotation": [0.0, 0.0, 0.0, 1.0],
                                        "scale": [1.0, 1.0, 1.0]}])
        self.assertEqual(found["/Game/Debug/SM_Tag"], [{"location": [5.0, 6.0, 7.0], "rotation": [0.0, 0.0, 0.0, 1.0],
                                                        "scale": [1.0, 2.0, 1.0]}])
        # A ledge of no length is not turned; a grapple point with no normal neither.
        still = pcg.plan(gameplay=gameplay_file(
            folder / "still", ledges=[{"object": "Post", "start": [1.0, 2.0, 3.0], "end": [1.0, 2.0, 3.0],
                                       "normal": [0.0, -1.0, 0.0]}],
            grapple_points=[{"position": [0.0, 0.0, 900.0], "normal": [0.0, 0.0, 0.0], "visible_from": 1}]))
        found = still["graphs"][0]["instances"]
        self.assertEqual(found[CUBE][0]["rotation"], [0.0, 0.0, 0.0, 1.0])
        self.assertEqual(found[SPHERE][0]["rotation"], [0.0, 0.0, 0.0, 1.0])

    def test_every_graph_and_the_assets(self) -> None:
        folder = scratch(self)
        planned = full_plan(folder)
        self.assertEqual([graph["kind"] for graph in planned["graphs"]], ["layout", "points", "gameplay"])
        self.assertEqual([graph["name"] for graph in planned["graphs"]],
                         ["PCG_District_Layout", "PCG_District_Points", "PCG_District_Gameplay"])
        self.assertEqual([item["mesh"] for item in planned["assets"]],
                         ["/Game/House/SM_House", "/Game/Lamp/SM_Lamp", "/Game/Shed/SM_Shed"])
        self.assertTrue(all(Path(item["script"]).is_file() for item in planned["assets"]))

    def test_default_name_is_the_first_files(self) -> None:
        folder = scratch(self)
        self.assertEqual(pcg.plan(points=points_file(folder, name="forest-edge"))["name"], "forest_edge")
        self.assertEqual(pcg.plan(layout=layout(folder), points=points_file(folder))["name"], "block_layout")

    def test_plan_refuses(self) -> None:
        folder = scratch(self)
        good = points_file(folder)
        made = iter(range(100))

        def bad(write: Callable[..., Path], *args: Any, **changes: Any) -> Path:
            """A file ``write`` writes, with ``changes``, in a folder of its own."""
            return write(folder / "bad" / str(next(made)), *args, **changes)

        lamp = placement("Lamp", (0, 0), 0.0)
        cases: list[tuple[dict[str, Any], type[Exception], str]] = [
            ({"points": None}, ValueError, "layout, points or gameplay"),
            ({"layout": 5}, TypeError, "layout"),
            ({"layout": folder / "missing.json"}, ValueError, "layout"),
            ({"layout": good}, ValueError, "AGENT_LAYOUT"),
            ({"layout": bad(layout, target="GODOT")}, ValueError, "UE5"),
            ({"layout": bad(layout, placements=[])}, ValueError, "no placements"),
            ({"layout": bad(layout, content={"House": "/Game/House/SM_House"})}, ValueError, "content"),
            ({"layout": bad(layout, placements=[{**lamp, "transform": {"location": [0.0, 0.0]}}])}, ValueError,
             "transform"),
            ({"points": 5}, TypeError, "points"),
            ({"points": bad(layout)}, ValueError, "AGENT_POINTS"),
            ({"points": bad(points_file, target="GODOT")}, ValueError, "UE5"),
            ({"points": bad(points_file, points=[], attributes={})}, ValueError, "no points"),
            ({"points": bad(points_file, None, points=[[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]])}, ValueError, "points"),
            ({"points": bad(points_file, None, points=[[0.0, 0.0, "a"]] * 3)}, ValueError, "points"),
            ({"points": bad(points_file, None, attributes={"Kind": [1.0, 2.0, 3.0]})}, ValueError, "Kind"),
            ({"points": bad(points_file, None, attributes={"Kind": ["a", "b"]})}, ValueError, "Kind"),
            ({"points": bad(points_file, None, attributes={"Scale": [1.0]})}, ValueError, "Scale"),
            ({"points": bad(points_file, None, attributes=["Kind"])}, ValueError, "attributes"),
            ({"gameplay": 5}, TypeError, "gameplay"),
            ({"gameplay": good}, ValueError, "AGENT_GAMEPLAY"),
            ({"gameplay": bad(gameplay_file, target="UNITY")}, ValueError, "UE5"),
            ({"gameplay": bad(gameplay_file, ledge_count=0, grapple_count=0)}, ValueError, "ledge"),
            ({"gameplay": bad(gameplay_file, ledges=[{"start": [0.0, 0.0, 0.0], "end": [1.0]}])}, ValueError, "ledges"),
            # What the Agent JSON node refuses, plan refuses: naming where, as the node does.
            ({"layout": bad(layout, placements=[5])}, ValueError, r"placements\[0\]: expected an object"),
            ({"layout": bad(layout, placements=[{**lamp, "asset": 5}])}, ValueError, r"placements\[0\]\.asset"),
            ({"layout": bad(layout, placements=[{**lamp, "transform": {**lamp["transform"], "rotation": [0.0] * 4}}])},
             ValueError, "zero quaternion"),
            ({"layout": bad(layout, placements=[{**lamp, "cell": [0]}])}, ValueError, r"placements\[0\]\.cell"),
            ({"points": bad(points_file, None, points={"x": 1})}, ValueError, "points: expected a list"),
            ({"points": bad(points_file, None, attributes=None)}, ValueError, "attributes"),
            ({"points": bad(points_file, None, attributes={"1st": [1.0, 2.0, 3.0]})}, ValueError, "1st"),
            ({"points": bad(points_file, None, attributes={"Mixed": ["a", 1.0, "b"]})}, ValueError, r"Mixed\[1\]"),
            ({"points": bad(points_file, None, attributes={"Mixed": [1.0, "a", 2.0]})}, ValueError, r"Mixed\[1\]"),
            ({"points": bad(points_file, None, attributes={"Lit": [True, False, True]})}, ValueError, r"Lit\[0\]"),
            ({"gameplay": bad(gameplay_file, ledges={"object": "Wall"})}, ValueError, "ledges: expected a list"),
            ({"gameplay": bad(gameplay_file, vaults=[{"object": "Crate", "start": [0.0, 0.0, 0.0],
                                                      "end": [1.0, 0.0, 0.0], "normal": [0.0, 1.0, 0.0],
                                                      "height": 1.0}])}, ValueError, r"vaults\[0\]\.depth"),
            ({"gameplay": bad(gameplay_file, grapple_points=[{"position": [0.0, 0.0, 0.0],
                                                              "normal": [0.0, 0.0, 1.0]}])},
             ValueError, r"grapple_points\[0\]\.visible_from"),
            ({"gameplay": bad(gameplay_file, climbable=[{"object": "Wall", "faces": "4", "min": [0.0, 0.0, 0.0],
                                                         "max": [1.0, 1.0, 1.0]}])}, ValueError, r"climbable\[0\]\.faces"),
            ({"gameplay": bad(gameplay_file, tags=[{"object": "Spawn", "kind": 1, "location": [0.0, 0.0, 0.0],
                                                    "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0]}])},
             ValueError, r"tags\[0\]\.kind"),
            ({"gameplay": bad(gameplay_file, tags=[{"object": "Spawn", "kind": "spawn", "location": [0.0, 0.0, 0.0],
                                                    "rotation": [0.0, 0.0, 0.0, 0.0], "scale": [1.0, 1.0, 1.0]}])},
             ValueError, r"tags\[0\]\.rotation: a zero quaternion"),
            ({"meshes": ["Cube"]}, TypeError, "meshes"),
            ({"meshes": {"prop": CUBE + "\n"}}, ValueError, "meshes"),
            ({"meshes": {"prop": "Cube"}}, ValueError, "meshes"),
            ({"meshes": {"prop": "/Engine/BasicShapes/Cube.Cube"}}, ValueError, "meshes"),
            ({"meshes": {"": CUBE}}, ValueError, "meshes"),
            ({"meshes": {"prop": 5}}, TypeError, "meshes"),
            ({"meshes": {5: CUBE}}, TypeError, "meshes"),
            ({"name": "a b"}, ValueError, "name"),
            ({"name": 5}, TypeError, "name"),
            ({"assets": "manifest.json"}, TypeError, "assets"),
        ]
        for change, error, words in cases:
            arguments: dict[str, Any] = {"points": good, **change}
            with self.subTest(change=change), self.assertRaisesRegex(error, words):
                _ = pcg.plan(**arguments)


class EvaluateTest(unittest.TestCase):
    folder: Path
    planned: dict[str, Any]

    @override
    def setUp(self) -> None:
        self.folder = scratch(self)
        self.planned = full_plan(self.folder)

    def test_good_pcg_passes(self) -> None:
        report = pcg.evaluate(record(self.planned), self.planned)
        self.assertIs(report["passed"], True, failed(report))
        self.assertEqual([check["name"] for check in report["checks"]],
                         ["made", "graph.layout", "transforms.layout", "graph.points", "transforms.points",
                          "graph.gameplay", "transforms.gameplay"])
        self.assertEqual(report["checks"][2]["value"], {"unmatched": 0, "first": None})
        layout_check = report["checks"][1]
        self.assertEqual(layout_check["limit"], self.planned["graphs"][0]["expected"])
        self.assertEqual(layout_check["value"], {"generated": True, "meshes": self.planned["graphs"][0]["expected"]})

    def test_faults_fail(self) -> None:
        names = [graph["name"] for graph in self.planned["graphs"]]
        cube_and_sphere = {CUBE: 2, SPHERE: 3}
        faults: list[tuple[Callable[[dict[str, Any]], object], list[str]]] = [
            (lambda got: got.update(errors=["the graph was not saved"]), ["made"]),
            (lambda got: got.update(map=None), ["made"]),
            (lambda got: got["graphs"][names[0]].update(generated=False), ["graph.layout"]),
            (lambda got: got["graphs"][names[1]].update(meshes={CONE: 4, CYLINDER: 1}), ["graph.points"]),
            (lambda got: got["graphs"][names[2]].update(meshes={**cube_and_sphere, CONE: 1}), ["graph.gameplay"]),
            (lambda got: got["graphs"][names[2]].update(meshes={CUBE: 2}), ["graph.gameplay"]),
            (lambda got: got["graphs"].pop(names[1]), ["graph.points", "transforms.points"]),
            (lambda got: got.update(graphs=None), ["graph.layout", "transforms.layout", "graph.points",
                                                   "transforms.points", "graph.gameplay", "transforms.gameplay"]),
            (lambda got: got["graphs"][names[1]]["transforms"][CONE][2]["location"].__setitem__(0, 751.0),
             ["transforms.points"]),
            (lambda got: got["graphs"][names[0]]["transforms"]["/Game/Lamp/SM_Lamp"][1].update(
                rotation=turned([0.0, 0.0, 0.0, 1.0], (0.0, 0.0, 1.0), 1.0)), ["transforms.layout"]),
            (lambda got: got["graphs"][names[0]]["transforms"]["/Game/House/SM_House"][0].update(
                scale=[1.0, 1.0, 1.01]), ["transforms.layout"]),
            (lambda got: got["graphs"][names[2]]["transforms"][CUBE][0].update(
                rotation=turned([0.0, 0.0, 0.0, 1.0], (0.0, 0.0, 1.0), 5.0)), ["transforms.gameplay"]),
            (lambda got: got["graphs"][names[2]]["transforms"][SPHERE][0].update(
                rotation=turned([0.0, 0.0, 0.0, 1.0], (1.0, 0.0, 0.0), 5.0)), ["transforms.gameplay"]),
            (lambda got: got["graphs"][names[2]].pop("transforms"), ["transforms.gameplay"]),
            (lambda got: got["graphs"][names[1]]["transforms"][CONE].pop(), ["transforms.points"]),
        ]
        for change, expected in faults:
            got = json.loads(json.dumps(record(self.planned)))
            change(got)
            with self.subTest(expected=expected):
                report = pcg.evaluate(got, self.planned)
                self.assertIs(report["passed"], False)
                self.assertEqual(failed(report), expected)

    def test_transforms_within_tolerance_pass(self) -> None:
        """An instance within ``world.PLACE_TOLERANCE`` and ``world.ANGLE_TOLERANCE`` of its plan
        passes, in any order; a quaternion and its negative are one turn; a marker turned about its
        own axis (the node's choice of roll) is where it should be."""
        got = copy.deepcopy(record(self.planned))
        names = [graph["name"] for graph in self.planned["graphs"]]
        lamps = got["graphs"][names[0]]["transforms"]["/Game/Lamp/SM_Lamp"]
        lamps.reverse()
        lamps[0]["location"][2] += world.PLACE_TOLERANCE / 2.0
        lamps[1]["rotation"] = [-value for value in turned(lamps[1]["rotation"], (0.0, 0.0, 1.0),
                                                            world.ANGLE_TOLERANCE / 2.0)]
        ledge = got["graphs"][names[2]]["transforms"][CUBE][0]
        ledge["rotation"] = turned(ledge["rotation"], (1.0, 0.0, 0.0), 90.0)
        grapple = got["graphs"][names[2]]["transforms"][SPHERE][0]
        grapple["rotation"] = turned(grapple["rotation"], (0.0, 0.0, 1.0), 30.0)
        report = pcg.evaluate(got, self.planned)
        self.assertEqual(failed(report), [])

    def test_nothing_made_fails_everything(self) -> None:
        report = pcg.evaluate({"map": None, "errors": ["Unreal wrote nothing back"]}, self.planned)
        self.assertEqual(failed(report), [check["name"] for check in report["checks"]])


class BuildRunTest(unittest.TestCase):
    def test_build_refuses_before_unreal_starts(self) -> None:
        folder = scratch(self)
        good = points_file(folder)
        started = AssertionError("Unreal started")  # each refusal must come before any Unreal-side step
        with (mock.patch.object(gym, "_unload_critic", side_effect=started),
              mock.patch.object(ue, "make_project", side_effect=started),
              mock.patch.object(gym, "_build", side_effect=started),
              mock.patch.object(ue, "run_script", side_effect=started)):
            for kwargs, error, words in (({"points": good, "project": 5}, TypeError, "project"),
                                         ({"points": good, "out": 5}, TypeError, "out"),
                                         ({"points": good, "name": "a b"}, ValueError, "name"),
                                         ({}, ValueError, "layout, points or gameplay")):
                with self.subTest(words=words), self.assertRaisesRegex(error, words):
                    _ = pcg.build(**kwargs)  # pyright: ignore[reportArgumentType]

    def _run(self, folder: Path, planned: dict[str, Any], *, write: bool = True) -> tuple[
            dict[str, Any], list[dict[str, Any]]]:
        calls: list[dict[str, Any]] = []

        def fake_run(project: Path, script: Path, **kwargs: Any) -> ue.UERun:
            args = dict(kwargs["args"])
            spec = json.loads(Path(args["spec"]).read_text(encoding="utf-8"))
            content = Path(project).parent / "Content" / "PCG" / "District"
            calls.append({"project": project, "script": script, "holder": gpu.holder(), "spec": spec,
                          "left": sorted(path.name for path in content.glob("*")) if content.is_dir() else [],
                          **kwargs})
            if write:
                _ = Path(args["out"]).write_text(json.dumps(record(planned)), encoding="utf-8")
            _ = (folder / "editor.log").write_text("pcg log", encoding="utf-8")
            return ue.UERun(0 if write else 1, folder / "editor.log", [] if write else ["Python stopped"], [], 1.0)

        def fake_project(path: Path, *, plugins: tuple[str, ...] = ()) -> Path:
            self.assertEqual(plugins, ("BlenderAgentRuntime",))
            return Path(path) / "Project.uproject"

        with mock.patch.dict(os.environ, {"BLENDER_AGENT_LABELS": str(folder / "labels")}), \
                mock.patch.object(ue, "run_script", fake_run), mock.patch.object(ue, "make_project", fake_project), \
                mock.patch.object(gym, "_build", no_build), mock.patch.object(gym, "_unload_critic", no_critic), \
                mock.patch.object(ue, "_need_zen", lambda: None), \
                mock.patch.object(urllib.request.OpenerDirector, "open", no_network):
            found = pcg.build(layout=folder / "block_layout.json", points=folder / "scatter.json",
                              gameplay=folder / "level_gameplay.json",
                              assets=[folder / "assets" / name / "manifest.json" for name in ("House", "Lamp", "Shed")],
                              name="District", project=folder / "Project")
        return found, calls

    def test_build_makes_and_generates_under_the_gpu_lock(self) -> None:
        """``build`` runs ``pcg_ue.py`` once, with a renderer, holding the GPU, on the plan; it keeps
        the run's log and writes ``pcg.json`` in ``out`` (by default ``pcg/<name>`` beside the first
        file), and returns the verdict."""
        folder = scratch(self)
        planned = full_plan(folder)
        found, calls = self._run(folder, planned)
        self.assertEqual(len(calls), 1)
        call = calls[0]
        self.assertEqual((call["script"].name, call["render"], call["cvars"]), ("pcg_ue.py", True, gym.CVARS))
        self.assertEqual(cast(dict[str, Any], call["holder"])["owner"], "unreal")
        self.assertEqual(call["spec"], planned)
        self.assertIs(found["passed"], True, failed(found))
        out = folder / "pcg" / "District"
        self.assertEqual(found["path"], str(out / pcg.PCG_FILE))
        self.assertEqual(found["map"], "/Game/PCG/District/District")
        self.assertEqual(found["graphs"], {"layout": "/Game/PCG/District/PCG_District_Layout",
                                           "points": "/Game/PCG/District/PCG_District_Points",
                                           "gameplay": "/Game/PCG/District/PCG_District_Gameplay"})
        self.assertEqual(found["log"], str(out / "pcg.log"))
        self.assertEqual((out / "pcg.log").read_text(encoding="utf-8"), "pcg log")
        written = json.loads((out / pcg.PCG_FILE).read_text(encoding="utf-8"))
        self.assertEqual((written["format"], written["checks"]), (pcg.PCG_FORMAT, found["checks"]))
        self.assertEqual(written["readback"], record(planned))

    def test_build_deletes_the_earlier_level_and_graphs_first(self) -> None:
        """An earlier build's level and graphs are deleted as files before Unreal starts (Unreal's
        own delete leaves a level holding PCG volumes in place); other files there stay."""
        folder = scratch(self)
        planned = full_plan(folder)
        content = folder / "Project" / "Content" / "PCG" / "District"
        content.mkdir(parents=True)
        earlier = ["District.umap", "PCG_District_Layout.uasset", "PCG_District_Points.uasset",
                   "PCG_District_Gameplay.uasset"]
        for name in [*earlier, "Notes.uasset", "PCG_District_Other.uasset"]:
            _ = (content / name).write_bytes(b"earlier")
        _found, calls = self._run(folder, planned)
        self.assertEqual(calls[0]["left"], ["Notes.uasset", "PCG_District_Other.uasset"])

    def test_a_rerun_stopped_before_unreal_keeps_the_earlier_level_and_graphs(self) -> None:
        """A rerun that stops before Unreal starts (the plugin does not build, or the engine's own Zen
        is not running) deletes no earlier file and makes no ``out`` folder: the earlier build stays."""
        def plugin_fails(_project: Path) -> None:
            raise RuntimeError("the plugin did not build")

        def zen_down() -> None:
            raise RuntimeError("nothing listens on Zen port 8559")

        def zen_up() -> None:
            """Stands in for the engine's own Zen server running."""

        def project_at(path: Path, *, plugins: tuple[str, ...] = ()) -> Path:
            self.assertEqual(plugins, ("BlenderAgentRuntime",))
            return Path(path) / "Project.uproject"

        earlier = ["District.umap", "PCG_District_Gameplay.uasset", "PCG_District_Layout.uasset",
                   "PCG_District_Points.uasset"]
        cases: list[tuple[str, Callable[[Path], None], Callable[[], None]]] = [
            ("plugin did not build", plugin_fails, zen_up), ("Zen port", no_build, zen_down)]
        for words, plugin, zen in cases:
            with self.subTest(words=words):
                folder = scratch(self)
                _ = full_plan(folder)
                content = folder / "Project" / "Content" / "PCG" / "District"
                content.mkdir(parents=True)
                for name in earlier:
                    _ = (content / name).write_bytes(b"earlier")
                with mock.patch.dict(os.environ, {"BLENDER_AGENT_LABELS": str(folder / "labels")}), \
                        mock.patch.object(ue, "make_project", project_at), mock.patch.object(gym, "_build", plugin), \
                        mock.patch.object(gym, "_unload_critic", no_critic), \
                        mock.patch.object(ue, "find_editor", return_value=folder / "UnrealEditor"), \
                        mock.patch.object(ue, "_need_zen", zen), \
                        mock.patch.object(ue, "_run", side_effect=AssertionError("Unreal started")), \
                        mock.patch.object(urllib.request.OpenerDirector, "open", no_network), \
                        self.assertRaisesRegex(RuntimeError, words):
                    _ = pcg.build(layout=folder / "block_layout.json", points=folder / "scatter.json",
                                  gameplay=folder / "level_gameplay.json",
                                  assets=[folder / "assets" / name / "manifest.json" for name in ("House", "Lamp", "Shed")],
                                  name="District", project=folder / "Project")
                self.assertEqual(sorted(path.name for path in content.glob("*")), earlier)
                self.assertFalse((folder / "pcg").exists(), "a failed build made its out folder")

    def test_unreal_writing_nothing_fails(self) -> None:
        folder = scratch(self)
        planned = full_plan(folder)
        found, _calls = self._run(folder, planned, write=False)
        self.assertIs(found["passed"], False)
        self.assertEqual(failed(found), ["made", "graph.layout", "transforms.layout", "graph.points", "transforms.points",
                                         "graph.gameplay", "transforms.gameplay"])
        self.assertIn("Python stopped", str(found["checks"][0]["value"]))
        self.assertTrue((folder / "pcg" / "District" / pcg.PCG_FILE).is_file())


if __name__ == "__main__":
    unittest.main()
