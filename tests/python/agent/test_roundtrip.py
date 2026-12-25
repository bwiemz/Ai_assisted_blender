# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
The engine round-trip without Unreal: what an export's manifest (and the files beside it) says
Unreal should hold, against a readback as ``tools/agent/unreal/roundtrip_ue.py`` writes it
(fixture JSONs); and ``export.verify(..., unreal=True)`` merging a round-trip's mismatches.
"""

import ast
import copy
import json
import os
import shutil
import sys
import tempfile
import unittest
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar, cast, override
from unittest import mock

import bmesh
import bpy
from agent import export

UNREAL_TOOLS = Path(__file__).resolve().parents[3] / "tools" / "agent" / "unreal"
if str(UNREAL_TOOLS) not in sys.path:
    sys.path.insert(0, str(UNREAL_TOOLS))

import roundtrip  # beside ue.py, which it imports
import ue  # beside this file's roundtrip.py: run() calls Unreal through it

#: A static crate: two LOD levels, a convex hull, its own lightmap UVs and a socket.
STATIC: dict[str, Any] = {
    "format": "agent.export/1", "target": "UE5", "name": "Crate", "kind": "static", "blender": "5.3.0", "fps": 30.0,
    "units": {"per_meter": 100.0}, "axes": {"front": [0.0, 1.0, 0.0], "up": [0.0, 0.0, 1.0]},
    "files": [
        {"path": "SM_Crate.fbx", "role": "mesh", "nodes": ["Crate", "UCX_Crate_00", "SOCKET_Top"],
         "hulls": ["UCX_Crate_00"], "bones": None, "armature_node": None,
         "meshes": [{"node": "Crate", "object": "Crate", "triangles": 12,
                     "bounds": [[-50.0, -50.0, 0.0], [50.0, 50.0, 100.0]], "marker": [0.0, 50.0, 100.0]}]},
        {"path": "SM_Crate_LOD1.fbx", "role": "lod", "level": 1, "nodes": ["Crate_LOD1"], "bones": None,
         "armature_node": None,
         "meshes": [{"node": "Crate_LOD1", "object": "Crate_LOD1", "triangles": 6,
                     "bounds": [[-50.0, -50.0, 0.0], [50.0, 50.0, 100.0]], "marker": [0.0, 50.0, 100.0]}]},
    ],
    "lods": [{"level": 0, "ratio": 1.0, "screen_size": 1.0, "file": "SM_Crate.fbx", "morph_targets": []},
             {"level": 1, "ratio": 0.5, "screen_size": 0.4, "file": "SM_Crate_LOD1.fbx", "morph_targets": []}],
    "collision": [{"name": "UCX_Crate_00", "kind": "CONVEX", "of": "Crate"}],
    "sockets": [{"name": "Top", "node": "SOCKET_Top", "of": "Crate", "bone": "", "location": [0.0, 0.0, 100.0]}],
    "animations": [], "textures": {}, "issues": [], "script": "import_Crate.py",
    "lightmap": {"uv_index": 1, "resolution": 64},
}

#: What Unreal holds of it, as roundtrip_ue.py reads it back (positions a little off: floats).
STATIC_GOT: dict[str, Any] = {
    "format": "AGENT_ROUNDTRIP", "version": 1, "name": "Crate", "kind": "static",
    "mesh": "/Game/Crate/SM_Crate.SM_Crate",
    "lods": [{"level": 0, "triangles": 12, "bounds": [[-50.0, -50.0, 0.0], [50.0, 50.0, 100.0]], "morph_targets": [],
              "screen_size": 1.0},
             {"level": 1, "triangles": 6, "bounds": [[-50.0, -49.996, 0.004], [50.0, 50.0, 100.0]],
              "morph_targets": [], "screen_size": 0.4}],
    "bones": None,
    "sockets": [{"name": "Top", "bone": "", "location": [0.0, 0.003, 100.0]}],
    "materials": {"slots": [{"slot": "CrateWood", "material": "/Engine/EngineMaterials/WorldGridMaterial", "overlay": None}],
                  "instances": {}},
    "collision": {"BOX": 0, "SPHERE": 0, "CAPSULE": 0, "CONVEX": 1},
    "physics": None, "animations": {}, "lightmap": {"uv_index": 1, "resolution": 64, "generated": []},
    "springs": None, "render": None,
}

_INSTANCE = {"Rim": 0.3, "OutlineWidth": 0.2}
#: A skinned toon character: morph targets on both levels, a hair material of its own (cut by its
#: alpha), a bone socket, a slash with events, a ragdoll and springs.
SKELETAL: dict[str, Any] = {
    "format": "agent.export/1", "target": "UE5", "name": "Hero", "kind": "skeletal", "blender": "5.3.0", "fps": 30.0,
    "units": {"per_meter": 100.0}, "axes": {"front": [0.0, 1.0, 0.0], "up": [0.0, 0.0, 1.0]},
    "files": [
        {"path": "SK_Hero.fbx", "role": "mesh", "nodes": ["Armature", "Hero", "Hair"], "hulls": [],
         "bones": {"count": 3, "roots": ["pelvis"]}, "armature_node": "Armature",
         "meshes": [{"node": "Hero", "object": "Hero", "triangles": 96, "bounds": [[-20.0, -10.0, 0.0], [20.0, 10.0, 160.0]]},
                    {"node": "Hair", "object": "Hair", "triangles": 24, "bounds": [[-8.0, -8.0, 150.0], [8.0, 12.0, 180.0]]}]},
        {"path": "SK_Hero_LOD1.fbx", "role": "lod", "level": 1, "nodes": ["Armature", "Hero_LOD1", "Hair_LOD1"],
         "bones": {"count": 3, "roots": ["pelvis"]}, "armature_node": "Armature",
         "meshes": [{"node": "Hero_LOD1", "object": "Hero_LOD1", "triangles": 48,
                     "bounds": [[-20.0, -10.0, 0.0], [20.0, 10.0, 160.0]]},
                    {"node": "Hair_LOD1", "object": "Hair_LOD1", "triangles": 12,
                     "bounds": [[-8.0, -8.0, 150.0], [8.0, 12.0, 180.0]]}]},
        {"path": "A_Slash.fbx", "role": "animation", "action": "Slash", "frames": 25, "nodes": ["Armature"],
         "meshes": [], "bones": {"count": 3, "roots": ["pelvis"]}, "armature_node": "Armature"},
    ],
    "lods": [{"level": 0, "ratio": 1.0, "screen_size": 1.0, "file": "SK_Hero.fbx", "morph_targets": ["Smile"]},
             {"level": 1, "ratio": 0.5, "screen_size": 0.3, "file": "SK_Hero_LOD1.fbx", "morph_targets": ["Smile"]}],
    "collision": [],
    "sockets": [{"name": "Grip", "node": "SOCKET_Grip", "of": "", "bone": "pelvis", "location": [0.0, 5.0, 10.0]}],
    "animations": [{"action": "Slash", "file": "A_Slash.fbx", "frames": 25, "start": 1, "end": 25,
                    "events": "Hero@Slash.events.json"}],
    "textures": {"BC": "T_Hero_BC.png"}, "issues": [], "script": "import_Hero.py", "toon": "Hero.toon.json",
    "physics": "Hero.physics.json", "springs": "Hero.springs.json", "cloth": "Hero.cloth.json",
}
TOON: dict[str, Any] = {
    "scalars": dict(_INSTANCE), "vectors": {"ShadowTint": [0.5, 0.5, 0.6, 1.0], "OutlineColor": [0.0, 0.0, 0.0, 1.0]},
    "flags": {"AlphaFromAttribute": False, "AlphaFromBaseColor": False},
    "textures": {"BaseColor": {"file": "T_Hero_BC.png", "srgb": True}},
    "materials": {"Hair.001": {"instance": "MI_Hero_Hair", "scalars": {**_INSTANCE, "AlphaUV": 1.0},
                               "vectors": {"ShadowTint": [0.2, 0.3, 0.6, 1.0], "OutlineColor": [1.0, 0.0, 0.0, 1.0]},
                               "flags": {"AlphaFromAttribute": True, "AlphaFromBaseColor": False},
                               "textures": {"BaseColor": {"file": "T_Hero_BC.png", "srgb": True}}}},
}
EVENTS: dict[str, Any] = {"format": "AGENT_EVENTS", "notifies": [{"name": "ev:sfx", "time": 0.3, "frame": 10}],
                          "windows": [{"name": "cancel:Slash", "time": 0.4, "duration": 0.27}]}
_UP = {"x": [1.0, 0.0, 0.0], "y": [0.0, 0.0, 1.0], "z": [0.0, 1.0, 0.0]}
#: A ragdoll of every shape and joint kind but LOCKED (``agent.rig.export_physics``' format).
PHYSICS: dict[str, Any] = {
    "format": "agent.physics", "version": 1, "target": "UE5",
    "bodies": [{"bone": "pelvis", "shape": "CAPSULE", "center": [0.0, 0.0, 95.0], "axes": _UP, "radius": 12.0,
                "length": 20.0, "mass": 10.0},
               {"bone": "spine", "shape": "CAPSULE", "center": [0.0, 0.0, 125.0], "axes": _UP, "radius": 10.0,
                "length": 15.0, "mass": 8.0},
               {"bone": "hair", "shape": "BOX", "center": [0.0, -5.0, 160.0],
                "axes": {"x": [1.0, 0.0, 0.0], "y": [0.0, -0.6, 0.8], "z": [0.0, 0.8, 0.6]}, "radius": 3.0,
                "length": 10.0, "mass": 0.5}],
    "joints": [{"bone": "spine", "parent": "pelvis", "kind": "CONE", "swing1": 30.0, "swing2": 20.0, "twist": 10.0,
                "position": [0.0, 0.0, 110.0], "twist_axis": [0.0, 0.0, 1.0], "swing1_axis": [-1.0, 0.0, 0.0],
                "swing2_axis": [0.0, 1.0, 0.0]},
               {"bone": "hair", "parent": "spine", "kind": "HINGE", "swing1": 90.0, "swing2": 0.0, "twist": 0.0,
                "position": [0.0, 0.0, 150.0], "twist_axis": [0.0, -0.6, 0.8], "swing1_axis": [1.0, 0.0, 0.0],
                "swing2_axis": [0.0, -0.8, -0.6]}]}
SPRINGS: dict[str, Any] = {"format": "AGENT_UE", "version": 1,
                           "springs": [{"name": "Hair", "bones": ["spine", "hair"], "stiffness": 1.5, "drag": 0.4,
                                        "gravity_power": 0.0, "gravity_dir": [0.0, 0.0, -1.0], "hit_radius": 2.0}],
                           "colliders": [{"bone": "pelvis", "radius": 10.0, "head": [0.0, 0.0, 90.0],
                                          "tail": [0.0, 0.0, 110.0]}]}

#: A skirt on the Skin slot (``agent.rig.export_cloth``'s format): its top row pinned.
CLOTH: dict[str, Any] = {"format": "agent.cloth", "version": 1, "target": "UE5",
                         "cloths": [{"material": "Skin", "preset": "skirt", "lod": 0,
                                     "points": [[0.0, 0.0, 100.0], [10.0, 0.0, 100.0], [0.0, 0.0, 90.0],
                                                [10.0, 0.0, 90.0]],
                                     "max_distance": [0.0, 0.0, 5.0, 7.5], "backstop": [0.0, 0.0, 5.0, 7.5]}]}

#: ``changed``'s value for an item taken out.
DROP = object()


def changed(data: dict[str, Any], where: tuple[str | int, ...], value: object) -> dict[str, Any]:
    """A deep copy of ``data`` with the item at ``where`` set to ``value`` (taken out for ``DROP``)."""
    out = copy.deepcopy(data)
    holder: Any = out
    for step in where[:-1]:
        holder = holder[step]
    if value is DROP:
        del holder[where[-1]]
    else:
        holder[where[-1]] = value
    return out


_GAME = "/Game/Hero/"


def _held(name: str, scalars: dict[str, float], vectors: dict[str, list[float]], flags: dict[str, bool],
          masked: bool) -> dict[str, Any]:
    """A material instance as roundtrip_ue.py reads it back."""
    return {"parent": "/Game/BlenderAgent/M_AgentToon.M_AgentToon", "path": f"{_GAME}{name}.{name}",
            "scalars": scalars, "vectors": vectors, "flags": flags,
            "textures": {"BaseColor": f"{_GAME}T_Hero_BC.T_Hero_BC"}, "masked": masked}


SKELETAL_GOT: dict[str, Any] = {
    "format": "AGENT_ROUNDTRIP", "version": 1, "name": "Hero", "kind": "skeletal",
    "mesh": f"{_GAME}SK_Hero.SK_Hero",
    "lods": [{"level": 0, "triangles": 120, "bounds": [[-20.0, -10.0, 0.0], [20.0, 12.0, 180.0]],
              "morph_targets": ["Smile"], "screen_size": 1.0},
             {"level": 1, "triangles": 60, "bounds": [[-20.0, -10.0, 0.0], [20.0, 12.0, 180.0]],
              "morph_targets": ["Smile"], "screen_size": 0.3}],
    "bones": {"count": 3, "roots": ["pelvis"], "names": ["pelvis", "spine", "hair"],
              "parents": {"pelvis": None, "spine": "pelvis", "hair": "spine"}},
    "sockets": [{"name": "Grip", "bone": "pelvis", "location": [0.0, 5.0, 10.0]}],
    "materials": {
        "slots": [{"slot": "Skin", "material": f"{_GAME}MI_Hero.MI_Hero", "overlay": f"{_GAME}MI_Hero_Outline.MI_Hero_Outline"},
                  {"slot": "Hair_001", "material": f"{_GAME}MI_Hero_Hair.MI_Hero_Hair",
                   "overlay": f"{_GAME}MI_Hero_Hair_Outline.MI_Hero_Hair_Outline"}],
        "instances": {
            "MI_Hero": _held("MI_Hero", dict(_INSTANCE), {"ShadowTint": [0.5, 0.5, 0.6, 1.0], "OutlineColor": [0.0, 0.0, 0.0, 1.0]},
                             {"AlphaFromAttribute": False, "AlphaFromBaseColor": False}, False),
            "MI_Hero_Hair": _held("MI_Hero_Hair", {**_INSTANCE, "AlphaUV": 1.0},
                                  {"ShadowTint": [0.2, 0.3, 0.6, 1.0], "OutlineColor": [1.0, 0.0, 0.0, 1.0]},
                                  {"AlphaFromAttribute": True, "AlphaFromBaseColor": False}, True)}},
    "collision": None,
    "physics": {
        "asset": f"{_GAME}SK_Hero_PhysicsAsset.SK_Hero_PhysicsAsset",
        "bodies": [{"bone": "pelvis", "shapes": {"BOX": 0, "SPHERE": 0, "CAPSULE": 1, "CONVEX": 0}, "mass": 10.0,
                    "elements": [{"shape": "CAPSULE", "radius": 12.0, "length": 20.0, "size": [0.0, 0.0, 0.0],
                                  "center": [0.0, 0.0, 95.0], "axis": [0.0, 0.0, 1.0]}]},
                   {"bone": "spine", "shapes": {"BOX": 0, "SPHERE": 0, "CAPSULE": 1, "CONVEX": 0}, "mass": 8.0,
                    "elements": [{"shape": "CAPSULE", "radius": 10.0, "length": 15.0, "size": [0.0, 0.0, 0.0],
                                  # A capsule's axis either way along it (a float off).
                                  "center": [0.0, 0.0, 125.0001], "axis": [0.0, 0.0, -1.0]}]},
                   {"bone": "hair", "shapes": {"BOX": 1, "SPHERE": 0, "CAPSULE": 0, "CONVEX": 0}, "mass": 0.5,
                    "elements": [{"shape": "BOX", "radius": 3.0, "length": 10.0, "size": [6.0, 6.0, 16.0],
                                  "center": [0.0, -5.0, 160.0], "axis": [0.0, -0.6, 0.8]}]}],
        # Unreal's limits are symmetric: the hinge from 0 to 90 degrees is 45 either way of a parent
        # frame turned 45 degrees about its swing 1 axis (offset: twist, swing 2, swing 1).
        "joints": [{"bone": "spine", "parent": "pelvis",
                    "motions": {"swing1": "LIMITED", "swing2": "LIMITED", "twist": "LIMITED"},
                    "limits": {"swing1": 30.0, "swing2": 20.0, "twist": 10.0}, "offset": [0.0, 0.0, 0.0],
                    "position": [0.0, 0.0, 110.0], "parent_position": [0.0, 0.0, 110.0],
                    "twist_axis": [0.0, 0.0, 1.0], "swing1_axis": [-1.0, 0.0, 0.0]},
                   {"bone": "hair", "parent": "spine",
                    "motions": {"swing1": "LIMITED", "swing2": "LOCKED", "twist": "LOCKED"},
                    "limits": {"swing1": 45.0, "swing2": 0.0, "twist": 0.0}, "offset": [0.0, 0.0, 45.0],
                    "position": [0.0, 0.0, 150.0], "parent_position": [0.0, 0.0, 150.0],
                    "twist_axis": [0.0, -0.6, 0.8], "swing1_axis": [1.0, 0.0, 0.0]}]},
    "animations": {"Slash": {"path": f"{_GAME}Animations/A_Slash", "keys": 25, "root_motion": False, "size": 1.0,
                             "notifies": [{"class": "AnimNotify_PlayMontageNotify", "name": "ev:sfx", "time": 0.3,
                                           "duration": 0.0},
                                          {"class": "AnimNotify_PlayMontageNotifyWindow", "name": "cancel:Slash",
                                           "time": 0.4001, "duration": 0.27}]}},
    "lightmap": None,
    "springs": {"asset": f"{_GAME}DA_Hero_Springs.DA_Hero_Springs",
                "springs": [{"name": "Hair", "bones": ["spine", "hair"], "stiffness": 1.5, "drag": 0.4,
                             "gravity_power": 0.0, "gravity_dir": [0.0, 0.0, -1.0], "hit_radius": 2.0}],
                "colliders": [{"bone": "pelvis", "radius": 10.0, "head": [0.0, 0.0, 90.0], "tail": [0.0, 0.0, 110.0]}]},
    "cloth": [{"name": "Skin_Cloth_0", "lod": 0, "section": 0, "material": "Skin",
               "vertices": [[10.0, 0.0, 90.0001], [0.0, 0.0, 100.0], [10.0, 0.0, 100.0], [0.0, 0.0, 90.0]],
               "max_distance": [7.5, 0.0, 0.0, 5.0], "backstop_distance": [0.0, 0.0, 0.0, 0.0],
               "backstop_radius": [7.5, 0.0, 0.0, 5.0], "edge_stiffness": 1.0, "bending_stiffness": 0.5,
               "damping": 0.01, "gravity_scale": 1.0}],
    "post_process": {"blueprint": f"{_GAME}ABP_Hero_Post.ABP_Hero_Post_C", "animation": f"{_GAME}Animations/A_Slash",
                     "motion": {"pelvis": 0.0, "spine": 0.0, "hair": 2.5}},
    "render": None,
}


def fields(result: dict[str, Any]) -> list[str]:
    return [str(m["field"]) for m in result["mismatches"]]


class RoundtripCompareTest(unittest.TestCase):
    folder: ClassVar[Path]

    @override
    def setUp(self) -> None:
        type(self).folder = Path(tempfile.mkdtemp(prefix="agent_roundtrip_")).resolve()  # macOS: a link

    @override
    def tearDown(self) -> None:
        shutil.rmtree(self.folder, ignore_errors=True)

    def write(self, name: str, data: dict[str, Any]) -> Path:
        path = self.folder / name
        _ = path.write_text(json.dumps(data), encoding="utf-8")
        return path

    def skeletal(self) -> Path:
        for name, data in (("Hero.toon.json", TOON), ("Hero@Slash.events.json", EVENTS),
                           ("Hero.physics.json", PHYSICS), ("Hero.springs.json", SPRINGS), ("Hero.cloth.json", CLOTH)):
            _ = self.write(name, data)
        return self.write("manifest.json", SKELETAL)

    def test_roundtrip_compare(self) -> None:
        manifest = self.write("manifest.json", STATIC)
        expected = roundtrip.expected(str(manifest))
        result = roundtrip.compare(expected, copy.deepcopy(STATIC_GOT))
        self.assertEqual(result["mismatches"], [])
        self.assertTrue(result["passed"])
        changed = copy.deepcopy(STATIC_GOT)
        changed["lods"][1]["triangles"] = 5
        result = roundtrip.compare(expected, changed)
        self.assertFalse(result["passed"])
        self.assertEqual(result["mismatches"], [{"field": "lods[1].triangles", "expected": 6, "got": 5}])

    def test_static_differences(self) -> None:
        # Each field the static readback holds is compared: moved, lost and generated things are named.
        expected = roundtrip.expected(str(self.write("manifest.json", STATIC)))
        cases: list[tuple[str, list[str]]] = [
            ("lods.1.bounds.1.2:101.0", ["lods[1].bounds"]),
            ("lods.1.screen_size:0.5", ["lods[1].screen_size"]),
            ("sockets.0.location.2:99.0", ["sockets.Top.location"]),
            ("collision.CONVEX:0", ["collision.CONVEX"]),
            ("collision.BOX:2", ["collision.BOX"]),
            ("lightmap.uv_index:2", ["lightmap.uv_index"]),
            ("lightmap.generated:[1]", ["lightmap.generated"]),
            ("kind:\"skeletal\"", ["kind"]),
        ]
        for change, want in cases:
            with self.subTest(change=change):
                got = copy.deepcopy(STATIC_GOT)
                where, value = change.split(":", 1)
                *path, last = where.split(".")
                target = cast(Any, got)
                for key in path:
                    target = cast(Any, target[int(key)] if isinstance(target, list) else target[key])
                if isinstance(target, list):
                    target[int(last)] = json.loads(value)
                else:
                    target[last] = json.loads(value)
                self.assertEqual(fields(roundtrip.compare(expected, got)), want)
        lost = copy.deepcopy(STATIC_GOT)
        del lost["lods"][1]
        self.assertEqual(fields(roundtrip.compare(expected, lost)), ["lods"])
        unnamed = copy.deepcopy(STATIC_GOT)
        unnamed["sockets"] = []
        self.assertEqual(fields(roundtrip.compare(expected, unnamed)), ["sockets.Top"])
        twice = copy.deepcopy(STATIC_GOT)  # a re-import that added the socket again
        twice["sockets"].append(copy.deepcopy(twice["sockets"][0]))
        self.assertEqual(fields(roundtrip.compare(expected, twice)), ["sockets.Top"])
        other = copy.deepcopy(STATIC_GOT)
        other["sockets"].append({"name": "Stray", "bone": "", "location": [0.0, 0.0, 0.0]})
        self.assertEqual(fields(roundtrip.compare(expected, other)), ["sockets.Stray"])

    def test_skeletal_compare(self) -> None:
        # A toon character: equal passes.
        expected = roundtrip.expected(str(self.skeletal()))
        result = roundtrip.compare(expected, copy.deepcopy(SKELETAL_GOT))
        self.assertEqual((result["mismatches"], result["notes"]), ([], []))
        changes: dict[str, Callable[[dict[str, Any]], object]] = {
            "springs.Hair.stiffness": lambda g: g["springs"]["springs"][0].update(stiffness=2.0),
            "springs.colliders": lambda g: g["springs"]["colliders"][0].update(radius=12.0),
            "springs": lambda g: g.update(springs=None),
            "materials.Hair_001.overlay": lambda g: g["materials"]["slots"][1].update(overlay=f"{_GAME}MI_Hero_Outline.MI_Hero_Outline"),
            "materials.Skin": lambda g: g["materials"]["slots"][0].update(material=f"{_GAME}MI_Hero_Hair.MI_Hero_Hair"),
            "materials.MI_Hero_Hair.masked": lambda g: g["materials"]["instances"]["MI_Hero_Hair"].update(masked=False),
            "materials.MI_Hero.Rim": lambda g: g["materials"]["instances"]["MI_Hero"]["scalars"].update(Rim=0.5),
            "materials.MI_Hero.BaseColor": lambda g: g["materials"]["instances"]["MI_Hero"]["textures"].update(BaseColor=None),
            "animations.Slash.notifies": lambda g: g["animations"]["Slash"]["notifies"].pop(),
            "animations.Slash.keys": lambda g: g["animations"]["Slash"].update(keys=24),
            # Unreal playing it at 1/100 of the skeleton's size (the import's offset missing).
            "animations.Slash.size": lambda g: g["animations"]["Slash"].update(size=0.01),
            "lods[1].morph_targets": lambda g: g["lods"][1].update(morph_targets=[]),
            "bones.count": lambda g: g["bones"].update(count=4),
            "sockets.Grip.bone": lambda g: g["sockets"][0].update(bone="spine"),
            "physics.asset": lambda g: g["physics"].update(asset=None),
            "physics.bones": lambda g: g["bones"].update(names=["spine", "hair"]),
            # G64: the clothing bound to the file's slot, each vertex with its nearest point's values.
            "cloth.Skin": lambda g: g.update(cloth=[]),
            "cloth.Skin.max_distance": lambda g: g["cloth"][0]["max_distance"].__setitem__(0, 7.6),
            "cloth.Skin.backstop": lambda g: g["cloth"][0]["backstop_distance"].__setitem__(3, 1.0),
            "cloth.Skin.vertices": lambda g: g["cloth"][0]["vertices"][1].__setitem__(1, 1.0),
            "cloth.Skin.damping": lambda g: g["cloth"][0].update(damping=0.03),
            "cloth.Cape": lambda g: g["cloth"].append({**g["cloth"][0], "name": "Cape_Cloth_1", "material": "Cape"}),
            "post_process.blueprint": lambda g: g["post_process"].update(blueprint=None),
            # The play moved a bone no spring moves: the blueprint changed the pose it was given.
            "post_process.pose": lambda g: g["post_process"]["motion"].update(pelvis=3.0),
        }
        for field, change in changes.items():
            with self.subTest(field=field):
                got = copy.deepcopy(SKELETAL_GOT)
                change(got)
                self.assertIn(field, fields(roundtrip.compare(expected, got)))

    def test_post_process_named_after_the_mesh(self) -> None:
        """The plugin names the post-process Anim Blueprint after the mesh (ABP_<mesh>_Post, its
        SK_ taken off), and the mesh after its file: a manifest renamed after the export (the
        cloth case's LyraCloth, its files still SK_Lyra) expects the mesh's name, not its own."""
        path = self.skeletal()
        renamed = {**json.loads(path.read_text(encoding="utf-8")), "name": "HeroCloth"}
        _ = path.write_text(json.dumps(renamed), encoding="utf-8")
        expected = roundtrip.expected(str(path))
        self.assertEqual(expected["post_process"]["blueprint"], "ABP_Hero_Post")
        self.assertEqual(expected["springs"]["asset"], "DA_HeroCloth_Springs")
        got = copy.deepcopy(SKELETAL_GOT)
        self.assertNotIn("post_process.blueprint", fields(roundtrip.compare(expected, got)))

    def test_cloth_and_post_process_compare(self) -> None:
        """G64: a clothing asset bound at the file's LOD is the slot's; one bound elsewhere, or with
        masks of the wrong length, is a mismatch; a play in which no spring's tip moved is a note."""
        expected = roundtrip.expected(str(self.skeletal()))
        self.assertEqual(expected["cloth"][0]["settings"],
                         {"edge_stiffness": 1.0, "bending_stiffness": 0.5, "damping": 0.01, "gravity_scale": 1.0})
        self.assertEqual(expected["post_process"], {"blueprint": "ABP_Hero_Post", "tips": ["hair"], "chain_roots": ["spine"]})
        elsewhere = copy.deepcopy(SKELETAL_GOT)
        elsewhere["cloth"][0]["lod"] = 1
        self.assertEqual(fields(roundtrip.compare(expected, elsewhere)), ["cloth.Skin"])
        unbound = copy.deepcopy(SKELETAL_GOT)
        unbound["cloth"].append({**unbound["cloth"][0], "name": "Old", "lod": -1, "section": -1, "material": None})
        self.assertEqual(fields(roundtrip.compare(expected, unbound)), ["cloth.Old"])
        short = copy.deepcopy(SKELETAL_GOT)
        short["cloth"][0]["backstop_radius"].pop()
        self.assertEqual(fields(roundtrip.compare(expected, short)), ["cloth.Skin.masks"])
        # Only bones below a spring chain's first bone may move in the play (a bead on the hair
        # too); any other that moved means the blueprint did not pass on the pose it was given.
        bead = copy.deepcopy(SKELETAL_GOT)
        bead["bones"]["parents"]["bead"] = "hair"
        bead["post_process"]["motion"]["bead"] = 2.0
        self.assertEqual(roundtrip.compare(expected, bead)["mismatches"], [])
        for bone in ("pelvis", "spine"):
            with self.subTest(moved=bone):
                moved = copy.deepcopy(SKELETAL_GOT)
                moved["post_process"]["motion"][bone] = 3.0
                result = roundtrip.compare(expected, moved)
                self.assertEqual(fields(result), ["post_process.pose"])
                self.assertEqual(result["mismatches"][0]["got"], {bone: 3.0})
        still = copy.deepcopy(SKELETAL_GOT)
        still["post_process"]["motion"]["hair"] = 0.0
        result = roundtrip.compare(expected, still)
        self.assertEqual(result["mismatches"], [])
        self.assertEqual([n["note"] for n in result["notes"]], ["post_process.motion"])
        # No cloth file, no springs: neither is compared.
        bare = {key: value for key, value in SKELETAL.items() if key not in ("cloth", "springs")}
        plain = roundtrip.expected(str(self.write("manifest.json", bare)))
        self.assertEqual((plain["cloth"], plain["post_process"]), (None, None))

    def test_physics_compare(self) -> None:
        """The ragdoll as the plugin builds it (G63): the bodies and joints exactly, each body's size
        and place within PHYSICS_PLACE_TOLERANCE cm, its axis and each joint's axes and limits within
        PHYSICS_ANGLE_TOLERANCE degrees. Bodies Unreal made are mismatches, no longer notes."""
        expected = roundtrip.expected(str(self.skeletal()))

        def body(got: dict[str, Any], bone: str) -> dict[str, Any]:
            return next(b for b in got["physics"]["bodies"] if b["bone"] == bone)

        def joint(got: dict[str, Any], bone: str) -> dict[str, Any]:
            return next(j for j in got["physics"]["joints"] if j["bone"] == bone)

        def element(got: dict[str, Any], bone: str) -> dict[str, Any]:
            return body(got, bone)["elements"][0]

        stray: dict[str, Any] = {"bone": "neck", "shapes": {"BOX": 0, "SPHERE": 1, "CAPSULE": 0, "CONVEX": 0},
                                 "mass": None, "elements": []}
        changes: dict[str, tuple[list[str], Callable[[dict[str, Any]], object]]] = {
            "a body Unreal made": (["physics.bodies"], lambda g: g["physics"]["bodies"].append(stray)),
            "a body lost": (["physics.bodies"], lambda g: g["physics"]["bodies"].pop()),
            "a sphere left beside the capsule": (["physics.bodies.pelvis.shape"],
                                                 lambda g: body(g, "pelvis")["shapes"].update(SPHERE=1)),
            "radius off 0.2 cm": (["physics.bodies.pelvis.radius"], lambda g: element(g, "pelvis").update(radius=12.2)),
            "radius off 0.05 cm": ([], lambda g: element(g, "pelvis").update(radius=12.05)),
            "length off 0.2 cm": (["physics.bodies.pelvis.length"], lambda g: element(g, "pelvis").update(length=19.8)),
            "centre off 0.2 cm": (["physics.bodies.pelvis.center"],
                                  lambda g: element(g, "pelvis").update(center=[0.0, 0.2, 95.0])),
            "axis off a degree": (["physics.bodies.pelvis.axis"],
                                  lambda g: element(g, "pelvis").update(axis=[0.0174524, 0.0, 0.9998477])),
            "mass off": (["physics.bodies.pelvis.mass"], lambda g: body(g, "pelvis").update(mass=10.5)),
            "mass not set": (["physics.bodies.pelvis.mass"], lambda g: body(g, "pelvis").update(mass=None)),
            "a box not square": (["physics.bodies.hair.size"], lambda g: element(g, "hair").update(size=[6.0, 8.0, 16.0])),
            "a joint lost": (["physics.joints"], lambda g: g["physics"]["joints"].pop()),
            "a joint to another parent": (["physics.joints"], lambda g: joint(g, "hair").update(parent="pelvis")),
            "a free swing": (["physics.joints.spine.motions", "physics.joints.spine.limits"],
                             lambda g: joint(g, "spine")["motions"].update(swing1="FREE")),
            "a cone limit off a degree": (["physics.joints.spine.limits"],
                                          lambda g: joint(g, "spine")["limits"].update(swing1=31.0)),
            "a cone limit off 0.3 degrees": ([], lambda g: joint(g, "spine")["limits"].update(twist=10.3)),
            "a hinge bending both ways": (["physics.joints.hair.limits"], lambda g: joint(g, "hair").update(offset=[0.0, 0.0, 0.0])),
            "a hinge bending backwards": (["physics.joints.hair.limits"],
                                          lambda g: joint(g, "hair").update(offset=[0.0, 0.0, -45.0])),
            "a hinge's parent frame moved": (["physics.joints.hair.position"],
                                             lambda g: joint(g, "hair").update(parent_position=[0.0, 0.0, 150.5])),
            "a swing axis flipped": (["physics.joints.spine.axes"],
                                     lambda g: joint(g, "spine").update(swing1_axis=[1.0, 0.0, 0.0])),
        }
        for name, (want, change) in changes.items():
            with self.subTest(change=name):
                got = copy.deepcopy(SKELETAL_GOT)
                _ = change(got)
                self.assertEqual(fields(roundtrip.compare(expected, got)), want)

    def test_physics_kinds(self) -> None:
        """Each joint kind's motions in Unreal: a LOCKED joint locks every angle, a CONE's zero
        limit locks its angle."""
        physics = copy.deepcopy(PHYSICS)
        physics["joints"][0].update(kind="LOCKED")
        physics["joints"][1].update(kind="CONE", swing1=40.0, swing2=0.0, twist=25.0)
        _ = self.skeletal()
        _ = self.write("Hero.physics.json", physics)
        expected = roundtrip.expected(str(self.folder / "manifest.json"))
        got = copy.deepcopy(SKELETAL_GOT)
        locked = {"swing1": "LOCKED", "swing2": "LOCKED", "twist": "LOCKED"}
        got["physics"]["joints"][0].update(motions=dict(locked), limits={"swing1": 0.0, "swing2": 0.0, "twist": 0.0})
        got["physics"]["joints"][1].update(motions={"swing1": "LIMITED", "swing2": "LOCKED", "twist": "LIMITED"},
                                           limits={"swing1": 40.0, "swing2": 0.0, "twist": 25.0}, offset=[0.0, 0.0, 0.0])
        self.assertEqual(fields(roundtrip.compare(expected, got)), [])
        got["physics"]["joints"][1]["motions"].update(swing2="LIMITED")
        self.assertEqual(fields(roundtrip.compare(expected, got)), ["physics.joints.hair.motions"])

    def test_physics_file_refused(self) -> None:
        """A ragdoll file the export would never write is a malformed export, not a mismatch."""
        for change in ({"shape": "SPHERE"}, {"center": [0.0, 1.0]}, {"axes": {"x": [1.0, 0.0, 0.0]}}):
            with self.subTest(change=change):
                physics = copy.deepcopy(PHYSICS)
                physics["bodies"][0].update(change)
                _ = self.skeletal()
                _ = self.write("Hero.physics.json", physics)
                with self.assertRaises(ValueError):
                    _ = roundtrip.expected(str(self.folder / "manifest.json"))
        physics = copy.deepcopy(PHYSICS)
        physics["joints"][0].update(kind="BALL")
        _ = self.write("Hero.physics.json", physics)
        with self.assertRaises(ValueError):
            _ = roundtrip.expected(str(self.folder / "manifest.json"))

    def test_read_physics(self) -> None:
        """roundtrip_ue.py reads the ragdoll through the plugin's get_ragdoll: each body's shape
        counts, mass (None when not set) and shapes; each joint's bones, motions, limits, offset,
        places and axes, in component space at rest."""
        text = (UNREAL_TOOLS / "roundtrip_ue.py").read_text(encoding="utf-8")
        names = ("read_physics", "_shapes", "_vector", "_element", "_joint")
        kept: list[ast.stmt] = [node for node in ast.parse(text).body
                                if isinstance(node, ast.FunctionDef) and node.name in names]
        self.assertEqual(sorted(cast(ast.FunctionDef, n).name for n in kept), sorted(names))

        class Struct:
            values: dict[str, object]

            def __init__(self, **values: object) -> None:
                self.values = values

            def get_editor_property(self, name: str) -> object:
                return self.values[name]

        def vector(x: float, y: float, z: float) -> SimpleNamespace:
            return SimpleNamespace(x=x, y=y, z=z)

        counts = Struct(boxes=0, spheres=0, capsules=1, convexes=0)
        capsule = Struct(shape="CAPSULE", radius=12.0, length=20.0, size=vector(0.0, 0.0, 0.0),
                         center=vector(0.0, 0.0, 95.0), axis=vector(0.0, 0.0, 1.0))
        hinge = Struct(bone="hair", parent="spine", swing1_motion="LIMITED", swing2_motion="LOCKED",
                       twist_motion="LOCKED", swing1_limit=45.0, swing2_limit=0.0, twist_limit=0.0,
                       offset=vector(0.0, 0.0, 45.0), position=vector(0.0, 0.0, 150.0),
                       parent_position=vector(0.0, 0.0, 150.0), twist_axis=vector(0.0, -0.6, 0.8),
                       swing1_axis=vector(1.0, 0.0, 0.0))
        ragdoll = Struct(bodies=[Struct(bone="pelvis", mass=10.0, elements=[capsule]),
                                 Struct(bone="neck", mass=-1.0, elements=[])],
                         joints=[hinge])
        asked: list[object] = []

        class Library:
            @staticmethod
            def get_bodies(asset: object) -> list[Struct]:
                asked.append(asset)
                return [Struct(bone="pelvis", shapes=counts), Struct(bone="neck", shapes=counts)]

            @staticmethod
            def get_ragdoll(mesh: object) -> Struct:
                asked.append(mesh)
                return ragdoll

        asset = SimpleNamespace(get_path_name=lambda: "/Game/Hero/SK_Hero_PhysicsAsset.SK_Hero_PhysicsAsset")
        scope: dict[str, Any] = {"_readback": lambda: Library}
        exec(compile(ast.Module(body=kept, type_ignores=[]), "roundtrip_ue.py", "exec"), scope)  # noqa: S102
        mesh = Struct(physics_asset=asset)
        read = cast(dict[str, Any], scope["read_physics"](mesh))
        self.assertEqual(asked, [mesh, asset])
        self.assertEqual(read["asset"], "/Game/Hero/SK_Hero_PhysicsAsset.SK_Hero_PhysicsAsset")
        self.assertEqual(read["bodies"][0], {
            "bone": "pelvis", "shapes": {"BOX": 0, "SPHERE": 0, "CAPSULE": 1, "CONVEX": 0}, "mass": 10.0,
            "elements": [{"shape": "CAPSULE", "radius": 12.0, "length": 20.0, "size": [0.0, 0.0, 0.0],
                          "center": [0.0, 0.0, 95.0], "axis": [0.0, 0.0, 1.0]}]})
        self.assertEqual((read["bodies"][1]["mass"], read["bodies"][1]["elements"]), (None, []))
        self.assertEqual(read["joints"], [SKELETAL_GOT["physics"]["joints"][1]])
        self.assertEqual(scope["read_physics"](Struct(physics_asset=None)), {"asset": None, "bodies": [], "joints": []})

    def test_read_cloth_and_post_process(self) -> None:
        """roundtrip_ue.py reads each bone's parent (None at a root) with the bones, the clothing
        through the plugin's get_cloth (an unbound asset's slot
        None), and the post-process Anim Blueprint's play through play_post_process, on the first
        animation the import made (the reference pose without one)."""
        text = (UNREAL_TOOLS / "roundtrip_ue.py").read_text(encoding="utf-8")
        names = ("read_bones", "read_cloth", "read_post_process", "_vector")
        kept: list[ast.stmt] = [node for node in ast.parse(text).body
                                if isinstance(node, ast.FunctionDef) and node.name in names]
        self.assertEqual(sorted(cast(ast.FunctionDef, n).name for n in kept), sorted(names))

        class Struct:
            values: dict[str, object]

            def __init__(self, **values: object) -> None:
                self.values = values

            def get_editor_property(self, name: str) -> object:
                return self.values[name]

        settings = {"edge_stiffness": 1.0, "bending_stiffness": 0.5, "damping": 0.01, "gravity_scale": 1.0}
        bound = Struct(name="Skin_Cloth_0", lod=0, section=0, material="Skin",
                       vertices=[SimpleNamespace(x=10.0, y=0.0, z=90.0)], max_distance=[7.5],
                       backstop_distance=[0.0], backstop_radius=[7.5], **settings)
        loose = Struct(name="Old", lod=-1, section=-1, material="None", vertices=[], max_distance=[],
                       backstop_distance=[], backstop_radius=[], edge_stiffness=-1.0, bending_stiffness=-1.0,
                       damping=-1.0, gravity_scale=-1.0)
        asked: list[object] = []

        class Library:
            @staticmethod
            def get_cloth(mesh: object) -> list[Struct]:
                asked.append(mesh)
                return [bound, loose]

            @staticmethod
            def get_bones(_mesh: object) -> list[Struct]:
                return [Struct(name="pelvis", parent="None"), Struct(name="spine", parent="pelvis"),
                        Struct(name="hair", parent="spine")]

            @staticmethod
            def play_post_process(mesh: object, animation: object, seconds: float) -> list[Struct]:
                asked.append((mesh, animation, seconds))
                return [Struct(bone="spine", max_displacement=0.0), Struct(bone="hair", max_displacement=2.5)]

        def load_asset(path: str) -> str:
            return f"loaded {path}"

        scope: dict[str, Any] = {"_readback": lambda: Library, "PLAY_SECONDS": 2.0,
                                 "unreal": SimpleNamespace(load_asset=load_asset)}
        exec(compile(ast.Module(body=kept, type_ignores=[]), "roundtrip_ue.py", "exec"), scope)  # noqa: S102
        mesh = Struct(post_process_anim_blueprint=SimpleNamespace(
            get_path_name=lambda: "/Game/Hero/ABP_Hero_Post.ABP_Hero_Post_C"))
        self.assertEqual(scope["read_bones"](mesh), {"count": 3, "roots": ["pelvis"], "names": ["pelvis", "spine", "hair"],
                                                     "parents": {"pelvis": None, "spine": "pelvis", "hair": "spine"}})
        cloth = cast(list[dict[str, Any]], scope["read_cloth"](mesh))
        self.assertEqual(cloth[0], {"name": "Skin_Cloth_0", "lod": 0, "section": 0, "material": "Skin",
                                    "vertices": [[10.0, 0.0, 90.0]], "max_distance": [7.5], "backstop_distance": [0.0],
                                    "backstop_radius": [7.5], **settings})
        self.assertEqual((cloth[1]["material"], cloth[1]["lod"]), (None, -1))
        animations = {"Walk": {"path": "/Game/Hero/Animations/A_Walk", "missing": True},
                      "Slash": {"path": "/Game/Hero/Animations/A_Slash", "keys": 25}}
        played = scope["read_post_process"](mesh, animations)
        self.assertEqual(played, {"blueprint": "/Game/Hero/ABP_Hero_Post.ABP_Hero_Post_C",
                                  "animation": "/Game/Hero/Animations/A_Slash", "motion": {"spine": 0.0, "hair": 2.5}})
        self.assertEqual(asked[-1], (mesh, "loaded /Game/Hero/Animations/A_Slash", 2.0))
        self.assertEqual(scope["read_post_process"](mesh, {})["animation"], None)
        self.assertEqual(asked[-1], (mesh, None, 2.0))
        self.assertEqual(scope["read_post_process"](Struct(post_process_anim_blueprint=None), animations),
                         {"blueprint": None, "animation": None, "motion": {}})

    def test_root_node_kept(self) -> None:
        # An armature node named root is the one root bone Unreal keeps above the file's roots.
        manifest = copy.deepcopy(SKELETAL)
        for item in manifest["files"]:
            item["armature_node"], item["bones"] = "root", {"count": 3, "roots": ["hip_l", "hip_r"]}
        for name, data in (("Hero.toon.json", TOON), ("Hero@Slash.events.json", EVENTS),
                           ("Hero.physics.json", PHYSICS), ("Hero.springs.json", SPRINGS), ("Hero.cloth.json", CLOTH)):
            _ = self.write(name, data)
        expected = roundtrip.expected(str(self.write("manifest.json", manifest)))
        self.assertEqual(expected["bones"], {"count": 4, "roots": ["root"]})

    def test_run_changes_the_folder_only_when_it_succeeds(self) -> None:
        """A run that fails (no Zen server, an error inside Unreal) leaves the last readback and
        screenshot beside the manifest as they were; one that succeeds replaces them."""
        bpy.ops.wm.read_factory_settings(use_empty=True)  # no Crate in the file: the shot is the render
        manifest = self.write("manifest.json", STATIC)
        _ = self.write(roundtrip.ROUNDTRIP_FILE, {"old": True})
        shot = self.folder / roundtrip.SHOT_FILE
        _ = shot.write_bytes(b"old")
        before = sorted(p.name for p in self.folder.iterdir())

        def editor(outcome: str) -> Callable[..., object]:
            def run_script(_project: Path, _script: Path, *, args: dict[str, str], render: bool) -> object:
                if outcome == "no zen":
                    raise RuntimeError("the engine's own Zen server is not running")
                got: dict[str, Any] = {"format": "AGENT_ROUNDTRIP", "version": 1, "error": "boom"}
                if outcome == "ok":
                    _ = Path(args["shot"]).write_bytes(b"new")
                    got = {**copy.deepcopy(STATIC_GOT), "render": {"file": args["shot"], "error": ""}}
                _ = Path(args["out"]).write_text(json.dumps(got), encoding="utf-8")
                return SimpleNamespace(returncode=0, log=Path("editor.log"), errors=[], render=render)
            return run_script

        def run(outcome: str) -> dict[str, Any]:
            with mock.patch.object(ue, "make_project", return_value=Path("Project.uproject")), \
                    mock.patch.object(ue, "build_plugins", return_value=SimpleNamespace(returncode=0, log="")), \
                    mock.patch.object(ue, "run_script", editor(outcome)):
                return roundtrip.run(str(manifest), render=True)

        for outcome, error in (("no zen", "Zen"), ("error", "boom")):
            with self.assertRaisesRegex(RuntimeError, error):
                _ = run(outcome)
            self.assertEqual(sorted(p.name for p in self.folder.iterdir()), before)
            self.assertEqual(json.loads((self.folder / roundtrip.ROUNDTRIP_FILE).read_text(encoding="utf-8")),
                             {"old": True})
            self.assertEqual(shot.read_bytes(), b"old")
        result = run("ok")
        self.assertTrue(result["passed"])
        self.assertEqual(sorted(p.name for p in self.folder.iterdir()), before)
        self.assertEqual(shot.read_bytes(), b"new")
        self.assertEqual(result["render"], str(shot))
        record = json.loads((self.folder / roundtrip.ROUNDTRIP_FILE).read_text(encoding="utf-8"))
        self.assertTrue(record["passed"])
        self.assertEqual(record["shot"]["file"], str(shot))  # not the scratch folder the editor wrote in

    def test_run_holds_the_gpu(self) -> None:
        """``run`` holds the GPU (``agent_labels.gpu.lock("unreal")``) while Unreal builds and runs,
        first asking the critic to unload; inside a check that holds it already, it goes straight on."""
        from agent_labels import gpu
        bpy.ops.wm.read_factory_settings(use_empty=True)
        manifest = self.write("manifest.json", STATIC)
        held: list[object] = []

        def run_script(_project: Path, _script: Path, *, args: dict[str, str], render: bool) -> object:
            held.append(gpu.holder())
            _ = Path(args["out"]).write_text(json.dumps(STATIC_GOT), encoding="utf-8")
            return SimpleNamespace(returncode=0, log=Path("editor.log"), errors=[], render=render)

        def build(_project: Path) -> object:
            held.append(gpu.holder())
            return SimpleNamespace(returncode=0, log="")

        with mock.patch.dict(os.environ, {"BLENDER_AGENT_LABELS": str(self.folder / "labels")}), \
                mock.patch.object(ue, "make_project", return_value=Path("Project.uproject")), \
                mock.patch.object(ue, "build_plugins", build), mock.patch.object(ue, "run_script", run_script), \
                mock.patch.object(roundtrip, "unload_critic", lambda: held.append(gpu.holder())):
            self.assertTrue(roundtrip.run(str(manifest))["passed"])
            self.assertEqual([cast(dict[str, Any], h)["owner"] if h else None for h in held], ["unreal"] * 3)
            self.assertIsNone(gpu.holder())
            held.clear()
            with gpu.lock("check", timeout=1.0):
                self.assertTrue(roundtrip.run(str(manifest))["passed"])
            self.assertEqual([cast(dict[str, Any], h)["owner"] if h else None for h in held], ["check"] * 3)

    def test_readback_finds_the_exact_clip(self) -> None:
        """roundtrip_ue.py reads each animation from the clip of its own name, else one Unreal named
        with a take's name added; a longer animation's clip never stands in for a shorter one's."""
        text = (UNREAL_TOOLS / "roundtrip_ue.py").read_text(encoding="utf-8")
        kept: list[ast.stmt] = [n for n in ast.parse(text).body if isinstance(n, ast.FunctionDef) and n.name == "named_after"]
        self.assertEqual(len(kept), 1, "roundtrip_ue.py has no named_after")
        scope: dict[str, Any] = {}
        exec(compile(ast.Module(body=kept, type_ignores=[]), "roundtrip_ue.py", "exec"), scope)  # noqa: S102
        paths = ["/Game/Hero/Animations/A_Walk_Fast", "/Game/Hero/Animations/A_Walk", "/Game/Hero/Animations/A_Run_Take1"]
        stems = ["A_Walk", "A_Walk_Fast", "A_Run"]
        self.assertEqual(scope["named_after"](paths, "A_Walk", stems)[0], "/Game/Hero/Animations/A_Walk")
        self.assertEqual(scope["named_after"](paths, "A_Walk_Fast", stems), ["/Game/Hero/Animations/A_Walk_Fast"])
        self.assertEqual(scope["named_after"](paths, "A_Run", stems), ["/Game/Hero/Animations/A_Run_Take1"])
        self.assertEqual(scope["named_after"](paths[:1], "A_Walk", stems), [])

    def test_expected_refuses(self) -> None:
        # Only a UE5 export with its script round-trips; files it names stay in its folder.
        for change, words in (({"target": "UNITY"}, "UE5"), ({"script": None}, "script"),
                              ({"springs": "../Hero.springs.json"}, "springs"), ({"format": "other"}, "manifest")):
            with self.subTest(change=change):
                _ = self.skeletal()
                path = self.write("manifest.json", {**SKELETAL, **change})
                with self.assertRaisesRegex(ValueError, words):
                    _ = roundtrip.expected(str(path))
        _ = self.skeletal()
        (self.folder / "Hero.physics.json").write_text("{", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Hero.physics.json"):
            _ = roundtrip.expected(str(self.folder / "manifest.json"))
        for change, words in (({"format": "other"}, "agent.cloth"), ({"preset": "cape"}, "preset"),
                              ({"backstop": [0.0]}, "backstop"), ({"points": [[0.0, 0.0]] * 4}, "points")):
            with self.subTest(cloth=change):
                _ = self.skeletal()
                bad = copy.deepcopy(CLOTH)
                if "format" in change:
                    bad.update(change)
                else:
                    bad["cloths"][0].update(change)
                _ = self.write("Hero.cloth.json", bad)
                with self.assertRaisesRegex(ValueError, words):
                    _ = roundtrip.expected(str(self.folder / "manifest.json"))
        with self.assertRaises(TypeError):
            _ = roundtrip.expected(3)  # pyright: ignore[reportArgumentType] (MCP callers send any JSON type)

    def test_broken_ragdoll_and_cloth_files_are_named(self) -> None:
        """A ragdoll or cloth file the export would never write is refused as a ValueError naming
        the file and what is wrong in it, not a bare KeyError, TypeError or AttributeError, nor
        taken in (a LOD of 1.7 as 1, a LOD of -1, a missing material as "None"). A cloth with no
        LOD, or a null one, is at LOD 0; a whole number written as a float (1.0) is that LOD, as
        JSON Schema's integers are."""
        physics: list[tuple[tuple[str | int, ...], object, str]] = [
            (("bodies",), DROP, "bodies"), (("bodies",), "pelvis", "bodies"), (("joints",), [7], r"joints\[0\]"),
            (("bodies", 1), "spine", r"bodies\[1\]"),
            *((("bodies", 0, key), DROP, key) for key in ("bone", "radius", "length", "mass")),
            (("bodies", 0, "radius"), "x", "radius"), (("bodies", 0, "mass"), True, "mass"),
            *((("joints", 0, key), DROP, key) for key in ("bone", "parent", "swing1", "twist")),
            (("joints", 1, "twist"), None, "twist"),
        ]
        for where, value, named in physics:
            with self.subTest(physics=where, value=value):
                _ = self.skeletal()
                _ = self.write("Hero.physics.json", changed(PHYSICS, where, value))
                with self.assertRaisesRegex(ValueError, rf"the physics file.*{named}"):
                    _ = roundtrip.expected(str(self.folder / "manifest.json"))
        cloth: list[tuple[tuple[str | int, ...], object, str]] = [
            (("cloths",), "Skin", "cloths"), (("cloths",), {"material": "Skin"}, "cloths"),
            (("cloths", 0), 7, r"cloths\[0\]"),
            *((("cloths", 0, "lod"), lod, "lod") for lod in ("x", 1.7, -1, -1.0, True)),
            *((("cloths", 0, "material"), material, "material") for material in (DROP, "", 3)),
        ]
        for where, value, named in cloth:
            with self.subTest(cloth=where, value=value):
                _ = self.skeletal()
                _ = self.write("Hero.cloth.json", changed(CLOTH, where, value))
                with self.assertRaisesRegex(ValueError, rf"the cloth file.*{named}"):
                    _ = roundtrip.expected(str(self.folder / "manifest.json"))
        for given, lod in ((DROP, 0), (None, 0), (1.0, 1), (0.0, 0)):
            with self.subTest(lod=given):
                _ = self.skeletal()
                _ = self.write("Hero.cloth.json", changed(CLOTH, ("cloths", 0, "lod"), given))
                read = roundtrip.expected(str(self.folder / "manifest.json"))["cloth"][0]["lod"]
                self.assertEqual((read, type(read)), (lod, int))


#: A stand-in for tools/agent/unreal/roundtrip.py: what ``run`` was given, and a fixed result.
_FAKE = '''
import json
from pathlib import Path

CALLS = []


def run(manifest_path, *, project=None, render=False):
    CALLS.append(manifest_path)
    Path(manifest_path).with_name("calls.json").write_text(json.dumps([manifest_path, render]))
    return json.loads(Path(__file__).with_name("result.json").read_text())
'''


class VerifyUnrealTest(unittest.TestCase):
    folder: ClassVar[Path]
    crate: ClassVar[bpy.types.Object]
    tools: ClassVar[Path]

    @override
    def setUp(self) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        type(self).folder = Path(tempfile.mkdtemp(prefix="agent_verify_unreal_")).resolve()
        mesh = bpy.data.meshes.new("Crate")
        bm = bmesh.new()
        _ = bmesh.ops.create_cube(bm, size=1.0)
        bm.to_mesh(mesh)
        bm.free()
        crate = bpy.data.objects.new("Crate", mesh)
        bpy.context.scene.collection.objects.link(crate)
        type(self).crate = crate
        tools = self.folder / "tools"
        tools.mkdir()
        _ = (tools / "roundtrip.py").write_text(_FAKE, encoding="utf-8")
        type(self).tools = tools

    @override
    def tearDown(self) -> None:
        shutil.rmtree(self.folder, ignore_errors=True)

    def result(self, data: dict[str, Any]) -> None:
        _ = (self.tools / "result.json").write_text(json.dumps(data), encoding="utf-8")

    def test_verify_unreal(self) -> None:
        manifest = export.export_asset([self.crate], target="UE5", out_dir=str(self.folder / "ue"), lods=False)
        path = manifest["manifest_path"]
        self.result({"passed": False, "mismatches": [{"field": "lods[0].triangles", "expected": 12, "got": 10}],
                     "notes": [], "render": None})
        with mock.patch.dict(os.environ, {"BLENDER_AGENT_UE_TOOLS": str(self.tools)}):
            report = export.verify(path, unreal=True)
        self.assertFalse(report["ok"])
        unreal = [c for c in report["failed"] if c["check"].startswith("unreal ")]
        self.assertEqual([(c["check"], c["expected"], c["found"]) for c in unreal],
                         [("unreal lods[0].triangles", 12, 10)])
        self.assertFalse(report["unreal"]["passed"])
        self.assertEqual(json.loads((Path(path).parent / "calls.json").read_text(encoding="utf-8")), [path, False])
        # A passing round-trip leaves the report as the files make it.
        self.result({"passed": True, "mismatches": [], "notes": [], "render": None})
        with mock.patch.dict(os.environ, {"BLENDER_AGENT_UE_TOOLS": str(self.tools)}):
            report = export.verify(path, unreal=True)
        self.assertTrue(report["ok"])
        self.assertTrue(report["unreal"]["passed"])
        self.assertNotIn("unreal", export.verify(path))

    def test_verify_unreal_refuses(self) -> None:
        unity = export.export_asset([self.crate], target="UNITY", out_dir=str(self.folder / "unity"), lods=False)
        with mock.patch.dict(os.environ, {"BLENDER_AGENT_UE_TOOLS": str(self.tools)}):
            with self.assertRaisesRegex(ValueError, "UE5"):
                _ = export.verify(unity["manifest_path"], unreal=True)
            with self.assertRaises(TypeError):
                _ = export.verify(unity["manifest_path"], unreal="yes")  # pyright: ignore[reportArgumentType] (MCP callers send any JSON type)
        ue5 = export.export_asset([self.crate], target="UE5", out_dir=str(self.folder / "ue"), lods=False)
        empty = self.folder / "empty"
        empty.mkdir()
        with mock.patch.dict(os.environ, {"BLENDER_AGENT_UE_TOOLS": str(empty)}), \
                self.assertRaisesRegex(FileNotFoundError, "BLENDER_AGENT_UE_TOOLS"):
            _ = export.verify(ue5["manifest_path"], unreal=True)


if __name__ == "__main__":
    unittest.main()
