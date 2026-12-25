# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# pyright: reportAttributeAccessIssue=false, reportOptionalMemberAccess=false, reportUninitializedInstanceVariable=false
# pyright: reportArgumentType=false, reportCallIssue=false, reportUnannotatedClassAttribute=false
# pyright: reportOptionalSubscript=false, reportPrivateUsage=false

"""
``agent.export.sync`` to a Unity project: what the link put into it makes of the files, run against a stand-in for what
of Unity it uses (``unity_stand_in.cs``). It needs .NET's SDK to compile them, and is no proof that Unity does the same.
"""

import json
import math
import shutil
import subprocess
import sys
import unittest
from pathlib import Path
from typing import Any, ClassVar, override

import bpy
import numpy as np
from agent.export import _project, _read, collision, engines
from mathutils import Matrix

sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_sync_project import ProjectCase

HERE = Path(__file__).resolve().parent
#: Blender's axes in Unity.
TURN = np.array(engines.EXPORT_SETTINGS["UNITY"]["blender_to_engine"], dtype=np.float64)


def dotnet() -> tuple[str, Path, Path] | None:
    """.NET's program, its C# compiler and the folder of its libraries to compile against; None without an SDK."""
    program = shutil.which("dotnet")
    if program is None:
        return None
    listed = subprocess.run([program, "--list-sdks"], capture_output=True, text=True, check=False).stdout.splitlines()
    for line in reversed(listed):  # "10.0.116 [/usr/lib/dotnet/sdk]"
        version, _, where = line.partition(" ")
        sdk = Path(where.strip("[]")) / version
        major = version.split(".")[0]
        packs = sorted((sdk.parents[1] / "packs" / "Microsoft.NETCore.App.Ref").glob(f"{major}.*/ref/net{major}.0"))
        if packs and (sdk / "Roslyn" / "bincore" / "csc.dll").is_file():
            return program, sdk / "Roslyn" / "bincore" / "csc.dll", packs[-1]
    return None


def read_as_unity(path: Path) -> dict[str, Any]:
    """What is in an FBX file as Unity has it: its nodes, with where they are in Unity's axes, and its movements."""
    from io_scene_fbx import parse_fbx

    scene = _read.read(path)
    into = engines._engine_linear(scene, "UNITY")
    root, _version = parse_fbx.parse(str(path))
    parts = {bytes(elem.id): elem for elem in root.elems}
    called: dict[int, str] = {}
    models: list[int] = []
    for elem in parts[b"Objects"].elems:
        if elem.id == b"Material":
            called[int(elem.props[0])] = bytes(elem.props[1]).split(b"\x00")[0].decode()
        elif elem.id == b"Model":
            models.append(int(elem.props[0]))
    worn: dict[int, list[str]] = {}
    for each in parts[b"Connections"].elems:
        child, parent = int(each.props[1]), int(each.props[2])
        if bytes(each.props[0]) == b"OO" and child in called:
            worn.setdefault(parent, []).append(called[child])
    nodes: list[dict[str, Any]] = []
    for number, node in zip(models, scene.nodes, strict=True):
        place = np.eye(4)
        place[:3, :3] = into @ node.local[:3, :3] @ np.linalg.inv(into)
        place[:3, 3] = into @ node.local[:3, 3]
        at, turn, scale = Matrix(place.tolist()).decompose()
        nodes.append({"name": node.name, "mesh": node.name, "parent": node.parent, "bone": node.kind == "bone",
                      "place": [*at, turn.x, turn.y, turn.z, turn.w, *scale], "skinned": node.skinned,
                      "points": [] if node.vertices is None else (node.vertices @ into.T).ravel().tolist(),
                      "materials": worn.get(number, [])})
    return {"nodes": nodes, "clips": [name for name, _start, _stop in scene.animations]}


def there(obj: bpy.types.Object, place: Matrix | None = None) -> np.ndarray:
    """Where the corners of an object's mesh are in Unity."""
    place = obj.matrix_world if place is None else place
    return np.array([place @ v.co for v in obj.data.vertices]) @ TURN.T


def walk(node: dict[str, Any], above: str = "") -> dict[str, dict[str, Any]]:
    """What stands in a level by where it is in it."""
    out: dict[str, dict[str, Any]] = {}
    for child in node["children"]:
        at = above + child["name"]
        out[at] = child
        out.update(walk(child, at + "/"))
    return out


@unittest.skipUnless(dotnet(), "it takes .NET's SDK to compile the link")
class UnityTest(ProjectCase):
    engine = "UNITY"
    program: ClassVar[Path]

    @classmethod
    @override
    def setUpClass(cls) -> None:
        super().setUpClass()
        found = dotnet()
        assert found is not None
        cls.dotnet, compiler, libraries = found
        cls.program = cls.kept / "unity.dll"
        told = cls.kept / "unity.rsp"  # Windows takes only so long a command
        _ = told.write_text("\n".join(
            ["-nologo", "-nostdlib", "-langversion:9", "-target:exe", f'-out:"{cls.program}"',
             *(f'-r:"{path}"' for path in sorted(libraries.glob("*.dll"))),
             *(f'"{path}"' for path in sorted((_project._LINKS / "unity").glob("*.cs"))),
             f'"{HERE / "unity_stand_in.cs"}"']), encoding="utf-8")
        done = subprocess.run([cls.dotnet, str(compiler), "-noconfig", f"@{told}"], capture_output=True, text=True,
                              check=False)
        assert done.returncode == 0, done.stdout + done.stderr
        version = libraries.parents[1].name
        cls.program.with_suffix(".runtimeconfig.json").write_text(json.dumps({"runtimeOptions": {
            "tfm": libraries.name, "rollForward": "LatestMajor",
            "framework": {"name": "Microsoft.NETCore.App", "version": f"{version.split('.')[0]}.0.0"}}}))

    @override
    def setUp(self) -> None:
        super().setUp()
        self.editor = subprocess.Popen([self.dotnet, str(self.program)], cwd=self.project, text=True, encoding="utf-8",
                                       stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        self.addCleanup(self.close)

    def close(self) -> None:
        self.editor.kill()
        _ = self.editor.communicate()

    def look(self, what: str = "look") -> dict[str, Any]:
        """What there is once Unity looked."""
        for path in self.project.rglob("*.fbx"):
            path.with_name(path.name + ".stand_in~").write_text(json.dumps(read_as_unity(path)))
        assert self.editor.stdin is not None and self.editor.stdout is not None and self.editor.stderr is not None
        _ = self.editor.stdin.write(what + "\n")
        self.editor.stdin.flush()
        line = self.editor.stdout.readline()
        self.assertTrue(line, "" if line else self.editor.stderr.read())
        return json.loads(line)

    def level(self, seen: dict[str, Any], name: str = "Harbour") -> dict[str, dict[str, Any]]:
        self.assertIsNotNone(seen["levels"].get(f"Assets/Blender/{name}/{name}.blenderlevel"), seen["said"])
        return walk(seen["levels"][f"Assets/Blender/{name}/{name}.blenderlevel"])

    def taken(self, seen: dict[str, Any]) -> list[str]:
        return [path.removeprefix("Assets/Blender/Harbour/") for path in seen["taken"]]

    def test_everything_is_where_it_was(self) -> None:
        things = self.harbour()
        _ = self.send()
        seen = self.look("draw URP")
        self.assertEqual([each for each in seen["said"] if not each.startswith("Log: ")], [])
        self.assertEqual(self.status()["answer"], {"revision": 1, "problems": [], "editor": "Unity 0.0.0 (stand-in)"})
        level = self.level(seen)
        for name in ("Rock.A", "Rock.B", "Hut", "Ground"):
            found = np.reshape(level[name.replace(".", "_")]["points"], (-1, 3))
            np.testing.assert_allclose(found, there(things[name]), atol=2e-4, err_msg=name)
        pole = level["Post_001/Pole"]
        np.testing.assert_allclose(np.reshape(pole["points"], (-1, 3)), there(
            bpy.data.objects["Pole"], things["Post.001"].matrix_world @ bpy.data.objects["Pole"].matrix_world),
            atol=2e-4)
        body = next(each for each in walk(level["Guard"]).values() if each["points"])
        np.testing.assert_allclose(np.reshape(body["points"], (-1, 3)), there(things["Guard Body"]), atol=2e-4)
        np.testing.assert_allclose(level["Start"]["position"], TURN @ np.array(things["Start"].location), atol=1e-4)
        bulb = things["Post.001"].matrix_world @ bpy.data.objects["Bulb"].matrix_world
        for name, kind, place in (("Sun", "Directional", things["Sun"].matrix_world),
                                  ("Lamp", "Point", things["Lamp"].matrix_world), ("Post_001/Bulb", "Spot", bulb)):
            with self.subTest(light=name):
                self.assertEqual(level[name]["light"]["type"], kind)
                axes = np.array(place)[:3]
                np.testing.assert_allclose(level[name]["position"], TURN @ axes[:, 3], atol=1e-4)
                np.testing.assert_allclose(level[name]["forward"], TURN @ -axes[:, 2], atol=1e-4)  # Blender's look down
        meadow = level["Meadow"]
        tufts = [each for cell in meadow["children"] for each in cell["children"]]
        self.assertEqual(len(tufts), 200)
        corner = np.array(bpy.data.objects["Tuft"].data.vertices[0].co)
        found = np.array([each["points"][:3] for each in tufts])
        wanted = (np.array([v.co for v in things["Meadow"].data.vertices]) + corner) @ TURN.T
        np.testing.assert_allclose(found[np.lexsort(found.T)], wanted[np.lexsort(wanted.T)], atol=2e-4)
        # Solid, but not what is scattered in great numbers.
        self.assertEqual(len(level["Rock_A"]["solid"]), 1)
        self.assertFalse(any(each["solid"] for each in tufts))

    def test_materials(self) -> None:
        self.harbour()
        _ = self.send()
        seen = self.look("draw URP")
        folder = "Assets/Blender/Harbour"
        worn = {name: thing["materials"] for name, thing in self.level(seen).items() if thing["materials"]}
        self.assertEqual(worn["Rock_A"], [f"{folder}/materials/Stone.blendermaterial:Stone"])
        self.assertEqual(worn["Hut"], [f"{folder}/materials/Wood.blendermaterial:Wood"])
        # The models by themselves too.
        self.assertEqual(seen["models"][f"{folder}/models/Hut.fbx"]["materials"], worn["Hut"])
        stone, wood = (seen["materials"][f"{folder}/materials/{name}.blendermaterial"] for name in ("Stone", "Wood"))
        self.assertEqual((stone["shader"], stone["keywords"]), ("URP", []))
        self.assertAlmostEqual(stone["values"]["_Smoothness"], 0.2, places=4)
        np.testing.assert_allclose(stone["values"]["_BaseColor"], [0.6262, 0.5841, 0.5371, 1.0], atol=1e-3)
        self.assertEqual(wood["values"]["_BaseMap"], f"{folder}/pictures/Planks.png")
        self.assertEqual(seen["pictures"][f"{folder}/pictures/Planks.png"], {"normal": False, "srgb": True})
        for how, shader, colour in (("HDRP", "HDRP", "_BaseColor"), ("built-in", "Standard", "_Color")):
            seen = self.look(f"draw {how}")
            made = seen["materials"][f"{folder}/materials/Stone.blendermaterial"]
            self.assertEqual(made["shader"], shader)
            self.assertIn(colour, made["values"])
            self.assertNotIn("models/Hut.fbx", self.taken(seen))

    def test_pictures_and_glass(self) -> None:
        self.harbour()
        self.pictured("Stone")
        glass = bpy.data.materials["Wood"]
        glass.node_tree.nodes["Principled BSDF"].inputs["Alpha"].default_value = 0.4
        glass.surface_render_method = 'BLENDED'
        _ = self.send()
        seen = self.look("draw built-in")
        folder = "Assets/Blender/Harbour"
        stone, wood = (seen["materials"][f"{folder}/materials/{name}.blendermaterial"] for name in ("Stone", "Wood"))
        self.assertEqual(stone["keywords"], ["_METALLICGLOSSMAP", "_NORMALMAP"])
        self.assertTrue(seen["pictures"][stone["values"]["_BumpMap"]]["normal"])
        self.assertFalse(seen["pictures"][stone["values"]["_MetallicGlossMap"]]["srgb"])
        self.assertEqual(wood["keywords"], ["_ALPHAPREMULTIPLY_ON"])
        self.assertAlmostEqual(wood["values"]["_Color"][3], 0.4, places=4)

    def test_only_what_changed_is_taken_in(self) -> None:
        things = self.harbour()
        _ = self.send()
        _ = self.look("draw URP")
        self.assertEqual(self.taken(self.look()), [])
        things["Hut"].location.x += 2.0
        _ = self.send()
        seen = self.look()
        self.assertEqual(self.taken(seen), ["Harbour.blenderlevel"])
        found = np.reshape(self.level(seen)["Hut"]["points"], (-1, 3))
        np.testing.assert_allclose(found, there(things["Hut"]), atol=2e-4)
        bpy.data.materials["Stone"].node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = 0.3
        _ = self.send()
        self.assertEqual(self.taken(self.look()), ["materials/Stone.blendermaterial"])
        things["Hut"].data.vertices[0].co.x -= 1.0
        _ = self.send()
        seen = self.look()
        self.assertEqual(self.taken(seen), ["models/Hut.fbx", "Harbour.blenderlevel"])
        found = np.reshape(self.level(seen)["Hut"]["points"], (-1, 3))
        np.testing.assert_allclose(found, there(things["Hut"]), atol=2e-4)
        bpy.data.objects.remove(things["Hut"])
        _ = self.send()
        seen = self.look()
        self.assertNotIn("Hut", self.level(seen))
        self.assertNotIn("Assets/Blender/Harbour/models/Hut.fbx", seen["models"])

    def test_figure_moves(self) -> None:
        things = self.harbour()
        _ = self.send()
        level = self.level(self.look("draw URP"))
        self.assertEqual(level["Guard"]["states"], [{"name": "Wave", "loop": True}])
        bpy.data.actions["Wave"].use_cyclic = False
        things["Guard"].location.x += 1.0
        _ = self.send()
        level = self.level(self.look())
        self.assertEqual(level["Guard"]["states"], [{"name": "Wave", "loop": False}])

    def test_light_as_strong_as_in_blender(self) -> None:
        things = self.harbour()
        lamp, sun = things["Lamp"].data, things["Sun"].data
        lamp.color = (1.0, 1.0, 1.0)
        lamp.energy, sun.energy = 400.0, math.pi
        _ = self.send()
        shown = 400.0 / (4.0 * math.pi ** 2)  # by a white surface a metre away
        for how, wanted in (("URP", (shown, 1.0)), ("HDRP", (shown * math.pi, math.pi))):
            level = self.level(self.look(f"draw {how}"))
            self.assertAlmostEqual(level["Lamp"]["light"]["intensity"], wanted[0], places=3)
            self.assertAlmostEqual(level["Sun"]["light"]["intensity"], wanted[1], places=3)
        light = self.level(self.look("draw built-in"))["Lamp"]["light"]
        # Some metres away, by the built-in pipeline's way of growing dim.
        far = light["intensity"] ** 2.2 / (1.0 + 25.0 * (8.0 / light["range"]) ** 2)
        self.assertAlmostEqual(far / (shown / 64.0), 1.0, delta=0.2)

    def test_shapes_to_bump_into(self) -> None:
        things = self.harbour()
        _ = collision.make_collision(things["Hut"], kind="BOX")
        _ = self.send(solid=False)
        level = self.level(self.look("draw URP"))
        self.assertEqual([len(level[name]["solid"]) for name in ("Rock_A", "Hut")], [0, 0])
        shapes = [each for each in level["Hut"]["children"] if each["solid"]]
        self.assertTrue(shapes and all(each["solid"][0]["convex"] for each in shapes))
        found = np.concatenate([np.reshape(each["solid"][0]["points"], (-1, 3)) for each in shapes])
        wanted = there(things["Hut"])
        np.testing.assert_allclose([found.min(axis=0), found.max(axis=0)],
                                   [wanted.min(axis=0), wanted.max(axis=0)], atol=2e-3)

    def test_broken_file_is_told_of(self) -> None:
        self.harbour()
        _ = self.send()
        (self.out / "materials" / "Wood.blendermaterial").write_text("{")
        _ = self.look("draw URP")
        problems = self.status()["answer"]["problems"]
        self.assertTrue(any("Wood" in each for each in problems), problems)


if __name__ == "__main__":
    unittest.main()
