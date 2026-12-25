# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# pyright: reportUninitializedInstanceVariable=false

"""``agent.export.layout``: where a level's instances go, for the engine."""

import ast
import json
import math
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from typing import Any, cast, final, override
from unittest import mock

import bmesh
import bpy
import numpy as np
from agent.export import hlod, impostor, layout, to_engine
from mathutils import Euler, Matrix, Quaternion


def link(obj: bpy.types.Object, collection: bpy.types.Collection | None = None) -> bpy.types.Object:
    scene = bpy.context.scene
    assert scene is not None
    (collection or scene.collection).objects.link(obj)
    return obj


def rock_mesh() -> bpy.types.Mesh:
    bm = bmesh.new()
    _ = bmesh.ops.create_cube(bm, size=1.0)
    mesh = bpy.data.meshes.new("Rock")
    bm.to_mesh(mesh)
    bm.free()
    return mesh


@final
class FakeComponent:
    """A scene component of the stand-in for Unreal: its mobility, and its parent's when it was
    made Static (a Static component is not attached under a Movable one)."""

    def __init__(self, fake: "FakeUnreal", parent: "FakeComponent | None") -> None:
        self.fake, self.parent, self.mobility = fake, parent, "MOVABLE"
        self.instanced_as: str | None = None

    def set_mobility(self, mobility: str) -> None:
        if mobility == "STATIC" and self.parent is not None and self.parent.mobility != "STATIC":
            self.fake.errors.append("a Static component under a Movable parent")
        self.mobility = mobility

    def set_static_mesh(self, _mesh: object) -> None:
        """Stands in for showing a mesh."""

    def add_instances(self, _transforms: object, _return: bool, _world: bool) -> None:
        self.instanced_as = self.mobility


@final
class FakeActor:
    def __init__(self, fake: "FakeUnreal") -> None:
        self.root_component = FakeComponent(fake, None)  # the spawned actor's DefaultSceneRoot
        self.components: list[FakeComponent] = []
        self.label = ""

    def set_actor_label(self, label: str) -> None:
        self.label = label

    def set_actor_location(self, *_args: object) -> None:
        """Stands in for moving the actor."""


@final
class FakeUnreal:
    """The little of Unreal's Python a layout script uses, recording what it makes."""

    @final
    class ComponentMobility:
        STATIC, STATIONARY, MOVABLE = "STATIC", "STATIONARY", "MOVABLE"

    class EditorAssetLibrary:
        @staticmethod
        def load_asset(path: str) -> str:
            return path

    class SubobjectDataBlueprintFunctionLibrary:
        @staticmethod
        def is_handle_valid(handle: object) -> bool:
            return handle is not None

        @staticmethod
        def get_data(handle: object) -> object:
            return handle

        @staticmethod
        def get_object(data: object) -> object:
            return data

    @final
    class AddNewSubobjectParams:
        def __init__(self, parent_handle: object, new_class: object) -> None:
            self.parent_handle, self.new_class = parent_handle, new_class

    EditorActorSubsystem = SubobjectDataSubsystem = Actor = HierarchicalInstancedStaticMeshComponent = object

    def __init__(self) -> None:
        self.actors: list[FakeActor] = []
        self.errors: list[str] = []

    def get_editor_subsystem(self, _kind: object) -> "FakeUnreal":
        return self

    def get_engine_subsystem(self, _kind: object) -> "FakeUnreal":
        return self

    def spawn_actor_from_class(self, _kind: object, _where: object) -> FakeActor:
        self.actors.append(FakeActor(self))
        return self.actors[-1]

    def k2_gather_subobject_data_for_instance(self, actor: FakeActor) -> list[FakeComponent]:
        return [actor.root_component]

    def add_new_subobject(self, params: "FakeUnreal.AddNewSubobjectParams") -> tuple[FakeComponent, str]:
        parent = cast(FakeComponent, params.parent_handle)
        made = FakeComponent(self, parent)
        next(actor for actor in self.actors if actor.root_component is parent).components.append(made)
        return made, ""

    @staticmethod
    def Vector(*values: float) -> tuple[float, ...]:
        return values

    @final
    class Quat:
        def __init__(self, *values: float) -> None:
            self.values = values

        def rotator(self) -> tuple[float, ...]:
            return self.values

    @staticmethod
    def Transform(**parts: object) -> dict[str, object]:
        return parts

    @staticmethod
    def log(_message: str) -> None:
        """Stands in for Unreal's log."""

    def log_warning(self, message: str) -> None:
        self.errors.append(message)


def level() -> list[bpy.types.Object]:
    """Two rocks sharing a mesh, two instances of the "Tree" collection (whose instance offset is
    0.5 m along X; the second instance turned 90 degrees about Z), and a camera."""
    rock = rock_mesh()
    first = link(bpy.data.objects.new("Rock.A", rock))
    first.matrix_world = Matrix.LocRotScale((1.0, 2.0, 3.0), Euler((0.0, 0.0, math.radians(90.0))), None)
    second = link(bpy.data.objects.new("Rock.B", rock))
    second.matrix_world = Matrix.LocRotScale((-1.0, -1.0, 0.0), None, (1.0, 2.0, 0.5))
    tree = bpy.data.collections.new("Tree")
    _ = link(bpy.data.objects.new("Trunk", bpy.data.meshes.new("Trunk")), tree)
    tree.instance_offset = (0.5, 0.0, 0.0)
    placed: list[bpy.types.Object] = []
    for label, where in (("Tree.A", (200.0, -5.0, 0.0)), ("Tree.B", (130.5, 10.0, 0.0))):
        instance = link(bpy.data.objects.new(label, None))
        instance.instance_type = 'COLLECTION'
        instance.instance_collection = tree
        instance.location = where
        if label == "Tree.B":
            instance.rotation_euler = Euler((0.0, 0.0, math.radians(90.0)))
        placed.append(instance)
    camera = link(bpy.data.objects.new("Camera", bpy.data.cameras.new("Camera")))
    layer = bpy.context.view_layer
    assert layer is not None
    layer.update()
    return [first, second, *placed, camera]


def rotation_of(transform: dict[str, Any]) -> np.ndarray:
    x, y, z, w = transform["rotation"]
    return np.array(Quaternion((w, x, y, z)).to_matrix())


class LayoutTest(unittest.TestCase):
    folder: Path

    @override
    def setUp(self) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        self.folder = Path(tempfile.mkdtemp(prefix="agent_layout_test_"))
        self.addCleanup(shutil.rmtree, self.folder, True)

    def test_layout_axes(self) -> None:
        objects = level()
        for target in ("UE5", "UNITY", "GODOT"):
            with self.subTest(target=target):
                path = self.folder / target / "Level.json"
                result = layout.export_layout(objects, str(path), target=target, cell_size=128.0)
                self.assertEqual(result["assets"], {"Rock": 2, "Tree": 2})
                self.assertEqual(result["skipped"], ["Camera"])
                by_asset = {(p["asset"], tuple(p["cell"])): p for p in result["placements"]}
                engine = to_engine(target)
                axes = engine / np.linalg.norm(engine[0])  # the axes alone, without the units
                first = by_asset[("Rock", (0, 0))]["transform"]
                np.testing.assert_allclose(first["location"], engine @ np.array((1.0, 2.0, 3.0)), atol=1e-6)
                turn = np.array(Euler((0.0, 0.0, math.radians(90.0))).to_matrix())
                # Blender's matrices are 32-bit floats.
                np.testing.assert_allclose(rotation_of(first), axes @ turn @ axes.T, atol=1e-6)
                np.testing.assert_allclose(first["scale"], (1.0, 1.0, 1.0), atol=1e-6)
                second = by_asset[("Rock", (-1, -1))]["transform"]
                np.testing.assert_allclose(np.abs(axes) @ np.array((1.0, 2.0, 0.5)), second["scale"], atol=1e-6)
                # Cells: floor(position / cell_size) on Blender's ground plane.
                self.assertIn(("Tree", (1, -1)), by_asset)
                self.assertIn(("Tree", (1, 0)), by_asset)
                # A collection instance shows the collection moved back by its instance offset,
                # turned with the instance: (130.5, 10, 0) less 0.5 m along the turned X (+Y).
                np.testing.assert_allclose(by_asset[("Tree", (1, 0))]["transform"]["location"],
                                           engine @ np.array((130.5, 9.5, 0.0)), atol=1e-5)
                np.testing.assert_allclose(by_asset[("Tree", (1, -1))]["transform"]["location"],
                                           engine @ np.array((199.5, -5.0, 0.0)), atol=1e-5)
                on_disk = json.loads(path.read_text())
                self.assertEqual(on_disk["target"], target)
                self.assertEqual(on_disk["assets"], result["assets"])
                self.assertEqual(on_disk["placements"], json.loads(json.dumps(result["placements"])))
                self.assertEqual(on_disk["cell_size"], 128.0)
        # A collection: everything in it (and its children).
        scene_layout = layout.export_layout(bpy.data.collections["Tree"], str(self.folder / "tree.json"))
        self.assertEqual(scene_layout["assets"], {"Trunk": 1})

    def test_layout_skips_skinned_meshes_and_stand_ins(self) -> None:
        """A mesh an armature deforms is a skeletal asset (``export_asset`` makes it SK_), which
        Unreal's instanced components cannot hold; an HLOD proxy or impostor card stands in for
        meshes the level already places. The layout lists all three as skipped."""
        objects = level()
        rig = link(bpy.data.objects.new("Rig", bpy.data.armatures.new("Rig")))
        body = link(bpy.data.objects.new("Body", bpy.data.meshes.new("Body")))
        cast(bpy.types.ArmatureModifier, body.modifiers.new("Armature", 'ARMATURE')).object = rig
        proxy = link(bpy.data.objects.new("HLOD", rock_mesh()))
        proxy[hlod.HLOD_RECORD] = {"sources": ["Rock.A", "Rock.B"], "ratio": 0.1}
        card = link(bpy.data.objects.new("Card", bpy.data.meshes.new("Card")))
        card[impostor.IMPOSTOR_RECORD] = {"frames": 8}
        made = layout.export_layout([*objects, rig, body, proxy, card], str(self.folder / "level.json"))
        self.assertEqual(sorted(made["assets"]), ["Rock", "Tree"])
        for name in ("Body", "HLOD", "Card"):
            self.assertIn(name, made["skipped"])

    def test_layout_script_compiles(self) -> None:
        objects = level()
        path = self.folder / "Level.json"
        result = layout.export_layout(objects, str(path))
        script = Path(result["script"])
        self.assertEqual(script.name, "import_Level.py")
        text = script.read_text()
        self.assertIsNotNone(compile(text, script.name, "exec"))
        tree = ast.parse(text)
        assigned = {target.id: node.value for node in tree.body if isinstance(node, ast.Assign)
                    for target in node.targets if isinstance(target, ast.Name)}
        self.assertEqual(json.loads(json.dumps(ast.literal_eval(assigned["LAYOUT"]))), json.loads(path.read_text()))
        for needed in ("import unreal", "HierarchicalInstancedStaticMeshComponent", "SubobjectDataSubsystem",
                       "add_new_subobject", "add_instances", "spawn_actor_from_class"):
            self.assertIn(needed, text)
        docstring = ast.get_docstring(tree)
        assert docstring is not None
        self.assertIn("Level_<x>_<y>", docstring)
        self.assertNotIn("@NAME@", text)
        # Each asset's static mesh is where export_asset's own import script puts it: by default,
        # the name export_asset gives the asset's objects (the first placing object for a mesh,
        # less SM_/SK_; the collection's first mesh object for a collection) ...
        self.assertEqual(json.loads(path.read_text())["content"], {"Rock": "/Game/Rock_A/SM_Rock_A",
                                                                   "Tree": "/Game/Trunk/SM_Trunk"})
        # ... or the name the asset was exported under.
        named = layout.export_layout(objects, str(self.folder / "named" / "Level.json"),
                                     names={"Tree": "Tree", "Rock": "SM_Boulder 2"})
        self.assertEqual(named["content"], {"Rock": "/Game/SM_Boulder_2/SM_SM_Boulder_2",
                                            "Tree": "/Game/Tree/SM_Tree"})
        unity = layout.export_layout(objects, str(self.folder / "unity" / "Level.json"), target="UNITY")
        self.assertNotIn("script", unity)

    def test_layout_script_places_static_instances(self) -> None:
        """The layout's script, run against a stand-in for Unreal's Python, makes each actor's root
        Static before it adds a component, and each instanced component Static: a Movable component,
        or one under a Movable root, is no HLOD source (the gap list 6 decisions document, Task 162)."""
        objects = level()
        result = layout.export_layout(objects, str(self.folder / "Level.json"))
        fake = FakeUnreal()
        with mock.patch.dict("sys.modules", {"unreal": fake}):
            exec(compile(Path(result["script"]).read_text(), "import_Level.py", "exec"),  # noqa: S102 (the script under test)
                 {"__name__": "__agent_import__"})
        self.assertTrue(fake.actors)
        self.assertTrue(all(actor.label.startswith("Level_") for actor in fake.actors))
        components = [component for actor in fake.actors for component in actor.components]
        self.assertTrue(components)
        self.assertEqual({actor.root_component.mobility for actor in fake.actors}, {"STATIC"})
        self.assertEqual({component.mobility for component in components}, {"STATIC"})
        self.assertEqual({component.instanced_as for component in components}, {"STATIC"})
        self.assertEqual(fake.errors, [])

    def test_layout_file_name_stays_text(self) -> None:
        """A file name that would end the script's docstring and run code is written as text."""
        objects = level()
        # Windows has no such file names: there the quotes that it does allow.
        path = self.folder / ("Level''';import os;'''.json" if os.name == "nt" else 'Level"""\nimport os\n""".json')
        result = layout.export_layout(objects, str(path))
        text = Path(result["script"]).read_text()
        tree = ast.parse(text)
        self.assertEqual([type(node).__name__ for node in tree.body],
                         ["Expr", "Import", "Assign", "Assign", "FunctionDef", "FunctionDef", "FunctionDef", "Expr"])
        imported = [alias.name for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names]
        self.assertEqual(imported, ["unreal"])

    def test_layout_failure_writes_nothing(self) -> None:
        """A layout whose script cannot be written leaves its JSON file as it was (or absent)."""
        objects = level()
        fresh = self.folder / "fresh"
        fresh.mkdir()
        (fresh / "import_Level.py").mkdir()  # a folder where the script goes
        with self.assertRaises(OSError):
            _ = layout.export_layout(objects, str(fresh / "Level.json"))
        self.assertFalse((fresh / "Level.json").exists())
        self.assertEqual(sorted(p.name for p in fresh.iterdir()), ["import_Level.py"])
        (fresh / "Level.json").write_text("before")
        with self.assertRaises(OSError):
            _ = layout.export_layout(objects, str(fresh / "Level.json"))
        self.assertEqual((fresh / "Level.json").read_text(), "before")
        self.assertEqual(sorted(p.name for p in fresh.iterdir()), ["Level.json", "import_Level.py"])

    def test_layout_bad_input(self) -> None:
        objects = level()
        cases: list[tuple[dict[str, Any], str]] = [
            ({"objects": []}, "nothing"), ({"objects": "Rock.A"}, "objects"), ({"target": "X"}, "target"),
            ({"cell_size": 0.0}, "cell_size"), ({"cell_size": "big"}, "cell_size"),
            ({"filepath": ""}, "filepath"), ({"filepath": "level.txt"}, ".json"),
            ({"objects": [objects[-1]]}, "nothing"),
            ({"names": "Rock"}, "names"), ({"names": {"Bush": "Bush"}}, "Bush"), ({"names": {"Rock": ""}}, "names"),
            ({"names": {"Rock": 4}}, "names"),
        ]
        for options, message in cases:
            arguments: dict[str, Any] = {"objects": objects, "filepath": str(self.folder / "bad" / "Level.json"),
                                         **options}
            with self.subTest(options=options), self.assertRaisesRegex((TypeError, ValueError), message):
                _ = layout.export_layout(arguments.pop("objects"), arguments.pop("filepath"), **arguments)
            self.assertFalse((self.folder / "bad").exists())


class LayoutMinorsTest(unittest.TestCase):
    """Gap list 5's deferred layout minor (Phase D review)."""

    folder: Path

    @override
    def setUp(self) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        self.folder = Path(tempfile.mkdtemp(prefix="agent_layout_test_"))
        self.addCleanup(shutil.rmtree, self.folder, True)

    def test_layout_failed_move_keeps_both_old_files(self) -> None:
        # The layout's move fails after its script's: the new script is taken out again and the old
        # one put back, so the folder never holds a new script beside an old layout.
        objects = level()
        (self.folder / "Level.json").write_bytes(b"old layout")
        (self.folder / "import_Level.py").write_bytes(b"old script")
        arrived: list[str] = []
        replace = os.replace

        def failing(source: Any, target: Any, *args: Any, **kwargs: Any) -> None:
            if Path(target).parent == self.folder and Path(source).parent.name != ".replaced":
                arrived.append(Path(target).name)
                if len(arrived) >= 2:
                    raise OSError("no space left on the disk")
            replace(source, target, *args, **kwargs)

        with mock.patch("os.replace", failing), self.assertRaisesRegex(OSError, "no space"):
            _ = layout.export_layout(objects, str(self.folder / "Level.json"))
        self.assertEqual(arrived, ["import_Level.py", "Level.json"])  # the layout last
        self.assertEqual((self.folder / "Level.json").read_bytes(), b"old layout")
        self.assertEqual((self.folder / "import_Level.py").read_bytes(), b"old script")
        self.assertEqual(sorted(p.name for p in self.folder.iterdir()), ["Level.json", "import_Level.py"])


if __name__ == "__main__":
    unittest.main()
