# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# pyright: reportUninitializedInstanceVariable=false

"""Engine exports: ``agent.export.export_asset``, ``verify`` and ``export_materialx``."""

import ast
import dataclasses
import json
import os
import shutil
import struct
import tempfile
import unittest
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar, cast, final, override
from unittest import mock

import bmesh
import bpy
import MaterialX as mx  # pyright: ignore[reportMissingImports]
import numpy as np
from agent import anim_layers, export, scene_scale, uv, vfx
from agent.export import engines
from agent.export._read import read as read_file
from agent.motion import combat
from agent.texgraph.package import validate_materialx


def link(obj: bpy.types.Object) -> bpy.types.Object:
    bpy.context.scene.collection.objects.link(obj)
    return obj


def bones_of(obj: bpy.types.Object) -> bpy.types.Armature:
    data = obj.data
    assert isinstance(data, bpy.types.Armature)
    return data


def crate(name: str = "Crate") -> bpy.types.Object:
    """A 1 m cube standing on the origin, cut in three each way, with UVs, its front-top-right
    corner (+X, -Y, top) pulled to (0.5, -0.8, 1.2): asymmetric every way."""
    mesh = bpy.data.meshes.new(name)
    bm = bmesh.new()
    uv = bm.loops.layers.uv.new("UVMap")
    del uv
    _ = bmesh.ops.create_cube(bm, size=1.0, calc_uvs=True)
    bmesh.ops.translate(bm, verts=list(bm.verts), vec=(0.0, 0.0, 0.5))
    _ = bmesh.ops.subdivide_edges(bm, edges=list(bm.edges), cuts=2, use_grid_fill=True)
    corner = min(bm.verts, key=lambda v: (v.co.y, -v.co.z, -v.co.x))
    corner.co = (0.5, -0.8, 1.2)
    bm.to_mesh(mesh)
    bm.free()
    return link(bpy.data.objects.new(name, mesh))


def colorspace(image: bpy.types.Image, name: str) -> None:
    settings = image.colorspace_settings
    assert settings is not None
    settings.name = name  # pyright: ignore[reportAttributeAccessIssue] (the stub's enum lists only the default colour space)


def png(path: Path, color: tuple[float, float, float, float], size: int = 8) -> str:
    image = bpy.data.images.new(path.stem, size, size, alpha=True)
    colorspace(image, 'Non-Color')
    values = np.tile(np.array(color, dtype=np.float32), size * size)
    image.pixels.foreach_set(cast(Sequence[float], cast(object, values)))
    image.filepath_raw = str(path)
    image.file_format = 'PNG'
    image.save()
    bpy.data.images.remove(image)
    return str(path)


def pixel(path: Path) -> np.ndarray:
    image = bpy.data.images.load(str(path))
    try:
        colorspace(image, 'Non-Color')
        size = np.zeros(2, dtype=np.int32)
        image.size.foreach_get(size)
        values = np.zeros(int(size[0]) * int(size[1]) * 4, dtype=np.float32)
        image.pixels.foreach_get(values)
        return values[:4]
    finally:
        bpy.data.images.remove(image)


def rig_and_body() -> tuple[bpy.types.Object, bpy.types.Object]:
    """root > spine > arm (deform) and root > ctrl (not deform), at the origin; a box skinned to the
    deform bones, its front-top-right corner pulled out."""
    data = bpy.data.armatures.new("Rig")
    rig = link(bpy.data.objects.new("Rig", data))
    bpy.context.view_layer.objects.active = rig
    _ = bpy.ops.object.mode_set(mode='EDIT')
    root = data.edit_bones.new("root")
    root.head, root.tail = (0, 0, 0), (0, 0, 0.5)
    spine = data.edit_bones.new("spine")
    spine.head, spine.tail, spine.parent = (0, 0, 0.5), (0, 0, 1.2), root
    arm = data.edit_bones.new("arm")
    arm.head, arm.tail, arm.parent = (0, 0, 1.2), (0.6, 0, 1.2), spine
    ctrl = data.edit_bones.new("ctrl")
    ctrl.head, ctrl.tail, ctrl.parent, ctrl.use_deform = (0, -0.5, 0), (0, -0.5, 0.3), root, False
    _ = bpy.ops.object.mode_set(mode='OBJECT')
    mesh = bpy.data.meshes.new("Body")
    bm = bmesh.new()
    _ = bm.loops.layers.uv.new("UVMap")
    _ = bmesh.ops.create_cube(bm, size=1.0, calc_uvs=True)
    bmesh.ops.scale(bm, vec=(0.4, 0.3, 1.4), verts=list(bm.verts))
    bmesh.ops.translate(bm, verts=list(bm.verts), vec=(0.0, 0.0, 0.7))
    _ = bmesh.ops.subdivide_edges(bm, edges=list(bm.edges), cuts=3, use_grid_fill=True)
    corner = min(bm.verts, key=lambda v: (v.co.y, -v.co.z, -v.co.x))
    corner.co = (0.2, -0.35, 1.5)
    bm.to_mesh(mesh)
    bm.free()
    body = link(bpy.data.objects.new("Body", mesh))
    groups = {name: body.vertex_groups.new(name=name) for name in ("root", "spine", "arm")}
    for vertex in mesh.vertices:
        name = "root" if vertex.co.z < 0.5 else "spine" if vertex.co.z < 1.2 else "arm"
        groups[name].add([vertex.index], 1.0, 'REPLACE')
    modifier = body.modifiers.new("Armature", 'ARMATURE')
    assert isinstance(modifier, bpy.types.ArmatureModifier)
    modifier.object = rig
    return rig, body


def key_action(rig: bpy.types.Object, name: str, bone: str, last: int) -> bpy.types.Action:
    """An action turning ``bone`` about X between frame 1 and ``last``, then unassigned."""
    data = rig.animation_data or rig.animation_data_create()
    assert data is not None
    action = bpy.data.actions.new(name)
    action.use_fake_user = True
    data.action = action
    assert rig.pose is not None
    pose = rig.pose.bones[bone]
    pose.rotation_mode = 'XYZ'
    for frame, angle in ((1, 0.0), (last // 2, 0.6), (last, 0.0)):
        pose.rotation_euler = (angle, 0.0, 0.0)
        _ = pose.keyframe_insert("rotation_euler", frame=frame)
    data.action = None
    pose.rotation_euler = (0.0, 0.0, 0.0)
    return action


def crate_marker_telling(manifest_path: Path) -> bool:
    """Whether the main mesh of the export at ``manifest_path`` has a marker that shows a mirror."""
    manifest = json.loads(manifest_path.read_text())
    return bool(manifest["files"][0]["meshes"][0]["marker_telling"])


def checks_of(report: dict[str, Any], file: str, name: str) -> dict[str, Any]:
    found = [c for c in report["checks"] if c["file"] == file and c["check"] == name]
    assert len(found) == 1, (file, name, [(c["file"], c["check"]) for c in report["checks"]])
    return found[0]


#: A key left out of a file (``None`` is JSON's null).
DROPPED = object()

class Settings:
    """A stand-in for Unreal's static mesh LOD build settings (and, below, the mesh)."""

    values: dict[str, Any]

    def __init__(self, generate: bool = True) -> None:
        self.values = {"generate_lightmap_u_vs": generate, "dst_lightmap_index": 2}

    def set_editor_property(self, name: str, value: Any) -> None:
        self.values[name] = value


@final
class Mesh(Settings):
    def __init__(self) -> None:
        super().__init__()
        self.values = {"light_map_coordinate_index": 2}

    def get_name(self) -> str:
        return "SM_Crate"


@final
class Subsystem:
    """Unreal's StaticMeshEditorSubsystem, for a mesh whose levels have ``channels`` UV channels."""

    def __init__(self, channels: Sequence[int], generate: bool) -> None:
        self.channels = list(channels)
        self.settings = [Settings(generate) for _ in channels]

    def get_lod_count(self, _mesh: Mesh) -> int:
        return len(self.channels)

    def get_num_uv_channels(self, _mesh: Mesh, level: int) -> int:
        return self.channels[level]

    def get_lod_build_settings(self, _mesh: Mesh, level: int) -> Settings:
        return self.settings[level]

    def set_lod_build_settings(self, _mesh: Mesh, level: int, made: Settings) -> None:
        self.settings[level] = made


def run_lightmap_channel(text: str, channels: Sequence[int], generate: bool = True,
                         manifest: dict[str, Any] | None = None) -> tuple[Mesh, list[Settings], list[str]]:
    """The import script ``text``'s own ``set_lightmap_channel``, run against a stand-in for
    Unreal's API on a mesh whose levels have ``channels`` UV channels."""
    wanted = {"set_lightmap_channel", "LIGHTMASS_UV_CHANNELS"}
    kept: list[ast.stmt] = [node for node in ast.parse(text).body
                            if (isinstance(node, ast.FunctionDef) and node.name in wanted)
                            or (isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id in wanted
                                                                     for t in node.targets))]
    assert len(kept) == 2, "the script has no set_lightmap_channel"
    mesh, warnings, subsystem = Mesh(), list[str](), Subsystem(channels, generate)

    def editor_subsystem(_kind: object) -> Subsystem:
        return subsystem

    unreal = SimpleNamespace(StaticMeshEditorSubsystem=object, get_editor_subsystem=editor_subsystem,
                             log_warning=warnings.append)
    scope: dict[str, Any] = {"unreal": unreal, "MANIFEST": manifest or {}}
    exec(compile(ast.Module(body=kept, type_ignores=[]), "import_Crate.py", "exec"), scope)  # noqa: S102
    scope["set_lightmap_channel"](mesh)
    return mesh, subsystem.settings, warnings


def run_set_lods(text: str, plugin: bool) -> tuple[list[tuple[str, object]], list[str]]:
    """The import script ``text``'s own ``set_lods`` on a skeletal mesh of two levels, against a
    stand-in for Unreal 5.9's API (no ``lod_info`` for Python), with or without the plugin's
    ``AgentLodLibrary``: the calls it made and its warnings."""
    kept: list[ast.stmt] = [node for node in ast.parse(text).body
                            if isinstance(node, ast.FunctionDef) and node.name in ("set_lods", "_path")]
    assert len(kept) == 2, "the script has no set_lods"
    calls: list[tuple[str, object]] = []
    warnings: list[str] = []

    class Subsystem:
        def import_lod(self, _mesh: object, level: int, _file: str) -> int:
            calls.append(("import_lod", level))
            return level

    class Library:
        @staticmethod
        def set_screen_sizes(_mesh: object, sizes: Sequence[float]) -> bool:
            calls.append(("set_screen_sizes", list(sizes)))
            return True

    class SkeletalMesh:
        def get_name(self) -> str:
            return "SK_Hero"

        def get_editor_property(self, name: str) -> object:
            raise RuntimeError(f"SkeletalMesh: Failed to find property '{name}'")

    def editor_subsystem(_kind: object) -> Subsystem:
        return Subsystem()

    unreal = SimpleNamespace(SkeletalMeshEditorSubsystem=object, get_editor_subsystem=editor_subsystem,
                             log_warning=warnings.append)
    if plugin:
        unreal.AgentLodLibrary = Library
    manifest = {"lods": [{"level": 0, "screen_size": 1.0, "file": "SK_Hero.fbx"},
                         {"level": 1, "screen_size": 0.5, "file": "SK_Hero_LOD1.fbx"}]}
    scope: dict[str, Any] = {"unreal": unreal, "MANIFEST": manifest, "FOLDER": "/export", "os": os}
    exec(compile(ast.Module(body=kept, type_ignores=[]), "import_Hero.py", "exec"), scope)  # noqa: S102
    scope["set_lods"](SkeletalMesh(), "skeletal")
    return calls, warnings


def script_functions(text: str, *names: str) -> dict[str, Any]:
    """The import script ``text``'s own functions ``names``, compiled into a fresh scope (the
    caller fills in ``unreal``, ``MANIFEST`` and the rest)."""
    kept: list[ast.stmt] = [node for node in ast.parse(text).body
                            if isinstance(node, ast.FunctionDef) and node.name in names]
    assert len(kept) == len(names), f"the script lacks one of {names}"
    scope: dict[str, Any] = {}
    exec(compile(ast.Module(body=kept, type_ignores=[]), "import_asset.py", "exec"), scope)  # noqa: S102
    return scope


class Properties:
    """A stand-in for an Unreal object's editor properties; a property it was never given is a
    fresh ``Properties`` (FbxImportUI's import data objects)."""

    def __init__(self) -> None:
        self.values: dict[str, Any] = {}

    def set_editor_property(self, name: str, value: object) -> None:
        self.values[name] = value

    def get_editor_property(self, name: str) -> object:
        return self.values.setdefault(name, Properties())


class NotifyLibrary:
    """A stand-in for 5.9's AnimationLibrary on one sequence. Like UAnimSequenceBase::RefreshCacheData,
    it moves a notify off a track that already holds one at its time, to the next track that can
    take it or to a new numbered track."""

    def __init__(self) -> None:
        self.tracks: list[str] = []
        self.notifies: list[dict[str, Any]] = []  # track (index), time, kind, notify

    def _refresh(self) -> None:
        held: list[list[float]] = [[] for _ in self.tracks]
        for notify in sorted(self.notifies, key=lambda n: float(n["time"])):
            index = -1
            for offset in range(len(self.tracks)):
                index = (int(notify["track"]) + offset) % len(self.tracks)
                if all(abs(time - notify["time"]) > 1e-8 for time in held[index]):
                    break
            else:
                self.tracks.append(str(len(self.tracks) + 1))
                held.append([])
                index = len(self.tracks) - 1
            notify["track"] = index
            held[index].append(float(notify["time"]))

    def get_animation_notify_track_names(self, _sequence: object) -> list[str]:
        return list(self.tracks)

    def is_valid_anim_notify_track_name(self, _sequence: object, name: str) -> bool:
        return name in self.tracks

    def add_animation_notify_track(self, _sequence: object, name: str) -> None:
        if name not in self.tracks:
            self.tracks.append(name)

    def remove_animation_notify_events_by_track(self, _sequence: object, name: str) -> None:
        index = self.tracks.index(name)
        self.notifies = [n for n in self.notifies if n["track"] != index]
        self._refresh()

    def remove_animation_notify_track(self, _sequence: object, name: str) -> None:
        index = self.tracks.index(name)
        self.notifies = [n for n in self.notifies if n["track"] != index]
        for notify in self.notifies:
            if notify["track"] > index:
                notify["track"] -= 1
        del self.tracks[index]
        self._refresh()

    def add_animation_notify_event(self, _sequence: object, track: str, time: float, kind: str) -> Properties:
        notify = Properties()
        self.notifies.append({"track": self.tracks.index(track), "time": time, "kind": kind, "notify": notify})
        self._refresh()
        return notify

    def add_animation_notify_state_event(self, sequence: object, track: str, time: float, _duration: float,
                                         kind: str) -> Properties:
        return self.add_animation_notify_event(sequence, track, time, kind)


class ExportEnginesTest(unittest.TestCase):
    folder: Path

    @override
    def setUp(self) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        self.folder = Path(tempfile.mkdtemp(prefix="agent_export_test_"))
        self.addCleanup(shutil.rmtree, self.folder, True)

    def _textures(self) -> dict[str, str]:
        maps = self.folder / "baked"
        maps.mkdir()
        return {
            "base_color": png(maps / "bc.png", (0.8, 0.4, 0.2, 1.0)),
            "roughness": png(maps / "rough.png", (0.25, 0.25, 0.25, 1.0)),
            "metallic": png(maps / "metal.png", (1.0, 1.0, 1.0, 1.0)),
            "ao": png(maps / "ao.png", (0.5, 0.5, 0.5, 1.0)),
            "normal": png(maps / "n.png", (0.5, 0.5, 1.0, 1.0)),
        }

    def test_vat_ue5_export(self) -> None:
        """A VAT mesh (``vfx.export_vat``'s) exported with ``vat`` carries its textures and an engine
        manifest: its frames and layout, its UV map's channel in the file, and the matrices taking
        its object-space offsets and normals into Unreal's axes and units where the file puts it."""
        _ = bpy.ops.mesh.primitive_grid_add(x_subdivisions=4, y_subdivisions=4, size=2.0, location=(1.0, 0.0, 0.5),
                                            rotation=(0.0, 0.0, 0.5))
        flag = bpy.context.object
        assert flag is not None
        flag.name = "Flag"
        flag.scale = (2.0, 2.0, 2.0)
        wave = flag.modifiers.new("Wave", 'WAVE')
        assert isinstance(wave, bpy.types.WaveModifier)
        wave.height, wave.width, wave.speed = 0.3, 0.6, 0.1
        vat = vfx.export_vat(flag, frame_start=1, frame_end=4, out_dir=str(self.folder / "vat"))
        made = bpy.data.objects[vat["object"]]
        mesh = made.data
        assert isinstance(mesh, bpy.types.Mesh)
        out = self.folder / "ue"
        manifest = export.export_asset([made], target="UE5", out_dir=str(out), lods=False, vat=True)
        self.assertEqual(manifest["vat"], {"file": "Flag_VAT.vat.json", "position": "T_Flag_VAT_VATPos.exr",
                                           "normal": "T_Flag_VAT_VATNrm.exr"})
        engine = json.loads((out / "Flag_VAT.vat.json").read_text(encoding="utf-8"))
        self.assertEqual((engine["format"], engine["version"], engine["target"]), ("AGENT_VAT", 1, "UE5"))
        for key in ("mode", "vertex_count", "frame_count", "frame_start", "frame_end", "fps", "width", "height",
                    "rows_per_frame"):
            self.assertEqual(engine[key], vat[key], key)
        self.assertEqual(engine["uv_channel"], mesh.uv_layers.find("vat_index"))
        self.assertGreater(engine["uv_channel"], 0)  # the grid's own UVMap comes first
        self.assertEqual(engine["offset_bounds"], [vat["bounds_min"], vat["bounds_max"]])  # to frame it in an engine
        linear = np.array(made.matrix_world)[:3, :3]
        np.testing.assert_allclose(engine["offset_axes"], export.to_engine("UE5") @ linear, atol=1e-9)
        axes = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]])
        np.testing.assert_allclose(engine["normal_axes"], axes @ np.linalg.inv(linear).T, atol=1e-9)
        for key, suffix in (("position", "VATPos"), ("normal", "VATNrm")):
            self.assertEqual((out / f"T_Flag_VAT_{suffix}.exr").read_bytes(),
                             (self.folder / "vat" / vat[key]["exr"]).read_bytes())
        # Exported again without it, the VAT files go.
        again = export.export_asset([made], target="UE5", out_dir=str(out), lods=False)
        self.assertNotIn("vat", again)
        self.assertFalse((out / "Flag_VAT.vat.json").exists())
        self.assertFalse((out / "T_Flag_VAT_VATPos.exr").exists())

        _ = bpy.ops.mesh.primitive_cube_add()
        plain = bpy.context.object
        assert plain is not None
        cases: list[tuple[dict[str, Any], type[Exception], str]] = [
            ({"vat": "yes"}, TypeError, "vat"),
            ({"target": "UNITY"}, ValueError, "vat: only UE5"),
            ({"objects": [plain]}, ValueError, "vat: .*export_vat"),
            ({"objects": [made, plain]}, ValueError, "vat: .*one mesh"),
        ]
        for change, error, pattern in cases:
            with self.subTest(change=change):
                arguments: dict[str, Any] = {"objects": [made], "target": "UE5", "out_dir": str(self.folder / "no"),
                                             "lods": False, "vat": True, **change}
                with self.assertRaisesRegex(error, pattern):
                    _ = export.export_asset(**arguments)
                self.assertFalse((self.folder / "no").exists())
        Path(vat["manifest"]).unlink()
        with self.assertRaisesRegex(ValueError, "vat: .*manifest"):
            _ = export.export_asset([made], target="UE5", out_dir=str(self.folder / "no"), lods=False, vat=True)

    def test_static_mesh_ue5_roundtrip(self) -> None:
        obj = crate()
        _ = export.make_lods(obj, ratios=(1.0, 0.5))
        _ = export.make_collision(obj, kind="BOX")
        out = self.folder / "ue"
        manifest = export.export_asset([obj], target="UE5", out_dir=str(out), textures=self._textures(),
                                       sockets=[{"name": "Handle", "location": (0.0, 0.0, 1.2)}])
        for name in ("SM_Crate.fbx", "SM_Crate_LOD1.fbx", "T_Crate_BC.png", "T_Crate_N.png", "T_Crate_ORM.png",
                     "import_Crate.py", "manifest.json"):
            self.assertTrue((out / name).is_file(), name)
        self.assertEqual([p.name for p in out.iterdir() if p.name.startswith(".")], [])  # no staging left
        self.assertEqual([c["name"] for c in manifest["collision"]], ["UBX_Crate_00"])
        self.assertEqual([s["node"] for s in manifest["sockets"]], ["SOCKET_Handle"])
        self.assertEqual([lod["level"] for lod in manifest["lods"]], [0, 1])
        main = manifest["files"][0]
        self.assertEqual(main["path"], "SM_Crate.fbx")
        self.assertIn("UBX_Crate_00", main["nodes"])
        self.assertIn("SOCKET_Handle", main["nodes"])
        # Blender's front (-Y) is Unreal's +Y; 1 m is 100 units: the pulled corner lands at (50, 80, 120).
        np.testing.assert_allclose(main["meshes"][0]["marker"], (50.0, 80.0, 120.0), atol=1e-6)
        self.assertEqual(manifest["axes"]["front"], [0.0, 1.0, 0.0])

        report = export.verify(manifest["manifest_path"])
        self.assertTrue(report["ok"], report["failed"])
        size = checks_of(report, "SM_Crate.fbx", "scale Crate")["found"]
        np.testing.assert_allclose(size, (100.0, 130.0, 120.0), atol=1e-3)
        self.assertTrue(checks_of(report, "SM_Crate.fbx", "units")["ok"])
        self.assertEqual(checks_of(report, "", "lod count")["found"], 2)
        self.assertEqual(checks_of(report, "SM_Crate.fbx", "hull count")["found"], 1)
        # The scene is as it was: names, selection.
        self.assertEqual(obj.name, "Crate")
        self.assertIsNotNone(bpy.data.objects.get("Crate_LOD1"))

        # A file in metres (UnitScaleFactor 100) reads right only with Convert Scene Unit on: refused.
        for o in bpy.context.view_layer.objects:
            o.select_set(o is obj)
        _ = bpy.ops.export_scene.fbx(filepath=str(out / "SM_Crate.fbx"), use_selection=True, apply_unit_scale=True,
                                     apply_scale_options='FBX_SCALE_UNITS', use_triangles=True, bake_anim=False)
        failed = {c["check"] for c in export.verify(manifest["manifest_path"])["failed"]}
        self.assertIn("units", failed)
        # A marker where a mirrored import would put it is caught.
        bad = json.loads((out / "manifest.json").read_text())
        marker = bad["files"][1]["meshes"][0]["marker"]
        bad["files"][1]["meshes"][0]["marker"] = [marker[0], -marker[1], marker[2]]
        (out / "mirrored.json").write_text(json.dumps(bad))
        failed = {(c["file"], c["check"]) for c in export.verify(str(out / "mirrored.json"))["failed"]}
        self.assertIn(("SM_Crate_LOD1.fbx", "forward Crate_LOD1"), failed)

    def test_rename_keeps_helpers(self) -> None:
        obj = crate()
        _ = export.make_collision(obj, kind="BOX")
        _ = export.make_lods(obj, ratios=(1.0, 0.5))
        naming = [i for i in export.check([obj], target="UE5") if i.code == "NAMING"]
        _ = export.fix(naming)
        self.assertEqual(obj.name, "SM_Crate")
        hull = bpy.data.objects.get("UBX_SM_Crate_00")
        assert hull is not None
        self.assertEqual(hull["agent_collision"]["of"], "SM_Crate")
        level = bpy.data.objects.get("SM_Crate_LOD1")
        assert level is not None
        self.assertEqual(level["agent_lod"]["of"], "SM_Crate")
        manifest = export.export_asset(obj, target="UE5", out_dir=str(self.folder / "renamed"))
        self.assertEqual(manifest["files"][0]["path"], "SM_Crate.fbx")  # the prefix is not doubled
        self.assertEqual([c["name"] for c in manifest["collision"]], ["UBX_SM_Crate_00"])
        self.assertTrue(export.verify(manifest["manifest_path"])["ok"])

    def test_animation_export_keeps_the_pose(self) -> None:
        """Exporting actions plays each on the rig; the pose it had (set by hand, no action) comes
        back afterwards, not the last frame the export played."""
        rig, body = rig_and_body()
        _ = key_action(rig, "Wave", "arm", 21)
        assert rig.pose is not None
        rig.pose.bones["arm"].rotation_euler = (0.3, 0.2, 0.1)
        rig.pose.bones["spine"].location = (0.0, 0.02, 0.0)
        before = {bone.name: np.array(bone.matrix_basis) for bone in rig.pose.bones}
        _ = export.export_asset([body], target="UE5", out_dir=str(self.folder / "posed"), animations=["Wave"])
        for bone in rig.pose.bones:
            np.testing.assert_allclose(np.array(bone.matrix_basis), before[bone.name], atol=1e-6, err_msg=bone.name)

    def test_skeletal_with_split_animations(self) -> None:
        rig, body = rig_and_body()
        _ = key_action(rig, "Walk", "spine", 31)
        _ = key_action(rig, "Wave", "arm", 21)
        _ = export.add_socket(rig, "Weapon", bone="arm", location=(0.0, 0.1, 0.0))
        scene = bpy.context.scene
        frames = (scene.frame_start, scene.frame_end)
        out = self.folder / "skeletal"
        manifest = export.export_asset([body], target="UE5", out_dir=str(out), animations=["Walk", "Wave"])
        self.assertEqual(manifest["kind"], "skeletal")
        self.assertEqual([a["file"] for a in manifest["animations"]], ["A_Walk.fbx", "A_Wave.fbx"])
        self.assertEqual([a["frames"] for a in manifest["animations"]], [31, 21])
        weapon = manifest["sockets"][0]
        self.assertEqual((weapon["name"], weapon["bone"]), ("Weapon", "arm"))
        np.testing.assert_allclose(weapon["location"], (0.0, -10.0, 0.0), atol=1e-6)
        main = manifest["files"][0]
        self.assertEqual(main["bones"], {"count": 3, "roots": ["root"]})  # ctrl deforms nothing
        self.assertNotIn("SOCKET_Weapon", main["nodes"])  # bone sockets come from the import script
        report = export.verify(manifest["manifest_path"])
        self.assertTrue(report["ok"], report["failed"])
        for file, count in (("A_Walk.fbx", 31), ("A_Wave.fbx", 21)):
            self.assertEqual(checks_of(report, file, "frames")["found"], count)
            self.assertTrue(checks_of(report, file, "no mesh")["ok"])
            self.assertEqual(checks_of(report, file, "root bone")["found"], ["root"])
            self.assertTrue(checks_of(report, file, "armature node")["ok"])
        # Put back: names, the action, the frame range.
        self.assertEqual(rig.name, "Rig")
        assert rig.animation_data is not None
        self.assertIsNone(rig.animation_data.action)
        self.assertEqual((scene.frame_start, scene.frame_end), frames)

        # Blender's own importer: an action file has a skeleton and the action, no mesh.
        bpy.ops.wm.read_factory_settings(use_empty=True)
        _ = bpy.ops.import_scene.fbx(filepath=str(out / "A_Walk.fbx"))
        self.assertEqual([o.type for o in bpy.data.objects if o.type == 'MESH'], [])
        armatures = [o for o in bpy.data.objects if o.type == 'ARMATURE']
        self.assertEqual(len(armatures), 1)
        self.assertEqual(sorted(b.name for b in bones_of(armatures[0]).bones), ["arm", "root", "spine"])
        data = armatures[0].animation_data
        assert data is not None and data.action is not None
        start, end = data.action.frame_range
        self.assertEqual(round(end - start) + 1, 31)

    def test_smear_rides_in_its_action(self) -> None:
        """An action that keys a mesh's shape keys (``combat.smear``'s slot) writes that mesh in its
        file too, its keys playing the action, so Unreal reads the curve into the sequence; the
        file's curve is non-zero on exactly the smear's frames. Other actions stay skeleton-only,
        and the shape keys are as before afterwards."""
        rig, body = rig_and_body()
        slash = key_action(rig, "Slash", "arm", 21)
        _ = key_action(rig, "Walk", "spine", 31)
        self.assertEqual(combat.smear(body, rig, slash, frames=[9, 10, 11]), "smear")
        mesh = body.data
        assert isinstance(mesh, bpy.types.Mesh) and mesh.shape_keys is not None
        keys = mesh.shape_keys
        self.assertIsNone(keys.animation_data)
        values = [block.value for block in keys.key_blocks]
        out = self.folder / "smear"
        manifest = export.export_asset([body], target="UE5", out_dir=str(out), animations=["Slash", "Walk"])
        animations = {a["action"]: a for a in manifest["animations"]}
        self.assertEqual(animations["Slash"]["morph_curves"], ["smear"])
        self.assertNotIn("morph_curves", animations["Walk"])
        files = {f["path"]: f for f in manifest["files"]}
        self.assertIn("Body", files["A_Slash.fbx"]["nodes"])
        self.assertEqual([m["node"] for m in files["A_Slash.fbx"]["meshes"]], ["Body"])
        self.assertEqual(files["A_Walk.fbx"]["meshes"], [])
        report = export.verify(manifest["manifest_path"])
        self.assertTrue(report["ok"], report["failed"])
        self.assertTrue(checks_of(report, "A_Slash.fbx", "meshes")["ok"])
        self.assertTrue(checks_of(report, "A_Slash.fbx", "morph curve smear")["ok"])
        # A flat curve shows the smear never (a constant curve was once written): a failed check.
        def flattened(file: str) -> Any:
            scene = read_file(file)  # the same reader verify uses
            return dataclasses.replace(scene, morph_curves={name: [(t, 0.0) for t, _ in keys]
                                                            for name, keys in scene.morph_curves.items()})

        with mock.patch.object(engines, "read_file", flattened):
            flat = export.verify(manifest["manifest_path"])
        self.assertFalse(checks_of(flat, "A_Slash.fbx", "morph curve smear")["ok"])
        self.assertFalse(flat["ok"])
        self.assertTrue(checks_of(report, "A_Walk.fbx", "no mesh")["ok"])
        scene = read_file(out / "A_Slash.fbx")
        self.assertEqual(scene.morph_curves.keys(), {"smear"})
        fps = scene.fps or float(manifest["fps"])
        start = scene.animations[0][1]
        shown = sorted({round((t - start) * fps) + 1 for t, value in scene.morph_curves["smear"] if value > 0.0})
        self.assertEqual(shown, [9, 10, 11])
        self.assertTrue(all(abs(value - 100.0) < 1e-3 for _, value in scene.morph_curves["smear"] if value > 0.0))
        self.assertEqual(read_file(out / "A_Walk.fbx").morph_curves, {})
        # Put back: the shape keys play nothing, their values as they were.
        self.assertIsNone(keys.animation_data)
        self.assertEqual([block.value for block in keys.key_blocks], values)

        # Refused before anything is written: a material linked to the object (the exporter would
        # write a copy of the mesh, whose keys play nothing), shape keys in NLA tweak mode.
        mesh.materials.append(bpy.data.materials.new("Skin"))
        body.material_slots[0].link = 'OBJECT'
        body.material_slots[0].material = bpy.data.materials.new("Skin.Object")
        with self.assertRaisesRegex(ValueError, "'Body' has a material linked to the object"):
            _ = export.export_asset([body], target="UE5", out_dir=str(self.folder / "linked"), animations=["Slash"])
        self.assertFalse((self.folder / "linked").exists())
        self.assertIsNone(keys.animation_data)
        body.material_slots[0].link = 'DATA'
        data = keys.animation_data_create()
        assert data is not None
        strip = data.nla_tracks.new().strips.new("Slash", 1, slash)
        strip.select = True
        data.use_tweak_mode = True
        self.assertTrue(data.use_tweak_mode)
        with self.assertRaisesRegex(ValueError, "'Body''s shape keys are in NLA tweak mode"):
            _ = export.export_asset([body], target="UE5", out_dir=str(self.folder / "tweak"), animations=["Slash"])
        self.assertFalse((self.folder / "tweak").exists())
        # A Unity or Godot export leaves the smear out of its action files.
        data.use_tweak_mode = False
        unity = export.export_asset([body], target="UNITY", out_dir=str(self.folder / "unity"), animations=["Slash"])
        self.assertNotIn("morph_curves", unity["animations"][0])

    def test_export_refuses_layers(self) -> None:
        rig, body = rig_and_body()
        walk = key_action(rig, "Walk", "spine", 31)
        assert rig.animation_data is not None
        rig.animation_data.action = walk
        _ = anim_layers.add_layer(rig, "Sway")
        _ = anim_layers.key(rig, "Sway", 10, {"spine": {"location": (0.0, 0.0, 0.2)}})
        out = self.folder / "layered"
        with self.assertRaisesRegex(ValueError, r"'Rig\|Sway' is an animation layer of 'Rig': merge it with "
                                                r"agent\.anim_layers\.merge first"):
            _ = export.export_asset([body], target="UE5", out_dir=str(out), animations=["Rig|Sway"])
        for animations in (None, ["Walk"]):  # the base alone, under a layer that plays
            with self.subTest(animations=animations), self.assertRaisesRegex(ValueError, "'Walk'.*Sway.*merge.*first"):
                _ = export.export_asset([body], target="UE5", out_dir=str(out), animations=animations)
        self.assertFalse(out.exists())
        _ = anim_layers.set_layer(rig, "Sway", mute=True)  # a muted layer plays nothing: the base alone is right
        manifest = export.export_asset([body], target="UE5", out_dir=str(self.folder / "muted"))
        self.assertEqual([a["file"] for a in manifest["animations"]], ["A_Walk.fbx"])
        _ = anim_layers.set_layer(rig, "Sway", mute=False)
        played = anim_layers.evaluate(rig, 10)["spine"]
        merged = anim_layers.merge(rig)
        self.assertEqual(merged.name, "Walk")
        assert_close = np.testing.assert_allclose
        assert_close(anim_layers.evaluate(rig, 10)["spine"]["location"], played["location"], atol=1e-6)
        manifest = export.export_asset([body], target="UE5", out_dir=str(out))
        self.assertEqual([a["file"] for a in manifest["animations"]], ["A_Walk.fbx"])
        self.assertEqual([a["frames"] for a in manifest["animations"]], [31])

    def test_export_layer_guard_edges(self) -> None:
        rig, body = rig_and_body()
        walk = key_action(rig, "Walk", "spine", 31)
        assert rig.animation_data is not None
        rig.animation_data.action = walk
        _ = anim_layers.add_layer(rig, "Sway")
        _ = anim_layers.key(rig, "Sway", 10, {"spine": {"location": (0.0, 0.0, 0.2)}})
        _ = anim_layers.set_layer(rig, "Sway", mute=True)  # on Rig, Walk plays alone
        copy = bpy.data.actions["Rig|Sway"].copy()
        assert isinstance(copy, bpy.types.Action)
        copy.name, copy.use_fake_user = "SwayCopy", True
        out = self.folder / "guard"
        with self.assertRaisesRegex(ValueError, "'SwayCopy' is a copy of animation layer 'Sway'.*merge"):
            _ = export.export_asset([body], target="UE5", out_dir=str(out), animations=["SwayCopy"])
        # Another rig, listed first, plays a layer over the same Walk: Rig's own layers are what count.
        twin = link(bpy.data.objects.new("A_Twin", rig.data))
        bpy.context.view_layer.update()  # gives the new object its pose
        animation = twin.animation_data_create()
        assert animation is not None
        animation.action = walk
        _ = anim_layers.add_layer(twin, "Lift")
        _ = anim_layers.key(twin, "Lift", 10, {"spine": {"location": (0.0, 0.0, 0.3)}})
        manifest = export.export_asset([body], target="UE5", out_dir=str(out))
        self.assertEqual([a["file"] for a in manifest["animations"]], ["A_Walk.fbx"])  # no layer, no copy of one
        _ = anim_layers.set_layer(twin, "Lift", mute=True)
        _ = anim_layers.set_layer(rig, "Sway", mute=False)
        with self.assertRaisesRegex(ValueError, "'Walk'.*'Rig'.*Sway.*merge"):
            _ = export.export_asset([body], target="UE5", out_dir=str(out), animations=["Walk"])
        _ = anim_layers.set_layer(rig, "Sway", mute=True)
        extra = key_action(rig, "Extra", "arm", 11)  # a track of the rig's own, playing over Walk
        track = rig.animation_data.nla_tracks.new()
        track.name = "Extra"
        _ = track.strips.new("Extra", 1, extra)
        with self.assertRaisesRegex(ValueError, "'Walk'.*Extra.*merge"):
            _ = export.export_asset([body], target="UE5", out_dir=str(out), animations=["Walk"])

    def test_ue5_several_root_bones_get_a_root(self) -> None:
        """Blender's FBX importer turns an Unreal mannequin's ``root`` bone into the armature
        object, leaving the bones under it as several roots; a UE5 export names the armature node
        ``root`` again, which Unreal keeps as the one root bone."""
        rig, body = rig_and_body()
        data = bones_of(rig)
        bpy.context.view_layer.objects.active = rig
        _ = bpy.ops.object.mode_set(mode='EDIT')
        data.edit_bones["spine"].parent = None
        _ = bpy.ops.object.mode_set(mode='OBJECT')
        out = self.folder / "roots"

        def codes(target: str) -> set[str]:
            return {i.code for i in export.check([rig, body], target=target)}

        # A bone already called root (Unreal's names ignore case) would clash with the node: refused.
        self.assertIn("MULTIPLE_ROOT_BONES", codes("UE5"))
        with self.assertRaisesRegex(ValueError, "root bones"):
            _ = export.export_asset([body], target="UE5", out_dir=str(out), animations=False)
        data.bones["root"].name = "Hips"
        if "root" in body.vertex_groups:
            body.vertex_groups["root"].name = "Hips"
        self.assertNotIn("MULTIPLE_ROOT_BONES", codes("UE5"))
        self.assertIn("MULTIPLE_ROOT_BONES", codes("UNITY"))
        token = scene_scale.freeze_rigs([rig])
        with self.assertRaisesRegex(ValueError, "thaw_rigs first"):
            _ = export.export_asset([body], target="UE5", out_dir=str(out), animations=False)
        self.assertEqual(scene_scale.thaw_rigs(token), 2)  # the mesh and its rig
        scene = bpy.context.scene
        scene.frame_set(1, subframe=0.5)
        manifest = export.export_asset([body], target="UE5", out_dir=str(out), animations=False)
        self.assertEqual((scene.frame_current, scene.frame_subframe), (1, 0.5))
        main = manifest["files"][0]
        self.assertEqual(main["armature_node"], "root")
        self.assertEqual(main["bones"]["roots"], ["Hips", "spine"])
        report = export.verify(manifest["manifest_path"])
        self.assertTrue(report["ok"], report["failed"])
        self.assertTrue(checks_of(report, Path(main["path"]).name, "armature node")["ok"])
        self.assertEqual(rig.name, "Rig")

        # A root with nothing deforming under it is not in the file (deform bones only): one root
        # there, so nothing to refuse and no root node above it (Unreal would add it as a bone).
        bpy.context.view_layer.objects.active = rig
        _ = bpy.ops.object.mode_set(mode='EDIT')
        data.edit_bones["spine"].parent = data.edit_bones["Hips"]
        target = data.edit_bones.new("ik_target")
        target.head, target.tail, target.use_deform = (0.0, 0.5, 0.0), (0.0, 0.5, 0.3), False
        _ = bpy.ops.object.mode_set(mode='OBJECT')
        self.assertFalse(export.checks.ue_root_node(data))
        self.assertEqual(export.checks.file_roots(data, "FBX"), ["Hips"])
        for engine in export.TARGETS:
            self.assertNotIn("MULTIPLE_ROOT_BONES", codes(engine))
        manifest = export.export_asset([body], target="UE5", out_dir=str(out), animations=False)
        main = manifest["files"][0]
        self.assertEqual((main["armature_node"], main["bones"]["roots"]), ("Armature", ["Hips"]))
        self.assertTrue(export.verify(manifest["manifest_path"])["ok"])
        # glTF also keeps a bone an exported object rides: then it is a second root there only.
        socket = bpy.data.objects.new("grip", None)
        bpy.context.scene.collection.objects.link(socket)
        socket.parent, socket.parent_type, socket.parent_bone = rig, 'BONE', "ik_target"
        self.assertEqual(export.checks.file_roots(data, "GLTF", ["ik_target"]), ["Hips", "ik_target"])
        self.assertIn("MULTIPLE_ROOT_BONES", {i.code for i in export.check([rig, body, socket], target="GODOT")})
        self.assertNotIn("MULTIPLE_ROOT_BONES", {i.code for i in export.check([rig, body, socket], target="UE5")})
        self.assertIn("MULTIPLE_ROOT_BONES", {i.code for i in export.check([rig, body], target="GODOT",
                                                                           socket_bones=["ik_target"])})
        # The export asks for such a socket: refused before anything is made.
        before = set(bpy.data.objects)
        with self.assertRaisesRegex(ValueError, "root bones"):
            _ = export.export_asset([body], target="GODOT", out_dir=str(self.folder / "godot"), animations=False,
                                    sockets=[{"name": "muzzle", "location": (0.0, 0.0, 0.1), "bone": "ik_target"}])
        self.assertEqual(set(bpy.data.objects), before)

    def test_guards_keep_scene_and_folder_sound(self) -> None:
        obj = crate()
        out = self.folder / "guards"
        # A bad socket is caught before the LOD levels it came with are made.
        with self.assertRaises(ValueError):
            _ = export.export_asset([obj], target="GODOT", out_dir=str(out), lods=(1.0, 0.5),
                                    sockets=[{"name": "not a name"}])
        self.assertIsNone(bpy.data.objects.get("Crate_LOD1"))
        with self.assertRaises(TypeError):
            _ = export.export_asset([obj], target="GODOT", out_dir=str(out), check_first=cast(bool, cast(object, "false")))
        units = bpy.context.scene.unit_settings
        units.scale_length = 0.01
        with self.assertRaisesRegex(ValueError, "Unit Scale"):
            _ = export.export_asset([obj], target="GODOT", out_dir=str(out))
        units.scale_length = 1.0
        self.assertFalse(out.exists())

        # An unselectable object is exported all the same and stays unselectable.
        obj.hide_select = True
        manifest = export.export_asset([obj], target="GODOT", out_dir=str(out), lods=(1.0, 0.5, 0.25))
        self.assertTrue(obj.hide_select)
        self.assertTrue(export.verify(manifest["manifest_path"])["ok"])
        self.assertTrue((out / "Crate_LOD2.glb").is_file())
        # Again with one level fewer: the dropped level's file goes.
        manifest = export.export_asset([obj], target="GODOT", out_dir=str(out), lods=(1.0, 0.5))
        self.assertFalse((out / "Crate_LOD2.glb").exists())
        self.assertTrue(export.verify(manifest["manifest_path"])["ok"])
        # Another asset's export does not go into the same folder.
        with self.assertRaisesRegex(ValueError, "own folder"):
            _ = export.export_asset([crate("Barrel")], target="GODOT", out_dir=str(out), lods=False)
        self.assertEqual(json.loads((out / "manifest.json").read_text())["name"], "Crate")

        # Malformed manifests are refused; a damaged file is a failed check.
        bad = json.loads((out / "manifest.json").read_text())
        bad["files"][0]["path"] = "../Crate.glb"
        (out / "escape.json").write_text(json.dumps(bad))
        with self.assertRaisesRegex(ValueError, "file name"):
            _ = export.verify(str(out / "escape.json"))
        bad["files"] = [f for f in bad["files"] if f["role"] != "mesh"]
        (out / "meshless.json").write_text(json.dumps(bad))
        with self.assertRaisesRegex(ValueError, "no mesh file"):
            _ = export.verify(str(out / "meshless.json"))
        # A sound GLB container whose mesh points at accessors the file lacks.
        document = json.dumps({"asset": {"version": "2.0"}, "nodes": [{"name": "Crate_LOD1", "mesh": 0}],
                               "meshes": [{"primitives": [{"attributes": {"POSITION": 0}}]}]}).encode()
        document += b" " * (-len(document) % 4)
        (out / "Crate_LOD1.glb").write_bytes(struct.pack("<4sII", b"glTF", 2, 20 + len(document))
                                             + struct.pack("<I4s", len(document), b"JSON") + document)
        report = export.verify(manifest["manifest_path"])
        self.assertIn(("Crate_LOD1.glb", "readable"), {(c["file"], c["check"]) for c in report["failed"]})

        # A plain cube's marker cannot show a mirror, and the report says so.
        mesh = bpy.data.meshes.new("Cube")
        bm = bmesh.new()
        _ = bmesh.ops.create_cube(bm, size=1.0)
        bm.to_mesh(mesh)
        bm.free()
        cube = link(bpy.data.objects.new("Cube", mesh))
        manifest = export.export_asset([cube], target="GODOT", out_dir=str(self.folder / "cube"), lods=False)
        self.assertFalse(manifest["files"][0]["meshes"][0]["marker_telling"])
        self.assertTrue(crate_marker_telling(self.folder / "guards" / "manifest.json"))
        forward = checks_of(export.verify(manifest["manifest_path"]), "Cube.glb", "forward Cube")
        self.assertIn("cannot see", forward["message"])

    def test_tweak_mode_is_refused_and_scene_restored(self) -> None:
        rig, body = rig_and_body()
        walk = key_action(rig, "Walk", "spine", 11)
        data = rig.animation_data
        assert data is not None
        track = data.nla_tracks.new()
        strip = track.strips.new("Walk", 1, walk)
        strip.select = track.select = True
        data.use_tweak_mode = True
        self.assertTrue(data.use_tweak_mode)
        frames = (bpy.context.scene.frame_start, bpy.context.scene.frame_end)
        with self.assertRaisesRegex(ValueError, "tweak mode"):
            _ = export.export_asset([body], target="UE5", out_dir=str(self.folder / "tweak"), animations=["Walk"])
        self.assertEqual(rig.name, "Rig")  # named "Armature" for the export, then back
        self.assertTrue(data.use_tweak_mode)
        self.assertEqual((bpy.context.scene.frame_start, bpy.context.scene.frame_end), frames)
        self.assertFalse((self.folder / "tweak" / "manifest.json").exists())

    def test_godot_gltf_roundtrip(self) -> None:
        obj = crate()
        hulls = export.make_collision(obj, kind="CONVEX")
        out = self.folder / "godot"
        manifest = export.export_asset([obj], target="GODOT", out_dir=str(out), lods=(1.0, 0.5))
        for name in ("Crate.glb", "Crate_LOD1.glb", "manifest.json"):
            self.assertTrue((out / name).is_file(), name)
        # Godot's import hint: convex collision shapes only.
        self.assertEqual([c["name"] for c in manifest["collision"]],
                         [f"UCX_Crate_{i:02d}-convcolonly" for i in range(len(hulls))])
        # glTF and Godot: Y up, models facing +Z: Blender's (x, y, z) is (x, z, -y), in metres.
        np.testing.assert_allclose(manifest["files"][0]["meshes"][0]["marker"], (0.5, 1.2, 0.8), atol=1e-6)
        report = export.verify(manifest["manifest_path"])
        self.assertTrue(report["ok"], report["failed"])
        np.testing.assert_allclose(checks_of(report, "Crate.glb", "scale Crate")["found"], (1.0, 1.2, 1.3), atol=1e-5)
        self.assertEqual(checks_of(report, "Crate.glb", "hull count")["found"], len(hulls))
        self.assertEqual(obj.name, "Crate")
        self.assertIsNotNone(bpy.data.objects.get("UCX_Crate_00"))

        # A skinned asset with an action file.
        rig, body = rig_and_body()
        _ = key_action(rig, "Walk", "spine", 31)
        manifest = export.export_asset(body, target="GODOT", out_dir=str(self.folder / "godot_rig"))
        self.assertEqual([a["file"] for a in manifest["animations"]], ["Body@Walk.glb"])
        report = export.verify(manifest["manifest_path"])
        self.assertTrue(report["ok"], report["failed"])
        self.assertEqual(checks_of(report, "Body@Walk.glb", "frames")["found"], 31)
        self.assertEqual(checks_of(report, "Body.glb", "bone count")["found"], 3)

    def test_unity_mask_map_packing(self) -> None:
        obj = crate()
        _ = export.make_lods(obj, ratios=(1.0, 0.5))
        _ = export.make_collision(obj, kind="BOX")
        out = self.folder / "unity"
        manifest = export.export_asset([obj], target="UNITY", out_dir=str(out), textures=self._textures())
        self.assertEqual(manifest["textures"], {"Albedo": "Crate_Albedo.png", "Normal": "Crate_Normal.png",
                                                "MaskMap": "Crate_MaskMap.png"})
        # HDRP mask map: metallic, occlusion, detail mask, smoothness (1 - roughness).
        np.testing.assert_allclose(pixel(out / "Crate_MaskMap.png"), (1.0, 0.5, 1.0, 0.75), atol=1.5 / 255)
        np.testing.assert_allclose(pixel(out / "Crate_Normal.png")[:3], (0.5, 0.5, 1.0), atol=1.5 / 255)
        main = manifest["files"][0]
        self.assertEqual(main["path"], "Crate.fbx")
        self.assertIn("Crate_LOD0", main["nodes"])  # Unity's LOD Group naming
        self.assertIn("Crate_LOD1", main["nodes"])
        self.assertEqual([f["path"] for f in manifest["files"] if f["role"] == "collision"], ["Crate_Collision.fbx"])
        # Unity: Y up, Z forward, left-handed: Blender's (x, y, z) is (-x, z, -y), in metres.
        np.testing.assert_allclose(main["meshes"][0]["marker"], (-0.5, 1.2, 0.8), atol=1e-6)
        report = export.verify(manifest["manifest_path"])
        self.assertTrue(report["ok"], report["failed"])
        np.testing.assert_allclose(checks_of(report, "Crate.fbx", "scale Crate_LOD0")["found"], (1.0, 1.2, 1.3),
                                   atol=1e-5)
        self.assertEqual(checks_of(report, "", "lod count")["found"], 2)
        self.assertEqual(obj.name, "Crate")

    def test_ue_script_compiles(self) -> None:
        obj = crate()
        _ = export.make_lods(obj, ratios=(1.0, 0.5, 0.25))
        out = self.folder / "script"
        manifest = export.export_asset([obj], target="UE5", out_dir=str(out), textures=self._textures())
        text = (out / "import_Crate.py").read_text()
        code = compile(text, "import_Crate.py", "exec")
        self.assertIsNotNone(code)
        tree = ast.parse(text)
        assigned = {target.id: node.value for node in tree.body if isinstance(node, ast.Assign)
                    for target in node.targets if isinstance(target, ast.Name)}
        embedded = ast.literal_eval(assigned["MANIFEST"])
        on_disk = json.loads((out / "manifest.json").read_text())
        self.assertEqual(json.loads(json.dumps(embedded)), on_disk)
        self.assertEqual(ast.literal_eval(assigned["DESTINATION"]), "/Game/Crate")
        for needed in ("import unreal", "FBXIT_STATIC_MESH", "set_lods_with_notification", "import_lod",
                       "TC_NORMALMAP", "set_material_instance_texture_parameter_value"):
            self.assertIn(needed, text)
        self.assertEqual([lod["screen_size"] for lod in manifest["lods"]], [1.0, 0.5 ** 0.5, 0.5])

    def test_ue_script_sets_lightmap_channel(self) -> None:
        """Unreal picks the lightmap channel on a first import only; a re-export that replaces the
        mesh with more UV channels kept the old one and its lightmap UVs overwrote the toon face
        mask (gap list 5's Phase B validation). The script puts it on the first free channel, or,
        past Lightmass's 4 channels (Unreal clamps the mesh's lightmap index to 3: the Phase B fix's
        Unreal run), generates none."""
        obj = crate()
        out = self.folder / "lightmap"
        _ = export.export_asset([obj], target="UE5", out_dir=str(out), textures=self._textures())
        text = (out / "import_Crate.py").read_text()
        main = next(node for node in ast.parse(text).body if isinstance(node, ast.FunctionDef) and node.name == "main")
        self.assertIn("set_lightmap_channel(mesh)", ast.unparse(main))

        def run(channels: Sequence[int], generate: bool = True) -> tuple[Mesh, list[Settings], list[str]]:
            return run_lightmap_channel(text, channels, generate)

        # The face mask on channel 2 of 3; Phase A's import left the lightmap on 2.
        mesh, settings, warnings = run([3, 3])
        self.assertEqual(mesh.values["light_map_coordinate_index"], 3)
        self.assertEqual([s.values["dst_lightmap_index"] for s in settings], [3, 3])
        self.assertTrue(all(s.values["generate_lightmap_u_vs"] for s in settings))
        self.assertEqual(warnings, [])
        # A level with fewer channels still gets the channel the mesh's lightmap index names.
        mesh, settings, _ = run([3, 2])
        self.assertEqual((mesh.values["light_map_coordinate_index"], [s.values["dst_lightmap_index"] for s in settings]),
                         (3, [3, 3]))
        # An earlier import of 4 channels turned generation off; Unreal keeps it off on a reimport.
        mesh, settings, _ = run([3], generate=False)
        self.assertEqual((mesh.values["light_map_coordinate_index"], settings[0].values["dst_lightmap_index"]), (3, 3))
        self.assertTrue(settings[0].values["generate_lightmap_u_vs"])
        # Lightmass's 4 channels all used (a toon hair's alpha on 3), or more: no lightmap UVs
        # rather than ones on a channel Lightmass cannot read.
        for channels in ([4], [5, 4], [8]):
            with self.subTest(channels=channels):
                mesh, settings, warnings = run(channels)
                self.assertFalse(any(s.values["generate_lightmap_u_vs"] for s in settings))
                self.assertEqual(mesh.values["light_map_coordinate_index"], 2)
                self.assertEqual(len(warnings), 1)
                self.assertIn("SM_Crate", warnings[0])
                self.assertIn("Lightmass", warnings[0])

    def test_ue_script_sets_skeletal_screen_sizes(self) -> None:
        """Unreal 5.9's Python cannot reach a skeletal mesh's LOD info: the script sets the screen
        sizes through the plugin's AgentLodLibrary, and without it says to set them by hand."""
        manifest = export.export_asset([crate()], target="UE5", out_dir=str(self.folder / "ue"), lods=False)
        text = (self.folder / "ue" / manifest["script"]).read_text()
        calls, warnings = run_set_lods(text, plugin=True)
        self.assertEqual(calls, [("import_lod", 1), ("set_screen_sizes", [1.0, 0.5])])
        self.assertEqual(warnings, [])
        calls, warnings = run_set_lods(text, plugin=False)
        self.assertEqual(calls, [("import_lod", 1)])
        self.assertEqual(len(warnings), 1)
        self.assertIn("SK_Hero", warnings[0])
        self.assertIn("BlenderAgentRuntime", warnings[0])

    def test_ue_script_keeps_ucx_collision(self) -> None:
        """Unreal 5.9 imports FBX through Interchange, which drops a file's UCX_ meshes unless
        collision is on (auto_generate_collision); Interchange's own shape is only for a file
        without them. Without collision in the manifest, none is made."""
        manifest = export.export_asset([crate()], target="UE5", out_dir=str(self.folder / "ue"), lods=False,
                                       collision="CONVEX")
        text = (self.folder / "ue" / manifest["script"]).read_text()
        for collision, wanted in ((manifest["collision"], True), ([], False)):
            with self.subTest(collision=bool(collision)):
                scope = script_functions(text, "_fbx_options")
                scope["unreal"] = SimpleNamespace(FbxImportUI=Properties, FBXImportType=SimpleNamespace(FBXIT_STATIC_MESH=1),
                                                  FBXNormalImportMethod=SimpleNamespace(FBXNIM_IMPORT_NORMALS_AND_TANGENTS=2))
                scope["MANIFEST"] = {"collision": collision}
                ui = scope["_fbx_options"]("static")
                data = ui.values["static_mesh_import_data"]
                self.assertIs(data.values["auto_generate_collision"], wanted)

    def test_ue_script_plays_animations_at_the_skeleton_size(self) -> None:
        """Unreal drops a Blender FBX's top-level node named Armature from the skeleton, baking its
        transform (the export's unit scale) into the reference pose's root bone, but keeps the
        animation's root keys relative to it: the script gives the animation import that scale as
        its uniform scale. The mesh import gets none, nor does an animation whose node Unreal
        keeps as the root bone (UE_ROOT)."""
        manifest = export.export_asset([crate()], target="UE5", out_dir=str(self.folder / "ue"), lods=False)
        text = (self.folder / "ue" / manifest["script"]).read_text()
        kinds = SimpleNamespace(FBXIT_SKELETAL_MESH=2, FBXIT_ANIMATION=3)
        # The node's scale is the manifest's armature_scale (a rig scaled 0.5: 50); a manifest from
        # before it was recorded gives per_meter (the rig's own scale 1).
        for node, scale, kind, wanted in (("Armature", 50.0, "animation", 50.0), ("Armature", None, "animation", 100.0),
                                          (export.UE_ROOT, 50.0, "animation", None), ("Armature", 50.0, "skeletal", None)):
            with self.subTest(node=node, scale=scale, kind=kind):
                scope = script_functions(text, "_fbx_options")
                scope["unreal"] = SimpleNamespace(
                    FbxImportUI=Properties, FBXImportType=kinds,
                    FBXNormalImportMethod=SimpleNamespace(FBXNIM_IMPORT_NORMALS_AND_TANGENTS=2),
                    FBXAnimationLengthImportType=SimpleNamespace(FBXALIT_EXPORTED_TIME=0))
                held: dict[str, Any] = {"role": "mesh", "armature_node": node}
                if scale is not None:
                    held["armature_scale"] = scale
                scope["MANIFEST"] = {"units": {"per_meter": 100.0}, "collision": [], "files": [held]}
                ui = scope["_fbx_options"](kind, "SK_Hero_Skeleton")
                data = ui.values["anim_sequence_import_data" if kind == "animation" else "skeletal_mesh_import_data"]
                self.assertEqual(data.values.get("import_uniform_scale"), wanted)

    def test_ue_manifest_records_the_armature_node_scale(self) -> None:
        """The node Unreal drops carries the unit scale times the rig's own (here an unapplied 0.5):
        the manifest records it for the import script, verify reads it back from the file, and a
        manifest that says otherwise fails verify."""
        for scale, wanted in ((1.0, 100.0), (0.5, 50.0)):
            with self.subTest(scale=scale):
                _ = bpy.ops.wm.read_factory_settings(use_empty=True)
                rig, body = rig_and_body()
                rig.scale = (scale, scale, scale)
                _ = key_action(rig, "Wave", "arm", 21)
                manifest = export.export_asset([body], target="UE5", out_dir=str(self.folder / f"scaled_{scale:g}"),
                                               animations=["Wave"])
                main = manifest["files"][0]
                self.assertAlmostEqual(main["armature_scale"], wanted, places=4)
                report = export.verify(manifest["manifest_path"])
                self.assertTrue(report["ok"], report["failed"])
                self.assertAlmostEqual(checks_of(report, main["path"], "armature scale")["found"], wanted, places=3)
        path = Path(manifest["manifest_path"])
        held = json.loads(path.read_text())
        held["files"][0]["armature_scale"] = 100.0
        _ = path.write_text(json.dumps(held))
        report = export.verify(str(path))
        self.assertFalse(checks_of(report, held["files"][0]["path"], "armature scale")["ok"])

    def test_ue_script_makes_the_physics_asset(self) -> None:
        """Interchange's reading of the FBX options never makes a physics asset: the script makes
        the one the FBX importer did (<mesh>_PhysicsAsset), unless the mesh has one already."""
        manifest = export.export_asset([crate()], target="UE5", out_dir=str(self.folder / "ue"), lods=False)
        text = (self.folder / "ue" / manifest["script"]).read_text()
        made: list[tuple[object, bool]] = []
        saved: list[object] = []
        warnings: list[str] = []

        def create(mesh: object, set_to_mesh: bool) -> object:
            made.append((mesh, set_to_mesh))
            return None if getattr(mesh, "fails", False) else "SK_Hero_PhysicsAsset"

        def run(physics_asset: object, fails: bool = False) -> None:
            scope = script_functions(text, "make_physics_asset")
            scope["unreal"] = SimpleNamespace(SkeletalMeshEditorSubsystem=SimpleNamespace(create_physics_asset=create),
                                              EditorAssetLibrary=SimpleNamespace(save_loaded_asset=saved.append),
                                              log_warning=warnings.append)
            mesh = Properties()
            mesh.values["physics_asset"] = physics_asset
            mesh.fails = fails  # pyright: ignore[reportAttributeAccessIssue] (the stand-in's own flag)
            mesh.get_name = lambda: "SK_Hero"  # pyright: ignore[reportAttributeAccessIssue] (as Unreal's objects have)
            scope["make_physics_asset"](mesh)

        run(None)
        self.assertEqual([flag for _, flag in made], [True])
        self.assertEqual(saved, ["SK_Hero_PhysicsAsset"])
        run("Kept")  # a re-import keeps the mesh's own
        self.assertEqual(len(made), 1)
        run(None, fails=True)
        self.assertEqual(len(warnings), 1)
        self.assertIn("SK_Hero", warnings[0])
        # main makes it before it reports what the physics JSON could not change.
        body = next(n for n in ast.parse(text).body if isinstance(n, ast.FunctionDef) and n.name == "main")
        calls = [c.func.id for c in ast.walk(body) if isinstance(c, ast.Call) and isinstance(c.func, ast.Name)]
        self.assertLess(calls.index("make_physics_asset"), calls.index("report_physics"))

    def test_ue_script_applies_the_ragdoll(self) -> None:
        """With the ragdoll JSON and BlenderAgent's plugin, the script has AgentPhysicsLibrary
        build the mesh's physics asset from it (the bodies Unreal made replaced) and saves it; it
        says the JSON was not applied only when it was not (no plugin, or the plugin refused it:
        then an error)."""
        manifest = export.export_asset([crate()], target="UE5", out_dir=str(self.folder / "ue"), lods=False)
        text = (self.folder / "ue" / manifest["script"]).read_text()
        built: list[tuple[object, str]] = []
        saved: list[object] = []
        said: dict[str, list[str]] = {"log": [], "log_warning": [], "log_error": []}

        class Library:
            refuses: bool = False

            @classmethod
            def build_physics_asset(cls, mesh: object, path: str) -> object:
                built.append((mesh, path))
                return None if cls.refuses else "SK_Hero_PhysicsAsset"

        def run(*, plugin: bool, physics: str | None = "Hero.physics.json", asset: object = "SK_Hero_PhysicsAsset") -> bool:
            for kept in said.values():
                kept.clear()
            scope = script_functions(text, "apply_ragdoll", "report_physics", "_path")
            unreal = SimpleNamespace(EditorAssetLibrary=SimpleNamespace(save_loaded_asset=saved.append),
                                     log=said["log"].append, log_warning=said["log_warning"].append,
                                     log_error=said["log_error"].append)
            if plugin:
                unreal.AgentPhysicsLibrary = Library
            scope.update(unreal=unreal, MANIFEST={"name": "Hero", "physics": physics}, FOLDER="/export", os=os)
            mesh = Properties()
            mesh.values["physics_asset"] = SimpleNamespace(get_path_name=lambda: "/Game/Hero/SK_Hero_PhysicsAsset")
            if asset is None:
                mesh.values["physics_asset"] = None
            mesh.get_name = lambda: "SK_Hero"  # pyright: ignore[reportAttributeAccessIssue] (as Unreal's objects have)
            applied = bool(scope["apply_ragdoll"](mesh))
            scope["report_physics"](mesh, applied)
            return applied

        self.assertTrue(run(plugin=True))
        self.assertEqual([path for _, path in built], [os.path.join("/export", "Hero.physics.json")])
        self.assertEqual(saved, ["SK_Hero_PhysicsAsset"])
        self.assertEqual((said["log_warning"], said["log_error"]), ([], []))
        self.assertFalse(run(plugin=False))
        self.assertEqual(len(built), 1)
        self.assertEqual(len(said["log_warning"]), 1)
        self.assertIn("BlenderAgentRuntime", said["log_warning"][0])
        Library.refuses = True
        self.assertFalse(run(plugin=True))
        self.assertEqual((len(built), len(saved)), (2, 1))
        self.assertEqual(len(said["log_error"]), 1)
        self.assertIn("LogAgentPhysics", said["log_error"][0])
        self.assertEqual(said["log_warning"], [])  # the plugin is there: no telling to enable it
        Library.refuses = False
        self.assertFalse(run(plugin=True, physics=None))  # no ragdoll: nothing to say
        self.assertFalse(run(plugin=True, asset=None))  # no asset to build on (make_physics_asset failed)
        self.assertEqual(len(built), 2)
        self.assertEqual(len(said["log_warning"]), 1)
        # main builds it on the asset make_physics_asset made, then reports.
        body = next(n for n in ast.parse(text).body if isinstance(n, ast.FunctionDef) and n.name == "main")
        calls = [c.func.id for c in ast.walk(body) if isinstance(c, ast.Call) and isinstance(c.func, ast.Name)]
        self.assertLess(calls.index("make_physics_asset"), calls.index("apply_ragdoll"))
        self.assertLess(calls.index("make_physics_asset"), calls.index("report_physics"))

    def test_ue_script_binds_the_cloth(self) -> None:
        """With the cloth JSON and BlenderAgent's plugin, the script has AgentClothLibrary bind
        each cloth to its material's section (points as vectors, its max distances, backstops and
        preset) and saves the mesh; a refusal is an error, a missing plugin a warning. A material
        is found by its slot as Unreal names it (Unreal rewrites a '.' in an FBX name). The
        clothing an earlier import made on a slot the file no longer names (or, with no cloth file,
        on any slot) is removed first (Unreal's import puts old bindings back)."""
        manifest = export.export_asset([crate()], target="UE5", out_dir=str(self.folder / "ue"), lods=False)
        text = (self.folder / "ue" / manifest["script"]).read_text()
        cloth = {"format": "agent.cloth", "version": 1, "target": "UE5",
                 "cloths": [{"material": "Coat.001", "preset": "coat", "lod": 0, "points": [[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]],
                             "max_distance": [0.0, 10.0], "backstop": [0.0, 10.0]},
                            {"material": "Scarf", "preset": "scarf", "lod": 0, "points": [[6.0, 7.0, 8.0]],
                             "max_distance": [5.0], "backstop": [5.0]}]}
        (self.folder / "Hero.cloth.json").write_text(json.dumps(cloth))
        calls: list[tuple[Any, ...]] = []
        removals: list[tuple[Any, ...]] = []
        saved: list[object] = []
        said: dict[str, list[str]] = {"log": [], "log_warning": [], "log_error": []}

        class Library:
            refuses: ClassVar[set[str]] = set()
            removes: ClassVar[int] = 0

            @classmethod
            def create_cloth_from_mask(cls, *args: Any) -> bool:
                calls.append(args)
                return args[2] not in cls.refuses

            @classmethod
            def remove_cloth_except(cls, *args: Any) -> int:
                removals.append(args)
                return cls.removes

        class Slot:
            name: str

            def __init__(self, name: str) -> None:
                self.name = name

            def get_editor_property(self, key: str) -> object:
                return {"material_slot_name": self.name}[key]

        class Mesh:
            def get_editor_property(self, key: str) -> object:
                return {"materials": [Slot("Coat_001"), Slot("Scarf")]}[key]

        mesh = Mesh()

        def run(*, plugin: bool, relative: str | None = "Hero.cloth.json") -> int:
            for kept in (*said.values(), removals, saved):
                kept.clear()
            scope = script_functions(text, "apply_cloth", "_path", "_slot_key")
            unreal = SimpleNamespace(EditorAssetLibrary=SimpleNamespace(save_loaded_asset=saved.append),
                                     Vector=lambda x, y, z: ("V", x, y, z),  # pyright: ignore[reportUnknownLambdaType]
                                     log=said["log"].append, log_warning=said["log_warning"].append,
                                     log_error=said["log_error"].append)
            if plugin:
                unreal.AgentClothLibrary = Library
            scope.update(unreal=unreal, MANIFEST={"name": "Hero", "cloth": relative}, FOLDER=str(self.folder),
                         os=os, json=json)
            return int(scope["apply_cloth"](mesh))

        self.assertEqual(run(plugin=True), 2)
        self.assertEqual(calls[0], (mesh, 0, "Coat_001", [("V", 0.0, 1.0, 2.0), ("V", 3.0, 4.0, 5.0)],
                                    [0.0, 10.0], [0.0, 10.0], "coat"))
        self.assertEqual(calls[1][2:], ("Scarf", [("V", 6.0, 7.0, 8.0)], [5.0], [5.0], "scarf"))
        self.assertEqual(saved, [mesh])
        self.assertEqual((said["log_warning"], said["log_error"]), ([], []))
        # The clothing on any slot but the file's (by Unreal's names) removed, before the binding.
        self.assertEqual(removals, [(mesh, ["Coat_001", "Scarf"])])
        Library.refuses = {"Scarf"}
        self.assertEqual(run(plugin=True), 1)
        self.assertEqual(len(said["log_error"]), 1)
        self.assertIn("Scarf", said["log_error"][0])
        self.assertIn("LogAgentCloth", said["log_error"][0])
        self.assertEqual(removals, [(mesh, ["Coat_001", "Scarf"])])  # a refused cloth is still the file's
        self.assertEqual(run(plugin=False), 0)
        self.assertEqual(len(calls), 4)
        self.assertIn("BlenderAgentRuntime", said["log_warning"][0])
        self.assertEqual(removals, [])
        self.assertEqual(run(plugin=True, relative=None), 0)  # no cloth, none made before: nothing to say
        self.assertEqual((said["log"], said["log_warning"], said["log_error"], len(calls)), ([], [], [], 4))
        self.assertEqual((removals, saved), ([(mesh, [])], []))
        # No cloth now, some made before (a re-export without cloth=): removed, said, the mesh saved.
        Library.removes = 2
        self.assertEqual(run(plugin=True, relative=None), 0)
        self.assertEqual((removals, saved), ([(mesh, [])], [mesh]))
        self.assertEqual(len(said["log"]), 1, said["log"])
        self.assertIn("2 section(s)", said["log"][0])
        self.assertEqual((said["log_warning"], said["log_error"]), ([], []))
        self.assertEqual(run(plugin=False, relative=None), 0)  # without the plugin there is none to remove
        self.assertEqual((removals, said["log_warning"]), ([], []))
        Library.removes = 0
        # A cloth file that cannot be read is an error naming it, and the import goes on (its toon
        # instances, its final save) without cloth; a cloth in it the export would never write is
        # an error naming it, and the others are still made.
        Library.refuses = set()
        (self.folder / "Broken.cloth.json").write_text("{")
        (self.folder / "Flat.cloth.json").write_text(json.dumps({**cloth, "cloths": "Coat.001"}))
        for relative in ("Broken.cloth.json", "Missing.cloth.json", "Flat.cloth.json"):
            with self.subTest(relative=relative):
                self.assertEqual(run(plugin=True, relative=relative), 0)
                self.assertEqual(len(said["log_error"]), 1, said["log_error"])
                self.assertIn(relative, said["log_error"][0])
                self.assertEqual(removals, [])  # what the file keeps is not known: nothing removed
        self.assertEqual(len(calls), 4)
        broken: list[tuple[int, str, object]] = [(0, "points", [[0.0, 1.0, 2.0], [3.0, 4.0, 5.0, 6.0]]),
                                                 (0, "points", [[0.0, 1.0], [3.0, 4.0, 5.0]]),
                                                 (1, "backstop", None), (1, "lod", "x"), (1, "lod", 1.7),
                                                 (1, "lod", -1.0)]
        for index, key, value in broken:
            with self.subTest(cloth=index, key=key):
                bad = json.loads(json.dumps(cloth))
                if value is None:
                    del bad["cloths"][index][key]
                else:
                    bad["cloths"][index][key] = value
                (self.folder / "Bad.cloth.json").write_text(json.dumps(bad))
                made = len(calls)
                self.assertEqual(run(plugin=True, relative="Bad.cloth.json"), 1)
                self.assertEqual(len(said["log_error"]), 1, said["log_error"])
                self.assertIn(f"cloths[{index}]", said["log_error"][0])
                self.assertIn("Bad.cloth.json", said["log_error"][0])
                self.assertEqual(removals, [(mesh, ["Coat_001", "Scarf"])])  # its slot is still the file's
                self.assertEqual([c[2] for c in calls[made:]], ["Scarf" if index == 0 else "Coat_001"])
        # A LOD read as roundtrip.expected reads it: none or null is 0, a whole number as a float is it.
        for given, lod in ((DROPPED, 0), (None, 0), (1.0, 1), (0.0, 0)):
            with self.subTest(lod=given):
                good = json.loads(json.dumps(cloth))
                if given is DROPPED:
                    del good["cloths"][1]["lod"]
                else:
                    good["cloths"][1]["lod"] = given
                (self.folder / "Lods.cloth.json").write_text(json.dumps(good))
                made = len(calls)
                self.assertEqual(run(plugin=True, relative="Lods.cloth.json"), 2)
                self.assertEqual(said["log_error"], [])
                self.assertEqual((calls[made + 1][1], type(calls[made + 1][1])), (lod, int))

    def test_ue_script_makes_the_post_process_blueprint(self) -> None:
        """With springs and BlenderAgent's plugin, the script has AgentAnimGraphLibrary make
        ABP_<name>_Post with the springs, sets it as the mesh's post-process Anim Blueprint (the
        plugin does) and saves it; nothing without springs or the plugin; a refusal is an error.
        Another Anim Blueprint that uses the springs (a Spring Bones node wired by hand, gap list
        5's way) is named in a warning: with the post-process one the springs would run twice."""
        manifest = export.export_asset([crate()], target="UE5", out_dir=str(self.folder / "ue"), lods=False)
        text = (self.folder / "ue" / manifest["script"]).read_text()
        made: list[tuple[object, object]] = []
        saved: list[object] = []
        said: dict[str, list[str]] = {"log": [], "log_warning": [], "log_error": []}

        class Asset:
            def __init__(self, package: str) -> None:
                self.package: str = package

            def get_path_name(self) -> str:
                return f"{self.package}.{self.package.rsplit('/', 1)[1]}"

        post, springs_asset = Asset("/Game/Hero/ABP_Hero_Post"), Asset("/Game/Hero/DA_Hero_Springs")
        referencers: dict[str, list[str]] = {springs_asset.package: [post.package]}
        classes = {post.package: "AnimBlueprint", "/Game/Hero/ABP_Hero": "AnimBlueprint",
                   "/Game/Hero/BP_Hero": "Blueprint"}

        class Registry:
            def get_referencers(self, package: object, _options: object) -> list[str] | None:
                return referencers.get(str(package))  # None, as Unreal's Python gives, when there are none

            def get_assets_by_package_name(self, package: object) -> list[object]:
                return [SimpleNamespace(asset_class_path=SimpleNamespace(asset_name=classes[str(package)]))]

        class Library:
            refuses: bool = False

            @classmethod
            def make_post_process_blueprint(cls, mesh: object, springs: object) -> object:
                made.append((mesh, springs))
                return None if cls.refuses else post

        def run(*, plugin: bool, springs: object = springs_asset) -> object:
            for kept in said.values():
                kept.clear()
            scope = script_functions(text, "make_post_process", "springs_elsewhere")
            unreal = SimpleNamespace(EditorAssetLibrary=SimpleNamespace(save_loaded_asset=saved.append),
                                     AssetRegistryHelpers=SimpleNamespace(get_asset_registry=Registry),
                                     AssetRegistryDependencyOptions=SimpleNamespace,
                                     log=said["log"].append, log_warning=said["log_warning"].append,
                                     log_error=said["log_error"].append)
            if plugin:
                unreal.AgentAnimGraphLibrary = Library
            scope.update(unreal=unreal, MANIFEST={"name": "Hero", "springs": "Hero.springs.json"})
            return scope["make_post_process"]("SK_Hero", springs)

        self.assertIs(run(plugin=True), post)
        self.assertEqual(made, [("SK_Hero", springs_asset)])
        self.assertEqual(saved, [post, "SK_Hero"])
        self.assertEqual(said["log_warning"], [])
        referencers[springs_asset.package] = [post.package, "/Game/Hero/ABP_Hero", "/Game/Hero/BP_Hero"]
        self.assertIs(run(plugin=True), post)
        self.assertEqual(len(said["log_warning"]), 1, said["log_warning"])
        self.assertIn("/Game/Hero/ABP_Hero ", said["log_warning"][0])
        self.assertIn("twice", said["log_warning"][0])
        self.assertNotIn("/Game/Hero/BP_Hero", said["log_warning"][0])  # a Blueprint, not an Anim Blueprint
        referencers[springs_asset.package] = [post.package]
        _ = made.pop()  # the second run's: the checks below count the first
        self.assertIsNone(run(plugin=True, springs=None))  # the file named springs, but none were imported
        self.assertIsNone(run(plugin=False))  # import_springs has said the plugin is missing
        self.assertEqual((len(made), said["log_warning"], said["log_error"]), (1, [], []))
        Library.refuses = True
        self.assertIsNone(run(plugin=True))
        self.assertEqual(len(said["log_error"]), 1)
        self.assertIn("LogAgentAnimGraph", said["log_error"][0])
        # main makes it from the springs import_springs imported, and binds the cloth.
        body = next(n for n in ast.parse(text).body if isinstance(n, ast.FunctionDef) and n.name == "main")
        calls = {c.func.id: c for c in ast.walk(body) if isinstance(c, ast.Call) and isinstance(c.func, ast.Name)}
        springs = calls["make_post_process"].args[1]
        self.assertTrue(isinstance(springs, ast.Call) and isinstance(springs.func, ast.Name)
                        and springs.func.id == "import_springs")
        self.assertIn("apply_cloth", calls)

    def test_ue_script_drops_the_post_process_blueprint(self) -> None:
        """With no springs in the manifest (a re-export without springs=), the script takes the
        springs' own post-process Anim Blueprint off the mesh (ABP_<name>_Post, named after the mesh
        without its SK_, as the plugin names it), says so and saves the mesh, plugin or not. Another
        Anim Blueprint there stays; with springs named but not imported, nothing changes."""
        manifest = export.export_asset([crate()], target="UE5", out_dir=str(self.folder / "ue"), lods=False)
        text = (self.folder / "ue" / manifest["script"]).read_text()
        saved: list[object] = []
        said: dict[str, list[str]] = {"log": [], "log_warning": [], "log_error": []}

        class Generated:
            def __init__(self, name: str) -> None:
                self.name: str = name

            def get_name(self) -> str:
                return self.name

        class Mesh:
            def __init__(self, name: str, post: Generated | None) -> None:
                self.name: str = name
                self.post: Generated | None = post

            def get_name(self) -> str:
                return self.name

            def get_editor_property(self, key: str) -> object:
                return {"post_process_anim_blueprint": self.post}[key]

            def set_editor_property(self, key: str, value: Generated | None) -> None:
                if key != "post_process_anim_blueprint":
                    raise KeyError(key)
                self.post = value

        def run(mesh: Mesh, *, plugin: bool = True, springs: str | None = None) -> object:
            for kept in (*said.values(), saved):
                kept.clear()
            scope = script_functions(text, "make_post_process", "springs_elsewhere", "drop_post_process")
            unreal = SimpleNamespace(EditorAssetLibrary=SimpleNamespace(save_loaded_asset=saved.append),
                                     log=said["log"].append, log_warning=said["log_warning"].append,
                                     log_error=said["log_error"].append)
            if plugin:
                unreal.AgentAnimGraphLibrary = SimpleNamespace()
            scope.update(unreal=unreal, MANIFEST={"name": "Hero", "springs": springs})
            return scope["make_post_process"](mesh, None)

        for name, plugin in (("SK_Hero", True), ("Hero", True), ("SK_Hero", False)):
            with self.subTest(mesh=name, plugin=plugin):
                ours = Mesh(name, Generated("ABP_Hero_Post_C"))
                self.assertIsNone(run(ours, plugin=plugin))
                self.assertIsNone(ours.post)
                self.assertEqual(saved, [ours])
                self.assertEqual(len(said["log"]), 1, said["log"])
                self.assertIn("ABP_Hero_Post", said["log"][0])
                self.assertEqual((said["log_warning"], said["log_error"]), ([], []))
        theirs = Generated("ABP_Game_C")
        for mesh in (Mesh("SK_Hero", theirs), Mesh("SK_Hero", None), Mesh("SK_Other", Generated("ABP_Hero_Post_C"))):
            with self.subTest(mesh=mesh.name, post=mesh.post and mesh.post.name):
                kept = mesh.post
                self.assertIsNone(run(mesh))
                self.assertIs(mesh.post, kept)
                self.assertEqual((saved, said["log"], said["log_warning"], said["log_error"]), ([], [], [], []))
        named = Mesh("SK_Hero", Generated("ABP_Hero_Post_C"))
        self.assertIsNone(run(named, springs="Hero.springs.json"))  # named, not imported: left as it is
        self.assertEqual((named.post.name if named.post else None, saved), ("ABP_Hero_Post_C", []))

    def test_ue_script_keeps_simultaneous_notifies(self) -> None:
        """Unreal moves a notify off a track that holds one at its time. The script gives events
        that start together tracks of their own, so a re-import replaces every one it made and
        leaves the sequence's other tracks alone."""
        manifest = export.export_asset([crate()], target="UE5", out_dir=str(self.folder / "ue"), lods=False)
        text = (self.folder / "ue" / manifest["script"]).read_text()
        names = [node.name for node in ast.parse(text).body if isinstance(node, ast.FunctionDef)]
        scope = script_functions(text, *[name for name in names if "notif" in name or "track" in name])
        library = NotifyLibrary()
        library.tracks.append("1")  # the user's own notify, at the time the hit lands
        library.notifies.append({"track": 0, "time": 0.2667, "kind": "User", "notify": Properties()})
        scope.update(NOTIFY_TRACK="BlenderAgent", unreal=SimpleNamespace(
            AnimationLibrary=library, AnimNotify_PlayMontageNotify="Notify",
            AnimNotify_PlayMontageNotifyWindow="Window"))
        events = {"notifies": [["startup", 0.0], ["hit", 0.2667], ["ev:sfx", 0.2667]],
                  "windows": [["active", 0.2667, 0.1], ["recovery", 0.5, 0.3]]}
        for _ in range(2):  # an import, then a re-import
            scope["add_notifies"](None, events)
        ours = sorted((n["notify"].values["notify_name"], library.tracks[n["track"]])
                      for n in library.notifies if n["kind"] != "User")
        self.assertEqual(ours, [("active", "BlenderAgent 3"), ("ev:sfx", "BlenderAgent 2"),
                                ("hit", "BlenderAgent"), ("recovery", "BlenderAgent"),
                                ("startup", "BlenderAgent")])
        self.assertEqual(library.tracks, ["1", "BlenderAgent", "BlenderAgent 2", "BlenderAgent 3"])
        user = [n for n in library.notifies if n["kind"] == "User"]
        self.assertEqual([library.tracks[n["track"]] for n in user], ["1"])

    def test_ue_script_uses_authored_lightmap(self) -> None:
        """A mesh given lightmap UVs (``uv.lightmap``) exports their channel and resolution, and the
        Unreal script uses them as they are: no generated lightmap UVs, on any level."""
        obj = crate()
        _ = uv.lightmap(obj, resolution=128)
        out = self.folder / "authored"
        manifest = export.export_asset([obj], target="UE5", out_dir=str(out), textures=self._textures())
        self.assertEqual(manifest["lightmap"], {"uv_index": 1, "resolution": 128})
        on_disk = json.loads((out / "manifest.json").read_text())
        self.assertEqual(on_disk["lightmap"], {"uv_index": 1, "resolution": 128})
        text = (out / "import_Crate.py").read_text()
        mesh, settings, warnings = run_lightmap_channel(text, [2, 2], manifest=on_disk)
        self.assertEqual(mesh.values["light_map_coordinate_index"], 1)
        self.assertEqual(mesh.values["light_map_resolution"], 128)
        self.assertFalse(any(s.values["generate_lightmap_u_vs"] for s in settings))
        self.assertEqual(warnings, [])
        # Without one, nothing is said and Unreal generates them as before.
        bare = crate("Bare")
        plain = export.export_asset([bare], target="UE5", out_dir=str(self.folder / "plain"))
        self.assertNotIn("lightmap", plain)
        # One static mesh, one lightmap: all of the asset's meshes have them, on one channel.
        mixed = self.folder / "mixed"
        with self.assertRaisesRegex(ValueError, "not on Bare"):
            _ = export.export_asset([obj, bare], target="UE5", out_dir=str(mixed))
        _ = uv.lightmap(bare)
        bare_mesh = cast(bpy.types.Mesh, bare.data)
        bare_mesh.uv_layers.remove(bare_mesh.uv_layers["UVMap"])  # its lightmap now on channel 0
        with self.assertRaisesRegex(ValueError, r"channels \[0, 1\]"):
            _ = export.export_asset([obj, bare], target="UE5", out_dir=str(mixed))
        self.assertFalse(mixed.exists())

    def test_lightmap_reaches_the_lods(self) -> None:
        """LOD levels made before ``uv.lightmap`` lack its UVs: the export refuses them rather than
        have Unreal read a channel they do not have. Left out, or made after, they pass."""
        obj = crate()
        _ = export.make_lods(obj, ratios=(1.0, 0.5))
        _ = uv.lightmap(obj, resolution=64)
        early = self.folder / "early"
        with self.assertRaisesRegex(ValueError, "Crate_LOD1.*make_lods"):
            _ = export.export_asset([obj], target="UE5", out_dir=str(early))
        self.assertFalse(early.exists())
        alone = export.export_asset([obj], target="UE5", out_dir=str(self.folder / "alone"), lods=False)
        self.assertEqual(alone["lightmap"], {"uv_index": 1, "resolution": 64})
        made = export.export_asset([obj], target="UE5", out_dir=str(self.folder / "made"), lods=[1.0, 0.5])
        self.assertEqual(made["lightmap"], {"uv_index": 1, "resolution": 64})
        lod1 = cast(bpy.types.Mesh, bpy.data.objects["Crate_LOD1"].data)
        self.assertEqual(lod1.uv_layers.find("Lightmap"), 1)

    def test_materialx_validates(self) -> None:
        maps = self.folder / "textures"
        maps.mkdir()
        base = bpy.data.images.load(png(maps / "T_BC.png", (0.8, 0.4, 0.2, 1.0)))
        colorspace(base, 'sRGB')
        orm = bpy.data.images.load(png(maps / "T_ORM.png", (1.0, 0.25, 0.0, 1.0)))
        colorspace(orm, 'Non-Color')
        normal = bpy.data.images.load(png(maps / "T_N.png", (0.5, 0.5, 1.0, 1.0)))
        colorspace(normal, 'Non-Color')
        material = bpy.data.materials.new("M_Crate")
        tree = material.node_tree
        assert tree is not None
        bsdf = next(n for n in tree.nodes if isinstance(n, bpy.types.ShaderNodeBsdfPrincipled))
        node_bc = tree.nodes.new("ShaderNodeTexImage")
        assert isinstance(node_bc, bpy.types.ShaderNodeTexImage)
        node_bc.image = base
        node_orm = tree.nodes.new("ShaderNodeTexImage")
        assert isinstance(node_orm, bpy.types.ShaderNodeTexImage)
        node_orm.image = orm
        split: Any = tree.nodes.new("ShaderNodeSeparateColor")
        node_n = tree.nodes.new("ShaderNodeTexImage")
        assert isinstance(node_n, bpy.types.ShaderNodeTexImage)
        node_n.image = normal
        mapping: Any = tree.nodes.new("ShaderNodeNormalMap")
        inputs: Any = bsdf.inputs
        _ = tree.links.new(cast(Any, node_bc.outputs)["Color"], inputs["Base Color"])
        _ = tree.links.new(cast(Any, node_orm.outputs)["Color"], split.inputs[0])
        _ = tree.links.new(split.outputs["Green"], inputs["Roughness"])
        _ = tree.links.new(cast(Any, node_n.outputs)["Color"], mapping.inputs["Color"])
        _ = tree.links.new(mapping.outputs["Normal"], inputs["Normal"])
        inputs["Metallic"].default_value = 0.3

        path = export.export_materialx(material, str(self.folder / "M_Crate.mtlx"))
        valid, message = validate_materialx(path)
        self.assertTrue(valid, message)
        doc = mx.createDocument()
        mx.readFromXmlFile(doc, str(path))
        shader = doc.getNode("SR_M_Crate")
        self.assertEqual(shader.getCategory(), "standard_surface")
        self.assertEqual(shader.getInput("metalness").getValueString(), "0.3")
        graph = doc.getNodeGraph("NG_M_Crate")
        files = sorted(n.getInput("file").getValueString() for n in graph.getNodes("image"))
        self.assertEqual(files, ["textures/T_BC.png", "textures/T_N.png", "textures/T_ORM.png"])
        extracts = graph.getNodes("extract")
        self.assertEqual([e.getInput("index").getValueString() for e in extracts], ["1"])
        colour = next(n for n in graph.getNodes("image") if n.getInput("file").getValueString().endswith("BC.png"))
        self.assertEqual(colour.getInput("file").getColorSpace(), "srgb_texture")

        # A texture set: ORM split into roughness (G) and metalness (B); a DirectX normal flipped back.
        path = export.export_materialx({"BC": str(maps / "T_BC.png"), "N": str(maps / "T_N.png"),
                                        "ORM": str(maps / "T_ORM.png")}, str(self.folder / "set.mtlx"))
        valid, message = validate_materialx(path)
        self.assertTrue(valid, message)
        doc = mx.createDocument()
        mx.readFromXmlFile(doc, str(path))
        graph = doc.getNodeGraph("NG_set")
        self.assertEqual(sorted(e.getInput("index").getValueString() for e in graph.getNodes("extract")), ["1", "2"])
        self.assertEqual(len(graph.getNodes("multiply")), 1)  # green flipped

        # Strict: a procedural roughness is refused; not strict, its value is written.
        noise = tree.nodes.new("ShaderNodeTexNoise")
        _ = tree.links.new(noise.outputs["Fac"], inputs["Roughness"])
        with self.assertRaisesRegex(ValueError, "Roughness"):
            _ = export.export_materialx(material, str(self.folder / "strict.mtlx"))
        self.assertFalse((self.folder / "strict.mtlx").exists())
        path = export.export_materialx(material, str(self.folder / "loose.mtlx"), strict=False)
        self.assertTrue(validate_materialx(path)[0])
        with self.assertRaisesRegex(ValueError, "unknown texture key"):
            _ = export.export_materialx({"albedo": "x.png"}, str(self.folder / "bad.mtlx"))


class ExportMinorsTest(unittest.TestCase):
    """Gap list 5's deferred export minors (G46, the Phase D and final reviews)."""

    folder: Path

    @override
    def setUp(self) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        self.folder = Path(tempfile.mkdtemp(prefix="agent_export_test_"))
        self.addCleanup(shutil.rmtree, self.folder, True)

    def test_ue_script_tracks_notifies_unreal_sees_as_together(self) -> None:
        """Unreal takes two notifies under 1e-8 s apart for one time: two such times that round
        apart at 5 decimals still get tracks of their own."""
        manifest = export.export_asset([crate()], target="UE5", out_dir=str(self.folder / "ue"), lods=False)
        text = (self.folder / "ue" / manifest["script"]).read_text()
        scope = script_functions(text, "notify_tracks")
        scope["NOTIFY_TRACK"] = "BlenderAgent"
        events = {"notifies": [["a", 4.9999999e-6], ["b", 5.0000001e-6], ["c", 0.5]], "windows": []}
        self.assertEqual([placed[3] for placed in scope["notify_tracks"](events)],
                         ["BlenderAgent", "BlenderAgent 2", "BlenderAgent"])

    def test_failed_move_keeps_the_old_export(self) -> None:
        """A move that fails part-way through publishing over an earlier export (the disk full)
        takes the files moved in out again and puts the earlier ones back: all or nothing."""
        out, made = self.folder / "ue", crate()
        _ = export.export_asset([made], target="UE5", out_dir=str(out), lods=False)
        for path in out.iterdir():
            if path.name != "manifest.json":  # read again by the next export
                _ = path.write_bytes(f"old {path.name}".encode())
        before = {p.name: p.read_bytes() for p in out.iterdir()}
        self.assertGreaterEqual(len(before), 3)  # the mesh, the import script and the manifest
        arrivals = 0
        replace = os.replace

        def moved(source: Any, target: Any) -> None:
            nonlocal arrivals
            if Path(target).parent == out and Path(source).parent.name.startswith(".agent_export_"):
                arrivals += 1
                if arrivals >= 2:
                    raise OSError("no space left on the disk")
            replace(source, target)

        with mock.patch("os.replace", moved), self.assertRaisesRegex(OSError, "no space"):
            _ = export.export_asset([made], target="UE5", out_dir=str(out), lods=False)
        self.assertEqual(arrivals, 2)
        self.assertEqual({p.name: p.read_bytes() for p in out.iterdir()}, before)

    def test_animation_export_keeps_quaternion_and_axis_angle_poses(self) -> None:
        rig, body = rig_and_body()
        data = rig.animation_data or rig.animation_data_create()
        assert data is not None and rig.pose is not None
        action = bpy.data.actions.new("Turn")
        action.use_fake_user = True
        data.action = action
        spine = rig.pose.bones["spine"]
        arm: Any = rig.pose.bones["arm"]  # the stubs type rotation_axis_angle as a bare bpy_prop_array
        spine.rotation_mode, arm.rotation_mode = 'QUATERNION', 'AXIS_ANGLE'
        for frame, angle in ((1, 0.0), (21, 0.8)):
            spine.rotation_quaternion = (float(np.cos(angle / 2)), float(np.sin(angle / 2)), 0.0, 0.0)
            arm.rotation_axis_angle = (angle, 0.0, 0.0, 1.0)
            _ = spine.keyframe_insert("rotation_quaternion", frame=frame)
            _ = arm.keyframe_insert("rotation_axis_angle", frame=frame)
        data.action = None
        turned = (float(np.cos(0.15)), 0.0, float(np.sin(0.15)), 0.0)
        spine.rotation_quaternion = turned
        arm.rotation_axis_angle = (0.4, 0.0, 1.0, 0.0)
        before = {bone.name: np.array(bone.matrix_basis) for bone in rig.pose.bones}
        _ = export.export_asset([body], target="UE5", out_dir=str(self.folder / "turned"), animations=["Turn"])
        np.testing.assert_allclose(spine.rotation_quaternion[:], turned, atol=1e-6)
        np.testing.assert_allclose(arm.rotation_axis_angle[:], (0.4, 0.0, 1.0, 0.0), atol=1e-6)
        for bone in rig.pose.bones:
            np.testing.assert_allclose(np.array(bone.matrix_basis), before[bone.name], atol=1e-6, err_msg=bone.name)

    def test_failed_animation_export_keeps_the_pose(self) -> None:
        rig, body = rig_and_body()
        _ = key_action(rig, "Walk", "spine", 31)
        _ = key_action(rig, "Wave", "arm", 21)
        assert rig.pose is not None and rig.animation_data is not None
        rig.pose.bones["arm"].rotation_euler = (0.3, 0.2, 0.1)
        rig.pose.bones["spine"].rotation_euler = (0.1, 0.0, 0.2)
        before = {bone.name: np.array(bone.matrix_basis) for bone in rig.pose.bones}
        write = engines._write  # pyright: ignore[reportPrivateUsage] (wrapped to fail)

        def failing(*args: Any, **kwargs: Any) -> Any:
            if Path(args[2]).name.startswith("A_Wave"):  # after Walk's file, with Wave playing
                raise RuntimeError("the exporter failed on A_Wave")
            return write(*args, **kwargs)

        with mock.patch.object(engines, "_write", failing), self.assertRaisesRegex(RuntimeError, "A_Wave"):
            _ = export.export_asset([body], target="UE5", out_dir=str(self.folder / "failed"),
                                    animations=["Walk", "Wave"])
        self.assertIsNone(rig.animation_data.action)
        for bone in rig.pose.bones:
            np.testing.assert_allclose(np.array(bone.matrix_basis), before[bone.name], atol=1e-6, err_msg=bone.name)

    def test_animation_export_keeps_the_channels_its_actions_animate(self) -> None:
        """An action may key more than bone transforms: a bone's custom property, its B-Bone values,
        the armature object's own place. What the export played on them is taken off again."""
        rig, body = rig_and_body()
        data = rig.animation_data or rig.animation_data_create()
        assert data is not None and rig.pose is not None
        arm = rig.pose.bones["arm"]
        action = bpy.data.actions.new("Grip")
        action.use_fake_user = True
        data.action = action
        for frame, value in ((1, 0.0), (21, 1.0)):
            arm["grip"] = value
            arm.bbone_curveinx = value
            rig.location = (value, 0.0, 0.0)
            _ = arm.keyframe_insert('["grip"]', frame=frame)
            _ = arm.keyframe_insert("bbone_curveinx", frame=frame)
            _ = rig.keyframe_insert("location", index=0, frame=frame)
        data.action = None
        arm["grip"] = 0.25
        arm.bbone_curveinx = 0.5
        rig.location = (-0.5, 0.2, 0.0)
        _ = export.export_asset([body], target="UE5", out_dir=str(self.folder / "grip"), animations=["Grip"])
        self.assertAlmostEqual(float(cast(float, arm["grip"])), 0.25, places=6)
        self.assertAlmostEqual(arm.bbone_curveinx, 0.5, places=6)
        np.testing.assert_allclose(rig.location[:], (-0.5, 0.2, 0.0), atol=1e-6)


if __name__ == "__main__":
    unittest.main()
