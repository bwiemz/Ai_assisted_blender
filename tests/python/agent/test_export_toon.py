# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# pyright: reportUninitializedInstanceVariable=false

"""The toon contract and its engine export: ``agent.toon.contract`` and ``export_asset(toon=True)``."""

import ast
import json
import math
import shutil
import tempfile
import unittest
from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast, override

import agent
import bpy
import numpy as np
from agent import export

SCALARS = {"ShadowSoftness", "SpecularSize", "Rim", "OutlineWidth", "RampCount", "SDFMirrorU", "FaceMaskUV",
           "HighlightUV", "AlphaUV", "EdgeWear", "AOTint", "RoughBreakup", "GradientTop", "GradientBottom"}
VECTORS = {"ShadowTint", "OutlineColor", "RampTint0", "RampTint1", "RampTint2", "RampTint3", "FaceForward", "FaceUp",
           "AOTintColor"}
FEATURES = {"UseILM", "UseRamp", "UseRim", "UseHighlight", "UseHairShadow", "UsePolish"}
FLAGS = {"FaceSDF", "DrawOverHair", "OutlineFromVertexColor", "AlphaFromAttribute", "AlphaFromBaseColor", *FEATURES}


def saved_image(path: Path, colour: tuple[float, float, float, float], *, data: bool) -> bpy.types.Image:
    """An 8×8 image of one colour, saved as a PNG at ``path`` (non-colour when ``data``)."""
    image = bpy.data.images.new(path.stem, 8, 8, alpha=True)
    if data:
        settings = image.colorspace_settings
        assert settings is not None
        settings.name = 'Non-Color'  # pyright: ignore[reportAttributeAccessIssue] (the stub's enum lists only the default)
    values = np.tile(np.array(colour, dtype=np.float32), 64)
    image.pixels.foreach_set(cast(Sequence[float], cast(object, values)))
    image.filepath_raw = str(path)
    image.file_format = 'PNG'
    image.save()
    return image


def shell_free_triangles(obj: bpy.types.Object) -> int:
    """The evaluated mesh's triangle count with the outline shell switched off."""
    outline = obj.modifiers.get("AgentOutline")
    if outline is not None:
        outline.show_viewport = False
    try:
        evaluated = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
        mesh = evaluated.to_mesh()
        assert mesh is not None
        try:
            return sum(polygon.loop_total - 2 for polygon in mesh.polygons)
        finally:
            evaluated.to_mesh_clear()
    finally:
        if outline is not None:
            outline.show_viewport = True


class ToonExportTest(unittest.TestCase):
    folder: Path

    @override
    def setUp(self) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        self.folder = Path(tempfile.mkdtemp(prefix="agent_toon_export_test_"))
        self.addCleanup(shutil.rmtree, self.folder, True)

    def head(self) -> tuple[bpy.types.Object, dict[str, str]]:
        """A toon anime head with base colour, ILM and face SDF images, and its baked maps."""
        head = agent.retopo.anime_head(subdivisions=1)
        maps = self.folder / "maps"
        maps.mkdir(exist_ok=True)
        skin = saved_image(maps / "skin.png", (0.9, 0.75, 0.7, 1.0), data=False)
        ilm = saved_image(maps / "ilm.png", (0.0, 0.5, 0.0, 0.0), data=True)
        sdf = agent.face_sdf.bake(head, size=64, face_group="face", filepath=str(maps / "sdf.png"))
        _ = agent.toon.setup(head, base_color=skin.name, ilm=ilm.name, sdf=sdf.name, face_group="face",
                             ramp_tints=((1.0, 0.9, 0.9, 1.0), (0.8, 0.8, 1.0, 1.0)))
        return head, {"base_color": str(maps / "skin.png"), "face_sdf": str(maps / "sdf.png")}

    def test_gaze_is_not_baked_into_the_file(self) -> None:
        """An eye looking aside is written looking ahead: the AgentGaze modifier is paused for the
        file, as the outline is, not applied into its UVs."""
        head, maps = self.head()
        left, _ = agent.eyes.build(head)
        for image in bpy.data.images:  # the eyes' textures, made in memory: a toon export takes files
            if image.type == 'IMAGE' and not image.filepath_raw:
                image.filepath_raw = str(self.folder / f"{image.name}.png")
                image.file_format = 'PNG'
                image.save()
        mesh = cast(bpy.types.Mesh, left.data)
        rest = np.empty(len(mesh.loops) * 2, dtype=np.float64)
        mesh.uv_layers[0].uv.foreach_get("vector", rest)
        agent.eyes.look(left, 1.0, 0.0)
        out = self.folder / "gaze"
        manifest = export.export_asset([head, left], target="UE5", out_dir=str(out), name="Head", textures=maps,
                                       toon=True, lods=False)
        _ = bpy.ops.import_scene.fbx(filepath=str(out / manifest["files"][0]["path"]))
        imported = next(o for o in bpy.context.selected_objects if o.type == 'MESH' and o.name.startswith(left.name))
        data_in = cast(bpy.types.Mesh, imported.data)
        written = np.empty(len(data_in.loops) * 2, dtype=np.float64)
        data_in.uv_layers[0].uv.foreach_get("vector", written)
        # Looking aside moves the iris's u by about 0.1; the file's own rounding is under 1e-3.
        self.assertAlmostEqual(float(written[0::2].mean()), float(rest[0::2].mean()), delta=1e-3)

    def test_twins_sharing_a_mesh_export(self) -> None:
        """Two toon objects sharing one mesh (a linked duplicate) export: the mesh gets its alpha
        map once, not an IndexError the second time."""
        head, maps = self.head()
        hair = agent.hair.strands([np.array([[x, 0.0, 0.3], [x, -0.05, 0.2], [x, -0.05, 0.1]]) for x in (-0.03, 0.0, 0.03)])
        _ = agent.hair.tip_alpha(hair)
        _ = agent.toon.setup(hair, base_color=(0.1, 0.1, 0.1, 1.0), alpha_attribute="hair_alpha")
        twin = cast(bpy.types.Object, hair.copy())
        bpy.context.scene.collection.objects.link(twin)
        twin.location.x += 0.2
        out = self.folder / "twins"
        manifest = export.export_asset([head, hair, twin], target="UE5", out_dir=str(out), name="Head", textures=maps,
                                       toon=True, lods=False)
        report = export.verify(manifest["manifest_path"])
        self.assertTrue(report["ok"], report["failed"])

    def test_contract_keys(self) -> None:
        head, _ = self.head()
        settings = agent.toon.settings_of(head)
        assert settings is not None and settings.sdf_mirror_u is not None
        contract = agent.toon.contract(head)
        self.assertEqual(json.loads(json.dumps(contract)), contract)
        self.assertEqual(set(contract), {"schema", "textures", "scalars", "vectors", "flags"})
        self.assertEqual(contract["schema"], "agent_toon/1")
        self.assertEqual(set(contract["textures"]), {"BaseColor", "ILM", "SDF"})
        self.assertEqual({k for k, t in contract["textures"].items() if t["srgb"]}, {"BaseColor"})
        self.assertEqual(Path(contract["textures"]["SDF"]["file"]).name, "sdf.png")
        self.assertEqual(set(contract["scalars"]), SCALARS)
        self.assertEqual(set(contract["vectors"]), VECTORS)
        self.assertEqual(contract["flags"], {"FaceSDF": True, "DrawOverHair": False,
                                             "OutlineFromVertexColor": settings.outline_attribute is not None,
                                             "AlphaFromAttribute": False, "AlphaFromBaseColor": False,
                                             "UseILM": True, "UseRamp": True, "UseRim": settings.rim > 0.0,
                                             "UseHighlight": False, "UseHairShadow": False, "UsePolish": False})
        self.assertEqual((contract["scalars"]["HighlightUV"], contract["scalars"]["AlphaUV"]), (-1.0, -1.0))
        # Blender's front (-Y) is Unreal's +Y; widths are in centimetres.
        np.testing.assert_allclose(contract["vectors"]["FaceForward"], (0.0, 1.0, 0.0, 0.0), atol=1e-6)
        np.testing.assert_allclose(contract["vectors"]["FaceUp"], (0.0, 0.0, 1.0, 0.0), atol=1e-6)
        self.assertAlmostEqual(contract["scalars"]["OutlineWidth"], settings.outline_width * 100.0)
        self.assertEqual(contract["scalars"]["RampCount"], 2.0)
        np.testing.assert_allclose(contract["vectors"]["RampTint3"], (0.8, 0.8, 1.0, 1.0))  # the last repeats
        self.assertAlmostEqual(contract["scalars"]["SDFMirrorU"], settings.sdf_mirror_u)
        head_uvs = cast(bpy.types.Mesh, head.data).uv_layers
        self.assertEqual(contract["scalars"]["FaceMaskUV"], float(len(head_uvs)))

        # Turned a quarter about Z, the face looks along Blender's +X: Unreal's +X.
        head.rotation_euler = (0.0, 0.0, math.radians(90.0))
        bpy.context.view_layer.update()
        turned = agent.toon.contract(head)
        np.testing.assert_allclose(turned["vectors"]["FaceForward"], (1.0, 0.0, 0.0, 0.0), atol=1e-6)
        unity = agent.toon.contract(head, target="unity")
        np.testing.assert_allclose(unity["vectors"]["FaceForward"], (-1.0, 0.0, 0.0, 0.0), atol=1e-6)
        self.assertAlmostEqual(unity["scalars"]["OutlineWidth"], settings.outline_width)

        with self.assertRaisesRegex(ValueError, "target"):
            _ = agent.toon.contract(head, target="XBOX")
        plain = agent.retopo.anime_head(subdivisions=1)
        with self.assertRaisesRegex(ValueError, plain.name):
            _ = agent.toon.contract(plain)

    def test_export_writes_toon_json(self) -> None:
        head, maps = self.head()
        mesh = cast(bpy.types.Mesh, head.data)
        uv_names = [layer.name for layer in mesh.uv_layers]
        colours = [attribute.name for attribute in mesh.color_attributes]
        triangles = shell_free_triangles(head)
        out = self.folder / "ue"
        manifest = export.export_asset([head], target="UE5", out_dir=str(out), name="Head", textures=maps,
                                       toon=True, lods=False)
        self.assertEqual(manifest["toon"], "Head.toon.json")
        toon = json.loads((out / "Head.toon.json").read_text())
        self.assertEqual(toon["textures"]["BaseColor"], {"file": manifest["textures"]["BC"], "srgb": True})
        self.assertEqual(toon["textures"]["ILM"], {"file": manifest["textures"]["ILM"], "srgb": False})
        self.assertEqual(toon["textures"]["SDF"], {"file": manifest["textures"]["SDF"], "srgb": False})
        self.assertTrue(toon["flags"]["OutlineFromVertexColor"])
        self.assertEqual(toon["scalars"]["FaceMaskUV"], float(len(uv_names)))
        # No outline shell in the file.
        self.assertEqual(manifest["files"][0]["meshes"][0]["triangles"], triangles)

        report = export.verify(manifest["manifest_path"])
        self.assertTrue(report["ok"], report["failed"])
        self.assertEqual(report["toon"], {"present": True, "missing_textures": []})

        # The scene is as it was.
        self.assertEqual([layer.name for layer in mesh.uv_layers], uv_names)
        self.assertEqual([attribute.name for attribute in mesh.color_attributes], colours)
        self.assertTrue(head.modifiers["AgentOutline"].show_viewport)

        # Read back: the first colour layer holds unit outline normals (0.5 n + 0.5, as is), and
        # the face mask UV map is 1 on the face and 0 behind it.
        _ = bpy.ops.import_scene.fbx(filepath=str(out / manifest["files"][0]["path"]), colors_type='LINEAR')
        imported = next(o for o in bpy.context.selected_objects if o.type == 'MESH')
        data = cast(bpy.types.Mesh, imported.data)
        colour = data.color_attributes[0]
        assert isinstance(colour, (bpy.types.FloatColorAttribute, bpy.types.ByteColorAttribute))
        rgba = np.empty(len(colour.data) * 4, dtype=np.float64)
        colour.data.foreach_get("color", rgba)
        normals = rgba.reshape(-1, 4)[:, :3] * 2.0 - 1.0
        np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1.0, atol=0.03)
        mask = data.uv_layers[len(uv_names)]
        self.assertEqual(mask.name, "FaceMask")
        uvs = np.empty(len(mask.uv) * 2, dtype=np.float64)
        mask.uv.foreach_get("vector", uvs)
        self.assertGreater(float(uvs[0::2].max()), 0.99)
        self.assertLess(float(uvs[0::2].min()), 0.01)

        # A toon texture gone is reported.
        (out / manifest["textures"]["SDF"]).unlink()
        report = export.verify(manifest["manifest_path"])
        self.assertFalse(report["ok"])
        self.assertEqual(report["toon"], {"present": True, "missing_textures": [manifest["textures"]["SDF"]]})

    def test_plain_export_leaves_out_the_outline_shell(self) -> None:
        bpy.ops.mesh.primitive_cube_add()
        cube = bpy.context.active_object
        assert cube is not None
        _ = agent.toon.setup(cube)
        triangles = shell_free_triangles(cube)
        manifest = export.export_asset([cube], target="UE5", out_dir=str(self.folder / "plain"), lods=False)
        self.assertNotIn("toon", manifest)
        self.assertEqual(manifest["files"][0]["meshes"][0]["triangles"], triangles)
        report = export.verify(manifest["manifest_path"])
        self.assertTrue(report["ok"], report["failed"])
        self.assertEqual(report["toon"], {"present": False, "missing_textures": []})

    def test_unreal_script_warns_older_master(self) -> None:
        """The import script names the contract parameters M_AgentToon does not declare (a master
        built before them: the instance's values would do nothing) in a warning that says to run
        build_toon_master.py again; none against a master declaring them all."""
        head, maps = self.head()
        out = self.folder / "older"
        manifest = export.export_asset([head], target="UE5", out_dir=str(out), name="Head", textures=maps,
                                       toon=True, lods=False)
        text = (out / manifest["script"]).read_text()
        tree = ast.parse(text)
        kept: list[ast.stmt] = [node for node in tree.body if (isinstance(node, ast.FunctionDef) and node.name == "_master_lacks")
                or (isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id in {"TOON", "TOON_KINDS"}
                                                         for t in node.targets))]
        self.assertEqual(len(kept), 3)
        declared: dict[str, list[str]] = {}

        def lister(kind: str) -> Any:
            def names(_material: object) -> list[str]:
                return declared.get(kind, [])
            return names

        library = type("Library", (), {f"get_{kind}_parameter_names": staticmethod(lister(kind))
                                        for kind in ("scalar", "vector", "texture", "static_switch")})
        namespace: dict[str, Any] = {"unreal": type("Unreal", (), {"MaterialEditingLibrary": library})}
        exec(compile(ast.Module(body=kept, type_ignores=[]), manifest["script"], "exec"), namespace)  # noqa: S102 (the export's own script's function)
        contract = namespace["TOON"]
        polish = {"EdgeWear", "AOTint", "RoughBreakup", "GradientTop", "GradientBottom"}
        declared.update({"scalar": [k for k in contract["scalars"] if k not in polish],
                         "vector": [k for k in contract["vectors"] if k != "AOTintColor"],
                         "texture": list(contract["textures"]), "static_switch": list(contract["flags"])})
        lacking = namespace["_master_lacks"](object(), [contract])
        self.assertEqual(lacking, sorted({*polish, "AOTintColor"}))
        declared.update({"scalar": list(contract["scalars"]), "vector": list(contract["vectors"])})
        self.assertEqual(namespace["_master_lacks"](object(), [contract]), [])
        self.assertIn("_master_lacks(parent, ", text)
        self.assertIn("build_toon_master.py", text)

    def test_unreal_script_toon_branch(self) -> None:
        head, maps = self.head()
        out = self.folder / "script"
        manifest = export.export_asset([head], target="UE5", out_dir=str(out), name="Head", textures=maps,
                                       toon=True, lods=False)
        text = (out / manifest["script"]).read_text()
        self.assertIsNotNone(compile(text, manifest["script"], "exec"))
        tree = ast.parse(text)
        assigned = {target.id: node.value for node in tree.body if isinstance(node, ast.Assign)
                    for target in node.targets if isinstance(target, ast.Name)}
        self.assertEqual(ast.literal_eval(assigned["TOON_MATERIAL"]), "/Game/BlenderAgent/M_AgentToon")
        self.assertEqual(ast.literal_eval(assigned["OUTLINE_MATERIAL"]), "/Game/BlenderAgent/M_AgentOutline")
        contract: dict[str, Any] = ast.literal_eval(assigned["TOON"])
        self.assertEqual(contract, json.loads((out / "Head.toon.json").read_text()))
        self.assertEqual({group: set(contract[group]) for group in ("scalars", "vectors", "flags")},
                         {"scalars": SCALARS, "vectors": VECTORS, "flags": FLAGS})
        needed = ("set_material_instance_texture_parameter_value", "set_material_instance_scalar_parameter_value",
                  "set_material_instance_vector_parameter_value", "set_material_instance_static_switch_parameter_value",
                  "overlay_material", '"_Outline"', "TC_HALF_FLOAT", "BLEND_MASKED", "override_blend_mode", '"AlphaUV"',
                  "_colour_files()")
        self.assertEqual([word for word in needed if word not in text], [])

        # Without toon, the script has no toon contract and still compiles.
        plain = export.export_asset([head], target="UE5", out_dir=str(self.folder / "pbr"), name="Head",
                                    textures=maps, lods=False)
        plain_text = (self.folder / "pbr" / plain["script"]).read_text()
        plain_tree = ast.parse(plain_text)
        plain_assigned = {target.id: node.value for node in plain_tree.body if isinstance(node, ast.Assign)
                          for target in node.targets if isinstance(target, ast.Name)}
        self.assertIsNone(ast.literal_eval(plain_assigned["TOON"]))

    def test_expression_atlas_in_the_export(self) -> None:
        # An eye-like mesh swapping cells of an atlas: its entry carries the atlas and the layout.
        head, maps = self.head()
        bpy.ops.mesh.primitive_cube_add(size=0.05, location=(0.1, 0.0, 1.8))
        eye = bpy.context.active_object
        assert eye is not None
        eye.name = "Eye"
        atlas = saved_image(self.folder / "maps" / "atlas.png", (0.2, 0.4, 0.9, 1.0), data=False)
        _ = agent.toon.setup(eye, base_color=atlas.name)
        layout = {"NORMAL": (0, 0), "STAR": (1, 0)}
        agent.expressions.texture_swap(eye, layout, columns=2, rows=1)
        out = self.folder / "eyes"
        manifest = export.export_asset([head, eye], target="UE5", out_dir=str(out), name="Head", textures=maps,
                                       toon=True, lods=False)
        data = json.loads((out / "Head.toon.json").read_text())
        entry = data["materials"]["AgentToon_Eye"]
        self.assertEqual(entry["expressions"], agent.toon.contract(eye)["expressions"])
        self.assertEqual(entry["expressions"]["layout"], {"NORMAL": [0, 0], "STAR": [1, 0]})
        copied = entry["textures"]["ExpressionAtlas"]
        self.assertTrue(copied["srgb"])
        self.assertEqual((out / copied["file"]).read_bytes(), (self.folder / "maps" / "atlas.png").read_bytes())
        self.assertEqual(entry["textures"]["BaseColor"], copied)  # the atlas is its base colour, copied once
        self.assertNotIn("expressions", data["materials"][f"AgentToon_{head.name}"])
        report = export.verify(manifest["manifest_path"])
        self.assertTrue(report["ok"], report["failed"])

    def test_view_correctives_in_the_export(self) -> None:
        # The head's view correctives reach toon.json, at the top and in its material's entry.
        head, maps = self.head()
        _ = agent.rig.add_view_correctives(head)
        table = agent.rig.view_corrective_table(head)
        out = self.folder / "views"
        manifest = export.export_asset(head, target="UE5", out_dir=str(out), name="Head", textures=maps,
                                       toon=True, lods=False)
        data = json.loads((out / "Head.toon.json").read_text())
        self.assertEqual(data["view_correctives"], table)
        self.assertEqual(data["materials"][f"AgentToon_{head.name}"]["view_correctives"], table)
        report = export.verify(manifest["manifest_path"])
        self.assertTrue(report["ok"], report["failed"])

    def test_hair_highlight_and_alpha_in_the_export(self) -> None:
        # Hair with an angel-ring highlight and tip alpha: its entry has the highlight's copy and UV
        # channel, and the alpha in the u of a UV channel after the face mask's.
        head, maps = self.head()
        hair = agent.hair.strands([np.array([[x, 0.0, 0.3], [x, -0.05, 0.2], [x, -0.05, 0.1]]) for x in (-0.03, 0.0, 0.03)])
        _ = agent.hair.highlight_uvs(hair)
        _ = agent.hair.tip_alpha(hair)
        hair_mesh = cast(bpy.types.Mesh, hair.data)
        layers = [layer.name for layer in hair_mesh.uv_layers]
        ring = saved_image(self.folder / "maps" / "ring.png", (0.5, 0.5, 0.5, 1.0), data=True)
        _ = agent.toon.setup(hair, base_color=(0.1, 0.1, 0.1, 1.0), highlight=ring.name, alpha_attribute="hair_alpha")
        out = self.folder / "hair"
        manifest = export.export_asset([head, hair], target="UE5", out_dir=str(out), name="Head", textures=maps,
                                       toon=True, lods=False)
        data = json.loads((out / "Head.toon.json").read_text())
        entry = data["materials"]["AgentToon_Hair"]
        self.assertEqual(data["scalars"]["FaceMaskUV"], 2.0)  # after the hair's two maps
        self.assertEqual((entry["scalars"]["HighlightUV"], entry["scalars"]["AlphaUV"]), (1.0, 3.0))
        self.assertTrue(entry["flags"]["AlphaFromAttribute"])
        self.assertEqual((data["scalars"]["HighlightUV"], data["scalars"]["AlphaUV"]), (-1.0, -1.0))  # the head's
        self.assertFalse(data["flags"]["AlphaFromAttribute"])
        copied = entry["textures"]["Highlight"]
        self.assertFalse(copied["srgb"])
        self.assertEqual((out / copied["file"]).read_bytes(), (self.folder / "maps" / "ring.png").read_bytes())
        report = export.verify(manifest["manifest_path"])
        self.assertTrue(report["ok"], report["failed"])
        self.assertEqual([layer.name for layer in hair_mesh.uv_layers], layers)  # the scene's hair as it was

        corner_verts = np.empty(len(hair_mesh.loops), dtype=np.int32)
        hair_mesh.loops.foreach_get("vertex_index", corner_verts)
        alpha = np.empty(len(hair_mesh.vertices), dtype=np.float64)
        cast(bpy.types.FloatAttribute, hair_mesh.attributes["hair_alpha"]).data.foreach_get("value", alpha)
        _ = bpy.ops.import_scene.fbx(filepath=str(out / manifest["files"][0]["path"]))
        imported = next(o for o in bpy.context.selected_objects if o.type == 'MESH' and o.name.startswith("Hair"))
        data_in = cast(bpy.types.Mesh, imported.data)
        self.assertEqual(data_in.uv_layers[3].name, agent.toon.ALPHA_UV)
        uvs = np.empty(len(data_in.loops) * 2, dtype=np.float64)
        data_in.uv_layers[3].uv.foreach_get("vector", uvs)
        # The file's faces are triangles: the same values, on more corners.
        np.testing.assert_allclose(np.unique(uvs[0::2].round(4)), np.unique(alpha[corner_verts].round(4)), atol=1e-4)

    def test_hair_channels_stay_in_the_master_uv_channels(self) -> None:
        # M_AgentToon reads UV channels 0-3: an alpha channel or a highlight map past them is refused.
        head, maps = self.head()
        hair = agent.hair.strands([np.array([[0.0, 0.0, 0.3], [0.0, -0.05, 0.1]])])
        hair_mesh = cast(bpy.types.Mesh, hair.data)
        _ = hair_mesh.uv_layers.new(name="A")
        _ = agent.hair.highlight_uvs(hair)  # channel 2: the face mask goes in 3, the alpha would in 4
        _ = agent.hair.tip_alpha(hair)
        ring = saved_image(self.folder / "maps" / "ring.png", (0.5, 0.5, 0.5, 1.0), data=True)
        look = {"base_color": (0.1, 0.1, 0.1, 1.0), "highlight": ring.name}
        _ = agent.toon.setup(hair, {**look, "alpha_attribute": "hair_alpha"})
        out = self.folder / "full"
        with self.assertRaisesRegex(ValueError, "'Hair'.*alpha.*UV channel 4"):
            _ = export.export_asset([head, hair], target="UE5", out_dir=str(out), name="Head", textures=maps,
                                    toon=True, lods=False)
        self.assertFalse(out.exists() and any(out.iterdir()))
        # Alone it fits (channel 3), but an attribute removed after setup is named.
        hair_mesh.attributes.remove(hair_mesh.attributes["hair_alpha"])
        with self.assertRaisesRegex(ValueError, "alpha_attribute.*hair_alpha"):
            _ = export.export_asset([hair], target="UE5", out_dir=str(out), name="Hair", textures=maps,
                                    toon=True, lods=False)
        # A highlight map in channel 4.
        hair_mesh.uv_layers.remove(hair_mesh.uv_layers["HighlightUV"])
        for extra in ("B", "C"):
            _ = hair_mesh.uv_layers.new(name=extra)
        _ = agent.hair.highlight_uvs(hair)
        _ = agent.toon.setup(hair, look)
        with self.assertRaisesRegex(ValueError, "'Hair'.*HighlightUV.*UV channel 4"):
            _ = export.export_asset([hair], target="UE5", out_dir=str(out), name="Hair", textures=maps,
                                    toon=True, lods=False)
        self.assertFalse(out.exists() and any(out.iterdir()))

    def test_own_base_colour_kept(self) -> None:
        # A mesh whose base colour is an image of its own (an eye) keeps it in Unreal; one sharing
        # the primary's image shades with the texture set's base colour.
        head, maps = self.head()
        bpy.ops.mesh.primitive_cube_add(size=0.05, location=(0.1, 0.0, 1.8))
        eye = bpy.context.active_object
        assert eye is not None
        eye.name = "Eye"
        iris = saved_image(self.folder / "maps" / "iris.png", (0.2, 0.4, 0.9, 1.0), data=False)
        _ = agent.toon.setup(eye, base_color=iris.name)
        bpy.ops.mesh.primitive_cube_add(size=0.05, location=(-0.1, 0.0, 1.8))
        ear = bpy.context.active_object
        assert ear is not None
        ear.name = "Ear"
        _ = agent.toon.setup(ear, base_color=agent.toon.settings_of(head).base_color)  # pyright: ignore[reportOptionalMemberAccess]
        out = self.folder / "own"
        manifest = export.export_asset([eye, head, ear], target="UE5", out_dir=str(out), name="Head", textures=maps,
                                       toon=True, lods=False)
        data = json.loads((out / "Head.toon.json").read_text())
        own = data["materials"]["AgentToon_Eye"]["textures"]["BaseColor"]
        self.assertTrue(own["srgb"])
        self.assertNotEqual(own["file"], data["textures"]["BaseColor"]["file"])
        self.assertIn(own["file"], manifest["textures"].values())
        self.assertEqual((out / own["file"]).read_bytes(), (self.folder / "maps" / "iris.png").read_bytes())
        self.assertEqual(data["materials"]["AgentToon_Ear"]["textures"]["BaseColor"], data["textures"]["BaseColor"])
        self.assertEqual(data["materials"][f"AgentToon_{head.name}"]["textures"]["BaseColor"],
                         data["textures"]["BaseColor"])
        report = export.verify(manifest["manifest_path"])
        self.assertTrue(report["ok"], report["failed"])

        # An image of its own that was never saved is refused, naming the mesh and the image.
        unsaved = bpy.data.images.new("iris_unsaved", 4, 4, alpha=True)
        _ = agent.toon.setup(eye, base_color=unsaved.name)
        refused = self.folder / "refused"
        with self.assertRaisesRegex(ValueError, "BaseColor image of 'Eye'"):
            _ = export.export_asset([eye, head, ear], target="UE5", out_dir=str(refused), name="Head",
                                    textures=maps, toon=True, lods=False)
        self.assertFalse(refused.exists() and any(refused.iterdir()))

    def test_flat_base_colour_kept(self) -> None:
        """A mesh shaded with a flat colour (a highlight card, an outfit detail) keeps that colour in
        Unreal instead of sampling the body's texture set with its own UVs (Phase B review Ic)."""
        head, maps = self.head()
        bpy.ops.mesh.primitive_cube_add(size=0.05, location=(0.1, 0.0, 1.8))
        bow = bpy.context.active_object
        assert bow is not None
        bow.name = "Bow"
        _ = agent.toon.setup(bow, base_color=(0.8, 0.1, 0.02, 1.0))
        out = self.folder / "flat"
        manifest = export.export_asset([head, bow], target="UE5", out_dir=str(out), name="Head", textures=maps,
                                       toon=True, lods=False)
        data = json.loads((out / "Head.toon.json").read_text())
        own = data["materials"]["AgentToon_Bow"]["textures"]["BaseColor"]
        self.assertTrue(own["srgb"])
        self.assertNotEqual(own["file"], data["textures"]["BaseColor"]["file"])
        self.assertIn(own["file"], manifest["textures"].values())
        stored = agent.image.read(str(out / own["file"]), origin="TOP")
        linear = np.array([0.8, 0.1, 0.02])
        encoded = np.where(linear <= 0.0031308, 12.92 * linear, 1.055 * linear ** (1.0 / 2.4) - 0.055)
        np.testing.assert_allclose(stored[..., :3].reshape(-1, 3), np.broadcast_to(encoded, (stored.shape[0] * stored.shape[1], 3)),
                                   atol=0.6 / 255)
        np.testing.assert_allclose(stored[..., 3], 1.0)
        self.assertEqual(data["materials"][f"AgentToon_{head.name}"]["textures"]["BaseColor"],
                         data["textures"]["BaseColor"])
        report = export.verify(manifest["manifest_path"])
        self.assertTrue(report["ok"], report["failed"])

    def test_base_colour_alpha_in_the_export(self) -> None:
        """Lace cut by its base colour's alpha keeps its own image, alpha and all, and its entry and
        outline say to cut; the primary mesh, whose engine base colour is the texture set's, may not
        (Phase B review Id)."""
        head, maps = self.head()
        lace = agent.garment.details.lace([(0.0, -0.1, 1.5), (0.1, -0.1, 1.5)], width=0.02, texture_size=32,
                                          filepath=str(self.folder / "maps" / "lace.png"), name="Lace")
        material = lace.active_material
        assert material is not None and material.node_tree is not None
        image = next(n.image for n in material.node_tree.nodes if isinstance(n, bpy.types.ShaderNodeTexImage))
        assert image is not None
        _ = agent.toon.setup(lace, base_color=image.name, alpha_from_base_color=True)
        out = self.folder / "lace"
        manifest = export.export_asset([head, lace], target="UE5", out_dir=str(out), name="Head", textures=maps,
                                       toon=True, lods=False)
        data = json.loads((out / "Head.toon.json").read_text())
        entry = data["materials"]["AgentToon_Lace"]
        self.assertTrue(entry["flags"]["AlphaFromBaseColor"])
        self.assertFalse(data["flags"]["AlphaFromBaseColor"])
        own = entry["textures"]["BaseColor"]
        self.assertNotEqual(own["file"], data["textures"]["BaseColor"]["file"])
        self.assertEqual((out / own["file"]).read_bytes(), (self.folder / "maps" / "lace.png").read_bytes())
        self.assertIn("AlphaFromBaseColor", (out / "import_Head.py").read_text())
        self.assertTrue(export.verify(manifest["manifest_path"])["ok"])

        with self.assertRaisesRegex(ValueError, "alpha_from_base_color"):
            _ = export.export_asset([lace], target="UE5", out_dir=str(self.folder / "alone"), name="Lace",
                                    textures=maps, toon=True, lods=False)

    def test_each_toon_mesh_keeps_its_own_settings(self) -> None:
        # A character of several toon meshes: each mesh's materials get its own settings and images
        # in the contract, and the Unreal script gives every slot a toon instance.
        head, maps = self.head()
        bpy.ops.mesh.primitive_cube_add(size=0.1, location=(0.0, 0.0, 1.8))
        band = bpy.context.active_object
        assert band is not None
        band.name = "Band"
        band_ilm = saved_image(self.folder / "maps" / "band_ilm.png", (1.0, 0.2, 0.0, 0.5), data=True)
        _ = agent.toon.setup(band, ilm=band_ilm.name, outline_color=(1.0, 0.0, 0.0, 1.0),
                             ramp_tints=((0.5, 0.5, 1.0, 1.0),))
        bpy.ops.mesh.primitive_cube_add(size=0.05, location=(0.1, 0.0, 1.8))
        pin = bpy.context.active_object
        assert pin is not None
        pin.name = "Pin"
        _ = agent.toon.setup(pin, shadow_tint=(0.2, 0.3, 0.6, 1.0))  # no ILM image
        out = self.folder / "three"
        manifest = export.export_asset([head, band, pin], target="UE5", out_dir=str(out), name="Head", textures=maps,
                                       toon=True, lods=False)
        data = json.loads((out / "Head.toon.json").read_text())
        self.assertEqual(data["textures"]["ILM"], {"file": "T_Head_ILM.png", "srgb": False})  # the head's image
        materials = data["materials"]
        self.assertEqual(set(materials), {f"AgentToon_{head.name}", "AgentToon_Band", "AgentToon_Pin"})
        own = materials[f"AgentToon_{head.name}"]
        self.assertEqual(own["instance"], "MI_Head")
        self.assertEqual({k: own[k] for k in ("textures", "scalars", "vectors", "flags")},
                         {k: data[k] for k in ("textures", "scalars", "vectors", "flags")})
        for obj, instance in ((band, "MI_Head_Band"), (pin, "MI_Head_Pin")):
            with self.subTest(mesh=obj.name):
                entry = materials[f"AgentToon_{obj.name}"]
                contract = agent.toon.contract(obj)
                self.assertEqual(entry["instance"], instance)
                self.assertEqual(entry["vectors"], contract["vectors"])
                self.assertEqual(entry["scalars"], {**contract["scalars"], "FaceMaskUV": data["scalars"]["FaceMaskUV"]})
                self.assertEqual(entry["flags"], {**contract["flags"], "OutlineFromVertexColor": True})
                # A flat base colour (the default grey here) is the colour Blender shows: its own texture.
                self.assertEqual(entry["textures"]["BaseColor"], {"file": f"T_Head_BaseColor_{obj.name}.png", "srgb": True})
                self.assertIn(entry["textures"]["ILM"]["file"], manifest["textures"].values())
        band_ilm_file = materials["AgentToon_Band"]["textures"]["ILM"]["file"]
        self.assertEqual((out / band_ilm_file).read_bytes(), (self.folder / "maps" / "band_ilm.png").read_bytes())
        # Without an image of its own, the pin shades with the texture set's ILM, kept beside the head's.
        pin_ilm_file = materials["AgentToon_Pin"]["textures"]["ILM"]["file"]
        self.assertNotIn(pin_ilm_file, (data["textures"]["ILM"]["file"], band_ilm_file))
        self.assertTrue((out / pin_ilm_file).is_file())

        report = export.verify(manifest["manifest_path"])
        self.assertTrue(report["ok"], report["failed"])
        (out / band_ilm_file).unlink()
        self.assertEqual(export.verify(manifest["manifest_path"])["toon"]["missing_textures"], [band_ilm_file])

        text = (out / manifest["script"]).read_text()
        tree = ast.parse(text)
        assigned = {target.id: node.value for node in tree.body if isinstance(node, ast.Assign)
                    for target in node.targets if isinstance(target, ast.Name)}
        self.assertEqual(ast.literal_eval(assigned["TOON"]), data)
        self.assertIn("material_slot_name", text)

        # Another mesh's image that is not on disk is refused, naming the mesh.
        unsaved = bpy.data.images.new("band_unsaved", 4, 4, alpha=True)
        _ = agent.toon.setup(band, ilm=unsaved.name)
        refused = self.folder / "refused"
        with self.assertRaisesRegex(ValueError, "Band"):
            _ = export.export_asset([head, band, pin], target="UE5", out_dir=str(refused), name="Head",
                                    textures=maps, toon=True, lods=False)
        self.assertFalse(refused.exists() and any(refused.iterdir()))

    def test_toon_requires_settings(self) -> None:
        head, maps = self.head()
        plain = agent.retopo.anime_head(subdivisions=1)
        out = self.folder / "refused"
        with self.assertRaisesRegex(ValueError, plain.name):
            _ = export.export_asset([plain], target="UE5", out_dir=str(out), textures=maps, toon=True, lods=False)
        with self.assertRaisesRegex(ValueError, "textures"):
            _ = export.export_asset([head], target="UE5", out_dir=str(out), toon=True, lods=False)
        with self.assertRaisesRegex(ValueError, "UE5"):
            _ = export.export_asset([head], target="GODOT", out_dir=str(out), textures=maps, toon=True, lods=False)
        with self.assertRaisesRegex(TypeError, "toon"):
            _ = export.export_asset([head], target="UE5", out_dir=str(out), textures=maps, toon=cast(Any, "yes"))
        self.assertFalse(out.exists() and any(out.iterdir()))

    def test_painted_ilm_is_the_exported_ilm(self) -> None:
        # The ILM image agent.toon shades with goes to the engine as it is, not a map of defaults.
        head, maps = self.head()
        painted = self.folder / "maps" / "ilm_painted.png"
        image = bpy.data.images.new("ilm_painted", 8, 8, alpha=True)
        settings = image.colorspace_settings
        assert settings is not None
        settings.name = 'Non-Color'  # pyright: ignore[reportAttributeAccessIssue] (the stub's enum lists only the default)
        rows, columns = np.mgrid[0:8, 0:8]
        values = np.stack([columns / 7.0, rows / 7.0, np.zeros((8, 8)), (columns >= 4).astype(np.float64)], axis=-1)
        image.pixels.foreach_set(cast(Sequence[float], cast(object, values.astype(np.float32).ravel())))
        image.filepath_raw = str(painted)
        image.file_format = 'PNG'
        image.save()
        _ = agent.toon.setup(head, ilm=image.name)
        out = self.folder / "painted"
        manifest = export.export_asset([head], target="UE5", out_dir=str(out), name="Head", textures=maps,
                                       toon=True, lods=False)
        self.assertEqual(manifest["textures"]["ILM"], "T_Head_ILM.png")
        self.assertEqual((out / "T_Head_ILM.png").read_bytes(), painted.read_bytes())
        toon = json.loads((out / "Head.toon.json").read_text())
        self.assertEqual(toon["textures"]["ILM"], {"file": "T_Head_ILM.png", "srgb": False})
        report = export.verify(manifest["manifest_path"])
        self.assertTrue(report["ok"], report["failed"])

        # ILM channels given as well would disagree with the image: refused, nothing written.
        refused = self.folder / "two_ilms"
        with self.assertRaisesRegex(ValueError, "ramp_id"):
            _ = export.export_asset([head], target="UE5", out_dir=str(refused), name="Head",
                                    textures={**maps, "ramp_id": str(painted)}, toon=True, lods=False)
        # An ILM image never saved cannot reach the engine.
        unsaved = bpy.data.images.new("ilm_unsaved", 4, 4, alpha=True)
        _ = agent.toon.setup(head, ilm=unsaved.name)
        with self.assertRaisesRegex(ValueError, "ILM"):
            _ = export.export_asset([head], target="UE5", out_dir=str(refused), name="Head", textures=maps,
                                    toon=True, lods=False)
        self.assertFalse(refused.exists() and any(refused.iterdir()))

    def test_toon_export_with_lods_and_morph_targets(self) -> None:
        # A toon head with ARKit's shapes and LOD levels: each level's file has the keys, the
        # outline normals and the face mask, verify passes, and the scene is as it was.
        head, maps = self.head()
        _ = agent.rig.face_shapes.add_arkit_shapes(head)
        keys = cast(bpy.types.Mesh, head.data).shape_keys
        assert keys is not None
        names = [block.name for block in keys.key_blocks[1:]]
        chain = export.make_lods(head, ratios=(1.0, 0.5))
        meshes = [cast(bpy.types.Mesh, obj.data) for obj in chain]
        uv_names = [[layer.name for layer in mesh.uv_layers] for mesh in meshes]
        colours = [[attribute.name for attribute in mesh.color_attributes] for mesh in meshes]
        out = self.folder / "lods"
        manifest = export.export_asset([head], target="UE5", out_dir=str(out), name="Head", textures=maps, toon=True)
        self.assertEqual([level["morph_targets"] for level in manifest["lods"]], [names, names])
        report = export.verify(manifest["manifest_path"])
        self.assertTrue(report["ok"], report["failed"])
        self.assertEqual(len([c for c in report["checks"] if c["check"] == "morph targets"]), 2)
        channel = int(json.loads((out / manifest["toon"]).read_text())["scalars"]["FaceMaskUV"])

        _ = bpy.ops.import_scene.fbx(filepath=str(out / manifest["lods"][1]["file"]), colors_type='LINEAR')
        imported = next(o for o in bpy.context.selected_objects if o.type == 'MESH')
        data = cast(bpy.types.Mesh, imported.data)
        mask = data.uv_layers[channel]
        self.assertEqual(mask.name, "FaceMask")
        uvs = np.empty(len(mask.uv) * 2, dtype=np.float64)
        mask.uv.foreach_get("vector", uvs)
        self.assertGreater(float(uvs[0::2].max()), 0.99)
        self.assertLess(float(uvs[0::2].min()), 0.01)
        colour = data.color_attributes[0]
        assert isinstance(colour, (bpy.types.FloatColorAttribute, bpy.types.ByteColorAttribute))
        rgba = np.empty(len(colour.data) * 4, dtype=np.float64)
        colour.data.foreach_get("color", rgba)
        np.testing.assert_allclose(np.linalg.norm(rgba.reshape(-1, 4)[:, :3] * 2.0 - 1.0, axis=1), 1.0, atol=0.03)
        assert data.shape_keys is not None
        self.assertEqual([block.name for block in data.shape_keys.key_blocks[1:]], names)

        self.assertEqual([[layer.name for layer in mesh.uv_layers] for mesh in meshes], uv_names)
        self.assertEqual([[attribute.name for attribute in mesh.color_attributes] for mesh in meshes], colours)
        for obj in chain:
            outline = obj.modifiers["AgentOutline"]
            self.assertTrue(outline.show_viewport and outline.show_render, obj.name)

    def test_toon_uv_map_must_be_the_first(self) -> None:
        # M_AgentToon samples the toon's images, and decodes the outline normals, in UV channel 0.
        head, maps = self.head()
        mesh = cast(bpy.types.Mesh, head.data)
        first = mesh.uv_layers[0].name
        _ = mesh.uv_layers.new(name="Atlas")
        names = [layer.name for layer in mesh.uv_layers]
        out = self.folder / "atlas"
        _ = agent.toon.setup(head, uv_map="Atlas")
        with self.assertRaisesRegex(ValueError, "uv_map.*Atlas"):
            _ = export.export_asset([head], target="UE5", out_dir=str(out), name="Head", textures=maps, toon=True,
                                    lods=False)
        # Naming none, the toon shades with the active map (and EEVEE with the one active for render).
        _ = agent.toon.setup(head, uv_map=None)
        for flag in ("active", "active_render"):
            with self.subTest(flag=flag):
                setattr(mesh.uv_layers["Atlas"], flag, True)
                with self.assertRaisesRegex(ValueError, "uv_map.*Atlas"):
                    _ = export.export_asset([head], target="UE5", out_dir=str(out), name="Head", textures=maps,
                                            toon=True, lods=False)
                setattr(mesh.uv_layers[first], flag, True)
        self.assertEqual([layer.name for layer in mesh.uv_layers], names)
        self.assertFalse(out.exists() and any(out.iterdir()))
        manifest = export.export_asset([head], target="UE5", out_dir=str(out), name="Head", textures=maps, toon=True,
                                       lods=False)
        self.assertTrue(export.verify(manifest["manifest_path"])["ok"])

    def test_shader_compiles_only_what_the_asset_uses(self) -> None:
        """A plain prop's contract switches every optional part of the shading off, whatever textures
        the export writes; each part a mesh uses is switched on, for its own materials alone."""
        def exported(name: str, objects: list[bpy.types.Object], maps: dict[str, str]) -> dict[str, dict[str, bool]]:
            out = self.folder / name
            _ = export.export_asset(objects, target="UE5", out_dir=str(out), name=name, textures=maps, toon=True,
                                    lods=False)
            materials = json.loads((out / f"{name}.toon.json").read_text())["materials"]
            return {material.removeprefix("AgentToon_"): {key: entry["flags"][key] for key in FEATURES}
                    for material, entry in materials.items()}

        def on(flags: dict[str, bool]) -> set[str]:
            return {key for key, value in flags.items() if value}

        head, maps = self.head()
        bpy.ops.mesh.primitive_cube_add(size=0.05, location=(0.1, 0.0, 1.8))
        pin = bpy.context.active_object
        assert pin is not None
        pin.name = "Pin"
        _ = agent.toon.setup(pin)
        colour = {"base_color": maps["base_color"]}
        self.assertEqual(on(exported("Plain", [pin], colour)["Pin"]), set())  # its ILM texture holds the defaults
        mask = saved_image(self.folder / "maps" / "mask.png", (1.0, 1.0, 1.0, 1.0), data=True)
        baked = {**colour, "specular_mask": mask.filepath_raw}
        self.assertEqual(on(exported("Baked", [pin], baked)["Pin"]), {"UseILM"})
        metal = {**colour, "metallic": mask.filepath_raw}  # packed into the ILM too, but not shaded from it
        self.assertEqual(on(exported("Metal", [pin], metal)["Pin"]), set())
        _ = agent.toon.setup(pin, rim=0.4, hair_shadow=mask.name)
        both = exported("Both", [head, pin], maps)
        self.assertEqual(on(both["Pin"]), {"UseRim", "UseHairShadow"})
        self.assertEqual(on(both[head.name]), {"UseILM", "UseRamp"})
        off = {"EdgeWear": 0.0, "AOTint": 0.0, "RoughBreakup": 0.0, "GradientTop": 1.0, "GradientBottom": 1.0}
        plain = {"RampCount": 2.0, "Rim": 0.0, **off}
        self.assertEqual(on(agent.toon.feature_flags([], plain)), set())  # no ILM to pick a tint: the first
        self.assertEqual(on(agent.toon.feature_flags(["Highlight"], {**plain, "GradientTop": 1.3})),
                         {"UseHighlight", "UsePolish"})

    def test_master_declares_the_contract(self) -> None:
        # M_AgentToon declares every contract parameter by name (build_toon_master.py's dicts); a
        # mask the shading multiplies lit by defaults to white, one it adds defaults to black, and
        # the textures the contract marks sRGB are its colour samplers.
        master = Path(__file__).resolve().parents[3] / "tools" / "agent" / "unreal" / "build_toon_master.py"
        tree = ast.parse(master.read_text(encoding="utf-8"))
        declared: dict[str, Any] = {target.id: ast.literal_eval(node.value) for node in tree.body
                                    if isinstance(node, ast.Assign) for target in node.targets
                                    if isinstance(target, ast.Name)
                                    and target.id in ("TEXTURES", "SCALARS", "VECTORS", "FLAGS")}
        self.assertLessEqual(SCALARS, set(declared["SCALARS"]))
        self.assertLessEqual(VECTORS, set(declared["VECTORS"]))
        self.assertLessEqual(FLAGS, set(declared["FLAGS"]))
        textures = {"BaseColor", "ILM", "SDF", "Highlight", "HairShadow", "ExpressionAtlas"}
        self.assertLessEqual(textures, set(declared["TEXTURES"]))
        self.assertEqual(declared["TEXTURES"]["HairShadow"][0], (255, 255, 255, 255))
        self.assertEqual(declared["TEXTURES"]["Highlight"][0], (0, 0, 0, 255))
        self.assertEqual({key for key, value in declared["TEXTURES"].items() if value[1]}, {"BaseColor", "ExpressionAtlas"})

    def test_face_mask_stays_in_the_master_uv_channels(self) -> None:
        # M_AgentToon reads the face mask from UV channels 0-3 (build_toon_master.MASK_CHANNELS).
        master = Path(__file__).resolve().parents[3] / "tools" / "agent" / "unreal" / "build_toon_master.py"
        self.assertRegex(master.read_text(encoding="utf-8"), r"(?m)^MASK_CHANNELS = 4$")
        head, maps = self.head()
        mesh = cast(bpy.types.Mesh, head.data)
        while len(mesh.uv_layers) < 3:
            _ = mesh.uv_layers.new(name=f"Extra{len(mesh.uv_layers)}")
        manifest = export.export_asset([head], target="UE5", out_dir=str(self.folder / "three"), name="Head",
                                       textures=maps, toon=True, lods=False)
        toon = json.loads((self.folder / "three" / manifest["toon"]).read_text())
        self.assertEqual(toon["scalars"]["FaceMaskUV"], 3.0)

        _ = mesh.uv_layers.new(name="Extra3")
        names = [layer.name for layer in mesh.uv_layers]
        out = self.folder / "four"
        with self.assertRaisesRegex(ValueError, "UV channel"):
            _ = export.export_asset([head], target="UE5", out_dir=str(out), name="Head", textures=maps, toon=True,
                                    lods=False)
        self.assertEqual([layer.name for layer in mesh.uv_layers], names)
        self.assertFalse(out.exists() and any(out.iterdir()))
