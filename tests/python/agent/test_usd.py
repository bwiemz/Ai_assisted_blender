# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# pyright: reportUninitializedInstanceVariable=false, reportMissingImports=false, reportAny=false
# pyright: reportUnknownParameterType=false

"""Layered USD assets: ``agent.usd``."""

import logging
import shutil
import tempfile
import unittest
from collections.abc import Iterable
from pathlib import Path
from typing import cast, override

import addon_utils
import bmesh
import bpy
import numpy as np
from agent import scene_scale, usd
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, UsdSkel


def link(obj: bpy.types.Object) -> bpy.types.Object:
    bpy.context.scene.collection.objects.link(obj)
    return obj


def box(name: str, size: tuple[float, float, float] = (1.0, 1.0, 1.0),
        location: tuple[float, float, float] = (0.0, 0.0, 0.5)) -> bpy.types.Object:
    mesh = bpy.data.meshes.new(name)
    bm = bmesh.new()
    _ = bmesh.ops.create_cube(bm, size=1.0)
    bmesh.ops.scale(bm, vec=size, verts=list(bm.verts))
    bm.to_mesh(mesh)
    bm.free()
    obj = link(bpy.data.objects.new(name, mesh))
    obj.location = location
    return obj


def ball(name: str, location: tuple[float, float, float] = (0.0, 0.0, 1.2)) -> bpy.types.Object:
    mesh = bpy.data.meshes.new(name)
    bm = bmesh.new()
    _ = bmesh.ops.create_uvsphere(bm, u_segments=12, v_segments=6, radius=0.5)
    bm.to_mesh(mesh)
    bm.free()
    obj = link(bpy.data.objects.new(name, mesh))
    obj.location = location
    return obj


def paint(obj: bpy.types.Object, name: str, color: tuple[float, float, float, float]) -> bpy.types.Material:
    material = bpy.data.materials.new(name)
    tree = material.node_tree
    assert tree is not None
    principled = tree.nodes.get("Principled BSDF")
    assert isinstance(principled, bpy.types.ShaderNodeBsdfPrincipled)
    socket = principled.inputs["Base Color"]
    assert isinstance(socket, bpy.types.NodeSocketColor)
    socket.default_value = color
    mesh = obj.data
    assert isinstance(mesh, bpy.types.Mesh)
    mesh.materials.clear()
    mesh.materials.append(material)
    return material


def rig_for(body: bpy.types.Object) -> bpy.types.Object:
    """A one-bone rig skinning ``body``, with an action bending the bone over frames 1 to 10."""
    data = bpy.data.armatures.new("Rig")
    rig = link(bpy.data.objects.new("Rig", data))
    bpy.context.view_layer.objects.active = rig
    _ = bpy.ops.object.mode_set(mode='EDIT')
    bone = data.edit_bones.new("spine")
    bone.head, bone.tail = (0.0, 0.0, 0.0), (0.0, 0.0, 1.0)
    _ = bpy.ops.object.mode_set(mode='OBJECT')
    group = body.vertex_groups.new(name="spine")
    mesh = body.data
    assert isinstance(mesh, bpy.types.Mesh)
    group.add(list(range(len(mesh.vertices))), 1.0, 'REPLACE')
    modifier = body.modifiers.new("Armature", 'ARMATURE')
    assert isinstance(modifier, bpy.types.ArmatureModifier)
    modifier.object = rig
    animation = rig.animation_data_create()
    assert animation is not None and rig.pose is not None
    action = bpy.data.actions.new("Bend")
    animation.action = action
    pose = rig.pose.bones["spine"]
    pose.rotation_mode = 'XYZ'
    for frame, angle in ((1, 0.0), (5, 0.5), (10, 0.0)):
        pose.rotation_euler = (angle, 0.0, 0.0)
        _ = pose.keyframe_insert("rotation_euler", frame=frame)
    scene = bpy.context.scene
    scene.frame_start, scene.frame_end = 1, 10
    scene.frame_set(1)
    return rig


def properties(layer: Sdf.Layer) -> dict[str, set[str]]:
    """Each prim spec's path in ``layer`` to the names of the properties it holds."""
    found: dict[str, set[str]] = {}

    def visit(path: Sdf.Path) -> None:
        if path.IsPropertyPath():
            found.setdefault(str(path.GetPrimPath()), set()).add(path.name)
        elif path.IsPrimPath():
            _ = found.setdefault(str(path), set())

    layer.Traverse(Sdf.Path.absoluteRootPath, visit)
    return found


def spec_types(layer: Sdf.Layer) -> set[str]:
    """The prim types ``layer``'s specs say (a layer alone: its ``over`` ancestors hide them from
    a stage's traversal)."""
    types: set[str] = set()
    for path in properties(layer):
        spec = layer.GetPrimAtPath(path)
        if spec is not None and spec.typeName:
            types.add(str(spec.typeName))
    return types


def by_object(stage: Usd.Stage, name: str) -> Usd.Prim:
    """The prim Blender's exporter wrote for object ``name``."""
    for prim in stage.Traverse():
        attr = prim.GetAttribute("userProperties:blender:object_name")
        if attr and attr.Get() == name:
            return prim
    raise AssertionError(f"no prim for object {name!r}")


def mesh_under(prim: Usd.Prim) -> Usd.Prim:
    return next(p for p in Usd.PrimRange(prim) if p.IsA(UsdGeom.Mesh))


def all_ids() -> set[bpy.types.ID]:
    found: set[bpy.types.ID] = set()
    for name in dir(bpy.data):
        value = cast(object, getattr(bpy.data, name, None))
        if not name.startswith("_") and isinstance(value, bpy.types.bpy_prop_collection):
            found.update(i for i in cast(Iterable[object], value) if isinstance(i, bpy.types.ID))
    return found


def composed(*layers: Path) -> Usd.Stage:
    root = Sdf.Layer.CreateAnonymous(".usda")
    root.subLayerPaths = [str(p) for p in layers]
    return Usd.Stage.Open(root)


class UsdTest(unittest.TestCase):
    folder: Path

    @override
    def setUp(self) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        self.folder = Path(tempfile.mkdtemp(prefix="agent_usd_test_"))
        self.addCleanup(shutil.rmtree, self.folder, True)

    def variant_asset(self, departments: tuple[str, ...] = ("model",)) -> Path:
        body = box("Body")
        _ = paint(body, "Paint", (0.8, 0.3, 0.1, 1.0))
        flat = box("LidBox", size=(1.0, 1.0, 0.2), location=(0.0, 0.0, 1.1))
        round_lid = ball("LidBall")
        return usd.export_asset("Crate", str(self.folder / "crate"), departments={d: [body] for d in departments},
                                variants={"lid": {"Flat": [flat], "Round": [round_lid]}})

    def test_layer_stack_and_kind(self) -> None:
        body = box("Body")
        _ = paint(body, "Paint", (0.8, 0.3, 0.1, 1.0))
        rig = rig_for(body)
        bpy.context.scene.render.fps = 30
        out = self.folder / "asset"
        asset = usd.export_asset("Crate", str(out), departments={
            "model": [body], "look": [body], "rig": [body, rig], "anim": [body, rig]})
        self.assertEqual(asset, out / "Crate.usda")
        self.assertEqual(sorted(p.name for p in out.iterdir()),
                         ["Crate.usda", "Crate_anim.usda", "Crate_look.usda", "Crate_model.usda", "Crate_rig.usda"])
        stage = Usd.Stage.Open(str(asset))
        prim = stage.GetDefaultPrim()
        self.assertEqual(str(prim.GetPath()), "/Crate")
        model = Usd.ModelAPI(prim)
        self.assertEqual(model.GetKind(), "component")
        self.assertEqual(model.GetAssetInfo()["name"], "Crate")
        self.assertEqual(list(stage.GetRootLayer().subLayerPaths),
                         ["./Crate_anim.usda", "./Crate_rig.usda", "./Crate_look.usda", "./Crate_model.usda"])
        self.assertEqual(UsdGeom.GetStageUpAxis(stage), "Z")
        # At 30 fps the animation keeps its frames: every layer with samples states the asset's rate.
        self.assertEqual((stage.GetTimeCodesPerSecond(), stage.GetStartTimeCode(), stage.GetEndTimeCode()),
                         (30.0, 1.0, 10.0))
        animation = next(p for p in stage.Traverse() if str(p.GetTypeName()) == "SkelAnimation")
        self.assertEqual(list(animation.GetAttribute("rotations").GetTimeSamples()), [float(f) for f in range(1, 11)])

        # Composed: the rig's SkelRoot and skeleton, the look's binding, the animation.
        self.assertEqual(prim.GetTypeName(), "SkelRoot")
        types = {str(p.GetTypeName()) for p in stage.Traverse()}
        self.assertTrue({"Skeleton", "SkelAnimation", "Material", "Mesh"} <= types, types)
        mesh = mesh_under(by_object(stage, "Body"))
        bound = UsdShade.MaterialBindingAPI(mesh).ComputeBoundMaterial()[0]
        self.assertEqual(bound.GetPrim().GetName(), "Paint")
        points = UsdGeom.Mesh(mesh).GetPointsAttr().Get()
        self.assertEqual(len(points), 8)

        # Each department layer holds its own opinions only.
        layers = {d: properties(Sdf.Layer.FindOrOpen(str(out / f"Crate_{d}.usda"))) for d in usd.DEPARTMENTS}
        self.assertFalse(any(n.startswith("material:binding") for names in layers["model"].values() for n in names))
        for department in ("look", "rig", "anim"):
            self.assertFalse(any("points" in names for names in layers[department].values()), department)
        look = Sdf.Layer.FindOrOpen(str(out / "Crate_look.usda"))
        for path, names in layers["look"].items():
            spec = look.GetPrimAtPath(path)
            if spec is not None and spec.specifier == Sdf.SpecifierOver:
                self.assertTrue(all(n.startswith("material:binding") for n in names), (path, names))
        self.assertIn("Material", spec_types(look))
        rig_names = {n for names in layers["rig"].values() for n in names}
        self.assertTrue(any(n.startswith(("primvars:skel:", "skel:")) for n in rig_names), rig_names)
        self.assertFalse(any(n.startswith("skel:animationSource") for n in rig_names))
        self.assertIn("SkelAnimation", spec_types(Sdf.Layer.FindOrOpen(str(out / "Crate_anim.usda"))))
        self.assertIn("Skeleton", spec_types(Sdf.Layer.FindOrOpen(str(out / "Crate_rig.usda"))))

        with self.assertRaisesRegex(ValueError, "needs the rig"):
            _ = usd.export_asset("Crate", str(out), departments={"model": [body], "anim": [body, rig]})
        # Again with fewer departments: the layers it no longer uses go.
        _ = usd.export_asset("Crate", str(out), departments={"model": [body], "look": [body]})
        self.assertEqual(sorted(p.name for p in out.iterdir()), ["Crate.usda", "Crate_look.usda", "Crate_model.usda"])
        with self.assertRaisesRegex(ValueError, "identifier"):
            _ = usd.export_asset("My Crate", str(out), departments={"model": [body]})
        with self.assertRaisesRegex(ValueError, "model department"):
            _ = usd.export_asset("Crate", str(out), departments={"look": [body]})

    def test_geometry_is_written_at_rest(self) -> None:
        """Exported mid-pose (frame 5, the bone bent), the model layer still holds the mesh as the
        skin binds it: the anim layer's pose then deforms it once, not twice."""
        body = box("Body")
        rig = rig_for(body)
        scene = bpy.context.scene
        scene.frame_set(5)
        mesh = body.data
        assert isinstance(mesh, bpy.types.Mesh)
        rest = np.array([v.co.to_tuple() for v in mesh.vertices])
        evaluated = body.evaluated_get(bpy.context.evaluated_depsgraph_get())
        posed_mesh = evaluated.to_mesh()
        assert posed_mesh is not None
        posed = np.array([v.co.to_tuple() for v in posed_mesh.vertices])
        evaluated.to_mesh_clear()
        self.assertGreater(float(np.abs(posed - rest).max()), 0.1)  # the skin really bends it here
        out = self.folder / "posed"
        _ = usd.export_asset("Crate", str(out), departments={"model": [body], "rig": [body, rig],
                                                             "anim": [body, rig]})
        model = Usd.Stage.Open(str(out / "Crate_model.usda"))
        points = np.array(UsdGeom.Mesh(mesh_under(by_object(model, "Body"))).GetPointsAttr().Get())
        np.testing.assert_allclose(points, rest, atol=1e-5)
        rig_data = rig.data
        assert isinstance(rig_data, bpy.types.Armature)
        self.assertEqual(rig_data.pose_position, 'POSE')
        self.assertEqual(scene.frame_current, 5)

        # Frozen, the mesh holds the pose itself: refused rather than skinned twice.
        token = scene_scale.freeze_rigs([rig])
        self.assertTrue(rig.hide_viewport)
        with self.assertRaisesRegex(ValueError, "thaw_rigs first"):
            _ = usd.export_asset("Crate", str(self.folder / "frozen"), departments={"model": [body], "rig": [body, rig]})
        self.assertEqual(scene_scale.thaw_rigs(token), 2)  # the mesh and its rig
        # Disabled in the viewport, the rig is still selected and written, then disabled again.
        rig.hide_viewport = True
        _ = usd.export_asset("Crate", str(self.folder / "hidden"), departments={"model": [body], "rig": [body, rig]})
        self.assertTrue(rig.hide_viewport)
        self.assertTrue((self.folder / "hidden" / "Crate_rig.usda").exists())

    def test_skinned_outfit_variant_follows_the_skeleton(self) -> None:
        """An outfit in a variant, skinned to the rig: its layer carries the skinning, so USD's own
        skinning deforms it with the anim layer's pose, as Blender does."""
        body = box("Body")
        rig = rig_for(body)
        outfits: list[bpy.types.Object] = []
        for name, size in (("Coat", 1.2), ("Cape", 1.3)):
            outfit = box(name, size=(size, size, size))
            mesh = outfit.data
            assert isinstance(mesh, bpy.types.Mesh)
            outfit.vertex_groups.new(name="spine").add(list(range(len(mesh.vertices))), 1.0, 'REPLACE')
            modifier = outfit.modifiers.new("Armature", 'ARMATURE')
            assert isinstance(modifier, bpy.types.ArmatureModifier)
            modifier.object = rig
            outfits.append(outfit)
        departments: dict[str, list[bpy.types.Object]] = {"model": [body], "rig": [body, rig], "anim": [body, rig]}
        variants = {"outfit": {"Coat": [outfits[0]], "Cape": [outfits[1], rig]}}  # the rig twice: allowed
        out = self.folder / "outfit"
        with self.assertRaisesRegex(ValueError, "parent 'Coat' to 'Rig'"):
            _ = usd.export_asset("Crate", str(out), departments=departments, variants=variants)
        for outfit in outfits:
            outfit.parent = rig  # the rig is at the origin: nothing moves
        with self.assertRaisesRegex(ValueError, "rig department does not hold"):
            _ = usd.export_asset("Crate", str(out), departments={"model": [body]}, variants=variants)
        rig.hide_set(True)
        rig.hide_viewport = True
        asset = usd.export_asset("Crate", str(out), departments=departments, variants=variants)
        self.assertEqual((rig.hide_get(), rig.hide_viewport), (True, True))  # hidden as before
        rig.hide_viewport = False
        rig.hide_set(False)
        # The variants add the outfits' skinning, nothing of the skeleton or its animation.
        composed = Usd.Stage.Open(str(asset))
        for variant in ("Coat", "Cape"):
            layer = Sdf.Layer.FindOrOpen(str(asset.parent / f"Crate_outfit_{variant}.usda"))
            authored: list[Sdf.Path] = []

            def collect(path: Sdf.Path, found: list[Sdf.Path] = authored) -> None:
                if path.IsPropertyPath():
                    found.append(path)

            layer.Traverse(Sdf.Path.absoluteRootPath, collect)
            self.assertTrue(authored, variant)
            self.assertFalse([p for p in authored if layer.GetNumTimeSamplesForPath(p)], variant)
            prims = [composed.GetPrimAtPath(p.GetPrimPath()) for p in authored]  # the other variant's: invalid
            on_skeleton = [p for p in prims if p and p.GetTypeName() in ("Skeleton", "SkelAnimation")]
            self.assertFalse(on_skeleton, variant)

        scene = bpy.context.scene
        scene.frame_set(5)
        evaluated = outfits[0].evaluated_get(bpy.context.evaluated_depsgraph_get())
        posed_mesh = evaluated.to_mesh()
        assert posed_mesh is not None
        expected = np.array([(evaluated.matrix_world @ v.co).to_tuple() for v in posed_mesh.vertices])
        evaluated.to_mesh_clear()
        stage = Usd.Stage.Open(str(asset))
        stage.SetEditTarget(stage.GetSessionLayer())  # the bake stays in memory
        self.assertTrue(UsdSkel.BakeSkinning(stage.Traverse(), Gf.Interval(5, 5)))
        coat = mesh_under(by_object(stage, "Coat"))
        points = np.array(UsdGeom.Mesh(coat).GetPointsAttr().Get(Usd.TimeCode(5)))
        to_world = np.array(UsdGeom.XformCache(Usd.TimeCode(5)).GetLocalToWorldTransform(coat))
        skinned = (np.c_[points, np.ones(len(points))] @ to_world)[:, :3]
        coat_mesh = outfits[0].data
        assert isinstance(coat_mesh, bpy.types.Mesh)
        rest = np.array([v.co.to_tuple() for v in coat_mesh.vertices])
        self.assertGreater(float(np.abs(expected - rest).max()), 0.1)  # really bent at frame 5
        np.testing.assert_allclose(skinned, expected, atol=1e-4)

    def test_variants_switch_geometry(self) -> None:
        asset = self.variant_asset()

        def children() -> set[str]:
            stage = Usd.Stage.Open(str(asset))
            stage.Reload()
            return {p.GetName() for p in stage.GetDefaultPrim().GetChildren()}

        self.assertEqual(children(), {"Body", "LidBox"})  # the first variant unless told otherwise
        self.assertEqual(usd.set_variant(str(asset), None, "lid", "Round"), asset)
        self.assertEqual(children(), {"Body", "LidBall"})
        copy = usd.set_variant(str(asset), "/Crate", "lid", "Flat", out=str(asset.parent / "Crate_flat.usda"))
        copied = Usd.Stage.Open(str(copy))
        self.assertEqual({p.GetName() for p in copied.GetDefaultPrim().GetChildren()}, {"Body", "LidBox"})
        self.assertEqual(children(), {"Body", "LidBall"})  # the original stays as it was
        with self.assertRaisesRegex(ValueError, "no variant 'Domed'"):
            _ = usd.set_variant(str(asset), None, "lid", "Domed")
        with self.assertRaisesRegex(ValueError, "same folder"):
            _ = usd.set_variant(str(asset), None, "lid", "Flat", out=str(self.folder / "elsewhere.usda"))

        flat = usd.flatten(str(asset), str(self.folder / "flat.usda"))
        layer = Sdf.Layer.FindOrOpen(str(flat))
        self.assertEqual(list(layer.subLayerPaths), [])
        stage = Usd.Stage.Open(layer)
        self.assertEqual(list(stage.GetDefaultPrim().GetVariantSets().GetNames()), [])
        self.assertEqual({p.GetName() for p in stage.GetDefaultPrim().GetChildren()}, {"Body", "LidBall"})

        lid = bpy.data.objects["LidBox"]
        with self.assertRaisesRegex(ValueError, "both in the model"):
            _ = usd.export_asset("Crate", str(self.folder / "bad"), departments={"model": [lid]},
                                 variants={"lid": {"Flat": [lid]}})
        with self.assertRaisesRegex(ValueError, "default variant"):
            _ = usd.export_asset("Crate", str(self.folder / "bad"), departments={"model": [bpy.data.objects["Body"]]},
                                 variants={"lid": {"Flat": [lid]}}, default_variants={"lid": "Round"})

    def test_override_layer_has_only_overs_and_recomposes(self) -> None:
        body = box("Body")
        lid = box("Lid", size=(1.0, 1.0, 0.2), location=(0.0, 0.0, 1.1))
        _ = paint(body, "Paint", (0.8, 0.3, 0.1, 1.0))
        _ = paint(lid, "Paint", (0.8, 0.3, 0.1, 1.0))
        lid_mesh = lid.data
        assert isinstance(lid_mesh, bpy.types.Mesh)
        lid_mesh.materials[0] = bpy.data.materials["Paint"]
        out = self.folder / "asset"
        body.hide_set(True)  # hidden in the viewport: exported all the same, and still hidden after
        asset = usd.export_asset("Crate", str(out), departments={"model": [body, lid], "look": [body, lid]})
        self.assertTrue(body.hide_get())
        body.hide_set(False)

        # Model: a move and a hidden object.
        body.location = (0.25, 0.0, 0.5)
        lid.hide_render = True
        edit = usd.override_layer(str(asset), [body, lid], str(out / "edit_model.usda"), department="model")
        self.assertTrue(lid.hide_render)
        self.assertEqual([p.name for p in out.iterdir() if p.name.startswith(".")], [])
        layer = Sdf.Layer.FindOrOpen(str(edit))
        found = properties(layer)
        for path in found:
            spec = layer.GetPrimAtPath(path)
            if spec is not None:
                self.assertEqual(spec.specifier, Sdf.SpecifierOver, path)
        names = {n for props in found.values() for n in props}
        self.assertTrue(any(n.startswith("xformOp") for n in names), names)
        self.assertNotIn("points", names)
        self.assertNotIn("material:binding", names)
        stage = composed(edit, asset)
        moved = by_object(stage, "Body")
        translation = UsdGeom.Xformable(moved).ComputeLocalToWorldTransform(Usd.TimeCode.Default()).ExtractTranslation()
        np.testing.assert_allclose(tuple(translation), (0.25, 0.0, 0.5), atol=1e-6)
        self.assertEqual(UsdGeom.Imageable(by_object(stage, "Lid")).ComputeVisibility(), UsdGeom.Tokens.invisible)
        base = Usd.Stage.Open(str(asset))
        self.assertEqual(UsdGeom.Imageable(by_object(base, "Lid")).ComputeVisibility(), UsdGeom.Tokens.inherited)

        # Look: a new material on the lid.
        lid.hide_render = False
        rust = paint(lid, "Rust", (0.4, 0.2, 0.1, 1.0))
        del rust
        edit = usd.override_layer(str(asset), [lid], str(out / "edit_look.usda"), department="look")
        layer = Sdf.Layer.FindOrOpen(str(edit))
        found = properties(layer)
        new = [p for p in found if (s := layer.GetPrimAtPath(p)) is not None and s.specifier == Sdf.SpecifierDef]
        self.assertTrue(any(p.endswith("/Rust") for p in new), new)
        for path, props in found.items():
            spec = layer.GetPrimAtPath(path)
            if spec is not None and spec.specifier == Sdf.SpecifierOver:
                self.assertTrue(all(n.startswith("material:binding") for n in props), (path, props))
        stage = composed(edit, asset)
        bound = UsdShade.MaterialBindingAPI(mesh_under(by_object(stage, "Lid"))).ComputeBoundMaterial()[0]
        self.assertEqual(bound.GetPrim().GetName(), "Rust")
        bound = UsdShade.MaterialBindingAPI(mesh_under(by_object(stage, "Body"))).ComputeBoundMaterial()[0]
        self.assertEqual(bound.GetPrim().GetName(), "Paint")
        # Unassigning the material removes the binding.
        lid_mesh.materials.clear()
        edit = usd.override_layer(str(asset), [lid], str(out / "edit_unassign.usda"), department="look")
        stage = composed(edit, asset)
        self.assertFalse(UsdShade.MaterialBindingAPI(mesh_under(by_object(stage, "Lid"))).ComputeBoundMaterial()[0])
        with self.assertRaisesRegex(ValueError, "department"):
            _ = usd.override_layer(str(asset), [lid], str(out / "x.usda"), department="lighting")

    def test_inspect_reports_composition(self) -> None:
        asset = self.variant_asset(("model", "look"))
        info = usd.inspect(str(asset))
        self.assertEqual(info["default_prim"], "/Crate")
        self.assertEqual((info["up_axis"], info["meters_per_unit"]), ("Z", 1.0))
        self.assertEqual([Path(p).name for p in info["layer_stack"]],
                         ["Crate.usda", "Crate_look.usda", "Crate_model.usda"])
        self.assertEqual(info["variant_sets"], {"/Crate": {"lid": {"variants": ["Flat", "Round"],
                                                                   "selection": "Flat"}}})
        self.assertEqual(len(info["references"]), 1)
        reference = info["references"][0]
        self.assertEqual((reference["prim"], Path(reference["layer"]).name, reference["target"],
                          reference["via_variant"]), ("/Crate", "Crate_lid_Flat.usda", "/Crate", True))
        self.assertEqual(info["payloads"], [])
        self.assertEqual(info["errors"], [])
        root = next(p for p in info["prims"] if p["path"] == "/Crate")
        self.assertEqual((root["kind"], root["specifier"]), ("component", "def"))
        self.assertIn("Crate_lid_Flat.usda", {Path(p).name for p in info["layers"]})

        broken = self.folder / "broken.usda"
        _ = broken.write_text('#usda 1.0\n(\n    subLayers = [@./missing.usda@]\n)\n\n'
                              'def Xform "Thing" (\n    references = @./nope.usda@</Thing>\n)\n{\n}\n')
        errors = usd.inspect(str(broken))["errors"]
        self.assertTrue(any("nope.usda" in e for e in errors), errors)
        with self.assertRaisesRegex(ValueError, "no USD file"):
            _ = usd.inspect(str(self.folder / "absent.usda"))

    def test_textures_travel_with_the_asset(self) -> None:
        image = bpy.data.images.new("Tex", 8, 8)
        image.filepath_raw = str(self.folder / "tex.png")
        image.file_format = 'PNG'
        image.save()
        body = box("Body")
        material = paint(body, "Paint", (1.0, 1.0, 1.0, 1.0))
        tree = material.node_tree
        assert tree is not None
        node = tree.nodes.new("ShaderNodeTexImage")
        assert isinstance(node, bpy.types.ShaderNodeTexImage)
        node.image = image
        principled = tree.nodes.get("Principled BSDF")
        assert isinstance(principled, bpy.types.ShaderNodeBsdfPrincipled)
        outputs = node.outputs
        assert outputs is not None
        link = tree.links.new(outputs["Color"], principled.inputs["Base Color"])
        assert link is not None
        asset = usd.export_asset("Crate", str(self.folder / "asset"), departments={"model": [body], "look": [body]})
        self.assertTrue((asset.parent / "textures" / "tex.png").is_file())
        flat = usd.flatten(str(asset), str(self.folder / "elsewhere" / "flat.usda"))
        stage = Usd.Stage.Open(str(flat))
        files = [p.GetAttribute("inputs:file").Get() for p in stage.Traverse() if p.HasAttribute("inputs:file")]
        self.assertTrue(files)
        self.assertTrue(all(Path(f.resolvedPath).is_file() for f in files), files)

        # Unlinking the texture: the override drops the connection, the colour's value shows.
        tree.links.remove(link)
        edit = usd.override_layer(str(asset), [body], str(asset.parent / "edit.usda"), department="look")
        stage = composed(edit, asset)
        surface = next(p for p in stage.Traverse() if p.GetAttribute("info:id").Get() == "UsdPreviewSurface")
        self.assertEqual(list(surface.GetAttribute("inputs:diffuseColor").GetConnections()), [])

    def test_import_variant(self) -> None:
        asset = self.variant_asset()
        bpy.ops.wm.read_factory_settings(use_empty=True)
        made = usd.import_variant(str(asset), {"lid": "Round"})
        self.assertEqual({o.name for o in made if o.type == 'MESH'}, {"Body", "LidBall"})
        self.assertEqual(usd.inspect(str(asset))["variant_sets"]["/Crate"]["lid"]["selection"], "Flat")
        with self.assertRaisesRegex(ValueError, "no variant set 'colour'"):
            _ = usd.import_variant(str(asset), {"colour": "Red"})

    def test_storm_render_or_reason(self) -> None:
        body = box("Body")
        _ = paint(body, "Paint", (0.8, 0.3, 0.1, 1.0))
        asset = usd.export_asset("Crate", str(self.folder / "asset"), departments={"model": [body], "look": [body]})
        before = all_ids()
        enabled = bool(addon_utils.check("hydra_storm")[1])
        stale = self.folder / "look.png"
        _ = stale.write_bytes(b"not an image")  # an earlier file must not pass for this render
        records: list[logging.LogRecord] = []
        handler = logging.Handler()
        handler.emit = records.append  # pyright: ignore[reportAttributeAccessIssue] (a list's append is the handler)
        logger = logging.getLogger("agent.usd")
        logger.addHandler(handler)
        try:
            png = usd.render_storm(str(asset), str(self.folder / "look.png"), size=64)
        finally:
            logger.removeHandler(handler)
        self.assertEqual(all_ids(), before)
        self.assertEqual(bool(addon_utils.check("hydra_storm")[1]), enabled)
        if png is None:
            # No GPU context in this background session: the reason is logged.
            self.assertTrue(records)
            self.assertFalse(stale.exists())
            print("render_storm: no Storm render here:", records[-1].getMessage())
            return
        print("render_storm: Storm rendered", png)
        image = bpy.data.images.load(str(png))
        try:
            size = np.zeros(2, dtype=np.int32)
            image.size.foreach_get(size)
            self.assertEqual(size.tolist(), [64, 64])
            pixels = np.zeros(64 * 64 * 4, dtype=np.float32)
            image.pixels.foreach_get(pixels)
            self.assertGreater(float(np.ptp(pixels.reshape(-1, 4)[:, :3])), 0.05)  # not one flat colour
        finally:
            bpy.data.images.remove(image)
        with self.assertRaisesRegex(ValueError, "size"):
            _ = usd.render_storm(str(asset), str(self.folder / "x.png"), size=8)


if __name__ == "__main__":
    unittest.main()
