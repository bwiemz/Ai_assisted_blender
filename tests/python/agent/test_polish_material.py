# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""Material polish operators (agent.polish.material): edge wear, AO tint, breakup and gradients."""

import json
import shutil
import tempfile
import unittest
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, cast, override

import bmesh
import bpy
import numpy as np
import numpy.typing as npt
from agent import export, parts, polish, snapshot, toon
from agent.polish import material as polish_material

Floats = npt.NDArray[np.float64]

MATERIAL = ("edge_wear", "shadow_tint_from_ao", "roughness_breakup", "top_down_gradient")
#: The polish mask where nothing is polished: no wear, no AO tint, no breakup, no change of value.
NO_EFFECT = (0.0, 0.0, 0.0, 0.0)
SCALARS = {"EdgeWear", "AOTint", "RoughBreakup", "GradientTop", "GradientBottom"}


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


def lidded_box(name: str = "Box", *, recess: float = 0.0) -> bpy.types.Object:
    """A unit cube cut 3 times along each edge, unwrapped: its top and the top row of its sides
    ``lid``, the rest ``box``; with ``recess``, the top's inner 3 x 3 vertices sunk that far (a
    hollow the AO mask sees)."""
    bm = bmesh.new()
    _ = bm.loops.layers.uv.new("UVMap")
    _ = bmesh.ops.create_cube(bm, size=1.0, calc_uvs=True)
    _ = bmesh.ops.subdivide_edges(bm, edges=bm.edges[:], cuts=3, use_grid_fill=True)
    for vert in bm.verts:
        if vert.co.z > 0.49 and abs(vert.co.x) < 0.3 and abs(vert.co.y) < 0.3:
            vert.co.z -= recess
    obj = link(name, bm)
    mesh = mesh_of(obj)
    found = np.zeros(len(mesh.polygons) * 3)
    mesh.polygons.foreach_get("center", found)
    _ = parts.assign(obj, ["lid" if z > 0.25 else "box" for z in found.reshape(-1, 3)[:, 2]])
    return obj


def corner_verts(mesh: bpy.types.Mesh) -> npt.NDArray[np.int64]:
    found = np.zeros(len(mesh.loops), dtype=np.int64)
    mesh.loops.foreach_get("vertex_index", found)
    return found


def corner_parts(obj: bpy.types.Object, part: str) -> npt.NDArray[np.bool_]:
    """Which corners are on ``part``'s faces."""
    mesh = mesh_of(obj)
    sizes = np.zeros(len(mesh.polygons), dtype=np.int64)
    mesh.polygons.foreach_get("loop_total", sizes)
    ours = np.zeros(len(mesh.polygons), dtype=np.bool_)
    ours[parts.faces_of(obj, part)] = True
    return np.repeat(ours, sizes)


def face_uvs(obj: bpy.types.Object, part: str, place: Callable[[int, npt.NDArray[np.float32]], Sequence[float]]) -> None:
    """Give each face of ``part`` the UVs ``place(k, uv)`` returns for its k-th corner (``uv`` its
    current one)."""
    mesh = mesh_of(obj)
    uvs = np.zeros(len(mesh.loops) * 2, dtype=np.float32)
    mesh.uv_layers[0].data.foreach_get("uv", uvs)
    uvs = uvs.reshape(-1, 2)
    ours = corner_parts(obj, part)
    for polygon in mesh.polygons:
        for k, corner in enumerate(range(polygon.loop_start, polygon.loop_start + polygon.loop_total)):
            if ours[corner]:
                uvs[corner] = place(k, uvs[corner].copy())
    mesh.uv_layers[0].data.foreach_set("uv", uvs.ravel())


#: A quad's corners on a square: the k-th corner of each face placed there (a placeholder map).
SQUARE = ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0))


def on_square(k: int, _uv: npt.NDArray[np.float32]) -> Sequence[float]:
    """Every face on the whole UV square (all of them overlap)."""
    return SQUARE[k % 4]


def to_middle(_k: int, _uv: npt.NDArray[np.float32]) -> Sequence[float]:
    """Every corner at the square's middle (no UV area)."""
    return (0.5, 0.5)


def left_half(_k: int, uv: npt.NDArray[np.float32]) -> Sequence[float]:
    """The layout squeezed into the square's left half."""
    return (float(uv[0]) * 0.5, float(uv[1]))


def stacked(k: int, _uv: npt.NDArray[np.float32]) -> Sequence[float]:
    """Every face on one small square in the top right (all of them overlap there)."""
    return (0.85 + 0.1 * SQUARE[k % 4][0], 0.85 + 0.1 * SQUARE[k % 4][1])


def overlapping(obj: bpy.types.Object) -> None:
    """The lid's and the box's faces all on the whole square."""
    face_uvs(obj, "lid", on_square)
    face_uvs(obj, "box", on_square)


def flattened(obj: bpy.types.Object) -> None:
    """The lid's faces with no UV area."""
    face_uvs(obj, "lid", to_middle)


def export_toon(case: unittest.TestCase, obj: bpy.types.Object) -> Path:
    """``obj`` exported for UE5 with its toon contract into a fresh folder; the folder."""
    folder = Path(tempfile.mkdtemp(prefix="agent_polish_material_test_"))
    case.addCleanup(shutil.rmtree, folder, True)
    base = bpy.data.images.new(f"{obj.name}_bc", 8, 8, alpha=True)
    base.pixels.foreach_set(np.tile(np.array((0.6, 0.5, 0.4, 1.0), dtype=np.float32), 64).tolist())
    base.filepath_raw = str(folder / f"{obj.name}_bc.png")
    base.file_format = 'PNG'
    base.save()
    _ = export.export_asset([obj], target="UE5", out_dir=str(folder / "ue"), name=obj.name, toon=True, lods=False,
                            textures={"base_color": str(folder / f"{obj.name}_bc.png")})
    return folder / "ue"


def polish_pixels(folder: Path, name: str) -> Floats:
    """The PolishMask texture the export wrote for ``name``: one RGBA row per texel."""
    written = json.loads((folder / f"{name}.toon.json").read_text())
    pm = bpy.data.images.load(str(folder / written["textures"]["PolishMask"]["file"]))
    size = np.zeros(2, dtype=np.int32)
    pm.size.foreach_get(size)
    pixels = np.zeros(int(size[0]) * int(size[1]) * 4, dtype=np.float32)
    pm.pixels.foreach_get(pixels)
    return pixels.reshape(-1, 4).astype(np.float64)


def point_values(obj: bpy.types.Object, name: str) -> Floats:
    mesh = mesh_of(obj)
    found = np.zeros(len(mesh.vertices))
    cast(Any, mesh.attributes[name]).data.foreach_get("value", found)
    return found


def polish_mask(obj: bpy.types.Object) -> Floats:
    """The polish strengths by corner: the mask vector's x (wear), y (AO tint), z (breakup) and the gradient."""
    mesh = mesh_of(obj)
    vector, gradient = mesh.attributes.get(polish.MASK_ATTRIBUTE), mesh.attributes.get(polish.GRADIENT_ATTRIBUTE)
    assert vector is not None and vector.domain == 'CORNER' and vector.data_type == 'FLOAT_VECTOR'
    assert gradient is not None and gradient.domain == 'CORNER' and gradient.data_type == 'FLOAT'
    found = np.zeros(len(mesh.loops) * 3)
    cast(Any, vector).data.foreach_get("vector", found)
    value = np.zeros(len(mesh.loops))
    cast(Any, gradient).data.foreach_get("value", value)
    return np.column_stack((found.reshape(-1, 3), value))


def principled(obj: bpy.types.Object, colour: tuple[float, float, float, float]) -> bpy.types.Material:
    material = bpy.data.materials.new(f"{obj.name}Material")
    tree = material.node_tree
    assert tree is not None
    bsdf = tree.nodes.get("Principled BSDF")
    assert bsdf is not None
    cast(Any, bsdf.inputs["Base Color"]).default_value = colour
    cast(Any, bsdf.inputs["Roughness"]).default_value = 0.5
    mesh_of(obj).materials.append(material)
    return material


def baked_base_colour(obj: bpy.types.Object) -> Floats:
    """Each corner's base colour as Cycles shades it (a DIFFUSE colour bake into a corner colour)."""
    scene = bpy.context.scene
    assert scene is not None
    scene.render.engine = 'CYCLES'
    scene.cycles.samples = 1
    scene.cycles.device = 'CPU'
    mesh = mesh_of(obj)
    target = mesh.color_attributes.get("baked") or mesh.color_attributes.new("baked", 'FLOAT_COLOR', 'CORNER')
    mesh.color_attributes.active_color = target
    view_layer = bpy.context.view_layer
    assert view_layer is not None
    view_layer.update()  # objects made since the last update have no base to select yet
    for other in view_layer.objects:
        other.select_set(other == obj)
    view_layer.objects.active = obj
    view_layer.update()
    _ = bpy.ops.object.bake(type='DIFFUSE', pass_filter={'COLOR'}, target='VERTEX_COLORS')
    found = np.zeros(len(mesh.loops) * 4)
    cast(Any, mesh.color_attributes["baked"]).data.foreach_get("color", found)
    return found.reshape(-1, 4)


def value(pixels: npt.NDArray[np.uint8]) -> Floats:
    """Each pixel's HSV value, 0..1."""
    return pixels[..., :3].max(axis=-1).astype(np.float64) / 255.0


class PolishMaterialTest(unittest.TestCase):
    @override
    def setUp(self) -> None:
        _ = bpy.ops.wm.read_factory_settings(use_empty=True)

    def test_registry(self) -> None:
        """The four material operators, each in the MATERIAL domain, bounded as the plan gives them."""
        for name in MATERIAL:
            with self.subTest(operator=name):
                self.assertEqual(polish.OPERATORS[name].domain, "MATERIAL")
        bounds = {(name, param.name): (param.low, param.high) for name in MATERIAL
                  for param in polish.OPERATORS[name].params}
        self.assertEqual(bounds[("edge_wear", "amount")], (0.0, 1.0))
        self.assertEqual(bounds[("edge_wear", "width")], (0.05, 0.5))
        self.assertEqual(bounds[("shadow_tint_from_ao", "strength")], (0.0, 1.0))
        for channel in ("tint_r", "tint_g", "tint_b"):
            self.assertEqual(bounds[("shadow_tint_from_ao", channel)], (0.0, 1.0))
        self.assertEqual(bounds[("roughness_breakup", "amount")], (0.0, 0.5))
        self.assertEqual(bounds[("roughness_breakup", "scale")], (0.01, 0.5))
        self.assertEqual(bounds[("top_down_gradient", "top")], (0.7, 1.3))
        self.assertEqual(bounds[("top_down_gradient", "bottom")], (0.7, 1.3))
        self.assertEqual(bounds[("top_down_gradient", "falloff")], (0.1, 1.0))

    def test_edge_wear_toon_and_principled(self) -> None:
        """
        Edge wear on a toon lid brightens the TOON view's edge pixels by at least 0.05 in value
        (darkening none, and only where the lid curves out); on a Principled lid the base colour
        Cycles shades changes only where ``mask_curvature`` is over 0.5.
        """
        box = lidded_box()
        mesh_of(box).shade_smooth()
        _ = toon.setup(box, base_color=(0.5, 0.5, 0.5, 1.0))
        before = snapshot.view_pixels([box], "three_quarter", "TOON", size=160)
        result = polish.apply(box, "edge_wear", "lid", amount=0.8, width=0.3)
        self.assertEqual(result["params"], {"amount": 0.8, "width": 0.3})
        box = bpy.data.objects["Box"]
        after = snapshot.view_pixels([box], "three_quarter", "TOON", size=160)
        change = value(after) - value(before)
        self.assertGreaterEqual(float(change.max()), 0.05)
        self.assertGreaterEqual(float(change.min()), -1.5 / 255.0)
        buffer = snapshot.gbuffer([box], "three_quarter", size=160, attributes=["mask_curvature"])
        curvature = buffer.attribute(0, "mask_curvature")
        assert curvature is not None
        brighter = change > 2.5 / 255.0
        self.assertGreater(int(brighter.sum()), 20)
        self.assertGreater(float(np.nanmin(np.where(brighter, curvature, np.nan))), 0.5)

        plain = lidded_box("Plain")
        material = principled(plain, (0.4, 0.4, 0.4, 1.0))
        twin = lidded_box("Twin")  # shares the material, never polished
        mesh_of(twin).materials.append(material)
        unpolished = baked_base_colour(twin)[:, :3]  # Cycles' diffuse colour of a 0.4 base (a little under it)
        _ = polish.apply(plain, "edge_wear", "lid", amount=0.8, width=0.3)
        plain = bpy.data.objects["Plain"]
        baked = baked_base_colour(plain)[:, :3]
        convex = point_values(plain, "mask_curvature")[corner_verts(mesh_of(plain))] > 0.5
        np.testing.assert_allclose(baked[~convex], unpolished[~convex], atol=2e-3)
        self.assertGreaterEqual(float((baked - unpolished)[convex].max()), 0.05)
        np.testing.assert_allclose(baked_base_colour(bpy.data.objects["Twin"])[:, :3], unpolished, atol=2e-3)

    def test_shared_material_tints_each_object(self) -> None:
        """
        Two objects sharing one Principled material, each given its own AO tint, are each shaded
        with their own: the tint is read from the object, not one node of the material (D36). A
        material polished before, with a fixed tint colour node, takes the object's tint too, and
        each object using it gets the tint its record holds.
        """
        red, blue = lidded_box("Red", recess=0.2), lidded_box("Blue", recess=0.2)
        material = principled(red, (0.8, 0.8, 0.8, 1.0))
        mesh_of(blue).materials.append(material)
        _ = polish.apply(red, "shadow_tint_from_ao", "lid", strength=1.0, tint_r=1.0, tint_g=0.0, tint_b=0.0)
        _ = polish.apply(bpy.data.objects["Blue"], "shadow_tint_from_ao", "lid", strength=1.0, tint_r=0.0,
                         tint_g=0.0, tint_b=1.0)

        def check() -> None:
            for name, more, less in (("Red", 0, 2), ("Blue", 2, 0)):
                obj = bpy.data.objects[name]
                tinted = polish_mask(obj)[:, 1] > 0.1
                self.assertTrue(tinted.any(), name)
                baked = baked_base_colour(obj)[tinted]
                self.assertGreater(float((baked[:, more] - baked[:, less]).min()), 0.05, name)

        check()
        tree = bpy.data.materials["RedMaterial"].node_tree
        assert tree is not None
        nodes = len(tree.nodes)
        tint = tree.nodes["agent_polish Principled BSDF tint"]
        self.assertEqual(tint.bl_idname, "ShaderNodeAttribute")
        old = tree.nodes.new("ShaderNodeRGB")  # as polish made it before: one colour for every object
        cast(Any, old.outputs[0]).default_value = (0.0, 1.0, 0.0, 1.0)
        for link in list(cast(Any, tint.outputs[0]).links):
            _ = tree.links.new(old.outputs[0], link.to_socket)
        tree.nodes.remove(tint)
        old.name = old.label = "agent_polish Principled BSDF tint"
        del bpy.data.objects["Blue"]["agent_polish_tint"]  # Blue polished before the tint was the object's
        _ = polish.apply(bpy.data.objects["Red"], "edge_wear", "lid", amount=0.1)
        tree = bpy.data.materials["RedMaterial"].node_tree
        assert tree is not None
        self.assertEqual(len(tree.nodes), nodes)
        self.assertEqual(tree.nodes["agent_polish Principled BSDF tint"].bl_idname, "ShaderNodeAttribute")
        check()

    def test_refuses_what_nothing_shows(self) -> None:
        """
        A material operator on an object with no toon material and no Principled BSDF (no
        material at all, or one that only emits) is refused by name, changing nothing: nothing
        would show its polish (D37).
        """
        bare = lidded_box("Bare")
        glow = bpy.data.materials.new("Glow")
        tree = glow.node_tree
        assert tree is not None
        tree.nodes.remove(tree.nodes["Principled BSDF"])
        emit = tree.nodes.new("ShaderNodeEmission")
        _ = tree.links.new(emit.outputs[0], tree.nodes["Material Output"].inputs["Surface"])
        for material in (None, "Glow"):
            with self.subTest(material=material):
                if material is not None:  # by name: the refusal restored the file
                    mesh_of(bpy.data.objects["Bare"]).materials.append(bpy.data.materials[material])
                with self.assertRaisesRegex(ValueError, "Bare.*Principled"):
                    _ = polish.apply(bpy.data.objects["Bare"], "edge_wear", "lid", amount=0.5)
                bare = bpy.data.objects["Bare"]
                self.assertIsNone(mesh_of(bare).attributes.get(polish.MASK_ATTRIBUTE))
                self.assertIsNone(mesh_of(bare).attributes.get("mask_ao"))
                self.assertNotIn(polish.RECORD_KEY, bare.keys())

    def test_linked_duplicates_recorded(self) -> None:
        """A polish on a mesh other objects use too is recorded on each of them, its tint
        included: they show its nodes, so their record says what they show (D37)."""
        box = lidded_box("Original")
        _ = principled(box, (0.5, 0.5, 0.5, 1.0))
        twin = box.copy()
        assert twin is not None
        scene = bpy.context.scene
        assert scene is not None
        scene.collection.objects.link(twin)
        twin_name = twin.name
        params = {"strength": 0.7, "tint_r": 0.2, "tint_g": 0.3, "tint_b": 0.4}
        _ = polish.apply(box, "shadow_tint_from_ao", "lid", **params)
        for name in ("Original", twin_name):
            with self.subTest(name=name):
                record = json.loads(str(bpy.data.objects[name][polish.RECORD_KEY]))
                self.assertEqual(record["parts"]["lid"]["shadow_tint_from_ao"], params)
                self.assertEqual(record["tint"], [0.2, 0.3, 0.4])

    def test_long_bsdf_name_polished_once(self) -> None:
        """A Principled BSDF whose name leaves no room in Blender's 63 bytes for the polish nodes'
        suffixes gets its polish nodes once, however many operators run (D38)."""
        box = lidded_box()
        material = principled(box, (0.5, 0.5, 0.5, 1.0))
        tree = material.node_tree
        assert tree is not None
        cast(Any, tree.nodes["Principled BSDF"]).name = "P" * 60
        _ = polish.apply(box, "edge_wear", "lid", amount=0.5)
        tree = bpy.data.materials["BoxMaterial"].node_tree
        assert tree is not None
        nodes = len(tree.nodes)
        self.assertGreater(nodes, 2)
        for op in ("shadow_tint_from_ao", "roughness_breakup", "edge_wear"):
            _ = polish.apply(bpy.data.objects["Box"], op, "lid")
        tree = bpy.data.materials["BoxMaterial"].node_tree
        assert tree is not None
        self.assertEqual(len(tree.nodes), nodes)

    def test_polish_node_names_whole_and_unique(self) -> None:
        """Every polish node keeps the name it is given, whole: no two share one (Blender would add
        ``.001``) and none passes Blender's 63 bytes (it would be cut), whatever the BSDF's name. A
        material polished before the names were checked this way is found again, not polished twice."""
        suffixes = ("mask", "gradient", "split", "wear", "tint", "ao colour", "ao", "value", "graded", "breakup")
        for length in (15, 44, 60):  # the default name's; room for "tint" but not "ao colour"; room for neither
            with self.subTest(length=length):
                _ = bpy.ops.wm.read_factory_settings(use_empty=True)
                box = lidded_box()
                material = principled(box, (0.5, 0.5, 0.5, 1.0))
                tree = material.node_tree
                assert tree is not None
                cast(Any, tree.nodes["Principled BSDF"]).name = "P" * length
                _ = polish.apply(box, "edge_wear", "lid", amount=0.5)
                made = [node for node in tree.nodes if node.label.startswith("agent_polish")]
                self.assertEqual(len(made), len(suffixes))
                for node in made:
                    self.assertEqual(node.name, node.label)
                    self.assertTrue(any(node.name.endswith(f" {suffix}") for suffix in suffixes), node.name)
                self.assertEqual({s for node in made for s in suffixes if node.name.endswith(f" {s}")}, set(suffixes))
        _ = bpy.ops.wm.read_factory_settings(use_empty=True)
        box = lidded_box()
        material = principled(box, (0.5, 0.5, 0.5, 1.0))
        tree = material.node_tree
        assert tree is not None
        bsdf = tree.nodes["Principled BSDF"]
        bsdf.name = "P" * 44
        insert = polish_material._insert  # pyright: ignore[reportPrivateUsage]  (a polish as an older build made it)
        insert(tree, bsdf, f"agent_polish {bsdf.name}")
        nodes = len(tree.nodes)
        _ = polish.apply(box, "edge_wear", "lid", amount=0.5)
        self.assertEqual(len(tree.nodes), nodes)

    def test_masks_baked_when_missing(self) -> None:
        """A material operator on a mesh without masks bakes them first (``bake_masks``)."""
        box = lidded_box()
        _ = principled(box, (0.5, 0.5, 0.5, 1.0))
        self.assertIsNone(mesh_of(box).attributes.get("mask_curvature"))
        _ = polish.apply(box, "shadow_tint_from_ao", "lid", strength=0.6)
        box = bpy.data.objects["Box"]
        for name in ("mask_curvature", "mask_cavity", "mask_ao"):
            self.assertIsNotNone(mesh_of(box).attributes.get(name), name)

    def test_material_op_part_only(self) -> None:
        """
        Each material operator writes the polish mask on the lid's corners only (the box's keep
        no effect), changes no geometry, and records its parameters in ``agent_polish``.
        """
        expected = {"edge_wear": (0, {"amount": 0.7, "width": 0.4}),
                    "shadow_tint_from_ao": (1, {"strength": 0.9, "tint_r": 0.3, "tint_g": 0.2, "tint_b": 0.6}),
                    "roughness_breakup": (2, {"amount": 0.4, "scale": 0.1}),
                    "top_down_gradient": (3, {"top": 1.25, "bottom": 0.75, "falloff": 0.5})}
        for op, (channel, params) in expected.items():
            with self.subTest(op=op):
                _ = bpy.ops.wm.read_factory_settings(use_empty=True)
                box = lidded_box(recess=0.2)
                _ = principled(box, (0.5, 0.5, 0.5, 1.0))
                co_before = np.zeros(len(mesh_of(box).vertices) * 3)
                mesh_of(box).vertices.foreach_get("co", co_before)
                _ = polish.apply(box, op, "lid", **params)
                box = bpy.data.objects["Box"]
                mask = polish_mask(box)
                lid = corner_parts(box, "lid")
                np.testing.assert_allclose(mask[~lid], np.tile(NO_EFFECT, (int((~lid).sum()), 1)), atol=1e-6)
                self.assertGreater(float(np.abs(mask[lid, channel] - NO_EFFECT[channel]).max()), 0.05)
                others = [k for k in range(4) if k != channel]
                np.testing.assert_allclose(mask[lid][:, others], np.tile(np.array(NO_EFFECT)[others], (int(lid.sum()), 1)),
                                           atol=1e-6)
                co_after = np.zeros(len(mesh_of(box).vertices) * 3)
                mesh_of(box).vertices.foreach_get("co", co_after)
                np.testing.assert_array_equal(co_after, co_before)
                record = json.loads(str(box[polish.RECORD_KEY]))
                self.assertEqual(record["parts"]["lid"][op], params)

    def test_gradient_runs_bottom_to_top(self) -> None:
        """top_down_gradient's value multiplier runs from ``bottom`` at the part's lowest corners to ``top`` at its highest."""
        box = lidded_box()
        _ = principled(box, (0.5, 0.5, 0.5, 1.0))
        _ = polish.apply(box, "top_down_gradient", "box", top=1.2, bottom=0.8, falloff=1.0)
        box = bpy.data.objects["Box"]
        mesh = mesh_of(box)
        co = np.zeros(len(mesh.vertices) * 3)
        mesh.vertices.foreach_get("co", co)
        z = co.reshape(-1, 3)[corner_verts(mesh), 2]
        ours = corner_parts(box, "box")
        multiplier = 1.0 + polish_mask(box)[:, 3]
        np.testing.assert_allclose(multiplier[ours & (z < -0.49)], 0.8, atol=2e-3)
        self.assertGreater(float(multiplier[ours & (z > 0.2)].min()), 1.0)

    def test_contract_has_polish(self) -> None:
        """
        ``toon.contract`` gains the polish scalars (no effect until an operator runs) and the
        record; ``export_asset(toon=True)`` writes ``T_<name>_PM`` and names it ``PolishMask``.
        """
        box = lidded_box("Crate", recess=0.2)
        _ = toon.setup(box, base_color=(0.6, 0.5, 0.4, 1.0))
        plain = toon.contract(box)
        self.assertLessEqual(SCALARS, set(plain["scalars"]))
        self.assertEqual({k: plain["scalars"][k] for k in SCALARS},
                         {"EdgeWear": 0.0, "AOTint": 0.0, "RoughBreakup": 0.0, "GradientTop": 1.0, "GradientBottom": 1.0})
        self.assertEqual(plain["vectors"]["AOTintColor"], [1.0, 1.0, 1.0, 1.0])
        self.assertNotIn("polish", plain)
        _ = polish.apply(box, "edge_wear", "box", amount=0.5)
        _ = polish.apply(bpy.data.objects["Crate"], "shadow_tint_from_ao", "lid", strength=0.8, tint_r=0.5, tint_g=0.4,
                         tint_b=0.7)
        box = bpy.data.objects["Crate"]
        contract = toon.contract(box)
        self.assertEqual({k: contract["scalars"][k] for k in SCALARS},
                         {"EdgeWear": 1.0, "AOTint": 1.0, "RoughBreakup": 0.0, "GradientTop": 1.0, "GradientBottom": 1.0})
        np.testing.assert_allclose(contract["vectors"]["AOTintColor"], (0.5, 0.4, 0.7, 1.0))
        self.assertEqual(contract["polish"]["parts"]["box"]["edge_wear"]["amount"], 0.5)
        self.assertEqual(json.loads(json.dumps(contract)), contract)

        folder = Path(tempfile.mkdtemp(prefix="agent_polish_material_test_"))
        self.addCleanup(shutil.rmtree, folder, True)
        base = bpy.data.images.new("crate_bc", 8, 8, alpha=True)
        base.pixels.foreach_set(np.tile(np.array((0.6, 0.5, 0.4, 1.0), dtype=np.float32), 64).tolist())
        base.filepath_raw = str(folder / "crate_bc.png")
        base.file_format = 'PNG'
        base.save()
        out = folder / "ue"
        manifest = export.export_asset([box], target="UE5", out_dir=str(out), name="Crate",
                                       textures={"base_color": str(folder / "crate_bc.png")}, toon=True, lods=False)
        written = json.loads((out / "Crate.toon.json").read_text())
        self.assertEqual(written["textures"]["PolishMask"]["srgb"], False)
        self.assertTrue(written["textures"]["PolishMask"]["file"].startswith("T_Crate_PM"))
        self.assertTrue((out / written["textures"]["PolishMask"]["file"]).is_file())
        self.assertEqual(written["scalars"]["EdgeWear"], 1.0)
        pm = bpy.data.images.load(str(out / written["textures"]["PolishMask"]["file"]))
        size = np.zeros(2, dtype=np.int32)
        pm.size.foreach_get(size)
        pixels = np.zeros(int(size[0]) * int(size[1]) * 4, dtype=np.float32)
        pm.pixels.foreach_get(pixels)
        pixels = pixels.reshape(-1, 4)
        self.assertGreater(float(pixels[:, 0].max()), 0.2)  # the box's worn edges
        self.assertGreater(float(pixels[:, 1].max()), 0.05)  # the AO tint in the lid's hollow
        report = export.verify(manifest["manifest_path"])
        self.assertTrue(report["ok"], report["failed"])

    def test_export_refuses_uvs_that_cannot_carry_polish(self) -> None:
        """A worn lid whose UVs overlap the box's (every face on the whole square), one of whose
        faces has no UV area, or with no UV map at all: the export refuses, naming the object and
        the polish, as Unreal would show the wear elsewhere or nowhere."""
        cases: tuple[tuple[str, Callable[[bpy.types.Object], None] | None], ...] = (
            ("Overlap", overlapping), ("Flat", flattened), ("Bare", None))
        for name, spoil in cases:
            with self.subTest(case=name):
                box = lidded_box(name)
                _ = toon.setup(box, base_color=(0.6, 0.5, 0.4, 1.0))
                _ = polish.apply(box, "edge_wear", "lid", amount=0.6)
                box = bpy.data.objects[name]
                if spoil is None:
                    mesh_of(box).uv_layers.remove(mesh_of(box).uv_layers[0])
                else:
                    spoil(box)
                with self.assertRaises(ValueError) as caught:
                    _ = export_toon(self, box)
                self.assertIn(repr(name), str(caught.exception))
                if spoil is not None:  # without a UV map every toon export is refused (its outline normals need one)
                    self.assertIn("polish", str(caught.exception))

    def test_export_allows_overlap_without_polish(self) -> None:
        """The box's faces stacked on one square away from the worn lid's: only unpolished faces
        overlap, so the export writes the PolishMask with the lid's wear."""
        box = lidded_box("Stacked")
        _ = toon.setup(box, base_color=(0.6, 0.5, 0.4, 1.0))
        _ = polish.apply(box, "edge_wear", "lid", amount=0.6)
        box = bpy.data.objects["Stacked"]
        face_uvs(box, "lid", left_half)
        face_uvs(box, "box", stacked)
        pixels = polish_pixels(export_toon(self, box), "Stacked")
        self.assertGreater(float(pixels[:, 0].max()), 0.2)

    def test_gradient_floor_keeps_texel_alpha(self) -> None:
        """A box graded at the bounds (bottom 0.7) and worn: its flat bottom's texels hold alpha
        above 0, since Unreal's PNG import refills the colour of fully transparent pixels and
        would lose the wear there."""
        box = lidded_box("Graded")
        _ = toon.setup(box, base_color=(0.6, 0.5, 0.4, 1.0))
        _ = polish.apply(box, "top_down_gradient", "box", top=1.3, bottom=0.7)
        _ = polish.apply(bpy.data.objects["Graded"], "edge_wear", "box", amount=0.6)
        pixels = polish_pixels(export_toon(self, bpy.data.objects["Graded"]), "Graded")
        self.assertGreaterEqual(float(pixels[:, 3].min()), 0.5 / 255.0)

    def test_material_param_bounds(self) -> None:
        """Out-of-bounds and unknown parameters are refused by name, changing nothing."""
        box = lidded_box()
        for op, params, name in (("edge_wear", {"amount": 1.5}, "amount"), ("edge_wear", {"width": 0.01}, "width"),
                                 ("shadow_tint_from_ao", {"tint_g": -0.1}, "tint_g"),
                                 ("roughness_breakup", {"amount": 0.6}, "amount"),
                                 ("top_down_gradient", {"top": 1.4}, "top"),
                                 ("top_down_gradient", {"shade": 1.0}, "shade")):
            with self.subTest(op=op, name=name), self.assertRaisesRegex(ValueError, name):
                _ = polish.apply(box, op, "lid", **params)
            box = bpy.data.objects["Box"]
        self.assertIsNone(mesh_of(box).attributes.get(polish.MASK_ATTRIBUTE))
        self.assertNotIn(polish.RECORD_KEY, box.keys())


if __name__ == "__main__":
    import sys

    sys.argv = [__file__] + (sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    unittest.main()
