# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false
# setUp fills the per-test folders, as unittest has it, not __init__.
# pyright: reportUninitializedInstanceVariable=false

"""Part regeneration (agent.regen): the cropped concept a paid image-to-3D call is given, and
integrating its result into the mesh in place of the part. No service is called: a local mesh
stands in for the generation."""

import itertools
import math
import tempfile
import time
import tracemalloc
import unittest
from pathlib import Path
from typing import Any, cast, override
from unittest import mock

import bmesh
import bpy
import numpy as np
import numpy.typing as npt
from agent import checkpoint, image, parts, reference, regen, snapshot, uv
from agent.ingest._colors import base_color

Floats = npt.NDArray[np.float64]

_RADIUS = 0.1
_TEXTURE = 512


def head(cone: float = 35.0) -> bpy.types.Object:
    """
    A UV-sphere head (radius 0.1) with part ``eye_L``, the faces within ``cone`` degrees of -Y
    (facing the front camera), and part ``head``, the rest; textured by a 512 px skin image.
    """
    mesh = bpy.data.meshes.new("Head")
    bm = bmesh.new()
    try:
        _ = bm.loops.layers.uv.new("UVMap")
        _ = bmesh.ops.create_uvsphere(bm, u_segments=48, v_segments=24, radius=_RADIUS, calc_uvs=True)
        bm.to_mesh(mesh)
    finally:
        bm.free()
    obj = bpy.data.objects.new("Head", mesh)
    cast(bpy.types.Scene, bpy.context.scene).collection.objects.link(obj)
    centres = np.zeros(len(mesh.polygons) * 3)
    mesh.polygons.foreach_get("center", centres)
    centres = centres.reshape(-1, 3)
    facing = -centres[:, 1] / np.linalg.norm(centres, axis=1) > math.cos(math.radians(cone))
    _ = parts.stamp(obj, "head")
    _ = parts.stamp(obj, "eye_L", np.flatnonzero(facing))
    skin = bpy.data.images.new("Skin", _TEXTURE, _TEXTURE)
    skin.pixels.foreach_set(cast(Any, np.tile(np.array([0.9, 0.7, 0.6, 1.0], dtype=np.float32), _TEXTURE * _TEXTURE)))
    material = bpy.data.materials.new("SkinMaterial")
    material.use_nodes = True
    tree = material.node_tree
    assert tree is not None
    texture = cast(bpy.types.ShaderNodeTexImage, tree.nodes.new("ShaderNodeTexImage"))
    texture.image = skin
    inputs, outputs = tree.nodes["Principled BSDF"].inputs, texture.outputs
    assert inputs is not None and outputs is not None
    _ = tree.links.new(outputs["Color"], inputs["Base Color"])
    mesh.materials.append(material)
    return obj


def noisy_sphere(path: Path, *, fin: bool = False) -> None:
    """
    An icosphere of radius 3 cm, its vertices pushed up to 1 mm along their normals, blue, far
    from the head, as OBJ. With ``fin``, a triangle stands 1 cm out of one of its edges on its
    own copies of the edge's vertices, as a generated mesh's touching surfaces do: the weld on
    import gives that edge three faces.
    """
    mesh = bpy.data.meshes.new("Regenerated")
    bm = bmesh.new()
    try:
        _ = bmesh.ops.create_icosphere(bm, subdivisions=3, radius=0.03)
        rng = np.random.default_rng(7)
        for vert in bm.verts:
            vert.co += vert.co.normalized() * float(rng.uniform(-0.001, 0.001))
        if fin:
            bm.edges.ensure_lookup_table()
            start, end = (vert.co.copy() for vert in bm.edges[0].verts)
            middle = (start + end) / 2.0
            _ = bm.faces.new([bm.verts.new(start), bm.verts.new(end), bm.verts.new(middle + middle.normalized() * 0.01)])
        bm.to_mesh(mesh)
    finally:
        bm.free()
    material = bpy.data.materials.new("Iris")
    material.use_nodes = True
    tree = material.node_tree
    assert tree is not None
    inputs = tree.nodes["Principled BSDF"].inputs
    assert inputs is not None
    cast(Any, inputs["Base Color"]).default_value = (0.1, 0.3, 0.9, 1.0)
    mesh.materials.append(material)
    obj = bpy.data.objects.new("Regenerated", mesh)
    obj.location = (0.4, 0.3, -0.2)
    scene = cast(bpy.types.Scene, bpy.context.scene)
    scene.collection.objects.link(obj)
    for other in scene.objects:
        other.select_set(other == obj)
    _ = bpy.ops.wm.obj_export(filepath=str(path), export_selected_objects=True, export_materials=True)
    bpy.data.objects.remove(obj)
    bpy.data.meshes.remove(mesh)
    bpy.data.materials.remove(material)


def faces_data(obj: bpy.types.Object, part: str) -> bytes:
    """The corner positions and UVs of every face not in ``part``, in face order, as bytes."""
    mesh = cast(bpy.types.Mesh, obj.data)
    keep = ~parts.mask(obj, part) if part in parts.names(obj).values() else np.ones(len(mesh.polygons), np.bool_)
    co = np.zeros(len(mesh.vertices) * 3, dtype=np.float32)
    mesh.vertices.foreach_get("co", co)
    corner_verts = np.zeros(len(mesh.loops), dtype=np.int32)
    mesh.loops.foreach_get("vertex_index", corner_verts)
    uvs = np.zeros(len(mesh.loops) * 2, dtype=np.float32)
    layer = mesh.uv_layers.active
    assert layer is not None
    layer.uv.foreach_get("vector", uvs)
    starts = np.zeros(len(mesh.polygons), dtype=np.int32)
    counts = np.zeros(len(mesh.polygons), dtype=np.int32)
    mesh.polygons.foreach_get("loop_start", starts)
    mesh.polygons.foreach_get("loop_total", counts)
    chunks: list[bytes] = []
    for face in np.flatnonzero(keep):
        corners = np.arange(int(starts[face]), int(starts[face] + counts[face]))
        chunks.append(co.reshape(-1, 3)[corner_verts[corners]].tobytes())
        chunks.append(uvs.reshape(-1, 2)[corners].tobytes())
    return b"".join(chunks)


def part_density(obj: bpy.types.Object, part: str) -> tuple[float, int]:
    """``part``'s texel density measured on the mesh: px per metre at its material's image size, and that size."""
    mesh = cast(bpy.types.Mesh, obj.data)
    faces = parts.faces_of(obj, part)
    slots = np.zeros(len(mesh.polygons), dtype=np.int32)
    mesh.polygons.foreach_get("material_index", slots)
    used = np.unique(slots[faces])
    assert len(used) == 1, used
    found = base_color(cast(bpy.types.Material, mesh.materials[int(used[0])]))
    assert found.image is not None
    dimensions = np.zeros(2, dtype=np.int32)
    found.image.size.foreach_get(dimensions)
    size = int(dimensions[0])
    layer = mesh.uv_layers.active
    assert layer is not None
    uvs = np.zeros(len(mesh.loops) * 2)
    layer.uv.foreach_get("vector", uvs)
    uvs = uvs.reshape(-1, 2)
    areas = np.zeros(len(mesh.polygons))
    mesh.polygons.foreach_get("area", areas)
    starts = np.zeros(len(mesh.polygons), dtype=np.int64)
    counts = np.zeros(len(mesh.polygons), dtype=np.int64)
    mesh.polygons.foreach_get("loop_start", starts)
    mesh.polygons.foreach_get("loop_total", counts)
    uv_area = 0.0
    for face in faces.tolist():
        corners = uvs[starts[face]:starts[face] + counts[face]]
        ahead = np.roll(corners, -1, axis=0)
        uv_area += abs(float((corners[:, 0] * ahead[:, 1] - ahead[:, 0] * corners[:, 1]).sum())) / 2
    return math.sqrt(uv_area / float(areas[faces].sum())) * size, size


def corners(mesh: bpy.types.Mesh) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64], Floats]:
    """Each corner's face and vertex, and every vertex's position."""
    starts = np.zeros(len(mesh.polygons), dtype=np.int64)
    counts = np.zeros(len(mesh.polygons), dtype=np.int64)
    mesh.polygons.foreach_get("loop_start", starts)
    mesh.polygons.foreach_get("loop_total", counts)
    face_of = np.zeros(len(mesh.loops), dtype=np.int64)
    for face, (start, count) in enumerate(zip(starts.tolist(), counts.tolist(), strict=True)):
        face_of[start:start + count] = face
    vertex_of = np.zeros(len(mesh.loops), dtype=np.int64)
    mesh.loops.foreach_get("vertex_index", vertex_of)
    co = np.zeros(len(mesh.vertices) * 3)
    mesh.vertices.foreach_get("co", co)
    return face_of, vertex_of, co.reshape(-1, 3)


def rest_shading(obj: bpy.types.Object, part: str) -> dict[tuple[float, ...], Floats]:
    """The shading normal of each corner of every face not in ``part``, keyed by the face's corner positions."""
    mesh = cast(bpy.types.Mesh, obj.data)
    face_of, vertex_of, co = corners(mesh)
    normals = np.zeros(len(mesh.loops) * 3)
    mesh.corner_normals.foreach_get("vector", normals)
    normals = normals.reshape(-1, 3)
    keep = ~parts.mask(obj, part)
    shading: dict[tuple[float, ...], Floats] = {}
    for face in np.flatnonzero(keep).tolist():
        mine = np.flatnonzero(face_of == face)
        shading[tuple(np.round(co[vertex_of[mine]], 6).ravel().tolist())] = normals[mine]
    return shading


def opening_points(obj: bpy.types.Object, part: str) -> Floats:
    """The positions of the vertices ``part`` shares with the rest of the mesh."""
    mesh = cast(bpy.types.Mesh, obj.data)
    face_of, vertex_of, co = corners(mesh)
    inside = parts.mask(obj, part)[face_of]
    shared = np.intersect1d(vertex_of[inside], vertex_of[~inside])
    return co[shared]


def without_faces(obj: bpy.types.Object, part: str) -> None:
    """Delete ``part``'s faces, leaving it named in ``obj``'s part table (as a deletion in Edit mode does)."""
    mesh = cast(bpy.types.Mesh, obj.data)
    doomed = set(parts.faces_of(obj, part).tolist())
    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        bm.faces.ensure_lookup_table()
        _ = bmesh.ops.delete(bm, geom=[bm.faces[i] for i in sorted(doomed)], context='FACES')
        bm.to_mesh(mesh)
    finally:
        bm.free()
    assert part in parts.names(obj).values()



def scanned(cost: npt.NDArray[np.float64]) -> list[int]:
    """The pairing regen._monotone made before it was vectorised (gap list 6's debt, Task 183): a
    reference for which of equal-cost paths it picks."""
    rows, columns = cost.shape
    best = np.full((rows, columns), np.inf)
    came = np.zeros((rows, columns), dtype=np.int64)
    best[0, 0] = cost[0, 0]
    for i in range(1, rows):
        before = best[i - 1]
        lowest = np.minimum.accumulate(before)
        where = np.zeros(columns, dtype=np.int64)
        running = 0
        for j in range(columns):
            if before[j] < before[running]:
                running = j
            where[j] = running
        best[i, 1:] = cost[i, 1:] + lowest[:-1]
        came[i, 1:] = where[:-1]
    pick = [int(np.argmin(best[rows - 1]))]
    for i in range(rows - 1, 0, -1):
        pick.append(int(came[i, pick[-1]]))
    return pick[::-1]

class RegenRequest(unittest.TestCase):
    folder: Path

    @override
    def setUp(self) -> None:
        _ = bpy.ops.wm.read_factory_settings(use_empty=True)
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def concept(self, obj: bpy.types.Object) -> tuple[Path, list[float], float]:
        """
        A concept of the head drawn from its own front render: the figure grey, the eye red, on
        white, scaled 2x and moved 60 px right and 40 px down. Also the eye's box on it
        ([x0, y0, x1, y1], top row first) and the figure's height in pixels.
        """
        size = 512
        buffer = snapshot.gbuffer([obj], "front", size=size, attributes=(parts.PART_ATTRIBUTE,))
        ids = buffer.attribute(0, parts.PART_ATTRIBUTE)
        assert ids is not None
        eye_id = next(pid for pid, name in parts.names(obj).items() if name == "eye_L")
        figure = (buffer.tri >= 0)[::-1]
        eye = (np.nan_to_num(ids, nan=-1.0) == eye_id)[::-1]
        drawn = np.ones((size, size, 4), dtype=np.float32)
        drawn[figure, :3] = 0.6
        drawn[eye, :3] = (0.9, 0.1, 0.1)
        canvas = np.ones((2 * size + 100, 2 * size + 120, 4), dtype=np.float32)
        canvas[40:40 + 2 * size, 60:60 + 2 * size] = np.repeat(np.repeat(drawn, 2, axis=0), 2, axis=1)
        path = self.folder / "concept.png"
        _ = image.write(path, canvas, origin="TOP")
        rows, columns = np.nonzero(eye)
        box = [2.0 * float(columns.min()) + 60, 2.0 * float(rows.min()) + 40, 2.0 * float(columns.max() + 1) + 60,
               2.0 * float(rows.max() + 1) + 40]
        tall = np.nonzero(figure)[0]
        return path, box, 2.0 * float(tall.max() + 1 - tall.min())

    def test_request_crop(self) -> None:
        obj = head()
        path, box, height = self.concept(obj)
        out = self.folder / "eye_crop.png"
        result = regen.request([obj], "eye_L", str(path), margin=0.12, out=str(out))
        self.assertEqual((result["part"], result["tier"], result["crop"]), ("eye_L", 1, str(out)))
        # The box is the eye's on the concept, to the alignment's precision (256 rows of the figure).
        for got, wanted in zip(result["bbox"], box, strict=True):
            self.assertAlmostEqual(got, wanted, delta=2.0 * height / 256 + 2.0)
        crop = image.read(out, origin="TOP")
        self.assertEqual(crop.shape[0], crop.shape[1])
        self.assertGreaterEqual(crop.shape[0], 1024)
        self.assertTrue(result["framing"]["ok"], result["framing"])
        opaque = crop[..., 3] > 0.5
        self.assertGreater(int(opaque.sum()), 0)
        # The eye alone, keyed out of the concept: red, nothing grey or white.
        self.assertGreater(float(crop[opaque, 0].mean()), 0.8)
        self.assertLess(float(crop[opaque, 1].mean()), 0.25)
        # With the margin on every side: the eye's larger side is 1 / (1 + 2 x 0.12) of the crop's.
        self.assertAlmostEqual(result["framing"]["subject_share"], 1.0 / 1.24, delta=0.06)
        rows, columns = np.nonzero(opaque)
        side = crop.shape[0]
        for gap in (rows.min(), columns.min(), side - 1 - rows.max(), side - 1 - columns.max()):
            self.assertGreater(gap / side, 0.05)

    def test_request_default_crop_and_refusals(self) -> None:
        obj = head()
        path, _box, _height = self.concept(obj)
        result = regen.request(obj, "eye_L", path)
        crop = Path(result["crop"])
        self.assertTrue(crop.is_file())
        self.assertEqual(crop.suffix, ".png")
        cases: list[tuple[dict[str, Any], type[Exception], str]] = [
            ({"part": "eye_R"}, ValueError, "part"),
            ({"part": 3}, TypeError, "part"),
            ({"margin": -0.1}, ValueError, "margin"),
            ({"margin": "x"}, TypeError, "margin"),
            ({"view": "under"}, ValueError, "view"),
            ({"out": str(self.folder / "crop.jpg")}, ValueError, "out"),
            ({"concept": str(self.folder / "missing.png")}, ValueError, "missing.png"),
        ]
        for change, error, pattern in cases:
            arguments: dict[str, Any] = {"part": "eye_L", "concept": str(path), **change}
            part, concept = arguments.pop("part"), arguments.pop("concept")
            with self.subTest(change=change), self.assertRaisesRegex(error, pattern):
                _ = regen.request(obj, part, concept, **arguments)

    def test_request_refuses_parts_integrate_cannot_take(self) -> None:
        """Any part of a hero's own mesh, or a part meeting the rest along two loops, is refused
        before a crop is made: no paid call is spent on what integrate refuses (Phase C review)."""
        obj = head()
        path, _box, _height = self.concept(obj)
        obj["agent_hero"] = {"topology": "stand-in"}
        out = self.folder / "eye.png"
        with self.assertRaisesRegex(ValueError, "agent_hero"):
            _ = regen.request(obj, "eye_L", path, out=str(out))
        del obj["agent_hero"]
        mesh = cast(bpy.types.Mesh, obj.data)
        centres = np.zeros(len(mesh.polygons) * 3)
        mesh.polygons.foreach_get("center", centres)
        _ = parts.stamp(obj, "band", np.flatnonzero(np.abs(centres.reshape(-1, 3)[:, 2]) < 0.02))
        with self.assertRaisesRegex(ValueError, "2 loops"):
            _ = regen.request(obj, "band", path, out=str(out))
        self.assertFalse(out.exists())

    def test_request_draws_objects_without_parts(self) -> None:
        """An asset with a curve among its drawn objects (a ribbon, hair curves) is cropped: an object
        that cannot hold parts shows none (Phase C final M2)."""
        obj = head()
        path, _box, _height = self.concept(obj)
        data = bpy.data.curves.new("Ribbon", 'CURVE')
        data.dimensions = '3D'
        data.bevel_depth = 0.005
        spline = data.splines.new('POLY')
        spline.points.add(1)
        spline.points[0].co = (0.08, 0.0, -0.05, 1.0)
        spline.points[1].co = (0.08, 0.0, 0.05, 1.0)
        ribbon = bpy.data.objects.new("Ribbon", data)
        cast(bpy.types.Scene, bpy.context.scene).collection.objects.link(ribbon)
        result = regen.request([obj, ribbon], "eye_L", str(path), out=str(self.folder / "eye.png"))
        self.assertTrue(Path(result["crop"]).is_file())
        self.assertEqual(result["part"], "eye_L")

    def test_request_names_an_empty_part(self) -> None:
        """A part its table names but no face holds is refused naming it (not numpy's zero-size error)."""
        obj = head()
        path, _box, _height = self.concept(obj)
        without_faces(obj, "eye_L")
        with self.assertRaisesRegex(ValueError, "'eye_L'.*no faces"):
            _ = regen.request(obj, "eye_L", str(path), out=str(self.folder / "eye.png"))

    def test_request_holds_the_view_straight(self) -> None:
        """yaw_range 0 holds the concept view straight on, at one align render (Phase C review: a
        crop through a turned alignment took in the thighs); the turn and the alignment's IoU are
        returned, to judge the crop by."""
        obj = head()
        path, _box, _height = self.concept(obj)
        with mock.patch.object(regen, "align", wraps=reference.align) as aligned:
            result = regen.request(obj, "eye_L", path, yaw_range=0.0, out=str(self.folder / "straight.png"))
        self.assertEqual((aligned.call_args.kwargs["yaw_range"], aligned.call_args.kwargs["steps"]), (0.0, 1))
        self.assertEqual(result["yaw"], 0.0)
        self.assertGreater(result["iou"], 0.9)
        turned = regen.request(obj, "eye_L", path, out=str(self.folder / "turned.png"))
        self.assertLessEqual(abs(turned["yaw"]), 15.0)
        cases: list[tuple[dict[str, Any], type[Exception]]] = [
            ({"yaw_range": -1.0}, ValueError), ({"yaw_range": "none"}, TypeError), ({"steps": 0}, ValueError)]
        for change, error in cases:
            with self.subTest(change=change), self.assertRaisesRegex(error, next(iter(change))):
                _ = regen.request(obj, "eye_L", path, **change)


class RegenIntegrate(unittest.TestCase):
    folder: Path
    mesh_path: Path

    @override
    def setUp(self) -> None:
        _ = bpy.ops.wm.read_factory_settings(use_empty=True)
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.mesh_path = self.folder / "eye.obj"
        noisy_sphere(self.mesh_path)

    def test_integrate_replaces_part(self) -> None:
        obj = head()
        mean = uv.texel_density(obj, _TEXTURE)["mean"]
        others = faces_data(obj, "eye_L")
        old_faces = len(parts.faces_of(obj, "eye_L"))
        objects = sorted(o.name for o in bpy.data.objects)
        result = regen.integrate(obj, "eye_L", str(self.mesh_path), out_dir=str(self.folder))
        self.assertEqual(result["faces_before"], old_faces)
        self.assertEqual(result["faces_after"], len(parts.faces_of(obj, "eye_L")))
        # Near the part's count; QuadriFlow keeps a small patch's open edge only from about 100 faces.
        self.assertGreaterEqual(result["faces_after"], 0.6 * old_faces)
        self.assertLessEqual(result["faces_after"], 3.0 * old_faces)
        # Nothing is left behind: the imported mesh and the work objects are gone.
        self.assertEqual(sorted(o.name for o in bpy.data.objects), objects)
        # Closed and manifold, consistently wound: the seam is welded all round.
        bm = bmesh.new()
        try:
            bm.from_mesh(cast(bpy.types.Mesh, obj.data))
            self.assertTrue(all(e.is_manifold and e.is_contiguous for e in bm.edges))
            self.assertFalse(any(v.is_wire or not v.link_faces for v in bm.verts))
        finally:
            bm.free()
        self.assertLess(result["seam_gap"], 0.0005)
        self.assertGreaterEqual(result["max_normal_angle"], 0.0)
        self.assertLess(result["max_normal_angle"], 90.0)
        # Its texel density, at its own image's size, is the head's.
        density, _size = part_density(obj, "eye_L")
        self.assertAlmostEqual(density / mean, 1.0, delta=0.1)
        self.assertAlmostEqual(result["texel_density"] / density, 1.0, delta=0.02)
        # The other part is byte for byte as it was.
        self.assertEqual(faces_data(obj, "eye_L"), others)
        # The eye is the regeneration's shape, not the old cap's: it bulges out of the head.
        mesh = cast(bpy.types.Mesh, obj.data)
        co = np.zeros(len(mesh.vertices) * 3)
        mesh.vertices.foreach_get("co", co)
        reach = float(np.linalg.norm(co.reshape(-1, 3)[parts.mask(obj, "eye_L", domain="POINT")], axis=1).max())
        self.assertGreater(reach, _RADIUS + 0.005)
        # And blue, as generated, away from the seam.
        slots = np.zeros(len(mesh.polygons), dtype=np.int32)
        mesh.polygons.foreach_get("material_index", slots)
        found = base_color(cast(bpy.types.Material, mesh.materials[int(slots[parts.faces_of(obj, "eye_L")[0]])]))
        assert found.image is not None
        dimensions = np.zeros(2, dtype=np.int32)
        found.image.size.foreach_get(dimensions)
        pixels = np.zeros(int(dimensions[0] * dimensions[1]) * 4, dtype=np.float32)
        found.image.pixels.foreach_get(pixels)
        pixels = pixels.reshape(-1, 4)
        blue = pixels[:, 2] - pixels[:, 0] > 0.4
        self.assertGreater(float(blue.mean()), 0.05)

    def test_integrate_smaller_patch(self) -> None:
        # A large part replaced by fewer vertices than it had: the rest's vertices are renumbered.
        obj = head(cone=60)
        mesh = cast(bpy.types.Mesh, obj.data)
        before = len(mesh.vertices)
        seam = opening_points(obj, "eye_L")
        result = regen.integrate(obj, "eye_L", str(self.mesh_path), target_faces=110, out_dir=str(self.folder))
        self.assertLess(len(mesh.vertices), before)
        self.assertLess(result["seam_gap"], 0.0005)
        self.assertLess(result["max_normal_angle"], 90.0)
        # The seam is where it was: every vertex of the old opening is one of the new part's.
        now = opening_points(obj, "eye_L")
        self.assertEqual(len(now), len(seam))
        gaps = np.linalg.norm(seam[:, None, :] - now[None, :, :], axis=2).min(axis=1)
        self.assertLess(float(gaps.max()), 1e-6)

    def test_integrate_keeps_rest_shading(self) -> None:
        # Shaded smooth, with the opening a sharp edge: the head's own shading there is its own.
        obj = head()
        mesh = cast(bpy.types.Mesh, obj.data)
        mesh.polygons.foreach_set("use_smooth", cast(Any, np.ones(len(mesh.polygons), dtype=np.bool_)))
        eye = parts.mask(obj, "eye_L")
        bm = bmesh.new()
        try:
            bm.from_mesh(mesh)
            sharp = [e.index for e in bm.edges if len({bool(eye[f.index]) for f in e.link_faces}) == 2]
        finally:
            bm.free()
        for index in sharp:
            mesh.edges[index].use_edge_sharp = True
        mesh.update()
        shading = rest_shading(obj, "eye_L")
        result = regen.integrate(obj, "eye_L", str(self.mesh_path), out_dir=str(self.folder))
        self.assertLess(result["seam_gap"], 0.0005)
        after = rest_shading(obj, "eye_L")
        self.assertEqual(sorted(after), sorted(shading))
        worst = max(float(np.abs(after[key] - normals).max()) for key, normals in shading.items())
        self.assertLess(worst, 1e-3)

    def test_integrate_carries_other_uv_maps(self) -> None:
        # A second UV map (a face SDF's front projection): the new part gets the old part's UVs there.
        obj = head()
        mesh = cast(bpy.types.Mesh, obj.data)
        main = mesh.uv_layers.active
        assert main is not None
        main_name = main.name
        sdf = mesh.uv_layers.new(name="FaceSDF", do_init=False)
        assert sdf is not None
        mesh.uv_layers.active = main
        _face_of, vertex_of, co = corners(mesh)

        def projected(points: Floats) -> Floats:
            return np.stack([0.5 + 2.0 * points[:, 0], 0.5 + 2.0 * points[:, 2]], axis=1)

        sdf.uv.foreach_set("vector", cast(Any, projected(co[vertex_of]).ravel()))
        result = regen.integrate(obj, "eye_L", str(self.mesh_path), out_dir=str(self.folder))
        self.assertLess(result["seam_gap"], 0.0005)
        active = mesh.uv_layers.active
        assert active is not None
        self.assertEqual(active.name, main_name)
        face_of, vertex_of, co = corners(mesh)
        uvs = np.zeros(len(mesh.loops) * 2)
        layer = mesh.uv_layers.get("FaceSDF")
        assert layer is not None
        layer.uv.foreach_get("vector", uvs)
        uvs = uvs.reshape(-1, 2)
        new = parts.mask(obj, "eye_L")[face_of]
        # Near the projection of each new corner's own position (the eye bulges a little off the old cap).
        self.assertLess(float(np.abs(uvs[new] - projected(co[vertex_of[new]])).max()), 0.03)
        self.assertGreater(float(np.ptp(uvs[new][:, 0])), 0.15)
        # No seam at the opening: every corner of a shared vertex has the same UV there.
        for vertex in np.intersect1d(vertex_of[new], vertex_of[~new]).tolist():
            at = uvs[vertex_of == vertex]
            self.assertLess(float(np.abs(at - at[0]).max()), 1e-4)

    def test_integrate_trims_edges_the_weld_gives_three_faces(self) -> None:
        """A regeneration whose seams, welded, leave an edge with three faces (a Meshy skirt's did)
        keeps the two that continue each other there and is remeshed, not refused by QuadriFlow;
        here an island part, as a garment object is."""
        obj = head()
        _ = parts.stamp(obj, "head")  # the whole sphere one part, no opening
        finned = self.folder / "finned.obj"
        noisy_sphere(finned, fin=True)
        result = regen.integrate(obj, "head", str(finned), out_dir=str(self.folder))
        self.assertGreater(result["faces_after"], 0)
        self.assertEqual(result["faces_after"], len(parts.faces_of(obj, "head")))
        # An island has no seam to measure: None, not a 0 that reads as welded (Phase C final M1).
        self.assertIsNone(result["seam_gap"])
        self.assertIsNone(result["max_normal_angle"])

    def test_integrate_names_an_empty_part(self) -> None:
        """A part its table names but no face holds is refused naming it, before anything changes."""
        obj = head()
        without_faces(obj, "eye_L")
        before = faces_data(obj, "eye_L")
        with self.assertRaises(ValueError) as caught:
            _ = regen.integrate(obj, "eye_L", str(self.mesh_path), out_dir=str(self.folder))
        self.assertIs(type(caught.exception), ValueError)
        self.assertRegex(str(caught.exception), "'eye_L'.*no faces")
        self.assertEqual(faces_data(obj, "eye_L"), before)

    def test_integrate_names_bad_part_ids(self) -> None:
        """A part table whose ids (agent_part) are not an integer face attribute is refused naming the
        attribute, before anything changes (Phase C final M3)."""
        obj = head()
        mesh = cast(bpy.types.Mesh, obj.data)
        mesh.attributes.remove(mesh.attributes[parts.PART_ATTRIBUTE])
        _ = mesh.attributes.new(parts.PART_ATTRIBUTE, 'FLOAT', 'FACE')
        self.assertIn("eye_L", parts.names(obj).values())
        faces = len(mesh.polygons)
        with self.assertRaises(ValueError) as caught:
            _ = regen.integrate(obj, "eye_L", str(self.mesh_path), out_dir=str(self.folder))
        self.assertIs(type(caught.exception), ValueError)
        self.assertIn(parts.PART_ATTRIBUTE, str(caught.exception))
        self.assertEqual(len(cast(bpy.types.Mesh, bpy.data.objects["Head"].data).polygons), faces)

    def test_integrate_refuses_a_hero_mesh(self) -> None:
        """A hero's own mesh is refused before anything changes: replacing a part would move its
        landmarks' vertices and break its topology lock (Phase C review)."""
        obj = head()
        obj["agent_hero"] = {"topology": "stand-in"}
        before = faces_data(obj, "eye_L")
        with self.assertRaises(ValueError) as caught:
            _ = regen.integrate(obj, "eye_L", str(self.mesh_path), out_dir=str(self.folder))
        self.assertIs(type(caught.exception), ValueError)
        self.assertIn("agent_hero", str(caught.exception))
        self.assertEqual(faces_data(obj, "eye_L"), before)

    def test_integrate_failure_restores(self) -> None:
        obj = head()
        mesh = cast(bpy.types.Mesh, obj.data)
        before = (faces_data(obj, "nothing_here"), len(mesh.vertices), len(mesh.polygons),
                  sorted(o.name for o in bpy.data.objects), sorted(m.name for m in bpy.data.materials),
                  sorted(i.name for i in bpy.data.images))

        def state() -> tuple[object, ...]:
            now = cast(bpy.types.Mesh, bpy.data.objects["Head"].data)
            return (faces_data(bpy.data.objects["Head"], "nothing_here"), len(now.vertices), len(now.polygons),
                    sorted(o.name for o in bpy.data.objects), sorted(m.name for m in bpy.data.materials),
                    sorted(i.name for i in bpy.data.images))

        with self.assertRaisesRegex(ValueError, "mesh_path"):
            _ = regen.integrate(obj, "eye_L", str(self.folder / "missing.obj"))
        self.assertEqual(state(), before)
        cases: list[tuple[dict[str, Any], type[Exception], str]] = [
            ({"mesh_path": str(self.folder / "eye.txt")}, ValueError, "mesh_path"),
            ({"mesh_path": 4}, TypeError, "mesh_path"),
            ({"part": "eye_R"}, ValueError, "part"),
            ({"target_faces": 0}, ValueError, "target_faces"),
            ({"target_faces": 1.5}, TypeError, "target_faces"),
            ({"blend_rings": -1}, ValueError, "blend_rings"),
            ({"out_dir": 7}, TypeError, "out_dir"),
        ]
        for change, error, pattern in cases:
            arguments: dict[str, Any] = {"part": "eye_L", "mesh_path": str(self.mesh_path), **change}
            part, mesh_path = arguments.pop("part"), arguments.pop("mesh_path")
            with self.subTest(change=change), self.assertRaisesRegex(error, pattern):
                _ = regen.integrate(bpy.data.objects["Head"], part, mesh_path, **arguments)
            self.assertEqual(state(), before)
        with self.assertRaisesRegex(TypeError, "obj"):
            _ = regen.integrate(cast(Any, "Head"), "eye_L", str(self.mesh_path))
        # A failure part-way (the retopology) rolls everything back, the import included.
        with mock.patch.object(regen, "quad_remesh", side_effect=RuntimeError("QuadriFlow failed")), \
                self.assertRaises(checkpoint.RolledBack):
            _ = regen.integrate(bpy.data.objects["Head"], "eye_L", str(self.mesh_path), out_dir=str(self.folder))
        self.assertEqual(state(), before)


class RegenHelpers(unittest.TestCase):
    """The integration's own steps, on small inputs."""

    @override
    def setUp(self) -> None:
        _ = bpy.ops.wm.read_factory_settings(use_empty=True)

    def test_monotone_picks_as_the_scan_before_it(self) -> None:
        """Of equal-cost pairings, _monotone picks the one the per-column scan it replaced picked
        (each row from the first column of the least cost before it), pair for pair."""
        monotone = regen._monotone  # pyright: ignore[reportPrivateUsage]  (the pairing integrate's rim match uses)
        rng = np.random.default_rng(5)
        for rows, columns in ((1, 1), (2, 2), (2, 5), (3, 6), (4, 9), (6, 12), (8, 20)):
            for levels in (2.0, 4.0):
                for _ in range(20):
                    ties = np.round(rng.random((rows, columns)) * levels) / levels
                    self.assertEqual(monotone(ties), scanned(ties), ties)

    def test_monotone_pairs_least_cost_and_scales(self) -> None:
        """_monotone's pairs are the least-cost strictly increasing ones (row 0 with column 0), as a
        brute force finds them; a rim and opening of thousands of vertices pair in well under a second,
        in under 100 MB."""
        monotone = regen._monotone  # pyright: ignore[reportPrivateUsage]  (the pairing integrate's rim match uses)
        rng = np.random.default_rng(3)
        for rows, columns in ((1, 1), (1, 4), (3, 3), (3, 6), (4, 7), (5, 8)):
            cost = rng.random((rows, columns))
            ties = np.round(cost * 4.0) / 4.0  # ties: the first of equal paths, as before
            for matrix in (cost, ties):
                best = min((sum(matrix[i, j] for i, j in enumerate((0, *rest))), (0, *rest))
                           for rest in itertools.combinations(range(1, columns), rows - 1))
                pick = monotone(matrix)
                self.assertEqual(pick[0], 0)
                self.assertTrue(all(a < b for a, b in itertools.pairwise(pick)), pick)
                self.assertAlmostEqual(sum(matrix[i, j] for i, j in enumerate(pick)), best[0], places=12)
        large = rng.random((3000, 6000))
        started = time.perf_counter()
        pick = monotone(large)
        self.assertLess(time.perf_counter() - started, 0.75)
        self.assertEqual(len(pick), 3000)
        tracemalloc.start()
        try:
            _ = monotone(large)
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        self.assertLess(peak, 100 * 2 ** 20)

    def test_trim_crowded_keeps_surfaces_closed(self) -> None:
        """Two closed boxes welded along an edge (four faces on it): the trim keeps two faces there and
        closes the holes it opens, so each surface stays closed (Phase C final M1)."""
        bm = bmesh.new()
        try:
            for offset in ((-0.5, 0.0, -0.5), (0.5, 0.0, 0.5)):
                made = bmesh.ops.create_cube(bm, size=1.0)
                _ = bmesh.ops.translate(bm, vec=offset, verts=made["verts"])
            _ = bmesh.ops.remove_doubles(bm, verts=list(bm.verts), dist=1e-6)
            self.assertEqual(sum(1 for e in bm.edges if len(e.link_faces) == 4), 1)
            mesh = bpy.data.meshes.new("Boxes")
            bm.to_mesh(mesh)
        finally:
            bm.free()
        regen._trim_crowded(mesh)  # pyright: ignore[reportPrivateUsage]  (the step that trims the weld's crowded edges)
        corner_edges = np.zeros(len(mesh.loops), dtype=np.int64)
        mesh.loops.foreach_get("edge_index", corner_edges)
        counts = np.bincount(corner_edges, minlength=len(mesh.edges))
        self.assertEqual(int((counts > 2).sum()), 0)
        self.assertEqual(int((counts == 1).sum()), 0, "a hole was left open")
        self.assertEqual(int((counts == 0).sum()), 0)

    def test_remove_deletes_every_orphaned_image(self) -> None:
        """A work object's material and every image only it used are deleted (its normal and
        roughness maps too); an image another material uses stays."""
        mesh = bpy.data.meshes.new("Work")
        obj = bpy.data.objects.new("Work", mesh)
        material = bpy.data.materials.new("WorkMaterial")
        material.use_nodes = True
        keeper = bpy.data.materials.new("Keeper")
        keeper.use_nodes = True
        keeper.use_fake_user = True
        shared = bpy.data.images.new("Shared", 4, 4)
        for owner, names in ((material, ("Colour", "Normal", "Rough", "Shared")), (keeper, ("Shared",))):
            tree = owner.node_tree
            assert tree is not None
            for name in names:
                node = cast(bpy.types.ShaderNodeTexImage, tree.nodes.new("ShaderNodeTexImage"))
                node.image = shared if name == "Shared" else bpy.data.images.new(name, 4, 4)
                if name == "Colour":
                    inputs = tree.nodes["Principled BSDF"].inputs
                    assert inputs is not None and node.outputs is not None
                    _ = tree.links.new(node.outputs["Color"], inputs["Base Color"])
        mesh.materials.append(material)
        regen._remove(obj)  # pyright: ignore[reportPrivateUsage]  (integrate's clean-up of its work objects)
        self.assertNotIn("Work", bpy.data.objects)
        self.assertNotIn("WorkMaterial", bpy.data.materials)
        self.assertEqual(sorted(i.name for i in bpy.data.images if i.name in ("Colour", "Normal", "Rough", "Shared")),
                         ["Shared"])
        self.assertIs(bpy.data.images["Shared"], shared)


if __name__ == "__main__":
    _ = unittest.main()
