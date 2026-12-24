# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Levels of detail for trees, as SpeedTree makes them: fewer sides and twigs, then the main limbs
with cluster cards, then a billboard rendered by Cycles into albedo and normal atlases.
"""

from __future__ import annotations

import math
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import _agent
import bpy
import numpy as np
import numpy.typing as npt
from mathutils import Matrix, Vector

from .._cycles import device_for
from .._result import returns
from ..texture._png import write_png
from .growth import Skeleton
from .mesh import build_tree
from .wind import wind_weights

__all__ = (
    "bake_billboard",
    "make_lods",
)

F32 = npt.NDArray[np.float32]

_TEMP = "__agent_billboard"
_PADDING = 4  # texels of colour spread past each view's alpha, for mipmaps
_MAX_ATLAS_PIXELS = 1 << 24  # 4096 x 4096: two float RGBA atlases and their working copies stay near 1 GB


def _triangles(mesh: bpy.types.Mesh) -> int:
    totals = np.empty(len(mesh.polygons), dtype=np.int32)
    mesh.polygons.foreach_get("loop_total", totals)
    return int((totals - 2).sum())


def _mesh_of(obj: bpy.types.Object) -> bpy.types.Mesh:
    mesh = obj.data
    if not isinstance(mesh, bpy.types.Mesh):
        raise TypeError(f"{obj.name!r} is not a mesh object")
    return mesh


def _object_mode(obj: bpy.types.Object) -> bpy.types.Mesh:
    mesh = _mesh_of(obj)
    if obj.mode == 'EDIT':
        raise ValueError(f"{obj.name!r} is in Edit mode, whose changes live in a separate copy; switch to Object mode")
    return mesh


def _remove_material(material: bpy.types.Material) -> None:
    """Remove a material nobody uses, and the images only it used."""
    if material.users:
        return
    tree = material.node_tree
    images = [image for node in (tree.nodes if tree is not None else ())
              if (image := getattr(node, "image", None)) is not None]
    bpy.data.materials.remove(material)
    for image in images:
        if isinstance(image, bpy.types.Image) and image.users == 0:
            bpy.data.images.remove(image)


def _discard(obj: bpy.types.Object) -> None:
    """Remove an object, and its mesh and materials if nothing else uses them."""
    mesh = obj.data
    bpy.data.objects.remove(obj)
    if isinstance(mesh, bpy.types.Mesh) and mesh.users == 0:
        materials = [m for m in mesh.materials if m is not None]
        bpy.data.meshes.remove(mesh)
        for material in materials:
            _remove_material(material)


# --------------------------------------------------------------------------------------------
# Billboards


def _input_source(socket: bpy.types.NodeSocket) -> bpy.types.NodeSocket | None:
    return socket.links[0].from_socket if socket.is_linked and socket.links else None


def _emission_material(original: bpy.types.Material | None, mode: str) -> bpy.types.Material:
    """
    A copy of ``original`` that emits its base colour (``ALBEDO``) or its camera-space normal
    as a colour (``NORMAL``), cut out by its alpha, for rendering without lights.
    """
    material = original.copy() if original is not None else bpy.data.materials.new(_TEMP)
    assert isinstance(material, bpy.types.Material)
    try:
        _emit(material, original, mode)
    except BaseException:
        bpy.data.materials.remove(material)
        raise
    return material


def _emit(material: bpy.types.Material, original: bpy.types.Material | None, mode: str) -> None:
    """Send ``material``'s output through an emission of the ``mode`` value mixed by its alpha."""
    material.name = f"{_TEMP}_{mode.lower()}"
    tree = material.node_tree
    assert tree is not None
    nodes, links = tree.nodes, tree.links
    principled = next((n for n in nodes if n.bl_idname == "ShaderNodeBsdfPrincipled"), None)
    output = next((n for n in nodes if isinstance(n, bpy.types.ShaderNodeOutputMaterial)), None)
    if output is None:
        output = nodes.new("ShaderNodeOutputMaterial")
        assert isinstance(output, bpy.types.ShaderNodeOutputMaterial)
    emission = nodes.new("ShaderNodeEmission")
    transparent = nodes.new("ShaderNodeBsdfTransparent")
    mix = nodes.new("ShaderNodeMixShader")
    color_in, alpha_in = emission.inputs["Color"], mix.inputs["Fac"]
    if mode == "ALBEDO":
        if principled is not None and (source := _input_source(principled.inputs["Base Color"])) is not None:
            links.new(source, color_in)
        elif principled is not None:
            color_in.default_value = principled.inputs["Base Color"].default_value  # pyright: ignore[reportAttributeAccessIssue]
        elif original is not None:
            color_in.default_value = original.diffuse_color  # pyright: ignore[reportAttributeAccessIssue]
    else:
        # Cycles turns a back face's normal toward the viewer; turn it back, so that a leaf card's
        # crown normal reads the same from either side.
        geometry = nodes.new("ShaderNodeNewGeometry")
        sign = nodes.new("ShaderNodeMath")
        sign.operation = 'MULTIPLY_ADD'  # pyright: ignore[reportAttributeAccessIssue]
        sign.inputs[1].default_value = -2.0  # pyright: ignore[reportAttributeAccessIssue]
        sign.inputs[2].default_value = 1.0  # pyright: ignore[reportAttributeAccessIssue]
        unflipped = nodes.new("ShaderNodeVectorMath")
        unflipped.operation = 'SCALE'  # pyright: ignore[reportAttributeAccessIssue]
        links.new(geometry.outputs["Backfacing"], sign.inputs[0])
        links.new(geometry.outputs["Normal"], unflipped.inputs[0])
        links.new(sign.outputs["Value"], unflipped.inputs["Scale"])
        to_camera = nodes.new("ShaderNodeVectorTransform")
        to_camera.vector_type = 'NORMAL'  # pyright: ignore[reportAttributeAccessIssue]
        to_camera.convert_from = 'WORLD'  # pyright: ignore[reportAttributeAccessIssue]
        to_camera.convert_to = 'CAMERA'  # pyright: ignore[reportAttributeAccessIssue]
        encode = nodes.new("ShaderNodeVectorMath")
        encode.operation = 'MULTIPLY_ADD'  # pyright: ignore[reportAttributeAccessIssue]
        encode.inputs[1].default_value = (0.5, 0.5, -0.5)  # pyright: ignore[reportAttributeAccessIssue]
        encode.inputs[2].default_value = (0.5, 0.5, 0.5)  # pyright: ignore[reportAttributeAccessIssue]
        links.new(unflipped.outputs["Vector"], to_camera.inputs["Vector"])
        links.new(to_camera.outputs["Vector"], encode.inputs[0])
        links.new(encode.outputs["Vector"], color_in)
    alpha_in.default_value = 1.0  # pyright: ignore[reportAttributeAccessIssue]
    if principled is not None:
        if (source := _input_source(principled.inputs["Alpha"])) is not None:
            links.new(source, alpha_in)
        else:
            alpha_in.default_value = principled.inputs["Alpha"].default_value  # pyright: ignore[reportAttributeAccessIssue]
    links.new(transparent.outputs["BSDF"], mix.inputs[1])
    links.new(emission.outputs["Emission"], mix.inputs[2])
    inputs = output.inputs
    assert inputs is not None
    surface = inputs["Surface"]
    for link in list(surface.links or ()):
        links.remove(link)
    links.new(mix.outputs["Shader"], surface)
    output.is_active_output = True


def _assign_materials(mesh: bpy.types.Mesh, materials: Sequence[bpy.types.Material | None]) -> None:
    """
    Put ``materials`` in ``mesh``'s slots in order, adding slots as needed. In place, because
    ``materials.clear()`` resets every face's material index to 0.
    """
    for index, material in enumerate(materials):
        if index < len(mesh.materials):
            mesh.materials[index] = material
        else:
            mesh.materials.append(material)


def _collections(obj: bpy.types.Object) -> list[bpy.types.Collection]:
    """Where a LOD of ``obj`` goes: beside it, or in the scene if it is in no collection."""
    scene = bpy.context.scene
    assert scene is not None
    return list(obj.users_collection) or [scene.collection]


def _grid(views: int) -> tuple[int, int]:
    columns = math.ceil(math.sqrt(views)) if views > 2 else views
    columns = 4 if views == 8 else columns
    return columns, math.ceil(views / columns)


def _render(scene: bpy.types.Scene, path: Path) -> F32:
    scene.render.filepath = str(path)
    with bpy.context.temp_override(scene=scene):
        _ = bpy.ops.render.render(write_still=True, scene=scene.name)
    image = bpy.data.images.load(str(path), check_existing=False)
    try:
        settings = image.colorspace_settings
        assert settings is not None
        settings.name = 'Non-Color'  # pyright: ignore[reportAttributeAccessIssue]  # read the stored values as they are
        size = np.zeros(2, dtype=np.int32)
        image.size.foreach_get(size)
        pixels = np.empty(int(size[0]) * int(size[1]) * 4, dtype=np.float32)
        image.pixels.foreach_get(pixels)
        return pixels.reshape(int(size[1]), int(size[0]), 4)
    finally:
        bpy.data.images.remove(image)


def _billboard_material(name: str, albedo: Path, normal: Path) -> bpy.types.Material:
    material = bpy.data.materials.new(name)
    tree = material.node_tree
    assert tree is not None
    nodes, links = tree.nodes, tree.links
    principled = next(n for n in nodes if n.bl_idname == "ShaderNodeBsdfPrincipled")
    color = nodes.new("ShaderNodeTexImage")
    color.image = bpy.data.images.load(str(albedo), check_existing=False)  # pyright: ignore[reportAttributeAccessIssue]
    normals = nodes.new("ShaderNodeTexImage")
    normal_image = bpy.data.images.load(str(normal), check_existing=False)
    settings = normal_image.colorspace_settings
    assert settings is not None
    settings.name = 'Non-Color'  # pyright: ignore[reportAttributeAccessIssue]
    normals.image = normal_image  # pyright: ignore[reportAttributeAccessIssue]
    normal_map = nodes.new("ShaderNodeNormalMap")
    links.new(color.outputs["Color"], principled.inputs["Base Color"])
    links.new(color.outputs["Alpha"], principled.inputs["Alpha"])
    links.new(normals.outputs["Color"], normal_map.inputs["Color"])
    links.new(normal_map.outputs["Normal"], principled.inputs["Normal"])
    return material


@returns("object", "albedo", "normal", "views", "grid", "size", "azimuths", "coverage", "frame",
          nested={"frame": ("center", "size")})
def bake_billboard(
    tree_obj: bpy.types.Object,
    *,
    views: int = 8,
    size: int = 256,
    out_dir: str | Path | None = None,
    samples: int = 16,
    name: str | None = None,
    crossed: bool = True,
) -> dict[str, Any]:
    """
    Render a tree from ``views`` directions around it (orthographic, level, the first from -Y)
    with Cycles into two atlases of ``size``-pixel cells, and build a billboard mesh using them.

    - ``<name>_albedo.png`` (``name`` cleaned by ``bpy.path.clean_name``): base colour (sRGB) with alpha; colour spread 4 texels past the
      alpha's edge so mipmaps do not darken it.
    - ``<name>_normal.png``: normals in each view's camera space, OpenGL convention (R right,
      G up, B toward the viewer; flip G for Unreal), custom (crown) normals included, with the
      same alpha; flat (0.5, 0.5, 1) outside.

    Cells run left to right, then bottom to top, at azimuths ``360 * k / views`` degrees
    anticlockwise seen from above. The mesh (``<name>``, at the tree's transform, linked beside
    it) is ``views // 2`` crossed upright quads through the tree's axis, each showing its view
    (``crossed``), or one quad showing view 0, in UV map ``UVMap``, with a material using both
    atlases. The tree's materials are not changed: the renders use emitting copies.

    :param views: 1 to 16.
    :param size: Cell size in pixels, 16 to 2048.
    :param out_dir: Folder for the atlases; default Blender's temporary folder.
    :param samples: Cycles samples per pixel (anti-aliasing only: nothing is lit).
    :param name: Name of the billboard object and files; default ``<tree>_Billboard``.
    :return: ``object``, ``albedo`` and ``normal`` (paths), ``views``, ``grid`` (columns,
        rows), ``size``, ``azimuths`` (degrees), ``coverage`` (each view's share of opaque
        pixels), ``frame`` (``center`` in object space and ``size`` in metres: each cell's square).
    :raises TypeError: If ``tree_obj`` is not a mesh object.
    :raises ValueError: For settings out of range (an atlas over 4096 x 4096 pixels), an empty
        mesh, or an object in Edit mode.
    """
    source = _mesh_of(tree_obj)
    if not 1 <= views <= 16:
        raise ValueError(f"views must be 1 to 16, not {views}")
    if not 16 <= size <= 2048:
        raise ValueError(f"size must be 16 to 2048 pixels, not {size}")
    if not 1 <= samples <= 4096:
        raise ValueError(f"samples must be 1 to 4096, not {samples}")
    if len(source.vertices) == 0:
        raise ValueError(f"{tree_obj.name!r} has no vertices to render")
    _ = _object_mode(tree_obj)
    columns, rows = _grid(views)
    if columns * rows * size * size > _MAX_ATLAS_PIXELS:
        raise ValueError(f"a {columns * size} x {rows * size} atlas is over {_MAX_ATLAS_PIXELS} pixels: "
                         f"use fewer views or a smaller size")
    name = name or f"{tree_obj.name}_Billboard"
    folder = Path(bpy.path.abspath(str(out_dir))) if out_dir is not None else Path(bpy.app.tempdir or tempfile.gettempdir())
    stem = bpy.path.clean_name(name)  # object names may hold "/" or ".."; files stay in folder
    folder.mkdir(parents=True, exist_ok=True)
    depsgraph = bpy.context.evaluated_depsgraph_get()
    mesh = bpy.data.meshes.new_from_object(tree_obj.evaluated_get(depsgraph), preserve_all_data_layers=True,
                                           depsgraph=depsgraph)
    co = np.empty(len(mesh.vertices) * 3, dtype=np.float32)
    mesh.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3).astype(np.float64)
    low, high = co.min(axis=0), co.max(axis=0)
    center = (low + high) * 0.5
    radius = float(np.hypot(co[:, 0] - center[0], co[:, 1] - center[1]).max())
    frame = max(2.0 * radius, float(high[2] - low[2])) * 1.04
    originals = list(mesh.materials)

    scene = bpy.data.scenes.new(_TEMP)
    camera_data = bpy.data.cameras.new(_TEMP)
    camera = bpy.data.objects.new(_TEMP, camera_data)
    holder = bpy.data.objects.new(_TEMP, mesh)
    temporary: list[bpy.types.Material] = []
    render_results = {image.name for image in bpy.data.images if image.type == 'RENDER_RESULT'}
    albedo = np.zeros((rows * size, columns * size, 4), dtype=np.float32)
    normal = np.zeros((rows * size, columns * size, 4), dtype=np.float32)
    azimuths = [360.0 * k / views for k in range(views)]
    coverage: list[float] = []
    try:
        scene.collection.objects.link(holder)
        scene.collection.objects.link(camera)
        scene.camera = camera
        camera_data.type = 'ORTHO'
        camera_data.ortho_scale = frame
        camera_data.clip_start = frame * 1e-3
        camera_data.clip_end = frame * 4.0
        render = scene.render
        render.engine = 'CYCLES'  # pyright: ignore[reportAttributeAccessIssue]  # the stub lists built-in engines only
        render.resolution_x = render.resolution_y = size
        render.resolution_percentage = 100
        render.film_transparent = True
        render.dither_intensity = 0.0
        render.image_settings.file_format = 'PNG'
        render.image_settings.color_mode = 'RGBA'
        render.image_settings.color_depth = '16'
        cycles = scene.cycles  # pyright: ignore[reportAttributeAccessIssue]
        render.use_persistent_data = True  # Only the camera moves between views: keep the tree's BVH.
        cycles.device = device_for("AUTO")
        cycles.samples = samples
        cycles.use_adaptive_sampling = False
        cycles.use_denoising = False
        cycles.max_bounces = 0
        cycles.transparent_max_bounces = 128
        view = scene.view_settings
        assert view is not None
        view.look = 'None'  # pyright: ignore[reportAttributeAccessIssue]
        view.exposure = 0.0
        view.gamma = 1.0
        with tempfile.TemporaryDirectory() as tmp:
            for mode, atlas in (("ALBEDO", albedo), ("NORMAL", normal)):
                # Albedo through the display transform to sRGB; normals as they are.
                view.view_transform = 'Standard' if mode == "ALBEDO" else 'Raw'  # pyright: ignore[reportAttributeAccessIssue]
                materials: list[bpy.types.Material | None] = []
                for original in originals or [None]:
                    temporary.append(_emission_material(original, mode))
                    materials.append(temporary[-1])
                _assign_materials(mesh, materials)
                for k, azimuth in enumerate(azimuths):
                    angle = math.radians(azimuth)
                    toward = Vector((math.sin(angle), -math.cos(angle), 0.0))
                    target = Vector(center.tolist())
                    camera.matrix_world = Matrix.LocRotScale(
                        (target + toward * frame * 2.0).to_tuple(), (-toward).to_track_quat('-Z', 'Y'), None)
                    pixels = _render(scene, Path(tmp, f"{mode}_{k}.png"))
                    cx, cy = k % columns, k // columns
                    atlas[cy * size:(cy + 1) * size, cx * size:(cx + 1) * size] = pixels
                    if mode == "ALBEDO":
                        coverage.append(float((pixels[..., 3] > 0.5).mean()))
    finally:
        scene.render.use_persistent_data = False  # Frees what was kept: removing the scene does not.
        bpy.data.scenes.remove(scene)
        bpy.data.objects.remove(holder)
        bpy.data.objects.remove(camera)
        bpy.data.cameras.remove(camera_data)
        bpy.data.meshes.remove(mesh)
        for material in temporary:
            bpy.data.materials.remove(material)
        for image in [i for i in bpy.data.images if i.type == 'RENDER_RESULT' and i.name not in render_results]:
            bpy.data.images.remove(image)  # the render's own viewer image, holding the last view

    # Colour spread past the alpha's edge; normals flat outside.
    empty = albedo[..., 3] <= 0.0
    rgb = np.where(empty[..., None], np.nan, albedo[..., :3]).astype(np.float32)
    height, width = rgb.shape[:2]
    spread = np.frombuffer(_agent.uv_dilate(np.ascontiguousarray(rgb), width, height, 3, _PADDING),
                           dtype=np.float32).reshape(height, width, 3)
    albedo[..., :3] = np.nan_to_num(spread, nan=0.0)
    normal[..., :3] = np.where(normal[..., 3:4] > 0.0, normal[..., :3], np.array((0.5, 0.5, 1.0), dtype=np.float32))
    albedo_path = write_png(folder / f"{stem}_albedo.png", albedo, bit_depth=8)
    normal_path = write_png(folder / f"{stem}_normal.png", normal, bit_depth=8)

    quads = list(range(max(1, views // 2))) if crossed else [0]
    up = np.array((0.0, 0.0, 1.0))
    vertices: list[F32] = []
    uvs: list[tuple[float, float]] = []
    half = frame * 0.5
    for k in quads:
        angle = math.radians(azimuths[k])
        right = np.array((math.cos(angle), math.sin(angle), 0.0))
        corners = (center - right * half - up * half, center + right * half - up * half,
                   center + right * half + up * half, center - right * half + up * half)
        vertices.extend(np.array(c, dtype=np.float32) for c in corners)
        cx, cy = k % columns, k // columns
        u0, u1, v0, v1 = cx / columns, (cx + 1) / columns, cy / rows, (cy + 1) / rows
        uvs.extend(((u0, v0), (u1, v0), (u1, v1), (u0, v1)))
    board = bpy.data.meshes.new(name)
    obj = bpy.data.objects.new(name, board)
    try:
        board.from_pydata([tuple(v) for v in vertices], [], [tuple(range(4 * i, 4 * i + 4)) for i in range(len(quads))])
        layer = board.uv_layers.new(name="UVMap")
        assert layer is not None
        layer.uv.foreach_set("vector", np.array(uvs, dtype=np.float32).reshape(-1))
        board.materials.append(_billboard_material(name, albedo_path, normal_path))
        board.update()
        for collection in _collections(tree_obj):
            collection.objects.link(obj)
        obj.matrix_world = tree_obj.matrix_world.copy()
        obj["agent_billboard"] = {"views": views, "grid": [columns, rows], "size": size, "of": tree_obj.name}
    except BaseException:
        _discard(obj)
        raise
    return {
        "object": obj,
        "albedo": albedo_path,
        "normal": normal_path,
        "views": views,
        "grid": [columns, rows],
        "size": size,
        "azimuths": azimuths,
        "coverage": coverage,
        "frame": {"center": center.tolist(), "size": frame},
    }


# --------------------------------------------------------------------------------------------
# LOD chains


def _share_materials(lod: bpy.types.Object, tree_obj: bpy.types.Object) -> None:
    """Give a LOD the tree's own materials, dropping the ones its build made."""
    mesh, source = _mesh_of(lod), _mesh_of(tree_obj)
    made = list(mesh.materials)
    _assign_materials(mesh, list(source.materials))
    for material in made:
        if material is not None and material.users == 0:
            bpy.data.materials.remove(material)


def _rungs(info: Any, skeleton: Skeleton, aggressive: bool) -> list[dict[str, Any]]:
    """
    ``build_tree`` settings from mildest to harshest, each with no more triangles than the one
    before. Mild: fewer sides, the twigs' bark left out (most of a tree's bark triangles, and
    invisible at a distance; their leaves stay), then fewer, larger leaves, then the next level's
    bark. Aggressive: the trunk and limbs with cluster cards on ever fewer, lower branches. Ribbon
    levels (grass blades) are the foliage, so their bark is never left out. Every rung is also
    within LOD0's own build (``info``, its ``agent_foliage`` record): no deeper, no leafier.
    """
    rings = int(info["ring_segments"])
    levels = skeleton.species.levels
    depth = len(levels) - 1
    floor = max((i for i, level in enumerate(levels) if level.ribbon_width > 0.0), default=0)

    def bark(level: int) -> int:
        return min(max(level, floor, 0), depth)

    plan: list[tuple[float, int, str, float | int]]
    if aggressive:
        top = max(depth - 1, 0)
        plan = [(0.5, top, "clusters", top), (0.25, top, "clusters", top), (0.25, min(1, top), "clusters", top),
                (0.25, min(1, top), "clusters", max(depth - 2, 0)), (0.25, 0, "clusters", max(depth - 2, 0)),
                (0.25, 0, "clusters", 0)]
    else:
        plan = [(0.75, depth, "share", 0.85), (0.75, depth - 1, "share", 0.85), (0.5, depth - 1, "share", 0.7),
                (0.5, depth - 1, "share", 0.55), (0.5, depth - 1, "share", 0.4), (0.5, depth - 1, "share", 0.3),
                (0.5, depth - 1, "share", 0.2), (0.5, depth - 2, "share", 0.14), (0.5, depth - 2, "share", 0.1)]
    base_level = int(info.get("max_level", depth))
    base_clusters = int(info.get("leaf_clusters", -1))
    rungs: list[dict[str, Any]] = []
    for sides, level, kind, value in plan:
        rung: dict[str, Any] = {"ring_segments": max(3, int(rings * sides)),
                                "max_level": min(bark(level), base_level),
                                "min_radius": float(info.get("min_radius", 0.0))}
        if not bool(info.get("with_leaves", True)):
            rung["leaves"] = False
        elif base_clusters >= 0:
            rung["leaf_clusters"] = min(int(value), base_clusters) if kind == "clusters" else base_clusters
        elif kind == "clusters":
            rung["leaf_clusters"] = int(value)
        else:
            rung["leaf_share"] = float(value) * float(info.get("leaf_share", 1.0))
        if rung not in rungs:
            rungs.append(rung)
    return rungs


def _reduced(
    tree_obj: bpy.types.Object,
    skeleton: Skeleton,
    target: int,
    aggressive: bool,
    name: str,
) -> tuple[bpy.types.Object, bool]:
    """
    The mildest of ``_rungs`` that is under ``target`` triangles, found by bisection (each rung
    has no more than the one before), or the harshest if none is. Returns the object and whether
    it met the target.
    """
    info = tree_obj["agent_foliage"]
    common: dict[str, Any] = {
        "bark_texel_density": float(info["bark_texel_density"]),
        "leaf_atlas": tuple(info["leaf_atlas"]),
        "junction_blend": bool(info["junction_blend"]),
        "crown_normals": bool(info["crown_normals"]),
        "part": str(info.get("part", "")) or None,
    }
    rungs = _rungs(info, skeleton, aggressive)
    built: dict[int, tuple[bpy.types.Object, int]] = {}

    def build(index: int) -> int:
        if index not in built:
            obj = build_tree(skeleton, name=name, **common, **rungs[index])
            built[index] = (obj, 0)
            _share_materials(obj, tree_obj)
            built[index] = (obj, _triangles(_mesh_of(obj)))
        return built[index][1]

    try:
        low, high = 0, len(rungs)  # the first rung that fits is in [low, high]; len(rungs) for none
        while low < high:
            middle = (low + high) // 2
            if build(middle) <= target:
                high = middle
            else:
                low = middle + 1
        met = low < len(rungs)
        chosen = low if met else len(rungs) - 1
        _ = build(chosen)
    except BaseException:
        for other, _count in built.values():
            _discard(other)
        raise
    obj = built.pop(chosen)[0]
    for other, _count in built.values():
        _discard(other)
    obj.name = name  # the candidates all took the name, so this one may have had a suffix
    _mesh_of(obj).name = name
    return obj, met


def make_lods(
    tree_obj: bpy.types.Object,
    skeleton: Skeleton,
    *,
    levels: int = 4,
    budgets: Sequence[float | str | None] = (None, 0.5, 0.2, "BILLBOARD"),
    out_dir: str | Path | None = None,
    billboard_views: int = 8,
    billboard_size: int = 256,
    wind: bool = True,
) -> list[bpy.types.Object]:
    """
    A LOD chain for a tree built by ``build_tree``: LOD0 is ``tree_obj``; each later level has a
    budget, as a share of LOD0's triangles, that it is built to fit:

    - a share of 0.35 or more: fewer sides, the twigs' bark left out (their leaves stay), then
      fewer, larger leaves, then the next level's bark;
    - a smaller share: the trunk and main limbs, with two crossed cards per twig-bearing branch
      instead of leaves, then fewer of both;
    - ``"BILLBOARD"`` (last only): ``bake_billboard``'s crossed quads.

    Each level is the mildest such build that fits its budget (``met_budget`` False, and the
    harshest build, if none does: a grass clump's blades are never left out, for one), and never
    has more than LOD0's own build (its depth, leaves, clusters, ``min_radius``). Each shares
    LOD0's materials (the billboard has its own), stands at LOD0's transform beside it, is named
    ``<tree>_LOD<n>`` and records ``agent_lod`` (``level``, ``triangles``, ``budget``,
    ``met_budget``). With ``wind``, each gets ``wind_weights`` (the billboard trunk sway only).
    All or nothing: on an error, the levels made so far are removed.

    :param budgets: One per level: None for LOD0, then shares of LOD0's triangles (0 to 1,
        falling), and optionally ``"BILLBOARD"`` last.
    :param out_dir: Folder for the billboard's atlases.
    :return: The levels, LOD0 first.
    :raises TypeError: If ``tree_obj`` is not a mesh object.
    :raises ValueError: If ``tree_obj`` was not built by ``build_tree``, is in Edit mode, or the
        budgets do not fit the rules above.
    """
    source = _object_mode(tree_obj)
    if "agent_foliage" not in tree_obj:
        raise ValueError(f"{tree_obj.name!r} was not built by build_tree (no agent_foliage record)")
    if not 1 <= levels <= 8 or len(budgets) != levels:
        raise ValueError(f"levels must be 1 to 8 and budgets one per level, not {levels} and {list(budgets)}")
    if budgets[0] is not None:
        raise ValueError("the first budget is LOD0's own: None")
    last = 1.0
    for index, budget in enumerate(budgets[1:], 1):
        if budget == "BILLBOARD":
            if index != levels - 1:
                raise ValueError("only the last level can be the billboard")
        elif not (isinstance(budget, float | int) and 0.0 < float(budget) < last):
            raise ValueError(f"budget {index} must be a share of LOD0's triangles below the last, not {budget!r}")
        else:
            last = float(budget)
    base = _triangles(source)
    chain = [tree_obj]
    try:
        for index, budget in enumerate(budgets[1:], 1):
            name = f"{tree_obj.name}_LOD{index}"
            if budget == "BILLBOARD":
                obj = bake_billboard(tree_obj, views=billboard_views, size=billboard_size, out_dir=out_dir,
                                     name=name)["object"]
                met = True
            else:
                assert isinstance(budget, float | int)
                obj, met = _reduced(tree_obj, skeleton, int(base * float(budget)), float(budget) < 0.35, name)
                for collection in obj.users_collection:
                    collection.objects.unlink(obj)
                for collection in _collections(tree_obj):
                    collection.objects.link(obj)
                obj.matrix_world = tree_obj.matrix_world.copy()
            assert isinstance(obj, bpy.types.Object)
            chain.append(obj)
            obj["agent_lod"] = {"level": index, "triangles": _triangles(_mesh_of(obj)),
                                "budget": budget if isinstance(budget, str) else float(budget), "met_budget": met}
        if wind:
            for obj in chain:
                wind_weights(obj, skeleton)
    except BaseException:
        # All or nothing: drop the levels made so far (the billboard's atlas files stay).
        for obj in chain[1:]:
            _discard(obj)
        raise
    tree_obj["agent_lod"] = {"level": 0, "triangles": base, "budget": 1.0, "met_budget": True}
    return chain
